// =============================================================================
// File: producer.rs
// Description: Builds a bounded execution manifest from an admitted model, and streams the model's
//              destination bytes to a loader as the chunks that manifest describes.
// Example: let produced = ManifestProducer::produce(&model, &schema)?;
// =============================================================================

//! **One pass over the weights (ADR-0035).** Admission reads the file once and hands over both
//! the whole-file digest and every tensor's source digest from that one stream. The producer then
//! reads each tensor once, on a pool of worker threads, checks it against its admitted source
//! digest while converting it, and hashes the converted bytes into the tensor's chunk-tree leaves.
//! The manifest carries the leaves; the tensor, span, region and schedule hashes are derived from
//! them without touching a byte again. There is no second capture pass and no second destination
//! hash: a byte that changes after admission changes a leaf, and the loader's receiver refuses the
//! chunk that carries it.

use crate::error::{ServingRefusal, ServingResult};
use crate::model::{AdmittedModel, AdmittedModelSnapshot, TensorDescriptor};
use crate::products::ProductTable;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::mpsc;
use tenta_core_types::encoding_code::{
    FP8_CHANNEL_RESIDENT, FP8_CHANNEL_SOURCE, MLX_AFFINE_RESIDENT, MLX_AFFINE_SOURCE,
};
use tenta_core_types::{ContentHash, SchemaId};
pub use tenta_execution_artifact::ExecutionArtifactRefusal;
use tenta_execution_artifact::FP8_CHANNEL_STEP_BYTES;
use tenta_execution_artifact::{
    AFFINE_ROW_PADDING, AFFINE_STEP_COLUMNS, AdmittedSourceDescriptor, AffineResident,
    AffineScaleEncoding, AffineSource, BindingSchemaExpectation, ChunkDigest, ExecutionManifest,
    INTERLEAVE_ROWS, ManifestTensorDescriptor, NVFP4_STEP_BYTES, ProfileDescriptor,
    RegionDescriptor, ResidentMetadata, ResidentMetadataContext, ResidentMetadataSource,
    ResidentNormReference, ResidentPlaneReference, ResidentRegionMetadata, SectionDescriptor,
    SpanDescriptor, TREE_CHUNK_BYTES, affine_setting, affine_sidecar_names, chunk_hash,
    is_affine_sidecar, lookup_resident_profile, write_affine_resident_group, write_resident_group,
    write_tree_hash,
};
pub use tenta_plan::BindingSchema;

const SOURCE_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
/// The most worker threads the producer and the loader use. ADR-0035's byte budget is per worker.
const MAX_WORKERS: usize = 16;
/// The largest write the loader hands to a receiver: ADR-0012's chunk ceiling, a whole number of
/// ADR-0035 leaves.
pub const UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const LEAF_BYTES: usize = TREE_CHUNK_BYTES as usize;
use crate::model::AdmittedTensor;
/// The destination-component codes ADR-0012 reserves, defined once in the shared codec.
pub use tenta_execution_artifact::{COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS};
use tenta_model_formats::FrozenPayloadSource;

struct ManifestLayout {
    weight_length: u64,
    constants_start: u64,
    constants_length: u64,
    metadata_offset: u64,
}

/// The serving owner of the first verified model manifest.
pub struct ManifestProducer;

/// Original admission and completed manifest output of one source production.
pub struct OriginalModelProduction {
    admission: crate::model::ModelAdmissionBody,
    /// Whether the backend the model is produced for runs the routed-experts engine.
    routed: crate::moe_artifact::RoutedEngine,
    /// The product table of the backend the model is produced for ([`ProductTable`]): what its kernels compute, the
    /// bridges its card crosses and the encodings its encoders compute as released.
    products: ProductTable,
    driver_entered: bool,
    driver_returned: bool,
    schema_digest: Option<[u8; 32]>,
    overlap: OriginalOverlapFrame<(), crate::model::ModelAdmissionCause>,
    early: Option<EarlyPass>,
    pass: Option<ProducerPass>,
    production_entered: bool,
    production_returned: bool,
    produced: Option<ProducedManifest>,
    first_refusal: Option<ServingRefusal>,
    first_cause: Option<OriginalProductionCause>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalProductionCause {
    Admission,
    Producer,
    Reentry,
    BodyBorrow,
    Panic,
}

impl OriginalModelProduction {
    /// A production for a backend whose routed-experts engine is `routed` and whose product table is `products`: a
    /// routed model is produced under `decode-routed` where it is declared and refused by name where it is not, and a
    /// file whose tensors the table does not compute is refused by tensor and type before any is read.
    #[must_use]
    pub const fn prepare(
        routed: crate::moe_artifact::RoutedEngine,
        products: ProductTable,
    ) -> Self {
        Self {
            admission: crate::model::ModelAdmissionBody::prepare(),
            routed,
            products,
            driver_entered: false,
            driver_returned: false,
            schema_digest: None,
            overlap: OriginalOverlapFrame::prepare(),
            early: None,
            pass: None,
            production_entered: false,
            production_returned: false,
            produced: None,
            first_refusal: None,
            first_cause: None,
            panic: None,
        }
    }

    fn refuse(&mut self, cause: OriginalProductionCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    #[must_use]
    pub fn admission(&self) -> &crate::model::ModelAdmissionBody {
        &self.admission
    }

    pub const fn overlap_control_entered(&self) -> bool {
        self.overlap.control_entered
    }

    pub fn admission_mut(&mut self) -> &mut crate::model::ModelAdmissionBody {
        &mut self.admission
    }

    #[must_use]
    pub fn model(&self) -> Option<&std::rc::Rc<AdmittedModel>> {
        self.admission.model()
    }

    #[must_use]
    pub fn produced(&self) -> Option<&ProducedManifest> {
        self.produced.as_ref()
    }

    #[must_use]
    pub fn pass(&self) -> Option<&ProducerPass> {
        self.pass.as_ref()
    }

    #[must_use]
    pub fn refusal(&self) -> Option<crate::ServingRefusalView<'_>> {
        self.first_refusal
            .as_ref()
            .map(crate::ServingRefusalView::Serving)
            .or_else(|| self.admission.refusal())
    }

    #[must_use]
    pub const fn first_cause(&self) -> Option<OriginalProductionCause> {
        self.first_cause
    }

    #[must_use]
    pub const fn production_entered(&self) -> bool {
        self.production_entered
    }

    #[must_use]
    pub fn panic_payload(&self) -> Option<tenta_model_formats::RetainedPanicView<'_>> {
        self.panic
            .as_deref()
            .map(tenta_model_formats::RetainedPanicView::new)
            .or_else(|| self.admission.panic_payload())
            .or_else(|| self.overlap.directory_body.panic())
    }

    #[expect(
        clippy::result_large_err,
        reason = "The whole original producer body returns intact on refusal."
    )]
    pub fn into_ready(self) -> Result<OriginalModelProductionReady, Self> {
        if self.first_cause.is_some()
            || self.admission.first_cause().is_some()
            || !self.driver_returned
            || !self.production_entered
            || !self.production_returned
            || self.admission.model().is_none()
            || self.produced.is_none()
            || self.pass.is_none()
        {
            return Err(self);
        }
        Ok(OriginalModelProductionReady { original: self })
    }
}

/// Completed local production retaining its whole original source and worker body.
pub struct OriginalModelProductionReady {
    original: OriginalModelProduction,
}

impl OriginalModelProductionReady {
    #[must_use]
    pub fn model(&self) -> Option<&std::rc::Rc<AdmittedModel>> {
        self.original.model()
    }

    #[must_use]
    pub fn produced(&self) -> Option<&ProducedManifest> {
        self.original.produced()
    }

    #[must_use]
    pub fn pass(&self) -> Option<&ProducerPass> {
        self.original.pass()
    }
}

/// A manifest and its accepted resident metadata, both derived from one snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct ProducedManifest {
    manifest: ExecutionManifest,
    metadata: Vec<u8>,
    /// The resident metadata the bytes decode to.
    resident: ResidentMetadata,
    content_address: ContentHash,
}

impl ProducedManifest {
    #[must_use]
    pub const fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    #[must_use]
    pub fn metadata(&self) -> &[u8] {
        &self.metadata
    }

    /// The resident metadata the bytes decode to (the shape, the layers' records, a profile's additions).
    #[must_use]
    pub const fn resident_metadata(&self) -> &ResidentMetadata {
        &self.resident
    }

    #[must_use]
    pub const fn content_address(&self) -> &ContentHash {
        &self.content_address
    }

    /// **The address the manifest's resident-metadata section names**: the `tentaforge-model-section`/1 address of
    /// [`Self::metadata`]'s bytes, which is that section's, since the production decoded the metadata against the
    /// manifest and the decoding holds the section to it. The working-set words are asked beside the metadata under this
    /// address (ABI 58). `None` only where the address cannot be written.
    #[must_use]
    pub fn metadata_address(&self) -> Option<ContentHash> {
        hash_bytes("tentaforge-model-section", &self.metadata).ok()
    }

    /// **How many bytes this model's resident image occupies**: the weights arena and the constants
    /// span beside it, as the manifest's spans describe them.
    ///
    /// **Not the arena the receiver cuts**, which is [`Self::weight_arena_bytes`] (`plan::arena_of`
    /// takes the end of the last weights record): this also counts the constants span — the
    /// constant tensors an engine uploads into its working buffers, and the encoded resident
    /// metadata, which no device holds — 1.4 MB on `bielik-7b` and 10.8 MB on `qwen38-27b` (the
    /// NVMe tier's slice N1 traced the several-model report's unattributed difference to it). It is
    /// what a host that divides one card between several models counts for a model's weights before
    /// any of them is on it, which errs on the safe side by that span. Read off the manifest, so it
    /// is the produced layout and not an estimate of one.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.manifest
            .spans
            .iter()
            .map(|span| span.arena_offset.saturating_add(span.length))
            .max()
            .unwrap_or(0)
    }

    /// **How many bytes the weight arena the backend cuts is**: the end of the last tensor the
    /// manifest places in the weights span (span `0`), which is what `plan::arena_of` takes from
    /// the resident metadata's weights records and what a `tenta placement` line prints as
    /// `weights=`.
    ///
    /// Smaller than [`Self::resident_bytes`] by what that figure also counts and the arena never
    /// holds (the NVMe tier's slice N1): the mixed profiles' weights span rounded up to 256 bytes,
    /// the gap to the constants span's 256-byte start, and the constants span itself — the norms
    /// and scales an engine uploads into its own working buffers, and the encoded resident
    /// metadata. A host that predicts what the weight fit puts in host memory needs the arena the
    /// fit divides.
    #[must_use]
    pub fn weight_arena_bytes(&self) -> u64 {
        weights_end(&self.manifest.tensors)
    }
}

/// **The end of the last tensor in the weights span (span `0`)**, or zero for none.
fn weights_end(tensors: &[ManifestTensorDescriptor]) -> u64 {
    tensors
        .iter()
        .filter(|tensor| tensor.span == 0)
        .map(|tensor| tensor.offset.saturating_add(tensor.length))
        .max()
        .unwrap_or(0)
}

/// One write a loader hands to the receiver: a component, an offset inside it, the exact bytes and
/// the hash the receiver checks them against.
///
/// Weights writes start on a leaf of the tensor they belong to and carry the
/// `tentaforge-model-chunk`/2 node over the manifest's own leaves for that range, so the loader
/// hashes nothing; constants and metadata writes carry the plain `tentaforge-model-chunk`/1 digest.
#[derive(Debug)]
pub struct ModelChunk<'bytes> {
    pub component: u32,
    pub offset: u64,
    pub bytes: &'bytes [u8],
    pub hash: ContentHash,
}

/// What an upload wrote, for a caller that reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadReport {
    pub chunks: usize,
    pub weight_bytes: u64,
    /// Time the calling thread spent waiting for converted weights (the rest is the writes).
    pub waited: std::time::Duration,
}

impl ManifestProducer {
    /// Produces a resident manifest using a sealed plan binding schema.
    pub fn produce(
        model: &AdmittedModel,
        binding_schema: &BindingSchema,
    ) -> ServingResult<ProducedManifest> {
        Self::produce_with(
            model,
            binding_schema,
            None,
            WeightBridges::NONE,
            NativeEncodings::NONE,
        )
    }

    /// Admits the file at `path` and produces its manifest, with the producer's one pass over the
    /// tensors **overlapping the admission hash** (ADR-0035).
    ///
    /// Admission hashes the whole file on one thread; that sequential digest is the floor of a
    /// cold start. As soon as the tensor directory is parsed, a pool reads every tensor through a
    /// duplicate of the retained descriptor, converts it and cuts its leaves, and takes the
    /// SHA-256 of the source bytes it read. When admission ends, each of those digests must equal
    /// the digest admission took of the same tensor from its own stream, or the manifest is
    /// refused: the leaves then describe the admitted bytes and nothing else.
    ///
    /// **The overlap is an optimisation, and the answer says whether it ran.** When the
    /// descriptor cannot be duplicated, the directory is never reached, or the overlapped pass
    /// panics, the sequential pass after admission produces the same manifest, more slowly; the
    /// returned [`ProducerPass`] names which pass produced it and why, so a slow start is not
    /// silent.
    pub fn admit_and_produce(
        body: &mut OriginalModelProduction,
        path: &std::path::Path,
        binding_schema: &BindingSchema,
    ) -> bool {
        if body.first_cause.is_some() || body.admission.first_cause().is_some() {
            return false;
        }
        if body.driver_entered {
            body.refuse(OriginalProductionCause::Reentry);
            return false;
        }
        body.driver_entered = true;
        body.schema_digest = Some(*binding_schema.canonical_hash().digest());
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if body.admission.model().is_some() {
                body.pass = Some(ProducerPass::Sequential(
                    SequentialCause::AdmissionRetainedForDefaultContext,
                ));
            } else {
                let products = body.products;
                let admission = &mut body.admission;
                let reply = overlap_admission(
                    |receiver, directory_body| {
                        let mut directory =
                            tenta_model_formats::OriginalFrozenDirectoryTarget::holding(
                                receiver,
                                directory_body,
                            );
                        if AdmittedModel::admit_with(admission, path, Some(&mut directory)) {
                            Ok(())
                        } else {
                            Err(admission
                                .first_cause()
                                .unwrap_or(crate::model::ModelAdmissionCause::Reentry))
                        }
                    },
                    &move |file, tensors, data_offset, profile, trail| {
                        early_pass(file, tensors, data_offset, profile, products, trail)
                    },
                    &mut body.overlap,
                );
                match reply {
                    Ok(((), early, pass)) => {
                        body.early = early;
                        body.pass = Some(pass);
                    }
                    Err(OverlapRefusal::Admission(_)) => {
                        body.refuse(OriginalProductionCause::Admission);
                        return false;
                    }
                    Err(OverlapRefusal::Producer(refusal)) => {
                        body.first_refusal = Some(refusal);
                        body.refuse(OriginalProductionCause::Producer);
                        return false;
                    }
                    Err(OverlapRefusal::BodyBorrow) => {
                        body.refuse(OriginalProductionCause::BodyBorrow);
                        return false;
                    }
                }
            }
            let Some(model) = body.admission.model() else {
                body.refuse(OriginalProductionCause::Admission);
                return false;
            };
            if let Err(refusal) = body
                .products
                .check(model.resident_kind(), model.source().document().tensors())
            {
                body.first_refusal = Some(refusal);
                body.refuse(OriginalProductionCause::Producer);
                return false;
            }
            let routed =
                match crate::moe_artifact::routed_admission(model.recognised().family, body.routed)
                {
                    Ok(routed) => routed,
                    Err(refusal) => {
                        body.first_refusal = Some(refusal);
                        body.refuse(OriginalProductionCause::Producer);
                        return false;
                    }
                };
            body.production_entered = true;
            // A routed-experts file has its own binding schema and producer (schedule class 4).
            let produced = if routed {
                Self::routed_decoder_binding_schema().and_then(|schema| {
                    body.schema_digest = Some(*schema.canonical_hash().digest());
                    Self::produce_routed(model, &schema)
                })
            } else {
                Self::produce_with(
                    model,
                    binding_schema,
                    body.early.take(),
                    body.products.bridges(),
                    body.products.native(),
                )
            };
            match produced {
                Ok(produced) => {
                    if model.recognised().family == tenta_core_types::ModelFamily::NemoChonkNano {
                        body.schema_digest = Some(*produced.manifest.binding_schema_hash.digest());
                    }
                    body.produced = Some(produced);
                    body.production_returned = true;
                    true
                }
                Err(refusal) => {
                    body.first_refusal = Some(refusal);
                    body.production_returned = true;
                    body.refuse(OriginalProductionCause::Producer);
                    false
                }
            }
        }));
        match reply {
            Ok(completed) => {
                body.driver_returned = true;
                completed
            }
            Err(payload) => {
                body.panic = Some(payload);
                body.driver_returned = true;
                body.refuse(OriginalProductionCause::Panic);
                false
            }
        }
    }

    /// **The binding schema a resident decoder's manifest is produced against**: `decode-v1`,
    /// version 1, with no inputs and no outputs of its own — the step payload and the logits rows
    /// cross the executable's two bound buffers, not the schema.
    ///
    /// The one every ABI load of a served model names, written here once so a composition root
    /// (`runtime/tools/tenta`, which may not name `tenta-plan`, `E139`) and the probes agree.
    pub fn decoder_binding_schema() -> ServingResult<BindingSchema> {
        let id = tenta_plan::BindingSchemaId::new("decode-v1")
            .map_err(|error| refusal(format!("the decoder binding schema id: {error:?}")))?;
        BindingSchema::seal(
            id,
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .map_err(|error| refusal(format!("the decoder binding schema: {error:?}")))
    }

    /// **The binding schema a routed-experts manifest is produced against**: `decode-routed`,
    /// version 1, with no fields, as [`Self::decoder_binding_schema`] (ADR-0016 amendment of
    /// 2026-11-05: schedule class 4 has a binding schema of its own, so no manifest of another
    /// class is read as one of it). `tenta-execution-artifact` pins its canonical hash as
    /// `MOE_BINDING_SCHEMA_DIGEST`.
    pub fn routed_decoder_binding_schema() -> ServingResult<BindingSchema> {
        let id = tenta_plan::BindingSchemaId::new(tenta_execution_artifact::MOE_BINDING_SCHEMA_ID)
            .map_err(|error| refusal(format!("the routed binding schema id: {error:?}")))?;
        BindingSchema::seal(
            id,
            tenta_plan::BindingSchemaVersion::new(
                tenta_execution_artifact::MOE_BINDING_SCHEMA_VERSION,
            ),
            Vec::new(),
            Vec::new(),
        )
        .map_err(|error| refusal(format!("the routed binding schema: {error:?}")))
    }

    /// **The routed-experts manifest of an admitted file** (schedule class 4, ADR-0016 amendment of
    /// 2026-11-05, ADR-0066): [`crate::moe_artifact::moe_resident`]'s metadata of the admitted
    /// document under `binding_schema` (the `decode-routed` schema), every source converted to its
    /// resident bytes — each expert tensor plane by plane into the interleaved layout — and cut
    /// into leaves through the same pass every other manifest's leaves come from, then the
    /// manifest [`tenta_execution_artifact::moe_manifest`] finalizes over them. The writes it
    /// describes are [`ProducedManifest::upload`]'s, as for any other manifest.
    ///
    /// [`Self::admit_and_produce`] takes this road for a routed identity on a backend that
    /// declares the routed engine and refuses it by name on every other (ADR-0066 amendment Q3).
    ///
    /// # Errors
    ///
    /// A document that is not a routed-experts model the profile admits, a binding schema that is
    /// not `decode-routed`, or a tensor whose bytes are not the ones admission hashed.
    pub fn produce_routed(
        model: &AdmittedModel,
        binding_schema: &BindingSchema,
    ) -> ServingResult<ProducedManifest> {
        let expected = BindingSchemaExpectation {
            id: binding_schema.id().as_str().to_owned(),
            version: binding_schema.version().get(),
            hash: binding_schema.canonical_hash().clone(),
        };
        let resident = crate::moe_artifact::moe_resident_of(model, &expected)?;
        let sources = resident.metadata.sources.clone();
        let leaves = leaves_of(model, &sources, None)?;
        let profile = crate::moe_artifact::moe_profile()?;
        let manifest = tenta_execution_artifact::moe_manifest(
            &resident.metadata,
            &resident.metadata_bytes,
            profile,
            &expected,
            leaves,
        )
        .map_err(|error| refusal(error.to_string()))?;
        let decoded = ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &resident.metadata.model_snapshot_hash,
                expected_binding_schema: &expected,
            },
        )
        .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        Ok(ProducedManifest {
            manifest,
            metadata: resident.metadata_bytes,
            resident: decoded,
            content_address,
        })
    }

    /// **The post-norm manifest of an admitted file** (kind 15, ADR-0043 amendment of 2026-12-01):
    /// [`crate::post_norm_artifact::post_norm_resident`]'s metadata of the admitted document under `binding_schema`
    /// (`decode-v1`), every source copied as the file stores it (`F32`), cut into leaves through the same pass every
    /// other manifest's leaves come from, then the manifest [`tenta_execution_artifact::post_norm_manifest`] finalizes
    /// over them. The writes it describes are [`ProducedManifest::upload`]'s, as for any other manifest.
    ///
    /// # Errors
    ///
    /// A document that is not a post-norm encoder the profile admits, or a tensor whose bytes are not the ones
    /// admission hashed.
    pub fn produce_post_norm(
        model: &AdmittedModel,
        binding_schema: &BindingSchema,
    ) -> ServingResult<ProducedManifest> {
        let expected = BindingSchemaExpectation {
            id: binding_schema.id().as_str().to_owned(),
            version: binding_schema.version().get(),
            hash: binding_schema.canonical_hash().clone(),
        };
        let resident = crate::post_norm_artifact::post_norm_resident_of(model, &expected)?;
        let sources = resident.metadata.sources.clone();
        let leaves = leaves_of(model, &sources, None)?;
        let profile = crate::post_norm_artifact::post_norm_profile()?;
        let manifest = tenta_execution_artifact::post_norm_manifest(
            &resident.metadata,
            &resident.metadata_bytes,
            profile,
            &expected,
            leaves,
        )
        .map_err(|error| refusal(error.to_string()))?;
        let decoded = ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &resident.metadata.model_snapshot_hash,
                expected_binding_schema: &expected,
            },
        )
        .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        Ok(ProducedManifest {
            manifest,
            metadata: resident.metadata_bytes,
            resident: decoded,
            content_address,
        })
    }

    /// **The Gemma 4 text manifest of an admitted file** (kind 16, ADR-0016 amendment of 2026-12-02):
    /// [`crate::gemma4_artifact::gemma4_resident`]'s metadata of the admitted document under `binding_schema`
    /// (`decode-v1`), every source copied as the file stores it (`Q4_0`, `Q6_K`, `F16`, `F32`), cut into leaves through
    /// the same pass every other manifest's leaves come from, then the manifest
    /// [`tenta_execution_artifact::gemma4_manifest`] finalizes over them.
    ///
    /// # Errors
    ///
    /// A document that is not a Gemma 4 text file the profile admits, or a tensor whose bytes are not the ones admission
    /// hashed.
    pub fn produce_gemma4(
        model: &AdmittedModel,
        binding_schema: &BindingSchema,
    ) -> ServingResult<ProducedManifest> {
        let expected = BindingSchemaExpectation {
            id: binding_schema.id().as_str().to_owned(),
            version: binding_schema.version().get(),
            hash: binding_schema.canonical_hash().clone(),
        };
        let resident = crate::gemma4_artifact::gemma4_resident_of(model, &expected)?;
        let sources = resident.metadata.sources.clone();
        let leaves = leaves_of(model, &sources, None)?;
        let profile = crate::gemma4_artifact::gemma4_profile()?;
        let manifest = tenta_execution_artifact::gemma4_manifest(
            &resident.metadata,
            &resident.metadata_bytes,
            profile,
            &expected,
            leaves,
        )
        .map_err(|error| refusal(error.to_string()))?;
        let decoded = ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &resident.metadata.model_snapshot_hash,
                expected_binding_schema: &expected,
            },
        )
        .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        Ok(ProducedManifest {
            manifest,
            metadata: resident.metadata_bytes,
            resident: decoded,
            content_address,
        })
    }

    /// **The Muse Glimmer text manifest of an admitted file** (kind 18, ADR-0016 amendment of 2026-12-19):
    /// [`crate::muse_glimmer_artifact::muse_glimmer_resident`]'s metadata of the admitted document under
    /// `binding_schema` (`decode-v1`), every source copied as the file stores it (`Q4_K`, `F32`), cut into leaves through
    /// the same pass every other manifest's leaves come from, then the manifest
    /// [`tenta_execution_artifact::muse_glimmer_manifest`] finalizes over them.
    ///
    /// # Errors
    ///
    /// A document that is not a Muse Glimmer text file the profile admits, or a tensor whose bytes are not the ones
    /// admission hashed.
    pub fn produce_muse_glimmer(
        model: &AdmittedModel,
        binding_schema: &BindingSchema,
    ) -> ServingResult<ProducedManifest> {
        let expected = BindingSchemaExpectation {
            id: binding_schema.id().as_str().to_owned(),
            version: binding_schema.version().get(),
            hash: binding_schema.canonical_hash().clone(),
        };
        let resident = crate::muse_glimmer_artifact::muse_glimmer_resident_of(model, &expected)?;
        let sources = resident.metadata.sources.clone();
        let leaves = leaves_of(model, &sources, None)?;
        let profile = crate::muse_glimmer_artifact::muse_glimmer_profile()?;
        let manifest = tenta_execution_artifact::muse_glimmer_manifest(
            &resident.metadata,
            &resident.metadata_bytes,
            profile,
            &expected,
            leaves,
        )
        .map_err(|error| refusal(error.to_string()))?;
        let decoded = ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &resident.metadata.model_snapshot_hash,
                expected_binding_schema: &expected,
            },
        )
        .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        Ok(ProducedManifest {
            manifest,
            metadata: resident.metadata_bytes,
            resident: decoded,
            content_address,
        })
    }

    /// **The routed-stream manifest of a `qwen4exp` member kept as stored**, a llama.cpp file or an MLX release
    /// (`qwen4-exp` version 3, kind 14, schedule class 5, ADR-0068 amendments of 2026-12-08 and 2026-12-09): [`crate::qwen4exp_artifact::qwen4exp_resident`]'s metadata of the admitted
    /// document under `decode-routed-stream` (the binding `binding_schema` names is not the class's and is not read),
    /// every source copied as the file stores it (`Q4_K`, `Q8_0`, `BF16`, `F32`, ...), cut into leaves through the same
    /// pass every other manifest's leaves come from, then the manifest [`tenta_execution_artifact::stream_manifest`]
    /// finalizes over them. The n-gram table is no source: the stream block records it, read in place.
    ///
    /// # Errors
    ///
    /// A document that is not a `qwen4exp` member version 3 admits, or a tensor whose bytes are not the ones admission
    /// hashed.
    pub fn produce_qwen4exp(model: &AdmittedModel) -> ServingResult<ProducedManifest> {
        let schema = Self::stream_decoder_binding_schema()?;
        let expected = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let resident = crate::qwen4exp_artifact::qwen4exp_resident_of(model, &expected)?;
        let sources = resident.metadata.sources.clone();
        let leaves = leaves_of(model, &sources, None)?;
        let profile = crate::qwen4exp_artifact::qwen4exp_profile()?;
        let manifest = tenta_execution_artifact::stream_manifest(
            &resident.metadata,
            &resident.metadata_bytes,
            profile,
            &expected,
            leaves,
        )
        .map_err(|error| refusal(error.to_string()))?;
        let decoded = ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &resident.metadata.model_snapshot_hash,
                expected_binding_schema: &expected,
            },
        )
        .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        Ok(ProducedManifest {
            manifest,
            metadata: resident.metadata_bytes,
            resident: decoded,
            content_address,
        })
    }

    /// **The binding schema a routed-stream manifest is produced against**: `decode-routed-stream`,
    /// version 1, with no fields (ADR-0068 §13.4, the ADR-0016 amendment of 2026-11-12: schedule
    /// class 5 has a binding schema of its own). `tenta-execution-artifact` pins its canonical hash
    /// as `STREAM_BINDING_SCHEMA_DIGEST`.
    pub fn stream_decoder_binding_schema() -> ServingResult<BindingSchema> {
        let id =
            tenta_plan::BindingSchemaId::new(tenta_execution_artifact::STREAM_BINDING_SCHEMA_ID)
                .map_err(|error| {
                    refusal(format!("the routed-stream binding schema id: {error:?}"))
                })?;
        BindingSchema::seal(
            id,
            tenta_plan::BindingSchemaVersion::new(
                tenta_execution_artifact::STREAM_BINDING_SCHEMA_VERSION,
            ),
            Vec::new(),
            Vec::new(),
        )
        .map_err(|error| refusal(format!("the routed-stream binding schema: {error:?}")))
    }

    /// **The routed-stream manifest of Qwen3.8-Flash-Next's converted artifact** (`qwen4-exp`,
    /// schedule class 5, ADR-0016 amendment of 2026-11-12, ADR-0068), produced at load from the
    /// converter's output directory `artifact`:
    ///
    /// 1. the frozen GGUF is read through the format crate's reader, which validates it and hashes
    ///    the whole file and every tensor, and held to the converter's manifest (file, data
    ///    section, every tensor's name, storage, place and SHA-256);
    /// 2. the shape, the stream block and the n-gram shard records are read from its header, the
    ///    table's derivation buffers checked, and the metadata placed and encoded under
    ///    `decode-routed-stream` ([`crate::stream_artifact::stream_resident`]);
    /// 3. every tensor is read once more and checked against the reader's digest; each expert unit
    ///    is re-laid from the file's row-major bytes into `mxfp4-unit-r16` and read back by its
    ///    inverse (exact, unit by unit), each dense MXFP4 matrix likewise, and the resident bytes cut
    ///    into the manifest's leaves; each unit's own tree is kept;
    /// 4. the manifest is finalized and its metadata decoded back against it;
    /// 5. the n-gram table variant `table` is read in place: each shard's region's leaf tree held to
    ///    the record and every page's 64-bit check word computed under `key`.
    ///
    /// No backend computes the profile yet; the answer is the codec's and the producer's alone.
    ///
    /// # Errors
    ///
    /// Any of the steps' refusals, named.
    pub fn produce_stream(
        artifact: &std::path::Path,
        table: crate::stream_artifact::StreamTableSource<'_>,
        key: &crate::stream_artifact::PageCheckKey,
        threads: usize,
    ) -> ServingResult<crate::stream_artifact::ProducedStream> {
        use crate::stream_artifact as stream;
        let converter = stream::read_converter_manifest(artifact)?;
        let frozen = artifact.join(&converter.frozen.file);
        let document = crate::convert_flash_next::read_back(&frozen)?;
        let schema = Self::stream_decoder_binding_schema()?;
        let expected = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let resident = {
            let pinned = crate::convert::pinned_digest(&frozen)?;
            stream::stream_resident(&document, &pinned, &converter, &expected)?
        };
        let block = resident
            .metadata
            .routed_stream
            .as_ref()
            .ok_or_else(|| refusal("the routed-stream metadata carries no stream block"))?;
        let file = std::fs::File::open(&frozen)
            .map_err(|error| refusal(format!("{}: {error}", frozen.display())))?;
        stream::hold_ngram_buffers(&document, &file, block)?;
        let (leaves, units) = stream::stream_leaves(&frozen, &resident.metadata, threads)?;
        let profile = stream::stream_profile()?;
        let manifest = tenta_execution_artifact::stream_manifest(
            &resident.metadata,
            &resident.metadata_bytes,
            profile,
            &expected,
            leaves,
        )
        .map_err(|error| refusal(error.to_string()))?;
        ResidentMetadata::decode(
            &resident.metadata_bytes,
            &ResidentMetadataContext {
                profile,
                manifest: Some(&manifest),
                admitted_source: &resident.admitted,
                expected_model_snapshot: &resident.metadata.model_snapshot_hash,
                expected_binding_schema: &expected,
            },
        )
        .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        let table = stream::table_page_checks(artifact, table, block, key, threads)?;
        Ok(stream::ProducedStream {
            produced: ProducedManifest {
                manifest,
                metadata: resident.metadata_bytes,
                resident: resident.metadata.clone(),
                content_address,
            },
            units,
            table,
        })
    }

    fn produce_with(
        model: &AdmittedModel,
        binding_schema: &BindingSchema,
        early: Option<EarlyPass>,
        bridges: WeightBridges,
        native: NativeEncodings,
    ) -> ServingResult<ProducedManifest> {
        // a post-norm encoder places its tensors by its own table (ADR-0043 amendment of 2026-12-01); it has no
        // overlapped pass and no weight bridge (every tensor is `F32` as released)
        if model.recognised().family == tenta_core_types::ModelFamily::RobertaPostNorm {
            return Self::produce_post_norm(model, binding_schema);
        }
        // Gemma 4's text decoder places its tensors by its own table (ADR-0016 amendment of 2026-12-02); it has no
        // overlapped pass and no weight bridge (every tensor is kept in the encoding the file stores it in)
        if model.recognised().family == tenta_core_types::ModelFamily::Gemma4Text {
            return Self::produce_gemma4(model, binding_schema);
        }
        // Muse Glimmer's text decoder places its tensors by its own table (ADR-0016 amendment of 2026-12-19); it has no
        // overlapped pass and no weight bridge (every tensor is kept in the encoding the file stores it in)
        if model.recognised().family == tenta_core_types::ModelFamily::MuseGlimmerText {
            return Self::produce_muse_glimmer(model, binding_schema);
        }
        // a llama.cpp `qwen4exp` file places its tensors by its own table under its class's binding (ADR-0068 amendment
        // of 2026-12-08); it has no overlapped pass and no weight bridge (every tensor is kept as the file stores it)
        if model.recognised().family == tenta_core_types::ModelFamily::Qwen4Exp {
            return Self::produce_qwen4exp(model);
        }
        if model.recognised().family == tenta_core_types::ModelFamily::NemoChonkNano {
            if !model.recognised().suppressed.is_empty() {
                return Err(refusal(
                    "Nano cannot represent suppressed tokens in this profile".to_owned(),
                ));
            }
            let mut retained = model.source().nano_target().map_err(refusal)?;
            let pins = model.pinned_versions(model.declared_shape()?.context)?;
            let target = crate::model::prepare_nano_target(&mut retained, &pins)?;
            let (manifest, metadata, resident) = target.into_production();
            let content_address = manifest
                .content_address()
                .map_err(|error| refusal(error.to_string()))?;
            return Ok(ProducedManifest {
                manifest,
                metadata,
                resident,
                content_address,
            });
        }
        let snapshot = model.snapshot()?;
        let descriptors = sorted_descriptors(model);
        let profile_kind = profile_kind(snapshot.profile())?;
        let mut sources = source_records(model, &snapshot, &descriptors, profile_kind, native)?;
        bridge_sources(&mut sources, profile_kind, bridges)?;
        assign_layout(&mut sources, snapshot.shape().layers, profile_kind)?;
        let profile = lookup_resident_profile(snapshot.profile())
            .map_err(|error| refusal(error.to_string()))?;
        let expected_binding_schema = BindingSchemaExpectation {
            id: binding_schema.id().as_str().to_owned(),
            version: binding_schema.version().get(),
            hash: binding_schema.canonical_hash().clone(),
        };
        let admitted_source = AdmittedSourceDescriptor {
            identity: snapshot.source().clone(),
            length: snapshot.source_length(),
        };
        let metadata_body = ResidentMetadata {
            metadata_version: if profile_kind == ProducerProfile::GemmaEmbedding2 {
                2
            } else {
                1
            },
            attention_kinds: if profile_kind == ProducerProfile::GemmaEmbedding2 {
                tenta_execution_artifact::GEMMA_EMBEDDING2_ATTENTION_KINDS.to_vec()
            } else {
                Vec::new()
            },
            embedding_scale_bits: if profile_kind == ProducerProfile::GemmaEmbedding2 {
                0x41b504f3
            } else {
                1.0_f32.to_bits()
            },
            per_layer_input: if profile_kind == ProducerProfile::GemmaEmbedding2 {
                512
            } else {
                0
            },
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: snapshot.hash().clone(),
            architecture_name: architecture_name(profile_kind).to_owned(),
            shape: *snapshot.shape(),
            sources: sources.clone(),
            layers: layers(&sources, snapshot.shape().layers, profile_kind)?,
            // **The tied head is the embedding**, one record (ADR-0016 amendments of 2026-10-04
            // and 2026-10-07).
            head_source_index: source_index(
                &sources,
                if profile_kind.ties_head_of(&sources) {
                    "token_embd.weight"
                } else {
                    "output.weight"
                },
            )?,
            output_norm_source_index: source_index(&sources, "output_norm.weight")?,
            embedding_source_index: source_index(&sources, "token_embd.weight")?,
            schedule_class: schedule_class(profile_kind),
            regions: regions(snapshot.shape().layers, profile_kind)?,
        };
        let pre_context = ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source: &admitted_source,
            expected_model_snapshot: snapshot.hash(),
            expected_binding_schema: &expected_binding_schema,
        };
        let metadata = metadata_body
            .encode(&pre_context)
            .map_err(|error| refusal(error.to_string()))?;
        if metadata.len() > MAX_MANIFEST_BYTES {
            return Err(refusal("resident metadata exceeds producer budget"));
        }
        let weight_end = sources
            .iter()
            .filter(|source| source.destination_span == 0)
            .map(|source| {
                source
                    .destination_offset
                    .checked_add(source.destination_length)
                    .ok_or_else(|| refusal("weight span length overflow"))
            })
            .collect::<ServingResult<Vec<_>>>()?
            .into_iter()
            .max()
            .ok_or_else(|| refusal("weight span is empty"))?;
        let weight_length = if profile_kind.interleaves() {
            align_up(weight_end, 256)?
        } else {
            weight_end
        };
        let constants_start = align_up(weight_length, 256)?;
        let metadata_offset = sources
            .iter()
            .filter(|source| source.destination_span == 1)
            .map(|source| source.destination_length)
            .try_fold(0_u64, |total, length| total.checked_add(length))
            .ok_or_else(|| refusal("constant span length overflow"))?;
        let metadata_offset = align_up(metadata_offset, 8)?;
        let constants_length = metadata_offset
            .checked_add(u64::try_from(metadata.len()).map_err(|_| refusal("metadata length"))?)
            .ok_or_else(|| refusal("constant span length overflow"))?;
        // The one pass over the tensors: read, checked against admission, converted, leaf-hashed —
        // either now, or already, while admission was hashing.
        let leaves = leaves_of(model, &sources, early)?;
        nvfp4_group_scales_fit(model, &sources)?;
        let manifest = manifest(ManifestInput {
            snapshot: &snapshot,
            binding: &expected_binding_schema,
            sources: &sources,
            leaves,
            layout: ManifestLayout {
                weight_length,
                constants_start,
                constants_length,
                metadata_offset,
            },
            metadata: &metadata,
            profile: profile_kind,
        })?;
        let final_context = ResidentMetadataContext {
            profile,
            manifest: Some(&manifest),
            admitted_source: &admitted_source,
            expected_model_snapshot: snapshot.hash(),
            expected_binding_schema: &expected_binding_schema,
        };
        let resident = ResidentMetadata::decode(&metadata, &final_context)
            .map_err(|error| refusal(error.to_string()))?;
        let content_address = manifest
            .content_address()
            .map_err(|error| refusal(error.to_string()))?;
        Ok(ProducedManifest {
            manifest,
            metadata,
            resident,
            content_address,
        })
    }
}

/// Which pass produced the leaves of a manifest [`ManifestProducer::admit_and_produce`] returned.
///
/// Both give the same manifest; the second is the slower start the overlap exists to avoid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProducerPass {
    /// Read, converted and leaf-hashed while admission was still hashing the file.
    Overlapped,
    /// Produced by the sequential pass after admission, because the overlapped one did not run.
    Sequential(SequentialCause),
}

/// Why the overlapped pass did not produce the leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SequentialCause {
    /// Default-window admission completed before production could enter.
    AdmissionRetainedForDefaultContext,
    /// Admission never reached its tensor directory.
    DirectoryNotReached,
    /// The retained descriptor could not be duplicated for the overlapped readers.
    DescriptorNotDuplicated(std::io::ErrorKind),
    /// The overlapped pass panicked; nothing it computed was used.
    EarlyPassPanicked,
    /// A routed-experts file: its producer converts the expert tensors plane by plane after
    /// admission, so no overlapped pass runs (by design, not a fallback).
    RoutedExperts,
    /// A post-norm encoder (ADR-0043 amendment of 2026-12-01): its producer places the file's tensors by its own
    /// table after admission, so no overlapped pass runs (by design, not a fallback).
    PostNormEncoder,
    /// Gemma 4's text decoder (ADR-0016 amendment of 2026-12-02): its producer places the file's tensors by its own
    /// table after admission, so no overlapped pass runs (by design, not a fallback).
    Gemma4Text,
    /// Muse Glimmer's text decoder, placed by its own table (ADR-0016 amendment of 2026-12-19): no overlapped pass.
    MuseGlimmerText,
    /// Nano authenticates its source spans before preparing the schedule-class-seven manifest.
    NemoChonkNano,
    /// A llama.cpp `qwen4exp` file (ADR-0068 amendment of 2026-12-08): its producer places the file's tensors by its own
    /// table after admission, so no overlapped pass runs (by design, not a fallback).
    Qwen4Exp,
    /// The header names no family this engine recognises: the whole file's recognition refuses it by name, so no
    /// overlapped pass runs.
    UnrecognisedFamily,
}

/// The one early-pass shape [`overlap_admission`] runs: [`early_pass`] in production.
type EarlyPassFn = dyn Fn(
        &std::fs::File,
        &[TensorDescriptor],
        u64,
        tenta_core_types::ModelFamily,
        Trail<'_>,
    ) -> ServingResult<EarlyPass>
    + Sync;

/// Runs `admit`, and `early` on its own thread from the moment `admit` reports the tensor
/// directory; answers the admitted value, the early pass when it finished, and which pass the
/// manifest's leaves will come from.
///
/// A refused admission stops the early pass and is the answer. A refused early pass is the answer
/// too: it read bytes that differ from the admitted ones. Only an early pass that never ran or
/// panicked falls back to the sequential pass, and says so.
struct OriginalOverlapWorker {
    file_reply: Option<Result<std::fs::File, std::io::Error>>,
    tensors: Vec<TensorDescriptor>,
    streamed: Option<tenta_model_formats::StreamWatermark>,
    data_offset: u64,
    family: Option<tenta_core_types::ModelFamily>,
    entered: bool,
    replied: bool,
    early_reply: Option<ServingResult<EarlyPass>>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl OriginalOverlapWorker {
    const fn prepare() -> Self {
        Self {
            file_reply: None,
            tensors: Vec::new(),
            streamed: None,
            data_offset: 0,
            family: None,
            entered: false,
            replied: false,
            early_reply: None,
            panic: None,
        }
    }
}

struct OriginalOverlapFrame<M, E> {
    directory_body: tenta_model_formats::OriginalDirectoryBody,
    stop: AtomicBool,
    worker: Option<std::sync::Arc<std::sync::Mutex<OriginalOverlapWorker>>>,
    control_entered: bool,
    control_returned: bool,
    spawn_entered: bool,
    spawn_returned: bool,
    admission_reply: Option<Result<M, E>>,
    join_entered: bool,
    join_returned: bool,
    join_panic: Option<Box<dyn std::any::Any + Send>>,
    body_borrow_refused: bool,
}

impl<M, E> OriginalOverlapFrame<M, E> {
    const fn prepare() -> Self {
        Self {
            directory_body: tenta_model_formats::OriginalDirectoryBody::holding(),
            stop: AtomicBool::new(false),
            worker: None,
            control_entered: false,
            control_returned: false,
            spawn_entered: false,
            spawn_returned: false,
            admission_reply: None,
            join_entered: false,
            join_returned: false,
            join_panic: None,
            body_borrow_refused: false,
        }
    }
}

#[derive(Debug)]
enum OverlapRefusal<E> {
    Admission(E),
    Producer(ServingRefusal),
    BodyBorrow,
}

struct OriginalOverlapReceiver<F> {
    callback: F,
}

impl<F> tenta_model_formats::FrozenDirectoryReceiver for OriginalOverlapReceiver<F>
where
    F: for<'view> FnMut(tenta_model_formats::FrozenDirectoryView<'view>),
{
    fn receive(
        &mut self,
        view: tenta_model_formats::FrozenDirectoryView<'_>,
    ) -> Result<(), tenta_model_formats::DirectoryReceiverRefused> {
        (self.callback)(view);
        Ok(())
    }

    fn refusal(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

fn overlap_admission<M, E>(
    admit: impl FnOnce(
        &mut dyn tenta_model_formats::FrozenDirectoryReceiver,
        &mut tenta_model_formats::OriginalDirectoryBody,
    ) -> Result<M, E>,
    early: &EarlyPassFn,
    original: &mut OriginalOverlapFrame<M, E>,
) -> Result<(M, Option<EarlyPass>, ProducerPass), OverlapRefusal<E>> {
    original.control_entered = true;
    original.worker = Some(std::sync::Arc::new(std::sync::Mutex::new(
        OriginalOverlapWorker::prepare(),
    )));
    original.control_returned = true;
    let Some(worker) = original.worker.as_ref() else {
        original.body_borrow_refused = true;
        return Err(OverlapRefusal::BodyBorrow);
    };
    let stop = &original.stop;
    std::thread::scope(|scope| {
        let mut handle = None;
        let mut cause = SequentialCause::DirectoryNotReached;
        let mut receiver = OriginalOverlapReceiver {
            callback: |directory: tenta_model_formats::FrozenDirectoryView<'_>| {
                let Ok(mut frame) = worker.lock() else {
                    original.body_borrow_refused = true;
                    return;
                };
                if frame.file_reply.is_some() || original.spawn_entered {
                    original.body_borrow_refused = true;
                    return;
                }
                let Some(family) = directory.family else {
                    cause = SequentialCause::UnrecognisedFamily;
                    return;
                };
                if family.routes_experts() {
                    cause = SequentialCause::RoutedExperts;
                    return;
                }
                if family == tenta_core_types::ModelFamily::RobertaPostNorm {
                    cause = SequentialCause::PostNormEncoder;
                    return;
                }
                if family == tenta_core_types::ModelFamily::Gemma4Text {
                    cause = SequentialCause::Gemma4Text;
                    return;
                }
                if family == tenta_core_types::ModelFamily::MuseGlimmerText {
                    cause = SequentialCause::MuseGlimmerText;
                    return;
                }
                if family == tenta_core_types::ModelFamily::NemoChonkNano {
                    cause = SequentialCause::NemoChonkNano;
                    return;
                }
                if family == tenta_core_types::ModelFamily::Qwen4Exp {
                    cause = SequentialCause::Qwen4Exp;
                    return;
                }
                // A Windows duplicate shares the file cursor (`seek_read` moves it), so the
                // overlapped readers would disturb the admission's sequential read; there the
                // sequential pass runs, which `DescriptorNotDuplicated` already names.
                #[cfg(windows)]
                {
                    frame.file_reply =
                        Some(Err(std::io::Error::from(std::io::ErrorKind::Unsupported)));
                }
                #[cfg(not(windows))]
                {
                    frame.file_reply = Some(directory.file.try_clone());
                }
                if let Some(Err(error)) = frame.file_reply.as_ref() {
                    cause = SequentialCause::DescriptorNotDuplicated(error.kind());
                    return;
                }
                frame.tensors = directory.tensors.to_vec();
                frame.data_offset = directory.data_offset;
                frame.family = Some(family);
                frame.streamed = Some(std::sync::Arc::clone(directory.watermark));
                drop(frame);
                let worker = std::sync::Arc::clone(worker);
                original.spawn_entered = true;
                handle = Some(scope.spawn(move || {
                    let Ok(mut frame) = worker.lock() else {
                        return;
                    };
                    frame.entered = true;
                    let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let (Some(Ok(file)), Some(family), Some(streamed)) = (
                            frame.file_reply.as_ref(),
                            frame.family,
                            frame.streamed.as_ref(),
                        ) else {
                            return Err(refusal("the original early-pass inputs are absent"));
                        };
                        early(
                            file,
                            &frame.tensors,
                            frame.data_offset,
                            family,
                            Trail { streamed, stop },
                        )
                    }));
                    match reply {
                        Ok(reply) => frame.early_reply = Some(reply),
                        Err(payload) => frame.panic = Some(payload),
                    }
                    frame.replied = true;
                }));
                original.spawn_returned = true;
            },
        };
        original.admission_reply = Some(admit(&mut receiver, &mut original.directory_body));
        if matches!(original.admission_reply, Some(Err(_))) || original.body_borrow_refused {
            stop.store(true, AtomicOrdering::Relaxed);
        }
        if let Some(handle) = handle {
            original.join_entered = true;
            if let Err(payload) = handle.join() {
                original.join_panic = Some(payload);
            }
            original.join_returned = true;
        }
        let Some(admitted) = original.admission_reply.take() else {
            return Err(OverlapRefusal::BodyBorrow);
        };
        let model = admitted.map_err(OverlapRefusal::Admission)?;
        if original.body_borrow_refused {
            return Err(OverlapRefusal::BodyBorrow);
        }
        let Ok(mut frame) = worker.lock() else {
            original.body_borrow_refused = true;
            return Err(OverlapRefusal::BodyBorrow);
        };
        if frame.panic.is_some() || original.join_panic.is_some() {
            Ok((
                model,
                None,
                ProducerPass::Sequential(SequentialCause::EarlyPassPanicked),
            ))
        } else if let Some(reply) = frame.early_reply.take() {
            let early = reply.map_err(OverlapRefusal::Producer)?;
            Ok((model, Some(early), ProducerPass::Overlapped))
        } else {
            Ok((model, None, ProducerPass::Sequential(cause)))
        }
    })
}

/// The leaves of every source: the early pass's, each checked against admission, or the
/// sequential pass's when there is none.
fn leaves_of(
    model: &AdmittedModel,
    sources: &[ResidentMetadataSource],
    early: Option<EarlyPass>,
) -> ServingResult<Vec<Vec<ChunkDigest>>> {
    match early {
        Some(early) => {
            early.leaves_for(sources, &|name| model.tensor_source_hash(name), &|source| {
                AdmittedTensor::of(model.source().payload_source(), &source.name)?
                    .stored_leaves(source)
            })
        }
        None => destination_leaves(model, sources),
    }
}

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "production model manifest",
        reason: reason.into(),
    }
}

fn sorted_descriptors(model: &AdmittedModel) -> Vec<TensorDescriptor> {
    let mut descriptors = model.tensor_descriptors();
    descriptors.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    descriptors
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProducerProfile {
    Dense,
    Mixed,
    /// The mixed schedule over the NVFP4 file (`amd-qwen36-nvfp4`): the same layers and layout as
    /// [`Self::Mixed`], every matrix kept in its own encoding, and a scale record per scaled NVFP4
    /// matrix.
    Nvfp4,
    /// **Dense `qwen3`** (`amd-qwen3-dense`, TF-P02-079): every layer full attention with Q/K
    /// norms, `Q5_K` and `Q6_K` matrices interleaved as they are stored, and a head tied to its
    /// `Q6_K` embedding — one source record, placed once.
    Qwen3Dense,
    /// **The Llama bidirectional encoders** (`amd-llama-bidirectional`, TF-P02-079, ADR-0016
    /// amendment of 2026-10-07): every layer kind 2 — attention with no mask — with two norms and
    /// no Q/K norm, every matrix `Q8_0` interleaved, a head tied to the `Q8_0` embedding, and the
    /// Llama-3 rotary divisors as one constant after the output norm.
    LlamaBidirectional,
    /// **The small Qwen3.5 hybrids** (`qwen35-hybrid`, ADR-0016 amendment of 2026-10-06): the
    /// mixed schedule's layers and roles, every matrix kept in its own format interleaved (`Q4_K`
    /// 7, `Q5_K` 121, `Q6_K` 8, `Q8_0` 6), and the head tied to its `Q6_K` embedding — one record,
    /// placed once.
    Qwen35Hybrid,
    /// The Gemma text encoder with full and sliding attention and per-layer inputs.
    GemmaEmbedding2,
    /// **The Quark W4A4 export of Qwen 3.8 27B** (`amd-qwen38-mxfp4`, ADR-0016 amendment of
    /// 2026-10-16): the mixed schedule's layers and roles, every matrix MXFP4 resident (code 95),
    /// the embedding and the head BF16 resident (code 71).
    Mxfp4,
}

/// **The rotary divisors' tensor**, which `amd-llama-bidirectional` keeps in the constants span
/// directly after the output norm and the engine finds among the sources by this name.
const ROTARY_DIVISORS: &str = "rope_freqs.weight";

impl ProducerProfile {
    /// Whether the profile is the mixed recurrence-and-attention schedule.
    const fn is_mixed(self) -> bool {
        match self {
            Self::Dense | Self::Qwen3Dense | Self::LlamaBidirectional | Self::GemmaEmbedding2 => {
                false
            }
            Self::Mixed | Self::Nvfp4 | Self::Qwen35Hybrid | Self::Mxfp4 => true,
        }
    }

    /// Whether planes are interleaved and every weight starts on a 256-byte boundary: everything
    /// but `amd-dense-native`.
    const fn interleaves(self) -> bool {
        !matches!(self, Self::Dense)
    }

    /// Whether the head is the embedding: one `token_embd.weight` record, placed once, and no
    /// `output.weight`.
    const fn ties_head(self) -> bool {
        matches!(
            self,
            Self::Qwen3Dense
                | Self::LlamaBidirectional
                | Self::Qwen35Hybrid
                | Self::GemmaEmbedding2
        )
    }

    /// Whether the head is the embedding for a file whose source records are `sources`: the
    /// profile's tie, except for a hybrid whose file stores an `output.weight` (Qwen 3.8 27B in the
    /// stock `Q4_K_M` mix, ADR-0016 amendment of 2026-10-17).
    fn ties_head_of(self, sources: &[ResidentMetadataSource]) -> bool {
        self.ties_head()
            && !(self == Self::Qwen35Hybrid
                && sources.iter().any(|source| source.name == "output.weight"))
    }

    /// The `layer_kind` layer `layer` declares: 0 full attention under a causal mask, 1 the mixed
    /// profiles' recurrence (every layer but each fourth), 2 full attention with no mask — every
    /// layer of the Llama bidirectional encoders.
    const fn layer_kind(self, layer: usize) -> u32 {
        match self {
            Self::Dense | Self::Qwen3Dense => 0,
            Self::Mixed | Self::Nvfp4 | Self::Qwen35Hybrid | Self::Mxfp4 => {
                if (layer + 1).is_multiple_of(4) { 0 } else { 1 }
            }
            Self::LlamaBidirectional => 2,
            Self::GemmaEmbedding2 => {
                if (layer + 1).is_multiple_of(6) {
                    2
                } else {
                    3
                }
            }
        }
    }
}

fn profile_kind(profile: &ProfileDescriptor) -> ServingResult<ProducerProfile> {
    match profile.name.as_str() {
        "amd-dense-native" => Ok(ProducerProfile::Dense),
        "amd-qwen38-mixed" => Ok(ProducerProfile::Mixed),
        "amd-qwen36-nvfp4" => Ok(ProducerProfile::Nvfp4),
        "amd-qwen3-dense" => Ok(ProducerProfile::Qwen3Dense),
        "amd-llama-bidirectional" => Ok(ProducerProfile::LlamaBidirectional),
        "qwen35-hybrid" => Ok(ProducerProfile::Qwen35Hybrid),
        "amd-gemma-embedding2" => Ok(ProducerProfile::GemmaEmbedding2),
        "amd-qwen38-mxfp4" => Ok(ProducerProfile::Mxfp4),
        _ => Err(refusal(
            "the admitted profile has no bounded serving conversion producer",
        )),
    }
}

fn architecture_name(profile: ProducerProfile) -> &'static str {
    match profile {
        ProducerProfile::Dense | ProducerProfile::LlamaBidirectional => "llama",
        ProducerProfile::Mixed
        | ProducerProfile::Nvfp4
        | ProducerProfile::Qwen35Hybrid
        | ProducerProfile::Mxfp4 => "qwen35",
        ProducerProfile::Qwen3Dense => "qwen3",
        ProducerProfile::GemmaEmbedding2 => "gemma-embedding2",
    }
}

fn schedule_class(profile: ProducerProfile) -> u32 {
    match profile {
        ProducerProfile::Dense => 0,
        ProducerProfile::Mixed
        | ProducerProfile::Nvfp4
        | ProducerProfile::Qwen3Dense
        | ProducerProfile::LlamaBidirectional
        | ProducerProfile::Qwen35Hybrid
        | ProducerProfile::GemmaEmbedding2
        | ProducerProfile::Mxfp4 => 1,
    }
}

fn regions(layers: usize, profile: ProducerProfile) -> ServingResult<Vec<ResidentRegionMetadata>> {
    let layer_count =
        u32::try_from(layers).map_err(|_| refusal("layer count exceeds manifest width"))?;
    let state_role = match profile {
        ProducerProfile::Dense
        | ProducerProfile::Qwen3Dense
        | ProducerProfile::LlamaBidirectional
        | ProducerProfile::GemmaEmbedding2 => 1,
        ProducerProfile::Mixed
        | ProducerProfile::Nvfp4
        | ProducerProfile::Qwen35Hybrid
        | ProducerProfile::Mxfp4 => 3,
    };
    Ok(vec![
        ResidentRegionMetadata {
            region_ordinal: 0,
            region_kind: 0,
            state_role,
            layer_start: 0,
            layer_count,
        },
        ResidentRegionMetadata {
            region_ordinal: 1,
            region_kind: 1,
            state_role,
            layer_start: 0,
            layer_count,
        },
    ])
}

/// **The temporary bridges a backend crosses until its kernel lands** (owner rule of 2026-11-13:
/// every release keeps its own quantization, and a backend without the native product computes the
/// nearest it has). Each names one road from a release's encoding to an existing resident step,
/// converted at load; a backend declares a bridge only while its product is missing and drops it in
/// the slice that lands the kernel. Applied to the NVFP4 profile's matrices alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightBridges {
    /// `fp8-e4m3-channel` matrices taken as the resident `Q8_0` step
    /// ([`fp8_channel_q8_0_row`]: the bytes the 2026-11-12 file stored), not the resident FP8 step.
    pub fp8_channel_to_q8_0: bool,
    /// BF16 matrices taken as the resident `Q8_0` step ([`bf16_q8_0_row`]), not the resident BF16
    /// step.
    pub bf16_to_q8_0: bool,
}

impl WeightBridges {
    /// No bridge: every matrix resident in its release's own encoding.
    pub const NONE: Self = Self {
        fp8_channel_to_q8_0: false,
        bf16_to_q8_0: false,
    };
}

/// **The source encodings a backend's encoders compute as released**, read from its product table
/// ([`ProductTable::native`]) and passed to the producer beside the [`WeightBridges`]: no bridge, the release's own
/// encoding resident where the backend's row lists it, and a refusal by name elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeEncodings {
    /// The dense `qwen3` encoder's `BF16` matrices and embedding, resident as the `BF16` step.
    pub qwen3_encoder_bf16: bool,
}

impl NativeEncodings {
    /// No declaration: a release no backend declares is refused by name.
    pub const NONE: Self = Self {
        qwen3_encoder_bf16: false,
    };
}

/// **The bridges applied to a profile's records**: each FP8 channel or BF16 matrix of the NVFP4
/// profile a bridge covers is laid out as the resident `Q8_0` step its rows convert to, the rest
/// stay as [`destination_layout`] laid them out. Run on both passes' records alike.
fn bridge_sources(
    sources: &mut [ResidentMetadataSource],
    profile: ProducerProfile,
    bridges: WeightBridges,
) -> ServingResult<()> {
    if profile != ProducerProfile::Nvfp4 {
        return Ok(());
    }
    for source in sources.iter_mut() {
        let bridged = match source.source_encoding {
            FP8_CHANNEL_SOURCE => bridges.fp8_channel_to_q8_0,
            1 => bridges.bf16_to_q8_0,
            _ => false,
        };
        if !bridged {
            continue;
        }
        let layout = destination_layout(&source.name, &source.source_dimensions, 9, profile)?;
        source.destination_length = layout.length;
        source.destination_rows = layout.rows;
        source.destination_columns = layout.columns;
        source.destination_groups = layout.groups;
        source.destination_encoding = layout.encoding;
        source.destination_group_shift = layout.group_shift;
        source.destination_row_padding = layout.row_padding;
        source.destination_block_bytes = layout.block_bytes;
        source.destination_alignment = layout.alignment;
    }
    Ok(())
}

fn source_records(
    model: &AdmittedModel,
    snapshot: &AdmittedModelSnapshot,
    descriptors: &[TensorDescriptor],
    profile: ProducerProfile,
    native: NativeEncodings,
) -> ServingResult<Vec<ResidentMetadataSource>> {
    let mut sources = Vec::with_capacity(descriptors.len());
    for descriptor in manifest_descriptors(descriptors, profile) {
        // Admission's own digest of these bytes, from the stream that hashed the whole file.
        sources.push(source_record(
            descriptor,
            descriptors,
            profile,
            model.source_data_offset(),
            snapshot.source().clone(),
            model.tensor_source_hash(&descriptor.name)?,
            native,
        )?);
    }
    sources.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    Ok(sources)
}

/// One source record, laid out for `profile`; its span and offset are assigned later. `all` is the
/// file's whole directory, which an affine record's layout reads its width and group from.
fn source_record(
    descriptor: &TensorDescriptor,
    all: &[TensorDescriptor],
    profile: ProducerProfile,
    data_offset: u64,
    artifact_hash: ContentHash,
    content_hash: ContentHash,
    native: NativeEncodings,
) -> ServingResult<ResidentMetadataSource> {
    let source_encoding = source_encoding(descriptor, profile, native)?;
    let layout = if reads_affine(profile) && affine_sidecar(&descriptor.name) {
        sidecar_layout()
    } else if source_encoding == MLX_AFFINE_SOURCE {
        affine_layout(descriptor, all)?
    } else {
        destination_layout(
            &descriptor.name,
            &descriptor.dimensions,
            source_encoding,
            profile,
        )?
    };
    Ok(ResidentMetadataSource {
        name: descriptor.name.clone(),
        source_artifact_hash: artifact_hash,
        source_byte_offset: data_offset
            .checked_add(descriptor.relative_offset)
            .ok_or_else(|| refusal("source offset overflow"))?,
        source_byte_length: descriptor.byte_len,
        source_dimensions: descriptor.dimensions.clone(),
        source_encoding,
        source_content_hash: content_hash,
        destination_span: 0,
        destination_offset: 0,
        destination_length: layout.length,
        destination_rows: layout.rows,
        destination_columns: layout.columns,
        destination_groups: layout.groups,
        destination_encoding: layout.encoding,
        destination_group_shift: layout.group_shift,
        destination_row_padding: layout.row_padding,
        destination_block_bytes: layout.block_bytes,
        destination_alignment: layout.alignment,
    })
}

/// **The largest group scale an NVFP4 product can hold** (exclusive): `E4M3 · scale2` is multiplied
/// by `2^14` before it becomes a half-precision number, so it must stay below
/// `65504 / 16384 ≈ 3.998`, which is a weight of magnitude up to twenty-four. Checked on the host
/// before anything is uploaded; the product itself has no branch for it.
const NVFP4_GROUP_SCALE_CEILING: f32 = 3.99;

/// The largest value an unsigned E4M3 byte admitted by the transcoder (below `0x7f`) can take.
const NVFP4_LARGEST_BLOCK_SCALE: f32 = 448.0;

/// **Refuses an NVFP4 model whose group scales the half-precision product cannot represent.**
///
/// For a scaled matrix the bound follows from its scale alone whenever `448 · scale2` is below the
/// ceiling, which is every scaled matrix of the admitted file (the largest scale2 is `5.1e-4`). An
/// unscaled one (`attn_qkv`, scale2 = 1) — or a scaled one past that bound — has its block scale
/// bytes read, four in every thirty-six, and its largest is compared instead. The admitted file's
/// largest group scale is `0.227`.
fn nvfp4_group_scales_fit(
    model: &AdmittedModel,
    sources: &[ResidentMetadataSource],
) -> ServingResult<()> {
    let original_source = model.source().payload_source();
    check_group_scales(sources, &|name, offset, target| {
        AdmittedTensor::of(original_source, name)?.read_into(offset, target)
    })
}

/// Reads `target.len()` bytes of the named tensor from a tensor-relative offset.
type TensorReader<'a> = dyn Fn(&str, u64, &mut [u8]) -> ServingResult<()> + Sync + 'a;

/// [`nvfp4_group_scales_fit`] over any reader of a tensor's bytes by name, so the wiring — which
/// sources are checked, where their scale comes from, when the bytes are scanned — is testable
/// without a model file.
fn check_group_scales(
    sources: &[ResidentMetadataSource],
    read: &TensorReader<'_>,
) -> ServingResult<()> {
    let checked: Vec<usize> = (0..sources.len())
        .filter(|index| {
            sources
                .get(*index)
                .is_some_and(|source| source.source_encoding == 5)
        })
        .collect();
    parallel_each(&checked, |index, scratch| {
        let source = sources
            .get(index)
            .ok_or_else(|| refusal("source index".to_owned()))?;
        let scale2 = match source.name.strip_suffix(".weight") {
            Some(stem) if source_index(sources, &format!("{stem}.scale")).is_ok() => {
                let mut word = [0_u8; 4];
                read(&format!("{stem}.scale"), 0, &mut word)?;
                f32::from_le_bytes(word)
            }
            _ => 1.0,
        };
        if group_scales_fit(&source.name, scale2, None)? {
            return Ok(());
        }
        let largest = largest_block_scale(
            &|offset, target| read(&source.name, offset, target),
            source.source_byte_length,
            &mut scratch.source,
        )?;
        group_scales_fit(&source.name, scale2, Some(largest)).map(|_| ())
    })?;
    Ok(())
}

/// The largest E4M3 block-scale byte of an NVFP4 tensor of `length` bytes, read through `read` in
/// windows of whole 36-byte blocks: the first four bytes of every block, and nothing else.
fn largest_block_scale(
    read: &dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    length: u64,
    buffer: &mut [u8],
) -> ServingResult<u8> {
    const BLOCK: usize = NVFP4_STEP_BYTES / 4;
    if !length.is_multiple_of(BLOCK as u64) {
        return Err(refusal("an NVFP4 tensor is a whole number of blocks"));
    }
    let window = SOURCE_CHUNK_BYTES.min(buffer.len()) / BLOCK * BLOCK;
    if window == 0 {
        return Err(refusal("the NVFP4 scan buffer holds no block"));
    }
    let mut largest = 0_u8;
    let mut offset = 0_u64;
    while offset < length {
        let size = usize::try_from((length - offset).min(window as u64))
            .map_err(|_| refusal("NVFP4 scan window".to_owned()))?;
        let bytes = buffer
            .get_mut(..size)
            .ok_or_else(|| refusal("NVFP4 scan exceeds producer buffer"))?;
        read(offset, bytes)?;
        for block in bytes.as_chunks::<BLOCK>().0 {
            for scale in block.iter().take(4) {
                largest = largest.max(*scale);
            }
        }
        offset += size as u64;
    }
    Ok(largest)
}

/// **The rule itself**, apart from the reading: whether a tensor of per-tensor scale `scale2` can
/// hold every group scale the product will form. With `largest` unknown, answers whether the bound
/// follows from the scale alone (`Ok(false)` when the bytes must be read); with the largest block
/// scale byte read, answers `Ok(true)` or refuses.
fn group_scales_fit(name: &str, scale2: f32, largest: Option<u8>) -> ServingResult<bool> {
    if !(scale2.is_finite() && scale2 > 0.0) {
        return Err(refusal(format!(
            "tensor {name} has a per-tensor scale of {scale2}, which is not a positive number"
        )));
    }
    let Some(largest) = largest else {
        return Ok(NVFP4_LARGEST_BLOCK_SCALE * scale2 < NVFP4_GROUP_SCALE_CEILING);
    };
    let value = e4m3_value(largest) * scale2;
    if value >= NVFP4_GROUP_SCALE_CEILING {
        return Err(refusal(format!(
            "tensor {name} has a group scale of {value}, past the {NVFP4_GROUP_SCALE_CEILING} the \
             half-precision NVFP4 product holds"
        )));
    }
    Ok(true)
}

/// An unsigned E4M3 byte's value: `(1 + m/8) · 2^(e-7)`, or `m · 2^-9` when the exponent is zero.
fn e4m3_value(byte: u8) -> f32 {
    let exponent = i32::from((byte >> 3) & 0x0f);
    let mantissa = f32::from(byte & 0x07);
    if exponent == 0 {
        mantissa * 2_f32.powi(-9)
    } else {
        (1.0 + mantissa / 8.0) * 2_f32.powi(exponent - 7)
    }
}

/// The blocks of a file that are multi-token-prediction heads: every block holding a `nextn.*`
/// tensor. They sit after the decoder's last layer (`tenta_model_formats::read_shape` does not count
/// them), and only a speculative drafter reads them.
fn prediction_blocks(descriptors: &[TensorDescriptor]) -> Vec<usize> {
    let mut blocks: Vec<usize> = descriptors
        .iter()
        .filter_map(|descriptor| {
            let (ordinal, rest) = descriptor.name.strip_prefix("blk.")?.split_once('.')?;
            rest.starts_with("nextn.")
                .then(|| ordinal.parse::<usize>().ok())
                .flatten()
        })
        .collect();
    blocks.sort_unstable();
    blocks.dedup();
    blocks
}

/// **The tensors of a file that become source records under `profile`**: every one but those
/// [`left_out`] names. The one selection both passes over the file take — the sequential pass after
/// admission and the pass overlapped with it — so the two cannot convert different sets.
fn manifest_descriptors(
    descriptors: &[TensorDescriptor],
    profile: ProducerProfile,
) -> impl Iterator<Item = &TensorDescriptor> {
    let prediction = prediction_blocks(descriptors);
    descriptors
        .iter()
        .filter(move |descriptor| !left_out(&descriptor.name, profile, &prediction))
}

/// **Whether `profile` leaves a tensor of the file out of the manifest**: a listwise reranker's two
/// projector matrices under the dense `qwen3` profile, the Nemotron reranker's score row under the
/// Llama bidirectional profile, and, for the NVFP4 profile only, these three: a matrix's activation
/// scale (`*.input_scale`, the W4A4 recipe's, which weight-only inference never reads), an FP8
/// matrix's channel scale (`*.weight_scale`, read with its codes) and any tensor of a prediction
/// block (the Qwen3.5 hybrid profile leaves out the prediction block alone). Every other tensor becomes a source record, so a tensor no profile
/// role names reaches the metadata validator and is refused there rather than dropped here.
fn left_out(name: &str, profile: ProducerProfile, prediction: &[usize]) -> bool {
    // A listwise reranker's projector is a head on the host, read from the admitted file by the
    // encoder port; it never reaches the device (TF-P02-079 slice 4).
    if profile == ProducerProfile::Qwen3Dense {
        return matches!(name, "projector.0.weight" | "projector.2.weight");
    }
    // The Nemotron reranker's one-row score head (`[2048, 1]`, F32) is applied by the serving host
    // to the pooled hidden state, read from the admitted file; the device never reads it, so it is
    // not a resident source (ADR-0016 amendment of 2026-10-07). Admission has already refused it
    // in the embedding model's file, which declares no score head.
    if profile == ProducerProfile::LlamaBidirectional {
        return name == "cls.output.weight";
    }
    if profile == ProducerProfile::GemmaEmbedding2 {
        // The host's 512 to 768 projection, and the two sidecars an MLX file stores beside it.
        return matches!(name, "output.weight" | "output.scales" | "output.biases");
    }
    if !matches!(
        profile,
        ProducerProfile::Nvfp4 | ProducerProfile::Qwen35Hybrid
    ) {
        return false;
    }
    // An FP8 matrix's channel scale is read by its codes' conversion and checked there against
    // admission's digest; the resident `Q8_0` step it becomes holds every scale it needs.
    if profile == ProducerProfile::Nvfp4
        && (name.ends_with(".input_scale") || name.ends_with(".weight_scale"))
    {
        return true;
    }
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(ordinal, _)| ordinal.parse::<usize>().ok())
        .is_some_and(|block| prediction.contains(&block))
}

fn source_encoding(
    descriptor: &TensorDescriptor,
    profile: ProducerProfile,
    native: NativeEncodings,
) -> ServingResult<u32> {
    match descriptor.quantization {
        crate::QuantizationType::F32 => Ok(0),
        // **An exact MLX file's three tensors a matrix** (ADR-0016 amendment of 2026-10-07, MLX
        // serving): its code words, carried as `I32`, are the family's source code; its scales and
        // biases keep their own dtype's fixed code. Which settings and names are admitted is the
        // codec's to say.
        crate::QuantizationType::I32 if reads_affine(profile) => Ok(MLX_AFFINE_SOURCE),
        crate::QuantizationType::Bf16
            if reads_affine(profile) && affine_sidecar(&descriptor.name) =>
        {
            Ok(1)
        }
        crate::QuantizationType::F16
            if reads_affine(profile) && affine_sidecar(&descriptor.name) =>
        {
            Ok(2)
        }
        crate::QuantizationType::Q4K => Ok(3),
        crate::QuantizationType::Q6K => Ok(4),
        crate::QuantizationType::Q5K
            if matches!(
                profile,
                ProducerProfile::Qwen3Dense
                    | ProducerProfile::Qwen35Hybrid
                    | ProducerProfile::GemmaEmbedding2
            ) =>
        {
            Ok(tenta_core_types::encoding_code::Q5_K_SOURCE)
        }
        crate::QuantizationType::Nvfp4 if profile == ProducerProfile::Nvfp4 => Ok(5),
        // **FP8 E4M3 codes carried as `I8`** beside their `BF16` channel scale (`fp8-e4m3-channel`,
        // ADR-0016 amendment of 2026-11-12, owner decision of 2026-11-13).
        crate::QuantizationType::I8 if profile == ProducerProfile::Nvfp4 => Ok(FP8_CHANNEL_SOURCE),
        // The Quark export (ADR-0016 amendment of 2026-10-16): ggml `MXFP4` matrices and the BF16
        // embedding and head.
        crate::QuantizationType::Mxfp4 if profile == ProducerProfile::Mxfp4 => {
            Ok(tenta_core_types::encoding_code::MXFP4_SOURCE)
        }
        crate::QuantizationType::Bf16 if profile == ProducerProfile::Mxfp4 => Ok(1),
        // The release's 16-bit matrices kept 16-bit (owner rule of 2026-11-13): the embedding and
        // the recurrence gates of the NVFP4 file converted from safetensors.
        crate::QuantizationType::Bf16 if profile == ProducerProfile::Nvfp4 => Ok(1),
        // **A dense `qwen3` encoder kept as released** (`Qwen3Reranker4BBf16`, owner decision of 2026-12-02): its
        // matrices are the resident `BF16` step where the backend's encoder declares the product
        // (its product table's row, [`ProductTable::native`]); the file exists to compare identical weights, so it crosses no `Q8_0`
        // bridge, and elsewhere the load is refused by name.
        crate::QuantizationType::Bf16 if profile == ProducerProfile::Qwen3Dense => {
            if native.qwen3_encoder_bf16 {
                Ok(1)
            } else {
                Err(refusal(format!(
                    "{} {}",
                    descriptor.name, QWEN3_BF16_ENCODER_NOT_LANDED
                )))
            }
        }
        // A dense `qwen3` file converted from a pinned 16-bit release stores every matrix as
        // `Q8_0` (ADR-0016 amendment of 2026-10-06), and so does a converted Llama bidirectional
        // encoder (amendment of 2026-10-07).
        crate::QuantizationType::Q8_0
            if (profile.is_mixed() && profile != ProducerProfile::Mxfp4)
                || matches!(
                    profile,
                    ProducerProfile::Qwen3Dense
                        | ProducerProfile::LlamaBidirectional
                        | ProducerProfile::GemmaEmbedding2
                ) =>
        {
            Ok(9)
        }
        _ => Err(refusal(format!(
            "producer cannot convert tensor {} from its admitted encoding",
            descriptor.name
        ))),
    }
}

/// **Why a dense `qwen3` encoder with `BF16` matrices is admitted and not loaded on this backend**: the file keeps
/// every weight as released, and the backend does not declare the `BF16` product of the dense `qwen3` encoder
/// (its product table's row, [`ProductTable::native`]); a bridge to `Q8_0` would make it a different model from the one it is compared
/// against.
pub const QWEN3_BF16_ENCODER_NOT_LANDED: &str = "is BF16 as released, and this backend does not declare the dense \
     qwen3 encoder's BF16 product: the file is admitted by identity and tokenizer, and its load is refused rather than \
     bridged to Q8_0 (Qwen3Reranker4BBf16)";

struct DestinationLayout {
    encoding: u32,
    rows: u32,
    columns: u32,
    groups: u32,
    group_shift: u32,
    row_padding: u32,
    block_bytes: u32,
    alignment: u64,
    length: u64,
}

/// **Whether a profile reads MLX affine files** (ADR-0016 amendment of 2026-10-07): the dense
/// `qwen3` encoders, and the Gemma text encoder since its version 3 (TF-P02-089).
const fn reads_affine(profile: ProducerProfile) -> bool {
    matches!(
        profile,
        ProducerProfile::Qwen3Dense | ProducerProfile::GemmaEmbedding2
    )
}

/// Whether a tensor of an affine-reading profile's file is an MLX affine weight's scales or biases:
/// the only tensors of the profile with those suffixes.
fn affine_sidecar(name: &str) -> bool {
    name.ends_with(".scales") || name.ends_with(".biases")
}

/// **A sidecar's record owns no destination** (ADR-0016 amendment of 2026-10-07, MLX serving): its
/// codes' encoding and alignment and nothing else; it is placed at its codes' offset.
const fn sidecar_layout() -> DestinationLayout {
    DestinationLayout {
        encoding: MLX_AFFINE_RESIDENT,
        rows: 0,
        columns: 0,
        groups: 0,
        group_shift: 0,
        row_padding: 0,
        block_bytes: 0,
        alignment: 256,
        length: 0,
    }
}

/// **The width an affine matrix's rows have, read off the file's own directory.**
///
/// The code words a row holds do not say it: four bits over 1024 columns and eight over 512 are
/// the same words. The declared shape does, but the overlapped pass runs before the shape is read,
/// and both passes must lay a record out alike. So the width is the one the block's other tensors
/// define — the model width is the output norm's length, the attention output's input is the
/// query projection's rows, the down projection's input is the gate's rows — and the codec then
/// holds every record's width to the declared shape, refusing a file whose tensors disagree.
fn affine_columns(name: &str, all: &[TensorDescriptor]) -> ServingResult<u64> {
    let dimension = |name: &str, index: usize| {
        all.iter()
            .find(|descriptor| descriptor.name == name)
            .and_then(|descriptor| descriptor.dimensions.get(index).copied())
            .ok_or_else(|| refusal(format!("affine tensor {name} has no dimension {index}")))
    };
    if matches!(name, "token_embd.weight" | "per_layer_model_proj.weight") {
        return dimension("output_norm.weight", 0);
    }
    let (layer, suffix) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .ok_or_else(|| refusal(format!("affine tensor {name} is not a matrix")))?;
    match suffix {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "ffn_gate.weight"
        | "ffn_up.weight" | "inp_gate.weight" | "proj.weight" => dimension("output_norm.weight", 0),
        "attn_output.weight" => dimension(&format!("blk.{layer}.attn_q.weight"), 1),
        "ffn_down.weight" => dimension(&format!("blk.{layer}.ffn_gate.weight"), 1),
        _ => Err(refusal(format!("affine tensor {name} is not a matrix"))),
    }
}

/// **An affine codes record's setting**: its width ([`affine_columns`]) and its own and its
/// scales' dimensions, by the codec's own reading.
fn affine_of(
    descriptor: &TensorDescriptor,
    all: &[TensorDescriptor],
) -> ServingResult<(AffineResident, u64)> {
    let columns = affine_columns(&descriptor.name, all)?;
    let (scales, _) = affine_sidecar_names(&descriptor.name)
        .ok_or_else(|| refusal(format!("affine tensor {} is not a matrix", descriptor.name)))?;
    let scales = all
        .iter()
        .find(|candidate| candidate.name == scales)
        .ok_or_else(|| refusal(format!("affine tensor {} has no scales", descriptor.name)))?;
    let layout = affine_setting(columns, &descriptor.dimensions, &scales.dimensions)
        .map_err(|error| refusal(format!("affine tensor {}: {error}", descriptor.name)))?;
    Ok((layout, columns))
}

/// The D3 destination of an affine codes record: `rows` padded to 128, interleaved in 32s, one
/// step of its setting every 128 columns.
fn affine_layout(
    descriptor: &TensorDescriptor,
    all: &[TensorDescriptor],
) -> ServingResult<DestinationLayout> {
    let (layout, columns) = affine_of(descriptor, all)?;
    let rows = *descriptor
        .dimensions
        .get(1)
        .ok_or_else(|| refusal("affine rows are missing"))?;
    let stored_rows = round_up(rows, AFFINE_ROW_PADDING as u64)?;
    let step = layout.step_bytes() as u64;
    if columns % AFFINE_STEP_COLUMNS as u64 != 0 {
        return Err(refusal("affine columns are not whole steps"));
    }
    let length = stored_rows
        .checked_mul(columns / AFFINE_STEP_COLUMNS as u64)
        .and_then(|value| value.checked_mul(step))
        .ok_or_else(|| refusal("destination length overflow"))?;
    Ok(DestinationLayout {
        encoding: MLX_AFFINE_RESIDENT,
        rows: u32::try_from(stored_rows)
            .map_err(|_| refusal("destination rows exceed manifest width"))?,
        columns: u32::try_from(columns)
            .map_err(|_| refusal("destination columns exceed manifest width"))?,
        groups: u32::try_from(rows.div_ceil(INTERLEAVE_ROWS as u64))
            .map_err(|_| refusal("destination groups exceed manifest width"))?,
        group_shift: 5,
        row_padding: u32::try_from(stored_rows - rows)
            .map_err(|_| refusal("destination padding exceeds manifest width"))?,
        block_bytes: u32::try_from(step)
            .map_err(|_| refusal("destination block width exceeds manifest width"))?,
        alignment: 256,
        length,
    })
}

fn destination_layout(
    name: &str,
    dimensions: &[u64],
    source_encoding: u32,
    profile: ProducerProfile,
) -> ServingResult<DestinationLayout> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, value| product.checked_mul(*value))
        .ok_or_else(|| refusal("tensor dimensions overflow"))?;
    if source_encoding == 0 {
        return Ok(DestinationLayout {
            encoding: 0,
            rows: u32::try_from(product)
                .map_err(|_| refusal("constant rows exceed manifest width"))?,
            columns: 1,
            groups: 0,
            group_shift: 0,
            row_padding: 0,
            block_bytes: 4,
            alignment: 4,
            length: product
                .checked_mul(4)
                .ok_or_else(|| refusal("constant length overflow"))?,
        });
    }
    let columns = *dimensions
        .first()
        .ok_or_else(|| refusal("matrix columns are missing"))?;
    let rows = *dimensions
        .get(1)
        .ok_or_else(|| refusal("matrix rows are missing"))?;
    if columns == 0 || rows == 0 || columns % 256 != 0 {
        return Err(refusal("matrix dimensions are not block aligned"));
    }
    let encoding = match profile {
        ProducerProfile::Dense => source_encoding,
        // Every NVFP4 matrix keeps its encoding; a `Q8_0` one (the embedding, the recurrence gates)
        // is the resident `Q8_0` step, and so is an FP8 channel matrix, converted at load
        // ([`fp8_channel_q8_0_row`]) to the very bytes the file stored before it carried FP8.
        ProducerProfile::Nvfp4 => match source_encoding {
            5 => 5,
            9 => 6,
            // **The release's own encodings resident** (owner rule of 2026-11-13): BF16 as the
            // resident BF16 step, an FP8 channel matrix as the resident FP8 step; a backend without
            // their product takes the temporary `Q8_0` bridge instead ([`bridge_sources`]).
            1 => tenta_core_types::encoding_code::BF16_RESIDENT,
            FP8_CHANNEL_SOURCE => FP8_CHANNEL_RESIDENT,
            _ => return Err(refusal("NVFP4 destination encoding is invalid")),
        },
        // **Every matrix keeps its own format, interleaved** — `Q5_K` as 121, `Q6_K` (the tied
        // embedding included) as 8.
        ProducerProfile::Qwen3Dense => match source_encoding {
            tenta_core_types::encoding_code::Q5_K_SOURCE => {
                tenta_core_types::encoding_code::Q5_K_RESIDENT
            }
            4 => 8,
            9 => 6,
            // the release's `BF16`, where the backend declares the product ([`NativeEncodings`])
            1 => tenta_core_types::encoding_code::BF16_RESIDENT,
            _ => return Err(refusal("qwen3 destination encoding is invalid")),
        },
        // Every matrix, the tied embedding included, is the resident `Q8_0` step.
        ProducerProfile::LlamaBidirectional => match source_encoding {
            9 => 6,
            _ => {
                return Err(refusal(
                    "Llama bidirectional destination encoding is invalid",
                ));
            }
        },
        // **Every matrix keeps its own format, interleaved**; the embedding is the raw row-major
        // `Q4_K` (code 3), or the interleaved `Q8_0`, `Q6_K` (8) or `Q5_K` (121) step, each with
        // a gather of its own.
        ProducerProfile::GemmaEmbedding2 => {
            if name == "token_embd.weight" {
                match source_encoding {
                    9 => 6,
                    3 => 3,
                    4 => 8,
                    tenta_core_types::encoding_code::Q5_K_SOURCE => {
                        tenta_core_types::encoding_code::Q5_K_RESIDENT
                    }
                    _ => return Err(refusal("Gemma embedding destination encoding is invalid")),
                }
            } else {
                match source_encoding {
                    9 => 6,
                    3 => 7,
                    4 => 8,
                    tenta_core_types::encoding_code::Q5_K_SOURCE => {
                        tenta_core_types::encoding_code::Q5_K_RESIDENT
                    }
                    _ => return Err(refusal("Gemma destination encoding is invalid")),
                }
            }
        }
        // **Every matrix keeps its own format, interleaved**, the tied `Q6_K` embedding as 8.
        ProducerProfile::Qwen35Hybrid => match source_encoding {
            9 => 6,
            3 => 7,
            4 => 8,
            tenta_core_types::encoding_code::Q5_K_SOURCE => {
                tenta_core_types::encoding_code::Q5_K_RESIDENT
            }
            _ => return Err(refusal("hybrid destination encoding is invalid")),
        },
        ProducerProfile::Mxfp4 => match source_encoding {
            tenta_core_types::encoding_code::MXFP4_SOURCE => {
                tenta_core_types::encoding_code::MXFP4_RESIDENT
            }
            1 => tenta_core_types::encoding_code::BF16_RESIDENT,
            _ => return Err(refusal("MXFP4 destination encoding is invalid")),
        },
        ProducerProfile::Mixed => match name {
            "token_embd.weight" => 3,
            "output.weight" => 8,
            _ => match source_encoding {
                9 => 6,
                3 => 7,
                4 => 8,
                _ => return Err(refusal("mixed destination encoding is invalid")),
            },
        },
    };
    let (block_bytes, multiple, interleaved) = match (profile, encoding) {
        (ProducerProfile::Dense, 3) => (144_u64, 1_u64, false),
        (ProducerProfile::Dense, 4) => (210, 1, false),
        (ProducerProfile::Mixed, 3) => (144, 1, false),
        (ProducerProfile::Mixed, 6) => (272, 128, true),
        (ProducerProfile::Mixed, 7) => (144, 256, true),
        (ProducerProfile::Mixed, 8) => (210, 128, true),
        (ProducerProfile::Nvfp4, 5) => (144, 128, true),
        (ProducerProfile::Nvfp4, 6) => (272, 128, true),
        (ProducerProfile::Nvfp4, tenta_core_types::encoding_code::BF16_RESIDENT) => {
            (tenta_execution_artifact::BF16_STEP_BYTES as u64, 128, true)
        }
        (ProducerProfile::Nvfp4, FP8_CHANNEL_RESIDENT) => {
            (FP8_CHANNEL_STEP_BYTES as u64, 128, true)
        }
        (ProducerProfile::Mxfp4, tenta_core_types::encoding_code::MXFP4_RESIDENT) => {
            (tenta_execution_artifact::MXFP4_STEP_BYTES as u64, 128, true)
        }
        (ProducerProfile::Mxfp4, tenta_core_types::encoding_code::BF16_RESIDENT) => {
            (tenta_execution_artifact::BF16_STEP_BYTES as u64, 128, true)
        }
        (ProducerProfile::Qwen3Dense, 6) => (272, 128, true),
        (ProducerProfile::Qwen3Dense, 8) => (210, 128, true),
        (ProducerProfile::Qwen3Dense, tenta_core_types::encoding_code::Q5_K_RESIDENT) => {
            (176, 128, true)
        }
        (ProducerProfile::Qwen3Dense, tenta_core_types::encoding_code::BF16_RESIDENT) => {
            (tenta_execution_artifact::BF16_STEP_BYTES as u64, 128, true)
        }
        (ProducerProfile::LlamaBidirectional | ProducerProfile::GemmaEmbedding2, 6) => {
            (272, 128, true)
        }
        (ProducerProfile::GemmaEmbedding2, 3) => (144, 1, false),
        (ProducerProfile::GemmaEmbedding2, 7) => (144, 256, true),
        (ProducerProfile::GemmaEmbedding2, 8) => (210, 128, true),
        (ProducerProfile::GemmaEmbedding2, tenta_core_types::encoding_code::Q5_K_RESIDENT) => {
            (176, 128, true)
        }
        (ProducerProfile::Qwen35Hybrid, 6) => (272, 128, true),
        (ProducerProfile::Qwen35Hybrid, 7) => (144, 256, true),
        (ProducerProfile::Qwen35Hybrid, 8) => (210, 128, true),
        (ProducerProfile::Qwen35Hybrid, tenta_core_types::encoding_code::Q5_K_RESIDENT) => {
            (176, 128, true)
        }
        _ => return Err(refusal("destination encoding is invalid")),
    };
    let stored_rows = if interleaved {
        round_up(rows, multiple)?
    } else {
        rows
    };
    let length = stored_rows
        .checked_mul(columns / 256)
        .and_then(|value| value.checked_mul(block_bytes))
        .ok_or_else(|| refusal("destination length overflow"))?;
    // the resident FP8 channel step ends in an `f32` scale a stored row
    let length = if encoding == FP8_CHANNEL_RESIDENT {
        stored_rows
            .checked_mul(4)
            .and_then(|tail| length.checked_add(tail))
            .ok_or_else(|| refusal("destination length overflow"))?
    } else {
        length
    };
    Ok(DestinationLayout {
        encoding,
        rows: u32::try_from(stored_rows)
            .map_err(|_| refusal("destination rows exceed manifest width"))?,
        columns: u32::try_from(columns)
            .map_err(|_| refusal("destination columns exceed manifest width"))?,
        groups: u32::try_from(rows.div_ceil(32))
            .map_err(|_| refusal("destination groups exceed manifest width"))?,
        group_shift: u32::from(interleaved) * 5,
        row_padding: u32::try_from(stored_rows - rows)
            .map_err(|_| refusal("destination padding exceeds manifest width"))?,
        block_bytes: u32::try_from(block_bytes)
            .map_err(|_| refusal("destination block width exceeds manifest width"))?,
        alignment: 256,
        length,
    })
}

fn source_index(sources: &[ResidentMetadataSource], name: &str) -> ServingResult<u32> {
    sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .map_err(|_| refusal(format!("source tensor {name} is missing")))
        .and_then(|index| {
            u32::try_from(index).map_err(|_| refusal("source index exceeds manifest width"))
        })
}

fn assign_layout(
    sources: &mut [ResidentMetadataSource],
    layers: usize,
    profile: ProducerProfile,
) -> ServingResult<()> {
    let mut weight_offset = 0_u64;
    for layer in 0..layers {
        for role in plane_roles(profile, layer) {
            let name = tensor_name(profile, layer, *role)?;
            let source = source_mut(sources, &name)?;
            source.destination_span = 0;
            source.destination_offset = weight_offset;
            weight_offset = weight_offset
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("weight offset overflow"))?;
            place_sidecars(sources, &name)?;
            if profile.interleaves() {
                weight_offset = align_up(weight_offset, 256)?;
            }
        }
    }
    // A tied head has no record of its own: the embedding is placed once.
    let specials: &[&str] = if profile == ProducerProfile::GemmaEmbedding2 {
        &["per_layer_model_proj.weight", "token_embd.weight"]
    } else if profile.ties_head_of(sources) {
        &["token_embd.weight"]
    } else {
        &["output.weight", "token_embd.weight"]
    };
    for name in specials {
        let source = source_mut(sources, name)?;
        source.destination_span = 0;
        source.destination_offset = weight_offset;
        weight_offset = weight_offset
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("weight offset overflow"))?;
        place_sidecars(sources, name)?;
        if profile.interleaves() {
            weight_offset = align_up(weight_offset, 256)?;
        }
    }
    let mut constants_offset = 0_u64;
    for layer in 0..layers {
        for role in norm_roles(profile, layer, sources)? {
            let name = tensor_name(profile, layer, role)?;
            let source = source_mut(sources, &name)?;
            source.destination_span = 1;
            source.destination_offset = constants_offset;
            constants_offset = constants_offset
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constant offset overflow"))?;
        }
    }
    let source = source_mut(sources, "output_norm.weight")?;
    source.destination_span = 1;
    source.destination_offset = constants_offset;
    // The Llama-3 rotary divisors directly after the output norm (ADR-0016 amendment of
    // 2026-10-07).
    if matches!(
        profile,
        ProducerProfile::LlamaBidirectional | ProducerProfile::GemmaEmbedding2
    ) {
        constants_offset = constants_offset
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("constant offset overflow"))?;
        let source = source_mut(
            sources,
            if profile == ProducerProfile::GemmaEmbedding2 {
                "per_layer_proj_norm.weight"
            } else {
                ROTARY_DIVISORS
            },
        )?;
        source.destination_span = 1;
        source.destination_offset = constants_offset;
    }
    Ok(())
}

/// **An affine codes record's sidecars sit at its offset** in the weights span, owning nothing; a
/// record of any other encoding has none.
fn place_sidecars(sources: &mut [ResidentMetadataSource], codes: &str) -> ServingResult<()> {
    let source = source_mut(sources, codes)?;
    if source.source_encoding != MLX_AFFINE_SOURCE {
        return Ok(());
    }
    let offset = source.destination_offset;
    let (scales, biases) =
        affine_sidecar_names(codes).ok_or_else(|| refusal("affine codes name is invalid"))?;
    for name in [scales, biases] {
        let sidecar = source_mut(sources, &name)?;
        sidecar.destination_span = 0;
        sidecar.destination_offset = offset;
    }
    Ok(())
}

fn plane_roles(profile: ProducerProfile, layer: usize) -> &'static [u32] {
    match profile {
        ProducerProfile::GemmaEmbedding2 => &[0, 1, 2, 3, 9, 10, 11, 34, 35],
        ProducerProfile::Dense
        | ProducerProfile::Qwen3Dense
        | ProducerProfile::LlamaBidirectional => &[0, 1, 2, 3, 9, 10, 11],
        ProducerProfile::Mixed
        | ProducerProfile::Nvfp4
        | ProducerProfile::Qwen35Hybrid
        | ProducerProfile::Mxfp4
            if (layer + 1).is_multiple_of(4) =>
        {
            &[0, 1, 2, 3, 9, 10, 11]
        }
        ProducerProfile::Mixed
        | ProducerProfile::Nvfp4
        | ProducerProfile::Qwen35Hybrid
        | ProducerProfile::Mxfp4 => &[4, 5, 6, 7, 8, 9, 10, 11],
    }
}

/// The constants a layer carries, in constructor order. For the NVFP4 profile the norms are
/// followed by the per-tensor scale of each scaled NVFP4 plane, role `20 + r` for plane role `r`,
/// where the file holds one (`<plane>.scale`): a `Q8_0` plane and the recurrent `attn_qkv` carry
/// none (ADR-0016 amendment of 2026-11-12).
fn norm_roles(
    profile: ProducerProfile,
    layer: usize,
    sources: &[ResidentMetadataSource],
) -> ServingResult<Vec<u32>> {
    let roles: &[u32] = match profile {
        ProducerProfile::GemmaEmbedding2 => &[12, 13, 14, 15, 32, 33, 36, 37],
        ProducerProfile::Dense | ProducerProfile::LlamaBidirectional => &[12, 13],
        ProducerProfile::Qwen3Dense => &[12, 13, 14, 15],
        ProducerProfile::Mixed | ProducerProfile::Qwen35Hybrid | ProducerProfile::Mxfp4
            if (layer + 1).is_multiple_of(4) =>
        {
            &[12, 13, 14, 15, 38, 39]
        }
        ProducerProfile::Mixed | ProducerProfile::Qwen35Hybrid | ProducerProfile::Mxfp4 => {
            &[12, 13, 16, 17, 18, 19]
        }
        ProducerProfile::Nvfp4 if (layer + 1).is_multiple_of(4) => {
            &[12, 13, 14, 15, 20, 21, 22, 23, 29, 30, 31, 38, 39]
        }
        ProducerProfile::Nvfp4 => &[12, 13, 16, 17, 18, 19, 29, 30, 31],
    };
    let mut kept = Vec::with_capacity(roles.len());
    for role in roles {
        // a release's static cache scales (ADR-0050 amendment of 2026-12-16) and an NVFP4 plane's tensor scale are
        // kept where the file carries them
        let optional = matches!(*role, 38 | 39)
            || (*role >= 20 && *role <= 31 && profile == ProducerProfile::Nvfp4);
        if optional {
            let name = tensor_name(profile, layer, *role)?;
            if source_index(sources, &name).is_err() {
                continue;
            }
        }
        kept.push(*role);
    }
    Ok(kept)
}

fn tensor_name(profile: ProducerProfile, layer: usize, role: u32) -> ServingResult<String> {
    let suffix = match role {
        0 => "attn_q.weight",
        1 => "attn_k.weight",
        2 => "attn_v.weight",
        3 => "attn_output.weight",
        4 => "attn_qkv.weight",
        5 => "attn_gate.weight",
        6 => "ssm_alpha.weight",
        7 => "ssm_beta.weight",
        8 => "ssm_out.weight",
        9 => "ffn_gate.weight",
        10 => "ffn_up.weight",
        11 => "ffn_down.weight",
        12 => "attn_norm.weight",
        13 if matches!(
            profile,
            ProducerProfile::Dense
                | ProducerProfile::Qwen3Dense
                | ProducerProfile::LlamaBidirectional
                | ProducerProfile::GemmaEmbedding2
        ) =>
        {
            "ffn_norm.weight"
        }
        13 => "post_attention_norm.weight",
        14 => "attn_q_norm.weight",
        15 => "attn_k_norm.weight",
        16 => "ssm_norm.weight",
        17 => "ssm_conv1d.weight",
        18 => "ssm_a",
        19 => "ssm_dt.bias",
        20 if profile == ProducerProfile::Nvfp4 => "attn_q.scale",
        21 if profile == ProducerProfile::Nvfp4 => "attn_k.scale",
        22 if profile == ProducerProfile::Nvfp4 => "attn_v.scale",
        23 if profile == ProducerProfile::Nvfp4 => "attn_output.scale",
        29 if profile == ProducerProfile::Nvfp4 => "ffn_gate.scale",
        30 if profile == ProducerProfile::Nvfp4 => "ffn_up.scale",
        31 if profile == ProducerProfile::Nvfp4 => "ffn_down.scale",
        32 if profile == ProducerProfile::GemmaEmbedding2 => "post_attention_norm.weight",
        33 if profile == ProducerProfile::GemmaEmbedding2 => "post_ffw_norm.weight",
        34 if profile == ProducerProfile::GemmaEmbedding2 => "inp_gate.weight",
        35 if profile == ProducerProfile::GemmaEmbedding2 => "proj.weight",
        36 if profile == ProducerProfile::GemmaEmbedding2 => "post_norm.weight",
        37 if profile == ProducerProfile::GemmaEmbedding2 => "layer_output_scale.weight",
        38 => "attn_k.cache_scale",
        39 => "attn_v.cache_scale",
        _ => return Err(refusal("tensor role is not admitted")),
    };
    Ok(format!("blk.{layer}.{suffix}"))
}

fn source_mut<'a>(
    sources: &'a mut [ResidentMetadataSource],
    name: &str,
) -> ServingResult<&'a mut ResidentMetadataSource> {
    let index = sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .map_err(|_| refusal(format!("source tensor {name} is missing")))?;
    sources
        .get_mut(index)
        .ok_or_else(|| refusal("source index".to_owned()))
}

fn layers(
    sources: &[ResidentMetadataSource],
    layer_count: usize,
    profile: ProducerProfile,
) -> ServingResult<Vec<tenta_execution_artifact::ResidentLayerMetadata>> {
    let mut result = Vec::with_capacity(layer_count);
    for layer in 0..layer_count {
        let mut planes = Vec::with_capacity(plane_roles(profile, layer).len());
        for role in plane_roles(profile, layer) {
            planes.push(ResidentPlaneReference {
                field_role: *role,
                source_index: source_index(sources, &tensor_name(profile, layer, *role)?)?,
            });
        }
        let roles = norm_roles(profile, layer, sources)?;
        let mut norms = Vec::with_capacity(roles.len());
        for role in roles {
            let index = source_index(sources, &tensor_name(profile, layer, role)?)?;
            let source = sources
                .get(index as usize)
                .ok_or_else(|| refusal("norm source".to_owned()))?;
            norms.push(ResidentNormReference {
                field_role: role,
                source_index: index,
                destination_offset: source.destination_offset,
                destination_length: source.destination_length,
            });
        }
        result.push(tenta_execution_artifact::ResidentLayerMetadata {
            layer_ordinal: u32::try_from(layer).map_err(|_| refusal("layer index"))?,
            layer_kind: profile.layer_kind(layer),
            planes,
            norms,
        });
    }
    Ok(result)
}

struct ManifestInput<'a> {
    snapshot: &'a AdmittedModelSnapshot,
    binding: &'a BindingSchemaExpectation,
    sources: &'a [ResidentMetadataSource],
    /// The leaves of every source's destination bytes, in `sources` order.
    leaves: Vec<Vec<ChunkDigest>>,
    layout: ManifestLayout,
    metadata: &'a [u8],
    profile: ProducerProfile,
}

fn manifest(input: ManifestInput<'_>) -> ServingResult<ExecutionManifest> {
    let ManifestInput {
        snapshot,
        binding,
        sources,
        leaves,
        layout,
        metadata,
        profile,
    } = input;
    // Every hash below that names destination bytes is derived by `with_derived_hashes` from the
    // leaves: the tensor nodes from their leaves, the span nodes from the tensors and sections.
    let derived = |name: &str, version: u32| -> ServingResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(name, version).map_err(|error| refusal(error.to_string()))?,
            [0; 32],
        ))
    };
    let spans = vec![
        SpanDescriptor {
            ordinal: 0,
            kind: 0,
            arena_offset: 0,
            length: layout.weight_length,
            alignment: 256,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: 1,
            arena_offset: layout.constants_start,
            length: layout.constants_length,
            alignment: 256,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    if leaves.len() != sources.len() {
        return Err(refusal("a source has no destination leaves"));
    }
    let mut tensors = Vec::with_capacity(sources.len());
    for (source, chunks) in sources.iter().zip(leaves) {
        // A sidecar owns no destination bytes and has no manifest tensor.
        if is_affine_sidecar(source) {
            if !chunks.is_empty() {
                return Err(refusal(format!(
                    "affine sidecar {} has leaves",
                    source.name
                )));
            }
            continue;
        }
        tensors.push(ManifestTensorDescriptor {
            role: u32::from(source.source_encoding == 0),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: "gguf".to_owned(),
        });
    }
    tensors.sort_unstable_by(|left, right| match left.name.cmp(&right.name) {
        Ordering::Equal => left.role.cmp(&right.role),
        order => order,
    });
    let metadata_hash = hash_bytes("tentaforge-model-section", metadata)?;
    let state_role = if profile.is_mixed() { 3 } else { 1 };
    let mut manifest = ExecutionManifest {
        profile: snapshot.profile().clone(),
        model_snapshot_hash: snapshot.hash().clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: schedule_class(profile),
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: 1,
            span: 1,
            offset: layout.metadata_offset,
            length: u64::try_from(metadata.len()).map_err(|_| refusal("metadata length"))?,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions: vec![
            RegionDescriptor {
                ordinal: 0,
                kind: 0,
                section_start: 0,
                section_count: 1,
                state_role,
                hash: snapshot.hash().clone(),
            },
            RegionDescriptor {
                ordinal: 1,
                kind: 1,
                section_start: 0,
                section_count: 1,
                state_role,
                hash: snapshot.hash().clone(),
            },
        ],
    };
    manifest = manifest
        .with_derived_hashes()
        .map_err(|error| refusal(error.to_string()))?;
    if manifest
        .encode()
        .map_err(|error| refusal(error.to_string()))?
        .len()
        > MAX_MANIFEST_BYTES
    {
        return Err(refusal("manifest exceeds producer budget"));
    }
    Ok(manifest)
}

// ---- the one pass: conversion, source check and leaves ----------------------------------------

/// A worker's reused byte buffers: one source window and one converted group, each at most 1 MiB.
struct Scratch {
    source: Vec<u8>,
    group: Vec<u8>,
    /// An FP8 channel group's `Q8_0` rows between its codes and its resident step; taken by the
    /// first FP8 record a worker converts.
    q8: Vec<u8>,
}

impl Scratch {
    fn new() -> ServingResult<Self> {
        Ok(Self {
            source: bounded_buffer(SOURCE_CHUNK_BYTES)?,
            group: bounded_buffer(SOURCE_CHUNK_BYTES)?,
            q8: Vec::new(),
        })
    }
}

/// **The channel scale an FP8 codes record named `<stem>.weight` reads**: `<stem>.weight_scale`,
/// `BF16 [rows]` (ADR-0016 amendment of 2026-11-12).
fn channel_scale_name(codes: &str) -> ServingResult<String> {
    codes
        .strip_suffix(".weight")
        .map(|stem| format!("{stem}.weight_scale"))
        .ok_or_else(|| refusal(format!("FP8 tensor {codes} is not a .weight")))
}

/// The bytes an FP8 codes record's channel scale holds: two a row.
fn channel_scale_bytes(source: &ResidentMetadataSource) -> ServingResult<usize> {
    source
        .source_dimensions
        .get(1)
        .and_then(|rows| usize::try_from(*rows).ok())
        .and_then(|rows| rows.checked_mul(2))
        .ok_or_else(|| refusal(format!("FP8 tensor {} has no rows", source.name)))
}

/// **One FP8 channel row as `Q8_0` blocks** — the load-time conversion of a backend that computes no
/// FP8 weight product (ADR-0016 amendment of 2026-11-12, owner decision of 2026-11-13). Each weight
/// is `e4m3(code) · scale` in `f32` (a 4-bit significand by an 8-bit one, exact), and each 32 of
/// them one `Q8_0` block by `tenta_quant::encode_q8_0_block`: the arithmetic the converter ran when
/// the file stored these matrices as `Q8_0`, so a converted row is byte for byte what that file
/// held and the backend's answers do not move. A NaN code or a scale that is not a number is
/// refused.
pub fn fp8_channel_q8_0_row(codes: &[u8], scale: [u8; 2], out: &mut [u8]) -> ServingResult<()> {
    let scale = f32::from_bits(u32::from(u16::from_le_bytes(scale)) << 16);
    let (blocks, rest) = codes.as_chunks::<{ tenta_quant::Q8_0_ELEMENTS }>();
    let (targets, tail) = out.as_chunks_mut::<{ tenta_quant::Q8_0_BLOCK_BYTES }>();
    if !rest.is_empty() || !tail.is_empty() || blocks.len() != targets.len() || !scale.is_finite() {
        return Err(refusal(
            "an FP8 row that is not whole Q8_0 blocks under a finite scale",
        ));
    }
    for (block, target) in blocks.iter().zip(targets) {
        let values = block.map(|code| tenta_model_formats::e4m3_to_f32(code) * scale);
        *target = tenta_quant::encode_q8_0_block(&values)
            .ok_or_else(|| refusal("an FP8 weight that is not a number"))?;
    }
    Ok(())
}

/// **One BF16 row as `Q8_0` blocks** — the temporary bridge of a backend without the NVFP4
/// profile's BF16 products (owner rule of 2026-11-13): each 32 values one `Q8_0` block by
/// `tenta_quant::encode_q8_0_block`, the arithmetic the converter ran when the file stored the
/// release's 16-bit matrices as `Q8_0`. A value that is not a number is refused.
pub fn bf16_q8_0_row(values: &[u8], out: &mut [u8]) -> ServingResult<()> {
    let (blocks, rest) = values.as_chunks::<{ 2 * tenta_quant::Q8_0_ELEMENTS }>();
    let (targets, tail) = out.as_chunks_mut::<{ tenta_quant::Q8_0_BLOCK_BYTES }>();
    if !rest.is_empty() || !tail.is_empty() || blocks.len() != targets.len() {
        return Err(refusal("a BF16 row that is not whole Q8_0 blocks"));
    }
    for (block, target) in blocks.iter().zip(targets) {
        let pairs = block.as_chunks::<2>().0;
        let values: [f32; tenta_quant::Q8_0_ELEMENTS] = std::array::from_fn(|at| {
            pairs.get(at).map_or(f32::NAN, |pair| {
                f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16)
            })
        });
        *target = tenta_quant::encode_q8_0_block(&values)
            .ok_or_else(|| refusal("a BF16 weight that is not a number"))?;
    }
    Ok(())
}

/// **An FP8 channel record in its resident step** (code 199, owner rule of 2026-11-13): each group
/// of 32 rows step-major, a step a row's 256 codes as stored, padding rows `0x00`; then one `f32`
/// scale a stored row (the BF16 widened, exact; a padding row's `+0`). The layout of
/// `tenta_execution_artifact::FP8_CHANNEL_STEP_BYTES`.
fn convert_fp8_channel_resident(
    read: &dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    source: &ResidentMetadataSource,
    scales: &[u8],
    scratch: &mut Scratch,
    mut source_leaves: Option<&mut LeafSink>,
    emit: &mut dyn FnMut(&[u8]) -> ServingResult<()>,
) -> ServingResult<u64> {
    let width = |value: u32, what: &str| {
        usize::try_from(value).map_err(|_| refusal(format!("FP8 tensor {}: {what}", source.name)))
    };
    let columns = width(source.destination_columns, "columns")?;
    let stored = width(source.destination_rows, "rows")?;
    let real = stored
        .checked_sub(width(source.destination_row_padding, "padding")?)
        .ok_or_else(|| refusal("FP8 row padding underflow"))?;
    let steps = columns / FP8_CHANNEL_STEP_BYTES;
    let group_bytes = INTERLEAVE_ROWS * columns;
    if columns == 0
        || !columns.is_multiple_of(FP8_CHANNEL_STEP_BYTES)
        || !stored.is_multiple_of(INTERLEAVE_ROWS)
        || source.destination_block_bytes as usize != FP8_CHANNEL_STEP_BYTES
        || group_bytes > SOURCE_CHUNK_BYTES
        || scales.len() != real * 2
        || source.source_byte_length != (real * columns) as u64
    {
        return Err(refusal(format!(
            "FP8 tensor {} does not fit its resident step",
            source.name
        )));
    }
    let mut emitted = 0_u64;
    for group_start in (0..stored).step_by(INTERLEAVE_ROWS) {
        let rows = real.saturating_sub(group_start).min(INTERLEAVE_ROWS);
        let codes = scratch
            .source
            .get_mut(..rows * columns)
            .ok_or_else(|| refusal("an FP8 group exceeds the producer buffer"))?;
        if rows > 0 {
            read((group_start * columns) as u64, codes)?;
        }
        if let Some(leaves) = source_leaves.as_deref_mut() {
            leaves.push(codes);
        }
        let destination = scratch
            .group
            .get_mut(..group_bytes)
            .ok_or_else(|| refusal("an FP8 group exceeds the producer buffer"))?;
        destination.fill(0);
        for (row, codes) in codes.chunks_exact(columns).enumerate() {
            for (step, block) in codes
                .as_chunks::<FP8_CHANNEL_STEP_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let at = (step * INTERLEAVE_ROWS + row) * FP8_CHANNEL_STEP_BYTES;
                destination
                    .get_mut(at..at + FP8_CHANNEL_STEP_BYTES)
                    .ok_or_else(|| refusal("an FP8 step past its group"))?
                    .copy_from_slice(block);
            }
        }
        debug_assert_eq!(
            steps * INTERLEAVE_ROWS * FP8_CHANNEL_STEP_BYTES,
            group_bytes
        );
        emit(destination)?;
        emitted += group_bytes as u64;
    }
    let mut tail = bounded_buffer(stored * 4)?;
    let pairs = scales.as_chunks::<2>().0;
    for (row, target) in tail.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let value = pairs.get(row).map_or(0.0, |pair| {
            f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16)
        });
        if !value.is_finite() {
            return Err(refusal(format!(
                "FP8 tensor {}'s channel scale of row {row} is not a number",
                source.name
            )));
        }
        target.copy_from_slice(&value.to_le_bytes());
    }
    emit(&tail)?;
    emitted += tail.len() as u64;
    Ok(emitted)
}

/// Collects bytes, converted or a source's own, into ADR-0035 leaves, cut from the tensor's first byte.
pub(crate) struct LeafSink {
    buffer: Vec<u8>,
    filled: usize,
    leaves: Vec<ChunkDigest>,
}

impl LeafSink {
    pub(crate) fn new(length: u64) -> ServingResult<Self> {
        let count = tenta_execution_artifact::chunk_count(length)
            .map_err(|error| refusal(error.to_string()))?;
        let mut leaves = Vec::new();
        leaves
            .try_reserve_exact(count)
            .map_err(|_| refusal("leaf list allocation failed"))?;
        Ok(Self {
            buffer: bounded_buffer(LEAF_BYTES)?,
            filled: 0,
            leaves,
        })
    }

    pub(crate) fn push(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            if self.filled == 0 && bytes.len() >= LEAF_BYTES {
                let (leaf, rest) = bytes.split_at(LEAF_BYTES);
                self.leaves.push(Sha256::digest(leaf).into());
                bytes = rest;
                continue;
            }
            let take = (LEAF_BYTES - self.filled).min(bytes.len());
            let (head, rest) = bytes.split_at(take);
            if let Some(target) = self.buffer.get_mut(self.filled..self.filled + take) {
                target.copy_from_slice(head);
            }
            self.filled += take;
            bytes = rest;
            if self.filled == LEAF_BYTES {
                self.leaves.push(Sha256::digest(&self.buffer).into());
                self.filled = 0;
            }
        }
    }

    /// The digest of the `length` source bytes that were pushed, as admission takes it.
    pub(crate) fn source_digest(self, length: u64) -> ServingResult<[u8; 32]> {
        tenta_execution_artifact::source_tree_digest(length, &self.finish())
            .map_err(|error| refusal(error.to_string()))
    }

    pub(crate) fn finish(mut self) -> Vec<ChunkDigest> {
        if self.filled > 0 {
            let tail = self.buffer.get(..self.filled).unwrap_or_default();
            self.leaves.push(Sha256::digest(tail).into());
        }
        self.leaves
    }
}

/// **What an affine codes record reads besides its own bytes** (ADR-0016 amendment of 2026-10-07,
/// MLX serving): its two sidecars' records and where their bytes are read, tensor-relative.
struct AffineInputs<'a> {
    scales: &'a ResidentMetadataSource,
    biases: &'a ResidentMetadataSource,
    read_scales: &'a dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    read_biases: &'a dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
}

/// **Whether a record is affine codes laid out in D3**, converted with its two sidecars. Codes a profile keeps as stored
/// (`qwen4-exp` version 3, an MLX release's code words) are copied as every other stored record is, and their scales and
/// biases are sources of their own.
fn converts_affine(source: &ResidentMetadataSource) -> bool {
    source.source_encoding == MLX_AFFINE_SOURCE
        && source.destination_encoding == MLX_AFFINE_RESIDENT
}

/// The records of an affine codes record's two sidecars, in `sources`.
fn sidecars_of<'a>(
    sources: &'a [ResidentMetadataSource],
    codes: &ResidentMetadataSource,
) -> ServingResult<(&'a ResidentMetadataSource, &'a ResidentMetadataSource)> {
    let (scales, biases) =
        affine_sidecar_names(&codes.name).ok_or_else(|| refusal("affine codes name is invalid"))?;
    let find = |name: &str| {
        sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| refusal(format!("affine sidecar {name} is missing")))
    };
    Ok((find(&scales)?, find(&biases)?))
}

/// **One affine codes record into its D3 bytes**, a 32-row group at a time: the group's code
/// words, scales and biases read once each — cut into `source_leaves` (codes, scales, biases) when given —
/// and written by the codec's own group writer.
fn convert_affine(
    read: &dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    affine: &AffineInputs<'_>,
    source: &ResidentMetadataSource,
    scratch: &mut Scratch,
    mut source_leaves: Option<&mut [LeafSink; 3]>,
    emit: &mut dyn FnMut(&[u8]) -> ServingResult<()>,
) -> ServingResult<u64> {
    let columns = u64::from(source.destination_columns);
    let layout = affine_setting(
        columns,
        &source.source_dimensions,
        &affine.scales.source_dimensions,
    )
    .map_err(|error| refusal(format!("affine tensor {}: {error}", source.name)))?;
    let encoding = match affine.scales.source_encoding {
        0 => AffineScaleEncoding::F32,
        1 => AffineScaleEncoding::Bf16,
        2 => AffineScaleEncoding::F16,
        _ => return Err(refusal("affine scale encoding is invalid")),
    };
    let width = if encoding == AffineScaleEncoding::F32 {
        4
    } else {
        2
    };
    // **Every extent from the record's `u64` through `try_from`, every product checked** (MLX
    // confirmation review N-3): a 32-bit target must refuse what it cannot address, not truncate.
    let columns = usize::try_from(columns).map_err(|_| refusal("affine columns"))?;
    let rows = usize::try_from(*source.source_dimensions.get(1).unwrap_or(&0))
        .map_err(|_| refusal("affine rows"))?;
    let product = |left: usize, right: usize| {
        left.checked_mul(right)
            .ok_or_else(|| refusal(format!("affine tensor {} overflows", source.name)))
    };
    let row_codes = product(columns, layout.bits() as usize)? / 8;
    let row_pairs = product(columns / layout.group(), width)?;
    let steps = layout
        .steps(columns)
        .map_err(|error| refusal(error.to_string()))?;
    let group_bytes = INTERLEAVE_ROWS
        .checked_mul(steps)
        .and_then(|value| value.checked_mul(layout.step_bytes()))
        .ok_or_else(|| refusal("affine group length overflow"))?;
    let source_bytes = row_pairs
        .checked_mul(2)
        .and_then(|pairs| pairs.checked_add(row_codes))
        .and_then(|row| row.checked_mul(INTERLEAVE_ROWS))
        .ok_or_else(|| refusal(format!("affine tensor {} overflows", source.name)))?;
    let total = |per_row: usize| {
        product(rows, per_row).and_then(|bytes| {
            u64::try_from(bytes)
                .map_err(|_| refusal(format!("affine tensor {} overflows", source.name)))
        })
    };
    if source_bytes > SOURCE_CHUNK_BYTES
        || group_bytes > SOURCE_CHUNK_BYTES
        || affine.scales.source_byte_length != total(row_pairs)?
        || affine.biases.source_byte_length != total(row_pairs)?
        || source.source_byte_length != total(row_codes)?
    {
        return Err(refusal(format!(
            "affine tensor {} does not fit the producer's buffers or its sidecars",
            source.name
        )));
    }
    let destination_rows =
        usize::try_from(source.destination_rows).map_err(|_| refusal("affine rows"))?;
    // Every group below reads inside the `rows · row_codes` and `rows · row_pairs` bytes just held
    // to the record, so its offsets are within them.
    let offset = |start: usize, per_row: usize| {
        product(start, per_row).and_then(|bytes| {
            u64::try_from(bytes)
                .map_err(|_| refusal(format!("affine tensor {} overflows", source.name)))
        })
    };
    let mut emitted = 0_u64;
    for group_start in (0..destination_rows).step_by(INTERLEAVE_ROWS) {
        let actual_rows = rows.saturating_sub(group_start).min(INTERLEAVE_ROWS);
        let destination = scratch
            .group
            .get_mut(..group_bytes)
            .ok_or_else(|| refusal("destination group exceeds producer buffer"))?;
        if actual_rows == 0 {
            // a padding group: every byte the padding byte, which reads as scale and bias +0
            destination.fill(0);
        } else {
            let (words, rest) = scratch.source.split_at_mut(actual_rows * row_codes);
            let (scales, rest) = rest.split_at_mut(actual_rows * row_pairs);
            let biases = rest
                .get_mut(..actual_rows * row_pairs)
                .ok_or_else(|| refusal("affine group exceeds producer buffer"))?;
            read(offset(group_start, row_codes)?, words)?;
            (affine.read_scales)(offset(group_start, row_pairs)?, scales)?;
            (affine.read_biases)(offset(group_start, row_pairs)?, biases)?;
            if let Some([own_words, own_scales, own_biases]) = source_leaves.as_deref_mut() {
                own_words.push(words);
                own_scales.push(scales);
                own_biases.push(biases);
            }
            write_affine_resident_group(
                &AffineSource {
                    layout,
                    rows: actual_rows,
                    columns,
                    words,
                    scales,
                    biases,
                    encoding,
                },
                destination,
            )
            .map_err(|error| refusal(error.to_string()))?;
        }
        emit(destination)?;
        emitted = emitted
            .checked_add(group_bytes as u64)
            .ok_or_else(|| refusal("destination length overflow"))?;
    }
    Ok(emitted)
}

/// Streams one tensor's destination bytes, in order, to `emit`, reading its source once through
/// `read` (tensor-relative offsets, always the retained descriptor). When `source_leaves` is given,
/// every source byte read is fed to it.
///
/// Returns the number of destination bytes emitted, which the caller compares with the record.
fn convert_tensor(
    read: &dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    source: &ResidentMetadataSource,
    channel: Option<&[u8]>,
    scratch: &mut Scratch,
    mut source_leaves: Option<&mut LeafSink>,
    emit: &mut dyn FnMut(&[u8]) -> ServingResult<()>,
) -> ServingResult<u64> {
    // **An FP8 channel record carries its channel scale** (every row's two bytes), and only it does.
    let fp8 = source.source_encoding == FP8_CHANNEL_SOURCE;
    if fp8 != channel.is_some()
        || channel.is_some_and(|scales| Some(scales.len()) != channel_scale_bytes(source).ok())
        || (fp8 && source.destination_group_shift == 0)
    {
        return Err(refusal(format!(
            "tensor {} is converted without the channel scale its encoding reads",
            source.name
        )));
    }
    if converts_affine(source) || is_affine_sidecar(source) {
        return Err(refusal(format!(
            "tensor {} is an affine record, converted with its sidecars",
            source.name
        )));
    }
    if let (true, Some(scales)) = (source.destination_encoding == FP8_CHANNEL_RESIDENT, channel) {
        return convert_fp8_channel_resident(read, source, scales, scratch, source_leaves, emit);
    }
    if source.destination_group_shift == 0 {
        if source.destination_length != source.source_byte_length {
            return Err(refusal(format!(
                "tensor {} is copied but its destination length differs from its source",
                source.name
            )));
        }
        let mut offset = 0_u64;
        while offset < source.source_byte_length {
            let chunk = usize::try_from(
                (source.source_byte_length - offset).min(SOURCE_CHUNK_BYTES as u64),
            )
            .map_err(|_| refusal("tensor chunk length".to_owned()))?;
            let target = scratch
                .source
                .get_mut(..chunk)
                .ok_or_else(|| refusal("tensor chunk exceeds producer buffer"))?;
            read(offset, target)?;
            if let Some(leaves) = source_leaves.as_deref_mut() {
                leaves.push(target);
            }
            emit(target)?;
            offset = offset
                .checked_add(chunk as u64)
                .ok_or_else(|| refusal("tensor offset overflow"))?;
        }
        return Ok(offset);
    }
    let columns = usize::try_from(source.destination_columns)
        .map_err(|_| refusal("tensor columns exceed host width"))?;
    let rows = usize::try_from(source.destination_rows)
        .map_err(|_| refusal("tensor rows exceed host width"))?
        .checked_sub(
            usize::try_from(source.destination_row_padding)
                .map_err(|_| refusal("tensor padding"))?,
        )
        .ok_or_else(|| refusal("tensor row padding underflow"))?;
    let steps = columns / 256;
    let source_block = match source.source_encoding {
        3 => 144_usize,
        4 => 210,
        tenta_core_types::encoding_code::Q5_K_SOURCE => 176,
        // four 36-byte NVFP4 blocks a 256-element step
        5 => NVFP4_STEP_BYTES,
        9 => 34,
        // 256 E4M3 codes a step, one byte each
        FP8_CHANNEL_SOURCE => 256,
        // eight 17-byte ggml MXFP4 blocks, and 256 BF16 values, a 256-element step (TF-P02-095)
        tenta_core_types::encoding_code::MXFP4_SOURCE => {
            8 * tenta_execution_artifact::GGML_MXFP4_BLOCK_BYTES
        }
        1 => tenta_execution_artifact::BF16_STEP_BYTES,
        _ => return Err(refusal("interleaved source encoding is invalid")),
    };
    let destination_block = usize::try_from(source.destination_block_bytes)
        .map_err(|_| refusal("destination block width"))?;
    let source_blocks_per_row = if source.source_encoding == 9 {
        steps
            .checked_mul(8)
            .ok_or_else(|| refusal("Q8 source block count overflow"))?
    } else {
        steps
    };
    let row_bytes = source_blocks_per_row
        .checked_mul(source_block)
        .ok_or_else(|| refusal("source row length overflow"))?;
    let group_bytes = INTERLEAVE_ROWS
        .checked_mul(steps)
        .and_then(|value| value.checked_mul(destination_block))
        .ok_or_else(|| refusal("destination group length overflow"))?;
    if row_bytes
        .checked_mul(INTERLEAVE_ROWS)
        .is_none_or(|length| length > SOURCE_CHUNK_BYTES)
        || group_bytes > SOURCE_CHUNK_BYTES
    {
        return Err(refusal("interleaved conversion exceeds producer buffer"));
    }
    // **An expert tensor is its experts' planes end to end** (the rank-3 rule, ADR-0016 amendment
    // of 2026-11-05): the record describes one plane, so the destination holds `planes` of them,
    // each converted from its own run of the source (expert `e`'s rows follow expert `e - 1`'s in a
    // GGUF `[in, out, experts]` tensor). Every other tensor is one plane.
    let groups = (source.destination_rows as usize).div_ceil(INTERLEAVE_ROWS);
    let plane_bytes = (groups as u64)
        .checked_mul(group_bytes as u64)
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| refusal("an interleaved plane has no bytes"))?;
    if !source.destination_length.is_multiple_of(plane_bytes) {
        return Err(refusal(format!(
            "tensor {}'s destination of {} bytes is not whole planes of {plane_bytes}",
            source.name, source.destination_length
        )));
    }
    let planes = source.destination_length / plane_bytes;
    // **A bridged record is packed as the `Q8_0` record the file once held** (the temporary
    // bridges, owner rule of 2026-11-13): the same destination, its source the `Q8_0` rows
    // [`fp8_channel_q8_0_row`] or [`bf16_q8_0_row`] writes.
    let bridged = matches!(source.source_encoding, 1 | FP8_CHANNEL_SOURCE)
        && source.destination_encoding == 6;
    let q8_record = bridged
        .then(|| -> ServingResult<ResidentMetadataSource> {
            let mut record = source.clone();
            record.source_encoding = 9;
            record.source_byte_length = (rows as u64)
                .checked_mul((columns / tenta_quant::Q8_0_ELEMENTS) as u64)
                .and_then(|blocks| blocks.checked_mul(tenta_quant::Q8_0_BLOCK_BYTES as u64))
                .ok_or_else(|| refusal("Q8 length overflow"))?;
            Ok(record)
        })
        .transpose()?;
    if (fp8 || bridged) && (planes != 1 || (fp8 && !bridged)) {
        return Err(refusal(format!(
            "tensor {} is not one plane of a resident step its encoding reaches",
            source.name
        )));
    }
    let source_plane_bytes = (rows as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| refusal("source plane length overflow"))?;
    let mut emitted = 0_u64;
    for (plane, group_start) in (0..planes).flat_map(|plane| {
        (0..source.destination_rows as usize)
            .step_by(INTERLEAVE_ROWS)
            .map(move |group_start| (plane, group_start))
    }) {
        // `write_resident_group` fills the whole destination group with the padding byte before it
        // packs anything, so the reused buffer never carries the previous group's bytes into this
        // one and the added rows keep that byte.
        let actual_rows = rows.saturating_sub(group_start).min(INTERLEAVE_ROWS);
        let source_length = actual_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| refusal("source group length overflow"))?;
        let source_bytes = scratch
            .source
            .get_mut(..source_length)
            .ok_or_else(|| refusal("source group exceeds producer buffer"))?;
        let source_offset = (group_start as u64)
            .checked_mul(row_bytes as u64)
            .and_then(|offset| offset.checked_add(plane.checked_mul(source_plane_bytes)?))
            .ok_or_else(|| refusal("source group offset overflow"))?;
        if !source_bytes.is_empty() {
            read(source_offset, source_bytes)?;
        }
        if let Some(leaves) = source_leaves.as_deref_mut() {
            leaves.push(source_bytes);
        }
        let destination = scratch
            .group
            .get_mut(..group_bytes)
            .ok_or_else(|| refusal("destination group exceeds producer buffer"))?;
        if let Some(q8_record) = q8_record.as_ref() {
            // the group's rows as the `Q8_0` rows the file held, then their resident step
            let q8_row = columns / tenta_quant::Q8_0_ELEMENTS * tenta_quant::Q8_0_BLOCK_BYTES;
            if scratch.q8.len() < INTERLEAVE_ROWS * q8_row {
                scratch.q8 = bounded_buffer(INTERLEAVE_ROWS * q8_row)?;
            }
            for (row, values) in source_bytes.chunks_exact(row_bytes).enumerate() {
                let out = scratch
                    .q8
                    .get_mut(row * q8_row..(row + 1) * q8_row)
                    .ok_or_else(|| refusal("a bridged group exceeds the producer buffer"))?;
                if let Some(scales) = channel {
                    let at = (group_start + row) * 2;
                    let scale = scales
                        .get(at..at + 2)
                        .and_then(|pair| <[u8; 2]>::try_from(pair).ok())
                        .ok_or_else(|| refusal("an FP8 row past its channel scale"))?;
                    fp8_channel_q8_0_row(values, scale, out)?;
                } else {
                    bf16_q8_0_row(values, out)?;
                }
            }
            let q8 = scratch
                .q8
                .get(..actual_rows * q8_row)
                .ok_or_else(|| refusal("an FP8 group exceeds the producer buffer"))?;
            write_resident_group(q8_record, q8, destination, group_start, actual_rows)
                .map_err(|error| refusal(error.to_string()))?;
        } else {
            write_resident_group(source, source_bytes, destination, group_start, actual_rows)
                .map_err(|error| refusal(error.to_string()))?;
        }
        emit(destination)?;
        emitted = emitted
            .checked_add(group_bytes as u64)
            .ok_or_else(|| refusal("destination length overflow"))?;
    }
    Ok(emitted)
}

/// The digest of a whole source tensor, as admission takes it.
pub(crate) fn source_digest(bytes: &[u8]) -> ServingResult<[u8; 32]> {
    let leaves = tenta_execution_artifact::chunk_leaves(bytes);
    tenta_execution_artifact::source_tree_digest(bytes.len() as u64, &leaves)
        .map_err(|error| refusal(error.to_string()))
}

/// An FP8 codes record's channel scale as read: its name, its bytes and their digest.
type ChannelScale = (String, Vec<u8>, [u8; 32]);

/// **An FP8 codes record's channel scale, read whole** (`rows · 2` bytes) through `read`, with the
/// digest of what was read; `None` for any other record.
fn channel_scale(
    source: &ResidentMetadataSource,
    read: impl FnOnce(&str, &mut [u8]) -> ServingResult<()>,
) -> ServingResult<Option<ChannelScale>> {
    if source.source_encoding != FP8_CHANNEL_SOURCE {
        return Ok(None);
    }
    let name = channel_scale_name(&source.name)?;
    let mut bytes = bounded_buffer(channel_scale_bytes(source)?)?;
    read(&name, &mut bytes)?;
    let digest = source_digest(&bytes)?;
    Ok(Some((name, bytes, digest)))
}

/// Reads an FP8 channel scale whole, refusing a tensor that is not `BF16` of exactly `target`'s
/// length.
fn read_channel_scale(
    original_source: FrozenPayloadSource<'_>,
    name: &str,
    target: &mut [u8],
) -> ServingResult<()> {
    let tensor = AdmittedTensor::of(original_source, name)?;
    if tensor.quantization() != crate::QuantizationType::Bf16
        || tensor.descriptor().byte_len != target.len() as u64
    {
        return Err(refusal(format!(
            "FP8 channel scale {name} is not BF16 a row of its codes"
        )));
    }
    tensor.read_into(0, target)
}

/// One tensor's leaves, its source bytes checked against the digest admission took of them — and,
/// for an affine codes record, its two sidecars' bytes against theirs; for an FP8 codes record, its
/// channel scale's against `admitted`'s digest of that tensor (the scale is no source record).
fn tensor_leaves(
    original_source: FrozenPayloadSource<'_>,
    sources: &[ResidentMetadataSource],
    source: &ResidentMetadataSource,
    admitted: &dyn Fn(&str) -> ServingResult<ContentHash>,
    scratch: &mut Scratch,
) -> ServingResult<Vec<ChunkDigest>> {
    let tensor = AdmittedTensor::of(original_source, &source.name)?;
    if stands_as_stored(source) {
        return tensor.stored_leaves(source);
    }
    let read = |offset, target: &mut [u8]| tensor.read_into(offset, target);
    let (digests, leaves) = if converts_affine(source) {
        let (scales, biases) = sidecars_of(sources, source)?;
        let scales_tensor = AdmittedTensor::of(original_source, &scales.name)?;
        let biases_tensor = AdmittedTensor::of(original_source, &biases.name)?;
        let affine = AffineInputs {
            scales,
            biases,
            read_scales: &|offset, target| scales_tensor.read_into(offset, target),
            read_biases: &|offset, target| biases_tensor.read_into(offset, target),
        };
        let (digests, leaves) = convert_affine_to_leaves(&read, &affine, source, scratch)?;
        (
            vec![
                (source, digests[0]),
                (scales, digests[1]),
                (biases, digests[2]),
            ],
            leaves,
        )
    } else {
        let channel = channel_scale(source, |name, target| {
            read_channel_scale(original_source, name, target)
        })?;
        if let Some((name, _, digest)) = &channel
            && hash_digest("tentaforge-model-source", *digest)? != admitted(name)?
        {
            return Err(refusal(format!("tensor {name} changed after admission")));
        }
        let scales = channel.as_ref().map(|(_, bytes, _)| bytes.as_slice());
        let (digest, leaves) = convert_to_leaves(&read, source, scales, scratch)?;
        (vec![(source, digest)], leaves)
    };
    for (record, digest) in digests {
        if hash_digest("tentaforge-model-source", digest)? != record.source_content_hash {
            return Err(refusal(format!(
                "tensor {} changed after admission",
                record.name
            )));
        }
    }
    Ok(leaves)
}

/// One affine codes record converted and cut into leaves; answers the SHA-256 of the codes,
/// scales and biases it read, in that order.
fn convert_affine_to_leaves(
    read: &dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    affine: &AffineInputs<'_>,
    source: &ResidentMetadataSource,
    scratch: &mut Scratch,
) -> ServingResult<([[u8; 32]; 3], Vec<ChunkDigest>)> {
    let mut sink = LeafSink::new(source.destination_length)?;
    let lengths = [source, affine.scales, affine.biases].map(|own| own.source_byte_length);
    let [codes, scales, biases] = lengths.map(LeafSink::new);
    let mut source_leaves = [codes?, scales?, biases?];
    let emitted = convert_affine(
        read,
        affine,
        source,
        scratch,
        Some(&mut source_leaves),
        &mut |bytes| {
            sink.push(bytes);
            Ok(())
        },
    )?;
    if emitted != source.destination_length {
        return Err(refusal(format!(
            "tensor {} converted to {emitted} bytes, not the {} its record declares",
            source.name, source.destination_length
        )));
    }
    let [codes, scales, biases] = source_leaves;
    let digests = [
        codes.source_digest(lengths[0])?,
        scales.source_digest(lengths[1])?,
        biases.source_digest(lengths[2])?,
    ];
    Ok((digests, sink.finish()))
}

/// One tensor converted and cut into leaves; answers the digest of the source bytes it read.
fn convert_to_leaves(
    read: &dyn Fn(u64, &mut [u8]) -> ServingResult<()>,
    source: &ResidentMetadataSource,
    channel: Option<&[u8]>,
    scratch: &mut Scratch,
) -> ServingResult<([u8; 32], Vec<ChunkDigest>)> {
    let mut sink = LeafSink::new(source.destination_length)?;
    let mut source_leaves = LeafSink::new(source.source_byte_length)?;
    let emitted = convert_tensor(
        read,
        source,
        channel,
        scratch,
        Some(&mut source_leaves),
        &mut |bytes| {
            sink.push(bytes);
            Ok(())
        },
    )?;
    if emitted != source.destination_length {
        return Err(refusal(format!(
            "tensor {} converted to {emitted} bytes, not the {} its record declares",
            source.name, source.destination_length
        )));
    }
    let digest = source_leaves.source_digest(source.source_byte_length)?;
    Ok((digest, sink.finish()))
}

/// **Whether a record's destination is the file's own bytes**: its leaves are those admission took, so nothing reads it again to
/// make them. The backend compares each write with them, so bytes that changed since are refused there.
fn stands_as_stored(source: &ResidentMetadataSource) -> bool {
    source.destination_group_shift == 0
        && source.destination_length == source.source_byte_length
        && source.source_encoding != FP8_CHANNEL_SOURCE
        && !converts_affine(source)
        && !is_affine_sidecar(source)
}

/// Every source's leaves, in `sources` order, computed by a pool of workers.
fn destination_leaves(
    model: &AdmittedModel,
    sources: &[ResidentMetadataSource],
) -> ServingResult<Vec<Vec<ChunkDigest>>> {
    // Largest first, so the long tensors start early and the pool drains evenly. A sidecar is read
    // and checked by its codes' conversion and has no leaves of its own.
    let mut order: Vec<usize> = (0..sources.len())
        .filter(|index| {
            sources
                .get(*index)
                .is_some_and(|source| !is_affine_sidecar(source))
        })
        .collect();
    order.sort_unstable_by_key(|index| {
        std::cmp::Reverse(
            sources
                .get(*index)
                .map_or(0, |source| source.destination_length),
        )
    });
    let original_source = model.source().payload_source();
    // admission's digest of every FP8 channel scale, taken before the workers start
    let channel_hashes = sources
        .iter()
        .filter(|source| source.source_encoding == FP8_CHANNEL_SOURCE)
        .map(|source| {
            let name = channel_scale_name(&source.name)?;
            let hash = model.tensor_source_hash(&name)?;
            Ok((name, hash))
        })
        .collect::<ServingResult<Vec<_>>>()?;
    let admitted = |name: &str| {
        channel_hashes
            .iter()
            .find(|(held, _)| held == name)
            .map(|(_, hash)| hash.clone())
            .ok_or_else(|| refusal(format!("tensor {name} has no admitted digest")))
    };
    let results = parallel_each(&order, |index, scratch| {
        let source = sources
            .get(index)
            .ok_or_else(|| refusal("source index".to_owned()))?;
        tensor_leaves(original_source, sources, source, &admitted, scratch)
    })?;
    let mut leaves: Vec<Option<Vec<ChunkDigest>>> = sources
        .iter()
        .map(|source| is_affine_sidecar(source).then(Vec::new))
        .collect();
    for (index, result) in results {
        if let Some(slot) = leaves.get_mut(index) {
            *slot = Some(result);
        }
    }
    leaves
        .into_iter()
        .map(|slot| slot.ok_or_else(|| refusal("a source was not converted")))
        .collect()
}

/// What the producer's pass computed while admission was still hashing: per name of a tensor it converts, the digest of the source
/// bytes it read and the leaves of the converted bytes.
struct EarlyPass {
    tensors: Vec<(String, [u8; 32], Vec<ChunkDigest>)>,
}

impl EarlyPass {
    /// The leaves of every source, in `sources` order, each only after its source digest is found
    /// equal to the one admission took of the same tensor. A tensor that stands as it is stored was not read by this pass: `stored`
    /// answers admission's own leaves.
    ///
    /// **An FP8 codes record's channel scale is no source record**, so its digest is checked here
    /// against `admitted`, admission's own digest of that tensor.
    fn leaves_for(
        mut self,
        sources: &[ResidentMetadataSource],
        admitted: &dyn Fn(&str) -> ServingResult<ContentHash>,
        stored: &dyn Fn(&ResidentMetadataSource) -> ServingResult<Vec<ChunkDigest>>,
    ) -> ServingResult<Vec<Vec<ChunkDigest>>> {
        self.tensors
            .sort_unstable_by(|left, right| left.0.cmp(&right.0));
        for source in sources
            .iter()
            .filter(|source| source.source_encoding == FP8_CHANNEL_SOURCE)
        {
            let name = channel_scale_name(&source.name)?;
            let (_, digest, _) = self
                .tensors
                .binary_search_by(|entry| entry.0.as_str().cmp(&name))
                .ok()
                .and_then(|at| self.tensors.get(at))
                .ok_or_else(|| refusal(format!("tensor {name} was not read")))?;
            if hash_digest("tentaforge-model-source", *digest)? != admitted(&name)? {
                return Err(refusal(format!("tensor {name} changed after admission")));
            }
        }
        sources
            .iter()
            .map(|source| {
                if stands_as_stored(source) {
                    return stored(source);
                }
                let at = self
                    .tensors
                    .binary_search_by(|entry| entry.0.as_str().cmp(&source.name))
                    .map_err(|_| refusal(format!("tensor {} was not converted", source.name)))?;
                let (_, digest, leaves) = self
                    .tensors
                    .get_mut(at)
                    .ok_or_else(|| refusal("early pass index".to_owned()))?;
                if hash_digest("tentaforge-model-source", *digest)? != source.source_content_hash {
                    return Err(refusal(format!(
                        "tensor {} changed after admission",
                        source.name
                    )));
                }
                Ok(std::mem::take(leaves))
            })
            .collect()
    }
}

/// Where the producer's pass may read while admission is still streaming.
///
/// **Behind the stream, never ahead of it (S2d).** The pass used to take the largest tensors first,
/// wherever they lay, so on a cold page cache sixteen readers competed with admission's one
/// sequential stream for the disk and a Qwen admission went from 7.2 s to 8.7 s. Now each read
/// waits until admission's watermark has passed its last byte, so it is served from the page
/// cache the stream just filled and the disk sees one sequential reader. The watermark is a hint
/// about the page cache and nothing else: every byte read is still hashed and compared with the
/// digest admission takes of the same tensor.
#[derive(Clone, Copy)]
struct Trail<'a> {
    /// The absolute offset below which admission has read every byte.
    streamed: &'a AtomicU64,
    /// Set when admission was refused; the watermark then stops rising.
    stop: &'a AtomicBool,
}

impl Trail<'_> {
    /// Waits until admission has read every byte below `end`, or answers that it never will.
    fn wait_for(self, end: u64) -> ServingResult<()> {
        while self.streamed.load(AtomicOrdering::Acquire) < end {
            if self.stop.load(AtomicOrdering::Relaxed) {
                return Err(refusal("admission was refused"));
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        Ok(())
    }
}

/// The producer's pass over a file whose admission is still streaming. Reads through `file`, a
/// duplicate of the retained descriptor, at the directory's own offsets, in file order and behind
/// admission's stream (see [`Trail`]).
fn early_pass(
    file: &std::fs::File,
    tensors: &[TensorDescriptor],
    data_offset: u64,
    family: tenta_core_types::ModelFamily,
    products: ProductTable,
    trail: Trail<'_>,
) -> ServingResult<EarlyPass> {
    use crate::osfs::FileExt;
    let resident_kind = crate::model::resident_profile_kind(family, tensors);
    // what no kernel of the backend computes is refused before the pool reads a tensor
    products.check(resident_kind, tensors)?;
    let (bridges, native) = (products.bridges(), products.native());
    let kind = profile_kind(&crate::model::resident_profile(resident_kind)?)?;
    let placeholder = hash_digest("tentaforge-model-source", [0; 32])?;
    // The same tensors the sequential pass takes: the overlapped one converts nothing it leaves out.
    let mut sources = manifest_descriptors(tensors, kind)
        .map(|descriptor| {
            source_record(
                descriptor,
                tensors,
                kind,
                data_offset,
                placeholder.clone(),
                placeholder.clone(),
                native,
            )
        })
        .collect::<ServingResult<Vec<_>>>()?;
    // and the same bridges, so both passes lay every record out alike
    bridge_sources(&mut sources, kind, bridges)?;
    // File order: the workers take the tensors as the stream reaches them. A sidecar is read by
    // its codes' task, which answers for all three.
    let converts =
        |source: &ResidentMetadataSource| !is_affine_sidecar(source) && !stands_as_stored(source);
    let mut order: Vec<usize> = (0..sources.len())
        .filter(|index| sources.get(*index).is_some_and(converts))
        .collect();
    order.sort_unstable_by_key(|index| {
        sources
            .get(*index)
            .map_or(u64::MAX, |source| source.source_byte_offset)
    });
    let results = parallel_each(&order, |index, scratch| {
        if trail.stop.load(AtomicOrdering::Relaxed) {
            return Err(refusal("admission was refused"));
        }
        let source = sources
            .get(index)
            .ok_or_else(|| refusal("source index".to_owned()))?;
        let reader = |source: &ResidentMetadataSource| {
            let source = source.clone();
            move |offset: u64, target: &mut [u8]| -> ServingResult<()> {
                offset
                    .checked_add(target.len() as u64)
                    .filter(|end| *end <= source.source_byte_length)
                    .ok_or_else(|| refusal(format!("a read past tensor {}", source.name)))?;
                let absolute = source
                    .source_byte_offset
                    .checked_add(offset)
                    .ok_or_else(|| refusal("source offset overflow"))?;
                let end = absolute
                    .checked_add(target.len() as u64)
                    .ok_or_else(|| refusal("source offset overflow"))?;
                trail.wait_for(end)?;
                file.read_exact_at(target, absolute)
                    .map_err(|error| refusal(format!("tensor {}: {error}", source.name)))
            }
        };
        let read = reader(source);
        if converts_affine(source) {
            let (scales, biases) = sidecars_of(&sources, source)?;
            let (read_scales, read_biases) = (reader(scales), reader(biases));
            let affine = AffineInputs {
                scales,
                biases,
                read_scales: &read_scales,
                read_biases: &read_biases,
            };
            let ([codes, scale_digest, bias_digest], leaves) =
                convert_affine_to_leaves(&read, &affine, source, scratch)?;
            return Ok(vec![
                (source.name.clone(), codes, leaves),
                (scales.name.clone(), scale_digest, Vec::new()),
                (biases.name.clone(), bias_digest, Vec::new()),
            ]);
        }
        // An FP8 codes record reads its channel scale, which is no source record: its digest
        // travels as an entry of its own, checked against admission's by `leaves_for`.
        let channel = channel_scale(source, |name, target| {
            let mut scale = source.clone();
            scale.name = name.to_owned();
            scale.source_byte_length = target.len() as u64;
            scale.source_byte_offset = tensors
                .iter()
                .find(|descriptor| {
                    descriptor.name == name
                        && descriptor.quantization == crate::QuantizationType::Bf16
                        && descriptor.byte_len == target.len() as u64
                })
                .and_then(|descriptor| data_offset.checked_add(descriptor.relative_offset))
                .ok_or_else(|| {
                    refusal(format!(
                        "FP8 channel scale {name} is not BF16 a row of its codes"
                    ))
                })?;
            reader(&scale)(0, target)
        })?;
        let scales = channel.as_ref().map(|(_, bytes, _)| bytes.as_slice());
        let (digest, leaves) = convert_to_leaves(&read, source, scales, scratch)?;
        let mut entries = vec![(source.name.clone(), digest, leaves)];
        entries.extend(channel.map(|(name, _, digest)| (name, digest, Vec::new())));
        Ok(entries)
    })?;
    Ok(EarlyPass {
        tensors: results
            .into_iter()
            .flat_map(|(_, entries)| entries)
            .collect(),
    })
}

fn worker_count(tasks: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(MAX_WORKERS)
        .min(tasks.max(1))
}

/// Runs `work` over every index in `order` on a scoped worker pool; the first refusal stops the
/// rest and is the answer.
fn parallel_each<R: Send>(
    order: &[usize],
    work: impl Fn(usize, &mut Scratch) -> ServingResult<R> + Sync,
) -> ServingResult<Vec<(usize, R)>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let workers = worker_count(order.len());
    let outcomes: Vec<ServingResult<Vec<(usize, R)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> ServingResult<Vec<(usize, R)>> {
                    let mut scratch = Scratch::new()?;
                    let mut done = Vec::new();
                    loop {
                        if failed.load(AtomicOrdering::Relaxed) {
                            return Ok(done);
                        }
                        let at = next.fetch_add(1, AtomicOrdering::Relaxed);
                        let Some(&index) = order.get(at) else {
                            return Ok(done);
                        };
                        match work(index, &mut scratch) {
                            Ok(result) => done.push((index, result)),
                            Err(error) => {
                                failed.store(true, AtomicOrdering::Relaxed);
                                return Err(error);
                            }
                        }
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(refusal("a producer worker panicked")))
            })
            .collect()
    });
    let mut results = Vec::with_capacity(order.len());
    for outcome in outcomes {
        results.extend(outcome?);
    }
    Ok(results)
}

// ---- the loader's half: the same conversion, cut into the manifest's writes --------------------

/// One converted weights write travelling from a worker to the calling thread.
struct Converted {
    source: usize,
    offset: u64,
    buffer: Vec<u8>,
    length: usize,
}

impl Converted {
    fn bytes(&self) -> ServingResult<&[u8]> {
        self.buffer
            .get(..self.length)
            .ok_or_else(|| refusal("converted write length"))
    }
}

/// What the workers of one load share: the tensors still to take, the word to stop, the buffers and
/// the way back.
struct UploadLine<'a> {
    order: &'a [usize],
    next: &'a AtomicUsize,
    stop: &'a AtomicBool,
    pool: &'a std::sync::Mutex<mpsc::Receiver<Vec<u8>>>,
    converted: mpsc::SyncSender<ServingResult<Converted>>,
}

impl UploadLine<'_> {
    /// The next tensor to read, none once every one is taken or the load stopped.
    fn tensor(&self) -> Option<usize> {
        if self.stop.load(AtomicOrdering::Relaxed) {
            return None;
        }
        self.order
            .get(self.next.fetch_add(1, AtomicOrdering::Relaxed))
            .copied()
    }

    /// An empty buffer of one write, waited for.
    fn buffer(&self) -> ServingResult<Vec<u8>> {
        self.pool
            .lock()
            .map_err(|_| refusal("upload buffer pool poisoned"))?
            .recv()
            .map_err(|_| refusal("upload buffer pool closed"))
    }

    fn send(&self, converted: Converted) -> ServingResult<()> {
        self.converted
            .send(Ok(converted))
            .map_err(|_| refusal("upload stopped"))
    }
}

/// Reads and converts the tensors of `order` on worker threads while the calling thread makes the
/// writes. `sources` is one past the highest index a write names; a tensor's writes ascend.
fn pipelined<E: From<ServingRefusal>>(
    order: &[usize],
    sources: usize,
    report: &mut UploadReport,
    work: impl Fn(&UploadLine<'_>) -> ServingResult<()> + Sync,
    mut write: impl FnMut(&Converted) -> Result<(), E>,
) -> Result<(), E> {
    let workers = worker_count(order.len()).min(8);
    let mut written = TensorWriteOrder::new(sources);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let (pool_tx, pool_rx) = mpsc::channel::<Vec<u8>>();
    let pool_rx = std::sync::Mutex::new(pool_rx);
    std::thread::scope(|scope| -> Result<(), E> {
        // Both ends a worker could block on are owned by this closure, so they close when it
        // returns — on success or on the first refusal — and every worker ends before the join.
        let pool_tx = pool_tx;
        let (converted_tx, converted_rx) =
            mpsc::sync_channel::<ServingResult<Converted>>(workers * 2);
        for _ in 0..workers * 2 {
            pool_tx
                .send(bounded_buffer(UPLOAD_CHUNK_BYTES)?)
                .map_err(|_| refusal("upload buffer pool closed"))?;
        }
        for _ in 0..workers {
            let line = UploadLine {
                order,
                next: &next,
                stop: &stop,
                pool: &pool_rx,
                converted: converted_tx.clone(),
            };
            let work = &work;
            scope.spawn(move || {
                if let Err(error) = work(&line) {
                    line.stop.store(true, AtomicOrdering::Relaxed);
                    let _ = line.converted.send(Err(error));
                }
            });
        }
        drop(converted_tx);
        loop {
            let begun = std::time::Instant::now();
            let Ok(received) = converted_rx.recv() else {
                break;
            };
            report.waited += begun.elapsed();
            let converted = match received {
                Ok(converted) => converted,
                Err(error) => {
                    stop.store(true, AtomicOrdering::Relaxed);
                    return Err(error.into());
                }
            };
            let outcome = written
                .admit(converted.source, converted.offset, converted.length)
                .map_err(E::from)
                .and_then(|()| write(&converted));
            if outcome.is_err() {
                stop.store(true, AtomicOrdering::Relaxed);
                return outcome;
            }
            report.chunks += 1;
            report.weight_bytes += converted.length as u64;
            let _ = pool_tx.send(converted.buffer);
        }
        Ok(())
    })
}

/// Reads whole tensors of the file as they lie into write-sized buffers.
fn retained_worker(
    original_source: FrozenPayloadSource<'_>,
    tensors: &[ManifestTensorDescriptor],
    line: &UploadLine<'_>,
) -> ServingResult<()> {
    while let Some(source) = line.tensor() {
        let tensor = tensors
            .get(source)
            .ok_or_else(|| refusal("tensor index".to_owned()))?;
        let payload = AdmittedTensor::of(original_source, &tensor.name)?;
        let mut offset = 0_u64;
        while offset != tensor.length {
            let mut buffer = line.buffer()?;
            let length = (tensor.length - offset).min(UPLOAD_CHUNK_BYTES as u64) as usize;
            let target = buffer
                .get_mut(..length)
                .ok_or_else(|| refusal("upload buffer"))?;
            payload.read_into(offset, target)?;
            line.send(Converted {
                source,
                offset,
                buffer,
                length,
            })?;
            offset += length as u64;
        }
    }
    Ok(())
}

/// The write of a part of a tensor that keeps the file's encoding.
fn retained_chunk<'a>(
    tensor: &ManifestTensorDescriptor,
    part: &'a Converted,
) -> ServingResult<ModelChunk<'a>> {
    let bytes = part.bytes()?;
    let (component, hash) = if tensor.span == 0 {
        let first =
            usize::try_from(part.offset / TREE_CHUNK_BYTES).map_err(|_| refusal("leaf index"))?;
        let leaves = tensor
            .chunks
            .get(first..first + part.length.div_ceil(LEAF_BYTES))
            .ok_or_else(|| refusal("a Nano write reaches past its leaves"))?;
        (
            COMPONENT_WEIGHTS,
            write_tree_hash(part.length as u64, leaves),
        )
    } else {
        (COMPONENT_CONSTANTS, chunk_hash(bytes))
    };
    Ok(ModelChunk {
        component,
        offset: tensor
            .offset
            .checked_add(part.offset)
            .ok_or_else(|| refusal("Nano write offset overflow"))?,
        bytes,
        hash: hash.map_err(|error| refusal(error.to_string()))?,
    })
}

impl ProducedManifest {
    /// Streams the model's destination bytes to `write` as the writes this manifest describes:
    /// the resident metadata (component 2), then the constants span (component 1), then every
    /// weights tensor (component 0) cut into [`UPLOAD_CHUNK_BYTES`] writes from the tensor's first
    /// byte.
    ///
    /// **Pipelined.** Worker threads read and convert the weights while the calling thread makes the
    /// writes, so a write's receiver-side check overlaps the next write's conversion. A weights
    /// write's hash is the `tentaforge-model-chunk`/2 node over the manifest's own leaves for that
    /// range: the loader hashes no weight byte, and the receiver hashes each one exactly once.
    ///
    /// **Order** (the contract of `write_model_chunk`, ADR-0013 amendment of 2026-12-06): every
    /// write lies inside one tensor, and a tensor's writes ascend, each beginning where the last
    /// ended ([`TensorWriteOrder`] holds it before each write); the writes of different tensors
    /// interleave in no fixed order.
    pub fn upload<E: From<ServingRefusal>>(
        &self,
        model: &AdmittedModel,
        mut write: impl FnMut(ModelChunk<'_>) -> Result<(), E>,
    ) -> Result<UploadReport, E> {
        let nano = self.resident.nemochonk.is_some();
        if nano != (model.recognised().family == tenta_core_types::ModelFamily::NemoChonkNano) {
            return Err(refusal("Nano upload family mismatch").into());
        }
        if let Some(block) = &self.resident.nemochonk {
            let source = block
                .identity()
                .map_err(|error| refusal(error.to_string()))?;
            if source.identity != model.source_artifact_hash()?
                || source.length != model.source_artifact_length()
            {
                return Err(refusal("Nano upload source mismatch").into());
            }
        }
        let mut report = UploadReport::default();
        for (index, piece) in self.metadata.chunks(UPLOAD_CHUNK_BYTES).enumerate() {
            write(ModelChunk {
                component: COMPONENT_METADATA,
                offset: (index * UPLOAD_CHUNK_BYTES) as u64,
                bytes: piece,
                hash: chunk_hash(piece).map_err(|error| refusal(error.to_string()))?,
            })?;
            report.chunks += 1;
        }
        if nano {
            return self.upload_nano(model, &mut write, report);
        }
        let constants = self.constants(model)?;
        for (index, piece) in constants.chunks(UPLOAD_CHUNK_BYTES).enumerate() {
            write(ModelChunk {
                component: COMPONENT_CONSTANTS,
                offset: (index * UPLOAD_CHUNK_BYTES) as u64,
                bytes: piece,
                hash: chunk_hash(piece).map_err(|error| refusal(error.to_string()))?,
            })?;
            report.chunks += 1;
        }
        let tensors = self.manifest_tensors()?;
        let mut order: Vec<usize> = (0..self.resident.sources.len())
            .filter(|index| {
                self.resident.sources.get(*index).is_some_and(|source| {
                    source.destination_span == 0 && !is_affine_sidecar(source)
                })
            })
            .collect();
        order.sort_unstable_by_key(|index| {
            self.resident
                .sources
                .get(*index)
                .map_or(0, |source| source.destination_offset)
        });
        let original_source = model.source().payload_source();
        pipelined(
            &order,
            self.resident.sources.len(),
            &mut report,
            |line| upload_worker(original_source, &self.resident.sources, line),
            |converted| self.write_converted(&tensors, converted, &mut write),
        )?;
        Ok(report)
    }

    /// Nano's bytes keep the file's encodings, so its workers only read. The constants go first, each
    /// write under its plain hash; the receiver holds every byte of either span to the manifest's
    /// leaves, so a byte that changed in the file is refused there.
    fn upload_nano<E: From<ServingRefusal>>(
        &self,
        model: &AdmittedModel,
        write: &mut impl FnMut(ModelChunk<'_>) -> Result<(), E>,
        mut report: UploadReport,
    ) -> Result<UploadReport, E> {
        let tensors = &self.manifest.tensors;
        let of_span = |span| {
            (0..tensors.len())
                .filter(|index| {
                    tensors
                        .get(*index)
                        .is_some_and(|tensor| tensor.span == span)
                })
                .collect::<Vec<_>>()
        };
        let original_source = model.source().payload_source();
        for span in [1, 0] {
            pipelined(
                &of_span(span),
                tensors.len(),
                &mut report,
                |line| retained_worker(original_source, tensors, line),
                |converted| {
                    let tensor = tensors
                        .get(converted.source)
                        .ok_or_else(|| refusal("a Nano write names no tensor"))?;
                    write(retained_chunk(tensor, converted)?)
                },
            )?;
            if span == 1 {
                // The report counts the weights span alone.
                report.weight_bytes = 0;
            }
        }
        Ok(report)
    }

    fn write_converted<E: From<ServingRefusal>>(
        &self,
        tensors: &[Option<&ManifestTensorDescriptor>],
        converted: &Converted,
        write: &mut impl FnMut(ModelChunk<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let (Some(source), Some(Some(tensor))) = (
            self.resident.sources.get(converted.source),
            tensors.get(converted.source),
        ) else {
            return Err(refusal("converted write names no source").into());
        };
        let first = usize::try_from(converted.offset / TREE_CHUNK_BYTES)
            .map_err(|_| refusal("leaf index"))?;
        let count = converted.length.div_ceil(LEAF_BYTES);
        let leaves = tensor
            .chunks
            .get(first..first + count)
            .ok_or_else(|| refusal("converted write reaches past its leaves"))?;
        write(ModelChunk {
            component: COMPONENT_WEIGHTS,
            offset: source
                .destination_offset
                .checked_add(converted.offset)
                .ok_or_else(|| refusal("weights offset overflow"))?,
            bytes: converted.bytes()?,
            hash: write_tree_hash(converted.length as u64, leaves)
                .map_err(|error| refusal(error.to_string()))?,
        })
    }

    /// The manifest tensor of every source, in `sources` order; `None` for an affine sidecar,
    /// which has none.
    fn manifest_tensors(&self) -> ServingResult<Vec<Option<&ManifestTensorDescriptor>>> {
        self.resident
            .sources
            .iter()
            .map(|source| {
                if is_affine_sidecar(source) {
                    return Ok(None);
                }
                let role = u32::from(source.source_encoding == 0);
                self.manifest
                    .tensors
                    .iter()
                    .find(|tensor| tensor.name == source.name && tensor.role == role)
                    .map(Some)
                    .ok_or_else(|| {
                        refusal(format!("source {} has no manifest tensor", source.name))
                    })
            })
            .collect()
    }

    /// The constants component: every constants-span source converted into place. A few MiB.
    fn constants(&self, model: &AdmittedModel) -> ServingResult<Vec<u8>> {
        let end = self
            .resident
            .sources
            .iter()
            .filter(|source| source.destination_span == 1)
            .try_fold(0_u64, |end, source| {
                source
                    .destination_offset
                    .checked_add(source.destination_length)
                    .map(|record_end| end.max(record_end))
            })
            .ok_or_else(|| refusal("constants extent overflow"))?;
        let mut constants =
            bounded_buffer(usize::try_from(end).map_err(|_| refusal("constants extent"))?)?;
        let mut scratch = Scratch::new()?;
        for source in self
            .resident
            .sources
            .iter()
            .filter(|source| source.destination_span == 1)
        {
            let tensor = model.tensor(&source.name)?;
            let mut cursor = usize::try_from(source.destination_offset)
                .map_err(|_| refusal("constants offset"))?;
            let read = |offset, target: &mut [u8]| tensor.read_into(offset, target);
            convert_tensor(&read, source, None, &mut scratch, None, &mut |bytes| {
                let target = constants
                    .get_mut(cursor..cursor + bytes.len())
                    .ok_or_else(|| refusal("constants record reaches past the span"))?;
                target.copy_from_slice(bytes);
                cursor += bytes.len();
                Ok(())
            })?;
        }
        Ok(constants)
    }
}

/// **Each tensor's writes ascend** (the contract of `write_model_chunk`, ADR-0013 amendment of
/// 2026-12-06): where each source's next write must begin, held on the host's own side before a
/// write leaves it, so a receiver that places a tensor as it arrives never meets a gap.
struct TensorWriteOrder {
    next: Vec<u64>,
}

impl TensorWriteOrder {
    fn new(sources: usize) -> Self {
        Self {
            next: vec![0; sources],
        }
    }

    /// Admits a write of `length` bytes at `offset` within source `source`'s destination: refused
    /// where the source has no entry, where the write does not begin where the source's last write
    /// ended, or where its end overflows.
    fn admit(&mut self, source: usize, offset: u64, length: usize) -> ServingResult<()> {
        let next = self
            .next
            .get_mut(source)
            .ok_or_else(|| refusal("a write names no source"))?;
        if offset != *next {
            return Err(refusal(format!(
                "source {source}'s write at {offset} does not begin where its last ended, {next}: a tensor's \
                 writes ascend"
            )));
        }
        *next = offset
            .checked_add(length as u64)
            .ok_or_else(|| refusal("a write's end overflows"))?;
        Ok(())
    }
}

/// One loader worker: converts whole tensors into write-sized buffers from the pool.
fn upload_worker(
    original_source: FrozenPayloadSource<'_>,
    sources: &[ResidentMetadataSource],
    line: &UploadLine<'_>,
) -> ServingResult<()> {
    let mut scratch = Scratch::new()?;
    while let Some(index) = line.tensor() {
        let source = sources
            .get(index)
            .ok_or_else(|| refusal("source index".to_owned()))?;
        let tensor = AdmittedTensor::of(original_source, &source.name)?;
        // Taken only when a byte needs it, so a tensor that ends on a write boundary does not hold a
        // pool buffer it never fills.
        let mut buffer: Option<Vec<u8>> = None;
        let mut filled = 0_usize;
        let mut offset = 0_u64;
        let read = |offset, target: &mut [u8]| tensor.read_into(offset, target);
        let sidecars = if converts_affine(source) {
            let (scales, biases) = sidecars_of(sources, source)?;
            Some((
                scales,
                biases,
                AdmittedTensor::of(original_source, &scales.name)?,
                AdmittedTensor::of(original_source, &biases.name)?,
            ))
        } else {
            None
        };
        // An FP8 record's channel scale, read whole; the receiver's leaves catch a changed byte.
        let channel = channel_scale(source, |name, target| {
            read_channel_scale(original_source, name, target)
        })?;
        let mut emit = |mut bytes: &[u8]| -> ServingResult<()> {
            while !bytes.is_empty() {
                if buffer.is_none() {
                    buffer = Some(line.buffer()?);
                }
                let target = buffer
                    .as_mut()
                    .ok_or_else(|| refusal("upload buffer".to_owned()))?;
                let room = UPLOAD_CHUNK_BYTES - filled;
                let (head, rest) = bytes.split_at(room.min(bytes.len()));
                target
                    .get_mut(filled..filled + head.len())
                    .ok_or_else(|| refusal("upload buffer overflow"))?
                    .copy_from_slice(head);
                filled += head.len();
                bytes = rest;
                if filled == UPLOAD_CHUNK_BYTES {
                    let full = buffer
                        .take()
                        .ok_or_else(|| refusal("upload buffer".to_owned()))?;
                    line.send(Converted {
                        source: index,
                        offset,
                        buffer: full,
                        length: filled,
                    })?;
                    offset += filled as u64;
                    filled = 0;
                }
            }
            Ok(())
        };
        let emitted = match &sidecars {
            Some((scales, biases, scales_tensor, biases_tensor)) => convert_affine(
                &read,
                &AffineInputs {
                    scales,
                    biases,
                    read_scales: &|offset, target| scales_tensor.read_into(offset, target),
                    read_biases: &|offset, target| biases_tensor.read_into(offset, target),
                },
                source,
                &mut scratch,
                None,
                &mut emit,
            )?,
            None => convert_tensor(
                &read,
                source,
                channel.as_ref().map(|(_, bytes, _)| bytes.as_slice()),
                &mut scratch,
                None,
                &mut emit,
            )?,
        };
        if emitted != source.destination_length {
            return Err(refusal(format!(
                "tensor {} converted to {emitted} bytes, not the {} its record declares",
                source.name, source.destination_length
            )));
        }
        if let Some(rest) = buffer.take() {
            line.send(Converted {
                source: index,
                offset,
                buffer: rest,
                length: filled,
            })?;
        }
    }
    Ok(())
}

fn round_up(value: u64, multiple: u64) -> ServingResult<u64> {
    if multiple == 0 {
        return Err(refusal("rounding multiple is zero"));
    }
    let remainder = value % multiple;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(multiple - remainder)
            .ok_or_else(|| refusal("rounding overflow"))
    }
}

fn hash_bytes(domain: &str, bytes: &[u8]) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hash_digest(domain, hasher.finalize().into())
}

fn hash_digest(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::of_source(domain).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

fn bounded_buffer(size: usize) -> ServingResult<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(size)
        .map_err(|_| refusal("producer buffer allocation failed".to_owned()))?;
    buffer.resize(size, 0);
    Ok(buffer)
}

fn align_up(value: u64, alignment: u64) -> ServingResult<u64> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| refusal("alignment overflow".to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A tensor's writes ascend, and different tensors' interleave** (ADR-0013 amendment of
    /// 2026-12-06): each source's first write begins at zero and every later one where the last
    /// ended; another source's writes come between freely; a write that skips ahead, steps back,
    /// repeats or names no source is refused.
    ///
    /// **Mutation.** Track one cursor for every source: the interleaved writes are refused.
    #[test]
    fn a_tensors_writes_ascend_and_tensors_interleave() {
        let mut order = TensorWriteOrder::new(2);
        order
            .admit(0, 0, 16)
            .expect("the first tensor's first write");
        order
            .admit(1, 0, 8)
            .expect("the second tensor's first write, between");
        order
            .admit(0, 16, 16)
            .expect("the first tensor's second write");
        order
            .admit(1, 8, 8)
            .expect("the second tensor's second write");
        assert!(order.admit(0, 64, 16).is_err(), "a skip ahead");
        assert!(order.admit(1, 8, 8).is_err(), "a repeat");
        assert!(order.admit(1, 0, 8).is_err(), "a step back");
        assert!(order.admit(2, 0, 8).is_err(), "no such source");
        order.admit(0, 32, 4).expect("the refusals moved no cursor");
    }

    /// **The routed binding schema the host seals is the one the codec pins** (ADR-0016 amendment
    /// of 2026-11-05): `tenta-plan`'s canonical hash of `decode-routed`/1 with no fields equals
    /// `MOE_BINDING_SCHEMA_DIGEST`, and differs from `decode-v1`'s.
    ///
    /// **Mutation caught.** A changed id, version or field list on either side.
    #[test]
    fn the_routed_binding_schema_is_the_pinned_one() {
        let routed = ManifestProducer::routed_decoder_binding_schema().expect("routed schema");
        let decoder = ManifestProducer::decoder_binding_schema().expect("decoder schema");
        assert_eq!(routed.canonical_hash().domain().name(), "binding-schema");
        assert_eq!(routed.canonical_hash().domain().version(), 1);
        assert_eq!(
            *routed.canonical_hash().digest(),
            tenta_execution_artifact::MOE_BINDING_SCHEMA_DIGEST,
            "{:02x?}",
            routed.canonical_hash().digest()
        );
        assert_ne!(routed.canonical_hash(), decoder.canonical_hash());
    }

    /// ADR-0016's interleaved address, written out here so the expectation does not share the
    /// transcode's own formula.
    fn interleaved_address(row: usize, step: usize, steps: usize, block_bytes: usize) -> usize {
        (row / INTERLEAVE_ROWS) * steps * INTERLEAVE_ROWS * block_bytes
            + step * INTERLEAVE_ROWS * block_bytes
            + (row % INTERLEAVE_ROWS) * block_bytes
    }

    #[cfg(feature = "fixture")]
    use std::fs::OpenOptions;
    #[cfg(feature = "fixture")]
    use std::io::{Seek, SeekFrom, Write};
    use std::path::Path;
    use tenta_execution_artifact::{
        AdmittedSourceDescriptor, BindingSchemaExpectation, ExecutionManifest, ResidentMetadata,
    };
    use tenta_model_formats::{ReleasePin, releases};
    use tenta_plan::{BindingSchemaId, BindingSchemaVersion};

    fn test_schema() -> BindingSchema {
        BindingSchema::seal(
            BindingSchemaId::new("decode-v1").expect("schema id"),
            BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("sealed schema")
    }

    fn digest_hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Admits the file at `path` as `profile`, produces its manifest, checks it through the codec
    /// and the upload, and answers the manifest and its decoded resident metadata.
    fn run_real_producer(path: &Path, profile: ReleasePin) -> (ProducedManifest, ResidentMetadata) {
        let mut original = crate::model::ModelAdmissionBody::prepare();
        assert!(
            crate::model::AdmittedModel::admit(&mut original, path),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = original.model().expect("admitted benchmark model");
        assert!(model.is_release(&profile).expect("the file reads"));
        let snapshot = model.snapshot().expect("model snapshot");
        println!(
            "source_sha256={} source_length={}",
            digest_hex(snapshot.source()),
            snapshot.source_length()
        );
        let schema = test_schema();
        let produced = ManifestProducer::produce(model, &schema).expect("produced manifest");
        let manifest = produced.manifest();
        let encoded = manifest.encode().expect("encoded manifest");
        let decoded = ExecutionManifest::decode(&encoded).expect("decoded manifest");
        assert_eq!(&decoded, manifest);
        assert_eq!(
            decoded.content_address().expect("manifest address"),
            *produced.content_address()
        );
        println!(
            "snapshot_hash={} manifest_address={} metadata_bytes={} tensor_count={} weight_span={} constants_span={}",
            digest_hex(snapshot.hash()),
            digest_hex(produced.content_address()),
            produced.metadata().len(),
            manifest.tensors.len(),
            manifest.spans.first().expect("weight span").length,
            manifest.spans.get(1).expect("constant span").length
        );
        assert_eq!(manifest.model_snapshot_hash, *snapshot.hash());
        assert_eq!(manifest.profile, *snapshot.profile());
        assert!(!manifest.spans.is_empty());
        // Every tensor of the file is a source, except the NVFP4 file's activation scales and its
        // prediction block, and the Nemotron reranker's score row, which the host reads.
        let kind = profile_kind(snapshot.profile()).expect("producer profile");
        let named = manifest_descriptors(&model.tensor_descriptors(), kind).count();
        assert_eq!(manifest.tensors.len(), named);
        if kind != ProducerProfile::Nvfp4 {
            assert_eq!(
                named,
                model.tensor_descriptors().len()
                    - usize::from(model.recognised().has_score_head())
                    - usize::from(
                        model.recognised().family == tenta_core_types::ModelFamily::GemmaEmbedding2
                    )
            );
        }
        let profile = lookup_resident_profile(snapshot.profile()).expect("resident profile");
        let admitted_source = AdmittedSourceDescriptor {
            identity: snapshot.source().clone(),
            length: snapshot.source_length(),
        };
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let metadata = ResidentMetadata::decode(
            produced.metadata(),
            &ResidentMetadataContext {
                profile,
                manifest: Some(manifest),
                admitted_source: &admitted_source,
                expected_model_snapshot: snapshot.hash(),
                expected_binding_schema: &binding,
            },
        )
        .expect("decoded produced metadata");
        let first = manifest.tensors.first().expect("tensor descriptor");
        assert!(first.length > 0);
        assert!(first.offset < manifest.spans[0].length || first.span == 1);
        check_upload(model, &produced);
        (produced, metadata)
    }

    /// Uploads into a receiver that checks every write the way the AMD plugin does, and requires
    /// every leaf of every weights tensor exactly once; then stops an upload at its fifth weights
    /// write and requires the refusal back, with every worker ended.
    fn check_upload(model: &AdmittedModel, produced: &ProducedManifest) {
        let manifest = produced.manifest();
        let mut seen: Vec<Vec<u32>> = manifest
            .tensors
            .iter()
            .map(|tensor| {
                vec![
                    0;
                    if tensor.span == 0 {
                        tensor.chunks.len()
                    } else {
                        0
                    }
                ]
            })
            .collect();
        let mut flat = 0_usize;
        let report = produced
            .upload(model, |chunk| -> ServingResult<()> {
                if chunk.component != COMPONENT_WEIGHTS {
                    assert_eq!(chunk.hash, chunk_hash(chunk.bytes).expect("flat hash"));
                    flat += 1;
                    return Ok(());
                }
                assert!(chunk.bytes.len() <= UPLOAD_CHUNK_BYTES);
                let leaves = tenta_execution_artifact::chunk_leaves(chunk.bytes);
                assert_eq!(
                    chunk.hash,
                    write_tree_hash(chunk.bytes.len() as u64, &leaves).expect("node")
                );
                let index = manifest
                    .tensors
                    .iter()
                    .position(|tensor| {
                        tensor.span == 0
                            && tensor.offset <= chunk.offset
                            && chunk.offset < tensor.offset + tensor.length
                    })
                    .expect("the write lies in a weights tensor");
                let tensor = &manifest.tensors[index];
                let relative = chunk.offset - tensor.offset;
                assert_eq!(relative % TREE_CHUNK_BYTES, 0, "on the leaf grid");
                let first = (relative / TREE_CHUNK_BYTES) as usize;
                assert_eq!(
                    &tensor.chunks[first..first + leaves.len()],
                    leaves.as_slice()
                );
                for count in &mut seen[index][first..first + leaves.len()] {
                    *count += 1;
                }
                Ok(())
            })
            .expect("the upload");
        assert!(flat >= 2, "metadata and constants");
        assert!(
            seen.iter().flatten().all(|count| *count == 1),
            "every weights leaf exactly once"
        );
        assert_eq!(
            report.weight_bytes,
            manifest
                .tensors
                .iter()
                .filter(|tensor| tensor.span == 0)
                .map(|tensor| tensor.length)
                .sum::<u64>()
        );
        let mut weights = 0;
        let stopped = produced.upload(model, |chunk| -> ServingResult<()> {
            if chunk.component == COMPONENT_WEIGHTS {
                weights += 1;
                if weights == 5 {
                    return Err(refusal("the receiver refused this write"));
                }
            }
            Ok(())
        });
        assert!(
            stopped
                .expect_err("a refused write ends the upload")
                .to_string()
                .contains("the receiver refused this write")
        );
        assert_eq!(weights, 5, "no write is made after the refusal");
    }

    /// **S2d: a trailing read waits until admission's stream has passed its last byte, and stops
    /// when admission is refused.** The producer's pass reads behind the stream so a cold page
    /// cache sees one sequential reader.
    ///
    /// **Mutation caught.** `wait_for` answering at once (the read then runs ahead of the stream);
    /// the stop check removed (a refused admission leaves the pass waiting forever — the test's
    /// own deadline refuses it).
    #[test]
    fn a_trailing_read_waits_for_the_stream_and_stops_with_admission() {
        let streamed = AtomicU64::new(100);
        let stop = AtomicBool::new(false);
        let trail = Trail {
            streamed: &streamed,
            stop: &stop,
        };
        trail.wait_for(100).expect("a range the stream has passed");
        let reached = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                trail.wait_for(4096).expect("the stream reaches it");
                reached.store(true, AtomicOrdering::SeqCst);
            });
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(
                !reached.load(AtomicOrdering::SeqCst),
                "a read ahead of the stream waited for it"
            );
            streamed.store(4096, AtomicOrdering::Release);
            waiter.join().expect("the waiter");
        });
        assert!(reached.load(AtomicOrdering::SeqCst));
        // Detached, so a wait that never ends fails this test rather than hanging it.
        let streamed: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(Trail { streamed, stop }.wait_for(u64::MAX));
        });
        stop.store(true, AtomicOrdering::Relaxed);
        let answer = receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("a refused admission stops the wait");
        assert!(answer.is_err(), "the wait answers the refusal");
    }

    /// **ADR-0035: leaves computed while admission streamed are used only for a tensor whose
    /// source digest equals the one admission took.** A tensor that changed between the two reads,
    /// or one the early pass never reached, refuses the manifest by name.
    ///
    /// **Mutation caught.** The digest comparison in `EarlyPass::leaves_for` removed.
    #[test]
    fn early_leaves_require_the_admitted_source_digest() {
        let bytes = [7_u8; 4096];
        let mut source = conversion_source(3, 7, 144, 256, 32, 256);
        source.source_content_hash = hash_digest(
            "tentaforge-model-source",
            source_digest(&bytes).expect("a digest"),
        )
        .expect("admitted digest");
        let leaves = tenta_execution_artifact::chunk_leaves(&bytes);
        let early = |digest: [u8; 32], name: &str| EarlyPass {
            tensors: vec![(name.to_owned(), digest, leaves.clone())],
        };
        let admitted = source_digest(&bytes).expect("a digest");
        let scale = |_: &str| Err(refusal("no FP8 channel scale"));
        let stored = |_: &ResidentMetadataSource| Err(refusal("no tensor stands as stored"));
        assert_eq!(
            early(admitted, &source.name)
                .leaves_for(std::slice::from_ref(&source), &scale, &stored)
                .expect("matching digest"),
            vec![leaves.clone()]
        );
        let mut changed = admitted;
        changed[0] ^= 1;
        let error = early(changed, &source.name)
            .leaves_for(std::slice::from_ref(&source), &scale, &stored)
            .expect_err("a changed tensor");
        assert!(
            error
                .to_string()
                .contains("tensor blk.0.attn_q.weight changed after admission")
        );
        let error = early(admitted, "another.weight")
            .leaves_for(std::slice::from_ref(&source), &scale, &stored)
            .expect_err("a tensor never converted");
        assert!(error.to_string().contains("was not converted"));
    }

    /// **The weight arena is the end of the last weights tensor, whatever order they are listed
    /// in, and nothing of the constants span** (the NVMe tier's slice N1): a constant placed past
    /// every weight is not part of the arena the backend cuts.
    ///
    /// **Mutation caught.** Counting the constants span, or taking the last tensor listed rather
    /// than the furthest end.
    #[test]
    fn the_weight_arena_ends_at_the_last_weights_tensor() {
        // **And the method a host reads is the function, unchanged** (the review of slice N1: a
        // `/ 2` in the method under-predicted host weights with every suite green).
        let flat = include_str!("producer.rs")
            .split_once("\n#[cfg(test)]\nmod tests {")
            .expect("the production half")
            .0
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            flat.matches(
                "pub fn weight_arena_bytes(&self) -> u64 { weights_end(&self.manifest.tensors) }"
            )
            .count(),
            1,
            "the arena a host predicts from is not the function this holds"
        );
        let tensor = |span: u32, offset: u64, length: u64| ManifestTensorDescriptor {
            role: 0,
            name: format!("t{span}.{offset}"),
            dimensions: vec![length],
            encoding: 0,
            span,
            offset,
            length,
            alignment: 256,
            chunks: Vec::new(),
            hash: ContentHash::new(
                SchemaId::new("tentaforge-model-tensor", 2).expect("a schema"),
                [0; 32],
            ),
            provenance: "gguf".to_owned(),
        };
        // A gap between the two weights tensors, so the furthest end (5 096) is not the sum of
        // their lengths (5 000), which would under-state an arena with padding in it (round 2).
        let tensors = [
            tensor(0, 4096, 1000),
            tensor(0, 0, 4000),
            tensor(1, 9000, 77),
            tensor(1, 0, 12),
        ];
        assert_eq!(weights_end(&tensors), 5096);
        assert_eq!(weights_end(&tensors[2..]), 0, "no weights, no arena");
    }

    /// The admitted `BF16` 4B reranker, or `None` with a note where the converted file is absent.
    fn bf16_reranker(original: &mut crate::model::ModelAdmissionBody) -> Option<&AdmittedModel> {
        let path = Path::new(tenta_test_models::path(
            "hf-embed/converted/Qwen3-Reranker-4B-BF16.gguf",
        ));
        if !path.is_file() {
            eprintln!(
                "skipped: the converted Qwen3-Reranker 4B BF16 file is absent at {}",
                path.display()
            );
            return None;
        }
        assert!(
            crate::model::AdmittedModel::admit(original, path),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = original.model().expect("admitted reranker");
        assert!(
            model
                .is_release(&releases::QWEN3_RERANKER_4B_BF16)
                .expect("the file reads")
        );
        let shape = model.declared_shape().expect("the dense qwen3 shape");
        assert_eq!(shape.layers, 36);
        assert_eq!(shape.hidden, 2560);
        Some(model)
    }

    /// **The 4B reranker kept as released is admitted, and its load is refused by name where the backend does not
    /// declare the product** (ignored: it hashes the 8 GB converted file). The file is the `BF16` profile's exact
    /// identity, its shape is the `Q8_0` twin's (36 layers of width 2560, 32 query heads over 8 key heads), and under
    /// AMD's, NVIDIA's and the CPU's declarations the manifest is refused at its first `BF16` matrix with or without
    /// the bridges NVIDIA and the Apple GPU cross for the NVFP4 profile: no backend is handed a `BF16` encoder matrix
    /// it does not compute, and none reads it as `Q8_0`. Skipped, with a note, where the file is absent.
    #[test]
    #[ignore = "reads the converted 8 GB Qwen3-Reranker 4B BF16 file without a device"]
    fn the_bf16_reranker_is_admitted_and_its_load_refused_by_name() {
        let mut original = crate::model::ModelAdmissionBody::prepare();
        let Some(model) = bf16_reranker(&mut original) else {
            return;
        };
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
        ] {
            let native =
                crate::products::ProductTable::of_backend(backend, WeightBridges::NONE).native();
            assert_eq!(native, NativeEncodings::NONE, "{backend}");
            for bridges in [
                WeightBridges::NONE,
                WeightBridges {
                    fp8_channel_to_q8_0: true,
                    bf16_to_q8_0: true,
                },
            ] {
                let refusal = ManifestProducer::produce_with(model, &schema, None, bridges, native)
                    .map(|_| ())
                    .expect_err("the backend does not compute a BF16 encoder matrix");
                assert!(
                    refusal.to_string().contains(QWEN3_BF16_ENCODER_NOT_LANDED),
                    "{backend}: {refusal}"
                );
            }
        }
    }

    /// **The Apple GPU's declaration produces the 4B reranker kept as released** (ignored: it hashes and reads the
    /// 8 GB converted file). Every matrix, the tied embedding included, is the resident `BF16` step (512 bytes a
    /// 256-value step, interleaved in 32s, rows padded to 128) and every norm `F32`; the manifest decodes against the
    /// metadata validator; and the uploaded bytes of a layer's key projection and of the embedding's last group (its
    /// padding rows) are the file's values, each two-byte value copied unchanged to its place in the step. Skipped,
    /// with a note, where the file is absent.
    #[test]
    #[ignore = "reads the converted 8 GB Qwen3-Reranker 4B BF16 file without a device"]
    fn the_apple_gpu_produces_the_bf16_reranker_with_the_files_bytes() {
        use std::io::{Read, Seek, SeekFrom};
        let mut original = crate::model::ModelAdmissionBody::prepare();
        let Some(model) = bf16_reranker(&mut original) else {
            return;
        };
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        let native = crate::products::ProductTable::of_backend(
            crate::graph::APPLE_GPU_REALIZATION_ID,
            WeightBridges::NONE,
        )
        .native();
        assert!(native.qwen3_encoder_bf16);
        let produced =
            ManifestProducer::produce_with(model, &schema, None, WeightBridges::NONE, native)
                .expect("the BF16 manifest");
        let sources = &produced.resident_metadata().sources;
        let matrices = sources
            .iter()
            .filter(|source| source.source_encoding != 0)
            .inspect(|source| {
                assert_eq!(source.source_encoding, 1, "{}", source.name);
                assert_eq!(
                    source.destination_encoding,
                    tenta_core_types::encoding_code::BF16_RESIDENT,
                    "{}",
                    source.name
                );
                assert_eq!(
                    source.destination_block_bytes as usize,
                    tenta_execution_artifact::BF16_STEP_BYTES,
                    "{}",
                    source.name
                );
                assert_eq!(
                    (
                        source.destination_rows % 128,
                        source.destination_group_shift
                    ),
                    (0, 5),
                    "{}",
                    source.name
                );
            })
            .count();
        assert_eq!(
            matrices,
            36 * 7 + 1,
            "seven matrices a layer and the embedding"
        );
        let record = |name: &str| {
            sources
                .iter()
                .find(|source| source.name == name)
                .unwrap_or_else(|| panic!("{name}"))
                .clone()
        };
        let key = record("blk.0.attn_k.weight");
        let embedding = record("token_embd.weight");
        assert_eq!(
            (key.source_dimensions[0], key.source_dimensions[1]),
            (2560, 1024)
        );
        // the compared windows of the weights component: the key projection whole, the embedding's last group
        let steps = (embedding.destination_columns / 256) as u64;
        let group_bytes = 32 * steps * tenta_execution_artifact::BF16_STEP_BYTES as u64;
        let last_group = u64::from(embedding.destination_rows) / 32 - 1;
        let windows = [
            (key.destination_offset, key.destination_length),
            (
                embedding.destination_offset + last_group * group_bytes,
                group_bytes,
            ),
        ];
        let mut captured: Vec<Vec<u8>> = windows
            .iter()
            .map(|(_, length)| vec![0; *length as usize])
            .collect();
        let mut covered = [0_u64; 2];
        produced
            .upload(model, |chunk| -> ServingResult<()> {
                if chunk.component != COMPONENT_WEIGHTS {
                    return Ok(());
                }
                let (start, end) = (chunk.offset, chunk.offset + chunk.bytes.len() as u64);
                for (index, (offset, length)) in windows.iter().enumerate() {
                    let (from, to) = (start.max(*offset), end.min(offset + length));
                    if from < to {
                        captured[index][(from - offset) as usize..(to - offset) as usize]
                            .copy_from_slice(
                                &chunk.bytes[(from - start) as usize..(to - start) as usize],
                            );
                        covered[index] += to - from;
                    }
                }
                Ok(())
            })
            .expect("uploaded");
        assert_eq!(
            covered,
            [windows[0].1, windows[1].1],
            "every compared byte uploaded"
        );
        let mut file = std::fs::File::open(tenta_test_models::path(
            "hf-embed/converted/Qwen3-Reranker-4B-BF16.gguf",
        ))
        .expect("the file");
        let step = tenta_execution_artifact::BF16_STEP_BYTES;
        let mut compare = |source: &ResidentMetadataSource, resident: &[u8], first_row: u64| {
            let columns = source.source_dimensions[0];
            let real_rows = source.source_dimensions[1];
            let row_bytes = columns * 2;
            let steps = (columns / 256) as usize;
            let rows = (resident.len() / (steps * step)) as u64;
            let mut row = vec![0_u8; row_bytes as usize];
            let mut values = 0_u64;
            for local in 0..rows {
                let global = first_row + local;
                if global >= real_rows {
                    continue;
                }
                file.seek(SeekFrom::Start(
                    source.source_byte_offset + global * row_bytes,
                ))
                .expect("seek");
                file.read_exact(&mut row).expect("the file's row");
                let (group, within) = ((local / 32) as usize, (local % 32) as usize);
                for at in 0..steps {
                    let base = group * steps * 32 * step + at * 32 * step + within * step;
                    for element in 0..256 {
                        let resident_at =
                            base + tenta_execution_artifact::bf16_resident_offset(element);
                        let file_at = at * step + 2 * element;
                        assert_eq!(
                            resident[resident_at..resident_at + 2],
                            row[file_at..file_at + 2],
                            "{} row {global} step {at} value {element}",
                            source.name
                        );
                        values += 1;
                    }
                }
            }
            values
        };
        assert_eq!(compare(&key, &captured[0], 0), 2560 * 1024);
        let padded = u64::from(embedding.destination_rows) - embedding.source_dimensions[1];
        assert!(padded > 0, "the embedding's last group holds padding rows");
        assert_eq!(
            compare(&embedding, &captured[1], last_group * 32),
            (32 - padded) * 2560
        );
    }

    /// **The 4B reranker's `Q8_0` twin is produced as it always was** (ignored: it hashes the 4 GB converted file).
    /// Its manifest's content address, which covers every leaf of its resident bytes, and its metadata's address are
    /// the ones pinned before the `BF16` encoder row was written into the Apple GPU's product table, under no
    /// native encoding and under every backend's. Skipped, with a note, where the file is absent.
    #[test]
    #[ignore = "reads the converted 4 GB Qwen3-Reranker 4B Q8_0 file without a device"]
    fn the_q8_reranker_manifest_is_unchanged() {
        const CONTENT: &str = "891be4c7780713f3af345bfc9eb110516f5acd7f82896d97eb28efa236a88dae";
        const METADATA: &str = "bf6fce5e702221a956de02c3502583dcb9ca04f0154be51a0b5e65809c302c0e";
        let hex = |digest: &[u8; 32]| {
            digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        let path = Path::new(tenta_test_models::path(
            "hf-embed/converted/Qwen3-Reranker-4B-Q8_0.gguf",
        ));
        if !path.is_file() {
            eprintln!(
                "skipped: the converted Qwen3-Reranker 4B Q8_0 file is absent at {}",
                path.display()
            );
            return;
        }
        let mut original = crate::model::ModelAdmissionBody::prepare();
        assert!(
            crate::model::AdmittedModel::admit(&mut original, path),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = original.model().expect("admitted reranker");
        assert!(
            model
                .is_release(&releases::QWEN3_RERANKER_4B_Q8_0)
                .expect("the file reads")
        );
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
            crate::graph::APPLE_GPU_REALIZATION_ID,
        ] {
            let produced = ManifestProducer::produce_with(
                model,
                &schema,
                None,
                WeightBridges::NONE,
                crate::products::ProductTable::of_backend(backend, WeightBridges::NONE).native(),
            )
            .expect("the Q8_0 manifest");
            assert_eq!(
                hex(produced.content_address().digest()),
                CONTENT,
                "{backend}"
            );
            assert_eq!(
                hex(produced
                    .metadata_address()
                    .expect("metadata address")
                    .digest()),
                METADATA,
                "{backend}"
            );
        }
    }

    /// **The converted Polish reranker is admitted by its frozen identity and produced through the post-norm road**
    /// (ignored: it reads the 1.77 GB file twice). The admitted file's general snapshot is refused by name (one snapshot
    /// a model), the manifest decodes back to itself with one tensor a source, its snapshot is the load snapshot the
    /// session begins with, and every leaf covers its tensor's `F32` bytes.
    #[test]
    #[ignore = "reads the converted 1.77 GB Polish reranker without a device"]
    fn producer_emits_and_decodes_the_post_norm_manifest_of_the_reranker() {
        let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
        let mut original = crate::model::ModelAdmissionBody::prepare();
        assert!(
            crate::model::AdmittedModel::admit(&mut original, Path::new(path)),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = original.model().expect("admitted reranker");
        assert!(
            model
                .is_release(&releases::POLISH_RERANKER_ROBERTA_V3_F32)
                .expect("the file reads")
        );
        assert!(
            model
                .snapshot()
                .expect_err("one snapshot a model")
                .to_string()
                .contains("post_norm_load_snapshot")
        );
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        let produced = ManifestProducer::produce(model, &schema).expect("produced manifest");
        let manifest = produced.manifest();
        let decoded = ExecutionManifest::decode(&manifest.encode().expect("encoded"))
            .expect("decoded manifest");
        assert_eq!(&decoded, manifest);
        assert_eq!(manifest.tensors.len(), 392);
        assert_eq!(manifest.schedule_class, 1);
        assert_eq!(produced.resident_metadata().metadata_version, 9);
        let load =
            crate::post_norm_artifact::post_norm_load_snapshot(model).expect("load snapshot");
        assert_eq!(
            load.snapshot_hash,
            tenta_device::plugin::repr::ContentHashRepr::of(&manifest.model_snapshot_hash)
                .expect("a hash")
        );
        for tensor in &manifest.tensors {
            assert_eq!(
                u64::try_from(tensor.chunks.len()).expect("a count"),
                tensor
                    .length
                    .div_ceil(tenta_execution_artifact::TREE_CHUNK_BYTES),
                "{}",
                tensor.name
            );
        }
    }

    /// **Gemma 4 E2B's QAT file is admitted by its frozen identity and produced through the Gemma 4 text road**
    /// (ignored: it reads the 3.3 GB file twice). The admitted file's general snapshot is refused by name (one snapshot
    /// a model); the manifest decodes back to itself with the file's 541 tensors, each kept in its own encoding and
    /// length, its snapshot is the load snapshot, and its metadata's per-layer table is the amendment's: layers 15 to 34
    /// read layer 13 (sliding) and 14 (full), as the file's layer pattern and shared count say.
    ///
    /// **Byte for byte:** every tensor's destination leaves are the leaves of its bytes read straight from the file,
    /// checked for one tensor of each encoding and a spread sample (every one is also held to its admission SHA-256 by
    /// the producer's copy).
    #[test]
    #[ignore = "reads Gemma 4 E2B's 3.3 GB QAT file without a device"]
    fn producer_emits_and_decodes_the_gemma4_manifest_of_e2b_byte_for_byte() {
        use std::io::{Read, Seek, SeekFrom};
        use tenta_execution_artifact::{
            GEMMA4_FULL_ATTENTION, GEMMA4_SLIDING_ATTENTION, GEMMA4_TABLE_PART,
            GEMMA4_TABLE_SOURCE, GEMMA4_WEIGHTS_PART, chunk_leaves, gemma4_weight_parts,
        };
        let path = tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf");
        if !Path::new(path).is_file() {
            eprintln!("skipped: Gemma 4 E2B's GGUF is not present at {path}");
            return;
        }
        let mut original = crate::model::ModelAdmissionBody::prepare();
        assert!(
            crate::model::AdmittedModel::admit(&mut original, Path::new(path)),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = original.model().expect("admitted Gemma 4");
        assert!(
            model
                .is_release(&releases::GEMMA4_E2B_QAT_Q4_0)
                .expect("the file reads")
        );
        assert!(
            model
                .snapshot()
                .expect_err("one snapshot a model")
                .to_string()
                .contains("gemma4_load_snapshot")
        );
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        let produced = ManifestProducer::produce(model, &schema).expect("produced manifest");
        let manifest = produced.manifest();
        let decoded = ExecutionManifest::decode(&manifest.encode().expect("encoded"))
            .expect("decoded manifest");
        assert_eq!(&decoded, manifest);
        assert_eq!(manifest.tensors.len(), 541);
        assert_eq!(manifest.schedule_class, 1);
        assert_eq!(manifest.regions.len(), 2);
        let resident = produced.resident_metadata();
        assert_eq!(resident.metadata_version, 10);
        let load = crate::gemma4_artifact::gemma4_load_snapshot(model).expect("load snapshot");
        assert_eq!(
            load.snapshot_hash,
            tenta_device::plugin::repr::ContentHashRepr::of(&manifest.model_snapshot_hash)
                .expect("a hash")
        );
        // the block against the amendment, the per-layer table derived here from the file's own keys
        let block = resident.gemma4.as_ref().expect("the block");
        let document = model.source().document();
        let Some(tenta_model_formats::MetadataArray::Bool(pattern)) =
            document.array("gemma4.attention.sliding_window_pattern")
        else {
            panic!("the file's layer pattern");
        };
        assert_eq!(pattern.len(), 35);
        assert_eq!(block.layers.len(), 35);
        for (index, (layer, sliding)) in block.layers.iter().zip(pattern).enumerate() {
            assert_eq!(*sliding, index % 5 != 4, "the file's pattern at {index}");
            let expected = match (index, sliding) {
                (0..=14, _) => index as u32,
                (_, true) => 13,
                (_, false) => 14,
            };
            assert_eq!(layer.producer, expected, "{index}");
            assert_eq!(
                layer.attention,
                if *sliding {
                    GEMMA4_SLIDING_ATTENTION
                } else {
                    GEMMA4_FULL_ATTENTION
                }
            );
            assert_eq!(layer.head_width, if *sliding { 256 } else { 512 });
            assert_eq!(layer.feed_forward, if index < 15 { 6144 } else { 12_288 });
        }
        assert_eq!(
            (
                block.hidden,
                block.query_heads,
                block.uniform_kv_heads(),
                block.vocabulary
            ),
            (1536, 8, Some(1), 262_144)
        );
        assert_eq!(
            (block.context, block.sliding_window, block.per_layer_input),
            (131_072, 512, 256)
        );
        assert_eq!(f32::from_bits(block.sliding_rope_base_bits), 1e4);
        assert_eq!(f32::from_bits(block.full_rope_base_bits), 1e6);
        assert_eq!(f32::from_bits(block.soft_cap_bits), 30.0);
        assert_eq!(f32::from_bits(block.embedding_scale_bits), 39.25);
        assert_eq!(f32::from_bits(block.epsilon_bits), 1e-6);
        // the two weights parts: the per-layer token table alone in the arena's tail, on a page
        let [rest, table] = gemma4_weight_parts(resident).expect("parts");
        assert_eq!(
            (rest.name, table.name),
            (GEMMA4_WEIGHTS_PART, GEMMA4_TABLE_PART)
        );
        assert_eq!(table.offset % 4096, 0);
        assert_eq!(table.offset + table.length, manifest.spans[0].length);
        assert!(table.length >= 8960 / 256 * 210 * 262_144);
        // every tensor in its own encoding, its length the file's, its leaves those of the file's bytes
        let descriptors = model.tensor_descriptors();
        let data_offset = model.source_data_offset();
        let mut file = std::fs::File::open(path).expect("the file");
        let mut kinds = std::collections::BTreeMap::new();
        for (index, tensor) in manifest.tensors.iter().enumerate() {
            let descriptor = descriptors
                .iter()
                .find(|descriptor| descriptor.name == tensor.name)
                .expect("a file tensor");
            let encoding = match descriptor.quantization {
                tenta_model_formats::QuantizationType::F32 => 0,
                tenta_model_formats::QuantizationType::F16 => 2,
                tenta_model_formats::QuantizationType::Q6K => 4,
                tenta_model_formats::QuantizationType::Q4_0 => {
                    tenta_core_types::encoding_code::Q4_0_SOURCE
                }
                other => panic!("{} is {other:?}", tensor.name),
            };
            assert_eq!(tensor.encoding, encoding, "{}", tensor.name);
            assert_eq!(tensor.length, descriptor.byte_len, "{}", tensor.name);
            assert_eq!(tensor.dimensions, descriptor.dimensions, "{}", tensor.name);
            assert_eq!(
                tensor.span,
                u32::from(descriptor.dimensions.len() == 1),
                "{}",
                tensor.name
            );
            let first_of_its_kind = kinds.insert(encoding, ()).is_none();
            if first_of_its_kind || index % 37 == 0 || tensor.name == GEMMA4_TABLE_SOURCE {
                let mut bytes = vec![0_u8; usize::try_from(descriptor.byte_len).expect("a length")];
                file.seek(SeekFrom::Start(data_offset + descriptor.relative_offset))
                    .expect("seek");
                file.read_exact(&mut bytes).expect("the tensor's bytes");
                assert_eq!(chunk_leaves(&bytes), tensor.chunks, "{}", tensor.name);
            }
        }
        assert_eq!(kinds.len(), 4, "every encoding the profile keeps");
        // the full layers' proportional rotary: 64 of the 256 pairs turn, the other 192 carry a factor that stops them
        let freqs = descriptors
            .iter()
            .find(|descriptor| descriptor.name == "rope_freqs.weight")
            .expect("rope_freqs");
        let mut bytes = vec![0_u8; 1024];
        file.seek(SeekFrom::Start(data_offset + freqs.relative_offset))
            .expect("seek");
        file.read_exact(&mut bytes).expect("rope_freqs");
        let factors: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        assert!(factors[..64].iter().all(|factor| *factor == 1.0));
        assert!(factors[64..].iter().all(|factor| *factor >= 1e30));
    }

    /// **Gemma 4 E4B's QAT file is produced through the same road** (slice 9; ignored: it reads the 5.2 GB file): the
    /// manifest decodes back to itself with the file's 666 tensors, its snapshot is the load snapshot, its block is the
    /// closed E4B block (42 layers, two key/value heads, the shared layers reading layers 22 and 23), the per-layer token
    /// table (10,752 wide) alone in the arena's tail on a page.
    #[test]
    #[ignore = "reads Gemma 4 E4B's 5.2 GB QAT file without a device"]
    fn producer_emits_and_decodes_the_gemma4_manifest_of_e4b() {
        use tenta_execution_artifact::{GEMMA4_TABLE_SOURCE, gemma4_weight_parts};
        let path = tenta_test_models::path("bench/gemma-4-E4B_q4_0-it.gguf");
        if !Path::new(path).is_file() {
            eprintln!("skipped: Gemma 4 E4B's GGUF is not present at {path}");
            return;
        }
        let mut original = crate::model::ModelAdmissionBody::prepare();
        assert!(
            crate::model::AdmittedModel::admit(&mut original, Path::new(path)),
            "admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = original.model().expect("admitted Gemma 4 E4B");
        assert!(
            model
                .is_release(&releases::GEMMA4_E4B_QAT_Q4_0)
                .expect("the file reads")
        );
        let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
        let produced = ManifestProducer::produce(model, &schema).expect("produced manifest");
        let manifest = produced.manifest();
        let decoded = ExecutionManifest::decode(&manifest.encode().expect("encoded"))
            .expect("decoded manifest");
        assert_eq!(&decoded, manifest);
        assert_eq!(manifest.tensors.len(), 666);
        let resident = produced.resident_metadata();
        let load = crate::gemma4_artifact::gemma4_load_snapshot(model).expect("load snapshot");
        assert_eq!(
            load.snapshot_hash,
            tenta_device::plugin::repr::ContentHashRepr::of(&manifest.model_snapshot_hash)
                .expect("a hash")
        );
        assert_eq!(
            resident.gemma4.as_ref().expect("the block"),
            &tenta_execution_artifact::gemma4_e4b_block().expect("the closed block")
        );
        let [_, table] = gemma4_weight_parts(resident).expect("parts");
        assert_eq!(table.offset % 4096, 0);
        assert_eq!(table.offset + table.length, manifest.spans[0].length);
        let source = manifest
            .tensors
            .iter()
            .find(|tensor| tensor.name == GEMMA4_TABLE_SOURCE)
            .expect("the per-layer table");
        assert_eq!(source.dimensions, vec![10_752, 262_144]);
        assert!(table.length >= source.length);
    }

    #[test]
    #[ignore = "reads the canonical 290 MiB Gemma text model without a device"]
    fn producer_emits_and_decodes_a_gemma_manifest_from_the_retained_file() {
        let (produced, metadata) = run_real_producer(
            Path::new(tenta_test_models::path(
                "bench/embeddinggemma-2-Q8_0-canonical.gguf",
            )),
            releases::EMBEDDINGGEMMA2_Q8_0,
        );
        assert_eq!(metadata.metadata_version, 2);
        assert_eq!(metadata.sources.len(), 412);
        assert_eq!(metadata.layers.len(), 24);
        assert_eq!(metadata.shape.vocabulary, 262_144);
        assert_eq!(
            (
                metadata.shape.hidden,
                metadata.shape.head_dim,
                metadata.shape.kv_heads
            ),
            (512, 512, 1)
        );
        assert!(
            !metadata
                .sources
                .iter()
                .any(|source| source.name == "output.weight")
        );
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        assert_eq!(produced.manifest().profile.name, "amd-gemma-embedding2");
        for (ordinal, layer) in metadata.layers.iter().enumerate() {
            let full = [5, 11, 17, 23].contains(&ordinal);
            assert_eq!(layer.layer_kind, if full { 2 } else { 3 });
            assert_eq!(layer.planes.len(), 9);
            assert_eq!(layer.norms.len(), 8);
            let source = metadata
                .sources
                .iter()
                .find(|source| source.name == format!("blk.{ordinal}.attn_q.weight"))
                .unwrap();
            assert_eq!(
                source.source_dimensions,
                [512, if full { 2048 } else { 1024 }]
            );
        }
    }

    #[test]
    #[ignore = "reads the read-only 4.2 GiB benchmark model"]
    fn admitting_and_producing_together_gives_the_same_manifest() {
        let path = Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
        let mut original = OriginalModelProduction::prepare(
            crate::moe_artifact::RoutedEngine::Declared,
            crate::products::ProductTable::of_backend(
                crate::graph::AMD_REALIZATION_ID,
                crate::producer::WeightBridges::NONE,
            ),
        );
        assert!(ManifestProducer::admit_and_produce(
            &mut original,
            path,
            &test_schema()
        ));
        let model = original.model().expect("admitted model");
        let together = original.produced().expect("overlapped manifest");
        let pass = original.pass().expect("overlapped pass");
        assert_eq!(pass, &ProducerPass::Overlapped);
        let apart = ManifestProducer::produce(model, &test_schema()).expect("sequential");
        assert_eq!(together.content_address(), apart.content_address());
        assert_eq!(together, &apart);
    }

    /// **The overlapped pass, and each way it falls back, give the sequential pass's leaves.**
    ///
    /// The gate's version of `admitting_and_producing_together_gives_the_same_manifest`. A frozen
    /// admission needs the frozen file (its length identifies the profile), so the admission here
    /// is the fixture's directory handed to the same `overlap_admission` production runs, over the
    /// retained tiny file. What differs between the two ways a manifest is produced is only where
    /// its leaves come from (`leaves_of`); the rest of `produce_with` is one code path. So: the
    /// overlapped leaves equal the sequential ones; a panicking early pass and a directory never
    /// reached are both named, and fall back to exactly the sequential leaves; and a refused
    /// early pass is a refusal, never a silent fallback.
    ///
    /// **Mutation caught.** A panicked early pass reported as `Overlapped`; a refused early pass
    /// swallowed into the fallback.
    #[cfg(feature = "fixture")]
    #[test]
    #[cfg(unix)]
    fn the_overlapped_pass_and_its_fallbacks_give_the_sequential_leaves() {
        let (path, model) = crate::model::tests::tiny_model("producer-overlap");
        let descriptors = model.tensor_descriptors();
        let sources = sorted_descriptors(&model)
            .iter()
            .map(|descriptor| {
                source_record(
                    descriptor,
                    &descriptors,
                    ProducerProfile::Dense,
                    model.source_data_offset(),
                    model.source_artifact_hash().expect("artifact hash"),
                    model
                        .tensor_source_hash(&descriptor.name)
                        .expect("admitted tensor hash"),
                    NativeEncodings::NONE,
                )
            })
            .collect::<ServingResult<Vec<_>>>()
            .expect("source records");
        let sequential = leaves_of(&model, &sources, None).expect("sequential leaves");
        assert!(!sequential.is_empty());

        let file = std::fs::File::open(&path).expect("retained fixture");
        let streamed: tenta_model_formats::StreamWatermark =
            std::sync::Arc::new(AtomicU64::new(u64::MAX));
        let admit = |receiver: &mut dyn tenta_model_formats::FrozenDirectoryReceiver,
                     _: &mut tenta_model_formats::OriginalDirectoryBody|
         -> ServingResult<()> {
            receiver
                .receive(tenta_model_formats::FrozenDirectoryView {
                    file: &file,
                    tensors: &descriptors,
                    data_offset: model.source_data_offset(),
                    family: Some(model.recognised().family),
                    watermark: &streamed,
                })
                .expect("the original fixture directory receiver");
            Ok(())
        };

        let mut original_overlap = OriginalOverlapFrame::prepare();
        let ((), early, pass) = overlap_admission(
            admit,
            &|file, tensors, offset, profile, trail| {
                early_pass(
                    file,
                    tensors,
                    offset,
                    profile,
                    ProductTable::of_backend(crate::graph::AMD_REALIZATION_ID, WeightBridges::NONE),
                    trail,
                )
            },
            &mut original_overlap,
        )
        .expect("overlapped");
        assert_eq!(pass, ProducerPass::Overlapped);
        assert!(early.is_some());
        assert_eq!(
            leaves_of(&model, &sources, early).expect("overlapped leaves"),
            sequential
        );

        let panicking = |_: &std::fs::File,
                         _: &[TensorDescriptor],
                         _: u64,
                         _: tenta_core_types::ModelFamily,
                         _: Trail<'_>|
         -> ServingResult<EarlyPass> { panic!("the early pass panicked") };
        let mut panicked_overlap = OriginalOverlapFrame::prepare();
        let ((), early, pass) =
            overlap_admission(admit, &panicking, &mut panicked_overlap).expect("fell back");
        assert_eq!(
            pass,
            ProducerPass::Sequential(SequentialCause::EarlyPassPanicked)
        );
        assert!(early.is_none());
        assert_eq!(
            leaves_of(&model, &sources, early).expect("fallback leaves"),
            sequential
        );

        let mut unreached_overlap = OriginalOverlapFrame::prepare();
        let ((), early, pass) = overlap_admission(
            |_, _| Ok::<(), ServingRefusal>(()),
            &|file, tensors, offset, profile, trail| {
                early_pass(
                    file,
                    tensors,
                    offset,
                    profile,
                    ProductTable::of_backend(crate::graph::AMD_REALIZATION_ID, WeightBridges::NONE),
                    trail,
                )
            },
            &mut unreached_overlap,
        )
        .expect("no directory");
        assert_eq!(
            pass,
            ProducerPass::Sequential(SequentialCause::DirectoryNotReached)
        );
        assert!(early.is_none());

        let refusing = |_: &std::fs::File,
                        _: &[TensorDescriptor],
                        _: u64,
                        _: tenta_core_types::ModelFamily,
                        _: Trail<'_>|
         -> ServingResult<EarlyPass> {
            Err(refusal("tensor weight changed after admission"))
        };
        let mut refused_overlap = OriginalOverlapFrame::prepare();
        assert!(overlap_admission(admit, &refusing, &mut refused_overlap).is_err());

        drop(model);
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn leaf_sink_cuts_leaves_from_the_first_byte_whatever_the_pieces() {
        let bytes: Vec<u8> = (0..3 * LEAF_BYTES + 12_345)
            .map(|index| (index % 241) as u8)
            .collect();
        let expected = tenta_execution_artifact::chunk_leaves(&bytes);
        for piece in [
            1,
            4096,
            7_777,
            LEAF_BYTES - 1,
            LEAF_BYTES,
            LEAF_BYTES + 3,
            bytes.len(),
        ] {
            let mut sink = LeafSink::new(bytes.len() as u64).expect("sink");
            for part in bytes.chunks(piece) {
                sink.push(part);
            }
            assert_eq!(sink.finish(), expected, "pieces of {piece}");
        }
    }

    #[test]
    fn producer_hashes_use_the_declared_domain() {
        let source = hash_bytes("gguf-artifact", b"model").expect("source hash");
        let span = hash_bytes("tentaforge-model-span", b"model").expect("span hash");
        assert_ne!(source, span);
        assert_eq!(source.domain().name(), "gguf-artifact");
        assert_eq!(span.domain().name(), "tentaforge-model-span");
    }

    #[test]
    fn producer_buffer_and_alignment_are_bounded() {
        let buffer = bounded_buffer(SOURCE_CHUNK_BYTES).expect("bounded buffer");
        assert_eq!(buffer.len(), SOURCE_CHUNK_BYTES);
        assert_eq!(align_up(257, 256).expect("alignment"), 512);
        assert!(align_up(u64::MAX, 256).is_err());
    }

    #[test]
    fn producer_uses_the_closed_resident_profile_mapping() {
        use tenta_execution_artifact::ResidentProfileKind;
        let dense = super::super::model::resident_profile(ResidentProfileKind::DenseNative)
            .expect("dense resident profile");
        assert_eq!(dense.name, "amd-dense-native");
        let nvfp4 = super::super::model::resident_profile(ResidentProfileKind::Qwen36Nvfp4Mixed)
            .expect("NVFP4 resident profile");
        assert_eq!(nvfp4.name, "amd-qwen36-nvfp4");
        assert_eq!(profile_kind(&nvfp4), Ok(ProducerProfile::Nvfp4));
        let qwen3 = super::super::model::resident_profile(ResidentProfileKind::Qwen3Dense)
            .expect("qwen3 profile");
        assert_eq!(qwen3.name, "amd-qwen3-dense");
        assert_eq!(profile_kind(&qwen3), Ok(ProducerProfile::Qwen3Dense));
        let llama = super::super::model::resident_profile(ResidentProfileKind::LlamaBidirectional)
            .expect("Nemotron profile");
        assert_eq!(
            (llama.name.as_str(), llama.version),
            ("amd-llama-bidirectional", 1)
        );
        assert_eq!(
            profile_kind(&llama),
            Ok(ProducerProfile::LlamaBidirectional)
        );
    }

    /// The directory of a converted Nemotron file as admission reads it, in name order: 16 layers
    /// of seven `Q8_0` matrices and two F32 norms, the `Q8_0` embedding, the output norm, the 32
    /// Llama-3 rotary divisors and, for the reranker, the F32 score row.
    fn nemotron_directory(score_head: bool) -> Vec<TensorDescriptor> {
        use crate::QuantizationType::{F32, Q8_0};
        let mut entries: Vec<(String, Vec<u64>, crate::QuantizationType)> = Vec::new();
        for layer in 0..16 {
            for (suffix, dimensions) in [
                ("attn_q.weight", [2048, 2048]),
                ("attn_k.weight", [2048, 512]),
                ("attn_v.weight", [2048, 512]),
                ("attn_output.weight", [2048, 2048]),
                ("ffn_gate.weight", [2048, 8192]),
                ("ffn_up.weight", [2048, 8192]),
                ("ffn_down.weight", [8192, 2048]),
            ] {
                entries.push((format!("blk.{layer}.{suffix}"), dimensions.to_vec(), Q8_0));
            }
            for suffix in ["attn_norm.weight", "ffn_norm.weight"] {
                entries.push((format!("blk.{layer}.{suffix}"), vec![2048], F32));
            }
        }
        entries.push(("token_embd.weight".to_owned(), vec![2048, 128_256], Q8_0));
        entries.push(("output_norm.weight".to_owned(), vec![2048], F32));
        entries.push(("rope_freqs.weight".to_owned(), vec![32], F32));
        if score_head {
            entries.push(("cls.output.weight".to_owned(), vec![2048, 1], F32));
        }
        let mut offset = 0_u64;
        let mut directory: Vec<TensorDescriptor> = entries
            .into_iter()
            .map(|(name, dimensions, quantization)| {
                let elements: u64 = dimensions.iter().product();
                let byte_len = if quantization == Q8_0 {
                    elements / 32 * 34
                } else {
                    elements * 4
                };
                let descriptor = TensorDescriptor {
                    name,
                    dimensions,
                    quantization,
                    relative_offset: offset,
                    byte_len,
                };
                offset += byte_len.next_multiple_of(32);
                descriptor
            })
            .collect();
        directory.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        directory
    }

    /// The resident metadata `produce_with` builds for `directory` under `profile`, before any
    /// byte is read, and the context the codec checks it in.
    fn synthetic_metadata(
        directory: &[TensorDescriptor],
        profile: ProducerProfile,
        frozen: ReleasePin,
        shape: tenta_core_types::ModelShape,
        selected: bool,
    ) -> ServingResult<(ResidentMetadata, ResidentMetadataContext<'static>)> {
        let hash = |domain: &str, byte: u8| {
            ContentHash::new(SchemaId::of_source(domain).expect("schema"), [byte; 32])
        };
        let data_offset = 4096;
        let mut sources = if selected {
            manifest_descriptors(directory, profile).collect::<Vec<_>>()
        } else {
            directory.iter().collect()
        }
        .into_iter()
        .map(|descriptor| {
            source_record(
                descriptor,
                directory,
                profile,
                data_offset,
                hash("gguf-artifact", 1),
                hash("tentaforge-model-source", 2),
                NativeEncodings::NONE,
            )
        })
        .collect::<ServingResult<Vec<_>>>()?;
        sources.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        assign_layout(&mut sources, shape.layers, profile)?;
        let metadata = ResidentMetadata {
            metadata_version: if profile == ProducerProfile::GemmaEmbedding2 {
                2
            } else {
                1
            },
            attention_kinds: if profile == ProducerProfile::GemmaEmbedding2 {
                tenta_execution_artifact::GEMMA_EMBEDDING2_ATTENTION_KINDS.to_vec()
            } else {
                Vec::new()
            },
            embedding_scale_bits: if profile == ProducerProfile::GemmaEmbedding2 {
                0x41b504f3
            } else {
                1.0_f32.to_bits()
            },
            per_layer_input: if profile == ProducerProfile::GemmaEmbedding2 {
                512
            } else {
                0
            },
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: hash("model-snapshot", 3),
            architecture_name: architecture_name(profile).to_owned(),
            shape,
            sources: sources.clone(),
            layers: layers(&sources, shape.layers, profile)?,
            head_source_index: source_index(
                &sources,
                if profile.ties_head_of(&sources) {
                    "token_embd.weight"
                } else {
                    "output.weight"
                },
            )?,
            output_norm_source_index: source_index(&sources, "output_norm.weight")?,
            embedding_source_index: source_index(&sources, "token_embd.weight")?,
            schedule_class: schedule_class(profile),
            regions: regions(shape.layers, profile)?,
        };
        let length = directory
            .iter()
            .map(|descriptor| data_offset + descriptor.relative_offset + descriptor.byte_len)
            .max()
            .expect("tensors");
        let context = ResidentMetadataContext {
            profile: lookup_resident_profile(&super::super::model::resident_profile(
                super::super::model::resident_profile_kind(frozen.family(), directory),
            )?)
            .map_err(|error| refusal(error.to_string()))?,
            manifest: None,
            admitted_source: Box::leak(Box::new(AdmittedSourceDescriptor {
                identity: hash("gguf-artifact", 1),
                length,
            })),
            expected_model_snapshot: Box::leak(Box::new(hash("model-snapshot", 3))),
            expected_binding_schema: Box::leak(Box::new(BindingSchemaExpectation {
                id: "decode-v1".to_owned(),
                version: 1,
                hash: hash("binding-schema", 4),
            })),
        };
        Ok((metadata, context))
    }

    fn gemma_directory() -> Vec<TensorDescriptor> {
        gemma_directory_of(|_, stored| stored)
    }

    /// The Gemma directory with the encoding of every weight (not norm) chosen by `encoding`, which
    /// is given the name and the `Q8_0` the canonical file stores it in.
    fn gemma_directory_of(
        encoding: impl Fn(&str, crate::QuantizationType) -> crate::QuantizationType,
    ) -> Vec<TensorDescriptor> {
        use crate::QuantizationType::{F32, Q8_0};
        let mut entries: Vec<(String, Vec<u64>, crate::QuantizationType)> = vec![
            ("token_embd.weight".into(), vec![512, 262144], Q8_0),
            ("output.weight".into(), vec![512, 768], Q8_0),
            ("per_layer_model_proj.weight".into(), vec![512, 12288], Q8_0),
            ("output_norm.weight".into(), vec![512], F32),
            ("per_layer_proj_norm.weight".into(), vec![512], F32),
        ];
        for ordinal in 0..24 {
            let full = [5, 11, 17, 23].contains(&ordinal);
            let query = if full { 2048 } else { 1024 };
            let head = if full { 512 } else { 256 };
            for (suffix, dimensions) in [
                ("attn_q.weight", [512, query]),
                ("attn_k.weight", [512, 512]),
                ("attn_v.weight", [512, 512]),
                ("attn_output.weight", [query, 512]),
                ("ffn_gate.weight", [512, 2048]),
                ("ffn_up.weight", [512, 2048]),
                ("ffn_down.weight", [2048, 512]),
                ("inp_gate.weight", [512, 512]),
                ("proj.weight", [512, 512]),
            ] {
                entries.push((format!("blk.{ordinal}.{suffix}"), dimensions.to_vec(), Q8_0));
            }
            for (suffix, length) in [
                ("attn_norm.weight", 512),
                ("ffn_norm.weight", 512),
                ("attn_q_norm.weight", head),
                ("attn_k_norm.weight", head),
                ("post_attention_norm.weight", 512),
                ("post_ffw_norm.weight", 512),
                ("post_norm.weight", 512),
                ("layer_output_scale.weight", 1),
            ] {
                entries.push((format!("blk.{ordinal}.{suffix}"), vec![length], F32));
            }
        }
        let mut offset = 0;
        let mut descriptors: Vec<_> = entries
            .into_iter()
            .map(|(name, dimensions, quantization)| {
                let quantization = if quantization == Q8_0 {
                    encoding(&name, quantization)
                } else {
                    quantization
                };
                let elements = dimensions.iter().product::<u64>();
                let byte_len = match quantization {
                    Q8_0 => elements / 32 * 34,
                    crate::QuantizationType::Q4K => elements / 256 * 144,
                    crate::QuantizationType::Q5K => elements / 256 * 176,
                    crate::QuantizationType::Q6K => elements / 256 * 210,
                    _ => elements * 4,
                };
                let result = TensorDescriptor {
                    name,
                    dimensions,
                    quantization,
                    relative_offset: offset,
                    byte_len,
                };
                offset += byte_len.next_multiple_of(32);
                result
            })
            .collect();
        descriptors.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        descriptors
    }

    /// **The K-quant files' directory reaches resident metadata the independent codec admits**
    /// (TF-P02-089, profile version 2): every matrix keeps its own format, interleaved, the `Q4_K`
    /// embedding is the raw row-major code 3, the per-layer input projection is the `Q5_K` step, and
    /// a `Q5_K` embedding is the interleaved `Q5_K` step.
    ///
    /// **Mutation caught:** a destination code for `Q4_K`, `Q5_K` or `Q6_K` that is not the
    /// profile's row (the codec refuses the layout), the embedding interleaved, or a `Q5_K`
    /// embedding admitted.
    #[test]
    fn the_k_quant_gemma_directory_reaches_metadata_the_codec_admits() {
        use crate::QuantizationType::{Q4K, Q5K, Q6K, Q8_0};
        let shape = tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 24,
            hidden: 512,
            feed_forward: 2048,
            query_heads: 4,
            kv_heads: 1,
            head_dim: 512,
            kv_elements: 512,
            rotary_dim: 512,
            rope_base: 1e6,
            epsilon: 1e-6,
            context: 262144,
            vocabulary: 262144,
            recurrence: None,
        };
        // the UD-Q4_K_XL mix: Q4_K matrices and embedding, Q5_K input projection, Q6_K head
        let directory = gemma_directory_of(|name, stored| match name {
            "output.weight" => Q6K,
            "per_layer_model_proj.weight" => Q5K,
            _ if name.ends_with("inp_gate.weight") || name.ends_with("proj.weight") => Q8_0,
            _ => {
                let _ = stored;
                Q4K
            }
        });
        let (metadata, context) = synthetic_metadata(
            &directory,
            ProducerProfile::GemmaEmbedding2,
            releases::EMBEDDINGGEMMA2_UD_Q4_K_XL,
            shape,
            true,
        )
        .expect("the K-quant directory yields metadata");
        metadata
            .encode(&context)
            .expect("the independent codec admits the K-quant layout");
        let find = |name: &str| {
            metadata
                .sources
                .iter()
                .find(|source| source.name == name)
                .expect("a source")
        };
        let encodings = |name: &str| {
            let source = find(name);
            (source.source_encoding, source.destination_encoding)
        };
        assert_eq!(encodings("token_embd.weight"), (3, 3));
        assert_eq!(find("token_embd.weight").destination_group_shift, 0);
        assert_eq!(
            encodings("per_layer_model_proj.weight"),
            (
                tenta_core_types::encoding_code::Q5_K_SOURCE,
                tenta_core_types::encoding_code::Q5_K_RESIDENT
            )
        );
        assert_eq!(encodings("blk.0.attn_q.weight"), (3, 7));
        assert_eq!(encodings("blk.7.ffn_down.weight"), (3, 7));
        assert_eq!(encodings("blk.0.inp_gate.weight"), (9, 6));
        assert!(
            !metadata
                .sources
                .iter()
                .any(|source| source.name == "output.weight"),
            "the Q6_K head stays on the host"
        );
        // a Q5_K embedding is the interleaved Q5_K step, and an encoding no gather reads is refused
        let q5_embedding = gemma_directory_of(|name, stored| match name {
            "token_embd.weight" => Q5K,
            _ => stored,
        });
        let (q5_metadata, q5_context) = synthetic_metadata(
            &q5_embedding,
            ProducerProfile::GemmaEmbedding2,
            releases::EMBEDDINGGEMMA2_UD_Q4_K_XL,
            shape,
            true,
        )
        .expect("a Q5_K embedding");
        q5_metadata
            .encode(&q5_context)
            .expect("the codec admits the Q5_K embedding");
        let embedding = q5_metadata
            .sources
            .iter()
            .find(|source| source.name == "token_embd.weight")
            .expect("the embedding");
        assert_eq!(
            (
                embedding.destination_encoding,
                embedding.destination_group_shift
            ),
            (tenta_core_types::encoding_code::Q5_K_RESIDENT, 5)
        );
        assert!(
            destination_layout(
                "token_embd.weight",
                &[512, 262_144],
                5,
                ProducerProfile::GemmaEmbedding2
            )
            .is_err()
        );
    }

    /// The Gemma directory of an MLX release converted exactly: every matrix (the host's
    /// `output.weight` too) as `I32` code words `[words, rows]` with `BF16` scales and biases
    /// `[groups, rows]` beside them, at `bits` and group 64; the norms and scalars `F32`.
    fn gemma_mlx_directory(bits: u64) -> Vec<TensorDescriptor> {
        use crate::QuantizationType::{Bf16, I32};
        let mut entries = Vec::new();
        for tensor in gemma_directory() {
            if tensor.dimensions.len() == 1 {
                entries.push((tensor.name, tensor.dimensions, crate::QuantizationType::F32));
                continue;
            }
            let (columns, rows) = (tensor.dimensions[0], tensor.dimensions[1]);
            let base = tensor
                .name
                .strip_suffix(".weight")
                .expect("a weight")
                .to_owned();
            entries.push((
                format!("{base}.weight"),
                vec![columns * bits / 32, rows],
                I32,
            ));
            entries.push((format!("{base}.scales"), vec![columns / 64, rows], Bf16));
            entries.push((format!("{base}.biases"), vec![columns / 64, rows], Bf16));
        }
        let mut offset = 0;
        let mut descriptors: Vec<_> = entries
            .into_iter()
            .map(|(name, dimensions, quantization)| {
                let elements = dimensions.iter().product::<u64>();
                let byte_len = match quantization {
                    I32 => elements * 4,
                    Bf16 => elements * 2,
                    _ => elements * 4,
                };
                let result = TensorDescriptor {
                    name,
                    dimensions,
                    quantization,
                    relative_offset: offset,
                    byte_len,
                };
                offset += byte_len.next_multiple_of(32);
                result
            })
            .collect();
        descriptors.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        descriptors
    }

    /// **An MLX Gemma directory reaches resident metadata the independent codec admits**
    /// (TF-P02-089, profile version 3): each matrix three records (codes, scales, biases), the
    /// codes the affine step at their setting, the sidecars owning no destination, the host's
    /// `output.*` left out, the per-layer projection and the embedding placed with their sidecars.
    ///
    /// **Mutation caught:** a Gemma norm or global matrix read as `Q8_0` under the affine form, a
    /// sidecar given a destination of its own, or `output.scales` kept as a resident source.
    #[test]
    fn an_mlx_gemma_directory_reaches_metadata_the_codec_admits() {
        let shape = tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 24,
            hidden: 512,
            feed_forward: 2048,
            query_heads: 4,
            kv_heads: 1,
            head_dim: 512,
            kv_elements: 512,
            rotary_dim: 512,
            rope_base: 1e6,
            epsilon: 1e-6,
            context: 262144,
            vocabulary: 262144,
            recurrence: None,
        };
        for bits in [4, 8] {
            let directory = gemma_mlx_directory(bits);
            let (metadata, context) = synthetic_metadata(
                &directory,
                ProducerProfile::GemmaEmbedding2,
                if bits == 4 {
                    releases::EMBEDDINGGEMMA2_MLX_4BIT
                } else {
                    releases::EMBEDDINGGEMMA2_MLX_8BIT
                },
                shape,
                true,
            )
            .expect("an MLX directory yields metadata");
            metadata
                .encode(&context)
                .expect("the independent codec admits the affine layout");
            let find = |name: &str| {
                metadata
                    .sources
                    .iter()
                    .find(|source| source.name == name)
                    .expect("a source")
            };
            assert_eq!(
                find("token_embd.weight").destination_encoding,
                MLX_AFFINE_RESIDENT
            );
            assert_eq!(find("token_embd.weight").source_encoding, MLX_AFFINE_SOURCE);
            assert_eq!(
                find("per_layer_model_proj.weight").destination_encoding,
                MLX_AFFINE_RESIDENT
            );
            assert_eq!(find("blk.3.ffn_down.weight").destination_columns, 2048);
            assert_eq!(find("blk.3.proj.weight").destination_columns, 512);
            assert_eq!(find("blk.5.attn_output.weight").destination_columns, 2048);
            assert_eq!(find("blk.3.attn_q.scales").destination_length, 0);
            assert!(is_affine_sidecar(find("blk.3.attn_q.biases")));
            for name in ["output.weight", "output.scales", "output.biases"] {
                assert!(
                    !metadata.sources.iter().any(|source| source.name == name),
                    "{name} stays on the host"
                );
            }
        }
    }

    #[test]
    fn gemma_constructor_preserves_declared_geometry_and_leaves_the_projector_on_host() {
        let directory = gemma_directory();
        let shape = tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 24,
            hidden: 512,
            feed_forward: 2048,
            query_heads: 4,
            kv_heads: 1,
            head_dim: 512,
            kv_elements: 512,
            rotary_dim: 512,
            rope_base: 1e6,
            epsilon: 1e-6,
            context: 262144,
            vocabulary: 262144,
            recurrence: None,
        };
        let (metadata, context) = synthetic_metadata(
            &directory,
            ProducerProfile::GemmaEmbedding2,
            releases::EMBEDDINGGEMMA2_Q8_0,
            shape,
            true,
        )
        .unwrap();
        assert_eq!(metadata.sources.len(), 412);
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        assert!(
            !metadata
                .sources
                .iter()
                .any(|source| source.name == "output.weight")
        );
        let bytes = metadata
            .encode(&context)
            .expect("the independent codec admits the produced layout");
        let tenta_execution_artifact::ExecutionArtifactRefusal::Invalid { message } =
            ResidentMetadata::decode(&bytes, &context)
                .expect_err("a constructor alone cannot authorize finalized-manifest decode");
        assert_eq!(message, "finalized manifest is required");
        let weight = metadata
            .sources
            .iter()
            .find(|source| source.name == "per_layer_model_proj.weight")
            .unwrap();
        let embedding = &metadata.sources[metadata.embedding_source_index as usize];
        assert_eq!(
            weight.destination_offset + weight.destination_length,
            embedding.destination_offset
        );
        let global_norm = metadata
            .sources
            .iter()
            .find(|source| source.name == "per_layer_proj_norm.weight")
            .unwrap();
        let output_norm = &metadata.sources[metadata.output_norm_source_index as usize];
        assert_eq!(
            output_norm.destination_offset + output_norm.destination_length,
            global_norm.destination_offset
        );
        assert!(
            synthetic_metadata(
                &directory,
                ProducerProfile::GemmaEmbedding2,
                releases::EMBEDDINGGEMMA2_Q8_0,
                shape,
                false
            )
            .and_then(|(metadata, context)| metadata
                .encode(&context)
                .map_err(|error| refusal(error.to_string())))
            .is_err()
        );
        let mut wrong = directory;
        wrong
            .iter_mut()
            .find(|tensor| tensor.name == "per_layer_model_proj.weight")
            .unwrap()
            .quantization = crate::QuantizationType::Bf16;
        assert!(
            synthetic_metadata(
                &wrong,
                ProducerProfile::GemmaEmbedding2,
                releases::EMBEDDINGGEMMA2_Q8_0,
                shape,
                true
            )
            .is_err()
        );
    }

    /// The Nemotron shape both converted files declare.
    const NEMOTRON_SHAPE: tenta_core_types::ModelShape = tenta_core_types::ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 500_000.0,
        epsilon: 1.0e-5,
        context: 131_072,
        vocabulary: 128_256,
        recurrence: None,
    };

    /// **The producer lays a Nemotron file out as the codec admits it** (ADR-0016 amendment of
    /// 2026-10-07), with no model file: from each file's directory it writes 147 source records —
    /// 16 layers of nine, the output norm, the rotary divisors, the tied embedding — every layer
    /// kind 2, the `Q8_0` planes as the resident step, the divisors directly after the output
    /// norm, and leaves the reranker's score row to the host. The codec then encodes the metadata
    /// under `amd-llama-bidirectional`.
    ///
    /// **Mutation caught.** The score row kept as a source (the codec refuses the 148th), the
    /// divisors left where `source_record` put them, the layer kind, the tied head or the norm
    /// names taken from another profile: the encoding is refused or an assertion below fails.
    #[test]
    fn the_producer_lays_out_both_nemotron_files_as_the_codec_admits() {
        for (frozen, score_head) in [
            (crate::releases::NEMOTRON_EMBED_1B_Q8_0, false),
            (crate::releases::NEMOTRON_RERANK_1B_Q8_0, true),
        ] {
            let directory = nemotron_directory(score_head);
            assert_eq!(directory.len(), frozen.tensor_count());
            let (metadata, context) = synthetic_metadata(
                &directory,
                ProducerProfile::LlamaBidirectional,
                frozen,
                NEMOTRON_SHAPE,
                true,
            )
            .expect("synthetic Nemotron metadata");
            metadata.encode(&context).expect("the codec admits it");
            assert_eq!(metadata.sources.len(), 147, "{frozen:?}");
            assert!(source_index(&metadata.sources, "cls.output.weight").is_err());
            assert!(source_index(&metadata.sources, "output.weight").is_err());
            assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
            assert!(metadata.layers.iter().all(|layer| layer.layer_kind == 2));
            assert_eq!(metadata.architecture_name, "llama");
            assert_eq!(metadata.schedule_class, 1);
            let source = |name: &str| {
                &metadata.sources[source_index(&metadata.sources, name).expect(name) as usize]
            };
            let output_norm = source("output_norm.weight");
            let divisors = source(ROTARY_DIVISORS);
            assert_eq!(
                (
                    divisors.destination_span,
                    divisors.destination_offset,
                    divisors.destination_length,
                    divisors.source_dimensions.clone(),
                ),
                (
                    1,
                    output_norm.destination_offset + output_norm.destination_length,
                    128,
                    vec![32]
                )
            );
            let embedding = source("token_embd.weight");
            assert_eq!(
                (
                    embedding.destination_encoding,
                    embedding.destination_block_bytes
                ),
                (6, 272)
            );
            assert_eq!(
                metadata.layers[0]
                    .norms
                    .iter()
                    .map(|norm| metadata.sources[norm.source_index as usize].name.as_str())
                    .collect::<Vec<_>>(),
                ["blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"]
            );
        }
        // Without the producer's exception the score row is a 148th source, and the codec refuses
        // the reranker: the exception is what lets it through, and the codec stays strict.
        let (unselected, context) = synthetic_metadata(
            &nemotron_directory(true),
            ProducerProfile::LlamaBidirectional,
            crate::releases::NEMOTRON_RERANK_1B_Q8_0,
            NEMOTRON_SHAPE,
            false,
        )
        .expect("unselected metadata");
        assert_eq!(unselected.sources.len(), 148);
        let refused = unselected
            .encode(&context)
            .expect_err("the score row is not a resident source");
        assert!(
            refused
                .to_string()
                .contains("source count does not match shape"),
            "{refused}"
        );
    }

    /// The jina v5 small shape its MLX repository declares.
    const JINA_MLX_SHAPE: tenta_core_types::ModelShape = tenta_core_types::ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 28,
        hidden: 1024,
        feed_forward: 3072,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base: 3_500_000.0,
        epsilon: 1.0e-6,
        context: 32_768,
        vocabulary: 151_936,
        recurrence: None,
    };

    /// The directory of an exact MLX conversion of jina v5 small at `bits` and `group`, in name
    /// order: 28 layers of seven matrices as `I32` code words with `F32` scales and biases, four
    /// `F32` norms, the embedding's three tensors and the output norm.
    fn jina_mlx_directory(bits: u64, group: u64) -> Vec<TensorDescriptor> {
        use crate::QuantizationType::{F32, I32};
        let mut entries: Vec<(String, Vec<u64>, crate::QuantizationType)> = Vec::new();
        let mut matrix = |name: String, columns: u64, rows: u64| {
            let base = name.strip_suffix(".weight").expect("a weight").to_owned();
            entries.push((name, vec![columns * bits / 32, rows], I32));
            for part in ["scales", "biases"] {
                entries.push((format!("{base}.{part}"), vec![columns / group, rows], F32));
            }
        };
        for layer in 0..28 {
            for (suffix, columns, rows) in [
                ("attn_q.weight", 1024, 2048),
                ("attn_k.weight", 1024, 1024),
                ("attn_v.weight", 1024, 1024),
                ("attn_output.weight", 2048, 1024),
                ("ffn_gate.weight", 1024, 3072),
                ("ffn_up.weight", 1024, 3072),
                ("ffn_down.weight", 3072, 1024),
            ] {
                matrix(format!("blk.{layer}.{suffix}"), columns, rows);
            }
        }
        matrix("token_embd.weight".to_owned(), 1024, 151_936);
        for layer in 0..28 {
            for (suffix, width) in [
                ("attn_norm.weight", 1024),
                ("ffn_norm.weight", 1024),
                ("attn_q_norm.weight", 128),
                ("attn_k_norm.weight", 128),
            ] {
                entries.push((format!("blk.{layer}.{suffix}"), vec![width], F32));
            }
        }
        entries.push(("output_norm.weight".to_owned(), vec![1024], F32));
        let mut offset = 0_u64;
        let mut directory: Vec<TensorDescriptor> = entries
            .into_iter()
            .map(|(name, dimensions, quantization)| {
                let byte_len = dimensions.iter().product::<u64>() * 4;
                let descriptor = TensorDescriptor {
                    name,
                    dimensions,
                    quantization,
                    relative_offset: offset,
                    byte_len,
                };
                offset += byte_len.next_multiple_of(32);
                descriptor
            })
            .collect();
        directory.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        directory
    }

    /// **The producer lays an exact MLX file out as the codec admits it** (ADR-0016 amendment of
    /// 2026-10-07, MLX serving), with no model file: 704 records, every matrix's codes owning its
    /// D3 destination at its setting's step and its two sidecars placed at the codes' offset with
    /// no bytes of their own, at 4 and 8 bits. The widths come off the directory — the attention
    /// output's from the query's rows, the down projection's from the gate's — and the codec
    /// holds them to the declared shape.
    ///
    /// **Mutation caught.** A sidecar laid out as a constant, a width taken off the code words,
    /// or a sidecar left unplaced: the codec refuses the metadata or an assertion below fails.
    #[test]
    fn the_producer_lays_out_an_mlx_file_as_the_codec_admits() {
        for (frozen, bits, step) in [
            (
                crate::releases::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT,
                4,
                16 + 64,
            ),
            (
                crate::releases::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT,
                8,
                16 + 128,
            ),
        ] {
            let directory = jina_mlx_directory(bits, 64);
            assert_eq!(directory.len(), frozen.tensor_count());
            let (metadata, context) = synthetic_metadata(
                &directory,
                ProducerProfile::Qwen3Dense,
                frozen,
                JINA_MLX_SHAPE,
                true,
            )
            .expect("synthetic MLX metadata");
            metadata.encode(&context).expect("the codec admits it");
            let source = |name: &str| {
                &metadata.sources[source_index(&metadata.sources, name).expect(name) as usize]
            };
            let output = source("blk.3.attn_output.weight");
            assert_eq!(
                (
                    output.source_encoding,
                    output.destination_encoding,
                    output.destination_columns,
                    output.destination_block_bytes,
                    output.destination_length,
                ),
                (184, 185, 2048, step, 1024 * 16 * u64::from(step))
            );
            for sidecar in ["blk.3.attn_output.scales", "blk.3.attn_output.biases"] {
                let sidecar = source(sidecar);
                assert!(is_affine_sidecar(sidecar));
                assert_eq!(
                    (
                        sidecar.destination_span,
                        sidecar.destination_offset,
                        sidecar.destination_length
                    ),
                    (0, output.destination_offset, 0)
                );
            }
            assert_eq!(source("blk.3.ffn_down.weight").destination_columns, 3072);
            assert_eq!(source("token_embd.weight").destination_rows, 151_936);
            assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        }
    }

    /// **An affine record is converted a 32-row group at a time into exactly the bytes the codec's
    /// whole-tensor writer gives**, padding groups included, at a width of 384 (three steps) and
    /// rows that end inside a group; the digests it answers are those of the three tensors' bytes,
    /// so a sidecar byte changed after admission is caught.
    ///
    /// **Mutation caught.** A group read from the wrong rows, a padding group left unfilled, or a
    /// sidecar's bytes not fed to its own digest.
    #[test]
    fn an_affine_record_converts_a_group_at_a_time_as_the_codec_writes_it() {
        let (rows, columns, bits, group) = (70_usize, 384_usize, 4_u32, 64_usize);
        let layout = AffineResident::new(bits, group).expect("a setting");
        let stream = |length: usize, seed: u8| -> Vec<u8> {
            (0..length)
                .map(|index| (index as u8).wrapping_mul(37).wrapping_add(seed))
                .collect()
        };
        let words = stream(rows * columns * bits as usize / 8, 3);
        // F16 scales and biases, finite: the high byte's exponent kept below all ones
        let finite = |seed: u8| -> Vec<u8> {
            let mut bytes = stream(rows * columns / group * 2, seed);
            for pair in bytes.chunks_mut(2) {
                pair[1] &= 0x3b;
            }
            bytes
        };
        let (scales, biases) = (finite(5), finite(7));
        let record = |name: &str, dimensions: Vec<u64>, encoding: u32, length: usize| {
            ResidentMetadataSource {
                name: name.to_owned(),
                source_artifact_hash: hash_digest("gguf-artifact", [1; 32]).expect("hash"),
                source_byte_offset: 0,
                source_byte_length: length as u64,
                source_dimensions: dimensions,
                source_encoding: encoding,
                source_content_hash: hash_digest("tentaforge-model-source", [2; 32]).expect("hash"),
                destination_span: 0,
                destination_offset: 0,
                destination_length: 0,
                destination_rows: 0,
                destination_columns: 0,
                destination_groups: 0,
                destination_encoding: MLX_AFFINE_RESIDENT,
                destination_group_shift: 0,
                destination_row_padding: 0,
                destination_block_bytes: 0,
                destination_alignment: 256,
            }
        };
        let groups = (columns / group) as u64;
        let scales_record = record("m.scales", vec![groups, rows as u64], 2, scales.len());
        let biases_record = record("m.biases", vec![groups, rows as u64], 2, biases.len());
        let expected_length = layout.tensor_bytes(rows, columns).expect("length");
        let codes = ResidentMetadataSource {
            destination_length: expected_length as u64,
            destination_rows: 128,
            destination_columns: columns as u32,
            destination_groups: 3,
            destination_group_shift: 5,
            destination_row_padding: 58,
            destination_block_bytes: layout.step_bytes() as u32,
            ..record(
                "m.weight",
                vec![(columns * bits as usize / 32) as u64, rows as u64],
                MLX_AFFINE_SOURCE,
                words.len(),
            )
        };
        let reader = |bytes: &[u8]| {
            let bytes = bytes.to_vec();
            move |offset: u64, target: &mut [u8]| -> ServingResult<()> {
                let at = offset as usize;
                target.copy_from_slice(
                    bytes
                        .get(at..at + target.len())
                        .ok_or_else(|| refusal("a read past the test tensor".to_owned()))?,
                );
                Ok(())
            }
        };
        let (read, read_scales, read_biases) = (reader(&words), reader(&scales), reader(&biases));
        let affine = AffineInputs {
            scales: &scales_record,
            biases: &biases_record,
            read_scales: &read_scales,
            read_biases: &read_biases,
        };
        let mut scratch = Scratch::new().expect("scratch");
        let mut converted = Vec::new();
        let emitted = convert_affine(&read, &affine, &codes, &mut scratch, None, &mut |bytes| {
            converted.extend_from_slice(bytes);
            Ok(())
        })
        .expect("converted");
        let mut whole = vec![0xa5_u8; expected_length];
        tenta_execution_artifact::write_affine_resident(
            &AffineSource {
                layout,
                rows,
                columns,
                words: &words,
                scales: &scales,
                biases: &biases,
                encoding: AffineScaleEncoding::F16,
            },
            &mut whole,
        )
        .expect("the codec's writer");
        assert_eq!(emitted, expected_length as u64);
        assert_eq!(converted, whole);
        let (digests, _) =
            convert_affine_to_leaves(&read, &affine, &codes, &mut scratch).expect("leaves");
        assert_eq!(
            digests,
            [
                source_digest(&words).expect("a digest"),
                source_digest(&scales).expect("a digest"),
                source_digest(&biases).expect("a digest"),
            ]
        );
        // The converter of every other record refuses an affine one rather than copying it.
        assert!(convert_tensor(&read, &codes, None, &mut scratch, None, &mut |_| Ok(())).is_err());
        // **Codes a profile keeps as stored** (`qwen4-exp` version 3, an MLX release's code words) are no D3 record: they
        // are copied byte for byte as every stored record is (the served door refused the MLX release before).
        let stored = ResidentMetadataSource {
            destination_encoding: MLX_AFFINE_SOURCE,
            destination_length: words.len() as u64,
            destination_rows: rows as u32,
            destination_columns: (columns * bits as usize / 32) as u32,
            destination_groups: 0,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: 4,
            ..codes.clone()
        };
        assert!(!converts_affine(&stored) && converts_affine(&codes));
        let mut copied = Vec::new();
        let emitted = convert_tensor(&read, &stored, None, &mut scratch, None, &mut |bytes| {
            copied.extend_from_slice(bytes);
            Ok(())
        })
        .expect("the stored codes copied");
        assert_eq!(emitted, words.len() as u64);
        assert_eq!(copied, words);
    }

    /// **The score row is left out under this profile only, and nothing else is**: the qwen3 and
    /// the other profiles keep `cls.output.weight` as a record the validator refuses, and the
    /// Llama bidirectional profile keeps every other tensor — the divisors, the embedding, the
    /// norms.
    #[test]
    fn only_the_llama_bidirectional_profile_leaves_the_score_row_out() {
        let profile = ProducerProfile::LlamaBidirectional;
        assert!(left_out("cls.output.weight", profile, &[]));
        for name in [
            "rope_freqs.weight",
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_norm.weight",
            "blk.15.ffn_down.weight",
            "cls.output.bias",
            "projector.0.weight",
            "blk.3.attn_q.input_scale",
        ] {
            assert!(!left_out(name, profile, &[]), "{name}");
        }
        for other in [
            ProducerProfile::Dense,
            ProducerProfile::Mixed,
            ProducerProfile::Nvfp4,
            ProducerProfile::Qwen3Dense,
        ] {
            assert!(!left_out("cls.output.weight", other, &[]), "{other:?}");
        }
        // The profile's one source encoding is `Q8_0`, kept as the resident step; the K-quants
        // the other dense profiles take are refused.
        let descriptor = |quantization| TensorDescriptor {
            name: "blk.0.attn_k.weight".to_owned(),
            dimensions: vec![2048, 512],
            quantization,
            relative_offset: 0,
            byte_len: 0,
        };
        assert_eq!(
            source_encoding(
                &descriptor(crate::QuantizationType::Q8_0),
                profile,
                NativeEncodings::NONE
            ),
            Ok(9)
        );
        assert!(
            source_encoding(
                &descriptor(crate::QuantizationType::Q5K),
                profile,
                NativeEncodings::NONE
            )
            .is_err()
        );
        let layout =
            destination_layout("blk.0.attn_k.weight", &[2048, 512], 9, profile).expect("Q8_0");
        assert_eq!(
            (
                layout.encoding,
                layout.block_bytes,
                layout.rows,
                layout.row_padding
            ),
            (6, 272, 512, 0)
        );
        for refused in [3, 4] {
            assert!(
                destination_layout("blk.0.attn_k.weight", &[2048, 512], refused, profile).is_err(),
                "{refused}"
            );
        }
    }

    /// **The group-scale bound**, as the admitted file meets it and as a file that does not would be
    /// refused: the largest scale2 of the file passes on its scale alone, an unscaled tensor needs
    /// its bytes read, and a group scale of four — a weight of twenty-four — is refused.
    #[test]
    fn nvfp4_group_scales_are_held_below_what_half_precision_carries() {
        // Where half precision ends: anything from 65520 / 2^14 = 3.99902 up rounds to infinity
        // once multiplied by 2^14; the ceiling sits below it, and `3.989` passes.
        assert!(group_scales_fit("edge", 3.9991 / 448.0, Some(0x7e)).is_err());
        assert!(group_scales_fit("edge", 3.9996 / 448.0, Some(0x7e)).is_err());
        assert_eq!(
            group_scales_fit("edge", 3.989 / 448.0, Some(0x7e)),
            Ok(true)
        );
        // The scan reads the scale bytes of every block, across windows, and only those: a code
        // byte of 0xff anywhere must not count, a scale in the last block must.
        let blocks = 70_000_usize;
        let mut tensor = vec![0xff_u8; blocks * 36];
        for block in tensor.as_chunks_mut::<36>().0 {
            block[..4].copy_from_slice(&[0x10, 0x20, 0x30, 0x08]);
        }
        tensor[(blocks - 1) * 36 + 3] = 0x48;
        let read = |offset: u64, target: &mut [u8]| {
            let start = offset as usize;
            target.copy_from_slice(&tensor[start..start + target.len()]);
            Ok(())
        };
        let mut buffer = vec![0_u8; SOURCE_CHUNK_BYTES];
        assert_eq!(
            largest_block_scale(&read, tensor.len() as u64, &mut buffer),
            Ok(0x48)
        );
        assert!(largest_block_scale(&read, 35, &mut buffer).is_err());
        assert_eq!(group_scales_fit("a", 5.06e-4, None), Ok(true));
        assert_eq!(group_scales_fit("qkv", 1.0, None), Ok(false));
        assert_eq!(group_scales_fit("qkv", 1.0, Some(0x0f)), Ok(true));
        // 0x47 is 3.75, the largest E4M3 below four; 0x48 is four
        assert_eq!(group_scales_fit("qkv", 1.0, Some(0x47)), Ok(true));
        assert!(group_scales_fit("qkv", 1.0, Some(0x48)).is_err());
        assert!(group_scales_fit("big", 0.25, Some(0x7e)).is_err());
        for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(group_scales_fit("bad", bad, None).is_err(), "{bad}");
        }
    }

    /// **The check reads what it must and refuses what it must**, over synthetic tensors: a scaled
    /// tensor passes on its scale alone and its bytes are never read; an unscaled one is scanned and
    /// passes; an unscaled one whose scale bytes reach four is refused; a scaled one whose scale is
    /// large enough to need the scan is scanned; a non-NVFP4 source is never looked at.
    #[test]
    fn the_group_scale_check_reads_scales_and_scans_only_where_it_must() {
        use std::sync::Mutex;
        let record = |name: &str, encoding: u32, length: u64| {
            let mut source = source_record(
                &TensorDescriptor {
                    name: name.to_owned(),
                    dimensions: if encoding == 0 {
                        vec![1]
                    } else {
                        vec![256, 32]
                    },
                    quantization: if encoding == 5 {
                        crate::QuantizationType::Nvfp4
                    } else {
                        crate::QuantizationType::F32
                    },
                    relative_offset: 0,
                    byte_len: length,
                },
                &[],
                ProducerProfile::Nvfp4,
                0,
                hash_digest("gguf-artifact", [1; 32]).expect("hash"),
                hash_digest("tentaforge-model-source", [2; 32]).expect("hash"),
                NativeEncodings::NONE,
            )
            .expect("record");
            source.source_byte_length = length;
            source
        };
        let blocks = |scale: u8| {
            let mut bytes = vec![0x77_u8; 32 * 4 * 36];
            for block in bytes.as_chunks_mut::<36>().0 {
                block[..4].copy_from_slice(&[0x08, scale, 0x10, 0x01]);
            }
            bytes
        };
        let run = |sources: Vec<ResidentMetadataSource>, tensors: Vec<(&str, Vec<u8>)>| {
            let mut sources = sources;
            sources.sort_by(|left, right| left.name.cmp(&right.name));
            let read_names = Mutex::new(Vec::new());
            let outcome = check_group_scales(&sources, &|name, offset, target| {
                read_names.lock().expect("lock").push(name.to_owned());
                let bytes = &tensors
                    .iter()
                    .find(|(tensor, _)| *tensor == name)
                    .expect("a tensor the test holds")
                    .1;
                let start = offset as usize;
                target.copy_from_slice(&bytes[start..start + target.len()]);
                Ok(())
            });
            let mut names = read_names.into_inner().expect("lock");
            names.sort();
            names.dedup();
            (outcome, names)
        };
        let scale = |value: f32| value.to_le_bytes().to_vec();
        let weight = 32 * 4 * 36;
        // scaled on the fast path: its scale is read, its bytes are not
        let (outcome, names) = run(
            vec![record("a.weight", 5, weight), record("a.scale", 0, 4)],
            vec![("a.weight", blocks(0x7e)), ("a.scale", scale(4.0e-4))],
        );
        assert_eq!(outcome, Ok(()));
        assert_eq!(names, ["a.scale"]);
        // unscaled: scanned, and passes below four
        let (outcome, names) = run(
            vec![record("q.weight", 5, weight)],
            vec![("q.weight", blocks(0x47))],
        );
        assert_eq!(outcome, Ok(()));
        assert_eq!(names, ["q.weight"]);
        // unscaled with a scale byte of four: refused
        let (outcome, _) = run(
            vec![record("q.weight", 5, weight)],
            vec![("q.weight", blocks(0x48))],
        );
        assert!(outcome.is_err());
        // scaled, but large enough to need the scan: scanned and refused at 448 * 0.01
        let (outcome, names) = run(
            vec![record("b.weight", 5, weight), record("b.scale", 0, 4)],
            vec![("b.weight", blocks(0x7e)), ("b.scale", scale(0.01))],
        );
        assert!(outcome.is_err());
        assert_eq!(names, ["b.scale", "b.weight"]);
        // a non-NVFP4 source is never read
        let (outcome, names) = run(vec![record("n.weight", 0, 4)], vec![]);
        assert_eq!(outcome, Ok(()));
        assert!(names.is_empty());
        // every NVFP4 source is checked, not only the first: a passing one before a failing one
        let (outcome, _) = run(
            vec![record("a.weight", 5, weight), record("q.weight", 5, weight)],
            vec![("a.weight", blocks(0x10)), ("q.weight", blocks(0x48))],
        );
        assert!(outcome.is_err(), "the second tensor's scale reaches four");
        // a scale that is not a positive number is refused on the path that reads only the scale
        for bad in [-1.0_f32, f32::NAN, 0.0] {
            let (outcome, _) = run(
                vec![record("a.weight", 5, weight), record("a.scale", 0, 4)],
                vec![("a.weight", blocks(0x10)), ("a.scale", scale(bad))],
            );
            assert!(outcome.is_err(), "scale {bad}: {outcome:?}");
        }
    }

    /// **Production runs the check before it builds the manifest.** A census of this file, as the
    /// backend's plugin tests take theirs: the check is reached from `produce_with`, after the
    /// leaves and before the manifest, and nothing but a real file exercises that call otherwise.
    #[test]
    fn production_checks_the_group_scales_before_the_manifest() {
        let text = include_str!("producer.rs");
        let body = text
            .split_once("fn produce_with(")
            .and_then(|(_, rest)| rest.split_once("\n    }\n"))
            .map(|(body, _)| body)
            .expect("produce_with");
        let leaves = body
            .find("leaves_of(model, &sources, early)?")
            .expect("the leaves");
        let check = body
            .find("nvfp4_group_scales_fit(model, &sources)?")
            .expect("the check is called");
        let manifest = body.find("manifest(ManifestInput").expect("the manifest");
        assert!(leaves < check && check < manifest);
    }

    /// NVFP4 is a source only the NVFP4 profile converts, and it stays NVFP4 at the 144-byte step.
    #[test]
    fn nvfp4_sources_are_the_nvfp4_profiles_alone_and_keep_their_encoding() {
        let descriptor = TensorDescriptor {
            name: "blk.0.ffn_up.weight".to_owned(),
            dimensions: vec![5120, 17408],
            quantization: crate::QuantizationType::Nvfp4,
            relative_offset: 0,
            byte_len: 5120 * 17408 / 64 * 36,
        };
        assert!(
            source_encoding(&descriptor, ProducerProfile::Mixed, NativeEncodings::NONE).is_err()
        );
        assert_eq!(
            source_encoding(&descriptor, ProducerProfile::Nvfp4, NativeEncodings::NONE),
            Ok(5)
        );
        let layout = destination_layout(
            &descriptor.name,
            &descriptor.dimensions,
            5,
            ProducerProfile::Nvfp4,
        )
        .expect("NVFP4 layout");
        assert_eq!(
            (
                layout.encoding,
                layout.block_bytes,
                layout.rows,
                layout.group_shift
            ),
            (5, 144, 17408, 5)
        );
        assert_eq!(layout.length, 17408 * 20 * 144);
        for name in ["output.weight", "token_embd.weight"] {
            let layout =
                destination_layout(name, &[5120, 248_320], 9, ProducerProfile::Nvfp4).expect(name);
            assert_eq!((layout.encoding, layout.block_bytes), (6, 272));
        }
    }

    /// The NVFP4 file's own extras — activation scales, the prediction block — are left out, and
    /// nothing else is, for any profile: an unknown tensor becomes a record the validator refuses.
    #[test]
    fn only_the_nvfp4_files_extras_are_left_out() {
        let descriptor = |name: &str| TensorDescriptor {
            name: name.to_owned(),
            dimensions: vec![1],
            quantization: crate::QuantizationType::F32,
            relative_offset: 0,
            byte_len: 4,
        };
        let directory: Vec<TensorDescriptor> = [
            "blk.0.attn_norm.weight",
            "blk.64.ffn_up.weight",
            "blk.64.nextn.eh_proj.weight",
            "output.weight",
        ]
        .into_iter()
        .map(descriptor)
        .collect();
        let prediction = prediction_blocks(&directory);
        assert_eq!(prediction, [64]);
        let profile = ProducerProfile::Nvfp4;
        for name in [
            "blk.3.attn_q.input_scale",
            "blk.0.ffn_up.input_scale",
            "blk.64.ffn_up.weight",
            "blk.64.nextn.eh_proj.weight",
        ] {
            assert!(left_out(name, profile, &prediction), "{name}");
        }
        for name in [
            "blk.0.attn_qkv.weight",
            "blk.0.ffn_down.scale",
            "blk.3.attn_q.scale",
            "blk.63.ffn_up.weight",
            "blk.65.ffn_up.weight",
            "blk.x.ffn_up.weight",
            "unknown.weight",
            "output.weight",
        ] {
            assert!(!left_out(name, profile, &prediction), "{name}");
        }
        for other in [ProducerProfile::Mixed, ProducerProfile::Dense] {
            assert!(!left_out("blk.3.attn_q.input_scale", other, &prediction));
            assert!(!left_out("blk.64.ffn_up.weight", other, &prediction));
        }
        let kept: Vec<&str> = manifest_descriptors(&directory, profile)
            .map(|descriptor| descriptor.name.as_str())
            .collect();
        assert_eq!(kept, ["blk.0.attn_norm.weight", "output.weight"]);
        assert_eq!(e4m3_value(0x7e), 448.0);
        assert_eq!(e4m3_value(0x48), 4.0);
        assert_eq!(e4m3_value(0x01), 2_f32.powi(-9));
        assert_eq!(e4m3_value(0x38), 1.0);
    }

    #[test]
    fn producer_refuses_source_encodings_without_a_dense_recipe() {
        let descriptor = TensorDescriptor {
            name: "weight".to_owned(),
            dimensions: vec![256, 1],
            quantization: crate::QuantizationType::Nvfp4,
            relative_offset: 0,
            byte_len: 36,
        };
        assert!(
            source_encoding(&descriptor, ProducerProfile::Dense, NativeEncodings::NONE).is_err()
        );
    }

    /// **A dense `qwen3` `BF16` matrix is a source only where the backend's row declares the product**: the Apple GPU's
    /// declaration takes it as source 1, resident as the interleaved `BF16` step (512 bytes, 128-row padding); AMD's,
    /// NVIDIA's and the CPU's, and no declaration, refuse it by name; no other profile's reading of `BF16` changes.
    ///
    /// **Mutation caught.** The Qwen3Dense arm admitting `BF16` without the declaration; the table naming another
    /// backend.
    #[test]
    fn a_qwen3_bf16_matrix_is_a_source_only_where_the_backend_declares_it() {
        let descriptor = TensorDescriptor {
            name: "blk.0.attn_q.weight".to_owned(),
            dimensions: vec![256, 1],
            quantization: crate::QuantizationType::Bf16,
            relative_offset: 0,
            byte_len: 512,
        };
        let apple = crate::products::ProductTable::of_backend(
            crate::graph::APPLE_GPU_REALIZATION_ID,
            WeightBridges::NONE,
        )
        .native();
        assert_eq!(
            source_encoding(&descriptor, ProducerProfile::Qwen3Dense, apple),
            Ok(1)
        );
        for backend in [
            crate::graph::AMD_REALIZATION_ID,
            crate::graph::NVIDIA_REALIZATION_ID,
            crate::graph::CPU_REALIZATION_ID,
            "",
        ] {
            let native =
                crate::products::ProductTable::of_backend(backend, WeightBridges::NONE).native();
            assert_eq!(native, NativeEncodings::NONE, "{backend}");
            let refusal = source_encoding(&descriptor, ProducerProfile::Qwen3Dense, native)
                .expect_err("refused by name");
            assert!(
                refusal.to_string().contains(QWEN3_BF16_ENCODER_NOT_LANDED),
                "{backend}: {refusal}"
            );
        }
        // the declaration reaches the dense `qwen3` profile alone
        for profile in [ProducerProfile::Dense, ProducerProfile::Mixed] {
            assert!(
                source_encoding(&descriptor, profile, apple).is_err(),
                "{profile:?}"
            );
        }
        for profile in [ProducerProfile::Nvfp4, ProducerProfile::Mxfp4] {
            assert_eq!(
                source_encoding(&descriptor, profile, NativeEncodings::NONE),
                Ok(1),
                "{profile:?}"
            );
        }
        let layout = destination_layout(
            &descriptor.name,
            &descriptor.dimensions,
            1,
            ProducerProfile::Qwen3Dense,
        )
        .expect("qwen3 BF16 layout");
        assert_eq!(
            (
                layout.encoding,
                layout.block_bytes as usize,
                layout.rows,
                layout.group_shift
            ),
            (
                tenta_core_types::encoding_code::BF16_RESIDENT,
                tenta_execution_artifact::BF16_STEP_BYTES,
                128,
                5
            )
        );
    }

    #[test]
    fn q5_k_is_a_dense_qwen3_source_only_and_stays_interleaved_q5() {
        let descriptor = TensorDescriptor {
            name: "blk.0.attn_q.weight".to_owned(),
            dimensions: vec![256, 1],
            quantization: crate::QuantizationType::Q5K,
            relative_offset: 0,
            byte_len: 176,
        };
        for refused in [
            ProducerProfile::Dense,
            ProducerProfile::Mixed,
            ProducerProfile::Nvfp4,
        ] {
            assert!(
                source_encoding(&descriptor, refused, NativeEncodings::NONE).is_err(),
                "{refused:?}"
            );
        }
        assert_eq!(
            source_encoding(
                &descriptor,
                ProducerProfile::Qwen3Dense,
                NativeEncodings::NONE
            ),
            Ok(tenta_core_types::encoding_code::Q5_K_SOURCE)
        );
        let layout = destination_layout(
            &descriptor.name,
            &descriptor.dimensions,
            tenta_core_types::encoding_code::Q5_K_SOURCE,
            ProducerProfile::Qwen3Dense,
        )
        .expect("qwen3 Q5_K layout");
        assert_eq!(
            layout.encoding,
            tenta_core_types::encoding_code::Q5_K_RESIDENT
        );
        assert_eq!(layout.block_bytes, 176);
        // The tied `Q6_K` embedding stays `Q6_K`, interleaved.
        let embedding = destination_layout(
            "token_embd.weight",
            &[256, 1],
            4,
            ProducerProfile::Qwen3Dense,
        )
        .expect("qwen3 embedding layout");
        assert_eq!((embedding.encoding, embedding.block_bytes), (8, 210));
    }

    #[test]
    fn producer_accepts_q8_source_for_the_mixed_recipe() {
        let descriptor = TensorDescriptor {
            name: "blk.0.attn_q.weight".to_owned(),
            dimensions: vec![256, 1],
            quantization: crate::QuantizationType::Q8_0,
            relative_offset: 0,
            byte_len: 272,
        };
        assert_eq!(
            source_encoding(&descriptor, ProducerProfile::Mixed, NativeEncodings::NONE),
            Ok(9)
        );
        let layout = destination_layout(
            &descriptor.name,
            &descriptor.dimensions,
            9,
            ProducerProfile::Mixed,
        )
        .expect("mixed Q8 layout");
        assert_eq!(layout.encoding, 6);
        assert_eq!(layout.block_bytes, 272);
        assert_eq!(layout.rows, 128);
        assert_eq!(layout.row_padding, 127);
    }

    #[test]
    fn producer_uses_the_mixed_role_names_without_dense_aliases() {
        assert_eq!(
            tensor_name(ProducerProfile::Mixed, 0, 13).expect("mixed role name"),
            "blk.0.post_attention_norm.weight"
        );
        assert_eq!(
            tensor_name(ProducerProfile::Dense, 0, 13).expect("dense role name"),
            "blk.0.ffn_norm.weight"
        );
    }

    fn conversion_source(
        source_encoding: u32,
        destination_encoding: u32,
        destination_block: u32,
        columns: u64,
        rows: u64,
        stored_rows: u64,
    ) -> ResidentMetadataSource {
        let steps = columns / 256;
        let source_blocks = if source_encoding == 9 {
            steps * 8
        } else {
            steps
        };
        ResidentMetadataSource {
            name: "blk.0.attn_q.weight".to_owned(),
            source_artifact_hash: hash_bytes("gguf-artifact", b"fixture").expect("source hash"),
            source_byte_offset: 0,
            source_byte_length: rows
                * source_blocks
                * if source_encoding == 9 {
                    34
                } else {
                    u64::from(destination_block)
                },
            source_dimensions: vec![columns, rows],
            source_encoding,
            source_content_hash: hash_bytes("tentaforge-model-source", b"fixture")
                .expect("tensor hash"),
            destination_span: 0,
            destination_offset: 0,
            destination_length: stored_rows * steps * u64::from(destination_block),
            destination_rows: u32::try_from(stored_rows).expect("stored rows"),
            destination_columns: u32::try_from(columns).expect("columns"),
            destination_groups: u32::try_from(rows.div_ceil(32)).expect("groups"),
            destination_encoding,
            destination_group_shift: 5,
            destination_row_padding: u32::try_from(stored_rows - rows).expect("padding"),
            destination_block_bytes: destination_block,
            destination_alignment: 256,
        }
    }

    #[test]
    fn interleaved_q4_q5_q6_copy_blocks_and_pad_rows() {
        for (source_encoding, destination_encoding, block_bytes) in [
            (3_u32, 7_u32, 144_u32),
            (4, 8, 210),
            (
                tenta_core_types::encoding_code::Q5_K_SOURCE,
                tenta_core_types::encoding_code::Q5_K_RESIDENT,
                176,
            ),
        ] {
            let source = conversion_source(
                source_encoding,
                destination_encoding,
                block_bytes,
                512,
                33,
                256,
            );
            let source_len = usize::try_from(source.source_byte_length).expect("source length");
            let mut source_bytes = vec![0_u8; source_len];
            for (index, byte) in source_bytes.iter_mut().enumerate() {
                *byte = (index % 251) as u8;
            }
            let mut destination = vec![0_u8; source.destination_length as usize];
            let source_row_bytes = 2 * block_bytes as usize;
            for (group_start, actual_rows) in [(0, 32), (32, 1)] {
                let source_start = group_start * source_row_bytes;
                let source_end = source_start + actual_rows * source_row_bytes;
                let target_start = group_start * 2 * block_bytes as usize;
                let target_end = target_start + 32 * 2 * block_bytes as usize;
                destination[target_start..target_end].fill(0);
                write_resident_group(
                    &source,
                    &source_bytes[source_start..source_end],
                    &mut destination[target_start..target_end],
                    group_start,
                    actual_rows,
                )
                .expect("quantized block conversion");
            }
            for row in [0, 1, 31, 32] {
                for step in 0..2 {
                    let source_start = (row * 2 + step) * block_bytes as usize;
                    let target = interleaved_address(row, step, 2, block_bytes as usize);
                    assert_eq!(
                        destination[target..target + block_bytes as usize],
                        source_bytes[source_start..source_start + block_bytes as usize]
                    );
                }
            }
            let group_start = 32 * 2 * block_bytes as usize;
            assert!(
                destination[group_start + 2 * block_bytes as usize
                    ..group_start + 32 * block_bytes as usize]
                    .iter()
                    .all(|byte| *byte == 0)
            );
            assert!(
                destination[group_start + 34 * block_bytes as usize
                    ..group_start + 64 * block_bytes as usize]
                    .iter()
                    .all(|byte| *byte == 0)
            );
        }
    }

    #[test]
    fn interleaved_q8_biases_values_and_pad_rows() {
        let source = conversion_source(9, 6, 272, 512, 33, 128);
        let mut source_bytes = vec![0_u8; source.source_byte_length as usize];
        for row in 0..33 {
            for step in 0..2 {
                for block in 0..8 {
                    let source_start = ((row * 2 + step) * 8 + block) * 34;
                    let scale =
                        0x1200_u16 + (row as u16) * 0x40 + (step as u16) * 0x10 + block as u16;
                    source_bytes[source_start..source_start + 2]
                        .copy_from_slice(&scale.to_le_bytes());
                    for byte in 0..32 {
                        source_bytes[source_start + 2 + byte] =
                            (row * 53 + step * 37 + block * 11 + byte) as u8;
                    }
                }
            }
        }
        let mut destination = vec![0x80_u8; 128 * 2 * 272];
        for group_start in (0..128).step_by(32) {
            let actual_rows = 33_usize.saturating_sub(group_start).min(32);
            let source_start = if actual_rows == 0 {
                0
            } else {
                group_start * 16 * 34
            };
            let source_end = source_start + actual_rows * 16 * 34;
            let destination_start = group_start * 2 * 272;
            let destination_end = destination_start + 32 * 2 * 272;
            write_resident_group(
                &source,
                &source_bytes[source_start..source_end],
                &mut destination[destination_start..destination_end],
                group_start,
                actual_rows,
            )
            .expect("Q8 block conversion");
        }
        for row in 0..33 {
            for step in 0..2 {
                for block in 0..8 {
                    let source_start = ((row * 2 + step) * 8 + block) * 34;
                    let target =
                        (row / 32) * 2 * 32 * 272 + step * 32 * 272 + (row % 32) * 272 + block * 2;
                    assert_eq!(
                        destination[target..target + 2],
                        source_bytes[source_start..source_start + 2]
                    );
                    let target = (row / 32) * 2 * 32 * 272
                        + step * 32 * 272
                        + (row % 32) * 272
                        + 16
                        + block * 32;
                    for element in 0..32 {
                        assert_eq!(
                            destination[target + element],
                            source_bytes[source_start + 2 + element] ^ 0x80
                        );
                    }
                }
            }
        }
        for row in 33..128 {
            for step in 0..2 {
                let row_start = (row / 32) * 2 * 32 * 272 + step * 32 * 272 + (row % 32) * 272;
                let row_end = row_start + 272;
                assert!(
                    destination[row_start..row_end]
                        .iter()
                        .all(|byte| *byte == 0x80)
                );
            }
        }
    }

    #[cfg(feature = "fixture")]
    /// **An expert tensor converts plane by plane** (the rank-3 rule, ADR-0016 amendment of
    /// 2026-11-05): three `Q4_K` planes of 64 rows by 512 columns, each converted from its own run
    /// of the source, are the bytes `write_resident_tensor` writes for each plane on its own, end to
    /// end; a destination that is not whole planes is refused.
    ///
    /// **Mutation caught:** the planes read from the first plane's rows, a plane's source offset
    /// counted in destination bytes, or the planes left out (one plane emitted).
    #[test]
    fn an_expert_tensor_converts_each_plane_from_its_own_rows() {
        let (rows, columns, planes) = (64_usize, 512_usize, 3_usize);
        let plane = rows * (columns / 256) * 144;
        let source_bytes: Vec<u8> = (0..planes * plane)
            .map(|index| (index * 7 + index / 251) as u8)
            .collect();
        let hash = hash_bytes("tentaforge-model-source", &source_bytes).expect("a hash");
        let record = |length: usize| ResidentMetadataSource {
            name: "blk.0.ffn_gate_exps.weight".to_owned(),
            source_artifact_hash: hash.clone(),
            source_byte_offset: 0,
            source_byte_length: length as u64,
            source_dimensions: vec![columns as u64, rows as u64, (length / plane) as u64],
            source_encoding: 3,
            source_content_hash: hash.clone(),
            destination_span: 0,
            destination_offset: 0,
            destination_length: length as u64,
            destination_rows: rows as u32,
            destination_columns: columns as u32,
            destination_groups: (rows / 32) as u32,
            destination_encoding: 7,
            destination_group_shift: 5,
            destination_row_padding: 0,
            destination_block_bytes: 144,
            destination_alignment: 256,
        };
        let read = |offset: u64, target: &mut [u8]| -> ServingResult<()> {
            let start = offset as usize;
            target.copy_from_slice(&source_bytes[start..start + target.len()]);
            Ok(())
        };
        let mut scratch = Scratch::new().expect("scratch");
        let mut destination = Vec::new();
        let emitted = convert_tensor(
            &read,
            &record(planes * plane),
            None,
            &mut scratch,
            None,
            &mut |bytes| {
                destination.extend_from_slice(bytes);
                Ok(())
            },
        )
        .expect("the expert tensor converts");
        assert_eq!(emitted, (planes * plane) as u64);
        let mut expected = vec![0_u8; planes * plane];
        for (source, target) in source_bytes.chunks(plane).zip(expected.chunks_mut(plane)) {
            tenta_execution_artifact::write_resident_tensor(&record(plane), source, target)
                .expect("one plane");
        }
        assert_eq!(destination, expected);
        assert!(
            convert_tensor(
                &read,
                &record(planes * plane + 144),
                None,
                &mut scratch,
                None,
                &mut |_| Ok(())
            )
            .is_err(),
            "a destination of a plane and a part"
        );
    }

    /// An E4M3 byte's value from its fields, restated here (bias 7, subnormals at `2^-9`), not read
    /// from the format crate's table; `None` for the two NaN bytes.
    fn e4m3_by_hand(byte: u8) -> Option<f32> {
        let (exponent, mantissa) = (i32::from((byte >> 3) & 15), f32::from(byte & 7));
        if exponent == 15 && byte & 7 == 7 {
            return None;
        }
        let magnitude = if exponent == 0 {
            mantissa * 2_f32.powi(-9)
        } else {
            (8.0 + mantissa) * 2_f32.powi(exponent - 10)
        };
        Some(if byte & 0x80 == 0 {
            magnitude
        } else {
            -magnitude
        })
    }

    /// **An FP8 channel record converts at load to the resident `Q8_0` step of the `Q8_0` record its
    /// file once held** (owner decision of 2026-11-13): each weight `e4m3(code) · scale` in `f32`,
    /// each 32 of them one `Q8_0` block — the converter's arithmetic when the file stored `Q8_0`, here
    /// restated with a hand decode of E4M3 — then the codec's own packing of those `Q8_0` rows, rows
    /// past the 33 real ones padded. The source digest is the codes'. A NaN code, a missing channel
    /// scale, a channel scale beside a record that reads none, and a short scale are refused.
    ///
    /// **Mutation caught:** the scale of row `r + 1` taken for row `r` (the group offset dropped), the
    /// scale's BF16 bits read as the high half reversed, a code decoded through `fp8-e5m2`.
    #[test]
    fn an_fp8_channel_record_converts_to_the_q8_0_step_its_file_once_held() {
        let (rows, columns) = (33_usize, 512_usize);
        // every byte but the two NaNs, spread over rows and columns
        let codes: Vec<u8> = (0..rows * columns)
            .map(|index| {
                let byte = ((index * 37 + index / columns * 11) % 256) as u8;
                if byte & 0x7f == 0x7f { 0x3c } else { byte }
            })
            .collect();
        let scales: Vec<u8> = (0..rows)
            .flat_map(|row| {
                let value = 2_f32.powi(-12) * (1.0 + row as f32 / 64.0);
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let mut q8 = Vec::new();
        for row in 0..rows {
            let scale = f32::from_bits(
                u32::from(u16::from_le_bytes([scales[2 * row], scales[2 * row + 1]])) << 16,
            );
            for block in codes[row * columns..(row + 1) * columns]
                .as_chunks::<32>()
                .0
            {
                let values: [f32; 32] = std::array::from_fn(|at| {
                    e4m3_by_hand(block[at]).expect("no NaN in the pattern") * scale
                });
                q8.extend_from_slice(&tenta_quant::encode_q8_0_block(&values).expect("finite"));
            }
        }
        let record = |encoding: u32, length: usize| ResidentMetadataSource {
            name: "blk.3.attn_q.weight".to_owned(),
            source_artifact_hash: hash_bytes("tentaforge-model-source", b"artifact").expect("hash"),
            source_byte_offset: 0,
            source_byte_length: length as u64,
            source_dimensions: vec![columns as u64, rows as u64],
            source_encoding: encoding,
            source_content_hash: hash_bytes("tentaforge-model-source", b"codes").expect("hash"),
            destination_span: 0,
            destination_offset: 0,
            destination_length: 128 * 2 * 272,
            destination_rows: 128,
            destination_columns: columns as u32,
            destination_groups: 2,
            destination_encoding: 6,
            destination_group_shift: 5,
            destination_row_padding: 95,
            destination_block_bytes: 272,
            destination_alignment: 256,
        };
        let mut expected = vec![0_u8; 128 * 2 * 272];
        tenta_execution_artifact::write_resident_tensor(&record(9, q8.len()), &q8, &mut expected)
            .expect("the Q8_0 rows pack");
        let fp8 = record(FP8_CHANNEL_SOURCE, codes.len());
        let read = |offset: u64, target: &mut [u8]| -> ServingResult<()> {
            let at = offset as usize;
            target.copy_from_slice(
                codes
                    .get(at..at + target.len())
                    .ok_or_else(|| refusal("a read past the codes"))?,
            );
            Ok(())
        };
        let mut scratch = Scratch::new().expect("scratch");
        let mut source_leaves = LeafSink::new(codes.len() as u64).expect("a sink");
        let mut destination = Vec::new();
        let emitted = convert_tensor(
            &read,
            &fp8,
            Some(&scales),
            &mut scratch,
            Some(&mut source_leaves),
            &mut |bytes| {
                destination.extend_from_slice(bytes);
                Ok(())
            },
        )
        .expect("the FP8 record converts");
        assert_eq!(emitted, fp8.destination_length);
        assert!(destination == expected, "the Q8_0 step the file once held");
        assert_eq!(
            source_leaves.finish(),
            tenta_execution_artifact::chunk_leaves(&codes)
        );
        let mut sink = |_: &[u8]| Ok(());
        assert!(convert_tensor(&read, &fp8, None, &mut scratch, None, &mut sink).is_err());
        assert!(
            convert_tensor(
                &read,
                &fp8,
                Some(&scales[2..]),
                &mut scratch,
                None,
                &mut sink
            )
            .is_err()
        );
        assert!(
            convert_tensor(
                &read,
                &record(9, q8.len()),
                Some(&scales),
                &mut scratch,
                None,
                &mut sink
            )
            .is_err()
        );
        let mut nan = codes.clone();
        nan[columns + 5] = 0xff;
        let read_nan = |offset: u64, target: &mut [u8]| -> ServingResult<()> {
            let at = offset as usize;
            target.copy_from_slice(&nan[at..at + target.len()]);
            Ok(())
        };
        assert!(
            convert_tensor(
                &read_nan,
                &fp8,
                Some(&scales),
                &mut scratch,
                None,
                &mut sink
            )
            .is_err()
        );
    }

    /// **An FP8 channel record resident is its codes by step, then its scales** (code 199, owner
    /// rule of 2026-11-13): row `r`, column `c` at `(r / 32) · steps · 8192 + (c / 256) · 8192 +
    /// (r % 32) · 256 + c % 256`, padding rows `0x00`, then one `f32` a stored row (the BF16 scale
    /// widened, a padding row `+0`). Built from a hand formula over every byte.
    ///
    /// **Mutation caught:** the steps laid row-major inside a group, a scale tail of real rows only,
    /// a padding row's code `0x80`.
    #[test]
    fn an_fp8_channel_record_resident_is_its_codes_by_step_then_its_scales() {
        let (rows, columns, stored) = (33_usize, 512_usize, 128_usize);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|at| (at * 29 % 251) as u8)
            .collect();
        let scales: Vec<u8> = (0..rows)
            .flat_map(|row| {
                (((1.0 + row as f32) / 8.0).to_bits() >> 16).to_le_bytes()[..2].to_vec()
            })
            .collect();
        let steps = columns / 256;
        let mut expected = vec![0_u8; stored * columns + stored * 4];
        for row in 0..rows {
            for column in 0..columns {
                let at = (row / 32) * steps * 32 * 256
                    + (column / 256) * 32 * 256
                    + (row % 32) * 256
                    + column % 256;
                expected[at] = codes[row * columns + column];
            }
            let value = f32::from_bits(
                u32::from(u16::from_le_bytes([scales[2 * row], scales[2 * row + 1]])) << 16,
            );
            expected[stored * columns + 4 * row..stored * columns + 4 * row + 4]
                .copy_from_slice(&value.to_le_bytes());
        }
        let source = ResidentMetadataSource {
            name: "blk.3.attn_q.weight".to_owned(),
            source_artifact_hash: hash_bytes("tentaforge-model-source", b"artifact").expect("hash"),
            source_byte_offset: 0,
            source_byte_length: codes.len() as u64,
            source_dimensions: vec![columns as u64, rows as u64],
            source_encoding: FP8_CHANNEL_SOURCE,
            source_content_hash: hash_bytes("tentaforge-model-source", b"codes").expect("hash"),
            destination_span: 0,
            destination_offset: 0,
            destination_length: expected.len() as u64,
            destination_rows: stored as u32,
            destination_columns: columns as u32,
            destination_groups: 2,
            destination_encoding: FP8_CHANNEL_RESIDENT,
            destination_group_shift: 5,
            destination_row_padding: (stored - rows) as u32,
            destination_block_bytes: 256,
            destination_alignment: 256,
        };
        // the producer lays the record out as the codec expects it
        let layout = destination_layout(
            &source.name,
            &source.source_dimensions,
            FP8_CHANNEL_SOURCE,
            ProducerProfile::Nvfp4,
        )
        .expect("the resident FP8 layout");
        assert_eq!(
            (
                layout.encoding,
                layout.length,
                layout.rows,
                layout.block_bytes
            ),
            (
                FP8_CHANNEL_RESIDENT,
                expected.len() as u64,
                stored as u32,
                256
            )
        );
        let read = |offset: u64, target: &mut [u8]| -> ServingResult<()> {
            let at = offset as usize;
            target.copy_from_slice(&codes[at..at + target.len()]);
            Ok(())
        };
        let mut scratch = Scratch::new().expect("scratch");
        let mut destination = Vec::new();
        let emitted = convert_tensor(
            &read,
            &source,
            Some(&scales),
            &mut scratch,
            None,
            &mut |bytes| {
                destination.extend_from_slice(bytes);
                Ok(())
            },
        )
        .expect("the resident FP8 record");
        assert_eq!(emitted, expected.len() as u64);
        assert!(destination == expected, "codes by step, then the scales");
    }

    /// **A bridged BF16 record is the `Q8_0` step the file once held** (the temporary bridge, owner
    /// rule of 2026-11-13): each 32 BF16 values one `Q8_0` block, then the codec's packing; a native
    /// one keeps the BF16 step, and the bridge rewrites only the NVFP4 profile's records.
    #[test]
    fn a_bridged_bf16_record_is_the_q8_0_step_and_a_native_one_keeps_bf16() {
        let (rows, columns) = (33_usize, 512_usize);
        let values: Vec<u8> = (0..rows * columns)
            .flat_map(|at| {
                ((((at % 97) as f32 - 48.0) / 64.0).to_bits() >> 16).to_le_bytes()[..2].to_vec()
            })
            .collect();
        let mut q8 = Vec::new();
        for block in values.as_chunks::<64>().0 {
            let floats: [f32; 32] = std::array::from_fn(|at| {
                f32::from_bits(
                    u32::from(u16::from_le_bytes([block[2 * at], block[2 * at + 1]])) << 16,
                )
            });
            q8.extend_from_slice(&tenta_quant::encode_q8_0_block(&floats).expect("finite"));
        }
        let layout = destination_layout(
            "token_embd.weight",
            &[columns as u64, rows as u64],
            1,
            ProducerProfile::Nvfp4,
        )
        .expect("a BF16 layout");
        assert_eq!(
            layout.encoding,
            tenta_core_types::encoding_code::BF16_RESIDENT
        );
        let mut records = vec![ResidentMetadataSource {
            name: "token_embd.weight".to_owned(),
            source_artifact_hash: hash_bytes("tentaforge-model-source", b"artifact").expect("hash"),
            source_byte_offset: 0,
            source_byte_length: values.len() as u64,
            source_dimensions: vec![columns as u64, rows as u64],
            source_encoding: 1,
            source_content_hash: hash_bytes("tentaforge-model-source", b"values").expect("hash"),
            destination_span: 0,
            destination_offset: 0,
            destination_length: layout.length,
            destination_rows: layout.rows,
            destination_columns: layout.columns,
            destination_groups: layout.groups,
            destination_encoding: layout.encoding,
            destination_group_shift: layout.group_shift,
            destination_row_padding: layout.row_padding,
            destination_block_bytes: layout.block_bytes,
            destination_alignment: layout.alignment,
        }];
        let native = records.clone();
        bridge_sources(
            &mut records,
            ProducerProfile::Mxfp4,
            WeightBridges {
                fp8_channel_to_q8_0: true,
                bf16_to_q8_0: true,
            },
        )
        .expect("another profile");
        assert_eq!(records, native);
        bridge_sources(
            &mut records,
            ProducerProfile::Nvfp4,
            WeightBridges {
                fp8_channel_to_q8_0: true,
                bf16_to_q8_0: false,
            },
        )
        .expect("no BF16 bridge");
        assert_eq!(records, native);
        bridge_sources(
            &mut records,
            ProducerProfile::Nvfp4,
            WeightBridges {
                fp8_channel_to_q8_0: false,
                bf16_to_q8_0: true,
            },
        )
        .expect("the BF16 bridge");
        let bridged = &records[0];
        assert_eq!(
            (
                bridged.destination_encoding,
                bridged.destination_block_bytes
            ),
            (6, 272)
        );
        let q8_record = ResidentMetadataSource {
            source_encoding: 9,
            source_byte_length: q8.len() as u64,
            ..bridged.clone()
        };
        let mut expected = vec![0_u8; bridged.destination_length as usize];
        tenta_execution_artifact::write_resident_tensor(&q8_record, &q8, &mut expected)
            .expect("the Q8_0 rows pack");
        let read = |offset: u64, target: &mut [u8]| -> ServingResult<()> {
            let at = offset as usize;
            target.copy_from_slice(&values[at..at + target.len()]);
            Ok(())
        };
        let mut scratch = Scratch::new().expect("scratch");
        let mut destination = Vec::new();
        convert_tensor(&read, bridged, None, &mut scratch, None, &mut |bytes| {
            destination.extend_from_slice(bytes);
            Ok(())
        })
        .expect("the bridged record");
        assert!(destination == expected, "the Q8_0 step");
    }

    #[cfg(feature = "fixture")]
    #[test]
    fn update_interleaved_tensor_hashes_q8_rows_steps_and_padding() {
        let (path, model) = crate::model::tests::q8_model("producer-q8-digest");
        let tensor = model.tensor("weight").expect("Q8 fixture tensor");
        let descriptor = tensor.descriptor();
        let mut source_bytes = vec![0_u8; descriptor.byte_len as usize];
        tensor
            .read_into(0, &mut source_bytes)
            .expect("Q8 fixture bytes");
        let source_hash = model.source_artifact_hash().expect("source hash");
        let source = ResidentMetadataSource {
            name: descriptor.name.clone(),
            source_artifact_hash: source_hash,
            source_byte_offset: model
                .source_data_offset()
                .checked_add(descriptor.relative_offset)
                .expect("source offset"),
            source_byte_length: descriptor.byte_len,
            source_dimensions: descriptor.dimensions.clone(),
            source_encoding: 9,
            source_content_hash: hash_bytes("tentaforge-model-source", &source_bytes)
                .expect("source tensor hash"),
            destination_span: 0,
            destination_offset: 0,
            destination_length: 128 * 2 * 272,
            destination_rows: 128,
            destination_columns: 512,
            destination_groups: 2,
            destination_encoding: 6,
            destination_group_shift: 5,
            destination_row_padding: 95,
            destination_block_bytes: 272,
            destination_alignment: 256,
        };
        let mut source_leaves = LeafSink::new(source_bytes.len() as u64).expect("a sink");
        let mut destination = Vec::new();
        let mut scratch = Scratch::new().expect("scratch");
        let emitted = convert_tensor(
            &|offset, target| tensor.read_into(offset, target),
            &source,
            None,
            &mut scratch,
            Some(&mut source_leaves),
            &mut |bytes| {
                destination.extend_from_slice(bytes);
                Ok(())
            },
        )
        .expect("Q8 interleaved conversion");
        assert_eq!(emitted, source.destination_length);
        assert_eq!(
            source_leaves.finish(),
            tenta_execution_artifact::chunk_leaves(&source_bytes)
        );

        let mut expected_destination = vec![0x80_u8; 128 * 2 * 272];
        for row in 0..33 {
            for step in 0..2 {
                for block in 0..8 {
                    let source_start = ((row * 2 + step) * 8 + block) * 34;
                    let target = (row / 32) * 2 * 32 * 272 + step * 32 * 272 + (row % 32) * 272;
                    expected_destination[target + block * 2..target + block * 2 + 2]
                        .copy_from_slice(&source_bytes[source_start..source_start + 2]);
                    for byte in 0..32 {
                        expected_destination[target + 16 + block * 32 + byte] =
                            source_bytes[source_start + 2 + byte] ^ 0x80;
                    }
                }
            }
        }
        assert_eq!(destination, expected_destination);
        let mut sink = LeafSink::new(source.destination_length).expect("sink");
        sink.push(&destination);
        assert_eq!(
            sink.finish(),
            tenta_execution_artifact::chunk_leaves(&expected_destination)
        );
        drop(model);
        std::fs::remove_file(path).expect("remove Q8 fixture");
    }

    #[cfg(feature = "fixture")]
    #[test]
    fn a_tensor_that_stands_as_stored_keeps_admissions_leaves() {
        let (path, model) = crate::model::tests::tiny_model("producer-mutation");
        let descriptor = model
            .tensor_descriptors()
            .into_iter()
            .find(|descriptor| descriptor.name == "weight")
            .expect("fixture tensor");
        let original = model.tensor("weight").expect("fixture tensor reader");
        let mut bytes = [0_u8; 4];
        original.read_into(0, &mut bytes).expect("fixture bytes");
        let source_hash = model
            .tensor_source_hash("weight")
            .expect("the admitted tensor hash");
        assert_eq!(
            source_hash,
            hash_digest(
                "tentaforge-model-source",
                source_digest(&bytes).expect("a digest")
            )
            .expect("independent tensor hash")
        );
        let source = ResidentMetadataSource {
            name: descriptor.name.clone(),
            source_artifact_hash: model.source_artifact_hash().expect("artifact hash"),
            source_byte_offset: model
                .source_data_offset()
                .checked_add(descriptor.relative_offset)
                .expect("source offset"),
            source_byte_length: descriptor.byte_len,
            source_dimensions: descriptor.dimensions,
            source_encoding: 0,
            source_content_hash: source_hash,
            destination_span: 1,
            destination_offset: 0,
            destination_length: descriptor.byte_len,
            destination_rows: 1,
            destination_columns: 1,
            destination_groups: 0,
            destination_encoding: 0,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: 4,
            destination_alignment: 4,
        };
        let mut scratch = Scratch::new().expect("scratch");
        let unchanged = tensor_leaves(
            model.source().payload_source(),
            std::slice::from_ref(&source),
            &source,
            &|_| Err(refusal("no FP8 channel scale")),
            &mut scratch,
        )
        .expect("unchanged tensor");
        assert_eq!(unchanged, tenta_execution_artifact::chunk_leaves(&bytes));
        let mut file = OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("mutable fixture");
        file.seek(SeekFrom::Start(source.source_byte_offset))
            .expect("fixture seek");
        file.write_all(&[0xa5]).expect("fixture mutation");
        // the tensor stands as stored: its leaves stay admission's, which the changed bytes no longer have
        let mut read = |source: &ResidentMetadataSource| {
            tensor_leaves(
                model.source().payload_source(),
                std::slice::from_ref(source),
                source,
                &|_| Err(refusal("no FP8 channel scale")),
                &mut scratch,
            )
        };
        assert_eq!(read(&source).expect("admission's leaves"), unchanged);
        original.read_into(0, &mut bytes).expect("changed bytes");
        assert_ne!(tenta_execution_artifact::chunk_leaves(&bytes), unchanged);
        // a record of another reading of the file is refused
        let mut other = source.clone();
        other.source_content_hash = hash_digest(
            "tentaforge-model-source",
            source_digest(&bytes).expect("a digest"),
        )
        .expect("a hash");
        let error = read(&other).expect_err("another reading must be refused");
        assert!(
            error
                .to_string()
                .contains("tensor weight changed after admission"),
            "{error}"
        );
        drop(model);
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    #[ignore = "reads the read-only 4.2 GiB benchmark model"]
    fn producer_emits_and_decodes_a_dense_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")),
            releases::BIELIK_7B_Q4_K_M,
        );
    }

    #[test]
    #[ignore = "reads the read-only 6.3 GiB benchmark model"]
    fn producer_emits_and_decodes_a_dense_11b_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path("bench/bielik-11b-Q4_K_M.gguf")),
            releases::BIELIK_11B_Q4_K_M,
        );
    }

    #[test]
    #[ignore = "reads the read-only 0.5 GiB benchmark model"]
    fn producer_emits_and_decodes_a_qwen35_0_8b_hybrid_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf")),
            releases::QWEN35_08B_Q4_K_M,
        );
    }

    #[test]
    #[ignore = "reads the read-only 2.6 GiB benchmark model"]
    fn producer_emits_and_decodes_a_qwen35_4b_hybrid_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path("bench/Qwen3.5-4B-Q4_K_M.gguf")),
            releases::QWEN35_4B_Q4_K_M,
        );
    }

    #[test]
    #[ignore = "reads the read-only 18 GiB benchmark model"]
    fn producer_emits_and_decodes_a_mixed_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")),
            releases::QWEN38_27B_Q4_K_M,
        );
    }

    #[test]
    #[ignore = "reads the read-only 18 GiB benchmark model"]
    fn producer_emits_and_decodes_an_nvfp4_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path("bench/qwen36-27b-NVFP4.gguf")),
            releases::QWEN36_27B_NVFP4,
        );
    }

    #[test]
    #[ignore = "reads the read-only benchmark embedding model"]
    fn producer_emits_and_decodes_a_qwen3_embedding_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path(
                "bench/jina-v5-small-retrieval-Q5_K_M.gguf",
            )),
            releases::JINA_V5_SMALL_Q5_K_M,
        );
    }

    #[test]
    #[ignore = "reads the read-only benchmark reranker model"]
    fn producer_emits_and_decodes_a_qwen3_reranker_manifest_from_the_retained_file() {
        run_real_producer(
            Path::new(tenta_test_models::path(
                "bench/Qwen3-Reranker-0.6B-q5_k_m.gguf",
            )),
            releases::QWEN3_RERANKER_06B_Q5_K_M,
        );
    }

    /// What both converted Nemotron files' manifests hold (ADR-0016 amendment of 2026-10-07): 147
    /// sources — 16 layers of nine, the output norm, the rotary divisors and the tied embedding —
    /// with no `output.weight` and no score row, the divisors directly after the output norm,
    /// every matrix the resident `Q8_0` step and every layer kind 2.
    fn check_nemotron_manifest(produced: &ProducedManifest, metadata: &ResidentMetadata) {
        let manifest = produced.manifest();
        assert_eq!(manifest.tensors.len(), 147);
        assert_eq!(metadata.sources.len(), 147);
        assert_eq!(manifest.profile.name, "amd-llama-bidirectional");
        assert_eq!(manifest.schedule_class, 1);
        let tensor = |name: &str| {
            manifest
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap_or_else(|| panic!("{name} is a manifest tensor"))
        };
        for absent in ["cls.output.weight", "output.weight"] {
            assert!(
                manifest.tensors.iter().all(|tensor| tensor.name != absent),
                "{absent}"
            );
        }
        let output_norm = tensor("output_norm.weight");
        let divisors = tensor(ROTARY_DIVISORS);
        assert_eq!(
            (
                divisors.span,
                divisors.offset,
                divisors.length,
                divisors.encoding,
                divisors.dimensions.clone()
            ),
            (1, output_norm.offset + output_norm.length, 128, 0, vec![32])
        );
        let embedding = tensor("token_embd.weight");
        assert_eq!(
            (
                embedding.span,
                embedding.encoding,
                embedding.dimensions.clone()
            ),
            (0, 6, vec![2048, 128_256])
        );
        assert!(
            manifest
                .tensors
                .iter()
                .filter(|tensor| tensor.span == 0)
                .all(|tensor| tensor.encoding == 6)
        );
        assert_eq!(metadata.head_source_index, metadata.embedding_source_index);
        assert_eq!(metadata.layers.len(), 16);
        assert!(metadata.layers.iter().all(|layer| layer.layer_kind == 2));
        assert_eq!(metadata.shape, NEMOTRON_SHAPE);
    }

    #[test]
    #[ignore = "reads the read-only converted Nemotron embedding model"]
    fn producer_emits_and_decodes_a_nemotron_embedding_manifest_from_the_retained_file() {
        let (produced, metadata) = run_real_producer(
            Path::new(tenta_test_models::path(
                "hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf",
            )),
            releases::NEMOTRON_EMBED_1B_Q8_0,
        );
        check_nemotron_manifest(&produced, &metadata);
    }

    /// The reranker's file carries a 148th tensor, the F32 score row, which the host reads from
    /// the admitted file; the manifest leaves it out and is otherwise the embedding model's.
    #[test]
    #[ignore = "reads the read-only converted Nemotron reranker model"]
    fn producer_emits_and_decodes_a_nemotron_reranker_manifest_from_the_retained_file() {
        let path = Path::new(tenta_test_models::path(
            "hf-embed/converted/llama-nemotron-rerank-1b-v2-Q8_0.gguf",
        ));
        let (produced, metadata) = run_real_producer(path, releases::NEMOTRON_RERANK_1B_Q8_0);
        check_nemotron_manifest(&produced, &metadata);
        // The overlapped pass leaves the same tensor out as the sequential one.
        let mut original = OriginalModelProduction::prepare(
            crate::moe_artifact::RoutedEngine::Declared,
            crate::products::ProductTable::of_backend(
                crate::graph::AMD_REALIZATION_ID,
                crate::producer::WeightBridges::NONE,
            ),
        );
        assert!(ManifestProducer::admit_and_produce(
            &mut original,
            path,
            &test_schema()
        ));
        assert_eq!(original.pass(), Some(&ProducerPass::Overlapped));
        assert_eq!(original.produced(), Some(&produced));
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "reads the read-only 4.2 GiB benchmark model"]
    fn producer_uses_the_retained_file_after_path_replacement() {
        use std::fs::{File, remove_file, rename};
        use std::os::unix::fs::symlink;

        let source = Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
        let path =
            std::env::temp_dir().join(format!("tentaforge-producer-path-{}", std::process::id()));
        let retained_path = path.with_extension("retained");
        symlink(source, &path).expect("source symlink");
        let mut original = crate::model::ModelAdmissionBody::prepare();
        assert!(crate::model::AdmittedModel::admit(&mut original, &path));
        let model = original.model().expect("admitted source");
        rename(&path, &retained_path).expect("replace source path");
        File::create(&path).expect("replacement path");
        let result = ManifestProducer::produce(model, &test_schema());
        assert!(
            result.is_ok(),
            "retained descriptor must outlive path replacement"
        );
        remove_file(path).expect("remove replacement");
        remove_file(retained_path).expect("remove retained symlink");
    }
}
