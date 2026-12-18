// =============================================================================
// File: voxcpm2_artifact.rs
// Description: The VoxCPM2 resident artifact (ADR-0016 amendment of 2026-12-18, ADR-0071): the VoxCPM2 block, the sources and the manifest of `voxcpm2`, built from the workspace's one GGUF reader over a `voxcpm2` GGUF (or the release door over an MLX release directory) and the file's own payload bytes, after the model is recognised by its own keys and tensors (ADR-0070).
// Example: let (artifact, bytes) = tenta_serving::voxcpm2_artifact::artifact_from_path(path)?;
// =============================================================================

//! **What this is.** The host half of loading VoxCPM2 through the one path, beside `whisper_artifact.rs` and
//! `qwen3_asr_artifact.rs`. The GGUF reader admits the file, or the release door (`tenta_model_formats::read_release`)
//! an MLX release directory as a document of the GGUF's names over its byte stream; `tenta_voxcpm2` recognises it by its
//! own keys
//! (`general.architecture = voxcpm2`, every stack checked against its tensors; never a checksum) and states the
//! profile's block, and its resident arena lays every tensor out by the profile's one placement rule; this module names
//! the file's identity and each tensor's digest, and finalizes the manifest over the leaves of the resident bytes (the
//! 256-wide `Q8_0` matrices in the Q8 step by the shared resident writer, every other tensor the file's own). Nothing
//! about the layout is described a second time here.

use std::io::{Read, Seek, SeekFrom};

use sha2::{Digest, Sha256};
use tenta_core_types::ContentHash;
/// The VoxCPM2 profile's name, which the host's pricing word names beside the model's manifest.
pub use tenta_execution_artifact::VOXCPM2_PROFILE_NAME;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ExecutionManifest, ResidentMetadata,
    ResidentMetadataContext, ResidentProfile, VoxMetadata, resident_profiles, vox_manifest,
    vox_resident_metadata,
};
use tenta_model_formats::{GgufByteOrder, GgufDocument};
use tenta_voxcpm2::resident::{PlannedPlane, ResidentArena};
use tenta_voxcpm2::shape::VoxShape;

use crate::error::{ServingRefusal, ServingResult};
use crate::vision_artifact::content_hash;
use crate::whisper_artifact::{resident_chunks, resident_leaves, resident_load_snapshot};

/// The subject a VoxCPM2 artifact's refusals name.
const SUBJECT: &str = "voxcpm2 artifact";

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: SUBJECT,
        reason: reason.into(),
    }
}

/// **A VoxCPM2 file's resident artifact**: the admitted source, the metadata and its encoded section, the finalized
/// manifest, and the tokens the file's picks never answer.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxArtifact {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    pub manifest: ExecutionManifest,
    /// The file's own `tokenizer.ggml.suppress_tokens` (ABI 85), none where it has no such key.
    pub suppressed: Vec<u32>,
}

/// The registered `voxcpm2` profile.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn vox_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == VOXCPM2_PROFILE_NAME)
        .ok_or_else(|| refusal("the voxcpm2 profile is not registered"))
}

/// **The model snapshot of a VoxCPM2 file**: the whole file's identity and length, the profile and every word of the
/// block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &VoxMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/voxcpm2-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(block.to_bytes());
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **The rotation's factors** of `document`: its `F32` tensor [`tenta_voxcpm2::shape::FACTORS`], read from `file`.
fn rope_short_factors<F: Read + Seek>(
    document: &GgufDocument,
    file: &mut F,
) -> ServingResult<Vec<f32>> {
    let name = tenta_voxcpm2::shape::FACTORS;
    let tensor = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == name)
        .filter(|tensor| tensor.quantization == tenta_model_formats::QuantizationType::F32)
        .ok_or_else(|| refusal(format!("the file holds no f32 `{name}`")))?;
    let mut bytes = vec![
        0_u8;
        usize::try_from(tensor.byte_len)
            .map_err(|_| refusal(format!("`{name}` is past this host")))?
    ];
    file.seek(SeekFrom::Start(
        document.data_offset() + tensor.relative_offset,
    ))
    .and_then(|_| file.read_exact(&mut bytes))
    .map_err(|error| refusal(format!("reading `{name}`: {error}")))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

/// **The resident artifact of a read document**, its leaves read from `file` (the file the reader admitted, read again
/// at every source's span and checked against the reader's SHA-256 of it, so a file changed underneath is refused), the
/// manifest naming `provenance` (`gguf` or `mlx`). The model is recognised by its own keys and tensors, never by a pin.
///
/// # Errors
///
/// A document that is not a `voxcpm2` model the shape reader admits, a tensor no plane keeps, a read that fails, or
/// bytes that are not the ones the reader admitted.
pub fn vox_artifact<F: Read + Seek>(
    document: &GgufDocument,
    file: &mut F,
    binding: &BindingSchemaExpectation,
    provenance: &str,
) -> ServingResult<VoxArtifact> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let factors = rope_short_factors(document, file)?;
    let shape = VoxShape::of_gguf(document, factors).map_err(|error| refusal(error.0))?;
    let block = shape.metadata_block().map_err(|error| refusal(error.0))?;
    let profile = vox_profile()?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let planned = ResidentArena::plan(
        document.tensors(),
        document.data_offset(),
        &admitted.identity,
        |index| {
            let digest = document.tensor_sha256(index).ok_or_else(|| {
                tenta_tts::TtsRefusal(format!("the reader has no digest of tensor {index}"))
            })?;
            content_hash("tentaforge-model-source", digest)
                .map_err(|error| tenta_tts::TtsRefusal(error.to_string()))
        },
    )
    .map_err(|error| refusal(error.0))?;
    let sources = planned
        .into_iter()
        .map(|PlannedPlane { record, .. }| record)
        .collect();
    let metadata = vox_resident_metadata(block, snapshot.clone(), sources)
        .map_err(|error| refusal(error.to_string()))?;
    let context = ResidentMetadataContext {
        profile,
        manifest: None,
        admitted_source: &admitted,
        expected_model_snapshot: &snapshot,
        expected_binding_schema: binding,
    };
    let metadata_bytes = metadata
        .encode(&context)
        .map_err(|error| refusal(error.to_string()))?;
    let leaves = resident_leaves(SUBJECT, &metadata, file)?;
    let manifest = vox_manifest(
        &metadata,
        &metadata_bytes,
        profile,
        binding,
        leaves,
        provenance,
    )
    .map_err(|error| refusal(error.to_string()))?;
    // the manifest's own decode admits it as a backend's will
    let encoded = manifest
        .encode()
        .map_err(|error| refusal(error.to_string()))?;
    let decoded =
        ExecutionManifest::decode(&encoded).map_err(|error| refusal(error.to_string()))?;
    ResidentMetadata::decode(
        &metadata_bytes,
        &ResidentMetadataContext {
            manifest: Some(&decoded),
            ..context
        },
    )
    .map_err(|error| refusal(error.to_string()))?;
    let suppressed =
        crate::whisper_artifact::document_suppressed(document, metadata.shape.vocabulary)?;
    Ok(VoxArtifact {
        admitted,
        metadata,
        metadata_bytes,
        manifest,
        suppressed,
    })
}

impl VoxArtifact {
    /// **Every chunk of the model-load words, in the order they are written**: the metadata, then each plane of the
    /// weights span in windows that start at a leaf (a Q8 step matrix interleaved as the arena holds it, every other
    /// plane the file's bytes), each with the hash the receiver checks it against. The constants span holds the
    /// metadata alone, so no constant is written. `file` is the file the artifact was made from.
    ///
    /// # Errors
    ///
    /// A refusal when a source does not lie inside `file`, a weights source has no manifest tensor, or `write` refuses.
    pub fn for_each_chunk(
        &self,
        file: &[u8],
        write: impl FnMut(u32, u64, &[u8], ContentHash) -> ServingResult<()>,
    ) -> ServingResult<()> {
        resident_chunks(
            SUBJECT,
            &self.metadata,
            &self.metadata_bytes,
            &self.manifest,
            file,
            write,
        )
    }

    /// **The snapshot a load begins with**: the admitted source, the registered profile, the shape the metadata
    /// carries, and the artifact's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            vox_profile()?,
            &self.suppressed,
        )
    }

    /// **What an executor over this artifact is pinned to**: its snapshot digest under three domains and the positions
    /// its shape declares.
    ///
    /// # Errors
    ///
    /// A refusal when a domain is not representable.
    pub fn pinned_versions(&self) -> ServingResult<tenta_request_runtime::intake::PinnedVersions> {
        let digest = *self.metadata.model_snapshot_hash.digest();
        Ok(tenta_request_runtime::intake::PinnedVersions::pin(
            content_hash("model-pin", digest)?,
            content_hash("processors-pin", digest)?,
            content_hash("configuration-pin", digest)?,
            self.metadata.shape.context,
        ))
    }

    /// The VoxCPM2 block the artifact carries.
    ///
    /// # Errors
    ///
    /// Never for an artifact [`vox_artifact`] built.
    pub fn block(&self) -> ServingResult<&VoxMetadata> {
        self.metadata
            .vox
            .as_ref()
            .ok_or_else(|| refusal("the artifact carries no VoxCPM2 block"))
    }
}

/// **The resident artifact of the `voxcpm2` model at `path`, and the bytes its sources lie in**: a GGUF by the GGUF
/// reader's admission, an MLX release directory by the release door's (its sources lying in the door's byte stream),
/// then [`vox_artifact`] under the `decode-v1` binding.
///
/// # Errors
///
/// A file or release the reader does not admit, or any refusal of [`vox_artifact`].
pub fn artifact_from_path(path: &std::path::Path) -> ServingResult<(VoxArtifact, Vec<u8>)> {
    let binding = decode_binding()?;
    if path.is_dir() {
        let (document, files) = tenta_model_formats::read_release(path).map_err(|error| {
            refusal(format!(
                "{} is not a release the door admits: {error}",
                path.display()
            ))
        })?;
        let length = usize::try_from(document.file_len())
            .map_err(|_| refusal("the release is past this host"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| refusal("the release's bytes do not fit in memory"))?;
        bytes.resize(length, 0);
        files
            .read_exact_at(&mut bytes, 0)
            .map_err(|error| refusal(format!("reading {}: {error}", path.display())))?;
        let artifact = vox_artifact(
            &document,
            &mut std::io::Cursor::new(bytes.as_slice()),
            &binding,
            "mlx",
        )?;
        return Ok((artifact, bytes));
    }
    let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        tenta_model_formats::GgufLimits::default(),
    );
    GgufDocument::read(&mut read, None).map_err(|_| {
        refusal(format!(
            "{} is not a GGUF the reader admits",
            path.display()
        ))
    })?;
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
        return Err(refusal("the GGUF reader did not complete"));
    };
    let mut file = std::fs::File::open(path).map_err(|e| refusal(e.to_string()))?;
    let artifact = vox_artifact(ready.document(), &mut file, &binding, "gguf")?;
    let bytes = std::fs::read(path).map_err(|e| refusal(e.to_string()))?;
    Ok((artifact, bytes))
}

/// The `decode-v1` binding every VoxCPM2 artifact is made under.
fn decode_binding() -> ServingResult<BindingSchemaExpectation> {
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|e| refusal(e.to_string()))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|e| refusal(e.to_string()))?;
    Ok(BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: schema.canonical_hash().clone(),
    })
}

/// **Whether `path` is a VoxCPM2 GGUF**: the GGUF magic, then the header's `general.architecture` (ADR-0070). The road
/// is chosen by the family; [`artifact_from_path`] admits or refuses the file by name.
#[must_use]
pub fn is_voxcpm2_file(path: &std::path::Path) -> bool {
    let mut magic = [0_u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && &magic == b"GGUF"
        && tenta_voxcpm2::weights::GgufTensors::open(path)
            .is_ok_and(|file| tenta_voxcpm2::shape::names_voxcpm2(file.header()))
}

/// The files an MLX release of VoxCPM2 is read from: its configuration, its tensors and its tokenizer.
const RELEASE_FILES: [&str; 3] = ["config.json", "model.safetensors", "tokenizer.json"];

/// **Whether `path` is a VoxCPM2 MLX release**: a directory holding [`RELEASE_FILES`] whose `config.json` names the
/// family (`architecture`, ADR-0070). The road is chosen by the family; the artifact admits or refuses the release by
/// name.
#[must_use]
pub fn is_voxcpm2_release(path: &std::path::Path) -> bool {
    path.is_dir()
        && RELEASE_FILES.iter().all(|name| path.join(name).is_file())
        && std::fs::read(path.join(RELEASE_FILES[0])).is_ok_and(|config| {
            tenta_model_formats::read_hf_json(&config).is_ok_and(|config| {
                config.as_object().is_some_and(|members| {
                    members.iter().any(|(key, value)| {
                        key == "architecture"
                            && value.as_text() == Some(tenta_voxcpm2::shape::ARCHITECTURE)
                    })
                })
            })
        })
}

/// **Whether `path` is VoxCPM2**: a GGUF ([`is_voxcpm2_file`]) or an MLX release ([`is_voxcpm2_release`]).
#[must_use]
pub fn is_voxcpm2_model(path: &std::path::Path) -> bool {
    is_voxcpm2_file(path) || is_voxcpm2_release(path)
}

/// The files of the original release's tokenizer the GGUF releases are served beside.
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];

/// **Where the tokenizer of the VoxCPM2 model at `model` lies**: an MLX release's own directory; a GGUF's beside the
/// file, else in the engine cache's `voxcpm2-tokenizer` entry beside the file's own (the catalogue's `needs`, ADR-0071).
///
/// # Errors
///
/// No such place holds both files.
pub fn tokenizer_directory(model: &std::path::Path) -> ServingResult<std::path::PathBuf> {
    let holds = |directory: &std::path::Path| {
        TOKENIZER_FILES
            .iter()
            .all(|name| directory.join(name).is_file())
    };
    if model.is_dir() {
        return if holds(model) {
            Ok(model.to_path_buf())
        } else {
            Err(refusal(format!(
                "the release {} holds no tokenizer.json and tokenizer_config.json",
                model.display()
            )))
        };
    }
    let beside = model.parent().unwrap_or_else(|| std::path::Path::new("."));
    if holds(beside) {
        return Ok(beside.to_path_buf());
    }
    let sibling = beside
        .parent()
        .map(|cache| cache.join("voxcpm2-tokenizer"))
        .filter(|directory| holds(directory));
    sibling.ok_or_else(|| {
        refusal(format!(
            "no tokenizer.json and tokenizer_config.json beside {} nor in the voxcpm2-tokenizer entry beside it \
             (`tenta models pull voxcpm2-tokenizer`)",
            model.display()
        ))
    })
}

/// **A request's text as VoxCPM2's ids**: the release's tokenizer from `directory`; a text in Polish (a request naming
/// `pl`, or naming no language, the served default) first spelled out on the host (`tenta_voxcpm2::normalize::polish`:
/// numbers, dates, times, units and abbreviations the model would read digit by digit), any other language as written.
///
/// # Errors
///
/// A tokenizer the reader refuses.
pub fn text_ids(directory: &std::path::Path) -> ServingResult<crate::patch_model::TextIds> {
    let read = |name: &str| {
        std::fs::read(directory.join(name)).map_err(|error| refusal(format!("{name}: {error}")))
    };
    let tokenizer = tenta_voxcpm2::tokenize::VoxTokenizer::open(
        &read(TOKENIZER_FILES[0])?,
        &read(TOKENIZER_FILES[1])?,
    )
    .map_err(|error| refusal(error.to_string()))?;
    Ok(Box::new(move |text: &str, language: Option<&str>| {
        let spoken = match language {
            None => tenta_voxcpm2::normalize::polish(text),
            Some(language) if language.eq_ignore_ascii_case("pl") => {
                tenta_voxcpm2::normalize::polish(text)
            }
            Some(_) => text.to_owned(),
        };
        tokenizer
            .encode(&spoken)
            .map_err(|error| ServingRefusal::SpeechRequestRefused {
                reason: error.to_string(),
            })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The rotation's factors are the file's plane bit for bit** (ADR-0071 amendment of 2026-12-18): the reader the
    /// artifact's block is filled from answers a written `F32` `tslm.rope_short_factors` word for word, its low mantissa
    /// bits included, so the sealed block (which stores the words as read) holds what the GGUF holds and no backend reads
    /// the plane again at a load.
    ///
    /// **Mutation caught:** the plane read as half precision, through a rounding conversion, or from another offset.
    #[test]
    fn the_rotations_factors_are_the_planes_bits() {
        use tenta_model_formats::{
            GgufLimits, GgufReadConstruction, GgufReadInput, PlannedTensor, QuantizationType,
            WrittenValue, write_gguf,
        };
        let bits: Vec<u32> = (0..64_u32)
            .map(|index| 0x3f80_0001 + index * 0x0001_0203)
            .collect();
        let tensors = [
            PlannedTensor {
                name: "tslm.before".to_owned(),
                dimensions: vec![3],
                quantization: QuantizationType::F32,
            },
            PlannedTensor {
                name: tenta_voxcpm2::shape::FACTORS.to_owned(),
                dimensions: vec![64],
                quantization: QuantizationType::F32,
            },
        ];
        let mut bytes = Vec::new();
        write_gguf(
            &mut bytes,
            &[(
                "general.architecture".to_owned(),
                WrittenValue::String("voxcpm2".to_owned()),
            )],
            &tensors,
            |index, buffer| {
                if index == 0 {
                    buffer.resize(12, 0xa5);
                } else {
                    buffer.extend(bits.iter().flat_map(|word| word.to_le_bytes()));
                }
                Ok(())
            },
        )
        .expect("written");
        let length = bytes.len() as u64;
        let mut read = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: std::io::Cursor::new(bytes.clone()),
                file_len: length,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let document = read.document().expect("a document").clone();
        let factors = rope_short_factors(&document, &mut std::io::Cursor::new(bytes.as_slice()))
            .expect("the factors");
        assert_eq!(
            factors
                .iter()
                .map(|factor| factor.to_bits())
                .collect::<Vec<_>>(),
            bits
        );
    }

    /// **The release loads as the profile's artifact, recognised by its own keys** (ADR-0070): `cstr/voxcpm2-GGUF`'s
    /// `Q8_0` file as the engine downloaded it, skipped by name where the machine lacks it. Every tensor is a source in
    /// the weights span, the manifest encodes and decodes against the metadata, and the chunk stream is the Apple GPU's
    /// arena byte for byte: its weights pieces cover every plane of `ResidentArena::of_gguf` at the plane's offset, and
    /// nothing else.
    #[test]
    #[ignore = "reads the VoxCPM2 Q8_0 release under the engine's model cache (2.5 GB)"]
    fn the_release_loads_as_the_profiles_artifact_and_streams_its_arena() {
        loads_as_the_profiles_artifact(std::path::Path::new(tenta_test_models::cached(
            "voxcpm2/voxcpm2-q8_0.gguf",
        )));
    }

    /// **The `Q4_K` release loads the same way** (ADR-0071 amendment of 2026-12-18): its `Q4_K` matrices in the
    /// interleaved `Q4_K` step and its `Q4_0` in-projections kept, the chunk stream the arena's byte for byte.
    #[test]
    #[ignore = "reads the VoxCPM2 Q4_K release under the engine's model cache (1.7 GB)"]
    fn the_q4k_release_loads_as_the_profiles_artifact_and_streams_its_arena() {
        loads_as_the_profiles_artifact(std::path::Path::new(tenta_test_models::cached(
            "voxcpm2/voxcpm2-q4_k.gguf",
        )));
    }

    /// **The MLX int4 release loads the same way**, a directory through the release door (ADR-0070): its matrices of
    /// whole 128-wide steps resident affine with their sidecars owning no bytes, its in-projections kept as code words,
    /// the chunk stream the arena's byte for byte, recognised by its `config.json`.
    #[test]
    #[ignore = "reads the VoxCPM2 MLX int4 release from the test models' directory (1.9 GB)"]
    fn the_mlx_int4_release_loads_as_the_profiles_artifact_and_streams_its_arena() {
        let release = tenta_test_models::path("voxcpm2/mlx-int4");
        let path = std::path::Path::new(&release);
        assert!(is_voxcpm2_model(path) && !is_voxcpm2_file(path));
        let sidecars = loads_as_the_profiles_artifact(path);
        assert!(sidecars > 0, "the release's matrices are resident affine");
    }

    /// The model at `path` loaded as the profile's artifact and its chunk stream held to the arena; the resident affine
    /// sidecars it carries.
    fn loads_as_the_profiles_artifact(path: &std::path::Path) -> usize {
        if !path.exists() {
            eprintln!("skipped: {} is absent", path.display());
            return 0;
        }
        let (artifact, bytes) = artifact_from_path(path).expect("the artifact");
        let block = artifact.block().expect("the block");
        assert_eq!(
            (
                block.base_lm.layers,
                block.residual_lm.layers,
                block.audio_end
            ),
            (28, 8, 102)
        );
        assert_eq!(artifact.metadata.shape.layers, 36);
        let sidecars = artifact
            .metadata
            .sources
            .iter()
            .filter(|source| tenta_execution_artifact::is_affine_sidecar(source))
            .count();
        if path.is_file() {
            assert_eq!(artifact.metadata.sources.len(), 892);
        }
        assert_eq!(
            artifact.manifest.tensors.len(),
            artifact.metadata.sources.len() - sidecars
        );
        let encoded = artifact.manifest.encode().expect("the manifest encodes");
        assert_eq!(
            ExecutionManifest::decode(&encoded).expect("and decodes"),
            artifact.manifest
        );
        artifact.load_snapshot().expect("the load snapshot");
        let arena = ResidentArena::of_gguf(
            &mut tenta_voxcpm2::weights::GgufTensors::open(path).expect("the file"),
        )
        .expect("the arena");
        let planes: u64 = arena.planes.iter().map(|plane| plane.bytes as u64).sum();
        let mut metadata = Vec::new();
        let mut weights = 0_u64;
        artifact
            .for_each_chunk(&bytes, |component, offset, piece, _| {
                match component {
                    tenta_execution_artifact::COMPONENT_METADATA => {
                        assert_eq!(offset as usize, metadata.len());
                        metadata.extend_from_slice(piece);
                    }
                    tenta_execution_artifact::COMPONENT_WEIGHTS => {
                        let at = offset as usize;
                        assert!(
                            arena.bytes.get(at..at + piece.len()) == Some(piece),
                            "the weights piece at {at} is the arena's"
                        );
                        weights += piece.len() as u64;
                    }
                    other => panic!("component {other} is written"),
                }
                Ok(())
            })
            .expect("the chunks");
        assert_eq!(metadata, artifact.metadata_bytes);
        assert_eq!(
            weights, planes,
            "the chunk stream's length is the arena's planes"
        );
        assert_eq!(
            artifact.manifest.spans[0].length,
            (arena.bytes.len() as u64).next_multiple_of(256)
        );
        // the arena between its planes is zero, so the stream is the whole arena
        let mut covered = vec![false; arena.bytes.len()];
        for plane in &arena.planes {
            covered[plane.offset..plane.offset + plane.bytes].fill(true);
        }
        assert!(
            arena
                .bytes
                .iter()
                .zip(&covered)
                .all(|(byte, inside)| *inside || *byte == 0)
        );
        sidecars
    }
}
