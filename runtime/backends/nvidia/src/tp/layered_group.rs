// =============================================================================
// File: layered_group.rs
// Description: A rank's cut of a layered program's image (Gemma 4's, Muse Glimmer's) for a tensor group on the dense
//              engine: the residency rule's pieces of every split record, the rank's resident metadata rewritten to its
//              share, its records read from the image's spans as the rank's fill asks them, held to the rule's ranges.
// Example: let cut = LayeredRankCut::of(&model, &metadata, rank, ranks)?;
// =============================================================================

//! **A rank's metadata is its share.** Each split record states the rows and columns of the piece the rank holds, so
//! the one-card program cuts its kernels, buffers and planes from it unchanged. Gemma 4's block is rewritten to the
//! rank's heads and feed-forward rows (`gemma4_group::rank_block`); Muse Glimmer's stays whole, its program taking the
//! rank's share from its place in the group (`dense::muse_glimmer::MuseGlimmerShare::of`). The rank's shape is its
//! pool's: its own rows' where the group is cut by key heads, the model's where it is cut in sequence slices
//! (`residency::layered_pool_shape`).

use tenta_execution_artifact::{COMPONENT_WEIGHTS, ResidentMetadata, ResidentMetadataSource};
use tenta_tensor_parallel::residency::{ShapeFacts, ShardModel};

use super::dense_shard::{DenseCut, RankPiece, admit_split_record};
use super::fail;
use crate::dense::Gemma4Source;
use crate::engine::EngineError;

type R<T> = Result<T, EngineError>;

/// **Rank `rank`'s cut of a layered image** (Gemma 4's or Muse Glimmer's): the residency rule's pieces of every split
/// record ([`DenseCut`] under the layered cut) and the rank's metadata, each split record the piece it holds.
pub(crate) struct LayeredRankCut<'m> {
    cut: DenseCut<'m>,
    metadata: ResidentMetadata,
}

/// **The piece of `record` `cut` holds**; `None` for a record of the constants span, which the rule never cuts.
fn piece_of(cut: &DenseCut<'_>, record: &ResidentMetadataSource) -> R<Option<RankPiece>> {
    if record.destination_span != COMPONENT_WEIGHTS {
        return Ok(None);
    }
    let name = &record.name;
    let end = record
        .destination_offset
        .checked_add(record.destination_length)
        .ok_or_else(|| EngineError(format!("resident tensor {name} past u64")))?;
    let narrow = |value: u64| {
        u32::try_from(value).map_err(|_| EngineError(format!("{name}: a width past 32 bits")))
    };
    let whole = match record.source_dimensions.as_slice() {
        [k] => (narrow(*k)?, 1),
        [k, n] => (narrow(*k)?, narrow(*n)?),
        other => {
            return Err(EngineError(format!(
                "resident tensor {name} has dimensions {other:?}, not a matrix's"
            )));
        }
    };
    cut.piece((record.destination_offset, end), whole).map(Some)
}

impl<'m> LayeredRankCut<'m> {
    /// **Rank `rank` of `ranks`'s cut of `whole`** (a Gemma 4 or Muse Glimmer image's resident metadata) by `model`, the
    /// residency rule's reading of its manifest: Gemma 4's block its share's (`gemma4_group::rank_block`) and its shape
    /// that block's, Muse Glimmer's block whole and its shape its pool's (`residency::layered_pool_shape`).
    ///
    /// # Errors
    /// Metadata with neither block, what the rank's block or shape and [`DenseCut::of`] refuse, or a split record that
    /// is not a row-major matrix ([`admit_split_record`]).
    pub(crate) fn of(
        model: &'m ShardModel,
        whole: &ResidentMetadata,
        rank: usize,
        ranks: usize,
    ) -> R<Self> {
        let mut metadata = whole.clone();
        if let Some(gemma) = whole.gemma4.as_ref() {
            let block = super::gemma4_group::rank_block(gemma, model, rank, ranks)?;
            metadata.shape = block
                .model_shape()
                .map_err(|error| EngineError(format!("a Gemma 4 rank's block: {error}")))?;
            metadata.gemma4 = Some(block);
        } else if whole.muse_glimmer.is_some() {
            metadata.shape =
                tenta_tensor_parallel::residency::layered_pool_shape(&whole.shape, rank, ranks)
                    .map_err(|refusal| EngineError(refusal.reason().into()))?;
        } else {
            return Err(EngineError(
                "a layered rank cut reads a Gemma 4 or a Muse Glimmer image".into(),
            ));
        }
        let cut = DenseCut::of(model, rank, ranks)?;
        for record in &mut metadata.sources {
            let Some(piece) = piece_of(&cut, record)?.filter(|piece| piece.split) else {
                continue;
            };
            admit_split_record(record)?;
            record.source_dimensions = vec![u64::from(piece.k), u64::from(piece.n)];
            record.source_byte_length = piece.bytes();
            record.destination_rows = piece.n;
            record.destination_columns = piece.k;
            record.destination_length = piece.bytes();
        }
        Ok(Self { cut, metadata })
    }

    /// **Whether the rank caches every key head of `whole`'s widest kind** (Gemma 4's layout
    /// [`super::gemma4_group::GEMMA4_REPLICATED_LAYOUT`]): its block's widest key-head count the model's; never for a
    /// Muse Glimmer rank.
    pub(crate) fn replicates_key_heads(
        &self,
        whole: &tenta_execution_artifact::Gemma4Metadata,
    ) -> bool {
        self.metadata
            .gemma4
            .as_ref()
            .is_some_and(|block| block.widest_kv_heads() == whole.widest_kv_heads())
    }

    /// The rank's resident metadata: its block and the pieces it holds.
    pub(crate) const fn metadata(&self) -> &ResidentMetadata {
        &self.metadata
    }

    /// **The bytes of record `name` the rank holds** as `whole` (the image's metadata) places it in `source`: a split
    /// record's runs of the weights span packed in order, every other record whole from its own span; the weights span's
    /// ranges read are added to `held`.
    ///
    /// # Errors
    /// A record `whole` does not name, or what `source` refuses.
    pub(crate) fn pull(
        &self,
        whole: &ResidentMetadata,
        name: &str,
        source: &dyn Gemma4Source,
        held: &mut Vec<(u64, u64)>,
    ) -> R<Vec<u8>> {
        let record = whole
            .sources
            .iter()
            .find(|record| record.name == name)
            .ok_or_else(|| EngineError(format!("the layered image has no `{name}`")))?;
        if let Some(piece) = piece_of(&self.cut, record)? {
            let bytes = piece.read(&|at, into| source.read(COMPONENT_WEIGHTS, at, into))?;
            held.extend_from_slice(&piece.runs);
            return Ok(bytes);
        }
        let mut bytes = vec![0_u8; usize::try_from(record.destination_length).map_err(fail)?];
        source.read(
            record.destination_span,
            record.destination_offset,
            &mut bytes,
        )?;
        Ok(bytes)
    }

    /// **Holds what the rank read (`held`) to the rule** over every record of `whole`'s weights span
    /// ([`DenseCut::hold_to_residency`]): the bytes of tensors the rank holds.
    ///
    /// # Errors
    /// A rank that read another range than the rule names.
    pub(crate) fn hold_to_residency(
        &self,
        whole: &ResidentMetadata,
        held: &[(u64, u64)],
    ) -> R<u64> {
        let base: Vec<(u64, u64)> = whole
            .sources
            .iter()
            .filter(|record| record.destination_span == COMPONENT_WEIGHTS)
            .map(|record| {
                (
                    record.destination_offset,
                    record.destination_offset + record.destination_length,
                )
            })
            .collect();
        self.cut.hold_to_residency(&base, held)
    }

    /// The weight bytes the rule places on the rank ([`DenseCut::rank_weight_bytes`]).
    ///
    /// # Errors
    /// What the rule refuses.
    pub(crate) fn rank_weight_bytes(&self) -> R<u64> {
        self.cut.rank_weight_bytes()
    }
}

/// **The residency rule's model of a layered image's `metadata`** (Gemma 4's or Muse Glimmer's): the manifest its load
/// would carry ([`layered_manifest`]) read by `ShardModel::of_manifest` over the shape's facts.
///
/// # Errors
/// Metadata of neither program, or metadata the manifest's construction or the rule refuses.
pub(crate) fn layered_model(metadata: &ResidentMetadata) -> R<ShardModel> {
    let manifest = layered_manifest(metadata)?;
    ShardModel::of_manifest(&manifest, &ShapeFacts::of_dense(&metadata.shape)).map_err(fail)
}

/// **The manifest a layered image's load would carry** (Gemma 4's or Muse Glimmer's `metadata`): no weight bytes, a
/// zero leaf a chunk of each source.
///
/// # Errors
/// Metadata of neither program, or metadata the manifest's construction refuses.
pub(crate) fn layered_manifest(
    metadata: &ResidentMetadata,
) -> R<tenta_execution_artifact::ExecutionManifest> {
    let name = if metadata.gemma4.is_some() {
        tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME
    } else if metadata.muse_glimmer.is_some() {
        tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME
    } else {
        return Err(EngineError(
            "a layered model reads a Gemma 4 or a Muse Glimmer image".into(),
        ));
    };
    let profile = tenta_execution_artifact::resident_profiles()
        .map_err(fail)?
        .iter()
        .find(|profile| profile.name == name)
        .ok_or_else(|| EngineError(format!("no {name} resident profile")))?;
    let binding = tenta_execution_artifact::BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("tentaforge-binding-schema", 1).map_err(fail)?,
            [0; 32],
        ),
    };
    let leaves = metadata
        .sources
        .iter()
        .map(|source| {
            let count = source
                .destination_length
                .div_ceil(tenta_execution_artifact::TREE_CHUNK_BYTES);
            usize::try_from(count).map(|count| vec![[0_u8; 32]; count])
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(fail)?;
    if metadata.gemma4.is_some() {
        tenta_execution_artifact::gemma4_manifest(metadata, &[], profile, &binding, leaves)
    } else {
        tenta_execution_artifact::muse_glimmer_manifest(metadata, &[], profile, &binding, leaves)
    }
    .map_err(fail)
}

/// **The lanes a layered group of `ranks` lays every rank's pool out by** (Gemma 4's or Muse Glimmer's; the shared
/// rule's pool shapes of the image's metadata `whole`, `layered_pool_shape`: a rank's own shape, the one a Gemma 4 rank's
/// block states (`gemma4_group::rank_block`), where the group is cut by key heads alone, the model's own where it is cut
/// in sequence slices), `KvLanes` of those rows: what a seat's regions
/// are cut by on every rank, and what a pool the host named in positions is asked in (the 31B's rank lanes; a sliced
/// 12B's the model's twenty-one of two, its sliding lanes read in tiles).
///
/// # Errors
/// What the shared rule refuses, a rank's shape that states no rows, or ranks whose lanes differ (they cut one table).
pub(crate) fn rank_lanes(
    model: &ShardModel,
    whole: &ResidentMetadata,
    ranks: usize,
) -> R<tenta_pool_runtime::KvLanes> {
    let lanes = (0..ranks)
        .map(|rank| {
            // the pool shape's rows (its key-head group's where the group is cut in sequence slices, the model's own
            // where that is one group, a lane cut by key heads read in tiles of the group's table block)
            // Gemma's program has a stricter admission than the shared pool shape.
            if whole.gemma4.is_some() {
                super::gemma4_group::rank_heads(&model.shape, rank, ranks)?;
            }
            let shape =
                tenta_tensor_parallel::residency::layered_pool_shape(&whole.shape, rank, ranks)
                    .map_err(|refusal| EngineError(refusal.reason().into()))?;
            tenta_pool_runtime::KvRows::of(&shape)
                .map(|rows| rows.lanes())
                .ok_or_else(|| {
                    EngineError("a layered rank's shape that states no key/value rows".into())
                })
        })
        .collect::<R<Vec<_>>>()?;
    match lanes.split_first() {
        Some((first, rest)) if rest.iter().all(|other| other == first) => Ok(first.clone()),
        Some(_) => Err(EngineError(
            "a layered group whose ranks lay their pools out by different lanes".into(),
        )),
        None => Err(EngineError("a layered group of no rank".into())),
    }
}
