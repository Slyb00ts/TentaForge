// =============================================================================
// File: gemma4_group.rs
// Description: A tensor group of Gemma 4's program on the dense engine (`TensorGroup<DenseEngine>` over Gemma 4 ranks):
//              each rank's heads, feed-forward rows and pieces by the shared residency rule's layered cut, its resident
//              metadata rewritten to its own share, its engine cut by `DenseEngine::cut_gemma4` and filled from its
//              pieces of the image, held to the rule's ranges.
// Example: let group = TensorGroup::<DenseEngine>::from_gemma4_image(&cards, &metadata, &source, limits, None)?;
// =============================================================================

//! **What a rank computes** (ADR-0049 amendment of 2026-12-06, the layered cut; AMD's design of
//! `evidence/TF-P02-104/gemma4-amd-tensor-group-served-20261207.md`). Each layer is cut by its own kind:
//!
//! - **by key heads** where the group divides the kind's key heads (the 31B's sixteen sliding and four full heads, E4B's
//!   two): rank `r` projects, caches and attends its share of the key heads and the query heads that read them;
//! - **by query heads over a replicated key head** where it does not (E2B's one key head a kind): every rank projects
//!   and caches the kind's key heads whole and attends its share of the query heads over them.
//!
//! Every rank projects the output of its own query heads' columns and its own 256-row units of the feed-forward, and the
//! two partial sums of a layer (the output projection's and the down product's) are all-reduced at the exchange: no
//! rank gathers another's attended rows. The word table, the per-layer token table and projection, every norm and the
//! head are whole on every rank, as the rule places them; rank zero alone runs the output norm and the head.
//!
//! **A rank's metadata is its share.** The rank's block states its query heads, each layer's key heads and each layer's
//! feed-forward rows; each split record states the rows and columns of the piece it holds, so the one-card program
//! (`DenseEngine::cut_gemma4`) cuts its kernels, buffers and pool rows from it unchanged. A rank's pool is laid out by
//! its own rows ([`tenta_pool_runtime::KvRows`] of its shape), which must group into the lanes the model's do: the host
//! cuts every seat's table regions by the model's lanes.

use std::sync::Arc;

use tenta_execution_artifact::{
    COMPONENT_WEIGHTS, Gemma4Metadata, ResidentMetadata, ResidentMetadataSource,
};
use tenta_tensor_parallel::partition::AttentionShare;
use tenta_tensor_parallel::residency::{
    ShapeFacts, ShardModel, layered_rank_heads, layered_rank_places,
};

use super::dense_shard::{DenseCut, RankPiece, admit_split_record};
use super::{TensorGroup, exchange, exchange_capacity, fail};
use crate::dense::{DenseEngine, DenseRankPlace, Gemma4Source};
use crate::driver::Card;
use crate::engine::{EngineError, EngineLimits};
use crate::weight_fill::Pulled;

type R<T> = Result<T, EngineError>;

/// **The attention layout of a Gemma 4 rank that caches every key head of the widest kind** (its query heads shared over
/// a replicated key head): the group's placement and composition answer `whole` (`shape-has-no-split-program`).
pub(crate) const GEMMA4_REPLICATED_LAYOUT: &str = "gemma4-key-heads-replicated";

/// **Rank `rank`'s heads of every layer of `facts` in a group of `ranks`**: the shared layered cut's
/// ([`layered_rank_heads`]), the one rule AMD's ranks and the host's seat count read. A rank of a pair cut in sequence
/// slices (ADR-0049 amendment of 2026-12-12, E2B's and the 12B's) attends every query head over every key head of its
/// slice ([`rank_slice`]).
///
/// **A group past a pair cut in sequence slices is refused by name**: this engine runs the pair's slices alone (its gather
/// by columns is a pair's).
///
/// # Errors
/// What [`layered_rank_heads`] refuses, by its words, and a group past a pair a layer of which is cut in sequence slices.
pub(crate) fn rank_heads(facts: &ShapeFacts, rank: usize, ranks: usize) -> R<Vec<AttentionShare>> {
    if ranks != 2 && tenta_tensor_parallel::residency::layered_slices(facts, ranks) > 1 {
        return Err(EngineError(
            tenta_tensor_parallel::residency::RankCutRefusal::SequenceSlices
                .reason()
                .into(),
        ));
    }
    layered_rank_heads(facts, rank, ranks).map_err(|refusal| EngineError(refusal.reason().into()))
}

/// **Rank `rank`'s sequence slice in a group of `ranks`** (ADR-0049 amendment of 2026-12-12, each kind by its own rule):
/// its grid place of every sliced layer ([`layered_rank_places`]), the query heads whose output it projects, and which
/// kinds are sliced; `None` for a group cut by key heads alone (the 31B's) and on one card. A kind the rule cuts by key
/// heads (the 12B's sliding layers) attends its own share, whose query heads must be the heads the slices fold for it.
///
/// # Errors
/// What [`layered_rank_places`] refuses, a group past a pair cut in sequence slices, sliced layers whose places differ
/// (the shared rule slices every layer of a group by one `s`), a kind whose layers are cut unlike one another, or a
/// key-head share that projects other heads than the slices'.
pub(crate) fn rank_slice(
    facts: &ShapeFacts,
    rank: usize,
    ranks: usize,
) -> R<Option<crate::dense::RankSlice>> {
    if tenta_tensor_parallel::residency::layered_slices(facts, ranks) < 2 {
        return Ok(None);
    }
    rank_heads(facts, rank, ranks)?;
    let places = layered_rank_places(facts, rank, ranks)
        .map_err(|refusal| EngineError(refusal.reason().into()))?;
    let word = |value: usize| u32::try_from(value).map_err(fail);
    let first = places
        .iter()
        .find(|place| place.sliced())
        .ok_or_else(|| EngineError("a Gemma 4 group cut in slices of no sliced layer".into()))?;
    // one word a kind (sliding, full): whether its layers are sliced, every layer of the kind alike
    let mut kinds: [Option<bool>; 2] = [None, None];
    for (layer, place) in places.iter().enumerate() {
        let sliding = facts
            .layer_kinds
            .is_some_and(|layout| layout.is_windowed(layer));
        let kind = &mut kinds[usize::from(!sliding)];
        if kind
            .replace(place.sliced())
            .is_some_and(|was| was != place.sliced())
        {
            return Err(EngineError(
                "a Gemma 4 group whose layers of one kind are cut unlike one another".into(),
            ));
        }
        if place.sliced()
            && (place.slice != first.slice
                || place.slices != first.slices
                || place.output != first.output)
        {
            return Err(EngineError(
                "a Gemma 4 group whose sliced layers are not all cut in one rank's sequence slice"
                    .into(),
            ));
        }
        if !place.sliced() && place.output != first.output {
            return Err(EngineError(
                "a Gemma 4 group whose key-head share projects other query heads than its slices fold".into(),
            ));
        }
    }
    Ok(Some(crate::dense::RankSlice {
        slice: word(first.slice)?,
        slices: word(first.slices)?,
        own_first: word(first.output.start)?,
        own_heads: word(first.output.len())?,
        kinds: [kinds[0].unwrap_or(true), kinds[1].unwrap_or(true)],
    }))
}

/// **The lanes every rank of a Gemma 4 group of `ranks` reads in tiles of the group's table block** (ADR-0049
/// amendment of 2026-12-12, each kind by its own rule; `tenta_pool_runtime::tiled_lanes` over the shared cut's places of
/// `model` and the pool rows of the model's shape `whole`, `layered_pool_shape`): a lane whose layers are cut by key heads
/// in a group cut in sequence slices (the 12B's sliding lanes); empty where no layer is sliced.
///
/// # Errors
/// What the shared rule refuses, or a shape that states no rows.
pub(crate) fn tiled_lanes_of(
    model: &ShardModel,
    whole: &tenta_core_types::ModelShape,
    ranks: usize,
) -> R<Vec<bool>> {
    if tenta_tensor_parallel::residency::layered_slices(&model.shape, ranks) < 2 {
        return Ok(Vec::new());
    }
    let refused = |refusal: tenta_tensor_parallel::residency::RankCutRefusal| {
        EngineError(refusal.reason().into())
    };
    let sliced: Vec<bool> = layered_rank_places(&model.shape, 0, ranks)
        .map_err(refused)?
        .iter()
        .map(tenta_tensor_parallel::partition::AttentionPlace::sliced)
        .collect();
    let rows = tenta_pool_runtime::KvRows::of(
        &tenta_tensor_parallel::residency::layered_pool_shape(whole, 0, ranks).map_err(refused)?,
    )
    .ok_or_else(|| EngineError("a Gemma 4 pool shape that states no key/value rows".into()))?;
    tenta_pool_runtime::tiled_lanes(&sliced, &rows, &rows.lanes())
        .map_err(|why| EngineError(why.into()))
}

/// **The `f32` elements a Gemma 4 group's exchange carries at most** under `limits` (`shape`, the whole model's engine
/// shape, and `block`, its Gemma 4 block): a partial row of the hidden width, or on a pair cut in `slices` sequence
/// slices a row of one rank's records of the other's heads at the widest head
/// (`paged_flash_split::slice_record_floats`), which its gather by columns moves.
pub(crate) fn gemma4_exchange_capacity(
    shape: &crate::engine::EngineShape,
    limits: &EngineLimits,
    block: &Gemma4Metadata,
    slices: usize,
) -> usize {
    let partials = exchange_capacity(shape, limits);
    if slices < 2 {
        return partials;
    }
    let widest = block
        .layers
        .iter()
        .map(|layer| layer.head_width)
        .max()
        .unwrap_or(0);
    let heads = block.query_heads as usize;
    let peer = heads - heads / slices;
    partials.max(
        limits.max_rows
            * peer
            * crate::emitter::kernels::paged_flash_split::slice_record_floats(widest) as usize,
    )
}

/// **The device bytes one rank's exchange of a Gemma 4 group allocates** ([`gemma4_exchange_capacity`]).
pub(crate) fn gemma4_exchange_bytes(
    shape: &crate::engine::EngineShape,
    limits: &EngineLimits,
    block: &Gemma4Metadata,
    (slices, ranks): (usize, usize),
) -> u64 {
    exchange::rank_bytes(
        gemma4_exchange_capacity(shape, limits, block, slices),
        ranks,
    )
}

/// **The block rank `rank` of `ranks` runs**: `whole`'s, its query heads and each layer's key heads its share's
/// ([`rank_heads`] over `model`'s facts), each layer's feed-forward its rows of the rule (`ShardModel::feed_forward_rows`).
/// Its pool is laid out by its own rows' lanes (`KvRows::lanes` of its shape, as AMD's `gemma4_rank_shape`), which may
/// group otherwise than the model's: the 12B's sliding rows halve over a pair and its full layers' one key head does not,
/// so a rank packs its full layers two a row of 1,024 and its rows into ten sliding lanes and one full lane of four, where
/// the model's are twenty and one of two. A lane's block holds the same elements either way (four rows of 1,024 or two of
/// 2,048), and the rank's seat pool cuts every seat's regions by the engine's own lanes.
///
/// # Errors
/// What [`rank_heads`] and the rule refuse, a model of another count of layers, or a block the metadata does not admit.
pub(crate) fn rank_block(
    whole: &Gemma4Metadata,
    model: &ShardModel,
    rank: usize,
    ranks: usize,
) -> R<Gemma4Metadata> {
    let heads = rank_heads(&model.shape, rank, ranks)?;
    if heads.len() != whole.layers.len() || model.layers.len() != whole.layers.len() {
        return Err(EngineError(format!(
            "a Gemma 4 block of {} layers cut by a model of {} and heads of {}",
            whole.layers.len(),
            model.layers.len(),
            heads.len()
        )));
    }
    let word = |value: usize| u32::try_from(value).map_err(fail);
    let mut block = whole.clone();
    // the most query heads a layer of the rank attends: a share's, or on a pair cut in sequence slices a sliced
    // kind's every head (the 12B's full layers, whose sliding layers attend their share's half)
    block.query_heads = word(
        heads
            .iter()
            .map(|share| share.query.len())
            .max()
            .unwrap_or(0),
    )?;
    for ((layer, share), shard) in block.layers.iter_mut().zip(&heads).zip(&model.layers) {
        layer.kv_heads = word(share.key.len())?;
        layer.feed_forward = word(
            model
                .feed_forward_rows(shard, rank, ranks)
                .map_err(|error| EngineError(format!("rank {rank} of {ranks}: {error}")))?
                .len(),
        )?;
    }
    let shape = block
        .model_shape()
        .map_err(|error| EngineError(format!("a Gemma 4 rank's block: {error}")))?;
    if tenta_pool_runtime::KvRows::of(&shape).is_none() {
        return Err(EngineError(
            "a Gemma 4 rank's shape that states no key/value rows".into(),
        ));
    }
    Ok(block)
}

/// **The lanes a Gemma 4 group of `ranks` lays every rank's pool out by** (the shared rule's pool shapes of the image's
/// metadata `whole`, `layered_pool_shape`: a rank's own shape, the one [`rank_block`] states, where the group is cut by
/// key heads alone, the model's own where it is cut in sequence slices), `KvLanes` of those rows: what a seat's regions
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
            // the pool shape's rows (the model's own where the group is cut in sequence slices, a lane cut by key heads
            // read in tiles of the group's table block)
            rank_heads(&model.shape, rank, ranks)?;
            let shape =
                tenta_tensor_parallel::residency::layered_pool_shape(&whole.shape, rank, ranks)
                    .map_err(|refusal| EngineError(refusal.reason().into()))?;
            tenta_pool_runtime::KvRows::of(&shape)
                .map(|rows| rows.lanes())
                .ok_or_else(|| {
                    EngineError("a Gemma 4 rank's shape that states no key/value rows".into())
                })
        })
        .collect::<R<Vec<_>>>()?;
    match lanes.split_first() {
        Some((first, rest)) if rest.iter().all(|other| other == first) => Ok(first.clone()),
        Some(_) => Err(EngineError(
            "a Gemma 4 group whose ranks lay their pools out by different lanes".into(),
        )),
        None => Err(EngineError("a Gemma 4 group of no rank".into())),
    }
}

/// **Rank `rank`'s cut of a Gemma 4 image**: the residency rule's pieces of every split record ([`DenseCut`] under the
/// layered cut) and the rank's metadata, its block [`rank_block`]'s and each split record the piece it holds.
pub(crate) struct Gemma4RankCut<'m> {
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

impl<'m> Gemma4RankCut<'m> {
    /// **Rank `rank` of `ranks`'s cut of `whole`** (a Gemma 4 image's resident metadata) by `model`, the residency rule's
    /// reading of its manifest.
    ///
    /// # Errors
    /// Metadata with no Gemma 4 block, what [`rank_block`] and [`DenseCut::of`] refuse, or a split record that is not a
    /// row-major matrix ([`admit_split_record`]).
    pub(crate) fn of(
        model: &'m ShardModel,
        whole: &ResidentMetadata,
        rank: usize,
        ranks: usize,
    ) -> R<Self> {
        let block = rank_block(
            whole.gemma4.as_ref().ok_or_else(|| {
                EngineError("a Gemma 4 image carries the Gemma 4 text block".into())
            })?,
            model,
            rank,
            ranks,
        )?;
        let cut = DenseCut::of(model, rank, ranks)?;
        let mut metadata = whole.clone();
        metadata.shape = block
            .model_shape()
            .map_err(|error| EngineError(format!("a Gemma 4 rank's block: {error}")))?;
        metadata.gemma4 = Some(block);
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

    /// **Whether the rank caches every key head of `whole`'s widest kind** (the layout [`GEMMA4_REPLICATED_LAYOUT`]):
    /// its block's widest key-head count the model's.
    pub(crate) fn replicates_key_heads(&self, whole: &Gemma4Metadata) -> bool {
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
            .ok_or_else(|| EngineError(format!("the Gemma 4 image has no `{name}`")))?;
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

/// **The residency rule's model of a Gemma 4 image's `metadata`**: the manifest its load would carry (no weight bytes,
/// a zero leaf a chunk of each source) read by `ShardModel::of_manifest` over the shape's facts.
///
/// # Errors
/// Metadata the manifest's construction or the rule refuses.
fn gemma4_model(metadata: &ResidentMetadata) -> R<ShardModel> {
    let profile = tenta_execution_artifact::resident_profiles()
        .map_err(fail)?
        .iter()
        .find(|profile| profile.name == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME)
        .ok_or_else(|| EngineError("no Gemma 4 resident profile".into()))?;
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
    let manifest =
        tenta_execution_artifact::gemma4_manifest(metadata, &[], profile, &binding, leaves)
            .map_err(fail)?;
    ShardModel::of_manifest(&manifest, &ShapeFacts::of_dense(&metadata.shape)).map_err(fail)
}

impl TensorGroup<DenseEngine> {
    /// **The group of a Gemma 4 image over `cards`** (rank `r` on `cards[r]`, 2 or 4 of them): `metadata` the image's,
    /// its spans read from `source`, cut by `model` (the rule's reading of its manifest). Each rank in turn is cut by
    /// [`Gemma4RankCut::of`], its engine cut by [`DenseEngine::cut_gemma4`] at its place in the group and filled from its
    /// pieces, then held to the rule's ranges; its loaded bytes are the rule's figure for it. The exchange carries the
    /// wire [`exchange::wire_for`] answers for `wanted` (`None`: the default). Every rank's pools hold E4M3 codes where
    /// `codes` (the plan's cache, ADR-0050 amendment of 2026-12-15), as one card's do.
    ///
    /// # Errors
    /// What [`Gemma4RankCut::of`] refuses (a layer the rule keeps whole, an unaligned share, other lanes, each by name),
    /// a rank that read another share than the rule's, or what the rank's engine refuses.
    pub(crate) fn from_gemma4(
        cards: &[Arc<Card>],
        metadata: &ResidentMetadata,
        source: &dyn Gemma4Source,
        model: &ShardModel,
        limits: EngineLimits,
        wanted: Option<exchange::ExchangeWire>,
        codes: bool,
    ) -> R<Self> {
        let block = metadata
            .gemma4
            .as_ref()
            .ok_or_else(|| EngineError("a Gemma 4 image carries the Gemma 4 text block".into()))?;
        let shape = crate::plugin::gemma4_engine_of(&metadata.shape, block)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        let ranks = cards.len();
        let wire = exchange::wire_for(ranks, wanted);
        let slices = tenta_tensor_parallel::residency::layered_slices(&model.shape, ranks);
        let exchanges = exchange::flag_group(
            cards,
            gemma4_exchange_capacity(&shape, &limits, block, slices),
            wire,
        )?;
        let mut built = Vec::with_capacity(ranks);
        for (rank, (card, exchange)) in cards.iter().zip(exchanges).enumerate() {
            let cut = Gemma4RankCut::of(model, metadata, rank, ranks)?;
            let place = DenseRankPlace {
                exchange: Box::new(exchange),
                whole_attention: None,
                rank,
                replicated_key_heads: cut.replicates_key_heads(block),
                slice: rank_slice(&model.shape, rank, ranks)?,
            };
            let mut held = Vec::new();
            let engine = DenseEngine::cut_gemma4(
                card,
                cut.metadata(),
                source,
                limits,
                (false, None),
                Some(place),
                // a rank computes its shard of the release's own matrices: no load-time copy
                0,
                (false, codes),
            )?
            .filled_with(&mut |name, _| {
                cut.pull(metadata, name, source, &mut held)
                    .map(Pulled::Bytes)
            })?;
            cut.hold_to_residency(metadata, &held)?;
            built.push((engine, cut.rank_weight_bytes()?));
        }
        Ok(Self::of(shape, built, wire))
    }

    /// **The group of a Gemma 4 image over `cards`** ([`Self::from_gemma4`]), the rule's model read off the manifest the
    /// image's load would carry.
    ///
    /// # Errors
    /// Metadata the rule cannot read, or what [`Self::from_gemma4`] refuses.
    pub fn from_gemma4_image(
        cards: &[Arc<Card>],
        metadata: &ResidentMetadata,
        source: &dyn Gemma4Source,
        limits: EngineLimits,
        wanted: Option<exchange::ExchangeWire>,
        codes: bool,
    ) -> R<Self> {
        let model = gemma4_model(metadata)?;
        Self::from_gemma4(cards, metadata, source, &model, limits, wanted, codes)
    }
}

#[cfg(test)]
#[path = "gemma4_group_tests.rs"]
pub(crate) mod tests;
