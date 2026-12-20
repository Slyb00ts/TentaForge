// =============================================================================
// File: muse_glimmer_group.rs
// Description: A tensor group of Muse Glimmer's program on the dense engine (`TensorGroup<DenseEngine>` over Muse
//              Glimmer ranks): each rank's pieces by the residency rule's layered cut (`LayeredRankCut`), its engine cut
//              by `DenseEngine::cut_muse_glimmer` at its place in the group and filled from its pieces of the image, held
//              to the rule's ranges.
// Example: let group = TensorGroup::<DenseEngine>::from_muse_glimmer(&cards, &metadata, &source, &model, limits, None)?;
// =============================================================================

//! **What a rank computes** (ADR-0049 amendment of 2026-12-19). On two cards the two key heads are split: rank `r`
//! projects, caches and attends key head `r` and its sixteen query heads, projects the output of their 2,048 columns
//! and gates them by its own 2,048 gate rows, and holds 39 of the feed-forward's 78 units. Every rank holds the word
//! table, every norm and the head whole and computes the logits. The output and down products are row-parallel: each
//! rank quantises its own columns of the row (one INT8 scale over its slice, decision 3) and its partial sums are
//! all-reduced at the exchange (`DenseEngine::muse_glimmer_group_sum`). Sliced ranks gather their peer's records within adjacent
//! pairs and fold only the heads they project.

use std::sync::Arc;

use tenta_execution_artifact::{MuseGlimmerMetadata, ResidentMetadata};
use tenta_tensor_parallel::residency::ShardModel;

use super::exchange::admit_ranks;
use super::layered_group::LayeredRankCut;
use super::{TensorGroup, exchange};
use crate::dense::muse_glimmer::MuseGlimmerShare;
use crate::dense::{DenseEngine, DenseRankPlace, Gemma4Source};
use crate::driver::Card;
use crate::engine::{EngineError, EngineLimits};
use crate::weight_fill::Pulled;

type R<T> = Result<T, EngineError>;

/// **The elements one rank's exchange of a Muse Glimmer group carries**: a partial row of the hidden width at the
/// pass's rows ([`exchange_capacity`]), and on the grid of four a row's records of the heads its pair peer projects
/// (`paged_flash_split::slice_record_floats`), which the pair's gather by columns moves.
///
/// # Errors
/// A rank the shared partition refuses.
pub(crate) fn muse_glimmer_exchange_capacity(
    shape: &crate::engine::EngineShape,
    limits: &EngineLimits,
    block: &MuseGlimmerMetadata,
    ranks: usize,
    model: &ShardModel,
) -> R<usize> {
    admit_ranks(ranks)?;
    let shares = (0..ranks)
        .map(|rank| {
            let share = MuseGlimmerShare::of(block, ranks, rank)?;
            let places =
                tenta_tensor_parallel::residency::layered_rank_places(&model.shape, rank, ranks)
                    .map_err(|why| EngineError(why.reason().into()))?;
            if places.is_empty() || places.iter().any(|place| *place != share.attention) {
                return Err(EngineError(format!(
                    "rank {rank} has inconsistent Muse Glimmer layer partitions"
                )));
            }
            Ok(share)
        })
        .collect::<R<Vec<_>>>()?;
    let record = crate::emitter::kernels::paged_flash_split::slice_record_floats(block.head_width);
    let columns = gather_width(&shares, record)?;
    // A draft may reduce more rows than a deliberately small prompt chunk.
    use tenta_pool_runtime::draft_contexts::{DRAFT_BLOCK, DRAFT_REQUESTS};
    let capacity = limits
        .max_rows
        .max(DRAFT_BLOCK * DRAFT_REQUESTS)
        .checked_mul(columns.max(shape.hidden as usize))
        .ok_or("the Muse Glimmer exchange exceeds the address space")?;
    let (_, stride) = exchange::dimensions(capacity, ranks, exchange::variant(ranks))?;
    if limits.max_rows * columns > stride as usize {
        return Err(EngineError(
            "the slice records exceed the exchange stride".into(),
        ));
    }
    Ok(capacity)
}

/// The widest peer row in floats. The exchange moves equal packed fields between
/// adjacent peers and every rank participates in the same epoch.
fn gather_width(shares: &[MuseGlimmerShare], record: u32) -> R<usize> {
    let ranks = shares.len();
    admit_ranks(ranks)?;
    let mut width = 0;
    for (rank, share) in shares.iter().enumerate() {
        let place = &share.attention;
        let output = place.output.len() * share.head_width as usize;
        if place.key.is_empty()
            || output == 0
            || !output.is_multiple_of(256)
            || share.feed_forward.is_empty()
            || !share.feed_forward.len().is_multiple_of(256)
        {
            return Err(EngineError(format!(
                "rank {rank} needs nonempty heads and whole Q4_K runs"
            )));
        }
        if !place.sliced() {
            if shares[0].attention.sliced() {
                return Err(EngineError("a slice gather needs every rank".into()));
            }
            continue;
        }
        let first = rank & !1;
        if !shares[0].attention.sliced()
            || place.slices != 2
            || place.group != (first..first + 2)
            || place.slice != rank - first
            || exchange::variant(ranks) != exchange::Variant::Push
        {
            return Err(EngineError(format!(
                "rank {rank} of {ranks} has {} sequence slices per key-head group: column gather requires adjacent pairs on a pushing exchange",
                place.slices
            )));
        }
        let left = &shares[first].attention;
        let right = &shares[first + 1].attention;
        if shares[first].head_width != shares[first + 1].head_width
            || left.key != right.key
            || left.query != right.query
            || left.output.start != left.query.start
            || left.output.end != right.output.start
            || right.output.end != right.query.end
            || left.output.len() != right.output.len()
        {
            return Err(EngineError(format!(
                "slice group {first} needs equal complementary output spans"
            )));
        }
        let words = place.output.len() * record as usize;
        if words == 0 || !words.is_multiple_of(4) || words > u32::MAX as usize / 4 {
            return Err(EngineError(
                "slice records require whole 16-byte columns and 32-bit pitches".into(),
            ));
        }
        width = width.max(words);
    }
    Ok(width)
}

/// **The device bytes one rank's exchange of a Muse Glimmer group allocates** ([`muse_glimmer_exchange_capacity`]), as
/// [`TensorGroup::from_muse_glimmer`] cuts it.
///
/// # Errors
/// A rank the shared partition refuses.
pub(crate) fn muse_glimmer_exchange_bytes(
    shape: &crate::engine::EngineShape,
    limits: &EngineLimits,
    block: &MuseGlimmerMetadata,
    ranks: usize,
    model: &ShardModel,
) -> R<u64> {
    Ok(exchange::rank_bytes(
        muse_glimmer_exchange_capacity(shape, limits, block, ranks, model)?,
        ranks,
    ))
}

impl TensorGroup<DenseEngine> {
    /// **The group of a Muse Glimmer image over `cards`** (rank `r` on `cards[r]`): `metadata` the image's,
    /// its spans read from `source`, cut by `model` (the rule's reading of its manifest,
    /// `tp::layered_group::layered_model`). Each rank in turn is cut by [`LayeredRankCut::of`], its engine cut by
    /// [`DenseEngine::cut_muse_glimmer`] at its place in the group and filled from its pieces, then held to the rule's
    /// ranges; its loaded bytes are the rule's figure for it. The exchange carries the wire [`exchange::wire_for`]
    /// answers for `wanted` (`None`: the default) and a partial row of the hidden width at the pass's rows.
    ///
    /// # Errors
    /// An unsupported exchange or slice geometry, what [`LayeredRankCut::of`] refuses, a rank that read another share than the
    /// rule's, or what the rank's engine refuses.
    pub(crate) fn from_muse_glimmer(
        cards: &[Arc<Card>],
        metadata: &ResidentMetadata,
        source: &dyn Gemma4Source,
        model: &ShardModel,
        limits: EngineLimits,
        wanted: Option<exchange::ExchangeWire>,
    ) -> R<Self> {
        let block = metadata.muse_glimmer.as_ref().ok_or_else(|| {
            EngineError("a Muse Glimmer image carries the Muse Glimmer text block".into())
        })?;
        let ranks = cards.len();
        let shape = crate::plugin::muse_glimmer_engine_of(&metadata.shape, block)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        let wire = exchange::wire_for(ranks, wanted);
        let exchanges = exchange::flag_group(
            cards,
            muse_glimmer_exchange_capacity(&shape, &limits, block, ranks, model)?,
            wire,
        )?;
        let mut built = Vec::with_capacity(ranks);
        for (rank, (card, exchange)) in cards.iter().zip(exchanges).enumerate() {
            let cut = LayeredRankCut::of(model, metadata, rank, ranks)?;
            let place = DenseRankPlace {
                exchange: Box::new(exchange),
                whole_attention: None,
                rank,
                replicated_key_heads: false,
                // the grid's sequence slice, the share's own (none on a pair)
                slice: MuseGlimmerShare::of(block, ranks, rank)?.rank_slice(),
            };
            let mut held = Vec::new();
            let engine = DenseEngine::cut_muse_glimmer(
                card,
                cut.metadata(),
                limits,
                (false, None),
                Some(place),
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
}

#[test]
fn gather_follows_the_partition_and_the_exchange() {
    let mut block = tenta_execution_artifact::muse_glimmer_30b_block();
    block.kv_heads = 4;
    let shares = |ranks| {
        (0..ranks)
            .map(|rank| MuseGlimmerShare::of(&block, ranks, rank).unwrap())
            .collect::<Vec<_>>()
    };
    // Four key heads divide directly, then form four independent adjacent pairs.
    assert_eq!(gather_width(&shares(4), 132).unwrap(), 0);
    let mut grid = shares(8);
    assert_eq!(gather_width(&grid, 132).unwrap(), 4 * 132);
    for pair in grid.as_chunks::<2>().0 {
        let local = |share: &MuseGlimmerShare| {
            let slice = share.rank_slice().unwrap();
            let end = slice.own_first + slice.own_heads;
            assert!(end <= share.query_heads());
            slice.own_first..end
        };
        let covered = local(&pair[0]).chain(local(&pair[1]));
        assert!(covered.eq(0..pair[0].query_heads()));
    }
    grid[3].attention.group = 1..3;
    assert!(gather_width(&grid, 132).is_err());
    let mut grid = shares(8);
    grid[1].attention.output.start -= 2;
    grid[0].attention.output.end -= 2;
    assert!(gather_width(&grid, 132).is_err());
    let mut grid = shares(8);
    grid[0].attention.output.end = 0;
    assert!(gather_width(&grid, 132).is_err());
    assert!(gather_width(&shares(8)[..6], 132).is_err());
    block.query_heads = 16;
    let narrow = (0..8)
        .map(|rank| MuseGlimmerShare::of(&block, 8, rank).unwrap())
        .collect::<Vec<_>>();
    assert!(gather_width(&narrow, 131).is_err());
}

/// **The 30B's resident metadata** as Meta's file would give it (every source back to back from offset 64, a hash a
/// source), for the host tests of the group's cut and placement.
#[cfg(test)]
pub(crate) fn metadata_30b() -> ResidentMetadata {
    let block = tenta_execution_artifact::muse_glimmer_30b_block();
    let hash = |name: &str, byte: u8| {
        tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new(name, 1).expect("a schema"),
            [byte; 32],
        )
    };
    let mut at = 64_u64;
    let spans = tenta_execution_artifact::muse_glimmer_source_names(&block)
        .into_iter()
        .map(|name| {
            let (dimensions, encoding) =
                tenta_execution_artifact::muse_glimmer_source_tensor(&block, &name)
                    .expect("a name");
            let (.., length) =
                tenta_execution_artifact::muse_glimmer_destination(&dimensions, encoding)
                    .expect("kept");
            let span = tenta_execution_artifact::MuseGlimmerSourceSpan {
                name,
                offset: at,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", 1),
            };
            at += length;
            span
        })
        .collect::<Vec<_>>();
    tenta_execution_artifact::muse_glimmer_resident_metadata(
        block,
        hash("model-snapshot", 2),
        &hash("gguf-artifact", 3),
        &spans,
    )
    .expect("the 30B's metadata")
}
