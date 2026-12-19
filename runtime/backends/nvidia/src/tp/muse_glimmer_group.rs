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
//! all-reduced at the exchange (`DenseEngine::muse_glimmer_group_sum`). Four cards (the grid of two key-head groups by
//! two sequence slices) are refused by name until the program folds its slices.

use std::sync::Arc;

use tenta_execution_artifact::{MuseGlimmerMetadata, ResidentMetadata};
use tenta_tensor_parallel::residency::ShardModel;

use super::layered_group::LayeredRankCut;
use super::{TensorGroup, exchange, exchange_capacity};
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
) -> R<usize> {
    let partials = exchange_capacity(shape, limits);
    let share = MuseGlimmerShare::of(block, ranks, 0)?;
    if !share.attention.sliced() {
        return Ok(partials);
    }
    let peer = (share.query_heads() - share.projected_heads()) as usize;
    let record =
        crate::emitter::kernels::paged_flash_split::slice_record_floats(block.head_width) as usize;
    Ok(partials.max(limits.max_rows * peer * record))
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
) -> R<u64> {
    Ok(exchange::rank_bytes(
        muse_glimmer_exchange_capacity(shape, limits, block, ranks)?,
        ranks,
    ))
}

impl TensorGroup<DenseEngine> {
    /// **The group of a Muse Glimmer image over `cards`** (rank `r` on `cards[r]`, two of them): `metadata` the image's,
    /// its spans read from `source`, cut by `model` (the rule's reading of its manifest,
    /// `tp::layered_group::layered_model`). Each rank in turn is cut by [`LayeredRankCut::of`], its engine cut by
    /// [`DenseEngine::cut_muse_glimmer`] at its place in the group and filled from its pieces, then held to the rule's
    /// ranges; its loaded bytes are the rule's figure for it. The exchange carries the wire [`exchange::wire_for`]
    /// answers for `wanted` (`None`: the default) and a partial row of the hidden width at the pass's rows.
    ///
    /// # Errors
    /// A group of other than two cards, what [`LayeredRankCut::of`] refuses, a rank that read another share than the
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
        if tenta_tensor_parallel::residency::layered_slices(&model.shape, ranks) > 1 {
            return Err(EngineError(
                crate::dense::muse_glimmer::MUSE_GLIMMER_SLICES_REFUSED.into(),
            ));
        }
        let shape = crate::plugin::muse_glimmer_engine_of(&metadata.shape, block)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        let wire = exchange::wire_for(ranks, wanted);
        let exchanges = exchange::flag_group(
            cards,
            muse_glimmer_exchange_capacity(&shape, &limits, block, ranks)?,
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
