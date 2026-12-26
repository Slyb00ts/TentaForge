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
//! reduced at the exchange. Eligible sliced INT8 prompts distribute whole residual rows, gather the
//! quantized rows, and restore FP32 before every tap and at the final layer (ADR-0049, 20 December).
//! Sliced ranks gather their peer's records within adjacent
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
            tenta_core_types::SchemaId::of_source(name).expect("a schema"),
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

#[cfg(test)]
fn fresh_row_group(seats: usize) -> Option<(TensorGroup<DenseEngine>, usize)> {
    let ordinals = super::tests::cards_or_skip(4)?;
    let driver = crate::driver::Driver::load().unwrap();
    let cards = ordinals
        .iter()
        .take(4)
        .map(|&i| driver.open(i).unwrap())
        .collect::<Vec<_>>();
    let image = crate::muse_image::Image::read();
    let model = super::layered_group::layered_model(&image.metadata).unwrap();
    let lanes = tenta_pool_runtime::KvRows::of(&image.metadata.shape)
        .unwrap()
        .lanes()
        .lanes()
        .len();
    let limits = EngineLimits {
        seats,
        max_blocks: 8,
        pool_blocks: seats * 8 * lanes,
        max_rows: 128,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut group = TensorGroup::<DenseEngine>::from_muse_glimmer(
        &cards,
        &image.metadata,
        &(image.weights.as_slice(), image.constants.as_slice()),
        &model,
        limits,
        None,
    )
    .unwrap();
    for rank in group.ranks_mut() {
        rank.keep_logits_for(128).unwrap();
    }
    for region in 0..seats * lanes {
        let blocks = (0..8).map(|i| (region * 8 + i) as u32).collect::<Vec<_>>();
        group.set_table_row(region, &blocks).unwrap();
    }
    let vocabulary = crate::plugin::muse_glimmer_engine_of(
        &image.metadata.shape,
        image.metadata.muse_glimmer.as_ref().unwrap(),
    )
    .unwrap()
    .vocabulary as usize;
    Some((group, vocabulary))
}

/// Whole residual rows must leave the same raw logits across chunk and
/// ownership changes. Count exchange epochs to catch a silently inactive path.
#[test]
#[ignore = "opens four CUDA cards and reads Meta's Muse Glimmer Q4_K file"]
fn muse_row_owners_restore_and_fence() {
    use crate::engine::{SpeculativeRun, StepRow};
    use tenta_schedule::shared_kv::RowsRead;
    let Some((mut group, _)) = fresh_row_group(8) else {
        return;
    };
    let epoch = |g: &TensorGroup<DenseEngine>| g.ranks[0].exchange_record().unwrap().unwrap().epoch;
    let rows = |slot, start, width| {
        (start..start + width)
            .map(|position| StepRow {
                slot,
                position,
                token: 13 + position * 151,
            })
            .collect::<Vec<_>>()
    };
    let bits = |g: &TensorGroup<DenseEngine>, i| {
        g.logits(i)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let all: Arc<[StepRow]> = rows(0, 0, 128).into();
    let before = epoch(&group);
    group
        .prompt_together(128, 128, move |r| {
            r.step_reading(&all, 128, RowsRead::Every)
        })
        .unwrap();
    assert_eq!(epoch(&group) - before, 52 * 3);
    let expected = (0..128).map(|i| bits(&group, i)).collect::<Vec<_>>();
    for rank in group.ranks_mut() {
        rank.set_muse_token_prompts(true);
    }
    let mut first = 0;
    for width in [31, 36, 33, 28] {
        let batch: Arc<[StepRow]> = rows(1, first, width).into();
        let n = width as usize;
        let before = epoch(&group);
        group
            .prompt_together(n, n, move |r| r.step_reading(&batch, n, RowsRead::Every))
            .unwrap();
        assert_eq!(
            epoch(&group) - before,
            if width % 4 == 0 { 52 * 7 + 1 } else { 52 * 3 }
        );
        for i in 0..n {
            assert_eq!(bits(&group, i), expected[first as usize + i]);
        }
        group.step_prompt(&rows(2, first, width), n, false).unwrap();
        assert_eq!(bits(&group, n - 1), expected[(first + width - 1) as usize]);
        first += width;
    }
    group.step_prompt(&rows(3, 0, 36), 36, true).unwrap();
    group.step_prompt(&rows(3, 36, 1), 1, false).unwrap();
    assert_eq!(bits(&group, 0), expected[36]);
    let runs = (4..8)
        .map(|slot| SpeculativeRun {
            slot,
            first: 0,
            tokens: rows(slot, 0, 8).iter().map(|r| r.token).collect(),
        })
        .collect::<Vec<_>>();
    let before = epoch(&group);
    group.verify_step(&runs).unwrap();
    assert_eq!(epoch(&group) - before, 52 * 3);
    let batch: Arc<[StepRow]> = (4..8)
        .flat_map(|slot| rows(slot, 0, 8))
        .collect::<Vec<_>>()
        .into();
    let before = epoch(&group);
    group
        .prompt_together(32, 8, move |r| r.step_verify_runs(&batch, 8))
        .unwrap();
    assert_eq!(epoch(&group) - before, 52 * 3);
    for i in 0..32 {
        assert_eq!(bits(&group, i), expected[i % 8]);
    }
    assert!(
        group
            .prompt_together(32, 32, |_| Err::<(), _>(EngineError("before".into())))
            .is_err()
    );
    assert!(group.fenced().is_none());
    for rank in group.ranks_mut() {
        rank.fail_next_pass_before_launch();
    }
    assert!(group.step_prompt(&rows(0, 0, 32), 32, false).is_err());
    assert!(
        group
            .ranks_mut()
            .iter()
            .all(|rank| !rank.pass_failure_pending())
    );
    assert!(group.fenced().is_some());
    assert!(group.step_prompt(&rows(0, 0, 32), 32, false).is_err());
}

/// Stop one owner between the first scatter and its code gather. Peers must
/// leave that collective and the independent seat must lose the group too.
#[test]
#[ignore = "opens four CUDA cards and reads Meta's Muse Glimmer Q4_K file"]
fn muse_row_owner_stops_during_the_code_gather() {
    use super::GroupRank;
    use std::time::{Duration, Instant};
    let Some((mut group, _)) = fresh_row_group(8) else {
        return;
    };
    for rank in group.ranks_mut() {
        rank.set_muse_token_prompts(true);
    }
    let rows = |slot, first| {
        (first..first + 36)
            .map(|position| crate::engine::StepRow {
                slot,
                position,
                token: 13 + position * 151,
            })
            .collect::<Vec<_>>()
    };
    let records = |g: &TensorGroup<DenseEngine>| {
        g.ranks
            .iter()
            .map(|rank| rank.exchange_record().unwrap().unwrap())
            .collect::<Vec<_>>()
    };
    let before = records(&group);
    group.step_prompt(&rows(1, 0), 36, false).unwrap();
    let healthy = records(&group);
    for (a, b) in before.iter().zip(&healthy) {
        assert_eq!(b.epoch - a.epoch, 52 * 7 + 1);
        assert!(!b.stopped());
    }
    assert!(!group.ranks[0].replace_codes_fault(true));
    let started = Instant::now();
    group.step_prompt(&rows(0, 0), 36, false).unwrap_err();
    assert!(
        !group.ranks[0].replace_codes_fault(false),
        "the owner reached the code gather"
    );
    for rank in &group.ranks {
        rank.drain().unwrap();
    }
    let stopped = records(&group);
    let elapsed = started.elapsed();
    eprintln!(
        "healthy={healthy:?} stopped={stopped:?} elapsed={elapsed:?} fence={:?}",
        group.fenced()
    );
    assert!(
        elapsed < Duration::from_nanos(super::exchange::wait_budget()) + Duration::from_secs(10)
    );
    assert!(stopped[0].epoch > healthy[0].epoch);
    // A timed-out kernel need not advance the last completed epoch.
    // The stop word names the actual wait inside the new gather.
    assert!(stopped.iter().enumerate().skip(1).any(|(rank, record)| {
        record.timed_out()
            && record
                .describe(rank)
                .is_some_and(|why| why.contains("the gathering step"))
    }));
    assert!(group.fenced().is_some());
    assert!(group.reset_slot(1).is_err());
    assert!(group.step_prompt(&rows(1, 36), 36, false).is_err());
    assert!(
        records(&group)
            .iter()
            .zip(stopped)
            .all(|(a, b)| a.epoch == b.epoch)
    );
}

/// Two independent sets of 32 seats, one after replicated prefill and one
/// after owned prefill. The submitted decode has enough rows for ownership
/// but must use the ordinary replicated exchanges and match every logit.
#[test]
#[ignore = "opens four CUDA cards and reads Meta's Muse Glimmer Q4_K file"]
fn aligned_decode_after_owned_prompt_stays_replicated() {
    use crate::engine::StepRow;
    let Some((mut group, vocabulary)) = fresh_row_group(64) else {
        return;
    };
    let epoch = |g: &TensorGroup<DenseEngine>| g.ranks[0].exchange_record().unwrap().unwrap().epoch;
    let mut run = |first: u32, enabled| {
        for rank in group.ranks_mut() {
            rank.set_muse_token_prompts(enabled);
            assert!(rank.take_muse_witness().is_empty());
        }
        let row = |seat: u32, position: u32| StepRow {
            slot: first + seat,
            position,
            token: 13 + 37 * seat + 151 * position,
        };
        let prompt = (0..32)
            .flat_map(|seat| (0..4).map(move |pos| row(seat, pos)))
            .collect::<Vec<_>>();
        let before = epoch(&group);
        group.step_prompt(&prompt, 4, false).unwrap();
        assert_eq!(
            epoch(&group) - before,
            if enabled { 52 * 7 + 1 } else { 52 * 3 }
        );
        for rank in group.ranks_mut() {
            let witness = rank.take_muse_witness();
            assert_eq!(witness.len(), 1);
            assert_eq!(witness[0].1, enabled);
        }
        let decode = (0..32).map(|seat| row(seat, 4)).collect::<Vec<_>>();
        // Only the last row of each four-token prompt exposes logits.
        assert!(vocabulary > 0);
        assert_eq!(group.logits(3).unwrap().len(), vocabulary);
        let mut logits = vec![vec![0.0; vocabulary]; 32];
        let before = epoch(&group);
        let flight = group.step_submit(&decode).unwrap();
        let mut slices = logits.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
        group.step_collect(&flight, &mut slices, 1).unwrap();
        assert_eq!(epoch(&group) - before, 52 * 3);
        for rank in group.ranks_mut() {
            let witness = rank.take_muse_witness();
            assert_eq!(witness.len(), 1);
            assert!(!witness[0].1);
        }
        logits
    };
    let reference = run(0, false);
    let actual = run(32, true);
    for (seat, (a, b)) in reference.iter().zip(&actual).enumerate() {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "seat {seat}"
        );
    }
}
