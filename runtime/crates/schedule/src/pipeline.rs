// =============================================================================
// File: pipeline.rs
// Description: The order a span of layer stages runs one prompt's consecutive passes in, overlapped (pipeline
//              parallelism, as llama.cpp's `-sm layer` and vLLM's `--pipeline-parallel-size` run a prompt): stage `s`
//              works on pass `p` while stage `s + 1` works on pass `p - 1`, each stage running its passes in prompt
//              order, a hand-off ring of `depth` slots between two stages.
// Example: for cell in wavefront(passes, stages, depth)? { enqueue(cell.stage, cell.pass, cell.slot, cell.waits) }
// =============================================================================

//! **Rules, not the device.** A backend that runs a model as a span of layer stages (group 23) and is handed one seat's
//! consecutive prompt passes in one word (group 48's chunk run) asks [`wavefront`] for the order to enqueue them in and
//! what each stage's pass waits for; it keeps its own streams, events and buffers.
//!
//! **Bits.** Every stage runs its own passes in prompt order on one queue, so at every layer pass `p` reads the cache
//! and the recurrent state pass `p - 1` left, as the stages run one after another: a pass's rows are its own, only the
//! order across stages overlaps. The order a stage's passes run in is the same for any depth and any stage count.

use std::io;

/// **One stage's pass in a [`wavefront`]**: stage `stage` runs pass `pass`, reading its rows from the hand-off slot
/// `slot` the stage before wrote (stage zero reads the embedded rows) and writing its own rows into the next stage's
/// slot `slot` (the last stage writes the logits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveCell {
    /// The stage, counted from the one that holds the first layer.
    pub stage: usize,
    /// The pass, counted from the run's first.
    pub pass: usize,
    /// The hand-off slot the pass reads in its stage and writes in the next: `pass % depth`.
    pub slot: usize,
    /// The stage-before's run of the same pass, whose rows this one reads (`None` on stage zero).
    pub after: Option<(usize, usize)>,
    /// The next stage's run of the pass `depth` before, which must have read slot `slot` before this one writes it
    /// (`None` on the last stage and for the first `depth` passes).
    pub slot_free: Option<(usize, usize)>,
}

impl WaveCell {
    /// Pass `pass` of stage `stage` among `stages`, with `depth` hand-off slots between two stages.
    #[must_use]
    pub fn of(stage: usize, pass: usize, stages: usize, depth: usize) -> Self {
        Self {
            stage,
            pass,
            slot: pass % depth,
            after: stage.checked_sub(1).map(|before| (before, pass)),
            slot_free: (stage + 1 < stages)
                .then(|| pass.checked_sub(depth).map(|earlier| (stage + 1, earlier)))
                .flatten(),
        }
    }
}

/// **The order to enqueue `passes` consecutive passes of one prompt over `stages` layer stages with `depth` hand-off
/// slots between two stages**: tick by tick, every stage `s` whose pass `t - s` exists, the last stage first (a backend
/// whose host writes of a stage's pass wait for that stage's card has fed every later stage by then); each cell names the
/// run it reads after and the run that frees its slot.
///
/// A stage's passes come in prompt order; a pass comes after its run on the stage before; a slot is written again only
/// once the next stage has read it. A backend that enqueues each stage from a thread of its own (NVIDIA's span: one
/// pass is more launches than the driver's queue holds, so one thread would wait at every stage's launches) walks its
/// stage's cells in this order and waits, on the host, for the runs `after` and `slot_free` name to be enqueued. With `depth >= stages` no stage waits on a slot in steady state; a smaller depth
/// is a smaller ring at the cost of stalls.
///
/// # Errors
/// No stage, or no slot.
pub fn wavefront(passes: usize, stages: usize, depth: usize) -> io::Result<Vec<WaveCell>> {
    if stages == 0 || depth == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a wavefront of {stages} stages and {depth} hand-off slots"),
        ));
    }
    let mut cells = Vec::with_capacity(passes.saturating_mul(stages));
    if passes == 0 {
        return Ok(cells);
    }
    for tick in 0..passes + stages - 1 {
        // the later stages first: a stage's host writes wait for its own card, so the stages after it are already fed
        for stage in (0..stages).rev() {
            let Some(pass) = tick.checked_sub(stage).filter(|pass| *pass < passes) else {
                continue;
            };
            cells.push(WaveCell::of(stage, pass, stages, depth));
        }
    }
    Ok(cells)
}

/// **The share of a wavefront's stage time its stages stand idle**: `(stages - 1) / (passes + stages - 1)` of equal
/// passes, the fill and the drain. Zero for one stage or no pass.
#[must_use]
pub fn idle_share(passes: usize, stages: usize) -> f64 {
    if passes == 0 || stages <= 1 {
        return 0.0;
    }
    (stages - 1) as f64 / (passes + stages - 1) as f64
}

/// **The split of a span's layers whose slowest stage costs least** (the coordinator's order of 2026-12-16, prefill
/// first): `costs` holds one figure a layer in the model's order, a stage costs its layers' figures plus `extra(stage)`
/// (what a stage pays beside its layers: the first stage's embedding and upload), and only splits whose every stage
/// `fits(stage, from, to)` (the caller's room rule) are weighed. Answers each stage's end, the last the layer count;
/// among splits of an equal slowest stage the earlier boundary is kept. `None` where no split fits, or for fewer layers
/// than stages or no stage.
///
/// A wavefront runs at its slowest stage's pace (every stage waits for the one before it, [`wavefront`]), so a run of
/// `p` passes over `s` stages takes about `(p + s - 1)` times the slowest stage's pass: the least slowest stage is the
/// shortest prompt.
pub fn balanced_ends(
    costs: &[u64],
    stages: usize,
    extra: impl Fn(usize) -> u64,
    fits: impl Fn(usize, usize, usize) -> bool,
) -> Option<Vec<usize>> {
    let count = costs.len();
    if stages == 0 || count < stages {
        return None;
    }
    let mut prefix = Vec::with_capacity(count + 1);
    prefix.push(0_u64);
    for cost in costs {
        let last = prefix.last().copied().unwrap_or(0);
        prefix.push(last.saturating_add(*cost));
    }
    let stage_cost = |stage: usize, from: usize, to: usize| -> u64 {
        let layers =
            prefix.get(to).copied().unwrap_or(u64::MAX) - prefix.get(from).copied().unwrap_or(0);
        layers.saturating_add(extra(stage))
    };
    // best[s][e]: the least slowest stage of stages 0..=s covering layers 0..e, and where stage s began
    let mut best: Vec<Vec<Option<(u64, usize)>>> = vec![vec![None; count + 1]; stages];
    for stage in 0..stages {
        let latest = count - (stages - 1 - stage);
        for end in stage + 1..=latest {
            let chosen = if stage == 0 {
                fits(0, 0, end).then(|| (stage_cost(0, 0, end), 0))
            } else {
                let mut chosen: Option<(u64, usize)> = None;
                for start in stage..end {
                    let Some((before, _)) = best
                        .get(stage - 1)
                        .and_then(|row| row.get(start))
                        .copied()
                        .flatten()
                    else {
                        continue;
                    };
                    if !fits(stage, start, end) {
                        continue;
                    }
                    let slowest = before.max(stage_cost(stage, start, end));
                    if chosen.is_none_or(|(held, _)| slowest < held) {
                        chosen = Some((slowest, start));
                    }
                }
                chosen
            };
            if let Some(slot) = best.get_mut(stage).and_then(|row| row.get_mut(end)) {
                *slot = chosen;
            }
        }
    }
    best.get(stages - 1)?.get(count).copied().flatten()?;
    let mut ends = vec![0_usize; stages];
    let mut end = count;
    for stage in (0..stages).rev() {
        *ends.get_mut(stage)? = end;
        let (_, start) = best.get(stage)?.get(end).copied().flatten()?;
        end = start;
    }
    Some(ends)
}

/// **The slowest stage's cost of the split `ends`** ([`balanced_ends`]'s measure), `None` for ends that are not a split
/// of `costs`.
pub fn slowest_stage(costs: &[u64], ends: &[usize], extra: impl Fn(usize) -> u64) -> Option<u64> {
    let mut start = 0_usize;
    let mut slowest = 0_u64;
    for (stage, end) in ends.iter().enumerate() {
        let layers = costs.get(start..*end).filter(|layers| !layers.is_empty())?;
        let cost = layers
            .iter()
            .fold(extra(stage), |sum, cost| sum.saturating_add(*cost));
        slowest = slowest.max(cost);
        start = *end;
    }
    (start == costs.len()).then_some(slowest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The least slowest stage among the splits that fit**: a first stage that pays an embedding beside its layers
    /// takes fewer of them; a room rule that refuses a stage's range moves the boundary; the split brute force finds is
    /// as slow; none where nothing fits.
    ///
    /// **Mutation caught:** the extra left out (an even split), `fits` not asked, the maximum taken as a sum, or the
    /// earlier boundary lost on a tie.
    #[test]
    fn the_balanced_split_has_the_least_slowest_stage_among_those_that_fit() {
        let costs = [10_u64; 8];
        let even = balanced_ends(&costs, 2, |_| 0, |_, _, _| true).expect("a split");
        assert_eq!(even, [4, 8]);
        let paid = balanced_ends(
            &costs,
            2,
            |stage| if stage == 0 { 20 } else { 0 },
            |_, _, _| true,
        )
        .expect("a split");
        assert_eq!(paid, [3, 8]);
        assert_eq!(
            slowest_stage(&costs, &paid, |stage| if stage == 0 { 20 } else { 0 }),
            Some(50)
        );
        // the second stage holds at most four layers
        let roomy = balanced_ends(
            &costs,
            2,
            |stage| if stage == 0 { 20 } else { 0 },
            |stage, from, to| stage == 0 || to - from <= 4,
        )
        .expect("a split");
        assert_eq!(roomy, [4, 8]);
        assert!(balanced_ends(&costs, 2, |_| 0, |_, _, _| false).is_none());
        assert!(balanced_ends(&costs, 9, |_| 0, |_, _, _| true).is_none());
        // against every split of 9 uneven layers over 3 stages
        let costs = [7_u64, 12, 7, 7, 12, 7, 7, 12, 30];
        let extra = |stage: usize| [9_u64, 0, 4][stage];
        let chosen = balanced_ends(&costs, 3, extra, |_, _, _| true).expect("a split");
        let mut least = u64::MAX;
        for a in 1..8 {
            for b in a + 1..9 {
                least = least.min(slowest_stage(&costs, &[a, b, 9], extra).expect("a split"));
            }
        }
        assert_eq!(slowest_stage(&costs, &chosen, extra), Some(least));
        assert_eq!(slowest_stage(&costs, &[3, 2, 9], extra), None);
    }

    /// **Every stage runs every pass once, in prompt order, after the stage before, and writes a slot only once the
    /// next stage has read it** for 1 to 4 stages, 0 to 9 passes and 1 to 5 slots; the enqueue order is the diagonal.
    ///
    /// **Mutation caught:** a stage's passes out of order, a cell enqueued before the run it reads, a slot reused
    /// before it was read, or `slot_free` named off by one pass.
    #[test]
    fn a_wavefront_keeps_each_stages_order_and_each_slot() {
        for stages in 1..=4 {
            for passes in 0..=9 {
                for depth in 1..=5 {
                    let cells = wavefront(passes, stages, depth).expect("a wavefront");
                    assert_eq!(cells.len(), passes * stages);
                    let at = |stage: usize, pass: usize| {
                        cells
                            .iter()
                            .position(|cell| (cell.stage, cell.pass) == (stage, pass))
                            .expect("every run enqueued")
                    };
                    for stage in 0..stages {
                        let order: Vec<usize> = cells
                            .iter()
                            .filter(|cell| cell.stage == stage)
                            .map(|cell| cell.pass)
                            .collect();
                        assert_eq!(order, (0..passes).collect::<Vec<_>>());
                    }
                    for (index, cell) in cells.iter().enumerate() {
                        assert_eq!(cell.slot, cell.pass % depth);
                        assert_eq!(
                            cell.after,
                            (cell.stage > 0).then(|| (cell.stage - 1, cell.pass))
                        );
                        if let Some((before, pass)) = cell.after {
                            assert!(at(before, pass) < index);
                        }
                        let expected = (cell.stage + 1 < stages && cell.pass >= depth)
                            .then(|| (cell.stage + 1, cell.pass - depth));
                        assert_eq!(cell.slot_free, expected);
                        if let Some((next, pass)) = cell.slot_free {
                            // the earlier pass's read of the slot is enqueued before this write
                            assert!(at(next, pass) < index || depth < stages);
                            assert_eq!(pass % depth, cell.slot);
                        }
                    }
                    // the diagonal: a cell's tick never falls
                    let ticks: Vec<usize> =
                        cells.iter().map(|cell| cell.stage + cell.pass).collect();
                    assert!(ticks.windows(2).all(|pair| pair[0] <= pair[1]));
                }
            }
        }
        assert!(wavefront(3, 0, 1).is_err());
        assert!(wavefront(3, 2, 0).is_err());
    }

    /// **The idle share is the fill and the drain** (3 of 19 for 16 passes over 4 stages).
    #[test]
    fn the_idle_share_is_the_fill_and_the_drain() {
        assert!((idle_share(16, 4) - 3.0 / 19.0).abs() < 1e-12);
        assert_eq!(idle_share(16, 1), 0.0);
        assert_eq!(idle_share(0, 4), 0.0);
    }
}
