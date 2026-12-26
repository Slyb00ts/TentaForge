// =============================================================================
// File: graphs.rs
// Description: What a recorded decode-step graph costs on the card and when one is recorded: the row counts a seal
//              records (a step between two padded to the next), the fixed budget of graphs the working set charges,
//              the least-recently-replayed drop of the graphs past the padded list, and the free-memory check a
//              recording makes first, falling back to launching the step's kernels directly when the card is short.
// Example: let charge = graph_budget_counts(1) as u64 * graph_bytes_of_nodes(decode_graph_nodes(48, 16, 1));
// =============================================================================

use std::cell::Cell;
use std::collections::HashMap;

use super::{EngineLimits, R};
use crate::driver::ffi::{CapturedGraph, GraphTemplate};
use crate::driver::{Card, DriverError, Stream};

/// **The card memory of an instantiated decode graph, by its nodes**: [`GRAPH_BASE_BYTES`] and [`GRAPH_NODE_BYTES`] a
/// node, fitted to `examples/graph_memory.rs` on a 3090 with Qwen 3.8 27B MXFP4 (the card's free figure before and
/// after each recording, 2 MiB grains, averaged over 20 to 64 graphs; flat in the row count from 1 to 64): one card 312
/// nodes (16 layers) 3.80 MB a graph, 620 (32) 6.52 MB, 1,236 (64) 10.91 MB; a rank of a pair, both ranks on the one
/// card, 423 nodes 4.39 MB, 843 nodes 6.59 MB, 1,683 nodes 13.11 MB (on two cards before: 12.3-14.5 MB). The line is
/// within 8 % under and 11 % over each point, so with [`GRAPH_ESTIMATE_PERCENT`] it holds every measured graph.
pub const GRAPH_BASE_BYTES: u64 = 1 << 20;
/// The card memory an instantiated decode graph holds a node (see [`GRAPH_BASE_BYTES`]).
pub const GRAPH_NODE_BYTES: u64 = 8_000;
/// **The card memory an sm_86 card's decode graph holds at the set's peak, a graph and a counted node** (the memory
/// contract's C6), fitted to two models on one 3090 (`plugin::memory_parts_tests`, the memory audit's falls, the driver
/// handing back what a dropped graph left before it takes more): the 27B Q4_K_M's budget of ten graphs at 94,371,840 B
/// (the seal's eight padded counts and two spare widths of the plain pass 73,400,320 B, then the drafter's pass's ten
/// widest 20,971,520 B more) over 1,428 counted nodes a graph, and the 0.8B Q4_K_M's ten plain graphs at 44,040,192 B
/// over 538: a graph is [`SM86_GRAPH_BASE_BYTES`] and [`SM86_GRAPH_NODE_BYTES`] a node, each point held
/// ([`sm86_graph_bytes`]). **The row is Q4_K_M's and prices every encoding on sm_86** until a 3090 measures MXFP4's
/// graphs (on the GB10 MXFP4's take less than Q4_K_M's, [`SM121A_GRAPH_NODE_BYTES`], so this row is the safe side
/// there). sm_121a has its own rows ([`sm121a_graph_bytes`]); the other targets keep [`graph_bytes_of_nodes`] until
/// their cards measure.
pub const SM86_GRAPH_BASE_BYTES: u64 = 1_361_092;
/// The card memory an sm_86 decode graph holds a counted node at the set's peak (see [`SM86_GRAPH_BASE_BYTES`]).
pub const SM86_GRAPH_NODE_BYTES: u64 = 5_656;
/// **The weights a decode graph's kernels read, the key of sm_121a's graph row**: the K-quant mixes (Q4_K_M's matrices,
/// its Q6_K head) and every encoding no GB10 has measured yet, or the MXFP4 profile's matrices (`amd-qwen38-mxfp4`).
/// The same nodes take less card memory under MXFP4 (its products' launches carry smaller parameter blocks), so the row
/// is per encoding; an encoding with no row of its own takes the K-quant figure, the larger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphWeights {
    /// A K-quant mix, or an encoding no card has measured.
    KQuant,
    /// The MXFP4 profile's matrices.
    Mxfp4,
    /// **The `Stream` engine's decode graph** (`qwen4-exp`, `stream::graph`): its own kernels and launches, whatever its
    /// matrices' encodings.
    Stream,
}

impl GraphWeights {
    /// The key of a model of resident profile `profile` (`None`: no manifest beside the word, the K-quant figure).
    #[must_use]
    pub(crate) fn of_profile(profile: Option<&str>) -> Self {
        if profile == Some("amd-qwen38-mxfp4") {
            Self::Mxfp4
        } else {
            Self::KQuant
        }
    }
}

/// **The card memory an sm_121a card's decode graph holds a counted node, by the weights it reads** (the GB10;
/// capability 12.1 is that card's alone), fitted through NVML's count of the process's card memory
/// (`plugin::memory_parts_tests`, the memory audit's falls). **K-quant, 12,600 B**: the largest graph of the 0.8B Q4_K_M
/// (538 counted nodes) took 8,388,608 B and of the 27B Q4_K_M (a plain graph of 981 nodes, priced as the budget's graph
/// of 1,428) 18,874,368 B, twice each, the same bytes both times, so the row is per counted node of the budget's graph,
/// not per node a graph holds (that 981-node graph took 19,240 B a node), and it is the larger row per budget graph; the others took less (4,194,304 and 16,777,216 B for the second spare width, 6,291,456 and 16,777,216 B a
/// graph on average at the seal), and a drafter's pass's widths together 9,240,576 B more. **MXFP4, 4,276 B**: on the 27B
/// MXFP4 the plain pass's widest graph (981 counted nodes) took 4,194,304 B, 4,275.6 B a node, the most any graph took
/// a node; its second spare width 2,097,152 B, the seal's eight 16,777,216 B together, and the drafter's pass's ten
/// widest (1,241 nodes) 9,240,576 B together, the largest 4,587,520 B
/// (`evidence/TF-P02-104/gb10-graph-row-by-encoding-20261124.md`), so the row priced at the 1,428 nodes of the budget's
/// graph is 6,291,456 B, past every graph measured. A graph recorded first took a multiple of 2 MiB; one recorded after
/// a dropped graph reuses part of what that one gave back.
///
/// **Stream, 2,418 B**: Qwen4-35B-A3B Q4_K_M's six decode graphs of 1 to 6 rows recorded at a seal (1,734 counted nodes
/// each) took 25,137,152 B together through NVML's count (the card test `a_replayed_stream_decode_step_answers_the_plain_
/// steps_bits`, 2026-12-09; the last 3,670,016 B, the others 4,293,427 B on average): each priced at 4,194,304 B, six of
/// them 25,165,824 B, past what the six took. The figure of each graph alone was not read, so the row holds the set's sum,
/// not a peak.
pub(crate) const SM121A_GRAPH_NODE_BYTES: [(GraphWeights, u64); 3] = [
    (GraphWeights::KQuant, 12_600),
    (GraphWeights::Mxfp4, 4_276),
    (GraphWeights::Stream, 2_418),
];
/// What an sm_121a graph's price is rounded up to: every graph recorded on fresh memory there took a multiple of it.
pub const SM121A_GRAPH_CHUNK_BYTES: u64 = 2 << 20;

/// **The card memory one sm_86 decode graph of `nodes` counted nodes is priced at** (see [`SM86_GRAPH_BASE_BYTES`]).
#[must_use]
pub const fn sm86_graph_bytes(nodes: u64) -> u64 {
    SM86_GRAPH_BASE_BYTES + nodes * SM86_GRAPH_NODE_BYTES
}

/// **The card memory one sm_121a decode graph of `nodes` counted nodes reading `weights` is priced at**: its row of
/// [`SM121A_GRAPH_NODE_BYTES`] a node, rounded up to [`SM121A_GRAPH_CHUNK_BYTES`]. That is the largest graph measured
/// on each model, to the byte, so **every graph of the budget is priced at the most one took**, and the budget's price
/// holds whichever widths the set comes to hold. The bare line held the two measured K-quant peaks only because the
/// seal's graphs took less than the spares; a set whose graphs all sat at the largest would have passed it
/// (188,743,680 B against 179,928,000 on the 27B). Under-pricing here is a silent over-commit, not a refusal: the
/// figure feeds the working set and `P`, the spare and the drafter's widths are recorded while serving, and nothing
/// holds them to the ceiling then.
#[must_use]
pub(crate) const fn sm121a_graph_bytes(nodes: u64, weights: GraphWeights) -> u64 {
    let per_node = match weights {
        GraphWeights::KQuant => SM121A_GRAPH_NODE_BYTES[0].1,
        GraphWeights::Mxfp4 => SM121A_GRAPH_NODE_BYTES[1].1,
        GraphWeights::Stream => SM121A_GRAPH_NODE_BYTES[2].1,
    };
    (nodes * per_node).div_ceil(SM121A_GRAPH_CHUNK_BYTES) * SM121A_GRAPH_CHUNK_BYTES
}
/// The margin over a graph's estimate, in percent, of the working set's charge and of a recording's fit.
pub const GRAPH_ESTIMATE_PERCENT: u64 = 110;
/// The nodes of a decode graph on one card outside its layers (the embedding gather, the final norm, the head and the
/// pick), counted with `cuGraphGetNodes` on Qwen 3.8 27B MXFP4 and Q4_K_M at every decode row count from 1 to 64.
pub const GRAPH_HEAD_NODES: u64 = 4;
/// The nodes of a recurrent (linear-attention) layer of a decode graph on one card.
pub const GRAPH_LINEAR_LAYER_NODES: u64 = 18;
/// The nodes of a full-attention layer of a decode graph on one card.
pub const GRAPH_ATTENTION_LAYER_NODES: u64 = 23;
/// The nodes of a tensor-parallel rank's decode graph outside its layers (any group size: 2 and 4 counted).
pub const RANK_GRAPH_HEAD_NODES: u64 = 3;
/// The nodes of a recurrent layer of a rank's decode graph: the one card's unfused norms and activation and the two
/// all-reduces of its exchange (decode rows below the reduce-scatter's).
pub const RANK_GRAPH_LINEAR_LAYER_NODES: u64 = 25;
/// The nodes of a full-attention layer of a rank's decode graph.
pub const RANK_GRAPH_ATTENTION_LAYER_NODES: u64 = 30;
/// **The nodes a layer of a decode graph of the drafter's pass may have past the plain pass's**, on one card or a rank:
/// the pass adds the residual and normalizes it on their own (no fused residual add or post-norm) and captures the
/// residual after the drafter's layers. A bound over the measured counts (the GB10, 2026-11-16: the 27B NVFP4-FP8
/// file 1,393 nodes in the drafter's pass against 1,244 in the plain pass, 2.3 a layer over its 64 layers; the 27B
/// MXFP4 1,240 against 1,236).
pub const GRAPH_DRAFTER_LAYER_NODES: u64 = 3;
/// The card memory a recording leaves free after its graph: room for the driver's own growth and the step's
/// first-use allocations.
pub const DECODE_GRAPH_MARGIN: u64 = 256 << 20;
/// The decode row counts a sealed model records its step graphs of ahead.
pub const GRAPH_WARMUP_ROWS: usize = 32;
/// The decode row counts a rank of a tensor group records its step graphs of ahead: a group's steps are never padded, and a round of 33-64 requests replays a graph instead of launching
/// its kernels one by one (four 3090s, 64 clients: 486 -> 513 output tok/s).
pub const GROUP_WARMUP_ROWS: usize = 64;
/// **The graphs a decode graph set keeps beside its padded counts**: a step of a row count that is no padded count (past
/// the top of [`PADDED_COUNTS`]) records a graph on first use, and the least recently replayed of these is dropped when
/// more than this many are held. The counts of the padded list themselves are never dropped.
pub const GRAPH_SPARE_COUNTS: usize = 2;
/// **The steps a row count outside the padded list runs eagerly before its graph is recorded, once the set holds all
/// its spare counts**: a count that appears for a round or two (a batch whose size drifts as requests start and end)
/// never records and drops no graph that serves a steady one; a count that persists records on its next step. While a
/// spare count is free a count records at its first use (it drops nothing). The padded counts are not delayed.
pub const GRAPH_RECORD_AFTER_STEPS: u32 = 4;

/// The card memory a decode graph of `nodes` nodes is estimated at, with the margin ([`GRAPH_ESTIMATE_PERCENT`]).
#[must_use]
pub const fn graph_bytes_of_nodes(nodes: u64) -> u64 {
    (GRAPH_BASE_BYTES + nodes * GRAPH_NODE_BYTES) * GRAPH_ESTIMATE_PERCENT / 100
}

/// **The nodes of a decode graph of a model of `linear` recurrent and `attention` full-attention layers**, on one card
/// (`ranks` 1) or a rank of a tensor group: the counts measured, which the working set charges before any graph exists.
#[must_use]
pub const fn decode_graph_nodes(linear: usize, attention: usize, ranks: usize) -> u64 {
    if ranks > 1 {
        RANK_GRAPH_HEAD_NODES
            + linear as u64 * RANK_GRAPH_LINEAR_LAYER_NODES
            + attention as u64 * RANK_GRAPH_ATTENTION_LAYER_NODES
    } else {
        GRAPH_HEAD_NODES
            + linear as u64 * GRAPH_LINEAR_LAYER_NODES
            + attention as u64 * GRAPH_ATTENTION_LAYER_NODES
    }
}

/// **The nodes a decode graph of the drafter's pass is charged at** on one card (`ranks` 1) or a rank of a group:
/// [`decode_graph_nodes`] and [`GRAPH_DRAFTER_LAYER_NODES`] a layer. On a card alone the one graph set holds the widths of
/// whichever pass it serves, so the working set charges each graph of its budget at this count.
#[must_use]
pub const fn drafter_pass_graph_nodes(linear: usize, attention: usize, ranks: usize) -> u64 {
    decode_graph_nodes(linear, attention, ranks)
        + (linear + attention) as u64 * GRAPH_DRAFTER_LAYER_NODES
}

/// **Whether a decode step replays a recorded graph of its launches**: always, but under the kernel profile
/// (`--diagnostics nvidia-kernel-profile`), whose events must see every launch. (The developer switch
/// `TENTA_NVIDIA_GRAPHS=0` is deleted by the no-environment rule.)
#[must_use]
pub fn graphs_enabled() -> bool {
    !crate::diagnostics::kernel_profile_on()
}

/// **The decode row counts a graph is recorded of below [`GRAPH_WARMUP_ROWS`]**; a decode step of rows between two
/// is padded up to the next (rows of no seat, `recurrence::NO_SEAT`), so its graph serves it. Chosen from the measured
/// step time of every row count padded to every count up to eight above it (`examples/graph_padding.rs`, one 3090,
/// Qwen 3.8 27B MXFP4, every seat at position 600): from 32 down, a count is added where padding it to the next one
/// already chosen costs more than [`PADDING_BOUND_PERCENT`] over its exact step (or lies more than eight below it). A
/// padded row skips the per-seat delta rule and convolution, a large part of the step's growth, so padding costs little
/// inside one product tiling and much across a change of it (8 to 9 rows +4.6 %); 14 to 16 rows padded to 21 run
/// faster than exact, on the 17-to-32-row products.
pub const PADDED_COUNTS: &[u32] = &[3, 8, 9, 11, 13, 21, 25, 32];
/// The most a padded decode step may cost over its exact one, in percent, by which [`PADDED_COUNTS`] is chosen.
pub const PADDING_BOUND_PERCENT: u32 = 2;

/// **The decode row counts a seal records graphs of for `limits`**, ascending, the one list the seal records, a step
/// pads to and the working set charges: the counts of [`PADDED_COUNTS`] below [`GRAPH_WARMUP_ROWS`] and that top, capped
/// at the seats, the step's rows and its logit rows; none with graphs off.
#[must_use]
pub fn warm_counts(limits: &EngineLimits) -> Vec<u32> {
    if !graphs_enabled() {
        return Vec::new();
    }
    warm_counts_up_to(GRAPH_WARMUP_ROWS, limits)
}

/// **The decode graphs a model's working set pays for**, on one card (`ranks` 1) or a rank of a group: the whole padded
/// list ([`PADDED_COUNTS`], or every count up to [`GROUP_WARMUP_ROWS`] for a rank) and [`GRAPH_SPARE_COUNTS`] more. A
/// fixed figure of the graph policy, not a function of the seats: a server that holds more seats records no more
/// graphs. None with graphs off.
#[must_use]
pub fn graph_budget_counts(ranks: usize) -> usize {
    if !graphs_enabled() {
        return 0;
    }
    let listed = if ranks > 1 {
        GROUP_WARMUP_ROWS
    } else {
        PADDED_COUNTS.len()
    };
    listed + GRAPH_SPARE_COUNTS
}

/// **The budget of an engine's decode graph set: the counts it pins and how many more it holds** (the least recently
/// replayed dropped past them), by the pass it serves. `counts` is the engine's padded list (one card,
/// [`warm_counts`]) or every count it records (a rank, [`group_warm_counts`]). The plain pass, and every pass of a rank
/// of a group (whose drafter's pass has a set of its own), pins `counts` and holds [`GRAPH_SPARE_COUNTS`] more. A card
/// alone with a drafter attached runs the drafter's pass, never padded: it pins none and holds as many of its exact
/// widths. Either way the set holds `counts.len() + GRAPH_SPARE_COUNTS` graphs, at most [`graph_budget_counts`], which
/// the working set charges.
#[must_use]
pub fn graph_set_budget(
    drafter_attached: bool,
    group_member: bool,
    counts: &[u32],
) -> (Vec<u32>, usize) {
    if drafter_attached && !group_member {
        (Vec::new(), counts.len() + GRAPH_SPARE_COUNTS)
    } else {
        (counts.to_vec(), GRAPH_SPARE_COUNTS)
    }
}

/// The padded counts below the top of a warm-up of `warmup` rows (capped as [`warm_rows_of`] says) and that top.
#[must_use]
pub(crate) fn warm_counts_up_to(warmup: usize, limits: &EngineLimits) -> Vec<u32> {
    let top = warm_rows_of(warmup, limits) as u32;
    let mut counts: Vec<u32> = PADDED_COUNTS.iter().copied().filter(|&c| c < top).collect();
    if top > 0 {
        counts.push(top);
    }
    counts.sort_unstable();
    counts.dedup();
    counts
}

/// The top of [`warm_counts`]: the most rows a step is padded within (zero for none).
#[must_use]
pub fn warm_graph_rows(limits: &EngineLimits) -> usize {
    warm_counts(limits).last().map_or(0, |&top| top as usize)
}

/// **The decode row counts a rank of a tensor group records**: every count up to [`GROUP_WARMUP_ROWS`] (capped as
/// [`warm_counts`] is); a group's step never pads
/// (padded rows are verified on one card only; a pair's and a four-card group's are not yet).
#[must_use]
pub fn group_warm_counts(limits: &EngineLimits) -> Vec<u32> {
    let top = if graphs_enabled() {
        warm_rows_of(GROUP_WARMUP_ROWS, limits)
    } else {
        0
    };
    (1..=top as u32).collect()
}

/// **The rows a decode step of `m` rows runs as**: the least of `counts` (ascending) not below `m`, or `m` itself
/// past them.
#[must_use]
pub fn padded_rows(m: u32, counts: &[u32]) -> u32 {
    counts.iter().copied().find(|&c| c >= m).unwrap_or(m)
}

/// A warm-up of `warmup` counts capped at the seats, the step's rows and its logit rows.
#[must_use]
pub const fn warm_rows_of(warmup: usize, limits: &EngineLimits) -> usize {
    let mut rows = warmup;
    if limits.seats < rows {
        rows = limits.seats;
    }
    if limits.max_rows < rows {
        rows = limits.max_rows;
    }
    let logits = limits.logit_rows();
    if logits < rows {
        rows = logits;
    }
    rows
}

/// **Whether a graph is recorded**: when the card's `free` bytes hold its `estimate` and still leave `margin`;
/// otherwise the step launches its kernels directly.
#[must_use]
pub const fn graph_fits(free: u64, estimate: u64, margin: u64) -> bool {
    free >= estimate.saturating_add(margin)
}

/// **A graph of `nodes` nodes, estimated from what this engine's graphs measured**: `measured_bytes` over
/// `measured_nodes` a node with the margin ([`GRAPH_ESTIMATE_PERCENT`]), or [`graph_bytes_of_nodes`] before any graph
/// measured more than nothing (the driver's pool grows in 2 MiB grains, so one graph may read none).
#[must_use]
pub const fn measured_estimate(nodes: u64, measured_nodes: u64, measured_bytes: u64) -> u64 {
    if measured_nodes == 0 || measured_bytes == 0 {
        return graph_bytes_of_nodes(nodes);
    }
    let exact = (nodes as u128 * measured_bytes as u128).div_ceil(measured_nodes as u128);
    (exact * GRAPH_ESTIMATE_PERCENT as u128 / 100) as u64
}

/// The steps in a row a decode graph must be oversized (its attention grid more than twice what the step needs) before
/// it is retargeted to a smaller grid.
const GRID_SHRINK_STEPS: u32 = 64;

/// **An engine's recorded decode graphs**, by their row counts, and what it records next: a captured graph is
/// instantiated only when the card's free figure holds its estimate beside the margin; a declined count's steps
/// launch their kernels directly (the same kernels, the same bits), counted and named once.
pub(crate) struct DecodeGraphSet<G = CapturedGraph> {
    /// Whether decode steps replay graphs at all ([`graphs_enabled`]).
    enabled: bool,
    /// **Whether the working set prices this set's budget** (the hybrid engine's sets, [`DecodeGraphSet::priced`]): a
    /// count then records at its first use while a spare count is free. A set nothing prices (the dense engine's)
    /// records a count outside its pinned list only after [`GRAPH_RECORD_AFTER_STEPS`] steps, so it holds no more than
    /// the counts that persist.
    priced: bool,
    /// The recorded graphs (a test's stand-in in the model-free tests) with the tick of their last replay.
    recorded: HashMap<u32, (G, Cell<u64>)>,
    /// The attention grid (splits a key head) each recorded graph was captured with, 0 for a graph that has none.
    grids: HashMap<u32, u32>,
    /// The consecutive steps each recorded graph has been oversized for ([`GRID_SHRINK_STEPS`]).
    oversized: HashMap<u32, u32>,
    /// The counts that are never dropped (the engine's padded list).
    pinned: Vec<u32>,
    /// The most graphs held beside the pinned ones; the least recently replayed is dropped past it.
    spare: usize,
    clock: Cell<u64>,
    /// Graphs dropped to keep within `spare`.
    evictions: u64,
    /// The steps each unpinned count ran without a graph, until it records.
    seen: HashMap<u32, u32>,
    /// The counts declined for want of card memory, with their graph's nodes, so a later step checks the card again
    /// without capturing.
    declined: HashMap<u32, u64>,
    /// The card memory a recording leaves free after its graph ([`DECODE_GRAPH_MARGIN`], a test's own).
    margin: u64,
    /// The nodes and the card memory (the free figure before and after) of the graphs instantiated so far.
    measured_nodes: u64,
    measured_bytes: u64,
    /// The card memory the last graph instantiated took.
    last_bytes: u64,
    /// Decode steps that launched their kernels directly because their graph did not fit the card.
    eager_steps: u64,
}

impl<G> DecodeGraphSet<G> {
    /// The set of an engine just opened whose budget nothing prices: none recorded, [`graphs_enabled`] and
    /// [`DECODE_GRAPH_MARGIN`]; a count outside the pinned list waits [`GRAPH_RECORD_AFTER_STEPS`] steps.
    pub(crate) fn new(spare: usize) -> Self {
        Self {
            enabled: graphs_enabled(),
            priced: false,
            recorded: HashMap::new(),
            grids: HashMap::new(),
            oversized: HashMap::new(),
            pinned: Vec::new(),
            spare,
            clock: Cell::new(0),
            evictions: 0,
            seen: HashMap::new(),
            declined: HashMap::new(),
            margin: DECODE_GRAPH_MARGIN,
            measured_nodes: 0,
            measured_bytes: 0,
            last_bytes: 0,
            eager_steps: 0,
        }
    }

    /// [`Self::new`] for a set whose budget the working set prices: a count records at its first use while a spare
    /// count is free.
    pub(crate) fn priced(spare: usize) -> Self {
        Self {
            priced: true,
            ..Self::new(spare)
        }
    }

    pub(crate) const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Whether the working set prices this set's budget ([`Self::priced`]).
    #[cfg(test)]
    pub(crate) const fn is_priced(&self) -> bool {
        self.priced
    }

    /// **The recorded graph of `m` rows, its replay counted** (the least recently replayed is the next dropped).
    fn replayed(&self, m: u32) -> Option<&G> {
        let (graph, used) = self.recorded.get(&m)?;
        self.clock.set(self.clock.get() + 1);
        used.set(self.clock.get());
        Some(graph)
    }

    /// **Holds `graph`, the recording of `m` rows at attention grid `grid`**, as the last replayed, and drops the least
    /// recently replayed unpinned graph past the spare counts.
    fn hold(&mut self, m: u32, grid: u32, graph: G) {
        self.declined.remove(&m);
        self.seen.remove(&m);
        self.clock.set(self.clock.get() + 1);
        self.recorded
            .insert(m, (graph, Cell::new(self.clock.get())));
        self.grids.insert(m, grid);
        self.drop_past_spare(m);
    }

    pub(crate) fn contains(&self, m: u32) -> bool {
        self.recorded.contains_key(&m)
    }

    /// **The figure the recorded graph of `m` rows was captured with** ([`Self::admit`]'s and [`Self::retarget`]'s
    /// `grid`): an engine whose graph must launch exactly what its plain step would (the stream engine's reach) compares
    /// it with the step's own and retargets on any difference. `None` with no graph of `m` rows.
    pub(crate) fn recorded_grid(&self, m: u32) -> Option<u32> {
        self.recorded
            .contains_key(&m)
            .then(|| self.grids.get(&m).copied().unwrap_or(0))
    }

    /// `(nodes, card bytes)` of every graph instantiated so far (the free figure before and after each).
    #[cfg(test)]
    pub(crate) const fn measured(&self) -> (u64, u64) {
        (self.measured_nodes, self.measured_bytes)
    }

    /// Turns the replay off or back on (a card test's plain road beside its replayed one).
    #[cfg(test)]
    pub(crate) const fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Forgets every recorded graph (a drafter attached or detached changes the launches); what they measured stays.
    pub(crate) fn clear(&mut self) {
        self.recorded.clear();
        self.grids.clear();
        self.oversized.clear();
        self.declined.clear();
        self.seen.clear();
    }

    /// **Names the counts that are never dropped and how many more are held**, the set's budget of graphs: `pinned`
    /// and `spare` (the least recently replayed dropped past it). Graphs already held stay until they are replayed past
    /// or dropped; a caller that changes the pass clears the set first.
    pub(crate) fn set_budget(&mut self, pinned: &[u32], spare: usize) {
        self.pinned = pinned.to_vec();
        self.spare = spare;
    }

    /// The graphs this set may hold: its pinned counts and its spare ones (`usize::MAX` for a set without a bound).
    pub(crate) fn budget(&self) -> usize {
        self.pinned.len().saturating_add(self.spare)
    }

    /// [`Self::budget`] as the recording line prints it: `none` for a set without a bound.
    pub(crate) fn budget_text(&self) -> String {
        if self.spare == usize::MAX {
            "none".to_owned()
        } else {
            self.budget().to_string()
        }
    }

    /// The set's pinned counts and spare counts ([`Self::set_budget`]).
    pub(crate) fn budget_parts(&self) -> (Vec<u32>, usize) {
        (self.pinned.clone(), self.spare)
    }

    /// The recorded graphs that are not of a pinned count.
    fn spare_held(&self) -> usize {
        self.recorded
            .keys()
            .filter(|count| !self.pinned.contains(count))
            .count()
    }

    /// The card memory the last graph instantiated took (the free figure before and after it).
    pub(crate) const fn last_bytes(&self) -> u64 {
        self.last_bytes
    }

    /// Graphs dropped so far to keep within the spare counts.
    pub(crate) const fn evictions(&self) -> u64 {
        self.evictions
    }

    pub(crate) const fn set_margin(&mut self, bytes: u64) {
        self.margin = bytes;
    }

    pub(crate) fn recorded(&self) -> usize {
        self.recorded.len()
    }

    /// **Whether the recorded graph of `m` rows is to be retargeted to `grid`**: at once when its own grid is too small
    /// for the step, and when it has been more than twice as big for [`GRID_SHRINK_STEPS`] steps in a row (a smaller
    /// grid only saves blocks that exit at once, so a batch whose longest row comes and goes does not re-capture).
    pub(crate) fn wants_retarget(&mut self, m: u32, grid: u32) -> bool {
        let Some(&recorded) = self.grids.get(&m) else {
            return false;
        };
        if grid == 0 || recorded == 0 {
            return false;
        }
        if recorded < grid {
            self.oversized.remove(&m);
            return true;
        }
        if recorded <= 2 * grid {
            self.oversized.remove(&m);
            return false;
        }
        let steps = self.oversized.entry(m).or_insert(0);
        *steps += 1;
        if *steps < GRID_SHRINK_STEPS {
            return false;
        }
        self.oversized.remove(&m);
        true
    }

    /// **Whether [`Self::wants_retarget`] would answer `true` for this step**, without counting it: a step whose launch
    /// must not wait for the card asks this before it is queued.
    pub(crate) fn would_retarget(&self, m: u32, grid: u32) -> bool {
        let Some(&recorded) = self.grids.get(&m) else {
            return false;
        };
        if grid == 0 || recorded == 0 {
            return false;
        }
        recorded < grid
            || (recorded > 2 * grid
                && self.oversized.get(&m).copied().unwrap_or(0) + 1 >= GRID_SHRINK_STEPS)
    }

    pub(crate) const fn eager_steps(&self) -> u64 {
        self.eager_steps
    }

    /// The counts declined for want of card memory.
    pub(crate) fn declined(&self) -> usize {
        self.declined.len()
    }

    /// Counts a decode step that launched its kernels directly.
    pub(crate) const fn note_eager_step(&mut self) {
        self.eager_steps += 1;
    }

    /// The estimate of a graph of `nodes` nodes: what this set's graphs measured, else the fitted figure.
    pub(crate) const fn estimate(&self, nodes: u64) -> u64 {
        measured_estimate(nodes, self.measured_nodes, self.measured_bytes)
    }

    /// **Whether a capture of `m` rows is worth making**: at its first use for a pinned count, and in a priced set while a
    /// spare count is free; for any other count not until it has run [`GRAPH_RECORD_AFTER_STEPS`] steps without a graph;
    /// then always, unless the count was declined before and the card still cannot hold its graph (whose
    /// nodes are known), so a declined count does not capture on every step.
    ///
    /// # Errors
    /// A driver refusal reading the free figure.
    pub(crate) fn worth_capturing(&mut self, card: &Card, m: u32) -> R<bool> {
        if self.waits_to_record(m) {
            return Ok(false);
        }
        match self.declined.get(&m) {
            Some(&nodes) => Ok(graph_fits(
                card.free_memory()?,
                self.estimate(nodes),
                self.margin,
            )),
            None => Ok(true),
        }
    }

    /// **Whether a step of `m` rows, which has no graph, runs eagerly instead of recording one** (counting the step): a
    /// count that is not pinned, of a bounded set, for its first [`GRAPH_RECORD_AFTER_STEPS`] steps; in a priced set
    /// only while every spare count is held (its graph would drop another).
    fn waits_to_record(&mut self, m: u32) -> bool {
        if self.pinned.contains(&m) || self.spare == usize::MAX {
            return false;
        }
        if self.priced && self.spare_held() < self.spare {
            return false;
        }
        let seen = self.seen.entry(m).or_insert(0);
        if *seen < GRAPH_RECORD_AFTER_STEPS {
            *seen += 1;
            return true;
        }
        false
    }

    /// Drops the least recently replayed unpinned graph, never `keep`, while more than `spare` are held.
    fn drop_past_spare(&mut self, keep: u32) {
        loop {
            let held: Vec<(u32, u64)> = self
                .recorded
                .iter()
                .filter(|(count, _)| !self.pinned.contains(count))
                .map(|(count, (_, used))| (*count, used.get()))
                .collect();
            if held.len() <= self.spare {
                return;
            }
            let Some(&(oldest, _)) = held
                .iter()
                .filter(|(count, _)| *count != keep)
                .min_by_key(|(_, used)| *used)
            else {
                return;
            };
            self.recorded.remove(&oldest);
            self.grids.remove(&oldest);
            self.evictions += 1;
        }
    }

    /// Records a declined count, naming it the first time.
    fn decline(&mut self, m: u32, nodes: u64, free: u64, estimate: u64) {
        if self.declined.insert(m, nodes).is_none() {
            eprintln!(
                "tenta nvidia graph for {m} rows not recorded: eager (card free {free} bytes, graph estimate {estimate} \
                 for {nodes} nodes, margin {})",
                self.margin
            );
        }
    }
}

/// What a set of real graphs does that the bookkeeping above does not: replay, retarget, count nodes and instantiate.
impl DecodeGraphSet<CapturedGraph> {
    /// Queues the recorded graph of `m` rows on `stream`; `false` when none is recorded.
    pub(crate) fn launch(&self, m: u32, stream: &Stream) -> Result<bool, DriverError> {
        match self.replayed(m) {
            Some(graph) => graph.launch(stream).map(|()| true),
            None => Ok(false),
        }
    }

    /// **Retargets the recorded graph of `m` rows to the launches of `template`** (the same step captured with another
    /// attention grid): the instantiation is updated in place, so no graph is added and no card memory is taken. A
    /// graph the driver refuses to update is forgotten, and the step records it afresh.
    ///
    /// # Errors
    /// A driver refusal of the update (the graph is dropped first).
    pub(crate) fn retarget(
        &mut self,
        m: u32,
        template: &GraphTemplate,
        grid: u32,
    ) -> Result<(), DriverError> {
        let Some((graph, _)) = self.recorded.get_mut(&m) else {
            return Ok(());
        };
        if let Err(error) = graph.update_from(template) {
            self.recorded.remove(&m);
            self.grids.remove(&m);
            eprintln!(
                "tenta nvidia decode graph of {m} rows dropped: its update to {grid} attention splits was refused ({error})"
            );
            return Err(error);
        }
        self.grids.insert(m, grid);
        self.oversized.remove(&m);
        Ok(())
    }

    pub(crate) fn nodes(&self, m: u32) -> Option<usize> {
        self.recorded.get(&m).map(|(graph, _)| graph.nodes())
    }

    /// The most nodes of any graph recorded now (zero for none).
    #[cfg(test)]
    pub(crate) fn most_nodes(&self) -> usize {
        self.recorded
            .values()
            .map(|(graph, _)| graph.nodes())
            .max()
            .unwrap_or(0)
    }

    /// **Uploads the recorded graph of `m` rows to the card on `stream`** (`cuGraphUpload`), so its next launch pays
    /// none of it; nothing where none is recorded.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn upload(&self, m: u32, stream: &Stream) -> Result<(), DriverError> {
        match self.recorded.get(&m) {
            Some((graph, _)) => graph.upload(stream),
            None => Ok(()),
        }
    }

    /// **Instantiates `template`, the capture of `m` rows, when the card holds it**: its free figure must hold the
    /// template's estimate beside the margin, and an instantiation that still runs the card out of memory is declined
    /// the same way. Answers whether the graph is recorded; the card memory it took is measured for the next estimate.
    ///
    /// # Errors
    /// A driver refusal other than the card running out of memory.
    pub(crate) fn admit(
        &mut self,
        card: &Card,
        m: u32,
        grid: u32,
        template: GraphTemplate,
    ) -> R<bool> {
        let nodes = template.nodes() as u64;
        let estimate = self.estimate(nodes);
        let free = card.measured_free_memory()?;
        if !graph_fits(free, estimate, self.margin) {
            self.decline(m, nodes, free, estimate);
            return Ok(false);
        }
        // the audit's own reading only on a card that shares the host's memory; a discrete card's fall is the one pair
        // of readings below, as ever
        let audited = (crate::diagnostics::memory_audit_on() && card.info().integrated)
            .then(|| card.audit_before())
            .flatten();
        match template.instantiate() {
            Ok(graph) => {
                let after = card.measured_free_memory()?;
                if crate::diagnostics::memory_audit_on() {
                    let fall = audited.map_or_else(
                        || free.saturating_sub(after),
                        |before| card.audit_fall(before),
                    );
                    crate::driver::audit::graph(m, fall);
                }
                self.measured_nodes += nodes;
                self.measured_bytes += free.saturating_sub(after);
                self.last_bytes = free.saturating_sub(after);
                self.hold(m, grid, graph);
                Ok(true)
            }
            Err(error) if error.is_out_of_memory() => {
                self.decline(m, nodes, card.measured_free_memory().unwrap_or(0), estimate);
                Ok(false)
            }
            Err(error) => Err(error.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each architecture's graph row answers the figures its card measured**, so a moved row fails without a card:
    /// sm_121a's graph is its nodes at 12,600 B rounded up to 2 MiB, which is the largest graph the GB10 measured on
    /// the 0.8B (538 nodes, 8,388,608 B) and the 27B (1,428 nodes, 18,874,368 B), ten of them 83,886,080 and
    /// 188,743,680 B, past the measured peaks 62,914,560 and 179,109,888 B; sm_86's is its base and 5,656 B a node,
    /// ten of them holding the 3090's 44,040,192 and 94,371,840 B.
    ///
    /// **Mutation caught:** a row's figure moved, sm_121a's rounding dropped (it prices under its largest graph), or
    /// one architecture priced by the other's row.
    #[test]
    fn each_architectures_graph_row_holds_what_its_card_measured() {
        assert_eq!(
            super::sm121a_graph_bytes(538, super::GraphWeights::KQuant),
            8_388_608
        );
        assert_eq!(
            super::sm121a_graph_bytes(1_428, super::GraphWeights::KQuant),
            18_874_368
        );
        assert_eq!(
            10 * super::sm121a_graph_bytes(538, super::GraphWeights::KQuant),
            83_886_080
        );
        assert_eq!(
            10 * super::sm121a_graph_bytes(1_428, super::GraphWeights::KQuant),
            188_743_680
        );
        assert!(10 * super::sm121a_graph_bytes(538, super::GraphWeights::KQuant) >= 62_914_560);
        assert!(10 * super::sm121a_graph_bytes(1_428, super::GraphWeights::KQuant) >= 179_109_888);
        // a graph is never priced under what its nodes take, and always in whole chunks
        for nodes in [1, 166, 167, 538, 716, 1_240, 1_393, 1_428] {
            let priced = super::sm121a_graph_bytes(nodes, super::GraphWeights::KQuant);
            assert!(priced >= nodes * super::SM121A_GRAPH_NODE_BYTES[0].1);
            assert_eq!(priced % super::SM121A_GRAPH_CHUNK_BYTES, 0);
            assert!(
                priced - nodes * super::SM121A_GRAPH_NODE_BYTES[0].1
                    < super::SM121A_GRAPH_CHUNK_BYTES
            );
        }
        // MXFP4's row: the plain graph's 4,194,304 B over its 981 nodes, the budget's graph (1,428 nodes) at 6,291,456 B,
        // past the largest graph measured (4,587,520 B) and ten of them past the measured peak (32,309,248 B)
        assert!(981 * super::SM121A_GRAPH_NODE_BYTES[1].1 >= 4_194_304);
        assert!(1_241 * super::SM121A_GRAPH_NODE_BYTES[1].1 >= 4_587_520);
        assert_eq!(
            super::sm121a_graph_bytes(1_428, super::GraphWeights::Mxfp4),
            6_291_456
        );
        assert_eq!(
            10 * super::sm121a_graph_bytes(1_428, super::GraphWeights::Mxfp4),
            62_914_560
        );
        assert!(10 * super::sm121a_graph_bytes(1_428, super::GraphWeights::Mxfp4) >= 32_309_248);
        assert!(
            super::sm121a_graph_bytes(1_428, super::GraphWeights::Mxfp4)
                < super::sm121a_graph_bytes(1_428, super::GraphWeights::KQuant)
        );
        assert_eq!(
            super::GraphWeights::of_profile(Some("amd-qwen38-mxfp4")),
            super::GraphWeights::Mxfp4
        );
        for profile in [Some("amd-qwen38-mixed"), Some("qwen35-hybrid"), None] {
            assert_eq!(
                super::GraphWeights::of_profile(profile),
                super::GraphWeights::KQuant
            );
        }
        assert_eq!(super::sm86_graph_bytes(538), 4_404_020);
        assert_eq!(super::sm86_graph_bytes(1_428), 9_437_860);
        assert!(10 * super::sm86_graph_bytes(538) >= 44_040_192);
        assert!(10 * super::sm86_graph_bytes(1_428) >= 94_371_840);
    }

    fn limits(seats: usize, max_rows: usize) -> EngineLimits {
        EngineLimits {
            seats,
            pool_blocks: seats * 128,
            max_blocks: 128,
            max_rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        }
    }

    /// **`would_retarget` answers what `wants_retarget` then answers and counts nothing**: over a table of recorded grids
    /// against step grids, including the more-than-twice-as-big case on the step that reaches the shrink count.
    #[test]
    fn would_retarget_agrees_with_wants_retarget_and_leaves_the_counter_alone() {
        for (recorded, grid) in [
            (0, 4),
            (4, 0),
            (4, 8),
            (8, 8),
            (8, 4),
            (9, 4),
            (64, 4),
            (2, 1),
        ] {
            let mut set = DecodeGraphSet::<()>::new(1);
            set.grids.insert(7, recorded);
            for step in 0..(GRID_SHRINK_STEPS + 2) {
                let before = set.oversized.get(&7).copied();
                let predicted = set.would_retarget(7, grid);
                assert_eq!(
                    set.oversized.get(&7).copied(),
                    before,
                    "{recorded}/{grid} step {step}"
                );
                assert_eq!(
                    set.wants_retarget(7, grid),
                    predicted,
                    "{recorded}/{grid} step {step}"
                );
            }
        }
        let set = DecodeGraphSet::<()>::new(1);
        assert!(
            !set.would_retarget(3, 8),
            "no recorded graph: nothing to retarget"
        );
    }

    /// **The node counts are the measured ones** (one card: 22, 81, 158, 312, 620 and 1,236 nodes at 1, 4, 8, 16, 32
    /// and 64 layers, one full-attention layer in four; a rank of a pair or of four: 28, 108, 213, 423, 843 and 1,683
    /// at 1, 4, 8, 16, 32 and 64), and the estimate with its margin holds every measured graph.
    #[test]
    fn a_decode_graph_is_charged_by_its_measured_nodes() {
        let layers = |n: usize| (n - n / 4, n / 4);
        let one = |n| {
            let (linear, attention) = layers(n);
            decode_graph_nodes(linear, attention, 1)
        };
        let rank = |n| {
            let (linear, attention) = layers(n);
            decode_graph_nodes(linear, attention, 2)
        };
        assert_eq!(decode_graph_nodes(1, 0, 1), 22);
        assert_eq!(
            [one(4), one(8), one(16), one(32), one(64)],
            [81, 158, 312, 620, 1236]
        );
        assert_eq!(decode_graph_nodes(1, 0, 2), 28);
        assert_eq!(decode_graph_nodes(1, 0, 4), 28);
        assert_eq!(
            [rank(4), rank(8), rank(16), rank(32), rank(64)],
            [108, 213, 423, 843, 1683]
        );
        // (nodes, bytes a graph) as measured
        let measured = [
            (312, 3_801_088_u64),
            (620, 6_520_832),
            (1236, 10_905_190),
            (423, 4_390_912),
            (843, 6_586_368),
            (1683, 13_107_200),
        ];
        for (nodes, bytes) in measured {
            assert!(graph_bytes_of_nodes(nodes) >= bytes, "{nodes} nodes");
            assert!(
                graph_bytes_of_nodes(nodes) < bytes * 14 / 10,
                "{nodes} nodes"
            );
        }
        // the 27B's charge on one card, 12.0 MB a graph against the 16.8 MB of the flat rule before
        assert_eq!(graph_bytes_of_nodes(1236), 12_030_233);
    }

    /// **A measured graph replaces the fitted figure**: the estimate is the measured bytes a node with the margin,
    /// rounded up, and the fitted figure until a graph measured more than nothing (one graph may read no grain).
    #[test]
    fn the_estimate_follows_what_the_graphs_measured() {
        assert_eq!(measured_estimate(1236, 0, 0), graph_bytes_of_nodes(1236));
        assert_eq!(measured_estimate(1236, 1236, 0), graph_bytes_of_nodes(1236));
        // twenty graphs of the 27B on one card: 218,103,808 bytes over 24,720 nodes
        let estimate = measured_estimate(1236, 24_720, 218_103_808);
        assert_eq!(estimate, 218_103_808_u64.div_ceil(20) * 110 / 100);
        assert!(estimate < graph_bytes_of_nodes(1236));
        assert_eq!(measured_estimate(3, 2, 1), 2);
    }

    /// **The warm counts are the padded subset up to the warm-up's top, capped by the limits**: the top itself always
    /// (so no step up to it runs past a recorded count).
    #[test]
    fn the_warm_counts_are_the_padded_subset_capped_by_the_limits() {
        let up_to = |n, limits: &EngineLimits| warm_counts_up_to(n, limits);
        assert_eq!(up_to(32, &limits(115, 256)), PADDED_COUNTS.to_vec());
        assert_eq!(up_to(32, &limits(12, 256)), vec![3, 8, 9, 11, 12]);
        assert_eq!(up_to(32, &limits(11, 256)), vec![3, 8, 9, 11]);
        assert_eq!(up_to(32, &limits(2, 256)), vec![2]);
        assert_eq!(up_to(32, &limits(115, 16)), vec![3, 8, 9, 11, 13, 16]);
        assert_eq!(up_to(32, &limits(23, 256)), vec![3, 8, 9, 11, 13, 21, 23]);
        assert_eq!(warm_rows_of(32, &limits(23, 256)), 23);
        assert_eq!(warm_rows_of(200, &limits(100, 64)), 64);
    }

    /// **Every pass's graph set is held to the working set's graph budget** ([`graph_set_budget`] against
    /// [`graph_budget_counts`]): at every limit, a card alone in the plain pass pins the padded counts and holds the
    /// spare ones, and in the drafter's pass pins none and holds as many; a rank pins every count it records with or
    /// without a drafter; each holds at most what the working set charges, the whole padded list's budget exactly, and
    /// fewer than the 32 widths once recorded at attach ([`GRAPH_WARMUP_ROWS`]).
    ///
    /// **Mutation.** Give the drafter's pass the 32 widths, a spare count more, or the padded list pinned: the bound or
    /// the parts fail.
    #[test]
    fn every_pass_is_held_to_the_working_sets_graph_budget() {
        for (seats, rows) in [
            (1, 256),
            (2, 256),
            (12, 256),
            (23, 256),
            (115, 256),
            (512, 16),
            (512, 2048),
        ] {
            let padded = warm_counts_up_to(GRAPH_WARMUP_ROWS, &limits(seats, rows));
            let plain = graph_set_budget(false, false, &padded);
            assert_eq!(plain, (padded.clone(), GRAPH_SPARE_COUNTS));
            let drafter = graph_set_budget(true, false, &padded);
            assert_eq!(drafter, (Vec::new(), padded.len() + GRAPH_SPARE_COUNTS));
            for (pinned, spare) in [&plain, &drafter] {
                assert!(
                    pinned.len() + spare <= PADDED_COUNTS.len() + GRAPH_SPARE_COUNTS,
                    "{seats} seats, {rows} rows"
                );
            }
            let every: Vec<u32> =
                (1..=warm_rows_of(GROUP_WARMUP_ROWS, &limits(seats, rows)) as u32).collect();
            for drafting in [false, true] {
                let (pinned, spare) = graph_set_budget(drafting, true, &every);
                assert_eq!(
                    (pinned.as_slice(), spare),
                    (every.as_slice(), GRAPH_SPARE_COUNTS)
                );
                assert!(pinned.len() + spare <= GROUP_WARMUP_ROWS + GRAPH_SPARE_COUNTS);
            }
        }
        let (pinned, spare) = graph_set_budget(true, false, PADDED_COUNTS);
        assert_eq!(
            pinned.len() + spare,
            PADDED_COUNTS.len() + GRAPH_SPARE_COUNTS
        );
        assert!(pinned.len() + spare < GRAPH_WARMUP_ROWS);
        if graphs_enabled() {
            assert_eq!(pinned.len() + spare, graph_budget_counts(1));
            assert_eq!(
                GROUP_WARMUP_ROWS + GRAPH_SPARE_COUNTS,
                graph_budget_counts(2)
            );
        }
    }

    /// **In a priced set a count records at its first use while a spare count is free, and pinned graphs take no spare
    /// count**: with two pinned graphs held, an unpinned count still records at once; with both spares held it waits its
    /// [`GRAPH_RECORD_AFTER_STEPS`] steps (its graph would drop another). A set nothing prices (the dense engine's)
    /// keeps the wait from the first count; a set without a bound never waits; a pinned count never waits.
    ///
    /// **Mutation.** Count the pinned graphs among the spare ones, drop the wait of a full set, or apply the first-use
    /// rule to an unpriced set: a row fails.
    #[test]
    fn a_count_records_at_its_first_use_while_a_spare_count_is_free() {
        let waits = |set: &mut DecodeGraphSet<()>, m: u32| {
            (0..GRAPH_RECORD_AFTER_STEPS + 1)
                .take_while(|_| set.waits_to_record(m))
                .count()
        };
        let mut set = DecodeGraphSet::<()>::priced(GRAPH_SPARE_COUNTS);
        set.set_budget(&[3, 8], GRAPH_SPARE_COUNTS);
        set.hold(3, 0, ());
        set.hold(8, 0, ());
        assert_eq!(waits(&mut set, 3), 0, "a pinned count never waits");
        assert_eq!(
            waits(&mut set, 5),
            0,
            "two pinned graphs leave both spares free"
        );
        set.hold(5, 0, ());
        assert_eq!(waits(&mut set, 6), 0, "one spare still free");
        set.hold(6, 0, ());
        assert_eq!(set.recorded(), 4);
        assert_eq!(
            waits(&mut set, 7),
            GRAPH_RECORD_AFTER_STEPS as usize,
            "both spares held: the new graph would drop another"
        );
        let mut dense = DecodeGraphSet::<()>::new(16);
        assert_eq!(
            waits(&mut dense, 1),
            GRAPH_RECORD_AFTER_STEPS as usize,
            "unpriced: the wait from the first count"
        );
        let mut unbounded = DecodeGraphSet::<()>::new(usize::MAX);
        assert_eq!(waits(&mut unbounded, 1), 0);
        assert_eq!(unbounded.budget_text(), "none");
        assert_eq!(set.budget_text(), "4");
    }

    /// **The drafter's pass of a card alone drops its least recently replayed width past its budget**, and never the
    /// width it just recorded: three widths held of a budget of three, the oldest replayed again, a fourth recorded
    /// drops the least recently replayed of the others; the budget's parts are the drafter's pass's.
    ///
    /// **Mutation.** Drop the most recently replayed, the width just recorded, or keep past the budget: a row fails.
    #[test]
    fn the_drafters_pass_drops_its_least_recently_replayed_width() {
        let mut set = DecodeGraphSet::<()>::priced(GRAPH_SPARE_COUNTS);
        let (pinned, spare) = graph_set_budget(true, false, &[2]);
        set.set_budget(&pinned, spare);
        assert_eq!(set.budget_parts(), (Vec::new(), 3));
        for width in [1, 2, 3] {
            set.hold(width, 0, ());
        }
        assert!(set.replayed(1).is_some());
        set.hold(4, 0, ());
        assert_eq!(set.evictions(), 1);
        assert!(set.contains(1) && !set.contains(2) && set.contains(3) && set.contains(4));
        assert!(set.replayed(3).is_some());
        set.hold(5, 0, ());
        assert!(set.contains(3) && set.contains(5) && !set.contains(1) && set.contains(4));
        assert_eq!((set.recorded(), set.evictions()), (3, 2));
        // a detach gives the plain pass's budget back over the padded counts
        set.clear();
        let (pinned, spare) = graph_set_budget(false, false, &[2]);
        set.set_budget(&pinned, spare);
        assert_eq!(set.budget_parts(), (vec![2], GRAPH_SPARE_COUNTS));
    }

    /// A step pads to the least recorded count not below it, and runs exact past the last.
    #[test]
    fn a_step_pads_to_the_next_recorded_count() {
        let counts = [3, 8, 9, 11, 12];
        let padded: Vec<u32> = (1..=14).map(|m| padded_rows(m, &counts)).collect();
        assert_eq!(padded, [3, 3, 3, 8, 8, 8, 8, 8, 9, 11, 11, 12, 13, 14]);
        assert_eq!(padded_rows(5, &[]), 5);
        // every count of the subset is its own padding, and no padding passes the next count up
        for pair in PADDED_COUNTS.windows(2) {
            assert_eq!(padded_rows(pair[1], PADDED_COUNTS), pair[1]);
            assert_eq!(padded_rows(pair[0] + 1, PADDED_COUNTS), pair[1]);
        }
    }

    /// A graph is recorded only when the card holds it and the margin; anything short launches directly, and a figure
    /// near the top of the range does not wrap.
    #[test]
    fn a_graph_is_recorded_only_beside_the_margin() {
        let estimate = graph_bytes_of_nodes(1236);
        assert!(graph_fits(1 << 30, estimate, DECODE_GRAPH_MARGIN));
        assert!(graph_fits(
            estimate + DECODE_GRAPH_MARGIN,
            estimate,
            DECODE_GRAPH_MARGIN
        ));
        assert!(!graph_fits(
            estimate + DECODE_GRAPH_MARGIN - 1,
            estimate,
            DECODE_GRAPH_MARGIN
        ));
        assert!(!graph_fits(0, estimate, 0));
        assert!(graph_fits(estimate, estimate, 0));
        assert!(!graph_fits(u64::MAX - 1, estimate, u64::MAX));
    }
}
