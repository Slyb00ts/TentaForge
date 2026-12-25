// =============================================================================
// File: stream/graph.rs
// Description: The `Stream` engine's decode step replayed as a recorded CUDA graph: a decode pass of 1 to
//              `SLICED_DECODE_ROWS` rows with its head is captured once a row count (the hybrid and dense engines'
//              `DecodeGraphSet`, capture gate and exec update), replayed while its reach is the one it was recorded at
//              and retargeted in place where the reach moves; the reach rule both the replay and the plain step read;
//              the graph's nodes and the working set's graphs part.
// Example: let reach = decode_reach(reached_blocks, limits.max_blocks);
// =============================================================================

//! **What a replay launches.** Exactly the kernels, in the same order and with the same arguments, that the plain pass of
//! the same rows and reach launches ([`NvidiaStreamEngine::launches`] over the same [`PassShape`]): the capture records that
//! very call. Every argument of a decode pass is one of
//!
//! - a step buffer, a weight or an arena of the pool or the pages: addresses the engine keeps for its life (the step
//!   buffers' tails and the one budget's arenas are reservations mapped in place, never moved), whose contents the host
//!   writes before the launch (the stream's rows, the staged n-gram side rows, ids, positions, lengths, the seats' pages,
//!   starts and counts, the seat tables);
//! - a figure of the row count `m` (grids, the products' slices and tilings, the router's road, the head's rows);
//! - a figure of the shape or the engine's limits (the indexer's score stride and selection words, the attention plan,
//!   whose decode grid the stream engine never narrows);
//! - **the reach** ([`decode_reach`]): the seat table's stride and the indexer's row-score chunks, the only figure of a
//!   decode pass that follows the rows' positions. It is the graph's key beside `m`: a step whose reach differs from the
//!   graph's retargets it (one capture and one `cuGraphExecUpdate`, the same nodes with their new arguments) before the
//!   replay, both ways, so a replay never launches a figure the plain step would not.
//!
//! Nothing between the launches reads the card (the pass's one wait is after its head, outside the graph), so the whole
//! pass is captured. **A tensor group's rank** (`tp::stream_group`) records its pass the same way, its exchange's two
//! all-reduces a layer among the launches: an all-reduce's arguments are its partial, inbox and flag addresses, the
//! element count, the stride and the wait's budget, fixed for a row count, and its epoch is a word of the rank's own flag
//! block that its kernels advance (`tp::exchange`), so a replay meets the other rank's at the same epochs the plain
//! launches would. Every rank replays (or retargets) at the same step, since the ranks' passes have the same rows and
//! reach; a rank whose capture is skipped launches its kernels directly, the same kernels. A prompt pass, a wide pass, a headless pass and a pass of more than [`SLICED_DECODE_ROWS`] rows are
//! never captured; a step whose capture is skipped (the card's gate not free in time) or declined (no room beside the
//! margin) launches its kernels directly, the same bits.
//!
//! **Unlike vLLM's full graphs** a step is never padded to a captured batch size: a row count's order is its own (the
//! products' tilings change with it), so each count of 1 to [`SLICED_DECODE_ROWS`] has its own graph and a padded row would
//! change no bit only by a proof this engine does not have. There is no piecewise mode: the whole decode pass is one graph.
//!
//! **Why one graph, not pieces.** A steady replay's `cuGraphLaunch` takes 2 us of host time and the card starts within
//! 1 to 9 us of it (Qwen4-35B-A3B, 1,254 nodes, on the GB10); the 823 us a launch nsys showed was its own
//! `--cuda-graph-trace=node`. The same pass captured as 2, 4 and 8 graphs of consecutive layers launched back to back took
//! 4, 7 and 15 us and ran no faster on the card, and their first launch after an update took 440 to 760 us of host time
//! against one graph's 190 to 230 (`evidence/TF-P02-140/gb10-tenta-qwen4-decode-past-llamacpp-20261209.md`). A recorded graph is
//! uploaded at its recording (`cuGraphUpload`), so the first step that replays it pays none of that.

use super::step::{PassShape, RunGroup};
use super::{NvidiaStreamEngine, R, SLICED_DECODE_ROWS, StreamEngineShape};
use crate::emitter::kernels::{k_slices, stream_qsa};
use crate::engine::graphs::{
    DecodeGraphSet, GraphWeights, graph_bytes_of_nodes, graphs_enabled, sm86_graph_bytes,
    sm121a_graph_bytes, warm_rows_of,
};
use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow, fail};
use crate::kernel::Target;

/// **The least reach of a decode pass, in pool blocks**: one chunk of the indexer's row scores
/// ([`stream_qsa::SCORE_ROW_BLOCKS`] indexer blocks, 1,024 positions), so a request's first thousand positions retarget
/// nothing.
pub(crate) const DECODE_REACH_FLOOR: usize =
    (stream_qsa::SCORE_ROW_BLOCKS / stream_qsa::INDEX_KEYS_PER_POOL_BLOCK) as usize;

/// **A decode pass's reach**: the pool blocks its furthest row reaches (`reached`) rounded up to a power of two, at least
/// [`DECODE_REACH_FLOOR`], at most the seat table's `max_blocks`. The seat table's stride and the indexer's row-score
/// chunks are launched at it; a row reads no block past its own position and a score chunk past a row's blocks returns
/// at once, so the bits are those of any reach that holds the row. A power of two keeps the retargets of a growing request
/// to one a doubling.
#[must_use]
pub(crate) fn decode_reach(reached: usize, max_blocks: usize) -> usize {
    reached
        .next_power_of_two()
        .max(DECODE_REACH_FLOOR)
        .min(max_blocks)
}

/// **The pool blocks the furthest of `rows` reaches**, at most the seat table's `max_blocks`: what a decode pass's reach is
/// read from, at its launch and where a chained round asks for its road.
#[must_use]
pub(crate) fn reached_blocks(rows: &[StepRow], max_blocks: usize) -> usize {
    rows.iter()
        .map(|row| (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1)
        .max()
        .unwrap_or(1)
        .min(max_blocks)
}

/// **How a decode pass reaches the card.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeRoad {
    /// One launch: its count's graph, recorded at its reach. The one road a round that waits on a host word may take
    /// (`stream::chain`): the word is stored by the thread that queues the round, so whatever the round queues behind its
    /// wait must fit the stream's queue whole, and no figure of that queue's depth is documented.
    Replay,
    /// One launch after a wait for the stream: a graph to record, or to retarget to its reach.
    Record,
    /// Every kernel on its own, more launches than the stream's queue holds: a count past the recorded ones, or graphs off.
    Kernels,
}

/// **The road of a decode pass of `m` rows at `reach`**, `graph_rows` the most rows a graph is recorded of (zero with graphs
/// off) and `recorded` the reach the graph of `m` rows stands at (`None` where it is not recorded).
#[must_use]
pub(crate) const fn decode_road(
    m: u32,
    graph_rows: u32,
    recorded: Option<u32>,
    reach: u32,
) -> DecodeRoad {
    match recorded {
        _ if m == 0 || m > graph_rows => DecodeRoad::Kernels,
        Some(at) if at == reach => DecodeRoad::Replay,
        _ => DecodeRoad::Record,
    }
}

/// **The decode row counts the engine records a graph of**: 1 to [`SLICED_DECODE_ROWS`], capped at the seats, the pass's
/// rows and its logit rows ([`warm_rows_of`]); none with graphs off ([`graphs_enabled`]).
#[must_use]
pub(crate) fn decode_graph_rows(limits: &EngineLimits) -> u32 {
    if !graphs_enabled() {
        return 0;
    }
    warm_rows_of(SLICED_DECODE_ROWS as usize, limits) as u32
}

/// The nodes of a decode product of `k x n` (`n` as the engine pads it): the sliced product and the sum of its slices
/// where [`k_slices::k_slices`] cuts it, else one launch. A `Q8_0` and a `BF16` product of a shape take the same.
fn product_nodes(target: Target, k: u32, n: u32) -> u64 {
    if sliced(target, k, n) { 2 } else { 1 }
}

/// Whether [`k_slices::k_slices`] cuts a decode product of `k x n`.
const fn sliced(target: Target, k: u32, n: u32) -> bool {
    k_slices::k_slices(target, k, n) > 1
}

/// **The nodes of the decode graph of `m` rows of an engine of `shape` on `target`**, `plan_rows` the rows a decode
/// attention launch carries (`FlashDecodePlan::rows`): every launch of [`NvidiaStreamEngine::launches`] over a decode
/// [`PassShape`], counted as it makes them (a `Q8_0` product whose sliced launch the kernel would refuse runs as one, so this
/// is at most one a product over the count). A product whose reader sums its slices (the mix, the write, the shared
/// expert's activations and the combine) is one launch; the QSA layer's key, value and indexer products are summed by
/// one launch together, a decode pass's `[beta | alpha]` is one product and one sum of its halves. The card test holds
/// a captured graph to it.
#[must_use]
pub(crate) fn decode_graph_nodes(
    shape: &StreamEngineShape,
    target: Target,
    m: u32,
    plan_rows: u32,
) -> u64 {
    let e = &shape.engine;
    let p = |k: u32, n: u32| product_nodes(target, k, n.next_multiple_of(16));
    let cut = |k: u32, n: u32| sliced(target, k, n.next_multiple_of(16));
    let (hidden, stream) = (e.hidden, shape.stream_width());
    let channels = crate::engine::channels(e);
    let inner = e.value_heads * e.width;
    let qd = e.q_heads * e.head_dim;
    let kv = e.kv_heads * e.head_dim;
    // a gated residual's read: the norm (the block before's write in it where `fused_write`), `[down | inject]` (its
    // slices the mix's), the mix, `up` and the read; a write on its own adds itself and the sum of its output's slices
    let read = 4 + p(shape.rank, stream);
    let fused = super::fused_write(hidden);
    let write = |y_sliced: bool| if fused { 0 } else { 1 + u64::from(y_sliced) };
    // the block before's write on its own (where a layer precedes it), the n-gram decode, its key and value, the gate and
    // the convolution
    let ngram = u64::from(shape.table_layer > 0)
        + 3
        + p(shape.table_values(), stream)
        + p(shape.table_values(), hidden);
    // `[q k v]` and `z`, `[beta | alpha]` (one product of both halves and one sum where the halves cut alike, as
    // `NvidiaStreamEngine::gdn` runs it), the convolution, the delta rule, the output's activations and `ssm_out` (its
    // slices the next read's)
    let heads = e.value_heads;
    let halves = k_slices::k_slices(target, hidden, heads);
    let beta_alpha = if m <= super::WARP_PRODUCT_ROWS
        && halves > 1
        && halves == k_slices::k_slices(target, hidden, 2 * heads)
    {
        2
    } else {
        2 * p(hidden, heads)
    };
    let gdn =
        p(hidden, channels) + p(hidden, inner) + beta_alpha + 3 + 1 + write(cut(inner, hidden));
    // q, k and v and the indexer's two products (the four's slices summed in one launch), the prep, the indexer's prep,
    // ring, row scores and selection, the attention's split and combine a launch of rows, the output's activations and
    // `attn_output` (its slices the next read's)
    let attention = 2 * u64::from(m.div_ceil(plan_rows.max(1)));
    let index = shape.index_heads * shape.index_width;
    let four_cut = cut(hidden, kv) || cut(hidden, index) || cut(hidden, shape.index_width);
    let qsa = p(hidden, 2 * qd)
        + 4
        + u64::from(four_cut)
        + 5
        + attention
        + 1
        + 1
        + write(cut(qd, hidden));
    // the router's logits and rule, the grouping, the activations, gate-up, SiLU, down, the shared expert's gate, up,
    // activations (their slices summed in it) and down, and the combine (the down's slices summed in it)
    let routed = 7 + 4 + 1;
    // a mixer's write is its ffn read's (counted with the mixer); a routed block's the next read's, but before the n-gram
    // layer (counted there) and the first layer's, which has none
    // (a span's stage records its own layers, the n-gram layer where it runs it, the head on the last)
    let mut nodes = if shape.holds_table() { ngram } else { 0 };
    for layer in shape.stage_layers() {
        let mixer = if shape.is_attention(layer) { qsa } else { gdn };
        let routed_write = if layer + 1 == shape.table_layer {
            0
        } else {
            write(false)
        };
        nodes += 2 * read + mixer + routed + routed_write;
        // a group's rank: the mixer's output slices summed into its partial and both partials all-reduced
        // (`NvidiaStreamEngine::reduced`)
        if shape.group.is_some() {
            let mixer_out = if shape.is_attention(layer) {
                cut(qd, hidden)
            } else {
                cut(inner, hidden)
            };
            nodes += 2 + u64::from(mixer_out);
        }
    }
    // the final read (the last block's write in it), the head's activations and the head
    if shape.last_stage() {
        nodes + read + 1 + p(hidden, e.vocabulary)
    } else {
        nodes + 1
    }
}

/// **The card memory an sm_86 card holds for one decode graph of a tensor group's rank**, at least: Qwen4-35B-A3B Q4_K_M's
/// pair recorded eight graphs a rank (1,444 and 1,438 counted nodes) at the seal and its cards held 99.2 MB more for them
/// (the free figure after the load, the pool and one seat's recurrent page priced apart), 12.4 MB a graph, where the
/// one-card row ([`sm86_graph_bytes`], 9,528,356 B at 1,444 nodes) prices 76.3 MB; the card test read 12,582,912 B for a
/// rank's last graph (`plugin::stream_group_card_tests`,
/// `evidence/TF-P02-104/nvidia-stream-group-decode-graphs-sm86-20261219.md`). A rank's graph launches its exchange's
/// all-reduces among its kernels over memory mapped from the other card.
pub(crate) const SM86_GROUP_RANK_GRAPH_BYTES: u64 = 12 << 20;

/// **The working set's graphs part of an engine of `shape` over `limits` on `target`**: one graph a recorded row count
/// ([`decode_graph_rows`]), each priced at the widest count's nodes by the target's row (sm_121a's own row of the stream
/// graph, [`GraphWeights::Stream`]; sm_86's Q4_K_M row, which holds one card's stream graphs, and for a tensor group's
/// rank [`SM86_GROUP_RANK_GRAPH_BYTES`] at least; [`graph_bytes_of_nodes`] elsewhere), the hybrid engine's rule; empty
/// with graphs off.
#[must_use]
pub(crate) fn graph_parts(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    target: Option<Target>,
) -> Vec<u64> {
    let rows = decode_graph_rows(limits);
    if rows == 0 {
        return Vec::new();
    }
    let e = &shape.engine;
    let counted = target.unwrap_or(Target::Sm86);
    let plan_rows =
        crate::engine::flash_decode_plan(counted, e.head_dim, e.q_heads, e.kv_heads, limits)
            .map_or(1, |plan| plan.rows);
    let priced = |nodes: u64| match target {
        Some(Target::Sm86) if shape.group.is_some() => {
            sm86_graph_bytes(nodes).max(SM86_GROUP_RANK_GRAPH_BYTES)
        }
        Some(Target::Sm86) => sm86_graph_bytes(nodes),
        Some(Target::Sm121a) => sm121a_graph_bytes(nodes, GraphWeights::Stream),
        _ => graph_bytes_of_nodes(nodes),
    };
    let mut parts =
        vec![priced(decode_graph_nodes(shape, counted, rows, plan_rows)); rows as usize];
    if limits.verify_lanes > 0 {
        let verify = priced(verify_graph_nodes(shape, limits, target));
        parts.extend(std::iter::repeat_n(verify, VERIFY_GRAPHS));
    }
    parts
}

/// **The nodes a verify graph is priced at**: the decode graph's of [`VERIFY_GRAPH_ROWS`] rows. A verify pass is a decode
/// pass of its rows to the products, the attention and the head, its recurrences and the indexer's opening one launch of
/// each a run group, as a decode pass's of one piece; the verify card test holds a recorded verify graph within it.
#[must_use]
pub(crate) fn verify_graph_nodes(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    target: Option<Target>,
) -> u64 {
    let e = &shape.engine;
    let counted = target.unwrap_or(Target::Sm86);
    let plan_rows =
        crate::engine::flash_decode_plan(counted, e.head_dim, e.q_heads, e.kv_heads, limits)
            .map_or(1, |plan| plan.rows);
    decode_graph_nodes(shape, counted, VERIFY_GRAPH_ROWS, plan_rows)
}

/// The engine's decode graph set: every recorded count pinned, none spare (`rows` counts, all priced).
pub(crate) fn decode_graph_set(rows: u32) -> DecodeGraphSet {
    let mut set = DecodeGraphSet::priced(0);
    set.set_budget(&(1..=rows).collect::<Vec<u32>>(), 0);
    set
}

/// **The most rows of a verify pass that replays a graph**: a lone seat's widest verify (the drafter's block of 16, its
/// anchor's row among them) and two seats of eight.
pub(crate) const VERIFY_GRAPH_ROWS: u32 = 16;

/// **The verify graphs the engine holds at once**, the least recently replayed dropped past them: a lone seat's verify
/// takes a few lengths (its round gate's), each a graph.
pub(crate) const VERIFY_GRAPHS: usize = 4;

/// **The key of a verify pass's graph**: its saved set and its runs, where every run has one length (a lone seat's run,
/// or several seats' runs of one length) and the pass holds at most [`VERIFY_GRAPH_ROWS`] rows; `None` otherwise (the pass
/// launches its kernels directly). A verify pass's launches are a function of its rows, its reach and these alone: the
/// saved set names the buffers its GDN, n-gram and indexer inputs are kept in, and the runs' length and count are the
/// recurrences' and the indexer's opening's launches (`RunGroup`); the runs' pages, starts and counts are words of the
/// run arrays, whose addresses the engine keeps, and no launch reads a row's position from the host.
#[must_use]
pub(crate) fn verify_graph_key(set: usize, groups: &[RunGroup]) -> Option<u32> {
    let [group] = groups else {
        return None;
    };
    let rows = group.per.checked_mul(group.seats)?;
    (set < 2 && group.per > 0 && group.per < 64 && rows > 0 && rows <= VERIFY_GRAPH_ROWS)
        .then_some(set as u32 | (group.per << 1) | (group.seats << 7))
}

/// The engine's verify graph set: nothing pinned, [`VERIFY_GRAPHS`] spare, priced by the working set.
pub(crate) fn verify_graph_set() -> DecodeGraphSet {
    let mut set = DecodeGraphSet::priced(VERIFY_GRAPHS);
    set.set_budget(&[], VERIFY_GRAPHS);
    set
}

/// Which of the engine's graph sets a replay reads.
#[derive(Clone, Copy)]
enum Graphs {
    Decode,
    Verify,
}

impl NvidiaStreamEngine {
    /// **The road a decode pass of `rows` (one a seat) takes now** ([`decode_road`]).
    pub(super) fn road_of(&self, rows: &[StepRow]) -> DecodeRoad {
        let m = rows.len() as u32;
        let graph_rows = if self.graph_set.enabled() {
            self.graph_rows
        } else {
            0
        };
        let max_blocks = self.limits.max_blocks;
        let reach = decode_reach(reached_blocks(rows, max_blocks), max_blocks) as u32;
        decode_road(m, graph_rows, self.graph_set.recorded_grid(m), reach)
    }

    /// **Queues a decode pass `s` with its head**: its recorded graph replayed, retargeted first where it was recorded at
    /// another reach, recorded at this step where it has none; its kernels directly where the count records none (graphs
    /// off, past [`decode_graph_rows`]) or the capture is skipped or declined.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn launch_decode(&mut self, s: &PassShape) -> R<()> {
        if !self.graph_set.enabled() || s.m > self.graph_rows {
            return self.launches(s, true);
        }
        self.replay_graph(Graphs::Decode, s.m, s)
    }

    /// **Queues a verify pass `s` with its head** (`stream::verify`): the graph of its key ([`verify_graph_key`]) replayed
    /// as a decode pass's is, retargeted where its reach moved, recorded at its first use while a spare graph is free (else
    /// after the set's wait, dropping the least recently replayed); its kernels directly where it has no key or none is
    /// recorded. The same launches either way, so the same bits.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn launch_verify(&mut self, s: &PassShape, key: Option<u32>) -> R<()> {
        match key {
            Some(key) if self.verify_graphs.enabled() && s.m <= VERIFY_GRAPH_ROWS => {
                self.replay_graph(Graphs::Verify, key, s)
            }
            _ => self.launches(s, true),
        }
    }

    /// The decode or the verify graph set, beside the card and the engine's stream.
    fn graphs_of(
        &mut self,
        which: Graphs,
    ) -> (
        &mut DecodeGraphSet,
        &crate::driver::Card,
        &crate::driver::Stream,
    ) {
        let set = match which {
            Graphs::Decode => &mut self.graph_set,
            Graphs::Verify => &mut self.verify_graphs,
        };
        (set, &self._card, &self.stream)
    }

    /// **Replays the graph `key` of `which` for pass `s`**: retargeted first where it was recorded at another reach,
    /// recorded at this step where it has none; the pass's kernels directly where the capture is skipped or declined.
    ///
    /// # Errors
    /// A driver refusal.
    fn replay_graph(&mut self, which: Graphs, key: u32, s: &PassShape) -> R<()> {
        let reach = s.table_blocks;
        if self
            .graphs_of(which)
            .0
            .recorded_grid(key)
            .is_some_and(|recorded| recorded != reach)
        {
            let Some(template) = self.capture_decode(s)? else {
                // the capture was skipped: the graph keeps a reach this step must not replay
                self.graphs_of(which).0.note_eager_step();
                return self.launches(s, true);
            };
            // the update is not made under a replay in flight: a plain pass waited for its card, a chained round given its
            // tokens is waited for here, and a round behind one in flight never comes here ([`DecodeRoad::Replay`])
            self.stream.synchronize().map_err(fail)?;
            // a refused update drops the graph, which records afresh below
            let _ = self.graphs_of(which).0.retarget(key, &template, reach);
        }
        if !(self.graphs_of(which).0.contains(key) || self.record_graph(which, key, s)?)
            || !{
                let (set, _, stream) = self.graphs_of(which);
                set.launch(key, stream)?
            }
        {
            self.graphs_of(which).0.note_eager_step();
            self.launches(s, true)?;
        }
        Ok(())
    }

    /// Records the decode graph of pass `s` where the card has room for it beside the margin; answers whether it is
    /// recorded (a declined or skipped count steps directly).
    ///
    /// # Errors
    /// A driver refusal other than the card running out of memory.
    fn record_decode_graph(&mut self, s: &PassShape) -> R<bool> {
        self.record_graph(Graphs::Decode, s.m, s)
    }

    /// Records graph `key` of `which`, the launches of pass `s`, where it is worth capturing and the card has room for it
    /// beside the margin; answers whether it is recorded.
    ///
    /// # Errors
    /// A driver refusal other than the card running out of memory.
    fn record_graph(&mut self, which: Graphs, key: u32, s: &PassShape) -> R<bool> {
        let (set, card, _) = self.graphs_of(which);
        if !set.worth_capturing(card, key)? {
            return Ok(false);
        }
        let Some(template) = self.capture_decode(s)? else {
            return Ok(false);
        };
        let (set, card, _) = self.graphs_of(which);
        let recorded = set.admit(card, key, s.table_blocks, template)?;
        if recorded {
            // its first launch then pays no upload (at the seal, every recorded count's first served step)
            let (set, _, stream) = self.graphs_of(which);
            set.upload(key, stream).map_err(fail)?;
        }
        Ok(recorded)
    }

    /// Captures the launches of decode pass `s` (nothing runs); `None` where the capture was skipped.
    ///
    /// # Errors
    /// A driver refusal.
    fn capture_decode(&self, s: &PassShape) -> R<Option<crate::driver::ffi::GraphTemplate>> {
        let Some(capture) = self.stream.begin_capture()? else {
            return Ok(None);
        };
        let launched = self.launches(s, true);
        let template = capture.end();
        launched?;
        Ok(Some(template?))
    }

    /// **Records the decode graphs of 1 to `rows` rows ahead of any step** (the seal's warm counts, capped at
    /// [`decode_graph_rows`]) at the least reach, so no served step pays a capture until its reach first moves; stops at
    /// the first count the card has no room for. Answers the counts recorded.
    ///
    /// # Errors
    /// A driver refusal while recording.
    pub(crate) fn record_decode_graphs(&mut self, rows: usize) -> R<usize> {
        if !self.graph_set.enabled() {
            return Ok(0);
        }
        let top = rows.min(self.graph_rows as usize) as u32;
        let reach = decode_reach(1, self.limits.max_blocks) as u32;
        let mut recorded = 0;
        for m in 1..=top {
            if self.graph_set.contains(m) {
                continue;
            }
            // a graph records the drafter's captures where a decode pass of its rows puts them
            self.drafter_before_recording(m as usize)?;
            if !self.record_decode_graph(&PassShape::decode(m, reach))? {
                break;
            }
            recorded += 1;
        }
        if recorded > 0 {
            eprintln!(
                "tenta nvidia stream decode_graphs recorded_ahead={recorded} rows=1..={top} reach={reach} nodes={} \
                 last_card_bytes={} longest_capture_us={}",
                self.graph_set.nodes(top).unwrap_or(0),
                self.graph_set.last_bytes(),
                crate::driver::ffi::longest_capture_us(),
            );
        }
        Ok(recorded)
    }
}

/// What the card test reads of the engine's graphs.
#[cfg(test)]
impl NvidiaStreamEngine {
    /// Turns the decode graphs off (every decode step its kernels directly) or back on.
    pub(crate) const fn set_decode_graphs(&mut self, on: bool) {
        self.graph_set.set_enabled(on);
    }

    /// **A diagnostic: the replay of the decode graph of `m` rows timed `reps` times** over the buffers the last decode
    /// pass of `m` rows left, at the reach its graph holds (its replays write the same seats' state again, so the bits
    /// after it are not a step's). The graph is retargeted to twice its reach and back first, as a served step's retarget
    /// leaves it, and with `upload` uploaded (`cuGraphUpload`) after that update. Answers, in microseconds, `[the first
    /// launch's host time, the first launch to the card's wait returned, then the medians of the launch's host time,
    /// launch to the card's wait returned, the card's time of a replay queued behind another, then the upload call's host
    /// time, the plain pass's launches' host time and their launch to the card's wait returned]`.
    pub(crate) fn time_decode_replays(&mut self, m: u32, reps: usize, upload: bool) -> R<[f64; 8]> {
        let reach = self
            .graph_set
            .recorded_grid(m)
            .expect("a decode pass of m rows recorded its graph");
        for at in [2 * reach, reach] {
            let template = self
                .capture_decode(&PassShape::decode(m, at))?
                .expect("a capture");
            self.graph_set.retarget(m, &template, at).map_err(fail)?;
        }
        let uploaded = std::time::Instant::now();
        if upload {
            self.graph_set.upload(m, &self.stream).map_err(fail)?;
        }
        let upload_us = uploaded.elapsed().as_secs_f64() * 1e6;
        self.stream.synchronize().map_err(fail)?;
        let (e0, e1) = (
            self._card.create_event().map_err(fail)?,
            self._card.create_event().map_err(fail)?,
        );
        let (mut host, mut wall, mut card) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..=reps {
            let t0 = std::time::Instant::now();
            assert!(self.graph_set.launch(m, &self.stream).map_err(fail)?);
            let t1 = std::time::Instant::now();
            self.stream.synchronize().map_err(fail)?;
            let t2 = std::time::Instant::now();
            host.push(t1.duration_since(t0).as_secs_f64() * 1e6);
            wall.push(t2.duration_since(t0).as_secs_f64() * 1e6);
            // the card's own time: a replay queued while the one before still runs
            assert!(self.graph_set.launch(m, &self.stream).map_err(fail)?);
            e0.record(Some(&self.stream)).map_err(fail)?;
            assert!(self.graph_set.launch(m, &self.stream).map_err(fail)?);
            e1.record(Some(&self.stream)).map_err(fail)?;
            self.stream.synchronize().map_err(fail)?;
            card.push(f64::from(e1.elapsed_ms_since(&e0).map_err(fail)?) * 1e3);
        }
        // the plain pass's launches, for reference
        let t0 = std::time::Instant::now();
        self.launches(&PassShape::decode(m, reach), true)?;
        let plain_host = t0.elapsed().as_secs_f64() * 1e6;
        self.stream.synchronize().map_err(fail)?;
        let plain_wall = t0.elapsed().as_secs_f64() * 1e6;
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let first = (host.remove(0), wall.remove(0));
        card.remove(0);
        Ok([
            first.0,
            first.1,
            median(host),
            median(wall),
            median(card),
            upload_us,
            plain_host,
            plain_wall,
        ])
    }

    /// `(recorded verify graphs, verify passes of a key launched directly)`.
    pub(crate) fn verify_graph_figures(&self) -> (usize, u64) {
        (
            self.verify_graphs.recorded(),
            self.verify_graphs.eager_steps(),
        )
    }

    /// `(the most nodes of a recorded verify graph, the nodes a verify graph is priced at)`.
    pub(crate) fn verify_graph_nodes_figures(&self) -> (u64, u64) {
        (
            self.verify_graphs.most_nodes() as u64,
            verify_graph_nodes(&self.shape, &self.limits, Some(self.target)),
        )
    }

    /// `(nodes, card bytes)` of every graph instantiated so far.
    pub(crate) const fn decode_graphs_measured(&self) -> (u64, u64) {
        self.graph_set.measured()
    }

    /// `(recorded graphs, decode steps launched directly, the reach the graph of `m` rows holds, its nodes, the nodes
    /// priced for it, the card bytes the last graph instantiated took)`.
    pub(crate) fn decode_graph_figures(
        &self,
        m: u32,
    ) -> (usize, u64, Option<u32>, usize, u64, u64) {
        let plan_rows = self.kernels.flash.plan.rows;
        (
            self.graph_set.recorded(),
            self.graph_set.eager_steps(),
            self.graph_set.recorded_grid(m),
            self.graph_set.nodes(m).unwrap_or(0),
            decode_graph_nodes(&self.shape, self.target, m, plan_rows),
            self.graph_set.last_bytes(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A decode pass's reach is a power of two of its blocks between one score chunk and the table**, and holds every
    /// block its furthest row reaches.
    ///
    /// **Mutation caught:** the floor dropped (a request's first positions retarget at every doubling), the cap dropped (a
    /// stride past the seat table), the rounding dropped (a retarget every 16 positions).
    #[test]
    fn a_decode_passs_reach_is_a_power_of_two_between_a_score_chunk_and_the_table() {
        assert_eq!(DECODE_REACH_FLOOR, 64);
        assert_eq!(decode_reach(1, 2_048), 64);
        assert_eq!(decode_reach(64, 2_048), 64);
        assert_eq!(decode_reach(65, 2_048), 128);
        assert_eq!(decode_reach(1_500, 2_048), 2_048);
        assert_eq!(decode_reach(1_500, 1_600), 1_600);
        assert_eq!(decode_reach(10, 32), 32);
        for reached in 1..3_000 {
            let reach = decode_reach(reached, 2_049);
            assert!(reach >= reached.min(2_049));
            // the indexer's chunks at the reach hold the furthest row's blocks: `(position + 1) / 4` at most four a block
            assert!(
                reach * stream_qsa::INDEX_KEYS_PER_POOL_BLOCK as usize >= reached.min(2_049) * 4
            );
        }
    }

    /// **A decode pass is one launch only where its own count's graph stands at its own reach**, over every count to the
    /// widest pass, every recorded reach and graphs off: a chained round may wait on a host word on that road alone.
    ///
    /// **Mutation caught:** a count past the recorded ones answered as anything but its kernels (32 clients' first round
    /// behind one in flight queued 1,250 launches behind the word its own thread was to store and never returned), a graph
    /// at another reach or none taken for a replay (its record waits for the stream, which waits for the word).
    #[test]
    fn a_decode_pass_is_one_launch_only_where_its_graph_stands_at_its_reach() {
        let recorded_rows = SLICED_DECODE_ROWS;
        for graph_rows in [0, 4, recorded_rows] {
            for m in 0..=crate::stream::STREAM_MAX_ROWS as u32 {
                for reach in [64_u32, 128, 2_048] {
                    for recorded in [None, Some(64), Some(128), Some(2_048)] {
                        let road = decode_road(m, graph_rows, recorded, reach);
                        let one = (1..=graph_rows).contains(&m);
                        assert_eq!(
                            road == DecodeRoad::Replay,
                            one && recorded == Some(reach),
                            "{m} rows of {graph_rows}, {recorded:?} against {reach}"
                        );
                        assert_eq!(road == DecodeRoad::Kernels, !one, "{m} of {graph_rows}");
                    }
                }
            }
        }
        assert_eq!(
            decode_road(recorded_rows + 1, recorded_rows, Some(64), 64),
            DecodeRoad::Kernels
        );
        let row = |position| StepRow {
            slot: 0,
            token: 0,
            position,
        };
        assert_eq!(reached_blocks(&[row(0), row(1_023), row(15)], 2_048), 64);
        assert_eq!(reached_blocks(&[row(1_024)], 2_048), 65);
        assert_eq!(reached_blocks(&[row(40_000)], 2_048), 2_048);
        assert_eq!(reached_blocks(&[], 2_048), 1);
    }

    /// **A verify pass has a graph key only where its runs are of one length and it holds at most [`VERIFY_GRAPH_ROWS`]
    /// rows**, and the key tells apart every saved set, run length and run count it admits.
    ///
    /// **Mutation caught:** the saved set left out of the key (a pass of set 1 would replay set 0's buffers), runs of two
    /// lengths keyed (their indexer opens two groups), or a pass past the priced rows keyed.
    #[test]
    fn a_verify_graphs_key_names_its_saved_set_and_runs() {
        let group = |per, seats| RunGroup {
            row: 0,
            run: 0,
            seats,
            per,
        };
        let mut seen = std::collections::HashSet::new();
        for set in 0..2 {
            for per in 1..=VERIFY_GRAPH_ROWS {
                for seats in 1..=VERIFY_GRAPH_ROWS / per {
                    let key = verify_graph_key(set, &[group(per, seats)]).expect("keyed");
                    assert!(seen.insert(key), "{set} {per} {seats}");
                }
            }
        }
        assert_eq!(verify_graph_key(0, &[group(9, 2)]), None, "past the rows");
        assert_eq!(verify_graph_key(0, &[group(3, 1), group(5, 1)]), None);
        assert_eq!(verify_graph_key(2, &[group(3, 1)]), None);
        let set = verify_graph_set();
        assert_eq!(set.budget(), VERIFY_GRAPHS);
        assert!(set.is_priced());
    }

    /// **A graph set records every count it pins and nothing past it**, and the working set prices one graph a count.
    #[test]
    fn the_graphs_part_prices_one_graph_a_recorded_count() {
        let set = decode_graph_set(8);
        assert_eq!(set.budget(), 8);
        assert!(set.is_priced());
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 256,
            max_blocks: 128,
            max_rows: 128,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        if graphs_enabled() {
            assert_eq!(decode_graph_rows(&limits), 4, "capped at the seats");
        }
        // sm_121a's row: the 1,734-node graph of Qwen4-35B-A3B at 4 MiB, six of them past the 25,137,152 B six took; the
        // fused pass's 1,284 nodes keep the row a node (the graph's bytes follow its nodes' parameter blocks, fewer of
        // them) and still round to the same two chunks, so its price stays at what the larger graph was measured to take
        assert_eq!(sm121a_graph_bytes(1_734, GraphWeights::Stream), 4 << 20);
        assert!(6 * sm121a_graph_bytes(1_734, GraphWeights::Stream) >= 25_137_152);
        assert_eq!(sm121a_graph_bytes(1_284, GraphWeights::Stream), 4 << 20);
    }
}
