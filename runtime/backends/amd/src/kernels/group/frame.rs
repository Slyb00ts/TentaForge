// =============================================================================
// File: frame.rs
// Description: The segment bookkeeping of one tensor-parallel step of a dense card, shared by the
//              dense engine's layer plan and Gemma 4's engine (ADR-0049 amendment of 2026-12-06):
//              the gate the last exchange left, the handoff of the next, the slot parity, the
//              argument blocks published so far, and the all-reduce of a partial (the pair's
//              two-operand add, the rank tree past it, one-shot or two-shot).
// Example: frame.all_reduce(&mut road, &mut plan, (exchange, frame.next_parity()), output, rows)?;
// =============================================================================

//! **One step's exchanges, whatever engine queues them.** A step is cut into segments: each ends
//! with the copies of a card's partial into its peers' slots and the handoff signal of its
//! exchange, and the next starts behind a gate on every peer's signal of that exchange. Which
//! dispatches lie between two cuts is the engine's; where the cuts fall, which slot parity each
//! takes ([`slot_parity`]), and how the partials are summed is this frame's, so the dense engine's
//! Bielik plan and Gemma 4's engine sum the same way (ADR-0049 rule 2).
//!
//! An engine publishes a segment through its [`SegmentRoad`]: the dense engine's runner publishes
//! each as it is cut, Gemma 4's queues it in its wave and marks its gate and handoff at their
//! positions, and publishes the wave whole at the step's end.

use super::{
    ExchangeMap, FLAGS_RAISE, FLAGS_WAIT, FlagBlock, FlagRoad, Gate, TensorMeeting, TwoShot,
    slot_parity, tree_addresses,
};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{ElementwiseOp, elementwise_flat};
use crate::kernels::stage::{copy_exact, copy_list};
use std::io;
use std::sync::Arc;
use std::time::Instant;
use tenta_tensor_parallel::partition::{ExchangeAlgorithm, TreeAdd};

/// **Where an engine publishes a step's segments.**
pub(crate) trait SegmentRoad {
    /// Refuses a segment of `dispatches` at argument block `block` past what the road holds, for a
    /// pass of `width` rows of a group of `ranks`.
    ///
    /// # Errors
    ///
    /// The road's refusal by name.
    fn admit(&self, block: usize, dispatches: usize, ranks: usize, width: usize) -> io::Result<()>;

    /// Publishes `plan` as the step's next segment at argument block `block`, behind every signal
    /// of `gate` and lowering every signal of `handoff` once it has run; `completion` marks the
    /// step's last segment. Answers the packet the step's end is waited on by.
    ///
    /// # Errors
    ///
    /// A segment the road refuses, or a queue that refuses a packet.
    fn publish(
        &mut self,
        plan: &[Dispatch],
        block: usize,
        gate: &[u64],
        handoff: &[u64],
        completion: bool,
    ) -> io::Result<u64>;

    /// Waits for the step's last segment, `submitted` as [`Self::publish`] answered it.
    ///
    /// # Errors
    ///
    /// A step that faulted or outlived its deadline.
    fn wait(&mut self, submitted: u64) -> io::Result<()>;

    /// **Queues what `plan` holds now, ahead of the engine's next dispatch**, and leaves `plan` empty; the default
    /// leaves it in `plan`. [`GroupFrame::all_reduce`] calls it once the sums are in `plan`: a road whose engine
    /// builds its segments in `plan` (the dense engine's) keeps them there, in order, for the next cut; a road whose
    /// engine queues its own dispatches outside `plan` (Gemma 4's wave) must queue the sums here, or the add that
    /// writes the reduced rows would run after the engine's next dispatches have read them.
    ///
    /// # Errors
    ///
    /// A dispatch the road refuses.
    fn queue(&mut self, plan: &mut Vec<Dispatch>) -> io::Result<()> {
        let _ = plan;
        Ok(())
    }

    /// **Drops whatever the step queued and marked so far.** The frame's contract: any `Err` out of
    /// [`GroupFrame::cut`], [`GroupFrame::all_reduce`] or [`GroupFrame::finish`] (the road's refusal, a gate past
    /// the map, the remote road's check, a queue that refuses a dispatch) calls it before the error is answered, so
    /// the next step starts with no stale dispatch, gate or handoff. A road that publishes each segment as it is cut
    /// (the dense runner's) holds nothing between cuts: the default does nothing. An engine that queues its own
    /// dispatches outside the frame drops its wave itself where those fail.
    fn discard(&mut self) {}
}

/// **The rank tree's adds over `leaves`, the root written into `output`**: `(output, left,
/// right)` in plan order, an intermediate sum at slot `i` of `scratch` at `i · stride`
/// ([`tree_addresses`]). A group of one has no add.
pub(crate) fn rank_tree(
    adds: &[TreeAdd],
    leaves: &[u64],
    scratch: u64,
    stride: u64,
    output: u64,
) -> Vec<(u64, u64, u64)> {
    let Some((mut steps, (left, right))) = tree_addresses(adds, leaves, scratch, stride) else {
        return Vec::new();
    };
    steps.push((output, left, right));
    steps
}

/// **One add of the rank tree**, `output = left + right` over `count` values, its operands read in `forms` (zero for
/// `f32`; [`tree_forms`]).
pub(crate) fn tree_add(
    output: u64,
    (left, right): (u64, u64),
    count: usize,
    forms: u64,
) -> Dispatch {
    let mut arguments = elementwise_flat(output, left, right, 0, count, ElementwiseOp::Add);
    if forms != 0 {
        arguments.push((crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT, forms));
    }
    Dispatch {
        program: Program::Elementwise,
        barrier: true,
        workgroups: count.div_ceil(256) as u32,
        arguments,
    }
}

/// **The copy road's BF16 exchange** (TF-P02-104): this card's `count` `f32` values at `partial` rounded to BF16 into
/// the slot at `peer` (or a card's staging), two bytes a value: the values a mirrored MXFP4 product's
/// [`crate::kernels::qwen::GEMM_MXFP4_MIRROR_BF16`] stores, so a sum reads one format whichever product wrote the
/// partial.
pub(crate) fn pack_bf16(peer: u64, partial: u64, count: usize) -> Dispatch {
    Dispatch {
        program: Program::Elementwise,
        barrier: true,
        workgroups: count.div_ceil(256) as u32,
        arguments: elementwise_flat(peer, partial, partial, 0, count, ElementwiseOp::PackBf16),
    }
}

/// **The form a leaf of the rank tree is read in** (TF-P02-104): `f32` as it stands, or under the BF16 exchange this
/// card's own partial rounded and a peer's stored BF16 values.
pub(crate) const fn leaf_form(bf16: bool, own: bool) -> u64 {
    match (bf16, own) {
        (false, _) => 0,
        (true, true) => crate::kernels::qwen::OPERAND_ROUNDED,
        (true, false) => crate::kernels::qwen::OPERAND_STORED,
    }
}

/// **The operand forms of the rank tree's adds** (TF-P02-104): each add's elementwise forms word, a leaf in
/// `leaf(rank)`'s form and an inner sum `f32`, the inner adds in plan order and the root's apart; `None` for a tree of
/// no adds.
pub(crate) fn tree_forms(adds: &[TreeAdd], leaf: impl Fn(usize) -> u64) -> Option<(Vec<u64>, u64)> {
    use tenta_tensor_parallel::partition::TreeOperand;
    let form = |operand: TreeOperand| match operand {
        TreeOperand::Leaf(rank) => leaf(rank),
        TreeOperand::Node(_) => 0,
    };
    let word =
        |add: &TreeAdd| form(add.left) | (form(add.right) << crate::kernels::qwen::OPERAND_B_SHIFT);
    let (root, inner) = adds.split_last()?;
    Some((inner.iter().map(word).collect(), word(root)))
}

/// **The owner's half of a two-shot all-reduce** (ADR-0049 S24-9), between its two cuts: the rank
/// tree over this card's slice of every card's partial (`partial` its own, the slots of `parity`
/// the peers'), the intermediate sums into the tree's scratch at the slice's offset (`stride` a
/// node) and the root into its slice of `output`, then that slice copied into every peer's slot of
/// `gathered`. Under the BF16 exchange (`bf16`) a peer's slice is its stored BF16 values and this card's own is read
/// rounded, as the mixed engine's sum reads them (TF-P02-104).
pub(crate) fn two_shot_sum(
    map: &ExchangeMap,
    (adds, tree, stride): (&[TreeAdd], u64, u64),
    partial: u64,
    (parity, gathered): (usize, usize),
    output: u64,
    (two, bf16): (&TwoShot, bool),
) -> (Vec<Dispatch>, Vec<(u64, u64, usize)>) {
    let mine = two.mine();
    let offset = (mine.start * 4) as u64;
    let leaves = if bf16 {
        two.bf16_leaves(map, parity, partial)
    } else {
        two.leaves(map, parity, partial)
    };
    let own = map.group().rank();
    let (inner, root) = tree_forms(adds, |rank| leaf_form(bf16, rank == own)).unwrap_or_default();
    let forms = inner.into_iter().chain(std::iter::once(root));
    let mut plan: Vec<Dispatch> = rank_tree(adds, &leaves, tree + offset, stride, output + offset)
        .into_iter()
        .zip(forms)
        .map(|((sum, left, right), forms)| tree_add(sum, (left, right), mine.len(), forms))
        .collect();
    let gather = two.gather_ranges(map, gathered, output);
    plan.extend(copy_list(&gather));
    (plan, gather)
}

/// **The two-shot all-reduces this process has cut** (test builds only): a card test that forces two-shot reads it
/// to prove the road it forced is the road its rows took, and one that does not, that none was.
#[cfg(test)]
pub(crate) static TWO_SHOT_REDUCES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// `result`, the road's step discarded first where it is an error ([`SegmentRoad::discard`]).
fn discarded(road: &mut impl SegmentRoad, result: io::Result<()>) -> io::Result<()> {
    if result.is_err() {
        road.discard();
    }
    result
}

/// **One step's exchange bookkeeping on one card of a group**, made once every card has met.
pub(crate) struct GroupFrame {
    rank: usize,
    /// This card's partial, one exchange slot wide.
    pub(crate) partial: u64,
    /// The rank tree's intermediate sums past a pair, `0` for a pair.
    tree: u64,
    adds: Arc<[TreeAdd]>,
    pub(crate) map: Arc<ExchangeMap>,
    /// The values a row of the exchanged rows holds (the model's hidden width).
    row_values: usize,
    /// The bytes one slot, partial or intermediate sum holds: a node's stride in the tree.
    slot_bytes: u64,
    /// The argument blocks the step's segments took so far.
    next_block: usize,
    pending_gate: Option<Gate>,
    meeting: Arc<TensorMeeting>,
    begun: Instant,
    segments: usize,
    /// **The exchanges this pass has cut so far**, which a receive slot's parity is taken from
    /// ([`slot_parity`]).
    slot_cuts: usize,
    /// **How this step's all-reduces move their partials** (ADR-0049 S24-9).
    algorithm: ExchangeAlgorithm,
    /// The first gather signal of the bank (past a pair), `None` for a pair.
    gathers: Option<usize>,
    /// The pass's rows, which a refusal of an arena it outgrows names.
    width: usize,
    /// **What this pass's segments write for remote peers** (ABI 25).
    remote: Option<crate::kernels::remote::RemoteCuts>,
    /// **Whether the partials travel as BF16** (TF-P02-104, the group default): packed two bytes a value into a peer's
    /// slot (past a pair, once into the tree's first sum as staging and copied from there), every sum reading this
    /// card's own partial rounded and a peer's stored values, in `f32`.
    bf16: bool,
    /// **This card's flag block** where the map hands off in the kernel (`tenta_tensor_parallel::flags`): its failure
    /// record is read once the step's last segment ran, and a record fences the group by name.
    flag_block: Option<Arc<FlagBlock>>,
    /// The exchanges this step has handed off in the kernel, committed to the block once the step is published.
    flags_cut: u32,
    /// **Whether the next all-reduce's partial is already in the peer's slot**, written there by the product that ended
    /// the split as it wrote its own ([`Self::mirror_slot`], the pair scaling series of 2026-12-12): the reduce then
    /// copies nothing.
    mirrored: bool,
}

/// What a [`GroupFrame`] is made of.
pub(crate) struct FrameParts {
    pub(crate) rank: usize,
    pub(crate) partial: u64,
    pub(crate) tree: u64,
    pub(crate) adds: Arc<[TreeAdd]>,
    pub(crate) map: Arc<ExchangeMap>,
    pub(crate) row_values: usize,
    pub(crate) slot_bytes: u64,
    pub(crate) meeting: Arc<TensorMeeting>,
    pub(crate) algorithm: ExchangeAlgorithm,
    pub(crate) gathers: Option<usize>,
    pub(crate) width: usize,
    pub(crate) remote: Option<crate::kernels::remote::RemoteCuts>,
    pub(crate) bf16: bool,
    pub(crate) flag_block: Option<Arc<FlagBlock>>,
}

impl GroupFrame {
    /// The frame of a step that has met, no segment cut yet.
    pub(crate) fn of(parts: FrameParts) -> Self {
        Self {
            rank: parts.rank,
            partial: parts.partial,
            tree: parts.tree,
            adds: parts.adds,
            map: parts.map,
            row_values: parts.row_values,
            slot_bytes: parts.slot_bytes,
            next_block: 0,
            pending_gate: None,
            meeting: parts.meeting,
            begun: Instant::now(),
            segments: 0,
            slot_cuts: 0,
            algorithm: parts.algorithm,
            gathers: parts.gathers,
            width: parts.width,
            remote: parts.remote,
            bf16: parts.bf16,
            flag_block: parts.flag_block,
            flags_cut: 0,
            mirrored: false,
        }
    }

    /// **The in-kernel handoff of this step**: the map's flag road where this card holds its block.
    fn flag_road(&self) -> Option<&FlagRoad> {
        self.flag_block.as_ref().and(self.map.flags())
    }

    /// **Ends a segment**: publishes what `plan` holds behind the gate the last cut left, with the
    /// handoff signal of `exchange`, and opens the next segment behind every peer's signal for the
    /// same exchange. Any failure discards the road's step ([`SegmentRoad::discard`]).
    ///
    /// # Errors
    ///
    /// The road's or the remote road's refusal, or a gate past the map.
    pub(crate) fn cut(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
    ) -> io::Result<()> {
        let cut = self.cut_segment(road, plan, exchange);
        discarded(road, cut)
    }

    /// **[`Self::cut`] for writes that land in no receive slot** (a split head's rows into every peer's buffer of whole
    /// rows, `gemma4::HeadSplit`): the slot parity stays where it stood, since no slot was written, so a chained pass's
    /// count of slot exchanges is its layers' alone ([`Self::finish_chained`]). Any failure discards the road's step.
    ///
    /// # Errors
    ///
    /// As [`Self::cut`].
    pub(crate) fn cut_beside_slots(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
    ) -> io::Result<()> {
        let cut = self.cut_counted(road, plan, exchange, false);
        discarded(road, cut)
    }

    /// **Copies this card's partial into every peer's slot of parity `parity`, cuts exchange
    /// `exchange`, and adds every card's partial into `output`** — the pair's two-operand add, or
    /// the rank tree past it — once every peer's has landed. `rows` rows of the row width. The sums
    /// are handed to [`SegmentRoad::queue`]. Any failure discards the road's step.
    ///
    /// # Errors
    ///
    /// As [`Self::cut`].
    pub(crate) fn all_reduce(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        exchange: (usize, usize),
        output: u64,
        rows: usize,
    ) -> io::Result<()> {
        let reduced = self.reduce(road, plan, exchange, output, rows);
        discarded(road, reduced)
    }

    /// **A pair's exchange whose sum the next norm adds** (the pair scaling series of 2026-12-12, the mixed engine's
    /// `fold_sum` on every road): this card's partial copied (or already mirrored) into the peer's slot of parity
    /// `parity` and exchange `exchange` cut, as [`Self::all_reduce`] does, but no add: answers the two operands the add
    /// would read, this card's partial and the received one, and their forms (`own rounded`, `received BF16`), for a
    /// norm that reads `own + received` itself. `None`, with nothing done, past a pair or across processes, where the
    /// caller runs [`Self::all_reduce`].
    ///
    /// # Errors
    ///
    /// As [`Self::cut`].
    pub(crate) fn exchange_for_fold(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        (exchange, parity): (usize, usize),
        rows: usize,
    ) -> io::Result<Option<(u64, ReceivedPartial)>> {
        if self.mirror_slot().is_none() || parity != self.next_parity() {
            return Ok(None);
        }
        let exchanged = self.pair_exchange(plan, parity, rows * self.row_values);
        let cut = exchanged.and_then(|()| self.cut_segment(road, plan, exchange));
        discarded(road, cut)?;
        Ok(Some((
            self.partial,
            (self.map.pair_from(parity), (self.bf16, self.bf16)),
        )))
    }

    /// **Publishes the last segment of the step with the completion signal, waits for it, and
    /// meets every card** before any starts the next step's signals. Any failure discards the
    /// road's step.
    ///
    /// # Errors
    ///
    /// The road's refusal, a step that faulted, or a group another card broke up.
    pub(crate) fn finish(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &[Dispatch],
    ) -> io::Result<()> {
        let finished = self.finish_step(road, plan);
        discarded(road, finished)
    }

    /// **Publishes a chained pass's last segment with the completion signal and returns** (ABI 44 group 41):
    /// [`Self::finish`] without its wait and its meeting, which the pass's collect stands for (every card's pass is
    /// waited for before any card arms this page again). The pass behind starts its slot parity at zero
    /// ([`slot_parity`] restarts at every frame), so a pass that cut an odd number of slot exchanges is refused before
    /// its last segment is published. Any failure discards the road's step.
    ///
    /// # Errors
    ///
    /// An odd number of slot exchanges, or [`Self::finish`]'s.
    pub(crate) fn finish_chained(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &[Dispatch],
    ) -> io::Result<()> {
        let finished = if self.slot_cuts.is_multiple_of(2) {
            self.publish_last(road, plan).map(|_| {
                // a lane is published on the card's one queue: its exchanges count on with the plain passes'
                if let Some(block) = self.flag_block.as_ref() {
                    block.commit(std::mem::take(&mut self.flags_cut));
                }
            })
        } else {
            Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "a chained pass that cut an odd number of slot exchanges",
            ))
        };
        discarded(road, finished)
    }

    /// **A sliced layer's exchange and merge** (ADR-0049 amendment of 2026-12-12): each of `sends` (a peer, this card's
    /// records of the runs that peer projects, their bytes) copied exactly into that peer's slot of the next parity,
    /// exchange `exchange` cut, then the merge `merge` makes of the map and that parity queued once every peer's records
    /// have landed. Any failure discards the road's step.
    ///
    /// # Errors
    ///
    /// As [`Self::cut`].
    pub(crate) fn merge_slices(
        &mut self,
        road: &mut impl SegmentRoad,
        exchange: usize,
        sends: &[(usize, u64, usize)],
        merge: impl FnOnce(&ExchangeMap, usize) -> Dispatch,
    ) -> io::Result<()> {
        let merged = self.exchange_and_merge(road, exchange, sends, merge);
        discarded(road, merged)
    }

    /// [`Self::merge_slices`]' body, which leaves the discard to its caller.
    fn exchange_and_merge(
        &mut self,
        road: &mut impl SegmentRoad,
        exchange: usize,
        sends: &[(usize, u64, usize)],
        merge: impl FnOnce(&ExchangeMap, usize) -> Dispatch,
    ) -> io::Result<()> {
        if sends
            .iter()
            .any(|(_, _, bytes)| *bytes as u64 > self.slot_bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a sliced layer's records past an exchange slot",
            ));
        }
        let parity = self.next_parity();
        let mut plan = Vec::with_capacity(sends.len());
        for &(peer, source, bytes) in sends {
            let slot = self.map.slot_on[peer][parity];
            plan.push(copy_exact(slot, source, bytes));
            self.wrote(slot, (bytes, 0, 1))?;
        }
        self.cut_segment(road, &mut plan, exchange)?;
        plan.push(merge(&self.map, parity));
        road.queue(&mut plan)
    }

    /// **Makes the pass's slot exchanges even** with one empty segment cut at `exchange` where they are odd: a chained
    /// pass starts its parity at zero ([`Self::finish_chained`]). Any failure discards the road's step.
    ///
    /// # Errors
    ///
    /// As [`Self::cut`].
    pub(crate) fn even_cuts(
        &mut self,
        road: &mut impl SegmentRoad,
        exchange: usize,
    ) -> io::Result<()> {
        if self.slot_cuts.is_multiple_of(2) {
            return Ok(());
        }
        let cut = self.cut_segment(road, &mut Vec::new(), exchange);
        discarded(road, cut)
    }

    /// **Records a write into a peer's memory** for the remote road (ABI 25), as the dispatch
    /// beside it writes it; an in-process peer's records nothing.
    pub(crate) fn wrote(
        &mut self,
        address: u64,
        (run, stride, runs): (usize, usize, usize),
    ) -> io::Result<()> {
        match self.remote.as_mut() {
            Some(remote) => remote.wrote(address, (run, stride, runs)),
            None => Ok(()),
        }
    }

    /// [`Self::wrote`] for every range of a list of copies.
    fn wrote_ranges(&mut self, ranges: &[(u64, u64, usize)]) -> io::Result<()> {
        match self.remote.as_mut() {
            Some(remote) => remote.wrote_ranges(ranges),
            None => Ok(()),
        }
    }

    /// **The slot parity of the exchange about to be cut**: [`slot_parity`] of the pass's cuts so
    /// far.
    pub(crate) fn next_parity(&self) -> usize {
        slot_parity(self.slot_cuts)
    }

    /// **Where the product that ends a split may write its partial into the peer as it writes its own** (the pair
    /// scaling series of 2026-12-12, the mixed engine's `mirror_partial` on every road): a pair's one-shot exchange, the
    /// peer's slot of the next all-reduce's parity, and whether its values travel as BF16; `None` past a pair, where
    /// the partial goes to every peer by copies.
    pub(crate) fn mirror_slot(&self) -> Option<(u64, bool)> {
        let peer = self.map.group().pair_peer()?;
        (self.gathers.is_none() && self.remote.is_none())
            .then(|| (self.map.slot_on[peer][self.next_parity()], self.bf16))
    }

    /// **Notes that the product ending the split wrote the peer's slot** ([`Self::mirror_slot`]): the next all-reduce
    /// copies nothing and goes straight to its cut.
    pub(crate) fn note_mirrored(&mut self) {
        self.mirrored = true;
    }

    /// [`Self::cut`]'s body, which leaves the discard to its caller.
    fn cut_segment(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
    ) -> io::Result<()> {
        self.cut_counted(road, plan, exchange, true)
    }

    /// [`Self::cut_segment`], counting the cut among the slot exchanges where `slotted`.
    fn cut_counted(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        exchange: usize,
        slotted: bool,
    ) -> io::Result<()> {
        // **the in-kernel handoff** (`tenta_tensor_parallel::flags`): the segment ends with the dispatch that raises
        // this card's count on every peer once its copies landed and waits until every peer's has landed in this
        // card's flags, so the next segment needs no gate and this one no handoff
        let count = self.flag_block.as_ref().map_or(0, |block| {
            block.issued().wrapping_add(self.flags_cut).wrapping_add(1)
        });
        let flagged = self
            .flag_road()
            .map(|road| road.dispatch(count, FLAGS_RAISE | FLAGS_WAIT));
        self.flags_cut += u32::from(flagged.is_some());
        let in_kernel = flagged.is_some();
        if let Some(handoff) = flagged {
            plan.push(handoff);
        }
        let (gate, handoff) = (
            self.pending_gate.take(),
            (!in_kernel).then(|| self.map.out_signals[exchange]),
        );
        let gate = match gate.as_ref() {
            Some(gate) => self.map.gate(gate)?,
            None => &[],
        };
        road.admit(
            self.next_block,
            plan.len(),
            self.map.group().ranks(),
            self.width,
        )?;
        // a member's cut crosses to every remote rank, held to its dispatches (ABI 25)
        if let Some(remote) = self.remote.as_mut() {
            remote.check(plan)?;
            remote.cut(exchange)?;
        }
        road.publish(plan, self.next_block, gate, handoff.as_slice(), false)?;
        self.next_block += plan.len();
        self.segments += 1;
        self.slot_cuts += usize::from(slotted);
        plan.clear();
        self.pending_gate = (self.flag_road().is_none()).then_some(Gate::Exchange(exchange));
        Ok(())
    }

    /// **A pair's partial into the peer's slot of `parity`**: nothing where the product mirrored it
    /// ([`Self::note_mirrored`]), else the pair's one copy, exact (a row of a width that is not whole copy workgroups,
    /// Gemma 4 E2B's 1,536 values a row, is copied whole and nothing past it written; whole workgroups are `copy`'s
    /// dispatch), or under the BF16 exchange packed straight into the slot, two bytes a value.
    fn pair_exchange(
        &mut self,
        plan: &mut Vec<Dispatch>,
        parity: usize,
        values: usize,
    ) -> io::Result<()> {
        let mirrored = std::mem::take(&mut self.mirrored);
        for peer in self.map.group().peers() {
            let slot = self.map.slot_on[peer][parity];
            if mirrored {
                // (the product wrote it as it wrote its own: the bytes are the copy's, its dispatch gone)
                self.wrote(slot, (values * if self.bf16 { 2 } else { 4 }, 0, 1))?;
            } else if self.bf16 {
                plan.push(pack_bf16(slot, self.partial, values));
                self.wrote(slot, (values * 2, 0, 1))?;
            } else {
                plan.push(copy_exact(slot, self.partial, values * 4));
                self.wrote(slot, (values * 4, 0, 1))?;
            }
        }
        Ok(())
    }

    /// [`Self::all_reduce`]'s body, which leaves the discard to its caller.
    fn reduce(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        (exchange, parity): (usize, usize),
        output: u64,
        rows: usize,
    ) -> io::Result<()> {
        let values = rows * self.row_values;
        if self.algorithm == ExchangeAlgorithm::TwoShot
            && let (Some(first), Some(two)) = (self.gathers, TwoShot::of(self.map.group(), values)?)
        {
            return self.two_shot_reduce(
                road,
                plan,
                (exchange, first + exchange),
                parity,
                output,
                &two,
            );
        }
        if self.map.group().pair_peer().is_some() {
            self.pair_exchange(plan, parity, values)?;
        } else if self.bf16 {
            // past a pair under the BF16 exchange: packed once into the tree's first sum (no add writes it before every
            // copy out of it has run: the copies come first in this card's queue, the adds behind the exchange's gate),
            // then copied into every peer's slot in list copies
            plan.push(pack_bf16(self.tree, self.partial, values));
            let ranges: Vec<(u64, u64, usize)> = self
                .map
                .group()
                .peers()
                .map(|peer| (self.map.slot_on[peer][parity], self.tree, values * 2))
                .collect();
            self.wrote_ranges(&ranges)?;
            plan.extend(copy_list(&ranges));
        } else {
            // **Past a pair, every peer's copy in list copies** (ADR-0049 S24-12b): one dispatch
            // for seven peers, so a group past eight cards keeps its pass inside the argument
            // arena; the copies are exact, so the bits are the per-peer copies'
            let ranges: Vec<(u64, u64, usize)> = self
                .map
                .group()
                .peers()
                .map(|peer| (self.map.slot_on[peer][parity], self.partial, values * 4))
                .collect();
            self.wrote_ranges(&ranges)?;
            plan.extend(copy_list(&ranges));
        }
        self.cut_segment(road, plan, exchange)?;
        let own = self.rank;
        let (inner_forms, root_forms) = tree_forms(&self.adds, |rank| {
            leaf_form(self.bf16, rank == own)
        })
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a rank tree of no adds"))?;
        if self.map.group().pair_peer().is_some() {
            // the pair's two-operand sum, exact in both directions (this card's own the left operand, as the tree's
            // forms read a pair's root)
            plan.push(tree_add(
                output,
                (self.partial, self.map.pair_from(parity)),
                values,
                (leaf_form(self.bf16, true))
                    | (leaf_form(self.bf16, false) << crate::kernels::qwen::OPERAND_B_SHIFT),
            ));
            return road.queue(plan);
        }
        // **The rank tree over every card's partial** (ADR-0049 rule 2): this card's own at its
        // rank's leaf, every peer's from its slot of this cut's parity
        let leaves: Vec<u64> = (0..self.map.group().ranks())
            .map(|rank| {
                if rank == self.rank {
                    self.partial
                } else {
                    self.map.slot_from[rank][parity]
                }
            })
            .collect();
        let forms = inner_forms.into_iter().chain(std::iter::once(root_forms));
        for ((output, left, right), forms) in
            rank_tree(&self.adds, &leaves, self.tree, self.slot_bytes, output)
                .into_iter()
                .zip(forms)
        {
            plan.push(tree_add(output, (left, right), values, forms));
        }
        road.queue(plan)
    }

    /// **The two-shot all-reduce of a group of more than two cards** (ADR-0049 decision 5, slice
    /// S24-9): slice `s` of this card's partial goes to card `s`'s slot for its rank behind the
    /// exchange's handoff; once every peer's slices have landed this card adds its own slice of
    /// every card's partial by the rank tree into its slice of `output` and copies it into every
    /// peer's slot of the next cut's parity behind the gather's handoff; once every owner's slice
    /// has landed it copies each into `output`. The bits are one-shot's.
    fn two_shot_reduce(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &mut Vec<Dispatch>,
        (exchange, gather): (usize, usize),
        parity: usize,
        output: u64,
        two: &TwoShot,
    ) -> io::Result<()> {
        #[cfg(test)]
        TWO_SHOT_REDUCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // under the BF16 exchange a pair packs the other card's slice straight into its slot, a larger group packs the
        // partial once into the tree's first sum and copies each slice of the packed values (two bytes a value)
        let scatter = if self.bf16 && self.map.group().ranks() == 2 {
            let (slot, source, values) = two.pair_bf16_slice(&self.map, parity, self.partial);
            plan.push(pack_bf16(slot, source, values));
            self.wrote(slot, (values * 2, 0, 1))?;
            Vec::new()
        } else if self.bf16 {
            plan.push(pack_bf16(self.tree, self.partial, two.elements()));
            two.scatter_bf16_ranges(&self.map, parity, self.tree)
        } else {
            two.scatter_ranges(&self.map, parity, self.partial)
        };
        self.wrote_ranges(&scatter)?;
        plan.extend(copy_list(&scatter));
        self.cut_segment(road, plan, exchange)?;
        let gathered = self.next_parity();
        let (sum, gathering) = two_shot_sum(
            &self.map,
            (&self.adds, self.tree, self.slot_bytes),
            self.partial,
            (parity, gathered),
            output,
            (two, self.bf16),
        );
        self.wrote_ranges(&gathering)?;
        plan.extend(sum);
        self.cut_segment(road, plan, gather)?;
        plan.extend(two.gathered(&self.map, gathered, output));
        road.queue(plan)
    }

    /// [`Self::finish`]'s body, which leaves the discard to its caller.
    fn finish_step(&mut self, road: &mut impl SegmentRoad, plan: &[Dispatch]) -> io::Result<()> {
        let submitted = self.publish_last(road, plan)?;
        if let Some(block) = self.flag_block.as_ref() {
            block.commit(std::mem::take(&mut self.flags_cut));
        }
        let published = self.begun.elapsed();
        road.wait(submitted)?;
        // a wait that outlasted its budget or read a failed peer's record left this card's: the group is fenced
        if let Some(refusal) = self
            .flag_block
            .as_ref()
            .and_then(|block| block.refusal(self.rank))
        {
            return Err(io::Error::other(refusal));
        }
        // (on a road that publishes its wave whole at the step's end, Gemma 4's, `publish_us` holds the wave's run
        // as well: its publish waits for the wave)
        if crate::diagnostics::on(crate::diagnostics::Instrument::TpTrace) {
            let flags = self.flag_block.as_ref().map_or_else(String::new, |block| {
                format!(
                    " flags_issued={} flags_in={:?}",
                    block.issued(),
                    self.map
                        .group()
                        .peers()
                        .map(|peer| block.word(tenta_tensor_parallel::flags::flag_offset(peer)))
                        .collect::<Vec<u32>>()
                )
            });
            eprintln!(
                "tp-trace rank={} segments={} dispatches={} publish_us={} total_us={}{flags}",
                self.rank,
                self.segments + 1,
                self.next_block,
                published.as_micros(),
                self.begun.elapsed().as_micros()
            );
        }
        // No card starts the next step's signals until every card has finished this one.
        self.meeting.wait()
    }

    /// **Publishes the step's last segment** behind the gate the last cut left, with the completion signal and no
    /// handoff; answers what the road answered.
    fn publish_last(&mut self, road: &mut impl SegmentRoad, plan: &[Dispatch]) -> io::Result<u64> {
        let gate = self.pending_gate.take();
        let gate = match gate.as_ref() {
            Some(gate) => self.map.gate(gate)?,
            None => &[],
        };
        road.admit(
            self.next_block,
            plan.len(),
            self.map.group().ranks(),
            self.width,
        )?;
        // a last segment has no handoff: a write into a remote peer's outbox there would never
        // cross (ABI 25)
        if let Some(remote) = self.remote.as_ref() {
            remote.check(plan)?;
        }
        let submitted = road.publish(plan, self.next_block, gate, &[], true)?;
        self.next_block += plan.len();
        Ok(submitted)
    }
}

/// **The received partial a folding norm adds to this card's own**: its address and the two forms (this card's own
/// rounded to BF16, the received stored as BF16), the all-reduce's add operands (the pair scaling series, 2026-12-12).
pub(crate) type ReceivedPartial = (u64, (bool, bool));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::group::{SlotRoad, TensorPeer, TensorRank};

    /// A road that records what each publish and each queue held, in the order they came.
    #[derive(Default)]
    struct Recorded {
        /// Refuses the next admit once, as a road past its arena does.
        refuse_once: bool,
        /// The steps the frame discarded.
        discards: usize,
        /// `(published, programs)`: a segment published, or the sums queued at once.
        events: Vec<(bool, Vec<Program>)>,
        /// Whether the road queues the sums at once (Gemma 4's wave) or leaves them in the plan (the dense runner's).
        queues: bool,
    }

    impl SegmentRoad for Recorded {
        fn admit(&self, _: usize, _: usize, _: usize, _: usize) -> io::Result<()> {
            if self.refuse_once {
                return Err(io::Error::other("the road's refusal"));
            }
            Ok(())
        }

        fn publish(
            &mut self,
            plan: &[Dispatch],
            _: usize,
            _: &[u64],
            _: &[u64],
            _: bool,
        ) -> io::Result<u64> {
            self.events
                .push((true, plan.iter().map(|dispatch| dispatch.program).collect()));
            Ok(0)
        }

        fn wait(&mut self, _: u64) -> io::Result<()> {
            Ok(())
        }

        fn queue(&mut self, plan: &mut Vec<Dispatch>) -> io::Result<()> {
            if self.queues {
                self.events.push((
                    false,
                    plan.drain(..).map(|dispatch| dispatch.program).collect(),
                ));
            }
            Ok(())
        }

        fn discard(&mut self) {
            self.discards += 1;
            self.events.clear();
            self.refuse_once = false;
        }
    }

    /// Rank `rank`'s frame of a group of `ranks`, one-shot, two exchanges, every slot at its own address.
    fn frame(rank: usize, ranks: usize) -> GroupFrame {
        let slot = |receiver: usize, sender: usize, parity: usize| {
            0x1000_0000
                + 0x100_0000 * receiver as u64
                + 0x1_0000 * sender as u64
                + 0x100 * parity as u64
        };
        let answers: Vec<TensorPeer> = (0..ranks)
            .map(|receiver| TensorPeer {
                rank: receiver,
                signals: 0x100_0000 * (receiver as u64 + 1),
                received: (0..ranks)
                    .map(|sender| {
                        if sender == receiver {
                            [0, 0]
                        } else {
                            [slot(receiver, sender, 0), slot(receiver, sender, 1)]
                        }
                    })
                    .collect(),
                roads: vec![SlotRoad::Peer; ranks],
                logits: 0,
                flags: 0,
            })
            .collect();
        let group = TensorRank::new(rank, ranks).expect("a group");
        GroupFrame::of(FrameParts {
            rank,
            partial: 0x9000_0000,
            tree: if ranks > 2 { 0xa000_0000 } else { 0 },
            adds: tenta_tensor_parallel::partition::rank_tree_adds(ranks)
                .expect("the tree")
                .into(),
            map: Arc::new(ExchangeMap::of(group, &answers, 2).expect("the map")),
            row_values: 256,
            slot_bytes: 256 * 256 * 4,
            meeting: TensorMeeting::new(ranks),
            algorithm: ExchangeAlgorithm::OneShot,
            gathers: None,
            width: 4,
            remote: None,
            bf16: false,
            flag_block: None,
        })
    }

    /// **The sums of an all-reduce reach a wave road before the engine's next dispatch**: on a road that queues
    /// (Gemma 4's), the layer's product and the partial's copies are published as the segment and the sums are queued
    /// at once, leaving the plan empty for the engine's next dispatch; on the dense runner's road they stay in the
    /// plan, in order, for its next cut. A pair's one add and a group of three's tree alike.
    ///
    /// **Mutation caught:** `all_reduce` returning without [`SegmentRoad::queue`] (the add left in the plan, run after
    /// the next layer read its output), or a queue before the cut (the sum gated on nothing).
    #[test]
    fn an_all_reduces_sums_drain_into_a_wave_before_the_next_dispatch() {
        let product = || tree_add(0x1, (0x2, 0x3), 256, 0);
        for (ranks, sums) in [(2, 1), (3, 2)] {
            for queues in [true, false] {
                let mut frame = frame(0, ranks);
                let mut road = Recorded {
                    queues,
                    ..Recorded::default()
                };
                let mut plan = vec![product()];
                frame
                    .all_reduce(
                        &mut road,
                        &mut plan,
                        (0, frame.next_parity()),
                        0x7000_0000,
                        4,
                    )
                    .expect("the all-reduce");
                let copies = if ranks == 2 {
                    vec![Program::CopyFlat]
                } else {
                    copy_list(&[(0, 0, 0), (0, 0, 0)])
                        .into_iter()
                        .map(|dispatch| dispatch.program)
                        .collect()
                };
                let mut published = vec![Program::Elementwise];
                published.extend(copies);
                assert_eq!(road.events[0], (true, published), "{ranks} {queues}");
                if queues {
                    assert_eq!(
                        road.events[1],
                        (false, vec![Program::Elementwise; sums]),
                        "{ranks}"
                    );
                    assert!(plan.is_empty(), "{ranks}");
                } else {
                    assert_eq!(road.events.len(), 1);
                    assert_eq!(plan.len(), sums, "{ranks}");
                }
            }
        }
    }

    /// A road that keeps every dispatch it is handed, published or queued, in order.
    #[derive(Default)]
    struct Kept(Vec<Dispatch>);

    impl SegmentRoad for Kept {
        fn admit(&self, _: usize, _: usize, _: usize, _: usize) -> io::Result<()> {
            Ok(())
        }

        fn publish(
            &mut self,
            plan: &[Dispatch],
            _: usize,
            _: &[u64],
            _: &[u64],
            _: bool,
        ) -> io::Result<u64> {
            self.0.extend_from_slice(plan);
            Ok(0)
        }

        fn wait(&mut self, _: u64) -> io::Result<()> {
            Ok(())
        }

        fn queue(&mut self, plan: &mut Vec<Dispatch>) -> io::Result<()> {
            self.0.append(plan);
            Ok(())
        }
    }

    /// **Under the BF16 exchange the frame packs a partial two bytes a value and every sum reads the forms**
    /// (TF-P02-104, a Gemma 4 group's default): a pair packs its partial straight into the peer's slot and adds its own
    /// rounded to the peer's stored values; a group of three packs it once into the tree's first sum, copies two bytes
    /// a value into each peer's slot, and every add of the rank tree reads each leaf in its form (this card's own
    /// rounded, a peer's stored, an inner sum `f32`). Every rank of each.
    ///
    /// **Mutation caught:** a BF16 frame that copies the `f32` partial (four bytes a value), a sum that reads a peer's
    /// two-byte values as `f32` (no forms word), the own and the peer's forms swapped, or the staging that is not the
    /// tree's first sum.
    #[test]
    fn a_bf16_frame_packs_its_partial_and_sums_in_the_forms() {
        use crate::kernels::qwen::{OPERAND_B_SHIFT, OPERAND_ROUNDED, OPERAND_STORED};
        const ROWS: usize = 4;
        let values = ROWS * 256;
        for ranks in [2, 3] {
            for rank in 0..ranks {
                let mut frame = frame(rank, ranks);
                frame.bf16 = true;
                let mut road = Kept::default();
                let parity = frame.next_parity();
                frame
                    .all_reduce(&mut road, &mut Vec::new(), (0, parity), 0x7000_0000, ROWS)
                    .expect("the all-reduce");
                let arguments: Vec<Vec<(usize, u64)>> = road
                    .0
                    .iter()
                    .map(|dispatch| dispatch.arguments.clone())
                    .collect();
                let peers: Vec<usize> = (0..ranks).filter(|peer| *peer != rank).collect();
                if ranks == 2 {
                    let slot = frame.map.slot_on[peers[0]][parity];
                    assert_eq!(arguments[0], pack_bf16(slot, 0x9000_0000, values).arguments);
                    assert_eq!(
                        arguments[1],
                        tree_add(
                            0x7000_0000,
                            (0x9000_0000, frame.map.pair_from(parity)),
                            values,
                            OPERAND_ROUNDED | (OPERAND_STORED << OPERAND_B_SHIFT),
                        )
                        .arguments,
                        "rank {rank}"
                    );
                    assert_eq!(arguments.len(), 2);
                    continue;
                }
                // packed into the tree's first sum, then two bytes a value into every peer
                assert_eq!(
                    arguments[0],
                    pack_bf16(0xa000_0000, 0x9000_0000, values).arguments
                );
                let ranges: Vec<(u64, u64, usize)> = peers
                    .iter()
                    .map(|peer| (frame.map.slot_on[*peer][parity], 0xa000_0000, values * 2))
                    .collect();
                let copies = copy_list(&ranges);
                assert_eq!(
                    arguments[1..=copies.len()],
                    copies
                        .iter()
                        .map(|copy| copy.arguments.clone())
                        .collect::<Vec<_>>()[..]
                );
                let leaves: Vec<u64> = (0..ranks)
                    .map(|leaf| {
                        if leaf == rank {
                            0x9000_0000
                        } else {
                            frame.map.slot_from[leaf][parity]
                        }
                    })
                    .collect();
                let (inner, root) =
                    tree_forms(&frame.adds, |leaf| leaf_form(true, leaf == rank)).expect("forms");
                let expected: Vec<Vec<(usize, u64)>> = rank_tree(
                    &frame.adds,
                    &leaves,
                    0xa000_0000,
                    frame.slot_bytes,
                    0x7000_0000,
                )
                .into_iter()
                .zip(inner.into_iter().chain(std::iter::once(root)))
                .map(|((output, left, right), forms)| {
                    tree_add(output, (left, right), values, forms).arguments
                })
                .collect();
                assert_eq!(arguments[1 + copies.len()..], expected[..], "rank {rank}");
                // every leaf's form is in some add's word: one own rounded, every peer's stored
                assert!(expected.iter().all(|add| add.iter().any(|(at, _)| {
                    *at == crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT
                })));
            }
        }
    }

    /// **A chained pass's last segment is published and the frame returns without meeting** (ABI 44 group 41): on a
    /// group of two whose other card never comes, a pass of two all-reduces (two slot exchanges) publishes its last
    /// segment with nothing after it and returns (a frame that met would wait here for good), and a pass of one
    /// all-reduce, which would leave the pass behind it on the slot this one's last exchange still reads, is refused
    /// with the road's step discarded.
    ///
    /// **Mutation caught:** `finish_chained` meeting (the test hangs), or chaining a pass of an odd number of slot
    /// exchanges.
    #[test]
    fn a_chained_pass_publishes_its_last_segment_and_meets_no_card() {
        let product = || tree_add(0x1, (0x2, 0x3), 256, 0);
        for (reduces, chains) in [(2, true), (1, false)] {
            let mut road = Recorded {
                queues: true,
                ..Recorded::default()
            };
            let mut frame = frame(0, 2);
            for exchange in 0..reduces {
                let mut plan = vec![product()];
                let parity = frame.next_parity();
                frame
                    .all_reduce(&mut road, &mut plan, (exchange, parity), 0x7000_0000, 4)
                    .expect("the all-reduce");
            }
            let finished = frame.finish_chained(&mut road, &[product()]);
            assert_eq!(finished.is_ok(), chains, "{reduces} all-reduces");
            if chains {
                assert_eq!(
                    road.events.last(),
                    Some(&(true, vec![Program::Elementwise])),
                    "the last segment is published"
                );
                assert_eq!(road.discards, 0);
            } else {
                assert_eq!(road.discards, 1);
                assert!(road.events.is_empty());
            }
        }
    }

    /// **A failed segment discards the road's step, and the next group step starts clean** (the review of
    /// `74aaf0dd8`, M1): a road that refuses a segment (Gemma 4's arena) has the step discarded before the error is
    /// answered, by `all_reduce` and `finish` alike; a new step's frame on the same road then publishes its first
    /// segment with nothing of the failed step before it.
    ///
    /// **Mutation caught:** an error out of the frame that skips [`SegmentRoad::discard`] (the failed step's
    /// dispatches left queued and marked, the next step's first segment published behind them).
    #[test]
    fn a_failed_segment_discards_the_step_and_the_next_step_starts_clean() {
        let product = || tree_add(0x1, (0x2, 0x3), 256, 0);
        let mut road = Recorded {
            queues: true,
            refuse_once: true,
            ..Recorded::default()
        };
        let mut failed = frame(0, 2);
        let mut plan = vec![product()];
        assert!(
            failed
                .all_reduce(&mut road, &mut plan, (0, 0), 0x7000_0000, 4)
                .is_err()
        );
        assert_eq!(road.discards, 1);
        assert!(road.events.is_empty());
        road.refuse_once = true;
        assert!(failed.finish(&mut road, &[product()]).is_err());
        assert_eq!(road.discards, 2);
        let mut next = frame(0, 2);
        let mut plan = vec![product()];
        next.all_reduce(
            &mut road,
            &mut plan,
            (0, next.next_parity()),
            0x7000_0000,
            4,
        )
        .expect("the next step's all-reduce");
        assert_eq!(road.discards, 2);
        assert_eq!(
            road.events[0],
            (true, vec![Program::Elementwise, Program::CopyFlat])
        );
    }
}
