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

use super::{ExchangeMap, Gate, TensorMeeting, TwoShot, slot_parity, tree_addresses};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{ElementwiseOp, elementwise_flat};
use crate::kernels::stage::{copy, copy_list};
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

/// The sum of two f32 buffers of `elements` values into a third.
pub(crate) fn add(output: u64, a: u64, b: u64, elements: usize) -> Dispatch {
    Dispatch {
        program: Program::Elementwise,
        workgroups: elements.div_ceil(256) as u32,
        barrier: true,
        arguments: elementwise_flat(output, a, b, 0, elements, ElementwiseOp::Add),
    }
}

/// **The owner's half of a two-shot all-reduce** (ADR-0049 S24-9), between its two cuts: the rank
/// tree over this card's slice of every card's partial (`partial` its own, the slots of `parity`
/// the peers'), the intermediate sums into the tree's scratch at the slice's offset (`stride` a
/// node) and the root into its slice of `output`, then that slice copied into every peer's slot of
/// `gathered`.
pub(crate) fn two_shot_sum(
    map: &ExchangeMap,
    (adds, tree, stride): (&[TreeAdd], u64, u64),
    partial: u64,
    (parity, gathered): (usize, usize),
    output: u64,
    two: &TwoShot,
) -> (Vec<Dispatch>, Vec<(u64, u64, usize)>) {
    let mine = two.mine();
    let offset = (mine.start * 4) as u64;
    let leaves = two.leaves(map, parity, partial);
    let mut plan: Vec<Dispatch> = rank_tree(adds, &leaves, tree + offset, stride, output + offset)
        .into_iter()
        .map(|(sum, left, right)| add(sum, left, right, mine.len()))
        .collect();
    let gather = two.gather_ranges(map, gathered, output);
    plan.extend(copy_list(&gather));
    (plan, gather)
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
        }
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

    /// **Ends a segment**: publishes what `plan` holds behind the gate the last cut left, with the
    /// handoff signal of `exchange`, and opens the next segment behind every peer's signal for the
    /// same exchange.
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
        let (gate, handoff) = (
            self.pending_gate.take(),
            Some(self.map.out_signals[exchange]),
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
        self.slot_cuts += 1;
        plan.clear();
        self.pending_gate = Some(Gate::Exchange(exchange));
        Ok(())
    }

    /// **Copies this card's partial into every peer's slot of parity `parity`, cuts exchange
    /// `exchange`, and adds every card's partial into `output`** — the pair's two-operand add, or
    /// the rank tree past it — once every peer's has landed. `rows` rows of the row width.
    ///
    /// # Errors
    ///
    /// As [`Self::cut`].
    pub(crate) fn all_reduce(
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
            // the pair's one copy
            for peer in self.map.group().peers() {
                let slot = self.map.slot_on[peer][parity];
                plan.push(copy(slot, self.partial, values * 4));
                self.wrote(slot, (values * 4, 0, 1))?;
            }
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
        self.cut(road, plan, exchange)?;
        if self.map.group().pair_peer().is_some() {
            // the pair's two-operand sum, exact in both directions
            plan.push(add(
                output,
                self.partial,
                self.map.pair_from(parity),
                values,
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
        for (output, left, right) in
            rank_tree(&self.adds, &leaves, self.tree, self.slot_bytes, output)
        {
            plan.push(add(output, left, right, values));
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
        let scatter = two.scatter_ranges(&self.map, parity, self.partial);
        self.wrote_ranges(&scatter)?;
        plan.extend(copy_list(&scatter));
        self.cut(road, plan, exchange)?;
        let gathered = self.next_parity();
        let (sum, gathering) = two_shot_sum(
            &self.map,
            (&self.adds, self.tree, self.slot_bytes),
            self.partial,
            (parity, gathered),
            output,
            two,
        );
        self.wrote_ranges(&gathering)?;
        plan.extend(sum);
        self.cut(road, plan, gather)?;
        plan.extend(two.gathered(&self.map, gathered, output));
        road.queue(plan)
    }

    /// **Publishes the last segment of the step with the completion signal, waits for it, and
    /// meets every card** before any starts the next step's signals.
    ///
    /// # Errors
    ///
    /// The road's refusal, a step that faulted, or a group another card broke up.
    pub(crate) fn finish(
        &mut self,
        road: &mut impl SegmentRoad,
        plan: &[Dispatch],
    ) -> io::Result<()> {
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
        let published = self.begun.elapsed();
        road.wait(submitted)?;
        // (on a road that publishes its wave whole at the step's end, Gemma 4's, `publish_us` holds the wave's run
        // as well: its publish waits for the wave)
        if crate::diagnostics::on(crate::diagnostics::Instrument::TpTrace) {
            eprintln!(
                "tp-trace rank={} segments={} dispatches={} publish_us={} total_us={}",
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::group::{SlotRoad, TensorPeer, TensorRank};

    /// A road that records what each publish and each queue held, in the order they came.
    #[derive(Default)]
    struct Recorded {
        /// `(published, programs)`: a segment published, or the sums queued at once.
        events: Vec<(bool, Vec<Program>)>,
        /// Whether the road queues the sums at once (Gemma 4's wave) or leaves them in the plan (the dense runner's).
        queues: bool,
    }

    impl SegmentRoad for Recorded {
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
        let product = || add(0x1, 0x2, 0x3, 256);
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
}
