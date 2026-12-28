// =============================================================================
// File: sample.rs
// Description: Per-row selection of exact ordinary draws and point judgments on Nano vocabulary shards.
// Example: cargo test -p tenta-backend-amd --lib nemochonk::pick_device_tests -- --ignored
// =============================================================================

//! The peak of each selected row comes first. The ranks then exchange the 256 lane sums
//! with a count of nonzero weights and one point weight. The winning rank alone walks its
//! part of the winning lane. Every rank sees the same integer weights in global lane order.
//! A cut or a general proposal still needs the complete row and its corresponding pick.

use super::decode::{QUEUES, StepPlanes};
use super::pick::PickRows;
use super::plan::copied_quads;
use super::round::{NextToken, StepAsk};
use super::script::{Script, signal_at};
use super::{NANO, refused};
use crate::kernels::program::{Dispatch, Program};
use std::io;
use tenta_device::plugin::repr::SamplingParamsRepr;

/// Eight words per row in each bank. The peak kernel fills word zero on all ranks.
pub(super) const PARAM_BYTES: usize = 32;
const MAX_RANKS: usize = 4;
/// Peak ready, then mass ready and draw finished per rank.
pub(super) const SIGNALS: usize = 1 + 2 * MAX_RANKS;
/// 256 eight-byte lanes and the proposed token's weight, aligned for the next rank.
const SHARD: usize = 2112;
const RESULTS: usize = super::step::MOST_STEP_ROWS * 16;

pub(super) const fn room(rows: usize, ranks: usize) -> usize {
    RESULTS + rows * ranks * SHARD
}

/// Only a point collapses the residual to the original weights minus one token.
/// A plain draw is marked by a token outside every valid row.
fn eligible(ask: &StepAsk) -> Option<(&SamplingParamsRepr, u32)> {
    let (params, token) = match ask {
        StepAsk::Sampled(params) => (params, u32::MAX),
        StepAsk::Judged(params, judge)
            if judge.count == 1
                && judge.lane == 0
                && judge.weights[0] != 0
                && judge.ids[0] < NANO.vocabulary as u32 =>
        {
            (params, judge.ids[0])
        }
        _ => return None,
    };
    (params.top_p == 1.0 && params.top_k == 0 && params.soft_cap.to_bits() == 0)
        .then_some((params, token))
}

pub(super) fn selected(rows: &[NextToken]) -> PickRows {
    PickRows::over(rows.iter().map(|row| eligible(&row.ask).is_some()))
}

pub(super) fn parameters(rows: &[NextToken]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows.len() * PARAM_BYTES);
    for row in rows {
        // An inactive row has scale zero. A valid temperature's scale is always positive.
        let words = eligible(&row.ask).map_or([0; 8], |(p, x)| {
            [
                0,
                x,
                p.seed as u32,
                (p.seed >> 32) as u32,
                p.position as u32,
                (p.position >> 32) as u32,
                p.scale().to_bits(),
                0,
            ]
        });
        bytes.extend(words.into_iter().flat_map(u32::to_le_bytes));
    }
    bytes
}

/// One active rank. The first card has the stride of an assembled row even when
/// its projection writes only its own part, so a cut row can be assembled there.
#[derive(Clone, Copy)]
pub(super) struct DrawRank {
    pub(super) logits: u64,
    pub(super) params: u64,
    pub(super) work: u64,
    pub(super) stride: usize,
}

impl DrawRank {
    pub(super) fn at(card: &StepPlanes, bank: usize, stride: usize) -> Self {
        Self {
            logits: card.near.logits,
            params: card.rounds[bank].sampling,
            work: card.sampling,
            stride,
        }
    }
    fn lanes(self) -> u64 {
        self.work + RESULTS as u64
    }
}

/// The same launch arguments for local rows and for every rank of a split.
pub(super) struct DrawGroup<'a> {
    pub(super) ranks: &'a [DrawRank],
    pub(super) rows: usize,
    pub(super) mask: PickRows,
    pub(super) peaks: u64,
    pub(super) words: u64,
    pub(super) records: u64,
}

fn packet(program: Program, groups: usize, args: &[u64]) -> Dispatch {
    Dispatch {
        program,
        barrier: true,
        workgroups: groups as u32,
        arguments: args
            .iter()
            .enumerate()
            .map(|(i, &word)| (8 * i, word))
            .collect(),
    }
}

impl DrawGroup<'_> {
    /// Test the order of more logical ranks than physical cards.
    #[cfg(test)]
    pub(super) fn on_one_queue(&self, script: &mut Script) {
        script.stage([self.peak()]);
        let packets: Vec<_> = (0..self.ranks.len()).map(|r| self.share(r)).collect();
        script.stage(packets.iter().map(|[mass, _]| mass.clone()));
        script.stage(packets.into_iter().map(|[_, draw]| draw));
        script.stage([self.send()]);
    }

    fn peak(&self) -> Dispatch {
        let mut args = [self.peaks, self.ranks.len() as u64, 0, 0, 0, 0, 0, 0];
        for (r, at) in self.ranks.iter().zip([2, 3, 6, 7]) {
            args[at] = r.params;
        }
        let mut out = packet(Program::NanoSamplePeak, self.rows, &args);
        self.mask.set(&mut out);
        out
    }

    fn share(&self, rank: usize) -> [Dispatch; 2] {
        let local = self.ranks[rank];
        let count = self.ranks.len();
        let shape = count as u64 | ((rank as u64) << 32);
        let width = NANO.vocabulary / count;
        let stride = (local.stride * 4) as u64 | ((width.trailing_zeros() as u64) << 32);
        let mut args = [local.logits, shape, local.params, stride, 0, 0, 0, 0];
        for (src, to) in self.ranks.iter().zip(&mut args[4..]) {
            *to = src.lanes() + (rank * SHARD) as u64;
        }
        let mass = packet(Program::NanoSampleMass, self.rows * 8, &args);
        let draw = packet(
            Program::NanoSampleDraw,
            self.rows,
            &[
                local.logits,
                shape,
                local.params,
                local.lanes(),
                self.ranks[0].work,
                stride,
            ],
        );
        [mass, draw]
    }

    fn send(&self) -> Dispatch {
        let mut out = packet(
            Program::NanoSampleSend,
            self.rows.div_ceil(32),
            &[self.ranks[0].work, self.words, self.records, 0, 0, 0],
        );
        self.mask.set(&mut out);
        out
    }

    /// The streams of each rank are in rank order, with the other queues between them.
    /// No signal can be the last packet of a script. A follower therefore keeps one
    /// small local copy behind its last post.
    pub(super) fn append(&self, scripts: &mut [Script], first: u64) -> io::Result<()> {
        let count = self.ranks.len();
        if !count.is_power_of_two() || count > MAX_RANKS || scripts.len() < count * QUEUES {
            return Err(refused("a sampled readout without equal ranks"));
        }
        let peak = signal_at(first, 0);
        let mass = |rank| signal_at(first, 1 + rank);
        let complete = |rank| signal_at(first, 1 + MAX_RANKS + rank);
        for rank in 0..count {
            let script = &mut scripts[rank * QUEUES];
            let local = self.ranks[rank];
            let mark = || copied_quads(local.params, local.params, 1);
            if rank == 0 {
                script.stage([self.peak()]);
                if count > 1 {
                    script.step_post(peak)?;
                }
            } else {
                script.wait(peak)?;
            }
            let [sums, draw] = self.share(rank);
            script.stage([sums]);
            if count > 1 {
                script.step_post(mass(rank))?;
                for (n, other) in (0..count).filter(|&other| other != rank).enumerate() {
                    if n != 0 {
                        script.stage([mark()?]);
                    }
                    script.wait(mass(other))?;
                }
            }
            script.stage([draw]);
            if rank == 0 {
                for other in 1..count {
                    if other != 1 {
                        script.stage([mark()?]);
                    }
                    script.wait(complete(other))?;
                }
                script.stage([self.send()]);
            } else {
                script.step_post(complete(rank))?;
                script.stage([mark()?]);
            }
        }
        Ok(())
    }
}
