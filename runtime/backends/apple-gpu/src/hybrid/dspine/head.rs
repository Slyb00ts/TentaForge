// =============================================================================
// File: dspine/head.rs
// Description: The DSpine drafter's head and walk on the hybrid Metal engine (TF-P02-104, Apple port slice A4): each proposal row's sixteen candidates from the target's own head on the device, their base logits by the head's rows dequantized on the device, the shared serial walk on the host a seat a thread, and the draft word's answer: one draft pass a round for every seat whose next anchor the target's last pass chose, a draft made ahead answered when its seat asks.
// Example: let proposals = engine.dspine_draft_one(&device, &arena, seat, anchor, want)?;
// =============================================================================

//! **What a draft answers** is `tenta_reference::dspine::DSpineReferenceDrafter::draft` (the
//! publisher's `kernels/dspine.py`; `evidence/TF-P02-104/apple-dspine-port-design-20261109.md`,
//! slice A4):
//!
//! 1. The draft pass ([`HybridEngine::dspine_draft_rows`]) runs each seat's block and, in the same
//!    command buffer, the target's head over each block's first `want` proposal rows and each
//!    row's slices' sixteen best (`dspine_top16_f32`); the host merges the slices
//!    (`crate::dspine::dspine_candidates`).
//! 2. Each candidate's **base logit** `E[c] . (w ⊙ raw)`: its head row dequantized on the device by
//!    the head's own gather (`gather_rows_f32`), the last bridge write's pre-write row times the
//!    output norm's weights, summed on the host in `f64`.
//! 3. The **walk** (`tenta_execution_artifact::dspine_walk::walk_block`, the definition the AMD
//!    drafter walks by): from the anchor, each row's message from its sender's packed row and each
//!    candidate's score `base + rms (M . TG[c])`, the best the next row's sender; a seat a thread.
//!
//! **One path.** Every stage reads a row, a block or a seat of its own: the backbone and the head
//! run in rows mode, the selection does no arithmetic, the gather and the bases are a row's, the
//! walk a seat's. So a seat's proposals are the same drafted alone and beside any other seats (the
//! permanent test `qwen38_27b_stock_dspine_serves_the_texts_speculation_off_serves`), and whatever a
//! draft proposes, the verify decides every committed token: the served texts are speculation
//! off's.

use super::pass::{self, CANDIDATES, GATHERED, TOP_BITS, TOP_IDS};
use super::*;
use crate::kernels::DSPINE_TOP_SLICES;
use tenta_execution_artifact::dspine_walk::{WalkRow, walk_block};

/// Draft passes a seat may go without asking before it is no longer drafted ahead (as the DFlash
/// drafter's).
const QUIET_ROUNDS: usize = 16;

/// What one proposal row hands the walk, gathered on the host.
struct Proposal {
    candidates: [u32; WALK_CANDIDATES],
    bases: [f32; WALK_CANDIDATES],
}

impl HybridEngine {
    /// **Refuses a target whose head the walk cannot read**: the base logits are the head's rows,
    /// dequantized by the gather kernel of its format.
    pub(super) fn dspine_head_gathers(&self) -> AppleResult<()> {
        let head = self.plan.head;
        GatherShape::new(
            format_of(head.kind)?,
            narrow(self.widths.vocabulary, "vocabulary")?,
            narrow(head.columns, "head columns")?,
            1,
        )?
        .with_group_shift(head.group_shift)
        .map(|_| ())
        .map_err(|error| {
            AppleRefusal::NotComputed(format!(
                "the DSpine walk reads the target's head rows, which no gather reads: {error}"
            ))
        })
    }

    /// The most proposals one DSpine draft carries: its block less its anchor (0 with none).
    pub(crate) fn dspine_block(&self) -> usize {
        self.dspine
            .as_ref()
            .map_or(0, |state| state.weights.shape.block_size - 1)
    }

    /// **Whether the DSpine drafter can draft for `seat` now**: the seat holds a ring, its context
    /// reaches the seat's last position and no verify of the seat waits.
    pub(crate) fn dspine_can_draft(&self, seat: usize) -> bool {
        // a seat the gate let go is drafted for by no head, ahead or in a batch (ABI 86)
        if self.drafting_let_go_of(seat) {
            return false;
        }
        self.dspine.as_ref().is_some_and(|state| {
            state.ring_index(seat).is_some()
                && state.held.get(seat).copied().flatten() == Some(self.pool.held(seat))
                && self.pending.get(seat).is_some_and(Option::is_none)
        })
    }

    /// **Notes what the target chose after each row of a pass**, per seat (`note_selected`).
    pub(in crate::hybrid) fn dspine_note_selected(
        &mut self,
        chosen: &[(usize, Vec<(usize, u32)>)],
    ) {
        if let Some(state) = self.dspine.as_mut() {
            for (seat, record) in chosen {
                if let Some(slot) = state.selected.get_mut(*seat) {
                    slot.clone_from(record);
                }
            }
        }
    }

    /// **Drafts for `seat` after `anchor`, and in the same pass for every other seat that has been
    /// drafting and whose next anchor the target's last pass already chose** (at most the ring
    /// pool's seats), so a round of concurrent requests makes one draft pass; a draft made ahead
    /// answers its seat when it asks at the same position and anchor and holds the ask. Answers at
    /// most `want` proposals.
    pub(crate) fn dspine_draft_one(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        anchor: u32,
        want: usize,
    ) -> AppleResult<Vec<u32>> {
        // a seat the gate let go asks nothing and is answered no proposal (ABI 86)
        if self.drafting_let_go_of(seat) {
            return Ok(Vec::new());
        }
        let position = self.pool.held(seat);
        let seats = self.pool.seats();
        let (want, most) = {
            let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            let want = want.clamp(1, state.weights.shape.block_size - 1);
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = true;
            }
            if let Some(quiet) = state.quiet.get_mut(seat) {
                *quiet = 0;
            }
            if let Some(slot) = state.prefetched.get_mut(seat)
                && let Some((at, token, mut tokens)) = slot.take()
                && at == position
                && token == anchor
                && tokens.len() >= want
            {
                tokens.truncate(want);
                return Ok(tokens);
            }
            (want, state.rings)
        };
        let mut requests = vec![(seat, anchor)];
        for other in 0..seats {
            if requests.len() >= most {
                break;
            }
            if other == seat || !self.dspine_can_draft(other) {
                continue;
            }
            let held = self.pool.held(other);
            let vocabulary = self.widths.vocabulary;
            let Some(state) = self.dspine.as_mut() else {
                break;
            };
            if !state.drafting[other] {
                continue;
            }
            state.quiet[other] += 1;
            if state.quiet[other] > QUIET_ROUNDS {
                state.drafting[other] = false;
                continue;
            }
            let predicted = state.selected[other]
                .iter()
                .find(|(at, _)| *at + 1 == held)
                .map(|(_, token)| *token);
            // A draft made ahead that holds this width is not drafted again.
            let already = state.prefetched[other]
                .as_ref()
                .is_some_and(|(at, token, tokens)| {
                    Some(*token) == predicted && *at == held && tokens.len() >= want
                });
            if let (Some(token), false) = (predicted, already)
                && (token as usize) < vocabulary
            {
                requests.push((other, token));
            }
        }
        let proposals = self.dspine_draft(device, arena, &requests, want)?;
        let mut answers = proposals.into_iter();
        let mut mine = answers.next().unwrap_or_default();
        for (&(other, token), tokens) in requests.iter().skip(1).zip(answers) {
            let held = self.pool.held(other);
            if let Some(state) = self.dspine.as_mut()
                && let Some(slot) = state.prefetched.get_mut(other)
            {
                *slot = Some((held, token, tokens));
            }
        }
        mine.truncate(want);
        Ok(mine)
    }

    /// **One draft of every request** `(seat, anchor)`, `want` proposals each (fewer where a row's
    /// head held fewer than sixteen numbers: the draft ends there), in request order. The seats do
    /// not change.
    pub(crate) fn dspine_draft(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        requests: &[(usize, u32)],
        want: usize,
    ) -> AppleResult<Vec<Vec<u32>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // a seat the gate let go is answered no proposal and the others are drafted alone (ABI 86)
        if requests
            .iter()
            .any(|(seat, _)| self.drafting_let_go_of(*seat))
        {
            let drafted: Vec<(usize, u32)> = requests
                .iter()
                .copied()
                .filter(|(seat, _)| !self.drafting_let_go_of(*seat))
                .collect();
            let mut proposals = self
                .dspine_draft(device, arena, &drafted, want)?
                .into_iter();
            return Ok(requests
                .iter()
                .map(|(seat, _)| {
                    if self.drafting_let_go_of(*seat) {
                        Vec::new()
                    } else {
                        proposals.next().unwrap_or_default()
                    }
                })
                .collect());
        }
        let block = self
            .dspine
            .as_ref()
            .ok_or(AppleRefusal::OutOfRange)?
            .weights
            .shape
            .block_size;
        let want = want.clamp(1, block - 1);
        for &(seat, _) in requests {
            if !self.dspine_can_draft(seat) {
                return Err(AppleRefusal::NotComputed(
                    "the DSpine drafter does not know this seat's history".to_owned(),
                ));
            }
        }
        self.dspine_draft_rows(device, arena, requests, want)?;
        let outcome = self.dspine_walk(device, arena, requests, want);
        if outcome.is_err()
            && let Some(state) = self.dspine.as_mut()
        {
            for (seat, _) in requests {
                state.forget(*seat);
            }
        }
        outcome
    }

    /// **The walk of the last draft pass's blocks**: the slices merged into each row's sixteen,
    /// their head rows gathered on the device, the bases and the walk on the host.
    fn dspine_walk(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        requests: &[(usize, u32)],
        want: usize,
    ) -> AppleResult<Vec<Vec<u32>>> {
        let head = self.plan.head;
        let vocabulary = self.widths.vocabulary;
        let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let (block, d, rank) = (
            state.weights.shape.block_size,
            state.weights.shape.model_dim,
            state.weights.shape.rank,
        );
        let compact = requests.len() * want;
        let records = compact * DSPINE_TOP_SLICES * WALK_CANDIDATES;
        let mut work = state.work.take().ok_or(AppleRefusal::OutOfRange)?;
        let words = |buffer: &MetalBuffer, count: usize| -> Vec<u32> {
            buffer.as_bytes()[..count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect()
        };
        let merged = crate::dspine::dspine_candidates(
            &words(&work[TOP_IDS], records),
            &words(&work[TOP_BITS], records),
            DSPINE_TOP_SLICES,
        );
        // Each row's candidates for the gather; a row of fewer than sixteen numbers gathers row 0.
        let named: Vec<u8> = merged
            .iter()
            .flat_map(|row| (0..WALK_CANDIDATES).map(move |lane| row.map_or(0, |row| row[lane].0)))
            .flat_map(u32::to_le_bytes)
            .collect();
        work[CANDIDATES].as_bytes_mut()[..named.len()].copy_from_slice(&named);
        let gathered = (|| -> AppleResult<()> {
            let shape = GatherShape::new(
                format_of(head.kind)?,
                narrow(vocabulary, "vocabulary")?,
                narrow(d, "width")?,
                narrow(compact * WALK_CANDIDATES, "candidates")?,
            )?
            .with_group_shift(head.group_shift)?;
            let table = self.weights(arena, head)?;
            let kernels = &self.kernels;
            let mut batch = device.batch(&mut work)?;
            batch.encode(move |set| {
                let ([tokens], [out]) = set.slots([CANDIDATES], [GATHERED])?;
                kernels.gather_rows_f32(shape, table, tokens, out)
            })?;
            batch.finish()?;
            Ok(())
        })();
        let state = self.dspine.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let raw_role = state.raw_role;
        let outcome = gathered.and_then(|()| {
            let floats = |role: usize, count: usize| -> Vec<f32> {
                work[role].as_bytes()[..count * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect()
            };
            let rows = requests.len() * block;
            let raw = floats(raw_role, rows * d);
            let norms = floats(pass::NORMS, rows);
            let packed = floats(pass::PACKED, rows * 3 * rank);
            let rows_of = &work[GATHERED].as_bytes()[..compact * WALK_CANDIDATES * d * 4];
            let weights = &state.weights.output_norm;
            let scale = f64::from(head.tensor_scale);
            let tables = &state.tables;
            // **A seat's walk on a thread of its own**: it reads its own rows and the shared
            // tables only, so each answers the bits it would alone.
            let walk = |slot: usize, anchor: u32| -> AppleResult<Vec<u32>> {
                let mut proposals: Vec<Proposal> = Vec::with_capacity(want);
                for proposal in 0..want {
                    let compacted = slot * want + proposal;
                    let Some(candidates) = merged[compacted] else {
                        break;
                    };
                    let row = slot * block + 1 + proposal;
                    let weighted: Vec<f64> = raw[row * d..(row + 1) * d]
                        .iter()
                        .zip(weights)
                        .map(|(raw, weight)| f64::from(*raw) * f64::from(*weight))
                        .collect();
                    // the lanes ascending by id, each with its base logit
                    let mut lanes: Vec<(u32, f32)> = candidates
                        .iter()
                        .enumerate()
                        .map(|(lane, (id, _))| {
                            let at = (compacted * WALK_CANDIDATES + lane) * d * 4;
                            let sum: f64 = rows_of[at..at + d * 4]
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .zip(&weighted)
                                .map(|(word, weighted)| {
                                    f64::from(f32::from_le_bytes(*word)) * weighted
                                })
                                .sum();
                            (*id, (sum * scale) as f32)
                        })
                        .collect();
                    lanes.sort_unstable_by_key(|(id, _)| *id);
                    proposals.push(Proposal {
                        candidates: std::array::from_fn(|lane| lanes[lane].0),
                        bases: std::array::from_fn(|lane| lanes[lane].1),
                    });
                }
                let walk_rows: Vec<WalkRow<'_>> = proposals
                    .iter()
                    .enumerate()
                    .map(|(proposal, gathered)| {
                        let row = slot * block + 1 + proposal;
                        WalkRow {
                            candidates: gathered.candidates,
                            bases: gathered.bases,
                            query: &packed[row * 3 * rank..row * 3 * rank + rank],
                            rms: norms[row],
                        }
                    })
                    .collect();
                walk_block(&walk_rows, anchor, tables)
                    .map(|walked| walked.proposals)
                    .map_err(|error| malformed(error.to_string()))
            };
            if requests.len() == 1 {
                return walk(0, requests[0].1).map(|proposals| vec![proposals]);
            }
            let walk = &walk;
            std::thread::scope(|scope| {
                let walks: Vec<_> = requests
                    .iter()
                    .enumerate()
                    .map(|(slot, &(_, anchor))| scope.spawn(move || walk(slot, anchor)))
                    .collect();
                walks
                    .into_iter()
                    .map(|walk| {
                        walk.join().unwrap_or_else(|_| {
                            Err(AppleRefusal::NotComputed(
                                "a seat's DSpine walk panicked".to_owned(),
                            ))
                        })
                    })
                    .collect()
            })
        });
        state.work = Some(work);
        outcome
    }
}
