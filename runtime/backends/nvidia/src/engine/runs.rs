// =============================================================================
// File: runs.rs
// Description: One engine pass over runs of any length, all folded in place - decode rows (one token), a prompt chunk
//              and a short run beside each other - with the vocabulary head read only for the rows the caller names.
// Example: engine.step_runs(&[MixedRun { slot: 0, first: 41, tokens: &[7], decode: true }, ..], &[0])?; engine.logits(0)?;
// =============================================================================

//! **A mixed pass is the verify pass without the shadow.** `verify_step` already runs rows of runs of different
//! lengths through the ordinary per-row kernels with the recurrent layers on `conv_silu_runs_f32` and
//! `delta_rule_runs_f32`, which are the original kernels' token loop operation for operation; here every run folds in
//! place into its own seat (input slot = output slot). **A run's class decides its recurrence, never its width** (a
//! token is a prompt token or a decode token, never both): a decode run (a decode row, marked by the word's
//! `PREFILL_CHUNK_DECODE_ROW`) takes the token loop, the decode step's per-token rule; a prompt run of any length, a
//! one-token prompt tail included, takes the prompt rule over its own rows (`delta_group_f32`, its groups 16 tokens
//! from the run's first, which [`Engine::admit_group_origin`] holds to a multiple of 16). So each run answers bit for
//! bit what the step or the prompt pass answers alone.

use super::verify::RunArrays;
use super::{DeviceBuffer, Engine, EngineError, R, StepRow, fail};

/// The pass-size quantum of the block-scaled prompt product: a pass takes its products in token tiles of this many
/// rows, so a pass of `256 + n` rows costs as much for every `n` in `1..=64 - 256 % 64` and one more tile beyond it
/// (measured on the GB10, Qwen3.8 MXFP4: 256 rows 165 ms, 257 to 288 rows 184 to 186 ms, 320 rows 198 ms). A planner
/// that adds decode rows to a prompt chunk fills the tile it already pays for first.
pub const MIXED_ROW_QUANTUM: usize = 64;

/// One seat's run of a mixed pass: `tokens[i]` is at position `first + i`; `decode` for a decode row (the per-token
/// rule), else a prompt run (the prompt rule).
#[derive(Clone, Copy, Debug)]
pub struct MixedRun<'a> {
    pub slot: u32,
    pub first: u32,
    pub tokens: &'a [u32],
    pub decode: bool,
}

/// The arrays a mixed pass reads, allocated once.
pub(super) struct RunsState {
    pub(super) arrays: RunArrays,
    pub(super) head_rows: DeviceBuffer,
}

/// The mixed pass the layer loop is running.
pub(super) struct RunsPlan {
    /// The decode runs, which the token-loop kernels take (they fill the run arrays).
    pub(super) runs: u32,
    /// The prompt runs, `(first row, rows)`, each launched on the prompt rule over its own rows.
    pub(super) long: Vec<(u32, u32)>,
    /// Rows the head is read for (their logits are rows `0..head` of [`Engine::logits`]).
    pub(super) head: u32,
}

impl Engine {
    /// **One pass over runs of any length**, every run folded in place. `head_rows` are the pass rows (in run order,
    /// then token order) whose logits are wanted; [`Self::logits`]`(j)` answers the `j`-th of them. A decode row's
    /// run is one token, marked `decode`; a prompt chunk's rows need a head row only if the chunk decides (its last
    /// row).
    ///
    /// # Errors
    /// A seat named twice, an empty run, a decode run of more than one token, more rows than the limits, more head
    /// rows than `logit_rows`, a head row outside the pass, a position past the block table, a seat with a pending
    /// verify run, a prompt run of a recurrent model off a group origin ([`Self::admit_group_origin`]), or a driver
    /// refusal.
    pub fn step_runs(&mut self, runs: &[MixedRun<'_>], head_rows: &[u32]) -> R<()> {
        let rows_total: usize = runs.iter().map(|r| r.tokens.len()).sum();
        if runs.is_empty()
            || rows_total == 0
            || rows_total > self.limits.max_rows
            || head_rows.len() > self.limits.logit_rows()
        {
            return Err(EngineError(format!(
                "{} runs of {rows_total} rows with {} head rows do not fit a pass of at most {} rows, {} with logits",
                runs.len(),
                head_rows.len(),
                self.limits.max_rows,
                self.limits.logit_rows()
            )));
        }
        if head_rows.iter().any(|&r| r as usize >= rows_total) {
            return Err(EngineError("a head row outside the pass".into()));
        }
        if runs.iter().any(|run| run.decode && run.tokens.len() != 1) {
            return Err(EngineError("a decode run of more than one token".into()));
        }
        self.admit_group_origin(runs.iter().filter(|run| !run.decode).map(|run| run.first))?;
        let mut named = std::collections::HashSet::new();
        let mut rows = Vec::with_capacity(rows_total);
        let mut arrays = Vec::with_capacity(runs.len());
        let mut long = Vec::new();
        for run in runs {
            if run.tokens.is_empty() {
                return Err(EngineError("an empty run".into()));
            }
            if !named.insert(run.slot) || self.verify_pending(run.slot) {
                return Err(EngineError(format!(
                    "seat {} is named twice or has a verify run pending",
                    run.slot
                )));
            }
            if run.slot as usize >= self.limits.seats
                || (run.first as usize + run.tokens.len())
                    > self.limits.max_blocks * super::CUDA_POOL_BLOCK_POSITIONS as usize
            {
                return Err(EngineError(format!(
                    "run of seat {} at position {} is outside the limits",
                    run.slot, run.first
                )));
            }
            let (start, count) = (rows.len() as u32, run.tokens.len() as u32);
            if !run.decode {
                long.push((start, count));
            } else {
                let page = self.page_for(run.slot as usize)? as u32;
                arrays.push((page, page, start, count));
            }
            for (i, token) in run.tokens.iter().enumerate() {
                rows.push(StepRow {
                    slot: run.slot,
                    token: *token,
                    position: run.first + i as u32,
                });
            }
        }
        if self.runs.is_none() {
            let capacity = self.limits.max_rows;
            self.runs = Some(RunsState {
                arrays: RunArrays::new(&self.card, capacity)?,
                head_rows: self.card.alloc((4 * capacity).max(16)).map_err(fail)?,
            });
        }
        self.drop_cut_before(runs.iter().any(|run| !run.decode), &rows);
        self.prompt_positions = rows.iter().map(|row| row.position + 1).max().unwrap_or(0);
        // a streamed runs pass takes no prompt tiles (`PassAttention::pass_of_runs`)
        self.begin_streamed_step(&rows, true)?;
        // after the stream plan, as a prompt pass chooses it
        self.choose_table_stride(true);
        self.write_rows(&rows, 1)?;
        let state = self.runs.as_ref().ok_or("mixed pass state")?;
        state.arrays.write(&arrays)?;
        if !head_rows.is_empty() {
            let bytes: Vec<u8> = head_rows.iter().flat_map(|r| r.to_le_bytes()).collect();
            state.head_rows.write(&bytes).map_err(fail)?;
        }
        self.runs_plan = Some(RunsPlan {
            runs: arrays.len() as u32,
            long,
            head: head_rows.len() as u32,
        });
        self.last_per_seat = 1;
        self.pass_firsts = rows.iter().map(|row| row.position).collect();
        let launched = self.launches(rows.len() as u32, 1);
        self.runs_plan = None;
        launched?;
        self.settle()?;
        if self.dflash.is_some() && !self.stops_short() {
            // the drafter's context follows every run (a seat's rows are contiguous, in run order), and the target's
            // greedy choice after each row it has logits for is noted for the batched draft
            let mut row = 0;
            let context: Vec<super::dflash::ContextRun> = runs
                .iter()
                .map(|run| {
                    let at = row;
                    row += run.tokens.len();
                    super::dflash::ContextRun {
                        slot: run.slot as usize,
                        first: run.first as usize,
                        count: run.tokens.len(),
                        row: at,
                    }
                })
                .collect();
            self.dflash_follow(&context);
            let mut starts = Vec::with_capacity(runs.len());
            let mut at = 0u32;
            for run in runs {
                starts.push((at, run));
                at += run.tokens.len() as u32;
            }
            let chosen: Vec<(usize, usize, usize)> = head_rows
                .iter()
                .filter_map(|&r| {
                    starts
                        .iter()
                        .rev()
                        .find(|(start, _)| *start <= r)
                        .map(|(start, run)| {
                            (run.slot as usize, (run.first + (r - start)) as usize, 1)
                        })
                })
                .collect();
            self.dflash_note_selected(&chosen);
        }
        Ok(())
    }
}
