// =============================================================================
// File: greedy_rows.rs
// Description: The CPU backend's side of ABI 32 group 33 (ADR-0063): `step_greedy` and `prefill_greedy`, the ordinary step and prefill words with a flag an entry that answers the entry's greedy pick in place of its logits row. The row is computed exactly as the ordinary word computes it, into a scratch row for a flagged entry, and the pick is `GreedyPickRepr::of_row` of it.
// Example: let written = greedy_rows::step_greedy(executable, &seat, &steps, &picks, &mut rows, &mut answers, &mut presence)?;
// =============================================================================

//! **Every row is the ordinary word's, bit for bit; the pick is the one device-side definition of
//! the rule** ([`GreedyPickRepr::of_row`]). The CPU copies no row to the host (its logits row is
//! host memory already), so there is nothing a device pick would save here; the group is declared
//! for the serving driver's single path: a backend that offers it is asked for picks, never for
//! rows it would only scan.

use crate::encoder_load::CpuResidentError;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    BatchedStepRepr, ExecutableHandle, GreedyPickRepr, PrefillChunkInput, SeatContextRepr,
};

fn invalid(reason: &str) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// Whether the seat is a speech seat, and the width of one vocabulary row.
pub(crate) fn kind_and_width(
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<(bool, usize), CpuResidentError> {
    let backend = crate::executor::backend();
    let load = crate::encoder_runtime::seat_load(&backend, seat, function)?;
    let speech = crate::whisper_resident::is_speech_seat(&backend, seat);
    let width = usize::try_from(backend.residents().loads[&load].snapshot.shape.vocabulary)
        .map_err(|_| invalid("a vocabulary width"))?;
    Ok((speech, width))
}

/// The rows of a call in entry order: a caller's destination for an entry flagged `0`, a scratch
/// row for one flagged `1`.
fn merged<'a>(
    flags: impl Iterator<Item = u8>,
    destinations: &'a mut [&mut [f32]],
    scratch: &'a mut [Vec<f32>],
) -> Result<Vec<&'a mut [f32]>, CpuResidentError> {
    let mut caller = destinations.iter_mut();
    let mut own = scratch.iter_mut();
    let mut rows = Vec::new();
    for flag in flags {
        if flag == 0 {
            rows.push(&mut **caller.next().ok_or_else(|| invalid("a row is missing"))?);
        } else {
            rows.push(
                own.next()
                    .ok_or_else(|| invalid("a scratch row is missing"))?
                    .as_mut_slice(),
            );
        }
    }
    Ok(rows)
}

fn scratch_rows(flagged: usize, width: usize) -> Result<Vec<Vec<f32>>, CpuResidentError> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(flagged)
        .map_err(|e| CpuResidentError::busy(e.to_string()))?;
    for _ in 0..flagged {
        let mut row = Vec::new();
        row.try_reserve_exact(width)
            .map_err(|e| CpuResidentError::busy(e.to_string()))?;
        row.resize(width, 0.0);
        rows.push(row);
    }
    Ok(rows)
}

/// **`step_greedy`**: `step_rows` with a flag a step. `destinations` are the rows of the steps
/// flagged `0`, `answers` the records of the steps flagged `1`, both in step order.
pub(crate) fn step_greedy(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    picks: &[u8],
    destinations: &mut [&mut [f32]],
    answers: &mut [GreedyPickRepr],
    presence: &mut [u8],
) -> Result<u64, CpuResidentError> {
    let flagged = picks.iter().filter(|flag| **flag == 1).count();
    if picks.len() != steps.len()
        || picks.iter().any(|flag| *flag > 1)
        || answers.len() != flagged
        || destinations.len() != steps.len() - flagged
    {
        return Err(invalid(
            "a greedy step names one flag a step, one row a step flagged 0 and one record a step flagged 1",
        ));
    }
    let (speech, width) = kind_and_width(seat, GroupFunction::StepGreedy)?;
    if destinations.iter().any(|row| row.len() != width) {
        return Err(invalid("a step's row is not one vocabulary wide"));
    }
    let mut scratch = scratch_rows(flagged, width)?;
    let written = {
        let mut rows = merged(picks.iter().copied(), destinations, &mut scratch)?;
        if speech {
            crate::whisper_resident::step_rows(executable, seat, steps, &mut rows, presence)?
        } else {
            crate::hybrid_words::step_rows(executable, seat, steps, &mut rows, presence)?
        }
    };
    for (answer, row) in answers.iter_mut().zip(&scratch) {
        *answer = GreedyPickRepr::of_row(row);
    }
    Ok(written)
}

/// **`prefill_greedy`**: `prefill_rows` with a flag a chunk (`1` only on a deciding chunk).
/// `destinations` are the rows of the deciding chunks flagged `0`, `answers` the records of the
/// deciding chunks flagged `1`, in chunk order.
pub(crate) fn prefill_greedy(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    chunks: &[PrefillChunkInput<'_>],
    picks: &[u8],
    destinations: &mut [&mut [f32]],
    answers: &mut [GreedyPickRepr],
) -> Result<u64, CpuResidentError> {
    if picks.len() != chunks.len()
        || picks.iter().any(|flag| *flag > 1)
        || chunks
            .iter()
            .zip(picks)
            .any(|(chunk, flag)| !chunk.decides && *flag != 0)
    {
        return Err(invalid(
            "a greedy prefill names one flag a chunk, `1` only on a deciding chunk",
        ));
    }
    let deciding_flags: Vec<u8> = chunks
        .iter()
        .zip(picks)
        .filter(|(chunk, _)| chunk.decides)
        .map(|(_, flag)| *flag)
        .collect();
    let flagged = deciding_flags.iter().filter(|flag| **flag == 1).count();
    if answers.len() != flagged || destinations.len() != deciding_flags.len() - flagged {
        return Err(invalid(
            "a greedy prefill names one row a deciding chunk flagged 0 and one record a deciding chunk flagged 1",
        ));
    }
    let (speech, width) = kind_and_width(seat, GroupFunction::PrefillGreedy)?;
    if destinations.iter().any(|row| row.len() != width) {
        return Err(invalid("a prefill row is not one vocabulary wide"));
    }
    let mut scratch = scratch_rows(flagged, width)?;
    let written = {
        let mut rows = merged(deciding_flags.iter().copied(), destinations, &mut scratch)?;
        if speech {
            crate::whisper_resident::prefill_rows(executable, seat, chunks, &mut rows)?
        } else {
            crate::hybrid_words::prefill_rows(executable, seat, chunks, &mut rows)?
        }
    };
    for (answer, row) in answers.iter_mut().zip(&scratch) {
        *answer = GreedyPickRepr::of_row(row);
    }
    Ok(written)
}
