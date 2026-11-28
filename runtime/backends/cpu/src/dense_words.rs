// =============================================================================
// File: dense_words.rs
// Description: The words that step a sealed CPU dense decoder (profile dense-native; TF-P02-104 text generation, slice D2): `step_rows`, `prefill_rows`, `execute` and the seat words, over seats taken out of their row for engine work done without the backend's lock.
// Example: let written = dense_words::step_rows(executable, &seat, &steps, &mut rows, &mut presence)?;
// =============================================================================

//! **What this module is.** The dense decoder's counterpart of [`crate::hybrid_words`]: a seat is
//! claimed out of its row (so the engine runs without the backend's lock), the engine runs the
//! named seats' tokens ([`crate::dense_engine::DenseProgram::step_runs`]), and every seat goes back
//! with the blocks it holds. The hybrid words delegate here when the seat's model is a dense
//! decoder, so the callers (`plugin.rs`, the greedy and async words) have one name for each word.
//!
//! **A dense seat rewinds**: its cache is a position-indexed plane, so a truncation to any
//! position at or below what it holds is exact (the hybrid's recurrence allows only zero).

use crate::dense_engine::{DenseProgram, DenseRun, DenseSeat};
use crate::encoder_load::{CpuResidentError, CpuResidentLoad};
use crate::executor::CpuBackend;
use std::sync::Arc;
use tenta_device::plugin::api::ExecuteResultRepr;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::refusal::RefusalClass;
use tenta_device::plugin::repr::{
    BackendSubmitIdentity, BatchedStepRepr, ExecutableHandle, ExecutionBufferRepr,
    PrefillChunkInput, SeatContextRepr, StateRepresentationRequirementRepr,
};

/// Positions one block of a seat's promise counts, as the shared seat words count them.
const PROMISE_BLOCK_POSITIONS: usize = 16;

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// A failure after the engine began: every seat it named stands at position zero.
pub(crate) fn moved(error: &std::io::Error, class: RefusalClass) -> CpuResidentError {
    CpuResidentError::refused(
        class,
        format!(
            "the dense-native step failed after it began ({error}); every seat it named stands at \
             position zero"
        ),
    )
}

/// Whether the seat's model is a dense decoder.
pub(crate) fn is_dense_seat(backend: &CpuBackend, seat: &SeatContextRepr) -> bool {
    backend
        .residents()
        .models
        .get(&seat.model.0.raw)
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.dense.is_some())
}

/// Whether the executable is bound to a dense decoder.
pub(crate) fn is_dense_executable(backend: &CpuBackend, executable: ExecutableHandle) -> bool {
    crate::encoder_runtime::executable(backend, executable)
        .ok()
        .and_then(|exe| exe.model)
        .and_then(|(model, _)| backend.residents().models.get(&model))
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.dense.is_some())
}

/// The load of a dense seat, with its executable's binding checked when one is named.
fn dense_load(
    backend: &CpuBackend,
    executable: Option<ExecutableHandle>,
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    let load = crate::encoder_runtime::seat_load(backend, seat, function)?;
    if backend.residents().loads[&load].dense.is_none() {
        return Err(invalid("the seat's model is not a dense-native decoder"));
    }
    if let Some(handle) = executable {
        let exe = crate::encoder_runtime::executable(backend, handle)?;
        if exe.invalidated
            || exe.model != Some((seat.model.0.raw, seat.workspace.0.raw))
            || exe.security != Some(seat.security)
        {
            return Err(invalid(
                "the executable is not bound to the seat's dense-native decoder",
            ));
        }
    }
    Ok(load)
}

/// Seats taken out of their row for engine work done without the backend's lock, in the order the
/// call names them.
struct Claim {
    load: u64,
    program: Arc<DenseProgram>,
    weights: Arc<Vec<u8>>,
    seats: Vec<(u32, DenseSeat)>,
}

/// **Claims seats `slots` for one word, each grown first to what its step reaches** (`spans`: the position a seat's step
/// writes from and the position it reaches, in `slots`' order; ADR-0069 step 4, `seat_lifecycle::grow_claimed`, all or
/// none, a growth refused putting every seat back as it was).
fn claim(
    backend: &mut CpuBackend,
    load: u64,
    slots: &[u32],
    spans: &[(usize, usize)],
) -> Result<Claim, CpuResidentError> {
    if spans.len() != slots.len() {
        return Err(invalid("a word names one span a seat"));
    }
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the dense load"))?;
    for (index, slot) in slots.iter().enumerate() {
        if *slot as usize >= row.dense_seats.len() || slots[..index].contains(slot) {
            return Err(invalid(format!(
                "seat {slot} is not one of this workspace's, or is named twice in one call"
            )));
        }
        if row
            .claimed
            .get(*slot as usize)
            .is_none_or(|claimed| *claimed)
        {
            return Err(CpuResidentError::busy("the dense seat is in use"));
        }
    }
    // a seat no word acquired is acquired now (a host that has not learned `acquire_seat` serves as before)
    crate::seat_lifecycle::ensure(backend, load, slots)?;
    if let Err(refused) = backend.begin_encoder_request() {
        // the seats this word made go back where they hold nothing (ABI 50, A12)
        crate::seat_lifecycle::trim_all(
            backend,
            load,
            slots,
            crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
        );
        return Err(refused.into());
    }
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the dense load"))?;
    let (Some(program), weights) = (row.dense.clone(), Arc::clone(&row.weights)) else {
        backend.finish_encoder_request();
        return Err(invalid("the dense program"));
    };
    let mut seats = Vec::with_capacity(slots.len());
    for slot in slots {
        match row
            .dense_seats
            .get_mut(*slot as usize)
            .and_then(Option::take)
        {
            Some(seat) => seats.push((*slot, seat)),
            None => {
                for (slot, seat) in seats {
                    row.dense_seats[slot as usize] = Some(seat);
                }
                backend.finish_encoder_request();
                crate::seat_lifecycle::trim_all(
                    backend,
                    load,
                    slots,
                    crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
                );
                return Err(CpuResidentError::busy("the dense seat is in use"));
            }
        }
    }
    for (slot, _) in &seats {
        row.claimed[*slot as usize] = true;
    }
    let mut claim = Claim {
        load,
        program,
        weights,
        seats,
    };
    let promises: Vec<usize> = claim
        .seats
        .iter()
        .map(|(slot, _)| {
            backend.residents().loads.get(&load).map_or(0, |row| {
                crate::seat_lifecycle::promised_positions(row, *slot as usize)
            })
        })
        .collect();
    let mut growths: Vec<crate::seat_lifecycle::Growth<'_>> = claim
        .seats
        .iter_mut()
        .zip(spans)
        .zip(promises)
        .map(
            |(((_, seat), &(position, reach)), promise)| crate::seat_lifecycle::Growth {
                held: seat.positions(),
                position: position.min(seat.positions()),
                record: seat.kv_mut(),
                reach,
                promise,
            },
        )
        .collect();
    let grown = crate::seat_lifecycle::grow_claimed(
        backend,
        load,
        &mut growths,
        crate::seat_lifecycle::Gives::First,
    );
    drop(growths);
    if let Err(error) = grown {
        // (a trim inside a claim that answered a growth shortage grows no spare)
        restore(
            backend,
            claim,
            None,
            crate::seat_lifecycle::SpareGrowth::Never,
        );
        return Err(error);
    }
    Ok(claim)
}

/// Puts every claimed seat back, its held blocks and (after a step) its step time recorded.
fn restore(
    backend: &mut CpuBackend,
    claim: Claim,
    occupancy: Option<u64>,
    growth: crate::seat_lifecycle::SpareGrowth,
) {
    let slots: Vec<u32> = claim.seats.iter().map(|(slot, _)| *slot).collect();
    if let Some(row) = backend.residents_mut().loads.get_mut(&claim.load) {
        for (slot, seat) in claim.seats {
            let index = slot as usize;
            row.held[index] = seat.positions().div_ceil(PROMISE_BLOCK_POSITIONS);
            if let Some(nanoseconds) = occupancy {
                row.occupancy[index] = nanoseconds;
            }
            row.dense_seats[index] = Some(seat);
            row.claimed[index] = false;
        }
    }
    backend.finish_encoder_request();
    // a seat a failed word made and left empty goes back where another workspace shares the device's budget (ABI 50,
    // A12); a seat holding positions or a promise is left as it is
    crate::seat_lifecycle::trim_all(backend, claim.load, &slots, growth);
}

/// **Engine work on claimed seats, a panic contained**: a panic leaves every claimed seat at
/// position zero and is answered `PANIC`.
fn guarded<T>(
    claim: &mut Claim,
    work: impl FnOnce(&DenseProgram, &[u8], &mut [(u32, DenseSeat)]) -> Result<T, CpuResidentError>,
) -> Result<T, CpuResidentError> {
    let program = Arc::clone(&claim.program);
    let weights = Arc::clone(&claim.weights);
    let seats = &mut claim.seats;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        work(&program, &weights, seats)
    })) {
        Ok(answer) => answer,
        Err(_) => {
            for (_, seat) in &mut claim.seats {
                drop(seat.truncate(0));
            }
            Err(CpuResidentError::panicked(
                "the dense-native engine panicked; every seat it named stands at zero",
            ))
        }
    }
}

/// Runs `runs` through the engine: refused before anything moves, or a failure after, every seat
/// cut to zero.
fn run(
    program: &DenseProgram,
    weights: &[u8],
    runs: &mut [DenseRun<'_>],
    failed: RefusalClass,
) -> Result<(), CpuResidentError> {
    program
        .admit_runs(runs)
        .map_err(|error| invalid(error.to_string()))?;
    program.step_runs(weights, runs).map_err(|error| {
        for run in runs.iter_mut() {
            drop(run.seat.truncate(0));
        }
        moved(&error, failed)
    })
}

fn position(value: u64) -> Result<usize, CpuResidentError> {
    usize::try_from(value).map_err(|_| invalid("a position past the address space"))
}

/// The vocabulary of a dense load.
fn vocabulary(row: &CpuResidentLoad) -> Result<usize, CpuResidentError> {
    row.dense
        .as_ref()
        .map(|program| program.vocabulary)
        .ok_or_else(|| invalid("the dense program"))
}

/// **`step_rows`** (ABI 13 group 17): one decode step on each named seat, every row into its own
/// destination, in one engine call.
pub(crate) fn step_rows(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    rows: &mut [&mut [f32]],
    presence: &mut [u8],
) -> Result<u64, CpuResidentError> {
    if steps.is_empty() || presence.len() != steps.len() || rows.len() != steps.len() {
        return Err(invalid(
            "a step word names one presence byte and one row a step",
        ));
    }
    let mut positions = Vec::with_capacity(steps.len());
    for step in steps {
        step.admit()
            .map_err(|_| invalid("a malformed BatchedStepRepr"))?;
        positions.push(position(step.position)?);
    }
    let slots: Vec<u32> = steps.iter().map(|step| step.slot).collect();
    let spans: Vec<(usize, usize)> = positions
        .iter()
        .map(|first| (*first, first.saturating_add(1)))
        .collect();
    let mut claim = {
        let mut backend = crate::executor::backend();
        let load = dense_load(&backend, Some(executable), seat, GroupFunction::StepRows)?;
        let width = vocabulary(&backend.residents().loads[&load])?;
        if rows.iter().any(|row| row.len() != width) {
            return Err(invalid("a step's row is not one vocabulary wide"));
        }
        claim(&mut backend, load, &slots, &spans)?
    };
    let started = std::time::Instant::now();
    let answer = guarded(&mut claim, |program, weights, seats| {
        let mut runs: Vec<DenseRun<'_>> = seats
            .iter_mut()
            .zip(steps)
            .zip(positions.iter())
            .zip(rows.iter_mut())
            .map(|((((_, seat), step), first), row)| DenseRun {
                seat,
                tokens: std::slice::from_ref(&step.token),
                first: *first,
                logits: Some(&mut **row),
            })
            .collect();
        run(program, weights, &mut runs, RefusalClass::Invalid)
    });
    let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    restore(
        &mut crate::executor::backend(),
        claim,
        Some(elapsed),
        crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
    );
    answer?;
    presence.fill(1);
    Ok(steps.len() as u64)
}

/// **`prefill_rows`** (ABI 30 group 31): one prompt chunk on each named seat in one engine call,
/// every deciding chunk's row into its own destination, in entry order. A failure after the chunks
/// began is `PARTIAL`.
pub(crate) fn prefill_rows(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    chunks: &[PrefillChunkInput<'_>],
    rows: &mut [&mut [f32]],
) -> Result<u64, CpuResidentError> {
    let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
    if chunks.is_empty() || rows.len() != deciding {
        return Err(invalid(
            "a prefill word names one row for each deciding chunk",
        ));
    }
    let firsts = chunks
        .iter()
        .map(|chunk| position(chunk.first_position))
        .collect::<Result<Vec<_>, _>>()?;
    let slots: Vec<u32> = chunks.iter().map(|chunk| chunk.slot).collect();
    let spans: Vec<(usize, usize)> = chunks
        .iter()
        .zip(&firsts)
        .map(|(chunk, first)| (*first, first.saturating_add(chunk.tokens.len())))
        .collect();
    let mut claim = {
        let mut backend = crate::executor::backend();
        let load = dense_load(&backend, Some(executable), seat, GroupFunction::PrefillRows)?;
        let width = vocabulary(&backend.residents().loads[&load])?;
        if rows.iter().any(|row| row.len() != width) {
            return Err(invalid("a prefill row is not one vocabulary wide"));
        }
        claim(&mut backend, load, &slots, &spans)?
    };
    let started = std::time::Instant::now();
    let answer = guarded(&mut claim, |program, weights, seats| {
        let mut destinations = rows.iter_mut();
        let mut runs = Vec::with_capacity(chunks.len());
        for (((_, seat), chunk), first) in seats.iter_mut().zip(chunks).zip(&firsts) {
            let logits = if chunk.decides {
                Some(
                    &mut **destinations
                        .next()
                        .ok_or_else(|| invalid("a deciding chunk has no row"))?,
                )
            } else {
                None
            };
            runs.push(DenseRun {
                seat,
                tokens: chunk.tokens,
                first: *first,
                logits,
            });
        }
        run(program, weights, &mut runs, RefusalClass::Partial)
    });
    let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    restore(
        &mut crate::executor::backend(),
        claim,
        Some(elapsed),
        crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
    );
    answer?;
    Ok(deciding as u64)
}

/// **One step through `execute`**: the seat step payload (TFS2) of the one input buffer names the
/// seat, the first position and the tokens; the logits row of the last token is written,
/// little-endian `f32`, at the start of the one output buffer.
pub(crate) fn execute(
    executable: ExecutableHandle,
    identity: &BackendSubmitIdentity,
    preconditions: &[StateRepresentationRequirementRepr],
    contracts: usize,
    inputs: &[ExecutionBufferRepr],
    outputs: &[ExecutionBufferRepr],
) -> Result<ExecuteResultRepr, CpuResidentError> {
    let ([input], [output]) = (inputs, outputs) else {
        return Err(invalid(
            "a dense step reads one input and writes one output",
        ));
    };
    let (mut claim, device, first, tokens, width) = {
        let mut backend = crate::executor::backend();
        if preconditions.is_empty() || contracts == 0 {
            return Err(invalid(
                "an execute carries its preconditions and publication contracts",
            ));
        }
        let exe = crate::encoder_runtime::executable(&backend, executable)?;
        if exe.invalidated {
            return Err(invalid("the executable is invalidated"));
        }
        let (model, workspace) = exe
            .model
            .ok_or_else(|| invalid("the executable is bound to no model"))?;
        let (device, security) = (exe.device, exe.security);
        backend.admit_resident_identity(device, identity)?;
        if security != Some(identity.security) {
            return Err(invalid("the submission's security is not the executable's"));
        }
        let (slot, first, tokens) =
            crate::whisper_resident::seat_step(&backend.resident_buffer_bytes(device, *input)?)?;
        let load = *backend
            .residents()
            .models
            .get(&model)
            .ok_or_else(|| invalid("the dense model"))?;
        let row = &backend.residents().loads[&load];
        if row.workspace != workspace
            || slot as usize >= row.dense_seats.len()
            || row.model_released
            || row.workspace_released
        {
            return Err(invalid("a dense step names a seat the model does not hold"));
        }
        let width = vocabulary(row)?;
        if !output.is_writable() || (output.length as usize) < width * 4 {
            return Err(invalid("a dense step's output holds no whole logits row"));
        }
        // the output is admitted before any work, so a row is never computed and then dropped
        backend.resident_buffer_bytes(device, *output)?;
        (
            claim(
                &mut backend,
                load,
                &[slot],
                &[(first, first.saturating_add(tokens.len()))],
            )?,
            device,
            first,
            tokens,
            width,
        )
    };
    let mut logits = vec![0.0_f32; width];
    let started = std::time::Instant::now();
    let answer = guarded(&mut claim, |program, weights, seats| {
        let [(_, seat)] = seats else {
            return Err(invalid("a dense step claims one seat"));
        };
        let mut runs = [DenseRun {
            seat,
            tokens: &tokens,
            first,
            logits: Some(&mut logits),
        }];
        run(program, weights, &mut runs, RefusalClass::Invalid)
    });
    let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let mut backend = crate::executor::backend();
    restore(
        &mut backend,
        claim,
        Some(elapsed),
        crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
    );
    answer?;
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in &logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let written = backend.write_resident_buffer(device, *output, &bytes)?;
    let event = backend.resident_completed_event();
    Ok(ExecuteResultRepr {
        struct_size: std::mem::size_of::<ExecuteResultRepr>(),
        event,
        observed_submission_intent: identity.submission_intent,
        observed_precondition_digest: tenta_device::plugin::conformance::precondition_digest(
            preconditions,
        ),
        observed_security: identity.security,
        output_bytes_written: written,
    })
}

/// The seat at home of an unclaimed slot, or `BUSY`.
fn home(row: &mut CpuResidentLoad, slot: u32) -> Result<&mut DenseSeat, CpuResidentError> {
    let index = slot as usize;
    if row.claimed.get(index).is_none_or(|claimed| *claimed) {
        return Err(CpuResidentError::busy("the dense seat is in use"));
    }
    row.dense_seats
        .get_mut(index)
        .and_then(Option::as_mut)
        .ok_or_else(|| CpuResidentError::busy("the dense seat is in use"))
}

/// **The seat words on a dense seat**: a release gives the seat's positions and its promise back; a
/// truncation to any position at or below what it holds is exact (the cache is indexed by
/// position), and one above changes nothing. Answers the blocks recovered.
pub(crate) fn clear(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    function: GroupFunction,
    positions: u64,
) -> Result<u64, CpuResidentError> {
    let load = dense_load(backend, None, seat, function)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the dense load"))?;
    let index = seat.slot as usize;
    let before = row.held[index];
    if row.acquired.get(index).is_some_and(|live| !*live) {
        // a seat nobody acquired holds nothing: a release or a cut to zero changes nothing, but under
        // one budget the promise a release gives back, whose holds fall with it (ABI 50, A12)
        if function == GroupFunction::ReleaseSeat && row.budget_account.is_some() {
            row.promises[index] = 0;
            row.held[index] = 0;
            crate::seat_lifecycle::settle(backend, load);
        }
        return if function == GroupFunction::ReleaseSeat || positions == 0 {
            Ok(0)
        } else {
            Err(invalid(
                "a dense-native seat nobody acquired holds no positions",
            ))
        };
    }
    if crate::seat_lifecycle::unmade(row, index) {
        // **a seat whose record went back to the device's budget holds nothing** (ABI 50, A12): a release gives its
        // promise back, any cut changes nothing
        if function == GroupFunction::ReleaseSeat {
            row.promises[index] = 0;
            row.held[index] = 0;
            row.occupancy[index] = u64::MAX;
        }
        crate::seat_lifecycle::settle(backend, load);
        // a trim the ledger refuses leaves the seat as it was: the word took effect and answers so
        let _ = crate::seat_lifecycle::trim(backend, load, index);
        return Ok(0);
    }
    let held = home(row, seat.slot)?;
    if function == GroupFunction::ReleaseSeat {
        drop(held.truncate(0));
        row.promises[index] = 0;
        row.held[index] = 0;
        row.occupancy[index] = u64::MAX;
        // the promise's holds fall with it; a trim the ledger refuses leaves the seat made: the release
        // took effect and answers so
        crate::seat_lifecycle::settle(backend, load);
        let _ = crate::seat_lifecycle::trim(backend, load, index);
        return Ok(before as u64);
    }
    let holds = held.positions() as u64;
    if positions < holds {
        held.truncate(position(positions)?)
            .map_err(|error| invalid(error.to_string()))?;
    }
    let after = held.positions().div_ceil(PROMISE_BLOCK_POSITIONS);
    row.held[index] = after;
    // a seat cut to nothing gives its record back to the device's budget where another workspace shares it (A12)
    let _ = crate::seat_lifecycle::trim(backend, load, index);
    Ok(before.saturating_sub(after) as u64)
}
