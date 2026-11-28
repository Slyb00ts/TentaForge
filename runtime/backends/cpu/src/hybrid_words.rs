// =============================================================================
// File: hybrid_words.rs
// Description: The plugin words over the CPU's Qwen3.5 hybrid (TF-P02-104 slices 3 and 4): `attach_tower` and the image rows a paired tower seat lends, the step words (`step_rows` of ABI 13 group 17, `prefill_rows` of ABI 30 group 31, and `execute` with the seat step payload), the seat words of group 15 for a seat that cannot rewind (truncated only to zero or to what it holds), and a whole seat parked in host memory and brought back for a swap (ADR-0055) — every row the engine's own bits.
// Example: let written = step_rows(executable, &seat, &steps, &mut rows, &mut presence)?;
// =============================================================================

//! **One road for every step word.** `step_rows`, `prefill_rows` and `execute` all claim the seats
//! they name under the backend's lock, run [`HybridProgram::step_runs`] without it, and put the
//! seats back; so a decode of several seats in one call is one engine call whose passes stream each
//! weight once for all of them, and every row is the bits of the same seat stepped alone
//! (`seats_stepped_side_by_side_answer_their_solo_bits`). A claimed seat answers its seat words
//! `BUSY` until it is back, and the backend counts a request while it is out, so a drain waits.
//!
//! **Refusal or failure.** Every rule of the engine (`HybridProgram::admit_runs`: tokens, positions,
//! rows, seats) is asked before any seat moves, and its refusal moves nothing. A failure inside a
//! pass (an unreadable plane, a row that is not finite, a panic) leaves every seat the call named
//! at position zero, so no later step continues from a state that was cut short: `prefill_rows`
//! answers it `PARTIAL` (the host abandons every seat of the call), the other words their refusal.
//!
//! **Image rows** (ABI 38 `attach_tower`, TF-P02-104 slice 4). A model with a tower attached claims
//! the paired tower seats with its own (slot for slot), plans each run's pads against its tower
//! seat's windows ([`tenta_schedule::image_rows::plan_call`]) before anything moves, and lets the engine
//! substitute the rows; a decode on a seat whose prompt has not taken every row is refused by name.
//! The seat's image runs and cursor travel with it through a park.
//!
//! **A seat that cannot rewind.** A truncation to zero gives the seat back to its next prompt, one
//! to what the seat holds (or past it) changes nothing, and anything between is refused by name
//! (`tenta_core_types::truncation_is_exact`).
//!
//! **Parking a whole seat** (ADR-0055 decision 2). `park_prefix` on a seat that stands at exactly
//! the positions named copies its attention caches up to there, every recurrent state and every
//! convolution window into host memory under the host's handle, within the bytes
//! `set_prefix_store_budget` allows (a park that does not fit is the ordinary miss); `unpark_prefix`
//! writes them back into an empty seat, which then stands exactly where the parked one stood and
//! steps on bit for bit; `drop_parked_prefix` frees them. The copy is a function of the positions
//! held: `2 · attention layers · positions · kv · 2` bytes of cache and the fixed state and window
//! bytes of every recurrent layer.

use crate::encoder_int::Compute;
use crate::encoder_load::{CpuResidentError, CpuResidentLoad};
use crate::executor::CpuBackend;
use crate::hybrid_engine::{HybridProgram, HybridSeat};
use crate::hybrid_step::{RunImages, SeatRun, StepOptions};
use crate::kv_arena::Side;
use crate::vision_engine::{CpuVisionSeat, VisionShared};
use std::sync::Arc;
use tenta_device::plugin::api::ExecuteResultRepr;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::refusal::RefusalClass;
use tenta_device::plugin::repr::{
    BackendSubmitIdentity, BatchedStepRepr, ExecutableHandle, ExecutionBufferRepr,
    PrefillChunkInput, PrefixContextRepr, PrefixHoldingRepr, PrefixShareRepr, SeatContextRepr,
    SnapshotStoreRepr, StateRepresentationRequirementRepr,
};
use tenta_device::plugin::status::Status;
use tenta_schedule::image_rows::{CallPlan, ImageCursor, RowsRefusal, WindowGrid};
use tenta_schedule::imrope::SeatRope;

/// Positions one block of a seat's promise counts, as the shared seat words count them.
const PROMISE_BLOCK_POSITIONS: usize = 16;

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// An image rule's refusal (`speech-rows-mismatch`, `speech-rows-unconsumed`): `INVALID` by name,
/// before anything moved.
fn rows_refused(refusal: &RowsRefusal) -> CpuResidentError {
    invalid(refusal.to_string())
}

/// A failure inside a pass, after seats moved.
pub(crate) fn moved(error: &std::io::Error, class: RefusalClass) -> CpuResidentError {
    CpuResidentError::refused(
        class,
        format!(
            "the qwen35-hybrid step failed after it began ({error}); every seat it named stands at \
             position zero"
        ),
    )
}

/// **A whole hybrid seat in host memory** (ADR-0055): its caches up to `positions`, its recurrent
/// states and windows, at exactly `positions`.
#[derive(Debug)]
pub(crate) struct ParkedHybridSeat {
    positions: usize,
    keys: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
    states: Vec<Vec<f32>>,
    windows: Vec<Vec<f32>>,
    /// The seat's image runs (its rotary shift) and image cursor (TF-P02-104 slice 4): a seat that
    /// took an image comes back turning its text rows by the same shift.
    rope: SeatRope,
    images: ImageCursor,
    bytes: u64,
}

/// Whether the seat's model is a hybrid.
pub(crate) fn is_hybrid_seat(backend: &CpuBackend, seat: &SeatContextRepr) -> bool {
    backend
        .residents()
        .models
        .get(&seat.model.0.raw)
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.hybrid.is_some())
}

/// Whether the executable is bound to a hybrid model.
pub(crate) fn is_hybrid_executable(backend: &CpuBackend, executable: ExecutableHandle) -> bool {
    crate::encoder_runtime::executable(backend, executable)
        .ok()
        .and_then(|exe| exe.model)
        .and_then(|(model, _)| backend.residents().models.get(&model))
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.hybrid.is_some())
}

/// The load of a hybrid seat, with its executable's binding checked when one is named.
fn hybrid_load(
    backend: &CpuBackend,
    executable: Option<ExecutableHandle>,
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    let load = crate::encoder_runtime::seat_load(backend, seat, function)?;
    if backend.residents().loads[&load].hybrid.is_none() {
        return Err(invalid("the seat's model is not a qwen35-hybrid"));
    }
    if let Some(handle) = executable {
        let exe = crate::encoder_runtime::executable(backend, handle)?;
        if exe.invalidated
            || exe.model != Some((seat.model.0.raw, seat.workspace.0.raw))
            || exe.security != Some(seat.security)
        {
            return Err(invalid(
                "the executable is not bound to the seat's qwen35-hybrid",
            ));
        }
    }
    Ok(load)
}

/// **Seats taken out of their row for engine work done without the backend's lock**, in the order
/// the call names them, and — where the model has a tower attached (ABI 38) — the paired tower
/// seats beside them, slot for slot, so no window is appended to a region a pass reads.
struct Claim {
    load: u64,
    program: Arc<HybridProgram>,
    weights: Arc<Vec<u8>>,
    seats: Vec<(u32, HybridSeat)>,
    tower: Option<(u64, Vec<CpuVisionSeat>, Arc<VisionShared>)>,
}

/// **The tower load `load`'s text model reads image rows from**, while both stand: a sealed vision
/// tower whose model and workspace are not released.
pub(crate) fn paired_tower(backend: &CpuBackend, load: u64) -> Option<u64> {
    let tower = backend.residents().loads.get(&load)?.tower?;
    backend
        .residents()
        .loads
        .get(&tower)
        .is_some_and(|row| row.vision.is_some() && !row.model_released && !row.workspace_released)
        .then_some(tower)
}

/// **Whether tower seat `slot` of the tower load `tower` has rows a paired text seat began to read**
/// (ABI 38): such a region takes no further window until the text seat is cut to nothing.
pub(crate) fn tower_seat_consumed(backend: &CpuBackend, tower: u64, slot: u32) -> bool {
    backend.residents().loads.iter().any(|(load, row)| {
        row.tower == Some(tower)
            && paired_tower(backend, *load) == Some(tower)
            && row
                .hybrid_seats
                .get(slot as usize)
                .and_then(Option::as_ref)
                .is_some_and(|seat| seat.images.consumed > 0)
    })
}

/// Takes the paired tower's seats `slots` out of their row, or `BUSY` with nothing taken.
fn claim_tower(
    backend: &mut CpuBackend,
    tower: u64,
    slots: &[u32],
) -> Result<(Vec<CpuVisionSeat>, Arc<VisionShared>), CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&tower)
        .ok_or_else(|| invalid("the paired tower"))?;
    let shared = row
        .vision_store
        .as_ref()
        .map(|store| Arc::clone(store.shared()))
        .ok_or_else(|| invalid("the paired tower's pool"))?;
    if slots.iter().any(|slot| {
        row.claimed
            .get(*slot as usize)
            .is_none_or(|claimed| *claimed)
            || row
                .vision_seats
                .get(*slot as usize)
                .is_none_or(Option::is_none)
    }) {
        return Err(CpuResidentError::busy("the paired tower seat is in use"));
    }
    let mut seats = Vec::with_capacity(slots.len());
    for slot in slots {
        if let Some(seat) = row.vision_seats[*slot as usize].take() {
            seats.push(seat);
            row.claimed[*slot as usize] = true;
        }
    }
    Ok((seats, shared))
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
        .ok_or_else(|| invalid("the hybrid load"))?;
    for (index, slot) in slots.iter().enumerate() {
        if *slot as usize >= row.hybrid_seats.len() || slots[..index].contains(slot) {
            return Err(invalid(format!(
                "seat {slot} is not one of this workspace's, or is named twice in one call"
            )));
        }
        if row
            .claimed
            .get(*slot as usize)
            .is_none_or(|claimed| *claimed)
        {
            return Err(CpuResidentError::busy("the hybrid seat is in use"));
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
        .ok_or_else(|| invalid("the hybrid load"))?;
    let (Some(program), weights) = (row.hybrid.clone(), Arc::clone(&row.weights)) else {
        backend.finish_encoder_request();
        return Err(invalid("the hybrid program"));
    };
    let mut seats = Vec::with_capacity(slots.len());
    for slot in slots {
        match row
            .hybrid_seats
            .get_mut(*slot as usize)
            .and_then(Option::take)
        {
            Some(seat) => seats.push((*slot, seat)),
            None => {
                for (slot, seat) in seats {
                    row.hybrid_seats[slot as usize] = Some(seat);
                }
                backend.finish_encoder_request();
                crate::seat_lifecycle::trim_all(
                    backend,
                    load,
                    slots,
                    crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
                );
                return Err(CpuResidentError::busy("the hybrid seat is in use"));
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
        tower: None,
    };
    if let Some(tower) = paired_tower(backend, load) {
        match claim_tower(backend, tower, slots) {
            Ok((seats, shared)) => claim.tower = Some((tower, seats, shared)),
            Err(error) => {
                restore(
                    backend,
                    claim,
                    None,
                    crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
                );
                return Err(error);
            }
        }
    }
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
            // (never past what the seat holds: a word that names a later position is refused after the growth, and
            // nothing at or above the seat's own end may have moved to the tier for it)
            |(((_, seat), &(position, reach)), promise)| crate::seat_lifecycle::Growth {
                held: seat.held,
                position: position.min(seat.held),
                record: &mut seat.kv,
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
    if let Some((tower, seats, _)) = claim.tower
        && let Some(row) = backend.residents_mut().loads.get_mut(&tower)
    {
        for ((slot, _), seat) in claim.seats.iter().zip(seats) {
            row.vision_seats[*slot as usize] = Some(seat);
            row.claimed[*slot as usize] = false;
        }
    }
    let slots: Vec<u32> = claim.seats.iter().map(|(slot, _)| *slot).collect();
    if let Some(row) = backend.residents_mut().loads.get_mut(&claim.load) {
        for (slot, seat) in claim.seats {
            let index = slot as usize;
            row.held[index] = seat.held.div_ceil(PROMISE_BLOCK_POSITIONS);
            if let Some(nanoseconds) = occupancy {
                row.occupancy[index] = nanoseconds;
            }
            row.hybrid_seats[index] = Some(seat);
            row.claimed[index] = false;
        }
    }
    backend.finish_encoder_request();
    // a seat a failed word made and left empty goes back where another workspace shares the device's budget (ABI 50,
    // A12); a seat holding positions or a promise is left as it is
    crate::seat_lifecycle::trim_all(backend, claim.load, &slots, growth);
}

/// The paired tower seats a claim holds, one a claimed text seat, and the tower pool's values they
/// read (held for the pass), or `None` with no tower.
type Towers<'a> = Option<(&'a [CpuVisionSeat], &'a [f32])>;

/// **Engine work on claimed seats, a panic contained**: a panic leaves every claimed seat at
/// position zero and is answered `PANIC`.
fn guarded<T>(
    claim: &mut Claim,
    work: impl FnOnce(
        &HybridProgram,
        &[u8],
        &mut [(u32, HybridSeat)],
        Towers<'_>,
    ) -> Result<T, CpuResidentError>,
) -> Result<T, CpuResidentError> {
    let program = Arc::clone(&claim.program);
    let weights = Arc::clone(&claim.weights);
    let seats = &mut claim.seats;
    // the pool is read for the whole pass: a window's copy into another seat's range waits for it
    let pool = claim.tower.as_ref().map(|(_, _, shared)| shared.read());
    let towers = claim
        .tower
        .as_ref()
        .zip(pool.as_deref())
        .map(|((_, seats, _), pool)| (seats.as_slice(), pool.as_slice()));
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        work(&program, &weights, seats, towers)
    })) {
        Ok(answer) => answer,
        Err(_) => {
            for (_, seat) in &mut claim.seats {
                seat.forget_positions();
            }
            Err(CpuResidentError::panicked(
                "the qwen35-hybrid engine panicked; every seat it named stands at zero",
            ))
        }
    }
}

/// **Each claimed seat's image plan for the tokens it runs from its first position**, or `None`
/// for every seat of a model with no tower attached (its pads embed as themselves). A decode
/// (`decode`) is refused `speech-rows-unconsumed` while its tower seat holds rows its prompt did not
/// take. Every refusal is `INVALID` by name and moves nothing.
fn plan_images(
    program: &HybridProgram,
    seats: &[(u32, HybridSeat)],
    towers: Towers<'_>,
    calls: &[(&[u32], usize)],
    decode: bool,
) -> Result<Vec<Option<CallPlan>>, CpuResidentError> {
    let (Some((towers, _)), Some(pad)) = (towers, program.image_token) else {
        return Ok(vec![None; calls.len()]);
    };
    seats
        .iter()
        .zip(towers)
        .zip(calls)
        .map(|(((_, seat), tower), (tokens, first))| {
            let held = if *first == 0 {
                ImageCursor::default()
            } else {
                seat.images
            };
            if decode {
                tenta_schedule::image_rows::admit_step(held, tower.rows_held())
                    .map_err(|refusal| rows_refused(&refusal))?;
            }
            let windows: Vec<WindowGrid> = tower
                .windows()
                .iter()
                .map(|(w, h)| WindowGrid::of_patches(*w, *h))
                .collect();
            tenta_schedule::image_rows::plan_call(tokens, pad, *first, held, &windows)
                .map(Some)
                .map_err(|refusal| rows_refused(&refusal))
        })
        .collect()
}

/// The engine's view of one seat's plan: the rows of tower seat `index`, `width` wide, read
/// through its range of the tower's pool.
fn run_images<'a>(
    plan: Option<&'a CallPlan>,
    towers: Towers<'a>,
    index: usize,
    width: usize,
) -> Option<RunImages<'a>> {
    let (plan, (seats, pool)) = (plan?, towers?);
    Some(RunImages {
        opened: &plan.runs,
        segments: &plan.segments,
        region: seats.get(index)?.held_rows(pool, width),
        after: plan.after,
    })
}

/// Runs `runs` through the engine: refused before anything moves, or a failure after.
fn run(
    program: &HybridProgram,
    weights: &[u8],
    runs: &mut [SeatRun<'_>],
    failed: RefusalClass,
    compute: Compute,
) -> Result<(), CpuResidentError> {
    program
        .admit_runs(runs)
        .map_err(|error| invalid(error.to_string()))?;
    program
        .step_runs(
            StepOptions {
                compute,
                ..StepOptions::configured()
            },
            weights,
            runs,
        )
        .map_err(|error| moved(&error, failed))
}

fn position(value: u64) -> Result<usize, CpuResidentError> {
    usize::try_from(value).map_err(|_| invalid("a position past the address space"))
}

/// The vocabulary of a hybrid load.
fn vocabulary(row: &CpuResidentLoad) -> Result<usize, CpuResidentError> {
    row.hybrid
        .as_ref()
        .map(|program| program.widths.vocabulary)
        .ok_or_else(|| invalid("the hybrid program"))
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
    if crate::dense_words::is_dense_seat(&crate::executor::backend(), seat) {
        return crate::dense_words::step_rows(executable, seat, steps, rows, presence);
    }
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
    let mut claim = {
        let mut backend = crate::executor::backend();
        let load = hybrid_load(&backend, Some(executable), seat, GroupFunction::StepRows)?;
        let width = vocabulary(&backend.residents().loads[&load])?;
        if rows.iter().any(|row| row.len() != width) {
            return Err(invalid("a step's row is not one vocabulary wide"));
        }
        let spans: Vec<(usize, usize)> = positions
            .iter()
            .map(|first| (*first, first.saturating_add(1)))
            .collect();
        claim(&mut backend, load, &slots, &spans)?
    };
    let started = std::time::Instant::now();
    let answer = guarded(&mut claim, |program, weights, seats, towers| {
        let calls: Vec<(&[u32], usize)> = steps
            .iter()
            .zip(&positions)
            .map(|(step, first)| (std::slice::from_ref(&step.token), *first))
            .collect();
        let plans = plan_images(program, seats, towers, &calls, true)?;
        let width = program.widths.hidden;
        let mut runs: Vec<SeatRun<'_>> = seats
            .iter_mut()
            .zip(steps)
            .zip(positions.iter())
            .zip(rows.iter_mut())
            .enumerate()
            .map(|(index, ((((_, seat), step), first), row))| SeatRun {
                seat,
                tokens: std::slice::from_ref(&step.token),
                first: *first,
                logits: Some(&mut **row),
                images: run_images(plans[index].as_ref(), towers, index, width),
            })
            .collect();
        run(
            program,
            weights,
            &mut runs,
            RefusalClass::Invalid,
            // a decode token: the product the load's plan chose for the decode (`decode-activation`)
            program.decode_compute,
        )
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
    if crate::dense_words::is_dense_seat(&crate::executor::backend(), seat) {
        return crate::dense_words::prefill_rows(executable, seat, chunks, rows);
    }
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
    let mut claim = {
        let mut backend = crate::executor::backend();
        let load = hybrid_load(&backend, Some(executable), seat, GroupFunction::PrefillRows)?;
        let width = vocabulary(&backend.residents().loads[&load])?;
        if rows.iter().any(|row| row.len() != width) {
            return Err(invalid("a prefill row is not one vocabulary wide"));
        }
        let spans: Vec<(usize, usize)> = chunks
            .iter()
            .zip(&firsts)
            .map(|(chunk, first)| (*first, first.saturating_add(chunk.tokens.len())))
            .collect();
        claim(&mut backend, load, &slots, &spans)?
    };
    let started = std::time::Instant::now();
    let answer = guarded(&mut claim, |program, weights, seats, towers| {
        let calls: Vec<(&[u32], usize)> = chunks
            .iter()
            .zip(&firsts)
            .map(|(chunk, first)| (chunk.tokens, *first))
            .collect();
        let plans = plan_images(program, seats, towers, &calls, false)?;
        let width = program.widths.hidden;
        let mut destinations = rows.iter_mut();
        let mut runs = Vec::with_capacity(chunks.len());
        for (index, (((_, seat), chunk), first)) in
            seats.iter_mut().zip(chunks).zip(&firsts).enumerate()
        {
            let logits = if chunk.decides {
                Some(
                    &mut **destinations
                        .next()
                        .ok_or_else(|| invalid("a deciding chunk has no row"))?,
                )
            } else {
                None
            };
            runs.push(SeatRun {
                seat,
                tokens: chunk.tokens,
                first: *first,
                logits,
                images: run_images(plans[index].as_ref(), towers, index, width),
            });
        }
        run(
            program,
            weights,
            &mut runs,
            RefusalClass::Partial,
            // a prompt chunk: the product the load's plan chose for the prompt (a decode step and `execute` read the decode's)
            program.prompt_compute,
        )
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
    if crate::dense_words::is_dense_executable(&crate::executor::backend(), executable) {
        return crate::dense_words::execute(
            executable,
            identity,
            preconditions,
            contracts,
            inputs,
            outputs,
        );
    }
    let ([input], [output]) = (inputs, outputs) else {
        return Err(invalid(
            "a hybrid step reads one input and writes one output",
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
            .ok_or_else(|| invalid("the hybrid model"))?;
        let row = &backend.residents().loads[&load];
        if row.workspace != workspace
            || slot as usize >= row.hybrid_seats.len()
            || row.model_released
            || row.workspace_released
        {
            return Err(invalid(
                "a hybrid step names a seat the model does not hold",
            ));
        }
        let width = vocabulary(row)?;
        if !output.is_writable() || (output.length as usize) < width * 4 {
            return Err(invalid("a hybrid step's output holds no whole logits row"));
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
    let answer = guarded(&mut claim, |program, weights, seats, towers| {
        let plans = plan_images(program, seats, towers, &[(&tokens, first)], false)?;
        let width = program.widths.hidden;
        let [(_, seat)] = seats else {
            return Err(invalid("a hybrid step claims one seat"));
        };
        let mut runs = [SeatRun {
            seat,
            tokens: &tokens,
            first,
            logits: Some(&mut logits),
            images: run_images(plans[0].as_ref(), towers, 0, width),
        }];
        run(
            program,
            weights,
            &mut runs,
            RefusalClass::Invalid,
            // a decode token: the product the load's plan chose for the decode (`decode-activation`)
            program.decode_compute,
        )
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
fn home(row: &mut CpuResidentLoad, slot: u32) -> Result<&mut HybridSeat, CpuResidentError> {
    let index = slot as usize;
    if row.claimed.get(index).is_none_or(|claimed| *claimed) {
        return Err(CpuResidentError::busy("the hybrid seat is in use"));
    }
    row.hybrid_seats
        .get_mut(index)
        .and_then(Option::as_mut)
        .ok_or_else(|| CpuResidentError::busy("the hybrid seat is in use"))
}

/// **The seat words on a hybrid seat**: a release gives the seat and its promise back; a truncation
/// to zero empties the seat, one at or past what it holds changes nothing, and anything between is
/// refused by name. Answers the blocks recovered.
pub(crate) fn clear(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    function: GroupFunction,
    positions: u64,
) -> Result<u64, CpuResidentError> {
    let load = hybrid_load(backend, None, seat, function)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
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
                "a qwen35-hybrid seat nobody acquired holds no positions",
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
        held.forget_positions();
        row.promises[index] = 0;
        row.held[index] = 0;
        row.occupancy[index] = u64::MAX;
        // the promise's holds fall with it; a trim the ledger refuses leaves the seat made: the release
        // took effect and answers so
        crate::seat_lifecycle::settle(backend, load);
        let _ = crate::seat_lifecycle::trim(backend, load, index);
        return Ok(before as u64);
    }
    let holds = held.held as u64;
    if !tenta_core_types::truncation_is_exact(false, positions, holds) {
        return Err(invalid(format!(
            "a qwen35-hybrid seat folds a recurrence: seat {} holds {holds} positions and cannot be \
             cut to {positions}, only to zero or to what it holds",
            seat.slot
        )));
    }
    if positions == 0 {
        // a seat cut to nothing took no image row: its tower seat takes windows again
        held.forget_positions();
    }
    let after = held.held.div_ceil(PROMISE_BLOCK_POSITIONS);
    row.held[index] = after;
    // a seat cut to nothing gives its record back to the device's budget where another workspace shares it (A12)
    let _ = crate::seat_lifecycle::trim(backend, load, index);
    Ok(before.saturating_sub(after) as u64)
}

/// The bytes a seat of `program` parked at `positions` holds.
fn parked_bytes(program: &HybridProgram, positions: usize) -> Option<u64> {
    let w = &program.widths;
    let attention = program.attention_layers();
    let recurrent = program.layers.len() - attention;
    let cache = positions
        .checked_mul(w.kv())?
        .checked_mul(2 * 2 * attention)?;
    let state = recurrent.checked_mul((w.state_elements() + w.window_elements()) * 4)?;
    u64::try_from(cache.checked_add(state)?).ok()
}

/// A fallible copy of `source`.
fn copied<T: Copy>(source: &[T]) -> Option<Vec<T>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(source.len()).ok()?;
    copy.extend_from_slice(source);
    Some(copy)
}

/// **`park_prefix` on a hybrid seat** (ADR-0055): the whole seat at exactly `positions` into host
/// memory under the handle; `0` (a miss, nothing changed) for a seat standing elsewhere, a handle
/// already held, no room in the budget or no memory.
pub(crate) fn park(
    backend: &mut CpuBackend,
    prefix: &PrefixContextRepr,
    seat: &SeatContextRepr,
) -> Result<u32, CpuResidentError> {
    let load = hybrid_load(backend, None, seat, GroupFunction::ParkPrefix)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    let program = row
        .hybrid
        .clone()
        .ok_or_else(|| invalid("the hybrid program"))?;
    let used: u64 = row.hybrid_parked.values().map(|parked| parked.bytes).sum();
    let budget = row.hybrid_park_budget;
    let taken = row.hybrid_parked.contains_key(&prefix.handle);
    // a seat whose record went back to the device's budget holds nothing to park (A12)
    if crate::seat_lifecycle::unmade(row, seat.slot as usize) {
        return Ok(0);
    }
    let held = home(row, seat.slot)?;
    let Ok(positions) = usize::try_from(prefix.positions) else {
        return Ok(0);
    };
    let Some(bytes) = parked_bytes(&program, positions) else {
        return Ok(0);
    };
    if positions == 0
        || held.held != positions
        || taken
        || used.checked_add(bytes).is_none_or(|total| total > budget)
    {
        return Ok(0);
    }
    let Some(parked) = snapshot_of(&program, held, positions, bytes) else {
        return Ok(0);
    };
    row.hybrid_parked.insert(prefix.handle, parked);
    Ok(1)
}

/// **A copy of the seat standing at `positions`**: its first `positions` rows of keys and values, its recurrent states and windows, its rotary shift and image cursor; `None`
/// when memory for it cannot be had.
fn snapshot_of(
    program: &HybridProgram,
    held: &HybridSeat,
    positions: usize,
    bytes: u64,
) -> Option<ParkedHybridSeat> {
    // each attention layer's first `positions`, read out of the seat's blocks in position order
    let cache = |side: Side| -> Option<Vec<Vec<u16>>> {
        (0..program.attention_layers())
            .map(|layer| held.kv.copy_out(layer, side, positions).ok())
            .collect()
    };
    let whole = |layers: &[Vec<f32>]| -> Option<Vec<Vec<f32>>> {
        layers.iter().map(|layer| copied(layer)).collect()
    };
    Some(ParkedHybridSeat {
        positions,
        keys: cache(Side::Keys)?,
        values: cache(Side::Values)?,
        states: whole(&held.states)?,
        windows: whole(&held.windows)?,
        rope: held.rope.clone(),
        images: held.images,
        bytes,
    })
}

/// **Writes a copy back into an empty seat**, which then stands at its positions.
fn restore_into(held: &mut HybridSeat, parked: &ParkedHybridSeat) -> Result<(), CpuResidentError> {
    if parked.keys.len() != held.kv.pool().layers()
        || parked.states.len() != held.states.len()
        || parked.positions > held.capacity
    {
        return Err(invalid("the parked seat is not one of this workspace's"));
    }
    for (side, layers) in [(Side::Keys, &parked.keys), (Side::Values, &parked.values)] {
        for (layer, rows) in layers.iter().enumerate() {
            held.kv
                .copy_in(layer, side, rows)
                .map_err(|error| invalid(error.to_string()))?;
        }
    }
    for (to, from) in held
        .states
        .iter_mut()
        .zip(&parked.states)
        .chain(held.windows.iter_mut().zip(&parked.windows))
    {
        to.copy_from_slice(from);
    }
    held.held = parked.positions;
    held.rope = parked.rope.clone();
    held.images = parked.images;
    Ok(())
}

/// **`unpark_prefix` on a hybrid seat**: the parked seat written back into an empty seat, which
/// then stands at its positions; `0` for a handle the store does not hold. A seat that holds
/// positions is refused `BUSY`. The parked copy stays until `drop_parked_prefix`.
pub(crate) fn unpark(
    backend: &mut CpuBackend,
    prefix: &PrefixContextRepr,
    seat: &SeatContextRepr,
) -> Result<u64, CpuResidentError> {
    let load = hybrid_load(backend, None, seat, GroupFunction::UnparkPrefix)?;
    // **under a shared budget a seat with no buffers is made again only for a handle that is parked** (A12): a handle not
    // parked is a miss before any record is asked, and a record the device's budget cannot give is a miss too
    let unmade = shared_unmade(backend, load, seat.slot);
    if unmade
        && !backend.residents().loads[&load]
            .hybrid_parked
            .contains_key(&prefix.handle)
    {
        return Ok(0);
    }
    // a seat whose record went back to the device's budget is made again before the parked seat is written into it (A12)
    match crate::seat_lifecycle::remake(backend, load, seat.slot) {
        Err(refused) if unmade && refused.status() == Status::BUSY => return Ok(0),
        made => made?,
    }
    // (a growth the device's budget cannot give a seat made for this word is a miss, as its make is)
    let answer = match unpark_made(backend, load, prefix, seat) {
        Err(refused) if unmade && refused.status() == Status::BUSY => Ok(0),
        answer => answer,
    };
    // a seat made again for a miss goes back where it holds nothing (ABI 50, A12)
    crate::seat_lifecycle::trim_all(
        backend,
        load,
        &[seat.slot],
        crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
    );
    answer
}

/// **Whether seat `slot` of `load` holds no buffers a prefix word would have to make** (ABI 50, A12),
/// asking the device's budget for a record: an acquired seat whose record went back (whether or not
/// another workspace still shares the budget), or a seat nobody acquired where one does.
fn shared_unmade(backend: &CpuBackend, load: u64, slot: u32) -> bool {
    backend.residents().loads.get(&load).is_some_and(|row| {
        crate::seat_lifecycle::unmade(row, slot as usize)
            || (crate::seat_lifecycle::shares_device(row)
                && !crate::seat_lifecycle::is_made(row, slot as usize))
    })
}

/// [`unpark`] once its seat is made.
fn unpark_made(
    backend: &mut CpuBackend,
    load: u64,
    prefix: &PrefixContextRepr,
    seat: &SeatContextRepr,
) -> Result<u64, CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    let index = seat.slot as usize;
    let held = home(row, seat.slot)?;
    if held.held != 0 {
        return Err(CpuResidentError::busy(
            "a parked hybrid seat comes back only into an empty seat",
        ));
    }
    let Some(positions) = row
        .hybrid_parked
        .get(&prefix.handle)
        .map(|parked| parked.positions)
    else {
        return Ok(0);
    };
    crate::seat_lifecycle::grow_home(
        backend,
        load,
        seat.slot as usize,
        positions,
        crate::seat_lifecycle::Gives::First,
    )?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    let (Some(parked), Some(Some(held))) = (
        row.hybrid_parked.get(&prefix.handle),
        row.hybrid_seats.get_mut(index),
    ) else {
        return Err(CpuResidentError::busy("the hybrid seat is in use"));
    };
    restore_into(held, parked)?;
    row.held[index] = parked.positions.div_ceil(PROMISE_BLOCK_POSITIONS);
    Ok(parked.positions as u64)
}

/// **`drop_parked_prefix` on a hybrid workspace**: `1` when the store held the handle.
pub(crate) fn drop_parked(
    backend: &mut CpuBackend,
    prefix: &PrefixContextRepr,
    seat: &SeatContextRepr,
) -> Result<u32, CpuResidentError> {
    let load = hybrid_load(backend, None, seat, GroupFunction::DropParkedPrefix)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    Ok(u32::from(
        row.hybrid_parked.remove(&prefix.handle).is_some(),
    ))
}

/// **`set_prefix_store_budget` on a hybrid workspace**: the bytes parked seats may hold; refused
/// `BUSY` while any seat is parked, whose records the host still owns.
pub(crate) fn set_park_budget(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    bytes: u64,
) -> Result<(), CpuResidentError> {
    let load = hybrid_load(backend, None, seat, GroupFunction::SetPrefixStoreBudget)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    if !row.hybrid_parked.is_empty() {
        return Err(CpuResidentError::busy(
            "a hybrid seat is parked; its budget changes when none is",
        ));
    }
    row.hybrid_park_budget = bytes;
    Ok(())
}

/// **`attach_tower`** (ABI 38 group 36, ADR-0065 Amendment A): slot `s` of the `qwen35-hybrid` the
/// first context names takes image rows from slot `s` of the vision tower the second names; a
/// second context whose model is null detaches. Both contexts name slot zero. Refused `INVALID` by
/// name, with no effect, in this order: a context that is not this backend's (its model, workspace,
/// security, incarnation), the same model twice or two envelopes, `tower-not-a-tower`,
/// `text-without-images`, `tower-mismatch` (row width), `tower-seats`, and `attach-busy` (a text
/// seat holding positions or in use, a tower seat holding rows or in use, or a tower attached to
/// another text model); on empty seats the same pairing again is answered. A detach while a text
/// seat holds positions that took image rows is `attach-busy` too.
pub(crate) fn attach_tower(
    backend: &mut CpuBackend,
    text: &SeatContextRepr,
    tower: &SeatContextRepr,
) -> Result<(), CpuResidentError> {
    let function = GroupFunction::AttachTower;
    if text.slot != 0 || tower.slot != 0 {
        return Err(invalid("attach_tower names slot zero of both workspaces"));
    }
    let text_load = crate::encoder_runtime::seat_load(backend, text, function)?;
    if tower.model.is_null() {
        let row = &backend.residents().loads[&text_load];
        let consumed = row
            .hybrid_seats
            .iter()
            .flatten()
            .any(|seat| seat.images.consumed > 0 && seat.held > 0);
        if consumed || row.claimed.iter().any(|claimed| *claimed) {
            return Err(invalid(
                "attach-busy: a text seat holds positions that took image rows, or is in use",
            ));
        }
        if let Some(row) = backend.residents_mut().loads.get_mut(&text_load) {
            row.tower = None;
        }
        return Ok(());
    }
    if tower.security != text.security {
        return Err(invalid("attach_tower names two security envelopes"));
    }
    let tower_load = crate::encoder_runtime::seat_load(backend, tower, function)?;
    if tower_load == text_load {
        return Err(invalid(
            "attach_tower names one model as both the text model and the tower",
        ));
    }
    let loads = &backend.residents().loads;
    let (text_row, tower_row) = (&loads[&text_load], &loads[&tower_load]);
    let vision = tower_row.vision.as_ref();
    let facts = crate::hybrid_images::AttachFacts {
        is_tower: vision.is_some(),
        text_takes_images: text_row
            .hybrid
            .as_ref()
            .is_some_and(|program| program.image_token.is_some()),
        row_width: vision.map_or(0, |vision| vision.shape().output),
        hidden: text_row
            .hybrid
            .as_ref()
            .map_or(0, |program| program.widths.hidden),
        tower_seats: tower_row.policy.seats as usize,
        text_seats: text_row.policy.seats as usize,
        attached_to_this_tower: paired_tower(backend, text_load) == Some(tower_load),
        busy: text_row.claimed.iter().any(|claimed| *claimed)
            || text_row
                .hybrid_seats
                .iter()
                .flatten()
                .any(|seat| seat.held > 0)
            || tower_row.claimed.iter().any(|claimed| *claimed)
            || tower_row
                .vision_seats
                .iter()
                .flatten()
                .any(|seat| seat.rows_held() > 0)
            || loads
                .iter()
                .any(|(load, row)| *load != text_load && row.tower == Some(tower_load)),
    };
    if crate::hybrid_images::admit_attachment(&facts).map_err(invalid)? {
        let row = backend
            .residents_mut()
            .loads
            .get_mut(&text_load)
            .ok_or_else(|| invalid("the hybrid load"))?;
        for seat in row.hybrid_seats.iter_mut().flatten() {
            seat.images = ImageCursor::default();
        }
        row.tower = Some(tower_load);
    }
    Ok(())
}

/// **A prefix published for sharing** (ABI 26 group 28 on a hybrid): the seat's copy at exactly the handle's positions (a recurrent seat cannot rewind, so the state is
/// the one at those positions and only there) and the scope it was published under.
pub(crate) struct PublishedPrefix {
    parked: ParkedHybridSeat,
    tenant: u64,
    context: u64,
    scope: u32,
}

/// The seat context of a group 28 word.
fn share_seat(share: &PrefixShareRepr) -> SeatContextRepr {
    SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: share.security,
        device_incarnation: share.device_incarnation,
        model: share.model,
        workspace: share.workspace,
        slot: share.slot,
        reserved: 0,
    }
}

/// **The bytes one snapshot page holds**: a copy of a seat standing at the whole window, the most a handle can cost.
fn page_bytes(row: &CpuResidentLoad) -> Option<u64> {
    let program = row.hybrid.as_ref()?;
    parked_bytes(program, row.positions)
}

/// **`publish_prefix` on a hybrid seat**: a copy of the seat standing at exactly `positions` (a positive whole number of blocks) under the host's handle; `1` published, `0` a miss with
/// no effect (a seat standing elsewhere or holding an image row, a full store, no memory); a handle already live is refused. The copy is host memory under the host's
/// snapshot budget whatever the pool kind: under one budget (ABI 50) it is no record of `P`, as on the Apple GPU.
pub(crate) fn publish(
    backend: &mut CpuBackend,
    share: &PrefixShareRepr,
) -> Result<u32, CpuResidentError> {
    let seat = share_seat(share);
    let load = hybrid_load(backend, None, &seat, GroupFunction::PublishPrefix)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    if row.hybrid_published.contains_key(&share.handle) {
        return Err(invalid("the prefix handle is already live"));
    }
    let program = row
        .hybrid
        .clone()
        .ok_or_else(|| invalid("the hybrid program"))?;
    let Ok(positions) = usize::try_from(share.positions) else {
        return Ok(0);
    };
    let (Some(page), Some(bytes)) = (page_bytes(row), parked_bytes(&program, positions)) else {
        return Ok(0);
    };
    let pages = row.snapshot_budget.checked_div(page).unwrap_or(0);
    let index = share.slot as usize;
    // a seat nobody acquired holds nothing to publish
    if row.acquired.get(index).is_none_or(|live| !*live) {
        return Ok(0);
    }
    let full = (row.hybrid_published.len() as u64) >= pages;
    // a seat whose record went back to the device's budget holds nothing to publish (A12)
    if crate::seat_lifecycle::unmade(row, index) {
        return Ok(0);
    }
    let held = home(row, share.slot)?;
    if positions == 0
        || !positions.is_multiple_of(PROMISE_BLOCK_POSITIONS)
        || held.held != positions
        || held.images.consumed > 0
        || full
    {
        return Ok(0);
    }
    let Some(parked) = snapshot_of(&program, held, positions, bytes) else {
        return Ok(0);
    };
    row.hybrid_published.insert(
        share.handle,
        PublishedPrefix {
            parked,
            tenant: share.owner_tenant,
            context: share.owner_context,
            scope: share.scope,
        },
    );
    Ok(1)
}

/// **`attach_prefix` on a hybrid seat**: the handle's copy written into the empty seat, which then stands at its positions; the positions attached, or `0` for a handle not held, one whose
/// scope does not admit the asking request, and one published at other positions than asked (the state is the one at exactly those). A seat that holds positions is refused.
pub(crate) fn attach(
    backend: &mut CpuBackend,
    share: &PrefixShareRepr,
) -> Result<u64, CpuResidentError> {
    let seat = share_seat(share);
    let load = hybrid_load(backend, None, &seat, GroupFunction::AttachPrefix)?;
    // **under a shared budget a seat with no buffers is made only for a handle that attaches** (ABI 50, A12): a handle
    // not held, a scope that does not admit the request or other positions is a miss before any record is asked, and a
    // record the device's budget cannot give is a miss too, so the host promises and gives room back as for any miss
    let unmade = shared_unmade(backend, load, share.slot);
    if unmade {
        let row = &backend.residents().loads[&load];
        let attaches = row
            .hybrid_published
            .get(&share.handle)
            .is_some_and(|published| {
                PrefixShareRepr::scope_admits(
                    published.scope,
                    (published.tenant, published.context),
                    (share.owner_tenant, share.owner_context),
                ) && published.parked.positions as u64 == share.positions
            });
        if !attaches {
            return Ok(0);
        }
    }
    match crate::seat_lifecycle::ensure(backend, load, &[share.slot]) {
        Err(refused) if unmade && refused.status() == Status::BUSY => return Ok(0),
        made => made?,
    }
    // (a growth the device's budget cannot give a seat made for this word is a miss, as its make is)
    let answer = match attach_made(backend, load, share) {
        Err(refused) if unmade && refused.status() == Status::BUSY => Ok(0),
        answer => answer,
    };
    // a seat made for a miss goes back where it holds nothing (ABI 50, A12)
    crate::seat_lifecycle::trim_all(
        backend,
        load,
        &[share.slot],
        crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
    );
    answer
}

/// [`attach`] once its seat is made.
fn attach_made(
    backend: &mut CpuBackend,
    load: u64,
    share: &PrefixShareRepr,
) -> Result<u64, CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    let index = share.slot as usize;
    if home(row, share.slot)?.held != 0 {
        return Err(invalid(
            "a prefix attaches only to a seat that holds nothing",
        ));
    }
    let Some(published) = row.hybrid_published.get(&share.handle) else {
        return Ok(0);
    };
    if !PrefixShareRepr::scope_admits(
        published.scope,
        (published.tenant, published.context),
        (share.owner_tenant, share.owner_context),
    ) || published.parked.positions as u64 != share.positions
    {
        return Ok(0);
    }
    let positions = published.parked.positions;
    crate::seat_lifecycle::grow_home(
        backend,
        load,
        share.slot as usize,
        positions,
        crate::seat_lifecycle::Gives::First,
    )?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    let (Some(published), Some(Some(held))) = (
        row.hybrid_published.get(&share.handle),
        row.hybrid_seats.get_mut(index),
    ) else {
        return Err(CpuResidentError::busy("the hybrid seat is in use"));
    };
    restore_into(held, &published.parked)?;
    let positions = published.parked.positions;
    row.held[index] = positions.div_ceil(PROMISE_BLOCK_POSITIONS);
    Ok(positions as u64)
}

/// **`drop_prefix` on a hybrid workspace**: the handle's copy given back; `1` when it was held.
pub(crate) fn drop_published(
    backend: &mut CpuBackend,
    share: &PrefixShareRepr,
) -> Result<u32, CpuResidentError> {
    let seat = share_seat(share);
    let load = hybrid_load(backend, None, &seat, GroupFunction::DropPrefix)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    Ok(u32::from(
        row.hybrid_published.remove(&share.handle).is_some(),
    ))
}

/// **`get_prefix_holding` on a hybrid workspace**: a handle here is a host copy and holds no block of the seats' promise, so giving it back frees none; a seat's blocks are its own.
pub(crate) fn holding(
    backend: &CpuBackend,
    share: &PrefixShareRepr,
) -> Result<PrefixHoldingRepr, CpuResidentError> {
    let seat = share_seat(share);
    let load = hybrid_load(backend, None, &seat, GroupFunction::GetPrefixHolding)?;
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    Ok(PrefixHoldingRepr {
        struct_size: std::mem::size_of::<PrefixHoldingRepr>(),
        handle_freeable: 0,
        seat_freeable: row.held.get(share.slot as usize).copied().unwrap_or(0) as u64,
    })
}

/// **`set_snapshot_budget` on a hybrid workspace** (ABI 27 group 29): the host bytes the published copies may hold; `BUSY` while any is held. Needs no seat of its own.
pub(crate) fn set_snapshot_budget(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    bytes: u64,
) -> Result<(), CpuResidentError> {
    let load = hybrid_load(backend, None, seat, GroupFunction::SetSnapshotBudget)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    if !row.hybrid_published.is_empty() {
        return Err(CpuResidentError::busy(
            "a prefix is published; the snapshot budget changes when none is",
        ));
    }
    row.snapshot_budget = bytes;
    Ok(())
}

/// **`get_snapshot_store` on a hybrid workspace** (ABI 27 group 29): the page is a copy of a seat standing at the whole window, the pages the budget holds, the handles held, the prompt
/// pass as the grid, the pages in host memory. **A read that needs no seat of its own**: it asks the load, never a seat's buffers.
pub(crate) fn snapshot_store(
    backend: &CpuBackend,
    seat: &SeatContextRepr,
) -> Result<SnapshotStoreRepr, CpuResidentError> {
    let load = hybrid_load(backend, None, seat, GroupFunction::GetSnapshotStore)?;
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the hybrid load"))?;
    let page = page_bytes(row).ok_or_else(|| invalid("a hybrid page's figures overflow"))?;
    let pages = row.snapshot_budget.checked_div(page).unwrap_or(0);
    Ok(SnapshotStoreRepr {
        struct_size: std::mem::size_of::<SnapshotStoreRepr>(),
        page_bytes: page,
        pages,
        held: (row.hybrid_published.len() as u64).min(pages),
        grid_positions: crate::hybrid_engine::HYBRID_CHUNK_TOKENS as u64,
        residence: SnapshotStoreRepr::RESIDENCE_HOST,
        flags: 0,
    })
}
