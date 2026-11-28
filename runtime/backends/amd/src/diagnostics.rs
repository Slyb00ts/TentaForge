// =============================================================================
// File: diagnostics.rs
// Description: The backend's diagnostic instruments a host turns on by name (`tenta serve --diagnostics round-clock,dispatch-timing`), before the backend opens a card: the round clock and the per-dispatch timing. Diagnostic only: neither changes an answer, and the dispatch timing serializes every timed plan.
// Example: tenta_backend_amd::diagnostics::round_clock();
// =============================================================================

use std::sync::atomic::{AtomicBool, Ordering};

/// Set by [`dispatch_timing`].
pub(crate) static DISPATCH_TIMING: AtomicBool = AtomicBool::new(false);

/// **Turns on the round clock** (`kernels::round_clock`): named host instants of every word,
/// doorbell and wait, printed in blocks on stderr as `tenta round_clock ...` lines.
pub fn round_clock() {
    crate::kernels::round_clock::ASKED.store(true, Ordering::Relaxed);
}

/// **Turns on the per-dispatch timing** of the engines made after it: each timed plan is submitted
/// a dispatch at a time and every program's submit-to-completion time is summed under its name.
pub fn dispatch_timing() {
    DISPATCH_TIMING.store(true, Ordering::Relaxed);
}

/// Whether [`dispatch_timing`] was asked.
pub(crate) fn dispatch_timing_on() -> bool {
    DISPATCH_TIMING.load(Ordering::Relaxed)
}

static GPU_STAMPS: AtomicBool = AtomicBool::new(false);
static TIMING_GRID: AtomicBool = AtomicBool::new(false);
/// The first harvest a timeline prints, plus one; zero for none.
static GPU_TIMELINE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **Turns on the device stamps** of the runners made after it (`kernels::stamp`, TF-P02-095 S16):
/// a stamp before every dispatch that waits, so a pass is priced program by program on the device's
/// own clock, reported as `tenta gpu_stamp ...` lines. Diagnostic: the stamps cost time.
pub fn gpu_stamps() {
    GPU_STAMPS.store(true, Ordering::Relaxed);
}

/// Whether [`gpu_stamps`] was asked.
pub(crate) fn gpu_stamps_on() -> bool {
    GPU_STAMPS.load(Ordering::Relaxed)
}

/// **Labels the device stamps and the per-dispatch timing by program and grid**, not by program
/// alone.
pub fn timing_grid() {
    TIMING_GRID.store(true, Ordering::Relaxed);
}

/// Whether [`timing_grid`] was asked.
pub(crate) fn timing_grid_on() -> bool {
    TIMING_GRID.load(Ordering::Relaxed)
}

/// **Prints every stamp of a few harvests in order from harvest `first`** (TF-P02-095 S22): the
/// device's own sequence of intervals, beside [`gpu_stamps`].
pub fn gpu_timeline(first: u64) {
    GPU_TIMELINE.store(first.saturating_add(1), Ordering::Relaxed);
}

/// The first harvest [`gpu_timeline`] names, if it was asked.
pub(crate) fn gpu_timeline_from() -> Option<u64> {
    match GPU_TIMELINE.load(Ordering::Relaxed) {
        0 => None,
        first => Some(first - 1),
    }
}

static SPECULATIVE_ACCEPTANCE: AtomicBool = AtomicBool::new(false);

/// **Turns on the acceptance diagnostic of judged rows** (`--diagnostics spec-accept`, ABI 46):
/// every row a drafted proposal is judged on adds `tenta_device::plugin::repr::speculative_acceptance`
/// to running means, printed every 256 rows as a `tenta spec_accept ...` line.
pub fn speculative_acceptance() {
    SPECULATIVE_ACCEPTANCE.store(true, Ordering::Relaxed);
}

/// Whether [`speculative_acceptance`] was asked.
pub(crate) fn speculative_acceptance_on() -> bool {
    SPECULATIVE_ACCEPTANCE.load(Ordering::Relaxed)
}

/// The running sums of the acceptance diagnostic: rows, rejection, equality, outside.
static ACCEPTANCE_SUMS: std::sync::Mutex<(u64, f64, f64, f64)> =
    std::sync::Mutex::new((0, 0.0, 0.0, 0.0));

/// Judged rows whose proposal was a point mass, and drafted proposals answered with their
/// candidates or as point masses.
static POINT_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static POINT_DRAFTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DRAWN_DRAFTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **Counts a drafted proposal** answered with its candidates (`drawn`) or as a point mass.
pub(crate) fn note_draft(drawn: bool) {
    if speculative_acceptance_on() {
        if drawn { &DRAWN_DRAFTS } else { &POINT_DRAFTS }.fetch_add(1, Ordering::Relaxed);
    }
}

/// **The score factors the acceptance diagnostic prices a drawn proposal under**: powers of two from
/// `2^-7` to `2^2`, so a drafter whose scores are logits times a constant shows where its
/// distribution is calibrated (`tenta_device::plugin::repr::speculative_acceptance_scaled`).
pub(crate) const ACCEPTANCE_FACTORS: [f32; 10] = [
    0.0078125, 0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0,
];

/// The running sums of the scaled acceptances of drawn (not point) proposals: rows, a sum a factor.
static SCALED_SUMS: std::sync::Mutex<(u64, [f64; ACCEPTANCE_FACTORS.len()])> =
    std::sync::Mutex::new((0, [0.0; ACCEPTANCE_FACTORS.len()]));

/// **Adds one drawn proposal's scaled acceptances** ([`ACCEPTANCE_FACTORS`]) and prints their means
/// every 256 such rows as a `tenta spec_accept_scaled ...` line.
pub(crate) fn note_scaled_acceptance(scaled: &[f64]) {
    let Ok(mut sums) = SCALED_SUMS.lock() else {
        return;
    };
    sums.0 += 1;
    for (sum, value) in sums.1.iter_mut().zip(scaled) {
        *sum += value;
    }
    if sums.0.is_multiple_of(256) {
        let rows = sums.0 as f64;
        let means: Vec<String> = ACCEPTANCE_FACTORS
            .iter()
            .zip(&sums.1)
            .map(|(factor, sum)| format!("x{factor}={:.4}", sum / rows))
            .collect();
        eprintln!(
            "tenta spec_accept_scaled rows={} {}",
            sums.0,
            means.join(" ")
        );
    }
}

/// **Adds one judged row's acceptances** and prints the means every 256 rows.
pub(crate) fn note_acceptance(rejection: f64, equality: f64, outside: f64, point: bool) {
    if point {
        POINT_ROWS.fetch_add(1, Ordering::Relaxed);
    }
    let Ok(mut sums) = ACCEPTANCE_SUMS.lock() else {
        return;
    };
    sums.0 += 1;
    sums.1 += rejection;
    sums.2 += equality;
    sums.3 += outside;
    if sums.0.is_multiple_of(256) {
        let rows = sums.0 as f64;
        eprintln!(
            "tenta spec_accept rows={} rejection16={:.4} equality_argmax={:.4} target_mass_off_candidates={:.4} \
             point_rows={} drafts_drawn={} drafts_point={}",
            sums.0,
            sums.1 / rows,
            sums.2 / rows,
            sums.3 / rows,
            POINT_ROWS.load(Ordering::Relaxed),
            DRAWN_DRAFTS.load(Ordering::Relaxed),
            POINT_DRAFTS.load(Ordering::Relaxed)
        );
    }
}

/// The print-only instruments switched on by name, one flag each.
#[derive(Clone, Copy)]
pub(crate) enum Instrument {
    /// `tp-trace`: a line a tensor-parallel pass and verify round, its segments and times.
    TpTrace,
    /// `tp-segments`: every pass times its segments on a host gate both cards share.
    TpSegments,
    /// `tp-census`: the census of a pair pass's dispatches.
    TpCensus,
    /// `plan-dump`: every pair plan printed.
    PlanDump,
    /// `pass-histogram`: passes and MXFP4 product programs counted and printed.
    PassHistogram,
    /// `logit-margin`: the two largest logits of a step and their gap.
    LogitMargin,
    /// `staging-timing`: the weight tiers' staging timed.
    StagingTiming,
    /// `seat-trace`: a line for every prompt chunk that starts a sequence, every draft and every
    /// verify of the mixed engine, naming each seat's blocks on the card and in host memory and
    /// what the drafter holds of it.
    SeatTrace,
}

static INSTRUMENTS: [AtomicBool; 8] = [const { AtomicBool::new(false) }; 8];

fn ask(instrument: Instrument) {
    INSTRUMENTS[instrument as usize].store(true, Ordering::Relaxed);
}

/// Whether `instrument` was asked for.
pub(crate) fn on(instrument: Instrument) -> bool {
    INSTRUMENTS[instrument as usize].load(Ordering::Relaxed)
}

/// **Turns on the seat trace** (`--diagnostics seat-trace`): a `tenta seat_trace ...` line for every
/// prompt chunk that starts a sequence, every draft pass and every verify pass of the mixed engine,
/// each seat's blocks on the card and in host memory, and the drafter's context, ring and window of
/// it; and a `tenta-backend-amd pool_ledger ...` line at every `retire_seat`, `release_seat`,
/// truncation to nothing and `spill_seat` ([`pool_ledger_line`]). Diagnostic: it changes no answer.
pub fn seat_trace() {
    ask(Instrument::SeatTrace);
}

/// **One reading of a seat and its pool's ledger** (the pool ledger lines of [`seat_trace`]): the
/// seat's blocks, whether it holds a state record and the records backed, read on the model's first
/// mixed card (every rank of a tensor group holds the same seats' blocks and records), and the pool
/// accounts' mapped and promised bytes and the cards' mapped bytes over every pool account, summed
/// over the model's mixed cards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LedgerReading {
    pub(crate) blocks: usize,
    pub(crate) holds_state_record: bool,
    pub(crate) records_backed: usize,
    pub(crate) account_backed: u64,
    pub(crate) account_pending: u64,
    pub(crate) card_backed: u64,
}

/// **The `pool_ledger` line of one word**, `None` unless [`seat_trace`] was asked: a
/// `tenta-backend-amd pool_ledger ...` line (named apart from the seat trace's own lines) at every
/// `retire_seat`, `release_seat`, truncation to nothing and `spill_seat` of a mixed engine's seat
/// under the one byte budget, naming the blocks it held, its recurrent-state record, and the pool
/// account's backed and pending bytes and the card's backed bytes read just before and just after
/// the word. `state_record` is `none` where the seat held no record before the word, `returned`
/// where the records backed fell across it, `kept-spare` where the record left the seat and stayed
/// backed, and `kept` where the seat still holds it.
pub(crate) fn pool_ledger_line(
    word: &str,
    seat: u32,
    answer: &str,
    before: &LedgerReading,
    after: &LedgerReading,
) -> Option<String> {
    if !pool_ledger_on() {
        return None;
    }
    let state_record = if !before.holds_state_record {
        "none"
    } else if after.records_backed < before.records_backed {
        "returned"
    } else if after.holds_state_record {
        "kept"
    } else {
        "kept-spare"
    };
    Some(format!(
        "tenta-backend-amd pool_ledger word={word} seat={seat} answer={answer} blocks={} \
         blocks_after={} state_record={state_record} records_backed_before={} \
         records_backed_after={} account_backed_before={} account_backed_after={} \
         account_pending_before={} account_pending_after={} card_backed_before={} \
         card_backed_after={} diagnostic=true",
        before.blocks,
        after.blocks,
        before.records_backed,
        after.records_backed,
        before.account_backed,
        after.account_backed,
        before.account_pending,
        after.account_pending,
        before.card_backed,
        after.card_backed,
    ))
}

/// Whether the pool ledger lines are printed: they ride on [`seat_trace`].
pub(crate) fn pool_ledger_on() -> bool {
    on(Instrument::SeatTrace)
}

/// **Turns on the tensor-parallel trace** (`--diagnostics tp-trace`): a `tp-trace` line a pass and
/// a `tp-round` line a verify round, with their dispatches and times.
pub fn tp_trace() {
    ask(Instrument::TpTrace);
}

/// **Times every tensor-parallel pass's segments** (`--diagnostics tp-segments`): the first segment
/// waits on a host gate of this card's own, so each segment's end is a host time both cards share.
/// The answers are the ordinary ones; the pass is slower.
pub fn tp_segments() {
    ask(Instrument::TpSegments);
}

/// **Counts a pair pass's dispatches by program** (`--diagnostics tp-census`); a census pass
/// chains no greedy step.
pub fn tp_census() {
    ask(Instrument::TpCensus);
}

/// **Prints every pair plan** (`--diagnostics plan-dump`).
pub fn plan_dump() {
    ask(Instrument::PlanDump);
}

/// **Counts passes by kind and width and the MXFP4 products by program** (`--diagnostics
/// pass-histogram`), printed every 200 passes.
pub fn pass_histogram() {
    ask(Instrument::PassHistogram);
}

/// **Prints the two largest logits of a step and the gap between them** (`--diagnostics
/// logit-margin`); a verify pass then keeps its row copies in the pass.
pub fn logit_margin() {
    ask(Instrument::LogitMargin);
}

/// **Times the weight tiers' staging** (`--diagnostics staging-timing`).
pub fn staging_timing() {
    ask(Instrument::StagingTiming);
}

/// **Runs a one-card load as `ranks` rank engines on that card** (`--diagnostics tp-emulate=N`,
/// ADR-0049 slice S24-E): emulation, bug-finding only, no speed claims.
///
/// # Errors
///
/// A rank count outside 2 to the largest group.
pub fn tp_emulate(ranks: usize) -> Result<(), String> {
    crate::kernels::group::Emulation::ask_ranks(ranks).map_err(|error| error.to_string())
}

/// **Forces the slots of the rank pairs `links` names through host memory** (`--diagnostics
/// tp-host-links=a-b[+c-d]`): emulation, bug-finding only.
///
/// # Errors
///
/// A link that is not two distinct ranks of a group.
pub fn tp_host_links(links: &str) -> Result<(), String> {
    crate::kernels::group::Emulation::ask_host_links(links).map_err(|error| error.to_string())
}

/// **Fails rank `rank`'s `frame`-th tensor-parallel step** (`--diagnostics tp-fault=rank:frame`),
/// honoured only beside `tp-emulate` or `tp-host-links`.
///
/// # Errors
///
/// Anything but `rank:frame`.
pub fn tp_fault(fault: &str) -> Result<(), String> {
    crate::kernels::group::Emulation::ask_fault(fault).map_err(|error| error.to_string())
}

/// The rank engines `tp-emulate` asked a one-card load to run as, if it was asked.
#[must_use]
pub fn tp_emulated_ranks() -> Option<usize> {
    crate::kernels::group::Emulation::asked().ranks
}

static MEMORY_TRACE: AtomicBool = AtomicBool::new(false);
/// Bytes asked a card so far, by the card's KFD id: `(gpu id, bytes)`.
static MEMORY_TRACED: std::sync::Mutex<Vec<(u32, u64)>> = std::sync::Mutex::new(Vec::new());

/// **Turns on the allocation trace** (`--diagnostics memory-trace`): every device or host allocation
/// this backend asks KFD for is printed on stderr with its card, kind, bytes, the card's running
/// total and where it was asked (`tenta memory_trace card=.. kind=.. bytes=.. total=.. at=file:line`),
/// so a holding past what placement answered can be named part by part. Diagnostic: it changes no
/// allocation.
pub fn memory_trace() {
    MEMORY_TRACE.store(true, Ordering::Relaxed);
}

/// Whether [`memory_trace`] was asked.
pub(crate) fn memory_trace_on() -> bool {
    MEMORY_TRACE.load(Ordering::Relaxed)
}

/// One traced allocation ([`memory_trace`]).
pub(crate) fn trace_allocation(
    card: u32,
    bytes: u64,
    kind: crate::memory::MemoryKind,
    at: &std::panic::Location<'_>,
) {
    let total = MEMORY_TRACED.lock().map_or(0, |mut traced| {
        let index = traced
            .iter()
            .position(|(known, _)| *known == card)
            .unwrap_or_else(|| {
                traced.push((card, 0));
                traced.len() - 1
            });
        traced[index].1 = traced[index].1.saturating_add(bytes);
        traced[index].1
    });
    eprintln!(
        "tenta memory_trace card={card} kind={kind:?} bytes={bytes} total={total} at={}:{} \
         diagnostic=true",
        at.file(),
        at.line()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool ledger lines are no default output: with the seat trace unasked, no word writes
    /// one.
    #[test]
    fn the_pool_ledger_line_is_off_by_default() {
        let reading = LedgerReading {
            blocks: 3,
            holds_state_record: true,
            records_backed: 2,
            ..LedgerReading::default()
        };
        assert!(!pool_ledger_on());
        assert_eq!(
            pool_ledger_line("retire_seat", 1, "ok", &reading, &reading),
            None
        );
    }
}
