//! **The persistent program road on the host** (TF-P02-140, stage 1 of the megakernel plan, 2026-12-17;
//! `kernel-forge`'s `phases` for the device side).
//!
//! Stage 2 (2026-12-19) folds every run of two or more dependent levels the program has bodies of: a recurrent
//! layer's stream norm, read products, in-projection and convolution before its delta rule, and its out-projection,
//! norm, reads and routed block after it; a run ends where a host turn follows its dispatch, and a pair's mirrored
//! out-projection hands off in the kernel as the routed block does.
//!
//! A one-row decode plan's routed block is seven launches in four dependent levels: the shared expert's gate and up
//! beside the router's partials, its down beside the route, the experts' gate and up, their down and the combine. The
//! runner folds such a run into one dispatch of [`Program::Phases`] ([`fold`]): a grid of workgroups the card holds
//! resident whole ([`resident_grid`]) that calls each launch's body over that launch's workgroups, a grid barrier where the launch carried
//! the barrier bit. Each phase reads the argument block its launch would have read, so its bits are its launch's.
//!
//! A folded dispatch carries its table in its own argument words past the first block ([`encode`]): a phase's entry
//! (its body's program index, its workgroups and flags) and its argument block. The runner writes the table into its
//! [`PhaseStore`], the tail of its argument arena, once for each distinct table (a decode step's tables are the same
//! step after step), with the bodies' code addresses in place of their indices, and names it in the first block.

use std::collections::HashMap;
use std::io;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::program::{Dispatch, KERNARG_BLOCK, Program};

/// **The targets the persistent program is known to run whole on**, a row each: the target, the vector registers a
/// SIMD holds a lane, the local memory a CU holds. The grid is sized from them and the card's own topology
/// ([`resident_grid`]); a target with no row runs its launches. gfx1201 is measured: stage 0's probe held 64
/// workgroups of 192 registers resident on the R9700's 64 CUs (`evidence/TF-P02-140/amd-qwen4-pair-flags-mirrors-20261217.md`).
const PERSISTENT_TARGETS: [(u32, u32, u32); 1] = [(120001, 1536, 64 * 1024)];
/// The driver's vector registers a lane (its `compute_pgm_rsrc1` granule, held by a test) and its waves a workgroup.
const DRIVER_VGPRS: u32 = 192;
const DRIVER_WAVES: u32 = 512 / 32;
/// Narrow slots a workgroup of the driver: eight pairs of waves.
const PAIRS: u32 = 8;
/// Flag: the body is the driver's whole workgroup.
const FLAG_WIDE: u64 = 1;
/// Flag: the phase waits for every phase before it.
const FLAG_BARRIER: u64 = 2;
/// Where a phase's first workgroup lands, in the flags' high half.
const FLAG_BASE_SHIFT: u32 = 16;
/// Flag: the phase's argument block lies in the dispatch's own words, at the offset in words the flags' second byte
/// names ([`OWN_BLOCK_SHIFT`]), not in the table.
const FLAG_OWN_BLOCK: u64 = 4;
const OWN_BLOCK_SHIFT: u32 = 8;
/// Flag: the body is one wave, called by a pair's first wave alone and counted in the record.
const FLAG_ONE_WAVE: u64 = 8;
/// Where a wide body's live pairs of waves lie in the flags (stage 2): zero every wave, else the pairs its threads
/// fill, the waves past them called with no lane on.
const LIVE_PAIRS_SHIFT: u32 = 4;
/// A narrow body's threads: a pair of waves, one of a workgroup's [`PAIRS`].
const NARROW_THREADS: u32 = DRIVER_WAVES * 32 / PAIRS;
/// Where the dispatch's own words name the runner's record ([`RECORD_LINE`] bytes at the head of its phase tables): a
/// barrier that did not meet writes its code and phase there, and every one-wave call adds one to its count.
const RECORD_WORD: usize = 16;
pub(crate) const RECORD_LINE: usize = 64;
const RECORD_CODE: usize = 0;
const RECORD_PHASE: usize = 4;
const RECORD_CALLS: usize = 8;
/// Where the dispatch's own words hold the first block of a phase whose words change call to call: past the table,
/// shape and record words.
const OWN_BLOCKS: usize = 24;
/// Where a table's entries start: past its counter's line.
const TABLE_ENTRIES: usize = 64;
/// One entry: code address, workgroups, flags.
const ENTRY_BYTES: usize = 16;
/// **The tail of a runner's argument arena its phase tables are written into.**
pub(crate) const PHASE_TABLE_BYTES: usize = 256 * 1024;
/// The driver's argument words: the table, then the phase count and the grid.
const TABLE_WORD: usize = 0;
const SHAPE_WORD: usize = 8;

/// **Every run launched, none folded** (a device test's road the folded rows are compared with): no segment of a
/// tensor group hands off in the kernel either.
#[cfg(test)]
pub(crate) static LAUNCHES_ONLY: AtomicBool = AtomicBool::new(false);
/// The persistent dispatches placed, and the tables written, since the process began (a device test's count).
#[cfg(test)]
pub(crate) static FOLDED: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static TABLES_WRITTEN: AtomicUsize = AtomicUsize::new(0);
/// The segments of a tensor group that handed off in the kernel, the persistent dispatch's last phase (a device
/// test's count).
#[cfg(test)]
pub(crate) static HANDED_OFF: AtomicUsize = AtomicUsize::new(0);
/// The one-wave phases the card ran inside persistent dispatches, counted by the driver into each runner's record
/// (a device test's count: one a handoff, never two).
#[cfg(test)]
pub(crate) static DEVICE_ONE_WAVE_CALLS: AtomicUsize = AtomicUsize::new(0);
/// One-wave phases the runners folded into persistent dispatches: the count the device's record must answer.
#[cfg(test)]
pub(crate) static FOLDED_ONE_WAVE: AtomicUsize = AtomicUsize::new(0);
/// A grid a device test folds into in place of the card's resident one (zero: the card's).
#[cfg(test)]
pub(crate) static GRID_OVERRIDE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// The grid a device test asked for, `None` for the card's own.
#[cfg(test)]
pub(crate) fn grid_override() -> Option<u32> {
    Some(GRID_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)).filter(|grid| *grid != 0)
}

/// **The body the persistent program calls for a launched program**; `None` for a program it has no body of. A body
/// of more threads than a pair of waves is the driver's whole workgroup ([`FLAG_WIDE`]), one of fewer than the
/// workgroup called with its waves past them masked ([`LIVE_PAIRS_SHIFT`]).
#[must_use]
pub(crate) const fn body(program: Program) -> Option<Program> {
    match program {
        Program::Q8GemmF16T1 => Some(Program::PhaseQ8GemmF16T1),
        Program::MoeRoutePartialsE256 => Some(Program::PhaseMoeRoutePartialsE256),
        Program::MoeRouteE256Shared => Some(Program::PhaseMoeRouteE256Shared),
        Program::Q4GemmF16ExpertsGluT1 => Some(Program::PhaseQ4GemmF16ExpertsGluT1),
        Program::Q4GemmF16ExpertsT1 => Some(Program::PhaseQ4GemmF16ExpertsT1),
        Program::ExchangeFlags => Some(Program::PhaseExchangeFlags),
        Program::StreamNorm => Some(Program::PhaseStreamNorm),
        Program::Bf16GemmF16T1 => Some(Program::PhaseBf16GemmF16T1),
        Program::ConvCausal => Some(Program::PhaseConvCausal),
        Program::PrefetchLines => Some(Program::PhasePrefetchLines),
        Program::Elementwise => Some(Program::PhaseElementwise),
        _ => None,
    }
}

/// **A body's flags of its width**: [`FLAG_WIDE`] past a pair of waves, and the live pairs where it fills less than
/// the workgroup.
const fn width_flags(called: Program) -> u64 {
    let threads = called.threads() as u32;
    if threads <= NARROW_THREADS {
        0
    } else if threads >= DRIVER_WAVES * 32 {
        FLAG_WIDE
    } else {
        FLAG_WIDE | ((threads / NARROW_THREADS) as u64) << LIVE_PAIRS_SHIFT
    }
}

/// **Whether a phase's words change call to call** (an exchange's count): its block rides in the persistent dispatch's
/// own words, so the table stays one a step runs again and again.
const fn own_words(program: Program) -> bool {
    matches!(program, Program::ExchangeFlags)
}

/// **The bytes a phase's own words take in the dispatch's first block**: none for a body that reads its table block.
fn own_bytes(dispatch: &Dispatch) -> usize {
    if !own_words(dispatch.program) {
        return 0;
    }
    dispatch
        .arguments
        .iter()
        .map(|&(offset, _)| offset + 8)
        .max()
        .unwrap_or(0)
        .next_multiple_of(8)
}

/// **Whether a program is a one-row pass's product**: the one-token forms of the products and the routed experts
/// ([`fold`] folds only a plan of one real row that holds one; a pass of up to `routed::PAIR_ROWS` rows dispatches the
/// routed experts' one-token forms too, a pair of rows a tile, and folds nothing).
const fn one_row(program: Program) -> bool {
    matches!(
        program,
        Program::Q8GemmF16T1
            | Program::Bf16GemmF16T1
            | Program::Q4GemmF16ExpertsGluT1
            | Program::Q4GemmF16ExpertsT1
    )
}

/// **Whether a body is one wave** (its launch is 32 threads): a pair's second wave never calls it, so a raise and a
/// failure record are written once.
const fn one_wave(program: Program) -> bool {
    matches!(program, Program::ExchangeFlags)
}

/// **The grid of the persistent program a card holds resident whole**: the card's CUs (`simds / simds_a_cu`) times
/// the driver's workgroups a CU holds by its waves, registers and local memory, the power of two at or below it;
/// `None` where the target has no row of [`PERSISTENT_TARGETS`] or a CU holds none. A grid the card holds whole can
/// never wait at a barrier for a workgroup that cannot start, so long as no other persistent grid shares the card
/// ([`claim`]).
#[must_use]
pub(crate) fn resident_grid(
    target: u32,
    simds: u32,
    simds_a_cu: u32,
    waves_a_simd: u32,
) -> Option<u32> {
    let &(_, registers, local) = PERSISTENT_TARGETS.iter().find(|row| row.0 == target)?;
    let waves = waves_a_simd.min(registers / DRIVER_VGPRS);
    let by_waves = simds_a_cu.checked_mul(waves)? / DRIVER_WAVES;
    let by_local = local / super::program::PHASES_GROUP_SEGMENT;
    let grid = simds
        .checked_div(simds_a_cu)?
        .checked_mul(by_waves.min(by_local))?;
    (grid > 0).then(|| 1 << grid.ilog2())
}

/// **The resident grid of a context's card** ([`resident_grid`] of its profile).
#[must_use]
pub(crate) fn card_grid(context: &crate::submit::NativeContext) -> Option<u32> {
    let profile = context.profile();
    resident_grid(
        profile.gfx_target_version,
        profile.simd_count,
        profile.simd_per_cu,
        profile.max_waves_per_simd,
    )
}

/// The queue of each card that owns the persistent road in this process: `(KFD GPU id, runner)`.
static PERSISTENT_OWNERS: std::sync::Mutex<Vec<(u32, u64)>> = std::sync::Mutex::new(Vec::new());

/// **Claims a card's persistent road for one runner** (one queue): `true` where the runner owns it, already or now.
/// Two persistent grids on one card could each hold part of the card while waiting for the rest; one queue's
/// dispatches run in its order, so a card whose road one queue owns never runs two at once.
pub(crate) fn claim(card: u32, runner: u64) -> bool {
    let mut owners = PERSISTENT_OWNERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match owners.iter().find(|(owned, _)| *owned == card) {
        Some(&(_, owner)) => owner == runner,
        None => {
            owners.push((card, runner));
            true
        }
    }
}

/// Gives a runner's claim back (its drop).
pub(crate) fn release(card: u32, runner: u64) {
    let mut owners = PERSISTENT_OWNERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    owners.retain(|owner| *owner != (card, runner));
}

/// **What a runner's record says**: `None` while no barrier failed; else the phase whose barrier did not meet. Read from
/// the record's first eight bytes.
#[must_use]
pub(crate) fn record_failure(line: [u32; 2]) -> Option<u32> {
    let [code, phase] = line;
    (code != 0).then_some(phase)
}

/// The byte offsets of the record's code, phase and one-wave calls in its line.
pub(crate) const RECORD_WORDS: (usize, usize, usize) = (RECORD_CODE, RECORD_PHASE, RECORD_CALLS);

/// **Folds every run of two or more dependent levels of launches the persistent program has bodies of** into one
/// [`Program::Phases`] dispatch (stage 1 folded the one-row routed block; stage 2 every run of its bodies: the stream's
/// norms and read products, the mixer's in- and out-projections, the convolution, the element operations and the
/// routed block); `None` where the plan holds none. Only a one-row pass's plan folds, one that holds a one-token product
/// ([`one_row`]): a pass of several rows reads tiles with no body. A run ends at a dispatch a host turn follows
/// (`turns`, each turn's dispatch), so no turn falls inside a persistent dispatch. A launch of more workgroups than one
/// sweep of the grid takes (a narrow body's [`PAIRS`] a workgroup, a wide body's one) runs launched and ends the run:
/// walked sweep after sweep a phase loses the launch's units at once (a packed prompt's convolution of 512 workgroups
/// ran 2.7 times its four launches). A run ends too where its handoffs' own words would pass the dispatch's first
/// block. With the plan, where each old dispatch landed (a host turn after a dispatch is moved with it).
///
/// `rows` is the pass's real rows, the same on every rank of a group: only a pass of one folds.
#[must_use]
pub(crate) fn fold(
    plan: &[Dispatch],
    grid: u32,
    turns: &[usize],
    rows: usize,
) -> Option<(Vec<Dispatch>, Vec<usize>)> {
    #[cfg(test)]
    if LAUNCHES_ONLY.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    // a pass of several rows runs launched, decided by its real rows and not by its programs: its products are tiles
    // with no body, or its routed experts' one-token forms a pair of rows a tile, so its runs of norms, convolutions,
    // element operations and handoffs saved less than they cost (eight clients on the pair 0.7 % behind stage 1)
    if rows != 1 || !plan.iter().any(|dispatch| one_row(dispatch.program)) {
        return None;
    }
    let fits = |dispatch: &Dispatch| {
        body(dispatch.program).is_some_and(|called| {
            let sweep = if width_flags(called) & FLAG_WIDE != 0 {
                grid
            } else {
                PAIRS * grid
            };
            dispatch.workgroups <= sweep
        })
    };
    let mut runs = Vec::new();
    let mut at = 0;
    while at < plan.len() {
        if !fits(&plan[at]) {
            at += 1;
            continue;
        }
        let start = at;
        // a run also ends where its phases' own words would pass the dispatch's first block (one a handoff)
        let mut own_at = OWN_BLOCKS;
        while at < plan.len() && fits(&plan[at]) && own_at + own_bytes(&plan[at]) <= KERNARG_BLOCK {
            own_at += own_bytes(&plan[at]);
            at += 1;
            if turns.contains(&(at - 1)) {
                break;
            }
        }
        let run = &plan[start..at];
        // a run of one level saves no launch
        if run.iter().skip(1).any(|dispatch| dispatch.barrier)
            && run.iter().all(|dispatch| dispatch.workgroups > 0)
        {
            runs.push(start..at);
        }
    }
    if runs.is_empty() {
        return None;
    }
    let mut folded = Vec::with_capacity(plan.len());
    let mut landed = Vec::with_capacity(plan.len());
    let mut next = runs.iter().peekable();
    let mut index = 0;
    while index < plan.len() {
        if let Some(run) = next.next_if(|run| run.start == index) {
            landed.extend(std::iter::repeat_n(folded.len(), run.len()));
            folded.push(encode(&plan[run.clone()], grid));
            index = run.end;
        } else {
            landed.push(folded.len());
            folded.push(plan[index].clone());
            index += 1;
        }
    }
    Some((folded, landed))
}

/// **Whether `plan`, its handoff behind it, ends in a run [`fold`] folds**: a tensor group's segment that does hands
/// off in the kernel, its raise and wait the persistent dispatch's last phase (`ExchangeFlags`' body) in place of a
/// gate between two segments. The handoff is a level of its own, so a segment ending in any body folds with it (the
/// routed block's combine; stage 2 the recurrent mixer's mirrored out-projection). `rows` is the pass's real rows.
///
/// **The protocol is the group's, never a rank's**: `grid` is the group's smallest resident grid (the flag block's,
/// [`card_grid`] of every card), so two cards of one target whose grids differ hand off the same way; `None` where a
/// card has none, and the segment is then judged as stage 1 judged it, with no sweep refused. A rank whose own grid
/// leaves the segment's tail launched runs its raise launched, `ExchangeFlags` over the same flags, and a rank whose
/// grid folds a tail the group's does not folds it with no raise: the peers raise and wait on one road.
#[must_use]
pub(crate) fn ends_in_a_fold(plan: &[Dispatch], rows: usize, grid: Option<u32>) -> bool {
    let mut handed = plan.to_vec();
    handed.push(Dispatch {
        program: Program::ExchangeFlags,
        workgroups: 1,
        barrier: true,
        arguments: Vec::new(),
    });
    fold(&handed, grid.unwrap_or(NO_SWEEP_REFUSED), &[], rows).is_some_and(|(folded, _)| {
        folded
            .last()
            .is_some_and(|last| last.program == Program::Phases)
    })
}

/// A grid no launch's workgroups pass ([`ends_in_a_fold`]'s judgement where a card of the group has no grid).
const NO_SWEEP_REFUSED: u32 = 1 << 16;

/// **One persistent dispatch of a run of launches**: its own words (the phase count and the grid), and past its first
/// block the table's entries and blocks as the driver reads them, each entry's code address the body's program index
/// until the runner resolves it ([`PhaseStore::place`]).
///
/// Phases that ran beside each other (no barrier between them) start past each other's workgroups: a narrow phase's
/// first item at the slot after the level's narrow items so far, a wide one on the workgroup after them.
///
/// **The dispatch waits for everything before it**, whatever its first phase's bit: a run whose first level ran beside
/// a launch left outside it (a sweep the grid could not take, the run before it cut at a turn or its block) holds later
/// levels that read that launch, and the grid's barriers wait for the run's own workgroups alone.
#[must_use]
pub(crate) fn encode(run: &[Dispatch], grid: u32) -> Dispatch {
    debug_assert!(grid.is_power_of_two());
    let phases = run.len();
    let blocks = TABLE_ENTRIES + phases * ENTRY_BYTES;
    // a table offset as a word of the dispatch: past its own block, the table's counter line left out
    let word = |at: usize| KERNARG_BLOCK + at - TABLE_ENTRIES;
    let mut arguments = vec![(SHAPE_WORD, phases as u64 | (u64::from(grid) << 32))];
    let mut level_items = 0u32;
    let mut own_at = OWN_BLOCKS;
    for (phase, dispatch) in run.iter().enumerate() {
        let called = body(dispatch.program).expect("a run holds bodies only");
        let width = width_flags(called);
        let wide = width & FLAG_WIDE != 0;
        if phase == 0 || dispatch.barrier {
            level_items = 0;
        }
        let base = if wide {
            level_items % grid
        } else {
            level_items % (PAIRS * grid)
        };
        let own = own_words(dispatch.program).then_some(own_at);
        let flags = width
            | (u64::from(phase > 0 && dispatch.barrier) * FLAG_BARRIER)
            | (u64::from(own.is_some()) * FLAG_OWN_BLOCK)
            | (u64::from(one_wave(dispatch.program)) * FLAG_ONE_WAVE)
            | ((own.unwrap_or(0) as u64 / 8) << OWN_BLOCK_SHIFT)
            | (u64::from(base) << FLAG_BASE_SHIFT);
        level_items += if wide { 1 } else { dispatch.workgroups };
        let entry = TABLE_ENTRIES + phase * ENTRY_BYTES;
        arguments.push((word(entry), called.index() as u64));
        arguments.push((
            word(entry + 8),
            u64::from(dispatch.workgroups) | (flags << 32),
        ));
        let block = blocks + phase * KERNARG_BLOCK;
        match own {
            Some(at) => {
                arguments.extend(
                    dispatch
                        .arguments
                        .iter()
                        .map(|&(offset, value)| (at + offset, value)),
                );
                // past its last word
                own_at += own_bytes(dispatch);
            }
            None => arguments.extend(
                dispatch
                    .arguments
                    .iter()
                    .map(|&(offset, value)| (word(block + offset), value)),
            ),
        }
    }
    assert!(
        own_at <= KERNARG_BLOCK,
        "the phases' own words pass the dispatch's block"
    );
    Dispatch {
        program: Program::Phases,
        workgroups: grid,
        barrier: true,
        arguments,
    }
}

/// **A runner's phase tables**: the tail of its argument arena, each distinct table written once and kept while the
/// arena lives (a decode step's tables repeat step after step). One a lane.
#[derive(Debug, Default)]
pub(crate) struct PhaseStore {
    used: usize,
    known: HashMap<Vec<u8>, usize>,
    /// The record's call count last read (a device test's).
    #[cfg(test)]
    calls_seen: u32,
}

impl PhaseStore {
    /// Adds the one-wave calls the record counted since the last read to [`DEVICE_ONE_WAVE_CALLS`].
    #[cfg(test)]
    pub(crate) fn count_calls(&mut self, calls: u32) {
        let new = calls.wrapping_sub(self.calls_seen);
        self.calls_seen = calls;
        DEVICE_ONE_WAVE_CALLS.fetch_add(new as usize, std::sync::atomic::Ordering::Relaxed);
    }

    /// **The dispatch the card runs for a folded one**: its table laid out with the bodies' code addresses
    /// (`code_of`), written past the record line at the head of `arena` by `write` where no equal table was, its
    /// address, shape and the record's address the first block's words; `None` where the table is new and finds no room (the store is never emptied: a plan in flight
    /// may still read any table), and the run then stays launched, the same bits.
    pub(crate) fn place(
        &mut self,
        folded: &Dispatch,
        arena: (usize, u64),
        code_of: impl Fn(usize) -> Option<u64>,
        mut write: impl FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<Option<Dispatch>> {
        let refused = |what: &str| io::Error::new(io::ErrorKind::InvalidInput, what.to_string());
        let shape = folded
            .arguments
            .iter()
            .find(|(offset, _)| *offset == SHAPE_WORD)
            .map(|(_, value)| *value)
            .ok_or_else(|| refused("a persistent dispatch names no phases"))?;
        let phases = (shape & u64::from(u32::MAX)) as usize;
        let bytes = TABLE_ENTRIES + phases * (ENTRY_BYTES + KERNARG_BLOCK);
        let mut table = vec![0u8; bytes];
        for &(offset, value) in &folded.arguments {
            if offset < KERNARG_BLOCK {
                continue;
            }
            let at = offset - KERNARG_BLOCK + TABLE_ENTRIES;
            table
                .get_mut(at..at + 8)
                .ok_or_else(|| refused("a phase's word lies past its table"))?
                .copy_from_slice(&value.to_le_bytes());
        }
        for phase in 0..phases {
            let at = TABLE_ENTRIES + phase * ENTRY_BYTES;
            let index = u64::from_le_bytes(table[at..at + 8].try_into().expect("eight bytes"));
            let code = usize::try_from(index)
                .ok()
                .and_then(&code_of)
                .ok_or_else(|| refused("a phase names no body"))?;
            table[at..at + 8].copy_from_slice(&code.to_le_bytes());
        }
        // a table is its grid's: the barrier's counter counts rounds of it
        let mut key = (shape >> 32).to_le_bytes().to_vec();
        key.extend_from_slice(&table[TABLE_ENTRIES..]);
        let at = match self.known.get(&key) {
            Some(&at) => at,
            None => {
                let size = bytes.next_multiple_of(TABLE_ENTRIES);
                if RECORD_LINE + self.used + size > PHASE_TABLE_BYTES {
                    return Ok(None);
                }
                let at = RECORD_LINE + self.used;
                // the counter starts at zero, a whole round
                write(arena.0 + at, &table)?;
                #[cfg(test)]
                TABLES_WRITTEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.used += size;
                self.known.insert(key, at);
                at
            }
        };
        // the table and its shape, then the words of the phases that read their blocks from the dispatch's own
        let mut arguments = vec![
            (TABLE_WORD, arena.1 + at as u64),
            (SHAPE_WORD, shape),
            (RECORD_WORD, arena.1),
        ];
        arguments.extend(
            folded
                .arguments
                .iter()
                .filter(|(offset, _)| (OWN_BLOCKS..KERNARG_BLOCK).contains(offset)),
        );
        Ok(Some(Dispatch {
            program: Program::Phases,
            workgroups: folded.workgroups,
            barrier: folded.barrier,
            arguments,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: u32 = 64;

    fn launch(program: Program, workgroups: u32, barrier: bool, word: u64) -> Dispatch {
        Dispatch {
            program,
            workgroups,
            barrier,
            arguments: vec![(0, word), (0x6c, word + 1)],
        }
    }

    fn routed_block() -> Vec<Dispatch> {
        vec![
            launch(Program::Q8GemmF16T1, 32, true, 10),
            launch(Program::Q8GemmF16T1, 32, false, 20),
            launch(Program::MoeRoutePartialsE256, 65, false, 30),
            launch(Program::Q8GemmF16T1, 64, true, 40),
            launch(Program::MoeRouteE256Shared, 1, false, 50),
            launch(Program::Q4GemmF16ExpertsGluT1, 64, true, 60),
            launch(Program::Q4GemmF16ExpertsT1, 512, true, 70),
        ]
    }

    #[test]
    fn the_routed_block_folds_into_one_dispatch_and_the_rest_stays() {
        let mut plan = vec![launch(Program::DeltaRuleSigmoid, 16, true, 1)];
        plan.extend(routed_block());
        plan.push(launch(Program::DeltaRuleSigmoid, 16, true, 2));
        let (folded, landed) = fold(&plan, GRID, &[], 1).expect("the block folds");
        assert_eq!(folded.len(), 3);
        assert_eq!(landed, vec![0, 1, 1, 1, 1, 1, 1, 1, 2]);
        assert_eq!(folded[1].program, Program::Phases);
        assert!(folded[1].barrier);
        // one level saves no launch and stays launched
        let beside = vec![
            launch(Program::Q8GemmF16T1, 32, true, 1),
            launch(Program::Q8GemmF16T1, 32, false, 2),
        ];
        assert!(fold(&beside, GRID, &[], 1).is_none());
    }

    /// **A pass of several rows folds nothing**: its products are tiles with no body, so its norms, convolutions and
    /// element operations run launched, as stage 1 ran them, however many levels they make. A decode pass of two
    /// requests on one card runs its routed experts' one-token forms a pair of rows a tile (the review's High 4), and
    /// its norms over sixteen padded rows of four branches: its real rows decide, not its programs.
    #[test]
    fn a_pass_of_several_rows_folds_nothing() {
        let plan = vec![
            launch(Program::StreamNorm, 8, true, 1),
            launch(Program::ConvCausal, 64, true, 2),
            launch(Program::Elementwise, 8, true, 3),
            launch(Program::Elementwise, 8, true, 4),
        ];
        assert!(fold(&plan, GRID, &[], 16).is_none());
        assert!(!ends_in_a_fold(&plan, 16, Some(GRID)));
        let two_requests = vec![
            launch(Program::StreamNorm, 64, true, 1),
            launch(Program::Q8GemmF16T16, 16, true, 2),
            launch(Program::MoeRouteE256Shared, 1, true, 3),
            launch(Program::Q4GemmF16ExpertsGluT1, 64, true, 4),
            launch(Program::Q4GemmF16ExpertsT1, 512, true, 5),
            launch(Program::StreamNorm, 64, true, 6),
            launch(Program::Elementwise, 16, true, 7),
        ];
        assert!(fold(&two_requests, GRID, &[], 2).is_none());
        assert!(!ends_in_a_fold(&two_requests, 2, Some(GRID)));
        // the same plan as one row's would fold
        assert!(fold(&two_requests, GRID, &[], 1).is_some());
        assert!(ends_in_a_fold(&two_requests, 1, Some(GRID)));
    }

    /// **A run whose first level runs beside a launch left outside it waits for that launch** (the review's High 1): on
    /// a grid of sixteen the n-gram key projection takes more narrow slots than a sweep and stays launched, the value
    /// projection beside it folds with the two norms behind them, and the key norm reads the launched key projection:
    /// the persistent dispatch carries the barrier the value projection's launch did not.
    #[test]
    fn a_run_beside_a_launch_it_reads_waits_for_it() {
        let grid = 16;
        let plan = vec![
            launch(Program::Q8GemmF16T1, PAIRS * grid + 1, true, 1),
            launch(Program::Q8GemmF16T1, 64, false, 2),
            launch(Program::StreamNorm, 4, true, 3),
            launch(Program::StreamNorm, 4, false, 4),
        ];
        let (folded, landed) = fold(&plan, grid, &[], 1).expect("folds");
        assert_eq!(
            folded.iter().map(|d| d.program).collect::<Vec<_>>(),
            vec![Program::Q8GemmF16T1, Program::Phases]
        );
        assert_eq!(landed, vec![0, 1, 1, 1]);
        assert!(
            folded[1].barrier,
            "the run waits for the launch beside its first level"
        );
    }

    /// **Two ranks of one target whose resident grids differ hand off one way** (the review's High 2): a segment
    /// ending in the routed experts' down product over 512 workgroups is judged by the group's smallest grid. A group
    /// of 64 and 32 hands it off through its signals, the rank of 64 folding the product with no raise; a group of 64
    /// hands off in the kernel; a group whose card has no grid in the kernel too, and a rank of 32 there leaves the
    /// product and its raise launched, `ExchangeFlags` over the same flags.
    #[test]
    fn a_handoffs_protocol_is_the_groups_whatever_a_ranks_grid() {
        let segment = routed_block();
        assert!(!ends_in_a_fold(&segment, 1, Some(GRID / 2)));
        let (alone, _) = fold(&segment, GRID, &[], 1).expect("folds");
        assert_eq!(alone.last().map(|d| d.program), Some(Program::Phases));
        assert!(ends_in_a_fold(&segment, 1, Some(GRID)));
        assert!(ends_in_a_fold(&segment, 1, None));
        let mut handed = segment.clone();
        handed.push(launch(Program::ExchangeFlags, 1, true, 99));
        let (full, _) = fold(&handed, GRID, &[], 1).expect("folds");
        assert_eq!(full.last().map(|d| d.program), Some(Program::Phases));
        let (half, _) = fold(&handed, GRID / 2, &[], 1).expect("folds");
        assert_eq!(
            half.iter()
                .rev()
                .take(2)
                .map(|d| d.program)
                .collect::<Vec<_>>(),
            vec![Program::ExchangeFlags, Program::Q4GemmF16ExpertsT1]
        );
    }

    /// **A run ends where its handoffs' own words would pass the dispatch's first block**: twelve handoffs between
    /// products fold into two persistent dispatches, each within its block (`encode` asserts it), every dispatch landed.
    #[test]
    fn a_run_ends_where_its_handoffs_words_would_pass_the_block() {
        let handoff = Dispatch {
            program: Program::ExchangeFlags,
            workgroups: 1,
            barrier: true,
            arguments: vec![(0, 1), (8, 2), (16, 3)],
        };
        let mut plan = Vec::new();
        for round in 0..12 {
            plan.push(launch(Program::Q8GemmF16T1, 32, true, round));
            plan.push(handoff.clone());
        }
        let (folded, landed) = fold(&plan, GRID, &[], 1).expect("folds");
        assert_eq!(
            folded.iter().map(|d| d.program).collect::<Vec<_>>(),
            vec![Program::Phases, Program::Phases]
        );
        assert_eq!(landed.len(), plan.len());
        assert_eq!(landed.iter().filter(|&&at| at == 0).count(), 15);
    }

    /// **Stage 2: a recurrent layer's runs fold whole around its delta rule**, the stream's norm and the convolution
    /// called by the whole workgroup with their live pairs, the BF16 products narrow; a run ends at a dispatch a host
    /// turn follows, and a segment ending in a body hands off in the kernel.
    #[test]
    fn a_recurrent_layers_runs_fold_around_its_delta_rule_and_end_at_a_turn() {
        let plan = vec![
            launch(Program::StreamNorm, 4, true, 1),
            launch(Program::Q8GemmF16T1, 144, true, 2),
            launch(Program::Q8GemmF16T1, 256, true, 3),
            launch(Program::Q8GemmF16T1, 384, true, 4),
            launch(Program::Bf16GemmF16T1, 5, false, 5),
            launch(Program::ConvCausal, 64, true, 6),
            launch(Program::DeltaRuleSigmoid, 32, true, 7),
            launch(Program::Q8GemmF16T1, 128, true, 8),
            launch(Program::StreamNorm, 4, true, 9),
            launch(Program::Bf16GemmF16T1, 144, true, 10),
        ];
        let (folded, landed) = fold(&plan, GRID, &[], 1).expect("folds");
        assert_eq!(
            folded.iter().map(|d| d.program).collect::<Vec<_>>(),
            vec![Program::Phases, Program::DeltaRuleSigmoid, Program::Phases]
        );
        assert_eq!(landed, vec![0, 0, 0, 0, 0, 0, 1, 2, 2, 2]);
        let flags = |dispatch: &Dispatch, phase: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(offset, _)| *offset == KERNARG_BLOCK + phase * ENTRY_BYTES + 8)
                .expect("an entry")
                .1
                >> 32
        };
        // the norm: wide, four live pairs; the convolution wide, two; a BF16 product narrow, beside the in-projection
        assert_eq!(flags(&folded[0], 0), FLAG_WIDE | (4 << LIVE_PAIRS_SHIFT));
        assert_eq!(
            flags(&folded[0], 5),
            FLAG_WIDE | FLAG_BARRIER | (2 << LIVE_PAIRS_SHIFT)
        );
        assert_eq!(flags(&folded[0], 4) & 0xff, 0);
        // a turn after the second read ends the first run there
        let (cut, _) = fold(&plan, GRID, &[2], 1).expect("folds");
        assert_eq!(
            cut.iter().map(|d| d.program).collect::<Vec<_>>(),
            vec![
                Program::Phases,
                Program::Phases,
                Program::DeltaRuleSigmoid,
                Program::Phases
            ]
        );
        // the out-projection's segment hands off in the kernel; a segment ending in a launch with no body does not
        assert!(ends_in_a_fold(&plan[6..8], 1, Some(GRID)));
        assert!(!ends_in_a_fold(&plan[..7], 1, Some(GRID)));
        // a launch past one sweep of the grid runs launched and ends the run: a prompt's convolution of 512
        // workgroups, wide, against 64
        let mut wide = plan.clone();
        wide[5].workgroups = 512;
        let (cut, _) = fold(&wide, GRID, &[], 1).expect("folds");
        assert_eq!(
            cut.iter().map(|d| d.program).collect::<Vec<_>>(),
            vec![
                Program::Phases,
                Program::ConvCausal,
                Program::DeltaRuleSigmoid,
                Program::Phases
            ]
        );
        // a narrow one up to eight a workgroup
        wide[3].workgroups = 8 * GRID + 1;
        assert_eq!(fold(&wide, GRID, &[], 1).expect("folds").0.len(), 6);
    }

    #[test]
    fn a_table_is_laid_out_as_the_driver_reads_it_and_written_once() {
        let folded = encode(&routed_block(), GRID);
        let mut store = PhaseStore::default();
        let mut writes = Vec::new();
        let code_of = |index: usize| Some(0x1000 + index as u64);
        let first = store
            .place(&folded, (4096, 0x10_0000), code_of, |at, bytes| {
                writes.push((at, bytes.to_vec()));
                Ok(())
            })
            .expect("placed")
            .expect("room");
        let again = store
            .place(&folded, (4096, 0x10_0000), code_of, |_, _| {
                panic!("written twice")
            })
            .expect("placed")
            .expect("room");
        assert_eq!(first.arguments, again.arguments);
        // the table past the record line, the record at the store's head
        assert_eq!(
            first.arguments,
            vec![
                (0, 0x10_0000 + RECORD_LINE as u64),
                (8, 7 | (u64::from(GRID) << 32)),
                (RECORD_WORD, 0x10_0000)
            ]
        );
        let (at, table) = &writes[0];
        assert_eq!(*at, 4096 + RECORD_LINE);
        assert_eq!(
            table.len(),
            TABLE_ENTRIES + 7 * (ENTRY_BYTES + KERNARG_BLOCK)
        );
        let word = |at: usize| u64::from_le_bytes(table[at..at + 8].try_into().unwrap());
        let word32 = |at: usize| u32::from_le_bytes(table[at..at + 4].try_into().unwrap());
        // the counter, then the router's entry: its body's code, one workgroup, wide, beside the down product, on the
        // workgroup past the down product's 64 items
        assert_eq!(word32(0), 0);
        let route = TABLE_ENTRIES + 4 * ENTRY_BYTES;
        assert_eq!(
            word(route),
            0x1000 + Program::PhaseMoeRouteE256Shared.index() as u64
        );
        assert_eq!(word32(route + 8), 1);
        assert_eq!(word32(route + 12), 1);
        // the partials start past the gate's and up's 64 items; the experts' down waits
        let partials = TABLE_ENTRIES + 2 * ENTRY_BYTES;
        assert_eq!(word32(partials + 12), 64 << FLAG_BASE_SHIFT);
        assert_eq!(word32(TABLE_ENTRIES + 6 * ENTRY_BYTES + 12), 2);
        // each block is its launch's
        let blocks = TABLE_ENTRIES + 7 * ENTRY_BYTES;
        assert_eq!(word(blocks + 6 * KERNARG_BLOCK), 70);
        assert_eq!(word32(blocks + 6 * KERNARG_BLOCK + 0x6c), 71);
    }

    #[test]
    fn an_exchanges_count_rides_in_the_dispatchs_own_words_and_the_table_is_written_once() {
        let step = |count: u64| {
            let mut run = routed_block();
            run.push(Dispatch {
                program: Program::ExchangeFlags,
                workgroups: 1,
                barrier: true,
                arguments: vec![(0, 0xb10c), (8, count), (16, 3 | (9 << 32))],
            });
            encode(&run, GRID)
        };
        let mut store = PhaseStore::default();
        let mut written = 0;
        let mut place = |folded: &Dispatch| {
            store
                .place(
                    folded,
                    (0, 0x10_0000),
                    |index| Some(index as u64),
                    |_, _| {
                        written += 1;
                        Ok(())
                    },
                )
                .expect("placed")
                .expect("room")
        };
        let first = place(&step(41));
        let second = place(&step(42));
        assert_eq!(written, 1, "a count of its own words writes no new table");
        let own = |dispatch: &Dispatch| -> Vec<(usize, u64)> {
            dispatch
                .arguments
                .iter()
                .copied()
                .filter(|(offset, _)| *offset >= OWN_BLOCKS)
                .collect()
        };
        assert_eq!(
            own(&first),
            vec![
                (OWN_BLOCKS, 0xb10c),
                (OWN_BLOCKS + 8, 41),
                (OWN_BLOCKS + 16, 3 | (9 << 32))
            ]
        );
        assert_eq!(own(&second)[1], (OWN_BLOCKS + 8, 42));
        // its entry: narrow, behind a barrier, its block at the dispatch's sixteenth byte
        let folded = step(41);
        let entry = folded
            .arguments
            .iter()
            .find(|(offset, _)| *offset == KERNARG_BLOCK + 7 * ENTRY_BYTES + 8)
            .expect("the exchange's entry")
            .1;
        assert_eq!(
            entry >> 32,
            FLAG_BARRIER
                | FLAG_OWN_BLOCK
                | FLAG_ONE_WAVE
                | (OWN_BLOCKS as u64 / 8) << OWN_BLOCK_SHIFT
        );
        // the exchange's launch is one wave: only a pair's first wave calls it
        assert_eq!(Program::ExchangeFlags.threads(), 32);
    }

    /// **The grid is what the card holds whole**: the R9700's 64 CUs hold one workgroup of 16 waves of 192
    /// registers each (two SIMDs of eight such waves), so 64; a 56-CU card of the same target 32 (a power of two); a
    /// target with no row none.
    #[test]
    fn the_grid_is_what_the_card_holds_resident_whole() {
        assert_eq!(resident_grid(120001, 128, 2, 16), Some(64));
        assert_eq!(resident_grid(120001, 112, 2, 16), Some(32));
        assert_eq!(resident_grid(120001, 128, 2, 4), None);
        assert_eq!(resident_grid(120000, 64, 2, 16), None);
        // one queue a card: a second runner is refused until the first gives the card back
        assert!(claim(0xdead_0001, 1));
        assert!(claim(0xdead_0001, 1));
        assert!(!claim(0xdead_0001, 2));
        release(0xdead_0001, 1);
        assert!(claim(0xdead_0001, 2));
        release(0xdead_0001, 2);
        assert_eq!(record_failure([0, 0]), None);
        assert_eq!(record_failure([1, 6]), Some(6));
    }

    /// **Each body runs under its launched form's denormal mode** and begins where the driver calls it: the body's
    /// `s_denorm_mode` is its launch's `compute_pgm_rsrc1` bits 16 to 19, and a module's code lies
    /// [`crate::emitter::CODE_PAST_DESCRIPTOR`] past its descriptor.
    #[test]
    fn each_body_is_its_launch_under_its_launchs_denormal_mode() {
        let launched = [
            Program::Q8GemmF16T1,
            Program::MoeRoutePartialsE256,
            Program::MoeRouteE256Shared,
            Program::Q4GemmF16ExpertsGluT1,
            Program::Q4GemmF16ExpertsT1,
            Program::ExchangeFlags,
            Program::StreamNorm,
            Program::Bf16GemmF16T1,
            Program::ConvCausal,
        ];
        // the driver's registers, which the resident grid is sized by
        let driver = Program::Phases
            .build(crate::emitter::Emitter::gfx1201())
            .expect("built");
        let at = driver.descriptor_offset as usize + 48;
        let rsrc1 = u32::from_le_bytes(driver.image[at..at + 4].try_into().expect("four bytes"));
        assert_eq!(((rsrc1 & 0x3f) + 1) * 8, DRIVER_VGPRS);
        for program in launched {
            let called = body(program).expect("a body");
            // a body's threads are its launch's
            assert_eq!(called.threads(), program.threads(), "{program:?}");
            let module = program
                .build(crate::emitter::Emitter::gfx1201())
                .expect("built");
            let at = module.descriptor_offset as usize + 48;
            let rsrc1 =
                u32::from_le_bytes(module.image[at..at + 4].try_into().expect("four bytes"));
            let source = called.source().expect("a source of record");
            let text = std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("asm")
                    .join(source),
            )
            .expect("the body's source");
            let mode = text
                .lines()
                .find_map(|line| line.trim().strip_prefix("s_denorm_mode "))
                .and_then(|word| u32::from_str_radix(word.trim_start_matches("0x"), 16).ok())
                .expect("the body sets its mode");
            assert_eq!(mode, (rsrc1 >> 16) & 0xf, "{program:?}");
            if program == Program::ExchangeFlags {
                assert!(
                    text.contains("one wave"),
                    "the exchange's body is called by one wave"
                );
            }
            let called = called
                .build(crate::emitter::Emitter::gfx1201())
                .expect("built");
            assert_eq!(
                called.code_offset - called.descriptor_offset,
                crate::emitter::CODE_PAST_DESCRIPTOR
            );
        }
    }
}
