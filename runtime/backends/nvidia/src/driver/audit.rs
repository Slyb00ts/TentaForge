// =============================================================================
// File: audit.rs
// Description: The memory audit (`--diagnostics nvidia-memory-audit`): every card allocation by its caller, with the
//              bytes asked and the card's free memory it really took, every growable map by the reservation's owner,
//              each module load, each recorded graph by its row count and the context's own fall (NVML, before and
//              after the context), printed as one table whose running total reaches what the process holds.
// Example: crate::driver::audit::report(card_free_now);
// =============================================================================

use std::collections::{BTreeMap, HashMap};
use std::panic::Location;
use std::sync::Mutex;

/// The bytes past which an allocation is named on its own line of the table.
const NAMED_BYTES: u64 = 16 << 20;

/// One live allocation: the bytes asked, the card's fall it made (on a card that shares the host's memory the rise of
/// the process's own card memory, `Card::audit_fall`), and its caller.
struct Live {
    bytes: u64,
    fall: u64,
    at: &'static Location<'static>,
}

#[derive(Default)]
struct Ledger {
    /// The card's total and NVML's free figure before and after this process's context, by ordinal.
    contexts: BTreeMap<u32, (u64, u64, u64)>,
    live: HashMap<u64, Live>,
    /// Each reservation's base, its bytes and its caller.
    reserves: BTreeMap<u64, (u64, &'static Location<'static>)>,
    /// The bytes mapped now, by the caller of the reservation the map lies in.
    mapped: BTreeMap<String, i64>,
    /// The module loads and the card's fall they made.
    modules: (u64, u64),
    /// The graphs recorded, by row count: how many and the card's fall they made.
    graphs: BTreeMap<u32, (u64, u64)>,
}

static LEDGER: Mutex<Option<Ledger>> = Mutex::new(None);

fn with(body: impl FnOnce(&mut Ledger)) {
    let mut guard = LEDGER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    body(guard.get_or_insert_with(Ledger::default));
}

/// Forgets everything the audit counted, for a test that measures in a process whose earlier tests held cards: called
/// while the process holds no card, so the next context, allocation, module and graph is the first the audit sees.
#[cfg(test)]
pub(crate) fn reset() {
    *LEDGER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

fn caller(at: &Location<'_>) -> String {
    let file = at.file();
    let file = file
        .find("src/")
        .map_or(file, |from| &file[from + "src/".len()..]);
    format!("{file}:{}", at.line())
}

/// The context of card `ordinal` was made: NVML's free figure `before` and `after` it, of `total`.
/// The first context of a card is the one the table counts: the host opens a card several times, each time again.
pub fn context(ordinal: u32, total: u64, before: u64, after: u64) {
    with(|ledger| {
        if ledger.contexts.contains_key(&ordinal) {
            return;
        }
        eprintln!(
            "tenta-backend-nvidia memory_audit context card={ordinal} total={total} free_before={before} free_after={after} \
             fall={}",
            before.saturating_sub(after)
        );
        ledger.contexts.insert(ordinal, (total, before, after));
    });
}

/// `bytes` were allocated at `pointer` by `at`, the card's free memory falling by `fall`.
pub fn alloc(pointer: u64, bytes: u64, fall: u64, at: &'static Location<'static>) {
    if bytes >= NAMED_BYTES {
        eprintln!(
            "tenta-backend-nvidia memory_audit alloc bytes={bytes} fall={fall} at={}",
            caller(at)
        );
    }
    with(|ledger| {
        ledger.live.insert(pointer, Live { bytes, fall, at });
    });
}

/// The allocation at `pointer` was freed.
pub fn free(pointer: u64) {
    with(|ledger| {
        ledger.live.remove(&pointer);
    });
}

/// A reservation of `bytes` at `base` was made by `at`.
pub fn reserve(base: u64, bytes: u64, at: &'static Location<'static>) {
    with(|ledger| {
        ledger.reserves.insert(base, (bytes, at));
    });
}

/// `bytes` were mapped (or, negative, unmapped) at address `at`.
pub fn mapped(at: u64, bytes: i64) {
    with(|ledger| {
        let owner = ledger
            .reserves
            .range(..=at)
            .next_back()
            .filter(|(base, (length, _))| at < **base + *length)
            .map_or_else(|| "unknown".to_owned(), |(_, (_, by))| caller(by));
        *ledger.mapped.entry(owner).or_insert(0) += bytes;
    });
}

/// A module was loaded, the card's free memory falling by `fall`.
pub fn module(fall: u64) {
    with(|ledger| {
        ledger.modules.0 += 1;
        ledger.modules.1 += fall;
    });
}

/// A graph of `rows` rows was recorded, the card's free memory falling by `fall`.
pub fn graph(rows: u32, fall: u64) {
    with(|ledger| {
        let entry = ledger.graphs.entry(rows).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += fall;
    });
}

/// **What the audit counts now**: the card's fall of every live allocation by its caller (`file:line`), the bytes
/// mapped by the caller of each reservation, and the falls of the module loads and the recorded graphs.
#[derive(Clone, Debug, Default)]
pub struct Sums {
    pub allocations: BTreeMap<String, u64>,
    /// How many live allocations each caller holds.
    pub allocation_counts: BTreeMap<String, u64>,
    /// The callers of live allocations whose fall read zero for bytes asked: a reading that failed, or memory the card
    /// did not take when asked.
    pub unmeasured: Vec<String>,
    pub mapped: BTreeMap<String, u64>,
    pub modules: u64,
    pub graphs: u64,
    /// The graphs recorded by row count: how many and the card's fall they made.
    pub graphs_by_rows: BTreeMap<u32, (u64, u64)>,
}

impl Sums {
    /// Every byte the audit counts.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.allocations.values().sum::<u64>()
            + self.mapped.values().sum::<u64>()
            + self.modules
            + self.graphs
    }
}

/// The audit's counts now ([`Sums`]).
#[must_use]
pub fn sums() -> Sums {
    let mut sums = Sums::default();
    with(|ledger| {
        for live in ledger.live.values() {
            *sums.allocations.entry(caller(live.at)).or_insert(0) += live.fall;
            *sums.allocation_counts.entry(caller(live.at)).or_insert(0) += 1;
            if live.fall == 0 && live.bytes > 0 {
                sums.unmeasured
                    .push(format!("{} ({} bytes)", caller(live.at), live.bytes));
            }
        }
        for (owner, bytes) in &ledger.mapped {
            sums.mapped
                .insert(owner.clone(), u64::try_from(*bytes).unwrap_or(0));
        }
        sums.modules = ledger.modules.1;
        sums.graphs = ledger.graphs.values().map(|(_, fall)| fall).sum();
        sums.graphs_by_rows = ledger.graphs.clone();
    });
    sums
}

/// **Prints the table**, its running total against what the process holds of the card now: the context's NVML free
/// figure before it, less `free_now` (the card's free memory now).
pub fn report(free_now: u64) {
    with(|ledger| {
        let mut out = String::from("tenta-backend-nvidia memory_audit report\n");
        let mut total: u64 = 0;
        let mut line = |what: &str, bytes: u64, detail: String| {
            total += bytes;
            out.push_str(&format!("  {bytes:>15} {total:>15}  {what} {detail}\n"));
        };
        let held = ledger
            .contexts
            .values()
            .next()
            .map(|(_, before, _)| before.saturating_sub(free_now));
        for (ordinal, (_, before, after)) in &ledger.contexts {
            line(
                "context",
                before.saturating_sub(*after),
                format!("card={ordinal}"),
            );
        }
        let mut by: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
        for live in ledger.live.values() {
            let entry = by.entry(caller(live.at)).or_insert((0, 0, 0));
            entry.0 += live.bytes;
            entry.1 += live.fall;
            entry.2 += 1;
        }
        let mut named: Vec<(String, (u64, u64, u64))> = by.into_iter().collect();
        named.sort_by_key(|a| std::cmp::Reverse(a.1.1));
        let (mut rest, mut rest_bytes, mut rest_count) = (0, 0, 0);
        for (at, (bytes, fall, count)) in named {
            if fall.max(bytes) >= NAMED_BYTES {
                line(
                    "alloc",
                    fall,
                    format!("asked={bytes} count={count} at={at}"),
                );
            } else {
                rest += fall;
                rest_bytes += bytes;
                rest_count += count;
            }
        }
        line(
            "alloc",
            rest,
            format!("asked={rest_bytes} count={rest_count} at=every-caller-under-16MiB"),
        );
        for (owner, bytes) in &ledger.mapped {
            line(
                "mapped",
                u64::try_from(*bytes).unwrap_or(0),
                format!("reserved-at={owner}"),
            );
        }
        line(
            "modules",
            ledger.modules.1,
            format!("loads={}", ledger.modules.0),
        );
        for (rows, (count, fall)) in &ledger.graphs {
            line("graphs", *fall, format!("rows={rows} count={count}"));
        }
        if let Some(held) = held {
            let unnamed = i128::from(held) - i128::from(total);
            out.push_str(&format!(
                "  {:>15} {held:>15}  held (NVML free before the context less the card's free now)\n  {unnamed:>15} \
                 {held:>15}  unnamed (held less the running total)\n",
                ""
            ));
        }
        eprint!("{out}");
    });
}
