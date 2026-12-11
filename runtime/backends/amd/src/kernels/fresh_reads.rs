//! **A plan dispatch's read and write ranges, derived instead of stated** (TF-P02-140 lever B,
//! `evidence/TF-P02-140/amd-acquire-skip-design-20261210.md`).
//!
//! Which packets acquire is [`super::fences`]' proof: a dispatch skips its agent-scope acquire only where it reads no
//! range a dispatch read and then wrote since the last acquire. Gemma 4's and Whisper's chains state their ranges by
//! hand; the engines that submit through [`super::qwen::DispatchRunner`] have them derived here, so the same proof runs
//! over every plan they submit:
//!
//! - **which argument words** reach a program's reads, writes, scalar reads and atomics is derived from its source of
//!   record by `kernel-forge access-table` ([`super::access_table`]) and compared by `kernel-forge --check`; a program
//!   the table does not list, or one with an address no argument word reaches, states nothing;
//! - **which range** a word reaches is the whole allocation its value lies in ([`register_region`], from the one
//!   placement every device buffer goes through, forgotten at its retirement). An address word is a 64-bit word, at
//!   any four-byte offset, whose two dwords both reach an address; a word one of whose dwords alone reaches one is a
//!   count or a stride, and a value in no allocation is no address. An atomic is a read and a write, a scalar read a
//!   read;
//! - **a word whose address also carries a value read from memory** (an index, a row table's delta, a block table's
//!   entry; the table's `indexed`) reaches the whole arena its value lies in ([`register_arena`]: a pool's slots or
//!   extents, or a split arena's card and host pieces, each its own allocation), so a folded seat's row or a block table's extent is
//!   a range of the access whichever piece the word itself names.
//!
//! What the derivation assumes, beside the table: an address formed from an argument word and an index stays inside
//! the word's arena where it lies in one, and inside its allocation elsewhere (a row table's delta moves an activation
//! row inside its own buffer), and every device address a plan names lies in an allocation of this process.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use super::access_table::ACCESS_TABLES;
use super::fences::Access;
use super::program::{Dispatch, KERNARG_BLOCK, Program};

/// **What one program does with its argument words** (bit `n` is the dword at byte `4n` of the argument block): the
/// words that reach the addresses of its vector reads, writes, scalar reads and atomics, and whether some address
/// comes from no argument word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Roles {
    pub reads: u64,
    pub writes: u64,
    pub scalar_reads: u64,
    pub atomics: u64,
    /// The words whose address also carries a value read from memory.
    pub indexed: u64,
    pub untracked: bool,
}

/// Every allocation of the process: its address and its end.
static REGIONS: RwLock<BTreeMap<u64, u64>> = RwLock::new(BTreeMap::new());
/// **Every arena of the process**: a reserved range whose pieces are placed and retired one at a time (a pool's slots
/// or extents), its address and its end.
static ARENAS: RwLock<BTreeMap<u64, u64>> = RwLock::new(BTreeMap::new());
/// Counts the registry's changes, so a thread's cache of the allocations it looked up knows when it is old.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// **An allocation the card can address** (`memory::place`, once its GPU map succeeded).
pub(crate) fn register_region(address: u64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    REGIONS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(address, address.saturating_add(bytes));
    GENERATION.fetch_add(1, Ordering::Release);
}

/// **An arena reserved** (`memory::SlotArena`: a pool's state records or key/value extents, each slot its own
/// allocation; `memory::SplitArena`: a card piece and a host piece): an indexed word whose value lies in it reaches all of it.
pub(crate) fn register_arena(address: u64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    ARENAS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(address, address.saturating_add(bytes));
    GENERATION.fetch_add(1, Ordering::Release);
}

/// **An arena released**: its range may be reserved again.
pub(crate) fn forget_arena(address: u64) {
    ARENAS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&address);
    GENERATION.fetch_add(1, Ordering::Release);
}

/// **An allocation retired**: its address may be placed again.
pub(crate) fn forget_region(address: u64) {
    REGIONS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&address);
    GENERATION.fetch_add(1, Ordering::Release);
}

/// **The address words of a program**: each 64-bit word whose two dwords both reach an address (a pointer's low and
/// high halves), with whether it is read, whether it is written and whether either address is indexed. A word
/// reaching an address with one of its dwords only is a count or a stride, never a pointer.
#[derive(Clone, Debug, Default)]
pub(crate) struct Words {
    /// `(byte offset, read, written, indexed)`.
    words: Vec<(usize, bool, bool, bool)>,
}

impl Words {
    fn of(roles: Roles) -> Self {
        let read = roles.reads | roles.scalar_reads | roles.atomics;
        let written = roles.writes | roles.atomics;
        let both = |mask: u64, dword: usize| mask >> dword & 3 == 3;
        let any = read | written;
        let words = (0..KERNARG_BLOCK / 4 - 1)
            .filter(|dword| both(any, *dword))
            .map(|dword| {
                (
                    dword * 4,
                    both(read, dword),
                    both(written, dword),
                    roles.indexed >> dword & 3 != 0,
                )
            })
            .collect();
        Self { words }
    }
}

/// The roles of `program`'s words, where `kernel-forge` derives them.
#[cfg(test)]
pub(crate) fn roles_of(program: Program) -> Option<Roles> {
    by_program()[program.index()]
        .as_ref()
        .map(|(roles, _)| *roles)
}

fn by_program() -> &'static [Option<(Roles, Words)>] {
    static BY_PROGRAM: OnceLock<Vec<Option<(Roles, Words)>>> = OnceLock::new();
    BY_PROGRAM.get_or_init(|| {
        let mut tables = vec![None; Program::ALL.len()];
        for program in Program::ALL {
            if let Some(source) = program.source() {
                tables[program.index()] = ACCESS_TABLES
                    .iter()
                    .find(|(name, _)| *name == source)
                    .filter(|(_, roles)| !roles.untracked)
                    .map(|(_, roles)| (*roles, Words::of(*roles)));
            }
        }
        tables
    })
}

/// A hasher for addresses: one multiply, as the cache below hashes a few thousand of them a plan.
#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = (value ^ value >> 29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// A value's allocation and its arena, where it lies in one.
type Found =
    HashMap<u64, (Option<Range<u64>>, Option<Range<u64>>), BuildHasherDefault<AddressHasher>>;

thread_local! {
    /// The allocations this thread looked up, as of the registry's generation.
    static FOUND: RefCell<(u64, Found)> = RefCell::new((u64::MAX, Found::default()));
}

/// **The ranges every dispatch of `plan` reads and writes** into `stated`, `None` for one that states nothing. The
/// entries `stated` held are written over, so a runner that keeps it allocates nothing once warm.
pub(crate) fn derive_accesses(plan: &[Dispatch], stated: &mut Vec<Option<Access>>) {
    let generation = GENERATION.load(Ordering::Acquire);
    let regions = REGIONS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let arenas = ARENAS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        if found.0 != generation {
            *found = (generation, Found::default());
        }
        accesses_over(plan, (&regions, &arenas), &mut found.1, stated, |program| {
            by_program()[program.index()]
                .as_ref()
                .map(|(_, words)| words)
        });
    });
}

fn accesses_over<'w>(
    plan: &[Dispatch],
    (regions, arenas): (&BTreeMap<u64, u64>, &BTreeMap<u64, u64>),
    found: &mut Found,
    stated: &mut Vec<Option<Access>>,
    words_of: impl Fn(Program) -> Option<&'w Words>,
) {
    let (lowest, highest) = (
        regions.keys().next().copied().unwrap_or(u64::MAX),
        regions.values().next_back().copied().unwrap_or(0),
    );
    let within = |map: &BTreeMap<u64, u64>, value: u64| {
        map.range(..=value)
            .next_back()
            .filter(|(_, end)| value < **end)
            .map(|(start, end)| *start..*end)
    };
    // the value's allocation, or for an indexed word the arena it lies in where it lies in one
    let mut range = |value: u64, indexed: bool| -> Option<Range<u64>> {
        if value < lowest || value >= highest {
            return None;
        }
        let (region, arena) = found
            .entry(value)
            .or_insert_with(|| (within(regions, value), within(arenas, value)));
        if indexed && arena.is_some() {
            arena.clone()
        } else {
            region.clone()
        }
    };
    stated.resize_with(plan.len(), || None);
    let mut block = [0u8; KERNARG_BLOCK];
    for (dispatch, entry) in plan.iter().zip(stated.iter_mut()) {
        let Some(words) = words_of(dispatch.program) else {
            *entry = None;
            continue;
        };
        block.fill(0);
        for (offset, value) in &dispatch.arguments {
            if let Some(bytes) = block.get_mut(*offset..*offset + 8) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
        }
        let access = entry.get_or_insert_with(Access::default);
        access.reads.clear();
        access.writes.clear();
        for (at, read, written, indexed) in &words.words {
            let value = u64::from_le_bytes(block[*at..*at + 8].try_into().expect("eight bytes"));
            let Some(range) = range(value, *indexed) else {
                continue;
            };
            if *read && !access.reads.contains(&range) {
                access.reads.push(range.clone());
            }
            if *written && !access.writes.contains(&range) {
                access.writes.push(range);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! **The derivation on plan shapes, walked by [`super::super::fences`]' proof, with no card** (the design's first
    //! test layer).
    //!
    //! **Mutation caught.** An atomic counted as a write alone: `an_atomic_then_a_read` skips. Address words looked for at even
    //! dwords only: `a_word_at_an_odd_dword` skips. A program without a table, or with an untracked
    //! address, stating ranges: `a_program_without_a_table_or_with_an_untracked_address` skips.
    use super::super::fences::Fences;
    use super::*;
    use crate::aql::FenceScope;

    const X: u64 = 0x1_0000;
    const Y: u64 = 0x2_0000;
    const Z: u64 = 0x3_0000;
    const Q: u64 = 0x4_0000;
    const WEIGHTS: u64 = 0x10_0000;
    /// Argument words at bytes 0, 8 and 16: dwords 0-1, 2-3 and 4-5.
    const WORD0: u64 = 0b11;
    const WORD1: u64 = 0b1100;
    const WORD2: u64 = 0b11_0000;

    /// A pool's arena of four slots, each its own allocation.
    const SLOTS: u64 = 0x20_0000;
    const SLOT: u64 = 0x1000;

    fn regions() -> BTreeMap<u64, u64> {
        [X, Y, Z, Q]
            .into_iter()
            .chain((0..4).map(|slot| SLOTS + slot * SLOT))
            .map(|at| (at, at + 0x1000))
            .chain([(WEIGHTS, WEIGHTS + 0x10_0000)])
            .collect()
    }

    fn arenas() -> BTreeMap<u64, u64> {
        [(SLOTS, SLOTS + 4 * SLOT)].into_iter().collect()
    }

    /// The programs of these plans and what each does with its words.
    const WRITER: Program = Program::RmsBatched; // writes word 0, reads word 1
    const READER: Program = Program::RmsSum; // reads words 0 and 1, writes word 2
    const READ_WRITE: Program = Program::Q8Quantize; // reads and writes word 0
    const ATOMIC: Program = Program::AttentionFlash; // an atomic on word 0
    const SCALAR: Program = Program::AttentionFlashInt4Keys; // a scalar read of word 0, writes word 2
    const UNTRACKED: Program = Program::AttentionFlashInt4KeysFp8Values;
    const ODD: Program = Program::NucleusSampling; // reads and writes the word at bytes 4-11
    const INDEXED: Program = Program::F32ArgmaxPick; // reads word 1 and writes word 0 at an index it read

    fn derived(plan: &[Dispatch]) -> Vec<Option<Access>> {
        let words: Vec<(Program, Option<Words>)> = Program::ALL
            .iter()
            .map(|program| {
                (
                    *program,
                    table(*program)
                        .filter(|roles| !roles.untracked)
                        .map(Words::of),
                )
            })
            .collect();
        let mut stated = Vec::new();
        accesses_over(
            plan,
            (&regions(), &arenas()),
            &mut Found::default(),
            &mut stated,
            |program| {
                words
                    .iter()
                    .find(|(p, _)| *p == program)
                    .and_then(|(_, words)| words.as_ref())
            },
        );
        stated
    }

    fn table(program: Program) -> Option<Roles> {
        let roles = |reads, writes, scalar_reads, atomics, untracked| Roles {
            reads,
            writes,
            scalar_reads,
            atomics,
            indexed: 0,
            untracked,
        };
        match program {
            WRITER => Some(roles(WORD1, WORD0, 0, 0, false)),
            READER => Some(roles(WORD0 | WORD1, WORD2, 0, 0, false)),
            READ_WRITE => Some(roles(WORD0, WORD0, 0, 0, false)),
            ATOMIC => Some(roles(0, 0, 0, WORD0, false)),
            SCALAR => Some(roles(0, WORD2, WORD0, 0, false)),
            UNTRACKED => Some(roles(WORD0, WORD0, 0, 0, true)),
            ODD => Some(roles(0b110, 0b110, 0, 0, false)),
            INDEXED => Some(Roles {
                indexed: WORD0,
                ..roles(WORD1, WORD0, 0, 0, false)
            }),
            _ => None,
        }
    }

    fn dispatch(program: Program, barrier: bool, words: &[u64]) -> Dispatch {
        Dispatch {
            program,
            barrier,
            workgroups: 1,
            arguments: words
                .iter()
                .enumerate()
                .map(|(n, word)| (8 * n, *word))
                .collect(),
        }
    }

    /// Which packets skip, as the runner walks them: the first at system scope, each with its own barrier.
    fn walk(plan: &[Dispatch]) -> Vec<bool> {
        let accesses = derived(plan);
        let mut fences = Fences::default();
        plan.iter()
            .zip(&accesses)
            .enumerate()
            .map(|(index, (dispatch, access))| {
                fences.decide(index == 0, index == 0 || dispatch.barrier, access.as_ref())
                    == FenceScope::None
            })
            .collect()
    }

    /// A lead dispatch that writes a region nothing else reads, so the plan's first packet is not under test.
    fn lead() -> Dispatch {
        dispatch(WRITER, true, &[Q, WEIGHTS])
    }

    #[test]
    fn a_reader_of_a_fresh_write_and_of_weights_skips() {
        let plan = [
            lead(),
            dispatch(WRITER, true, &[X, Y]),
            dispatch(READER, true, &[X + 0x40, WEIGHTS + 8, Z]),
        ];
        assert_eq!(walk(&plan), [false, true, true]);
        let accesses = derived(&plan);
        let reader = accesses[2].as_ref().expect("stated");
        assert_eq!(reader.reads, [X..X + 0x1000, WEIGHTS..WEIGHTS + 0x10_0000]);
        assert_eq!(reader.writes, vec![Z..Z + 0x1000]);
    }

    #[test]
    fn read_write_read() {
        let plan = [
            lead(),
            dispatch(READER, true, &[X, WEIGHTS, Z]),
            dispatch(WRITER, true, &[X, WEIGHTS]),
            dispatch(READER, true, &[X, WEIGHTS, Z]),
        ];
        assert_eq!(walk(&plan), [false, true, true, false]);
    }

    #[test]
    fn read_write_then_read() {
        let plan = [
            lead(),
            dispatch(READ_WRITE, true, &[X]),
            dispatch(READER, true, &[X, WEIGHTS, Z]),
        ];
        assert_eq!(walk(&plan), [false, true, false]);
    }

    #[test]
    fn an_atomic_then_a_read() {
        let plan = [
            lead(),
            dispatch(ATOMIC, true, &[X]),
            dispatch(READER, true, &[X, WEIGHTS, Z]),
        ];
        assert_eq!(walk(&plan), [false, true, false]);
    }

    #[test]
    fn a_scalar_read_is_a_read() {
        // read through the scalar cache, then written: a reader behind acquires
        let plan = [
            lead(),
            dispatch(SCALAR, true, &[X, 0, Z]),
            dispatch(WRITER, true, &[X, WEIGHTS]),
            dispatch(SCALAR, true, &[X, 0, Y]),
        ];
        assert_eq!(walk(&plan), [false, true, true, false]);
    }

    #[test]
    fn a_program_without_a_table_or_with_an_untracked_address() {
        for blind in [Program::Q8GemmF16, UNTRACKED] {
            let plan = [
                lead(),
                dispatch(WRITER, true, &[X, WEIGHTS]),
                dispatch(blind, true, &[Y]),
                dispatch(READER, true, &[X, WEIGHTS, Z]),
                dispatch(READER, true, &[WEIGHTS, WEIGHTS, Z]),
            ];
            // right behind it nothing is proved; behind the next acquire the walk proves again
            assert_eq!(
                walk(&plan),
                [false, true, false, false, true],
                "{}",
                blind.name()
            );
        }
    }

    #[test]
    fn a_value_in_no_allocation_is_no_address() {
        let plan = [
            lead(),
            dispatch(WRITER, true, &[X, 0x5]),
            dispatch(READER, true, &[X, 0x7, Z]),
        ];
        assert_eq!(walk(&plan), [false, true, true]);
    }

    #[test]
    fn a_word_at_an_odd_dword() {
        // X read and written in place at bytes 4-11, which the table names as dwords 1 and 2: then read again
        let mut in_place = dispatch(ODD, true, &[]);
        in_place.arguments = vec![(4, X)];
        let plan = [lead(), in_place, dispatch(READER, true, &[X, WEIGHTS, Z])];
        assert_eq!(walk(&plan), [false, true, false]);
    }

    /// **A seat's row written through an index, then read directly** (the review of e796b9db0, its Medium): a folded
    /// step names slot 0 of a pool's slots and writes seat 2's through the index it reads, and a reader then names seat 2's
    /// slot itself. Each slot is its own allocation, so the indexed write reaches the whole arena and the read acquires.
    ///
    /// **Mutation caught.** An indexed word read as its own allocation: the write is slot 0's and the read skips.
    #[test]
    fn a_seats_write_through_an_index_then_its_direct_read() {
        let seat = SLOTS + 2 * SLOT;
        let plan = [
            lead(),
            dispatch(READER, true, &[seat, WEIGHTS, Z]),
            dispatch(INDEXED, true, &[SLOTS, Y]),
            dispatch(READER, true, &[seat, WEIGHTS, X]),
        ];
        assert_eq!(walk(&plan), [false, true, true, false]);
        let accesses = derived(&plan);
        let folded = accesses[2].as_ref().expect("stated");
        assert_eq!(folded.writes, vec![SLOTS..SLOTS + 4 * SLOT]);
        // a word of no arena is its own allocation, indexed or not
        let plan = [
            lead(),
            dispatch(READER, true, &[X + 0x40, WEIGHTS, Z]),
            dispatch(INDEXED, true, &[Y, WEIGHTS]),
            dispatch(READER, true, &[X, WEIGHTS, Q]),
        ];
        assert_eq!(walk(&plan), [false, true, true, true]);
    }

    /// **The derived table names real programs**: every source it lists is a program's, the Qwen4 decode step's
    /// products and producers have one, and a program it does not list has none.
    #[test]
    fn the_derived_table_names_the_programs_it_covers() {
        for (name, _) in ACCESS_TABLES {
            assert!(
                Program::ALL
                    .iter()
                    .any(|program| program.source() == Some(name)),
                "{name} is no program's source"
            );
        }
        for program in [
            Program::Q8GemmF16T16,
            Program::Bf16GemmF16T16,
            Program::Q4GemmF16ExpertsT1,
            Program::StreamNorm,
            Program::StreamOps,
            Program::Mxfp4GemmF16T16,
            Program::RmsRow,
        ] {
            let roles =
                roles_of(program).unwrap_or_else(|| panic!("{} has a table", program.name()));
            assert!(
                !roles.untracked && roles.reads != 0 && roles.writes != 0,
                "{}",
                program.name()
            );
        }
        assert_eq!(roles_of(Program::Q8GemmF16), None);
    }
}
