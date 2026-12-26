// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria as tests, including the structural ones that read the
//              execution path's own source.
// Example: cargo test -p tenta-cache
// =============================================================================

use crate::capacity::{CacheGeometry, CachePosition, CacheRegion, CapacityRefusal, CapacityResult};
use crate::class::{CacheClass, KeyDependency};
use crate::contiguous::BlockGather;
use crate::entry::{CACHE_ENTRY_SCHEMA_VERSION, CacheEntry, EntryStore};
use crate::error::CacheRefusal;
use crate::key::{CacheKey, CacheKeyBuilder};
use crate::namespace::{CacheNamespace, NamespacedCache, ResponseAlignment, SharingPolicy};
use crate::radix::{EntryHold, RadixCache};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use tenta_core_types::{ContentHash, RequestId, SchemaId, StateVersion, TenantId};
use tenta_device::state::{StateEncodingPhase, StateLayoutClass};
use tenta_memory::EventId;
use tenta_state::backend::{StateAppend, StateRepresentationHandle, StateRepresentationSpec};
use tenta_state::fixture::InMemoryStateBackend;
use tenta_state::identity::{ModelVersionId, SafePointId, SecurityScopeId, StateRange};
use tenta_state::kind::StateKind;
use tenta_state::publisher::InMemoryVersionStore;
use tenta_state::representation::StateLayout;
use tenta_state::runtime::{StateCreation, StateRuntime};
use tenta_state::tiering::persistent::{BlockStore, FileBlockStore, RecordingStore};
use tenta_state::window::{ContextWindowPolicy, LayerWindowPolicies, WindowShift};
use tenta_state::{LogicalStateHandle, NumericalLineage, StateRefusal};

// ---- helpers ------------------------------------------------------------------------------------

fn hash(label: &str) -> ContentHash {
    let domain = SchemaId::new("cache-test", 1).expect("a schema");
    let mut digest = [0_u8; 32];
    for (index, byte) in label.bytes().enumerate() {
        if let Some(slot) = digest.get_mut(index % 32) {
            *slot = slot.wrapping_add(byte);
        }
    }
    ContentHash::new(domain, digest)
}

/// Source with comments removed, so a structural check reads code rather than prose about code.
fn code_only(source: &str) -> String {
    let mut kept = String::new();
    for line in source.lines() {
        let trimmed = line.trim_start();
        // A comment line is blanked, not dropped. Dropping it moved every line after it, so a
        // finding pointed at a line that was not the one it had read: the mutation that put the
        // `checked_mul` derivation back into `contiguous.rs` was reported at line 60 while the
        // derivation stood at line 97, and a rule whose finding sends a reader to the wrong line is
        // half a rule.
        if !trimmed.starts_with("//") {
            kept.push_str(line);
        }
        kept.push('\n');
    }
    kept
}

// ---- a cache that can only be written through validated types -----------------------------------

/// A cache of halves, standing in for the device buffer.
///
/// The point of it is what it refuses to offer: there is no method taking a raw index that writes.
/// [`Self::write_at`] takes two numbers, but every one of them goes through the geometry before a
/// single cell is touched, and `dispatches` counts only writes that got past that.
struct TestCache {
    geometry: CacheGeometry,
    cells: Vec<u16>,
    dispatches: usize,
}

impl TestCache {
    fn new(geometry: CacheGeometry) -> CapacityResult<Self> {
        Ok(Self {
            geometry,
            cells: vec![0; geometry.elements()?],
            dispatches: 0,
        })
    }

    /// The only write. It takes validated values and nothing else.
    fn write(
        &mut self,
        region: CacheRegion,
        position: CachePosition,
        value: u16,
    ) -> CapacityResult<()> {
        let base = self.geometry.offset(region, position)?;
        self.dispatches += 1;
        for slot in 0..self.geometry.row_elements() {
            let Some(cell) = self.cells.get_mut(base + slot) else {
                return Err(CapacityRefusal::OffsetOverflow { at: base + slot });
            };
            *cell = value;
        }
        Ok(())
    }

    /// What a caller holding two numbers has to go through.
    fn write_at(&mut self, region: usize, position: usize, value: u16) -> CapacityResult<()> {
        let region = self.geometry.region(region)?;
        let position = self.geometry.position(position)?;
        self.write(region, position, value)
    }

    fn region_bytes(&self, region: usize) -> CapacityResult<Vec<u16>> {
        let region = self.geometry.region(region)?;
        let base = self.geometry.region_base(region)?;
        let end = self.geometry.region_end(region)?;
        self.cells
            .get(base..end)
            .map(<[u16]>::to_vec)
            .ok_or(CapacityRefusal::OffsetOverflow { at: base })
    }
}

// ---- capacity -----------------------------------------------------------------------------------

#[test]
fn last_legal_position_is_accepted() {
    let geometry = CacheGeometry::new(1_024, 6, 8, 256).expect("a geometry");
    let mut cache = TestCache::new(geometry).expect("a cache");
    let before: Vec<Vec<u16>> = (0..geometry.regions())
        .map(|region| cache.region_bytes(region).expect("a region"))
        .collect();

    // The last legal position of every region, each with a value only that region gets.
    for region in 0..geometry.regions() {
        cache
            .write_at(region, geometry.positions() - 1, 0xa000 + region as u16)
            .expect("the last position of a region is inside it");
    }

    for region in 0..geometry.regions() {
        let after = cache.region_bytes(region).expect("a region");
        let written = geometry.row_elements();
        let expected = 0xa000 + region as u16;
        // The written row is the last one of this region and it holds this region's value.
        assert_eq!(
            after[after.len() - written..],
            vec![expected; written],
            "region {region} did not receive its own write"
        );
        // Everything before it is untouched, bit for bit, and so is every neighbour's whole region
        // apart from its own last row.
        assert_eq!(
            after[..after.len() - written],
            before[region][..before[region].len() - written],
            "region {region} changed outside the row that was written"
        );
    }
}

#[test]
fn first_illegal_position_is_refused_before_dispatch() {
    let geometry = CacheGeometry::new(32_768, 4, 8, 256).expect("a geometry");
    let mut cache = TestCache::new(geometry).expect("a cache");
    let before = cache.cells.clone();

    let refusal = cache
        .write_at(0, 32_768, 0xffff)
        .expect_err("a position one past the end is not a position");

    // The exact sentence the card names, character for character.
    assert_eq!(
        refusal.to_string(),
        "position 32768 is outside a cache of 32768 positions"
    );
    assert_eq!(
        refusal,
        CapacityRefusal::PositionOutsideCache {
            position: 32_768,
            positions: 32_768,
        }
    );
    // Nothing was dispatched and nothing was written. Both are checked: a refusal after a dispatch
    // and a refusal after a write are different failures and neither is acceptable.
    assert_eq!(cache.dispatches, 0, "a refused position reached a dispatch");
    assert_eq!(cache.cells, before, "a refused position wrote to the cache");
}

#[test]
fn layer_boundary_write_cannot_cross() {
    // The historical shape: the buffers hold sixteen thousand positions and a caller believed
    // thirty-two thousand. A prompt above thirty-one thousand then wrote past the end of every
    // layer's cache into the next layer's, and it surfaced as a page fault.
    let geometry = CacheGeometry::new(16_384, 8, 1_024, 256).expect("a geometry");
    let believed = 32_768_usize;

    for region in 0..geometry.regions() {
        // The first position outside the cache is refused for every region, not just the last.
        let refusal = geometry
            .position(geometry.positions())
            .expect_err("one past the end");
        assert_eq!(
            refusal.to_string(),
            "position 16384 is outside a cache of 16384 positions"
        );

        // And this is where it would have landed. The offset the old arithmetic would have
        // produced for the first illegal position is exactly the first element of the next region,
        // which is the sentence "wrote into the next layer's area" as a number.
        let base = geometry
            .region_base(geometry.region(region).expect("a region"))
            .expect("a base");
        let would_have_been = base + geometry.positions() * geometry.row_elements();
        assert_eq!(
            would_have_been,
            geometry
                .region_end(geometry.region(region).expect("a region"))
                .expect("an end")
        );
        if region + 1 < geometry.regions() {
            assert_eq!(
                would_have_been,
                geometry
                    .region_base(geometry.region(region + 1).expect("a region"))
                    .expect("a base"),
                "the first illegal position of region {region} is the first element of the next"
            );
        }
    }

    // The prompt that produced the fault. Every position the caller believed in above the real
    // capacity is refused, and the refusal names the real capacity rather than the believed one.
    for position in [16_384, 31_000, 32_000, believed - 1] {
        let refusal = geometry.position(position).expect_err("outside the cache");
        assert_eq!(
            refusal,
            CapacityRefusal::PositionOutsideCache {
                position,
                positions: 16_384,
            }
        );
    }
    // A chunk that starts inside and ends outside is refused as a whole, which is the check the
    // execution path makes before it builds a dispatch.
    assert!(geometry.span(16_300, 256).is_err());
    assert!(geometry.span(16_128, 256).is_ok());
}

#[test]
fn position_type_has_no_raw_constructor() {
    let source = code_only(include_str!("capacity.rs"));

    // There is exactly one place each validated type is constructed, and it is inside the
    // descriptor's validating function.
    for (type_name, function) in [
        ("CachePosition {", "pub fn position("),
        ("CacheRegion {", "pub fn region("),
    ] {
        let constructions = source
            .lines()
            .filter(|line| {
                line.contains(type_name) && !line.contains("struct ") && !line.contains("impl ")
            })
            .count();
        assert_eq!(
            constructions, 1,
            "{type_name} is constructed in more than one place"
        );
        let at = source
            .match_indices(type_name)
            .map(|(index, _)| index)
            .find(|index| {
                let line_start = source[..*index].rfind('\n').map_or(0, |at| at + 1);
                let line_end = source[*index..]
                    .find('\n')
                    .map_or(source.len(), |at| at + index);
                let line = &source[line_start..line_end];
                !line.contains("struct ") && !line.contains("impl ")
            })
            .expect("a construction");
        let validating = source.find(function).expect("the validating function");
        assert!(
            at > validating,
            "{type_name} is constructed before {function}"
        );
    }

    // And no constructor is offered to anybody else.
    for forbidden in [
        "impl CachePosition {\n    pub const fn new",
        "impl CachePosition {\n    pub fn new",
        "pub fn from_raw",
        "pub const fn from_index",
    ] {
        assert!(
            !source.contains(forbidden),
            "capacity.rs offers {forbidden}"
        );
    }

    // The fields are private, so a struct literal cannot be written outside this module either.
    assert!(
        source.contains("pub struct CachePosition {\n    index: usize,\n    geometry: u64,\n}")
    );
}

/// What makes a file a capacity site: it names the descriptor, or one of the two spellings of the
/// position count the descriptor replaced.
///
/// A file is not enrolled by hand. [`capacity_sites`] walks the workspace and every file carrying
/// one of these is held to the rules, so a new file, a renamed file and a moved file are all
/// covered the moment they are written.
const CAPACITY_MARKERS: [&str; 3] = ["CacheGeometry", "CACHE_POSITIONS", "cache_positions"];

/// The two files excepted from the rules, and why.
///
/// `capacity.rs` is the descriptor: it is where the arithmetic is supposed to be. `tests.rs` is
/// this checker, whose own source carries every pattern it hunts for.
const DESCRIPTOR_SITES: [&str; 2] = ["crates/cache/src/capacity.rs", "crates/cache/src/tests.rs"];

/// The execution-path files the walk has to find.
///
/// Without this the walk could silently cover nothing — a marker deleted from `chunk.rs` would
/// drop it out of the rules instead of failing them.
const EXECUTION_PATH_SITES: [&str; 2] = [
    "backends/amd/src/kernels/chunk.rs",
    // `TF-P02-055` step five: the mixed-schedule engine moved out of the command-line binary and
    // into the backend beside the dense one. This name follows it, because what the rule is about
    // is the engine and not the file it used to sit in.
    "backends/amd/src/kernels/schedule.rs",
];

/// Names that hold a number of positions. Multiplying one of them is deriving an extent, and
/// deriving an extent anywhere but in the descriptor is the defect this card exists for.
const POSITION_COUNTS: [&str; 5] = [
    "cache_positions",
    "CACHE_POSITIONS",
    "positions",
    "context",
    "self.context",
];

/// Every spelling of a multiplication this workspace writes.
///
/// The `*` operator was the only one this rule read until 2026-08-25, and `contiguous.rs` derived
/// `blocks * block_positions * row_elements` straight past it in method form. That spelling is not
/// exotic: `capacity.rs` writes every one of its own derivations as `checked_mul`, so it is exactly
/// the spelling a caller copies from the descriptor it is supposed to be asking instead.
const MULTIPLY_METHODS: [&str; 5] = [
    "checked_mul",
    "saturating_mul",
    "wrapping_mul",
    "overflowing_mul",
    "unchecked_mul",
];

/// The descriptor's extent accessors. Reading one and multiplying it outside `capacity.rs` is a
/// second derivation whatever the caller calls the result.
const EXTENT_ACCESSORS: [&str; 8] = [
    ".positions()",
    ".regions()",
    ".row_elements()",
    ".block_positions()",
    ".blocks()",
    ".elements()",
    ".region_stride()",
    ".per_position(",
];

/// Which half of [`capacity_has_one_source`] an entry of [`NOT_A_CAPACITY`] is excused from.
///
/// Named per entry so an exemption covers the one reading that was argued for and not the file's
/// other lines, nor the same line's other readings. There is deliberately **no variant for the
/// accessor half**: reading an extent out of the descriptor and multiplying it outside
/// `capacity.rs` is the derivation this whole card exists to forbid, that half caught a live one in
/// `contiguous.rs` on 2026-08-25, and nothing in this table can excuse it.
#[derive(PartialEq, Eq)]
enum ExcusedReading {
    /// The bound against a four-digit literal.
    LiteralBound,
    /// A [`POSITION_COUNTS`] name multiplied through one of [`MULTIPLY_METHODS`]. Only the name
    /// dictionary — a [`EXTENT_ACCESSORS`] match on the same line is still a failure.
    PositionProduct,
}

/// One reading of one line that this tree has judged **not** to be a capacity, with the reason.
///
/// ## The rule's own assumption, and the day it was refuted
///
/// The literal half of [`capacity_has_one_source`] said this about itself, in its own comment:
/// *"A capacity written as a literal at a call site is what drifted the first time. Any bound
/// against a four-digit number is one, unless the thing being bounded is itself a product."* That
/// held for every file the walk reached on the day it was written, and it stopped holding on
/// 2026-08-26. `tools/tenta/src/serve.rs` grew the validation of `--temperature` and `--top-p`,
/// which read their values in **thousandths of one** rather than as counts of anything: `1_000`
/// milli is the number `1.0`, the largest nucleus mass there is, and it measures no cache. The
/// file is inside the walk because it names `DEFAULT_CACHE_POSITIONS`, so the rule met a unit it
/// had never been told about and reported a capacity that is not there.
///
/// The same day showed the assumption is not the literal half's alone. A second finding stood
/// behind the first, invisible because the sweep stops at its first failure and the literal one is
/// 1_631 lines earlier in the same file: `assemble` buys a tenant a token budget of four windows'
/// worth, and [`POSITION_COUNTS`] holds `"context"` as a substring, so `context_window
/// .saturating_mul(4)` reads as an extent derivation. `TenantQuota::tokens_per_window` sizes
/// nothing; it is how many generated tokens a tenant may buy before the rate window refuses them.
/// Two findings, one cause: both halves are name-blind by design, and a file joins the walk for
/// naming the cache **once**, after which every number in it is read as if it were about the cache.
///
/// ## Why a table and not a narrower rule
///
/// The narrower rule available was to fire only when the bounded name is in [`POSITION_COUNTS`] or
/// [`EXTENT_ACCESSORS`]. It was rejected: the drift this half exists for is *a capacity written as
/// a literal at a call site*, and such a capacity arrives under whatever name its author picked.
/// Requiring the name to be one the rule already knows would let the next one through under a name
/// nobody has listed yet — the rule would pass on exactly the case it was built for. So the sweep
/// stays name-blind, every reading it cannot account for stops the tree until somebody judges it,
/// and the judgement is a line here. The cost of the shape is that the reason is written by hand;
/// the cost of the other shape was the rule.
///
/// ## What keeps it from rotting
///
/// A list of exceptions with nothing checking it is not a list of exceptions; it is a second place
/// maintained by hand, and it drifts the way the first one did. Every entry is held to four things,
/// all of them in [`capacity_has_one_source`] itself: the file is one the walk still reaches, the
/// text stands on exactly [`NotACapacityBound::sites`] lines of it, the text still trips the
/// reading in [`NotACapacityBound::reading`], and — for a [`ExcusedReading::PositionProduct`] — the
/// same line does not also multiply a descriptor accessor. The third is what stops an entry
/// outliving its reason: an exception that excuses nothing is deleted, not carried.
struct NotACapacityBound {
    /// The file, by the path relative to `runtime/` that the walk reports.
    file: &'static str,
    /// The excused line, exactly as it stands once trimmed. Exact text and not a fragment: a line
    /// that is edited stops matching, and the reader is sent back to re-judge it rather than
    /// keeping an old verdict over new code.
    line: &'static str,
    /// How many lines of `file` carry that text. A second copy is a second decision, so it fails
    /// here instead of inheriting this one.
    sites: usize,
    /// Which reading of that line is excused, and by consequence which ones are not.
    reading: ExcusedReading,
    /// What the number measures, since it is not an extent of the cache.
    why: &'static str,
}

const NOT_A_CAPACITY: &[NotACapacityBound] = &[
    NotACapacityBound {
        file: "tools/tenta/src/serve.rs",
        line: "if milli == 0 || milli > 1_000 {",
        sites: 1,
        reading: ExcusedReading::LiteralBound,
        why: "`--top-p` in thousandths of one, where `1_000` is the mass 1.0 and the whole of the \
              interval a nucleus can occupy. The configuration hierarchy carries both sampling \
              values as thousandths precisely so `0.7` is `700` exactly rather than whichever \
              `f64` neighbour it rounds to, and this is the upper end of that unit — not an \
              extent, not a count of positions, and nothing `CacheGeometry` has an answer about. \
              `grep milli crates/cache/src/` outside this checker is empty: the cache does not use \
              the scale at all, so no capacity can arrive wearing it.",
    },
    NotACapacityBound {
        file: "backends/amd/src/kernels/schedule.rs",
        line: "assert_eq!(gemma_dispatches_fit(24, n), total <= 4096);",
        sites: 1,
        reading: ExcusedReading::LiteralBound,
        why: "The independent Gemma oracle counts AQL dispatch packets, including per-input \
          attention and output packets. 4096 is the per-submission dispatch/argument-block \
          budget, not a token, position, region or cache capacity; CacheGeometry does not size it.",
    },
];

/// Whether this reading of `line` in `file` is one the tree has already judged not to be a
/// capacity.
fn excused_bound(file: &str, line: &str, reading: &ExcusedReading) -> bool {
    NOT_A_CAPACITY
        .iter()
        .any(|entry| entry.file == file && entry.line == line.trim() && entry.reading == *reading)
}

/// Every bound against a four-digit literal on one line, as `(what is bounded, the literal)`.
///
/// A function rather than the body of a loop because the exemption table's guard has to ask the
/// **same** question of the line it excuses. An entry whose line no longer trips this has nothing
/// left to excuse, and the guard can only see that by running the rule itself.
fn literal_bounds(line: &str) -> Vec<(&str, String)> {
    let mut found = Vec::new();
    for (index, _) in line.match_indices(['<', '>']) {
        let operator = if line[index + 1..].starts_with('=') {
            2
        } else {
            1
        };
        if index > 0 && matches!(&line[index - 1..index], "=" | "-" | "<" | ">") {
            continue;
        }
        let before = &line[..index];
        let left = before
            .rfind("&&")
            .into_iter()
            .chain(before.rfind("||"))
            .max()
            .map_or(before, |at| &before[at + 2..]);
        // A product is a size rather than a position, and deriving one from a position count is
        // already forbidden by the halves above.
        if left.contains('*') {
            continue;
        }
        let literal: String = line[index + operator..]
            .trim_start()
            .chars()
            .take_while(|character| character.is_ascii_digit() || *character == '_')
            .collect();
        if literal.replace('_', "").len() >= 4 {
            found.push((left, literal));
        }
    }
    found
}

/// Every workspace source file subject to the single-source rule, with its path relative to
/// `runtime/` and its comments stripped.
///
/// The set is computed from the tree: every `.rs` file outside `target/` that carries a
/// [`CAPACITY_MARKERS`] entry, plus every module of this crate, minus [`DESCRIPTOR_SITES`].
fn capacity_sites() -> Vec<(String, String)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("the crate sits two directories under the workspace root")
        .to_path_buf();
    let mut found = Vec::new();
    let mut pending = vec![root.clone()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).expect("a readable directory") {
            let path = entry.expect("a readable entry").path();
            if path.is_dir() {
                if path.file_name().is_some_and(|name| name == "target") {
                    continue;
                }
                pending.push(path);
                continue;
            }
            if path.extension().is_none_or(|extension| extension != "rs") {
                continue;
            }
            let name = path
                .strip_prefix(&root)
                .expect("under the workspace root")
                .to_string_lossy()
                .replace('\\', "/");
            if DESCRIPTOR_SITES.contains(&name.as_str()) {
                continue;
            }
            let code = code_only(&std::fs::read_to_string(&path).expect("a readable file"));
            let marked = CAPACITY_MARKERS.iter().any(|marker| code.contains(marker));
            if !marked && !name.starts_with("crates/cache/src/") {
                continue;
            }
            found.push((name, code));
        }
    }
    found.sort();
    assert!(
        found.len() >= EXECUTION_PATH_SITES.len(),
        "the walk found {} files, which is not a tree",
        found.len()
    );
    found
}

/// The operand written to the left of a method call: the trailing run a receiver can be made of.
///
/// Empty when the receiver is on the line above, which is how `rustfmt` writes most of them. That
/// is a real hole and the argument side is what closes it in practice — `x.checked_mul(y)` split
/// over two lines still carries `y` on the line with the call.
fn receiver_operand(before: &str) -> &str {
    let start = before
        .char_indices()
        .rev()
        .take_while(|(_, character)| {
            character.is_alphanumeric()
                || *character == '_'
                || *character == '.'
                || *character == '('
                || *character == ')'
        })
        .last()
        .map_or(before.len(), |(index, _)| index);
    &before[start..]
}

/// The argument text of a call whose `(` is at `open`, to the matching `)` or the end of the line.
fn argument_operand(line: &str, open: usize) -> &str {
    let mut depth = 0usize;
    for (index, character) in line[open..].char_indices() {
        match character {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return &line[(open + 1)..(open + index)];
                }
            }
            _ => {}
        }
    }
    &line[(open + 1)..]
}

/// The descriptor extent or the position count an operand names, if it names one.
fn names_an_extent(operand: &str) -> Option<&'static str> {
    EXTENT_ACCESSORS
        .into_iter()
        .find(|accessor| operand.contains(accessor))
        .or_else(|| {
            POSITION_COUNTS
                .into_iter()
                .find(|count| operand.contains(count))
        })
}

/// Every extent this line multiplies through one of [`MULTIPLY_METHODS`], as `(method, the name
/// that matched)`. The name is a [`EXTENT_ACCESSORS`] entry or a [`POSITION_COUNTS`] one, and which
/// of the two decides whether an exemption may reach it.
///
/// A function rather than the body of a loop for the same reason as [`literal_bounds`]: the
/// exemption table's guard has to ask the identical question of the line it excuses, and an entry
/// whose line no longer trips this has nothing left to excuse.
fn multiplied_extents(line: &str) -> Vec<(&'static str, &'static str)> {
    let mut found = Vec::new();
    for method in MULTIPLY_METHODS {
        let call = format!(".{method}(");
        for (index, _) in line.match_indices(&call) {
            let open = index + call.len() - 1;
            for operand in [
                receiver_operand(&line[..index]),
                argument_operand(line, open),
            ] {
                if let Some(named) = names_an_extent(operand) {
                    found.push((method, named));
                }
            }
        }
    }
    found
}

/// What this test covers, stated exactly, because the card's headline rests on it.
///
/// Covered: the file set. It is computed by walking the workspace, so a second capacity source in a
/// file nobody enrolled, in a renamed file or in a file moved to another crate is inside the rules
/// the moment it is written — nothing has to be added to a list. Covered too: reading any extent
/// out of the descriptor and multiplying it outside `capacity.rs`, whatever the result is named,
/// because [`EXTENT_ACCESSORS`] is the descriptor's own API and not a caller's vocabulary.
///
/// Covered since 2026-08-25: the multiplication written as a **method**. Until then the rule read
/// the `*` operator and nothing else, and `crates/cache/src/contiguous.rs` derived
/// `blocks * block_positions * row_elements` through two `checked_mul` calls in this crate, in a
/// file inside the walk, with the test green. The four spellings this workspace can write —
/// `checked_mul`, `saturating_mul`, `wrapping_mul`, `overflowing_mul`, plus `unchecked_mul` — are
/// now read on both operands, and the receiver is read only as far as the line it stands on.
///
/// Not covered, and this list is the honest half of the rule. It is lexical and parses no Rust:
///
/// - A second position count declared under a name outside [`POSITION_COUNTS`] and multiplied —
///   `KV_SLOTS * row` — is invisible, and so is a capacity constant never compared with `<` or `>`.
/// - A file that derives a capacity without ever naming the descriptor or either spelling of the
///   position count is outside the walk entirely, which is why `tools/tenta/src/session.rs` and
///   `backends/amd/src/kernels/bielik/mod.rs` are still routed out.
/// - A multiplication whose two operands are both on other lines than the operator or the call:
///   the check is per line, so `positions\n * row_elements` with the `*` alone on its line has
///   nothing to catch it. `rustfmt` puts the argument on the line with the call, which is why the
///   `contiguous.rs` derivation was catchable at all.
/// - A multiplication that is not `*` and not one of [`MULTIPLY_METHODS`]: `pow`, a left shift, an
///   iterator `product()`, or arithmetic hidden behind a helper of the caller's own.
/// - Anything a macro generates. The walk reads the text a file holds, not what it expands to.
/// - The two lines of [`NOT_A_CAPACITY`], and only those: a capacity bound written in
///   `tools/tenta/src/serve.rs` with the exact text of either row would be waved through. A second
///   copy of such a line raises the count the guard checks and fails, and the same text in any
///   other file is not excused at all, so the hole is two lines wide — but it is a hole, and a
///   human opened it on purpose.
/// - Nothing tells a capacity from a value in thousandths **by reading it**. The distinction in
///   this rule is a line of text a reviewer wrote down. A future bound in some other unit will
///   fail this test first, which is the intent: it stops the tree and somebody judges it. The
///   converse is the cost — a reviewer who excuses a real capacity by adding a row gets no
///   argument from the guard, which checks that a row still describes the tree and never that the
///   reason is true.
#[test]
fn capacity_has_one_source() {
    let sources = capacity_sites();
    // The walk has to reach the execution path. A marker deleted from one of these files would
    // otherwise drop it out of the rules rather than break them.
    for wanted in EXECUTION_PATH_SITES {
        assert!(
            sources.iter().any(|(name, _)| name == wanted),
            "{wanted} no longer derives its cache shape from the descriptor, so the walk lost it"
        );
    }

    // Every exemption earns its line here or the tree stops. Four questions, and an entry that
    // cannot answer all four is rot: the file has to be one the walk still reads, the text has to
    // stand on exactly the lines the entry claims, the text has to still trip the reading the
    // entry names, and a product entry must not have come to cover a descriptor accessor. The
    // third is the one that matters most — an exception outliving the thing it excused is how a
    // list stops being a list of exceptions and becomes a second place to maintain by hand.
    for entry in NOT_A_CAPACITY {
        let NotACapacityBound {
            file,
            line,
            sites,
            reading,
            why,
        } = entry;
        let source = sources
            .iter()
            .find(|(name, _)| name == file)
            .map(|(_, source)| source)
            .unwrap_or_else(|| {
                panic!(
                    "`{file}` carries an exemption ({why}), but the walk no longer reads that \
                     file. Delete the exemption or find out where the code went."
                )
            });
        let standing = source
            .lines()
            .filter(|candidate| candidate.trim() == *line)
            .count();
        assert_eq!(
            standing, *sites,
            "`{file}` is excused for `{line}` on {sites} line(s) and now carries it on \
             {standing}. The exemption describes code that changed, so it is a judgement to make \
             again rather than one to keep."
        );
        match reading {
            ExcusedReading::LiteralBound => assert!(
                !literal_bounds(line).is_empty(),
                "`{file}` is excused for `{line}`, which no longer bounds anything with a \
                 four-digit literal. The exemption excuses nothing and goes."
            ),
            ExcusedReading::PositionProduct => {
                let named = multiplied_extents(line);
                assert!(
                    named
                        .iter()
                        .any(|(_, matched)| !EXTENT_ACCESSORS.contains(matched)),
                    "`{file}` is excused for `{line}`, which no longer multiplies any name of \
                     POSITION_COUNTS. The exemption excuses nothing and goes."
                );
                // The accessor half is not excusable, so an entry that has come to cover one is a
                // failure rather than a licence.
                assert!(
                    !named
                        .iter()
                        .any(|(_, matched)| EXTENT_ACCESSORS.contains(matched)),
                    "`{file}` is excused for `{line}`, which now multiplies a descriptor \
                     accessor. That derivation is what this card forbids and no entry excuses it."
                );
            }
        }
    }

    for (name, source) in &sources {
        for (number, line) in source.lines().enumerate() {
            let at = format!("{name}:{}", number + 1);
            for count in POSITION_COUNTS {
                // `x * count` and `count * x` are both a second derivation.
                for pattern in [format!("{count} *"), format!("* {count}")] {
                    assert!(
                        !line.contains(&pattern),
                        "{at} derives an extent from `{count}` instead of the descriptor: {line}"
                    );
                }
            }
            // Reading an extent out of the descriptor and multiplying it is the same derivation
            // with an accessor in front of it. This half is name-independent: the accessors belong
            // to the descriptor, so renaming the result changes nothing.
            for accessor in EXTENT_ACCESSORS {
                assert!(
                    !line.contains(&format!("{accessor} *")),
                    "{at} multiplies the descriptor's `{accessor}`: {line}"
                );
                // `... * receiver.accessor()` is the same derivation written the other way round.
                // The receiver is skipped, so the check does not depend on what it is called.
                let bare = accessor.trim_end_matches(['(', ')']);
                for (index, _) in line.match_indices('*') {
                    let token: String = line[index + 1..]
                        .trim_start()
                        .chars()
                        .take_while(|character| {
                            character.is_alphanumeric() || *character == '_' || *character == '.'
                        })
                        .collect();
                    assert!(
                        !token.ends_with(bare),
                        "{at} multiplies the descriptor's `{accessor}`: {line}"
                    );
                }
            }
            // The same multiplication written as a method. `capacity.rs` writes its own
            // derivations this way, so this is the spelling a caller copies, and until 2026-08-25
            // it was the spelling that walked past this rule.
            //
            // An accessor match is unconditional: it is the descriptor's own API, so there is
            // nothing to argue about and [`NOT_A_CAPACITY`] cannot reach it. A name match is a
            // caller's vocabulary and can be excused by an entry that says what the number is
            // instead — `context_window` is the one such number in the tree, and it is a token
            // budget.
            for (method, named) in multiplied_extents(line) {
                let from_the_descriptor = EXTENT_ACCESSORS.contains(&named);
                assert!(
                    !from_the_descriptor
                        && excused_bound(name, line, &ExcusedReading::PositionProduct),
                    "{at} derives an extent with `{method}` from `{named}` instead of the \
                     descriptor: {line}"
                );
            }
            // A capacity written as a literal at a call site is what drifted the first time. A
            // bound against a four-digit number is one — with two stated exceptions and no
            // others. The first is a bounded thing that is itself a product, which is a size
            // rather than a position and is already forbidden above. The second is a line of
            // [`NOT_A_CAPACITY`], which is where this rule records that its own assumption was
            // refuted on 2026-08-26 and by what: a value in thousandths of one is bounded by
            // `1_000` and measures no cache. Everything else still stops the tree.
            for (left, literal) in literal_bounds(line) {
                assert!(
                    excused_bound(name, line, &ExcusedReading::LiteralBound),
                    "{at} bounds `{left}` with the literal {literal} instead of the descriptor: \
                     {line}"
                );
            }
        }
    }
}

/// The extent of a run of blocks is the descriptor's answer, and it refuses rather than wraps.
///
/// `contiguous.rs` used to compute this itself out of two accessors. Pinning it here is what makes
/// the move a move: the number a materialisation sizes its dense image with is still the same
/// number, and it now has one place.
#[test]
fn a_block_run_has_its_extent_from_the_descriptor() {
    let geometry = CacheGeometry::new(4_096, 2, 8, 256).expect("a geometry");
    assert_eq!(geometry.block_run_elements(3), Ok(3 * 256 * 8));
    assert_eq!(geometry.block_run_elements(0), Ok(0));
    // The whole cache is every block of it, one region wide.
    assert_eq!(
        geometry.block_run_elements(geometry.blocks()),
        geometry.region_stride()
    );
    assert_eq!(
        geometry.block_run_elements(usize::MAX),
        Err(CapacityRefusal::OffsetOverflow { at: usize::MAX })
    );
}

#[test]
fn a_position_of_another_geometry_is_refused() {
    let small = CacheGeometry::new(4_096, 2, 8, 256).expect("a geometry");
    let large = CacheGeometry::new(32_768, 2, 8, 256).expect("a geometry");
    let position = small.position(1_000).expect("inside the small cache");
    let region = large.region(0).expect("a region");
    assert!(matches!(
        large.offset(region, position),
        Err(CapacityRefusal::PositionFromAnotherGeometry { .. })
    ));
}

#[test]
fn an_empty_geometry_names_the_field_it_is_empty_in() {
    use crate::capacity::GeometryField;
    for (positions, regions, row, block, field) in [
        (0, 1, 1, 1, GeometryField::Positions),
        (1, 0, 1, 1, GeometryField::Regions),
        (1, 1, 0, 1, GeometryField::RowElements),
        (1, 1, 1, 0, GeometryField::BlockPositions),
    ] {
        assert_eq!(
            CacheGeometry::new(positions, regions, row, block).map(|_| ()),
            Err(CapacityRefusal::EmptyGeometry { field })
        );
    }
}

// ---- keys ---------------------------------------------------------------------------------------

/// A digest for every dependency, so a key of any class can be built from one map.
fn world() -> BTreeMap<KeyDependency, ContentHash> {
    KeyDependency::ALL
        .iter()
        .map(|dependency| (*dependency, hash(dependency.as_str())))
        .collect()
}

fn key_of(class: CacheClass, world: &BTreeMap<KeyDependency, ContentHash>) -> CacheKey {
    let mut builder = CacheKeyBuilder::for_class(class);
    for dependency in class.dependencies() {
        let digest = world.get(dependency).expect("a digest").clone();
        builder = builder.with(*dependency, digest).expect("a dependency");
    }
    builder.finish().expect("a key")
}

#[test]
fn sampling_change_does_not_invalidate_kv() {
    // The strong form: a sampling parameter is not a dependency of *any* class, so there is no
    // cache in this runtime a sampling change can invalidate.
    for class in CacheClass::ALL {
        assert!(
            !class.admits(KeyDependency::SamplingParameters),
            "{class} admits the sampling parameters"
        );
    }

    // And the type refuses it rather than ignoring it, so a caller cannot quietly add one.
    let refused = CacheKeyBuilder::for_class(CacheClass::StateKv)
        .with(KeyDependency::SamplingParameters, hash("temperature 0.7"))
        .expect_err("the sampling parameters are not a key/value dependency");
    assert_eq!(
        refused,
        CacheRefusal::ForeignKeyDependency {
            class: CacheClass::StateKv,
            dependency: KeyDependency::SamplingParameters,
        }
    );

    // The key itself is the same before and after, because the change had no way in.
    let world = world();
    let before = key_of(CacheClass::StateKv, &world);
    let mut after_world = world.clone();
    after_world.insert(KeyDependency::SamplingParameters, hash("temperature 1.3"));
    let after = key_of(CacheClass::StateKv, &after_world);
    assert_eq!(before, after);
}

#[test]
fn template_change_invalidates_only_token_prefix() {
    let world = world();
    let before: BTreeMap<CacheClass, CacheKey> = CacheClass::ALL
        .iter()
        .map(|class| (*class, key_of(*class, &world)))
        .collect();

    // A chat template change.
    let mut changed = world.clone();
    changed.insert(KeyDependency::ChatTemplate, hash("a different template"));
    for class in CacheClass::ALL {
        let after = key_of(*class, &changed);
        let expected_change = *class == CacheClass::TokenPrefix;
        assert_eq!(
            after != before[class],
            expected_change,
            "a chat template change and {class}"
        );
    }

    // A driver update. It invalidates the final modules and what was measured on them, and nothing
    // that holds state or tokens.
    let mut updated = world.clone();
    updated.insert(KeyDependency::DriverVersion, hash("driver 2"));
    for class in CacheClass::ALL {
        let after = key_of(*class, &updated);
        let expected_change = matches!(class, CacheClass::KernelModule | CacheClass::Autotune);
        assert_eq!(
            after != before[class],
            expected_change,
            "a driver update and {class}"
        );
    }
    assert_eq!(
        key_of(CacheClass::StateKv, &updated),
        before[&CacheClass::StateKv],
        "a driver update moved the state key"
    );
}

#[test]
fn every_class_key_carries_the_content_it_is_a_key_for() {
    // Chapter 18's key table, for the five cells that name something about the *content* rather than
    // about the machine: the prompt's text, the input's hash, the compile options, the codegen
    // artifact descriptor, and what an autotune result was measured for. Each of them moves exactly
    // the classes whose cell names it and nothing else — which is the same statement as "two of
    // these that differ do not collide on one key".
    let world = world();
    let before: BTreeMap<CacheClass, CacheKey> = CacheClass::ALL
        .iter()
        .map(|class| (*class, key_of(*class, &world)))
        .collect();

    for (dependency, label, expected) in [
        (
            KeyDependency::PromptContent,
            "another prompt",
            &[CacheClass::TokenPrefix][..],
        ),
        (
            KeyDependency::InputHash,
            "another input",
            &[CacheClass::Preprocessing][..],
        ),
        (
            KeyDependency::CompileOptions,
            "-O0 instead of -O3",
            &[CacheClass::CompiledGraph][..],
        ),
        (
            KeyDependency::CodegenArtifact,
            "another codegen artifact descriptor",
            &[CacheClass::KernelModule][..],
        ),
        (
            KeyDependency::ShapeClass,
            "a batch of 64 instead of 1",
            &[CacheClass::Autotune][..],
        ),
        (
            KeyDependency::DataLayout,
            "q6_k instead of q4_k",
            &[CacheClass::Autotune][..],
        ),
        (
            KeyDependency::ExecutionMode,
            "decode instead of prefill",
            &[CacheClass::Autotune][..],
        ),
    ] {
        let mut changed = world.clone();
        changed.insert(dependency, hash(label));
        for class in CacheClass::ALL {
            let after = key_of(*class, &changed);
            assert_eq!(
                after != before[class],
                expected.contains(class),
                "{dependency} and {class}"
            );
        }
    }
}

#[test]
fn two_prompts_under_one_template_do_not_share_a_slot() {
    // The false hit the token prefix cell exists to prevent. Two prompts, one tokenizer, one chat
    // template, one preprocessor configuration: without the content in the key they are one digest,
    // one slot in the namespace, and the second lookup answers with the first prompt's entry.
    let world = world();
    let first = key_of(CacheClass::TokenPrefix, &world);
    let second = {
        let mut other = world.clone();
        other.insert(KeyDependency::PromptContent, hash("a different prompt"));
        key_of(CacheClass::TokenPrefix, &other)
    };
    assert_ne!(first.digest(), second.digest());

    let owner = tenant(4);
    let namespace = CacheNamespace::new(owner, CacheClass::TokenPrefix);
    let mut cache: NamespacedCache<u32> = NamespacedCache::new(SharingPolicy::Disabled);
    cache
        .insert(owner, namespace, &first, 1)
        .expect("the owner writes");
    assert_eq!(
        cache.lookup(owner, namespace, &first).expect("a lookup"),
        Some(&1)
    );
    assert_eq!(
        cache.lookup(owner, namespace, &second).expect("a lookup"),
        None,
        "a second prompt hit the first prompt's entry"
    );

    // The same for the preprocessing space and its input hash.
    let first_input = key_of(CacheClass::Preprocessing, &world);
    let second_input = {
        let mut other = world.clone();
        other.insert(KeyDependency::InputHash, hash("another image"));
        key_of(CacheClass::Preprocessing, &other)
    };
    assert_ne!(first_input.digest(), second_input.digest());
}

#[test]
fn a_key_is_refused_when_it_is_not_exactly_its_class() {
    let world = world();

    // Missing.
    let refused = CacheKeyBuilder::for_class(CacheClass::StateKv)
        .with(
            KeyDependency::Weights,
            world[&KeyDependency::Weights].clone(),
        )
        .expect("a dependency")
        .finish()
        .expect_err("a key that names one of ten dependencies is not a key");
    assert!(matches!(
        refused,
        CacheRefusal::MissingKeyDependency {
            class: CacheClass::StateKv,
            ..
        }
    ));

    // Duplicated.
    let refused = CacheKeyBuilder::for_class(CacheClass::StateKv)
        .with(
            KeyDependency::Weights,
            world[&KeyDependency::Weights].clone(),
        )
        .expect("a dependency")
        .with(KeyDependency::Weights, hash("other weights"))
        .expect_err("a dependency supplied twice");
    assert_eq!(
        refused,
        CacheRefusal::DuplicateKeyDependency {
            dependency: KeyDependency::Weights,
        }
    );

    // Two classes with identical digests do not collide, because the domain is per class.
    let graph = key_of(CacheClass::CompiledGraph, &world);
    let module = key_of(CacheClass::KernelModule, &world);
    assert_ne!(graph.digest(), module.digest());
}

#[test]
fn the_order_dependencies_are_supplied_in_does_not_change_the_key() {
    let world = world();
    let forward = key_of(CacheClass::StateKv, &world);
    let mut builder = CacheKeyBuilder::for_class(CacheClass::StateKv);
    for dependency in CacheClass::StateKv.dependencies().iter().rev() {
        builder = builder
            .with(*dependency, world[dependency].clone())
            .expect("a dependency");
    }
    assert_eq!(builder.finish().expect("a key"), forward);
}

// ---- namespaces ---------------------------------------------------------------------------------

fn tenant(raw: u64) -> TenantId {
    TenantId::new(raw).expect("a nonzero tenant")
}

#[test]
fn cross_tenant_lookup_is_refused_without_policy() {
    let world = world();
    let key = key_of(CacheClass::TokenPrefix, &world);
    let absent = {
        let mut other = world.clone();
        other.insert(KeyDependency::ChatTemplate, hash("nobody's template"));
        key_of(CacheClass::TokenPrefix, &other)
    };
    let holder = CacheNamespace::new(tenant(7), CacheClass::TokenPrefix);
    let mut cache: NamespacedCache<u32> = NamespacedCache::new(SharingPolicy::Disabled);
    cache
        .insert(tenant(7), holder, &key, 1)
        .expect("a tenant may write its own namespace");

    // The same refusal for a key that is there and one that is not. A refusal that could tell them
    // apart would be the channel the policy exists to close.
    let present = cache.lookup(tenant(9), holder, &key).expect_err("refused");
    let missing = cache
        .lookup(tenant(9), holder, &absent)
        .expect_err("refused");
    assert_eq!(present, missing);
    assert_eq!(
        present,
        CacheRefusal::CrossTenantLookup {
            holder: tenant(7),
            asking: tenant(9),
        }
    );

    // The owner still reads its own.
    assert_eq!(
        cache.lookup(tenant(7), holder, &key).expect("a hit"),
        Some(&1)
    );

    // A tenant cannot plant an entry in another's namespace either.
    assert!(cache.insert(tenant(9), holder, &key, 2).is_err());

    // And the decision is structurally made without looking: `admit` never touches the map.
    let source = code_only(include_str!("namespace.rs"));
    let start = source.find("pub fn admit(").expect("admit exists");
    let end = source[start + 1..]
        .find("\n    pub fn ")
        .expect("admit ends")
        + start
        + 1;
    assert!(
        !source[start..end].contains("self.entries"),
        "admit reads the entries before deciding whether it may"
    );
}

#[test]
fn system_prefix_allowlist_is_the_only_shared_path() {
    let world = world();
    let shared = key_of(CacheClass::TokenPrefix, &world);
    let private = {
        let mut other = world.clone();
        other.insert(KeyDependency::Tokenizer, hash("another tokenizer"));
        key_of(CacheClass::TokenPrefix, &other)
    };
    let holder = CacheNamespace::new(tenant(1), CacheClass::TokenPrefix);
    let mut allowlist = BTreeSet::new();
    allowlist.insert(shared.digest().clone());
    let mut cache: NamespacedCache<u32> =
        NamespacedCache::new(SharingPolicy::SystemPrefixAllowlist {
            prefixes: allowlist,
            alignment: ResponseAlignment::Aligned,
        });
    cache
        .insert(tenant(1), holder, &shared, 10)
        .expect("the owner writes");
    cache
        .insert(tenant(1), holder, &private, 11)
        .expect("the owner writes");

    // The allowlisted prefix crosses.
    let admission = cache.admit(tenant(2), holder, &shared).expect("admitted");
    assert_eq!(admission.alignment(), ResponseAlignment::Aligned);
    assert_eq!(cache.get(&admission, &shared).expect("a read"), Some(&10));

    // Everything else does not, and the refusal is about the allowlist rather than about the entry.
    assert_eq!(
        cache
            .lookup(tenant(2), holder, &private)
            .expect_err("refused"),
        CacheRefusal::PrefixNotOnAllowlist
    );

    // A policy code this build does not know is not a default.
    assert_eq!(SharingPolicy::name_of_code(0), Some("disabled"));
    assert_eq!(
        SharingPolicy::name_of_code(1),
        Some("system prefix allowlist")
    );
    assert_eq!(SharingPolicy::name_of_code(2), None);
    assert_eq!(SharingPolicy::default(), SharingPolicy::Disabled);
}

#[test]
fn an_admission_cannot_be_spent_on_another_key() {
    // The hole an allowlist has if the admission carries only a namespace: a foreign tenant is
    // legitimately admitted for the listed system prefix, and then offers a key nobody listed.
    let world = world();
    let shared = key_of(CacheClass::TokenPrefix, &world);
    let private = {
        let mut other = world.clone();
        other.insert(KeyDependency::PromptContent, hash("somebody's prompt"));
        key_of(CacheClass::TokenPrefix, &other)
    };
    let holder = CacheNamespace::new(tenant(1), CacheClass::TokenPrefix);
    let mut allowlist = BTreeSet::new();
    allowlist.insert(shared.digest().clone());
    let mut cache: NamespacedCache<u32> =
        NamespacedCache::new(SharingPolicy::SystemPrefixAllowlist {
            prefixes: allowlist,
            alignment: ResponseAlignment::Aligned,
        });
    cache
        .insert(tenant(1), holder, &shared, 10)
        .expect("the owner writes");
    cache
        .insert(tenant(1), holder, &private, 11)
        .expect("the owner writes");

    let admission = cache.admit(tenant(2), holder, &shared).expect("admitted");
    assert_eq!(admission.key(), shared.digest());
    // The one key it was granted for.
    assert_eq!(cache.get(&admission, &shared).expect("a read"), Some(&10));
    // And nothing else, even though the entry is there and the class matches.
    assert_eq!(
        cache.get(&admission, &private).expect_err("refused"),
        CacheRefusal::AdmissionForAnotherKey
    );

    // A key of another class does not pass either, and it refuses by name rather than by digest.
    let state_key = key_of(CacheClass::StateKv, &world);
    assert_eq!(
        cache.get(&admission, &state_key).expect_err("refused"),
        CacheRefusal::KeyOfAnotherClass {
            expected: CacheClass::TokenPrefix,
            observed: CacheClass::StateKv,
        }
    );

    // The owner's own admission is bound just as tightly: this is not a rule about foreigners.
    let own = cache.admit(tenant(1), holder, &shared).expect("admitted");
    assert_eq!(
        cache.get(&own, &private).expect_err("refused"),
        CacheRefusal::AdmissionForAnotherKey
    );
}

#[test]
fn a_key_does_not_belong_in_another_class_namespace() {
    let world = world();
    let key = key_of(CacheClass::StateKv, &world);
    let namespace = CacheNamespace::new(tenant(3), CacheClass::TokenPrefix);
    let cache: NamespacedCache<u32> = NamespacedCache::new(SharingPolicy::Disabled);
    assert_eq!(
        cache
            .lookup(tenant(3), namespace, &key)
            .expect_err("refused"),
        CacheRefusal::NamespaceClassMismatch {
            namespace: CacheClass::TokenPrefix,
            key: CacheClass::StateKv,
        }
    );
}

// ---- radix --------------------------------------------------------------------------------------

fn window() -> LayerWindowPolicies {
    LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 4).expect("a window")
}

fn spec() -> StateRepresentationSpec {
    let root = NumericalLineage::exact().root().expect("a root");
    StateRepresentationSpec::new(
        StateLayout::new(StateLayoutClass::Paged, 16).expect("a layout"),
        root.hash().clone(),
        StateEncodingPhase::InUse,
        root,
    )
}

/// A state with eight positions published, a safe point, and a radix node over its tokens.
#[allow(clippy::type_complexity)]
fn prefix_tree() -> (
    Arc<StateRuntime>,
    InMemoryStateBackend,
    LogicalStateHandle,
    StateRepresentationHandle,
    RadixCache,
    crate::radix::PrefixNodeId,
    StateVersion,
    SafePointId,
) {
    let publisher = Arc::new(InMemoryVersionStore::new());
    let runtime = Arc::new(StateRuntime::new(publisher));
    let backend = InMemoryStateBackend::complete().expect("a backend");
    let handle = runtime
        .create(StateCreation {
            tenant: tenant(7),
            security_scope: SecurityScopeId::new(11).expect("a scope"),
            model: ModelVersionId::new(5).expect("a model"),
            request: RequestId::new(3).expect("a request"),
            kind: StateKind::KvCache,
            window: window(),
        })
        .expect("a state");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("a representation");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(8, vec![1, 2, 3, 4]).expect("an append"),
        )
        .expect("appended");
    let committed = runtime.published(handle.id()).expect("published");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");

    let mut radix = RadixCache::new(CacheGeometry::new(1_024, 4, 8, 4).expect("a geometry"));
    let node = radix
        .insert_root(
            &handle,
            committed,
            &[10, 11, 12, 13, 14, 15, 16, 17],
            &window(),
            WindowShift::none(),
        )
        .expect("a root");
    (
        runtime,
        backend,
        handle,
        representation,
        radix,
        node,
        committed,
        safe_point,
    )
}

#[test]
fn radix_node_holds_logical_state_only() {
    let source = code_only(include_str!("radix.rs"));
    // A node that could hold an address is a node that outlives a relocation with a stale one.
    for forbidden in [
        "PhysicalBlockRef",
        "RepresentationId",
        "RepresentationGeneration",
        "DeviceAddress",
        ".va()",
        "device_address",
    ] {
        assert!(
            !source.contains(forbidden),
            "radix.rs names {forbidden}, which is a physical location"
        );
    }
    // The node's own fields, checked as a block, so a field added to it has to be added here too.
    let start = source
        .find("pub struct PrefixNode {")
        .expect("the node exists");
    let end = source[start..].find('}').expect("the node ends") + start;
    let fields = &source[start..end];
    for logical in [
        "state: LogicalStateHandle",
        "version: StateVersion",
        "blocks: Vec<PrefixBlockId>",
    ] {
        assert!(fields.contains(logical), "PrefixNode lost {logical}");
    }

    // And at run time it answers with a logical handle whose id is the state's.
    let (_runtime, _backend, handle, _representation, radix, node, _committed, _safe_point) =
        prefix_tree();
    assert_eq!(radix.node(node).expect("a node").state().id(), handle.id());
}

#[test]
fn fork_requires_committed_version_at_safe_point() {
    let (runtime, backend, handle, representation, mut radix, node, committed, safe_point) =
        prefix_tree();
    let blocks = radix.node(node).expect("a node").blocks().to_vec();
    assert!(!blocks.is_empty());
    for block in &blocks {
        assert_eq!(radix.block_leases(*block).expect("a block"), 1);
    }

    // A version nobody published.
    let future = committed.successor().expect("a successor");
    assert_eq!(
        radix
            .fork(
                &runtime,
                &backend,
                &representation,
                node,
                safe_point,
                future
            )
            .map(|_| ())
            .expect_err("refused"),
        CacheRefusal::ForkOfUncommittedVersion
    );

    // A point nobody committed as a safe point.
    let invented = SafePointId::new(999).expect("an id");
    assert_eq!(
        radix
            .fork(
                &runtime,
                &backend,
                &representation,
                node,
                invented,
                committed
            )
            .map(|_| ())
            .expect_err("refused"),
        CacheRefusal::State(Box::new(StateRefusal::ForkOutsideSafePoint))
    );

    // Neither attempt left anything behind.
    for block in &blocks {
        assert_eq!(radix.block_leases(*block).expect("a block"), 1);
    }

    // The committed version at its safe point.
    let (child, child_representation) = radix
        .fork(
            &runtime,
            &backend,
            &representation,
            node,
            safe_point,
            committed,
        )
        .expect("forked");
    assert_ne!(child_representation.id(), representation.id());
    let child_node = radix.node(child).expect("a node");
    assert_eq!(child_node.version(), committed);
    assert_ne!(child_node.state().id(), handle.id());
    assert_eq!(child_node.parent(), Some(node));

    // Every prefix block the child inherited gained a lease.
    for block in &blocks {
        assert_eq!(
            radix.block_leases(*block).expect("a block"),
            2,
            "a fork shared a block without taking a lease on it"
        );
    }
}

#[test]
fn first_tail_write_materializes_private_block() {
    let (runtime, backend, _handle, representation, mut radix, node, committed, safe_point) =
        prefix_tree();
    let (child, child_representation) = radix
        .fork(
            &runtime,
            &backend,
            &representation,
            node,
            safe_point,
            committed,
        )
        .expect("forked");

    let parent_tokens = radix.tokens_of(node).expect("tokens");
    let parent_blocks = radix.node(node).expect("a node").blocks().to_vec();
    let shared_tail = *parent_blocks.last().expect("a tail");
    assert_eq!(radix.block_leases(shared_tail).expect("a block"), 2);

    let child_writer = runtime
        .open_writer(radix.node(child).expect("a node").state().id())
        .expect("a writer");
    let observed = radix.observe(child).expect("an observation");
    let published = radix
        .extend(
            &runtime,
            &backend,
            &child_representation,
            &observed,
            &child_writer,
            &[18, 19],
            vec![9, 9],
        )
        .expect("the child continues");
    assert!(published > committed);

    // The parent is exactly what it was: the same tokens and the same blocks.
    assert_eq!(radix.tokens_of(node).expect("tokens"), parent_tokens);
    assert_eq!(radix.node(node).expect("a node").blocks(), parent_blocks);
    // Its tail is no longer shared, because the child copied it before writing.
    assert_eq!(radix.block_leases(shared_tail).expect("a block"), 1);

    // The child has the parent's prefix plus its own tail, in its own block.
    let child_tokens = radix.tokens_of(child).expect("tokens");
    assert_eq!(child_tokens[..parent_tokens.len()], parent_tokens[..]);
    assert_eq!(child_tokens[parent_tokens.len()..], [18, 19]);
    assert_ne!(
        *radix
            .node(child)
            .expect("a node")
            .blocks()
            .last()
            .expect("a tail"),
        shared_tail
    );
    assert!(radix.node(child).expect("a node").generation() > 1);
}

#[test]
fn leased_entry_is_not_evicted() {
    let (runtime, backend, _handle, representation, mut radix, node, committed, safe_point) =
        prefix_tree();

    // A reference.
    radix.acquire(node).expect("a reference");
    let observed = radix.observe(node).expect("an observation");
    assert_eq!(
        radix.evict(&observed).expect_err("refused"),
        CacheRefusal::EntryStillHeld {
            held: EntryHold::Refcount,
            count: 1,
        }
    );
    radix.release(node).expect("released");

    // A read lease, taken from the runtime the way a submit takes one.
    let (_, lease) = runtime
        .resolve(
            radix.node(node).expect("a node").state(),
            tenant(7),
            SecurityScopeId::new(11).expect("a scope"),
            representation.id(),
            EventId::new(1).expect("an event"),
        )
        .expect("a lease");
    radix.pin(node, &lease).expect("pinned");
    let observed = radix.observe(node).expect("an observation");
    assert_eq!(
        radix.evict(&observed).expect_err("refused"),
        CacheRefusal::EntryStillHeld {
            held: EntryHold::ReadLease,
            count: 1,
        }
    );
    radix.unpin(node, &lease).expect("unpinned");
    runtime.complete_read(&lease).expect("read completed");

    // A child. The parent is now held by it, so the parent does not go.
    let (child, _child_representation) = radix
        .fork(
            &runtime,
            &backend,
            &representation,
            node,
            safe_point,
            committed,
        )
        .expect("forked");
    let shared = *radix
        .node(node)
        .expect("a node")
        .blocks()
        .first()
        .expect("a block");
    let observed = radix.observe(node).expect("an observation");
    assert_eq!(
        radix.evict(&observed).expect_err("refused"),
        CacheRefusal::EntryStillHeld {
            held: EntryHold::Refcount,
            count: 1,
        }
    );

    // And the block the two share is not collectable while either of them leases it.
    assert_eq!(
        radix.collect_block(shared).expect_err("refused"),
        CacheRefusal::EntryStillHeld {
            held: EntryHold::BlockLease,
            count: 2,
        }
    );
    let child_observed = radix.observe(child).expect("an observation");
    radix.evict(&child_observed).expect("the child collects");
    assert_eq!(
        radix.collect_block(shared).expect_err("refused"),
        CacheRefusal::EntryStillHeld {
            held: EntryHold::BlockLease,
            count: 1,
        }
    );

    // Once the child is gone the parent collects, and its blocks go with it.
    let observed = radix.observe(node).expect("an observation");
    radix.evict(&observed).expect("the parent collects");
    assert!(radix.node(node).is_err());
    assert!(radix.block_leases(shared).is_err());
}

#[test]
fn a_prefix_lookup_is_authorised_before_it_is_a_hit() {
    let (_runtime, _backend, _handle, _representation, radix, node, _committed, _safe_point) =
        prefix_tree();
    let owner = tenant(7);
    let present = radix.node(node).expect("a node").fingerprint().clone();
    let absent = RadixCache::fingerprint_of(
        &[90_u32, 91, 92],
        &window(),
        WindowShift::none(),
        StateRange::of(0, 3).expect("a range"),
    )
    .expect("a fingerprint");
    assert_ne!(present, absent);

    // The owner finds its own prefix, and misses on one nobody computed.
    let hit = radix
        .lookup(&SharingPolicy::Disabled, owner, owner, &present)
        .expect("the owner may ask");
    assert_eq!(hit.hit().map(|found| found.node()), Some(node));
    assert_eq!(hit.alignment(), ResponseAlignment::Immediate);
    assert_eq!(
        radix
            .lookup(&SharingPolicy::Disabled, owner, owner, &absent)
            .expect("the owner may ask")
            .hit(),
        None
    );

    // A foreign tenant with no policy gets the same refusal for the prefix that is there and the
    // one that is not. If the two differed, the refusal would be the hit.
    let stranger = tenant(9);
    let for_present = radix
        .lookup(&SharingPolicy::Disabled, stranger, owner, &present)
        .map(|_| ())
        .expect_err("refused");
    let for_absent = radix
        .lookup(&SharingPolicy::Disabled, stranger, owner, &absent)
        .map(|_| ())
        .expect_err("refused");
    assert_eq!(for_present, for_absent);
    assert_eq!(
        for_present,
        CacheRefusal::CrossTenantLookup {
            holder: owner,
            asking: stranger,
        }
    );

    // Under an allowlist that does not name them, likewise: one refusal for both.
    let empty = SharingPolicy::SystemPrefixAllowlist {
        prefixes: BTreeSet::new(),
        alignment: ResponseAlignment::Aligned,
    };
    for fingerprint in [&present, &absent] {
        assert_eq!(
            radix
                .lookup(&empty, stranger, owner, fingerprint)
                .map(|_| ())
                .expect_err("refused"),
            CacheRefusal::PrefixNotOnAllowlist
        );
    }

    // The allowlisted prefix crosses, with the alignment the policy declares.
    let mut listed = BTreeSet::new();
    listed.insert(present.clone());
    listed.insert(absent.clone());
    let policy = SharingPolicy::SystemPrefixAllowlist {
        prefixes: listed,
        alignment: ResponseAlignment::Aligned,
    };
    let shared = radix
        .lookup(&policy, stranger, owner, &present)
        .expect("admitted");
    assert_eq!(shared.hit().map(|found| found.node()), Some(node));
    assert_eq!(shared.alignment(), ResponseAlignment::Aligned);
    // An allowlisted fingerprint nobody computed is an ordinary miss rather than a refusal, so the
    // refusal never carries presence either way.
    assert_eq!(
        radix
            .lookup(&policy, stranger, owner, &absent)
            .expect("admitted")
            .hit(),
        None
    );

    // And a node of another tenant's is not reachable by naming that tenant's own fingerprint under
    // a namespace the asker owns: the holder is what the tree is searched by.
    assert_eq!(
        radix
            .lookup(&SharingPolicy::Disabled, stranger, stranger, &present)
            .expect("a tenant may ask about its own space")
            .hit(),
        None
    );

    // Structurally: the authorisation runs before the tree is read.
    let source = code_only(include_str!("radix.rs"));
    let start = source.find("    pub fn lookup(").expect("lookup exists");
    let end = source[start..]
        .find("\n    fn confirm(")
        .expect("lookup ends")
        + start;
    let body = &source[start..end];
    let authorised = body.find("authorize(").expect("lookup authorises");
    let reads = body.find("self.nodes").expect("lookup reads the tree");
    assert!(
        authorised < reads,
        "lookup reads the tree before it decides whether it may"
    );
}

#[test]
fn a_stale_generation_loses() {
    let (runtime, backend, _handle, representation, mut radix, node, committed, safe_point) =
        prefix_tree();
    let (child, child_representation) = radix
        .fork(
            &runtime,
            &backend,
            &representation,
            node,
            safe_point,
            committed,
        )
        .expect("forked");
    let writer = runtime
        .open_writer(radix.node(child).expect("a node").state().id())
        .expect("a writer");

    // Two holders observe the same node.
    let first = radix.observe(child).expect("an observation");
    let second = radix.observe(child).expect("an observation");
    assert_eq!(first, second);

    // One of them writes, which moves the generation.
    radix
        .extend(
            &runtime,
            &backend,
            &child_representation,
            &first,
            &writer,
            &[18, 19],
            vec![9, 9],
        )
        .expect("the first holder writes");
    let now = radix.node(child).expect("a node").generation();
    assert_eq!(now, first.generation() + 1);

    // The other comes back with what it saw and loses, both when it would replace the node and
    // when it would remove it.
    let tokens = radix.tokens_of(child).expect("tokens");
    assert_eq!(
        radix
            .extend(
                &runtime,
                &backend,
                &child_representation,
                &second,
                &writer,
                &[20],
                vec![9],
            )
            .map(|_| ())
            .expect_err("refused"),
        CacheRefusal::EntryGenerationMoved {
            observed: second.generation(),
            active: now,
        }
    );
    assert_eq!(
        radix.evict(&second).expect_err("refused"),
        CacheRefusal::EntryGenerationMoved {
            observed: second.generation(),
            active: now,
        }
    );

    // Neither attempt changed anything.
    assert_eq!(radix.tokens_of(child).expect("tokens"), tokens);
    assert_eq!(radix.node(child).expect("a node").generation(), now);

    // A fresh observation wins.
    let fresh = radix.observe(child).expect("an observation");
    radix
        .extend(
            &runtime,
            &backend,
            &child_representation,
            &fresh,
            &writer,
            &[20],
            vec![9],
        )
        .expect("a current holder writes");
}

/// A state with eight positions published and a radix over a cache that holds only ten, so the
/// next append is the one that has to be refused.
#[allow(clippy::type_complexity)]
fn nearly_full_tree() -> (
    Arc<StateRuntime>,
    InMemoryStateBackend,
    LogicalStateHandle,
    StateRepresentationHandle,
    tenta_state::lease::StateWriterLease,
    RadixCache,
    crate::radix::PrefixNodeId,
    StateVersion,
) {
    let publisher = Arc::new(InMemoryVersionStore::new());
    let runtime = Arc::new(StateRuntime::new(publisher));
    let backend = InMemoryStateBackend::complete().expect("a backend");
    let handle = runtime
        .create(StateCreation {
            tenant: tenant(7),
            security_scope: SecurityScopeId::new(11).expect("a scope"),
            model: ModelVersionId::new(5).expect("a model"),
            request: RequestId::new(3).expect("a request"),
            kind: StateKind::KvCache,
            window: window(),
        })
        .expect("a state");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("a representation");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(8, vec![1, 2, 3, 4]).expect("an append"),
        )
        .expect("appended");
    let committed = runtime.published(handle.id()).expect("published");
    let mut radix = RadixCache::new(CacheGeometry::new(10, 4, 8, 4).expect("a geometry"));
    let node = radix
        .insert_root(
            &handle,
            committed,
            &[10, 11, 12, 13, 14, 15, 16, 17],
            &window(),
            WindowShift::none(),
        )
        .expect("a root");
    (
        runtime,
        backend,
        handle,
        representation,
        writer,
        radix,
        node,
        committed,
    )
}

#[test]
fn a_prefix_past_the_geometry_is_refused_before_the_append_publishes() {
    let (runtime, backend, handle, representation, writer, mut radix, node, committed) =
        nearly_full_tree();
    let observed = radix.observe(node).expect("an observation");

    // Eight tokens are in and three more would be eleven, in a cache of ten.
    assert_eq!(
        radix
            .extend(
                &runtime,
                &backend,
                &representation,
                &observed,
                &writer,
                &[18, 19, 20],
                vec![9, 9, 9],
            )
            .map(|_| ())
            .expect_err("refused"),
        CacheRefusal::Capacity(CapacityRefusal::PositionOutsideCache {
            position: 10,
            positions: 10,
        })
    );

    // The refusal cost nothing. The runtime published no version, so the node still names the one
    // the runtime holds and still holds the eight tokens it held.
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        committed
    );
    assert_eq!(radix.node(node).expect("a node").version(), committed);
    assert_eq!(radix.observe(node).expect("an observation"), observed);
    assert_eq!(
        radix.tokens_of(node).expect("tokens"),
        vec![10, 11, 12, 13, 14, 15, 16, 17]
    );

    // And the node is not wedged. This is the half that a bound checked after the publication
    // fails: the refused append would have spent version N + 1, the node would still expect N, and
    // this write — and every write after it — would lose the expected-version compare for ever.
    let published = radix
        .extend(
            &runtime,
            &backend,
            &representation,
            &observed,
            &writer,
            &[18, 19],
            vec![9, 9],
        )
        .expect("the tail that fits is written");
    assert_eq!(published, committed.successor().expect("a successor"));
    assert_eq!(
        radix.tokens_of(node).expect("tokens"),
        vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    );
}

#[test]
fn the_geometry_bound_precedes_the_publication_in_extend() {
    // The behavioural test above says the refusal costs nothing today. This one says the order it
    // depends on is the order the source has, so moving the bound back below the append is a
    // failure here rather than a defect discovered by the node that wedges.
    let source = code_only(include_str!("radix.rs"));
    let start = source.find("    pub fn extend(").expect("extend exists");
    let end = source[start..]
        .find("\n    pub fn acquire(")
        .map(|at| at + start)
        .expect("extend ends");
    let body = &source[start..end];
    let bound = body
        .find("self.geometry.span(")
        .expect("extend bounds the span it is about to write");
    let materialize = body
        .find("self.materialize_tail(")
        .expect("extend materialises a private tail");
    let publication = body
        .find(".append(backend,")
        .expect("extend publishes through the runtime");
    assert!(
        bound < materialize && bound < publication,
        "the geometry bound runs after the write or after the publication"
    );

    // What follows the publication is bookkeeping, and the version the runtime published is
    // adopted before any of it: a refusal below this point must never leave the node naming the
    // version the runtime has moved past.
    let adopt = body
        .find("current.version = published;")
        .expect("extend adopts the published version");
    let push = body
        .find("self.push_tokens(")
        .expect("extend pushes the tokens");
    assert!(
        publication < adopt && adopt < push,
        "the published version is adopted after the bookkeeping that follows it"
    );
}

#[test]
fn a_backend_rewriting_a_frozen_prefix_is_refused() {
    // The rule chapter 17.2 states and this crate maps: the backend may not modify the immutable
    // prefix in place. The witness has to be a backend that tries, so the fixture's appends claim
    // to start at the beginning of the state — indistinguishable from an honest one until a fork
    // has frozen a prefix.
    let publisher = Arc::new(InMemoryVersionStore::new());
    let runtime = Arc::new(StateRuntime::new(publisher));
    let rewriting = InMemoryStateBackend::complete()
        .expect("a backend")
        .rewriting_history();
    let handle = runtime
        .create(StateCreation {
            tenant: tenant(7),
            security_scope: SecurityScopeId::new(11).expect("a scope"),
            model: ModelVersionId::new(5).expect("a model"),
            request: RequestId::new(3).expect("a request"),
            kind: StateKind::KvCache,
            window: window(),
        })
        .expect("a state");
    let representation = runtime
        .materialize(&rewriting, &handle, &spec())
        .expect("a representation");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &rewriting,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(8, vec![1, 2, 3, 4]).expect("an append"),
        )
        .expect("appended");
    let committed = runtime.published(handle.id()).expect("published");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");

    let mut radix = RadixCache::new(CacheGeometry::new(1_024, 4, 8, 4).expect("a geometry"));
    let node = radix
        .insert_root(
            &handle,
            committed,
            &[10, 11, 12, 13, 14, 15, 16, 17],
            &window(),
            WindowShift::none(),
        )
        .expect("a root");
    radix
        .fork(
            &runtime,
            &rewriting,
            &representation,
            node,
            safe_point,
            committed,
        )
        .expect("forked");

    // Now the prefix is frozen, and the backend's claim to start at position zero is a rewrite of
    // it. The state runtime refuses, and the cache names the refusal rather than swallowing it.
    let observed = radix.observe(node).expect("an observation");
    let refusal = radix
        .extend(
            &runtime,
            &rewriting,
            &representation,
            &observed,
            &writer,
            &[18],
            vec![9],
        )
        .map(|_| ())
        .expect_err("a write into a frozen prefix is refused");
    assert_eq!(refusal, CacheRefusal::FrozenPrefixWrite { at: 0 });
    assert_eq!(refusal.to_string(), "position 0 is inside a frozen prefix");
    // And nothing was published: the node is where it was.
    assert_eq!(radix.node(node).expect("a node").version(), committed);
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        committed
    );
}

#[test]
fn window_policy_enters_prefix_fingerprint() {
    let tokens = [10_u32, 11, 12, 13];
    let range = StateRange::of(0, 4).expect("a range");
    let full = LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 4).expect("a window");
    let sliding = LayerWindowPolicies::uniform(ContextWindowPolicy::SlidingWindow { window: 2 }, 4)
        .expect("a window");

    let whole = RadixCache::fingerprint_of(&tokens, &full, WindowShift::none(), range)
        .expect("a fingerprint");
    let trimmed = RadixCache::fingerprint_of(&tokens, &sliding, WindowShift::none(), range)
        .expect("a fingerprint");
    assert_ne!(
        whole, trimmed,
        "the same tokens under a sliding window hit the full prefix"
    );

    let shifted = RadixCache::fingerprint_of(
        &tokens,
        &full,
        WindowShift::none().shift_by(2).expect("a shift"),
        range,
    )
    .expect("a fingerprint");
    assert_ne!(whole, shifted, "a shifted prefix hit the unshifted one");

    let evicted = RadixCache::fingerprint_of(
        &tokens,
        &full,
        WindowShift::none().evict_before(2).expect("an eviction"),
        range,
    )
    .expect("a fingerprint");
    assert_ne!(whole, evicted, "a trimmed prefix hit the full one");
    assert_ne!(
        shifted, evicted,
        "a shift and an eviction are the same prefix"
    );
}

// ---- entries ------------------------------------------------------------------------------------

fn entry(label: &str) -> (CacheKey, CacheEntry) {
    let world = world();
    let key = {
        let mut other = world.clone();
        other.insert(KeyDependency::GrammarDefinition, hash(label));
        key_of(CacheClass::Grammar, &other)
    };
    let body = format!("compiled {label}").into_bytes();
    let entry = CacheEntry::new(&key, body);
    (key, entry)
}

#[test]
fn entry_write_is_atomic_across_restart() {
    let store_of = EntryStore::default();
    let (previous_key, previous) = entry("first");
    let (next_key, next) = entry("second");

    // How many operations the publication takes, so every interruption point is covered.
    let mut counted = RecordingStore::new();
    store_of
        .publish(&mut counted, "grammar", &previous)
        .expect("published");
    let operations = counted.operations().len();
    assert!(operations >= 4);

    for stop in 0..=operations {
        let mut store = RecordingStore::new();
        store_of
            .publish(&mut store, "grammar", &previous)
            .expect("the first entry is published whole");
        let mut interrupted = store.restarted().interrupting_after(stop);
        let _ = store_of.publish(&mut interrupted, "grammar", &next);

        // The restart sees one of the two entries, whole. Never a prefix, never a mixture.
        let restarted = interrupted.restarted();
        let found = store_of
            .load(&restarted, "grammar")
            .expect("an entry that is there is readable")
            .expect("the previous entry is never lost");
        assert!(
            found == previous || found == next,
            "an interruption after {stop} operations left a third thing on the medium"
        );
        assert!(
            found.answers(&previous_key).expect("comparable")
                || found.answers(&next_key).expect("comparable")
        );
    }
}

/// A real file store that stops answering after a fixed number of operations.
///
/// Everything it does, the file store does: real files, a real `fsync` of the directory, a real
/// `rename` to install the name. The only thing added is the ability to die, which is what a
/// crash-recovery test needs and what a store cannot otherwise be asked to do. Recovery then reads
/// a store **reopened from the directory**, not this object.
struct InterruptingFileStore {
    inner: FileBlockStore,
    performed: usize,
    stop_after: usize,
}

impl InterruptingFileStore {
    fn open(root: &std::path::Path, stop_after: usize) -> Self {
        Self {
            inner: FileBlockStore::open(root).expect("a store"),
            performed: 0,
            stop_after,
        }
    }

    fn admit(&mut self) -> Result<(), StateRefusal> {
        if self.performed >= self.stop_after {
            return Err(StateRefusal::StoreInterrupted {
                after: self.performed,
            });
        }
        self.performed += 1;
        Ok(())
    }
}

impl BlockStore for InterruptingFileStore {
    fn write(&mut self, name: &str, bytes: &[u8]) -> Result<(), StateRefusal> {
        self.admit()?;
        self.inner.write(name, bytes)
    }

    fn barrier(&mut self) -> Result<(), StateRefusal> {
        self.admit()?;
        self.inner.barrier()
    }

    fn publish(&mut self, name: &str, bytes: &[u8]) -> Result<(), StateRefusal> {
        self.admit()?;
        self.inner.publish(name, bytes)
    }

    fn remove(&mut self, name: &str) -> Result<(), StateRefusal> {
        self.admit()?;
        self.inner.remove(name)
    }

    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, StateRefusal> {
        self.inner.read(name)
    }

    fn description(&self) -> String {
        self.inner.description()
    }
}

#[test]
fn entry_write_is_atomic_across_a_reopened_file_store() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let store_of = EntryStore::default();
    let (previous_key, previous) = entry("first");
    let (next_key, next) = entry("second");

    // How many operations a publication takes, so every interruption point is covered.
    let mut counted = RecordingStore::new();
    store_of
        .publish(&mut counted, "grammar", &previous)
        .expect("published");
    let operations = counted.operations().len();
    assert!(operations >= 4);

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let base =
        std::env::temp_dir().join(format!("tentaforge-cache-{}-{unique}", std::process::id()));

    for stop in 0..=operations {
        // A directory per interruption point, so nothing survives from the previous one.
        let root = base.join(format!("stop-{stop}"));
        {
            let mut store = FileBlockStore::open(&root).expect("a store");
            store_of
                .publish(&mut store, "grammar", &previous)
                .expect("the first entry is published whole");
        }
        {
            let mut dying = InterruptingFileStore::open(&root, stop);
            // The process died in the middle of the second publication. Its own result is discarded
            // on purpose: what the interrupted call returned is not what a restart can see, and the
            // assertion below is about what is on the medium.
            let _ = store_of.publish(&mut dying, "grammar", &next);
        }

        // A store reopened from the directory. Nothing in memory carries over: the bytes come off
        // the filesystem.
        let restarted = FileBlockStore::open(&root).expect("a store");
        let found = store_of
            .load(&restarted, "grammar")
            .expect("an entry that is there is readable")
            .expect("the previous entry is never lost");
        assert!(
            found == previous || found == next,
            "an interruption after {stop} operations left a third thing on the medium in {}",
            restarted.description()
        );
        assert!(
            found.answers(&previous_key).expect("comparable")
                || found.answers(&next_key).expect("comparable")
        );
        // And the staging name never holds the entry's own name's bytes half-written: whatever is
        // under `grammar` decoded above, whole.
        std::fs::remove_dir_all(&root).expect("the directory is this test's own");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn an_entry_that_does_not_check_out_is_refused() {
    let store_of = EntryStore::default();
    let (key, value) = entry("first");
    let encoded = store_of.encode(&value).expect("encoded");
    assert_eq!(store_of.decode(&encoded).expect("decoded"), value);
    assert!(value.answers(&key).expect("comparable"));

    // A body that changed on the medium.
    let mut flipped = encoded.clone();
    let last = flipped.len() - 40;
    flipped[last] ^= 0x01;
    assert_eq!(
        store_of.decode(&flipped).expect_err("refused"),
        CacheRefusal::EntryChecksumMismatch
    );

    // A record that stops before it ends. Every truncation, not one chosen truncation.
    for length in 1..encoded.len() {
        assert!(
            store_of.decode(&encoded[..length]).is_err(),
            "a record truncated to {length} bytes decoded"
        );
    }

    // A schema this build does not read.
    let other = EntryStore::with_schema(CACHE_ENTRY_SCHEMA_VERSION + 1);
    let written = other.encode(&value).expect("encoded");
    assert_eq!(
        store_of.decode(&written).expect_err("refused"),
        CacheRefusal::EntrySchemaMismatch {
            expected: CACHE_ENTRY_SCHEMA_VERSION,
            observed: CACHE_ENTRY_SCHEMA_VERSION + 1,
        }
    );

    // A class this build does not know is not a default.
    let mut unknown = encoded.clone();
    let code = (CacheClass::ALL.len() as u32 + 3).to_be_bytes();
    unknown[12..16].copy_from_slice(&code);
    assert!(matches!(
        store_of.decode(&unknown),
        Err(CacheRefusal::UnknownEntryClass { .. })
    ));
    assert_eq!(CacheClass::from_code(CacheClass::ALL.len() as u32), None);

    // And something that is not an entry at all.
    assert!(store_of.decode(b"not an entry, just bytes").is_err());
}

// ---- contiguous ---------------------------------------------------------------------------------

#[test]
fn contiguous_materialization_is_explicit() {
    let geometry = CacheGeometry::new(1_024, 2, 8, 256).expect("a geometry");
    let gather = BlockGather::over(geometry, 4, 2).expect("a gather");
    let cost = gather.cost().expect("a cost");
    assert_eq!(cost.blocks(), 4);
    assert_eq!(cost.copied_bytes(), 4 * 256 * 8 * 2);
    // The source blocks and the copy are resident together, which is the number a budget fails on.
    assert_eq!(cost.resident_bytes(), cost.copied_bytes() * 2);

    // A budget that does not admit the cost invalidates the placement rather than paying for it.
    assert_eq!(
        gather
            .materialize(cost.resident_bytes() - 1)
            .map(|_| ())
            .expect_err("refused"),
        CacheRefusal::MaterializationExceedsBudget {
            needed: cost.resident_bytes(),
            available: cost.resident_bytes() - 1,
        }
    );
    // A gather of more blocks than the cache holds is refused before anything is costed, and the
    // refusal names the block count and the cache.
    assert_eq!(
        BlockGather::over(geometry, geometry.blocks() + 1, 2)
            .map(|_| ())
            .expect_err("refused"),
        CacheRefusal::MaterializationBlocksOutsideCache {
            blocks: geometry.blocks() + 1,
            available: geometry.blocks(),
        }
    );

    let image = gather
        .materialize(cost.resident_bytes())
        .expect("materialised");
    assert_eq!(image.cost(), cost);
    let state = tenta_state::identity::StateId::new(3).expect("a state");
    let bound = image.bind(state, StateVersion::initial());
    assert_eq!(bound.state(), state);
    assert_eq!(bound.cost(), cost);

    // The result is not block-shared state and there is nowhere to record it as one: it carries no
    // logical handle, and the radix has no function that takes it.
    let contiguous = code_only(include_str!("contiguous.rs"));
    assert!(
        !contiguous.contains("LogicalStateHandle"),
        "a contiguous image carries a handle the radix would accept"
    );
    let radix = code_only(include_str!("radix.rs"));
    assert!(
        !radix.contains("BoundContiguous") && !radix.contains("ContiguousImage"),
        "the radix names a contiguous materialisation"
    );
}

// ---- classes ------------------------------------------------------------------------------------

#[test]
fn there_is_no_global_fingerprint() {
    // Seven classes, seven domains, and no domain shared by two of them.
    let domains: BTreeSet<&str> = CacheClass::ALL.iter().map(|class| class.domain()).collect();
    assert_eq!(domains.len(), CacheClass::ALL.len());

    // Every class declares at least one dependency, and no class declares them all.
    for class in CacheClass::ALL {
        let declared = class.dependencies();
        assert!(!declared.is_empty(), "{class} depends on nothing");
        assert!(
            declared.len() < KeyDependency::ALL.len(),
            "{class} depends on everything, which is a global fingerprint with extra steps"
        );
        // No duplicates inside a list.
        let unique: BTreeSet<_> = declared.iter().collect();
        assert_eq!(unique.len(), declared.len(), "{class} names one twice");
    }

    // Wire codes round-trip and an unknown one is nothing.
    for class in CacheClass::ALL {
        assert_eq!(CacheClass::from_code(class.code()), Some(*class));
    }
    for dependency in KeyDependency::ALL {
        assert_eq!(
            KeyDependency::from_code(dependency.code()),
            Some(*dependency)
        );
    }
}

/// The persisted class and dependency codes, pinned to the numbers already on the medium.
///
/// `code()` is the index in `ALL`, which is the order of the `named_set!` block, and that number is
/// written into every entry (`EntryStore::encode`) and into every key digest
/// (`CacheKey::seal`). Reordering a block therefore rewrites what data already written means, and
/// the entry checksum does not catch it because the checksum is computed over the same number that
/// is on disk. `from_code(class.code())` round-trips under any ordering, so it pins nothing. These
/// numbers do: a variant inserted, removed or moved breaks this test instead of the medium.
#[test]
fn wire_codes_are_pinned() {
    for (code, class) in [
        (0, CacheClass::Preprocessing),
        (1, CacheClass::TokenPrefix),
        (2, CacheClass::StateKv),
        (3, CacheClass::CompiledGraph),
        (4, CacheClass::KernelModule),
        (5, CacheClass::Autotune),
        (6, CacheClass::Grammar),
    ] {
        assert_eq!(
            class.code(),
            code,
            "the wire code of the {class} class moved"
        );
        assert_eq!(CacheClass::from_code(code), Some(class));
    }
    assert_eq!(
        CacheClass::ALL.len(),
        7,
        "a class was added or removed without a pinned code"
    );

    for (code, dependency) in [
        (0, KeyDependency::Weights),
        (1, KeyDependency::Architecture),
        (2, KeyDependency::Tokenizer),
        (3, KeyDependency::ChatTemplate),
        (4, KeyDependency::PreprocessorConfig),
        (5, KeyDependency::AdapterSet),
        (6, KeyDependency::PositionEncoding),
        (7, KeyDependency::EncodingPolicyRoot),
        (8, KeyDependency::NumericalLineageRoot),
        (9, KeyDependency::ErrorContract),
        (10, KeyDependency::StateSchemaVersion),
        (11, KeyDependency::ContextWindowPolicy),
        (12, KeyDependency::GraphShape),
        (13, KeyDependency::CompilerVersion),
        (14, KeyDependency::TargetFingerprint),
        (15, KeyDependency::DriverVersion),
        (16, KeyDependency::FirmwareVersion),
        (17, KeyDependency::KernelSource),
        (18, KeyDependency::AutotuneWorkload),
        (19, KeyDependency::GrammarDefinition),
        (20, KeyDependency::RuntimeSchemaVersion),
        (21, KeyDependency::SamplingParameters),
        (22, KeyDependency::PromptContent),
        (23, KeyDependency::InputHash),
        (24, KeyDependency::CompileOptions),
        (25, KeyDependency::CodegenArtifact),
        (26, KeyDependency::ShapeClass),
        (27, KeyDependency::DataLayout),
        (28, KeyDependency::ExecutionMode),
    ] {
        assert_eq!(
            dependency.code(),
            code,
            "the wire code of {dependency} moved, so every key digest holding it moved with it"
        );
        assert_eq!(KeyDependency::from_code(code), Some(dependency));
    }
    assert_eq!(
        KeyDependency::ALL.len(),
        29,
        "a dependency was added or removed without a pinned code"
    );

    // And the number that lands in the record is the pinned one, at the offset it lands at: eight
    // bytes of magic, four of schema version, then the class.
    let store = EntryStore::default();
    let entry = CacheEntry::new(&key_of(CacheClass::StateKv, &world()), b"a body".to_vec());
    let bytes = store.encode(&entry).expect("an encoded entry");
    assert_eq!(
        &bytes[12..16],
        &2_u32.to_be_bytes(),
        "the class code in the record is not the pinned one"
    );
}

/// A gather of rows of no bytes is refused for what is wrong with it.
///
/// It used to answer `MaterializationBlocksOutsideCache`, whose message — "a gather of 4 blocks
/// over a cache of 64" — describes a gather that would have been accepted, and whose fields say
/// nothing about the element size that was actually zero. A caller reading that handles the wrong
/// case.
#[test]
fn a_gather_of_elements_of_no_bytes_names_its_cause() {
    let geometry = CacheGeometry::new(1_024, 2, 8, 256).expect("a geometry");
    let blocks = 4;
    assert!(
        blocks <= geometry.blocks(),
        "the block count has to be legal, or this proves the other arm"
    );
    let refusal = BlockGather::over(geometry, blocks, 0)
        .map(|_| ())
        .expect_err("a row of no bytes is not a gather");
    assert_eq!(
        refusal,
        CacheRefusal::MaterializationElementOfNoBytes { blocks }
    );
    assert_eq!(
        refusal.to_string(),
        "a gather of 4 blocks whose elements are zero bytes"
    );
    // And it is not the block-count refusal, whose message would have been true of a legal gather.
    assert_ne!(
        refusal.to_string(),
        CacheRefusal::MaterializationBlocksOutsideCache {
            blocks,
            available: geometry.blocks(),
        }
        .to_string()
    );
}

/// **The identity table is byte-for-byte what the two engines built themselves.**
///
/// `TF-P02-054` stage two starts by moving the block table out of `kernels/chunk.rs` and
/// `kernels/schedule.rs`, where it stood twice. A move is only safe if the bytes are the same, so
/// this reproduces the loop both engines ran — `region * blocks_per_region + block.min(blocks - 1)`
/// over `blocks + 1` entries a row — and compares it against what [`BlockTable::identity`] answers.
///
/// The two engines reached `blocks_per_region` by different routes: the dense one rounded its
/// positions up to a whole number of blocks before building the geometry, the mixed one divided and
/// relied on its caller having rounded. Both are exercised below, and a geometry where the two
/// would have disagreed is refused rather than resolved silently.
#[test]
fn the_identity_block_table_is_what_both_engines_wrote_by_hand() {
    use crate::capacity::{BlockTable, CacheGeometry};

    for (positions, regions) in [(512usize, 1usize), (4096, 4), (16, 1), (32_768, 8)] {
        let geometry = CacheGeometry::new(positions, regions, 8, 16).expect("a geometry");
        let table = BlockTable::identity(geometry).expect("an identity table");

        let blocks = positions / 16;
        assert_eq!(table.blocks_per_region(), blocks);
        assert_eq!(table.row_entries(), blocks + 1);

        // The loop both engines ran, written out.
        let mut expected: Vec<u8> = Vec::new();
        for region in 0..regions {
            for block in 0..blocks + 1 {
                let physical = region * blocks + block.min(blocks - 1);
                expected.extend_from_slice(&(physical as u32).to_le_bytes());
            }
        }
        assert_eq!(table.to_le_bytes(), expected, "{positions} x {regions}");

        // And the row address both engines computed: `base + region * entries * 4`.
        for region in 0..regions {
            assert_eq!(
                table.row_offset_bytes(region).expect("a row"),
                region * (blocks + 1) * 4
            );
        }
        assert!(table.row_offset_bytes(regions).is_err());
    }
}

/// **A table whose entries a kernel cannot multiply is refused when it is built.**
///
/// The programs that read through this table turn an entry into a byte offset in one 32-bit
/// scalar — `entry * 32768` for a plane of half keys — so an entry at or past `2^17` wraps and the
/// read lands in another region. Nothing else in the stack checks it: the geometry is valid, the
/// offsets are `usize` and do not overflow, and the wrap happens on the device.
///
/// **Mutation.** Bound one region instead of the whole table, compare against the positions rather
/// than the blocks, or drop the check: this fails.
#[test]
fn a_table_wider_than_a_kernels_arithmetic_is_refused() {
    use crate::capacity::{BlockTable, CacheGeometry};

    // Sixteen regions of eight thousand one hundred and ninety-two blocks: the highest entry is
    // exactly the ceiling, so this is the largest table the kernels can address.
    let largest = CacheGeometry::new(8192 * 16, 16, 8, 16).expect("a geometry");
    assert_eq!(largest.blocks() * 16, BlockTable::MOST_ADDRESSABLE_BLOCKS);
    assert!(
        BlockTable::identity(largest).is_ok(),
        "the largest addressable table was refused"
    );
    // One more region of the same size is one block past it — and no single region is anywhere
    // near, which is why a bound on one region would not have caught this.
    let past = CacheGeometry::new(8192 * 16, 17, 8, 16).expect("a geometry");
    assert!(
        past.blocks() < BlockTable::MOST_ADDRESSABLE_BLOCKS,
        "this shape is meant to pass a per-region bound"
    );
    let refused = BlockTable::identity(past).expect_err("a table the kernels cannot address");
    assert!(
        format!("{refused}").contains("overflows at 139264"),
        "{refused}"
    );
}

/// A geometry whose positions are not a whole number of blocks is refused, because that is the one
/// shape the two engines would have answered differently — the dense one rounding up, the mixed one
/// down — and a table that is one block short of its region addresses the last positions of that
/// region as somebody else's.
#[test]
fn a_region_that_is_not_a_whole_number_of_blocks_is_refused() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let ragged = CacheGeometry::new(500, 2, 8, 16).expect("a geometry");
    assert!(BlockTable::identity(ragged).is_err());
    assert_eq!(
        ragged.blocks(),
        32,
        "rounding up would claim a block it has no positions for"
    );
    assert_eq!(
        500 / 16,
        31,
        "flooring would leave four positions unaddressable"
    );
}

/// **Regions growing in turn get a permutation that is not the identity, and never share a block.**
///
/// `TF-P02-054` stage two step three wires the pooled table into the dense engine with a pool the
/// size of the identity table, so nothing can fail to allocate and the memory does not change. That
/// makes the frozen-token run a weak test on its own: a **single** region growing from zero takes
/// blocks 0, 1, 2 … in order, which is exactly the identity table. It proves the mechanism does not
/// break; it does not prove the map became dynamic, because for that shape it did not.
///
/// The shape that does is several regions growing in turn, which is what a seated server is. Then
/// region 1 holds physical blocks the identity table would have given to region 0, and the two
/// properties that matter are here: the permutation **differs** from the identity, and no physical
/// block is in two rows. The second is the one that answers out of another request's cache if it
/// ever fails.
#[test]
fn regions_growing_in_turn_share_no_block_and_are_not_the_identity() {
    use crate::capacity::{BlockTable, CacheGeometry};
    use std::collections::HashMap;

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let identity = BlockTable::identity(geometry).expect("an identity table");
    let per_region = identity.blocks_per_region();
    let mut table =
        BlockTable::pooled(geometry, 4 * per_region).expect("a pool the size of the identity");

    // Round-robin growth: every region takes one more block, then every region takes another, which
    // is what four seats decoding side by side do to the pool.
    for round in 1..=3 {
        for region in 0..4 {
            table
                .map_through(region, round * 16)
                .expect("a pool this size cannot run out");
        }
    }

    let mut owner = HashMap::new();
    let mut differs = false;
    for region in 0..4 {
        for block in 0..3 {
            let physical = table
                .mapped(region, block)
                .expect("a block of this region")
                .expect("three blocks a region were asked for");
            if let Some((other_region, other_block)) = owner.insert(physical, (region, block)) {
                panic!(
                    "physical block {physical} is in region {region} block {block} and in region                      {other_region} block {other_block}: two requests address one block"
                );
            }
            let identical = identity
                .mapped(region, block)
                .expect("a block of this region")
                .expect("the identity maps everything");
            differs |= physical != identical;
        }
    }
    assert!(
        differs,
        "round-robin growth produced the identity permutation, so wiring this table proves nothing \
         the identity table did not already prove"
    );

    // And the blocks nobody reached are still unspent, which is what the pool is for.
    assert_eq!(
        table.free_blocks(),
        4 * per_region - 12,
        "twelve blocks were asked for and the rest must still be on the free list"
    );
}

/// **Under the identity table a region's prefix is one run, and that is what lets `runs` be wired.**
///
/// The prefix store copies a contiguous span of a region: forty layers times two streams, one
/// dispatch each. If asking the block table for the same span produced a dispatch per block, the
/// identity path — every shipped path today — would go from eighty packets to several thousand, at
/// four to six microseconds each against a copy that takes about four milliseconds. So the first
/// property is that nothing changes where nothing has changed.
///
/// The second is that a pooled table answers with the runs it really has, and the third is that a
/// caller cannot ask for blocks the region was never given: that request is the second road this
/// whole exercise is about, and it is refused rather than answered with somebody else's memory.
#[test]
fn a_regions_prefix_is_one_run_under_the_identity_and_its_own_runs_under_a_pool() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let identity = BlockTable::identity(geometry).expect("an identity table");
    let per_region = identity.blocks_per_region();

    // One run a region, starting where the linear arithmetic would have started. This is the
    // equality that makes the wiring a no-op on the identity path.
    for region in 0..4 {
        let runs = identity
            .runs(region, 0..per_region)
            .expect("the identity maps every block");
        assert_eq!(
            runs,
            vec![(
                u32::try_from(region * per_region).expect("a small index"),
                per_region
            )],
            "the identity table's region {region} is not one run of {per_region} blocks"
        );
    }

    // A pool handing blocks out in first-touch order: one region growing alone is still one run,
    // because the free list is popped in ascending order.
    let mut pooled = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
    pooled.map_through(0, 3 * 16).expect("three blocks");
    assert_eq!(
        pooled.runs(0, 0..3).expect("three blocks"),
        vec![(0, 3)],
        "a region growing alone should still be one run"
    );

    // Two regions growing in turn interleave, so each holds a set of one-block runs — and this is
    // the case the linear arithmetic gets wrong.
    let mut shared = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
    for round in 1..=3 {
        for region in 0..2 {
            shared
                .map_through(region, round * 16)
                .expect("a pool this size cannot run out");
        }
    }
    let first = shared.runs(0, 0..3).expect("three blocks");
    let second = shared.runs(1, 0..3).expect("three blocks");
    assert_eq!(first, vec![(0, 1), (2, 1), (4, 1)]);
    assert_eq!(second, vec![(1, 1), (3, 1), (5, 1)]);
    assert_ne!(
        first,
        vec![(0, 3)],
        "the interleaved region is being described as a contiguous span, which is the defect"
    );

    // The bytes add up to the same span either way: three blocks are three blocks.
    for runs in [&first, &second] {
        assert_eq!(runs.iter().map(|(_, count)| count).sum::<usize>(), 3);
    }

    // **A range that does not start at zero**, which is what a graft asks: a span landing at block
    // one of a region takes the blocks that region holds there, not the ones at its beginning.
    assert_eq!(
        shared.runs(0, 1..3).expect("blocks one and two"),
        vec![(2, 1), (4, 1)],
        "a range starting past zero is answered from its own start"
    );
    assert_eq!(
        identity.runs(1, 2..5).expect("three blocks of region one"),
        vec![(u32::try_from(per_region + 2).expect("a small index"), 3)],
        "the identity table answers a mid-region range with one run at its own offset"
    );
    assert_eq!(
        shared.runs(0, 2..2).expect("an empty range"),
        Vec::new(),
        "an empty range is empty rather than a refusal — the caller's own emptiness check"
    );

    // And a caller cannot ask for what the region does not hold, or invert the range.
    shared
        .runs(0, 0..4)
        .expect_err("a region holding three blocks has no fourth");
    // Built rather than written, because `2..1` as a literal is a lint and the point is that the
    // refusal is on the value, not on the spelling.
    let inverted = std::ops::Range {
        start: 2,
        end: 1_usize,
    };
    shared
        .runs(0, inverted)
        .expect_err("an inverted range is a refusal and not an empty answer");
    shared
        .runs(2, 0..1)
        .expect_err("a region nothing has mapped holds nothing");
    identity
        .runs(4, 0..1)
        .expect_err("a region outside the geometry");
}

/// **A position's elements through the map are its elements through the geometry, under the
/// identity.**
///
/// `CacheGeometry::offset(region, position)` is `region_base + position * row_elements`: the
/// region's linear base, the third and last shape of the second road this card is closing.
/// `BlockTable::position_elements` resolves the same position through the map instead.
///
/// The equality has to hold everywhere the linear road is used today, so it is checked for every
/// region of four geometries and at every place a block begins and ends — the boundaries are where
/// a block-based translation goes wrong, not the middle.
///
/// And the difference that is the point: a position in a block the region does not hold is a
/// **refusal** here where the linear road answers with an offset into whatever is there.
#[test]
fn a_positions_elements_are_the_geometrys_offset_under_the_identity() {
    use crate::capacity::{BlockTable, CacheGeometry};

    for (positions, regions, layers, block) in [
        (256, 2, 8, 16),
        (4096, 4, 8, 16),
        (512, 1, 8, 16),
        (1024, 8, 4, 32),
    ] {
        let geometry = CacheGeometry::new(positions, regions, layers, block).expect("a geometry");
        let table = BlockTable::identity(geometry).expect("an identity table");

        for region in 0..regions {
            let named = geometry.region(region).expect("a region of this geometry");
            // Every block boundary, the position before it, and the last position of the region.
            let mut probes = vec![0, positions - 1];
            let mut at = block;
            while at < positions {
                probes.push(at - 1);
                probes.push(at);
                at += block;
            }
            for position in probes {
                let linear = geometry
                    .offset(named, geometry.position(position).expect("a position"))
                    .expect("an offset");
                let mapped = table
                    .position_elements(region, position)
                    .expect("the identity maps every block");
                assert_eq!(
                    mapped, linear,
                    "{positions}x{regions}x{layers}x{block}: region {region} position {position} \
                     resolves through the map to a different element than through the geometry"
                );
            }
        }

        // A pooled region answers for what it holds and refuses the rest, where the linear road
        // would have answered with somebody else's offset.
        let per_region = table.blocks_per_region();
        let mut pooled =
            BlockTable::pooled(geometry, regions * per_region).expect("a pool of that size");
        pooled.map_through(0, block).expect("one block");
        assert!(pooled.position_elements(0, block - 1).is_ok());
        pooled
            .position_elements(0, block)
            .expect_err("a position in a block this region does not hold");
        pooled
            .position_elements(1, 0)
            .expect_err("a region nothing has mapped holds no position");
    }
}

/// **Mapping a region and sending its row: the decision, and the bytes, by value.**
///
/// This test exists because the engine's version of it had none. `NativePrefillEngine::row_for` is
/// the one place every dispatch is claimed to go through — it maps, sends the row back if it
/// changed, and only then answers with an address — and a critic deleted the mapping **and** the
/// write-back, leaving the address arithmetic alone. All one hundred and eighty-eight tests in that
/// crate passed. On hardware every dispatch would have read a row of `u32::MAX` and faulted.
///
/// The decision cannot live where it cannot be checked, so it lives here. Four properties:
///
/// 1. a region nothing has claimed maps, and the row that comes back is that region's row;
/// 2. asking again for the same positions changes nothing and sends nothing;
/// 3. growing past the block the region holds maps again and sends again;
/// 4. the offset is the region's own, so two regions do not overwrite each other's rows.
#[test]
fn mapping_a_region_answers_with_the_row_to_send_and_only_when_it_moved() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool of that size");

    // (1) A first claim maps and hands back the row.
    let mapped = table
        .map_and_row(1, 16)
        .expect("a pool this size cannot run out");
    let at = mapped.at();
    let row = mapped
        .to_send()
        .expect("a region nothing has claimed has to be mapped")
        .to_vec();
    assert_eq!(
        at,
        table.row_offset_bytes(1).expect("a region of this table"),
        "the row is offered at somebody else's offset"
    );
    // the block and its slack entry: every entry past them is `UNMAPPED` on a card that held the row before
    assert_eq!(row.len(), 2 * 4);
    assert_eq!(
        row,
        table.row_le_bytes(1).expect("a region of this table")[..row.len()],
        "the bytes offered are not this region's row"
    );

    // (2) The same claim again is not a second upload. This is the case that decides whether a
    // decode copies a row per token or not at all.
    assert_eq!(
        table.map_and_row(1, 16).expect("the same claim").to_send(),
        None,
        "asking for positions the region already holds sent the row again"
    );
    assert_eq!(
        table.map_and_row(1, 1).expect("a smaller claim").to_send(),
        None,
        "asking for fewer positions than the region holds sent the row again"
    );
    assert_eq!(
        table.map_and_row(1, 16).expect("the same claim").at(),
        at,
        "the offset moved on a call that changed nothing"
    );

    // (3) Growing past the block it holds maps again, and the row that comes back carries the new
    // block — which is the property the whole mechanism exists for.
    let grew = table
        .map_and_row(1, 17)
        .expect("a pool this size cannot run out");
    let grown = grew
        .to_send()
        .expect("one position past the first block is a second block");
    assert_eq!(grew.at(), at, "a region's row moved");
    assert_ne!(grown, row, "the row grew a block and came back unchanged");
    assert_eq!(
        table.mapped(1, 1).expect("a block of this region"),
        Some(1),
        "the second block was not actually taken from the pool"
    );

    // (4) A different region is offered at a different offset, so the two do not collide.
    let other = table
        .map_and_row(2, 16)
        .expect("a pool this size cannot run out")
        .at();
    assert_ne!(other, at, "two regions are offered the same row offset");
    assert_eq!(
        other,
        table.row_offset_bytes(2).expect("a region of this table")
    );

    // And a pool with nothing left refuses rather than answering `None`, which a caller would read
    // as "nothing to do".
    let mut tight = BlockTable::pooled(geometry, 1).expect("a pool of one block");
    tight.map_and_row(0, 16).expect("the one block");
    tight
        .map_and_row(1, 16)
        .expect_err("a second region cannot be mapped out of an empty pool");
}

/// **A region with any mapping carries no `UNMAPPED` entry the card can read.**
///
/// The property `BlockTable::SLACK_ENTRIES` claims and the pooled table did not have. The flash
/// attention computes the next tile's block as `next_position >> LOGKVBLOCK` at the bottom of its
/// loop and tests for a next tile afterwards, so the index it reads past the end is the region's
/// block count — three, for a region holding three of two hundred and fifty-six. Only the entry at
/// `blocks_per_region()` was being written, so every partially filled region named `u32::MAX` at
/// the index actually read.
///
/// It did not fault because the value is shifted into an address the kernel has already finished
/// with — an ISA property nothing in this tree asserts, and not one to rely on. This is the
/// assertion instead, over every mapping depth of four geometries.
#[test]
fn no_entry_a_kernel_can_read_names_a_block_the_region_does_not_hold() {
    use crate::capacity::{BlockTable, CacheGeometry, UNMAPPED};

    for (positions, regions, layers, block) in [
        (256, 2, 8, 16),
        (4096, 4, 8, 16),
        (512, 1, 8, 16),
        (1024, 8, 4, 32),
    ] {
        let geometry = CacheGeometry::new(positions, regions, layers, block).expect("a geometry");
        let per_region = BlockTable::identity(geometry)
            .expect("an identity table")
            .blocks_per_region();
        let mut table =
            BlockTable::pooled(geometry, regions * per_region).expect("a pool of that size");

        // A region nothing has asked for is a region no dispatch addresses, and it is the one place
        // `UNMAPPED` may stand.
        assert_eq!(
            table.card_entry(0, 0).expect("an entry"),
            UNMAPPED,
            "a region with no mapping should carry the sentinel"
        );

        for depth in 1..=per_region {
            table
                .map_through(0, depth * block)
                .expect("a pool this size cannot run out");
            let held = table
                .mapped(0, depth - 1)
                .expect("a region")
                .expect("the highest block asked for");
            for at in 0..=per_region {
                let entry = table.card_entry(0, at).expect("an entry of this row");
                if at <= depth {
                    assert_ne!(
                        entry, UNMAPPED,
                        "{positions}x{regions}x{layers}x{block}: entry {at} of a region holding \
                         {depth} blocks is `UNMAPPED`, and the kernel reads index {depth}"
                    );
                }
                if at == depth {
                    assert_eq!(
                        entry, held,
                        "the slack entry past the region's {depth} blocks does not repeat its highest"
                    );
                }
                if at > depth {
                    assert_eq!(
                        entry, UNMAPPED,
                        "entry {at} past the slack of a region holding {depth} blocks names a block"
                    );
                }
            }
        }
    }
}

/// **A release gives back exactly the blocks it was given: same count, no block twice.**
///
/// The tail of a mapped row repeats a block the region already holds, so a release that read the
/// entries rather than the region's prefix would push one physical block onto the free list once
/// per entry of the tail — two hundred and fifty-three extra copies of block zero for a region
/// holding three. Two regions would then be handed the same block, which is the failure the whole
/// table exists to prevent.
#[test]
fn a_release_returns_the_pool_it_was_given_and_no_block_twice() {
    use crate::capacity::{BlockTable, CacheGeometry};
    use std::collections::BTreeSet;

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let pool = 4 * per_region;
    let mut table = BlockTable::pooled(geometry, pool).expect("a pool of that size");

    for round in 1..=3 {
        for region in 0..4 {
            table
                .map_through(region, round * 16)
                .expect("a pool this size cannot run out");
        }
    }
    assert_eq!(table.free_blocks(), pool - 12);

    for region in 0..4 {
        table.release(region).expect("a region of this table");
    }
    assert_eq!(
        table.free_blocks(),
        pool,
        "a release gave back a different number of blocks than the mappings took"
    );

    // Every block, once. The whole pool has to be re-mappable afterwards, which it cannot be if the
    // free list holds duplicates: the count would be right and the contents would not.
    let mut seen = BTreeSet::new();
    for region in 0..4 {
        table
            .map_through(region, per_region * 16)
            .expect("the whole pool is free again");
        for block in 0..per_region {
            let physical = table
                .mapped(region, block)
                .expect("a block of this region")
                .expect("the whole region was mapped");
            assert!(
                seen.insert(physical),
                "physical block {physical} was handed to two regions after a release"
            );
        }
    }
    assert_eq!(seen.len(), pool, "the pool did not come back whole");
    assert_eq!(table.free_blocks(), 0);
}

/// **A reservation keeps other regions out of the blocks it promised, and releasing it does not
/// give back what the region holds.**
///
/// **Mutation.** Let a region grow into another's promise, count a region's own promise against
/// it, or have a release give back mapped blocks: this fails.
#[test]
fn a_reservation_keeps_other_regions_out_of_what_it_promised() {
    use crate::capacity::{BlockTable, CacheGeometry, CapacityRefusal};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 20).expect("a pool of twenty");
    table.reserve(0, 256).expect("sixteen of twenty");
    assert_eq!(table.room_for(1).expect("a region"), 4);
    // A promise past the window is the whole region: the same sixteen, not a refusal.
    table
        .reserve(0, 4096)
        .expect("a promise past the window is clamped to the region");
    assert_eq!(table.room_for(1).expect("a region"), 4);
    assert_eq!(
        table.reserve(1, 128),
        Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 4 }),
        "a promise larger than what the others left was granted"
    );
    table
        .map_through(1, 64)
        .expect("four blocks fit beside the promise");
    assert_eq!(
        table.map_through(1, 80),
        Err(CapacityRefusal::PoolExhausted { wanted: 1, free: 0 }),
        "a region grew into blocks another was promised"
    );
    table
        .map_through(0, 256)
        .expect("the promised region takes what it was promised");
    assert_eq!(table.free_blocks(), 0);

    // Released: the region keeps what it mapped, so there is still no room.
    table.reserve(0, 0).expect("a release");
    assert_eq!(table.room_for(1).expect("a region"), 0);
    assert_eq!(table.truncate(0, 0).expect("a region"), 16);
    assert_eq!(table.room_for(1).expect("a region"), 16);
    // Another region takes four, leaving twelve: exactly the twelve region 1 lacks of sixteen. A
    // promise measured gross — sixteen, not net of the four it holds — is refused here.
    table
        .map_through(3, 64)
        .expect("four blocks for another region");
    table
        .reserve(1, 256)
        .expect("region 1 holds four, and the twelve left are the twelve it lacks");
    assert_eq!(
        table.room_for(2).expect("a region"),
        0,
        "a promise was not counted net of what its region already holds"
    );
    // And with room to show it: region 3 gives its four back, and region 1's promise of sixteen
    // stands for twelve more, not sixteen.
    assert_eq!(table.held(1).expect("a region"), 4);
    assert_eq!(table.truncate(3, 0).expect("a region"), 4);
    assert_eq!(
        table.room_for(2).expect("a region"),
        4,
        "another region's promise was counted gross, not net of what it holds"
    );
}

/// **A truncation to nothing gives back the blocks and keeps the promise; only a release of the
/// promise gives the room back.**
///
/// Why a seat's release is both calls (`LoadedModel::release_seat` on AMD, the default
/// `ModelStepExecutor::release_seat` in serving): the AMD release was a truncation to zero alone,
/// and the released seat went on holding its promised blocks against every other seat of the pool.
///
/// **Mutation.** Have `truncate` clear the promise, or `reserve(_, 0)` keep it: this fails.
#[test]
fn a_truncation_to_nothing_keeps_the_promise_and_only_its_release_gives_the_room_back() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 20).expect("a pool of twenty");
    table.reserve(0, 256).expect("sixteen of twenty");
    table.map_through(0, 64).expect("four of them mapped");
    assert_eq!(table.truncate(0, 0).expect("a region"), 4);
    assert_eq!(
        table.room_for(1).expect("a region"),
        4,
        "a truncation to nothing gave back the promise as well as the blocks"
    );
    table.reserve(0, 0).expect("a release");
    assert_eq!(
        table.room_for(1).expect("a region"),
        20,
        "a released promise still stood against the other regions"
    );
}

/// **A pool's buffer is its blocks plus the slack, and a pool of every block is the whole cache.**
///
/// **Mutation.** Drop the slack, count slack in blocks rather than rows, or multiply by the regions:
/// this fails.
#[test]
fn a_pools_elements_are_its_blocks_plus_the_slack() {
    use crate::capacity::CacheGeometry;

    let geometry = CacheGeometry::new(1024, 4, 8, 16).expect("a geometry");
    assert_eq!(
        geometry
            .pool_elements_with_slack(256, 8)
            .expect("the whole pool"),
        geometry.elements_with_slack(8).expect("the whole cache"),
        "a pool of every block of every region is not the cache it replaces"
    );
    assert_eq!(
        geometry.pool_elements_with_slack(48, 8).expect("a pool"),
        (48 * 16 + 8) * 8
    );
}

/// **A pool smaller than its regions refuses a claim by name, spends nothing, and serves it once a
/// region gives blocks back.**
///
/// The whole point of a pool: its size is a budget an operator declares, not `regions × positions`.
/// Until now every pool in this tree was the whole product, so the refusal below was unreachable
/// from any caller — this is the first time it is exercised with a pool that can actually run dry.
///
/// **Mutation.** Refuse with `PositionOutsideCache` (the old variant), pop as it goes, or count the
/// pool from `free` alone: this fails.
#[test]
fn a_pool_smaller_than_its_regions_refuses_by_name_and_spends_nothing() {
    use crate::capacity::{BlockTable, CacheGeometry, CapacityRefusal};

    // Four regions of sixteen blocks, and a pool of twenty — a third of the product.
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 20).expect("a pool of twenty");
    assert_eq!(table.pool_blocks(), 20);

    table.map_through(0, 256).expect("one whole region");
    assert_eq!(table.free_blocks(), 4);
    assert_eq!(
        table.map_through(1, 128),
        Err(CapacityRefusal::PoolExhausted { wanted: 8, free: 4 }),
        "a claim the pool cannot hold is refused by name"
    );
    assert_eq!(table.free_blocks(), 4, "a refused claim spent blocks");
    assert_eq!(table.mapped(1, 0).expect("a block"), None);
    assert_eq!(
        table.pool_blocks(),
        20,
        "a refusal changed the size of the pool"
    );
    assert_eq!(
        CapacityRefusal::PoolExhausted { wanted: 8, free: 4 }.to_string(),
        "the block pool has 4 free blocks and this claim needs 8"
    );

    // Region 0 keeps half and region 1's claim now fits.
    assert_eq!(table.truncate(0, 128).expect("a region"), 8);
    table.map_through(1, 128).expect("room came back");
    assert_eq!(table.free_blocks(), 4);
    assert_eq!(table.pool_blocks(), 20);
}

/// **One row's bytes are that row's bytes of the whole table.**
///
/// A pooled table changes one row per mapping, and the engine writes back that row alone rather
/// than re-uploading the table. Two roads to the same bytes is two places the layout can drift, and
/// a drift here is a card reading a row that starts at the wrong entry — so the equality is pinned
/// rather than assumed, for every region of four geometries and for a table that has been mapped
/// unevenly rather than one that is still all-unmapped.
#[test]
fn a_rows_bytes_are_the_rows_bytes_of_the_whole_table() {
    use crate::capacity::{BlockTable, CacheGeometry};

    for (positions, regions, layers, block) in [
        (512, 1, 8, 16),
        (4096, 4, 8, 16),
        (256, 4, 8, 16),
        (32768, 8, 4, 32),
    ] {
        let geometry = CacheGeometry::new(positions, regions, layers, block).expect("a geometry");

        // Both shapes: the identity table, and a pooled one mapped to a different depth per region
        // so no two rows are alike and a misplaced offset cannot land on an equal row by accident.
        let identity = BlockTable::identity(geometry).expect("an identity table");
        let mut pooled = BlockTable::pooled(geometry, regions * identity.blocks_per_region())
            .expect("a pool the size of the identity table");
        for region in 0..regions {
            pooled
                .map_through(region, block * (region + 1))
                .expect("a pool this size cannot run out");
        }

        for table in [&identity, &pooled] {
            let whole = table.to_le_bytes();
            for region in 0..regions {
                let at = table
                    .row_offset_bytes(region)
                    .expect("a region of this table");
                let row = table.row_le_bytes(region).expect("a region of this table");
                assert_eq!(
                    row.len(),
                    table.row_entries() * 4,
                    "a row is every entry of the row and nothing else"
                );
                assert_eq!(
                    &whole[at..at + row.len()],
                    row.as_slice(),
                    "region {region} of {positions}x{regions}x{layers}x{block}: the row written \
                     back alone is not the row the whole-table upload would have carried"
                );
            }
        }

        identity
            .row_le_bytes(regions)
            .expect_err("a region outside the geometry has no row");
    }
}

/// **A pooled table maps nothing until it is asked, and then maps exactly enough.**
///
/// `TF-P02-054` stage two: the memory behind the identity table is a product of four numbers a
/// caller chose — regions × positions × layers × two — and every position of every region is cut
/// whether or not a request reaches it. A pooled table is what makes it a function of the blocks in
/// flight instead.
#[test]
fn a_pooled_table_spends_a_block_when_a_region_reaches_it() {
    use crate::capacity::{BlockTable, CacheGeometry};

    // Four regions of sixteen blocks each, over a pool of twenty — half of what the identity table
    // would have taken, which is the whole point.
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 20).expect("a pooled table");
    assert_eq!(table.blocks_per_region(), 16);
    assert_eq!(table.free_blocks(), 20);
    assert_eq!(table.mapped(0, 0).expect("a region"), None);

    // A prompt of a hundred positions is seven blocks, and seven is what it costs.
    table.map_through(0, 100).expect("a hundred positions");
    assert_eq!(table.free_blocks(), 13);
    for block in 0..7 {
        assert!(table.mapped(0, block).expect("a region").is_some());
    }
    assert_eq!(table.mapped(0, 7).expect("a region"), None);

    // Growing the same region pays for the difference and nothing more.
    table.map_through(0, 160).expect("a hundred and sixty");
    assert_eq!(table.free_blocks(), 10);
    // And asking again for what it already holds costs nothing.
    table.map_through(0, 160).expect("the same again");
    assert_eq!(table.free_blocks(), 10);

    // A second region takes its own blocks, and they are not the first region's.
    table.map_through(1, 100).expect("a second region");
    assert_eq!(table.free_blocks(), 3);
    let first: Vec<u32> = (0..10)
        .filter_map(|block| table.mapped(0, block).expect("a region"))
        .collect();
    let second: Vec<u32> = (0..7)
        .filter_map(|block| table.mapped(1, block).expect("a region"))
        .collect();
    for block in &second {
        assert!(!first.contains(block), "two regions hold block {block}");
    }

    // **The pool runs out, and that is a refusal that spends nothing.** The first implementation
    // popped as it went and refused when the pool ran dry, leaving the blocks it had already taken
    // mapped into a row the caller was told it could not have — so the `release` below returned
    // ten instead of thirteen. Both halves are checked: the refusal, and that the free list did not
    // move.
    let before = table.free_blocks();
    let refused = table
        .map_through(2, 100)
        .expect_err("a pool of twenty holds twenty");
    // Named as what it is. It said "position 100 is outside a cache of 256 positions" — true of
    // nothing here: position 100 is inside the region, and what ran out was the pool.
    assert_eq!(
        refused,
        crate::capacity::CapacityRefusal::PoolExhausted { wanted: 7, free: 3 },
        "{refused}"
    );
    assert_eq!(
        table.free_blocks(),
        before,
        "a refused mapping spent blocks anyway"
    );
    assert_eq!(table.mapped(2, 0).expect("a region"), None);

    // Releasing a region returns exactly what it held.
    table.release(0).expect("a region");
    assert_eq!(table.free_blocks(), 13);
    assert_eq!(table.mapped(0, 0).expect("a region"), None);
    // And now the third region fits.
    table
        .map_through(2, 100)
        .expect("the blocks the first gave back");
    assert_eq!(table.free_blocks(), 6);
}

/// **The slack entry follows the last mapped block, and every entry past it is `UNMAPPED`**: the read past the end the
/// flash attention performs (the entry `needed`, one past what a dispatch walks) lands on the region's own last block,
/// and nothing past [`BlockTable::SLACK_ENTRIES`] names any block, so a read past the bound no kernel makes is a read
/// of `u32::MAX`'s block, past the pool, never another region's block.
///
/// **Mutation caught:** a tail left to the window's end (every entry repeated, the cost the bound removes), a slack
/// entry not at the held count, or a shrink of the row that leaves its old tail naming blocks.
#[test]
fn the_slack_entry_of_a_pooled_row_repeats_that_rows_last_block() {
    use crate::capacity::{BlockTable, CacheGeometry, UNMAPPED};

    let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 32).expect("a pooled table");
    table.map_through(0, 48).expect("three blocks");
    let last = table
        .mapped(0, 2)
        .expect("a region")
        .expect("a mapped block");
    // `card_entry` rather than `mapped`: the slack is not a holding of this region, it is what the card reads there.
    // `mapped` answers `None` for it, and must.
    assert_eq!(table.card_entry(0, 3).expect("the slack entry"), last);
    assert_eq!(table.mapped(0, 3).expect("a region"), None);
    for block in 4..=table.blocks_per_region() {
        assert_eq!(
            table.card_entry(0, block).expect("an entry of this row"),
            UNMAPPED,
            "entry {block} past the slack of a region holding three blocks names a block"
        );
    }

    // **And it does not follow a shrink of the ask.** A caller asking for fewer positions than the region already
    // holds must not move the slack backwards: the blocks above are still mapped.
    table.map_through(0, 16).expect("less than it holds");
    assert_eq!(table.card_entry(0, 3).expect("the slack entry"), last);

    // It follows growth rather than staying where it was.
    table.map_through(0, 96).expect("six blocks");
    let grown = table
        .mapped(0, 5)
        .expect("a region")
        .expect("a mapped block");
    assert_eq!(table.card_entry(0, 6).expect("the slack entry"), grown);
    assert_eq!(table.card_entry(0, 7).expect("past the slack"), UNMAPPED);

    // And a cut clears the old tail: past the new slack nothing names a block.
    table.truncate(0, 32).expect("two blocks kept");
    let kept = table
        .mapped(0, 1)
        .expect("a region")
        .expect("a mapped block");
    assert_eq!(table.card_entry(0, 2).expect("the slack entry"), kept);
    for block in 3..=table.blocks_per_region() {
        assert_eq!(table.card_entry(0, block).expect("an entry"), UNMAPPED);
    }
}

/// **A card that lands only the bytes each change hands back holds the table's whole rows**: a row is sent through the
/// farther of its old and new ends ([`BlockTable::SLACK_ENTRIES`] past the held blocks), and every entry past both was
/// `UNMAPPED` before and is after. A card buffer uploaded whole once (as every backend's is, from
/// [`BlockTable::to_le_bytes`]) and written with each change's bytes at its offset equals the whole table after every
/// growth, cut, head drop and release of several regions.
///
/// **Mutation caught:** bytes cut at the new end alone (a shrink leaves the old tail naming given-back blocks on the
/// card), a tail filled past the slack but not sent, or an end not tracked across a cut that cleared the row piecewise.
#[test]
fn a_card_written_with_each_changed_row_holds_the_whole_table() {
    use crate::capacity::{BlockTable, CacheGeometry, MappedRow};

    let geometry = CacheGeometry::new(512, 3, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 96).expect("a pool");
    let mut card = table.to_le_bytes();
    let land = |card: &mut Vec<u8>, row: &MappedRow| {
        if let Some(bytes) = row.to_send() {
            card[row.at()..row.at() + bytes.len()].copy_from_slice(bytes);
        }
    };
    let steps: [(&str, usize, usize); 12] = [
        ("map", 0, 40),
        ("map", 1, 300),
        ("map", 0, 200),
        ("cut", 1, 33),
        ("map", 2, 512),
        ("drop", 0, 3),
        ("map", 0, 260),
        ("cut", 2, 0),
        ("map", 1, 480),
        ("cut", 0, 16),
        ("drop", 1, 20),
        ("cut", 1, 0),
    ];
    for (step, region, amount) in steps {
        match step {
            "map" => {
                table.reserve(region, amount).expect("promised");
                let row = table.map_and_row(region, amount).expect("mapped");
                land(&mut card, &row);
            }
            "cut" => {
                let (row, _) = table.truncate_and_row(region, amount).expect("cut");
                land(&mut card, &row);
            }
            _ => {
                let (row, _) = table.drop_head(region, amount).expect("dropped");
                land(&mut card, &row);
            }
        }
        assert_eq!(
            card,
            table.to_le_bytes(),
            "after {step} of region {region} by {amount} the card holds another table"
        );
    }
}

/// A pool larger than the rows can address is refused: a block nothing can name is a block nobody
/// can account for.
#[test]
fn a_pool_wider_than_the_table_can_address_is_refused() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
    BlockTable::pooled(geometry, 32).expect("exactly what the rows address");
    assert!(BlockTable::pooled(geometry, 33).is_err());
}

/// **A row that did not move is not re-sent, and one that did is.**
///
/// The engines keep a copy of this table in device memory. A caller that re-uploaded on every
/// mapping call would copy a row per token; one that never re-uploaded would dispatch against a map
/// the card does not hold. So `map_through` and `release` answer whether the row moved, and this
/// pins both answers — including the case that costs nothing and the case that only moves the slack
/// entry.
#[test]
fn a_mapping_says_whether_the_row_has_to_go_to_the_card_again() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 32).expect("a pooled table");

    // The first mapping of a row moves it.
    assert!(table.map_through(0, 48).expect("three blocks"));
    // Asking again for what it already holds moves nothing.
    assert!(!table.map_through(0, 48).expect("the same again"));
    // Asking for less than it holds moves nothing either.
    assert!(!table.map_through(0, 16).expect("less than it holds"));
    // Growing moves it, because both a new block and the slack entry change.
    assert!(table.map_through(0, 64).expect("a fourth block"));
    // A release of a mapped row moves it; a release of a row that holds nothing does not.
    assert!(table.release(0).expect("a mapped region"));
    assert!(!table.release(0).expect("a region that holds nothing"));
    assert!(!table.release(1).expect("a region never mapped"));
}

/// **A claim covers exactly the blocks the same call answers with.**
///
/// The pairing, by value, and it is the whole reason [`BlockTable::claim_runs`] exists. The two
/// halves used to sit side by side in `tenta-backend-amd`:
///
/// ```text
/// let blocks = graft_block_range(now_at, positions, block_positions);
/// if let Some(claim) = Claim::over(direction, &blocks, geometry)? { row_for(seat, claim)?; }
/// self.block_map.runs(seat, blocks)
/// ```
///
/// and a critic replaced the last line's argument with `0..blocks.len()`. All one hundred and
/// ninety tests of that crate stayed green while every graft landed at its region's beginning,
/// because nothing had ever checked that the range claimed and the range copied were the same
/// range — each call had a test, the pairing had none. It was one expression away from being
/// right and no expression away from being checkable.
///
/// **Mutation.** Claim `0..blocks.end - blocks.start` instead of `blocks`: the first assertion
/// fails, because the region then holds sixteen blocks and the runs name blocks thirty-two to
/// forty-eight. Ask `runs` for `0..blocks.len()` instead of `blocks`: the second fails, because the
/// runs then name the region's first sixteen blocks and the claim mapped through its forty-eighth.
#[test]
fn a_claim_covers_exactly_the_blocks_it_answers_with() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(1024, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool of that size");

    // A prefix restore: the region's first thirty-two blocks, claimed and copied.
    let (mapped, runs) = table
        .claim_runs(1, 0..32, true)
        .expect("a pool this size cannot run out");
    assert!(
        mapped.is_some(),
        "a claim that mapped a region from nothing did not offer the row to send"
    );
    assert_eq!(
        runs.iter().map(|(_, count)| count).sum::<usize>(),
        32,
        "the runs do not cover the blocks that were claimed"
    );

    // **The case the pairing exists for**: a graft landing past what the region holds. The claim
    // has to reach the *end* of the landing and the runs have to name the landing itself.
    let (mapped, runs) = table
        .claim_runs(1, 32..48, true)
        .expect("a pool this size cannot run out");
    assert!(
        mapped.is_some(),
        "a graft that mapped sixteen new blocks did not offer the row to send"
    );
    assert_eq!(
        runs.iter().map(|(_, count)| count).sum::<usize>(),
        16,
        "the runs do not cover the blocks the graft lands on"
    );
    // And the blocks they name are the ones the region holds at 32..48, not the ones at 0..16.
    let named: Vec<u32> = runs
        .iter()
        .flat_map(|(first, count)| (0..*count).map(move |step| first + step as u32))
        .collect();
    let held: Vec<u32> = (32..48)
        .map(|block| {
            table
                .mapped(1, block)
                .expect("a block of this region")
                .expect("a block the claim mapped")
        })
        .collect();
    assert_eq!(
        named, held,
        "the runs name blocks the region does not hold at the positions the copy writes"
    );
    let beginning: Vec<u32> = (0..16)
        .map(|block| {
            table
                .mapped(1, block)
                .expect("a block of this region")
                .expect("a block the first claim mapped")
        })
        .collect();
    assert_ne!(
        named, beginning,
        "the graft was answered with the region's first blocks, which is where a claim taken over \
         the span's length instead of the end of its landing puts it"
    );
}

/// **A capture claims nothing, so a region that was never given those blocks refuses.**
///
/// The other half of [`BlockTable::claim_runs`]'s `claiming`. Reading positions a region never held
/// is a bug, and a copy that quietly mapped itself something to read would answer a continuation
/// out of whatever the pool handed it. The engine found this the hard way — a restore on a fresh
/// region was refused with `position: 64, positions: 0`, by a device example rather than a test —
/// and it is the same refusal from the other direction.
///
/// **Mutation.** Map on a capture too: the first assertion stops being an error.
#[test]
fn a_capture_of_a_region_that_holds_nothing_is_refused_rather_than_mapped() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(1024, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool of that size");

    table
        .claim_runs(2, 0..32, false)
        .expect_err("a capture of a region holding nothing was answered rather than refused");
    assert_eq!(
        table.free_blocks(),
        4 * per_region,
        "a capture spent blocks out of the pool"
    );

    // Once something has claimed them, the same capture is answered — and still maps nothing.
    let _claimed = table
        .claim_runs(2, 0..32, true)
        .expect("a pool this size cannot run out");
    let spent = table.free_blocks();
    let (mapped, runs) = table
        .claim_runs(2, 0..32, false)
        .expect("a region that holds these blocks can be read");
    assert!(mapped.is_none(), "a capture offered a row to send");
    assert_eq!(runs.iter().map(|(_, count)| count).sum::<usize>(), 32);
    assert_eq!(
        table.free_blocks(),
        spent,
        "a capture spent blocks out of the pool"
    );
}

/// **A run of blocks spans the descriptor's own number of positions.**
///
/// `CacheGeometry::block_run_positions` is the blocks-to-positions multiply, moved here so that
/// `capacity_has_one_source` has one place to point at. It arrived with no test in this crate: a
/// mutation to `checked_mul(1)` left all forty-eight of these green and was caught only from
/// `tenta-backend-amd`, which is a public function of this crate guarded from another one.
///
/// **Mutation.** Multiply by one, by the region count, or add instead: this fails.
#[test]
fn a_run_of_blocks_spans_the_descriptors_own_positions() {
    use crate::capacity::CacheGeometry;

    let geometry = CacheGeometry::new(1024, 4, 8, 16).expect("a geometry");
    assert_eq!(geometry.block_run_positions(0).expect("no blocks"), 0);
    assert_eq!(geometry.block_run_positions(1).expect("one block"), 16);
    assert_eq!(geometry.block_run_positions(48).expect("a landing"), 768);
    assert_eq!(
        geometry.block_run_positions(64).expect("a whole region"),
        geometry.positions(),
        "a region's blocks do not span a region's positions"
    );
    // A wider block changes the answer, which is what makes this the descriptor's number and not a
    // constant somebody wrote twice.
    let wider = CacheGeometry::new(1024, 4, 8, 32).expect("a geometry with wider blocks");
    assert_eq!(wider.block_run_positions(1).expect("one block"), 32);
    // And it refuses rather than wrapping.
    assert!(
        geometry.block_run_positions(usize::MAX).is_err(),
        "a run of blocks that cannot be counted in positions answered with a number"
    );
}

/// **A region asked for more than it can hold is refused before a single block is spent.**
///
/// The bound at the top of [`BlockTable::map_through`] had no test on it. Removing it left all
/// fifty-one of these green — and it re-opens the failure the function's own comment records as
/// having been found and fixed once: without it the loop pops free blocks, writes them into
/// entries, and is refused later by `entry_index`, leaving a **partial mapping with `filled`
/// unadvanced**. Those blocks are then neither usable by the region nor returned by `release`,
/// because `release` gives back the prefix `filled` names.
///
/// So this checks both halves: the refusal, and that the pool is untouched afterwards.
///
/// **Mutation.** Turn the `needed > blocks_per_region()` bound into `if false`: the first
/// assertion still passes — it is refused further down — but the pool has lost blocks and the
/// second fails.
#[test]
fn a_region_asked_past_its_own_size_spends_nothing() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(1024, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool of that size");
    let pool = table.free_blocks();

    // One position past what a region can hold.
    table
        .map_through(2, geometry.positions() + 1)
        .expect_err("a region was mapped past its own size");
    assert_eq!(
        table.free_blocks(),
        pool,
        "a refused mapping spent blocks out of the pool; they are mapped into a row the caller \
         was told it could not have, and `release` gives back only the prefix"
    );
    assert_eq!(
        table.mapped(2, 0).expect("a block of this region"),
        None,
        "a refused mapping left an entry naming a block"
    );

    // And the region still works afterwards, which is what "spends nothing" has to mean.
    let _row = table
        .map_and_row(2, 16)
        .expect("a region refused once can still be mapped");
    assert_eq!(table.free_blocks(), pool - 1);
}

/// **An entry outside a region's row is a refusal, not the next region's row.**
///
/// [`BlockTable::entry_index`]'s upper bound was the one check in this file with no test on it, and
/// removing it left all fifty-two green. It matters because [`BlockTable::card_entry`] is public
/// and carries no `filled` guard of its own: without the bound, `region * row_entries + block`
/// simply runs on into the next region's row and `entries.get()` succeeds. `runs`, `mapped`,
/// `map_through` and `release` each bound themselves, so `card_entry` is the only caller that
/// leaks — a diagnostic rather than a dispatch, which is why this had gone unnoticed, and exactly
/// the cross-region read this whole type exists against.
///
/// **Mutation.** Turn the `block > blocks_per_region()` bound into `if false`, or widen it by one:
/// this fails.
#[test]
fn an_entry_past_a_regions_row_is_refused_rather_than_the_next_regions() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(1024, 4, 8, 16).expect("a geometry");
    let table = BlockTable::identity(geometry).expect("an identity table");
    let per_region = table.blocks_per_region();

    // The last block of a region, and the slack entry after it, are the row.
    assert!(
        table.card_entry(0, per_region - 1).is_ok(),
        "the last block of a region is not in its own row"
    );
    assert!(
        table.card_entry(0, per_region).is_ok(),
        "the slack entry the flash attention reads is not in the row"
    );

    // One past it is not, and neither is anything further: without the bound these answer with
    // region one's blocks.
    for block in [per_region + 1, per_region + 2, per_region * 2] {
        assert!(
            table.card_entry(0, block).is_err(),
            "block {block} of a region holding {per_region} was answered rather than refused; \
             under the identity that is the next region's row, and under a pool it is whichever \
             region happens to hold it"
        );
    }
    // And the last region cannot reach past the table at all.
    assert!(table.card_entry(3, per_region + 1).is_err());
}

/// **A truncated region gives back exactly the blocks above what it keeps, and its tail follows.**
///
/// `truncate` is what makes the pool recover anything at all: until it had a caller, a block once
/// mapped stayed mapped for the life of the process, so the memory was a function of every request
/// ever served on a seat. Four properties, by value:
///
/// 1. keeping one block of three gives back two, and the region then holds exactly the one;
/// 2. no entry of the row names a block the region gave back — the tail repeats the new last block,
///    because the flash attention reads one entry past the prefix and it must land on a block this
///    region still owns;
/// 3. asking to keep more than the region holds, or the same again, changes nothing;
/// 4. keeping nothing gives the whole prefix back and leaves a row of `UNMAPPED`.
///
/// **Mutation.** Give back `0..held` instead of `keep..held`; drop the `min(held)`; skip the tail
/// fill; leave `filled` where it was; round `positions` down instead of up; answer a count that is
/// not the number pushed: each fails here.
#[test]
fn a_truncated_region_gives_back_exactly_the_blocks_above_what_it_keeps() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let pool = 4 * per_region;
    let mut table = BlockTable::pooled(geometry, pool).expect("a pool of that size");

    table.map_through(1, 48).expect("three blocks");
    assert_eq!(table.free_blocks(), pool - 3);
    let first = table
        .mapped(1, 0)
        .expect("a block of this region")
        .expect("the first block is mapped");

    // (1) Keep the block position 16 ends in — the first — and give the other two back.
    assert_eq!(
        table.truncate(1, 16).expect("a region of this table"),
        2,
        "a truncation answered a count that is not what it gave back"
    );
    assert_eq!(
        table.free_blocks(),
        pool - 1,
        "a truncation kept or gave back the wrong number of blocks"
    );
    assert_eq!(table.mapped(1, 0).expect("a block"), Some(first));
    assert_eq!(table.mapped(1, 1).expect("a block"), None);
    assert_eq!(table.mapped(1, 2).expect("a block"), None);

    // Seventeen positions end in the second block, so keeping seventeen keeps two: a block is the
    // unit, and rounding down would hand back the block position 16 is written in.
    let mut rounding = BlockTable::pooled(geometry, pool).expect("a pool");
    rounding.map_through(0, 48).expect("three blocks");
    assert_eq!(rounding.truncate(0, 17).expect("a region"), 1);
    assert_eq!(rounding.free_blocks(), pool - 2);

    // (2) The slack entry past the prefix repeats the block it kept, and no entry past it names a block.
    assert_eq!(
        table.card_entry(1, 1).expect("the slack entry"),
        first,
        "the slack entry of a truncated row names a block the region gave back"
    );
    for block in 2..=per_region {
        assert_eq!(
            table.card_entry(1, block).expect("an entry of this row"),
            crate::capacity::UNMAPPED,
            "entry {block} of a truncated row names a block"
        );
    }

    // (3) Nothing to give back is not a change.
    assert_eq!(table.truncate(1, 16).expect("the same again"), 0);
    assert_eq!(
        table.truncate(1, 4096).expect("more than it holds"),
        0,
        "keeping more than a region holds took or gave something"
    );
    assert_eq!(table.free_blocks(), pool - 1);

    // (4) Keeping nothing gives the whole prefix back.
    assert_eq!(table.truncate(1, 0).expect("a region of this table"), 1);
    assert_eq!(table.free_blocks(), pool);
    for block in 0..=per_region {
        assert_eq!(
            table.card_entry(1, block).expect("an entry of this row"),
            u32::MAX,
            "a region that holds nothing still names block {block}"
        );
    }
}

/// **What one seat gives back is what the next seat is handed, and no block is held twice.**
///
/// The case the whole pool exists for, and the one no earlier test in this tree could reach: a
/// block leaving one region and arriving in another. Under a pool that never gave anything back,
/// every region's blocks were its own forever, so a defect that let two regions share a block
/// could only appear once blocks started moving — which is now.
///
/// It also produces a fragmented region on purpose: seat 1 ends up holding blocks that seat 0 used
/// to hold, interleaved with its own, which is the shape the copy plan's per-run refusals exist
/// for.
///
/// **Mutation.** Push the tail's repeats back as well as the prefix: a block reaches the free list
/// twice and two regions are handed it, and the ownership check fails.
#[test]
fn blocks_one_seat_gives_back_are_the_blocks_the_next_seat_is_handed() {
    use crate::capacity::{BlockTable, CacheGeometry};
    use std::collections::{BTreeMap, BTreeSet};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let pool = 4 * per_region;
    let mut table = BlockTable::pooled(geometry, pool).expect("a pool of that size");

    // Seat 0 grows to three blocks and then keeps only the first.
    table.map_through(0, 48).expect("three blocks");
    let given_back: BTreeSet<u32> = (1..3)
        .map(|block| {
            table
                .mapped(0, block)
                .expect("a block")
                .expect("mapped before the truncation")
        })
        .collect();
    assert_eq!(table.truncate(0, 16).expect("a region"), 2);

    // Seat 1 grows by two blocks and is handed exactly those two.
    table.map_through(1, 32).expect("two blocks");
    let handed: BTreeSet<u32> = (0..2)
        .map(|block| {
            table
                .mapped(1, block)
                .expect("a block")
                .expect("mapped by the growth")
        })
        .collect();
    assert_eq!(
        handed, given_back,
        "the blocks one seat gave back are not the blocks the next seat was handed"
    );

    // Grow every seat further and check no physical block is held by two of them.
    for region in 0..4 {
        table
            .map_through(region, 64)
            .expect("a pool this size cannot run out");
    }
    let mut owner: BTreeMap<u32, usize> = BTreeMap::new();
    for region in 0..4 {
        for block in 0..4 {
            let physical = table
                .mapped(region, block)
                .expect("a block")
                .expect("mapped by the growth");
            if let Some(other) = owner.insert(physical, region) {
                panic!("block {physical} is held by seat {other} and seat {region}");
            }
        }
    }
    assert_eq!(table.free_blocks(), pool - 16);
}

/// **A truncation answers with the row to send, and those are the row's own bytes.**
///
/// `truncate_and_row` is to giving blocks back what `map_and_row` is to taking them: the engine
/// has to put the changed row on the card, and the only address it gets is the one the call that
/// changed the row hands back.
///
/// **Mutation.** Answer `None` when the row moved, or send another region's bytes: this fails.
#[test]
fn a_truncation_answers_with_the_row_to_send_and_only_when_it_moved() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
    table.map_through(2, 48).expect("three blocks");
    table.map_through(3, 48).expect("three blocks");

    let (row, returned) = table
        .truncate_and_row(2, 16)
        .expect("a region of this table");
    assert_eq!(
        returned, 2,
        "the row and the count came from different truncations"
    );
    let sent = row
        .to_send()
        .expect("a truncation that gave blocks back moved the row")
        .to_vec();
    // through the farther of the old end (three blocks and the slack) and the new: the entries past it already were
    // `UNMAPPED` on the card
    assert_eq!(sent.len(), 4 * 4);
    assert_eq!(sent, table.row_le_bytes(2).expect("a row")[..sent.len()]);
    let whole = table.to_le_bytes();
    assert_eq!(
        &whole[row.at()..row.at() + sent.len()],
        sent.as_slice(),
        "the row offered is not where the whole-table upload would put region two"
    );
    assert_ne!(
        row.at(),
        table.truncate_and_row(3, 4096).expect("a region").0.at(),
        "two regions are offered the same row offset"
    );

    // Nothing more to give back: nothing to send.
    let (again, none) = table.truncate_and_row(2, 16).expect("the same again");
    assert!(
        again.to_send().is_none(),
        "a truncation that changed nothing sent the row again"
    );
    assert_eq!(none, 0);
}

/// **A give-back of a single block still moves the row, and `release` of one block says so.**
///
/// **Mutation.** Send the row only when more than one block went back, or have `release` answer
/// true only for more than one: this fails. The first survived every suite because the seat's next
/// prefill always re-sent the row anyway — a masking, not a guarantee.
#[test]
fn a_give_back_of_one_block_still_moves_the_row() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
    table.map_through(0, 32).expect("two blocks");
    let (row, returned) = table.truncate_and_row(0, 16).expect("a region");
    assert_eq!(returned, 1);
    assert!(
        row.to_send().is_some(),
        "a truncation that gave one block back did not send the row"
    );
    table.map_through(1, 16).expect("one block");
    assert!(
        table.release(1).expect("a region"),
        "releasing a region of one block reported that nothing moved"
    );
}

/// **A region cut back and grown again is as contiguous as it was.**
///
/// The pattern every warm seat follows: a request reuses a prefix, the seat gives back everything
/// above it, and the prefill of the new tail grows it again at once. The free list is a stack, and
/// the first version pushed the given-back blocks lowest first — so the regrowth popped them highest
/// first and a region of one run became a region of one run per block. A critic measured nine runs
/// where there had been one. Every copy of that region — a park, a restore — pays one dispatch per
/// run per layer, so this is a cost and not only a shape.
///
/// **Mutation.** Push `keep..held` in ascending order: the regrown region is several runs and this
/// fails.
#[test]
fn a_region_cut_back_and_grown_again_is_one_run() {
    use crate::capacity::{BlockTable, CacheGeometry};

    // One region of 56 blocks: 896 positions at 16 a block, the warm seat of the served probe.
    let geometry = CacheGeometry::new(1024, 1, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, per_region).expect("a pool of one region");
    table.map_through(0, 896).expect("fifty-six blocks");
    assert_eq!(
        table.runs(0, 0..56).expect("a held range").len(),
        1,
        "a region grown from a fresh pool is one run"
    );

    assert_eq!(table.truncate(0, 768).expect("a region"), 8);
    table
        .map_through(0, 896)
        .expect("the same fifty-six blocks again");
    assert_eq!(
        table.runs(0, 0..56).expect("a held range"),
        vec![(0, 56)],
        "cutting a region back and growing it again scattered its blocks"
    );
}

/// **The buffer a table names holds every block that table can hand out, and not one block more —
/// and carries exactly the headroom it was asked for.**
///
/// Two failures, one property. Cut the buffer from a **smaller** count than the pool and the table
/// hands the card a physical block index past the end of the allocation — a device write into
/// whatever follows. Cut it from a **larger** one and the pool saves nothing: cutting for
/// `regions × positions` beside a fitted pool is the `64.00 GiB` refusal `TF-P02-068` exists to
/// remove, and the engine is back to not starting.
///
/// **Why the free list and not the formula.** The engine's buffers are cut from
/// `BlockTable::cache_elements_with_slack`, and asserting that it equals
/// `geometry.pool_elements_with_slack(table.pool_blocks(), slack)` would restate its body. So this
/// asks the thing that actually decides: the pool is mapped dry, every physical index it handed out
/// is collected, and the buffer is required to reach the highest of them and to have no room for
/// one beyond. Halving the count fails the first; the whole product fails the second.
///
/// **Two geometries and two pools, because one of each proved too few.** With a single case a
/// critic wrote `blocks_per_region() + 3` and `pool_blocks().max(19)` — both wrong in general, both
/// right for that one geometry — and this passed. The cases below disagree about every number a
/// mutant could latch onto: `blocks_per_region`, `block_positions`, `row_elements` and the pool.
///
/// **And the slack, which is the parameter that had no test.** `slack_rows` was threaded through
/// `layer_kv_bytes` so the mixed engine's sixteen rows and the dense engine's eight stop being one
/// literal — and `0 * slack_rows` inside `cache_elements_with_slack` passed every suite, deleting
/// the headroom the flash attention reads into. The last assertion is a difference, not a copy of
/// the body: asking for `n` more rows has to move the answer by `n` rows and by nothing else.
#[test]
fn the_buffer_a_table_names_holds_every_block_it_can_hand_out_and_no_more() {
    use crate::capacity::{BlockTable, CacheGeometry};

    // (positions, regions, row_elements, block_positions, pool); `None` is the whole product,
    // resolved once the geometry is built.
    for (positions, regions, row, block, pool) in [
        (256usize, 4usize, 8usize, 16usize, Some(5usize)),
        (512, 3, 24, 8, Some(70)),
        // **The whole product, which `KvPoolSize::Whole` cuts for every one-shot command.** The
        // case this loop excluded by assertion — "a pool far smaller than the whole product is the
        // case this stage is for" — and a critic clamped the count one block below the product,
        // which is a device write past the end of the allocation for the highest block, with all
        // three suites green. It is the production cut for `run`, `bench`, `gate`, `sequential`,
        // `quality` and `batch`, so excluding it excluded most of what ships.
        (256, 4, 8, 16, None),
        // And a pool of one, the other end.
        (256, 4, 8, 16, Some(1)),
    ] {
        let geometry = CacheGeometry::new(positions, regions, row, block).expect("a geometry");
        let per_region = BlockTable::identity(geometry)
            .expect("an identity table")
            .blocks_per_region();
        let pool = pool.unwrap_or(regions * per_region);
        let mut table = BlockTable::pooled(geometry, pool).expect("a pool");

        // **First, in the state production asks it in: nothing mapped.**
        //
        // Both engines call this one line after `BlockTable::pooled`, before a single region has
        // claimed anything, and every assertion below runs on a table whose free list is SPENT. So
        // a body that agreed with `pool_blocks()` only once the blocks were handed out was
        // invisible: `self.filled.iter().sum()` — zero here, `pool` below — passed both suites and
        // would have cut a cache of nothing but headroom on the card. The size of the buffer cannot
        // depend on how much of the pool is currently claimed, so it is asked at both ends and
        // required to answer the same.
        let unmapped = table
            .cache_elements_with_slack(0)
            .expect("a buffer for a pool nothing has claimed yet");

        // Map every region as far as it will go, so the free list is spent and every block that can
        // ever be handed out has been.
        for round in 1..=per_region {
            for region in 0..regions {
                let _ = table.map_through(region, round * block);
            }
        }
        assert_eq!(table.free_blocks(), 0, "the pool is spent");
        assert_eq!(table.pool_blocks(), pool, "and every block is in some row");

        let mut highest = 0;
        for region in 0..regions {
            for held in 0..table.held(region).expect("a region of this table") {
                let physical = table
                    .mapped(region, held)
                    .expect("a region of this table")
                    .expect("a mapped block") as usize;
                highest = highest.max(physical);
            }
        }

        // What the card computes for the last block it can be told to read: the element after it.
        let block_elements = geometry.block_positions() * geometry.row_elements();
        let reached = (highest + 1) * block_elements;
        let cut = table
            .cache_elements_with_slack(0)
            .expect("the elements a buffer for this table holds");
        // **Equality, not a pair of inequalities.** They read `cut >= reached` and
        // `cut < reached + block_elements`, which leaves a whole block short of a block of slop —
        // enough for `slack_rows + 1` to hide in, since a row is a sixteenth of a block here. The
        // two sides are computed by different roads: `reached` from the highest physical index the
        // free list actually handed out, `cut` from the descriptor's own arithmetic. Requiring them
        // to meet is the check; anything less is a band.
        assert_eq!(
            cut, reached,
            "with no headroom the buffer must end exactly where the last block this table can hand \
             out ends: block {highest} ends at {reached} and the buffer holds {cut}. Short of it \
             the card writes past the allocation; past it is room for a block no claim can reach, \
             which is the whole-product cut the pool replaces"
        );

        assert_eq!(
            unmapped, cut,
            "the buffer a pool of {pool} needs changed when its blocks were claimed: production \
             asks this of a table that has mapped nothing"
        );

        // **The headroom is the caller's, and it is rows.** Asking for three more rows moves the
        // answer by three rows — not by none, and not by three of something else.
        for rows in [1usize, 3, 16] {
            assert_eq!(
                table
                    .cache_elements_with_slack(rows)
                    .expect("a buffer with headroom"),
                cut + rows * geometry.row_elements(),
                "{rows} rows of headroom over a pool of {pool}"
            );
        }
    }
}

/// **A pool is refused for what a pool can address, not for what an identity table would write.**
///
/// `BlockTable::pooled` opened by building `Self::identity(geometry)`, so it inherited that
/// constructor's ceiling: `regions * blocks_per_region > MOST_ADDRESSABLE_BLOCKS`. That product is
/// the highest entry an **identity** table writes; a pooled table's highest entry is `blocks - 1`.
/// The difference is not academic — it is `qwen38-27b` at its declared `262160` positions over
/// eight seats, which is `131_080` identity entries against a ceiling of `131_072`, refused with
/// `OffsetOverflow { at: 131080 }` while the pool it wanted was thirteen thousand blocks.
#[test]
fn a_pool_is_refused_for_its_own_blocks_and_not_the_identity_tables() {
    use crate::capacity::{BlockTable, CacheGeometry, CapacityRefusal};

    // The card's own case: eight seats, the declared window of the frozen profile, sixteen
    // positions a block. `262_160 / 16 = 16_385` blocks a region, `× 8 = 131_080`.
    let geometry = CacheGeometry::new(262_160, 8, 1024, 16).expect("a geometry");
    assert!(
        matches!(
            BlockTable::identity(geometry),
            Err(CapacityRefusal::OffsetOverflow { at: 131_080 })
        ),
        "the identity permutation over this geometry is past what a kernel can multiply, and that \
         refusal is still right for the identity"
    );
    let pool = BlockTable::pooled(geometry, 13_055).expect("a pool this card can hold");
    assert_eq!(pool.pool_blocks(), 13_055);
    assert_eq!(pool.blocks_per_region(), 16_385);

    // And the ceiling that does bind a pool still binds it: a pool of more blocks than the kernels
    // can address is refused, by its own number.
    assert!(
        matches!(
            BlockTable::pooled(geometry, BlockTable::MOST_ADDRESSABLE_BLOCKS + 1),
            Err(CapacityRefusal::OffsetOverflow { .. })
        ),
        "a pool past MOST_ADDRESSABLE_BLOCKS is an index the kernels wrap on"
    );
}

/// **One region growing from an empty pool takes the identity permutation, block for block.**
///
/// Why this is worth a test rather than a remark. Both engines now build `BlockTable::pooled` for
/// every command, including `KvPoolSize::Whole` — the one-shot commands, which used to get
/// `BlockTable::identity`. That is a change of *addressing* under `run`, `bench`, `gate`,
/// `sequential` and `quality`, and on the mixed engine no token has yet been produced through a
/// pooled table on the card, so "it is the same as what was measured" is a claim that needs a
/// reason rather than a hope.
///
/// The reason is the free list: `pooled` fills it `0..blocks` and pops from the end, so the first
/// region to claim takes physical `0, 1, 2, …` in order — which is exactly what
/// `identity` writes into region zero's row. A single-seat command has one region, so its
/// permutation *is* the identity and every dispatch reads what it read before.
///
/// **Two things this does not say.** It says nothing about more than one region — two regions
/// growing in turn interleave, which is the case
/// `regions_growing_in_turn_share_no_block_and_are_not_the_identity` covers and the case that is
/// still unmeasured on the card for the mixed engine. And it compares only the region's **mapped
/// prefix**: past it the two tables differ on purpose, because an identity row repeats the region's
/// last block where a pooled row repeats its highest *mapped* one. The read the flash attention
/// makes one tile past the history it folded lands on the first of those entries, so it reads a
/// different block than it did under an identity table — a block this region owns either way,
/// which is what `SLACK_ENTRIES` is for, but not the same bytes. Anything drawn from this test
/// about a one-shot command addressing exactly what it addressed before is true of the prefix and
/// not of the tail.
#[test]
fn one_region_growing_from_an_empty_pool_is_the_identity_over_what_it_maps() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let identity = BlockTable::identity(geometry).expect("an identity table");
    let per_region = identity.blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a whole pool");

    for through in 1..=per_region {
        table
            .map_through(0, through * 16)
            .expect("a whole pool cannot run out under one region");
        assert_eq!(table.held(0).expect("region zero"), through);
        for block in 0..through {
            assert_eq!(
                table.mapped(0, block).expect("region zero"),
                identity.mapped(0, block).expect("region zero"),
                "block {block} of a lone region moved when the table became a pool"
            );
        }
        // And what the card loads, repeats included, up to the region's own reach: past the mapped
        // prefix a pool repeats its highest mapped block where the identity repeats the region's
        // last, which is the tail fill and not a permutation.
        for block in 0..through {
            assert_eq!(
                table.card_entry(0, block).expect("region zero"),
                identity.card_entry(0, block).expect("region zero"),
                "the entry the card loads for block {block} moved when the table became a pool"
            );
        }
    }
}

/// **A window of a region's row starts whole entries into the row a mapping produced, and only
/// over blocks the region holds** (TF-P02-079: a packed encode's inputs attend over their own
/// blocks of one seat). It sends nothing, it names the same region, and a window past the mapped
/// prefix — including one whose read-past entry would leave the row — is refused.
///
/// **Mutation.** Offset the window by bytes instead of entries, drop the held-prefix check, or let
/// the window send a row: a row fails.
#[test]
fn a_window_of_a_row_starts_whole_entries_into_the_mapped_prefix() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 32).expect("a pool");
    let mapped = table.map_and_row(1, 64).expect("four blocks of region one");
    assert_eq!(table.held(1).expect("held"), 4);
    let window = table.window_row(1, 2, 2).expect("blocks two and three");
    assert_eq!(window.at(), mapped.at() + 2 * 4);
    assert_eq!(window.region(), 1);
    assert!(window.to_send().is_none());
    assert_eq!(
        table.window_row(1, 0, 4).expect("the whole prefix").at(),
        mapped.at()
    );
    assert!(table.window_row(1, 3, 2).is_err(), "past the mapped prefix");
    assert!(table.window_row(1, 1, 0).is_err(), "a window of nothing");
    assert!(
        table.window_row(0, 0, 1).is_err(),
        "a region that holds nothing"
    );
    assert!(
        table.window_row(2, 0, 1).is_err(),
        "a region outside the cache"
    );
}

/// **The pool's invariant with sharing (ADR-0052): `free + distinct held = pool`, a shared block goes
/// back only with its last holder, and a frozen block is never kept in part.**
///
/// Two seats map one published prefix; the publishing seat releases; the handle is dropped; the
/// attaching seat releases. After every step the free list plus the distinct blocks with a holder
/// is the whole pool, and no block is ever on the free list while a row maps it.
#[test]
fn shared_prefix_blocks_are_counted_once_and_freed_by_their_last_holder() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let pool = 32;
    let mut table = BlockTable::pooled(geometry, pool).expect("a pool");
    let check = |table: &BlockTable| {
        assert_eq!(
            table.pool_blocks(),
            pool,
            "free + distinct held is the pool"
        );
        for region in 0..4 {
            for block in 0..table.held(region).expect("a region") {
                let physical = table
                    .mapped(region, block)
                    .expect("a block")
                    .expect("a mapped block");
                assert!(table.holders(physical) >= 1, "a mapped block has a holder");
            }
        }
    };

    // Seat 0 writes 70 positions (five blocks) and publishes its first 64 (four blocks).
    table.map_through(0, 70).expect("room");
    let published = table.share(0, 4).expect("a share");
    assert_eq!(published.len(), 4);
    assert_eq!(table.frozen_positions(0).expect("a region"), 64);
    for physical in &published {
        assert_eq!(table.holders(*physical), 2, "the row and the handle");
    }
    check(&table);
    let free_before = table.free_blocks();

    // Seat 1 attaches the first three blocks: no free block is spent.
    let row = table.adopt(1, &published[..3]).expect("an attach");
    assert!(row.to_send().is_some(), "the attach moves the row");
    assert_eq!(table.free_blocks(), free_before);
    assert_eq!(table.held(1).expect("a region"), 3);
    assert_eq!(table.frozen_positions(1).expect("a region"), 48);
    // The slack entry past the attached prefix repeats its last block, as `map_through` leaves a row; nothing past it
    // names a block.
    assert_eq!(table.card_entry(1, 3).expect("an entry"), published[2]);
    assert_eq!(
        table.card_entry(1, 5).expect("an entry"),
        crate::capacity::UNMAPPED
    );
    // Seat 1 grows past the attach into a fresh private block.
    table.map_through(1, 60).expect("room");
    let private = table.mapped(1, 3).expect("a block").expect("mapped");
    assert!(
        !published.contains(&private),
        "the first write past a handle is a fresh block"
    );
    check(&table);

    // An attach into a seat holding anything is refused, with nothing changed.
    assert!(matches!(
        table.adopt(1, &published[..1]),
        Err(CapacityRefusal::RegionHoldsBlocks { region: 1, held: 4 })
    ));
    // A truncation keeping part of a frozen block is refused; a whole block is given back.
    assert!(matches!(
        table.truncate(1, 40),
        Err(CapacityRefusal::FrozenBlock {
            region: 1,
            block: 2
        })
    ));
    assert_eq!(
        table.truncate(1, 32).expect("a whole block"),
        1,
        "only the private block frees"
    );
    assert_eq!(table.frozen_positions(1).expect("a region"), 32);
    check(&table);

    // What each holder would free: seat 1 is the last holder of none of its two shared blocks
    // (seat 0 and the handle hold them too), seat 0 of its private fifth block only.
    assert_eq!(table.region_last_held(1).expect("a region"), 0);
    assert_eq!(table.region_last_held(0).expect("a region"), 1);
    assert_eq!(table.last_held_of(&published), 0);
    // The publisher releases: its private fifth block frees, the shared four stay.
    let free_before = table.free_blocks();
    table.release(0).expect("a release");
    assert_eq!(table.free_blocks(), free_before + 1);
    assert_eq!(
        table.cached_only_blocks(),
        2,
        "blocks 2 and 3 only the handle holds"
    );
    assert_eq!(
        table.last_held_of(&published),
        2,
        "dropping the handle frees exactly those"
    );
    check(&table);

    // The handle is dropped: what only it held frees; what seat 1 maps stays.
    assert_eq!(table.unshare(&published).expect("a drop"), 2);
    assert_eq!(table.cached_only_blocks(), 0);
    check(&table);
    // Giving back a reference twice is refused, with nothing changed.
    let free_before = table.free_blocks();
    assert!(table.unshare(&published).is_err());
    assert_eq!(table.free_blocks(), free_before);

    // The last holder releases: the pool is whole again.
    table.release(1).expect("a release");
    assert_eq!(table.free_blocks(), pool);
    check(&table);
}

/// **Sharing is refused on the identity table, and for blocks a region does not hold.**
#[test]
fn sharing_is_refused_where_it_cannot_be_counted() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(64, 2, 8, 16).expect("a geometry");
    let mut identity = BlockTable::identity(geometry).expect("an identity table");
    assert_eq!(
        identity.share(0, 1),
        Err(CapacityRefusal::SharingUnsupported)
    );
    let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
    table.map_through(0, 32).expect("room");
    assert!(matches!(
        table.share(0, 3),
        Err(CapacityRefusal::FrozenBlock {
            region: 0,
            block: 3
        })
    ));
    assert!(table.share(0, 0).is_err());
    assert_eq!(table.frozen_positions(0).expect("a region"), 0);
    // A block on the free list cannot be adopted: the free list could hand it to somebody else.
    let free = table.mapped(0, 1).expect("a block").expect("mapped") + 1;
    assert!(table.adopt(1, &[free]).is_err());
    assert_eq!(table.held(1).expect("a region"), 0);
}

/// **A host copy never writes a frozen block** (ADR-0052): a restore or a graft claiming below a
/// seat's published or attached prefix is refused before the row moves; a copy that only reads is
/// not a write and is answered.
#[test]
fn a_claim_into_a_frozen_block_is_refused() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 16).expect("a pool");
    table.map_through(0, 48).expect("room");
    let shared = table.share(0, 2).expect("a share");
    assert!(matches!(
        table.claim_runs(0, 1..3, true),
        Err(CapacityRefusal::FrozenBlock {
            region: 0,
            block: 1
        })
    ));
    assert_eq!(table.held(0).expect("a region"), 3, "nothing moved");
    assert!(
        table.claim_runs(0, 0..2, false).is_ok(),
        "a capture only reads"
    );
    assert!(
        table.claim_runs(0, 2..4, true).is_ok(),
        "past the frozen blocks is the seat's own"
    );
    table.adopt(1, &shared).expect("an attach");
    assert!(table.claim_runs(1, 0..1, true).is_err());
}

/// **A pooled table hands blocks out lowest first, so its high water is the number of distinct
/// blocks it has ever handed out**, and a block given back and taken again moves nothing. A buffer
/// that backs the pool is cut as far as this reaches and grown when it rises.
///
/// **Mutation.** Never update the high water, or take it from the blocks held now instead of the
/// highest ever handed out: this fails.
#[test]
fn a_pool_high_water_is_the_highest_block_ever_handed_out() {
    use crate::capacity::{BlockTable, CacheGeometry};
    let geometry = CacheGeometry::new(64 * 16, 2, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 100).expect("a pool");
    assert_eq!(table.high_water(), 0);
    table.map_through(0, 5 * 16).expect("five blocks");
    assert_eq!(table.high_water(), 5);
    table.map_through(1, 3 * 16).expect("three more");
    assert_eq!(table.high_water(), 8);
    table.release(0).expect("released");
    table.map_through(0, 2 * 16).expect("two reused");
    assert_eq!(table.high_water(), 8, "reuse reaches nothing new");
    let identity = BlockTable::identity(geometry).expect("an identity table");
    assert_eq!(identity.high_water(), 2 * 64);
}

/// **A pool's limit keeps the blocks past it out of reach and never strands a holder**: below
/// the limit the pool hands out as before; a limit below a held block, or one that would break a
/// promise, is refused with nothing changed; raising it gives the blocks back.
///
/// **Mutation.** Count the free list without the withheld blocks in `room_for`: the map past the
/// limit is admitted and this fails.
#[test]
fn a_pools_limit_withholds_the_blocks_past_it() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(64 * 16, 2, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 10).expect("a pool");
    let block = geometry.block_positions();
    assert_eq!(table.block_limit(), 10);
    table.map_through(0, 3 * block).expect("three blocks");
    assert_eq!(table.held_extent(), 3);
    table.limit_blocks(5).expect("a limit above what is held");
    assert_eq!(table.free_blocks(), 2);
    assert!(matches!(
        table.map_through(1, 3 * block),
        Err(CapacityRefusal::PoolExhausted { wanted: 3, free: 2 })
    ));
    table
        .map_through(1, 2 * block)
        .expect("the two below the limit");
    assert_eq!(
        table.high_water(),
        5,
        "nothing past the limit was handed out"
    );
    assert!(matches!(
        table.limit_blocks(4),
        Err(CapacityRefusal::OffsetOverflow { at: 4 })
    ));
    assert!(table.limit_blocks(11).is_err(), "a limit past the pool");
    assert_eq!(table.block_limit(), 5, "a refused limit changes nothing");
    table.release(1).expect("released");
    table.reserve(1, 2 * block).expect("a promise of two");
    assert!(matches!(
        table.limit_blocks(4),
        Err(CapacityRefusal::PoolExhausted { wanted: 2, free: 1 })
    ));
    table.limit_blocks(10).expect("raised");
    assert_eq!(table.free_blocks(), 7);
    table
        .map_through(1, 7 * block)
        .expect("seven blocks once the limit is raised");
}

/// **Blocks kept back in the middle of a pool are nobody's until they are handed back**: what is held cannot be kept back, a row
/// takes the lowest block of the others, and what comes back is handed out again in its order.
///
/// **Mutation.** Leave the free list as it was in `keep_back`: the second row is given block four.
#[test]
fn blocks_kept_back_are_handed_to_no_row() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(64 * 16, 3, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 12).expect("a pool");
    let block = geometry.block_positions();
    table.map_through(0, 4 * block).expect("four blocks");
    table.map_through(1, 4 * block).expect("four behind them");
    assert!(!table.keep_back(0..4), "the first row holds them");
    table.release(0).expect("released");
    assert!(!table.keep_back(2..6), "the second row holds two of them");
    assert_eq!(table.free_blocks(), 8);
    assert!(table.keep_back(0..4));
    assert!(!table.keep_back(0..4), "once");
    assert_eq!(table.free_blocks(), 4);
    table.map_through(2, block).expect("a block");
    assert_eq!(table.mapped(2, 0).expect("mapped"), Some(8));
    assert!(table.map_through(0, 4 * block).is_err(), "three are left");
    assert!(!table.hand_back(3..5), "the second row holds block four");
    assert!(table.hand_back(0..4));
    assert!(!table.hand_back(0..4), "they are free");
    table.map_through(0, block).expect("a block");
    assert_eq!(table.mapped(0, 0).expect("mapped"), Some(0));
    assert_eq!(table.free_blocks(), 6);
}

/// **A pool hands out its lowest free block first, always** (window a49-dsone, 2026-11-12): a pool
/// that spans the card and host memory keeps its low blocks on the card, so after a long request
/// whose tail ran into the high blocks is given back, the next request is mapped from block zero —
/// not from the tail the last release pushed, which a stack handed out first and which put an 8K
/// request after four 8K ones on host-memory blocks with the card's free.
///
/// **Mutation.** Pop the free list as a stack again: this fails.
#[test]
fn a_pool_hands_out_its_lowest_free_block_first() {
    use crate::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let per_region = BlockTable::identity(geometry)
        .expect("an identity table")
        .blocks_per_region();
    let mut table = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
    let block = geometry.block_positions();
    // a short request, then a long one past it
    table.map_through(0, 2 * block).expect("two blocks");
    table.map_through(1, 6 * block).expect("six blocks");
    assert_eq!(table.mapped(1, 5).expect("a block"), Some(7));
    // both go: the long one last, its tail (blocks 2..7) the last given back
    table.release(0).expect("released");
    table.release(1).expect("released");
    table.map_through(2, 3 * block).expect("three blocks");
    let handed = (0..3)
        .map(|at| table.mapped(2, at).expect("a block"))
        .collect::<Vec<_>>();
    assert_eq!(handed, vec![Some(0), Some(1), Some(2)]);
    // and blocks given back one by one in any order still come out lowest first
    table.release(2).expect("released");
    table.map_through(3, block).expect("one block");
    assert_eq!(table.mapped(3, 0).expect("a block"), Some(0));
}

/// **A trial on [`BlockTable::trial_copy`] answers as the same trial on a whole copy, and leaves the table alone**: over
/// 6,000 tables drawn from a fixed seed, six regions of eight blocks on 6 to 24 card blocks. A table is promised, mapped,
/// published, attached, cut, released and its rings moved on by 40 drawn steps; a quarter each have no store, a store,
/// deep slots behind it with a staged region, and a store that is the tier. On each the same drawn trial runs on both
/// copies: give-backs and spills first, then one to four growths. Every answer agrees, the refusal and its figures
/// included, and so does every count and every held block after each step. Refusals, a growth refused only because the
/// one before it took the last blocks, shared blocks, rings, spills and reaches past the window all occur.
///
/// **Mutation.** Cut the rows by the held blocks alone, without the reaches: this fails. Copy a row two entries short of
/// its end: this fails. Hold `entry_index` to the window instead of the row: the last check fails.
#[test]
fn a_trial_copy_answers_as_a_whole_copy_over_generated_tables() {
    use crate::capacity::BlockTable;

    const REGIONS: usize = 6;
    const BLOCK: usize = 16;
    const WINDOW: usize = 8 * BLOCK;
    let mut seed = 0x51ab_c0de_9e37_79b9_u64;
    let mut draw = |below: usize| -> usize {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % below as u64) as usize
    };
    let geometry = CacheGeometry::new(WINDOW, REGIONS, 8, BLOCK).expect("a geometry");
    let figures = |table: &BlockTable| {
        let regions: Vec<_> = (0..REGIONS)
            .map(|region| {
                let held = table.held(region).expect("a region");
                let blocks: Vec<_> = (0..held).map(|at| table.mapped(region, at)).collect();
                let room = (table.room_for(region), table.promised(region));
                (held, room, table.frozen_positions(region), blocks)
            })
            .collect();
        let free = (table.free_blocks(), table.store_free(), table.deep_free());
        let ends = (table.held_extent(), table.rows_in_the_store());
        (regions, free, ends)
    };
    let (mut admitted, mut refused, mut outrun, mut past) = (0, 0, 0, 0);
    let (mut shared, mut rings, mut spilled) = (0, 0, 0);
    for number in 0..6000 {
        let mut table = BlockTable::pooled(geometry, 6 + draw(19)).expect("a pool");
        if number % 4 > 0 {
            table.add_store(4 + draw(8)).expect("a store");
        }
        if number % 4 == 2 {
            table.add_deep_store(12).expect("deep slots");
            table.set_stage_window(4 + draw(8)).expect("a window");
        }
        if number % 4 == 3 {
            let card = table.pool_blocks();
            table
                .hold_the_store_for_one_region(card, 2)
                .expect("the tier");
        }
        let ringed = draw(2) == 0;
        if ringed {
            for region in [1, 4] {
                table.hold_ring_on_card(region).expect("a ring");
            }
        }
        let mut handles: Vec<Vec<u32>> = Vec::new();
        // (a step the table refuses leaves it as it was)
        for _ in 0..40 {
            let (region, reach) = (draw(REGIONS), draw(WINDOW + 1));
            let held = table.held(region).expect("a region");
            match draw(10) {
                0 | 1 => drop(table.reserve(region, reach)),
                2..=4 => drop(table.map_through(region, reach)),
                5 if held > 0 => handles.extend(table.share(region, 1 + draw(held)).ok()),
                6 if held == 0 && !handles.is_empty() => {
                    drop(table.adopt(region, &handles[draw(handles.len())]));
                }
                7 if ringed && held > 1 => {
                    let _ = table.note_ring_advance(region, draw(4));
                    drop(table.drop_head(region, 1 + draw(held - 1)));
                }
                8 => drop(table.truncate(region, reach)),
                9 if draw(3) == 0 => drop(table.release(region)),
                _ => drop(table.spill(region, 1, held)),
            }
        }
        shared += usize::from(
            handles
                .iter()
                .flatten()
                .any(|&block| table.holders(block) > 1),
        );
        rings += usize::from(ringed);
        let before = table.clone();
        let reaches: Vec<(usize, usize)> = (0..1 + draw(4))
            .map(|_| (draw(REGIONS), draw(WINDOW + BLOCK / 2)))
            .collect();
        let mut whole = table.clone();
        let mut cut = table.trial_copy(reaches.iter().map(|&(_, reach)| reach));
        assert_eq!(figures(&whole), figures(&cut), "table {number}, the copy");
        if draw(4) == 0 {
            let region = draw(REGIONS);
            let answer = |table: &mut BlockTable| {
                let given = table.truncate_and_row(region, 0);
                given.map(|(_, blocks)| blocks)
            };
            assert_eq!(answer(&mut whole), answer(&mut cut), "table {number}");
        }
        if draw(3) == 0 {
            let order: Vec<_> = (0..REGIONS)
                .map(|region| (region, table.held(region).expect("a region")))
                .collect();
            let count = 1 + draw(3);
            let answer = |table: &mut BlockTable| {
                let moved = table.spill_in_order(&order, count)?;
                // (a cut row is not the device's to read, so the moves are compared, not the rows to send)
                let moves = moved.into_iter().flat_map(|(_, moves)| moves);
                Ok::<_, CapacityRefusal>(moves.collect::<Vec<_>>())
            };
            let moved = answer(&mut whole);
            assert_eq!(moved, answer(&mut cut), "table {number}");
            spilled += usize::from(moved.is_ok_and(|moves| !moves.is_empty()));
        }
        let mut grown = false;
        for &(region, reach) in &reaches {
            let alone = whole.free_blocks() < table.free_blocks() && grown;
            let answer = whole.map_through(region, reach);
            assert_eq!(
                answer,
                cut.map_through(region, reach),
                "table {number}, {reaches:?}"
            );
            assert_eq!(
                figures(&whole),
                figures(&cut),
                "table {number}, {reaches:?}"
            );
            match answer {
                Ok(moved) => (admitted, grown) = (admitted + 1, grown || moved),
                Err(CapacityRefusal::PoolExhausted { .. }) => {
                    refused += 1;
                    outrun +=
                        usize::from(alone && table.clone().map_through(region, reach).is_ok());
                }
                Err(_) => past += 1,
            }
        }
        assert!(table == before, "table {number} moved under its trial");
    }
    assert!(
        [admitted, refused, outrun, past, shared, rings, spilled]
            .iter()
            .all(|count| *count > 100),
        "admitted {admitted}, refused {refused} (after a neighbour {outrun}), past the window {past}, shared {shared}, \
         rings {rings}, spilled {spilled}"
    );
    // on a whole table the row's length is the window's bound `entry_index` held before there was a cut
    let whole = BlockTable::pooled(geometry, 24).expect("a pool");
    let identity = BlockTable::identity(geometry).expect("an identity table");
    for table in [&whole, &identity] {
        assert_eq!(
            table.row_entries(),
            WINDOW / BLOCK + BlockTable::SLACK_ENTRIES
        );
    }
    // a growth past the cut is refused, never written into the next region's row
    let mut cut = whole.trial_copy([BLOCK]);
    assert!(matches!(
        cut.map_through(0, 4 * BLOCK),
        Err(CapacityRefusal::PositionOutsideCache { .. })
    ));
}
