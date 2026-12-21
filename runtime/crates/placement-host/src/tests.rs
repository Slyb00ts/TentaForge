// =============================================================================
// File: tests.rs
// Description: The witnesses for the host rules: the served window over a pool's share, the
//              padding admission charges, the one-chunk floor, the owner's rule for dividing one
//              device and one host tier, and the surface this crate offers a host.
// Example: cargo test -p tenta-placement-host --features fixture
// =============================================================================

use super::{
    BudgetFloor, DeviceProbe, HOST_RESERVE, HostDemand, HostTier, KvPoolSize, ModelDemand,
    SPILL_PAGE, StreamingAsk, WeightsOnCard, WeightsSplit, WindowShape, admission_padding,
    admit_declared_window, budgeted_available, card_shares, default_host_allowance, disk_tier,
    divided_budgets, divided_host_allowances, equal_share, served_window, smallest_serving_blocks,
    smallest_serving_cache, streamed_bound, weight_tiers, weights_on_device,
};
use std::io;
use std::num::{NonZeroU64, NonZeroUsize};

/// The shape `backends/amd` hands in: sixteen positions a block, a prefill chunk of 256. Named here
/// so what these tests hold is the rule and not one card's numbers.
fn amd_shaped() -> WindowShape {
    WindowShape::new(
        NonZeroUsize::new(16).expect("a block"),
        NonZeroUsize::new(256).expect("a chunk"),
    )
}

/// The dense engine's declared minimum, which is what admission charges it.
const DENSE: usize = 128;

/// **A pool smaller than the declared window narrows it, by the padding admission charges too,
/// and one too small for any window is refused with the numbers.**
///
/// Moved from the binary's `a_pool_smaller_than_the_window_narrows_it` with the rule (TF-P02-068
/// phase C, slice S4). That test still stands in the binary and drives the same rule through the
/// backend's own report conversion and the serving core's door; this one holds the arithmetic
/// where it now lives, so a mutant of the rule dies in this crate's own suite.
///
/// **Mutation.** Keep the declared window over a fitted pool that cannot hold it, narrow to the
/// pool without the padding, narrow a pool that holds the window and the padding, narrow a
/// declared pool, divide the pool between the slots again (TF-P02-026: one request may hold the
/// whole shared pool), or charge an engine that declares no minimum anything but the configured
/// chunk: this fails.
#[test]
fn a_pool_smaller_than_the_window_narrows_it() {
    let shape = amd_shaped();
    let window = |declared: usize, blocks: usize, minimum: usize| {
        served_window(declared, blocks, true, minimum, shape)
    };

    assert_eq!(window(4096, 1024, DENSE).expect("room").get(), 4096);
    // **A share exactly the declared window is NOT enough.** `256 × 16 = 4096`, and a request
    // admitted at window 4096 claims 4096 + 128.
    assert_eq!(
        window(4096, 256, DENSE)
            .expect("the window less the padding")
            .get(),
        4096 - 128,
        "a share of exactly the declared window cannot hold a request at it"
    );
    assert_eq!(
        window(4096, 264, DENSE).expect("the whole window").get(),
        4096,
        "a share of the window plus the padding is the first that holds one"
    );
    assert_eq!(
        window(4096, 263, DENSE).expect("one block short").get(),
        4208 - 128,
        "and one block below that still narrows, rather than rounding up to the declared window"
    );
    assert_eq!(
        window(32768, 1000, DENSE).expect("a narrower window").get(),
        16000 - 128
    );
    // **The whole pool, whatever the slots** (TF-P02-026): a thousand blocks is 16,000 positions
    // for one request, not a quarter of them for each of four.
    assert_eq!(
        window(32768, 1000, DENSE).expect("the whole pool").get(),
        16000 - 128,
        "the window is what one request can hold of the whole shared pool"
    );

    // **An engine that declares no minimum is charged the configured prefill chunk.**
    assert_eq!(
        window(4096, 256, 0)
            .expect("the window less the configured chunk")
            .get(),
        4096 - 256,
        "an engine that declares no minimum is charged the chunk admission charges it"
    );
    assert_eq!(
        window(4096, 264, 0)
            .expect("still short for this engine")
            .get(),
        4224 - 256,
        "264 blocks holds the window plus 128, which is not enough for the configured chunk"
    );

    // A pool the operator declared is never narrowed, whatever it holds.
    assert_eq!(
        served_window(4096, 64, false, DENSE, shape)
            .expect("a declared pool")
            .get(),
        4096,
        "a pool the operator declared narrowed the window the operator declared beside it"
    );
    let refused = served_window(32768, 10, true, DENSE, shape).expect_err("160 positions");
    assert_eq!(
        refused.to_string(),
        "the key and value pool holds 160 positions, and less the prefill's padding of 128 that \
         is no window a server can answer in: --positions 32 is shorter than one prefill chunk \
         (256 positions), so this server would bind and then refuse every request it accepted. A \
         server declares the whole context window each request is answered inside, and it has to \
         hold at least one chunk",
        "the refusal an operator reads, to the character"
    );
    assert_eq!(refused.kind(), std::io::ErrorKind::InvalidInput);
}

/// **The padding is the engine's own minimum, or the configured chunk when it declares none.**
///
/// **Mutation.** Answer the chunk for every engine, or the engine's minimum when it is zero: this
/// fails.
#[test]
fn the_padding_is_the_engines_minimum_or_the_configured_chunk() {
    assert_eq!(admission_padding(0, amd_shaped()), 256);
    assert_eq!(admission_padding(DENSE, amd_shaped()), DENSE);
}

/// **A declared window is at least one prefill chunk.**
///
/// **Mutation.** Refuse a window of exactly one chunk, or admit one short of it: this fails.
#[test]
fn a_declared_window_holds_at_least_one_chunk() {
    let refused = admit_declared_window(255, amd_shaped()).expect_err("one short of a chunk");
    assert_eq!(refused.kind(), std::io::ErrorKind::InvalidInput);
    assert!(
        refused
            .to_string()
            .starts_with("--positions 255 is shorter than one prefill chunk (256 positions)"),
        "{refused}"
    );
    admit_declared_window(256, amd_shaped()).expect("exactly one chunk is enough");
}

/// **Only the two fits read the device.**
#[test]
fn only_a_fitted_ask_reads_the_device() {
    assert!(KvPoolSize::FitDevice.reads_the_card());
    assert!(KvPoolSize::FitBudget(1).reads_the_card());
    assert!(!KvPoolSize::Whole.reads_the_card());
    assert!(!KvPoolSize::Positions(64).reads_the_card());
}

/// **The owner's memory rule, every branch of it** (Stage 3 disposition Q6, S7).
///
/// Moved from the binary with the rule (TF-P02-068 phase C, slice S4), unchanged: the demands are
/// written as literals because this is the crate that owns the fields.
///
/// The numbers are small and exact so the arithmetic is readable: a card of 1000, two models
/// whose floors are 100 and 200.
///
/// **Mutation.** Divide by the number of models rather than the number without a budget, share
/// the whole of `free` rather than what is left after the floors, drop a floor from an
/// unbudgeted model's share, or let a budget below a model's floor through: each fails a case
/// below.
///
/// **Since slice S5 a written budget is held to the model's [`BudgetFloor`]** (ADR-0039): here a
/// working set of 22 and a headroom of 10 beside the smallest cache, so a model whose cache is 50
/// needs a budget of at least 82.
#[test]
fn the_card_is_divided_by_the_owners_rule() {
    let demand = |name: &str, budget: Option<u64>, weights: u64, cache: u64| ModelDemand {
        name: name.to_owned(),
        budget,
        weights,
        minimum_cache: cache,
        budget_floor: BudgetFloor::spilling(22, 10, cache),
    };

    // Neither model wrote a budget: each gets its floor and half of what is left.
    // 1000 - (100 + 200) = 700, halved is 350.
    let split = divided_budgets(
        1000,
        &[demand("a", None, 60, 40), demand("b", None, 150, 50)],
    )
    .expect("both models fit");
    assert_eq!(split, vec![100 + 350, 200 + 350]);

    // One model wrote a budget: it is taken as written, and the other gets its floor and the
    // whole of what is left. 1000 - 400 - 200 = 400.
    let mixed = divided_budgets(
        1000,
        &[demand("a", Some(400), 60, 40), demand("b", None, 150, 50)],
    )
    .expect("both models fit");
    assert_eq!(mixed, vec![400, 200 + 400]);

    // Every model wrote a budget: nothing is shared and what is left is left.
    let written = divided_budgets(
        1000,
        &[
            demand("a", Some(400), 60, 40),
            demand("b", Some(250), 150, 50),
        ],
    )
    .expect("both models fit");
    assert_eq!(written, vec![400, 250]);

    // **A written budget is a smaller card**: it may be below the model's weights, which then
    // fall to the host tier, and it is taken as written.
    let spilling = divided_budgets(1000, &[demand("qwen", Some(90), 150, 50)])
        .expect("a budget below the weights is a card the weights do not all fit on");
    assert_eq!(spilling, vec![90]);
    // At the floor exactly, it is taken.
    assert_eq!(
        divided_budgets(1000, &[demand("qwen", Some(82), 150, 50)]).expect("at the floor"),
        vec![82]
    );

    // But a budget below the floor — the working set, the headroom, the smallest cache and the
    // seam, which do not spill — is refused **by name**, naming the budget and the floor.
    let small = divided_budgets(1000, &[demand("qwen", Some(81), 150, 50)])
        .expect_err("a budget one byte below the floor");
    assert!(small.to_string().contains("`qwen`"), "{small}");
    assert!(
        small.to_string().contains("a budget of 81 bytes"),
        "{small}"
    );
    assert!(small.to_string().contains("at least 82"), "{small}");
    assert!(
        small.to_string().contains("22 for the working set")
            && small.to_string().contains("10 of headroom")
            && small.to_string().contains("50 for the smallest cache"),
        "the refusal names the floor's parts: {small}"
    );

    // More than the card has free is refused by the name of the model that crosses it, and the
    // models before it are named nowhere: they fit.
    let over = divided_budgets(
        500,
        &[demand("a", Some(400), 60, 40), demand("b", None, 150, 50)],
    )
    .expect_err("the card does not hold both");
    assert!(over.to_string().contains("`b` does not fit"), "{over}");
    assert!(
        !over.to_string().contains("`a` does not fit"),
        "the model that fits was named: {over}"
    );

    // An empty card refuses the first model rather than dividing nothing.
    let nothing = divided_budgets(0, &[demand("a", None, 1, 1)])
        .expect_err("a card with nothing free holds nothing");
    assert!(
        nothing.to_string().contains("`a` does not fit"),
        "{nothing}"
    );
}

/// **A demand's smallest cache is one prefill chunk of positions for each seat**, computed where
/// the rule is rather than at the call site.
///
/// **Mutation.** Count one seat whatever is asked, or one position per seat: this fails.
#[test]
fn a_demands_smallest_cache_is_one_chunk_per_seat() {
    let floor = BudgetFloor::resident(11, 13, 17, 19);
    let demand = ModelDemand::new("q".to_owned(), None, 7, 3, amd_shaped(), 2, floor);
    assert_eq!(demand.minimum_cache, 3 * 256 * 2);
    assert_eq!(demand.floor(), 7 + 3 * 256 * 2);
    // A written budget is held to the backend's floor, not to this cache (ADR-0039).
    assert_eq!(demand.written_minimum(), 11 + 13 + 17 + 19);
}

/// **The smallest pool a server answers in is one chunk of window and the padding, a seat**, in
/// whole blocks — the pool [`served_window`] narrows to exactly one chunk and no further.
///
/// **Mutation.** Drop the padding, count one seat whatever is asked, or round the blocks down: this
/// fails.
#[test]
fn the_smallest_serving_pool_is_the_one_the_window_rule_serves() {
    let shape = amd_shaped();
    // Sixteen positions a block and a chunk of 256: (256 + 256) / 16 = 32 blocks a seat.
    assert_eq!(smallest_serving_blocks(2, shape, 256), 64);
    assert_eq!(smallest_serving_blocks(1, shape, 128), 24);
    assert_eq!(
        smallest_serving_blocks(0, shape, 256),
        32,
        "no seats is one"
    );
    // A padding that is not a whole block rounds up, never down.
    assert_eq!(smallest_serving_blocks(1, shape, 1), 17);
    // And the rule serves exactly one chunk out of one slot's — the property this function
    // exists for.
    for padding in [256, 128] {
        let blocks = smallest_serving_blocks(1, shape, padding);
        let engine_minimum = if padding == 256 { 0 } else { padding };
        let window = served_window(4096, blocks, true, engine_minimum, shape)
            .expect("the smallest serving pool serves");
        assert_eq!(window.get(), 256, "padding {padding}");
        assert!(
            served_window(4096, blocks - 1, true, engine_minimum, shape).is_err(),
            "one block fewer is not served"
        );
    }
}

/// **The smallest serving cache is charged at the granule, a buffer at a time, over every layer.**
///
/// **Mutation.** Charge the data rather than the granule, charge one buffer a layer, or one layer:
/// this fails.
#[test]
fn the_smallest_serving_cache_is_charged_what_the_driver_takes() {
    let granule = std::num::NonZeroU64::new(2 << 20).expect("two mebibytes");
    let mut asked = None;
    let bytes = smallest_serving_cache(2, amd_shaped(), 256, granule, 16, |blocks| {
        asked = Some(blocks);
        // Half precision at a row of 1024 elements, sixteen rows of slack: 32 KiB a block.
        let per_half = (blocks as u64 * 16 + 16) * 1024 * 2;
        Ok((per_half, per_half))
    })
    .expect("a cache");
    assert_eq!(asked, Some(64));
    // 65 blocks of 32 KiB is 2.03 MiB a half, charged 4 MiB; two halves over sixteen layers.
    assert_eq!(bytes, 16 * 2 * (4 << 20));
    let small = smallest_serving_cache(1, amd_shaped(), 256, granule, 16, |blocks| {
        let per_half = (blocks as u64 * 16 + 16) * 1024 * 2;
        Ok((per_half, per_half))
    })
    .expect("a cache");
    // 33 blocks is 1.03 MiB a half, charged one granule: the figure `--vram-budget 4GiB` left.
    assert_eq!(small, 16 * 2 * (2 << 20));
    assert!(
        smallest_serving_cache(1, amd_shaped(), 256, granule, 16, |_| Ok((u64::MAX, 1))).is_err(),
        "a cache that does not fit in sixty-four bits"
    );
}

/// **A budget below the floor is refused, naming both numbers and every term**; at the floor it is
/// taken (ADR-0039; the disposition's point 2).
///
/// **Mutation.** Drop any term from `bytes`, compare `>` rather than `>=`, or leave a number out of
/// the sentence: this fails.
#[test]
fn a_budget_below_the_floor_is_refused_naming_both_numbers() {
    let spilling = BudgetFloor::spilling(513_802_240, 512 << 20, 128 << 20);
    assert_eq!(spilling.bytes(), 513_802_240 + (512 << 20) + (128 << 20));
    assert!(spilling.admit(spilling.bytes(), "--vram-budget").is_ok());
    let refusal = spilling
        .admit(spilling.bytes() - 1, "--vram-budget")
        .expect_err("one byte short");
    assert_eq!(refusal.kind(), std::io::ErrorKind::InvalidInput);
    let text = refusal.to_string();
    assert!(text.starts_with("--vram-budget gives this model"), "{text}");
    assert!(text.contains(&(spilling.bytes() - 1).to_string()), "{text}");
    assert!(text.contains(&format!("is {}", spilling.bytes())), "{text}");
    assert!(text.contains("513802240 for the working set"), "{text}");
    assert!(
        text.contains(&format!("{} of headroom", 512_u64 << 20)),
        "{text}"
    );
    assert!(
        text.contains(&format!("{} for the smallest cache", 128_u64 << 20)),
        "{text}"
    );
    assert!(!text.contains("stay on the device"), "{text}");

    let resident = BudgetFloor::resident(143_921_152, 512 << 20, 128 << 20, 4_499_484_672);
    assert_eq!(
        resident.bytes(),
        143_921_152 + (512 << 20) + (128 << 20) + 4_499_484_672
    );
    let text = resident
        .admit(1, "--vram-budget")
        .expect_err("one byte")
        .to_string();
    assert!(
        text.contains("4499484672 for weights that stay on the device"),
        "{text}"
    );
    // Saturating, never wrapping: a floor past sixty-four bits refuses every budget.
    let huge = BudgetFloor::resident(u64::MAX, 1, 1, 1);
    assert_eq!(huge.bytes(), u64::MAX);
    assert!(huge.admit(u64::MAX - 1, "@").is_err());
}

/// **Blanks comments and the contents of literals, leaving line breaks alone**, so a count is a
/// count of code.
///
/// It knew comments only, and slice S4's review opened a "comment" with a string: `"/*"` in one
/// `const _` and `"*/"` in another blanked a whole `impl From<usize> for ServedWindow` between them,
/// and every count below stayed where it was. So strings (plain, byte and raw) and character
/// literals are read as what they are, the way `serve::tests::stripped_of_comments_and_literals`
/// in the binary reads them: a `'` opens a character literal only when a backslash or a closing
/// quote one glyph later says so, because `&'static str` is a lifetime.
fn code_of(text: &str) -> String {
    let characters: Vec<char> = text.chars().collect();
    let blank = |character: char| if character == '\n' { '\n' } else { ' ' };
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while at < characters.len() {
        let character = characters[at];
        let next = characters.get(at + 1).copied();
        if character == '/' && next == Some('/') {
            while at < characters.len() && characters[at] != '\n' {
                out.push(' ');
                at += 1;
            }
            continue;
        }
        if character == '/' && next == Some('*') {
            let mut depth = 0usize;
            loop {
                if at >= characters.len() {
                    break;
                }
                if characters[at] == '/' && characters.get(at + 1) == Some(&'*') {
                    depth += 1;
                    out.push_str("  ");
                    at += 2;
                } else if characters[at] == '*' && characters.get(at + 1) == Some(&'/') {
                    depth -= 1;
                    out.push_str("  ");
                    at += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    out.push(blank(characters[at]));
                    at += 1;
                }
            }
            continue;
        }
        // A raw string: `r`, any number of `#`, a quote; it ends at a quote and as many `#`.
        // A `b` before the `r` is a byte-string prefix, not an identifier (`br"…"`).
        let prefix = if at > 0 && characters[at - 1] == 'b' {
            2
        } else {
            1
        };
        let identifier_before = at >= prefix
            && (characters[at - prefix].is_alphanumeric() || characters[at - prefix] == '_');
        if character == 'r' && !identifier_before {
            let mut probe = at + 1;
            while characters.get(probe) == Some(&'#') {
                probe += 1;
            }
            if characters.get(probe) == Some(&'"') {
                let hashes = probe - at - 1;
                out.push('r');
                out.push_str(&"#".repeat(hashes));
                out.push('"');
                at = probe + 1;
                while at < characters.len() {
                    if characters[at] == '"'
                        && (0..hashes).all(|offset| characters.get(at + 1 + offset) == Some(&'#'))
                    {
                        break;
                    }
                    out.push(blank(characters[at]));
                    at += 1;
                }
                out.push('"');
                out.push_str(&"#".repeat(hashes));
                at += 1 + hashes;
                continue;
            }
        }
        if character == '"' {
            out.push('"');
            at += 1;
            while at < characters.len() && characters[at] != '"' {
                if characters[at] == '\\' {
                    out.push(' ');
                    at += 1;
                }
                if at < characters.len() {
                    out.push(blank(characters[at]));
                    at += 1;
                }
            }
            out.push('"');
            at += 1;
            continue;
        }
        if character == '\'' && (next == Some('\\') || characters.get(at + 2) == Some(&'\'')) {
            out.push('\'');
            at += 1;
            while at < characters.len() && characters[at] != '\'' {
                if characters[at] == '\\' {
                    out.push(' ');
                    at += 1;
                }
                if at < characters.len() {
                    out.push(' ');
                    at += 1;
                }
            }
            out.push('\'');
            at += 1;
            continue;
        }
        out.push(character);
        at += 1;
    }
    out
}

/// **What this crate offers a host, read off its own source.**
///
/// This crate is the half of placement a host may reach, and the point of the split is that the
/// half cannot grow a road to the other: no device reading, no placer, no decision, no baseline,
/// no plan, no device share. The compiler holds most of that — `tenta-placement` depends on this
/// crate, so this one cannot name it — and this holds the rest: **every public item, and every
/// derive, as written.** A new public item is a diff to the table below, where a reviewer has to
/// look at it.
///
/// It also holds the one thing the served window is: a type whose only constructors are the rule
/// and a test fixture behind `fixture`. The binary's `mod window` census counted `pub(super)` items
/// for the same reason (ADR-0034 Stage 3); a crate boundary does the counting of *where* for free,
/// so what is left to count is *what*.
///
/// **Mutation.** Add a public item, make a field public, give `ServedWindow` a `Default`, ungate
/// its fixture, add a second place a window is built, or implement a trait for one of these types:
/// this fails.
#[test]
fn a_served_window_has_one_constructor_a_shipped_build_can_reach() {
    // **The crate is these two files and nothing else**, so what this census reads is what ships.
    // It read `lib.rs` alone, and slice S4's review put `impl From<usize> for ServedWindow` over
    // `Self::of_pool` in a private submodule — a child module sees a private function, and a trait
    // implementation is global — and, separately, after the `mod tests;` split. Both minted any
    // window for the shipped binary with every suite green.
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files: Vec<String> = std::fs::read_dir(&source)
        .expect("the source directory")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        ["lib.rs", "tests.rs"],
        "the host half grew a file this census does not read"
    );
    let whole = code_of(include_str!("lib.rs"));
    let (code, rest) = whole
        .split_once("\n#[cfg(test)]\nmod tests;")
        .expect("the test module is declared at the end of the crate");
    let code = code.to_owned();
    assert!(
        rest.trim().is_empty(),
        "something follows the test module's declaration, where this census does not read"
    );
    // **The pinned lines are read off the source as written**, every line but a comment, so a
    // literal the stripper blanks cannot hide one: an item inside a "comment" a pair of strings
    // opened is still a line here, and this list stops matching.
    let written: Vec<&str> = include_str!("lib.rs")
        .split_once("\n#[cfg(test)]\nmod tests;")
        .expect("the test module is declared at the end of the crate")
        .0
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .collect();
    let flat = code.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        !flat.contains("mod ") && !flat.contains("include!") && !flat.contains("#[path"),
        "the crate root declares a module or splices in source this census does not read"
    );
    let public: Vec<String> = written
        .iter()
        .filter(|line| {
            line.starts_with("pub ") || line.starts_with("#[derive") || line.starts_with("#[cfg")
        })
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(
        public,
        [
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub enum KvPoolSize {",
            "pub const fn reads_the_card(self) -> bool {",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub enum WeightsOnCard {",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct WindowShape {",
            "pub const fn new(block_positions: NonZeroUsize, prefill_chunk: NonZeroUsize) -> Self {",
            "pub const fn block_positions(self) -> usize {",
            "pub const fn prefill_chunk(self) -> usize {",
            "pub const fn fitted_pool_positions(self, blocks: usize, seats: usize, window: usize) -> usize {",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct ServedWindow(usize);",
            "pub const fn get(self) -> usize {",
            "#[cfg(feature = \"fixture\")]",
            "pub const fn for_a_test(window: usize) -> Self {",
            "pub const fn admission_padding(engine_minimum: usize, shape: WindowShape) -> usize {",
            "pub fn admit_declared_window(positions: usize, shape: WindowShape) -> io::Result<()> {",
            "pub fn served_window(",
            "pub const fn smallest_serving_blocks(seats: usize, shape: WindowShape, padding: usize) -> usize {",
            "pub fn smallest_serving_cache(",
            // The NVMe tier's slice N1: the weight fit's arithmetic, which `tenta-placement`'s
            // decision calls and a host predicts with, the reserve, the tier and the predicted
            // split. Numbers a host reads and hands on; none of them reaches memory, and the
            // decision that does still has no constructor outside `tenta-placement`.
            "pub const fn weights_on_device(",
            // The ADR-0016 amendment of 2026-12-02 (slice 4): a gather part (Gemma 4's per-layer token table) is the
            // first to leave the card, whole, and its gathered rows are priced. Numbers, as the fit's are.
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct GatherPart {",
            "pub start: u64,",
            "pub row_bytes: u64,",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct GatherPlacement {",
            "pub card: u64,",
            "pub host: u64,",
            "pub part_in_host: bool,",
            "pub gather_bytes: u64,",
            "pub fn layered_parts(",
            "pub fn layered_host_split(",
            "pub const fn place_gather_part(",
            "pub const fn budgeted_available(started: u64, now: u64, budget: u64) -> u64 {",
            "pub const HOST_RESERVE: u64 = 2 << 30;",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct HostTier {",
            "pub const fn new(reported_free: u64, system_available: Option<u64>) -> Self {",
            "pub const fn usable(self) -> u64 {",
            "pub const fn reported_free(self) -> u64 {",
            "pub const fn system_available(self) -> Option<u64> {",
            "pub const fn reserve(self) -> u64 {",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct WeightsSplit {",
            "pub const fn predicted(",
            "pub const fn carved(self, bytes: u64) -> Option<Self> {",
            "pub const fn on_device(self) -> u64 {",
            "pub const fn in_host(self) -> u64 {",
            "pub const fn arena(self) -> u64 {",
            // Slice D2: the default host allowance, a number the host hands the backend.
            "pub const fn default_host_allowance(",
            "pub const SPILL_PAGE: u64 = 4096;",
            "#[derive(Clone, Debug, PartialEq, Eq)]",
            "pub struct StreamingAsk {",
            "pub fn new(",
            "pub fn unit_starts(&self) -> &[u64] {",
            "pub const fn host_ceiling(&self) -> u64 {",
            "pub const fn window(&self) -> u64 {",
            "pub const fn disk_ceiling(&self) -> u64 {",
            "#[derive(Clone, Debug, PartialEq, Eq)]",
            "pub struct TierRefusal(pub String);",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct WeightTiers {",
            "pub const fn card(self) -> u64 {",
            "pub const fn streamed_from(self) -> u64 {",
            "pub const fn streamed_to(self) -> u64 {",
            "pub const fn first_streamed(self) -> usize {",
            "pub const fn host(self) -> u64 {",
            "pub const fn streamed(self) -> u64 {",
            "pub const fn disk(self) -> u64 {",
            "pub const fn window(self) -> u64 {",
            "pub const fn streams(self) -> bool {",
            "pub fn weight_tiers(arena: u64, on_device: u64, ask: &StreamingAsk) -> io::Result<WeightTiers> {",
            "pub const fn streamed_bound(",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct DiskTier {",
            "pub const fn host_ceiling(self) -> u64 {",
            "pub const fn disk_free(self) -> u64 {",
            "pub const fn streamed_bound(self) -> u64 {",
            "pub const fn pool(self) -> u64 {",
            "pub fn disk_tier(",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct BudgetFloor {",
            "pub const fn spilling(working_set: u64, headroom: u64, cache: u64) -> Self {",
            "pub const fn resident(working_set: u64, headroom: u64, cache: u64, weights: u64) -> Self {",
            "pub const fn bytes(self) -> u64 {",
            "pub const fn with_cache_at_least(self, cache: u64) -> Self {",
            "pub fn admit(self, budget: u64, flag: &str) -> io::Result<()> {",
            "#[derive(Clone, Debug, PartialEq, Eq)]",
            "pub struct ModelDemand {",
            "pub const fn new(",
            "pub fn divided_budgets(free: u64, demands: &[ModelDemand]) -> io::Result<Vec<u64>> {",
            // Slice N1: the owner's budgets without the refusals, which read no floor.
            "pub fn card_shares(free: u64, demands: &[ModelDemand]) -> Vec<u64> {",
            // The slice after D2: the host tier divided by the owner's rule. A demand is a name, a
            // split and three numbers (slice N1), and the answer is one ceiling per model or a
            // refusal, which reaches no memory either.
            "#[derive(Clone, Debug, PartialEq, Eq)]",
            "pub struct HostDemand {",
            "pub const fn new(",
            "pub fn divided_host_allowances(",
            // Slice S6: the device probe. It reaches no memory — it is two readings of a device's
            // own report and the bytes a host held between them — and the serving core's door
            // builds it from the ABI's reports.
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "pub struct DeviceProbe {",
            "pub fn of(before: u64, now: u64, held: u64, granule: u64) -> io::Result<Self> {",
            "pub const fn card_before(&self) -> u64 {",
            "pub const fn card_now(&self) -> u64 {",
            "pub const fn on_card_total(&self) -> u64 {",
            "pub fn card_says(&self) -> i128 {",
            "pub fn unaccounted(&self) -> i128 {",
            "pub fn consistent(&self) -> bool {",
        ],
        "this crate's public surface changed. It is the half of placement a host reaches through \
         `tenta-serving`; a new item here is a new thing the serving core and the binary can do, \
         and it has to be one that reaches no memory"
    );
    // **A window is built in two places, and one of them is the fixture.** `Self(` inside the
    // type's own impl is the only spelling a window can be written in outside a `ServedWindow(`
    // literal, and there is none of those either.
    let window_impl = code
        .split_once("impl ServedWindow {")
        .expect("the window's impl")
        .1
        .split_once("\n}\n")
        .expect("the impl ends")
        .0;
    assert_eq!(
        window_impl.matches("Self(").count(),
        2,
        "a served window is made by `of_pool`, which the rule calls, and by the fixture"
    );
    assert!(
        window_impl.contains("\n    const fn of_pool(window: usize) -> Self {"),
        "`of_pool` stopped being private to this crate"
    );
    assert_eq!(
        code.matches("ServedWindow(").count(),
        1,
        "the declaration alone"
    );
    assert_eq!(
        code.matches("ServedWindow::of_pool(").count(),
        2,
        "the rule's two returns, and no other caller"
    );
    assert_eq!(
        code.matches("Self(").count(),
        2,
        "a window is written as `Self(…)` in `of_pool` and in the fixture, and nowhere else"
    );
    // **Every call of `of_pool`, however it is spelled.** Counting `ServedWindow::of_pool(` alone
    // let `Self::of_pool(*window)` inside a trait implementation through (slice S4's review): the
    // declaration and the rule's two returns are the only three.
    let words: Vec<&str> = code
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .collect();
    let word = |name: &str| words.iter().filter(|word| **word == name).count();
    assert_eq!(
        word("of_pool"),
        3,
        "`of_pool` is declared once and called by the rule's two returns, and by nothing else"
    );
    // **Four inherent impls and no other**, counted as a word so `impl<'a> From<&'a usize> for
    // ServedWindow` — which the same review built, and which handed the shipped binary
    // `ServedWindow::from(&262_144)` with every suite green — is counted too. A trait implemented
    // here is a road this census does not otherwise see, so there is none.
    // Seventeen: the fifteen headers below and the two `impl FnOnce` arguments of
    // `smallest_serving_cache` and `disk_tier`, which are closure bounds, not implementations.
    // The ADR-0040 value types answer their fields and construct nothing a host could place; the
    // refusal's two traits make it an error a backend can cross by its type.
    assert_eq!(word("impl"), 17, "an impl was added to the host half");
    let headers: Vec<&str> = written
        .iter()
        .copied()
        .filter(|line| line.starts_with("impl"))
        .collect();
    assert_eq!(
        headers,
        [
            "impl KvPoolSize {",
            "impl WindowShape {",
            "impl ServedWindow {",
            "impl GatherPart {",
            "impl HostTier {",
            "impl WeightsSplit {",
            "impl StreamingAsk {",
            "impl std::fmt::Display for TierRefusal {",
            "impl std::error::Error for TierRefusal {}",
            "impl WeightTiers {",
            "impl DiskTier {",
            "impl BudgetFloor {",
            "impl ModelDemand {",
            "impl HostDemand {",
            "impl DeviceProbe {"
        ],
        "the host half's impls are the nine inherent ones: an ask, a shape, a window, the host tier \
         and a predicted weight split (slice N1), a floor, a demand on the card and one on the host \
         tier, a device probe"
    );
    assert!(
        !code.contains("macro_rules!"),
        "a macro can write an item this census does not see"
    );
}

/// **The host half raises no block count and no byte count.**
///
/// `tenta-placement` counts `.max(` because a share of a pool raised one statement after the call
/// that decided it put the whole pool back on the card. Slice S5 moved the smallest serving cache's
/// arithmetic here, and with it the one `max` it writes — `layers.max(1)`, a count of layers — so the
/// same census reads this crate: the one it is allowed is a count of layers (the served window's
/// `seats.max(1)` went with the division of the pool among the seats, TF-P02-026), and every other
/// `.max(` is a block count or a byte count being raised past what was decided.
///
/// **Mutation.** Write `blocks.max(…)` or `bytes.max(…)` anywhere in the crate: this fails.
#[test]
fn the_host_half_raises_no_block_count() {
    let code = code_of(include_str!("lib.rs"));
    assert_eq!(
        code.matches(".max(").count(),
        1,
        "the host half writes `.max(` a different number of times; the one it is allowed is \
         `layers.max(1)` in `smallest_serving_cache`"
    );
    assert_eq!(code.matches("layers.max(1)").count(), 1);
}

/// **The host half depends on nothing, and above all not on `tenta-placement`.**
///
/// Cargo already refuses the edge to `tenta-placement` as a cycle while that crate depends on this
/// one; this refuses any dependency at all, read off `cargo metadata` rather than the manifest's
/// text, because a crate this one depends on is a crate whose items a host reaches through it.
///
/// **Mutation.** Give this crate a dependency of any kind, in any table: this fails.
#[test]
fn the_host_half_depends_on_nothing() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let metadata =
        std::process::Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()))
            .args([
                "metadata",
                "--format-version",
                "1",
                "--offline",
                "--no-deps",
                "--manifest-path",
            ])
            .arg(&manifest)
            .output()
            .expect("cargo metadata starts");
    assert!(
        metadata.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&metadata.stderr)
    );
    let metadata = String::from_utf8(metadata.stdout).expect("cargo metadata is UTF-8");
    let package = metadata
        .split_once("{\"name\":\"tenta-placement-host\",\"version\":")
        .expect("this package's record")
        .1;
    let dependencies = package
        .split_once("\"dependencies\":")
        .expect("the package's dependency list")
        .1;
    assert!(
        dependencies.starts_with("[]"),
        "this crate depends on something, so a host reaches that crate's items through it: {}",
        &dependencies[..dependencies.len().min(400)]
    );
}

/// **No build of the shipped binary turns on either half's forges.**
///
/// Both placement crates keep their test constructors behind a `fixture` feature, "enabled only
/// through development edges" — which, until slice S4's review, was a sentence in two manifests and
/// nothing else: `features = ["fixture"]` on the serving core's normal edge to this crate handed the
/// shipped binary `ServedWindow::for_a_test` with every suite green. So the resolved feature graph
/// of the binary's normal edges is read off `cargo tree`, for the feature sets the binary ships in,
/// and neither crate may be built with `fixture` in it. Reading the resolved graph rather than the
/// dependency records also covers a feature switched on through another crate's own feature list.
///
/// **Mutation.** Turn on `fixture` for either crate on any normal edge, or through any feature a
/// shipped build enables: this fails.
#[test]
fn no_shipped_build_turns_on_a_forge() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
    // `--all-features` too: a feature the binary grows later (the review added `diagnostics =
    // ["tenta-serving/fixture"]`) is a shipped build nobody listed here.
    for features in [
        "",
        "amd",
        "amd,tenta-backend-amd/conformance",
        "--all-features",
    ] {
        for placement in ["tenta-placement-host", "tenta-placement"] {
            let mut command = std::process::Command::new(
                std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()),
            );
            command
                .args([
                    "tree",
                    "--offline",
                    "-p",
                    "tenta",
                    "-e",
                    "normal,features",
                    "-i",
                ])
                .arg(placement)
                .arg("--manifest-path")
                .arg(&manifest);
            if features == "--all-features" {
                command.arg(features);
            } else if !features.is_empty() {
                command.args(["--features", features]);
            }
            let tree = command.output().expect("cargo tree starts");
            assert!(
                tree.status.success(),
                "cargo tree failed: {}",
                String::from_utf8_lossy(&tree.stderr)
            );
            let tree = String::from_utf8(tree.stdout).expect("cargo tree is UTF-8");
            assert!(
                tree.contains(&format!("{placement} feature \"default\"")),
                "the shipped binary with features `{features}` does not reach `{placement}` the way \
                 this test expects, so it is reading nothing: {tree}"
            );
            assert!(
                !tree.contains(&format!("{placement} feature \"fixture\"")),
                "the shipped binary with features `{features}` builds `{placement}` with `fixture`, \
                 which is its test constructors in a shipped build: {tree}"
            );
        }
    }
}

/// **A device probe is consistent when the device's own report counts what was placed on it, and
/// only then** (TF-P02-068 slice S6): a drop of exactly the charge holds, a drop past it holds with
/// the difference as `unaccounted`, a drop of one byte less — or none, or a rise — does not, and a
/// held allocation is charged at the granule.
///
/// **Mutation.** Compare against the held bytes rather than the charge, let a probe that held
/// nothing through, or answer `consistent` from anything but the two reports: this fails.
#[test]
fn a_device_probe_holds_the_device_to_what_was_placed_on_it() {
    let exact = DeviceProbe::of(1 << 30, (1 << 30) - 4096, 1, 4096).expect("a probe");
    assert_eq!(exact.on_card_total(), 4096, "one byte is charged a granule");
    assert_eq!((exact.card_says(), exact.unaccounted()), (4096, 0));
    assert!(exact.consistent());
    let more = DeviceProbe::of(1 << 30, (1 << 30) - (2 << 20), 2 << 20, 4096).expect("a probe");
    assert!(more.consistent());
    let short = DeviceProbe::of(1 << 30, (1 << 30) - 4095, 4096, 4096).expect("a probe");
    assert!(!short.consistent(), "one byte short of the charge");
    assert_eq!(short.unaccounted(), -1);
    let ignored = DeviceProbe::of(1 << 30, 1 << 30, 4096, 4096).expect("a probe");
    assert!(!ignored.consistent(), "a report that counted nothing");
    let rose = DeviceProbe::of(1 << 30, (1 << 30) + 8192, 4096, 4096).expect("a probe");
    assert!(!rose.consistent());
    assert_eq!(rose.card_says(), -8192);
    // A partial granule is charged whole, and the device must count all of it.
    let partial = DeviceProbe::of(1 << 30, (1 << 30) - 4096, 4097, 4096).expect("a probe");
    assert_eq!(partial.on_card_total(), 8192);
    assert!(!partial.consistent());
    assert!(DeviceProbe::of(1, 0, 0, 4096).is_err(), "nothing held");
    assert!(DeviceProbe::of(1, 0, 1, 0).is_err(), "no granule");
    assert!(
        DeviceProbe::of(1, 0, u64::MAX, 4096).is_err(),
        "past sixty-four bits"
    );
}

/// **The default host allowance is the host tier's usable bytes, less the weights in host memory,
/// the parked-prefix store's allowance and the driver's headroom, and never wraps** (TF-P02-068
/// phase C item 2, slice D2; the weights were the whole arena until the NVMe tier's slice N1).
///
/// Every figure distinct, so a term dropped, doubled or swapped lands on a number nothing else
/// gives; a machine with less free than it would spend answers zero rather than wrapping to a
/// ceiling of sixteen exbibytes, and a one-tier device (no host memory reported) answers none.
///
/// **Mutation.** Drop any subtraction, or subtract with wrapping: this fails.
#[test]
fn the_default_host_allowance_is_what_the_host_tier_has_left() {
    assert_eq!(
        default_host_allowance(33_000, 7_000, 500, 60),
        25_440,
        "the free host tier, less the whole arena, the parked prefixes and the headroom"
    );
    assert_eq!(default_host_allowance(33_000, 7_000, 0, 0), 26_000);
    assert_eq!(default_host_allowance(33_000, 0, 500, 0), 32_500);
    assert_eq!(default_host_allowance(33_000, 0, 0, 60), 32_940);
    assert_eq!(
        default_host_allowance(6_000, 7_000, 500, 60),
        0,
        "a host tier the weights alone could fill leaves the pool nothing, and does not wrap"
    );
    assert_eq!(default_host_allowance(7_540, 7_000, 500, 60), 0);
    assert_eq!(default_host_allowance(7_400, 7_000, 0, 500), 0);
    assert_eq!(
        default_host_allowance(0, 7_000, 0, 60),
        0,
        "a device with one tier reports no host memory, so its default is none"
    );
}

/// **A split whose host part is `in_host` bytes**, through the one constructor: an arena of
/// `in_host + 1000` bytes of which the operator's ask keeps 1000 on the device.
fn host_resident(in_host: u64) -> WeightsSplit {
    WeightsSplit::predicted(
        WeightsOnCard::AtMost(1000),
        KvPoolSize::Whole,
        in_host + 1000,
        1 << 40,
        0,
        NonZeroU64::new(1).expect("a granule"),
        0,
        0,
    )
}

/// **A demand with no name the test reads**, its weights' host part, declared figure and store.
fn demand(declared: Option<u64>, in_host: u64, parked: u64) -> HostDemand {
    HostDemand::new(
        "m".to_owned(),
        declared,
        None,
        host_resident(in_host),
        parked,
    )
}

/// A host tier the system does not bound: the reported figure is the tier.
const fn reported(free: u64) -> HostTier {
    HostTier::new(free, None)
}

/// **The host tier is divided by the owner's rule** (the slice after D2; the NVMe tier's slice N1):
/// the weights each model's fit puts in host memory and its store come off first, the headroom
/// once, a declared allowance is taken as written, and what is left is split equally among the
/// models that declared none.
///
/// Every figure distinct, so a term dropped, doubled, counted once where it is per model (or per
/// model where it is once), or a share divided among the wrong count, lands on a number the rule
/// does not give.
///
/// **Mutation.** Subtract the headroom per model, leave a model's host weights or store out,
/// subtract the whole arena rather than its host part, divide among every model rather than those
/// that declared nothing, let a declared figure take a share, or leave the declared figures on the
/// tier: this fails.
#[test]
fn the_host_tier_is_divided_by_the_owners_rule() {
    let divide = |free: u64, demands: &[HostDemand]| {
        divided_host_allowances(reported(free), 60, demands).expect("the weights fit")
    };
    // Two models, nothing declared: 33 000 - (7 000 + 2 000) - (500 + 0) - 60 = 23 440, halved.
    assert_eq!(
        divide(33_000, &[demand(None, 7_000, 500), demand(None, 2_000, 0)]),
        vec![11_720, 11_720]
    );
    // Three models, nothing declared: 33 000 - 9 300 - 700 - 60 = 22 940, in thirds, rounded down.
    assert_eq!(
        divide(
            33_000,
            &[
                demand(None, 7_000, 500),
                demand(None, 2_000, 0),
                demand(None, 300, 200)
            ]
        ),
        vec![7_646, 7_646, 7_646]
    );
    // One declared: taken as written, and off what the other is left.
    // 33 000 - 9 000 - 500 - 60 - 4 000 = 19 440, all of it to the model that declared nothing.
    assert_eq!(
        divide(
            33_000,
            &[demand(Some(4_000), 7_000, 500), demand(None, 2_000, 0)]
        ),
        vec![4_000, 19_440]
    );
    // Two declared and one not: both declared figures come off, summed.
    // 33 000 - 9 300 - 700 - 60 - (1 000 + 2 000) = 19 940, all of it to the third.
    assert_eq!(
        divide(
            33_000,
            &[
                demand(Some(1_000), 7_000, 500),
                demand(Some(2_000), 2_000, 0),
                demand(None, 300, 200)
            ]
        ),
        vec![1_000, 2_000, 19_940]
    );
    // Declared `0` is a card-only pool, and it takes nothing from the other.
    assert_eq!(
        divide(
            33_000,
            &[demand(None, 7_000, 500), demand(Some(0), 2_000, 0)]
        ),
        vec![23_440, 0]
    );
    // Every model declared: the figures as written, whatever the tier has left.
    assert_eq!(
        divide(
            33_000,
            &[demand(Some(40_000), 7_000, 500), demand(Some(3), 2_000, 0)]
        ),
        vec![40_000, 3]
    );
    // Declared past what is left: the others get nothing, and nothing wraps.
    assert_eq!(
        divide(
            33_000,
            &[demand(Some(30_000), 7_000, 500), demand(None, 2_000, 0)]
        ),
        vec![30_000, 0]
    );
    // Stores past what the weights leave: nothing, not a wrap.
    assert_eq!(
        divide(
            10_000,
            &[demand(None, 4_000, 3_000), demand(None, 2_000, 3_000)]
        ),
        vec![0, 0]
    );
    // **The tier is the bounded one** (slice N1): a system with 20 000 available past the reserve
    // bounds a report of 33 000, and the one model is handed what that leaves.
    assert_eq!(
        divided_host_allowances(
            HostTier::new(33_000, Some(HOST_RESERVE + 20_000)),
            60,
            &[demand(None, 7_000, 500)]
        )
        .expect("the weights fit"),
        vec![20_000 - 7_000 - 500 - 60]
    );
    // **Weights that stay on the device take nothing off the tier** (slice N1): two models whose
    // arenas are 19 000 and 18 000 with all but 1 000 of each on the device share 31 000 - 2 000 -
    // 60, where the whole arenas left them nothing.
    assert_eq!(
        divide(33_000, &[demand(None, 1_000, 0), demand(None, 1_000, 0)]),
        vec![15_470, 15_470]
    );
    assert!(divide(33_000, &[]).is_empty());
}

/// **A host budget is a smaller host** (the NVMe tier's slice N1): a model with one is handed the
/// smaller of its share and what its budget leaves once its weights are in; a declared allowance is
/// taken as written if its budget leaves room for it; and a budget does not give its unspent part
/// to another model.
///
/// **Mutation.** Ignore the budget, cap by the budget without taking the weights off it, cap a
/// declared figure, or give a budgeted model's unspent share to another: this fails.
#[test]
fn a_host_budget_caps_what_a_model_puts_in_host_memory() {
    let budgeted = |declared: Option<u64>, budget: u64, in_host: u64| {
        HostDemand::new(
            "b".to_owned(),
            declared,
            Some(budget),
            host_resident(in_host),
            0,
        )
    };
    // 33 000 - 7 000 - 2 000 - 60 = 23 940, halved: 11 970 each, and the budgeted model's budget
    // leaves it 8 000 - 7 000 = 1 000.
    assert_eq!(
        divided_host_allowances(
            reported(33_000),
            60,
            &[budgeted(None, 8_000, 7_000), demand(None, 2_000, 0)]
        )
        .expect("the weights fit their budget"),
        vec![1_000, 11_970]
    );
    // A budget that leaves more than the share is handed the share.
    assert_eq!(
        divided_host_allowances(reported(33_000), 60, &[budgeted(None, 40_000, 7_000)])
            .expect("the weights fit their budget"),
        vec![33_000 - 7_000 - 60]
    );
    // A declared figure inside what the budget leaves is taken as written.
    assert_eq!(
        divided_host_allowances(reported(33_000), 60, &[budgeted(Some(1_000), 8_000, 7_000)])
            .expect("the pool fits the budget"),
        vec![1_000]
    );
    // One byte past it is refused, naming both figures and the weights.
    let past =
        divided_host_allowances(reported(33_000), 60, &[budgeted(Some(1_001), 8_000, 7_000)])
            .expect_err("a pool past what the budget leaves");
    let text = past.to_string();
    assert!(
        text.contains("`b`")
            && text.contains("1001 bytes of host memory")
            && text.contains("a host budget of 8000")
            && text.contains("its weights take 7000")
            && text.contains("at most 1000"),
        "{text}"
    );
    // A budget of zero: the weights must all stay on the device, and the pool is card-only.
    assert_eq!(
        divided_host_allowances(reported(33_000), 60, &[budgeted(None, 0, 0)])
            .expect("nothing in host memory"),
        vec![0]
    );
    // **The prefix store is host memory the budget caps too** (the review of slice N1): 8 000 less
    // 7 000 of weights and 600 of store leaves the pool 400; a declared pool past that is refused,
    // naming the store; weights and store past the budget are refused.
    let stored = |declared: Option<u64>, budget: u64| {
        HostDemand::new(
            "s".to_owned(),
            declared,
            Some(budget),
            host_resident(7_000),
            600,
        )
    };
    assert_eq!(
        divided_host_allowances(reported(33_000), 60, &[stored(None, 8_000)])
            .expect("weights and store fit the budget"),
        vec![400]
    );
    assert_eq!(
        divided_host_allowances(reported(33_000), 60, &[stored(Some(400), 8_000)])
            .expect("the pool fits what the budget leaves"),
        vec![400]
    );
    let past = divided_host_allowances(reported(33_000), 60, &[stored(Some(401), 8_000)])
        .expect_err("a pool past what weights and store leave");
    assert!(
        past.to_string()
            .contains("its weights take 7000 and its prefix store may hold 600")
            && past.to_string().contains("at most 400"),
        "{past}"
    );
    let over = divided_host_allowances(reported(33_000), 60, &[stored(None, 7_599)])
        .expect_err("weights and store one byte past the budget");
    assert!(
        over.to_string().contains(
            "keeps 7000 bytes of weights in host memory and its prefix store may hold 600, which \
             is past its host budget of 7599"
        ) && over.to_string().contains("Lower --swap-ram"),
        "the store, not the card, is named as what crosses the budget: {over}"
    );
    // **Figures near sixty-four bits refuse, never wrap or panic** (round 2 of the review): a
    // budget of every byte with a store of every byte is past the budget once weights are in.
    let huge = HostDemand::new(
        "h".to_owned(),
        Some(5),
        Some(u64::MAX),
        host_resident(7),
        u64::MAX,
    );
    assert!(divided_host_allowances(reported(33_000), 60, &[huge]).is_err());
    assert!(
        divided_host_allowances(reported(33_000), 60, &[stored(None, 7_600)]).is_ok(),
        "weights and store exactly at the budget"
    );
}

/// **A model whose weights card and host memory cannot hold is refused before anything is loaded,
/// naming every figure** (the NVMe tier's slice N1): weights past its host budget, and weights past
/// the tier, where the model named is the first one whose weights cross what is left and the
/// sentence names what the models before it took. The disk is named as not a tier.
///
/// **Mutation.** Let weights past a host budget or past the tier through, count the headroom out of
/// the tier's room, name the wrong model, or drop a figure or the disk from the sentence: this
/// fails.
#[test]
fn weights_card_and_host_cannot_hold_are_refused_with_every_figure() {
    // The fit's own figures: a 4 000-byte card budget, a working set of 500, a headroom of 300 and
    // a cache of 200 leave 3 000 of an arena of 10 000 on the card, in granules of 1 000.
    let split = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitBudget(4_000),
        10_000,
        1 << 40,
        500,
        NonZeroU64::new(1_000).expect("a granule"),
        300,
        200,
    );
    assert_eq!((split.on_device(), split.in_host()), (3_000, 7_000));
    let over_budget = divided_host_allowances(
        reported(33_000),
        300,
        &[HostDemand::new(
            "qwen".to_owned(),
            None,
            Some(6_999),
            split,
            0,
        )],
    )
    .expect_err("weights one byte past the host budget");
    let text = over_budget.to_string();
    for figure in [
        "`qwen` does not fit card and host memory together",
        "its weight arena is 10000 bytes",
        "a card budget of 4000 bytes",
        "less 500 the engine is charged for its working set",
        "leaves 3500 for the weights and the cache",
        "less 300 of headroom the driver keeps and 200 for the smallest cache",
        "the card keeps 3000 of the weights",
        "leaves 7000 bytes of weights for host memory",
        "its host budget is 6999",
        "The disk holds none of them",
        "Nothing was loaded",
    ] {
        assert!(text.contains(figure), "`{figure}` is not named: {text}");
    }
    assert!(
        divided_host_allowances(
            reported(33_000),
            300,
            &[HostDemand::new(
                "qwen".to_owned(),
                None,
                Some(7_000),
                split,
                0
            )]
        )
        .is_ok(),
        "weights exactly at the host budget fit"
    );
    // **Where the card and not a budget decides, the sentence says so, as a bound** (the review of
    // slice N1): the card's figure is known only as a lower bound, so the card keeps "at least" and
    // host memory holds "up to".
    let unbudgeted = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitDevice,
        10_000,
        4_000,
        500,
        NonZeroU64::new(1_000).expect("a granule"),
        300,
        200,
    );
    let text = divided_host_allowances(
        reported(33_000),
        300,
        &[HostDemand::new(
            "d".to_owned(),
            None,
            Some(1),
            unbudgeted,
            0,
        )],
    )
    .expect_err("past the host budget")
    .to_string();
    for figure in [
        "the card has at least 4000 bytes free once the engine's working set is open",
        "the card keeps at least 3000 of the weights",
        "which leaves up to 7000 bytes of weights for host memory",
    ] {
        assert!(text.contains(figure), "`{figure}` is not named: {text}");
    }
    // A budget above what the card has: the card decides, and the sentence names the card.
    let card_binds = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitBudget(9_000),
        10_000,
        4_000,
        500,
        NonZeroU64::new(1_000).expect("a granule"),
        300,
        200,
    );
    let text = divided_host_allowances(
        reported(33_000),
        300,
        &[HostDemand::new(
            "c".to_owned(),
            None,
            Some(1),
            card_binds,
            0,
        )],
    )
    .expect_err("past the host budget")
    .to_string();
    assert!(
        text.contains(
            "the card has at least 4000 bytes free once the engine's working set is open, which is \
             less than a card budget of 9000 bytes leaves"
        ) && text.contains("up to 7000 bytes"),
        "{text}"
    );
    // The tier: its room is its usable bytes less the headroom. Two models of 7 000 on a tier of
    // 14 300 with a headroom of 300 fit; one byte less and the second is refused, by name, with
    // what the first took.
    let pair = |name: &str| HostDemand::new(name.to_owned(), None, None, split, 0);
    assert!(
        divided_host_allowances(reported(14_300), 300, &[pair("a"), pair("b")]).is_ok(),
        "at the tier's room exactly"
    );
    let crossing = divided_host_allowances(reported(14_299), 300, &[pair("a"), pair("b")])
        .expect_err("the second model's weights cross the tier");
    let text = crossing.to_string();
    assert!(text.contains("model `b` does not fit"), "{text}");
    assert!(
        !text.contains("model `a`"),
        "the model that fits was named: {text}"
    );
    for figure in [
        "the models before it put 7000 there",
        "the host tier holds 13999",
        "the 14299 bytes the backend reports its host tier has free",
        "less 300 of headroom the driver keeps",
        "The disk holds none of them",
    ] {
        assert!(text.contains(figure), "`{figure}` is not named: {text}");
    }
    // The system's figure, when it is the smaller, is named with the reserve.
    let bounded = divided_host_allowances(
        HostTier::new(1 << 40, Some(HOST_RESERVE + 7_000)),
        0,
        &[pair("a"), pair("b")],
    )
    .expect_err("the system holds one model's weights");
    let text = bounded.to_string();
    assert!(
        text.contains(&format!(
            "{} bytes the system has available less a reserve of {HOST_RESERVE}",
            HOST_RESERVE + 7_000
        )),
        "{text}"
    );
}

/// **The host tier is the smaller of the backend's report and the system's available memory less
/// the reserve** (the NVMe tier's slice N1; disposition decision 4), the report alone where the
/// system's figure could not be read, and it never wraps.
///
/// **Mutation.** Drop either figure, drop the reserve, take the larger, or wrap a system figure
/// below the reserve: this fails.
#[test]
fn the_host_tier_is_the_smaller_of_the_report_and_the_system() {
    let gib = 1_u64 << 30;
    assert_eq!(HOST_RESERVE, 2 * gib, "the reserve the report justifies");
    assert_eq!(HostTier::new(31 * gib, Some(47 * gib)).usable(), 31 * gib);
    assert_eq!(HostTier::new(31 * gib, Some(20 * gib)).usable(), 18 * gib);
    assert_eq!(
        HostTier::new(31 * gib, Some(33 * gib)).usable(),
        31 * gib,
        "equal after the reserve"
    );
    assert_eq!(HostTier::new(31 * gib, Some(gib)).usable(), 0, "no wrap");
    assert_eq!(HostTier::new(31 * gib, None).usable(), 31 * gib);
    assert_eq!(HostTier::new(0, Some(47 * gib)).usable(), 0, "one tier");
    let tier = HostTier::new(5, Some(7));
    assert_eq!(
        (
            tier.reported_free(),
            tier.system_available(),
            tier.reserve()
        ),
        (5, Some(7), HOST_RESERVE)
    );
}

/// **The prediction is the weight fit** (the NVMe tier's slice N1): under a budget it divides the
/// budget less what the engine is charged for its working set — `budgeted_available`, as the
/// decision does — and with none the card's free bytes; it keeps whole granules of a split arena on
/// the device, the whole of an arena that fits, and what an operator's ask says; the host part is
/// the rest.
///
/// **Mutation.** Divide the card's figure under a budget, forget the working set's charge, leave
/// the headroom or the cache on the table, or keep a partial granule: this fails.
#[test]
fn the_weight_prediction_is_the_fit() {
    let granule = NonZeroU64::new(2 << 20).expect("a granule");
    let gib = 1_u64 << 30;
    let arena = 18_994_073_600_u64;
    let (working, headroom, cache) = (513_802_240_u64, 512 << 20, 64 << 20);
    // `qwen38-27b` at `--vram-budget 4GiB`, one seat: 4 GiB - 513 802 240 - 512 MiB - 64 MiB, down
    // to a granule.
    let budgeted = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitBudget(4 * gib),
        arena,
        30 * gib,
        working,
        granule,
        headroom,
        cache,
    );
    let room = 4 * gib - working - headroom - cache;
    assert_eq!(budgeted.on_device(), room - room % (2 << 20));
    assert_eq!(budgeted.in_host(), arena - budgeted.on_device());
    assert_eq!(
        budgeted.on_device(),
        weights_on_device(
            WeightsOnCard::Fit,
            arena,
            budgeted_available(30 * gib + working, 30 * gib, 4 * gib),
            granule,
            headroom,
            cache
        )
    );
    // A card with less than the budget still wins, as the decision's baseline says.
    let small_card = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitBudget(8 * gib),
        arena,
        3 * gib,
        working,
        granule,
        headroom,
        cache,
    );
    assert_eq!(
        small_card.on_device(),
        3 * gib - headroom - cache,
        "the card's 3 GiB, not the budget's 8"
    );
    // With no budget the card's figure is divided, and an arena it holds is placed whole.
    for pool in [
        KvPoolSize::FitDevice,
        KvPoolSize::Whole,
        KvPoolSize::Positions(4096),
    ] {
        let whole = WeightsSplit::predicted(
            WeightsOnCard::Fit,
            pool,
            arena,
            30 * gib,
            working,
            granule,
            headroom,
            cache,
        );
        assert_eq!((whole.on_device(), whole.in_host()), (arena, 0));
    }
    // The operator's asks.
    let whole = WeightsSplit::predicted(
        WeightsOnCard::Whole,
        KvPoolSize::FitBudget(gib),
        arena,
        30 * gib,
        working,
        granule,
        headroom,
        cache,
    );
    assert_eq!(whole.in_host(), 0);
    let at_most = WeightsSplit::predicted(
        WeightsOnCard::AtMost(gib + 1),
        KvPoolSize::FitDevice,
        arena,
        30 * gib,
        working,
        granule,
        headroom,
        cache,
    );
    assert_eq!(at_most.on_device(), gib + 1);
    // `budgeted_available` is the decision's: the budget less what was taken, bounded by the card.
    assert_eq!(budgeted_available(30, 26, 8), 4);
    assert_eq!(budgeted_available(30, 26, 100), 26);
    assert_eq!(budgeted_available(30, 26, 3), 0);
}

/// **The sum of the default allowances stays within the host tier**: what the models share is the
/// tier's usable bytes less every model's host weights, every store and the headroom, and no
/// model's share is more than its part of that.
///
/// **Mutation.** Round a share up, or divide among fewer models than declared none: this fails.
#[test]
fn the_default_allowances_add_up_within_the_host_tier() {
    for (free, headroom, count) in [
        (33_239_588_864_u64, 536_870_912_u64, 2_usize),
        (1_001, 1, 3),
        (40, 0, 4),
    ] {
        let demands: Vec<HostDemand> = (0..count)
            .map(|index| demand(None, index as u64 * 3, index as u64))
            .collect();
        let spent_on_weights_and_stores: u64 = (0..count as u64).map(|index| index * 4).sum();
        let allowances =
            divided_host_allowances(reported(free), headroom, &demands).expect("the weights fit");
        let spent: u64 = allowances.iter().sum();
        let left = free
            .saturating_sub(spent_on_weights_and_stores)
            .saturating_sub(headroom);
        assert!(spent <= left, "{spent} > {left}");
        assert!(
            left - spent < count as u64,
            "a whole part was left unshared"
        );
    }
}

/// **A server of one model is handed exactly the default allowance**, for every figure, which is
/// what keeps a one-model server's lines what they were before the host tier was divided.
///
/// **Mutation.** Change either rule's arithmetic apart from the other: this fails.
#[test]
fn a_server_of_one_model_is_handed_the_default_allowance() {
    for (free, weights, parked, headroom) in [
        (33_000, 7_000, 500, 60),
        (33_239_588_864, 4_498_751_488, 0, 536_870_912),
        (6_000, 5_000, 900, 60),
        (0, 0, 0, 60),
        (u64::MAX - 1000, 0, 0, 0),
    ] {
        assert_eq!(
            divided_host_allowances(reported(free), headroom, &[demand(None, weights, parked)])
                .expect("the weights fit"),
            vec![default_host_allowance(free, weights, parked, headroom)]
        );
        assert_eq!(
            divided_host_allowances(
                reported(free),
                headroom,
                &[demand(Some(5), weights, parked)]
            )
            .expect("the weights fit"),
            vec![5],
            "a declared figure is the operator's, as for one model"
        );
    }
}

/// **The card's budgets are the owner's rule without its refusals** (the NVMe tier's slice N1):
/// wherever `divided_budgets` answers, `card_shares` answers the same, and where it refuses,
/// `card_shares` still answers without wrapping.
///
/// **Mutation.** Change either's arithmetic apart from the other, or let `card_shares` refuse or
/// wrap: this fails.
#[test]
fn the_card_shares_are_the_divided_budgets() {
    let demand = |name: &str, budget: Option<u64>, weights: u64, cache: u64| ModelDemand {
        name: name.to_owned(),
        budget,
        weights,
        minimum_cache: cache,
        budget_floor: BudgetFloor::spilling(22, 10, cache),
    };
    for (free, demands) in [
        (
            1000,
            vec![demand("a", None, 60, 40), demand("b", None, 150, 50)],
        ),
        (
            1000,
            vec![demand("a", Some(400), 60, 40), demand("b", None, 150, 50)],
        ),
        (
            1000,
            vec![
                demand("a", Some(400), 60, 40),
                demand("b", Some(250), 150, 50),
            ],
        ),
        (
            7,
            vec![
                demand("a", None, 1, 1),
                demand("b", None, 1, 1),
                demand("c", None, 1, 1),
            ],
        ),
    ] {
        assert_eq!(
            card_shares(free, &demands),
            divided_budgets(free, &demands).expect("they fit")
        );
    }
    // Refused by the rule, answered here, and nothing wraps.
    let over = [
        demand("a", Some(u64::MAX), 60, 40),
        demand("b", None, 150, 50),
    ];
    assert!(divided_budgets(500, &over).is_err());
    assert_eq!(card_shares(500, &over), vec![u64::MAX, 200]);
    let small = [demand("a", Some(1), 60, 40)];
    assert!(divided_budgets(500, &small).is_err(), "below its floor");
    assert_eq!(card_shares(500, &small), vec![1]);
}

/// **The card's split ends in the same equal share**: what is left once the claims are taken,
/// divided among the parts, rounded down, and nothing when there are no parts.
#[test]
fn the_equal_share_is_one_arithmetic() {
    assert_eq!(equal_share(1_000, 300, 2), 350);
    assert_eq!(equal_share(1_000, 300, 3), 233);
    assert_eq!(equal_share(1_000, 1_300, 2), 0);
    assert_eq!(equal_share(1_000, 0, 0), 0);
}

// ---- the three-tier weight decision (ADR-0040; the NVMe tier's slice N2) -----------------------

/// Eight layers of ten bytes and a tail of twenty: an arena of a hundred.
fn eight_layers(host_ceiling: u64, window: u64, disk_ceiling: u64) -> StreamingAsk {
    StreamingAsk::new(
        (0..=8).map(|layer| layer * 10).collect(),
        host_ceiling,
        window,
        disk_ceiling,
    )
    .expect("an ask")
}

#[test]
fn what_fits_the_host_ceiling_streams_nothing_and_is_placed_as_before() {
    for (on_device, ceiling) in [(30, 70), (30, 1000), (100, 0), (0, 100)] {
        let tiers =
            weight_tiers(100, on_device, &eight_layers(ceiling, 10, 1 << 20)).expect("fits");
        assert_eq!(tiers.card(), on_device);
        assert_eq!(tiers.host(), 100 - on_device);
        assert!(!tiers.streams());
        assert_eq!((tiers.streamed(), tiers.disk(), tiers.window()), (0, 0, 0));
        assert_eq!(tiers.first_streamed(), 8);
        assert_eq!((tiers.streamed_from(), tiers.streamed_to()), (100, 100));
    }
}

#[test]
fn the_shortest_run_of_top_layers_streams_and_the_tail_stays() {
    // Room 40: the tail (20) and layers 3 and 4 (the device holds 0..30) fit; 5, 6 and 7 stream.
    let tiers = weight_tiers(100, 30, &eight_layers(50, 10, 1 << 20)).expect("streams");
    assert_eq!(tiers.first_streamed(), 5);
    assert_eq!((tiers.streamed_from(), tiers.streamed_to()), (50, 80));
    assert_eq!(tiers.card(), 30);
    assert_eq!(tiers.host(), 40);
    assert_eq!(tiers.streamed(), 30);
    assert_eq!(tiers.disk(), 3 * SPILL_PAGE);
    assert_eq!(tiers.window(), 10);
    // Every byte is in exactly one tier.
    assert_eq!(tiers.card() + tiers.host() + tiers.streamed(), 100);
}

#[test]
fn the_device_never_holds_part_of_a_streamed_layer() {
    // The device's fit reaches 75, into layer 7; the run is layer 7 alone, so the device keeps 70.
    let tiers = weight_tiers(100, 75, &eight_layers(22, 2, 1 << 20)).expect("streams");
    assert_eq!(tiers.first_streamed(), 7);
    assert_eq!(tiers.card(), 70);
    assert_eq!(tiers.host(), 20);
    assert_eq!(tiers.card() + tiers.host() + tiers.streamed(), 100);
}

#[test]
fn a_ceiling_the_tail_and_window_do_not_fit_is_refused_with_both_figures() {
    let error = weight_tiers(100, 30, &eight_layers(29, 10, 1 << 20)).expect_err("refused");
    let text = error.to_string();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert!(text.contains("20 bytes"), "{text}");
    assert!(text.contains("window of 10"), "{text}");
    assert!(text.contains("29 bytes"), "{text}");
    // A window past the ceiling is refused before any layer is weighed.
    let error = weight_tiers(100, 30, &eight_layers(9, 10, 1 << 20)).expect_err("refused");
    assert!(error.to_string().contains("costs 10"), "{error}");
}

#[test]
fn no_disk_tier_or_too_small_a_disk_is_refused() {
    let error = weight_tiers(100, 30, &eight_layers(50, 10, 0)).expect_err("no disk");
    assert!(error.to_string().contains("no disk tier"), "{error}");
    let error =
        weight_tiers(100, 30, &eight_layers(50, 10, 3 * SPILL_PAGE - 1)).expect_err("small");
    let text = error.to_string();
    assert!(text.contains("layers 5 to 7"), "{text}");
    assert!(text.contains(&format!("{}", 3 * SPILL_PAGE)), "{text}");
    // Exactly enough disk is enough.
    assert!(weight_tiers(100, 30, &eight_layers(50, 10, 3 * SPILL_PAGE)).is_ok());
}

#[test]
fn an_ask_whose_units_are_not_layers_in_order_is_refused() {
    assert!(StreamingAsk::new(vec![0], 1, 1, 1).is_err());
    assert!(StreamingAsk::new(vec![0, 10, 10, 20], 1, 1, 1).is_err());
    assert!(StreamingAsk::new(vec![0, 20, 10], 1, 1, 1).is_err());
    assert!(StreamingAsk::new(vec![0, 10, 20], 1, 1, 1).is_ok());
    // Units past the arena are refused by the decision.
    let ask = StreamingAsk::new(vec![0, 10, 200], 1, 1, 1).expect("an ask");
    assert!(weight_tiers(100, 0, &ask).is_err());
}

#[test]
fn the_host_bound_on_the_disk_part_is_never_less_than_the_decision() {
    for (on_device, ceiling, window) in [(30, 50, 10), (0, 40, 5), (75, 30, 5), (10, 60, 20)] {
        let tiers =
            weight_tiers(100, on_device, &eight_layers(ceiling, window, 1 << 30)).expect("streams");
        let bound = streamed_bound(100, on_device, ceiling, window, 10, 8);
        assert!(
            bound >= tiers.disk(),
            "{on_device} {ceiling} {window}: {bound} < {}",
            tiers.disk()
        );
    }
}

/// **The disk is the last tier**: a model whose host weights fit its room streams nothing; past
/// that, with a spill directory, the pool keeps its share, the weights get the rest as their
/// ceiling, and the disk is held to the bound — or the refusal names every figure.
#[test]
fn a_model_streams_only_past_its_host_room_and_the_disk_is_held_to_the_bound() {
    let granule = NonZeroU64::new(1).expect("a granule");
    // An arena of 1000, of which the card keeps 100 (a budget of 100, nothing else charged).
    let split = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitBudget(100),
        1000,
        10_000,
        0,
        granule,
        0,
        0,
    );
    assert_eq!(
        (split.on_device(), split.in_host(), split.arena()),
        (100, 900, 1000)
    );
    // Room for all 900: nothing streams, disk or not.
    let tier_of = |room, pool, window, resident, disk| {
        disk_tier("m", split, room, pool, window, resident, 10, 8, 0, || {
            Ok(disk)
        })
    };
    assert_eq!(tier_of(900, 50, 20, 30, Some(1 << 20)).expect("fits"), None);
    // No spill directory: the caller's division refuses, as before the disk was a tier.
    assert_eq!(tier_of(500, 50, 20, 30, None).expect("no disk"), None);
    // Room 500: the pool keeps 50, the weights 450 with a window of 20, so up to
    // 900 - 430 + 10 + 8 pages stream.
    let tier = tier_of(500, 50, 20, 30, Some(1 << 20))
        .expect("streams")
        .expect("a disk tier");
    assert_eq!(tier.host_ceiling(), 450);
    assert_eq!(tier.pool(), 50);
    assert_eq!(tier.streamed_bound(), 900 - 430 + 10 + 8 * SPILL_PAGE);
    assert_eq!(tier.disk_free(), 1 << 20);
    // Too little disk for the bound.
    let error =
        tier_of(500, 50, 20, 30, Some(tier.streamed_bound() - 1)).expect_err("too little disk");
    let text = error.to_string();
    assert!(text.contains("spill directory has"), "{text}");
    assert!(text.contains(&tier.streamed_bound().to_string()), "{text}");
    assert!(
        text.starts_with("model `m` does not fit card, host memory and disk"),
        "{text}"
    );
    // A pool that leaves the weights no more than their window.
    let error = tier_of(500, 480, 20, 0, Some(1 << 20)).expect_err("no room");
    assert!(error.to_string().contains("window of 20"), "{error}");
    assert!(error.to_string().contains("more than 20"), "{error}");
}

/// **A host ceiling below the window and the resident bytes is refused before the load, naming
/// every figure** (ADR-0040, ABI 15; `n2-disk-weights` §5's floor): exactly where
/// [`weight_tiers`] would find no run of layers — the tail alone past the ceiling less the window —
/// and not a byte earlier. At the sum the model streams; a byte under it is refused, and nothing
/// reaches a spill directory's free bytes first.
///
/// **Mutation.** Drop the resident bytes from the refusal, compare with `<=` at the sum, or leave
/// the window out of the sum: a row fails.
#[test]
fn a_host_ceiling_below_the_window_and_the_resident_bytes_is_refused_before_the_load() {
    let granule = NonZeroU64::new(1).expect("a granule");
    let split = WeightsSplit::predicted(
        WeightsOnCard::Fit,
        KvPoolSize::FitBudget(100),
        1000,
        10_000,
        0,
        granule,
        0,
        0,
    );
    // The backend's own decision over the same figures: an arena of 1000 whose tail starts at 900
    // (100 resident bytes), ten layers of 90, a window of 20 — at a ceiling of 120 it streams, at
    // 119 it finds no run.
    let starts: Vec<u64> = (0..=10).map(|layer| layer * 90).collect();
    let backend = |ceiling| {
        weight_tiers(
            1000,
            100,
            &StreamingAsk::new(starts.clone(), ceiling, 20, 1 << 20).expect("an ask"),
        )
    };
    assert!(backend(120).is_ok());
    assert!(backend(119).is_err());
    // The host, before the load: a room of 170 and a pool of 50 leave a ceiling of 120, which the
    // window and the resident bytes exactly fill; one byte less is refused with every figure.
    let at = disk_tier("qwen", split, 170, 50, 20, 100, 10, 10, 0, || {
        Ok(Some(1 << 20))
    })
    .expect("streams")
    .expect("a disk tier");
    assert_eq!(at.host_ceiling(), 120);
    let error = disk_tier("qwen", split, 169, 50, 20, 100, 10, 10, 0, || {
        Ok(Some(1 << 20))
    })
    .expect_err("one byte short");
    let text = error.to_string();
    for figure in [
        "model `qwen` does not fit card, host memory and disk together",
        "its weight arena is 1000 bytes",
        "the card keeps 100",
        "900 bytes of weights for host memory",
        "the model may take 169",
        "its pool keeps 50",
        "leaves the weights 119",
        "a window of 20",
        "100 bytes of them",
        "the output head and the embedding",
        "at least 120",
        "Nothing was loaded",
    ] {
        assert!(text.contains(figure), "{figure} missing from: {text}");
    }
    // And the refusal comes before the disk is read: no spill directory's free bytes are needed
    // to refuse it, however small.
    assert!(
        disk_tier("qwen", split, 169, 50, 20, 100, 10, 10, 0, || {
            panic!("disk space was read before the resident floor refused")
        })
        .is_err()
    );
    // **The window beside the room** (D1: the NVMe tier's transport, outside --ram): the one-byte-short room streams with
    // its window placed beside it, the ceiling the room less the pool and the window, the pool's share unchanged.
    let beside = disk_tier("qwen", split, 169, 50, 20, 100, 10, 10, 20, || {
        Ok(Some(1 << 20))
    })
    .expect("streams")
    .expect("a disk tier");
    assert_eq!((beside.host_ceiling(), beside.pool()), (139, 50));
}

/// **A fitted pool holds its blocks times the backend's block, capped at every position of every
/// seat, saturating** (multi-GPU E1): the one conversion a spanned model's fitted pool takes to
/// the positions it is declared in.
///
/// **Mutation.** Answer the blocks, multiply by the prefill chunk, or drop the cap: this fails.
#[test]
fn a_fitted_pool_holds_the_backends_block_of_positions_each_up_to_every_seat() {
    let shape = amd_shaped();
    assert_eq!(shape.fitted_pool_positions(0, 8, 4096), 0);
    assert_eq!(shape.fitted_pool_positions(1, 8, 4096), 16);
    assert_eq!(shape.fitted_pool_positions(38_413, 8, 131_072), 614_608);
    assert_eq!(shape.fitted_pool_positions(38_413, 4, 4096), 16_384);
    assert_eq!(
        shape.fitted_pool_positions(usize::MAX, usize::MAX, usize::MAX),
        usize::MAX
    );
}

/// **A gather part is the first to leave the card, and whole** (ADR-0016 amendment of 2026-12-02, decision 5): an arena
/// the fit holds stays on the card with no gather priced; a fit short of the arena sends the whole part to host memory
/// before any of the head (the card keeps the head up to the part, never a piece of the part), a fit short of the head
/// keeps what it holds of it; and the gathered rows of a pass are priced where the part left. E2B's figures: a table of
/// 262,144 rows of 7,350 bytes at the arena's tail, 128 rows a pass gathering 940,800 bytes.
///
/// **Mutation caught:** a piece of the part left on the card (the fit's bytes kept past the part's start), the gather
/// priced for a part on the card, or a part off a page admitted.
#[test]
fn a_gather_part_leaves_the_card_first_and_whole() {
    use super::{GatherPart, GatherPlacement, place_gather_part};
    let row_bytes = 8_960 / 256 * 210;
    let table = 262_144 * row_bytes;
    let start = 1_400 * 4_096;
    let arena = start + table;
    let part = GatherPart { start, row_bytes };
    assert_eq!(
        place_gather_part(arena, arena, part, 128),
        Some(GatherPlacement {
            card: arena,
            host: 0,
            part_in_host: false,
            gather_bytes: 0
        })
    );
    // short by a byte: the whole table leaves, the head stays
    let short = place_gather_part(arena, arena - 1, part, 128).expect("a placement");
    assert_eq!(
        (short.card, short.host, short.part_in_host),
        (start, table, true)
    );
    assert_eq!(short.gather_bytes, 940_800);
    // short of the head too: the card keeps what the fit holds of it
    let shorter = place_gather_part(arena, start - 4_096, part, 1).expect("a placement");
    assert_eq!((shorter.card, shorter.host), (start - 4_096, table + 4_096));
    assert_eq!(shorter.gather_bytes, row_bytes);
    // a part off a page, past the arena or of no row is refused
    assert_eq!(
        place_gather_part(
            arena,
            0,
            GatherPart {
                start: start + 1,
                row_bytes
            },
            1
        ),
        None
    );
    assert_eq!(
        place_gather_part(
            start,
            0,
            GatherPart {
                start: arena,
                row_bytes
            },
            1
        ),
        None
    );
    assert_eq!(
        place_gather_part(
            arena,
            0,
            GatherPart {
                start,
                row_bytes: 0
            },
            1
        ),
        None
    );
}

/// **A floor's cache is raised to a lone prompt's bytes and never lowered** (a drafter's room beside a lone 32K prompt,
/// the coordinator's prefill-first rule of 2026-12-11): the other terms stay.
///
/// **Mutation caught:** the cache replaced by a smaller prompt's bytes, or the prompt's bytes added to the cache.
#[test]
fn a_floors_cache_is_at_least_the_lone_prompt() {
    let floor = BudgetFloor::resident(11, 13, 17, 19);
    assert_eq!(floor.with_cache_at_least(5).bytes(), floor.bytes());
    assert_eq!(floor.with_cache_at_least(17), floor);
    assert_eq!(floor.with_cache_at_least(100).bytes(), 11 + 13 + 100 + 19);
}

#[test]
fn the_layered_host_bound_covers_every_larger_fit_including_the_first_staged_seam() {
    use super::GatherPart;
    let page = SPILL_PAGE;
    let arena = 19 * page + 1;
    for pages in [1, 2, 4] {
        let granule = NonZeroU64::new(pages * page).unwrap();
        for table in [arena, 6 * page, 7 * page, 13 * page] {
            let part = GatherPart {
                start: table,
                row_bytes: u64::from(table != arena) * 32,
            };
            for slot in [0, 3 * page] {
                let actual = |ask: u64| {
                    if ask >= arena {
                        return 0;
                    }
                    let card = (ask / page * page).min(table);
                    let taken = if card < table && card > 2 * slot {
                        2 * slot
                    } else {
                        0
                    };
                    arena.next_multiple_of(page) - (card - taken)
                };
                for ask in (0..20).map(|p| p * page).chain([
                    6 * page - 1,
                    6 * page + 1,
                    7 * page - 1,
                    arena,
                ]) {
                    let split = WeightsSplit::predicted(
                        WeightsOnCard::AtMost(ask),
                        KvPoolSize::FitDevice,
                        arena,
                        arena,
                        0,
                        granule,
                        0,
                        0,
                    );
                    let exact = part.layered_host_split(split, 256, slot, None).unwrap();
                    assert_eq!(exact.in_host(), actual(ask));
                    assert_eq!(split.on_device(), ask.min(arena));
                    let fit = part
                        .layered_host_split(split, 256, slot, Some(granule))
                        .unwrap();
                    let worst = (0..=20)
                        .map(|n| n * granule.get())
                        .filter(|n| *n >= ask)
                        .chain([ask, arena])
                        .map(actual)
                        .max()
                        .unwrap();
                    assert_eq!(fit.in_host(), worst);
                }
            }
        }
    }
    let table = GatherPart {
        start: 8 * page,
        row_bytes: 4096,
    };
    assert!(table.layered_parts(arena, page, u64::MAX, page).is_none());
    assert!(table.layered_parts(arena, page, 256, 1 << 63).is_none());
    assert!(table.layered_parts(arena, page, 256, 1).is_none());
    assert!(
        GatherPart {
            start: 13,
            row_bytes: 64
        }
        .layered_parts(arena, page, 256, page)
        .is_none()
    );
}
