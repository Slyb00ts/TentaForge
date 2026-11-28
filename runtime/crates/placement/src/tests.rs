// =============================================================================
// File: tests.rs
// Description: The witnesses for the placement arithmetic: the fit, the charge, the headroom, the
//              seam, and the one guarded road a device share exists by.
// Example: cargo test -p tenta-placement
// =============================================================================

use super::{
    ArenaPlacer, BudgetBaseline, CardBlocks, ChargeRule, DeviceMemory, DeviceReading, KvPool,
    KvPoolSize, MovableBlocks, Placement, PlacementDecision, PoolPlan, Seamed, WeightsArena,
    WeightsOnCard, blocks_that_fit, blocks_within, cache_arena, fit_pool, gcd, pool_blocks_of,
    seam_step, smallest_useful_cache,
};
use crate::decision::bytes_of;
use std::cell::Cell;
use std::io;
use std::num::NonZeroU64;

/// **The headroom these tests fit with**, the figure `backends/amd` reports. It was this crate's
/// own `HEADROOM` until slice S5 made it the backend's (ADR-0039); the arithmetic under
/// test takes it from the charge rule, so a test that wrote it anywhere else would be testing a
/// second copy.
const HEADROOM: u64 = 512 * 1024 * 1024;

/// The rule `backends/amd` passes: two mebibytes charged, a four-kibibyte page aligned to, half a
/// gibibyte left free. Named here so that what these tests hold is the arithmetic and not one
/// card's numbers.
fn a_charge_rule(granule: u64, page: u64) -> ChargeRule {
    ChargeRule::new(
        NonZeroU64::new(granule).expect("a granule"),
        NonZeroU64::new(page).expect("a page"),
        NonZeroU64::new(HEADROOM).expect("a headroom"),
    )
}

fn amd_shaped() -> ChargeRule {
    a_charge_rule(2 * 1024 * 1024, 4096)
}

/// One layer's key half and value half for a pool of `blocks`, each block costing half of
/// `a_block`. Linear, so every count below is arithmetic rather than a band.
fn halves_of(a_block: u64) -> impl Fn(usize) -> io::Result<(u64, u64)> {
    move |blocks: usize| Ok((blocks as u64 * a_block / 2, blocks as u64 * a_block / 2))
}

/// **How much of a pool a device holds**, through the one road there is: a whole plan. The tests
/// below read the share off it, because `card_blocks` is private and [`PoolPlan::decide`] is the
/// only way in — which is the property
/// `a_device_share_has_no_ordering_and_no_constructor_a_shipped_build_can_reach` holds the crate to.
#[allow(clippy::too_many_arguments)]
fn share(
    pool_blocks: usize,
    available: Option<u64>,
    ask: KvPoolSize,
    layers: usize,
    charge: ChargeRule,
    per_block: &[u64],
    bytes_for: &impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<CardBlocks> {
    PoolPlan::decide(
        pool_blocks,
        None,
        available,
        ask,
        layers,
        charge,
        per_block,
        bytes_for,
    )
    .map(PoolPlan::on_the_card)
}

/// **A pool fitted to a budget is the largest whose buffers fit it, never more than the whole
/// product.**
///
/// Moved out of `backends/amd`'s `a_pool_fitted_to_the_card_is_the_largest_that_fits`, whose
/// remaining half — that the fit's road and the allocation's road answer the same number for that
/// backend's own row shapes — stays there, because it is about that backend's sizes.
///
/// **Mutation.** Return one block more than fits, drop the layer count from the budget, exceed the
/// whole product, or answer a size that overflows as fitting: this fails.
#[test]
fn a_pool_fitted_to_a_budget_is_the_largest_that_fits() {
    let whole = 256;
    let per_layer = |blocks: usize| -> io::Result<u64> { Ok(blocks as u64 * 65_536 + 1_024) };
    let bytes_of = |blocks: usize| 40 * per_layer(blocks).expect("a size");

    let exact = bytes_of(100);
    assert_eq!(
        blocks_that_fit(exact, 40, whole, per_layer).expect("a fit"),
        100
    );
    assert_eq!(
        blocks_that_fit(exact - 1, 40, whole, per_layer).expect("a fit"),
        99
    );
    assert_eq!(
        blocks_that_fit(u64::MAX, 40, whole, per_layer).expect("a fit"),
        whole,
        "a device with room for everything was given more than the whole product"
    );
    assert_eq!(
        blocks_that_fit(bytes_of(0), 40, whole, per_layer).expect("a fit"),
        0,
        "a budget of only the slack holds no block"
    );
    assert_eq!(
        blocks_that_fit(bytes_of(whole) - 1, 40, whole, per_layer).expect("a fit"),
        whole - 1,
        "one byte short of the whole product holds one block less"
    );
    assert_eq!(
        blocks_that_fit(per_layer(10).expect("a size"), 0, whole, per_layer).expect("a fit"),
        10,
        "no layers was counted as nothing to fit rather than as one"
    );
    assert_eq!(
        blocks_that_fit(
            u64::MAX,
            3,
            whole,
            |blocks| Ok(u64::MAX / 2 + blocks as u64)
        )
        .expect("a fit"),
        0,
        "a size that overflows over the layers was counted as fitting"
    );
    blocks_that_fit(u64::MAX, 40, whole, |_| {
        Err(io::Error::other("a block of no known size"))
    })
    .expect_err("a size that refuses is not a fit of everything");
}

/// **A fitted pool keeps the headroom by the driver's count, and a device with no room for one
/// block is a refusal with the numbers, not a pool of nothing.**
///
/// The granule was found by measurement and then defended twice: the first fit counted raw sizes
/// and left the headroom short by the rounding of every buffer, which grows with the layers.
///
/// **Mutation.** Fit raw sizes instead of what the driver charges, fit without the headroom,
/// subtract the headroom from a device that has less than it, or return a pool of zero blocks: this
/// fails.
#[test]
fn a_fitted_pool_keeps_its_headroom_by_the_drivers_count() {
    let charge = amd_shaped();
    let whole = 256;
    // A half that is one byte past a whole granule, so that what the driver charges and what the
    // buffer costs are different numbers and the fit has to use the first.
    let pair = |blocks: usize| -> io::Result<(u64, u64)> {
        let half = blocks as u64 * (charge.granule() + 1);
        Ok((half, half))
    };
    let raw = |blocks: usize| {
        let (keys, values) = pair(blocks).expect("a size");
        40 * (keys + values)
    };
    let charged_of = |blocks: usize| {
        let (keys, values) = pair(blocks).expect("a size");
        40 * (charge.charged(keys) + charge.charged(values))
    };
    // A second road to the same number: every size walked, largest first.
    let reference = |budget: u64| {
        (0..=whole)
            .rev()
            .find(|blocks| charged_of(*blocks) <= budget)
            .unwrap_or(0)
    };

    assert_eq!(charge.charged(1), charge.granule());
    assert_eq!(charge.charged(charge.granule()), charge.granule());
    assert_eq!(charge.charged(charge.granule() + 1), 2 * charge.granule());
    assert_eq!(charge.charged(0), 0);

    let fitted = fit_pool(HEADROOM + raw(100), 40, whole, charge, pair).expect("a fit");
    assert_eq!(fitted, reference(raw(100)));
    assert!(
        fitted < 100,
        "{fitted} blocks in a budget that holds 100 only before the driver rounds each buffer"
    );
    // And the headroom itself, in a figure that has nothing to do with the rounding.
    assert_eq!(
        blocks_within(HEADROOM + charged_of(7), 40, whole, charge, &pair).expect("a fit"),
        7,
        "the headroom was not kept out of the budget the fit searches over"
    );
    assert!(
        blocks_within(charged_of(7), 40, whole, charge, &pair).expect("a fit") < 7,
        "a device holding exactly seven blocks' worth fitted all seven: the headroom is not being \
         kept out of the budget"
    );
    assert_eq!(
        blocks_within(HEADROOM + charged_of(1) - 1, 40, whole, charge, &pair).expect("a fit"),
        0,
        "a device holding the headroom and one byte short of a block fitted a block anyway"
    );

    let refused = fit_pool(HEADROOM + charged_of(1) - 1, 40, whole, charge, pair)
        .expect_err("a device with room for no block was given a pool of nothing");
    assert_eq!(refused.kind(), io::ErrorKind::OutOfMemory);
    assert!(refused.to_string().contains("512 MiB"), "{refused}");
    let starved = fit_pool(HEADROOM / 2, 40, whole, charge, pair)
        .expect_err("a device with less than the headroom was fitted");
    assert_eq!(starved.kind(), io::ErrorKind::OutOfMemory);
}

/// **The seam lands on a page in every one of a layer's arenas, and on the same block in both.**
///
/// The alignment was per row, inside the backend's arena cut, and the two rows of one layer do not
/// have the same step: a four-bit key block of sixteen positions is 9 216 bytes, so
/// `4096 / gcd(4096, 9216) = 4`, while its paired eight-bit value block is 16 384 and steps by one.
/// Out of the same decision the key arena kept 60 blocks and the value arena 63, so blocks 60, 61
/// and 62 had their values in the card's memory and their keys across the bus.
///
/// **Mutation.** Align per row again, take the first step instead of the least common multiple, or
/// drop the alignment: this fails.
///
/// **What no test here can kill**, said rather than hidden: every step divides the page and a page
/// is a power of two, so every step is a power of two and their least common multiple *is* the
/// largest of them. Writing `.max()` instead of the fold is an equivalent mutant on every input a
/// power-of-two page can produce. The fold is kept because it is the rule — the smallest count both
/// arenas land a page on — and because a device whose page is not a power of two would need it.
#[test]
fn a_seam_step_is_a_whole_page_in_every_arena_of_a_layer() {
    let charge = amd_shaped();
    let page = charge.page();
    let (keys, values) = (9_216u64, 16_384u64);
    assert_eq!(
        (page / gcd(page, keys), page / gcd(page, values)),
        (4, 1),
        "the two arenas of a layer no longer disagree, so this test is guarding nothing"
    );
    assert_eq!(
        seam_step(charge, &[keys, values]),
        4,
        "the pair's step is not the least common multiple of the two, so one arena's seam falls \
         inside a block"
    );
    // **Every arena, not the first one.** Written both ways round because the production pair is
    // keys first and the key arena is the one that steps: reading only the first would answer 4
    // here and 1 below, and the second spelling is the one that catches it.
    assert_eq!(
        seam_step(charge, &[values, keys]),
        4,
        "the pair's step depends on which of a layer's arenas is named first, so an arena after \
         the first has its seam fall inside a block"
    );
    // A block that is already a whole page costs nothing.
    assert_eq!(seam_step(charge, &[32_768, 32_768]), 1);
    assert_eq!(
        seam_step(charge, &[32_768, values]),
        1,
        "a pair that is already aligned gave up blocks anyway"
    );
    // Bounded by a page, and a zero-sized arena does not make it zero.
    assert_eq!(
        seam_step(charge, &[0]),
        1,
        "a zero-cost block gave a step of zero"
    );
    assert_eq!(
        seam_step(charge, &[]),
        1,
        "no arena at all is a step of one"
    );
    assert!(
        (1..=page as usize).contains(&seam_step(charge, &[1, 3, 5])),
        "the step escaped the page it divides"
    );
    // The page is the caller's: a device with a larger page steps further for the same block.
    assert_eq!(
        seam_step(a_charge_rule(2 * 1024 * 1024, 16_384), &[9_216]),
        16
    );
}

/// **A device keeps the blocks it has room for, cut back to a seam — and gives up nothing when it
/// holds the whole pool.**
///
/// The round-down ran unconditionally, so a card that held the whole pool gave up blocks to an
/// alignment for a boundary that does not exist: 63 blocks of the narrow pair became 60 and
/// 1.17 MiB of cache crossed the bus with no `--kv-in-host` asked for, and a fitted pool of one to
/// three blocks went to zero — the whole cache in host memory on a card the fit had just said could
/// hold it.
///
/// **Mutation.** Align unconditionally, drop the headroom or the granule from the split, or answer
/// more blocks than fit: this fails.
#[test]
fn the_device_keeps_the_blocks_it_fits_and_the_seam_falls_on_a_page() {
    let charge = amd_shaped();
    let (keys, values) = (9_216u64, 16_384u64);
    // A block costs the fit a whole granule in each arena, so the fit's answer is exact and this
    // test is about the alignment rather than about the search. The page geometry is the narrow
    // pair's, which is what `per_block` is for: the two are independent inputs.
    let a_block = 2 * charge.granule();
    let per_layer = halves_of(a_block);
    let seam = |pool: usize, card: u64| {
        share(
            pool,
            Some(card),
            KvPoolSize::FitDevice,
            1,
            charge,
            &[keys, values],
            &per_layer,
        )
        .expect("a seam")
        .get()
    };

    for pool in 0..=32usize {
        assert_eq!(
            seam(pool, u64::MAX),
            pool,
            "a device with room for the whole pool gave {pool} blocks up to an alignment for a \
             seam that does not exist"
        );
    }

    // A real seam: the device holds 63 of a thousand blocks, and the seam takes 60 — the largest
    // count both arenas can page-align.
    let kept = seam(1_000, HEADROOM + 63 * a_block);
    assert_eq!(
        kept, 60,
        "the seam kept a count that is not a whole page of keys"
    );
    for bytes in [keys * kept as u64, values * kept as u64] {
        assert_eq!(
            bytes % charge.page(),
            0,
            "an arena's seam fell {} bytes into a page",
            bytes % charge.page()
        );
    }
    // Below the step the only count that keeps every block whole on one side is zero.
    for blocks in 1..=3u64 {
        assert_eq!(
            seam(1_000, HEADROOM + blocks * a_block),
            0,
            "a device with room for {blocks} blocks of a four-block granularity kept some of them, \
             which means a block is split between the device and host memory"
        );
    }
    for blocks in 1..=32u64 {
        let kept = seam(1_000, HEADROOM + blocks * a_block);
        assert!(
            kept as u64 <= blocks && kept as u64 + 4 > blocks,
            "a device with room for {blocks} blocks kept {kept}"
        );
        assert_eq!(
            kept % 4,
            0,
            "a kept count of {kept} is not a whole page of keys"
        );
    }
    // **And the headroom is subtracted here too**, not only by the pool fit: a device holding one
    // block's worth and nothing over keeps none.
    assert_eq!(
        seam(1_000, a_block * 4),
        0,
        "a device holding four blocks' worth and nothing over the headroom kept them anyway: the \
         headroom is not being subtracted from the split"
    );

    // **And the split charges what the driver charges**, which every size above hides: they are
    // whole granules, so `charged` is the identity on them and dropping it changes no count here.
    // A half one byte past a granule costs two, so a device with room for eight raw halves holds
    // four blocks, and only four.
    let a_byte_over = |blocks: usize| -> io::Result<(u64, u64)> {
        let half = blocks as u64 * (charge.granule() + 1);
        Ok((half, half))
    };
    let charged_seam = |pool: usize, card: u64| {
        share(
            pool,
            Some(card),
            KvPoolSize::FitDevice,
            1,
            charge,
            &[charge.page(), charge.page()],
            &a_byte_over,
        )
        .expect("a seam")
        .get()
    };
    // A pool of `n` costs `2n(granule + 1)` raw and `2(n + 1)` whole granules charged, so nine
    // granules hold four blocks by their sizes and three by what the driver takes for them.
    assert_eq!(
        charged_seam(1_000, HEADROOM + 9 * charge.granule()),
        3,
        "the split fitted raw sizes rather than what the driver charges: nine granules hold four \
         blocks only until each half is rounded up to a whole one"
    );
}

/// **The one road to a share takes the ask, and it does not answer for an ask the evidence does not
/// match.**
///
/// `every_block_on_the_card(pool_blocks)` was a free constructor for a type whose entire purpose is
/// not having one, and moving it inside the split renamed it rather than removing it: a second call
/// with no reading still minted a whole-pool answer beside the real one, 229 tests green.
///
/// **Mutation.** Drop either guard, or let an arithmetic refusal answer "every block on the device":
/// this fails.
#[test]
fn a_share_is_refused_when_the_ask_and_the_evidence_disagree() {
    let charge = amd_shaped();
    let per_layer = halves_of(2 * charge.granule());
    let with_a_reading = |ask| {
        share(
            1_000,
            Some(u64::MAX),
            ask,
            1,
            charge,
            &[4_096, 4_096],
            &per_layer,
        )
    };
    let without = |ask| share(1_000, None, ask, 1, charge, &[4_096, 4_096], &per_layer);

    for named in [KvPoolSize::Whole, KvPoolSize::Positions(64)] {
        assert_eq!(
            without(named)
                .expect("an ask that does not read the device")
                .get(),
            1_000,
            "an ask that names its own pool holds every block of it on the device"
        );
        assert!(
            with_a_reading(named).is_err(),
            "a pool that was not fitted to the device was split against a reading of it, which is \
             how a whole-pool answer used to be minted beside the real one"
        );
    }
    for read in [KvPoolSize::FitDevice, KvPoolSize::FitBudget(1 << 30)] {
        assert!(
            without(read).is_err(),
            "a fitted pool put every block on the device without a reading of it"
        );
        assert_eq!(
            with_a_reading(read).expect("a fit").get(),
            1_000,
            "a device with room for the whole pool keeps it"
        );
    }

    // **And it fails closed.** `unwrap_or(pool_blocks)` answered "every block on the device" when
    // the arithmetic refused — the wrong direction for a memory placement to guess in, and untested
    // until an arithmetic refusal was fed to it.
    assert!(
        share(
            1_000,
            Some(u64::MAX),
            KvPoolSize::FitDevice,
            1,
            charge,
            &[4_096],
            &|_| Err(io::Error::other("a block of no known size")),
        )
        .is_err(),
        "an arithmetic refusal put every block of the pool on the device instead of stopping"
    );
}

/// **A plan carries the pool and the seam through it together**, so there is no second call to ask
/// for one of them beside the other — and the seam it carries is the one its own inputs decide.
///
/// **Mutation.** Split a pool other than the one the plan reports, report a fit the caller did not
/// make, or answer the whole pool where the reading holds a prefix of it: this fails.
#[test]
fn a_plan_carries_the_seam_it_was_decided_with() {
    let charge = amd_shaped();
    let a_block = 2 * charge.granule();
    let per_layer = halves_of(a_block);
    let page_aligned = [charge.page(), charge.page()];

    // An ask that names its own pool: every block of it, and no fit to report.
    let named = PoolPlan::decide(
        512,
        None,
        None,
        KvPoolSize::Whole,
        1,
        charge,
        &page_aligned,
        &per_layer,
    )
    .expect("a named pool");
    assert_eq!(named.blocks(), 512);
    assert_eq!(named.fitted_to(), None);
    assert_eq!(
        named.on_the_card().get(),
        512,
        "a pool the operator named is held whole by the device it was not fitted to"
    );

    // A fitted ask whose device holds seven of the pool's blocks: the plan reports the pool it was
    // given, the budget it was fitted against, and the seven.
    let fitted = PoolPlan::decide(
        512,
        Some(1 << 30),
        Some(HEADROOM + 7 * a_block),
        KvPoolSize::FitDevice,
        1,
        charge,
        &page_aligned,
        &per_layer,
    )
    .expect("a fitted pool");
    assert_eq!(
        fitted.blocks(),
        512,
        "the plan reports a pool it was not cut for"
    );
    assert_eq!(fitted.fitted_to(), Some(1 << 30));
    assert_eq!(
        fitted.on_the_card().get(),
        7,
        "the seam the plan carries is not the one its own pool, reading and charge decide"
    );
}

/// **A device share has no ordering and no value constructor a shipped build can reach.**
///
/// Two defeats, both of which survived every value test in the tree:
/// `let blocks_on_the_card = pool_blocks.max(blocks_on_the_card);` written after the guarded call,
/// and `for_the_seam.max(every_block_on_the_card(pool_blocks))` — the very line the commit that
/// introduced the type said would not compile. Both need an `Ord` this type must not derive. The
/// third is the gate on the test constructor: it was `conformance` once, which is what the card
/// runs enable, so the shipped build had the constructor.
///
/// **Mutation.** Derive an ordering, write `.max(` on a block count, make the test constructor
/// unconditional or widen its gate: this fails.
#[test]
fn a_device_share_has_no_ordering_and_no_constructor_a_shipped_build_can_reach() {
    // **Every file that can see the private field**, not only the one that declares it. A child
    // module sees its parent's private items, so `report.rs` could write `crate::CardBlocks(n)` and
    // a census of `lib.rs` alone would not notice. The directory is walked so that a new module is
    // on the list by existing rather than by somebody remembering to add it.
    let mut files: Vec<String> = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
        .expect("this crate's source")
        .map(|entry| {
            entry
                .expect("a directory entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        ["decision.rs", "lib.rs", "report.rs", "tests.rs"],
        "this crate grew a source file the census below does not read"
    );
    let source = [
        include_str!("lib.rs"),
        include_str!("report.rs"),
        include_str!("decision.rs"),
    ]
    .join("\n");
    assert!(
        !source.contains("/*"),
        "this crate grew a block comment, which the comment stripper below does not understand"
    );
    let code: String = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");

    assert!(
        code.contains(
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub struct CardBlocks(usize);"
        ),
        "the device share's derives changed: an ordering on this type is what let a caller raise a \
         seam to the whole pool one statement after the call that decided it"
    );
    assert_eq!(
        code.matches(".max(").count(),
        1,
        "this crate writes `.max(` a different number of times. The one it is allowed is \
         `layers.max(1)` in the search — a count of layers, never of blocks; every other one is a \
         block count or a byte count being raised past what was decided. The smallest useful \
         cache's two (a count of seats and of layers) moved to the host half with its arithmetic \
         in slice S5, and `the_host_half_raises_no_block_count` counts them there"
    );
    // The ways a share is spelled into existence, counted: the declaration, the two inside the one
    // private function that makes them, and the fixture. A fifth is a road round the guard.
    assert_eq!(
        code.matches("CardBlocks(").count(),
        5,
        "the device share is constructed a different number of times: once declared, three times \
         inside `card_blocks` — the pool an ask named, the pool a device holds whole, and the \
         aligned prefix — and once by the fixture. A different number is another way to mint one"
    );
    // **And it is spelled that way and no other.** The census above counts one spelling; `Self(n)`
    // inside the `impl` is the same constructor under a name it does not match, which is how a
    // count of a spelling is usually defeated.
    assert_eq!(
        code.matches("Self(").count(),
        0,
        "this crate builds a tuple struct through `Self(`, which the census of `CardBlocks(` does \
         not see"
    );
    // **And the one function that makes them is private.** `pub fn card_blocks` — or a `pub` pair
    // of constructors on the type, which is what the first draft of this extraction published — is
    // `every_block_on_the_card(pool_blocks)` restored, and wider than it ever was.
    assert!(
        code.contains("\nfn card_blocks(\n"),
        "the one function that makes a device share is no longer private to this crate, so a \
         whole-pool answer can be minted beside the real one from anywhere in the workspace"
    );
    assert!(
        code.contains(
            "    #[cfg(feature = \"fixture\")]\n    #[must_use]\n    pub const fn for_a_test(blocks: usize) -> Self {"
        ),
        "the test constructor's gate moved. `cfg(test)` cannot cross a crate boundary and \
         `conformance` is what the card runs enable, so `fixture` — off by default, taken through \
         a development dependency — is the narrowest gate that works"
    );
    assert_eq!(
        code.matches("pub const fn for_a_test(blocks: usize) -> Self {")
            .count(),
        1,
        "there is more than one value constructor for a device share"
    );
}

/// **An ask reads the device or names its own pool, and one place decides which.**
#[test]
fn only_a_fitted_ask_reads_the_device() {
    assert!(KvPoolSize::FitDevice.reads_the_card());
    assert!(KvPoolSize::FitBudget(1).reads_the_card());
    assert!(!KvPoolSize::Whole.reads_the_card());
    assert!(!KvPoolSize::Positions(64).reads_the_card());
}

/// **The fixture's constructor is compiled and run by this crate's own suite**, not only by the
/// backend that takes it through a development dependency. A `#[cfg]` arm nothing in its own crate
/// builds is an arm that rots.
#[cfg(feature = "fixture")]
#[test]
fn a_share_a_test_names_is_the_count_it_was_named_with() {
    assert_eq!(CardBlocks::for_a_test(60).get(), 60);
    assert_eq!(CardBlocks::for_a_test(0).get(), 0);
}

// ---- the two reports (TF-P02-068 phase C, slice S2) ------------------------------------------

/// An arena a test names: its whole size and the device's part of it.
struct Piece {
    size: u64,
    card: u64,
}

impl Seamed for Piece {
    fn size(&self) -> u64 {
        self.size
    }

    fn card_bytes(&self) -> u64 {
        self.card
    }

    fn streamed_bytes(&self) -> u64 {
        0
    }
}

/// **A plan built the way the splitting engine builds one**, through [`Placement::reported`]: the
/// cache comes in as an arena whose size and device part are the two cache figures, rather than as
/// the figures themselves.
#[allow(clippy::too_many_arguments)]
fn plan_of(
    opened_with: u64,
    now: u64,
    weights: u64,
    weights_on_card: u64,
    cache: u64,
    cache_on_card: u64,
    on_the_card: u64,
    in_host_memory: u64,
) -> Placement {
    let keys = [Piece {
        size: cache,
        card: cache_on_card,
    }];
    Placement::reported(
        opened_with,
        now,
        weights,
        weights_on_card,
        0,
        &[&keys, &[]],
        on_the_card,
        in_host_memory,
    )
}
/// **The plan's parts add up to its whole, its residue keeps its size, and it says when its
/// own invariant does not hold.**
///
/// `working` is a subtraction from the ledger's total rather than a fourth counter, exactly so
/// the three named parts cannot sum to less than the whole. It is a **saturating** subtraction,
/// so when the two engine-supplied figures exceed the ledger it clamps and they sum to *more* —
/// the opposite of the guarantee. That case is not reachable from the engines today and is
/// pinned here anyway, because `consistent` exists to say which it is.
///
/// Moved from `backends/amd`'s `kernels/chunk.rs` with the report (TF-P02-068 slice S2), and now
/// built through [`Placement::reported`] — the engines' own constructor, over arenas a test names —
/// where it used to be built by a forge that set the two cache figures directly.
///
/// **Mutation.** Saturate `measured`, read `weights_in_host` or `cache_in_host` off the whole,
/// subtract the whole cache in `working`, or let `consistent` wrap: this fails.
#[test]
fn a_placement_plans_parts_add_up_to_what_the_ledger_counted() {
    let gib = 1024 * 1024 * 1024;
    // Four gibibytes of weights, three of them on the card and one in host memory.
    let plan = plan_of(
        8 * gib,
        2 * gib,
        4 * gib,
        3 * gib,
        3 * gib,
        3 * gib / 2,
        23 * gib / 4,
        4 * 1024 * 1024,
    );
    assert_eq!(
        plan.working(),
        23 * gib / 4 - 3 * gib - 3 * gib / 2,
        "what is left of the ledger once the weights and the cache are named is the working set"
    );
    assert_eq!(
        plan.weights_on_card() + plan.cache_on_card() + plan.working(),
        plan.on_the_card(),
        "the three named parts are the whole of what the ledger counted — and it is the weights \
         ON THE CARD that count, not the whole arena: the rest is in host memory and the ledger \
         never put it on the card"
    );
    assert_eq!(
        plan.weights_in_host(),
        gib,
        "and the arena less what the card holds of it is what host memory holds"
    );
    // **The cache splits the same way, and the card is charged only for its half.** Passing
    // the whole pool where the on-card half belongs is what made a correct 4 GiB placement
    // report `working=0 consistent=false`: a pool of 8.06 GiB against an on-card total of 4.
    assert_eq!(
        plan.cache_in_host(),
        3 * gib / 2,
        "the pool less what the card holds of it is what host memory holds"
    );
    assert!(
        plan.working() < plan.cache(),
        "the fixture no longer distinguishes the two cache figures, so it can no longer see \
         the whole pool being charged to the card"
    );
    assert!(plan.consistent(), "and the two named figures fit inside it");
    assert_eq!(plan.measured(), 6 * gib as i64);
    assert_eq!(plan.unaccounted(), 6 * gib as i64 - 23 * gib as i64 / 4);

    // **A card that gained memory, with the size of what it gained.** `measured` was a
    // saturating subtraction, so this clamped to zero and every such card answered the same
    // residue however much it gained — while the doc beneath it claimed the magnitude survived.
    let freed = plan_of(2 * gib, 3 * gib, gib / 2, gib / 2, 0, 0, gib / 2, 0);
    assert_eq!(
        freed.measured(),
        -(gib as i64),
        "the card has a gibibyte more free than it started with, and that is the number"
    );
    assert_eq!(
        freed.unaccounted(),
        -(gib as i64) - gib as i64 / 2,
        "the residue is the card's own movement less what this process counted, both ways"
    );

    // **The invariant `working` exists for, in the case it cannot enforce.** Weights and cache
    // are the engine's two figures; the ledger cannot check them, so the plan says whether they
    // fit rather than clamping in silence.
    let impossible = plan_of(0, 0, 4 * gib, 4 * gib, 4 * gib, 4 * gib, gib, 0);
    assert!(!impossible.consistent());
    assert_eq!(impossible.working(), 0, "the subtraction saturates");
    assert!(
        impossible.weights_on_card() + impossible.cache() + impossible.working()
            > impossible.on_the_card(),
        "and when it saturates the parts sum to more than the whole, which is why the plan has \
         to be able to say so"
    );

    // **And a sum that overflows is not a sum that fits.** `consistent` was a bare `+`, which
    // wraps in release — and a wrapped sum can land at or under the ledger's total and answer
    // `true` for a plan that is not consistent. Nothing asserted it until the report moved.
    let overflowing = plan_of(0, 0, u64::MAX, u64::MAX, 2, 2, 1, 0);
    assert!(
        !overflowing.consistent(),
        "weights and cache whose sum overflows were called consistent with a ledger of one byte"
    );
}

/// **Both cache figures are read off every arena of both halves, each off its own seam.**
///
/// The constructor takes the arenas because a call site that took two sums passed the wrong one,
/// twice. What is left to get wrong is the reading itself: every figure below is distinct, so
/// reading the whole where the device part goes, reading one half only, or reading one arena of a
/// half only, lands on a number no other reading gives.
///
/// **Mutation.** Map `size` where `card_bytes` goes (or the reverse), take the first half only, or
/// take the first arena of each half: this fails.
#[test]
fn a_plan_reads_both_cache_figures_off_every_arena_it_is_handed() {
    let keys = [Piece { size: 1, card: 1 }, Piece { size: 20, card: 10 }];
    let values = [
        Piece {
            size: 300,
            card: 100,
        },
        Piece {
            size: 4000,
            card: 0,
        },
    ];
    let plan = Placement::reported(9, 8, 7, 6, 0, &[&keys, &values], 5000, 4);
    assert_eq!(
        plan.cache(),
        4321,
        "the whole cache is every arena of both halves"
    );
    assert_eq!(
        plan.cache_on_card(),
        111,
        "the device's part is every arena's own seam, not its size"
    );
    assert_eq!(plan.cache_in_host(), 4210);
    assert_eq!(
        (
            plan.opened_with(),
            plan.now(),
            plan.weights(),
            plan.weights_on_card(),
            plan.on_the_card(),
            plan.in_host_memory(),
        ),
        (9, 8, 7, 6, 5000, 4),
        "a figure went into the wrong field"
    );

    // **An engine whose weight arena and cache arenas may all be split** reads its weights' device
    // part off the weight arena's own seam and both cache figures off the cache arenas'. Every
    // figure distinct, so a transposed field, the arena's size read where its seam goes, or a cache
    // said to be all on the device lands on a number nothing else gives.
    let split = Placement::of_arenas(
        9,
        8,
        700,
        &Piece {
            size: 704,
            card: 300,
        },
        &[&keys, &values],
        5000,
        4,
    );
    assert_eq!(
        (
            split.weights(),
            split.weights_on_card(),
            split.weights_in_host(),
            split.cache(),
            split.cache_on_card(),
            split.cache_in_host(),
        ),
        (700, 300, 400, 4321, 111, 4210),
        "the weights' device part is not the arena's own seam, or the cache is not read off its \
         arenas"
    );
    assert_eq!(
        (
            split.opened_with(),
            split.now(),
            split.on_the_card(),
            split.in_host_memory()
        ),
        (9, 8, 5000, 4)
    );
    // **Placed whole, an arena is page-rounded past the model's bytes**, and the report says the
    // model's bytes: what `wholly_resident` answered for that arena before the engine could split.
    let whole = Placement::of_arenas(
        9,
        8,
        700,
        &Piece {
            size: 704,
            card: 704,
        },
        &[&keys, &values],
        5000,
        4,
    );
    assert_eq!(
        (
            whole.weights(),
            whole.weights_on_card(),
            whole.weights_in_host()
        ),
        (700, 700, 0),
        "an arena placed whole reports more weights on the device than the model has"
    );
}

/// **What an allocation may count on is the smaller of the two readings.**
///
/// Moved from `backends/amd`'s `submit/mod.rs` with [`DeviceMemory`] (TF-P02-068 slice S2); the
/// half that reads the device's own counter stayed there with the reading.
///
/// **Mutation.** Take the driver's reading alone, the device's alone, or the larger: this fails.
#[test]
fn the_memory_an_allocation_can_count_on_is_the_smaller_reading() {
    let desktop = DeviceMemory {
        kfd_available: 30,
        card_free: Some(4),
    };
    assert_eq!(
        desktop.available(),
        4,
        "a card driving a display was read as empty"
    );
    let limited = DeviceMemory {
        kfd_available: 3,
        card_free: Some(8),
    };
    assert_eq!(limited.available(), 3, "the driver's own limit was ignored");
    let unread = DeviceMemory {
        kfd_available: 5,
        card_free: None,
    };
    assert_eq!(unread.available(), 5);
}

/// **A pool report says what it was handed, field by field.**
///
/// **Mutation.** Read any accessor off another field: this fails, because every figure is distinct.
#[test]
fn a_pool_report_answers_what_the_engine_reported() {
    let reading = DeviceMemory {
        kfd_available: 9,
        card_free: Some(5),
    };
    let pool = KvPool::reported(
        256,
        200,
        7,
        Some(reading),
        KvPoolSize::FitBudget(11),
        Some(3),
    );
    assert_eq!(
        (pool.blocks(), pool.free(), pool.bytes()),
        (256, 200, 7),
        "a count went into the wrong field"
    );
    assert_eq!(pool.fitted_from(), Some(reading));
    assert_eq!(pool.asked(), KvPoolSize::FitBudget(11));
    assert_eq!(pool.fitted_to(), Some(3));
}

/// **A report has no public field, no derive beyond the five it had, and no constructor a shipped
/// build can reach that an engine does not call.**
///
/// The defeats, each of which passed every value test in its tree:
///
/// * `KvPool` had `pub` fields, and `KvPool { blocks: usize::MAX, ..pool }` off the engine's real
///   report compiled and passed 106 tests, advertising the declared window over a pool that cannot
///   back it;
/// * `Placement::for_a_test` and `KvPool::for_a_test` were behind `conformance`, and a gate a card
///   run enables is a gate the card build passes;
/// * `Placement::reported` took the cache as two numbers, and the call site passed the wrong one —
///   twice, the second time through a newtype a critic minted.
///
/// What a text census cannot say, `the_reports_are_minted_by_this_backend_alone` in `backends/amd`
/// says about the workspace: which crates can name these constructors at all.
///
/// **Mutation.** Make a field `pub`, derive `Default` (on the pinned line or its own), make either
/// test constructor unconditional, add a second one or any other function answering a report,
/// build one by assigning a field, or let `reported` take the two cache figures instead of the
/// arenas: this fails.
#[test]
fn a_report_has_no_public_field_and_no_forge_a_shipped_build_can_reach() {
    let code: String = include_str!("report.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    for report in ["Placement", "KvPool"] {
        let head =
            format!("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub struct {report} {{\n");
        let (before, after) = code
            .split_once(&head)
            .unwrap_or_else(|| panic!("`{report}`'s declaration or its derives changed"));
        // **And that derive is the only attribute on it.** A `#[derive(Default)]` on its own line
        // above the pinned one left the pinned text intact; a critic compiled it through.
        assert!(
            !before
                .lines()
                .last()
                .unwrap_or("")
                .trim_start()
                .starts_with('#'),
            "`{report}` carries an attribute above its pinned derive — a second derive is a \
             second way to make one"
        );
        let body = after.split_once("\n}").expect("the declaration ends").0;
        assert!(
            !body.contains("pub"),
            "`{report}` has a field with a visibility, and a visible field is a report a caller can \
             assemble: {body}"
        );
        assert_eq!(
            code.matches(&format!("{report} {{")).count(),
            2,
            "`{report}` is spelled as a struct literal somewhere other than its declaration and its \
             `impl`"
        );
    }
    assert_eq!(
        code.lines()
            .filter(|line| line.trim_start().starts_with("Self {"))
            .count(),
        3,
        "a report is built a different number of times: `Placement::reported`, \
         `Placement::for_a_test` and `KvPool::reported` — `Placement::of_arenas` calls `reported` \
         and the pool's forge goes through `reported`. Another one is another road to a report"
    );
    // **And nothing is built by changing one after it was made.** An ungated `pub fn` that takes
    // `Self::of_arenas(…)` and then assigns `plan.cache_on_card = x` builds no `Self {` and
    // was a forge the count above did not see. A report is `Copy` and never mutated, so the word
    // has no business here; and the functions that answer a report are exactly the five.
    assert!(
        !code
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| word == "mut"),
        "the reports' module mutates something, and a report changed after it was made is a report \
         nobody measured"
    );
    // **Built in exactly three places, however it is spelled.** A line-start count missed
    // `Some(Self { cache_on_card, ..self })` returned from an ungated `-> Option<Self>`; a critic
    // compiled it through. So every `Self {` that is not a function's opening brace is counted, and
    // a struct update — a report made from another with one figure changed — is refused outright.
    assert_eq!(
        code.matches("Self {").count() - code.matches("-> Self {").count(),
        3,
        "a report is built a different number of times than the three constructors build one"
    );
    assert!(
        !code.contains("..self") && !code.contains("..Self") && !code.contains("..*self"),
        "a report is built from another with a figure changed, which is a report nobody measured"
    );
    // **And the arena trait has no implementation in this crate.** `impl Seamed for u64`, answering
    // any number as both the whole and the device's part, let the mixed engine pass one summed
    // figure through the constructor that exists to refuse a summed figure — the arenas defeat,
    // with the backend never writing the trait's name. The one implementation is the backend's
    // (`SplitArena`, pinned there by `a_plan_is_read_off_this_backends_own_arenas`); the test arena
    // below is in `tests.rs`, which no build outside this crate's own suite compiles.
    let crate_code = format!(
        "{code}\n{}",
        include_str!("lib.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    // Nor through a macro: `whole!(Seamed, u64)` expanding to the implementation wrote neither
    // needle, and a critic kept the word count by reading one figure through a closure instead of
    // the trait's path. So the crate defines no macro, and the two reads are pinned as written.
    assert!(
        !crate_code.contains("macro_rules"),
        "this crate defines a macro, which can write an implementation no text census reads"
    );
    for read in [".map(Seamed::size)", ".map(Seamed::card_bytes)"] {
        assert_eq!(
            code.matches(read).count(),
            1,
            "`reported` no longer reads a cache figure as `{read}`"
        );
    }
    assert!(
        !crate_code.contains("Seamed for") && !crate_code.contains("impl<"),
        "this crate implements the arena trait itself, so a plan can be read off something that is \
         not an arena"
    );
    assert_eq!(
        crate_code
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|word| *word == "Seamed")
            .count(),
        // The declaration, the bound on `reported`, its two calls, the two bounds on `of_arenas`
        // (the weight arena's and the cache's since ADR-0040; it reads its figures through the
        // methods, not the path), and `lib.rs`'s re-export.
        7,
        "the arena trait is named somewhere new in this crate — under another name, perhaps, which \
         is how an implementation hides from the check above"
    );
    assert_eq!(
        code.matches("-> Self").count(),
        5,
        "a report is answered by a different number of functions: `Placement::reported`, \
         `of_arenas` and `for_a_test`, `KvPool::reported` and `for_a_test`"
    );
    assert_eq!(
        code.matches("pub const fn for_a_test(").count(),
        2,
        "there is a different number of test constructors for the two reports"
    );
    for forge in code
        .match_indices("pub const fn for_a_test(")
        .map(|(at, _)| at)
    {
        let before = &code[..forge];
        let gate = before
            .rfind("#[cfg(")
            .expect("a test constructor with no gate at all");
        assert!(
            before[gate..].starts_with("#[cfg(feature = \"fixture\")]")
                && !before[gate..].contains("fn "),
            "a report's test constructor is not behind `fixture`, the one gate no shipped build \
             enables"
        );
    }
    assert!(
        code.contains("        cache: &[&[A]],\n"),
        "`Placement::reported` no longer takes the arenas, so the two cache figures are numbers a \
         call site computes — the shape a critic bent twice"
    );
}

/// **The fixture's report constructors are compiled and run by this crate's own suite.**
#[cfg(feature = "fixture")]
#[test]
fn a_report_a_test_names_is_the_report_it_was_named_with() {
    let plan = Placement::for_a_test(1, 2, 3, 4, 5, 6, 7, 8);
    assert_eq!(plan, plan_of(1, 2, 3, 4, 5, 6, 7, 8));
    let pool = KvPool::for_a_test(1, 2, 3, None, KvPoolSize::Whole, None);
    assert_eq!(
        pool,
        KvPool::reported(1, 2, 3, None, KvPoolSize::Whole, None)
    );
}

// ---- the decisions (TF-P02-068 phase C, slice S3) --------------------------------------------

/// **A reading a test names**: of which device, what it answers, and how many more times it
/// answers before it goes stale — the backend's reading refuses once its ledger has moved, and
/// `answers` is that ledger moving under it between two asks.
struct Reading {
    device: u8,
    free: u64,
    answers: Cell<usize>,
}

impl Reading {
    fn of(device: u8, free: u64) -> Self {
        Self {
            device,
            free,
            answers: Cell::new(usize::MAX),
        }
    }

    fn stale(device: u8) -> Self {
        Self {
            device,
            free: u64::MAX,
            answers: Cell::new(0),
        }
    }
}

impl DeviceReading for Reading {
    fn available(&self) -> io::Result<u64> {
        match self.answers.get() {
            0 => Err(io::Error::other(
                "a placement decision was given a reading of the card taken 1 allocations ago",
            )),
            left => {
                self.answers.set(left - 1);
                Ok(self.free)
            }
        }
    }
}

/// **A placer a test names**: which device it allocates on, and a count of the decisions it was
/// handed, so a refusal can be seen to have allocated nothing.
struct Placer<'a> {
    device: u8,
    placed: &'a Cell<usize>,
    /// Where a placement's movable part is noted, for a test that reads it.
    moved: Option<&'a Cell<u64>>,
}

impl ArenaPlacer for Placer<'_> {
    type Arena = (u64, u64);
    type Reading = Reading;

    fn reads(&self, reading: &Reading) -> bool {
        reading.device == self.device
    }

    fn place(self, decision: PlacementDecision) -> io::Result<(u64, u64)> {
        self.placed.set(self.placed.get() + 1);
        decision
            .into_parts()
            .map(|(arena, on_the_device, movable)| {
                if let Some(moved) = self.moved {
                    moved.set(movable);
                }
                (arena, on_the_device)
            })
            .ok_or_else(|| io::Error::other("a streamed run handed to a two-tier test placer"))
    }
}

/// A baseline through the one constructor there is, from a reading of `started` for a budget, and
/// none for any other ask.
fn baseline(pool: KvPoolSize, started: u64) -> BudgetBaseline {
    BudgetBaseline::before_weights(pool, || Ok(Reading::of(0, started))).expect("a baseline")
}

/// **Where the weights go, for each of the three asks and for a device that cannot hold them.**
///
/// `Fit` is the default and is the whole of what "the engine fits itself to the machine" means for
/// the binding constraint: on a device that holds the model it is every byte on the device, and on
/// one that does not it is as much as fits with the cache still able to start. The arithmetic moved
/// here from `backends/amd` in slice S3 with its witness; the backend keeps the same assertions
/// through its own reading and placer.
///
/// **Mutation.** Drop the headroom, drop the reserve, let a small device underflow, or answer an
/// override past the arena: this fails.
#[test]
fn the_weights_take_as_much_of_the_device_as_leaves_a_cache() {
    let gib = 1024 * 1024 * 1024;
    let arena = 18 * gib;
    let cache = gib / 2;
    assert_eq!(
        bytes_of(WeightsOnCard::Fit, arena, 32 * gib, amd_shaped(), cache),
        arena,
        "a device with room for the model keeps all of it"
    );
    assert_eq!(
        bytes_of(WeightsOnCard::Fit, arena, 8 * gib, amd_shaped(), cache),
        8 * gib - HEADROOM - cache,
        "a device that cannot hold the model holds what is left after the headroom and a cache"
    );
    assert_eq!(
        bytes_of(WeightsOnCard::Fit, arena, cache, amd_shaped(), cache),
        0,
        "a device that cannot hold even the cache puts every weight in host memory"
    );
    assert_eq!(bytes_of(WeightsOnCard::Fit, arena, 0, amd_shaped(), 0), 0);
    assert_eq!(
        bytes_of(WeightsOnCard::Whole, arena, gib, amd_shaped(), cache),
        arena
    );
    assert_eq!(
        bytes_of(
            WeightsOnCard::AtMost(gib),
            arena,
            32 * gib,
            amd_shaped(),
            cache
        ),
        gib
    );
    assert_eq!(
        bytes_of(
            WeightsOnCard::AtMost(99 * gib),
            arena,
            32 * gib,
            amd_shaped(),
            cache
        ),
        arena,
        "an override larger than the arena is the arena, not a promise of memory nobody asked for"
    );
    // **A split keeps whole granules on the device** (slice S5): the driver charges a partial
    // granule whole, out of the room left for the cache. A room one byte short of a granule
    // boundary loses the partial granule; a room on the boundary loses nothing; a whole arena that
    // fits is not rounded at all.
    let granule = 2 * 1024 * 1024;
    let unaligned = 8 * gib + granule - 1;
    assert_eq!(
        bytes_of(WeightsOnCard::Fit, arena, unaligned, amd_shaped(), cache),
        8 * gib - HEADROOM - cache,
        "the device's piece of a split arena ends on a granule"
    );
    assert_eq!(
        bytes_of(
            WeightsOnCard::Fit,
            arena,
            8 * gib + granule,
            amd_shaped(),
            cache
        ),
        8 * gib + granule - HEADROOM - cache
    );
    let small_arena = gib + 1;
    assert_eq!(
        bytes_of(
            WeightsOnCard::Fit,
            small_arena,
            8 * gib,
            amd_shaped(),
            cache
        ),
        small_arena,
        "an arena the device holds whole is placed whole, to the byte"
    );
}

/// **A diagnostic budget is a smaller device for this engine**: what the engine allocated since
/// its first reading comes off it, and a real device with less still wins.
///
/// **Mutation.** Ignore what the engine took, ignore the real device, let a budget below what the
/// engine took wrap, or charge a budget to an ask that is not one: this fails.
#[test]
fn a_diagnostic_budget_is_a_smaller_device() {
    use super::decision::budgeted_available;
    // The device had 30 free at the first reading, and the engine has since taken 4 of it.
    assert_eq!(
        budgeted_available(30, 26, 8),
        4,
        "a budget of 8 less the 4 taken"
    );
    assert_eq!(
        budgeted_available(30, 26, 100),
        26,
        "a budget larger than the device"
    );
    assert_eq!(
        budgeted_available(30, 26, 3),
        0,
        "a budget below what the engine took"
    );
    // Through the baseline: only a budget is charged, and one with no baseline is the budget
    // bounded by the device.
    let started = baseline(KvPoolSize::FitBudget(8), 30);
    assert_eq!(started.budgeted(26, KvPoolSize::FitBudget(8)), 4);
    assert_eq!(
        started.budgeted(26, KvPoolSize::FitDevice),
        26,
        "a fit to the device was charged a budget nobody asked for"
    );
    let unsampled = baseline(KvPoolSize::FitDevice, 30);
    assert_eq!(unsampled.budgeted(26, KvPoolSize::FitBudget(8)), 8);
    assert_eq!(unsampled.budgeted(6, KvPoolSize::FitBudget(8)), 6);
}

/// **A budget is the only ask measured before the weights, and the measurement is a reading.**
///
/// `FitBudget(_) => None` is a one-token edit that stops `--vram-budget` charging for what the
/// engine allocated. And the constructor asks the reading, so a stale one refuses rather than
/// becoming a baseline — and an ask that is not measured never reads the device at all.
///
/// **Mutation.** Stop sampling a budget, sample another ask, or swallow the reading's refusal: this
/// fails.
#[test]
fn a_budget_is_the_only_ask_measured_before_the_weights() {
    assert!(BudgetBaseline::samples(KvPoolSize::FitBudget(1)));
    for unmeasured in [
        KvPoolSize::Whole,
        KvPoolSize::Positions(64),
        KvPoolSize::FitDevice,
    ] {
        assert!(
            !BudgetBaseline::samples(unmeasured),
            "{unmeasured:?} is measured"
        );
        let read = Cell::new(0);
        BudgetBaseline::before_weights(unmeasured, || {
            read.set(read.get() + 1);
            Ok(Reading::of(0, 1))
        })
        .expect("an unmeasured ask");
        assert_eq!(
            read.get(),
            0,
            "{unmeasured:?} read the device for a baseline it does not use"
        );
    }
    assert!(
        BudgetBaseline::before_weights(KvPoolSize::FitBudget(1), || Ok(Reading::stale(0))).is_err(),
        "a baseline was taken from a reading that had gone stale"
    );
    assert_eq!(
        baseline(KvPoolSize::FitBudget(8), 30).budgeted(26, KvPoolSize::FitBudget(8)),
        4,
        "a budget's baseline is not what the reading said"
    );
}

/// **A declared pool is its positions in whole blocks, and nothing past what the regions map.**
///
/// **Mutation.** Round a budget down, or accept a pool of zero or one larger than the regions can
/// map: this fails.
#[test]
fn a_declared_pool_is_its_positions_in_whole_blocks() {
    use super::decision::pool_blocks_for;
    let sixteen = std::num::NonZeroUsize::new(16).expect("a block");
    assert_eq!(pool_blocks_for(768, 256, sixteen).expect("a budget"), 48);
    assert_eq!(pool_blocks_for(769, 256, sixteen).expect("a budget"), 49);
    assert_eq!(
        pool_blocks_for(256 * 16, 256, sixteen).expect("every block"),
        256
    );
    let refused = pool_blocks_for(0, 256, sixteen).expect_err("a pool of nothing");
    assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        pool_blocks_for(256 * 16 + 1, 256, sixteen)
            .expect_err("a pool past the regions")
            .to_string(),
        "a pool of 4097 positions is 257 blocks, and this cache's regions can map between 1 and 256",
        "the refusal an operator reads for `--kv-positions` changed"
    );
}

/// **A weight placement reaches memory only through the placer it was made for, and only from a
/// reading that is still a reading of the device now.**
///
/// The three ways the fusion `backends/amd` held could come apart once the decision is in one crate
/// and the allocator in another: a decision divided against a stale reading, a decision handed to
/// the allocator of a device it was not read off, and a decision placed as anything but itself.
/// A refusal allocates nothing — the placer is never called.
///
/// **Mutation.** Swallow the reading's refusal, skip the device check, hand the placer another
/// arena's size, or place a budgeted fit against the raw reading: this fails.
#[test]
fn a_weight_placement_reaches_memory_only_through_the_placer_it_was_made_for() {
    let gib = 1024 * 1024 * 1024;
    let arena = 18 * gib;
    let cache = gib / 2;
    let placed = Cell::new(0);
    let on = |device| Placer {
        device,
        placed: &placed,
        moved: None,
    };
    let unmeasured = baseline(KvPoolSize::FitDevice, 0);

    assert_eq!(
        WeightsOnCard::Fit
            .arena_now(
                on(1),
                arena,
                &Reading::of(1, 8 * gib),
                unmeasured,
                KvPoolSize::FitDevice,
                amd_shaped(),
                cache,
                None,
            )
            .expect("a placement"),
        (arena, 8 * gib - HEADROOM - cache),
        "the placer was handed something other than the arena and what the device keeps of it"
    );
    assert_eq!(placed.get(), 1);

    let stale = WeightsOnCard::Fit
        .arena_now(
            on(1),
            arena,
            &Reading::stale(1),
            unmeasured,
            KvPoolSize::FitDevice,
            amd_shaped(),
            cache,
            None,
        )
        .expect_err("a stale reading was divided")
        .to_string();
    assert!(
        stale.contains("allocations ago"),
        "not the reading's own refusal: {stale}"
    );
    let whole = WeightsOnCard::Whole.arena_now(
        on(1),
        arena,
        &Reading::stale(1),
        unmeasured,
        KvPoolSize::FitDevice,
        amd_shaped(),
        cache,
        None,
    );
    assert!(
        whole.is_err(),
        "an ask that does not divide the reading still has to be made against a current one — \
         `Whole` never looking at the device is how a second call minted any answer"
    );
    assert!(
        WeightsOnCard::Fit
            .arena_now(
                on(2),
                arena,
                &Reading::of(1, 8 * gib),
                unmeasured,
                KvPoolSize::FitDevice,
                amd_shaped(),
                cache,
                None,
            )
            .is_err(),
        "a decision read off one device was placed on another"
    );
    assert_eq!(placed.get(), 1, "a refused placement allocated something");

    // Through a budget: 30 GiB at the baseline, 2 GiB taken since, a budget of 8 GiB.
    let budget = KvPoolSize::FitBudget(8 * gib);
    assert_eq!(
        WeightsOnCard::Fit
            .arena_now(
                on(1),
                arena,
                &Reading::of(1, 28 * gib),
                baseline(budget, 30 * gib),
                budget,
                amd_shaped(),
                cache,
                None,
            )
            .expect("a budgeted placement")
            .1,
        6 * gib - HEADROOM - cache,
        "the weight fit divided the device rather than what the budget left of it"
    );
}

/// **A pool is decided against a reading that is current at the fit and at the split.**
///
/// The split between the device and host memory was the one decision the freshness mechanism did
/// not cover once: it read the reading's report accessor, which claims no freshness, and an
/// allocation inserted between the fit and the split went unnoticed. The reading here answers the
/// fit and then goes stale, which is that allocation.
///
/// **Mutation.** Take the split's figure from anywhere but a fresh ask of the reading, let a fitted
/// ask decide with no reading, or let an unfitted ask take one: this fails.
#[test]
fn a_pool_is_decided_against_a_reading_current_at_the_fit_and_at_the_split() {
    let per_layer = halves_of(2 * 2 * 1024 * 1024);
    let sixteen = std::num::NonZeroUsize::new(16).expect("a block");
    let decide = |pool, reading: Option<&Reading>, in_host| {
        pool_blocks_of(
            pool,
            1_000,
            baseline(pool, 0),
            reading,
            4,
            in_host,
            &[4096, 4096],
            amd_shaped(),
            sixteen,
            &per_layer,
        )
    };
    let fresh = Reading::of(1, HEADROOM + 64 * 4 * 4 * 1024 * 1024);
    let plan = decide(KvPoolSize::FitDevice, Some(&fresh), 0).expect("a fitted pool");
    assert_eq!((plan.blocks(), plan.on_the_card().get()), (64, 64));
    assert_eq!(plan.fitted_to(), Some(fresh.free));

    assert!(decide(KvPoolSize::FitDevice, Some(&Reading::stale(1)), 0).is_err());
    let moved = Reading {
        answers: Cell::new(1),
        ..Reading::of(1, fresh.free)
    };
    assert!(
        decide(KvPoolSize::FitDevice, Some(&moved), 1 << 40).is_err(),
        "the split divided a reading the device had moved under since the fit"
    );
    assert_eq!(
        decide(KvPoolSize::FitDevice, None, 0)
            .expect_err("a fit with no reading")
            .to_string(),
        "a fitted pool needs the card's own reading and was given none"
    );
    assert!(
        decide(KvPoolSize::Whole, Some(&fresh), 0).is_err(),
        "a pool that names its own blocks took a reading it cannot use"
    );
    let whole = decide(KvPoolSize::Whole, None, 0).expect("every block");
    assert_eq!(
        (whole.blocks(), whole.on_the_card().get(), whole.fitted_to()),
        (1_000, 1_000, None)
    );
    let declared = decide(KvPoolSize::Positions(320), None, 0).expect("a declared pool");
    assert_eq!((declared.blocks(), declared.fitted_to()), (20, None));

    // **A budget, with host memory behind it: the fit and the split both divide what the budget
    // left.** 40 GiB free at the baseline, 2 GiB taken since, a budget of 4 GiB — so 2 GiB is the
    // device's; the fit adds the 10 GiB host allowance, and the split keeps on the device only what
    // the 2 GiB holds. A block costs 16 MiB over four layers. The split ignoring the budget — it
    // read the raw reading, `Ok(Some(reading.available()?))` — survived every suite in this crate
    // and in the backend at e77a0148 and in slice S3's first draft; a critic named it.
    let gib = 1024 * 1024 * 1024;
    let budget = KvPoolSize::FitBudget(4 * gib);
    let plan = pool_blocks_of(
        budget,
        1_000,
        baseline(budget, 40 * gib),
        Some(&Reading::of(1, 38 * gib)),
        4,
        10 * gib,
        &[4096, 4096],
        amd_shaped(),
        sixteen,
        &per_layer,
    )
    .expect("a budgeted pool across the bus");
    let a_block = 16 * 1024 * 1024;
    assert_eq!(
        plan.fitted_to(),
        Some(2 * gib),
        "the fit was made against something other than what the budget left"
    );
    assert_eq!(
        plan.blocks() as u64,
        (12 * gib - HEADROOM) / a_block,
        "the pool is not what the budget and the host allowance hold together"
    );
    assert_eq!(
        plan.on_the_card().get() as u64,
        (2 * gib - HEADROOM) / a_block,
        "the device keeps a share of the pool the budget did not leave it"
    );
}

/// **A cache half the device holds whole is one arena on the device, slack and all; a split half
/// keeps the blocks it was handed.**
///
/// A half is charged for its blocks and the slack rows past them; `block_run_elements` counts the
/// blocks alone, so the device's share left the slack past the seam on every run — measured as
/// `cache_in_host=1048576` on a run that asked for no split at all.
///
/// **Mutation.** Drop the whole-pool case, compare with `>` instead of `>=`, answer the whole half
/// for a split, or hand the placer another size: this fails.
#[test]
fn a_cache_half_is_placed_whole_when_the_device_holds_every_block() {
    // Six blocks of sixteen positions over a row of eight halves, and sixteen rows of slack.
    let run_bytes = |blocks: usize| Ok((blocks * 16 * 8 * 2) as u64);
    let whole = ((6 * 16 + 16) * 8 * 2) as u64;
    let placed = Cell::new(0);
    let share = |blocks: usize| {
        cache_arena(
            Placer {
                device: 1,
                placed: &placed,
                moved: None,
            },
            6,
            (CardBlocks(blocks), MovableBlocks::NONE),
            whole,
            run_bytes,
        )
        .map(|(arena, on_the_device)| {
            assert_eq!(arena, whole, "the placer was handed another half's size");
            on_the_device
        })
    };
    assert_eq!(share(6).expect("all of it"), whole);
    assert_eq!(share(10).expect("more than all of it"), whole);
    assert_eq!(share(0).expect("none"), 0);
    assert_eq!(share(2).expect("two blocks"), (2 * 16 * 8 * 2) as u64);
    assert_eq!(share(5).expect("all but one"), (5 * 16 * 8 * 2) as u64);
    assert_eq!(placed.get(), 5);
    let refused = cache_arena(
        Placer {
            device: 1,
            placed: &placed,
            moved: None,
        },
        6,
        (CardBlocks(2), MovableBlocks::NONE),
        whole,
        |_| Err(io::Error::other("a run past the table")),
    );
    assert!(
        refused.is_err(),
        "a run the table refused was placed anyway"
    );
    assert_eq!(placed.get(), 5, "a refused decision allocated something");
}

/// **A cache half's movable part is the run past the device's share** (ADR-0057 amendment of
/// 2026-11-13): placed with the share's decision, in the half's own row bytes, clamped to the pool,
/// and none past a share that holds every block; a plan cuts it from a yielding drafter's bytes in
/// whole blocks over every arena of the layers, at most the blocks past its share, down to the seam
/// step.
///
/// **Mutation caught:** the part measured from block zero, left unclamped past the pool, or kept
/// beside a whole-pool share; the plan's count not cut to the step or past the host blocks.
#[test]
fn a_movable_part_is_the_run_past_the_device_share() {
    let run_bytes = |blocks: usize| Ok((blocks * 16 * 8 * 2) as u64);
    let whole = ((6 * 16 + 16) * 8 * 2) as u64;
    let block = (16 * 8 * 2) as u64;
    let placed = Cell::new(0);
    let moved = Cell::new(0);
    let movable = |card: usize, blocks: usize| {
        cache_arena(
            Placer {
                device: 1,
                placed: &placed,
                moved: Some(&moved),
            },
            6,
            (CardBlocks(card), MovableBlocks(blocks)),
            whole,
            run_bytes,
        )
        .map(|(_, on_the_device)| (on_the_device, moved.get()))
    };
    assert_eq!(movable(2, 3).expect("three"), (2 * block, 3 * block));
    assert_eq!(movable(2, 9).expect("clamped"), (2 * block, 4 * block));
    assert_eq!(movable(6, 3).expect("whole"), (whole, 0));
    assert_eq!(movable(2, 0).expect("none"), (2 * block, 0));
    let plan = |blocks: usize, card: usize| PoolPlan {
        blocks,
        fitted_to: None,
        on_the_card: CardBlocks(card),
    };
    let nonzero = |value: u64| std::num::NonZeroU64::new(value).expect("nonzero");
    let charge = ChargeRule::new(nonzero(2 << 20), nonzero(4096), nonzero(1 << 20));
    // two arenas of 4,096-byte blocks over 16 layers: 131,072 bytes a block, a step of one
    let per_block = [4096_u64, 4096];
    assert_eq!(
        plan(1000, 100)
            .movable_beside(131_072 * 250, 16, charge, &per_block)
            .get(),
        250
    );
    assert_eq!(
        plan(1000, 100)
            .movable_beside(131_072 * 5000, 16, charge, &per_block)
            .get(),
        900,
        "at most the blocks past the share"
    );
    assert_eq!(
        plan(1000, 1000)
            .movable_beside(131_072 * 250, 16, charge, &per_block)
            .get(),
        0
    );
    // a 9,216-byte key block steps the seam by four blocks
    assert_eq!(
        plan(1000, 100)
            .movable_beside(250 * 16 * (9216 + 16_384), 16, charge, &[9216, 16_384])
            .get(),
        248
    );
}

/// **The reserve a weight fit leaves behind is what the pool fit will actually be charged.**
///
/// At a handful of blocks the granule *is* the cost: reserving the data instead left the pool fit
/// refusing the device it had been handed, measured on a 4 GiB budget as "that holds no block of the
/// key and value cache".
///
/// **Mutation.** Drop the charge, count one seat whatever is asked, or charge one layer: this fails.
#[test]
fn the_smallest_cache_is_charged_what_the_driver_takes() {
    let sixteen = std::num::NonZeroUsize::new(16).expect("a block");
    let chunk = std::num::NonZeroUsize::new(256).expect("a chunk");
    let granule = 2 * 1024 * 1024;
    let asked = Cell::new(0);
    let tiny = |blocks: usize| {
        asked.set(blocks);
        Ok((blocks as u64 * 100, blocks as u64 * 50))
    };
    // One seat, a chunk of 256 positions and no padding: sixteen blocks, each half charged a whole
    // granule.
    assert_eq!(
        smallest_useful_cache(1, 32, chunk, 0, sixteen, amd_shaped(), tiny).expect("a reserve"),
        2 * granule * 32
    );
    assert_eq!(
        asked.get(),
        16,
        "one seat is not one prefill chunk of blocks"
    );
    // **And the padding admission charges beside the window** (slice S5): a chunk of window and a
    // chunk of padding is thirty-two blocks a seat — the pool the served-window rule narrows to one
    // chunk and serves, where sixteen was a pool it refused.
    smallest_useful_cache(2, 32, chunk, 256, sixteen, amd_shaped(), tiny).expect("a reserve");
    assert_eq!(asked.get(), 64, "two seats of a chunk and its padding");
    assert_eq!(
        smallest_useful_cache(0, 0, chunk, 0, sixteen, amd_shaped(), tiny).expect("a reserve"),
        2 * granule,
        "no seats and no layers are one of each"
    );
    // Four seats of a chunk whose halves are past a granule: the data, rounded up.
    let wide = |blocks: usize| Ok((blocks as u64 * granule / 4, blocks as u64 * granule / 4));
    assert_eq!(
        smallest_useful_cache(4, 3, chunk, 0, sixteen, amd_shaped(), wide).expect("a reserve"),
        2 * (64 * granule / 4) * 3
    );
    assert_eq!(
        smallest_useful_cache(1, 1, chunk, 0, sixteen, amd_shaped(), |_| {
            Ok((u64::MAX - (granule - 1), 1))
        })
        .expect_err("a reserve past sixty-four bits")
        .to_string(),
        "a smallest cache that does not fit in sixty-four bits"
    );
}

/// **A decision is consumed once, by the placer it was made for, and nothing outside this crate
/// makes one — or a baseline, or the split behind a plan.**
///
/// The compile-level halves are doctests on the types: a decision consumed twice does not compile,
/// a reading of another placer's kind does not compile, and neither a decision nor a baseline can
/// be written as a literal. This is the text half, for what a doctest cannot see — a second
/// constructor, a derive, a public field, a public road to one of the private decisions — and each
/// assertion names the defeat it was written after.
///
/// **Mutation.** Derive `Clone` or `Copy` or `Default` on the decision or the baseline, make a
/// field public, answer a decision from a function, build one a third time, make any of the private
/// decisions public, drop a fixture's gate, or implement either trait in this crate: this fails.
#[test]
fn a_decision_is_consumed_once_by_the_placer_it_was_made_for() {
    let code: String = include_str!("decision.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let crate_code = format!(
        "{code}\n{}\n{}",
        include_str!("lib.rs"),
        include_str!("report.rs")
    );
    // The decision: no derive but `Debug`, no attribute above it, no visible field.
    let head = "#[derive(Debug)]\npub struct PlacementDecision {\n";
    let (before, after) = code
        .split_once(head)
        .expect("the decision's declaration or its derives changed — `Clone` or `Copy` is a decision placed twice");
    assert!(
        !before
            .lines()
            .last()
            .unwrap_or("")
            .trim_start()
            .starts_with('#'),
        "the decision carries an attribute above its pinned derive"
    );
    let body = after.split_once("\n}").expect("the declaration ends").0;
    assert!(
        !body.contains("pub"),
        "a decision has a visible field: {body}"
    );
    assert_eq!(
        code.matches("PlacementDecision {").count(),
        // The declaration, its `impl`, `arena_now`'s and `cache_arena`'s.
        4,
        "a decision is built somewhere other than inside the two calls that hand it to a placer"
    );
    // **And the name, however it is spelled beside it.** `PlacementDecision{a, b}` with no space,
    // answered inside `[…; 1]`, walked past the two checks around this one (slice S3's review).
    // Every word of the name is counted: the declaration, its `impl`, the placer trait's parameter
    // and the two constructions — and in `lib.rs`, its one re-export.
    let words = |text: &str| {
        text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|word| *word == "PlacementDecision")
            .count()
    };
    assert_eq!(
        words(&code),
        5,
        "the decision is named somewhere new in its module"
    );
    let lib: String = include_str!("lib.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        words(&lib),
        1,
        "the decision is named somewhere new in the crate root"
    );
    assert_eq!(
        words(
            &include_str!("report.rs")
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        0
    );
    assert!(
        !crate_code.contains("-> PlacementDecision")
            && !crate_code.contains("Result<PlacementDecision")
            && !crate_code.contains("Option<PlacementDecision"),
        "a function answers a decision, which is a decision that can reach a placer it was not \
         made for"
    );
    // Its one `impl` has two functions, the two consuming reads — the two figures, or all three
    // tiers (ADR-0040) — and names `Self` nowhere: no constructor, no `clone`, no conversion.
    let methods = code
        .split_once("impl PlacementDecision {")
        .expect("the decision's one impl")
        .1
        .split_once("\n}")
        .expect("the impl ends")
        .0;
    assert!(
        methods.matches("fn ").count() == 2 && !methods.contains("Self"),
        "the decision grew a method, which is a second way to make or read one: {methods}"
    );
    assert_eq!(code.matches("impl PlacementDecision").count(), 1);
    assert!(
        code.contains("    pub const fn into_parts(self) -> Option<(u64, u64, u64)> {")
            && code
                .contains("    pub const fn into_tiers(self) -> (u64, u64, Option<StreamedRun>) {"),
        "a decision's figures are read without consuming it, so it can be placed twice"
    );
    // **And a two-tier read of a three-tier decision answers nothing** (ADR-0040): a placer that
    // knows two tiers cannot place a streamed run as two.
    assert!(
        methods.contains("Some(_) => None,"),
        "`into_parts` answers the two figures of a decision with a streamed run"
    );
    // The baseline: `Clone, Copy, Debug`, a private field, three constructions — the declaration,
    // `before_weights` and the fixture.
    assert!(
        code.contains("#[derive(Clone, Copy, Debug)]\npub struct BudgetBaseline(Option<u64>);"),
        "the baseline's derives or its field changed — a `Default` or a public field is \
         `let started_with = None;` back"
    );
    assert_eq!(code.matches("BudgetBaseline(").count(), 3);
    // The private decisions stay private: a public one is a number a caller can bend, or a split
    // against a reading nobody read.
    for private in [
        "\npub(crate) fn bytes_of(",
        "\nfn card_half_bytes(",
        "\npub(crate) fn pool_blocks_for(",
        "\nfn budgeted_reading<",
        "\n    pub(crate) fn budgeted(",
        "\npub(crate) fn budgeted_available(",
    ] {
        assert!(
            code.contains(private),
            "`{}` is public, or has moved: a decision answered as a number outside this crate",
            private.trim()
        );
    }
    assert!(
        include_str!("lib.rs").contains("\n    fn decide(\n"),
        "`PoolPlan::decide` is public again, so a pool can be split against a bare number"
    );
    // Both fixtures behind `fixture`, which no shipped build enables.
    for fixture in [
        "#[cfg(feature = \"fixture\")]\n    #[must_use]\n    pub const fn for_a_test(started: Option<u64>) -> Self {",
        "#[cfg(feature = \"fixture\")]\n#[allow(clippy::too_many_arguments)]\npub fn split_a_given_pool_for_a_test<",
    ] {
        assert_eq!(
            code.matches(fixture).count(),
            1,
            "a fixture lost its gate: {fixture}"
        );
    }
    assert_eq!(code.matches("pub const fn for_a_test(").count(), 1);
    assert_eq!(
        code.matches("pub fn split_a_given_pool_for_a_test").count(),
        1
    );
    // And neither trait is implemented here: the one placer and the one reading are the backend's,
    // pinned there by `a_decision_is_placed_by_this_backends_own_allocator`.
    for implemented in ["ArenaPlacer for", "DeviceReading for"] {
        assert!(
            !crate_code.contains(implemented),
            "this crate implements `{implemented}` itself, so a decision can be placed by, or \
             divided against, something that is not the backend's"
        );
    }
    assert!(!crate_code.contains("impl<") && !crate_code.contains("macro_rules"));
    // **The weight decision is a sealed trait's, implemented once** (slice S4). The ask moved to
    // the host half, so `arena_now` is a trait method here; an unsealed trait is a second
    // implementation a caller can write — `impl WeightsArena for Mine` answering a decision of its
    // own — and a second implementation here is a second weight decision.
    assert!(
        code.contains("\npub trait WeightsArena: sealed::OnlyTheWeightAsk {\n"),
        "the weight decision's trait is no longer sealed"
    );
    assert!(
        code.contains(
            "\nmod sealed {\n    pub trait OnlyTheWeightAsk {}\n    impl OnlyTheWeightAsk for crate::WeightsOnCard {}\n}\n"
        ),
        "the seal changed: it is private to this crate and admits the one weight ask"
    );
    assert_eq!(crate_code.matches("impl WeightsArena for").count(), 1);
    assert_eq!(crate_code.matches("impl OnlyTheWeightAsk for").count(), 1);
    assert_eq!(crate_code.matches("OnlyTheWeightAsk").count(), 3);
}

/// **A placer of three tiers**: what it was handed, read through `into_tiers`, and what the
/// two-tier read answers for the same kind of decision.
struct TieredPlacer;

impl ArenaPlacer for TieredPlacer {
    type Arena = (u64, u64, Option<(u64, u64, usize)>);
    type Reading = Reading;

    fn reads(&self, reading: &Reading) -> bool {
        reading.device == 1
    }

    fn place(self, decision: PlacementDecision) -> io::Result<Self::Arena> {
        let (bytes, on_the_device, run) = decision.into_tiers();
        Ok((
            bytes,
            on_the_device,
            run.map(|run| (run.from(), run.to(), run.first_layer())),
        ))
    }
}

/// **The third tier reaches the placer through the decision, and only through `into_tiers`**
/// (ADR-0040). With no streaming ask the decision is the two figures it always was; with one whose
/// host ceiling holds the rest, still no run; past the ceiling, the host half's run — the top
/// layers, the device never reaching into one — and a two-tier placer answers nothing for it.
///
/// **Mutation.** Drop the ask in `arena_now`, keep the fit's device part when a run is decided, or
/// let `into_parts` answer a decision with a run: this fails.
#[test]
fn a_streamed_run_is_decided_by_the_host_half_and_placed_only_as_three_tiers() {
    let gib = 1024 * 1024 * 1024;
    let unmeasured = baseline(KvPoolSize::FitDevice, 0);
    let place = |ask: Option<&tenta_placement_host::StreamingAsk>| {
        WeightsOnCard::Fit
            .arena_now(
                TieredPlacer,
                100 * gib,
                &Reading::of(1, 40 * gib + HEADROOM),
                unmeasured,
                KvPoolSize::FitDevice,
                amd_shaped(),
                0,
                ask,
            )
            .expect("a placement")
    };
    // Ten layers of 9 GiB and a tail of 10 GiB; the device keeps 40 GiB (into layer 4).
    let starts: Vec<u64> = (0..=10).map(|layer| layer * 9 * gib).collect();
    assert_eq!(place(None), (100 * gib, 40 * gib, None));
    let roomy = tenta_placement_host::StreamingAsk::new(starts.clone(), 60 * gib, gib, 1 << 50)
        .expect("an ask");
    assert_eq!(place(Some(&roomy)), (100 * gib, 40 * gib, None));
    // A ceiling of 30 GiB less a window of 1: the tail (10) and layers 4 to 5 past the device's 40
    // (14 of layer 4's and 5's 18) fit; layers 6 to 9 stream.
    let tight =
        tenta_placement_host::StreamingAsk::new(starts, 30 * gib, gib, 1 << 50).expect("an ask");
    assert_eq!(
        place(Some(&tight)),
        (100 * gib, 40 * gib, Some((54 * gib, 90 * gib, 6)))
    );
    // A ceiling so small the run reaches below the device's fit: the device keeps only the layers
    // below the run, 36 GiB and not the fit's 40.
    let small = tenta_placement_host::StreamingAsk::new(
        (0..=10).map(|layer| layer * 9 * gib).collect(),
        12 * gib,
        gib,
        1 << 50,
    )
    .expect("an ask");
    assert_eq!(
        place(Some(&small)),
        (100 * gib, 36 * gib, Some((36 * gib, 90 * gib, 4)))
    );
    // A two-tier placer is handed nothing it could misplace.
    let placed = Cell::new(0);
    let refused = WeightsOnCard::Fit
        .arena_now(
            Placer {
                device: 1,
                placed: &placed,
                moved: None,
            },
            100 * gib,
            &Reading::of(1, 40 * gib + HEADROOM),
            unmeasured,
            KvPoolSize::FitDevice,
            amd_shaped(),
            0,
            Some(
                &tenta_placement_host::StreamingAsk::new(
                    (0..=10).map(|layer| layer * 9 * gib).collect(),
                    30 * gib,
                    gib,
                    1 << 50,
                )
                .expect("an ask"),
            ),
        )
        .expect_err("a two-tier placer is not handed a run");
    assert!(refused.to_string().contains("streamed run"), "{refused}");
}
