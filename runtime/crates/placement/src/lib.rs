// =============================================================================
// File: lib.rs
// Description: The neutral placement arithmetic: how large a key and value pool fits in what a
//              device has left, and where the seam between device and host memory falls; the
//              decisions that divide a device reading and reach memory only through a backend's
//              allocator; and the two reports a placement is printed as.
// Example: let step = seam_step(charge, &[9_216, 16_384]);
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **Nothing that is policy lives in a backend** (`PLAYBOOK-HARDWARE.md`). How many blocks of a
//! key and value pool stay in device memory is policy. What a device charges for a buffer, and
//! what it aligns a seam on, is not: those are properties of the driver, and a backend is the only
//! thing that can know them.
//!
//! So this crate is handed a [`ChargeRule`] and answers block counts. It reads no device, allocates
//! nothing, and names no cache layout: the sizes come in as `bytes_for(blocks)`, the per-arena cost
//! of one block comes in as a slice, and what comes back is how many blocks fit and how many of
//! them the device's own memory holds.
//!
//! **One sentence here is still a card's.** [`fit_pool`]'s refusal says "the card has … GiB left
//! once the weights and working buffers are on it", which is `backends/amd`'s wording and reaches
//! an operator. It is kept to the byte because this slice's whole claim is that nothing an operator
//! can see moved; the slice that gives a second backend this arithmetic is the one that has to make
//! the sentence neutral, and it will be a visible change when it does.
//!
//! ## What is here, and what is not yet
//!
//! This is the extraction designed in
//! `evidence/TF-P02-068/placement-extraction-design-2026-09-24.md` and ruled on in
//! `placement-extraction-disposition-2026-09-24.md`. Slice S1 moved the arithmetic; slice S2 moved
//! the two reports — [`Placement`] and [`KvPool`], with the [`DeviceMemory`] reading a fitted pool
//! carries and the [`Seamed`] view of an arena a placement is read off (module `report`); slice S3
//! moved the decisions — [`WeightsOnCard`], [`BudgetBaseline`], [`pool_blocks_of`],
//! [`smallest_useful_cache`] and the device's share of a cache half ([`cache_arena`]) — behind a
//! [`DeviceReading`] the backend takes and an [`ArenaPlacer`] the backend allocates with (module
//! `decision`).
//!
//! Still in `backends/amd`, on purpose: the reading itself and its freshness refusal (it keeps the
//! allocation ledger the refusal compares against), the allocator (`SplitArena`), the row formats
//! and the cache sizes they come to; the two ABI projections of the reports, which answer
//! `tenta-device` structures this crate takes no edge to, and the retention report the ledger
//! projection is handed (S2, see module `report`).
//!
//! **Not here, on purpose: the host rules.** Slice S4 moved the served-window rule and the
//! per-model division of one device out of the binary, and they went to a second crate,
//! `tenta-placement-host`, together with the pool and weight asks this crate re-exports. The
//! serving core has to reach those rules, and a normal edge to *this* crate would hand it both
//! unsealed traits below and, through them, every forge module `decision` describes. So the host
//! reaches the host half and nothing else, this crate depends on that half for the asks, and
//! Cargo's refusal of a cycle is what keeps the half from ever naming anything here.
//!
//! **The granule, the alignment and the headroom are the backend's, and arrive as one value**
//! ([`ChargeRule`]). The headroom was a compiled constant here, `FIT_HEADROOM_BYTES`, until slice
//! S5: an AMD measurement in neutral arithmetic. It is a figure the backend reports now — on the
//! plugin ABI as ABI 14's `PlacementCapabilitiesRepr::driver_headroom` (ADR-0039), and to this
//! crate inside the charge rule its decisions are handed — so the fit a backend runs and the floor
//! a host checks read one number. A zero in any of the three is a type error here and a refused
//! report at the ABI (the disposition's point 3).
//!
//! ## The rules this crate is answerable for
//!
//! Every one of them was written after a defeat, and the comment on each says which. In short: a
//! fit charges what the driver charges and leaves a headroom; a seam falls on a block boundary that
//! is a whole page in *every* one of a layer's arenas; [`CardBlocks`] — how much of a pool the
//! device holds — has no ordering and no value constructor but [`pool_blocks_of`]'s decision; and
//! no placement leaves this crate as a number: a [`PlacementDecision`] is made inside the call that
//! hands it to the backend's allocator, and consumed there. (A crate with an edge here can feed
//! either decision a reading or a placer it wrote itself; module `decision` says why that is
//! bounded by the edge set and the backend's own censuses rather than by these types.) Every previous shape of each was bent
//! one statement after the guarded call that produced it.

use std::io;
use std::num::NonZeroU64;

/// **The four pool asks and the three weight asks — the host half's since slice S4.**
///
/// They are what a host writes and what crosses the plugin ABI as two words, so they live in
/// `tenta-placement-host`, the half of placement a host reaches through the serving core. This
/// crate decides against them; the one decision a weight ask has, `arena_now`, is
/// [`WeightsArena`]'s, a sealed trait implemented here for the host half's type.
pub use tenta_placement_host::{
    GatherPart, GatherPlacement, KvPoolSize, SPILL_PAGE, StreamingAsk, TierRefusal, WeightsOnCard,
    place_gather_part,
};

/// **What a device charges for a buffer, what it aligns a seam on, and what a fit leaves free.**
///
/// A value the caller supplies, because all three figures are properties of a driver and this crate
/// reads no driver. `backends/amd` passes two mebibytes, a four-kibibyte page and half a gibibyte of
/// headroom — the same three it reports on the plugin ABI (ADR-0039), from one value.
///
/// All three are [`NonZeroU64`], so "a backend that does not know its own granule cannot be placed
/// on" is a type error at the constructor rather than a division by zero inside the fit, a seam
/// step of zero that silently keeps every block, or a fit that leaves the device at its last byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChargeRule {
    granule: NonZeroU64,
    page: NonZeroU64,
    headroom: NonZeroU64,
}

impl ChargeRule {
    /// The rule a device charges, aligns and keeps headroom by.
    #[must_use]
    pub const fn new(granule: NonZeroU64, page: NonZeroU64, headroom: NonZeroU64) -> Self {
        Self {
            granule,
            page,
            headroom,
        }
    }

    /// **Device memory a fit leaves free, by the driver's own count**: room for what the driver and
    /// a later allocation need, so fitting a pool or a weight arena does not leave the device at
    /// its last byte.
    #[must_use]
    pub const fn headroom(self) -> u64 {
        self.headroom.get()
    }

    /// What every allocation is rounded up to.
    #[must_use]
    pub const fn granule(self) -> u64 {
        self.granule.get()
    }

    /// What a seam has to fall on.
    #[must_use]
    pub const fn page(self) -> u64 {
        self.page.get()
    }

    /// What the driver charges for a buffer of `bytes`.
    #[must_use]
    pub fn charged(self, bytes: u64) -> u64 {
        bytes.div_ceil(self.granule()) * self.granule()
    }
}

/// **The largest pool, up to `whole_blocks`, whose buffers over `layers` fit in `budget` bytes.**
///
/// `bytes_for(blocks)` is one layer's key and value buffers for a pool of that many blocks — the
/// same function the allocation uses, so the fit and the cut cannot disagree. A binary search:
/// the bytes grow with the blocks, so the answer is where they cross the budget.
pub fn blocks_that_fit(
    budget: u64,
    layers: usize,
    whole_blocks: usize,
    bytes_for: impl Fn(usize) -> io::Result<u64>,
) -> io::Result<usize> {
    let layers = layers.max(1) as u64;
    let fits = |blocks: usize| -> io::Result<bool> {
        Ok(bytes_for(blocks)?
            .checked_mul(layers)
            .is_some_and(|total| total <= budget))
    };
    if fits(whole_blocks)? {
        return Ok(whole_blocks);
    }
    let (mut low, mut high) = (0usize, whole_blocks);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if fits(middle)? {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}

/// **The pool fitted to what the device has left**: the largest that fits once the headroom is
/// kept, or a refusal with the numbers when not one block does.
///
/// `bytes_for(blocks)` is one layer's key buffer and value buffer for a pool of that many blocks,
/// and each is counted as the driver charges it ([`ChargeRule::charged`]). A pure function of the
/// reading, so a test reaches the headroom, the rounding and the refusal — the device constructor
/// only reads the card and calls this.
pub fn fit_pool(
    available: u64,
    layers: usize,
    whole_blocks: usize,
    charge: ChargeRule,
    bytes_for: impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<usize> {
    let fitted = blocks_within(available, layers, whole_blocks, charge, &bytes_for)?;
    if fitted == 0 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "the card has {:.2} GiB left once the weights and working buffers are on it, less \
                 {} MiB of headroom, and that holds no block of the key and value cache",
                available as f64 / (1024.0 * 1024.0 * 1024.0),
                charge.headroom() / (1024 * 1024)
            ),
        ));
    }
    Ok(fitted)
}

/// **The largest prefix of a pool that fits in `available`, the way the driver will charge it.**
///
/// Two things make this more than a division and both were missing from one of its two callers:
/// the driver rounds every allocation up to [`ChargeRule::granule`], and [`ChargeRule::headroom`]
/// is left behind so fitting the pool does not leave the card at its last byte. The split between the
/// card and host memory did neither, which is how the card's half of a tiered pool came to spend
/// the headroom **exactly** — measured, at `--kv-in-host 8GiB`: 603 979 776 bytes of on-card cache
/// against a `fitted_to` of 603 979 776, to the byte, on a card the fit had reduced by 512 MiB
/// precisely so that would not happen.
pub fn blocks_within(
    available: u64,
    layers: usize,
    blocks: usize,
    charge: ChargeRule,
    bytes_for: &impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<usize> {
    let budget = available.saturating_sub(charge.headroom());
    blocks_that_fit(budget, layers, blocks, |blocks| {
        bytes_for(blocks).map(|(keys, values)| charge.charged(keys) + charge.charged(values))
    })
}

/// **The smallest number of blocks whose bytes land on a page in every one of a layer's arenas.**
///
/// The bytes are linear in the blocks, so for one arena it is `PAGE / gcd(PAGE, one block)`, and for
/// the pair it is the least common multiple of those. A block already a whole number of pages — half
/// precision at the dense engine's row is 32 KiB — leaves this at one and costs nothing.
///
/// Every step divides the page, so their least common multiple does too: the result is between
/// one and a page, and cannot be zero because `gcd(PAGE, 0)` is `PAGE`.
#[must_use]
pub fn seam_step(charge: ChargeRule, per_block: &[u64]) -> usize {
    let page = charge.page();
    let step = per_block
        .iter()
        .map(|bytes| page / gcd(page, *bytes))
        .fold(1u64, |a, b| a / gcd(a, b) * b);
    debug_assert!((1..=page).contains(&step));
    step as usize
}

/// The greatest common divisor. `gcd(n, 0) == n`, which is what makes [`seam_step`] safe on a zero.
#[must_use]
pub const fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// **Blocks of a pool that belong in the device's own memory**, for the same reason a share is a
/// type at all: `let blocks_on_the_card = pool_blocks.max(blocks_on_the_card);` after the guarded
/// call put the whole pool back on the card with every test green and the `source.contains` needle
/// still satisfied.
///
/// **It derives no ordering, and that is load-bearing.** It did, and
/// `for_the_seam.max(every_block_on_the_card(pool_blocks))` therefore compiled and passed 228
/// tests — the very line the commit that introduced this type said would not compile. A type whose
/// field is private but which answers `max` is a type a caller can raise.
///
/// **And it has no constructor at all outside the `fixture` feature.** The two places a share comes
/// into existence are both inside `card_blocks`, which is private to this crate; the only way in
/// is [`pool_blocks_of`], which decides the pool and the seam in one call against a
/// [`DeviceReading`]. The first draft of this
/// extraction published the two as `CardBlocks::every_block` and `CardBlocks::fitted`, and a critic
/// pointed out that `CardBlocks::every_block(KvPoolSize::Whole, pool_blocks)` is
/// `every_block_on_the_card(pool_blocks)` — the defeat above — restored, and wider than it had ever
/// been: `pub` on a workspace crate rather than private to one file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardBlocks(usize);

impl CardBlocks {
    /// How many. For a message and for the arithmetic that turns them into bytes.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }

    /// Blocks a test names.
    ///
    /// **Behind the `fixture` feature, which is off by default and is taken through a development
    /// dependency only.** It was `#[cfg(test)]` while the type lived inside the backend, and before
    /// that it was `#[cfg(feature = "conformance")]` — the wider gate, which is what the card runs
    /// enable, so the shipped card build had a public value constructor for a type whose whole
    /// purpose is not having one. `cfg(test)` cannot cross a crate boundary; `fixture` is the
    /// narrowest gate that can, and no `[dependencies]` walk reaches it.
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn for_a_test(blocks: usize) -> Self {
        CardBlocks(blocks)
    }
}

/// **Blocks of a pool past its device share that move between host memory and the device**
/// (ADR-0057 amendment of 2026-11-13): the movable part a yielding drafter's room pays for, placed
/// apart in host memory and moved onto the device while the drafter is away. Made only by
/// [`PoolPlan::movable_beside`] from the plan that cut the share, or [`Self::NONE`]; it derives no
/// ordering, as [`CardBlocks`] does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MovableBlocks(usize);

impl MovableBlocks {
    /// No movable part.
    pub const NONE: Self = MovableBlocks(0);

    /// How many.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// **How much of a pool the device's own memory holds** — every block of it for an ask that does
/// not read the device, and otherwise the prefix that fits, cut back to a seam.
///
/// Private, and the only place a [`CardBlocks`] is made. It was a public pair of constructors for
/// one round of review, which is the shape the defeat in [`CardBlocks`]'s own doc was written
/// about: a second call beside the real one, with the ask written as a literal, is a whole-pool
/// answer. One private function has no second caller to see, and the one road to it decides the
/// pool and the seam together.
///
/// `available` is `None` exactly for the asks that do not read the device, and the ask has to
/// agree: a reading handed to an ask that names its own pool is a refusal, and so is a fitted ask
/// with no reading.
fn card_blocks(
    pool_blocks: usize,
    available: Option<u64>,
    ask: KvPoolSize,
    layers: usize,
    charge: ChargeRule,
    // **What one block costs in each of a layer's arenas**, keys first. The seam has to land on a
    // page in *both*, and the two are not the same size: a four-bit key block is 9 216 bytes and an
    // eight-bit value block 16 384, so aligning each arena separately gave the key arena 60 blocks
    // and the value arena 63 out of the same decision — blocks 60, 61 and 62 with their values in
    // the device's memory and their keys across the bus. One block at two speeds, which is the
    // thing a block boundary exists to prevent, moved from inside a half to across the pair.
    per_block: &[u64],
    bytes_for: &impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<CardBlocks> {
    // **`None` is legal only for the asks that do not read the device**, and those asks require it.
    //
    // `Whole` and `Positions(n)` cut the pool the operator named without reading device memory, so
    // there is nothing to split against and nothing to split. That arm used to be a free
    // `every_block_on_the_card(pool_blocks)`, and `let blocks_on_the_card =
    // every_block_on_the_card(pool_blocks);` put the whole pool back on the card with 228 tests
    // green. Moving it inside this function renamed it rather than removing it while the function
    // was reachable: a second call with no reading still minted "every block on the device" beside
    // the real one, 229 tests green and clippy clean. The ask now has to agree **and** the function
    // is private, so a second call is not something a caller outside this file can write at all.
    let available = match (ask.reads_the_card(), available) {
        (false, None) => return Ok(CardBlocks(pool_blocks)),
        (true, Some(available)) => available,
        (false, Some(_)) => {
            return Err(io::Error::other(
                "a pool that was not fitted to a device was split against a reading of it: the \
                 blocks it holds are the ones that were asked for, and nothing about the device \
                 changes them",
            ));
        }
        (true, None) => {
            return Err(io::Error::other(
                "a pool fitted to a device needs a reading of it to know which of its blocks that \
                 device holds, and was given none",
            ));
        }
    };
    // **The same search, the same budget, the same charge as the pool fit** — [`blocks_within`],
    // which subtracts the headroom and rounds each buffer up to the driver's granule. This called
    // [`blocks_that_fit`] directly on the raw reading with neither, so the device's half of a
    // tiered pool spent the 512 MiB the pool fit had just set aside.
    //
    // **And it fails closed.** `unwrap_or(pool_blocks)` answered "all of them on the card" when the
    // arithmetic refused, which is the wrong direction for a memory placement to guess in.
    let fitted = blocks_within(available, layers, pool_blocks, charge, bytes_for)?;
    if fitted >= pool_blocks {
        // **No seam, so nothing to align to.** The round-down below ran unconditionally, so a
        // device that held the whole pool still gave up blocks to it: 63 blocks of the narrow pair
        // became 60 and 1 228 800 bytes of key and value cache crossed the bus on a card with room
        // for every byte — with no `--kv-in-host` asked for. A fitted pool of one to three blocks
        // under `--int4-keys` went to zero: the entire cache in host memory on a card the fit had
        // just said could hold it.
        return Ok(CardBlocks(pool_blocks));
    }
    Ok(CardBlocks(fitted - fitted % seam_step(charge, per_block)))
}

/// **A pool and the seam through it** — one decision, returned whole.
///
/// The two used to be two calls, and the second was reachable beside the first: a critic bound the
/// function item to a local — which a `blocks_on_the_card(` needle does not match, because there is
/// no paren — and shadowed the answer with a whole-pool one, everything green. There is one call
/// now, and no way to ask for half of it.
#[derive(Clone, Copy, Debug)]
pub struct PoolPlan {
    blocks: usize,
    fitted_to: Option<u64>,
    on_the_card: CardBlocks,
}

impl PoolPlan {
    /// **The pool that was cut, what the fit was made against, and — decided here — the seam
    /// through it.**
    ///
    /// `blocks` and `fitted_to` are [`pool_blocks_of`]'s: which of the four asks was made, and what
    /// a fit was made against, are decided where the device is read. What this decides is the
    /// split, and it is the only place a [`CardBlocks`] is made from.
    ///
    /// `available` is the reading, already freshness-checked and charged against whatever budget
    /// was asked for, and `None` for the two asks that do not look at the device.
    ///
    /// **Private since slice S3.** It was `pub` for one slice and took the reading as a bare
    /// `Option<u64>`, so a caller in any crate with an edge here could split a pool against a
    /// number nobody read, and pass any pool it liked as `blocks`. The one public road to a plan
    /// is [`pool_blocks_of`] now, which decides `blocks` from the ask and takes a
    /// [`DeviceReading`] that refuses when it is stale.
    // **Eight parameters, and they stay flat**, for the reason the backend's own decision gives: a
    // struct of them is a struct literal, and a caller that can assemble the inputs to a placement
    // decision can assemble the decision.
    #[allow(clippy::too_many_arguments)]
    fn decide(
        blocks: usize,
        fitted_to: Option<u64>,
        available: Option<u64>,
        ask: KvPoolSize,
        layers: usize,
        charge: ChargeRule,
        per_block: &[u64],
        bytes_for: &impl Fn(usize) -> io::Result<(u64, u64)>,
    ) -> io::Result<Self> {
        Ok(Self {
            blocks,
            fitted_to,
            on_the_card: card_blocks(blocks, available, ask, layers, charge, per_block, bytes_for)?,
        })
    }

    /// How many blocks the pool holds.
    #[must_use]
    pub const fn blocks(self) -> usize {
        self.blocks
    }

    /// What the fit was made against, before the headroom; `None` for an ask that named its own.
    #[must_use]
    pub const fn fitted_to(self) -> Option<u64> {
        self.fitted_to
    }

    /// Which of those blocks the device's own memory holds.
    #[must_use]
    pub const fn on_the_card(self) -> CardBlocks {
        self.on_the_card
    }

    /// **The movable part a yielding drafter's `bytes` pay for** (ADR-0057 amendment of
    /// 2026-11-13): whole blocks at `per_block` bytes a block in each arena of a layer (keys first,
    /// as the share was cut) over `layers` layers, at most the blocks past the device's share, cut
    /// down to the share's seam step under `charge`, so its end is a page in every arena as the
    /// share's is. None for no bytes, or a share that holds the whole pool.
    #[must_use]
    pub fn movable_beside(
        self,
        bytes: u64,
        layers: usize,
        charge: ChargeRule,
        per_block: &[u64],
    ) -> MovableBlocks {
        let a_block = per_block.iter().sum::<u64>().saturating_mul(layers as u64);
        let paid = usize::try_from(bytes.checked_div(a_block).unwrap_or(0)).unwrap_or(usize::MAX);
        let past = self.blocks.saturating_sub(self.on_the_card.get());
        let step = seam_step(charge, per_block);
        MovableBlocks(paid.min(past).checked_div(step).unwrap_or(0) * step)
    }
}

mod decision;
mod report;
#[cfg(feature = "fixture")]
pub use decision::split_a_given_pool_for_a_test;
pub use decision::{
    ArenaPlacer, BudgetBaseline, DeviceReading, PlacementDecision, StreamedRun, WeightsArena,
    cache_arena, pool_blocks_of, smallest_useful_cache,
};
pub use report::{DeviceMemory, KvPool, Placement, Seamed};

#[cfg(test)]
mod tests;
