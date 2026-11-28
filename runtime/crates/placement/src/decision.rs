// =============================================================================
// File: decision.rs
// Description: The placement decisions: how much of a weight arena and of a cache half the
//              device's own memory holds, the pool a table is cut for, the budget baseline and the
//              smallest cache worth starting with — each one either handed straight to the
//              backend's allocator or read off a device reading that refuses when it is stale.
// Example: let arena = WeightsOnCard::Fit.arena_now(placer, bytes, &reading, baseline, ask, reserve)?;
// =============================================================================

//! **The decisions, and the one way each of them reaches memory.**
//!
//! `TF-P02-068` phase C, slice S3. Every decision here divides a number read off a device, and
//! every one of them was bent at least once by the statement after the guarded call that produced
//! it. `backends/amd` held them in place with two mechanisms, and both cross into this crate:
//!
//! 1. **A reading that knows when it stopped being true.** The backend's reading records its own
//!    allocation ledger's change count and refuses when the count has moved, so a reading hoisted
//!    above an allocation is an engine that will not start rather than one that quietly divides a
//!    stale number. That refusal is the backend's — only it keeps the ledger — and it arrives here
//!    as [`DeviceReading::available`]: every decision below takes the reading, never a number taken
//!    off it, and asks it at the point the decision is made.
//! 2. **The decision and the allocation are one call.** A weight placement returned a `u64`, then a
//!    newtype; both were bent one statement later (`weights_on_card.max(arena_bytes)`, and a second
//!    call answering `WeightsOnCard::Whole` for any number). So nothing here answers a placement
//!    as a number. [`WeightsArena::arena_now`] and [`cache_arena`] decide and hand the decision to
//!    an [`ArenaPlacer`] the backend supplies, in the same call, and return what the placer
//!    allocated. A [`PlacementDecision`] has no public constructor, no public field and no
//!    `Clone`: this crate makes one only inside those two calls, hands it to the placer it was
//!    passed, and it cannot be consumed twice.
//!
//! **What these types do not do, and what does.** Both traits are public and unsealed, because a
//! backend has to implement them — so any crate with a `[dependencies]` edge here can write a
//! reading that answers any number and a placer that keeps the decision it is handed, and through
//! them mint a baseline, a plan, a device share or a decision with any figures. The types make a
//! forgery a thing that has to be *written*, never a number that slips through; what keeps one out
//! of memory is elsewhere and is two facts, both measured in `backends/amd`: (1) no workspace
//! member but that backend has a normal edge to this crate (`the_reports_are_minted_by_this_backend_alone`
//! reads it off `cargo metadata`), and (2) inside it, the only things that reach memory — its one
//! placer and `SplitArena::allocate` — are crate-private, each trait has exactly one production
//! implementation, and every name a placement, a placer or a reading is reached by is counted per
//! file, production and tests apart
//! (`a_decision_is_placed_by_this_backends_own_allocator`,
//! `one_place_in_this_backend_decides_a_pool_and_its_seam`). The binary's development edge (for
//! its tests) can forge in a test build; nothing it reaches ships. Slice S2 recorded the same
//! class for the reports: it closes when the edge set or the backend's source is edited, and a
//! reviewer sees that edit.
//!
//! What a backend supplies and this crate cannot: the reading ([`DeviceReading`]), the allocator
//! ([`ArenaPlacer`]), the row formats and the cache table (a block count, and a byte count a closure
//! answers) and the charge rule ([`crate::ChargeRule`]). This crate takes one dependency, the host
//! half (`tenta-placement-host`, slice S4), for the asks; the cache table's type stays in
//! `tenta-cache`, and the backend's wrapper — which takes the table — is where its figures are read.
//! What this crate owns: the arithmetic of every decision, the order the reading is consulted in,
//! and the refusals.

use std::io;
use std::num::NonZeroUsize;

use crate::{CardBlocks, ChargeRule, KvPoolSize, MovableBlocks, PoolPlan, WeightsOnCard, fit_pool};
use tenta_placement_host::StreamingAsk;

/// **A reading of a device's free memory that refuses once it is no longer a reading of the device
/// now.**
///
/// Implemented by the backend that took it — in `backends/amd`, `CardReading`, which records the
/// process's allocation ledger at the moment of the read and refuses if anything was allocated or
/// released since. This crate never sees the number any other way: there is no accessor for "what
/// the reading said", so a decision is never handed a figure that skipped the reading's own
/// freshness check — whatever that check is. A reading that checks nothing is a reading someone
/// wrote; see the module doc for what keeps one out of the backend.
///
/// **Once a reading has refused, it refuses every time after.** The backend's reading compares a
/// change count that only grows, so a reading cannot become current again; [`pool_blocks_of`]
/// asks the reading at the fit and again at the split and relies on this — a refusal at the fit
/// that were swallowed would still be met at the split.
pub trait DeviceReading {
    /// **What the device had free, if nothing has been allocated or released since it was read** —
    /// and a refusal otherwise, naming why.
    fn available(&self) -> io::Result<u64>;
}

/// **The backend's allocator, which alone turns a decision into memory.**
///
/// `place` is handed the decision this crate made and nothing else, and answers the arena it
/// allocated. A decision has no public constructor, so a placer cannot be handed one that was not
/// decided — and it takes the decision by value, so it cannot place one twice.
///
/// `Reading` is the one kind of reading the device a placer allocates on is read by, and `reads`
/// says whether a particular reading was taken of *that* device. A weight placement is refused when
/// it does not: a decision divides the free memory of the device it was read off, and handing it
/// to the allocator of another spends memory the decision never looked at.
pub trait ArenaPlacer {
    /// What an allocation answers: the backend's arena.
    type Arena;
    /// The reading of the device this placer allocates on.
    type Reading: DeviceReading;

    /// **Whether `reading` was taken of the device this placer allocates on.**
    fn reads(&self, reading: &Self::Reading) -> bool;

    /// **Allocates the arena `decision` describes**: its whole size, of which the first
    /// `on_the_device` bytes are in the device's own memory and the rest in host memory the device
    /// reads over the bus, at one contiguous address.
    fn place(self, decision: PlacementDecision) -> io::Result<Self::Arena>;
}

/// **How large an arena is and how much of it the device's own memory holds — decided, and not
/// yet allocated.**
///
/// It is the only form a placement decision leaves this crate in, and it is not a number. It has
/// no public constructor and no public field, so a caller cannot assemble one; it derives neither
/// `Clone` nor `Copy`, and its figures are read by consuming it, so it is placed once; and it
/// exists only inside [`WeightsArena::arena_now`] and [`cache_arena`], each of which hands it to
/// the one [`ArenaPlacer`] it was passed, so it reaches no other.
///
/// A decision is consumed once:
///
/// ```compile_fail,E0382
/// fn twice(decision: tenta_placement::PlacementDecision) -> [Option<(u64, u64, u64)>; 2] {
///     [decision.into_parts(), decision.into_parts()]
/// }
/// ```
///
/// ```
/// fn once(decision: tenta_placement::PlacementDecision) -> Option<(u64, u64, u64)> {
///     decision.into_parts()
/// }
/// ```
///
/// and a caller cannot write one:
///
/// ```compile_fail,E0451
/// let _ = tenta_placement::PlacementDecision { arena_bytes: 1, on_the_device: 1, movable: 0, streamed: None };
/// ```
#[derive(Debug)]
pub struct PlacementDecision {
    arena_bytes: u64,
    on_the_device: u64,
    /// **The movable part of a cache half** (ADR-0057 amendment of 2026-11-13): bytes past the
    /// device's part, placed apart in host memory, that move to the device while a yielded drafter's
    /// room is free. Zero for every weight decision and every cache without one.
    movable: u64,
    /// **The run of top layers a disk tier streams** (ADR-0040), when one does. Only a weight
    /// decision with a streaming ask can set it, and only [`Self::into_tiers`] reads it.
    streamed: Option<StreamedRun>,
}

/// **The run of an arena's layers a disk tier streams** (ADR-0040): the arena offsets it spans and
/// the first layer in it. It has no public constructor: it exists inside a [`PlacementDecision`]
/// that [`WeightsArena::arena_now`] made from a streaming ask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamedRun {
    from: u64,
    to: u64,
    first_layer: usize,
}

impl StreamedRun {
    /// Where the run begins in the arena.
    #[must_use]
    pub const fn from(self) -> u64 {
        self.from
    }

    /// Where it ends: the start of the tail, which never streams.
    #[must_use]
    pub const fn to(self) -> u64 {
        self.to
    }

    /// The first streamed layer; the run is every layer from it to the last.
    #[must_use]
    pub const fn first_layer(self) -> usize {
        self.first_layer
    }
}

impl PlacementDecision {
    /// **The arena's whole size, the device's part of it and the movable part past it** (ADR-0057
    /// amendment of 2026-11-13; zero for none), read by the placer that allocates them — and by
    /// consuming the decision, so there is no second read to allocate a second arena from. A
    /// decision with a streamed run is read by [`Self::into_tiers`] alone: this answers `None` for
    /// one, so a placer that knows only two tiers cannot place three as two.
    #[must_use]
    pub const fn into_parts(self) -> Option<(u64, u64, u64)> {
        match self.streamed {
            None => Some((self.arena_bytes, self.on_the_device, self.movable)),
            Some(_) => None,
        }
    }

    /// **All three tiers** (ADR-0040): the arena's size, the device's prefix of it, and the run a
    /// disk tier streams when one does — everything else is in host memory.
    #[must_use]
    pub const fn into_tiers(self) -> (u64, u64, Option<StreamedRun>) {
        (self.arena_bytes, self.on_the_device, self.streamed)
    }
}

/// **The decision a weight ask has: `arena_now`, on a sealed trait.**
///
/// [`WeightsOnCard`] is an ask and lives in `tenta-placement-host`, the half of placement a host
/// reaches (slice S4). Its decision needs a reading and a placer, which are this crate's, so it
/// cannot be an inherent method of that type any more: it is this trait's one method, implemented
/// here for that type alone. **Sealed**, because the one thing a trait adds over an inherent method
/// is a second implementation — `impl WeightsArena for Mine` answering a decision of its own
/// shape — and a private supertrait makes that a compiler error in every other crate. A caller
/// names the trait to call the method, so the binary and the serving core, which reach neither
/// this crate nor the backend's crate-private re-export of the trait, cannot call it at all.
pub trait WeightsArena: sealed::OnlyTheWeightAsk {
    /// **Decide how much of an arena of `arena_bytes` belongs in the device's memory, and have
    /// `placer` allocate it — one call, which hands back the arena rather than the number.**
    ///
    /// It returned the number, first as a `u64` and then as a `CardShare` newtype, and both were
    /// bent one statement later: `weights_on_card.max(arena_bytes)` for the `u64`, and for the
    /// newtype a second call to this very function — `WeightsOnCard::Whole.bytes_now(anything, …)`
    /// answers `anything`, because the `Whole` arm never looks at the device at all. A constructor
    /// that can be asked for an arbitrary answer is a mint, whatever type it wraps the answer in.
    /// So the decision and the allocation are one call, and no number crosses between them.
    ///
    /// `available` is the reading, not a number read off it, and it is asked here, where the
    /// decision is made: a reading taken before the working set — or before anything else was
    /// allocated — refuses. It has to be a reading of the device `placer` allocates on; one that is
    /// not refuses too, after the freshness check and before any allocation.
    ///
    /// `Fit` leaves the headroom the pool fit also leaves — `charge`'s, the backend's reported figure
    /// since slice S5 — plus the smallest cache worth starting with ([`smallest_useful_cache`]): a
    /// weight placement that took everything would make the pool fit refuse, which is a worse
    /// failure than a slower model.
    ///
    /// The reading has to be the placer's own kind:
    ///
    /// ```compile_fail,E0308
    /// use tenta_placement::{
    ///     ArenaPlacer, BudgetBaseline, ChargeRule, KvPoolSize, WeightsArena, WeightsOnCard,
    /// };
    /// fn elsewhere<P: ArenaPlacer, Q: ArenaPlacer>(
    ///     placer: P,
    ///     reading: &Q::Reading,
    ///     baseline: BudgetBaseline,
    ///     charge: ChargeRule,
    /// ) -> std::io::Result<P::Arena> {
    ///     WeightsOnCard::Fit
    ///         .arena_now(placer, 1, reading, baseline, KvPoolSize::FitDevice, charge, 0, None)
    /// }
    /// ```
    ///
    /// ```
    /// use tenta_placement::{
    ///     ArenaPlacer, BudgetBaseline, ChargeRule, KvPoolSize, WeightsArena, WeightsOnCard,
    /// };
    /// fn here<P: ArenaPlacer>(
    ///     placer: P,
    ///     reading: &P::Reading,
    ///     baseline: BudgetBaseline,
    ///     charge: ChargeRule,
    /// ) -> std::io::Result<P::Arena> {
    ///     WeightsOnCard::Fit
    ///         .arena_now(placer, 1, reading, baseline, KvPoolSize::FitDevice, charge, 0, None)
    /// }
    /// ```
    ///
    /// and nothing outside this crate can implement the trait:
    ///
    /// ```compile_fail,E0277
    /// struct Mine;
    /// impl tenta_placement::WeightsArena for Mine {
    ///     fn arena_now<P: tenta_placement::ArenaPlacer>(
    ///         self,
    ///         _: P,
    ///         _: u64,
    ///         _: &P::Reading,
    ///         _: tenta_placement::BudgetBaseline,
    ///         _: tenta_placement::KvPoolSize,
    ///         _: tenta_placement::ChargeRule,
    ///         _: u64,
    ///         _: Option<&tenta_placement::StreamingAsk>,
    ///     ) -> std::io::Result<P::Arena> {
    ///         unimplemented!()
    ///     }
    /// }
    /// ```
    // **Seven parameters and the receiver, and they stay flat**, for the reason `pool_blocks_of`'s
    // do: a struct of them is a struct literal, and a caller that can assemble the inputs to a
    // placement decision can assemble the decision. The charge rule joined them in slice S5, when
    // the headroom it carries stopped being this crate's constant.
    #[allow(clippy::too_many_arguments)]
    fn arena_now<P: ArenaPlacer>(
        self,
        placer: P,
        arena_bytes: u64,
        available: &P::Reading,
        baseline: BudgetBaseline,
        ask: KvPoolSize,
        charge: ChargeRule,
        for_the_cache: u64,
        // **The host ceiling, the window and the disk ceiling a host set on this load** (ADR-0040),
        // and the arena's layers: `None` for a load with no tiers set, which places exactly what
        // every load before ABI 15 placed.
        streaming: Option<&StreamingAsk>,
    ) -> io::Result<P::Arena>;
}

/// The private supertrait that seals [`WeightsArena`]: nameable in this crate alone.
mod sealed {
    pub trait OnlyTheWeightAsk {}
    impl OnlyTheWeightAsk for crate::WeightsOnCard {}
}

impl WeightsArena for WeightsOnCard {
    #[allow(clippy::too_many_arguments)]
    fn arena_now<P: ArenaPlacer>(
        self,
        placer: P,
        arena_bytes: u64,
        available: &P::Reading,
        baseline: BudgetBaseline,
        ask: KvPoolSize,
        charge: ChargeRule,
        for_the_cache: u64,
        streaming: Option<&StreamingAsk>,
    ) -> io::Result<P::Arena> {
        // **The freshness refusal first**, because it is the one an operator has ever seen from this
        // call: a reading hoisted above an allocation is the defect it names.
        let now = available.available()?;
        if !placer.reads(available) {
            return Err(io::Error::other(
                "a weight placement was decided against a reading of one device and handed to the \
                 allocator of another: the decision divides the free memory of the device it was \
                 read off, so it is placed on that device or not at all",
            ));
        }
        let on_the_device = bytes_of(
            self,
            arena_bytes,
            baseline.budgeted(now, ask),
            charge,
            for_the_cache,
        );
        // **The third tier, through the host half's one arithmetic** (ADR-0040): with no streaming
        // ask the decision is the two figures it always was.
        let (on_the_device, streamed) = match streaming {
            None => (on_the_device, None),
            Some(streaming) => {
                let tiers =
                    tenta_placement_host::weight_tiers(arena_bytes, on_the_device, streaming)?;
                (
                    tiers.card(),
                    tiers.streams().then_some(StreamedRun {
                        from: tiers.streamed_from(),
                        to: tiers.streamed_to(),
                        first_layer: tiers.first_streamed(),
                    }),
                )
            }
        };
        placer.place(PlacementDecision {
            arena_bytes,
            on_the_device,
            movable: 0,
            streamed,
        })
    }
}

/// **How many bytes of an arena of `arena_bytes` belong in the device's memory**, given what the
/// device has free and what the cache must be left.
///
/// **Not public, so it is the arena that crosses to an engine and never the number.** It was
/// `pub` on the backend's type, and re-exported to the binary with it; `pub(crate)` so this
/// crate's own tests can call a pure function of three numbers, and nothing outside it can. It was
/// a method of the ask until slice S4 moved the ask to the host half.
///
/// **A fit that splits the arena keeps whole granules on the device** (slice S5). The driver
/// charges the device's piece up to its granule, so a piece that ended part-way through one was
/// charged up to a granule more than the fit left — out of the room it had just set aside for the
/// cache, which at the smallest serving cache is the difference between a pool that serves one
/// chunk and one the window rule refuses. Rounding down costs the device less than a granule of
/// weights and makes a budget at its floor one that serves (ADR-0039). A fit that keeps the whole
/// arena is not a split, and is not rounded.
pub(crate) fn bytes_of(
    ask: WeightsOnCard,
    arena_bytes: u64,
    available: u64,
    charge: ChargeRule,
    for_the_cache: u64,
) -> u64 {
    // **The arithmetic is the host half's** (the NVMe tier's slice N1), as the smallest useful
    // cache's is: a host predicts what this decision puts in host memory before the load with the
    // same function, so the division of the host tier and this placement cannot disagree about it.
    tenta_placement_host::weights_on_device(
        ask,
        arena_bytes,
        available,
        charge.granule,
        charge.headroom(),
        for_the_cache,
    )
}

/// **Decide how much of one layer's half of a cache belongs in the device's own memory, of the
/// `whole` that half costs, and have `placer` allocate it — one call.**
///
/// `pool_blocks` is how many blocks the half's table can hand out, and `run_bytes(blocks)` what a
/// run of that many blocks costs in the half's row format — the backend's table and row formats,
/// which this crate does not know. `blocks_on_the_card` is the share a [`PoolPlan`] decided, which
/// has no constructor outside that decision.
///
/// Two things this gets right that the expression it replaced did not:
///
///   * **The slack rows go with the last block.** A half is charged for its blocks **and** the rows
///     of slack past them that attention reads into, while `block_run_elements` counts the blocks
///     alone, so the slack always fell past the seam. Measured on a run with no host allowance at
///     all: `cache_in_host=1048576`. A share that holds every block holds the whole half.
///   * **The seam falls on a block boundary**, because the share it is handed is already a whole
///     number of pages in every arena of the layer ([`crate::seam_step`]). Aligning here, per row,
///     gave the key arena 60 blocks and the value arena 63 out of one decision.
///
/// **And the movable part past it** (ADR-0057 amendment of 2026-11-13): the [`MovableBlocks`] the
/// same plan cut beside the card's share, in the half's own row bytes, placed apart so they can
/// move to the device while a yielded drafter's room is free; none past a share that holds the
/// whole pool.
pub fn cache_arena<P: ArenaPlacer>(
    placer: P,
    pool_blocks: usize,
    (blocks_on_the_card, movable_blocks): (CardBlocks, MovableBlocks),
    whole: u64,
    run_bytes: impl Fn(usize) -> io::Result<u64>,
) -> io::Result<P::Arena> {
    let on_the_device = card_half_bytes(pool_blocks, blocks_on_the_card, whole, &run_bytes)?;
    let movable = movable_half_bytes(pool_blocks, blocks_on_the_card, movable_blocks, &run_bytes)?;
    placer.place(PlacementDecision {
        arena_bytes: whole,
        on_the_device,
        movable,
        streamed: None,
    })
}

/// The movable part [`cache_arena`] places, in bytes of the half's row: the run past the card's
/// share, none past a share of the whole pool.
fn movable_half_bytes(
    pool_blocks: usize,
    blocks_on_the_card: CardBlocks,
    movable_blocks: MovableBlocks,
    run_bytes: &impl Fn(usize) -> io::Result<u64>,
) -> io::Result<u64> {
    let card = blocks_on_the_card.get();
    if movable_blocks.get() == 0 || card >= pool_blocks {
        return Ok(0);
    }
    let end = card.saturating_add(movable_blocks.get()).min(pool_blocks);
    Ok(run_bytes(end)?.saturating_sub(run_bytes(card)?))
}

/// The decision [`cache_arena`] makes, without the allocation — private, for the reason
/// [`WeightsOnCard::bytes_of`] is.
fn card_half_bytes(
    pool_blocks: usize,
    blocks_on_the_card: CardBlocks,
    whole: u64,
    run_bytes: &impl Fn(usize) -> io::Result<u64>,
) -> io::Result<u64> {
    if blocks_on_the_card.get() >= pool_blocks {
        return Ok(whole);
    }
    run_bytes(blocks_on_the_card.get())
}

/// **The pool a table is cut for, and where it came from — one decision for every engine.**
///
/// The four arms stood inline in each engine, between the fit and `BlockTable::pooled`, and what
/// guarded them was a source census counting the identifier `pool_blocks`. A critic left the census
/// at its number and rewrote the `FitDevice` arm — `whole_blocks.min(fitted.max(whole_blocks))`,
/// which computes the fit, mentions it, and discards it — so the engine cut the whole product with
/// every suite green. The census was upstream of the only value it cared about.
///
/// Here the decision is a function that takes what it needs and returns what it decided, so a test
/// can call it with each of the four asks and no device. `available_now` is the reading the caller
/// took — reading the device is the backend's — and `None` for the two asks that do not look at it.
/// It is asked twice, by the fit and by the split, and refuses at either if the device has moved.
///
/// **The one road to a [`PoolPlan`].** `PoolPlan::decide` was `pub` and took the reading as a bare
/// `Option<u64>`; it is private now, and a caller outside this crate reaches a plan only through
/// here, with a reading — the backend's refuses when stale, and the module doc says what keeps any
/// other out of the backend.
// **Ten parameters, and they stay flat**, for the reason `Placement::reported`'s do: a struct of
// them is a struct literal, and a caller that can assemble the inputs to a placement decision can
// assemble the decision.
#[allow(clippy::too_many_arguments)]
pub fn pool_blocks_of<R: DeviceReading>(
    pool: KvPoolSize,
    whole_blocks: usize,
    baseline: BudgetBaseline,
    // **The reading, not a number read off it.** A `u64` here is a number the caller may have taken
    // at any point; a reading refuses if the device has moved since.
    available_now: Option<&R>,
    layers: usize,
    // **Host memory the pool may also spend**, on top of what the device has.
    //
    // `TF-P02-068` step five: the key and value cache of a live request does not all have to be in
    // the device's memory. The kernels reach a block through the block table, and a block's address
    // is the layer's base plus an offset — which is true across a device/host seam for the same
    // reason it is true for the weights. So the pool can be larger than the device.
    //
    // Zero is every block on the device, which is what every pool before this was.
    in_host_memory: u64,
    // **What one block costs in each of a layer's arenas**, keys first, for the seam.
    per_block: &[u64],
    charge: ChargeRule,
    // How many positions one block of the pool holds, for a pool an operator declared in positions.
    block_positions: NonZeroUsize,
    bytes_for: impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<PoolPlan> {
    // **The split is decided here and nowhere else.**
    //
    // `blocks_on_the_card` was `pub(crate)` in the backend and the engine called it for itself, one
    // statement after this. That left a second decision writable beside the first: a critic bound
    // the function item to a local (which a `chunk::blocks_on_the_card(` census needle does not
    // match) and shadowed the answer with a whole-pool one, 229 tests green and clippy clean.
    let (blocks, fitted_to) = match pool {
        KvPoolSize::Whole => (whole_blocks, None),
        KvPoolSize::Positions(positions) => (
            pool_blocks_for(positions, whole_blocks, block_positions)?,
            None,
        ),
        KvPoolSize::FitDevice | KvPoolSize::FitBudget(_) => {
            let now = available_now
                .ok_or_else(|| {
                    io::Error::other(
                        "a fitted pool needs the card's own reading and was given none",
                    )
                })?
                .available()?;
            let available = baseline.budgeted(now, pool);
            let fitted = fit_pool(
                available.saturating_add(in_host_memory),
                layers,
                whole_blocks,
                charge,
                &bytes_for,
            )?;
            (fitted, Some(available))
        }
    };
    PoolPlan::decide(
        blocks,
        fitted_to,
        // **The reading, freshness-checked at the call that consumes it**, and resolved against
        // what was asked for.
        budgeted_reading(pool, available_now, baseline)?,
        pool,
        layers,
        charge,
        per_block,
        &bytes_for,
    )
}

/// **How many blocks a declared pool holds.** A budget is rounded up to whole blocks and refused
/// when it holds nothing, or more than the regions could ever map — memory past that is memory no
/// claim can reach.
pub(crate) fn pool_blocks_for(
    positions: usize,
    whole_blocks: usize,
    block_positions: NonZeroUsize,
) -> io::Result<usize> {
    let blocks = positions.div_ceil(block_positions.get());
    if blocks == 0 || blocks > whole_blocks {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a pool of {positions} positions is {blocks} blocks, and this cache's regions can \
                 map between 1 and {whole_blocks}"
            ),
        ));
    }
    Ok(blocks)
}

/// **What the device has left for a pool, charged against whatever budget was asked for — or
/// `None` for an ask that does not read the device.**
///
/// What was left in `backends/amd` of the device/host split after slice S1 (`blocks_on_the_card`
/// minus its arithmetic): resolve the reading against the ask, refuse it if it is stale, and charge
/// it against a diagnostic budget. Private, and called once, by [`pool_blocks_of`].
fn budgeted_reading<R: DeviceReading>(
    ask: KvPoolSize,
    // **`None` is the two asks that do not read the device.** `Whole` and `Positions(n)` cut the
    // pool the operator named without reading device memory, so there is nothing to split against
    // and nothing to split.
    on_the_card: Option<&R>,
    baseline: BudgetBaseline,
) -> io::Result<Option<u64>> {
    // **`None` is legal only for the asks that do not read the device**, and those asks require it.
    //
    // This arm used to be a `pub(crate) fn every_block_on_the_card` the engine called for itself —
    // a free constructor for a type whose entire purpose is not having one — and `let
    // blocks_on_the_card = every_block_on_the_card(pool_blocks);` put the whole pool back on the
    // card with 228 tests green. Moving it inside the split renamed it rather than removing it:
    // `blocks_on_the_card(pool, None, …)` still minted "every block on the card" from anywhere in
    // the backend, with 229 tests green and clippy clean. The ask has to agree here **and** in
    // `card_blocks`, whose only road decides the pool and the seam in one call.
    let reading = match (BudgetBaseline::reads_the_card(ask), on_the_card) {
        (false, None) => return Ok(None),
        (true, Some(reading)) => reading,
        (false, Some(_)) => {
            return Err(io::Error::other(
                "a pool that was not fitted to the card was handed a reading of it: the blocks it \
                 holds are the ones that were asked for, and nothing about the card changes them",
            ));
        }
        (true, None) => {
            return Err(io::Error::other(
                "a fitted pool needs the card's own reading to know which of its blocks the card \
                 holds, and was given none",
            ));
        }
    };
    // **The reading, freshness-checked here.** This took a `u64` the engine produced from the
    // backend reading's report accessor — whose own doc says no freshness is claimed — so the one
    // decision step five added was the one decision the mechanism did not cover. An allocation
    // inserted between the reading and this call went unnoticed while `pool_blocks_of`, one
    // statement above, would have refused it. The trait has no such accessor.
    Ok(Some(baseline.budgeted(reading.available()?, ask)))
}

/// **The device's share of a *given* pool, split the way [`pool_blocks_of`] splits the pool it
/// fitted** — for a backend's own tests, which reach a split of a pool they name.
///
/// Behind the `fixture` feature, which no shipped build enables. It is the same two private calls
/// [`pool_blocks_of`] makes, in the same order — the reading resolved against the ask and
/// freshness-checked, then the split — so a backend's test of its own reading's refusal goes
/// through the road production takes. What it adds over [`CardBlocks::for_a_test`], which mints
/// any share, is nothing a test could not already have.
#[cfg(feature = "fixture")]
#[allow(clippy::too_many_arguments)]
pub fn split_a_given_pool_for_a_test<R: DeviceReading>(
    pool_blocks: usize,
    on_the_card: Option<&R>,
    baseline: BudgetBaseline,
    ask: KvPoolSize,
    layers: usize,
    charge: ChargeRule,
    per_block: &[u64],
    bytes_for: &impl Fn(usize) -> io::Result<(u64, u64)>,
) -> io::Result<CardBlocks> {
    PoolPlan::decide(
        pool_blocks,
        None,
        budgeted_reading(ask, on_the_card, baseline)?,
        ask,
        layers,
        charge,
        per_block,
        bytes_for,
    )
    .map(PoolPlan::on_the_card)
}

/// **The device's reading a diagnostic budget is measured from**, taken before the engine allocates.
///
/// A type and not an `Option<u64>` local, because a local can be redefined. `pool_blocks_of` took
/// `started_with: Option<u64>`, and a critic wrote `let started_with = None;` one line above the
/// sampling — no shadow in the gap any adjacency assertion watches, no census left to notice, and
/// `--vram-budget` silently stopped charging for the weights: the pool fitted to the whole card.
/// The only way to make one is [`Self::before_weights`], which takes a reading, so `None` is a
/// type error where it used to be a plausible value.
///
/// It also removes a transposition. `budgeted_available(started, now, budget)` took the two
/// readings side by side and a critic swapped them; the test could not see it, because the test
/// passed the same number for both. One of them is `self` now.
///
/// A caller cannot write one:
///
/// ```compile_fail,E0423
/// let _ = tenta_placement::BudgetBaseline(None);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct BudgetBaseline(Option<u64>);

impl BudgetBaseline {
    /// **Reads the device before the weights land, and only when a budget is what was asked for.**
    /// `FitDevice` is measured later instead, once the weights are resident, because there the
    /// question is what the device has left rather than what this process took.
    ///
    /// `read` takes the reading, and is called only for an ask that [`Self::samples`]; a reading it
    /// answers is asked for its figure at once, so freshness is the reading's own and never fails
    /// here in practice — what the type buys is that no baseline exists without one.
    pub fn before_weights<R: DeviceReading>(
        pool: KvPoolSize,
        read: impl FnOnce() -> io::Result<R>,
    ) -> io::Result<Self> {
        // **The decision is split out because the reading needs a device and the decision does
        // not.** This was one `match` inside the constructor, and it had no test at all:
        // `FitBudget(_) => None` is a one-token edit that makes `--vram-budget` stop charging for
        // the weights. `samples` is the half a test can reach, and
        // `a_budget_is_the_only_ask_measured_before_the_weights` reaches it.
        Ok(BudgetBaseline(if Self::samples(pool) {
            Some(read()?.available()?)
        } else {
            None
        }))
    }

    /// **Whether an ask reads the device at all.** One place decides it,
    /// [`KvPoolSize::reads_the_card`], beside the ask itself; this is the name the engines read it
    /// by.
    #[must_use]
    pub const fn reads_the_card(pool: KvPoolSize) -> bool {
        pool.reads_the_card()
    }

    /// **Which asks are measured before the weights land.** A budget is measured from the start
    /// because what this process allocates comes off it; `FitDevice` is measured afterwards
    /// instead, because there the question is what the device has left rather than what was taken.
    #[must_use]
    pub const fn samples(pool: KvPoolSize) -> bool {
        match pool {
            KvPoolSize::FitBudget(_) => true,
            KvPoolSize::Whole | KvPoolSize::Positions(_) | KvPoolSize::FitDevice => false,
        }
    }

    /// **A baseline a test names.**
    ///
    /// Behind the `fixture` feature, which no shipped build enables: it was `#[cfg(test)]` while
    /// the type lived in the backend, and `cfg(test)` cannot cross a crate boundary.
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn for_a_test(started: Option<u64>) -> Self {
        BudgetBaseline(started)
    }

    /// **What a budget has left once what this process took is charged against it.**
    ///
    /// It takes the ask rather than the budget's number, so there is one `u64` argument and the two
    /// readings cannot be transposed. That mattered: `budgeted_available(started, now, budget)` is
    /// **symmetric in `now` and `budget`** — `min(a, b − (s−a)⁺) == min(b, a − (s−b)⁺)` for every
    /// input, which is easy to miss and impossible to catch, since swapping them is an equivalent
    /// mutant no test can kill. A critic swapped them; the answer is not a better test.
    pub(crate) fn budgeted(self, now: u64, ask: KvPoolSize) -> u64 {
        let KvPoolSize::FitBudget(budget) = ask else {
            return now;
        };
        match self.0 {
            Some(started) => budgeted_available(started, now, budget),
            // A budget asked for with no baseline is the budget itself, bounded by the device. It
            // cannot arise from `before_weights`, which samples for exactly this ask.
            None => now.min(budget),
        }
    }
}

/// **What a diagnostic budget leaves for the pool**: the budget less what this engine allocated
/// since `started` was read, and never more than the device has `now`.
///
/// The arithmetic is the host half's since the NVMe tier's slice N1, for the reason
/// [`bytes_of`]'s is.
pub(crate) fn budgeted_available(started: u64, now: u64, budget: u64) -> u64 {
    tenta_placement_host::budgeted_available(started, now, budget)
}

/// **The smallest key and value cache worth starting with**, in bytes over every attention layer.
///
/// What a weight fit must leave behind: the smallest cache a server can answer in — for every
/// seat, one prefill chunk of window and the padding admission charges on top of it
/// (`padding`: the engine's declared prefill minimum, or the configured chunk when it declares
/// none). **It counted one chunk a seat until slice S5**, and the served-window rule refuses a pool
/// that holds less than a chunk and its padding, so a weight fit that left exactly this much chose
/// a refusal after all: `qwen38-27b` at `--vram-budget 8GiB` and two seats was left 496 positions a
/// seat where 512 serve (ADR-0039; the disposition's point 2). Below one chunk and its padding the
/// server refuses its window at start-up anyway, so a placement that left less would be choosing a
/// refusal over a slower model.
///
/// `bytes_for(blocks)` is one layer's key and value buffers for a pool of that many blocks — the
/// same function the fit and the allocation use, **at the caller's slack**. It read the dense
/// engine's eight from a function whose only caller is the mixed engine, whose slack is sixteen;
/// the granule swallowed the difference, and it was still the same bug in the same place.
///
/// **Charged the way `fit_pool` charges**, or this reserves a number the fit cannot use. The
/// driver rounds every allocation up to its own granule, and the cache is two buffers per attention
/// layer — so at a handful of blocks the granule, not the data, is the cost: a per-layer key buffer
/// of a few hundred kibibytes is charged a whole 2 MiB on the R9700. The first version reserved the
/// data, the weights took the rest, and the pool fit then refused the device it had been left with
/// — measured, on a diagnostic 4 GiB card, as "that holds no block of the key and value cache".
///
/// The arithmetic is the host half's ([`tenta_placement_host::smallest_serving_cache`]), so the
/// floor a host checks a budget against before any load and the room this fit leaves are one
/// number.
pub fn smallest_useful_cache(
    seats: usize,
    layers: usize,
    chunk_positions: NonZeroUsize,
    padding: usize,
    block_positions: NonZeroUsize,
    charge: ChargeRule,
    bytes_for: impl FnOnce(usize) -> io::Result<(u64, u64)>,
) -> io::Result<u64> {
    tenta_placement_host::smallest_serving_cache(
        seats,
        tenta_placement_host::WindowShape::new(block_positions, chunk_positions),
        padding,
        charge.granule,
        layers,
        bytes_for,
    )
}
