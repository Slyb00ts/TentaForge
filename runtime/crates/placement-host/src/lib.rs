// =============================================================================
// File: lib.rs
// Description: The half of placement a host may reach: the asks a host writes for a pool and for
//              the weights, the window a server answers inside once its pool is known, and the
//              division of one device and one host tier between the models a server holds. It
//              reads no device, decides no placement and names no device-side type.
// Example: let budgets = divided_budgets(free, &demands)?;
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

//! **The host rules of placement, and nothing a host could forge a placement with.**
//!
//! `TF-P02-068` phase C, slice S4. The design put the served-window rule and the per-model division
//! into `tenta-placement` and had `tenta-serving` call them. Slice S3 left that crate with two
//! unsealed public traits — a device reading and an arena placer — and, through them, a baseline, a
//! plan, a device share and a decision that any crate with a normal edge to it can mint; what kept
//! that out of memory was that only `backends/amd` has such an edge. Giving the serving core one
//! would have ended that. So placement is two crates:
//!
//! * **this one**, which a host reaches through `tenta-serving`: the four pool asks
//!   ([`KvPoolSize`]), the three weight asks ([`WeightsOnCard`]), the served window ([`ServedWindow`]
//!   and [`served_window`], with the padding admission charges and the one-chunk floor a declared
//!   window is held to) and the owner's rule for dividing one device between several models
//!   ([`ModelDemand`], [`divided_budgets`]);
//! * **`tenta-placement`**, which only a backend reaches: the fit, the seam, the two reports, the
//!   decisions and the traits a backend supplies its reading and its allocator through. It depends
//!   on this crate for the asks, so this crate cannot depend on it — Cargo refuses a cycle — and
//!   nothing here can name a device-side type, let alone re-export one.
//!
//! What a host can do with this crate is write an ask, compute a window and divide a device's free
//! bytes. None of those reaches memory: an ask crosses the plugin ABI as two words and the backend
//! resolves it against its own reading, a window bounds what a server admits, and a budget is a
//! `u64` the backend fits itself into as it fits `--vram-budget`.
//!
//! The figures a backend owns — how many positions one block of its key and value pool holds and
//! how many positions one prefill chunk is — arrive as a [`WindowShape`] the host builds from that
//! backend's constants.
//!
//! **And since slice S5 (ADR-0039), the floor a budget is held to.** A backend reports what its
//! device is before anything is loaded on it — the working set an engine opens, what a pool block
//! costs, the allocation granule and the driver's headroom — and the host turns those figures into
//! a [`BudgetFloor`]: the least a budget can be and still leave a server something to answer in.
//! The arithmetic is here, once, and [`smallest_serving_cache`] is the same arithmetic the backend's
//! weight fit leaves room for, so the host's floor and the backend's fit cannot disagree about what
//! "the smallest cache" is. A floor is a number a host refuses by; it reaches no memory.
//!
//! **And since TF-P02-068 phase C item 2, slice D2, the default host allowance**
//! ([`default_host_allowance`]): the ceiling on host memory a fitted pool may spend when the
//! operator named none, from the host tier the backend reported. A number the host hands the
//! backend, as `--kv-in-host` is; it reaches no memory either.
//!
//! **And since the slice after D2, the host tier divided between the models of one server**
//! ([`HostDemand`], [`divided_host_allowances`]): the owner's rule for the card, applied to the
//! host tier, so every model of a several-model server is handed a host allowance as one model is.
//! A server of one model is handed exactly [`default_host_allowance`].
//!
//! **And since the NVMe tier's slice N1, what the host tier is and what the weights take of it.**
//! The tier a server divides is [`HostTier`]: the smaller of what the backend reports its host tier
//! has free and what the operating system says is available less [`HOST_RESERVE`]. What each
//! model's weights put there is [`WeightsSplit`], predicted before the load by the weight fit's own
//! arithmetic ([`weights_on_device`], [`budgeted_available`], which `tenta-placement`'s decision
//! calls), so the division subtracts the weights that will be in host memory and not the whole
//! arena. A host budget caps weights, prefix store and cache together, and a model whose weights
//! card and host together cannot hold is refused before anything is loaded, naming every
//! figure.

use std::io;
use std::num::{NonZeroU64, NonZeroUsize};

/// **How big the pool behind a cache is.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPoolSize {
    /// Every block of every region — what every cache in this tree was until `TF-P02-054` stage
    /// two, and still what a one-shot command cuts: its cache is sized for its own reach.
    Whole,
    /// A budget an operator declared, in positions (`--kv-positions`).
    Positions(usize),
    /// **As many blocks as the card can still hold once everything else is on it**, capped at the
    /// whole product. The default for a server (`TF-P02-068`): the engine fits itself to the card
    /// rather than asking the operator to know its memory.
    FitDevice,
    /// **Diagnostic: the same fit, as if the card had this many bytes for this engine** — what
    /// the engine allocates after its first reading comes off it, and a real card with less still
    /// wins. `--vram-budget`; it reproduces a smaller card on a large one, and no default run takes
    /// it.
    FitBudget(u64),
}

impl KvPoolSize {
    /// **Whether an ask reads the device at all.** `Whole` and `Positions(n)` cut the pool the
    /// operator named and never look; the two fits do. Written once, because two places deciding it
    /// separately is two places that can disagree about whether a reading was required.
    #[must_use]
    pub const fn reads_the_card(self) -> bool {
        match self {
            Self::FitDevice | Self::FitBudget(_) => true,
            Self::Whole | Self::Positions(_) => false,
        }
    }
}

/// **Where the weights go: the device's own memory, host memory, or as much of the device as
/// fits.**
///
/// The binding constraint of `TF-P02-068`. On the R9700 `qwen38-27b` is 17.69 GiB of weights, so no
/// cache policy makes it start on a small card — the weights are the thing that has to move. Host
/// memory is read by the device over the bus at the same addresses, so a model larger than the
/// device runs rather than refusing.
///
/// An enum beside [`KvPoolSize`] and resolved the same way: the roots say what was asked for and
/// the engine turns it into an arena against a reading it takes itself, once the working set is
/// resident. A root that resolved it would be guessing at the working set.
///
/// **An ask, and only an ask, in this crate.** The decision that turns it into an arena —
/// `arena_now`, which needs a device reading and the backend's allocator — is `tenta-placement`'s,
/// behind a sealed trait that crate implements for this type; a host that holds a
/// `WeightsOnCard` holds two ABI words and no road to memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightsOnCard {
    /// As much of the arena as the device can hold once the working set is on it and a usable
    /// cache is left for. The default, and what makes a model larger than the device start by
    /// itself.
    Fit,
    /// Every byte in the device's own memory, whatever is left. What `backends/amd` did before the
    /// arena could be split — kept so a measurement has something to compare against.
    Whole,
    /// At most this many bytes on the device. An operator's override, and the only way to force a
    /// placement a fit would not choose.
    AtMost(u64),
}

/// **The two figures of a backend's shape the window rule is written in.**
///
/// How many positions one block of the key and value pool holds — the conversion from the `blocks`
/// a backend reports to the positions a window is counted in — and how many positions one prefill
/// chunk is: the padding admission charges an engine that declares no minimum of its own, and the
/// shortest window a server can answer in. Both are a backend's constants today, handed in by the
/// host that registered it; neither crosses the plugin ABI yet (slice S5).
///
/// Both are [`NonZeroUsize`]: a block of no positions would narrow every window to nothing and a
/// chunk of none would admit a window no prefill can fill, and a backend that does not know either
/// cannot be served on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowShape {
    block_positions: NonZeroUsize,
    prefill_chunk: NonZeroUsize,
}

impl WindowShape {
    /// The shape a backend's pool and prefill are cut in.
    #[must_use]
    pub const fn new(block_positions: NonZeroUsize, prefill_chunk: NonZeroUsize) -> Self {
        Self {
            block_positions,
            prefill_chunk,
        }
    }

    /// Positions one block of the key and value pool holds.
    #[must_use]
    pub const fn block_positions(self) -> usize {
        self.block_positions.get()
    }

    /// Positions one prefill chunk is.
    #[must_use]
    pub const fn prefill_chunk(self) -> usize {
        self.prefill_chunk.get()
    }

    /// **Positions a fitted pool of `blocks` blocks offers**, at this backend's own block and
    /// capped at every position of every seat (`seats` windows of `window` positions), saturating:
    /// the one conversion from the blocks a host fitted for a spanned model's shared pool (ABI 21
    /// group 23) to the positions that pool is declared in. A fit never asks for more than the
    /// whole product, as the backend's own fit never cuts more.
    #[must_use]
    pub const fn fitted_pool_positions(self, blocks: usize, seats: usize, window: usize) -> usize {
        let held = blocks.saturating_mul(self.block_positions.get());
        let whole = seats.saturating_mul(window);
        if held < whole { held } else { whole }
    }
}

/// **The window a server answers inside, which only [`served_window`] can say.**
///
/// A `usize` here was a `usize` anywhere. The mixed root handed its resident `context.get()` —
/// the **declared** window — one line after computing and printing the served one, so a server
/// whose pool held `52080` positions advertised `262144` and admitted requests it could only
/// fail later, inside `reserve_or_evict`, as `KvPoolExhausted`. The card's contract is that a
/// narrowed window is refused at the door; it was narrowed in the transcript and nowhere else.
///
/// `.campaign/narrowed-window.sh` exists for exactly that defect and its pass condition is
/// `HOST_WINDOW == SERVED`. It could once only be pointed at a model this box can load, which
/// was thought to be the dense engine alone, so it never saw the mixed root's copy of it. **A
/// probe that runs on one engine is not a guard for both**, so the second answer is this type.
///
/// **Its field is private to this crate, and that is the boundary now.** It was private to a
/// `mod window` inside the binary, whose `pub(super)` items a census counted, because a private
/// field is private to its module and the binary's roots shared one. A crate is a stronger module:
/// the tuple constructor is unreachable from every other crate by the compiler's rule, and
/// `a_served_window_has_one_constructor_a_shipped_build_can_reach` counts what this crate declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServedWindow(usize);

impl ServedWindow {
    /// The number, for the two things that need one: the resident's limits and a transcript
    /// line.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }

    /// **The one constructor, and private to this crate.**
    ///
    /// It was `pub(super)` inside the binary's `mod window` — and `super` was the crate root, the
    /// module both engine roots lived in. So the tuple spelling was closed and the constructor was
    /// not: `ServedWindow::of_pool(arguments.positions)` compiled in either root and passed 105
    /// tests, which is the same defect one level up.
    const fn of_pool(window: usize) -> Self {
        Self(window)
    }

    /// **A window a test names, and a road no production caller has.**
    ///
    /// The tests hold the binary's `pool_line` and `narrowing_note` to their output for windows they
    /// choose, which needs a window that came from nowhere. It was `#[cfg(test)]` while the type was
    /// the binary's own; `cfg(test)` cannot cross a crate boundary, so it is behind the `fixture`
    /// feature, which only a development edge enables.
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn for_a_test(window: usize) -> Self {
        Self(window)
    }
}

/// **The padding admission charges an engine, which is not always this engine's `HEAD_TOKENS`.**
///
/// `reserve_or_evict` claims `prompt + padding`, where padding is the executor's
/// `minimum_prefill_chunk()` or the configured prefill chunk when the engine declares nothing.
/// `DenseEngine` declares `HEAD_TOKENS`; **`MixedEngine` declares nothing**, deliberately —
/// answering 128 for it once moved a live Qwen seat's reuse grid from 256 to 128 — so admission
/// charges it the configured chunk. Both roots passed the literal `HEAD_TOKENS` to
/// [`served_window`], so every mixed fit was short by the difference.
///
/// It is public so the start-up line can report the number rather than a reader guessing it, and so
/// `.campaign/narrowed-window.sh` can check the narrowing against what was charged instead of
/// against a constant of one engine's. It answers a `usize` and not a window, so it is no road to
/// one.
#[must_use]
pub const fn admission_padding(engine_minimum: usize, shape: WindowShape) -> usize {
    match engine_minimum {
        0 => shape.prefill_chunk(),
        declared => declared,
    }
}

/// **A declared window no shorter than one prefill chunk**, or the refusal that says why.
///
/// A server declares the whole context window each request is answered inside, and a window shorter
/// than one chunk is one no prefill can fill: the server would bind and then refuse every request it
/// accepted. The binary refuses `--positions` with this sentence before it opens anything, and
/// [`served_window`] refuses a narrowed window with it, wrapped in the pool's numbers.
///
/// # Errors
///
/// `InvalidInput` when `positions` is shorter than the shape's prefill chunk.
pub fn admit_declared_window(positions: usize, shape: WindowShape) -> io::Result<()> {
    let chunk = shape.prefill_chunk();
    if positions >= chunk {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "--positions {positions} is shorter than one prefill chunk ({chunk} positions), \
             so this server would bind and then refuse every request it accepted. A server \
             declares the whole context window each request is answered inside, and it has to hold \
             at least one chunk"
        ),
    ))
}

/// **The window a server answers inside: the declared one, or less when its pool holds less.**
///
/// A request is promised its prompt plus the prefill's padding, and a pool that cannot hold that
/// for a request at the declared window would refuse such a request one at a time, having
/// advertised the window at start-up. So a pool smaller than the declared window narrows it —
/// by the padding too, since the region's own clamp is the declared window and not this one — and
/// says so; one too small for any window a server answers in is refused here, with the numbers.
///
/// **Only a pool the engine fitted is narrowed.** An operator who declared a pool smaller than a
/// window (`--kv-positions`) declared both on purpose — the probes that exercise the pool's
/// refusals and evictions are exactly that — and the request that cannot fit is told so, `400`.
///
/// **What this bounds, and what it does not — because it bounds one of three terms.**
///
/// Admission's promise is `max(prompt + padding, prompt + max_tokens + 1, restoring)`
/// (`execute.rs::promise_for`). The window narrows by the padding, which is the first term.
/// `max_tokens` is a per-request number bounded by the serving composition's capability and
/// security limits — this crate does not choose those bounds. `intake.rs` refuses on
/// `prompt > context_window` alone, so a request whose **prompt** is inside the advertised window
/// can still promise more than the pool holds and be refused. On the card's own transcript
/// (191 blocks, one seat, advertised 2800) a 2600-token prompt with `max_tokens: 512` promises
/// 3113 against 3056, and is refused.
///
/// **That refusal is at the door and names both numbers** — "this request may need N blocks and
/// the key and value pool can give it at most M" — so it is not the silent late failure this type was
/// written for. But the advertised window is a bound on the **prompt**, not a promise that
/// every request inside it is admissible, and saying so is the honest description. Narrowing by
/// the maximum `max_tokens` bound instead would take that many positions off every advertised
/// window to cover a request nobody sent. A critic pointed at this; the card records it as a gap
/// rather than a number changed on the way past.
///
/// **And the window is what one request can hold of the whole pool, not a seat's share of it**
/// (TF-P02-026, dynamic pool phase 1). It was the pool divided by the seats, so that the window was
/// reachable by every seat at once; with the slot count derived from memory (dozens of slots on a
/// hybrid model) that share narrowed a 262,144-position window to a few thousand. The pool is
/// shared as vLLM's is: a request may hold as much of it as the window allows, the slot count is
/// chosen so the pool holds a reference request for every slot, and a request that cannot be
/// promised its blocks now waits for them in the server's queue instead of being refused.
///
/// **The two pool figures are the caller's here, and the caller is the serving core.** In the
/// binary this was private to `mod window` and reached only through a door that read both figures
/// off the `PlacementReportRepr` the backend reported, because a critic had passed
/// `fitted = false` in one root and `pool_blocks = usize::MAX` in the other. That door is
/// `tenta_serving::placement::served_window_of_report` now: this crate takes no edge to the ABI's
/// reprs, the binary has no edge to this crate (`E139` refuses one: the core reaches it), and the
/// core re-exports the door and not this function, which
/// `the_host_rules_reach_the_binary_through_one_door` in `tenta-serving` pins.
///
/// # Errors
///
/// `InvalidInput` when a fitted pool's share, less the padding, is shorter than one prefill chunk.
pub fn served_window(
    declared: usize,
    pool_blocks: usize,
    fitted: bool,
    engine_minimum: usize,
    shape: WindowShape,
) -> io::Result<ServedWindow> {
    // **The padding admission actually charges, and not this engine's `HEAD_TOKENS`.**
    //
    // `reserve_or_evict` claims `prompt + padding` where padding is the executor's
    // `minimum_prefill_chunk()`, or the configured prefill chunk when the engine declares
    // nothing (`execute.rs`). `DenseEngine` declares `HEAD_TOKENS`; **`MixedEngine` declares
    // nothing**, deliberately — answering 128 for it once moved a live Qwen seat's reuse grid
    // from 256 to 128 — so admission charges it the configured chunk, 256. Both roots passed
    // the literal `HEAD_TOKENS` here, so every mixed fit was 128 short: the same
    // after-admission failure this type exists to prevent, in the band the previous round
    // thought it had just closed.
    // One divergence stays, and it is admission's: `execute.rs` reads the executor through
    // `try_borrow` and falls back to `0` — hence the configured chunk — when the borrow fails.
    // Nothing asserts the borrow succeeds, so on that path admission could charge 256 where
    // this says 128, in the unsafe direction, for the dense engine. Not shown reachable; said
    // rather than assumed.
    let padding = admission_padding(engine_minimum, shape);
    // **The whole pool, which every slot shares** (TF-P02-026): one request may hold all of it.
    let held = pool_blocks.saturating_mul(shape.block_positions());
    // **Plus the padding, because the padding is what a request at this window will reach.**
    //
    // This read `held >= declared`, and the branch below subtracts the padding for the stated
    // reason that a request admitted at window `W` claims `W + padding` positions. So a share in
    // `[declared, declared + padding)` took this return and advertised the full declared window
    // over a share that cannot hold one request at it — `KvPoolExhausted` after admission, which is
    // the defect this whole type exists to prevent, in a 128-position band of every fit. A test
    // asserted the band as correct behaviour (`held == 4096` for `declared == 4096`).
    if !fitted || held >= declared.saturating_add(padding) {
        return Ok(ServedWindow::of_pool(declared));
    }
    let window = held.saturating_sub(padding);
    admit_declared_window(window, shape).map_err(|refusal| {
        io::Error::new(
            refusal.kind(),
            format!(
                "the key and value pool holds {held} positions, and less the prefill's padding of \
                 {padding} that is no window a server can answer in: {refusal}"
            ),
        )
    })?;
    Ok(ServedWindow::of_pool(window))
}

/// **How many blocks the smallest pool a server can answer in holds**: for every seat, one prefill
/// chunk of window and the padding admission charges on top of it, in whole blocks.
///
/// It is what [`served_window`] needs a fitted pool's share to hold before it will name any window
/// at all — `held >= chunk + padding` — so a pool this size narrows the declared window to exactly
/// one chunk and no smaller pool is served. It counted one chunk a seat until slice S5, which is a
/// pool the served-window rule then refused: `qwen38-27b` at `--vram-budget 8GiB` was left 496
/// positions a seat where a window of one chunk and its padding needs 512.
#[must_use]
pub const fn smallest_serving_blocks(seats: usize, shape: WindowShape, padding: usize) -> usize {
    let per_seat = (shape.prefill_chunk() + padding).div_ceil(shape.block_positions());
    let seats = if seats == 0 { 1 } else { seats };
    seats * per_seat
}

/// **The smallest key and value cache a server can answer in**, in bytes over every cache layer, as
/// the device charges it: [`smallest_serving_blocks`] blocks, each layer's two halves rounded up to
/// the allocation granule.
///
/// `bytes_for(blocks)` is one layer's key and value buffers for a pool of that many blocks — the
/// same function the fit and the allocation use, so this reserves a number the fit can use. At a
/// handful of blocks the granule and not the data is the cost: a key buffer of a few hundred
/// kibibytes is charged a whole granule.
///
/// One function for both sides of the boundary: the backend's weight fit leaves this much behind
/// (`tenta-placement`'s `smallest_useful_cache` is this, with the backend's own rows), and a host
/// counts it in a [`BudgetFloor`] from the figures the backend reported.
///
/// # Errors
///
/// What `bytes_for` refuses, and a cache whose bytes do not fit in sixty-four bits.
pub fn smallest_serving_cache(
    seats: usize,
    shape: WindowShape,
    padding: usize,
    granule: NonZeroU64,
    layers: usize,
    bytes_for: impl FnOnce(usize) -> io::Result<(u64, u64)>,
) -> io::Result<u64> {
    let (keys, values) = bytes_for(smallest_serving_blocks(seats, shape, padding))?;
    let charged = |bytes: u64| bytes.div_ceil(granule.get()).checked_mul(granule.get());
    charged(keys)
        .zip(charged(values))
        .and_then(|(keys, values)| keys.checked_add(values))
        .and_then(|half| half.checked_mul(layers.max(1) as u64))
        .ok_or_else(|| io::Error::other("a smallest cache that does not fit in sixty-four bits"))
}

/// **How many bytes of a weight arena of `arena_bytes` the device's own memory holds**, given what
/// the device has for it (`available`, the reading the fit divides) and the cache it must leave.
///
/// **The weight fit's arithmetic, written once for both sides of the boundary** (the NVMe tier's
/// slice N1). `tenta-placement`'s `bytes_of` — the decision `arena_now` hands the backend's placer
/// in the same call — is this function over the backend's charge rule, as its smallest useful cache
/// is [`smallest_serving_cache`]. A host calls it to predict, before the load, what the fit will
/// put in host memory ([`WeightsSplit`]); it answers a number and places nothing, so it is no road
/// to memory: the decision that reaches the placer still has no constructor outside that crate.
///
/// `Whole` is the arena; `AtMost(n)` is `n` capped at the arena; `Fit` is what is left once the
/// headroom and the cache are taken off, the whole arena when that holds it and otherwise rounded
/// down to whole granules, because the driver charges a partial granule whole out of the room left
/// for the cache (slice S5).
#[must_use]
pub const fn weights_on_device(
    ask: WeightsOnCard,
    arena_bytes: u64,
    available: u64,
    granule: NonZeroU64,
    headroom: u64,
    for_the_cache: u64,
) -> u64 {
    match ask {
        WeightsOnCard::Whole => arena_bytes,
        WeightsOnCard::AtMost(bytes) => {
            if bytes < arena_bytes {
                bytes
            } else {
                arena_bytes
            }
        }
        WeightsOnCard::Fit => {
            let room = available
                .saturating_sub(headroom)
                .saturating_sub(for_the_cache);
            if room >= arena_bytes {
                arena_bytes
            } else {
                room - room % granule.get()
            }
        }
    }
}

/// **A weights part read by gather, one row a token** (ADR-0016 amendment of 2026-12-02, decision 5: Gemma 4's
/// per-layer token table, the `per-layer-token-table` part): it lies at the arena's tail from `start`, on a page, and a
/// pass reads `row_bytes` of it a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherPart {
    pub start: u64,
    pub row_bytes: u64,
}

/// **Where the weight fit put an arena that ends in a gather part** ([`place_gather_part`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherPlacement {
    /// Bytes at the start of the arena in the device's own memory.
    pub card: u64,
    /// Bytes past them in host memory: the whole gather part where it left the card, and any of the rest the fit could
    /// not hold.
    pub host: u64,
    /// Whether the gather part lies in host memory (its rows reach a pass by gather from there).
    pub part_in_host: bool,
    /// **The gather's price on the device**: where the part is in host memory, the bytes of the rows a pass of
    /// `rows` gathers onto the card (a working-set part, pass scratch); zero where the part is on the card.
    pub gather_bytes: u64,
}

impl GatherPart {
    /// The table recut and the one allocation for the two layer slots. A zero slot
    /// means no staging (including a prompt that reads the host planes in place).
    /// The caller still places the original ask, then the table recut, then the resident.
    /// Returns None for an invalid table or an overflowing slot allocation.
    #[must_use]
    pub fn layered_parts(
        self,
        arena: u64,
        placed: u64,
        rows: u64,
        slot: u64,
    ) -> Option<(Option<GatherPlacement>, u64)> {
        if placed >= arena {
            return Some((None, 0));
        }
        let held = placed - placed % SPILL_PAGE;
        let gather = if self.row_bytes == 0 && self.start == arena {
            None
        } else {
            Some(place_gather_part(arena, held, self, rows)?)
        };
        let card = gather.map_or(held, |part| part.card);
        let stage = slot.checked_mul(2)?;
        if !slot.is_multiple_of(SPILL_PAGE) {
            return None;
        }
        Some((
            gather,
            if card < self.start && stage < card {
                stage
            } else {
                0
            },
        ))
    }

    /// The split for host accounting only. A fit may find more room than predicted.
    /// Residence grows until staging first fits, drops there, then grows to the
    /// table. At the table and at the whole arena it can only rise. Check both minima.
    #[must_use]
    pub fn layered_host_split(
        self,
        split: WeightsSplit,
        rows: u64,
        slot: u64,
        fit: Option<NonZeroU64>,
    ) -> Option<WeightsSplit> {
        let resident = |placed: u64| {
            if placed >= split.arena {
                return Some(split.arena);
            }
            let (gather, stage) = self.layered_parts(split.arena, placed, rows, slot)?;
            gather
                .map_or(placed - placed % SPILL_PAGE, |part| part.card)
                .checked_sub(stage)
        };
        let mut kept = resident(split.on_device)?;
        if let Some(granule) = fit {
            if !granule.get().is_multiple_of(SPILL_PAGE) {
                return None;
            }
            if let Some(next) = slot
                .checked_mul(2)?
                .checked_add(1)?
                .checked_next_multiple_of(granule.get())
                && next > split.on_device
                && next < split.arena
            {
                kept = kept.min(resident(next)?);
            }
        }
        // The last host page backs the tail too. Only this accounting copy
        // includes its padding. The original split and loader retain the payload.
        let backed = if kept == split.arena {
            split.arena
        } else {
            split.arena.checked_next_multiple_of(SPILL_PAGE)?
        };
        Some(WeightsSplit {
            arena: backed,
            on_device: kept,
            ..split
        })
    }
}

/// **The fit of an arena whose tail is a gather part** (ADR-0016 amendment of 2026-12-02, decision 5): the part is the
/// first to leave the card, and whole. Where the fit's `on_device` holds the arena, everything is on the card. Where it
/// does not, the part goes to host memory whole (a gather reads its rows from one place, so a part split between the
/// card and the host would be read from neither), the card keeps at most the arena's head before it, and a pass's
/// gathered rows are priced on the card: `rows` rows of the part's `row_bytes`. `None` for a part that does not lie
/// inside the arena on a [`SPILL_PAGE`], or a price past a word.
#[must_use]
pub const fn place_gather_part(
    arena: u64,
    on_device: u64,
    part: GatherPart,
    rows: u64,
) -> Option<GatherPlacement> {
    if part.start > arena || !part.start.is_multiple_of(SPILL_PAGE) || part.row_bytes == 0 {
        return None;
    }
    if on_device >= arena {
        return Some(GatherPlacement {
            card: arena,
            host: 0,
            part_in_host: false,
            gather_bytes: 0,
        });
    }
    let card = if on_device < part.start {
        on_device
    } else {
        part.start
    };
    let Some(gather_bytes) = rows.checked_mul(part.row_bytes) else {
        return None;
    };
    Some(GatherPlacement {
        card,
        host: arena - card,
        part_in_host: true,
        gather_bytes,
    })
}

/// **What a diagnostic budget leaves**: the budget less what the engine allocated since `started`
/// was read, and never more than the device has `now`.
///
/// `tenta-placement`'s budget baseline answers this for the weight fit and the pool fit; it is here
/// so the prediction a host makes before the load ([`WeightsSplit::predicted`]) is the same
/// arithmetic and not a copy of it (the NVMe tier's slice N1).
#[must_use]
pub const fn budgeted_available(started: u64, now: u64, budget: u64) -> u64 {
    let taken = started.saturating_sub(now);
    let left = budget.saturating_sub(taken);
    if now < left { now } else { left }
}

/// **What a host keeps of the system's available memory out of the host tier** (the NVMe tier's
/// slice N1; disposition decision 4): two gibibytes.
///
/// The host tier is pinned memory: the driver's GTT pages are neither reclaimable nor swappable, so
/// what the tier may promise has to leave the rest of the system room to run without swapping. What
/// has to stay outside it is what the serving process allocates beside the tier after the reading —
/// its heap, the manifest and the load's buffers, measured at a peak of 309 MB (`bielik-7b`) to
/// 446 MB (`qwen38-27b`) for one model and 548 MB for two 27B models in one server — and room for
/// the rest of the system to grow. Two gibibytes is about four times the largest of those peaks;
/// the kernel's own low watermark is already out of `MemAvailable`.
///
/// **What the reserve is not derived from**: the drop of `MemAvailable` across a load. On this
/// shared machine it moved by several gigabytes either way between two readings, with other work
/// running and with the driver still holding the previous run's GTT pages, so no per-byte cost of
/// pinning could be read off it (`evidence/TF-P02-068/n1-host-tier-2026-09-26.md`). It is a host
/// rule, a number a host subtracts, and it gates nothing (ADR-0030).
pub const HOST_RESERVE: u64 = 2 << 30;

/// **The host tier a server may divide**: the smaller of what the backend reports its host tier has
/// free and what the operating system has available less [`HOST_RESERVE`] (the NVMe tier's slice
/// N1; disposition decision 4).
///
/// The backend's figure is the driver's (on AMD, the GTT: total less used), which is a bounded
/// share of system memory set when the driver loads — half of it on this machine, whatever is free
/// — and sees nothing else the system is doing. A tier bounded by it alone could promise pinned
/// memory the system does not have and push every other process to swap. The operating system's
/// figure (`MemAvailable`) is read on the host, is descriptive, and never gates (ADR-0030); where
/// it could not be read the tier is the backend's figure alone, which is what it was before this
/// slice, and the operator's line says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostTier {
    reported_free: u64,
    system_available: Option<u64>,
}

impl HostTier {
    /// **The tier, from the backend's reported free bytes and the system's available bytes.**
    #[must_use]
    pub const fn new(reported_free: u64, system_available: Option<u64>) -> Self {
        Self {
            reported_free,
            system_available,
        }
    }

    /// **The bytes the tier can hold**: the smaller of the two figures, the system's less the
    /// reserve.
    #[must_use]
    pub const fn usable(self) -> u64 {
        match self.system_available {
            Some(available) => {
                let system = available.saturating_sub(HOST_RESERVE);
                if system < self.reported_free {
                    system
                } else {
                    self.reported_free
                }
            }
            None => self.reported_free,
        }
    }

    /// What the backend reported its host tier has free.
    #[must_use]
    pub const fn reported_free(self) -> u64 {
        self.reported_free
    }

    /// What the operating system said is available, when it could be read.
    #[must_use]
    pub const fn system_available(self) -> Option<u64> {
        self.system_available
    }

    /// What the tier keeps of the system's available memory: [`HOST_RESERVE`].
    #[must_use]
    pub const fn reserve(self) -> u64 {
        HOST_RESERVE
    }

    /// **The tier's terms, as a clause a refusal can carry.**
    fn parts(self) -> String {
        match self.system_available {
            Some(available) => format!(
                "the smaller of the {} bytes the backend reports its host tier has free and the \
                 {available} bytes the system has available less a reserve of {HOST_RESERVE}",
                self.reported_free
            ),
            // (no system reading beside it: a device whose memory is the host's own has no host tier, its backend
            // reporting 0, and a system that offers no `MemAvailable` is not read; the review of 4b2c4eba2: "could
            // not be read" was false on macOS, whose reading the RAM line takes)
            None => format!(
                "the {} bytes the backend reports its host tier has free (a device whose memory is the host's \
                 own has no host tier beside it)",
                self.reported_free
            ),
        }
    }
}

/// **Where one model's weights will be once the backend's weight fit has run: how many bytes on the
/// device and how many in host memory — predicted before the load** (the NVMe tier's slice N1).
///
/// The division of the host tier subtracted each model's whole weight arena, which is right only
/// while every weight not on the device is in host memory *and* every weight is not on the device:
/// two 27B models, most of whose weights are on the card, were handed no host allowance at all. The
/// prediction is the fit itself — [`budgeted_available`] and [`weights_on_device`], the two
/// functions `tenta-placement`'s decision calls — over the figures the backend reported before the
/// load (its working set, what a pool block costs, the granule and the headroom), so it is not a
/// second copy of the backend's arithmetic.
///
/// **Exact where a budget binds the fit, and a bound where the device does.** Under a budget the
/// fit divides the budget less what the engine charged for its working set, which the backend
/// reports to the byte (ADR-0039). With no budget it divides the device's free bytes once the
/// working set is open, and a host knows that figure only to within the working set's rounding: the
/// caller hands in the device's free bytes less the most the working set could be charged, so the
/// device is predicted to hold at most what it will, and the host memory at least what it will be
/// given.
///
/// **On a server of several models, why the budget still binds** (round 2 of the review). Every
/// split is predicted from the device's free bytes read before any model is loaded, while model
/// `k` is fitted after models `1..k` already hold theirs. The budget term still decides: the
/// shares add up to at most the device's free bytes, each earlier model's fits leave its reported
/// headroom unspent, and that headroom (512 MiB on AMD) is more than the one allocation a budget
/// does not charge, the dispatch runner (38 MiB). So when model `k`'s weights are placed, the
/// device still has at least its share less its working set's charge. The argument rests on the
/// headroom exceeding the runner, and every server of two models measured in slice N1 bore it
/// out to the byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightsSplit {
    arena: u64,
    on_device: u64,
    card: u64,
    card_now: u64,
    budgeted: bool,
    working_set: u64,
    available: u64,
    headroom: u64,
    cache: u64,
    carved: u64,
}

impl WeightsSplit {
    /// **The split the weight fit will make**, for the weight ask `ask` and the pool ask `pool` (a
    /// budget is `KvPoolSize::FitBudget`), of an arena of `arena` bytes, on a device that has
    /// `card_now` bytes free once the working set is open and that charges a budget `working_set`
    /// for it, at the device's `granule` and `headroom`, leaving `cache` for the smallest cache a
    /// server answers in.
    // **Eight parameters, flat**, for the reason `arena_now`'s are: they are the fit's own inputs,
    // and each is read off a report by the one door that builds a split.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn predicted(
        ask: WeightsOnCard,
        pool: KvPoolSize,
        arena: u64,
        card_now: u64,
        working_set: u64,
        granule: NonZeroU64,
        headroom: u64,
        cache: u64,
    ) -> Self {
        let (card, budgeted, available) = match pool {
            KvPoolSize::FitBudget(budget) => (
                budget,
                true,
                budgeted_available(card_now.saturating_add(working_set), card_now, budget),
            ),
            KvPoolSize::FitDevice | KvPoolSize::Whole | KvPoolSize::Positions(_) => {
                (card_now, false, card_now)
            }
        };
        Self {
            arena,
            on_device: weights_on_device(ask, arena, available, granule, headroom, cache),
            card,
            card_now,
            budgeted,
            working_set,
            available,
            headroom,
            cache,
            carved: 0,
        }
    }

    /// **The same split on a device with one memory, less `bytes` of it** (the ADR-0040 amendment
    /// of 2026-10-06, point 2): on unified memory the streaming window and the bytes that never
    /// stream are charged against the one memory the resident weights are placed in, so the
    /// device's part shrinks by them and the weights past it go to disk. `None` when the device's
    /// part is not larger than `bytes`: that memory cannot hold the window and the tail beside one
    /// resident byte.
    #[must_use]
    pub const fn carved(self, bytes: u64) -> Option<Self> {
        if self.on_device <= bytes {
            return None;
        }
        Some(Self {
            on_device: self.on_device - bytes,
            carved: self.carved.saturating_add(bytes),
            ..self
        })
    }

    /// The bytes of the arena the device's own memory will hold.
    #[must_use]
    pub const fn on_device(self) -> u64 {
        self.on_device
    }

    /// **The bytes of the arena host memory will hold**: the rest.
    #[must_use]
    pub const fn in_host(self) -> u64 {
        self.arena.saturating_sub(self.on_device)
    }

    /// The weight arena the split divides.
    #[must_use]
    pub const fn arena(self) -> u64 {
        self.arena
    }

    /// **The split's terms, as a clause a refusal can carry.**
    ///
    /// **Each clause states the figure that decided**: a budget less the working set's charge when
    /// the budget binds, and otherwise the card's free bytes once the working set is open — which a
    /// host knows only as a lower bound (the working set's rounding), so it says "at least" and the
    /// weights in host memory are "at most" what it names (the review of slice N1).
    fn parts(self) -> String {
        let card = if self.budget_binds() {
            format!(
                "a card budget of {} bytes, less {} the engine is charged for its working set, \
                 leaves {} for the weights and the cache",
                self.card, self.working_set, self.available
            )
        } else if self.budgeted {
            format!(
                "the card has at least {} bytes free once the engine's working set is open, which \
                 is less than a card budget of {} bytes leaves",
                self.card_now, self.card
            )
        } else {
            format!(
                "the card has at least {} bytes free once the engine's working set is open",
                self.card_now
            )
        };
        let carved = if self.carved == 0 {
            String::new()
        } else {
            format!(
                " and {} its one memory holds for the streaming window and the weights that never \
                 stream",
                self.carved
            )
        };
        format!(
            "its weight arena is {} bytes; {card}; less {} of headroom the driver keeps and {} for \
             the smallest cache a server answers in{carved}, the card keeps {}{} of the weights",
            self.arena,
            self.headroom,
            self.cache,
            if self.budget_binds() { "" } else { "at least " },
            self.on_device
        )
    }

    /// **How a refusal qualifies the host part**: exact where a budget binds the fit, and "up to"
    /// where the card's free bytes do, which a host knows only as a lower bound.
    const fn bound(self) -> &'static str {
        if self.budget_binds() { "" } else { "up to " }
    }

    /// **Whether a budget and not the card decided the fit**: the one test both clauses read.
    const fn budget_binds(self) -> bool {
        self.budgeted && self.available < self.card_now
    }
}

/// **The host memory a fitted key and value pool may spend when the operator names none** — the
/// default `--kv-in-host` (TF-P02-068 phase C item 2, slice D2).
///
/// The owner's requirement is that a model starts and serves its declared window on whatever
/// machine is there, like `llama.cpp`: a cache the device cannot hold goes to host memory rather
/// than narrowing the window. Both engines' pools already spend host memory through one decision
/// (`--kv-in-host`, slice D2 for the dense engine); what was missing is a default, because an
/// operator's number is not a machine fitting itself. The pool decision caps a pool at the whole
/// declared product and fills the device first (`tenta-placement`'s `pool_blocks_of`), so an
/// allowance is a *ceiling* on host spending, never a demand: on a device that holds the window it
/// moves nothing, and the lines of every run that fits are what they were.
///
/// **What the ceiling is.** The host tier's usable bytes (`host_free`: since the NVMe tier's slice
/// N1 a [`HostTier`]'s, the smaller of the backend's report and the system's available memory less
/// [`HOST_RESERVE`]), less what else this model puts there — the weights the fit will place in host
/// memory (`weights`: since slice N1 a [`WeightsSplit`]'s prediction, where it was the **whole**
/// arena, so a model whose weights stay on the device took its whole arena off the tier) and the
/// parked-prefix store's host allowance — and less the driver's headroom, the one reserve the
/// backend reports. Measured without that last term, `bielik-11b` over eight seats of 32 768
/// positions took 26.4 GB of a 33.2 GB host tier, every byte the other two terms left, which leaves
/// a second process on the same device no host tier at all; the headroom is the reserve the device
/// side keeps for the same reason, and the amount is a decision recorded with slice D2. A backend
/// with one tier reports no host memory, so its default is none.
///
/// A number a host hands the backend, as `--kv-in-host` is; it reaches no memory.
#[must_use]
pub const fn default_host_allowance(
    host_free: u64,
    weights: u64,
    parked_prefixes: u64,
    headroom: u64,
) -> u64 {
    host_free
        .saturating_sub(weights)
        .saturating_sub(parked_prefixes)
        .saturating_sub(headroom)
}

/// **The page a spill file is laid out in** (ADR-0040): every streamed unit starts on one, so a
/// unit is read back whole in reads the drive serves unbuffered. A unit of `n` bytes takes `n`
/// rounded up to it on disk.
pub const SPILL_PAGE: u64 = 4096;

/// **What a backend streams, and the ceilings it streams under** (ADR-0040): where the weight
/// arena's streaming units lie, the most of the host tier its weights may take (the streaming
/// window included), what the window costs and the most of the disk the spill file may take.
///
/// `unit_starts` holds one entry per layer, in order, and then the start of the tail — the output
/// head, the embedding and anything else past the last layer, which never streams: layer `i` is
/// `[unit_starts[i], unit_starts[i + 1])` and the tail is `[unit_starts[n], arena)`. The backend
/// reads the starts off its own plan; a host that predicts reads them nowhere and uses
/// [`weight_tiers`]' bound instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamingAsk {
    unit_starts: Vec<u64>,
    host_ceiling: u64,
    window: u64,
    disk_ceiling: u64,
}

impl StreamingAsk {
    /// **The ask**, or the refusal of unit starts that are not a partition of an arena's layers:
    /// none, not increasing, or a layer of no bytes.
    ///
    /// # Errors
    ///
    /// `InvalidInput` naming the first start out of order.
    pub fn new(
        unit_starts: Vec<u64>,
        host_ceiling: u64,
        window: u64,
        disk_ceiling: u64,
    ) -> io::Result<Self> {
        if unit_starts.len() < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a streaming ask names at least one layer and the tail after it",
            ));
        }
        for (index, pair) in unit_starts.windows(2).enumerate() {
            if let [start, next] = pair
                && next <= start
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "streaming unit {index} starts at {start} and the next at {next}: a layer \
                         is a nonempty run of the arena, in order"
                    ),
                ));
            }
        }
        Ok(Self {
            unit_starts,
            host_ceiling,
            window,
            disk_ceiling,
        })
    }

    /// The layers' starts and the tail's, as asked.
    #[must_use]
    pub fn unit_starts(&self) -> &[u64] {
        &self.unit_starts
    }

    /// The most of the host tier the weights may take, the window included.
    #[must_use]
    pub const fn host_ceiling(&self) -> u64 {
        self.host_ceiling
    }

    /// What the streaming window costs the host tier.
    #[must_use]
    pub const fn window(&self) -> u64 {
        self.window
    }

    /// The most of the disk the spill file may take.
    #[must_use]
    pub const fn disk_ceiling(&self) -> u64 {
        self.disk_ceiling
    }
}

/// **The three-tier decision's refusal** (ADR-0040): the sentence, naming every figure, carried
/// inside an `io::Error` so a backend that makes the decision inside a load can cross it as the
/// typed refusal it is — the model does not fit the tiers it was given — and not as a device fault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierRefusal(pub String);

impl std::fmt::Display for TierRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for TierRefusal {}

/// **Where a weight arena's bytes are, across the three tiers** (ADR-0040): the device's prefix, the
/// run of top layers the disk streams, and host memory for the rest — decided by [`weight_tiers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightTiers {
    card: u64,
    streamed_from: u64,
    streamed_to: u64,
    first_streamed: usize,
    host: u64,
    disk: u64,
    window: u64,
}

impl WeightTiers {
    /// Bytes at the start of the arena the device's own memory holds.
    #[must_use]
    pub const fn card(self) -> u64 {
        self.card
    }

    /// Where the streamed run of layers begins in the arena; the arena's end when nothing streams.
    #[must_use]
    pub const fn streamed_from(self) -> u64 {
        self.streamed_from
    }

    /// Where it ends: the start of the tail, which never streams; the arena's end when nothing
    /// streams.
    #[must_use]
    pub const fn streamed_to(self) -> u64 {
        self.streamed_to
    }

    /// The first streamed layer; the layer count when nothing streams.
    #[must_use]
    pub const fn first_streamed(self) -> usize {
        self.first_streamed
    }

    /// Bytes of the arena in host memory: what lies between the device's prefix and the streamed
    /// run, and the tail.
    #[must_use]
    pub const fn host(self) -> u64 {
        self.host
    }

    /// Bytes of the arena the disk streams.
    #[must_use]
    pub const fn streamed(self) -> u64 {
        self.streamed_to - self.streamed_from
    }

    /// What the spill file takes on disk: every streamed layer rounded up to [`SPILL_PAGE`].
    #[must_use]
    pub const fn disk(self) -> u64 {
        self.disk
    }

    /// What the streaming window costs the host tier; zero when nothing streams.
    #[must_use]
    pub const fn window(self) -> u64 {
        self.window
    }

    /// Whether anything streams.
    #[must_use]
    pub const fn streams(self) -> bool {
        self.streamed_to > self.streamed_from
    }
}

/// **The three-tier weight decision** (ADR-0040; the NVMe tier's slice N2): given the bytes the
/// weight fit keeps on the device (`on_device`, [`weights_on_device`]'s answer), where the rest of
/// an arena of `arena` bytes goes.
///
/// 1. **What fits the host ceiling stays where it always went.** When the arena less the device's
///    part fits `host_ceiling`, all of it is in host memory, no layer streams and no window is cut:
///    the placement every load before ABI 15 made.
/// 2. **Otherwise the disk streams a run of the top layers**, the shortest that leaves host memory
///    enough: the window comes off the ceiling first, the tail (head and embedding, which a step
///    reads whole or by row and never as a layer) always stays, and the layers between the
///    device's part and the run are in host memory. The device keeps at most the layers below the
///    run: its part never reaches into a streamed layer. The top layers go first because a step
///    runs the layers below them while the disk would be read for the next — slice N3's prefetch —
///    and one contiguous run costs one handoff per step rather than one per layer.
/// 3. **Refused, naming every figure**, when no run fits: the tail and the window alone are past
///    the ceiling, or the run the ceiling needs is past `disk_ceiling`, or there is no disk tier
///    (`disk_ceiling` zero) and the rest is past the ceiling.
///
/// # Errors
///
/// `InvalidInput`, with the sentence; `unit_starts` past the arena is refused too.
pub fn weight_tiers(arena: u64, on_device: u64, ask: &StreamingAsk) -> io::Result<WeightTiers> {
    let refuse =
        |message: String| io::Error::new(io::ErrorKind::InvalidInput, TierRefusal(message));
    let starts = ask.unit_starts();
    let layers = starts.len() - 1;
    let tail_start = *starts.last().unwrap_or(&arena);
    if tail_start > arena {
        return Err(refuse(format!(
            "the streaming units end at {tail_start}, past an arena of {arena} bytes"
        )));
    }
    let on_device = on_device.min(arena);
    let rest = arena - on_device;
    if rest <= ask.host_ceiling() {
        return Ok(WeightTiers {
            card: on_device,
            streamed_from: arena,
            streamed_to: arena,
            first_streamed: layers,
            host: rest,
            disk: 0,
            window: 0,
        });
    }
    if ask.disk_ceiling() == 0 {
        return Err(refuse(format!(
            "an arena of {arena} bytes, of which the device keeps {on_device}, leaves {rest} for \
             host memory, and the weights may take {} of it; no disk tier was given",
            ask.host_ceiling()
        )));
    }
    let tail = arena - tail_start;
    let Some(room) = ask.host_ceiling().checked_sub(ask.window()) else {
        return Err(refuse(format!(
            "the streaming window costs {} bytes of host memory and the weights may take {} of it",
            ask.window(),
            ask.host_ceiling()
        )));
    };
    // The longest run of layers kept off the disk: the host part grows with the first streamed
    // layer, so the first from the top that fits is the shortest run.
    let mut chosen = None;
    for first in (0..layers).rev() {
        let from = starts.get(first).copied().unwrap_or(tail_start);
        let card = on_device.min(from);
        let host = (from - card).saturating_add(tail);
        if host <= room {
            chosen = Some((first, from, card, host));
            break;
        }
    }
    let Some((first, from, card, host)) = chosen else {
        return Err(refuse(format!(
            "the output head and the embedding, {tail} bytes, never stream, and with the streaming \
             window of {} they are past the {} bytes of host memory the weights may take",
            ask.window(),
            ask.host_ceiling()
        )));
    };
    let disk =
        starts
            .get(first..)
            .unwrap_or_default()
            .windows(2)
            .fold(0_u64, |sum, pair| match pair {
                [start, next] => {
                    sum.saturating_add((next - start).div_ceil(SPILL_PAGE) * SPILL_PAGE)
                }
                _ => sum,
            });
    if disk > ask.disk_ceiling() {
        return Err(refuse(format!(
            "layers {first} to {} stream from disk, {disk} bytes of spill file, and the disk may \
             take {}",
            layers - 1,
            ask.disk_ceiling()
        )));
    }
    Ok(WeightTiers {
        card,
        streamed_from: from,
        streamed_to: tail_start,
        first_streamed: first,
        host,
        disk,
        window: ask.window(),
    })
}

/// **What a host can say of the disk part before the load, without the layers' starts**: at most
/// the arena less the device's part and the host ceiling's room for weights, plus one streaming unit
/// the run rounds up to and a page for each of `layers` units — so a disk the spill file could
/// need is never promised less than it takes (ADR-0040; the host's refusal before the load).
#[must_use]
pub const fn streamed_bound(
    arena: u64,
    on_device: u64,
    host_ceiling: u64,
    window: u64,
    unit_bytes: u64,
    layers: u64,
) -> u64 {
    let room = host_ceiling.saturating_sub(window);
    arena
        .saturating_sub(on_device)
        .saturating_sub(room)
        .saturating_add(unit_bytes)
        .saturating_add(layers.saturating_mul(SPILL_PAGE))
}

/// **The host's side of a disk tier for one model** (ADR-0040): the host ceiling its weights are
/// set, the disk the spill file may take, the bound the host holds that disk to, and what is left
/// of the model's host room for its pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskTier {
    host_ceiling: u64,
    disk_free: u64,
    streamed_bound: u64,
    pool: u64,
}

impl DiskTier {
    /// The most of the host tier the weights may take, the streaming window included.
    #[must_use]
    pub const fn host_ceiling(self) -> u64 {
        self.host_ceiling
    }

    /// The disk the spill file may take: the spill directory's free bytes.
    #[must_use]
    pub const fn disk_free(self) -> u64 {
        self.disk_free
    }

    /// At most what the disk streams ([`streamed_bound`]).
    #[must_use]
    pub const fn streamed_bound(self) -> u64 {
        self.streamed_bound
    }

    /// The host memory the model's pool is handed beside the weights.
    #[must_use]
    pub const fn pool(self) -> u64 {
        self.pool
    }
}

/// **Whether one model streams from disk, and under what ceilings** (ADR-0040) — decided before
/// the load, or refused naming every figure.
///
/// `room` is the host memory the model may take whatever else it holds: its host budget, or the
/// host tier less the driver's headroom, in either case less its prefix store. **The disk is the
/// last tier, not a cheaper one**: a model whose predicted host weights fit `room` streams nothing
/// and is placed exactly as before (`Ok(None)`), so every load that fitted card and host memory is
/// unchanged. Past that, and only with a spill directory whose free bytes are `disk_free`, the pool
/// keeps `pool` bytes of the room — the host part of its declared window, since the weights can go
/// to disk and the cache cannot — the weights are given the rest as their ceiling, the streaming
/// window inside it, and the disk is held to [`streamed_bound`] of what that leaves.
///
/// **What must stay in host memory is the backend's to say** (ADR-0040, ABI 15): the streaming
/// window (`window`) and the bytes of the arena that never stream (`resident`, the output head and
/// the embedding on the AMD backend), both answered by group 19 before the load. A ceiling below
/// their sum is refused here, with every figure, where the backend would otherwise refuse the same
/// ceiling inside the load: [`weight_tiers`] finds no run of layers that leaves the host part at
/// most the ceiling less the window exactly when the tail alone is past it, since a run can reach
/// down to the device's part.
///
/// **The window may stand beside the room** (`beside`, the owner's three tiers, D1 of 2026-11-22): the
/// streaming window is the NVMe tier's transport, not a host tier, so a host that places it outside
/// the room passes its bytes here and the weights' ceiling grows by them (the window stays inside
/// the ceiling the backend is told, as its staging reads it); zero keeps the window inside the room.
///
/// Disk space is read only after the resident floor admits the model. With no spill directory
/// (`disk_free` returns `None`) the answer is `Ok(None)`, and the host's division refuses the model
/// as it did before the disk was a tier.
///
/// # Errors
///
/// `InvalidInput` when the pool's share leaves the weights no more than their window and their
/// resident bytes, or when the disk the run may need is past `disk_free`.
#[allow(clippy::too_many_arguments)]
pub fn disk_tier(
    name: &str,
    split: WeightsSplit,
    room: u64,
    pool: u64,
    window: u64,
    resident: u64,
    unit_bytes: u64,
    layers: u64,
    beside: u64,
    disk_free: impl FnOnce() -> io::Result<Option<u64>>,
) -> io::Result<Option<DiskTier>> {
    let weights = split.in_host();
    if weights <= room {
        return Ok(None);
    }
    let refuse = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    let pool = pool.min(room);
    let host_ceiling = (room - pool).saturating_add(beside);
    let needed = window.saturating_add(resident);
    if host_ceiling <= window || host_ceiling < needed {
        // With nothing resident the weights need a byte past the window; otherwise the window and
        // the resident bytes together.
        let least = if resident == 0 {
            format!("more than {window}")
        } else {
            format!("at least {needed}")
        };
        return Err(refuse(format!(
            "model `{name}` does not fit card, host memory and disk together: {}, which leaves \
             {}{weights} bytes of weights for host memory, and the model may take {room} of it: \
             its pool keeps {pool} for its declared window, which leaves the weights \
             {host_ceiling}; streaming them from disk needs a window of {window} in host memory, \
             and {resident} bytes of them — the output head and the embedding — never stream and \
             stay there, so the weights need {least}. Nothing was loaded. Raise its host budget, \
             or narrow the window it declares",
            split.parts(),
            split.bound(),
        )));
    }
    let Some(disk_free) = disk_free()? else {
        return Ok(None);
    };
    let bound = streamed_bound(
        split.arena(),
        split.on_device(),
        host_ceiling,
        window,
        unit_bytes,
        layers,
    );
    if bound > disk_free {
        return Err(refuse(format!(
            "model `{name}` does not fit card, host memory and disk together: {}, which leaves \
             {}{weights} bytes of weights for host memory; the weights may take {host_ceiling} of \
             it, the streaming window of {window} included, so up to {bound} bytes stream from \
             disk, and the spill directory has {disk_free} free. Nothing was loaded. Free disk, \
             name another spill directory, or raise the card or host budget",
            split.parts(),
            split.bound(),
        )));
    }
    Ok(Some(DiskTier {
        host_ceiling,
        disk_free,
        streamed_bound: bound,
        pool,
    }))
}

/// **The least a budget can be for one model, and what it is made of** (ADR-0039; the disposition of
/// 2026-09-24, point 2).
///
/// A budget is a smaller device, and the engine fits itself to the device it is given: weights past
/// the budget fall to the host tier. What cannot fall is the rest — the working set the engine opens,
/// the headroom the driver keeps, and the smallest cache a server can answer in — so a budget below
/// their sum is refused before anything is loaded, naming the budget and the floor; a budget at or
/// above it serves, with whatever window the cache it leaves holds.
///
/// **One more term, for a stated reason.** Weights an operator keeps on the device whatever the
/// budget (`--weights-on-card`) cannot fall to the host tier, so they are part of the floor; under
/// the fit, both engines' weights fall (the dense engine's since TF-P02-068 phase C item 2). A model
/// whose weights do fall needs no term for the seam through its arena: the weight fit places the
/// device's piece in whole granules (`tenta-placement`'s `bytes_of`), so the driver charges it
/// exactly what the fit left, and the cache keeps its room.
///
/// **The working set is what a budget is charged for it**, not the whole the ledger shows: the part
/// of it an engine opens before it reads the device for a budget's baseline was never charged to a
/// budget, and a floor that counted it would refuse budgets that serve — `bielik-7b` at
/// `--vram-budget 5GiB`, which `.campaign/narrowed-window.sh` runs, among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetFloor {
    working_set: u64,
    headroom: u64,
    cache: u64,
    weights: u64,
}

impl BudgetFloor {
    /// **The floor of a model whose weights may fall to the host tier**: what a budget is charged
    /// for its working set, the driver's headroom, and the smallest cache a server answers in.
    #[must_use]
    pub const fn spilling(working_set: u64, headroom: u64, cache: u64) -> Self {
        Self {
            working_set,
            headroom,
            cache,
            weights: 0,
        }
    }

    /// **The floor of a model whose weights stay on the device whole**: the same three, and the
    /// weights as the driver charges them.
    #[must_use]
    pub const fn resident(working_set: u64, headroom: u64, cache: u64, weights: u64) -> Self {
        Self {
            working_set,
            headroom,
            cache,
            weights,
        }
    }

    /// The floor, in bytes: every term, added without wrapping.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.working_set
            .saturating_add(self.headroom)
            .saturating_add(self.cache)
            .saturating_add(self.weights)
    }

    /// **The floor with a cache of at least `cache` bytes** (a drafter's room beside a lone prompt the pool must still
    /// hold, the coordinator's prefill-first rule of 2026-12-11): the larger of its own smallest cache and `cache`.
    #[must_use]
    pub const fn with_cache_at_least(self, cache: u64) -> Self {
        Self {
            cache: if cache > self.cache {
                cache
            } else {
                self.cache
            },
            ..self
        }
    }

    /// **The floor's terms, as a clause a refusal can carry.**
    fn parts(self) -> String {
        let mut parts = format!(
            "{} for the working set the engine opens, {} of headroom the driver keeps and {} for \
             the smallest cache a server answers in",
            self.working_set, self.headroom, self.cache
        );
        if self.weights > 0 {
            parts.push_str(&format!(
                ", and {} for weights that stay on the device",
                self.weights
            ));
        }
        parts
    }

    /// **A budget at or above this floor, or the refusal that names both numbers.** `flag` is how
    /// the operator wrote the budget — `--vram-budget`, or a model's `@` — and leads the sentence.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `budget` is below [`Self::bytes`].
    pub fn admit(self, budget: u64, flag: &str) -> io::Result<()> {
        let floor = self.bytes();
        if budget >= floor {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{flag} gives this model {budget} bytes, and the least it can be served in is \
                 {floor}: {}. Weights past a budget fall to the host tier; these do not. Raise the \
                 budget to at least {floor} bytes",
                self.parts()
            ),
        ))
    }
}

/// **What one model of a multi-model server asks of the card**, before anything is on it
/// (ADR-0034 Stage 3, S7).
///
/// The weights are the resident arena the model's own manifest describes, and the floor is that
/// arena plus the smallest key-and-value cache this server could answer with: one prefill chunk per
/// seat. Both are exact and both are known before the first model is sealed, which is what lets the
/// card be divided rather than raced for.
///
/// Its fields are private, so a demand is built by [`Self::new`], which is where "one prefill chunk
/// per seat" is computed — the rule, not a number the caller works out beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDemand {
    name: String,
    /// The budget the operator wrote after `@`, or nothing.
    budget: Option<u64>,
    /// The bytes this model's weights occupy on the card.
    weights: u64,
    /// The bytes of the smallest cache this model can answer one request in, across its seats.
    minimum_cache: u64,
    /// **The least a written budget can be** (ADR-0039): what the backend reported this model's
    /// engine needs on the device whatever its weights do.
    budget_floor: BudgetFloor,
}

impl ModelDemand {
    /// **One model's demand**: its name, the budget written after `@` if any, the bytes of its
    /// resident weight arena, and — from what one key-and-value position of it costs — the smallest
    /// cache it can answer in: one prefill chunk of positions for each of its seats. `budget_floor`
    /// is what a written budget is held to, from the figures the backend reported (ADR-0039).
    #[must_use]
    pub const fn new(
        name: String,
        budget: Option<u64>,
        weights: u64,
        kv_bytes_per_position: u64,
        shape: WindowShape,
        seats: usize,
        budget_floor: BudgetFloor,
    ) -> Self {
        Self {
            name,
            budget,
            weights,
            minimum_cache: kv_bytes_per_position
                .saturating_mul(shape.prefill_chunk() as u64)
                .saturating_mul(seats as u64),
            budget_floor,
        }
    }

    /// **What a model with no budget is given before anything is shared out**: its weights and a
    /// minimal cache, which is the owner's rule word for word.
    const fn floor(&self) -> u64 {
        self.weights.saturating_add(self.minimum_cache)
    }

    /// **The least a written budget can be**, which is *not* [`Self::floor`].
    ///
    /// A budget is a smaller card, and the engine fits itself to the card it is given: weights past
    /// the budget go to the host tier, which is what `--vram-budget 4GiB` on `qwen38-27b` does and
    /// what TF-P02-068 is the witness for. So a written budget is refused only when it cannot hold
    /// what does not spill: the working set, the headroom and the smallest cache a server answers
    /// in — the model's [`BudgetFloor`], since slice S5. It was the cache alone until then, one
    /// chunk a seat counted in half precision over every layer, and the working set the backend
    /// then cut out of the same budget was counted nowhere: `@8GiB` on `qwen38-27b` passed this
    /// check and refused later, by the window rule.
    const fn written_minimum(&self) -> u64 {
        self.budget_floor.bytes()
    }
}

/// **The owner's rule for dividing one card between several models**, exactly as it was decided
/// (Stage 3 disposition, Q6; `abi-real-execution-stage3-disposition-2026-09-22.md`):
///
/// > An explicit budget per model: `--model NAME=PATH@BUDGET`. A model given no budget gets its
/// > weights and a minimal KV cache first, and the remaining free memory is split equally among the
/// > models without a budget. A model that does not fit is refused by name at startup; nothing
/// > already resident is disturbed.
///
/// So, in order: every written budget is taken as written; every model without one is given its
/// floor; what is left of `free` after all of that is divided into equal parts, one per model
/// without a budget, and each of them is given its floor plus one part. Nothing is rounded up and
/// nothing is borrowed from a model that wrote a budget.
///
/// **A written budget is a smaller card and not a smaller model.** It is not held to
/// [`ModelDemand`]'s floor: weights past it go to the host tier exactly as they do under
/// `--vram-budget`, which is the behaviour TF-P02-068 pins and the reason `qwen38-27b` starts on a
/// four-gigabyte card at all. It is held to the cache one prefill chunk per seat needs, because that
/// does not spill unless an operator says so.
///
/// **Three refusals, each naming one model**, and all three happen before any model is sealed, so a
/// refusal here disturbs nothing on the card:
///
/// 1. A written budget below that model's [`BudgetFloor`] — the working set, the headroom and the
///    smallest cache a server answers in, which do not fall to the host tier — naming the budget,
///    the floor and its parts.
/// 2. The claims together are more than the card has free. The model named is the first one whose
///    claim crosses what is left, walking the command line in order, because that is the one an
///    operator can shorten or remove.
/// 3. A total that does not fit in a `u64`, which is a budget written as a number this host cannot
///    add.
///
/// A pure function of the card's free memory and four numbers per model, so every branch of it is
/// witnessed without a card.
///
/// # Errors
///
/// `InvalidInput` for each of the three refusals above, naming the model.
pub fn divided_budgets(free: u64, demands: &[ModelDemand]) -> io::Result<Vec<u64>> {
    let refuse = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    let mut claimed = 0_u64;
    for demand in demands {
        if let Some(budget) = demand.budget
            && budget < demand.written_minimum()
        {
            return Err(refuse(format!(
                "model `{}` was given a budget of {budget} bytes and needs at least {}: {}; its \
                     weights ({}) may fall to the host tier under a budget, the rest may not. Raise \
                     its budget or leave it out",
                demand.name,
                demand.written_minimum(),
                demand.budget_floor.parts(),
                demand.weights
            )));
        }
        let claim = demand.budget.unwrap_or_else(|| demand.floor());
        claimed = claimed.checked_add(claim).ok_or_else(|| {
            refuse(format!(
                "the budgets up to model `{}` add to more than this host can count",
                demand.name
            ))
        })?;
        if claimed > free {
            return Err(refuse(format!(
                "model `{}` does not fit: it asks for {claim} bytes of the card, the models before \
                 it have taken {}, and the card has {free} free. Nothing was loaded",
                demand.name,
                claimed.saturating_sub(claim)
            )));
        }
    }
    Ok(card_shares(free, demands))
}

/// **The budgets the owner's rule hands each model, without its refusals**: every written budget as
/// written, and every other model its floor and an equal part of what the claims leave of `free`.
///
/// The arithmetic [`divided_budgets`] ends in, once it has refused what it refuses, and on its own
/// for one reason (the NVMe tier's slice N1): a several-model server predicts where each model's
/// weights will be before it divides the host tier, a model with no written budget is fitted to the
/// budget this rule hands it, and the refusals of that rule read each written budget's floor, which
/// counts the model's host allowance. The budgets themselves read no floor, so they are taken here
/// first and the refusals are made once the allowances are known. Nothing is refused and nothing
/// wraps: claims past `free` leave every part zero, and [`divided_budgets`] refuses that case.
#[must_use]
pub fn card_shares(free: u64, demands: &[ModelDemand]) -> Vec<u64> {
    let claimed = demands.iter().fold(0_u64, |claimed, demand| {
        claimed.saturating_add(demand.budget.unwrap_or_else(|| demand.floor()))
    });
    let unbudgeted = demands
        .iter()
        .filter(|demand| demand.budget.is_none())
        .count();
    let share = equal_share(free, claimed, unbudgeted);
    demands
        .iter()
        .map(|demand| match demand.budget {
            Some(budget) => budget,
            None => demand.floor().saturating_add(share),
        })
        .collect()
}

/// **The owner's split of what is left, once the claims are taken**: `free` less `claimed`, in
/// `parts` equal parts rounded down, and nothing when no part is asked for.
///
/// The last clause of the owner's rule ("the remaining free memory is split equally among the
/// models without a budget"), written once for both tiers a server divides: the device in
/// [`divided_budgets`] and the host tier in [`divided_host_allowances`].
const fn equal_share(free: u64, claimed: u64, parts: usize) -> u64 {
    if parts == 0 {
        return 0;
    }
    free.saturating_sub(claimed) / parts as u64
}

/// **What one model of a server asks of the host tier**, before anything is loaded (TF-P02-068
/// phase C item 2, the slice after D2; the NVMe tier's slice N1).
///
/// Its name, for a refusal; the allowance the operator declared for its pool, if any (`--kv-in-host
/// NAME=SIZE`, or the server-wide `--kv-in-host SIZE`); the host budget the operator gave it, if
/// any (`--host-budget`, or `@CARD,HOST`), which caps its weights, its prefix store and its cache
/// in host memory together; where the weight fit will put its weights ([`WeightsSplit`]); and the
/// parked-prefix store's host room. The weights it takes off the tier are the ones the split puts
/// in host memory — until slice N1 they were its whole arena, which handed two 27B models that keep
/// most of their weights on the card no host allowance at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDemand {
    /// The model's name, for a refusal.
    name: String,
    /// The host allowance the operator declared for this model's pool, or nothing.
    declared: Option<u64>,
    /// The host bytes the operator let this model spend, weights, prefix store and cache together,
    /// or nothing.
    budget: Option<u64>,
    /// Where the weight fit will put this model's weights.
    weights: WeightsSplit,
    /// The host bytes this model's parked-prefix store may hold.
    parked_prefixes: u64,
}

impl HostDemand {
    /// **One model's demand on the host tier**: its name, its declared allowance and host budget if
    /// any, where its weights will be, and its prefix store's host room.
    #[must_use]
    pub const fn new(
        name: String,
        declared: Option<u64>,
        budget: Option<u64>,
        weights: WeightsSplit,
        parked_prefixes: u64,
    ) -> Self {
        Self {
            name,
            declared,
            budget,
            weights,
            parked_prefixes,
        }
    }
}

/// **The disk's place in a refusal** (ADR-0040): a sentence that named card and host memory and
/// left the disk out would let an operator think it had been tried. The disk is a tier for one
/// model whose backend streams weights; this division is reached past that — a server of several
/// models, a backend without weight streaming, or no spill directory — and says so.
const NO_DISK_TIER: &str = "The disk holds none of them: weights stream from disk only for one model whose \
                            backend reports a streaming window for it, and none was reported here (a \
                            model several share a device with never streams; ADR-0040). Nothing was \
                            loaded";

/// **The prefix store's place in a host-budget refusal**: named when it holds anything, since a
/// host budget caps what the model keeps in host memory, and a store is host memory (the review of
/// slice N1: a budget that left the store out let a model hold its store beside a pool the budget
/// was already spent on).
fn store_clause(parked_prefixes: u64) -> String {
    if parked_prefixes == 0 {
        String::new()
    } else {
        format!(" and its prefix store may hold {parked_prefixes}")
    }
}

/// **The owner's rule for dividing one card, applied to the host tier**: the host allowance each
/// model of one server hands its fitted pool, in the order the demands were given — or, before any
/// of them is loaded, the refusal of a model whose weights card and host memory cannot hold.
///
/// Read against [`divided_budgets`] clause by clause:
///
/// 1. **What each model needs of the tier whatever else happens comes off first** — the weights the
///    fit puts in host memory ([`WeightsSplit::in_host`]; the whole arena until the NVMe tier's
///    slice N1) and its prefix store's host room, as [`default_host_allowance`] takes them off for
///    one model — and the driver's headroom comes off **once**, because it is the tier's reserve
///    and not a model's. The tier is a [`HostTier`]'s usable bytes.
/// 2. **A declared allowance is taken as written**, as a written budget is: the operator's figure,
///    which for one model is a ceiling the pool may spend and is not held to the tier (a pool
///    declared past what the host has fails where that model's pool is allocated, as it always
///    did), so here too it is not refused, and it comes off what is left.
/// 3. **What is left is split equally among the models that declared none**, rounded down, one
///    part each ([`equal_share`], the same arithmetic the card's split ends in).
/// 4. **A host budget is a smaller host** (slice N1), as a card budget is a smaller card: it caps
///    what the model keeps in host memory — its weights, its prefix store and its pool together —
///    so a model with one is handed the smaller of its share and what its budget leaves once its
///    weights and its store are in, and a declared allowance must fit what its budget leaves.
///
/// So, with no allowance declared, the allowances add up to at most the tier's usable bytes less
/// every model's host-resident weights and store and the headroom — within the host tier — and **a
/// server of one model is handed exactly [`default_host_allowance`]**, which is what keeps a
/// one-model server's lines what they were. With declared figures past what the tier has left,
/// every other model's share is zero: a card-only pool, as `--kv-in-host 0` asks for.
///
/// **What is refused, before anything is loaded, naming every figure** (slice N1; the card's "no
/// silent truncation"): weights and prefix store past the model's host budget; a declared
/// allowance past what its host budget leaves; and weights past the tier, walking the models in
/// order, because the model named is the first one whose weights cross what is left. A model
/// refused here would otherwise have loaded and failed where its arena's host piece was allocated.
///
/// # Errors
///
/// `InvalidInput` for each of the three refusals above, naming the model.
pub fn divided_host_allowances(
    tier: HostTier,
    headroom: u64,
    demands: &[HostDemand],
) -> io::Result<Vec<u64>> {
    let refuse = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    let usable = tier.usable();
    let room = usable.saturating_sub(headroom);
    let mut spilled = 0_u64;
    for demand in demands {
        let weights = demand.weights.in_host();
        if let Some(budget) = demand.budget {
            // **What the budget leaves the pool once weights and store are in**, or the refusal
            // when they pass it — checked, so figures near sixty-four bits refuse rather than wrap
            // (round 2 of the review).
            let Some(after_weights) = budget.checked_sub(weights) else {
                return Err(refuse(format!(
                    "model `{}` does not fit card and host memory together: {}, which leaves \
                     {}{weights} bytes of weights for host memory, and its host budget is \
                     {budget}. {NO_DISK_TIER}. Raise its card budget or its host budget",
                    demand.name,
                    demand.weights.parts(),
                    demand.weights.bound(),
                )));
            };
            let Some(left) = after_weights.checked_sub(demand.parked_prefixes) else {
                return Err(refuse(format!(
                    "model `{}` keeps {weights} bytes of weights in host memory and its prefix \
                     store may hold {}, which is past its host budget of {budget}. Nothing was \
                     loaded. Lower --swap-ram, --prefix-cache-ram or --prefix-snapshot-ram, or \
                     raise its host budget",
                    demand.name, demand.parked_prefixes,
                )));
            };
            if let Some(declared) = demand.declared
                && declared > left
            {
                return Err(refuse(format!(
                    "model `{}` was given {declared} bytes of host memory for its key and \
                         value pool and a host budget of {budget}, of which its weights take \
                         {weights}{}: the pool can have at most {left}. Lower the one or raise \
                         the other",
                    demand.name,
                    store_clause(demand.parked_prefixes),
                )));
            }
        }
        let before = spilled;
        spilled = spilled.saturating_add(weights);
        if spilled > room {
            return Err(refuse(format!(
                "model `{}` does not fit card and host memory together: {}, which leaves {}{weights} \
                 bytes of weights for host memory; the models before it put {before} there, and \
                 the host tier holds {room}: {}, less {headroom} of headroom the driver keeps. \
                 {NO_DISK_TIER}. Raise its card budget, or free host memory",
                demand.name,
                demand.weights.parts(),
                demand.weights.bound(),
                tier.parts()
            )));
        }
    }
    let parked = demands.iter().fold(0_u64, |sum, demand| {
        sum.saturating_add(demand.parked_prefixes)
    });
    let left = default_host_allowance(usable, spilled, parked, headroom);
    let declared = demands.iter().fold(0_u64, |sum, demand| {
        sum.saturating_add(demand.declared.unwrap_or(0))
    });
    let undeclared = demands
        .iter()
        .filter(|demand| demand.declared.is_none())
        .count();
    let share = equal_share(left, declared, undeclared);
    Ok(demands
        .iter()
        .map(|demand| match (demand.declared, demand.budget) {
            (Some(declared), _) => declared,
            (None, None) => share,
            (None, Some(budget)) => {
                let left = budget
                    .saturating_sub(demand.weights.in_host())
                    .saturating_sub(demand.parked_prefixes);
                if share < left { share } else { left }
            }
        })
        .collect())
}

/// **What a device's own report says left it while a host held bytes on it** (TF-P02-068 phase C,
/// slice S6): the figures of a `tenta placement` line for a device on which no model is placed.
///
/// A host that cannot load a model on a device — `tenta-backend-cpu` runs none (phase D) — can
/// still place bytes on it through the memory group and read the device's placement report before
/// and while it holds them. The ledger line's rule applies unchanged: **the parts a host names fit
/// inside what the device counted.** On a loaded model the named parts are the weights and the
/// cache an engine placed and the whole is the ledger; here the named part is the allocation the
/// host holds, charged at the device's granule, and the whole is the drop of the device's own free
/// figure across every tier it reports. A device whose report ignores what is placed on it says
/// nothing dropped, and [`Self::consistent`] answers `false`; nothing about which backend it is
/// enters the rule.
///
/// Its fields are private and its one constructor refuses a probe that held nothing — a named part
/// of zero fits inside anything, and a line that said `consistent=true` because nothing was placed
/// would be saying it about nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceProbe {
    before: u64,
    now: u64,
    charged: u64,
}

impl DeviceProbe {
    /// **The probe of one held allocation**: the device's free bytes (every tier) before and while
    /// `held` bytes were held, and the device's allocation granule.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when nothing was held, and `InvalidData` for a zero granule or a charge past
    /// sixty-four bits.
    pub fn of(before: u64, now: u64, held: u64, granule: u64) -> io::Result<Self> {
        if held == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a probe that held nothing names no part to fit inside what the device counted",
            ));
        }
        let granule = NonZeroU64::new(granule).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "a device with no allocation granule",
            )
        })?;
        let charged = held
            .checked_next_multiple_of(granule.get())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "a held allocation past sixty-four bits",
                )
            })?;
        Ok(Self {
            before,
            now,
            charged,
        })
    }

    /// The device's free bytes, every tier, before the host held anything.
    #[must_use]
    pub const fn card_before(&self) -> u64 {
        self.before
    }

    /// The device's free bytes, every tier, while the host held its allocation.
    #[must_use]
    pub const fn card_now(&self) -> u64 {
        self.now
    }

    /// **What the host placed**: the allocation it held, as the device's granule charges it.
    #[must_use]
    pub const fn on_card_total(&self) -> u64 {
        self.charged
    }

    /// **What the device's own report says left it** while the allocation was held — signed,
    /// because other clients of a shared device can give memory back in between.
    #[must_use]
    pub fn card_says(&self) -> i128 {
        i128::from(self.before) - i128::from(self.now)
    }

    /// What the device's report and the host's placement disagree by: what left the device less
    /// what the host placed.
    #[must_use]
    pub fn unaccounted(&self) -> i128 {
        self.card_says() - i128::from(self.charged)
    }

    /// **Whether what the host placed fits inside what the device counted** — the ledger line's
    /// rule, asked of the device's own report.
    #[must_use]
    pub fn consistent(&self) -> bool {
        self.card_says() >= i128::from(self.charged)
    }
}

#[cfg(test)]
mod tests;
