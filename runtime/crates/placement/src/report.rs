// =============================================================================
// File: report.rs
// Description: The two reports a placement is printed and carried as: where a model's weights,
//              cache and working set went, and the pool behind its cache.
// Example: let plan = Placement::reported(opened, now, weights, on_card, &[&keys, &values], total, host);
// =============================================================================

//! **The two reports, and nothing that makes a decision.**
//!
//! `TF-P02-068` phase C, slice S2. A [`Placement`] says where a model went and what the device's
//! own counter says about it; a [`KvPool`] says what the pool behind its cache holds, what it was
//! asked to be and what it was fitted to. Both are what a backend's engine *came to*, read off the
//! allocations it made, and both are about to be printed as the truth about a device — so both
//! have private fields and constructors only the engines call.
//!
//! **Who can call them, now that they are `pub`.** They were `pub(crate)` inside `backends/amd`,
//! which made "only the engines can make a report" a compiler error for everyone else. A type in
//! another crate cannot keep that: the engines are in another crate, so the constructors are
//! `pub`. What bounds them now is that a caller has to *name* the type to call an associated
//! function, and naming it needs a `[dependencies]` edge to this crate or a public re-export from a
//! crate that has one. `backends/amd` is the one crate with the edge and re-exports both types
//! `pub(crate)`; `the_reports_are_minted_by_this_backend_alone` in that crate walks every manifest
//! of the workspace and every file of the backend and holds both facts. The shipped binary
//! therefore still cannot write `Placement::reported(…)`: it refuses to compile, as it did before.
//!
//! **What stays with the backend.** The ABI projections — `placement_ledger_of` and
//! `placement_report_of` — answer `tenta-device`'s `PlacementLedgerRepr` and
//! `PlacementReportRepr`, and this crate takes no edge to the ABI (the disposition of 2026-09-24
//! authorises `tenta-core-types` and `tenta-cache` and nothing else). The retention half of the
//! ledger is the backend's own vocabulary — its queues, its freezes, its parked and quarantined
//! bytes — so the backend keeps its retention report and hands it to the projection beside the
//! report, rather than this crate holding a value it cannot name.

use crate::KvPoolSize;

/// **What is left of a device's memory, as the two owners of it count.**
///
/// The driver's own accounting of what this process may still allocate, and the device's counter
/// over every client of it. The two are kept by different parts of the driver and need not agree —
/// a desktop or a graphics client on the same device is where they are most likely not to — so
/// what an engine may take is the smaller of the two.
///
/// **The field names are one backend's**, and they are kept: `kfd_available` is the word
/// `PlacementReportRepr` already carries across the ABI and the one the operator's `kv_pool` line
/// prints (`fitted_from=kfd:…`), so renaming it here would rename nothing a reader sees. Reading the
/// two counters is the backend's (its native context's device-memory reading); what the pair
/// means for an allocation — the smaller — is this crate's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// What the driver will still let this process allocate (`AMDKFD_IOC_AVAILABLE_MEMORY` on
    /// `backends/amd`).
    pub kfd_available: u64,
    /// The device's total less what every client of it uses, when the driver exposes both.
    pub card_free: Option<u64>,
}

impl DeviceMemory {
    /// The smaller of the two readings — what an allocation can count on.
    #[must_use]
    pub fn available(self) -> u64 {
        self.card_free
            .map_or(self.kfd_available, |free| free.min(self.kfd_available))
    }
}

/// **An allocation that may straddle the seam** between the device's own memory and host memory
/// the device reads over the bus: its whole size, and how much of it is on the device.
///
/// It exists for one reason, and it is a recorded defeat. [`Placement::reported`] took the cache
/// and the device's half of it as two `u64`s, and a critic summed the wrong thing into the second
/// at the call site with every guard satisfied; it then took a newtype, and a critic minted one.
/// Both times the call site computed the right number, mentioned it, and passed a different one.
/// So the report is handed the arenas and reads both figures off them itself — which, with the
/// arenas in a backend and the report here, needs the arenas to answer two questions through a
/// trait. `backends/amd`'s split arena is the one implementation.
pub trait Seamed {
    /// The whole allocation, device and host halves together.
    fn size(&self) -> u64;
    /// How many of those bytes are in the device's own memory.
    fn card_bytes(&self) -> u64;
    /// **How many of those bytes a disk tier streams** (ADR-0040): in neither memory, staged into
    /// host memory the device reads for as long as a step reads them. Zero for every arena but a
    /// weight arena with a disk tier.
    fn streamed_bytes(&self) -> u64;
}

/// **Where an engine put what it needed, and what the device says about it.**
///
/// The placement plan `TF-P02-068` owes as "one explicit printed artefact decided in one place". It
/// is a **report**, not a decision: the decision is the allocations themselves, and this says what
/// they came to. That is the only way it can be held to the device's own counter, which the card's
/// contract requires — a plan assembled from what each engine remembers asking for would agree with
/// itself by construction.
///
/// **What is measured and what is named.** `on_the_card` and `in_host_memory` come from the
/// backend's ledger of its own allocations, which counts every allocation at the one function all
/// of them pass through, in the size the driver actually took. `weights` and `cache` are the two of
/// those the engine can name. Everything else it put on the device is [`Self::working`] —
/// activations, scratch, logits, the rotary table — which is a subtraction rather than a fourth
/// counter, so it cannot disagree with the total.
///
/// **`unaccounted` is the honest residue.** The driver rounds each allocation up to its own granule
/// and other clients of the device move while this process runs, so the device's counter and this
/// process's ledger do not match to the byte. The difference is reported rather than hidden; a plan
/// that claimed to be exact would be claiming something the two counters cannot support.
///
/// **What the backend's retention owner holds is not in here** (ADR-0032). It was a field of this
/// report while the report lived in `backends/amd`; it is that backend's vocabulary, so the backend
/// keeps it and hands it to the ABI projection beside this report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    opened_with: u64,
    now: u64,
    weights: u64,
    weights_on_card: u64,
    /// The weights a disk tier streams (ADR-0040); zero without one.
    weights_on_disk: u64,
    cache: u64,
    cache_on_card: u64,
    on_the_card: u64,
    in_host_memory: u64,
}

impl Placement {
    /// **The splitting engine's constructor**, for the reason [`KvPool::reported`] is the engines':
    /// a report a caller can build is a report a caller can forge, and this one is about to be
    /// printed as the truth about the device. Who can reach it is in this module's doc.
    //
    // **Seven flat figures and the arenas, and they stay flat** (the seventh, the weights a disk
    // tier streams, since ADR-0040). Bundling them into a struct is the one shape this constructor
    // exists to prevent: a struct literal is a report a caller can assemble, and this one is about
    // to be printed as the truth about the device.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn reported<A: Seamed>(
        opened_with: u64,
        now: u64,
        weights: u64,
        weights_on_card: u64,
        // The weights a disk tier streams, read off the weight arena by the caller as the device's
        // part is (ADR-0040): zero for an arena with no disk tier.
        weights_on_disk: u64,
        // **The arenas, not a figure summed at the call site.**
        //
        // This took `cache` and `cache_on_card` as two `u64`s, and a critic summed the wrong thing
        // into the second with every guard satisfied; it then took a `CardShare` newtype, and a
        // critic minted one. Both times the shape was the same: the call site computed the right
        // number, mentioned it, and passed a different one. There is no number to pass now — the
        // arenas are the argument and the two figures are read off their seams here.
        cache: &[&[A]],
        on_the_card: u64,
        in_host_memory: u64,
    ) -> Self {
        Self {
            cache: cache
                .iter()
                .flat_map(|half| half.iter())
                .map(Seamed::size)
                .sum(),
            cache_on_card: cache
                .iter()
                .flat_map(|half| half.iter())
                .map(Seamed::card_bytes)
                .sum(),
            opened_with,
            now,
            weights,
            weights_on_card,
            weights_on_disk,
            on_the_card,
            in_host_memory,
        }
    }

    /// **The plan of an engine whose weight arena and cache arenas may all be split** — the dense
    /// engine's road since TF-P02-068 phase C item 2, read off every arena's own seam.
    ///
    /// It was `wholly_resident`, which took the weights as one figure and answered all of it as the
    /// device's, by construction: true while the dense engine could not place a weight anywhere
    /// else, and the reason `--vram-budget` put 6 660 MiB of `bielik-11b` on a card declared as
    /// 4 096 and printed `consistent=true`. Slice D1 made it `cache_resident`, which read the
    /// weights' device part off the arena and still said the whole cache was the device's — true
    /// while the dense pool was a list of whole device buffers. Since slice D2 the dense pool is
    /// split through the mixed engine's decision (`--kv-in-host`, and the default fit's host
    /// allowance), so the cache is read off its arenas here exactly as [`Self::reported`] reads the
    /// mixed engine's — by calling it — and there is no "all of it" answer left for either figure.
    ///
    /// **Never more weights than the model has.** An arena placed whole on the device is
    /// page-rounded, so its device part can exceed the model's own bytes by up to a page; this
    /// report says the model's bytes, not the rounding, which is what `wholly_resident` answered for
    /// such an arena and so what keeps the dense engine's unbudgeted line byte-identical. The mixed
    /// engine's [`Self::reported`] still takes the device part as its caller read it off the seam,
    /// page rounding included; both models it serves today have page-multiple arenas, so the two
    /// agree there, and aligning them is not this constructor's change to make.
    #[must_use]
    pub fn of_arenas<W: Seamed, A: Seamed>(
        opened_with: u64,
        now: u64,
        weights: u64,
        // **The arenas, not figures read off them at the call site**, for the reason `reported`
        // takes the cache arenas: the weight arena, then each half of the cache. Two types since
        // ADR-0040: the weight arena is the backend's tiered one, the cache's are split arenas.
        arena: &W,
        cache: &[&[A]],
        on_the_card: u64,
        in_host_memory: u64,
    ) -> Self {
        Self::reported(
            opened_with,
            now,
            weights,
            arena.card_bytes().min(weights),
            arena.streamed_bytes().min(weights),
            cache,
            on_the_card,
            in_host_memory,
        )
    }

    /// **A plan a test names**, and a road no shipped build has.
    ///
    /// Behind the `fixture` feature, off by default and taken through a development dependency
    /// only — the gate [`crate::CardBlocks::for_a_test`] has, for the reason given there. In the
    /// backend it was two forges: `for_this_crates_test` under `cfg(test)` and `for_a_test` under
    /// `conformance`, which is what the card runs enable. One forge under `fixture` replaces both,
    /// and it builds the struct directly because [`Self::reported`] takes the arenas, and a test
    /// has none.
    ///
    /// **What the gate does not close, said plainly.** Cargo unifies a development dependency's
    /// features into the package's own library whenever its tests or `--all-targets` are built, so
    /// under `cargo test -p tenta-backend-amd` and its clippy run the backend's *production* code
    /// could call this and compile — which `cfg(test)` never allowed. What refuses it is the build
    /// that has no development dependencies at all: `cargo build -p tenta-backend-amd`, and the
    /// shipped-binary audit in `tools/tenta`'s suite
    /// (`serve::tests::the_entry_refuses_before_it_serves` compiles `tenta` with `cargo rustc`),
    /// which fails with `E0599`. `scripts/gate.sh --full` runs that suite; a gate of the changed
    /// members alone does not run it when only the backend changed.
    #[cfg(feature = "fixture")]
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn for_a_test(
        opened_with: u64,
        now: u64,
        weights: u64,
        weights_on_card: u64,
        cache: u64,
        cache_on_card: u64,
        on_the_card: u64,
        in_host_memory: u64,
    ) -> Self {
        Self {
            opened_with,
            now,
            weights,
            weights_on_card,
            weights_on_disk: 0,
            cache,
            cache_on_card,
            on_the_card,
            in_host_memory,
        }
    }

    /// What the device had free when this engine opened, before it allocated anything.
    #[must_use]
    pub const fn opened_with(&self) -> u64 {
        self.opened_with
    }

    /// What the device has free now.
    #[must_use]
    pub const fn now(&self) -> u64 {
        self.now
    }

    /// The model's weights, wherever they are.
    #[must_use]
    pub const fn weights(&self) -> u64 {
        self.weights
    }

    /// **How many of those bytes are in the device's own memory.** The rest are in host memory the
    /// device reads over the bus, which is what lets a model larger than the device start at all.
    ///
    /// **This is the seam, not what the driver charges for it.** Every allocation is rounded up to
    /// the backend's granule ([`crate::ChargeRule::granule`]; two mebibytes on `backends/amd`), so
    /// a device holding a 2 064 384-byte piece is charged 2 MiB for it, and the difference shows up
    /// in [`Self::unaccounted`] rather than here — 1 MiB of it across thirty-two cache arenas in the
    /// step-five transcripts. The fit charges the granule; this reports the seam.
    #[must_use]
    pub const fn weights_on_card(&self) -> u64 {
        self.weights_on_card
    }

    /// The weights in host memory: the arena less what the device holds of it and what a disk tier
    /// streams (ADR-0040).
    #[must_use]
    pub const fn weights_in_host(&self) -> u64 {
        self.weights
            .saturating_sub(self.weights_on_card)
            .saturating_sub(self.weights_on_disk)
    }

    /// **The weights a disk tier streams** (ADR-0040): in neither memory, staged into host memory
    /// the device reads while a step reads them. Zero without a disk tier.
    #[must_use]
    pub const fn weights_on_disk(&self) -> u64 {
        self.weights_on_disk
    }

    /// The key and value cache, wherever it is.
    ///
    /// **This was documented as "on the card" and was passed the whole cache** once the mixed
    /// engine could put part of the pool in host memory: a 4 GiB card serving 131 824 positions
    /// reported `cache=8657043456` beside an `on_the_card` of `4292251648`, [`Self::working`]
    /// clamped to zero and [`Self::consistent`] said `false` about a placement that was fine. The
    /// two figures are now separate fields, and the one the device is charged for is
    /// [`Self::cache_on_card`].
    #[must_use]
    pub const fn cache(&self) -> u64 {
        self.cache
    }

    /// **How much of that cache is in the device's own memory.** The rest is in host memory at the
    /// same addresses; a block the device holds and a block it reads over the bus are the same
    /// block to every dispatch. Equal to [`Self::cache`] for an engine whose pool is device-only.
    #[must_use]
    pub const fn cache_on_card(&self) -> u64 {
        self.cache_on_card
    }

    /// The cache in host memory: the pool less what the device holds of it.
    #[must_use]
    pub const fn cache_in_host(&self) -> u64 {
        self.cache.saturating_sub(self.cache_on_card)
    }

    /// Everything else this process put on the device: activations, scratch, logits, tables.
    ///
    /// A subtraction from the ledger's total rather than a fourth counter, so the three parts
    /// cannot add up to *less* than the whole. **The invariant is conditional and the condition is
    /// not enforced here**: `weights` and `cache` are supplied by the engine rather than counted by
    /// the ledger, and if they exceeded its total this would clamp to zero and the parts would sum
    /// to more than the whole. [`Self::consistent`] is that question asked out loud.
    #[must_use]
    pub const fn working(&self) -> u64 {
        self.on_the_card
            .saturating_sub(self.weights_on_card)
            .saturating_sub(self.cache_on_card)
    }

    /// Everything this process put on the device, counted as it was allocated.
    #[must_use]
    pub const fn on_the_card(&self) -> u64 {
        self.on_the_card
    }

    /// **Whether the two engine-supplied figures fit inside what the ledger counted.**
    ///
    /// [`Self::working`] is a saturating subtraction, so when they do not it clamps and the three
    /// named parts sum to more than the whole — the opposite of what that field exists to
    /// guarantee. The engines cannot produce that today (the weights and the cache are allocated
    /// through the same ledger), but "cannot today" is not the same as "cannot", and a plan that
    /// is about to be printed as the truth about the device should be able to say which it is.
    #[must_use]
    pub const fn consistent(&self) -> bool {
        // Saturating, like `working` above it. This was a bare `+`, which panics in debug and wraps
        // in release — and wrapping can answer `true` for a plan that is not consistent, which is
        // the one answer this function must never give wrongly. Unreachable from the engines;
        // so was every other arithmetic defect this report has had.
        match self.weights_on_card.checked_add(self.cache_on_card) {
            Some(named) => named <= self.on_the_card,
            None => false,
        }
    }

    /// What this process put in host memory for the device to read — today the block table.
    #[must_use]
    pub const fn in_host_memory(&self) -> u64 {
        self.in_host_memory
    }

    /// **What the device's own counter says disappeared while this process allocated** — signed,
    /// because it can also have gone up.
    ///
    /// It was `saturating_sub`, so a device that gained memory clamped to zero and every such
    /// device reported the same residue however much it gained. The doc beneath claimed the residue
    /// keeps its magnitude while this threw the magnitude away above it, and a test asserted the
    /// clamped number under the heading "the residue keeps its sign".
    ///
    /// **Both readings are [`DeviceMemory::available`]**, which is the smaller of the driver's
    /// figure and the device's own — two counters kept by different parts of the driver, which the
    /// transcripts show disagreeing by tens of mebibytes. So this is "what the tighter of the two
    /// counters says", and the two samples need not come from the same one of them.
    #[must_use]
    pub const fn measured(&self) -> i64 {
        self.opened_with as i64 - self.now as i64
    }

    /// **The device's counter less this process's ledger**, which is the driver's rounding and
    /// whatever else moved. Signed, because the device can also have been *freed* by another client
    /// while this one ran, and a plan that reported that as zero would be hiding it.
    #[must_use]
    pub const fn unaccounted(&self) -> i64 {
        self.measured() - self.on_the_card as i64
    }
}

/// **The pool behind a cache**: the blocks it holds, the ones free now, and what its key and value
/// buffers cost on the device, over every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPool {
    blocks: usize,
    free: usize,
    bytes: u64,
    /// What the device had left, read just before the pool was cut, when it was fitted to it.
    fitted_from: Option<DeviceMemory>,
    /// What the engine was asked to cut — read from the engine, so a transcript cannot say "fit"
    /// about a pool that was cut whole.
    asked: KvPoolSize,
    /// The bytes the fit was made to — the device's reading, or a diagnostic budget's share of it
    /// — before the headroom. `None` for a whole or declared pool.
    fitted_to: Option<u64>,
}

impl KvPool {
    /// **The engines' constructor, and nobody else's.**
    ///
    /// Every field was `pub`. `served_window` was changed to take `&KvPool` instead of the two
    /// scalars a critic had forged — and a `pub` record is those scalars with a different shape:
    /// `KvPool { blocks: usize::MAX, ..pool }` off the engine's real report compiled in either root
    /// and passed 106 tests, advertising the declared window over a pool that cannot back it. The
    /// fields are private, so the report can be made by the engines and read by anyone; who can
    /// reach this constructor now that it is `pub` is in this module's doc.
    #[must_use]
    pub const fn reported(
        blocks: usize,
        free: usize,
        bytes: u64,
        fitted_from: Option<DeviceMemory>,
        asked: KvPoolSize,
        fitted_to: Option<u64>,
    ) -> Self {
        Self {
            blocks,
            free,
            bytes,
            fitted_from,
            asked,
            fitted_to,
        }
    }

    /// **A report a test names, and a road the shipped binary does not have.**
    ///
    /// `tenta`'s tests hold `pool_line` and the served window to their output for pools they
    /// choose, which needs a pool no engine cut. It was behind `backends/amd`'s `conformance` — a
    /// feature neither the binary nor the gate's `--features amd` build enables; it is behind this
    /// crate's `fixture` now, which no `[dependencies]` edge enables either.
    ///
    /// **What the feature does and does not buy, measured rather than assumed** (TF-P02-068 slice
    /// S2, `raw/c2/reach-probes.txt`). The binary cannot name this crate in any build that ships —
    /// it has a development edge only, so a production call is `E0433` — and the backend's
    /// production code calling it is `E0599` in every build without development dependencies. It
    /// **compiles** in the backend's own test and `--all-targets` builds, because Cargo unifies a
    /// development dependency's features into the package's library; the build that refuses it
    /// there is named on [`Placement::for_a_test`].
    #[cfg(feature = "fixture")]
    #[must_use]
    pub const fn for_a_test(
        blocks: usize,
        free: usize,
        bytes: u64,
        fitted_from: Option<DeviceMemory>,
        asked: KvPoolSize,
        fitted_to: Option<u64>,
    ) -> Self {
        Self::reported(blocks, free, bytes, fitted_from, asked, fitted_to)
    }

    /// How many physical blocks the pool holds.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        self.blocks
    }

    /// How many of them no region has claimed.
    #[must_use]
    pub const fn free(&self) -> usize {
        self.free
    }

    /// What the cache buffers cost on the device, over every layer.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The device's reading the pool was fitted from, or `None` for a pool that was not fitted.
    #[must_use]
    pub const fn fitted_from(&self) -> Option<DeviceMemory> {
        self.fitted_from
    }

    /// What the engine was asked to cut.
    #[must_use]
    pub const fn asked(&self) -> KvPoolSize {
        self.asked
    }

    /// The bytes the fit was made against, before the headroom.
    #[must_use]
    pub const fn fitted_to(&self) -> Option<u64> {
        self.fitted_to
    }
}
