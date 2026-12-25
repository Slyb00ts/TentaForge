// =============================================================================
// File: placement.rs
// Description: The host rules of placement, reached through the serving core: the asks a host
//              writes, the window a server answers inside over the pool a backend reported, and the
//              division of one device between the models a server holds.
// Example: let served = placement::served_window_of_report(declared, &report, minimum, shape)?;
// =============================================================================

//! **The host rules of placement, and the one door the served window comes through**
//! (`TF-P02-068` phase C, slice S4).
//!
//! The served-window rule and the per-model division of one device stood in the binary until this
//! slice. They are `tenta-placement-host`'s now, and the binary reaches them here, because
//! `task-validator`'s `E139` refuses the binary a direct edge to any crate this core reaches: this
//! module is the whole of what the binary gets.
//!
//! **Why `tenta-placement-host` and not `tenta-placement`.** The device-side half of placement has
//! two unsealed public traits — a device reading and an arena placer — and through them a caller
//! mints a baseline, a plan, a device share or a decision with any figures; what keeps that out of
//! memory is that only `backends/amd` has a normal edge to it, which
//! `the_reports_are_minted_by_this_backend_alone` reads off `cargo metadata`. This crate takes no
//! edge to that half, so nothing here — and nothing the binary reaches through here — can name
//! either trait or any of those types.
//!
//! **One door, and the rule is not re-exported.** `tenta_placement_host::served_window` takes the
//! pool's figures as numbers. In the binary it was private to `mod window` and reached only through
//! a door that read both figures off the report the backend returned, because a critic had passed
//! `fitted = false` in one engine root and `pool_blocks = usize::MAX` in the other. The door is
//! [`served_window_of_report`] now, and the rule itself is not re-exported below, so neither figure
//! is the caller's to choose apart from the report it passes. That report is a public ABI struct,
//! so a caller can still write one by hand — as it could at `406d1f01`, where the door was the
//! binary's own; what the door rules out is two loose numbers beside a real report.
//! `the_host_rules_reach_the_binary_through_one_door` pins both.
//!
//! **And a second door, for the floor a budget is held to** (slice S5, ADR-0039). A backend reports
//! what its device is before any load — the granule and the headroom, what a pool block costs, the
//! working set its engine opens — and [`budget_floor_of_reports`] turns the three reports into a
//! `BudgetFloor`. The floor's type is **not** re-exported: the binary holds one only as this door's
//! answer and cannot name the type to build another, so the figures a budget is refused by are the
//! ones the backend reported.
//!
//! **And a fourth, for the default host allowance** (TF-P02-068 phase C item 2, slice D2), which
//! bounded what a fitted pool may spend in host memory, when the operator named no `--kv-in-host`,
//! by the host tier the same report describes. It is gone since the NVMe tier's slice N1: one model
//! is one demand of the fifth.
//!
//! **And a fifth, for the host tier divided between the models of one server** (the slice after
//! D2): [`divided_host_allowances_of_report`] hands each model its share of the host tier the same
//! report describes, by the owner's rule the card is divided by.
//!
//! **Since the NVMe tier's slice N1 the fifth door serves one model too, and the fourth is gone.**
//! The tier it divides is the report's `host_free` bounded by the system's available memory
//! ([`SystemMemory`], read here, on the host), and what each model's weights take of it is
//! [`weights_split_of_reports`]: the backend's weight fit, predicted before the load from the same
//! reports the floor is built from. [`host_tier_of_report`] answers the tier for the operator's
//! line.

use std::io;
use std::num::NonZeroU64;

use tenta_core_types::encoding_code::{BF16_RESIDENT, Q5_K_RESIDENT};

use tenta_device::plugin::repr::{
    KvBlockBytesRepr, PlacementCapabilitiesRepr, PlacementReportRepr, StreamingWindowRepr,
    WeightTiersRepr, WorkingSetRepr,
};

pub use tenta_placement_host::{
    HostDemand, KvPoolSize, ModelDemand, ServedWindow, WeightsOnCard, WindowShape,
    admission_padding, admit_declared_window, card_shares, divided_budgets,
};

/// **The blocks of a position's every row one seat's smallest promise takes** (ADR-0067: a seat is a handle): one request
/// whose prompt is one cut of the engine's grid, and the padding admission promises it past its prompt, both
/// [`admission_padding`] of the engine's least chunk (`engine_minimum`, the seat capacity's `minimum_prefill_chunk`;
/// zero where the engine states none: the shape's chunk), which a count laid out by lanes weighs as the device promises it
/// ([`crate::slots::PoolBlocks::request_of_whole_blocks`]). A pass wider than the grid is cut on it with the same bits and
/// admission pads an opening by the grid alone (`execute::opening_padding`), so a seat holds no whole wide pass and the
/// count does not fall with the pass width: the Gemma 4 31B pair's 1,024-row pass on its 256-row grid had counted 2,048
/// positions a seat where admission promises a short request 512, and served 12 requests at once where its pool held 50
/// (`evidence/TF-P02-104/nvidia-gemma4-wide-word-20261209.md`).
#[must_use]
pub const fn smallest_promise_blocks(shape: WindowShape, engine_minimum: usize) -> u64 {
    let grid = admission_padding(engine_minimum, shape);
    grid.saturating_add(grid).div_ceil(shape.block_positions()) as u64
}

/// **The window rule, over the pool a backend reports through the ABI** (ADR-0034 Stage 3, S3).
///
/// A model loaded through the plugin has no pool in the host's process; what crosses is the
/// workspace's `PlacementReportRepr`, read off the same pool by the backend. Both figures are
/// read off the report here, so neither figure is a caller's to choose. `engine_minimum` is the
/// backend's `SeatCapacityRepr::minimum_prefill_chunk`, the number admission charges the
/// adapter, and `shape` is the backend's block and chunk width, which the host that registered the
/// backend knows and the ABI does not carry yet (slice S5).
///
/// # Errors
///
/// `InvalidInput` when a fitted pool's share, less the padding, holds no window a server can
/// answer in; the sentence names both numbers.
pub fn served_window_of_report(
    declared: usize,
    pool: &PlacementReportRepr,
    engine_minimum: usize,
    shape: WindowShape,
) -> io::Result<ServedWindow> {
    tenta_placement_host::served_window(
        declared,
        usize::try_from(pool.blocks).unwrap_or(usize::MAX),
        pool.fitted_present == 1,
        engine_minimum,
        shape,
    )
}

/// **The floor a budget is held to, from the three reports a backend answers before any load**
/// (ADR-0039; the disposition of 2026-09-24, point 2).
///
/// What a budget is charged for the working set, the driver's headroom, and the smallest cache a
/// server answers in — `seats` seats of one prefill chunk of window and one of padding, in the
/// backend's blocks and charged at its granule, less what `cache_in_host` lets the pool spend in
/// host memory — and, for weights the device keeps whatever the budget (`resident_weights`: an
/// operator's `--weights-on-card`, for either engine since TF-P02-068 phase C item 2), their bytes
/// as the driver charges them.
///
/// **The padding is a whole chunk**, which is what admission charges an engine that declares no
/// prefill minimum; an engine that declares a smaller one is charged less, so the floor holds for
/// it too and errs, if at all, by refusing a little early. The engine's own minimum is a figure the
/// backend reports only once the model is loaded, and the floor is checked before.
///
/// # Errors
///
/// `InvalidData` when the reports do not describe one backend — a block of another size than the
/// window rule's, or than the capabilities say, or a budget charged more for a working set than its
/// allocations could cost at the reported granule — and when a cost does not fit sixty-four bits.
pub fn budget_floor_of_reports(
    capabilities: &PlacementCapabilitiesRepr,
    blocks: &KvBlockBytesRepr,
    working: &WorkingSetRepr,
    seats: usize,
    shape: WindowShape,
    resident_weights: Option<u64>,
    cache_in_host: u64,
) -> io::Result<tenta_placement_host::BudgetFloor> {
    let (granule, cache) = smallest_cache_of_reports(capabilities, blocks, working, seats, shape)?;
    // **A pool that may spend host memory needs less of the device for the smallest cache**: the
    // pool fit is handed the budget and the host allowance together. Counting the whole cache on
    // the device refused budgets `--kv-in-host` serves (slice S5's review).
    let cache = cache.saturating_sub(cache_in_host);
    let disagree = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
    Ok(match resident_weights {
        Some(weights) => tenta_placement_host::BudgetFloor::resident(
            working.budgeted,
            capabilities.driver_headroom,
            cache,
            weights
                .saturating_sub(working.host_resident_weight_bytes)
                .checked_next_multiple_of(granule.get())
                .ok_or_else(|| disagree("weights past sixty-four bits"))?,
        ),
        None => tenta_placement_host::BudgetFloor::spilling(
            working.budgeted,
            capabilities.driver_headroom,
            cache,
        ),
    })
}

/// **The device's granule and the smallest cache a server answers in, off the reports** — the one
/// reading both the floor ([`budget_floor_of_reports`]) and the weight prediction
/// ([`weights_split_of_reports`]) take, so the cache the host leaves for is the one the backend's
/// weight fit leaves for (`tenta-placement`'s `smallest_useful_cache` is the same arithmetic).
///
/// `seats` seats of one prefill chunk of window and one of padding, in the backend's blocks and
/// charged at its granule over the reported cache layers.
///
/// # Errors
///
/// `InvalidData` when the reports do not describe one backend — a block of another size than the
/// window rule's, or than the capabilities say, or a budget charged more for a working set than its
/// allocations could cost at the reported granule — and when a cost does not fit sixty-four bits.
fn smallest_cache_of_reports(
    capabilities: &PlacementCapabilitiesRepr,
    blocks: &KvBlockBytesRepr,
    working: &WorkingSetRepr,
    seats: usize,
    shape: WindowShape,
) -> io::Result<(NonZeroU64, u64)> {
    let disagree = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
    if blocks.block_positions != capabilities.block_positions
        || usize::try_from(blocks.block_positions).ok() != Some(shape.block_positions())
    {
        return Err(disagree(
            "the backend's pool block is not the block the window rule is written in",
        ));
    }
    let granule = NonZeroU64::new(capabilities.allocation_granule)
        .ok_or_else(|| disagree("a backend that reports no allocation granule"))?;
    // **A budget is charged no more than the allocations could cost**: each is the ledger's bytes
    // rounded up to the granule, so the whole is at most the bytes and a granule each.
    let most = working
        .allocations
        .checked_mul(granule.get())
        .and_then(|rounding| rounding.checked_add(working.bytes));
    if most.is_none_or(|most| working.budgeted > most) {
        return Err(disagree(
            "the backend charges a budget more for its working set than its allocations cost",
        ));
    }
    let layers = usize::try_from(blocks.cache_layers)
        .map_err(|_| disagree("more cache layers than this host can count"))?;
    let cache = tenta_placement_host::smallest_serving_cache(
        seats,
        shape,
        shape.prefill_chunk(),
        granule,
        layers,
        |count| {
            let run = |per_block: u64, slack: u64| {
                per_block
                    .checked_mul(count as u64)
                    .and_then(|bytes| bytes.checked_add(slack))
            };
            run(blocks.key_bytes_per_block, blocks.key_slack_bytes)
                .zip(run(blocks.value_bytes_per_block, blocks.value_slack_bytes))
                .ok_or_else(|| disagree("a pool block cost past sixty-four bits"))
        },
    )?;
    Ok((granule, cache))
}

/// **The most blocks whose key and value halves, each with its slack and rounded up to the allocation granule as the
/// device charges them, fit in `per_layer` bytes of one cache layer**: the exact inverse of the charge
/// [`smallest_cache_of_reports`] reserves (Bielik 7B on the Mac at 3 GiB, the dense road's split: the weights were
/// placed to leave exactly the 64 blocks a server answers in, 2,621,440 B a half a layer, a whole number of the
/// 16 KiB granule, while this fit took two whole granules off every layer for rounding that was not there, and
/// counted 63; older than the one-shot ceiling, so `serve` was refused too). Rounding adds less than a granule a
/// half, so the count is found from the unrounded bound downwards in a few steps.
fn blocks_a_layer_holds(blocks: &KvBlockBytesRepr, granule: NonZeroU64, per_layer: u64) -> u64 {
    let per_block = blocks
        .key_bytes_per_block
        .saturating_add(blocks.value_bytes_per_block)
        .max(1);
    let charged = |bytes: u64| bytes.div_ceil(granule.get()).saturating_mul(granule.get());
    let cost = |count: u64| {
        charged(
            blocks
                .key_bytes_per_block
                .saturating_mul(count)
                .saturating_add(blocks.key_slack_bytes),
        )
        .saturating_add(charged(
            blocks
                .value_bytes_per_block
                .saturating_mul(count)
                .saturating_add(blocks.value_slack_bytes),
        ))
    };
    let mut count = per_layer
        .saturating_sub(blocks.key_slack_bytes)
        .saturating_sub(blocks.value_slack_bytes)
        / per_block;
    while count > 0 && cost(count) > per_layer {
        count -= 1;
    }
    count
}

/// **What the operating system says is available, read on the host** (the NVMe tier's slice N1;
/// disposition decision 4): `MemAvailable` of `/proc/meminfo`, in bytes, or nothing where it could
/// not be read.
///
/// The host tier the backend reports is the driver's figure, which does not see what the rest of
/// the system is using; this is the figure that does. It is descriptive and never gates (ADR-0030):
/// a reading that failed leaves the tier at the backend's figure, which is what it was before this
/// slice, and the operator's line prints `mem_available=unread`. Its field is private and its one
/// production constructor reads the file, so the tier a server divides is bounded by the system's
/// own figure and not by a number the binary chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemMemory {
    available: Option<u64>,
}

impl SystemMemory {
    /// **Reads `MemAvailable` now.**
    #[must_use]
    pub fn read() -> Self {
        Self {
            available: std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|text| mem_available_of(&text)),
        }
    }

    /// **A reading the binary took from the operating system's own memory call** where `/proc/meminfo` does not exist (Windows:
    /// `GlobalMemoryStatusEx`, taken by the NVIDIA backend's driver layer, since this crate forbids unsafe code). Used by a
    /// consumer that names it (the drafter's room); [`Self::read`] stays the reading every other division uses.
    #[must_use]
    pub const fn from_os_available(available: u64) -> Self {
        Self {
            available: Some(available),
        }
    }

    /// **The reading less `held` bytes this host will hold that the system cannot see yet** — a
    /// planned drafter's host tables (TF-P02-095), charged here as they are charged to the
    /// report's `host_free`, so the tier is the smaller of two figures that both count them.
    #[must_use]
    pub const fn less(self, held: u64) -> Self {
        Self {
            available: match self.available {
                Some(available) => Some(available.saturating_sub(held)),
                None => None,
            },
        }
    }

    /// **`MemAvailable` in bytes**, or `None` when it could not be read: a start-up prediction's
    /// figure (the default precision, TF-P02-095 S21), not a placement's, which divides the host
    /// tier through [`host_tier_of_report`].
    #[must_use]
    pub const fn available(self) -> Option<u64> {
        self.available
    }

    /// **A reading a test names.** Behind `fixture`, which no shipped build enables.
    #[cfg(any(test, feature = "fixture"))]
    #[must_use]
    pub const fn for_a_test(available: Option<u64>) -> Self {
        Self { available }
    }
}

/// **`MemAvailable: <n> kB`, in bytes**, or nothing for a text without that line in that shape.
fn mem_available_of(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let (key, rest) = line.split_once(':')?;
        if key != "MemAvailable" {
            return None;
        }
        let mut words = rest.split_whitespace();
        let count = words.next()?.parse::<u64>().ok()?;
        match (words.next(), words.next()) {
            (Some("kB"), None) => count.checked_mul(1024),
            _ => None,
        }
    })
}

/// **The host tier a server divides, off the device report and the system's reading** (the NVMe
/// tier's slice N1): the smaller of the report's `host_free` and `MemAvailable` less the reserve.
/// The binary holds one only as this door's answer, for the operator's line.
#[must_use]
pub fn host_tier_of_report(
    capabilities: &PlacementCapabilitiesRepr,
    memory: &SystemMemory,
) -> tenta_placement_host::HostTier {
    tenta_placement_host::HostTier::new(capabilities.host_free, memory.available)
}

/// The floor of the operating-system reserve a CPU resident budget leaves: 2 GiB (ADR-0016 amendments
/// of 2026-11-01 and 2026-11-17).
const CPU_RESIDENT_OS_RESERVE_FLOOR: u64 = 2 << 30;

/// **Whether a shape is the CPU dense decoder's** (the closed Bielik 7B and 11B shapes of the `dense-native` profile): the model is resident in host memory under the same
/// budget as a hybrid's, not on a 4 GiB card with a host tier beside it.
fn is_cpu_dense_decoder(shape: &tenta_device::plugin::repr::ModelShapeRepr) -> bool {
    tenta_execution_artifact::dense_native_shapes()
        .iter()
        .any(|known| shape.is_exactly(known))
}

/// **The host-tier check of a CPU `qwen35-hybrid` or `dense-native` load** (ADR-0016 amendment of 2026-11-01,
/// point 2), run before anything is loaded: the hybrid's own resident budget is
/// `MemAvailable − max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` — `MemTotal` and the reserve
/// read off the CPU's one-tier placement report (`device_total`, and `driver_headroom`, which the
/// CPU answers as that reserve since the ADR-0016 amendment of 2026-11-17; the maximum is taken
/// again, so a report of the kernel's figure alone gives the same budget), `MemAvailable` the
/// system's own reading — and the demand is the model's
/// weight arena plus, for each of `seats` seats of `positions` positions, the key/value cache of
/// its attention layers (fp16) and the `f32` recurrent state and convolution window of the others,
/// all from the shape. The backend's begin repeats the comparison with its exact charges (page
/// rounding, constants and its working set) and refuses `UNSUPPORTED` by name in the same terms.
/// Answers the budget.
///
/// **`ceiling` is the device's ceiling in bytes** (`--vram`, or its default share), `None` where none is held: the
/// budget is the smaller of it and the measured one. The reserve is what the model leaves the operating system of the
/// memory that is free, so it is taken off `MemAvailable` and **never off the ceiling**: a ceiling is the most the
/// model may hold, and a written `--vram 9270MiB` on a machine with 60 GB free read as a budget of 5.1 GB (the
/// ceiling less a 4.2 GB reserve) where 9,270 MiB fit beside the reserve several times over.
///
/// # Errors
/// `InvalidInput` naming the model, the profile, every figure and the budget when the demand does
/// not fit (nothing was loaded); `NotFound` when `MemAvailable` could not be read; `InvalidData` for
/// a shape that declares no recurrence or whose figures overflow.
pub fn admit_cpu_resident_decoder(
    name: &str,
    capabilities: &PlacementCapabilitiesRepr,
    (memory, ceiling): (&SystemMemory, Option<u64>),
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    weights: u64,
    seats: u64,
    positions: u64,
) -> io::Result<u64> {
    // only a hybrid (a recurrence) or the dense decoder is checked here; every other CPU model's begin is held to the same
    // measured budget by the backend (ADR-0016 amendment of 2026-11-17)
    let dense = shape.recurrence_present == 0 && is_cpu_dense_decoder(shape);
    if shape.recurrence_present == 0 && !dense {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("{name}: not a resident decoder"),
        ));
    }
    let available = memory.available.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "{name}: a resident decoder on the CPU is held to a resident budget measured from \
                 MemAvailable, which could not be read; nothing was loaded"
            ),
        )
    })?;
    let overflow = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: the hybrid's figures overflow or declare no recurrence"),
        )
    };
    // a dense decoder (the Bielik 7B or 11B, `dense-native`) is every layer attention and holds no recurrent state
    let interval = shape.recurrence_full_attention_interval;
    if !dense && (shape.recurrence_present == 0 || interval == 0) {
        return Err(overflow());
    }
    let profile = if dense {
        "dense-native"
    } else {
        "qwen35-hybrid"
    };
    let (cache, state) = resident_seat_parts(shape, positions, dense).ok_or_else(overflow)?;
    let demand = cache
        .checked_add(state)
        .and_then(|seat| seat.checked_mul(seats))
        .and_then(|all| all.checked_add(weights))
        .ok_or_else(overflow)?;
    let (total, headroom) = (capabilities.device_total, capabilities.driver_headroom);
    let reserve = headroom.max(total / 16).max(CPU_RESIDENT_OS_RESERVE_FLOOR);
    let measured = available.saturating_sub(reserve);
    let budget = ceiling.map_or(measured, |ceiling| ceiling.min(measured));
    if demand > budget {
        let needs = format!(
            "{name}: {profile} on the CPU needs {demand} bytes ({weights} of weights, and for {seats} seat(s) of \
             {positions} positions {cache} of key/value cache and {state} of recurrent state and window each) and its \
             resident budget is {budget} bytes"
        );
        let reserved = format!(
            "MemAvailable {available} less the OS reserve {reserve} = max(the reported headroom {headroom}, MemTotal \
             {total} / 16, 2 GiB)"
        );
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            // (a ceiling that does not bind is not named: the sentence is the measured budget's, to the letter)
            if budget < measured {
                format!(
                    "{needs} (the device's ceiling; {reserved} would leave {measured}); nothing was loaded. Serve \
                     fewer seats or a shorter window, or raise the ceiling"
                )
            } else {
                format!(
                    "{needs} ({reserved}); nothing was loaded. Serve fewer seats or a shorter window, or free memory"
                )
            },
        ));
    }
    Ok(budget)
}

/// The key/value cache and the recurrent state and window one resident seat of `positions` positions holds, in bytes (`None` on overflow).
fn resident_seat_parts(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    positions: u64,
    dense: bool,
) -> Option<(u64, u64)> {
    let interval = shape.recurrence_full_attention_interval;
    if shape.gdp != [0; 4] {
        return None;
    }
    let attention = if dense {
        shape.layers
    } else {
        shape.layers.checked_div(interval)?
    };
    let recurrent = shape.layers - attention;
    let channels = (2 * shape.recurrence_key_heads)
        .checked_add(shape.recurrence_value_heads)
        .and_then(|heads| heads.checked_mul(shape.recurrence_state))?;
    let cache = attention
        .checked_mul(2)
        .and_then(|n| n.checked_mul(positions))
        .and_then(|n| n.checked_mul(shape.kv_elements))
        .and_then(|n| n.checked_mul(2))?;
    let state = shape
        .recurrence_value_heads
        .checked_mul(shape.recurrence_state)
        .and_then(|n| n.checked_mul(shape.recurrence_state))
        .and_then(|n| {
            n.checked_add(
                shape
                    .recurrence_conv_kernel
                    .saturating_sub(1)
                    .checked_mul(channels)?,
            )
        })
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_mul(recurrent))?;
    Some((cache, state))
}

/// **The recurrent state and convolution window one seat of a hybrid model holds**, in `f32`, in
/// bytes: what one snapshot of it holds (ADR-0053), read off the shape before anything is loaded
/// (the unified device's snapshot floor, 2026-11-13). `None` for a model without a recurrence, or on
/// overflow.
#[must_use]
pub fn recurrent_seat_state_bytes(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Option<u64> {
    if shape.recurrence_present == 0 {
        return None;
    }
    if shape.gdp != [0; 4] {
        return gdp_seat_state_bytes(shape);
    }
    resident_seat_parts(shape, 0, false).map(|(_, state)| state)
}

/// The same of a GDP shape (NemoChonk Nano): a matrix a head and the convolution's past rows, for every layer its schedule
/// does not name as attending.
fn gdp_seat_state_bytes(shape: &tenta_device::plugin::repr::ModelShapeRepr) -> Option<u64> {
    let [attends, value, corrections, _] = shape.gdp;
    let key = shape
        .recurrence_key_heads
        .checked_mul(shape.recurrence_state)?;
    let rows = shape.recurrence_value_heads.checked_mul(value)?;
    let matrices = rows.checked_mul(shape.recurrence_state)?;
    let channels = key.checked_add(corrections.checked_mul(key.checked_add(rows)?)?)?;
    let past = shape
        .recurrence_conv_kernel
        .saturating_sub(1)
        .checked_mul(channels)?;
    let recurrent = shape.layers.checked_sub(u64::from(attends.count_ones()))?;
    matrices
        .checked_add(past)?
        .checked_mul(4)?
        .checked_mul(recurrent)
}

/// **The reserve a CPU-only graph server leaves the operating system** (S4-4(b), S4d E1):
/// provisional, until control S4-C45 measures the peak outside the account. It takes the place of
/// the host tier's 2 GiB reserve, which exists for pinned GPU spill a CPU server never holds.
const GRAPH_HOST_RESERVE_BYTES: u64 = 256 << 20;

/// **The limits of a graph server's one account, read once off the device it opened** (S4-4,
/// S4d E1; TF-P02-080 S6 packet §8 rule 4).
///
/// **One tier** (the CPU; Apple's unified memory): `room = min(device_free, MemAvailable − 256 MiB)
/// − driver_headroom`, and the one limit is the smaller of the room and the backend's graph class
/// quota, so the account's held arenas and host transients stay inside the class quota and inside
/// what the system can back. This is the ratified reading of E1 (PM, 2026-10-09).
///
/// **Two tiers** (AMD; decision S6-3): the **device** limit is `device_free − driver_headroom`,
/// capped by the class quota (a cap, not a reservation); the **host** limit keeps the S4 rule for
/// host memory, `min(host_free, MemAvailable) − 256 MiB` — the S4-4(b) reserve, not the host
/// tier's 2 GiB one, because a graph-only GPU process holds no pinned decoder spill — and is capped
/// by the same quota. Both are read once per device: a second reading would count the earlier
/// loads twice.
///
/// # Errors
/// An unread `MemAvailable` (`NotFound`): fail-closed, the server does not start rather than run
/// without its reserve. A report with neither one nor two tiers (`InvalidData`).
pub fn graph_limit_of_report(
    capabilities: &PlacementCapabilitiesRepr,
    memory: &SystemMemory,
    class_quota: u64,
) -> io::Result<crate::graph_charges::GraphAccountLimits> {
    let two_tiers = match capabilities.tier_count {
        PlacementCapabilitiesRepr::ONE_TIER => false,
        PlacementCapabilitiesRepr::TWO_TIERS => true,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("a placement report of {other} tiers: a device has one or two"),
            ));
        }
    };
    // Fail-closed (PM ruling on E1, 2026-10-09): without a `MemAvailable` reading there is no
    // reserve to keep, and a graph server does not start on the device's figure alone.
    let Some(available) = memory.available else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "the system's available memory was not read: a graph account keeps a 256 MiB host \
             reserve below MemAvailable and is not opened without it",
        ));
    };
    let system = available.saturating_sub(GRAPH_HOST_RESERVE_BYTES);
    if two_tiers {
        let device = capabilities
            .device_free
            .saturating_sub(capabilities.driver_headroom)
            .min(class_quota);
        let host = capabilities
            .host_free
            .min(available)
            .saturating_sub(GRAPH_HOST_RESERVE_BYTES)
            .min(class_quota);
        return Ok(crate::graph_charges::GraphAccountLimits {
            host,
            device: Some(device),
        });
    }
    let room = capabilities
        .device_free
        .min(system)
        .saturating_sub(capabilities.driver_headroom);
    Ok(crate::graph_charges::GraphAccountLimits {
        host: room.min(class_quota),
        device: None,
    })
}

/// **A written `--prefix-grid` a model with a recurrence can reuse a seat on** (Spark's FLA design review, 2026-11-21):
/// a seat that cannot rewind is reused whole, at a length on the live grid ([`crate::execute`]'s `reusable_of`), and the
/// next prompt pass starts there; the chunked delta rule's groups start at multiples of
/// [`tenta_schedule::DELTA_GROUP_TOKENS`], and a backend refuses a pass starting off one by name. So a grid that is a
/// multiple of it keeps every reused seat on a group origin; any other grid is refused here, by name, before a seat is
/// ever reused. `grid` zero is the backend's own narrowest chunk (a multiple of it on every backend). A model without a
/// recurrence takes any grid.
///
/// # Errors
///
/// `InvalidInput` naming the flag, the grid and the group.
pub fn admit_prefix_grid(grid: usize, recurrent: bool) -> io::Result<()> {
    if recurrent && grid != 0 && !grid.is_multiple_of(tenta_schedule::DELTA_GROUP_TOKENS) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "--prefix-grid {grid}: a model with a recurrence reuses a seat whole at a length on this grid and its next \
                 prompt pass starts there, which must be a multiple of {} (the chunked delta rule's group); write a \
                 multiple of it",
                tenta_schedule::DELTA_GROUP_TOKENS
            ),
        ));
    }
    Ok(())
}

/// **A weight split as the binary holds it** (the review of ced0971da: the plan's one split is handed to every reader):
/// made only from a split [`weights_split_of_reports`] answered, read and never built from figures, so the binary holds
/// a split only as the splitting door's answer, as it holds a floor (the split's own constructor stays unreachable from
/// the binary, which cannot name its type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedSplit(tenta_placement_host::WeightsSplit);

impl PlannedSplit {
    /// The split [`weights_split_of_reports`] answered, held.
    #[must_use]
    pub const fn of(split: tenta_placement_host::WeightsSplit) -> Self {
        Self(split)
    }

    /// The split itself, for the doors that read one ([`disk_tier_of_reports`], [`HostDemand::new`]).
    #[must_use]
    pub const fn split(self) -> tenta_placement_host::WeightsSplit {
        self.0
    }

    /// The bytes of the arena host memory will hold.
    #[must_use]
    pub const fn in_host(self) -> u64 {
        self.0.in_host()
    }
}

/// Prepare the host-only projection for a layered AMD model once per production.
/// The producer has decoded the resident metadata under this manifest. Verify the
/// load's binding before retaining only the table and slot geometry. The projection
/// is for the host stores and allowances, never a new weight ask for the device.
///
/// # Errors
/// A mismatched production, invalid destination layout, or inconsistent placement.
pub fn layered_host_demand(
    produced: &crate::producer::ProducedManifest,
    manifest: (&[u8], tenta_device::plugin::repr::ContentHashRepr),
) -> io::Result<
    impl Fn(PlannedSplit, WeightsOnCard, &PlacementCapabilitiesRepr, bool) -> io::Result<PlannedSplit>
    + use<>,
> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid layered host placement");
    let address = manifest.1.to_hash().map_err(|_| invalid())?;
    if &address != produced.content_address()
        || produced.manifest().encode().map_err(|_| invalid())? != manifest.0
    {
        return Err(invalid());
    }
    let named = produced.metadata_address().ok_or_else(invalid)?;
    tenta_execution_artifact::metadata_named_by(manifest.0, (produced.metadata(), &named))
        .map_err(|_| invalid())?;
    let metadata = produced.resident_metadata();
    let (arena, start, row_bytes) = match (&metadata.muse_glimmer, &metadata.gemma4) {
        (Some(_), None) => {
            let (arena, _) =
                tenta_execution_artifact::muse_glimmer_layout(metadata).map_err(|_| invalid())?;
            (arena, arena, 0)
        }
        (None, Some(_)) => {
            let [_, table] =
                tenta_execution_artifact::gemma4_weight_parts(metadata).map_err(|_| invalid())?;
            (
                table.offset.checked_add(table.length).ok_or_else(invalid)?,
                table.offset,
                table.row_bytes,
            )
        }
        _ => return Err(invalid()),
    };
    let part = tenta_placement_host::GatherPart { start, row_bytes };
    let page = tenta_placement_host::SPILL_PAGE;
    let slot =
        tenta_execution_artifact::layered_slot_bytes(metadata, page).map_err(|_| invalid())?;
    Ok(
        move |planned: PlannedSplit,
              ask: WeightsOnCard,
              caps: &PlacementCapabilitiesRepr,
              fp8: bool| {
            let split = planned.split();
            if split.arena() != arena || caps.alignment != page || caps.prefill_chunk_positions == 0
            {
                return Err(invalid());
            }
            let fit = match ask {
                WeightsOnCard::Fit => {
                    Some(NonZeroU64::new(caps.allocation_granule).ok_or_else(invalid)?)
                }
                WeightsOnCard::AtMost(bytes) if bytes.min(arena) == split.on_device() => None,
                WeightsOnCard::Whole if split.on_device() == arena => None,
                _ => return Err(invalid()),
            };
            part.layered_host_split(
                split,
                caps.prefill_chunk_positions,
                if fp8 { 0 } else { slot },
                fit,
            )
            .map(PlannedSplit::of)
            .ok_or_else(invalid)
        },
    )
}

/// **Where the backend's weight fit will put one model's weights, predicted from the reports it
/// answered before the load** (the NVMe tier's slice N1).
///
/// The fit divides what the card has once the engine's working set is open — under a budget, the
/// budget less what the engine is charged for that working set, which the backend reports to the
/// byte — less the reported headroom and the smallest cache a server answers in, which is the
/// floor's own cache from the same block report ([`budget_floor_of_reports`]), and keeps whole
/// granules of the weights on the card. The rest is in host memory. With no budget the card's
/// figure is the report's `device_free` less the most the working set could be charged (each
/// allocation a granule past its ledger bytes), so the prediction is a bound there: at least the
/// host memory the fit will use. `arena` is the weight arena the backend cuts — the end of the
/// manifest's last weights record, `plan::arena_of`'s figure — and not the resident image, which
/// also counts the constants and the metadata the card never holds in the arena.
///
/// `state_record` is what the smallest pool keeps beside its cache (the one rule of the host's unified arm,
/// `tenta`'s `one_budget_state_record`): under one byte budget a model with a recurrence holds one seat's state record
/// from its cut as a record of `P`, so the split leaves it on the card beside the smallest cache; zero for every other
/// pool (one in positions prices the state in its working set).
///
/// # Errors
///
/// What [`budget_floor_of_reports`] refuses of the same reports.
#[allow(clippy::too_many_arguments)]
pub fn weights_split_of_reports(
    capabilities: &PlacementCapabilitiesRepr,
    blocks: &KvBlockBytesRepr,
    working: &WorkingSetRepr,
    seats: usize,
    shape: WindowShape,
    arena: u64,
    ask: WeightsOnCard,
    pool: KvPoolSize,
    state_record: u64,
) -> io::Result<tenta_placement_host::WeightsSplit> {
    let (granule, cache) = smallest_cache_of_reports(capabilities, blocks, working, seats, shape)?;
    let cache = cache.saturating_add(state_record);
    // **What the card has once the working set is open**, at the least: the report's free bytes
    // less the most the working set could be charged, the runner's part included. Under a budget
    // the fit divides the budget less what the backend charges a budget for the working set, its
    // own figure; with none that charge is not read.
    let card_now = capabilities
        .device_free
        .saturating_sub(charged_working_set(working, granule.get()));
    Ok(tenta_placement_host::WeightsSplit::predicted(
        ask,
        pool,
        arena.saturating_sub(working.host_resident_weight_bytes),
        card_now,
        working.budgeted,
        granule,
        capabilities.driver_headroom,
        cache,
    ))
}

/// **The blocks a fitted pool would hold beside the working set `working` reports**, before any
/// load (TF-P02-026, the slot count a server derives): what the device has once that working set
/// is open — under a budget the budget less what the backend charges it for the working set, as the
/// weight fit reads it ([`weights_split_of_reports`]) — less the driver's headroom, the weights the
/// device keeps (`weights_on_device`, a split the caller predicted) and `held` bytes something else
/// will hold there (a planned drafter), in whole blocks of every cache layer, each half charged at
/// the granule. A pool the operator declared (`--kv-positions`) is its own blocks, at most what the
/// device leaves. A prediction for choosing a count; the backend fits the real pool at the seal.
///
/// # Errors
///
/// A backend that reports no allocation granule, no cache layer or a block of no bytes.
pub fn fitted_pool_blocks_of_reports(
    capabilities: &PlacementCapabilitiesRepr,
    blocks: &KvBlockBytesRepr,
    working: &WorkingSetRepr,
    weights_on_device: u64,
    held: u64,
    pool: KvPoolSize,
) -> io::Result<u64> {
    let disagree = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
    let granule = NonZeroU64::new(capabilities.allocation_granule)
        .ok_or_else(|| disagree("a backend that reports no allocation granule"))?;
    let per_block = blocks
        .key_bytes_per_block
        .saturating_add(blocks.value_bytes_per_block);
    if per_block == 0 || blocks.cache_layers == 0 {
        return Err(disagree("a pool block of no bytes or no cache layer"));
    }
    let card_now = capabilities
        .device_free
        .saturating_sub(charged_working_set(working, granule.get()));
    let available = match pool {
        KvPoolSize::FitBudget(budget) => card_now.min(budget.saturating_sub(working.budgeted)),
        KvPoolSize::FitDevice | KvPoolSize::Whole | KvPoolSize::Positions(_) => card_now,
    };
    let per_layer = available
        .saturating_sub(capabilities.driver_headroom)
        .saturating_sub(weights_on_device)
        .saturating_sub(held)
        / blocks.cache_layers;
    let room = blocks_a_layer_holds(blocks, granule, per_layer);
    Ok(match pool {
        KvPoolSize::Positions(positions) => {
            let declared = (positions as u64).div_ceil(blocks.block_positions.max(1));
            declared.min(room)
        }
        KvPoolSize::FitDevice | KvPoolSize::FitBudget(_) | KvPoolSize::Whole => room,
    })
}

/// **The one byte budget `P` a device leaves for everything a sequence holds** (ABI 50, the memory plan's section 3.5), before
/// any load: what the device has once the working set the backend reports (priced under the `pool-accounting` role, so
/// constant in the seats) is open, less the driver's headroom, the weights the device keeps (`weights_on_device`) and `held`
/// bytes something else will hold there (a planned drafter, a tower). The arenas' granule slack is the backend's to charge
/// inside `P`, so none is taken off here. A prediction the backend holds itself to at every map.
#[must_use]
pub fn one_budget_of_reports(
    capabilities: &PlacementCapabilitiesRepr,
    working: &WorkingSetRepr,
    weights_on_device: u64,
    held: u64,
) -> u64 {
    let charged = NonZeroU64::new(capabilities.allocation_granule)
        .map_or(working.bytes, |granule| {
            charged_working_set(working, granule.get())
        });
    capabilities
        .device_free
        .saturating_sub(charged)
        .saturating_sub(capabilities.driver_headroom)
        .saturating_sub(weights_on_device)
        .saturating_sub(held)
}

/// **What a working set is charged on its card**: the backend's own budget figure where it prices more than the bytes
/// (it counts its allocations' rounding itself, as AMD's does: AMD's H1 of 2026-11-16, a granule an allocation added
/// on top of it was 63 MB charged twice on one R9700), else the bytes with a granule an allocation past them, never the
/// smaller (a backend whose budget figure says less than its bytes is charged its bytes, the 4090's field result of
/// 2026-11-12).
#[must_use]
pub fn charged_working_set(working: &WorkingSetRepr, granule: u64) -> u64 {
    if working.budgeted > working.bytes {
        return working.budgeted;
    }
    working
        .allocations
        .saturating_mul(granule)
        .saturating_add(working.bytes)
}

/// **The host allowance each model hands its fitted pool, off the device report the backend
/// answered before the load and the system's reading** (the slice after TF-P02-068 phase C item 2,
/// slice D2; the NVMe tier's slice N1) — or the refusal of a model whose weights card and host
/// memory cannot hold.
///
/// `tenta_placement_host::divided_host_allowances` over [`host_tier_of_report`]'s tier and the
/// report's own driver headroom; the rule is re-exported nowhere. One model is one demand: with
/// nothing declared it is handed the one-model default.
///
/// # Errors
///
/// What the rule refuses: a model whose weights pass its host budget or the tier, or a declared
/// allowance past what its host budget leaves.
pub fn divided_host_allowances_of_report(
    capabilities: &PlacementCapabilitiesRepr,
    memory: &SystemMemory,
    demands: &[HostDemand],
) -> io::Result<Vec<u64>> {
    tenta_placement_host::divided_host_allowances(
        host_tier_of_report(capabilities, memory),
        capabilities.driver_headroom,
        demands,
    )
}

/// **What a spill leaves free on its filesystem** (ADR-0040 §3): one gibibyte of what the
/// filesystem reports free is never counted as the disk tier's, so neither the spill nor anything
/// else writing there meets a full disk because a model was placed.
pub const SPILL_FREE_RESERVE: u64 = 1 << 30;

/// **The directory a disk tier's spill file is made in** (ADR-0040; disposition decision 6): the
/// operator's `--spill-dir`, which must be an existing directory, or by default
/// `$XDG_CACHE_HOME/tentaforge/spill` (`~/.cache/tentaforge/spill` when that variable is not set),
/// made if it is not there. Always absolute, and the path the backend is handed is this one.
///
/// **A policy input, never authority** (ADR-0031): the backend makes an unnamed file in it or
/// refuses, and falls back to nowhere. Its free bytes ([`Self::free`]) are the disk ceiling the
/// host holds the spill to; that reading is descriptive and gates nothing but this model's disk.
#[derive(Clone, Debug)]
pub struct SpillDirectory {
    path: std::path::PathBuf,
    /// **The reading of the filesystem's free bytes**: the real one, `fs2::available_space`, unless
    /// a test names another (`with_free_reading`), so the decision past the host room is tested
    /// without the size of the disk the test happens to run on.
    available: fn(&std::path::Path) -> io::Result<u64>,
    /// **The most of the disk this tier may take** (`--nvme`, the owner's three tiers of 2026-11-21): the operator's NVMe
    /// ceiling less what the server's other disk tiers took of it; `None` for the filesystem's free bytes alone.
    ceiling: Option<u64>,
}

/// The filesystem's free bytes for `path`, as `fs2` reads them: the one real reading.
fn filesystem_available(path: &std::path::Path) -> io::Result<u64> {
    fs2::available_space(path)
}

impl SpillDirectory {
    /// **The spill directory**: `explicit`, resolved to an absolute path and required to be a
    /// directory, or the default, made if it is missing.
    ///
    /// # Errors
    ///
    /// A named directory that is not one, or a default that cannot be made or named.
    pub fn resolve(explicit: Option<&std::path::Path>) -> io::Result<Self> {
        let path = match explicit {
            Some(path) => std::fs::canonicalize(path).map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("--nvme-dir {}: {error}", path.display()),
                )
            })?,
            None => {
                let base = std::env::var_os("XDG_CACHE_HOME")
                    .map(std::path::PathBuf::from)
                    .filter(|path| path.is_absolute())
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .map(std::path::PathBuf::from)
                            .filter(|home| home.is_absolute())
                            .map(|home| home.join(".cache"))
                    })
                    .ok_or_else(|| {
                        io::Error::other(
                            "neither XDG_CACHE_HOME nor HOME names an absolute directory for the \
                             spill file",
                        )
                    })?;
                let path = base.join("tentaforge").join("spill");
                std::fs::create_dir_all(&path).map_err(|error| {
                    io::Error::new(
                        error.kind(),
                        format!("the spill directory {}: {error}", path.display()),
                    )
                })?;
                std::fs::canonicalize(&path)?
            }
        };
        if !path.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("the spill directory {} is not a directory", path.display()),
            ));
        }
        Ok(Self {
            path,
            available: filesystem_available,
            ceiling: None,
        })
    }

    /// **The same directory held to `bytes`** of the disk (`--nvme`'s share for this tier): its free reading is never past it.
    #[must_use]
    pub fn held_to(self, bytes: u64) -> Self {
        Self {
            ceiling: Some(bytes),
            ..self
        }
    }

    /// **The same directory read through `available`** for its free bytes: a test's fixed figure
    /// in place of the filesystem's.
    #[cfg(test)]
    #[must_use]
    fn with_free_reading(self, available: fn(&std::path::Path) -> io::Result<u64>) -> Self {
        Self { available, ..self }
    }

    /// The directory, absolute.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// **What the spill may take of the filesystem it is on**, read now: what the filesystem has
    /// free for this user, less [`SPILL_FREE_RESERVE`] (design §4.4, "statvfs free space less a
    /// reserve"), so a spill never fills the disk it shares — by default the home filesystem — to
    /// its last byte.
    ///
    /// # Errors
    ///
    /// The filesystem's refusal to say.
    pub fn free(&self) -> io::Result<u64> {
        let free = (self.available)(&self.path)?.saturating_sub(SPILL_FREE_RESERVE);
        Ok(self.ceiling.map_or(free, |ceiling| free.min(ceiling)))
    }

    /// **The tiers a host sets on the load** for a disk tier decided before it (ADR-0040): the
    /// host ceiling, the free bytes as the disk ceiling, and this directory.
    ///
    /// # Errors
    ///
    /// A directory the ABI cannot carry: not UTF-8, or longer than its capacity.
    pub fn tiers(&self, tier: tenta_placement_host::DiskTier) -> io::Result<WeightTiersRepr> {
        let text = self.path.to_str().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("the spill directory {} is not UTF-8", self.path.display()),
            )
        })?;
        WeightTiersRepr::with_disk(tier.host_ceiling(), tier.disk_free(), text).map_err(|refusal| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("the spill directory {text} cannot cross the ABI: {refusal}"),
            )
        })
    }
}

/// **The host bytes a pool of `seats` seats over `positions` positions costs**, off the block report
/// a backend answered (ADR-0040): `seats` regions of `positions` and a prefill chunk of padding,
/// in whole blocks, each half of each cache layer charged at the reported granule. The share of
/// a declared window a disk tier leaves the pool before the weights take the rest.
///
/// # Errors
///
/// What [`budget_floor_of_reports`] refuses of the same reports.
pub fn pool_bytes_of_reports(
    capabilities: &PlacementCapabilitiesRepr,
    blocks: &KvBlockBytesRepr,
    working: &WorkingSetRepr,
    seats: usize,
    positions: usize,
    shape: WindowShape,
) -> io::Result<u64> {
    let (granule, _) = smallest_cache_of_reports(capabilities, blocks, working, seats, shape)?;
    let per_seat = positions
        .saturating_add(shape.prefill_chunk())
        .div_ceil(shape.block_positions().max(1));
    let count = u64::try_from(per_seat.saturating_mul(seats.max(1))).unwrap_or(u64::MAX);
    let charge = |per_block: u64, slack: u64| {
        per_block
            .saturating_mul(count)
            .saturating_add(slack)
            .div_ceil(granule.get())
            .saturating_mul(granule.get())
    };
    Ok(charge(blocks.key_bytes_per_block, blocks.key_slack_bytes)
        .saturating_add(charge(
            blocks.value_bytes_per_block,
            blocks.value_slack_bytes,
        ))
        .saturating_mul(blocks.cache_layers))
}

/// **Whether one model streams from disk, off the reports its backend answered before the load**
/// (ADR-0040): `tenta_placement_host::disk_tier` over the model's host room — its host budget, or
/// the host tier ([`host_tier_of_report`]) less the reported headroom, less its prefix store in
/// either case — the pool's share of it, and the window and resident bytes the backend reported
/// for its shape and manifest.
///
/// The spill directory is resolved (`spill`) and its free bytes read only after the model needs
/// disk and its resident bytes fit beside the window. A backend that reported no window is no disk
/// tier (`Ok(None)`), and the host's division refuses as before the disk was a tier.
///
/// **The streaming window is the NVMe tier's transport** (the owner's three tiers, D1, the
/// coordinator's ruling of 2026-11-22): on a device with a host tier, where `window_room` names
/// `(remainder, now)` (the host memory `--ram`'s ceiling leaves of what was available at the start,
/// less every other plan's window placed there, and the system's reading now), the window stands
/// beside the room the weights and the pool take under `--ram`, held to the smaller of the remainder
/// and what the system holds now past that room (its own reading, never the backend's host figure) (the review of fa0960337, its High: a remainder
/// alone let two replicas place two windows in one, and a room bound by `now` passed it by the
/// window), and a window past it is refused by name (the host asks the backend's smallest window,
/// two staging slots, so none narrower exists). A written host budget keeps the window inside it, and
/// `None` keeps it inside the room. One memory carves it from the device's as before.
///
/// # Errors
///
/// What the rule refuses, naming every figure, a window past `window_room`, and a spill directory
/// that cannot be resolved or read.
#[allow(clippy::too_many_arguments)]
pub fn disk_tier_of_reports(
    name: &str,
    capabilities: &PlacementCapabilitiesRepr,
    memory: &SystemMemory,
    split: tenta_placement_host::WeightsSplit,
    window: Option<&StreamingWindowRepr>,
    host_budget: Option<u64>,
    parked_prefixes: u64,
    pool: u64,
    window_room: Option<(u64, SystemMemory)>,
    spill: impl FnOnce() -> io::Result<SpillDirectory>,
) -> io::Result<Option<(tenta_placement_host::DiskTier, SpillDirectory)>> {
    let Some(window) = window else {
        return Ok(None);
    };
    // **One memory and the disk** (the ADR-0040 amendment of 2026-10-06): no host tier, so the
    // window and the tail group 19 answered are charged against the one memory the resident
    // weights and the pool are placed in (`WeightsSplit::carved`), every weight past it streams,
    // the window and the tail are the whole "host" ceiling, and the pool keeps nothing of it — the
    // fit already charged the pool to that memory. A host budget bounds a tier that is not there.
    let (split, room, pool, beside) = if capabilities.tier_count
        == PlacementCapabilitiesRepr::ONE_TIER
    {
        if split.in_host() == 0 {
            return Ok(None);
        }
        let refuse = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
        if let Some(budget) = host_budget {
            return Err(refuse(format!(
                "model `{name}` names a host budget of {budget} bytes, and its device has one \
                 memory and no host tier for a budget to bound. Nothing was loaded. Bound the \
                 device instead"
            )));
        }
        let carve = window.window_bytes.saturating_add(window.resident_bytes);
        let carved = split.carved(carve).ok_or_else(|| {
            refuse(format!(
                "model `{name}` does not fit memory and disk together: its device's one memory \
                 keeps {} bytes of the weights, and streaming them from disk needs {} for the \
                 window and {} for the weights that never stream in that same memory. Nothing was \
                 loaded",
                split.on_device(),
                window.window_bytes,
                window.resident_bytes,
            ))
        })?;
        (carved, carve, 0, 0)
    } else {
        let room = match host_budget {
            Some(budget) => budget,
            None => host_tier_of_report(capabilities, memory)
                .usable()
                .saturating_sub(capabilities.driver_headroom),
        }
        .saturating_sub(parked_prefixes);
        if split.in_host() <= room {
            return Ok(None);
        }
        // (what the system holds now past the room: its own reading, never the backend's host figure, which caps the tier
        // and may set the room itself, a GTT less than the host has; the review of d36b74dab, its High: read off the
        // backend's figure the bound was zero wherever that figure set the room, and every window was refused)
        // (and what the room does not count but the host holds beside it: the tier's reserve, the driver's headroom and
        // the pinned stores and staging, the pageable stores taken off `now` by the caller; the review of 47b159b3e)
        let left = window_room.map(|(remainder, now)| {
            // (the tier's reserve, `HOST_RESERVE`, through the host tier's own door)
            let beside_the_room = host_tier_of_report(capabilities, &now)
                .reserve()
                .saturating_add(capabilities.driver_headroom)
                .saturating_add(parked_prefixes);
            now.available().map_or(remainder, |now| {
                remainder.min(now.saturating_sub(beside_the_room).saturating_sub(room))
            })
        });
        let beside = match left {
            None => 0,
            // a written host budget holds the window inside it
            Some(_) if host_budget.is_some() => 0,
            Some(left) if window.window_bytes <= left => window.window_bytes,
            Some(left) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "model `{name}` streams its weights from disk through a window of {} bytes in host \
                         memory, the NVMe tier's transport, and the host memory left beside --ram (what its \
                         ceiling leaves of what was available at the start, less every other window placed \
                         there, and no more than the host holds now past the room) is {left} bytes; the window \
                         is the backend's smallest (two \
                         staging slots), so none narrower fits. Nothing was loaded. Lower --ram, or free host \
                         memory",
                        window.window_bytes
                    ),
                ));
            }
        };
        (split, room, pool, beside)
    };
    let mut directory = None;
    let decided = tenta_placement_host::disk_tier(
        name,
        split,
        room,
        pool,
        window.window_bytes,
        window.resident_bytes,
        window.unit_bytes,
        window.units,
        beside,
        || {
            let selected = spill()?;
            let free = selected.free()?;
            directory = Some(selected);
            Ok(Some(free))
        },
    )?;
    Ok(decided.zip(directory))
}

/// **A device probe, from the two placement reports a backend answered around one allocation**
/// (TF-P02-068 phase C, slice S6): the device's report with nothing held, `held` bytes the host
/// then held on it through the memory group, and the report read while it held them.
///
/// The figures of a `tenta placement` line for a device on which no model is placed: the named part
/// is the allocation, charged at the device's granule, and the whole is the drop of the device's
/// own free figure across every tier it reports. **The door refuses two reports that do not
/// describe one device** — another tier count, total, granule, alignment, headroom or pool block —
/// because a drop between two devices is not a drop. The probe's type is not re-exported: the
/// binary holds one only as this door's answer.
///
/// # Errors
///
/// `InvalidData` when the two reports describe different devices or a tier's free bytes do not add
/// up in sixty-four bits; what `tenta_placement_host::DeviceProbe::of` refuses (nothing held, no
/// granule).
pub fn device_probe_of_reports(
    idle: &PlacementCapabilitiesRepr,
    held: u64,
    while_held: &PlacementCapabilitiesRepr,
) -> io::Result<tenta_placement_host::DeviceProbe> {
    let disagree = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
    let device = |report: &PlacementCapabilitiesRepr| {
        (
            report.tier_count,
            report.device_total,
            report.host_total,
            report.allocation_granule,
            report.alignment,
            report.driver_headroom,
            report.block_positions,
        )
    };
    if device(idle) != device(while_held) {
        return Err(disagree(
            "the two placement reports describe different devices, so what dropped between them \
             is not what one device counted",
        ));
    }
    let free = |report: &PlacementCapabilitiesRepr| {
        report
            .device_free
            .checked_add(report.host_free)
            .ok_or_else(|| disagree("a device whose free bytes do not add up in sixty-four bits"))
    };
    tenta_placement_host::DeviceProbe::of(
        free(idle)?,
        free(while_held)?,
        held,
        idle.allocation_granule,
    )
}

/// **The weights a backend keeps in host memory, as the host will count them** (ABI 33,
/// `WorkingSetRepr::host_resident_weight_bytes`): the backend's statement `claimed`, held to what the
/// manifest says is there. `embedding` is the manifest's `token_embd.weight` as `(encoding, length)`; only a BF16
/// resident embedding ([`BF16_RESIDENT`]) or one stored as ggml K-quant rows (Q4_K 3 and 7, Q6_K 4 and 8, Q5_K
/// [`Q5_K_RESIDENT`]: the NVIDIA engine keeps those in host memory too, a row of raw blocks a token; raw `Q8_0`, fixed
/// code 9, as a `qwen4-exp` GGUF stores it, which NVIDIA's stream engine keeps on the host) can be the
/// host-resident part, so any other encoding, or none, counts nothing, and a claim above the embedding's bytes counts the embedding. The clamp errs only toward counting the
/// weights on the card: a backend that over-claims, or a worker that did not get the variable the backend reads,
/// can make the host over-count the card, never under-count it.
#[must_use]
pub fn host_resident_counted(claimed: u64, embedding: Option<(u32, u64)>) -> u64 {
    match embedding {
        Some((BF16_RESIDENT | 3 | 4 | 7 | 8 | 9 | Q5_K_RESIDENT, length)) => claimed.min(length),
        _ => 0,
    }
}

/// **What the host counts of the weights a backend reports it keeps in host memory** (ABI 33), for the model whose
/// encoded manifest is `manifest`: the report refused by name when it states more than the manifest's weight arena
/// ([`WorkingSetRepr::admit_host_resident_beside`]), otherwise [`host_resident_counted`] over the manifest's
/// `token_embd.weight`. A manifest that cannot be decoded counts nothing.
///
/// # Errors
///
/// `InvalidData` when the report states more host-resident weight than the arena holds.
pub fn host_resident_of_report(working: &WorkingSetRepr, manifest: &[u8]) -> io::Result<u64> {
    let Ok(manifest) = tenta_execution_artifact::ExecutionManifest::decode(manifest) else {
        return Ok(0);
    };
    let arena = manifest
        .tensors
        .iter()
        .filter(|tensor| tensor.span == 0)
        .map(|tensor| tensor.offset.saturating_add(tensor.length))
        .max()
        .unwrap_or(0);
    working.admit_host_resident_beside(arena).map_err(|refusal| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "the backend reports {} bytes of weights kept in host memory beside a weight arena of {arena}: {refusal:?}",
                working.host_resident_weight_bytes
            ),
        )
    })?;
    let embedding = manifest
        .tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .map(|tensor| (tensor.encoding, tensor.length));
    Ok(host_resident_counted(
        working.host_resident_weight_bytes,
        embedding,
    ))
}

#[cfg(test)]
mod tests {
    use super::{PlacementReportRepr, WindowShape, served_window_of_report};

    /// **The serving layer's padding is `admission_padding`** (the review of 9289c37eb): `tenta` sizes a host store by
    /// `window_reach(window, admission_padding(0, chunk))` and the prefix spills keep `window_reach(window,
    /// opening_padding(executor, chunk))` free, whose rule is `least_chunk_or`; the two are one for an engine that
    /// declares its least chunk and one that declares none.
    ///
    /// **Mutation.** Answer the declared chunk alone in `least_chunk_or`: the case of zero fails.
    #[test]
    fn the_serving_padding_is_the_admission_padding() {
        for chunk in [128, 512, 2048] {
            let shape = std::num::NonZeroUsize::new(chunk)
                .map(|chunk| WindowShape::new(chunk, chunk))
                .expect("a chunk");
            for declared in [0, 64, 128, 256] {
                assert_eq!(
                    crate::execute::least_chunk_or(declared, chunk),
                    super::admission_padding(declared, shape),
                    "{declared} at a chunk of {chunk}"
                );
                assert_eq!(
                    crate::execute::window_reach(
                        32_768,
                        crate::execute::least_chunk_or(declared, chunk)
                    ),
                    crate::execute::window_reach(32_768, super::admission_padding(declared, shape)),
                );
            }
        }
    }
    use std::num::NonZeroUsize;

    fn shape() -> WindowShape {
        WindowShape::new(
            NonZeroUsize::new(16).expect("a block"),
            NonZeroUsize::new(256).expect("a chunk"),
        )
    }

    fn report(blocks: u64, fitted: bool) -> PlacementReportRepr {
        PlacementReportRepr {
            struct_size: std::mem::size_of::<PlacementReportRepr>(),
            blocks,
            free: blocks,
            cache_bytes: 0,
            asked_kind: if fitted { 2 } else { 1 },
            asked_reserved: 0,
            asked_value: 0,
            fitted_present: u32::from(fitted),
            card_free_present: 0,
            kfd_available: 0,
            card_free: 0,
            fitted_to_present: 0,
            reserved: 0,
            fitted_to: 0,
            store_blocks: 0,
            store_free: 0,
            leaving: 0,
        }
    }

    /// **The door reads both figures off the report, and nothing else.**
    ///
    /// **Mutation.** Take the report's `free` for its `blocks`, treat every pool as fitted or none
    /// as fitted, or saturate a count that does not fit a `usize` to anything but the largest one:
    /// this fails.
    #[test]
    fn the_window_is_read_off_the_pool_the_backend_reported() {
        let mut short = report(256, true);
        short.free = 1024;
        assert_eq!(
            served_window_of_report(4096, &short, 128, shape())
                .expect("a narrowed window")
                .get(),
            4096 - 128,
            "the blocks the report holds, not the blocks it has free"
        );
        assert_eq!(
            served_window_of_report(4096, &report(64, false), 128, shape())
                .expect("a declared pool")
                .get(),
            4096,
            "a pool the report says was not fitted is not narrowed"
        );
        let refused = served_window_of_report(32768, &report(10, true), 128, shape())
            .expect_err("160 positions");
        assert!(
            refused.to_string().contains("holds 160 positions"),
            "{refused}"
        );
        assert_eq!(
            served_window_of_report(4096, &report(u64::MAX, true), 128, shape())
                .expect("every block a u64 can count")
                .get(),
            4096
        );
    }

    #[test]
    #[ignore = "reads the retained Muse 30B Q4_K and Gemma 4 E2B GGUFs without opening a device"]
    fn authenticated_layered_host_demands_follow_the_load_geometry() {
        use super::{KvPoolSize, PlannedSplit, WeightsOnCard, layered_host_demand};
        use crate::producer::ManifestProducer;
        use tenta_device::plugin::repr::ContentHashRepr;
        let schema = ManifestProducer::decoder_binding_schema().unwrap();
        for (muse, file) in [
            (
                true,
                "meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            ),
            (false, "bench/gemma-4-E2B_q4_0-it.gguf"),
        ] {
            let path = std::path::Path::new(tenta_test_models::path(file));
            let mut original = crate::model::ModelAdmissionBody::prepare();
            assert!(crate::model::AdmittedModel::admit(&mut original, path));
            let model = original.model().unwrap();
            let produced = if muse {
                ManifestProducer::produce_muse_glimmer(model, &schema)
            } else {
                ManifestProducer::produce(model, &schema)
            }
            .unwrap();
            let wire = produced.manifest().encode().unwrap();
            let address = ContentHashRepr::of(produced.content_address()).unwrap();
            assert!(layered_host_demand(&produced, (&wire, ContentHashRepr::ZERO)).is_err());
            assert!(layered_host_demand(&produced, (&wire[1..], address)).is_err());
            let project = layered_host_demand(&produced, (&wire, address)).unwrap();
            let metadata = produced.resident_metadata();
            let (arena, edge) = if muse {
                (15_667_531_776, 15_667_531_776)
            } else {
                let [_, table] = tenta_execution_artifact::gemma4_weight_parts(metadata).unwrap();
                assert!(table.length > 0);
                (table.offset + table.length, table.offset)
            };
            let caps = capabilities();
            let split = |held| {
                PlannedSplit::of(
                    super::weights_split_of_reports(
                        &caps,
                        &qwen_blocks(),
                        &qwen_working(),
                        1,
                        shape(),
                        arena,
                        WeightsOnCard::AtMost(held),
                        KvPoolSize::FitDevice,
                        0,
                    )
                    .unwrap(),
                )
            };
            let slots = 2 * tenta_execution_artifact::layered_slot_bytes(metadata, 4096).unwrap();
            if muse {
                assert_eq!(slots, 544_407_552);
            }
            for held in [
                slots - 1,
                slots,
                slots + 4096,
                edge - 4096,
                edge,
                arena - 1,
                arena,
            ] {
                let logical = split(held);
                let ask = WeightsOnCard::AtMost(held);
                let kept = if held >= arena {
                    arena
                } else {
                    (held - held % 4096).min(edge)
                };
                for fp8 in [true, false] {
                    let host = project(logical, ask, &caps, fp8).unwrap();
                    let stage = if !fp8 && kept > slots && kept < edge {
                        slots
                    } else {
                        0
                    };
                    assert_eq!(
                        host.in_host(),
                        if kept == arena {
                            0
                        } else {
                            arena.next_multiple_of(4096) - kept + stage
                        }
                    );
                    assert_eq!(logical.in_host(), arena - held);
                }
            }
            assert!(project(split(0), WeightsOnCard::Whole, &caps, false).is_err());
        }
    }

    fn capabilities() -> super::PlacementCapabilitiesRepr {
        super::PlacementCapabilitiesRepr {
            struct_size: std::mem::size_of::<super::PlacementCapabilitiesRepr>(),
            tier_count: super::PlacementCapabilitiesRepr::TWO_TIERS,
            reserved: 0,
            device_free: 30 << 30,
            device_total: 32 << 30,
            host_free: 30 << 30,
            host_total: 32 << 30,
            allocation_granule: 2 << 20,
            alignment: 4096,
            driver_headroom: 512 << 20,
            block_positions: 16,
            prefill_chunk_positions: 256,
        }
    }

    /// `qwen38-27b`'s half-precision block, as `backends/amd` reports it: sixteen attention layers,
    /// 32 KiB a block a half and sixteen rows of slack.
    fn qwen_blocks() -> super::KvBlockBytesRepr {
        super::KvBlockBytesRepr {
            struct_size: std::mem::size_of::<super::KvBlockBytesRepr>(),
            key_encoding: super::KvBlockBytesRepr::ENCODING_FP16,
            value_encoding: super::KvBlockBytesRepr::ENCODING_FP16,
            block_positions: 16,
            cache_layers: 16,
            key_bytes_per_block: 16 * 2048,
            value_bytes_per_block: 16 * 2048,
            key_slack_bytes: 16 * 2048,
            value_slack_bytes: 16 * 2048,
            most_pool_bytes: 0,
        }
    }

    fn qwen_working() -> super::WorkingSetRepr {
        super::WorkingSetRepr {
            struct_size: std::mem::size_of::<super::WorkingSetRepr>(),
            allocations: 35,
            bytes: 512_950_272,
            budgeted: 513_802_240,
            host_resident_weight_bytes: 0,
            host_held_bytes: 0,
            ..super::WorkingSetRepr::UNWRITTEN
        }
    }

    /// **The weights a split keeps on the device leave the pool the smallest serving cache it reserved, to the
    /// block** (the Mac's serve of Bielik 7B at `--vram 3GiB`, 2026-11-21: a block of 2,621,440 B over 32 layers,
    /// each half a layer 40,960 B a block, the granule 16 KiB, and the smallest pool a server answers in 64 blocks:
    /// the weights were placed to leave exactly those 64 blocks, and the fit, taking two whole granules off every
    /// layer, counted 63; older than the one-shot ceiling, `serve` was refused the same way). The reserve and the
    /// fit are now one charge.
    ///
    /// **Mutation.** Take two granules off every layer again: 63.
    #[test]
    fn a_split_leaves_the_pool_the_smallest_serving_cache_it_reserved() {
        let blocks = super::KvBlockBytesRepr {
            struct_size: std::mem::size_of::<super::KvBlockBytesRepr>(),
            key_encoding: super::KvBlockBytesRepr::ENCODING_FP16,
            value_encoding: super::KvBlockBytesRepr::ENCODING_FP16,
            block_positions: 16,
            cache_layers: 32,
            key_bytes_per_block: 40_960,
            value_bytes_per_block: 40_960,
            key_slack_bytes: 0,
            value_slack_bytes: 0,
            most_pool_bytes: 0,
        };
        let granule = std::num::NonZeroU64::new(16 << 10).expect("a granule");
        // the 64 blocks a server answers in, charged as the split reserves them, then one layer's share of it
        let reserved = 64 * (40_960 + 40_960) * 32;
        assert_eq!(reserved, 167_772_160);
        assert_eq!(
            super::blocks_a_layer_holds(&blocks, granule, reserved / 32),
            64
        );
        // a byte less than a layer's share is a block less; a granule's rounding is charged where it is there
        assert_eq!(
            super::blocks_a_layer_holds(&blocks, granule, reserved / 32 - 1),
            63
        );
        let odd = super::KvBlockBytesRepr {
            key_slack_bytes: 1,
            value_slack_bytes: 1,
            most_pool_bytes: 0,
            ..blocks
        };
        assert_eq!(
            super::blocks_a_layer_holds(&odd, granule, reserved / 32),
            63
        );
        assert_eq!(
            super::blocks_a_layer_holds(&odd, granule, reserved / 32 + 2 * (16 << 10)),
            64
        );
    }

    /// **The pool a slot count leaves is what the card holds past the working set, the headroom,
    /// the weights and a held drafter, in whole blocks of every layer** (TF-P02-026). One block of
    /// `qwen_blocks` is 64 KiB a layer, sixteen layers.
    ///
    /// **Mutation caught:** the working set, the headroom, the weights or the held bytes not taken
    /// off; a budget not binding; a declared pool raised past its own blocks.
    #[test]
    fn the_pool_a_slot_count_leaves_is_read_off_the_reports() {
        use super::KvPoolSize;
        let caps = capabilities();
        let blocks = qwen_blocks();
        let working = qwen_working();
        let granule = 2_u64 << 20;
        let most = super::charged_working_set(&working, granule);
        let per_block = blocks.key_bytes_per_block + blocks.value_bytes_per_block;
        // the most blocks whose two halves, each with its slack and rounded up to the granule as the device
        // charges them, fit a layer's share: the exact inverse of the cache's charge (it took two whole granules
        // off every layer before 2026-11-21, a block or two short where the halves were granule multiples)
        let expect = |available: u64, weights: u64, held: u64| {
            let per_layer = (available - (512 << 20) - weights - held) / 16;
            let charged = |bytes: u64| bytes.div_ceil(granule) * granule;
            (0..=per_layer / per_block)
                .rev()
                .find(|count| {
                    charged(blocks.key_bytes_per_block * count + blocks.key_slack_bytes)
                        + charged(blocks.value_bytes_per_block * count + blocks.value_slack_bytes)
                        <= per_layer
                })
                .unwrap_or(0)
        };
        let weights = 12 << 30;
        let fitted = |held, pool| {
            super::fitted_pool_blocks_of_reports(&caps, &blocks, &working, weights, held, pool)
                .expect("a pool")
        };
        let device = expect((30 << 30) - most, weights, 0);
        assert_eq!(fitted(0, KvPoolSize::FitDevice), device);
        assert_eq!(
            fitted(1 << 30, KvPoolSize::FitDevice),
            expect((30 << 30) - most, weights, 1 << 30),
            "a held drafter comes off the pool"
        );
        assert!(fitted(1 << 30, KvPoolSize::FitDevice) < device);
        // a budget binds below the card: the budget less what the backend charges it
        let budget = 20_u64 << 30;
        assert_eq!(
            fitted(0, KvPoolSize::FitBudget(budget)),
            expect(budget - working.budgeted, weights, 0)
        );
        // a declared pool is its own blocks, and no more than the card leaves
        assert_eq!(fitted(0, KvPoolSize::Positions(16 * 100)), 100);
        assert_eq!(fitted(0, KvPoolSize::Positions(usize::MAX / 2)), device);
        // more working set, fewer blocks: the slot count's whole trade
        let wider = super::WorkingSetRepr {
            bytes: working.bytes + (4 << 30),
            ..working
        };
        assert!(
            super::fitted_pool_blocks_of_reports(
                &caps,
                &blocks,
                &wider,
                weights,
                0,
                KvPoolSize::FitDevice
            )
            .expect("a pool")
                < device
        );
    }

    /// **The floor is read off the three reports, term by term** (ADR-0039): what a budget is
    /// charged for the working set, the reported headroom, the smallest serving cache in the
    /// reported block at the reported granule, and the weights as charged for an engine that keeps
    /// them whole.
    ///
    /// **Mutation.** Take the working set's ledger bytes for its budgeted charge, drop the padding
    /// from the cache, charge the cache at the page, or count the weights uncharged: this fails.
    #[test]
    fn the_floor_is_read_off_the_reports_the_backend_answered() {
        let floor = super::budget_floor_of_reports(
            &capabilities(),
            &qwen_blocks(),
            &qwen_working(),
            2,
            shape(),
            None,
            0,
        )
        .expect("a floor");
        // Two seats of a chunk and its padding: 64 blocks and 16 rows of slack is 65 blocks of
        // 32 KiB, 2.03 MiB a half, charged 4 MiB; two halves over sixteen layers is 128 MiB.
        let cache = 16 * 2 * (4_u64 << 20);
        assert_eq!(
            floor.bytes(),
            513_802_240 + (512 << 20) + cache,
            "the working set as a budget is charged for it, the headroom and the cache"
        );
        let resident = super::budget_floor_of_reports(
            &capabilities(),
            &qwen_blocks(),
            &qwen_working(),
            2,
            shape(),
            Some(4_499_484_673),
            0,
        )
        .expect("a floor");
        assert_eq!(
            resident.bytes(),
            513_802_240 + (512 << 20) + cache + 4_499_484_673_u64.next_multiple_of(2 << 20),
            "weights that stay on the device are charged at the granule"
        );
        assert!(floor.admit(floor.bytes(), "--vram-budget").is_ok());
        assert!(floor.admit(floor.bytes() - 1, "--vram-budget").is_err());
    }

    /// **Reports that do not describe one backend are refused**, never reconciled: a block of
    /// another size than the capabilities say, or than the window rule is written in, and a budget
    /// charged more for a working set than its allocations could cost at the reported granule.
    ///
    /// **Mutation.** Drop the block comparison against either, or the bound on the charge: this
    /// fails.
    #[test]
    fn a_floor_is_refused_from_reports_that_disagree() {
        let mut overcharged = qwen_working();
        overcharged.budgeted = overcharged.bytes + 35 * (2 << 20) + 1;
        assert!(
            super::budget_floor_of_reports(
                &capabilities(),
                &qwen_blocks(),
                &overcharged,
                2,
                shape(),
                None,
                0,
            )
            .is_err(),
            "a budget charged more than thirty-five allocations can cost"
        );
        overcharged.budgeted -= 1;
        assert!(
            super::budget_floor_of_reports(
                &capabilities(),
                &qwen_blocks(),
                &overcharged,
                2,
                shape(),
                None,
                0,
            )
            .is_ok(),
            "at the bound it is a charge the allocations could cost"
        );
        let mut odd = qwen_blocks();
        odd.block_positions = 32;
        let mut both = capabilities();
        both.block_positions = 32;
        // **A device that cuts no pool sizes nothing** (slice S6, ADR-0039's amendment): its report
        // says a block of zero positions, and a block report of sixteen beside it — the window
        // rule's own block — is not one of its pools (the review's R1-3).
        let mut no_pool = capabilities();
        no_pool.block_positions = 0;
        for (capabilities, blocks) in [(capabilities(), odd), (both, odd), (no_pool, qwen_blocks())]
        {
            let refusal = super::budget_floor_of_reports(
                &capabilities,
                &blocks,
                &qwen_working(),
                2,
                shape(),
                None,
                0,
            )
            .expect_err("a block the window rule is not written in");
            assert_eq!(refusal.kind(), std::io::ErrorKind::InvalidData);
        }
    }

    /// **The probe door reads both reports whole, every tier, and refuses two devices** (slice
    /// S6): a one-tier device whose free figure dropped by the charged granule is consistent; a
    /// drop on the host tier counts; a second report of another device — any of its seven
    /// describing figures moved — is refused, and so is a probe that held nothing.
    ///
    /// **Mutation.** Read one tier only, charge at other than the idle report's granule, or let a
    /// report of another device through: this fails.
    #[test]
    fn a_device_probe_is_read_off_two_reports_of_one_device() {
        use super::PlacementCapabilitiesRepr as Caps;
        let one_tier = Caps {
            tier_count: Caps::ONE_TIER,
            host_free: 0,
            host_total: 0,
            allocation_granule: 4096,
            block_positions: 0,
            ..capabilities()
        };
        let held = Caps {
            device_free: one_tier.device_free - 4096,
            ..one_tier
        };
        let probe = super::device_probe_of_reports(&one_tier, 1, &held).expect("a probe");
        assert!(probe.consistent());
        assert_eq!((probe.on_card_total(), probe.unaccounted()), (4096, 0));
        assert_eq!(
            (probe.card_before(), probe.card_now()),
            (one_tier.device_free, held.device_free)
        );
        // A report that ignores what is held is not consistent.
        assert!(
            !super::device_probe_of_reports(&one_tier, 1, &one_tier)
                .expect("a probe")
                .consistent()
        );
        // Two tiers: a drop on the host tier is a drop of the device's free bytes.
        let two = capabilities();
        let host_drop = Caps {
            host_free: two.host_free - (2 << 20),
            ..two
        };
        let probe = super::device_probe_of_reports(&two, 2 << 20, &host_drop).expect("a probe");
        assert!(probe.consistent());
        for other in [
            Caps {
                tier_count: Caps::TWO_TIERS,
                host_total: 1 << 30,
                ..held
            },
            Caps {
                device_total: held.device_total + 1,
                ..held
            },
            Caps {
                host_total: 1 << 30,
                ..held
            },
            Caps {
                allocation_granule: 8192,
                ..held
            },
            Caps {
                alignment: 8192,
                ..held
            },
            Caps {
                driver_headroom: held.driver_headroom + 1,
                ..held
            },
            Caps {
                block_positions: 16,
                ..held
            },
        ] {
            assert!(
                super::device_probe_of_reports(&one_tier, 1, &other).is_err(),
                "{other:?}"
            );
        }
        assert!(super::device_probe_of_reports(&one_tier, 0, &held).is_err());
    }

    /// **A split whose host part is `in_host`**, through the door: an arena of `in_host` more than
    /// a gibibyte, of which the operator's ask keeps a gibibyte on the card.
    fn resident_split(in_host: u64) -> tenta_placement_host::WeightsSplit {
        super::weights_split_of_reports(
            &capabilities(),
            &qwen_blocks(),
            &qwen_working(),
            2,
            shape(),
            (1 << 30) + in_host,
            super::WeightsOnCard::AtMost(1 << 30),
            super::KvPoolSize::Whole,
            0,
        )
        .expect("a split")
    }

    /// **A pool's host bytes are read off the block report** (ADR-0040): seats of the window and a
    /// prefill chunk of padding, in whole blocks, each half of each cache layer charged at the
    /// reported granule.
    ///
    /// **Mutation.** Drop the padding, the slack, the granule or the layers: this fails.
    #[test]
    fn a_pools_bytes_are_read_off_the_block_report() {
        // One seat of 4 000 positions and a chunk of 256: 266 blocks of 32 KiB a half, and a row of
        // slack, over sixteen layers, each half charged in 2 MiB granules — five of them, where the
        // window alone would be four.
        let half = (266_u64 * 32 * 1024 + 32 * 1024).div_ceil(2 << 20) * (2 << 20);
        assert_eq!(half, 5 * (2 << 20));
        assert_eq!(
            super::pool_bytes_of_reports(
                &capabilities(),
                &qwen_blocks(),
                &qwen_working(),
                1,
                4000,
                shape(),
            )
            .expect("a pool"),
            2 * half * 16
        );
    }

    /// **A graph account's limit** (S4d E1), literally, on a one-tier CPU report of 4 GiB free
    /// with 64 MiB of driver headroom and the CPU's 1 GiB graph class quota: with plenty of system
    /// memory the class quota binds; with 1 GiB available the system less its 256 MiB reserve
    /// binds; unread, refused (fail-closed); a reserve past the system's memory is zero room; a
    /// report of neither one nor two tiers is refused. Two tiers have their own test below.
    ///
    /// **Mutation.** Drop the reserve, the headroom or the class quota, or read the host tier's
    /// `host_free`: a literal changes.
    #[test]
    fn a_graph_accounts_limit_is_the_smaller_of_the_room_and_the_class_quota() {
        let cpu = super::PlacementCapabilitiesRepr {
            tier_count: super::PlacementCapabilitiesRepr::ONE_TIER,
            device_free: 4 << 30,
            device_total: 4 << 30,
            host_free: 0,
            host_total: 0,
            driver_headroom: 64 << 20,
            ..capabilities()
        };
        let limit = |available: Option<u64>, quota: u64| {
            let limits = super::graph_limit_of_report(
                &cpu,
                &super::SystemMemory::for_a_test(available),
                quota,
            )
            .expect("a one-tier device");
            assert_eq!(limits.device, None, "one tier, one room");
            limits.host
        };
        assert_eq!(limit(Some(64 << 30), 1 << 30), 1 << 30);
        assert_eq!(limit(Some(64 << 30), 8 << 30), (4 << 30) - (64 << 20));
        assert_eq!(
            limit(Some(1 << 30), 1 << 30),
            (1 << 30) - (256 << 20) - (64 << 20)
        );
        assert_eq!(
            super::graph_limit_of_report(&cpu, &super::SystemMemory::for_a_test(None), 1 << 30)
                .map_err(|error| error.kind()),
            Err(std::io::ErrorKind::NotFound),
            "an unread MemAvailable refuses the account instead of dropping the reserve"
        );
        assert_eq!(limit(Some(200 << 20), 1 << 30), 0);
        let none = super::PlacementCapabilitiesRepr {
            tier_count: 0,
            ..cpu
        };
        assert_eq!(
            super::graph_limit_of_report(&none, &super::SystemMemory::for_a_test(Some(1 << 40)), 1)
                .map_err(|error| error.kind()),
            Err(std::io::ErrorKind::InvalidData)
        );
    }

    /// **A two-tier device's account has a device limit and a host limit** (TF-P02-080 S6 packet §8
    /// rule 4, decision S6-3): the device limit is the card's free figure less the driver headroom,
    /// capped by the class quota; the host limit is the smaller of the report's `host_free` and
    /// `MemAvailable`, less the 256 MiB graph reserve (not the host tier's 2 GiB), capped by the
    /// same quota. An unread `MemAvailable` still refuses.
    ///
    /// **Mutation.** Take the device limit from `host_free`, drop the headroom, the reserve or
    /// either cap, or keep refusing two tiers: a literal changes.
    #[test]
    fn a_two_tier_graph_account_has_a_device_limit_and_a_host_limit() {
        let card = super::PlacementCapabilitiesRepr {
            tier_count: super::PlacementCapabilitiesRepr::TWO_TIERS,
            device_free: 30 << 30,
            device_total: 32 << 30,
            host_free: 60 << 30,
            host_total: 64 << 30,
            driver_headroom: 512 << 20,
            ..capabilities()
        };
        let limits = |card: &super::PlacementCapabilitiesRepr, available: u64, quota: u64| {
            super::graph_limit_of_report(
                card,
                &super::SystemMemory::for_a_test(Some(available)),
                quota,
            )
            .expect("two tiers")
        };
        let gib = 1_u64 << 30;
        let ample = limits(&card, 50 * gib, gib);
        assert_eq!((ample.host, ample.device), (gib, Some(gib)));
        // Below the quota: the device's own figure less the headroom; the host's less 256 MiB,
        // from the smaller of host_free and MemAvailable.
        let small = super::PlacementCapabilitiesRepr {
            device_free: 700 << 20,
            host_free: 600 << 20,
            ..card
        };
        let tight = limits(&small, 900 << 20, gib);
        assert_eq!(tight.device, Some((700 << 20) - (512 << 20)));
        assert_eq!(tight.host, (600 << 20) - (256 << 20));
        let tight = limits(&small, 400 << 20, gib);
        assert_eq!(tight.host, (400 << 20) - (256 << 20));
        assert_eq!(
            super::graph_limit_of_report(&card, &super::SystemMemory::for_a_test(None), gib)
                .map_err(|error| error.kind()),
            Err(std::io::ErrorKind::NotFound)
        );
    }

    /// **The streaming window stands beside --ram on a card with a host tier** (the owner's three tiers, D1, the
    /// coordinator's ruling of 2026-11-22; the review of fa0960337, its High): with no room named the window is inside
    /// the host room as before; with one named, the weights' ceiling is the room and the window beside it, held to the
    /// smaller of the remainder past --ram (another replica's window already taken off it) and what the host tier holds
    /// now past the room; a window past either is refused by name, nothing narrower existing; a written host budget
    /// keeps the window inside it.
    ///
    /// **Mutation (run).** Keep the window inside the room where one is named: the ceilings agree and this fails.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn on_a_card_the_streaming_window_stands_beside_the_ram_ceiling() {
        const GIB: u64 = 1 << 30;
        let card = super::PlacementCapabilitiesRepr {
            host_free: 64 * GIB,
            host_total: 64 * GIB,
            ..capabilities()
        };
        assert_eq!(card.tier_count, super::PlacementCapabilitiesRepr::TWO_TIERS);
        let window = super::StreamingWindowRepr {
            struct_size: std::mem::size_of::<super::StreamingWindowRepr>(),
            slots: 2,
            unit_bytes: 300 << 20,
            window_bytes: 600 << 20,
            units: 64,
            resident_bytes: 100 << 20,
        };
        let split = super::weights_split_of_reports(
            &card,
            &qwen_blocks(),
            &qwen_working(),
            1,
            shape(),
            40 * GIB,
            super::WeightsOnCard::Fit,
            super::KvPoolSize::Whole,
            0,
        )
        .expect("a split");
        // the reading under --ram (its room) and the system's now
        let under_ram = super::SystemMemory::for_a_test(Some(6 * GIB));
        let now = super::SystemMemory::for_a_test(Some(16 * GIB));
        let room = super::host_tier_of_report(&card, &under_ram)
            .usable()
            .saturating_sub(card.driver_headroom);
        let directory = std::env::temp_dir();
        let decide = |budget: Option<u64>, window_room: Option<(u64, super::SystemMemory)>| {
            super::disk_tier_of_reports(
                "m",
                &card,
                &under_ram,
                split,
                Some(&window),
                budget,
                0,
                0,
                window_room,
                || {
                    super::SpillDirectory::resolve(Some(&directory))
                        .map(|found| found.with_free_reading(sixty_four_gib))
                },
            )
        };
        let tier = |budget, window_room| {
            decide(budget, window_room)
                .expect("a disk tier")
                .expect("streams")
                .0
        };
        let inside = tier(None, None);
        assert_eq!(inside.host_ceiling(), room, "the window inside the room");
        let beside = tier(None, Some((GIB, now)));
        assert_eq!(
            beside.host_ceiling(),
            room + (600 << 20),
            "the weights take the room, the window stands beside it"
        );
        assert_eq!(beside.pool(), inside.pool());
        assert!(
            beside.streamed_bound() < inside.streamed_bound(),
            "more weights in host memory, fewer from disk"
        );
        // a second replica's remainder is the first's less its window: one window's room left for two is refused
        let refused = decide(None, Some((GIB - (600 << 20), now)))
            .expect_err("a second window past what --ram leaves");
        let text = refused.to_string();
        for figure in [
            "a window of 629145600 bytes",
            "the NVMe tier's transport",
            "less every other window placed there",
            "is 444596224 bytes",
            "Nothing was loaded",
        ] {
            assert!(text.contains(figure), "{figure} missing from: {text}");
        }
        // where the system's reading now binds, the window fits exactly beside the room, the tier's reserve and the
        // driver's headroom, and one byte less refuses it (the review of 47b159b3e: those terms put back)
        let exact = room + tenta_placement_host::HOST_RESERVE + card.driver_headroom + (600 << 20);
        assert_eq!(
            tier(
                None,
                Some((GIB, super::SystemMemory::for_a_test(Some(exact))))
            )
            .host_ceiling(),
            room + (600 << 20),
            "now binds: the window fits exactly"
        );
        assert!(
            decide(
                None,
                Some((GIB, super::SystemMemory::for_a_test(Some(exact - 1))))
            )
            .is_err(),
            "now binds: one byte short refuses the window"
        );
        // **a host figure that sets the room** (AMD's GTT, less than the host has; the review of d36b74dab, its High):
        // the system's reading now holds the window beside that room
        let gtt = super::PlacementCapabilitiesRepr {
            host_free: 4 * GIB,
            host_total: 4 * GIB,
            ..card
        };
        let gtt_room = super::host_tier_of_report(&gtt, &under_ram)
            .usable()
            .saturating_sub(gtt.driver_headroom);
        let on_gtt = super::disk_tier_of_reports(
            "m",
            &gtt,
            &under_ram,
            super::weights_split_of_reports(
                &gtt,
                &qwen_blocks(),
                &qwen_working(),
                1,
                shape(),
                40 * GIB,
                super::WeightsOnCard::Fit,
                super::KvPoolSize::Whole,
                0,
            )
            .expect("a split"),
            Some(&window),
            None,
            0,
            0,
            Some((GIB, now)),
            || {
                super::SpillDirectory::resolve(Some(&directory))
                    .map(|found| found.with_free_reading(sixty_four_gib))
            },
        )
        .expect("a disk tier")
        .expect("streams")
        .0;
        assert_eq!(
            on_gtt.host_ceiling(),
            gtt_room + (600 << 20),
            "the window beside a room the host figure set"
        );
        // a written host budget keeps the window inside it
        assert_eq!(
            tier(Some(4 * GIB), Some((GIB, now))).host_ceiling(),
            4 * GIB,
            "inside the written budget"
        );
    }

    /// **On one memory, the window and the tail are charged against it** (the ADR-0040 amendment of
    /// 2026-10-06): a one-tier device of 16 GiB with no host tier. A model that fits streams nothing
    /// and resolves no directory; one past it streams, its "host" ceiling is exactly the window and
    /// the tail, carved out of the memory the resident weights had, its pool keeps nothing of it,
    /// and the disk is bounded by the weights the carved memory does not hold. A host budget is
    /// refused (there is no host tier), and so is a memory that cannot hold the window and the
    /// tail beside a resident byte.
    ///
    /// **Mutation.** Take the room from the zero host tier, forget the tail in the carve, or hand
    /// the pool a share: this fails.
    #[test]
    fn on_one_memory_the_window_and_the_tail_are_charged_against_it() {
        let unified = super::PlacementCapabilitiesRepr {
            tier_count: super::PlacementCapabilitiesRepr::ONE_TIER,
            device_free: 16 << 30,
            device_total: 16 << 30,
            host_free: 0,
            host_total: 0,
            ..capabilities()
        };
        let window = super::StreamingWindowRepr {
            struct_size: std::mem::size_of::<super::StreamingWindowRepr>(),
            slots: 2,
            unit_bytes: 300 << 20,
            window_bytes: 600 << 20,
            units: 64,
            resident_bytes: 100 << 20,
        };
        let split_of = |arena: u64| {
            super::weights_split_of_reports(
                &unified,
                &qwen_blocks(),
                &qwen_working(),
                1,
                shape(),
                arena,
                super::WeightsOnCard::Fit,
                super::KvPoolSize::Whole,
                0,
            )
            .expect("a split")
        };
        let memory = super::SystemMemory::for_a_test(None);
        let never = || -> std::io::Result<super::SpillDirectory> {
            panic!("the spill directory was resolved for a model that does not stream")
        };
        // Fits the one memory: nothing streams, and no host room was asked of a zero host tier.
        assert!(
            super::disk_tier_of_reports(
                "m",
                &unified,
                &memory,
                split_of(4 << 30),
                Some(&window),
                None,
                0,
                0,
                None,
                never
            )
            .expect("fits")
            .is_none()
        );
        // Past it: the carve is the window and the tail, and the pool keeps nothing.
        let split = split_of(20 << 30);
        assert!(split.in_host() > 0 && split.on_device() > (700 << 20));
        let directory = std::env::temp_dir();
        let (tier, resolved) = super::disk_tier_of_reports(
            "m",
            &unified,
            &memory,
            split,
            Some(&window),
            None,
            0,
            1 << 30,
            None,
            || {
                super::SpillDirectory::resolve(Some(&directory))
                    .map(|found| found.with_free_reading(sixty_four_gib))
            },
        )
        .expect("a disk tier")
        .expect("streams");
        assert_eq!(tier.host_ceiling(), (600 << 20) + (100 << 20));
        assert_eq!(tier.pool(), 0, "the fit charged the pool to the one memory");
        let resident_layers = split.on_device() - (700 << 20);
        assert_eq!(
            tier.streamed_bound(),
            (20 << 30) - resident_layers - (100 << 20)
                + (300 << 20)
                + 64 * tenta_placement_host::SPILL_PAGE
        );
        let tiers = resolved.tiers(tier).expect("the tiers cross the ABI");
        assert_eq!(tiers.host_bytes, 700 << 20);
        // A host budget bounds a tier this device does not have.
        let refused = super::disk_tier_of_reports(
            "m",
            &unified,
            &memory,
            split,
            Some(&window),
            Some(8 << 30),
            0,
            0,
            None,
            never,
        )
        .expect_err("no host tier to bound");
        assert!(refused.to_string().contains("one memory"), "{refused}");
        // A window and a tail the memory cannot hold beside a resident byte.
        let wide = super::StreamingWindowRepr {
            window_bytes: split.on_device(),
            unit_bytes: split.on_device() / 2,
            ..window
        };
        let refused = super::disk_tier_of_reports(
            "m",
            &unified,
            &memory,
            split,
            Some(&wide),
            None,
            0,
            0,
            None,
            never,
        )
        .expect_err("the window and the tail do not fit");
        assert!(
            refused
                .to_string()
                .contains(&format!("keeps {} bytes", split.on_device())),
            "{refused}"
        );
    }

    /// **The disk is decided only past the host room, and the spill directory is touched only
    /// then** (ADR-0040): no window reported, or weights that fit, is no disk tier and no directory
    /// resolved; past the room the rule's tier and the directory it was resolved to come back, and
    /// a directory the ABI cannot carry is refused.
    ///
    /// **Mutation.** Resolve the directory before the rule needs it, ignore the host budget or the
    /// prefix store in the room, or hand the rule the window's slot for its charge: this fails.
    #[test]
    fn a_disk_tier_is_decided_past_the_host_room_alone() {
        let window = super::StreamingWindowRepr {
            struct_size: std::mem::size_of::<super::StreamingWindowRepr>(),
            slots: 2,
            unit_bytes: 300 << 20,
            window_bytes: 600 << 20,
            units: 64,
            resident_bytes: 100 << 20,
        };
        let memory = super::SystemMemory::for_a_test(None);
        let never = || -> std::io::Result<super::SpillDirectory> {
            panic!("the spill directory was resolved for a model that does not stream")
        };
        let split = resident_split(20 << 30);
        // No window, whatever the room: the division refuses as before the disk was a tier.
        assert!(
            super::disk_tier_of_reports(
                "m",
                &capabilities(),
                &memory,
                split,
                None,
                Some(1 << 30),
                0,
                0,
                None,
                never
            )
            .expect("no window")
            .is_none()
        );
        // Weights that fit the host budget less the store: nothing streams.
        assert!(
            super::disk_tier_of_reports(
                "m",
                &capabilities(),
                &memory,
                split,
                Some(&window),
                Some((21 << 30) + 5),
                5,
                0,
                None,
                never
            )
            .expect("fits")
            .is_none()
        );
        // Past it: the pool keeps its share, the weights the rest, in the directory resolved.
        let directory = std::env::temp_dir();
        let (tier, resolved) = super::disk_tier_of_reports(
            "m",
            &capabilities(),
            &memory,
            split,
            Some(&window),
            Some(8 << 30),
            1 << 20,
            1 << 30,
            None,
            || {
                super::SpillDirectory::resolve(Some(&directory))
                    .map(|found| found.with_free_reading(sixty_four_gib))
            },
        )
        .expect("a disk tier")
        .expect("streams");
        assert_eq!(tier.host_ceiling(), (8 << 30) - (1 << 20) - (1 << 30));
        assert_eq!(tier.pool(), 1 << 30);
        // **The resident bytes the backend reported reach the rule** (ADR-0040, ABI 15): a tail
        // one byte past what the ceiling leaves beside the window is refused before the load,
        // and the sentence names it.
        let past = super::StreamingWindowRepr {
            resident_bytes: tier.host_ceiling() - window.window_bytes + 1,
            ..window
        };
        let refused = super::disk_tier_of_reports(
            "m",
            &capabilities(),
            &memory,
            split,
            Some(&past),
            Some(8 << 30),
            1 << 20,
            1 << 30,
            None,
            || panic!("the spill directory was resolved before the resident floor refused"),
        )
        .expect_err("the tail does not fit beside the window");
        assert!(
            refused
                .to_string()
                .contains(&format!("{} bytes of them", past.resident_bytes)),
            "{refused}"
        );
        assert_eq!(
            resolved.path(),
            std::fs::canonicalize(&directory).expect("absolute")
        );
        let tiers = resolved.tiers(tier).expect("the tiers cross the ABI");
        assert_eq!(tiers.host_bytes, tier.host_ceiling());
        assert_eq!(tiers.disk_bytes, tier.disk_free());
        // **The disk ceiling leaves the reserve on the filesystem**: what the directory counts as
        // free is what the filesystem reports less a gibibyte (a margin of 64 MiB for whatever
        // else wrote there between the two readings).
        assert_eq!(
            resolved.free().expect("free"),
            (64 << 30) - super::SPILL_FREE_RESERVE,
            "the spill counts the filesystem's reserve as its own"
        );
        assert_eq!(
            tiers.spill_dir().expect("admitted"),
            resolved.path().to_str()
        );
        // With no host budget, the room is the host tier less the driver's headroom: twenty GiB
        // of host weights fit a thirty GiB tier, and nothing streams.
        assert!(
            super::disk_tier_of_reports(
                "m",
                &capabilities(),
                &memory,
                split,
                Some(&window),
                None,
                0,
                0,
                None,
                never
            )
            .expect("fits the tier")
            .is_none()
        );
        // A directory that is not one is refused by name.
        let missing = std::env::temp_dir().join("tentaforge-no-such-spill-directory");
        assert!(
            super::SpillDirectory::resolve(Some(&missing))
                .expect_err("refused")
                .to_string()
                .contains("tentaforge-no-such-spill-directory")
        );
    }

    /// The filesystem figure the disk-tier tests read through: a fixed sixty-four gibibytes, not
    /// the disk the test runs on (a unit test never depends on the host's free space).
    fn sixty_four_gib(_: &std::path::Path) -> std::io::Result<u64> {
        Ok(64 << 30)
    }

    /// **The real probe works**, and asserts no size: a directory that exists answers a free
    /// figure, whatever it is (the thresholds belong to the decision, tested on a fixed figure).
    #[test]
    fn the_real_free_space_probe_answers() {
        let found = super::SpillDirectory::resolve(Some(&std::env::temp_dir())).expect("temp dir");
        found.free().expect("the filesystem answered");
    }

    /// **The host tier a server divides is the report's own, bounded by the system's reading** (the
    /// slice after D2; the NVMe tier's slice N1): its `host_free`, `MemAvailable` less the reserve
    /// when that is smaller, and its driver headroom; the weights each model puts in host memory
    /// come off, not its whole arena; and one model with nothing declared is handed exactly the
    /// one-model default.
    ///
    /// **Mutation.** Read the device tier's free bytes or the host tier's total, ignore the
    /// system's reading, drop the headroom, or take the arena for the host part: this fails.
    #[test]
    fn the_divided_host_tier_is_the_reported_one() {
        let two = super::PlacementCapabilitiesRepr {
            device_free: 7 << 30,
            ..capabilities()
        };
        assert_eq!((two.host_free, two.host_total), (30 << 30, 32 << 30));
        let unread = super::SystemMemory::for_a_test(None);
        let demands = [
            super::HostDemand::new("a".to_owned(), None, None, resident_split(5 << 30), 1 << 30),
            super::HostDemand::new("b".to_owned(), None, None, resident_split(2 << 30), 0),
        ];
        assert_eq!(
            super::divided_host_allowances_of_report(&two, &unread, &demands).expect("they fit"),
            vec![((30 << 30) - (8 << 30) - (512 << 20)) / 2; 2],
            "the host tier's free bytes, less both host parts, the store and the headroom, halved"
        );
        // The system's figure, when it is the smaller, less the reserve.
        let tight = super::SystemMemory::for_a_test(Some(20 << 30));
        assert_eq!(
            super::divided_host_allowances_of_report(&two, &tight, &demands).expect("they fit"),
            vec![((18 << 30) - (8 << 30) - (512 << 20)) / 2; 2],
        );
        let roomy = super::SystemMemory::for_a_test(Some(40 << 30));
        assert_eq!(
            super::divided_host_allowances_of_report(&two, &roomy, &demands).expect("they fit"),
            vec![((30 << 30) - (8 << 30) - (512 << 20)) / 2; 2],
        );
        assert_eq!(
            super::divided_host_allowances_of_report(&two, &unread, &demands[..1])
                .expect("it fits"),
            vec![tenta_placement_host::default_host_allowance(
                30 << 30,
                5 << 30,
                1 << 30,
                512 << 20
            )],
            "one model is handed the one-model default"
        );
        let tier = super::host_tier_of_report(&two, &tight);
        assert_eq!(
            (tier.usable(), tier.reported_free(), tier.system_available()),
            (18 << 30, 30 << 30, Some(20 << 30))
        );
        // A device of one tier reports no host memory: no allowance, and weights that would need
        // host memory are refused before the load.
        let one = super::PlacementCapabilitiesRepr {
            tier_count: super::PlacementCapabilitiesRepr::ONE_TIER,
            host_free: 0,
            host_total: 0,
            ..capabilities()
        };
        let on_the_card = [
            super::HostDemand::new("a".to_owned(), None, None, resident_split(0), 0),
            super::HostDemand::new("b".to_owned(), None, None, resident_split(0), 0),
        ];
        assert_eq!(
            super::divided_host_allowances_of_report(&one, &roomy, &on_the_card).expect("fits"),
            vec![0, 0]
        );
        assert!(super::divided_host_allowances_of_report(&one, &roomy, &demands).is_err());
    }

    /// **A CPU hybrid is held to its own budget before it is loaded** (ADR-0016 amendment of
    /// 2026-11-01): Qwen 3.8 27B (64 layers, 16 of attention, 48 heads of 128 recurrent state)
    /// with its stock 16.8 GB of weights and one 8,192-position seat fits a 64 GiB machine with
    /// 55 GiB available, and is refused by name, naming its figures and the budget, on the same
    /// report with an artificially small 12 GiB available (no load is run).
    ///
    /// **Mutation.** Drop a term of the reserve, read the budget off the total, leave the cache or
    /// the state out of the demand, or refuse without the figures: this fails.
    #[test]
    fn a_cpu_hybrid_is_held_to_its_own_budget_before_it_loads() {
        let gib = 1_u64 << 30;
        let cpu = super::PlacementCapabilitiesRepr {
            struct_size: std::mem::size_of::<super::PlacementCapabilitiesRepr>(),
            tier_count: super::PlacementCapabilitiesRepr::ONE_TIER,
            reserved: 0,
            device_free: 4 * gib,
            device_total: 64 * gib,
            host_free: 0,
            host_total: 0,
            allocation_granule: 4096,
            alignment: 4096,
            driver_headroom: 67 << 20,
            block_positions: 16,
            prefill_chunk_positions: 256,
        };
        let mut shape = tenta_device::plugin::repr::ModelShapeRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
            layers: 64,
            hidden: 5120,
            feed_forward: 17408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1024,
            rotary_dim: 64,
            rope_base_bits: 0,
            epsilon_bits: 0,
            context: 262_144,
            vocabulary: 248_320,
            recurrence_present: 1,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 128,
            recurrence_key_heads: 16,
            recurrence_value_heads: 48,
            recurrence_conv_kernel: 4,
            recurrence_full_attention_interval: 4,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        };
        let weights = 16_810_714_336;
        let roomy = super::SystemMemory::for_a_test(Some(55 * gib));
        let budget = super::admit_cpu_resident_decoder(
            "qwen38-27b",
            &cpu,
            (&roomy, None),
            &shape,
            weights,
            1,
            8192,
        )
        .expect("fits 55 GiB available");
        assert_eq!(budget, 51 * gib, "55 GiB less max(67 MiB, 4 GiB, 2 GiB)");
        let cache = 16 * 2 * 8192 * 1024 * 2;
        let state = 48 * (48 * 128 * 128 * 4 + 3 * (2 * 16 + 48) * 128 * 4);
        let tight = super::SystemMemory::for_a_test(Some(12 * gib));
        let refusal = super::admit_cpu_resident_decoder(
            "qwen38-27b",
            &cpu,
            (&tight, None),
            &shape,
            weights,
            1,
            8192,
        )
        .expect_err("12 GiB available");
        assert_eq!(refusal.kind(), std::io::ErrorKind::InvalidInput);
        let text = refusal.to_string();
        for named in [
            "qwen38-27b".to_owned(),
            "qwen35-hybrid".to_owned(),
            (weights + cache + state).to_string(),
            (8 * gib).to_string(),
            (12 * gib).to_string(),
            "nothing was loaded".to_owned(),
        ] {
            assert!(text.contains(&named), "{named}: {text}");
        }
        assert_eq!(
            super::admit_cpu_resident_decoder(
                "qwen38-27b",
                &cpu,
                (&super::SystemMemory::for_a_test(None), None),
                &shape,
                weights,
                1,
                8192
            )
            .expect_err("unread")
            .kind(),
            std::io::ErrorKind::NotFound
        );
        shape.recurrence_present = 0;
        assert_eq!(
            super::admit_cpu_resident_decoder(
                "encoder",
                &cpu,
                (&roomy, None),
                &shape,
                weights,
                1,
                8192
            )
            .expect_err("neither a hybrid nor the dense decoder")
            .kind(),
            std::io::ErrorKind::Unsupported
        );
    }

    /// **The CPU dense decoder (the closed Bielik shapes) is held to the resident budget like a hybrid** and an encoder shape is not a resident decoder at all (`Unsupported`):
    /// the 7B Q4_K_M (4.5 GB of weights, a 4,096-position window) fits 55 GiB available and is refused by name on 6 GiB.
    #[test]
    fn the_dense_decoder_is_a_resident_one() {
        let gib = 1_u64 << 30;
        let cpu = super::PlacementCapabilitiesRepr {
            struct_size: std::mem::size_of::<super::PlacementCapabilitiesRepr>(),
            tier_count: super::PlacementCapabilitiesRepr::ONE_TIER,
            reserved: 0,
            device_free: 4 * gib,
            device_total: 64 * gib,
            host_free: 0,
            host_total: 0,
            allocation_granule: 4096,
            alignment: 4096,
            driver_headroom: 67 << 20,
            block_positions: 16,
            prefill_chunk_positions: 256,
        };
        let [seven, _] = tenta_execution_artifact::dense_native_shapes();
        let mut shape = tenta_device::plugin::repr::ModelShapeRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
            layers: seven.layers as u64,
            hidden: seven.hidden as u64,
            feed_forward: seven.feed_forward as u64,
            query_heads: seven.query_heads as u64,
            kv_heads: seven.kv_heads as u64,
            head_dim: seven.head_dim as u64,
            kv_elements: seven.kv_elements as u64,
            rotary_dim: seven.rotary_dim as u64,
            rope_base_bits: seven.rope_base.to_bits(),
            epsilon_bits: seven.epsilon.to_bits(),
            context: seven.context as u64,
            vocabulary: seven.vocabulary as u64,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        };
        let weights = 4_499_484_672;
        let roomy = super::SystemMemory::for_a_test(Some(55 * gib));
        let budget = super::admit_cpu_resident_decoder(
            "bielik",
            &cpu,
            (&roomy, None),
            &shape,
            weights,
            1,
            4096,
        )
        .expect("fits 55 GiB available");
        assert_eq!(budget, 51 * gib, "55 GiB less max(67 MiB, 4 GiB, 2 GiB)");
        // **a device ceiling is the budget where it is the smaller, and the reserve is never taken off it** (a written
        // `--vram 9GiB` read as 5 GiB here, the ceiling less the 4 GiB reserve); a ceiling past the measured budget
        // holds nothing
        let under = |ceiling: u64| {
            super::admit_cpu_resident_decoder(
                "bielik",
                &cpu,
                (&roomy, Some(ceiling)),
                &shape,
                weights,
                1,
                4096,
            )
        };
        assert_eq!(under(9 * gib).expect("fits its ceiling"), 9 * gib);
        assert_eq!(under(60 * gib).expect("the measured budget"), 51 * gib);
        let refusal = under(4 * gib).expect_err("4 GiB hold neither").to_string();
        assert!(
            refusal.contains(&format!(
                "its resident budget is {} bytes (the device's ceiling; MemAvailable {} less the OS reserve",
                4 * gib,
                55 * gib
            )) && refusal.contains(&format!("would leave {}); nothing was loaded.", 51 * gib))
                && refusal.ends_with("or raise the ceiling"),
            "{refusal}"
        );
        let tight = super::SystemMemory::for_a_test(Some(6 * gib));
        let refusal = super::admit_cpu_resident_decoder(
            "bielik",
            &cpu,
            (&tight, None),
            &shape,
            weights,
            1,
            4096,
        )
        .expect_err("6 GiB available");
        assert_eq!(refusal.kind(), std::io::ErrorKind::InvalidInput);
        assert!(refusal.to_string().contains("dense-native"), "{refusal}");
        // **with no ceiling that binds the sentence is the measured budget's, to the letter** (it is the one operators
        // and notes quote), under no ceiling and under one past the measured budget
        let (total, headroom) = (cpu.device_total, cpu.driver_headroom);
        let measured_sentence = format!(
            "and its resident budget is {} bytes (MemAvailable {} less the OS reserve {} = max(the reported headroom \
             {headroom}, MemTotal {total} / 16, 2 GiB)); nothing was loaded. Serve fewer seats or a shorter window, or \
             free memory",
            2 * gib,
            6 * gib,
            4 * gib
        );
        assert!(
            refusal.to_string().ends_with(&measured_sentence),
            "{refusal}"
        );
        let past = super::admit_cpu_resident_decoder(
            "bielik",
            &cpu,
            (&tight, Some(60 * gib)),
            &shape,
            weights,
            1,
            4096,
        )
        .expect_err("6 GiB available under a ceiling past them");
        assert!(past.to_string().ends_with(&measured_sentence), "{past}");
        // the default window of a Bielik 7B is the model's whole context: one seat of it (32 layers x 2 x 32,768 x 1,024 x 2
        // bytes, 5.4 GB) fits a 20 GB budget beside 4.5 GB of weights and 32 do not; the admission asks for the one seat
        let window = shape.context;
        let budget = 19_810_832_384_u64;
        assert!(
            super::admit_cpu_resident_decoder(
                "bielik",
                &cpu,
                (
                    &super::SystemMemory::for_a_test(Some(budget + 2 * gib)),
                    None
                ),
                &shape,
                weights,
                1,
                window
            )
            .is_ok(),
            "one seat of the whole window is admitted"
        );
        assert!(
            super::admit_cpu_resident_decoder(
                "bielik",
                &cpu,
                (
                    &super::SystemMemory::for_a_test(Some(budget + 2 * gib)),
                    None
                ),
                &shape,
                weights,
                32,
                window
            )
            .is_err(),
            "thirty-two seats of it are not (the id range is not a reservation)"
        );
        shape.layers = 16;
        assert_eq!(
            super::admit_cpu_resident_decoder(
                "encoder",
                &cpu,
                (&roomy, None),
                &shape,
                weights,
                1,
                4096
            )
            .expect_err("not a resident decoder")
            .kind(),
            std::io::ErrorKind::Unsupported
        );
    }

    /// **`MemAvailable` is read in bytes, and only in the kernel's own shape**: `kB`, one number;
    /// any other unit, a missing line or a word that is not a number is no reading.
    ///
    /// **Mutation.** Read `MemFree`, forget the kibibyte, accept another unit: this fails.
    #[test]
    fn the_systems_available_memory_is_read_in_bytes() {
        let text = "MemTotal:       64951416 kB\nMemFree:        47710024 kB\n\
                    MemAvailable:   50569308 kB\nBuffers:           12 kB\n";
        assert_eq!(super::mem_available_of(text), Some(50_569_308 * 1024));
        for text in [
            "MemFree:        47710024 kB\n",
            "MemAvailable:   50569308 MB\n",
            "MemAvailable:   50569308\n",
            "MemAvailable:   5x kB\n",
            "MemAvailable:   1 kB extra\n",
            "MemAvailable:   18446744073709551615 kB\n",
        ] {
            assert_eq!(super::mem_available_of(text), None, "{text}");
        }
        // The reading itself, where the host has the file this build reads.
        if std::path::Path::new("/proc/meminfo").exists() {
            assert!(
                super::SystemMemory::read().available.is_some(),
                "this host's /proc/meminfo carries MemAvailable"
            );
        }
    }

    /// **A written `--prefix-grid` a recurrent model cannot start a prompt pass on is refused by name** (Spark's FLA design
    /// review): 100 for a model with a recurrence names the flag, the grid and the group of 16; 128, 16 and the
    /// backend's own (zero) pass, and a model without a recurrence takes any grid.
    ///
    /// **Mutation (run).** Admit every grid: the 100 passes and this fails.
    #[test]
    fn a_recurrent_models_prefix_grid_is_a_multiple_of_the_group() {
        let refused = super::admit_prefix_grid(100, true).expect_err("100 is no multiple of 16");
        let text = refused.to_string();
        assert!(
            text.contains("--prefix-grid 100") && text.contains("multiple of 16"),
            "{text}"
        );
        for grid in [0, 16, 128, 512] {
            assert!(super::admit_prefix_grid(grid, true).is_ok(), "{grid}");
        }
        assert!(super::admit_prefix_grid(100, false).is_ok());
    }

    /// **The split leaves a state record beside the smallest cache** (the one rule of the host's unified arm, for a discrete
    /// card under one byte budget: the Mac's abadd7a3d, a hybrid engine holding one seat's state record from its cut as a
    /// record of `P`): a budget tight enough that the weights do not fit whole keeps the record's bytes fewer of them on
    /// the card, in whole granules, and the rest go to host memory; a record of zero is the split as before.
    ///
    /// **Mutation (run).** Leave the record out of the cache the split reserves: the two splits are equal and this fails.
    #[test]
    fn the_split_leaves_a_state_record_beside_the_smallest_cache() {
        let arena = 18_994_073_600_u64;
        let split = |record| {
            super::weights_split_of_reports(
                &capabilities(),
                &qwen_blocks(),
                &qwen_working(),
                2,
                shape(),
                arena,
                super::WeightsOnCard::Fit,
                super::KvPoolSize::FitBudget(4 << 30),
                record,
            )
            .expect("a split")
        };
        let record = 157_286_400_u64;
        let (without, with) = (split(0), split(record));
        assert!(
            without.in_host() > 0,
            "the budget is tight enough that the weights do not fit whole"
        );
        assert_eq!(
            without.on_device() - with.on_device(),
            record,
            "the record's bytes stay off the weights (a whole number of granules here)"
        );
        assert_eq!(with.in_host(), without.in_host() + record);
    }

    /// **The weight prediction is read off the reports the floor is built from** (the NVMe tier's
    /// slice N1): under a budget, the budget less the working set's budgeted charge, the reported
    /// headroom and the floor's own smallest cache, in whole granules; with none, the device's free
    /// bytes less the most the working set could be charged; and reports that do not describe one
    /// backend are refused as the floor's are.
    ///
    /// **Mutation.** Take the ledger bytes for the budgeted charge under a budget, the budgeted
    /// charge for the bound without one, a cache other than the floor's, or the capabilities'
    /// total: this fails.
    #[test]
    fn the_weight_prediction_is_read_off_the_reports() {
        let arena = 18_994_073_600_u64;
        let cache = 16 * 2 * (4_u64 << 20);
        let budgeted = super::weights_split_of_reports(
            &capabilities(),
            &qwen_blocks(),
            &qwen_working(),
            2,
            shape(),
            arena,
            super::WeightsOnCard::Fit,
            super::KvPoolSize::FitBudget(4 << 30),
            0,
        )
        .expect("a split");
        let room = (4_u64 << 30) - 513_802_240 - (512 << 20) - cache;
        assert_eq!(budgeted.on_device(), room - room % (2 << 20));
        assert_eq!(budgeted.in_host(), arena - budgeted.on_device());
        // With no budget: 30 GiB free, less 512 950 272 and 35 granules, holds the arena whole; a
        // device of 18 GiB free does not, and keeps what that bound leaves.
        let fits = super::weights_split_of_reports(
            &capabilities(),
            &qwen_blocks(),
            &qwen_working(),
            2,
            shape(),
            arena,
            super::WeightsOnCard::Fit,
            super::KvPoolSize::FitDevice,
            0,
        )
        .expect("a split");
        assert_eq!(fits.in_host(), 0);
        let small = super::PlacementCapabilitiesRepr {
            device_free: 18 << 30,
            ..capabilities()
        };
        let spills = super::weights_split_of_reports(
            &small,
            &qwen_blocks(),
            &qwen_working(),
            2,
            shape(),
            arena,
            super::WeightsOnCard::Fit,
            super::KvPoolSize::FitDevice,
            0,
        )
        .expect("a split");
        // the backend's budget figure past its bytes is charged as it is (AMD's H1 of 2026-11-16)
        let room = (18_u64 << 30) - 513_802_240 - (512 << 20) - cache;
        assert_eq!(spills.on_device(), room - room % (2 << 20));
        let mut odd = qwen_blocks();
        odd.block_positions = 32;
        assert!(
            super::weights_split_of_reports(
                &capabilities(),
                &odd,
                &qwen_working(),
                2,
                shape(),
                arena,
                super::WeightsOnCard::Fit,
                super::KvPoolSize::FitDevice,
                0,
            )
            .is_err()
        );
    }

    /// **A counted seat's smallest promise is one cut of the engine's grid and the padding admission promises past it**
    /// (ADR-0067; the Gemma 4 31B pair, 2026-12-09): on 16-position blocks, a 1,024-row pass on a 256-row grid 32 blocks,
    /// as admission pads it (`execute::opening_padding`), and the same 32 at a 256-row pass; an engine that states no grid
    /// is cut and padded by its whole chunk, 128 at 1,024.
    ///
    /// **Mutation caught:** the padding left out (16), the pass's width counted where the engine states a grid (128), or
    /// the reference request's 4,096 output tokens counted.
    #[test]
    fn a_counted_seats_smallest_promise_is_one_chunk_and_its_padding() {
        let shape = |chunk| {
            WindowShape::new(
                std::num::NonZeroUsize::new(16).expect("a block"),
                std::num::NonZeroUsize::new(chunk).expect("a chunk"),
            )
        };
        assert_eq!(super::smallest_promise_blocks(shape(1_024), 256), 32);
        assert_eq!(super::smallest_promise_blocks(shape(256), 256), 32);
        assert_eq!(super::smallest_promise_blocks(shape(1_024), 0), 128);
        assert_eq!(super::smallest_promise_blocks(shape(256), 0), 32);
        // the one rule admission pads an opening by
        assert_eq!(
            super::smallest_promise_blocks(shape(1_024), 256),
            2 * super::admission_padding(256, shape(1_024)) as u64 / 16
        );
    }
    /// **The host rules reach the binary through one door, and this module is the only road.**
    ///
    /// The binary has no edge to `tenta-placement-host` (`E139` refuses one, since this core reaches
    /// it), so what this module re-exports is everything the binary can do with the host rules. The
    /// rule that takes the pool's figures as numbers is not among it; the door that reads them off
    /// the backend's report is. And no other file of this crate names the host crate, so there is no
    /// second road beside this one.
    ///
    /// **Mutation.** Re-export `served_window`, re-export the host crate whole, name it from another
    /// file of this crate, or have the door hand the rule a figure it did not read off the report:
    /// this fails.
    #[test]
    fn the_host_rules_reach_the_binary_through_one_door() {
        let code = |text: &str| {
            text.lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        let this = code(include_str!("placement.rs"));
        // **At the one test module, which is the last item.** Split at the first
        // `#[cfg(test)] mod tests {`, a nested `mod invariants { #[cfg(test)] mod tests {} }` moved
        // the split point up and hid a public item after it (slice S4's review).
        let marker = ["#[cfg(test)]", "mod tests {"].join(" ");
        assert_eq!(
            this.matches(&marker).count(),
            1,
            "one test module, spelled once"
        );
        let production = this.split_once(&marker).expect("this module's tests").0;
        assert_eq!(
            production.matches("tenta_placement_host").count(),
            22,
            "the gather part and page of the layered host projection, the re-export, the window door's one call, the floor door's three — its answer's \
             type and the floor's two constructors — and the smallest serving cache the floor \
             and the weight prediction share, the probe door's two, its answer's type and its one \
             constructor (slice S6), the host tier's door's two, its type and its constructor, \
             the weight prediction's two, its type and its constructor (slice N1), the divided \
             host tier's one call, and the disk tier's four — the door's split type, its answer's \
             type and the rule's one call, and the tiers' answer's type (ADR-0040), and the planned split's \
             three — the split it holds, its one wrap of a split the door answered and its one read (the review of \
             ced0971da: the binary holds a split, never makes one) — and nothing else (a counted seat's smallest \
             promise is the re-exported admission padding's, ADR-0067): {production}"
        );
        for input in [
            "pub fn layered_host_demand( produced: &crate::producer::ProducedManifest, manifest: (&[u8], tenta_device::plugin::repr::ContentHashRepr), ) -> io::Result< impl Fn(PlannedSplit, WeightsOnCard, &PlacementCapabilitiesRepr, bool) -> io::Result<PlannedSplit> + use<>, >",
            "&address != produced.content_address()",
            "produced.manifest().encode().map_err(|_| invalid())? != manifest.0",
            "tenta_execution_artifact::metadata_named_by(manifest.0, (produced.metadata(), &named))",
            "let metadata = produced.resident_metadata();",
            "tenta_execution_artifact::layered_slot_bytes(metadata, page)",
            "let split = planned.split();",
            "part.layered_host_split( split, caps.prefill_chunk_positions, if fp8 { 0 } else { slot }, fit, )",
        ] {
            assert!(
                production.contains(input),
                "layered host demand lost its input: {input}"
            );
        }
        // **The probe's type is not re-exported either, and its door reads the reports whole**
        // (slice S6): both free figures are the reports' own, every tier, and the charge is the
        // idle report's granule.
        assert!(
            production.contains(
                "tenta_placement_host::DeviceProbe::of( free(idle)?, free(while_held)?, held, \
                 idle.allocation_granule, )"
            ) && production.contains(".device_free .checked_add(report.host_free)"),
            "the probe door no longer reads both reports' free figures, every tier, and the \
             idle report's granule"
        );
        // **The floor's type is not re-exported**, so the binary holds a floor only as the floor
        // door's answer and cannot name the type to build one of its own (slice S5).
        let reexported = production
            .split_once("pub use tenta_placement_host::{")
            .expect("the re-export")
            .1
            .split_once('}')
            .expect("the re-export ends")
            .0;
        assert!(
            !reexported.contains("BudgetFloor"),
            "the floor's type is re-exported, so the binary can write a floor no backend reported"
        );
        assert!(
            !reexported.contains("DeviceProbe"),
            "the probe's type is re-exported, so the binary can write a probe no device reported"
        );
        // **And the floor door reads every term off the reports it is handed.**
        for needle in [
            "tenta_placement_host::smallest_serving_cache( seats, shape, shape.prefill_chunk(), \
             granule, layers,",
            "tenta_placement_host::BudgetFloor::resident( working.budgeted, \
             capabilities.driver_headroom, cache,",
            "tenta_placement_host::BudgetFloor::spilling( working.budgeted, \
             capabilities.driver_headroom, cache, )",
            "let granule = NonZeroU64::new(capabilities.allocation_granule)",
            "run(blocks.key_bytes_per_block, blocks.key_slack_bytes) \
             .zip(run(blocks.value_bytes_per_block, blocks.value_slack_bytes))",
        ] {
            assert!(
                production.contains(needle),
                "the floor door no longer reads `{needle}` off the reports"
            );
        }
        assert!(
            production.contains(
                "pub use tenta_placement_host::{ HostDemand, KvPoolSize, ModelDemand, \
                 ServedWindow, WeightsOnCard, WindowShape, admission_padding, \
                 admit_declared_window, card_shares, divided_budgets, };"
            ),
            "the host rules the binary reaches changed: {production}"
        );
        assert!(
            production.contains(
                "tenta_placement_host::served_window( declared, \
                 usize::try_from(pool.blocks).unwrap_or(usize::MAX), pool.fitted_present == 1, \
                 engine_minimum, shape, )"
            ),
            "the door hands the rule something other than the report's own two figures"
        );
        // **Two public items: the re-export and the door.** This counted `"pub fn "`, and slice S4's
        // review added `pub const fn default_shape() -> WindowShape` beside the door — a second
        // shape the binary could hand the rule without naming the type it bans.
        let words = |text: &str, name: &str| {
            text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|word| *word == name)
                .count()
        };
        assert_eq!(
            words(production, "pub"),
            37,
            "the layered host projection, the spill directory held to the --nvme ceiling (`held_to`, the owner's three tiers of 2026-11-21), one re-export, five doors — the window, the floor, the device probe, the weight \
             prediction and the divided host tier — the host tier's door, and the system's \
             reading: its type, its one reading, the bytes a planned drafter will hold taken off \
             it (TF-P02-095), the reading a binary takes from the operating system where `/proc/meminfo` does not exist (the drafter's room on Windows, TF-P02-104), the host-resident weight bytes the card does not hold, clamped to the manifest's BF16 embedding (ABI 33: its count and its admission of a report), its figure for the default precision's start-up prediction \
             (TF-P02-095 S21) and its fixture (slice N1); and ADR-0040's two \
             doors — a pool's bytes and the disk tier — and the spill directory: its type, its \
             one resolution, its path, its free bytes and the tiers it hands a load, and the reserve \
             its free bytes leave on the filesystem; and the graph account's limit (S4d E1); and the \
             pool a slot count leaves (TF-P02-026); and the CPU qwen35-hybrid's own resident budget \
             (ADR-0016 amendment of 2026-11-01); and a hybrid seat's recurrent state and window, what one snapshot \
             of it holds (the unified device's snapshot floor, 2026-11-13); and the one byte budget a device leaves for everything a sequence holds, off the same reports (ABI 50, `one_budget_of_reports`); and what a working set is charged on its card, the fit's and the ceiling's one rule (`charged_working_set`, AMD's H1 of 2026-11-16); and the planned split the binary holds (the review of ced0971da): its type, its one wrap, its one read of the split and of what it puts in host memory; and the reuse grid a model with a recurrence may write (`admit_prefix_grid`, Spark's FLA design review); and a counted seat's smallest promise (`smallest_promise_blocks`, ADR-0067)"
        );
        assert!(
            production.contains(
                "tenta_placement_host::divided_host_allowances( host_tier_of_report(capabilities, \
                 memory), capabilities.driver_headroom, demands, )"
            ),
            "the host tier a server divides is something other than the report's own"
        );
        // **The tier is the report's `host_free` and the system's own reading** (slice N1), and the
        // reading's fixture stays behind `fixture`.
        assert!(
            production.contains(
                "tenta_placement_host::HostTier::new(capabilities.host_free, memory.available)"
            ) && production.contains(
                "std::fs::read_to_string(\"/proc/meminfo\") .ok() .and_then(|text| \
                 mem_available_of(&text))"
            ) && production.contains(
                "#[cfg(any(test, feature = \"fixture\"))] #[must_use] pub const fn \
                 for_a_test(available: Option<u64>) -> Self"
            ),
            "the host tier is bounded by something other than the report and the system's reading"
        );
        // **The weight prediction is the fit over the report's own figures** (slice N1).
        assert!(
            production.contains(
                "tenta_placement_host::WeightsSplit::predicted( ask, pool, \
                 arena.saturating_sub(working.host_resident_weight_bytes), card_now, \
                 working.budgeted, granule, capabilities.driver_headroom, cache, )"
            ) && production.contains(
                "let card_now = capabilities .device_free \
                 .saturating_sub(charged_working_set(working, granule.get()));"
            ),
            "the weight prediction reads something other than the reports' own figures"
        );
        // **And the core builds no window shape.** The binary may pass only the adapter's
        // `WINDOW_SHAPE` (`the_binary_names_its_backend_in_one_place` bans the type's name in every
        // other file of the binary), so a shape handed to it by this crate — from here or from
        // any other file, where the review put a `default_window_shape()` in `config.rs` — is the
        // same road one crate over. The type is named twice in this module's production code, in
        // the re-export and as the door's parameter, and nowhere else in the crate.
        assert_eq!(
            words(production, "WindowShape"),
            7,
            "the core names the window shape beyond the re-export and the parameters of the \
             window door, the floor door, the weight prediction's door, the smallest cache the \
             last two share, the pool's-bytes door (ADR-0040) and a counted seat's smallest promise"
        );
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut roads = Vec::new();
        let mut stack = vec![source.clone()];
        while let Some(directory) = stack.pop() {
            for entry in std::fs::read_dir(&directory).expect("a source directory") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if std::fs::read_to_string(&path).is_ok_and(|text| {
                    let text = code(&text);
                    // **And no source from outside this walk.** `#[path = "../shared/shape.rs"]`
                    // put a shape where the walk does not look (slice S4's review); `include!`
                    // splices one in the same way. Neither has a use in this crate.
                    // Both needles are assembled, so this file's own text does not hold them. The
                    // attribute is read whole — `#[cfg_attr(all(), path = "…")]` never spells
                    // the first needle a text search would look for (the review's next step) —
                    // and the splice as a word, so `use std::include as bring;` is refused too.
                    let attribute = ["pa", "th"].concat();
                    let splice = ["incl", "ude"].concat();
                    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
                    let names_a_file = flat.match_indices("#[").any(|(at, _)| {
                        let end = flat[at..].find(']').map_or(flat.len(), |end| at + end);
                        words(&flat[at..end], &attribute) > 0
                    });
                    assert!(
                        !names_a_file && words(&text, &splice) == 0,
                        "{} reaches source outside `src` through a path attribute or a splice",
                        path.display()
                    );
                    text.contains("tenta_placement_host")
                        || (path != source.join("placement.rs") && words(&text, "WindowShape") > 0)
                }) {
                    roads.push(
                        path.strip_prefix(&source)
                            .expect("under the source")
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
        }
        assert_eq!(
            roads,
            ["placement.rs"],
            "another file of this crate names the host half of placement or the window shape, \
             which is a second road to it beside this module"
        );

        // **And the file list is rustc's, not this walk's** — the binary's check
        // (`serve::tests::this_binary_has_one_road_to_an_attestation`), given to this crate in
        // slice S5 to close the one finding slice S4 left open: this walk reads an attribute up to
        // its first `]`, so `#[cfg_attr(all(), doc = "… [`x`] …", path = "…")]` hid a path
        // attribute and a module outside `src` handed the binary a shape. No textual rule closes
        // that class — a `macro_rules!` `meta` metavariable assembles the attribute — so the set of
        // files is taken from the compiler. The dep-info rustc wrote for this test binary sits
        // beside it under the same stem, and its first line names every source compiled into it:
        // each of them is under this crate's `src`, and the walk above read each of them. A missing
        // dep-info is a failure, not a skip.
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dep_info = std::env::current_exe()
            .expect("a test binary knows its own path")
            .with_extension("d");
        let recorded = std::fs::read_to_string(&dep_info).unwrap_or_else(|error| {
            panic!(
                "rustc's own list of this crate's sources is unreadable at {}: {error}",
                dep_info.display()
            )
        });
        // Cargo writes the workspace-relative paths after the first `: `; the workspace root is two
        // levels above `runtime/crates/serving`.
        let workspace = manifest
            .parent()
            .and_then(std::path::Path::parent)
            .expect("this crate sits under `runtime/crates`");
        let manifest_file = {
            let named = manifest.join("Cargo.toml");
            named.canonicalize().unwrap_or(named)
        };
        let compiled = recorded
            .lines()
            .next()
            .and_then(|line| line.split_once(": "))
            .map(|(_, rest)| rest)
            .expect("dep-info names the sources after the target")
            .split_whitespace()
            .map(|name| workspace.join(name))
            .map(|path| path.canonicalize().unwrap_or(path))
            // Everything rustc recorded, minus this crate's own manifest by its exact path: a
            // suffix filter is a spelling, and the manifest is one file with a path.
            .filter(|path| *path != manifest_file)
            .collect::<std::collections::BTreeSet<_>>();
        assert!(
            compiled.len() > 10,
            "rustc recorded {} sources for this crate, so the comparison below is vacuous",
            compiled.len()
        );
        let src = source.canonicalize().unwrap_or_else(|_| source.clone());
        let outside: Vec<_> = compiled
            .iter()
            .filter(|path| !path.starts_with(&src))
            .collect();
        assert!(
            outside.is_empty(),
            "rustc compiled source into this crate from outside `src`: {outside:#?}. A module \
             reached that way is one the walk above never reads"
        );
        let mut walked = std::collections::BTreeSet::new();
        let mut stack = vec![source.clone()];
        while let Some(directory) = stack.pop() {
            for entry in std::fs::read_dir(&directory).expect("a source directory") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    walked.insert(path.canonicalize().unwrap_or(path));
                }
            }
        }
        let unwalked: Vec<_> = compiled.difference(&walked).collect();
        assert!(
            unwalked.is_empty(),
            "rustc compiled these sources and the walk did not read them: {unwalked:#?}"
        );

        // **And the shipped build's list too.** The test binary's dep-info does not see a module
        // the test build leaves out: slice S5's review put `#[cfg(not(test))]` on a `cfg_attr` path
        // module outside `src` that re-exported the floor's type, and the binary built a floor from
        // nothing with every suite green. So rustc is asked for the dep-info of the lib as a release
        // links it — no features, which is what the binary's normal edge enables — and every source
        // in it must be under `src` and walked.
        //
        // **Both profiles**, because round 2 of the same review moved the module behind
        // `#[cfg(not(debug_assertions))]` and the debug build stopped compiling it: the lib a
        // release links is the release build's, and a check of the debug build alone is a check of
        // a build nobody ships.
        let runtime = workspace
            .canonicalize()
            .unwrap_or_else(|_| workspace.to_path_buf());
        for profile in [&[][..], &["--release"][..]] {
            let scratch = std::env::temp_dir().join(format!(
                "tentaforge-serving-shipped-{}-{}",
                std::process::id(),
                profile.len()
            ));
            std::fs::create_dir_all(&scratch).expect("a private scratch directory");
            let shipped_info = scratch.join("shipped.d");
            let output = std::process::Command::new(
                std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()),
            )
            .current_dir(&runtime)
            .args(["rustc", "-p", "tenta-serving", "--lib"])
            .args(profile)
            .arg("--")
            .arg(format!("--emit=dep-info={}", shipped_info.display()))
            .output()
            .expect("cargo rustc starts");
            let shipped = std::fs::read_to_string(&shipped_info);
            let _ = std::fs::remove_dir_all(&scratch);
            assert!(
                output.status.success(),
                "cargo rustc for the shipped lib ({profile:?}) failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let shipped: std::collections::BTreeSet<_> = shipped
                .expect("rustc wrote the shipped lib's dep-info")
                .lines()
                .next()
                .and_then(|line| line.split_once(": "))
                .map(|(_, rest)| rest.to_owned())
                .expect("dep-info names the sources after the target")
                .split_whitespace()
                .map(|name| runtime.join(name))
                .map(|path| path.canonicalize().unwrap_or(path))
                .filter(|path| *path != manifest_file)
                .collect();
            assert!(shipped.len() > 10, "the shipped dep-info is vacuous");
            let stray: Vec<_> = shipped
                .iter()
                .filter(|path| !path.starts_with(&src) || !walked.contains(*path))
                .collect();
            assert!(
                stray.is_empty(),
                "the shipped lib ({profile:?}) compiles sources outside `src` or unwalked: {stray:#?}"
            );
        }
    }

    /// **The host counts a host-resident weight statement only as far as the manifest's BF16 embedding holds it.**
    ///
    /// **Mutation.** Count a claim as made, or count one beside a non-BF16 embedding: this fails.
    #[test]
    fn a_host_resident_claim_is_counted_only_as_far_as_the_manifest_bf16_embedding_holds_it() {
        use super::host_resident_counted;
        use tenta_core_types::encoding_code::BF16_RESIDENT;
        assert_eq!(
            host_resident_counted(1_000, Some((BF16_RESIDENT, 1_000))),
            1_000
        );
        assert_eq!(
            host_resident_counted(2_000, Some((BF16_RESIDENT, 1_000))),
            1_000
        );
        assert_eq!(
            host_resident_counted(500, Some((BF16_RESIDENT, 1_000))),
            500
        );
        // a raw `Q8_0` embedding (code 9), as a `qwen4-exp` GGUF keeps it
        assert_eq!(host_resident_counted(500, Some((9, 1_000))), 500);
        assert_eq!(host_resident_counted(1_000, Some((6, 1_000))), 0);
        // a K-quant embedding is host-resident too, held to its own length (the 27B Q4_K_M file's Q4_K table: 715,161,600 bytes)
        assert_eq!(
            host_resident_counted(2_539_683_840, Some((3, 715_161_600))),
            715_161_600
        );
        assert_eq!(
            host_resident_counted(2_539_683_840, Some((4, 1_042_944_000))),
            1_042_944_000
        );
        assert_eq!(host_resident_counted(1_000, None), 0);
        assert_eq!(host_resident_counted(0, Some((BF16_RESIDENT, 1_000))), 0);
    }
}
