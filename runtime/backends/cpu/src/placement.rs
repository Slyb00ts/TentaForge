// =============================================================================
// File: placement.rs
// Description: What this device is, for placement, answered before anything is placed on it
//              (ADR-0039, ABI 14 group 18): one tier of host memory, sized from the operating
//              system, the page it maps memory in, the reserve its kernel keeps — and a refusal
//              for the two figures only a model engine could give.
// Example: let report = placement::report(&PlacementFigures::read(), Some(free))?;
// =============================================================================

//! **One tier, because there is one memory.** The CPU backend's device is the machine it runs on,
//! and its "device memory" is host memory: a report of two tiers would describe a bus that is not
//! there. ADR-0039 lets a unified backend say exactly this — one tier, host figures zero — and
//! models nothing further about unified memory (the disposition's point 5).
//!
//! **Every figure is the operating system's, less what this backend has promised.**
//!
//! | figure | source |
//! | --- | --- |
//! | `device_total` | `MemTotal` of `/proc/meminfo`: the machine |
//! | `device_free` | `MemAvailable` of `/proc/meminfo` at the backend's first report (at most `MemTotal`; what the ledger had backed then added back), less everything the device's ledger has reserved since, backed or promised, each charged at the page: the measured figure, moved by exactly what this backend holds whether or not the allocator's pages show in `MemAvailable` (another process's later use is read live at every begin and growth) |
//! | `allocation_granule`, `alignment` | the page the kernel maps memory in: `AT_PAGESZ` of `/proc/self/auxv`, which is what `sysconf(_SC_PAGESIZE)` answers |
//! | `driver_headroom` | the resident budget's operating-system reserve, `max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` (`memory_budget::os_reserve`) |
//! | `block_positions` | 16: actual native FP16 encoder cache blocks |
//!
//! **One measured ledger** (owner decision of 2026-11-17, ADR-0016 amendment of that date). Every
//! model family, the graph session's 1 GiB class quota and ordinary allocations are charged to the
//! device's one ledger, which has no bound of its own; a model's begin is held to the resident
//! budget, `MemAvailable` less the operating-system reserve and the unbacked promises. The report
//! answers that figure as the backend's first reading left it: `device_free - driver_headroom` is
//! the budget the next begin is held to while no other process has moved the machine, so a pool the
//! host cuts from it is one the backend holds. The total is `MemTotal`, the machine.
//! Graph/model capacities are never additive banks.
//!
//! **Every byte the ledger backs is written when it is made.** Each engine makes its buffers by reserving and then
//! filling them (`encoder::buffer`, `hybrid_engine::zeroed`, `vision_engine::zeroed`), so a backed byte is a resident
//! page, the report (the first reading less what the ledger holds) and the live room move together through the
//! backend's own holdings, and an admission held to the live room is never handed more than the report. A buffer left
//! for the kernel to fault in later would break that and would need the report's rule (the smaller of the live room
//! and the report), as on the Apple GPU. The tests' `written_at_once` holds each helper to it.
//!
//! **Supported encoder geometry is sized from actual allocations.** Native kind4/kind6 consumers
//! use FP16 keys and values and separately charged F32 working buffers. Unsupported shapes or
//! encodings are refused before any growth; graph arena sizing remains its separate load answer.
//!
//! **Where the operating system does not say, the report is refused, not defaulted.** Off Linux,
//! or on a kernel that hides one of these files, [`PlacementFigures::read`] answers `None` for the
//! figure it could not read and [`report`] refuses by name: a device whose page nobody measured
//! cannot be placed on (the disposition's point 3).

use crate::encoder_load::CpuResidentError;
use crate::error::{CpuRefusal, CpuResult};
pub(crate) use tenta_cache::one_budget::PoolMode;
use tenta_device::plugin::repr::{PlacementCapabilitiesRepr, WorkspacePolicyRepr};

/// **The pool mode a workspace's policy names** (ABI 50): `POOL_ONE_BUDGET` is
/// [`PoolMode::OneBudget`], every other pool kind [`PoolMode::Seats`], whose answers are byte for
/// byte what they were.
#[must_use]
pub(crate) const fn pool_mode(policy: &WorkspacePolicyRepr) -> PoolMode {
    if policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET {
        PoolMode::OneBudget
    } else {
        PoolMode::Seats
    }
}

/// **`P`, the one budget a workspace's records are drawn from** (ABI 50): the policy's `pool_value`
/// under `POOL_ONE_BUDGET`, `None` under every other pool kind.
#[must_use]
pub(crate) const fn one_budget(policy: &WorkspacePolicyRepr) -> Option<u64> {
    if policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET {
        Some(policy.pool_value)
    } else {
        None
    }
}

/// **A load's accounting is its workspace's** (ABI 50): the plan names `pool-accounting`
/// (`planned`, [`crate::precision::EncoderPrecision::pool_mode`]) exactly when the policy's pool
/// kind is `POOL_ONE_BUDGET`. Checked where a plan is set and again at the seal, so a load that set
/// no plan is never sealed under one budget with the other accounting.
///
/// # Errors
///
/// `INVALID` for either mismatch, naming both sides.
pub(crate) fn accounting_is_the_workspaces(
    planned: PoolMode,
    policy: &WorkspacePolicyRepr,
) -> Result<(), CpuResidentError> {
    if planned == pool_mode(policy) {
        return Ok(());
    }
    Err(CpuResidentError::invalid(format!(
        "the plan {} the one-budget accounting (pool-accounting) and the workspace's pool kind is {}",
        if planned == PoolMode::OneBudget {
            "names"
        } else {
            "does not name"
        },
        policy.pool_kind
    )))
}

/// `AT_PAGESZ`, the auxiliary-vector entry the kernel writes the page size into (`<elf.h>`).
#[cfg_attr(any(target_os = "macos", target_os = "windows"), allow(dead_code))]
const AT_PAGESZ: usize = 6;
/// `AT_NULL`, the entry that ends the auxiliary vector.
#[cfg_attr(any(target_os = "macos", target_os = "windows"), allow(dead_code))]
const AT_NULL: usize = 0;

/// **The operating system's figures, as read once.** Each is `None` where it could not be read, so
/// the refusal can say which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlacementFigures {
    /// `MemTotal`, in bytes.
    pub(crate) total: Option<u64>,
    /// `MemAvailable`, in bytes.
    pub(crate) available: Option<u64>,
    /// The page, in bytes.
    pub(crate) page: Option<u64>,
    /// `vm.min_free_kbytes`, in bytes.
    pub(crate) kernel_reserve: Option<u64>,
}

impl PlacementFigures {
    /// **Reads all four now.** No figure is guessed: a file that is missing or does not parse is a
    /// `None`.
    #[must_use]
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    pub(crate) fn read() -> Self {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
        let field = |name: &str| {
            meminfo
                .as_deref()
                .and_then(|text| meminfo_bytes(text, name))
        };
        Self {
            total: field("MemTotal"),
            available: field("MemAvailable"),
            page: page(),
            kernel_reserve: std::fs::read_to_string("/proc/sys/vm/min_free_kbytes")
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok())
                .and_then(|kib| kib.checked_mul(1024)),
        }
    }

    /// **The same four figures on Windows**: the physical memory counters and the page from `kernel32`. Windows publishes no free-page floor like
    /// `vm.min_free_kbytes`; the reserve this backend keeps free for the system there is its own policy, 1/64 of the physical memory (the host's analogue of
    /// the GPU driver's headroom), stated here and not read from the operating system.
    #[must_use]
    #[cfg(target_os = "windows")]
    pub(crate) fn read() -> Self {
        let memory = crate::ffi::windows::memory();
        Self {
            total: memory.map(|(total, _)| total),
            available: memory.map(|(_, available)| available),
            page: page(),
            kernel_reserve: memory.map(|(total, _)| (total / 64).max(1)),
        }
    }

    /// **The same four figures on macOS** (TF-P02-096): the memory size, the room the kernel can
    /// give without paging out anonymous memory (free, pageable file-backed and unwired
    /// purgeable pages, as the Apple backend counts them), the page, and the free target the
    /// kernel keeps for itself.
    #[must_use]
    #[cfg(target_os = "macos")]
    pub(crate) fn read() -> Self {
        use crate::ffi::darwin::sysctl_unsigned;
        let page = page();
        let pages = |name: &std::ffi::CStr| sysctl_unsigned(name);
        let available = (|| {
            let free = pages(c"vm.page_free_count")?;
            let file_backed = pages(c"vm.page_pageable_external_count")?;
            let purgeable = pages(c"vm.page_purgeable_count")?
                .saturating_sub(pages(c"vm.page_purgeable_wired_count")?);
            free.checked_add(file_backed)?
                .checked_add(purgeable)?
                .checked_mul(page?)
        })();
        Self {
            total: sysctl_unsigned(c"hw.memsize"),
            available,
            page,
            kernel_reserve: pages(c"vm.vm_page_free_target").and_then(|p| p.checked_mul(page?)),
        }
    }
}

/// **One `/proc/meminfo` field in bytes**: `Name:   <n> kB`. Any other unit, or none, is refused:
/// the kernel has written `kB` for every one of these since `MemAvailable` existed, and a line in
/// another shape is not one this reader understands.
#[must_use]
#[cfg_attr(any(target_os = "macos", target_os = "windows"), allow(dead_code))]
pub(crate) fn meminfo_bytes(text: &str, name: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let (key, rest) = line.split_once(':')?;
        if key != name {
            return None;
        }
        let mut words = rest.split_whitespace();
        let value = words.next()?.parse::<u64>().ok()?;
        match (words.next(), words.next()) {
            (Some("kB"), None) => value.checked_mul(1024),
            _ => None,
        }
    })
}

/// **One entry of an auxiliary vector**: pairs of native-endian words, ended by `AT_NULL`. `None`
/// when the entry is absent or the vector is cut short.
#[must_use]
#[cfg_attr(any(target_os = "macos", target_os = "windows"), allow(dead_code))]
pub(crate) fn auxv_value(bytes: &[u8], wanted: usize) -> Option<usize> {
    let word = std::mem::size_of::<usize>();
    let read = |chunk: &[u8]| {
        let mut buffer = [0_u8; std::mem::size_of::<usize>()];
        buffer.copy_from_slice(chunk);
        usize::from_ne_bytes(buffer)
    };
    for pair in bytes.chunks_exact(2 * word) {
        let (key, value) = pair.split_at(word);
        match read(key) {
            AT_NULL => return None,
            key if key == wanted => return Some(read(value)),
            _ => {}
        }
    }
    None
}

/// **What this device is, for placement**, from the operating system's figures and `free`, the
/// backend's own free figure (the incarnation's first `MemAvailable` reading less everything the
/// device's ledger has reserved since; `None` answers `MemAvailable` as read).
///
/// # Errors
///
/// [`CpuRefusal::PlacementUnanswered`], naming the figure: a total, an available figure, a page or
/// a kernel reserve the operating system did not give, or a page that is not a power of two.
pub(crate) fn report(
    figures: &PlacementFigures,
    free: Option<u64>,
) -> CpuResult<PlacementCapabilitiesRepr> {
    let total = figures.total.ok_or(CpuRefusal::PlacementUnanswered(
        "the operating system does not say how much memory the machine has (MemTotal)",
    ))?;
    let available = figures.available.ok_or(CpuRefusal::PlacementUnanswered(
        "the operating system does not say how much memory is available (MemAvailable)",
    ))?;
    let page = figures.page.filter(|page| page.is_power_of_two()).ok_or(
        CpuRefusal::PlacementUnanswered(
            "the operating system does not say what page it maps memory in (AT_PAGESZ)",
        ),
    )?;
    let reserve = figures
        .kernel_reserve
        .filter(|reserve| *reserve > 0)
        .ok_or(CpuRefusal::PlacementUnanswered(
            "the operating system does not say what memory its kernel keeps free \
             (vm.min_free_kbytes)",
        ))?;
    Ok(PlacementCapabilitiesRepr {
        struct_size: std::mem::size_of::<PlacementCapabilitiesRepr>(),
        tier_count: PlacementCapabilitiesRepr::ONE_TIER,
        reserved: 0,
        // `MemAvailable` is a figure of the same machine as the total and can only exceed it on a
        // kernel that miscounts; the total bounds it rather than letting the host refuse the device
        // for the kernel's arithmetic. Every byte this backend holds is taken off it once (R1-1).
        device_free: free.unwrap_or(available).min(total),
        device_total: total,
        host_free: 0,
        host_total: 0,
        // The page the kernel maps host memory in. The seam a split would fall on is the same page;
        // there is no second tier to split towards, but the figure is the device's.
        allocation_granule: page,
        alignment: page,
        // **The headroom is the resident budget's operating-system reserve** (ADR-0016 amendment of
        // 2026-11-17): a fit that spent `MemAvailable` to the byte would put the machine at the
        // watermark below which every allocation, this process's included, stalls in direct
        // reclaim. Every model's begin leaves `max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` free,
        // so the report leaves the same: what the host cuts from `device_free` less it is what the
        // begin holds a load to. It is the host's analogue of the GPU driver's headroom.
        driver_headroom: crate::memory_budget::os_reserve(total, reserve).min(total),
        block_positions: CPU_CACHE_BLOCK_POSITIONS as u64,
        // Native encoder request scratch covers its admitted selected context.
        prefill_chunk_positions: 8192,
    })
}

/// **The page the kernel maps memory in, read once for the process** — `None` where the operating
/// system does not say. The one source of the page: `alloc` charges a buffer in it (one byte where
/// it is unknown) and the report declares it as its granule, or refuses to describe the device
/// (the review's R4-2).
pub(crate) fn page() -> Option<u64> {
    static PAGE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            crate::ffi::darwin::page_bytes().filter(|page| page.is_power_of_two())
        }
        #[cfg(target_os = "windows")]
        {
            crate::ffi::windows::page_bytes().filter(|page| page.is_power_of_two())
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            std::fs::read("/proc/self/auxv")
                .ok()
                .and_then(|bytes| auxv_value(&bytes, AT_PAGESZ))
                .and_then(|page| u64::try_from(page).ok())
                .filter(|page| page.is_power_of_two())
        }
    })
}

/// Tests: **whether making `made` bytes with `make` raised the process's resident memory by most of them** (Linux,
/// `/proc/self/statm`): at least three quarters, the bound a machine with transparent huge pages and other tests
/// running in the process still meets, since resident memory is counted in whole pages and another thread's free can
/// lower it meanwhile; one of five tries must show it, and these tests run one at a time. The buffer is kept until
/// after the reading. Where `/proc/self/statm` cannot be read the test says `SKIPPED` and passes.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn written_at_once<T>(made: u64, make: impl Fn() -> Vec<T>) -> bool {
    // one at a time: each of these tests frees what it made, which would lower another's reading
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (0..5).any(|_| {
        let Some(before) = resident_bytes() else {
            eprintln!("SKIPPED: resident memory is not readable here (/proc/self/statm)");
            return true;
        };
        let buffer = make();
        let risen = resident_bytes().map_or(u64::MAX, |after| after.saturating_sub(before));
        std::hint::black_box(&buffer);
        risen >= made / 4 * 3
    })
}

/// Tests: the process's resident memory now (Linux, `/proc/self/statm`'s second field in pages).
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn resident_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * page_bytes())
}

/// The positions of one cache block the placement report states (the native FP16 cache's block).
pub(crate) const CPU_CACHE_BLOCK_POSITIONS: usize = 16;

/// The unit `alloc` charges a buffer in: [`page`], or one byte where it is unknown.
pub(crate) fn page_bytes() -> u64 {
    page().unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn figures() -> PlacementFigures {
        PlacementFigures {
            total: Some(64 << 30),
            available: Some(50 << 30),
            page: Some(4096),
            kernel_reserve: Some(66 << 20),
        }
    }

    /// **What the operating system did not say is refused, by name, and not defaulted** (the
    /// disposition's point 3): no total, no available figure, no page, a page that is not a power
    /// of two, no reserve or a zero one.
    ///
    /// **Mutation.** Default any of them: its row fails.
    #[test]
    fn a_figure_the_operating_system_did_not_give_is_refused() {
        let base = figures();
        assert!(report(&base, None).is_ok());
        for (case, figures) in [
            (
                "no total",
                PlacementFigures {
                    total: None,
                    ..base
                },
            ),
            (
                "no available figure",
                PlacementFigures {
                    available: None,
                    ..base
                },
            ),
            ("no page", PlacementFigures { page: None, ..base }),
            (
                "a page that is not a power of two",
                PlacementFigures {
                    page: Some(3000),
                    ..base
                },
            ),
            (
                "a zero page",
                PlacementFigures {
                    page: Some(0),
                    ..base
                },
            ),
            (
                "no reserve",
                PlacementFigures {
                    kernel_reserve: None,
                    ..base
                },
            ),
            (
                "a zero reserve",
                PlacementFigures {
                    kernel_reserve: Some(0),
                    ..base
                },
            ),
        ] {
            assert!(
                matches!(
                    report(&figures, None),
                    Err(CpuRefusal::PlacementUnanswered(_))
                ),
                "{case}"
            );
        }
    }

    /// **The report is the measured figures, placed where ADR-0039 says** (ADR-0016 amendment of 2026-11-17): one
    /// tier, free the backend's own figure (the first reading less what its ledger reserved since) or the available memory
    /// itself, never past the total, the page as granule and alignment, the resident budget's reserve
    /// `max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` as headroom, no pool; so with nothing held `device_free -
    /// driver_headroom` is the measured budget a begin is held to, and the host admits it. No 4 GiB: a machine of 64 GiB
    /// with 50 available answers 50 free.
    ///
    /// **Mutation.** Report a second tier, a pool block, free past the total, free bounded by a policy figure, free that
    /// ignores the backend's own figure, or a headroom other than the resident reserve: this fails.
    #[test]
    fn the_report_is_the_measured_figures() {
        let base = figures();
        let idle = report(&base, None).expect("a report");
        assert_eq!(idle.admit(), Ok(()));
        assert_eq!(idle.tier_count, PlacementCapabilitiesRepr::ONE_TIER);
        assert_eq!(
            (idle.host_free, idle.host_total, idle.block_positions),
            (0, 0, 16)
        );
        assert_eq!((idle.device_free, idle.device_total), (50 << 30, 64 << 30));
        assert_eq!((idle.allocation_granule, idle.alignment), (4096, 4096));
        // MemTotal / 16 = 4 GiB is the largest of the three terms here
        assert_eq!(idle.driver_headroom, 4 << 30);
        let budget = crate::memory_budget::ResidentBudget::measure(
            base.total,
            base.available,
            base.kernel_reserve,
        )
        .expect("measured");
        assert_eq!(idle.device_free - idle.driver_headroom, budget.budget);
        let promised = report(&base, Some(47 << 30)).expect("a report");
        assert_eq!(
            (promised.device_free, promised.device_total),
            (47 << 30, 64 << 30),
            "the backend's own figure, what its ledger reserved off"
        );
        let past = report(
            &PlacementFigures {
                available: Some(70 << 30),
                ..base
            },
            None,
        )
        .expect("a report");
        assert_eq!(
            past.device_free,
            64 << 30,
            "the total bounds the available figure"
        );
        let small = report(
            &PlacementFigures {
                total: Some(16 << 30),
                available: Some(1 << 30),
                ..base
            },
            Some(0),
        )
        .expect("a report");
        assert_eq!(small.device_free, 0, "a ledger that reserved all of it");
        assert_eq!(small.driver_headroom, 2 << 30, "the 2 GiB floor");
        let kernel = report(
            &PlacementFigures {
                total: Some(16 << 30),
                kernel_reserve: Some(3 << 30),
                ..base
            },
            None,
        )
        .expect("a report");
        assert_eq!(kernel.driver_headroom, 3 << 30, "the kernel's own reserve");
        for report in [promised, past, small, kernel] {
            assert_eq!(report.admit(), Ok(()));
        }
    }

    /// **A load's accounting is its workspace's** (ABI 50): `POOL_ONE_BUDGET` alone is one budget
    /// and names `P`; the plan's accounting matches the pool kind or is refused `INVALID`, in both
    /// directions, and every other pool kind keeps the other accounting.
    ///
    /// **Mutation caught:** another pool kind read as one budget, or either mismatch let through.
    #[test]
    fn a_loads_accounting_is_its_workspaces() {
        let policy = |pool_kind, pool_value| WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind,
            pool_reserved: 0,
            pool_value,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 32,
            seats_reserved: 0,
            selected_context: 4096,
            prefill_chunk_tokens: 256,
        };
        let budget = policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, 3 << 30);
        assert_eq!(pool_mode(&budget), PoolMode::OneBudget);
        assert_eq!(one_budget(&budget), Some(3 << 30));
        assert!(accounting_is_the_workspaces(PoolMode::OneBudget, &budget).is_ok());
        let refused = accounting_is_the_workspaces(PoolMode::Seats, &budget).expect_err("refused");
        assert_eq!(
            refused.status(),
            tenta_device::plugin::status::Status::INVALID
        );
        for (kind, value) in [
            (WorkspacePolicyRepr::POOL_WHOLE, 0),
            (WorkspacePolicyRepr::POOL_POSITIONS, 4096),
            (WorkspacePolicyRepr::POOL_FIT_DEVICE, 0),
            (WorkspacePolicyRepr::POOL_FIT_BUDGET, 3 << 30),
        ] {
            let other = policy(kind, value);
            assert_eq!(pool_mode(&other), PoolMode::Seats, "kind {kind}");
            assert_eq!(one_budget(&other), None, "kind {kind}");
            assert!(accounting_is_the_workspaces(PoolMode::Seats, &other).is_ok());
            let refused =
                accounting_is_the_workspaces(PoolMode::OneBudget, &other).expect_err("refused");
            assert_eq!(
                refused.status(),
                tenta_device::plugin::status::Status::INVALID
            );
        }
    }

    /// **The readers take the kernel's shapes and refuse others.**
    #[test]
    fn the_readers_take_the_kernels_shapes_and_refuse_others() {
        let text = "MemTotal:       64951416 kB\nMemFree:  1 kB\nMemAvailable:   52785132 kB\n";
        assert_eq!(meminfo_bytes(text, "MemTotal"), Some(64_951_416 * 1024));
        assert_eq!(meminfo_bytes(text, "MemAvailable"), Some(52_785_132 * 1024));
        assert_eq!(meminfo_bytes(text, "Mem"), None);
        assert_eq!(meminfo_bytes("MemTotal: 5 MB\n", "MemTotal"), None);
        assert_eq!(meminfo_bytes("MemTotal: 5\n", "MemTotal"), None);
        let word = std::mem::size_of::<usize>();
        let mut vector = Vec::new();
        for (key, value) in [(33_usize, 7_usize), (AT_PAGESZ, 16_384), (AT_NULL, 0)] {
            vector.extend_from_slice(&key.to_ne_bytes());
            vector.extend_from_slice(&value.to_ne_bytes());
        }
        assert_eq!(auxv_value(&vector, AT_PAGESZ), Some(16_384));
        assert_eq!(auxv_value(&vector, 99), None);
        assert_eq!(
            auxv_value(&vector[..word * 3], AT_PAGESZ),
            None,
            "cut short"
        );
        let ended = [
            AT_NULL.to_ne_bytes(),
            0_usize.to_ne_bytes(),
            AT_PAGESZ.to_ne_bytes(),
            4096_usize.to_ne_bytes(),
        ]
        .concat();
        assert_eq!(
            auxv_value(&ended, AT_PAGESZ),
            None,
            "nothing past the end is read"
        );
    }
}
