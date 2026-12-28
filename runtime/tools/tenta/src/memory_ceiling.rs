// =============================================================================
// File: memory_ceiling.rs
// Description: The two ceilings over what a server holds (owner decisions of 2026-11-12): `--vram`
//              on each device (weights, working sets, drafter, tower and key and value pool, 90 % of
//              what the device had available by default) and `--ram` in host memory (weights and
//              pool parts in host memory, the swap store, the prefix cache's memory tier, snapshots,
//              the drafter's host tables, 90 % of the host's available memory by default).
// Example: let ceiling = MemoryCeiling::device(arguments.memory); let bytes = ceiling.bytes_on(available, total)?;
// =============================================================================

//! **One ceiling for the whole device, as vLLM's `gpu_memory_utilization`, and one for host
//! memory the same way** (owner decisions of 2026-11-12, ADR-0039 amendment of that date). Before
//! them `--vram` sized the key and value pool alone, and nothing bounded what the engine held on
//! the card or in host memory as a whole: an RTX 4090 of 25.8 GB serving Qwen 3.8 27B Q4_K_M took
//! 24.1 GB. Now `--vram <size|N%>` is the most this server may hold on each device it uses and
//! `--ram <size|N%>` the most it holds in host memory; a percentage is a share of what was
//! **available** when the server started (free before it took anything), a size is absolute. The
//! defaults are [`DEVICE_DEFAULT_PERCENT`] of each device ([`default_share`]: more on a discrete card that drives no display)
//! and [`RAM_DEFAULT_PERCENT`] of the host.
//! Every figure the host plans with comes off readings held under them ([`free_under_holding`]), so the
//! weights, the working sets of the slots it counts, the drafter and the tower are placed first, a
//! part that does not fit goes to the next tier where the backend offers one, the host stores'
//! defaults are cut to what is left ([`cut_host_stores`]), and the pool is what the device's
//! ceiling leaves. A tensor group or a span is held to it card by card.

use std::fmt;

/// The device ceiling without `--vram`: this share of what each device had available, but for a discrete card without a monitor
/// whose target has a row ([`default_share`], `backend::DEVICE_DEFAULT_PERCENT_BY_TARGET`).
pub(crate) const DEVICE_DEFAULT_PERCENT: u64 = 90;

/// The host ceiling without `--ram`: this share of the host memory available at the start.
pub(crate) const RAM_DEFAULT_PERCENT: u64 = 90;

/// What the operator wrote after `--vram` or `--ram`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryAsk {
    /// An exact number of bytes (`24GiB`).
    Bytes(u64),
    /// A share of what was available at the start (`70%`), in whole percent, 1..=100.
    Percent(u64),
}

/// Reads the word after `flag` (`--vram`, `--ram`): a size in the vocabulary of `--vram-budget`
/// (`8GiB`, `512MiB`, a plain number of bytes) or a whole percentage of what was available (`70%`).
///
/// # Errors
///
/// A word that is neither, a zero, or a percentage past 100.
pub(crate) fn parse(word: &str, flag: &str) -> Result<MemoryAsk, String> {
    let text = word.trim();
    let refuse = |why: &str| {
        format!(
            "{flag} {word} is not a ceiling this build can read: {why}. It is a size (`24GiB`, \
             `512MiB`, a plain number of bytes) or a percentage of the memory available when the \
             server starts (`70%`)"
        )
    };
    if let Some(digits) = text.strip_suffix('%') {
        let Ok(percent) = digits.trim().parse::<u64>() else {
            return Err(refuse("the percentage is not a whole number"));
        };
        if percent == 0 || percent > 100 {
            return Err(refuse("a percentage is between 1 and 100"));
        }
        return Ok(MemoryAsk::Percent(percent));
    }
    let (digits, scale) = match text {
        rest if rest.ends_with("KiB") => (rest.trim_end_matches("KiB"), 1024_u64),
        rest if rest.ends_with("MiB") => (rest.trim_end_matches("MiB"), 1024 * 1024),
        rest if rest.ends_with("GiB") => (rest.trim_end_matches("GiB"), 1024 * 1024 * 1024),
        rest => (rest, 1),
    };
    let Ok(count) = digits.trim().parse::<u64>() else {
        return Err(refuse("it is not a whole number of the unit it names"));
    };
    let bytes = count
        .checked_mul(scale)
        .ok_or_else(|| refuse("it is larger than this build can express"))?;
    if bytes == 0 {
        return Err(refuse("a ceiling of nothing holds nothing"));
    }
    Ok(MemoryAsk::Bytes(bytes))
}

/// **A ceiling a server holds itself to**: on each device (`--vram`) or in host memory
/// (`--ram`), what the operator wrote or the default share of what was available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryCeiling {
    ask: MemoryAsk,
    written: bool,
    flag: &'static str,
    /// **Whether it holds only a device whose memory is the host's own** ([`Self::device_where_unified`]), and then
    /// whether `--ram` was written beside it and the command's word; `None` for a ceiling over every device.
    where_unified: Option<(bool, &'static str)>,
}

impl MemoryCeiling {
    /// The device ceiling of `written` (`--vram`), or [`DEVICE_DEFAULT_PERCENT`].
    pub(crate) const fn device(written: Option<MemoryAsk>) -> Self {
        Self::of(written, DEVICE_DEFAULT_PERCENT, "--vram")
    }

    /// **The NVMe ceiling of `written`** (`--nvme`, the owner's three tiers of 2026-11-21): a size or a share of the disk's
    /// free bytes; it has no default, since no byte goes to disk unwritten.
    pub(crate) const fn nvme(written: MemoryAsk) -> Self {
        Self::of(Some(written), 0, "--nvme")
    }

    /// The host ceiling of `written` (`--ram`), or [`RAM_DEFAULT_PERCENT`].
    pub(crate) const fn ram(written: Option<MemoryAsk>) -> Self {
        Self::of(written, RAM_DEFAULT_PERCENT, "--ram")
    }

    /// **A one-shot command's device ceiling** (owner decision of 2026-11-19: `run`, `bench`, `gate` and
    /// `batch-device` plan under `serve`'s ceiling, [`DEVICE_DEFAULT_PERCENT`] of what was available at the start or
    /// what `--vram` wrote, **on a device that shares the host's memory**, a GB10, an Apple GPU, the CPU; on a
    /// discrete card nothing changes). Whether a device is such is known only at its first reading, after the
    /// ceiling must be set, so the ceiling carries the condition: on a discrete card it is no ceiling to anything
    /// that asks, and a written `--vram` or `--ram` (`ram_written`) is refused by name at that reading
    /// ([`Self::refused_on_a_discrete_card`]).
    pub(crate) const fn device_where_unified(
        written: Option<MemoryAsk>,
        ram_written: bool,
        command: &'static str,
    ) -> Self {
        let mut ceiling = Self::of(written, DEVICE_DEFAULT_PERCENT, "--vram");
        ceiling.where_unified = Some((ram_written, command));
        ceiling
    }

    /// Whether it holds only a device whose memory is the host's own ([`Self::device_where_unified`]).
    pub(crate) const fn only_where_unified(self) -> bool {
        self.where_unified.is_some()
    }

    /// **The refusal of a one-shot command's written ceiling on a discrete card**, naming the flag, or `None` where
    /// nothing was written (the default then simply does not apply there): the owner opened the ceiling to one-shot
    /// commands only where the device shares the host's memory, so on a card with memory of its own the flags stay
    /// refused as they always were, said at the device's first reading, before anything is loaded.
    pub(crate) fn refused_on_a_discrete_card(self) -> Option<String> {
        let (flag, command) = match (self.written, self.where_unified) {
            (true, Some((_, command))) => ("--vram", command),
            (false, Some((true, command))) => ("--ram", command),
            _ => return None,
        };
        // what the command does on a card with memory of its own, in its own words: `batch-device` loads the pool
        // it is given and answers no prompt (the review of 4e69c087d: "cuts its cache for the one prompt" was said
        // of it too)
        let as_always = if command == "batch-device" {
            "loads the pool it is given".to_owned()
        } else {
            "cuts its cache for the one prompt it answers".to_owned()
        };
        Some(format!(
            "{flag} is a ceiling over everything `serve` holds; `{command}` takes it only on a device whose memory \
             is the host's own (a GB10, an Apple GPU, the CPU), where it plans under serve's ceiling, and this \
             device has memory of its own: there `{command}` {as_always}, as it always did. Nothing was loaded"
        ))
    }

    const fn of(written: Option<MemoryAsk>, default: u64, flag: &'static str) -> Self {
        match written {
            Some(ask) => Self {
                ask,
                written: true,
                flag,
                where_unified: None,
            },
            None => Self {
                ask: MemoryAsk::Percent(default),
                written: false,
                flag,
                where_unified: None,
            },
        }
    }

    /// Whether the operator wrote it.
    pub(crate) const fn written(self) -> bool {
        self.written
    }

    /// **The same ceiling at another default**, `bytes` (an unwritten ceiling only: it stays the default, said so).
    pub(crate) const fn defaulting_to_bytes(self, bytes: u64) -> Self {
        if self.written {
            self
        } else {
            Self {
                ask: MemoryAsk::Bytes(bytes),
                ..self
            }
        }
    }

    /// **The same ceiling at another default share**, `percent` (an unwritten ceiling only: a written one is every card's).
    pub(crate) const fn defaulting_to_percent(self, percent: u64) -> Self {
        if self.written {
            self
        } else {
            Self {
                ask: MemoryAsk::Percent(percent),
                ..self
            }
        }
    }

    /// Where it came from, as the start line names it: the flag, or `default`.
    pub(crate) const fn source(self) -> &'static str {
        if self.written { self.flag } else { "default" }
    }

    /// The flag that sets it.
    pub(crate) const fn flag(self) -> &'static str {
        self.flag
    }

    /// Whether it is a share of what was available (and so needs that reading).
    pub(crate) const fn is_a_share(self) -> bool {
        matches!(self.ask, MemoryAsk::Percent(_))
    }

    /// **The ceiling's bytes on a memory of `total` bytes that had `available` free when the server
    /// started** (before it took anything): the size written, or the share of what was available.
    ///
    /// # Errors
    ///
    /// A written size past the memory's total, naming both: that ceiling is no ceiling there.
    pub(crate) fn bytes_on(self, available: u64, total: u64) -> Result<u64, String> {
        match self.ask {
            MemoryAsk::Percent(percent) => Ok(u64::try_from(
                u128::from(available) * u128::from(percent) / 100,
            )
            .unwrap_or(u64::MAX)),
            MemoryAsk::Bytes(bytes) if bytes > total => Err(format!(
                "{} {bytes} bytes is more than the {total} bytes this memory has in all; the \
                 ceiling is the most this server holds there. Nothing was loaded. Name a smaller \
                 size, or a percentage of what is available",
                self.flag
            )),
            MemoryAsk::Bytes(bytes) => Ok(bytes),
        }
    }

    /// `<bytes> (<share>% of <available> available of <total>)`, the ceiling as the start line
    /// names it (a size's share is its part of what was available).
    pub(crate) fn describe(self, available: u64, total: u64) -> String {
        let bytes = self.bytes_on(available, total).unwrap_or(total);
        let share = match self.ask {
            MemoryAsk::Percent(percent) => percent.to_string(),
            MemoryAsk::Bytes(_) => {
                let tenths = u128::from(bytes) * 1000 / u128::from(available.max(1));
                format!("{}.{}", tenths / 10, tenths % 10)
            }
        };
        format!("{bytes} ({share}% of {available} available of {total})")
    }
}

/// **What the system says of a card's outputs.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Outputs {
    /// It lists some, and nothing is plugged into any.
    Free,
    /// Something is plugged into this one.
    Monitor(String),
    /// It lists none for the card, or one of them says neither: a monitor for all a start knows.
    Unread,
}

/// **The outputs of the card at PCI address `address`**, under `root` (`/sys/bus/pci/devices`, where the kernel's display driver
/// lists each output of a card as `<address>/drm/card<N>/card<N>-<output>` with a `status`): the same road for every maker's
/// card, no driver library, nothing opened. A `Writeback` entry is no output: it draws into memory, and always reads
/// `unknown`.
pub(crate) fn outputs_of(root: &std::path::Path, address: &str) -> Outputs {
    let entries = |directory: &std::path::Path| {
        let entries = std::fs::read_dir(directory).into_iter().flatten().flatten();
        let named = |entry: std::fs::DirEntry| Some((entry.file_name().into_string().ok()?, entry));
        entries.filter_map(named).collect::<Vec<_>>()
    };
    let mut answer = Outputs::Unread;
    for (card, own) in entries(&root.join(address).join("drm")) {
        for (name, output) in entries(&own.path()) {
            let of_the_card = name.strip_prefix(card.as_str());
            let Some(output_name) = of_the_card.and_then(|rest| rest.strip_prefix('-')) else {
                continue;
            };
            if output_name.starts_with("Writeback") {
                continue;
            }
            let status = std::fs::read_to_string(output.path().join("status"));
            match status.as_deref().map(str::trim) {
                Ok("connected") => return Outputs::Monitor(output_name.to_owned()),
                Ok("disconnected") => answer = Outputs::Free,
                _ => return Outputs::Unread,
            }
        }
    }
    answer
}

/// **The default share of a discrete card and why**: its target's `row` where nothing is plugged into its outputs, and
/// [`DEVICE_DEFAULT_PERCENT`] everywhere else. A fit keeps the driver's headroom free whatever the share ([`free_under_holding`]),
/// so a small card is left that much too.
pub(crate) fn default_share(row: Option<u64>, outputs: &Outputs) -> (u64, String) {
    match (outputs, row) {
        (Outputs::Monitor(output), _) => (DEVICE_DEFAULT_PERCENT, format!("a-monitor-on-{output}")),
        (Outputs::Unread, _) => (DEVICE_DEFAULT_PERCENT, "outputs-unread".to_owned()),
        (Outputs::Free, None) => (DEVICE_DEFAULT_PERCENT, "no-row".to_owned()),
        (Outputs::Free, Some(row)) => (row, "no-monitor".to_owned()),
    }
}

/// How often [`wait_for_memory`] reads.
const READ_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// How long behind a reading that would end the wait it reads once more. A server's memory comes in 0.2 s, some 5 GB in this time,
/// and what the system has wired is at its rest while half of it is still to come
/// (`evidence/TF-P02-142/apple-restart-pool-20261227.md`).
const READ_AGAIN: std::time::Duration = std::time::Duration::from_millis(20);

/// The readings in a row without growth behind which it waits no longer, two seconds of them: a server's memory stood for
/// 0.66 s behind the end of its process before it came back at once
/// (`evidence/TF-P02-142/apple-restart-memory-20261225.md`).
const STILL_READINGS: usize = 8;

/// The most readings it takes, twenty seconds of them.
const MOST_READINGS: usize = 80;

/// What a reading must have gained to count as growth.
const GROWTH: u64 = 64 << 20;

/// The most a system at rest has wired: 7.6 to 7.8 GB on a Mac of 128 GB beside its desktop, and 63 behind the end of a server of
/// 53 (`evidence/TF-P02-142/apple-restart-pool-20261227.md`). More is a server's: one that ended, whose memory comes, or one that
/// serves, beside which a start waits the still stretch.
const WIRED_AT_REST: u64 = 12_000_000_000;

/// What a start sees of the host's memory.
#[derive(Clone, Copy)]
pub(crate) struct HostReading {
    pub(crate) available: u64,
    /// What the whole system has wired, zero where no process's memory comes back behind its end.
    pub(crate) wired: u64,
}

/// **Waits while the memory of a server that has just ended comes back** to a start of `models`, the bytes of the files it loads:
/// from a first reading that has under 5/4 of them available, or more than [`WIRED_AT_REST`] wired, until one has neither and the
/// next, [`READ_AGAIN`] behind it, no more, until [`STILL_READINGS`] in a row bring nothing, or for [`MOST_READINGS`]. A start whose models fit beside what has not come back yet
/// would cut its pool of the little that is there. Answers what the first reading had available and the last where memory came, and
/// nothing where there was nothing to wait for.
pub(crate) fn wait_for_memory(
    models: u64,
    mut read: impl FnMut() -> Option<HostReading>,
    mut wait: impl FnMut(std::time::Duration),
) -> Option<(u64, u64)> {
    let asked = models.saturating_add(models / 4);
    let whole = |own: HostReading| own.available >= asked && own.wired <= WIRED_AT_REST;
    let mut own = read().filter(|_| models > 0)?;
    let first = own.available;
    let (mut now, mut most, mut still) = (first, first, 0);
    for _ in 0..MOST_READINGS {
        if still == STILL_READINGS {
            break;
        }
        let ends = whole(own);
        wait(if ends { READ_AGAIN } else { READ_EVERY });
        own = read()?;
        now = own.available;
        if now >= most.saturating_add(GROWTH) {
            (most, still) = (now, 0);
        } else if ends {
            break;
        } else {
            still += 1;
        }
    }
    (most > first).then_some((first, now))
}

/// The bytes a model's files take on disk: a directory's files, a split file's members, or the file's own; none where
/// nothing can be read, which the load says by name.
pub(crate) fn bytes_on_disk(path: &std::path::Path) -> u64 {
    const FIRST: &str = "-00001-of-";
    let own = |path: &std::path::Path| std::fs::metadata(path).map_or(0, |own| own.len());
    let name = path.file_name().and_then(std::ffi::OsStr::to_str);
    let (directory, stem) = match name.and_then(|name| name.split_once(FIRST)) {
        _ if path.is_dir() => (Some(path), ""),
        Some((stem, _)) => (path.parent(), stem),
        None => return own(path),
    };
    let entries = directory.and_then(|directory| std::fs::read_dir(directory).ok());
    let files = entries.into_iter().flatten().flatten();
    let members = files.filter(|entry| {
        let name = entry.file_name();
        let member = |name: &str| {
            let rest = name.strip_prefix(stem);
            rest.is_some_and(|rest| stem.is_empty() || rest.contains("-of-"))
        };
        name.to_str().is_some_and(member)
    });
    members
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .map(|path| own(&path))
        .sum()
}

/// The host's available memory as a one-shot command read it before anything of its own was in it
/// ([`note_host_available_at_start`]).
static HOST_AVAILABLE_AT_START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// **Notes the host's available memory at a one-shot command's start**, before its drafter is prefetched into the
/// heap (the review of 2c117197d: with no RAM ceiling held, a unified device's ceiling was a share of what was left
/// after the drafter's image, which the split then charged again as the drafter's part). Once.
pub(crate) fn note_host_available_at_start(available: u64) {
    let _ = HOST_AVAILABLE_AT_START.set(available);
}

/// [`note_host_available_at_start`]'s reading, where one was taken: what a unified device's ceiling is a share of
/// where no RAM ceiling's own reading stands (the Apple GPU's base, `backend::unified_available`).
#[cfg_attr(
    not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn host_available_at_start() -> Option<u64> {
    HOST_AVAILABLE_AT_START
        .get()
        .copied()
        .filter(|bytes| *bytes > 0)
}

/// **Whether a device's memory is the host's own** (a unified-memory device: Apple's GPU, a GB10,
/// the CPU): one tier, and a total that is more than half of the host's (or a host whose total is
/// not read). Read off the existing report and the host's size, no ABI field: a discrete card is
/// at most half its host's memory.
pub(crate) fn is_unified(one_tier: bool, device_total: u64, host_total: Option<u64>) -> bool {
    one_tier && host_total.is_none_or(|host| device_total.saturating_mul(2) > host)
}

/// **Whether a device is taken for the host's own memory**: not a card its architecture makes discrete
/// (`backend::discrete_by_architecture`), then [`is_unified`]'s reading of its size.
pub(crate) fn device_is_unified(
    discrete_by_architecture: bool,
    one_tier: bool,
    device_total: u64,
    host_total: Option<u64>,
) -> bool {
    !discrete_by_architecture && is_unified(one_tier, device_total, host_total)
}

/// **The device ceiling's bytes on a device that had `available` free at the start** (owner
/// decision of 2026-11-12): the device's share, and on a unified device never past the host's
/// ceiling ([`ram`]) — device and host memory are one pool there, so the two ceilings are not
/// granted twice; the host split counts what the device holds ([`HostSplit::device`]).
///
/// # Errors
///
/// A written size past the device's total.
pub(crate) fn device_bytes(
    ceiling: MemoryCeiling,
    (available, total): (u64, u64),
    unified: bool,
) -> Result<u64, String> {
    let ceiling = if unified {
        unified_device_ceiling(ceiling, ram(), available)
    } else {
        ceiling
    };
    ceiling.bytes_on(available, total)
}

/// **A reading of host memory for a device part on one memory, else under the RAM ceiling** (the review of 3a1874c4e, its
/// first two Highs): on a device whose memory is the host's own the device's parts (the CPU's resident decoder and its
/// `P`, a drafter's host tables, a graph's budget) are the device's, held by the device ceiling `--vram` where their own
/// reading applies it, never by `--ram`, which holds the spill tiers alone (0 by default there); elsewhere the reading is
/// held under the RAM ceiling as before ([`under_ram`]).
pub(crate) fn under_the_device_or_ram(
    memory: tenta_serving::placement::SystemMemory,
) -> tenta_serving::placement::SystemMemory {
    device_or_ram(memory, unified_device_read(), ram())
}

/// [`under_the_device_or_ram`] with its two readings named: whether a unified device was read and the RAM ceiling held.
fn device_or_ram(
    memory: tenta_serving::placement::SystemMemory,
    one_memory: bool,
    ram: Option<RamState>,
) -> tenta_serving::placement::SystemMemory {
    if one_memory {
        memory
    } else {
        under_ram_with(memory, ram)
    }
}

/// **The device ceiling a unified device holds**, `ceiling` the one `--vram` set, `ram` the server's RAM ceiling and
/// `available` what the memory had free at the start (the owner's three tiers of 2026-11-21, choice 1, and the
/// coordinator's ruling on the review of 3a1874c4e: "never past 100 %" for any form): an unwritten `--vram` beside a
/// written `--ram`, a size or a share, defaults to the smaller of its own default share and what `--ram` leaves of the
/// memory, so the two never sum past it; every other ceiling is as set.
pub(crate) fn unified_device_ceiling(
    ceiling: MemoryCeiling,
    ram: Option<RamState>,
    available: u64,
) -> MemoryCeiling {
    match ram {
        Some(host) if host.ceiling().written() && !ceiling.written() => {
            let own = ceiling.bytes_on(available, available).unwrap_or(available);
            let left = available.saturating_sub(host.bytes().unwrap_or(0));
            ceiling.defaulting_to_bytes(own.min(left))
        }
        _ => ceiling,
    }
}

/// **A written `--vram` and `--ram` that together pass a unified device's memory, refused by name** (the owner's three
/// tiers of 2026-11-21, choice 1): `device` and `host` the two ceilings' bytes and `available` what the memory had free at
/// the start; the two are one memory there, so they may not sum past it. `None` where they fit, or where either was left
/// to its default.
pub(crate) fn unified_pair_refused(
    (device, device_written): (u64, bool),
    (host, host_written): (u64, bool),
    available: u64,
) -> Option<String> {
    (device_written && host_written && device.saturating_add(host) > available).then(|| {
        format!(
            "--vram {device} bytes and --ram {host} bytes together pass the {available} bytes this device's one memory \
             had available at the start: on a device whose memory is the host's own the device's share and the host \
             tiers' share are one memory. Nothing was loaded. Lower one of them"
        )
    })
}

/// **Notes that a device whose memory is the host's own was read** (its first reading): from then an unwritten `--ram`
/// is no host tier ([`RamState::bytes`]).
pub(crate) fn note_unified_device_read() {
    #[cfg(not(test))]
    UNIFIED_DEVICE_READ.store(true, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    UNIFIED_DEVICE_READ.with(|read| read.set(true));
}

/// Whether a unified device was read ([`note_unified_device_read`]).
pub(crate) fn unified_device_read() -> bool {
    #[cfg(not(test))]
    {
        UNIFIED_DEVICE_READ.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(test)]
    {
        UNIFIED_DEVICE_READ.with(std::cell::Cell::get)
    }
}

#[cfg(not(test))]
static UNIFIED_DEVICE_READ: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

// a test's own (the plans of other tests run beside it on other threads)
#[cfg(test)]
thread_local! {
    static UNIFIED_DEVICE_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// **The bytes a unified device's pool may take of the one budget** (owner rule of 2026-11-12): the
/// stricter ceiling `budget`, less the device's other parts (weights, working set, drafter, tower,
/// what it holds since the start) and the host holdings placed first (the drafter's host tables, a
/// staged image, the stores at their shares, what the server holds in host memory since its start).
pub(crate) const fn unified_pool_cap(budget: u64, device_parts: u64, host_parts: u64) -> u64 {
    budget
        .saturating_sub(device_parts)
        .saturating_sub(host_parts)
}

/// **The bytes a staged transfer image is charged** (ADR-0054 group 30; the GB10's start of
/// 2026-11-13, whose RAM line charged 17,246,978,048 bytes for one image of a whole 262,144-position
/// window beside a 4 GiB memory tier): the image of a whole window (`whole`), never more than the
/// largest image a tier keeps (`largest`: the memory tier or the disk, whichever holds more; `None`
/// where a remote tier takes any image), since a prefix whose image no tier keeps is declined before
/// the backend stages it (`TierBudgets::image_bytes_per_position`).
pub(crate) const fn staging_bound(whole: u64, largest: Option<u64>) -> u64 {
    match largest {
        Some(largest) if largest < whole => largest,
        _ => whole,
    }
}

/// **The snapshot points a unified device's snapshot store keeps whatever the pool takes** (the
/// coordinator's rule of 2026-11-13): the prefix cache is on by default and a hybrid model attaches
/// a cached prefix only through a snapshot of its recurrent state, so the default must not switch
/// it off.
pub(crate) const UNIFIED_SNAPSHOT_POINTS: u64 = 16;

/// **The least snapshot floor on a unified device**: 2 GiB.
pub(crate) const UNIFIED_SNAPSHOT_FLOOR: u64 = 2 << 30;

/// **The snapshot store's floor on a unified device** (the coordinator's rule of 2026-11-13): its
/// default share `default`, never more, and otherwise enough for [`UNIFIED_SNAPSHOT_POINTS`] pages
/// of `page` bytes, at least [`UNIFIED_SNAPSHOT_FLOOR`].
pub(crate) const fn snapshot_floor(default: u64, page: u64) -> u64 {
    let points = page.saturating_mul(UNIFIED_SNAPSHOT_POINTS);
    let wanted = if points > UNIFIED_SNAPSHOT_FLOOR {
        points
    } else {
        UNIFIED_SNAPSHOT_FLOOR
    };
    if wanted < default { wanted } else { default }
}

/// **What the host stores became on a unified device**: `(default, kept)` a store, `[swap, prefix
/// cache memory tier, snapshots]`, `None` for a store the operator wrote (it is kept as written).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StoreYield(pub [Option<(u64, u64)>; 3]);

impl fmt::Display for StoreYield {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = ["swap", "prefix_cache", "snapshots"];
        let mut any = false;
        out.write_str("stores_yielded=")?;
        for (name, store) in names.iter().zip(self.0) {
            if let Some((default, kept)) = store.filter(|(default, kept)| kept < default) {
                if any {
                    out.write_str(",")?;
                }
                write!(out, "{name}:{default}->{kept}")?;
                any = true;
            }
        }
        if !any {
            out.write_str("none")?;
        }
        Ok(())
    }
}

/// **The one budget of a unified device, the pool before the optional stores** (the coordinator's
/// decision of 2026-11-13, point 11 as amended that day): `cut.stores` `[swap, prefix cache memory
/// tier, snapshots]`, `cut.staging` the staged image beside them and `cut.pool_cap` the bytes the pool
/// may take. Placed first: the device's other parts, the host's fixed holdings (`host_fixed`: weights
/// and a pool part in host memory, the drafter's host tables, what the server holds there since its
/// start), every store the operator wrote, the snapshot store's floor (`snapshot_floor`, zero for a
/// model that keeps none) and the staged image the tiers' shares at their defaults could ask for
/// (`staging`, of the memory tier's bytes). Then the pool (`pool_max`: what it takes uncut), and the
/// defaults of the swap store, the memory tier and the snapshot store past its floor share what the
/// pool leaves, in proportion. The staging is charged again at the memory tier that results, and the
/// pool's cap is the budget less everything placed beside it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unified_cut(
    budget: u64,
    device_parts: u64,
    host_fixed: u64,
    stores: [StoreShare; 3],
    snapshot_floor: u64,
    pool_max: u64,
    staging: impl Fn(u64) -> u64,
) -> UnifiedCut {
    // what each store keeps whatever the pool takes, and what of its default yields
    let first = |index: usize| -> (u64, u64) {
        match stores[index] {
            (_, Some(written), _) => (written, 0),
            (_, None, default) if index == 2 => {
                let floor = snapshot_floor.min(default);
                (floor, default - floor)
            }
            (_, None, default) => (0, default),
        }
    };
    let placed = [first(0), first(1), first(2)];
    let fixed_stores = placed
        .iter()
        .map(|(kept, _)| *kept)
        .fold(0_u64, u64::saturating_add);
    let memory_at_most = placed[1].0.saturating_add(placed[1].1);
    let left = budget
        .saturating_sub(device_parts)
        .saturating_sub(host_fixed)
        .saturating_sub(fixed_stores)
        .saturating_sub(staging(memory_at_most))
        .saturating_sub(pool_max);
    let yielding = placed
        .iter()
        .map(|(_, yields)| *yields)
        .fold(0_u64, u64::saturating_add);
    let share = |yields: u64| {
        if yielding <= left {
            yields
        } else {
            u64::try_from(u128::from(yields) * u128::from(left) / u128::from(yielding)).unwrap_or(0)
        }
    };
    let kept = placed.map(|(kept, yields)| kept.saturating_add(share(yields)));
    let staged = staging(kept[1]);
    let held = kept
        .iter()
        .fold(staged, |sum, bytes| sum.saturating_add(*bytes));
    UnifiedCut {
        stores: kept,
        staging: staged,
        pool_cap: unified_pool_cap(budget, device_parts, host_fixed.saturating_add(held)),
    }
}

/// [`unified_cut`]'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnifiedCut {
    /// `[swap, prefix cache memory tier, snapshots]` as kept.
    pub stores: [u64; 3],
    /// The staged image charged beside them.
    pub staging: u64,
    /// What the pool may take of the budget.
    pub pool_cap: u64,
}

/// **What this server holds on a device since its first reading there**: the fall in free memory
/// (`started` less `now`), and at the least the overhead its process costs the device once it
/// allocates there (a CUDA context), which a reading taken before that allocation does not show.
pub(crate) const fn held_since(started: u64, now: u64, overhead: u64) -> u64 {
    let fallen = started.saturating_sub(now);
    if fallen < overhead { overhead } else { fallen }
}

/// **What the server holds in host memory beyond its named parts, from the process's own resident figure**
/// (design B, 2026-11-20; [`crate::backend::other_is_the_processes`]): the figure less what of the device and of
/// the device's priced parts is inside it (`inside`: nothing on the GB10, whose device is the driver's kernel-side
/// pages; on the Apple GPU every Metal buffer and the host tables a drafter's device price charges,
/// [`crate::backend::device_is_inside_the_process_figure`]) and less the drafter image in flight (a named part).
/// `fall` is the machine's own figure, the fall of its available memory less the named parts, kept where the
/// process's figure is unread: the two are never mixed in one subtraction, and an unread figure never lowers the
/// charge.
pub(crate) const fn other_of_the_process(
    resident: Option<u64>,
    inside: u64,
    image_in_flight: u64,
    fall: u64,
) -> u64 {
    match resident {
        Some(resident) => resident
            .saturating_sub(inside)
            .saturating_sub(image_in_flight),
        None => fall,
    }
}

/// **The granule the process's remainder is charged in** ([`charged_other`]). A reproducibility choice, not a safety
/// margin: the remainder read from the process's own figure still differs by a few MiB between starts of one
/// binary (the allocator's state at the plan: 254 to 259 MB over five GB10 starts with DFlash 2, 2 to 5 MB of
/// movement on the M5 Max), and a pool cut from it moved by as much, so two sized starts were not the same to the
/// byte, which is what a proof that compares start lines needs. Charged in whole granules, every one of those
/// starts reads the same figure (256 MiB on the GB10 with and without the drafter, 128 MiB with Bielik), at the
/// cost of at most one granule of pool. A remainder that sits on a granule's edge can still flip between starts.
pub(crate) const OTHER_GRANULE: u64 = 64 << 20;

/// **What is charged for the remainder**: the remainder itself where it is the machine's fall (as before: that
/// figure is not made steadier by rounding), and rounded UP to [`OTHER_GRANULE`] where it was read from the
/// process's own figure. Never less than the remainder.
pub(crate) const fn charged_other(remainder: u64, from_the_process: bool) -> u64 {
    if !from_the_process {
        return remainder;
    }
    match remainder.checked_next_multiple_of(OTHER_GRANULE) {
        Some(charged) => charged,
        None => remainder,
    }
}

/// **What a plan charges inside the one budget for the process's own host memory** (the owner, 2026-12-06, "charge it
/// to the budget"; `decisions/ADR-0067-amendment-2026-12-06-one-memory-charges-the-process.md`): on a device whose memory
/// is the host's own (`one_memory`: the GB10, the Apple GPU, the CPU) the remainder past the named and priced parts
/// ([`other_of_the_process`]) is that same memory, so it comes off `--vram`'s ceiling beside the device's parts and `P`
/// shrinks by it, charged as [`charged_other`] charges it (whole granules where it is the process's own figure, so a
/// sized start's `P` is the same from start to start). Nothing on a discrete card: there the owner's three tiers of
/// 2026-11-21 stand, the process takes its own memory and `--ram` holds only the tiers placed in host memory.
pub(crate) const fn one_memory_process_charge(
    one_memory: bool,
    remainder: u64,
    from_the_process: bool,
) -> u64 {
    if one_memory {
        charged_other(remainder, from_the_process)
    } else {
        0
    }
}

/// What the latest plan charged for the process's own host memory on a one-memory device
/// ([`one_memory_process_charge`], [`note_process_charged`]).
static PROCESS_CHARGED: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// **Notes what the plan charged inside the one budget for the process's own host memory**, for the readers that follow
/// the plan without its host (the post-load RAM line and the warm-up's check), which print it beside what they measure.
pub(crate) fn note_process_charged(bytes: u64) {
    if let Ok(mut noted) = PROCESS_CHARGED.lock() {
        *noted = Some(bytes);
    }
}

/// What [`note_process_charged`] kept: `None` before any plan read the process's memory.
pub(crate) fn process_charged_noted() -> Option<u64> {
    PROCESS_CHARGED.lock().ok().and_then(|noted| *noted)
}

/// **What the host's kernel is charged inside the one budget for `mapped` bytes a one-memory device maps**, at `rate` bytes
/// a [`crate::backend::MAPPED_HOST_COST_PAGE`] (the row of `backend::MAPPED_HOST_COST_BY_TARGET`, zero none): the page
/// tables and the unreclaimable slab the driver's mappings hold in host memory, rounded up to a whole byte. Zero on a
/// discrete card (`one_memory` false), whose mappings are its own memory's.
pub(crate) const fn mapped_host_charge(one_memory: bool, rate: u64, mapped: u64) -> u64 {
    if !one_memory || rate == 0 {
        return 0;
    }
    let page = crate::backend::MAPPED_HOST_COST_PAGE as u128;
    let charge = (mapped as u128 * rate as u128).div_ceil(page);
    if charge > u64::MAX as u128 {
        u64::MAX
    } else {
        charge as u64
    }
}

/// **The pool that fits `room` with its own mapping's charge beside it**: the largest `P` with `P + ⌈P·rate/page⌉ ≤ room`,
/// `P = ⌊room·page / (page + rate)⌋` ([`mapped_host_charge`]'s rate, `room` what the one budget leaves `P` and its charge
/// once every other part and its charge are placed). `room` itself where the rate is zero.
pub(crate) const fn pool_beside_its_mapped_charge(room: u64, rate: u64) -> u64 {
    if rate == 0 {
        return room;
    }
    let page = crate::backend::MAPPED_HOST_COST_PAGE as u128;
    // (at most `room`, so it fits a u64)
    (room as u128 * page / (page + rate as u128)) as u64
}

/// **The one budget's pool cap on a one-memory device with the kernel's charge for what the device maps**: the cap
/// ([`unified_pool_cap`], `cap`) less the charge for `mapped_beside` (every byte the budget holds beside `P` but the
/// process's own memory), then `P` beside its own charge ([`pool_beside_its_mapped_charge`]). `cap` itself where the rate
/// is zero or the device is a discrete card.
pub(crate) const fn cap_beside_the_mapped_charge(
    cap: u64,
    one_memory: bool,
    rate: u64,
    mapped_beside: u64,
) -> u64 {
    if !one_memory {
        return cap;
    }
    pool_beside_its_mapped_charge(
        cap.saturating_sub(mapped_host_charge(true, rate, mapped_beside)),
        rate,
    )
}

/// What the latest plan charged for the kernel's part of what a one-memory device maps ([`mapped_host_charge`] over the
/// device's parts, the stores it maps and `P`).
static MAPPED_HOST_CHARGED: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// **Notes the plan's charge for what the one-memory device maps**, for the warm-up's check, which prints it beside the
/// host-only part it measures.
pub(crate) fn note_mapped_host_charged(bytes: u64) {
    if let Ok(mut noted) = MAPPED_HOST_CHARGED.lock() {
        *noted = Some(bytes);
    }
}

/// What [`note_mapped_host_charged`] kept: `None` before any plan.
pub(crate) fn mapped_host_charged_noted() -> Option<u64> {
    MAPPED_HOST_CHARGED.lock().ok().and_then(|noted| *noted)
}

/// **The overhead the first reading charges as held** (the GB10's double count of 2026-11-13): what
/// the device probe saw the process cost past its allocations (`probed`, a CUDA context), less what
/// the backend's working-set answer already prices of it (`priced`, NVIDIA's per-architecture
/// runtime overhead row), so a backend that prices it is not charged twice and one that does not
/// (a row still zero) stays covered.
pub(crate) const fn unpriced_overhead(probed: u64, priced: u64) -> u64 {
    probed.saturating_sub(priced)
}

/// **What a percentage ceiling on a unified device is a share of**: the host's available memory at the RAM
/// ceiling's reading (`host_at_start`, the first thing a server reads), never more than the device's total; the
/// device's own first reading (`device_first`) where the host was not read. On a unified device the device's memory
/// is the host's, so what the device had before the server took anything IS that figure: a pinned DFlash drafter's
/// conversion is prefetched beside the target's admission, before any device is open, and by the device's first
/// reading its source and image stood in the server's own memory (the M5 Max's first reading 2.2 GB under the
/// host's, the GB10's 2.6 to 3.6 GB), which cut the 90 % ceiling by a share of them.
///
/// **Only the base moves.** The figure the device's holding is counted from stays the device's own first reading,
/// so `held=`, `other=` and the post-load check are what they were, and a written ceiling, which reads no base, is
/// untouched (the first attempt, 7ae297c67, moved both and the gain came back as a holding). Nothing is subtracted
/// or added: the host's fall between the two readings is too noisy to be a base (380 MB between two starts). The
/// one bound is the device's total; past it the post-load check and the live maps are the guard, as before.
pub(crate) const fn unified_base(
    device_first: u64,
    device_total: u64,
    host_at_start: Option<u64>,
) -> u64 {
    match host_at_start {
        Some(host) if host > 0 => {
            if host < device_total {
                host
            } else {
                device_total
            }
        }
        _ => device_first,
    }
}

/// **What the server holds in host memory since its start, beside a unified device** (the GB10's
/// double count of 2026-11-13): the host's fall in available memory (`host_fell`) less what the
/// unified devices already count as held there since their first readings (`device_held`), since
/// their memory is the host's and the same bytes show in both readings; on a discrete card
/// `device_held` is zero.
pub(crate) const fn host_held_beside(host_fell: u64, device_held: u64) -> u64 {
    host_fell.saturating_sub(device_held)
}

/// **What a device leaves this server under its ceiling**, the process costing `overhead` past what it allocates: the
/// free figure now, never more than the ceiling and the driver's `headroom` less what this server holds there since its
/// first reading, at least that overhead ([`held_since`]). Memory another process takes after the first reading is
/// counted as held, which leaves the server less, never more.
pub(crate) const fn free_under_holding(
    ceiling: u64,
    headroom: u64,
    (started, now): (u64, u64),
    overhead: u64,
) -> u64 {
    let held = held_since(started, now, overhead);
    let room = ceiling.saturating_add(headroom).saturating_sub(held);
    if now < room { now } else { room }
}

/// **The seat state a model's counted seats will still cut at acquire** (the Mac audit of
/// 2026-11-12): `(a seat, all of them)` — one seat's measured fall in free memory, never more than
/// the backend answers a seat costs where it answers one (another process moving the device's
/// memory between the two readings is not the seat's), less what its working-set answer already
/// prices a seat (`priced`, the start line's `seat_working_set`: the Apple GPU prices its seat state
/// as a slope of `plan_working_set_bytes` and still allocates it at `acquire_seat`, 2026-11-13), times
/// the `seats` the model counts past the one its load provisions.
pub(crate) fn seat_state_charge(
    answered: u64,
    measured: u64,
    priced: u64,
    seats: usize,
) -> (u64, u64) {
    let a_seat = if answered > 0 {
        measured.min(answered)
    } else {
        measured
    }
    .saturating_sub(priced);
    (
        a_seat,
        a_seat.saturating_mul(seats.saturating_sub(1) as u64),
    )
}

/// **What one acquired seat cost the device** (the probe's readings of what the server holds:
/// `before` any seat, `between` the first and the second, `after` the second where a second could be
/// given): the second seat's fall, since a backend may hand its first seat a state set the load
/// already holds (the Apple GPU's hybrid engine, the Mac session's M5 Max, 2026-11-13); the first's
/// where only one could be given.
pub(crate) const fn seat_fall(before: u64, between: u64, after: Option<u64>) -> u64 {
    match after {
        Some(after) => after.saturating_sub(between),
        None => between.saturating_sub(before),
    }
}

/// **A card held to its ceiling after the load**: what the server holds there (`held`, from the
/// readings: every byte, named part or not) against the ceiling's `bytes`.
///
/// **In the words of the command that loaded** (the review of 4e69c087d, Medium 2: a one-shot
/// command under the ceiling was refused here in `serve`'s words, "of this server's", "Nothing was served",
/// with no command named): a one-shot command's sentence names the command and its own remedies.
///
/// **It never says to lower the ceiling** (TF-P02-142, three RTX 3090s: a start refused by 1.4 MB was refused by 2.1 MB under a
/// lower one): the pool takes what a ceiling leaves, so the bytes over it stay. What a card is asked to hold beside the pool has to go.
///
/// # Errors
///
/// A card past its ceiling, naming the card, the bytes over and the likely cause.
pub(crate) fn admit_held(
    word: &str,
    ceiling: MemoryCeiling,
    (card, held): (u64, u64),
    (bytes, available, total): (u64, u64, u64),
) -> Result<(), String> {
    if held <= bytes {
        return Ok(());
    }
    let _ = bytes;
    let binding = (ceiling.flag(), ceiling.describe(available, total));
    let (whose, nothing, remedy) = if word == "serve" {
        (
            "this server's".to_owned(),
            "Nothing was served",
            "leave out the vision tower (--mmproj) or the drafter (--drafter off), or serve on one more card"
                .to_owned(),
        )
    } else {
        (
            format!("`{word}`'s"),
            "Nothing was run",
            format!("run `{word}` with a shorter prompt or without a drafter"),
        )
    };
    Err(format!(
        "{}: once loaded, card {card} holds {held} bytes of {whose}, {} over its ceiling of \
         {}: the backend holds more there than it answered before the load (a working set larger \
         than its placement answer, or memory its process makes outside any allocation). {nothing}. \
         A lower ceiling does not help, as the pool takes what it leaves: {remedy}",
        binding.0,
        held - bytes,
        binding.1,
    ))
}

/// **What one device holds of one model under the ceiling, part by part**, as the start line
/// prints it and as [`DeviceSplit::admit`] holds it to the ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceSplit {
    /// The device's ordinal.
    pub card: u64,
    /// What the device had available when the server started.
    pub available: u64,
    /// The device's total memory.
    pub total: u64,
    /// The ceiling on it.
    pub ceiling: u64,
    /// The weights the device keeps (the rest is in host memory or on disk).
    pub weights: u64,
    /// The engine's working set at the server's slot count.
    pub working_set: u64,
    /// The working set one more slot costs, as the reports answer it (zero where it was not read).
    pub seat_working_set: u64,
    /// The drafter's bytes on this device (its weights, rings and the attach's copy of the head).
    pub drafter: u64,
    /// The key and value pool's bytes on this device: what the load cuts, or under one byte budget the part of the
    /// budget the block table can address (`budget` in the model's blocks, held to the table's ceiling).
    pub kv_pool: u64,
    /// **The one byte budget `P` the pool draws from**, `None` for a pool the load cuts whole. A budget is a cap the pool
    /// maps under on demand, not memory held: the line prints it as `p=` with `p_bound=`, and `held=` without it
    /// (Spark's EmbeddingGemma 2 on the GB10, 2026-11-19: `kv_pool=103079215104` read as an encoder holding 103 GB).
    pub budget: Option<u64>,
    /// Everything else of this server's on the device: a vision tower, a tensor group's exchange,
    /// what an earlier load of this process already holds there.
    pub other: u64,
}

impl DeviceSplit {
    /// Every part together.
    pub(crate) const fn held(&self) -> u64 {
        self.weights
            .saturating_add(self.working_set)
            .saturating_add(self.drafter)
            .saturating_add(self.other)
            .saturating_add(self.kv_pool)
    }

    /// **The split held to the ceiling**, or the refusal naming the part that does not fit and by
    /// how much: the parts are counted in the order they are placed (weights, working set,
    /// drafter, everything else, then the pool, which takes what is left), and the part at which
    /// the sum first passes the ceiling is the one named.
    ///
    /// # Errors
    ///
    /// A split whose parts pass the ceiling.
    pub(crate) fn admit(&self, ceiling: MemoryCeiling) -> Result<(), String> {
        let parts = [
            ("the weights", self.weights),
            ("the working set", self.working_set),
            ("the drafter", self.drafter),
            ("the other holdings", self.other),
            ("the key and value pool", self.kv_pool),
        ];
        let mut sum = 0_u64;
        for (name, bytes) in parts {
            sum = sum.saturating_add(bytes);
            if sum > self.ceiling {
                let binding = (ceiling.flag(), ceiling.describe(self.available, self.total));
                return Err(format!(
                    "{}: {name} ({bytes} bytes) do not fit under the ceiling of {} on card {}: \
                     weights {} + working set {} + drafter {} + other {} + key and value pool {} \
                     = {} bytes, {} over. Nothing was loaded. Raise {}, or {SERVE_REMEDY}",
                    binding.0,
                    binding.1,
                    self.card,
                    self.weights,
                    self.working_set,
                    self.drafter,
                    self.other,
                    self.kv_pool,
                    self.held(),
                    self.held() - self.ceiling,
                    binding.0,
                ));
            }
        }
        Ok(())
    }
}

impl DeviceSplit {
    /// **What the server holds beside the pool's budget**: every part but the pool. Under one byte budget this is what
    /// the line says is held, the pool mapping on demand under `p=`.
    pub(crate) const fn held_beside_the_pool(&self) -> u64 {
        self.weights
            .saturating_add(self.working_set)
            .saturating_add(self.drafter)
            .saturating_add(self.other)
    }
}

impl fmt::Display for DeviceSplit {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "card={} weights={} working_set={} seat_working_set={} drafter={} ",
            self.card, self.weights, self.working_set, self.seat_working_set, self.drafter,
        )?;
        match self.budget {
            // **a pool that is one byte budget is printed as a budget**: `p=` the cap, `p_bound=` what of it the block
            // table can address, and `held=` and `under_ceiling=` without it, so they say what the server holds and what
            // the ceiling still leaves for the pool to map into; `vram_held` after the load says what is mapped
            Some(budget) => write!(
                out,
                "p={budget} p_bound={} other={} held={} under_ceiling={}",
                self.kv_pool,
                self.other,
                self.held_beside_the_pool(),
                self.ceiling.saturating_sub(self.held_beside_the_pool())
            ),
            None => write!(
                out,
                "kv_pool={} other={} held={} under_ceiling={}",
                self.kv_pool,
                self.other,
                self.held(),
                self.ceiling.saturating_sub(self.held())
            ),
        }
    }
}

/// **What the server holds in host memory, part by part, under the RAM ceiling** (`--ram`), as the
/// start line prints it and as [`HostSplit::admit`] holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostSplit {
    /// The host memory available when the server started.
    pub available: u64,
    /// The host's total memory (`MemTotal`), or the available figure where the total is unread.
    pub total: u64,
    /// The ceiling.
    pub ceiling: u64,
    /// Weights in host memory (the part the device's ceiling or the card moved there).
    pub weights: u64,
    /// The swap store (`--swap-ram`).
    pub swap: u64,
    /// The prefix cache's memory tier (`--prefix-cache-ram`).
    pub prefix_cache: u64,
    /// A hybrid model's recurrent snapshot store (`--prefix-snapshot-ram`).
    pub snapshots: u64,
    /// The drafter's tables in host memory (its embedding where it is kept there).
    pub drafter: u64,
    /// **Every host byte the backend answered it holds for the workspace beyond its weights**
    /// (`WorkingSetRepr::host_held_bytes`, ABI 50): a streamed key/value history's store (plan role 19), page-locked
    /// logits and staging rows, the id-bound tables; named on the RAM line by the field's own name (`host_held=`) and
    /// placed before the optional stores, which are cut to what it leaves.
    pub host_held: u64,
    /// Everything else: a pool's part in host memory, a staged transfer image, a CPU model's
    /// resident memory, what earlier models of this server already hold.
    pub other: u64,
    /// **What the device holds of the same memory** on a unified device (its whole split: weights,
    /// working set, drafter, pool), so the two ceilings are one there; zero on a discrete card.
    pub device: u64,
}

impl HostSplit {
    /// Every part together.
    pub(crate) const fn held(&self) -> u64 {
        self.device
            .saturating_add(self.weights)
            .saturating_add(self.drafter)
            .saturating_add(self.host_held)
            .saturating_add(self.other)
            .saturating_add(self.swap)
            .saturating_add(self.prefix_cache)
            .saturating_add(self.snapshots)
    }

    /// **The split held to the RAM ceiling**, or the refusal naming the part that passes it and by
    /// how much, in the order the parts are placed (weights, drafter, other, then the stores).
    ///
    /// # Errors
    ///
    /// A split whose parts pass the ceiling.
    pub(crate) fn admit(&self, ceiling: MemoryCeiling) -> Result<(), String> {
        let parts = [
            ("the device's holdings on the same memory", self.device),
            ("the weights in host memory", self.weights),
            ("the drafter's host tables", self.drafter),
            (
                "what the backend holds in host memory for its workspace",
                self.host_held,
            ),
            ("the other host holdings", self.other),
            ("the swap store (--swap-ram)", self.swap),
            (
                "the prefix cache's memory tier (--prefix-cache-ram)",
                self.prefix_cache,
            ),
            ("the snapshot store (--prefix-snapshot-ram)", self.snapshots),
        ];
        let mut sum = 0_u64;
        for (name, bytes) in parts {
            sum = sum.saturating_add(bytes);
            if sum > self.ceiling {
                return Err(format!(
                    "{}: {name} ({bytes} bytes) do not fit under the host memory ceiling of {}: \
                     device {} + weights {} + drafter {} + host held {} + other {} + swap {} + prefix cache {} + \
                     snapshots {} = {} bytes, {} over. Nothing was loaded. Raise {}, or lower the \
                     store named",
                    ceiling.flag(),
                    // (a ceiling of nothing said as one: on one memory an unwritten --ram holds no host tier, and its
                    // share's text named a figure the sum was never held to, the Mac's refusal of 2026-11-21)
                    if self.ceiling == 0 {
                        "0 (no host tier is held here)".to_owned()
                    } else {
                        ceiling.describe(self.available, self.total)
                    },
                    self.device,
                    self.weights,
                    self.drafter,
                    self.host_held,
                    self.other,
                    self.swap,
                    self.prefix_cache,
                    self.snapshots,
                    self.held(),
                    self.held() - self.ceiling,
                    ceiling.flag(),
                ));
            }
        }
        Ok(())
    }
}

impl fmt::Display for HostSplit {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "device={} weights={} swap={} prefix_cache={} snapshots={} drafter={} ",
            self.device, self.weights, self.swap, self.prefix_cache, self.snapshots, self.drafter,
        )?;
        // named only where a backend answered a host store, so every other server's line is as it was
        if self.host_held > 0 {
            write!(out, "host_held={} ", self.host_held)?;
        }
        write!(
            out,
            "other={} held={} under_ceiling={}",
            self.other,
            self.held(),
            self.ceiling.saturating_sub(self.held())
        )
    }
}

/// One host store's share: its flag, what the operator wrote (`None`: the default), and its default.
pub(crate) type StoreShare = (&'static str, Option<u64>, u64);

/// **The host stores' shares inside what the RAM ceiling leaves them** (`room`): a share the
/// operator wrote is taken as written, and the defaults are cut together, in proportion, to what
/// the written ones leave, so a default never makes a start fail.
///
/// # Errors
///
/// Written shares that pass `room` together, naming the flag at which they do.
pub(crate) fn cut_host_stores<const N: usize>(
    room: u64,
    stores: [StoreShare; N],
    ceiling: MemoryCeiling,
) -> Result<[u64; N], String> {
    let mut written = 0_u64;
    for (flag, share, _) in stores {
        if let Some(bytes) = share {
            written = written.saturating_add(bytes);
            if written > room {
                return Err(format!(
                    "{flag} {bytes} bytes does not fit beside the rest under the host memory \
                     ceiling ({}, {}): the written stores take {written} of the {room} bytes the \
                     ceiling leaves them. Nothing was loaded. Lower {flag}, or raise {}",
                    ceiling.flag(),
                    // (the flag once, then whether it was written: `source()` is the flag itself when written, which
                    // printed it twice, the Mac's `(--ram --ram)`)
                    if ceiling.written {
                        "written"
                    } else {
                        "its default"
                    },
                    ceiling.flag()
                ));
            }
        }
    }
    let left = room - written;
    let defaults: u64 = stores
        .iter()
        .filter(|(_, share, _)| share.is_none())
        .map(|(_, _, bytes)| *bytes)
        .fold(0_u64, u64::saturating_add);
    Ok(stores.map(|(_, share, default)| match share {
        Some(bytes) => bytes,
        None if defaults <= left => default,
        None => u64::try_from(u128::from(default) * u128::from(left) / u128::from(defaults))
            .unwrap_or(0),
    }))
}

/// **The room the host stores share once a host key/value store takes its part of it** (role 19; the 3090's start of
/// 2026-11-26: under `--ram 12GiB` the stores' defaults filled the room to the byte and the key/value store, which is
/// given what the stores leave, was left none, so a request past the card was refused beside 12 GiB of optional
/// stores). Where the room holds the written stores, the defaults and `weight` more, it is answered whole: the
/// stores keep their defaults, and the key/value store is sized from what they leave by the plan (one whole served
/// window by default, all of it under a written `--ram`: the owner's decisions of 2026-12-04, `tenta`'s
/// `kv_host_store_by_need`). `weight` is the store's own size where it is smaller than the cut's weight (`tenta`'s
/// `kv_host_store_weight`). Below that the key/value store weighs `weight` among the defaults and what the written
/// stores leave is cut in
/// proportion, its part taken off the room here and the defaults cut to the rest by [`cut_host_stores`] (the two
/// meet at the boundary: the part is `weight` there). A `weight` of zero (no key/value store is offered) answers the
/// room.
pub(crate) fn room_beside_a_kv_store<const N: usize>(
    room: u64,
    stores: [StoreShare; N],
    weight: u64,
) -> u64 {
    let sum = |written: bool| {
        stores
            .iter()
            .filter(|(_, share, _)| share.is_some() == written)
            .map(|(_, share, default)| share.unwrap_or(*default))
            .fold(0_u64, u64::saturating_add)
    };
    let (written, defaults) = (sum(true), sum(false));
    let left = room.saturating_sub(written);
    let whole = defaults.saturating_add(weight);
    if weight == 0 || left >= whole {
        return room;
    }
    let part =
        u64::try_from(u128::from(left) * u128::from(weight) / u128::from(whole)).unwrap_or(left);
    room - part.min(left)
}

/// **The host memory ceiling of this server, held for every reading of host memory it plans
/// with** (`--ram`): the ceiling, what the host had available at its first reading, and its total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RamState {
    ceiling: MemoryCeiling,
    started: Option<u64>,
    total: u64,
}

impl RamState {
    /// **The ceiling over a host that had `available` free at the start** (`None`: unread) of
    /// `total` bytes.
    ///
    /// # Errors
    ///
    /// A written share on a host whose available memory is unread (it is a share of nothing), and a
    /// written size past the host's total.
    pub(crate) fn new(
        ceiling: MemoryCeiling,
        available: Option<u64>,
        total: Option<u64>,
    ) -> Result<Self, String> {
        let total = total.or(available).unwrap_or(u64::MAX);
        if available.is_none() && ceiling.is_a_share() && ceiling.written {
            return Err(format!(
                "{} {}: a share of the host's available memory, and this host's available memory is not read here; name a size instead",
                ceiling.flag(),
                match ceiling.ask {
                    MemoryAsk::Percent(percent) => format!("{percent}%"),
                    MemoryAsk::Bytes(bytes) => bytes.to_string(),
                }
            ));
        }
        if let Some(available) = available {
            ceiling.bytes_on(available, total)?;
        } else if !ceiling.is_a_share() {
            ceiling.bytes_on(total, total)?;
        }
        Ok(Self {
            ceiling,
            started: available,
            total,
        })
    }

    /// The ceiling's bytes, or `None` where it is the default share of an unread host (no ceiling
    /// then: the start line says `ram_ceiling=unread`).
    pub(crate) fn bytes(&self) -> Option<u64> {
        // **an unwritten --ram is no host tier on a unified device** (the owner's three tiers of 2026-11-21, decision D2):
        // its memory is the device's, under --vram; the spill tiers there are the operator's to write
        if !self.ceiling.written && unified_device_read() {
            return Some(0);
        }
        match self.started {
            Some(available) => self.ceiling.bytes_on(available, self.total).ok(),
            None if !self.ceiling.is_a_share() => {
                self.ceiling.bytes_on(self.total, self.total).ok()
            }
            None => None,
        }
    }

    /// **What host memory leaves this server under the ceiling now**, `now` the available memory read now: the ceiling less
    /// the host tiers the other models' plans placed ([`ram_tiers_placed`], the owner's three tiers of 2026-11-21: `--ram`
    /// is over the tiers alone, so the host's fall since the start, which holds the process's own memory too, is no charge),
    /// never more than what is available now; `now` itself with no ceiling to hold.
    pub(crate) fn room(&self, now: u64) -> u64 {
        match self.bytes() {
            Some(bytes) => now.min(bytes.saturating_sub(ram_tiers_placed())),
            None => now,
        }
    }

    /// **The host memory the ceiling leaves of what was available at the start**: where the NVMe tier's streaming window
    /// stands (the owner's three tiers, D1, the coordinator's ruling of 2026-11-22: the window is the disk tier's
    /// transport, never a host tier under `--ram`); `None` where the start's reading or the ceiling is unread.
    pub(crate) fn past_the_ceiling(&self) -> Option<u64> {
        Some(self.started?.saturating_sub(self.bytes()?))
    }

    /// The ceiling.
    pub(crate) const fn ceiling(&self) -> MemoryCeiling {
        self.ceiling
    }

    /// `<bytes> (<share>% of <available> available of <total>)`, or `unread`.
    pub(crate) fn describe(&self) -> String {
        if !self.ceiling.written && unified_device_read() {
            return "0 (the default on a device whose memory is the host's own: no host tier; write --ram for one)".to_owned();
        }
        match (self.bytes(), self.started) {
            (Some(_), Some(available)) => self.ceiling.describe(available, self.total),
            (Some(bytes), None) => format!("{bytes} (of an unread available memory)"),
            (None, _) => "unread".to_owned(),
        }
    }

    /// What the host had available at the start (zero unread) and its total.
    pub(crate) fn figures(&self) -> (u64, u64) {
        (self.started.unwrap_or(0), self.total)
    }
}

/// **The host tiers each model's plan placed under `--ram`**, by (model, card): a plan notes its own when its RAM split
/// stands ([`note_ram_tiers`]) and forgets them when it is asked again, so a model's room is the ceiling less the others'
/// tiers and a plan asked twice is counted once.
#[cfg(not(test))]
static RAM_TIERS: std::sync::Mutex<Vec<((String, u64), u64)>> = std::sync::Mutex::new(Vec::new());

#[cfg(test)]
thread_local! {
    static RAM_TIERS: std::cell::RefCell<Vec<((String, u64), u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_ram_tiers<T>(read: impl FnOnce(&mut Vec<((String, u64), u64)>) -> T) -> T {
    #[cfg(not(test))]
    {
        let mut held = RAM_TIERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        read(&mut held)
    }
    #[cfg(test)]
    {
        RAM_TIERS.with(|held| read(&mut held.borrow_mut()))
    }
}

/// **Notes the host tiers model `name`'s plan on card `card` placed under `--ram`** (its RAM split's held bytes),
/// replacing what an earlier plan of it noted.
pub(crate) fn note_ram_tiers(name: &str, card: u64, bytes: u64) {
    with_ram_tiers(|held| {
        held.retain(|(key, _)| !(key.0 == name && key.1 == card));
        held.push(((name.to_owned(), card), bytes));
    });
}

/// **Forgets the host tiers model `name`'s plan on card `card` noted**, before it is planned again.
pub(crate) fn forget_ram_tiers(name: &str, card: u64) {
    with_ram_tiers(|held| held.retain(|(key, _)| !(key.0 == name && key.1 == card)));
}

/// **The host tiers every plan noted** ([`note_ram_tiers`]), summed.
pub(crate) fn ram_tiers_placed() -> u64 {
    with_ram_tiers(|held| {
        held.iter()
            .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
    })
}

/// **The streaming windows each model's plan placed beside `--ram`**, by (model, card) (the review of fa0960337, its
/// High: a window held to the start's remainder alone let two replicas each place one in the same bytes): a plan notes
/// its own when its disk tier stands ([`note_nvme_window`]), replacing an earlier plan's, so the next model's or
/// replica's window sees the remainder less every other window placed.
#[cfg(not(test))]
static NVME_WINDOWS: std::sync::Mutex<Vec<((String, u64), u64)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
thread_local! {
    static NVME_WINDOWS: std::cell::RefCell<Vec<((String, u64), u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_nvme_windows<T>(read: impl FnOnce(&mut Vec<((String, u64), u64)>) -> T) -> T {
    #[cfg(not(test))]
    {
        let mut held = NVME_WINDOWS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        read(&mut held)
    }
    #[cfg(test)]
    {
        NVME_WINDOWS.with(|held| read(&mut held.borrow_mut()))
    }
}

/// **Notes the window model `name`'s plan on card `card` placed beside `--ram`** (zero: none), replacing what an
/// earlier plan of it noted.
pub(crate) fn note_nvme_window(name: &str, card: u64, bytes: u64) {
    with_nvme_windows(|held| {
        held.retain(|(key, _)| !(key.0 == name && key.1 == card));
        if bytes > 0 {
            held.push(((name.to_owned(), card), bytes));
        }
    });
}

/// **The windows every other plan placed beside `--ram`** ([`note_nvme_window`]): all but model `name`'s on `card`.
pub(crate) fn nvme_windows_beside(name: &str, card: u64) -> u64 {
    with_nvme_windows(|held| {
        held.iter()
            .filter(|(key, _)| !(key.0 == name && key.1 == card))
            .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
    })
}

/// **The NVMe bytes each served model's weights' spill file took** of the one `--nvme` ceiling, by model name (its disk
/// tier's streamed bound, noted where the plan decided it), so every other model's spill file and the prefix cache's disk
/// tiers take what is left (the review of 1b0b7ebaf, its first High: one figure a process let each model take the whole
/// ceiling). Replaced, never added twice, when the same model's plan is asked again.
#[cfg(not(test))]
static NVME_WEIGHTS: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
thread_local! {
    static NVME_WEIGHTS: std::cell::RefCell<std::collections::BTreeMap<String, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

fn with_nvme_weights<T>(work: impl FnOnce(&mut std::collections::BTreeMap<String, u64>) -> T) -> T {
    #[cfg(not(test))]
    {
        work(
            &mut NVME_WEIGHTS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
    #[cfg(test)]
    {
        NVME_WEIGHTS.with(|held| work(&mut held.borrow_mut()))
    }
}

/// **Notes the NVMe bytes `model`'s weights' spill file took** ([`NVME_WEIGHTS`]); zero forgets it.
pub(crate) fn note_nvme_weights(model: &str, bytes: u64) {
    with_nvme_weights(|held| {
        if bytes == 0 {
            held.remove(model);
        } else {
            held.insert(model.to_owned(), bytes);
        }
    });
}

/// The NVMe bytes every model's weights' spill file took ([`note_nvme_weights`]).
pub(crate) fn nvme_weights_noted() -> u64 {
    with_nvme_weights(|held| {
        held.values()
            .fold(0_u64, |sum, bytes| sum.saturating_add(*bytes))
    })
}

/// The NVMe bytes the spill files of the models other than `model` took ([`note_nvme_weights`]).
pub(crate) fn nvme_weights_beside(model: &str) -> u64 {
    with_nvme_weights(|held| {
        held.iter()
            .filter(|(name, _)| name.as_str() != model)
            .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
    })
}

/// **The NVMe bytes each served model's key/value disk store may take** of the one `--nvme` ceiling, by model name (plan
/// role 21, ADR-0069 B2), so the prefix cache's disk tier and the other models' stores take what is left.
#[cfg(not(test))]
static NVME_KV: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
thread_local! {
    static NVME_KV: std::cell::RefCell<std::collections::BTreeMap<String, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

fn with_nvme_kv<T>(work: impl FnOnce(&mut std::collections::BTreeMap<String, u64>) -> T) -> T {
    #[cfg(not(test))]
    {
        work(
            &mut NVME_KV
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
    #[cfg(test)]
    {
        NVME_KV.with(|held| work(&mut held.borrow_mut()))
    }
}

/// **Notes `model`'s key/value disk store of `bytes`** ([`NVME_KV`]), replacing an earlier plan's; zero forgets it.
pub(crate) fn note_nvme_kv(model: &str, bytes: u64) {
    with_nvme_kv(|held| {
        if bytes == 0 {
            held.remove(model);
        } else {
            held.insert(model.to_owned(), bytes);
        }
    });
}

/// The NVMe bytes every model's key/value disk store may take ([`note_nvme_kv`]).
pub(crate) fn nvme_kv_noted() -> u64 {
    with_nvme_kv(|held| {
        held.values()
            .fold(0_u64, |sum, bytes| sum.saturating_add(*bytes))
    })
}

/// The NVMe bytes the key/value disk stores of the models other than `model` may take ([`note_nvme_kv`]).
pub(crate) fn nvme_kv_beside(model: &str) -> u64 {
    with_nvme_kv(|held| {
        held.iter()
            .filter(|(name, _)| name.as_str() != model)
            .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
    })
}

/// One `--nvme` reading: the directory, the ask, the ceiling's bytes and the directory's free bytes.
type NvmeReading = Option<(std::path::PathBuf, MemoryAsk, u64, u64)>;

/// **What each served model holds on a device whose memory is the host's, outside `P`, once sealed**, by model name, and
/// the one `P` several models share there (the review of 495e54fa3, its High: each model was checked alone against the whole
/// ceiling, so several models' tiles past it together went unseen): the post-load check holds their sum and `P` to `--vram`.
#[cfg(not(test))]
static SEALED_HELD: std::sync::Mutex<(std::collections::BTreeMap<String, u64>, u64)> =
    std::sync::Mutex::new((std::collections::BTreeMap::new(), 0));

#[cfg(test)]
thread_local! {
    static SEALED_HELD: std::cell::RefCell<(std::collections::BTreeMap<String, u64>, u64)> =
        const { std::cell::RefCell::new((std::collections::BTreeMap::new(), 0)) };
}

fn with_sealed_held<T>(
    work: impl FnOnce(&mut (std::collections::BTreeMap<String, u64>, u64)) -> T,
) -> T {
    #[cfg(not(test))]
    {
        work(
            &mut SEALED_HELD
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
    #[cfg(test)]
    {
        SEALED_HELD.with(|held| work(&mut held.borrow_mut()))
    }
}

/// **Notes the one `P` several models share on the device** ([`SEALED_HELD`]).
pub(crate) fn note_shared_budget(p: u64) {
    with_sealed_held(|held| held.1 = p);
}

/// **Notes what `model` holds outside `P` once sealed** ([`SEALED_HELD`]) and answers every sealed model's sum and the
/// shared `P`.
pub(crate) fn note_sealed_held(model: &str, bytes: u64) -> (u64, u64) {
    with_sealed_held(|held| {
        held.0.insert(model.to_owned(), bytes);
        (
            held.0
                .values()
                .fold(0_u64, |sum, bytes| sum.saturating_add(*bytes)),
            held.1,
        )
    })
}

/// **Each model's room on its device outside its one budget `P`**, by model name, as its plan cut it (the device ceiling less
/// what the server holds there, the stores beside `P` and `P`; ABI 64's `pool-accounting` `parameters[2]`, written before the
/// model's load where the backend reads it).
#[cfg(not(test))]
static DEVICE_ROOM: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
thread_local! {
    static DEVICE_ROOM: std::cell::RefCell<std::collections::BTreeMap<String, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// **Notes `model`'s room on its device outside `P`** ([`DEVICE_ROOM`]), replacing an earlier plan's.
pub(crate) fn note_device_room(model: &str, bytes: u64) {
    #[cfg(not(test))]
    DEVICE_ROOM
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(model.to_owned(), bytes);
    #[cfg(test)]
    DEVICE_ROOM.with(|held| {
        held.borrow_mut().insert(model.to_owned(), bytes);
    });
}

/// `model`'s room on its device outside `P` ([`note_device_room`]), zero where no plan noted one.
pub(crate) fn device_room_of(model: &str) -> u64 {
    #[cfg(not(test))]
    {
        DEVICE_ROOM
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(model)
            .copied()
            .unwrap_or(0)
    }
    #[cfg(test)]
    {
        DEVICE_ROOM.with(|held| held.borrow().get(model).copied().unwrap_or(0))
    }
}

/// **The `--nvme` ceiling as it was read at the start** (the review of 1b0b7ebaf, its second High: read again after the load,
/// a sized `--nvme` met the free bytes the spill file had taken and refused a start that fit, and a share was cut again from
/// them): read once and handed to every later reading of the same directory and ask.
#[cfg(not(test))]
static NVME_READ: std::sync::Mutex<NvmeReading> = std::sync::Mutex::new(None);

#[cfg(test)]
thread_local! {
    static NVME_READ: std::cell::RefCell<NvmeReading> = const { std::cell::RefCell::new(None) };
}

/// **The `--nvme` ceiling read at the start for `root` and `ask`**, `(bytes, free)`, or the reading `read` answers, noted
/// for every later call ([`NVME_READ`]). Another directory or ask is read anew.
///
/// # Errors
/// What `read` answers.
pub(crate) fn nvme_read_once<E>(
    root: &std::path::Path,
    ask: MemoryAsk,
    read: impl FnOnce() -> Result<(u64, u64), E>,
) -> Result<(u64, u64), E> {
    #[cfg(not(test))]
    let noted = NVME_READ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    #[cfg(test)]
    let noted = NVME_READ.with(|held| held.borrow().clone());
    if let Some((path, asked, bytes, free)) = noted
        && path == root
        && asked == ask
    {
        return Ok((bytes, free));
    }
    let (bytes, free) = read()?;
    let entry = Some((root.to_path_buf(), ask, bytes, free));
    #[cfg(not(test))]
    {
        *NVME_READ
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = entry;
    }
    #[cfg(test)]
    NVME_READ.with(|held| *held.borrow_mut() = entry);
    Ok((bytes, free))
}

/// The server's RAM ceiling, once `serve` set it ([`hold_ram_under`]).
static RAM: std::sync::Mutex<Option<RamState>> = std::sync::Mutex::new(None);

/// The host stores' defaults as the RAM ceiling cut them ([`cut_host_stores`]), `[swap, prefix
/// cache memory tier, snapshots]`, once a plan cut them.
#[cfg(not(test))]
static STORES: std::sync::Mutex<Option<[u64; 3]>> = std::sync::Mutex::new(None);

// **In the test build the cut is a thread's own**: a test that runs a whole plan under a RAM ceiling cuts the
// stores, and the tests that read a store's default run beside it on other threads (the whole-plan test of the
// one-shot ceiling made `the_prefix_store_keeps_its_host_room_from_the_default` read its cut).
#[cfg(test)]
thread_local! {
    static STORES: std::cell::Cell<Option<[u64; 3]>> = const { std::cell::Cell::new(None) };
}

/// The cut the process (a test: the thread) holds.
fn stores_cut() -> Option<[u64; 3]> {
    #[cfg(not(test))]
    {
        STORES.lock().ok().and_then(|held| *held)
    }
    #[cfg(test)]
    {
        STORES.with(std::cell::Cell::get)
    }
}

/// **Holds every reading of host memory this process plans with under `state`** (`serve`).
pub(crate) fn hold_ram_under(state: RamState) {
    if let Ok(mut held) = RAM.lock() {
        *held = Some(state);
    }
}

/// The server's RAM ceiling, if `serve` set one.
pub(crate) fn ram() -> Option<RamState> {
    RAM.lock().ok().and_then(|held| *held)
}

/// **A reading of host memory held under the server's RAM ceiling**: its available figure never
/// more than what the ceiling leaves; the reading itself with no ceiling set.
pub(crate) fn under_ram(
    memory: tenta_serving::placement::SystemMemory,
) -> tenta_serving::placement::SystemMemory {
    under_ram_with(memory, ram())
}

/// [`under_ram`] under the ceiling `ram`.
fn under_ram_with(
    memory: tenta_serving::placement::SystemMemory,
    ram: Option<RamState>,
) -> tenta_serving::placement::SystemMemory {
    match (ram, memory.available()) {
        (Some(state), Some(now)) => memory.less(now.saturating_sub(state.room(now))),
        _ => memory,
    }
}

/// **A target model's load, as the two instants it holds most at** (the coordinator's ruling of 2026-11-19, after the
/// GB10 aborted loading the 27B: its backend staged the manifest's whole arena beside the weights it built, and nothing
/// priced it). On one memory (a card's, or the host's for a discrete card's staging): `backed` is what the server
/// really holds there when the load begins (the models loaded before it, a drafter's image already sealed), `steady`
/// what this load keeps on that memory under its plan (its weights and its working set's charge; a pool allocated at the seal is not priced here), `stage` what it holds
/// only until its seal ends ([`crate::backend::target_load_stage_bytes`]), `drafter_attach` what its drafter's attach
/// adds, and `room` the memory's whole room: what it had available at the server's start less its reserve.
///
/// **The check is on what is backed, not on what is charged**: under one byte budget `P` is not mapped at the load, so a
/// stage stands in room the ceiling set apart and nothing occupies yet; charging it to the ceiling (the drafter image's
/// rule) would take a 19 GB transient off the GB10's `P` for the server's life. Nothing is charged where the instants
/// hold; where one does not, no charge cures it and the start is refused by name ([`Self::refusal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoadPeak {
    pub stage: u64,
    pub steady: u64,
    pub drafter_attach: u64,
    pub backed: u64,
    pub room: u64,
}

impl LoadPeak {
    /// The end of the seal: the stage and what the load keeps, beside what was backed.
    pub(crate) const fn at_seal(&self) -> u64 {
        self.backed
            .saturating_add(self.steady)
            .saturating_add(self.stage)
    }

    /// The drafter's attach: the stage is gone (the backend drops it when the seal ends), the attach's bytes are there.
    pub(crate) const fn at_attach(&self) -> u64 {
        self.backed
            .saturating_add(self.steady)
            .saturating_add(self.drafter_attach)
    }

    /// **The instant that holds most**, by name, with what stands beside the bytes it adds and those bytes.
    pub(crate) const fn worst(&self) -> (&'static str, u64, u64) {
        let beside = self.backed.saturating_add(self.steady);
        if self.at_attach() > self.at_seal() {
            ("attach", beside, self.drafter_attach)
        } else {
            ("seal", beside, self.stage)
        }
    }

    /// The bytes the worst instant is over the room by; zero where it holds.
    pub(crate) const fn over(&self) -> u64 {
        let (_, beside, added) = self.worst();
        beside.saturating_add(added).saturating_sub(self.room)
    }

    /// **The start line of a load's peak on `side`** (`card`, or `host` for a discrete card's staging), LOG CHANGE:
    /// the instant that holds most, and every term by name, so none hides in a sum (Spark's GB10 start of 2026-11-19:
    /// `beside=` was the backed bytes and the steady part together, and a drafter term that came to zero could not be
    /// seen): what the load stages until its seal ends, what its drafter's attach adds, what the server already
    /// backs, what the load keeps, and the room. **`backed` is the fall of the device's free memory since the host's
    /// first reading of it**: on a device whose memory is the host's that is the host's available memory, so it holds
    /// this server's host-side holdings too, and whatever else lowered it since (the page cache's share the kernel
    /// does not count as available); a host copy that already stood at the first reading is in the room instead.
    pub(crate) fn line(&self, side: &str, model: &str, past_ceiling: Option<u64>) -> String {
        let (instant, ..) = self.worst();
        format!(
            "tenta load_peak={side} model={model} instant={instant} stage={} drafter={} backed={} steady={} room={} \
             past_ceiling={} load_peak_charged=0",
            self.stage,
            self.drafter_attach,
            self.backed,
            self.steady,
            self.room,
            past_ceiling.map_or_else(|| "none".to_owned(), |bytes| bytes.to_string())
        )
    }

    /// **The warning of a stage in host memory past what is available** (a discrete card's staging, a tower's): the
    /// host's heap is pageable, so a load that passes available memory may still load through swap or the pagefile and
    /// is not refused (the review of fb0342a71: a 16 GB host loading a 19 GB model onto a 24 GB card loaded the day
    /// before); `None` where it holds.
    /// `side` is the word the stage's line carried: `host`, or `host-or-card` where the backend may keep the stage on
    /// the card instead (a discrete NVIDIA card that holds the arena twice does), in which case the warning says it
    /// holds only for a stage in host memory.
    pub(crate) fn host_warning(&self, side: &str, model: &str) -> Option<String> {
        let over = self.over();
        (over > 0).then(|| {
            let holds = if side == "host" {
                ""
            } else {
                " holds_if=the-stage-is-in-host-memory"
            };
            format!(
                "tenta load_peak={side} model={model} warning=stage-past-available-memory over={over} \
                 refused=no reason=host-memory-is-pageable{holds}"
            )
        })
    }

    /// **The refusal of a start whose load cannot be held**, naming the model, the instant and the figures; `None`
    /// where it holds.
    pub(crate) fn refusal(&self, side: &str, model: &str) -> Option<String> {
        let over = self.over();
        if over == 0 {
            return None;
        }
        let (instant, beside, added) = self.worst();
        let memory = if side == "host" {
            "host memory has"
        } else {
            "the device has"
        };
        Some(format!(
            "model `{model}`: its load holds {added} B at its {instant} beside {beside} B already held; {memory} \
             {} B; over by {over} B",
            self.room
        ))
    }
}

/// **A card's fixed memory, part by part** (the memory contract's C6, ABI 51): what the plan placed outside `P`, printed beside
/// what the card holds after the load (`tenta serve vram_parts`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemoryParts {
    pub weights: u64,
    pub weights_prepared: u64,
    pub drafter_fixed: u64,
    /// The vision tower beside the text model (`--mmproj`): its weights, its largest window's working set and its rows'
    /// pool, where the backend holds that from the load on, on the one card that holds it ([`note_tower_part`]).
    pub tower: u64,
    pub pass_scratch: u64,
    pub graphs: u64,
    pub code: u64,
    pub exchange: u64,
    /// What the working set is charged less its four parts: what the backend has not split yet.
    pub unattributed: u64,
    pub driver_overhead: u64,
    pub p: u64,
}

impl MemoryParts {
    /// **A card's parts from the plan's figures**: its weights on the card, its drafter's fixed part, the working set's
    /// answer and what it is charged (the larger of its budget figure and its bytes), the probe's overhead, and `P`.
    pub(crate) fn of(
        weights: u64,
        drafter_fixed: u64,
        (working, charged): (&tenta_serving::plugin::WorkingSetRepr, u64),
        driver_overhead: u64,
        p: u64,
    ) -> Self {
        Self {
            weights,
            weights_prepared: working.weights_prepared_bytes,
            drafter_fixed,
            // (noted by the tower's own load, which every road runs once the plan's parts stand)
            tower: 0,
            pass_scratch: working.pass_scratch_bytes,
            graphs: working.graph_bytes,
            code: working.code_bytes,
            exchange: working.exchange_bytes,
            unattributed: charged.saturating_sub(working.attributed_bytes()),
            driver_overhead,
            p,
        }
    }

    /// **The start line of card `card`** (`tenta serve vram_parts`): its parts, their sum, what the card holds with the pool
    /// at zero and the gap between the two, the figure each backend's test holds to its slack.
    pub(crate) fn line(&self, card: u64, without_the_pool: u64) -> String {
        format!(
            "tenta serve vram_parts card={card} {self} fixed={} held_without_the_pool={without_the_pool} gap={}",
            self.fixed(),
            i128::from(without_the_pool) - i128::from(self.fixed())
        )
    }

    /// **These parts and `other`'s summed on one card** (several models' parts), this card's `driver_overhead` and `p` kept.
    pub(crate) const fn plus(&self, other: &Self) -> Self {
        Self {
            weights: self.weights.saturating_add(other.weights),
            weights_prepared: self.weights_prepared.saturating_add(other.weights_prepared),
            drafter_fixed: self.drafter_fixed.saturating_add(other.drafter_fixed),
            tower: self.tower.saturating_add(other.tower),
            pass_scratch: self.pass_scratch.saturating_add(other.pass_scratch),
            graphs: self.graphs.saturating_add(other.graphs),
            code: self.code.saturating_add(other.code),
            exchange: self.exchange.saturating_add(other.exchange),
            unattributed: self.unattributed.saturating_add(other.unattributed),
            driver_overhead: self.driver_overhead,
            p: self.p,
        }
    }

    /// The parts held with `P` at zero: everything but `p`.
    pub(crate) const fn fixed(&self) -> u64 {
        self.weights
            .saturating_add(self.weights_prepared)
            .saturating_add(self.drafter_fixed)
            .saturating_add(self.tower)
            .saturating_add(self.pass_scratch)
            .saturating_add(self.graphs)
            .saturating_add(self.code)
            .saturating_add(self.exchange)
            .saturating_add(self.unattributed)
            .saturating_add(self.driver_overhead)
    }
}

impl fmt::Display for MemoryParts {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "weights={} weights_prepared={} drafter_fixed={} tower={} pass_scratch={} graphs={} code={} exchange={} \
             unattributed={} driver_overhead={} p={}",
            self.weights,
            self.weights_prepared,
            self.drafter_fixed,
            self.tower,
            self.pass_scratch,
            self.graphs,
            self.code,
            self.exchange,
            self.unattributed,
            self.driver_overhead,
            self.p
        )
    }
}

/// Each card's parts as the plan placed them ([`note_memory_parts`]).
static MEMORY_PARTS: std::sync::Mutex<Vec<(u64, MemoryParts)>> = std::sync::Mutex::new(Vec::new());

/// Notes card `card`'s fixed parts as the plan placed them, for the post-load line.
pub(crate) fn note_memory_parts(card: u64, parts: MemoryParts) {
    if let Ok(mut noted) = MEMORY_PARTS.lock() {
        match noted.iter_mut().find(|(known, _)| *known == card) {
            Some((_, kept)) => *kept = parts,
            None => noted.push((card, parts)),
        }
    }
}

/// **Notes the planned bytes of the vision tower's load as a part of card `card`** ([`MemoryParts::tower`]), once it is loaded there:
/// the plan's other parts stand by then on every road a tower is served on. A card with no parts noted prints no line and
/// takes none.
pub(crate) fn note_tower_part(card: u64, bytes: u64) {
    if let Some(parts) = memory_parts_on(card) {
        note_memory_parts(
            card,
            MemoryParts {
                tower: bytes,
                ..parts
            },
        );
    }
}

/// What [`note_memory_parts`] kept for card `card`.
pub(crate) fn memory_parts_on(card: u64) -> Option<MemoryParts> {
    MEMORY_PARTS.lock().ok().and_then(|noted| {
        noted
            .iter()
            .find(|(known, _)| *known == card)
            .map(|(_, parts)| *parts)
    })
}

/// What the vision tower's own ledger holds on each device whose holding is read from ledgers ([`note_tower_held`]).
static TOWER_HELD: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// **Notes what the vision tower loaded on device `card` holds, from its own ledger**: a device that is host memory is
/// not read again after the load, so its line adds the ledgers of the models on it, the text model's and this one.
pub(crate) fn note_tower_held(card: u64, bytes: u64) {
    if let Ok(mut held) = TOWER_HELD.lock() {
        match held.iter_mut().find(|(known, _)| *known == card) {
            Some((_, kept)) => *kept = bytes,
            None => held.push((card, bytes)),
        }
    }
}

/// What [`note_tower_held`] kept for `card`, zero for none.
pub(crate) fn tower_held_on(card: u64) -> u64 {
    TOWER_HELD.lock().map_or(0, |held| {
        held.iter()
            .find(|(known, _)| *known == card)
            .map_or(0, |(_, bytes)| *bytes)
    })
}

/// The pool bytes each card held once its model was sealed ([`note_pool_held`]).
static POOL_HELD: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// **Notes the pool bytes card `card` holds once its model is sealed** (`get_seat_capacity`'s `cache_bytes`: under one byte
/// budget the pool's mapped bytes), so the post-load check can read what the card holds with `P` at zero: the owner
/// decision of 2026-11-16 (a drafter never gives its memory back) lowers `P`, never the fixed part.
pub(crate) fn note_pool_held(card: u64, bytes: u64) {
    if let Ok(mut held) = POOL_HELD.lock() {
        match held.iter_mut().find(|(known, _)| *known == card) {
            Some((_, kept)) => *kept = kept.saturating_add(bytes),
            None => held.push((card, bytes)),
        }
    }
}

/// **The pool each model holds once sealed**, by model name ([`note_model_pool_held`]): for the checks that read one model's
/// own ledger, where a card's sum would take another model's records off it.
#[cfg(not(test))]
static MODEL_POOL_HELD: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
thread_local! {
    static MODEL_POOL_HELD: std::cell::RefCell<std::collections::BTreeMap<String, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// **Notes the pool `model` holds once sealed** ([`MODEL_POOL_HELD`]), replacing an earlier note.
pub(crate) fn note_model_pool_held(model: &str, bytes: u64) {
    #[cfg(not(test))]
    MODEL_POOL_HELD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(model.to_owned(), bytes);
    #[cfg(test)]
    MODEL_POOL_HELD.with(|held| {
        held.borrow_mut().insert(model.to_owned(), bytes);
    });
}

/// What [`note_model_pool_held`] kept for `model`, zero for none.
pub(crate) fn model_pool_held(model: &str) -> u64 {
    #[cfg(not(test))]
    {
        MODEL_POOL_HELD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(model)
            .copied()
            .unwrap_or(0)
    }
    #[cfg(test)]
    {
        MODEL_POOL_HELD.with(|held| held.borrow().get(model).copied().unwrap_or(0))
    }
}

/// What [`note_pool_held`] kept for card `card`, zero for none.
pub(crate) fn pool_held_on(card: u64) -> u64 {
    POOL_HELD.lock().map_or(0, |held| {
        held.iter()
            .find(|(known, _)| *known == card)
            .map_or(0, |(_, bytes)| *bytes)
    })
}

/// The host key/value store the plan asked for in all and how many hold a part of it ([`note_kv_host_store`]).
static KV_HOST_STORE: std::sync::Mutex<Option<(u64, u64)>> = std::sync::Mutex::new(None);

/// **Notes the host key/value store the plan asked for** (role 19): `bytes` in all and the `holders` that share them, one
/// for a model and for a tensor group's one store, the replica count for replicas' equal shares, the models that stream
/// for several models' shares by need, so the RAM line after the load names it on every road (AMD, 2026-11-16: a group's and replicas' store was named only by the plan role).
pub(crate) fn note_kv_host_store(bytes: u64, holders: u64) {
    if let Ok(mut held) = KV_HOST_STORE.lock() {
        *held = (bytes > 0).then_some((bytes, holders.max(1)));
    }
}

/// What [`DeviceSplit::admit`]'s refusal tells a server to do; a one-shot command's refusal says its own
/// ([`one_shot_remedy`]).
pub(crate) const SERVE_REMEDY: &str = "serve a smaller window, fewer slots or no drafter";

/// **A device split's refusal as a one-shot command reads it** (the review of f34f983d3: a `run` was told to
/// "serve a smaller window, fewer slots or no drafter"): `serve`'s is the refusal itself.
pub(crate) fn one_shot_remedy(word: &str, refusal: String) -> String {
    if word == "serve" {
        return refusal;
    }
    refusal.replace(
        SERVE_REMEDY,
        &format!("run `{word}` with a shorter prompt or without a drafter"),
    )
}

/// **Holds the note to what the one holder's pool took** (ADR-0069 amendment of 2026-11-25, decision 6: a grant is an
/// offer, the echo is the take): where one load was offered the whole store noted (`asked` bytes) and its backend's pool
/// took less, the RAM line after the load names the take, and no store where it took none. The bytes the plan left for
/// the store are no other host part's (the store is offered what `--ram` leaves after every other part), so given back
/// they stay under the ceiling, unheld. A store several holders share, or one noted at other bytes than this load was
/// offered, is left as the plan noted it. The plan's own row keeps the offer (`precision::set_kv_host_store` is not
/// undone: the load is over), and a road that prints its RAM line before it reads the take (a one-shot command under a
/// ceiling) notes no store today. Answers the bytes given back.
pub(crate) fn hold_kv_host_store_to(asked: u64, taken: u64) -> u64 {
    let Ok(mut held) = KV_HOST_STORE.lock() else {
        return 0;
    };
    match *held {
        Some((noted, 1)) if noted == asked && taken < asked => {
            *held = (taken > 0).then_some((taken, 1));
            asked - taken
        }
        _ => 0,
    }
}

/// What [`note_kv_host_store`] kept, `(bytes in all, holders)`.
pub(crate) fn kv_host_store_noted() -> Option<(u64, u64)> {
    KV_HOST_STORE.lock().ok().and_then(|held| *held)
}

/// The one-model server's device ceiling, what its device had available at the start and the `P` it wrote
/// ([`note_one_budget`]).
static ONE_BUDGET: std::sync::Mutex<Option<(u64, u64, u64, bool)>> = std::sync::Mutex::new(None);

/// **Notes a one-model server's device ceiling, the device's available bytes at the start and its `P`**, for the pool
/// warm-up's check (S3): what the device holds beside the pool after the warm-up's passes, plus `P`, against the ceiling.
pub(crate) fn note_one_budget(ceiling: u64, available: u64, p: u64, unified: bool) {
    if let Ok(mut held) = ONE_BUDGET.lock() {
        *held = Some((ceiling, available, p, unified));
    }
}

/// What the post-load check measured the one-model server's device to hold beside its pool ([`note_held_beside_the_pool`]).
static HELD_BESIDE_THE_POOL: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// **Notes what the device holds beside the pool once the model is loaded** (the post-load check's own figure, the
/// device's holding less the pool's): the figure the pool warm-up's check starts from on a unified device, where the
/// host's fall also counts what the server holds in host memory alone.
pub(crate) fn note_held_beside_the_pool(bytes: u64) {
    if let Ok(mut held) = HELD_BESIDE_THE_POOL.lock() {
        *held = Some(bytes);
    }
}

/// What [`note_held_beside_the_pool`] kept.
pub(crate) fn held_beside_the_pool_noted() -> Option<u64> {
    HELD_BESIDE_THE_POOL.lock().ok().and_then(|held| *held)
}

/// **What a unified device holds beside its pool after the warm-up's passes, and what the server holds in host memory
/// alone**, `(held beside the pool, host only)`: the post-load check's figure (`loaded`, the device's own holding less
/// the pool) plus what the passes added on the device (its free figure's fall across them, `device_fell`, less the
/// pool bytes they mapped, `mapped_grew`: one source at two instants); and the host's fall since the server's start
/// (`host_fell`) less everything the device shows (that holding and the mapped pool, `mapped`). The host-only part is
/// real memory of a unified device outside the device's counter and outside `P` (the stores reserved and touched at
/// the start, a drafter's kept image, a conversion source's kept pages). The host's whole fall is never the device
/// ceiling's check, which it used to be compared with (the Mac's Bielik starts of 2026-11-20: a false 1.5 GB over);
/// the host-only part is, since the owner's word of 2026-12-06 charges the process's own memory inside `--vram`'s
/// ceiling on one memory ([`one_memory_process_charge`]).
pub(crate) const fn unified_held_after_the_warm_up(
    loaded: u64,
    (device_fell, mapped_grew): (u64, u64),
    (host_fell, mapped): (u64, u64),
) -> (u64, u64) {
    let held = loaded.saturating_add(device_fell.saturating_sub(mapped_grew));
    let host_only = host_fell.saturating_sub(held).saturating_sub(mapped);
    (held, host_only)
}

/// **How far the warm-up's holding stands over the device ceiling** (S3, a named check): `on_device` (the holding beside
/// the pool and `P`) and, on one memory, `host` = `(host_only, priced)`: the host-only part as measured and what the plan
/// charged for it inside the one budget (the process's own memory, [`one_memory_process_charge`], and the kernel's part of
/// what the device maps, [`mapped_host_charge`]). The larger of the two is counted: the kernel's slab and page tables are
/// in the machine's fall, so a measured `host_only` may already hold the charge, which is never counted twice; and a
/// smaller reading is still charged as planned (the process's own figure holds no kernel memory, and the machine's fall
/// can hide the kernel's growth behind what the load's transient swapped out: the 31B's served start read 77 MB of
/// `host_only` at the warm-up while the kernel's slab and page tables grew by 1.77 GB, the review of 5d83dd9b4). `None` on a discrete card.
pub(crate) const fn warm_up_over_ceiling(
    ceiling: u64,
    on_device: u64,
    host: Option<(u64, u64)>,
) -> u64 {
    let beside = match host {
        Some((measured, priced)) if measured > priced => measured,
        Some((_, priced)) => priced,
        None => 0,
    };
    on_device.saturating_add(beside).saturating_sub(ceiling)
}

/// Whether the remainder of the RAM line was read from the process's own figure, and if so whether the device is
/// inside that figure ([`note_process_figure`]).
static PROCESS_FIGURE: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

/// **Notes that what the server holds in host memory beyond its named parts is read from the process's own figure**
/// (`device_inside`: whether the unified device is inside it), where the plan read it so, for the readers that
/// follow the plan without its host (the warm-up's check): two lines of one start never read two sources.
pub(crate) fn note_process_figure(device_inside: bool) {
    if let Ok(mut noted) = PROCESS_FIGURE.lock() {
        *noted = Some(device_inside);
    }
}

/// What [`note_process_figure`] kept: `None` where the plan read the machine's fall.
pub(crate) fn process_figure_noted() -> Option<bool> {
    PROCESS_FIGURE.lock().ok().and_then(|noted| *noted)
}

/// The figures [`note_one_budget`] kept, `(ceiling, available at the start, P, whether the device is unified)`.
pub(crate) fn one_budget_noted() -> Option<(u64, u64, u64, bool)> {
    ONE_BUDGET.lock().ok().and_then(|held| *held)
}

/// **The snapshot store's default yields to `bytes`** (the snapshots-to-weights rule of 2026-11-21): the other stores' cut
/// is kept, the snapshot store's is `bytes` (never more than it was).
pub(crate) fn yield_snapshot_store(bytes: u64) {
    let mut cut = stores_cut().unwrap_or([u64::MAX; 3]);
    cut[2] = cut[2].min(bytes);
    set_store_defaults(cut);
}

/// The stores' cut as kept now, `[swap, prefix cache memory tier, snapshots]`; none before any plan cut them.
pub(crate) fn stores_kept() -> Option<[u64; 3]> {
    stores_cut()
}

/// **Keeps each store at the lesser of the cut held now and `earlier`** (`--span replicas`): the stores' sizes
/// are one figure for every replica of a model, read at each replica's load, so a replica planned later, whose
/// room is larger by what an earlier one left its key/value store, never raises them past what the earlier
/// replica's hold counted.
pub(crate) fn keep_the_lesser_stores(earlier: [u64; 3]) {
    let Some(now) = stores_cut() else {
        return;
    };
    set_store_defaults([
        now[0].min(earlier[0]),
        now[1].min(earlier[1]),
        now[2].min(earlier[2]),
    ]);
}

/// **The host stores' defaults the plan cut** ([`cut_host_stores`]): `[swap, prefix cache memory
/// tier, snapshots]`, read where a store's size is decided and its flag was not written.
pub(crate) fn set_store_defaults(cut: [u64; 3]) {
    #[cfg(not(test))]
    if let Ok(mut held) = STORES.lock() {
        *held = Some(cut);
    }
    #[cfg(test)]
    STORES.with(|held| held.set(Some(cut)));
}

/// **What each model's disk tier staging kept once it yielded to streamed weights**, by model name (the coordinator's ruling
/// of 2026-11-21 on the Mac's 27B: 4 GiB of staging stood under the ceiling while more weights streamed; keyed by model since
/// the review of 640c022c4: one model's yield made every model's disk tier inert): absent where it did not yield. Read by the
/// model's staging figure ([`crate::device_staging_of`]) and its disk tier's bound ([`crate::per_model_disk`]), so the
/// charge and the largest image it takes are one.
#[cfg(not(test))]
static DISK_STAGING_KEPT: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
thread_local! {
    static DISK_STAGING_KEPT: std::cell::RefCell<std::collections::BTreeMap<String, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

fn with_disk_staging_kept<T>(
    work: impl FnOnce(&mut std::collections::BTreeMap<String, u64>) -> T,
) -> T {
    #[cfg(not(test))]
    {
        work(
            &mut DISK_STAGING_KEPT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
    #[cfg(test)]
    {
        DISK_STAGING_KEPT.with(|held| work(&mut held.borrow_mut()))
    }
}

/// **Notes what `model`'s disk tier staging kept** ([`DISK_STAGING_KEPT`]); `None` forgets it.
pub(crate) fn note_disk_staging_kept(model: &str, bytes: Option<u64>) {
    with_disk_staging_kept(|held| match bytes {
        Some(bytes) => {
            held.insert(model.to_owned(), bytes);
        }
        None => {
            held.remove(model);
        }
    });
}

/// What `model`'s disk tier staging kept once it yielded ([`note_disk_staging_kept`]).
pub(crate) fn disk_staging_kept(model: &str) -> Option<u64> {
    with_disk_staging_kept(|held| held.get(model).copied())
}

/// **Forgets the host stores' cut a plan made** ([`set_store_defaults`]), before the plan is asked again under other
/// figures (the host open item of 2026-11-21: a one-shot plan asked again without its drafter read the first plan's cut,
/// smaller than its own could be): the next plan cuts from the defaults, as the first did.
pub(crate) fn clear_store_defaults() {
    // (the disk tier's staging yields in the plan as the stores do, and is forgotten with them)
    with_disk_staging_kept(std::collections::BTreeMap::clear);
    #[cfg(not(test))]
    if let Ok(mut held) = STORES.lock() {
        *held = None;
    }
    #[cfg(test)]
    STORES.with(|held| held.set(None));
}

/// Whether a one-shot command's plan left part of its weights off the device ([`note_weights_off_the_device`]).
static WEIGHTS_OFF_THE_DEVICE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// **The snapshot page a one-shot command's model is estimated at** (its recurrent state and convolution window, read
/// off its shape before anything is loaded: [`note_one_shot_snapshot_page`]), zero before it is noted.
#[cfg(not(test))]
static ONE_SHOT_SNAPSHOT_PAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// (a test's own, as the stores' defaults are: tests run beside each other)
#[cfg(test)]
thread_local! {
    static ONE_SHOT_SNAPSHOT_PAGE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// **Notes the snapshot page a one-shot command's model is estimated at**, for the store its own prompt can publish
/// into ([`crate::one_shot_snapshot_points`]): what the plan charges before the load, and the budget set at the seal (a
/// backend whose page is larger holds fewer pages, said on a line; the budget is never raised past the plan's charge).
pub(crate) fn note_one_shot_snapshot_page(bytes: u64) {
    #[cfg(not(test))]
    ONE_SHOT_SNAPSHOT_PAGE.store(bytes, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    ONE_SHOT_SNAPSHOT_PAGE.with(|page| page.set(bytes));
}

/// What [`note_one_shot_snapshot_page`] noted.
pub(crate) fn one_shot_snapshot_page() -> u64 {
    #[cfg(not(test))]
    return ONE_SHOT_SNAPSHOT_PAGE.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    ONE_SHOT_SNAPSHOT_PAGE.with(std::cell::Cell::get)
}

/// **Notes that the command's plan keeps part of its weights in host memory or on disk**, so its result lines say
/// so ([`measurement_label`]).
pub(crate) fn note_weights_off_the_device() {
    WEIGHTS_OFF_THE_DEVICE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// **What a `bench` or `gate` result line adds where the figure was taken with weights not all on the device**
/// (the coordinator's ruling of 2026-11-20: a one-shot command's weights may leave the device as `serve`'s do, the
/// engine fitting itself on any device, and a figure taken that way is LABELLED, never refused): nothing, or
/// ` measurement=weights-not-all-on-device`.
pub(crate) fn measurement_label() -> &'static str {
    if WEIGHTS_OFF_THE_DEVICE.load(std::sync::atomic::Ordering::Relaxed) {
        " measurement=weights-not-all-on-device"
    } else {
        ""
    }
}

/// The default of store `index` (`0` swap, `1` prefix cache memory tier, `2` snapshots), as the
/// plan cut it, or `default` before any cut.
pub(crate) fn store_default(index: usize, default: u64) -> u64 {
    stores_cut()
        .and_then(|cut| cut.get(index).copied())
        .map_or(default, |cut| cut.min(default))
}

/// The fewest key/value bytes a position of the served model's transfer image takes, once a plan
/// charged a staged image ([`note_image_bytes_per_position`]).
static IMAGE_POSITION: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// **Notes what a position of the served model's transfer image takes at least** (its key/value
/// bytes), where a plan charges a staged image bounded by the largest image a tier keeps
/// ([`staging_bound`]): the tiers are told it, so they decline a longer prefix before the backend
/// stages it and the bound holds. The fewest noted is kept.
pub(crate) fn note_image_bytes_per_position(bytes: u64) {
    if bytes == 0 {
        return;
    }
    if let Ok(mut held) = IMAGE_POSITION.lock() {
        *held = Some(held.map_or(bytes, |noted| noted.min(bytes)));
    }
}

/// What [`note_image_bytes_per_position`] noted, zero before any plan charged a staged image.
pub(crate) fn image_bytes_per_position() -> u64 {
    IMAGE_POSITION
        .lock()
        .ok()
        .and_then(|held| *held)
        .unwrap_or(0)
}

/// `MemTotal` of `/proc/meminfo` in bytes, or nothing where it cannot be read.
pub(crate) fn host_memory_total() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    total_of(&text)
}

fn total_of(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let rest = line.strip_prefix("MemTotal:")?;
        let mut words = rest.split_whitespace();
        let count = words.next()?.parse::<u64>().ok()?;
        match (words.next(), words.next()) {
            (Some("kB"), None) => count.checked_mul(1024),
            _ => None,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A start waits for the memory of a server that has just ended, and for nothing else**: it reads through a still
    /// stretch as long as the measured one, ends as soon as the models fit, takes what came where they never do, and a
    /// start whose models fit, or that nobody gives anything, waits not at all or two seconds. **One whose models fit already waits
    /// too where a server's memory is still wired**: 69 GB available held a file of 53 and left a pool of 3 where it is 42.
    ///
    /// **Mutation:** end at the first reading that brought nothing: the start behind a server of 57 GB sees 40 GB. Or look at what is
    /// available alone: the one behind the wired 63 GB sees 69. Or end at the first whole reading: 85 GB of 115 are there.
    #[test]
    fn a_start_waits_for_the_memory_of_an_ended_server() {
        const GB: u64 = 1_000_000_000;
        const MODELS: u64 = 56 * GB;
        let run_wired = |models: u64, readings: &[(usize, u64)], wired: &[(usize, u64)]| {
            // a reading by the whole steps before it, and those of the short ones
            let (at, waited) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
            let read = || {
                let of = |all: &[(usize, u64)]| {
                    let own = all
                        .iter()
                        .rev()
                        .find(|own| own.0 <= waited.get() + at.get());
                    own.map(|own| own.1)
                };
                let available = of(readings)?;
                let wired = of(wired).unwrap_or(0);
                Some(HostReading { available, wired })
            };
            let came = wait_for_memory(models, read, |step| {
                assert!([READ_EVERY, READ_AGAIN].contains(&step));
                let count = if step == READ_EVERY { &waited } else { &at };
                count.set(count.get() + 1);
            });
            (came, waited.get())
        };
        let run = |models, readings: &[(usize, u64)]| run_wired(models, readings, &[]);
        // 0.75 s of nothing, then two steps
        let behind = [(0, 40 * GB), (3, 55 * GB), (5, 97 * GB)];
        assert_eq!(run(MODELS, &behind), (Some((40 * GB, 97 * GB)), 5));
        // more comes, and never enough
        let short = [(0, 40 * GB), (2, 50 * GB)];
        let (came, waited) = run(MODELS, &short);
        assert_eq!(came, Some((40 * GB, 50 * GB)));
        assert_eq!(waited, 2 + STILL_READINGS);
        // what comes later than the still stretch is not waited for
        let late = [(0, 40 * GB), (STILL_READINGS + 1, 97 * GB)];
        assert_eq!(run(MODELS, &late), (None, STILL_READINGS));
        // a drift is no growth
        let drift = (0..200).map(|at| (at, 40 * GB + at as u64 * 1_000));
        let drift = drift.collect::<Vec<_>>();
        assert_eq!(run(MODELS, &drift), (None, STILL_READINGS));
        // growth without an end is waited for twenty seconds
        let slow = (0..200).map(|at| (at, 10 * GB + at as u64 * (100 << 20)));
        let slow = slow.collect::<Vec<_>>();
        assert_eq!(run(MODELS, &slow).1, MOST_READINGS);
        // models that fit, no models, and a host that is not read
        assert_eq!(run(MODELS, &[(0, 97 * GB)]), (None, 0));
        assert_eq!(run(0, &[(0, GB)]), (None, 0));
        assert_eq!(run(MODELS, &[]), (None, 0));
        // models that fit beside an ended server's memory, which comes in the fourth reading; beside a serving one; and at rest
        let fits = [(0, 71 * GB), (4, 115 * GB)];
        let ended = run_wired(MODELS, &fits, &[(0, 63 * GB), (4, 8 * GB)]);
        assert_eq!(ended, (Some((71 * GB, 115 * GB)), 4));
        let serving = run_wired(MODELS, &[(0, 71 * GB)], &[(0, 63 * GB)]);
        assert_eq!(serving, (None, STILL_READINGS));
        let rest = run_wired(MODELS, &[(0, 71 * GB)], &[(0, 8 * GB)]);
        assert_eq!(rest, (None, 0));
        assert_eq!(run_wired(0, &[(0, GB)], &[(0, 63 * GB)]), (None, 0));
        // nothing is wired any more while half of it is still to come: the short steps follow it to its end
        let half = [(0, 85 * GB), (1, 95 * GB), (2, 105 * GB), (3, 115 * GB)];
        assert_eq!(run(MODELS, &half), (Some((85 * GB, 115 * GB)), 0));
    }

    /// A split file counts its members and no neighbour, a directory its files, and a path of nothing no byte.
    #[test]
    fn a_models_files_are_all_counted() {
        let directory = std::env::temp_dir().join(format!("tenta-bytes-{}", std::process::id()));
        std::fs::create_dir_all(directory.join("inner")).expect("a directory");
        for (name, bytes) in [
            ("own-00001-of-00002.gguf", 5),
            ("own-00002-of-00002.gguf", 7),
            ("own.gguf", 11),
            ("other-00001-of-00002.gguf", 13),
        ] {
            std::fs::write(directory.join(name), vec![0; bytes]).expect("a file");
        }
        let of = |name: &str| bytes_on_disk(&directory.join(name));
        let read = [
            of("own-00001-of-00002.gguf"),
            of("own.gguf"),
            of("none.gguf"),
            bytes_on_disk(&directory),
        ];
        std::fs::remove_dir_all(&directory).expect("the directory goes");
        assert_eq!(read, [12, 11, 0, 36]);
    }

    /// **Every placed streaming window is noted, and each plan sees the others'** (the review of fa0960337, its High: two
    /// replicas each placed a window in one remainder): a model's window on a card replaces its earlier note, a second
    /// replica on another card sees the first's, and a plan that places none forgets its own.
    ///
    /// **Mutation (by reading).** Count a plan's own window among the others': its second plan sees itself.
    #[test]
    fn every_placed_window_is_noted_and_seen_by_the_other_plans() {
        let window = 1_233_125_376;
        note_nvme_window("default", 0, window);
        assert_eq!(
            nvme_windows_beside("default", 0),
            0,
            "its own is not the others'"
        );
        assert_eq!(
            nvme_windows_beside("default", 1),
            window,
            "the second replica sees it"
        );
        note_nvme_window("default", 0, window);
        assert_eq!(
            nvme_windows_beside("default", 1),
            window,
            "a plan asked again counted once"
        );
        note_nvme_window("default", 1, window);
        assert_eq!(nvme_windows_beside("other", 0), 2 * window);
        note_nvme_window("default", 0, 0);
        assert_eq!(
            nvme_windows_beside("default", 1),
            0,
            "a plan that places none forgets its own"
        );
    }

    /// **A device part's reading on one memory is not held to --ram** (the review of 3a1874c4e, its second High: the GB10's
    /// DFlash 2 tables were checked against host memory under an unwritten --ram, 0 there, and the drafter was left out at
    /// defaults): before a unified device is read a reading is held under the RAM ceiling; once one is, a device part's
    /// reading is the system's own, which the device ceiling holds where its own reading applies it.
    ///
    /// **Mutation (by reading).** Hold it under --ram on one memory too: the second assertion reads 1 GiB.
    #[test]
    fn a_device_parts_reading_on_one_memory_is_not_held_to_ram() {
        const GIB: u64 = 1 << 30;
        let ram = Some(
            RamState::new(
                MemoryCeiling::ram(Some(MemoryAsk::Bytes(GIB))),
                Some(40 * GIB),
                Some(48 * GIB),
            )
            .expect("a RAM ceiling"),
        );
        let memory = tenta_serving::placement::SystemMemory::from_os_available(40 * GIB);
        assert_eq!(
            device_or_ram(memory, false, ram).available(),
            Some(GIB),
            "off one memory: under --ram"
        );
        assert_eq!(
            device_or_ram(memory, true, ram).available(),
            Some(40 * GIB),
            "on one memory: the device's, not --ram's"
        );
    }

    /// **On a device whose memory is the host's own the two ceilings are shares of one memory** (the owner's three tiers of
    /// 2026-11-21, choice 1 and D2, and the ruling on the review of 3a1874c4e: "never past 100 %" for any form): with 40 GiB
    /// available, an unwritten `--vram` beside a written `--ram 16GiB` is 24 GiB (it was 36 GiB, 52 GiB on 40), beside
    /// `--ram 30%` 28 GiB, beside `--ram 5%` still its own 36 GiB; a written `--vram` stays as written; an unwritten `--ram`
    /// holds nothing there and says so; a written pair past what was available is refused by name, a pair with one default
    /// never.
    ///
    /// **Mutations (run).** Lower the default only for a share: the 16 GiB size keeps 36 GiB and the first assertion fails.
    /// Answer an unwritten `--ram` its 90 % on a unified device: the `Some(0)` assertion fails.
    #[test]
    fn a_unified_devices_ceilings_are_shares_of_one_memory() {
        const GIB: u64 = 1 << 30;
        const AVAILABLE: u64 = 40 * GIB;
        let ram = |written: Option<MemoryAsk>| {
            RamState::new(MemoryCeiling::ram(written), Some(AVAILABLE), Some(48 * GIB))
                .expect("a RAM ceiling")
        };
        let vram = MemoryCeiling::device(None);
        let device = |ceiling: MemoryCeiling, host: Option<MemoryAsk>| {
            unified_device_ceiling(ceiling, Some(ram(host)), AVAILABLE)
                .bytes_on(AVAILABLE, AVAILABLE)
                .expect("bytes")
        };
        assert_eq!(device(vram, Some(MemoryAsk::Bytes(16 * GIB))), 24 * GIB);
        assert_eq!(device(vram, Some(MemoryAsk::Percent(30))), 28 * GIB);
        assert_eq!(device(vram, Some(MemoryAsk::Percent(5))), 36 * GIB);
        let written = MemoryCeiling::device(Some(MemoryAsk::Percent(95)));
        assert_eq!(device(written, Some(MemoryAsk::Bytes(16 * GIB))), 38 * GIB);
        assert_eq!(
            device(vram, None),
            36 * GIB,
            "an unwritten --ram lowers nothing"
        );
        note_unified_device_read();
        assert_eq!(
            ram(None).bytes(),
            Some(0),
            "an unwritten --ram is no host tier there"
        );
        assert!(
            ram(None)
                .describe()
                .starts_with("0 (the default on a device whose memory")
        );
        assert_eq!(ram(Some(MemoryAsk::Bytes(2 * GIB))).bytes(), Some(2 * GIB));
        let refused = unified_pair_refused((36 * GIB, true), (8 * GIB, true), 40 * GIB)
            .expect("a written pair past the memory");
        assert!(
            refused.starts_with("--vram ") && refused.contains("--ram "),
            "{refused}"
        );
        assert_eq!(
            unified_pair_refused((36 * GIB, false), (8 * GIB, true), 40 * GIB),
            None
        );
        assert_eq!(
            unified_pair_refused((30 * GIB, true), (8 * GIB, true), 40 * GIB),
            None
        );
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn a_ceiling_is_a_size_or_a_whole_percentage() {
        assert_eq!(parse("24GiB", "--vram"), Ok(MemoryAsk::Bytes(24 * GIB)));
        assert_eq!(
            parse("512MiB", "--ram"),
            Ok(MemoryAsk::Bytes(512 * 1024 * 1024))
        );
        assert_eq!(parse("4096", "--vram"), Ok(MemoryAsk::Bytes(4096)));
        assert_eq!(parse("70%", "--ram"), Ok(MemoryAsk::Percent(70)));
        assert_eq!(parse("100%", "--vram"), Ok(MemoryAsk::Percent(100)));
        for bad in [
            "",
            "0",
            "0%",
            "101%",
            "abc",
            "fit",
            "1.5GiB",
            "-1GiB",
            "%",
            "18446744073709551615GiB",
        ] {
            assert!(parse(bad, "--vram").is_err(), "{bad:?} must be refused");
        }
        assert!(
            parse("abc", "--ram")
                .expect_err("refused")
                .starts_with("--ram abc")
        );
    }

    /// **A card's outputs are read by its own PCI address, and a monitor is what one start cannot rule out**: a tree as the
    /// R9700 pair's and the RTX 3090s' hosts have it (2026-12-28). Another card's monitor says nothing of this one, a
    /// `Writeback` entry is no output, and a card that lists none, an output that says neither and an address the system does
    /// not know are unread.
    ///
    /// **Mutations caught:** the outputs of every card read; `Writeback` counted; an unknown output or an empty list free.
    // (a system that takes a colon in a file's name)
    #[cfg(unix)]
    #[test]
    fn a_cards_outputs_are_read_by_its_own_address() {
        let root = std::env::temp_dir().join(format!("tenta-outputs-{}", std::process::id()));
        for (output, status) in [
            ("0000:03:00.0/drm/card1/card1-DP-1", "disconnected\n"),
            ("0000:03:00.0/drm/card1/card1-HDMI-A-1", "connected\n"),
            ("0000:07:00.0/drm/card0/card0-DP-4", "disconnected\n"),
            ("0000:07:00.0/drm/card0/card0-HDMI-A-2", "disconnected\n"),
            ("0000:07:00.0/drm/card0/card0-Writeback-2", "unknown\n"),
            ("0000:08:00.0/drm/card4/card4-DP-9", "unknown\n"),
            ("0000:09:00.0/drm/card5/power", "auto\n"),
            ("0000:09:00.0/drm/renderD129", ""),
        ] {
            let output = root.join(output);
            std::fs::create_dir_all(&output).expect("a directory");
            std::fs::write(output.join("status"), status).expect("a status");
        }
        let read = [
            "0000:03:00.0",
            "0000:07:00.0",
            "0000:08:00.0",
            "0000:09:00.0",
            "0000:0a:00.0",
        ]
        .map(|address| outputs_of(&root, address));
        std::fs::remove_dir_all(&root).expect("the directory goes");
        let monitor = Outputs::Monitor("HDMI-A-1".to_owned());
        let unread = || Outputs::Unread;
        assert_eq!(read, [monitor, Outputs::Free, unread(), unread(), unread()]);
    }

    /// **A discrete card's default share is its target's row only where no monitor is plugged in**, and the driver's headroom
    /// stays free under any share: 98 % of an 8 GiB card would leave 164 MiB of it.
    ///
    /// **Mutations caught:** the row taken beside a monitor or an unread output; a written ceiling moved by a share; the
    /// headroom not kept past the ceiling.
    #[test]
    fn a_default_share_is_the_targets_row_where_no_monitor_is_plugged_in() {
        let monitor = Outputs::Monitor("DP-1".to_owned());
        let is = |percent: u64, why: &str| (percent, why.to_owned());
        assert_eq!(
            default_share(Some(98), &monitor),
            is(90, "a-monitor-on-DP-1")
        );
        assert_eq!(
            default_share(Some(98), &Outputs::Unread),
            is(90, "outputs-unread")
        );
        assert_eq!(default_share(None, &Outputs::Free), is(90, "no-row"));
        assert_eq!(
            default_share(Some(98), &Outputs::Free),
            is(98, "no-monitor")
        );
        // an unwritten ceiling takes it and stays the default, a written one is as written
        let own = MemoryCeiling::device(None).defaulting_to_percent(98);
        assert_eq!(own.source(), "default");
        assert_eq!(own.bytes_on(100 * GIB, 100 * GIB), Ok(98 * GIB));
        let written = MemoryCeiling::device(Some(MemoryAsk::Percent(70)));
        assert_eq!(written.defaulting_to_percent(98), written);
        // what a fit may place: the smaller of the ceiling and the card less the headroom
        let headroom = 256 << 20;
        let placed = |gib: u64| {
            let bytes = own.bytes_on(gib * GIB, gib * GIB).expect("a ceiling");
            free_under_holding(bytes, headroom, (gib * GIB, gib * GIB), 0) - headroom
        };
        assert_eq!(placed(8), 8 * GIB - headroom);
        assert_eq!(placed(32), 32 * GIB * 98 / 100);
    }

    /// **The defaults are 90 % of what each device had available and 90 % of the host's available
    /// memory** (owner decisions of 2026-11-12: the RAM default was 50 % first, then 90 %).
    #[test]
    fn the_defaults_are_ninety_percent_of_what_is_available() {
        let device = MemoryCeiling::device(None);
        assert_eq!(device.source(), "default");
        assert_eq!(device.bytes_on(20 * GIB, 32 * GIB), Ok(18 * GIB));
        assert_eq!(
            device.describe(20 * GIB, 32 * GIB),
            format!(
                "{} (90% of {} available of {})",
                18 * GIB,
                20 * GIB,
                32 * GIB
            )
        );
        let ram = MemoryCeiling::ram(None);
        assert_eq!((ram.source(), ram.flag()), ("default", "--ram"));
        assert_eq!(ram.bytes_on(60 * GIB, 128 * GIB), Ok(54 * GIB));
        assert_eq!(
            MemoryCeiling::device(Some(MemoryAsk::Percent(90))).source(),
            "--vram"
        );
        assert_eq!(
            MemoryCeiling::ram(Some(MemoryAsk::Percent(50))).source(),
            "--ram"
        );
    }

    /// **A percentage is of what was available at the start, not of the total; a size is
    /// absolute**: 70 % of a 32 GiB card that had 20 GiB free is 14 GiB, and 8 GiB is 8 GiB
    /// whatever was free.
    #[test]
    fn a_percentage_is_of_what_was_available_and_a_size_is_absolute() {
        let share = MemoryCeiling::device(Some(MemoryAsk::Percent(70)));
        assert_eq!(share.bytes_on(20 * GIB, 32 * GIB), Ok(14 * GIB));
        assert_eq!(share.bytes_on(32 * GIB, 32 * GIB), Ok(32 * GIB * 7 / 10));
        assert!(share.is_a_share());
        let size = MemoryCeiling::device(Some(MemoryAsk::Bytes(8 * GIB)));
        assert_eq!(size.bytes_on(20 * GIB, 32 * GIB), Ok(8 * GIB));
        assert_eq!(size.bytes_on(4 * GIB, 32 * GIB), Ok(8 * GIB));
        assert!(!size.is_a_share());
        assert_eq!(
            size.describe(16 * GIB, 32 * GIB),
            format!(
                "{} (50.0% of {} available of {})",
                8 * GIB,
                16 * GIB,
                32 * GIB
            )
        );
    }

    #[test]
    fn a_written_size_past_the_memory_is_refused_and_named() {
        let refused = MemoryCeiling::device(Some(MemoryAsk::Bytes(40 * GIB)))
            .bytes_on(30 * GIB, 32 * GIB)
            .expect_err("past the card");
        assert!(refused.starts_with("--vram "), "{refused}");
        assert!(refused.contains("more than the"), "{refused}");
        let ram = MemoryCeiling::ram(Some(MemoryAsk::Bytes(200 * GIB)))
            .bytes_on(60 * GIB, 128 * GIB)
            .expect_err("past the host");
        assert!(ram.starts_with("--ram "), "{ram}");
    }

    fn split(weights: u64, working_set: u64, drafter: u64, kv_pool: u64) -> DeviceSplit {
        DeviceSplit {
            card: 1,
            available: 31 * GIB,
            total: 32 * GIB,
            ceiling: 28 * GIB,
            weights,
            working_set,
            seat_working_set: 0,
            drafter,
            kv_pool,
            other: 0,
            budget: None,
        }
    }

    /// **Every part is held to the device's ceiling, and the refusal names the part that passes it**.
    #[test]
    fn the_ceiling_holds_every_part_and_the_refusal_names_the_part() {
        let ceiling = MemoryCeiling::device(Some(MemoryAsk::Bytes(28 * GIB)));
        assert!(
            split(16 * GIB, 4 * GIB, 3 * GIB, 5 * GIB)
                .admit(ceiling)
                .is_ok()
        );
        let drafter = split(16 * GIB, 10 * GIB, 3 * GIB, 0)
            .admit(ceiling)
            .expect_err("the drafter passes it");
        assert!(drafter.starts_with("--vram: the drafter "), "{drafter}");
        assert!(drafter.contains(&format!("{} over", GIB)), "{drafter}");
        let weights = split(30 * GIB, 0, 0, 0)
            .admit(ceiling)
            .expect_err("weights");
        assert!(weights.starts_with("--vram: the weights "), "{weights}");
        let pool = split(16 * GIB, 4 * GIB, 3 * GIB, 6 * GIB)
            .admit(ceiling)
            .expect_err("the pool");
        assert!(
            pool.starts_with("--vram: the key and value pool "),
            "{pool}"
        );
        let line = split(16 * GIB, 4 * GIB, 3 * GIB, 5 * GIB).to_string();
        assert!(line.contains(&format!("held={}", 28 * GIB)), "{line}");
        assert!(line.contains("under_ceiling=0"), "{line}");
    }

    /// **The host store of a streamed key/value history is a named part of the RAM line** (ABI 50, plan role 19): counted in
    /// what the server holds, printed as `host_held=`, placed before the optional stores and named in the refusal.
    ///
    /// **Mutation.** Leave it out of `held` or of `admit`: this fails.
    /// **A card's parts name every fixed byte and leave `P` out** (the memory contract's C6): the four working-set parts as
    /// the backend answered them, the rest of the working set's charge as `unattributed`, beside the weights, the prepared
    /// weights, the drafter's fixed part and the probe's overhead; `P` is printed and never in the fixed sum.
    ///
    /// **Mutation.** Count `P` in the fixed sum, or drop the unattributed rest: this fails.
    #[test]
    fn the_card_parts_name_every_fixed_byte_and_leave_p_out() {
        let working = tenta_serving::plugin::WorkingSetRepr {
            struct_size: std::mem::size_of::<tenta_serving::plugin::WorkingSetRepr>(),
            allocations: 3,
            bytes: 900,
            budgeted: 1_000,
            pass_scratch_bytes: 500,
            graph_bytes: 100,
            code_bytes: 50,
            exchange_bytes: 0,
            weights_prepared_bytes: 7,
            ..tenta_serving::plugin::WorkingSetRepr::UNWRITTEN
        };
        let parts = MemoryParts::of(10_000, 2_000, (&working, 1_200), 300, 4 * GIB);
        assert_eq!(parts.unattributed, 1_200 - 650);
        assert_eq!(parts.fixed(), 10_000 + 7 + 2_000 + 650 + 550 + 300);
        let line = parts.to_string();
        for part in [
            "weights=10000 ",
            "weights_prepared=7 ",
            "drafter_fixed=2000 ",
            "tower=0 ",
            "pass_scratch=500 ",
            "unattributed=550 ",
            "driver_overhead=300 ",
            "p=4294967296",
        ] {
            assert!(line.contains(part), "{line}");
        }
        // the start line every road prints (the card's, and the CPU's from its own ledger): the parts, their sum, what is
        // held with the pool at zero and the gap, signed
        let fixed = parts.fixed();
        assert_eq!(
            parts.line(3, fixed - 9),
            format!(
                "tenta serve vram_parts card=3 {line} fixed={fixed} held_without_the_pool={} gap=-9",
                fixed - 9
            )
        );
        assert!(parts.line(0, fixed + 4).ends_with(" gap=4"));
    }

    /// **A vision tower is a part of its own card's line and of no other's**, in the fixed sum with the rest: noted by its
    /// load over the parts the plan kept, which stand as they were.
    ///
    /// **Mutation.** Leave the tower out of the fixed sum: a start with `--mmproj` prints its bytes as the gap, and this
    /// fails.
    #[test]
    fn a_loaded_tower_is_a_part_of_its_own_card() {
        // (cards no other test of this process notes)
        let (card, beside, unnoted) = (9_142_001, 9_142_002, 9_142_003);
        let planned = MemoryParts {
            weights: 10_000,
            pass_scratch: 500,
            p: 4 * GIB,
            ..MemoryParts::default()
        };
        note_memory_parts(card, planned);
        note_memory_parts(beside, planned);
        note_tower_part(card, 1_900);
        note_tower_part(unnoted, 1_900);
        assert_eq!(
            memory_parts_on(card),
            Some(MemoryParts {
                tower: 1_900,
                ..planned
            })
        );
        assert_eq!(memory_parts_on(beside), Some(planned));
        assert_eq!(memory_parts_on(unnoted), None);
        let noted = memory_parts_on(card).expect("noted above");
        assert_eq!(noted.fixed(), 12_400);
        let line = noted.line(card, 12_400);
        assert!(line.contains(" tower=1900 "), "{line}");
        assert!(line.ends_with(" gap=0"), "{line}");
        // what a tower's own ledger holds is one figure a device, the last read
        note_tower_held(card, 1_800);
        note_tower_held(card, 1_900);
        assert_eq!((tower_held_on(card), tower_held_on(beside)), (1_900, 0));
    }

    #[test]
    fn the_host_held_bytes_are_a_named_part_of_the_ram_line() {
        let ceiling = MemoryCeiling::ram(Some(MemoryAsk::Bytes(20 * GIB)));
        let host = HostSplit {
            available: 40 * GIB,
            total: 64 * GIB,
            ceiling: 20 * GIB,
            weights: 0,
            swap: 8 * GIB,
            prefix_cache: 0,
            snapshots: 0,
            drafter: 0,
            host_held: 6 * GIB,
            other: 0,
            device: 0,
        };
        assert_eq!(host.held(), 14 * GIB);
        assert!(host.to_string().contains(&format!("host_held={}", 6 * GIB)));
        assert!(host.admit(ceiling).is_ok());
        let over = HostSplit {
            host_held: 13 * GIB,
            ..host
        }
        .admit(ceiling)
        .expect_err("the store passes the ceiling beside the swap store");
        assert!(over.contains("the swap store (--swap-ram)"), "{over}");
        assert!(over.contains("host held"), "{over}");
    }

    /// **Every host part is held to the RAM ceiling, and the refusal names the part that passes
    /// it**.
    #[test]
    fn the_ram_ceiling_holds_every_host_part_and_names_the_part() {
        let ceiling = MemoryCeiling::ram(Some(MemoryAsk::Bytes(20 * GIB)));
        let host = HostSplit {
            available: 40 * GIB,
            total: 64 * GIB,
            ceiling: 20 * GIB,
            weights: 6 * GIB,
            swap: 8 * GIB,
            prefix_cache: 4 * GIB,
            snapshots: 2 * GIB,
            drafter: 0,
            host_held: 0,
            other: 0,
            device: 0,
        };
        assert!(host.admit(ceiling).is_ok());
        assert!(host.to_string().contains("under_ceiling=0"));
        let over = HostSplit {
            drafter: GIB,
            host_held: 0,
            ..host
        }
        .admit(ceiling)
        .expect_err("a gibibyte over");
        assert!(
            over.starts_with("--ram: the snapshot store (--prefix-snapshot-ram) "),
            "{over}"
        );
        assert!(over.contains(&format!("{GIB} over")), "{over}");
        let weights = HostSplit {
            weights: 21 * GIB,
            ..host
        }
        .admit(ceiling)
        .expect_err("the weights");
        assert!(
            weights.starts_with("--ram: the weights in host memory "),
            "{weights}"
        );
    }

    /// **The RAM ceiling is 90 % of what the host had available at the start, and the tiers the other models placed come
    /// off it, never the host's fall** (the owner's three tiers of 2026-11-21: --ram is over the tiers alone, and the fall
    /// holds the process's own memory too); the room is never more than what is available now; a plan's own note is
    /// replaced when it is asked again; a written share on a host whose available memory is unread is refused, the default
    /// there is no ceiling (`unread`), and a written size still holds.
    ///
    /// **Mutation (by reading).** Read the room off the host's fall again: the 10 GiB fall leaves 44 GiB and the second
    /// assertion fails.
    #[test]
    fn the_ram_ceiling_holds_the_tiers_placed() {
        let state = RamState::new(MemoryCeiling::ram(None), Some(60 * GIB), Some(128 * GIB))
            .expect("a ceiling");
        assert_eq!(state.bytes(), Some(54 * GIB));
        assert_eq!(state.room(60 * GIB), 54 * GIB);
        // the host's fall is no charge: 30 GiB fallen since leaves the whole ceiling, held to what is available now
        assert_eq!(state.room(50 * GIB), 50 * GIB);
        // another model's 5 GiB of tiers come off it, its plan asked again counted once, this model's own forgotten
        note_ram_tiers("other", 0, 5 * GIB);
        note_ram_tiers("other", 0, 5 * GIB);
        assert_eq!(state.room(60 * GIB), 49 * GIB);
        note_ram_tiers("this", 0, 3 * GIB);
        forget_ram_tiers("this", 0);
        assert_eq!(state.room(60 * GIB), 49 * GIB);
        forget_ram_tiers("other", 0);
        assert_eq!(
            state.describe(),
            format!(
                "{} (90% of {} available of {})",
                54 * GIB,
                60 * GIB,
                128 * GIB
            )
        );
        let unread = RamState::new(MemoryCeiling::ram(None), None, None).expect("no ceiling");
        assert_eq!(
            (unread.bytes(), unread.describe().as_str()),
            (None, "unread")
        );
        assert_eq!(unread.room(7), 7);
        let refused = RamState::new(MemoryCeiling::ram(Some(MemoryAsk::Percent(50))), None, None)
            .expect_err("a share of nothing");
        assert!(refused.starts_with("--ram 50%"), "{refused}");
        let size = RamState::new(
            MemoryCeiling::ram(Some(MemoryAsk::Bytes(8 * GIB))),
            None,
            None,
        )
        .expect("a size");
        assert_eq!(size.room(20 * GIB), 8 * GIB);
        assert!(
            RamState::new(
                MemoryCeiling::ram(Some(MemoryAsk::Bytes(200 * GIB))),
                Some(60 * GIB),
                Some(128 * GIB)
            )
            .is_err()
        );
    }

    /// **A unified device's two ceilings are cut from one memory** (owner rule of 2026-11-12): a
    /// device whose memory is the host's (one tier, more than half the host) is unified, a discrete
    /// card is not; on a unified device the host split counts the device's holdings, so device and
    /// host parts together stay under the host's ceiling, and a split that grants both in full is
    /// refused naming the device's part.
    /// **A load's peak is its worst instant against the device's whole room, never a charge** (the coordinator's
    /// ruling of 2026-11-19): the GB10's 27B holds, though its stage is larger than the memory past the ceiling; two
    /// models loaded one after another need the larger instant, not the sum; a drafter's image stands through the
    /// seal and its attach is its own instant; a discrete card's stage is held to host memory; and a load the room
    /// cannot hold is refused by name.
    ///
    /// **Mutation.** Hold the stage to the memory past the ceiling, sum the stages of two loads, or drop the attach's
    /// instant: an assertion fails.
    #[test]
    fn a_loads_peak_is_its_worst_instant_against_the_whole_room() {
        const GIB: u64 = 1 << 30;
        // the GB10: 120 GiB available at the start, the ceiling at 90 %, so 12 GiB past it; a 19 GiB stage
        let room = 119 * GIB;
        let gb10 = LoadPeak {
            stage: 19 * GIB,
            steady: 20 * GIB,
            drafter_attach: 0,
            backed: 0,
            room,
        };
        assert_eq!(gb10.at_seal(), 39 * GIB);
        assert_eq!(
            gb10.over(),
            0,
            "a stage past the ceiling's margin was refused"
        );
        assert_eq!(gb10.refusal("card", "big"), None);
        assert_eq!(
            gb10.line("card", "big", Some(11 * GIB)),
            format!(
                "tenta load_peak=card model=big instant=seal stage={} drafter=0 backed=0 steady={} room={room} \
                 past_ceiling={} load_peak_charged=0",
                19 * GIB,
                20 * GIB,
                11 * GIB
            )
        );
        // two models one after another: each instant alone, the second beside the first's steady part
        let walk = |order: [(u64, u64); 2], room: u64| {
            let mut backed = 0;
            let mut worst = 0;
            for (stage, steady) in order {
                let load = LoadPeak {
                    stage,
                    steady,
                    drafter_attach: 0,
                    backed,
                    room,
                };
                worst = worst.max(load.at_seal());
                backed += steady;
            }
            worst
        };
        let (big, small) = ((19 * GIB, 20 * GIB), (GIB, 2 * GIB));
        assert_eq!(walk([big, small], room), 39 * GIB, "the largest first");
        assert_eq!(
            walk([small, big], room),
            41 * GIB,
            "the largest last stands beside the first"
        );
        assert!(
            walk([small, big], room) < 20 * GIB + 2 * GIB + 19 * GIB + GIB,
            "the stages were summed"
        );
        // a drafter: its image is backed when the target loads, and its attach is an instant of its own
        let drafted = LoadPeak {
            stage: 19 * GIB,
            steady: 20 * GIB,
            drafter_attach: 3 * GIB,
            backed: 2 * GIB,
            room,
        };
        assert_eq!(drafted.at_seal(), 41 * GIB);
        assert_eq!(drafted.at_attach(), 25 * GIB);
        assert_eq!(drafted.worst(), ("seal", 22 * GIB, 19 * GIB));
        let attach_most = LoadPeak {
            stage: 0,
            drafter_attach: 3 * GIB,
            room: 24 * GIB,
            ..drafted
        };
        assert_eq!(attach_most.worst(), ("attach", 22 * GIB, 3 * GIB));
        assert_eq!(attach_most.over(), GIB);
        // **a small target with a large drafter**: the stage is smaller than the drafter's card part, so the attach is
        // the worst instant and its line names the drafter's term (the 0.8B beside DFlash 2's 2.70 GB on a unified card)
        let small_target = LoadPeak {
            stage: GIB / 2,
            steady: GIB,
            drafter_attach: 2_698_140_960,
            backed: GIB / 4,
            room: 3 * GIB,
        };
        assert_eq!(small_target.at_seal(), GIB + GIB / 2 + GIB / 4);
        assert_eq!(small_target.at_attach(), GIB + GIB / 4 + 2_698_140_960);
        assert_eq!(small_target.worst().0, "attach");
        assert_eq!(
            small_target.over(),
            GIB + GIB / 4 + 2_698_140_960 - 3 * GIB,
            "the attach's whole card part was not held to the room"
        );
        assert_eq!(
            small_target.line("card", "small", None),
            format!(
                "tenta load_peak=card model=small instant=attach stage={} drafter=2698140960 backed={} steady={} \
                 room={} past_ceiling=none load_peak_charged=0",
                GIB / 2,
                GIB / 4,
                GIB,
                3 * GIB
            )
        );
        assert!(
            small_target
                .refusal("card", "small")
                .is_some_and(|text| text.contains("at its attach")),
        );
        // the room cannot hold it: refused by name, with every figure
        let short = LoadPeak {
            room: 30 * GIB,
            ..gb10
        };
        assert_eq!(short.over(), 9 * GIB);
        assert_eq!(
            short.refusal("card", "big"),
            Some(format!(
                "model `big`: its load holds {} B at its seal beside {} B already held; the device has {} B; over by \
                 {} B",
                19 * GIB,
                20 * GIB,
                30 * GIB,
                9 * GIB
            ))
        );
        // a discrete card's stage is host memory's: named, never refused by the caller
        let host = LoadPeak {
            stage: 19 * GIB,
            steady: 0,
            drafter_attach: 0,
            backed: 0,
            room: 16 * GIB,
        };
        assert!(
            host.host_warning("host-or-card", "big")
                .is_some_and(|text| text.starts_with("tenta load_peak=host-or-card ")
                    && text.ends_with(" holds_if=the-stage-is-in-host-memory")),
        );
        assert_eq!(
            host.host_warning("host", "big"),
            Some(format!(
                "tenta load_peak=host model=big warning=stage-past-available-memory over={} refused=no \
                 reason=host-memory-is-pageable",
                3 * GIB
            ))
        );
        assert_eq!(
            LoadPeak {
                room: 32 * GIB,
                ..host
            }
            .host_warning("host", "big"),
            None
        );
    }

    #[test]
    fn a_unified_device_counts_its_holdings_against_the_one_ceiling() {
        assert!(is_unified(true, 128 * GIB, Some(121 * GIB)));
        assert!(is_unified(true, 96 * GIB, Some(128 * GIB)));
        assert!(is_unified(true, 24 * GIB, None));
        assert!(!is_unified(true, 32 * GIB, Some(128 * GIB)));
        assert!(!is_unified(false, 128 * GIB, Some(121 * GIB)));
        // an RTX 4090 (24 GiB) beside a 28 GB host is more than half of it, so the size alone calls it unified; its
        // architecture says discrete, and then it is not (its holdings were charged to --ram and the pool cut to 750 MB)
        assert!(is_unified(true, 24 * GIB, Some(28 * GIB)));
        assert!(!device_is_unified(true, true, 24 * GIB, Some(28 * GIB)));
        assert!(device_is_unified(false, true, 24 * GIB, Some(28 * GIB)));
        let ceiling = MemoryCeiling::ram(None);
        let state = RamState::new(ceiling, Some(100 * GIB), Some(128 * GIB)).expect("a ceiling");
        let bytes = state.bytes().expect("bytes");
        assert_eq!(bytes, 90 * GIB);
        // the device took 80 GiB of the one memory: the host stores have 10 left
        let host = HostSplit {
            available: 100 * GIB,
            total: 128 * GIB,
            ceiling: bytes,
            weights: 0,
            swap: 6 * GIB,
            prefix_cache: 2 * GIB,
            snapshots: 2 * GIB,
            drafter: 0,
            host_held: 0,
            other: 0,
            device: 80 * GIB,
        };
        assert!(host.admit(ceiling).is_ok());
        // granted twice (the device 90 % and the stores beside it) is refused by name
        let twice = HostSplit {
            device: bytes,
            ..host
        };
        let refused = twice.admit(ceiling).expect_err("twice the one memory");
        assert!(refused.contains("the swap store"), "{refused}");
        let alone = HostSplit {
            device: 91 * GIB,
            swap: 0,
            prefix_cache: 0,
            snapshots: 0,
            ..host
        };
        assert!(
            alone
                .admit(ceiling)
                .expect_err("the device alone")
                .starts_with("--ram: the device's holdings on the same memory")
        );
    }

    /// **Seat state cut at acquire is charged under the ceiling** (the Mac audit of 2026-11-12): an
    /// Apple hybrid 27B's seat (about 77.6 MiB of recurrent state and conv window) times its 127
    /// counted seats past the load's is 9.7 GiB the load never showed, and a card whose load held all
    /// but 5 GiB of the ceiling is refused with it; a backend whose seats come from a pool the load
    /// holds (AMD) measures nothing and is charged nothing more; noise between the two readings is
    /// never more than the seat the backend answers.
    #[test]
    fn seat_state_cut_at_acquire_is_charged_under_the_ceiling() {
        const MIB: u64 = 1024 * 1024;
        let seat = 77 * MIB + 600 * 1024;
        let (a_seat, all) = seat_state_charge(seat, seat, 0, 128);
        assert_eq!((a_seat, all), (seat, seat * 127));
        assert!(all > 9 * GIB);
        let ceiling = MemoryCeiling::device(None);
        let (bytes, available, total) = (100 * GIB, 110 * GIB, 128 * GIB);
        let held_at_load = 95 * GIB;
        assert!(
            admit_held(
                "serve",
                ceiling,
                (0, held_at_load),
                (bytes, available, total)
            )
            .is_ok()
        );
        let refused = admit_held(
            "serve",
            ceiling,
            (0, held_at_load + all),
            (bytes, available, total),
        )
        .expect_err("the seats' state passes it");
        assert!(refused.contains("over its ceiling"), "{refused}");
        // AMD: the seat's page comes from the pool the load holds; nothing measured, nothing more
        assert_eq!(seat_state_charge(9 * MIB, 0, 0, 128), (0, 0));
        // another process took 400 MiB between the readings: the backend's answer bounds it
        assert_eq!(seat_state_charge(seat, 400 * MIB, 0, 2), (seat, seat));
        // a backend that answers nothing is charged what was measured
        assert_eq!(seat_state_charge(0, 3 * MIB, 0, 3), (3 * MIB, 6 * MIB));
    }

    /// **The seat probe measures the second seat** (the Mac session's M5 Max, 2026-11-13, 27B Q4_K_M
    /// and DSpine on a8330d268): the Apple GPU's hybrid engine hands its first seat the resident state
    /// set it allocated at the cut, so a one-seat probe saw nothing fall, and every later seat takes
    /// 81,395,712 bytes of its own, 10.3 GB at 128 slots past a 94.3 GB ceiling. **Mutation caught:**
    /// the first seat's fall taken where a second was given, or the backend's answer not bounding it.
    #[test]
    fn the_seat_probe_measures_the_second_seat() {
        let seat = 81_395_712;
        let held = 85_606_181_888;
        // the first seat took the resident set: nothing fell; the second took its own
        let measured = seat_fall(held, held, Some(held + seat));
        assert_eq!(measured, seat);
        assert_eq!(
            seat_fall(held, held, None),
            0,
            "one seat alone measured nothing"
        );
        let (a_seat, charged) = seat_state_charge(seat, measured, 0, 128);
        assert_eq!((a_seat, charged), (seat, 10_337_255_424));
        // the start is then held to its ceiling with the seats' state
        let ceiling = MemoryCeiling::device(None);
        let (bytes, available, total) = (94_286_064_844, 104_762_294_272, 115_448_725_504);
        assert!(admit_held("serve", ceiling, (0, held), (bytes, available, total)).is_ok());
        assert!(
            admit_held(
                "serve",
                ceiling,
                (0, held + charged),
                (bytes, available, total)
            )
            .is_err()
        );
        // AMD: both seats come from the pool the load holds
        assert_eq!(seat_fall(held, held, Some(held)), 0);
        // another process moving the reading between the seats: the backend's answer bounds it
        let (bounded, _) =
            seat_state_charge(seat, seat_fall(held, held, Some(held + 3 * seat)), 0, 2);
        assert_eq!(bounded, seat);
    }

    /// **Seat state the working set already prices is not charged again** (agreed with the Mac
    /// session, 2026-11-13): the Apple GPU prices its 81.4 MB seat state as a slope of its working-set
    /// answer (the start line's `seat_working_set`) and still allocates it at `acquire_seat`, so the
    /// probe's measure past that slope is what is charged: nothing for a backend that prices the
    /// slope, the whole measure for one that does not. **Mutation caught:** the slope left out, or
    /// subtracted from the count rather than a seat.
    #[test]
    fn seat_state_the_working_set_prices_is_not_charged_again() {
        let seat = 81_395_712;
        assert_eq!(seat_state_charge(seat, seat, seat, 128), (0, 0));
        assert_eq!(seat_state_charge(seat, seat, 0, 128), (seat, 127 * seat));
        // a slope that prices part of it leaves the rest a seat
        assert_eq!(
            seat_state_charge(seat, seat, 65_536, 128),
            (seat - 65_536, 127 * (seat - 65_536))
        );
        // a slope past the measure charges nothing, never less than nothing
        assert_eq!(seat_state_charge(seat, seat, 2 * seat, 3), (0, 0));
    }

    /// **The GB10's start, which the RAM line refused for 5.3 MB, starts** (the Spark session's figures
    /// of 2026-11-12, 27B Q4_K_M and DFlash 2 at the defaults): on a unified device the host holdings
    /// are placed first and the pool is cut to the one budget less them, so the device's split and the
    /// host's together fit the RAM ceiling where the pool cut to the device ceiling alone passed it.
    #[test]
    fn a_unified_device_cuts_its_pool_beside_the_host_holdings() {
        let device_ceiling = 110_842_804_224;
        let ram_ceiling = 112_951_904_256;
        let budget = device_ceiling.min(ram_ceiling);
        let (weights, working_set, drafter, other) =
            (18_994_073_600, 13_726_273_536, 5_589_594_400, 1_245_184);
        let device_parts = weights + working_set + drafter + other;
        let (host_drafter, host_other) = (254_279_680, 1_860_730_880);
        let host_parts = host_drafter + host_other;
        // before: the pool the device ceiling alone left, and the RAM line refused it
        let pool_alone = 72_531_050_496_u64;
        let host = |device: u64| HostSplit {
            available: 125_502_115_840,
            total: 130_663_231_488,
            ceiling: ram_ceiling,
            weights: 0,
            swap: 0,
            prefix_cache: 0,
            snapshots: 0,
            drafter: host_drafter,
            host_held: 0,
            other: host_other,
            device,
        };
        let ram = MemoryCeiling::ram(None);
        let refused = host(device_parts + pool_alone)
            .admit(ram)
            .expect_err("the start the GB10 refused");
        assert!(refused.contains("5343520 over"), "{refused}");
        // now: the pool gives up the host holdings
        let cap = unified_pool_cap(budget, device_parts, host_parts);
        assert_eq!(cap, pool_alone - (host_parts - 567_008));
        assert!(host(device_parts + cap).admit(ram).is_ok());
        assert!(device_parts + cap + host_parts <= budget);
    }

    /// **On one memory the process's own host memory comes off the one budget, on a discrete card nothing** (the owner,
    /// 2026-12-06; the GB10's 31B Gemma 4 default start, whose plan read `other_raw=279941120` and charged nothing, then
    /// left the host 9.4 GiB): a one-memory device is charged the remainder as [`charged_other`] charges it, whole granules
    /// where it is the process's own figure and the machine's fall as read; a discrete card is charged nothing whatever the
    /// remainder; and `P`, the one budget's cap, shrinks by exactly the charge.
    ///
    /// **Mutations caught:** charge a discrete card; charge the raw figure where it is the process's own.
    #[test]
    fn one_memory_charges_the_process_and_a_discrete_card_does_not() {
        const RAW: u64 = 279_941_120;
        assert_eq!(one_memory_process_charge(true, RAW, true), 320 << 20);
        assert_eq!(one_memory_process_charge(true, RAW, false), RAW);
        assert_eq!(one_memory_process_charge(false, RAW, true), 0);
        assert_eq!(one_memory_process_charge(false, RAW, false), 0);
        assert_eq!(one_memory_process_charge(true, 0, true), 0);
        // the 31B's budget and device parts, its host parts beside them: `P` is cut by the charge, byte for byte
        let (budget, device_parts, host_parts) =
            (113_335_820_697_u64, 19_706_503_168, 1_224_780_288);
        let uncharged = unified_pool_cap(budget, device_parts, host_parts);
        let charge = one_memory_process_charge(true, RAW, true);
        assert_eq!(
            uncharged - unified_pool_cap(budget, device_parts, host_parts + charge),
            charge
        );
    }

    /// **The kernel's charge for what a one-memory device maps, and the pool beside its own charge** (the coordinator's
    /// ruling of 2026-12-06, `backend::MAPPED_HOST_COST_BY_TARGET`): the charge is `⌈mapped·rate/4096⌉`, nothing on a
    /// discrete card or at a zero rate; `P` is the largest pool with `P + ⌈P·rate/4096⌉ ≤ room` at every room tried
    /// (exact pages, one byte past a page, the 31B's room, zero, the largest `u64`), and the room itself at a zero rate.
    ///
    /// **Mutations caught:** round the charge down (a 4,096-byte page at 75 charges 75, one byte more 76: the second
    /// fails); solve `P = room − charge(room)` (not the largest); charge a discrete card.
    #[test]
    fn the_mapped_charge_and_the_pool_beside_it_are_exact() {
        assert_eq!(mapped_host_charge(true, 75, 4096), 75);
        assert_eq!(mapped_host_charge(true, 75, 4097), 76);
        assert_eq!(mapped_host_charge(true, 75, 0), 0);
        assert_eq!(mapped_host_charge(true, 0, 1 << 40), 0);
        assert_eq!(mapped_host_charge(false, 75, 1 << 40), 0);
        assert_eq!(
            mapped_host_charge(true, 75, u64::MAX),
            u64::MAX / 4096 * 75 + 75
        );
        for room in [0, 1, 4096, 4171, 4172, 91_731_223_537, 1 << 40, u64::MAX] {
            let p = pool_beside_its_mapped_charge(room, 75);
            assert!(
                u128::from(p) + u128::from(mapped_host_charge(true, 75, p)) <= u128::from(room),
                "P {p} and its charge pass the room {room}"
            );
            assert!(
                u128::from(p) + 1 + u128::from(mapped_host_charge(true, 75, p + 1))
                    > u128::from(room),
                "P {p} is not the largest the room {room} holds"
            );
            assert_eq!(pool_beside_its_mapped_charge(room, 0), room);
        }
        assert_eq!(
            cap_beside_the_mapped_charge(1 << 40, false, 75, 1 << 40),
            1 << 40
        );
        assert_eq!(
            cap_beside_the_mapped_charge(1 << 40, true, 0, 1 << 40),
            1 << 40
        );
    }

    /// **The 31B Gemma 4's default start on the GB10, charged for what its card maps** (the coordinator's ruling of
    /// 2026-12-06; the start of `evidence/TF-P02-104/raw/gb10-one-memory-charge-20261206/31b-default-meminfo/`, its plan
    /// `vram_ceiling=113381314560`, `p=92114486784`, the process charged 335,544,320, `weights_kept=17645174784`,
    /// `working_set=2060279808` and 1 MiB held, so 1,560,324,608 of host parts beside them; its warm-up read
    /// `over_ceiling=528078336` with `held_nonpool=19711655936` and `host_only=2083250176`): at sm_121a's 75 bytes a 4 KiB
    /// page the charge beside `P` is 383,263,247, `P` 90,081,776,937 (2,032,709,847 less), the whole charge 2,032,709,847,
    /// and the budget closes to the byte; the warm-up's sum of the holding beside the pool, `P` and the larger of the
    /// measured host-only part (at the old, larger `P`) and the two charges stands 1,219,627,520 under the ceiling.
    ///
    /// **Mutations caught:** charge nothing for `P` itself (P is 91,731,223,537); count the measured host-only part and
    /// the charges both in the warm-up (over by 863,622,656); charge a discrete card.
    #[test]
    fn the_31b_default_start_is_charged_for_what_its_card_maps() {
        const BUDGET: u64 = 113_381_314_560;
        const OLD_P: u64 = 92_114_486_784;
        const PROCESS: u64 = 335_544_320;
        const DEVICE_PARTS: u64 = 17_645_174_784 + 2_060_279_808 + 1_048_576;
        const HOST_PARTS: u64 = BUDGET - OLD_P - DEVICE_PARTS;
        const SM121A: u64 = 75;
        assert_eq!(HOST_PARTS, 1_560_324_608);
        let cap = unified_pool_cap(BUDGET, DEVICE_PARTS, HOST_PARTS);
        assert_eq!(cap, OLD_P, "the uncharged plan is the start's");
        let beside = DEVICE_PARTS + HOST_PARTS - PROCESS;
        assert_eq!(mapped_host_charge(true, SM121A, beside), 383_263_247);
        let p = cap_beside_the_mapped_charge(cap, true, SM121A, beside);
        assert_eq!(p, 90_081_776_937);
        let charge = mapped_host_charge(true, SM121A, beside + p);
        assert_eq!(charge, 2_032_709_847);
        assert_eq!(
            DEVICE_PARTS + HOST_PARTS + p + charge,
            BUDGET,
            "the budget closes"
        );
        // a discrete card keeps the uncharged cap
        assert_eq!(
            cap_beside_the_mapped_charge(cap, false, SM121A, beside),
            OLD_P
        );
        // the warm-up: the start read 528,078,336 over; charged, it is under
        let (held_nonpool, host_only) = (19_711_655_936_u64, 2_083_250_176_u64);
        assert_eq!(
            warm_up_over_ceiling(BUDGET, held_nonpool + OLD_P, Some((host_only, PROCESS))),
            528_078_336
        );
        assert_eq!(
            warm_up_over_ceiling(
                BUDGET,
                held_nonpool + p,
                Some((host_only, PROCESS + charge))
            ),
            0
        );
        assert_eq!(
            BUDGET - (held_nonpool + p + PROCESS + charge),
            1_219_627_520,
            "the charged holding's room under the ceiling"
        );
        // and a discrete card counts no host part
        assert_eq!(warm_up_over_ceiling(BUDGET, held_nonpool + OLD_P, None), 0);
    }

    /// **A unified device's context and what it holds since the start are counted once** (the GB10 at
    /// `--vram 85%` on main once NVIDIA's working set priced its runtime overhead, 2026-11-13: the
    /// pool fell from 68.3 to 58.5 GB and the card ended 9.25 GB under its ceiling). The probe's
    /// overhead is charged only past what the backend prices (sm_121a prices 1 GiB, sm_86 593 MiB,
    /// sm_89 nothing yet, so it stays covered), and the host's fall in available memory, which on a
    /// unified device shows the device's holdings too, counts only the host's own part; the pool then
    /// gets back both counts, and device and host parts together stay under the one budget.
    /// **Mutation caught:** the probe charged whole beside a priced working set, or the host's fall
    /// counted whole beside the device's holdings.
    #[test]
    fn a_unified_device_counts_its_context_and_its_holdings_once() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        // the GB10's probe saw 1,068,605,440 bytes past its allocations (the context)
        let probed = 1_068_605_440;
        assert_eq!(unpriced_overhead(probed, GIB), 0);
        assert_eq!(unpriced_overhead(probed, 593 * MIB), probed - 593 * MIB);
        assert_eq!(unpriced_overhead(probed, 0), probed);
        // the first reading leaves the whole ceiling where the working set prices the context
        let (started, ceiling, headroom) = (125_502_115_840, 110_842_804_224, 1_073_741_824);
        assert_eq!(
            free_under_holding(
                ceiling,
                headroom,
                (started, started),
                unpriced_overhead(probed, GIB)
            ),
            ceiling + headroom
        );
        assert_eq!(
            free_under_holding(ceiling, headroom, (started, started), probed),
            ceiling + headroom - probed
        );
        // what the device holds since its first reading (the Spark start line's `other`) shows in
        // the host's fall too
        let device_held = held_since(started, started - 1_245_184, 0);
        let host_own = 254_279_680;
        assert_eq!(
            host_held_beside(device_held + host_own, device_held),
            host_own
        );
        assert_eq!(host_held_beside(host_own, host_own + 1), 0);
        assert_eq!(host_held_beside(host_own, 0), host_own, "a discrete card");
        // **the remainder from the process's own figure** (design B): the GB10 at its first report with DFlash 2,
        // VmRSS 2,409 MiB less the 2,117.5 MiB image, whatever the machine's fall read in that second (it read
        // 0.3 to 1.0 GB across starts of one binary); unread, the machine's figure stands
        let (rss, image) = (2_409_u64 << 20, 2_220_364_800_u64);
        for fall in [327_150_592_u64, 1_018_403_840, 595_921_920] {
            assert_eq!(other_of_the_process(Some(rss), 0, image, fall), rss - image);
            assert_eq!(other_of_the_process(None, 0, image, fall), fall);
        }
        assert_eq!(other_of_the_process(Some(image - 1), 0, image, 7), 0);
        // **charged in whole granules where it is the process's figure**: the GB10's five starts with DFlash 2
        // (254.2 to 258.7 MB) and its start with no drafter (204.64 MB) all read 256 MiB, Bielik's three 128 MiB;
        // the machine's fall is charged as read; never less than the remainder, and a whole granule stays itself
        for remainder in [
            257_047_552_u64,
            255_800_000,
            254_200_000,
            258_700_000,
            204_640_000,
        ] {
            assert_eq!(charged_other(remainder, true), 256 << 20);
            assert_eq!(charged_other(remainder, false), remainder);
        }
        for remainder in [104_600_000_u64, 114_800_000, 112_700_000] {
            assert_eq!(charged_other(remainder, true), 128 << 20);
        }
        assert_eq!(charged_other(0, true), 0);
        assert_eq!(charged_other(OTHER_GRANULE, true), OTHER_GRANULE);
        assert_eq!(charged_other(OTHER_GRANULE + 1, true), 2 * OTHER_GRANULE);
        assert_eq!(charged_other(u64::MAX, true), u64::MAX);
        // **where the device is inside the process's figure** (the Apple GPU, the M5 Max of 2026-11-20): Bielik 7B
        // with DFlash at its plan, a footprint of 1,194 MB holding 448 KB of Metal buffers and the 1,092,031,488 B
        // image leaves 159,509,504 B; after a load, 8,551 MB less the device's 8,532,918,272 B and no image leaves
        // 433,455,104 B; the 27B's DSpine walk tables, host memory its device price charges, come off with the device
        let footprint = 1_194_u64 << 20;
        assert_eq!(
            other_of_the_process(Some(footprint), 448 << 10, 1_092_031_488, 9),
            159_509_504
        );
        assert_eq!(
            other_of_the_process(Some(8_551 << 20), 8_532_918_272, 0, 9),
            433_455_104
        );
        let tables = 762_839_040_u64;
        assert_eq!(
            other_of_the_process(Some((20_000 << 20) + tables), (19_210 << 20) + tables, 0, 9),
            790 << 20
        );
        // a device larger than the figure read a moment earlier never goes below nothing
        assert_eq!(other_of_the_process(Some(5), 6, 0, 9), 0);
        // **the warm-up's check on a unified device**: 8 GiB held beside the pool once loaded, the passes take 3 GiB of
        // the device of which 2 GiB are pool blocks they mapped, so 9 GiB beside the pool; the host fell 22 GiB in all,
        // 10 GiB of it the mapped pool, so 3 GiB is the server's in host memory alone
        assert_eq!(
            unified_held_after_the_warm_up(8 * GIB, (3 * GIB, 2 * GIB), (22 * GIB, 10 * GIB)),
            (9 * GIB, 3 * GIB)
        );
        // passes that mapped more than the device fell add nothing; a host that fell less than the device shows has
        // no host-only part
        assert_eq!(
            unified_held_after_the_warm_up(8 * GIB, (GIB, 2 * GIB), (17 * GIB, 10 * GIB)),
            (8 * GIB, 0)
        );
        // **a percentage ceiling on a unified device is a share of the host's memory at the server's start**: the M5
        // Max's Bielik start, the device's first reading 95,397,789,696 B once the drafter's source and image stood
        // in the heap, the host's reading at the start 98,063,040,512 B, the device's total above both
        let (device_first, host_start, total) = (95_397_789_696, 98_063_040_512, 107_374_182_400);
        assert_eq!(
            unified_base(device_first, total, Some(host_start)),
            host_start
        );
        // never more than the device's total
        assert_eq!(
            unified_base(device_first, host_start - GIB, Some(host_start)),
            host_start - GIB
        );
        // an unread host, or one read as nothing, leaves the device's own first reading
        assert_eq!(unified_base(device_first, total, None), device_first);
        assert_eq!(unified_base(device_first, total, Some(0)), device_first);
        // the pool the one budget leaves: both counts given back, the parts still under it
        let (weights, working_set, drafter) = (18_994_073_600, 13_726_273_536, 5_589_594_400);
        let budget = ceiling;
        let host_parts = 1_860_730_880;
        let before = unified_pool_cap(
            budget,
            weights + working_set + drafter + held_since(started, started - device_held, probed),
            host_parts + device_held + host_own,
        );
        let after = unified_pool_cap(
            budget,
            weights
                + working_set
                + drafter
                + held_since(
                    started,
                    started - device_held,
                    unpriced_overhead(probed, GIB),
                ),
            host_parts + host_held_beside(device_held + host_own, device_held),
        );
        // the probe's context beside the priced working set, and the device's bytes in the host's fall
        assert_eq!(after - before, probed);
        assert!(
            weights + working_set + drafter + device_held + after + host_parts + host_own <= budget
        );
    }

    /// One GB10 start of 2026-11-13 (27B Q4_K_M and DFlash 2, `tenta serve --backend nvidia`, main
    /// 051bd6783): the budget (the stricter ceiling), the device's parts beside its pool, the host's
    /// fixed holdings (the drafter's host tables and what the host fell by past the device) and the
    /// pool the start line printed.
    struct Gb10Start {
        memory_ceiling: u64,
        ram_ceiling: u64,
        device_held: u64,
        kv_pool: u64,
        host_held: u64,
    }

    const GB10_DRAFTER_HOST: u64 = 254_279_680;
    /// The 27B's key and value bytes a position (16 attention layers, 4 key heads of 256, f16).
    const GB10_KV_A_POSITION: u64 = 65_536;
    /// Its recurrent state and convolution window a seat (48 recurrent layers, 48 value heads of
    /// 128, 16 key heads, a kernel of 4, `f32`), as the AMD seat probe answered it.
    const GB10_SEAT_STATE: u64 = 156_893_184;

    fn gb10_stores() -> [StoreShare; 3] {
        [
            ("--swap-ram", None, 8 * GIB),
            ("--prefix-cache-ram", None, 4 * GIB),
            ("--prefix-snapshot-ram", None, 4 * GIB),
        ]
    }

    /// `(cut, the staging the old rule charged, the pool the old rule cut)`.
    fn gb10_plan(start: &Gb10Start) -> (UnifiedCut, u64, u64) {
        let budget = start.memory_ceiling.min(start.ram_ceiling);
        let device_parts = start.device_held - start.kv_pool;
        // one staged image of the whole 262,144-position window and a 1,024-position chunk
        let whole = (262_144 + 1_024) * GB10_KV_A_POSITION;
        let host_fixed = GB10_DRAFTER_HOST + start.host_held;
        let old_host = 8 * GIB + 4 * GIB + 4 * GIB + host_fixed + whole;
        let old_pool = unified_pool_cap(budget, device_parts, old_host);
        let staging = |memory: u64| {
            if memory > 0 {
                staging_bound(whole, Some(memory))
            } else {
                0
            }
        };
        let cut = unified_cut(
            budget,
            device_parts,
            host_fixed,
            gb10_stores(),
            snapshot_floor(4 * GIB, GB10_SEAT_STATE),
            // the pool the device ceiling leaves uncut
            start.memory_ceiling - device_parts,
            staging,
        );
        (cut, whole, old_pool)
    }

    /// **The GB10 gets its pool back** (the Spark session's two starts on 051bd6783, 2026-11-13: the
    /// pool cut to 33.3 and 33.6 GB where about 65 GB stood, real holdings about 73 GB, MemAvailable
    /// 47-48 GB after the load). The RAM line's `other` was not the device's memory counted again: at
    /// `--vram 85%` it was exactly one staged transfer image of the whole window (263,168 positions
    /// of 65,536 bytes), and at the default that image and 3.27 GB the host fell by past the device;
    /// with the swap store, the memory tier and the snapshot store at their defaults the pool gave up
    /// 34.7 and 38.0 GB of host bounds nothing held. Now the staged image is never more than the
    /// largest image a tier keeps, and on the one budget of a unified device the optional stores
    /// yield to the pool (the snapshot store keeps its floor of 16 snapshot points), so the pool is
    /// the stricter ceiling less what is held: 65.2 and 65.5 GB. **Mutation caught:** the staging
    /// charged whole, the stores placed before the pool, the snapshot floor dropped, or the floor
    /// taken past its default.
    #[test]
    fn the_gb10_pool_is_the_one_budget_less_what_is_held() {
        let at_85 = Gb10Start {
            memory_ceiling: 106_749_919_027,
            ram_ceiling: 112_981_605_580,
            device_held: 72_067_797_280,
            kv_pool: 33_288_093_696,
            host_held: 0,
        };
        let at_default = Gb10Start {
            memory_ceiling: 110_365_584_998,
            ram_ceiling: 113_576_623_718,
            device_held: 72_400_195_872,
            kv_pool: 33_620_492_288,
            host_held: 3_274_473_472,
        };
        // the RAM lines' `other`: the staged image, and at the default what the host fell by beside it
        let (_, whole, _) = gb10_plan(&at_85);
        assert_eq!(whole, 17_246_978_048, "the 85 % line's other");
        assert_eq!(
            whole + at_default.host_held,
            20_521_451_520,
            "the default line's other"
        );
        // the old rule cut both pools to what the lines printed: within one 1 MiB block at 85 %,
        // and within 10 MB at the default, whose RAM line read the host's memory after the cut did
        for (start, within) in [(&at_85, 1 << 20), (&at_default, 10_000_000)] {
            let (_, _, old_pool) = gb10_plan(start);
            assert!(old_pool.abs_diff(start.kv_pool) < within, "{old_pool}");
        }
        // the staged image is bounded by the 4 GiB memory tier
        assert_eq!(staging_bound(whole, Some(4 * GIB)), 4 * GIB);
        assert_eq!(
            staging_bound(whole, None),
            whole,
            "a remote tier takes any image"
        );
        assert_eq!(staging_bound(GIB, Some(4 * GIB)), GIB);
        // the snapshot floor: 16 points of a seat's state, at least 2 GiB, at most the default
        let floor = snapshot_floor(4 * GIB, GB10_SEAT_STATE);
        assert_eq!(floor, 2_510_290_944);
        assert_eq!(snapshot_floor(4 * GIB, 1 << 20), 2 * GIB);
        assert_eq!(snapshot_floor(GIB, GB10_SEAT_STATE), GIB);
        // now: the pool takes what is held beside it leaves; the swap store and the memory tier
        // (with it the staging) yield, the snapshot store keeps its floor
        let (cut, ..) = gb10_plan(&at_85);
        assert_eq!(cut.stores, [0, 0, floor]);
        assert_eq!(cut.staging, 0);
        assert_eq!(cut.pool_cap, 65_205_644_819);
        let (cut, ..) = gb10_plan(&at_default);
        assert_eq!(cut.stores, [0, 0, floor]);
        assert_eq!(cut.pool_cap, 65_546_837_318);
        // every part of the one budget together stays under it
        for start in [&at_85, &at_default] {
            let (cut, ..) = gb10_plan(start);
            let budget = start.memory_ceiling.min(start.ram_ceiling);
            let device_parts = start.device_held - start.kv_pool;
            assert_eq!(
                device_parts
                    + cut.pool_cap
                    + GB10_DRAFTER_HOST
                    + start.host_held
                    + cut.stores.iter().sum::<u64>()
                    + cut.staging,
                budget
            );
        }
        // the RAM line names the yield
        let yielded = StoreYield([
            Some((8 * GIB, 0)),
            Some((4 * GIB, 0)),
            Some((4 * GIB, floor)),
        ]);
        assert_eq!(
            yielded.to_string(),
            "stores_yielded=swap:8589934592->0,prefix_cache:4294967296->0,\
             snapshots:4294967296->2510290944"
        );
        assert_eq!(
            StoreYield([None, Some((GIB, GIB)), None]).to_string(),
            "stores_yielded=none"
        );
    }

    /// **What the pool leaves is shared, and what the operator wrote is kept**: a pool that leaves
    /// room keeps the defaults whole, one that leaves part of it cuts the yielding defaults in
    /// proportion, and a written share is placed first whatever the pool takes. **Mutation caught:**
    /// the cut taken from the written shares, or the staging charged at the default memory tier
    /// after it yielded.
    #[test]
    fn a_unified_pool_leaves_the_stores_their_share() {
        let staging = |memory: u64| memory.min(3 * GIB);
        // a pool of 10 GiB in a budget of 40 GiB beside 5 GiB of the device's: 25 GiB stand
        // beside 2 + 3 (the floor and the staging) placed first, and the 16 GiB of defaults fit
        let kept = unified_cut(
            40 * GIB,
            5 * GIB,
            0,
            gb10_stores(),
            2 * GIB,
            10 * GIB,
            staging,
        );
        assert_eq!(kept.stores, [8 * GIB, 4 * GIB, 4 * GIB]);
        assert_eq!(kept.staging, 3 * GIB);
        assert_eq!(kept.pool_cap, 40 * GIB - 5 * GIB - 16 * GIB - 3 * GIB);
        // a pool that leaves 7 GiB: the 14 GiB that yield (8 + 4 + the snapshots' 2 past the
        // floor) get half each, and the staging is charged at the 2 GiB memory tier that results
        let half = unified_cut(
            40 * GIB,
            5 * GIB,
            0,
            gb10_stores(),
            2 * GIB,
            23 * GIB,
            staging,
        );
        assert_eq!(half.stores, [4 * GIB, 2 * GIB, 3 * GIB]);
        assert_eq!(half.staging, 2 * GIB);
        assert_eq!(half.pool_cap, 40 * GIB - 5 * GIB - 9 * GIB - 2 * GIB);
        // a written swap is kept whatever the pool takes
        let mut written = gb10_stores();
        written[0].1 = Some(6 * GIB);
        let taken = unified_cut(40 * GIB, 5 * GIB, 0, written, 2 * GIB, 40 * GIB, staging);
        assert_eq!(taken.stores, [6 * GIB, 0, 2 * GIB]);
        assert_eq!(taken.staging, 0);
        assert_eq!(taken.pool_cap, 40 * GIB - 5 * GIB - 8 * GIB);
    }

    /// **The Mac's swap store yields to the pool too** (the Mac session's M5 Max, 2026-11-13, 27B
    /// Q4_K_M and DSpine on a8330d268, the prefix cache off): its RAM line held the default 8 GiB swap
    /// store beside a 63.6 GB pool under one 94.3 GB budget; with the prefix cache off it keeps no
    /// snapshot store and stages nothing, so the swap store yields whole and the pool takes the budget
    /// less the device's other parts and the 88.8 MB the host fell by. **Mutation caught:** the swap
    /// store placed before the pool.
    #[test]
    fn the_macs_swap_store_yields_to_the_pool() {
        let (memory_ceiling, ram_ceiling) = (94_286_064_844_u64, 94_424_024_678_u64);
        let budget = memory_ceiling.min(ram_ceiling);
        let device_parts = 85_606_181_888 - 63_620_251_648;
        assert_eq!(device_parts, 16_583_331_840 + 257_277_952 + 5_145_320_448);
        let host_fixed = 88_784_896;
        let cut = unified_cut(
            budget,
            device_parts,
            host_fixed,
            [
                ("--swap-ram", None, 8 * GIB),
                ("--prefix-cache-ram", Some(0), 0),
                ("--prefix-snapshot-ram", Some(0), 0),
            ],
            snapshot_floor(0, 81_395_712),
            memory_ceiling - device_parts,
            |_| 0,
        );
        assert_eq!(cut.stores, [0, 0, 0]);
        assert_eq!(cut.pool_cap, 72_211_349_708);
        assert_eq!(device_parts + cut.pool_cap + host_fixed, budget);
    }

    /// **A weight file a unified device maps counts once, as the device's weights** (the Mac
    /// session's M5 Max on main, 2026-11-13, 27B Q4_K_M and DSpine at the defaults): the Apple GPU's
    /// weights are a no-copy buffer over the mapped GGUF, so their resident pages showed as the host's
    /// fall in available memory, `other=17346740224` on the RAM line beside `weights=16583331840` on
    /// the device line, and the pool lost them twice (29.9 GB). Counted once and with the optional
    /// stores yielding (the snapshot store keeping its floor), the pool is the budget less what is
    /// held: 58.0 GB. **Mutation caught:** the mapped weights left in the host's fall.
    #[test]
    fn a_mapped_weight_file_counts_once_on_a_unified_device() {
        let weights = 16_583_331_840_u64;
        let device_parts = 62_337_231_872 - 29_937_893_376_u64;
        assert_eq!(device_parts, weights + 10_644_471_808 + 5_171_534_848);
        // the plan's budget: what the old cut placed beside its pool
        let old_host = 8_589_934_592 + 1_073_741_824 + 4_294_967_296 + 17_346_740_224_u64;
        let budget = device_parts + old_host + 29_937_893_376;
        assert_eq!(budget, 93_642_615_808);
        // what the host fell by: the mapped weights and 763 MB of its own, beside what the device
        // counted held since its first reading
        let device_held = 1_245_184;
        let host_fell = device_held + 17_346_740_224;
        assert_eq!(
            host_held_beside(host_fell, device_held),
            17_346_740_224,
            "before"
        );
        let host_own = host_held_beside(host_fell, device_held + weights);
        assert_eq!(host_own, 763_408_384);
        let cut = unified_cut(
            budget,
            device_parts,
            host_own,
            [
                ("--swap-ram", None, 8 * GIB),
                ("--prefix-cache-ram", None, GIB),
                ("--prefix-snapshot-ram", None, 4 * GIB),
            ],
            snapshot_floor(4 * GIB, GB10_SEAT_STATE),
            budget - device_parts,
            |memory: u64| memory.min(GIB),
        );
        assert_eq!(cut.stores, [0, 0, 2_510_290_944]);
        assert_eq!(cut.staging, 0);
        assert_eq!(cut.pool_cap, 57_969_577_984);
    }

    /// **A discrete card's lines are as they were** (the 2x R9700 window a49-mem's one-card default,
    /// 2026-11-12): a two-tier 32 GB card is not unified, so its device line and its RAM
    /// line print what they printed — the stores keep the defaults the RAM ceiling leaves them, the
    /// device's split is not counted on the host line, and with the prefix cache off no image is
    /// staged. **Mutation caught:** a discrete card taken for a unified one, or a line's field moved.
    #[test]
    fn a_discrete_cards_lines_are_unchanged() {
        // the R9700 reports two tiers (its card and the host), so it is never one memory
        assert!(!is_unified(false, 34_208_743_424, Some(66_508_922_880)));
        let device = DeviceSplit {
            card: 32_448,
            available: 34_103_885_824,
            total: 34_208_743_424,
            ceiling: 30_693_497_241,
            weights: 18_994_073_600,
            working_set: 6_276_591_616,
            seat_working_set: 324_762_443,
            drafter: 4_133_194_784,
            kv_pool: 766_509_056,
            other: 0,
            budget: None,
        };
        assert_eq!(
            device.to_string(),
            "card=32448 weights=18994073600 working_set=6276591616 seat_working_set=324762443 \
             drafter=4133194784 kv_pool=766509056 other=0 held=30170369056 \
             under_ceiling=523128185"
        );
        // **a pool that is one byte budget is a budget on the line, never memory held** (Spark's EmbeddingGemma 2 on
        // the GB10, 2026-11-19: an encoder that maps on demand printed `kv_pool=103079215104 held=104724807680`): `p=`
        // and what of it the block table addresses, `held=` and `under_ceiling=` the parts beside it; the ceiling's
        // check still reads the whole sum
        let encoder = DeviceSplit {
            card: 0,
            available: 125_000_000_000,
            total: 128_000_000_000,
            ceiling: 112_800_000_000,
            weights: 322_000_000,
            working_set: 1_323_592_576,
            seat_working_set: 0,
            drafter: 0,
            kv_pool: 103_079_215_104,
            other: 0,
            budget: Some(111_154_407_424),
        };
        assert_eq!(
            encoder.to_string(),
            "card=0 weights=322000000 working_set=1323592576 seat_working_set=0 drafter=0 \
             p=111154407424 p_bound=103079215104 other=0 held=1645592576 under_ceiling=111154407424"
        );
        assert_eq!(
            encoder.held(),
            104_724_807_680,
            "the plan's sum is unchanged"
        );
        // **the refusals name the device's own ceiling** (the owner's three tiers of 2026-11-21: a device is held to
        // --vram alone, so the flag to move is always --vram's; it was --ram where the host's ceiling was the stricter)
        let whole = MemoryCeiling::device(Some(MemoryAsk::Percent(90)));
        let (available, total) = (100_074_242_048, 137_438_953_472);
        let refused = admit_held(
            "serve",
            whole,
            (0, 90_066_817_844),
            (90_066_817_843, available, total),
        )
        .expect_err("one byte past the ceiling");
        assert!(refused.starts_with("--vram: "), "{refused}");
        assert!(
            refused.ends_with(
                "Nothing was served. A lower ceiling does not help, as the pool takes what it leaves: leave out the \
                 vision tower (--mmproj) or the drafter (--drafter off), or serve on one more card"
            ),
            "{refused}"
        );
        // **a one-shot command is refused in its own words** (the review of 4e69c087d, Medium 2): the command
        // named and nothing "served"
        let one_shot = admit_held(
            "bench",
            whole,
            (0, 90_066_817_844),
            (90_066_817_843, available, total),
        )
        .expect_err("one byte past the ceiling");
        assert!(one_shot.starts_with("--vram: "), "{one_shot}");
        assert!(
            one_shot.contains("bytes of `bench`'s, 1 over"),
            "{one_shot}"
        );
        assert!(one_shot.contains("Nothing was run. "), "{one_shot}");
        assert!(
            one_shot.ends_with(
                "as the pool takes what it leaves: run `bench` with a shorter prompt or without a drafter"
            ),
            "{one_shot}"
        );
        assert!(!one_shot.contains("serve"), "{one_shot}");
        assert_eq!(
            admit_held(
                "serve",
                whole,
                (0, 90_066_817_844),
                (90_066_817_843, available, total)
            ),
            Err(refused.clone()),
            "serve's sentence moved"
        );
        admit_held(
            "serve",
            whole,
            (0, 90_066_817_843),
            (90_066_817_843, available, total),
        )
        .expect("at the ceiling");
        let ram = MemoryCeiling::ram(None);
        // the stores' defaults as the RAM ceiling cut them: swap whole, the cache off
        let stores = cut_host_stores(
            56_279_948_083 - 1_271_398_400 - 23_247_777_792,
            [
                ("--swap-ram", None, 8 * GIB),
                ("--prefix-cache-ram", Some(0), 0),
                ("--prefix-snapshot-ram", Some(0), 0),
            ],
            ram,
        )
        .expect("the defaults fit");
        assert_eq!(stores, [8 * GIB, 0, 0]);
        let host = HostSplit {
            available: 62_533_275_648,
            total: 66_508_922_880,
            ceiling: 56_279_948_083,
            weights: 0,
            swap: stores[0],
            prefix_cache: stores[1],
            snapshots: stores[2],
            drafter: 1_271_398_400,
            host_held: 0,
            other: 23_247_777_792,
            device: 0,
        };
        assert_eq!(
            host.to_string(),
            "device=0 weights=0 swap=8589934592 prefix_cache=0 snapshots=0 drafter=1271398400 \
             other=23247777792 held=33109110784 under_ceiling=23170837299"
        );
        assert!(host.admit(ram).is_ok());
    }

    #[test]
    fn several_models_parts_are_summed_on_their_card() {
        let one = MemoryParts {
            weights: 10,
            pass_scratch: 3,
            unattributed: 1,
            p: 100,
            ..MemoryParts::default()
        };
        let other = MemoryParts {
            weights: 5,
            drafter_fixed: 7,
            tower: 6,
            graphs: 2,
            p: 100,
            ..MemoryParts::default()
        };
        let card = MemoryParts {
            driver_overhead: 4,
            p: 100,
            ..MemoryParts::default()
        };
        let total = card.plus(&one).plus(&other);
        assert_eq!(
            (
                total.weights,
                total.drafter_fixed,
                total.pass_scratch,
                total.graphs
            ),
            (15, 7, 3, 2)
        );
        assert_eq!((total.driver_overhead, total.p), (4, 100));
        assert_eq!(total.tower, 6);
        assert_eq!(total.fixed(), 15 + 7 + 6 + 3 + 2 + 1 + 4);
    }

    #[test]
    fn mem_total_is_read_in_kib() {
        let text = "MemTotal:       16384 kB\nMemFree:        1 kB\n";
        assert_eq!(total_of(text), Some(16384 * 1024));
        assert_eq!(total_of("MemTotal: 5\n"), None);
        assert_eq!(total_of("MemFree: 5 kB\n"), None);
    }

    /// **The stores' defaults are cut to what the ceiling leaves, a written share is taken as written
    /// and refused by name where it passes it**.
    #[test]
    fn the_stores_defaults_are_cut_and_a_written_share_past_the_ceiling_is_refused() {
        let ceiling = MemoryCeiling::ram(None);
        let defaults = [
            ("--swap-ram", None, 8 * GIB),
            ("--prefix-cache-ram", None, 4 * GIB),
            ("--prefix-snapshot-ram", None, 4 * GIB),
        ];
        // room for all: as they are
        assert_eq!(
            cut_host_stores(20 * GIB, defaults, ceiling),
            Ok([8 * GIB, 4 * GIB, 4 * GIB])
        );
        // half the room: every default halved, together never past it
        let cut = cut_host_stores(8 * GIB, defaults, ceiling).expect("cut");
        assert_eq!(cut, [4 * GIB, 2 * GIB, 2 * GIB]);
        // a written swap is taken as written, the others share the rest
        let written = [
            ("--swap-ram", Some(6 * GIB), 8 * GIB),
            ("--prefix-cache-ram", None, 4 * GIB),
            ("--prefix-snapshot-ram", None, 4 * GIB),
        ];
        assert_eq!(
            cut_host_stores(8 * GIB, written, ceiling),
            Ok([6 * GIB, GIB, GIB])
        );
        // a written share past the room is refused, naming its flag
        let refused = cut_host_stores(4 * GIB, written, ceiling).expect_err("past it");
        assert!(refused.starts_with("--swap-ram "), "{refused}");
        // the ceiling's flag is said once, with whether it was written (the Mac's `(--ram --ram)`)
        let flag = ceiling.flag();
        assert!(!refused.contains(&format!("{flag} {flag}")), "{refused}");
        assert!(refused.contains(&format!("({flag}, ")), "{refused}");
        // nothing left: the defaults are zero, not a refusal
        assert_eq!(cut_host_stores(0, defaults, ceiling), Ok([0, 0, 0]));
    }

    /// **A host key/value store takes its part of a room the stores' defaults do not fit**
    /// ([`room_beside_a_kv_store`]; the 3090's start of 2026-11-26, the defaults filling `--ram 12GiB` to the byte and
    /// the store left none): where the room holds the defaults and the store's weight, it is answered whole (the
    /// stores keep their defaults, the store sized from the rest by the plan); below it the store weighs among the defaults, the two
    /// meeting at the boundary; a written share is no default's to cut, and a room the written ones pass is left to
    /// the cut's own refusal.
    ///
    /// **Mutations (run).** No part taken (the room answered whole below the boundary); the part taken above the
    /// boundary too; the written stores weighed among the defaults.
    #[test]
    fn a_kv_store_takes_its_part_of_a_room_the_defaults_do_not_fit() {
        const GIB: u64 = 1 << 30;
        let ceiling = MemoryCeiling::ram(None);
        let defaults = [
            ("--swap-ram", None, 8 * GIB),
            ("--prefix-cache-ram", None, 4 * GIB),
            ("--prefix-snapshot-ram", None, 4 * GIB),
        ];
        let weight = 8 * GIB;
        // the defaults and the weight fit: nothing is weighed, the room the defaults leave is the store's to size
        for room in [24 * GIB, 40 * GIB] {
            assert_eq!(room_beside_a_kv_store(room, defaults, weight), room);
        }
        // half of that: every part is halved, the store's among them
        let room = room_beside_a_kv_store(12 * GIB, defaults, weight);
        assert_eq!(room, 8 * GIB);
        assert_eq!(
            cut_host_stores(room, defaults, ceiling),
            Ok([4 * GIB, 2 * GIB, 2 * GIB])
        );
        // the two rules meet: one step under the boundary the store's part is its weight less a third of the step
        assert_eq!(
            room_beside_a_kv_store(24 * GIB - 24, defaults, weight),
            24 * GIB - 24 - (weight - 8)
        );
        // no store is offered: the room
        assert_eq!(room_beside_a_kv_store(12 * GIB, defaults, 0), 12 * GIB);
        // a written share is taken as written: the store shares what it leaves with the defaults alone
        let written = [
            ("--swap-ram", Some(6 * GIB), 8 * GIB),
            ("--prefix-cache-ram", None, 4 * GIB),
            ("--prefix-snapshot-ram", None, 4 * GIB),
        ];
        let room = room_beside_a_kv_store(12 * GIB, written, weight);
        assert_eq!(room, 9 * GIB);
        assert_eq!(
            cut_host_stores(room, written, ceiling),
            Ok([6 * GIB, 3 * GIB / 2, 3 * GIB / 2])
        );
        // every store written or off: the written ones are kept and all they leave is the store's, as it was, above
        // the weight and below it
        let all = [
            ("--swap-ram", Some(GIB), 8 * GIB),
            ("--prefix-cache-ram", Some(GIB), 4 * GIB),
            ("--prefix-snapshot-ram", Some(0), 0),
        ];
        for room in [12 * GIB, 6 * GIB, 2 * GIB] {
            let beside = room_beside_a_kv_store(room, all, weight);
            assert!((2 * GIB..=room).contains(&beside), "{room}: {beside}");
            assert_eq!(cut_host_stores(beside, all, ceiling), Ok([GIB, GIB, 0]));
        }
        assert_eq!(room_beside_a_kv_store(6 * GIB, all, weight), 2 * GIB);
        // written shares past the room: the room, and the cut refuses them in its own words
        assert_eq!(room_beside_a_kv_store(GIB, all, weight), GIB);
        assert!(cut_host_stores(GIB, all, ceiling).is_err());
        // nothing left
        assert_eq!(room_beside_a_kv_store(0, defaults, weight), 0);
    }

    /// **`--nvme` is read once, at the start** (the review of 1b0b7ebaf, its second High: 120 GiB free, `--nvme 100GiB`, a
    /// model spilling 30 GiB; read again after the load the free bytes were 89 GiB and the sized ceiling refused the start
    /// that fit, a share cut again from them): a second reading of the same directory and ask answers the first, whatever the
    /// disk holds now; another ask is read anew.
    ///
    /// **Mutation (run).** Read on every call: the second reading answers the fallen figure, or refuses.
    #[test]
    fn the_nvme_ceiling_is_read_once() {
        const GIB: u64 = 1 << 30;
        let root = std::path::Path::new("/nvme-read-once");
        let ask = MemoryAsk::Bytes(100 * GIB);
        let first = nvme_read_once(root, ask, || Ok::<_, String>((100 * GIB, 120 * GIB)));
        assert_eq!(first, Ok((100 * GIB, 120 * GIB)));
        // after the load the spill file took 30 GiB: a fresh reading would refuse the sized ceiling
        let again = nvme_read_once(root, ask, || {
            Err::<(u64, u64), _>(
                "--nvme 100GiB is more than the 96,636,764,160 bytes this memory has".to_owned(),
            )
        });
        assert_eq!(
            again,
            Ok((100 * GIB, 120 * GIB)),
            "the start's reading, not the fallen one"
        );
        let other = nvme_read_once(root, MemoryAsk::Bytes(GIB), || {
            Ok::<_, String>((GIB, 89 * GIB))
        });
        assert_eq!(other, Ok((GIB, 89 * GIB)), "another ask is read anew");
    }
}
