// =============================================================================
// File: store_pages.rs
// Description: The host store's registered pages as the memory the shared host copy queue reads and writes (a sink to the key/value disk
//              tier, a rise from it): the address runs of every arena's host slots, held as `tenta_pool_runtime::host_copy::HostPlaces`.
// Example: let places = StorePages::of(keys.iter().chain(&values)); // then HostCopyQueue::start(device, Arc::new(places), ..)
// =============================================================================

//! **The host store as host memory.** A store slot is ordinary pages of this process inside its
//! arena's reservation ([`super::SlotArena::map_host`]), registered with the card at the same
//! address, so the address a block of the store resolves to on the card is the address its bytes
//! have here. The card reads and writes them through the link; the shared copy queue reads them
//! for a sink and writes them for a rise, on its copy thread and its hands.
//!
//! **Who orders the two**: the pool's one job table. A sink or a rise is a job whose touches name
//! the slot's range, a block move waits for every job touching it, and the pool drains the compute
//! queue before it starts either, so the copy thread and the card never hold one slot at once.
//!
//! **How long the pages live**: from the store's reservation at load until the engine retires its
//! arenas. The copy queue is ended first (its thread joined) by the engine that owns both; the
//! runs keep the reservation itself alive beside that, so an address here is never another
//! mapping's.

use super::{CacheArena, SharedRange};
use std::io;
use std::sync::Arc;
use tenta_pool_runtime::DeviceAddr;
use tenta_pool_runtime::host_copy::HostPlaces;

/// **Every arena's run of host slots**: `(address, bytes)` in address order, and the reservations
/// they lie in.
pub(crate) struct StorePages {
    runs: Vec<(u64, u64)>,
    _ranges: Vec<Arc<SharedRange>>,
}

impl std::fmt::Debug for StorePages {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StorePages")
            .field("runs", &self.runs.len())
            .field("bytes", &self.bytes())
            .finish()
    }
}

impl StorePages {
    /// **The host slots of `arenas` as they are registered now** (a store is reserved whole at
    /// load and keeps its slots for the engine's life): every stretch of consecutive host slots is
    /// one run.
    pub(crate) fn of<'a>(arenas: impl IntoIterator<Item = &'a CacheArena>) -> Self {
        let mut runs = Vec::new();
        let mut ranges = Vec::new();
        for arena in arenas {
            let Some(slots) = arena.extents() else {
                continue;
            };
            let found = slots.host_runs();
            if !found.is_empty() {
                ranges.push(slots.shared_range());
            }
            runs.extend(found);
        }
        runs.sort_unstable();
        Self {
            runs,
            _ranges: ranges,
        }
    }

    /// **The pages of a stage window's sets** (`kernels::deep_store::StageWindow`): `runs` of
    /// `(address, bytes)` inside `ranges`, which the places keep alive beside the window.
    pub(crate) fn of_runs(runs: &[(u64, u64)], ranges: Vec<Arc<SharedRange>>) -> Self {
        let mut runs = runs.to_vec();
        runs.sort_unstable();
        Self {
            runs,
            _ranges: ranges,
        }
    }

    /// The bytes the runs hold together.
    pub(crate) fn bytes(&self) -> u64 {
        self.runs.iter().map(|(_, bytes)| bytes).sum()
    }

    /// The pointer to `bytes` at `at`, lying whole inside one run.
    fn at(&self, at: DeviceAddr, bytes: u64) -> Option<(*mut u8, usize)> {
        let end = at.0.checked_add(bytes)?;
        let length = usize::try_from(bytes).ok()?;
        self.runs
            .iter()
            .any(|(start, held)| *start <= at.0 && end <= start.saturating_add(*held))
            .then_some((at.0 as *mut u8, length))
    }
}

// The runs are addresses of pages this process maps for the store's whole life; what reads and
// writes them, and when, is the job table's order (the module's note).
unsafe impl Send for StorePages {}
unsafe impl Sync for StorePages {}

fn not_held(at: DeviceAddr, bytes: u64) -> io::Error {
    io::Error::other(format!(
        "{bytes} B at {:#x} are not pages of the host store",
        at.0
    ))
}

impl HostPlaces for StorePages {
    fn holds(&self, at: DeviceAddr, bytes: u64) -> bool {
        self.at(at, bytes).is_some()
    }

    fn copy(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()> {
        let (to, length) = self.at(dst, bytes).ok_or_else(|| not_held(dst, bytes))?;
        let (from, _) = self.at(src, bytes).ok_or_else(|| not_held(src, bytes))?;
        // Safety: both ranges lie whole inside runs of mapped, writable pages (`at`), and
        // `ptr::copy` allows them to overlap.
        unsafe { std::ptr::copy(from, to, length) };
        Ok(())
    }

    fn read_with(
        &self,
        src: DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let (from, length) = self.at(src, bytes).ok_or_else(|| not_held(src, bytes))?;
        // Safety: the range lies whole inside a run of mapped pages, and no job writes it while
        // this one reads it (the job table orders every job touching a slot).
        read(unsafe { std::slice::from_raw_parts(from, length) })
    }

    fn write_with(
        &self,
        dst: DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let (to, length) = self.at(dst, bytes).ok_or_else(|| not_held(dst, bytes))?;
        // Safety: the range lies whole inside a run of mapped, writable pages, and nothing else
        // reads or writes it while this job holds it (the job table's order).
        write(unsafe { std::slice::from_raw_parts_mut(to, length) })
    }
}

#[cfg(test)]
impl StorePages {
    /// Places over `runs` of memory a test owns.
    pub(crate) fn over(runs: &[(u64, u64)]) -> Self {
        let mut runs = runs.to_vec();
        runs.sort_unstable();
        Self {
            runs,
            _ranges: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StorePages;
    use tenta_pool_runtime::DeviceAddr;
    use tenta_pool_runtime::host_copy::HostPlaces;

    /// **Only a range lying whole inside one run is held**, and a copy, a read and a write of one
    /// are the bytes' own; a range past a run's end, between two runs or across them is refused
    /// by name and moves nothing.
    #[test]
    fn a_range_whole_inside_one_run_is_held_and_no_other() {
        let mut first: Vec<u8> = (0..64).collect();
        let mut second = vec![0_u8; 32];
        let (a, b) = (first.as_mut_ptr() as u64, second.as_mut_ptr() as u64);
        let places = StorePages::over(&[(a, 64), (b, 32)]);
        assert_eq!(places.bytes(), 96);
        assert!(places.holds(DeviceAddr(a), 64));
        assert!(places.holds(DeviceAddr(a + 60), 4));
        assert!(!places.holds(DeviceAddr(a + 60), 5));
        assert!(!places.holds(DeviceAddr(a.wrapping_sub(1)), 2));
        assert!(!places.holds(DeviceAddr(b + 32), 1));
        assert!(!places.holds(DeviceAddr(u64::MAX), 2));

        places
            .copy(DeviceAddr(b), DeviceAddr(a + 8), 32)
            .expect("a copy between two runs");
        let mut seen = Vec::new();
        places
            .read_with(DeviceAddr(b + 4), 8, &mut |bytes| {
                seen.extend_from_slice(bytes);
                Ok(())
            })
            .expect("a read");
        assert_eq!(seen, (12..20).collect::<Vec<u8>>());
        // an overlapping copy inside one run is a memmove
        places
            .copy(DeviceAddr(a + 4), DeviceAddr(a), 16)
            .expect("an overlapping copy");
        places
            .write_with(DeviceAddr(b), 4, &mut |bytes| {
                bytes.fill(0xEE);
                Ok(())
            })
            .expect("a write");

        let refused = places.copy(DeviceAddr(b), DeviceAddr(a + 40), 32);
        assert!(
            refused
                .as_ref()
                .is_err_and(|error| error.to_string().contains("not pages of the host store")),
            "{refused:?}"
        );
        let mut called = false;
        assert!(
            places
                .write_with(DeviceAddr(b + 30), 4, &mut |_| {
                    called = true;
                    Ok(())
                })
                .is_err()
        );
        assert!(!called);
        drop(places);
        assert_eq!(&first[..4], &[0, 1, 2, 3]);
        assert_eq!(&first[4..20], (0..16).collect::<Vec<u8>>().as_slice());
        assert_eq!(&second[..4], &[0xEE; 4]);
        assert_eq!(&second[4..32], (12..40).collect::<Vec<u8>>().as_slice());
    }
}
