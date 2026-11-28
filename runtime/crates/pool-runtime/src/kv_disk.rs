// =============================================================================
// File: kv_disk.rs
// Description: The key/value disk tier's file (ADR-0069, B2): the store ids of a pool whose blocks live on disk under --nvme, one unnamed file of every arena's slots, each block of each arena sealed with AES-256-GCM under a key held only in this process, written and read at any range of a run of blocks; the host copy queue (host_copy.rs) runs a spill job's copies to and from it.
// Example: let disk = KvDisk::create(directory, KvDiskGeometry { first: 4096, slots: 65_536, block_bytes })?; disk.write(ArenaId(0), 4096, 0, &block)?;
// =============================================================================

//! **The disk tier is more store ids.** A pool's block table holds card blocks and, past them, store
//! slots; a spill moves a seat's oldest blocks from the first to the second and a fill moves them
//! back (`spill_roads`). [`KvDiskGeometry`] names the store ids whose bytes live in this file and not
//! in memory: on a device with one memory (the Apple GPU, the GB10, the CPU) that is the whole
//! store, since host memory is the device's own. The block table, the spill order, the jobs and
//! their commit are unchanged: the tier is where a copy lands, which the copy queue resolves
//! ([`crate::host_copy::HostCopyQueue::with_disk`]), never a second road.
//!
//! **The file.** One unnamed file (`tenta_spill::CachedSpillFile`: never a name, freed when the
//! process closes it), arena after arena, each arena's slots in order, so a run of blocks of one
//! arena is one contiguous range: what a layer's stream reads in one call. Read and written through
//! the system's file cache, since a block is of any size and is copied where the device holds it.
//!
//! **The seal is the operator's choice** (owner, 2026-11-23; before it every tier was sealed). A
//! tier is made unsealed ([`KvDisk::create`]): a run of blocks is one positioned write and one
//! positioned read of the file, the bytes as the device holds them, and what protects them at rest
//! is the volume's own encryption. [`KvDisk::sealed`] seals it: a block's key/value rows are a
//! function of a tenant's prompt, so every block of every arena is sealed with AES-256-GCM under
//! one key drawn from the system's generator when the tier is sealed and held only in this
//! process: dropping the [`KvDisk`], or the process ending, erases what the file held. A nonce is
//! the arena, the slot and the slot's write count, never reused: the count is spent before the
//! block is encrypted, so a write that fails leaves a slot that no longer opens, not a nonce used
//! twice. A slot's count and tag are kept in memory beside the block table in both forms (20
//! bytes a block of an arena: an unsealed tier keeps the count alone, so a slot never written is
//! refused by [`KvDisk::read`] and never read as zeros; a read in place through the file lent by
//! [`KvDisk::file_to_map`] asks no count, the block table being its one guard); nothing of the
//! tier outlives the process.
//!
//! **A range of a run.** A copy names its first block and an offset that may pass it
//! ([`crate::Loc::past`]), cut at the queue's most bytes, so a write or a read may start and end
//! inside a block: under a seal a part of a block is read back, opened, patched and sealed again
//! whole; without one the range is written and read as it is.

use crate::place::ArenaId;
use ring::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, Tag, UnboundKey};
use std::io;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};
use tenta_spill::CachedSpillFile;
use zeroize::Zeroizing;

/// The bytes of a block's tag.
const BLOCK_TAG_BYTES: usize = 16;

/// **Which block ids live on disk, and what a block is in each arena.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvDiskGeometry {
    /// The first block id on disk (the block table's store base, or the id past a host store's
    /// slots).
    pub first: u32,
    /// The slots: block ids `[first, first + slots)`.
    pub slots: u32,
    /// One block's bytes in each arena, in the device's arena order (zero for an arena whose blocks
    /// hold nothing).
    pub block_bytes: Vec<u64>,
}

impl KvDiskGeometry {
    /// **The file's bytes**: every arena's slots; `None` past a word.
    #[must_use]
    pub fn bytes(&self) -> Option<u64> {
        self.block_bytes.iter().try_fold(0_u64, |sum, block| {
            block
                .checked_mul(u64::from(self.slots))
                .and_then(|arena| sum.checked_add(arena))
        })
    }

    /// **What the tier's own allocations hold in host memory**, the part of a backend's working set
    /// this crate can state: a seal a slot of every arena ([`KvDisk::create`]) and, for each of the
    /// `queues` that write or read it, one block of scratch for each thread that holds one at
    /// once: a sealed write seals its block there and a
    /// [`crate::host_copy::HostCopyQueue`] over the tier cuts a write into at most
    /// [`crate::host_copy::DISK_WRITE_THREADS_MOST`] pieces; a read opens only the two blocks a
    /// range holds in part there, fewer than a write's. The largest arena's block; the sealed
    /// tier's price, which an unsealed one stays under (it holds the seals' counts and no scratch).
    /// `None` past a word.
    ///
    /// **Not in it, a backend prices these itself:** the buffer its own
    /// [`crate::host_copy::HostPlaces`] lends a copy from or takes it into where its memory is
    /// not one range (up to the queue's `copy_bytes_most` a queue: the pieces of one copy hold the
    /// copy's bytes between them), and a copy's list of parts (32 bytes a block the copy covers,
    /// freed with the call).
    #[must_use]
    pub fn resident_bytes(&self, queues: u32) -> Option<u64> {
        let seals = u64::from(self.slots)
            .checked_mul(self.block_bytes.len() as u64)?
            .checked_mul(size_of::<Seal>() as u64)?;
        let scratch = self
            .block_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .checked_mul(u64::from(queues))?
            .checked_mul(u64::from(crate::host_copy::DISK_WRITE_THREADS_MOST))?;
        seals.checked_add(scratch)
    }

    /// The slot of block `block`, `None` for a block that is not on disk.
    #[must_use]
    pub fn slot_of(&self, block: u32) -> Option<u32> {
        block
            .checked_sub(self.first)
            .filter(|slot| *slot < self.slots)
    }

    /// One block's bytes in `arena`, `None` for no such arena.
    #[must_use]
    pub fn block_bytes_of(&self, arena: ArenaId) -> Option<u64> {
        self.block_bytes.get(arena.0 as usize).copied()
    }

    /// **Where `slot` of `arena` starts in the file** (arena after arena, each arena's slots in
    /// order); `None` for no such arena or slot.
    #[must_use]
    pub fn offset(&self, arena: ArenaId, slot: u32) -> Option<u64> {
        if slot >= self.slots {
            return None;
        }
        let index = arena.0 as usize;
        let own = *self.block_bytes.get(index)?;
        let before = self
            .block_bytes
            .get(..index)?
            .iter()
            .try_fold(0_u64, |sum, block| {
                block
                    .checked_mul(u64::from(self.slots))
                    .and_then(|arena| sum.checked_add(arena))
            })?;
        own.checked_mul(u64::from(slot))
            .and_then(|within| before.checked_add(within))
    }

    /// **Whether `bytes` from `offset` past block `block` of `arena` lie whole on disk** (a run of
    /// blocks from a block the tier holds).
    #[must_use]
    pub fn holds(&self, arena: ArenaId, block: u32, offset: u64, bytes: u64) -> bool {
        let (Some(slot), Some(block_bytes)) = (self.slot_of(block), self.block_bytes_of(arena))
        else {
            return false;
        };
        let room = u64::from(self.slots - slot).checked_mul(block_bytes);
        block_bytes > 0
            && offset
                .checked_add(bytes)
                .zip(room)
                .is_some_and(|(end, room)| end <= room)
    }

    /// **The file range of `count` blocks of `arena` from block `first`**, `(offset, bytes)`: one
    /// range, the arena's slots being contiguous; `None` unless every block is on disk.
    #[must_use]
    pub fn run(&self, arena: ArenaId, first: u32, count: u32) -> Option<(u64, u64)> {
        let slot = self.slot_of(first)?;
        if count == 0 || slot.checked_add(count)? > self.slots {
            return None;
        }
        let bytes = self.block_bytes_of(arena)?.checked_mul(u64::from(count))?;
        Some((self.offset(arena, slot)?, bytes))
    }
}

/// A slot's seal: how many times it was written (zero: never) and its last tag.
#[derive(Clone, Copy, Default)]
struct Seal {
    written: u32,
    /// `None` between a write's count being spent and its bytes landing.
    tag: Option<[u8; BLOCK_TAG_BYTES]>,
}

/// **The key/value disk tier of one pool**: the file, its geometry and the seals.
pub struct KvDisk {
    geometry: KvDiskGeometry,
    file: CachedSpillFile,
    /// The seal's key schedule, `None` for an unsealed tier. Boxed, so it stays at one address for
    /// its life. The 32 key bytes it was drawn from are zeroized once it is made; the schedule
    /// itself lives as long as the tier and is not wiped at drop (`ring` keeps none of its keys
    /// that way), which leaves it in this process's freed memory and nowhere else.
    cipher: Option<Box<LessSafeKey>>,
    /// A seal a slot of an arena, arena after arena.
    seals: Mutex<Vec<Seal>>,
}

impl std::fmt::Debug for KvDisk {
    /// Never the key.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KvDisk")
            .field("geometry", &self.geometry)
            .field("bytes", &self.file.length())
            .finish_non_exhaustive()
    }
}

fn invalid(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

impl KvDisk {
    /// **Makes the tier's file in `directory`** (`--nvme-dir`'s, or the cache directory), sparse,
    /// unsealed ([`Self::sealed`] seals it).
    ///
    /// # Errors
    /// A geometry of no slot or no byte, or past a word; a directory that takes no unnamed file.
    pub fn create(directory: &Path, geometry: KvDiskGeometry) -> io::Result<Self> {
        let bytes = geometry
            .bytes()
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| invalid("a key/value disk tier of no bytes".to_owned()))?;
        let seals = (geometry.slots as usize)
            .checked_mul(geometry.block_bytes.len())
            .ok_or_else(|| invalid("a key/value disk tier past a word".to_owned()))?;
        Ok(Self {
            file: CachedSpillFile::create(directory, bytes)?,
            geometry,
            cipher: None,
            seals: Mutex::new(vec![Seal::default(); seals]),
        })
    }

    /// **The tier sealed** (the module's doc): its key drawn now, every block written from here on
    /// sealed and every block read opened under its seal.
    ///
    /// # Errors
    /// A tier a block was already written to (its bytes are on disk as they were), or a generator
    /// that gives no key.
    pub fn sealed(mut self) -> io::Result<Self> {
        if self.seals().iter().any(|seal| seal.written != 0) {
            return Err(invalid(
                "a key/value disk tier is sealed before its first write".to_owned(),
            ));
        }
        let mut key = Zeroizing::new([0_u8; 32]);
        tenta_device::plugin::exchange_link::fill_random(key.as_mut_slice())?;
        if key.iter().all(|byte| *byte == 0) {
            return Err(io::Error::other(
                "the system's generator gave no key for the key/value disk tier",
            ));
        }
        let cipher = UnboundKey::new(&AES_256_GCM, key.as_slice())
            .map_err(|_| io::Error::other("the key/value disk tier's key was refused"))?;
        self.cipher = Some(Box::new(LessSafeKey::new(cipher)));
        Ok(self)
    }

    /// Whether the tier's blocks are sealed.
    #[must_use]
    pub const fn is_sealed(&self) -> bool {
        self.cipher.is_some()
    }

    /// **The tier's file, lent to a device that reads its blocks in place** (ADR-0069 amendment of
    /// 2026-11-25, `decisions/ADR-0069-amendment-2026-11-25-a-tier-read-in-place.md`): a device
    /// whose memory is the host's maps the file's [`Self::bytes`] read-only and shared and reads a
    /// slot at [`KvDiskGeometry::offset`] where it lies, the bytes [`Self::write`] wrote, with no
    /// copy into a window. `None` for a sealed tier: its file holds ciphertext, so every block of
    /// it is opened through [`Self::read`].
    ///
    /// **The borrower's contract** (the borrow's lifetime does not bind a mapping made from it):
    /// it maps once, where the tier is opened, read-only; it never writes through the descriptor
    /// and keeps no owned clone of it; it unmaps before the tier is dropped (a late unmap keeps the
    /// unnamed file's pages alive and nothing else).
    ///
    /// **A read in place asks no write count.** [`Self::read`] refuses a slot never written; a
    /// mapping reads such a slot as the sparse file's zeros. The block table is the one guard
    /// there: a slot is read in place only once the spill that wrote it has committed and the
    /// table names it.
    #[cfg(unix)]
    #[must_use]
    pub fn file_to_map(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        self.cipher.is_none().then(|| self.file.as_fd())
    }

    /// The seal's cipher, for the sealed roads alone.
    fn cipher(&self) -> io::Result<&LessSafeKey> {
        self.cipher
            .as_deref()
            .ok_or_else(|| io::Error::other("the key/value disk tier is not sealed"))
    }

    /// **Where the range of `parts` begins in the file** (an arena's slots are one contiguous
    /// range, so the range is too): the first part's slot and its start inside the block.
    fn range_position(
        &self,
        arena: ArenaId,
        parts: &[(u32, usize, usize, usize)],
    ) -> io::Result<Option<u64>> {
        let Some(&(slot, within, _, _)) = parts.first() else {
            return Ok(None);
        };
        self.geometry
            .offset(arena, slot)
            .and_then(|position| position.checked_add(within as u64))
            .map(Some)
            .ok_or_else(|| invalid("a slot past the key/value disk tier".to_owned()))
    }

    /// The tier's geometry.
    #[must_use]
    pub const fn geometry(&self) -> &KvDiskGeometry {
        &self.geometry
    }

    /// The file's bytes (what the tier takes of `--nvme`).
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.file.length()
    }

    fn seals(&self) -> MutexGuard<'_, Vec<Seal>> {
        self.seals.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn seal_index(&self, arena: ArenaId, slot: u32) -> usize {
        arena.0 as usize * self.geometry.slots as usize + slot as usize
    }

    fn nonce(arena: ArenaId, slot: u32, written: u32) -> [u8; 12] {
        let mut nonce = [0_u8; 12];
        for (to, from) in nonce.iter_mut().zip(
            arena
                .0
                .to_le_bytes()
                .into_iter()
                .chain(slot.to_le_bytes())
                .chain(written.to_le_bytes()),
        ) {
            *to = from;
        }
        nonce
    }

    /// **The parts of `bytes` from `offset` past block `block` of `arena`**, a block each:
    /// `(slot, the part's start inside its block, its start in the range, its bytes)`, and the
    /// arena's block bytes.
    #[allow(clippy::type_complexity)]
    fn parts(
        &self,
        arena: ArenaId,
        block: u32,
        offset: u64,
        bytes: usize,
    ) -> io::Result<(usize, Vec<(u32, usize, usize, usize)>)> {
        let refused = || {
            invalid(format!(
                "{bytes} B at {offset} past block {block} of arena {} are not on the key/value \
                 disk tier",
                arena.0
            ))
        };
        let block_bytes = self
            .geometry
            .block_bytes_of(arena)
            .filter(|block_bytes| *block_bytes > 0)
            .ok_or_else(refused)?;
        let first = self.geometry.slot_of(block).ok_or_else(refused)?;
        let size = usize::try_from(block_bytes).map_err(|_| refused())?;
        let mut parts = Vec::new();
        let mut done = 0_usize;
        while done < bytes {
            let at = offset.checked_add(done as u64).ok_or_else(refused)?;
            let slot = u32::try_from(at / block_bytes)
                .ok()
                .and_then(|blocks| first.checked_add(blocks))
                .filter(|slot| *slot < self.geometry.slots)
                .ok_or_else(refused)?;
            let within = usize::try_from(at % block_bytes).map_err(|_| refused())?;
            let take = (size - within).min(bytes - done);
            parts.push((slot, within, done, take));
            done += take;
        }
        Ok((size, parts))
    }

    /// Reads and opens the whole block at `slot` of `arena` into `block`; `Ok(false)`, the block
    /// untouched, for a slot never written.
    fn open_block(&self, arena: ArenaId, slot: u32, block: &mut [u8]) -> io::Result<bool> {
        let seal = self
            .seals()
            .get(self.seal_index(arena, slot))
            .copied()
            .unwrap_or_default();
        if seal.written == 0 {
            return Ok(false);
        }
        let failed = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "slot {slot} of arena {} of the key/value disk tier does not open under its \
                     seal",
                    arena.0
                ),
            )
        };
        let tag = seal.tag.ok_or_else(failed)?;
        let position = self
            .geometry
            .offset(arena, slot)
            .ok_or_else(|| invalid("a slot past the key/value disk tier".to_owned()))?;
        self.file.read_at(position, block)?;
        self.cipher()?
            .open_in_place_separate_tag(
                Nonce::assume_unique_for_key(Self::nonce(arena, slot, seal.written)),
                Aad::empty(),
                Tag::from(tag),
                block,
                0..,
            )
            .map_err(|_| failed())?;
        Ok(true)
    }

    /// Seals the whole block `block` in place and writes it at `slot` of `arena`.
    fn seal_block(&self, arena: ArenaId, slot: u32, block: &mut [u8]) -> io::Result<()> {
        let index = self.seal_index(arena, slot);
        // the count is spent before anything is encrypted under it
        let written = {
            let mut seals = self.seals();
            let seal = seals
                .get_mut(index)
                .ok_or_else(|| invalid("a slot past the key/value disk tier".to_owned()))?;
            seal.written = seal.written.checked_add(1).ok_or_else(|| {
                io::Error::other("a slot of the key/value disk tier ran out of nonces")
            })?;
            seal.tag = None;
            seal.written
        };
        let tag = self
            .cipher()?
            .seal_in_place_separate_tag(
                Nonce::assume_unique_for_key(Self::nonce(arena, slot, written)),
                Aad::empty(),
                block,
            )
            .map_err(|_| io::Error::other("a key/value disk block could not be sealed"))?;
        let position = self
            .geometry
            .offset(arena, slot)
            .ok_or_else(|| invalid("a slot past the key/value disk tier".to_owned()))?;
        self.file.write_at(position, block)?;
        let mut kept = [0_u8; BLOCK_TAG_BYTES];
        kept.copy_from_slice(tag.as_ref());
        if let Some(seal) = self.seals().get_mut(index)
            && seal.written == written
        {
            seal.tag = Some(kept);
        }
        Ok(())
    }

    /// **Writes `bytes` at `offset` past block `block` of `arena`** (a run of blocks, or a range of
    /// one). Unsealed: the range in one positioned write, every slot it touches counted written
    /// once the bytes landed. Sealed: every block it covers whole is sealed and written; a block
    /// it covers in part is read back and opened first (zeros where it was never written), patched
    /// and sealed again.
    ///
    /// # Errors
    /// A range not on disk, the file's refusal, or a block that no longer opens under its seal.
    pub fn write(&self, arena: ArenaId, block: u32, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let (size, parts) = self.parts(arena, block, offset, bytes.len())?;
        if self.cipher.is_none() {
            let Some(position) = self.range_position(arena, &parts)? else {
                return Ok(());
            };
            self.file.write_at(position, bytes)?;
            let mut seals = self.seals();
            for (slot, ..) in parts {
                let index = self.seal_index(arena, slot);
                if let Some(seal) = seals.get_mut(index) {
                    seal.written = seal.written.saturating_add(1);
                }
            }
            return Ok(());
        }
        let mut scratch = vec![0_u8; size];
        for (slot, within, from, take) in parts {
            if take != size {
                scratch.fill(0);
                self.open_block(arena, slot, &mut scratch)?;
            }
            let (Some(to), Some(part)) = (
                scratch.get_mut(within..within + take),
                bytes.get(from..from + take),
            ) else {
                return Err(invalid("a part outside its block".to_owned()));
            };
            to.copy_from_slice(part);
            self.seal_block(arena, slot, &mut scratch)?;
        }
        Ok(())
    }

    /// **Reads `into.len()` bytes at `offset` past block `block` of `arena`**. Unsealed: the range
    /// in one positioned read, once every slot it touches is known written. Sealed: every block
    /// opened under its seal (a whole block in place, a part through a block read beside it).
    ///
    /// # Errors
    /// A range not on disk, a block never written, the file's refusal, or a block that does not
    /// open under its seal (`InvalidData`).
    pub fn read(&self, arena: ArenaId, block: u32, offset: u64, into: &mut [u8]) -> io::Result<()> {
        let (size, parts) = self.parts(arena, block, offset, into.len())?;
        if self.cipher.is_none() {
            let Some(position) = self.range_position(arena, &parts)? else {
                return Ok(());
            };
            let unwritten = {
                let seals = self.seals();
                parts.iter().map(|part| part.0).find(|slot| {
                    seals
                        .get(self.seal_index(arena, *slot))
                        .is_none_or(|seal| seal.written == 0)
                })
            };
            if let Some(slot) = unwritten {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "slot {slot} of arena {} of the key/value disk tier was never written",
                        arena.0
                    ),
                ));
            }
            return self.file.read_at(position, into);
        }
        let mut scratch = Vec::new();
        for (slot, within, from, take) in parts {
            let Some(part) = into.get_mut(from..from + take) else {
                return Err(invalid("a part outside its range".to_owned()));
            };
            let opened = if take == size {
                self.open_block(arena, slot, part)?
            } else {
                scratch.resize(size, 0);
                let opened = self.open_block(arena, slot, &mut scratch)?;
                if let Some(read) = scratch.get(within..within + take) {
                    part.copy_from_slice(read);
                }
                opened
            };
            if !opened {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "slot {slot} of arena {} of the key/value disk tier was never written",
                        arena.0
                    ),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;

    /// An unsealed tier of block ids `[100, 108)`.
    fn open_disk(block_bytes: Vec<u64>) -> KvDisk {
        KvDisk::create(
            &std::env::temp_dir(),
            KvDiskGeometry {
                first: 100,
                slots: 8,
                block_bytes,
            },
        )
        .unwrap()
    }

    /// The same tier sealed.
    fn disk(block_bytes: Vec<u64>) -> KvDisk {
        open_disk(block_bytes).sealed().unwrap()
    }

    fn pattern(bytes: usize, seed: u8) -> Vec<u8> {
        (0..bytes)
            .map(|index| (index as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    /// **The tier's host memory is its seals and a block of scratch a thread**: a seal a slot of
    /// every arena (the empty arena's too: [`KvDisk::create`] makes them), the largest block for
    /// each of the threads a queue runs a copy on, for each queue; a product past a word is `None`.
    ///
    /// **Mutation caught:** the seals counted for one arena, the scratch the smallest block's, or
    /// not multiplied by the queues or by a queue's threads.
    #[test]
    fn the_geometry_prices_its_seals_and_a_scratch_block_a_thread() {
        let threads = u64::from(crate::host_copy::DISK_WRITE_THREADS_MOST);
        assert!(
            threads > 1,
            "a queue over the tier runs a copy on several threads"
        );
        let geometry = KvDiskGeometry {
            first: 100,
            slots: 8,
            block_bytes: vec![1000, 0, 300],
        };
        let seals = 8 * 3 * size_of::<Seal>() as u64;
        assert_eq!(geometry.resident_bytes(0), Some(seals));
        assert_eq!(geometry.resident_bytes(1), Some(seals + 1000 * threads));
        assert_eq!(geometry.resident_bytes(3), Some(seals + 3000 * threads));
        let wide = KvDiskGeometry {
            first: 0,
            slots: 1,
            block_bytes: vec![u64::MAX],
        };
        assert_eq!(wide.resident_bytes(2), None);
        // what the figure prices is what `create` allocates
        let directory = std::env::temp_dir();
        let disk = KvDisk::create(&directory, geometry).expect("a tier");
        assert_eq!(disk.seals().len(), 8 * 3);
    }

    /// **The file is arena after arena, each arena's slots in order**, a run one range; a block
    /// off the tier, a run past it and an arena that is not there have no place.
    #[test]
    fn the_geometry_lays_arenas_one_after_another() {
        let geometry = KvDiskGeometry {
            first: 100,
            slots: 8,
            block_bytes: vec![1000, 0, 300],
        };
        assert_eq!(geometry.bytes(), Some(8 * 1300));
        assert_eq!(geometry.offset(ArenaId(0), 3), Some(3000));
        assert_eq!(geometry.offset(ArenaId(2), 1), Some(8000 + 300));
        assert_eq!(geometry.run(ArenaId(2), 102, 4), Some((8000 + 600, 1200)));
        assert_eq!(geometry.run(ArenaId(1), 100, 8), Some((8000, 0)));
        assert_eq!(geometry.run(ArenaId(0), 99, 2), None);
        assert_eq!(geometry.run(ArenaId(0), 106, 3), None);
        assert_eq!(geometry.offset(ArenaId(3), 0), None);
        assert!(geometry.holds(ArenaId(0), 106, 500, 1500));
        assert!(!geometry.holds(ArenaId(0), 106, 500, 1501));
        assert!(!geometry.holds(ArenaId(1), 100, 0, 1));
    }

    /// **A run written at any range reads back at any range, and what the file holds is not the
    /// rows**: three blocks of an odd size written from the middle of the first in two cuts, read
    /// whole and in part; the file's bytes there are not the plaintext; a slot written again reads
    /// its new bytes; a slot never written and a range off the tier are refused.
    ///
    /// **Mutation.** Write the plaintext, keep one nonce a slot, or patch a part without opening the
    /// block first: this fails.
    #[test]
    fn a_run_written_in_parts_reads_back_and_is_sealed_in_the_file() {
        const BLOCK: usize = 17_408;
        let disk = disk(vec![64, BLOCK as u64]);
        let arena = ArenaId(1);
        let whole = pattern(3 * BLOCK, 7);
        // blocks 102..105: the first cut ends inside block 103, the second starts there
        disk.write(arena, 102, 0, &whole[..BLOCK + 5000]).unwrap();
        disk.write(arena, 102, (BLOCK + 5000) as u64, &whole[BLOCK + 5000..])
            .unwrap();
        let mut read = vec![0_u8; 3 * BLOCK];
        disk.read(arena, 102, 0, &mut read).unwrap();
        assert_eq!(read, whole);
        let mut part = vec![0_u8; BLOCK];
        disk.read(arena, 103, 9000, &mut part).unwrap();
        assert_eq!(part, whole[BLOCK + 9000..2 * BLOCK + 9000]);
        // the file's own bytes at block 102 are sealed
        let mut raw = vec![0_u8; BLOCK];
        let position = disk.geometry.offset(arena, 2).unwrap();
        disk.file.read_at(position, &mut raw).unwrap();
        assert_ne!(raw, whole[..BLOCK]);
        // written again under the slot's next nonce
        let again = pattern(BLOCK, 99);
        disk.write(arena, 102, 0, &again).unwrap();
        let mut raw_again = vec![0_u8; BLOCK];
        disk.file.read_at(position, &mut raw_again).unwrap();
        disk.read(arena, 102, 0, &mut part).unwrap();
        assert_eq!(part, again);
        disk.write(arena, 102, 0, &whole[..BLOCK]).unwrap();
        disk.file.read_at(position, &mut raw).unwrap();
        assert_ne!(raw, raw_again, "one plaintext, two nonces, two ciphertexts");
        // refusals
        let never = disk.read(arena, 106, 0, &mut part).unwrap_err();
        assert_eq!(never.kind(), io::ErrorKind::InvalidData);
        assert!(disk.read(arena, 99, 0, &mut part).is_err());
        assert!(disk.write(arena, 107, 1, &again).is_err(), "past the tier");
        assert!(disk.write(ArenaId(2), 100, 0, &again).is_err());
    }

    /// **A tier is made unsealed, and an unsealed run is the device's bytes in the file**: three
    /// blocks of an odd size written from the middle of the first in two cuts read back whole and
    /// in part, and the file holds them as they are; a slot never written is refused (never read
    /// as the sparse file's zeros), in a run too; a range off the tier is refused; a tier written
    /// to is not sealed afterwards, and a sealed one says so.
    ///
    /// **Mutation.** Seal by default, leave the written count where it was (a written slot
    /// refused), read without asking the counts (a hole read as zeros), or seal a tier that holds
    /// plain blocks: this fails.
    #[test]
    fn an_unsealed_run_is_the_devices_bytes_and_a_slot_never_written_is_refused() {
        const BLOCK: usize = 17_408;
        let disk = open_disk(vec![64, BLOCK as u64]);
        assert!(!disk.is_sealed());
        let arena = ArenaId(1);
        let whole = pattern(3 * BLOCK, 7);
        disk.write(arena, 102, 0, &whole[..BLOCK + 5000]).unwrap();
        disk.write(arena, 102, (BLOCK + 5000) as u64, &whole[BLOCK + 5000..])
            .unwrap();
        let mut read = vec![0_u8; 3 * BLOCK];
        disk.read(arena, 102, 0, &mut read).unwrap();
        assert_eq!(read, whole);
        let mut part = vec![0_u8; BLOCK];
        disk.read(arena, 103, 9000, &mut part).unwrap();
        assert_eq!(part, whole[BLOCK + 9000..2 * BLOCK + 9000]);
        let mut raw = vec![0_u8; 3 * BLOCK];
        let position = disk.geometry.offset(arena, 2).unwrap();
        disk.file.read_at(position, &mut raw).unwrap();
        assert_eq!(raw, whole, "the file holds the rows as they are");
        // a slot never written: alone, and inside a run that begins on written blocks
        let never = disk.read(arena, 106, 0, &mut part).unwrap_err();
        assert_eq!(never.kind(), io::ErrorKind::InvalidData);
        let mut run = vec![0_u8; 2 * BLOCK];
        let hole = disk.read(arena, 104, 0, &mut run).unwrap_err();
        assert!(hole.to_string().contains("slot 5 "), "{hole}");
        assert!(disk.read(arena, 99, 0, &mut part).is_err());
        assert!(disk.write(arena, 107, 1, &part).is_err(), "past the tier");
        assert!(disk.write(ArenaId(2), 100, 0, &part).is_err());
        // a part of a block written alone: the block counts written, the rest of it the file's zeros
        disk.write(arena, 106, 100, &whole[..50]).unwrap();
        disk.read(arena, 106, 0, &mut part).unwrap();
        assert!(part[..100].iter().all(|byte| *byte == 0));
        assert_eq!(part[100..150], whole[..50]);
        // the seal is chosen before the first write
        assert!(disk.sealed().is_err(), "a tier of plain blocks sealed");
        assert!(open_disk(vec![BLOCK as u64]).sealed().unwrap().is_sealed());
    }

    /// **An unsealed tier lends its file and a sealed one lends none**: through the lent descriptor
    /// a slot's bytes are read at the geometry's offset as the device wrote them, which is what a
    /// mapping of it reads; a sealed tier's file is ciphertext and is never lent.
    ///
    /// **Mutations (run).** Lend the file whatever the seal (`Some(self.file.as_fd())`): the sealed
    /// tier lends one and this fails. Lend it to the sealed tier alone (`is_some()`): the unsealed
    /// tier's read in place has no file.
    #[cfg(unix)]
    #[test]
    fn an_unsealed_tier_lends_its_file_for_a_mapping_and_a_sealed_one_lends_none() {
        use std::os::unix::fs::FileExt;
        const BLOCK: usize = 16_384;
        let open = open_disk(vec![64, BLOCK as u64]);
        let arena = ArenaId(1);
        let rows = pattern(2 * BLOCK, 3);
        open.write(arena, 103, 0, &rows).unwrap();
        let lent = open.file_to_map().expect("an unsealed tier lends its file");
        let file = std::fs::File::from(lent.try_clone_to_owned().unwrap());
        assert_eq!(file.metadata().unwrap().len(), open.bytes());
        let mut read = vec![0_u8; 2 * BLOCK];
        file.read_exact_at(&mut read, open.geometry().offset(arena, 3).unwrap())
            .unwrap();
        assert_eq!(
            read, rows,
            "the lent file holds the rows where the geometry says"
        );
        let sealed = disk(vec![64, BLOCK as u64]);
        sealed.write(arena, 103, 0, &rows).unwrap();
        assert!(sealed.is_sealed());
        assert!(
            sealed.file_to_map().is_none(),
            "a sealed tier's file is ciphertext: every block is opened through `read`"
        );
    }

    /// **A block changed in the file does not open**: one byte flipped behind the tier is
    /// `InvalidData`, never rows.
    #[test]
    fn a_block_changed_in_the_file_does_not_open() {
        let disk = disk(vec![4096]);
        let block = pattern(4096, 3);
        disk.write(ArenaId(0), 101, 0, &block).unwrap();
        let position = disk.geometry.offset(ArenaId(0), 1).unwrap();
        let mut raw = vec![0_u8; 4096];
        disk.file.read_at(position, &mut raw).unwrap();
        raw[17] ^= 1;
        disk.file.write_at(position, &raw).unwrap();
        let mut read = vec![0_u8; 4096];
        let refused = disk.read(ArenaId(0), 101, 0, &mut read).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::InvalidData);
    }
}
