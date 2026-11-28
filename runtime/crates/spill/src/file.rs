// =============================================================================
// File: file.rs
// Description: The spill file a disk tier streams weights from (ADR-0040): an unnamed file made in
//              the directory a host names, written once at load with verified bytes and read back
//              into page-aligned memory, and gone from the filesystem the moment the process that
//              made it is.
// Example: let mut spill = SpillFile::create(directory, bytes)?;
// =============================================================================

//! **Why an unnamed file, and why no write-ahead log, no AEAD and no crypto-erase.**
//!
//! ADR-0040 and the ADR-0016 amendment: the weights are public, immutable and verified leaf by
//! leaf as the load writes them (ADR-0035; a mismatch poisons the load, and staging checks every
//! leaf again); a copy of them on disk is never mutated, never read across a crash and
//! holds nothing a tenant said. `O_TMPFILE` makes the file with no name, so no reader can find it
//! and the kernel frees its blocks when the last descriptor closes — at exit, or at `kill -9`.
//! What the storage rules of `CLAUDE.md` protect is kept, and stronger: every staged read is
//! compared leaf by leaf with the manifest before a device may read it (`kernels/tiers.rs`).
//!
//! **Unbuffered both ways.** The file is opened `O_DIRECT` where the filesystem allows it, so a
//! model-sized stream neither fills nor evicts the page cache, and every read is served by the
//! drive. `O_DIRECT` wants page-aligned memory, offsets and lengths: units start on a page of the
//! file ([`SPILL_PAGE`]), reads cover whole pages, and a write
//! whose ends fall inside a page reads that page back, patches it and writes it whole. A filesystem
//! that refuses `O_DIRECT` gets the same file buffered: that is a performance hint and never a
//! gate (ADR-0030).
//!
//! **No copy-on-write, from the directory.** On btrfs a file created in a directory marked `+C`
//! (`chattr +C`) inherits `NOCOW`, which skips the data checksum and the compression a mount may
//! apply — both paid on every streamed read otherwise. Nothing asks it of the file itself: the
//! flag is the operator's to set on the spill directory, a performance hint that gates nothing
//! (ADR-0030), and this crate sends no ioctl.
//!
//! **macOS has no `O_TMPFILE`**: there the file is made under a fresh name and unlinked before it is
//! used, which leaves the same nameless file, buffered.

use std::fs::{File, OpenOptions};
use std::io;

/// Positional file I/O where `std::os::unix::fs::FileExt` does not exist: the same words over
/// `seek_read` and `seek_write`, which move a cursor that nothing here reads.
#[cfg(windows)]
#[allow(dead_code)]
mod positional {
    use std::fs::File;
    use std::io;
    use std::os::windows::fs::FileExt as WindowsFileExt;

    pub(crate) trait SpillFileExt {
        fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<usize>;
        fn write_at(&self, buffer: &[u8], offset: u64) -> io::Result<usize>;

        fn read_exact_at(&self, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
            while !buffer.is_empty() {
                match self.read_at(buffer, offset) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                    Ok(read) => {
                        buffer = buffer.split_at_mut(read).1;
                        offset += read as u64;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }

        fn write_all_at(&self, mut buffer: &[u8], mut offset: u64) -> io::Result<()> {
            while !buffer.is_empty() {
                match self.write_at(buffer, offset) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
                    Ok(written) => {
                        buffer = buffer.split_at(written).1;
                        offset += written as u64;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }
    }

    impl SpillFileExt for File {
        fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
            self.seek_read(buffer, offset)
        }
        fn write_at(&self, buffer: &[u8], offset: u64) -> io::Result<usize> {
            self.seek_write(buffer, offset)
        }
    }
}
#[cfg(windows)]
use positional::SpillFileExt as FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The page every read and every write of the spill file is aligned to.
pub const SPILL_PAGE: u64 = tenta_placement_host::SPILL_PAGE;

/// `O_TMPFILE` on Linux: `__O_TMPFILE | O_DIRECTORY`, whose `O_DIRECTORY` differs by architecture.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_TMPFILE: i32 = 0o2020_0000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_TMPFILE: i32 = 0o2004_0000;
/// `O_DIRECT` on Linux, which differs by architecture too.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_DIRECT: i32 = 0o4_0000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o20_0000;
// Another Linux architecture has other values for both flags; a guess would open some other mode.
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
compile_error!("the spill file's O_TMPFILE and O_DIRECT values are written for x86_64 and aarch64");

/// **Bytes at a page-aligned address**, for an unbuffered read or write.
///
/// Safe code throughout: a vector one page longer than asked and the window inside it that starts
/// on a page, found with `align_offset`. Nothing here is a raw allocation.
pub struct AlignedBytes {
    storage: Vec<u8>,
    start: usize,
    length: usize,
}

impl AlignedBytes {
    /// `length` zero bytes on a page boundary.
    pub fn zeroed(length: usize) -> io::Result<Self> {
        let page = SPILL_PAGE as usize;
        let storage = vec![
            0_u8;
            length.checked_add(page).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "an aligned buffer past a word")
            })?
        ];
        let start = storage.as_ptr().align_offset(page);
        if start >= page {
            return Err(io::Error::other(
                "no page boundary inside an aligned buffer",
            ));
        }
        Ok(Self {
            storage,
            start,
            length,
        })
    }

    /// The buffer's bytes.
    pub fn bytes(&self) -> &[u8] {
        self.storage
            .get(self.start..self.start + self.length)
            .unwrap_or_default()
    }

    /// The buffer's bytes, to write into.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let (start, length) = (self.start, self.length);
        self.storage
            .get_mut(start..start + length)
            .unwrap_or_default()
    }
}

/// **One process's spill file**, unnamed, in the directory a host named.
pub struct SpillFile {
    file: File,
    /// Whether the file was opened `O_DIRECT`. Descriptive: the reads and writes below are correct
    /// either way.
    direct: bool,
    /// The file's length, a whole number of pages.
    length: u64,
    /// The page a partial write reads back and patches.
    edge: AlignedBytes,
}

impl std::fmt::Debug for SpillFile {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SpillFile")
            .field("direct", &self.direct)
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

impl SpillFile {
    /// **Makes the file**, `length` bytes long and sparse, in `directory`, or refuses: a directory
    /// the process cannot make an unnamed file in is refused and no other is tried (ADR-0040).
    pub fn create(directory: &Path, length: u64) -> io::Result<Self> {
        let (file, direct) = open_unnamed(directory)?;
        let length = length.div_ceil(SPILL_PAGE).saturating_mul(SPILL_PAGE);
        file.set_len(length).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("the spill file could not be sized to {length} bytes: {error}"),
            )
        })?;
        Ok(Self {
            file,
            direct,
            length,
            edge: AlignedBytes::zeroed(SPILL_PAGE as usize)?,
        })
    }

    /// Whether the file is read and written unbuffered.
    pub const fn direct(&self) -> bool {
        self.direct
    }

    /// The file's length.
    pub const fn length(&self) -> u64 {
        self.length
    }

    /// **Writes `bytes` at `position`**, a whole page at a time: an end that falls inside a page
    /// reads that page back first, so the bytes of whatever was written beside it survive.
    pub fn write_at(&mut self, position: u64, bytes: &[u8]) -> io::Result<()> {
        let end = position
            .checked_add(bytes.len() as u64)
            .filter(|end| *end <= self.length)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "a spill write of {} bytes at {position} runs past a file of {}",
                        bytes.len(),
                        self.length
                    ),
                )
            })?;
        if !self.direct {
            return self.file.write_all_at(bytes, position);
        }
        let first = position - position % SPILL_PAGE;
        let last = end.div_ceil(SPILL_PAGE) * SPILL_PAGE;
        let span = usize::try_from(last - first).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "a spill write past a word")
        })?;
        let mut buffer = AlignedBytes::zeroed(span)?;
        let page = SPILL_PAGE as usize;
        if !position.is_multiple_of(SPILL_PAGE) {
            self.read_page(first)?;
            buffer
                .bytes_mut()
                .get_mut(..page)
                .unwrap_or_default()
                .copy_from_slice(self.edge.bytes());
        }
        if end % SPILL_PAGE != 0
            && (last - SPILL_PAGE != first || position.is_multiple_of(SPILL_PAGE))
        {
            self.read_page(last - SPILL_PAGE)?;
            buffer
                .bytes_mut()
                .get_mut(span - page..)
                .unwrap_or_default()
                .copy_from_slice(self.edge.bytes());
        }
        let at = (position - first) as usize;
        buffer
            .bytes_mut()
            .get_mut(at..at + bytes.len())
            .ok_or_else(|| io::Error::other("a spill write outside its own buffer"))?
            .copy_from_slice(bytes);
        self.file.write_all_at(buffer.bytes(), first)
    }

    /// Reads the page at `position` into the edge buffer.
    fn read_page(&mut self, position: u64) -> io::Result<()> {
        let edge = self.edge.bytes_mut();
        read_whole(&self.file, edge, position)
    }

    /// **Reads `into.len()` bytes at `position`** — both whole pages when the file is unbuffered —
    /// on up to `threads` threads at once, each a disjoint run of whole pages, so a layer-sized read
    /// keeps the drive's queue full (the NVMe tier's design, §3.1).
    pub fn read_at(&self, position: u64, into: &mut [u8], threads: usize) -> io::Result<()> {
        let length = into.len() as u64;
        if position
            .checked_add(length)
            .is_none_or(|end| end > self.length)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a spill read of {length} bytes at {position} runs past a file of {}",
                    self.length
                ),
            ));
        }
        if self.direct
            && (!position.is_multiple_of(SPILL_PAGE) || !length.is_multiple_of(SPILL_PAGE))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an unbuffered spill read is whole pages at a page",
            ));
        }
        let pages = length.div_ceil(SPILL_PAGE).max(1);
        let threads = u64::try_from(threads.max(1)).unwrap_or(1).min(pages);
        let per = pages.div_ceil(threads) * SPILL_PAGE;
        let per = usize::try_from(per).unwrap_or(usize::MAX);
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for (index, part) in into.chunks_mut(per.max(1)).enumerate() {
                let at = position + (index * per) as u64;
                let file = &self.file;
                workers.push(scope.spawn(move || read_whole(file, part, at)));
            }
            workers.into_iter().try_for_each(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|_| Err(io::Error::other("a spill reader panicked")))
            })
        })
    }
}

/// **One process's unnamed file read and written through the system's file cache**, any range at
/// any offset, from any thread: the key/value disk tier's file (ADR-0069's B2, `tenta_pool_runtime::kv_disk`).
/// Unnamed as [`SpillFile`] is, so no reader can find it and its blocks are freed when the process
/// closes it; **buffered**, because its blocks are of any size and are written and read where the
/// device holds them, at no page boundary. What it holds is sealed by its caller.
#[derive(Debug)]
pub struct CachedSpillFile {
    file: File,
    length: u64,
}

impl CachedSpillFile {
    /// **Makes the file**, `length` bytes long and sparse, in `directory`, or refuses (no other
    /// directory is tried).
    ///
    /// # Errors
    /// A directory the process cannot make an unnamed file in, or a length the filesystem refuses.
    pub fn create(directory: &Path, length: u64) -> io::Result<Self> {
        let file = open_unnamed_cached(directory)?;
        file.set_len(length).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("the key/value disk file could not be sized to {length} bytes: {error}"),
            )
        })?;
        Ok(Self { file, length })
    }

    /// The file's length.
    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }

    fn within(&self, position: u64, bytes: usize, what: &str) -> io::Result<()> {
        if position
            .checked_add(bytes as u64)
            .is_none_or(|end| end > self.length)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a disk {what} of {bytes} bytes at {position} runs past a file of {}",
                    self.length
                ),
            ));
        }
        Ok(())
    }

    /// **Writes `bytes` at `position`.**
    ///
    /// # Errors
    /// A range past the file, or the system's refusal.
    pub fn write_at(&self, position: u64, bytes: &[u8]) -> io::Result<()> {
        self.within(position, bytes.len(), "write")?;
        self.file.write_all_at(bytes, position)
    }

    /// **Reads `into.len()` bytes at `position`.**
    ///
    /// # Errors
    /// A range past the file, or the system's refusal.
    pub fn read_at(&self, position: u64, into: &mut [u8]) -> io::Result<()> {
        self.within(position, into.len(), "read")?;
        read_whole(&self.file, into, position)
    }

    /// **The file, lent for a read-only shared mapping** of its [`Self::length`] bytes: the borrow
    /// ends with the file, so whoever maps it unmaps before the file is dropped. The mapping reads
    /// the system's file cache, the pages [`Self::write_at`] writes, with no second copy.
    #[cfg(unix)]
    #[must_use]
    pub fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        std::os::fd::AsFd::as_fd(&self.file)
    }
}

/// The unnamed file of [`CachedSpillFile`]: `O_TMPFILE` without `O_DIRECT` on Linux.
#[cfg(target_os = "linux")]
fn open_unnamed_cached(directory: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(O_TMPFILE)
        .open(directory)
        .map_err(|error| refused_directory(directory, error))
}

/// The unnamed file of [`CachedSpillFile`] where [`open_unnamed`] is buffered already.
#[cfg(not(target_os = "linux"))]
fn open_unnamed_cached(directory: &Path) -> io::Result<File> {
    open_unnamed(directory).map(|(file, _)| file)
}

/// **An unnamed file in `directory`, unbuffered where the filesystem allows it** (Linux):
/// `O_TMPFILE`, so the file never has a name, and `O_DIRECT`, falling back to the same file buffered
/// on a filesystem that refuses unbuffered I/O (`EINVAL`).
#[cfg(target_os = "linux")]
fn open_unnamed(directory: &Path) -> io::Result<(File, bool)> {
    use std::os::unix::fs::OpenOptionsExt;
    let open = |flags: i32| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(O_TMPFILE | flags)
            .open(directory)
    };
    match open(O_DIRECT) {
        Ok(file) => Ok((file, true)),
        // A filesystem that has no unbuffered I/O still takes the file; anything else is the
        // directory's refusal and is said with its path.
        Err(error) if error.raw_os_error() == Some(22) => Ok((
            open(0).map_err(|error| refused_directory(directory, error))?,
            false,
        )),
        Err(error) => Err(refused_directory(directory, error)),
    }
}

/// **The same file where there is no `O_TMPFILE`** (macOS): made under a fresh, unpredictable
/// name — a SHA-256 of the process, the time, a counter and an address — with `O_CREAT | O_EXCL`
/// (which follows no symbolic link), readable and writable by its owner alone, and unlinked before
/// it is handed back. As on Linux, no reader can find it and its blocks are freed when the process
/// closes it, at exit or at `kill -9`. A name someone else already made is passed over for another
/// (eight tries); a file whose unlink fails is not handed back, and its unlink is tried once more
/// after it is closed. Buffered: the page cache is a performance question, never a gate (ADR-0030).
/// **The same file on Windows**: made under a fresh name with `CREATE_NEW` and
/// `FILE_FLAG_DELETE_ON_CLOSE`, so it is removed when the last handle closes, at exit or when the
/// process is killed; the default ACL of the directory's owner applies and no other process may open
/// it (share mode zero). Buffered.
#[cfg(windows)]
fn open_unnamed(directory: &Path) -> io::Result<(File, bool)> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0100;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut last = None;
    for _ in 0..8 {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        let path = directory.join(format!(
            ".tentaforge-spill-{}-{}-{now:x}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(0)
            .attributes(FILE_ATTRIBUTE_TEMPORARY)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
            .open(&path)
        {
            Ok(file) => return Ok((file, false)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => last = Some(error),
            Err(error) => return Err(refused_directory(directory, error)),
        }
    }
    Err(refused_directory(
        directory,
        last.unwrap_or_else(|| io::Error::from(io::ErrorKind::AlreadyExists)),
    ))
}

#[cfg(all(unix, not(target_os = "linux")))]
fn open_unnamed(directory: &Path) -> io::Result<(File, bool)> {
    use sha2::Digest as _;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut last = None;
    for _ in 0..8 {
        let mut hasher = sha2::Sha256::new();
        hasher.update(std::process::id().to_le_bytes());
        hasher.update(NEXT.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        hasher.update(now.to_le_bytes());
        hasher.update((std::ptr::from_ref(&last) as usize).to_le_bytes());
        let name: String = hasher
            .finalize()
            .iter()
            .take(16)
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let path = directory.join(format!(".tentaforge-spill-{name}"));
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                last = Some(error);
                continue;
            }
            Err(error) => return Err(refused_directory(directory, error)),
        };
        if let Err(error) = std::fs::remove_file(&path) {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return Err(refused_directory(directory, error));
        }
        return Ok((file, false));
    }
    Err(refused_directory(
        directory,
        last.unwrap_or_else(|| io::Error::other("no fresh name was found")),
    ))
}

/// The refusal of a directory that would not take the spill file, with its path.
fn refused_directory(directory: &Path, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!(
            "the spill directory {} refused an unnamed file: {error}",
            directory.display()
        ),
    )
}

/// Reads exactly `into.len()` bytes at `position`, or refuses a short read by name: the file is
/// sized at creation, so a short read is a fault and never the end of the data.
fn read_whole(file: &File, into: &mut [u8], position: u64) -> io::Result<()> {
    let mut done = 0;
    while done < into.len() {
        let slice = into.get_mut(done..).unwrap_or_default();
        match file.read_at(slice, position + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "the spill file ended {done} bytes into a read of {} at {position}",
                        into.len()
                    ),
                ));
            }
            Ok(read) => done += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
