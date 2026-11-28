// =============================================================================
// File: cursor.rs
// Description: The one window cursor of the synchronous image words (ABI 28 group 30 and ABI 49 group 43; ADR-0069 step 3, slice 3d's crate half): an image read out window by window from its parts in order (copy_window) and written back window by window into them (write_window), moved from AMD's plugin/transfer_image.rs byte for byte, and the in-order receive of an import's windows (ImportWindows: the key a window must name, the image's length, the bytes received), the rule AMD's group 30 and 43 imports and NVIDIA's group 43 import each wrote out.
// Example: let mut cursor = ImportWindows::open((slot, positions), image_bytes); let offset = cursor.take(&key, image_bytes, offset, len).ok_or(..)?;
// =============================================================================

//! **One cursor, three words.** Group 30's `export_prefix` and group 43's `export_seat` read an
//! image's window from its parts (the header, then each card's part) in order; their imports write
//! a window back into the parts. Every import takes its windows in order: the first at offset zero
//! opens the cursor, each later one must name the same seat and image and start where the last
//! ended, and none may run past the image. The cursor knows nothing of where the parts are (AMD's
//! banks, NVIDIA's host buffer): `read` and `write` are the device's.
//!
//! **What moved, byte for byte**: AMD's `transfer_image::copy_window` and `write_window` (their
//! `io::Error` texts unchanged); the in-order rule of AMD's `LoadedModel::import_window` and
//! `seat_images` import and NVIDIA's `seat_image` import (the same five comparisons each).

use std::io;

/// **Copies the window of an image starting at `offset` into `destination`** from its parts in
/// order — the header first, then each card's part — asking `read(part, at, into)` for each piece.
/// Refused when the window runs past the parts.
///
/// # Errors
/// A window past the parts, a part `read` refuses, or a window not filled.
pub fn copy_window(
    parts: &[usize],
    offset: u64,
    destination: &mut [u8],
    mut read: impl FnMut(usize, usize, &mut [u8]) -> io::Result<()>,
) -> io::Result<()> {
    let total: u64 = parts.iter().map(|part| *part as u64).sum();
    let end = offset
        .checked_add(destination.len() as u64)
        .filter(|end| *end <= total)
        .ok_or_else(|| io::Error::other("a transfer window runs past its image"))?;
    let mut start = 0_u64;
    let mut written = 0_usize;
    for (index, part) in parts.iter().enumerate() {
        let part_end = start + *part as u64;
        let from = offset.max(start);
        let to = end.min(part_end);
        if from < to {
            let length = usize::try_from(to - from).map_err(io::Error::other)?;
            let at = usize::try_from(from - start).map_err(io::Error::other)?;
            let into = destination
                .get_mut(written..written + length)
                .ok_or_else(|| io::Error::other("a transfer window out of its buffer"))?;
            read(index, at, into)?;
            written += length;
        }
        start = part_end;
    }
    if written != destination.len() {
        return Err(io::Error::other("a transfer window was not filled"));
    }
    Ok(())
}

/// **Writes the window `source` of an image starting at `offset` into its parts** — the header
/// first, then each card's part — handing `write(part, at, from)` each piece. The inverse of
/// [`copy_window`]; refused when the window runs past the parts.
///
/// # Errors
/// A window past the parts, a part `write` refuses, or a window not consumed.
pub fn write_window(
    parts: &[usize],
    offset: u64,
    source: &[u8],
    mut write: impl FnMut(usize, usize, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let total: u64 = parts.iter().map(|part| *part as u64).sum();
    let end = offset
        .checked_add(source.len() as u64)
        .filter(|end| *end <= total)
        .ok_or_else(|| io::Error::other("a transfer window runs past its image"))?;
    let mut start = 0_u64;
    let mut read = 0_usize;
    for (index, part) in parts.iter().enumerate() {
        let part_end = start + *part as u64;
        let from = offset.max(start);
        let to = end.min(part_end);
        if from < to {
            let length = usize::try_from(to - from).map_err(io::Error::other)?;
            let at = usize::try_from(from - start).map_err(io::Error::other)?;
            let piece = source
                .get(read..read + length)
                .ok_or_else(|| io::Error::other("a transfer window out of its buffer"))?;
            write(index, at, piece)?;
            read += length;
        }
        start = part_end;
    }
    if read != source.len() {
        return Err(io::Error::other("a transfer window was not consumed"));
    }
    Ok(())
}

/// **An import's windows received in order** (group 30's prefix import, group 43's seat import):
/// the key every window must name (AMD's prefix: the slot and positions; a seat image: the slot and
/// range), the image's whole length, and the bytes received so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportWindows<K> {
    pub key: K,
    pub image_bytes: u64,
    pub received: u64,
}

impl<K: PartialEq> ImportWindows<K> {
    /// **The cursor the window at offset zero opens**, nothing received.
    #[must_use]
    pub const fn open(key: K, image_bytes: u64) -> Self {
        Self {
            key,
            image_bytes,
            received: 0,
        }
    }

    /// **Whether a window of `len` bytes at `offset` follows**: the same key and image, starting
    /// where the last ended, not past the image.
    #[must_use]
    pub fn follows(&self, key: &K, image_bytes: u64, offset: u64, len: u64) -> bool {
        self.key == *key
            && self.image_bytes == image_bytes
            && self.received == offset
            && offset
                .checked_add(len)
                .is_some_and(|end| end <= self.image_bytes)
    }

    /// **Takes the window that follows**, answering its offset; `None` (nothing taken) for one that
    /// does not.
    pub fn take(&mut self, key: &K, image_bytes: u64, offset: u64, len: u64) -> Option<u64> {
        if !self.follows(key, image_bytes, offset, len) {
            return None;
        }
        self.received += len;
        Some(offset)
    }

    /// Whether every byte of the image was received.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.received == self.image_bytes
    }
}
