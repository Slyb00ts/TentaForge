// =============================================================================
// File: unzip.rs
// Description: Takes ONE named member out of a zip archive the catalogue pinned, strictly: no zip64, stored or deflate only, the length the pin says, nothing the archive names used as a path.
// Example: extract_member(&archive, "det_500m.onnx", 2_524_817)?
// =============================================================================

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::PullRefusal;

/// The most uncompressed bytes a member may have.
const MEMBER_LIMIT: u64 = 256 << 20;
/// The most bytes the central directory may take.
const DIRECTORY_LIMIT: u64 = 4 << 20;

fn bad(archive: &Path, why: &str) -> PullRefusal {
    PullRefusal::Io(format!("{}: {why}", archive.display()))
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// **The bytes of member `member` of the zip at `archive`**, whose uncompressed length must be exactly `expected`. The member is found in the central directory by its exact
/// name; a zip64 archive, a method other than stored (0) or deflate (8), a length that differs from `expected` (before anything is inflated: this is what stops a bomb) and
/// a body that inflates to anything else are refused. The caller verifies the SHA-256.
///
/// # Errors
/// [`PullRefusal::Io`] naming the archive and the reason.
pub fn extract_member(archive: &Path, member: &str, expected: u64) -> Result<Vec<u8>, PullRefusal> {
    if expected == 0 || expected > MEMBER_LIMIT {
        return Err(bad(archive, "the member's pinned length is out of range"));
    }
    let mut file = File::open(archive).map_err(PullRefusal::from)?;
    let length = file.metadata().map_err(PullRefusal::from)?.len();
    // the end-of-central-directory record is in the last 64 KiB + 22 bytes
    let tail_len = length.min(65_557);
    file.seek(SeekFrom::Start(length - tail_len))
        .map_err(PullRefusal::from)?;
    let mut tail = vec![0_u8; usize::try_from(tail_len).unwrap_or(0)];
    file.read_exact(&mut tail).map_err(PullRefusal::from)?;
    let eocd = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&at| tail.get(at..at + 4) == Some(&[0x50, 0x4b, 0x05, 0x06]))
        .ok_or_else(|| bad(archive, "no end-of-central-directory record"))?;
    let entries = u16_at(&tail, eocd + 10).ok_or_else(|| bad(archive, "a short end record"))?;
    let directory_size =
        u32_at(&tail, eocd + 12).ok_or_else(|| bad(archive, "a short end record"))?;
    let directory_at =
        u32_at(&tail, eocd + 16).ok_or_else(|| bad(archive, "a short end record"))?;
    if entries == 0xFFFF || directory_size == u32::MAX || directory_at == u32::MAX {
        return Err(bad(archive, "zip64 archives are not read"));
    }
    if u64::from(directory_size) > DIRECTORY_LIMIT
        || u64::from(directory_at) + u64::from(directory_size) > length
    {
        return Err(bad(archive, "the central directory is out of range"));
    }
    file.seek(SeekFrom::Start(u64::from(directory_at)))
        .map_err(PullRefusal::from)?;
    let mut directory = vec![0_u8; directory_size as usize];
    file.read_exact(&mut directory).map_err(PullRefusal::from)?;
    // walk the entries for the exact name
    let mut at = 0_usize;
    let mut found = None;
    for _ in 0..entries {
        if directory.get(at..at + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(bad(archive, "a broken central directory"));
        }
        let (
            Some(method),
            Some(compressed),
            Some(size),
            Some(name_len),
            Some(extra_len),
            Some(comment_len),
            Some(local),
        ) = (
            u16_at(&directory, at + 10),
            u32_at(&directory, at + 20),
            u32_at(&directory, at + 24),
            u16_at(&directory, at + 28),
            u16_at(&directory, at + 30),
            u16_at(&directory, at + 32),
            u32_at(&directory, at + 42),
        )
        else {
            return Err(bad(archive, "a short central directory entry"));
        };
        let name = directory
            .get(at + 46..at + 46 + usize::from(name_len))
            .ok_or_else(|| bad(archive, "a short central directory entry"))?;
        if name == member.as_bytes() {
            found = Some((method, compressed, size, local));
            break;
        }
        at += 46 + usize::from(name_len) + usize::from(extra_len) + usize::from(comment_len);
    }
    let (method, compressed, size, local) =
        found.ok_or_else(|| bad(archive, &format!("no member named `{member}`")))?;
    if u64::from(size) != expected {
        return Err(bad(
            archive,
            &format!("`{member}` is {size} bytes and its pin says {expected}"),
        ));
    }
    if method != 0 && method != 8 {
        return Err(bad(archive, "only stored and deflated members are read"));
    }
    if u64::from(compressed) > expected.saturating_mul(2) + 1024 || u64::from(compressed) > length {
        return Err(bad(
            archive,
            "the member's compressed length is out of range",
        ));
    }
    file.seek(SeekFrom::Start(u64::from(local)))
        .map_err(PullRefusal::from)?;
    let mut header = [0_u8; 30];
    file.read_exact(&mut header).map_err(PullRefusal::from)?;
    if header.get(..4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
        return Err(bad(archive, "a broken local header"));
    }
    let skip =
        u64::from(u16_at(&header, 26).unwrap_or(0)) + u64::from(u16_at(&header, 28).unwrap_or(0));
    file.seek(SeekFrom::Current(i64::try_from(skip).unwrap_or(0)))
        .map_err(PullRefusal::from)?;
    let mut data = vec![0_u8; compressed as usize];
    file.read_exact(&mut data).map_err(PullRefusal::from)?;
    let body = if method == 0 {
        data
    } else {
        miniz_oxide::inflate::decompress_to_vec_with_limit(
            &data,
            usize::try_from(expected).unwrap_or(0),
        )
        .map_err(|_| bad(archive, "the member does not inflate to its pinned length"))?
    };
    if body.len() as u64 != expected {
        return Err(bad(archive, "the member is not its pinned length"));
    }
    Ok(body)
}
