// =============================================================================
// File: npz.rs
// Description: Explicit bounded source-byte Deflate materialization for the original NPZ container grammar.
// Example: decode_deflate(compressed, declared_length, &mut budget)?
// =============================================================================

use miniz_oxide::inflate::stream::{InflateState, inflate};
use miniz_oxide::{DataFormat, MZFlush, MZStatus};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpzLimits {
    pub entries: u64,
    pub metadata_bytes: u64,
    pub name_bytes: u64,
    pub compressed_bytes: u64,
    pub uncompressed_bytes: u64,
    pub decoder_calls: u64,
    pub decoder_work_bytes: u64,
    pub scratch_bytes: u64,
}
impl Default for NpzLimits {
    fn default() -> Self {
        Self {
            entries: 4096,
            metadata_bytes: 64 << 20,
            name_bytes: 16 << 20,
            compressed_bytes: 1 << 30,
            uncompressed_bytes: 1 << 30,
            decoder_calls: 2_000_000,
            decoder_work_bytes: 4 << 30,
            scratch_bytes: 256 << 10,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NpzUsage {
    pub entries: u64,
    pub metadata_bytes: u64,
    pub compressed_bytes: u64,
    pub uncompressed_bytes: u64,
    pub decoder_calls: u64,
    pub decoder_work_bytes: u64,
}
#[derive(Debug)]
pub struct NpzBudget {
    limits: NpzLimits,
    usage: NpzUsage,
}
impl NpzBudget {
    pub fn new(limits: NpzLimits) -> Result<Self, Error> {
        if limits.name_bytes > limits.metadata_bytes {
            return Err(Error::Configuration);
        }
        Ok(Self {
            limits,
            usage: NpzUsage::default(),
        })
    }
    pub const fn usage(&self) -> NpzUsage {
        self.usage
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Configuration,
    Limit(&'static str),
    Overflow,
    Allocation,
    Truncated,
    Deflate,
    NoProgress,
    PayloadLength,
    TrailingCompressedBytes,
    Signature,
    Directory,
    Unsupported(&'static str),
    Name,
    DuplicateKey,
    Substitution,
    Overlap,
    Crc,
    Npy(crate::npy::Error),
}
impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "NPZ source refusal: {self:?}")
    }
}
impl std::error::Error for Error {}

fn charged(current: u64, count: u64, limit: u64, name: &'static str) -> Result<u64, Error> {
    let next = current.checked_add(count).ok_or(Error::Overflow)?;
    if next > limit {
        return Err(Error::Limit(name));
    }
    Ok(next)
}

#[cfg(test)]
thread_local! {
    static RESERVED_OUTPUT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MEMBER_CAPACITY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MEMBER_ITEMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COPIED_OUTPUT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn decode_deflate(
    source: &[u8],
    declared: u64,
    budget: &mut NpzBudget,
) -> Result<Vec<u8>, Error> {
    let compressed = charged(
        budget.usage.compressed_bytes,
        source.len() as u64,
        budget.limits.compressed_bytes,
        "compressed bytes",
    )?;
    let uncompressed = charged(
        budget.usage.uncompressed_bytes,
        declared,
        budget.limits.uncompressed_bytes,
        "uncompressed bytes",
    )?;
    let length = usize::try_from(declared).map_err(|_| Error::Overflow)?;
    let scratch = std::mem::size_of::<InflateState>()
        .checked_add(4096)
        .ok_or(Error::Overflow)?;
    if scratch as u64 > budget.limits.scratch_bytes {
        return Err(Error::Limit("decoder scratch"));
    }
    if budget.usage.decoder_calls >= budget.limits.decoder_calls {
        return Err(Error::Limit("decoder calls"));
    }
    let first_work = source
        .len()
        .min(1024)
        .checked_add(length.clamp(1, 4096))
        .ok_or(Error::Overflow)?;
    charged(
        budget.usage.decoder_work_bytes,
        first_work as u64,
        budget.limits.decoder_work_bytes,
        "decoder work bytes",
    )?;
    budget.usage.compressed_bytes = compressed;
    budget.usage.uncompressed_bytes = uncompressed;
    let mut output = Vec::new();
    output
        .try_reserve_exact(length)
        .map_err(|_| Error::Allocation)?;
    #[cfg(test)]
    RESERVED_OUTPUT.with(|value| value.set(value.get() + output.capacity()));
    let mut state = InflateState::new_boxed(DataFormat::Raw);
    let mut scratch = [0_u8; 4096];
    let mut input_at = 0_usize;
    loop {
        let calls = charged(
            budget.usage.decoder_calls,
            1,
            budget.limits.decoder_calls,
            "decoder calls",
        )?;
        let input_end = input_at
            .checked_add(1024)
            .ok_or(Error::Overflow)?
            .min(source.len());
        let remaining = length
            .checked_sub(output.len())
            .ok_or(Error::PayloadLength)?;
        let output_window = remaining.clamp(1, scratch.len());
        let work = (input_end - input_at)
            .checked_add(output_window)
            .ok_or(Error::Overflow)?;
        let work = charged(
            budget.usage.decoder_work_bytes,
            work as u64,
            budget.limits.decoder_work_bytes,
            "decoder work bytes",
        )?;
        budget.usage.decoder_calls = calls;
        budget.usage.decoder_work_bytes = work;
        let result = inflate(
            &mut state,
            source.get(input_at..input_end).ok_or(Error::Truncated)?,
            scratch.get_mut(..output_window).ok_or(Error::Overflow)?,
            MZFlush::None,
        );
        if result.bytes_consumed > input_end - input_at || result.bytes_written > output_window {
            return Err(Error::Deflate);
        }
        input_at = input_at
            .checked_add(result.bytes_consumed)
            .ok_or(Error::Overflow)?;
        if result.bytes_written > remaining {
            return Err(Error::PayloadLength);
        }
        output.extend_from_slice(scratch.get(..result.bytes_written).ok_or(Error::Overflow)?);
        #[cfg(test)]
        COPIED_OUTPUT.with(|value| value.set(value.get() + result.bytes_written));
        match result.status {
            Ok(MZStatus::StreamEnd) => {
                if input_at != source.len() {
                    return Err(Error::TrailingCompressedBytes);
                }
                if output.len() != length {
                    return Err(Error::PayloadLength);
                }
                return Ok(output);
            }
            Ok(MZStatus::Ok) => {}
            _ => {
                return Err(if input_at == source.len() {
                    Error::Truncated
                } else {
                    Error::Deflate
                });
            }
        }
        if result.bytes_consumed == 0 && result.bytes_written == 0 {
            return Err(Error::NoProgress);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn budget(output: u64) -> NpzBudget {
        NpzBudget::new(NpzLimits {
            uncompressed_bytes: output,
            ..NpzLimits::default()
        })
        .expect("policy")
    }
    #[test]
    fn actual_output_reservation_and_copy_stop_before_aggregate_refusal() {
        let source = [1, 4, 0, 251, 255, 1, 2, 3, 4];
        RESERVED_OUTPUT.with(|value| value.set(0));
        COPIED_OUTPUT.with(|value| value.set(0));
        let mut limited = budget(4);
        assert_eq!(
            decode_deflate(&source, 4, &mut limited),
            Ok(vec![1, 2, 3, 4])
        );
        assert_eq!(
            decode_deflate(&source, 4, &mut limited),
            Err(Error::Limit("uncompressed bytes")),
            "actual reserved={} copied={}",
            RESERVED_OUTPUT.with(std::cell::Cell::get),
            COPIED_OUTPUT.with(std::cell::Cell::get)
        );
        RESERVED_OUTPUT.with(|value| assert_eq!(value.get(), 4));
        COPIED_OUTPUT.with(|value| assert_eq!(value.get(), 4));
        for limits in [
            NpzLimits {
                decoder_calls: 0,
                ..NpzLimits::default()
            },
            NpzLimits {
                decoder_work_bytes: 0,
                ..NpzLimits::default()
            },
            NpzLimits {
                scratch_bytes: 0,
                ..NpzLimits::default()
            },
        ] {
            RESERVED_OUTPUT.with(|value| value.set(0));
            COPIED_OUTPUT.with(|value| value.set(0));
            assert!(
                decode_deflate(&source, 4, &mut NpzBudget::new(limits).expect("policy")).is_err()
            );
            RESERVED_OUTPUT.with(|value| assert_eq!(value.get(), 0));
            COPIED_OUTPUT.with(|value| assert_eq!(value.get(), 0));
        }
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;
    fn budget() -> NpzBudget {
        NpzBudget::new(NpzLimits::default()).expect("policy")
    }
    #[test]
    fn empty_short_long_trailing_and_truncated_raw_streams_have_exact_refusals() {
        assert_eq!(decode_deflate(&[3, 0], 0, &mut budget()), Ok(vec![]));
        let source = [1, 4, 0, 251, 255, 1, 2, 3, 4];
        assert_eq!(
            decode_deflate(&source, 3, &mut budget()),
            Err(Error::PayloadLength)
        );
        assert_eq!(
            decode_deflate(&source, 5, &mut budget()),
            Err(Error::PayloadLength)
        );
        let mut trailing = source.to_vec();
        trailing.push(0);
        assert_eq!(
            decode_deflate(&trailing, 4, &mut budget()),
            Err(Error::TrailingCompressedBytes)
        );
        for cut in 0..source.len() {
            assert_eq!(
                decode_deflate(
                    source.get(..cut).expect("actual truncation boundary"),
                    4,
                    &mut budget()
                ),
                Err(Error::Truncated),
                "cut={cut}"
            );
        }
        let mut policy = NpzBudget::new(NpzLimits {
            decoder_calls: 1,
            ..NpzLimits::default()
        })
        .expect("policy");
        assert_eq!(decode_deflate(&[3, 0], 0, &mut policy), Ok(vec![]));
        assert_eq!(
            decode_deflate(&[3, 0], 0, &mut policy),
            Err(Error::Limit("decoder calls"))
        );
    }

    /// **A stream that inflates past its declared length is stopped at the length** (TF-P02-079
    /// MLX review, mutation M7c): a four-byte stored block declared 0, 1, 2 or 3 bytes long is
    /// refused as `PayloadLength` with exactly the declared bytes reserved and copied, never the
    /// byte past them.
    ///
    /// Mutation caught: removing the overrun check (`bytes_written > remaining`). The final length
    /// check still refuses then, so the refusal alone could not tell; the copy counter can: the
    /// overrunning byte is copied, past the reservation, before the refusal.
    #[test]
    fn an_overrunning_stream_copies_nothing_past_its_declared_length() {
        let source = [1, 4, 0, 251, 255, 1, 2, 3, 4];
        for declared in 0..4_u64 {
            RESERVED_OUTPUT.with(|value| value.set(0));
            COPIED_OUTPUT.with(|value| value.set(0));
            assert_eq!(
                decode_deflate(&source, declared, &mut budget()),
                Err(Error::PayloadLength),
                "declared {declared}"
            );
            RESERVED_OUTPUT.with(|value| assert_eq!(value.get() as u64, declared));
            COPIED_OUTPUT.with(|value| assert_eq!(value.get() as u64, declared));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpzEntry {
    name: String,
    key: String,
    method: u16,
    crc: u32,
    uncompressed_bytes: u64,
    data_range: std::ops::Range<usize>,
    record_range: std::ops::Range<usize>,
}
#[derive(Debug)]
pub struct NpzDirectory<'a> {
    source: &'a [u8],
    entries: Vec<NpzEntry>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum MemberBytes<'a> {
    Borrowed(&'a [u8]),
    Decoded(Vec<u8>),
}
impl MemberBytes<'_> {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Decoded(bytes) => bytes,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArraySummary {
    version: (u8, u8),
    dtype: crate::npy::StoredDtype,
    shape: Vec<u64>,
    fortran_order: bool,
    byte_strides: Vec<u64>,
    payload_offset: usize,
    usage: crate::npy::NpyUsage,
}
#[derive(Debug, PartialEq, Eq)]
pub struct NpzMember<'a> {
    entry: NpzEntry,
    source_bytes: MemberBytes<'a>,
    array: Option<ArraySummary>,
}

impl NpzEntry {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn key(&self) -> &str {
        &self.key
    }
    pub const fn method(&self) -> u16 {
        self.method
    }
    pub const fn crc(&self) -> u32 {
        self.crc
    }
    pub const fn uncompressed_bytes(&self) -> u64 {
        self.uncompressed_bytes
    }
    pub fn data_range(&self) -> std::ops::Range<usize> {
        self.data_range.clone()
    }
    pub fn record_range(&self) -> std::ops::Range<usize> {
        self.record_range.clone()
    }
}
impl NpzDirectory<'_> {
    pub fn source(&self) -> &[u8] {
        self.source
    }
    pub fn entries(&self) -> &[NpzEntry] {
        &self.entries
    }
}
impl ArraySummary {
    pub const fn version(&self) -> (u8, u8) {
        self.version
    }
    pub fn dtype(&self) -> &crate::npy::StoredDtype {
        &self.dtype
    }
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    pub const fn fortran_order(&self) -> bool {
        self.fortran_order
    }
    pub fn byte_strides(&self) -> &[u64] {
        &self.byte_strides
    }
    pub const fn payload_offset(&self) -> usize {
        self.payload_offset
    }
    pub fn usage(&self) -> &crate::npy::NpyUsage {
        &self.usage
    }
}
impl NpzMember<'_> {
    pub fn entry(&self) -> &NpzEntry {
        &self.entry
    }
    pub fn source_bytes(&self) -> &[u8] {
        self.source_bytes.bytes()
    }
    pub fn array(&self) -> Option<&ArraySummary> {
        self.array.as_ref()
    }
    pub fn is_borrowed(&self) -> bool {
        matches!(&self.source_bytes, MemberBytes::Borrowed(_))
    }
}
#[derive(Debug)]
pub struct NpzDocument<'a> {
    source: &'a [u8],
    members: Vec<NpzMember<'a>>,
}
impl NpzDocument<'_> {
    pub fn source(&self) -> &[u8] {
        self.source
    }
    pub fn members(&self) -> &[NpzMember<'_>] {
        &self.members
    }
    pub fn sha256(&self) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(self.source).into()
    }
}

fn bytes(source: &[u8], at: usize, count: usize) -> Result<&[u8], Error> {
    source
        .get(at..at.checked_add(count).ok_or(Error::Overflow)?)
        .ok_or(Error::Truncated)
}
fn u16_at(source: &[u8], at: usize) -> Result<u16, Error> {
    Ok(u16::from_le_bytes(
        bytes(source, at, 2)?
            .try_into()
            .map_err(|_| Error::Truncated)?,
    ))
}
fn u32_at(source: &[u8], at: usize) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(
        bytes(source, at, 4)?
            .try_into()
            .map_err(|_| Error::Truncated)?,
    ))
}
fn u64_at(source: &[u8], at: usize) -> Result<u64, Error> {
    Ok(u64::from_le_bytes(
        bytes(source, at, 8)?
            .try_into()
            .map_err(|_| Error::Truncated)?,
    ))
}
fn host(value: u64) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::Overflow)
}
fn plus(left: usize, right: usize) -> Result<usize, Error> {
    left.checked_add(right).ok_or(Error::Overflow)
}
fn metadata(budget: &mut NpzBudget, count: usize) -> Result<(), Error> {
    budget.usage.metadata_bytes = charged(
        budget.usage.metadata_bytes,
        count as u64,
        budget.limits.metadata_bytes,
        "archive metadata bytes",
    )?;
    Ok(())
}
fn extra_zip64(extra: &[u8]) -> Result<Option<&[u8]>, Error> {
    let mut result = None;
    let mut at = 0;
    while at < extra.len() {
        let tag = u16_at(extra, at)?;
        let length = usize::from(u16_at(extra, plus(at, 2)?)?);
        at = plus(at, 4)?;
        let value = bytes(extra, at, length)?;
        if tag == 1 && result.replace(value).is_some() {
            return Err(Error::Substitution);
        }
        if tag == 0x7075 {
            return Err(Error::Unsupported("Unicode path extra"));
        }
        at = plus(at, length)?;
    }
    Ok(result)
}
fn crc32(source: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in source {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (0_u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}
fn charge_crc(budget: &mut NpzBudget, count: usize) -> Result<(), Error> {
    budget.usage.decoder_work_bytes = charged(
        budget.usage.decoder_work_bytes,
        count as u64,
        budget.limits.decoder_work_bytes,
        "decoder work bytes",
    )?;
    Ok(())
}
fn name(raw: &[u8], flags: u16, budget: &mut NpzBudget) -> Result<String, Error> {
    let decoded_length = if flags & 0x800 != 0 {
        std::str::from_utf8(raw).map_err(|_| Error::Name)?.len()
    } else {
        raw.iter().try_fold(0_usize, |total, &byte| {
            let ch = if byte < 128 {
                char::from(byte)
            } else {
                *crate::cp437::HIGH
                    .get(usize::from(byte - 128))
                    .ok_or(Error::Name)?
            };
            total.checked_add(ch.len_utf8()).ok_or(Error::Overflow)
        })?
    };
    if decoded_length as u64 > budget.limits.name_bytes {
        return Err(Error::Limit("archive name bytes"));
    }
    metadata(budget, decoded_length)?;
    let mut decoded = String::new();
    decoded
        .try_reserve_exact(decoded_length)
        .map_err(|_| Error::Allocation)?;
    if flags & 0x800 != 0 {
        decoded.push_str(std::str::from_utf8(raw).map_err(|_| Error::Name)?);
    } else {
        for &byte in raw {
            decoded.push(if byte < 128 {
                char::from(byte)
            } else {
                *crate::cp437::HIGH
                    .get(usize::from(byte - 128))
                    .ok_or(Error::Name)?
            });
        }
    }
    crate::artifact_name::validate_artifact_name(&decoded).map_err(|_| Error::Name)?;
    Ok(decoded)
}
fn descriptor_end(
    source: &[u8],
    at: usize,
    crc: u32,
    compressed: u64,
    uncompressed: u64,
    wide: bool,
) -> Result<usize, Error> {
    let mut matched = None;
    for signed in [false, true] {
        let base = if signed {
            if u32_at(source, at).ok() != Some(0x0807_4b50) {
                continue;
            }
            plus(at, 4)?
        } else {
            at
        };
        let width = if wide { 20 } else { 12 };
        if bytes(source, base, width).is_err() {
            continue;
        }
        let read_compressed = if wide {
            u64_at(source, plus(base, 4)?)?
        } else {
            u64::from(u32_at(source, plus(base, 4)?)?)
        };
        let read_uncompressed = if wide {
            u64_at(source, plus(base, 12)?)?
        } else {
            u64::from(u32_at(source, plus(base, 8)?)?)
        };
        if u32_at(source, base)? == crc
            && read_compressed == compressed
            && read_uncompressed == uncompressed
            && matched.replace(plus(base, width)?).is_some()
        {
            return Err(Error::Unsupported("ambiguous descriptor"));
        }
    }
    matched.ok_or(Error::Substitution)
}

pub fn read_directory<'a>(
    source: &'a [u8],
    budget: &mut NpzBudget,
) -> Result<NpzDirectory<'a>, Error> {
    let total_limit = budget
        .limits
        .compressed_bytes
        .checked_add(budget.limits.metadata_bytes)
        .ok_or(Error::Overflow)?;
    if source.len() as u64 > total_limit {
        return Err(Error::Limit("archive input bytes"));
    }
    let minimum = source.len().saturating_sub(65557);
    let end = (minimum..source.len().saturating_sub(21))
        .rev()
        .find(|&at| {
            u32_at(source, at).ok() == Some(0x0605_4b50)
                && u16_at(source, at + 20)
                    .ok()
                    .and_then(|n| at.checked_add(22 + usize::from(n)))
                    == Some(source.len())
        })
        .ok_or(Error::Signature)?;
    metadata(budget, source.len() - end)?;
    if u16_at(source, end + 4)? != 0 || u16_at(source, end + 6)? != 0 {
        return Err(Error::Unsupported("multidisk"));
    }
    let mut count = u64::from(u16_at(source, end + 10)?);
    if u16_at(source, end + 8)? != u16_at(source, end + 10)? {
        return Err(Error::Directory);
    }
    let mut directory_length = u64::from(u32_at(source, end + 12)?);
    let mut directory_offset = u64::from(u32_at(source, end + 16)?);
    let mut directory_end = end;
    let wide = count == 65535
        || directory_length == u64::from(u32::MAX)
        || directory_offset == u64::from(u32::MAX);
    let locator = end.checked_sub(20);
    let has_locator = locator.is_some_and(|at| u32_at(source, at).ok() == Some(0x0706_4b50));
    if wide || has_locator {
        let locator = locator.ok_or(Error::Truncated)?;
        if !has_locator {
            return Err(Error::Directory);
        }
        if u32_at(source, locator + 4)? != 0 || u32_at(source, locator + 16)? != 1 {
            return Err(Error::Unsupported("multidisk ZIP64"));
        }
        let start = host(u64_at(source, locator + 8)?)?;
        if u32_at(source, start)? != 0x0606_4b50 {
            return Err(Error::Signature);
        }
        let record_length = host(u64_at(source, plus(start, 4)?)?)?;
        if record_length < 44 || plus(start, plus(record_length, 12)?)? != locator {
            return Err(Error::Directory);
        }
        if u32_at(source, start + 16)? != 0 || u32_at(source, start + 20)? != 0 {
            return Err(Error::Unsupported("multidisk ZIP64"));
        }
        if u64_at(source, start + 24)? != u64_at(source, start + 32)? {
            return Err(Error::Directory);
        }
        let actual_count = u64_at(source, start + 32)?;
        let actual_length = u64_at(source, start + 40)?;
        let actual_offset = u64_at(source, start + 48)?;
        if (count != 65535 && count != actual_count)
            || (directory_length != u64::from(u32::MAX) && directory_length != actual_length)
            || (directory_offset != u64::from(u32::MAX) && directory_offset != actual_offset)
        {
            return Err(Error::Substitution);
        }
        count = actual_count;
        directory_length = actual_length;
        directory_offset = actual_offset;
        directory_end = start;
        metadata(budget, end - start)?;
    }
    charged(
        budget.usage.entries,
        count,
        budget.limits.entries,
        "archive entries",
    )?;
    let mut at = host(directory_offset)?;
    if plus(at, host(directory_length)?)? != directory_end {
        return Err(Error::Unsupported("central directory trailing records"));
    }
    let mut entries = Vec::new();
    let mut keys = std::collections::BTreeSet::new();
    let mut compressed_total = 0_u64;
    let mut uncompressed_total = 0_u64;
    for _ in 0..count {
        if u32_at(source, at)? != 0x0201_4b50 {
            return Err(Error::Signature);
        }
        let flags = u16_at(source, at + 8)?;
        let method = u16_at(source, at + 10)?;
        if flags & 0x41 != 0 {
            return Err(Error::Unsupported("encryption"));
        }
        if flags & !(0x800 | 8 | 6) != 0 {
            return Err(Error::Unsupported("archive flags"));
        }
        if method != 0 && method != 8 {
            return Err(Error::Unsupported("compression method"));
        }
        if method == 0 && flags & 6 != 0 {
            return Err(Error::Substitution);
        }
        let crc = u32_at(source, at + 16)?;
        let mut compressed = u64::from(u32_at(source, at + 20)?);
        let mut uncompressed = u64::from(u32_at(source, at + 24)?);
        let name_len = usize::from(u16_at(source, at + 28)?);
        let extra_len = usize::from(u16_at(source, at + 30)?);
        let comment_len = usize::from(u16_at(source, at + 32)?);
        let disk = u16_at(source, at + 34)?;
        let mut local = u64::from(u32_at(source, at + 42)?);
        let raw_name = bytes(source, at + 46, name_len)?;
        let extra = bytes(source, plus(at + 46, name_len)?, extra_len)?;
        let next = plus(at + 46, plus(name_len, plus(extra_len, comment_len)?)?)?;
        if next > directory_end {
            return Err(Error::Directory);
        }
        metadata(budget, next - at)?;
        let zip64 = extra_zip64(extra)?;
        let mut extra_at = 0;
        for value in [&mut uncompressed, &mut compressed, &mut local] {
            if *value == u64::from(u32::MAX) {
                *value = u64_at(zip64.ok_or(Error::Directory)?, extra_at)?;
                extra_at += 8;
            }
        }
        if disk == u16::MAX {
            if u32_at(zip64.ok_or(Error::Directory)?, extra_at)? != 0 {
                return Err(Error::Unsupported("multidisk ZIP64"));
            }
            extra_at += 4;
        } else if disk != 0 {
            return Err(Error::Unsupported("multidisk"));
        }
        if zip64.is_some_and(|data| data.len() != extra_at) {
            return Err(Error::Unsupported("redundant ZIP64 fields"));
        }
        compressed_total = compressed_total
            .checked_add(compressed)
            .ok_or(Error::Overflow)?;
        uncompressed_total = uncompressed_total
            .checked_add(uncompressed)
            .ok_or(Error::Overflow)?;
        charged(
            budget.usage.compressed_bytes,
            compressed_total,
            budget.limits.compressed_bytes,
            "compressed bytes",
        )?;
        charged(
            budget.usage.uncompressed_bytes,
            uncompressed_total,
            budget.limits.uncompressed_bytes,
            "uncompressed bytes",
        )?;
        if method == 0 && compressed != uncompressed {
            return Err(Error::PayloadLength);
        }
        let local = host(local)?;
        if u32_at(source, local)? != 0x0403_4b50 {
            return Err(Error::Signature);
        }
        if u16_at(source, local + 6)? != flags || u16_at(source, local + 8)? != method {
            return Err(Error::Substitution);
        }
        let local_name_len = usize::from(u16_at(source, local + 26)?);
        let local_extra_len = usize::from(u16_at(source, local + 28)?);
        if bytes(source, local + 30, local_name_len)? != raw_name {
            return Err(Error::Substitution);
        }
        let local_extra = bytes(source, plus(local + 30, local_name_len)?, local_extra_len)?;
        let data_start = plus(local + 30, plus(local_name_len, local_extra_len)?)?;
        metadata(budget, data_start - local)?;
        let local_zip64 = extra_zip64(local_extra)?;
        let mut local_compressed = u64::from(u32_at(source, local + 18)?);
        let mut local_uncompressed = u64::from(u32_at(source, local + 22)?);
        let local_wide =
            local_compressed == u64::from(u32::MAX) || local_uncompressed == u64::from(u32::MAX);
        let mut local_at = 0;
        for value in [&mut local_uncompressed, &mut local_compressed] {
            if *value == u64::from(u32::MAX) {
                *value = u64_at(local_zip64.ok_or(Error::Directory)?, local_at)?;
                local_at += 8;
            }
        }
        let has_descriptor = flags & 8 != 0;
        if let Some(data) = local_zip64.filter(|data| data.len() != local_at) {
            // **The redundant local ZIP64 field Python 3.9 writes** (TF-P02-079 MLX review, M-1):
            // `zipfile` under `force_zip64=True`, which `mx.savez` and `np.savez` both pass, puts
            // the real sizes in the 32-bit fields *and* repeats them, uncompressed then
            // compressed, in a 16-byte ZIP64 field. It is admitted only as that exact repetition:
            // no 32-bit size is the ZIP64 marker, the field holds the two sizes and nothing else,
            // each equals the 32-bit field it repeats, and there is no data descriptor whose width
            // the field would otherwise decide. The 32-bit fields are then held to the central
            // directory below, as for every member.
            if local_at != 0 || has_descriptor || data.len() != 16 {
                return Err(Error::Unsupported("redundant local ZIP64 fields"));
            }
            if u64_at(data, 0)? != local_uncompressed || u64_at(data, 8)? != local_compressed {
                return Err(Error::Substitution);
            }
        }
        let local_crc = u32_at(source, local + 14)?;
        if (!has_descriptor
            && (local_crc != crc
                || local_compressed != compressed
                || local_uncompressed != uncompressed))
            || (has_descriptor
                && ((local_crc != 0 && local_crc != crc)
                    || (local_compressed != 0 && local_compressed != compressed)
                    || (local_uncompressed != 0 && local_uncompressed != uncompressed)))
        {
            return Err(Error::Substitution);
        }
        let data_end = plus(data_start, host(compressed)?)?;
        let record_end = if has_descriptor {
            let value =
                descriptor_end(source, data_end, crc, compressed, uncompressed, local_wide)?;
            metadata(budget, value - data_end)?;
            value
        } else {
            data_end
        };
        if record_end > host(directory_offset)? {
            return Err(Error::Overlap);
        }
        let name = name(raw_name, flags, budget)?;
        let stripped = name.strip_suffix(".npy").unwrap_or(&name);
        metadata(
            budget,
            stripped.len().checked_mul(2).ok_or(Error::Overflow)?,
        )?;
        let key = stripped.to_owned();
        if !keys.insert(key.clone()) {
            return Err(Error::DuplicateKey);
        }
        budget.usage.entries = charged(
            budget.usage.entries,
            1,
            budget.limits.entries,
            "archive entries",
        )?;
        entries
            .try_reserve_exact(1)
            .map_err(|_| Error::Allocation)?;
        entries.push(NpzEntry {
            name,
            key,
            method,
            crc,
            uncompressed_bytes: uncompressed,
            data_range: data_start..data_end,
            record_range: local..record_end,
        });
        at = next;
    }
    if at != directory_end {
        return Err(Error::Directory);
    }
    let mut ranges: Vec<_> = entries
        .iter()
        .map(|entry| entry.record_range.clone())
        .collect();
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.first().is_some_and(|range| range.start != 0) {
        return Err(Error::Unsupported("self-extracting prefix"));
    }
    if ranges.windows(2).any(|pair| {
        pair.first()
            .zip(pair.get(1))
            .is_some_and(|(left, right)| left.end > right.start)
    }) {
        return Err(Error::Overlap);
    }
    if ranges.is_empty() && directory_offset != 0 {
        return Err(Error::Unsupported("empty archive prefix"));
    }
    Ok(NpzDirectory { source, entries })
}

pub fn materialize_entry<'a>(
    source: &'a [u8],
    entry: &NpzEntry,
    budget: &mut NpzBudget,
) -> Result<MemberBytes<'a>, Error> {
    let compressed = source
        .get(entry.data_range.clone())
        .ok_or(Error::Truncated)?;
    let result = if entry.method == 0 {
        budget.usage.compressed_bytes = charged(
            budget.usage.compressed_bytes,
            compressed.len() as u64,
            budget.limits.compressed_bytes,
            "compressed bytes",
        )?;
        budget.usage.uncompressed_bytes = charged(
            budget.usage.uncompressed_bytes,
            entry.uncompressed_bytes,
            budget.limits.uncompressed_bytes,
            "uncompressed bytes",
        )?;
        if compressed.len() as u64 != entry.uncompressed_bytes {
            return Err(Error::PayloadLength);
        }
        MemberBytes::Borrowed(compressed)
    } else if entry.method == 8 {
        MemberBytes::Decoded(decode_deflate(
            compressed,
            entry.uncompressed_bytes,
            budget,
        )?)
    } else {
        return Err(Error::Unsupported("compression method"));
    };
    charge_crc(budget, result.bytes().len())?;
    if crc32(result.bytes()) != entry.crc {
        return Err(Error::Crc);
    }
    Ok(result)
}

pub fn read_npz<'a>(
    source: &'a [u8],
    budget: &mut NpzBudget,
    npy_limits: crate::npy::NpyLimits,
    producer_endian: Option<crate::npy::NpyEndian>,
) -> Result<NpzDocument<'a>, Error> {
    let directory = read_directory(source, budget)?;
    let mut members = Vec::new();
    let mut remaining = npy_limits;
    for entry in directory.entries {
        let data = materialize_entry(source, &entry, budget)?;
        let array = if entry.name.ends_with(".npy") {
            remaining.string_bytes = remaining.string_bytes.min(remaining.token_bytes);
            let doc = crate::npy::read_npy(data.bytes(), remaining, producer_endian)
                .map_err(Error::Npy)?;
            remaining.header_bytes = remaining
                .header_bytes
                .checked_sub(doc.usage().header_bytes)
                .ok_or(Error::Limit("NPY header bytes"))?;
            remaining.values = remaining
                .values
                .checked_sub(doc.usage().values)
                .ok_or(Error::Limit("NPY values"))?;
            remaining.token_bytes = remaining
                .token_bytes
                .checked_sub(doc.usage().token_bytes)
                .ok_or(Error::Limit("NPY token bytes"))?;
            remaining.shape_elements = remaining
                .shape_elements
                .checked_sub(doc.usage().shape_elements)
                .ok_or(Error::Limit("NPY shape elements"))?;
            let payload_offset =
                usize::try_from(doc.payload_offset()).map_err(|_| Error::Overflow)?;
            let crate::npy::NpyArrayParts {
                version,
                dtype,
                shape,
                fortran_order,
                byte_strides,
                usage,
            } = doc.into_array_parts();
            Some(ArraySummary {
                version,
                dtype,
                shape,
                fortran_order,
                byte_strides,
                payload_offset,
                usage,
            })
        } else {
            None
        };
        members
            .try_reserve_exact(1)
            .map_err(|_| Error::Allocation)?;
        #[cfg(test)]
        MEMBER_CAPACITY.with(|value| value.set(members.capacity()));
        members.push(NpzMember {
            entry,
            source_bytes: data,
            array,
        });
        #[cfg(test)]
        MEMBER_ITEMS.with(|value| value.set(value.get() + 1));
    }
    Ok(NpzDocument { source, members })
}

#[cfg(test)]
mod retained_budget_tests {
    use super::*;
    #[test]
    fn actual_inner_shape_and_member_growth_stop_before_second_array() {
        let source = include_bytes!("../tests/fixtures/npz-source/npz-numpy-stored.npz");
        crate::npy::SHAPE_CAPACITY.with(|count| count.set(0));
        crate::npy::SHAPE_ITEMS.with(|count| count.set(0));
        MEMBER_CAPACITY.with(|count| count.set(0));
        MEMBER_ITEMS.with(|count| count.set(0));
        let limits = crate::npy::NpyLimits {
            shape_elements: 1,
            ..crate::npy::NpyLimits::default()
        };
        let result = read_npz(
            source,
            &mut NpzBudget::new(NpzLimits::default()).expect("policy"),
            limits,
            None,
        );
        assert_eq!(
            result.unwrap_err(),
            Error::Npy(crate::npy::Error::Limit("shape elements"))
        );
        assert_eq!(crate::npy::SHAPE_ITEMS.with(std::cell::Cell::get), 1);
        assert_eq!(crate::npy::SHAPE_CAPACITY.with(std::cell::Cell::get), 1);
        assert_eq!(MEMBER_ITEMS.with(std::cell::Cell::get), 1);
        assert_eq!(MEMBER_CAPACITY.with(std::cell::Cell::get), 1);
    }
}
