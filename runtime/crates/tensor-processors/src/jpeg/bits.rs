// =============================================================================
// File: jpeg/bits.rs
// Description: The entropy-coded segment bit reader: a left-aligned 64-bit buffer refilled eight bytes at a time when they hold no 0xFF, byte by byte with `FF 00` unstuffing otherwise, stopping at a marker and reading zero bits past it (`image-decode` v1 annex §A.2).
// Example: let mut bits = Bits::new(file, scan_start); bits.ensure(); let v = bits.take(5);
// =============================================================================

use super::error::JpegError;

/// A bit reader over one scan's entropy-coded data, which starts at `pos` in `data`.
///
/// **Invariant.** The top `count` bits of `buf` are the next bits of the segment; the bits below
/// them are zero or are the segment's following bits in place (the eight-byte refill places up to
/// seven bytes it does not yet count, which a later refill places again in the same place). Once a
/// marker or the end of the file stops the refill, every bit below `count` is zero, and the
/// segment reads as zero bits from then on.
#[derive(Clone, Copy)]
pub(crate) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
    /// The offset of the 0xFF of the marker that stopped the refill, or the file's length.
    stop: Option<usize>,
}

/// Whether any byte of `w` is 0xFF.
#[inline(always)]
const fn has_ff(w: u64) -> bool {
    let x = !w;
    (x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080) != 0
}

impl<'a> Bits<'a> {
    /// A reader of the entropy-coded data starting at `pos`.
    pub(crate) const fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            count: 0,
            stop: None,
        }
    }

    /// Makes at least 32 bits readable (zeros past a marker).
    #[inline(always)]
    pub(crate) fn ensure(&mut self) {
        if self.count < 32 {
            self.refill();
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.stop.is_none() {
            if let Some(chunk) = self.data.get(self.pos..self.pos.wrapping_add(8))
                && let Ok(word) = <[u8; 8]>::try_from(chunk)
            {
                let word = u64::from_be_bytes(word);
                if !has_ff(word) {
                    // `count` is at most 31 here: place the eight bytes after the counted bits
                    // and count the whole bytes that fit.
                    self.buf |= word >> self.count;
                    self.pos += ((63 - self.count) >> 3) as usize;
                    self.count |= 56;
                    return;
                }
            }
            let (pos, buf, count, stop) = refill_bytes(self.data, self.pos, self.buf, self.count);
            self.pos = pos;
            self.buf = buf;
            self.count = count;
            self.stop = stop;
        }
        if self.stop.is_some() {
            self.count = 64;
        }
    }

    /// The next `n` bits (1 to 32) without consuming them.
    #[inline(always)]
    pub(crate) const fn peek(&self, n: u32) -> u32 {
        (self.buf >> (64 - n)) as u32
    }

    /// Consumes `n` bits (at most 32, never more than are readable).
    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.count = self.count.saturating_sub(n);
    }

    /// Reads `n` bits (0 to 16).
    #[inline(always)]
    pub(crate) fn take(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.consume(n);
        v
    }

    /// Reads one bit, refilling first when none is readable.
    #[inline(always)]
    pub(crate) fn bit(&mut self) -> u32 {
        if self.count == 0 {
            self.refill();
        }
        self.take(1)
    }

    /// The offset of the 0xFF of the next marker: the one that stopped the refill, or the first
    /// `FF xx` (`xx` neither 0x00 nor 0xFF) from the reader's position, skipping any bytes before
    /// it. `None` at the end of the file.
    pub(crate) fn next_marker(&self) -> Option<usize> {
        if let Some(stop) = self.stop {
            return (stop < self.data.len()).then_some(stop);
        }
        next_marker_from(self.data, self.pos)
    }

    /// The end of a restart interval: the remaining bits of the byte are dropped, and the next
    /// marker must be an `RSTn`, after which the reader starts afresh. Any other marker ends the
    /// interval without a restart: the reader keeps reading zero bits, and the caller meets the
    /// marker after the scan.
    ///
    /// # Errors
    /// `Malformed` when no marker follows, or one no scan may contain.
    pub(crate) fn restart(&mut self) -> Result<bool, JpegError> {
        let Some(at) = self.next_marker() else {
            return Err(JpegError::Malformed("a JPEG restart marker is missing"));
        };
        let (code, after) = marker_code(self.data, at);
        match code {
            0xD0..=0xD7 => {
                self.pos = after;
                self.buf = 0;
                self.count = 0;
                self.stop = None;
                Ok(true)
            }
            0xD9 | 0xDA | 0xC4 | 0xDB | 0xDD | 0xFE | 0xE0 | 0xE1 | 0xE2 | 0xED | 0xEE => {
                self.stop = Some(at);
                self.count = 64;
                self.buf = 0;
                Ok(false)
            }
            _ => Err(JpegError::Malformed(
                "a JPEG marker where a restart marker belongs",
            )),
        }
    }
}

/// The byte-by-byte refill of `buf` (`count` bits valid) from `data` at `pos`: `FF 00` is a data
/// byte 0xFF (fill bytes `FF FF … 00` too); `FF` followed by anything else is a marker, which
/// stops the refill. Returns the new position, buffer and count, and the marker's offset if one
/// (or the end of the file) stopped it. A function of values, so the hot loops' reader never has
/// its address taken.
#[cold]
fn refill_bytes(
    data: &[u8],
    mut pos: usize,
    mut buf: u64,
    mut count: u32,
) -> (usize, u64, u32, Option<usize>) {
    while count <= 56 {
        let Some(&byte) = data.get(pos) else {
            return (pos, buf, count, Some(pos));
        };
        if byte == 0xFF {
            let mut next = pos + 1;
            while data.get(next) == Some(&0xFF) {
                next += 1;
            }
            if data.get(next) != Some(&0x00) {
                return (pos, buf, count, Some(pos));
            }
            pos = next + 1;
        } else {
            pos += 1;
        }
        buf |= u64::from(byte) << (56 - count);
        count += 8;
    }
    (pos, buf, count, None)
}

/// The first marker (`FF xx`, `xx` neither 0x00 nor 0xFF, after any fill bytes) at or after
/// `pos`: the offset of its first 0xFF.
pub(crate) fn next_marker_from(data: &[u8], pos: usize) -> Option<usize> {
    let mut at = pos;
    loop {
        let rest = data.get(at..)?;
        at += rest.iter().position(|b| *b == 0xFF)?;
        let mut next = at + 1;
        while data.get(next) == Some(&0xFF) {
            next += 1;
        }
        match data.get(next) {
            Some(0x00) => at = next + 1,
            Some(_) => return Some(at),
            None => return None,
        }
    }
}

/// The marker code at `at` (an 0xFF, then fill bytes) and the offset just after it.
pub(crate) fn marker_code(data: &[u8], at: usize) -> (u8, usize) {
    let mut next = at + 1;
    while data.get(next) == Some(&0xFF) {
        next += 1;
    }
    (data.get(next).copied().unwrap_or(0), next + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stuffed_bytes_are_data_and_a_marker_stops_with_zeros() {
        let data = [0xAB, 0xFF, 0x00, 0x12, 0xFF, 0xD9];
        let mut bits = Bits::new(&data, 0);
        bits.ensure();
        assert_eq!(bits.take(8), 0xAB);
        assert_eq!(bits.take(8), 0xFF);
        assert_eq!(bits.take(8), 0x12);
        bits.ensure();
        assert_eq!(bits.take(16), 0);
        assert_eq!(bits.next_marker(), Some(4));
    }

    #[test]
    fn the_eight_byte_refill_reads_the_same_bits_as_the_byte_refill() {
        let data: Vec<u8> = (0..64_u32).map(|i| (i * 37 + 11) as u8 & 0xFE).collect();
        let mut fast = Bits::new(&data, 0);
        for (i, byte) in data.iter().enumerate() {
            fast.ensure();
            assert_eq!(fast.take(8), u32::from(*byte), "byte {i}");
        }
        let mut odd = Bits::new(&data, 0);
        let mut read = 0_u64;
        for n in [3_u32, 13, 7, 16, 1, 9, 11] {
            odd.ensure();
            let v = odd.take(n);
            let bit_at = |b: u64| u32::from(data[(b / 8) as usize] >> (7 - b % 8)) & 1;
            let expected = (0..u64::from(n)).fold(0, |acc, i| acc << 1 | bit_at(read + i));
            assert_eq!(v, expected);
            read += u64::from(n);
        }
    }

    #[test]
    fn a_restart_marker_restarts_and_another_marker_does_not() {
        let data = [0x12, 0xFF, 0xD3, 0x34, 0xFF, 0xD9];
        let mut bits = Bits::new(&data, 0);
        bits.ensure();
        assert_eq!(bits.take(4), 1);
        assert_eq!(bits.restart(), Ok(true));
        bits.ensure();
        assert_eq!(bits.take(8), 0x34);
        assert_eq!(bits.restart(), Ok(false));
        assert_eq!(bits.next_marker(), Some(4));
    }
}
