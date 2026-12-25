// =============================================================================
// File: nano_order.rs
// Description: The order NemoChonk Nano's MXFP4 expert banks take in the arena behind the load: bands of 64 rows whose blocks
//              lie together for the up matrix, and the same bands turned by columns for the down matrix.
// Example: nano_order::lay_banks(arena, [("blk.4.ffn_down_exps.weight", at, geometry)])?;
// =============================================================================

//! A tile of a matrix unit reads one block of 32 columns of 64 matrix rows at a time. In the file's order those are 64 pieces of
//! 17 bytes a row apart, so nearly every piece is a cache line of its own. Here a **band**, 64 neighbouring rows of a matrix,
//! keeps its place and its length and holds its blocks of 32 columns one behind another, 1,088 bytes each:
//!
//! ```text
//! up,   BANDED    the block's 64 rows as the file has them: a scale byte, then the 16 bytes of its codes
//! down, COLUMNS   32 lines of 32 bytes, a line the codes of a column, two rows a byte and the lower half first;
//!                 columns 0, 16, 1, 17 and so on, as a block's bytes hold them; then the 64 scale bytes
//! ```
//!
//! An activation leaves most inputs of the down matrix zero, and a line whose input is zero for every job need not be read.
//! No code and no scale changes. The two orders are types of their own beside GGUF's, so a product names the kernel that reads
//! them as it does for any type.

use tenta_execution_artifact::NanoRowGeometry;

use crate::nano_price::{BANDED, COLUMNS, EXPERTS};
use crate::refusal::{AppleRefusal, AppleResult};

/// Matrix rows of a band.
pub(crate) const BAND: usize = 64;
/// The bytes of a block in a row, its scale and two codes a byte, its columns, and its bytes in a band.
const ROW_BYTES: usize = 17;
const BLOCK: usize = 2 * (ROW_BYTES - 1);
const BAND_BYTES: usize = BAND * ROW_BYTES;
/// The bytes of a column's codes in a band.
const LINE: usize = BAND / 2;

/// **The type a bank of the file's type `code` has behind the load**, `down` the second of an expert's two matrices:
/// the orders are for MXFP4, type 39.
pub(crate) const fn laid(code: u32, down: bool) -> u32 {
    match (code, down) {
        (39, false) => BANDED,
        (39, true) => COLUMNS,
        _ => code,
    }
}

/// Whether `code` is one of the two orders.
pub(crate) const fn is_laid(code: u32) -> bool {
    matches!(code, BANDED | COLUMNS)
}

/// The GGUF type the values of `code` are of.
#[cfg(test)]
pub(crate) const fn stored_as(code: u32) -> u32 {
    if is_laid(code) { 39 } else { code }
}

/// **Lays the expert banks of `tensors`**, each a name, its first byte in `arena` and its geometry, where their type asks it.
/// Once, behind the seal's last check and before anything reads the arena.
pub(crate) fn lay_banks<'a>(
    arena: &mut [u8],
    tensors: impl IntoIterator<Item = (&'a str, usize, NanoRowGeometry)>,
) -> AppleResult<()> {
    for (name, at, geometry) in tensors {
        let down = name.ends_with("ffn_down_exps.weight");
        if !down && !name.ends_with("ffn_up_exps.weight") {
            continue;
        }
        let code = laid(geometry.ggml_type, down);
        if !is_laid(code) {
            continue;
        }
        let [width, rows] =
            [geometry.columns, geometry.rows].map(|own| usize::try_from(own).unwrap_or(0));
        // whole bands of an expert's matrix, and whole turns of the decode's products over a row
        if !rows.is_multiple_of(EXPERTS * 2 * BAND)
            || !width.is_multiple_of(if down { 512 } else { 256 })
        {
            return Err(AppleRefusal::NotComputed(format!(
                "NemoChonk Nano on the Apple GPU: {name} holds {rows} rows of {width} MXFP4 columns, no whole bands of its \
                 experts"
            )));
        }
        let end = at.checked_add(rows * (width / BLOCK) * ROW_BYTES);
        let bytes = end.and_then(|end| arena.get_mut(at..end));
        lay(code, width, bytes.ok_or(AppleRefusal::OutOfRange)?);
    }
    Ok(())
}

/// Lays one band of `runs` blocks a row; `held` is room for its bytes.
fn lay_band(code: u32, runs: usize, band: &mut [u8], held: &mut Vec<u8>) {
    held.clear();
    held.extend_from_slice(band);
    let rows = held.chunks_exact(runs * ROW_BYTES);
    let (blocks, _) = band.as_chunks_mut::<BAND_BYTES>();
    if code == BANDED {
        for (i, row) in rows.enumerate() {
            let (own, _) = row.as_chunks::<ROW_BYTES>();
            for (block, own) in blocks.iter_mut().zip(own) {
                if let Some(to) = block.as_chunks_mut::<ROW_BYTES>().0.get_mut(i) {
                    *to = *own;
                }
            }
        }
        return;
    }
    for (b, block) in blocks.iter_mut().enumerate() {
        // the block's bytes, byte `i` of every row together
        let mut bytes = [[0_u8; BAND]; BLOCK / 2];
        let (lines, scales) = block.split_at_mut(BLOCK * LINE);
        for (r, (row, to)) in rows.clone().zip(scales).enumerate() {
            let Some([scale, codes @ ..]) = row.as_chunks::<ROW_BYTES>().0.get(b) else {
                continue;
            };
            *to = *scale;
            for (own, code) in bytes.iter_mut().zip(codes) {
                own[r] = *code;
            }
        }
        // byte `i` has the codes of columns `i` and `i + 16`, whose lines are neighbours
        for (own, lines) in bytes.iter().zip(lines.as_chunks_mut::<{ 2 * LINE }>().0) {
            let (low, high) = lines.split_at_mut(LINE);
            for ((&[first, second], low), high) in own.as_chunks::<2>().0.iter().zip(low).zip(high)
            {
                *low = first & 15 | second << 4;
                *high = first >> 4 | second & 0xf0;
            }
        }
    }
}

/// **Lays the matrices of `bytes`, rows of `width` columns in the file's order, as `code` has them**, in their own place and on
/// every processor there is. Bytes past the last whole band stay as they are: a bank has none.
pub(crate) fn lay(code: u32, width: usize, bytes: &mut [u8]) {
    let runs = width / BLOCK;
    let band = runs * BAND_BYTES;
    if !is_laid(code) || band == 0 {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let part = (bytes.len() / band).div_ceil(threads).max(1) * band;
    std::thread::scope(|scope| {
        for own in bytes.chunks_mut(part) {
            scope.spawn(move || {
                let mut held = Vec::with_capacity(band);
                for band in own.chunks_exact_mut(band) {
                    lay_band(code, runs, band, &mut held);
                }
            });
        }
    });
}

/// **The rows of the file from laid ones**, by the order's own words: what the host's definitions read.
pub(crate) fn rows_of(code: u32, width: usize, laid: &[u8]) -> Vec<u8> {
    if !is_laid(code) {
        return laid.to_vec();
    }
    let runs = width / BLOCK;
    let count = laid.len() / (runs * ROW_BYTES);
    let mut rows = Vec::with_capacity(laid.len());
    for (r, b) in (0..count).flat_map(|r| (0..runs).map(move |b| (r, b))) {
        let (band, r) = (r / BAND, r % BAND);
        let block = &laid[(band * runs + b) * BAND_BYTES..][..BAND_BYTES];
        if code == BANDED {
            rows.extend(&block[r * ROW_BYTES..][..ROW_BYTES]);
            continue;
        }
        let digit = |line: usize| block[line * LINE + r / 2] >> (4 * (r % 2)) & 15;
        rows.push(block[BLOCK * LINE + r]);
        rows.extend((0..BLOCK / 2).map(|i| digit(2 * i) | digit(2 * i + 1) << 4));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code and every scale of a bank lies where the order says, whatever the number of its bands, and a bank of another
    /// type is left as it is.
    ///
    /// **Mutation caught:** the upper half of a byte laid as the lower column's, two rows of a pair changed, a band whose
    /// scales lie before its lines.
    #[test]
    fn a_laid_bank_reads_back_as_the_files_rows() {
        for (code, width, bands) in [(BANDED, 768, 1), (COLUMNS, 4096, 3), (COLUMNS, 256, 41)] {
            let mut state = 0x9e37_79b9_u32;
            let rows = (0..bands * width / BLOCK * BAND_BYTES).map(|_| {
                state = state.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
                (state >> 24) as u8
            });
            let rows = rows.collect::<Vec<_>>();
            let mut own = rows.clone();
            lay(code, width, &mut own);
            assert_ne!(own, rows, "{code} laid nothing");
            assert_eq!(rows_of(code, width, &own), rows, "{code}, {bands} bands");
        }
        assert_eq!([laid(39, false), laid(39, true)], [BANDED, COLUMNS]);
        for code in [8, 12, 16, 18] {
            assert_eq!([laid(code, false), laid(code, true)], [code; 2]);
        }
        let mut other = vec![7; BAND_BYTES * 8];
        lay(18, 256, &mut other);
        assert_eq!(other, vec![7; BAND_BYTES * 8]);
    }
}
