// =============================================================================
// File: mxfp4_columns.rs
// Description: MXFP4 matrices turned by columns at the load, so that a product can leave out the columns it has no value for.
// Example: turn_mxfp4_tiles(LineOrder::Plain, &rows, 4096, &mut turned)?;
// =============================================================================

//! Behind an activation that leaves most values zero, most columns of a matrix add nothing to any sum. In the file's order
//! the codes of a column are spread over every row, and leaving one out saves no read. Here [`TURNED_ROWS`] rows are a tile
//! of the same bytes in another order:
//!
//! ```text
//! columns * 384 bytes       a line a column: the codes of the tile's rows, two a byte, the low half first
//! columns / 32 * 768 bytes  the E8M0 scales, a byte a row for every block of 32 columns
//! ```
//!
//! A tile takes the place of its rows, so a matrix of whole tiles keeps its size and every tile its offset. Half of the
//! columns are half of the lines and half of the scales, each in one run. No code and no scale is changed. A backend chooses how the
//! rows follow each other in a line and in a block's scales ([`LineOrder`]); everything else is the same for all.

use crate::transcode::GGML_MXFP4_BLOCK_BYTES;
use crate::{ExecutionArtifactResult, refusal};

/// Rows of a tile, those of an expert's down matrix.
pub const TURNED_ROWS: usize = 768;
/// Bytes of a line, the codes of one column of a tile.
pub const TURNED_LINE: usize = TURNED_ROWS / 2;

/// The order of a tile's rows in a line of codes and in the scales of a block, by what a backend's matrix units take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineOrder {
    /// Row `r` is code `r`. NVIDIA's and the Apple GPU's.
    Plain,
    /// Every 64 rows are sixteen half-words, and digit `i` of half-word `w`, the lowest first, is row `16 i + w`. AMD's.
    Strided,
}

impl LineOrder {
    /// The code of a line, and the scale of a block, that row `r` of a tile has.
    #[must_use]
    pub const fn code_of(self, r: usize) -> usize {
        match self {
            Self::Plain => r,
            Self::Strided => r / 64 * 64 + r % 16 * 4 + r % 64 / 16,
        }
    }
}

/// Bytes of a tile of a matrix of `columns`, as rows and turned.
#[must_use]
pub const fn turned_tile_bytes(columns: usize) -> usize {
    TURNED_ROWS * (columns / BLOCK) * GGML_MXFP4_BLOCK_BYTES
}

/// The largest scale whose every weight is a finite FP32 value: six times `2^125`. A product that leaves out a column has
/// the bits of one that reads it only while no weight is infinite or no number, whose product with a zero is no number.
pub const MOST_TURNED_SCALE: u8 = 252;

/// The bytes of a block's codes, and its columns, two codes a byte.
const CODES: usize = GGML_MXFP4_BLOCK_BYTES - 1;
const BLOCK: usize = 2 * CODES;

/// Turn one tile. The lengths are [`turned_tile_bytes`]. Answers the largest scale.
fn turn(order: LineOrder, rows: &[u8], columns: usize, tile: &mut [u8]) -> u8 {
    let (lines, scales) = tile.split_at_mut(columns * TURNED_LINE);
    let (lines, _) = lines.as_chunks_mut::<TURNED_LINE>();
    let (lines, _) = lines.as_chunks_mut::<BLOCK>();
    let (scales, _) = scales.as_chunks_mut::<TURNED_ROWS>();
    let stride = columns / BLOCK * GGML_MXFP4_BLOCK_BYTES;
    let mut most = 0;
    for (b, (lines, scales)) in lines.iter_mut().zip(scales).enumerate() {
        // the block's bytes in the order of a line, a line each, in the first cache for the second step
        let mut held = [[0_u8; TURNED_ROWS]; CODES];
        for (r, row) in rows.chunks_exact(stride).enumerate() {
            let own = row.as_chunks::<GGML_MXFP4_BLOCK_BYTES>().0.get(b);
            let place = order.code_of(r);
            let (Some([scale, codes @ ..]), Some(to)) = (own, scales.get_mut(place)) else {
                continue;
            };
            *to = *scale;
            most = most.max(*scale);
            for (to, code) in held.iter_mut().zip(codes) {
                if let Some(to) = to.get_mut(place) {
                    *to = *code;
                }
            }
        }
        // byte i of a block has the codes of columns i and i + 16
        let (low, high) = lines.split_at_mut(CODES);
        for (held, (low, high)) in held.iter().zip(low.iter_mut().zip(high)) {
            for ((two, low), high) in held.as_chunks::<2>().0.iter().zip(low).zip(high) {
                let [first, second] = *two;
                *low = first & 15 | second << 4;
                *high = first >> 4 | second & 0xf0;
            }
        }
    }
    most
}

/// **Turn whole tiles of a matrix of `columns`**, on as many threads as there are tiles and processors, eight at the most.
///
/// # Errors
/// Lengths that are no whole number of tiles or not alike, or a scale past [`MOST_TURNED_SCALE`].
pub fn turn_mxfp4_tiles(
    order: LineOrder,
    rows: &[u8],
    columns: usize,
    turned: &mut [u8],
) -> ExecutionArtifactResult<()> {
    let bytes = turned_tile_bytes(columns);
    let whole = bytes > 0 && columns.is_multiple_of(BLOCK) && rows.len().is_multiple_of(bytes);
    if !whole || rows.len() != turned.len() {
        return Err(refusal("an MXFP4 matrix of no whole turned tiles"));
    }
    let tiles = rows.len() / bytes;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let part = tiles.div_ceil(threads.clamp(1, 8)).max(1) * bytes;
    let run = |(rows, turned): (&[u8], &mut [u8])| {
        let tiles = rows.chunks_exact(bytes).zip(turned.chunks_exact_mut(bytes));
        tiles
            .map(|(rows, tile)| turn(order, rows, columns, tile))
            .max()
    };
    let most = std::thread::scope(|scope| {
        let mut parts = rows.chunks(part).zip(turned.chunks_mut(part));
        let own = parts.next();
        let others: Vec<_> = parts.map(|part| scope.spawn(move || run(part))).collect();
        let own = own.and_then(run);
        // a thread that panicked has turned nothing that may be used
        let others = others
            .into_iter()
            .map(|thread| thread.join().unwrap_or(Some(u8::MAX)));
        others.chain([own]).flatten().max()
    });
    if most.is_some_and(|most| most > MOST_TURNED_SCALE) {
        return Err(refusal(
            "an MXFP4 scale that makes a weight no finite number",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORDERS: [LineOrder; 2] = [LineOrder::Plain, LineOrder::Strided];

    /// Rows of the file from the lines of a tile, by the layout's own words.
    fn turned_back(order: LineOrder, tile: &[u8], columns: usize) -> Vec<u8> {
        let mut rows = Vec::with_capacity(tile.len());
        let code = |column: usize, r: usize| {
            let own = &tile[column * 384..][..384];
            match order {
                LineOrder::Plain => own[r / 2] >> (4 * (r % 2)) & 15,
                LineOrder::Strided => {
                    let group = &own[r / 64 * 32..][..32];
                    let [i, w] = [r % 64 / 16, r % 16];
                    let word = u16::from_le_bytes([group[2 * w], group[2 * w + 1]]);
                    (word >> (4 * i) & 15) as u8
                }
            }
        };
        for r in 0..768 {
            for b in 0..columns / BLOCK {
                let scales = &tile[columns * 384 + b * 768..][..768];
                rows.push(match order {
                    LineOrder::Plain => scales[r],
                    LineOrder::Strided => scales[r / 64 * 64 + r % 16 * 4 + r % 64 / 16],
                });
                let first = BLOCK * b;
                rows.extend(
                    (0..CODES).map(|i| code(first + i, r) | code(first + i + CODES, r) << 4),
                );
            }
        }
        rows
    }

    fn rows(rows: usize, columns: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as u8
        };
        let blocks = rows * columns / BLOCK;
        (0..blocks * GGML_MXFP4_BLOCK_BYTES)
            .map(|at| match at % GGML_MXFP4_BLOCK_BYTES {
                0 => next() % (MOST_TURNED_SCALE + 1),
                _ => next(),
            })
            .collect()
    }

    /// Every tile of either order has the codes and the scales of its rows, whatever the number of tiles that are
    /// turned together.
    #[test]
    fn a_turned_matrix_turns_back_into_its_rows() {
        for order in ORDERS {
            for (tiles, columns) in [(1, 32), (3, 4096), (17, 128)] {
                let rows = rows(tiles * TURNED_ROWS, columns);
                let mut turned = vec![0; rows.len()];
                turn_mxfp4_tiles(order, &rows, columns, &mut turned).unwrap();
                assert_ne!(turned, rows);
                let tiles = turned.chunks(turned_tile_bytes(columns));
                let back = tiles.flat_map(|tile| turned_back(order, tile, columns));
                assert!(
                    back.eq(rows.iter().copied()),
                    "{order:?}, {columns} columns"
                );
            }
        }
    }

    /// A part of a tile, another length of the result and a weight that is no finite number are refused.
    #[test]
    fn a_matrix_that_a_product_may_not_skip_in_is_refused() {
        for order in ORDERS {
            let good = rows(9 * TURNED_ROWS, 64);
            let mut turned = vec![0; good.len()];
            assert!(turn_mxfp4_tiles(order, &good[1..], 64, &mut turned[1..]).is_err());
            assert!(turn_mxfp4_tiles(order, &good, 64, &mut turned[1..]).is_err());
            assert!(turn_mxfp4_tiles(order, &good, 0, &mut turned).is_err());
            for at in [0, good.len() - GGML_MXFP4_BLOCK_BYTES] {
                for (scale, fits) in [(MOST_TURNED_SCALE, true), (253, false), (255, false)] {
                    let mut own = good.clone();
                    own[at] = scale;
                    assert_eq!(turn_mxfp4_tiles(order, &own, 64, &mut turned).is_ok(), fits);
                }
            }
        }
        let weight = |scale: u8| 6.0 * f32::from_bits(u32::from(scale) << 23);
        assert!(
            weight(MOST_TURNED_SCALE).is_finite() && !weight(MOST_TURNED_SCALE + 1).is_finite()
        );
    }
}
