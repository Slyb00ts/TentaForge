// =============================================================================
// File: layout.rs
// Description: The `mxfp4-unit-r16` resident layout of an MXFP4 plane (rows interleaved by 16, one 272-byte tile a group of 16 rows and a block of 32 columns), the checked plane view every kernel reads, the packer from canonical codes and scales, and an expert unit's byte size.
// Example: pack_plane(&codes, &e8m0, 640, 2560, &mut bytes)?; let plane = Mxfp4Plane::new(&bytes, 640, 2560)?;
// =============================================================================

//! **The tile.** A plane of `R` rows and `K` columns (`K` a multiple of 32, `B = K/32` blocks) is
//! cut into `G = ceil(R/16)` row groups. Group `g`, block `b` is one **272-byte tile** at byte
//! `(g·B + b)·272`:
//!
//! - bytes `0 .. 256`: the codes, four 64-byte chunks. In chunk `c` (`0..4`), byte `4j + i`
//!   (`j` the row in the group, `0..16`; `i` in `0..4`) holds in its **low nibble** the code of row
//!   `16g + j`, column `32b + 8c + i`, and in its **high nibble** the code of the same row, column
//!   `32b + 8c + 4 + i`;
//! - bytes `256 .. 272`: the E8M0 bytes of the group's sixteen rows for block `b`, row `16g + j`
//!   at byte `256 + j`.
//!
//! So one 64-byte load gives sixteen rows' four consecutive codes in each 32-bit lane (the low
//! nibbles) and the next four (the high nibbles): the operand of a four-byte dot product over 16
//! output rows (`VPDPBUSD` on a `zmm`, four `SDOT`s on NEON), against four activation codes
//! broadcast to every lane. The 16-row group is the gfx1201 `iu8` WMMA tile's row count too
//! (ADR-0068 §4.1). A plane whose `R` is not a multiple of 16 pads its last group with rows of
//! code 0 and E8M0 127; their outputs are never written.
//!
//! The layout only places codes: a plane packed from the same canonical codes and scales answers
//! the definition's bits whatever the layout. The byte size is exactly the codes and scales,
//! `R·K/2 + R·K/32` for `R` a multiple of 16, so an expert unit of Qwen3.8-Flash-Next (gate and up
//! `1280 × 2560`, down `2560 × 640`) is 2,611,200 bytes, 2,613,248 padded to whole 4 KiB pages
//! (ADR-0068 §4.1).

use crate::{BLOCK_LEN, W4a8Error, blocks_of};

/// Rows a tile interleaves.
pub const ROW_GROUP: usize = 16;
/// Code bytes of one tile.
pub const TILE_CODE_BYTES: usize = 256;
/// Bytes of one tile: the codes, then sixteen E8M0 bytes.
pub const TILE_BYTES: usize = TILE_CODE_BYTES + ROW_GROUP;
/// Code bytes of one chunk of a tile (one four-byte dot product's operand over 16 rows, twice).
pub const CHUNK_BYTES: usize = 64;
/// The E8M0 byte of a padding row (`2^-1`, any finite scale would do: its codes are zero).
pub const PAD_SCALE: u8 = 127;
/// An expert unit is padded to whole pages of this size (ADR-0068 §4.1).
pub const UNIT_PAGE: usize = 4096;

/// The byte size of a plane of `rows × columns` in the layout.
///
/// # Errors
///
/// A width that is not a nonzero multiple of 32, no row, or a size past `usize`.
pub fn plane_bytes(rows: usize, columns: usize) -> Result<usize, W4a8Error> {
    let blocks = blocks_of(columns)?;
    if rows == 0 {
        return Err(W4a8Error::NoRows);
    }
    rows.div_ceil(ROW_GROUP)
        .checked_mul(blocks)
        .and_then(|tiles| tiles.checked_mul(TILE_BYTES))
        .ok_or(W4a8Error::Overflow)
}

/// The position of row `row`, column `column` in a plane of `blocks` blocks a row: the byte and
/// whether the code is its high nibble.
#[must_use]
pub fn code_position(row: usize, column: usize, blocks: usize) -> (usize, bool) {
    let (group, j) = (row / ROW_GROUP, row % ROW_GROUP);
    let (block, within) = (column / BLOCK_LEN, column % BLOCK_LEN);
    let chunk = within / 8;
    let high = within % 8 >= 4;
    let i = within % 4;
    let tile = (group * blocks + block) * TILE_BYTES;
    (tile + chunk * CHUNK_BYTES + 4 * j + i, high)
}

/// The byte of row `row`'s E8M0 scale of block `block` in a plane of `blocks` blocks a row.
#[must_use]
pub fn scale_position(row: usize, block: usize, blocks: usize) -> usize {
    let (group, j) = (row / ROW_GROUP, row % ROW_GROUP);
    (group * blocks + block) * TILE_BYTES + TILE_CODE_BYTES + j
}

/// **Packs a plane** from canonical inputs: `codes` row-major `rows × columns`, one E2M1 code a
/// byte (its low four bits), and `e8m0` row-major `rows × columns/32`, into `out`
/// ([`plane_bytes`] long).
///
/// # Errors
///
/// A refused shape, buffers of the wrong length, a code above 15, or an E8M0 byte 255.
pub fn pack_plane(
    codes: &[u8],
    e8m0: &[u8],
    rows: usize,
    columns: usize,
    out: &mut [u8],
) -> Result<(), W4a8Error> {
    let needed = plane_bytes(rows, columns)?;
    let blocks = columns / BLOCK_LEN;
    if out.len() != needed {
        return Err(W4a8Error::Length {
            what: "the plane",
            got: out.len(),
            needed,
        });
    }
    if codes.len() != rows * columns {
        return Err(W4a8Error::Length {
            what: "the codes",
            got: codes.len(),
            needed: rows * columns,
        });
    }
    if e8m0.len() != rows * blocks {
        return Err(W4a8Error::Length {
            what: "the scales",
            got: e8m0.len(),
            needed: rows * blocks,
        });
    }
    if codes.iter().any(|c| *c > 15) {
        return Err(W4a8Error::Shape {
            what: "a code above 15",
        });
    }
    if let Some(at) = e8m0.iter().position(|e| *e == 255) {
        return Err(W4a8Error::NanScale {
            row: at / blocks,
            block: at % blocks,
        });
    }
    out.fill(0);
    for row in 0..rows.div_ceil(ROW_GROUP) * ROW_GROUP {
        for block in 0..blocks {
            let scale = if row < rows {
                e8m0.get(row * blocks + block).copied()
            } else {
                None
            };
            if let Some(byte) = out.get_mut(scale_position(row, block, blocks)) {
                *byte = scale.unwrap_or(PAD_SCALE);
            }
        }
    }
    for (row, line) in codes.chunks_exact(columns).enumerate() {
        for (column, code) in line.iter().enumerate() {
            let (at, high) = code_position(row, column, blocks);
            if let Some(byte) = out.get_mut(at) {
                *byte |= if high { code << 4 } else { *code };
            }
        }
    }
    Ok(())
}

/// **Unpacks a plane** in the layout back to canonical form: the inverse of [`pack_plane`], `codes`
/// row-major `rows × columns` one code a byte, `e8m0` row-major `rows × columns/32`. A padding row
/// (past `rows` in the last group) must hold code 0 and E8M0 [`PAD_SCALE`], as [`pack_plane`]
/// writes it, so a plane unpacks only when it is exactly the packing of what it answers.
///
/// # Errors
///
/// A refused shape, buffers of the wrong length, or a padding row that is not the packer's.
pub fn unpack_plane(
    bytes: &[u8],
    rows: usize,
    columns: usize,
    codes: &mut [u8],
    e8m0: &mut [u8],
) -> Result<(), W4a8Error> {
    let needed = plane_bytes(rows, columns)?;
    let blocks = columns / BLOCK_LEN;
    if bytes.len() != needed {
        return Err(W4a8Error::Length {
            what: "the plane",
            got: bytes.len(),
            needed,
        });
    }
    if codes.len() != rows * columns || e8m0.len() != rows * blocks {
        return Err(W4a8Error::Length {
            what: "the canonical codes or scales",
            got: codes.len(),
            needed: rows * columns,
        });
    }
    for (tile_index, tile) in bytes.as_chunks::<TILE_BYTES>().0.iter().enumerate() {
        let (group, block) = (tile_index / blocks, tile_index % blocks);
        let (chunks, scales) = tile.split_at(TILE_CODE_BYTES);
        for (j, scale) in scales.iter().enumerate() {
            let row = group * ROW_GROUP + j;
            let line = codes.get_mut(row * columns + block * BLOCK_LEN..(row + 1) * columns);
            match line {
                Some(line) if row < rows => {
                    if let Some(target) = e8m0.get_mut(row * blocks + block) {
                        *target = *scale;
                    }
                    for (chunk, quads) in chunks.as_chunks::<CHUNK_BYTES>().0.iter().enumerate() {
                        let quad = quads.get(4 * j..4 * j + 4).unwrap_or_default();
                        for (i, byte) in quad.iter().enumerate() {
                            if let Some(low) = line.get_mut(8 * chunk + i) {
                                *low = byte & 15;
                            }
                            if let Some(high) = line.get_mut(8 * chunk + 4 + i) {
                                *high = byte >> 4;
                            }
                        }
                    }
                }
                _ => {
                    let padded = chunks
                        .as_chunks::<CHUNK_BYTES>()
                        .0
                        .iter()
                        .all(|quads| quads.get(4 * j..4 * j + 4).unwrap_or_default() == [0; 4]);
                    if *scale != PAD_SCALE || !padded {
                        return Err(W4a8Error::Shape {
                            what: "a padding row that is not code 0 and E8M0 127",
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// **A checked plane in the layout**: the bytes are exactly [`plane_bytes`] long and no E8M0 byte
/// is 255 (checked once, here, at admission; the kernels trust it).
#[derive(Clone, Copy, Debug)]
pub struct Mxfp4Plane<'a> {
    bytes: &'a [u8],
    rows: usize,
    columns: usize,
    blocks: usize,
}

impl<'a> Mxfp4Plane<'a> {
    /// Admits `bytes` as a plane of `rows × columns`.
    ///
    /// # Errors
    ///
    /// A refused shape, a length that is not [`plane_bytes`], or an E8M0 byte 255 (named by row
    /// and block; a padding row's byte counts too).
    pub fn new(bytes: &'a [u8], rows: usize, columns: usize) -> Result<Mxfp4Plane<'a>, W4a8Error> {
        let needed = plane_bytes(rows, columns)?;
        if bytes.len() != needed {
            return Err(W4a8Error::Length {
                what: "the plane",
                got: bytes.len(),
                needed,
            });
        }
        let blocks = columns / BLOCK_LEN;
        for (tile_index, tile) in bytes.as_chunks::<TILE_BYTES>().0.iter().enumerate() {
            let scales = tile.get(TILE_CODE_BYTES..).unwrap_or(&[]);
            if let Some(j) = scales.iter().position(|e| *e == 255) {
                let group = tile_index / blocks;
                return Err(W4a8Error::NanScale {
                    row: group * ROW_GROUP + j,
                    block: tile_index % blocks,
                });
            }
        }
        Ok(Mxfp4Plane {
            bytes,
            rows,
            columns,
            blocks,
        })
    }

    /// Output rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Contraction width.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Blocks a row.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        self.blocks
    }

    /// Row groups of 16.
    #[must_use]
    pub const fn groups(&self) -> usize {
        self.rows.div_ceil(ROW_GROUP)
    }

    /// The layout's bytes.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// The tile of group `group`, block `block`.
    #[inline(always)]
    #[must_use]
    pub fn tile(&self, group: usize, block: usize) -> Option<&'a [u8; TILE_BYTES]> {
        let at = (group * self.blocks + block) * TILE_BYTES;
        self.bytes.get(at..)?.first_chunk::<TILE_BYTES>()
    }

    /// The tiles of group `group`, blocks in order.
    #[inline(always)]
    #[must_use]
    pub fn group_tiles(&self, group: usize) -> &'a [[u8; TILE_BYTES]] {
        let start = group * self.blocks * TILE_BYTES;
        let tiles = self
            .bytes
            .get(start..start + self.blocks * TILE_BYTES)
            .unwrap_or(&[]);
        tiles.as_chunks::<TILE_BYTES>().0
    }

    /// The canonical code of row `row`, column `column` (tests and the scalar kernel).
    #[must_use]
    pub fn code(&self, row: usize, column: usize) -> u8 {
        let (at, high) = code_position(row, column, self.blocks);
        let byte = self.bytes.get(at).copied().unwrap_or(0);
        if high { byte >> 4 } else { byte & 15 }
    }

    /// The E8M0 byte of row `row`, block `block`.
    #[must_use]
    pub fn scale(&self, row: usize, block: usize) -> u8 {
        self.bytes
            .get(scale_position(row, block, self.blocks))
            .copied()
            .unwrap_or(PAD_SCALE)
    }
}

/// The byte size of an expert unit of `hidden` and `intermediate`: the gate-and-up plane
/// (`2·intermediate × hidden`), then the down plane (`hidden × intermediate`), padded to whole 4 KiB
/// pages.
///
/// # Errors
///
/// A refused shape or a size past `usize`.
pub fn unit_bytes(hidden: usize, intermediate: usize) -> Result<usize, W4a8Error> {
    let gate_up = plane_bytes(
        intermediate.checked_mul(2).ok_or(W4a8Error::Overflow)?,
        hidden,
    )?;
    let down = plane_bytes(hidden, intermediate)?;
    gate_up
        .checked_add(down)
        .map(|total| total.div_ceil(UNIT_PAGE) * UNIT_PAGE)
        .ok_or(W4a8Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flash_next_unit_is_the_designed_size() {
        assert_eq!(plane_bytes(1280, 2560), Ok(1_740_800));
        assert_eq!(plane_bytes(2560, 640), Ok(870_400));
        assert_eq!(unit_bytes(2560, 640), Ok(2_613_248));
        assert_eq!(plane_bytes(16, 33), Err(W4a8Error::Columns { columns: 33 }));
        assert_eq!(plane_bytes(0, 32), Err(W4a8Error::NoRows));
    }

    #[test]
    fn a_packed_plane_reads_back_its_codes_and_scales() {
        let (rows, columns) = (21, 96);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|i| ((i * 7 + i / 5) % 16) as u8)
            .collect();
        let e8m0: Vec<u8> = (0..rows * 3).map(|i| (i * 11 % 255) as u8).collect();
        let mut bytes = vec![0_u8; plane_bytes(rows, columns).unwrap()];
        pack_plane(&codes, &e8m0, rows, columns, &mut bytes).unwrap();
        let plane = Mxfp4Plane::new(&bytes, rows, columns).unwrap();
        for r in 0..rows {
            for c in 0..columns {
                assert_eq!(plane.code(r, c), codes[r * columns + c]);
            }
            for b in 0..3 {
                assert_eq!(plane.scale(r, b), e8m0[r * 3 + b]);
            }
        }
        assert_eq!(plane.scale(31, 0), PAD_SCALE);
        assert_eq!(plane.code(31, 95), 0);
    }

    #[test]
    fn a_plane_unpacks_to_what_it_was_packed_from() {
        let (rows, columns) = (21, 96);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|i| ((i * 5 + i / 7) % 16) as u8)
            .collect();
        let e8m0: Vec<u8> = (0..rows * 3).map(|i| (i * 13 % 255) as u8).collect();
        let mut bytes = vec![0_u8; plane_bytes(rows, columns).unwrap()];
        pack_plane(&codes, &e8m0, rows, columns, &mut bytes).unwrap();
        let (mut back, mut scales) = (vec![0xff_u8; rows * columns], vec![0_u8; rows * 3]);
        unpack_plane(&bytes, rows, columns, &mut back, &mut scales).unwrap();
        assert_eq!((back, scales), (codes, e8m0.clone()));
        // A padding row of the last group (row 31) that is not the packer's is refused.
        let mut wrong = bytes.clone();
        wrong[scale_position(31, 2, 3)] = 0;
        let (mut back, mut scales) = (vec![0_u8; rows * columns], vec![0_u8; rows * 3]);
        assert!(unpack_plane(&wrong, rows, columns, &mut back, &mut scales).is_err());
        let mut wrong = bytes;
        let (at, _) = code_position(30, 5, 3);
        wrong[at] |= 1;
        assert!(unpack_plane(&wrong, rows, columns, &mut back, &mut scales).is_err());
    }

    #[test]
    fn a_nan_scale_is_refused_by_name() {
        let (rows, columns) = (17, 64);
        let codes = vec![0_u8; rows * columns];
        let mut e8m0 = vec![127_u8; rows * 2];
        e8m0[16 * 2 + 1] = 255;
        let mut bytes = vec![0_u8; plane_bytes(rows, columns).unwrap()];
        assert_eq!(
            pack_plane(&codes, &e8m0, rows, columns, &mut bytes),
            Err(W4a8Error::NanScale { row: 16, block: 1 })
        );
        e8m0[16 * 2 + 1] = 127;
        pack_plane(&codes, &e8m0, rows, columns, &mut bytes).unwrap();
        bytes[scale_position(16, 1, 2)] = 255;
        assert_eq!(
            Mxfp4Plane::new(&bytes, rows, columns).map(|_| ()),
            Err(W4a8Error::NanScale { row: 16, block: 1 })
        );
    }
}
