// =============================================================================
// File: nano_order.rs
// Description: The order NemoChonk Nano's MXFP4 expert banks take in the arena as they are written: bands of 64 rows whose blocks
//              lie together for the up matrix, and the same bands turned by columns for the down matrix.
// Example: nano_order::Laying::of("blk.4.ffn_down_exps.weight", geometry)?;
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
/// The bytes of a block in a row, its scale and two codes a byte, its columns, its bytes in a band, and those of a column's codes there.
const ROW_BYTES: usize = 17;
const BLOCK: usize = 2 * (ROW_BYTES - 1);
const BAND_BYTES: usize = BAND * ROW_BYTES;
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

/// The type of the tensor `name` of the file's type `code` behind the load, none where it keeps the file's.
/// The model names its own `blk.<block>.<matrix>`, its prediction head by the matrix alone.
fn order_of(name: &str, code: u32) -> Option<u32> {
    let block = name
        .strip_prefix("blk.")
        .and_then(|own| own.split_once('.'));
    let own = match block.map_or(name, |(_, matrix)| matrix) {
        "ffn_up_exps.weight" => laid(code, false),
        "ffn_down_exps.weight" => laid(code, true),
        _ => return None,
    };
    is_laid(own).then_some(own)
}

/// A tensor with an order of its own: the type it has behind the load, its columns, and the bytes of its bands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bands {
    code: u32,
    /// Blocks of a row.
    runs: usize,
    /// The bytes of a band.
    band: usize,
    /// The bytes of the tensor.
    length: usize,
}

impl Bands {
    /// Of the tensor `name`, none where it keeps the file's order.
    fn of(name: &str, geometry: NanoRowGeometry) -> AppleResult<Option<Self>> {
        let Some(code) = order_of(name, geometry.ggml_type) else {
            return Ok(None);
        };
        let [width, rows] =
            [geometry.columns, geometry.rows].map(|own| usize::try_from(own).unwrap_or(0));
        // whole bands of a matrix, and whole turns of the decode's products over a row
        if width == 0
            || !rows.is_multiple_of(EXPERTS * 2 * BAND)
            || !width.is_multiple_of(if code == BANDED { 256 } else { 512 })
        {
            return Err(AppleRefusal::NotComputed(format!(
                "NemoChonk Nano on the Apple GPU: {name} holds {rows} rows of {width} MXFP4 columns, no whole bands of its \
                 experts"
            )));
        }
        let runs = width / BLOCK;
        let row = runs * ROW_BYTES;
        Ok(Some(Self {
            code,
            runs,
            band: row * BAND,
            length: row * rows,
        }))
    }
}

impl Bands {
    /// **The rows of the file from whole laid bands**, [`lay_band`] undone: what the leaves of the manifest are of.
    pub(crate) fn rows(&self, laid: &[u8], to: &mut [u8]) {
        for (from, to) in laid
            .chunks_exact(self.band)
            .zip(to.chunks_exact_mut(self.band))
        {
            band_rows(self.code, self.runs, from, to);
        }
    }
}

/// **A tensor that takes its order while its bytes arrive**, in the file's order and each write where the last one ended (the
/// contract of `write_model_chunk`), so the arena is written once.
#[derive(Debug)]
pub(crate) struct Laying {
    bands: Bands,
    /// The bytes laid so far, whole bands.
    laid: usize,
    /// The first bytes of a band whose last have not come.
    held: Vec<u8>,
    /// The leaves [`Self::next_leaf`] has answered.
    told: usize,
}

impl Laying {
    /// Of the tensor `name`, none where it keeps the file's order.
    pub(crate) fn of(name: &str, geometry: NanoRowGeometry) -> AppleResult<Option<Self>> {
        Ok(Bands::of(name, geometry)?.map(|bands| Self {
            bands,
            laid: 0,
            held: Vec::new(),
            told: 0,
        }))
    }

    /// The bytes that have come.
    pub(crate) const fn taken(&self) -> usize {
        self.laid + self.held.len()
    }

    /// Whether every byte has come and lies in a whole band.
    pub(crate) const fn is_whole(&self) -> bool {
        self.laid == self.bands.length && self.held.is_empty()
    }

    /// **Lays the bands the next `bytes` complete where they belong**: `fill` is given the byte of the tensor they begin at and
    /// their length, and lends that room once. `false` where it has none.
    pub(crate) fn take(
        &mut self,
        bytes: &[u8],
        fill: impl FnOnce(usize, usize, &mut dyn FnMut(&mut [u8])) -> bool,
    ) -> bool {
        let Bands {
            code, runs, band, ..
        } = self.bands;
        let whole = (self.held.len() + bytes.len()) / band * band;
        if whole == 0 {
            self.held.extend_from_slice(bytes);
            return true;
        }
        // the band the last write began, and those that lie whole in this one
        let missing = if self.held.is_empty() {
            0
        } else {
            band - self.held.len()
        };
        let (rest, bytes) = bytes.split_at(missing);
        self.held.extend_from_slice(rest);
        let (bytes, rest) = bytes.split_at(whole - self.held.len());
        let held = &self.held;
        let filled = fill(self.laid, whole, &mut |to| {
            let (first, to) = to.split_at_mut(held.len());
            if !first.is_empty() {
                lay_band(code, runs, held, first);
            }
            lay(code, runs, bytes, to);
        });
        self.held.clear();
        self.held.extend_from_slice(rest);
        self.laid += whole;
        filled
    }

    /// **The next leaf of `leaf` bytes of the tensor whose bands all lie**, none where the next one's do not yet. Every leaf is
    /// answered once.
    pub(crate) fn next_leaf(&mut self, leaf: usize) -> Option<LaidLeaf> {
        let first = self.told * leaf;
        let length = self.bands.length.checked_sub(first)?.min(leaf);
        let (at, end) = (
            first / self.bands.band * self.bands.band,
            (first + length).next_multiple_of(self.bands.band),
        );
        if length == 0 || end > self.laid {
            return None;
        }
        self.told += 1;
        Some(LaidLeaf {
            leaf: self.told - 1,
            at,
            length: end - at,
            bands: self.bands,
            first: first - at,
            own: length,
        })
    }
}

/// A leaf of a tensor in its own order: the bands it lies in, and its bytes among their rows.
pub(crate) struct LaidLeaf {
    pub(crate) leaf: usize,
    /// The first byte of its bands in the tensor, and their bytes.
    pub(crate) at: usize,
    pub(crate) length: usize,
    pub(crate) bands: Bands,
    /// Its first byte in the rows of those bands, and its bytes.
    pub(crate) first: usize,
    pub(crate) own: usize,
}

/// **Lays the expert banks of `tensors`** where they lie, each a name, its first byte in `arena`
/// and its geometry: a prediction head's, a few megabytes. Once, behind the seal's last check and before anything reads it.
pub(crate) fn lay_banks<'a>(
    arena: &mut [u8],
    tensors: impl IntoIterator<Item = (&'a str, usize, NanoRowGeometry)>,
) -> AppleResult<()> {
    for (name, at, geometry) in tensors {
        let Some(bands) = Bands::of(name, geometry)? else {
            continue;
        };
        let end = at.checked_add(bands.length);
        let bytes = end.and_then(|end| arena.get_mut(at..end));
        let bytes = bytes.ok_or(AppleRefusal::OutOfRange)?;
        let file = bytes.to_vec();
        lay(bands.code, bands.runs, &file, bytes);
    }
    Ok(())
}

/// Whether `name` is a block's router, which a file may hold as F32 where its values are BF16 ones.
pub(crate) fn is_router(name: &str) -> bool {
    let block = name
        .strip_prefix("blk.")
        .and_then(|own| own.split_once('.'));
    block.is_some_and(|(_, matrix)| matrix == "ffn_gate_inp.weight")
}

/// **Lays the BF16 values of an F32 matrix behind one another at its front**, so a pass reads half its bytes for the same
/// numbers. `false`, and nothing moved, where one of them needs more bits.
pub(crate) fn narrow(matrix: &mut [u8]) -> bool {
    let (values, rest) = matrix.as_chunks::<4>();
    if !rest.is_empty() || values.iter().any(|&[low, next, ..]| low | next != 0) {
        return false;
    }
    for at in 0..values.len() {
        matrix.copy_within(4 * at + 2..4 * at + 4, 2 * at);
    }
    true
}

/// Sixteen bytes, one a row or one a column.
type Bytes = [u8; 16];

/// Byte `j` of row `i` as byte `i` of row `j`: four times every row is shuffled with the one eight on.
fn transposed(mut rows: [Bytes; 16]) -> [Bytes; 16] {
    for _ in 0..4 {
        let (first, second) = rows.split_at(8);
        let mut next = [[0; 16]; 16];
        for ((a, b), to) in first.iter().zip(second).zip(next.as_chunks_mut::<2>().0) {
            let half = |at: usize| {
                std::array::from_fn(|i| {
                    if i % 2 == 0 {
                        a[at + i / 2]
                    } else {
                        b[at + i / 2]
                    }
                })
            };
            *to = [half(0), half(8)];
        }
        rows = next;
    }
    rows
}

/// Lays `from`, one band of `runs` blocks a row in the file's order, over `to`.
fn lay_band(code: u32, runs: usize, from: &[u8], to: &mut [u8]) {
    let (from, _) = from.as_chunks::<ROW_BYTES>();
    let (blocks, _) = to.as_chunks_mut::<BAND_BYTES>();
    if code == BANDED {
        for (row, own) in from.chunks_exact(runs).enumerate() {
            for (block, own) in blocks.iter_mut().zip(own) {
                if let Some(to) = block.as_chunks_mut::<ROW_BYTES>().0.get_mut(row) {
                    *to = *own;
                }
            }
        }
        return;
    }
    const LOW: u128 = u128::from_ne_bytes([15; 16]);
    for (b, block) in blocks.iter_mut().enumerate() {
        let (lines, scales) = block.split_at_mut(BLOCK * LINE);
        let (lines, _) = lines.as_chunks_mut::<16>();
        let codes_of = |row: usize| {
            let [scale, codes @ ..] = from[row * runs + b];
            (scale, u128::from_ne_bytes(codes))
        };
        // sixteen pairs of rows at a time, which are one half of every line
        for half in 0..2 {
            // the lower codes of a pair's bytes, columns 0 to 15, and the upper ones, columns 16 to 31
            let (mut low, mut high) = ([[0; 16]; 16], [[0; 16]; 16]);
            for (pair, (low, high)) in low.iter_mut().zip(&mut high).enumerate() {
                let row = 2 * (16 * half + pair);
                let ((scale, first), (next, second)) = (codes_of(row), codes_of(row + 1));
                scales[row] = scale;
                scales[row + 1] = next;
                *low = (first & LOW | (second & LOW) << 4).to_ne_bytes();
                *high = (first >> 4 & LOW | second & !LOW).to_ne_bytes();
            }
            // columns `i` and `i + 16` are neighbours
            for (i, (low, high)) in transposed(low)
                .into_iter()
                .zip(transposed(high))
                .enumerate()
            {
                lines[4 * i + half] = low;
                lines[4 * i + 2 + half] = high;
            }
        }
    }
}

/// The rows of the file from one laid band, over `to`.
fn band_rows(code: u32, runs: usize, from: &[u8], to: &mut [u8]) {
    let (blocks, _) = from.as_chunks::<BAND_BYTES>();
    let (to, _) = to.as_chunks_mut::<ROW_BYTES>();
    if code == BANDED {
        for (row, own) in to.chunks_exact_mut(runs).enumerate() {
            for (block, own) in blocks.iter().zip(own) {
                if let Some(from) = block.as_chunks::<ROW_BYTES>().0.get(row) {
                    *own = *from;
                }
            }
        }
        return;
    }
    const LOW: u128 = u128::from_ne_bytes([15; 16]);
    for (b, block) in blocks.iter().enumerate() {
        let (lines, scales) = block.split_at(BLOCK * LINE);
        let (lines, _) = lines.as_chunks::<16>();
        for half in 0..2 {
            let low = transposed(std::array::from_fn(|i| lines[4 * i + half]));
            let high = transposed(std::array::from_fn(|i| lines[4 * i + 2 + half]));
            for (pair, (low, high)) in low.into_iter().zip(high).enumerate() {
                let (low, high) = (u128::from_ne_bytes(low), u128::from_ne_bytes(high));
                let row = 2 * (16 * half + pair);
                for (row, codes) in [
                    (row, low & LOW | (high & LOW) << 4),
                    (row + 1, low >> 4 & LOW | high & !LOW),
                ] {
                    let own = &mut to[row * runs + b];
                    own[0] = scales[row];
                    own[1..].copy_from_slice(&codes.to_ne_bytes());
                }
            }
        }
    }
}

/// **Lays the matrices of `from`, rows of `runs` blocks in the file's order, over `to` as `code` has them**, on every
/// processor there is. Both are whole bands.
pub(crate) fn lay(code: u32, runs: usize, from: &[u8], to: &mut [u8]) {
    let band = runs * BAND_BYTES;
    if !is_laid(code) || band == 0 {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let part = (to.len() / band).div_ceil(threads).max(1) * band;
    std::thread::scope(|scope| {
        for (from, to) in from.chunks(part).zip(to.chunks_mut(part)) {
            scope.spawn(move || {
                for (from, to) in from.chunks_exact(band).zip(to.chunks_exact_mut(band)) {
                    lay_band(code, runs, from, to);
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
            lay(code, width / BLOCK, &rows, &mut own);
            assert_ne!(own, rows, "{code} laid nothing");
            assert_eq!(rows_of(code, width, &own), rows, "{code}, {bands} bands");
        }
        assert_eq!([laid(39, false), laid(39, true)], [BANDED, COLUMNS]);
        for code in [8, 12, 16, 18] {
            assert_eq!([laid(code, false), laid(code, true)], [code; 2]);
        }
        let mut other = vec![7; BAND_BYTES * 8];
        lay(18, 8, &other.clone(), &mut other);
        assert_eq!(other, vec![7; BAND_BYTES * 8]);
    }

    /// A router of BF16 values lies as those behind the seal, and one with a value of more bits stays as it was.
    ///
    /// **Mutation caught:** the low halves kept, a value of more bits cut.
    #[test]
    fn a_router_of_bf16_values_is_narrowed_and_no_other() {
        let values = [1.5_f32, -0.0, 3.140_625, f32::MIN_POSITIVE, -65_536.].repeat(7);
        let file = values
            .iter()
            .flat_map(|own| own.to_le_bytes())
            .collect::<Vec<_>>();
        let mut own = file.clone();
        assert!(narrow(&mut own));
        for (own, value) in own.as_chunks::<2>().0.iter().zip(&values) {
            let wide = u32::from(u16::from_le_bytes(*own)) << 16;
            assert_eq!(wide, value.to_bits());
        }
        for low in [0, 1] {
            let mut other = file.clone();
            other[4 * 34 + low] = 1;
            let was = other.clone();
            assert!(!narrow(&mut other));
            assert_eq!(other, was);
        }
        let named = [
            "blk.4.ffn_gate_inp.weight",
            "blk.4.ffn_gate_inp.bias",
            "v.blk.4.ffn_gate_inp.weight",
        ];
        assert_eq!(named.map(is_router), [true, false, false]);
    }

    /// A tensor that takes its order while it arrives lies as one laid whole, wherever its writes are cut: inside a band, at
    /// its end, over several.
    ///
    /// **Mutation caught:** the bytes held of a band laid behind the next ones, a band's place counted from the write.
    #[test]
    fn a_tensor_laid_as_it_arrives_lies_as_one_laid_whole() {
        for (code, runs) in [(BANDED, 24), (COLUMNS, 128)] {
            const LEAF: usize = 70_001;
            let band = runs * BAND_BYTES;
            let file = (0..5 * band).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8);
            let file = file.collect::<Vec<_>>();
            let mut whole = vec![0; file.len()];
            lay(code, runs, &file, &mut whole);
            for cut in [band / 2 + 1, band, 3 * band + 7, file.len()] {
                let bands = Bands {
                    code,
                    runs,
                    band,
                    length: file.len(),
                };
                let mut own = Laying {
                    bands,
                    laid: 0,
                    held: Vec::new(),
                    told: 0,
                };
                let mut arena = vec![0; file.len()];
                let mut leaves = Vec::new();
                for (i, bytes) in file.chunks(cut).enumerate() {
                    assert!(!own.is_whole());
                    assert_eq!(own.taken(), i * cut);
                    assert!(own.take(bytes, |at, length, write| {
                        write(&mut arena[at..at + length]);
                        true
                    }));
                    // a leaf is answered once its bands lie, and its rows are the file's
                    while let Some(leaf) = own.next_leaf(LEAF) {
                        let mut rows = vec![0; leaf.length];
                        bands.rows(&arena[leaf.at..][..leaf.length], &mut rows);
                        assert_eq!(leaf.leaf, leaves.len());
                        leaves.push(rows[leaf.first..][..leaf.own].to_vec());
                    }
                }
                assert!(own.is_whole());
                assert_eq!(
                    leaves.iter().map(Vec::len).max(),
                    Some(LEAF.min(file.len()))
                );
                assert!(
                    leaves.concat() == file,
                    "{code}'s leaves in writes of {cut}"
                );
                assert!(arena == whole, "{code} in writes of {cut}");
            }
        }
    }

    /// The matrices with an order are named by their place in a block, the prediction head's by the matrix alone: a vision
    /// tower's of the same last name keeps the file's, and so does every other matrix.
    #[test]
    fn a_matrix_is_laid_by_its_whole_name() {
        let of = |name: &str| [8, 39, 12].map(|code| order_of(name, code));
        assert_eq!(
            of("blk.4.ffn_down_exps.weight"),
            [None, Some(COLUMNS), None]
        );
        assert_eq!(of("blk.4.ffn_up_exps.weight"), [None, Some(BANDED), None]);
        for (matrix, _) in tenta_execution_artifact::NANO_MTP_TENSORS {
            assert_eq!(of(matrix), of(&format!("blk.4.{matrix}")), "{matrix}");
        }
        assert_eq!(of("ffn_up_exps.weight"), [None, Some(BANDED), None]);
        for other in [
            "v.blk.1.ffn_down_exps.weight",
            "blk.1.ffn_down.weight",
            "blk.ffn_up_exps.weight",
        ] {
            assert_eq!(of(other), [None; 3], "{other}");
        }
    }
}
