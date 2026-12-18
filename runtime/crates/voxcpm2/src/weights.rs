// =============================================================================
// File: weights.rs
// Description: VoxCPM2's tensors read from a GGUF file or a release directory (the door's) by name: matrices kept in their own encoding (an MLX affine one's values MLX's) and read a row at a time as f32, vectors as f32, the AudioVAE's weight-normed convolutions folded or a release's folded channels-last ones turned.
// Example: let mut file = GgufTensors::open(path)?; let q = file.matrix("tslm.blk.0.attn_q.weight", 2048, 2048)?;
// =============================================================================

//! A matrix keeps the file's encoding (`Q8_0`, `Q4_K`, `Q4_0`, `F16`, `BF16` or `F32`) and gives one row at a
//! time as `f32`: every value is the encoding's own (`Q8_0`: the block's half-precision scale times the code, in
//! `f32`; `Q4_K` and `Q4_0` as the `tenta-quant` registry's one definition of ggml's blocks decodes them, [`Q4Blocks`]),
//! so a row read here is the row every backend's kernel reads; an MLX release's affine matrix (its code words, `.scales`
//! and `.biases`) is read as its values, `scale · q + bias` in `f32` ([`affine_values`]). The AudioVAE's convolutions are
//! stored as weight norm's two parts (`weight_g`, `weight_v`) and folded once at the load: `w = g · v /
//! ‖v‖`, the norm over every axis but the first of PyTorch's layout, which is a convolution's output
//! channel and a transposed convolution's input channel (`torch.nn.utils.weight_norm`'s `dim = 0`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES;
use tenta_model_formats::{
    GgufHeader, GgufLimits, GgufReadConstruction, GgufReadInput, QuantizationType, ReleaseFiles,
    TensorDescriptor, is_release_directory, open_release,
};
use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_0_ELEMENTS, Q4_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS,
    decode_q4_0_block, decode_q4_k_block, fp16_to_f32,
};

use tenta_tts::TtsRefusal;
pub use tenta_tts::voxcpm2::tables::fold_weight_norm;

fn refused(text: impl Into<String>) -> TtsRefusal {
    TtsRefusal(text.into())
}

/// A matrix's values in the file's encoding.
#[derive(Clone, Debug)]
pub enum WeightValues {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Bf16(Vec<u16>),
    Q8_0(Vec<u8>),
    Q4K(Vec<u8>),
    Q4_0(Vec<u8>),
}

/// **ggml's 4-bit blocks a release stores matrices in**: `Q4_K` (144 bytes of 256 values: the `d` and `dmin` halves,
/// twelve bytes of six-bit scales and minima, 128 bytes of codes) and `Q4_0` (18 bytes of 32 values: the `d` half, 16
/// bytes of codes). Both are decoded by `tenta-quant`'s one place for them ([`tenta_quant::decode_q4_k_block`],
/// [`tenta_quant::decode_q4_0_block`], held there to the registry's `gguf-q4-k` and `gguf-q4-0` bit for bit): ggml's
/// `d · sc · q − dmin · m` and `d · (q − 8)`, each value exact in `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q4Blocks {
    Q4K,
    Q4_0,
}

impl Q4Blocks {
    /// The values of one block.
    #[must_use]
    pub const fn elements(self) -> usize {
        match self {
            Self::Q4K => K_QUANT_ELEMENTS,
            Self::Q4_0 => Q4_0_ELEMENTS,
        }
    }

    /// The bytes of one block.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Q4K => Q4_K_BLOCK_BYTES,
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
        }
    }
}

/// **Whole blocks of `format` decoded** into `out`: `bytes` exactly the blocks of `out`'s values.
///
/// # Errors
///
/// Bytes that are not whole blocks of `out`'s values.
pub(crate) fn decode_q4_blocks(
    format: Q4Blocks,
    bytes: &[u8],
    out: &mut [f32],
) -> Result<(), TtsRefusal> {
    let (elements, block_bytes) = (format.elements(), format.bytes());
    if !bytes.len().is_multiple_of(block_bytes) || out.len() != bytes.len() / block_bytes * elements
    {
        return Err(refused(format!(
            "{} {format:?} bytes for {} values",
            bytes.len(),
            out.len()
        )));
    }
    match format {
        Q4Blocks::Q4K => {
            for (values, block) in out
                .as_chunks_mut::<K_QUANT_ELEMENTS>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<Q4_K_BLOCK_BYTES>().0)
            {
                decode_q4_k_block(block, values);
            }
        }
        Q4Blocks::Q4_0 => {
            for (values, block) in out
                .as_chunks_mut::<Q4_0_ELEMENTS>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0)
            {
                decode_q4_0_block(block, values);
            }
        }
    }
    Ok(())
}

/// **One block of `format` decoded in place**, the oracle's row reader ([`decode_q4_blocks`]'s decoders); a block
/// shorter than its format (none a load admits: its length is held to whole blocks) holds no number.
fn decode_q4_block(format: Q4Blocks, block: &[u8], values: &mut [f32]) {
    let whole = match format {
        Q4Blocks::Q4K => <&[u8; Q4_K_BLOCK_BYTES]>::try_from(block)
            .ok()
            .zip(<&mut [f32; K_QUANT_ELEMENTS]>::try_from(&mut *values).ok())
            .map(|(block, values)| decode_q4_k_block(block, values)),
        Q4Blocks::Q4_0 => <&[u8; Q4_0_BLOCK_BYTES]>::try_from(block)
            .ok()
            .zip(<&mut [f32; Q4_0_ELEMENTS]>::try_from(&mut *values).ok())
            .map(|(block, values)| decode_q4_0_block(block, values)),
    };
    if whole.is_none() {
        values.fill(f32::NAN);
    }
}

/// Row `row` of a `cols`-wide matrix of `format` blocks written into `out`, a block at a time ([`decode_q4_block`]).
fn q4_row_into<'a>(
    format: Q4Blocks,
    bytes: &[u8],
    row: usize,
    cols: usize,
    mut out: impl Iterator<Item = &'a mut f32>,
) {
    let row_bytes = cols / format.elements() * format.bytes();
    let first = row * row_bytes;
    let row_bytes = bytes.get(first..first + row_bytes).unwrap_or_default();
    let mut values = [0.0_f32; K_QUANT_ELEMENTS];
    let Some(values) = values.get_mut(..format.elements()) else {
        return;
    };
    for block in row_bytes.chunks_exact(format.bytes()) {
        decode_q4_block(format, block, values);
        // the values lead the zip: a block's end must not pull the next block's first slot
        for (value, slot) in values.iter().zip(&mut out) {
            *slot = *value;
        }
    }
}

/// **A `rows × cols` matrix, row-major** (a GGUF tensor of dimensions `[cols, rows]`): `y = W x` reads
/// row `r` against `x`.
#[derive(Clone, Debug)]
pub struct WeightMatrix {
    pub rows: usize,
    pub cols: usize,
    pub values: WeightValues,
}

impl WeightMatrix {
    /// A matrix of `f32` values, for a folded or computed weight.
    #[must_use]
    pub fn of_f32(rows: usize, cols: usize, values: Vec<f32>) -> Self {
        Self {
            rows,
            cols,
            values: WeightValues::F32(values),
        }
    }

    /// Writes row `row` into `out` (`cols` values) as `f32`.
    pub fn row_into(&self, row: usize, out: &mut [f32]) {
        let cols = self.cols;
        let out = out.iter_mut().take(cols);
        match &self.values {
            WeightValues::F32(values) => {
                for (slot, value) in out.zip(values.iter().skip(row * cols)) {
                    *slot = *value;
                }
            }
            WeightValues::F16(values) => {
                for (slot, bits) in out.zip(values.iter().skip(row * cols)) {
                    *slot = fp16_to_f32(*bits);
                }
            }
            WeightValues::Bf16(values) => {
                for (slot, bits) in out.zip(values.iter().skip(row * cols)) {
                    *slot = f32::from_bits(u32::from(*bits) << 16);
                }
            }
            WeightValues::Q8_0(bytes) => {
                let blocks = cols / Q8_0_ELEMENTS;
                let first = row * blocks * Q8_0_BLOCK_BYTES;
                let row_bytes = bytes
                    .get(first..first + blocks * Q8_0_BLOCK_BYTES)
                    .unwrap_or_default();
                let mut out = out;
                for block in row_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
                    let (scale, codes) = block.split_at(2);
                    let scale = fp16_to_f32(u16::from_le_bytes([
                        scale.first().copied().unwrap_or(0),
                        scale.get(1).copied().unwrap_or(0),
                    ]));
                    // the codes lead the zip: a block's end must not pull the next block's first slot
                    for (code, slot) in codes.iter().zip(&mut out) {
                        *slot = scale * f32::from(*code as i8);
                    }
                }
            }
            WeightValues::Q4K(bytes) => q4_row_into(Q4Blocks::Q4K, bytes, row, cols, out),
            WeightValues::Q4_0(bytes) => q4_row_into(Q4Blocks::Q4_0, bytes, row, cols, out),
        }
    }

    /// Every row as `f32`, row-major.
    #[must_use]
    pub fn to_f32(&self) -> Vec<f32> {
        let mut values = vec![0.0; self.rows * self.cols];
        for (row, out) in values.chunks_exact_mut(self.cols.max(1)).enumerate() {
            self.row_into(row, out);
        }
        values
    }
}

/// Where a model's tensors' bytes lie: a GGUF file, or a release directory's stream (the door's, ADR-0070).
enum TensorBytes {
    File(File),
    Release(ReleaseFiles),
}

/// **A model's tensors by name**, read on demand: a `voxcpm2` GGUF file's, or a release directory's as the door reads it
/// (its keys and tensor directory the GGUF's, `tenta_model_formats::open_release`).
pub struct GgufTensors {
    bytes: TensorBytes,
    data_offset: u64,
    header: GgufHeader,
    by_name: HashMap<String, TensorDescriptor>,
}

impl GgufTensors {
    /// Opens `path`, a GGUF file or a release directory, and reads its header and tensor directory.
    ///
    /// # Errors
    ///
    /// A file that cannot be opened or whose header the reader refuses, or a directory the door refuses.
    pub fn open(path: &Path) -> Result<Self, TtsRefusal> {
        if is_release_directory(path) {
            let (header, files) = open_release(path)
                .map_err(|cause| refused(format!("the release is refused: {cause}")))?;
            let by_name = tenta_model_formats::GgufMetadata::tensors(&header)
                .iter()
                .map(|tensor| (tensor.name.clone(), tensor.clone()))
                .collect();
            return Ok(Self {
                bytes: TensorBytes::Release(files),
                data_offset: 0,
                header,
                by_name,
            });
        }
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::<File>::Path {
                path: path.to_path_buf(),
            },
            GgufLimits::default(),
        );
        let header = GgufHeader::read(&mut original)
            .map_err(|cause| refused(format!("the GGUF header is refused: {cause:?}")))?;
        let file = File::open(path)
            .map_err(|error| refused(format!("the GGUF file cannot be opened: {error}")))?;
        let by_name = tenta_model_formats::GgufMetadata::tensors(&header)
            .iter()
            .map(|tensor| (tensor.name.clone(), tensor.clone()))
            .collect();
        Ok(Self {
            bytes: TensorBytes::File(file),
            data_offset: header.data_offset(),
            header,
            by_name,
        })
    }

    /// The file's header: its metadata and tensor directory.
    #[must_use]
    pub fn header(&self) -> &GgufHeader {
        &self.header
    }

    /// Where the file's tensor data starts: a tensor's bytes lie at this offset plus its own relative offset.
    #[must_use]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Whether the file holds a tensor named `name`.
    #[must_use]
    pub fn holds(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// Every tensor's name, in the file's order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<(u64, String)> = self
            .by_name
            .values()
            .map(|tensor| (tensor.relative_offset, tensor.name.clone()))
            .collect();
        names.sort();
        names.into_iter().map(|(_, name)| name).collect()
    }

    /// The tensor `name` as the file keeps it: its encoding, its dimensions (the file's order) and its bytes.
    ///
    /// # Errors
    ///
    /// A tensor that is absent or cannot be read.
    pub fn raw(&mut self, name: &str) -> Result<(QuantizationType, Vec<u64>, Vec<u8>), TtsRefusal> {
        let (tensor, bytes) = self.read(name)?;
        Ok((tensor.quantization, tensor.dimensions, bytes))
    }

    fn read(&mut self, name: &str) -> Result<(TensorDescriptor, Vec<u8>), TtsRefusal> {
        let tensor = self
            .by_name
            .get(name)
            .cloned()
            .ok_or_else(|| refused(format!("the file holds no tensor `{name}`")))?;
        let length = usize::try_from(tensor.byte_len)
            .map_err(|_| refused(format!("`{name}` is past this host's memory")))?;
        let mut bytes = vec![0u8; length];
        let at = self.data_offset + tensor.relative_offset;
        match &mut self.bytes {
            TensorBytes::File(file) => file
                .seek(SeekFrom::Start(at))
                .and_then(|_| file.read_exact(&mut bytes)),
            TensorBytes::Release(files) => files.read_exact_at(&mut bytes, at),
        }
        .map_err(|error| refused(format!("`{name}` cannot be read: {error}")))?;
        Ok((tensor, bytes))
    }

    /// The tensor `name` as a `rows × cols` matrix in its own encoding, an MLX affine matrix as its values.
    ///
    /// # Errors
    ///
    /// A tensor that is absent, of other dimensions, or of an encoding no matrix keeps.
    pub fn matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<WeightMatrix, TtsRefusal> {
        let (tensor, bytes) = self.read(name)?;
        if tensor.quantization == QuantizationType::I32 {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let scales = self.affine_pairs(&format!("{stem}.scales"), rows)?;
            let biases = self.affine_pairs(&format!("{stem}.biases"), rows)?;
            if tensor.dimensions.get(1) != Some(&(rows as u64)) {
                return Err(refused(format!(
                    "`{name}` is {:?}, not {rows} rows of code words",
                    tensor.dimensions
                )));
            }
            return Ok(WeightMatrix::of_f32(
                rows,
                cols,
                affine_values(name, &bytes, (rows, cols), &scales, &biases)?,
            ));
        }
        if tensor.dimensions != [cols as u64, rows as u64] {
            return Err(refused(format!(
                "`{name}` is {:?}, not [{cols}, {rows}]",
                tensor.dimensions
            )));
        }
        Ok(WeightMatrix {
            rows,
            cols,
            values: encoded(name, tensor.quantization, bytes, cols)?,
        })
    }

    /// The tensor `name` as `f32` values in PyTorch's layout, checked against `shape` (PyTorch's order:
    /// the file's dimensions reversed, axes of one aside).
    ///
    /// # Errors
    ///
    /// A tensor that is absent or of another shape.
    pub fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, TtsRefusal> {
        let (tensor, bytes) = self.read(name)?;
        let file_shape: Vec<u64> = shape.iter().rev().map(|axis| *axis as u64).collect();
        // axes of one are no shape: a release keeps a vector as `[1, 1, n]` where the GGUF keeps `[n]`
        let squeezed = |dims: &[u64]| {
            dims.iter()
                .copied()
                .filter(|axis| *axis != 1)
                .collect::<Vec<_>>()
        };
        if squeezed(&tensor.dimensions) != squeezed(&file_shape) {
            return Err(refused(format!(
                "`{name}` is {:?}, not {file_shape:?}",
                tensor.dimensions
            )));
        }
        let count: usize = shape.iter().product();
        let row = shape.last().copied().unwrap_or(count);
        let matrix = WeightMatrix {
            rows: count / row.max(1),
            cols: row,
            values: encoded(name, tensor.quantization, bytes, row)?,
        };
        Ok(matrix.to_f32())
    }

    /// An affine matrix's `rows` rows of half pairs (`name` its `.scales` or `.biases`) as `f32`.
    fn affine_pairs(&mut self, name: &str, rows: usize) -> Result<Vec<f32>, TtsRefusal> {
        let (tensor, bytes) = self.read(name)?;
        let groups = tensor.dimensions.first().copied().unwrap_or(0) as usize;
        if tensor.dimensions != [groups as u64, rows as u64] {
            return Err(refused(format!(
                "`{name}` is {:?}, not pairs of {rows} rows",
                tensor.dimensions
            )));
        }
        let matrix = WeightMatrix {
            rows,
            cols: groups,
            values: encoded(name, tensor.quantization, bytes, groups)?,
        };
        Ok(matrix.to_f32())
    }

    /// **A convolution's weight in PyTorch's layout** `shape` (`[out, in / groups, kernel]` for a convolution,
    /// `[in, out, kernel]` for a `transposed` one): a weight-normed one's `{stem}.weight_g` and `{stem}.weight_v`
    /// folded, `w = g · v / ‖v‖` with the norm over each slice of the first axis; a release's folded `{stem}.weight`
    /// (channels-last, MLX's) turned back ([`crate::mlx`]).
    ///
    /// # Errors
    ///
    /// The parts absent or of another shape.
    pub fn weight_normed(
        &mut self,
        stem: &str,
        shape: [usize; 3],
        transposed: bool,
    ) -> Result<Vec<f32>, TtsRefusal> {
        let [first, second, third] = shape;
        if !self.holds(&format!("{stem}.weight_g")) {
            let stored = self.counted(&format!("{stem}.weight"), first * second * third)?;
            return if transposed {
                crate::mlx::transposed_channels_last_to_torch(&stored, (second, third, first))
            } else {
                crate::mlx::channels_last_to_torch(&stored, (first, third, second))
            };
        }
        let gain = self.counted(&format!("{stem}.weight_g"), first)?;
        let mut direction = self.counted(&format!("{stem}.weight_v"), first * second * third)?;
        fold_weight_norm(&gain, &mut direction, second * third);
        Ok(direction)
    }

    /// The `f32` tensor `name` of `count` values, whatever axes of one the file keeps or drops (a Snake's
    /// `alpha`, a weight norm's parts).
    ///
    /// # Errors
    ///
    /// A tensor that is absent, not `f32`, or of another count.
    pub fn counted(&mut self, name: &str, count: usize) -> Result<Vec<f32>, TtsRefusal> {
        let (tensor, bytes) = self.read(name)?;
        let held: u64 = tensor.dimensions.iter().product();
        if tensor.quantization != QuantizationType::F32 || held != count as u64 {
            return Err(refused(format!(
                "`{name}` is {:?} {:?}, not {count} f32 values",
                tensor.quantization, tensor.dimensions
            )));
        }
        Ok(floats_of(&bytes))
    }
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn halves_of(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

/// A tensor's bytes in its encoding, its rows `row` values long.
/// **An MLX affine matrix's values** (`name`, `rows × cols`): its code `words` (each row a little-endian stream of
/// codes of `words · 32 / cols` bits, the first code in the lowest bits) and its `scales` and `biases` (`rows ×
/// groups`, each group `cols / groups` columns), each value MLX's `scale · q + bias` correctly rounded in `f32` (one
/// `fma`), the value the affine kernels read. The loader's dequantisation and the oracle's both read it.
///
/// # Errors
///
/// Words that are not whole codes of the width, a code width outside 2 to 8 bits, or pairs of no whole group.
pub fn affine_values(
    name: &str,
    words: &[u8],
    (rows, cols): (usize, usize),
    scales: &[f32],
    biases: &[f32],
) -> Result<Vec<f32>, TtsRefusal> {
    let row_bytes = words.len().checked_div(rows).unwrap_or(0);
    let bits = (row_bytes * 8).checked_div(cols).unwrap_or(0);
    let groups = scales.len().checked_div(rows).unwrap_or(0);
    if rows == 0
        || words.len() != rows * row_bytes
        || !row_bytes.is_multiple_of(4)
        || row_bytes * 8 != bits * cols
        || !(2..=8).contains(&bits)
        || groups == 0
        || scales.len() != rows * groups
        || biases.len() != scales.len()
        || !cols.is_multiple_of(groups)
    {
        return Err(refused(format!(
            "`{name}` is {} bytes of words and {} pairs, not {rows} x {cols} affine values",
            words.len(),
            scales.len()
        )));
    }
    let group = cols / groups;
    let mask = (1_u64 << bits) - 1;
    let mut values = Vec::with_capacity(rows * cols);
    let pairs = scales.chunks_exact(groups).zip(biases.chunks_exact(groups));
    for (stream, (scales, biases)) in words.chunks_exact(row_bytes).zip(pairs) {
        for column in 0..cols {
            let bit = column * bits;
            // the eight bytes from the code's first, past the row's end read as zeros
            let mut window = [0_u8; 8];
            for (to, from) in window.iter_mut().zip(stream.iter().skip(bit / 8)) {
                *to = *from;
            }
            let code = (u64::from_le_bytes(window) >> (bit % 8)) & mask;
            let (scale, bias) = scales
                .get(column / group)
                .zip(biases.get(column / group))
                .ok_or_else(|| refused(format!("`{name}` has no pair of column {column}")))?;
            values.push(scale.mul_add(code as f32, *bias));
        }
    }
    Ok(values)
}

fn encoded(
    name: &str,
    quantization: QuantizationType,
    bytes: Vec<u8>,
    row: usize,
) -> Result<WeightValues, TtsRefusal> {
    Ok(match quantization {
        QuantizationType::F32 => WeightValues::F32(floats_of(&bytes)),
        QuantizationType::F16 => WeightValues::F16(halves_of(&bytes)),
        QuantizationType::Bf16 => WeightValues::Bf16(halves_of(&bytes)),
        QuantizationType::Q8_0 if row.is_multiple_of(Q8_0_ELEMENTS) => WeightValues::Q8_0(bytes),
        QuantizationType::Q4K if row.is_multiple_of(K_QUANT_ELEMENTS) => WeightValues::Q4K(bytes),
        QuantizationType::Q4_0 if row.is_multiple_of(Q4_0_ELEMENTS) => WeightValues::Q4_0(bytes),
        other => {
            return Err(refused(format!(
                "`{name}` is {other:?}, which this reader does not keep"
            )));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{Q4Blocks, WeightMatrix, WeightValues, decode_q4_blocks, fold_weight_norm};
    use tenta_quant::fp16_to_f32;

    /// ggml's `get_scale_min_k4`: sub-block `j`'s six-bit scale and minimum of a `Q4_K` block's twelve bytes.
    fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    }

    /// ggml's `dequantize_row_q4_K` for one block, written from its definition here, apart from the registry's.
    fn ggml_q4_k(block: &[u8]) -> Vec<f32> {
        let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let (scales, qs) = (&block[4..16], &block[16..144]);
        let mut out = Vec::with_capacity(256);
        for pair in 0..4 {
            let codes = &qs[32 * pair..32 * pair + 32];
            for (half, shift) in [(0, 0), (1, 4)] {
                let (sc, m) = scale_min_k4(2 * pair + half, scales);
                let (d1, m1) = (d * f32::from(sc), dmin * f32::from(m));
                out.extend(
                    codes
                        .iter()
                        .map(|q| d1 * f32::from((q >> shift) & 0xF) - m1),
                );
            }
        }
        out
    }

    /// **The registry's `Q4_K` and `Q4_0` are ggml's**, on hand-built blocks: every six-bit scale and minimum field
    /// (the high two bits of the last four included), both nibbles of every code byte, and `Q4_0`'s bias of eight.
    ///
    /// **Mutation caught.** A sub-block's scale or minimum read from the wrong bits, the nibbles of a pair swapped, the
    /// minimum added, or `Q4_0`'s halves interleaved.
    #[test]
    fn the_4_bit_blocks_decode_as_ggml_defines_them() {
        let mut block = vec![0_u8; 144];
        block[..2].copy_from_slice(&0x3400_u16.to_le_bytes()); // d = 0.25
        block[2..4].copy_from_slice(&0x3c00_u16.to_le_bytes()); // dmin = 1
        for (index, byte) in block[4..16].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(37).wrapping_add(0xC5);
        }
        for (index, byte) in block[16..].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(29).wrapping_add(7);
        }
        let mut values = vec![0.0; 256];
        decode_q4_blocks(Q4Blocks::Q4K, &block, &mut values).expect("Q4_K");
        assert_eq!(values, ggml_q4_k(&block));
        // two blocks a row: the second block's values follow the first's
        let matrix = WeightMatrix {
            rows: 1,
            cols: 512,
            values: WeightValues::Q4K([block.clone(), block.clone()].concat()),
        };
        let mut row = vec![0.0; 512];
        matrix.row_into(0, &mut row);
        assert_eq!(&row[..256], values.as_slice());
        assert_eq!(&row[256..], values.as_slice());

        // Q4_0: d = 0.5, byte i holds element i (low nibble) and element i + 16 (high)
        let mut q4_0 = vec![0x00, 0x38];
        q4_0.extend((0..16_u8).map(|i| i | ((15 - i) << 4)));
        let mut values = vec![0.0; 32];
        decode_q4_blocks(Q4Blocks::Q4_0, &q4_0, &mut values).expect("Q4_0");
        let expected: Vec<f32> = (0..32)
            .map(|e| {
                let code = if e < 16 { e } else { 15 - (e - 16) };
                0.5 * (code as f32 - 8.0)
            })
            .collect();
        assert_eq!(values, expected);
        assert!(
            decode_q4_blocks(Q4Blocks::Q4_0, &q4_0[..17], &mut values).is_err(),
            "a part of a block"
        );
    }

    #[test]
    fn a_q8_0_row_is_its_scale_times_its_codes() {
        // two rows of one block: scale 0.5 (0x3800) and 2.0 (0x4000)
        let mut bytes = Vec::new();
        for (scale, base) in [(0x3800u16, 1i8), (0x4000u16, -3i8)] {
            bytes.extend_from_slice(&scale.to_le_bytes());
            bytes.extend((0..32).map(|index| (base + index as i8) as u8));
        }
        let matrix = WeightMatrix {
            rows: 2,
            cols: 32,
            values: WeightValues::Q8_0(bytes),
        };
        let mut row = vec![0.0; 32];
        matrix.row_into(1, &mut row);
        // a row of two blocks keeps the second block's first value in place
        let wide = WeightMatrix {
            rows: 1,
            cols: 64,
            values: match &matrix.values {
                WeightValues::Q8_0(bytes) => WeightValues::Q8_0(bytes.clone()),
                _ => unreachable!(),
            },
        };
        let mut both = vec![0.0; 64];
        wide.row_into(0, &mut both);
        assert_eq!(both[32], -6.0);
        assert_eq!(both[63], 56.0);
        assert_eq!(row[0], -6.0);
        assert_eq!(row[31], 56.0);
        matrix.row_into(0, &mut row);
        assert_eq!(row[3], 2.0);
    }

    #[test]
    fn weight_norm_folds_to_its_gain_over_each_slice() {
        let mut direction = vec![3.0, 4.0, 0.0, 2.0];
        fold_weight_norm(&[10.0, 1.0], &mut direction, 2);
        assert_eq!(direction, vec![6.0, 8.0, 0.0, 1.0]);
    }
}
