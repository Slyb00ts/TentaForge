// =============================================================================
// File: weights.rs
// Description: VoxCPM2's tensors read from a GGUF file by name: matrices kept in their own encoding and read a row at a time as f32, vectors as f32, the AudioVAE's weight-normed convolutions folded.
// Example: let mut file = GgufTensors::open(path)?; let q = file.matrix("tslm.blk.0.attn_q.weight", 2048, 2048)?;
// =============================================================================

//! A matrix keeps the file's encoding (`Q8_0`, `F16`, `BF16` or `F32`) and gives one row at a time as
//! `f32`: every value is the encoding's own (`Q8_0`: the block's half-precision scale times the code, in
//! `f32`), so a row read here is the row every backend's kernel reads. The AudioVAE's convolutions are
//! stored as weight norm's two parts (`weight_g`, `weight_v`) and folded once at the load: `w = g · v /
//! ‖v‖`, the norm over every axis but the first of PyTorch's layout, which is a convolution's output
//! channel and a transposed convolution's input channel (`torch.nn.utils.weight_norm`'s `dim = 0`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tenta_model_formats::{
    GgufHeader, GgufLimits, GgufReadConstruction, GgufReadInput, QuantizationType, TensorDescriptor,
};
use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS, fp16_to_f32};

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

/// **A GGUF file's tensors by name**, read from the file on demand.
pub struct GgufTensors {
    file: File,
    data_offset: u64,
    header: GgufHeader,
    by_name: HashMap<String, TensorDescriptor>,
}

impl GgufTensors {
    /// Opens `path` and reads its header and tensor directory.
    ///
    /// # Errors
    ///
    /// A file that cannot be opened or whose header the reader refuses.
    pub fn open(path: &Path) -> Result<Self, TtsRefusal> {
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
            file,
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
        self.file
            .seek(SeekFrom::Start(self.data_offset + tensor.relative_offset))
            .and_then(|_| self.file.read_exact(&mut bytes))
            .map_err(|error| refused(format!("`{name}` cannot be read: {error}")))?;
        Ok((tensor, bytes))
    }

    /// The tensor `name` as a `rows × cols` matrix in its own encoding.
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
    /// the file's dimensions reversed).
    ///
    /// # Errors
    ///
    /// A tensor that is absent or of another shape.
    pub fn floats(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, TtsRefusal> {
        let (tensor, bytes) = self.read(name)?;
        let file_shape: Vec<u64> = shape.iter().rev().map(|axis| *axis as u64).collect();
        if tensor.dimensions != file_shape {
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

    /// **A weight-normed convolution folded**: `{stem}.weight_g` and `{stem}.weight_v` of PyTorch's shape
    /// `shape` (`[out, in / groups, kernel]` for a convolution, `[in, out, kernel]` for a transposed one),
    /// `w = g · v / ‖v‖` with the norm over each slice of the first axis.
    ///
    /// # Errors
    ///
    /// Either part absent or of another shape.
    pub fn weight_normed(&mut self, stem: &str, shape: [usize; 3]) -> Result<Vec<f32>, TtsRefusal> {
        let [first, second, third] = shape;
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
        other => {
            return Err(refused(format!(
                "`{name}` is {other:?}, which this reader does not keep"
            )));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{WeightMatrix, WeightValues, fold_weight_norm};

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
