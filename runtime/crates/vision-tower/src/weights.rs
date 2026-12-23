// =============================================================================
// File: weights.rs
// Description: The tower's weights: matrices kept in their stored type (F32, BF16, F16, Q8_0) and widened one output row at a time, the parts a tower is made of, and the loader that reads them from a `qwen3vl_merger` mmproj GGUF through the workspace's GGUF reader with every shape checked.
// Example: let (parts, sha256) = weights::load(path)?;
// =============================================================================

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use tenta_model_formats::{
    GgufByteOrder, GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, MetadataValue,
    QuantizationType, TensorDescriptor,
};

use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS as Q8_0_BLOCK, fp16_to_f32 as f16_to_f32};

use crate::{TowerShape, VisionError};

/// The projector this reference implements.
const PROJECTOR: &str = "qwen3vl_merger";
/// The rotary base llama.cpp's `qwen3vl.cpp` passes to `ggml_rope_multi` (not in the file).
const VISION_ROPE_THETA: f64 = 10_000.0;

/// A bfloat16 value widened to binary32 (exact).
#[must_use]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[derive(Clone, Debug, PartialEq)]
enum Storage {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    F16(Vec<u16>),
    /// Raw Q8_0 blocks, `inputs / 32` blocks per output row.
    Q8_0(Vec<u8>),
}

/// A weight matrix as GGUF stores it, `[inputs, outputs]` with `inputs` innermost: output `o`'s
/// weights are `inputs` consecutive values. It stays in its stored type and is widened to binary32
/// one output row at a time.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredMatrix {
    inputs: usize,
    outputs: usize,
    storage: Storage,
}

impl StoredMatrix {
    /// A binary32 matrix; `values` holds `outputs` rows of `inputs` values.
    ///
    /// # Errors
    /// [`VisionError::Parts`] when `values` is not `inputs * outputs` long.
    pub fn from_f32(inputs: usize, outputs: usize, values: Vec<f32>) -> Result<Self, VisionError> {
        if values.len() != inputs * outputs || inputs == 0 || outputs == 0 {
            return Err(VisionError::Parts("a matrix is not inputs * outputs"));
        }
        Ok(Self {
            inputs,
            outputs,
            storage: Storage::F32(values),
        })
    }

    /// A bfloat16 matrix as stored; `bits` holds `outputs` rows of `inputs` values.
    ///
    /// # Errors
    /// [`VisionError::Parts`] when `bits` is not `inputs * outputs` long.
    pub fn from_bf16(inputs: usize, outputs: usize, bits: Vec<u16>) -> Result<Self, VisionError> {
        if bits.len() != inputs * outputs || inputs == 0 || outputs == 0 {
            return Err(VisionError::Parts("a matrix is not inputs * outputs"));
        }
        Ok(Self {
            inputs,
            outputs,
            storage: Storage::Bf16(bits),
        })
    }

    /// Values per output row.
    #[must_use]
    pub const fn inputs(&self) -> usize {
        self.inputs
    }

    /// Output rows.
    #[must_use]
    pub const fn outputs(&self) -> usize {
        self.outputs
    }

    /// Output `o`'s weights widened to binary32 into `row` (`inputs` long): exactly for F32, BF16
    /// and F16, `f16 scale * i8` for Q8_0. `false` when `o` or `row` is out of range.
    pub fn row_into(&self, o: usize, row: &mut [f32]) -> bool {
        let n = self.inputs;
        if o >= self.outputs || row.len() != n {
            return false;
        }
        match &self.storage {
            Storage::F32(values) => match values.get(o * n..(o + 1) * n) {
                Some(src) => row.copy_from_slice(src),
                None => return false,
            },
            Storage::Bf16(values) => match values.get(o * n..(o + 1) * n) {
                Some(src) => {
                    for (dst, bits) in row.iter_mut().zip(src) {
                        *dst = bf16_to_f32(*bits);
                    }
                }
                None => return false,
            },
            Storage::F16(values) => match values.get(o * n..(o + 1) * n) {
                Some(src) => {
                    for (dst, bits) in row.iter_mut().zip(src) {
                        *dst = f16_to_f32(*bits);
                    }
                }
                None => return false,
            },
            Storage::Q8_0(bytes) => {
                let row_bytes = n / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
                let Some(src) = bytes.get(o * row_bytes..(o + 1) * row_bytes) else {
                    return false;
                };
                return dequantize_q8_0(src, row);
            }
        }
        true
    }
}

/// Q8_0 blocks to binary32: each value is `f16 scale * i8 code`, exact in binary32.
pub(crate) fn dequantize_q8_0(blocks: &[u8], out: &mut [f32]) -> bool {
    let (blocks, rest) = blocks.as_chunks::<Q8_0_BLOCK_BYTES>();
    let (values, tail) = out.as_chunks_mut::<Q8_0_BLOCK>();
    if !rest.is_empty() || !tail.is_empty() || blocks.len() != values.len() {
        return false;
    }
    for (block, values) in blocks.iter().zip(values) {
        let (scale, codes) = block.split_first_chunk::<2>().unwrap_or((&[0, 0], &[]));
        let scale = f16_to_f32(u16::from_le_bytes(*scale));
        for (dst, code) in values.iter_mut().zip(codes) {
            *dst = scale * f32::from(code.cast_signed());
        }
    }
    true
}

/// One transformer block's weights.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockWeights {
    /// `v.blk.N.ln1.{weight,bias}`, `hidden` each.
    pub ln1_weight: Vec<f32>,
    pub ln1_bias: Vec<f32>,
    /// `v.blk.N.attn_qkv`: `hidden` to `3 * hidden` (Q, then K, then V; head `h` at `h * head_dim`).
    pub qkv: StoredMatrix,
    pub qkv_bias: Vec<f32>,
    /// `v.blk.N.attn_out`: `hidden` to `hidden`.
    pub out: StoredMatrix,
    pub out_bias: Vec<f32>,
    /// `v.blk.N.ln2.{weight,bias}`.
    pub ln2_weight: Vec<f32>,
    pub ln2_bias: Vec<f32>,
    /// `v.blk.N.ffn_up`: `hidden` to `ffn`.
    pub up: StoredMatrix,
    pub up_bias: Vec<f32>,
    /// `v.blk.N.ffn_down`: `ffn` to `hidden`.
    pub down: StoredMatrix,
    pub down_bias: Vec<f32>,
}

/// Everything a tower is made of.
#[derive(Clone, Debug, PartialEq)]
pub struct TowerParts {
    pub shape: TowerShape,
    /// `v.patch_embd.weight`: `hidden` rows of `3 * patch * patch` values (channel, kernel row,
    /// kernel column), the same layout as a patch vector.
    pub patch_weight0: Vec<f32>,
    /// `v.patch_embd.weight.1`, the second temporal tap, same layout.
    pub patch_weight1: Vec<f32>,
    /// `v.patch_embd.bias`.
    pub patch_bias: Vec<f32>,
    /// `v.position_embd.weight`: `side * side` rows of `hidden`, row `y * side + x`.
    pub position_table: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    /// `v.post_ln.{weight,bias}`.
    pub post_ln_weight: Vec<f32>,
    pub post_ln_bias: Vec<f32>,
    /// `mm.0`: `4 * hidden` to `4 * hidden`.
    pub merger_up: StoredMatrix,
    pub merger_up_bias: Vec<f32>,
    /// `mm.2`: `4 * hidden` to `output_width`.
    pub merger_down: StoredMatrix,
    pub merger_down_bias: Vec<f32>,
}

fn check_len(values: &[f32], len: usize, what: &'static str) -> Result<(), VisionError> {
    if values.len() == len {
        Ok(())
    } else {
        Err(VisionError::Parts(what))
    }
}

fn check_matrix(
    matrix: &StoredMatrix,
    inputs: usize,
    outputs: usize,
    what: &'static str,
) -> Result<(), VisionError> {
    if matrix.inputs == inputs && matrix.outputs == outputs {
        Ok(())
    } else {
        Err(VisionError::Parts(what))
    }
}

impl TowerParts {
    pub(crate) fn check(&self) -> Result<(), VisionError> {
        let s = &self.shape;
        let (h, f) = (s.hidden, s.ffn);
        check_len(
            &self.patch_weight0,
            h * s.patch_values(),
            "v.patch_embd.weight",
        )?;
        check_len(
            &self.patch_weight1,
            h * s.patch_values(),
            "v.patch_embd.weight.1",
        )?;
        check_len(&self.patch_bias, h, "v.patch_embd.bias")?;
        check_len(
            &self.position_table,
            s.position_side * s.position_side * h,
            "v.position_embd.weight",
        )?;
        if self.blocks.len() != s.blocks {
            return Err(VisionError::Parts("the block count"));
        }
        for block in &self.blocks {
            check_len(&block.ln1_weight, h, "ln1.weight")?;
            check_len(&block.ln1_bias, h, "ln1.bias")?;
            check_matrix(&block.qkv, h, 3 * h, "attn_qkv.weight")?;
            check_len(&block.qkv_bias, 3 * h, "attn_qkv.bias")?;
            check_matrix(&block.out, h, h, "attn_out.weight")?;
            check_len(&block.out_bias, h, "attn_out.bias")?;
            check_len(&block.ln2_weight, h, "ln2.weight")?;
            check_len(&block.ln2_bias, h, "ln2.bias")?;
            check_matrix(&block.up, h, f, "ffn_up.weight")?;
            check_len(&block.up_bias, f, "ffn_up.bias")?;
            check_matrix(&block.down, f, h, "ffn_down.weight")?;
            check_len(&block.down_bias, h, "ffn_down.bias")?;
        }
        check_len(&self.post_ln_weight, h, "v.post_ln.weight")?;
        check_len(&self.post_ln_bias, h, "v.post_ln.bias")?;
        let m = s.merged_width();
        check_matrix(&self.merger_up, m, m, "mm.0.weight")?;
        check_len(&self.merger_up_bias, m, "mm.0.bias")?;
        check_matrix(&self.merger_down, m, s.output_width, "mm.2.weight")?;
        check_len(&self.merger_down_bias, s.output_width, "mm.2.bias")?;
        Ok(())
    }
}

/// The open file and the document read from it.
pub(crate) struct MmprojTensors<'a> {
    file: File,
    document: &'a GgufDocument,
}

pub(crate) fn as_count(document: &GgufDocument, key: &'static str) -> Result<usize, VisionError> {
    match document.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => {
            usize::try_from(*value).map_err(|_| VisionError::Metadata {
                key,
                reason: "does not fit a usize",
            })
        }
        Some(_) => Err(VisionError::Metadata {
            key,
            reason: "is not an unsigned integer",
        }),
        None => Err(VisionError::Metadata {
            key,
            reason: "is missing",
        }),
    }
}

/// A float key, narrowed to the binary32 it was written as.
pub(crate) fn float(document: &GgufDocument, key: &'static str) -> Result<f32, VisionError> {
    document
        .metadata(key)
        .and_then(MetadataValue::as_f64)
        .map(|value| value as f32)
        .ok_or(VisionError::Metadata {
            key,
            reason: "is missing or not a float",
        })
}

impl<'a> MmprojTensors<'a> {
    /// The tensors of `document`, read from the file at `path`.
    pub(crate) fn open(path: &Path, document: &'a GgufDocument) -> Result<Self, VisionError> {
        Ok(Self {
            file: File::open(path)?,
            document,
        })
    }

    fn descriptor(&self, name: &str) -> Result<&TensorDescriptor, VisionError> {
        self.document
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| VisionError::MissingTensor(name.to_owned()))
    }

    /// The tensor's exact bytes, after its dimensions are checked against `expected`.
    fn bytes(
        &mut self,
        name: &str,
        expected: &[u64],
    ) -> Result<(QuantizationType, Vec<u8>), VisionError> {
        let descriptor = self.descriptor(name)?;
        if descriptor.dimensions != expected {
            return Err(VisionError::TensorShape {
                name: name.to_owned(),
                expected: expected.to_vec(),
                found: descriptor.dimensions.clone(),
            });
        }
        let elements: u64 = expected.iter().product();
        let quantization = descriptor.quantization;
        let wanted = match quantization {
            QuantizationType::F32 => elements.checked_mul(4),
            QuantizationType::Bf16 | QuantizationType::F16 => elements.checked_mul(2),
            QuantizationType::Q8_0 => {
                let row = expected.first().copied().unwrap_or(0);
                if !row.is_multiple_of(Q8_0_BLOCK as u64) {
                    return Err(VisionError::TensorLength(name.to_owned()));
                }
                (elements / Q8_0_BLOCK as u64).checked_mul(Q8_0_BLOCK_BYTES as u64)
            }
            other => {
                return Err(VisionError::TensorType {
                    name: name.to_owned(),
                    ggml_type: other.ggml_type(),
                });
            }
        };
        if wanted != Some(descriptor.byte_len) {
            return Err(VisionError::TensorLength(name.to_owned()));
        }
        let offset = self
            .document
            .data_offset()
            .checked_add(descriptor.relative_offset)
            .ok_or_else(|| VisionError::TensorLength(name.to_owned()))?;
        let len = usize::try_from(descriptor.byte_len)
            .map_err(|_| VisionError::TensorLength(name.to_owned()))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| VisionError::Allocation)?;
        bytes.resize(len, 0);
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(&mut bytes)?;
        Ok((quantization, bytes))
    }

    pub(crate) fn matrix(
        &mut self,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<StoredMatrix, VisionError> {
        let (quantization, bytes) = self.bytes(name, &[inputs as u64, outputs as u64])?;
        let storage = match quantization {
            QuantizationType::F32 => Storage::F32(f32_values(&bytes)?),
            QuantizationType::Bf16 => Storage::Bf16(u16_values(&bytes)?),
            QuantizationType::F16 => Storage::F16(u16_values(&bytes)?),
            QuantizationType::Q8_0 => Storage::Q8_0(bytes),
            other => {
                return Err(VisionError::TensorType {
                    name: name.to_owned(),
                    ggml_type: other.ggml_type(),
                });
            }
        };
        Ok(StoredMatrix {
            inputs,
            outputs,
            storage,
        })
    }

    /// Any tensor, widened to binary32 in stored order.
    pub(crate) fn values(&mut self, name: &str, expected: &[u64]) -> Result<Vec<f32>, VisionError> {
        let (quantization, bytes) = self.bytes(name, expected)?;
        match quantization {
            QuantizationType::F32 => f32_values(&bytes),
            QuantizationType::Bf16 => {
                Ok(u16_values(&bytes)?.into_iter().map(bf16_to_f32).collect())
            }
            QuantizationType::F16 => Ok(u16_values(&bytes)?.into_iter().map(f16_to_f32).collect()),
            QuantizationType::Q8_0 => {
                let mut out = zeroed(bytes.len() / Q8_0_BLOCK_BYTES * Q8_0_BLOCK)?;
                if dequantize_q8_0(&bytes, &mut out) {
                    Ok(out)
                } else {
                    Err(VisionError::TensorLength(name.to_owned()))
                }
            }
            other => Err(VisionError::TensorType {
                name: name.to_owned(),
                ggml_type: other.ggml_type(),
            }),
        }
    }
}

pub(crate) fn zeroed(len: usize) -> Result<Vec<f32>, VisionError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| VisionError::Allocation)?;
    out.resize(len, 0.0);
    Ok(out)
}

fn f32_values(bytes: &[u8]) -> Result<Vec<f32>, VisionError> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len() / 4)
        .map_err(|_| VisionError::Allocation)?;
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c)),
    );
    Ok(out)
}

fn u16_values(bytes: &[u8]) -> Result<Vec<u16>, VisionError> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len() / 2)
        .map_err(|_| VisionError::Allocation)?;
    out.extend(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c)),
    );
    Ok(out)
}

/// The admitted little-endian GGUF at `path`, whose `clip.projector_type` is `projector` (`otherwise` says that it is
/// not).
pub(crate) fn document(
    path: &Path,
    projector: &str,
    otherwise: &'static str,
) -> Result<GgufReadConstruction<io::Empty>, VisionError> {
    let mut read = GgufReadConstruction::<io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        GgufLimits::default(),
    );
    if GgufDocument::read(&mut read, None).is_err() {
        return Err(VisionError::Gguf(format!("{:?}", read.refusal())));
    }
    let Some(document) = read.document() else {
        return Err(VisionError::Gguf(format!("{:?}", read.refusal())));
    };
    if document.byte_order() != GgufByteOrder::Little {
        return Err(VisionError::Metadata {
            key: "GGUF byte order",
            reason: "is not little-endian",
        });
    }
    match document.metadata("clip.projector_type") {
        Some(MetadataValue::String(value)) if value == projector => Ok(read),
        Some(_) => Err(VisionError::Metadata {
            key: "clip.projector_type",
            reason: otherwise,
        }),
        None => Err(VisionError::Metadata {
            key: "clip.projector_type",
            reason: "is missing",
        }),
    }
}

/// Reads a `qwen3vl_merger` mmproj GGUF: the geometry from its metadata, every tensor with its shape
/// checked. Returns the parts and the file's SHA-256.
pub(crate) fn load(path: &Path) -> Result<(TowerParts, [u8; 32]), VisionError> {
    let read = document(path, PROJECTOR, "is not qwen3vl_merger")?;
    let Some(document) = read.document() else {
        return Err(VisionError::Gguf(format!("{:?}", read.refusal())));
    };
    if as_count(document, "clip.vision.spatial_merge_size")? != crate::MERGE {
        return Err(VisionError::Metadata {
            key: "clip.vision.spatial_merge_size",
            reason: "is not 2",
        });
    }
    let layer_norm_eps = float(document, "clip.vision.attention.layer_norm_epsilon")?;
    let hidden = as_count(document, "clip.vision.embedding_length")?;
    let mut source = MmprojTensors::open(path, document)?;
    let positions = source.descriptor("v.position_embd.weight")?;
    let rows = positions.dimensions.get(1).copied().unwrap_or(0);
    let side = rows.isqrt();
    if side * side != rows || rows == 0 {
        return Err(VisionError::TensorShape {
            name: "v.position_embd.weight".to_owned(),
            expected: vec![hidden as u64, side * side],
            found: positions.dimensions.clone(),
        });
    }
    let shape = TowerShape {
        hidden,
        heads: as_count(document, "clip.vision.attention.head_count")?,
        ffn: as_count(document, "clip.vision.feed_forward_length")?,
        blocks: as_count(document, "clip.vision.block_count")?,
        patch: as_count(document, "clip.vision.patch_size")?,
        position_side: usize::try_from(side).map_err(|_| VisionError::Metadata {
            key: "v.position_embd.weight",
            reason: "side does not fit a usize",
        })?,
        output_width: as_count(document, "clip.vision.projection_dim")?,
        layer_norm_eps,
        rope_theta: VISION_ROPE_THETA,
    };
    shape.check()?;
    let (h, f, p) = (shape.hidden as u64, shape.ffn as u64, shape.patch as u64);
    let conv = [p, p, 3, h];
    let patch_weight0 = source.values("v.patch_embd.weight", &conv)?;
    let patch_weight1 = source.values("v.patch_embd.weight.1", &conv)?;
    let patch_bias = source.values("v.patch_embd.bias", &[h])?;
    let position_table = source.values("v.position_embd.weight", &[h, side * side])?;
    let mut blocks = Vec::with_capacity(shape.blocks);
    for i in 0..shape.blocks {
        let name = |suffix: &str| format!("v.blk.{i}.{suffix}");
        blocks.push(BlockWeights {
            ln1_weight: source.values(&name("ln1.weight"), &[h])?,
            ln1_bias: source.values(&name("ln1.bias"), &[h])?,
            qkv: source.matrix(&name("attn_qkv.weight"), shape.hidden, 3 * shape.hidden)?,
            qkv_bias: source.values(&name("attn_qkv.bias"), &[3 * h])?,
            out: source.matrix(&name("attn_out.weight"), shape.hidden, shape.hidden)?,
            out_bias: source.values(&name("attn_out.bias"), &[h])?,
            ln2_weight: source.values(&name("ln2.weight"), &[h])?,
            ln2_bias: source.values(&name("ln2.bias"), &[h])?,
            up: source.matrix(&name("ffn_up.weight"), shape.hidden, shape.ffn)?,
            up_bias: source.values(&name("ffn_up.bias"), &[f])?,
            down: source.matrix(&name("ffn_down.weight"), shape.ffn, shape.hidden)?,
            down_bias: source.values(&name("ffn_down.bias"), &[h])?,
        });
    }
    let m = shape.merged_width();
    let parts = TowerParts {
        patch_weight0,
        patch_weight1,
        patch_bias,
        position_table,
        blocks,
        post_ln_weight: source.values("v.post_ln.weight", &[h])?,
        post_ln_bias: source.values("v.post_ln.bias", &[h])?,
        merger_up: source.matrix("mm.0.weight", m, m)?,
        merger_up_bias: source.values("mm.0.bias", &[m as u64])?,
        merger_down: source.matrix("mm.2.weight", m, shape.output_width)?,
        merger_down_bias: source.values("mm.2.bias", &[shape.output_width as u64])?,
        shape,
    };
    Ok((parts, document.sha256()))
}
