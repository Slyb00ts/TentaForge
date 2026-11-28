// =============================================================================
// File: mlx.rs
// Description: Reads MLX quantized weights out of a safetensors document or an NPZ archive: each `weight` with its `scales` and `biases`, its mode, bits and group, held to what `config.json` declares and to the model's declared width; no value is decoded here.
// Example: let quantized = mlx_quantized_tensors(&document, read_mlx_quantization(&config)?.as_ref(), &|_| None)?;
// =============================================================================

//! **What an MLX quantized weight is in a file** (TF-P02-079; the design is
//! `evidence/TF-P02-079/mlx-support-design-20261006.md`, accepted by the PM on 2026-10-06):
//!
//! - `module.weight`: `U32`, `[rows, columns · bits / 32]`, the packed codes;
//! - `module.scales`: `[rows, columns / group]`, in the model's dtype (F16, BF16 or F32) for the
//!   affine mode, `U8` exponents for the MX modes;
//! - `module.biases`: the affine mode's, the same shape and dtype as the scales; the MX modes have
//!   none.
//!
//! **The settings come from the declaration, never from the shapes alone**: four bits at group 64
//! and eight at group 32 store the same shapes. `config.json`'s `quantization` (or
//! `quantization_config`) declares `bits`, `group_size` and `mode` for the file, and may override
//! them per module — or set a module to `false`, unquantized. A file that declares nothing (jina
//! v5's MLX export) is read only with the model's declared width of each weight, from which the
//! bits and group follow. Whatever the source, the result is held to the stored shapes, and a
//! disagreement is refused, not resolved.
//!
//! **Two containers, one reading.** MLX writes the same three tensors into a safetensors file or,
//! with `mx.savez`, into an NPZ archive whose members are `<name>.npy` (`python/src/load.cpp`,
//! `mlx_savez_helper`, at `ml-explore/mlx` `2b2bb497`). [`MlxTensorSource`] is what the reading
//! needs of either: each tensor's name, MLX dtype and shape. An NPY member's dtype is MLX's own
//! spelling (`mlx/io/load.cpp`, `dtype_to_array_protocol`): `<u4` for codes, `<f2`, `<f4` and `<V2`
//! for F16, F32 and BF16 scales and biases, `|u1` for the MX modes' scales. NPY has no bfloat16;
//! MLX writes it as a two-byte void in the writer's byte order, which is `<V2` on every
//! little-endian host. That is read as BF16 only under the explicit [`MlxSourceProfile`]; a `|V2`
//! (no byte order, never MLX's spelling), a big-endian array (`>`), and a quantized array in
//! Fortran order with more than one dimension past one are refused by name, because their bytes are
//! not the little-endian row-major stream the codes and scales are defined over. Archives saved to
//! a path are read; non-seekable streams with redundant ZIP64 sizes are refused as
//! `Unsupported("redundant local ZIP64 fields")`.

use crate::hf;
use crate::json::{self, JsonValue};
use crate::npy::{ByteOrder, MlxNumericDtype, MlxSourceProfile, NpyEndian};
use crate::npz::NpzDocument;
use crate::safetensors::{SafetensorsDocument, SafetensorsDtype};
use std::fmt;

/// **A document whose tensors MLX's quantized reading lists**: a safetensors file, or an NPZ archive
/// as `mx.savez` writes it. The reading needs each tensor's name, its MLX dtype and its shape, never
/// its values.
pub trait MlxTensorSource {
    /// Every tensor's name, in the document's order.
    fn mlx_names(&self) -> Vec<&str>;

    /// The tensor named `name`: its MLX dtype — or why its stored dtype is not one the reading can
    /// take as stored — and its shape; `None` when the document has no such tensor.
    fn mlx_tensor(&self, name: &str) -> Option<(Result<MlxNumericDtype, &'static str>, &[u64])>;
}

impl MlxTensorSource for SafetensorsDocument {
    fn mlx_names(&self) -> Vec<&str> {
        self.tensors()
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect()
    }

    fn mlx_tensor(&self, name: &str) -> Option<(Result<MlxNumericDtype, &'static str>, &[u64])> {
        let tensor = self.tensor(name)?;
        let dtype = match tensor.dtype {
            SafetensorsDtype::Bool => Ok(MlxNumericDtype::Bool),
            SafetensorsDtype::I8 => Ok(MlxNumericDtype::Int8),
            SafetensorsDtype::I16 => Ok(MlxNumericDtype::Int16),
            SafetensorsDtype::I32 => Ok(MlxNumericDtype::Int32),
            SafetensorsDtype::I64 => Ok(MlxNumericDtype::Int64),
            SafetensorsDtype::U8 => Ok(MlxNumericDtype::Uint8),
            SafetensorsDtype::U16 => Ok(MlxNumericDtype::Uint16),
            SafetensorsDtype::U32 => Ok(MlxNumericDtype::Uint32),
            SafetensorsDtype::U64 => Ok(MlxNumericDtype::Uint64),
            SafetensorsDtype::F16 => Ok(MlxNumericDtype::Float16),
            SafetensorsDtype::Bf16 => Ok(MlxNumericDtype::Bfloat16),
            SafetensorsDtype::F32 => Ok(MlxNumericDtype::Float32),
            SafetensorsDtype::F64 => Ok(MlxNumericDtype::Float64),
            SafetensorsDtype::C64 => Ok(MlxNumericDtype::Complex64),
            _ => Err("a dtype MLX does not have"),
        };
        Some((dtype, &tensor.shape))
    }
}

impl MlxTensorSource for NpzDocument<'_> {
    fn mlx_names(&self) -> Vec<&str> {
        self.members()
            .iter()
            .filter(|member| member.array().is_some())
            .map(|member| member.entry().key())
            .collect()
    }

    fn mlx_tensor(&self, name: &str) -> Option<(Result<MlxNumericDtype, &'static str>, &[u64])> {
        let array = self
            .members()
            .iter()
            .find(|member| member.entry().key() == name)?
            .array()?;
        let stored = array.dtype();
        let dtype = stored
            .mlx_numeric_dtype(MlxSourceProfile::V0_31_0)
            .map_err(|_| "a stored dtype MLX does not have")
            .and_then(|dtype| match stored.order {
                ByteOrder::Little | ByteOrder::Native(NpyEndian::Little) => Ok(dtype),
                ByteOrder::Independent if stored.item_bytes <= 1 => Ok(dtype),
                ByteOrder::Independent => {
                    Err("a two-byte void with no byte order, which is not MLX's bfloat16 (`<V2`)")
                }
                ByteOrder::Big | ByteOrder::Native(NpyEndian::Big) => Err("a big-endian array"),
            })
            .and_then(|dtype| {
                let spread = array.shape().iter().filter(|extent| **extent > 1).count();
                if array.fortran_order() && spread > 1 {
                    Err("an array in Fortran order")
                } else {
                    Ok(dtype)
                }
            });
        Some((dtype, array.shape()))
    }
}

/// MLX's quantization modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlxMode {
    /// `scale · q + bias` per group; 2, 3, 4, 5, 6 or 8 bits at group 32, 64 or 128.
    Affine,
    /// E2M1 values, one E8M0 exponent per 32.
    Mxfp4,
    /// E4M3 values, one E8M0 exponent per 32.
    Mxfp8,
    /// E2M1 values, one E4M3 scale per 16.
    Nvfp4,
}

impl MlxMode {
    fn parse(text: &str) -> Result<Self, MlxError> {
        match text {
            "affine" => Ok(Self::Affine),
            "mxfp4" => Ok(Self::Mxfp4),
            "mxfp8" => Ok(Self::Mxfp8),
            "nvfp4" => Ok(Self::Nvfp4),
            other => Err(MlxError::Declaration(format!("an unknown mode `{other}`"))),
        }
    }

    /// Whether `bits` at `group` is a setting this mode has.
    #[must_use]
    pub const fn admits(self, bits: u32, group: u32) -> bool {
        match self {
            Self::Affine => matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(group, 32 | 64 | 128),
            Self::Mxfp4 => bits == 4 && group == 32,
            Self::Mxfp8 => bits == 8 && group == 32,
            Self::Nvfp4 => bits == 4 && group == 16,
        }
    }
}

/// One declared setting: bits, group and mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlxSetting {
    pub bits: u32,
    pub group: u32,
    pub mode: MlxMode,
}

/// **What `config.json` declares**: the file's setting, and each overridden module's — `None` for a
/// module the file leaves unquantized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxQuantization {
    pub default: MlxSetting,
    pub overrides: Vec<(String, Option<MlxSetting>)>,
}

impl MlxQuantization {
    /// The setting declared for `module`: its override, else the file's; `None` when the module
    /// is declared unquantized.
    #[must_use]
    pub fn of(&self, module: &str) -> Option<MlxSetting> {
        match self.overrides.iter().find(|(name, _)| name == module) {
            Some((_, setting)) => *setting,
            None => Some(self.default),
        }
    }
}

/// **The quantization `config.json` declares**, `None` when it declares none.
pub fn read_mlx_quantization(config: &[u8]) -> Result<Option<MlxQuantization>, MlxError> {
    let document = hf::parse(config).map_err(|error| MlxError::Declaration(error.to_string()))?;
    let members = document
        .as_object()
        .ok_or_else(|| MlxError::Declaration("config.json is not an object".to_owned()))?;
    let Some(declared) = json::member(members, "quantization")
        .or_else(|| json::member(members, "quantization_config"))
    else {
        return Ok(None);
    };
    let entries = declared
        .as_object()
        .ok_or_else(|| MlxError::Declaration("`quantization` is not an object".to_owned()))?;
    let setting = |entries: &[(String, JsonValue)], inherited: Option<MlxSetting>| {
        let number = |key: &str| {
            json::member(entries, key)
                .map(|value| {
                    value
                        .as_unsigned()
                        .ok()
                        .flatten()
                        .and_then(|number| u32::try_from(number).ok())
                        .ok_or_else(|| MlxError::Declaration(format!("`{key}` is not a count")))
                })
                .transpose()
        };
        let bits = number("bits")?.or(inherited.map(|setting| setting.bits));
        let group = number("group_size")?.or(inherited.map(|setting| setting.group));
        let mode = match json::member(entries, "mode") {
            Some(value) => MlxMode::parse(
                value
                    .as_text()
                    .ok_or_else(|| MlxError::Declaration("`mode` is not text".to_owned()))?,
            )?,
            None => inherited.map_or(MlxMode::Affine, |setting| setting.mode),
        };
        match (bits, group) {
            (Some(bits), Some(group)) if mode.admits(bits, group) => {
                Ok(MlxSetting { bits, group, mode })
            }
            _ => Err(MlxError::Declaration(format!(
                "{bits:?} bits at group {group:?} in mode {mode:?}, which MLX does not have"
            ))),
        }
    };
    let default = setting(entries, None)?;
    let mut overrides = Vec::new();
    for (name, value) in entries {
        match value {
            JsonValue::Object(own) => {
                overrides.push((name.clone(), Some(setting(own, Some(default))?)))
            }
            JsonValue::Bool(false) => overrides.push((name.clone(), None)),
            JsonValue::Bool(true) => overrides.push((name.clone(), Some(default))),
            _ => {}
        }
    }
    Ok(Some(MlxQuantization { default, overrides }))
}

/// One MLX quantized weight of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxQuantizedTensor {
    /// The module, without `.weight`.
    pub module: String,
    /// Every dimension but the last, multiplied: the rows the codes are packed in.
    pub rows: u64,
    /// The values a row holds.
    pub columns: u64,
    pub setting: MlxSetting,
    /// The dtype of the scales (and of the biases, which have the same).
    pub scale_dtype: MlxNumericDtype,
}

/// **Every MLX quantized weight of `document`**, in its tensor order.
///
/// `declared` is what `config.json` declares. `columns_of` answers the model's declared width of a
/// module's weight when it knows it; it is required for a module with no declared setting, and
/// held to the shapes when it answers for one that has. A `.weight` with no `.scales` beside it is
/// not quantized and is not listed.
pub fn mlx_quantized_tensors(
    document: &impl MlxTensorSource,
    declared: Option<&MlxQuantization>,
    columns_of: &dyn Fn(&str) -> Option<u64>,
) -> Result<Vec<MlxQuantizedTensor>, MlxError> {
    let names = document.mlx_names();
    // **Packed codes without scales, and biases without scales, are refused** (TF-P02-079 speed
    // review, L-4): a `U32` weight is MLX's packing and nothing else, and biases belong to a
    // quantized weight. Leaving either unlisted would let a broken file read as unquantized.
    for name in &names {
        let packed = |module: &str| {
            document
                .mlx_tensor(name)
                .is_some_and(|(dtype, _)| dtype == Ok(MlxNumericDtype::Uint32))
                .then(|| module.to_owned())
        };
        let module = name
            .strip_suffix(".weight")
            .and_then(packed)
            .or_else(|| name.strip_suffix(".biases").map(str::to_owned));
        if let Some(module) = module
            && document.mlx_tensor(&format!("{module}.scales")).is_none()
        {
            return Err(MlxError::Tensor {
                module,
                reason: "packed codes or biases with no scales".to_owned(),
            });
        }
    }
    let mut quantized = Vec::new();
    for name in &names {
        let Some(module) = name.strip_suffix(".scales") else {
            continue;
        };
        let refused = |why: &str| MlxError::Tensor {
            module: module.to_owned(),
            reason: why.to_owned(),
        };
        let stored = |role: &str| -> Result<Option<(MlxNumericDtype, &[u64])>, MlxError> {
            match document.mlx_tensor(&format!("{module}.{role}")) {
                None => Ok(None),
                Some((Ok(dtype), shape)) => Ok(Some((dtype, shape))),
                Some((Err(why), _)) => Err(refused(&format!("`{module}.{role}` is {why}"))),
            }
        };
        let (scale_dtype, scale_shape) = stored("scales")?.ok_or_else(|| refused("no scales"))?;
        let (weight_dtype, weight_shape) =
            stored("weight")?.ok_or_else(|| refused("scales with no weight"))?;
        let biases = stored("biases")?;
        if weight_dtype != MlxNumericDtype::Uint32 {
            return Err(refused(
                "a quantized weight that is not packed into U32 words",
            ));
        }
        let (rows, words, scale_columns) =
            rows_and_columns(weight_shape, scale_shape).map_err(refused)?;
        // **Shapes are untrusted** (TF-P02-079 MLX review, M-2): a tensor with no rows has no
        // payload whatever its last extent, so every product below is checked, and a quantized
        // weight with no rows or no columns is refused by name before any of them.
        if rows == 0 {
            return Err(refused("a quantized weight with no rows"));
        }
        if words == 0 || scale_columns == 0 {
            return Err(refused("a quantized weight with no columns"));
        }
        let stream_bits = words
            .checked_mul(32)
            .ok_or_else(|| refused("a row of more than 2^64 bits"))?;
        let setting = match declared {
            Some(declared) => declared
                .of(module)
                .ok_or_else(|| refused("quantized while config.json declares it unquantized"))?,
            None => {
                let columns = columns_of(module)
                    .ok_or_else(|| refused("no declared setting and no declared width"))?;
                let bits = stream_bits
                    .checked_div(columns)
                    .filter(|bits| bits.checked_mul(columns) == Some(stream_bits))
                    .ok_or_else(|| refused("a declared width the words do not hold"))?;
                let group = columns
                    .checked_div(scale_columns)
                    .filter(|group| group.checked_mul(scale_columns) == Some(columns))
                    .ok_or_else(|| refused("a declared width the scales do not divide"))?;
                let mode = if biases.is_some() {
                    MlxMode::Affine
                } else {
                    return Err(refused("no declared setting for a weight without biases"));
                };
                MlxSetting {
                    bits: u32::try_from(bits).map_err(|_| refused("bits past a u32"))?,
                    group: u32::try_from(group).map_err(|_| refused("a group past a u32"))?,
                    mode,
                }
            }
        };
        if !setting.mode.admits(setting.bits, setting.group) {
            return Err(refused("a setting MLX does not have"));
        }
        let columns = stream_bits
            .checked_div(u64::from(setting.bits))
            .filter(|columns| columns.checked_mul(u64::from(setting.bits)) == Some(stream_bits))
            .ok_or_else(|| refused("words that do not hold whole codes"))?;
        if scale_columns.checked_mul(u64::from(setting.group)) != Some(columns) {
            return Err(refused(
                "scales that do not cover the row at the declared group",
            ));
        }
        if columns_of(module).is_some_and(|declared| declared != columns) {
            return Err(refused("a row that is not the model's declared width"));
        }
        match (setting.mode, biases) {
            (MlxMode::Affine, Some((bias_dtype, bias_shape)))
                if matches!(
                    scale_dtype,
                    MlxNumericDtype::Float16 | MlxNumericDtype::Bfloat16 | MlxNumericDtype::Float32
                ) && bias_dtype == scale_dtype
                    && bias_shape == scale_shape => {}
            (MlxMode::Affine, _) => {
                return Err(refused(
                    "affine scales and biases that are not one float dtype and one shape",
                ));
            }
            (_, None) if scale_dtype == MlxNumericDtype::Uint8 => {}
            (_, _) => {
                return Err(refused(
                    "an MX mode's scales must be U8, and it has no biases",
                ));
            }
        }
        quantized.push(MlxQuantizedTensor {
            module: module.to_owned(),
            rows,
            columns,
            setting,
            scale_dtype,
        });
    }
    Ok(quantized)
}

/// `(rows, words a row, scales a row)` when the two shapes agree on every dimension but the last.
fn rows_and_columns(weight: &[u64], scales: &[u64]) -> Result<(u64, u64, u64), &'static str> {
    let mismatch = "weight and scales that do not have the same rows";
    let (word_last, word_lead) = weight.split_last().ok_or(mismatch)?;
    let (scale_last, scale_lead) = scales.split_last().ok_or(mismatch)?;
    if word_lead.is_empty() || word_lead != scale_lead {
        return Err(mismatch);
    }
    let rows = word_lead
        .iter()
        .try_fold(1_u64, |rows, extent| rows.checked_mul(*extent))
        .ok_or("a row count past 2^64")?;
    Ok((rows, *word_last, *scale_last))
}

/// Why an MLX quantized file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MlxError {
    /// `config.json`'s declaration is malformed or names a setting MLX does not have.
    Declaration(String),
    /// A quantized weight that disagrees with its declaration or with itself.
    Tensor { module: String, reason: String },
}

impl fmt::Display for MlxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Declaration(why) => write!(formatter, "MLX quantization declaration: {why}"),
            Self::Tensor { module, reason } => write!(formatter, "MLX weight `{module}`: {reason}"),
        }
    }
}

impl std::error::Error for MlxError {}

#[cfg(test)]
mod tests {
    use super::{MlxError, MlxMode, mlx_quantized_tensors, read_mlx_quantization};
    use crate::safetensors::{SafetensorsBudget, SafetensorsDocument, SafetensorsLimits};

    /// A document of the given tensors, `(name, dtype, shape)`, laid one after another.
    fn document(tensors: &[(&str, &str, &[u64])]) -> SafetensorsDocument {
        let width = |dtype: &str| match dtype {
            "U8" => 1,
            "F16" | "BF16" => 2,
            _ => 4,
        };
        let mut offset = 0_u64;
        let entries: Vec<String> = tensors
            .iter()
            .map(|(name, dtype, shape)| {
                let bytes = shape.iter().product::<u64>() * width(dtype);
                let entry = format!(
                    r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{offset},{}]}}"#,
                    offset + bytes
                );
                offset += bytes;
                entry
            })
            .collect();
        let header = format!("{{\"__metadata__\":null,{}}}", entries.join(","));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + offset as usize, 0);
        let mut budget =
            SafetensorsBudget::single_file(SafetensorsLimits::default()).expect("a budget");
        SafetensorsDocument::read(bytes.as_slice(), bytes.len() as u64, &mut budget)
            .expect("a document")
    }

    /// **The declaration decides, the shapes are held to it**: Qwen3-0.6B's 4-bit layout at
    /// group 64 reads as 1024 columns; the same shapes declared 8 bits at group 32 read as 512;
    /// an override and a `false` module are honoured; an unquantized weight is not listed.
    ///
    /// Mutation caught: reading the bits off the shapes when a declaration exists, ignoring an
    /// override, or listing a module the file declares unquantized.
    #[test]
    fn the_declaration_decides_and_the_shapes_are_held_to_it() {
        let file = document(&[
            ("q.weight", "U32", &[2048, 128]),
            ("q.scales", "BF16", &[2048, 16]),
            ("q.biases", "BF16", &[2048, 16]),
            ("down.weight", "U32", &[1024, 768]),
            ("down.scales", "BF16", &[1024, 24]),
            ("down.biases", "BF16", &[1024, 24]),
            ("norm.weight", "BF16", &[1024]),
        ]);
        let declared = read_mlx_quantization(
            br#"{"quantization":{"group_size":64,"bits":4,"down":{"group_size":128,"bits":8}}}"#,
        )
        .expect("a declaration")
        .expect("one");
        let found = mlx_quantized_tensors(&file, Some(&declared), &|_| None).expect("read");
        let summary: Vec<_> = found
            .iter()
            .map(|t| {
                (
                    t.module.as_str(),
                    t.rows,
                    t.columns,
                    t.setting.bits,
                    t.setting.group,
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![("q", 2048, 1024, 4, 64), ("down", 1024, 3072, 8, 128)]
        );
        let eight = read_mlx_quantization(br#"{"quantization":{"group_size":32,"bits":8}}"#)
            .expect("a declaration")
            .expect("one");
        let only_q = document(&[
            ("q.weight", "U32", &[2048, 128]),
            ("q.scales", "BF16", &[2048, 16]),
            ("q.biases", "BF16", &[2048, 16]),
        ]);
        assert_eq!(
            mlx_quantized_tensors(&only_q, Some(&eight), &|_| None).expect("read")[0].columns,
            512
        );
        let off =
            read_mlx_quantization(br#"{"quantization":{"group_size":64,"bits":4,"q":false}}"#)
                .expect("a declaration")
                .expect("one");
        assert!(matches!(
            mlx_quantized_tensors(&only_q, Some(&off), &|_| None),
            Err(MlxError::Tensor { .. })
        ));
    }

    /// **The declared group is held to the scales even when no width is supplied** (TF-P02-079
    /// speed review, L-4 and its mutant M8): a file declared 4 bits at group 64 whose scales hold
    /// eight a row of 1024 values (group 128) is refused. So are packed codes with no scales, and
    /// biases with no scales.
    #[test]
    fn a_declaration_the_scales_contradict_and_orphans_are_refused() {
        let four = read_mlx_quantization(br#"{"quantization":{"group_size":64,"bits":4}}"#)
            .expect("a declaration")
            .expect("one");
        let contradicted = document(&[
            ("q.weight", "U32", &[16, 128]),
            ("q.scales", "F16", &[16, 8]),
            ("q.biases", "F16", &[16, 8]),
        ]);
        assert!(matches!(
            mlx_quantized_tensors(&contradicted, Some(&four), &|_| None),
            Err(MlxError::Tensor { .. })
        ));
        let no_scales = document(&[("q.weight", "U32", &[16, 128])]);
        assert!(mlx_quantized_tensors(&no_scales, Some(&four), &|_| None).is_err());
        assert!(mlx_quantized_tensors(&no_scales, None, &|_| Some(1024)).is_err());
        let orphan = document(&[("q.weight", "F16", &[16, 16]), ("q.biases", "F16", &[16])]);
        assert!(mlx_quantized_tensors(&orphan, Some(&four), &|_| None).is_err());
        let plain = document(&[("q.weight", "F16", &[16, 16]), ("q.bias", "F16", &[16])]);
        assert_eq!(
            mlx_quantized_tensors(&plain, Some(&four), &|_| None),
            Ok(Vec::new())
        );
    }

    /// **Without a declaration the model's width decides** (jina v5's MLX export): 1024 columns
    /// over 128 words and 16 scales is 4 bits at group 64; no declared width is a refusal; a
    /// declared width the words do not hold is a refusal.
    #[test]
    fn without_a_declaration_the_declared_width_decides() {
        let file = document(&[
            ("e.weight", "U32", &[16, 128]),
            ("e.scales", "F32", &[16, 16]),
            ("e.biases", "F32", &[16, 16]),
        ]);
        let found = mlx_quantized_tensors(&file, None, &|_| Some(1024)).expect("read");
        assert_eq!((found[0].setting.bits, found[0].setting.group), (4, 64));
        assert!(mlx_quantized_tensors(&file, None, &|_| None).is_err());
        assert!(mlx_quantized_tensors(&file, None, &|_| Some(1000)).is_err());
    }

    /// **The MX modes have U8 scales and no biases**; MLX's `mxfp8` file reads so, and an affine
    /// weight without biases, or with biases of another dtype, is refused.
    #[test]
    fn modes_and_dtypes_are_held_to_their_rules() {
        let mx = document(&[("m.weight", "U32", &[8, 256]), ("m.scales", "U8", &[8, 32])]);
        let declared =
            read_mlx_quantization(br#"{"quantization":{"group_size":32,"bits":8,"mode":"mxfp8"}}"#)
                .expect("a declaration")
                .expect("one");
        let found = mlx_quantized_tensors(&mx, Some(&declared), &|_| None).expect("read");
        assert_eq!(found[0].setting.mode, MlxMode::Mxfp8);
        assert_eq!(found[0].columns, 1024);
        let affine = read_mlx_quantization(br#"{"quantization":{"group_size":32,"bits":8}}"#)
            .expect("a declaration")
            .expect("one");
        assert!(mlx_quantized_tensors(&mx, Some(&affine), &|_| None).is_err());
        let mixed = document(&[
            ("a.weight", "U32", &[8, 64]),
            ("a.scales", "F16", &[8, 4]),
            ("a.biases", "BF16", &[8, 4]),
        ]);
        let four = read_mlx_quantization(br#"{"quantization":{"group_size":64,"bits":4}}"#)
            .expect("a declaration")
            .expect("one");
        assert!(mlx_quantized_tensors(&mixed, Some(&four), &|_| None).is_err());
        assert!(read_mlx_quantization(br#"{"quantization":{"group_size":48,"bits":4}}"#).is_err());
        assert!(read_mlx_quantization(br#"{"quantization":{"group_size":64,"bits":7}}"#).is_err());
        assert_eq!(
            read_mlx_quantization(br#"{"model_type":"qwen3"}"#),
            Ok(None)
        );
    }

    /// An NPY member as `mx.savez` writes one (`mlx/io/load.cpp`, `save`): the header with its
    /// trailing `, ` inside the shape, padded and ended by a newline, and `bytes` of zero payload.
    fn npy(descr: &str, fortran: bool, shape: &[u64], width: u64) -> Vec<u8> {
        let order = if fortran { "True" } else { "False" };
        let extents: String = shape.iter().map(|extent| format!("{extent}, ")).collect();
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': {order}, 'shape': ({extents})}}");
        header.push_str(&" ".repeat((6 + 2 + 4 + header.len() + 1) % 16));
        header.push('\n');
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(
            bytes.len() + (shape.iter().product::<u64>() * width) as usize,
            0,
        );
        bytes
    }

    fn crc(bytes: &[u8]) -> u32 {
        let mut value = !0_u32;
        for byte in bytes {
            value ^= u32::from(*byte);
            for _ in 0..8 {
                value = (value >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(value & 1));
            }
        }
        !value
    }

    /// **An NPZ archive of `(name, descr, fortran order, shape)` arrays**, every member `<name>.npy`
    /// stored or, when `deflated`, compressed with raw Deflate (ZIP method 8), as Python's `zipfile`
    /// writes `mx.savez` and `mx.savez_compressed`.
    fn archive(arrays: &[(&str, &str, bool, &[u64])], deflated: bool) -> Vec<u8> {
        let (mut bytes, mut central) = (Vec::new(), Vec::new());
        for (name, descr, fortran, shape) in arrays {
            let width = descr[2..].parse::<u64>().expect("a width");
            let member = npy(descr, *fortran, shape, width);
            let data = if deflated {
                miniz_oxide::deflate::compress_to_vec(&member, 6)
            } else {
                member.clone()
            };
            let name = format!("{name}.npy");
            let method: u16 = if deflated { 8 } else { 0 };
            let at = bytes.len() as u32;
            let fixed = |out: &mut Vec<u8>| {
                out.extend_from_slice(&method.to_le_bytes());
                out.extend_from_slice(&[0; 4]);
                out.extend_from_slice(&crc(&member).to_le_bytes());
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                out.extend_from_slice(&(member.len() as u32).to_le_bytes());
                out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            };
            bytes.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
            bytes.extend_from_slice(&[20, 0, 0, 0]);
            fixed(&mut bytes);
            bytes.extend_from_slice(&[0, 0]);
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&data);
            central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
            central.extend_from_slice(&[20, 0, 20, 0, 0, 0]);
            fixed(&mut central);
            central.extend_from_slice(&[0; 12]);
            central.extend_from_slice(&at.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let (offset, size) = (bytes.len() as u32, central.len() as u32);
        bytes.extend_from_slice(&central);
        bytes.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        for _ in 0..2 {
            bytes.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
        }
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        bytes.extend_from_slice(&[0, 0]);
        bytes
    }

    fn npz(bytes: &[u8]) -> crate::npz::NpzDocument<'_> {
        crate::npz::read_npz(
            bytes,
            &mut crate::npz::NpzBudget::new(crate::npz::NpzLimits::default()).expect("a budget"),
            crate::npy::NpyLimits::default(),
            None,
        )
        .expect("an archive")
    }

    /// **An NPZ archive reads as the safetensors file of the same tensors reads**, stored or
    /// deflated: 4-bit affine weights at group 64 with F16 and with F32 scales, BF16 as MLX writes
    /// it (`<V2`), an MX mode with `|u1` scales and no biases, and a module the declaration sets to
    /// `false`, left unquantized and unlisted. The NPZ list is in the archive's member order.
    ///
    /// Mutation caught: reading an NPZ member's dtype without its byte order, taking `<V2` for
    /// anything but BF16, or listing a module the declaration leaves unquantized.
    #[test]
    fn an_npz_archive_reads_as_the_safetensors_file_of_the_same_tensors() {
        use crate::npy::MlxNumericDtype;
        let declared = read_mlx_quantization(
            br#"{"quantization":{"group_size":64,"bits":4,"m":{"group_size":32,"bits":4,"mode":"mxfp4"},"lm_head":false}}"#,
        )
        .expect("a declaration")
        .expect("one");
        let file = document(&[
            ("h.weight", "U32", &[8, 64]),
            ("h.scales", "F16", &[8, 8]),
            ("h.biases", "F16", &[8, 8]),
            ("f.weight", "U32", &[4, 128]),
            ("f.scales", "F32", &[4, 16]),
            ("f.biases", "F32", &[4, 16]),
            ("b.weight", "U32", &[2, 64]),
            ("b.scales", "BF16", &[2, 8]),
            ("b.biases", "BF16", &[2, 8]),
            ("m.weight", "U32", &[8, 64]),
            ("m.scales", "U8", &[8, 16]),
            ("lm_head.weight", "F16", &[8, 512]),
            ("norm.weight", "F32", &[512]),
        ]);
        let expected = mlx_quantized_tensors(&file, Some(&declared), &|_| None).expect("read");
        assert_eq!(
            expected
                .iter()
                .map(|t| (t.module.as_str(), t.columns, t.setting.mode, t.scale_dtype))
                .collect::<Vec<_>>(),
            vec![
                ("h", 512, MlxMode::Affine, MlxNumericDtype::Float16),
                ("f", 1024, MlxMode::Affine, MlxNumericDtype::Float32),
                ("b", 512, MlxMode::Affine, MlxNumericDtype::Bfloat16),
                ("m", 512, MlxMode::Mxfp4, MlxNumericDtype::Uint8),
            ]
        );
        let arrays: &[(&str, &str, bool, &[u64])] = &[
            ("h.weight", "<u4", false, &[8, 64]),
            ("h.scales", "<f2", false, &[8, 8]),
            ("h.biases", "<f2", false, &[8, 8]),
            ("f.weight", "<u4", false, &[4, 128]),
            ("f.scales", "<f4", false, &[4, 16]),
            ("f.biases", "<f4", false, &[4, 16]),
            ("b.weight", "<u4", false, &[2, 64]),
            ("b.scales", "<V2", false, &[2, 8]),
            ("b.biases", "<V2", false, &[2, 8]),
            ("m.weight", "<u4", false, &[8, 64]),
            ("m.scales", "|u1", false, &[8, 16]),
            ("lm_head.weight", "<f2", false, &[8, 512]),
            ("norm.weight", "<f4", false, &[512]),
        ];
        for deflated in [false, true] {
            let bytes = archive(arrays, deflated);
            let archive = npz(&bytes);
            assert_eq!(
                archive.members().iter().all(|member| member.is_borrowed()),
                !deflated
            );
            assert_eq!(
                mlx_quantized_tensors(&archive, Some(&declared), &|_| None),
                Ok(expected.clone()),
                "deflated: {deflated}"
            );
        }
    }

    /// **What an NPZ member cannot faithfully say is refused by name**: affine codes without
    /// biases, codes whose words do not hold the declared row, biases of another dtype than the
    /// scales, codes that are not `<u4`, a two-byte void with no byte order (`|V2`, never MLX's
    /// spelling of BF16), a big-endian array, and scales stored in Fortran order. A column of
    /// scales in Fortran order is the same bytes as in C order and reads.
    ///
    /// Mutation caught: admitting `|V2` or `>f2` as little-endian, dropping the Fortran check, or
    /// checking it on a shape whose two orders are one byte stream.
    #[test]
    fn npz_members_the_reading_cannot_take_as_stored_are_refused_by_name() {
        let four = read_mlx_quantization(br#"{"quantization":{"group_size":64,"bits":4}}"#)
            .expect("a declaration")
            .expect("one");
        let reason = |arrays: &[(&str, &str, bool, &[u64])]| {
            let bytes = archive(arrays, false);
            match mlx_quantized_tensors(&npz(&bytes), Some(&four), &|_| None) {
                Err(MlxError::Tensor { reason, .. }) => reason,
                other => panic!("not refused: {other:?}"),
            }
        };
        assert_eq!(
            reason(&[
                ("q.weight", "<u4", false, &[8, 64]),
                ("q.scales", "<f2", false, &[8, 8])
            ]),
            "affine scales and biases that are not one float dtype and one shape"
        );
        assert_eq!(
            reason(&[
                ("q.weight", "<u4", false, &[8, 60]),
                ("q.scales", "<f2", false, &[8, 8]),
                ("q.biases", "<f2", false, &[8, 8]),
            ]),
            "scales that do not cover the row at the declared group"
        );
        assert_eq!(
            reason(&[
                ("q.weight", "<u4", false, &[8, 64]),
                ("q.scales", "<f2", false, &[8, 8]),
                ("q.biases", "<f4", false, &[8, 8]),
            ]),
            "affine scales and biases that are not one float dtype and one shape"
        );
        assert_eq!(
            reason(&[
                ("q.weight", "<i4", false, &[8, 64]),
                ("q.scales", "<f2", false, &[8, 8]),
                ("q.biases", "<f2", false, &[8, 8]),
            ]),
            "a quantized weight that is not packed into U32 words"
        );
        assert_eq!(
            reason(&[
                ("q.weight", "<u4", false, &[8, 64]),
                ("q.scales", "|V2", false, &[8, 8]),
                ("q.biases", "|V2", false, &[8, 8]),
            ]),
            "`q.scales` is a two-byte void with no byte order, which is not MLX's bfloat16 (`<V2`)"
        );
        assert_eq!(
            reason(&[
                ("q.weight", ">u4", false, &[8, 64]),
                ("q.scales", "<f2", false, &[8, 8]),
                ("q.biases", "<f2", false, &[8, 8]),
            ]),
            "`q.weight` is a big-endian array"
        );
        assert_eq!(
            reason(&[
                ("q.weight", "<u4", false, &[8, 64]),
                ("q.scales", "<f2", true, &[8, 8]),
                ("q.biases", "<f2", false, &[8, 8]),
            ]),
            "`q.scales` is an array in Fortran order"
        );
        let column = archive(
            &[
                ("q.weight", "<u4", false, &[8, 8]),
                ("q.scales", "<f2", true, &[8, 1]),
                ("q.biases", "<f2", true, &[8, 1]),
            ],
            false,
        );
        assert_eq!(
            mlx_quantized_tensors(&npz(&column), Some(&four), &|_| None).map(|found| found
                .iter()
                .map(|t| (t.rows, t.columns))
                .collect::<Vec<_>>()),
            Ok(vec![(8, 64)])
        );
    }

    /// **Untrusted shapes overflow nothing** (TF-P02-079 MLX review, M-2): a tensor with no rows
    /// has no payload whatever its last extent, so these pass both containers' payload checks.
    /// The review's three hostile weights — codes `(0, 2^61)`, codes `(0, 2^59 + 16)` over scales
    /// `(0, 2)`, and scales `(0, 2^62)` — and a weight with no columns are refused by name, through
    /// NPZ and through safetensors, in debug and release builds alike.
    ///
    /// Mutation caught: an unchecked `words * 32` or `scale_columns * group` (a panic in debug; in
    /// release `(0, 2^59 + 16)` over `(0, 2)` wrapped to a 128-column weight and was admitted), or
    /// dropping the zero-row refusal.
    #[test]
    fn hostile_zero_row_and_zero_column_shapes_are_refused_by_name() {
        let four = read_mlx_quantization(br#"{"quantization":{"group_size":64,"bits":4}}"#)
            .expect("a declaration")
            .expect("one");
        let cases: [(&[u64], &[u64], &str); 4] = [
            (&[0, 1 << 61], &[0, 16], "a quantized weight with no rows"),
            (
                &[0, (1 << 59) + 16],
                &[0, 2],
                "a quantized weight with no rows",
            ),
            (&[0, 128], &[0, 1 << 62], "a quantized weight with no rows"),
            (&[4, 0], &[4, 0], "a quantized weight with no columns"),
        ];
        for (weight, scales, expected) in cases {
            let file = document(&[
                ("q.weight", "U32", weight),
                ("q.scales", "F16", scales),
                ("q.biases", "F16", scales),
            ]);
            let bytes = archive(
                &[
                    ("q.weight", "<u4", false, weight),
                    ("q.scales", "<f2", false, scales),
                    ("q.biases", "<f2", false, scales),
                ],
                false,
            );
            let archive = npz(&bytes);
            for (declared, columns) in [(Some(&four), None), (None, Some(1024))] {
                for found in [
                    mlx_quantized_tensors(&file, declared, &|_| columns),
                    mlx_quantized_tensors(&archive, declared, &|_| columns),
                ] {
                    assert_eq!(
                        found,
                        Err(MlxError::Tensor {
                            module: "q".to_owned(),
                            reason: expected.to_owned()
                        }),
                        "weight {weight:?}, scales {scales:?}"
                    );
                }
            }
        }
    }
}
