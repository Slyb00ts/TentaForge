// =============================================================================
// File: dflash2.rs
// Description: Reads a DFlash 2 drafter as its Hugging Face FP8 export publishes it (TF-P02-095):
//              a `DFlash2DraftModel` `config.json` and one safetensors file whose matrices are FP8
//              e4m3 codes with one BF16 scale per 128 × 128 block, beside BF16 norms, convolution
//              kernels and a candidate selector.
// Example: let config = read_dflash2_config(&config_bytes)?;
//          let q = source.fp8_block_matrix("layers.0.self_attn.q_proj", 4096, 5120)?;
// =============================================================================

//! **What the file stores, and what it means.** A quantized matrix `W` (`out × in`) is published
//! as `<name>.weight`, `F8_E4M3 [out, in]` (the OCP e4m3 "fn" encoding: bias 7, no infinity,
//! `0x7f`/`0xff` not a number, largest finite 448), and `<name>.weight_scale_inv`,
//! `BF16 [ceil(out / 128), ceil(in / 128)]`. The weight is the code times its block's scale:
//!
//! ```text
//! W[o, i] = e4m3(code[o, i]) · scale_inv[o / 128, i / 128]
//! ```
//!
//! The name is the producer's (the scale is the inverse of the quantizer's multiplier), not a
//! direction: dividing instead gives weights near `7 · 10⁴`, multiplying gives a standard
//! deviation near 0.13 and every block's largest code at 448 — `scale_inv = max |W| / 448`, checked
//! on the published file (`evidence/TF-P02-095/dflash2/README.md`). Every other tensor is BF16 and
//! widens exactly. Nothing here is executed: the file is read through the same bounded
//! [`crate::safetensors::SafetensorsDocument`] [`crate::DFlashSource`] validates.
//!
//! **The architecture** is the reference's `DFlash2DraftModel` (`z-lab/dflash`, read as an
//! oracle): Qwen 3 attention layers with query and key norms, non-causal inside the block and
//! within a window, each attention and MLP wrapped in a grouped dynamic two-tap convolution, the
//! context projection `fc` over the target's five residuals and its `hidden_norm`, and a candidate
//! selector. Every option that would change what a layer computes must have the value the runtime
//! computes, or the configuration is refused.
//!
//! **A causal export** (`is_causal: true`, SpecForge's SGLang artifact of RadixArk's Qwen4 35B-A3B
//! drafter, ADR-0016 amendment of 2026-12-09) states every layer `sliding_attention` under
//! `sliding_window` `w`: a query at `q` sees a key at `k` where `k <= q` and `q - k < w`, over the
//! context and the block alike ([`DFlashConfig::causal_windows`]). Its other keys are held to the
//! one computation: a `rope_scaling` that restates `rope_parameters` (default, no partial rotary, no
//! FoPE), the neox rotary, no Gemma norm, no attention sink, no value scale, no projector, grouped
//! attention, a draft vocabulary that is the target's and no embedding of its own. Its
//! `num_target_layers` may be `null`: the ids are then held to the target where the drafter's class
//! names it (the catalogue's [`DFlashConfig::num_target_layers`] is zero).

use crate::DFlashConfig;
use crate::dflash::{
    CONFIG_LIMITS, DFlashError, DFlashSource, config_error, expect_bool, expect_text, field, float,
    object, tensor_error, text, unsigned,
};
use crate::json::{self, JsonBudget, JsonValue};
use crate::safetensors::SafetensorsDtype;

/// The rows and columns one FP8 scale covers.
pub const DFLASH2_SCALE_BLOCK: usize = 128;

/// The f32 bit pattern of one e4m3fn code, built from the encoding's definition.
const fn e4m3_bits(code: u8) -> u32 {
    let sign = ((code >> 7) as u32) << 31;
    let exponent = ((code >> 3) & 0x0f) as i32;
    let mantissa = (code & 0x07) as u32;
    if exponent == 0x0f && mantissa == 0x07 {
        return sign | 0x7fc0_0000;
    }
    if exponent == 0 {
        if mantissa == 0 {
            return sign;
        }
        // `mantissa · 2^-9`: shift the leading one into the implicit place.
        let mut shift = 0;
        while (mantissa << shift) & 0x08 == 0 {
            shift += 1;
        }
        let normalized = (mantissa << shift) & 0x07;
        let unbiased = -6 - shift;
        return sign | (((unbiased + 127) as u32) << 23) | (normalized << 20);
    }
    sign | (((exponent - 7 + 127) as u32) << 23) | (mantissa << 20)
}

const fn e4m3_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut code = 0;
    while code < 256 {
        table[code] = e4m3_bits(code as u8);
        code += 1;
    }
    table
}

/// Every e4m3fn code's value, as `f32` bits.
const E4M3: [u32; 256] = e4m3_table();

/// **One e4m3fn code as `f32`**: exact (every code is a small dyadic rational).
#[must_use]
pub fn e4m3_to_f32(code: u8) -> f32 {
    f32::from_bits(E4M3[code as usize])
}

/// **The DFlash 2 drafter's configuration**: the shape the AMD drafter runs, in the same
/// [`DFlashConfig`] Mirai's export reads into, and the candidate selector's rank and width.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Config {
    pub base: DFlashConfig,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Whether the export declares block-scaled e4m3 matrices (`quantization_config`); a plain BF16
    /// export declares none.
    pub block_fp8: bool,
}

fn usize_of(members: &[(String, JsonValue)], key: &str) -> Result<usize, DFlashError> {
    usize::try_from(unsigned(members, key)?)
        .map_err(|_| config_error(format!("{key} is too large")))
}

fn u32_of(members: &[(String, JsonValue)], key: &str) -> Result<u32, DFlashError> {
    u32::try_from(unsigned(members, key)?).map_err(|_| config_error(format!("{key} is past u32")))
}

/// An optional member that must be absent, `null`, or the one number the runtime computes.
fn absent_or(members: &[(String, JsonValue)], key: &str, wanted: f64) -> Result<(), DFlashError> {
    match json::member(members, key) {
        None | Some(JsonValue::Null) => Ok(()),
        Some(_) if float(members, key)? == wanted => Ok(()),
        Some(_) => Err(config_error(format!(
            "{key} must be {wanted}; another value is not supported"
        ))),
    }
}

/// An optional member that must be absent, `null`, or the one boolean the runtime computes.
fn absent_or_bool(
    members: &[(String, JsonValue)],
    key: &str,
    wanted: bool,
) -> Result<(), DFlashError> {
    match json::member(members, key) {
        None | Some(JsonValue::Null) => Ok(()),
        Some(JsonValue::Bool(value)) if *value == wanted => Ok(()),
        Some(_) => Err(config_error(format!(
            "{key} must be {wanted}; another value is not supported"
        ))),
    }
}

/// An optional member that must be absent, `null`, or the one text the runtime computes.
fn absent_or_text(
    members: &[(String, JsonValue)],
    key: &str,
    wanted: &str,
) -> Result<(), DFlashError> {
    match json::member(members, key) {
        None | Some(JsonValue::Null) => Ok(()),
        Some(value) if value.as_text() == Some(wanted) => Ok(()),
        Some(_) => Err(config_error(format!(
            "{key} must be {wanted}; another value is not supported"
        ))),
    }
}

/// An optional member that must be absent or `null`: an option this runtime does not compute.
fn unset(members: &[(String, JsonValue)], key: &str) -> Result<(), DFlashError> {
    match json::member(members, key) {
        None | Some(JsonValue::Null) => Ok(()),
        Some(_) => Err(config_error(format!("{key} is set; it is not supported"))),
    }
}

/// **A rotary block** (`rope_parameters`, or a `rope_scaling` that restates it): the default rotary
/// over the whole head at `theta`, no FoPE. Answers its theta.
fn plain_rotary(members: &[(String, JsonValue)], what: &str) -> Result<f64, DFlashError> {
    expect_text(members, "rope_type", "default")?;
    absent_or(members, "partial_rotary_factor", 1.0)?;
    absent_or_bool(members, "use_fope", false)?;
    for (key, _) in members {
        if !matches!(
            key.as_str(),
            "rope_type" | "rope_theta" | "partial_rotary_factor" | "use_fope"
        ) {
            return Err(config_error(format!(
                "{what}.{key} is not a key this runtime computes"
            )));
        }
    }
    float(members, "rope_theta")
}

/// **Reads a DFlash 2 drafter's `config.json`** and holds it to the architecture the AMD drafter
/// computes (see the module note).
pub fn read_dflash2_config(bytes: &[u8]) -> Result<DFlash2Config, DFlashError> {
    let mut budget = JsonBudget::new(CONFIG_LIMITS.values, 1 << 20, 1 << 16);
    let root = json::read_json(bytes, CONFIG_LIMITS, &mut budget)
        .map_err(|error| config_error(format!("{error:?}")))?;
    let root = object(&root, "the document")?;
    let architectures = field(root, "architectures")?
        .as_array()
        .ok_or_else(|| config_error("architectures is not an array"))?;
    if !matches!(architectures, [only] if only.as_text() == Some("DFlash2DraftModel")) {
        return Err(config_error("architectures is not [\"DFlash2DraftModel\"]"));
    }
    expect_text(root, "model_type", "qwen3")?;
    expect_text(root, "hidden_act", "silu")?;
    expect_bool(root, "attention_bias", false)?;
    let causal = match field(root, "is_causal")? {
        JsonValue::Bool(causal) => *causal,
        _ => return Err(config_error("is_causal is not a boolean")),
    };
    expect_bool(root, "tie_word_embeddings", false)?;
    expect_bool(root, "use_sliding_window", true)?;
    let rope_base = plain_rotary(
        object(field(root, "rope_parameters")?, "rope_parameters")?,
        "rope_parameters",
    )?;
    // a `rope_scaling` restating the rotary (SpecForge's artifact writes one) changes nothing; any other is refused
    if let Some(scaling) =
        json::member(root, "rope_scaling").filter(|value| **value != JsonValue::Null)
        && plain_rotary(object(scaling, "rope_scaling")?, "rope_scaling")? != rope_base
    {
        return Err(config_error("rope_scaling names another rotary base"));
    }
    absent_or(root, "rope_theta", rope_base)?;
    absent_or(root, "partial_rotary_factor", 1.0)?;
    for key in ["rope_is_neox_style", "is_neox_style"] {
        absent_or_bool(root, key, true)?;
    }
    for key in ["use_gemma_norm", "has_embed_tokens"] {
        absent_or_bool(root, key, false)?;
    }

    let layers = usize_of(root, "num_hidden_layers")?;
    let layer_types = field(root, "layer_types")?
        .as_array()
        .ok_or_else(|| config_error("layer_types is not an array"))?;
    if layer_types.len() != layers
        || layer_types
            .iter()
            .any(|kind| kind.as_text() != Some("sliding_attention"))
        || usize_of(root, "max_window_layers")? < layers
    {
        return Err(config_error(
            "every layer must be a sliding-window attention layer",
        ));
    }

    let draft = object(field(root, "dflash_config")?, "dflash_config")?;
    for members in [draft, root] {
        absent_or_bool(members, "attention_sink_bias", false)?;
        for key in ["attention_value_scale", "projector_type"] {
            unset(members, key)?;
        }
        absent_or_text(members, "attention_mode", "gqa")?;
    }
    for key in ["input_embedding_scale", "output_multiplier"] {
        absent_or(draft, key, 1.0)?;
        absent_or(root, key, 1.0)?;
    }
    for members in [draft, root] {
        if json::member(members, "final_logit_softcapping")
            .is_some_and(|value| *value != JsonValue::Null)
        {
            absent_or(members, "final_logit_softcapping", 0.0)?;
        }
    }
    // a count in either place, or `null` in both: the ids are then held to the target where the drafter attaches
    let named_layers = [root, draft]
        .into_iter()
        .filter(|members| {
            json::member(members, "num_target_layers")
                .is_some_and(|value| *value != JsonValue::Null)
        })
        .map(|members| u32_of(members, "num_target_layers"))
        .collect::<Result<Vec<u32>, _>>()?;
    let num_target_layers = match named_layers.as_slice() {
        [] => None,
        [count] => Some(*count),
        [first, second] if first == second => Some(*first),
        _ => return Err(config_error("num_target_layers names two counts")),
    };
    let target_layer_ids = field(draft, "target_layer_ids")?
        .as_array()
        .ok_or_else(|| config_error("target_layer_ids is not an array"))?
        .iter()
        .map(|value| {
            value
                .as_unsigned()
                .ok()
                .flatten()
                .and_then(|id| u32::try_from(id).ok())
                .filter(|id| num_target_layers.is_none_or(|count| *id < count))
                .ok_or_else(|| config_error("a target layer id is not a layer of the target"))
        })
        .collect::<Result<Vec<u32>, _>>()?;
    if target_layer_ids.is_empty() || !target_layer_ids.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(config_error(
            "target_layer_ids is empty or not strictly increasing",
        ));
    }
    let vocab_size = u32_of(root, "vocab_size")?;
    if json::member(root, "draft_vocab_size").is_some_and(|value| *value != JsonValue::Null)
        && u32_of(root, "draft_vocab_size")? != vocab_size
    {
        return Err(config_error(
            "draft_vocab_size is not vocab_size: a drafter of its own vocabulary is not supported",
        ));
    }

    // An export with block-scaled e4m3 matrices declares it; the reference export is plain BF16
    // and declares nothing, which its weights file then has to bear out tensor by tensor.
    let block_fp8 = field(root, "quantization_config").is_ok();
    if let Ok(quantization) = field(root, "quantization_config") {
        let quantization = object(quantization, "quantization_config")?;
        expect_text(quantization, "quant_method", "fp8")?;
        expect_text(quantization, "fmt", "e4m3")?;
        let block = field(quantization, "weight_block_size")?
            .as_array()
            .ok_or_else(|| config_error("weight_block_size is not an array"))?;
        let block_of = |value: &JsonValue| value.as_unsigned().ok().flatten();
        if !matches!(block, [rows, columns]
            if block_of(rows) == Some(DFLASH2_SCALE_BLOCK as u64)
                && block_of(columns) == Some(DFLASH2_SCALE_BLOCK as u64))
        {
            return Err(config_error("weight_block_size is not [128, 128]"));
        }
        // The activation scheme is how the publisher's server runs the products, not what they mean:
        // the weights are the dequantized values whatever the activations are carried in.
        text(quantization, "activation_scheme")?;
    }

    let head_dim = usize_of(root, "head_dim")?;
    let sliding_window = u32_of(root, "sliding_window")?;
    let base = DFlashConfig {
        model_dim: usize_of(root, "hidden_size")?,
        hidden_dim: usize_of(root, "intermediate_size")?,
        block_size: usize_of(draft, "block_size")?,
        mask_token_id: u32_of(draft, "mask_token_id")?,
        target_layer_ids,
        num_target_layers: num_target_layers.unwrap_or(0),
        vocab_size,
        layers,
        heads: usize_of(root, "num_attention_heads")?,
        kv_heads: usize_of(root, "num_key_value_heads")?,
        head_dim,
        rope_base,
        norm_epsilon: float(root, "rms_norm_eps")? as f32,
        attention_scale: (1.0 / (head_dim as f64).sqrt()) as f32,
        // The reference's non-causal window shows a key at distance below the window: the
        // drafter's inclusive radius is the window less one, which `DFlashConfig` spells as twice
        // that (Mirai's `sliding_window / 2` rule).
        sliding_window: sliding_window.saturating_sub(1).saturating_mul(2),
        conv_kernel: usize_of(draft, "conv_kernel_size")?,
        conv_group: usize_of(draft, "conv_group_size")?,
        // a causal export's every layer sees the `w` positions up to its query (the module note)
        causal_windows: vec![causal.then_some(sliding_window); layers],
        soft_cap: 0.0,
    };
    let config = DFlash2Config {
        selector_rank: usize_of(draft, "selector_rank")?,
        selector_top_k: usize_of(draft, "selector_top_k")?,
        block_fp8,
        base,
    };
    let b = &config.base;
    let shaped = b.layers > 0
        && b.kv_heads > 0
        && b.heads.is_multiple_of(b.kv_heads)
        && b.head_dim.is_multiple_of(2)
        && b.block_size >= 2
        && b.conv_kernel == 2
        && b.conv_group > 0
        && b.model_dim.is_multiple_of(b.conv_group)
        && b.mask_token_id < b.vocab_size
        && sliding_window > 1
        && b.rope_base > 0.0
        && b.norm_epsilon > 0.0
        && config.selector_rank > 0
        && config.selector_top_k > 0
        && config.selector_top_k <= b.vocab_size as usize;
    if !shaped {
        return Err(config_error(
            "the shape is not one this runtime computes (grouped heads, block, two-tap \
             convolution, window, selector)",
        ));
    }
    Ok(config)
}

/// **One FP8 block-128 matrix**, borrowed from the source.
#[derive(Clone, Copy, Debug)]
pub struct Fp8BlockMatrix<'a> {
    rows: usize,
    columns: usize,
    codes: &'a [u8],
    scales: &'a [u8],
}

/// **One BF16 matrix**, borrowed from the source.
#[derive(Clone, Copy, Debug)]
pub struct Bf16Matrix<'a> {
    rows: usize,
    columns: usize,
    bytes: &'a [u8],
}

fn bf16_at(bytes: &[u8], index: usize) -> f32 {
    crate::bf16_to_f32(u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]))
}

impl Fp8BlockMatrix<'_> {
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The scale of the block holding `(row, column)`.
    #[must_use]
    pub fn scale(&self, row: usize, column: usize) -> f32 {
        let blocks = self.columns.div_ceil(DFLASH2_SCALE_BLOCK);
        bf16_at(
            self.scales,
            (row / DFLASH2_SCALE_BLOCK) * blocks + column / DFLASH2_SCALE_BLOCK,
        )
    }

    /// The weight at `(row, column)`: its code times its block's scale.
    #[must_use]
    pub fn weight(&self, row: usize, column: usize) -> f32 {
        e4m3_to_f32(self.codes[row * self.columns + column]) * self.scale(row, column)
    }

    /// **The weights of rows `first .. first + out.len() / columns`**, row-major into `out`.
    ///
    /// # Panics
    /// When `out` is not a whole number of rows inside the matrix.
    pub fn dequantized_rows(&self, first: usize, out: &mut [f32]) {
        assert!(out.len().is_multiple_of(self.columns));
        let count = out.len() / self.columns;
        assert!(first + count <= self.rows);
        for (offset, row) in out.chunks_exact_mut(self.columns).enumerate() {
            let at = first + offset;
            let codes = &self.codes[at * self.columns..(at + 1) * self.columns];
            for ((block, values), codes) in row
                .chunks_mut(DFLASH2_SCALE_BLOCK)
                .enumerate()
                .zip(codes.chunks(DFLASH2_SCALE_BLOCK))
            {
                let scale = self.scale(at, block * DFLASH2_SCALE_BLOCK);
                for (value, code) in values.iter_mut().zip(codes) {
                    *value = e4m3_to_f32(*code) * scale;
                }
            }
        }
    }
}

impl<'a> Bf16Matrix<'a> {
    /// A matrix over `bytes`, `rows × columns` BF16 words a caller already checked.
    pub(crate) const fn borrowed(rows: usize, columns: usize, bytes: &'a [u8]) -> Self {
        Self {
            rows,
            columns,
            bytes,
        }
    }

    /// **A matrix over `bytes` another container holds** (a GGUF drafter's BF16 tensors): `rows × columns`
    /// little-endian BF16 words, row-major, or nothing where `bytes` is not exactly that long.
    #[must_use]
    pub fn over(rows: usize, columns: usize, bytes: &'a [u8]) -> Option<Self> {
        (rows.checked_mul(columns)?.checked_mul(2)? == bytes.len()).then_some(Self {
            rows,
            columns,
            bytes,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The stored bytes, `rows × columns` little-endian BF16 words.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// **Rows `first .. first + out.len() / columns`**, widened exactly, row-major into `out`.
    ///
    /// # Panics
    /// When `out` is not a whole number of rows inside the matrix.
    pub fn widened_rows(&self, first: usize, out: &mut [f32]) {
        assert!(out.len().is_multiple_of(self.columns));
        assert!(first + out.len() / self.columns <= self.rows);
        let start = first * self.columns;
        for (index, value) in out.iter_mut().enumerate() {
            *value = bf16_at(self.bytes, start + index);
        }
    }
}

impl<'a> DFlashSource<'a> {
    /// **The FP8 matrix `<name>.weight`** of `rows × columns` and its block scales, every part's
    /// dtype and shape checked, every scale finite.
    pub fn fp8_block_matrix(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Fp8BlockMatrix<'a>, DFlashError> {
        let weight = format!("{name}.weight");
        let codes = self.tensor(
            &weight,
            SafetensorsDtype::F8E4M3,
            &[rows as u64, columns as u64],
        )?;
        let scale_name = format!("{name}.weight_scale_inv");
        let scales = self.tensor(
            &scale_name,
            SafetensorsDtype::Bf16,
            &[
                rows.div_ceil(DFLASH2_SCALE_BLOCK) as u64,
                columns.div_ceil(DFLASH2_SCALE_BLOCK) as u64,
            ],
        )?;
        let finite = scales
            .as_chunks::<2>()
            .0
            .iter()
            .all(|word| crate::bf16_to_f32(u16::from_le_bytes(*word)).is_finite());
        if !finite {
            return Err(tensor_error(&scale_name, "a scale is not finite"));
        }
        Ok(Fp8BlockMatrix {
            rows,
            columns,
            codes,
            scales,
        })
    }

    /// **The BF16 matrix `name`** of `rows × columns`.
    pub fn bf16_matrix(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Bf16Matrix<'a>, DFlashError> {
        Ok(Bf16Matrix {
            rows,
            columns,
            bytes: self.tensor(name, SafetensorsDtype::Bf16, &[rows as u64, columns as u64])?,
        })
    }
}

#[cfg(test)]
mod dflash2_tests {
    use super::*;

    /// **The e4m3fn table against values computed by hand** from the encoding (sign, four exponent
    /// bits of bias 7, three mantissa bits; exponent zero subnormal; `S.1111.111` not a number).
    #[test]
    fn every_e4m3_code_has_its_hand_computed_value() {
        let cases: [(u8, f32); 16] = [
            (0x00, 0.0),
            (0x01, 0.001_953_125), // 1/8 · 2^-6 = 2^-9, the smallest subnormal
            (0x03, 0.005_859_375), // 3/8 · 2^-6
            (0x07, 0.013_671_875), // 7/8 · 2^-6, the largest subnormal
            (0x08, 0.015_625),     // 2^-6, the smallest normal
            (0x30, 0.5),           // exponent 6
            (0x38, 1.0),           // exponent 7
            (0x3c, 1.5),           // 1 + 4/8
            (0x3f, 1.875),         // 1 + 7/8
            (0x40, 2.0),
            (0x52, 10.0), // 1.25 · 2^3
            (0x77, 240.0),
            (0x7e, 448.0), // 1.75 · 2^8, the largest finite
            (0xb8, -1.0),
            (0xc0, -2.0),
            (0xfe, -448.0),
        ];
        for (code, value) in cases {
            assert_eq!(e4m3_to_f32(code), value, "code {code:#04x}");
        }
        assert!(e4m3_to_f32(0x7f).is_nan());
        assert!(e4m3_to_f32(0xff).is_nan());
        assert_eq!(e4m3_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
        // No code is infinite, and only the two above are not numbers.
        let finite = (0..=255_u8)
            .filter(|code| e4m3_to_f32(*code).is_finite())
            .count();
        assert_eq!(finite, 254);
        let largest = (0..=255_u8)
            .map(e4m3_to_f32)
            .filter(|value| value.is_finite())
            .fold(0.0_f32, |best, value| best.max(value.abs()));
        assert_eq!(largest, 448.0);
        // The positive codes are strictly increasing, so the table has no hole or duplicate.
        for code in 0..0x7e_u8 {
            assert!(
                e4m3_to_f32(code) < e4m3_to_f32(code + 1),
                "code {code:#04x}"
            );
        }
    }

    fn file(parts: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut offset = 0_usize;
        for (index, (tensor, dtype, shape, bytes)) in parts.iter().enumerate() {
            let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
            if index > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{tensor}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                shape.join(","),
                offset + bytes.len()
            ));
            offset += bytes.len();
        }
        header.push('}');
        while (8 + header.len()) % 8 != 0 {
            header.push(' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        for (_, _, _, bytes) in parts {
            out.extend_from_slice(bytes);
        }
        out
    }

    /// **A block-scaled matrix dequantizes as code times its block's scale**, across a ragged last
    /// block of rows and of columns, and a scale of the wrong shape is refused.
    #[test]
    fn a_block_scaled_matrix_is_code_times_its_blocks_scale() {
        let (rows, columns) = (130_usize, 260_usize);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|at| (at * 37 % 254) as u8)
            .map(|code| if code & 0x7f == 0x7f { 0x38 } else { code })
            .collect();
        // Scales 2^-k for the 2 × 3 blocks, exact in BF16.
        let scales: Vec<u8> = (0..6_u32)
            .flat_map(|block| ((((127 - block) << 23) >> 16) as u16).to_le_bytes())
            .collect();
        let bytes = file(&[
            (
                "m.weight",
                "F8_E4M3",
                vec![rows as u64, columns as u64],
                codes.clone(),
            ),
            ("m.weight_scale_inv", "BF16", vec![2, 3], scales),
        ]);
        let source = DFlashSource::read(&bytes).expect("a container");
        let matrix = source
            .fp8_block_matrix("m", rows, columns)
            .expect("a matrix");
        let mut out = vec![0.0_f32; 3 * columns];
        matrix.dequantized_rows(127, &mut out);
        for (offset, row) in out.chunks_exact(columns).enumerate() {
            let at = 127 + offset;
            for (column, value) in row.iter().enumerate() {
                let block = (at / 128) * 3 + column / 128;
                let expected =
                    e4m3_to_f32(codes[at * columns + column]) * 2.0_f32.powi(-(block as i32));
                assert_eq!(*value, expected, "[{at}, {column}]");
                assert_eq!(matrix.weight(at, column), expected);
            }
        }
        assert!(source.fp8_block_matrix("m", rows, columns + 128).is_err());
        let wrong = file(&[
            (
                "m.weight",
                "F8_E4M3",
                vec![rows as u64, columns as u64],
                codes,
            ),
            ("m.weight_scale_inv", "BF16", vec![1, 3], vec![0; 6]),
        ]);
        let source = DFlashSource::read(&wrong).expect("a container");
        assert!(source.fp8_block_matrix("m", rows, columns).is_err());
    }

    /// The published drafter's configuration reads into the shape the AMD drafter runs.
    #[test]
    #[ignore = "reads the fetched drafter's config.json named by TENTA_DFLASH2_DIR"]
    fn the_published_configuration_reads() {
        let directory = std::path::PathBuf::from(std::env::var("TENTA_DFLASH2_DIR").expect("dir"));
        let bytes = std::fs::read(directory.join("config.json")).expect("config.json");
        let config = read_dflash2_config(&bytes).expect("supported");
        assert_eq!(config.base.block_size, 8);
        assert_eq!(config.base.target_layer_ids, [5, 19, 33, 47, 61]);
        assert_eq!(config.base.sliding_window / 2, 2047);
        assert_eq!((config.selector_rank, config.selector_top_k), (256, 16));
        assert_eq!(config.base.rope_base, 1.0e7);
    }

    /// RadixArk's Qwen4 35B-A3B drafter's `config.json` as published at `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` (its
    /// keys and values; the bytes are pinned by the catalogue).
    pub(crate) const QWEN4_DFLASH2_CONFIG: &str = r#"{"hidden_size":2048,"vocab_size":248320,"draft_vocab_size":248320,
        "max_position_embeddings":1048576,"initializer_range":0.02,"num_hidden_layers":5,"model_type":"qwen3",
        "tie_word_embeddings":false,"intermediate_size":6144,"hidden_act":"silu","rms_norm_eps":1e-06,
        "use_gemma_norm":false,"num_attention_heads":16,"attention_bias":false,"attention_dropout":0.0,"is_causal":true,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        "sliding_window":2048,"use_sliding_window":true,"max_window_layers":5,"rope_theta":10000000,
        "partial_rotary_factor":1.0,
        "rope_scaling":{"rope_theta":10000000,"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false},
        "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false},
        "rope_is_neox_style":true,"is_neox_style":true,"attention_sink_bias":false,"pad_token_id":null,
        "bos_token_id":null,"eos_token_id":null,"num_key_value_heads":2,"head_dim":128,"block_size":8,
        "num_target_layers":null,"has_embed_tokens":false,
        "dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35],"num_target_layers":null,
        "mask_token_id":248077,"mask_token":"<|MASK|>","attention_mode":"gqa","conv_kernel_size":2,"conv_group_size":16,
        "selector_rank":256,"selector_top_k":16,"output_multiplier":1.0,"final_logit_softcapping":null,
        "projector_type":null,"attention_sink_bias":false,"attention_value_scale":null},
        "architectures":["DFlash2DraftModel"],"torch_dtype":"bfloat16",
        "specforge_artifact":{"format":"sglang","version":1,"converter_version":1,
        "sglang_commit":"c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"},"dtype":"bfloat16"}"#;

    /// Meta's DFlash 2 assistant for Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B-assistant` at
    /// `f8417c12`), its `config.json` compacted.
    const MUSE_GLIMMER_DFLASH2_CONFIG: &str = r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,"rope_parameters":{"rope_theta":500000.0,"rope_type":"default"},"vocab_size":202048,"max_position_embeddings":1048576,"hidden_act":"silu","attention_bias":false,"tie_word_embeddings":false,"is_causal":false,"num_target_layers":52,"bos_token_id":200000,"eos_token_id":[200001,200008],"pad_token_id":200018,"dflash_config":{"block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49],"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16},"dtype":"bfloat16","sliding_window":2048,"use_sliding_window":true,"max_window_layers":5,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],"use_cache":false}"#;

    /// **Muse Glimmer's assistant reads as the one DFlash 2 computation** (TF-P02-141, ADR-0016 amendment of
    /// 2026-12-19): five non-causal sliding layers of 6,656, a block of sixteen, the convolutions and a top-16 selector,
    /// the target's residuals after its layers 1, 13, 25, 37 and 49 of 52, a plain BF16 export.
    ///
    /// **Mutation caught:** the export read as causal, its ids or its count lost, or its selector unread.
    #[test]
    fn muse_glimmers_assistant_reads_as_dflash2() {
        let config =
            read_dflash2_config(MUSE_GLIMMER_DFLASH2_CONFIG.as_bytes()).expect("supported");
        let base = &config.base;
        assert_eq!(base.causal_windows, vec![None; 5]);
        assert_eq!(base.target_layer_ids, [1, 13, 25, 37, 49]);
        assert_eq!(base.num_target_layers, 52);
        assert_eq!((base.block_size, base.mask_token_id), (16, 201_818));
        assert_eq!((base.heads, base.kv_heads, base.head_dim), (32, 8, 128));
        assert_eq!(
            (base.model_dim, base.hidden_dim, base.layers),
            (6656, 19_968, 5)
        );
        assert_eq!((base.conv_kernel, base.conv_group), (2, 16));
        assert_eq!(base.rope_base, 5.0e5);
        assert_eq!((config.selector_rank, config.selector_top_k), (256, 16));
        assert!(!config.block_fp8);
    }

    /// **A causal export reads every layer's window, and every option it states is held to the one computation**
    /// (RadixArk's Qwen4 drafter, ADR-0016 amendment of 2026-12-09): five causal layers of window 2,048, no count of the
    /// target's layers, a plain BF16 export; a value the runtime does not compute is refused, key by key.
    ///
    /// **Mutation caught:** a causal export read as non-causal, a `null` count refused or taken as a bound, or any of the
    /// options below admitted at another value.
    #[test]
    fn a_causal_export_reads_its_windows_and_holds_its_options() {
        let config = read_dflash2_config(QWEN4_DFLASH2_CONFIG.as_bytes()).expect("supported");
        let base = &config.base;
        assert_eq!(base.causal_windows, vec![Some(2048); 5]);
        assert_eq!(base.sliding_window / 2, 2047);
        assert_eq!(base.target_layer_ids, [19, 23, 27, 31, 35]);
        assert_eq!(base.num_target_layers, 0);
        assert_eq!((base.block_size, base.mask_token_id), (8, 248_077));
        assert_eq!((base.heads, base.kv_heads, base.head_dim), (16, 2, 128));
        assert_eq!(
            (base.model_dim, base.hidden_dim, base.layers),
            (2048, 6144, 5)
        );
        assert_eq!((base.conv_kernel, base.conv_group), (2, 16));
        assert_eq!(base.rope_base, 1.0e7);
        assert_eq!((config.selector_rank, config.selector_top_k), (256, 16));
        assert!(!config.block_fp8);
        for (from, to) in [
            ("\"use_gemma_norm\":false", "\"use_gemma_norm\":true"),
            (
                "\"attention_sink_bias\":false,\"attention_value_scale\"",
                "\"attention_sink_bias\":true,\"attention_value_scale\"",
            ),
            (
                "\"attention_value_scale\":null",
                "\"attention_value_scale\":0.5",
            ),
            ("\"projector_type\":null", "\"projector_type\":\"mlp\""),
            ("\"attention_mode\":\"gqa\"", "\"attention_mode\":\"mla\""),
            (
                "\"rope_is_neox_style\":true",
                "\"rope_is_neox_style\":false",
            ),
            (
                "\"partial_rotary_factor\":1.0,\n        \"rope_scaling\"",
                "\"partial_rotary_factor\":0.5,\n        \"rope_scaling\"",
            ),
            (
                "\"rope_scaling\":{\"rope_theta\":10000000,",
                "\"rope_scaling\":{\"rope_theta\":1000000,",
            ),
            (
                "\"rope_type\":\"default\",\"use_fope\":false},\n        \"rope_parameters\"",
                "\"rope_type\":\"yarn\",\"use_fope\":false},\n        \"rope_parameters\"",
            ),
            (
                "\"use_fope\":false},\n        \"rope_is",
                "\"use_fope\":true},\n        \"rope_is",
            ),
            ("\"draft_vocab_size\":248320", "\"draft_vocab_size\":32000"),
            ("\"has_embed_tokens\":false", "\"has_embed_tokens\":true"),
            (
                "\"num_target_layers\":null,\"has_embed",
                "\"num_target_layers\":30,\"has_embed",
            ),
            ("\"is_causal\":true", "\"is_causal\":\"yes\""),
        ] {
            assert!(QWEN4_DFLASH2_CONFIG.contains(from), "{from}");
            let changed = QWEN4_DFLASH2_CONFIG.replacen(from, to, 1);
            assert!(
                read_dflash2_config(changed.as_bytes()).is_err(),
                "{to} was admitted"
            );
        }
        // a count that holds the ids is admitted, in either place
        let counted = QWEN4_DFLASH2_CONFIG.replacen(
            "\"num_target_layers\":null,\"has_embed",
            "\"num_target_layers\":40,\"has_embed",
            1,
        );
        assert_eq!(
            read_dflash2_config(counted.as_bytes())
                .expect("counted")
                .base
                .num_target_layers,
            40
        );
        // the non-causal export of the same shape keeps its symmetric window
        let open = QWEN4_DFLASH2_CONFIG.replacen("\"is_causal\":true", "\"is_causal\":false", 1);
        assert_eq!(
            read_dflash2_config(open.as_bytes())
                .expect("open")
                .base
                .causal_windows,
            vec![None; 5]
        );
    }

    /// **The configuration is held to the architecture**: a causal or tied variant is refused.
    #[test]
    fn an_architecture_option_the_runtime_does_not_compute_is_refused() {
        let good = r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_act":"silu",
            "attention_bias":false,"is_causal":false,"tie_word_embeddings":false,"use_sliding_window":true,
            "rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"num_hidden_layers":2,
            "layer_types":["sliding_attention","sliding_attention"],"max_window_layers":2,
            "dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":5,
            "selector_rank":256,"selector_top_k":16,"target_layer_ids":[1,3]},"num_target_layers":4,
            "quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic",
            "weight_block_size":[128,128]},"head_dim":128,"sliding_window":2048,"hidden_size":512,
            "intermediate_size":1024,"vocab_size":1000,"num_attention_heads":4,"num_key_value_heads":2,
            "rms_norm_eps":1e-06}"#;
        let config = read_dflash2_config(good.as_bytes()).expect("supported");
        assert_eq!(config.base.sliding_window, 2 * 2047);
        assert!((config.base.attention_scale - 0.088_388_35).abs() < 1e-7);
        for (from, to) in [
            ("\"is_causal\":false", "\"is_causal\":0"),
            (
                "\"tie_word_embeddings\":false",
                "\"tie_word_embeddings\":true",
            ),
            (
                "\"weight_block_size\":[128,128]",
                "\"weight_block_size\":[64,64]",
            ),
            ("\"conv_kernel_size\":2", "\"conv_kernel_size\":3"),
            (
                "\"sliding_attention\",\"sliding_attention\"",
                "\"full_attention\",\"sliding_attention\"",
            ),
            (
                "\"block_size\":8,",
                "\"block_size\":8,\"output_multiplier\":2.0,",
            ),
            ("\"DFlash2DraftModel\"", "\"DFlashDraftModel\""),
        ] {
            assert!(good.contains(from), "{from}");
            let changed = good.replace(from, to);
            assert!(
                read_dflash2_config(changed.as_bytes()).is_err(),
                "{to} was admitted"
            );
        }
    }
}
