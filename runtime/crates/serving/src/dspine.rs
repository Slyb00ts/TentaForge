// =============================================================================
// File: dspine.rs
// Description: Converts the DSpine drafter as Tencent publishes it (BF16 safetensors) into the resident image the AMD drafter reads, at load time (TF-P02-104 S3): every matrix re-encoded Q8_0, or the MLP's MXFP4 for the target's W4A4 product, every vector widened to f32, the codebook kept as published for the host.
// Example: let image = DSpineImage::convert(&config, &weights, DSpineEncoding::Mxfp4, 16)?;
// =============================================================================

//! **The load-time quantization, and the measurement it rests on.** The published file is BF16
//! (4.05 GB); the card holds what this module writes from it, nothing pre-converted. S2 measured
//! greedy acceptance on captured target features for every candidate format
//! (`evidence/TF-P02-104/amd-dspine-s2-acceptance-20261109.md`): `Q8_0` everywhere answers the BF16
//! weights' rounds exactly, and an MXFP4 MLP stays within the same few rounds, so the default is
//! `Q8_0` with an MXFP4 MLP (1.17 GB on the card instead of 1.88). The precision-plan role that
//! chooses it is S6's; until then the caller names the MLP's encoding.
//!
//! - `Q8_0`: blocks of 32 along a row, a half-precision scale `max|x| / 127` and codes rounded half
//!   away from zero ([`tenta_quant::encode_q8_0_block`]), the DFlash converter's own group encoder.
//! - MXFP4: blocks of 32 along a row, Quark's even-rounded E8M0 scale (`amax` rounded at its 21st
//!   mantissa bit, its exponent less two) clamped into the exponents the half-precision product
//!   computes exactly ([`tenta_execution_artifact::MXFP4_EXACT_SCALES`]), and each value divided by
//!   it and rounded to the nearest E2M1 value, a tie to the even code, saturated at 6; then re-laid
//!   by the shared [`tenta_execution_artifact::relay_mxfp4_step`].
//!
//! Every matrix of the published drafter is one destination, except `selected_prefix_bridge`'s
//! three gates, which are stacked into the packed matrix `[G_q; G_p; A]`, and `fc`, cut by target layer.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

pub use tenta_execution_artifact::{DSpineEncoding, DSpineShape};
use tenta_execution_artifact::{
    DSpineLayout, DSpineMatrix, DSpineTable, DSpineVector, GGML_MXFP4_BLOCK_BYTES, INTERLEAVE_ROWS,
    MXFP4_EXACT_SCALES, MXFP4_STEP_BYTES, relay_mxfp4_step,
};
use tenta_model_formats::{
    Bf16Matrix, DFlashSource, DSpineConfig, DSpineWeights, read_dspine_config,
};

use crate::error::{ServingRefusal, ServingResult};

/// The name and version of the conversion with every matrix `Q8_0`, recorded beside the image.
pub const DSPINE_Q8_0_TRANSFORMATION: &str = "hf-bf16-dspine-q8_0/1";
/// The same with the MLP's planes MXFP4.
pub const DSPINE_MXFP4_MLP_TRANSFORMATION: &str = "hf-bf16-dspine-q8_0-mlp-mxfp4/1";

fn refused(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "DSpine drafter conversion",
        reason: reason.into(),
    }
}

/// **A converted DSpine drafter**: its shape, its layout and the image laid out by it.
#[derive(Debug)]
pub struct DSpineImage {
    pub shape: DSpineShape,
    pub layout: DSpineLayout,
    pub bytes: Vec<u8>,
    /// SHA-256 of the weights file the image was converted from.
    pub source_digest: [u8; 32],
    /// [`DSPINE_Q8_0_TRANSFORMATION`] or [`DSPINE_MXFP4_MLP_TRANSFORMATION`].
    pub transformation: &'static str,
    /// The largest distance any `Q8_0` weight moved (the MXFP4 planes' error is their format's).
    pub largest_reencode_error: f32,
}

/// **The MLP encoding a served DSpine drafter is converted to**: MXFP4 W4A4, the measured choice
/// (`evidence/TF-P02-104/amd-dspine-s3-20261109.md`: 5.753 tokens a round against 5.626 for `Q8_0` on
/// the card's half-precision inputs).
pub const DSPINE_SERVED_MLP: DSpineEncoding = DSpineEncoding::Mxfp4;

/// **Reads and converts a fetched pinned DSpine drafter**, every file verified against its pin in
/// the read it converts.
pub fn load_pinned(
    entry: &tenta_speculative::drafter::DrafterEntry,
    directory: &std::path::Path,
    threads: usize,
) -> ServingResult<DSpineImage> {
    entry.admit().map_err(|error| refused(error.to_string()))?;
    let config =
        crate::dflash::read_verified(directory, crate::dflash::pinned(entry, "config.json")?)?;
    let weights =
        crate::dflash::read_verified(directory, crate::dflash::pinned(entry, ".safetensors")?)?;
    DSpineImage::convert(&config, &weights, DSPINE_SERVED_MLP, threads)
}

/// **The shape of a fetched pinned DSpine drafter**, from its verified `config.json` alone: what
/// placement needs before anything is loaded.
pub fn pinned_shape(
    entry: &tenta_speculative::drafter::DrafterEntry,
    directory: &std::path::Path,
) -> ServingResult<DSpineShape> {
    entry.admit().map_err(|error| refused(error.to_string()))?;
    let config =
        crate::dflash::read_verified(directory, crate::dflash::pinned(entry, "config.json")?)?;
    let config = read_dspine_config(&config).map_err(|error| refused(error.to_string()))?;
    dspine_shape(&config, DSPINE_SERVED_MLP)
}

impl DSpineImage {
    /// **The load this image is written through**: a manifest whose one weights tensor is the
    /// image, and a snapshot naming the drafter's shape for a seat context of `context` positions.
    pub fn load(&self, context: u64) -> ServingResult<crate::dflash::DFlashLoad> {
        let shape = &self.shape;
        let words = |value: usize| value as u64;
        crate::dflash::image_load(
            &crate::dflash::ImageLoadParts {
                shape_bytes: &tenta_execution_artifact::encode_dspine_shape(shape),
                source_digest: self.source_digest,
                transformation: self.transformation,
                image: &self.bytes,
                layers: words(shape.layers),
                hidden: words(shape.model_dim),
                feed_forward: words(shape.hidden_dim),
                query_heads: words(shape.heads),
                kv_heads: words(shape.kv_heads),
                head_dim: words(shape.head_dim),
                rotary_dim: words(shape.head_dim),
                rope_base: shape.rope_base,
                epsilon: shape.epsilon,
                vocabulary: shape.vocabulary,
                context,
            },
            |length, leaves, snapshot, binding| {
                tenta_execution_artifact::dspine_artifact(shape, length, leaves, snapshot, binding)
            },
        )
    }
}

/// **The shape the AMD drafter runs**, from the publisher's configuration: a bridge write after
/// every layer, which the published drafter has and the backend's pass requires.
pub fn dspine_shape(config: &DSpineConfig, mlp: DSpineEncoding) -> ServingResult<DSpineShape> {
    let b = &config.base;
    if config.bridge_layers != (0..b.layers).collect::<Vec<_>>() {
        return Err(refused(
            "a bridge write must follow every layer; this drafter skips some",
        ));
    }
    Ok(DSpineShape {
        model_dim: b.model_dim,
        hidden_dim: b.hidden_dim,
        block_size: b.block_size,
        mask_token: b.mask_token_id,
        target_layers: b.target_layer_ids.clone(),
        layers: b.layers,
        heads: b.heads,
        kv_heads: b.kv_heads,
        head_dim: b.head_dim,
        rope_base: b.rope_base as f32,
        epsilon: b.norm_epsilon,
        window: config.window as usize,
        code: config.code_size,
        rank: config.rank,
        bridge_epsilon: config.bridge_epsilon,
        top_k: config.head_top_k,
        vocabulary: b.vocab_size,
        mlp,
    })
}

/// One matrix to encode: its source rows (from `first_row` of the published matrix, its columns from
/// `first_column`) and where they land.
struct Plan<'a> {
    matrix: Bf16Matrix<'a>,
    first_row: usize,
    first_column: usize,
    rows: usize,
    kind: DSpineMatrix,
    index: usize,
    /// The destination row the source's `first_row` lands on.
    destination_row: usize,
}

/// A matrix encoded whole into its own destination.
fn one(matrix: Bf16Matrix<'_>, kind: DSpineMatrix, index: usize) -> Plan<'_> {
    Plan {
        rows: matrix.rows(),
        matrix,
        first_row: 0,
        first_column: 0,
        kind,
        index,
        destination_row: 0,
    }
}

struct Encoded {
    offset: usize,
    bytes: Vec<u8>,
    error: f32,
}

impl DSpineImage {
    /// **Converts the published drafter**: `config.json` and the weights file as bytes the caller
    /// read once (and verified against the catalogue pin), the MLP in `mlp`. `threads` workers encode
    /// in parallel; the image is the same whatever the count, because each band of 32 rows is
    /// encoded on its own.
    pub fn convert(
        config: &[u8],
        weights: &[u8],
        mlp: DSpineEncoding,
        threads: usize,
    ) -> ServingResult<Self> {
        let config = read_dspine_config(config).map_err(|error| refused(error.to_string()))?;
        let shape = dspine_shape(&config, mlp)?;
        let layout = DSpineLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        let source = DFlashSource::read(weights).map_err(|error| refused(error.to_string()))?;
        let published =
            DSpineWeights::read(&source, &config).map_err(|error| refused(error.to_string()))?;
        let mut bytes = vec![0_u8; layout.total_bytes()];
        write_vectors(&published, &shape, &layout, &mut bytes)?;
        let codebook = layout
            .placed_table(DSpineTable::Codebook)
            .map_err(|error| refused(error.to_string()))?;
        bytes
            .get_mut(codebook.offset..codebook.offset + codebook.bytes())
            .ok_or_else(|| refused("the codebook lies past the image"))?
            .copy_from_slice(published.codebook.bytes());
        let rank = shape.rank;
        let d = shape.model_dim;
        let mut plans: Vec<Plan<'_>> = (0..shape.target_layers.len())
            .map(|index| Plan {
                matrix: published.context,
                first_row: 0,
                first_column: index * d,
                rows: d,
                kind: DSpineMatrix::Context,
                index,
                destination_row: 0,
            })
            .collect();
        plans.extend([
            Plan {
                matrix: published.gate,
                first_row: 0,
                first_column: 0,
                rows: rank,
                kind: DSpineMatrix::Packed,
                index: 0,
                destination_row: 0,
            },
            Plan {
                matrix: published.predecessor_gate,
                first_row: 0,
                first_column: 0,
                rows: rank,
                kind: DSpineMatrix::Packed,
                index: 0,
                destination_row: rank,
            },
            Plan {
                matrix: published.prev,
                first_row: 0,
                first_column: 0,
                rows: rank,
                kind: DSpineMatrix::Packed,
                index: 0,
                destination_row: 2 * rank,
            },
        ]);
        for (layer, weights) in published.layers.iter().enumerate() {
            let read = weights
                .bridge_read
                .ok_or_else(|| refused(format!("layer {layer} has no bridge read")))?;
            let write = weights
                .bridge_write
                .ok_or_else(|| refused(format!("layer {layer} has no bridge write")))?;
            plans.extend([
                one(weights.query, DSpineMatrix::Query, layer),
                one(weights.key, DSpineMatrix::Key, layer),
                one(weights.value, DSpineMatrix::Value, layer),
                one(weights.output, DSpineMatrix::Output, layer),
                one(weights.gate, DSpineMatrix::Gate, layer),
                one(weights.up, DSpineMatrix::Up, layer),
                one(weights.down, DSpineMatrix::Down, layer),
                one(read, DSpineMatrix::Read, layer),
                one(write, DSpineMatrix::Write, layer),
            ]);
        }
        let largest_reencode_error = encode(&plans, &layout, &mut bytes, threads.max(1))?;
        Ok(Self {
            shape,
            layout,
            bytes,
            source_digest: source.sha256(),
            transformation: match mlp {
                DSpineEncoding::Q8_0 => DSPINE_Q8_0_TRANSFORMATION,
                DSpineEncoding::Mxfp4 => DSPINE_MXFP4_MLP_TRANSFORMATION,
            },
            largest_reencode_error,
        })
    }
}

fn write_vectors(
    published: &DSpineWeights<'_>,
    shape: &DSpineShape,
    layout: &DSpineLayout,
    bytes: &mut [u8],
) -> ServingResult<()> {
    let mut put = |kind: DSpineVector, index: usize, values: &[f32]| -> ServingResult<()> {
        let placed = layout
            .placed_vector(kind, index)
            .map_err(|error| refused(error.to_string()))?;
        if values.len() != placed.elements {
            return Err(refused(format!(
                "{kind:?} {index} has {} values",
                values.len()
            )));
        }
        let target = bytes
            .get_mut(placed.offset..placed.offset + placed.elements * 4)
            .ok_or_else(|| refused("a vector lies past the image"))?;
        for (word, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    };
    put(DSpineVector::ContextNorm, 0, &published.context_norm)?;
    put(DSpineVector::OutputNorm, 0, &published.output_norm)?;
    put(DSpineVector::GateBias, 0, &published.gate_bias)?;
    for (layer, weights) in published.layers.iter().enumerate().take(shape.layers) {
        put(DSpineVector::InputNorm, layer, &weights.input_norm)?;
        put(
            DSpineVector::PostAttentionNorm,
            layer,
            &weights.post_attention_norm,
        )?;
        put(DSpineVector::QueryNorm, layer, &weights.query_norm)?;
        put(DSpineVector::KeyNorm, layer, &weights.key_norm)?;
    }
    Ok(())
}

/// Every (plan, band) pair is a job; each worker takes the next until none is left.
fn encode(
    plans: &[Plan<'_>],
    layout: &DSpineLayout,
    bytes: &mut [u8],
    threads: usize,
) -> ServingResult<f32> {
    let jobs: Vec<(usize, usize)> = plans
        .iter()
        .enumerate()
        .flat_map(|(plan, source)| (0..source.rows / INTERLEAVE_ROWS).map(move |band| (plan, band)))
        .collect();
    let next = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::sync_channel::<ServingResult<Encoded>>(threads * 2);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let sender = sender.clone();
            let (next, jobs) = (&next, &jobs);
            scope.spawn(move || {
                let mut band = Vec::new();
                while let Some(&(plan, index)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(source) = plans.get(plan) else {
                        break;
                    };
                    let result = encode_band(source, index, layout, &mut band);
                    let stop = result.is_err();
                    if sender.send(result).is_err() || stop {
                        break;
                    }
                }
            });
        }
        drop(sender);
        let (mut first_error, mut largest) = (None, 0.0_f32);
        for result in receiver {
            match result {
                Ok(group) => {
                    largest = largest.max(group.error);
                    match bytes.get_mut(group.offset..group.offset + group.bytes.len()) {
                        Some(target) => target.copy_from_slice(&group.bytes),
                        None => {
                            first_error.get_or_insert(refused("a group lies past the image"));
                        }
                    }
                }
                Err(error) => {
                    next.store(jobs.len(), Ordering::Relaxed);
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(largest), Err)
    })
}

fn encode_band(
    plan: &Plan<'_>,
    band_index: usize,
    layout: &DSpineLayout,
    band: &mut Vec<f32>,
) -> ServingResult<Encoded> {
    let placed = layout
        .placed_matrix(plan.kind, plan.index)
        .map_err(|error| refused(error.to_string()))?;
    let columns = plan.matrix.columns();
    if plan.first_column + placed.columns > columns
        || !plan.destination_row.is_multiple_of(INTERLEAVE_ROWS)
    {
        return Err(refused(format!(
            "{:?} {} is {columns} wide; its layout {}",
            plan.kind, plan.index, placed.columns
        )));
    }
    band.resize(INTERLEAVE_ROWS * columns, 0.0);
    let first = plan.first_row + band_index * INTERLEAVE_ROWS;
    plan.matrix.widened_rows(first, band);
    let destination = plan.destination_row + band_index * INTERLEAVE_ROWS;
    let offset = placed.offset + placed.step_offset(destination, 0);
    let (bytes, error) = match placed.encoding {
        DSpineEncoding::Q8_0 => {
            crate::dflash::encode_group(band, columns, plan.first_column, placed.steps())?
        }
        DSpineEncoding::Mxfp4 => (
            encode_mxfp4_group(band, columns, plan.first_column, placed.steps())?,
            0.0,
        ),
    };
    Ok(Encoded {
        offset,
        bytes,
        error,
    })
}

/// The E2M1 magnitudes, by the code's low three bits.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// **Quark's even-rounded E8M0 exponent of a block whose largest magnitude is `amax`**, as a biased
/// byte, clamped into the exponents the product computes exactly.
fn mxfp4_scale_byte(amax: f32) -> ServingResult<u8> {
    if !amax.is_finite() {
        return Err(refused("a weight is not finite"));
    }
    let unbiased = if amax == 0.0 {
        -127
    } else {
        let rounded = f32::from_bits((amax.to_bits().wrapping_add(1 << 21)) & 0xff80_0000);
        ((rounded.to_bits() >> 23) & 0xff) as i32 - 127 - 2
    };
    let byte = (unbiased + 127).clamp(
        i32::from(*MXFP4_EXACT_SCALES.start()),
        i32::from(*MXFP4_EXACT_SCALES.end()) + 1,
    );
    if byte > i32::from(*MXFP4_EXACT_SCALES.end()) {
        return Err(refused(
            "an MXFP4 block's weights are too large for the exact product",
        ));
    }
    Ok(byte as u8)
}

/// The E2M1 code of `value` (already divided by its block's scale): the nearest magnitude, a tie to
/// the even code, saturated at 6, the sign in bit 3 (none on a zero).
fn e2m1_code(value: f32) -> u8 {
    let magnitude = value.abs().min(6.0);
    let (mut best, mut nearest) = (0_usize, magnitude);
    for (index, candidate) in E2M1.iter().enumerate().skip(1) {
        let distance = (magnitude - candidate).abs();
        if distance < nearest || (distance == nearest && index % 2 == 0) {
            (best, nearest) = (index, distance);
        }
    }
    let sign = if value.is_sign_negative() && best != 0 {
        8
    } else {
        0
    };
    best as u8 | sign
}

/// One ggml `block_mxfp4` of 32 values: the scale byte, then element `j` low and `j + 16` high in
/// byte `j`.
fn mxfp4_block(values: &[f32]) -> ServingResult<[u8; GGML_MXFP4_BLOCK_BYTES]> {
    let amax = values
        .iter()
        .fold(0.0_f32, |largest, x| largest.max(x.abs()));
    let byte = mxfp4_scale_byte(amax)?;
    let scale = f32::from_bits(u32::from(byte) << 23);
    let (first, second) = values
        .split_at_checked(16)
        .filter(|(_, second)| second.len() == 16)
        .ok_or_else(|| refused("an MXFP4 block is not 32 values"))?;
    let mut block = [0_u8; GGML_MXFP4_BLOCK_BYTES];
    let (head, codes) = block.split_at_mut(1);
    head.fill(byte);
    for ((code, low), high) in codes.iter_mut().zip(first).zip(second) {
        *code = e2m1_code(low / scale) | (e2m1_code(high / scale) << 4);
    }
    Ok(block)
}

/// **One interleave group of an MXFP4 plane**: 32 rows of `steps` 256-column steps, each step eight
/// blocks relayed into the resident step, steps before rows as the interleave lays them.
fn encode_mxfp4_group(
    band: &[f32],
    columns: usize,
    first_column: usize,
    steps: usize,
) -> ServingResult<Vec<u8>> {
    let short = || refused("a band or a step is shorter than its layout");
    let mut out = vec![0_u8; steps * INTERLEAVE_ROWS * MXFP4_STEP_BYTES];
    let mut source = [0_u8; 8 * GGML_MXFP4_BLOCK_BYTES];
    for row in 0..INTERLEAVE_ROWS {
        let values = band
            .get(row * columns..(row + 1) * columns)
            .ok_or_else(short)?;
        for step in 0..steps {
            let blocks = values
                .get(first_column + step * 256..first_column + (step + 1) * 256)
                .ok_or_else(short)?
                .as_chunks::<32>()
                .0;
            for (slot, block) in source
                .as_chunks_mut::<GGML_MXFP4_BLOCK_BYTES>()
                .0
                .iter_mut()
                .zip(blocks)
            {
                slot.copy_from_slice(&mxfp4_block(block)?);
            }
            let at = (step * INTERLEAVE_ROWS + row) * MXFP4_STEP_BYTES;
            let target = out.get_mut(at..at + MXFP4_STEP_BYTES).ok_or_else(short)?;
            relay_mxfp4_step(&source, target).map_err(|error| refused(format!("{error:?}")))?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod dspine_conversion_tests {
    use super::*;

    /// **The MXFP4 block is Quark's**: its scale the even-rounded exponent less two, each value the
    /// nearest E2M1 value of `x / scale` (a tie to the even code), so decoding gives the values
    /// `tenta-reference`'s `quark_mxfp4_qdq` leaves — the arithmetic S2's acceptance was measured with.
    #[test]
    fn an_mxfp4_block_decodes_to_quarks_rounding() {
        for seed in 0..64_u32 {
            let values: Vec<f32> = (0..32_u32)
                .map(|at| {
                    let word = (at + 1)
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(seed * 977);
                    ((word >> 9) % 4001) as f32 / 4000.0 * 0.2 - 0.1
                })
                .collect();
            let block = mxfp4_block(&values).expect("a block");
            let scale = f32::from_bits(u32::from(block[0]) << 23);
            let mut quark = values.clone();
            tenta_reference::mxfp4::quark_mxfp4_qdq(&mut quark);
            for j in 0..32 {
                let byte = block[1 + j % 16];
                let code = if j < 16 { byte & 15 } else { byte >> 4 };
                let magnitude = E2M1[usize::from(code & 7)] * scale;
                let decoded = if code & 8 != 0 { -magnitude } else { magnitude };
                assert_eq!(decoded, quark[j], "seed {seed} element {j}");
            }
        }
    }

    /// **A zero block, and one too small for the exact range, take the smallest exact exponent**, and
    /// their codes still decode to their values' nearest.
    #[test]
    fn a_tiny_block_takes_the_smallest_exact_scale() {
        assert_eq!(
            mxfp4_block(&[0.0; 32]).expect("a block")[0],
            *MXFP4_EXACT_SCALES.start()
        );
        let tiny = [1e-12_f32; 32];
        let block = mxfp4_block(&tiny).expect("a block");
        assert_eq!(block[0], *MXFP4_EXACT_SCALES.start());
        assert!(block[1..].iter().all(|byte| *byte == 0));
        assert!(mxfp4_block(&[1e30_f32; 32]).is_err());
    }

    /// **The image holds the published weights where the layout says**, decoded back step by step
    /// and compared with the same tensors read by `tenta-reference`'s own safetensors reader (shared
    /// with neither the converter nor `tenta-model-formats`). Rows of two interleave groups of every kind of
    /// matrix, the context's cut, both reads, a write and the three parts of the packed gates. `Q8_0` is
    /// held to `tenta-reference`'s ggml round trip, MXFP4 to its Quark rounding, both exactly.
    #[test]
    #[ignore = "reads the 4 GB published drafter from the card machine's drafter cache"]
    fn the_image_holds_the_published_weights_where_the_layout_says() {
        let directory = std::path::Path::new(tenta_test_models::path(
            "drafter-cache/tencent-qwen3.8-27b-dspine-b16",
        ));
        let config = std::fs::read(directory.join("config.json")).expect("config");
        let weights = std::fs::read(directory.join("model.safetensors")).expect("weights");
        let reference =
            tenta_reference::safetensors::ReferenceSafetensors::open(directory).expect("opened");
        let image =
            DSpineImage::convert(&config, &weights, DSpineEncoding::Mxfp4, 16).expect("converted");
        let d = image.shape.model_dim;
        let read = |name: &str, shape: &[usize]| reference.read(name, shape).expect("a tensor");
        let early = read("selected_prefix_bridge.early_read_weights", &[4, 1024, d]);
        let writes = read("selected_prefix_bridge.feature_write_weights", &[5, d, 512]);
        let fc = read("fc.weight", &[d, 5 * d]);
        // (matrix, index, its source rows, the source's columns, the first column, the first row
        // of the destination they land on)
        let cases: Vec<(DSpineMatrix, usize, Vec<f32>, usize, usize, usize)> = vec![
            (DSpineMatrix::Context, 2, fc, 5 * d, 2 * d, 0),
            (
                DSpineMatrix::Query,
                3,
                read("layers.3.self_attn.q_proj.weight", &[4096, d]),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Key,
                0,
                read("layers.0.self_attn.k_proj.weight", &[1024, d]),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Value,
                4,
                read("layers.4.self_attn.v_proj.weight", &[1024, d]),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Output,
                1,
                read("layers.1.self_attn.o_proj.weight", &[d, 4096]),
                4096,
                0,
                0,
            ),
            (
                DSpineMatrix::Gate,
                2,
                read("layers.2.mlp.gate_proj.weight", &[17_408, d]),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Up,
                0,
                read("layers.0.mlp.up_proj.weight", &[17_408, d]),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Down,
                4,
                read("layers.4.mlp.down_proj.weight", &[d, 17_408]),
                17_408,
                0,
                0,
            ),
            (DSpineMatrix::Read, 0, early[..1024 * d].to_vec(), d, 0, 0),
            (
                DSpineMatrix::Read,
                3,
                early[3 * 1024 * d..].to_vec(),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Read,
                4,
                read("selected_prefix_bridge.read_weight", &[1024, d]),
                d,
                0,
                0,
            ),
            (
                DSpineMatrix::Write,
                3,
                writes[3 * d * 512..4 * d * 512].to_vec(),
                512,
                0,
                0,
            ),
            (
                DSpineMatrix::Packed,
                0,
                read("selected_prefix_bridge.gate.weight", &[512, 1024]),
                1024,
                0,
                0,
            ),
            (
                DSpineMatrix::Packed,
                0,
                read(
                    "selected_prefix_bridge.predecessor_gate.weight",
                    &[512, 1024],
                ),
                1024,
                0,
                512,
            ),
            (
                DSpineMatrix::Packed,
                0,
                read("selected_prefix_bridge.prev.weight", &[512, 1024]),
                1024,
                0,
                1024,
            ),
        ];
        for (kind, index, source, source_columns, first_column, first_row) in cases {
            let placed = image.layout.placed_matrix(kind, index).expect("placed");
            for row in [0_usize, 1, 31, 32, 63] {
                let wanted = &source[row * source_columns + first_column..][..placed.columns];
                for step in 0..placed.steps() {
                    let at = placed.offset + placed.step_offset(first_row + row, step);
                    let bytes = &image.bytes[at..at + placed.encoding.step_bytes()];
                    let values = &wanted[step * 256..(step + 1) * 256];
                    match placed.encoding {
                        DSpineEncoding::Q8_0 => {
                            let mut ggml = values.to_vec();
                            tenta_reference::q8::round_trip_q8_0(&mut ggml).expect("finite");
                            for block in 0..8 {
                                let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
                                    bytes[2 * block],
                                    bytes[2 * block + 1],
                                ]));
                                for element in 0..32 {
                                    let code = (bytes[16 + block * 32 + element] ^ 0x80) as i8;
                                    assert_eq!(
                                        scale * f32::from(code),
                                        ggml[block * 32 + element],
                                        "{kind:?} {index} row {row} step {step} block {block}"
                                    );
                                }
                            }
                        }
                        DSpineEncoding::Mxfp4 => {
                            let mut quark = values.to_vec();
                            for block in quark.chunks_mut(32) {
                                tenta_reference::mxfp4::quark_mxfp4_qdq(block);
                            }
                            for element in 0..256 {
                                let (group, within) = (element / 16, element % 16);
                                let (half, lane) = (within / 8, within % 8);
                                let byte = bytes[8 + 64 * half + 4 * group + lane % 4];
                                let code = if lane >= 4 { byte >> 4 } else { byte & 15 };
                                let scale = f32::from_bits(u32::from(bytes[element / 32]) << 23);
                                let magnitude = E2M1[usize::from(code & 7)] * scale;
                                let decoded = if code & 8 != 0 { -magnitude } else { magnitude };
                                assert_eq!(
                                    decoded, quark[element],
                                    "{kind:?} {index} row {row} step {step} element {element}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// **The published drafter converts** at both MLP encodings into images of its layout's length,
    /// the codebook copied as published.
    #[test]
    #[ignore = "reads the 4 GB published drafter from the card machine's drafter cache"]
    fn the_published_drafter_converts() {
        let directory = std::path::Path::new(tenta_test_models::path(
            "drafter-cache/tencent-qwen3.8-27b-dspine-b16",
        ));
        let config = std::fs::read(directory.join("config.json")).expect("config");
        let weights = std::fs::read(directory.join("model.safetensors")).expect("weights");
        for mlp in [DSpineEncoding::Q8_0, DSpineEncoding::Mxfp4] {
            let image = DSpineImage::convert(&config, &weights, mlp, 16).expect("converted");
            assert_eq!(image.bytes.len(), image.layout.total_bytes());
            // the load it is written through names the DSpine profile and carries the shape back
            let load = image.load(8192).expect("a load");
            assert_eq!(
                tenta_execution_artifact::decode_dspine_shape(&load.metadata).expect("decoded"),
                image.shape
            );
            let chunks = load.chunks(&image.bytes).expect("chunks");
            assert_eq!(
                chunks
                    .iter()
                    .skip(1)
                    .map(|chunk| chunk.bytes.len())
                    .sum::<usize>(),
                image.bytes.len()
            );
            // half a `Q8_0` step of the largest block: some blocks hold weights near 9 (0.037 is half their step)
            assert!(
                image.largest_reencode_error < 0.05,
                "{}",
                image.largest_reencode_error
            );
            println!(
                "dspine-image mlp={mlp:?} bytes={} device={} error={}",
                image.bytes.len(),
                image.layout.device_bytes(),
                image.largest_reencode_error
            );
        }
    }
}
