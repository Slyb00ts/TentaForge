// =============================================================================
// File: dflash.rs
// Description: Converts a pinned DFlash drafter, as its publisher exports it, into the resident
//              image the AMD drafter reads: every matrix's randomized Hadamard transform and signs
//              folded into its weights, re-encoded as `Q8_0` in the interleaved resident layout,
//              every vector widened to `f32` (TF-P02-021, PM decision of 2026-10-13).
// Example: let image = DFlashImage::convert(&config_bytes, &weights_bytes, 8)?;
// =============================================================================

//! **The one lossy step, recorded.** The publisher's matrices are 4-bit asymmetric codes under a
//! block-32 Hadamard transform with random signs on both sides
//! ([`tenta_model_formats::HybridMatrix`]). The resident drafter computes with plain `Q8_0`
//! products, so each matrix is decoded to the weights the publisher's product applies — the
//! transform and the signs folded in — and re-quantized to `Q8_0` blocks of 32
//! ([`tenta_quant::encode_q8_0_block`]). The transformation is
//! [`DFLASH_TRANSFORMATION`]; the image records the SHA-256 of the exact bytes it was converted
//! from, which are the bytes the caller verified against the catalogue pin (the hash and the
//! conversion read one buffer).
//!
//! A drafter's error can only cost speed: every token a speculative step commits is the target's
//! own greedy choice. The `Q8_0` step is chosen because the resident products exist; it moves each
//! weight by at most half a `Q8_0` step, far inside the publisher's own 4-bit step.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use tenta_execution_artifact::{
    DFLASH_Q8_STEP_BYTES, DFLASH_Q8_STEP_COLUMNS, DFlashLayout, DFlashMatrix, DFlashTable,
    DFlashVector, INTERLEAVE_ROWS,
};
use tenta_model_formats::{
    Bf16Matrix, DFLASH_HADAMARD_BLOCK, DFlash2Config, DFlashConfig, DFlashSource, Fp8BlockMatrix,
    HybridMatrix, read_dflash_config, read_dflash2_config,
};

use crate::error::{ServingRefusal, ServingResult};

/// The destination encoding a drafter load's image declares, and the shape placement sizes.
pub use tenta_execution_artifact::{
    DFLASH_IMAGE_ENCODING, DFlashEncoding, DFlashSelector, DFlashShape, MAX_NEVER_PROPOSED,
};

/// The bytes of a drafter image the card computes with (the rest is host tables), its projections encoded as
/// `projections` ([`pinned_projections`]).
pub fn device_image_bytes(shape: &DFlashShape, projections: DFlashEncoding) -> ServingResult<u64> {
    DFlashLayout::with_projections(shape, projections)
        .map(|layout| layout.device_bytes() as u64)
        .map_err(|error| refused(error.to_string()))
}

/// The bytes of a whole drafter image (its card part and its host tables), its projections encoded as `projections`:
/// what a load reads out of the sealed image.
pub fn image_bytes(shape: &DFlashShape, projections: DFlashEncoding) -> ServingResult<u64> {
    DFlashLayout::with_projections(shape, projections)
        .map(|layout| layout.total_bytes() as u64)
        .map_err(|error| refused(error.to_string()))
}

/// **The encoding a pinned drafter's projections take in its image**: a GGUF drafter's `Q4_K` blocks, kept as the file
/// stores them ([`DFlashImage::convert_gguf`], ADR-0012 amendment of 2026-12-19), every published drafter's interleaved
/// `Q8_0`. What a host prices before anything is loaded, as [`load_pinned`] converts it.
#[must_use]
pub fn pinned_projections(entry: &tenta_speculative::drafter::DrafterEntry) -> DFlashEncoding {
    if pinned(entry, ".gguf").is_ok() {
        DFlashEncoding::Q4K
    } else {
        DFlashEncoding::Q8_0
    }
}
/// The pinned drafter catalogue and its fetch, for the composition root, which reaches the
/// speculation crate through this one.
pub use tenta_speculative::drafter::{
    CATALOGUE, CurlTransport, DraftClass, DraftTarget, DrafterEntry, DrafterError, DrafterKind,
    GEMMA4_DFLASH, LISTED_BY_BACKEND, SERVING_BIELIK_DFLASH, SERVING_DEFAULT, SERVING_DSPINE,
    SERVING_DSPINE_STOCK, SERVING_GEMMA4_12B_DFLASH, SERVING_GEMMA4_DFLASH,
    SERVING_MUSE_GLIMMER_DFLASH, SERVING_MUSE_GLIMMER_EXACT_DFLASH, SERVING_QWEN4_DFLASH,
    Transport, drafter_by_id, drafters_for, fetch,
};

/// The live counts a row of [`GEMMA4_DFLASH_BLOCK_VERIFY_ROWS`] names.
const VERIFY_SEATS: usize = tenta_execution_artifact::DSPINE_VERIFY_SEATS;

/// **The verify rows a plain DFlash request's run carries beside `n` live requests on Gemma 4, by the card's target**
/// (entry `n - 1` of a row, zero leaving the count on the adaptive length and the round gate), on every backend whose
/// Gemma 4 program hosts the drafter (AMD's and NVIDIA's dense engines; `tenta`'s backend table names the target). A row
/// is a function of the live count alone: the width changes what is verified, never a committed row's bits, so every
/// T=0 text is speculation off's. The first row, measured on AMD, is every card's without a row of its own: the lone
/// seat's 16 only, so the table road's price gate holds a lone seat whose drafts do not pay (ADR-0006 amendment of
/// 2026-12-07). The GB10's (`sm121a`, NVIDIA's `Target::key`;
/// `evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-draft-width-20261213.md`): five rows a run beside four live requests
/// (four clients 41.0 -> 42.3 t/s, eight level) and sixteen beside two, every proposal the block holds
/// (`evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-fifteen-a-seat-20261213.md`: two clients 30.0/30.6 -> 31.2/31.2 t/s);
/// three keeps the adaptive length, and five to seven too: a fixed five there let the clients finish apart and lost
/// eight clients 65 -> 62 t/s. Beside eight, eight rows a run (`evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-eight-a-seat-20261215.md`):
/// since ABI 84 a round of 128 rows is one verify call, and the adaptive length had held three proposals a seat there
/// (32 rows, a 207 ms round against 220 at 64 rows and 238 at 128); eight a seat served eight clients 79.1-79.3 against
/// 77.1-77.9 t/s (per-client median 13.9-14.5 against 12.9-13.4), the texts the same, four and six clients level.
pub const GEMMA4_DFLASH_BLOCK_VERIFY_ROWS: [(&str, [usize; VERIFY_SEATS]); 2] = [
    ("rdna4", [16, 0, 0, 0, 0, 0, 0, 0]),
    ("sm121a", [16, 16, 0, 5, 0, 0, 0, 8]),
];

/// **The Gemma 4 DFlash verify row of the card whose target is `target`** ([`GEMMA4_DFLASH_BLOCK_VERIFY_ROWS`]): its own
/// row where the table names it, else the first (AMD's measured row).
#[must_use]
pub fn gemma4_dflash_block_verify_rows(target: Option<&str>) -> [usize; VERIFY_SEATS] {
    let [(_, first), ..] = GEMMA4_DFLASH_BLOCK_VERIFY_ROWS;
    target
        .and_then(|target| {
            GEMMA4_DFLASH_BLOCK_VERIFY_ROWS
                .iter()
                .find(|(named, _)| *named == target)
        })
        .map_or(first, |(_, row)| *row)
}

/// The name and version of the conversion this module performs on Mirai's lalamo export, recorded
/// beside every image.
pub const DFLASH_TRANSFORMATION: &str = "lalamo-int4-rht32-fold-q8_0/1";
/// **The conversion of a DFlash 2 FP8 export** (TF-P02-095): every e4m3 matrix dequantized exactly
/// by its 128 × 128 block scale and re-encoded as `Q8_0`, every BF16 matrix (the convolutions'
/// kernel projections and the selector's hidden projection) re-encoded as `Q8_0`, every BF16
/// vector widened exactly to `f32`, and the selector's codebooks kept as published, BF16.
pub const DFLASH2_FP8_TRANSFORMATION: &str = "hf-fp8-e4m3-block128-to-q8_0/1";

/// **The conversion of a plain BF16 DFlash 2 export** (z-lab's reference export, RadixArk's Qwen4 35B-A3B drafter,
/// ADR-0016 amendment of 2026-12-09): every matrix re-encoded as `Q8_0` from its BF16 value, every vector widened exactly
/// to `f32`, the selector's codebooks kept as published, BF16.
pub const DFLASH2_BF16_TRANSFORMATION: &str = "hf-bf16-dflash2-to-q8_0/1";

/// **The conversion of a published BF16 DFlash drafter with no convolutions** (the SpeakLeash Bielik
/// drafters, TF-P02-104): every matrix re-encoded to resident `Q8_0` from its BF16 value, every
/// vector widened exactly to `f32`.
pub const DFLASH_BF16_TRANSFORMATION: &str = "hf-bf16-to-q8_0/1";
/// The conversion of a GGUF DFlash 2 drafter whose projections are `Q4_K` (Meta's INT4 drafter of Muse Glimmer 1.5 30B,
/// ADR-0012 amendment of 2026-12-19): every projection's `Q4_K` blocks kept byte for byte, row-major; the convolutions'
/// and the selector's BF16 projections re-encoded as `Q8_0`; the `f32` vectors and the BF16 codebooks as stored.
pub const DFLASH2_GGUF_Q4K_TRANSFORMATION: &str = "gguf-dflash2-q4_k-kept-bf16-to-q8_0/1";

mod gguf;

fn refused(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "DFlash drafter conversion",
        reason: reason.into(),
    }
}

/// **A converted drafter**: its shape, its layout and the resident bytes laid out by it.
#[derive(Debug)]
pub struct DFlashImage {
    pub shape: DFlashShape,
    pub layout: DFlashLayout,
    pub bytes: Vec<u8>,
    /// SHA-256 of the weights file the image was converted from.
    pub source_sha256: [u8; 32],
    /// The conversion that made it: [`DFLASH_TRANSFORMATION`], [`DFLASH2_FP8_TRANSFORMATION`],
    /// [`DFLASH2_BF16_TRANSFORMATION`], [`DFLASH_BF16_TRANSFORMATION`] or [`DFLASH2_GGUF_Q4K_TRANSFORMATION`].
    pub transformation: &'static str,
    /// **The largest distance any re-encoded weight moved**, over every weight of every matrix it re-encoded (a kept
    /// `Q4_K` block moves none): the `Q8_0` step's own error, recorded as the image's lineage.
    pub largest_reencode_error: f32,
}

/// One destination of a source matrix: which of its rows and columns land where.
struct Destination {
    kind: DFlashMatrix,
    index: usize,
    first_row: usize,
    first_column: usize,
}

/// The published matrix a plan reads, in whichever encoding its export stores it.
enum SourceMatrix<'a> {
    Hybrid(HybridMatrix<'a>),
    Fp8(Fp8BlockMatrix<'a>),
    Bf16(Bf16Matrix<'a>),
}

impl SourceMatrix<'_> {
    fn rows(&self) -> usize {
        match self {
            Self::Hybrid(matrix) => matrix.rows(),
            Self::Fp8(matrix) => matrix.rows(),
            Self::Bf16(matrix) => matrix.rows(),
        }
    }

    fn columns(&self) -> usize {
        match self {
            Self::Hybrid(matrix) => matrix.columns(),
            Self::Fp8(matrix) => matrix.columns(),
            Self::Bf16(matrix) => matrix.columns(),
        }
    }

    /// The weights of the band of 32 rows from `first`, row-major into `out`.
    fn band(&self, first: usize, out: &mut [f32]) {
        match self {
            Self::Hybrid(matrix) => matrix.effective_rows(first, out),
            Self::Fp8(matrix) => matrix.dequantized_rows(first, out),
            Self::Bf16(matrix) => matrix.widened_rows(first, out),
        }
    }
}

/// One source matrix and every destination its rows feed.
struct SourcePlan<'a> {
    matrix: SourceMatrix<'a>,
    destinations: Vec<Destination>,
}

fn shape_of(config: &DFlashConfig) -> DFlashShape {
    DFlashShape {
        never_proposed: Vec::new(),
        model_dim: config.model_dim,
        hidden_dim: config.hidden_dim,
        block_size: config.block_size,
        mask_token: config.mask_token_id,
        target_layers: config.target_layer_ids.clone(),
        layers: config.layers,
        heads: config.heads,
        kv_heads: config.kv_heads,
        head_dim: config.head_dim,
        rope_base: config.rope_base as f32,
        epsilon: config.norm_epsilon,
        conv_group: config.conv_group,
        radius: (config.sliding_window / 2) as usize,
        vocabulary: config.vocab_size,
        selector: None,
        // a causal sliding layer of window `w` sees the `w - 1` positions behind its query; a layer beside one with
        // no window of its own attends without a mask over the whole context
        windows: if config.has_causal_windows() {
            config
                .causal_windows
                .iter()
                .map(|window| window.map(|window| window.saturating_sub(1) as usize))
                .collect()
        } else {
            Vec::new()
        },
    }
}

fn shape_of_dflash2(config: &DFlash2Config) -> DFlashShape {
    DFlashShape {
        selector: Some(DFlashSelector {
            rank: config.selector_rank,
            top_k: config.selector_top_k,
        }),
        ..shape_of(&config.base)
    }
}

/// **Which export a drafter's `config.json` is**: a Hugging Face `DFlash2DraftModel` names its
/// architectures; Mirai's lalamo speculator does not.
fn is_dflash2_config(config: &[u8]) -> bool {
    // A bounded look at the top level only: the strict readers decide everything else.
    tenta_model_formats::read_dflash2_config(config).is_ok()
        || std::str::from_utf8(config).is_ok_and(|text| text.contains("\"DFlash2DraftModel\""))
}

/// **A DSpine drafter's configuration is refused by name in the DFlash reader** (TF-P02-104): a
/// DSpine drafter loads under its own kind ([`crate::dspine`]), so a DFlash load handed one says so
/// instead of failing in another export's reader.
fn refuse_dspine(config: &[u8]) -> ServingResult<()> {
    if tenta_model_formats::read_dspine_config(config).is_ok() {
        return Err(refused(
            "a DSpine drafter's configuration is not a DFlash export: a DSpine drafter loads \
             under its own kind (tenta_serving::dspine)",
        ));
    }
    Ok(())
}

/// **The shape of a drafter from its `config.json`**, either export.
pub fn shape_of_config(config: &[u8]) -> ServingResult<DFlashShape> {
    refuse_dspine(config)?;
    if let Ok(config) = tenta_model_formats::read_plain_dflash_config(config) {
        Ok(shape_of(&config))
    } else if is_dflash2_config(config) {
        let config = read_dflash2_config(config).map_err(|error| refused(error.to_string()))?;
        Ok(shape_of_dflash2(&config))
    } else {
        let config = read_dflash_config(config).map_err(|error| refused(error.to_string()))?;
        Ok(shape_of(&config))
    }
}

const PREFIX: &str = "speculator.draft_model";

impl DFlashImage {
    /// **Converts a drafter** from its `config.json` and its weights file, both as bytes the caller
    /// read once. `threads` workers fold and encode in parallel; the image is the same whatever
    /// the count, because each band of 32 rows is encoded on its own.
    pub fn convert(config: &[u8], weights: &[u8], threads: usize) -> ServingResult<Self> {
        let config = read_dflash_config(config).map_err(|error| refused(error.to_string()))?;
        let shape = shape_of(&config);
        let layout = DFlashLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        let source = DFlashSource::read(weights).map_err(|error| refused(error.to_string()))?;
        let d = shape.model_dim;
        let q = shape.query_width();
        let kv = shape.kv_width();
        let hidden = shape.hidden_dim;
        let matrix = |name: &str, rows: usize, columns: usize| {
            source
                .matrix(&format!("{PREFIX}.{name}"), rows, columns)
                .map(SourceMatrix::Hybrid)
                .map_err(|error| refused(error.to_string()))
        };
        let at = |kind, index, first_row, first_column| Destination {
            kind,
            index,
            first_row,
            first_column,
        };
        let mut plans = Vec::new();
        plans.push(SourcePlan {
            matrix: matrix("context_projection", d, config.feature_width())?,
            destinations: (0..shape.target_layers.len())
                .map(|index| at(DFlashMatrix::Context, index, 0, index * d))
                .collect(),
        });

        plans.push(SourcePlan {
            matrix: matrix("state_kv_projection", shape.layers * 2 * kv, d)?,
            destinations: (0..shape.layers)
                .flat_map(|layer| {
                    [
                        at(DFlashMatrix::ContextKey, layer, layer * 2 * kv, 0),
                        at(DFlashMatrix::ContextValue, layer, layer * 2 * kv + kv, 0),
                    ]
                })
                .collect(),
        });
        for layer in 0..shape.layers {
            let name = |part: &str| format!("layers.{layer}.{part}");
            plans.push(SourcePlan {
                matrix: matrix(&name("mixer_conv.kernel_projection"), shape.conv_rows(), d)?,
                destinations: vec![at(DFlashMatrix::MixerConv, layer, 0, 0)],
            });
            plans.push(SourcePlan {
                matrix: matrix(&name("mlp_conv.kernel_projection"), shape.conv_rows(), d)?,
                destinations: vec![at(DFlashMatrix::MlpConv, layer, 0, 0)],
            });
            plans.push(SourcePlan {
                matrix: matrix(&name("mixer.qkvg_projection"), q + 2 * kv, d)?,
                destinations: vec![
                    at(DFlashMatrix::Query, layer, 0, 0),
                    at(DFlashMatrix::Key, layer, q, 0),
                    at(DFlashMatrix::Value, layer, q + kv, 0),
                ],
            });
            plans.push(SourcePlan {
                matrix: matrix(&name("mixer.out_projection"), d, q)?,
                destinations: vec![at(DFlashMatrix::Output, layer, 0, 0)],
            });
            // The publisher's up projection answers (up, gate), in that order.
            plans.push(SourcePlan {
                matrix: matrix(&name("mlp.up_projection"), 2 * hidden, d)?,
                destinations: vec![
                    at(DFlashMatrix::Up, layer, 0, 0),
                    at(DFlashMatrix::Gate, layer, hidden, 0),
                ],
            });
            plans.push(SourcePlan {
                matrix: matrix(&name("mlp.down_projection"), d, hidden)?,
                destinations: vec![at(DFlashMatrix::Down, layer, 0, 0)],
            });
        }

        let mut bytes = vec![0_u8; layout.total_bytes()];
        write_vectors(&source, &shape, &layout, &mut bytes)?;
        let largest_reencode_error = encode_matrices(&plans, &layout, &mut bytes, threads.max(1))?;
        Ok(Self {
            shape,
            layout,
            bytes,
            source_sha256: source.sha256(),
            transformation: DFLASH_TRANSFORMATION,
            largest_reencode_error,
        })
    }

    /// **Converts a drafter in whichever export its `config.json` names**: Mirai's lalamo
    /// speculator through [`Self::convert`], a DFlash 2 FP8 export through
    /// [`Self::convert_dflash2`].
    pub fn convert_published(config: &[u8], weights: &[u8], threads: usize) -> ServingResult<Self> {
        refuse_dspine(config)?;
        if tenta_model_formats::read_plain_dflash_config(config).is_ok() {
            Self::convert_plain(config, weights, threads)
        } else if is_dflash2_config(config) {
            Self::convert_dflash2(config, weights, threads)
        } else {
            Self::convert(config, weights, threads)
        }
    }

    /// **Converts a published DFlash drafter with no convolutions and no selector** (the SpeakLeash
    /// Bielik drafters): `config.json` and the weights file, both as bytes the caller read once. See
    /// [`DFLASH_BF16_TRANSFORMATION`]. The mapping is the DFlash 2 one without the convolutions: `fc`
    /// is the context projection, each layer's own `k_proj` and `v_proj` serve the context and the block
    /// (the reference projects both through the same matrices), so those two land twice.
    pub fn convert_plain(config: &[u8], weights: &[u8], threads: usize) -> ServingResult<Self> {
        let config = tenta_model_formats::read_plain_dflash_config(config)
            .map_err(|error| refused(error.to_string()))?;
        let shape = shape_of(&config);
        let layout = DFlashLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        let source = DFlashSource::read(weights).map_err(|error| refused(error.to_string()))?;
        let plain = tenta_model_formats::PlainDFlashWeights::read(&source, &config)
            .map_err(|error| refused(error.to_string()))?;
        let d = shape.model_dim;
        let at = |kind, index, first_row, first_column| Destination {
            kind,
            index,
            first_row,
            first_column,
        };
        let one = |kind, index| vec![at(kind, index, 0, 0)];
        let mut plans = vec![SourcePlan {
            matrix: SourceMatrix::Bf16(plain.context),
            destinations: (0..shape.target_layers.len())
                .map(|index| at(DFlashMatrix::Context, index, 0, index * d))
                .collect(),
        }];
        for (layer, weights) in plain.layers.into_iter().enumerate() {
            plans.extend([
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.query),
                    destinations: one(DFlashMatrix::Query, layer),
                },
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.key),
                    destinations: vec![
                        at(DFlashMatrix::Key, layer, 0, 0),
                        at(DFlashMatrix::ContextKey, layer, 0, 0),
                    ],
                },
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.value),
                    destinations: vec![
                        at(DFlashMatrix::Value, layer, 0, 0),
                        at(DFlashMatrix::ContextValue, layer, 0, 0),
                    ],
                },
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.output),
                    destinations: one(DFlashMatrix::Output, layer),
                },
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.gate),
                    destinations: one(DFlashMatrix::Gate, layer),
                },
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.up),
                    destinations: one(DFlashMatrix::Up, layer),
                },
                SourcePlan {
                    matrix: SourceMatrix::Bf16(weights.down),
                    destinations: one(DFlashMatrix::Down, layer),
                },
            ]);
        }
        let mut bytes = vec![0_u8; layout.total_bytes()];
        write_dflash2_vectors(&shape, &layout, &mut bytes, |vector, dimensions| {
            source
                .bf16_tensor(&dflash2_vector_name(vector)?, dimensions)
                .map_err(|error| refused(error.to_string()))
        })?;
        let largest_reencode_error = encode_matrices(&plans, &layout, &mut bytes, threads.max(1))?;
        Ok(Self {
            shape,
            layout,
            bytes,
            source_sha256: source.sha256(),
            transformation: DFLASH_BF16_TRANSFORMATION,
            largest_reencode_error,
        })
    }

    /// **Converts a DFlash 2 drafter from its FP8 export** (TF-P02-095): `config.json` and the
    /// weights file, both as bytes the caller read once. See [`DFLASH2_FP8_TRANSFORMATION`].
    ///
    /// The mapping onto the drafter's arithmetic, read from the reference's own definition: the
    /// context projection is `fc` and its norm `hidden_norm`; each layer's context key and value
    /// are the layer's own `k_proj` and `v_proj` (the reference projects the context and the block
    /// through the same matrices), so those two land twice; `gate_proj`/`up_proj`/`down_proj` are
    /// the MLP; a convolution's `base_kernel [side, tap, channel]` is stored per channel as
    /// `[previous, current]` (tap 1 multiplies the previous row, tap 0 the current one), and its
    /// `kernel_projection` rows are already the coefficient rows the drafter reads
    /// (`[side, tap, group]`).
    pub fn convert_dflash2(config: &[u8], weights: &[u8], threads: usize) -> ServingResult<Self> {
        let config = read_dflash2_config(config).map_err(|error| refused(error.to_string()))?;
        let shape = shape_of_dflash2(&config);
        let layout = DFlashLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        let source = DFlashSource::read(weights).map_err(|error| refused(error.to_string()))?;
        let d = shape.model_dim;
        let q = shape.query_width();
        let kv = shape.kv_width();
        let hidden = shape.hidden_dim;
        // A published matrix is e4m3 under block scales (Inco's export) or plain BF16 (the
        // reference export): the one that is there is read.
        let fp8 = |name: &str, rows: usize, columns: usize| {
            source
                .fp8_block_matrix(name, rows, columns)
                .map(SourceMatrix::Fp8)
                .or_else(|_| {
                    source
                        .bf16_matrix(&format!("{name}.weight"), rows, columns)
                        .map(SourceMatrix::Bf16)
                })
                .map_err(|error| refused(error.to_string()))
        };
        let bf16 = |name: &str, rows: usize, columns: usize| {
            source
                .bf16_matrix(name, rows, columns)
                .map(SourceMatrix::Bf16)
                .map_err(|error| refused(error.to_string()))
        };
        let at = |kind, index, first_row, first_column| Destination {
            kind,
            index,
            first_row,
            first_column,
        };
        let one = |kind, index| vec![at(kind, index, 0, 0)];
        let mut plans = vec![SourcePlan {
            matrix: fp8("fc", d, config.base.feature_width())?,
            destinations: (0..shape.target_layers.len())
                .map(|index| at(DFlashMatrix::Context, index, 0, index * d))
                .collect(),
        }];
        for layer in 0..shape.layers {
            let name = |part: &str| format!("layers.{layer}.{part}");
            plans.extend([
                SourcePlan {
                    matrix: bf16(
                        &name("attention_conv.kernel_projection.weight"),
                        shape.conv_rows(),
                        d,
                    )?,
                    destinations: one(DFlashMatrix::MixerConv, layer),
                },
                SourcePlan {
                    matrix: bf16(
                        &name("mlp_conv.kernel_projection.weight"),
                        shape.conv_rows(),
                        d,
                    )?,
                    destinations: one(DFlashMatrix::MlpConv, layer),
                },
                SourcePlan {
                    matrix: fp8(&name("self_attn.q_proj"), q, d)?,
                    destinations: one(DFlashMatrix::Query, layer),
                },
                SourcePlan {
                    matrix: fp8(&name("self_attn.k_proj"), kv, d)?,
                    destinations: vec![
                        at(DFlashMatrix::Key, layer, 0, 0),
                        at(DFlashMatrix::ContextKey, layer, 0, 0),
                    ],
                },
                SourcePlan {
                    matrix: fp8(&name("self_attn.v_proj"), kv, d)?,
                    destinations: vec![
                        at(DFlashMatrix::Value, layer, 0, 0),
                        at(DFlashMatrix::ContextValue, layer, 0, 0),
                    ],
                },
                SourcePlan {
                    matrix: fp8(&name("self_attn.o_proj"), d, q)?,
                    destinations: one(DFlashMatrix::Output, layer),
                },
                SourcePlan {
                    matrix: fp8(&name("mlp.gate_proj"), hidden, d)?,
                    destinations: one(DFlashMatrix::Gate, layer),
                },
                SourcePlan {
                    matrix: fp8(&name("mlp.up_proj"), hidden, d)?,
                    destinations: one(DFlashMatrix::Up, layer),
                },
                SourcePlan {
                    matrix: fp8(&name("mlp.down_proj"), d, hidden)?,
                    destinations: one(DFlashMatrix::Down, layer),
                },
            ]);
        }
        plans.push(SourcePlan {
            matrix: bf16(
                "candidate_selector.hidden_projection.weight",
                config.selector_rank,
                d,
            )?,
            destinations: one(DFlashMatrix::SelectorProjection, 0),
        });

        let mut bytes = vec![0_u8; layout.total_bytes()];
        write_dflash2_vectors(&shape, &layout, &mut bytes, |vector, dimensions| {
            source
                .bf16_tensor(&dflash2_vector_name(vector)?, dimensions)
                .map_err(|error| refused(error.to_string()))
        })?;
        for (table, name) in [
            (
                DFlashTable::PredecessorCodebook,
                "candidate_selector.predecessor_codebook",
            ),
            (
                DFlashTable::SuccessorCodebook,
                "candidate_selector.successor_codebook",
            ),
        ] {
            let placed = layout
                .placed_table(table)
                .map_err(|error| refused(error.to_string()))?;
            let published = source
                .bf16_matrix(name, placed.rows, placed.columns)
                .map_err(|error| refused(error.to_string()))?;
            bytes
                .get_mut(placed.offset..placed.offset + placed.bytes())
                .ok_or_else(|| refused("a table lies past the image"))?
                .copy_from_slice(published.bytes());
        }
        let largest_reencode_error = encode_matrices(&plans, &layout, &mut bytes, threads.max(1))?;
        Ok(Self {
            shape,
            layout,
            bytes,
            source_sha256: source.sha256(),
            // a plain BF16 export (z-lab's reference, RadixArk's Qwen4 drafter) is re-encoded from its BF16 values
            transformation: if config.block_fp8 {
                DFLASH2_FP8_TRANSFORMATION
            } else {
                DFLASH2_BF16_TRANSFORMATION
            },
            largest_reencode_error,
        })
    }
}

/// **A vector of a DFlash 2 drafter as its export names it**, whichever container holds it.
#[derive(Clone, Copy, Debug)]
enum Dflash2Vector {
    /// A norm of the image, `index` its layer (zero for the context and output norms).
    Norm(DFlashVector, usize),
    /// A convolution's base kernel `[side, tap, channel]` (`2 × 2 × model_dim`): the mixer's or the MLP's of `layer`.
    ConvBase { layer: usize, mlp: bool },
}

/// A DFlash 2 drafter's vectors, each read by `read` as `f32` values of the dimensions it is handed (outermost first):
/// its norms as stored and its convolutions' base kernels laid out per channel as `[previous, current]`.
fn write_dflash2_vectors(
    shape: &DFlashShape,
    layout: &DFlashLayout,
    bytes: &mut [u8],
    read: impl Fn(Dflash2Vector, &[u64]) -> ServingResult<Vec<f32>>,
) -> ServingResult<()> {
    let d = shape.model_dim;
    let mut put = |kind: DFlashVector, index: usize, values: &[f32]| -> ServingResult<()> {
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
    let norm = |kind: DFlashVector, index: usize, length: usize| {
        read(Dflash2Vector::Norm(kind, index), &[length as u64])
    };
    for kind in [DFlashVector::ContextNorm, DFlashVector::OutputNorm] {
        put(kind, 0, &norm(kind, 0, d)?)?;
    }
    for layer in 0..shape.layers {
        for (kind, length) in [
            (DFlashVector::PreMixerNorm, d),
            (DFlashVector::PreMlpNorm, d),
            (DFlashVector::QueryNorm, shape.head_dim),
            (DFlashVector::KeyNorm, shape.head_dim),
        ] {
            put(kind, layer, &norm(kind, layer, length)?)?;
        }
        for (mlp, pre, post) in shape
            .has_convolutions()
            .then_some([
                (
                    false,
                    DFlashVector::MixerPreConv,
                    DFlashVector::MixerPostConv,
                ),
                (true, DFlashVector::MlpPreConv, DFlashVector::MlpPostConv),
            ])
            .into_iter()
            .flatten()
        {
            let kernel = read(Dflash2Vector::ConvBase { layer, mlp }, &[2, 2, d as u64])?;
            for (side, kind) in [(0, pre), (1, post)] {
                let tap = |offset: usize, channel: usize| {
                    kernel
                        .get((side * 2 + offset) * d + channel)
                        .copied()
                        .unwrap_or(f32::NAN)
                };
                let per_channel: Vec<f32> = (0..d)
                    .flat_map(|channel| [tap(1, channel), tap(0, channel)])
                    .collect();
                put(kind, layer, &per_channel)?;
            }
        }
    }
    Ok(())
}

/// The name a Hugging Face DFlash 2 export gives `vector`.
fn dflash2_vector_name(vector: Dflash2Vector) -> ServingResult<String> {
    Ok(match vector {
        Dflash2Vector::Norm(DFlashVector::ContextNorm, _) => "hidden_norm.weight".to_owned(),
        Dflash2Vector::Norm(DFlashVector::OutputNorm, _) => "norm.weight".to_owned(),
        Dflash2Vector::Norm(DFlashVector::PreMixerNorm, layer) => {
            format!("layers.{layer}.input_layernorm.weight")
        }
        Dflash2Vector::Norm(DFlashVector::PreMlpNorm, layer) => {
            format!("layers.{layer}.post_attention_layernorm.weight")
        }
        Dflash2Vector::Norm(DFlashVector::QueryNorm, layer) => {
            format!("layers.{layer}.self_attn.q_norm.weight")
        }
        Dflash2Vector::Norm(DFlashVector::KeyNorm, layer) => {
            format!("layers.{layer}.self_attn.k_norm.weight")
        }
        Dflash2Vector::ConvBase { layer, mlp } => format!(
            "layers.{layer}.{}.base_kernel",
            if mlp { "mlp_conv" } else { "attention_conv" }
        ),
        Dflash2Vector::Norm(kind, _) => {
            return Err(refused(format!("a DFlash 2 export holds no {kind:?}")));
        }
    })
}

/// **Reads a fetched pinned drafter from `directory` and converts it** (TF-P02-021): each file the
/// conversion reads is read once into memory, its length and SHA-256 are computed over exactly
/// those bytes and compared with the catalogue pin, and the conversion reads the same buffer — so
/// the bytes verified are the bytes converted, with no window between a check and a use. Answers
/// the image and the SHA-256 of the weights file it came from.
///
/// An entry that pins a GGUF drafter ([`gguf`]) is that one file, converted with its projections' `Q4_K` blocks kept.
pub fn load_pinned(
    entry: &tenta_speculative::drafter::DrafterEntry,
    directory: &std::path::Path,
    threads: usize,
) -> ServingResult<DFlashImage> {
    entry.admit().map_err(|error| refused(error.to_string()))?;
    if let Ok(file) = pinned(entry, ".gguf") {
        let bytes = read_verified(directory, file)?;
        return DFlashImage::convert_gguf(&bytes, gguf::target_layers_of(entry)?, threads);
    }
    let config = read_verified(directory, pinned(entry, "config.json")?)?;
    let weights = read_verified(directory, pinned(entry, ".safetensors")?)?;
    DFlashImage::convert_published(&config, &weights, threads)
}

/// **The shape of a fetched pinned drafter**, read from its verified `config.json` alone — what
/// placement needs before anything is loaded (TF-P02-021). The conversion verifies every file
/// again in the read it converts.
///
/// An entry that pins a GGUF drafter is read for its header and tensor directory alone ([`gguf::header_shape`]).
pub fn pinned_shape(
    entry: &tenta_speculative::drafter::DrafterEntry,
    directory: &std::path::Path,
) -> ServingResult<DFlashShape> {
    entry.admit().map_err(|error| refused(error.to_string()))?;
    if let Ok(file) = pinned(entry, ".gguf") {
        return gguf::header_shape(&directory.join(file.path), gguf::target_layers_of(entry)?);
    }
    let config = read_verified(directory, pinned(entry, "config.json")?)?;
    shape_of_config(&config)
}

pub(crate) fn pinned<'a>(
    entry: &'a tenta_speculative::drafter::DrafterEntry,
    suffix: &str,
) -> ServingResult<&'a tenta_speculative::drafter::PinnedFile> {
    entry
        .files
        .iter()
        .find(|file| file.path.ends_with(suffix))
        .ok_or_else(|| refused(format!("the entry {} pins no {suffix}", entry.id)))
}

/// **What a cache directory's files are, against their pins.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PinCheck {
    /// Every pinned file is there with its pinned length and SHA-256.
    Verified,
    /// A file is missing or differs from its pin: the directory is not this drafter.
    Differs(String),
}

/// **Holds every pinned file of `entry` in `directory` to its pin**, hashing each as a stream of
/// bounded reads, never more than its pinned length (TF-P02-021): what a drafter cache checks
/// before it trusts a directory a fetch may not have finished. A file that cannot be read now (an
/// I/O error other than its absence) is an error, not a difference — the directory may be good,
/// and the caller should not discard it.
pub fn verify_pinned(
    entry: &tenta_speculative::drafter::DrafterEntry,
    directory: &std::path::Path,
) -> ServingResult<PinCheck> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    entry.admit().map_err(|error| refused(error.to_string()))?;
    let mut buffer = vec![0_u8; 8 << 20];
    for file in entry.files {
        let path = directory.join(file.path);
        let failed = |error: std::io::Error| refused(format!("{}: {error}", path.display()));
        let handle = match std::fs::File::open(&path) {
            Ok(handle) => handle,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(PinCheck::Differs(format!("{} is missing", path.display())));
            }
            Err(error) => return Err(failed(error)),
        };
        let metadata = handle.metadata().map_err(failed)?;
        if !metadata.is_file() || metadata.len() != file.bytes {
            return Ok(PinCheck::Differs(format!(
                "{} is {} bytes; the catalogue pins {}",
                path.display(),
                metadata.len(),
                file.bytes
            )));
        }
        let mut digest = Sha256::new();
        let mut seen = 0_u64;
        let mut reader = handle.take(file.bytes.saturating_add(1));
        loop {
            let read = reader.read(&mut buffer).map_err(failed)?;
            if read == 0 {
                break;
            }
            digest.update(buffer.get(..read).unwrap_or_default());
            seen += read as u64;
        }
        let hex: String = digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if seen != file.bytes || hex != file.sha256 {
            return Ok(PinCheck::Differs(format!(
                "{} has SHA-256 {hex}; the catalogue pins {}",
                path.display(),
                file.sha256
            )));
        }
    }
    Ok(PinCheck::Verified)
}

/// Reads one pinned file once and holds its length and SHA-256 to the pin. The length is checked
/// on the open handle before anything is read, and the read is bounded by the pinned length, so a
/// file that is not what the pin says — a link to a device, a file that grew — costs no more
/// memory than the pin allows.
pub(crate) fn read_verified(
    directory: &std::path::Path,
    file: &tenta_speculative::drafter::PinnedFile,
) -> ServingResult<Vec<u8>> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let path = directory.join(file.path);
    let failed = |error: std::io::Error| refused(format!("{}: {error}", path.display()));
    let handle = std::fs::File::open(&path).map_err(failed)?;
    let metadata = handle.metadata().map_err(failed)?;
    if !metadata.is_file() || metadata.len() != file.bytes {
        return Err(refused(format!(
            "{} is {} bytes; the catalogue pins {} bytes",
            path.display(),
            metadata.len(),
            file.bytes
        )));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(file.bytes).unwrap_or(usize::MAX))
        .map_err(|error| refused(format!("{}: {error}", path.display())))?;
    handle
        .take(file.bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    if bytes.len() as u64 != file.bytes || hex != file.sha256 {
        return Err(refused(format!(
            "{} is {} bytes with SHA-256 {hex}; the catalogue pins {} bytes with SHA-256 {}",
            path.display(),
            bytes.len(),
            file.bytes,
            file.sha256
        )));
    }
    Ok(bytes)
}

/// **One upload of a drafter load**: the component, the offset, the bytes and the chunk hash the
/// backend checks them against.
pub struct DFlashChunk<'a> {
    pub component: u32,
    pub offset: u64,
    pub bytes: &'a [u8],
    pub hash: tenta_device::plugin::repr::ContentHashRepr,
}

/// **What a drafter load begins with and writes** (TF-P02-021): the encoded manifest under the
/// `amd-dflash-drafter` profile, its content address, the drafter's snapshot, and the leaves the
/// weights writes are checked against.
pub struct DFlashLoad {
    pub manifest: Vec<u8>,
    pub hash: tenta_device::plugin::repr::ContentHashRepr,
    pub snapshot: tenta_device::plugin::repr::ModelSnapshotRepr,
    pub metadata: Vec<u8>,
    leaves: Vec<tenta_execution_artifact::ChunkDigest>,
}

/// The largest write a drafter load makes: the producer's own chunk, a whole number of leaves.
const DRAFTER_UPLOAD_BYTES: usize = crate::producer::UPLOAD_CHUNK_BYTES;

impl DFlashImage {
    /// **The destination encoding the image's one weights tensor declares**: interleaved `Q8_0`, or `Q4_K` row-major
    /// for an image whose projections keep a GGUF drafter's blocks (ADR-0012 amendment of 2026-12-19).
    #[must_use]
    pub const fn destination_encoding(&self) -> u32 {
        self.layout.projections().image_encoding()
    }

    /// **The load this image is written through**: a manifest whose one weights tensor is the
    /// image, and a snapshot naming the drafter's shape for a seat context of `context` positions.
    pub fn load(&self, context: u64) -> ServingResult<DFlashLoad> {
        let shape = &self.shape;
        let words = |value: usize| value as u64;
        let projections = self.layout.projections();
        image_load(
            &ImageLoadParts {
                shape_bytes: &tenta_execution_artifact::encode_dflash_image_shape(
                    shape,
                    projections,
                ),
                source_sha256: self.source_sha256,
                transformation: self.transformation,
                image: &self.bytes,
                layers: words(shape.layers),
                hidden: words(shape.model_dim),
                feed_forward: words(shape.hidden_dim),
                query_heads: words(shape.heads),
                kv_heads: words(shape.kv_heads),
                head_dim: words(shape.head_dim),
                rope_base: shape.rope_base,
                epsilon: shape.epsilon,
                vocabulary: shape.vocabulary,
                context,
            },
            |length, leaves, snapshot, binding| {
                tenta_execution_artifact::dflash_artifact(
                    shape,
                    projections,
                    length,
                    leaves,
                    snapshot,
                    binding,
                )
            },
        )
    }
}

/// **What a one-image drafter's load is cut from**: its shape's metadata, its source and conversion,
/// the image, and the fields of the snapshot's model shape.
pub(crate) struct ImageLoadParts<'a> {
    pub shape_bytes: &'a [u8],
    pub source_sha256: [u8; 32],
    pub transformation: &'a str,
    pub image: &'a [u8],
    pub layers: u64,
    pub hidden: u64,
    pub feed_forward: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rope_base: f32,
    pub epsilon: f32,
    pub vocabulary: u32,
    pub context: u64,
}

/// **The load a one-image drafter is written through** (DFlash, DSpine): the manifest `artifact`
/// builds over the image's leaves, its content address, and a snapshot naming the shape for a seat
/// context of `parts.context` positions.
pub(crate) fn image_load(
    parts: &ImageLoadParts<'_>,
    artifact: impl FnOnce(
        u64,
        Vec<tenta_execution_artifact::ChunkDigest>,
        tenta_core_types::ContentHash,
        &tenta_execution_artifact::DFlashBinding,
    ) -> tenta_execution_artifact::ExecutionArtifactResult<
        tenta_execution_artifact::DFlashArtifact,
    >,
) -> ServingResult<DFlashLoad> {
    use sha2::{Digest, Sha256};
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
    };
    let hash = |schema: &str, bytes: &[u8]| -> ServingResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(schema, 1).map_err(|error| refused(format!("{error:?}")))?,
            Sha256::digest(bytes).into(),
        ))
    };
    let repr = |value: &ContentHash| {
        ContentHashRepr::of(value).map_err(|refusal| refused(refusal.to_string()))
    };
    let source = ContentHash::new(
        SchemaId::new("tentaforge-model-source", 1)
            .map_err(|error| refused(format!("{error:?}")))?,
        parts.source_sha256,
    );
    let mut identity = Vec::new();
    identity.extend_from_slice(&parts.source_sha256);
    identity.extend_from_slice(parts.transformation.as_bytes());
    identity.extend_from_slice(parts.shape_bytes);
    let snapshot_hash = hash("tentaforge-model-snapshot", &identity)?;
    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(16);
    let leaves = tenta_execution_artifact::chunk_leaves_parallel(parts.image, threads);
    let binding = tenta_execution_artifact::DFlashBinding {
        id: "draft-v1".to_owned(),
        version: 1,
        hash: hash("tentaforge-binding-schema", b"draft-v1")?,
    };
    let artifact = artifact(
        parts.image.len() as u64,
        leaves.clone(),
        snapshot_hash.clone(),
        &binding,
    )
    .map_err(|error| refused(error.to_string()))?;
    let manifest = artifact
        .manifest
        .encode()
        .map_err(|error| refused(error.to_string()))?;
    let address = artifact
        .manifest
        .content_address()
        .map_err(|error| refused(error.to_string()))?;
    let profile = &artifact.manifest.profile;
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: repr(&source)?,
        source_artifact_length: parts.image.len() as u64,
        profile: ProfileRefRepr::new(
            &profile.name,
            profile.version,
            repr(&profile.body_hash)?,
            repr(&profile.schema_ref)?,
        )
        .map_err(|refusal| refused(refusal.to_string()))?,
        shape_hash: repr(&hash("tentaforge-model-shape", parts.shape_bytes)?)?,
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: parts.layers,
            hidden: parts.hidden,
            feed_forward: parts.feed_forward,
            query_heads: parts.query_heads,
            kv_heads: parts.kv_heads,
            head_dim: parts.head_dim,
            kv_elements: parts.kv_heads * parts.head_dim,
            rotary_dim: parts.head_dim,
            rope_base_bits: parts.rope_base.to_bits(),
            epsilon_bits: parts.epsilon.to_bits(),
            context: parts.context,
            vocabulary: u64::from(parts.vocabulary),
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: repr(&source)?,
        pinned_processors_hash: repr(&source)?,
        pinned_configuration_hash: repr(&hash(
            "tentaforge-configuration",
            parts.transformation.as_bytes(),
        )?)?,
        snapshot_hash: repr(&snapshot_hash)?,
    };
    Ok(DFlashLoad {
        manifest,
        hash: repr(&address)?,
        snapshot,
        metadata: artifact.metadata,
        leaves,
    })
}

impl DFlashLoad {
    /// A load assembled by another drafter kind's image (MTP), whose chunks are cut the same way.
    pub(crate) fn assembled(
        manifest: Vec<u8>,
        hash: tenta_device::plugin::repr::ContentHashRepr,
        snapshot: tenta_device::plugin::repr::ModelSnapshotRepr,
        metadata: Vec<u8>,
        leaves: Vec<tenta_execution_artifact::ChunkDigest>,
    ) -> Self {
        Self {
            manifest,
            hash,
            snapshot,
            metadata,
            leaves,
        }
    }

    /// **Every write of the load, in order**: the metadata, then the image in whole leaves.
    pub fn chunks<'a>(&'a self, image: &'a [u8]) -> ServingResult<Vec<DFlashChunk<'a>>> {
        use tenta_device::plugin::repr::ContentHashRepr;
        let mut chunks = vec![DFlashChunk {
            component: tenta_execution_artifact::COMPONENT_METADATA,
            offset: 0,
            bytes: &self.metadata,
            hash: ContentHashRepr::of(
                &tenta_execution_artifact::chunk_hash(&self.metadata)
                    .map_err(|error| refused(error.to_string()))?,
            )
            .map_err(|refusal| refused(refusal.to_string()))?,
        }];
        let leaf = tenta_execution_artifact::TREE_CHUNK_BYTES as usize;
        for (index, piece) in image.chunks(DRAFTER_UPLOAD_BYTES).enumerate() {
            let first = index * DRAFTER_UPLOAD_BYTES / leaf;
            let count = piece.len().div_ceil(leaf);
            let leaves = self
                .leaves
                .get(first..first + count)
                .ok_or_else(|| refused("a write reaches past the image's leaves"))?;
            let node = tenta_execution_artifact::write_tree_hash(piece.len() as u64, leaves)
                .map_err(|error| refused(error.to_string()))?;
            chunks.push(DFlashChunk {
                component: tenta_execution_artifact::COMPONENT_WEIGHTS,
                offset: (index * DRAFTER_UPLOAD_BYTES) as u64,
                bytes: piece,
                hash: ContentHashRepr::of(&node).map_err(|refusal| refused(refusal.to_string()))?,
            });
        }
        Ok(chunks)
    }
}

fn write_vectors(
    source: &DFlashSource<'_>,
    shape: &DFlashShape,
    layout: &DFlashLayout,
    bytes: &mut [u8],
) -> ServingResult<()> {
    let d = shape.model_dim;
    let mut put = |kind: DFlashVector, index: usize, values: Vec<f32>| -> ServingResult<()> {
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
        for (word, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    };
    let vector = |name: &str, length: usize| {
        source
            .f32_vector(&format!("{PREFIX}.{name}"), length)
            .map_err(|error| refused(error.to_string()))
    };
    let conv = |name: &str| {
        source
            .bf16_tensor(&format!("{PREFIX}.{name}"), &[d as u64, 2])
            .map_err(|error| refused(error.to_string()))
    };
    put(
        DFlashVector::ContextNorm,
        0,
        vector("context_norm.scales", d)?,
    )?;
    put(
        DFlashVector::OutputNorm,
        0,
        vector("output_norm.scales", d)?,
    )?;
    for layer in 0..shape.layers {
        let name = |part: &str| format!("layers.{layer}.{part}");
        put(
            DFlashVector::PreMixerNorm,
            layer,
            vector(&name("pre_mixer_norm.scales"), d)?,
        )?;
        put(
            DFlashVector::PreMlpNorm,
            layer,
            vector(&name("pre_mlp_norm.scales"), d)?,
        )?;
        put(
            DFlashVector::QueryNorm,
            layer,
            vector(&name("mixer.query_norm.scales"), shape.head_dim)?,
        )?;
        put(
            DFlashVector::KeyNorm,
            layer,
            vector(&name("mixer.key_norm.scales"), shape.head_dim)?,
        )?;
        put(
            DFlashVector::MixerPreConv,
            layer,
            conv(&name("mixer_conv.pre_conv.weights"))?,
        )?;
        put(
            DFlashVector::MixerPostConv,
            layer,
            conv(&name("mixer_conv.post_conv.weights"))?,
        )?;
        put(
            DFlashVector::MlpPreConv,
            layer,
            conv(&name("mlp_conv.pre_conv.weights"))?,
        )?;
        put(
            DFlashVector::MlpPostConv,
            layer,
            conv(&name("mlp_conv.post_conv.weights"))?,
        )?;
    }
    Ok(())
}

/// **One band's encoded rows for one destination**: the destination group's whole region, which
/// is contiguous because a band is one group of [`INTERLEAVE_ROWS`] rows.
struct EncodedGroup {
    offset: usize,
    bytes: Vec<u8>,
    /// The largest distance a weight of the group moved in the encoding.
    error: f32,
}

/// Encodes `rows` (`32 × columns` effective weights) into one interleave group of a destination
/// `steps` wide, starting at source column `first_column`. Answers the bytes and the largest
/// distance any weight moved, read back from the stored scale and code.
pub(crate) fn encode_group(
    band: &[f32],
    columns: usize,
    first_column: usize,
    steps: usize,
) -> ServingResult<(Vec<u8>, f32)> {
    let mut error = 0.0_f32;
    let mut out = vec![0_u8; steps * INTERLEAVE_ROWS * DFLASH_Q8_STEP_BYTES];
    let short = || refused("a band or a step is shorter than its layout");
    for row in 0..INTERLEAVE_ROWS {
        let values = band
            .get(row * columns..(row + 1) * columns)
            .ok_or_else(short)?;
        for step in 0..steps {
            let at = (step * INTERLEAVE_ROWS + row) * DFLASH_Q8_STEP_BYTES;
            let target = out
                .get_mut(at..at + DFLASH_Q8_STEP_BYTES)
                .ok_or_else(short)?;
            let (scales, codes) = target.split_at_mut(16);
            let start = first_column + step * DFLASH_Q8_STEP_COLUMNS;
            let blocks = values
                .get(start..start + DFLASH_Q8_STEP_COLUMNS)
                .ok_or_else(short)?
                .as_chunks::<32>()
                .0;
            for ((block, scale), block_codes) in blocks
                .iter()
                .zip(scales.as_chunks_mut::<2>().0)
                .zip(codes.as_chunks_mut::<32>().0)
            {
                let encoded = tenta_quant::encode_q8_0_block(block)
                    .ok_or_else(|| refused("a weight is not finite"))?;
                let (head, quants) = encoded.split_at(2);
                scale.copy_from_slice(head);
                let step = tenta_quant::fp16_to_f32(u16::from_le_bytes([scale[0], scale[1]]));
                for ((code, value), weight) in block_codes.iter_mut().zip(quants).zip(block) {
                    *code = *value ^ 0x80;
                    error = error.max((step * f32::from(*value as i8) - weight).abs());
                }
            }
        }
    }
    Ok((out, error))
}

fn encode_matrices(
    plans: &[SourcePlan<'_>],
    layout: &DFlashLayout,
    bytes: &mut [u8],
    threads: usize,
) -> ServingResult<f32> {
    // Every (plan, band) pair is a job; a worker takes the next one until none is left.
    let jobs: Vec<(usize, usize)> = plans
        .iter()
        .enumerate()
        .flat_map(|(plan, source)| {
            (0..source.matrix.rows() / DFLASH_HADAMARD_BLOCK).map(move |band| (plan, band))
        })
        .collect();
    let next = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::sync_channel::<ServingResult<Vec<EncodedGroup>>>(threads * 2);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let sender = sender.clone();
            let next = &next;
            let jobs = &jobs;
            scope.spawn(move || {
                let mut band = Vec::new();
                loop {
                    let job = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(plan, index)) = jobs.get(job) else {
                        break;
                    };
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
        let mut first_error = None;
        let mut largest = 0.0_f32;
        for result in receiver {
            match result {
                Ok(groups) => {
                    for group in groups {
                        largest = largest.max(group.error);
                        match bytes.get_mut(group.offset..group.offset + group.bytes.len()) {
                            Some(target) => target.copy_from_slice(&group.bytes),
                            None => {
                                first_error.get_or_insert(refused("a group lies past the image"));
                            }
                        }
                    }
                }
                Err(error) => {
                    // Stop handing out work; the workers drain what they hold.
                    next.store(jobs.len(), Ordering::Relaxed);
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(largest), Err)
    })
}

fn encode_band(
    plan: &SourcePlan<'_>,
    index: usize,
    layout: &DFlashLayout,
    band: &mut Vec<f32>,
) -> ServingResult<Vec<EncodedGroup>> {
    let columns = plan.matrix.columns();
    band.resize(DFLASH_HADAMARD_BLOCK * columns, 0.0);
    let first = index * DFLASH_HADAMARD_BLOCK;
    plan.matrix.band(first, band);
    let mut groups = Vec::new();
    for destination in &plan.destinations {
        let placed = layout
            .placed_matrix(destination.kind, destination.index)
            .map_err(|error| refused(error.to_string()))?;
        let Some(row) = first.checked_sub(destination.first_row) else {
            continue;
        };
        if row >= placed.rows {
            continue;
        }
        let steps = placed.columns / DFLASH_Q8_STEP_COLUMNS;
        let (bytes, error) = encode_group(band, columns, destination.first_column, steps)?;
        groups.push(EncodedGroup {
            offset: placed.offset
                + (row / INTERLEAVE_ROWS) * steps * INTERLEAVE_ROWS * DFLASH_Q8_STEP_BYTES,
            bytes,
            error,
        });
    }
    Ok(groups)
}

#[cfg(test)]
mod dflash_conversion_tests {
    use super::*;
    use tenta_execution_artifact::{ResidentMetadataSource, dflash_q8_step_offset};

    /// **A DSpine drafter's configuration is refused by name before any conversion** (TF-P02-104):
    /// the shape and the conversion both say it is a DSpine drafter, not that it failed another
    /// export's reader.
    #[test]
    fn a_dspine_drafter_is_refused_by_name() {
        let config = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,"block_size":16,
            "code_bridge_second_pass":{"first_exact":1,"head_topk":16,"mode":"serial_table"},
            "dflash_config":{"draft_block_causal":true,"mask_token_id":7,
            "selected_prefix_code_bridge":{"code_size":8,"eps":1e-06,"kappa":10.0,"rank":4},
            "selected_prefix_feature_layers":[1,2],"selected_prefix_feature_write_mode":"independent",
            "selected_prefix_feature_writes":true,"selected_prefix_terminal":false,"target_layer_ids":[0,2]},
            "head_dim":4,"hidden_act":"silu","hidden_size":16,"intermediate_size":24,"is_causal":true,
            "layer_types":["sliding_attention","sliding_attention"],"max_window_layers":2,
            "model_type":"qwen3","num_attention_heads":4,"num_hidden_layers":2,"num_key_value_heads":2,
            "num_target_layers":4,"rms_norm_eps":1e-06,
            "rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"sliding_window":64,
            "tie_word_embeddings":false,"use_sliding_window":true,"vocab_size":32}"#;
        assert!(tenta_model_formats::read_dspine_config(config.as_bytes()).is_ok());
        for reason in [
            shape_of_config(config.as_bytes())
                .expect_err("refused")
                .to_string(),
            DFlashImage::convert_published(config.as_bytes(), &[], 1)
                .expect_err("refused")
                .to_string(),
        ] {
            assert!(reason.contains("DSpine drafter"), "{reason}");
        }
    }

    /// The resident `Q8_0` step this module writes for a group is the one the shared transcoder
    /// writes from the same `Q8_0` source blocks: the layout is one layout, not two that agree
    /// today.
    #[test]
    fn an_encoded_group_is_the_shared_transcoders_q8_group() {
        let columns = 512;
        let steps = columns / 256;
        let band: Vec<f32> = (0..32 * columns)
            .map(|at| ((at * 7919) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let (ours, _) = encode_group(&band, columns, 0, steps).expect("encoded");
        // The same rows as GGUF Q8_0 source blocks, row after row.
        let mut source = Vec::new();
        for row in 0..32 {
            for block in 0..columns / 32 {
                let values: &[f32; 32] = band
                    [row * columns + block * 32..row * columns + block * 32 + 32]
                    .try_into()
                    .expect("32");
                source.extend_from_slice(&tenta_quant::encode_q8_0_block(values).expect("finite"));
            }
        }
        let hash = |value: u8| {
            tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("tentaforge-model-source", 1).expect("schema"),
                [value; 32],
            )
        };
        let record = ResidentMetadataSource {
            name: "test.weight".to_owned(),
            source_artifact_hash: hash(1),
            source_byte_offset: 0,
            source_byte_length: source.len() as u64,
            source_dimensions: vec![columns as u64, 32],
            source_encoding: 9,
            source_content_hash: hash(2),
            destination_span: 0,
            destination_offset: 0,
            destination_length: ours.len() as u64,
            destination_rows: 32,
            destination_columns: columns as u32,
            destination_groups: 1,
            destination_encoding: 6,
            destination_group_shift: 5,
            destination_row_padding: 0,
            destination_block_bytes: 272,
            destination_alignment: 256,
        };
        let mut theirs = vec![0_u8; ours.len()];
        tenta_execution_artifact::write_resident_group(&record, &source, &mut theirs, 0, 32)
            .expect("the shared transcoder");
        assert_eq!(ours, theirs);
        assert_eq!(dflash_q8_step_offset(1, 1, steps), (32 + 1) * 272);
    }
}

#[cfg(test)]
mod dflash_real_file_tests {
    use super::*;
    use tenta_execution_artifact::dflash_q8_step_offset;

    /// `H[a][b] = (-1)^popcount(a & b) / sqrt(32)`, from the definition.
    fn hadamard(a: usize, b: usize) -> f64 {
        let sign = if (a & b).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign / 32_f64.sqrt()
    }

    /// The resident weight at `(row, column)` of a converted matrix, decoded from its `Q8_0` step.
    fn resident(bytes: &[u8], offset: usize, columns: usize, row: usize, column: usize) -> f64 {
        let steps = columns / 256;
        let step = offset + dflash_q8_step_offset(row, column / 256, steps);
        let within = (column % 256) / 32;
        let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
            bytes[step + within * 2],
            bytes[step + within * 2 + 1],
        ]));
        let code = (bytes[step + 16 + (column % 256)] ^ 0x80) as i8;
        f64::from(scale) * f64::from(code)
    }

    /// **The converted image against the published product, on random blocks of the real file**:
    /// each sampled resident weight is within half a `Q8_0` step (plus rounding) of the weight the
    /// publisher's product applies, computed here from the definition of the two-sided Hadamard
    /// transform over the stored 4-bit matrix — not from the converter's butterfly.
    #[test]
    #[ignore = "converts the fetched drafter named by TENTA_DFLASH_DIR (about 1 GB)"]
    fn the_converted_image_applies_the_published_weights() {
        let directory = std::path::PathBuf::from(std::env::var("TENTA_DFLASH_DIR").expect("dir"));
        let config = std::fs::read(directory.join("config.json")).expect("config.json");
        let weights = std::fs::read(directory.join("model.safetensors")).expect("weights");
        let started = std::time::Instant::now();
        let image = DFlashImage::convert(&config, &weights, 16).expect("converted");
        eprintln!(
            "converted {} bytes in {:.1} s",
            image.bytes.len(),
            started.elapsed().as_secs_f64()
        );
        let source = DFlashSource::read(&weights).expect("source");
        let cases = [
            (
                "layers.0.mixer.qkvg_projection",
                DFlashMatrix::Key,
                0,
                4096,
                5120,
                6144,
            ),
            (
                "layers.3.mlp.up_projection",
                DFlashMatrix::Gate,
                3,
                17_408,
                5120,
                34_816,
            ),
            (
                "layers.4.mlp.down_projection",
                DFlashMatrix::Down,
                4,
                0,
                17_408,
                5120,
            ),
            (
                "context_projection",
                DFlashMatrix::Context,
                2,
                0,
                25_600,
                5120,
            ),
            (
                "state_kv_projection",
                DFlashMatrix::ContextValue,
                1,
                3072,
                5120,
                10_240,
            ),
        ];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        for (name, kind, index, first_row, source_columns, source_rows) in cases {
            let matrix = source
                .matrix(&format!("{PREFIX}.{name}"), source_rows, source_columns)
                .expect("source matrix");
            let placed = image.layout.placed_matrix(kind, index).expect("placed");
            let column_base = if kind == DFlashMatrix::Context {
                index * 5120
            } else {
                0
            };
            let mut worst = 0.0_f64;
            for _ in 0..64 {
                let row = random(placed.rows);
                let column = random(placed.columns);
                let (source_row, source_column) = (first_row + row, column_base + column);
                let (row_block, column_block) = (
                    source_row - source_row % 32,
                    source_column - source_column % 32,
                );
                let mut expected = 0.0_f64;
                for a in 0..32 {
                    for b in 0..32 {
                        expected += hadamard(source_row % 32, a)
                            * f64::from(matrix.stored(row_block + a, column_block + b))
                            * hadamard(b, source_column % 32);
                    }
                }
                let (output_sign, input_sign) = matrix.signs(source_row, source_column);
                expected *= f64::from(output_sign * input_sign);
                let found = resident(&image.bytes, placed.offset, placed.columns, row, column);
                // The block's scale bounds the step: a sampled weight is at most half a step off,
                // plus the scale's own half-precision rounding times the code (at most 127/2048 of
                // a step), which `Q8_0` stores and the quantizer did not divide by.
                let steps = placed.columns / 256;
                let step = placed.offset + dflash_q8_step_offset(row, column / 256, steps);
                let within = (column % 256) / 32;
                let scale = f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes([
                    image.bytes[step + within * 2],
                    image.bytes[step + within * 2 + 1],
                ])));
                let error = (found - expected).abs();
                assert!(
                    error <= (0.5 + 127.0 / 2048.0) * scale + 1e-7,
                    "{name} [{source_row}, {source_column}]: resident {found}, published {expected}, step {scale}"
                );
                worst = worst.max(error / scale.max(1e-12));
            }
            eprintln!("{name}: worst error {worst:.3} of a Q8_0 step");
        }
    }
}

#[cfg(test)]
mod dflash2_real_file_tests {
    use super::*;
    use tenta_execution_artifact::dflash_q8_step_offset;

    fn resident(
        bytes: &[u8],
        offset: usize,
        columns: usize,
        row: usize,
        column: usize,
    ) -> (f32, f32) {
        let steps = columns / 256;
        let step = offset + dflash_q8_step_offset(row, column / 256, steps);
        let within = (column % 256) / 32;
        let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
            bytes[step + within * 2],
            bytes[step + within * 2 + 1],
        ]));
        let code = (bytes[step + 16 + (column % 256)] ^ 0x80) as i8;
        (scale * f32::from(code), scale)
    }

    /// **The converted DFlash 2 image against the published FP8 weights** (TF-P02-095): random
    /// weights of every kind of matrix are within half a `Q8_0` step (plus the scale's rounding)
    /// of `e4m3(code) · scale_inv`, computed here from the source reader, the context key and
    /// value are the layers' own key and value, the base kernels are laid out `[previous,
    /// current]`, and the codebooks are the published bytes.
    #[test]
    #[ignore = "converts the fetched drafter named by TENTA_DFLASH2_DIR (about 2 GB)"]
    fn the_converted_dflash2_image_applies_the_published_weights() {
        let directory = std::path::PathBuf::from(std::env::var("TENTA_DFLASH2_DIR").expect("dir"));
        let config = std::fs::read(directory.join("config.json")).expect("config.json");
        let weights = std::fs::read(directory.join("model.safetensors")).expect("weights");
        let started = std::time::Instant::now();
        let image = DFlashImage::convert_dflash2(&config, &weights, 16).expect("converted");
        eprintln!(
            "converted {} bytes ({} on the card) in {:.1} s; largest re-encode error {:e}",
            image.bytes.len(),
            image.layout.device_bytes(),
            started.elapsed().as_secs_f64(),
            image.largest_reencode_error
        );
        let source = DFlashSource::read(&weights).expect("source");
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let cases = [
            (
                "layers.0.self_attn.q_proj",
                DFlashMatrix::Query,
                0,
                4096,
                5120,
                0,
            ),
            (
                "layers.4.self_attn.k_proj",
                DFlashMatrix::ContextKey,
                4,
                1024,
                5120,
                0,
            ),
            (
                "layers.2.self_attn.v_proj",
                DFlashMatrix::Value,
                2,
                1024,
                5120,
                0,
            ),
            (
                "layers.3.mlp.gate_proj",
                DFlashMatrix::Gate,
                3,
                17_408,
                5120,
                0,
            ),
            (
                "layers.1.mlp.down_proj",
                DFlashMatrix::Down,
                1,
                5120,
                17_408,
                0,
            ),
            ("fc", DFlashMatrix::Context, 3, 5120, 25_600, 3 * 5120),
        ];
        let mut worst_relative = 0.0_f32;
        for (name, kind, index, rows, columns, column_base) in cases {
            let matrix = source
                .fp8_block_matrix(name, rows, columns)
                .expect("source");
            let placed = image.layout.placed_matrix(kind, index).expect("placed");
            for _ in 0..4096 {
                let (row, column) = (random(placed.rows), random(placed.columns));
                let expected = matrix.weight(row, column + column_base);
                let (found, step) =
                    resident(&image.bytes, placed.offset, placed.columns, row, column);
                let error = (found - expected).abs();
                assert!(
                    error <= (0.5 + 127.0 / 2048.0) * step + 1e-9,
                    "{name} [{row}, {column}]: resident {found}, published {expected}, step {step}"
                );
                assert!(error <= image.largest_reencode_error);
                worst_relative = worst_relative.max(error / step.max(1e-12));
            }
        }
        eprintln!("worst sampled error {worst_relative:.3} of a Q8_0 step");
        let kernel = source
            .bf16_tensor("layers.2.mlp_conv.base_kernel", &[2, 2, 5120])
            .expect("kernel");
        let placed = image
            .layout
            .placed_vector(DFlashVector::MlpPostConv, 2)
            .expect("placed");
        let word = |at: usize| {
            f32::from_le_bytes(
                image.bytes[placed.offset + 4 * at..placed.offset + 4 * at + 4]
                    .try_into()
                    .expect("4"),
            )
        };
        for channel in [0, 17, 5119] {
            assert_eq!(
                word(2 * channel),
                kernel[(2 + 1) * 5120 + channel],
                "previous"
            );
            assert_eq!(word(2 * channel + 1), kernel[2 * 5120 + channel], "current");
        }
        let table = image
            .layout
            .placed_table(DFlashTable::SuccessorCodebook)
            .expect("table");
        let published = source
            .bf16_matrix(
                "candidate_selector.successor_codebook",
                table.rows,
                table.columns,
            )
            .expect("codebook");
        assert_eq!(
            &image.bytes[table.offset..table.offset + table.bytes()],
            published.bytes()
        );
    }
}

#[cfg(test)]
mod qwen4_drafter_file_tests {
    use super::*;

    /// **RadixArk's Qwen4 35B-A3B drafter converts from its pinned files** (ADR-0016 amendment of 2026-12-09): read and
    /// verified through the catalogue's pins from the drafter cache, its shape is five causal layers of radius 2,047
    /// with the convolutions and the selector (`TFDFSH04`, profile version 3), and the image is its layout's length.
    #[test]
    #[ignore = "reads the pinned Qwen4 drafter linked under the test models' drafter-cache/ (790 MB)"]
    fn the_qwen4_drafter_converts_from_its_pinned_files() {
        let entry = drafter_by_id(CATALOGUE, SERVING_QWEN4_DFLASH).expect("the entry");
        let directory = tenta_test_models::path(&format!("drafter-cache/{}", entry.id));
        let image = load_pinned(entry, std::path::Path::new(directory), 8).expect("converted");
        assert_eq!(image.shape.windows, vec![Some(2047); 5]);
        assert_eq!(image.shape.target_layers, [19, 23, 27, 31, 35]);
        assert_eq!(
            image.shape.selector.map(|s| (s.rank, s.top_k)),
            Some((256, 16))
        );
        assert_eq!(image.transformation, DFLASH2_BF16_TRANSFORMATION);
        assert_eq!(image.bytes.len(), image.layout.total_bytes());
        assert_eq!(
            tenta_execution_artifact::dflash_profile_version_of(&image.shape),
            tenta_execution_artifact::DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION
        );
        eprintln!(
            "image {} bytes, {} on the card, largest re-encode error {:e}",
            image.bytes.len(),
            image.layout.device_bytes(),
            image.largest_reencode_error
        );
    }
}

#[cfg(test)]
mod muse_glimmer_drafter_file_tests {
    use super::*;
    use tenta_execution_artifact::dflash_q8_step_offset;

    /// **Meta's BF16 assistant for Muse Glimmer 1.5 30B converts from its pinned files at Muse's widths** (TF-P02-141,
    /// the exact road's drafter): read and verified through the catalogue's pins, its shape is five non-causal sliding
    /// layers of 6,656 (radius 2,047, no layer window), 32 query and 8 key heads of 128, a feed-forward of 19,968, a block
    /// of sixteen over the target's layers 1, 13, 25, 37 and 49 with the convolutions and a top-16 selector (profile
    /// version 2), its image its layout's length, and sampled weights of the context projection's five parts, a query, a
    /// key and the down projection lie within half a `Q8_0` step of their BF16 values.
    #[test]
    #[ignore = "reads the pinned Muse Glimmer assistant linked under the test models' drafters/ (5.5 GB)"]
    fn the_muse_glimmer_assistant_converts_at_its_widths() {
        let entry = drafter_by_id(
            CATALOGUE,
            tenta_speculative::drafter::SERVING_MUSE_GLIMMER_DFLASH,
        )
        .expect("the entry");
        let directory = std::path::Path::new(tenta_test_models::path(
            "drafters/meta-muse-glimmer-1.5-30b-assistant",
        ));
        let started = std::time::Instant::now();
        let image = load_pinned(entry, directory, 8).expect("converted");
        let shape = &image.shape;
        assert_eq!(
            (shape.model_dim, shape.hidden_dim, shape.layers),
            (6656, 19_968, 5)
        );
        assert_eq!((shape.heads, shape.kv_heads, shape.head_dim), (32, 8, 128));
        assert_eq!((shape.block_size, shape.mask_token), (16, 201_818));
        assert_eq!(shape.target_layers, [1, 13, 25, 37, 49]);
        assert_eq!((shape.radius, shape.conv_group), (2047, 16));
        assert!(shape.windows.is_empty());
        assert_eq!(shape.vocabulary, 202_048);
        assert_eq!(shape.selector.map(|s| (s.rank, s.top_k)), Some((256, 16)));
        assert_eq!(image.transformation, DFLASH2_BF16_TRANSFORMATION);
        assert_eq!(image.bytes.len(), image.layout.total_bytes());
        assert_eq!(
            tenta_execution_artifact::dflash_profile_version_of(shape),
            tenta_execution_artifact::DFLASH_SELECTOR_PROFILE_VERSION
        );
        eprintln!(
            "converted in {:.1} s: image {} bytes, {} on the card, largest re-encode error {:e}",
            started.elapsed().as_secs_f64(),
            image.bytes.len(),
            image.layout.device_bytes(),
            image.largest_reencode_error
        );
        let weights = std::fs::read(directory.join("model.safetensors")).expect("weights");
        let source = DFlashSource::read(&weights).expect("source");
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let d = 6656;
        // (published name, rows, columns, destination, layer, first column of the destination in the source)
        let mut cases = vec![
            (
                "layers.0.self_attn.q_proj.weight",
                4096,
                d,
                DFlashMatrix::Query,
                0,
                0,
            ),
            (
                "layers.4.self_attn.k_proj.weight",
                1024,
                d,
                DFlashMatrix::ContextKey,
                4,
                0,
            ),
            (
                "layers.2.mlp.down_proj.weight",
                d,
                19_968,
                DFlashMatrix::Down,
                2,
                0,
            ),
        ];
        cases.extend(
            (0..5).map(|part| ("fc.weight", d, 5 * d, DFlashMatrix::Context, part, part * d)),
        );
        let mut band = Vec::new();
        let mut worst = 0.0_f32;
        for (name, rows, columns, kind, index, first_column) in cases {
            let published = source.bf16_matrix(name, rows, columns).expect(name);
            let placed = image.layout.placed_matrix(kind, index).expect("placed");
            band.resize(32 * columns, 0.0);
            for _ in 0..64 {
                let first = random(rows / 32) * 32;
                published.widened_rows(first, &mut band);
                let row = first + random(32);
                let column = random(placed.columns);
                let want = band[(row - first) * columns + first_column + column];
                let steps = placed.columns / 256;
                let step = placed.offset + dflash_q8_step_offset(row, column / 256, steps);
                let within = (column % 256) / 32;
                let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
                    image.bytes[step + within * 2],
                    image.bytes[step + within * 2 + 1],
                ]));
                let code = (image.bytes[step + 16 + (column % 256)] ^ 0x80) as i8;
                let got = scale * f32::from(code);
                let error = (got - want).abs() / scale.max(f32::MIN_POSITIVE);
                assert!(
                    (got - want).abs() <= 0.5 * scale + 1e-3 * want.abs() + f32::MIN_POSITIVE,
                    "{name} ({row}, {column}): resident {got}, published {want}, step {scale}"
                );
                worst = worst.max(error);
            }
        }
        eprintln!("worst sampled error {worst:.3} of a Q8_0 step");
    }
}

#[cfg(test)]
mod dflash_load_tests {
    use super::*;

    fn small() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 256,
            hidden_dim: 256,
            block_size: 16,
            mask_token: 3,
            target_layers: vec![0, 1],
            layers: 2,
            heads: 2,
            kv_heads: 1,
            head_dim: 128,
            rope_base: 1.0e6,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 1000,
            selector: None,
            windows: Vec::new(),
        }
    }

    /// **The drafter load is one the host admits**: its snapshot, its manifest and every write
    /// pass the same admission any model load passes, before a backend sees them.
    #[test]
    fn a_drafter_load_passes_the_hosts_own_admission() {
        let shape = small();
        let layout = DFlashLayout::of(&shape).expect("layout");
        let image = DFlashImage {
            shape,
            layout: layout.clone(),
            bytes: vec![0; layout.total_bytes()],
            source_sha256: [9; 32],
            transformation: DFLASH_TRANSFORMATION,
            largest_reencode_error: 0.0,
        };
        let load = image.load(4096).expect("a load");
        load.snapshot.admit().expect("the snapshot is admitted");
        let manifest = tenta_execution_artifact::ExecutionManifest::decode(&load.manifest)
            .expect("the manifest decodes");
        assert_eq!(
            tenta_device::plugin::repr::ContentHashRepr::of(
                &manifest.content_address().expect("an address")
            )
            .expect("a repr"),
            load.hash
        );
        let chunks = load.chunks(&image.bytes).expect("chunks");
        assert_eq!(
            chunks.len(),
            1 + image.bytes.len().div_ceil(DRAFTER_UPLOAD_BYTES)
        );
        assert_eq!(
            chunks[0].component,
            tenta_execution_artifact::COMPONENT_METADATA
        );
    }

    /// **A selector drafter's load is admitted the same way** (TF-P02-095), under profile version
    /// 2, its writes covering the host tables past the card part, and its snapshot named by its own
    /// transformation, so the two exports of one target never share a snapshot.
    #[test]
    fn a_selector_drafter_load_passes_the_hosts_own_admission() {
        let shape = DFlashShape {
            block_size: 8,
            selector: Some(DFlashSelector {
                rank: 32,
                top_k: 16,
            }),
            ..small()
        };
        let layout = DFlashLayout::of(&shape).expect("layout");
        assert!(layout.device_bytes() < layout.total_bytes());
        let image = DFlashImage {
            shape,
            layout: layout.clone(),
            bytes: vec![0; layout.total_bytes()],
            source_sha256: [9; 32],
            transformation: DFLASH2_FP8_TRANSFORMATION,
            largest_reencode_error: 0.0,
        };
        let load = image.load(4096).expect("a load");
        load.snapshot.admit().expect("the snapshot is admitted");
        let manifest = tenta_execution_artifact::ExecutionManifest::decode(&load.manifest)
            .expect("the manifest decodes");
        assert_eq!(
            manifest.profile.version,
            tenta_execution_artifact::DFLASH_SELECTOR_PROFILE_VERSION
        );
        let chunks = load.chunks(&image.bytes).expect("chunks");
        let written: usize = chunks
            .iter()
            .filter(|chunk| chunk.component == tenta_execution_artifact::COMPONENT_WEIGHTS)
            .map(|chunk| chunk.bytes.len())
            .sum();
        assert_eq!(written, layout.total_bytes());
        let mirai = DFlashImage {
            transformation: DFLASH_TRANSFORMATION,
            ..image
        };
        assert_ne!(
            mirai.load(4096).expect("a load").snapshot.snapshot_hash,
            load.snapshot.snapshot_hash
        );
    }
}

#[cfg(test)]
mod plain_dflash_conversion_tests {
    use super::*;
    use tenta_execution_artifact::dflash_q8_step_offset;

    const CONFIG: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,
        "block_size":16,"dflash_config":{"mask_token_id":9,"target_layer_ids":[0,2]},
        "head_dim":128,"hidden_act":"silu","hidden_size":256,"intermediate_size":256,
        "max_position_embeddings":32768,"model_type":"qwen3","num_attention_heads":2,
        "num_hidden_layers":2,"num_key_value_heads":1,"num_target_layers":4,"rms_norm_eps":1e-05,
        "rope_scaling":null,"rope_theta":1000000,"sliding_window":null,"tie_word_embeddings":false,
        "use_sliding_window":false,"vocab_size":1000}"#;

    /// A deterministic BF16 value in about [-1, 1).
    fn value(tensor: usize, at: usize) -> u16 {
        let mixed = (tensor as u64 * 0x9e37_79b9 + at as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
        let unit = ((mixed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        (unit.to_bits() >> 16) as u16
    }

    /// The published tensors of the config above: name and shape, in file order.
    fn tensors() -> Vec<(String, Vec<usize>)> {
        let mut all = vec![
            ("fc.weight".to_owned(), vec![256, 512]),
            ("hidden_norm.weight".to_owned(), vec![256]),
            ("norm.weight".to_owned(), vec![256]),
        ];
        for layer in 0..2 {
            for (part, shape) in [
                ("input_layernorm.weight", vec![256]),
                ("post_attention_layernorm.weight", vec![256]),
                ("self_attn.q_proj.weight", vec![256, 256]),
                ("self_attn.k_proj.weight", vec![128, 256]),
                ("self_attn.v_proj.weight", vec![128, 256]),
                ("self_attn.o_proj.weight", vec![256, 256]),
                ("self_attn.q_norm.weight", vec![128]),
                ("self_attn.k_norm.weight", vec![128]),
                ("mlp.gate_proj.weight", vec![256, 256]),
                ("mlp.up_proj.weight", vec![256, 256]),
                ("mlp.down_proj.weight", vec![256, 256]),
            ] {
                all.push((format!("layers.{layer}.{part}"), shape));
            }
        }
        all
    }

    fn safetensors() -> Vec<u8> {
        let mut header = String::from("{");
        let mut data = Vec::new();
        for (index, (name, shape)) in tensors().iter().enumerate() {
            let count: usize = shape.iter().product();
            let start = data.len();
            for at in 0..count {
                data.extend_from_slice(&value(index, at).to_le_bytes());
            }
            if index > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
                data.len()
            ));
        }
        header.push('}');
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        file
    }

    fn resident(
        bytes: &[u8],
        offset: usize,
        columns: usize,
        row: usize,
        column: usize,
    ) -> (f32, f32) {
        let steps = columns / 256;
        let step = offset + dflash_q8_step_offset(row, column / 256, steps);
        let within = (column % 256) / 32;
        let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
            bytes[step + within * 2],
            bytes[step + within * 2 + 1],
        ]));
        let code = (bytes[step + 16 + (column % 256)] ^ 0x80) as i8;
        (scale * f32::from(code), scale)
    }

    /// **A drafter whose sliding layers attend causally carries each layer's window into its shape and
    /// image** (z-lab's Gemma 4 drafter's layer kinds over the small drafter above): the sliding layer a
    /// causal radius of its window less one, the full layer none, and the image converts.
    #[test]
    fn a_drafter_with_causal_sliding_layers_carries_its_windows() {
        let config = CONFIG
            .replacen(
                "\"sliding_window\":null",
                "\"sliding_window\":2048,\"layer_types\":[\"sliding_attention\",\"full_attention\"]",
                1,
            )
            .replacen("\"use_sliding_window\":false", "\"use_sliding_window\":true", 1);
        let shape = shape_of_config(config.as_bytes()).expect("shape");
        assert_eq!(shape.windows, vec![Some(2047), None]);
        let image = DFlashImage::convert_published(config.as_bytes(), &safetensors(), 1)
            .expect("converted");
        assert_eq!(image.shape.windows, shape.windows);
        assert!(
            shape_of_config(CONFIG.as_bytes())
                .expect("shape")
                .windows
                .is_empty()
        );
    }

    /// **A published DFlash drafter converts to an image with no convolution and every weight within
    /// half a `Q8_0` step of its BF16 value**, its context key and value the layer's own key and
    /// value, its vectors widened exactly, and its shape reading as a drafter without convolutions.
    #[test]
    fn a_published_dflash_drafter_converts_without_convolutions() {
        let weights = safetensors();
        let image =
            DFlashImage::convert_published(CONFIG.as_bytes(), &weights, 2).expect("converted");
        assert_eq!(image.transformation, DFLASH_BF16_TRANSFORMATION);
        assert!(!image.shape.has_convolutions());
        assert!(image.shape.selector.is_none());
        assert_eq!(
            shape_of_config(CONFIG.as_bytes()).expect("shape"),
            image.shape
        );
        assert!(
            image
                .layout
                .placed_matrix(DFlashMatrix::MixerConv, 0)
                .is_err()
        );
        let index_of = |name: &str| {
            tensors()
                .iter()
                .position(|(n, _)| n == name)
                .expect("named")
        };
        let check = |name: &str,
                     kind,
                     layer,
                     rows: usize,
                     columns: usize,
                     column_base: usize,
                     width: usize| {
            let placed = image.layout.placed_matrix(kind, layer).expect("placed");
            assert_eq!((placed.rows, placed.columns), (rows, columns), "{name}");
            for row in [0, rows / 2, rows - 1] {
                for column in [0, 1, columns / 2, columns - 1] {
                    let published = f32::from_bits(
                        u32::from(value(index_of(name), row * width + column + column_base)) << 16,
                    );
                    let (found, step) = resident(&image.bytes, placed.offset, columns, row, column);
                    assert!(
                        (found - published).abs() <= (0.5 + 127.0 / 2048.0) * step + 1e-9,
                        "{name} [{row}, {column}]: resident {found}, published {published}"
                    );
                }
            }
        };
        check(
            "layers.1.self_attn.q_proj.weight",
            DFlashMatrix::Query,
            1,
            256,
            256,
            0,
            256,
        );
        check(
            "layers.0.self_attn.k_proj.weight",
            DFlashMatrix::Key,
            0,
            128,
            256,
            0,
            256,
        );
        check(
            "layers.0.self_attn.k_proj.weight",
            DFlashMatrix::ContextKey,
            0,
            128,
            256,
            0,
            256,
        );
        check(
            "layers.1.self_attn.v_proj.weight",
            DFlashMatrix::ContextValue,
            1,
            128,
            256,
            0,
            256,
        );
        check(
            "layers.1.mlp.down_proj.weight",
            DFlashMatrix::Down,
            1,
            256,
            256,
            0,
            256,
        );
        // `fc` is cut by target layer: the second part starts at column 256 of the published matrix.
        check("fc.weight", DFlashMatrix::Context, 1, 256, 256, 256, 512);
        let norm = image
            .layout
            .placed_vector(DFlashVector::QueryNorm, 1)
            .expect("placed");
        let word = f32::from_le_bytes(
            image.bytes[norm.offset + 4 * 5..norm.offset + 4 * 5 + 4]
                .try_into()
                .expect("4"),
        );
        let published =
            f32::from_bits(u32::from(value(index_of("layers.1.self_attn.q_norm.weight"), 5)) << 16);
        assert_eq!(word, published);
        let load = image.load(4096).expect("a load");
        load.snapshot.admit().expect("the snapshot is admitted");
    }

    /// A drafter whose configuration is not the one this runtime computes is refused, not converted.
    #[test]
    fn a_published_dflash_drafter_with_another_activation_is_refused() {
        let config = CONFIG.replace("\"hidden_act\":\"silu\"", "\"hidden_act\":\"gelu\"");
        assert!(DFlashImage::convert_published(config.as_bytes(), &safetensors(), 1).is_err());
    }
}
