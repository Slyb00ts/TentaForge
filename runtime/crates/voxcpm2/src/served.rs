// =============================================================================
// File: served.rs
// Description: VoxCPM2 as a backend serves it (ADR-0071, group 51): the shape and planes its resident metadata names, the host-side folds every engine reads, the facts `get_speech_patches` answers and a prompt and a round's rows off the wire.
// Example: let model = VoxResident::of_resident(&metadata, &arena)?; let info = model.shape.speech_info(MOST_PROMPT, record_bytes)?;
// =============================================================================

//! **One reading of a served load, for every backend.** A backend's engine is its kernels and its memory; what the
//! release's planes are, which of them a layer, a VAE block or the reference encoder reads, the weight norms folded on
//! the host, the transposed convolutions' phase matrices, the rotation table, the 64-wide in-projections dequantised,
//! where each decoder context lies in a seat's record, and how group 51's words map onto a prompt and a round are the
//! model's, not a device's. They are read here once ([`VoxResident::of_resident`]); a plane is named by its offset in
//! the weights span ([`PlaneAt`], [`VoxProduct`]) and a run of `f32` values either in that span or in the host's derived
//! values ([`Floats`], [`VoxResident::derived`]), which a backend uploads beside its weights.

use std::cell::RefCell;
use std::collections::BTreeMap;

use tenta_device::plugin::repr::{SPEECH_POSITION_TEXT, SpeechPatchesInfoRepr, SpeechPrefill};
use tenta_execution_artifact::{ResidentMetadata, VoxMetadata, VoxPlaneForm, vox_planes};
use tenta_tts::TtsRefusal;
use tenta_tts::voxcpm2::MOST_PATCHES;
use tenta_tts::voxcpm2::flow::{self, EulerStep};
use tenta_tts::voxcpm2::layout::{Position, SpecialTokens, SpeechPrompt};
use tenta_tts::voxcpm2::stream_state::{self, ContextOf, DILATIONS, KERNEL, VaeShape};
use tenta_tts::voxcpm2::tables;

use crate::mlx::{channels_last_to_torch, transposed_channels_last_to_torch};
use crate::shape::{StackShape, VoxShape};
use crate::weights::{Q4Blocks, decode_q4_blocks};

fn refused(text: impl Into<String>) -> TtsRefusal {
    TtsRefusal(text.into())
}

/// **The head width every engine's attention is written for** (the Apple GPU's `vox_attend*`, AMD's `VOX` flash rows,
/// NVIDIA's VoxCPM2 attention): a model of other heads is refused at the load, by name.
pub const VOX_HEAD_WIDTH: usize = 128;

/// **The patches of a reference every engine's encoder runs at once** (`encode_reference`): a longer reference runs in
/// windows of these, each convolution's left context carried from the window before, so the encoder's buffers are the
/// load's whatever the reference's length, and the latents are the same bits at every window.
pub const REFERENCE_WINDOW_PATCHES: usize = 16;

/// **Where a plane lies in the weights span**, its form and its matrix shape (`rows × cols`; a vector is one row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneAt {
    pub offset: usize,
    pub bytes: usize,
    pub form: VoxPlaneForm,
    /// A step plane's rows interleaved by `1 << group_shift` (ADR-0016 amendment of 2026-12-18); zero otherwise.
    pub group_shift: u32,
    pub rows: usize,
    pub cols: usize,
}

/// **The `Q8_0` release's product forms**: the Q8 step and half planes. What a backend that computes no 4-bit product
/// passes to [`VoxResident::of_resident`], so the `Q4_K` and MLX int4 releases are refused at its load by tensor and type.
pub const Q8_PRODUCTS: &[VoxPlaneForm] = &[VoxPlaneForm::Q8Step, VoxPlaneForm::F16];

/// **The `Q8_0` and `Q4_K` releases' product forms**: the Q8 and `Q4_K` steps and the half planes. What a backend with
/// the `Q4_K` step product ([`crate::q4k_step`]'s definition) passes to [`VoxResident::of_resident`].
pub const Q4K_PRODUCTS: &[VoxPlaneForm] = &[
    VoxPlaneForm::Q8Step,
    VoxPlaneForm::Q4kStep,
    VoxPlaneForm::F16,
];

/// **The `Q8_0` and MLX int4 releases' product forms**: the Q8 step, half planes and affine planes (any setting: a form
/// is matched by its kind, [`VoxPlaneForm::is_kind_of`]). What a backend with the affine products passes.
///
/// # Errors
///
/// None in practice: the profile's own setting is MLX's.
pub fn affine_products() -> Result<[VoxPlaneForm; 3], TtsRefusal> {
    let setting = tenta_execution_artifact::AffineResident::new(
        tenta_execution_artifact::VOX_AFFINE_BITS,
        tenta_execution_artifact::VOX_AFFINE_GROUP,
    )
    .map_err(|error| refused(error.to_string()))?;
    Ok([
        VoxPlaneForm::Q8Step,
        VoxPlaneForm::F16,
        VoxPlaneForm::Affine(setting),
    ])
}

/// **A matrix a product reads**: a resident Q8 step plane, a `Q4_K` step plane, an affine plane or a half one, whole
/// steps of its form, several side-by-side planes of one encoding joined into one (a layer's q, k and v; its gate and
/// up).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxProduct {
    pub offset: usize,
    pub bytes: usize,
    pub form: VoxPlaneForm,
    pub group_shift: u32,
    pub rows: usize,
    pub cols: usize,
}

/// Where a run of `f32` values lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatsIn {
    /// The weights span, at the plane's own offset.
    Weights,
    /// The host's derived values ([`VoxResident::derived`]).
    Derived,
}

/// **A run of `f32` values**, by byte offset in the span `of` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Floats {
    pub of: FloatsIn,
    pub offset: usize,
    pub count: usize,
}

impl Floats {
    /// The run `count` values on from `first` values in.
    #[must_use]
    pub const fn slice(self, first: usize, count: usize) -> Self {
        Self {
            offset: self.offset + first * 4,
            count,
            ..self
        }
    }
}

/// One layer of a MiniCPM-4 stack.
#[derive(Clone, Debug)]
pub struct LayerPlanes {
    pub attn_norm: Floats,
    /// q, k and v side by side.
    pub qkv: VoxProduct,
    pub o: VoxProduct,
    pub ffn_norm: Floats,
    /// gate and up side by side.
    pub gate_up: VoxProduct,
    pub down: VoxProduct,
}

/// One stack's layers and its last norm.
#[derive(Clone, Debug)]
pub struct StackPlanes {
    pub shape: StackShape,
    pub layers: Vec<LayerPlanes>,
    pub output_norm: Floats,
}

/// A linear layer: its product and its bias.
#[derive(Clone, Copy, Debug)]
pub struct Linear {
    pub product: VoxProduct,
    pub bias: Floats,
}

/// A 64-wide in-projection, dequantised to `f32` rows on the host.
#[derive(Clone, Copy, Debug)]
pub struct SmallLinear {
    pub weight: Floats,
    pub bias: Floats,
    pub rows: usize,
    pub cols: usize,
}

/// A residual unit of the VAE: Snake, a depthwise causal convolution of [`KERNEL`] taps at `dilation`, Snake, a 1×1
/// mix, the residual added; `context` its left context's first float in a seat's record (zero in the encoder).
#[derive(Clone, Copy, Debug)]
pub struct UnitPlanes {
    pub alpha_in: Floats,
    pub dw: Floats,
    pub dw_bias: Floats,
    pub alpha_mid: Floats,
    pub mix: Floats,
    pub mix_bias: Floats,
    pub dilation: usize,
    pub context: usize,
}

/// A decoder block: the sample rate's affine, Snake, the transposed convolution as its phase matrix
/// ([`tables::up_phase_matrix`]), then [`DILATIONS`]' residual units.
#[derive(Clone, Debug)]
pub struct BlockPlanes {
    pub inputs: usize,
    pub outputs: usize,
    pub stride: usize,
    pub scale: Floats,
    pub shift: Floats,
    pub alpha: Floats,
    pub up: Floats,
    pub up_bias: Floats,
    pub up_context: usize,
    pub units: Vec<UnitPlanes>,
}

/// **The VAE decoder**, which turns a patch's latents into samples.
#[derive(Clone, Debug)]
pub struct VaePlanes {
    pub first: Floats,
    pub first_bias: Floats,
    pub first_context: usize,
    pub widen: Floats,
    pub widen_bias: Floats,
    pub blocks: Vec<BlockPlanes>,
    pub last_alpha: Floats,
    pub last: Floats,
    pub last_bias: f32,
    pub last_context: usize,
    pub last_channels: usize,
}

/// A strided causal convolution of the VAE encoder, run as gathered rows: its weight `outputs × row`, a row's taps
/// input-major and zero past `inputs · kernel` (`row` padded to whole 32-wide steps).
#[derive(Clone, Copy, Debug)]
pub struct Conv {
    pub weight: Floats,
    pub bias: Floats,
    pub inputs: usize,
    pub outputs: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub row: usize,
}

/// An encoder block: residual units, Snake, a strided convolution doubling the channels.
#[derive(Clone, Debug)]
pub struct DownPlanes {
    pub channels: usize,
    pub units: Vec<UnitPlanes>,
    pub alpha: Floats,
    pub down: Conv,
}

/// **The VAE encoder**, which makes a reference recording's latents.
#[derive(Clone, Debug)]
pub struct ReferencePlanes {
    pub first: Conv,
    pub blocks: Vec<DownPlanes>,
    pub mu: Conv,
}

/// **Every plane an engine reads.**
#[derive(Clone, Debug)]
pub struct VoxPlanes {
    /// The text embedding, the LM's width, one row a vocabulary word.
    pub embed: VoxProduct,
    pub base: StackPlanes,
    pub residual: StackPlanes,
    pub encoder: StackPlanes,
    pub dit: StackPlanes,
    /// `max_length` positions of `head_dim / 2` cosines then as many sines ([`tables::rope_table`]).
    pub rope: Floats,
    pub enc_in: SmallLinear,
    pub cls: Floats,
    pub enc_to_lm: Linear,
    pub lm_to_dit: Linear,
    pub res_to_dit: Linear,
    pub fusion: Linear,
    pub fsq_in: Linear,
    pub fsq_out: Linear,
    pub stop_proj: Linear,
    pub stop_head: VoxProduct,
    pub dit_in: SmallLinear,
    pub dit_cond: SmallLinear,
    pub dit_out: Linear,
    pub time: [Linear; 2],
    pub dt: [Linear; 2],
    pub vae: VaePlanes,
    pub reference: ReferencePlanes,
}

/// **The bytes of a load's weights span**, read by the host for its folds: an engine whose weights are not in host
/// memory reads the few planes asked back from its device.
pub trait WeightBytes {
    /// The `bytes` bytes at `offset` of the weights span.
    ///
    /// # Errors
    ///
    /// A range past the span, or the device's read refused.
    fn read(&self, offset: usize, bytes: usize) -> Result<Vec<u8>, TtsRefusal>;
}

/// **A weights span in host memory.**
#[derive(Clone, Copy, Debug)]
pub struct HostWeights<'a>(pub &'a [u8]);

impl WeightBytes for HostWeights<'_> {
    fn read(&self, offset: usize, bytes: usize) -> Result<Vec<u8>, TtsRefusal> {
        offset
            .checked_add(bytes)
            .and_then(|end| self.0.get(offset..end))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| {
                refused(format!(
                    "{bytes} bytes at {offset} lie past the weights span"
                ))
            })
    }
}

/// **A weights span of zeros**: the load's layout without the model's values ([`VoxResident::of_resident`] over it
/// answers the shape, the planes, the derived values' length and the record a load of the real span answers), for a
/// price asked from the metadata before any weight is read (a backend's `plan_working_set_bytes`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ZeroWeights;

impl WeightBytes for ZeroWeights {
    fn read(&self, _offset: usize, bytes: usize) -> Result<Vec<u8>, TtsRefusal> {
        Ok(vec![0; bytes])
    }
}

/// **Little-endian `f32` words** as values (a trailing part of a word is dropped).
#[must_use]
pub fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// The planes by name and the span's bytes, for the host-side folds, the product forms the backend computes, and the
/// host's derived values as they are made.
struct Lookup<'a> {
    planes: &'a BTreeMap<String, PlaneAt>,
    weights: &'a dyn WeightBytes,
    products: &'a [VoxPlaneForm],
    derived: RefCell<Derived>,
}

/// **How a convolution's weight lies** in PyTorch's layout (`first × rest` values): a convolution's `outputs × inputs ×
/// kernel` or a transposed one's `inputs × outputs × kernel`, each of `kernel` taps.
#[derive(Clone, Copy, Debug)]
enum ConvLayout {
    Conv { kernel: usize },
    Transposed { kernel: usize },
}

impl Lookup<'_> {
    fn at(&self, name: &str) -> Result<PlaneAt, TtsRefusal> {
        self.planes
            .get(name)
            .copied()
            .ok_or_else(|| refused(format!("the arena holds no `{name}`")))
    }

    fn push(&self, values: &[f32]) -> Floats {
        self.derived.borrow_mut().push(values)
    }

    fn product(&self, name: &str) -> Result<VoxProduct, TtsRefusal> {
        let at = self.at(name)?;
        let step = match at.form {
            VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep | VoxPlaneForm::F16 => 256,
            VoxPlaneForm::Affine(_) => tenta_execution_artifact::AFFINE_STEP_COLUMNS,
            _ => return Err(refused(format!("`{name}` is no resident product plane"))),
        };
        if !self
            .products
            .iter()
            .any(|computed| computed.is_kind_of(at.form))
        {
            return Err(refused(format!(
                "`{name}` is {}, which this backend computes no product of",
                at.form.type_name()
            )));
        }
        if !at.cols.is_multiple_of(step) {
            return Err(refused(format!("`{name}` is not whole {step}-wide steps")));
        }
        Ok(VoxProduct {
            offset: at.offset,
            bytes: at.bytes,
            form: at.form,
            group_shift: at.group_shift,
            rows: at.rows,
            cols: at.cols,
        })
    }

    fn bytes(&self, at: &PlaneAt) -> Result<Vec<u8>, TtsRefusal> {
        self.weights.read(at.offset, at.bytes)
    }

    /// `count` values of the plane `name`: an `f32` plane where it lies, a half one widened into the derived values.
    fn floats(&self, name: &str, count: usize) -> Result<Floats, TtsRefusal> {
        let at = self.at(name)?;
        match at.form {
            VoxPlaneForm::F32 if at.bytes == count * 4 => Ok(Floats {
                of: FloatsIn::Weights,
                offset: at.offset,
                count,
            }),
            VoxPlaneForm::F16 if at.bytes == count * 2 => {
                Ok(self.push(&self.host_floats(name, count)?))
            }
            _ => Err(refused(format!(
                "`{name}` is {:?} of {} bytes, not {count} f32 or half values",
                at.form, at.bytes
            ))),
        }
    }

    /// `count` values of the plane `name` on the host: an `f32` plane's, a half one's widened (exactly) where its role is
    /// one an MLX release stores in half ([`widens_from_half`]); any other half plane, a convolution's weight above all,
    /// is refused by name, as a backend prices it as stored.
    fn host_floats(&self, name: &str, count: usize) -> Result<Vec<f32>, TtsRefusal> {
        let at = self.at(name)?;
        match at.form {
            VoxPlaneForm::F32 if at.bytes == count * 4 => Ok(floats_of(&self.bytes(&at)?)),
            VoxPlaneForm::F16 if !widens_from_half(name) => Err(refused(format!(
                "`{name}` is a half plane: only a norm, a bias, an affine matrix's scales and biases and the class \
                 token are widened from half"
            ))),
            VoxPlaneForm::F16 if at.bytes == count * 2 => Ok(self
                .bytes(&at)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|half| tenta_quant::fp16_to_f32(u16::from_le_bytes(*half)))
                .collect()),
            _ => Err(refused(format!(
                "`{name}` is {:?} of {} bytes, not {count} f32 or half values",
                at.form, at.bytes
            ))),
        }
    }

    /// A `Q8_0`, `Q4_0`, MLX affine code words' or `f32` plane as `f32` rows, held to its declared shape first: its bytes
    /// alone would admit a `2048 × 32` plane for a `1024 × 64` one, read with two declared rows joined into one. An
    /// affine plane's declared columns are its code words, the profile's one setting's ([`tenta_execution_artifact::VOX_AFFINE_BITS`]
    /// a value).
    fn dequantised(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, TtsRefusal> {
        let at = self.at(name)?;
        let declared_cols = match at.form {
            VoxPlaneForm::AffineCodes => {
                at.cols * 32 == cols * tenta_execution_artifact::VOX_AFFINE_BITS as usize
            }
            _ => at.cols == cols,
        };
        if at.rows != rows || !declared_cols {
            return Err(refused(format!(
                "`{name}` is declared {} x {} ({:?}), not {rows} x {cols}",
                at.rows, at.cols, at.form
            )));
        }
        match at.form {
            VoxPlaneForm::AffineCodes => self.affine_rows(name, &at, rows, cols),
            VoxPlaneForm::F32 if at.bytes == rows * cols * 4 => Ok(floats_of(&self.bytes(&at)?)),
            VoxPlaneForm::Q8_0 if at.bytes == rows * cols / 32 * 34 => {
                let bytes = self.bytes(&at)?;
                let mut values = Vec::with_capacity(rows * cols);
                for block in bytes.as_chunks::<34>().0 {
                    let [low, high, codes @ ..] = block;
                    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([*low, *high]));
                    values.extend(codes.iter().map(|code| scale * f32::from(*code as i8)));
                }
                Ok(values)
            }
            VoxPlaneForm::Q4_0 if cols.is_multiple_of(32) && at.bytes == rows * cols / 32 * 18 => {
                let mut values = vec![0.0; rows * cols];
                decode_q4_blocks(Q4Blocks::Q4_0, &self.bytes(&at)?, &mut values)?;
                Ok(values)
            }
            _ => Err(refused(format!(
                "`{name}` is {:?} of {} bytes, not {rows} x {cols}",
                at.form, at.bytes
            ))),
        }
    }

    /// **An MLX affine matrix kept as its code words** (`name`, `rows × cols`), its `.scales` and `.biases` planes beside
    /// it: its values MLX's ([`crate::weights::affine_values`]).
    fn affine_rows(
        &self,
        name: &str,
        at: &PlaneAt,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, TtsRefusal> {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let groups = self.at(&format!("{stem}.scales"))?.cols;
        if at.rows != rows {
            return Err(refused(format!(
                "`{name}` has {} rows, not {rows}",
                at.rows
            )));
        }
        let scales = self.host_floats(&format!("{stem}.scales"), rows * groups)?;
        let biases = self.host_floats(&format!("{stem}.biases"), rows * groups)?;
        crate::weights::affine_values(name, &self.bytes(at)?, (rows, cols), &scales, &biases)
    }

    /// **A convolution's weight in PyTorch's layout** (`first × rest` values, `layout` naming which): a weight-normed
    /// one's (`{stem}.weight_g`, `.weight_v`, the GGUF's) folded, or a release's folded weight (`{stem}.weight`,
    /// channels-last as MLX stores it) turned back ([`crate::mlx`]).
    fn folded(
        &self,
        stem: &str,
        first: usize,
        rest: usize,
        layout: ConvLayout,
    ) -> Result<Vec<f32>, TtsRefusal> {
        let gain_name = format!("{stem}.weight_g");
        if self.planes.contains_key(&gain_name) {
            let gain = self.host_floats(&gain_name, first)?;
            let mut direction = self.host_floats(&format!("{stem}.weight_v"), first * rest)?;
            tables::fold_weight_norm(&gain, &mut direction, rest);
            return Ok(direction);
        }
        let stored = self.host_floats(&format!("{stem}.weight"), first * rest)?;
        match layout {
            ConvLayout::Conv { kernel } => {
                channels_last_to_torch(&stored, (first, kernel, rest / kernel))
            }
            ConvLayout::Transposed { kernel } => {
                transposed_channels_last_to_torch(&stored, (rest / kernel, kernel, first))
            }
        }
    }
}

/// The host's own `f32` planes, appended as they are made, each on a 16-byte boundary.
#[derive(Default)]
struct Derived {
    values: Vec<f32>,
}

impl Derived {
    fn push(&mut self, values: &[f32]) -> Floats {
        let at = self.values.len().next_multiple_of(4);
        self.values.resize(at, 0.0);
        self.values.extend_from_slice(values);
        Floats {
            of: FloatsIn::Derived,
            offset: at * 4,
            count: values.len(),
        }
    }
}

/// **Whether a half plane `name` is widened to `f32`**: the roles an MLX release stores in half (a norm's weight, a
/// bias, an affine matrix's `.scales` and `.biases`, the encoder's class token). A VAE convolution's weight is not one of
/// them: in half it stays refused, as it was before the release (ADR-0071 amendment of 2026-12-18).
fn widens_from_half(name: &str) -> bool {
    name.ends_with("norm.weight")
        || name.ends_with(".bias")
        || name.ends_with(".scales")
        || name.ends_with(".biases")
        || name == "locenc.cls_token"
}

fn stack_planes(look: &Lookup<'_>, shape: &StackShape) -> Result<StackPlanes, TtsRefusal> {
    let mut layers = Vec::with_capacity(shape.layers);
    for layer in 0..shape.layers {
        let name = |part: &str| format!("{}.blk.{layer}.{part}.weight", shape.stem);
        // the fused products read side-by-side planes of one encoding and width, each its own rows: the fused epilogues
        // split the joined rows at the shape's widths, so a gate of 6,112 rows beside an up of 6,176 (the same sum) would
        // read 32 up rows as gate rows
        let joined = |parts: &[(&str, usize)], what: &str| -> Result<VoxProduct, TtsRefusal> {
            let parts = parts
                .iter()
                .map(|&(part, rows)| {
                    let plane = look.product(&name(part))?;
                    if plane.rows != rows {
                        return Err(refused(format!(
                            "`{}` has {} rows, not {rows}",
                            name(part),
                            plane.rows
                        )));
                    }
                    Ok(plane)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let first = *parts.first().ok_or_else(|| refused("no planes"))?;
            let mut end = first.offset;
            for part in &parts {
                if part.offset != end
                    || part.form != first.form
                    || part.group_shift != first.group_shift
                    || part.cols != first.cols
                    || !part.rows.is_multiple_of(part.form.row_padding())
                {
                    return Err(refused(format!(
                        "{} layer {layer}'s {what} planes are not side by side in one encoding",
                        shape.stem
                    )));
                }
                end += part.bytes;
            }
            Ok(VoxProduct {
                bytes: end - first.offset,
                rows: parts.iter().map(|p| p.rows).sum(),
                ..first
            })
        };
        let qkv = joined(
            &[
                ("attn_q", shape.q_width()),
                ("attn_k", shape.kv_width()),
                ("attn_v", shape.kv_width()),
            ],
            "q, k, v",
        )?;
        let gate_up = joined(
            &[("ffn_gate", shape.ffn), ("ffn_up", shape.ffn)],
            "gate, up",
        )?;
        if qkv.rows != shape.q_width() + 2 * shape.kv_width()
            || gate_up.rows != 2 * shape.ffn
            || qkv.cols != shape.width
            || gate_up.cols != shape.width
        {
            return Err(refused(format!(
                "{} layer {layer}'s planes disagree with its shape",
                shape.stem
            )));
        }
        layers.push(LayerPlanes {
            attn_norm: look.floats(&name("attn_norm"), shape.width)?,
            qkv,
            o: shaped(
                look.product(&name("attn_output"))?,
                &name("attn_output"),
                shape.width,
                shape.q_width(),
            )?,
            ffn_norm: look.floats(&name("ffn_norm"), shape.width)?,
            gate_up,
            down: shaped(
                look.product(&name("ffn_down"))?,
                &name("ffn_down"),
                shape.width,
                shape.ffn,
            )?,
        });
    }
    Ok(StackPlanes {
        shape: shape.clone(),
        layers,
        output_norm: look.floats(&format!("{}.output_norm.weight", shape.stem), shape.width)?,
    })
}

fn linear(look: &Lookup<'_>, stem: &str, rows: usize, cols: usize) -> Result<Linear, TtsRefusal> {
    let product = shaped(look.product(&format!("{stem}.weight"))?, stem, rows, cols)?;
    Ok(Linear {
        product,
        bias: look.floats(&format!("{stem}.bias"), rows)?,
    })
}

/// **A product held to the rows it writes and the width it reads** (`rows × cols`): the width is its producer's output
/// width, so a plane narrower or wider than the activation before it is refused by name rather than read at another
/// stride, where a batch's rows would cross.
fn shaped(
    product: VoxProduct,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<VoxProduct, TtsRefusal> {
    if product.rows != rows || product.cols != cols {
        return Err(refused(format!(
            "`{name}` is {} x {}, not {rows} x {cols}",
            product.rows, product.cols
        )));
    }
    Ok(product)
}

fn small_linear(
    look: &Lookup<'_>,
    stem: &str,
    rows: usize,
    cols: usize,
) -> Result<SmallLinear, TtsRefusal> {
    Ok(SmallLinear {
        weight: look.push(&look.dequantised(&format!("{stem}.weight"), rows, cols)?),
        bias: look.floats(&format!("{stem}.bias"), rows)?,
        rows,
        cols,
    })
}

/// **Where each decoder context lies in a seat's record** (floats from its base), in the decoder's order: past the
/// base LM's last row, the residual LM's last row and the last patch.
fn context_offsets(shape: &VoxShape) -> (BTreeMap<ContextOf, usize>, usize) {
    let mut at = shape.base_lm.width + shape.residual_lm.width + shape.patch_values();
    let mut offsets = BTreeMap::new();
    for context in stream_state::decoder_contexts(&shape.vae) {
        offsets.insert(context.of, at);
        at += context.floats();
    }
    (offsets, at)
}

fn vae_planes(
    look: &Lookup<'_>,
    shape: &VoxShape,
    offsets: &BTreeMap<ContextOf, usize>,
) -> Result<VaePlanes, TtsRefusal> {
    let context = |of: ContextOf| -> Result<usize, TtsRefusal> {
        offsets
            .get(&of)
            .copied()
            .ok_or_else(|| refused(format!("no context {of:?}")))
    };
    let vae = &shape.vae;
    let latent = vae.latent_dim;
    let width = vae.decoder_dim;
    let bucket = shape.sr_bucket();
    let buckets = shape.sr_boundaries.len() + 1;
    let first = look.push(&look.folded(
        "vae.dec.layer.0",
        latent,
        KERNEL,
        ConvLayout::Conv { kernel: KERNEL },
    )?);
    let widen = look.push(&look.folded(
        "vae.dec.layer.1",
        width,
        latent,
        ConvLayout::Conv { kernel: 1 },
    )?);
    let mut blocks = Vec::new();
    let mut inputs = width;
    for (index, stride) in vae.decoder_rates.iter().copied().enumerate() {
        let layer = index + 2;
        let outputs = inputs / 2;
        let stem = format!("vae.dec.layer.{layer}.block");
        let slice = |part: &str| -> Result<Floats, TtsRefusal> {
            let table =
                look.floats(&format!("vae.dec.sr_cond.{layer}.{part}"), buckets * inputs)?;
            Ok(table.slice(bucket * inputs, inputs))
        };
        let weight = look.folded(
            &format!("{stem}.1"),
            inputs,
            outputs * 2 * stride,
            ConvLayout::Transposed { kernel: 2 * stride },
        )?;
        let up = look.push(&tables::up_phase_matrix(&weight, inputs, outputs, stride));
        let mut units = Vec::new();
        for (unit, dilation) in DILATIONS.iter().copied().enumerate() {
            let u = format!("{stem}.{}", unit + 2);
            units.push(UnitPlanes {
                alpha_in: look.floats(&format!("{u}.0.alpha"), outputs)?,
                dw: look.push(&look.folded(
                    &format!("{u}.1"),
                    outputs,
                    KERNEL,
                    ConvLayout::Conv { kernel: KERNEL },
                )?),
                dw_bias: look.floats(&format!("{u}.1.bias"), outputs)?,
                alpha_mid: look.floats(&format!("{u}.2.alpha"), outputs)?,
                mix: look.push(&look.folded(
                    &format!("{u}.3"),
                    outputs,
                    outputs,
                    ConvLayout::Conv { kernel: 1 },
                )?),
                mix_bias: look.floats(&format!("{u}.3.bias"), outputs)?,
                dilation,
                context: context(ContextOf::Residual { block: index, unit })?,
            });
        }
        blocks.push(BlockPlanes {
            inputs,
            outputs,
            stride,
            scale: slice("scale_embed")?,
            shift: slice("bias_embed")?,
            alpha: look.floats(&format!("{stem}.0.alpha"), inputs)?,
            up,
            up_bias: look.floats(&format!("{stem}.1.bias"), outputs)?,
            up_context: context(ContextOf::Upsample { block: index })?,
            units,
        });
        inputs = outputs;
    }
    let last_layer = vae.decoder_rates.len() + 2;
    let last_bias = look.host_floats(&format!("vae.dec.layer.{}.bias", last_layer + 1), 1)?;
    Ok(VaePlanes {
        first,
        first_bias: look.floats("vae.dec.layer.0.bias", latent)?,
        first_context: context(ContextOf::First)?,
        widen,
        widen_bias: look.floats("vae.dec.layer.1.bias", width)?,
        blocks,
        last_alpha: look.floats(&format!("vae.dec.layer.{last_layer}.alpha"), inputs)?,
        last: look.push(&look.folded(
            &format!("vae.dec.layer.{}", last_layer + 1),
            1,
            inputs * KERNEL,
            ConvLayout::Conv { kernel: KERNEL },
        )?),
        last_bias: last_bias.first().copied().unwrap_or(0.0),
        last_context: context(ContextOf::Last)?,
        last_channels: inputs,
    })
}

/// A dense causal convolution `{stem}` (weight-normed, PyTorch's `outputs × inputs × kernel`), its rows padded with
/// zeros to whole 32-wide steps.
fn conv(
    look: &Lookup<'_>,
    stem: &str,
    (outputs, inputs, kernel): (usize, usize, usize),
    (stride, pad): (usize, usize),
) -> Result<Conv, TtsRefusal> {
    let taps = inputs * kernel;
    let row = taps.next_multiple_of(32);
    let folded = look.folded(stem, outputs, taps, ConvLayout::Conv { kernel })?;
    let mut padded = vec![0.0; outputs * row];
    for (to, from) in padded.chunks_exact_mut(row).zip(folded.chunks_exact(taps)) {
        if let Some(to) = to.get_mut(..taps) {
            to.copy_from_slice(from);
        }
    }
    Ok(Conv {
        weight: look.push(&padded),
        bias: look.floats(&format!("{stem}.bias"), outputs)?,
        inputs,
        outputs,
        kernel,
        stride,
        pad,
        row,
    })
}

fn reference_planes(look: &Lookup<'_>, shape: &VoxShape) -> Result<ReferencePlanes, TtsRefusal> {
    let mut channels = shape.vae_encoder_dim;
    let first = conv(
        look,
        "vae.enc.conv0",
        (channels, 1, KERNEL),
        (1, KERNEL - 1),
    )?;
    let mut blocks = Vec::new();
    for (index, stride) in shape.vae_encoder_rates.iter().copied().enumerate() {
        let stem = format!("vae.enc.blk.{index}");
        let mut units = Vec::new();
        for (unit, dilation) in DILATIONS.iter().copied().enumerate() {
            let u = format!("{stem}.res.{unit}");
            units.push(UnitPlanes {
                alpha_in: look.floats(&format!("{u}.0.alpha"), channels)?,
                dw: look.push(&look.folded(
                    &format!("{u}.1"),
                    channels,
                    KERNEL,
                    ConvLayout::Conv { kernel: KERNEL },
                )?),
                dw_bias: look.floats(&format!("{u}.1.bias"), channels)?,
                alpha_mid: look.floats(&format!("{u}.2.alpha"), channels)?,
                mix: look.push(&look.folded(
                    &format!("{u}.3"),
                    channels,
                    channels,
                    ConvLayout::Conv { kernel: 1 },
                )?),
                mix_bias: look.floats(&format!("{u}.3.bias"), channels)?,
                dilation,
                context: 0,
            });
        }
        blocks.push(DownPlanes {
            channels,
            units,
            alpha: look.floats(&format!("{stem}.sub.3.alpha"), channels)?,
            down: conv(
                look,
                &format!("{stem}.sub.4"),
                (2 * channels, channels, 2 * stride),
                (stride, stride),
            )?,
        });
        channels *= 2;
    }
    let mu = conv(
        look,
        "vae.enc.fc_mu",
        (shape.vae.latent_dim, channels, 3),
        (1, 2),
    )?;
    Ok(ReferencePlanes { first, blocks, mu })
}

/// **Every plane by name** that VoxCPM2 `metadata` places, its offset in the weights span.
///
/// # Errors
///
/// A figure past this host.
pub fn planes_by_name(
    metadata: &ResidentMetadata,
) -> Result<BTreeMap<String, PlaneAt>, TtsRefusal> {
    let host = |value: u64| usize::try_from(value).map_err(|_| refused("a plane past this host"));
    vox_planes(metadata)
        .map(|plane| {
            Ok((
                plane.name.to_owned(),
                PlaneAt {
                    offset: host(plane.offset)?,
                    bytes: host(plane.bytes)?,
                    form: plane.form,
                    group_shift: plane.group_shift,
                    rows: host(plane.rows)?,
                    cols: host(plane.cols)?,
                },
            ))
        })
        .collect()
}

/// **A seat's request as the wire states it** (`prefill_speech`): its prompt and its flow.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxRequest {
    pub prompt: SpeechPrompt,
    /// The flow's Euler steps, every patch alike.
    pub walk: Vec<EulerStep>,
    pub cfg: f32,
    pub min_patches: u32,
    pub max_patches: u32,
}

impl VoxRequest {
    /// The request `prefill` names.
    #[must_use]
    pub fn of_wire(prefill: &SpeechPrefill) -> Self {
        Self {
            prompt: SpeechPrompt {
                positions: prefill
                    .positions
                    .iter()
                    .map(|position| {
                        if position.kind == SPEECH_POSITION_TEXT {
                            Position::Text(position.value)
                        } else {
                            Position::Audio(position.value)
                        }
                    })
                    .collect(),
                latents: prefill.latents.clone(),
            },
            walk: prefill
                .flow
                .iter()
                .map(|step| EulerStep {
                    t: step.t,
                    dt: step.dt,
                    guided: step.guided != 0,
                })
                .collect(),
            cfg: prefill.cfg,
            min_patches: prefill.min_patches,
            max_patches: prefill.max_patches,
        }
    }
}

/// **A row's noise frame-major** (`latent` values a frame, `frames` frames), as the wire's `(channel, frame)` order
/// holds it; `None` for noise of another size.
#[must_use]
pub fn frame_major(noise: &[f32], latent: usize, frames: usize) -> Option<Vec<f32>> {
    if noise.len() != latent * frames || latent == 0 {
        return None;
    }
    (0..latent * frames)
        .map(|e| noise.get((e % latent) * frames + e / latent).copied())
        .collect()
}

/// **VoxCPM2 as a load serves it**: its shape, its planes and the host's derived values, and where a seat's record
/// lies.
#[derive(Clone, Debug)]
pub struct VoxResident {
    pub shape: VoxShape,
    pub planes: VoxPlanes,
    /// The derived `f32` values [`FloatsIn::Derived`] names: folded weights, phase matrices, the rotation table, the
    /// dequantised in-projections and the time rows' delta (zeros, which the engine fills from its own MLP).
    pub derived: Vec<f32>,
    /// `delta_time_mlp(sin(0))`'s place in [`Self::derived`], which every time row adds.
    pub time_delta: Floats,
    /// The floats of a seat's record: the two LMs' last rows, the last patch and the decoder's contexts.
    pub record_floats: usize,
    /// Each decoder context's first float in a seat's record.
    pub contexts: BTreeMap<ContextOf, usize>,
}

impl VoxResident {
    /// **The model `metadata` describes** over its weights span `weights` (offsets from its start), for a backend whose
    /// products read the forms `products` ([`Q8_PRODUCTS`] for one with no 4-bit product).
    ///
    /// # Errors
    ///
    /// Metadata of another profile, a plane absent or of another shape, a product plane (the embedding's included) whose
    /// form is not in `products`, named by tensor and type, two LMs whose keys are not one row of a seat's blocks, a
    /// stack whose heads are not [`VOX_HEAD_WIDTH`] wide, or a text embedding that is not a step of the LM's width with
    /// a row a vocabulary word.
    pub fn of_resident(
        metadata: &ResidentMetadata,
        weights: &dyn WeightBytes,
        products: &[VoxPlaneForm],
    ) -> Result<Self, TtsRefusal> {
        let vox = metadata
            .vox
            .as_ref()
            .ok_or_else(|| refused("a VoxCPM2 load carries no VoxCPM2 block"))?;
        let shape = VoxShape::of_metadata(vox)?;
        let planes = planes_by_name(metadata)?;
        Self::of_planes(shape, &planes, weights, products)
    }

    /// The model of `shape` over `planes`, read from `weights`, for a backend whose products read the forms `products`.
    ///
    /// # Errors
    ///
    /// As [`Self::of_resident`].
    pub fn of_planes(
        shape: VoxShape,
        planes: &BTreeMap<String, PlaneAt>,
        weights: &dyn WeightBytes,
        products: &[VoxPlaneForm],
    ) -> Result<Self, TtsRefusal> {
        if shape.base_lm.kv_width() != shape.residual_lm.kv_width()
            || shape.base_lm.head_dim != shape.residual_lm.head_dim
        {
            return Err(refused(
                "two LMs whose keys are not one row of the seat's blocks",
            ));
        }
        for stack in [
            &shape.base_lm,
            &shape.residual_lm,
            &shape.encoder,
            &shape.dit,
        ] {
            if stack.head_dim != VOX_HEAD_WIDTH {
                return Err(refused(format!(
                    "`{}` has heads {} wide: every engine's attention is written for {VOX_HEAD_WIDTH}",
                    stack.stem, stack.head_dim
                )));
            }
        }
        let look = Lookup {
            planes,
            weights,
            products,
            derived: RefCell::default(),
        };
        let rope = look.push(&tables::rope_table(
            shape.max_length,
            shape.rope_theta,
            &shape.rope_short_factors,
        ));
        let lm = shape.base_lm.width;
        let local = shape.dit.width;
        let enc = shape.encoder.width;
        let (contexts, record_floats) = context_offsets(&shape);
        let vae = vae_planes(&look, &shape, &contexts)?;
        let time_delta = look.push(&vec![0.0; local]);
        let reference = reference_planes(&look, &shape)?;
        let embed = look.product("tslm.token_embd.weight")?;
        if !matches!(
            embed.form,
            VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep | VoxPlaneForm::F16
        ) || embed.cols != lm
            || embed.rows < shape.vocab
        {
            return Err(refused(format!(
                "the text embedding is {:?} {} x {}: an engine reads a step or half rows, {} x {lm}",
                embed.form, embed.rows, embed.cols, shape.vocab
            )));
        }
        let planes = VoxPlanes {
            embed,
            base: stack_planes(&look, &shape.base_lm)?,
            residual: stack_planes(&look, &shape.residual_lm)?,
            encoder: stack_planes(&look, &shape.encoder)?,
            dit: stack_planes(&look, &shape.dit)?,
            rope,
            enc_in: small_linear(&look, "locenc.in_proj", enc, shape.latent_width)?,
            cls: look.floats("locenc.cls_token", enc)?,
            enc_to_lm: linear(&look, "proj.enc_to_lm", lm, enc)?,
            lm_to_dit: linear(&look, "proj.lm_to_dit", local, lm)?,
            res_to_dit: linear(&look, "proj.res_to_dit", local, shape.residual_lm.width)?,
            fusion: linear(&look, "proj.fusion", lm, 2 * lm)?,
            fsq_in: linear(&look, "fsq.in_proj", shape.fsq_latent, lm)?,
            fsq_out: linear(&look, "fsq.out_proj", lm, shape.fsq_latent)?,
            stop_proj: linear(&look, "stop.proj", lm, lm)?,
            stop_head: shaped(look.product("stop.head.weight")?, "stop.head", 2, lm)?,
            dit_in: small_linear(&look, "locdit.in_proj", local, shape.latent_width)?,
            dit_cond: small_linear(&look, "locdit.cond_proj", local, shape.latent_width)?,
            dit_out: linear(&look, "locdit.out_proj", shape.latent_width, local)?,
            time: [
                linear(&look, "locdit.time_mlp.0", local, local)?,
                linear(&look, "locdit.time_mlp.1", local, local)?,
            ],
            dt: [
                linear(&look, "locdit.dt_mlp.0", local, local)?,
                linear(&look, "locdit.dt_mlp.1", local, local)?,
            ],
            vae,
            reference,
        };
        Ok(Self {
            shape,
            planes,
            derived: look.derived.into_inner().values,
            time_delta,
            record_floats,
            contexts,
        })
    }

    /// The residual LM's last row in a seat's record.
    #[must_use]
    pub const fn record_residual_row(&self) -> usize {
        self.shape.base_lm.width
    }

    /// The last patch in a seat's record.
    #[must_use]
    pub const fn record_previous_patch(&self) -> usize {
        self.shape.base_lm.width + self.shape.residual_lm.width
    }
}

impl VoxShape {
    /// **What the model is** (`get_speech_patches`): its rates, its patch, its bounds, its defaults, its markers
    /// and `stream_state_bytes`, the bytes of a seat's record as the engine holds it; the model's window as
    /// `max_positions`, one prompt call at most `most_prompt` positions (the engine's own bound, ABI 88's
    /// `max_prompt_positions`) and a request at most [`MOST_PATCHES`] patches.
    ///
    /// # Errors
    ///
    /// A figure past its word, or an answer out of the group's bounds.
    pub fn speech_info(
        &self,
        most_prompt: usize,
        stream_state_bytes: u64,
    ) -> Result<SpeechPatchesInfoRepr, TtsRefusal> {
        let shape = self;
        let narrow =
            |value: usize| u32::try_from(value).map_err(|_| refused("a figure past 32 bits"));
        let positions = shape.max_length;
        let prompt_positions = positions.min(most_prompt);
        let patches = u32::try_from(positions.saturating_sub(1))
            .unwrap_or(u32::MAX)
            .min(MOST_PATCHES);
        let info = SpeechPatchesInfoRepr {
            struct_size: std::mem::size_of::<SpeechPatchesInfoRepr>(),
            out_sample_rate: shape.out_rate,
            patch_samples: narrow(shape.patch_samples())?,
            patch_frames: narrow(shape.patch_frames)?,
            latent_width: narrow(shape.latent_width)?,
            reference_sample_rate: shape.reference_rate,
            reference_patch_samples: narrow(shape.reference_patch_samples())?,
            max_patches: patches,
            max_positions: narrow(positions)?,
            max_steps: flow::MAX_STEPS,
            default_steps: flow::DEFAULT_STEPS,
            default_cfg: shape.inference_cfg,
            default_min_patches: flow::DEFAULT_MIN_PATCHES,
            text_vocab: narrow(shape.vocab)?,
            audio_start: shape.special.audio_start,
            audio_end: shape.audio_end,
            ref_start: shape.special.ref_start,
            ref_end: shape.special.ref_end,
            max_prompt_positions: narrow(prompt_positions)?,
            stream_state_bytes,
        };
        info.admit()
            .map_err(|_| refused("the model's speech facts are out of bounds"))?;
        Ok(info)
    }

    /// **The shape a load's VoxCPM2 block states** (the inverse of [`VoxShape::metadata_block`]).
    ///
    /// # Errors
    ///
    /// A block the profile does not admit, or a figure past this host.
    pub fn of_metadata(vox: &VoxMetadata) -> Result<Self, TtsRefusal> {
        vox.admit()
            .map_err(|error| refused(format!("the VoxCPM2 block is refused: {error}")))?;
        let count =
            |value: u32| usize::try_from(value).map_err(|_| refused("a figure past this host"));
        let counts = |values: &[u32]| -> Result<Vec<usize>, TtsRefusal> {
            values.iter().map(|&value| count(value)).collect()
        };
        let stack = |stem: &'static str,
                     block: &tenta_execution_artifact::VoxStackMetadata|
         -> Result<StackShape, TtsRefusal> {
            Ok(StackShape {
                stem,
                layers: count(block.layers)?,
                width: count(block.width)?,
                heads: count(block.heads)?,
                kv_heads: count(block.kv_heads)?,
                head_dim: count(block.head_dim)?,
                ffn: count(block.ffn)?,
                eps: f32::from_bits(block.eps_bits),
                rope: block.rope,
            })
        };
        Ok(Self {
            base_lm: stack("tslm", &vox.base_lm)?,
            residual_lm: stack("ralm", &vox.residual_lm)?,
            encoder: stack("locenc", &vox.encoder)?,
            dit: stack("locdit", &vox.dit)?,
            vocab: count(vox.vocab)?,
            patch_frames: count(vox.patch_frames)?,
            latent_width: count(vox.latent_width)?,
            fsq_latent: count(vox.fsq_latent)?,
            fsq_scale: f32::from_bits(vox.fsq_scale_bits),
            max_length: count(vox.max_length)?,
            vae: VaeShape {
                latent_dim: count(vox.vae_latent_dim)?,
                decoder_dim: count(vox.vae_decoder_dim)?,
                decoder_rates: counts(&vox.vae_decoder_rates)?,
                depthwise: vox.vae_depthwise,
            },
            vae_encoder_dim: count(vox.vae_encoder_dim)?,
            vae_encoder_rates: counts(&vox.vae_encoder_rates)?,
            reference_rate: vox.reference_rate,
            out_rate: vox.out_rate,
            sr_boundaries: vox.sr_boundaries.clone(),
            special: SpecialTokens {
                audio_start: vox.audio_start,
                ref_start: vox.ref_start,
                ref_end: vox.ref_end,
            },
            audio_end: vox.audio_end,
            inference_cfg: f32::from_bits(vox.inference_cfg_bits),
            rope_theta: f32::from_bits(vox.rope_theta_bits),
            rope_short_factors: vox
                .rope_short_factors
                .iter()
                .map(|bits| f32::from_bits(*bits))
                .collect(),
        })
    }
}

#[cfg(test)]
#[path = "served_tests.rs"]
mod tests;
