// =============================================================================
// File: asr_tower.rs
// Description: The Qwen3-ASR audio tower on an NVIDIA card (ADR-0016 amendment of 2026-11-05): three 3x3 stride-2 convolutions per 100-frame chunk, the `conv_out` product and the position table, 24 pre-LayerNorm layers attending inside blocks of 104 rows, `ln_post` and the two-product projector, leaving one row of the decoder's width per audio position in half precision.
// Example: let tower = NvidiaAsrTower::from_tensors(&card, &audio, &mut source, 3000)?; let rows = tower.encode(&mel, 3000)?;
// =============================================================================

//! **The graph** (`evidence/TF-P02-104/qwen3-asr-nvidia-design-note-20261105.md` section 5). A window of `F`
//! frames is `ceil(F / 100)` chunks, the last one completed with zeros (the deviation of the amendment). Each
//! chunk goes through `conv2d1..3` (kernel 3, stride 2, padding 1, exact GELU) as products over im2col rows,
//! the activations kept half precision and position-major; `conv_out` takes a time step's 7,680 values
//! (channel-major, frequency-minor), the per-chunk sinusoid table is added, and the first
//! `rows_for_frames(F)` rows (the valid ones, contiguous because only the last chunk is short) go through the
//! layers. Attention is bidirectional inside blocks of 104 consecutive rows, one flash launch a block. Every
//! product accumulates in `f32` in the f16 matrix unit's fixed order, so a row's bits are a function of its
//! window alone.

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::{
    asr_kernels, elementwise, encoder_attention::NO_RADIUS, encoder_flash, f16_gemm,
    whisper_kernels,
};
use crate::engine::held::{self, HeldKind};
use crate::engine::{EngineError, e, f, fail, load_kernel};
use crate::kernel::Target;
use crate::vision::{Norm, ProductMat, VisionMatrix, VisionTensors, f32_bytes, make_mat};
use crate::whisper::{HEAD_DIM as HEAD, Products, Weights, launch_product};
use tenta_execution_artifact::AsrMetadata;

type R<T> = Result<T, EngineError>;

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    product: Function,
    wide: Option<(Function, f16_gemm::F16WideTiling)>,
    matvec: [Function; 3],
    layer_norm: Function,
    layer_norm_half: Function,
    to_half: Function,
    flash: Function,
    im2col_mel: Function,
    im2col_conv: Function,
    gather: Function,
    add_table: Function,
    _residual: Function,
}

struct Layer {
    ln1: Norm,
    qkv: ProductMat,
    out: ProductMat,
    ln2: Norm,
    up: ProductMat,
    down: ProductMat,
}

struct Scratch {
    mel: DeviceBuffer,
    col: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    x: DeviceBuffer,
    input_half: DeviceBuffer,
    qkv: DeviceBuffer,
    ff: DeviceBuffer,
    normed: DeviceBuffer,
    out: DeviceBuffer,
}

/// **The tower of one model on one card.**
pub struct NvidiaAsrTower {
    stream: Stream,
    audio: AsrMetadata,
    kernels: Kernels,
    convs: [ProductMat; 3],
    conv_out: ProductMat,
    positions: DeviceBuffer,
    layers: Vec<Layer>,
    ln_post: Norm,
    proj1: ProductMat,
    proj2: ProductMat,
    scratch: Scratch,
    max_frames: usize,
    /// What the build's weights and step buffers take on the card ([`Self::held_on_card_bytes`]).
    weights_held: u64,
    steps_held: u64,
    /// The reservations the small weights and the small step buffers lie in: kept while the tower lives, and
    /// dropped after every buffer above that is a range of them.
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    /// The weights and the step buffers as accounts of the card's ledger (ADR-0069 step 2a), given back with the
    /// tower.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let value = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, m) => {
            let shift = m.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((m << shift) & 0x3ff) << 13)
        }
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(value)
}

fn norm(card: &Arc<Card>, source: &mut dyn VisionTensors, prefix: &str, width: usize) -> R<Norm> {
    let (gain, bias) = (
        source.vector(&format!("{prefix}.weight"))?,
        source.vector(&format!("{prefix}.bias"))?,
    );
    if gain.len() != width || bias.len() != width {
        return Err(EngineError(format!("{prefix}: not {width} values")));
    }
    Ok(Norm {
        gain: held::upload_weight(card, &f32_bytes(&gain))?,
        bias: held::upload_weight(card, &f32_bytes(&bias))?,
    })
}

/// A matrix `name` (`rows` by `columns`) with its bias (zeros when `bias` is `None`), as a product's weights.
fn product_weights(
    card: &Arc<Card>,
    source: &mut dyn VisionTensors,
    name: &str,
    bias: Option<&str>,
    rows: usize,
    columns: usize,
    padded_columns: usize,
) -> R<ProductMat> {
    let weight = source.matrix(name)?;
    if weight.rows != rows || weight.columns != columns {
        return Err(EngineError(format!(
            "{name}: {} by {}, not {rows} by {columns}",
            weight.rows, weight.columns
        )));
    }
    let bias = match bias {
        Some(bias) => source.vector(bias)?,
        None => vec![0.0; rows],
    };
    make_mat(card, name, &weight, &bias, rows, padded_columns)
}

impl NvidiaAsrTower {
    /// **Loads the tower** for windows of up to `max_frames` frames from `source`'s tensors (the profile's `a.` names).
    ///
    /// # Errors
    /// A geometry the kernels do not compute, a tensor that is missing or not the shape, a weight half precision cannot
    /// hold, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub fn from_tensors(
        card: &Arc<Card>,
        audio: &AsrMetadata,
        source: &mut dyn VisionTensors,
        max_frames: usize,
    ) -> R<Self> {
        // every buffer the build allocates is counted at what its allocation takes (the memory contract's C6): the
        // weights, and as step buffers the window's scratch
        let weights_held = held::Held::open(card, HeldKind::Weights);
        let steps_held = held::Held::open(card, HeldKind::Steps);
        audio
            .admit()
            .map_err(|error| EngineError(error.to_string()))?;
        let (d, heads) = (audio.tower_state as usize, audio.tower_heads as usize);
        let (ffn, c) = (
            audio.tower_feed_forward as usize,
            audio.conv_channels as usize,
        );
        let projection = audio.projection as usize;
        if d / heads != HEAD
            || !d.is_multiple_of(32)
            || !ffn.is_multiple_of(32)
            || !c.is_multiple_of(16)
            || audio.frequency_bins() != 16
            || audio.rows_per_chunk() != 13
            || audio.chunk_frames != 100
            || max_frames == 0
            || max_frames > audio.max_window_frames as usize
        {
            return Err(EngineError(
                "an audio tower geometry the NVIDIA kernels do not compute".into(),
            ));
        }
        let t: Target = crate::engine::target_of(card)?;
        let mut keep = Vec::new();
        let kernels = Kernels {
            product: {
                let (stages, blocks) =
                    f16_gemm::f16_gemm_stages_for(card.info().compute_capability);
                load_kernel(
                    card,
                    e(f16_gemm::f16_gemm_variant(t, stages, blocks))?,
                    &mut keep,
                )?
            },
            wide: match f16_gemm::f16_gemm_wide_for(card.info().compute_capability) {
                Some(tiling) => Some((
                    load_kernel(card, e(f16_gemm::f16_gemm_wide(t, tiling))?, &mut keep)?,
                    tiling,
                )),
                None => None,
            },
            matvec: [
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 1))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 2))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 4))?, &mut keep)?,
            ],
            layer_norm: load_kernel(
                card,
                e(whisper_kernels::layer_norm_f32(t, false))?,
                &mut keep,
            )?,
            layer_norm_half: load_kernel(
                card,
                e(whisper_kernels::layer_norm_f32(t, true))?,
                &mut keep,
            )?,
            to_half: load_kernel(card, e(encoder_flash::f32_to_f16_rows(t))?, &mut keep)?,
            flash: load_kernel(
                card,
                e(encoder_flash::encoder_flash_attention_f16_half_out(
                    t,
                    HEAD as u32,
                ))?,
                &mut keep,
            )?,
            im2col_mel: load_kernel(card, e(asr_kernels::asr_im2col_mel_f16(t))?, &mut keep)?,
            im2col_conv: load_kernel(card, e(asr_kernels::asr_im2col_conv_f16(t))?, &mut keep)?,
            gather: load_kernel(card, e(asr_kernels::asr_conv_out_gather_f16(t))?, &mut keep)?,
            add_table: load_kernel(card, e(asr_kernels::asr_add_table_rows_f32(t))?, &mut keep)?,
            _residual: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            _modules: keep,
        };
        let convs = [
            product_weights(
                card,
                source,
                "a.conv1.weight",
                Some("a.conv1.bias"),
                c,
                9,
                32,
            )?,
            product_weights(
                card,
                source,
                "a.conv2.weight",
                Some("a.conv2.bias"),
                c,
                9 * c,
                9 * c,
            )?,
            product_weights(
                card,
                source,
                "a.conv3.weight",
                Some("a.conv3.bias"),
                c,
                9 * c,
                9 * c,
            )?,
        ];
        let conv_out_width = audio.conv_out_width() as usize;
        let conv_out = product_weights(
            card,
            source,
            "a.conv_out.weight",
            None,
            d,
            conv_out_width,
            conv_out_width,
        )?;
        let rows_per_chunk = audio.rows_per_chunk() as usize;
        let table = source.matrix("a.position_embd.weight")?;
        if table.rows != rows_per_chunk || table.columns != d {
            return Err(EngineError(
                "a.position_embd.weight is not one chunk's rows by the width".into(),
            ));
        }
        let positions = held::upload_weight(card, &f32_bytes(&table.values))?;
        let mut layers = Vec::with_capacity(audio.tower_layers as usize);
        for l in 0..audio.tower_layers {
            let p = format!("a.blk.{l}");
            let mut stacked = VisionMatrix {
                rows: 3 * d,
                columns: d,
                values: Vec::with_capacity(3 * d * d),
            };
            let mut stacked_bias = Vec::with_capacity(3 * d);
            for part in ["q", "k", "v"] {
                let m = source.matrix(&format!("{p}.attn_{part}.weight"))?;
                if m.rows != d || m.columns != d {
                    return Err(EngineError(format!(
                        "{p}.attn_{part}.weight is not {d} by {d}"
                    )));
                }
                stacked.values.extend_from_slice(&m.values);
                stacked_bias.extend(source.vector(&format!("{p}.attn_{part}.bias"))?);
            }
            layers.push(Layer {
                ln1: norm(card, source, &format!("{p}.ln1"), d)?,
                qkv: make_mat(
                    card,
                    &format!("{p}.attn_qkv"),
                    &stacked,
                    &stacked_bias,
                    3 * d,
                    d,
                )?,
                out: product_weights(
                    card,
                    source,
                    &format!("{p}.attn_out.weight"),
                    Some(&format!("{p}.attn_out.bias")),
                    d,
                    d,
                    d,
                )?,
                ln2: norm(card, source, &format!("{p}.ln2"), d)?,
                up: product_weights(
                    card,
                    source,
                    &format!("{p}.ffn_up.weight"),
                    Some(&format!("{p}.ffn_up.bias")),
                    ffn,
                    d,
                    d,
                )?,
                down: product_weights(
                    card,
                    source,
                    &format!("{p}.ffn_down.weight"),
                    Some(&format!("{p}.ffn_down.bias")),
                    d,
                    ffn,
                    ffn,
                )?,
            });
        }
        let ln_post = norm(card, source, "a.ln_post", d)?;
        let proj1 = product_weights(
            card,
            source,
            "a.proj1.weight",
            Some("a.proj1.bias"),
            d,
            d,
            d,
        )?;
        let proj2 = product_weights(
            card,
            source,
            "a.proj2.weight",
            Some("a.proj2.bias"),
            projection,
            d,
            d,
        )?;
        let chunks = max_frames.div_ceil(audio.chunk_frames as usize);
        let conv_rows = [chunks * 64 * 50, chunks * 32 * 25, chunks * 16 * 13];
        let col_elements = (conv_rows[0] * 32)
            .max(conv_rows[1] * 9 * c)
            .max(conv_rows[2] * 9 * c);
        let crows = chunks * rows_per_chunk;
        let scratch = Scratch {
            mel: held::step_zeros(card, audio.mel_bins as usize * max_frames * 4)?,
            col: held::step_zeros(card, col_elements * 2)?,
            a: held::step_zeros(card, conv_rows[0] * c * 2)?,
            b: held::step_zeros(card, (conv_rows[1] * c).max(crows * conv_out_width) * 2)?,
            x: held::step_zeros(card, crows * d * 4)?,
            input_half: held::step_zeros(card, crows * d * 2)?,
            qkv: held::step_zeros(card, 3 * crows * d * 2)?,
            ff: held::step_zeros(card, crows * ffn * 2)?,
            normed: held::step_zeros(card, crows * d * 4)?,
            out: held::step_zeros(card, crows * projection * 2)?,
        };
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        Ok(Self {
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            audio: audio.clone(),
            kernels,
            convs,
            conv_out,
            positions,
            layers,
            ln_post,
            proj1,
            proj2,
            scratch,
            max_frames,
            weights_held,
            steps_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
        })
    }

    /// **The bytes the tower's weights and its step buffers hold on the card**, as the build counted them
    /// (`engine::held`): what its `Weights` and `Fixed` accounts of the card's ledger hold.
    #[must_use]
    pub const fn held_on_card_bytes(&self) -> (u64, u64) {
        (self.weights_held, self.steps_held)
    }

    /// The most rows one window leaves.
    #[must_use]
    pub fn max_rows(&self) -> usize {
        self.audio.rows_for_frames(self.max_frames as u32) as usize
    }

    fn product(
        &self,
        x: &DeviceBuffer,
        w: &ProductMat,
        out: Arg<'_>,
        rows: u32,
        flags: u32,
        segments: (u32, u32),
    ) -> R<()> {
        launch_product(
            &Products {
                product: &self.kernels.product,
                wide: self.kernels.wide.as_ref(),
                matvec: &self.kernels.matvec,
            },
            &self.stream,
            &Weights {
                w: &w.w,
                bias: Some(&w.bias),
                k: w.k,
                n: w.n,
            },
            x,
            out,
            rows,
            flags,
            segments,
        )
    }

    fn elementwise(&self, kernel: &Function, args: &[Arg<'_>], count: u32) -> R<()> {
        let c = elementwise::launch_config(count).ok_or("elementwise launch")?;
        kernel.launch(c.grid, c.block, 0, args, Some(&self.stream))?;
        Ok(())
    }

    fn layer_norm(
        &self,
        kernel: &Function,
        x: &DeviceBuffer,
        n: &Norm,
        y: &DeviceBuffer,
        rows: u32,
    ) -> R<()> {
        let c = whisper_kernels::layer_norm_launch_config(rows).ok_or("layer norm launch")?;
        kernel.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(x),
                Arg::Ptr(&n.gain),
                Arg::Ptr(&n.bias),
                Arg::Ptr(y),
                Arg::U32(self.audio.tower_state),
                f(f32::from_bits(self.audio.epsilon_bits)),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    fn read_half(&self, buffer: &DeviceBuffer, count: usize) -> R<Vec<f32>> {
        self.stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0u8; count * 2];
        buffer.read(&mut bytes).map_err(fail)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    fn read_f32(&self, buffer: &DeviceBuffer, count: usize) -> R<Vec<f32>> {
        self.stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0u8; count * 4];
        buffer.read(&mut bytes).map_err(fail)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// **Runs one window** (`mel`: `mel_bins` rows of `frames` log-mel values, bin-major) and answers the rows left in
    /// [`Self::output`]. With `stages`, every stage's activation is read back into it, named as the reference's modules
    /// (`conv2d1`..`conv2d3` after their GELU, `conv_out` with the position table added (the reference adds it in place), `layerNN`, `ln_post`, `proj1` after its
    /// GELU, `proj2`); the stages are diagnostics and change no bit.
    ///
    /// # Errors
    /// A window of another shape than the tower's, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub fn encode(
        &self,
        mel: &[f32],
        frames: usize,
        mut stages: Option<&mut Vec<(String, Vec<f32>)>>,
    ) -> R<usize> {
        let audio = &self.audio;
        let bins = audio.mel_bins as usize;
        if frames == 0 || frames > self.max_frames || mel.len() != bins * frames {
            return Err(EngineError(
                "a window of another shape than the tower's".into(),
            ));
        }
        let (d, c) = (audio.tower_state as usize, audio.conv_channels as usize);
        let chunk = audio.chunk_frames as usize;
        let chunks = frames.div_ceil(chunk);
        let rows = audio.rows_for_frames(frames as u32) as usize;
        let per_chunk = audio.rows_per_chunk() as usize;
        let s = &self.scratch;
        s.mel.write(&f32_bytes(mel)).map_err(fail)?;
        let u = |n: usize| u32::try_from(n).map_err(fail);
        let launch = |kernel: &Function, args: &[Arg<'_>], total: usize| -> R<()> {
            self.elementwise(kernel, args, u(total)?)
        };
        let capture = stages.is_some();
        let mut note = |name: &str, values: Vec<f32>| {
            if let Some(stages) = stages.as_deref_mut() {
                stages.push((name.to_owned(), values));
            }
        };

        // conv1: the mel's frames as rows of nine taps (padded to 32), 64 x 50 positions a chunk
        let rows1 = chunks * 64 * 50;
        launch(
            &self.kernels.im2col_mel,
            &[
                Arg::Ptr(&s.mel),
                Arg::Ptr(&s.col),
                Arg::U32(u(bins)?),
                Arg::U32(u(frames)?),
                Arg::U32(u(frames)?),
                Arg::U32(u(chunk)?),
                Arg::U32(64),
                Arg::U32(50),
                Arg::U32(32),
                Arg::U32(u(rows1 * 32)?),
            ],
            rows1 * 32,
        )?;
        let flags = f16_gemm::FLAG_GELU | f16_gemm::FLAG_HALF_OUT;
        self.product(
            &s.col,
            &self.convs[0],
            Arg::Ptr(&s.a),
            u(rows1)?,
            flags,
            (u(c)?, 0),
        )?;
        if capture {
            note("conv2d1", self.read_half(&s.a, rows1 * c)?);
        }
        // conv2 and conv3 over the half activation
        let mut input = (&s.a, 64_usize, 50_usize);
        let mut output = &s.b;
        for (index, (h_out, w_out)) in [(32_usize, 25_usize), (16, 13)].into_iter().enumerate() {
            let rows_out = chunks * h_out * w_out;
            launch(
                &self.kernels.im2col_conv,
                &[
                    Arg::Ptr(input.0),
                    Arg::Ptr(&s.col),
                    Arg::U32(u(c)?),
                    Arg::U32(u(input.1)?),
                    Arg::U32(u(input.2)?),
                    Arg::U32(u(h_out)?),
                    Arg::U32(u(w_out)?),
                    Arg::U32(u(rows_out * 9 * c)?),
                ],
                rows_out * 9 * c,
            )?;
            self.product(
                &s.col,
                &self.convs[index + 1],
                Arg::Ptr(output),
                u(rows_out)?,
                flags,
                (u(c)?, 0),
            )?;
            if capture {
                note(
                    if index == 0 { "conv2d2" } else { "conv2d3" },
                    self.read_half(output, rows_out * c)?,
                );
            }
            input = (output, h_out, w_out);
            output = if index == 0 { &s.a } else { &s.b };
        }
        // `input` is the last convolution's output (in `a`); the gather lays its rows out in `b`
        let crows = chunks * per_chunk;
        let width = c * audio.frequency_bins() as usize;
        launch(
            &self.kernels.gather,
            &[
                Arg::Ptr(input.0),
                Arg::Ptr(&s.b),
                Arg::U32(u(c)?),
                Arg::U32(audio.frequency_bins()),
                Arg::U32(u(per_chunk)?),
                Arg::U32(u(crows * width)?),
            ],
            crows * width,
        )?;
        self.product(
            &s.b,
            &self.conv_out,
            Arg::Ptr(&s.x),
            u(crows)?,
            0,
            (u(d)?, 0),
        )?;
        launch(
            &self.kernels.add_table,
            &[
                Arg::Ptr(&s.x),
                Arg::Ptr(&self.positions),
                Arg::U32(u(d)?),
                Arg::U32(u(per_chunk)?),
                Arg::U32(u(crows * d)?),
            ],
            crows * d,
        )?;
        if capture {
            note("conv_out", self.read_f32(&s.x, crows * d)?);
        }

        // the layers, over the valid rows, attending inside blocks of `window_chunks` chunks' rows
        let block_rows = per_chunk * audio.window_chunks as usize;
        let heads = audio.tower_heads;
        let plane = rows * d * 2;
        for (index, layer) in self.layers.iter().enumerate() {
            self.layer_norm(
                &self.kernels.layer_norm_half,
                &s.x,
                &layer.ln1,
                &s.input_half,
                u(rows)?,
            )?;
            self.product(
                &s.input_half,
                &layer.qkv,
                Arg::Ptr(&s.qkv),
                u(rows)?,
                f16_gemm::FLAG_HALF_OUT,
                (u(d)?, u(rows * d)?),
            )?;
            for first in (0..rows).step_by(block_rows) {
                let len = block_rows.min(rows - first);
                let at = first * d * 2;
                let queries = s.qkv.view(at, len * d * 2).map_err(fail)?;
                let keys = s.qkv.view(plane + at, len * d * 2).map_err(fail)?;
                let values = s.qkv.view(2 * plane + at, len * d * 2).map_err(fail)?;
                let attended = s.input_half.view(at, len * d * 2).map_err(fail)?;
                let g = encoder_flash::flash_launch_config(u(len)?, heads).ok_or("flash launch")?;
                self.kernels.flash.launch(
                    g.grid,
                    g.block,
                    0,
                    &[
                        Arg::View(&queries),
                        Arg::View(&keys),
                        Arg::View(&values),
                        Arg::View(&attended),
                        Arg::U32(u(len)?),
                        Arg::U32(heads),
                        Arg::U32(heads),
                        Arg::U32(0),
                        Arg::U32(NO_RADIUS),
                        f(1.0 / (HEAD as f32).sqrt()),
                        Arg::U32(0),
                    ],
                    Some(&self.stream),
                )?;
            }
            self.product(
                &s.input_half,
                &layer.out,
                Arg::Ptr(&s.x),
                u(rows)?,
                f16_gemm::FLAG_ACCUMULATE,
                (u(d)?, 0),
            )?;
            self.layer_norm(
                &self.kernels.layer_norm_half,
                &s.x,
                &layer.ln2,
                &s.input_half,
                u(rows)?,
            )?;
            self.product(
                &s.input_half,
                &layer.up,
                Arg::Ptr(&s.ff),
                u(rows)?,
                f16_gemm::FLAG_GELU | f16_gemm::FLAG_HALF_OUT,
                (layer.up.n, 0),
            )?;
            self.product(
                &s.ff,
                &layer.down,
                Arg::Ptr(&s.x),
                u(rows)?,
                f16_gemm::FLAG_ACCUMULATE,
                (u(d)?, 0),
            )?;
            if capture {
                note(&format!("layer{index:02}"), self.read_f32(&s.x, rows * d)?);
            }
        }
        self.layer_norm(
            &self.kernels.layer_norm,
            &s.x,
            &self.ln_post,
            &s.normed,
            u(rows)?,
        )?;
        if capture {
            note("ln_post", self.read_f32(&s.normed, rows * d)?);
        }
        let cvt = encoder_flash::convert_launch_config(u(rows * d)?).ok_or("convert launch")?;
        self.kernels.to_half.launch(
            cvt.grid,
            cvt.block,
            0,
            &[
                Arg::Ptr(&s.normed),
                Arg::Ptr(&s.input_half),
                Arg::U32(u(rows * d)?),
            ],
            Some(&self.stream),
        )?;
        self.product(
            &s.input_half,
            &self.proj1,
            Arg::Ptr(&s.ff),
            u(rows)?,
            f16_gemm::FLAG_GELU | f16_gemm::FLAG_HALF_OUT,
            (u(d)?, 0),
        )?;
        if capture {
            note("proj1", self.read_half(&s.ff, rows * d)?);
        }
        self.product(
            &s.ff,
            &self.proj2,
            Arg::Ptr(&s.out),
            u(rows)?,
            f16_gemm::FLAG_HALF_OUT,
            (audio.projection, 0),
        )?;
        self.stream.synchronize().map_err(fail)?;
        if capture {
            note(
                "proj2",
                self.read_half(&s.out, rows * audio.projection as usize)?,
            );
        }
        Ok(rows)
    }

    /// The rows the last window left, half-precision bits, `projection` values each.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn read_output(&self, rows: usize) -> R<Vec<u16>> {
        self.stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0u8; rows * self.audio.projection as usize * 2];
        self.scratch.out.read(&mut bytes).map_err(fail)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }
}
