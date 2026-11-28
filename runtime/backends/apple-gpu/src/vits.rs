// =============================================================================
// File: vits.rs
// Description: A Piper VITS voice on Metal (TF-P02-082): the text encoder, the stochastic duration predictor, the coupling flow and the HiFi-GAN vocoder, f32 end to end, in two command buffers around the one host step (durations to frames).
// Example: let mut voice = VitsVoice::new(&device, &weights)?; let audio = voice.synthesize(&device, &ids, [0.667, 1.0, 0.8], 7)?;
// =============================================================================

//! **One set of buffers, two command buffers.** The voice's weights live in one buffer each; a request
//! records its dispatches into a list (each scratch tensor is a slot of the request's set), allocates
//! the scratch, and encodes the list into one command buffer. The frame count is known only after the
//! duration predictor: phase one ends there (text encoder and duration predictor, the log durations
//! read back), the host turns durations into the frame index, and phase two (prior sample, flow,
//! vocoder) runs.
//!
//! **Numerics.** Activations and weights are `f32`; a sum is a thread's sequential loop over the
//! input channels and taps; softmax and layer norm are the exact ones; `erf` is a Chebyshev fit
//! (1.2e-7). The reference (`tenta_reference::vits`) is the same arithmetic on the CPU.

use std::collections::BTreeMap;

use tenta_tts::plan::{frame_tokens, widths};
use tenta_tts::weights::PiperWeights;

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::model_load::{VOICE_MAX_IDS, VoiceFacts};

const SOURCE: &str = include_str!("vits.metal");

const HIDDEN: usize = 192;
const HEADS: usize = 2;
const KEY_CHANNELS: usize = HIDDEN / HEADS;
const WINDOW: usize = 4;
const ENCODER_LAYERS: usize = 6;
/// Positions one attention threadgroup holds scores for.
const MAX_TOKENS: usize = 1_024;

fn invalid(reason: impl Into<String>) -> MetalError {
    MetalError::InvalidShape {
        kernel: "vits",
        reason: reason.into(),
    }
}

#[derive(Clone, Copy)]
enum Kernel {
    Conv,
    ConvTranspose,
    LayerNorm,
    Unary,
    Binary,
    Embed,
    Gate,
    Flip,
    Attention,
    Spline,
    Expand,
}

struct Pipelines {
    by_kernel: Vec<MetalPipeline>,
}

impl Pipelines {
    fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(SOURCE)?;
        let names = [
            "vt_conv1d",
            "vt_conv_t1d",
            "vt_layer_norm",
            "vt_unary",
            "vt_binary",
            "vt_embed",
            "vt_gate",
            "vt_flip",
            "vt_attention",
            "vt_spline",
            "vt_expand",
        ];
        let by_kernel = names
            .iter()
            .map(|name| device.pipeline(&library, name))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { by_kernel })
    }

    const fn index(kernel: Kernel) -> usize {
        kernel as usize
    }

    fn get(&self, kernel: Kernel) -> Result<&MetalPipeline, MetalError> {
        self.by_kernel
            .get(Self::index(kernel))
            .ok_or_else(|| invalid("a kernel that was not compiled"))
    }
}

/// A float range of one buffer of the request's set.
#[derive(Clone, Copy, Debug)]
struct Buf {
    slot: usize,
    offset: usize,
    floats: usize,
}

impl Buf {
    const fn rows(self, from: usize, count: usize, cols: usize) -> Self {
        Self {
            slot: self.slot,
            offset: self.offset + from * cols,
            floats: count * cols,
        }
    }
}

/// A `[rows][cols]` tensor.
#[derive(Clone, Copy, Debug)]
struct Mat {
    buf: Buf,
    rows: usize,
    cols: usize,
}

struct Op {
    kernel: Kernel,
    reads: Vec<Buf>,
    write: Buf,
    words: [u32; 8],
    groups: [usize; 3],
    threads: [usize; 3],
}

/// What a phase records: scratch sizes (floats), uploads and the dispatches.
struct Recorder {
    base: usize,
    sizes: Vec<usize>,
    uploads: Vec<(usize, Vec<u8>)>,
    ops: Vec<Op>,
}

fn narrow(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} is too large for a kernel word")))
}

impl Recorder {
    fn new(base: usize) -> Self {
        Self {
            base,
            sizes: Vec::new(),
            uploads: Vec::new(),
            ops: Vec::new(),
        }
    }

    fn alloc(&mut self, floats: usize) -> Buf {
        self.sizes.push(floats.max(1));
        Buf {
            slot: self.base + self.sizes.len() - 1,
            offset: 0,
            floats,
        }
    }

    fn mat(&mut self, rows: usize, cols: usize) -> Mat {
        Mat {
            buf: self.alloc(rows * cols),
            rows,
            cols,
        }
    }

    fn upload_floats(&mut self, data: &[f32]) -> Buf {
        let buf = self.alloc(data.len());
        self.uploads.push((
            buf.slot,
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        buf
    }

    fn upload_words(&mut self, data: &[u32]) -> Buf {
        let buf = self.alloc(data.len());
        self.uploads.push((
            buf.slot,
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        buf
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        kernel: Kernel,
        reads: &[Buf],
        write: Buf,
        words: &[u32],
        groups: [usize; 3],
        threads: [usize; 3],
    ) {
        let mut block = [0_u32; 8];
        for (slot, word) in block.iter_mut().zip(words) {
            *slot = *word;
        }
        self.ops.push(Op {
            kernel,
            reads: reads.to_vec(),
            write,
            words: block,
            groups,
            threads,
        });
    }
}

/// A conv's resident weights.
struct ConvSlots {
    weight: usize,
    bias: usize,
    has_bias: bool,
    dims: [usize; 3],
    dilation: usize,
    pad: usize,
    stride: usize,
    groups: usize,
}

/// A Piper voice resident on the device.
pub(crate) struct VitsVoice {
    pipelines: Pipelines,
    weights: Vec<MetalBuffer>,
    convs: BTreeMap<String, ConvSlots>,
    tensors: BTreeMap<String, usize>,
    /// The duration flow's per-row constants: subtract `.0`, multiply by `.1`.
    affine: [(f32, f32); 2],
    /// How many buffers of a request's set are the voice's own.
    weight_count: usize,
    /// The float count of each of the voice's buffers (the set is lent out while a request runs).
    weight_floats: Vec<usize>,
}

fn upload(device: &MetalDevice, data: &[f32]) -> Result<MetalBuffer, MetalError> {
    // a voice's parameters are model data wherever they live
    let mut buffer =
        device.allocate_as(crate::device::HeldAs::Weights, (data.len() * 4).max(16))?;
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    buffer.write(&bytes)?;
    Ok(buffer)
}

/// The gamma, beta, embeddings and affine constants a request reads by name.
fn is_named_tensor(name: &str) -> bool {
    name == "sid"
        || name.contains("emb_rel_")
        || name.ends_with(".gamma")
        || name.ends_with(".beta")
}

impl VitsVoice {
    pub(crate) fn new(device: &MetalDevice, weights: &PiperWeights) -> Result<Self, MetalError> {
        let pipelines = Pipelines::compile(device)?;
        let mut buffers = Vec::new();
        let mut convs = BTreeMap::new();
        for (scope, conv) in &weights.convs {
            let weight = buffers.len();
            buffers.push(upload(device, &conv.weight)?);
            let (bias, has_bias) = match &conv.bias {
                Some(values) => {
                    buffers.push(upload(device, values)?);
                    (buffers.len() - 1, true)
                }
                None => (weight, false),
            };
            convs.insert(
                scope.clone(),
                ConvSlots {
                    weight,
                    bias,
                    has_bias,
                    dims: conv.dims,
                    dilation: conv.dilation,
                    pad: conv.pad,
                    stride: conv.stride,
                    groups: conv.groups,
                },
            );
        }
        let mut tensors = BTreeMap::new();
        for (name, values) in weights.tensors.iter().filter(|(n, _)| is_named_tensor(n)) {
            tensors.insert(name.clone(), buffers.len());
            buffers.push(upload(device, values)?);
        }
        let (m, inverse) = (
            weights
                .tensor("dp.flows.0.m")
                .map_err(|e| invalid(e.to_string()))?,
            weights
                .tensor("/dp/flows.0/Exp_output_0")
                .map_err(|e| invalid(e.to_string()))?,
        );
        let constant = |values: &[f32], row: usize| values.get(row).copied().unwrap_or(0.0);
        let affine = [
            (constant(m, 0), constant(inverse, 0)),
            (constant(m, 1), constant(inverse, 1)),
        ];
        let weight_count = buffers.len();
        let weight_floats = buffers.iter().map(|b| b.byte_len() / 4).collect();
        Ok(Self {
            pipelines,
            weights: buffers,
            convs,
            tensors,
            affine,
            weight_count,
            weight_floats,
        })
    }

    fn weight_buf(&self, slot: usize) -> Result<Buf, MetalError> {
        let floats = self.weight_floats.get(slot).copied().unwrap_or(0);
        Ok(Buf {
            slot,
            offset: 0,
            floats,
        })
    }

    fn tensor(&self, name: &str) -> Result<Buf, MetalError> {
        let slot = *self
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("the voice has no tensor {name}")))?;
        self.weight_buf(slot)
    }

    fn conv_slots(&self, scope: &str) -> Result<&ConvSlots, MetalError> {
        self.convs
            .get(scope)
            .ok_or_else(|| invalid(format!("the voice has no convolution {scope}")))
    }

    /// A convolution of `x` (`same` pads a kernel-3 layer by one each side, as the exporter does).
    fn conv(&self, rec: &mut Recorder, x: Mat, scope: &str, same: bool) -> Result<Mat, MetalError> {
        let c = self.conv_slots(scope)?;
        let [cout, per_group, kernel] = c.dims;
        let pad = if same { (kernel - 1) / 2 } else { c.pad };
        if x.rows != per_group * c.groups {
            return Err(invalid(format!(
                "{scope}: {} input channels, expected {}",
                x.rows,
                per_group * c.groups
            )));
        }
        let tout = x.cols + 2 * pad - c.dilation * (kernel - 1);
        let out = rec.mat(cout, tout);
        let weight = self.weight_buf(c.weight)?;
        let bias = self.weight_buf(c.bias)?;
        rec.push(
            Kernel::Conv,
            &[x.buf, weight, bias],
            out.buf,
            &[
                narrow(x.rows)?,
                narrow(cout)?,
                narrow(x.cols)?,
                narrow(tout)?,
                narrow(kernel)?,
                narrow(c.dilation)?,
                narrow(pad)?,
                narrow(c.groups)? | (u32::from(c.has_bias) << 16),
            ],
            [tout.div_ceil(64), cout, 1],
            [64, 1, 1],
        );
        Ok(out)
    }

    fn conv_transpose(&self, rec: &mut Recorder, x: Mat, scope: &str) -> Result<Mat, MetalError> {
        let c = self.conv_slots(scope)?;
        let [cin, cout, kernel] = c.dims;
        if x.rows != cin {
            return Err(invalid(format!(
                "{scope}: {} input channels, expected {cin}",
                x.rows
            )));
        }
        let tout = (x.cols - 1) * c.stride + kernel - 2 * c.pad;
        let out = rec.mat(cout, tout);
        let weight = self.weight_buf(c.weight)?;
        let bias = self.weight_buf(c.bias)?;
        rec.push(
            Kernel::ConvTranspose,
            &[x.buf, weight, bias],
            out.buf,
            &[
                narrow(cin)?,
                narrow(cout)?,
                narrow(x.cols)?,
                narrow(tout)?,
                narrow(kernel)?,
                narrow(c.stride)?,
                narrow(c.pad)?,
                u32::from(c.has_bias),
            ],
            [tout.div_ceil(64), cout, 1],
            [64, 1, 1],
        );
        Ok(out)
    }

    fn layer_norm(&self, rec: &mut Recorder, x: Mat, prefix: &str) -> Result<Mat, MetalError> {
        let gamma = self.tensor(&format!("{prefix}.gamma"))?;
        let beta = self.tensor(&format!("{prefix}.beta"))?;
        let out = rec.mat(x.rows, x.cols);
        rec.push(
            Kernel::LayerNorm,
            &[x.buf, gamma, beta],
            out.buf,
            &[narrow(x.rows)?, narrow(x.cols)?],
            [x.cols.div_ceil(32), 1, 1],
            [32, 1, 1],
        );
        Ok(out)
    }

    fn unary(
        &self,
        rec: &mut Recorder,
        x: Mat,
        op: u32,
        a: f32,
        b: f32,
    ) -> Result<Mat, MetalError> {
        let out = rec.mat(x.rows, x.cols);
        let n = x.rows * x.cols;
        rec.push(
            Kernel::Unary,
            &[x.buf],
            out.buf,
            &[narrow(n)?, op, a.to_bits(), b.to_bits()],
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
        );
        Ok(out)
    }

    fn binary(&self, rec: &mut Recorder, x: Mat, y: Mat, op: u32) -> Result<Mat, MetalError> {
        let out = rec.mat(x.rows, x.cols);
        let n = x.rows * x.cols;
        rec.push(
            Kernel::Binary,
            &[x.buf, y.buf],
            out.buf,
            &[narrow(n)?, op],
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
        );
        Ok(out)
    }

    fn flip(&self, rec: &mut Recorder, x: Mat) -> Result<Mat, MetalError> {
        let out = rec.mat(x.rows, x.cols);
        rec.push(
            Kernel::Flip,
            &[x.buf],
            out.buf,
            &[narrow(x.rows)?, narrow(x.cols)?],
            [x.cols.div_ceil(32), x.rows.div_ceil(8), 1],
            [32, 8, 1],
        );
        Ok(out)
    }

    fn gate(&self, rec: &mut Recorder, x: Mat) -> Result<Mat, MetalError> {
        let channels = x.rows / 2;
        let out = rec.mat(channels, x.cols);
        rec.push(
            Kernel::Gate,
            &[x.buf],
            out.buf,
            &[narrow(channels)?, narrow(x.cols)?],
            [x.cols.div_ceil(32), channels.div_ceil(8), 1],
            [32, 8, 1],
        );
        Ok(out)
    }

    const fn rows_of(x: Mat, from: usize, count: usize) -> Mat {
        Mat {
            buf: x.buf.rows(from, count, x.cols),
            rows: count,
            cols: x.cols,
        }
    }

    /// A copy of `count` rows from `from`: a view cannot be both read and written by one dispatch.
    fn copy_rows(
        &self,
        rec: &mut Recorder,
        x: Mat,
        from: usize,
        count: usize,
    ) -> Result<Mat, MetalError> {
        self.unary(rec, Self::rows_of(x, from, count), 5, 0.0, 0.0)
    }

    fn encoder(&self, rec: &mut Recorder, ids: &[usize]) -> Result<(Mat, Mat), MetalError> {
        let t = ids.len();
        let ids_buf = rec.upload_words(&ids.iter().map(|i| *i as u32).collect::<Vec<_>>());
        let mut x = rec.mat(HIDDEN, t);
        let table = self.tensor("sid")?;
        rec.push(
            Kernel::Embed,
            &[table, ids_buf],
            x.buf,
            &[
                narrow(HIDDEN)?,
                narrow(t)?,
                (HIDDEN as f32).sqrt().to_bits(),
            ],
            [t.div_ceil(32), HIDDEN.div_ceil(8), 1],
            [32, 8, 1],
        );
        for l in 0..ENCODER_LAYERS {
            let prefix = format!("/enc_p/encoder/attn_layers.{l}");
            let q = self.conv(rec, x, &format!("{prefix}/conv_q"), false)?;
            let k = self.conv(rec, x, &format!("{prefix}/conv_k"), false)?;
            let v = self.conv(rec, x, &format!("{prefix}/conv_v"), false)?;
            let context = rec.mat(HIDDEN, t);
            let rel_k = self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_k"))?;
            let rel_v = self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_v"))?;
            rec.push(
                Kernel::Attention,
                &[q.buf, k.buf, v.buf, rel_k, rel_v],
                context.buf,
                &[
                    narrow(t)?,
                    narrow(HEADS)?,
                    narrow(KEY_CHANNELS)?,
                    narrow(WINDOW)?,
                ],
                [t, HEADS, 1],
                [64, 1, 1],
            );
            let y = self.conv(rec, context, &format!("{prefix}/conv_o"), false)?;
            let sum = self.binary(rec, x, y, 0)?;
            x = self.layer_norm(rec, sum, &format!("enc_p.encoder.norm_layers_1.{l}"))?;
            let f = format!("/enc_p/encoder/ffn_layers.{l}");
            let h = self.conv(rec, x, &format!("{f}/conv_1"), true)?;
            let h = self.unary(rec, h, 0, 0.0, 0.0)?;
            let y = self.conv(rec, h, &format!("{f}/conv_2"), true)?;
            let sum = self.binary(rec, x, y, 0)?;
            x = self.layer_norm(rec, sum, &format!("enc_p.encoder.norm_layers_2.{l}"))?;
        }
        let stats = self.conv(rec, x, "/enc_p/proj", false)?;
        Ok((x, stats))
    }

    fn dds(
        &self,
        rec: &mut Recorder,
        x: Mat,
        prefix: &str,
        g: Option<Mat>,
    ) -> Result<Mat, MetalError> {
        let dotted = prefix.replace('/', ".");
        let dotted = dotted.trim_start_matches('.').to_owned();
        let mut x = match g {
            Some(g) => self.binary(rec, x, g, 0)?,
            None => x,
        };
        for i in 0..3 {
            let y = self.conv(rec, x, &format!("{prefix}/convs_sep.{i}"), false)?;
            let y = self.layer_norm(rec, y, &format!("{dotted}.norms_1.{i}"))?;
            let y = self.unary(rec, y, 1, 0.0, 0.0)?;
            let y = self.conv(rec, y, &format!("{prefix}/convs_1x1.{i}"), false)?;
            let y = self.layer_norm(rec, y, &format!("{dotted}.norms_2.{i}"))?;
            let y = self.unary(rec, y, 1, 0.0, 0.0)?;
            x = self.binary(rec, x, y, 0)?;
        }
        Ok(x)
    }

    /// The duration predictor run backwards; the result is `[1][time]` log durations.
    fn durations(
        &self,
        rec: &mut Recorder,
        x: Mat,
        noise_w: f32,
        draws: &[f32],
    ) -> Result<Mat, MetalError> {
        let t = x.cols;
        let h = self.conv(rec, x, "/dp/pre", false)?;
        let h = self.dds(rec, h, "/dp/convs", None)?;
        let h = self.conv(rec, h, "/dp/proj", false)?;
        let scaled: Vec<f32> = draws.iter().map(|v| v * noise_w).collect();
        let noise = rec.upload_floats(&scaled);
        let z = Mat {
            buf: noise,
            rows: 2,
            cols: t,
        };
        // The two rows of z, as separate tensors so that swapping them is renaming.
        let mut z0 = self.copy_rows(rec, z, 0, 1)?;
        let mut z1 = self.copy_rows(rec, z, 1, 1)?;
        for (kind, index) in [
            ('c', 7),
            ('f', 6),
            ('c', 5),
            ('f', 4),
            ('c', 3),
            ('f', 2),
            ('a', 0),
        ] {
            match kind {
                'a' => {
                    z0 = self.affine_row(rec, z0, 0)?;
                    z1 = self.affine_row(rec, z1, 1)?;
                }
                'f' => std::mem::swap(&mut z0, &mut z1),
                _ => {
                    let hh = self.conv(rec, z0, &format!("/dp/flows.{index}/pre"), false)?;
                    let hh = self.dds(rec, hh, &format!("/dp/flows.{index}/convs"), Some(h))?;
                    let hh = self.conv(rec, hh, &format!("/dp/flows.{index}/proj"), false)?;
                    let moved = rec.mat(1, t);
                    rec.push(
                        Kernel::Spline,
                        &[z1.buf, hh.buf],
                        moved.buf,
                        &[narrow(t)?],
                        [t.div_ceil(32), 1, 1],
                        [32, 1, 1],
                    );
                    z1 = moved;
                }
            }
        }
        Ok(z0)
    }

    /// `(z - m[row]) * inverse[row]`, the duration flow's elementwise affine run backwards.
    fn affine_row(&self, rec: &mut Recorder, z: Mat, row: usize) -> Result<Mat, MetalError> {
        let (a, b) = self.affine.get(row).copied().unwrap_or((0.0, 1.0));
        self.unary(rec, z, 6, a, b)
    }

    /// Writes `src` into `dst` (a view of rows of a fresh tensor).
    fn copy_into(&self, rec: &mut Recorder, src: Mat, dst: Mat) -> Result<(), MetalError> {
        let n = src.rows * src.cols;
        rec.push(
            Kernel::Unary,
            &[src.buf],
            dst.buf,
            &[narrow(n)?, 5],
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
        );
        Ok(())
    }

    fn flow_reverse(&self, rec: &mut Recorder, z: Mat) -> Result<Mat, MetalError> {
        let frames = z.cols;
        let mut z = z;
        for i in (0..4).rev() {
            let flipped = self.flip(rec, z)?;
            let x0 = self.copy_rows(rec, flipped, 0, 96)?;
            let x1 = self.copy_rows(rec, flipped, 96, 96)?;
            let prefix = format!("/flow/flows.{}", 2 * i);
            let mut hidden = self.conv(rec, x0, &format!("{prefix}/pre"), false)?;
            let mut skips: Option<Mat> = None;
            for layer in 0..4 {
                let input = self.conv(
                    rec,
                    hidden,
                    &format!("{prefix}/enc/in_layers.{layer}"),
                    false,
                )?;
                let acts = self.gate(rec, input)?;
                let rs = self.conv(
                    rec,
                    acts,
                    &format!("{prefix}/enc/res_skip_layers.{layer}"),
                    false,
                )?;
                if layer < 3 {
                    hidden = self.binary(rec, hidden, Self::rows_of(rs, 0, HIDDEN), 0)?;
                    let part = Self::rows_of(rs, HIDDEN, HIDDEN);
                    skips = Some(match skips {
                        Some(sum) => self.binary(rec, sum, part, 0)?,
                        None => part,
                    });
                } else {
                    skips = Some(match skips {
                        Some(sum) => self.binary(rec, sum, rs, 0)?,
                        None => rs,
                    });
                }
            }
            let skips = skips.ok_or_else(|| invalid("a flow with no layers"))?;
            let mean = self.conv(rec, skips, &format!("{prefix}/post"), false)?;
            let moved = self.binary(rec, x1, mean, 1)?;
            let next = rec.mat(HIDDEN, frames);
            self.copy_into(rec, x0, Self::rows_of(next, 0, 96))?;
            self.copy_into(rec, moved, Self::rows_of(next, 96, 96))?;
            z = next;
        }
        Ok(z)
    }

    fn decoder(&self, rec: &mut Recorder, z: Mat) -> Result<Mat, MetalError> {
        let mut x = self.conv(rec, z, "/dec/conv_pre", false)?;
        for i in 0..3 {
            x = self.unary(rec, x, 2, 0.1, 0.0)?;
            x = self.conv_transpose(rec, x, &format!("/dec/ups.{i}"))?;
            let mut sum: Option<Mat> = None;
            for j in 0..3 {
                let block = format!("/dec/resblocks.{}", i * 3 + j);
                let mut y = x;
                for c in 0..2 {
                    let t = self.unary(rec, y, 2, 0.1, 0.0)?;
                    let t = self.conv(rec, t, &format!("{block}/convs.{c}"), false)?;
                    y = self.binary(rec, t, y, 0)?;
                }
                sum = Some(match sum {
                    Some(total) => self.binary(rec, total, y, 0)?,
                    None => y,
                });
            }
            let total = sum.ok_or_else(|| invalid("a decoder stage with no blocks"))?;
            x = self.unary(rec, total, 7, 3.0, 0.0)?;
        }
        x = self.unary(rec, x, 2, 0.01, 0.0)?;
        let out = self.conv(rec, x, "/dec/conv_post", false)?;
        self.unary(rec, out, 3, 0.0, 0.0)
    }

    /// Allocates a phase's scratch after `set`, writes its uploads, encodes its dispatches in one
    /// command buffer and waits.
    fn run_phase(
        &self,
        device: &MetalDevice,
        set: &mut Vec<MetalBuffer>,
        rec: Recorder,
    ) -> Result<f64, MetalError> {
        if rec.base != set.len() {
            return Err(invalid("a phase recorded against another set"));
        }
        for floats in &rec.sizes {
            set.push(device.allocate(floats * 4)?);
        }
        for (slot, bytes) in &rec.uploads {
            set.get_mut(*slot)
                .ok_or_else(|| invalid("an upload outside the set"))?
                .write(bytes)?;
        }
        let mut batch = device.batch(set.as_mut_slice())?;
        for op in rec.ops {
            let pipeline = self.pipelines.get(op.kernel)?;
            let block: Vec<u8> = op.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (reads, write, groups, threads) = (op.reads, op.write, op.groups, op.threads);
            batch.encode(move |set| {
                let slots: Vec<usize> = reads.iter().map(|b| b.slot).collect();
                macro_rules! go {
                    ($n:literal) => {{
                        let mut read_slots = [0_usize; $n];
                        read_slots.copy_from_slice(&slots);
                        let (shared, [exclusive]) = set.slots(read_slots, [write.slot])?;
                        let mut bindings = Vec::with_capacity($n + 2);
                        for (buffer, part) in shared.into_iter().zip(&reads) {
                            bindings.push(MetalBinding::ReadAt(MetalView::new(
                                buffer,
                                part.offset * 4,
                                part.floats * 4,
                            )?));
                        }
                        bindings.push(MetalBinding::WriteAt(MetalViewMut::new(
                            exclusive,
                            write.offset * 4,
                            write.floats * 4,
                        )?));
                        bindings.push(MetalBinding::Inline(block));
                        Ok(MetalDispatch::checked(pipeline, bindings, groups, threads))
                    }};
                }
                match slots.len() {
                    1 => go!(1),
                    2 => go!(2),
                    3 => go!(3),
                    4 => go!(4),
                    5 => go!(5),
                    other => Err(invalid(format!("a dispatch that reads {other} buffers"))),
                }
            })?;
        }
        Ok(batch.finish()?.gpu_seconds)
    }

    /// Synthesises `ids` with `scales = [noise, length, noise_w]`: the samples, and the GPU seconds
    /// of the two phases.
    pub(crate) fn synthesize(
        &mut self,
        device: &MetalDevice,
        ids: &[usize],
        scales: [f32; 3],
        seed: u64,
        max_frames: usize,
    ) -> Result<(Vec<f32>, f64), MetalError> {
        let t = ids.len();
        if t == 0 || t > MAX_TOKENS || ids.iter().any(|id| *id >= 256) {
            return Err(invalid("a phoneme sequence this voice does not run"));
        }
        let [noise_scale, length_scale, noise_w] = scales;
        let mut set = std::mem::take(&mut self.weights);
        let result = (|| -> Result<(Vec<f32>, f64), MetalError> {
            let mut one = Recorder::new(set.len());
            let (hidden, stats) = self.encoder(&mut one, ids)?;
            let logw = self.durations(
                &mut one,
                hidden,
                noise_w,
                &tenta_tts::noise::normals(seed, 0, 2 * t),
            )?;
            let first = self.run_phase(device, &mut set, one)?;
            let log_durations = floats_of(&set, logw.buf)?;
            let index = frame_tokens(&widths(&log_durations, length_scale, max_frames));
            let frames = index.len();
            let mut two = Recorder::new(set.len());
            let index_buf = two.upload_words(&index);
            let draws = two.upload_floats(&tenta_tts::noise::normals(seed, 1, HIDDEN * frames));
            let prior = two.mat(HIDDEN, frames);
            two.push(
                Kernel::Expand,
                &[stats.buf, index_buf, draws],
                prior.buf,
                &[
                    narrow(HIDDEN)?,
                    narrow(t)?,
                    narrow(frames)?,
                    noise_scale.to_bits(),
                ],
                [frames.div_ceil(32), HIDDEN.div_ceil(8), 1],
                [32, 8, 1],
            );
            let z = self.flow_reverse(&mut two, prior)?;
            let audio = self.decoder(&mut two, z)?;
            let second = self.run_phase(device, &mut set, two)?;
            Ok((floats_of(&set, audio.buf)?, first + second))
        })();
        set.truncate(self.weight_count);
        self.weights = set;
        result
    }
}

fn floats_of(set: &[MetalBuffer], buf: Buf) -> Result<Vec<f32>, MetalError> {
    let bytes = set
        .get(buf.slot)
        .ok_or_else(|| invalid("a result outside the set"))?
        .as_bytes();
    let part = bytes
        .get(buf.offset * 4..(buf.offset + buf.floats) * 4)
        .ok_or_else(|| invalid("a result past its buffer"))?;
    Ok(part
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// **A Piper voice on the default Metal device**, the surface a serving road holds: the voice file
/// read once, `synthesize` per request.
pub struct PiperVoice {
    device: MetalDevice,
    voice: VitsVoice,
    config: tenta_tts::config::PiperConfig,
}

impl PiperVoice {
    /// Reads `<voice>.onnx` and its `<voice>.onnx.json` and makes the voice resident.
    pub fn open(onnx: &[u8], config_json: &str) -> Result<Self, String> {
        let weights = PiperWeights::from_onnx(onnx).map_err(|e| e.to_string())?;
        let config =
            tenta_tts::config::PiperConfig::parse(config_json).map_err(|e| e.to_string())?;
        let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
        let voice = VitsVoice::new(&device, &weights).map_err(|e| e.to_string())?;
        Ok(Self {
            device,
            voice,
            config,
        })
    }

    /// The voice's settings (sample rate, default scales, phoneme ids).
    #[must_use]
    pub const fn config(&self) -> &tenta_tts::config::PiperConfig {
        &self.config
    }

    /// Synthesises a phoneme string: the samples at the voice's sample rate and the GPU seconds.
    pub fn synthesize(
        &mut self,
        phonemes: &str,
        length_scale: Option<f32>,
        seed: u64,
    ) -> Result<(Vec<f32>, f64), String> {
        let ids = self.config.ids(phonemes).map_err(|e| e.to_string())?;
        let scales = [
            self.config.noise_scale,
            length_scale.unwrap_or(self.config.length_scale),
            self.config.noise_w,
        ];
        self.voice
            .synthesize(
                &self.device,
                &ids,
                scales,
                seed,
                tenta_tts::plan::MAX_FRAMES_PER_ID as usize,
            )
            .map_err(|e| e.to_string())
    }

    /// Synthesises phoneme ids with `scales = [noise, length, noise_w]`: the samples and the GPU seconds.
    pub fn voice_samples(
        &mut self,
        ids: &[u32],
        scales: [f32; 3],
        seed: u64,
    ) -> Result<(Vec<f32>, f64), String> {
        let ids: Vec<usize> = ids.iter().map(|id| *id as usize).collect();
        self.voice
            .synthesize(
                &self.device,
                &ids,
                scales,
                seed,
                tenta_tts::plan::MAX_FRAMES_PER_ID as usize,
            )
            .map_err(|e| e.to_string())
    }

    /// Synthesises a phoneme string as the bytes a client receives: a 16-bit mono WAVE file, or
    /// the bare little-endian PCM when `raw_pcm`.
    pub fn speak(
        &mut self,
        phonemes: &str,
        length_scale: Option<f32>,
        seed: u64,
        raw_pcm: bool,
    ) -> Result<Vec<u8>, String> {
        let (samples, _gpu_seconds) = self.synthesize(phonemes, length_scale, seed)?;
        if raw_pcm {
            return Ok(samples
                .iter()
                .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32_767.0).round() as i16).to_le_bytes())
                .collect());
        }
        Ok(tenta_tts::wav::encode_pcm16(
            &samples,
            self.config.sample_rate,
        ))
    }
}

/// **A voice resident on a device, cut from a sealed `piper-vits` arena** (ADR-0016 amendment of
/// 2026-11-01): the tensors are read from the constants span, the convolutions from the voice block's
/// table, and the Metal voice is built over them exactly as for an ONNX file.
pub(crate) struct VoiceEngine {
    voice: VitsVoice,
    facts: VoiceFacts,
}

impl VoiceEngine {
    /// Cuts the voice `metadata` describes over `constants`, the bytes of the constants span.
    pub(crate) fn from_resident(
        device: &MetalDevice,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        constants: &[u8],
    ) -> Result<Self, MetalError> {
        let block = metadata
            .voice
            .as_ref()
            .ok_or_else(|| invalid("a voice manifest without a voice block"))?;
        let mut named = Vec::with_capacity(metadata.sources.len());
        for source in &metadata.sources {
            let at = usize::try_from(source.destination_offset)
                .map_err(|_| invalid("a tensor offset past the address space"))?;
            let end = usize::try_from(source.destination_length)
                .ok()
                .and_then(|length| at.checked_add(length))
                .ok_or_else(|| invalid("a tensor length past the address space"))?;
            let bytes = constants
                .get(at..end)
                .ok_or_else(|| invalid(format!("{} lies outside the constants", source.name)))?;
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            let dims = source
                .source_dimensions
                .iter()
                .map(|dim| usize::try_from(*dim))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| invalid("a dimension past the address space"))?;
            named.push((source.name.clone(), dims, values));
        }
        let specs: Vec<tenta_tts::weights::ConvSpec> = block
            .convs
            .iter()
            .map(|conv| tenta_tts::weights::ConvSpec {
                scope: conv.scope.clone(),
                weight: conv.weight.clone(),
                bias: (!conv.bias.is_empty()).then(|| conv.bias.clone()),
                dilation: conv.dilation as usize,
                pad: conv.pad as usize,
                stride: conv.stride as usize,
                groups: conv.groups as usize,
                transposed: conv.transposed,
            })
            .collect();
        let weights = PiperWeights::assemble(named, &specs).map_err(|e| invalid(e.to_string()))?;
        let voice = VitsVoice::new(device, &weights)?;
        // An upper bound of the widest feature map at the frame bound: the vocoder's widest stage
        // (channels out of an upsampling layer times the cumulative stride) held three times, the
        // flow's 192-channel maps six times.
        let frames = u64::from(VOICE_MAX_IDS) * u64::from(block.max_frames_per_id);
        let mut stride = 1_u64;
        let mut widest = HIDDEN as u64;
        for conv in weights
            .convs
            .iter()
            .filter(|(scope, conv)| conv.transposed && scope.starts_with("/dec/ups."))
            .map(|(_, conv)| conv)
        {
            stride = stride.saturating_mul(conv.stride as u64);
            widest = widest.max((conv.dims[1] as u64).saturating_mul(stride));
        }
        let working_set_bytes = frames
            .saturating_mul(4)
            .saturating_mul(widest.saturating_mul(3).saturating_add(6 * HIDDEN as u64));
        Ok(Self {
            voice,
            facts: VoiceFacts {
                sample_rate: block.sample_rate,
                id_count: block.symbol_count,
                max_frames_per_id: block.max_frames_per_id,
                hop: block.hop,
                noise_scale: f32::from_bits(block.noise_scale_bits),
                length_scale: f32::from_bits(block.length_scale_bits),
                noise_w: f32::from_bits(block.noise_w_bits),
                working_set_bytes,
            },
        })
    }

    pub(crate) const fn facts(&self) -> &VoiceFacts {
        &self.facts
    }

    /// **Synthesises `ids`** into `out`: the samples written, which is `frames * hop`. The durations
    /// are clamped to the voice's frame bound on the integer count (ADR-0013 amendment of 2026-11-01);
    /// the noise is Philox keyed by (seed, tensor, element).
    pub(crate) fn synthesize(
        &mut self,
        device: &MetalDevice,
        ids: &[u32],
        scales: [f32; 3],
        seed: u64,
        out: &mut [f32],
    ) -> Result<usize, MetalError> {
        let ids: Vec<usize> = ids.iter().map(|id| *id as usize).collect();
        let (samples, _) = self.voice.synthesize(
            device,
            &ids,
            scales,
            seed,
            self.facts.max_frames_per_id as usize,
        )?;
        let slot = out
            .get_mut(..samples.len())
            .ok_or_else(|| invalid("the destination is smaller than the samples"))?;
        slot.copy_from_slice(&samples);
        Ok(samples.len())
    }
}
