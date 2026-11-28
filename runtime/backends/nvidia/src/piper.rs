// =============================================================================
// File: piper.rs
// Description: A Piper VITS voice on NVIDIA (TF-P02-082, ADR-0013 amendment of 2026-11-01, ADR-0016 amendment of
//              2026-11-01): the text encoder, the stochastic duration predictor, the coupling flow and the HiFi-GAN
//              vocoder, `f32` end to end, in two runs on one stream around the one host step (durations to frames).
// Example: let mut voice = NvidiaVoice::from_resident(&card, &metadata, constants)?; let n = voice.synthesize(&ids, [0.667, 1.0, 0.8], 7, &mut out)?;
// =============================================================================

// `as_chunks` is newer than the workspace's rustc.
#![allow(clippy::chunks_exact_to_as_chunks)]

//! **Two runs, one stream.** A request records its kernels into a list whose every intermediate tensor is a range of one
//! scratch buffer per run; the ranges are placed by the tensors' lifetimes (a tensor's range is free again after the last
//! kernel that reads it), so a run holds only what is live at once. Run one is the text encoder and the duration
//! predictor; the host reads the log durations back, clamps them to the voice's frame bound on the integer count
//! (`tenta_tts::plan::widths`) and expands them to the frame index; run two is the prior sample, the flow backwards and
//! the vocoder, whose samples are read back into the caller's destination.
//!
//! **Numerics.** Every activation and weight is `f32` (`crate::emitter::kernels::vits_kernels`). The noise is drawn on
//! the host by `tenta_tts::noise` (Philox-4x32-10 keyed by seed, stream and element: stream 0 the duration flow's `2 t`
//! normals, stream 1 the prior's `192 frames`), so a launch geometry cannot change a bit and the same request on this
//! backend answers the same samples. The schedule follows the Apple engine (`tenta-backend-apple-gpu`'s `vits.rs`) step
//! for step; the leaky ReLU before a convolution and the residual after it are fused into the convolution, which answers
//! the unfused chain's bits.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::vits_kernels as vk;
use crate::engine::held::{self, HeldKind};
use crate::engine::{EngineError, e, fail, load_kernel};
use crate::kernel::LaunchConfig;
use tenta_tts::plan::{frame_tokens, widths};
use tenta_tts::weights::{ConvSpec, PiperWeights};

type R<T> = Result<T, EngineError>;

/// The longest id sequence one request may carry (the attention kernel holds up to twice as many scores).
pub(crate) const NVIDIA_VOICE_MAX_IDS: u32 = 512;
/// The length scales a request may carry: a quarter to four times the voice's natural pace.
pub(crate) const NVIDIA_LENGTH_SCALE_MIN: f32 = 0.25;
pub(crate) const NVIDIA_LENGTH_SCALE_MAX: f32 = 4.0;
/// Scratch ranges are placed on 64-float (256-byte) boundaries.
const ALIGN_FLOATS: usize = 64;
/// Normals drawn per host thread before the draw is split across threads.
const NORMALS_PER_THREAD: usize = 1 << 16;

fn invalid(reason: impl Into<String>) -> EngineError {
    EngineError(format!("piper voice: {}", reason.into()))
}

/// **The end of the refusal of a figure past a kernel word** ([`narrow`]): the voice's input, which the plugin answers as
/// the caller's ([`crate::plugin::error::NvidiaRefusal::SpeechInputRefused`]), never as the card's room the word rules would
/// read in "does not fit".
pub(crate) const KERNEL_WORD_PAST: &str = " does not fit a kernel word";

fn narrow(value: usize) -> R<u32> {
    u32::try_from(value).map_err(|_| invalid(format!("{value}{KERNEL_WORD_PAST}")))
}

/// **The refusal a voice's error crosses as where it is the caller's input** ([`KERNEL_WORD_PAST`]): `None` for every other
/// error, which its road answers as it did.
pub(crate) fn input_refusal(error: &EngineError) -> Option<crate::plugin::error::NvidiaRefusal> {
    (error.0.ends_with(KERNEL_WORD_PAST) || error.0.ends_with(PAST_THE_WORKING_SET))
        .then(|| crate::plugin::error::NvidiaRefusal::SpeechInputRefused(error.0.clone()))
}

/// **The end of the refusal of a run whose scratch is past what the voice's working set declares for it**
/// ([`Scratch::ensure`]): no retry serves it, whatever the card has free, so it is the request's, `INVALID` with its
/// own record that is not memory ([`input_refusal`]). A valid request cannot reach it (the declared bound is the plan
/// of the longest request at the most frames an id); it is the rule's guard.
pub(crate) const PAST_THE_WORKING_SET: &str =
    " bytes the voice's working set declares for it: no retry serves it";

/// **The end of the refusal of a run's scratch the card had no memory for** ([`Scratch::ensure`]): the card's room, not
/// its state, which the plugin answers `BUSY` with a memory record ([`room_refusal`]).
pub(crate) const SCRATCH_SHORT: &str = " bytes of scratch, and the card has no room for them";

/// What [`SCRATCH_SHORT`]'s sentence opens with, before the bytes the run needs, and what stands between them and the
/// bytes asked of the card.
const SCRATCH_NEEDS: &str = "piper voice: a run needs ";
const SCRATCH_ASKED: &str = " bytes, asked as ";

/// [`SCRATCH_SHORT`]'s error for a run needing `bytes` whose scratch was asked as `asked`.
fn scratch_short(bytes: usize, asked: usize) -> EngineError {
    EngineError(format!(
        "{SCRATCH_NEEDS}{bytes}{SCRATCH_ASKED}{asked}{SCRATCH_SHORT}"
    ))
}

/// **The refusal a voice's error crosses as where the card had no memory for a run's scratch** ([`SCRATCH_SHORT`]):
/// the driver's out-of-memory answer to that one allocation, `BUSY` with a memory record naming the bytes the run
/// needs and the bytes asked for it. **The voice is left with no scratch** (the buffer it had was given back before
/// the larger one was asked) and takes one again at its next request, which on a full card may be refused too; the
/// card's state is as it was, so nothing is fenced. `None` for every other error, which its road answers as it did (a
/// driver failure, the card lost).
pub(crate) fn room_refusal(error: &EngineError) -> Option<crate::plugin::error::NvidiaRefusal> {
    let (bytes, asked) = error
        .0
        .strip_prefix(SCRATCH_NEEDS)?
        .strip_suffix(SCRATCH_SHORT)?
        .split_once(SCRATCH_ASKED)?;
    Some(crate::plugin::error::NvidiaRefusal::ScratchShort {
        bytes: bytes.parse().ok()?,
        asked: asked.parse().ok()?,
    })
}

#[cfg(test)]
thread_local! {
    /// **A test's switch that makes this thread's scratch asks answer as the driver's out-of-memory does**, the buffer
    /// the scratch had given back first, as a failed growth leaves it: what drives the plugin's word into the refusal
    /// without a card too small for a real voice. A thread's own, so no other test's voice is refused.
    pub(crate) static SCRATCH_REFUSES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a scratch allocation's refusal is: [`SCRATCH_SHORT`] for the driver's out-of-memory answer, the driver's
/// failure as it stood for any other.
fn scratch_refused(bytes: usize, asked: usize, error: &crate::driver::DriverError) -> EngineError {
    if error.is_out_of_memory() {
        scratch_short(bytes, asked)
    } else {
        fail(error)
    }
}

/// What a resident voice is, as `get_voice` states it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NvidiaVoiceFacts {
    pub(crate) sample_rate: u32,
    pub(crate) id_count: u32,
    pub(crate) max_frames_per_id: u32,
    pub(crate) hop: u32,
    pub(crate) noise_scale: f32,
    pub(crate) length_scale: f32,
    pub(crate) noise_w: f32,
    /// The device bytes of both runs' scratch at [`NVIDIA_VOICE_MAX_IDS`] ids of `max_frames_per_id` frames, from the plan.
    pub(crate) working_set_bytes: u64,
}

/// The VITS geometry of a voice, read off its own tensors: the text encoder's width (the embedding's), its layers (the
/// attention layers present), the attention's key channels and window (the relative embedding's `[1][2 window + 1][kc]`),
/// its heads (width over key channels), and the duration flow's filter channels (the spline's `1 / sqrt` scale).
#[derive(Clone, Copy, Debug)]
struct Geometry {
    hidden: usize,
    heads: usize,
    key_channels: usize,
    window: usize,
    layers: usize,
    flow_filters: usize,
}

impl Geometry {
    fn of(weights: &PiperWeights) -> R<Self> {
        let dims = |name: &str| -> R<&[usize]> {
            weights
                .dims
                .get(name)
                .map(Vec::as_slice)
                .ok_or_else(|| invalid(format!("the voice has no tensor {name}")))
        };
        let hidden = match dims("sid")? {
            [_, hidden] => *hidden,
            _ => return Err(invalid("an embedding that is not a table")),
        };
        let (window, key_channels) = match dims("enc_p.encoder.attn_layers.0.emb_rel_k")? {
            [1, rows, kc] if rows % 2 == 1 => ((rows - 1) / 2, *kc),
            _ => return Err(invalid("a relative embedding of another shape")),
        };
        let layers = (0..)
            .take_while(|l| {
                weights
                    .convs
                    .contains_key(&format!("/enc_p/encoder/attn_layers.{l}/conv_q"))
            })
            .count();
        let flow_filters = weights
            .convs
            .get("/dp/flows.3/pre")
            .map(|conv| conv.dims[0])
            .ok_or_else(|| invalid("the voice has no duration flow"))?;
        if key_channels == 0
            || hidden % key_channels != 0
            || hidden % 2 != 0
            || layers == 0
            || flow_filters == 0
        {
            return Err(invalid("a VITS geometry the kernels do not compute"));
        }
        Ok(Self {
            hidden,
            heads: hidden / key_channels,
            key_channels,
            window,
            layers,
            flow_filters,
        })
    }
}

#[derive(Clone, Copy)]
enum Kernel {
    ConvTiled,
    ConvGrouped,
    ConvTransposed,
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

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    by_kernel: Vec<Function>,
}

impl Kernels {
    fn load(card: &Arc<Card>) -> R<Self> {
        let t = crate::engine::target_of(card)?;
        let mut keep = Vec::new();
        let built = [
            vk::vits_conv1d_tiled_f32(t),
            vk::vits_conv1d_grouped_f32(t),
            vk::vits_conv_t1d_tiled_f32(t),
            vk::vits_layer_norm_f32(t),
            vk::vits_unary_f32(t),
            vk::vits_binary_f32(t),
            vk::vits_embed_f32(t),
            vk::vits_gate_f32(t),
            vk::vits_flip_f32(t),
            vk::vits_attention_f32(t),
            vk::vits_spline_f32(t),
            vk::vits_expand_f32(t),
        ];
        let mut by_kernel = Vec::with_capacity(built.len());
        for kernel in built {
            by_kernel.push(load_kernel(card, e(kernel)?, &mut keep)?);
        }
        Ok(Self {
            _modules: keep,
            by_kernel,
        })
    }

    fn get(&self, kernel: Kernel) -> R<&Function> {
        self.by_kernel
            .get(kernel as usize)
            .ok_or_else(|| invalid("a kernel that was not loaded"))
    }
}

/// A float range of one tensor of a run.
#[derive(Clone, Copy, Debug)]
struct Buf {
    tensor: usize,
    offset: usize,
    floats: usize,
}

/// A `[rows][cols]` tensor.
#[derive(Clone, Copy, Debug)]
struct Mat {
    buf: Buf,
    rows: usize,
    cols: usize,
}

impl Mat {
    const fn rows_of(self, from: usize, count: usize) -> Self {
        Self {
            buf: Buf {
                tensor: self.buf.tensor,
                offset: self.buf.offset + from * self.cols,
                floats: count * self.cols,
            },
            rows: count,
            cols: self.cols,
        }
    }

    const fn len(self) -> usize {
        self.rows * self.cols
    }
}

/// One kernel argument of a recorded launch.
#[derive(Clone, Copy)]
enum Param {
    /// A range of this run's scratch.
    Scratch(Buf),
    /// A device address held elsewhere (a weight, or the previous run's kept tensor); zero for an unread pointer.
    Address(u64),
    Word(u32),
}

struct Op {
    kernel: Kernel,
    launch: LaunchConfig,
    params: Vec<Param>,
}

/// One run's recording: its tensors (float counts and lifetimes), its uploads and its launches.
struct Recorder {
    floats: Vec<usize>,
    first: Vec<usize>,
    last: Vec<usize>,
    uploads: Vec<(usize, Vec<u8>)>,
    ops: Vec<Op>,
}

impl Recorder {
    const fn new() -> Self {
        Self {
            floats: Vec::new(),
            first: Vec::new(),
            last: Vec::new(),
            uploads: Vec::new(),
            ops: Vec::new(),
        }
    }

    fn alloc(&mut self, floats: usize) -> Buf {
        self.floats.push(floats.max(1));
        self.first.push(usize::MAX);
        self.last.push(0);
        Buf {
            tensor: self.floats.len() - 1,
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

    /// A tensor written from the host before the run: live from the first launch.
    fn upload(&mut self, bytes: Vec<u8>) -> Buf {
        let buf = self.alloc(bytes.len() / 4);
        self.first[buf.tensor] = 0;
        self.uploads.push((buf.tensor, bytes));
        buf
    }

    /// A tensor the host reads after the run (or the next run reads): live to the end.
    fn keep(&mut self, buf: Buf) {
        self.last[buf.tensor] = usize::MAX;
    }

    fn push(&mut self, kernel: Kernel, launch: Option<LaunchConfig>, params: Vec<Param>) -> R<()> {
        let launch = launch.ok_or_else(|| invalid("a launch over nothing"))?;
        let at = self.ops.len();
        for param in &params {
            if let Param::Scratch(buf) = param {
                let first = &mut self.first[buf.tensor];
                *first = (*first).min(at);
                let last = &mut self.last[buf.tensor];
                *last = (*last).max(at);
            }
        }
        self.ops.push(Op {
            kernel,
            launch,
            params,
        });
        Ok(())
    }

    /// **Places every tensor by its lifetime**: the offsets (floats) and the run's peak.
    fn place(&self) -> (Vec<usize>, usize) {
        let mut order: Vec<usize> = (0..self.floats.len())
            .filter(|t| self.first[*t] != usize::MAX)
            .collect();
        order.sort_by_key(|t| (self.first[*t], *t));
        let mut offsets = vec![0; self.floats.len()];
        // live ranges (offset, floats, last use), and the free gaps between them found at each placement
        let mut live: Vec<(usize, usize, usize)> = Vec::new();
        let mut peak = 0;
        for t in order {
            let now = self.first[t];
            live.retain(|(_, _, last)| *last >= now);
            live.sort_unstable();
            let size = self.floats[t].next_multiple_of(ALIGN_FLOATS);
            let mut at = 0;
            for (offset, floats, _) in &live {
                if at + size <= *offset {
                    break;
                }
                at = at.max(offset + floats);
            }
            offsets[t] = at;
            live.push((at, size, self.last[t]));
            peak = peak.max(at + size);
        }
        (offsets, peak)
    }
}

/// A convolution's resident weights.
struct Conv {
    weight: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    dims: [usize; 3],
    dilation: usize,
    pad: usize,
    stride: usize,
    groups: usize,
}

/// One run's scratch buffer, grown to the largest run seen, never past `cap` (its plan's bytes at the largest request,
/// what the working set declares).
///
/// **Its buffer is a grant of the card's ledger** (ADR-0069 step 2a): a `Fixed` account of the voice's own, charged
/// what the buffer is while it lives, the old buffer's bytes given back before a larger one is asked.
struct Scratch {
    buffer: Option<DeviceBuffer>,
    cap: usize,
    /// The account the buffer is charged to, and the bytes of it the live buffer holds; `None` on a scratch no voice
    /// owns yet. Dropped after the buffer (the fields' order), giving back what it holds.
    account: Option<tenta_cache::device_ledger::Account>,
    charged: u64,
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            buffer: None,
            cap: usize::MAX,
            account: None,
            charged: 0,
        }
    }
}

impl Scratch {
    fn ensure(&mut self, card: &Arc<Card>, floats: usize) -> R<&DeviceBuffer> {
        let bytes = floats.max(ALIGN_FLOATS) * 4;
        // past the declared bound: the request's, before anything is given back or asked
        if bytes > self.cap {
            return Err(invalid(format!(
                "a run's scratch of {bytes} bytes is past the {}{PAST_THE_WORKING_SET}",
                self.cap
            )));
        }
        // the test's switch: a growth that the card refuses, whatever buffer the scratch holds, reporting what a real
        // one reports
        #[cfg(test)]
        if SCRATCH_REFUSES.with(std::cell::Cell::get) {
            self.buffer = None;
            if let Some(account) = &self.account {
                account.unmapped(std::mem::take(&mut self.charged));
            }
            return Err(scratch_short(
                bytes,
                bytes.saturating_add(bytes / 4).min(self.cap),
            ));
        }
        if self.buffer.as_ref().is_none_or(|b| b.len() < bytes) {
            // a quarter more than asked (within the declared bound), so a slightly longer request does not pay another
            // allocation
            let grown = bytes.saturating_add(bytes / 4).min(self.cap);
            self.buffer = None;
            if let Some(account) = &self.account {
                account.unmapped(std::mem::take(&mut self.charged));
            }
            // the card's ledger refuses nothing here (the driver refuses what it cannot give); a refusal of either
            // is the card's room, and takes nothing
            let grant = match &self.account {
                Some(account) => Some(
                    account
                        .request(grown as u64)
                        .map_err(|_| scratch_short(bytes, grown))?,
                ),
                None => None,
            };
            match card.alloc(grown) {
                Ok(buffer) => {
                    if let (Some(account), Some(grant)) = (&self.account, grant) {
                        self.charged = grant.bytes();
                        account.mapped(grant);
                    }
                    self.buffer = Some(buffer);
                }
                Err(error) => {
                    if let (Some(account), Some(grant)) = (&self.account, grant) {
                        account.cancelled(grant);
                    }
                    return Err(scratch_refused(bytes, grown, &error));
                }
            }
        }
        self.buffer
            .as_ref()
            .ok_or_else(|| invalid("a scratch buffer that was not allocated"))
    }
}

/// **A Piper voice resident on one card.**
pub(crate) struct NvidiaVoice {
    card: Arc<Card>,
    stream: Stream,
    kernels: Kernels,
    convs: BTreeMap<String, Conv>,
    tensors: BTreeMap<String, DeviceBuffer>,
    /// The duration flow's per-row constants: subtract `.0`, multiply by `.1`.
    affine: [(f32, f32); 2],
    facts: NvidiaVoiceFacts,
    geometry: Geometry,
    encode_scratch: Scratch,
    decode_scratch: Scratch,
    /// What the build's weights take on the card ([`Self::held_on_card_bytes`]).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read by the card test; nothing serves it yet")
    )]
    weights_held: u64,
    /// The reservation the small weights lie in: kept while the voice lives, dropped after every weight above.
    _small_weights: Option<crate::driver::GrowableBuffer>,
    /// The weights as an account of the card's ledger (ADR-0069 step 2a), given back with the voice.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// The bytes of `values`, little-endian.
fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `count` normals of `stream` under `seed`, drawn on several host threads past [`NORMALS_PER_THREAD`].
fn normals(seed: u64, stream: u32, count: usize) -> Vec<f32> {
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(count.div_ceil(NORMALS_PER_THREAD))
        .max(1);
    if threads == 1 {
        return tenta_tts::noise::normals(seed, stream, count);
    }
    let mut out = vec![0.0_f32; count];
    let per = count.div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, slot) in out.chunks_mut(per).enumerate() {
            scope.spawn(move || {
                let first = (part * per) as u64;
                for (i, value) in slot.iter_mut().enumerate() {
                    *value = tenta_tts::noise::normal(seed, stream, first + i as u64);
                }
            });
        }
    });
    out
}

impl NvidiaVoice {
    /// **Cuts the voice `metadata` describes over `constants`**, the bytes of the sealed constants span: every tensor by
    /// its own name, every convolution by the voice block's table, uploaded once.
    pub(crate) fn from_resident(
        card: &Arc<Card>,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        constants: &[u8],
    ) -> R<Self> {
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
                .chunks_exact(4)
                .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect();
            let dims = source
                .source_dimensions
                .iter()
                .map(|dim| usize::try_from(*dim))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| invalid("a dimension past the address space"))?;
            named.push((source.name.clone(), dims, values));
        }
        let specs: Vec<ConvSpec> = block
            .convs
            .iter()
            .map(|conv| ConvSpec {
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
        let mut voice = Self::from_weights(card, &weights)?;
        voice.facts = NvidiaVoiceFacts {
            sample_rate: block.sample_rate,
            id_count: block.symbol_count,
            max_frames_per_id: block.max_frames_per_id,
            hop: block.hop,
            noise_scale: f32::from_bits(block.noise_scale_bits),
            length_scale: f32::from_bits(block.length_scale_bits),
            noise_w: f32::from_bits(block.noise_w_bits),
            working_set_bytes: 0,
        };
        if voice.facts.hop == 0 || voice.facts.max_frames_per_id == 0 || voice.facts.id_count == 0 {
            return Err(invalid("a voice of no hop, no frame bound or no alphabet"));
        }
        if voice.decoder_hop()? != voice.facts.hop as usize {
            return Err(invalid(
                "the voice block's hop is not its vocoder's upsampling",
            ));
        }
        let (encode, decode) = voice.planned_bytes(
            NVIDIA_VOICE_MAX_IDS as usize,
            NVIDIA_VOICE_MAX_IDS as usize * voice.facts.max_frames_per_id as usize,
        )?;
        voice.encode_scratch.cap = encode;
        voice.decode_scratch.cap = decode;
        voice.facts.working_set_bytes = (encode as u64).saturating_add(decode as u64);
        Ok(voice)
    }

    /// The voice over `weights` (the facts are the caller's to set).
    pub(crate) fn from_weights(card: &Arc<Card>, weights: &PiperWeights) -> R<Self> {
        let geometry = Geometry::of(weights)?;
        // every weight the build uploads is counted at what its allocation takes (the memory contract's C6)
        let weights_held = held::Held::open(card, HeldKind::Weights);
        let kernels = Kernels::load(card)?;
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .map_err(fail)?;
        let mut convs = BTreeMap::new();
        for (scope, conv) in &weights.convs {
            convs.insert(
                scope.clone(),
                Conv {
                    weight: held::upload_weight(card, &bytes_of_f32(&conv.weight))?,
                    bias: conv
                        .bias
                        .as_deref()
                        .map(|b| held::upload_weight(card, &bytes_of_f32(b)))
                        .transpose()?,
                    dims: conv.dims,
                    dilation: conv.dilation,
                    pad: conv.pad,
                    stride: conv.stride,
                    groups: conv.groups,
                },
            );
        }
        let mut tensors = BTreeMap::new();
        for (name, values) in weights.tensors.iter().filter(|(name, _)| {
            name.as_str() == "sid"
                || name.contains("emb_rel_")
                || name.ends_with(".gamma")
                || name.ends_with(".beta")
        }) {
            tensors.insert(
                name.clone(),
                held::upload_weight(card, &bytes_of_f32(values))?,
            );
        }
        let constant = |name: &str, row: usize| -> R<f32> {
            weights
                .tensor(name)
                .map_err(|e| invalid(e.to_string()))?
                .get(row)
                .copied()
                .ok_or_else(|| invalid(format!("{name} has no row {row}")))
        };
        let affine = [
            (
                constant("dp.flows.0.m", 0)?,
                constant("/dp/flows.0/Exp_output_0", 0)?,
            ),
            (
                constant("dp.flows.0.m", 1)?,
                constant("/dp/flows.0/Exp_output_0", 1)?,
            ),
        ];
        let (weights_held, small_weights) = weights_held.close();
        let class_accounts = held::class_accounts(card, weights_held, 0);
        let scratch = || {
            let account = card
                .ledger()
                .open(
                    tenta_cache::device_ledger::OwnerKey::UNNAMED,
                    tenta_cache::device_ledger::AccountClass::Fixed,
                    crate::driver::CLASS_GRANULE,
                )
                .ok();
            if account.is_none() {
                eprintln!(
                    "tenta-backend-nvidia piper: the card's ledger opened no account for a scratch; it is uncounted"
                );
            }
            Scratch {
                account,
                ..Scratch::default()
            }
        };
        Ok(Self {
            card: Arc::clone(card),
            stream,
            kernels,
            convs,
            tensors,
            affine,
            facts: NvidiaVoiceFacts {
                sample_rate: 0,
                id_count: 256,
                max_frames_per_id: tenta_tts::plan::MAX_FRAMES_PER_ID,
                hop: 0,
                noise_scale: 0.0,
                length_scale: 1.0,
                noise_w: 0.0,
                working_set_bytes: 0,
            },
            geometry,
            encode_scratch: scratch(),
            decode_scratch: scratch(),
            weights_held,
            _small_weights: small_weights,
            _class_accounts: class_accounts,
        })
    }

    /// **The bytes the voice's weights hold on the card**, as the build counted them, and the bytes its two scratch
    /// buffers hold now (what its `Weights` and `Fixed` accounts of the card's ledger hold).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read by the card test; nothing serves it yet")
    )]
    pub(crate) const fn held_on_card_bytes(&self) -> (u64, u64) {
        (
            self.weights_held,
            self.encode_scratch.charged + self.decode_scratch.charged,
        )
    }

    pub(crate) const fn facts(&self) -> &NvidiaVoiceFacts {
        &self.facts
    }

    /// The vocoder's total upsampling: the product of the `/dec/ups.*` strides.
    fn decoder_hop(&self) -> R<usize> {
        let mut hop = 1_usize;
        for i in 0..3 {
            hop = hop
                .checked_mul(self.conv_of(&format!("/dec/ups.{i}"))?.stride)
                .ok_or_else(|| invalid("an upsampling past the address space"))?;
        }
        Ok(hop)
    }

    /// The prior's channels: half the encoder projection's (its means, then its log scales).
    fn prior_channels(&self) -> R<usize> {
        Ok(self.conv_of("/enc_p/proj")?.dims[0] / 2)
    }

    fn conv_of(&self, scope: &str) -> R<&Conv> {
        self.convs
            .get(scope)
            .ok_or_else(|| invalid(format!("the voice has no convolution {scope}")))
    }

    fn tensor(&self, name: &str) -> R<Param> {
        self.tensors
            .get(name)
            .map(|b| Param::Address(b.address()))
            .ok_or_else(|| invalid(format!("the voice has no tensor {name}")))
    }

    /// A convolution of `x`, with `slope` on its input (`1.0`: none) and `residual` added after its bias. `same` pads a
    /// kernel-3 layer by one each side, as the exporter does.
    fn conv(
        &self,
        rec: &mut Recorder,
        x: Mat,
        scope: &str,
        same: bool,
        slope: f32,
        residual: Option<Mat>,
    ) -> R<Mat> {
        let c = self.conv_of(scope)?;
        let [cout, per_group, kernel] = c.dims;
        let pad = if same { (kernel - 1) / 2 } else { c.pad };
        if x.rows != per_group * c.groups || c.stride != 1 {
            return Err(invalid(format!(
                "{scope}: {} input channels, expected {} at stride 1",
                x.rows,
                per_group * c.groups
            )));
        }
        let tout = (x.cols + 2 * pad)
            .checked_sub(c.dilation * (kernel - 1))
            .ok_or_else(|| invalid(format!("{scope}: an input shorter than the kernel")))?;
        let out = rec.mat(cout, tout);
        if let Some(r) = residual
            && (r.rows, r.cols) != (cout, tout)
        {
            return Err(invalid(format!("{scope}: a residual of another shape")));
        }
        let flags = c.bias.as_ref().map_or(0, |_| vk::VITS_CONV_BIAS)
            | residual.map_or(0, |_| vk::VITS_CONV_RESIDUAL);
        let mut params = vec![
            Param::Scratch(x.buf),
            Param::Address(c.weight.address()),
            Param::Address(c.bias.as_ref().map_or(0, DeviceBuffer::address)),
            residual.map_or(Param::Address(0), |r| Param::Scratch(r.buf)),
            Param::Scratch(out.buf),
            Param::Word(narrow(x.rows)?),
            Param::Word(narrow(cout)?),
            Param::Word(narrow(x.cols)?),
            Param::Word(narrow(tout)?),
            Param::Word(narrow(kernel)?),
            Param::Word(narrow(c.dilation)?),
            Param::Word(narrow(pad)?),
            Param::Word(flags),
        ];
        if c.groups == 1 {
            params.push(Param::Word(slope.to_bits()));
            rec.push(
                Kernel::ConvTiled,
                vk::conv_tiled_launch_config(narrow(cout)?, narrow(tout)?),
                params,
            )?;
        } else {
            params.push(Param::Word(narrow(c.groups)?));
            params.push(Param::Word(slope.to_bits()));
            rec.push(
                Kernel::ConvGrouped,
                vk::per_channel_launch_config(narrow(cout)?, narrow(tout)?),
                params,
            )?;
        }
        Ok(out)
    }

    fn conv_transpose(&self, rec: &mut Recorder, x: Mat, scope: &str, slope: f32) -> R<Mat> {
        let c = self.conv_of(scope)?;
        let [cin, cout, kernel] = c.dims;
        if x.rows != cin || x.cols == 0 {
            return Err(invalid(format!(
                "{scope}: {} input channels, expected {cin}",
                x.rows
            )));
        }
        let tout = ((x.cols - 1) * c.stride + kernel)
            .checked_sub(2 * c.pad)
            .ok_or_else(|| invalid(format!("{scope}: a padding past the output")))?;
        let out = rec.mat(cout, tout);
        rec.push(
            Kernel::ConvTransposed,
            vk::conv_t_launch_config(
                narrow(cout)?,
                narrow(tout)?,
                narrow(c.stride)?,
                narrow(c.pad)?,
            ),
            vec![
                Param::Scratch(x.buf),
                Param::Address(c.weight.address()),
                Param::Address(c.bias.as_ref().map_or(0, DeviceBuffer::address)),
                Param::Scratch(out.buf),
                Param::Word(narrow(cin)?),
                Param::Word(narrow(cout)?),
                Param::Word(narrow(x.cols)?),
                Param::Word(narrow(tout)?),
                Param::Word(narrow(kernel)?),
                Param::Word(narrow(c.stride)?),
                Param::Word(narrow(c.pad)?),
                Param::Word(c.bias.as_ref().map_or(0, |_| vk::VITS_CONV_BIAS)),
                Param::Word(slope.to_bits()),
            ],
        )?;
        Ok(out)
    }

    fn layer_norm(&self, rec: &mut Recorder, x: Mat, prefix: &str) -> R<Mat> {
        let gamma = self.tensor(&format!("{prefix}.gamma"))?;
        let beta = self.tensor(&format!("{prefix}.beta"))?;
        let out = rec.mat(x.rows, x.cols);
        rec.push(
            Kernel::LayerNorm,
            vk::elementwise_launch_config(narrow(x.cols)?),
            vec![
                Param::Scratch(x.buf),
                gamma,
                beta,
                Param::Scratch(out.buf),
                Param::Word(narrow(x.rows)?),
                Param::Word(narrow(x.cols)?),
            ],
        )?;
        Ok(out)
    }

    fn unary_into(&self, rec: &mut Recorder, x: Mat, out: Mat, op: u32, a: f32, b: f32) -> R<()> {
        let n = narrow(x.len())?;
        rec.push(
            Kernel::Unary,
            vk::elementwise_launch_config(n),
            vec![
                Param::Scratch(x.buf),
                Param::Scratch(out.buf),
                Param::Word(n),
                Param::Word(op),
                Param::Word(a.to_bits()),
                Param::Word(b.to_bits()),
            ],
        )
    }

    fn unary(&self, rec: &mut Recorder, x: Mat, op: u32, a: f32, b: f32) -> R<Mat> {
        let out = rec.mat(x.rows, x.cols);
        self.unary_into(rec, x, out, op, a, b)?;
        Ok(out)
    }

    fn binary_into(&self, rec: &mut Recorder, x: Mat, y: Mat, out: Mat, op: u32) -> R<()> {
        if x.len() != y.len() || x.len() != out.len() {
            return Err(invalid("an elementwise step over tensors of other sizes"));
        }
        let n = narrow(x.len())?;
        rec.push(
            Kernel::Binary,
            vk::elementwise_launch_config(n),
            vec![
                Param::Scratch(x.buf),
                Param::Scratch(y.buf),
                Param::Scratch(out.buf),
                Param::Word(n),
                Param::Word(op),
            ],
        )
    }

    fn binary(&self, rec: &mut Recorder, x: Mat, y: Mat, op: u32) -> R<Mat> {
        let out = rec.mat(x.rows, x.cols);
        self.binary_into(rec, x, y, out, op)?;
        Ok(out)
    }

    fn encoder(&self, rec: &mut Recorder, ids: &[u32]) -> R<(Mat, Mat)> {
        let t = ids.len();
        let Geometry {
            hidden,
            heads,
            key_channels,
            window,
            layers,
            ..
        } = self.geometry;
        let ids_buf = rec.upload(bytes_of_u32(ids));
        let mut x = rec.mat(hidden, t);
        rec.push(
            Kernel::Embed,
            vk::elementwise_launch_config(narrow(hidden * t)?),
            vec![
                self.tensor("sid")?,
                Param::Scratch(ids_buf),
                Param::Scratch(x.buf),
                Param::Word(narrow(hidden)?),
                Param::Word(narrow(t)?),
                Param::Word((hidden as f32).sqrt().to_bits()),
            ],
        )?;
        for l in 0..layers {
            let prefix = format!("/enc_p/encoder/attn_layers.{l}");
            let q = self.conv(rec, x, &format!("{prefix}/conv_q"), false, 1.0, None)?;
            let k = self.conv(rec, x, &format!("{prefix}/conv_k"), false, 1.0, None)?;
            let v = self.conv(rec, x, &format!("{prefix}/conv_v"), false, 1.0, None)?;
            let context = rec.mat(hidden, t);
            rec.push(
                Kernel::Attention,
                Some(LaunchConfig {
                    grid: [narrow(t)?, narrow(heads)?, 1],
                    block: [128, 1, 1],
                    dynamic_shared_bytes: 0,
                }),
                vec![
                    Param::Scratch(q.buf),
                    Param::Scratch(k.buf),
                    Param::Scratch(v.buf),
                    self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_k"))?,
                    self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_v"))?,
                    Param::Scratch(context.buf),
                    Param::Word(narrow(t)?),
                    Param::Word(narrow(key_channels)?),
                    Param::Word(narrow(window)?),
                    Param::Word((key_channels as f32).sqrt().recip().to_bits()),
                ],
            )?;
            let sum = self.conv(
                rec,
                context,
                &format!("{prefix}/conv_o"),
                false,
                1.0,
                Some(x),
            )?;
            // `conv_o(context) + x`, the residual fused into the convolution (an IEEE sum is the same either way round)
            x = self.layer_norm(rec, sum, &format!("enc_p.encoder.norm_layers_1.{l}"))?;
            let f = format!("/enc_p/encoder/ffn_layers.{l}");
            let h = self.conv(rec, x, &format!("{f}/conv_1"), true, 1.0, None)?;
            let h = self.unary(rec, h, vk::VITS_RELU, 0.0, 0.0)?;
            let sum = self.conv(rec, h, &format!("{f}/conv_2"), true, 1.0, Some(x))?;
            x = self.layer_norm(rec, sum, &format!("enc_p.encoder.norm_layers_2.{l}"))?;
        }
        let stats = self.conv(rec, x, "/enc_p/proj", false, 1.0, None)?;
        Ok((x, stats))
    }

    fn dds(&self, rec: &mut Recorder, x: Mat, prefix: &str, g: Option<Mat>) -> R<Mat> {
        let dotted = prefix.replace('/', ".");
        let dotted = dotted.trim_start_matches('.').to_owned();
        let mut x = match g {
            Some(g) => self.binary(rec, x, g, 0)?,
            None => x,
        };
        for i in 0..3 {
            let y = self.conv(rec, x, &format!("{prefix}/convs_sep.{i}"), false, 1.0, None)?;
            let y = self.layer_norm(rec, y, &format!("{dotted}.norms_1.{i}"))?;
            let y = self.unary(rec, y, vk::VITS_GELU, 0.0, 0.0)?;
            let y = self.conv(rec, y, &format!("{prefix}/convs_1x1.{i}"), false, 1.0, None)?;
            let y = self.layer_norm(rec, y, &format!("{dotted}.norms_2.{i}"))?;
            let y = self.unary(rec, y, vk::VITS_GELU, 0.0, 0.0)?;
            x = self.binary(rec, x, y, 0)?;
        }
        Ok(x)
    }

    /// The duration predictor run backwards: `[1][time]` log durations.
    fn durations(&self, rec: &mut Recorder, x: Mat, noise_w: f32, draws: &[f32]) -> R<Mat> {
        let t = x.cols;
        let h = self.conv(rec, x, "/dp/pre", false, 1.0, None)?;
        let h = self.dds(rec, h, "/dp/convs", None)?;
        let h = self.conv(rec, h, "/dp/proj", false, 1.0, None)?;
        let scaled: Vec<f32> = draws.iter().map(|v| v * noise_w).collect();
        let z = Mat {
            buf: rec.upload(bytes_of_f32(&scaled)),
            rows: 2,
            cols: t,
        };
        let (mut z0, mut z1) = (z.rows_of(0, 1), z.rows_of(1, 1));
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
                    let [(m0, i0), (m1, i1)] = self.affine;
                    z0 = self.unary(rec, z0, vk::VITS_AFFINE, m0, i0)?;
                    z1 = self.unary(rec, z1, vk::VITS_AFFINE, m1, i1)?;
                }
                'f' => std::mem::swap(&mut z0, &mut z1),
                _ => {
                    let hh =
                        self.conv(rec, z0, &format!("/dp/flows.{index}/pre"), false, 1.0, None)?;
                    let hh = self.dds(rec, hh, &format!("/dp/flows.{index}/convs"), Some(h))?;
                    let hh = self.conv(
                        rec,
                        hh,
                        &format!("/dp/flows.{index}/proj"),
                        false,
                        1.0,
                        None,
                    )?;
                    let moved = rec.mat(1, t);
                    rec.push(
                        Kernel::Spline,
                        vk::elementwise_launch_config(narrow(t)?),
                        vec![
                            Param::Scratch(z1.buf),
                            Param::Scratch(hh.buf),
                            Param::Scratch(moved.buf),
                            Param::Word(narrow(t)?),
                            Param::Word(
                                (self.geometry.flow_filters as f32).sqrt().recip().to_bits(),
                            ),
                        ],
                    )?;
                    z1 = moved;
                }
            }
        }
        Ok(z0)
    }

    fn flow_reverse(&self, rec: &mut Recorder, z: Mat) -> R<Mat> {
        let frames = z.cols;
        let channels = z.rows;
        let half = channels / 2;
        let mut z = z;
        for i in (0..4).rev() {
            let flipped = rec.mat(channels, frames);
            let n = narrow(channels * frames)?;
            rec.push(
                Kernel::Flip,
                vk::elementwise_launch_config(n),
                vec![
                    Param::Scratch(z.buf),
                    Param::Scratch(flipped.buf),
                    Param::Word(narrow(channels)?),
                    Param::Word(narrow(frames)?),
                ],
            )?;
            let (x0, x1) = (flipped.rows_of(0, half), flipped.rows_of(half, half));
            let prefix = format!("/flow/flows.{}", 2 * i);
            let mut hidden = self.conv(rec, x0, &format!("{prefix}/pre"), false, 1.0, None)?;
            let mut skips: Option<Mat> = None;
            for layer in 0..4 {
                let input = self.conv(
                    rec,
                    hidden,
                    &format!("{prefix}/enc/in_layers.{layer}"),
                    false,
                    1.0,
                    None,
                )?;
                let acts = rec.mat(input.rows / 2, frames);
                let n = narrow(acts.len())?;
                rec.push(
                    Kernel::Gate,
                    vk::elementwise_launch_config(n),
                    vec![
                        Param::Scratch(input.buf),
                        Param::Scratch(acts.buf),
                        Param::Word(n),
                    ],
                )?;
                let rs = self.conv(
                    rec,
                    acts,
                    &format!("{prefix}/enc/res_skip_layers.{layer}"),
                    false,
                    1.0,
                    None,
                )?;
                let part = if layer < 3 {
                    hidden = self.binary(rec, hidden, rs.rows_of(0, hidden.rows), 0)?;
                    rs.rows_of(hidden.rows, hidden.rows)
                } else {
                    rs
                };
                skips = Some(match skips {
                    Some(sum) => self.binary(rec, sum, part, 0)?,
                    None => part,
                });
            }
            let skips = skips.ok_or_else(|| invalid("a flow with no layers"))?;
            let mean = self.conv(rec, skips, &format!("{prefix}/post"), false, 1.0, None)?;
            let next = rec.mat(channels, frames);
            self.unary_into(rec, x0, next.rows_of(0, half), vk::VITS_COPY, 0.0, 0.0)?;
            self.binary_into(rec, x1, mean, next.rows_of(half, half), 1)?;
            z = next;
        }
        Ok(z)
    }

    fn decoder(&self, rec: &mut Recorder, z: Mat) -> R<Mat> {
        let mut x = self.conv(rec, z, "/dec/conv_pre", false, 1.0, None)?;
        for i in 0..3 {
            x = self.conv_transpose(rec, x, &format!("/dec/ups.{i}"), 0.1)?;
            let mut sum: Option<Mat> = None;
            for j in 0..3 {
                let block = format!("/dec/resblocks.{}", i * 3 + j);
                let mut y = x;
                for c in 0..2 {
                    y = self.conv(rec, y, &format!("{block}/convs.{c}"), false, 0.1, Some(y))?;
                }
                sum = Some(match sum {
                    Some(total) => self.binary(rec, total, y, 0)?,
                    None => y,
                });
            }
            let total = sum.ok_or_else(|| invalid("a decoder stage with no blocks"))?;
            x = self.unary(rec, total, vk::VITS_DIVIDE, 3.0, 0.0)?;
        }
        let out = self.conv(rec, x, "/dec/conv_post", false, 0.01, None)?;
        self.unary(rec, out, vk::VITS_TANH, 0.0, 0.0)
    }

    /// Records run one: the encoder and the duration predictor (the log durations and the statistics kept).
    fn record_encode(&self, ids: &[u32], noise_w: f32, seed: u64) -> R<(Recorder, Mat, Mat)> {
        let mut rec = Recorder::new();
        let (hidden, stats) = self.encoder(&mut rec, ids)?;
        let draws = normals(seed, 0, 2 * ids.len());
        let logw = self.durations(&mut rec, hidden, noise_w, &draws)?;
        rec.keep(logw.buf);
        rec.keep(stats.buf);
        Ok((rec, logw, stats))
    }

    /// Records run two over the frame `index`: the prior, the flow backwards and the vocoder (the samples kept).
    fn record_decode(
        &self,
        stats: Param,
        t: usize,
        index: &[u32],
        noise_scale: f32,
        seed: u64,
        draw: bool,
    ) -> R<(Recorder, Mat)> {
        let frames = index.len();
        let channels = self.prior_channels()?;
        let mut rec = Recorder::new();
        let index_buf = rec.upload(bytes_of_u32(index));
        let draws = if draw {
            rec.upload(bytes_of_f32(&normals(seed, 1, channels * frames)))
        } else {
            rec.upload(vec![0; channels * frames * 4])
        };
        let prior = rec.mat(channels, frames);
        let n = narrow(channels * frames)?;
        rec.push(
            Kernel::Expand,
            vk::elementwise_launch_config(n),
            vec![
                stats,
                Param::Scratch(index_buf),
                Param::Scratch(draws),
                Param::Scratch(prior.buf),
                Param::Word(narrow(channels)?),
                Param::Word(narrow(t)?),
                Param::Word(narrow(frames)?),
                Param::Word(noise_scale.to_bits()),
            ],
        )?;
        let z = self.flow_reverse(&mut rec, prior)?;
        let audio = self.decoder(&mut rec, z)?;
        rec.keep(audio.buf);
        Ok((rec, audio))
    }

    /// The device bytes each run's scratch holds at `t` ids and `frames` frames, from their plans.
    fn planned_bytes(&self, t: usize, frames: usize) -> R<(usize, usize)> {
        let ids = vec![0_u32; t];
        let mut rec = Recorder::new();
        let (hidden, stats) = self.encoder(&mut rec, &ids)?;
        let logw = self.durations(&mut rec, hidden, 0.0, &vec![0.0; 2 * t])?;
        rec.keep(logw.buf);
        rec.keep(stats.buf);
        let (_, first) = rec.place();
        // run two's plan without its uploads' bytes: an index and draws of `frames`
        let channels = self.prior_channels()?;
        let mut two = Recorder::new();
        let index = two.alloc(frames);
        two.first[index.tensor] = 0;
        let draws = two.alloc(channels * frames);
        two.first[draws.tensor] = 0;
        let prior = two.mat(channels, frames);
        two.push(
            Kernel::Expand,
            vk::elementwise_launch_config(narrow(channels * frames)?),
            vec![
                Param::Address(0),
                Param::Scratch(index),
                Param::Scratch(draws),
                Param::Scratch(prior.buf),
            ],
        )?;
        let z = self.flow_reverse(&mut two, prior)?;
        let audio = self.decoder(&mut two, z)?;
        two.keep(audio.buf);
        let (_, second) = two.place();
        Ok((
            first.max(ALIGN_FLOATS).saturating_mul(4),
            second.max(ALIGN_FLOATS).saturating_mul(4),
        ))
    }

    /// Runs a recording on the stream over `scratch` and waits: its tensors' offsets.
    fn run(&self, rec: &Recorder, scratch: &DeviceBuffer, offsets: &[usize]) -> R<()> {
        for (tensor, bytes) in &rec.uploads {
            scratch
                .view(offsets[*tensor] * 4, bytes.len())
                .map_err(fail)?
                .write(bytes)
                .map_err(fail)?;
        }
        let base = scratch.address();
        for op in &rec.ops {
            let args: Vec<Arg<'_>> = op
                .params
                .iter()
                .map(|param| match param {
                    Param::Scratch(buf) => {
                        Arg::U64(base + ((offsets[buf.tensor] + buf.offset) * 4) as u64)
                    }
                    Param::Address(address) => Arg::U64(*address),
                    Param::Word(word) => Arg::U32(*word),
                })
                .collect();
            self.kernels
                .get(op.kernel)?
                .launch(
                    op.launch.grid,
                    op.launch.block,
                    op.launch.dynamic_shared_bytes,
                    &args,
                    Some(&self.stream),
                )
                .map_err(fail)?;
        }
        self.stream.synchronize().map_err(fail)
    }

    fn read(scratch: &DeviceBuffer, offsets: &[usize], buf: Buf, into: &mut [f32]) -> R<()> {
        if into.len() != buf.floats {
            return Err(invalid("a read of another length than the tensor's"));
        }
        let mut bytes = vec![0_u8; buf.floats * 4];
        scratch
            .view((offsets[buf.tensor] + buf.offset) * 4, bytes.len())
            .map_err(fail)?
            .read(&mut bytes)
            .map_err(fail)?;
        for (value, word) in into.iter_mut().zip(bytes.chunks_exact(4)) {
            *value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        }
        Ok(())
    }

    /// **Synthesises `ids`** with `scales = [noise, length, noise_w]` into `out`: the samples written, `frames * hop`.
    /// The durations are clamped to the voice's frame bound on the integer count before the length regulator; a
    /// destination shorter than the samples is refused after the durations are known and before run two.
    pub(crate) fn synthesize(
        &mut self,
        ids: &[u32],
        scales: [f32; 3],
        seed: u64,
        out: &mut [f32],
    ) -> R<usize> {
        let t = ids.len();
        if t == 0
            || t > NVIDIA_VOICE_MAX_IDS as usize
            || ids.iter().any(|id| *id >= self.facts.id_count)
        {
            return Err(invalid("a phoneme sequence this voice does not run"));
        }
        let [noise_scale, length_scale, noise_w] = scales;
        let (one, logw, stats) = self.record_encode(ids, noise_w, seed)?;
        let (offsets_one, peak_one) = one.place();
        let card = Arc::clone(&self.card);
        let mut encode_scratch = std::mem::take(&mut self.encode_scratch);
        let mut decode_scratch = std::mem::take(&mut self.decode_scratch);
        let result = (|| -> R<usize> {
            let scratch_one = encode_scratch.ensure(&card, peak_one)?;
            self.run(&one, scratch_one, &offsets_one)?;
            let mut log_durations = vec![0.0_f32; t];
            Self::read(scratch_one, &offsets_one, logw.buf, &mut log_durations)?;
            let index = frame_tokens(&widths(
                &log_durations,
                length_scale,
                self.facts.max_frames_per_id as usize,
            ));
            let samples = index.len() * self.facts.hop as usize;
            if out.len() < samples {
                return Err(invalid("the destination is smaller than the samples"));
            }
            let stats_at = scratch_one.address()
                + ((offsets_one[stats.buf.tensor] + stats.buf.offset) * 4) as u64;
            let (two, audio) = self.record_decode(
                Param::Address(stats_at),
                t,
                &index,
                noise_scale,
                seed,
                noise_scale != 0.0,
            )?;
            if audio.len() != samples {
                return Err(invalid(
                    "a vocoder that answered another length than frames times hop",
                ));
            }
            let (offsets_two, peak_two) = two.place();
            let scratch_two = decode_scratch.ensure(&card, peak_two)?;
            self.run(&two, scratch_two, &offsets_two)?;
            Self::read(scratch_two, &offsets_two, audio.buf, &mut out[..samples])?;
            Ok(samples)
        })();
        self.encode_scratch = encode_scratch;
        self.decode_scratch = decode_scratch;
        result
    }
}

#[cfg(test)]
#[path = "piper_tests.rs"]
mod tests;
