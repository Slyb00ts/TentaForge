// =============================================================================
// File: piper.rs
// Description: A Piper VITS voice on one AMD card (TF-P02-082, ABI 35 group 34, ADR-0016 amendment of 2026-11-01): the six VITS programs' dispatch road (own code buffer, queue, signal and argument arena), their argument blocks, the host reordering of the convolution weights, and the voice itself — the text encoder, the stochastic duration predictor, the coupling flow and the HiFi-GAN vocoder in two runs around the one host step (durations to frames).
// Example: let mut voice = AmdVoice::from_resident(&context, &metadata, &constants)?; let n = voice.synthesize(&ids, [0.667, 1.0, 0.8], 7, &mut out)?;
// =============================================================================

//! **Two runs, one queue.** A request records its dispatches into a list whose every intermediate
//! tensor is a range of one scratch buffer on the card; the ranges are placed by the tensors'
//! lifetimes, so a run holds only what is live at once. The tensors the host writes (the ids, the
//! noise, the frame index) and reads (the log durations, the samples) live in one host buffer of
//! the run instead, so neither crosses the bus twice. Run one is the text encoder and the duration
//! predictor; the host reads the log durations, clamps them to the voice's frame bound on the
//! integer count (`tenta_tts::plan::widths`) and expands them to the frame index; run two is the
//! prior sample, the flow backwards and the vocoder.
//!
//! **Numerics.** Every activation and weight is `f32`; the programs (`kernel-forge`'s
//! `kernels::vits`) add in the CPU voice's order, rounding for rounding, and compute `exp`, `tanh`,
//! `ln` and `erf` by the contract's binary64 definitions (`tenta-numerics`). The CPU references of
//! this file's tests repeat each program exactly. The noise is drawn on the host by
//! `tenta_tts::noise` (Philox-4x32-10 keyed by seed, stream and element: stream 0 the duration
//! flow's `2 t` normals, stream 1 the prior's `channels × frames`), so a launch geometry cannot
//! change a bit. The schedule follows the NVIDIA engine step for step; the leaky ReLU before a
//! convolution and the residual after it are fused into the convolution, which answers the unfused
//! chain's bits.

use std::collections::BTreeMap;
use std::io;
use std::time::Duration;

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::Emitter;
use crate::emitter::graph_program::{Divisor, GRAPH_ELEMENT_LIMIT};
use crate::emitter::vits_program::{
    VITS_ATTENTION_MAX_KEY_CHANNELS, VITS_ATTENTION_MAX_TOKENS, VITS_CODE_BYTES, VITS_CONV_BIAS,
    VITS_CONV_RESIDUAL, VITS_CONV_SLOPE, VITS_CONV_STEPS, VITS_CONV_TILE, VITS_MODULE_BYTES,
    VITS_OP_ADD, VITS_OP_AFFINE, VITS_OP_COPY, VITS_OP_DIVIDE, VITS_OP_EMBED, VITS_OP_EXPAND,
    VITS_OP_FLIP, VITS_OP_GATE, VITS_OP_GELU, VITS_OP_RELU, VITS_OP_SUB, VITS_OP_TANH, VitsKernel,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use tenta_tts::plan::{frame_tokens, widths};
use tenta_tts::weights::{ConvSpec, PiperWeights};

/// The longest id sequence one request may carry (the attention holds up to
/// [`VITS_ATTENTION_MAX_TOKENS`] scores).
pub(crate) const AMD_VOICE_MAX_IDS: u32 = 512;
/// The length scales a request may carry: a quarter to four times the voice's natural pace.
pub(crate) const AMD_LENGTH_SCALE_MIN: f32 = 0.25;
pub(crate) const AMD_LENGTH_SCALE_MAX: f32 = 4.0;
/// Scratch ranges are placed on 64-float (256-byte) boundaries.
const ALIGN_FLOATS: usize = 64;
/// Bytes one dispatch's argument block is given in the arena.
const KERNARG_SLOT: usize = 128;
/// Dispatches the arena holds before a chain is flushed in parts.
const KERNARG_SLOTS: usize = 2048;
/// How long one submission may run before it is reported lost.
const DEADLINE: Duration = Duration::from_secs(120);
/// Normals drawn per host thread before the draw is split across threads.
const NORMALS_PER_THREAD: usize = 1 << 16;

const _: () = assert!(2 * AMD_VOICE_MAX_IDS <= VITS_ATTENTION_MAX_TOKENS);

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("piper voice: {}", what.into()),
    )
}

/// **A value of the request no kernel word holds** (`piper voice: {value} does not fit a kernel
/// word`): the caller's own input, carried typed inside the `io::Error` (kind invalid input) so the
/// plugin tells it from the engine's other refusals by its type, never by its words
/// (`plugin::voice`'s `synthesis_refusal`: its sentence says "does not fit", which the word rules
/// read as memory).
#[derive(Debug)]
pub(crate) struct KernelWordPast {
    value: usize,
}

impl std::fmt::Display for KernelWordPast {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "piper voice: {} does not fit a kernel word",
            self.value
        )
    }
}

impl std::error::Error for KernelWordPast {}

impl KernelWordPast {
    /// The refusal of `value` as the engine raises it: kind invalid input, this type inside.
    pub(crate) fn error(value: usize) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, Self { value })
    }
}

fn word(value: usize) -> io::Result<u32> {
    if value as u64 >= GRAPH_ELEMENT_LIMIT {
        return Err(invalid(format!(
            "{value} is past a program's 32-bit offsets"
        )));
    }
    u32::try_from(value).map_err(|_| KernelWordPast::error(value))
}

fn divisor(value: usize) -> io::Result<[u32; 3]> {
    Divisor::new(word(value)?)
        .map(Divisor::words)
        .map_err(|error| invalid(format!("{error:?}")))
}

// ---- the dispatch road ----------------------------------------------------------------------------

/// **The VITS dispatch road**: the six programs' code, a queue, its signal and the argument arena
/// of one voice on one card.
pub(crate) struct VitsRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    _code: MemoryBuffer,
    descriptors: [u64; VitsKernel::COUNT],
    kernargs: MemoryBuffer,
    pending: Vec<(VitsKernel, u32, usize)>,
    /// **The checks' per-dispatch profile**: when set, every push is flushed alone and its wall
    /// time added to its program's entry. Test builds only.
    #[cfg(test)]
    pub(crate) profile: Option<BTreeMap<(VitsKernel, u32), (u32, f64)>>,
}

impl VitsRunner {
    /// Emits the six programs into a code buffer of their own on `context`'s card and opens a queue.
    ///
    /// # Errors
    /// An emitter refusal or a device allocation or queue refusal.
    pub(crate) fn open(context: &NativeContext) -> io::Result<Self> {
        let mut code = MemoryBuffer::allocate(context, VITS_CODE_BYTES, MemoryKind::DeviceCode)?;
        code.zero()?;
        let mut descriptors = [0_u64; VitsKernel::COUNT];
        for kernel in VitsKernel::ALL {
            let module = kernel
                .build(Emitter::gfx1201())
                .map_err(|error| io::Error::other(format!("{kernel:?}: {error:?}")))?;
            let base = VITS_MODULE_BYTES * kernel.index() as u64;
            code.write(
                usize::try_from(base).map_err(io::Error::other)?,
                &module.image,
            )?;
            descriptors[kernel.index()] = code.va() + base + module.descriptor_offset;
        }
        let mut kernargs = MemoryBuffer::allocate(
            context,
            (KERNARG_SLOT * KERNARG_SLOTS) as u64,
            MemoryKind::HostData,
        )?;
        kernargs.zero()?;
        let queue = NativeQueue::create(context)?;
        let signal = queue.create_signal()?;
        Ok(Self {
            queue,
            signal,
            _code: code,
            descriptors,
            kernargs,
            pending: Vec::new(),
            #[cfg(test)]
            profile: None,
        })
    }

    /// The bytes this runner holds on the card and in host memory: code and arguments.
    pub(crate) const fn bytes() -> (u64, u64) {
        (VITS_CODE_BYTES, (KERNARG_SLOT * KERNARG_SLOTS) as u64)
    }

    /// Queues one dispatch of `workgroups` workgroups reading `args`; every dispatch waits for the
    /// one before it.
    ///
    /// # Errors
    /// An argument block of another length than the program reads, no workgroup, a grid past its
    /// width, or a refusal of the flush a full arena makes.
    pub(crate) fn push(
        &mut self,
        kernel: VitsKernel,
        workgroups: u32,
        args: &[u8],
    ) -> io::Result<()> {
        admit_dispatch(kernel, workgroups, args)?;
        if self.pending.len() == KERNARG_SLOTS {
            self.flush()?;
        }
        let slot = self.pending.len();
        self.kernargs.write(slot * KERNARG_SLOT, args)?;
        self.pending.push((kernel, workgroups, slot));
        #[cfg(test)]
        if self.profile.is_some() {
            let began = std::time::Instant::now();
            self.flush()?;
            let seconds = began.elapsed().as_secs_f64();
            if let Some(entry) = self.profile.as_mut() {
                let cell = entry.entry((kernel, workgroups)).or_insert((0, 0.0));
                cell.0 += 1;
                cell.1 += seconds;
            }
        }
        Ok(())
    }

    /// Forgets every queued dispatch.
    pub(crate) fn discard(&mut self) {
        self.pending.clear();
    }

    /// Submits every queued dispatch as one chain and waits for it.
    ///
    /// # Errors
    /// A packet the queue refuses, or a chain that faults or outlives [`DEADLINE`].
    pub(crate) fn flush(&mut self) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        self.signal.arm()?;
        let last = pending.len() - 1;
        let mut submitted = None;
        for (position, (kernel, workgroups, slot)) in pending.iter().copied().enumerate() {
            let threads = kernel.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [workgroups * u32::from(threads), 1, 1],
                self.descriptors[kernel.index()],
                self.kernargs.va() + (slot * KERNARG_SLOT) as u64,
                if position == last {
                    self.signal.va()
                } else {
                    0
                },
            )
            .map_err(|error| io::Error::other(format!("a VITS packet: {error:?}")))?;
            let acquire = if position == 0 {
                FenceScope::System
            } else {
                FenceScope::Agent
            };
            let release = if position == last {
                FenceScope::System
            } else {
                FenceScope::Agent
            };
            let mut packet = packet.with_fence_scopes(acquire, release);
            packet.group_segment_size = kernel.group_segment();
            submitted = Some(self.queue.publish_deferred(packet)?);
        }
        let Some(submitted) = submitted else {
            return Ok(());
        };
        self.queue.commit_deferred(submitted)?;
        self.queue
            .wait_completion(&self.signal, submitted, DEADLINE)
    }
}

/// **Whether a dispatch of `workgroups` workgroups reading `args` is one `kernel` runs**: its own
/// argument block's length, at least one workgroup, and a grid whose threads a word holds. What
/// [`VitsRunner::push`] checks before it queues anything; pure, so every refusal is reached
/// without a card.
///
/// # Errors
/// An argument block of another length, no workgroup, or a grid past its width.
pub(crate) fn admit_dispatch(kernel: VitsKernel, workgroups: u32, args: &[u8]) -> io::Result<()> {
    if args.len() != usize::from(kernel.kernarg_bytes()) || workgroups == 0 {
        return Err(invalid("a VITS dispatch of another argument block"));
    }
    if workgroups
        .checked_mul(u32::from(kernel.threads()))
        .is_none()
    {
        return Err(invalid("a VITS dispatch past the grid's width"));
    }
    Ok(())
}

// ---- argument blocks --------------------------------------------------------------------------------

/// One argument of a recorded dispatch's block, in the order the block lays them out: every
/// pointer first (eight bytes each), then every word (four bytes each), zero-padded to the
/// program's block.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Param {
    /// A range of this run's scratch or host buffer.
    Tensor(Buf),
    /// A device address held elsewhere (a weight, or the previous run's kept tensor); zero for a
    /// pointer the program does not read.
    Address(u64),
}

/// The argument block of `kernel` over resolved `pointers` and `words`.
///
/// # Errors
/// More arguments than the block holds.
pub(crate) fn block(kernel: VitsKernel, pointers: &[u64], words: &[u32]) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(usize::from(kernel.kernarg_bytes()));
    for pointer in pointers {
        bytes.extend_from_slice(&pointer.to_le_bytes());
    }
    for value in words {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    if bytes.len() > usize::from(kernel.kernarg_bytes()) {
        return Err(invalid(format!(
            "{kernel:?}: an argument block past its bytes"
        )));
    }
    bytes.resize(usize::from(kernel.kernarg_bytes()), 0);
    Ok(bytes)
}

/// What a forward convolution is, besides its tensors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VitsConvShape {
    pub cin: usize,
    pub cout: usize,
    pub tin: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub pad: usize,
    pub groups: usize,
}

impl VitsConvShape {
    pub(crate) const fn per_group_in(&self) -> usize {
        self.cin / self.groups
    }

    pub(crate) const fn per_group_out(&self) -> usize {
        self.cout / self.groups
    }

    /// The transposed weight's row: a group's output channels, padded to the tile.
    pub(crate) const fn row(&self) -> usize {
        self.per_group_out()
            .next_multiple_of(VITS_CONV_TILE as usize)
    }

    /// `Tout = Tin + 2 pad − dilation (K − 1)`.
    pub(crate) fn tout(&self) -> io::Result<usize> {
        (self.tin + 2 * self.pad)
            .checked_sub(self.dilation * (self.kernel - 1))
            .filter(|tout| *tout > 0)
            .ok_or_else(|| invalid("a convolution's input shorter than its kernel"))
    }

    fn admit(&self) -> io::Result<()> {
        if self.groups == 0
            || self.cin == 0
            || self.cout == 0
            || self.kernel == 0
            || self.dilation == 0
            || self.tin == 0
            || !self.cin.is_multiple_of(self.groups)
            || !self.cout.is_multiple_of(self.groups)
        {
            return Err(invalid("a convolution of another shape"));
        }
        Ok(())
    }

    /// The words of `vits-conv`'s block (after its five pointers) and its workgroups.
    ///
    /// # Errors
    /// A shape the program does not compute, or a count past its 32-bit offsets.
    pub(crate) fn words(&self, flags: u32, slope: f32) -> io::Result<(Vec<u32>, u32)> {
        self.admit()?;
        let tout = self.tout()?;
        let per_out = self.per_group_out();
        let tiles = per_out.div_ceil(VITS_CONV_TILE as usize);
        let blocks = tout.div_ceil(VITS_CONV_STEPS as usize);
        for extent in [
            self.cin * self.tin,
            self.cout * tout,
            self.cin * self.kernel * self.row(),
            self.cout + VITS_CONV_TILE as usize,
            self.tin + 2 * self.pad + VITS_CONV_STEPS as usize,
            tout + VITS_CONV_STEPS as usize,
        ] {
            word(extent)?;
        }
        let groups_tiles = self.groups * tiles;
        let workgroups = word(groups_tiles.saturating_mul(blocks))?;
        let [_, block_magic, block_shift] = divisor(blocks)?;
        let [_, tile_magic, tile_shift] = divisor(tiles)?;
        Ok((
            vec![
                word(self.per_group_in())?,
                word(self.cout)?,
                word(self.tin)?,
                word(tout)?,
                word(self.kernel)?,
                word(self.dilation)?,
                word(self.pad)?,
                flags,
                slope.to_bits(),
                word(per_out)?,
                word(self.row())?,
                word(tiles)?,
                word(blocks)?,
                block_magic,
                block_shift,
                tile_magic,
                tile_shift,
            ],
            workgroups,
        ))
    }
}

/// What a transposed convolution is, besides its tensors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VitsConvTransposeShape {
    pub cin: usize,
    pub cout: usize,
    pub tin: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
}

impl VitsConvTransposeShape {
    pub(crate) const fn row(&self) -> usize {
        self.cout.next_multiple_of(VITS_CONV_TILE as usize)
    }

    /// `Tout = (Tin − 1) · stride + K − 2 pad`.
    pub(crate) fn tout(&self) -> io::Result<usize> {
        if self.tin == 0 || self.stride == 0 || self.kernel == 0 {
            return Err(invalid("a transposed convolution of another shape"));
        }
        ((self.tin - 1) * self.stride + self.kernel)
            .checked_sub(2 * self.pad)
            .filter(|tout| *tout > 0)
            .ok_or_else(|| invalid("a transposed convolution's padding past its output"))
    }

    /// The words of `vits-conv-transpose`'s block (after its four pointers) and its workgroups.
    ///
    /// # Errors
    /// A shape the program does not compute, or a count past its 32-bit offsets.
    pub(crate) fn words(&self, flags: u32, slope: f32) -> io::Result<(Vec<u32>, u32)> {
        if self.cin == 0 || self.cout == 0 {
            return Err(invalid("a transposed convolution of another shape"));
        }
        let tout = self.tout()?;
        let tiles = self.cout.div_ceil(VITS_CONV_TILE as usize);
        let phases = (tout + self.pad).div_ceil(self.stride);
        let blocks = phases.div_ceil(VITS_CONV_STEPS as usize);
        for extent in [
            self.cin * self.tin,
            self.cout * tout,
            self.cin * self.kernel * self.row(),
            self.cout + VITS_CONV_TILE as usize,
            (blocks * VITS_CONV_STEPS as usize) * self.stride + self.stride,
        ] {
            word(extent)?;
        }
        let workgroups = word(
            tiles
                .checked_mul(self.stride)
                .and_then(|n| n.checked_mul(blocks))
                .unwrap_or(usize::MAX),
        )?;
        let [_, block_magic, block_shift] = divisor(blocks)?;
        let [_, stride_magic, stride_shift] = divisor(self.stride)?;
        Ok((
            vec![
                word(self.cin)?,
                word(self.cout)?,
                word(self.tin)?,
                word(tout)?,
                word(self.kernel)?,
                word(self.stride)?,
                word(self.pad)?,
                flags,
                slope.to_bits(),
                word(self.row())?,
                word(tiles)?,
                word(blocks)?,
                block_magic,
                block_shift,
                stride_magic,
                stride_shift,
            ],
            workgroups,
        ))
    }
}

/// The workgroups of a flat program over `count` elements.
fn flat_workgroups(count: usize) -> io::Result<u32> {
    word(count)?;
    word(count.div_ceil(usize::from(crate::emitter::vits_program::VITS_FLAT_THREADS)))
}

/// The words of `vits-layer-norm`'s block and its workgroups: `rows` channels by `cols` steps.
///
/// # Errors
/// A count past the program's offsets.
pub(crate) fn layer_norm_words(rows: usize, cols: usize) -> io::Result<(Vec<u32>, u32)> {
    if rows == 0 || cols == 0 {
        return Err(invalid("a LayerNorm over nothing"));
    }
    word(rows * cols)?;
    Ok((
        vec![
            word(rows)?,
            word(cols)?,
            (rows as f32).to_bits(),
            1.0e-5_f32.to_bits(),
        ],
        flat_workgroups(cols)?,
    ))
}

/// The words of `vits-attention`'s block (after its six pointers) and its workgroups.
///
/// # Errors
/// More tokens or wider heads than the program holds.
pub(crate) fn attention_words(
    tokens: usize,
    key_channels: usize,
    window: usize,
    heads: usize,
) -> io::Result<(Vec<u32>, u32)> {
    if tokens == 0
        || tokens > VITS_ATTENTION_MAX_TOKENS as usize
        || key_channels == 0
        || key_channels > VITS_ATTENTION_MAX_KEY_CHANNELS as usize
        || !key_channels.is_multiple_of(4)
        || heads == 0
    {
        return Err(invalid("an attention the program does not hold"));
    }
    word(heads * key_channels * tokens)?;
    let [_, magic, shift] = divisor(tokens)?;
    Ok((
        vec![
            word(tokens)?,
            word(key_channels)?,
            word(window)?,
            (key_channels as f32).sqrt().recip().to_bits(),
            magic,
            shift,
        ],
        word(heads * tokens)?,
    ))
}

/// The derivative's softplus argument at the spline's ends: the CPU voice's
/// `ln(e^(1 − 10⁻³) − 1)`, in `f32` with the platform's `exp` and `ln`, as it computes it.
pub(crate) fn spline_boundary() -> f32 {
    ((1.0_f32 - 1.0e-3).exp() - 1.0).ln()
}

/// The words of `vits-spline`'s block (after its three pointers) and its workgroups.
///
/// # Errors
/// A count past the program's offsets.
pub(crate) fn spline_words(tokens: usize, filters: usize) -> io::Result<(Vec<u32>, u32)> {
    word(29 * tokens)?;
    Ok((
        vec![
            word(tokens)?,
            (filters as f32).sqrt().recip().to_bits(),
            spline_boundary().to_bits(),
        ],
        flat_workgroups(tokens)?,
    ))
}

// ---- the weights' host reordering ------------------------------------------------------------------

/// A forward convolution's weight `[M][C/g][K]` reordered to `[g][C/g][K][row]`, the row a group's
/// output channels zero-padded to [`VITS_CONV_TILE`], so a tap of a tile is one scalar load.
pub(crate) fn conv_rows(weight: &[f32], shape: &VitsConvShape) -> io::Result<Vec<f32>> {
    shape.admit()?;
    let (per_in, per_out, k, row) = (
        shape.per_group_in(),
        shape.per_group_out(),
        shape.kernel,
        shape.row(),
    );
    if weight.len() != shape.cout * per_in * k {
        return Err(invalid("a convolution weight of another size"));
    }
    let mut rows = vec![0.0_f32; shape.groups * per_in * k * row];
    for g in 0..shape.groups {
        for o in 0..per_out {
            let co = g * per_out + o;
            for ci in 0..per_in {
                for tap in 0..k {
                    rows[((g * per_in + ci) * k + tap) * row + o] =
                        weight[(co * per_in + ci) * k + tap];
                }
            }
        }
    }
    Ok(rows)
}

/// A transposed convolution's weight `[C][M][K]` reordered to `[C][K][row]`.
pub(crate) fn conv_transpose_rows(
    weight: &[f32],
    shape: &VitsConvTransposeShape,
) -> io::Result<Vec<f32>> {
    let (k, row) = (shape.kernel, shape.row());
    if weight.len() != shape.cin * shape.cout * k {
        return Err(invalid("a transposed convolution weight of another size"));
    }
    let mut rows = vec![0.0_f32; shape.cin * k * row];
    for ci in 0..shape.cin {
        for co in 0..shape.cout {
            for tap in 0..k {
                rows[(ci * k + tap) * row + co] = weight[(ci * shape.cout + co) * k + tap];
            }
        }
    }
    Ok(rows)
}

/// A bias padded with [`VITS_CONV_TILE`] zeros, so a tile's sixteen-wide load stays inside it.
pub(crate) fn padded_bias(bias: &[f32]) -> Vec<f32> {
    let mut padded = bias.to_vec();
    padded.resize(bias.len() + VITS_CONV_TILE as usize, 0.0);
    padded
}

// ---- the recording -------------------------------------------------------------------------------

/// A float range of one tensor of a run.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Buf {
    tensor: usize,
    offset: usize,
    floats: usize,
}

/// A `[rows][cols]` tensor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VoicePlane {
    buf: Buf,
    rows: usize,
    cols: usize,
}

impl VoicePlane {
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

struct Op {
    kernel: VitsKernel,
    workgroups: u32,
    pointers: Vec<Param>,
    words: Vec<u32>,
}

/// One run's recording: its tensors (float counts, lifetimes, which buffer), its uploads and its
/// dispatches.
struct Recorder {
    floats: Vec<usize>,
    first: Vec<usize>,
    last: Vec<usize>,
    host: Vec<bool>,
    uploads: Vec<(usize, Vec<u8>)>,
    ops: Vec<Op>,
}

/// Where a run's tensors are: each tensor's offset (floats) in its buffer, the scratch's peak and
/// the host buffer's length.
struct RunLayout {
    offsets: Vec<usize>,
    scratch: usize,
    host: usize,
}

impl Recorder {
    const fn new() -> Self {
        Self {
            floats: Vec::new(),
            first: Vec::new(),
            last: Vec::new(),
            host: Vec::new(),
            uploads: Vec::new(),
            ops: Vec::new(),
        }
    }

    fn alloc_in(&mut self, floats: usize, host: bool) -> Buf {
        self.floats.push(floats.max(1));
        self.first.push(usize::MAX);
        self.last.push(0);
        self.host.push(host);
        Buf {
            tensor: self.floats.len() - 1,
            offset: 0,
            floats,
        }
    }

    fn mat(&mut self, rows: usize, cols: usize) -> VoicePlane {
        VoicePlane {
            buf: self.alloc_in(rows * cols, false),
            rows,
            cols,
        }
    }

    /// A tensor the host reads after the run, in the host buffer.
    fn host_mat(&mut self, rows: usize, cols: usize) -> VoicePlane {
        VoicePlane {
            buf: self.alloc_in(rows * cols, true),
            rows,
            cols,
        }
    }

    /// A tensor the host writes before the run, in the host buffer.
    fn upload(&mut self, bytes: Vec<u8>) -> Buf {
        let buf = self.alloc_in(bytes.len() / 4, true);
        self.uploads.push((buf.tensor, bytes));
        buf
    }

    /// A scratch tensor the next run reads: live to the end.
    fn keep(&mut self, buf: Buf) {
        self.last[buf.tensor] = usize::MAX;
    }

    fn push(&mut self, kernel: VitsKernel, workgroups: u32, pointers: Vec<Param>, words: Vec<u32>) {
        let at = self.ops.len();
        for param in &pointers {
            if let Param::Tensor(buf) = param {
                let first = &mut self.first[buf.tensor];
                *first = (*first).min(at);
                let last = &mut self.last[buf.tensor];
                *last = (*last).max(at);
            }
        }
        self.ops.push(Op {
            kernel,
            workgroups,
            pointers,
            words,
        });
    }

    /// **Places every scratch tensor by its lifetime** (a range is free again after the last
    /// dispatch that reads it), and every host tensor one after another.
    fn place(&self) -> RunLayout {
        let mut offsets = vec![0; self.floats.len()];
        let mut host = 0;
        for ((offset, floats), in_host) in offsets.iter_mut().zip(&self.floats).zip(&self.host) {
            if *in_host {
                *offset = host;
                host += floats.next_multiple_of(ALIGN_FLOATS);
            }
        }
        let mut order: Vec<usize> = (0..self.floats.len())
            .filter(|t| !self.host[*t] && self.first[*t] != usize::MAX)
            .collect();
        order.sort_by_key(|t| (self.first[*t], *t));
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
        RunLayout {
            offsets,
            scratch: peak,
            host,
        }
    }
}

/// One buffer a run grows to the largest run seen, never past `cap` (its plan's bytes at the
/// largest request, what the working set declares).
struct Grown {
    buffer: Option<MemoryBuffer>,
    /// The bytes `buffer` holds.
    held: usize,
    cap: usize,
    kind: MemoryKind,
}

impl Grown {
    const fn new(kind: MemoryKind) -> Self {
        Self {
            buffer: None,
            held: 0,
            cap: usize::MAX,
            kind,
        }
    }

    fn ensure(&mut self, context: &NativeContext, floats: usize) -> io::Result<&mut MemoryBuffer> {
        let bytes = floats.max(ALIGN_FLOATS) * 4;
        if self.buffer.is_none() || self.held < bytes {
            // a quarter more than asked (within the declared bound), so a slightly longer request
            // does not pay another allocation
            let grown = bytes
                .saturating_add(bytes / 4)
                .min(self.cap.max(bytes))
                .next_multiple_of(4096);
            self.buffer = None;
            self.held = 0;
            self.buffer = Some(MemoryBuffer::allocate(context, grown as u64, self.kind)?);
            self.held = grown;
        }
        self.buffer
            .as_mut()
            .ok_or_else(|| invalid("a buffer that was not allocated"))
    }
}

// ---- the voice ---------------------------------------------------------------------------------

/// What a resident voice is, as `get_voice` states it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AmdVoiceFacts {
    pub(crate) sample_rate: u32,
    pub(crate) id_count: u32,
    pub(crate) max_frames_per_id: u32,
    pub(crate) hop: u32,
    pub(crate) noise_scale: f32,
    pub(crate) length_scale: f32,
    pub(crate) noise_w: f32,
    /// The card bytes of both runs' scratch at [`AMD_VOICE_MAX_IDS`] ids of `max_frames_per_id`
    /// frames, from the plan, and the voice's weights and code.
    pub(crate) working_set_bytes: u64,
}

/// The VITS geometry of a voice, read off its own tensors (as the NVIDIA engine reads it).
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
    fn of(weights: &PiperWeights) -> io::Result<Self> {
        let dims = |name: &str| -> io::Result<&[usize]> {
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
            || key_channels > VITS_ATTENTION_MAX_KEY_CHANNELS as usize
            || !key_channels.is_multiple_of(4)
        {
            return Err(invalid("a VITS geometry the programs do not compute"));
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

/// A convolution's resident weights: their addresses in the arena and the shape.
#[derive(Clone, Copy, Debug)]
struct Conv {
    weight: u64,
    bias: Option<u64>,
    dims: [usize; 3],
    dilation: usize,
    pad: usize,
    stride: usize,
    groups: usize,
    transposed: bool,
}

/// **A Piper voice resident on one AMD card.**
pub(crate) struct AmdVoice {
    context: NativeContext,
    runner: VitsRunner,
    _arena: MemoryBuffer,
    arena_bytes: u64,
    convs: BTreeMap<String, Conv>,
    tensors: BTreeMap<String, u64>,
    /// The duration flow's per-row constants: subtract `.0`, multiply by `.1`.
    affine: [(f32, f32); 2],
    facts: AmdVoiceFacts,
    geometry: Geometry,
    encode_scratch: Grown,
    decode_scratch: Grown,
    encode_host: Grown,
    decode_host: Grown,
}

// SAFETY: the argument `unsafe impl Send for ResidentEngine` makes for a mapped KFD allocation —
// the mappings of the arena, the scratch and host buffers, the code and the argument arena, the
// queue's ring and doorbell, the KFD handles and file descriptors behind them belong to the
// process, not to the thread that made them. A voice is reached only through the mutex of its
// `LoadedVoice` cell, so no two threads hold one at the same time.
unsafe impl Send for AmdVoice {}

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `count` normals of `stream` under `seed`, drawn on several host threads past
/// [`NORMALS_PER_THREAD`].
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

impl AmdVoice {
    /// **Cuts the voice `metadata` describes over `constants`**, the bytes of the sealed constants
    /// span: every tensor by its own name, every convolution by the voice block's table, reordered
    /// and uploaded once into one arena on `context`'s card.
    ///
    /// # Errors
    /// A voice block or a geometry the programs do not compute, or the card's refusal.
    pub(crate) fn from_resident(
        context: &NativeContext,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        constants: &[u8],
    ) -> io::Result<Self> {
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
        let mut voice = Self::from_weights(context, &weights)?;
        voice.facts = AmdVoiceFacts {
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
        voice.plan_bounds()?;
        Ok(voice)
    }

    /// The voice over `weights` (the facts are the caller's to set): the runner opened, every
    /// convolution reordered and every read tensor uploaded into one arena.
    ///
    /// # Errors
    /// A geometry the programs do not compute, or the card's refusal.
    pub(crate) fn from_weights(
        context: &NativeContext,
        weights: &PiperWeights,
    ) -> io::Result<Self> {
        let geometry = Geometry::of(weights)?;
        // every tensor's host image, then one arena
        let mut images: Vec<(String, Vec<f32>)> = Vec::new();
        let mut shapes: Vec<(String, Conv, usize, Option<usize>)> = Vec::new();
        for (scope, conv) in &weights.convs {
            let [a, b, k] = conv.dims;
            let rows = if conv.transposed {
                conv_transpose_rows(
                    &conv.weight,
                    &VitsConvTransposeShape {
                        cin: a,
                        cout: b,
                        tin: 1,
                        kernel: k,
                        stride: conv.stride.max(1),
                        pad: conv.pad,
                    },
                )?
            } else {
                conv_rows(
                    &conv.weight,
                    &VitsConvShape {
                        cin: b * conv.groups,
                        cout: a,
                        tin: 1,
                        kernel: k,
                        dilation: conv.dilation.max(1),
                        pad: conv.pad,
                        groups: conv.groups.max(1),
                    },
                )?
            };
            let weight_image = images.len();
            images.push((format!("{scope}#w"), rows));
            let bias_image = conv.bias.as_ref().map(|bias| {
                images.push((format!("{scope}#b"), padded_bias(bias)));
                images.len() - 1
            });
            shapes.push((
                scope.clone(),
                Conv {
                    weight: 0,
                    bias: None,
                    dims: conv.dims,
                    dilation: conv.dilation.max(1),
                    pad: conv.pad,
                    stride: conv.stride.max(1),
                    groups: conv.groups.max(1),
                    transposed: conv.transposed,
                },
                weight_image,
                bias_image,
            ));
        }
        // **The attention's three projections as one convolution** (bit for bit the three: each
        // output channel is its own sum over the same input, in the same order), so the encoder's
        // most numerous and least parallel dispatches run as one of three times the width.
        for l in 0..geometry.layers {
            let prefix = format!("/enc_p/encoder/attn_layers.{l}");
            let parts: Vec<&tenta_tts::weights::ConvWeights> = ["conv_q", "conv_k", "conv_v"]
                .iter()
                .filter_map(|name| weights.convs.get(&format!("{prefix}/{name}")))
                .collect();
            let [q, k, v] = parts[..] else {
                continue;
            };
            let same = |a: &tenta_tts::weights::ConvWeights,
                        b: &tenta_tts::weights::ConvWeights| {
                a.dims[1..] == b.dims[1..]
                    && (a.dilation, a.pad, a.stride, a.groups, a.transposed)
                        == (b.dilation, b.pad, b.stride, b.groups, b.transposed)
                    && a.bias.is_some() == b.bias.is_some()
            };
            if !same(q, k) || !same(q, v) || q.transposed || q.groups != 1 {
                continue;
            }
            let cout = q.dims[0] + k.dims[0] + v.dims[0];
            let weight: Vec<f32> = [&q.weight, &k.weight, &v.weight]
                .into_iter()
                .flatten()
                .copied()
                .collect();
            let shape = VitsConvShape {
                cin: q.dims[1],
                cout,
                tin: 1,
                kernel: q.dims[2],
                dilation: q.dilation.max(1),
                pad: q.pad,
                groups: 1,
            };
            let weight_image = images.len();
            images.push((format!("{prefix}/conv_qkv#w"), conv_rows(&weight, &shape)?));
            let bias_image = match (&q.bias, &k.bias, &v.bias) {
                (Some(bq), Some(bk), Some(bv)) => {
                    let joined: Vec<f32> = [bq, bk, bv].into_iter().flatten().copied().collect();
                    images.push((format!("{prefix}/conv_qkv#b"), padded_bias(&joined)));
                    Some(images.len() - 1)
                }
                _ => None,
            };
            shapes.push((
                format!("{prefix}/conv_qkv"),
                Conv {
                    weight: 0,
                    bias: None,
                    dims: [cout, q.dims[1], q.dims[2]],
                    dilation: q.dilation.max(1),
                    pad: q.pad,
                    stride: 1,
                    groups: 1,
                    transposed: false,
                },
                weight_image,
                bias_image,
            ));
        }
        let mut named_images = Vec::new();
        for (name, values) in weights.tensors.iter().filter(|(name, _)| {
            name.as_str() == "sid"
                || name.contains("emb_rel_")
                || name.ends_with(".gamma")
                || name.ends_with(".beta")
        }) {
            named_images.push((name.clone(), images.len()));
            images.push((name.clone(), values.clone()));
        }
        let mut offsets = Vec::with_capacity(images.len());
        let mut total = 0_usize;
        for (_, values) in &images {
            offsets.push(total);
            total = (total + values.len() * 4).next_multiple_of(256);
        }
        let mut arena = MemoryBuffer::allocate(
            context,
            (total.max(256) as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )?;
        // the voice's weights on the card's ledger (ADR-0069 step 2a)
        arena.hold_as(crate::memory::ChargedAs::Weights);
        for ((_, values), offset) in images.iter().zip(&offsets) {
            arena.write_f32(*offset, values)?;
        }
        let base = arena.va();
        let mut convs = BTreeMap::new();
        for (scope, mut conv, weight_image, bias_image) in shapes {
            conv.weight = base + offsets[weight_image] as u64;
            conv.bias = bias_image.map(|image| base + offsets[image] as u64);
            convs.insert(scope, conv);
        }
        let tensors = named_images
            .into_iter()
            .map(|(name, image)| (name, base + offsets[image] as u64))
            .collect();
        let constant = |name: &str, row: usize| -> io::Result<f32> {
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
        let runner = VitsRunner::open(context)?;
        Ok(Self {
            context: context.clone(),
            runner,
            _arena: arena,
            arena_bytes: total as u64,
            convs,
            tensors,
            affine,
            facts: AmdVoiceFacts {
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
            encode_scratch: Grown::new(MemoryKind::DeviceData),
            decode_scratch: Grown::new(MemoryKind::DeviceData),
            encode_host: Grown::new(MemoryKind::HostData),
            decode_host: Grown::new(MemoryKind::HostData),
        })
    }

    /// Bounds each run's buffers by its plan at the largest request and states the working set.
    fn plan_bounds(&mut self) -> io::Result<()> {
        let frames = AMD_VOICE_MAX_IDS as usize * self.facts.max_frames_per_id as usize;
        let (encode, decode) = self.planned(AMD_VOICE_MAX_IDS as usize, frames)?;
        self.encode_scratch.cap = encode.scratch.max(ALIGN_FLOATS) * 4;
        self.decode_scratch.cap = decode.scratch.max(ALIGN_FLOATS) * 4;
        self.encode_host.cap = encode.host.max(ALIGN_FLOATS) * 4;
        self.decode_host.cap = decode.host.max(ALIGN_FLOATS) * 4;
        let (code, _) = VitsRunner::bytes();
        self.facts.working_set_bytes = (self.encode_scratch.cap as u64)
            .saturating_add(self.decode_scratch.cap as u64)
            .saturating_add(self.arena_bytes)
            .saturating_add(code);
        Ok(())
    }

    pub(crate) const fn facts(&self) -> &AmdVoiceFacts {
        &self.facts
    }

    /// The runner, for the checks' profile.
    #[cfg(test)]
    pub(crate) fn runner_mut(&mut self) -> &mut VitsRunner {
        &mut self.runner
    }

    /// The vocoder's total upsampling: the product of the `/dec/ups.*` strides.
    fn decoder_hop(&self) -> io::Result<usize> {
        let mut hop = 1_usize;
        for i in 0..3 {
            hop = hop
                .checked_mul(self.conv_of(&format!("/dec/ups.{i}"))?.stride)
                .ok_or_else(|| invalid("an upsampling past the address space"))?;
        }
        Ok(hop)
    }

    /// The prior's channels: half the encoder projection's.
    fn prior_channels(&self) -> io::Result<usize> {
        Ok(self.conv_of("/enc_p/proj")?.dims[0] / 2)
    }

    fn conv_of(&self, scope: &str) -> io::Result<&Conv> {
        self.convs
            .get(scope)
            .ok_or_else(|| invalid(format!("the voice has no convolution {scope}")))
    }

    fn tensor(&self, name: &str) -> io::Result<Param> {
        self.tensors
            .get(name)
            .map(|address| Param::Address(*address))
            .ok_or_else(|| invalid(format!("the voice has no tensor {name}")))
    }

    /// A convolution of `x`, with `slope` on its input (`1.0`: none) and `residual` added after its
    /// bias. `same` pads a layer by `(K − 1) / 2` each side, as the exporter does.
    fn conv(
        &self,
        rec: &mut Recorder,
        x: VoicePlane,
        scope: &str,
        same: bool,
        slope: f32,
        residual: Option<VoicePlane>,
    ) -> io::Result<VoicePlane> {
        let c = *self.conv_of(scope)?;
        let [cout, per_group, kernel] = c.dims;
        if c.transposed || c.stride != 1 || x.rows != per_group * c.groups {
            return Err(invalid(format!(
                "{scope}: {} input channels, expected {} at stride 1",
                x.rows,
                per_group * c.groups
            )));
        }
        let shape = VitsConvShape {
            cin: x.rows,
            cout,
            tin: x.cols,
            kernel,
            dilation: c.dilation,
            pad: if same { (kernel - 1) / 2 } else { c.pad },
            groups: c.groups,
        };
        let tout = shape.tout()?;
        if let Some(r) = residual
            && (r.rows, r.cols) != (cout, tout)
        {
            return Err(invalid(format!("{scope}: a residual of another shape")));
        }
        let flags = c.bias.map_or(0, |_| VITS_CONV_BIAS)
            | residual.map_or(0, |_| VITS_CONV_RESIDUAL)
            | if slope == 1.0 { 0 } else { VITS_CONV_SLOPE };
        let (words, workgroups) = shape.words(flags, slope)?;
        let out = rec.mat(cout, tout);
        rec.push(
            VitsKernel::Conv,
            workgroups,
            vec![
                Param::Tensor(out.buf),
                Param::Tensor(x.buf),
                Param::Address(c.weight),
                Param::Address(c.bias.unwrap_or(0)),
                residual.map_or(Param::Address(0), |r| Param::Tensor(r.buf)),
            ],
            words,
        );
        Ok(out)
    }

    fn conv_transpose(
        &self,
        rec: &mut Recorder,
        x: VoicePlane,
        scope: &str,
        slope: f32,
    ) -> io::Result<VoicePlane> {
        let c = *self.conv_of(scope)?;
        let [cin, cout, kernel] = c.dims;
        if !c.transposed || x.rows != cin {
            return Err(invalid(format!(
                "{scope}: {} input channels, expected {cin}",
                x.rows
            )));
        }
        let shape = VitsConvTransposeShape {
            cin,
            cout,
            tin: x.cols,
            kernel,
            stride: c.stride,
            pad: c.pad,
        };
        let tout = shape.tout()?;
        let flags =
            c.bias.map_or(0, |_| VITS_CONV_BIAS) | if slope == 1.0 { 0 } else { VITS_CONV_SLOPE };
        let (words, workgroups) = shape.words(flags, slope)?;
        let out = rec.mat(cout, tout);
        rec.push(
            VitsKernel::ConvTranspose,
            workgroups,
            vec![
                Param::Tensor(out.buf),
                Param::Tensor(x.buf),
                Param::Address(c.weight),
                Param::Address(c.bias.unwrap_or(0)),
            ],
            words,
        );
        Ok(out)
    }

    fn layer_norm(
        &self,
        rec: &mut Recorder,
        x: VoicePlane,
        prefix: &str,
    ) -> io::Result<VoicePlane> {
        let gamma = self.tensor(&format!("{prefix}.gamma"))?;
        let beta = self.tensor(&format!("{prefix}.beta"))?;
        let (words, workgroups) = layer_norm_words(x.rows, x.cols)?;
        let out = rec.mat(x.rows, x.cols);
        rec.push(
            VitsKernel::LayerNorm,
            workgroups,
            vec![Param::Tensor(out.buf), Param::Tensor(x.buf), gamma, beta],
            words,
        );
        Ok(out)
    }

    /// One pointwise dispatch of `count` elements into `out`.
    #[allow(clippy::too_many_arguments)]
    fn pointwise_into(
        rec: &mut Recorder,
        operation: u32,
        out: VoicePlane,
        a: Param,
        b: Param,
        c: Param,
        count: usize,
        parameters: [u32; 6],
    ) -> io::Result<()> {
        let workgroups = flat_workgroups(count)?;
        let mut words = vec![word(count)?, operation];
        words.extend_from_slice(&parameters);
        rec.push(
            VitsKernel::Pointwise,
            workgroups,
            vec![Param::Tensor(out.buf), a, b, c],
            words,
        );
        Ok(())
    }

    /// `out = x op y` elementwise.
    fn binary_into(
        rec: &mut Recorder,
        operation: u32,
        x: VoicePlane,
        y: VoicePlane,
        out: VoicePlane,
    ) -> io::Result<()> {
        if x.len() != y.len() || x.len() != out.len() {
            return Err(invalid("an elementwise step over tensors of other sizes"));
        }
        Self::pointwise_into(
            rec,
            operation,
            out,
            Param::Tensor(x.buf),
            Param::Tensor(y.buf),
            Param::Address(0),
            x.len(),
            [0; 6],
        )
    }

    fn binary(
        rec: &mut Recorder,
        operation: u32,
        x: VoicePlane,
        y: VoicePlane,
    ) -> io::Result<VoicePlane> {
        let out = rec.mat(x.rows, x.cols);
        Self::binary_into(rec, operation, x, y, out)?;
        Ok(out)
    }

    /// `out = op(x)` with `p0`, `p1`.
    fn unary_into(
        rec: &mut Recorder,
        operation: u32,
        x: VoicePlane,
        out: VoicePlane,
        p0: f32,
        p1: f32,
    ) -> io::Result<()> {
        Self::pointwise_into(
            rec,
            operation,
            out,
            Param::Tensor(x.buf),
            Param::Address(0),
            Param::Address(0),
            x.len(),
            [p0.to_bits(), p1.to_bits(), 0, 0, 0, 0],
        )
    }

    fn unary(
        rec: &mut Recorder,
        operation: u32,
        x: VoicePlane,
        p0: f32,
        p1: f32,
    ) -> io::Result<VoicePlane> {
        let out = rec.mat(x.rows, x.cols);
        Self::unary_into(rec, operation, x, out, p0, p1)?;
        Ok(out)
    }

    fn encoder(&self, rec: &mut Recorder, ids: &[u32]) -> io::Result<(VoicePlane, VoicePlane)> {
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
        let [_, magic, shift] = divisor(t)?;
        Self::pointwise_into(
            rec,
            VITS_OP_EMBED,
            x,
            self.tensor("sid")?,
            Param::Tensor(ids_buf),
            Param::Address(0),
            hidden * t,
            [
                word(hidden)?,
                word(t)?,
                magic,
                shift,
                (hidden as f32).sqrt().to_bits(),
                0,
            ],
        )?;
        for l in 0..layers {
            let prefix = format!("/enc_p/encoder/attn_layers.{l}");
            let (q, k, v) = if self.convs.contains_key(&format!("{prefix}/conv_qkv")) {
                let qkv = self.conv(rec, x, &format!("{prefix}/conv_qkv"), false, 1.0, None)?;
                (
                    qkv.rows_of(0, hidden),
                    qkv.rows_of(hidden, hidden),
                    qkv.rows_of(2 * hidden, hidden),
                )
            } else {
                (
                    self.conv(rec, x, &format!("{prefix}/conv_q"), false, 1.0, None)?,
                    self.conv(rec, x, &format!("{prefix}/conv_k"), false, 1.0, None)?,
                    self.conv(rec, x, &format!("{prefix}/conv_v"), false, 1.0, None)?,
                )
            };
            let context = rec.mat(hidden, t);
            let (words, workgroups) = attention_words(t, key_channels, window, heads)?;
            rec.push(
                VitsKernel::Attention,
                workgroups,
                vec![
                    Param::Tensor(q.buf),
                    Param::Tensor(k.buf),
                    Param::Tensor(v.buf),
                    self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_k"))?,
                    self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_v"))?,
                    Param::Tensor(context.buf),
                ],
                words,
            );
            // `x + conv_o(context)`, the residual fused into the convolution (an IEEE sum is the
            // same either way round)
            let sum = self.conv(
                rec,
                context,
                &format!("{prefix}/conv_o"),
                false,
                1.0,
                Some(x),
            )?;
            x = self.layer_norm(rec, sum, &format!("enc_p.encoder.norm_layers_1.{l}"))?;
            let f = format!("/enc_p/encoder/ffn_layers.{l}");
            let h = self.conv(rec, x, &format!("{f}/conv_1"), true, 1.0, None)?;
            let h = Self::unary(rec, VITS_OP_RELU, h, 0.0, 0.0)?;
            let sum = self.conv(rec, h, &format!("{f}/conv_2"), true, 1.0, Some(x))?;
            x = self.layer_norm(rec, sum, &format!("enc_p.encoder.norm_layers_2.{l}"))?;
        }
        let stats = self.conv(rec, x, "/enc_p/proj", false, 1.0, None)?;
        Ok((x, stats))
    }

    fn dds(
        &self,
        rec: &mut Recorder,
        x: VoicePlane,
        prefix: &str,
        g: Option<VoicePlane>,
    ) -> io::Result<VoicePlane> {
        let dotted = prefix.replace('/', ".");
        let dotted = dotted.trim_start_matches('.').to_owned();
        let mut x = match g {
            Some(g) => Self::binary(rec, VITS_OP_ADD, x, g)?,
            None => x,
        };
        for i in 0..3 {
            let y = self.conv(rec, x, &format!("{prefix}/convs_sep.{i}"), false, 1.0, None)?;
            let y = self.layer_norm(rec, y, &format!("{dotted}.norms_1.{i}"))?;
            let y = Self::unary(rec, VITS_OP_GELU, y, 0.0, 0.0)?;
            let y = self.conv(rec, y, &format!("{prefix}/convs_1x1.{i}"), false, 1.0, None)?;
            let y = self.layer_norm(rec, y, &format!("{dotted}.norms_2.{i}"))?;
            let y = Self::unary(rec, VITS_OP_GELU, y, 0.0, 0.0)?;
            x = Self::binary(rec, VITS_OP_ADD, x, y)?;
        }
        Ok(x)
    }

    /// The duration predictor run backwards: `[1][time]` log durations.
    fn durations(
        &self,
        rec: &mut Recorder,
        x: VoicePlane,
        noise_w: f32,
        draws: &[f32],
    ) -> io::Result<VoicePlane> {
        let t = x.cols;
        let h = self.conv(rec, x, "/dp/pre", false, 1.0, None)?;
        let h = self.dds(rec, h, "/dp/convs", None)?;
        let h = self.conv(rec, h, "/dp/proj", false, 1.0, None)?;
        let scaled: Vec<f32> = draws.iter().map(|v| v * noise_w).collect();
        let z = VoicePlane {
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
                    z0 = Self::unary(rec, VITS_OP_AFFINE, z0, m0, i0)?;
                    z1 = Self::unary(rec, VITS_OP_AFFINE, z1, m1, i1)?;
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
                    if hh.rows != 29 {
                        return Err(invalid("a spline of another bin count"));
                    }
                    let moved = rec.mat(1, t);
                    let (words, workgroups) = spline_words(t, self.geometry.flow_filters)?;
                    rec.push(
                        VitsKernel::Spline,
                        workgroups,
                        vec![
                            Param::Tensor(z1.buf),
                            Param::Tensor(hh.buf),
                            Param::Tensor(moved.buf),
                        ],
                        words,
                    );
                    z1 = moved;
                }
            }
        }
        Ok(z0)
    }

    fn flow_reverse(&self, rec: &mut Recorder, z: VoicePlane) -> io::Result<VoicePlane> {
        let frames = z.cols;
        let channels = z.rows;
        let half = channels / 2;
        let mut z = z;
        let [_, magic, shift] = divisor(frames)?;
        for i in (0..4).rev() {
            let flipped = rec.mat(channels, frames);
            Self::pointwise_into(
                rec,
                VITS_OP_FLIP,
                flipped,
                Param::Tensor(z.buf),
                Param::Address(0),
                Param::Address(0),
                channels * frames,
                [word(channels)?, word(frames)?, magic, shift, 0, 0],
            )?;
            let (x0, x1) = (flipped.rows_of(0, half), flipped.rows_of(half, half));
            let prefix = format!("/flow/flows.{}", 2 * i);
            let mut hidden = self.conv(rec, x0, &format!("{prefix}/pre"), false, 1.0, None)?;
            let mut skips: Option<VoicePlane> = None;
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
                Self::pointwise_into(
                    rec,
                    VITS_OP_GATE,
                    acts,
                    Param::Tensor(input.buf),
                    Param::Address(0),
                    Param::Address(0),
                    acts.len(),
                    [0; 6],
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
                    hidden = Self::binary(rec, VITS_OP_ADD, hidden, rs.rows_of(0, hidden.rows))?;
                    rs.rows_of(hidden.rows, hidden.rows)
                } else {
                    rs
                };
                skips = Some(match skips {
                    Some(sum) => Self::binary(rec, VITS_OP_ADD, sum, part)?,
                    None => part,
                });
            }
            let skips = skips.ok_or_else(|| invalid("a flow with no layers"))?;
            let mean = self.conv(rec, skips, &format!("{prefix}/post"), false, 1.0, None)?;
            let next = rec.mat(channels, frames);
            Self::unary_into(rec, VITS_OP_COPY, x0, next.rows_of(0, half), 0.0, 0.0)?;
            Self::binary_into(rec, VITS_OP_SUB, x1, mean, next.rows_of(half, half))?;
            z = next;
        }
        Ok(z)
    }

    fn decoder(&self, rec: &mut Recorder, z: VoicePlane) -> io::Result<VoicePlane> {
        let mut x = self.conv(rec, z, "/dec/conv_pre", false, 1.0, None)?;
        for i in 0..3 {
            x = self.conv_transpose(rec, x, &format!("/dec/ups.{i}"), 0.1)?;
            let mut sum: Option<VoicePlane> = None;
            for j in 0..3 {
                let block = format!("/dec/resblocks.{}", i * 3 + j);
                let mut y = x;
                for c in 0..2 {
                    y = self.conv(rec, y, &format!("{block}/convs.{c}"), false, 0.1, Some(y))?;
                }
                sum = Some(match sum {
                    Some(total) => Self::binary(rec, VITS_OP_ADD, total, y)?,
                    None => y,
                });
            }
            let total = sum.ok_or_else(|| invalid("a decoder stage with no blocks"))?;
            x = Self::unary(rec, VITS_OP_DIVIDE, total, 3.0, 0.0)?;
        }
        let out = self.conv(rec, x, "/dec/conv_post", false, 0.01, None)?;
        let audio = rec.host_mat(out.rows, out.cols);
        Self::unary_into(rec, VITS_OP_TANH, out, audio, 0.0, 0.0)?;
        Ok(audio)
    }

    /// Records run one: the encoder and the duration predictor; the log durations into the host
    /// buffer, the statistics kept.
    fn record_encode(
        &self,
        ids: &[u32],
        noise_w: f32,
        draws: &[f32],
    ) -> io::Result<(Recorder, VoicePlane, VoicePlane)> {
        let mut rec = Recorder::new();
        let (hidden, stats) = self.encoder(&mut rec, ids)?;
        let logw = self.durations(&mut rec, hidden, noise_w, draws)?;
        let read = rec.host_mat(1, ids.len());
        Self::unary_into(&mut rec, VITS_OP_COPY, logw, read, 0.0, 0.0)?;
        rec.keep(stats.buf);
        Ok((rec, read, stats))
    }

    /// Records run two over the frame `index`: the prior, the flow backwards and the vocoder, the
    /// samples into the host buffer.
    fn record_decode(
        &self,
        stats: Param,
        t: usize,
        index: &[u32],
        noise_scale: f32,
        draws: Vec<u8>,
    ) -> io::Result<(Recorder, VoicePlane)> {
        let frames = index.len();
        let channels = self.prior_channels()?;
        let mut rec = Recorder::new();
        let index_buf = rec.upload(bytes_of_u32(index));
        let draws = rec.upload(draws);
        let prior = rec.mat(channels, frames);
        let [_, magic, shift] = divisor(frames)?;
        Self::pointwise_into(
            &mut rec,
            VITS_OP_EXPAND,
            prior,
            stats,
            Param::Tensor(index_buf),
            Param::Tensor(draws),
            channels * frames,
            [
                word(frames)?,
                magic,
                shift,
                word(t)?,
                word(channels)?,
                noise_scale.to_bits(),
            ],
        )?;
        let z = self.flow_reverse(&mut rec, prior)?;
        let audio = self.decoder(&mut rec, z)?;
        Ok((rec, audio))
    }

    /// The placements of both runs at `t` ids and `frames` frames.
    fn planned(&self, t: usize, frames: usize) -> io::Result<(RunLayout, RunLayout)> {
        let ids = vec![0_u32; t];
        let (one, _, _) = self.record_encode(&ids, 0.0, &vec![0.0; 2 * t])?;
        let channels = self.prior_channels()?;
        let index = vec![0_u32; frames];
        let (two, _) = self.record_decode(
            Param::Address(0),
            t,
            &index,
            0.0,
            vec![0; channels * frames * 4],
        )?;
        Ok((one.place(), two.place()))
    }

    /// Runs a recording over `scratch` and `host` and waits.
    fn run(
        runner: &mut VitsRunner,
        rec: &Recorder,
        placement: &RunLayout,
        scratch: &MemoryBuffer,
        host: &mut MemoryBuffer,
    ) -> io::Result<()> {
        for (tensor, bytes) in &rec.uploads {
            host.write(placement.offsets[*tensor] * 4, bytes)?;
        }
        let (scratch_base, host_base) = (scratch.va(), host.va());
        let address = |buf: Buf| -> u64 {
            let base = if rec.host[buf.tensor] {
                host_base
            } else {
                scratch_base
            };
            base + ((placement.offsets[buf.tensor] + buf.offset) * 4) as u64
        };
        let outcome = (|| -> io::Result<()> {
            for op in &rec.ops {
                let pointers: Vec<u64> = op
                    .pointers
                    .iter()
                    .map(|param| match param {
                        Param::Tensor(buf) => address(*buf),
                        Param::Address(address) => *address,
                    })
                    .collect();
                let args = block(op.kernel, &pointers, &op.words)?;
                runner.push(op.kernel, op.workgroups, &args)?;
            }
            runner.flush()
        })();
        if outcome.is_err() {
            runner.discard();
        }
        outcome
    }

    fn read(
        host: &MemoryBuffer,
        placement: &RunLayout,
        buf: Buf,
        into: &mut [f32],
    ) -> io::Result<()> {
        if into.len() != buf.floats {
            return Err(invalid("a read of another length than the tensor's"));
        }
        host.read_f32_into((placement.offsets[buf.tensor] + buf.offset) * 4, into)
    }

    /// **Synthesises `ids`** with `scales = [noise, length, noise_w]` into `out`: the samples
    /// written, `frames × hop`. The durations are clamped to the voice's frame bound on the integer
    /// count before the length regulator; a destination shorter than the samples is refused after
    /// the durations are known and before run two.
    ///
    /// # Errors
    /// Ids this voice does not run, a destination below the samples, or the card's refusal.
    pub(crate) fn synthesize(
        &mut self,
        ids: &[u32],
        scales: [f32; 3],
        seed: u64,
        out: &mut [f32],
    ) -> io::Result<usize> {
        let t = ids.len();
        if t == 0
            || t > AMD_VOICE_MAX_IDS as usize
            || ids.iter().any(|id| *id >= self.facts.id_count)
        {
            return Err(invalid("a phoneme sequence this voice does not run"));
        }
        let [noise_scale, length_scale, noise_w] = scales;
        let draws = normals(seed, 0, 2 * t);
        let (one, logw, stats) = self.record_encode(ids, noise_w, &draws)?;
        let placed_one = one.place();
        let context = self.context.clone();
        let scratch_one = self.encode_scratch.ensure(&context, placed_one.scratch)?;
        let host_one = self.encode_host.ensure(&context, placed_one.host)?;
        Self::run(&mut self.runner, &one, &placed_one, scratch_one, host_one)?;
        let mut log_durations = vec![0.0_f32; t];
        Self::read(host_one, &placed_one, logw.buf, &mut log_durations)?;
        let stats_at = scratch_one.va()
            + ((placed_one.offsets[stats.buf.tensor] + stats.buf.offset) * 4) as u64;
        let index = frame_tokens(&widths(
            &log_durations,
            length_scale,
            self.facts.max_frames_per_id as usize,
        ));
        let samples = index.len() * self.facts.hop as usize;
        if out.len() < samples {
            return Err(invalid("the destination is smaller than the samples"));
        }
        let channels = self.prior_channels()?;
        let prior_draws = if noise_scale == 0.0 {
            vec![0_u8; channels * index.len() * 4]
        } else {
            bytes_of_f32(&normals(seed, 1, channels * index.len()))
        };
        let (two, audio) = self.record_decode(
            Param::Address(stats_at),
            t,
            &index,
            noise_scale,
            prior_draws,
        )?;
        if audio.len() != samples {
            return Err(invalid(
                "a vocoder that answered another length than frames times hop",
            ));
        }
        let placed_two = two.place();
        let scratch_two = self.decode_scratch.ensure(&context, placed_two.scratch)?;
        let host_two = self.decode_host.ensure(&context, placed_two.host)?;
        // run one's scratch, a buffer of its own, still holds the statistics run two reads
        Self::run(&mut self.runner, &two, &placed_two, scratch_two, host_two)?;
        Self::read(host_two, &placed_two, audio.buf, &mut out[..samples])?;
        Ok(samples)
    }
}
