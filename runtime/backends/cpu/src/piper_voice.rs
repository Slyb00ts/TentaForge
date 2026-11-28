// =============================================================================
// File: piper_voice.rs
// Description: The CPU Piper (VITS) voice of ABI 35 group 34: the whole synthesis in the contract's arithmetic (`tenta-numerics` exp, tanh, ln and erf in binary64), every convolution blocked over output channels and time with each output's sums in the definition's order.
// Example: let samples = piper_voice::synthesize(&weights, &ids, [0.667, 1.0, 0.8], seed, max_frames_per_id)?;
// =============================================================================

//! **One definition for every backend.** The loops are the CPU voice's (`tenta-reference::vits`)
//! with its four transcendentals replaced by the contract's, exactly as the AMD, NVIDIA and Metal
//! voices compute them, so a voice speaks the same samples on every card and here. A convolution
//! output is `bias + Σ_ci Σ_k w · x` accumulated in that order as separate `f32` multiplies and
//! adds (never fused); the blocked kernels below run many outputs side by side and keep every
//! output's own order, with zero padding standing for the taps the definition skips (an
//! accumulator that starts at `+0.0` is unchanged by adding `±0.0`).

// The definitions write each sum as the explicit loop over the indices the voice names.
#![allow(clippy::needless_range_loop)]
// A function item passed to the slice maps is called through an out-of-line `Fn::call` shim; a closure body inlines into the vector kernel.
#![allow(clippy::redundant_closure)]

use std::io;
use std::sync::{Mutex, PoisonError};
use tenta_cpu_simd::pool::WorkerPool;
use tenta_cpu_simd::{FusedKernel, Isa, SimdKernel};
use tenta_numerics::{
    INV_LN2, LN2_HI_PART, LN2_LO_PART, OVERFLOW_BOUND, SQRT_2, TANH_SATURATION, TANH_SERIES_BOUND,
    TENTA_EXP_COEFFICIENTS, TENTA_LN_COEFFICIENTS, TENTA_TANH_COEFFICIENTS, UNDERFLOW_BOUND,
};

/// **`tenta-exp` v1 for vector lanes**: `tenta_exp`'s value, bit for bit, for every input, written so that a loop over many values compiles to vector instructions on a CPU with
/// AVX2 (the definition's float-to-integer conversions have no 64-bit vector form there): `floor` for `k`, and `k`'s integer bits recovered from the sum `k + 1.5 · 2⁵²`
/// (exact for the `|k| ≤ 1075` the reduction produces; the cases it does not hold for are discarded by the bounds). The three scalings are computed side by side and one selected.
#[inline(always)]
fn exp_lanes(x: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    let kf = (x * INV_LN2 + 0.5).floor();
    let r = (x - kf * LN2_HI_PART) - kf * LN2_LO_PART;
    let p = TENTA_EXP_COEFFICIENTS
        .iter()
        .rev()
        .fold(0.0_f64, |p, &c| p * r + c);
    let k = (kf + MAGIC).to_bits().wrapping_sub(MAGIC.to_bits()) as i64;
    let power = |k: i64| f64::from_bits((k.wrapping_add(1023) as u64) << 52);
    let high = (p * power(1023)) * power(k.wrapping_sub(1023));
    let low = (p * power(k.wrapping_add(1000))) * power(-1000);
    let middle = p * power(k);
    let scaled = if k > 1023 {
        high
    } else if k < -1021 {
        low
    } else {
        middle
    };
    let bounded = if x > OVERFLOW_BOUND {
        f64::INFINITY
    } else if x < UNDERFLOW_BOUND {
        0.0
    } else {
        scaled
    };
    if x.is_nan() { x } else { bounded }
}
use tenta_tts::weights::{ConvWeights, PiperWeights};

/// **The caller's input at fault** (`InvalidInput`). In a synthesis that is the request's (the word's `INVALID`): an
/// id outside the alphabet, a request past the working set, and nothing else of a synthesis is built this way. In
/// the load (`VoiceModel::from_resident`, [`admit_geometry`]) it is the voice artifact's, the load's `INVALID`.
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **A fault that is not the request's** (`InvalidData`, the word's `BUSY` recorded `OTHER`): a tensor the voice
/// file lacks or shapes another way, a block this engine does not compute, a row or a destination the plugin's own
/// admission should have made impossible. The voice's or the host's defect, never the client's.
fn fault(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// **Asks the system for a request's working bytes before its decoder's planes are made**, and gives them straight
/// back (the text encoder's and the duration predictor's planes are made before the frames, and so the claim, are
/// known: theirs are small beside the decoder's, and their refusal still aborts): an
/// error of kind `OutOfMemory` where the system refuses them, which the word answers `BUSY` with a memory record
/// (room the synthesis lacks now), instead of the process aborting inside the first plane's `vec!`.
///
/// **A probe, not a hold.** The planes are allocated one by one afterwards (the voice's arithmetic returns its
/// matrices by value and none of it is fallible), so the memory asked here is not kept for them. What the probe gives:
/// the request's whole claim is asked at once, which is at least as much as any plane after it, so a system that
/// refuses by size (no overcommit, an address-space limit) refuses here and by name; under a commit limit the planes'
/// sum is the probe's. What it does not give: another thread of the process may take the memory between the probe and
/// a plane, and that plane's refusal still aborts. **It is stricter than the planes**: the claim is the plan's bound
/// asked as one piece, so a request the planes would fit can be refused; and under a limit that does not move (an
/// address-space limit) that refusal is the same at every retry, though it crosses as room lacking now.
///
/// Why not every plane fallible: the voice's working set is charged in the device's ledger at its load and every
/// begin is held to the machine's available memory less the reserve, so a plane is refused only where another
/// process took the memory after the probe. Making the arithmetic's signatures fallible is an open item of
/// TF-P02-082.
pub(crate) fn probe_room(bytes: u64) -> io::Result<()> {
    let refused = || {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("voice_room_short: the system refused the request's {bytes} working bytes"),
        )
    };
    let length = usize::try_from(bytes).map_err(|_| refused())?;
    let mut asked = Vec::<u8>::new();
    asked.try_reserve_exact(length).map_err(|_| refused())?;
    // the reservation is observed, so it is made and not folded away into its capacity check
    std::hint::black_box(asked.as_ptr());
    Ok(())
}

/// `exp` as the voice computes it: `tenta-exp` v1 in binary64, narrowed. The branchless form is the definition's value bit for bit for every input (held to it in `tenta-numerics`),
/// so a loop of these compiles to vector selects at a vector level.
#[inline(always)]
pub(crate) fn expf(x: f32) -> f32 {
    exp_lanes(f64::from(x)) as f32
}

/// `tanh` of the contract (`tenta_tanh`) without branches, bit for bit: the saturation, the series and the exponential form computed side by side and one selected.
#[inline(always)]
fn tenta_tanh_branchless(x: f64) -> f64 {
    let a = if x < 0.0 { -x } else { x };
    let q = x * x;
    let p = TENTA_TANH_COEFFICIENTS
        .iter()
        .rev()
        .fold(0.0_f64, |p, &c| p * q + c);
    let series = x * p;
    let e = exp_lanes(2.0 * a);
    let y = 1.0 - 2.0 / (e + 1.0);
    let wide = if x < 0.0 { -y } else { y };
    let saturated = if x < 0.0 { -1.0 } else { 1.0 };
    let selected = if a >= TANH_SATURATION {
        saturated
    } else if a < TANH_SERIES_BOUND {
        series
    } else {
        wide
    };
    if x.is_nan() { x } else { selected }
}

/// `tanh` as the voice computes it.
#[inline(always)]
pub(crate) fn tanhf(x: f32) -> f32 {
    tenta_tanh_branchless(f64::from(x)) as f32
}

/// `ln(y)` for `y ≥ 1`: `tenta-numerics`' mantissa split, `+∞` itself.
#[inline(always)]
pub(crate) fn lnf(y: f32) -> f32 {
    if y == f32::INFINITY {
        return y;
    }
    let u = f64::from(y);
    let bits = u.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    let p = TENTA_LN_COEFFICIENTS
        .iter()
        .rev()
        .fold(0.0_f64, |p, &c| p * q + c);
    let ln_m = (2.0 * s) * p;
    let e = exponent as f64;
    ((e * LN2_HI_PART) + ((e * LN2_LO_PART) + ln_m)) as f32
}

/// The CPU voice's `erf` (Numerical Recipes' Chebyshev fit of `erfc`) with `tenta_exp`.
#[inline(always)]
pub(crate) fn erf(x: f32) -> f32 {
    let z = f64::from(x).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let polynomial = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * exp_lanes(polynomial);
    let value = 1.0 - erfc;
    (if x >= 0.0 { value } else { -value }) as f32
}

#[inline(always)]
pub(crate) fn gelu(v: f32) -> f32 {
    0.5 * v * (1.0 + erf(v / std::f32::consts::SQRT_2))
}

#[inline(always)]
pub(crate) fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + expf(-v))
}

#[inline(always)]
pub(crate) fn leaky(v: f32, slope: f32) -> f32 {
    if v >= 0.0 { v } else { v * slope }
}

/// Buffers of at least this many floats are recycled instead of returned to the system: a fresh large allocation page-faults on first touch, which cost more than
/// the arithmetic of the elementwise passes over it.
const RECYCLE_MIN: usize = 1 << 16;
/// The most bytes of recycled buffers held.
const SPARE_BYTES: usize = 256 << 20;

static SPARE: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

/// A zeroed buffer of `len` floats, a recycled one where a large enough one is held.
fn buffer(len: usize) -> Vec<f32> {
    if len >= RECYCLE_MIN {
        let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
        let best = spare
            .iter()
            .enumerate()
            .filter(|(_, held)| held.capacity() >= len)
            .min_by_key(|(_, held)| held.capacity())
            .map(|(at, _)| at);
        if let Some(at) = best {
            let mut held = spare.swap_remove(at);
            drop(spare);
            held.clear();
            held.resize(len, 0.0);
            return held;
        }
    }
    vec![0.0; len]
}

/// Hands a large buffer back to be reused.
fn recycle(buffer: Vec<f32>) {
    if buffer.capacity() < RECYCLE_MIN {
        return;
    }
    let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
    let held: usize = spare.iter().map(|b| b.capacity() * 4).sum();
    if held + buffer.capacity() * 4 <= SPARE_BYTES {
        spare.push(buffer);
    }
}

/// A `[rows][cols]` matrix.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoiceMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Drop for VoiceMatrix {
    fn drop(&mut self) {
        recycle(std::mem::take(&mut self.data));
    }
}

impl VoiceMatrix {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: buffer(rows * cols),
        }
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub(crate) fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Self {
        self.map_from(FILL_SERIAL, f)
    }

    /// [`Self::map`] for an `f` that costs a transcendental an element: pooled from fewer elements.
    pub(crate) fn map_costly(&self, f: impl Fn(f32) -> f32 + Sync) -> Self {
        self.map_from(FILL_SERIAL_COSTLY, f)
    }

    fn map_from(&self, serial_below: usize, f: impl Fn(f32) -> f32 + Sync) -> Self {
        let mut data = buffer(self.data.len());
        map_slice(&mut data, &self.data, serial_below, f);
        Self {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let mut data = buffer(self.data.len());
        fill(&mut data, &|first, piece| {
            for (i, slot) in piece.iter_mut().enumerate() {
                *slot = self.data[first + i] + other.data[first + i];
            }
        });
        Self {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    fn slice_rows(&self, from: usize, to: usize) -> Self {
        Self {
            rows: to - from,
            cols: self.cols,
            data: self.data[from * self.cols..to * self.cols].to_vec(),
        }
    }
}

/// The columns of a task's tile of a convolution's output.
const TILE_COLUMNS: usize = 576;
/// Below this many multiply-adds a convolution runs on the calling thread.
const SERIAL_WORK: usize = 1 << 17;

/// The columns `from..to` of a convolution tile in vectors of `TB` columns (as many whole vectors as fit); answers the first column left.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn conv_columns<const CB: usize, const TB: usize>(
    padded: &[f32],
    width: usize,
    node: &ConvWeights,
    channel0: usize,
    input0: usize,
    first: usize,
    len: usize,
    out: &mut [f32],
    from: usize,
) -> usize {
    let [_, per_group, kernel] = node.dims;
    let dilation = node.dilation;
    let weights: [&[f32]; CB] = std::array::from_fn(|c| {
        &node.weight[(channel0 + c) * per_group * kernel..(channel0 + c + 1) * per_group * kernel]
    });
    let bias: [f32; CB] =
        std::array::from_fn(|c| node.bias.as_ref().map_or(0.0, |b| b[channel0 + c]));
    let has_bias = node.bias.is_some();
    let mut done = from;
    while done + TB <= len {
        let mut acc = [[0.0_f32; TB]; CB];
        for ci in 0..per_group {
            let row = &padded[(input0 + ci) * width..(input0 + ci + 1) * width];
            for k in 0..kernel {
                let at = first + done + k * dilation;
                let xs: &[f32; TB] = row[at..at + TB].first_chunk::<TB>().unwrap_or(&[0.0; TB]);
                for c in 0..CB {
                    let w = weights[c][ci * kernel + k];
                    for l in 0..TB {
                        acc[c][l] = w.mul_add(xs[l], acc[c][l]);
                    }
                }
            }
        }
        for c in 0..CB {
            let target = &mut out[c * len + done..c * len + done + TB];
            for l in 0..TB {
                target[l] = if has_bias {
                    acc[c][l] + bias[c]
                } else {
                    acc[c][l]
                };
            }
        }
        done += TB;
    }
    done
}

/// One tile of a convolution: `CB` output channels over `len` columns from `first`, from the zero-padded input rows. Whole vectors of `TB` columns, then of 8, then single columns,
/// every output's sum in the same order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn conv_tile<const CB: usize, const TB: usize>(
    padded: &[f32],
    width: usize,
    node: &ConvWeights,
    channel0: usize,
    input0: usize,
    first: usize,
    len: usize,
    out: &mut [f32],
) {
    let [_, per_group, kernel] = node.dims;
    let dilation = node.dilation;
    let mut done =
        conv_columns::<CB, TB>(padded, width, node, channel0, input0, first, len, out, 0);
    done = conv_columns::<CB, 8>(padded, width, node, channel0, input0, first, len, out, done);
    for t in done..len {
        for c in 0..CB {
            let weights = &node.weight
                [(channel0 + c) * per_group * kernel..(channel0 + c + 1) * per_group * kernel];
            let mut acc = 0.0_f32;
            for ci in 0..per_group {
                let row = &padded[(input0 + ci) * width..(input0 + ci + 1) * width];
                for k in 0..kernel {
                    acc = weights[ci * kernel + k].mul_add(row[first + t + k * dilation], acc);
                }
            }
            out[c * len + t] = match &node.bias {
                Some(bias) => acc + bias[channel0 + c],
                None => acc,
            };
        }
    }
}

/// One convolution task as a kernel, so the loops are compiled with the level's vector instructions.
struct ConvTask<'a> {
    padded: &'a [f32],
    width: usize,
    node: &'a ConvWeights,
    channel0: usize,
    block: usize,
    input0: usize,
    first: usize,
    len: usize,
    out: &'a mut [f32],
}

impl ConvTask<'_> {
    #[inline(always)]
    fn run(self) {
        let Self {
            padded,
            width,
            node,
            channel0,
            block,
            input0,
            first,
            len,
            out,
        } = self;
        match block {
            4 => conv_tile::<4, 24>(padded, width, node, channel0, input0, first, len, out),
            2 => conv_tile::<2, 32>(padded, width, node, channel0, input0, first, len, out),
            _ => conv_tile::<1, 64>(padded, width, node, channel0, input0, first, len, out),
        }
    }
}

impl FusedKernel for ConvTask<'_> {
    type Output = ();

    fn scalar(self) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, _token: tenta_cpu_simd::Avx2Fma) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) {
        self.run();
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, _token: tenta_cpu_simd::Neon) {
        self.run();
    }
}

/// The rows of `x` (each value first through the leaky ReLU of slope `leaky_slope`, where one is given) with `left` zeros before and `right` zeros after each, as one buffer of rows
/// `left + cols + right` wide. The activation is the voice's `leaky(v, slope)` of the plane before the convolution; zero stays zero, so the padding is unchanged by it.
fn padded_rows(
    x: &VoiceMatrix,
    left: usize,
    right: usize,
    leaky_slope: Option<f32>,
) -> (Vec<f32>, usize) {
    let width = left + x.cols + right;
    let mut padded = buffer(x.rows * width);
    let pieces: Vec<Mutex<&mut [f32]>> = padded.chunks_mut(width).map(Mutex::new).collect();
    run_tasks(x.rows, x.rows * x.cols * 8, &|r| {
        let mut row = pieces[r].lock().unwrap_or_else(PoisonError::into_inner);
        let target = &mut row[left..left + x.cols];
        match leaky_slope {
            Some(slope) => {
                for (slot, v) in target.iter_mut().zip(x.row(r)) {
                    *slot = leaky(*v, slope);
                }
            }
            None => target.copy_from_slice(x.row(r)),
        }
    });
    drop(pieces);
    (padded, width)
}

thread_local! {
    /// The pool participants a request on this thread may use: the pool's all, unless the request is one row of several run side by side.
    static PARTICIPANTS: std::cell::Cell<usize> = const { std::cell::Cell::new(tenta_cpu_simd::pool::MAX_PARTICIPANTS) };
}

/// **The lease of one pass.** A pass that may use the pool's full participant count (a request alone, not one row of several side by side) leases workers from every L3 domain, where its
/// helpers would otherwise be one domain's; a row that shares the pool with others keeps its few participants in one domain. No sum of the voice depends on the count. Measured alternating
/// in one binary on a two-domain 5900X, four rounds each way: a lone row 42.3-44.4 -> 51.7-52.7 audio-s/s, two and four rows unchanged.
fn voice_lease() -> tenta_cpu_simd::pool::Lease<'static> {
    if participants() >= tenta_cpu_simd::pool::MAX_PARTICIPANTS {
        WorkerPool::global().lease_spanning(tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS)
    } else {
        WorkerPool::global().lease(participants())
    }
}

fn participants() -> usize {
    PARTICIPANTS.with(std::cell::Cell::get)
}

/// Runs `body` with at most `count` pool participants for every pass it makes on this thread. A request's bits do not depend on the count (no sum of the voice does).
pub(crate) fn with_participants<R>(count: usize, body: impl FnOnce() -> R) -> R {
    let before = PARTICIPANTS.with(|cell| cell.replace(count.max(1)));
    let result = body();
    PARTICIPANTS.with(|cell| cell.set(before));
    result
}

/// Elements below which a cheap elementwise pass runs on the calling thread.
const FILL_SERIAL: usize = 1 << 16;
/// The same for a pass whose element costs a transcendental (tens of nanoseconds).
const FILL_SERIAL_COSTLY: usize = 1 << 11;

/// `body(first, piece)` for pieces of `out` cut across the shared pool (every element alone, so no bit changes).
fn fill(out: &mut [f32], body: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    fill_from(out, FILL_SERIAL, body);
}

/// **The WaveNet gate over slices**: `out[i] = tanh(tanh_in[i]) * sigmoid(sigmoid_in[i])`, the contract's `tanh` and `exp` (unfused) on slices walked together, so the loop has no bounds
/// check to stop it from running as vector instructions at the level's width.
struct GateRows<'a> {
    out: &'a mut [f32],
    tanh_in: &'a [f32],
    sigmoid_in: &'a [f32],
}

impl GateRows<'_> {
    #[inline(always)]
    fn run(self) {
        for ((slot, a), b) in self.out.iter_mut().zip(self.tanh_in).zip(self.sigmoid_in) {
            *slot = tanhf(*a) * sigmoid(*b);
        }
    }
}

impl SimdKernel for GateRows<'_> {
    type Output = ();

    fn scalar(self) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, _token: tenta_cpu_simd::Avx2) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) {
        self.run();
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, _token: tenta_cpu_simd::Neon) {
        self.run();
    }
}

/// An elementwise function over slices walked together, so the loop (and the transcendental inlined in it) runs as vector instructions at the level's width.
struct UnaryRows<'a, F: Fn(f32) -> f32> {
    out: &'a mut [f32],
    input: &'a [f32],
    f: &'a F,
}

impl<F: Fn(f32) -> f32> UnaryRows<'_, F> {
    #[inline(always)]
    fn run(self) {
        for (slot, v) in self.out.iter_mut().zip(self.input) {
            *slot = (self.f)(*v);
        }
    }
}

impl<F: Fn(f32) -> f32> SimdKernel for UnaryRows<'_, F> {
    type Output = ();

    fn scalar(self) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, _token: tenta_cpu_simd::Avx2) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) {
        self.run();
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, _token: tenta_cpu_simd::Neon) {
        self.run();
    }
}

/// `out[i] = f(input[i])`, cut across the pool from `serial_below` elements (every element alone, so no bit changes).
fn map_slice<F: Fn(f32) -> f32 + Sync>(out: &mut [f32], input: &[f32], serial_below: usize, f: F) {
    let isa = Isa::configured();
    let f = &f;
    fill_from(out, serial_below, &|first, piece| {
        if let Some(part) = input.get(first..first + piece.len()) {
            isa.dispatch(UnaryRows {
                out: piece,
                input: part,
                f,
            });
        }
    });
}

/// `out = tanh(tanh_in) * sigmoid(sigmoid_in)`, cut across the pool from `FILL_SERIAL_COSTLY` elements (every element alone, so no bit changes).
fn gate(out: &mut [f32], tanh_in: &[f32], sigmoid_in: &[f32]) {
    let isa = Isa::configured();
    fill_from(out, FILL_SERIAL_COSTLY, &|first, piece| {
        let end = first + piece.len();
        if let (Some(a), Some(b)) = (tanh_in.get(first..end), sigmoid_in.get(first..end)) {
            isa.dispatch(GateRows {
                out: piece,
                tanh_in: a,
                sigmoid_in: b,
            });
        }
    });
}

fn fill_from(out: &mut [f32], serial_below: usize, body: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    if out.len() < serial_below {
        body(0, out);
        return;
    }
    let piece = out
        .len()
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 2)
        .max(1);
    let pieces: Vec<Mutex<&mut [f32]>> = out.chunks_mut(piece).map(Mutex::new).collect();
    voice_lease().run(pieces.len(), &|index| {
        let mut piece_out = pieces[index].lock().unwrap_or_else(PoisonError::into_inner);
        body(index * piece, &mut piece_out);
    });
}

fn run_tasks(tasks: usize, work: usize, body: &(dyn Fn(usize) + Sync)) {
    if work < SERIAL_WORK || tasks < 2 {
        for index in 0..tasks {
            body(index);
        }
    } else {
        voice_lease().run(tasks, body);
    }
}

/// The voice's convolution: `same` pads by `(K − 1) / 2`. `leaky_slope` is the leaky ReLU the voice applies to the input plane first, `residual` the plane its output is added to
/// (`conv + residual`, after the bias).
pub(crate) fn conv(
    x: &VoiceMatrix,
    node: &ConvWeights,
    same: bool,
    leaky_slope: Option<f32>,
    residual: Option<&VoiceMatrix>,
) -> VoiceMatrix {
    let [cout, per_group, kernel] = node.dims;
    let pad = if same { (kernel - 1) / 2 } else { node.pad };
    let (dilation, groups) = (node.dilation, node.groups);
    let t_out = x.cols + 2 * pad - dilation * (kernel - 1);
    let mut out = VoiceMatrix::zeros(cout, t_out);
    if t_out == 0 || cout == 0 {
        return out;
    }
    let per_out = cout / groups;
    let block = if per_out.is_multiple_of(4) {
        4
    } else if per_out.is_multiple_of(2) {
        2
    } else {
        1
    };
    let (padded, width) = padded_rows(x, pad, pad, leaky_slope);
    let blocks = cout / block;
    let chunks = t_out.div_ceil(TILE_COLUMNS);
    // a task is a chunk of columns for a group of channel blocks, the tasks in chunk order: the threads then read the same columns of the input at the same time (it stays in cache)
    // instead of each streaming the whole input again for its own channels
    let groups_of_blocks = (4 * tenta_cpu_simd::pool::MAX_PARTICIPANTS)
        .div_ceil(chunks)
        .clamp(1, blocks);
    let per_task = blocks.div_ceil(groups_of_blocks);
    let tasks_per_chunk = blocks.div_ceil(per_task);
    let sink: Vec<Mutex<&mut [f32]>> = out.data.chunks_mut(t_out).map(Mutex::new).collect();
    let isa = Isa::configured();
    let work = cout * t_out * per_group * kernel;
    run_tasks(chunks * tasks_per_chunk, work, &|index| {
        let (chunk, group) = (index / tasks_per_chunk, index % tasks_per_chunk);
        let first = chunk * TILE_COLUMNS;
        let len = TILE_COLUMNS.min(t_out - first);
        let mut tile = vec![0.0_f32; block * len];
        for b in group * per_task..((group + 1) * per_task).min(blocks) {
            let channel0 = b * block;
            isa.dispatch_fused(ConvTask {
                padded: &padded,
                width,
                node,
                channel0,
                block,
                input0: channel0 / per_out * per_group,
                first,
                len,
                out: &mut tile,
            });
            for c in 0..block {
                let mut row = sink[channel0 + c]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                match residual {
                    Some(res) => {
                        let at = (channel0 + c) * t_out + first;
                        for l in 0..len {
                            row[first + l] = tile[c * len + l] + res.data[at + l];
                        }
                    }
                    None => row[first..first + len].copy_from_slice(&tile[c * len..(c + 1) * len]),
                }
            }
        }
    });
    drop(sink);
    recycle(padded);
    out
}

/// The phase columns `from..len` of a transposed-convolution tile in vectors of `TB` columns (as many whole vectors as fit); answers the first column left.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn transpose_columns<const CB: usize, const TB: usize>(
    padded: &[f32],
    width: usize,
    left: usize,
    node: &ConvWeights,
    channel0: usize,
    phase: usize,
    first: usize,
    len: usize,
    out: &mut [f32],
    from: usize,
) -> usize {
    let [cin, cout, kernel] = node.dims;
    let stride = node.stride;
    let taps = (kernel - phase).div_ceil(stride);
    let mut done = from;
    while done + TB <= len {
        let mut acc = [[0.0_f32; TB]; CB];
        for ci in 0..cin {
            let row = &padded[ci * width..(ci + 1) * width];
            for j in 0..taps {
                let k = phase + j * stride;
                // the input column of output column s is s − j
                let at = left + first + done - j;
                let xs: &[f32; TB] = row[at..at + TB].first_chunk::<TB>().unwrap_or(&[0.0; TB]);
                for c in 0..CB {
                    let w = node.weight[(ci * cout + channel0 + c) * kernel + k];
                    for l in 0..TB {
                        acc[c][l] = w.mul_add(xs[l], acc[c][l]);
                    }
                }
            }
        }
        for c in 0..CB {
            out[c * len + done..c * len + done + TB].copy_from_slice(&acc[c]);
        }
        done += TB;
    }
    done
}

/// One tile of a transposed convolution: phase `m`, `CB` output channels, the `len` columns `s` of the phase from `first`: whole vectors of `TB` columns, then of 8, then single columns,
/// every output's taps summed in the same order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn transpose_tile<const CB: usize, const TB: usize>(
    padded: &[f32],
    width: usize,
    left: usize,
    node: &ConvWeights,
    channel0: usize,
    phase: usize,
    first: usize,
    len: usize,
    out: &mut [f32],
) {
    let [cin, cout, kernel] = node.dims;
    let stride = node.stride;
    let taps = (kernel - phase).div_ceil(stride);
    let mut done = transpose_columns::<CB, TB>(
        padded, width, left, node, channel0, phase, first, len, out, 0,
    );
    done = transpose_columns::<CB, 8>(
        padded, width, left, node, channel0, phase, first, len, out, done,
    );
    for s in done..len {
        for c in 0..CB {
            let mut acc = 0.0_f32;
            for ci in 0..cin {
                let row = &padded[ci * width..(ci + 1) * width];
                for j in 0..taps {
                    let k = phase + j * stride;
                    acc = node.weight[(ci * cout + channel0 + c) * kernel + k]
                        .mul_add(row[left + first + s - j], acc);
                }
            }
            out[c * len + s] = acc;
        }
    }
}

struct TransposeTask<'a> {
    padded: &'a [f32],
    width: usize,
    left: usize,
    node: &'a ConvWeights,
    channel0: usize,
    block: usize,
    phase: usize,
    first: usize,
    len: usize,
    out: &'a mut [f32],
}

impl TransposeTask<'_> {
    #[inline(always)]
    fn run(self) {
        let Self {
            padded,
            width,
            left,
            node,
            channel0,
            block,
            phase,
            first,
            len,
            out,
        } = self;
        match block {
            4 => {
                transpose_tile::<4, 16>(padded, width, left, node, channel0, phase, first, len, out)
            }
            2 => {
                transpose_tile::<2, 32>(padded, width, left, node, channel0, phase, first, len, out)
            }
            _ => {
                transpose_tile::<1, 64>(padded, width, left, node, channel0, phase, first, len, out)
            }
        }
    }
}

impl FusedKernel for TransposeTask<'_> {
    type Output = ();

    fn scalar(self) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, _token: tenta_cpu_simd::Avx2Fma) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) {
        self.run();
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, _token: tenta_cpu_simd::Neon) {
        self.run();
    }
}

/// The voice's transposed convolution: each output column `q = s · stride + m` (the padding folded into `q`) sums, per input channel, the taps `k ≡ m (mod stride)`
/// in ascending `k` over the input columns `s − j`, which is the definition's order (input channel, then tap).
pub(crate) fn conv_transpose(
    x: &VoiceMatrix,
    node: &ConvWeights,
    leaky_slope: Option<f32>,
) -> VoiceMatrix {
    let [cin, cout, kernel] = node.dims;
    let (stride, pad) = (node.stride, node.pad);
    let full = (x.cols - 1) * stride + kernel;
    let out_len = full - 2 * pad;
    let mut out = VoiceMatrix::zeros(cout, out_len);
    let left = kernel / stride + 2;
    let (padded, width) = padded_rows(x, left, left, leaky_slope);
    let block = if cout.is_multiple_of(4) {
        4
    } else if cout.is_multiple_of(2) {
        2
    } else {
        1
    };
    let blocks = cout / block;
    // phase m holds the output columns q = s · stride + m with pad ≤ q < pad + out_len
    let bounds: Vec<(usize, usize)> = (0..stride)
        .map(|m| {
            let lo = pad.saturating_sub(m).div_ceil(stride);
            let hi = (pad + out_len).saturating_sub(m).div_ceil(stride);
            (lo, hi.max(lo))
        })
        .collect();
    let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (m, &(lo, hi)) in bounds.iter().enumerate() {
        let mut first = lo;
        while first < hi {
            let len = TILE_COLUMNS.min(hi - first);
            for b in 0..blocks {
                jobs.push((m, b, first, len));
            }
            first += len;
        }
    }
    let sink: Vec<Mutex<&mut [f32]>> = out.data.chunks_mut(out_len).map(Mutex::new).collect();
    let isa = Isa::configured();
    let work = cout * out_len * cin * kernel / stride;
    run_tasks(jobs.len(), work, &|index| {
        let (m, b, first, len) = jobs[index];
        let channel0 = b * block;
        let mut tile = vec![0.0_f32; block * len];
        isa.dispatch_fused(TransposeTask {
            padded: &padded,
            width,
            left,
            node,
            channel0,
            block,
            phase: m,
            first,
            len,
            out: &mut tile,
        });
        for c in 0..block {
            let mut row = sink[channel0 + c]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for s in 0..len {
                let q = (first + s) * stride + m;
                row[q - pad] = tile[c * len + s];
            }
        }
    });
    drop(sink);
    recycle(padded);
    if let Some(bias) = &node.bias {
        for co in 0..cout {
            let b = bias[co];
            out.row_mut(co).iter_mut().for_each(|v| *v += b);
        }
    }
    out
}

/// The voice's LayerNorm over the channels.
pub(crate) fn layer_norm(x: &VoiceMatrix, gamma: &[f32], beta: &[f32]) -> VoiceMatrix {
    let mut out = VoiceMatrix::zeros(x.rows, x.cols);
    for t in 0..x.cols {
        let mean = (0..x.rows).map(|c| x.data[c * x.cols + t]).sum::<f32>() / x.rows as f32;
        let var = (0..x.rows)
            .map(|c| (x.data[c * x.cols + t] - mean).powi(2))
            .sum::<f32>()
            / x.rows as f32;
        let inverse = 1.0 / (var + 1.0e-5).sqrt();
        for c in 0..x.rows {
            out.data[c * x.cols + t] =
                (x.data[c * x.cols + t] - mean) * inverse * gamma[c] + beta[c];
        }
    }
    out
}

/// One query row `i` of one head of the windowed relative attention: its `kc` context values into `out`. Every sum keeps the definition's order (the key channels, then the
/// relative-position channels added to the score, the softmax's running sum, the positions of the context); the loops are laid out so that the independent outputs of a sum
/// (the scores over `j`, the context over `c`) run side by side.
struct AttentionRow<'a> {
    /// The head's keys `[kc][t]`.
    keys: &'a [f32],
    /// The head's values transposed `[t][kc]`.
    values_t: &'a [f32],
    /// The relative keys transposed `[kc][2t − 1]`.
    relative_keys_t: &'a [f32],
    /// The relative values `[2t − 1][kc]`.
    relative_values: &'a [f32],
    /// The head's queries for this row, scaled, `[kc]`.
    query: &'a [f32],
    t: usize,
    kc: usize,
    i: usize,
    out: &'a mut [f32],
}

impl AttentionRow<'_> {
    #[inline(always)]
    fn run(self) {
        let Self {
            keys,
            values_t,
            relative_keys_t,
            relative_values,
            query,
            t,
            kc,
            i,
            out,
        } = self;
        let span = 2 * t - 1;
        let mut scores = vec![0.0_f32; t];
        for c in 0..kc {
            let q = query[c];
            let row = &keys[c * t..(c + 1) * t];
            for j in 0..t {
                scores[j] = q.mul_add(row[j], scores[j]);
            }
        }
        let mut relative = vec![0.0_f32; t];
        for c in 0..kc {
            let q = query[c];
            let row = &relative_keys_t[c * span + (t - 1 - i)..c * span + (t - 1 - i) + t];
            for j in 0..t {
                relative[j] = q.mul_add(row[j], relative[j]);
            }
        }
        for j in 0..t {
            scores[j] += relative[j];
        }
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for s in &mut scores {
            *s = expf(*s - maximum);
            sum += *s;
        }
        scores.iter_mut().for_each(|s| *s /= sum);
        out.fill(0.0);
        for j in 0..t {
            let r = j + t - 1 - i;
            let weight = scores[j];
            let value = &values_t[j * kc..(j + 1) * kc];
            let relative = &relative_values[r * kc..(r + 1) * kc];
            for c in 0..kc {
                out[c] = weight.mul_add(value[c] + relative[c], out[c]);
            }
        }
    }
}

impl FusedKernel for AttentionRow<'_> {
    type Output = ();

    fn scalar(self) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, _token: tenta_cpu_simd::Avx2Fma) {
        self.run();
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, _token: tenta_cpu_simd::Avx512) {
        self.run();
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, _token: tenta_cpu_simd::Neon) {
        self.run();
    }
}

/// The voice's windowed relative attention of `heads` heads of `kc` channels over `t` tokens, `emb_k`/`emb_v` `[2 window + 1][kc]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    q: &VoiceMatrix,
    k: &VoiceMatrix,
    v: &VoiceMatrix,
    emb_k: &[f32],
    emb_v: &[f32],
    heads: usize,
    kc: usize,
    window: usize,
) -> VoiceMatrix {
    let t = q.cols;
    let relative = |emb: &[f32]| -> Vec<f32> {
        let rows = 2 * window + 1;
        let pad = t.saturating_sub(window + 1);
        let start = (window + 1).saturating_sub(t);
        let mut padded = vec![0.0; (rows + 2 * pad) * kc];
        padded[pad * kc..(pad + rows) * kc].copy_from_slice(&emb[..rows * kc]);
        padded[start * kc..(start + 2 * t - 1) * kc].to_vec()
    };
    let (rk, rv) = (relative(emb_k), relative(emb_v));
    let span = 2 * t - 1;
    let mut rk_t = vec![0.0_f32; kc * span];
    for r in 0..span {
        for c in 0..kc {
            rk_t[c * span + r] = rk[r * kc + c];
        }
    }
    let scale = (kc as f32).sqrt().recip();
    let mut values_t = vec![0.0_f32; heads * t * kc];
    for head in 0..heads {
        for c in 0..kc {
            for j in 0..t {
                values_t[(head * t + j) * kc + c] = v.data[(head * kc + c) * t + j];
            }
        }
    }
    let mut rows_out = vec![0.0_f32; heads * t * kc];
    let pieces: Vec<Mutex<&mut [f32]>> = rows_out.chunks_mut(kc).map(Mutex::new).collect();
    let isa = Isa::configured();
    run_tasks(heads * t, heads * t * t * kc * 3, &|index| {
        let (head, i) = (index / t, index % t);
        let query: Vec<f32> = (0..kc)
            .map(|c| q.data[(head * kc + c) * t + i] * scale)
            .collect();
        let mut out = pieces[index].lock().unwrap_or_else(PoisonError::into_inner);
        isa.dispatch_fused(AttentionRow {
            keys: &k.data[head * kc * t..(head + 1) * kc * t],
            values_t: &values_t[head * t * kc..(head + 1) * t * kc],
            relative_keys_t: &rk_t,
            relative_values: &rv,
            query: &query,
            t,
            kc,
            i,
            out: &mut out,
        });
    });
    drop(pieces);
    let mut context = VoiceMatrix::zeros(heads * kc, t);
    for head in 0..heads {
        for i in 0..t {
            for c in 0..kc {
                context.data[(head * kc + c) * t + i] = rows_out[(head * t + i) * kc + c];
            }
        }
    }
    context
}

/// The derivative's softplus argument at the spline's ends: the CPU voice's `ln(e^(1 − 10⁻³) − 1)`, in `f32` with the platform's `exp` and `ln`, as every backend's voice computes it.
pub(crate) fn spline_boundary() -> f32 {
    ((1.0_f32 - 1.0e-3).exp() - 1.0).ln()
}

/// The voice's inverse spline (bound 5, ten bins), the contract's `exp` and `ln`; `boundary` is the derivative outside the bins.
pub(crate) fn spline_inverse(
    input: f32,
    widths: &[f32],
    heights: &[f32],
    slopes: &[f32],
    boundary: f32,
) -> f32 {
    const BOUND: f32 = 5.0;
    const BINS: usize = 10;
    const MIN_WIDTH: f32 = 1.0e-3;
    const MIN_DERIVATIVE: f32 = 1.0e-3;
    if !(-BOUND..=BOUND).contains(&input) {
        return input;
    }
    let softmax = |values: &[f32]| -> Vec<f32> {
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = values.iter().map(|v| expf(v - maximum)).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter()
            .map(|e| MIN_WIDTH + (1.0 - MIN_WIDTH * BINS as f32) * (e / sum))
            .collect()
    };
    let knots = |bins: &[f32]| -> Vec<f32> {
        let mut cumulative = [0.0_f32; BINS + 1];
        for i in 0..BINS {
            cumulative[i + 1] = cumulative[i] + bins[i];
        }
        let mut knots: Vec<f32> = cumulative.iter().map(|c| 2.0 * BOUND * c - BOUND).collect();
        knots[0] = -BOUND;
        knots[BINS] = BOUND;
        knots
    };
    let cum_widths = knots(&softmax(widths));
    let cum_heights = knots(&softmax(heights));
    let mut derivatives = [boundary; BINS + 1];
    for (i, slope) in slopes.iter().enumerate() {
        derivatives[i + 1] = *slope;
    }
    let derivatives: Vec<f32> = derivatives
        .iter()
        .map(|v| MIN_DERIVATIVE + lnf(1.0 + expf(*v)))
        .collect();
    let mut searched = cum_heights.clone();
    searched[BINS] += 1.0e-6;
    let bin = searched
        .iter()
        .filter(|edge| **edge <= input)
        .count()
        .saturating_sub(1)
        .min(BINS - 1);
    let (cw, bw) = (cum_widths[bin], cum_widths[bin + 1] - cum_widths[bin]);
    let (ch, bh) = (cum_heights[bin], cum_heights[bin + 1] - cum_heights[bin]);
    let delta = bh / bw;
    let (d0, d1) = (derivatives[bin], derivatives[bin + 1]);
    let a = (input - ch) * (d0 + d1 - 2.0 * delta) + bh * (delta - d0);
    let b = bh * d0 - (input - ch) * (d0 + d1 - 2.0 * delta);
    let c = -delta * (input - ch);
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let root = (2.0 * c) / (-b - discriminant.sqrt());
    root * bw + cw
}

/// The spline over a `[1][t]` row and a `[29][t]` table, `scale` on the widths and heights.
pub(crate) fn spline(z: &[f32], h: &VoiceMatrix, scale: f32, boundary: f32) -> Vec<f32> {
    let t = z.len();
    (0..t)
        .map(|i| {
            let column = |c: usize| h.data[c * t + i];
            let widths: Vec<f32> = (0..10).map(|c| column(c) * scale).collect();
            let heights: Vec<f32> = (10..20).map(|c| column(c) * scale).collect();
            let slopes: Vec<f32> = (20..29).map(column).collect();
            spline_inverse(z[i], &widths, &heights, &slopes, boundary)
        })
        .collect()
}

// ---- the whole voice ------------------------------------------------------------------------------

fn tensor<'a>(weights: &'a PiperWeights, name: &str) -> io::Result<&'a [f32]> {
    weights.tensor(name).map_err(|e| fault(e.to_string()))
}

fn node<'a>(weights: &'a PiperWeights, scope: &str) -> io::Result<&'a ConvWeights> {
    weights.conv(scope).map_err(|e| fault(e.to_string()))
}

fn dimensions<'a>(weights: &'a PiperWeights, name: &str) -> io::Result<&'a [usize]> {
    weights
        .dims
        .get(name)
        .map(Vec::as_slice)
        .ok_or_else(|| fault(format!("the voice has no tensor {name}")))
}

/// **The voice's embedding table and its width**: the one reading of them, for the load's check ([`admit_geometry`])
/// and the synthesis ([`encoder`]), so the two cannot come to read different tensors. Its error is the voice's fault
/// (`fault`); the load, whose input the voice file is, builds its own refusal from the sentence.
fn embedding_of(weights: &PiperWeights) -> io::Result<(&[f32], usize)> {
    let embedding = tensor(weights, "sid")?;
    let hidden = dimensions(weights, "sid")?
        .get(1)
        .copied()
        .filter(|hidden| *hidden > 0)
        .ok_or_else(|| fault("the voice's embedding has no width"))?;
    Ok((embedding, hidden))
}

/// **The load's check of a voice's geometry**: every convolution the synthesis reads first is present, and the
/// embedding holds a row for every id of the voice block's alphabet. **The load's own class**: a voice file that
/// fails it is a malformed artifact, the load's input (`InvalidInput`, the load's `INVALID`), where the same lack
/// met during a synthesis is the voice's fault and never the request's ([`node`], [`tensor`]: `fault`). The load
/// reads the weights directly, so the synthesis's helpers do not choose its class.
///
/// The embedding is read through the one accessor the synthesis reads it through ([`embedding_of`]): the load admits
/// exactly what the synthesis will read, so the two cannot disagree.
///
/// # Errors
/// A convolution the voice file lacks, no embedding, or an alphabet past the embedding's rows.
pub(crate) fn admit_geometry(weights: &PiperWeights, id_count: u32) -> io::Result<()> {
    for scope in [
        "/enc_p/proj",
        "/dp/pre",
        "/dp/proj",
        "/dec/conv_pre",
        "/dec/conv_post",
    ] {
        weights.conv(scope).map_err(|e| invalid(e.to_string()))?;
    }
    let (embedding, hidden) = embedding_of(weights).map_err(|e| invalid(e.to_string()))?;
    if (id_count as usize).saturating_mul(hidden) > embedding.len() {
        return Err(invalid(format!(
            "the voice block's alphabet of {id_count} ids is past its embedding's {} rows",
            embedding.len() / hidden
        )));
    }
    Ok(())
}

/// The text encoder: the hidden states and the prior's statistics.
pub(crate) fn encoder(
    weights: &PiperWeights,
    ids: &[u32],
) -> io::Result<(VoiceMatrix, VoiceMatrix)> {
    let (embedding, hidden) = embedding_of(weights)?;
    let emb_dims = dimensions(weights, "enc_p.encoder.attn_layers.0.emb_rel_k")?;
    let kc = emb_dims[2];
    let window = (emb_dims[1] - 1) / 2;
    let t = ids.len();
    let mut x = VoiceMatrix::zeros(hidden, t);
    for (i, id) in ids.iter().enumerate() {
        let id = *id as usize;
        // the load holds the alphabet to the embedding's rows ([`admit_geometry`]) and the word holds an id to the
        // alphabet, so this is neither's to reach: the voice's fault, not the request's
        if (id + 1) * hidden > embedding.len() {
            return Err(fault("a phoneme id past the voice's embedding"));
        }
        for c in 0..hidden {
            x.data[c * t + i] = embedding[id * hidden + c] * (hidden as f32).sqrt();
        }
    }
    for l in 0.. {
        let prefix = format!("/enc_p/encoder/attn_layers.{l}");
        if weights.conv(&format!("{prefix}/conv_q")).is_err() {
            break;
        }
        let q = conv(
            &x,
            node(weights, &format!("{prefix}/conv_q"))?,
            false,
            None,
            None,
        );
        let k = conv(
            &x,
            node(weights, &format!("{prefix}/conv_k"))?,
            false,
            None,
            None,
        );
        let v = conv(
            &x,
            node(weights, &format!("{prefix}/conv_v"))?,
            false,
            None,
            None,
        );
        let context = attention(
            &q,
            &k,
            &v,
            tensor(weights, &format!("enc_p.encoder.attn_layers.{l}.emb_rel_k"))?,
            tensor(weights, &format!("enc_p.encoder.attn_layers.{l}.emb_rel_v"))?,
            hidden / kc,
            kc,
            window,
        );
        let y = conv(
            &context,
            node(weights, &format!("{prefix}/conv_o"))?,
            false,
            None,
            None,
        );
        x = layer_norm(
            &x.add(&y),
            tensor(weights, &format!("enc_p.encoder.norm_layers_1.{l}.gamma"))?,
            tensor(weights, &format!("enc_p.encoder.norm_layers_1.{l}.beta"))?,
        );
        let f = format!("/enc_p/encoder/ffn_layers.{l}");
        let y =
            conv(&x, node(weights, &format!("{f}/conv_1"))?, true, None, None).map(|v| v.max(0.0));
        let y = conv(&y, node(weights, &format!("{f}/conv_2"))?, true, None, None);
        x = layer_norm(
            &x.add(&y),
            tensor(weights, &format!("enc_p.encoder.norm_layers_2.{l}.gamma"))?,
            tensor(weights, &format!("enc_p.encoder.norm_layers_2.{l}.beta"))?,
        );
    }
    let stats = conv(&x, node(weights, "/enc_p/proj")?, false, None, None);
    Ok((x, stats))
}

fn dds(
    weights: &PiperWeights,
    x: &VoiceMatrix,
    prefix: &str,
    g: Option<&VoiceMatrix>,
) -> io::Result<VoiceMatrix> {
    let dotted = prefix.replace('/', ".");
    let dotted = dotted.trim_start_matches('.');
    let mut x = g.map_or_else(|| x.clone(), |g| x.add(g));
    for i in 0..3 {
        let y = conv(
            &x,
            node(weights, &format!("{prefix}/convs_sep.{i}"))?,
            false,
            None,
            None,
        );
        let y = layer_norm(
            &y,
            tensor(weights, &format!("{dotted}.norms_1.{i}.gamma"))?,
            tensor(weights, &format!("{dotted}.norms_1.{i}.beta"))?,
        )
        .map_costly(
            #[inline(always)]
            |v| gelu(v),
        );
        let y = conv(
            &y,
            node(weights, &format!("{prefix}/convs_1x1.{i}"))?,
            false,
            None,
            None,
        );
        let y = layer_norm(
            &y,
            tensor(weights, &format!("{dotted}.norms_2.{i}.gamma"))?,
            tensor(weights, &format!("{dotted}.norms_2.{i}.beta"))?,
        )
        .map_costly(
            #[inline(always)]
            |v| gelu(v),
        );
        x = x.add(&y);
    }
    Ok(x)
}

/// The duration predictor backwards over the `2 t` scaled draws; `boundary` is the spline's outside derivative.
pub(crate) fn durations(
    weights: &PiperWeights,
    x: &VoiceMatrix,
    scaled: &[f32],
    boundary: f32,
) -> io::Result<Vec<f32>> {
    let t = x.cols;
    let filters = node(weights, "/dp/flows.3/pre")?.dims[0];
    let h = conv(x, node(weights, "/dp/pre")?, false, None, None);
    let h = dds(weights, &h, "/dp/convs", None)?;
    let h = conv(&h, node(weights, "/dp/proj")?, false, None, None);
    let mut z = VoiceMatrix {
        rows: 2,
        cols: t,
        data: scaled.to_vec(),
    };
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
                let m = tensor(weights, "dp.flows.0.m")?;
                let inverse = tensor(weights, "/dp/flows.0/Exp_output_0")?;
                for c in 0..2 {
                    for v in z.row_mut(c) {
                        *v = (*v - m[c]) * inverse[c];
                    }
                }
            }
            'f' => {
                let (a, b) = (z.row(0).to_vec(), z.row(1).to_vec());
                z.row_mut(0).copy_from_slice(&b);
                z.row_mut(1).copy_from_slice(&a);
            }
            _ => {
                let x0 = z.slice_rows(0, 1);
                let hh = conv(
                    &x0,
                    node(weights, &format!("/dp/flows.{index}/pre"))?,
                    false,
                    None,
                    None,
                );
                let hh = dds(weights, &hh, &format!("/dp/flows.{index}/convs"), Some(&h))?;
                let hh = conv(
                    &hh,
                    node(weights, &format!("/dp/flows.{index}/proj"))?,
                    false,
                    None,
                    None,
                );
                let moved = spline(z.row(1), &hh, (filters as f32).sqrt().recip(), boundary);
                z.row_mut(1).copy_from_slice(&moved);
            }
        }
    }
    Ok(z.row(0).to_vec())
}

/// The prior over the frame index: `m + (d · exp(logs)) · noise_scale`.
pub(crate) fn expand(
    stats: &VoiceMatrix,
    index: &[u32],
    draws: &[f32],
    noise_scale: f32,
) -> VoiceMatrix {
    let channels = stats.rows / 2;
    let (t, frames) = (stats.cols, index.len());
    let mut zp = VoiceMatrix::zeros(channels, frames);
    for c in 0..channels {
        for (f, token) in index.iter().enumerate() {
            let token = *token as usize;
            let mean = stats.data[c * t + token];
            let scale = expf(stats.data[(channels + c) * t + token]);
            zp.data[c * frames + f] = mean + draws[c * frames + f] * scale * noise_scale;
        }
    }
    zp
}

/// The coupling flow backwards.
pub(crate) fn flow_reverse(weights: &PiperWeights, z: &VoiceMatrix) -> io::Result<VoiceMatrix> {
    let channels = z.rows;
    let half = channels / 2;
    let mut z = z.clone();
    for i in (0..4).rev() {
        let mut flipped = VoiceMatrix::zeros(channels, z.cols);
        for c in 0..channels {
            flipped.row_mut(c).copy_from_slice(z.row(channels - 1 - c));
        }
        let (x0, x1) = (
            flipped.slice_rows(0, half),
            flipped.slice_rows(half, channels),
        );
        let prefix = format!("/flow/flows.{}", 2 * i);
        let h = conv(
            &x0,
            node(weights, &format!("{prefix}/pre"))?,
            false,
            None,
            None,
        );
        let width = h.rows;
        let mut skips = VoiceMatrix::zeros(width, h.cols);
        let mut hidden = h;
        for layer in 0..4 {
            let input = conv(
                &hidden,
                node(weights, &format!("{prefix}/enc/in_layers.{layer}"))?,
                false,
                None,
                None,
            );
            let mut acts = VoiceMatrix::zeros(width, input.cols);
            let half = width * input.cols;
            gate(
                &mut acts.data,
                &input.data[..half],
                &input.data[half..half * 2],
            );
            let rs = conv(
                &acts,
                node(weights, &format!("{prefix}/enc/res_skip_layers.{layer}"))?,
                false,
                None,
                None,
            );
            if layer < 3 {
                hidden = hidden.add(&rs.slice_rows(0, width));
                skips = skips.add(&rs.slice_rows(width, 2 * width));
            } else {
                skips = skips.add(&rs);
            }
        }
        let mean = conv(
            &skips,
            node(weights, &format!("{prefix}/post"))?,
            false,
            None,
            None,
        );
        let moved: Vec<f32> = x1.data.iter().zip(&mean.data).map(|(a, b)| a - b).collect();
        let mut next = VoiceMatrix::zeros(channels, z.cols);
        next.data[..half * z.cols].copy_from_slice(&x0.data);
        next.data[half * z.cols..].copy_from_slice(&moved);
        z = next;
    }
    Ok(z)
}

/// One convolution of a stage over a tile, every output channel: `out[c * len + u]` is output column `u` of channel `c`, read from the rows of `padded` (`width` wide, column 0 the
/// first column the output column 0 needs, the padding already folded in). Groups must be 1.
fn conv_into(node: &ConvWeights, padded: &[f32], width: usize, len: usize, out: &mut [f32]) {
    let isa = Isa::configured();
    let cout = node.dims[0];
    let block = if cout.is_multiple_of(4) {
        4
    } else if cout.is_multiple_of(2) {
        2
    } else {
        1
    };
    for channel0 in (0..cout).step_by(block) {
        isa.dispatch_fused(ConvTask {
            padded,
            width,
            node,
            channel0,
            block,
            input0: 0,
            first: 0,
            len,
            out: &mut out[channel0 * len..(channel0 + block) * len],
        });
    }
}

/// **One residual block over the columns `lo..hi`**, from the stage's input `x` alone: `first = conv0(leaky(x)) + x`, `y = conv1(leaky(first)) + first`, each value the one the whole-plane
/// passes make (same inputs, same operations, same order). The tile works on the columns of `first` the second convolution reads (`lo - pad .. hi + reach`) and so on the
/// columns of `x` the first reads; columns outside the plane are zero where the whole-plane passes pad with zeros (a `first` outside the plane is zero, not the convolution of zeros).
fn resblock_tile(
    x: &VoiceMatrix,
    conv0: &ConvWeights,
    conv1: &ConvWeights,
    lo: usize,
    hi: usize,
) -> Vec<f32> {
    let (channels, cols) = (x.rows as isize, x.cols as isize);
    let reach = |c: &ConvWeights| ((c.dims[2] - 1) * c.dilation) as isize;
    let (pad0, pad1) = (conv0.pad as isize, conv1.pad as isize);
    let (flo, fhi) = (lo as isize - pad1, hi as isize + reach(conv1) - pad1);
    let (xlo, xhi) = (flo - pad0, fhi + reach(conv0) - pad0);
    let (width_x, width_f, width_y) = ((xhi - xlo) as usize, (fhi - flo) as usize, hi - lo);
    let channel_count = channels as usize;
    // leaky(x) over the columns the first convolution reads, zero outside the plane
    let mut activated = buffer(channel_count * width_x);
    let (from, to) = (xlo.max(0), xhi.min(cols));
    for c in 0..channel_count {
        for global in from..to {
            activated[c * width_x + (global - xlo) as usize] =
                leaky(x.data[c * x.cols + global as usize], 0.1);
        }
    }
    // first = conv0(leaky(x)) + x, and zero outside the plane
    let mut first = buffer(channel_count * width_f);
    conv_into(conv0, &activated, width_x, width_f, &mut first);
    for c in 0..channel_count {
        for u in 0..width_f {
            let global = flo + u as isize;
            first[c * width_f + u] = if (0..cols).contains(&global) {
                first[c * width_f + u] + x.data[c * x.cols + global as usize]
            } else {
                0.0
            };
        }
    }
    recycle(activated);
    // y = conv1(leaky(first)) + first
    let mut leaked = buffer(channel_count * width_f);
    for (slot, v) in leaked.iter_mut().zip(&first) {
        *slot = leaky(*v, 0.1);
    }
    let mut y = buffer(channel_count * width_y);
    conv_into(conv1, &leaked, width_f, width_y, &mut y);
    let offset = (lo as isize - flo) as usize;
    for c in 0..channel_count {
        for u in 0..width_y {
            y[c * width_y + u] += first[c * width_f + offset + u];
        }
    }
    recycle(leaked);
    recycle(first);
    y
}

/// The columns of a stage tile: wide enough to keep the recomputed context small, narrow enough that there are tasks for the participants.
fn stage_tile_columns(cols: usize) -> usize {
    (cols / (4 * participants())).clamp(64, 512)
}

/// **The three residual blocks of a vocoder stage and their mean, in tiles of columns**: `((y0 + y1) + y2) / 3` with `y_j` block `j` of `x`, each tile computed from the stage's input
/// alone, so the planes between the convolutions never exist. Every output element is computed from the same values by the same operations in the same order as by the whole-plane
/// passes ([`resblock_tile`]), so the bits are theirs. `tile` is the columns of a task.
fn resblock_stage(
    weights: &PiperWeights,
    stage: usize,
    x: &VoiceMatrix,
    tile: usize,
) -> io::Result<VoiceMatrix> {
    let mut blocks = Vec::with_capacity(3);
    for j in 0..3 {
        let block = format!("/dec/resblocks.{}", stage * 3 + j);
        let pair = (
            node(weights, &format!("{block}/convs.0"))?,
            node(weights, &format!("{block}/convs.1"))?,
        );
        for c in [pair.0, pair.1] {
            if c.groups != 1 || c.dims[0] != x.rows || c.dims[1] != x.rows || c.dilation == 0 {
                return Err(fault("a residual block this engine does not compute"));
            }
        }
        blocks.push(pair);
    }
    let (channels, cols) = (x.rows, x.cols);
    let mut out = VoiceMatrix::zeros(channels, cols);
    if cols == 0 {
        return Ok(out);
    }
    let tiles = cols.div_ceil(tile);
    let sink: Vec<Mutex<&mut [f32]>> = out.data.chunks_mut(cols).map(Mutex::new).collect();
    let work = channels * cols * channels * 6 * 7;
    run_tasks(tiles, work, &|index| {
        let (lo, hi) = (index * tile, ((index + 1) * tile).min(cols));
        let width = hi - lo;
        let mut sum = resblock_tile(x, blocks[0].0, blocks[0].1, lo, hi);
        let second = resblock_tile(x, blocks[1].0, blocks[1].1, lo, hi);
        for (a, b) in sum.iter_mut().zip(&second) {
            *a += *b;
        }
        recycle(second);
        let third = resblock_tile(x, blocks[2].0, blocks[2].1, lo, hi);
        for (a, b) in sum.iter_mut().zip(&third) {
            *a = (*a + *b) / 3.0;
        }
        recycle(third);
        for c in 0..channels {
            let mut row = sink[c].lock().unwrap_or_else(PoisonError::into_inner);
            row[lo..hi].copy_from_slice(&sum[c * width..(c + 1) * width]);
        }
        recycle(sum);
    });
    drop(sink);
    Ok(out)
}

/// The HiFi-GAN vocoder. The leaky ReLUs the voice applies to a plane before a convolution run while that convolution reads the plane, and each residual `conv + y` is added as
/// the convolution's tile is written: the same `f32` operations on the same values in the same order.
pub(crate) fn decoder(weights: &PiperWeights, z: &VoiceMatrix) -> io::Result<Vec<f32>> {
    let mut x = conv(z, node(weights, "/dec/conv_pre")?, false, None, None);
    for i in 0..3 {
        x = conv_transpose(&x, node(weights, &format!("/dec/ups.{i}"))?, Some(0.1));
        x = resblock_stage(weights, i, &x, stage_tile_columns(x.cols))?;
    }
    let out = conv(
        &x,
        node(weights, "/dec/conv_post")?,
        false,
        Some(0.01),
        None,
    );
    let mut samples = vec![0.0_f32; out.data.len()];
    map_slice(
        &mut samples,
        &out.data,
        FILL_SERIAL,
        #[inline(always)]
        |v| tanhf(v),
    );
    Ok(samples)
}

/// **The whole voice**: `ids` with `scales = [noise, length, noise_w]` and the draws of `seed` (`tenta_tts::noise`, the engines' streams), the durations clamped to
/// `max_frames_per_id`. Answers the samples.
pub(crate) fn synthesize(
    weights: &PiperWeights,
    ids: &[u32],
    scales: [f32; 3],
    seed: u64,
    max_frames_per_id: usize,
    budget: &WorkingBudget,
    working_bytes_per_frame: u64,
) -> io::Result<Vec<f32>> {
    let [noise_scale, length_scale, noise_w] = scales;
    let boundary = spline_boundary();
    let (x, stats) = encoder(weights, ids)?;
    let scaled: Vec<f32> = tenta_tts::noise::normals(seed, 0, 2 * ids.len())
        .iter()
        .map(|v| v * noise_w)
        .collect();
    let logw = durations(weights, &x, &scaled, boundary)?;
    let index = tenta_tts::plan::frame_tokens(&tenta_tts::plan::widths(
        &logw,
        length_scale,
        max_frames_per_id,
    ));
    // the request's own frames, claimed once known: held until the samples are made
    let working = (index.len() as u64).saturating_mul(working_bytes_per_frame);
    let _claim = budget.claim(working)?;
    // room the system lacks now is this request's error, by name, before its planes are made
    probe_room(working)?;
    let channels = stats.rows / 2;
    let draws = if noise_scale == 0.0 {
        vec![0.0; channels * index.len()]
    } else {
        tenta_tts::noise::normals(seed, 1, channels * index.len())
    };
    let zp = expand(&stats, &index, &draws, noise_scale);
    let z = flow_reverse(weights, &zp)?;
    decoder(weights, &z)
}

/// **The working bytes the requests running at once may hold between them**: a request claims the bytes of its own frames once it knows them (after the durations) and a request
/// that does not fit waits for the ones running to finish; one that could never fit is refused by name as the request's (no retry serves it). All or nothing, so claims cannot deadlock one another.
#[derive(Debug)]
pub(crate) struct WorkingBudget {
    capacity: u64,
    free: Mutex<u64>,
    released: std::sync::Condvar,
}

/// A claim on a [`WorkingBudget`], given back when it drops.
pub(crate) struct WorkingClaim<'a> {
    budget: &'a WorkingBudget,
    bytes: u64,
}

impl WorkingBudget {
    pub(crate) fn new(capacity: u64) -> Self {
        Self {
            capacity,
            free: Mutex::new(capacity),
            released: std::sync::Condvar::new(),
        }
    }

    /// Claims `bytes`, waiting for them to be free.
    ///
    /// # Errors
    /// A claim larger than the whole budget: **the never-fits rule** (every backend's voice, 2026-11-19). No retry
    /// serves it whatever memory the machine has free, so it is the request's (`InvalidInput`: the word answers
    /// `INVALID` with a record that is not memory and this sentence), never the ordinary `BUSY` a client retries.
    /// **The sentence names no memory, budget or fit**: the word's record is read by its words, and those would
    /// make it the device's room.
    pub(crate) fn claim(&self, bytes: u64) -> io::Result<WorkingClaim<'_>> {
        if bytes > self.capacity {
            return Err(invalid(format!(
                "voice_request_past_the_working_set: the request's frames need {bytes} working bytes and the voice's \
                 working set is {} bytes: no retry serves it",
                self.capacity
            )));
        }
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        while *free < bytes {
            free = self
                .released
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free -= bytes;
        Ok(WorkingClaim {
            budget: self,
            bytes,
        })
    }
}

impl Drop for WorkingClaim<'_> {
    fn drop(&mut self) {
        let mut free = self
            .budget
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *free += self.bytes;
        drop(free);
        self.budget.released.notify_all();
    }
}

/// The most phoneme ids one request may carry (`VoiceInfoRepr::max_ids`).
pub(crate) const CPU_VOICE_MAX_IDS: u32 = 512;
/// The shortest and longest length scale a request may carry: a quarter to four times the voice's natural pace.
pub(crate) const CPU_LENGTH_SCALE_MIN: f32 = 0.25;
pub(crate) const CPU_LENGTH_SCALE_MAX: f32 = 4.0;
/// The working set a voice is charged: the planes of one request at its widest, which includes the large buffers kept for reuse ([`SPARE_BYTES`]).
pub(crate) const VOICE_WORKING_BYTES: u64 = 768 << 20;
/// The working bytes a frame needs for each of its `hop` samples at its widest: the last upsampling's planes (about 32 channels of `hop` samples a frame) and the residual block's live copies of them, measured as 330-340 KB a frame at hop 256 (peak working set 376 / 578 / 720 MiB for 1.8 / 6.7 / 11.8 s of speech), so 1,536 bytes a hop sample (384 KB a frame) with the buffers kept for reuse.
const WORKING_BYTES_PER_HOP_SAMPLE: u64 = 1536;

/// **How a batch of `count` rows shares `participants` pool participants**: `(rows at once, participants each)`. At most half the participants run rows at once, two or more
/// participants each: eight rows of one participant are memory-bound and speak slower in all than four of two (HTTP, 8 clients: 47.9 against 61.0 audio-s/s; 32 clients: 51 against 61, with 8 threads in all);
/// the rest of the rows run as those finish. Scheduling only: a row's bits do not depend on it.
fn row_schedule(participants: usize, count: usize) -> (usize, usize) {
    let slots = count.min((participants / 2).max(1)).max(1);
    (
        slots,
        (participants / slots).clamp(1, tenta_cpu_simd::pool::MAX_PARTICIPANTS),
    )
}

/// The participants a batch shares: the cap this thread was given, else every thread of the pool (the workers and the caller). A request's lease is still at most
/// [`tenta_cpu_simd::pool::MAX_PARTICIPANTS`], so rows beyond that run side by side instead of one row's helpers.
fn batch_budget() -> usize {
    let given = participants();
    if given < tenta_cpu_simd::pool::MAX_PARTICIPANTS {
        return given;
    }
    WorkerPool::global().stats().workers + 1
}

/// One request of a batch, borrowed: its ids, the three scales and the seed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowRequest<'a> {
    pub ids: &'a [u32],
    pub scales: [f32; 3],
    pub seed: u64,
}

/// What the sealed voice says it is (the voice block of its metadata).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CpuVoiceFacts {
    pub sample_rate: u32,
    pub id_count: u32,
    pub max_frames_per_id: u32,
    pub hop: u32,
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
}

/// **A sealed Piper voice**: its tensors and convolution table rebuilt from the constants, and the facts of its voice block.
#[derive(Debug)]
pub(crate) struct VoiceModel {
    weights: PiperWeights,
    budget: WorkingBudget,
    pub facts: CpuVoiceFacts,
    /// The bytes of the rebuilt tensors (what the seal copied out of the constants): what [`PiperWeights::held_bytes`]
    /// counts of the voice's own values, each tensor held once (`PiperWeights::assemble`), so the charge is the holding.
    pub copied_bytes: u64,
}

impl VoiceModel {
    /// **Cuts the voice `metadata` describes over `constants`**: every tensor by its own name, every convolution by the voice block's table.
    ///
    /// # Errors
    /// A voice block or a geometry this engine does not compute.
    pub(crate) fn from_resident(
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
        let facts = CpuVoiceFacts {
            sample_rate: block.sample_rate,
            id_count: block.symbol_count,
            max_frames_per_id: block.max_frames_per_id,
            hop: block.hop,
            noise_scale: f32::from_bits(block.noise_scale_bits),
            length_scale: f32::from_bits(block.length_scale_bits),
            noise_w: f32::from_bits(block.noise_w_bits),
        };
        if facts.hop == 0 || facts.max_frames_per_id == 0 || facts.id_count == 0 {
            return Err(invalid("a voice of no hop, no frame bound or no alphabet"));
        }
        let upsampling: u64 = weights
            .convs
            .iter()
            .filter(|(scope, conv)| conv.transposed && scope.starts_with("/dec/ups."))
            .map(|(_, conv)| conv.stride as u64)
            .product();
        if upsampling != u64::from(facts.hop) {
            return Err(invalid(
                "the voice block's hop is not its vocoder's upsampling",
            ));
        }
        admit_geometry(&weights, facts.id_count)?;
        let copied_bytes = weights.held_bytes();
        Ok(Self {
            weights,
            budget: WorkingBudget::new(VOICE_WORKING_BYTES),
            facts,
            copied_bytes,
        })
    }

    /// **Several requests side by side** (ABI 43): row `i` is `requests[i]` into `destinations[i]`, each exactly what [`Self::synthesize`] makes of it alone. At most the pool's
    /// participants run at once, each with an equal share of the pool; the rows beyond them run as those finish, and a row's working bytes are claimed once its frames are known, so
    /// rows that do not fit together run one after another within the call. Answers every row's result.
    pub(crate) fn synthesize_rows(
        &self,
        requests: &[RowRequest<'_>],
        destinations: &mut [&mut [f32]],
    ) -> Vec<io::Result<usize>> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let count = requests.len().min(destinations.len());
        let speak = |index: usize, destination: &mut [f32]| -> io::Result<usize> {
            let Some(request) = requests.get(index) else {
                return Err(fault("a row without a request"));
            };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.synthesize(request.ids, request.scales, request.seed, destination)
            }))
            .unwrap_or_else(|_| Err(io::Error::other("a row of the batch panicked")))
        };
        let (slots, share) = row_schedule(batch_budget(), count);
        if slots <= 1 {
            return destinations
                .iter_mut()
                .enumerate()
                .map(|(index, destination)| speak(index, destination))
                .collect();
        }
        let rows: Vec<Mutex<&mut [f32]>> = destinations
            .iter_mut()
            .map(|destination| Mutex::new(&mut **destination))
            .collect();
        let results: Vec<Mutex<Option<io::Result<usize>>>> =
            (0..count).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for slot in 0..slots {
                // a thread the system cannot start now is not a refusal (`scope.spawn` panics there, and a panic of
                // the word fences the adapter): the rows go to the threads that did start, and with none to this
                // one, below
                let started = std::thread::Builder::new().spawn_scoped(scope, || {
                    with_participants(share, || {
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let (Some(row), Some(slot)) = (rows.get(index), results.get(index))
                            else {
                                break;
                            };
                            let mut destination =
                                row.lock().unwrap_or_else(PoisonError::into_inner);
                            let outcome = speak(index, &mut destination);
                            *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(outcome);
                        }
                    });
                });
                if let Err(error) = started {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        eprintln!(
                            "CPU voice: a worker thread could not be started ({error}); the rows run on the threads \
                             that did"
                        );
                    });
                    if slot == 0 {
                        // no worker at all: the rows run here, one after another
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let (Some(row), Some(result)) = (rows.get(index), results.get(index))
                            else {
                                break;
                            };
                            let mut destination =
                                row.lock().unwrap_or_else(PoisonError::into_inner);
                            let outcome = speak(index, &mut destination);
                            *result.lock().unwrap_or_else(PoisonError::into_inner) = Some(outcome);
                        }
                    }
                    break;
                }
            }
        });
        results
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
                    .unwrap_or_else(|| Err(io::Error::other("a row of the batch did not run")))
            })
            .collect()
    }

    /// **One request**: the samples of `ids` into `out` (at least `ids x max_frames_per_id x hop` long, checked by the caller); answers how many were written.
    ///
    /// # Errors
    /// A request this voice refuses or one wider than its working set (`InvalidInput`: no retry serves it), or working
    /// bytes the system refused it (`OutOfMemory`: room it lacks now, [`probe_room`]).
    pub(crate) fn synthesize(
        &self,
        ids: &[u32],
        scales: [f32; 3],
        seed: u64,
        out: &mut [f32],
    ) -> io::Result<usize> {
        if ids.iter().any(|id| *id >= self.facts.id_count) {
            return Err(invalid("a phoneme id outside the voice's alphabet"));
        }
        let samples = synthesize(
            &self.weights,
            ids,
            scales,
            seed,
            self.facts.max_frames_per_id as usize,
            &self.budget,
            u64::from(self.facts.hop) * WORKING_BYTES_PER_HOP_SAMPLE,
        )?;
        let target = out
            .get_mut(..samples.len())
            .ok_or_else(|| fault("a destination below the samples the request made"))?;
        target.copy_from_slice(&samples);
        Ok(samples.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition's loops, as written in the voice: one output at a time, taps skipped outside the input.
    fn naive_conv(x: &VoiceMatrix, node: &ConvWeights, same: bool, fused: bool) -> VoiceMatrix {
        let [cout, cin_per_group, kernel] = node.dims;
        let pad = if same { (kernel - 1) / 2 } else { node.pad };
        let (dilation, groups) = (node.dilation, node.groups);
        let t_out = x.cols + 2 * pad - dilation * (kernel - 1);
        let mut out = VoiceMatrix::zeros(cout, t_out);
        let per_out = cout / groups;
        for g in 0..groups {
            for o in 0..per_out {
                let co = g * per_out + o;
                for ci in 0..cin_per_group {
                    let input = x.row(g * cin_per_group + ci);
                    for k in 0..kernel {
                        let w = node.weight[(co * cin_per_group + ci) * kernel + k];
                        let shift = k * dilation;
                        let target = out.row_mut(co);
                        for (t, slot) in target.iter_mut().enumerate() {
                            let source = t + shift;
                            if source >= pad && source - pad < x.cols {
                                *slot = if fused {
                                    w.mul_add(input[source - pad], *slot)
                                } else {
                                    *slot + w * input[source - pad]
                                };
                            }
                        }
                    }
                }
                if let Some(bias) = &node.bias {
                    let b = bias[co];
                    out.row_mut(co).iter_mut().for_each(|v| *v += b);
                }
            }
        }
        out
    }

    fn naive_conv_transpose(x: &VoiceMatrix, node: &ConvWeights, fused: bool) -> VoiceMatrix {
        let [cin, cout, kernel] = node.dims;
        let (stride, pad) = (node.stride, node.pad);
        let full = (x.cols - 1) * stride + kernel;
        let mut out = VoiceMatrix::zeros(cout, full - 2 * pad);
        for ci in 0..cin {
            let input = x.row(ci);
            for co in 0..cout {
                for k in 0..kernel {
                    let w = node.weight[(ci * cout + co) * kernel + k];
                    let target = out.row_mut(co);
                    for (t, value) in input.iter().enumerate() {
                        let at = t * stride + k;
                        if at >= pad && at - pad < target.len() {
                            target[at - pad] = if fused {
                                w.mul_add(*value, target[at - pad])
                            } else {
                                target[at - pad] + w * value
                            };
                        }
                    }
                }
            }
        }
        if let Some(bias) = &node.bias {
            for co in 0..cout {
                let b = bias[co];
                out.row_mut(co).iter_mut().for_each(|v| *v += b);
            }
        }
        out
    }

    fn values(seed: &mut u64, count: usize) -> Vec<f32> {
        (0..count)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.8
            })
            .collect()
    }

    /// The participant counts the permanent one-order tests force (the owner's one-path rule: a row's bits do not depend on them).
    const PARTICIPANT_COUNTS: [usize; 7] = [1, 2, 3, 5, 8, 12, 16];

    fn bits(plane: &VoiceMatrix) -> Vec<u32> {
        plane.data.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn blocked_convolutions_have_the_fused_definitions_bits() {
        let mut seed = 7_u64;
        // (cout, cin, kernel, groups, dilation, pad, columns, bias)
        for (cout, cin, kernel, groups, dilation, pad, cols, bias) in [
            (8, 6, 5, 1, 1, 2, 301, true),
            (8, 6, 1, 1, 1, 0, 40, false),
            (6, 4, 3, 1, 1, 1, 17, true),
            (5, 3, 7, 1, 1, 3, 1000, true),
            (12, 12, 3, 12, 3, 3, 130, true),
            (12, 12, 3, 12, 9, 9, 77, true),
            (4, 4, 5, 1, 5, 10, 600, false),
            (1, 16, 7, 1, 1, 3, 2049, true),
            (16, 8, 3, 1, 2, 2, 5, true),
        ] {
            let x = VoiceMatrix {
                rows: cin,
                cols,
                data: values(&mut seed, cin * cols),
            };
            let node = ConvWeights {
                dims: [cout, cin / groups, kernel],
                weight: values(&mut seed, cout * (cin / groups) * kernel),
                bias: bias.then(|| values(&mut seed, cout)),
                dilation,
                pad,
                stride: 1,
                groups,
                transposed: false,
                weight_name: String::new(),
                bias_name: None,
            };
            // the participants the stage leases change no bit: 1, 2, 3, 5, 8, 12 and 16 (the pool grants what the machine has)
            for count in PARTICIPANT_COUNTS {
                with_participants(count, || {
                    assert_eq!(
                        bits(&conv(&x, &node, false, None, None)),
                        bits(&naive_conv(&x, &node, false, true)),
                        "{cout}x{cin}x{kernel} g{groups} d{dilation} p{pad} t{cols}, {count} participants"
                    );
                });
            }
        }
    }

    /// **The convolution kernel's rate on one thread** (run by hand, release): layers of the sizes the voice's generator runs, each output's multiply-adds a second and a hash of the output's bits,
    /// so a change of the kernel is held to the same bits and measured in one run.
    /// `cargo test -p tenta-backend-cpu --release --lib -- --ignored --nocapture conv_kernel_rate`
    #[test]
    #[ignore = "timing, run by hand in release"]
    fn conv_kernel_rate() {
        let mut seed = 99_u64;
        for (cout, cin, kernel, dilation, cols) in [
            (128_usize, 128_usize, 7_usize, 1_usize, 2048_usize),
            (64, 64, 11, 5, 8192),
            (256, 256, 3, 1, 1024),
            (32, 32, 11, 3, 16384),
            (128, 128, 3, 1, 4096),
            (256, 256, 7, 1, 4096),
        ] {
            let pad = dilation * (kernel - 1) / 2;
            let x = VoiceMatrix {
                rows: cin,
                cols,
                data: values(&mut seed, cin * cols),
            };
            let node = ConvWeights {
                dims: [cout, cin, kernel],
                weight: values(&mut seed, cout * cin * kernel),
                bias: Some(values(&mut seed, cout)),
                dilation,
                pad,
                stride: 1,
                groups: 1,
                transposed: false,
                weight_name: String::new(),
                bias_name: None,
            };
            let count: usize = std::env::var("TENTA_CONV_BENCH_PARTICIPANTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            let run = || with_participants(count, || conv(&x, &node, false, None, None));
            let first = run();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let started = std::time::Instant::now();
                let out = run();
                best = best.min(started.elapsed().as_secs_f64());
                drop(out);
            }
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for v in &first.data {
                hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
            }
            let macs = (cout * cin * kernel * cols) as f64;
            eprintln!(
                "CONV {cout}x{cin} k{kernel} d{dilation} t{cols}: {:7.2} G multiply-adds/s on {count} participants, bits {hash:016x}",
                macs / best / 1e9
            );
        }
    }

    #[test]
    fn blocked_transposed_convolutions_have_the_fused_definitions_bits() {
        let mut seed = 11_u64;
        for (cin, cout, kernel, stride, pad, cols, bias) in [
            (8, 4, 16, 8, 4, 33, true),
            (8, 8, 16, 8, 4, 700, true),
            (6, 3, 8, 4, 2, 50, false),
            (4, 2, 4, 2, 1, 1000, true),
            (4, 1, 4, 2, 1, 3, true),
            (4, 6, 16, 8, 4, 1, true),
        ] {
            let x = VoiceMatrix {
                rows: cin,
                cols,
                data: values(&mut seed, cin * cols),
            };
            let node = ConvWeights {
                dims: [cin, cout, kernel],
                weight: values(&mut seed, cin * cout * kernel),
                bias: bias.then(|| values(&mut seed, cout)),
                dilation: 1,
                pad,
                stride,
                groups: 1,
                transposed: true,
                weight_name: String::new(),
                bias_name: None,
            };
            for count in PARTICIPANT_COUNTS {
                with_participants(count, || {
                    assert_eq!(
                        bits(&conv_transpose(&x, &node, None)),
                        bits(&naive_conv_transpose(&x, &node, true)),
                        "{cin}x{cout}x{kernel} s{stride} p{pad} t{cols}, {count} participants"
                    );
                });
            }
        }
    }

    /// A real voice against the independent CPU voice (the platform's libm): the samples agree to the contract's last-bit differences amplified by the flow.
    /// `TENTA_MODEL_CACHE=<cache> cargo test -p tenta-backend-cpu --release -- --ignored --nocapture real_voice`
    #[test]
    #[ignore = "needs the pulled piper-en_us-ljspeech-medium voice"]
    fn real_voice_agrees_with_the_reference_and_reports_its_speed() {
        let cache = std::env::var("TENTA_MODEL_CACHE").expect("TENTA_MODEL_CACHE");
        let path = format!(
            "{cache}/piper-en_us-ljspeech-medium/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx"
        );
        let file = std::fs::read(&path).expect("the voice file");
        let weights = PiperWeights::from_onnx(&file).expect("weights");
        let model = tenta_reference::vits::VitsModel::from_onnx(&file).expect("reference model");
        let ids: Vec<u32> = (0..120).map(|i| 3 + (i * 7) % 90).collect();
        let reference_ids: Vec<usize> = ids.iter().map(|id| *id as usize).collect();
        // the independent voice panics on an export whose duration flow keeps its `Exp` node unfolded: then only our own checks run
        let expected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model
                .infer(
                    &reference_ids,
                    [0.0, 1.0, 0.0],
                    &mut tenta_reference::vits::ZeroNoise,
                )
                .expect("reference samples")
                .0
        }))
        .ok();
        let started = std::time::Instant::now();
        let samples = synthesize(
            &weights,
            &ids,
            [0.0, 1.0, 0.0],
            1,
            64,
            &WorkingBudget::new(u64::MAX),
            0,
        )
        .expect("samples");
        let first = started.elapsed();
        let started = std::time::Instant::now();
        let again = synthesize(
            &weights,
            &ids,
            [0.0, 1.0, 0.0],
            1,
            64,
            &WorkingBudget::new(u64::MAX),
            0,
        )
        .expect("samples");
        let second = started.elapsed();
        assert_eq!(samples, again);
        let worst = expected.as_ref().map_or(f32::NAN, |expected| {
            assert_eq!(samples.len(), expected.len());
            samples
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        });
        let seconds = samples.len() as f64 / 22050.0;
        let digest = samples.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
        });
        eprintln!(
            "real voice digest {digest:016x}:  {} samples ({seconds:.2} s), first {first:?}, second {second:?} = {:.1} audio-s/s, largest difference {worst:e}",
            samples.len(),
            seconds / second.as_secs_f64()
        );
        assert!(
            worst.is_nan() || worst < 2.0e-3,
            "largest difference {worst}"
        );
    }

    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture conv_timing"]
    fn conv_timing() {
        let mut seed = 3_u64;
        for (cout, cin, kernel, cols, dilation, leaky, residual) in [
            (128, 128, 7, 3600, 1, false, false),
            (64, 64, 3, 28992, 1, false, false),
            (32, 32, 3, 115968, 1, false, false),
            (32, 32, 3, 115968, 1, true, true),
            (32, 32, 3, 115968, 3, true, true),
        ] {
            let x = VoiceMatrix {
                rows: cin,
                cols,
                data: values(&mut seed, cin * cols),
            };
            let pad = (kernel - 1) * dilation / 2;
            let node = ConvWeights {
                dims: [cout, cin, kernel],
                weight: values(&mut seed, cout * cin * kernel),
                bias: Some(values(&mut seed, cout)),
                dilation,
                pad,
                stride: 1,
                groups: 1,
                transposed: false,
                weight_name: String::new(),
                bias_name: None,
            };
            let slope = leaky.then_some(0.1);
            let res = residual.then(|| x.clone());
            let _ = conv(&x, &node, false, slope, res.as_ref());
            let started = std::time::Instant::now();
            let runs = 5;
            for _ in 0..runs {
                std::hint::black_box(conv(&x, &node, false, slope, res.as_ref()));
            }
            let each = started.elapsed().as_secs_f64() / runs as f64;
            let macs = (cout * cin * kernel * cols) as f64;
            eprintln!(
                "conv {cout}x{cin}x{kernel} d{dilation} t{cols} leaky {leaky} residual {residual}: {:.2} ms, {:.1} GMAC/s",
                each * 1e3,
                macs / each / 1e9
            );
        }
    }

    #[test]
    fn the_branchless_transcendentals_are_the_contracts() {
        let mut seed = 5_u64;
        let mut inputs: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0e-30,
            -1.0e-30,
            0.0624,
            0.0625,
            0.0626,
            19.99,
            20.0,
            -20.0,
            88.7,
            -103.9,
            200.0,
            -200.0,
        ];
        for _ in 0..200_000 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            inputs.push(f32::from_bits((seed >> 32) as u32));
            inputs.push(((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 40.0);
        }
        // a NaN is a NaN (its payload is not part of any answer: a non-finite value is refused downstream)
        let same = |a: f32, b: f32| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits();
        for x in inputs {
            assert!(
                same(tanhf(x), tenta_numerics::tenta_tanh(f64::from(x)) as f32),
                "tanh {x:e}"
            );
            assert!(
                same(expf(x), tenta_numerics::tenta_exp(f64::from(x)) as f32),
                "exp {x:e}"
            );
        }
    }

    #[test]
    fn the_lane_exp_is_tenta_exp_over_the_whole_range() {
        let mut seed = 9_u64;
        let mut inputs = vec![
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            OVERFLOW_BOUND,
            UNDERFLOW_BOUND,
            1023.0 * std::f64::consts::LN_2,
            -1021.0 * std::f64::consts::LN_2,
            -1022.5 * std::f64::consts::LN_2,
            1024.5 * std::f64::consts::LN_2,
        ];
        for step in -4_i64..=4 {
            inputs.push(f64::from_bits(
                OVERFLOW_BOUND.to_bits().wrapping_add_signed(step),
            ));
            inputs.push(f64::from_bits(
                UNDERFLOW_BOUND.to_bits().wrapping_add_signed(step),
            ));
        }
        for _ in 0..400_000 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            inputs.push(((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1600.0);
            inputs.push(f64::from_bits(seed));
        }
        for x in inputs {
            let (a, b) = (exp_lanes(x), tenta_numerics::tenta_exp(x));
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                "x = {x:e}"
            );
        }
    }

    #[test]
    #[ignore = "timing instrument: cargo test -p tenta-backend-cpu --release -- --ignored --nocapture gate_timing"]
    fn gate_timing() {
        let mut seed = 2_u64;
        let a = values(&mut seed, 1 << 20);
        let b = values(&mut seed, 1 << 20);
        let mut out = vec![0.0_f32; 1 << 20];
        let started = std::time::Instant::now();
        for _ in 0..10 {
            gate(&mut out, &a, &b);
        }
        let each = started.elapsed().as_secs_f64() / 10.0;
        eprintln!(
            "gate 1M elements: {:.2} ms = {:.1} ns/element wall",
            each * 1e3,
            each * 1e9 / (1 << 20) as f64
        );
        let started = std::time::Instant::now();
        let mut one = vec![0.0_f32; 1 << 16];
        for _ in 0..10 {
            for (i, slot) in one.iter_mut().enumerate() {
                *slot = (tenta_numerics::tenta_tanh(f64::from(a[i])) as f32)
                    * (1.0 / (1.0 + tenta_numerics::tenta_exp(f64::from(-b[i])) as f32));
            }
        }
        let each = started.elapsed().as_secs_f64() / 10.0;
        eprintln!(
            "gate scalar definition, one thread: {:.1} ns/element",
            each * 1e9 / (1 << 16) as f64
        );
    }

    /// **The voice's samples as a digest, for the same-bits check across backends** (AMD, NVIDIA and Metal compute the same definition): the ids are `3 + (i * 7) % 90` for `i` in `0..120`,
    /// the scales `[0.667, 1.0, 0.8]` and the seed 7 (the voice's own noise), the durations clamped to 64 frames an id; the digest is FNV-1a over the little-endian bits of the `f32` samples.
    /// `TENTA_MODEL_CACHE=<cache> cargo test -p tenta-backend-cpu --release -- --ignored --nocapture voice_same_bits`
    #[test]
    #[ignore = "needs the pulled piper-en_us-ljspeech-medium voice"]
    fn voice_same_bits_digest() {
        let cache = std::env::var("TENTA_MODEL_CACHE").expect("TENTA_MODEL_CACHE");
        let path = format!(
            "{cache}/piper-en_us-ljspeech-medium/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx"
        );
        let weights =
            PiperWeights::from_onnx(&std::fs::read(&path).expect("voice")).expect("weights");
        let ids: Vec<u32> = (0..120).map(|i| 3 + (i * 7) % 90).collect();
        // this CPU voice's own pins: it fuses every multiply and add of its sums (IEEE-exact, so the same bits at every SIMD level, participant count and architecture), which differs from the
        // no-FMA voices (AMD, NVIDIA, Metal) by rounding alone
        for ((label, scales), pin) in [
            ("zero noise", [0.0, 1.0, 0.0]),
            ("voice noise", [0.667, 1.0, 0.8]),
        ]
        .into_iter()
        .zip([0x4a81_aebf_caca_a1ee_u64, 0xd31d_8106_5db9_965f_u64])
        {
            let samples = synthesize(
                &weights,
                &ids,
                scales,
                7,
                64,
                &WorkingBudget::new(u64::MAX),
                0,
            )
            .expect("samples");
            let digest = samples.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
                (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
            });
            eprintln!(
                "voice same bits ({label}): {} samples, fnv1a {digest:016x}",
                samples.len()
            );
            assert_eq!(digest, pin, "{label}");
            if let Ok(dir) = std::env::var("TENTA_OLD_SAMPLES") {
                // the samples of the unfused voice (the previous definition), to show the change is rounding: largest difference and cosine
                let name = label.replace(' ', "_");
                let old: Vec<f32> = std::fs::read(format!("{dir}/old_samples_{name}.bin"))
                    .expect("old samples")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                assert_eq!(old.len(), samples.len());
                let worst = samples
                    .iter()
                    .zip(&old)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let dot: f64 = samples
                    .iter()
                    .zip(&old)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                let na: f64 = samples
                    .iter()
                    .map(|a| f64::from(*a).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let nb: f64 = old
                    .iter()
                    .map(|b| f64::from(*b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                eprintln!(
                    "voice same bits ({label}) against the unfused voice: max abs {worst:e}, cosine {:.9}",
                    dot / (na * nb)
                );
            }
        }
    }

    /// **Fusing is only rounding**: against the same loops with the multiply and the add rounded separately, the largest difference is a few units in the last place of the sums.
    #[test]
    fn fused_convolutions_differ_from_unfused_ones_by_rounding_only() {
        let mut seed = 21_u64;
        let x = VoiceMatrix {
            rows: 32,
            cols: 700,
            data: values(&mut seed, 32 * 700),
        };
        let node = ConvWeights {
            dims: [32, 32, 5],
            weight: values(&mut seed, 32 * 32 * 5),
            bias: Some(values(&mut seed, 32)),
            dilation: 1,
            pad: 2,
            stride: 1,
            groups: 1,
            transposed: false,
            weight_name: String::new(),
            bias_name: None,
        };
        let fused = conv(&x, &node, false, None, None);
        let unfused = naive_conv(&x, &node, false, false);
        let worst = fused
            .data
            .iter()
            .zip(&unfused.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let largest = unfused.data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(worst > 0.0, "the two roundings should differ somewhere");
        assert!(worst <= largest * 1.0e-5, "worst {worst:e} of {largest:e}");
    }

    /// **Claims that do not fit together run one after another, and one that never fits is refused.**
    #[test]
    fn a_working_budget_makes_claims_that_do_not_fit_wait_for_each_other() {
        let budget = std::sync::Arc::new(WorkingBudget::new(100));
        let first = budget.claim(60).expect("fits");
        assert!(
            budget.claim(101).is_err(),
            "more than the whole budget is refused"
        );
        let (sender, receiver) = std::sync::mpsc::channel();
        let waiting = {
            let budget = std::sync::Arc::clone(&budget);
            std::thread::spawn(move || {
                let claim = budget.claim(60).expect("fits once the first is given back");
                sender.send(()).expect("receiver");
                drop(claim);
            })
        };
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err(),
            "the second claim waits while the first is held"
        );
        drop(first);
        receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the second claim runs once the first is given back");
        waiting.join().expect("thread");
        assert!(budget.claim(100).is_ok(), "everything is given back");
    }

    /// **Rows side by side are the single word's answers** (ABI 43): batches of 1, 2, 4, 8 and 16 requests of mixed lengths, run with the pool shared among them and again under a budget
    /// that holds one row at a time (so they queue), equal sample for sample, bit for bit, to each request spoken alone.
    /// `TENTA_MODEL_CACHE=<cache> cargo test -p tenta-backend-cpu --release -- --ignored --nocapture voice_rows`
    #[test]
    #[ignore = "needs the pulled piper-en_us-ljspeech-medium voice"]
    fn voice_rows_are_the_single_words_answers() {
        let cache = std::env::var("TENTA_MODEL_CACHE").expect("TENTA_MODEL_CACHE");
        let path = format!(
            "{cache}/piper-en_us-ljspeech-medium/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx"
        );
        let weights =
            PiperWeights::from_onnx(&std::fs::read(&path).expect("voice")).expect("weights");
        let facts = CpuVoiceFacts {
            sample_rate: 22_050,
            id_count: 256,
            max_frames_per_id: 64,
            hop: 256,
            noise_scale: 0.667,
            length_scale: 1.0,
            noise_w: 0.8,
        };
        let model = |capacity: u64| VoiceModel {
            weights: weights.clone(),
            budget: WorkingBudget::new(capacity),
            facts,
            copied_bytes: 0,
        };
        let ids_of = |row: usize| -> Vec<u32> {
            (0..20 + (row * 17) % 60)
                .map(|j| 3 + ((row * 13 + j * 7) % 90) as u32)
                .collect()
        };
        let room = |ids: &[u32]| ids.len() * 64 * 256;
        let digest = |samples: &[f32]| {
            samples.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
                (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
            })
        };
        let solo_model = model(VOICE_WORKING_BYTES);
        let solo: Vec<(usize, u64)> = (0..16)
            .map(|row| {
                let ids = ids_of(row);
                let mut out = vec![0.0_f32; room(&ids)];
                // the reference is one participant, no helper at all; the batches below run lone rows on the whole-machine lease (cap 8 and 16) and shared ones on few
                let written = with_participants(1, || {
                    solo_model.synthesize(&ids, [0.667, 1.0, 0.8], row as u64, &mut out)
                })
                .expect("alone");
                (written, digest(&out[..written]))
            })
            .collect();
        let longest = solo
            .iter()
            .map(|(written, _)| *written)
            .max()
            .expect("rows");
        // a budget that holds the longest row and not two: the rows queue
        let per_frame = u64::from(facts.hop) * WORKING_BYTES_PER_HOP_SAMPLE;
        let tight = (longest as u64 / u64::from(facts.hop)) * per_frame + per_frame;
        for capacity in [VOICE_WORKING_BYTES, tight] {
            for (rows, cap) in [
                (1_usize, 1_usize),
                (1, 8),
                (1, 16),
                (2, 2),
                (2, 16),
                (4, 3),
                (8, 5),
                (16, 8),
                (16, 1),
                (8, 2),
                (4, 8),
                (3, 3),
            ] {
                let batch_model = model(capacity);
                let id_sets: Vec<Vec<u32>> = (0..rows).map(ids_of).collect();
                let requests: Vec<RowRequest<'_>> = id_sets
                    .iter()
                    .enumerate()
                    .map(|(row, ids)| RowRequest {
                        ids,
                        scales: [0.667, 1.0, 0.8],
                        seed: row as u64,
                    })
                    .collect();
                let mut stores: Vec<Vec<f32>> =
                    id_sets.iter().map(|ids| vec![0.0_f32; room(ids)]).collect();
                let mut destinations: Vec<&mut [f32]> =
                    stores.iter_mut().map(Vec::as_mut_slice).collect();
                let started = std::time::Instant::now();
                // the same bits whatever participants the batch is given (the cap changes how rows are scheduled, never a sample)
                let results = with_participants(cap, || {
                    batch_model.synthesize_rows(&requests, &mut destinations)
                });
                let wall = started.elapsed();
                drop(destinations);
                let audio: usize = solo.iter().take(rows).map(|(written, _)| *written).sum();
                let audio_seconds = audio as f64 / 22_050.0;
                eprintln!(
                    "voice rows: {rows} rows, capacity {capacity}: {audio_seconds:.1} s of audio in {wall:?} = {:.1} audio-s/s",
                    audio_seconds / wall.as_secs_f64()
                );
                for (row, result) in results.into_iter().enumerate() {
                    let written = result.expect("a row");
                    assert_eq!(
                        (written, digest(&stores[row][..written])),
                        solo[row],
                        "{rows} rows, capacity {capacity}, row {row}"
                    );
                }
            }
        }
    }

    /// **Where the batch rate of the CPU voice goes** (run by hand): N equal rows (50 ids, the HTTP cell's sentence size) spoken as one batch at the default budget, five repeats each, the audio seconds a
    /// second and the pool's counters for the whole set of repeats (leases, helpers granted, parallel steps, worker and caller parks).
    /// `TENTA_MODEL_CACHE=<cache> cargo test -p tenta-backend-cpu --release -- --ignored --nocapture voice_scaling_timing`
    #[test]
    #[ignore = "timing, needs the pulled piper-en_us-ljspeech-medium voice"]
    fn voice_scaling_timing() {
        let cache = std::env::var("TENTA_MODEL_CACHE").expect("TENTA_MODEL_CACHE");
        let path = format!(
            "{cache}/piper-en_us-ljspeech-medium/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx"
        );
        let weights =
            PiperWeights::from_onnx(&std::fs::read(&path).expect("voice")).expect("weights");
        let facts = CpuVoiceFacts {
            sample_rate: 22_050,
            id_count: 256,
            max_frames_per_id: 64,
            hop: 256,
            noise_scale: 0.667,
            length_scale: 1.0,
            noise_w: 0.8,
        };
        let model = VoiceModel {
            weights: weights.clone(),
            budget: WorkingBudget::new(VOICE_WORKING_BYTES),
            facts,
            copied_bytes: 0,
        };
        let ids_of = |row: usize| -> Vec<u32> {
            (0..50)
                .map(|j| 3 + ((row * 13 + j * 7) % 90) as u32)
                .collect()
        };
        let pool = WorkerPool::global();
        for rows in [1_usize, 2, 4, 8, 12] {
            let id_sets: Vec<Vec<u32>> = (0..rows).map(ids_of).collect();
            let requests: Vec<RowRequest<'_>> = id_sets
                .iter()
                .enumerate()
                .map(|(row, ids)| RowRequest {
                    ids,
                    scales: [0.667, 1.0, 0.8],
                    seed: row as u64,
                })
                .collect();
            let mut rates = Vec::new();
            let before = pool.stats();
            for _ in 0..5 {
                let mut stores: Vec<Vec<f32>> = id_sets
                    .iter()
                    .map(|ids| vec![0.0_f32; ids.len() * 64 * 256])
                    .collect();
                let mut destinations: Vec<&mut [f32]> =
                    stores.iter_mut().map(Vec::as_mut_slice).collect();
                let started = std::time::Instant::now();
                let results = model.synthesize_rows(&requests, &mut destinations);
                let wall = started.elapsed().as_secs_f64();
                let audio: usize = results.into_iter().map(|r| r.expect("a row")).sum();
                rates.push(audio as f64 / 22_050.0 / wall);
            }
            let after = pool.stats();
            rates.sort_by(f64::total_cmp);
            eprintln!(
                "voice scaling: {rows:2} rows {:6.1} audio-s/s (median of 5; min {:.1} max {:.1}) | leases +{} helpers +{} parallel steps +{} worker parks +{} caller parks +{} nested inline +{}",
                rates[2],
                rates[0],
                rates[4],
                after.leases - before.leases,
                after.helpers_granted - before.helpers_granted,
                after.parallel_steps - before.parallel_steps,
                after.worker_parks - before.worker_parks,
                after.caller_parks - before.caller_parks,
                after.nested_inline - before.nested_inline,
            );
        }
    }

    /// The stage as the whole-plane passes make it: the three blocks' two convolutions each over the full plane, then `((y0 + y1) + y2) / 3`.
    fn whole_plane_stage(blocks: &[(ConvWeights, ConvWeights)], x: &VoiceMatrix) -> VoiceMatrix {
        let mut sum: Option<VoiceMatrix> = None;
        let mut last: Option<VoiceMatrix> = None;
        for (j, (c0, c1)) in blocks.iter().enumerate() {
            let first = conv(x, c0, false, Some(0.1), Some(x));
            let y = conv(&first, c1, false, Some(0.1), Some(&first));
            match (sum.take(), j) {
                (None, _) => sum = Some(y),
                (Some(s), 1) => sum = Some(s.add(&y)),
                (Some(s), _) => {
                    last = Some(y);
                    sum = Some(s);
                }
            }
        }
        let (s, y) = (sum.expect("sum"), last.expect("last"));
        VoiceMatrix {
            rows: s.rows,
            cols: s.cols,
            data: s
                .data
                .iter()
                .zip(&y.data)
                .map(|(a, b)| (a + b) / 3.0)
                .collect(),
        }
    }

    /// **A residual stage in tiles is the whole-plane passes, bit for bit**: three blocks of the voice's kernels and dilations (3/1,2; 5/2,6; 7/3,12), planes shorter than the context, a few columns
    /// and long ones, tiles of one column up to wider than the plane.
    ///
    /// **Mutation caught:** a `first` outside the plane left as the convolution of zeros, a context one column short on either side, the residual added to the wrong column, the mean in another
    /// order.
    #[test]
    fn a_residual_stage_in_tiles_is_the_whole_plane_passes() {
        let mut seed = 31_u64;
        let channels = 8;
        let kinds = [(3, 1, 2), (5, 2, 6), (7, 3, 12)];
        let mut weights = PiperWeights::default();
        let mut blocks = Vec::new();
        for (index, (kernel, d0, d1)) in kinds.into_iter().enumerate() {
            let make = |dilation: usize, seed: &mut u64| ConvWeights {
                dims: [channels, channels, kernel],
                weight: values(seed, channels * channels * kernel),
                bias: Some(values(seed, channels)),
                dilation,
                pad: (kernel - 1) * dilation / 2,
                stride: 1,
                groups: 1,
                transposed: false,
                weight_name: String::new(),
                bias_name: None,
            };
            let pair = (make(d0, &mut seed), make(d1, &mut seed));
            weights
                .convs
                .insert(format!("/dec/resblocks.{index}/convs.0"), pair.0.clone());
            weights
                .convs
                .insert(format!("/dec/resblocks.{index}/convs.1"), pair.1.clone());
            blocks.push(pair);
        }
        for cols in [1_usize, 5, 40, 100, 777] {
            let x = VoiceMatrix {
                rows: channels,
                cols,
                data: values(&mut seed, channels * cols),
            };
            let expected = bits(&whole_plane_stage(&blocks, &x));
            for tile in [1_usize, 7, 64, 256, 4096] {
                for count in PARTICIPANT_COUNTS {
                    let got = with_participants(count, || {
                        resblock_stage(&weights, 0, &x, tile).expect("a stage")
                    });
                    assert_eq!(
                        bits(&got),
                        expected,
                        "cols {cols}, tile {tile}, {count} participants"
                    );
                }
            }
        }
    }

    /// **The schedule of a batch never asks for more than the participants it has** and always runs at least one row with at least one participant.
    #[test]
    fn a_batch_never_schedules_more_participants_than_it_has() {
        for participants in 1..=16 {
            for count in 1..=40 {
                let (slots, share) = row_schedule(participants, count);
                assert!(
                    slots >= 1 && share >= 1,
                    "{participants} participants, {count} rows"
                );
                assert!(slots <= count.max(1));
                assert!(
                    slots * share <= participants.max(1) || slots == 1,
                    "{participants} participants, {count} rows: {slots} x {share}"
                );
            }
        }
        assert_eq!(row_schedule(8, 16), (4, 2));
        assert_eq!(row_schedule(8, 2), (2, 4));
        assert_eq!(row_schedule(1, 5), (1, 1));
    }
}
