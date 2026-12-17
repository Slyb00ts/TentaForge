// =============================================================================
// File: hybrid_step.rs
// Description: The CPU's hybrid Qwen3.5 step (TF-P02-104 slice 2): a prompt chunk or a decoded token through the sealed program on one seat, every layer's mixer (gated full attention over the fp16 cache, or the gated delta rule over the seat's f32 state and convolution window), the feed-forward, and the logits row of the last token; in f32, the reference's operations in the reference's order.
// Example: program.step(&weights, &mut seat, &tokens, seat.held, Some(&mut logits))?;
// =============================================================================

//! **What a step is.** For `n` tokens at positions `first .. first + n` of one seat, cut into chunks
//! of at most the seat's chunk: the embedding rows; for every layer `h = rms_norm(x) · attn_norm`,
//! the mixer, `x += mixer`, `h = rms_norm(x) · post_attention_norm`,
//! `x += W_down (silu(W_gate h) · W_up h)`; then, for the last token only, the output norm and the
//! head (`output.weight`, or the embedding where the file ties them). The operations, their order
//! and the forms of the norms are `tenta_reference::qwen35`'s (its header lists them); this module
//! computes them in `f32`.
//!
//! **Full attention** (every `full_attention_interval`-th layer): `W_q h` is each head's query and
//! its output gate side by side; each query and key head is RMS-normalised over its whole width, then
//! its first `rotary_dim` elements turn, element `i` with element `i + rotary_dim/2` (the NEOX
//! pairing, [`rotate_halves`]: not the dense engine's adjacent pairs) by `position · base^(−2i/d)`;
//! on a seat that holds image runs (TF-P02-104 slice 4) each pair turns instead at the IMROPE id of
//! its section's stream ([`imrope_angles`], [`crate::hybrid_images`]), a text row at its index plus
//! the shift of the runs before it, so a seat with no image turns exactly as before;
//! keys and values are appended to the seat's cache as half precision; causal grouped-query
//! attention over the cache with scale `1/sqrt(head_dim)`; each head's output times
//! `sigmoid(gate)`; `W_o`.
//!
//! **Gated delta rule** (every other layer): `W_qkv h` through the causal depthwise convolution (the
//! seat's window holds the `conv_kernel − 1` rows before the chunk) and `silu`; every query and key
//! head L2-normalised as `x / max(‖x‖, eps)` (the GGUF form the reference follows); per value head
//! `g = softplus(alpha + dt_bias) · ssm_a`, `beta = sigmoid(beta)`, and the state steps
//! `S ← S·exp(g); u = Sᵀk; S ← S + k (beta (v − u))ᵀ; o = Sᵀ(q / sqrt(state))`, key head
//! `head % key_heads`; `o` is RMS-normalised by `ssm_norm` and multiplied by `silu(z)`; `W_ssm_out`.
//!
//! **Image rows** (ABI 38): a run whose model has a tower attached carries [`RunImages`]; each of
//! its pads takes the tower seat's row as its embedding row, copied as it stands, by its absolute
//! index in the seat's image run, so a run cut across calls takes the same rows.
//!
//! **A token's logits do not depend on how its prompt was cut, on the thread count or on the ISA
//! level.** Every reduction has one order fixed by the operation, never by the tokens a call
//! carries: the products are [`crate::dense_kernels`]'s sixteen-lane tree; the attention's dot
//! products use the same tree and its softmax sums run over positions in ascending order; norms sum
//! sequentially; the convolution walks its taps in order; and the delta rule is strictly sequential
//! over a seat's tokens, each head's state its own, so a step is parallel over heads, channels and
//! rows only, never across a sum. `exp`, `softplus`, `sigmoid` and `silu` are the contract-fixed
//! `tenta-exp` v1 (`tenta_numerics`), widened to `f64` and rounded once, and the rotary's sines and
//! cosines `tenta-sin`/`tenta-cos` v1, so a value is the same on every machine. No fused
//! multiply-add is written, and Rust contracts none.
//!
//! **What a step allocates.** The working rows, the cells the products and the parallel kernels
//! write, and each participant's attention scores are the seat's ([`HybridSeat`]). A step itself
//! allocates only small transients: the participants' product tiles, once a step that needs them
//! (the seat's reserved worker peak), the rotary's frequencies, the lists of disjoint row parts a
//! parallel pass locks, per recurrent layer a list of its heads' state slices and a few rows of one
//! head a task, a prompt's band of 64 state columns a task (32 KiB), and a decode step's attention
//! weights over one context a task.
//!
//! **Speed work that keeps every bit** (TF-P02-104 slice 5): prompt products blocked by columns
//! and tokens ([`crate::dense_kernels`]); a prompt's delta rule by bands of state columns (a
//! column's sums never read another column); the sums of the delta rule and of the attention held
//! in registers; the cache's halves converted by the level's own instruction where it has one; a
//! decode step's attention cut into position blocks for the scores and dimension blocks for the
//! values; and the per-token operations (norms, residuals, the rotary, the cache writes, the
//! read-outs) parallel over tokens for a prompt. Each value is computed by the same operations in
//! the same order as before.

use crate::dense_kernels::{
    LANES, Lane16, Portable, ProductCall, f16_bits, products_leased_in, read_out, reduce,
};
use crate::encoder_int::{Activations, Compute, IntFormat, Job, product_group_in};
use crate::hybrid_engine::{
    HybridPlane, HybridProgram, HybridSeat, HybridWidths, Mixer, PARTICIPANTS, pass_rows,
};
use crate::hybrid_images::position_ids;
use crate::kv_arena::{KvRecord, KvView, Reading, Side, Writing};
use crate::kv_stream::{Group, PartSource, PartTask, PassStream};
use crate::placement::CPU_CACHE_BLOCK_POSITIONS;
use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::Neon;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};
use tenta_cpu_simd::{Isa, Lease, SimdKernel, WorkerPool};
use tenta_schedule::image_rows::{ImageCursor, RowSegment};
use tenta_schedule::imrope::{ImageRun, SeatRope, imrope_stream};
use tenta_schedule::rotary::{half_frequencies, rotary_angles};

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// **A pass's time by stage** (`--diagnostics stage-times`, and every test build: the diagnostic speed
/// test reads it): seconds, the weight bytes the stage's products read and their multiply-adds. A
/// production build without the diagnostic reads no clock in a step.
pub(crate) mod profile {
    /// The stages, in the order [`KEYS`] names them.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Phase {
        Embedding,
        Norms,
        AttentionProducts,
        Attention,
        AttentionOutput,
        RecurrentProducts,
        Convolution,
        DeltaRule,
        RecurrentOutput,
        FeedForwardGateUp,
        FeedForwardActivation,
        FeedForwardDown,
        Residual,
        Head,
    }

    /// How many stages there are.
    pub(crate) const PHASES: usize = 14;

    /// The stages' names, as the test build's speed report prints them.
    #[cfg(test)]
    pub(crate) const NAMES: [&str; PHASES] = [
        "embedding",
        "norms (rms, l2, rotary)",
        "attention q/k/v products",
        "attention (scores, softmax, values)",
        "attention output product",
        "recurrent qkv/z/alpha/beta products",
        "convolution + silu",
        "delta rule",
        "recurrent output product",
        "ffn gate + up products",
        "ffn silu * up",
        "ffn down product",
        "residual adds",
        "head (norm + product)",
    ];

    /// The stages' keys, as a `stage times` line prints them (one word each, no comma).
    pub(crate) const KEYS: [&str; PHASES] = [
        "embedding",
        "norms",
        "attention-products",
        "attention",
        "attention-output",
        "recurrent-products",
        "convolution",
        "delta-rule",
        "recurrent-output",
        "ffn-gate-up",
        "ffn-activation",
        "ffn-down",
        "residual",
        "head",
    ];

    /// `(seconds, weight bytes, multiply-adds)` a stage.
    pub(crate) type Totals = [(f64, u64, u64); PHASES];

    #[cfg(test)]
    static TOTALS: std::sync::Mutex<Totals> = std::sync::Mutex::new([(0.0, 0, 0); PHASES]);

    /// Adds one pass's stages to the test build's totals.
    #[cfg(test)]
    pub(crate) fn add(pass: &Totals) {
        if let Ok(mut totals) = TOTALS.lock() {
            for (entry, (seconds, bytes, products)) in totals.iter_mut().zip(pass) {
                entry.0 += seconds;
                entry.1 += bytes;
                entry.2 += products;
            }
        }
    }

    /// The totals since the last call, and zero after it.
    #[cfg(test)]
    pub(crate) fn take() -> Totals {
        TOTALS
            .lock()
            .map(|mut totals| std::mem::replace(&mut *totals, [(0.0, 0, 0); PHASES]))
            .unwrap_or([(0.0, 0, 0); PHASES])
    }
}

/// **One pass's stage clock**: the pass's start, each stage's sums and whether it ran. Made once a pass
/// ([`Self::asked`]: one flag read), and only then is a clock read, around each stage's loops, never
/// inside one.
pub(crate) struct PassClock {
    began: std::time::Instant,
    totals: profile::Totals,
    timed: [bool; profile::PHASES],
}

/// What the last pass on this thread clocked (test builds): each stage's sums, whether it ran, and the
/// pass's wall in seconds.
#[cfg(test)]
pub(crate) type LastPass = (profile::Totals, [bool; profile::PHASES], f64);

#[cfg(test)]
thread_local! {
    /// The last pass this thread ran ([`LastPass`]).
    pub(crate) static LAST_PASS: std::cell::Cell<Option<LastPass>> =
        const { std::cell::Cell::new(None) };
    /// Whether a test build clocks this thread's passes (on unless a test turns it off, so a test can
    /// run the unclocked pass production runs).
    pub(crate) static TEST_CLOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

impl PassClock {
    /// **The pass's clock where the stage times are asked** (`--diagnostics stage-times`) or, in a test
    /// build, where the thread's [`TEST_CLOCK`] is on; `None` otherwise: one flag read a pass, and nothing
    /// else a pass without it does.
    fn asked() -> Option<Self> {
        #[cfg(test)]
        let on = TEST_CLOCK.with(std::cell::Cell::get) || crate::diagnostics::stage_times_on();
        #[cfg(not(test))]
        let on = crate::diagnostics::stage_times_on();
        on.then(|| Self {
            began: std::time::Instant::now(),
            totals: [(0.0, 0, 0); profile::PHASES],
            timed: [false; profile::PHASES],
        })
    }

    /// The instant a stage starts at, where the pass is clocked.
    fn start(clock: &Option<Self>) -> Option<std::time::Instant> {
        clock.as_ref().map(|_| std::time::Instant::now())
    }

    /// Ends a stage begun at `started` under `phase`.
    fn stop(clock: &mut Option<Self>, phase: profile::Phase, started: Option<std::time::Instant>) {
        if let (Some(clock), Some(started)) = (clock.as_mut(), started) {
            clock.add(phase, started.elapsed().as_secs_f64(), 0, 0);
        }
    }

    fn add(&mut self, phase: profile::Phase, seconds: f64, bytes: u64, products: u64) {
        let entry = &mut self.totals[phase as usize];
        entry.0 += seconds;
        entry.1 += bytes;
        entry.2 += products;
        self.timed[phase as usize] = true;
    }

    /// **Ends the pass**: its `rows` from the positions `from` (each piece's first), printed as one
    /// `stage times` line where the diagnostic is asked; a test build adds it to [`profile`] and keeps it
    /// as this thread's [`LAST_PASS`].
    fn finish(self, rows: usize, from: &[usize]) {
        let wall = self.began.elapsed().as_secs_f64();
        #[cfg(test)]
        {
            profile::add(&self.totals);
            LAST_PASS.with(|last| last.set(Some((self.totals, self.timed, wall))));
        }
        if crate::diagnostics::stage_times_on() {
            eprintln!(
                "{}",
                stage_line(rows, from, &self.totals, &self.timed, wall)
            );
        }
    }
}

/// **One pass's `stage times` line**, the Apple GPU row's shape (`tenta --diagnostics stage-times`):
/// `stage times, <rows> rows from [<first>, ..], ms: <stage> <ms>, .. | stages <sum> of <wall> on the
/// host`, the stages that ran in the pass's order.
pub(crate) fn stage_line(
    rows: usize,
    from: &[usize],
    totals: &profile::Totals,
    timed: &[bool; profile::PHASES],
    wall: f64,
) -> String {
    let parts: Vec<String> = profile::KEYS
        .iter()
        .zip(totals)
        .zip(timed)
        .filter(|(_, ran)| **ran)
        .map(|((key, (seconds, _, _)), _)| format!("{key} {:.2}", seconds * 1e3))
        .collect();
    let sum: f64 = totals.iter().map(|(seconds, _, _)| seconds).sum();
    format!(
        "stage times, {rows} rows from {from:?}, ms: {} | stages {:.2} of {:.2} on the host",
        parts.join(", "),
        sum * 1e3,
        wall * 1e3
    )
}

/// Runs `$body` as the stage `$phase` of the pass clocked by `$clock` (and, for a product, adds its
/// weight bytes and multiply-adds, computed only where the pass is clocked); an unclocked pass runs the
/// body alone.
macro_rules! timed {
    ($clock:ident, $phase:ident, $bytes:expr, $products:expr, $body:expr) => {{
        let started = PassClock::start(&$clock);
        let value = $body;
        if let (Some(clock), Some(started)) = ($clock.as_mut(), started) {
            clock.add(
                profile::Phase::$phase,
                started.elapsed().as_secs_f64(),
                $bytes,
                $products,
            );
        }
        value
    }};
    ($clock:ident, $phase:ident, $body:expr) => {
        timed!($clock, $phase, 0, 0, $body)
    };
}

/// How a step runs: the ISA level its products dispatch at and the participants it leases. Neither
/// changes a bit of what it answers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepOptions {
    pub isa: Isa,
    pub participants: usize,
    /// The product the planes are read by. **This one changes the bits**: the exact `f32` product, or the integer one (activations quantised to `Q8` blocks, dotted against the planes'
    /// own codes) that a call asks for under the load's plan (`HybridProgram::prompt_compute` for a prompt chunk, `decode_compute` for a decode step). The
    /// vocabulary head reads `HybridProgram::decode_compute` on every road.
    pub compute: Compute,
    /// The key bytes of a row's context from which a pass in memory reads it in parts
    /// ([`crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES`]; a test names its own to take either road).
    pub parts_from: usize,
    /// The floats of the step's tiles a band of the integer head fills ([`crate::hybrid_engine::worker_peak`]'s; a test names fewer to cut
    /// the head into bands of a few rows). Changes no bit: an output is one row's dot with one token's codes.
    pub head_band_floats: usize,
}

impl StepOptions {
    /// The running CPU at its configured level, on up to every participant a lease may have.
    pub(crate) fn configured() -> Self {
        Self {
            isa: Isa::configured(),
            participants: PARTICIPANTS,
            compute: Compute::Exact,
            parts_from: crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES,
            head_band_floats: usize::MAX,
        }
    }
}

/// Where in a layer an observer of a step sees the hidden rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerPoint {
    /// After the mixer and its residual.
    Mixer,
    /// After the feed-forward and its residual: the layer's output.
    Layer,
}

/// An observer of a step's hidden rows: the layer, the stage and the chunk's rows, token-major.
pub(crate) type Observer<'a> = &'a mut dyn FnMut(usize, LayerPoint, &[f32]);

/// `exp` of the contract (`tenta-exp` v1), widened and rounded once. Its branchless form
/// (`tenta_numerics::tenta_exp_branchless`, the same bits for every input) so a loop over a row
/// vectorizes at the step's ISA level.
#[inline(always)]
fn exp(x: f32) -> f32 {
    // the lane form of the contract's exponential (the Piper voice's, bit for bit `tenta_exp`): its floor and magic-number scaling vectorise at AVX2, where the
    // `f64` to `i64` conversion of `tenta_exp_branchless` does not
    crate::piper_voice::expf(x)
}

/// `1 / (1 + exp(−x))`, in `f64` over `tenta-exp`, rounded once.
#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + tenta_numerics::tenta_exp_branchless(-f64::from(x)))) as f32
}

/// `x · sigmoid(x)`, the reference's form, in `f64` over `tenta-exp`, rounded once.
#[inline(always)]
fn silu(x: f32) -> f32 {
    let x = f64::from(x);
    (x * (1.0 / (1.0 + tenta_numerics::tenta_exp_branchless(-x)))) as f32
}

/// `ln(1 + e^x)` of the contract (`tenta-softplus` v1), widened and rounded once.
#[inline]
fn softplus(x: f32) -> f32 {
    tenta_numerics::tenta_softplus(f64::from(x)) as f32
}

/// **RMS normalisation of a row in place**, the reference's form: `mean = Σx² / n` (summed in
/// order), `inverse = 1 / sqrt(mean + eps)`, `x ← x · (inverse · weight)`.
#[inline(always)]
fn rms_in_place(row: &mut [f32], weight: &[f32], epsilon: f32) {
    let squares = row.iter().fold(0.0_f32, |sum, value| sum + value * value);
    let inverse = 1.0 / (squares / row.len() as f32 + epsilon).sqrt();
    for (value, scale) in row.iter_mut().zip(weight) {
        *value *= inverse * scale;
    }
}

/// [`rms_in_place`] from `input` into `out`.
fn rms_into(input: &[f32], weight: &[f32], epsilon: f32, out: &mut [f32]) {
    out.copy_from_slice(input);
    rms_in_place(out, weight, epsilon);
}

/// **L2 normalisation in the GGUF form** the reference follows: `x / max(‖x‖, eps)`, the norm a
/// sequential sum of squares, applied as a multiplication by `1 / max(‖x‖, eps)` as the reference
/// does.
#[inline(always)]
fn l2_in_place(row: &mut [f32], epsilon: f32) {
    let norm = row
        .iter()
        .fold(0.0_f32, |sum, value| sum + value * value)
        .sqrt();
    let inverse = 1.0 / norm.max(epsilon);
    for value in row.iter_mut() {
        *value *= inverse;
    }
}

/// **The IMROPE angles of a row whose three position ids are `ids`** (`[t, row, col]`): pair `j`
/// turns at the id of its stream ([`imrope_stream`]), the angle in `f64`, `tenta-cos` and
/// `tenta-sin` v1, each rounded once. A row of three equal ids answers [`rotary_angles`]' bits at
/// that position: the same product and the same functions.
pub(crate) fn imrope_angles(frequencies: &[f64], ids: [usize; 3], angles: &mut [f32]) {
    let half = frequencies.len();
    let (cosines, sines) = angles.split_at_mut(half);
    for (pair, ((frequency, cosine), sine)) in
        frequencies.iter().zip(cosines).zip(sines).enumerate()
    {
        let angle = ids[imrope_stream(pair)] as f64 * frequency;
        *cosine = tenta_numerics::tenta_cos(angle) as f32;
        *sine = tenta_numerics::tenta_sin(angle) as f32;
    }
}

/// **The angles of the row at sequence index `index` of a seat whose image runs are `runs`**: the
/// plain rotary at the index for a seat with no run, otherwise the row's IMROPE ids — a text row's
/// three ids are its rotary position, which turns through the plain rotary's road.
pub(crate) fn row_angles(frequencies: &[f64], runs: &[ImageRun], index: usize, angles: &mut [f32]) {
    if runs.is_empty() {
        rotary_angles(frequencies, index, angles);
        return;
    }
    let ids = position_ids(runs, index);
    if ids[0] == ids[1] && ids[1] == ids[2] {
        rotary_angles(frequencies, ids[0], angles);
    } else {
        imrope_angles(frequencies, ids, angles);
    }
}

/// **The NEOX rotary of one head** over its first `2 · half` elements: element `i` turns with
/// element `i + half` (`low·cos − high·sin`, `low·sin + high·cos`); the rest of the head is left as
/// it is. `angles` holds the `half` cosines, then the `half` sines.
pub(crate) fn rotate_halves(head: &mut [f32], angles: &[f32]) {
    let half = angles.len() / 2;
    let (cosines, sines) = angles.split_at(half);
    let (low, rest) = head.split_at_mut(half);
    for (((low, high), cosine), sine) in low
        .iter_mut()
        .zip(&mut rest[..half])
        .zip(cosines)
        .zip(sines)
    {
        let (a, b) = (*low, *high);
        *low = a * cosine - b * sine;
        *high = a * sine + b * cosine;
    }
}

/// **Half-precision bits as `f32`, exactly** — `tenta_quant::fp16_to_f32`'s three cases computed
/// side by side and one selected, so a loop over a row compiles to vector selects at every level
/// (the branches of the shared form keep it scalar). `half_lanes_are_the_shared_conversion` holds
/// every one of the 65,536 inputs to the shared form, bit for bit.
#[inline(always)]
pub(crate) fn half(bits: u16) -> f32 {
    let bits = u32::from(bits);
    let sign = (bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x03ff;
    let normal = f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13));
    let special = f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13));
    // a subnormal half is exactly `mantissa · 2⁻²⁴`, non-negative, with the sign put back
    let subnormal =
        f32::from_bits((mantissa as f32 * f32::from_bits((127 - 24) << 23)).to_bits() | sign);
    if exponent == 0 {
        subnormal
    } else if exponent == 0x1f {
        special
    } else {
        normal
    }
}

/// `Σ a·b` through the sixteen lanes and the fixed tree, `b` read from half precision.
#[inline(always)]
fn dot_half(a: &[f32], b: &[u16]) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    let (whole, rest) = a.as_chunks::<LANES>();
    let (bits_whole, bits_rest) = b.as_chunks::<LANES>();
    for (chunk, bits) in whole.iter().zip(bits_whole) {
        for l in 0..LANES {
            lanes[l] += chunk[l] * half(bits[l]);
        }
    }
    for (lane, (x, y)) in lanes.iter_mut().zip(rest.iter().zip(bits_rest)) {
        *lane += x * half(*y);
    }
    reduce(&lanes)
}

/// **Causal attention of one query head** over `context` cached positions of its key-value head,
/// times the head's output gate: scores `(q·k) · scale` through the fixed tree, the softmax's
/// `exp(score − peak)` (`tenta-exp`) summed in ascending position, the weighted values summed in
/// ascending position, `sum / total · sigmoid(gate)`. `scores` holds at least `context` values and
/// `accumulator` one head. The keys and values are read run by run of the seat's consecutive
/// blocks ([`KvView`]), position `p` of a run at `(p − first) × row + offset`, in ascending
/// position, so a run's edge changes no operation and no order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn attend_gated(
    query: &[f32],
    gate: Option<&[f32]>,
    keys: KvView<'_>,
    values: KvView<'_>,
    offset: usize,
    context: usize,
    scale: f32,
    infinite_score_is_nan: bool,
    scores: &mut [f32],
    accumulator: &mut [f32],
) {
    gated_scores(query, keys, offset, context, scale, scores);
    if infinite_score_is_nan {
        negative_infinity_to_nan(&mut scores[..context]);
    }
    let total = softmax(&mut scores[..context]);
    gated_values(
        values,
        offset,
        context,
        query.len(),
        &scores[..context],
        accumulator,
        false,
    );
    finish(accumulator, total, gate);
}

/// **[`attend_gated`]'s scores of the positions `keys` holds below `context`**: `(q·k) · scale`
/// through the fixed tree, each at its own place of `scores` (a part of a streamed seat's span
/// writes its own positions, the parts together every position once).
#[inline(always)]
fn gated_scores(
    query: &[f32],
    keys: KvView<'_>,
    offset: usize,
    context: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let width = query.len();
    let row = keys.row;
    for (span, first, cells) in keys.spans(0..context) {
        for position in span {
            let at = (position - first) * row + offset;
            scores[position] = dot_half(query, &cells[at..at + width]) * scale;
        }
    }
}

/// **[`Attend::infinite_score_is_nan`]'s rule**: every `−∞` score becomes NaN, every other keeps its bits.
#[inline(always)]
fn negative_infinity_to_nan(scores: &mut [f32]) {
    for score in scores.iter_mut() {
        if *score == f32::NEG_INFINITY {
            *score = f32::NAN;
        }
    }
}

/// **The softmax's weights in place and their total**: `exp(score − peak)` (`tenta-exp`), the total
/// summed in ascending position after the exponentials (the same sum as one loop).
#[inline(always)]
fn softmax(scores: &mut [f32]) -> f32 {
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for score in scores.iter_mut() {
        *score = exp(*score - peak);
    }
    scores.iter().fold(0.0_f32, |total, score| total + score)
}

/// **[`attend_gated`]'s weighted values of the positions `values` holds below `context`**, each
/// element summed in ascending position into `accumulator`: from zero, or (`resume`, a later part
/// of a streamed seat's span) on from the sums the parts before left there, the same additions in
/// the same order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gated_values(
    values: KvView<'_>,
    offset: usize,
    context: usize,
    width: usize,
    weights: &[f32],
    accumulator: &mut [f32],
    resume: bool,
) {
    let row = values.row;
    if !resume {
        accumulator.fill(0.0);
    }
    for (span, first, cells) in values.spans(0..context) {
        for position in span {
            let at = (position - first) * row + offset;
            let weight = weights[position];
            for (sum, bits) in accumulator.iter_mut().zip(&cells[at..at + width]) {
                *sum += weight * half(*bits);
            }
        }
    }
}

/// The weighted sum over the total, times the output gate's sigmoid where the head has one (the dense decoder's heads have none).
#[inline(always)]
fn finish(accumulator: &mut [f32], total: f32, gate: Option<&[f32]>) {
    match gate {
        Some(gate) => {
            for (sum, gate) in accumulator.iter_mut().zip(gate) {
                *sum = *sum / total * sigmoid(*gate);
            }
        }
        None => {
            for sum in accumulator.iter_mut() {
                *sum /= total;
            }
        }
    }
}

/// [`attend_gated`] at an ISA level: the same operations in the same order, compiled with the
/// level's vector registers (a lane-parallel loop is the only thing a level changes).
pub(crate) struct Attend<'a> {
    pub(crate) query: &'a [f32],
    /// The head's output gate, where it has one.
    pub(crate) gate: Option<&'a [f32]>,
    /// The seat's keys of the layer, read through its blocks.
    pub(crate) keys: KvView<'a>,
    /// The seat's values of the layer.
    pub(crate) values: KvView<'a>,
    pub(crate) offset: usize,
    pub(crate) context: usize,
    pub(crate) scale: f32,
    /// **A visible position's `−∞` score is NaN** (Gemma 4, ADR-0016 amendment of 2026-12-02: an infinite key or query
    /// propagates to the row, never a weight of zero; every score here is a visible position's, a masked one is not
    /// scored). Finite scores keep their bits.
    pub(crate) infinite_score_is_nan: bool,
    /// **The weights rounded once to half precision before they weigh the values** (the Gemma 4 oracle's declared step:
    /// what a GPU's `P·V` over a half tile reads); the softmax's total stays the `f32` sum.
    pub(crate) weights_in_half: bool,
    pub(crate) scores: &'a mut [f32],
    pub(crate) accumulator: &'a mut [f32],
}

impl SimdKernel for Attend<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.run(Portable);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run(token);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_f16c(self, token: tenta_cpu_simd::Avx2F16c) {
        self.run(crate::dense_kernels::Avx2Half(token));
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run(token);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run(token);
    }
}

/// Sixteen half-precision values of a cache as a level's lanes ([`Lane16::load_half`]: [`half`]'s
/// values; a cache holds no signalling NaN).
#[inline(always)]
fn load_half<L: Lane16>(lane: L, bits: &[u16]) -> L::V {
    match bits.first_chunk::<LANES>() {
        Some(bits) => lane.load_half(bits),
        None => lane.zero(),
    }
}

/// Positions whose scores [`Attend::run`] computes side by side (independent sums).
const SCORE_POSITIONS: usize = 4;
/// Lane groups of the value sum [`Attend::run`] carries in registers over the positions.
const VALUE_GROUPS: usize = 4;

impl Attend<'_> {
    /// **[`attend_gated`] with its sums in registers** (TF-P02-104 slice 5): the scores of
    /// [`SCORE_POSITIONS`] positions side by side, each through the sixteen lanes and the fixed
    /// tree; the weighted values [`VALUE_GROUPS`] lane groups at a time, each element summed over
    /// the positions in ascending order. Every value is [`attend_gated`]'s, by the same operations
    /// in the same order; a head whose width is not a whole number of lanes runs that form.
    #[inline(always)]
    fn run<L: Lane16>(self, lane: L) {
        let width = self.query.len();
        if !width.is_multiple_of(LANES) || width == 0 {
            attend_gated(
                self.query,
                self.gate,
                self.keys,
                self.values,
                self.offset,
                self.context,
                self.scale,
                self.infinite_score_is_nan,
                self.scores,
                self.accumulator,
            );
            return;
        }
        let context = self.context;
        let scores = &mut self.scores[..context];
        lane_scores(
            lane,
            self.query,
            self.keys,
            self.offset,
            context,
            self.scale,
            scores,
        );
        if self.infinite_score_is_nan {
            negative_infinity_to_nan(scores);
        }
        let total = softmax(scores);
        if self.weights_in_half {
            for score in scores.iter_mut() {
                *score = tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*score));
            }
        }
        let accumulator = &mut self.accumulator[..width];
        lane_values(
            lane,
            self.values,
            self.offset,
            context,
            scores,
            accumulator,
            false,
        );
        finish(accumulator, total, self.gate);
    }
}

/// **[`Attend::run`]'s scores of the positions `keys` holds below `context`**: [`SCORE_POSITIONS`]
/// positions side by side, each through the sixteen lanes and the fixed tree, each at its own place
/// of `scores` (a part of a streamed seat's span writes its own positions). The head is a whole
/// number of lanes wide.
#[inline(always)]
fn lane_scores<L: Lane16>(
    lane: L,
    query: &[f32],
    keys: KvView<'_>,
    offset: usize,
    context: usize,
    scale: f32,
    scores: &mut [f32],
) {
    {
        let query = query.as_chunks::<LANES>().0;
        let row = keys.row;
        // run by run of the seat's consecutive blocks, a run addressed as a plane from its first
        // position (one run from zero for a seat on consecutive blocks: the plane it held)
        for (span, first, cells) in keys.spans(0..context) {
            let key = |position: usize, c: usize| {
                let at = (position - first) * row + offset + c * LANES;
                &cells[at..at + LANES]
            };
            let mut position = span.start;
            while position + SCORE_POSITIONS <= span.end {
                let mut sums = [lane.zero(); SCORE_POSITIONS];
                for (c, q) in query.iter().enumerate() {
                    let q = lane.load(q);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        *sum = lane.mul_add(*sum, q, load_half(lane, key(position + k, c)));
                    }
                }
                for (k, sum) in sums.iter().enumerate() {
                    scores[position + k] = reduce(&lane.store(*sum)) * scale;
                }
                position += SCORE_POSITIONS;
            }
            while position < span.end {
                let mut sum = lane.zero();
                for (c, q) in query.iter().enumerate() {
                    sum = lane.mul_add(sum, lane.load(q), load_half(lane, key(position, c)));
                }
                scores[position] = reduce(&lane.store(sum)) * scale;
                position += 1;
            }
        }
    }
}

/// **[`Attend::run`]'s weighted values of the positions `values` holds below `context`**:
/// [`VALUE_GROUPS`] lane groups at a time, each element summed over the positions in ascending
/// order into `accumulator`, from zero or (`resume`, a later part of a streamed seat's span) on from
/// the sums the parts before stored there (a sum stored and loaded is the same value, so the
/// additions and their order are one loop's). The head is a whole number of lanes wide.
#[inline(always)]
fn lane_values<L: Lane16>(
    lane: L,
    values: KvView<'_>,
    offset: usize,
    context: usize,
    scores: &[f32],
    accumulator: &mut [f32],
    resume: bool,
) {
    {
        let chunks = accumulator.len() / LANES;
        let row = values.row;
        let start = |accumulator: &[f32], at: usize| {
            if resume {
                accumulator[at..at + LANES]
                    .first_chunk::<LANES>()
                    .map_or_else(|| lane.zero(), |held| lane.load(held))
            } else {
                lane.zero()
            }
        };
        let mut c = 0;
        while c < chunks {
            let groups = VALUE_GROUPS.min(chunks - c);
            if groups == VALUE_GROUPS {
                let mut sums: [L::V; VALUE_GROUPS] =
                    std::array::from_fn(|g| start(accumulator, (c + g) * LANES));
                for (span, first, cells) in values.spans(0..context) {
                    for position in span {
                        let weight = lane.splat(scores[position]);
                        let at = (position - first) * row + offset + c * LANES;
                        for (g, sum) in sums.iter_mut().enumerate() {
                            let bits = &cells[at + g * LANES..at + (g + 1) * LANES];
                            *sum = lane.mul_add(*sum, weight, load_half(lane, bits));
                        }
                    }
                }
                for (g, sum) in sums.iter().enumerate() {
                    accumulator[(c + g) * LANES..(c + g + 1) * LANES]
                        .copy_from_slice(&lane.store(*sum));
                }
            } else {
                for g in 0..groups {
                    let mut sum = start(accumulator, (c + g) * LANES);
                    for (span, first, cells) in values.spans(0..context) {
                        for position in span {
                            let at = (position - first) * row + offset + (c + g) * LANES;
                            let bits = &cells[at..at + LANES];
                            let weight = lane.splat(scores[position]);
                            sum = lane.mul_add(sum, weight, load_half(lane, bits));
                        }
                    }
                    accumulator[(c + g) * LANES..(c + g + 1) * LANES]
                        .copy_from_slice(&lane.store(sum));
                }
            }
            c += groups;
        }
    }
}

/// **What one call of [`AttendPart`] does** for a part of a streamed seat's span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartStep {
    /// The scores of the part's positions, each at its own place of the row's scores.
    Scores,
    /// The part's weighted values summed on into the accumulator (the softmax's weights already in
    /// the scores); `resume` for every part after the first.
    Values { resume: bool },
}

/// **One query head's attention over one part of a streamed seat's span** (ADR-0069 B3 step 3):
/// [`Attend::run`]'s scores ([`PartStep::Scores`]) or its weighted values ([`PartStep::Values`]) of
/// the positions `view` holds, at the ISA level and in the form (a whole number of lanes wide or
/// not) [`Attend`] takes, so every part's operations are the one loop's in the one order: a row
/// attended part by part, its scores and sums kept between the parts, answers the bits of the row
/// attended whole ([`attend_finish`] after the last part).
pub(crate) struct AttendPart<'a> {
    pub(crate) query: &'a [f32],
    pub(crate) view: KvView<'a>,
    pub(crate) offset: usize,
    pub(crate) context: usize,
    pub(crate) scale: f32,
    pub(crate) step: PartStep,
    /// The row's scores over its context (at least `context` values).
    pub(crate) scores: &'a mut [f32],
    /// The head's sums (one head wide).
    pub(crate) accumulator: &'a mut [f32],
}

impl SimdKernel for AttendPart<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.run(Portable);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run(token);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_f16c(self, token: tenta_cpu_simd::Avx2F16c) {
        self.run(crate::dense_kernels::Avx2Half(token));
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run(token);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run(token);
    }
}

impl AttendPart<'_> {
    #[inline(always)]
    fn run<L: Lane16>(self, lane: L) {
        let width = self.query.len();
        let lanes = width.is_multiple_of(LANES) && width > 0;
        let context = self.context;
        match self.step {
            PartStep::Scores if lanes => lane_scores(
                lane,
                self.query,
                self.view,
                self.offset,
                context,
                self.scale,
                &mut self.scores[..context],
            ),
            PartStep::Scores => gated_scores(
                self.query,
                self.view,
                self.offset,
                context,
                self.scale,
                &mut self.scores[..context],
            ),
            PartStep::Values { resume } if lanes => lane_values(
                lane,
                self.view,
                self.offset,
                context,
                &self.scores[..context],
                &mut self.accumulator[..width],
                resume,
            ),
            PartStep::Values { resume } => gated_values(
                self.view,
                self.offset,
                context,
                width,
                &self.scores[..context],
                &mut self.accumulator[..width],
                resume,
            ),
        }
    }
}

/// **Between a streamed row's parts**: its scores turned into the softmax's weights, answering
/// their total ([`Attend::run`]'s, the same operations in the same order).
pub(crate) fn attend_softmax(scores: &mut [f32]) -> f32 {
    softmax(scores)
}

/// **After a streamed row's last part**: the weighted sum over the total, times the head's output
/// gate where it has one ([`Attend::run`]'s end).
pub(crate) fn attend_finish(accumulator: &mut [f32], total: f32, gate: Option<&[f32]>) {
    finish(accumulator, total, gate);
}

/// Positions one task of a decode step's attention scores covers ([`AttendScores`]).
const SCORE_BLOCK: usize = 64;
/// Lane groups of one task of a decode step's attention values ([`AttendValues`]).
const DECODE_VALUE_GROUPS: usize = 2;
/// Head dimensions one task of a decode step's attention values covers ([`AttendValues`]).
const VALUE_BLOCK: usize = DECODE_VALUE_GROUPS * LANES;

/// **The scores of a decode step's query heads at a block of positions** (TF-P02-104 slice 5): for
/// each of the key-value head's query heads, the positions of `outs` from `first`, each
/// `(q·k) · scale` through the sixteen lanes and the fixed tree — [`Attend::run`]'s scores, the
/// block's keys read once from memory for every head of the group.
struct AttendScores<'a, 'b> {
    /// Each query head's row (`width` values).
    queries: &'a [&'a [f32]],
    /// The seat's keys of the layer, read through its blocks (a block of positions may cross a
    /// block edge: every position is read through its own block).
    keys: KvView<'a>,
    offset: usize,
    first: usize,
    scale: f32,
    /// Each query head's scores of the block.
    outs: &'b mut [&'a mut [f32]],
}

impl SimdKernel for AttendScores<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.run(Portable);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run(token);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run(token);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run(token);
    }
}

impl AttendScores<'_, '_> {
    #[inline(always)]
    fn run<L: Lane16>(self, lane: L) {
        let (offset, block_first, keys) = (self.offset, self.first, self.keys);
        let row = keys.row;
        for (query, out) in self.queries.iter().zip(self.outs.iter_mut()) {
            let query = query.as_chunks::<LANES>().0;
            // run by run of the seat's consecutive blocks inside the block of positions
            for (span, first, cells) in keys.spans(block_first..block_first + out.len()) {
                let key = |position: usize, c: usize| {
                    let at = (position - first) * row + offset + c * LANES;
                    &cells[at..at + LANES]
                };
                let mut position = span.start;
                while position + SCORE_POSITIONS <= span.end {
                    let mut sums = [lane.zero(); SCORE_POSITIONS];
                    for (c, q) in query.iter().enumerate() {
                        let q = lane.load(q);
                        for (k, sum) in sums.iter_mut().enumerate() {
                            *sum = lane.mul_add(*sum, q, load_half(lane, key(position + k, c)));
                        }
                    }
                    for (k, sum) in sums.iter().enumerate() {
                        out[position + k - block_first] = reduce(&lane.store(*sum)) * self.scale;
                    }
                    position += SCORE_POSITIONS;
                }
                while position < span.end {
                    let mut sum = lane.zero();
                    for (c, q) in query.iter().enumerate() {
                        sum = lane.mul_add(sum, lane.load(q), load_half(lane, key(position, c)));
                    }
                    out[position - block_first] = reduce(&lane.store(sum)) * self.scale;
                    position += 1;
                }
            }
        }
    }
}

/// **A decode step's attention output at [`VALUE_BLOCK`] dimensions** of each query head of a
/// key-value head: the head's softmax over its scores (`exp(score − peak)`, `tenta-exp`, summed in
/// ascending position), the weighted values of the block's dimensions summed over the positions in
/// ascending order, `sum / total · sigmoid(gate)` — [`Attend::run`]'s operations and order.
struct AttendValues<'a> {
    /// Each query head's scores over the context.
    scores: &'a [&'a [f32]],
    /// Each query head's gate values of the block.
    gates: &'a [&'a [f32]],
    /// The seat's values of the layer, read through its blocks.
    values: KvView<'a>,
    /// The block's first dimension in a cache row.
    offset: usize,
    /// Each query head's output cells of the block.
    outs: &'a [&'a [AtomicU32]],
}

impl SimdKernel for AttendValues<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.run(Portable);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run(token);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run(token);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run(token);
    }
}

impl AttendValues<'_> {
    #[inline(always)]
    fn run<L: Lane16>(self, lane: L) {
        let context = self.scores.first().map_or(0, |scores| scores.len());
        let mut weights = vec![0.0_f32; context];
        for ((scores, gates), outs) in self.scores.iter().zip(self.gates).zip(self.outs) {
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (weight, score) in weights.iter_mut().zip(scores.iter()) {
                *weight = exp(*score - peak);
            }
            let total = weights.iter().fold(0.0_f32, |total, weight| total + weight);
            let mut sums = [lane.zero(); DECODE_VALUE_GROUPS];
            let row = self.values.row;
            for (span, first, cells) in self.values.spans(0..context) {
                for position in span {
                    let weight = lane.splat(weights[position]);
                    let at = (position - first) * row + self.offset;
                    for (g, sum) in sums.iter_mut().enumerate() {
                        let bits = &cells[at + g * LANES..at + (g + 1) * LANES];
                        *sum = lane.mul_add(*sum, weight, load_half(lane, bits));
                    }
                }
            }
            let mut block = [0.0_f32; VALUE_BLOCK];
            for (to, sum) in block.as_chunks_mut::<LANES>().0.iter_mut().zip(&sums) {
                *to = lane.store(*sum);
            }
            for ((value, gate), cell) in block.iter_mut().zip(gates.iter()).zip(outs.iter()) {
                *value = *value / total * sigmoid(*gate);
                cell.store(value.to_bits(), Ordering::Relaxed);
            }
        }
    }
}

/// **One value head's gated delta rule over a chunk's tokens**, in order, its state advanced in
/// place; each token's output, RMS-normalised by `norm` and times `silu(z)`, is stored at
/// `out[token · inner + head · width ..]`.
struct DeltaHead<'a> {
    widths: &'a HybridWidths,
    head: usize,
    count: usize,
    /// The convolved, L2-normalised query, key and value streams, `count × channels`.
    convolved: &'a [f32],
    z: &'a [f32],
    alpha: &'a [f32],
    beta: &'a [f32],
    a: f32,
    dt_bias: f32,
    norm: &'a [f32],
    epsilon: f32,
    out: &'a [AtomicU32],
}

/// [`DeltaHead::run`] at an ISA level (lane-parallel loops over a state row, nothing reordered).
struct Delta<'a, 's> {
    head: DeltaHead<'a>,
    state: &'s mut [f32],
}

impl SimdKernel for Delta<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.head.run(Portable, self.state);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.head.run(token, self.state);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.head.run(token, self.state);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.head.run(token, self.state);
    }
}

/// A state width whose whole head [`DeltaHead`] steps with its sums in registers.
const HEAD_COLUMNS: usize = 128;
/// Lane groups of a [`HEAD_COLUMNS`]-wide head.
const HEAD_GROUPS: usize = HEAD_COLUMNS / LANES;

impl DeltaHead<'_> {
    #[inline(always)]
    fn run<L: Lane16>(&self, lane: L, state: &mut [f32]) {
        let w = self.widths;
        let width = w.state;
        let channels = w.channels();
        let key_span = w.key_heads * width;
        let inner = w.inner();
        let key_head = self.head % w.key_heads;
        let scale = 1.0 / (width as f32).sqrt();
        let mut query = vec![0.0_f32; width];
        let mut read = vec![0.0_f32; width];
        let mut output = vec![0.0_f32; width];
        for token in 0..self.count {
            let row = &self.convolved[token * channels..(token + 1) * channels];
            for (to, from) in query
                .iter_mut()
                .zip(&row[key_head * width..(key_head + 1) * width])
            {
                *to = from * scale;
            }
            let key = &row[key_span + key_head * width..key_span + (key_head + 1) * width];
            let value =
                &row[2 * key_span + self.head * width..2 * key_span + (self.head + 1) * width];
            let at = token * w.value_heads + self.head;
            let gate = softplus(self.alpha[at] + self.dt_bias) * self.a;
            let beta = sigmoid(self.beta[at]);
            let decay = exp(gate);
            // `S ← S·exp(g)` and `u = Sᵀk` in one pass, row by row: each cell decays before it is
            // read, and `u` sums the rows in ascending order, as two passes would
            if width == HEAD_COLUMNS {
                let groups = delta_lanes::<L, HEAD_GROUPS>(
                    lane,
                    state,
                    key,
                    &query,
                    value.as_chunks::<LANES>().0,
                    decay,
                    beta,
                );
                for (to, from) in output.as_chunks_mut::<LANES>().0.iter_mut().zip(&groups) {
                    *to = *from;
                }
                rms_in_place(&mut output, self.norm, self.epsilon);
                let base = token * inner + self.head * width;
                for (slot, z) in output.iter_mut().zip(&self.z[base..base + width]) {
                    *slot *= silu(*z);
                }
                store_cells(self.out, base, &output);
                continue;
            }
            read.fill(0.0);
            for (k, cells) in key.iter().zip(state.chunks_exact_mut(width)) {
                for (slot, cell) in read.iter_mut().zip(cells.iter_mut()) {
                    *cell *= decay;
                    *slot += *cell * k;
                }
            }
            // the correction `beta (v − u)`, kept where `u` was
            for (slot, v) in read.iter_mut().zip(value) {
                *slot = beta * (v - *slot);
            }
            // `S ← S + k (beta (v − u))ᵀ` and `o = Sᵀq` in one pass: each cell is updated before
            // it is read, and `o` sums the rows in ascending order
            output.fill(0.0);
            for ((k, q), cells) in key.iter().zip(&query).zip(state.chunks_exact_mut(width)) {
                for ((cell, delta), slot) in cells.iter_mut().zip(&read).zip(output.iter_mut()) {
                    *cell += k * delta;
                    *slot += *cell * q;
                }
            }
            rms_in_place(&mut output, self.norm, self.epsilon);
            let base = token * inner + self.head * width;
            for (slot, z) in output.iter_mut().zip(&self.z[base..base + width]) {
                *slot *= silu(*z);
            }
            store_cells(self.out, base, &output);
        }
    }
}

/// Columns of a recurrent head's state one prompt task carries ([`DeltaBand`]): 64 columns of a
/// 128-row state are 32 KiB, a first-level cache, and four lane groups of independent sums.
const DELTA_COLUMNS: usize = 64;
/// The fewest tokens every piece of a pass carries for the delta rule to run by column bands; a
/// decode step runs a head a task ([`DeltaHead`]).
const DELTA_SPLIT_TOKENS: usize = 8;

/// **Columns `start .. start + n` of one value head's gated delta rule over a chunk's tokens**
/// (TF-P02-104 slice 5): a column `j` of the state is read and written only by `u_j`, the
/// correction `beta (v_j − u_j)` and `o_j` — every sum runs down the column's rows, in ascending
/// order — so a band of columns steps on its own, each cell by [`DeltaHead::run`]'s operations in
/// its order: the same bits. `state` is the band's copy, `width × n`, row-major. Each token's `o`
/// columns are stored, before the norm, at `out[token · inner + head · width + start ..]`;
/// [`GateRows`] normalises and gates them.
struct DeltaBand<'a> {
    widths: &'a HybridWidths,
    head: usize,
    start: usize,
    count: usize,
    convolved: &'a [f32],
    alpha: &'a [f32],
    beta: &'a [f32],
    a: f32,
    dt_bias: f32,
    out: &'a [AtomicU32],
    state: &'a mut [f32],
}

impl SimdKernel for DeltaBand<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.run(Portable);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run(token);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run(token);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run(token);
    }
}

impl DeltaBand<'_> {
    #[inline(always)]
    fn run<L: Lane16>(self, lane: L) {
        let w = self.widths;
        let width = w.state;
        let channels = w.channels();
        let key_span = w.key_heads * width;
        let inner = w.inner();
        let key_head = self.head % w.key_heads;
        let scale = 1.0 / (width as f32).sqrt();
        let n = self.state.len() / width;
        let mut query = vec![0.0_f32; width];
        let mut output = [0.0_f32; DELTA_COLUMNS];
        for token in 0..self.count {
            let row = &self.convolved[token * channels..(token + 1) * channels];
            for (to, from) in query
                .iter_mut()
                .zip(&row[key_head * width..(key_head + 1) * width])
            {
                *to = from * scale;
            }
            let key = &row[key_span + key_head * width..key_span + (key_head + 1) * width];
            let first = 2 * key_span + self.head * width + self.start;
            let value = &row[first..first + n];
            let at = token * w.value_heads + self.head;
            let gate = softplus(self.alpha[at] + self.dt_bias) * self.a;
            let beta = sigmoid(self.beta[at]);
            let decay = exp(gate);
            let output = &mut output[..n];
            if n == DELTA_COLUMNS {
                let groups = delta_lanes::<L, DELTA_GROUPS>(
                    lane,
                    self.state,
                    key,
                    &query,
                    value.as_chunks::<LANES>().0,
                    decay,
                    beta,
                );
                for (to, from) in output.as_chunks_mut::<LANES>().0.iter_mut().zip(&groups) {
                    *to = *from;
                }
            } else {
                let mut read = [0.0_f32; DELTA_COLUMNS];
                let read = &mut read[..n];
                for (k, cells) in key.iter().zip(self.state.chunks_exact_mut(n)) {
                    for (slot, cell) in read.iter_mut().zip(cells.iter_mut()) {
                        *cell *= decay;
                        *slot += *cell * k;
                    }
                }
                for (slot, v) in read.iter_mut().zip(value) {
                    *slot = beta * (v - *slot);
                }
                output.fill(0.0);
                for ((k, q), cells) in key.iter().zip(&query).zip(self.state.chunks_exact_mut(n)) {
                    for ((cell, delta), slot) in
                        cells.iter_mut().zip(read.iter()).zip(output.iter_mut())
                    {
                        *cell += k * delta;
                        *slot += *cell * q;
                    }
                }
            }
            store_cells(
                self.out,
                token * inner + self.head * width + self.start,
                output,
            );
        }
    }
}

/// Lane groups of a [`DeltaBand`] of [`DELTA_COLUMNS`] columns.
const DELTA_GROUPS: usize = DELTA_COLUMNS / LANES;

/// **One token of the delta rule over a band of exactly `16 G` columns** at a level's
/// lanes, the sums `u` and `o` held in registers across the rows: each cell `S[i][j] ←
/// S[i][j]·decay`, `u_j += S[i][j]·k_i` over rows `i` ascending; `δ_j = beta (v_j − u_j)`;
/// `S[i][j] += k_i·δ_j`, `o_j += S[i][j]·q_i` over rows ascending — every column's operations
/// and order those of [`DeltaHead::run`]. Answers `o`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn delta_lanes<L: Lane16, const G: usize>(
    lane: L,
    state: &mut [f32],
    key: &[f32],
    query: &[f32],
    value: &[[f32; LANES]],
    decay: f32,
    beta: f32,
) -> [[f32; LANES]; G] {
    let columns = G * LANES;
    let decay = lane.splat(decay);
    let mut read = [lane.zero(); G];
    for (k, cells) in key.iter().zip(state.chunks_exact_mut(columns)) {
        let k = lane.splat(*k);
        for (sum, cells) in read.iter_mut().zip(cells.as_chunks_mut::<LANES>().0) {
            let cell = lane.mul(lane.load(cells), decay);
            *cells = lane.store(cell);
            *sum = lane.add(*sum, lane.mul(cell, k));
        }
    }
    let beta = lane.splat(beta);
    let delta: [L::V; G] =
        std::array::from_fn(|g| lane.mul(beta, lane.sub(lane.load(&value[g]), read[g])));
    let mut output = [lane.zero(); G];
    for ((k, q), cells) in key.iter().zip(query).zip(state.chunks_exact_mut(columns)) {
        let (k, q) = (lane.splat(*k), lane.splat(*q));
        for ((sum, delta), cells) in output
            .iter_mut()
            .zip(&delta)
            .zip(cells.as_chunks_mut::<LANES>().0)
        {
            let cell = lane.add(lane.load(cells), lane.mul(k, *delta));
            *cells = lane.store(cell);
            *sum = lane.add(*sum, lane.mul(cell, q));
        }
    }
    output.map(|sum| lane.store(sum))
}

/// **The delta rule's output rows normalised and gated** (after [`DeltaBand`]): every head of
/// every token of `rows` (`tokens × inner`, from token `first`) RMS-normalised by `norm` and times
/// `silu(z)`, [`DeltaHead::run`]'s operations after its sums.
struct GateRows<'a> {
    rows: &'a mut [f32],
    z: &'a [f32],
    width: usize,
    norm: &'a [f32],
    epsilon: f32,
}

impl SimdKernel for GateRows<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        for (head, z) in self
            .rows
            .chunks_exact_mut(self.width)
            .zip(self.z.chunks_exact(self.width))
        {
            rms_in_place(head, self.norm, self.epsilon);
            for (slot, z) in head.iter_mut().zip(z) {
                *slot *= silu(*z);
            }
        }
    }
}

/// Tokens of one task of a row-parallel pass ([`each_part`] over token rows).
const ROWS_TASK: usize = 4;
/// The fewest tokens a pass carries for its per-token operations to run over the lease; fewer run
/// on the caller (a decode step: no barrier).
const ROWS_PARALLEL: usize = 16;

/// **Runs `task(index, part)` for every part**, each part behind its own lock (one task holds it),
/// over the lease where `parallel`, on the caller otherwise. The parts are disjoint, so no part
/// waits.
fn each_part<T: Send>(
    lease: &mut Lease<'_>,
    parallel: bool,
    parts: Vec<T>,
    task: &(dyn Fn(usize, &mut T) + Sync),
) {
    if !parallel {
        for (index, mut part) in parts.into_iter().enumerate() {
            task(index, &mut part);
        }
        return;
    }
    let parts: Vec<Mutex<T>> = parts.into_iter().map(Mutex::new).collect();
    lease.run(parts.len(), &|index| {
        if let Ok(mut part) = parts[index].lock() {
            task(index, &mut part);
        }
    });
}

/// Values of one task of [`read_out_leased`].
const READ_OUT_TASK: usize = 1 << 14;

/// [`read_out`] over the lease for a long row (a prompt's product), on the caller for a short one.
fn read_out_leased(lease: &mut Lease<'_>, from: &[AtomicU32], into: &mut [f32]) {
    let parallel = into.len() >= 4 * READ_OUT_TASK;
    let parts: Vec<&mut [f32]> = into.chunks_mut(READ_OUT_TASK).collect();
    each_part(lease, parallel, parts, &|index, part| {
        let start = index * READ_OUT_TASK;
        read_out(&from[start..start + part.len()], part);
    });
}

/// **`x += add` row by row and, with `weight`, `normed = rms(x) · weight`**: the residual's adds and
/// the next norm of the same rows in one pass (each row's operations [`rms_into`]'s, after its
/// adds), parallel over tokens for a prompt.
#[allow(clippy::too_many_arguments)]
fn residual_and_norm(
    lease: &mut Lease<'_>,
    x: &mut [f32],
    add: &[f32],
    weight: Option<&[f32]>,
    epsilon: f32,
    normed: &mut [f32],
    count: usize,
    hidden: usize,
) {
    let span = ROWS_TASK * hidden;
    let parts: Vec<(&mut [f32], &mut [f32])> = x[..count * hidden]
        .chunks_mut(span)
        .zip(normed.chunks_mut(span))
        .collect();
    each_part(
        lease,
        count >= ROWS_PARALLEL,
        parts,
        &|index, (x, normed)| {
            let start = index * span;
            for ((row, add), out) in x
                .chunks_exact_mut(hidden)
                .zip(add[start..].chunks_exact(hidden))
                .zip(normed.chunks_exact_mut(hidden))
            {
                for (to, from) in row.iter_mut().zip(add) {
                    *to += *from;
                }
                if let Some(weight) = weight {
                    rms_into(row, weight, epsilon, out);
                }
            }
        },
    );
}

/// `normed = rms(x) · weight` row by row, parallel over tokens for a prompt.
fn norm_rows(
    lease: &mut Lease<'_>,
    x: &[f32],
    weight: &[f32],
    epsilon: f32,
    normed: &mut [f32],
    count: usize,
    hidden: usize,
) {
    let span = ROWS_TASK * hidden;
    let parts: Vec<&mut [f32]> = normed[..count * hidden].chunks_mut(span).collect();
    each_part(lease, count >= ROWS_PARALLEL, parts, &|index, out| {
        let start = index * span;
        for (row, out) in x[start..]
            .chunks_exact(hidden)
            .zip(out.chunks_exact_mut(hidden))
        {
            rms_into(row, weight, epsilon, out);
        }
    });
}

/// The per-token working rows of one chunk, role by role ([`pass_rows`]'s order).
struct Rows<'a> {
    x: &'a mut [f32],
    normed: &'a mut [f32],
    projected: &'a mut [f32],
    query: &'a mut [f32],
    key: &'a mut [f32],
    value: &'a mut [f32],
    attended: &'a mut [f32],
    mixed: &'a mut [f32],
    convolved: &'a mut [f32],
    z: &'a mut [f32],
    alpha: &'a mut [f32],
    beta: &'a mut [f32],
    gated: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    activated: &'a mut [f32],
    angles: &'a mut [f32],
}

fn split_rows<'a>(rows: &'a mut [f32], chunk: usize, widths: &HybridWidths) -> Rows<'a> {
    let sizes = pass_rows(widths);
    let mut rest = rows;
    let mut parts: [&mut [f32]; 18] = Default::default();
    for (part, size) in parts.iter_mut().zip(sizes) {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(chunk * size);
        *part = head;
        rest = tail;
    }
    let [
        x,
        normed,
        projected,
        query,
        key,
        value,
        attended,
        mixed,
        convolved,
        z,
        alpha,
        beta,
        _rule,
        gated,
        gate,
        up,
        activated,
        angles,
    ] = parts;
    Rows {
        x,
        normed,
        projected,
        query,
        key,
        value,
        attended,
        mixed,
        convolved,
        z,
        alpha,
        beta,
        gated,
        gate,
        up,
        activated,
        angles,
    }
}

/// Elements one band of an element-wise parallel kernel covers.
const MAP_BAND: usize = 4096;
/// Channels one task of the convolution covers: one recurrent head of the Qwen3.5 widths, so a query
/// or key band is L2-normalised in its task.
const CONV_BAND: usize = 128;

/// Stores `values` into `cells` from `start`.
#[inline(always)]
fn store_cells(cells: &[AtomicU32], start: usize, values: &[f32]) {
    for (cell, value) in cells[start..start + values.len()].iter().zip(values) {
        cell.store(value.to_bits(), Ordering::Relaxed);
    }
}

/// **The feed-forward's activation of one band**, `silu(gate) · up` element by element (a
/// lane-parallel loop at the level's width), written into the band's own part of the row.
struct GatedSilu<'a> {
    gate: &'a [f32],
    up: &'a [f32],
    out: &'a mut [f32],
}

impl SimdKernel for GatedSilu<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        for ((value, gate), up) in self.out.iter_mut().zip(self.gate).zip(self.up) {
            *value = silu(*gate) * up;
        }
    }
}

/// **The causal convolution and `silu` of one band of channels**, every token of the chunk: a
/// channel's sum walks its taps in order from zero, the oldest row first (the window's rows, then
/// the chunk's), exactly as the per-channel form; the band's taps are transposed once so each tap
/// is one lane-parallel pass over the band's channels.
struct ConvBand<'a> {
    start: usize,
    end: usize,
    channels: usize,
    kernel: usize,
    count: usize,
    taps: &'a [f32],
    history: &'a [f32],
    mixed: &'a [f32],
    cells: &'a [AtomicU32],
    /// The band is one query or key head: each token's activated head is L2-normalised with
    /// this epsilon before it is stored (what the rule reads).
    l2: Option<f32>,
}

impl SimdKernel for ConvBand<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        let (start, end, channels, kernel) = (self.start, self.end, self.channels, self.kernel);
        let n = end - start;
        let mut transposed = [[0.0_f32; CONV_BAND]; 16];
        for (local, weights) in self.taps[start * kernel..end * kernel]
            .chunks_exact(kernel)
            .enumerate()
        {
            for (tap, weight) in weights.iter().enumerate() {
                transposed[tap][local] = *weight;
            }
        }
        let mut sums = [0.0_f32; CONV_BAND];
        let mut activated = [0.0_f32; CONV_BAND];
        for token in 0..self.count {
            let sums = &mut sums[..n];
            sums.fill(0.0);
            for (tap, weights) in transposed.iter().enumerate().take(kernel) {
                // row `token + tap` of the window's `kernel − 1` rows followed by the chunk's
                let at = token + tap;
                let row = if at < kernel - 1 {
                    &self.history[at * channels + start..at * channels + end]
                } else {
                    let m = at - (kernel - 1);
                    &self.mixed[m * channels + start..m * channels + end]
                };
                for ((sum, value), weight) in sums.iter_mut().zip(row).zip(&weights[..n]) {
                    *sum += value * weight;
                }
            }
            let activated = &mut activated[..n];
            for (out, sum) in activated.iter_mut().zip(sums.iter()) {
                *out = silu(*sum);
            }
            if let Some(epsilon) = self.l2 {
                l2_in_place(activated, epsilon);
            }
            store_cells(self.cells, token * channels + start, activated);
        }
    }
}

/// The context one step's chunk runs in.
struct Run<'a> {
    program: &'a HybridProgram,
    weights: &'a [u8],
    isa: Isa,
    frequencies: &'a [f64],
    compute: Compute,
    parts_from: usize,
    head_band_floats: usize,
}

impl Run<'_> {
    /// `out[token · rows + row] = plane[row] · input[token]` for the chunk's `count` tokens.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        lease: &mut Lease<'_>,
        tiles: &mut Vec<f32>,
        plane: &HybridPlane,
        input: &[f32],
        count: usize,
        cells: &[AtomicU32],
        out: &mut [f32],
    ) -> io::Result<()> {
        if self.compute == Compute::Int && plane.int_format().is_some() {
            return self.project_int(lease, &[plane], input, count, [out]);
        }
        let n = count * plane.rows;
        products_leased_in(
            lease,
            self.isa,
            count,
            &[ProductCall {
                quant: plane.quant,
                layout: plane.layout,
                plane: plane.bytes(self.weights)?,
                rows: plane.rows,
                columns: plane.columns,
                activations: &input[..count * plane.columns],
                out: &cells[..n],
            }],
            tiles,
        );
        read_out_leased(lease, &cells[..n], &mut out[..n]);
        Ok(())
    }

    /// **The integer product of several planes over one input** (`Q8` activations against the planes' own codes), as the tasks of one step on the lease the step holds: the rows are
    /// quantised once for each format class the planes read (the activation layout is per class), every output row is its own token's, and a row's bits depend on that row alone.
    fn project_int<const N: usize>(
        &self,
        lease: &mut Lease<'_>,
        planes: &[&HybridPlane],
        input: &[f32],
        count: usize,
        outs: [&mut [f32]; N],
    ) -> io::Result<()> {
        let columns = planes.first().map_or(0, |plane| plane.columns);
        let mut quantised: Vec<(IntFormat, Activations)> = Vec::with_capacity(2);
        for plane in planes {
            let format = plane
                .int_format()
                .ok_or_else(|| invalid("a plane the integer product does not read"))?;
            if plane.columns != columns {
                return Err(invalid("planes over one input share its width"));
            }
            if !quantised
                .iter()
                .any(|(held, _)| held.layout() == format.layout())
            {
                quantised.push((
                    format,
                    Activations::quantise(&input[..count * columns], count, columns, format)?,
                ));
            }
        }
        let mut jobs = Vec::with_capacity(N);
        for (plane, out) in planes.iter().zip(outs) {
            let format = plane
                .int_format()
                .ok_or_else(|| invalid("a plane the integer product does not read"))?;
            let activations = quantised
                .iter()
                .find(|(held, _)| held.layout() == format.layout())
                .map(|(_, activations)| activations)
                .ok_or_else(|| invalid("a plane's activations were not quantised"))?;
            let (geometry, raw) = plane.geometry();
            jobs.push(Job::over_layout(
                &geometry,
                raw,
                self.weights,
                0,
                plane.rows,
                activations,
                &mut out[..count * plane.rows],
                None,
            )?);
        }
        product_group_in(lease, &jobs)
    }

    /// **The vocabulary head in the integer product, a band of its rows at a time** (owner decision of 2026-11-25): the `count`
    /// rows of `input` quantised once, then as many of the head's rows a band as `count` rows of them fill in `peak` floats of
    /// `tiles` (the seat's priced worker peak: no whole-vocabulary scratch), each band's row `r` handed to `into(r, first, band)`.
    /// A row's bits are its own whatever the band: an output is one row's dot with one token's codes. Every logits row is one
    /// vocabulary wide before the step begins (`admit_run` refuses another width by name, before any seat's position or state moves), so a band's copy always fits.
    /// **A step that fails part way leaves the bands it copied in the caller's rows**: a failed step's logits are no answer, and the
    /// host reads none of them (the step's refusal is its outcome; the coordinator's ruling of 2026-11-26).
    #[allow(clippy::too_many_arguments)]
    fn head_int(
        &self,
        lease: &mut Lease<'_>,
        head: &HybridPlane,
        input: &[f32],
        count: usize,
        tiles: &mut Vec<f32>,
        peak: usize,
        mut into: impl FnMut(usize, usize, &[f32]) -> io::Result<()>,
    ) -> io::Result<()> {
        let format = head
            .int_format()
            .ok_or_else(|| invalid("a plane the integer product does not read"))?;
        let activations =
            Activations::quantise(&input[..count * head.columns], count, head.columns, format)?;
        let (geometry, raw) = head.geometry();
        let band = (peak / count.max(1)).clamp(1, head.rows);
        if tiles.len() < band * count {
            tiles
                .try_reserve_exact(band * count - tiles.len())
                .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
            tiles.resize(band * count, 0.0);
        }
        let mut first = 0;
        while first < head.rows {
            let width = band.min(head.rows - first);
            {
                let out = &mut tiles[..count * width];
                let job = Job::over_layout(
                    &geometry,
                    raw,
                    self.weights,
                    first,
                    width,
                    &activations,
                    out,
                    None,
                )?;
                product_group_in(lease, std::slice::from_ref(&job))?;
            }
            for row in 0..count {
                into(row, first, &tiles[row * width..(row + 1) * width])?;
            }
            first += width;
        }
        Ok(())
    }

    /// **Several planes over the same input in one parallel step** (`products_leased`), each into
    /// its own row, where the cells hold every product's outputs at once; one after another
    /// otherwise. The same bits either way.
    #[allow(clippy::too_many_arguments)]
    fn project_together<const N: usize>(
        &self,
        lease: &mut Lease<'_>,
        tiles: &mut Vec<f32>,
        planes: [&HybridPlane; N],
        input: &[f32],
        count: usize,
        cells: &[AtomicU32],
        outs: [&mut [f32]; N],
    ) -> io::Result<()> {
        if self.compute == Compute::Int && planes.iter().all(|plane| plane.int_format().is_some()) {
            return self.project_int(lease, &planes, input, count, outs);
        }
        let needed: usize = planes.iter().map(|plane| count * plane.rows).sum();
        if needed > cells.len() || N > 8 {
            for (plane, out) in planes.into_iter().zip(outs) {
                self.project(lease, tiles, plane, input, count, cells, out)?;
            }
            return Ok(());
        }
        let mut calls = Vec::with_capacity(N);
        let mut at = 0;
        for plane in planes {
            let n = count * plane.rows;
            calls.push(ProductCall {
                quant: plane.quant,
                layout: plane.layout,
                plane: plane.bytes(self.weights)?,
                rows: plane.rows,
                columns: plane.columns,
                activations: &input[..count * plane.columns],
                out: &cells[at..at + n],
            });
            at += n;
        }
        products_leased_in(lease, self.isa, count, &calls, tiles);
        let mut at = 0;
        for (plane, out) in planes.into_iter().zip(outs) {
            let n = count * plane.rows;
            read_out_leased(lease, &cells[at..at + n], &mut out[..n]);
            at += n;
        }
        Ok(())
    }

    /// The weight bytes and multiply-adds of one product over `count` tokens (the profile's).
    fn cost(plane: &HybridPlane, count: usize) -> (u64, u64) {
        (
            (plane.quant.row_bytes(plane.columns) * plane.rows) as u64,
            (plane.rows * plane.columns * count) as u64,
        )
    }

    fn vector(&self, offset: usize, length: usize) -> io::Result<&[f32]> {
        self.program
            .vectors
            .get(offset..offset + length)
            .ok_or_else(|| invalid("a vector lies outside the program's arena"))
    }
}

impl HybridProgram {
    /// **Runs `tokens` at positions `first_position ..` of `seat`** and, with `logits`, writes the
    /// logits row of the last token there. A step starts at position zero (the seat starts over:
    /// its states and windows are cleared) or where the seat stands; a recurrent seat cannot rewind.
    #[cfg(test)]
    pub(crate) fn step(
        &self,
        weights: &[u8],
        seat: &mut HybridSeat,
        tokens: &[u32],
        first_position: usize,
        logits: Option<&mut [f32]>,
    ) -> io::Result<()> {
        self.step_with(
            StepOptions::configured(),
            weights,
            seat,
            tokens,
            first_position,
            logits,
            &mut |_, _, _| {},
        )
    }

    /// [`Self::step`] at `options`, showing `observe` the hidden rows after every layer's mixer and
    /// feed-forward.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_with(
        &self,
        options: StepOptions,
        weights: &[u8],
        seat: &mut HybridSeat,
        tokens: &[u32],
        first_position: usize,
        logits: Option<&mut [f32]>,
        observe: Observer<'_>,
    ) -> io::Result<()> {
        let mut runs = [SeatRun {
            seat,
            tokens,
            first: first_position,
            logits,
            images: None,
        }];
        self.runs_with(options, weights, &mut runs, observe)
    }

    /// **Runs every seat's tokens, the seats side by side**: each run's tokens at its positions of
    /// its own seat, the logits row of its last token where it asks for one. Runs are packed into
    /// passes of at most a seat's chunk of tokens, so the products of a pass stream every weight once
    /// for every seat in it (a batched decode, or prompt chunks of several seats). **Every row is
    /// the bits of the same seat stepped alone**: a pass's products and per-token operations do not
    /// depend on the tokens beside them (the sixteen-lane tree, any tile), and each mixer reads and
    /// writes its own seat's cache, window and state only, its tokens in order.
    ///
    /// Every rule is checked before any seat moves: no tokens, a token outside the vocabulary, a
    /// first position that is neither zero nor where the seat stands, positions past the seat, a
    /// row not one vocabulary wide, a seat not of this program, seats of different windows. A
    /// failure after a pass began leaves every run's seat at position zero (its state no step
    /// can continue from, never a wrong answer) and answers the error.
    pub(crate) fn step_runs(
        &self,
        options: StepOptions,
        weights: &[u8],
        runs: &mut [SeatRun<'_>],
    ) -> io::Result<()> {
        self.runs_with(options, weights, runs, &mut |_, _, _| {})
    }

    /// **Every rule [`Self::step_runs`] holds its runs to, checked without moving a seat**: what a
    /// caller asks first to tell a refusal (nothing moved) from a failure inside a pass.
    ///
    /// Each seat's row is read again first where a spill or a fill changed it (one atomic load a
    /// seat where none did); a seat with a block on the key/value disk tier streams it through its
    /// pool's stream window (ADR-0069 B3 step 3) and is refused by name where its pool has none.
    pub(crate) fn admit_runs(&self, runs: &mut [SeatRun<'_>]) -> io::Result<()> {
        for run in runs.iter_mut() {
            run.seat.kv.refresh()?;
        }
        if runs.iter().any(|run| !run.seat.kv.steps()) {
            return Err(invalid(
                "a seat with blocks on the key/value disk tier and no stream window steps once they are filled back",
            ));
        }
        let Some(capacity) = runs.first().map(|run| run.seat.capacity) else {
            return Err(invalid("a step names at least one seat"));
        };
        runs.iter()
            .try_for_each(|run| self.admit_run(run, capacity))
    }

    fn admit_run(&self, run: &SeatRun<'_>, capacity: usize) -> io::Result<()> {
        let w = &self.widths;
        let seat = &*run.seat;
        if run.tokens.is_empty() {
            return Err(invalid("a step carries at least one token"));
        }
        if let Some(token) = run
            .tokens
            .iter()
            .find(|token| **token as usize >= w.vocabulary)
        {
            return Err(invalid(format!("token {token} is outside the vocabulary")));
        }
        if run.first != 0 && run.first != seat.held {
            return Err(invalid(format!(
                "a step at position {} and the seat stands at {}: a recurrent seat starts at zero \
                 or where it stands",
                run.first, seat.held
            )));
        }
        if run
            .first
            .checked_add(run.tokens.len())
            .is_none_or(|end| end > seat.capacity)
        {
            return Err(invalid("a step past the seat's reserved positions"));
        }
        if let Some(row) = run.logits.as_ref()
            && row.len() != w.vocabulary
        {
            return Err(invalid("a logits row is one vocabulary wide"));
        }
        let attention = self.attention_layers();
        let recurrent = self.layers.len() - attention;
        if seat.kv.pool().layers() != attention
            || seat.states.len() != recurrent
            || seat.windows.len() != recurrent
            || seat.states.iter().any(|s| s.len() != w.state_elements())
            || seat.windows.iter().any(|s| s.len() != w.window_elements())
            || seat.kv.pool().row() != w.kv()
            || seat.kv.pool().capacity() != seat.capacity
        {
            return Err(invalid("the seat is not one of this program"));
        }
        // **a step reaches only what the seat's record maps** (its growth ran before the step): a reach past it is the
        // pool manager's fault, by name, never a shortage
        let reach = run.first + run.tokens.len();
        if reach > seat.kv.mapped() {
            return Err(invalid(format!(
                "the pool manager's fault: a step reaches position {reach} and the seat's record maps {}",
                seat.kv.mapped()
            )));
        }
        if seat.capacity != capacity {
            return Err(invalid(
                "the seats of one call hold windows of different lengths",
            ));
        }
        if let Some(images) = &run.images {
            Self::extended_rope(run)?;
            if images.segments.iter().any(|segment| {
                segment.count == 0
                    || segment
                        .offset
                        .checked_add(segment.count)
                        .is_none_or(|end| end > run.tokens.len())
                    || segment
                        .row
                        .checked_add(segment.count)
                        .and_then(|end| end.checked_mul(w.hidden))
                        .is_none_or(|end| end > images.region.len())
            }) {
                return Err(invalid(
                    "an image segment lies outside its call or its tower seat's rows",
                ));
            }
        }
        Ok(())
    }

    /// **The rope `run`'s seat stands at once the run is admitted**: none for a run from position
    /// zero (the seat starts over), the seat's own otherwise, with the image runs the call opens
    /// appended at or after its first position.
    fn extended_rope(run: &SeatRun<'_>) -> io::Result<Option<SeatRope>> {
        let Some(images) = &run.images else {
            return Ok(None);
        };
        let plain = SeatRope::default();
        let base = if run.first == 0 {
            &plain
        } else {
            &run.seat.rope
        };
        base.extended(images.opened, run.first)
            .map(Some)
            .map_err(|refusal| invalid(refusal.to_string()))
    }

    /// [`Self::runs_unmasked`], every row it wrote with the suppressed words out (ABI 85).
    fn runs_with(
        &self,
        options: StepOptions,
        weights: &[u8],
        runs: &mut [SeatRun<'_>],
        observe: Observer<'_>,
    ) -> io::Result<()> {
        self.runs_unmasked(options, weights, runs, observe)?;
        for run in runs.iter_mut() {
            if let Some(row) = run.logits.as_deref_mut() {
                crate::dense_engine::suppress_words(row, &self.suppressed);
            }
        }
        Ok(())
    }

    fn runs_unmasked(
        &self,
        options: StepOptions,
        weights: &[u8],
        runs: &mut [SeatRun<'_>],
        observe: Observer<'_>,
    ) -> io::Result<()> {
        let w = &self.widths;
        self.admit_runs(runs)?;
        let capacity = runs[0].seat.capacity;
        // every seat's rope with this call's image runs, computed before any seat moves
        let ropes = runs
            .iter()
            .map(Self::extended_rope)
            .collect::<io::Result<Vec<_>>>()?;
        for (run, rope) in runs.iter_mut().zip(ropes) {
            if run.first == 0 {
                let seat = &mut *run.seat;
                for buffer in seat.states.iter_mut().chain(seat.windows.iter_mut()) {
                    buffer.fill(0.0);
                }
                seat.forget_positions();
            }
            if let Some(rope) = rope {
                run.seat.rope = rope;
            }
        }
        let frequencies = half_frequencies(w.rotary_dim, self.rope_base);
        let run = Run {
            program: self,
            weights,
            isa: options.isa,
            frequencies: &frequencies,
            compute: options.compute,
            parts_from: options.parts_from,
            head_band_floats: options.head_band_floats,
        };
        let mut lease =
            WorkerPool::global().lease_spanning(options.participants.clamp(1, PARTICIPANTS));
        let chunk = runs[0].seat.chunk;
        // the passes: each run's tokens in order, cut where a pass is full
        let mut passes: Vec<Vec<Piece>> = Vec::new();
        let mut current = Vec::new();
        let mut room = chunk;
        for (index, seat_run) in runs.iter().enumerate() {
            let length = seat_run.tokens.len();
            let mut start = 0;
            while start < length {
                if room == 0 {
                    passes.push(std::mem::take(&mut current));
                    room = chunk;
                }
                let count = room.min(length - start);
                current.push(Piece {
                    run: index,
                    start,
                    count,
                    decides: start + count == length && seat_run.logits.is_some(),
                });
                start += count;
                room -= count;
            }
        }
        if !current.is_empty() {
            passes.push(current);
        }
        let ends: Vec<usize> = runs.iter().map(|r| r.first + r.tokens.len()).collect();
        let answered = {
            let mut views = Vec::with_capacity(runs.len());
            let mut logits = Vec::with_capacity(runs.len());
            let mut work = None;
            for (index, seat_run) in runs.iter_mut().enumerate() {
                let HybridSeat {
                    kv,
                    states,
                    windows,
                    rows,
                    cells,
                    scores,
                    rope,
                    ..
                } = &mut *seat_run.seat;
                views.push(SeatView {
                    kv,
                    states,
                    windows,
                    tokens: seat_run.tokens,
                    first: seat_run.first,
                    runs: rope.runs(),
                    images: seat_run.images,
                });
                logits.push(seat_run.logits.take());
                if index == 0 {
                    work = Some(Work {
                        rows,
                        cells,
                        scores,
                        tiles: Vec::new(),
                        chunk,
                        capacity,
                    });
                }
            }
            let Some(mut work) = work else {
                return Err(invalid("a step names at least one seat"));
            };
            passes.iter().try_for_each(|pieces| {
                run.pass(
                    &mut lease,
                    &mut work,
                    &mut views,
                    pieces,
                    &mut logits,
                    observe,
                )
            })
        };
        for (seat_run, end) in runs.iter_mut().zip(ends) {
            if answered.is_ok() {
                seat_run.seat.held = end;
                if let Some(images) = &seat_run.images {
                    seat_run.seat.images = images.after;
                }
            } else {
                seat_run.seat.forget_positions();
            }
        }
        answered
    }
}

/// **One seat's share of a step**: the seat, the tokens it runs from `first`, and where the
/// logits row of its last token goes, if anywhere.
pub(crate) struct SeatRun<'a> {
    pub seat: &'a mut HybridSeat,
    pub tokens: &'a [u32],
    pub first: usize,
    pub logits: Option<&'a mut [f32]>,
    /// The image rows the run substitutes, where its model has a tower attached (ABI 38).
    pub images: Option<RunImages<'a>>,
}

/// **The image side of one run** (TF-P02-104 slice 4, ADR-0065 §4): the image runs whose first pad
/// is in it, the stretches of its pads and the tower seat's rows they take, and the seat's image
/// cursor after it. A pad's embedding row is replaced by its region row, copied as it stands
/// (`f32`, the tower's row type), so a row is the same bits however the prompt was cut.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RunImages<'a> {
    pub opened: &'a [ImageRun],
    pub segments: &'a [RowSegment],
    /// The paired tower seat's rows, `rows × hidden` in window order.
    pub region: &'a [f32],
    pub after: ImageCursor,
}

impl RunImages<'_> {
    /// The region row the run's token `index` takes, or `None` for a token that embeds as itself.
    fn row(&self, index: usize, width: usize) -> Option<&[f32]> {
        self.segments
            .iter()
            .find(|segment| index >= segment.offset && index < segment.offset + segment.count)
            .and_then(|segment| {
                let row = segment.row + index - segment.offset;
                self.region.get(row * width..(row + 1) * width)
            })
    }
}

/// A run's consecutive tokens in one pass: `count` tokens from `start` of run `run`, and whether
/// the pass answers the run's row (its last token's).
#[derive(Clone, Copy, Debug)]
struct Piece {
    run: usize,
    start: usize,
    count: usize,
    decides: bool,
}

/// The persistent state of one run's seat a pass reads and writes, and the run's tokens.
struct SeatView<'a> {
    /// The seat's record of its key/value pool: its blocks of every attention layer's arenas.
    kv: &'a KvRecord,
    states: &'a mut Vec<Vec<f32>>,
    windows: &'a mut Vec<Vec<f32>>,
    tokens: &'a [u32],
    first: usize,
    /// The seat's image runs, this call's included: what places each row's rotary ids.
    runs: &'a [ImageRun],
    images: Option<RunImages<'a>>,
}

/// The working buffers a pass uses: the first run's seat's.
struct Work<'a> {
    rows: &'a mut Vec<f32>,
    cells: &'a mut Vec<AtomicU32>,
    scores: &'a mut Vec<f32>,
    /// The products' participant tiles, allocated by the step's first product that needs them
    /// (the seat's reserved worker peak) and kept for its other products.
    tiles: Vec<f32>,
    chunk: usize,
    capacity: usize,
}

impl Run<'_> {
    /// **The attention of a pass's tokens over their caches' views** (each token its cache in `caches` by `owner`, its
    /// position, its query, gate and output cells): a decode-wide pass by blocks of positions and of dimensions; any other
    /// by a task a row head, but for a seat's run of at least [`crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS`] rows
    /// whose context's keys reach the step's `parts_from`
    /// ([`crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES`]), which share one pass over that context, a part at a time
    /// ([`crate::kv_stream::attend_parts`] over [`crate::kv_stream::InPlaceParts`], groups of
    /// [`crate::kv_tier::CPU_PART_ROWS`] rows). The road is chosen by the rows' own context; every value is the bits of
    /// [`Attend`] over the row's context on each.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn attend_tokens(
        &self,
        lease: &mut Lease<'_>,
        caches: &[(KvView<'_>, KvView<'_>)],
        owner: &[usize],
        position: &[usize],
        query_view: &[f32],
        cells: &[AtomicU32],
        scores: &mut [f32],
        capacity: usize,
    ) -> io::Result<()> {
        let w = &self.program.widths;
        let (width, query_rows, attended) = (w.head_dim, w.query_rows(), w.attended());
        let count = owner.len();
        let group = w.query_heads / w.kv_heads;
        let scale = 1.0 / (width as f32).sqrt();
        let narrow = count * w.query_heads < lease.participants()
            && width.is_multiple_of(VALUE_BLOCK)
            && count * w.query_heads * capacity <= scores.len();
        if narrow {
            // a decode step: the scores by blocks of positions and the values by
            // blocks of dimensions, each task over a key-value head's query heads
            let per_row = capacity.div_ceil(SCORE_BLOCK);
            let rows = count * w.query_heads;
            {
                let mut parts: Vec<Mutex<&mut [f32]>> = Vec::new();
                for row in scores[..rows * capacity].chunks_mut(capacity) {
                    parts.extend(row.chunks_mut(SCORE_BLOCK).map(Mutex::new));
                }
                let tasks = count * w.kv_heads * per_row;
                lease.run(tasks, &|task| {
                    let (token, rest) =
                        (task / (w.kv_heads * per_row), task % (w.kv_heads * per_row));
                    let (kv_head, block) = (rest / per_row, rest % per_row);
                    let context = position[token] + 1;
                    let first = block * SCORE_BLOCK;
                    if first >= context {
                        return;
                    }
                    let length = SCORE_BLOCK.min(context - first);
                    let heads = kv_head * group..(kv_head + 1) * group;
                    let mut guards = Vec::with_capacity(group);
                    for head in heads.clone() {
                        match parts[(token * w.query_heads + head) * per_row + block].lock() {
                            Ok(guard) => guards.push(guard),
                            Err(_) => return,
                        }
                    }
                    let queries: Vec<&[f32]> = heads
                        .map(|head| {
                            let base = token * query_rows + head * 2 * width;
                            &query_view[base..base + width]
                        })
                        .collect();
                    let mut outs: Vec<&mut [f32]> = guards
                        .iter_mut()
                        .map(|guard| &mut guard[..length])
                        .collect();
                    self.isa.dispatch(AttendScores {
                        queries: &queries,
                        keys: caches[owner[token]].0,
                        offset: kv_head * width,
                        first,
                        scale,
                        outs: &mut outs,
                    });
                });
            }
            let scores = &scores[..rows * capacity];
            let blocks = width / VALUE_BLOCK;
            lease.run(count * w.kv_heads * blocks, &|task| {
                let (token, rest) = (task / (w.kv_heads * blocks), task % (w.kv_heads * blocks));
                let (kv_head, block) = (rest / blocks, rest % blocks);
                let context = position[token] + 1;
                let dims = block * VALUE_BLOCK;
                let heads = kv_head * group..(kv_head + 1) * group;
                let rows: Vec<&[f32]> = heads
                    .clone()
                    .map(|head| {
                        let at = (token * w.query_heads + head) * capacity;
                        &scores[at..at + context]
                    })
                    .collect();
                let gates: Vec<&[f32]> = heads
                    .clone()
                    .map(|head| {
                        let at = token * query_rows + head * 2 * width + width + dims;
                        &query_view[at..at + VALUE_BLOCK]
                    })
                    .collect();
                let outs: Vec<&[AtomicU32]> = heads
                    .map(|head| {
                        let at = token * attended + head * width + dims;
                        &cells[at..at + VALUE_BLOCK]
                    })
                    .collect();
                self.isa.dispatch(AttendValues {
                    scores: &rows,
                    gates: &gates,
                    values: caches[owner[token]].1,
                    offset: kv_head * width + dims,
                    outs: &outs,
                });
            });
        } else {
            // a seat's consecutive rows are one run: read in parts where it is long enough to share a pass and its
            // longest context's keys reach the threshold, a task a row head otherwise
            let heads = w.query_heads;
            let row_bytes = w.kv() * 2;
            let mut wide: Vec<usize> = Vec::with_capacity(count);
            let mut start = 0;
            while start < count {
                let seat = owner[start];
                let mut end = start + 1;
                while end < count && owner[end] == seat {
                    end += 1;
                }
                let longest = position[start..end].iter().max().map_or(0, |last| last + 1);
                if end - start < crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS
                    || longest.saturating_mul(row_bytes) < self.parts_from
                {
                    wide.extend(start..end);
                    start = end;
                    continue;
                }
                let mut held = self
                    .program
                    .parts
                    .lock()
                    .map_err(|_| invalid("the parts scratch is poisoned"))?;
                for first in (start..end).step_by(crate::kv_tier::CPU_PART_ROWS as usize) {
                    let last = (first + crate::kv_tier::CPU_PART_ROWS as usize).min(end);
                    let tasks: Vec<crate::kv_stream::PartTask<'_>> = (first..last)
                        .flat_map(|token| (0..heads).map(move |head| (token, head)))
                        .map(|(token, head)| {
                            let base = token * query_rows + head * 2 * width;
                            crate::kv_stream::PartTask {
                                query: &query_view[base..base + width],
                                gate: Some(&query_view[base + width..base + 2 * width]),
                                offset: (head / group) * width,
                                context: position[token] + 1,
                            }
                        })
                        .collect();
                    let context = position[first..last].iter().max().map_or(0, |at| at + 1);
                    crate::kv_stream::attend_parts(
                        &crate::kv_stream::InPlaceParts {
                            keys: caches[seat].0,
                            values: caches[seat].1,
                            positions: crate::hybrid_engine::IN_PLACE_PART_POSITIONS,
                            context,
                        },
                        self.isa,
                        scale,
                        context,
                        &tasks,
                        &mut held,
                        &mut |count, task| lease.run(count, task),
                        &mut |task, values| {
                            let (token, head) = (first + task / heads, task % heads);
                            let out = token * attended + head * width;
                            for (cell, value) in cells[out..out + width].iter().zip(values) {
                                cell.store(value.to_bits(), Ordering::Relaxed);
                            }
                        },
                    )?;
                }
                start = end;
            }
            if wide.is_empty() {
                return Ok(());
            }
            let wide = &wide[..];
            let mut parts = scores.chunks_mut(capacity + width);
            let mut scratch: [&mut [f32]; PARTICIPANTS] =
                std::array::from_fn(|_| parts.next().unwrap_or_default());
            lease
                .run_with_scratch(
                    wide.len() * w.query_heads,
                    &mut scratch,
                    &|task, scratch: &mut &mut [f32]| {
                        // the last tokens first: they attend the longest contexts, so the
                        // participants finish together
                        let task = wide.len() * w.query_heads - 1 - task;
                        let (token, head) = (wide[task / w.query_heads], task % w.query_heads);
                        let (own_scores, accumulator) = scratch.split_at_mut(capacity);
                        let accumulator = &mut accumulator[..width];
                        let base = token * query_rows + head * 2 * width;
                        let (layer_keys, layer_values) = caches[owner[token]];
                        self.isa.dispatch(Attend {
                            query: &query_view[base..base + width],
                            gate: Some(&query_view[base + width..base + 2 * width]),
                            keys: layer_keys,
                            values: layer_values,
                            offset: (head / group) * width,
                            context: position[token] + 1,
                            scale,
                            infinite_score_is_nan: false,
                            weights_in_half: false,
                            scores: own_scores,
                            accumulator: &mut *accumulator,
                        });
                        let out = token * attended + head * width;
                        for (cell, value) in cells[out..out + width].iter().zip(accumulator.iter())
                        {
                            cell.store(value.to_bits(), Ordering::Relaxed);
                        }
                    },
                )
                .map_err(|_| invalid("the seat holds no attention scores"))?;
        }
        Ok(())
    }

    /// **[`Self::attend_tokens`] of a pass whose seats stream blocks from the disk tier** (ADR-0069 B3 step 3): the
    /// shared plan's rounds in order, each round's tier blocks of attention layer `layer` staged into the stream window
    /// and its tokens attended over runs that read a card block in place and a tier block in the window; a seat past
    /// the window attended part by part ([`crate::kv_stream::attend_parts`]). Every row is the bits of the same row read
    /// in place.
    #[allow(clippy::too_many_arguments)]
    fn attend_streamed(
        &self,
        lease: &mut Lease<'_>,
        stream: &PassStream,
        records: &[&KvRecord],
        rows: &[(usize, usize)],
        layer: usize,
        query_view: &[f32],
        cells: &[AtomicU32],
        scores: &mut [f32],
        capacity: usize,
    ) -> io::Result<()> {
        let w = &self.program.widths;
        let (width, query_rows, attended, kv) = (w.head_dim, w.query_rows(), w.attended(), w.kv());
        let reading = Reading::of(records.iter().copied())?;
        for group in stream.groups() {
            match group {
                Group::Whole(at) => {
                    let round = stream.round(*at)?;
                    stream.stage(round, layer, &[Side::Keys, Side::Values])?;
                    let window = stream.pool().window_read();
                    let members = stream.records_of(round);
                    let blocks = members
                        .iter()
                        .map(|&member| {
                            let runs = |side| {
                                stream.runs(
                                    &reading, &window, round, records, member, rows, layer, side,
                                )
                            };
                            Ok((runs(Side::Keys)?, runs(Side::Values)?))
                        })
                        .collect::<io::Result<Vec<_>>>()?;
                    let caches: Vec<(KvView<'_>, KvView<'_>)> = blocks
                        .iter()
                        .map(|(keys, values)| {
                            (
                                KvView {
                                    runs: keys,
                                    row: kv,
                                },
                                KvView {
                                    runs: values,
                                    row: kv,
                                },
                            )
                        })
                        .collect();
                    let (first, end) = (round.rows.0 as usize, round.rows.1 as usize);
                    let own = rows
                        .get(first..end)
                        .ok_or_else(|| invalid("a round past the pass's tokens"))?;
                    let owner = own
                        .iter()
                        .map(|(record, _)| {
                            members
                                .iter()
                                .position(|member| member == record)
                                .ok_or_else(|| invalid("a round's token of a seat not in it"))
                        })
                        .collect::<io::Result<Vec<_>>>()?;
                    let position: Vec<usize> = own.iter().map(|(_, position)| *position).collect();
                    self.attend_tokens(
                        lease,
                        &caches,
                        &owner,
                        &position,
                        &query_view[first * query_rows..],
                        &cells[first * attended..],
                        scores,
                        capacity,
                    )?;
                }
                Group::Parts(parts) => {
                    let round = stream.round(parts.start)?;
                    let (first, end) = (round.rows.0 as usize, round.rows.1 as usize);
                    let record = rows
                        .get(first)
                        .map(|(record, _)| *record)
                        .ok_or_else(|| invalid("a round past the pass's tokens"))?;
                    let (heads, group) = (w.query_heads, w.query_heads / w.kv_heads);
                    let tasks: Vec<PartTask<'_>> = (first..end)
                        .flat_map(|token| (0..heads).map(move |head| (token, head)))
                        .map(|(token, head)| {
                            let base = token * query_rows + head * 2 * width;
                            PartTask {
                                query: &query_view[base..base + width],
                                gate: Some(&query_view[base + width..base + 2 * width]),
                                offset: (head / group) * width,
                                context: rows[token].1 + 1,
                            }
                        })
                        .collect();
                    crate::kv_stream::attend_parts(
                        &crate::kv_stream::WindowParts {
                            from: &PartSource {
                                stream,
                                reading: &reading,
                                records,
                                record,
                                rows,
                                layer,
                            },
                            parts: parts.clone(),
                            row: kv,
                        },
                        self.isa,
                        1.0 / (width as f32).sqrt(),
                        capacity,
                        &tasks,
                        &mut *self
                            .program
                            .parts
                            .lock()
                            .map_err(|_| invalid("the parts scratch is poisoned"))?,
                        &mut |count, task| lease.run(count, task),
                        &mut |task, values| {
                            let (token, head) = (first + task / heads, task % heads);
                            let out = token * attended + head * width;
                            for (cell, value) in cells[out..out + width].iter().zip(values) {
                                cell.store(value.to_bits(), Ordering::Relaxed);
                            }
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn pass(
        &self,
        lease: &mut Lease<'_>,
        work: &mut Work<'_>,
        seats: &mut [SeatView<'_>],
        pieces: &[Piece],
        logits: &mut [Option<&mut [f32]>],
        observe: Observer<'_>,
    ) -> io::Result<()> {
        let program = self.program;
        let w = &program.widths;
        let count: usize = pieces.iter().map(|piece| piece.count).sum();
        let hidden = w.hidden;
        let epsilon = program.epsilon;
        let capacity = work.capacity;
        // each token's piece, its absolute position, and each piece's first token in the pass
        let mut owner = Vec::with_capacity(count);
        let mut position = Vec::with_capacity(count);
        let mut offsets = Vec::with_capacity(pieces.len());
        for (index, piece) in pieces.iter().enumerate() {
            offsets.push(owner.len());
            let first = seats[piece.run].first + piece.start;
            for local in 0..piece.count {
                owner.push(index);
                position.push(first + local);
            }
        }
        // a pass whose seats stream blocks from the disk tier plans them once (ADR-0069 B3 step 3); a card-only pass
        // builds nothing
        // (a pass of seats all on the card builds nothing for the stream: today's road)
        let stream = if pieces.iter().any(|piece| seats[piece.run].kv.on_tier()) {
            let records: Vec<&KvRecord> = pieces.iter().map(|piece| seats[piece.run].kv).collect();
            let rows: Vec<(usize, usize)> = owner
                .iter()
                .copied()
                .zip(position.iter().copied())
                .collect();
            PassStream::of(&records, &rows)?.map(|stream| (stream, rows))
        } else {
            None
        };
        let r = split_rows(work.rows, work.chunk, w);
        let cells = &work.cells[..];
        let scores = &mut work.scores[..];

        let mut stages = PassClock::asked();
        let embedding = program.embedding.bytes(self.weights)?;
        timed!(stages, Embedding, {
            // each token's embedding row, or the tower row its pad takes (ADR-0065 §4)
            let indices = pieces
                .iter()
                .flat_map(|piece| (piece.start..piece.start + piece.count).map(|i| (piece.run, i)));
            for (row, (run, index)) in r.x.chunks_exact_mut(hidden).zip(indices) {
                let view = &seats[run];
                match view
                    .images
                    .as_ref()
                    .and_then(|images| images.row(index, hidden))
                {
                    Some(image) => row.copy_from_slice(image),
                    None => crate::dense_kernels::dequantize_plane_row(
                        program.embedding.quant,
                        program.embedding.layout,
                        embedding,
                        view.tokens[index] as usize,
                        hidden,
                        row,
                    ),
                }
            }
        });
        let rotary = w.rotary_dim;
        timed!(stages, Norms, {
            for (token, (piece, at)) in owner.iter().zip(&position).enumerate() {
                row_angles(
                    self.frequencies,
                    seats[pieces[*piece].run].runs,
                    *at,
                    &mut r.angles[token * rotary..(token + 1) * rotary],
                );
            }
        });

        let (mut attention_index, mut recurrent_index) = (0, 0);
        // whether `normed` already holds this layer's input norm (the last layer's residual pass
        // computes it)
        let mut normed_ready = false;
        for (ordinal, layer) in program.layers.iter().enumerate() {
            if !normed_ready {
                let attn_norm = self.vector(layer.attn_norm, hidden)?;
                timed!(
                    stages,
                    Norms,
                    norm_rows(lease, r.x, attn_norm, epsilon, r.normed, count, hidden)
                );
            }
            match layer.mixer {
                Mixer::Attention {
                    query,
                    key,
                    value,
                    output,
                    query_norm,
                    key_norm,
                } => {
                    let width = w.head_dim;
                    let query_rows = w.query_rows();
                    let kv = w.kv();
                    let attended = w.attended();
                    timed!(
                        stages,
                        AttentionProducts,
                        Self::cost(&query, count).0
                            + Self::cost(&key, count).0
                            + Self::cost(&value, count).0,
                        Self::cost(&query, count).1
                            + Self::cost(&key, count).1
                            + Self::cost(&value, count).1,
                        self.project_together(
                            lease,
                            &mut work.tiles,
                            [&query, &key, &value],
                            r.normed,
                            count,
                            cells,
                            [&mut *r.query, &mut *r.key, &mut *r.value],
                        )?
                    );
                    let query_norm = self.vector(query_norm, width)?;
                    let key_norm = self.vector(key_norm, width)?;
                    let norms_started = PassClock::start(&stages);
                    {
                        let angles = &r.angles[..];
                        let parts: Vec<(&mut [f32], &mut [f32])> = r.query[..count * query_rows]
                            .chunks_mut(ROWS_TASK * query_rows)
                            .zip(r.key[..count * kv].chunks_mut(ROWS_TASK * kv))
                            .collect();
                        each_part(
                            lease,
                            count >= ROWS_PARALLEL,
                            parts,
                            &|index, (query, key)| {
                                for (local, (row, keys)) in query
                                    .chunks_exact_mut(query_rows)
                                    .zip(key.chunks_exact_mut(kv))
                                    .enumerate()
                                {
                                    let token = index * ROWS_TASK + local;
                                    let angles = &angles[token * rotary..(token + 1) * rotary];
                                    for head in row.chunks_exact_mut(2 * width) {
                                        let query_head = &mut head[..width];
                                        rms_in_place(query_head, query_norm, epsilon);
                                        rotate_halves(query_head, angles);
                                    }
                                    for head in keys.chunks_exact_mut(width) {
                                        rms_in_place(head, key_norm, epsilon);
                                        rotate_halves(head, angles);
                                    }
                                }
                            },
                        );
                    }
                    PassClock::stop(&mut stages, profile::Phase::Norms, norms_started);
                    let attention_started = PassClock::start(&stages);
                    {
                        // each piece's keys and values into its seat's blocks as half precision,
                        // parallel over tokens for a prompt (a part a run of positions inside one
                        // block: every position's row is converted alone, so the cut changes no bit)
                        let mut written: Vec<std::ops::Range<usize>> = vec![0..0; seats.len()];
                        for (piece, offset) in pieces.iter().zip(&offsets) {
                            let first = position[*offset];
                            written[piece.run] = first..first + piece.count;
                        }
                        let writes: Vec<(&KvRecord, std::ops::Range<usize>)> = seats
                            .iter()
                            .zip(written)
                            .map(|(seat, positions)| (seat.kv, positions))
                            .collect();
                        let mut writing = Writing::of(&writes)?;
                        let mut by_run: Vec<Option<_>> = writing
                            .blocks_mut(&writes, attention_index)?
                            .into_iter()
                            .map(Some)
                            .collect();
                        let mut parts: Vec<(usize, &mut [u16], &mut [u16])> = Vec::new();
                        for (piece, offset) in pieces.iter().zip(&offsets) {
                            let blocks = by_run
                                .get_mut(piece.run)
                                .and_then(Option::take)
                                .ok_or_else(|| invalid("a seat is named twice in one pass"))?;
                            let (first, end) = (position[*offset], position[*offset] + piece.count);
                            for (index, (keys, values)) in
                                blocks.keys.into_iter().zip(blocks.values).enumerate()
                            {
                                let edge = (blocks.first + index) * CPU_CACHE_BLOCK_POSITIONS;
                                let from = first.max(edge);
                                let to = end.min(edge + CPU_CACHE_BLOCK_POSITIONS);
                                if from >= to {
                                    continue;
                                }
                                let rows = (from - edge) * kv..(to - edge) * kv;
                                let (keys, values) = (&mut keys[rows.clone()], &mut values[rows]);
                                for (index, (keys, values)) in keys
                                    .chunks_mut(ROWS_TASK * kv)
                                    .zip(values.chunks_mut(ROWS_TASK * kv))
                                    .enumerate()
                                {
                                    parts.push((
                                        offset + (from - first) + index * ROWS_TASK,
                                        keys,
                                        values,
                                    ));
                                }
                            }
                        }
                        let (key_rows, value_rows) = (&r.key[..], &r.value[..]);
                        each_part(
                            lease,
                            count >= ROWS_PARALLEL,
                            parts,
                            &|_, (token, keys, values)| {
                                let at = *token * kv;
                                for (to, from) in keys.iter_mut().zip(&key_rows[at..]) {
                                    *to = f16_bits(*from);
                                }
                                for (to, from) in values.iter_mut().zip(&value_rows[at..]) {
                                    *to = f16_bits(*from);
                                }
                            },
                        );
                    }
                    // each piece's cache of this layer, read only from here, through its blocks; a pass whose seats
                    // stream blocks from the disk tier walks the shared plan's rounds (ADR-0069 B3 step 3)
                    match &stream {
                        None => {
                            let reading = Reading::of(seats.iter().map(|seat| seat.kv))?;
                            let blocks = pieces
                                .iter()
                                .map(|piece| {
                                    let record = seats[piece.run].kv;
                                    Ok((
                                        reading.runs(record, attention_index, Side::Keys)?,
                                        reading.runs(record, attention_index, Side::Values)?,
                                    ))
                                })
                                .collect::<io::Result<Vec<_>>>()?;
                            let caches: Vec<(KvView<'_>, KvView<'_>)> = blocks
                                .iter()
                                .map(|(keys, values)| {
                                    (
                                        KvView {
                                            runs: keys,
                                            row: kv,
                                        },
                                        KvView {
                                            runs: values,
                                            row: kv,
                                        },
                                    )
                                })
                                .collect();
                            self.attend_tokens(
                                lease,
                                &caches,
                                &owner,
                                &position,
                                &r.query[..],
                                cells,
                                scores,
                                capacity,
                            )?;
                        }
                        Some((stream, rows)) => {
                            let records: Vec<&KvRecord> =
                                pieces.iter().map(|piece| seats[piece.run].kv).collect();
                            self.attend_streamed(
                                lease,
                                stream,
                                &records,
                                rows,
                                attention_index,
                                &r.query[..],
                                cells,
                                scores,
                                capacity,
                            )?;
                        }
                    }
                    read_out_leased(
                        lease,
                        &cells[..count * attended],
                        &mut r.attended[..count * attended],
                    );
                    PassClock::stop(&mut stages, profile::Phase::Attention, attention_started);
                    timed!(
                        stages,
                        AttentionOutput,
                        Self::cost(&output, count).0,
                        Self::cost(&output, count).1,
                        self.project(
                            lease,
                            &mut work.tiles,
                            &output,
                            r.attended,
                            count,
                            cells,
                            r.projected,
                        )?
                    );
                    attention_index += 1;
                }
                Mixer::Recurrence {
                    qkv,
                    gate,
                    alpha,
                    beta,
                    output,
                    ssm_norm,
                    conv,
                    ssm_a,
                    dt_bias,
                } => {
                    let channels = w.channels();
                    let kernel = w.conv_kernel;
                    let width = w.state;
                    timed!(
                        stages,
                        RecurrentProducts,
                        [&qkv, &gate, &alpha, &beta]
                            .iter()
                            .map(|plane| Self::cost(plane, count).0)
                            .sum(),
                        [&qkv, &gate, &alpha, &beta]
                            .iter()
                            .map(|plane| Self::cost(plane, count).1)
                            .sum(),
                        self.project_together(
                            lease,
                            &mut work.tiles,
                            [&qkv, &gate, &alpha, &beta],
                            r.normed,
                            count,
                            cells,
                            [&mut *r.mixed, &mut *r.z, &mut *r.alpha, &mut *r.beta],
                        )?
                    );
                    let convolution_started = PassClock::start(&stages);
                    let taps = self.vector(conv, channels * kernel)?;
                    // a band that is one head normalises its query and key heads itself
                    let fused_l2 = width == CONV_BAND;
                    {
                        // the causal convolution and `silu`, per channel in token order: a band of
                        // channels a task, each piece over its own seat's window
                        let histories: Vec<&[f32]> = pieces
                            .iter()
                            .map(|piece| &seats[piece.run].windows[recurrent_index][..])
                            .collect();
                        let (mixed, isa, offsets) = (&r.mixed[..], self.isa, &offsets[..]);
                        let bands = channels.div_ceil(CONV_BAND);
                        let key_end = 2 * w.key_heads * width;
                        lease.run(pieces.len() * bands, &|task| {
                            let (index, band) = (task / bands, task % bands);
                            let (piece, offset) = (&pieces[index], offsets[index]);
                            let start = band * CONV_BAND;
                            isa.dispatch(ConvBand {
                                start,
                                end: channels.min(start + CONV_BAND),
                                channels,
                                kernel,
                                count: piece.count,
                                taps,
                                history: histories[index],
                                mixed: &mixed[offset * channels..(offset + piece.count) * channels],
                                cells: &cells[offset * channels..],
                                l2: (fused_l2 && start < key_end).then_some(epsilon),
                            });
                        });
                    }
                    read_out_leased(
                        lease,
                        &cells[..count * channels],
                        &mut r.convolved[..count * channels],
                    );
                    // each window keeps the last `kernel − 1` rows of its seat before the next step
                    let held = kernel - 1;
                    for (piece, offset) in pieces.iter().zip(&offsets) {
                        let window = &mut seats[piece.run].windows[recurrent_index];
                        let mixed = &r.mixed[offset * channels..(offset + piece.count) * channels];
                        for row in 0..held {
                            let source = row + piece.count;
                            if source < held {
                                window.copy_within(
                                    source * channels..(source + 1) * channels,
                                    row * channels,
                                );
                            } else {
                                let from = source - held;
                                window[row * channels..(row + 1) * channels].copy_from_slice(
                                    &mixed[from * channels..(from + 1) * channels],
                                );
                            }
                        }
                    }
                    PassClock::stop(
                        &mut stages,
                        profile::Phase::Convolution,
                        convolution_started,
                    );
                    let delta_started = PassClock::start(&stages);
                    let key_span = w.key_heads * width;
                    if !fused_l2 {
                        for token in 0..count {
                            let row = &mut r.convolved[token * channels..(token + 1) * channels];
                            for head in 0..w.key_heads {
                                l2_in_place(&mut row[head * width..(head + 1) * width], epsilon);
                                let base = key_span + head * width;
                                l2_in_place(&mut row[base..base + width], epsilon);
                            }
                        }
                    }
                    let norm = self.vector(ssm_norm, width)?;
                    let a = self.vector(ssm_a, w.value_heads)?;
                    let bias = self.vector(dt_bias, w.value_heads)?;
                    // every piece's seat's heads, each its own lock: a task is one head of one seat
                    let mut by_seat: Vec<Option<Vec<Mutex<&mut [f32]>>>> = seats
                        .iter_mut()
                        .map(|seat| {
                            Some(
                                seat.states[recurrent_index]
                                    .chunks_exact_mut(width * width)
                                    .map(Mutex::new)
                                    .collect(),
                            )
                        })
                        .collect();
                    let heads: Vec<Vec<Mutex<&mut [f32]>>> = pieces
                        .iter()
                        .map(|piece| by_seat.get_mut(piece.run).and_then(Option::take))
                        .collect::<Option<_>>()
                        .ok_or_else(|| invalid("a seat is named twice in one pass"))?;
                    drop(by_seat);
                    let (convolved, z, alphas, betas) =
                        (&r.convolved[..], &r.z[..], &r.alpha[..], &r.beta[..]);
                    let (isa, offsets, inner) = (self.isa, &offsets[..], w.inner());
                    let value_heads = w.value_heads;
                    let split = pieces.iter().all(|piece| piece.count >= DELTA_SPLIT_TOKENS)
                        && width <= 256;
                    if split {
                        // a prompt: each head cut into bands of columns, each band stepping
                        // through the piece's tokens on a copy of its columns
                        let bands = width.div_ceil(DELTA_COLUMNS);
                        let per_piece = value_heads * bands;
                        lease.run(pieces.len() * per_piece, &|task| {
                            let (index, rest) = (task / per_piece, task % per_piece);
                            let (head, band) = (rest / bands, rest % bands);
                            let (piece, offset) = (&pieces[index], offsets[index]);
                            let start = band * DELTA_COLUMNS;
                            let columns = DELTA_COLUMNS.min(width - start);
                            let mut local = vec![0.0_f32; width * columns];
                            {
                                let Ok(state) = heads[index][head].lock() else {
                                    return;
                                };
                                for (to, from) in local
                                    .chunks_exact_mut(columns)
                                    .zip(state.chunks_exact(width))
                                {
                                    to.copy_from_slice(&from[start..start + columns]);
                                }
                            }
                            let n = piece.count;
                            isa.dispatch(DeltaBand {
                                widths: w,
                                head,
                                start,
                                count: n,
                                convolved: &convolved[offset * channels..(offset + n) * channels],
                                alpha: &alphas[offset * value_heads..(offset + n) * value_heads],
                                beta: &betas[offset * value_heads..(offset + n) * value_heads],
                                a: a[head],
                                dt_bias: bias[head],
                                out: &cells[offset * inner..],
                                state: &mut local,
                            });
                            let Ok(mut state) = heads[index][head].lock() else {
                                return;
                            };
                            for (from, to) in local
                                .chunks_exact(columns)
                                .zip(state.chunks_exact_mut(width))
                            {
                                to[start..start + columns].copy_from_slice(from);
                            }
                        });
                        drop(heads);
                        read_out_leased(
                            lease,
                            &cells[..count * inner],
                            &mut r.gated[..count * inner],
                        );
                        let span = ROWS_TASK * inner;
                        let parts: Vec<&mut [f32]> =
                            r.gated[..count * inner].chunks_mut(span).collect();
                        each_part(lease, count >= ROWS_PARALLEL, parts, &|index, rows| {
                            let start = index * span;
                            isa.dispatch(GateRows {
                                z: &z[start..start + rows.len()],
                                rows,
                                width,
                                norm,
                                epsilon,
                            });
                        });
                    } else {
                        lease.run(pieces.len() * value_heads, &|task| {
                            let (index, head) = (task / value_heads, task % value_heads);
                            let (piece, offset) = (&pieces[index], offsets[index]);
                            let Ok(mut state) = heads[index][head].lock() else {
                                return;
                            };
                            let n = piece.count;
                            isa.dispatch(Delta {
                                head: DeltaHead {
                                    widths: w,
                                    head,
                                    count: n,
                                    convolved: &convolved
                                        [offset * channels..(offset + n) * channels],
                                    z: &z[offset * inner..(offset + n) * inner],
                                    alpha: &alphas
                                        [offset * value_heads..(offset + n) * value_heads],
                                    beta: &betas[offset * value_heads..(offset + n) * value_heads],
                                    a: a[head],
                                    dt_bias: bias[head],
                                    norm,
                                    epsilon,
                                    out: &cells[offset * inner..],
                                },
                                state: &mut state[..],
                            });
                        });
                        drop(heads);
                        read_out(&cells[..count * inner], &mut r.gated[..count * inner]);
                    }
                    PassClock::stop(&mut stages, profile::Phase::DeltaRule, delta_started);
                    timed!(
                        stages,
                        RecurrentOutput,
                        Self::cost(&output, count).0,
                        Self::cost(&output, count).1,
                        self.project(
                            lease,
                            &mut work.tiles,
                            &output,
                            r.gated,
                            count,
                            cells,
                            r.projected,
                        )?
                    );
                    recurrent_index += 1;
                }
            }
            let post_norm = self.vector(layer.post_norm, hidden)?;
            timed!(
                stages,
                Residual,
                residual_and_norm(
                    lease,
                    r.x,
                    r.projected,
                    Some(post_norm),
                    epsilon,
                    r.normed,
                    count,
                    hidden,
                )
            );
            observe(ordinal, LayerPoint::Mixer, &r.x[..count * hidden]);
            let ff = w.feed_forward;
            timed!(
                stages,
                FeedForwardGateUp,
                Self::cost(&layer.ffn_gate, count).0 + Self::cost(&layer.ffn_up, count).0,
                Self::cost(&layer.ffn_gate, count).1 + Self::cost(&layer.ffn_up, count).1,
                self.project_together(
                    lease,
                    &mut work.tiles,
                    [&layer.ffn_gate, &layer.ffn_up],
                    r.normed,
                    count,
                    cells,
                    [&mut *r.gate, &mut *r.up],
                )?
            );
            timed!(stages, FeedForwardActivation, {
                let (gate, up, isa, n) = (&r.gate[..], &r.up[..], self.isa, count * ff);
                let parts: Vec<&mut [f32]> = r.activated[..n].chunks_mut(MAP_BAND).collect();
                let parallel = parts.len() > 1;
                each_part(lease, parallel, parts, &|band, out| {
                    let start = band * MAP_BAND;
                    let end = start + out.len();
                    isa.dispatch(GatedSilu {
                        gate: &gate[start..end],
                        up: &up[start..end],
                        out,
                    });
                });
            });
            timed!(
                stages,
                FeedForwardDown,
                Self::cost(&layer.ffn_down, count).0,
                Self::cost(&layer.ffn_down, count).1,
                self.project(
                    lease,
                    &mut work.tiles,
                    &layer.ffn_down,
                    r.activated,
                    count,
                    cells,
                    r.projected,
                )?
            );
            // the residual, and the next layer's input norm of the same rows
            let next_norm = match program.layers.get(ordinal + 1) {
                Some(next) => Some(self.vector(next.attn_norm, hidden)?),
                None => None,
            };
            timed!(
                stages,
                Residual,
                residual_and_norm(
                    lease,
                    r.x,
                    r.projected,
                    next_norm,
                    epsilon,
                    r.normed,
                    count,
                    hidden,
                )
            );
            normed_ready = next_norm.is_some();
            observe(ordinal, LayerPoint::Layer, &r.x[..count * hidden]);
        }
        // the head over every deciding piece's last token, as many rows a product as the cells
        // hold (a row's bits do not depend on the rows beside it)
        let deciding: Vec<usize> = (0..pieces.len())
            .filter(|index| pieces[*index].decides)
            .collect();
        if !deciding.is_empty() {
            let output_norm = self.vector(program.output_norm, hidden)?;
            let vocabulary = w.vocabulary;
            let most = (cells.len() / vocabulary).clamp(1, work.chunk);
            // a token's head is one function on every road: the decode's product (`decode_compute`), a prompt's deciding row too
            let integer_head =
                program.decode_compute == Compute::Int && program.head.int_format().is_some();
            let worker_peak_floats = crate::hybrid_engine::worker_peak(w)
                .and_then(|bytes| usize::try_from(bytes / 4).ok())
                .ok_or_else(|| invalid("a hybrid seat's worker peak overflows"))?
                .min(self.head_band_floats);
            for group in deciding.chunks(most) {
                let n = group.len();
                timed!(
                    stages,
                    Head,
                    Self::cost(&program.head, n).0,
                    Self::cost(&program.head, n).1,
                    {
                        for (row, index) in group.iter().enumerate() {
                            let last = offsets[*index] + pieces[*index].count - 1;
                            rms_into(
                                &r.x[last * hidden..(last + 1) * hidden],
                                output_norm,
                                epsilon,
                                &mut r.normed[row * hidden..(row + 1) * hidden],
                            );
                        }
                        if integer_head {
                            // the integer head: the deciding rows quantised as a prompt's are (a row's bits its own), dotted against the head's codes
                            // band by band of the vocabulary into the step's tiles (the seat's priced worker peak), each band copied into its rows
                            self.head_int(
                                lease,
                                &program.head,
                                &r.normed[..n * hidden],
                                n,
                                &mut work.tiles,
                                worker_peak_floats,
                                |row, first, band| {
                                    let out = logits
                                        .get_mut(pieces[group[row]].run)
                                        .and_then(|slot| slot.as_deref_mut())
                                        .ok_or_else(|| {
                                            invalid("a deciding run has no logits row")
                                        })?;
                                    out[first..first + band.len()].copy_from_slice(band);
                                    Ok(())
                                },
                            )?;
                        } else {
                            products_leased_in(
                                lease,
                                self.isa,
                                n,
                                &[ProductCall {
                                    quant: program.head.quant,
                                    layout: program.head.layout,
                                    plane: program.head.bytes(self.weights)?,
                                    rows: program.head.rows,
                                    columns: program.head.columns,
                                    activations: &r.normed[..n * hidden],
                                    out: &cells[..n * vocabulary],
                                }],
                                &mut work.tiles,
                            );
                        }
                    }
                );
                // the logits rows read out of the cells (or the integer head's rows) and checked: the head's too
                let read_started = PassClock::start(&stages);
                for (row, index) in group.iter().enumerate() {
                    let Some(out) = logits
                        .get_mut(pieces[*index].run)
                        .and_then(|slot| slot.as_deref_mut())
                    else {
                        return Err(invalid("a deciding run has no logits row"));
                    };
                    if !integer_head {
                        read_out(&cells[row * vocabulary..(row + 1) * vocabulary], out);
                    }
                }
                PassClock::stop(&mut stages, profile::Phase::Head, read_started);
            }
        }
        if let Some(clock) = stages {
            let from: Vec<usize> = pieces
                .iter()
                .map(|piece| seats[piece.run].first + piece.start)
                .collect();
            clock.finish(count, &from);
        }
        Ok(())
    }
}
