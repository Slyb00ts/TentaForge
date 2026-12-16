// =============================================================================
// File: graph_half_storage.rs
// Description: The graph kernels over operands stored in `binary16` (ADR-0045 amendment of 2026-12-02, stored width) on a real card: a
//              kernel built with an operand's width `binary16` answers, for inputs every `binary16` holds exactly, the `binary32` kernel's
//              result rounded once to `binary16` (to nearest, ties to even, after a clamp to ±65504; a NaN stays a NaN), and a `binary32`
//              output of such a kernel is the `binary32` kernel's bits. The inputs carry a NaN and a `-0.0`; every kernel marked (c) below
//              is also given values whose `binary32` results pass ±65504, and its own comparison asserts that one did. Covered: the
//              Convs (c): the general (alone and with a tail), the depthwise 3x3 and 5x5 at strides 1 and 2, every pointwise tile, the
//              matrix unit's in its three operand classes and four tiles with a tail, the ConvTranspose at both filters a thread, the
//              tiled 3x3 at every row `conv_tile3_rows` names taken at strides 1 and 2 (alone and with a tail), the dense and the direct
//              3x3 (alone and with a tail), the one-row Conv; the split sums (c): the pointwise split at every tile and the matrix unit's
//              split in its three operand classes, each with its combine (alone and with a tail; the parts stay `binary32`); the MatMuls
//              (c): the exact, the tiled and the matrix unit's in its three operand classes, both operands and the output at every mix
//              of widths; the elementwise kernels: the chain (c), Gather, Concat's copy, the sigmoid, Add and Mul (c) at every mix, the
//              periodic Add, Mul, Sub and Div (c) at every mix, Where at every mix, the float sides of Cast (f32 to f32, f32 to a byte,
//              a byte to f32); the rows and copies: the Transpose of the last two axes, both LayerNorms (c), the constant Pad (c, its
//              constant past ±65504); the global average pool, the max pool, the linear Resize and the three softmax kernels. The
//              kernels that stage their operands a stage ahead (the matrix unit's Conv, split and MatMul in their three operand classes, the
//              pointwise tiles, the tiled 3x3 and the tiled MatMul) are also given infinities and NaNs in their activations and their
//              weights, beside finite values of the same tiles; the half pairs' lean road (a stage of `+0` remainders) answers the full
//              road's signed zeros on planted sums of zeros. Ignored
//              by default (a GPU process on card 0); run by name with `--ignored`.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test graph_half_storage -- --ignored --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]
#![allow(clippy::cast_possible_truncation)]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
    CONV_MMA_BLOCK, CONV_MMA_TILES, ConvMmaOperands, ConvTail, TailInput, conv_mma, conv_mma_split,
    conv_mma_split_blocks, conv_mma_split_k, conv_mma_threads, matmul_mma, matmul_mma_blocks,
};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    CONVTRANSPOSE_PER_THREAD, ChainOp, ChainSrc, ChainStep, ConvVariant, GLOBALAVGPOOL_THREADS,
    GRAPH_KERNEL_BLOCK, PointwiseTile, Stored, Tile3, add_f32, add_periodic_f32, broadcast_tables,
    cast_f32, chain_f32, concat_copy_f32, conv_dense_f32, conv_depthwise_f32,
    conv_depthwise_threads, conv_direct3_f32, conv_f32, conv_pointwise_f32,
    conv_pointwise_split_f32, conv_row_f32, conv_split_combine_f32, conv_threads, conv_tile3_f32,
    conv_tile3_rows, conv_tile3_threads, convtranspose_f32, convtranspose_threads,
    div_periodic_f32, gather_f32, gather_words, globalavgpool_f32, layernorm_f32,
    layernorm_rows_f32, layernorm_rows_shared_bytes, matmul_f32, matmul_tiled_block,
    matmul_tiled_blocks, matmul_tiled_f32, maxpool_f32, mul_f32, mul_periodic_f32,
    pad_constant_tables, pad_f32, periodic_words, pointwise_split_span, pointwise_threads,
    resize_linear_f32, resize_linear_table, resize_linear_words, sigmoid_f32, softmax_f32,
    softmax_rows_f32, softmax_thread_f32, softmax_thread_threads, sub_periodic_f32,
    transpose_swap_f32, transpose_swap_threads, where_f32,
};
use tenta_backend_nvidia::emitter::{EmitError, PtxKernel};
use tenta_backend_nvidia::kernel::Target;
use tenta_schedule::graph::resize_linear_axis;

type R<T> = Result<T, Box<dyn std::error::Error>>;

const F: Stored = Stored::F32;
const H: Stored = Stored::F16;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in `[-range, range]` on a grid of 1/64: every one a `binary16` holds exactly while `range` is at most 16.
    fn half(&mut self, range: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        (unit * range * 64.0).round() / 64.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// `binary16`'s bits of `v`, rounded to nearest, ties to even, after the kernels' clamp to ±65504; a NaN is the quiet NaN.
fn half_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let v = v.clamp(-65504.0, 65504.0);
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    let round = |value: u32, rest: u32, half: u32| {
        if rest > half || (rest == half && value & 1 == 1) {
            value + 1
        } else {
            value
        }
    };
    if exponent >= 1 {
        let value = ((exponent as u32) << 10) | (mantissa >> 13);
        return sign | round(value, mantissa & 0x1fff, 0x1000) as u16;
    }
    if exponent < -10 {
        return sign;
    }
    let shift = (14 - exponent) as u32;
    let full = mantissa | 0x80_0000;
    sign | round(full >> shift, full & ((1 << shift) - 1), 1 << (shift - 1)) as u16
}

/// The `binary32` value of `binary16`'s bits.
fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

fn is_half_nan(bits: u16) -> bool {
    bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0
}

/// Puts the cases every input carries into `values`: a NaN, a `-0.0` and two values near `binary16`'s largest.
fn with_cases(mut values: Vec<f32>, large: bool) -> Vec<f32> {
    let cases = [f32::NAN, -0.0, 60000.0, -59968.0];
    let count = if large { 4 } else { 2 };
    let stride = (values.len() / 5).max(1);
    for (at, case) in cases.iter().take(count).enumerate() {
        let place = (at * stride + 3) % values.len();
        values[place] = *case;
    }
    values
}

/// A kernel's buffer: an activation operand (its values, every one a `binary16` holds), the output (its element count), a byte output
/// (its byte count: no activation, compared byte for byte), or a buffer of another type (weights, a bias, a table, a byte input) as its
/// bytes.
enum Operand {
    Act(Vec<f32>),
    Out(usize),
    Bytes(usize),
    Raw(Vec<u8>),
}

impl Operand {
    /// Whether the operand has a stored width (an activation or the output).
    fn is_activation(&self) -> bool {
        matches!(self, Self::Act(_) | Self::Out(_))
    }
}

fn raw_f32(values: &[f32]) -> Operand {
    Operand::Raw(values.iter().flat_map(|v| v.to_le_bytes()).collect())
}

fn raw_u32(values: &[u32]) -> Operand {
    Operand::Raw(values.iter().flat_map(|v| v.to_le_bytes()).collect())
}

/// A launch: the threads, the block and the dynamic shared bytes.
#[derive(Clone, Copy)]
struct Launch {
    threads: u64,
    block: u32,
    shared: u32,
}

fn flat(threads: u64) -> Launch {
    Launch {
        threads,
        block: GRAPH_KERNEL_BLOCK,
        shared: 0,
    }
}

/// `values` stored at `width`: an infinity is `binary16`'s infinity (an input, not a kernel's store: no clamp).
fn encode(values: &[f32], width: Stored) -> Vec<u8> {
    match width {
        Stored::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        Stored::F16 => values
            .iter()
            .flat_map(|v| {
                let bits = if v.is_infinite() {
                    if v.is_sign_negative() { 0xfc00 } else { 0x7c00 }
                } else {
                    half_bits(*v)
                };
                bits.to_le_bytes()
            })
            .collect(),
    }
}

/// Runs `kernel` over `operands`, each activation and the output stored at its width of `widths` (in pointer order), and returns the output's
/// bytes.
fn run(
    card: &Arc<Card>,
    kernel: PtxKernel,
    operands: &[Operand],
    widths: &[Stored],
    words: &[u32],
    launch: Launch,
) -> R<Vec<u8>> {
    let module: Arc<LoadedModule> = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    let mut buffers: Vec<DeviceBuffer> = Vec::new();
    let mut out = None;
    let mut slot = 0;
    for operand in operands {
        let bytes = match operand {
            Operand::Act(values) => {
                slot += 1;
                encode(values, widths[slot - 1])
            }
            Operand::Out(count) => {
                slot += 1;
                out = Some((buffers.len(), count * widths[slot - 1].bytes() as usize));
                vec![0u8; count * widths[slot - 1].bytes() as usize]
            }
            Operand::Bytes(count) => {
                out = Some((buffers.len(), *count));
                vec![0u8; *count]
            }
            Operand::Raw(bytes) => bytes.clone(),
        };
        let buffer = card.alloc(bytes.len().max(16))?;
        buffer.write(&bytes)?;
        buffers.push(buffer);
    }
    let (out_at, out_bytes) = out.expect("an output");
    let mut args: Vec<Arg<'_>> = buffers.iter().map(Arg::Ptr).collect();
    args.extend(words.iter().map(|v| Arg::U32(*v)));
    function.launch(
        [
            u32::try_from(launch.threads.div_ceil(u64::from(launch.block)))?,
            1,
            1,
        ],
        [launch.block, 1, 1],
        launch.shared,
        &args,
        None,
    )?;
    card.synchronize()?;
    let mut bytes = vec![0u8; out_bytes];
    buffers[out_at].read(&mut bytes)?;
    Ok(bytes)
}

/// Holds that every value of an activation input is one `binary16` holds (a NaN and an infinity aside).
fn exact_inputs(label: &str, values: &[f32]) {
    for v in values.iter().filter(|v| v.is_finite()) {
        assert_eq!(
            half_value(half_bits(*v)).to_bits(),
            v.to_bits(),
            "{label}: an input {v} no binary16 holds"
        );
    }
}

/// Whether the inputs reach the clamp: `clamps` (the test planted results past ±65504 for this kernel) asserts that the `binary32`
/// kernel's own result `want` holds at least one such element, so a kernel's clamp is held where its own inputs reach it.
fn held_clamp(label: &str, want: &[u8], clamps: bool) {
    let past = want
        .chunks(4)
        .filter(|c| f32::from_le_bytes((*c).try_into().unwrap()).abs() > 65504.0)
        .count();
    assert!(
        !clamps || past > 0,
        "{label}: no binary32 result passed 65504: the clamp went unheld"
    );
}

std::thread_local! {
    /// Whether a `binary32` output's NaN must carry the `binary32` kernel's bits too (the staged kernels' test), not only be a NaN (a copy
    /// widens a `binary16` NaN to the canonical NaN, where the `binary32` kernel copies its input's bits).
    static STRICT_NAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `got`, a kernel's output at `widths` (`out` its output's width, `None` for a byte output), against `want`, the `binary32` kernel's: a
/// `binary16` output is `want` rounded to `binary16` after the clamp (a NaN a NaN), a `binary32` output the same bits (a NaN any NaN unless
/// [`STRICT_NAN`]), a byte output the same bytes.
fn compare(label: &str, widths: &[Stored], out: Option<Stored>, want: &[u8], got: &[u8]) {
    let words = || {
        want.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
    };
    match out {
        None => {
            assert_eq!(got.len(), want.len(), "{label} {widths:?}: the byte count");
            for (at, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    g, w,
                    "{label} {widths:?}: byte {at}: {g}, the binary32 kernel {w}"
                );
            }
        }
        Some(Stored::F32) => {
            assert_eq!(got.len(), want.len(), "{label} {widths:?}: the byte count");
            for (at, (g, w)) in got.chunks(4).zip(words()).enumerate() {
                let g = u32::from_le_bytes(g.try_into().unwrap());
                assert!(
                    g == w
                        || (!STRICT_NAN.get()
                            && f32::from_bits(g).is_nan()
                            && f32::from_bits(w).is_nan()),
                    "{label} {widths:?}: element {at}: {g:08x}, the binary32 kernel {w:08x}"
                );
            }
        }
        Some(Stored::F16) => {
            assert_eq!(
                2 * got.len(),
                want.len(),
                "{label} {widths:?}: the byte count"
            );
            for (at, (g, w)) in got.chunks(2).zip(words()).enumerate() {
                let g = u16::from_le_bytes(g.try_into().unwrap());
                let expected = half_bits(f32::from_bits(w));
                assert!(
                    g == expected || (is_half_nan(g) && is_half_nan(expected)),
                    "{label} {widths:?}: element {at}: {g:04x}, the binary32 kernel's {w:08x} rounded {expected:04x}"
                );
            }
        }
    }
}

/// The kernel `build` makes at every width of `variants` against the one it makes at none, over the same inputs ([`compare`]). `clamps`
/// says the test planted results past ±65504 for this kernel: the `binary32` result must then hold one ([`held_clamp`]).
#[allow(clippy::too_many_arguments)]
fn check(
    card: &Arc<Card>,
    label: &str,
    build: &dyn Fn(&[Stored]) -> Result<PtxKernel, EmitError>,
    operands: &[Operand],
    words: &[u32],
    launch: Launch,
    variants: &[Vec<Stored>],
    clamps: bool,
) -> R<()> {
    for operand in operands {
        if let Operand::Act(values) = operand {
            exact_inputs(label, values);
        }
    }
    let activations = operands.iter().filter(|o| o.is_activation()).count();
    let out_slot = operands
        .iter()
        .filter(|o| o.is_activation())
        .position(|o| matches!(o, Operand::Out(_)));
    let plain = build(&[]).map_err(|e| format!("{e:?}"))?;
    let plain_name = plain.descriptor.name.clone();
    let wide = run(card, plain, operands, &vec![F; activations], words, launch)?;
    if out_slot.is_some() {
        held_clamp(label, &wide, clamps);
    } else {
        assert!(!clamps, "{label}: a byte output has no clamp");
    }
    for widths in variants {
        assert_eq!(widths.len(), activations, "{label}: {widths:?}");
        let kernel = build(widths).map_err(|e| format!("{e:?}"))?;
        assert_ne!(kernel.descriptor.name, plain_name);
        let got = run(card, kernel, operands, widths, words, launch)?;
        compare(
            label,
            widths,
            out_slot.map(|slot| widths[slot]),
            &wide,
            &got,
        );
    }
    Ok(())
}

/// A split sum's two launches: the parts' kernel (`x w out`, or `x w bias out` for the matrix unit's, the Conv's words and its own `span`)
/// writes `parts` sums of `total` elements to a `binary32` scratch, then the combine (`part bias out`, the tail's inputs, the Conv's words and
/// `parts`) adds them in order with the bias and the tail.
struct Split<'a> {
    x: &'a [f32],
    w: &'a [f32],
    bias: &'a [f32],
    tins: &'a [Vec<f32>],
    /// Whether the parts' kernel takes the bias pointer (the matrix unit's does, the pointwise split's does not).
    bias_pointer: bool,
    words: &'a [u32],
    /// The parts' kernel's last word: the pointwise split's `kspan`, the matrix unit's `split_k`.
    span: u32,
    parts: u32,
    total: usize,
    /// The parts' launch.
    launch: Launch,
}

/// Runs a split's two kernels with `x` stored at `widths[0]`, the output at `widths[1]` and the tail's inputs at the rest (the scratch is
/// `binary32`), and returns the output's bytes.
fn run_split(
    card: &Arc<Card>,
    (split, combine): (PtxKernel, PtxKernel),
    s: &Split<'_>,
    widths: &[Stored],
) -> R<Vec<u8>> {
    let split_module: Arc<LoadedModule> = card.load_ptx(split.image.text())?;
    let split_function = split_module.function(&split.descriptor.name)?;
    let combine_module: Arc<LoadedModule> = card.load_ptx(combine.image.text())?;
    let combine_function = combine_module.function(&combine.descriptor.name)?;
    let upload = |bytes: &[u8]| -> R<DeviceBuffer> {
        let buffer = card.alloc(bytes.len().max(16))?;
        buffer.write(bytes)?;
        Ok(buffer)
    };
    let x = upload(&encode(s.x, widths[0]))?;
    let w = upload(&encode(s.w, F))?;
    let bias = upload(&encode(s.bias, F))?;
    let scratch = upload(&vec![0u8; s.parts as usize * s.total * 4])?;
    let out_bytes = s.total * widths[1].bytes() as usize;
    let out = upload(&vec![0u8; out_bytes])?;
    let tins = s
        .tins
        .iter()
        .zip(&widths[2..])
        .map(|(values, width)| upload(&encode(values, *width)))
        .collect::<R<Vec<_>>>()?;
    let mut args = vec![Arg::Ptr(&x), Arg::Ptr(&w)];
    if s.bias_pointer {
        args.push(Arg::Ptr(&bias));
    }
    args.push(Arg::Ptr(&scratch));
    args.extend(s.words.iter().map(|v| Arg::U32(*v)));
    args.push(Arg::U32(s.span));
    split_function.launch(
        [
            u32::try_from(s.launch.threads.div_ceil(u64::from(s.launch.block)))?,
            1,
            1,
        ],
        [s.launch.block, 1, 1],
        s.launch.shared,
        &args,
        None,
    )?;
    let mut args = vec![Arg::Ptr(&scratch), Arg::Ptr(&bias), Arg::Ptr(&out)];
    args.extend(tins.iter().map(Arg::Ptr));
    args.extend(s.words.iter().map(|v| Arg::U32(*v)));
    args.push(Arg::U32(s.parts));
    combine_function.launch(
        [
            u32::try_from((s.total as u64).div_ceil(u64::from(GRAPH_KERNEL_BLOCK)))?,
            1,
            1,
        ],
        [GRAPH_KERNEL_BLOCK, 1, 1],
        0,
        &args,
        None,
    )?;
    card.synchronize()?;
    let mut bytes = vec![0u8; out_bytes];
    out.read(&mut bytes)?;
    Ok(bytes)
}

/// A kernel's emitter at a set of widths.
type Build<'a> = &'a dyn Fn(&[Stored]) -> Result<PtxKernel, EmitError>;

/// [`check`] for a split sum: the parts' kernel `split` built at `x`'s width (`widths[0]`), the combine `combine` at the widths of `out` and
/// the tail's inputs (`widths[1..]`), against both built at none.
fn check_split(
    card: &Arc<Card>,
    label: &str,
    (split, combine): (Build<'_>, Build<'_>),
    s: &Split<'_>,
    variants: &[Vec<Stored>],
    clamps: bool,
) -> R<()> {
    exact_inputs(label, s.x);
    for values in s.tins {
        exact_inputs(label, values);
    }
    let operands = 2 + s.tins.len();
    let build = |widths: &[Stored]| -> R<(PtxKernel, PtxKernel)> {
        let (x, rest) = widths.split_at(widths.len().min(1));
        Ok((
            split(x).map_err(|e| format!("{e:?}"))?,
            combine(rest).map_err(|e| format!("{e:?}"))?,
        ))
    };
    let plain = build(&[])?;
    let names = (
        plain.0.descriptor.name.clone(),
        plain.1.descriptor.name.clone(),
    );
    let wide = run_split(card, plain, s, &vec![F; operands])?;
    held_clamp(label, &wide, clamps);
    for widths in variants {
        assert_eq!(widths.len(), operands, "{label}: {widths:?}");
        let kernels = build(widths)?;
        assert!(
            kernels.0.descriptor.name != names.0 || kernels.1.descriptor.name != names.1,
            "{label} {widths:?}: the binary32 kernels' names"
        );
        let got = run_split(card, kernels, s, widths)?;
        compare(label, widths, Some(widths[1]), &wide, &got);
    }
    Ok(())
}

/// Every mix of widths of `operands` activations but all `binary32`.
fn every_mix(operands: usize) -> Vec<Vec<Stored>> {
    (1..1_u32 << operands)
        .map(|bits| {
            (0..operands)
                .map(|at| if bits >> at & 1 == 1 { H } else { F })
                .collect()
        })
        .collect()
}

/// The words of a MatMul (`m n k batch0 a1 a0 b1 b0 total`) of `batches` batches of the left operand, the right one broadcast.
fn matmul_words(batches: u64, m: u64, k: u64, n: u64) -> Vec<u32> {
    [m, n, k, batches, 0, m * k, 0, 0, batches * m * n]
        .iter()
        .map(|v| *v as u32)
        .collect()
}

/// All `binary16`, the inputs alone, the output alone.
fn variants(activations: usize) -> Vec<Vec<Stored>> {
    let mut inputs = vec![H; activations];
    inputs[activations - 1] = F;
    let mut output = vec![F; activations];
    output[activations - 1] = H;
    vec![vec![H; activations], inputs, output]
}

/// The same as [`variants`] for a Conv, whose output is the second operand of its widths (`x out tin…`).
fn conv_variants(activations: usize) -> Vec<Vec<Stored>> {
    let mut inputs = vec![H; activations];
    inputs[1] = F;
    let mut output = vec![F; activations];
    output[1] = H;
    vec![vec![H; activations], inputs, output]
}

fn target_of(card: &Arc<Card>) -> Target {
    Target::of_capability(card.info().compute_capability)
        .expect("a card of a profile the backend has kernels for")
}

/// A Conv's input, weights and bias: inputs on a `binary16` grid with the cases, some filters' weights large enough that their sums pass
/// ±65504.
fn conv_data(seed: u64, inputs: u64, weights: u64, filters: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let x = with_cases((0..inputs).map(|_| rng.half(4.0)).collect(), true);
    let per_filter = weights / filters;
    let w: Vec<f32> = (0..weights)
        .map(|i| {
            let scale = if (i / per_filter) % 3 == 1 {
                4096.0
            } else {
                0.5
            };
            rng.unit() * scale
        })
        .collect();
    let bias = (0..filters).map(|_| rng.unit()).collect();
    (x, w, bias)
}

fn conv_words(
    (c, h, w, m): (u64, u64, u64, u64),
    (per_channels, per_group): (u64, u64),
    (kh, kw, ho, wo): (u64, u64, u64, u64),
    (pad, stride, total): (u64, u64, u64),
) -> Vec<u32> {
    [
        c,
        h,
        w,
        m,
        per_channels,
        per_group,
        kh,
        kw,
        ho,
        wo,
        pad,
        pad,
        stride,
        stride,
        1,
        total,
        1,
        1,
    ]
    .iter()
    .map(|v| *v as u32)
    .collect()
}

/// A tail of the Conv's result times a value a filter, plus a tensor of the output's shape.
fn tail(name: &str) -> ConvTail {
    ConvTail {
        name: name.to_owned(),
        inputs: vec![TailInput::Conv, TailInput::Channel, TailInput::Element],
        steps: vec![
            ChainStep {
                op: ChainOp::Mul,
                lhs: ChainSrc::In(0),
                rhs: ChainSrc::In(1),
            },
            ChainStep {
                op: ChainOp::Add,
                lhs: ChainSrc::Acc,
                rhs: ChainSrc::In(2),
            },
        ],
    }
}

/// **The general, depthwise, pointwise, matrix-unit and transposed Convs answer the `binary32` kernel rounded once** at every stored width of
/// their input, output and tail inputs, and a `binary32` output of a `binary16` input is the `binary32` kernel's bits: the general Conv alone
/// and with a tail, the depthwise 3x3 and 5x5 at strides 1 and 2, every pointwise tile, the matrix unit's in its three operand classes and
/// four tiles with a tail, the ConvTranspose at both filters a thread over a 2x2 and a 3x3 window. Every one of them has results past ±65504
/// that are clamped, and each comparison asserts it.
///
/// **Mutation.** Store a `binary16` output by `cvt.rn.f16.f32` without the clamp (a result past ±65504 becomes an infinity), round it toward
/// zero, read a `binary16` input with a stride of four bytes, or let the ConvTranspose's paired store write a `binary16` output: a comparison
/// fails.
#[test]
#[ignore = "opens card 0"]
fn the_convs_answer_the_binary32_kernel_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    // the general Conv, alone and with a tail
    let (n, c, h, w, m, k, pad) = (2_u64, 3_u64, 9_u64, 11_u64, 5_u64, 3_u64, 1_u64);
    let (ho, wo) = (h, w);
    let total = n * m * ho * wo;
    let (x, wt, bias) = conv_data(0x51ed_270b, n * c * h * w, m * c * k * k, m);
    let words = conv_words((c, h, w, m), (c, m), (k, k, ho, wo), (pad, 1, total));
    let launch = flat(conv_threads(ConvVariant::General, total, m));
    let mut rng = Rng(0x2545_f491);
    let channel: Vec<f32> = (0..m).map(|_| rng.half(2.0)).collect();
    let residual = with_cases((0..total).map(|_| rng.half(8.0)).collect(), false);
    let plain = [
        Operand::Act(x.clone()),
        raw_f32(&wt),
        raw_f32(&bias),
        Operand::Out(total as usize),
    ];
    check(
        &card,
        "conv",
        &|widths| conv_f32(target, None, widths),
        &plain,
        &words,
        launch,
        &conv_variants(2),
        true,
    )
    .unwrap();
    let general_tail = tail("graph_conv_half_tail");
    let with_tail = [
        Operand::Act(x),
        raw_f32(&wt),
        raw_f32(&bias),
        Operand::Out(total as usize),
        Operand::Act(channel.clone()),
        Operand::Act(residual.clone()),
    ];
    check(
        &card,
        "conv with a tail",
        &|widths| conv_f32(target, Some(&general_tail), widths),
        &with_tail,
        &words,
        launch,
        &[vec![H, H, H, H], vec![H, F, F, H], vec![F, H, H, F]],
        true,
    )
    .unwrap();
    // the depthwise Conv, 3x3 and 5x5, stride 1 and 2
    for (kernel, stride) in [(3_u64, 1_u64), (3, 2), (5, 1), (5, 2)] {
        let (n, c, h, w, pad) = (2_u64, 4_u64, 19_u64, 23_u64, kernel / 2);
        let (ho, wo) = (
            (h + 2 * pad - kernel) / stride + 1,
            (w + 2 * pad - kernel) / stride + 1,
        );
        let total = n * c * ho * wo;
        let (mut x, mut wt, bias) =
            conv_data(0x9e37 ^ kernel, n * c * h * w, c * kernel * kernel, c);
        // the last image's last channel all 16 and its filter all 1024: every full window of that plane sums past 65504 (the planted
        // NaN, `-0.0` and large values lie before that plane)
        let last_plane = x.len() - (h * w) as usize;
        x[last_plane..].fill(16.0);
        wt[((c - 1) * kernel * kernel) as usize..].fill(1024.0);
        let words = conv_words(
            (c, h, w, c),
            (1, 1),
            (kernel, kernel, ho, wo),
            (pad, stride, total),
        );
        let taps = [kernel as u32, kernel as u32];
        check(
            &card,
            &format!("depthwise {kernel}x{kernel} stride {stride}"),
            &|widths| conv_depthwise_f32(target, taps, None, widths),
            &[
                Operand::Act(x),
                raw_f32(&wt),
                raw_f32(&bias),
                Operand::Out(total as usize),
            ],
            &words,
            flat(conv_depthwise_threads(n * c, ho, wo)),
            &conv_variants(2),
            true,
        )
        .unwrap();
    }
    // the pointwise Conv, every tile
    let (n, c, h, w, m) = (2_u64, 37_u64, 7_u64, 9_u64, 70_u64);
    let total = n * m * h * w;
    let (x, wt, bias) = conv_data(0x7f4a_7c15, n * c * h * w, m * c, m);
    let words = conv_words((c, h, w, m), (c, m), (1, 1, h, w), (0, 1, total));
    for tile in PointwiseTile::ALL {
        check(
            &card,
            &format!("pointwise {}", tile.label()),
            &|widths| conv_pointwise_f32(target, tile, None, widths),
            &[
                Operand::Act(x.clone()),
                raw_f32(&wt),
                raw_f32(&bias),
                Operand::Out(total as usize),
            ],
            &words,
            Launch {
                threads: tile.threads(target, total, m),
                block: tile.block(target),
                shared: 0,
            },
            &conv_variants(2),
            true,
        )
        .unwrap();
    }
    // the matrix unit's Conv with a tail, every operand class and tile: a `binary16` input is widened exactly, so its pair's split is the
    // `binary32` kernel's
    let (n, c, h, w, m, k, pad) = (2_u64, 17_u64, 10_u64, 12_u64, 33_u64, 3_u64, 1_u64);
    let total = n * m * h * w;
    let (x, wt, bias) = conv_data(0x3c6e_f372, n * c * h * w, m * c * k * k, m);
    let mut rng = Rng(0xa54f_f53a);
    let channel: Vec<f32> = (0..m).map(|_| rng.half(2.0)).collect();
    let residual = with_cases((0..total).map(|_| rng.half(8.0)).collect(), false);
    let words = conv_words((c, h, w, m), (c, m), (k, k, h, w), (pad, 1, total));
    let mma_tail = tail("graph_conv_mma_half_tail");
    for operands in [
        ConvMmaOperands::HalfPair,
        ConvMmaOperands::Half,
        ConvMmaOperands::Brain,
    ] {
        for tile in CONV_MMA_TILES {
            check(
                &card,
                &format!("mma {operands:?} {tile:?} with a tail"),
                &|widths| conv_mma(target, operands, tile, Some(&mma_tail), widths),
                &[
                    Operand::Act(x.clone()),
                    raw_f32(&wt),
                    raw_f32(&bias),
                    Operand::Out(total as usize),
                    Operand::Act(channel.clone()),
                    Operand::Act(residual.clone()),
                ],
                &words,
                Launch {
                    threads: conv_mma_threads(total, m, tile),
                    block: CONV_MMA_BLOCK,
                    shared: 0,
                },
                &[vec![H, H, H, H], vec![H, F, F, H], vec![F, H, H, F]],
                true,
            )
            .unwrap();
        }
    }
    // the ConvTranspose: a window two wide pairs its stores in the `binary32` kernel
    for (n, c, h, w, m, kh, kw) in [
        (1_u64, 6_u64, 9_u64, 11_u64, 8_u64, 2_u64, 2_u64),
        (2, 4, 5, 5, 3, 3, 3),
    ] {
        let (ho, wo) = (h * kh, w * kw);
        let total = n * m * ho * wo;
        let (mut x, mut wt, bias) = conv_data(0x1234 ^ kh, n * c * h * w, c * m * kh * kw, m);
        // the first row of the last image's last channel all 16 and that channel's weights (`[C][M][kh][kw]`) all 8192: its term alone is
        // 131072, past what the other channels' terms can take back, on the outputs of that row alone (the planted NaN, `-0.0` and large
        // values lie before that plane, and most results of the other rows stay below 65504 and are rounded)
        let last_plane = x.len() - (h * w) as usize;
        x[last_plane..last_plane + w as usize].fill(16.0);
        wt[((c - 1) * m * kh * kw) as usize..].fill(8192.0);
        let words: Vec<u32> = [c, h, w, m, kh, kw, ho, wo, 1, total]
            .iter()
            .map(|v| *v as u32)
            .collect();
        for per_thread in CONVTRANSPOSE_PER_THREAD {
            check(
                &card,
                &format!("convtranspose {kh}x{kw}, {per_thread} filters a thread"),
                &|widths| convtranspose_f32(target, per_thread, None, widths),
                &[
                    Operand::Act(x.clone()),
                    raw_f32(&wt),
                    raw_f32(&bias),
                    Operand::Out(total as usize),
                ],
                &words,
                flat(convtranspose_threads(total, m, kh * kw, per_thread)),
                &conv_variants(2),
                true,
            )
            .unwrap();
        }
    }
}

/// **The elementwise kernels and the copies answer the `binary32` kernel rounded once**: the chain (one input broadcast a channel), Gather
/// (a transposition), Concat's copy into its part of the output, the sigmoid, Add and Mul at every mix of widths of `a`, `b` and `out` (`b`
/// broadcast on an axis), the periodic Add, Mul, Sub and Div at every mix (`b` a run of axes), Where at every mix of `x`, `y` and `out` (the
/// condition a byte, `y` broadcast), and Cast's float sides (f32 to f32 at both widths, a `binary16` input to a byte, a byte to a `binary16`
/// output). The chain, Add, Mul and the four periodic kernels have results past ±65504, each comparison asserting its own; a `-0.0` and a NaN
/// are carried.
///
/// **Mutation.** Address a `binary16` operand's element by four bytes, keep a NaN out of the clamp (`min.f32` for `min.NaN.f32` turns a NaN
/// into 65504), give Add's or a periodic kernel's `b` the width of `a`, read Where's `y` at `x`'s width, or let Cast's byte side read or
/// write a float at the other width: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_elementwise_kernels_answer_the_binary32_kernel_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0x6a09_e667);
    // the chain: in0 * in1 + in1, in1 one value a channel of 6 by 35
    let total = 4 * 6 * 35_u64;
    let in0 = with_cases((0..total).map(|_| rng.half(16.0)).collect(), true);
    let in1: Vec<f32> = (0..6).map(|_| rng.half(8.0)).collect();
    let steps = [
        ChainStep {
            op: ChainOp::Mul,
            lhs: ChainSrc::In(0),
            rhs: ChainSrc::In(1),
        },
        ChainStep {
            op: ChainOp::Add,
            lhs: ChainSrc::Acc,
            rhs: ChainSrc::In(1),
        },
    ];
    check(
        &card,
        "chain",
        &|widths| chain_f32(target, "graph_chain_half", 2, &[], &steps, widths),
        &[
            Operand::Act(in0),
            Operand::Act(in1),
            Operand::Out(total as usize),
        ],
        &[1, total as u32, u32::MAX, 35, 6, u32::MAX, total as u32],
        flat(total),
        &[vec![H, H, H], vec![H, F, H], vec![F, H, F], vec![H, H, F]],
        true,
    )
    .unwrap();
    // Gather: the output [2, 3, 4, 5] of the source [2, 5, 4, 3], its last and second axes swapped
    let src = with_cases((0..120).map(|_| rng.half(16.0)).collect(), true);
    let tables: Vec<u32> = (0..2)
        .map(|i| i * 60)
        .chain(0..3)
        .chain((0..4).map(|i| i * 3))
        .chain((0..5).map(|i| i * 12))
        .collect();
    let (t0, rest) = tables.split_at(2);
    let (t1, rest) = rest.split_at(3);
    let (t2, t3) = rest.split_at(4);
    check(
        &card,
        "gather",
        &|widths| gather_f32(target, widths),
        &[
            Operand::Act(src),
            Operand::Out(120),
            raw_u32(t0),
            raw_u32(t1),
            raw_u32(t2),
            raw_u32(t3),
        ],
        &[3, 4, 5, 120],
        flat(120),
        &variants(2),
        false,
    )
    .unwrap();
    // Concat's copy of a [2, 3, 4] operand after one of [2, 2, 4] on axis 1: its rows of 12 into rows of 20 at 8
    let part = with_cases((0..24).map(|_| rng.half(16.0)).collect(), true);
    check(
        &card,
        "concat copy",
        &|widths| concat_copy_f32(target, widths),
        &[Operand::Act(part), Operand::Out(40)],
        &[12, 20, 8, 24],
        flat(24),
        &variants(2),
        false,
    )
    .unwrap();
    // the sigmoid
    let x = with_cases((0..1000).map(|_| rng.half(16.0)).collect(), true);
    check(
        &card,
        "sigmoid",
        &|widths| sigmoid_f32(target, widths),
        &[Operand::Act(x), Operand::Out(1000)],
        &[1000],
        flat(1000),
        &variants(2),
        false,
    )
    .unwrap();
    // Add and Mul over [2, 3, 4, 5], `b` broadcast on the second axis, every mix of widths
    let a: Vec<f32> = with_cases(
        (0..120)
            .map(|i| {
                if i % 7 == 0 {
                    61440.0
                } else {
                    rng.half(16.0) * 16.0
                }
            })
            .collect(),
        true,
    );
    let b: Vec<f32> = (0..40)
        .map(|i| if i % 5 == 0 { 8192.0 } else { rng.half(16.0) })
        .collect();
    let a_tables: Vec<u32> = (0..2)
        .map(|i| i * 60)
        .chain((0..3).map(|i| i * 20))
        .chain((0..4).map(|i| i * 5))
        .chain(0..5)
        .collect();
    let b_tables: Vec<u32> = (0..2)
        .map(|i| i * 20)
        .chain([0, 0, 0])
        .chain((0..4).map(|i| i * 5))
        .chain(0..5)
        .collect();
    let split = |t: &[u32]| {
        vec![
            raw_u32(&t[0..2]),
            raw_u32(&t[2..5]),
            raw_u32(&t[5..9]),
            raw_u32(&t[9..14]),
        ]
    };
    let mut operands = vec![Operand::Act(a), Operand::Act(b), Operand::Out(120)];
    operands.extend(split(&a_tables));
    operands.extend(split(&b_tables));
    let mixes = every_mix(3);
    for (label, build) in [
        (
            "add",
            &(|widths: &[Stored]| add_f32(target, widths))
                as &dyn Fn(&[Stored]) -> Result<PtxKernel, EmitError>,
        ),
        ("mul", &|widths: &[Stored]| mul_f32(target, widths)),
    ] {
        check(
            &card,
            label,
            build,
            &operands,
            &[3, 4, 5, 120],
            flat(120),
            &mixes,
            true,
        )
        .unwrap();
    }
    // the periodic Add, Mul, Sub and Div over [2, 3, 4, 5], `b` of [1, 3, 4, 1] read at `(i / 5) % 12`, every mix of widths: `a` holds
    // 61440 and `b` 8192, -8192 and 0.25, so every one of the four passes 65504
    let out_dims = [2_u64, 3, 4, 5];
    let a: Vec<f32> = with_cases(
        (0..120)
            .map(|i| {
                if i % 7 == 0 {
                    61440.0
                } else {
                    rng.half(16.0) * 16.0
                }
            })
            .collect(),
        true,
    );
    let mut b = with_cases((0..12).map(|_| rng.half(16.0)).collect(), true);
    b[..3].copy_from_slice(&[8192.0, -8192.0, 0.25]);
    let a_words = periodic_words(&out_dims, &out_dims).unwrap();
    let b_words = periodic_words(&[1, 3, 4, 1], &out_dims).unwrap();
    let periodic = [Operand::Act(a), Operand::Act(b), Operand::Out(120)];
    for (label, build) in [
        (
            "add periodic",
            &(|widths: &[Stored]| add_periodic_f32(target, widths))
                as &dyn Fn(&[Stored]) -> Result<PtxKernel, EmitError>,
        ),
        ("mul periodic", &|widths: &[Stored]| {
            mul_periodic_f32(target, widths)
        }),
        ("sub periodic", &|widths: &[Stored]| {
            sub_periodic_f32(target, widths)
        }),
        ("div periodic", &|widths: &[Stored]| {
            div_periodic_f32(target, widths)
        }),
    ] {
        check(
            &card,
            label,
            build,
            &periodic,
            &[a_words[0], a_words[1], b_words[0], b_words[1], 120],
            flat(120),
            &mixes,
            true,
        )
        .unwrap();
    }
    // Where over [2, 3, 4, 5]: the condition [2, 1, 4, 5] bytes, `x` whole, `y` [3, 1, 1], every mix of widths of `x`, `y` and `out`
    let (c_dims, y_dims) = ([2_u64, 1, 4, 5], [3_u64, 1, 1]);
    let condition: Vec<u8> = (0..40).map(|i| u8::from(i % 3 != 1)).collect();
    let x = with_cases((0..120).map(|_| rng.half(16.0)).collect(), true);
    let y = with_cases((0..3).map(|_| rng.half(16.0)).collect(), false);
    let (d, total) = gather_words(&out_dims).unwrap();
    let mut operands = vec![
        Operand::Raw(condition),
        Operand::Act(x),
        Operand::Act(y),
        Operand::Out(120),
    ];
    for dims in [&c_dims[..], &out_dims[..], &y_dims[..]] {
        operands.extend(
            broadcast_tables(dims, &out_dims)
                .unwrap()
                .iter()
                .map(|table| raw_u32(table)),
        );
    }
    check(
        &card,
        "where",
        &|widths| where_f32(target, widths),
        &operands,
        &[d[0], d[1], d[2], total],
        flat(120),
        &mixes,
        false,
    )
    .unwrap();
    // Cast's float sides: f32 to f32, f32 to a byte (a NaN and a `-0.0` among the inputs), a byte to f32
    let x = with_cases((0..300).map(|_| rng.half(16.0)).collect(), true);
    check(
        &card,
        "cast f32 to f32",
        &|widths| cast_f32(target, 66, 66, widths),
        &[Operand::Act(x.clone()), Operand::Out(300)],
        &[300],
        flat(300),
        &variants(2),
        false,
    )
    .unwrap();
    let mut x = x;
    x[10] = 0.0;
    check(
        &card,
        "cast f32 to a byte",
        &|widths| cast_f32(target, 66, 100, widths),
        &[Operand::Act(x), Operand::Bytes(300)],
        &[300],
        flat(300),
        &[vec![H]],
        false,
    )
    .unwrap();
    check(
        &card,
        "cast a byte to f32",
        &|widths| cast_f32(target, 100, 66, widths),
        &[
            Operand::Raw((0..=255).chain(0..44).collect()),
            Operand::Out(300),
        ],
        &[300],
        flat(300),
        &[vec![H]],
        false,
    )
    .unwrap();
}

/// **The pools, the linear Resize and the softmax kernels answer the `binary32` kernel rounded once**: the global average pool over planes
/// longer than a block, the max pool with padding and a stride, the Resize's doubling, and each softmax kernel (a thread a row, a block a row
/// in shared memory, a block a row in global memory), whose `binary16` output takes each exponential again from the input instead of reading
/// it back.
///
/// **Mutation.** Let a `binary16` softmax read its exponentials back from the output, sum a `binary16` row past its end, step the pool's
/// row by four bytes an element, or round the Resize's taps' result twice: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_pools_resize_and_softmax_answer_the_binary32_kernel_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0xbb67_ae85);
    // the global average pool: six planes of 300 and of 7
    for plane in [300_u64, 7] {
        let planes = 6_u64;
        let x = with_cases((0..planes * plane).map(|_| rng.half(16.0)).collect(), true);
        check(
            &card,
            &format!("globalavgpool {plane}"),
            &|widths| globalavgpool_f32(target, widths),
            &[Operand::Act(x), Operand::Out(planes as usize)],
            &[plane as u32, planes as u32],
            Launch {
                threads: u64::from(GLOBALAVGPOOL_THREADS) * planes,
                block: GLOBALAVGPOOL_THREADS,
                shared: 0,
            },
            &variants(2),
            false,
        )
        .unwrap();
    }
    // the max pool: 3x3, stride 2, padding 1 over four planes of 9 by 10
    let (planes, h, w, k, s, p) = (4_u64, 9_u64, 10_u64, 3_u64, 2_u64, 1_u64);
    let (oh, ow) = ((h + 2 * p - k) / s + 1, (w + 2 * p - k) / s + 1);
    let x = with_cases((0..planes * h * w).map(|_| rng.half(16.0)).collect(), true);
    let total = planes * oh * ow;
    check(
        &card,
        "maxpool",
        &|widths| maxpool_f32(target, widths),
        &[Operand::Act(x), Operand::Out(total as usize)],
        &[h, w, oh, ow, k, k, p, p, s, s, total]
            .iter()
            .map(|v| *v as u32)
            .collect::<Vec<_>>(),
        flat(total),
        &variants(2),
        false,
    )
    .unwrap();
    // the linear Resize: [1, 2, 5, 7] doubled
    let dims = [1_u64, 2, 5, 7];
    let (rows, columns) = (10_u64, 14_u64);
    let row_taps = resize_linear_axis(dims[2], rows, 2.0).expect("row taps");
    let column_taps = resize_linear_axis(dims[3], columns, 2.0).expect("column taps");
    let table = resize_linear_table(dims[3], &row_taps, &column_taps).unwrap();
    let words = resize_linear_words(&dims, rows, columns).unwrap();
    let x = with_cases((0..70).map(|_| rng.half(16.0)).collect(), true);
    check(
        &card,
        "resize linear",
        &|widths| resize_linear_f32(target, widths),
        &[
            Operand::Act(x),
            Operand::Out(words[3] as usize),
            raw_u32(&table),
        ],
        &words,
        flat(u64::from(words[3])),
        &variants(2),
        false,
    )
    .unwrap();
    // the softmax kernels: a row with a NaN, rows with `-0.0` and values near 65504
    let softmax_input = |rows: u64, n: u64, rng: &mut Rng| {
        with_cases((0..rows * n).map(|_| rng.half(8.0)).collect(), true)
    };
    let (rows, n) = (40_u64, 20_u64);
    let x = softmax_input(rows, n, &mut rng);
    check(
        &card,
        "softmax a thread a row",
        &|widths| softmax_thread_f32(target, widths),
        &[Operand::Act(x), Operand::Out((rows * n) as usize)],
        &[n as u32, rows as u32],
        flat(softmax_thread_threads(rows)),
        &variants(2),
        false,
    )
    .unwrap();
    let (rows, n) = (5_u64, 37_u64);
    let x = softmax_input(rows, n, &mut rng);
    check(
        &card,
        "softmax rows",
        &|widths| softmax_rows_f32(target, widths),
        &[Operand::Act(x), Operand::Out((rows * n) as usize)],
        &[n as u32, rows as u32],
        Launch {
            threads: rows * u64::from(GRAPH_KERNEL_BLOCK),
            block: GRAPH_KERNEL_BLOCK,
            shared: layernorm_rows_shared_bytes(n) as u32,
        },
        &variants(2),
        false,
    )
    .unwrap();
    for (rows, n) in [(3_u64, 700_u64), (4, 30)] {
        let x = softmax_input(rows, n, &mut rng);
        check(
            &card,
            &format!("softmax {n}"),
            &|widths| softmax_f32(target, widths),
            &[Operand::Act(x), Operand::Out((rows * n) as usize)],
            &[n as u32, rows as u32],
            Launch {
                threads: rows * u64::from(GRAPH_KERNEL_BLOCK),
                block: GRAPH_KERNEL_BLOCK,
                shared: 0,
            },
            &variants(2),
            false,
        )
        .unwrap();
    }
}

/// **The tiled 3x3, dense, direct 3x3 and one-row Convs answer the `binary32` kernel rounded once** at every stored width of their input,
/// output and tail inputs: the tiled 3x3 at every row `conv_tile3_rows` names for the card's target, each taken at strides 1 and 2 (alone and
/// with a tail), the dense Conv (27 taps, stride 2, 20 filters: a last group of four) and the direct 3x3 (two groups, stride 3), both alone
/// and with a tail, and the one-row Conv (a five-column kernel, dilation 2). Every one of them has results past ±65504, each comparison
/// asserting its own.
///
/// **Mutation.** Store a `binary16` output without the clamp or round it toward zero, stage the tiled kernel's window from a `binary16` input
/// read four bytes an element, load the dense or direct kernel's taps or the row kernel's input at `binary32` from a `binary16` buffer, or let
/// a tail input take the output's width: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_tiled_dense_direct_and_row_convs_answer_the_binary32_kernel_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0x510e_527f);
    let tail_widths = [vec![H, H, H, H], vec![H, F, F, H], vec![F, H, H, F]];
    let conv = |x: &[f32], wt: &[f32], bias: &[f32], total: u64| {
        vec![
            Operand::Act(x.to_vec()),
            raw_f32(wt),
            raw_f32(bias),
            Operand::Out(total as usize),
        ]
    };
    let with_tail =
        |x: &[f32], wt: &[f32], bias: &[f32], total: u64, rng: &mut Rng, filters: u64| {
            let mut operands = conv(x, wt, bias, total);
            operands.push(Operand::Act((0..filters).map(|_| rng.half(2.0)).collect()));
            operands.push(Operand::Act(with_cases(
                (0..total).map(|_| rng.half(8.0)).collect(),
                false,
            )));
            operands
        };
    // the tiled 3x3: every row of the target's table at both strides
    let (n, c, h, w, m) = (2_u64, 17_u64, 13_u64, 15_u64, 33_u64);
    let (x, wt, bias) = conv_data(0x9b05_688c, n * c * h * w, m * c * 9, m);
    let tile_tail = tail("graph_conv_tile3_half_tail");
    let mut tiles: Vec<Tile3> = Vec::new();
    for row in conv_tile3_rows(target) {
        for stride in [1, 2] {
            let tile = Tile3 { stride, ..row };
            if !tiles.contains(&tile) {
                tiles.push(tile);
            }
        }
    }
    for tile in tiles {
        let s = u64::from(tile.stride);
        let (ho, wo) = ((h + 2 - 3) / s + 1, (w + 2 - 3) / s + 1);
        let total = n * m * ho * wo;
        let words = conv_words((c, h, w, m), (c, m), (3, 3, ho, wo), (1, s, total));
        let launch = Launch {
            threads: conv_tile3_threads(tile, n, m, ho, wo),
            block: GRAPH_KERNEL_BLOCK,
            shared: 0,
        };
        check(
            &card,
            &format!("tile3 {tile:?}"),
            &|widths| conv_tile3_f32(target, tile, None, widths),
            &conv(&x, &wt, &bias, total),
            &words,
            launch,
            &conv_variants(2),
            true,
        )
        .unwrap();
        check(
            &card,
            &format!("tile3 {tile:?} with a tail"),
            &|widths| conv_tile3_f32(target, tile, Some(&tile_tail), widths),
            &with_tail(&x, &wt, &bias, total, &mut rng, m),
            &words,
            launch,
            &tail_widths,
            true,
        )
        .unwrap();
    }
    // the dense Conv: 3 channels, 3x3, stride 2, padding 1, 20 filters
    let (n, c, h, w, m) = (2_u64, 3_u64, 17_u64, 19_u64, 20_u64);
    let (ho, wo) = ((h + 2 - 3) / 2 + 1, (w + 2 - 3) / 2 + 1);
    let total = n * m * ho * wo;
    let (x, wt, bias) = conv_data(0x1f83_d9ab, n * c * h * w, m * c * 9, m);
    let words = conv_words((c, h, w, m), (c, m), (3, 3, ho, wo), (1, 2, total));
    let launch = flat(conv_threads(ConvVariant::Dense, total, m));
    let dense_tail = tail("graph_conv_dense_half_tail");
    check(
        &card,
        "dense",
        &|widths| conv_dense_f32(target, None, widths),
        &conv(&x, &wt, &bias, total),
        &words,
        launch,
        &conv_variants(2),
        true,
    )
    .unwrap();
    check(
        &card,
        "dense with a tail",
        &|widths| conv_dense_f32(target, Some(&dense_tail), widths),
        &with_tail(&x, &wt, &bias, total, &mut rng, m),
        &words,
        launch,
        &tail_widths,
        true,
    )
    .unwrap();
    // the direct 3x3: 8 channels in two groups to 6 filters, stride 3, padding 1
    let (n, c, h, w, m, group) = (2_u64, 8_u64, 11_u64, 13_u64, 6_u64, 2_u64);
    let (ho, wo) = ((h + 2 - 3) / 3 + 1, (w + 2 - 3) / 3 + 1);
    let total = n * m * ho * wo;
    let (x, wt, bias) = conv_data(0x5be0_cd19, n * c * h * w, m * (c / group) * 9, m);
    let words = conv_words(
        (c, h, w, m),
        (c / group, m / group),
        (3, 3, ho, wo),
        (1, 3, total),
    );
    let direct_tail = tail("graph_conv_direct3_half_tail");
    check(
        &card,
        "direct3",
        &|widths| conv_direct3_f32(target, None, widths),
        &conv(&x, &wt, &bias, total),
        &words,
        flat(total),
        &conv_variants(2),
        true,
    )
    .unwrap();
    check(
        &card,
        "direct3 with a tail",
        &|widths| conv_direct3_f32(target, Some(&direct_tail), widths),
        &with_tail(&x, &wt, &bias, total, &mut rng, m),
        &words,
        flat(total),
        &tail_widths,
        true,
    )
    .unwrap();
    // the one-row Conv: 40 channels of one row of 30, a kernel of one row of five columns at dilation 2, to 70 filters
    let (n, c, w, m, kw, dilation) = (2_u64, 40_u64, 30_u64, 70_u64, 5_u64, 2_u64);
    let wo = w - (kw - 1) * dilation;
    let total = n * m * wo;
    let (x, wt, bias) = conv_data(0x428a_2f98, n * c * w, m * c * kw, m);
    let words: Vec<u32> = [
        c, 1, w, m, c, m, 1, kw, 1, wo, 0, 0, 1, 1, 1, total, 1, dilation,
    ]
    .iter()
    .map(|v| *v as u32)
    .collect();
    check(
        &card,
        "row",
        &|widths| conv_row_f32(target, widths),
        &conv(&x, &wt, &bias, total),
        &words,
        Launch {
            threads: pointwise_threads(total, m),
            block: GRAPH_KERNEL_BLOCK,
            shared: 0,
        },
        &conv_variants(2),
        true,
    )
    .unwrap();
}

/// **The split sums answer the `binary32` kernels rounded once**: the pointwise split at every tile (70 channels in three parts of 32, 32 and
/// 6) and the matrix unit's split in its three operand classes (a 3x3 sum of 360 in three shares), each followed by its combine, alone and
/// with a tail. The parts' scratch stays `binary32`; `x` is the parts' kernel's width, the output and the tail's inputs the combine's. Every
/// one has results past ±65504, each comparison asserting its own.
///
/// **Mutation.** Read the parts' kernel's `binary16` input four bytes an element, store the combine's `binary16` output without the clamp or
/// round it toward zero, or let the combine's tail input take the output's width: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_split_sums_answer_the_binary32_kernels_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0x7137_4491);
    let tail_widths = [vec![H, H, H, H], vec![H, F, F, H], vec![F, H, H, F]];
    let combine_tail = tail("graph_conv_split_combine_half_tail");
    // the pointwise split: 70 channels to 40 filters over 5 x 7, three parts
    let (n, c, h, w, m, parts) = (2_u64, 70_u64, 5_u64, 7_u64, 40_u64, 3_u64);
    let total = n * m * h * w;
    let (x, wt, bias) = conv_data(0xb5c0_fbcf, n * c * h * w, m * c, m);
    let words = conv_words((c, h, w, m), (c, m), (1, 1, h, w), (0, 1, total));
    let tins = [
        (0..m).map(|_| rng.half(2.0)).collect(),
        with_cases((0..total).map(|_| rng.half(8.0)).collect(), false),
    ];
    for tile in PointwiseTile::ALL {
        let mut split = Split {
            x: &x,
            w: &wt,
            bias: &bias,
            tins: &[],
            bias_pointer: false,
            words: &words,
            span: pointwise_split_span(c, parts) as u32,
            parts: parts as u32,
            total: total as usize,
            launch: Launch {
                threads: parts * tile.threads(target, total, m),
                block: tile.block(target),
                shared: 0,
            },
        };
        check_split(
            &card,
            &format!("pointwise split {}", tile.label()),
            (
                &|widths| conv_pointwise_split_f32(target, tile, widths),
                &|widths| conv_split_combine_f32(target, None, widths),
            ),
            &split,
            &conv_variants(2),
            true,
        )
        .unwrap();
        split.tins = &tins;
        check_split(
            &card,
            &format!("pointwise split {} with a tail", tile.label()),
            (
                &|widths| conv_pointwise_split_f32(target, tile, widths),
                &|widths| conv_split_combine_f32(target, Some(&combine_tail), widths),
            ),
            &split,
            &tail_widths,
            true,
        )
        .unwrap();
    }
    // the matrix unit's split: 40 channels, 3x3, padding 1, to 33 filters over 6 x 8, a sum of 360 in three shares
    let (n, c, h, w, m) = (2_u64, 40_u64, 6_u64, 8_u64, 33_u64);
    let total = n * m * h * w;
    let (x, wt, bias) = conv_data(0xe9b5_dba5, n * c * h * w, m * c * 9, m);
    let words = conv_words((c, h, w, m), (c, m), (3, 3, h, w), (1, 1, total));
    let (split_k, parts) = conv_mma_split_k(c * 9, 3);
    assert!(parts > 1, "a sum of {} in {parts} shares", c * 9);
    let tins = [
        (0..m).map(|_| rng.half(2.0)).collect(),
        with_cases((0..total).map(|_| rng.half(8.0)).collect(), false),
    ];
    for operands in [
        ConvMmaOperands::HalfPair,
        ConvMmaOperands::Half,
        ConvMmaOperands::Brain,
    ] {
        let mut split = Split {
            x: &x,
            w: &wt,
            bias: &bias,
            tins: &[],
            bias_pointer: true,
            words: &words,
            span: split_k as u32,
            parts: parts as u32,
            total: total as usize,
            launch: Launch {
                threads: conv_mma_split_blocks(total, m, parts) * u64::from(CONV_MMA_BLOCK),
                block: CONV_MMA_BLOCK,
                shared: 0,
            },
        };
        check_split(
            &card,
            &format!("mma split {operands:?}"),
            (
                &|widths| conv_mma_split(target, operands, widths),
                &|widths| conv_split_combine_f32(target, None, widths),
            ),
            &split,
            &conv_variants(2),
            true,
        )
        .unwrap();
        split.tins = &tins;
        check_split(
            &card,
            &format!("mma split {operands:?} with a tail"),
            (
                &|widths| conv_mma_split(target, operands, widths),
                &|widths| conv_split_combine_f32(target, Some(&combine_tail), widths),
            ),
            &split,
            &tail_widths,
            true,
        )
        .unwrap();
    }
}

/// **The MatMuls answer the `binary32` kernel rounded once** at every mix of widths of both operands and the output: the exact kernel
/// (`a b out`), the tiled kernel and the matrix unit's in its three operand classes (`x` the right operand, `w` the left, both activations),
/// over two batches of a 70 x 40 left operand and a broadcast 40 x 75 right one. A row of the left operand in five is scaled by 256, so
/// every kernel has results past ±65504, each comparison asserting its own.
///
/// **Mutation.** Read the left operand (`w`) at `binary32` where it is stored `binary16`, step a `binary16` operand's row by four bytes an
/// element, or store a `binary16` output without the clamp or round it toward zero: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_matmuls_answer_the_binary32_kernel_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0x3956_c25b);
    let (batches, m, k, n) = (2_u64, 70_u64, 40_u64, 75_u64);
    let total = batches * m * n;
    let left: Vec<f32> = with_cases(
        (0..batches * m * k)
            .map(|i| {
                let v = rng.half(16.0);
                if (i / k) % m % 5 == 1 { v * 256.0 } else { v }
            })
            .collect(),
        true,
    );
    let right = with_cases((0..k * n).map(|_| rng.half(16.0)).collect(), false);
    let words = matmul_words(batches, m, k, n);
    let mixes = every_mix(3);
    check(
        &card,
        "matmul",
        &|widths| matmul_f32(target, None, widths),
        &[
            Operand::Act(left.clone()),
            Operand::Act(right.clone()),
            Operand::Out(total as usize),
        ],
        &words,
        flat(total),
        &mixes,
        true,
    )
    .unwrap();
    // the tiled kernels name the right operand first
    let tiled = [
        Operand::Act(right),
        Operand::Act(left),
        Operand::Out(total as usize),
    ];
    check(
        &card,
        "matmul tiled",
        &|widths| matmul_tiled_f32(target, None, widths),
        &tiled,
        &words,
        Launch {
            threads: matmul_tiled_blocks(m, n, batches) * u64::from(matmul_tiled_block()),
            block: matmul_tiled_block(),
            shared: 0,
        },
        &mixes,
        true,
    )
    .unwrap();
    for operands in [
        ConvMmaOperands::HalfPair,
        ConvMmaOperands::Half,
        ConvMmaOperands::Brain,
    ] {
        check(
            &card,
            &format!("matmul mma {operands:?}"),
            &|widths| matmul_mma(target, operands, None, widths),
            &tiled,
            &words,
            Launch {
                threads: matmul_mma_blocks(m, n, batches) * u64::from(CONV_MMA_BLOCK),
                block: CONV_MMA_BLOCK,
                shared: 0,
            },
            &mixes,
            true,
        )
        .unwrap();
    }
}

/// **The Transpose of the last two axes, the LayerNorms and the constant Pad answer the `binary32` kernel rounded once**: the Transpose of
/// three 37 x 45 matrices (partial tiles on both axes), the LayerNorm a thread a row (rows of 50) and a block a row (rows of 300, longer than
/// a block), and the constant Pad of [2, 3, 5, 7] on three axes. A LayerNorm's scale holds 60000 and the Pad's constant is -70000, so both
/// LayerNorms and the Pad have results past ±65504, each comparison asserting its own; the Transpose copies a NaN and a `-0.0`.
///
/// **Mutation.** Stage the Transpose's tile from a `binary16` input read four bytes an element, read a LayerNorm's row at `binary32` from a
/// `binary16` buffer in either of its passes, store the Pad's constant to a `binary16` output without the clamp, or round a `binary16`
/// output toward zero: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_transpose_layernorms_and_pad_answer_the_binary32_kernel_rounded_once() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0x59f1_11f1);
    // the Transpose of [3, 37, 45] to [3, 45, 37]
    let (batches, rows, columns) = (3_u64, 37_u64, 45_u64);
    let count = batches * rows * columns;
    let x = with_cases((0..count).map(|_| rng.half(16.0)).collect(), true);
    check(
        &card,
        "transpose swap",
        &|widths| transpose_swap_f32(target, widths),
        &[Operand::Act(x), Operand::Out(count as usize)],
        &[
            rows as u32,
            columns as u32,
            columns.div_ceil(32) as u32,
            rows.div_ceil(32) as u32,
        ],
        flat(transpose_swap_threads(batches, rows, columns)),
        &variants(2),
        false,
    )
    .unwrap();
    // the LayerNorms: a scale of 60000 on one element in four, a bias
    let layernorm = |rows: u64, n: u64, rng: &mut Rng| {
        let x = with_cases((0..rows * n).map(|_| rng.half(4.0)).collect(), true);
        let scale: Vec<f32> = (0..n)
            .map(|i| if i % 4 == 1 { 60000.0 } else { rng.unit() })
            .collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        vec![
            Operand::Act(x),
            raw_f32(&scale),
            raw_f32(&bias),
            Operand::Out((rows * n) as usize),
        ]
    };
    let (rows, n) = (12_u64, 50_u64);
    check(
        &card,
        "layernorm",
        &|widths| layernorm_f32(target, widths),
        &layernorm(rows, n, &mut rng),
        &[n as u32, rows as u32, 1.0e-5_f32.to_bits(), 1],
        flat(rows),
        &variants(2),
        true,
    )
    .unwrap();
    let (rows, n) = (5_u64, 300_u64);
    check(
        &card,
        "layernorm rows",
        &|widths| layernorm_rows_f32(target, widths),
        &layernorm(rows, n, &mut rng),
        &[n as u32, rows as u32, 1.0e-5_f32.to_bits(), 1],
        Launch {
            threads: rows * u64::from(GRAPH_KERNEL_BLOCK),
            block: GRAPH_KERNEL_BLOCK,
            shared: layernorm_rows_shared_bytes(n) as u32,
        },
        &variants(2),
        true,
    )
    .unwrap();
    // the constant Pad: [2, 3, 5, 7] with [0, 1, 2, 1] before and [0, 2, 1, 3] after, the constant -70000
    let (in_dims, before) = ([2_u64, 3, 5, 7], [0_u64, 1, 2, 1]);
    let out_dims = [2_u64, 6, 8, 11];
    let x = with_cases((0..210).map(|_| rng.half(16.0)).collect(), true);
    let (offsets, masks) = pad_constant_tables(&in_dims, &before, &out_dims).unwrap();
    let (d, total) = gather_words(&out_dims).unwrap();
    let mut operands = vec![Operand::Act(x), Operand::Out(total as usize)];
    operands.extend(offsets.iter().chain(&masks).map(|table| raw_u32(table)));
    check(
        &card,
        "pad",
        &|widths| pad_f32(target, widths),
        &operands,
        &[d[0], d[1], d[2], total, (-70000.0_f32).to_bits()],
        flat(u64::from(total)),
        &variants(2),
        true,
    )
    .unwrap();
}

/// A stage's operands with infinities and NaNs among finite values: `values` with `+inf`, `-inf`, a NaN and a `-0.0` at four places a
/// fifth of it apart, each beside finite values.
fn with_non_finite(mut values: Vec<f32>) -> Vec<f32> {
    let stride = (values.len() / 5).max(1);
    for (at, case) in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.0]
        .iter()
        .enumerate()
    {
        let place = (at * stride + 5) % values.len();
        values[place] = *case;
    }
    values
}

/// Weights of `filters` filters with an infinity of each sign in the second filter and a NaN in the last: the other filters' outputs stay
/// finite wherever their inputs are.
fn weights_non_finite(mut w: Vec<f32>, filters: usize) -> Vec<f32> {
    let per = w.len() / filters;
    w[per + 1] = f32::INFINITY;
    w[per + 2] = f32::NEG_INFINITY;
    w[(filters - 1) * per] = f32::NAN;
    w
}

/// **The kernels that stage their operands a stage ahead carry infinities and NaNs as the `binary32` kernel does**: a `binary16` operand
/// is staged from a register of its own (the matrix unit's rounds it into its terms in `binary16`: `hi` the value clamped to ±65504, `lo` its
/// remainder, an infinity's remainder the infinity, a NaN's a NaN), so a `+inf`, a `-inf` and a NaN in the input (and in a MatMul's left
/// operand), and in the weights, answer the `binary32` kernel's bits on the same values (a NaN's bits too), the finite outputs beside them included: the matrix
/// unit's Conv on every tile, its split and its MatMul in their three operand classes, every pointwise tile, the tiled 3x3 at every row the
/// target names, the tiled MatMul.
///
/// **Mutation.** Drop the remainder term of a `binary16` operand (an infinity then answers `±inf` where the `binary32` kernel answers a NaN
/// or the other way), clamp a `binary16` operand without its NaN keeping, or stage a raw register before its load lands: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::too_many_lines)]
fn the_staged_kernels_carry_infinities_and_nans_as_the_binary32_kernel() {
    STRICT_NAN.set(true);
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let operand_classes = [
        ConvMmaOperands::HalfPair,
        ConvMmaOperands::Half,
        ConvMmaOperands::Brain,
    ];
    let conv = |x: &[f32], wt: &[f32], bias: &[f32], total: u64| {
        vec![
            Operand::Act(x.to_vec()),
            raw_f32(wt),
            raw_f32(bias),
            Operand::Out(total as usize),
        ]
    };
    // the matrix unit's Conv: 17 channels, 3x3, padding 1, to 33 filters over 10 x 12, every tile
    let (n, c, h, w, m) = (2_u64, 17_u64, 10_u64, 12_u64, 33_u64);
    let total = n * m * h * w;
    let (x, wt, bias) = conv_data(0x0bad_cafe, n * c * h * w, m * c * 9, m);
    let (x, wt) = (with_non_finite(x), weights_non_finite(wt, m as usize));
    let words = conv_words((c, h, w, m), (c, m), (3, 3, h, w), (1, 1, total));
    for operands in operand_classes {
        for tile in CONV_MMA_TILES {
            check(
                &card,
                &format!("non-finite mma {operands:?} {tile:?}"),
                &|widths| conv_mma(target, operands, tile, None, widths),
                &conv(&x, &wt, &bias, total),
                &words,
                Launch {
                    threads: conv_mma_threads(total, m, tile),
                    block: CONV_MMA_BLOCK,
                    shared: 0,
                },
                &conv_variants(2),
                false,
            )
            .unwrap();
        }
        // its split: the same Conv's sum of 153 in shares of 64
        let (split_k, parts) = conv_mma_split_k(c * 9, 3);
        check_split(
            &card,
            &format!("non-finite mma split {operands:?}"),
            (
                &|widths| conv_mma_split(target, operands, widths),
                &|widths| conv_split_combine_f32(target, None, widths),
            ),
            &Split {
                x: &x,
                w: &wt,
                bias: &bias,
                tins: &[],
                bias_pointer: true,
                words: &words,
                span: split_k as u32,
                parts: parts as u32,
                total: total as usize,
                launch: Launch {
                    threads: conv_mma_split_blocks(total, m, parts) * u64::from(CONV_MMA_BLOCK),
                    block: CONV_MMA_BLOCK,
                    shared: 0,
                },
            },
            &conv_variants(2),
            false,
        )
        .unwrap();
    }
    // the tiled 3x3, every row the target names at both strides
    let mut tiles: Vec<Tile3> = Vec::new();
    for row in conv_tile3_rows(target) {
        for stride in [1, 2] {
            let tile = Tile3 { stride, ..row };
            if !tiles.contains(&tile) {
                tiles.push(tile);
            }
        }
    }
    for tile in tiles {
        let s = u64::from(tile.stride);
        let (ho, wo) = ((h + 2 - 3) / s + 1, (w + 2 - 3) / s + 1);
        let total = n * m * ho * wo;
        check(
            &card,
            &format!("non-finite tile3 {tile:?}"),
            &|widths| conv_tile3_f32(target, tile, None, widths),
            &conv(&x, &wt, &bias, total),
            &conv_words((c, h, w, m), (c, m), (3, 3, ho, wo), (1, s, total)),
            Launch {
                threads: conv_tile3_threads(tile, n, m, ho, wo),
                block: GRAPH_KERNEL_BLOCK,
                shared: 0,
            },
            &conv_variants(2),
            false,
        )
        .unwrap();
    }
    // the pointwise Conv, every tile: 37 channels to 70 filters over 7 x 9
    let (c, h, w, m) = (37_u64, 7_u64, 9_u64, 70_u64);
    let total = n * m * h * w;
    let (x, wt, bias) = conv_data(0xfeed_f00d, n * c * h * w, m * c, m);
    let (x, wt) = (with_non_finite(x), weights_non_finite(wt, m as usize));
    for tile in PointwiseTile::ALL {
        check(
            &card,
            &format!("non-finite pointwise {}", tile.label()),
            &|widths| conv_pointwise_f32(target, tile, None, widths),
            &conv(&x, &wt, &bias, total),
            &conv_words((c, h, w, m), (c, m), (1, 1, h, w), (0, 1, total)),
            Launch {
                threads: tile.threads(target, total, m),
                block: tile.block(target),
                shared: 0,
            },
            &conv_variants(2),
            false,
        )
        .unwrap();
    }
    // the MatMuls of both operands: two batches of a 70 x 40 left operand and a broadcast 40 x 75 right one, at every mix of widths
    let mut rng = Rng(0x5eed_1e55);
    let (batches, m, k, n) = (2_u64, 70_u64, 40_u64, 75_u64);
    let total = batches * m * n;
    let left = with_non_finite((0..batches * m * k).map(|_| rng.half(16.0)).collect());
    let right = with_non_finite((0..k * n).map(|_| rng.half(16.0)).collect());
    let tiled = [
        Operand::Act(right),
        Operand::Act(left),
        Operand::Out(total as usize),
    ];
    let words = matmul_words(batches, m, k, n);
    check(
        &card,
        "non-finite matmul tiled",
        &|widths| matmul_tiled_f32(target, None, widths),
        &tiled,
        &words,
        Launch {
            threads: matmul_tiled_blocks(m, n, batches) * u64::from(matmul_tiled_block()),
            block: matmul_tiled_block(),
            shared: 0,
        },
        &every_mix(3),
        false,
    )
    .unwrap();
    for operands in operand_classes {
        check(
            &card,
            &format!("non-finite matmul mma {operands:?}"),
            &|widths| matmul_mma(target, operands, None, widths),
            &tiled,
            &words,
            Launch {
                threads: matmul_mma_blocks(m, n, batches) * u64::from(CONV_MMA_BLOCK),
                block: CONV_MMA_BLOCK,
                shared: 0,
            },
            &every_mix(3),
            false,
        )
        .unwrap();
    }
}

/// Values `binary16` holds exactly, all of one sign: `sign` times `count` magnitudes in `[1/64, 4]`.
fn one_signed(rng: &mut Rng, count: usize, sign: f32) -> Vec<f32> {
    (0..count)
        .map(|_| sign * (rng.half(4.0).abs() + 1.0 / 64.0))
        .collect()
}

/// Holds that every planted `(row, column)` of the `binary32` kernel's output `want` (rows of `columns`) is a zero, and returns their bits.
fn planted_zeros(label: &str, want: &[u8], columns: usize, planted: &[(usize, usize)]) -> Vec<u32> {
    planted
        .iter()
        .map(|(row, column)| {
            let at = 4 * (row * columns + column);
            let bits = u32::from_le_bytes(want[at..at + 4].try_into().unwrap());
            assert_eq!(
                bits & 0x7fff_ffff,
                0,
                "{label}: ({row}, {column}) is {bits:08x}, not a zero"
            );
            bits
        })
        .collect()
}

/// **The lean road of the half pairs answers the full road's signed zeros**: a `binary16` input whose stage's remainders are all `+0`
/// skips the products `x_lo * w_hi`, which is the same bits only if the matrix unit answers an accumulator of `+0` plus products that are
/// all zeros as the full road's order does. Planted: an input column (a MatMul's) or pixel (a 1x1 Conv's, no bias) all `+0` and another all
/// `-0`, against a weight row of all negative and one of all positive values, each held exactly by `binary16` (`w_lo = +0`) and, for the
/// Conv, also not (`w_lo` of either sign): every such output's exact sum is a zero of a sign the order of its products decides. Every
/// input is finite, so every stage takes the lean road; the `binary32` kernel takes the full road on the same values. Each output is
/// compared by its bits, the sign of a zero included, and the planted ones are asserted zeros.
///
/// **Mutation.** Let the lean road skip a product whose terms are not all zeros (the remainder of the weights), or add the products in
/// another order: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::too_many_lines)]
fn the_lean_road_answers_the_full_roads_signed_zeros() {
    STRICT_NAN.set(true);
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card);
    let mut rng = Rng(0x0005_1e0e);
    // the MatMul: a 16 x 64 left operand, a 64 x 40 right one; columns 3 (+0) and 7 (-0) of the right one, rows 2 (negative) and 5
    // (positive) of the left
    let (m, k, n) = (16_usize, 64_usize, 40_usize);
    let mut left: Vec<f32> = (0..m * k).map(|_| rng.half(4.0)).collect();
    left[2 * k..3 * k].copy_from_slice(&one_signed(&mut rng, k, -1.0));
    left[5 * k..6 * k].copy_from_slice(&one_signed(&mut rng, k, 1.0));
    let mut right: Vec<f32> = (0..k * n).map(|_| rng.half(4.0)).collect();
    for row in 0..k {
        right[row * n + 3] = 0.0;
        right[row * n + 7] = -0.0;
    }
    let operands = [Operand::Act(right), Operand::Act(left), Operand::Out(m * n)];
    let words = matmul_words(1, m as u64, k as u64, n as u64);
    let launch = Launch {
        threads: matmul_mma_blocks(m as u64, n as u64, 1) * u64::from(CONV_MMA_BLOCK),
        block: CONV_MMA_BLOCK,
        shared: 0,
    };
    let build = |widths: &[Stored]| matmul_mma(target, ConvMmaOperands::HalfPair, None, widths);
    let wide = run(
        &card,
        build(&[]).unwrap(),
        &operands,
        &[F, F, F],
        &words,
        launch,
    )
    .unwrap();
    let zeros = planted_zeros("matmul", &wide, n, &[(2, 3), (2, 7), (5, 3), (5, 7)]);
    println!("matmul mma: the full road's planted zeros {zeros:08x?}");
    check(
        &card,
        "signed zeros matmul mma",
        &build,
        &operands,
        &words,
        launch,
        &[vec![H, F, F], vec![H, H, F], vec![H, F, H], vec![H, H, H]],
        false,
    )
    .unwrap();
    // the 1x1 Conv: 48 channels over 6 x 8 to 24 filters, no bias; pixels 5 (+0) and 17 (-0); filters 2 and 9 negative, 5 and 11
    // positive, the first two of each sign held by binary16 and the other two not
    let (c, h, w, filters) = (48_usize, 6_usize, 8_usize, 24_usize);
    let plane = h * w;
    let mut x: Vec<f32> = (0..c * plane).map(|_| rng.half(4.0)).collect();
    for channel in 0..c {
        x[channel * plane + 5] = 0.0;
        x[channel * plane + 17] = -0.0;
    }
    let mut weights: Vec<f32> = (0..filters * c).map(|_| rng.unit()).collect();
    weights[2 * c..3 * c].copy_from_slice(&one_signed(&mut rng, c, -1.0));
    weights[5 * c..6 * c].copy_from_slice(&one_signed(&mut rng, c, 1.0));
    for (filter, sign) in [(9, -1.0_f32), (11, 1.0)] {
        for at in 0..c {
            weights[filter * c + at] = sign * (rng.unit().abs() + 1.0 / 3.0);
        }
    }
    let total = (filters * plane) as u64;
    let mut words = conv_words(
        (c as u64, h as u64, w as u64, filters as u64),
        (c as u64, filters as u64),
        (1, 1, h as u64, w as u64),
        (0, 1, total),
    );
    words[14] = 0;
    let operands = [
        Operand::Act(x),
        raw_f32(&weights),
        raw_f32(&vec![0.0; filters]),
        Operand::Out(total as usize),
    ];
    let planted: Vec<(usize, usize)> = [2, 5, 9, 11]
        .iter()
        .flat_map(|filter| [(*filter, 5), (*filter, 17)])
        .collect();
    for tile in CONV_MMA_TILES {
        let launch = Launch {
            threads: conv_mma_threads(total, filters as u64, tile),
            block: CONV_MMA_BLOCK,
            shared: 0,
        };
        let build =
            |widths: &[Stored]| conv_mma(target, ConvMmaOperands::HalfPair, tile, None, widths);
        let wide = run(
            &card,
            build(&[]).unwrap(),
            &operands,
            &[F, F],
            &words,
            launch,
        )
        .unwrap();
        let zeros = planted_zeros(&format!("conv {tile:?}"), &wide, plane, &planted);
        println!("conv mma {tile:?}: the full road's planted zeros {zeros:08x?}");
        check(
            &card,
            &format!("signed zeros conv mma {tile:?}"),
            &build,
            &operands,
            &words,
            launch,
            &[vec![H, F], vec![H, H]],
            false,
        )
        .unwrap();
    }
}
