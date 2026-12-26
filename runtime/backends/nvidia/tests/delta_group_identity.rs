// =============================================================================
// File: delta_group_identity.rs
// Description: `delta_group_f32` (the prompt delta rule in 16-token groups on the matrix unit; steps 1 and 2a of the
//              FLA/WY design note of 2026-11-21) on the card, both roads (f16 state with f16 operands, f32 state with
//              TF32 operands): its raw outputs and final state against its host form `delta_group_reference` (the
//              same algorithm and operand roundings, sums in another order) and against the serial f32 chain on
//              random inputs of realistic magnitude; its fused norm and gate bit for bit against `delta_finish_f32`
//              and its host form over the kernel's own raw rows; prefix causality bit for bit (N tokens alone are the
//              first N rows of a 256-token launch; a launch cut at 16 equals the whole, rows and state); column parts
//              1, 2 and 4 bit for bit at the one-card and tensor-group shapes (48 heads over 16 key heads, 24 over 8,
//              12 over 4, coefficient rows padded to 16 as a rank's are); the kernel-order digests per architecture;
//              then its time against today's fused `delta_rule_chunk_f32`, the column parts' time, the solve's share
//              of a group step, and the split prompt road sm_86 and sm_89 serve with (prepare, chain, finish; sm_121a
//              serves with the fused kernel, so there the split figures are of a road it does not run). Ignored by
//              default (a GPU process on card 0); the card's own architecture.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test delta_group_identity -- --ignored --nocapture --test-threads 1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::attention::{f16_bits_to_f32, f32_to_f16_bits};
use tenta_backend_nvidia::emitter::kernels::delta_group::{
    CONV_TAPS, DeltaGroupOutput, GroupHead, delta_group_chain_f32, delta_group_chain_launch_config,
    delta_group_column_parts, delta_group_conv_f32, delta_group_conv_launch_config,
    delta_group_conv_shared_bytes, delta_group_f32, delta_group_f32_diagnostic, delta_group_finish,
    delta_group_launch_config, delta_group_prepare, delta_group_products_f32,
    delta_group_products_launch_config, delta_group_record_bytes, delta_group_reference, round_f16,
    round_tf32,
};
use tenta_backend_nvidia::emitter::kernels::recurrence::{
    OutputGate, PageStride, StateFormat, conv_chunk_launch_config, conv_commit_launch_config,
    conv_silu_chunk_f32, conv_window_commit_f32, delta_chain_launch_config, delta_finish_f32,
    delta_finish_launch_config, delta_launch_config, delta_prepare_f32,
    delta_prepare_launch_config, delta_rule_chain_f32_in, delta_rule_chunk_f32_in,
};
use tenta_backend_nvidia::kernel::Target;

const W: usize = 128;
const EPS: f32 = 1e-6;
const ROADS: [StateFormat; 2] = [StateFormat::F16, StateFormat::F32];

/// A rank's recurrent geometry: value heads, key heads and the coefficient rows' stride (padded to whole 16-row tiles
/// on a tensor group's rank, `coefficient_rows` in the engine).
#[derive(Clone, Copy, Debug)]
struct Shape {
    vh: usize,
    kh: usize,
    coef: usize,
}

impl Shape {
    const fn channels(self) -> usize {
        (2 * self.kh + self.vh) * W
    }
}

/// One card of the 27B, a rank of a group of two, a rank of a group of four.
const ONE_CARD: Shape = Shape {
    vh: 48,
    kh: 16,
    coef: 48,
};
const TP2: Shape = Shape {
    vh: 24,
    kh: 8,
    coef: 32,
};
const TP4: Shape = Shape {
    vh: 12,
    kh: 4,
    coef: 16,
};
const SHAPES: [Shape; 3] = [ONE_CARD, TP2, TP4];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

/// One launch's host inputs: `seats` seats of `tokens` rows, a state in `format` at scattered slots.
#[derive(Clone)]
struct Inputs {
    shape: Shape,
    format: StateFormat,
    seats: usize,
    tokens: usize,
    conv_out: Vec<f32>,
    z: Vec<f32>,
    norm: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    /// `[slot][value head][key][value]`, values of the stored format
    state: Vec<f32>,
    slots: Vec<u32>,
}

fn inputs(shape: Shape, format: StateFormat, seats: usize, tokens: usize, seed: u64) -> Inputs {
    let mut rng = Rng(seed);
    let m = seats * tokens;
    let ch = shape.channels();
    // the streams after the convolution and its SiLU: of the order of one; values a little smaller
    let conv_out: Vec<f32> = (0..m * ch)
        .map(|i| {
            if i % ch >= 2 * shape.kh * W {
                rng.unit(0.8)
            } else {
                rng.unit(1.5)
            }
        })
        .collect();
    let z: Vec<f32> = (0..m * shape.vh * W).map(|_| rng.unit(3.0)).collect();
    let norm: Vec<f32> = (0..W).map(|_| 1.0 + rng.unit(0.3)).collect();
    // the padded coefficient columns hold values the kernel must not read
    let alpha: Vec<f32> = (0..m * shape.coef).map(|_| rng.unit(3.0)).collect();
    let beta: Vec<f32> = (0..m * shape.coef).map(|_| rng.unit(3.0)).collect();
    let dt_bias: Vec<f32> = (0..shape.vh).map(|_| rng.unit(1.0)).collect();
    // decays from almost none to strong, as the 27B's heads have
    let a: Vec<f32> = (0..shape.vh)
        .map(|h| match h % 4 {
            0 => -0.02,
            1 => -0.3,
            _ => -(0.5 + 7.5 * (rng.unit(0.5) + 0.5)),
        })
        .collect();
    let slot_count = seats + 2;
    let stored = |x: f32| match format {
        StateFormat::F16 => round_f16(x),
        _ => x,
    };
    let state: Vec<f32> = (0..slot_count * shape.vh * W * W)
        .map(|_| stored(rng.unit(0.3)))
        .collect();
    let mut ids: Vec<u32> = (0..slot_count as u32).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    Inputs {
        shape,
        format,
        seats,
        tokens,
        conv_out,
        z,
        norm,
        alpha,
        beta,
        dt_bias,
        a,
        state,
        slots: ids[..seats].to_vec(),
    }
}

impl Inputs {
    /// Tokens `from..to` of every seat, over `state`.
    fn cut(&self, from: usize, to: usize, state: &[f32]) -> Inputs {
        let rows = |v: &[f32], w: usize| -> Vec<f32> {
            (0..self.seats)
                .flat_map(|seat| {
                    (from..to).flat_map(move |t| {
                        let r = seat * self.tokens + t;
                        v[r * w..(r + 1) * w].to_vec()
                    })
                })
                .collect()
        };
        let s = self.shape;
        Inputs {
            tokens: to - from,
            conv_out: rows(&self.conv_out, s.channels()),
            z: rows(&self.z, s.vh * W),
            alpha: rows(&self.alpha, s.coef),
            beta: rows(&self.beta, s.coef),
            state: state.to_vec(),
            ..self.clone()
        }
    }

    /// Seat `seat` alone, over the same state buffer and slot.
    fn seat(&self, seat: usize) -> Inputs {
        let rows =
            |v: &[f32], w: usize| v[seat * self.tokens * w..(seat + 1) * self.tokens * w].to_vec();
        let s = self.shape;
        Inputs {
            seats: 1,
            conv_out: rows(&self.conv_out, s.channels()),
            z: rows(&self.z, s.vh * W),
            alpha: rows(&self.alpha, s.coef),
            beta: rows(&self.beta, s.coef),
            slots: vec![self.slots[seat]],
            ..self.clone()
        }
    }

    /// Seat `seat`'s head `h` prepared as the kernel prepares it.
    fn head(&self, seat: usize, h: usize) -> GroupHead {
        let s = self.shape;
        let kq = h % s.kh;
        let pick = |off: usize| -> Vec<f32> {
            (0..self.tokens)
                .flat_map(|t| {
                    let r = (seat * self.tokens + t) * s.channels() + off;
                    self.conv_out[r..r + W].to_vec()
                })
                .collect()
        };
        let coef = |v: &[f32]| -> Vec<f32> {
            (0..self.tokens)
                .map(|t| v[(seat * self.tokens + t) * s.coef + h])
                .collect()
        };
        delta_group_prepare(
            &pick(kq * W),
            &pick((s.kh + kq) * W),
            &pick((2 * s.kh + h) * W),
            &coef(&self.alpha),
            &coef(&self.beta),
            self.dt_bias[h],
            self.a[h],
            EPS,
            scale(),
        )
    }

    /// Seat `seat`'s head `h` of a state buffer.
    fn head_state(&self, state: &[f32], seat: usize, h: usize) -> Vec<f32> {
        let at = (self.slots[seat] as usize * self.shape.vh + h) * W * W;
        state[at..at + W * W].to_vec()
    }

    /// Seat `seat`'s head `h` of an output-shaped buffer (`out`, `z`).
    fn head_rows(&self, rows: &[f32], seat: usize, h: usize) -> Vec<f32> {
        (0..self.tokens)
            .flat_map(|t| {
                let at = ((seat * self.tokens + t) * self.shape.vh + h) * W;
                rows[at..at + W].to_vec()
            })
            .collect()
    }
}

fn scale() -> f32 {
    1.0 / (W as f32).sqrt()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn state_bytes(format: StateFormat, v: &[f32]) -> Vec<u8> {
    match format {
        StateFormat::F16 => v
            .iter()
            .flat_map(|x| f32_to_f16_bits(*x).to_le_bytes())
            .collect(),
        _ => f32_bytes(v),
    }
}

fn state_values(format: StateFormat, bytes: &[u8]) -> Vec<f32> {
    match format {
        StateFormat::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        _ => f32s(bytes),
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

struct Loaded {
    buffers: Vec<DeviceBuffer>,
    out: DeviceBuffer,
    /// The split launch's records.
    products: DeviceBuffer,
    multiprocessors: u32,
}

fn upload(card: &Arc<Card>, inp: &Inputs) -> Loaded {
    let put = |b: Vec<u8>| {
        let buffer = card.alloc(b.len().max(16)).unwrap();
        buffer.write(&b).unwrap();
        buffer
    };
    let m = inp.seats * inp.tokens;
    let buffers = vec![
        put(f32_bytes(&inp.conv_out)),
        put(f32_bytes(&inp.z)),
        put(f32_bytes(&inp.alpha)),
        put(f32_bytes(&inp.beta)),
        put(f32_bytes(&inp.dt_bias)),
        put(f32_bytes(&inp.a)),
        put(f32_bytes(&inp.norm)),
        put(state_bytes(inp.format, &inp.state)),
        put(inp.slots.iter().flat_map(|s| s.to_le_bytes()).collect()),
    ];
    let out = card.alloc(m * inp.shape.vh * W * 4).unwrap();
    out.fill(0xff).unwrap();
    let products = card
        .alloc(
            inp.seats
                * inp.tokens.div_ceil(16)
                * inp.shape.vh
                * delta_group_record_bytes(inp.format) as usize,
        )
        .unwrap();
    products.fill(0xff).unwrap();
    Loaded {
        buffers,
        out,
        products,
        multiprocessors: card.info().multiprocessors,
    }
}

/// The group kernel (its column parts and output), or today's fused kernel (the same parameters; its launch is one
/// 128-thread block a head).
enum Kernel {
    Group(Function, u32, DeltaGroupOutput),
    Fused(Function),
    /// The state-free products, then the chain over their records.
    Split(Function, Function, u32, DeltaGroupOutput),
    /// One half of a split launch: the products (`true`) or the chain over records already written.
    Half(Box<Kernel>, bool),
}

fn launch(kernel: &Kernel, inp: &Inputs, d: &Loaded) {
    let vh = inp.shape.vh as u32;
    let seats = inp.seats as u32;
    let b = &d.buffers;
    let mut args = vec![
        Arg::Ptr(&b[0]),
        Arg::Ptr(&b[1]),
        Arg::Ptr(&b[2]),
        Arg::Ptr(&b[3]),
        Arg::Ptr(&b[4]),
        Arg::Ptr(&b[5]),
        Arg::Ptr(&b[6]),
        Arg::Ptr(&b[7]),
        Arg::Ptr(&b[8]),
        Arg::Ptr(&d.out),
    ];
    let tail = [
        Arg::U32(vh),
        Arg::U32(inp.shape.kh as u32),
        Arg::U32(seats),
        Arg::U32(inp.tokens as u32),
        Arg::U32(inp.shape.coef as u32),
        Arg::U32(EPS.to_bits()),
        Arg::U32(scale().to_bits()),
    ];
    let run = |function: &Function,
               config: tenta_backend_nvidia::kernel::LaunchConfig,
               args: &[Arg<'_>]| {
        function
            .launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                args,
                None,
            )
            .unwrap();
    };
    match kernel {
        Kernel::Group(f, parts, output) => {
            args.extend(tail);
            run(
                f,
                delta_group_launch_config(inp.format, seats, vh, *parts, *output).unwrap(),
                &args,
            );
        }
        Kernel::Fused(f) => {
            args.extend(tail);
            run(f, delta_launch_config(seats, vh, W as u32).unwrap(), &args);
        }
        Kernel::Split(products, chain, parts, output) => {
            args.push(Arg::Ptr(&d.products));
            args.extend(tail);
            let groups = inp.tokens.div_ceil(16) as u32;
            run(
                products,
                delta_group_products_launch_config(
                    inp.format,
                    seats,
                    vh,
                    groups,
                    d.multiprocessors,
                )
                .unwrap(),
                &args,
            );
            run(
                chain,
                delta_group_chain_launch_config(inp.format, seats, vh, *parts, *output).unwrap(),
                &args,
            );
        }
        Kernel::Half(split, first) => {
            let Kernel::Split(products, chain, parts, output) = &**split else {
                panic!("a half of a split launch")
            };
            args.push(Arg::Ptr(&d.products));
            args.extend(tail);
            if *first {
                let groups = inp.tokens.div_ceil(16) as u32;
                run(
                    products,
                    delta_group_products_launch_config(
                        inp.format,
                        seats,
                        vh,
                        groups,
                        d.multiprocessors,
                    )
                    .unwrap(),
                    &args,
                );
            } else {
                run(
                    chain,
                    delta_group_chain_launch_config(inp.format, seats, vh, *parts, *output)
                        .unwrap(),
                    &args,
                );
            }
        }
    }
}

/// `delta_finish_f32` over `d.out` in place (the raw rows to the final ones).
fn finish_on_card(finish: &Function, inp: &Inputs, d: &Loaded) {
    let rows = (inp.seats * inp.tokens) as u32;
    let vh = inp.shape.vh as u32;
    let f = delta_finish_launch_config(rows, vh, W as u32).unwrap();
    finish
        .launch(
            f.grid,
            f.block,
            f.dynamic_shared_bytes,
            &[
                Arg::Ptr(&d.buffers[1]),
                Arg::Ptr(&d.buffers[6]),
                Arg::Ptr(&d.out),
                Arg::U32(vh),
                Arg::U32(EPS.to_bits()),
            ],
            None,
        )
        .unwrap();
}

fn read_back(card: &Arc<Card>, inp: &Inputs, d: &Loaded) -> (Vec<f32>, Vec<f32>) {
    card.synchronize().unwrap();
    let mut out = vec![0u8; d.out.len()];
    d.out.read(&mut out).unwrap();
    let mut state = vec![0u8; inp.state.len() * inp.format.bytes() as usize];
    d.buffers[7].read(&mut state).unwrap();
    (f32s(&out), state_values(inp.format, &state))
}

/// One launch: the outputs and the whole state buffer.
fn run(card: &Arc<Card>, kernel: &Kernel, inp: &Inputs) -> (Vec<f32>, Vec<f32>) {
    let d = upload(card, inp);
    launch(kernel, inp, &d);
    read_back(card, inp, &d)
}

fn load(card: &Arc<Card>, kernel: &PtxKernel) -> Function {
    let module = card.load_ptx(kernel.image.text()).unwrap();
    let function = module.function(&kernel.descriptor.name).unwrap();
    let at = function.attributes().unwrap();
    eprintln!(
        "{}: {} registers, {} local bytes, {} static shared bytes, {} dynamic shared bytes",
        kernel.descriptor.name,
        at.registers,
        at.local_bytes,
        at.static_shared_bytes,
        kernel.descriptor.bounds.max_dynamic_shared_bytes
    );
    // no road spills: the TF32 road's `.minnctapersm 1` exists for this
    assert_eq!(at.local_bytes, 0, "{} spills", kernel.descriptor.name);
    function
}

fn open() -> Arc<Card> {
    Driver::load()
        .expect("libcuda loads")
        .open(0)
        .expect("open")
}

/// **The card's own architecture**: the group kernel is held to its host form and to today's kernels of the same
/// architecture; nothing is compared across architectures (their matrix units' sums differ).
fn target_of(card: &Card) -> Target {
    match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 6) => Target::Sm86,
        (8, 9) => Target::Sm89,
        other => panic!("no kernels for compute capability {other:?}"),
    }
}

fn group_kernel(
    card: &Arc<Card>,
    format: StateFormat,
    parts: u32,
    output: DeltaGroupOutput,
) -> Kernel {
    Kernel::Group(
        load(
            card,
            &delta_group_f32(
                target_of(card),
                W as u32,
                format,
                output,
                OutputGate::Silu,
                PageStride::Packed,
            )
            .unwrap(),
        ),
        parts,
        output,
    )
}

fn finish_kernel(card: &Arc<Card>) -> Function {
    load(
        card,
        &delta_finish_f32(target_of(card), W as u32, OutputGate::Silu).unwrap(),
    )
}

/// The serial chain in `f32` (the decode kernel's order, the state never rounded): the reference of the design
/// note's precision table.
fn serial(h: &GroupHead, state: &mut [f32]) -> Vec<f32> {
    let n = h.beta.len();
    let mut out = vec![0f32; n * W];
    let mut read = vec![0f32; W];
    for t in 0..n {
        let decay = h.log_decay[t].exp();
        let (q, k, v) = (&h.qn[t * W..][..W], &h.kn[t * W..][..W], &h.v[t * W..][..W]);
        read.iter_mut().for_each(|r| *r = 0.0);
        for i in 0..W {
            for j in 0..W {
                state[i * W + j] *= decay;
                read[j] += state[i * W + j] * k[i];
            }
        }
        let corr: Vec<f32> = (0..W).map(|j| h.beta[t] * (v[j] - read[j])).collect();
        let o = &mut out[t * W..][..W];
        for i in 0..W {
            for j in 0..W {
                state[i * W + j] += k[i] * corr[j];
                o[j] += state[i * W + j] * q[i];
            }
        }
    }
    out
}

/// Relative L2 error of each token's row: (mean, max).
fn row_errors(reference: &[f32], got: &[f32]) -> (f64, f64) {
    let n = reference.len() / W;
    let e: Vec<f64> = (0..n)
        .map(|t| {
            let (a, b) = (&reference[t * W..][..W], &got[t * W..][..W]);
            let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
            let den: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum();
            (num / den.max(1e-30)).sqrt()
        })
        .collect();
    (
        e.iter().sum::<f64>() / n as f64,
        e.iter().copied().fold(0.0, f64::max),
    )
}

fn relative(reference: &[f32], got: &[f32]) -> f64 {
    let num: f64 = reference
        .iter()
        .zip(got)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum();
    let den: f64 = reference.iter().map(|x| f64::from(*x).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// FNV-1a of the values' bits (little-endian bytes).
fn fnv(values: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The kernel's raw rows and final state against its host form and the serial chain (one card's shape, both roads),
/// and its final rows bit for bit against `delta_finish_f32` and the host's `delta_group_finish` over those raw rows.
/// **A NaN alpha or `dt_bias` reaches its own head's outputs and state, and nothing else** (the softplus's `ln` had
/// rebuilt a finite number from a NaN's bits and the threshold's ordered compare picked it, so a poisoned head decayed
/// by a plausible factor). Seat 1's alpha of head 5 at token 3 is NaN: that seat's head-5 outputs from token 3 on and
/// its head-5 state are NaN (its earlier outputs share the token's 16-token group and are not held). Head 9's `dt_bias` is NaN: every row's head-9
/// outputs and every seat's head-9 state are NaN. Every other output and state word is the clean run's bits.
///
/// **Mutation caught:** the NaN guard of `emit_ln` dropped.
#[test]
#[ignore = "opens card 0"]
fn a_nan_alpha_or_dt_bias_reaches_its_heads_outputs_and_state_alone() {
    let card = open();
    for format in ROADS {
        let kernel = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        let (shape, seats, tokens) = (ONE_CARD, 2usize, 37usize);
        let clean = inputs(shape, format, seats, tokens, 0x0a11_ba5e);
        let mut poisoned = clean.clone();
        poisoned.alpha[(tokens + 3) * shape.coef + 5] = f32::NAN;
        poisoned.dt_bias[9] = f32::NAN;
        let (clean_out, clean_state) = run(&card, &kernel, &clean);
        let (out, state) = run(&card, &kernel, &poisoned);
        let vh = shape.vh;
        for row in 0..seats * tokens {
            let (seat, token) = (row / tokens, row % tokens);
            for head in 0..vh {
                let span = (row * vh + head) * W..(row * vh + head + 1) * W;
                if head == 9 || (head == 5 && seat == 1 && token >= 3) {
                    assert!(
                        out[span].iter().all(|x| x.is_nan()),
                        "{format:?}: output row {row} head {head} holds a number"
                    );
                } else if !(head == 5 && seat == 1) {
                    assert_eq!(
                        bits(&out[span.clone()]),
                        bits(&clean_out[span]),
                        "{format:?}: output row {row} head {head}"
                    );
                }
            }
        }
        let per_head = W * W;
        for (i, value) in state.iter().enumerate() {
            let (slot, head) = (i / (vh * per_head), (i / per_head) % vh);
            let seated = (0..seats).find(|seat| clean.slots[*seat] as usize == slot);
            if seated.is_some() && (head == 9 || (head == 5 && seated == Some(1))) {
                assert!(
                    value.is_nan(),
                    "{format:?}: state slot {slot} head {head} word {i} is a number"
                );
            } else {
                assert_eq!(
                    value.to_bits(),
                    clean_state[i].to_bits(),
                    "{format:?}: state slot {slot} head {head} word {i}"
                );
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn delta_group_matches_its_host_form_and_the_serial_chain() {
    let card = open();
    let finish = finish_kernel(&card);
    for format in ROADS {
        let raw = group_kernel(&card, format, 1, DeltaGroupOutput::Raw);
        let fused = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        for (seats, tokens, seed) in [(1usize, 1024usize, 11u64), (2, 333, 12)] {
            let inp = inputs(ONE_CARD, format, seats, tokens, seed);
            let (out, state) = run(&card, &raw, &inp);
            assert!(out.iter().all(|x| x.is_finite()), "a row with no number");
            // the fused norm and gate: the same bits as delta_finish_f32 over the raw rows, and as its host form
            let (final_rows, final_state) = run(&card, &fused, &inp);
            assert_eq!(
                bits(&final_state),
                bits(&state),
                "{format:?}: the state moved with the output"
            );
            let d = upload(&card, &inp);
            launch(&raw, &inp, &d);
            finish_on_card(&finish, &inp, &d);
            let (finished, _) = read_back(&card, &inp, &d);
            assert!(final_rows.iter().all(|x| x.is_finite()));
            assert_eq!(
                bits(&final_rows),
                bits(&finished),
                "{format:?}: the fused norm and gate are not delta_finish_f32's bits"
            );
            let host_finished = delta_group_finish(&out, &inp.z, &inp.norm, EPS, OutputGate::Silu);
            assert_eq!(
                bits(&final_rows),
                bits(&host_finished),
                "{format:?}: the fused norm and gate are not their host form's bits"
            );
            let vh = ONE_CARD.vh;
            let rows: Vec<(f64, f64, f64, f64, f64)> = std::thread::scope(|scope| {
                let jobs: Vec<_> = (0..seats * vh)
                    .map(|i| {
                        let (inp, out, state) = (&inp, &out, &state);
                        scope.spawn(move || {
                            let (seat, h) = (i / vh, i % vh);
                            let head = inp.head(seat, h);
                            let mut s_host = inp.head_state(&inp.state, seat, h);
                            let mut s_serial = s_host.clone();
                            let host = delta_group_reference(&head, &mut s_host, format);
                            let chain = serial(&head, &mut s_serial);
                            let got = inp.head_rows(out, seat, h);
                            let s_got = inp.head_state(state, seat, h);
                            let (mean, max) = row_errors(&host, &got);
                            let (chain_mean, _) = row_errors(&chain, &got);
                            (
                                mean,
                                max,
                                relative(&s_host, &s_got),
                                chain_mean,
                                relative(&s_serial, &s_got),
                            )
                        })
                    })
                    .collect();
                jobs.into_iter().map(|j| j.join().unwrap()).collect()
            });
            let count = rows.len() as f64;
            let mean = rows.iter().map(|r| r.0).sum::<f64>() / count;
            let max = rows.iter().map(|r| r.1).fold(0.0, f64::max);
            let state_err = rows.iter().map(|r| r.2).fold(0.0, f64::max);
            let chain_mean = rows.iter().map(|r| r.3).sum::<f64>() / count;
            let chain_state = rows.iter().map(|r| r.4).fold(0.0, f64::max);
            eprintln!(
                "{format:?} state, seats={seats} tokens={tokens}: against the host form mean {mean:.2e}, max {max:.2e}, final state (worst head) {state_err:.2e}; against the serial f32 chain mean {chain_mean:.2e}, final state (worst head) {chain_state:.2e}; the fused norm and gate bit for bit delta_finish_f32's and the host's"
            );
            assert!(
                mean < 1e-4 && state_err < 1e-3,
                "the kernel is not its host form"
            );
            // and the recurrence itself, which the host form could share a mistake with: the probe's f16 road sits at
            // about 8e-4 on these inputs, its TF32 road below
            assert!(
                chain_mean < 2e-3 && chain_state < 2e-3,
                "the kernel is not the serial chain's recurrence"
            );
        }
    }
}

/// One group, so the state at its start is the same on both sides: the rows then differ only by the products' sums,
/// and the state after it by an f16 rounding flip of nearly the same `f32` value (where the update cancels to a small
/// value, a flip is many of its own units but never more than one of the largest values'); over an `f32` state the
/// state differs by the products' sums alone.
#[test]
#[ignore = "opens card 0"]
fn one_group_differs_from_its_host_form_by_accumulation_order_alone() {
    let card = open();
    for format in ROADS {
        let kernel = group_kernel(&card, format, 1, DeltaGroupOutput::Raw);
        let inp = inputs(ONE_CARD, format, 1, 16, 41);
        let (out, state) = run(&card, &kernel, &inp);
        let (mut mean, mut max, mut differ, mut worst, mut at_value, mut scale_of) =
            (0f64, 0f64, 0usize, 0f32, 0f32, 0f32);
        let vh = ONE_CARD.vh;
        for h in 0..vh {
            let head = inp.head(0, h);
            let mut s_host = inp.head_state(&inp.state, 0, h);
            let host = delta_group_reference(&head, &mut s_host, format);
            let (m, x) = row_errors(&host, &inp.head_rows(&out, 0, h));
            mean += m / vh as f64;
            max = max.max(x);
            let s_got = inp.head_state(&state, 0, h);
            scale_of = s_host.iter().fold(scale_of, |m, v| m.max(v.abs()));
            for (want, got) in s_host.iter().zip(&s_got) {
                if want.to_bits() != got.to_bits() {
                    differ += 1;
                    if (want - got).abs() > worst {
                        worst = (want - got).abs();
                        at_value = *want;
                    }
                }
            }
        }
        eprintln!(
            "{format:?} state, one group: rows against the host form mean {mean:.2e}, max {max:.2e}; state values differing {differ} of {}, the largest by {worst:.2e} (at a value of {at_value:.3e}; the largest state value {scale_of:.3e})",
            vh * W * W
        );
        // a rounding flip of one f16 value: at most one unit in the last place of the largest values (2^-11
        // relative); an `f32` state's sums differ by far less
        assert!(mean < 1e-5 && worst <= scale_of / 2048.0);
    }
}

#[test]
#[ignore = "opens card 0"]
fn delta_group_is_prefix_causal_bit_for_bit() {
    let card = open();
    for format in ROADS {
        let kernel = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        let whole = inputs(ONE_CARD, format, 2, 256, 21);
        let (whole_out, whole_state) = run(&card, &kernel, &whole);
        // the comparisons below are bit for bit, so they must compare written values: every row finite and the
        // state moved
        assert!(
            whole_out.iter().all(|x| x.is_finite()),
            "an unwritten or non-finite row"
        );
        assert_ne!(
            bits(&whole_state),
            bits(&whole.state),
            "the state was not written"
        );
        let inner = ONE_CARD.vh * W;
        for n in [1usize, 2, 15, 16, 17, 31, 33] {
            let part = whole.cut(0, n, &whole.state);
            let (out, _) = run(&card, &kernel, &part);
            for seat in 0..2 {
                let a = &whole_out[seat * 256 * inner..][..n * inner];
                let b = &out[seat * n * inner..][..n * inner];
                assert_eq!(
                    bits(a),
                    bits(b),
                    "{format:?}, {n} tokens alone, seat {seat}: not the first rows of 256"
                );
            }
        }
        for cut in [16usize, 32, 128, 240] {
            let first = whole.cut(0, cut, &whole.state);
            let (out1, state1) = run(&card, &kernel, &first);
            let second = whole.cut(cut, 256, &state1);
            let (out2, state2) = run(&card, &kernel, &second);
            for seat in 0..2 {
                let a = &whole_out[seat * 256 * inner..][..256 * inner];
                let b1 = &out1[seat * cut * inner..][..cut * inner];
                let b2 = &out2[seat * (256 - cut) * inner..][..(256 - cut) * inner];
                let joined: Vec<u32> = b1.iter().chain(b2).map(|x| x.to_bits()).collect();
                assert_eq!(
                    joined,
                    bits(a),
                    "{format:?}, cut at {cut}, seat {seat}: rows"
                );
            }
            assert_eq!(
                bits(&state2),
                bits(&whole_state),
                "{format:?}, cut at {cut}: state"
            );
        }
        eprintln!(
            "{format:?} state: 1, 2, 15, 16, 17, 31, 33 tokens alone are the first rows of the 256-token launch, and cuts at 16, 32, 128 and 240 equal the whole launch, rows and state, bit for bit (final outputs)"
        );
    }
}

/// **Column parts move no bit**, at the one-card shape and a tensor group's rank shapes: parts 1, 2 and 4 give the
/// same raw rows and state, and parts 4's raw rows through `delta_finish_f32` the one part's fused final rows. Two
/// seats of 100 tokens (a short last group).
#[test]
#[ignore = "opens card 0"]
fn column_parts_move_no_bit_at_every_shape() {
    let card = open();
    let finish = finish_kernel(&card);
    for format in ROADS {
        let fused = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        let raws: Vec<Kernel> = [1, 2, 4]
            .into_iter()
            .map(|parts| group_kernel(&card, format, parts, DeltaGroupOutput::Raw))
            .collect();
        for shape in SHAPES {
            let inp = inputs(shape, format, 2, 100, 51);
            let (one_out, one_state) = run(&card, &raws[0], &inp);
            assert!(one_out.iter().all(|x| x.is_finite()));
            assert_ne!(
                bits(&one_state),
                bits(&inp.state),
                "the state was not written"
            );
            for (kernel, parts) in raws.iter().zip([1, 2, 4]).skip(1) {
                let (out, state) = run(&card, kernel, &inp);
                assert_eq!(
                    bits(&out),
                    bits(&one_out),
                    "{format:?} {shape:?}: {parts} parts' rows"
                );
                assert_eq!(
                    bits(&state),
                    bits(&one_state),
                    "{format:?} {shape:?}: {parts} parts' state"
                );
            }
            let (final_rows, _) = run(&card, &fused, &inp);
            let d = upload(&card, &inp);
            launch(&raws[2], &inp, &d);
            finish_on_card(&finish, &inp, &d);
            let (finished, _) = read_back(&card, &inp, &d);
            assert_eq!(
                bits(&final_rows),
                bits(&finished),
                "{format:?} {shape:?}: four parts and delta_finish_f32 against the fused kernel"
            );
            // and the rank's rows hold the host form (the key head and coefficient mapping)
            let (mean, _) = row_errors(
                &delta_group_reference(
                    &inp.head(1, shape.vh - 1),
                    &mut inp.head_state(&inp.state, 1, shape.vh - 1),
                    format,
                ),
                &inp.head_rows(&one_out, 1, shape.vh - 1),
            );
            assert!(
                mean < 1e-4,
                "{format:?} {shape:?}: the last head is not its host form ({mean:.2e})"
            );
            eprintln!(
                "{format:?} state, {} value heads over {} key heads (coefficient stride {}): parts 1, 2 and 4 bit for bit, rows and state; 4 parts + delta_finish_f32 = the fused kernel; the last head against its host form {mean:.2e}",
                shape.vh, shape.kh, shape.coef
            );
        }
    }
}

/// **The kernel-order digests** (as `paged_flash_split`'s `EXPECTED_DIGESTS` for attention): fixed inputs, the final
/// outputs and the state of every head digested (FNV-1a of the values' bits) for each road and shape, at one part and
/// at the table's parts. A moved operand format, group, product order or finish order moves them. Pinned per
/// architecture: sm_121a (the GB10) and sm_86 (the 3090's card 1, 2026-11-22, at 3f875c7fe); the sm_89 rows are the
/// 4090's to pin (an architecture with no row here is printed only).
#[test]
#[ignore = "opens card 0"]
fn delta_group_kernel_order_digests() {
    /// (target, state format, value heads, the final outputs' digest, the state's digest)
    const EXPECTED: [(Target, StateFormat, usize, u64, u64); 12] = [
        (
            Target::Sm121a,
            StateFormat::F16,
            48,
            0xe0409700df1606f8,
            0x9f0f844a683db22b,
        ),
        (
            Target::Sm121a,
            StateFormat::F16,
            24,
            0x9a2f3839b54cbf95,
            0xb43fcc8f3b340fc1,
        ),
        (
            Target::Sm121a,
            StateFormat::F16,
            12,
            0x5ed94884cd6b0050,
            0x1c6e45e17f798474,
        ),
        (
            Target::Sm121a,
            StateFormat::F32,
            48,
            0x9e5887f6fac56dd4,
            0xc00c410232a74f1f,
        ),
        (
            Target::Sm121a,
            StateFormat::F32,
            24,
            0x24dee751113eac28,
            0xc33cda1ecf97fc28,
        ),
        (
            Target::Sm121a,
            StateFormat::F32,
            12,
            0x0510773d3a5f120d,
            0xc7a75573bd707a77,
        ),
        // sm_86 (the 3090) and sm_89 (the 4090): not pinned yet; their runs print the lines to add here
        (
            Target::Sm86,
            StateFormat::F16,
            48,
            0x0b6632b0e43577e7,
            0x3e9cf6b0405ffded,
        ),
        (
            Target::Sm86,
            StateFormat::F16,
            24,
            0xab8562a808f4c043,
            0x6458856bee97ecdc,
        ),
        (
            Target::Sm86,
            StateFormat::F16,
            12,
            0x48cfedd3f0763bd9,
            0x6ef4bd6d1bc2f610,
        ),
        (
            Target::Sm86,
            StateFormat::F32,
            48,
            0x245cb92b3d76af1e,
            0xc387bd6957d24d3d,
        ),
        (
            Target::Sm86,
            StateFormat::F32,
            24,
            0x01ca58caa86f7d11,
            0x45309f1e9aa9c5ef,
        ),
        (
            Target::Sm86,
            StateFormat::F32,
            12,
            0x9d28e9657cfe8257,
            0xd1a30183766eba17,
        ),
    ];
    let card = open();
    let target = target_of(&card);
    let finish = finish_kernel(&card);
    let mut failed = Vec::new();
    for format in ROADS {
        let fused = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        for shape in SHAPES {
            let inp = inputs(shape, format, 2, 72, 61);
            let (out, state) = run(&card, &fused, &inp);
            assert!(out.iter().all(|x| x.is_finite()) && state.iter().all(|x| x.is_finite()));
            let (ho, hs) = (fnv(&out), fnv(&state));
            // the table's parts give the same digests (through delta_finish_f32 where they are several)
            let parts = delta_group_column_parts(target, format, shape.vh as u32);
            if parts > 1 {
                let raw = group_kernel(&card, format, parts, DeltaGroupOutput::Raw);
                let d = upload(&card, &inp);
                launch(&raw, &inp, &d);
                finish_on_card(&finish, &inp, &d);
                let (o2, s2) = read_back(&card, &inp, &d);
                assert_eq!(
                    (fnv(&o2), fnv(&s2)),
                    (ho, hs),
                    "{format:?} {shape:?}: the table's parts"
                );
            }
            eprintln!(
                "DELTAGROUPDIGEST (Target::{target:?}, StateFormat::{format:?}, {}, 0x{ho:016x}, 0x{hs:016x}),",
                shape.vh
            );
            if let Some(&(_, _, _, eo, es)) = EXPECTED
                .iter()
                .find(|&&(t, f, vh, _, _)| t == target && f == format && vh == shape.vh)
                && (eo, es) != (ho, hs)
            {
                failed.push(format!(
                    "{format:?} {} heads: 0x{ho:016x}, 0x{hs:016x} against 0x{eo:016x}, 0x{es:016x}",
                    shape.vh
                ));
            }
        }
    }
    assert!(failed.is_empty(), "the kernel order moved: {failed:?}");
}

/// Median, lowest and highest of 15 timed launches of `run` (after one untimed).
fn time(card: &Arc<Card>, mut run: impl FnMut()) -> (f64, f64, f64) {
    run();
    card.synchronize().unwrap();
    let mut us: Vec<f64> = (0..15)
        .map(|_| {
            let (start, stop) = (card.create_event().unwrap(), card.create_event().unwrap());
            start.record(None).unwrap();
            run();
            stop.record(None).unwrap();
            stop.synchronize().unwrap();
            f64::from(stop.elapsed_ms_since(&start).unwrap()) * 1000.0
        })
        .collect();
    us.sort_by(f64::total_cmp);
    (us[7], us[0], us[14])
}

/// The final kernel (norm and gate included) against today's fused kernel over the same state format, one card's 48
/// heads, one seat.
#[test]
#[ignore = "opens card 0"]
fn delta_group_timing() {
    let card = open();
    for format in ROADS {
        let group = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        let fused = Kernel::Fused(load(
            &card,
            &delta_rule_chunk_f32_in(target_of(&card), W as u32, format, OutputGate::Silu).unwrap(),
        ));
        for tokens in [256usize, 1024, 2510, 8192] {
            let inp = inputs(ONE_CARD, format, 1, tokens, 31);
            let d = upload(&card, &inp);
            let (g, g_lo, g_hi) = time(&card, || launch(&group, &inp, &d));
            let (c, c_lo, c_hi) = time(&card, || launch(&fused, &inp, &d));
            // the kernel's traffic: every channel of `conv_out` and the gates read, the outputs written (the state,
            // the coefficients and the gains are under 2 %)
            let bytes = (tokens * (ONE_CARD.channels() + 2 * ONE_CARD.vh * W) * 4) as f64;
            eprintln!(
                "{format:?} state, one seat, 48 heads, {tokens} tokens: delta_group_f32 (final) median {g:.1} us ({g_lo:.1}..{g_hi:.1}, {:.0} GB/s of conv_out, z and out), delta_rule_chunk_f32 median {c:.1} us ({c_lo:.1}..{c_hi:.1}): {:.2}x",
                bytes / g / 1e3,
                c / g
            );
        }
    }
}

/// **The column parts' time** at the three shapes: one part (the fused final kernel) against two and four parts (the
/// raw kernel, then `delta_finish_f32`, and the raw kernel alone), one seat; what the table's entries are chosen by.
#[test]
#[ignore = "opens card 0"]
fn delta_group_column_parts_timing() {
    let card = open();
    let finish = finish_kernel(&card);
    for format in ROADS {
        let fused = group_kernel(&card, format, 1, DeltaGroupOutput::Final);
        let raws: Vec<Kernel> = [1, 2, 4]
            .into_iter()
            .map(|parts| group_kernel(&card, format, parts, DeltaGroupOutput::Raw))
            .collect();
        for shape in SHAPES {
            for tokens in [1024usize, 8192] {
                let inp = inputs(shape, format, 1, tokens, 33);
                let d = upload(&card, &inp);
                let (one, ..) = time(&card, || launch(&fused, &inp, &d));
                let mut line = format!(
                    "{format:?} state, {} heads, {tokens} tokens: 1 part (final) {one:.1} us",
                    shape.vh
                );
                for (kernel, parts) in raws.iter().zip([1, 2, 4]) {
                    let (alone, ..) = time(&card, || launch(kernel, &inp, &d));
                    let (with_finish, ..) = time(&card, || {
                        launch(kernel, &inp, &d);
                        finish_on_card(&finish, &inp, &d);
                    });
                    line += &format!(
                        "; {parts} part(s) raw {alone:.1} us, + finish {with_finish:.1} us"
                    );
                }
                eprintln!("{line}");
            }
        }
    }
}

/// **The solve's share of a group step** (the coordinator's condition): the final kernel against itself with the
/// forward substitution skipped (`X = R`) and run twice, one seat, at the three shapes with one part; with the group
/// count, the time a group step takes and the time its bytes take at the copy rate.
#[test]
#[ignore = "opens card 0"]
fn delta_group_solve_share() {
    let card = open();
    let target = target_of(&card);
    for format in ROADS {
        let variants: Vec<Kernel> = [1, 0, 2]
            .into_iter()
            .map(|passes| {
                Kernel::Group(
                    load(
                        &card,
                        &delta_group_f32_diagnostic(
                            target,
                            W as u32,
                            format,
                            DeltaGroupOutput::Final,
                            OutputGate::Silu,
                            passes,
                        )
                        .unwrap(),
                    ),
                    1,
                    DeltaGroupOutput::Final,
                )
            })
            .collect();
        for shape in SHAPES {
            for tokens in [256usize, 2510, 8192] {
                let inp = inputs(shape, format, 1, tokens, 35);
                let d = upload(&card, &inp);
                let t: Vec<f64> = variants
                    .iter()
                    .map(|kernel| time(&card, || launch(kernel, &inp, &d)).0)
                    .collect();
                let groups = tokens.div_ceil(16) as f64;
                let bytes = (tokens * (shape.channels() + 2 * shape.vh * W) * 4) as f64;
                eprintln!(
                    "{format:?} state, {} heads, {tokens} tokens: {:.1} us ({:.2} us a group step); solve skipped {:.1} us, solve twice {:.1} us: the solve costs {:.2} us a group step ({:.0} % of it); bytes at 227.7 GB/s {:.1} us",
                    shape.vh,
                    t[0],
                    t[0] / groups,
                    t[1],
                    t[2],
                    (t[2] - t[0]) / groups,
                    100.0 * (t[2] - t[0]) / t[0],
                    bytes / 227.7e3
                );
            }
        }
    }
}

/// **The group kernel against today's sm_86/sm_89 prompt road** over the same inputs (f16 state): `delta_prepare_f32`
/// (it rewrites `conv_out`, `alpha` and `beta` in place, so they are copied back from a pristine copy before each run,
/// outside the timed span), `delta_rule_chain_f32` over an f16 state in one launch over the seat's tokens, and
/// `delta_finish_f32`, each timed apart by events between the launches; the group kernel with the norm and gate fused.
/// Diagnostic.
#[test]
#[ignore = "opens card 0"]
fn delta_group_timing_against_the_split_pipeline() {
    let card = open();
    let target = target_of(&card);
    let group = group_kernel(&card, StateFormat::F16, 1, DeltaGroupOutput::Final);
    let prepare = load(&card, &delta_prepare_f32(target, W as u32).unwrap());
    let chain = load(
        &card,
        &delta_rule_chain_f32_in(target, W as u32, StateFormat::F16).unwrap(),
    );
    let finish = finish_kernel(&card);
    let (vh, kh) = (ONE_CARD.vh as u32, ONE_CARD.kh as u32);
    for tokens in [256usize, 1024, 2510, 8192] {
        let inp = inputs(ONE_CARD, StateFormat::F16, 1, tokens, 31);
        let d = upload(&card, &inp);
        let rewritten = [0usize, 2, 3];
        let pristine: Vec<DeviceBuffer> = rewritten
            .iter()
            .map(|&i| {
                let copy = card.alloc(d.buffers[i].len()).unwrap();
                copy.copy_from(&d.buffers[i], d.buffers[i].len()).unwrap();
                copy
            })
            .collect();
        let b = &d.buffers;
        let rows = tokens as u32;
        let p = delta_prepare_launch_config(rows, kh, W as u32).unwrap();
        let c = delta_chain_launch_config(1, vh, W as u32).unwrap();
        let split = || -> [f64; 3] {
            for (copy, &i) in pristine.iter().zip(&rewritten) {
                b[i].copy_from(copy, copy.len()).unwrap();
            }
            card.synchronize().unwrap();
            let events: Vec<_> = (0..4).map(|_| card.create_event().unwrap()).collect();
            events[0].record(None).unwrap();
            prepare
                .launch(
                    p.grid,
                    p.block,
                    p.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&b[0]),
                        Arg::Ptr(&b[2]),
                        Arg::Ptr(&b[3]),
                        Arg::Ptr(&b[4]),
                        Arg::Ptr(&b[5]),
                        Arg::U32(vh),
                        Arg::U32(kh),
                        Arg::U32(vh),
                        Arg::U32(EPS.to_bits()),
                        Arg::U32(scale().to_bits()),
                    ],
                    None,
                )
                .unwrap();
            events[1].record(None).unwrap();
            chain
                .launch(
                    c.grid,
                    c.block,
                    c.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&b[0]),
                        Arg::Ptr(&b[2]),
                        Arg::Ptr(&b[3]),
                        Arg::Ptr(&b[7]),
                        Arg::Ptr(&b[8]),
                        Arg::Ptr(&d.out),
                        Arg::U32(vh),
                        Arg::U32(kh),
                        Arg::U32(rows),
                        Arg::U32(vh),
                    ],
                    None,
                )
                .unwrap();
            events[2].record(None).unwrap();
            finish_on_card(&finish, &inp, &d);
            events[3].record(None).unwrap();
            events[3].synchronize().unwrap();
            [0, 1, 2]
                .map(|k| f64::from(events[k + 1].elapsed_ms_since(&events[k]).unwrap()) * 1000.0)
        };
        split();
        let mut runs: Vec<[f64; 3]> = (0..15).map(|_| split()).collect();
        let mut median = |k: usize| {
            runs.sort_by(|x, y| x[k].total_cmp(&y[k]));
            (runs[7][k], runs[0][k], runs[14][k])
        };
        let ((pm, pl, ph), (cm, cl, chh), (fm, fl, fh)) = (median(0), median(1), median(2));
        // the group kernel reads the raw rows, not the ones the last prepare left
        for (copy, &i) in pristine.iter().zip(&rewritten) {
            b[i].copy_from(copy, copy.len()).unwrap();
        }
        card.synchronize().unwrap();
        let (g, g_lo, g_hi) = time(&card, || launch(&group, &inp, &d));
        eprintln!(
            "one seat, 48 heads, {tokens} tokens: delta_group_f32 (final) median {g:.1} us ({g_lo:.1}..{g_hi:.1}); split medians: prepare {pm:.1} us ({pl:.1}..{ph:.1}), chain {cm:.1} us ({cl:.1}..{chh:.1}), finish {fm:.1} us ({fl:.1}..{fh:.1}), all three {:.1} us ({:.2}x the group kernel)",
            pm + cm + fm,
            (pm + cm + fm) / g
        );
    }
}

#[test]
fn the_host_roundings_are_the_cards() {
    assert_eq!(round_f16(1.0 + 1.0 / 2048.0), 1.0);
    assert_eq!(round_f16(70000.0), f32::INFINITY);
    assert_eq!(round_tf32(1.0 + 1.0 / 2048.0), 1.0 + 1.0 / 1024.0);
}

fn split_kernel(
    card: &Arc<Card>,
    format: StateFormat,
    parts: u32,
    output: DeltaGroupOutput,
) -> Kernel {
    let target = target_of(card);
    Kernel::Split(
        load(
            card,
            &delta_group_products_f32(target, W as u32, format).unwrap(),
        ),
        load(
            card,
            &delta_group_chain_f32(target, W as u32, format, output, OutputGate::Silu).unwrap(),
        ),
        parts,
        output,
    )
}

/// **The split launch answers the one kernel's bits**: `delta_group_products_f32` then `delta_group_chain_f32` give
/// `delta_group_f32`'s rows and state bit for bit, on both roads, at the one-card shape and both ranks' shapes, at
/// one part (final and raw rows) and at two and four parts (raw rows); alone and in a batch (one token, a short group,
/// a short last group, a whole pass's groups); and every seat of a batch answers as that seat alone. So the engine
/// may take either kernel for a pass, and does by the records' room alone.
#[test]
#[ignore = "opens card 0"]
fn the_split_launch_answers_the_one_kernels_bits() {
    let card = open();
    for format in ROADS {
        for (parts, output) in [
            (1, DeltaGroupOutput::Final),
            (1, DeltaGroupOutput::Raw),
            (2, DeltaGroupOutput::Raw),
            (4, DeltaGroupOutput::Raw),
        ] {
            let whole = group_kernel(&card, format, parts, output);
            let split = split_kernel(&card, format, parts, output);
            for shape in SHAPES {
                for (seats, tokens) in [(1usize, 1usize), (3, 15), (3, 17), (2, 100), (1, 256)] {
                    let inp = inputs(shape, format, seats, tokens, 61 + tokens as u64);
                    let (one_out, one_state) = run(&card, &whole, &inp);
                    assert!(
                        one_out.iter().all(|x| x.is_finite()),
                        "an unwritten or non-finite row"
                    );
                    assert_ne!(
                        bits(&one_state),
                        bits(&inp.state),
                        "the state was not written"
                    );
                    let (out, state) = run(&card, &split, &inp);
                    assert_eq!(
                        bits(&out),
                        bits(&one_out),
                        "{format:?} {shape:?} {parts} parts {output:?}, {seats} x {tokens}: rows"
                    );
                    assert_eq!(
                        bits(&state),
                        bits(&one_state),
                        "{format:?} {shape:?} {parts} parts {output:?}, {seats} x {tokens}: state"
                    );
                    if seats > 1 {
                        let inner = shape.vh * W;
                        for seat in 0..seats {
                            let alone = inp.seat(seat);
                            let (a_out, a_state) = run(&card, &split, &alone);
                            assert_eq!(
                                bits(&a_out),
                                bits(&out[seat * tokens * inner..][..tokens * inner]),
                                "{format:?} {shape:?} {parts} parts, seat {seat} of {seats} x {tokens} alone: rows"
                            );
                            assert_eq!(
                                bits(&alone.head_state(&a_state, 0, shape.vh - 1)),
                                bits(&inp.head_state(&state, seat, shape.vh - 1)),
                                "{format:?} {shape:?} {parts} parts, seat {seat} alone: state"
                            );
                        }
                    }
                }
            }
            eprintln!(
                "{format:?} state, {parts} part(s) {output:?}: the split launch equals delta_group_f32 bit for bit at 48, 24 and 12 heads, 1 x 1, 3 x 15, 3 x 17, 2 x 100 and 1 x 256 tokens, rows and state; each seat of a batch as it alone"
            );
        }
    }
}

/// The split launch against the one kernel, one seat, at the engine's 256-row passes and a long launch, at each
/// shape's parts from the table. Diagnostic.
#[test]
#[ignore = "opens card 0"]
fn delta_group_split_timing() {
    let card = open();
    let target = target_of(&card);
    for format in ROADS {
        for shape in SHAPES {
            let parts = delta_group_column_parts(target, format, shape.vh as u32);
            let output = if parts == 1 {
                DeltaGroupOutput::Final
            } else {
                DeltaGroupOutput::Raw
            };
            let whole = group_kernel(&card, format, parts, output);
            let split = split_kernel(&card, format, parts, output);
            let products_half =
                Kernel::Half(Box::new(split_kernel(&card, format, parts, output)), true);
            let chain_half =
                Kernel::Half(Box::new(split_kernel(&card, format, parts, output)), false);
            for tokens in [256usize, 8192] {
                let inp = inputs(shape, format, 1, tokens, 71);
                let d = upload(&card, &inp);
                let (w, ..) = time(&card, || launch(&whole, &inp, &d));
                let (sp, ..) = time(&card, || launch(&split, &inp, &d));
                let (pr, ..) = time(&card, || launch(&products_half, &inp, &d));
                let (ch, ..) = time(&card, || launch(&chain_half, &inp, &d));
                eprintln!(
                    "{format:?} state, {} heads, {parts} part(s) {output:?}, {tokens} tokens: one kernel {w:.1} us, split {sp:.1} us ({:.2}x): products {pr:.1} us, chain {ch:.1} us",
                    shape.vh,
                    w / sp
                );
            }
        }
    }
}

/// The raw rows before the convolution, each seat's window of [`CONV_TAPS`] slots and the convolution's weights
/// (`[channel][tap]`), of the 27B's magnitudes.
struct ConvInputs {
    mixed: Vec<f32>,
    window: Vec<f32>,
    weights: Vec<f32>,
}

fn conv_inputs(inp: &Inputs, seed: u64) -> ConvInputs {
    let mut rng = Rng(seed);
    let ch = inp.shape.channels();
    let taps = CONV_TAPS as usize;
    ConvInputs {
        mixed: (0..inp.seats * inp.tokens * ch)
            .map(|_| rng.unit(2.0))
            .collect(),
        window: (0..(inp.seats + 2) * taps * ch)
            .map(|_| rng.unit(2.0))
            .collect(),
        weights: (0..ch * taps).map(|_| rng.unit(0.6)).collect(),
    }
}

/// `conv_silu_chunk_f32` on the card over `rows` (each seat's `tokens` rows) and the window: today's convolution.
fn conv_on_card(card: &Arc<Card>, inp: &Inputs, cv: &ConvInputs, rows: &[f32]) -> Vec<f32> {
    let put = |b: Vec<u8>| {
        let buffer = card.alloc(b.len().max(16)).unwrap();
        buffer.write(&b).unwrap();
        buffer
    };
    let mixed = put(f32_bytes(rows));
    let window = put(f32_bytes(&cv.window));
    let slots = put(inp.slots.iter().flat_map(|s| s.to_le_bytes()).collect());
    let weights = put(f32_bytes(&cv.weights));
    let out = card.alloc(rows.len() * 4).unwrap();
    out.fill(0xff).unwrap();
    let conv = load(
        card,
        &conv_silu_chunk_f32(target_of(card), PageStride::Packed).unwrap(),
    );
    conv_launch(&conv, inp, [&mixed, &window, &slots, &weights, &out]);
    card.synchronize().unwrap();
    let mut bytes = vec![0u8; rows.len() * 4];
    out.read(&mut bytes).unwrap();
    f32s(&bytes)
}

/// `conv_silu_chunk_f32` over `[mixed, window, slots, weights, out]`.
fn conv_launch(conv: &Function, inp: &Inputs, b: [&DeviceBuffer; 5]) {
    let ch = inp.shape.channels() as u32;
    let c = conv_chunk_launch_config(inp.seats as u32, inp.tokens as u32, ch).unwrap();
    conv.launch(
        c.grid,
        c.block,
        c.dynamic_shared_bytes,
        &[
            Arg::Ptr(b[0]),
            Arg::Ptr(b[1]),
            Arg::Ptr(b[2]),
            Arg::Ptr(b[3]),
            Arg::Ptr(b[4]),
            Arg::U32(CONV_TAPS),
            Arg::U32(ch),
            Arg::U32(inp.seats as u32),
            Arg::U32(inp.tokens as u32),
        ],
        None,
    )
    .unwrap();
}

/// The fused kernel over `rows` (the raw rows), `window` and `weights`, the rest of [`Loaded`]'s buffers.
fn fused_launch(
    kernel: &Function,
    inp: &Inputs,
    d: &Loaded,
    rows: Arg<'_>,
    [window, weights]: [&DeviceBuffer; 2],
    from_window: bool,
) {
    let b = &d.buffers;
    let c = delta_group_conv_launch_config(
        inp.format,
        inp.seats as u32,
        inp.tokens as u32,
        inp.shape.vh as u32,
    )
    .unwrap();
    kernel
        .launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                rows,
                Arg::Ptr(&b[1]),
                Arg::Ptr(&b[2]),
                Arg::Ptr(&b[3]),
                Arg::Ptr(&b[4]),
                Arg::Ptr(&b[5]),
                Arg::Ptr(&b[6]),
                Arg::Ptr(&b[7]),
                Arg::Ptr(&b[8]),
                Arg::Ptr(&d.out),
                Arg::Ptr(window),
                Arg::Ptr(weights),
                Arg::U32(inp.shape.vh as u32),
                Arg::U32(inp.shape.kh as u32),
                Arg::U32(inp.seats as u32),
                Arg::U32(inp.tokens as u32),
                Arg::U32(inp.shape.coef as u32),
                Arg::U32(u32::from(from_window)),
                Arg::U32(EPS.to_bits()),
                Arg::U32(scale().to_bits()),
            ],
            None,
        )
        .unwrap();
}

/// The fused kernel over `inp` (its `conv_out` unread) whose raw rows start `skip` rows into `mixed` (one seat: the
/// rows before them are the halo of a launch that takes none from the window), the state written in place.
fn fused_on_card(
    card: &Arc<Card>,
    kernel: &Function,
    inp: &Inputs,
    cv: &ConvInputs,
    skip: usize,
    from_window: bool,
) -> (Vec<f32>, Vec<f32>) {
    let d = upload(card, inp);
    let put = |b: Vec<u8>| {
        let buffer = card.alloc(b.len().max(16)).unwrap();
        buffer.write(&b).unwrap();
        buffer
    };
    let ch = inp.shape.channels();
    let mixed = put(f32_bytes(&cv.mixed));
    let rows = mixed
        .view(skip * ch * 4, inp.seats * inp.tokens * ch * 4)
        .unwrap();
    let window = put(f32_bytes(&cv.window));
    let weights = put(f32_bytes(&cv.weights));
    fused_launch(
        kernel,
        inp,
        &d,
        Arg::View(&rows),
        [&window, &weights],
        from_window,
    );
    read_back(card, inp, &d)
}

/// **Lever C: the convolution fused into the group kernel answers today's two kernels bit for bit**: the outputs and
/// the state of `delta_group_conv_f32` over the raw rows equal `conv_silu_chunk_f32` followed by `delta_group_f32`,
/// for several seats and token counts on and off the 16-row grid (the window's halo), and for a prompt cut in two
/// launches where the second takes its halo from the rows before it (`from_window = 0`); no spill, and its shared
/// memory within the card's 99 KiB.
#[test]
#[ignore = "opens card 0"]
fn the_fused_convolution_answers_the_two_kernels_bits() {
    let card = open();
    assert!(delta_group_conv_shared_bytes(StateFormat::F16) <= 99 * 1024);
    let fused = load(
        &card,
        &delta_group_conv_f32(
            target_of(&card),
            W as u32,
            StateFormat::F16,
            OutputGate::Silu,
        )
        .unwrap(),
    );
    let group = group_kernel(&card, StateFormat::F16, 1, DeltaGroupOutput::Final);
    for (seats, tokens, seed) in [(1, 16, 3), (3, 37, 5), (2, 64, 7), (4, 5, 11), (1, 200, 13)] {
        let mut inp = inputs(ONE_CARD, StateFormat::F16, seats, tokens, seed);
        let cv = conv_inputs(&inp, seed + 100);
        let (out, state) = fused_on_card(&card, &fused, &inp, &cv, 0, true);
        inp.conv_out = conv_on_card(&card, &inp, &cv, &cv.mixed);
        let (want_out, want_state) = run(&card, &group, &inp);
        assert_eq!(
            bits(&out),
            bits(&want_out),
            "outputs, {seats} seats of {tokens}"
        );
        assert_eq!(
            bits(&state),
            bits(&want_state),
            "state, {seats} seats of {tokens}"
        );
        eprintln!("{seats} seats of {tokens}: equal");
    }
    // one seat's prompt in two launches: the second's halo is the first's last rows
    for (tokens, cut) in [(48, 16), (61, 21)] {
        let whole = inputs(ONE_CARD, StateFormat::F16, 1, tokens, 17);
        let cv = conv_inputs(&whole, 117);
        let first = whole.cut(0, cut, &whole.state);
        let (out_a, state_a) = fused_on_card(&card, &fused, &first, &cv, 0, true);
        let second = whole.cut(cut, tokens, &state_a);
        let (out_b, state_b) = fused_on_card(&card, &fused, &second, &cv, cut, false);
        let mut want = whole.clone();
        want.conv_out = conv_on_card(&card, &whole, &cv, &cv.mixed);
        let want_first = want.cut(0, cut, &want.state);
        let (want_a, want_state_a) = run(&card, &group, &want_first);
        let want_second = want.cut(cut, tokens, &want_state_a);
        let (want_b, want_state_b) = run(&card, &group, &want_second);
        assert_eq!(
            bits(&out_a),
            bits(&want_a),
            "first launch's outputs, cut at {cut}"
        );
        assert_eq!(
            bits(&out_b),
            bits(&want_b),
            "second launch's outputs, cut at {cut}"
        );
        assert_eq!(bits(&state_b), bits(&want_state_b), "state, cut at {cut}");
        eprintln!("{tokens} tokens cut at {cut}: equal");
    }
}

/// Tokens `from..to` of each of `seats` seats' rows of `width` in `rows` (seat-major, `tokens` rows a seat).
fn rows_between(
    rows: &[f32],
    (seats, tokens, width): (usize, usize, usize),
    (from, to): (usize, usize),
) -> Vec<f32> {
    (0..seats)
        .flat_map(|s| {
            rows[(s * tokens + from) * width..(s * tokens + to) * width]
                .iter()
                .copied()
        })
        .collect()
}

/// `conv_window_commit_f32` over `[mixed, window, slots]`: each seat's window takes its chunk's last four inputs.
fn commit_launch(commit: &Function, inp: &Inputs, b: [&DeviceBuffer; 3]) {
    let ch = inp.shape.channels() as u32;
    let c = conv_commit_launch_config(inp.seats as u32, CONV_TAPS, ch).unwrap();
    commit
        .launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(b[0]),
                Arg::Ptr(b[1]),
                Arg::Ptr(b[2]),
                Arg::U32(CONV_TAPS),
                Arg::U32(ch),
                Arg::U32(inp.seats as u32),
                Arg::U32(inp.tokens as u32),
            ],
            None,
        )
        .unwrap();
}

/// **The fused convolution reads the window its commit leaves**: consecutive chunks of a prompt, each the fused kernel
/// reading its halo from the window (`from_window`) and then `conv_window_commit_f32` writing the chunk's last inputs
/// into it, answer today's road (the convolution over the window, the commit, the rule) bit for bit, outputs, state
/// and the window after each chunk, over a zero window and a populated one, on seats scattered over the slots (a
/// chunk of five, one on the 16-row grid, one off it).
#[test]
#[ignore = "opens card 0"]
fn the_fused_convolution_reads_the_window_it_commits() {
    let card = open();
    let t = target_of(&card);
    let fused = load(
        &card,
        &delta_group_conv_f32(t, W as u32, StateFormat::F16, OutputGate::Silu).unwrap(),
    );
    let conv = load(&card, &conv_silu_chunk_f32(t, PageStride::Packed).unwrap());
    let commit = load(
        &card,
        &conv_window_commit_f32(t, PageStride::Packed).unwrap(),
    );
    let group = group_kernel(&card, StateFormat::F16, 1, DeltaGroupOutput::Final);
    let put = |b: Vec<u8>| {
        let buffer = card.alloc(b.len().max(16)).unwrap();
        buffer.write(&b).unwrap();
        buffer
    };
    let read = |buffer: &DeviceBuffer, len: usize| {
        let mut bytes = vec![0u8; len * 4];
        buffer.read(&mut bytes).unwrap();
        f32s(&bytes)
    };
    for populated in [false, true] {
        for (seats, chunks, seed) in [
            (3usize, [21usize, 37], 23u64),
            (4, [16, 16], 29),
            (2, [5, 64], 31),
        ] {
            let total = chunks[0] + chunks[1];
            let whole = inputs(ONE_CARD, StateFormat::F16, seats, total, seed);
            assert!(
                whole.slots.iter().any(|&s| s as usize >= seats),
                "the seats are scattered"
            );
            let cv = conv_inputs(&whole, seed + 100);
            let ch = whole.shape.channels();
            let start = if populated {
                cv.window.clone()
            } else {
                vec![0.0; cv.window.len()]
            };
            let (fused_window, conv_window) = (put(f32_bytes(&start)), put(f32_bytes(&start)));
            let weights = put(f32_bytes(&cv.weights));
            let (mut state, mut want_state) = (whole.state.clone(), whole.state.clone());
            let mut from = 0;
            for tokens in chunks {
                let span = (from, from + tokens);
                let raw = rows_between(&cv.mixed, (seats, total, ch), span);
                let mixed = put(f32_bytes(&raw));
                // the fused road: the rule reads the window, then the commit writes the chunk's last inputs into it
                let inp = whole.cut(span.0, span.1, &state);
                let d = upload(&card, &inp);
                fused_launch(
                    &fused,
                    &inp,
                    &d,
                    Arg::Ptr(&mixed),
                    [&fused_window, &weights],
                    true,
                );
                commit_launch(&commit, &inp, [&mixed, &fused_window, &d.buffers[8]]);
                let (out, next) = read_back(&card, &inp, &d);
                // today's road: the convolution over the window, its commit, then the rule
                let mut want = whole.cut(span.0, span.1, &want_state);
                let slots = put(want.slots.iter().flat_map(|s| s.to_le_bytes()).collect());
                let conv_out = card.alloc(raw.len() * 4).unwrap();
                conv_launch(
                    &conv,
                    &want,
                    [&mixed, &conv_window, &slots, &weights, &conv_out],
                );
                commit_launch(&commit, &want, [&mixed, &conv_window, &slots]);
                card.synchronize().unwrap();
                want.conv_out = read(&conv_out, raw.len());
                let (want_out, want_next) = run(&card, &group, &want);
                let at = format!("{seats} seats, chunk {span:?}, populated window {populated}");
                assert_eq!(bits(&out), bits(&want_out), "outputs, {at}");
                assert_eq!(bits(&next), bits(&want_next), "state, {at}");
                assert_eq!(
                    bits(&read(&fused_window, start.len())),
                    bits(&read(&conv_window, start.len())),
                    "window, {at}"
                );
                (state, want_state, from) = (next, want_next, span.1);
            }
            eprintln!("{seats} seats, chunks {chunks:?}, populated window {populated}: equal");
        }
    }
}

/// **Lever C's time**: the fused kernel against `conv_silu_chunk_f32` followed by `delta_group_f32`, one card's 48
/// heads, one seat (the window's commit, after either, is the same launch).
#[test]
#[ignore = "opens card 0"]
fn the_fused_convolution_timing() {
    let card = open();
    let fused = load(
        &card,
        &delta_group_conv_f32(
            target_of(&card),
            W as u32,
            StateFormat::F16,
            OutputGate::Silu,
        )
        .unwrap(),
    );
    let conv = load(
        &card,
        &conv_silu_chunk_f32(target_of(&card), PageStride::Packed).unwrap(),
    );
    let group = group_kernel(&card, StateFormat::F16, 1, DeltaGroupOutput::Final);
    let put = |b: Vec<u8>| {
        let buffer = card.alloc(b.len().max(16)).unwrap();
        buffer.write(&b).unwrap();
        buffer
    };
    for tokens in [1024usize, 2048, 8192] {
        let inp = inputs(ONE_CARD, StateFormat::F16, 1, tokens, 41);
        let cv = conv_inputs(&inp, 141);
        let d = upload(&card, &inp);
        let (mixed, window, weights) = (
            put(f32_bytes(&cv.mixed)),
            put(f32_bytes(&cv.window)),
            put(f32_bytes(&cv.weights)),
        );
        let (two, two_lo, two_hi) = time(&card, || {
            conv_launch(
                &conv,
                &inp,
                [&mixed, &window, &d.buffers[8], &weights, &d.buffers[0]],
            );
            launch(&group, &inp, &d);
        });
        let (one, one_lo, one_hi) = time(&card, || {
            fused_launch(
                &fused,
                &inp,
                &d,
                Arg::Ptr(&mixed),
                [&window, &weights],
                true,
            );
        });
        eprintln!(
            "one seat, 48 heads, {tokens} tokens: conv + delta_group median {two:.1} us ({two_lo:.1}..{two_hi:.1}), fused median {one:.1} us ({one_lo:.1}..{one_hi:.1}): {:.2}x",
            two / one
        );
    }
}
