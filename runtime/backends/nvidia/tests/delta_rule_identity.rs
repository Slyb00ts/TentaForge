// =============================================================================
// File: delta_rule_identity.rs
// Description: `delta_prepare_f32`, `delta_rule_chain_f32` and `delta_finish_f32` (the engine's three kernels for
//              prompt chunks: the state-independent parts of the rows, then the state's chain with the state in
//              registers across a seat's tokens, then the output norm and gate) against `delta_rule_f32` (one token at a time, each
//              token reading the state column from global memory and writing it back; the decode kernel):
//              outputs and final states bit for bit on random inputs with extreme gates, for 1, 2, 17, 128 and
//              256 tokens, several seats, the
//              one-card shape (48 value heads, 16 key heads, coefficient stride 48) and a tensor rank's (12, 12,
//              16); a run cut into launches equals the whole run; then both kernels' times. Ignored by default (a
//              GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID cargo test -p tenta-backend-nvidia --test delta_rule_identity -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::recurrence::{
    OutputGate, PageStride, StateFormat, delta_chain_launch_config, delta_finish_f32,
    delta_finish_launch_config, delta_launch_config, delta_prepare_f32,
    delta_prepare_launch_config, delta_rule_chain_f32_in, delta_rule_chunk_f32_in,
    delta_rule_f32_in,
};
use tenta_backend_nvidia::emitter::kernels::recurrence_runs::delta_rule_runs_f32_in;
use tenta_backend_nvidia::kernel::Target;

const STATE_WIDTH: usize = 128;

// ---- the comparison ----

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
    fn pick(&mut self, values: &[f32]) -> f32 {
        values[(self.next() % values.len() as u64) as usize]
    }
}

#[derive(Clone, Copy)]
struct Shape {
    value_heads: usize,
    key_heads: usize,
    coef_stride: usize,
}

impl Shape {
    fn channels(self) -> usize {
        (2 * self.key_heads + self.value_heads) * STATE_WIDTH
    }
}

/// The host inputs of one launch: `seats` seats of `tokens` rows each, states at scattered slots.
#[derive(Clone)]
struct Inputs {
    shape: Shape,
    seats: usize,
    tokens: usize,
    conv_out: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    state: Vec<f32>,
    slots: Vec<u32>,
}

fn inputs(shape: Shape, seats: usize, tokens: usize, seed: u64) -> Inputs {
    let mut rng = Rng(seed);
    let m = seats * tokens;
    let (vh, kh, channels) = (shape.value_heads, shape.key_heads, shape.channels());
    let mut conv_out: Vec<f32> = (0..m * channels).map(|_| rng.unit(1.5)).collect();
    // a zero query or key head (the L2 norm's eps clamp) and very large streams in some rows
    for row in 0..m {
        match rng.next() % 8 {
            0 => {
                let h = (rng.next() % kh as u64) as usize;
                conv_out[row * channels + h * STATE_WIDTH..row * channels + (h + 1) * STATE_WIDTH]
                    .fill(0.0);
            }
            1 => {
                let h = (rng.next() % kh as u64) as usize;
                let at = row * channels + (kh + h) * STATE_WIDTH;
                conv_out[at..at + STATE_WIDTH].fill(0.0);
            }
            2 => {
                for v in &mut conv_out[row * channels..(row + 1) * channels] {
                    *v *= 60.0;
                }
            }
            _ => {}
        }
    }
    let z: Vec<f32> = (0..m * vh * STATE_WIDTH)
        .map(|_| {
            if rng.next().is_multiple_of(50) {
                rng.pick(&[100.0, -100.0, 0.0, -0.0, 88.5, -87.5])
            } else {
                rng.unit(3.0)
            }
        })
        .collect();
    let extreme_alpha = [
        100.0, -100.0, 30.0, -30.0, 20.0, 19.999, 20.001, 0.0, -0.0, 1e-30, 88.0, -87.0,
    ];
    let alpha: Vec<f32> = (0..m * shape.coef_stride)
        .map(|_| {
            if rng.next().is_multiple_of(4) {
                rng.pick(&extreme_alpha)
            } else {
                rng.unit(4.0)
            }
        })
        .collect();
    let beta: Vec<f32> = (0..m * shape.coef_stride)
        .map(|_| {
            if rng.next().is_multiple_of(4) {
                rng.pick(&[100.0, -100.0, 0.0, 15.0, -15.0, 88.0, -90.0])
            } else {
                rng.unit(3.0)
            }
        })
        .collect();
    let dt_bias: Vec<f32> = (0..vh).map(|_| rng.unit(1.0)).collect();
    let a: Vec<f32> = (0..vh)
        .map(|h| match h % 6 {
            0 => -0.0,
            1 => -60.0,
            2 => -0.01,
            _ => -(0.5 + 6.0 * (rng.unit(1.0) * 0.5 + 0.5)),
        })
        .collect();
    let norm: Vec<f32> = (0..STATE_WIDTH).map(|_| 0.5 + rng.unit(0.5)).collect();
    let slot_count = seats + 3;
    let state: Vec<f32> = (0..slot_count * vh * STATE_WIDTH * STATE_WIDTH)
        .map(|_| rng.unit(0.3))
        .collect();
    let mut ids: Vec<u32> = (0..slot_count as u32).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    Inputs {
        shape,
        seats,
        tokens,
        conv_out,
        z,
        alpha,
        beta,
        dt_bias,
        a,
        norm,
        state,
        slots: ids[..seats].to_vec(),
    }
}

impl Inputs {
    /// The inputs of one seat's tokens `from..to` alone (a launch of one seat), with the given state.
    fn cut(&self, seat: usize, from: usize, to: usize, state: &[f32]) -> Inputs {
        let rows = |v: &[f32], w: usize| -> Vec<f32> {
            (from..to)
                .flat_map(|t| {
                    let r = seat * self.tokens + t;
                    v[r * w..(r + 1) * w].to_vec()
                })
                .collect()
        };
        let s = self.shape;
        Inputs {
            shape: s,
            seats: 1,
            tokens: to - from,
            conv_out: rows(&self.conv_out, s.channels()),
            z: rows(&self.z, s.value_heads * STATE_WIDTH),
            alpha: rows(&self.alpha, s.coef_stride),
            beta: rows(&self.beta, s.coef_stride),
            dt_bias: self.dt_bias.clone(),
            a: self.a.clone(),
            norm: self.norm.clone(),
            state: state.to_vec(),
            slots: vec![self.slots[seat]],
        }
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Device copies of [`Inputs`] and the output buffer.
struct Loaded {
    buffers: Vec<DeviceBuffer>,
    out: DeviceBuffer,
}

fn upload(card: &Arc<Card>, inp: &Inputs) -> Loaded {
    let put = |b: Vec<u8>| {
        let buffer = card.alloc(b.len().max(16)).unwrap();
        buffer.write(&b).unwrap();
        buffer
    };
    let slots: Vec<u8> = inp.slots.iter().flat_map(|s| s.to_le_bytes()).collect();
    let buffers = vec![
        put(bytes(&inp.conv_out)),
        put(bytes(&inp.z)),
        put(bytes(&inp.alpha)),
        put(bytes(&inp.beta)),
        put(bytes(&inp.dt_bias)),
        put(bytes(&inp.a)),
        put(bytes(&inp.norm)),
        put(bytes(&inp.state)),
        put(slots),
        // the runs kernel's run of each seat: its first row and its row count
        put((0..inp.seats as u32)
            .flat_map(|s| (s * inp.tokens as u32).to_le_bytes())
            .collect()),
        put((0..inp.seats)
            .flat_map(|_| (inp.tokens as u32).to_le_bytes())
            .collect()),
    ];
    let out = card
        .alloc(inp.seats * inp.tokens * inp.shape.value_heads * STATE_WIDTH * 4)
        .unwrap();
    out.fill(0xff).unwrap();
    Loaded { buffers, out }
}

/// A kernel under test: the decode kernel, or the three kernels of a prompt chunk.
enum Kernel {
    Decode(Function),
    /// The single-kernel form (the engine's on sm_121a), launched like the decode kernel.
    Fused(Function),
    Chunk {
        prepare: Function,
        chain: Function,
        finish: Function,
    },
    /// The runs kernel (`delta_rule_runs_f32`: a pass of several seats' runs, the state written in place), one run a
    /// seat.
    Runs(Function),
}

fn launch(kernel: &Kernel, inp: &Inputs, d: &Loaded) {
    let s = inp.shape;
    if let Kernel::Chunk {
        prepare,
        chain,
        finish,
    } = kernel
    {
        let b = &d.buffers;
        let eps = 1e-6f32;
        let rows = (inp.seats * inp.tokens) as u32;
        let c = delta_prepare_launch_config(rows, s.key_heads as u32, STATE_WIDTH as u32).unwrap();
        prepare
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&b[0]),
                    Arg::Ptr(&b[2]),
                    Arg::Ptr(&b[3]),
                    Arg::Ptr(&b[4]),
                    Arg::Ptr(&b[5]),
                    Arg::U32(s.value_heads as u32),
                    Arg::U32(s.key_heads as u32),
                    Arg::U32(s.coef_stride as u32),
                    Arg::U32(eps.to_bits()),
                    Arg::U32((1.0 / (STATE_WIDTH as f32).sqrt()).to_bits()),
                ],
                None,
            )
            .unwrap();
        let c =
            delta_chain_launch_config(inp.seats as u32, s.value_heads as u32, STATE_WIDTH as u32)
                .unwrap();
        chain
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&b[0]),
                    Arg::Ptr(&b[2]),
                    Arg::Ptr(&b[3]),
                    Arg::Ptr(&b[7]),
                    Arg::Ptr(&b[8]),
                    Arg::Ptr(&d.out),
                    Arg::U32(s.value_heads as u32),
                    Arg::U32(s.key_heads as u32),
                    Arg::U32(inp.tokens as u32),
                    Arg::U32(s.coef_stride as u32),
                ],
                None,
            )
            .unwrap();
        let c = delta_finish_launch_config(rows, s.value_heads as u32, STATE_WIDTH as u32).unwrap();
        finish
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&b[1]),
                    Arg::Ptr(&b[6]),
                    Arg::Ptr(&d.out),
                    Arg::U32(s.value_heads as u32),
                    Arg::U32(eps.to_bits()),
                ],
                None,
            )
            .unwrap();
        return;
    }
    if let Kernel::Runs(kernel) = kernel {
        let b = &d.buffers;
        let (starts, counts) = (&b[9], &b[10]);
        let config =
            delta_launch_config(inp.seats as u32, s.value_heads as u32, STATE_WIDTH as u32)
                .unwrap();
        kernel
            .launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(&b[0]),
                    Arg::Ptr(&b[1]),
                    Arg::Ptr(&b[2]),
                    Arg::Ptr(&b[3]),
                    Arg::Ptr(&b[4]),
                    Arg::Ptr(&b[5]),
                    Arg::Ptr(&b[6]),
                    Arg::Ptr(&b[7]),
                    Arg::Ptr(&b[7]),
                    Arg::Ptr(&b[8]),
                    Arg::Ptr(&b[8]),
                    Arg::Ptr(starts),
                    Arg::Ptr(counts),
                    Arg::Ptr(&d.out),
                    Arg::U32(s.value_heads as u32),
                    Arg::U32(s.key_heads as u32),
                    Arg::U32(inp.seats as u32),
                    Arg::U32(s.coef_stride as u32),
                    Arg::U32(1e-6f32.to_bits()),
                    Arg::U32((1.0 / (STATE_WIDTH as f32).sqrt()).to_bits()),
                ],
                None,
            )
            .unwrap();
        return;
    }
    let (Kernel::Decode(kernel) | Kernel::Fused(kernel)) = kernel else {
        unreachable!()
    };
    let config =
        delta_launch_config(inp.seats as u32, s.value_heads as u32, STATE_WIDTH as u32).unwrap();
    let b = &d.buffers;
    kernel
        .launch(
            config.grid,
            config.block,
            0,
            &[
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
                Arg::U32(s.value_heads as u32),
                Arg::U32(s.key_heads as u32),
                Arg::U32(inp.seats as u32),
                Arg::U32(inp.tokens as u32),
                Arg::U32(s.coef_stride as u32),
                Arg::U32(1e-6f32.to_bits()),
                Arg::U32((1.0 / (STATE_WIDTH as f32).sqrt()).to_bits()),
            ],
            None,
        )
        .unwrap();
}

/// Runs `kernel` once on `inp` and returns the output and the whole state buffer, as bits.
fn run(card: &Arc<Card>, kernel: &Kernel, inp: &Inputs) -> (Vec<u32>, Vec<u32>) {
    let d = upload(card, inp);
    launch(kernel, inp, &d);
    card.synchronize().unwrap();
    let mut out = vec![0u8; d.out.len()];
    d.out.read(&mut out).unwrap();
    let mut state = vec![0u8; inp.state.len() * 4];
    d.buffers[7].read(&mut state).unwrap();
    (words(&out), words(&state))
}

/// `state` as words of two finite half-width values each, so a half-width state buffer holds numbers and not the
/// bit patterns (NaNs, whose payloads depend on operand order) of its `f32` neighbours.
fn pack_half_state(state: &[f32], format: StateFormat) -> Vec<f32> {
    let half = |v: f32| -> u32 {
        let bits = v.to_bits();
        match format {
            StateFormat::Bf16 => bits >> 16,
            _ => {
                let v = if v.abs() < 1e-3 { 0.125 } else { v };
                let bits = v.to_bits();
                let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                ((bits >> 16) & 0x8000) | ((exponent as u32) << 10) | ((bits >> 13) & 0x3ff)
            }
        }
    };
    state
        .chunks(2)
        .map(|pair| {
            let (a, b) = (half(pair[0]), half(*pair.get(1).unwrap_or(&0.125)));
            f32::from_bits(a | (b << 16))
        })
        .collect::<Vec<f32>>()
        .into_iter()
        .flat_map(|w| [w, 0.0])
        .collect()
}

fn first_difference(a: &[u32], b: &[u32]) -> Option<usize> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// **The card's own architecture**: every test here holds an architecture's multi-row kernels to that architecture's
/// one-token kernel, bit for bit; nothing is compared across architectures (their matrix units and so their goldens
/// differ, never these kernels' agreement with each other).
fn target_of(card: &Card) -> Target {
    match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 6) => Target::Sm86,
        (8, 9) => Target::Sm89,
        other => panic!("no kernels for compute capability {other:?}"),
    }
}

/// The decode kernel and the chunk kernel, loaded as the engine loads them (the decode kernel spills a few words
/// on sm_86, which the module map's bound would refuse).
fn kernels(card: &Arc<Card>) -> (Kernel, Vec<Kernel>) {
    kernels_in(card, StateFormat::F32)
}

/// [`kernels`] over a state stored in `format`.
fn kernels_in(card: &Arc<Card>, format: StateFormat) -> (Kernel, Vec<Kernel>) {
    let load = |kernel: PtxKernel| {
        let module = card.load_ptx(kernel.image.text()).unwrap();
        let function = module.function(&kernel.descriptor.name).unwrap();
        let at = function.attributes().unwrap();
        eprintln!(
            "{}: {} registers, {} local bytes, {} static shared bytes",
            kernel.descriptor.name, at.registers, at.local_bytes, at.static_shared_bytes
        );
        function
    };
    let width = STATE_WIDTH as u32;
    let target = target_of(card);
    (
        Kernel::Decode(load(
            delta_rule_f32_in(target, width, format, OutputGate::Silu, PageStride::Packed).unwrap(),
        )),
        vec![
            Kernel::Chunk {
                prepare: load(delta_prepare_f32(target, width).unwrap()),
                chain: load(delta_rule_chain_f32_in(target, width, format).unwrap()),
                finish: load(delta_finish_f32(target, width, OutputGate::Silu).unwrap()),
            },
            Kernel::Fused(load(
                delta_rule_chunk_f32_in(target, width, format, OutputGate::Silu).unwrap(),
            )),
        ],
    )
}

const ONE_CARD: Shape = Shape {
    value_heads: 48,
    key_heads: 16,
    coef_stride: 48,
};
const TP_RANK: Shape = Shape {
    value_heads: 12,
    key_heads: 12,
    coef_stride: 16,
};

/// **A NaN alpha or `dt_bias` reaches its own head's outputs and state, and nothing else** (the softplus's `ln` had
/// rebuilt a finite number from a NaN's bits and the threshold's ordered compare picked it, so a poisoned head decayed
/// by a plausible factor). Seat 1's alpha of head 5 at token 3 is NaN: that seat's head-5 outputs from token 3 on and
/// its head-5 state are NaN, its earlier outputs a clean run's bits. Head 9's `dt_bias` is NaN: every row's head-9
/// outputs and every seat's head-9 state are NaN. Every other output and state word is the clean run's bits.
///
/// **Mutation caught:** the NaN guard of `emit_ln` dropped.
#[test]
#[ignore = "opens card 0"]
fn a_nan_alpha_or_dt_bias_reaches_its_heads_outputs_and_state_alone() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let (decode, mut kernels) = kernels(&card);
    kernels.insert(0, decode);
    let runs = delta_rule_runs_f32_in(
        target_of(&card),
        STATE_WIDTH as u32,
        StateFormat::F32,
        OutputGate::Silu,
        PageStride::Packed,
    )
    .unwrap();
    let module = card.load_ptx(runs.image.text()).unwrap();
    kernels.push(Kernel::Runs(
        module.function(&runs.descriptor.name).unwrap(),
    ));
    let (shape, seats, tokens) = (ONE_CARD, 2usize, 17usize);
    let (vh, w) = (shape.value_heads, STATE_WIDTH);
    let clean = inputs(shape, seats, tokens, 0x0a11_ba5e_0000_0003);
    let mut poisoned = clean.clone();
    poisoned.alpha[(tokens + 3) * shape.coef_stride + 5] = f32::NAN;
    poisoned.dt_bias[9] = f32::NAN;
    let slot_of = |seat: usize| clean.slots[seat] as usize;
    for (index, kernel) in kernels.iter().enumerate() {
        let (clean_out, clean_state) = run(&card, kernel, &clean);
        let (out, state) = run(&card, kernel, &poisoned);
        let nan = |word: u32| f32::from_bits(word).is_nan();
        for row in 0..seats * tokens {
            let (seat, token) = (row / tokens, row % tokens);
            for head in 0..vh {
                let poisoned_here = head == 9 || (head == 5 && seat == 1 && token >= 3);
                for c in 0..w {
                    let i = (row * vh + head) * w + c;
                    if poisoned_here {
                        assert!(
                            nan(out[i]),
                            "kernel {index}: output row {row} head {head} [{c}] is a number"
                        );
                    } else {
                        assert_eq!(
                            out[i], clean_out[i],
                            "kernel {index}: output row {row} head {head} [{c}]"
                        );
                    }
                }
            }
        }
        let per_head = w * w;
        for (i, word) in state.iter().enumerate() {
            let (slot, head) = (i / (vh * per_head), (i / per_head) % vh);
            let seated = (0..seats).find(|seat| slot_of(*seat) == slot);
            let poisoned_here = seated.is_some() && (head == 9 || (head == 5 && seated == Some(1)));
            if poisoned_here {
                assert!(
                    nan(*word),
                    "kernel {index}: state slot {slot} head {head} word {i} is a number"
                );
            } else {
                assert_eq!(
                    *word, clean_state[i],
                    "kernel {index}: state slot {slot} head {head} word {i}"
                );
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn delta_rule_chunk_matches_the_decode_kernel_bit_for_bit() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    eprintln!("the card's architecture: {:?}", target_of(&card));
    let (old, news) = kernels(&card);
    let mut seed = 0x0de1_7a00_0000_0001u64;
    for (label, shape) in [("one card", ONE_CARD), ("tensor rank", TP_RANK)] {
        for (seats, tokens) in [
            (1usize, 1usize),
            (8, 1),
            (5, 1),
            (1, 2),
            (3, 2),
            (1, 17),
            (2, 17),
            (1, 128),
            (2, 128),
            (1, 256),
            (3, 256),
        ] {
            seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
            let inp = inputs(shape, seats, tokens, seed);
            let (want_out, want_state) = run(&card, &old, &inp);
            for new in &news {
                let (got_out, got_state) = run(&card, new, &inp);
                assert_eq!(
                    first_difference(&want_out, &got_out),
                    None,
                    "{label} seats={seats} tokens={tokens}: output"
                );
                assert_eq!(
                    first_difference(&want_state, &got_state),
                    None,
                    "{label} seats={seats} tokens={tokens}: state"
                );
                let nan = got_out
                    .iter()
                    .filter(|w| f32::from_bits(**w).is_nan())
                    .count();
                eprintln!(
                    "{label} seats={seats} tokens={tokens}: {} outputs and {} state words bit-identical ({nan} NaN outputs)",
                    got_out.len(),
                    got_state.len()
                );
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn delta_rule_chunk_matches_the_decode_kernel_over_half_width_states() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let mut seed = 0x0de1_7a00_0000_0002u64;
    for format in [StateFormat::F16, StateFormat::Bf16] {
        let (old, news) = kernels_in(&card, format);
        for (seats, tokens) in [(1usize, 1usize), (2, 17), (1, 128), (2, 256)] {
            seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
            let mut inp = inputs(TP_RANK, seats, tokens, seed);
            inp.state = pack_half_state(&inp.state, format);
            let (want_out, want_state) = run(&card, &old, &inp);
            for new in &news {
                let (got_out, got_state) = run(&card, new, &inp);
                assert_eq!(
                    first_difference(&want_out, &got_out),
                    None,
                    "{format:?} seats={seats} tokens={tokens} fused={}: output",
                    matches!(new, Kernel::Fused(_))
                );
                assert_eq!(
                    first_difference(&want_state, &got_state),
                    None,
                    "{format:?} seats={seats} tokens={tokens}: state"
                );
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn delta_rule_cut_into_launches_equals_the_whole_run() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let (_, news) = kernels(&card);
    for new in &news {
        for (shape, tokens, cuts) in [
            (ONE_CARD, 17usize, (0..=17).collect::<Vec<usize>>()),
            (ONE_CARD, 256, vec![0, 128, 256]),
            (ONE_CARD, 256, vec![0, 5, 16, 17, 100, 255, 256]),
            (TP_RANK, 40, vec![0, 1, 2, 3, 19, 35, 40]),
        ] {
            let inp = inputs(shape, 2, tokens, 0x5eed_0000 + tokens as u64);
            let (whole_out, whole_state) = run(&card, new, &inp);
            let inner = shape.value_heads * STATE_WIDTH;
            let mut state = inp.state.clone();
            for seat in 0..2 {
                for pair in cuts.windows(2) {
                    let piece = inp.cut(seat, pair[0], pair[1], &state);
                    let (out, after) = run(&card, new, &piece);
                    state = after.iter().map(|w| f32::from_bits(*w)).collect();
                    let from = (seat * tokens + pair[0]) * inner;
                    assert_eq!(
                        first_difference(&whole_out[from..from + out.len()], &out),
                        None,
                        "tokens={tokens} seat={seat} piece {pair:?}: output"
                    );
                }
            }
            let state_bits: Vec<u32> = state.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                first_difference(&whole_state, &state_bits),
                None,
                "tokens={tokens}: state"
            );
            eprintln!(
                "tokens={tokens} cut at {cuts:?}: every piece and the final state equal the whole run"
            );
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn delta_rule_timing() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let (old, news) = kernels(&card);
    let new = &news[0];
    let time = |kernel: &Kernel, inp: &Inputs, d: &Loaded| {
        launch(kernel, inp, d);
        let (start, stop) = (card.create_event().unwrap(), card.create_event().unwrap());
        start.record(None).unwrap();
        for _ in 0..20 {
            launch(kernel, inp, d);
        }
        stop.record(None).unwrap();
        stop.synchronize().unwrap();
        f64::from(stop.elapsed_ms_since(&start).unwrap()) * 1000.0 / 20.0
    };
    for (label, shape, seats, tokens) in [
        ("one card", ONE_CARD, 1usize, 128usize),
        ("one card", ONE_CARD, 1, 256),
        ("one card", ONE_CARD, 1, 66),
        ("one card", ONE_CARD, 1, 2),
        ("one card", ONE_CARD, 8, 2),
        ("one card", ONE_CARD, 8, 1),
        ("one card", ONE_CARD, 1, 1),
        ("one card", ONE_CARD, 32, 1),
        ("one card", ONE_CARD, 4, 128),
        ("tensor rank", TP_RANK, 1, 128),
        ("tensor rank", TP_RANK, 1, 256),
        ("tensor rank", TP_RANK, 8, 1),
    ] {
        let inp = inputs(shape, seats, tokens, 7);
        let d = upload(&card, &inp);
        let (t_old, t_new) = (time(&old, &inp, &d), time(new, &inp, &d));
        eprintln!(
            "{label} seats={seats} tokens={tokens}: delta_rule_f32 {t_old:.1} us, chunk kernels {t_new:.1} us ({:.2}x)",
            t_old / t_new
        );
    }
}
