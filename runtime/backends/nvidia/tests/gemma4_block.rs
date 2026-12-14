// =============================================================================
// File: gemma4_block.rs
// Description: The Gemma 4 block's kernels on a card answer their host references bit for bit: the norms that feed a
//              Q4_0 product (their activation blocks the CPU oracle's quantiser's), the sandwich norms and the output
//              scale, the tanh GeGLU, the head norms and the rotary with an owning layer's key and value heads written
//              at their place of the pool (side by side in a position-major row, or a whole row head-major), and the
//              per-layer inputs.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test gemma4_block -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::sync::Arc;
use tenta_backend_cpu::gemma4_oracle;
use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::bf16_gemm::f32_to_bf16_bits;
use tenta_backend_nvidia::emitter::kernels::gemma4_kernels::{
    ActivationBlocks, PER_LAYER_WIDTH, SandwichThen, geglu_launch_config, gelu_tanh_reference,
    gemma4_geglu_f32, gemma4_head_prep_bf16, gemma4_head_prep_f32, gemma4_norm_f32,
    gemma4_per_layer_inputs_f32, gemma4_sandwich_bf16_u, gemma4_sandwich_f32,
    head_prep_launch_config, head_reference, per_layer_constants, per_layer_launch_config,
    per_layer_reference, register_columns, row_launch_config, sandwich_reference,
};
use tenta_backend_nvidia::emitter::kernels::mxfp4_quantize;
use tenta_backend_nvidia::emitter::kernels::rms_norm::rms_norm_reference;
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

/// Gemma 4's norm epsilon.
const EPS: f32 = 1e-6;

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A value of either sign between 2^-6 and 4.
    fn value(&mut self) -> f32 {
        let bits = self.next();
        let magnitude =
            (1.0 + (bits & 0xffff) as f32 / 65_536.0) * 2f32.powi((bits >> 16) as i32 % 8 - 6);
        if bits >> 31 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// A gain near one.
    fn gain(&mut self) -> f32 {
        0.5 + (self.next() & 0xffff) as f32 / 65_536.0
    }

    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.value()).collect()
    }

    fn gains(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.gain()).collect()
    }
}

struct Bench {
    card: Arc<Card>,
    target: Target,
}

impl Bench {
    fn load(&self, ptx: PtxKernel) -> (Arc<LoadedModule>, Function) {
        let module = self.card.load_ptx(ptx.image.text()).expect("module");
        let function = module.function(&ptx.descriptor.name).expect("function");
        (module, function)
    }

    fn upload(&self, data: &[u8]) -> DeviceBuffer {
        let buffer = self.card.alloc(data.len().max(4)).expect("alloc");
        buffer.write(data).expect("write");
        buffer
    }

    fn floats(&self, values: &[f32]) -> DeviceBuffer {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload(&bytes)
    }

    fn zeros(&self, bytes: usize) -> DeviceBuffer {
        self.upload(&vec![0_u8; bytes])
    }

    fn run(&self, function: &Function, config: LaunchConfig, args: &[Arg<'_>]) {
        function
            .launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                args,
                None,
            )
            .expect("launch");
        self.card.synchronize().expect("sync");
    }
}

fn read_bytes(buffer: &DeviceBuffer, count: usize) -> Vec<u8> {
    let mut out = vec![0_u8; count];
    buffer.read(&mut out).expect("read");
    out
}

fn read_floats(buffer: &DeviceBuffer, count: usize) -> Vec<f32> {
    read_bytes(buffer, count * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn bits(value: f32) -> Arg<'static> {
    Arg::U32(value.to_bits())
}

/// The card's activation blocks of `rows` rows of `columns` against the CPU oracle's quantiser of `expected`.
fn assert_blocks(
    what: &str,
    codes: &DeviceBuffer,
    records: &DeviceBuffer,
    expected: &[f32],
    rows: usize,
    columns: usize,
) {
    let (want_codes, want_scales, _) =
        gemma4_oracle::q8_blocks(expected, rows, columns, 32).expect("oracle blocks");
    let got_codes = read_bytes(codes, rows * columns);
    let differing = got_codes
        .iter()
        .zip(&want_codes)
        .filter(|(a, b)| **a != **b as u8)
        .count();
    assert_eq!(differing, 0, "{what}: {differing} codes differ");
    let got_records = read_bytes(records, rows * columns / 32 * 8);
    for (block, record) in got_records.as_chunks::<8>().0.iter().enumerate() {
        let scale = f32::from_le_bytes(record[..4].try_into().expect("four"));
        let sum = i32::from_le_bytes(record[4..].try_into().expect("four"));
        assert_eq!(
            scale.to_bits(),
            want_scales[block].to_bits(),
            "{what}: block {block}'s scale"
        );
        let own: i32 = want_codes[block * 32..block * 32 + 32]
            .iter()
            .map(|&c| i32::from(c))
            .sum();
        assert_eq!(sum, own, "{what}: block {block}'s code sum");
    }
}

fn assert_floats(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let differing: Vec<usize> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
        .map(|(index, _)| index)
        .collect();
    assert!(
        differing.is_empty(),
        "{what}: {} values differ, the first at {} ({} against {})",
        differing.len(),
        differing[0],
        got[differing[0]],
        want[differing[0]]
    );
}

/// The four activation forms a row kernel writes.
const FORMS: [ActivationBlocks; 4] = [
    ActivationBlocks::Q8,
    ActivationBlocks::Mxfp4,
    ActivationBlocks::F32,
    ActivationBlocks::Bf16,
];

/// **What a row kernel wrote in `form` is the form of `values`** (`m` rows of `w`): the oracle's `Q8` blocks, the device
/// quantiser's MXFP4 blocks of the same values (`mxfp4_quantize_f32`, held to Quark's reference by its own test), or the
/// values themselves.
#[allow(clippy::too_many_arguments)]
fn assert_form(
    bench: &Bench,
    form: ActivationBlocks,
    what: &str,
    (codes, records): (&DeviceBuffer, &DeviceBuffer),
    values: &[f32],
    m: usize,
    w: usize,
) {
    match form {
        ActivationBlocks::Q8 => assert_blocks(what, codes, records, values, m, w),
        ActivationBlocks::F32 => assert_floats(what, &read_floats(codes, w * m), values),
        ActivationBlocks::Bf16 => {
            let want: Vec<u8> = values
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            assert_eq!(read_bytes(codes, w * m * 2), want, "{what}: BF16 rows");
        }
        ActivationBlocks::Mxfp4 => {
            let (_module, quantize) = bench
                .load(mxfp4_quantize::mxfp4_quantize_f32(bench.target).expect("the quantiser"));
            let x = bench.floats(values);
            let (data, scale) = (bench.zeros(w * m / 2), bench.zeros(w * m / 32));
            bench.run(
                &quantize,
                mxfp4_quantize::launch_config(w as u32, m as u32).expect("the quantiser's launch"),
                &[
                    Arg::Ptr(&x),
                    Arg::Ptr(&data),
                    Arg::Ptr(&scale),
                    Arg::U32(w as u32),
                    Arg::U32(m as u32),
                ],
            );
            assert_eq!(
                read_bytes(codes, w * m / 2),
                read_bytes(&data, w * m / 2),
                "{what}: MXFP4 codes"
            );
            assert_eq!(
                read_bytes(records, w * m / 32),
                read_bytes(&scale, w * m / 32),
                "{what}: E8M0 scales"
            );
        }
    }
}

fn bench() -> Bench {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    Bench { card, target }
}

/// **The norms that feed a product answer the reference's rows and the oracle's quantiser** (ignored: a card), in each
/// activation form (`Q8`, MXFP4 and `f32`): the
/// plain norm and the entry's (the embedding scale first, written back), and the sandwich's three junctions (after the
/// attention, after the feed-forward, at a layer's end with its output scale).
#[test]
#[ignore = "a card"]
fn the_norms_and_sandwiches_answer_their_references_bit_for_bit() {
    let bench = bench();
    let mut draw = Draw(0x9e37_79b9);
    for (w, m) in [
        (1536_usize, 1_usize),
        (1536, 7),
        (2560, 3),
        (3840, 1),
        (3840, 4),
    ] {
        let x = draw.values(w * m);
        let u = draw.values(w * m);
        let (gain, next_gain) = (draw.gains(w), draw.gains(w));
        let config = row_launch_config(w as u32, m as u32).expect("rows");
        for (entry, form) in [false, true]
            .into_iter()
            .flat_map(|entry| FORMS.map(|form| (entry, form)))
        {
            let (_module, function) =
                bench.load(gemma4_norm_f32(bench.target, entry, form).expect("norm"));
            let (xb, gb) = (bench.floats(&x), bench.floats(&gain));
            let (codes, records) = (bench.zeros(w * m * 4), bench.zeros(w * m / 32 * 8));
            let scale = 39.191_835_f32;
            let mut args = vec![
                Arg::Ptr(&xb),
                Arg::Ptr(&gb),
                Arg::Ptr(&codes),
                Arg::Ptr(&records),
                Arg::U32(w as u32),
                bits(EPS),
            ];
            if entry {
                args.push(bits(scale));
            }
            bench.run(&function, config, &args);
            let state: Vec<f32> = if entry {
                x.iter().map(|v| v * scale).collect()
            } else {
                x.clone()
            };
            let normed: Vec<f32> = state
                .chunks_exact(w)
                .flat_map(|row| rms_norm_reference(row, &gain, EPS))
                .collect();
            let what = format!("norm {w}x{m} entry {entry} {form:?}");
            assert_floats(&what, &read_floats(&xb, w * m), &state);
            assert_form(&bench, form, &what, (&codes, &records), &normed, m, w);
        }
        for ((then, scaled), columns, form) in [
            (SandwichThen::Norm, false),
            (SandwichThen::Norm, true),
            (SandwichThen::Plain, false),
        ]
        .into_iter()
        .flat_map(|junction| {
            [None, register_columns(w as u32)]
                .into_iter()
                .flat_map(move |columns| FORMS.map(|form| (junction, columns, form)))
        }) {
            let (_module, function) = bench.load(
                gemma4_sandwich_f32(bench.target, then, scaled, columns, form, None)
                    .expect("sandwich"),
            );
            let (xb, ub, pb, nb) = (
                bench.floats(&x),
                bench.floats(&u),
                bench.floats(&gain),
                bench.floats(&next_gain),
            );
            let (codes, records) = (bench.zeros(w * m * 4), bench.zeros(w * m / 32 * 8));
            let scale = 0.712_5_f32;
            bench.run(
                &function,
                config,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&ub),
                    Arg::Ptr(&pb),
                    Arg::Ptr(&nb),
                    Arg::Ptr(&codes),
                    Arg::Ptr(&records),
                    Arg::U32(w as u32),
                    bits(EPS),
                    bits(scale),
                ],
            );
            let state: Vec<f32> = x
                .chunks_exact(w)
                .zip(u.chunks_exact(w))
                .flat_map(|(x, u)| sandwich_reference(x, u, &gain, scaled.then_some(scale), EPS))
                .collect();
            let fed: Vec<f32> = match then {
                SandwichThen::Norm => state
                    .chunks_exact(w)
                    .flat_map(|row| rms_norm_reference(row, &next_gain, EPS))
                    .collect(),
                SandwichThen::Plain => state.clone(),
            };
            let what =
                format!("sandwich {then:?} scaled {scaled} columns {columns:?} {w}x{m} {form:?}");
            assert_floats(&what, &read_floats(&xb, w * m), &state);
            assert_form(&bench, form, &what, (&codes, &records), &fed, m, w);
        }
        println!("{w} by {m}: the norms and the sandwiches answer their references");
    }
}

/// **The BF16-update sandwiches (`f32` residual `x`, BF16 update `u`) and BF16 head prep answer their host references
/// bit for bit** (ignored: a card): verifies `gemma4_sandwich_bf16_u` (loop and register forms across all three
/// junctions) and `gemma4_head_prep_bf16` (256 and 512, owning and shared).
#[test]
#[ignore = "a card"]
fn the_bf16_sandwiches_and_head_prep_answer_their_references_bit_for_bit() {
    let bench = bench();
    let mut draw = Draw(0xbf16_cafe);
    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect()
    };
    let round_bf16 = |v: f32| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16);
    for (w, m) in [(1536_usize, 1_usize), (1536, 7), (5376, 3)] {
        let x: Vec<f32> = draw.values(w * m);
        let u: Vec<f32> = draw.values(w * m).into_iter().map(round_bf16).collect();
        let (gain, next_gain) = (draw.gains(w), draw.gains(w));
        let config = row_launch_config(w as u32, m as u32).expect("rows");
        for ((then, scaled), columns) in [
            (SandwichThen::Norm, false),
            (SandwichThen::Norm, true),
            (SandwichThen::Plain, false),
        ]
        .into_iter()
        .flat_map(|j| {
            [None, register_columns(w as u32)]
                .into_iter()
                .map(move |c| (j, c))
        }) {
            let (_m, func) = bench.load(
                gemma4_sandwich_bf16_u(
                    bench.target,
                    then,
                    scaled,
                    columns,
                    ActivationBlocks::Bf16,
                    None,
                )
                .expect("sandwich bf16u"),
            );
            let (xb, ub) = (bench.floats(&x), bench.upload(&to_bf16_bytes(&u)));
            let (pb, nb) = (bench.floats(&gain), bench.floats(&next_gain));
            let (codes, records) = (bench.zeros(w * m * 4), bench.zeros(w * m / 32 * 8));
            let scale = 0.712_5_f32;
            bench.run(
                &func,
                config,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&ub),
                    Arg::Ptr(&pb),
                    Arg::Ptr(&nb),
                    Arg::Ptr(&codes),
                    Arg::Ptr(&records),
                    Arg::U32(w as u32),
                    bits(EPS),
                    bits(scale),
                ],
            );
            let state: Vec<f32> = x
                .chunks_exact(w)
                .zip(u.chunks_exact(w))
                .flat_map(|(x, u)| sandwich_reference(x, u, &gain, scaled.then_some(scale), EPS))
                .collect();
            let fed: Vec<f32> = match then {
                SandwichThen::Norm => state
                    .chunks_exact(w)
                    .flat_map(|row| rms_norm_reference(row, &next_gain, EPS))
                    .collect(),
                SandwichThen::Plain => state.clone(),
            };
            let what = format!("bf16u sandwich {then:?} scaled {scaled} cols {columns:?} {w}x{m}");
            let got_x = read_floats(&xb, w * m);
            assert_eq!(
                got_x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{what}: x"
            );
            assert_form(
                &bench,
                ActivationBlocks::Bf16,
                &what,
                (&codes, &records),
                &fed,
                m,
                w,
            );
        }
    }
    // Head prep BF16: compare against gemma4_head_prep_f32 on identical BF16-rounded Q/K/V inputs
    for head in [256_u32, 512_u32] {
        for owning in [false, true] {
            let (m, qh, kvh) = (3_usize, 4_usize, 2_usize);
            let qv: Vec<f32> = draw
                .values(m * qh * head as usize)
                .into_iter()
                .map(round_bf16)
                .collect();
            let kv: Vec<f32> = draw
                .values(m * kvh * head as usize)
                .into_iter()
                .map(round_bf16)
                .collect();
            let vv: Vec<f32> = draw
                .values(m * kvh * head as usize)
                .into_iter()
                .map(round_bf16)
                .collect();
            let qg = draw.gains(head as usize);
            let kg = draw.gains(head as usize);
            let ang = draw.values(m * head as usize);
            let (_m1, f32_k) =
                bench.load(gemma4_head_prep_f32(bench.target, head, owning).unwrap());
            let (_m2, bf16_k) =
                bench.load(gemma4_head_prep_bf16(bench.target, head, owning).unwrap());
            let (q32, k32, v32) = (bench.floats(&qv), bench.floats(&kv), bench.floats(&vv));
            let (q16, k16, v16) = (
                bench.upload(&to_bf16_bytes(&qv)),
                bench.upload(&to_bf16_bytes(&kv)),
                bench.upload(&to_bf16_bytes(&vv)),
            );
            let (qgb, kgb, angb) = (bench.floats(&qg), bench.floats(&kg), bench.floats(&ang));
            let pitch = kvh as u32 * head;
            let pool_bytes = 2 * 16 * pitch as usize * 2;
            let (qo_a, kp_a, vp_a) = (
                bench.zeros(m * qh * head as usize * 2),
                bench.zeros(pool_bytes),
                bench.zeros(pool_bytes),
            );
            let (qo_b, kp_b, vp_b) = (
                bench.zeros(m * qh * head as usize * 2),
                bench.zeros(pool_bytes),
                bench.zeros(pool_bytes),
            );
            let table = bench.upload(
                &[0_u32, 1, 0, 1, 0, 1]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let pos = bench.upload(
                &[0_u32, 5, 17]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let orig = bench.upload(
                &[0_u32, 0, 0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let cfg =
                head_prep_launch_config(m as u32, qh as u32, kvh as u32, owning, head).unwrap();
            let run_hp = |func: &Function,
                          q: &DeviceBuffer,
                          k: &DeviceBuffer,
                          v: &DeviceBuffer,
                          qo: &DeviceBuffer,
                          kp: &DeviceBuffer,
                          vp: &DeviceBuffer| {
                bench.run(
                    func,
                    cfg,
                    &[
                        Arg::Ptr(q),
                        Arg::Ptr(k),
                        Arg::Ptr(v),
                        Arg::Ptr(&qgb),
                        Arg::Ptr(&kgb),
                        Arg::Ptr(&angb),
                        Arg::Ptr(qo),
                        Arg::Ptr(kp),
                        Arg::Ptr(vp),
                        Arg::Ptr(&table),
                        Arg::Ptr(&pos),
                        Arg::Ptr(&orig),
                        Arg::U32(qh as u32),
                        Arg::U32(kvh as u32),
                        Arg::U32(pitch),
                        Arg::U32(head),
                        Arg::U32(pitch),
                        Arg::U32(2),
                        bits(EPS),
                    ],
                );
            };
            run_hp(&f32_k, &q32, &k32, &v32, &qo_a, &kp_a, &vp_a);
            run_hp(&bf16_k, &q16, &k16, &v16, &qo_b, &kp_b, &vp_b);
            assert_eq!(
                read_bytes(&qo_b, m * qh * head as usize * 2),
                read_bytes(&qo_a, m * qh * head as usize * 2),
                "head_prep bf16 q h={head} owning={owning}"
            );
            if owning {
                assert_eq!(
                    read_bytes(&kp_b, pool_bytes),
                    read_bytes(&kp_a, pool_bytes),
                    "head_prep bf16 k h={head}"
                );
                assert_eq!(
                    read_bytes(&vp_b, pool_bytes),
                    read_bytes(&vp_a, pool_bytes),
                    "head_prep bf16 v h={head}"
                );
            }
        }
    }
    println!(
        "BF16 norms, sandwiches (loop & reg) and head_prep (256/512): bit-identical to references"
    );
}

/// **The tanh GeGLU answers its reference** (ignored: a card): the feed-forward's gate and up, and the per-layer gate
/// against its slice of the per-layer inputs (rows 35 slices apart), quantised for the next product.
#[test]
#[ignore = "a card"]
fn the_geglu_answers_its_reference_bit_for_bit() {
    let bench = bench();
    for form in FORMS {
        let (_module, function) = bench.load(gemma4_geglu_f32(bench.target, form).expect("geglu"));
        let mut draw = Draw(0x2545_f491);
        let layers = 35_usize;
        // `(w, m, a_row, b_row, layer)`: the feed-forward, and the per-layer gate inside a wider row of its own
        for (w, m, a_row, b_row, layer) in [
            (6144_usize, 1_usize, 6144_usize, 6144_usize, 0_usize),
            (12288, 5, 12288, 12288, 0),
            (256, 3, 384, layers * 256, 17),
        ] {
            let a = draw.values(a_row * m);
            let b = draw.values(b_row * m);
            let (ab, bb) = (bench.floats(&a), bench.floats(&b));
            let b_at = bb
                .view(layer * 256 * 4, (b_row * m - layer * 256) * 4)
                .expect("view");
            let (codes, records) = (bench.zeros(w * m * 4), bench.zeros(w * m / 32 * 8));
            let config = geglu_launch_config(w as u32, m as u32, a_row as u32, b_row as u32)
                .expect("geglu launch");
            bench.run(
                &function,
                config,
                &[
                    Arg::Ptr(&ab),
                    Arg::View(&b_at),
                    Arg::Ptr(&codes),
                    Arg::Ptr(&records),
                    Arg::U32(w as u32),
                    Arg::U32(a_row as u32),
                    Arg::U32(b_row as u32),
                    Arg::U32(m as u32),
                ],
            );
            let product: Vec<f32> = (0..m)
                .flat_map(|row| {
                    let (a, b) = (&a, &b);
                    (0..w).map(move |column| {
                        gelu_tanh_reference(a[row * a_row + column])
                            * b[row * b_row + layer * 256 + column]
                    })
                })
                .collect();
            assert_form(
                &bench,
                form,
                &format!("geglu {w}x{m} {form:?}"),
                (&codes, &records),
                &product,
                m,
                w,
            );
            println!("geglu {w} by {m} {form:?}: the reference's blocks");
        }
    }
}

/// **The head norms and the rotary answer their reference** (ignored: a card): a sliding layer's 256-wide heads and a
/// full layer's 512-wide ones, an owning layer's queries, keys and values and a shared layer's queries alone; keys and
/// values rounded to `f16` at their places of the pools (row `r` at slot `r` of a shuffled block, its heads side by
/// side), and nothing else of the pools written.
#[test]
#[ignore = "a card"]
fn the_head_preparation_answers_its_reference_bit_for_bit() {
    let bench = bench();
    let mut draw = Draw(0x1234_5678);
    // a row at slot `row` of one block: at most a block's sixteen rows
    let m = 3_usize;
    assert!(m <= 16, "a row a slot of one block");
    // E2B's eight query heads and one key/value head, E4B's layout of two, the 12B's sliding sixteen over eight and the
    // 31B's full thirty-two over four
    for (head, owning, q_heads, kv_heads) in [
        (256_usize, true, 8_usize, 1_usize),
        (256, false, 8, 1),
        (512, true, 8, 1),
        (512, false, 8, 1),
        (256, true, 4, 2),
        (512, true, 4, 2),
        (256, true, 16, 8),
        (512, true, 32, 4),
    ] {
        let (_module, function) =
            bench.load(gemma4_head_prep_f32(bench.target, head as u32, owning).expect("head prep"));
        let q = draw.values(m * q_heads * head);
        let k = draw.values(m * kv_heads * head);
        let v = draw.values(m * kv_heads * head);
        let (q_gain, k_gain) = (draw.gains(head), draw.gains(head));
        // a row's angles: cosines then sines of a position's pairs
        let angles: Vec<f32> = (0..m)
            .flat_map(|row| {
                let half = head / 2;
                let turn = move |pair: usize| {
                    (row * 7 + 3) as f64 * 10_000_f64.powf(-2.0 * pair as f64 / head as f64)
                };
                (0..half)
                    .map(move |pair| turn(pair).cos() as f32)
                    .chain((0..half).map(move |pair| turn(pair).sin() as f32))
            })
            .collect();
        let (qb, kb, vb) = (bench.floats(&q), bench.floats(&k), bench.floats(&v));
        let (qg, kg, ab) = (
            bench.floats(&q_gain),
            bench.floats(&k_gain),
            bench.floats(&angles),
        );
        let q_out = bench.zeros(q.len() * 2);
        // the pools: a block a row, row `r` at slot `r` of block `(r + 1) % m`, its heads side by side
        let pitch = kv_heads * head;
        let pool_bytes = m * 16 * pitch * 2;
        let (k_pool, v_pool) = (bench.zeros(pool_bytes), bench.zeros(pool_bytes));
        let words = |values: &[u32]| {
            bench.upload(
                &values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        };
        let block_of = |row: usize| (row + 1) % m;
        let table = words(&(0..m).map(|row| block_of(row) as u32).collect::<Vec<u32>>());
        let positions = words(&(0..m as u32).collect::<Vec<u32>>());
        let origins = words(&vec![0; m]);
        let config = head_prep_launch_config(
            m as u32,
            q_heads as u32,
            kv_heads as u32,
            owning,
            head as u32,
        )
        .expect("head launch");
        bench.run(
            &function,
            config,
            &[
                Arg::Ptr(&qb),
                Arg::Ptr(&kb),
                Arg::Ptr(&vb),
                Arg::Ptr(&qg),
                Arg::Ptr(&kg),
                Arg::Ptr(&ab),
                Arg::Ptr(&q_out),
                Arg::Ptr(&k_pool),
                Arg::Ptr(&v_pool),
                Arg::Ptr(&table),
                Arg::Ptr(&positions),
                Arg::Ptr(&origins),
                Arg::U32(q_heads as u32),
                Arg::U32(kv_heads as u32),
                Arg::U32(pitch as u32),
                Arg::U32(head as u32),
                Arg::U32(pitch as u32),
                Arg::U32(1),
                bits(EPS),
            ],
        );
        let row_angles = |row: usize| &angles[row * head..(row + 1) * head];
        // the queries rounded to `f16` as the attention rounded an `f32` query
        let want_q: Vec<u16> = q
            .chunks_exact(head)
            .enumerate()
            .flat_map(|(index, one)| {
                head_reference(one, Some(&q_gain), Some(row_angles(index / q_heads)), EPS)
            })
            .map(tenta_quant::f32_to_fp16)
            .collect();
        let what = format!("head {head} owning {owning} heads {q_heads}/{kv_heads}");
        let got_q: Vec<u16> = read_bytes(&q_out, q.len() * 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| u16::from_le_bytes(*half))
            .collect();
        let differing = got_q.iter().zip(&want_q).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "{what} queries: {differing} halves differ");
        for (name, values, gain, turned, pool) in [
            ("keys", &k, Some(&k_gain[..]), true, &k_pool),
            ("values", &v, None, false, &v_pool),
        ] {
            // a row's heads at slot `row` of its block; a shared layer writes nothing
            let mut want = vec![0_u16; pool_bytes / 2];
            if owning {
                for (index, one) in values.chunks_exact(head).enumerate() {
                    let row = index / kv_heads;
                    let at = block_of(row) * 16 * pitch + row * pitch + index % kv_heads * head;
                    for (slot, value) in want[at..at + head].iter_mut().zip(head_reference(
                        one,
                        gain,
                        turned.then(|| row_angles(row)),
                        EPS,
                    )) {
                        *slot = tenta_quant::f32_to_fp16(value);
                    }
                }
            }
            let got: Vec<u16> = read_bytes(pool, pool_bytes)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|half| u16::from_le_bytes(*half))
                .collect();
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "{what} {name}: {differing} halves of the pool differ"
            );
        }
        println!("{what}: the reference's heads");
    }
}

/// **The per-layer inputs answer their reference** (ignored: a card): E2B's 35 slices a row, the projection scaled
/// and normed, the gathered table row scaled, summed and halved by the CPU's constants; and a launch of the last 20
/// slices of every other row (each seat's last row of two-row seats, the slices past the cut) answers the same bits
/// there and writes no other slice.
#[test]
#[ignore = "a card"]
fn the_per_layer_inputs_answer_their_reference_bit_for_bit() {
    let bench = bench();
    let (_module, function) =
        bench.load(gemma4_per_layer_inputs_f32(bench.target).expect("per-layer"));
    let mut draw = Draw(0x0bad_cafe);
    let (layers, width) = (35_usize, PER_LAYER_WIDTH as usize);
    let constants = per_layer_constants(1536, width);
    for m in [1_usize, 4] {
        let projected = draw.values(m * layers * width);
        let table = draw.values(m * layers * width);
        let gain = draw.gains(width);
        let (pb, tb, gb) = (
            bench.floats(&projected),
            bench.floats(&table),
            bench.floats(&gain),
        );
        let out = bench.zeros(projected.len() * 4);
        let config = per_layer_launch_config(m as u32, layers as u32, width as u32, layers as u32)
            .expect("per-layer launch");
        bench.run(
            &function,
            config,
            &[
                Arg::Ptr(&pb),
                Arg::Ptr(&tb),
                Arg::Ptr(&gb),
                Arg::Ptr(&out),
                bits(EPS),
                bits(constants[0]),
                bits(constants[1]),
                bits(constants[2]),
                Arg::U32(layers as u32),
            ],
        );
        let want: Vec<f32> = projected
            .chunks_exact(width)
            .zip(table.chunks_exact(width))
            .flat_map(|(projected, table)| {
                per_layer_reference(projected, table, &gain, EPS, constants)
            })
            .collect();
        assert_floats(
            &format!("per-layer {m}"),
            &read_floats(&out, projected.len()),
            &want,
        );
        // each seat's last row of two-row seats, the slices past a cut after 15 layers
        let (per, first) = (2_usize, 15_usize);
        if m >= per {
            let at = ((per - 1) * layers + first) * width * 4;
            let sentinel = f32::from_bits(0x7fbf_0001);
            let some = bench.floats(&vec![sentinel; projected.len()]);
            let (pv, tv, sv) = (
                pb.view(at, pb.len() - at).expect("view"),
                tb.view(at, tb.len() - at).expect("view"),
                some.view(at, some.len() - at).expect("view"),
            );
            let config = per_layer_launch_config(
                (m / per) as u32,
                (layers - first) as u32,
                width as u32,
                (per * layers) as u32,
            )
            .expect("a launch of each seat's last row");
            bench.run(
                &function,
                config,
                &[
                    Arg::View(&pv),
                    Arg::View(&tv),
                    Arg::Ptr(&gb),
                    Arg::View(&sv),
                    bits(EPS),
                    bits(constants[0]),
                    bits(constants[1]),
                    bits(constants[2]),
                    Arg::U32((per * layers) as u32),
                ],
            );
            let got = read_floats(&some, projected.len());
            for (slice, (got, want)) in got
                .chunks_exact(width)
                .zip(want.chunks_exact(width))
                .enumerate()
            {
                let (row, layer) = (slice / layers, slice % layers);
                if row % per == per - 1 && layer >= first {
                    assert_floats(&format!("per-layer {m}, slice {slice}"), got, want);
                } else {
                    assert!(
                        got.iter().all(|v| v.to_bits() == sentinel.to_bits()),
                        "per-layer {m}: slice {slice} of row {row} was written"
                    );
                }
            }
        }
        println!("{m} rows of {layers} slices: the reference's per-layer inputs");
    }
}

/// **An owning layer's keys and values land at their place of the pool, bit for bit, and nowhere else** (ignored: a
/// card), for every layout Gemma 4's program writes: E2B's rows of 512 (two one-head sliding layers in a row's halves, a
/// one-head full layer filling a row), E4B's rows of 1,024 (two two-head sliding layers in a row's halves, a two-head
/// full layer filling a row head-major) and a sliding layer of eight heads of 256 filling a row of 2,048 (the 12B's). A
/// sliding layer's heads lie side by side at its place of a position-major row (`slot_stride = pitch`, `head_stride =
/// head`); a full layer's are the plain attention's head-major block (`slot_stride = head`, `head_stride = 16 head`).
/// Rows at shuffled blocks and scattered positions, two of them reading their entry past their lane's origin; every
/// other element of the pool keeps its fill.
///
/// **Mutation caught:** the pitch read as the layer's width, the slot or the head left out of the address, the strides
/// swapped, a key head written to the value pool, or a row's table entry read past its lane's origin.
#[test]
#[ignore = "a card"]
fn the_head_preparation_writes_keys_and_values_at_their_place_of_the_pool() {
    let bench = bench();
    let mut draw = Draw(0x5eed_1234);
    let (block_positions, blocks, max_blocks) = (16_usize, 6_usize, 4_usize);
    let fill = 0x3c00_u16;
    let positions: Vec<u32> = vec![0, 18, 33, 47, 5];
    // where each row's table row begins (a ring's dropped blocks): rows 1 and 3 read their entry that many before
    let origins: Vec<u32> = vec![0, 1, 0, 2, 0];
    let m = positions.len();
    // each row's table: four shuffled blocks of the six
    let table: Vec<u32> = (0..m)
        .flat_map(|row| (0..max_blocks).map(move |b| ((b * 5 + row * 2 + 3) % blocks) as u32))
        .collect();
    let block_of = |row: usize| {
        table[row * max_blocks + positions[row] as usize / block_positions - origins[row] as usize]
            as usize
    };
    // no two rows write one place, or the card's order of their writes would decide the pool
    let places: std::collections::BTreeSet<(usize, u32)> = (0..m)
        .map(|row| (block_of(row), positions[row] % block_positions as u32))
        .collect();
    assert_eq!(places.len(), m, "two rows write one place");
    let halves = |bytes: &[u8]| -> Vec<u16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|h| u16::from_le_bytes(*h))
            .collect()
    };
    let up_halves = |values: &[u16]| {
        let bytes: Vec<u8> = values.iter().flat_map(|h| h.to_le_bytes()).collect();
        bench.upload(&bytes)
    };
    let words = |values: &[u32]| {
        bench.upload(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    };
    let (tb, pb, ob) = (words(&table), words(&positions), words(&origins));
    // (the row's pitch, its layers: (offset, heads, head, head-major))
    type Layer = (usize, usize, usize, bool);
    let cases: [(usize, &[Layer]); 5] = [
        (512, &[(0, 1, 256, false), (256, 1, 256, false)]),
        (512, &[(0, 1, 512, true)]),
        (1024, &[(0, 2, 256, false), (512, 2, 256, false)]),
        (1024, &[(0, 2, 512, true)]),
        (2048, &[(0, 8, 256, false)]),
    ];
    for (pitch, layers) in cases {
        let pool_elements = blocks * block_positions * pitch;
        let (k_pool, v_pool) = (
            up_halves(&vec![fill; pool_elements]),
            up_halves(&vec![fill; pool_elements]),
        );
        let (mut want_k, mut want_v) = (vec![fill; pool_elements], vec![fill; pool_elements]);
        for &(offset, heads, head, head_major) in layers {
            let (_module, function) = bench
                .load(gemma4_head_prep_f32(bench.target, head as u32, true).expect("head prep"));
            let width = heads * head;
            // one query head a row, the keys and values of the layer's heads
            let (q, k, v) = (
                draw.values(m * head),
                draw.values(m * width),
                draw.values(m * width),
            );
            let (q_gain, k_gain) = (draw.gains(head), draw.gains(head));
            let angles: Vec<f32> = (0..m)
                .flat_map(|row| {
                    let position = f64::from(positions[row]);
                    let turn = move |pair: usize| {
                        position * 10_000_f64.powf(-2.0 * pair as f64 / head as f64)
                    };
                    (0..head / 2)
                        .map(move |pair| turn(pair).cos() as f32)
                        .chain((0..head / 2).map(move |pair| turn(pair).sin() as f32))
                })
                .collect();
            let (head_stride, slot_stride) = if head_major {
                (block_positions * head, head)
            } else {
                (head, pitch)
            };
            let bytes = pool_elements * 2;
            let (k_view, v_view) = (
                k_pool.view(offset * 2, bytes - offset * 2).expect("view"),
                v_pool.view(offset * 2, bytes - offset * 2).expect("view"),
            );
            let (qb, kb, vb) = (bench.floats(&q), bench.floats(&k), bench.floats(&v));
            let (qg, kg, ab) = (
                bench.floats(&q_gain),
                bench.floats(&k_gain),
                bench.floats(&angles),
            );
            let q_out = bench.zeros(q.len() * 2);
            bench.run(
                &function,
                head_prep_launch_config(m as u32, 1, heads as u32, true, head as u32)
                    .expect("launch"),
                &[
                    Arg::Ptr(&qb),
                    Arg::Ptr(&kb),
                    Arg::Ptr(&vb),
                    Arg::Ptr(&qg),
                    Arg::Ptr(&kg),
                    Arg::Ptr(&ab),
                    Arg::Ptr(&q_out),
                    Arg::View(&k_view),
                    Arg::View(&v_view),
                    Arg::Ptr(&tb),
                    Arg::Ptr(&pb),
                    Arg::Ptr(&ob),
                    Arg::U32(1),
                    Arg::U32(heads as u32),
                    Arg::U32(pitch as u32),
                    Arg::U32(head_stride as u32),
                    Arg::U32(slot_stride as u32),
                    Arg::U32(max_blocks as u32),
                    bits(EPS),
                ],
            );
            for (row, position) in positions.iter().enumerate() {
                let slot = *position as usize % block_positions;
                let row_angles = &angles[row * head..(row + 1) * head];
                for h in 0..heads {
                    let at = block_of(row) * block_positions * pitch
                        + slot * slot_stride
                        + h * head_stride
                        + offset;
                    let from = (row * heads + h) * head;
                    for (want, values, gain, turned) in [
                        (&mut want_k, &k, Some(&k_gain[..]), true),
                        (&mut want_v, &v, None, false),
                    ] {
                        let normed = head_reference(
                            &values[from..from + head],
                            gain,
                            turned.then_some(row_angles),
                            EPS,
                        );
                        for (slot, value) in want[at..at + head].iter_mut().zip(normed) {
                            *slot = tenta_quant::f32_to_fp16(value);
                        }
                    }
                }
            }
        }
        for (what, pool, want) in [("keys", &k_pool, &want_k), ("values", &v_pool, &want_v)] {
            let got = halves(&read_bytes(pool, pool_elements * 2));
            let first = got.iter().zip(want.iter()).position(|(a, b)| a != b);
            assert_eq!(
                first, None,
                "{what} of the layers {layers:?} in rows of {pitch}: element {first:?} differs"
            );
        }
    }
}
