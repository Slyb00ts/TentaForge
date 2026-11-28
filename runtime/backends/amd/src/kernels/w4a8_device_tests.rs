// =============================================================================
// File: w4a8_device_tests.rs
// Description: The W4A8 int8 expert product's gfx1201 programs on the card against tenta-w4a8 (ADR-0050 amendment of 2026-11-12 §10): the quantizer over the half-precision census and hostile blocks, the SiLU over every binary32, every golden product and expert of both fixtures, real-shaped Flash-Next experts at 1, 2, 4, 8, 16, 17 and 33 rows with hostile units and activations, a row alone and in batches, the unit in card memory and in host memory, and the combine; every answer bit for bit.
// Example: cargo test --release -p tenta-backend-amd --lib w4a8_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What these hold.** Every program of `kernels::w4a8` answers `tenta-w4a8`'s definition (or its
//! CPU kernels, which the crate holds to the definition) bit for bit, on inputs built to break a
//! program that is wrong about the definition: every E8M0 byte the loader admits (0 to 254), the
//! extreme codes (every weight `±12`), activations of `±127` everywhere (`I = ±48,768`), NaN and
//! infinite activations, blocks at and around `2^-100`, subnormal scales and partials, and every
//! piece depth. A row's answer is a function of the row: the same row alone, beside others, in
//! another slot of the table and with its unit read from host memory gives the same bits.

use super::w4a8::{
    COMBINE_SLOTS, ROWS_PER_PASS, TILE_PAIRS, W4a8Dispatch, W4a8Runner, plane_bytes, slot_entry,
};
use crate::memory::MemoryBuffer;
use tenta_cpu_simd::Isa;
use tenta_w4a8::fixture::{self, SplitMix64};
use tenta_w4a8::{Expert, ExpertScratch, ExpertShape, QuantizedRows, definition, pack_plane};

const H: usize = 2_560;
const I: usize = 640;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn le_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn le_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn as_bytes(codes: &[i8]) -> Vec<u8> {
    codes.iter().map(|c| *c as u8).collect()
}

fn read_f32(buffer: &MemoryBuffer, count: usize) -> Vec<f32> {
    let mut raw = vec![0_u8; count * 4];
    buffer.read(0, &mut raw).expect("read");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn read_codes(buffer: &MemoryBuffer, count: usize) -> Vec<i8> {
    let mut raw = vec![0_u8; count];
    buffer.read(0, &mut raw).expect("read");
    raw.into_iter().map(|b| b as i8).collect()
}

fn upload(runner: &W4a8Runner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len() as u64 + 256)
        .expect("device memory");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// A canonical expert: the gate-and-up plane's codes and E8M0 bytes, the down plane's.
#[derive(Clone)]
struct Planes {
    gate_up: (Vec<u8>, Vec<u8>),
    down: (Vec<u8>, Vec<u8>),
}

impl Planes {
    /// The unit's bytes in the `mxfp4-unit-r16` layout: gate-and-up, then down.
    fn unit(&self, h: usize, i: usize) -> Vec<u8> {
        let first = plane_bytes(2 * i, h);
        let mut unit = vec![0_u8; first + plane_bytes(h, i)];
        pack_plane(
            &self.gate_up.0,
            &self.gate_up.1,
            2 * i,
            h,
            &mut unit[..first],
        )
        .expect("pack");
        pack_plane(&self.down.0, &self.down.1, h, i, &mut unit[first..]).expect("pack");
        unit
    }
}

/// Random planes; `scales` picks each E8M0 byte from its index and a draw.
fn random_planes(
    h: usize,
    i: usize,
    s: &mut SplitMix64,
    codes: &dyn Fn(usize, u64) -> u8,
    scales: &dyn Fn(usize, u64) -> u8,
) -> Planes {
    let mut plane = |rows: usize, columns: usize| {
        let c = (0..rows * columns)
            .map(|at| codes(at, s.next_word()))
            .collect();
        let e = (0..rows * columns / 32)
            .map(|at| scales(at, s.next_word()))
            .collect();
        (c, e)
    };
    Planes {
        gate_up: plane(2 * i, h),
        down: plane(h, i),
    }
}

/// The definition's `Q8B32(a)` and `y` of one row on the CPU's kernels (held by the crate to the
/// definition): the gate-and-up product, the gated SiLU and `Q8B32` by the definition itself.
fn cpu_expert(
    planes: &Planes,
    h: usize,
    i: usize,
    x: &(Vec<i8>, Vec<f32>),
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let isa = Isa::detect();
    let unit = planes.unit(h, i);
    let shape = ExpertShape {
        hidden: h,
        intermediate: i,
    };
    let expert = Expert::from_unit(&unit, shape).expect("unit");
    let mut acts = QuantizedRows::new(1, h).expect("rows");
    acts.set_codes(0, &x.0, &x.1).expect("codes");
    let mut gu = vec![0.0_f32; 2 * i];
    tenta_w4a8::product(
        isa,
        expert.gate_up(),
        &acts.rows(0..1).expect("rows"),
        &mut gu,
    )
    .expect("gate-up");
    let a: Vec<f32> = gu[..i]
        .iter()
        .zip(&gu[i..])
        .map(|(g, u)| definition::gated(*g, *u))
        .collect();
    let (qa, da) = definition::q8b32_vec(&a).expect("q8b32");
    let mut y = vec![0.0_f32; h];
    let mut scratch = ExpertScratch::new(shape, 1).expect("scratch");
    tenta_w4a8::expert(
        isa,
        &expert,
        &acts.rows(0..1).expect("rows"),
        &mut scratch,
        &mut y,
    )
    .expect("expert");
    (qa, da, y)
}

/// What one run of the two products answers, by pair.
struct Answer {
    a_codes: Vec<i8>,
    a_scales: Vec<f32>,
    y: Vec<f32>,
}

/// The gate-and-up and down programs over `slots` (a unit's address and its rows' activation
/// indices) in one plan: `x` every row's `Q8B32(x)`.
fn run_experts(
    runner: &mut W4a8Runner,
    h: usize,
    i: usize,
    slots: &[(u64, Vec<usize>)],
    x: &(MemoryBuffer, MemoryBuffer),
) -> Answer {
    run_experts_on(runner, h, i, slots, x, 0)
}

/// [`run_experts`] by token tiles: 0 the vector programs, 4 the prefill matrix programs, 1 the
/// one-tile matrix programs.
fn run_experts_on(
    runner: &mut W4a8Runner,
    h: usize,
    i: usize,
    slots: &[(u64, Vec<usize>)],
    x: &(MemoryBuffer, MemoryBuffer),
    tiles: usize,
) -> Answer {
    let wmma = tiles > 0;
    let most = slots.iter().map(|(_, rows)| rows.len()).max().unwrap_or(1) as u32;
    let mut table = Vec::new();
    let mut rows = Vec::new();
    // dense pairs for the vector programs; a slot's first pair a multiple of 64 for the matrix ones
    let mut pairs_of: Vec<std::ops::Range<usize>> = Vec::new();
    for (unit, slot_rows) in slots {
        let first = rows.len();
        table.extend(slot_entry(*unit, first as u32, slot_rows.len() as u32));
        rows.extend(slot_rows.iter().map(|r| *r as u32));
        pairs_of.push(first..first + slot_rows.len());
        if wmma {
            rows.resize(rows.len().next_multiple_of(16 * tiles), 0);
        }
    }
    let pairs = rows.len().next_multiple_of(TILE_PAIRS);
    rows.resize(pairs + ROWS_PER_PASS, 0);
    let table = upload(runner, &table);
    let rows_buffer = upload(runner, &le_u32(&rows));
    let a_codes = runner.allocate_device((pairs * i) as u64).expect("a");
    let a_scales = runner.allocate_device((pairs * i / 8) as u64).expect("a");
    let y = runner.allocate_device((pairs * h * 4) as u64).expect("y");
    let plan: Vec<W4a8Dispatch> = if wmma {
        let x_codes = runner
            .allocate_device((pairs * h) as u64)
            .expect("x layout");
        let x_scales = runner
            .allocate_device((pairs * h / 8) as u64)
            .expect("x layout");
        let plan = vec![
            W4a8Dispatch::tile_x(
                rows_buffer.va(),
                x.0.va(),
                x.1.va(),
                x_codes.va(),
                x_scales.va(),
                h as u32,
                pairs as u32,
            ),
            if tiles == 1 {
                W4a8Dispatch::gate_up_wmma16
            } else {
                W4a8Dispatch::gate_up_wmma
            }(
                table.va(),
                x_codes.va(),
                x_scales.va(),
                a_codes.va(),
                a_scales.va(),
                h as u32,
                i as u32,
                slots.len() as u32,
                most,
            ),
            if tiles == 1 {
                W4a8Dispatch::down_wmma16
            } else {
                W4a8Dispatch::down_wmma
            }(
                table.va(),
                plane_bytes(2 * i, h) as u64,
                a_codes.va(),
                a_scales.va(),
                y.va(),
                h as u32,
                i as u32,
                slots.len() as u32,
                most,
            ),
        ];
        runner.submit(&plan).expect("submitted");
        drop((x_codes, x_scales));
        Vec::new()
    } else {
        vec![
            W4a8Dispatch::gate_up(
                table.va(),
                rows_buffer.va(),
                x.0.va(),
                x.1.va(),
                a_codes.va(),
                a_scales.va(),
                h as u32,
                i as u32,
                slots.len() as u32,
                most,
            ),
            W4a8Dispatch::down(
                table.va(),
                plane_bytes(2 * i, h) as u64,
                a_codes.va(),
                a_scales.va(),
                y.va(),
                h as u32,
                i as u32,
                slots.len() as u32,
                most,
            ),
        ]
    };
    if !plan.is_empty() {
        runner.submit(&plan).expect("submitted");
    }
    let codes = read_codes(&a_codes, pairs * i);
    let scales = read_f32(&a_scales, pairs * i / 32);
    let all_y = read_f32(&y, pairs * h);
    // every slot row's answer in table order, `a` read back from the layout it was written in
    let blocks = i / 32;
    let mut answer = Answer {
        a_codes: Vec::new(),
        a_scales: Vec::new(),
        y: Vec::new(),
    };
    for pair in pairs_of.into_iter().flatten() {
        for b in 0..blocks {
            if wmma {
                let (t, n) = (pair / TILE_PAIRS, pair % TILE_PAIRS);
                let (tt, row) = (n / 16, n % 16);
                for k in 0..32 {
                    let (step, half, byte) = (k / 16, (k % 16) / 8, k % 8);
                    answer.a_codes.push(
                        codes[((t * blocks + b) * 32 + 16 * half + row) * 64
                            + 16 * tt
                            + 8 * step
                            + byte],
                    );
                }
                answer
                    .a_scales
                    .push(scales[((t * blocks + b) * 16 + row) * 4 + tt]);
            } else {
                answer
                    .a_codes
                    .extend(&codes[pair * i + 32 * b..pair * i + 32 * b + 32]);
                answer.a_scales.push(scales[pair * blocks + b]);
            }
        }
        answer.y.extend(&all_y[pair * h..(pair + 1) * h]);
    }
    answer
}

fn upload_x(runner: &W4a8Runner, x: &[(Vec<i8>, Vec<f32>)]) -> (MemoryBuffer, MemoryBuffer) {
    let codes: Vec<u8> = x.iter().flat_map(|(q, _)| as_bytes(q)).collect();
    let scales: Vec<f32> = x.iter().flat_map(|(_, d)| d.iter().copied()).collect();
    (upload(runner, &codes), upload(runner, &le_f32(&scales)))
}

/// Blocks the definition names, as rows of `width` values.
fn hostile_rows(width: usize, s: &mut SplitMix64) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    let random = |s: &mut SplitMix64, scale: f32| -> Vec<f32> {
        (0..width).map(|_| s.unit_signed() * scale).collect()
    };
    // every element of equal magnitude: every code ±127, every block integer ±48,768 at ±12
    rows.push(
        (0..width)
            .map(|k| if k % 3 == 0 { -2.5 } else { 2.5 })
            .collect(),
    );
    rows.push(vec![1.0; width]);
    let mut nan = random(s, 1.0);
    nan[37] = f32::NAN;
    rows.push(nan);
    let mut inf = random(s, 1.0);
    inf[width - 1] = f32::NEG_INFINITY;
    rows.push(inf);
    let mut zeroish = random(s, 1.0);
    for (k, v) in zeroish.iter_mut().enumerate().take(96) {
        *v = match k / 32 {
            0 => 0.0,
            1 => f32::from_bits(0x0d7f_ffff),
            _ => f32::from_bits(0x0d80_0000),
        };
    }
    rows.push(zeroish);
    rows.push(random(s, 1e-37));
    rows.push(random(s, 3e38));
    rows.push(random(s, 1e-30));
    rows
}

/// **The quantizer over the census of §10 and the hostile blocks**: every half-precision value `h`
/// as an element of four blocks, beside an element of magnitude `|h|`, the next binary32 above
/// `|h|`, `2|h|` and `1.0` in turn, the other elements below `|h|/2`; then hostile and golden
/// blocks.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_quantizer_answers_the_definition_over_the_half_census() {
    let mut runner = W4a8Runner::open().expect("a card");
    let mut s = SplitMix64(0x9_8b32);
    let mut values: Vec<f32> = Vec::with_capacity(65_536 * 4 * 32 + 4_096);
    for half in 0..=u16::MAX {
        let h = f32::from_bits(f16_to_f32_bits(half));
        let magnitude = h.abs();
        for companion in [
            magnitude,
            f32::from_bits(magnitude.to_bits().wrapping_add(1)),
            2.0 * magnitude,
            1.0,
        ] {
            values.push(h);
            values.push(companion);
            for _ in 2..32 {
                values.push(s.unit_signed() * magnitude * 0.49);
            }
        }
    }
    for row in hostile_rows(H, &mut s) {
        values.extend(row);
    }
    for case in fixture::cases(fixture::V1) {
        if let Some(q) = case.quantized() {
            values.extend(&q.values);
        }
    }
    let blocks = values.len() / 32;
    let input = upload(&runner, &le_f32(&values));
    let codes = runner.allocate_device(values.len() as u64).expect("codes");
    let scales = runner.allocate_device(blocks as u64 * 4).expect("scales");
    runner
        .submit(&[W4a8Dispatch::quantize(
            input.va(),
            codes.va(),
            scales.va(),
            blocks as u32,
        )])
        .expect("submitted");
    let got_codes = read_codes(&codes, values.len());
    let got_scales = read_f32(&scales, blocks);
    let (want_codes, want_scales) = definition::q8b32_vec(&values).expect("q8b32");
    let mut wrong = 0;
    for block in 0..blocks {
        if got_codes[32 * block..32 * block + 32] != want_codes[32 * block..32 * block + 32]
            || got_scales[block].to_bits() != want_scales[block].to_bits()
        {
            if wrong < 8 {
                println!(
                    "w4a8 quantize block {block}: scale {:#010x} want {:#010x}",
                    got_scales[block].to_bits(),
                    want_scales[block].to_bits()
                );
            }
            wrong += 1;
        }
    }
    println!("w4a8 quantize blocks={blocks} wrong={wrong}");
    assert_eq!(wrong, 0);
}

/// IEEE binary16 to the binary32 bit pattern of the same value (NaN payloads kept in their top bits).
fn f16_to_f32_bits(half: u16) -> u32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from((half >> 10) & 0x1f);
    let mantissa = u32::from(half & 0x3ff);
    match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            // a half subnormal: m · 2^-24, normal in binary32
            let value = mantissa as f32 * 2f32.powi(-24);
            sign | value.to_bits()
        }
        31 => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    }
}

/// **The SiLU text over every binary32 value**, in slices of 2^26 values, against the definition
/// on sixteen host threads.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_silu_answers_the_definition_over_every_binary32() {
    const SLICE: usize = 1 << 26;
    let mut runner = W4a8Runner::open().expect("a card");
    let mut input = runner.allocate_host((SLICE * 4) as u64).expect("host");
    let output = runner.allocate_host((SLICE * 4) as u64).expect("host");
    let mut wrong = 0_u64;
    for slice in 0..(1_u64 << 32) / SLICE as u64 {
        let first = (slice * SLICE as u64) as u32;
        let words: Vec<u32> = (0..SLICE as u32).map(|k| first.wrapping_add(k)).collect();
        input.write(0, &le_u32(&words)).expect("written");
        runner
            .submit(&[W4a8Dispatch::silu(output.va(), input.va(), SLICE as u32)])
            .expect("submitted");
        let got = read_f32(&output, SLICE);
        let errors: u64 = std::thread::scope(|scope| {
            let handles: Vec<_> = got
                .chunks(SLICE / 16)
                .zip(words.chunks(SLICE / 16))
                .map(|(got, words)| {
                    scope.spawn(move || {
                        let mut errors = 0_u64;
                        for (out, word) in got.iter().zip(words) {
                            let want = definition::silu(f32::from_bits(*word));
                            if out.to_bits() != want.to_bits() {
                                if errors < 2 {
                                    println!(
                                        "w4a8 silu({word:#010x}) = {:#010x} want {:#010x}",
                                        out.to_bits(),
                                        want.to_bits()
                                    );
                                }
                                errors += 1;
                            }
                        }
                        errors
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("joined")).sum()
        });
        wrong += errors;
    }
    println!("w4a8 silu values=4294967296 wrong={wrong}");
    assert_eq!(wrong, 0);
}

/// **Every golden case of both fixtures**: the products through the down program as plain
/// products, the experts through the pair, the Flash-Next generated expert to its digest, and
/// the fixture's quantizer and SiLU lines.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_golden_case_answers_its_lines() {
    let mut runner = W4a8Runner::open().expect("a card");
    let mut checked = 0;
    for text in [fixture::V1, fixture::V2] {
        for case in fixture::cases(text) {
            if let Some(p) = case.product() {
                let mut plane = vec![0_u8; plane_bytes(p.rows, p.columns)];
                pack_plane(&p.codes, &p.e8m0, p.rows, p.columns, &mut plane).expect("pack");
                let plane = upload(&runner, &plane);
                let table = upload(&runner, &slot_entry(plane.va(), 0, p.acts.len() as u32));
                let q: Vec<u8> = p.acts.iter().flat_map(|(q, _, _)| as_bytes(q)).collect();
                let d: Vec<f32> = p
                    .acts
                    .iter()
                    .flat_map(|(_, d, _)| d.iter().copied())
                    .collect();
                let (q, d) = (upload(&runner, &q), upload(&runner, &le_f32(&d)));
                let y = runner
                    .allocate_device((p.acts.len() * p.rows * 4) as u64)
                    .expect("y");
                runner
                    .submit(&[W4a8Dispatch::down(
                        table.va(),
                        0,
                        q.va(),
                        d.va(),
                        y.va(),
                        p.rows as u32,
                        p.columns as u32,
                        1,
                        p.acts.len() as u32,
                    )])
                    .expect("submitted");
                let got = read_f32(&y, p.acts.len() * p.rows);
                for (n, (_, _, want)) in p.acts.iter().enumerate() {
                    assert_eq!(
                        bits(&got[n * p.rows..(n + 1) * p.rows]),
                        bits(want),
                        "product {} activation {n}",
                        case.name()
                    );
                }
                checked += 1;
            } else if let Some(e) = case.expert() {
                let planes = Planes {
                    gate_up: e.gate_up.clone(),
                    down: e.down.clone(),
                };
                let unit = upload(&runner, &planes.unit(e.hidden, e.intermediate));
                let x = upload_x(&runner, &e.x);
                for wmma in [0, 4, 1] {
                    let answer = run_experts_on(
                        &mut runner,
                        e.hidden,
                        e.intermediate,
                        &[(unit.va(), (0..e.x.len()).collect())],
                        &x,
                        wmma,
                    );
                    assert_eq!(
                        bits(&answer.y),
                        bits(&e.y),
                        "expert {} (token tiles {wmma})",
                        case.name()
                    );
                }
                checked += 1;
            } else if let Some(q) = case.quantized() {
                let blocks = q.values.len() / 32;
                let input = upload(&runner, &le_f32(&q.values));
                let codes = runner
                    .allocate_device(q.values.len() as u64)
                    .expect("codes");
                let scales = runner.allocate_device(blocks as u64 * 4).expect("scales");
                runner
                    .submit(&[W4a8Dispatch::quantize(
                        input.va(),
                        codes.va(),
                        scales.va(),
                        blocks as u32,
                    )])
                    .expect("submitted");
                assert_eq!(read_codes(&codes, q.values.len()), q.codes, "q8b32 codes");
                assert_eq!(
                    bits(&read_f32(&scales, blocks)),
                    bits(&q.scales),
                    "q8b32 scales"
                );
                checked += 1;
            } else if let Some((g, want)) = case.silu() {
                let input = upload(&runner, &le_f32(&g));
                let out = runner.allocate_device(g.len() as u64 * 4).expect("out");
                runner
                    .submit(&[W4a8Dispatch::silu(out.va(), input.va(), g.len() as u32)])
                    .expect("submitted");
                assert_eq!(bits(&read_f32(&out, g.len())), bits(&want), "silu");
                checked += 1;
            }
        }
    }
    println!("w4a8 goldens checked={checked}");
    assert_eq!(checked, 15);
}

fn quantized_rows(rows: &[Vec<f32>]) -> Vec<(Vec<i8>, Vec<f32>)> {
    rows.iter()
        .map(|v| definition::q8b32_vec(v).expect("q8b32"))
        .collect()
}

/// **Real-shaped experts (H = 2,560, I = 640) against the CPU at every row count**, the
/// activations quantized on the card: eight units (three random at typical scales, one with every
/// E8M0 byte 0-254 in turn, one whose every weight is ±12, one at the scale extremes, two more
/// random), slots of 1, 2, 4, 8, 16, 17 and 33 rows in one plan, typical and hostile rows.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn flash_next_experts_answer_the_cpu_at_every_row_count() {
    let mut runner = W4a8Runner::open().expect("a card");
    let mut s = SplitMix64(0xf3a0_0001);
    let typical = |_: usize, draw: u64| 121 + (draw >> 61) as u8;
    let any_code = |_: usize, draw: u64| (draw >> 60) as u8;
    let units: Vec<Planes> = vec![
        random_planes(H, I, &mut s, &any_code, &typical),
        random_planes(H, I, &mut s, &any_code, &|at, _| (at % 255) as u8),
        random_planes(
            H,
            I,
            &mut s,
            &|_, draw| if draw >> 63 == 0 { 7 } else { 15 },
            &typical,
        ),
        random_planes(H, I, &mut s, &any_code, &|at, _| {
            [0_u8, 1, 2, 126, 127, 128, 253, 254][at % 8]
        }),
        random_planes(H, I, &mut s, &any_code, &typical),
        random_planes(H, I, &mut s, &any_code, &typical),
        random_planes(H, I, &mut s, &any_code, &|_, draw| 100 + (draw >> 59) as u8),
        random_planes(H, I, &mut s, &any_code, &typical),
    ];
    // the rows: typical, then the hostile ones, quantized on the card
    let mut values: Vec<Vec<f32>> = (0..40)
        .map(|r| {
            let scale = [1.0, 0.05, 6.0, 1e-3][r % 4];
            (0..H).map(|_| s.unit_signed() * scale).collect()
        })
        .collect();
    values.extend(hostile_rows(H, &mut s));
    let flat: Vec<f32> = values.iter().flatten().copied().collect();
    let input = upload(&runner, &le_f32(&flat));
    let x_codes = runner.allocate_device(flat.len() as u64).expect("x");
    let x_scales = runner.allocate_device(flat.len() as u64 / 8).expect("x");
    runner
        .submit(&[W4a8Dispatch::quantize(
            input.va(),
            x_codes.va(),
            x_scales.va(),
            (flat.len() / 32) as u32,
        )])
        .expect("submitted");
    let x = quantized_rows(&values);
    let card_codes = read_codes(&x_codes, flat.len());
    let card_scales = read_f32(&x_scales, flat.len() / 32);
    for (r, (q, d)) in x.iter().enumerate() {
        assert_eq!(
            &card_codes[r * H..(r + 1) * H],
            &q[..],
            "row {r}'s Q8B32 codes on the card"
        );
        assert_eq!(
            bits(&card_scales[r * H / 32..(r + 1) * H / 32]),
            bits(d),
            "row {r}'s scales"
        );
    }
    let resident: Vec<MemoryBuffer> = units
        .iter()
        .map(|u| upload(&runner, &u.unit(H, I)))
        .collect();
    let counts = [1_usize, 2, 4, 8, 16, 17, 33, 3];
    let slots: Vec<(u64, Vec<usize>)> = counts
        .iter()
        .enumerate()
        .map(|(k, count)| {
            let rows = (0..*count)
                .map(|r| (r * 5 + k * 7) % values.len())
                .collect();
            (resident[k].va(), rows)
        })
        .collect();
    let answer = run_experts(&mut runner, H, I, &slots, &(x_codes, x_scales));
    let mut pair = 0;
    let mut cache = std::collections::HashMap::new();
    for (k, (_, rows)) in slots.iter().enumerate() {
        for row in rows {
            let (qa, da, y) = cache
                .entry((k, *row))
                .or_insert_with(|| cpu_expert(&units[k], H, I, &x[*row]))
                .clone();
            assert_eq!(
                &answer.a_codes[pair * I..(pair + 1) * I],
                &qa[..],
                "unit {k} row {row}: a"
            );
            assert_eq!(
                bits(&answer.a_scales[pair * I / 32..(pair + 1) * I / 32]),
                bits(&da),
                "unit {k} row {row}: a's scales"
            );
            assert_eq!(
                bits(&answer.y[pair * H..(pair + 1) * H]),
                bits(&y),
                "unit {k} row {row}: y"
            );
            pair += 1;
        }
    }
    println!("w4a8 flash-next units=8 pairs={pair} every a and y equal to the CPU");
}

/// **A row's bits alone, in batches of 2, 8 and 32, in another slot, and with its unit read from
/// host memory** (the one-path rule, and ADR-0068 §6.3's three roads for one function).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_rows_expert_output_is_the_same_alone_batched_and_from_host_memory() {
    let mut runner = W4a8Runner::open().expect("a card");
    let mut s = SplitMix64(0xf3a0_0002);
    let planes = random_planes(H, I, &mut s, &|_, draw| (draw >> 60) as u8, &|_, draw| {
        121 + (draw >> 61) as u8
    });
    let bytes = planes.unit(H, I);
    let on_card = upload(&runner, &bytes);
    let mut in_host = runner.allocate_host(bytes.len() as u64).expect("host");
    in_host.write(0, &bytes).expect("written");
    let values: Vec<Vec<f32>> = (0..32)
        .map(|_| (0..H).map(|_| s.unit_signed()).collect())
        .collect();
    let x = quantized_rows(&values);
    let xs = upload_x(&runner, &x);
    let alone: Vec<Vec<u32>> = (0..32)
        .map(|r| bits(&run_experts(&mut runner, H, I, &[(on_card.va(), vec![r])], &xs).y))
        .collect();
    for (r, row) in alone.iter().enumerate() {
        assert_eq!(
            *row,
            bits(&cpu_expert(&planes, H, I, &x[r]).2),
            "row {r} alone against the CPU"
        );
    }
    for batch in [2_usize, 8, 32] {
        let rows: Vec<usize> = (0..batch).rev().collect();
        for unit in [on_card.va(), in_host.va()] {
            let answer = run_experts(
                &mut runner,
                H,
                I,
                &[(unit, rows.clone()), (on_card.va(), vec![0])],
                &xs,
            );
            for (p, r) in rows.iter().enumerate() {
                assert_eq!(
                    bits(&answer.y[p * H..(p + 1) * H]),
                    alone[*r],
                    "row {r} in a batch of {batch} (unit at {unit:#x})"
                );
            }
        }
    }
    println!("w4a8 one-path rows=32 alone = batches of 2/8/32 = host-read unit, every bit");
}

/// **The combine against §8.1-8.2**: rows of 0 to 15 experts, with and without the shared term,
/// NaN and infinite expert outputs among them.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_combine_answers_the_amendment() {
    let mut runner = W4a8Runner::open().expect("a card");
    let mut s = SplitMix64(0xc0b1);
    let pairs = 64;
    let mut y: Vec<f32> = (0..pairs * H).map(|_| s.unit_signed() * 30.0).collect();
    y[3 * H + 5] = f32::NAN;
    y[4 * H + 6] = f32::INFINITY;
    y[9 * H + 6] = f32::NEG_INFINITY;
    let rows = 24;
    let shared: Vec<f32> = (0..rows * H).map(|_| s.unit_signed()).collect();
    let mut routes = vec![0_u32; rows * 16];
    let mut weights = vec![0.0_f32; rows * 16];
    let mut want_shared = Vec::new();
    let mut want_alone = Vec::new();
    for r in 0..rows {
        let count = r % (COMBINE_SLOTS + 1);
        routes[r * 16] = count as u32;
        weights[r * 16] = 1.0 / (1.0 + (s.unit_signed() * 4.0).exp());
        let mut chosen: Vec<usize> = (0..count).map(|k| (r * 13 + k * 5) % pairs).collect();
        chosen.sort_unstable();
        for (k, pair) in chosen.iter().enumerate() {
            routes[r * 16 + 1 + k] = *pair as u32;
            weights[r * 16 + 1 + k] = s.unit_signed().abs() / count as f32;
        }
        for c in 0..H {
            let mut a = 0.0_f32;
            for (k, pair) in chosen.iter().enumerate() {
                a += weights[r * 16 + 1 + k] * y[pair * H + c];
            }
            want_alone.push(definition::canonical(a));
            want_shared.push(definition::canonical(
                a + weights[r * 16] * shared[r * H + c],
            ));
        }
    }
    let y_buffer = upload(&runner, &le_f32(&y));
    let routes = upload(&runner, &le_u32(&routes));
    let weights = upload(&runner, &le_f32(&weights));
    let shared_buffer = upload(&runner, &le_f32(&shared));
    for (shared_va, want) in [(shared_buffer.va(), &want_shared), (0, &want_alone)] {
        let out = runner.allocate_device((rows * H * 4) as u64).expect("out");
        runner
            .submit(&[W4a8Dispatch::combine(
                out.va(),
                y_buffer.va(),
                routes.va(),
                weights.va(),
                shared_va,
                H as u32,
                rows as u32,
            )])
            .expect("submitted");
        assert_eq!(
            bits(&read_f32(&out, rows * H)),
            bits(want),
            "shared at {shared_va:#x}"
        );
    }
}

/// **The matrix-unit programs answer the vector programs' bits at every row count** (the program
/// chosen by row count is admitted only by this equality, CLAUDE.md's one-path rule): Flash-Next
/// units, slots of 1 to 300 rows in one plan, typical and hostile rows, both pairs of programs, every
/// `a` and `y` equal, and the vector answer the CPU's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_matrix_unit_programs_answer_the_vector_programs_at_every_row_count() {
    let mut runner = W4a8Runner::open().expect("a card");
    let mut s = SplitMix64(0xf3a0_0003);
    let typical = |_: usize, draw: u64| 121 + (draw >> 61) as u8;
    let any_code = |_: usize, draw: u64| (draw >> 60) as u8;
    let units: Vec<Planes> = vec![
        random_planes(H, I, &mut s, &any_code, &typical),
        random_planes(H, I, &mut s, &any_code, &|at, _| (at % 255) as u8),
        random_planes(
            H,
            I,
            &mut s,
            &|_, draw| if draw >> 63 == 0 { 7 } else { 15 },
            &typical,
        ),
        random_planes(H, I, &mut s, &any_code, &typical),
    ];
    let mut values: Vec<Vec<f32>> = (0..300)
        .map(|r| {
            let scale = [1.0, 0.05, 6.0, 1e-3][r % 4];
            (0..H).map(|_| s.unit_signed() * scale).collect()
        })
        .collect();
    values.extend(hostile_rows(H, &mut s));
    let x = quantized_rows(&values);
    let xs = upload_x(&runner, &x);
    let resident: Vec<MemoryBuffer> = units
        .iter()
        .map(|u| upload(&runner, &u.unit(H, I)))
        .collect();
    for counts in [[1_usize, 2, 4, 8], [16, 17, 31, 32], [33, 64, 100, 300]] {
        let slots: Vec<(u64, Vec<usize>)> = counts
            .iter()
            .enumerate()
            .map(|(k, count)| {
                let rows = (0..*count)
                    .map(|r| (r * 11 + k * 5) % values.len())
                    .collect();
                (resident[k].va(), rows)
            })
            .collect();
        let vector = run_experts_on(&mut runner, H, I, &slots, &xs, 0);
        let matrix = run_experts_on(&mut runner, H, I, &slots, &xs, 4);
        let one_tile = run_experts_on(&mut runner, H, I, &slots, &xs, 1);
        assert_eq!(
            one_tile.a_codes, vector.a_codes,
            "a codes, one tile, counts {counts:?}"
        );
        assert_eq!(
            bits(&one_tile.a_scales),
            bits(&vector.a_scales),
            "a scales, one tile, counts {counts:?}"
        );
        assert_eq!(
            bits(&one_tile.y),
            bits(&vector.y),
            "y, one tile, counts {counts:?}"
        );
        assert_eq!(matrix.a_codes, vector.a_codes, "a codes, counts {counts:?}");
        assert_eq!(
            bits(&matrix.a_scales),
            bits(&vector.a_scales),
            "a scales, counts {counts:?}"
        );
        assert_eq!(bits(&matrix.y), bits(&vector.y), "y, counts {counts:?}");
        // the first row of every slot against the CPU
        let mut pair = 0;
        for (k, (_, rows)) in slots.iter().enumerate() {
            let (_, _, y) = cpu_expert(&units[k], H, I, &x[rows[0]]);
            assert_eq!(
                bits(&vector.y[pair * H..(pair + 1) * H]),
                bits(&y),
                "unit {k} against the CPU"
            );
            pair += rows.len();
        }
        println!("w4a8 matrix-unit = vector programs, counts {counts:?}, every a and y");
    }
}
