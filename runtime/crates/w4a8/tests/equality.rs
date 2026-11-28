// =============================================================================
// File: equality.rs
// Description: The permanent equality controls of the W4A8 kernels (ADR-0050 amendment of 2026-11-12 §10): every kernel this CPU runs answers the crate's definition and the independent `tenta-reference` definition bit for bit, on random and hostile inputs, at the expert shapes and odd tails; a row is the same alone and in a batch of any size; the quantizer and the SiLU over their censuses; the whole expert chain.
// Example: cargo test -p tenta-w4a8 --test equality
// =============================================================================

use tenta_cpu_simd::{Isa, SimdLevel};
use tenta_reference::w4a8 as reference;
use tenta_w4a8::{
    BLOCK_LEN, CANONICAL_NAN, Expert, ExpertScratch, ExpertShape, KernelPath, Mxfp4Plane,
    QuantizedRows, W4a8Error, definition, expert_on, gated_silu, pack_plane, plane_bytes,
    product_on, quantize_row,
};

/// SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / 16_777_216.0
    }
}

fn paths(isa: Isa) -> Vec<KernelPath> {
    KernelPath::ALL
        .into_iter()
        .filter(|p| p.available(isa))
        .collect()
}

fn same_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: element {i}: {x:e} against {y:e}"
        );
    }
}

/// A canonical plane: codes row-major, one a byte, and E8M0 bytes row-major.
struct Canonical {
    rows: usize,
    columns: usize,
    codes: Vec<u8>,
    e8m0: Vec<u8>,
}

impl Canonical {
    fn random(stream: &mut SplitMix64, rows: usize, columns: usize, scales: &[u8]) -> Canonical {
        let codes = (0..rows * columns)
            .map(|_| stream.below(16) as u8)
            .collect();
        let e8m0 = (0..rows * columns / BLOCK_LEN)
            .map(|_| scales[stream.below(scales.len() as u64) as usize])
            .collect();
        Canonical {
            rows,
            columns,
            codes,
            e8m0,
        }
    }

    fn packed(&self) -> Vec<u8> {
        let mut bytes = vec![0_u8; plane_bytes(self.rows, self.columns).unwrap()];
        pack_plane(&self.codes, &self.e8m0, self.rows, self.columns, &mut bytes).unwrap();
        bytes
    }
}

/// Typical scales (around `2^-6 .. 2^5`) and every edge byte the text names.
const SCALES: [u8; 12] = [0, 1, 2, 120, 122, 125, 127, 128, 130, 133, 253, 254];
const TYPICAL: [u8; 6] = [121, 123, 124, 126, 127, 129];

/// Random activations: most blocks ordinary, some scaled tiny or huge.
fn random_values(stream: &mut SplitMix64, columns: usize) -> Vec<f32> {
    (0..columns / BLOCK_LEN)
        .flat_map(|_| {
            let scale = match stream.below(8) {
                0 => 1.0e-30,
                1 => 1.0e20,
                _ => 1.0,
            };
            (0..BLOCK_LEN)
                .map(|_| (stream.unit() * 2.0 - 1.0) * scale)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// A hostile activation block, by kind.
fn hostile_block(kind: u64, stream: &mut SplitMix64) -> [f32; BLOCK_LEN] {
    let mut v: [f32; BLOCK_LEN] = std::array::from_fn(|_| stream.unit() * 2.0 - 1.0);
    let threshold = f32::from_bits(0x0d80_0000); // 2^-100
    match kind % 12 {
        0 => v[(kind as usize / 12) % BLOCK_LEN] = f32::NAN,
        1 => v[5] = f32::INFINITY,
        2 => v[7] = f32::NEG_INFINITY,
        3 => v = [0.0; BLOCK_LEN],
        4 => v = [-0.0; BLOCK_LEN],
        5 => v = std::array::from_fn(|i| threshold * (i as f32 / 31.0)),
        6 => v = std::array::from_fn(|i| if i == 3 { threshold } else { 0.0 }),
        7 => {
            v = std::array::from_fn(|i| {
                if i == 3 {
                    -f32::from_bits(0x0d7f_ffff)
                } else {
                    0.0
                }
            })
        }
        8 => v = std::array::from_fn(|i| f32::from_bits(1 + i as u32 * 977)),
        9 => v = std::array::from_fn(|i| if i % 2 == 0 { f32::MAX } else { -f32::MAX }),
        10 => v = std::array::from_fn(|i| (i as f32 - 15.5) * 0.5),
        _ => v[0] = f32::from_bits(0x0d80_0001),
    }
    v
}

fn quantized(rows: &[Vec<f32>], columns: usize) -> QuantizedRows {
    let mut q = QuantizedRows::new(rows.len(), columns).unwrap();
    for (r, values) in rows.iter().enumerate() {
        q.quantize(r, values).unwrap();
    }
    q
}

/// The reference's answer for every activation row, `acts × rows`.
fn reference_product(plane: &Canonical, acts: &QuantizedRows, n: usize) -> Vec<f32> {
    (0..n)
        .flat_map(|r| {
            let (q, d) = acts.row(r).unwrap();
            reference::product(&plane.codes, &plane.e8m0, plane.rows, q, d)
        })
        .collect()
}

/// Every kernel against the definition and the reference, the whole plane and every group split.
fn check_plane(isa: Isa, plane: &Canonical, acts: &QuantizedRows, what: &str) {
    let n = acts.capacity();
    let bytes = plane.packed();
    let view = Mxfp4Plane::new(&bytes, plane.rows, plane.columns).unwrap();
    let want = reference_product(plane, acts, n);
    let definition: Vec<f32> = (0..n)
        .flat_map(|r| {
            let (q, d) = acts.row(r).unwrap();
            definition::product(&plane.codes, &plane.e8m0, plane.rows, q, d).unwrap()
        })
        .collect();
    same_bits(
        &definition,
        &want,
        &format!("{what}: definition against reference"),
    );
    let x = acts.rows(0..n).unwrap();
    for path in paths(isa) {
        let mut out = vec![f32::from_bits(0xdead_beef); n * plane.rows];
        product_on(isa, path, &view, &x, 0..view.groups(), &mut out).unwrap();
        same_bits(
            &out,
            &want,
            &format!("{what}: {} against reference", path.name()),
        );
    }
    // A split by groups answers the same rows.
    if view.groups() >= 3 {
        let split = view.groups() / 3;
        for path in paths(isa) {
            let groups = split..view.groups();
            let first = split * 16;
            let width = plane.rows - first;
            let mut out = vec![0.0_f32; n * width];
            product_on(isa, path, &view, &x, groups, &mut out).unwrap();
            for r in 0..n {
                same_bits(
                    &out[r * width..(r + 1) * width],
                    &want[r * plane.rows + first..(r + 1) * plane.rows],
                    &format!("{what}: {} on a group split", path.name()),
                );
            }
        }
    }
}

#[test]
fn every_kernel_is_the_definition_at_the_expert_shapes() {
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0001);
    for (rows, columns, n) in [
        (640, 2560, 3),
        (2560, 640, 2),
        (1280, 2560, 1),
        (640, 2560, 9),
    ] {
        let plane = Canonical::random(&mut stream, rows, columns, &TYPICAL);
        let values: Vec<Vec<f32>> = (0..n)
            .map(|_| random_values(&mut stream, columns))
            .collect();
        check_plane(
            isa,
            &plane,
            &quantized(&values, columns),
            &format!("{rows}x{columns} n={n}"),
        );
    }
}

#[test]
fn every_kernel_is_the_definition_on_odd_tails() {
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0002);
    // Rows past a whole group, and contractions of 1, 2, 3, 5, 7, 9, 10 and 13 blocks (every piece
    // depth and uneven cuts).
    for (rows, columns) in [
        (1, 32),
        (5, 64),
        (17, 96),
        (31, 160),
        (33, 224),
        (48, 288),
        (47, 320),
        (16, 416),
        (3, 2560),
        (100, 640),
    ] {
        for n in [1, 2, 3, 4, 5, 8, 11] {
            let plane = Canonical::random(&mut stream, rows, columns, &SCALES);
            let values: Vec<Vec<f32>> = (0..n)
                .map(|_| random_values(&mut stream, columns))
                .collect();
            check_plane(
                isa,
                &plane,
                &quantized(&values, columns),
                &format!("{rows}x{columns} n={n}"),
            );
        }
    }
}

#[test]
fn every_kernel_is_the_definition_at_the_row_tile_edges() {
    // A pass takes 8, 4, 2 or 1 activation rows (AVX2 at most 4, and its one- and two-row passes
    // are a body of their own, so the choice by the pass's row count is held to the definition at
    // every count it serves): 1 to 6 rows (every AVX2 pass shape alone and beside another) and runs
    // one short of, at and one past one and two widest tiles, on a whole plane, a partial last group
    // (a short half and a short quarter) and the expert shapes.
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0006);
    for (rows, columns) in [(40, 320), (33, 224), (21, 96), (640, 2560), (2560, 640)] {
        let plane = Canonical::random(&mut stream, rows, columns, &SCALES);
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17] {
            let values: Vec<Vec<f32>> = (0..n)
                .map(|_| random_values(&mut stream, columns))
                .collect();
            check_plane(
                isa,
                &plane,
                &quantized(&values, columns),
                &format!("{rows}x{columns} n={n}"),
            );
        }
    }
}

#[test]
fn every_kernel_is_the_definition_on_hostile_blocks() {
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0003);
    let (rows, columns) = (48, 384);
    for round in 0..6_u64 {
        let plane = Canonical::random(&mut stream, rows, columns, &SCALES);
        let values: Vec<Vec<f32>> = (0..5)
            .map(|r| {
                (0..columns / BLOCK_LEN)
                    .flat_map(|b| hostile_block(round * 97 + r * 13 + b as u64, &mut stream))
                    .collect()
            })
            .collect();
        check_plane(
            isa,
            &plane,
            &quantized(&values, columns),
            &format!("hostile round {round}"),
        );
    }
}

#[test]
fn the_extreme_integers_and_scales_are_exact() {
    let isa = Isa::detect();
    let (rows, columns) = (32, 256);
    // Codes 7 (+12) and 15 (-12) everywhere, activations of +-127 everywhere: I = +-48,768.
    let codes: Vec<u8> = (0..rows * columns)
        .map(|i| if (i / columns) % 2 == 0 { 7 } else { 15 })
        .collect();
    let mut acts = QuantizedRows::new(4, columns).unwrap();
    let full = vec![127_i8; columns];
    let negative = vec![-127_i8; columns];
    let alternating: Vec<i8> = (0..columns)
        .map(|i| if i % 2 == 0 { 127 } else { -127 })
        .collect();
    let foreign = vec![-128_i8; columns]; // a code another producer wrote: still exact
    let blocks = columns / BLOCK_LEN;
    let scales: Vec<f32> = (0..blocks)
        .map(|b| [1.0, 2.0e-38, 3.0e36, f32::MAX / 127.0][b % 4])
        .collect();
    for (r, row) in [&full, &negative, &alternating, &foreign]
        .into_iter()
        .enumerate()
    {
        acts.set_codes(r, row, &scales).unwrap();
    }
    // Every E8M0 byte across the rows, 254 and 0 included (c overflows to +inf and underflows to 0).
    for e_set in [[0_u8, 1, 2, 3], [252, 253, 254, 128], [127, 0, 254, 1]] {
        let e8m0: Vec<u8> = (0..rows * blocks).map(|i| e_set[i % 4]).collect();
        let plane = Canonical {
            rows,
            columns,
            codes: codes.clone(),
            e8m0,
        };
        check_plane(isa, &plane, &acts, &format!("extremes {e_set:?}"));
    }
    // The integer itself, by the definition.
    let w7 = [7_u8; BLOCK_LEN];
    assert_eq!(definition::block_integer(&w7, &[127; BLOCK_LEN]), 48_768);
    assert_eq!(
        definition::block_integer(&[15; BLOCK_LEN], &[127; BLOCK_LEN]),
        -48_768
    );
}

#[test]
fn a_piece_starts_at_plus_zero_and_zero_times_infinity_is_nan() {
    // §5: a piece is its partials summed in ascending block order from +0.0. Plane rows 0-7 are +12
    // everywhere under E8M0 0 (s = 2^-128), rows 8-15 random under E8M0 254 (s = 2^126).
    // Activation 0: q = -1 under d = 2^-30, so rows 0-7 have I = -384 < 0 in every block under
    // c = f32(2^-158) = +0: every partial is -0.0, and only a piece started at +0.0 answers +0.0.
    // Activation 1: q = 0 under d = 2^10, so rows 8-15 have I = 0 under c = +inf: 0 * inf is NaN,
    // answered as the canonical NaN; rows 0-7 answer +0.0. Every piece depth: 1, 2, 3, 5, 10 and
    // 80 blocks, beside random rows so the special ones ride in every tile shape.
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0007);
    for blocks in [1, 2, 3, 5, 10, 80] {
        let (rows, columns) = (16, blocks * BLOCK_LEN);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|i| {
                if i / columns < 8 {
                    7
                } else {
                    stream.below(16) as u8
                }
            })
            .collect();
        let e8m0: Vec<u8> = (0..rows * blocks)
            .map(|i| if i / blocks < 8 { 0 } else { 254 })
            .collect();
        let plane = Canonical {
            rows,
            columns,
            codes,
            e8m0,
        };
        for n in [2, 3, 9] {
            let mut acts = QuantizedRows::new(n, columns).unwrap();
            acts.set_codes(
                0,
                &vec![-1; columns],
                &vec![f32::from_bits(0x3080_0000); blocks],
            )
            .unwrap();
            acts.set_codes(1, &vec![0; columns], &vec![1024.0; blocks])
                .unwrap();
            for r in 2..n {
                acts.quantize(r, &random_values(&mut stream, columns))
                    .unwrap();
            }
            check_plane(
                isa,
                &plane,
                &acts,
                &format!("signed zero, {blocks} blocks, n={n}"),
            );
            let bytes = plane.packed();
            let view = Mxfp4Plane::new(&bytes, rows, columns).unwrap();
            let x = acts.rows(0..n).unwrap();
            for path in paths(isa) {
                let mut out = vec![f32::from_bits(0xdead_beef); n * rows];
                product_on(isa, path, &view, &x, 0..view.groups(), &mut out).unwrap();
                let what = format!("{} at {blocks} blocks, n={n}", path.name());
                for (j, v) in out[..rows].iter().enumerate().take(8) {
                    assert_eq!(v.to_bits(), 0, "{what}: activation 0, row {j}");
                }
                for (j, v) in out[rows..2 * rows].iter().enumerate() {
                    let want = if j < 8 { 0 } else { 0x7fc0_0000 };
                    assert_eq!(v.to_bits(), want, "{what}: activation 1, row {j}");
                }
            }
        }
    }
}

#[test]
fn every_e8m0_byte_scales_exactly() {
    let isa = Isa::detect();
    let (rows, columns) = (16, 32);
    let mut stream = SplitMix64(0x5eed_0004);
    let mut acts = QuantizedRows::new(3, columns).unwrap();
    for r in 0..3 {
        let values = random_values(&mut stream, columns);
        acts.quantize(r, &values).unwrap();
    }
    for first in (0..255_u16).step_by(16) {
        let e8m0: Vec<u8> = (0..rows)
            .map(|j| (first as usize + j).min(254) as u8)
            .collect();
        let codes: Vec<u8> = (0..rows * columns)
            .map(|_| stream.below(16) as u8)
            .collect();
        check_plane(
            isa,
            &Canonical {
                rows,
                columns,
                codes,
                e8m0,
            },
            &acts,
            &format!("e8m0 from {first}"),
        );
    }
    for e in 0..=254_u8 {
        let s = definition::weight_scale(e).unwrap();
        assert_eq!(
            Some(s.to_bits()),
            reference::weight_scale(e).map(f32::to_bits),
            "e = {e}"
        );
    }
    assert_eq!(definition::weight_scale(255), None);
}

#[test]
fn a_row_is_the_same_alone_and_in_any_batch() {
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0005);
    for (rows, columns) in [(640, 2560), (2560, 640), (40, 320)] {
        let plane = Canonical::random(&mut stream, rows, columns, &TYPICAL);
        let bytes = plane.packed();
        let view = Mxfp4Plane::new(&bytes, rows, columns).unwrap();
        let batch = 17;
        let values: Vec<Vec<f32>> = (0..batch)
            .map(|_| random_values(&mut stream, columns))
            .collect();
        let all = quantized(&values, columns);
        for path in paths(isa) {
            // Alone.
            let alone: Vec<Vec<f32>> = (0..batch)
                .map(|r| {
                    let mut out = vec![0.0; rows];
                    product_on(
                        isa,
                        path,
                        &view,
                        &all.rows(r..r + 1).unwrap(),
                        0..view.groups(),
                        &mut out,
                    )
                    .unwrap();
                    out
                })
                .collect();
            // In every batch size and position.
            for size in 1..=batch {
                for start in [0, batch - size, (batch - size) / 2] {
                    let mut out = vec![0.0; size * rows];
                    let x = all.rows(start..start + size).unwrap();
                    product_on(isa, path, &view, &x, 0..view.groups(), &mut out).unwrap();
                    for (k, line) in out.chunks_exact(rows).enumerate() {
                        same_bits(
                            line,
                            &alone[start + k],
                            &format!("{} row {} in a batch of {size}", path.name(), start + k),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_quantizer_is_the_definition_over_the_half_precision_census() {
    // Every half-precision value as an element beside a maximum next to it (§10): each value `h`
    // in a block whose largest magnitude is `h` itself, the next binary32 above `|h|`, twice `|h|`,
    // or one of the fixed maxima.
    let mut stream = SplitMix64(0x5eed_0006);
    let half = |bits: u16| -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0_f32 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 31);
        let mantissa = f32::from(bits & 1023);
        match exponent {
            0 => sign * mantissa * 2.0_f32.powi(-24),
            31 if mantissa == 0.0 => sign * f32::INFINITY,
            31 => f32::NAN,
            _ => sign * (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15),
        }
    };
    let mut values = Vec::with_capacity(BLOCK_LEN * 65_536 * 4);
    for bits in 0..=u16::MAX {
        let h = half(bits);
        let m = h.abs();
        for neighbour in [m, f32::from_bits(m.to_bits().wrapping_add(1)), m * 2.0, 1.0] {
            let mut block: [f32; BLOCK_LEN] =
                std::array::from_fn(|_| (stream.unit() * 2.0 - 1.0) * m.min(1.0e30) * 0.5);
            block[(bits as usize) % BLOCK_LEN] = h;
            block[(bits as usize + 7) % BLOCK_LEN] =
                if bits % 2 == 0 { neighbour } else { -neighbour };
            values.extend_from_slice(&block);
        }
    }
    let mut codes = vec![0_i8; values.len()];
    let mut scales = vec![0.0_f32; values.len() / BLOCK_LEN];
    quantize_row(&values, &mut codes, &mut scales).unwrap();
    let (want_codes, want_scales) = definition::q8b32_vec(&values).unwrap();
    let (ref_codes, ref_scales) = reference::q8b32(&values);
    assert_eq!(codes, want_codes);
    assert_eq!(codes, ref_codes);
    same_bits(
        &scales,
        &want_scales,
        "quantizer scales against the definition",
    );
    same_bits(
        &scales,
        &ref_scales,
        "quantizer scales against the reference",
    );
    // The threshold and its neighbours.
    for bits in [0x0d7f_fffe_u32, 0x0d7f_ffff, 0x0d80_0000, 0x0d80_0001] {
        let mut block = [0.0_f32; BLOCK_LEN];
        block[9] = f32::from_bits(bits);
        let (q, d) = definition::q8b32_vec(&block).unwrap();
        if bits < 0x0d80_0000 {
            assert_eq!(d[0].to_bits(), 0, "below 2^-100 is a zero block");
        } else {
            assert_eq!(q[9], 127);
        }
        let (rq, rd) = reference::q8b32(&block);
        let mut kq = [0_i8; BLOCK_LEN];
        let mut kd = [0.0_f32; 1];
        quantize_row(&block, &mut kq, &mut kd).unwrap();
        assert_eq!(
            (kq.to_vec(), kd[0].to_bits()),
            (rq.clone(), rd[0].to_bits()),
            "kernel at {bits:#x}"
        );
        assert_eq!((q, d[0].to_bits()), (rq, rd[0].to_bits()));
    }
}

fn silu_check(isa: Isa, g: &[f32]) {
    let ones = vec![1.0_f32; g.len()];
    for level in [
        SimdLevel::Scalar,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
        SimdLevel::Neon,
    ] {
        let Some(isa) = isa.restricted_to(level) else {
            continue;
        };
        let mut out = vec![0.0_f32; g.len()];
        gated_silu(isa, g, &ones, &mut out).unwrap();
        for (x, o) in g.iter().zip(&out) {
            let want = reference::silu(*x);
            assert_eq!(
                o.to_bits(),
                want.to_bits(),
                "{level:?} silu({x:e} = {:#010x})",
                x.to_bits()
            );
            assert_eq!(
                definition::silu(*x).to_bits(),
                want.to_bits(),
                "definition silu({x:e})"
            );
        }
    }
}

#[test]
fn the_gated_silu_is_the_definition_on_every_level() {
    let isa = Isa::detect();
    // A strided census of every binary32 (the full census of `t` in [-32, 128) is
    // `the_silu_is_the_definition_over_every_binary32`, run on demand), and the edges.
    let mut g: Vec<f32> = (0..=u32::MAX / 4099)
        .map(|i| f32::from_bits(i * 4099))
        .collect();
    let l2e = definition::SILU_L2E;
    for edge in [-32.0_f32, 128.0, 127.0, 0.0, -1.0, 1.0] {
        let g0 = edge / l2e;
        for d in -64_i32..=64 {
            g.push(f32::from_bits(g0.to_bits().wrapping_add_signed(d)));
        }
    }
    g.extend([
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ]);
    silu_check(isa, &g);
    // Gating by u: a product per lane, NaN canonical.
    let u: Vec<f32> = g
        .iter()
        .enumerate()
        .map(|(i, _)| [1.5, -0.0, f32::INFINITY, 3.0e-39][i % 4])
        .collect();
    let mut out = vec![0.0_f32; g.len()];
    gated_silu(isa, &g, &u, &mut out).unwrap();
    for ((x, u), o) in g.iter().zip(&u).zip(&out) {
        let want = reference::silu(*x) * u;
        let want = if want.is_nan() {
            f32::from_bits(CANONICAL_NAN)
        } else {
            want
        };
        assert_eq!(o.to_bits(), want.to_bits(), "gated({x:e}, {u:e})");
    }
}

#[test]
#[ignore = "the whole census, about two billion values: run on demand (`--ignored`)"]
fn the_silu_is_the_definition_over_every_binary32() {
    let isa = Isa::detect();
    let chunk = 1_u64 << 24;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
    std::thread::scope(|scope| {
        for t in 0..threads {
            scope.spawn(move || {
                let mut start = t * chunk;
                while start <= u64::from(u32::MAX) {
                    let end = (start + chunk).min(u64::from(u32::MAX) + 1);
                    let g: Vec<f32> = (start..end).map(|b| f32::from_bits(b as u32)).collect();
                    silu_check(isa, &g);
                    start += threads * chunk;
                }
            });
        }
    });
}

#[test]
fn the_expert_chain_is_the_definition() {
    let isa = Isa::detect();
    let mut stream = SplitMix64(0x5eed_0007);
    for (shape, rows) in [
        (ExpertShape::FLASH_NEXT, vec![1, 2, 5, 8, 16]),
        (
            ExpertShape {
                hidden: 96,
                intermediate: 64,
            },
            vec![1, 3, 7],
        ),
        (
            ExpertShape {
                hidden: 320,
                intermediate: 32,
            },
            vec![1, 4],
        ),
    ] {
        let gate_up =
            Canonical::random(&mut stream, 2 * shape.intermediate, shape.hidden, &TYPICAL);
        let down = Canonical::random(&mut stream, shape.hidden, shape.intermediate, &TYPICAL);
        let mut unit = gate_up.packed();
        unit.extend(down.packed());
        unit.resize(
            tenta_w4a8::unit_bytes(shape.hidden, shape.intermediate).unwrap(),
            0,
        );
        let expert = Expert::from_unit(&unit, shape).unwrap();
        let max_rows = rows.iter().copied().max().unwrap();
        let values: Vec<Vec<f32>> = (0..max_rows)
            .map(|_| random_values(&mut stream, shape.hidden))
            .collect();
        let x = quantized(&values, shape.hidden);
        let want: Vec<Vec<f32>> = (0..max_rows)
            .map(|r| {
                let (q, d) = x.row(r).unwrap();
                let def = definition::expert(
                    (&gate_up.codes, &gate_up.e8m0),
                    (&down.codes, &down.e8m0),
                    shape.intermediate,
                    q,
                    d,
                )
                .unwrap();
                let reference = reference::expert(
                    (&gate_up.codes, &gate_up.e8m0),
                    (&down.codes, &down.e8m0),
                    shape.intermediate,
                    q,
                    d,
                );
                same_bits(&def, &reference, "expert: definition against reference");
                reference
            })
            .collect();
        let mut scratch = ExpertScratch::new(shape, max_rows).unwrap();
        for path in paths(isa) {
            for n in &rows {
                let mut y = vec![0.0_f32; n * shape.hidden];
                expert_on(
                    isa,
                    path,
                    &expert,
                    &x.rows(0..*n).unwrap(),
                    &mut scratch,
                    &mut y,
                )
                .unwrap();
                for (r, line) in y.chunks_exact(shape.hidden).enumerate() {
                    same_bits(
                        line,
                        &want[r],
                        &format!("expert {shape:?} {} n={n} row {r}", path.name()),
                    );
                }
            }
        }
    }
}

#[test]
fn the_refusals_hold() {
    assert_eq!(plane_bytes(16, 48), Err(W4a8Error::Columns { columns: 48 }));
    assert_eq!(
        QuantizedRows::new(1, 33).map(|_| ()),
        Err(W4a8Error::Columns { columns: 33 })
    );
    let mut q = vec![0_i8; 40];
    let mut d = vec![0.0_f32; 1];
    assert_eq!(
        quantize_row(&[0.0; 40], &mut q, &mut d),
        Err(W4a8Error::Columns { columns: 40 })
    );
    let codes = vec![0_u8; 16 * 64];
    let mut e8m0 = vec![127_u8; 16 * 2];
    e8m0[5 * 2] = 255;
    let mut bytes = vec![0_u8; plane_bytes(16, 64).unwrap()];
    assert_eq!(
        pack_plane(&codes, &e8m0, 16, 64, &mut bytes),
        Err(W4a8Error::NanScale { row: 5, block: 0 })
    );
    assert_eq!(
        definition::product_row(&codes[..64], &e8m0[10..12], &[0; 64], &[0.0; 2]),
        Err(W4a8Error::NanScale { row: 0, block: 0 })
    );
    // A width that is not the plane's, and a path the CPU lacks.
    e8m0[5 * 2] = 127;
    pack_plane(&codes, &e8m0, 16, 64, &mut bytes).unwrap();
    let plane = Mxfp4Plane::new(&bytes, 16, 64).unwrap();
    let acts = QuantizedRows::new(1, 96).unwrap();
    let mut out = vec![0.0; 16];
    let isa = Isa::detect();
    assert!(
        product_on(
            isa,
            KernelPath::Auto,
            &plane,
            &acts.rows(0..1).unwrap(),
            0..1,
            &mut out
        )
        .is_err()
    );
    let missing = if cfg!(target_arch = "x86_64") {
        KernelPath::NeonDot
    } else {
        KernelPath::Avx2
    };
    let acts = QuantizedRows::new(1, 64).unwrap();
    assert!(
        product_on(
            isa,
            missing,
            &plane,
            &acts.rows(0..1).unwrap(),
            0..1,
            &mut out
        )
        .is_err()
    );
}
