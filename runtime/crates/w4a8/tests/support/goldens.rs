// =============================================================================
// File: goldens.rs
// Description: The writers of the W4A8 golden fixtures: deterministic inputs (SplitMix64, hostile blocks, every edge the definition names; in v2 finite products at typical scales for K = 160, 224, 320, 640 and 2560 and the signed-zero and zero-times-infinity rows) and the crate definition's outputs, as text; shared by the example that writes `tests/fixtures/w4a8-goldens-v1.txt` and `-v2.txt` and the test that holds the files to them.
// Example: let text = goldens::fixture_text(); let v2 = goldens::fixture_text_v2();
// =============================================================================

use std::fmt::Write as _;

use tenta_w4a8::{BLOCK_LEN, definition};

/// The fixture's header: what it is, its encoding and the generator of its `generated` section.
pub const HEADER: &str = "\
# tenta-w4a8 goldens: the W4A8 int8 expert product, definition version 1
# (decisions/ADR-0050-amendment-2026-11-12-w4a8-int8-expert-product.md).
# Written by `cargo run -p tenta-w4a8 --example w4a8_goldens` from the crate's scalar definition;
# runtime/crates/w4a8/tests/goldens.rs holds the definition, tenta-reference and every CPU kernel to
# these lines, and a device kernel (gfx1201, CUDA, Metal) is checked against the same lines.
#
# Encoding. A line is `<key> <tokens>`. An f32 is its bit pattern, 8 hex digits. An E2M1 code is one
# hex digit (bit 3 the sign, bits 0-2 the magnitude index), an E8M0 byte and an int8 code two hex
# digits (int8 as two's complement). Matrices are row-major: `codes` holds rows x K digits, `e8m0`
# rows x K/32 bytes. An activation is given as its Q8B32 codes `q` (K) and scales `d` (K/32).
#
# Sections (a section starts with `case`):
#   case q8b32 <name> blocks <n>         in: 32n f32; q: 32n int8; d: n f32
#   case silu <name> values <n>          g: n f32; silu: n f32
#   case product <name> rows <R> columns <K> acts <N>
#                                        codes, e8m0, then per activation q, d, out (R f32)
#   case expert <name> hidden <H> intermediate <I> rows <N>
#                                        gate_up codes/e8m0 (2I x H, the I gate rows first),
#                                        down codes/e8m0 (H x I), then per row q, d (Q8B32 of x), y
#   case generated <name> hidden <H> intermediate <I> rows <N> seed <S>
#                                        a whole expert from the generator below: y0 (the first 8
#                                        outputs of row 0), fnv64 of every y bit pattern
#
# Generator of `generated` (SplitMix64: state += 0x9e3779b97f4a7c15; z = state;
# z = (z ^ z>>30) * 0xbf58476d1ce4e5b9; z = (z ^ z>>27) * 0x94d049bb133111eb; z ^ z>>31), one stream
# from <S>, drawn in this order: the gate_up codes (row-major, code = draw >> 60), the gate_up E8M0
# bytes (121 + (draw >> 61)), the down codes, the down E8M0 bytes, then the rows' inputs
# x = ((draw >> 40) - 2^23) / 2^23 (exact in f32), row by row; x is quantized by Q8B32. fnv64 is
# FNV-1a 64 (offset 0xcbf29ce484222325, prime 0x100000001b3) over the little-endian bytes of every
# output's f32 bits, row by row.
";

/// SplitMix64, the generator the header states.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn unit_signed(&mut self) -> f32 {
        let k = (self.next() >> 40) as i64 - (1 << 23);
        k as f32 / 8_388_608.0
    }
}

/// FNV-1a 64 over the little-endian bytes of the values' bits.
#[must_use]
pub fn fnv64(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn f32s(values: &[f32]) -> String {
    let mut out = String::with_capacity(values.len() * 9);
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{:08x}", v.to_bits());
    }
    out
}

fn nibbles(codes: &[u8]) -> String {
    codes
        .iter()
        .map(|c| char::from_digit(u32::from(*c), 16).unwrap_or('0'))
        .collect()
}

fn bytes(values: &[u8]) -> String {
    values.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn int8s(values: &[i8]) -> String {
    values.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{:02x}", b.cast_unsigned());
        s
    })
}

/// The E8M0 bytes the product cases draw from: typical scales and every edge.
const EDGE_SCALES: [u8; 12] = [0, 1, 2, 120, 122, 125, 127, 128, 130, 133, 253, 254];

/// Hostile Q8B32 blocks: every special case of §4, rounding ties, subnormals and the threshold.
fn hostile_blocks(stream: &mut SplitMix64) -> Vec<[f32; BLOCK_LEN]> {
    let threshold = f32::from_bits(0x0d80_0000);
    let mut blocks: Vec<[f32; BLOCK_LEN]> = Vec::new();
    let random =
        |s: &mut SplitMix64| -> [f32; BLOCK_LEN] { std::array::from_fn(|_| s.unit_signed()) };
    let mut nan = random(stream);
    nan[0] = f32::NAN;
    blocks.push(nan);
    let mut nan = random(stream);
    nan[31] = f32::from_bits(0xffc0_0001);
    blocks.push(nan);
    let mut inf = random(stream);
    inf[9] = f32::INFINITY;
    blocks.push(inf);
    let mut inf = random(stream);
    inf[17] = f32::NEG_INFINITY;
    blocks.push(inf);
    blocks.push([0.0; BLOCK_LEN]);
    blocks.push([-0.0; BLOCK_LEN]);
    for bits in [0x0d7f_ffff_u32, 0x0d80_0000, 0x0d80_0001] {
        let mut b = [0.0; BLOCK_LEN];
        b[4] = f32::from_bits(bits);
        b[5] = -f32::from_bits(bits) * 0.5;
        blocks.push(b);
    }
    blocks.push(std::array::from_fn(|i| threshold * (i as f32 / 31.0)));
    blocks.push(std::array::from_fn(|i| {
        f32::from_bits(1 + 12_345 * i as u32)
    }));
    blocks.push(std::array::from_fn(|i| {
        -f32::from_bits(0x0080_0000 - 1 - i as u32)
    }));
    blocks.push(std::array::from_fn(|i| {
        if i % 2 == 0 { f32::MAX } else { -f32::MAX }
    }));
    // Ties: m = 127 makes rcp = 1, so t = v and rne(0.5) = 0, rne(1.5) = 2, rne(2.5) = 2 …
    blocks.push(std::array::from_fn(|i| match i {
        0 => 127.0,
        _ => (i as f32 - 16.0) + 0.5,
    }));
    blocks.push(std::array::from_fn(|i| match i {
        0 => -127.0,
        _ => -((i as f32) * 0.5),
    }));
    // A value that rounds to 127.5 before the clamp cannot occur; the largest magnitude maps to 127.
    blocks.push(std::array::from_fn(|i| (i as f32 - 15.5) * 1.0e-20));
    blocks.push(std::array::from_fn(|i| (i as f32 - 15.5) * 3.0e37));
    for _ in 0..8 {
        blocks.push(random(stream));
    }
    blocks
}

fn product_case(
    out: &mut String,
    name: &str,
    stream: &mut SplitMix64,
    rows: usize,
    columns: usize,
    acts: &[(Vec<i8>, Vec<f32>)],
) {
    let blocks = columns / BLOCK_LEN;
    let codes: Vec<u8> = (0..rows * columns)
        .map(|_| (stream.next() >> 60) as u8)
        .collect();
    let e8m0: Vec<u8> = (0..rows * blocks)
        .map(|_| EDGE_SCALES[(stream.next() % EDGE_SCALES.len() as u64) as usize])
        .collect();
    let _ = writeln!(
        out,
        "case product {name} rows {rows} columns {columns} acts {}",
        acts.len()
    );
    let _ = writeln!(out, "codes {}", nibbles(&codes));
    let _ = writeln!(out, "e8m0 {}", bytes(&e8m0));
    for (q, d) in acts {
        let o = definition::product(&codes, &e8m0, rows, q, d).unwrap_or_default();
        let _ = writeln!(out, "q {}", int8s(q));
        let _ = writeln!(out, "d {}", f32s(d));
        let _ = writeln!(out, "out {}", f32s(&o));
    }
}

fn quantized(values: &[f32]) -> (Vec<i8>, Vec<f32>) {
    definition::q8b32_vec(values).unwrap_or_default()
}

/// The whole fixture text.
#[must_use]
pub fn fixture_text() -> String {
    let mut out = String::from(HEADER);
    let mut stream = SplitMix64(0x7e57_a8a8_0000_0001);

    // Q8B32.
    let hostile = hostile_blocks(&mut stream);
    let values: Vec<f32> = hostile.iter().flatten().copied().collect();
    let (q, d) = quantized(&values);
    let _ = writeln!(out, "case q8b32 hostile blocks {}", hostile.len());
    let _ = writeln!(out, "in {}", f32s(&values));
    let _ = writeln!(out, "q {}", int8s(&q));
    let _ = writeln!(out, "d {}", f32s(&d));

    // SiLU: the edges of t and a spread of values.
    let l2e = definition::SILU_L2E;
    let mut g: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        f32::MIN,
    ];
    for edge in [-32.0_f32, 128.0, 0.0, -24.0, 1.0, -1.0] {
        let g0 = edge / l2e;
        for delta in -3_i32..=3 {
            g.push(f32::from_bits(g0.to_bits().wrapping_add_signed(delta)));
        }
    }
    for _ in 0..200 {
        g.push(stream.unit_signed() * 100.0);
    }
    for _ in 0..56 {
        g.push(f32::from_bits((stream.next() >> 32) as u32));
    }
    let silu: Vec<f32> = g.iter().map(|x| definition::silu(*x)).collect();
    let _ = writeln!(out, "case silu spread values {}", g.len());
    let _ = writeln!(out, "g {}", f32s(&g));
    let _ = writeln!(out, "silu {}", f32s(&silu));

    // Products.
    let random_acts = |s: &mut SplitMix64, columns: usize, n: usize| -> Vec<(Vec<i8>, Vec<f32>)> {
        (0..n)
            .map(|_| quantized(&(0..columns).map(|_| s.unit_signed()).collect::<Vec<_>>()))
            .collect()
    };
    let acts = random_acts(&mut stream, 320, 3);
    product_case(&mut out, "k320-uneven-pieces", &mut stream, 16, 320, &acts);
    // Rows 0 and 1 take every hostile block except the NaN and infinite ones and the two whose
    // scale is near `f32::MAX / 127` (with a large E8M0 those overflow to opposite infinities);
    // row 2 carries one infinite block, so every output of it is NaN.
    let modest: Vec<[f32; BLOCK_LEN]> = hostile
        .iter()
        .enumerate()
        .filter(|(k, _)| *k >= 4 && *k != 12 && *k != 16)
        .map(|(_, b)| *b)
        .collect();
    let hostile_acts: Vec<(Vec<i8>, Vec<f32>)> = (0..3)
        .map(|r| {
            let row: Vec<f32> = (0..20)
                .flat_map(|b| {
                    if r == 2 && b == 5 {
                        hostile[2]
                    } else {
                        modest[(r * 7 + b * 3) % modest.len()]
                    }
                })
                .collect();
            quantized(&row)
        })
        .collect();
    product_case(
        &mut out,
        "k640-hostile",
        &mut stream,
        32,
        640,
        &hostile_acts,
    );
    let acts = random_acts(&mut stream, 96, 2);
    product_case(&mut out, "k96-two-pieces", &mut stream, 20, 96, &acts);
    let acts = random_acts(&mut stream, 32, 1);
    product_case(&mut out, "k32-one-piece", &mut stream, 16, 32, &acts);
    // Extremes: ±127 activations under scales that overflow c and underflow it.
    let extreme_acts: Vec<(Vec<i8>, Vec<f32>)> = vec![
        (
            vec![127; 256],
            vec![
                1.0,
                f32::MAX / 127.0,
                1.0e-38,
                3.0e36,
                0.5,
                2.0,
                1.0e-30,
                7.0,
            ],
        ),
        (
            vec![-127; 256],
            vec![f32::from_bits(0x0d80_0000) / 127.0; 8],
        ),
        (
            (0..256)
                .map(|i| if i % 3 == 0 { -127 } else { 127 })
                .collect(),
            vec![1.0; 8],
        ),
    ];
    product_case(
        &mut out,
        "k256-extremes",
        &mut stream,
        16,
        256,
        &extreme_acts,
    );

    // A small expert.
    expert_case(&mut out, "h96-i64", &mut stream, 96, 64, 3);

    // A whole Flash-Next expert from the stated generator.
    let (h, i, n, seed) = (2560, 640, 2, 0x0f1a_5400_0000_0001_u64);
    let y = generated_expert(h, i, n, seed);
    let _ = writeln!(
        out,
        "case generated flash-next hidden {h} intermediate {i} rows {n} seed {seed:#018x}"
    );
    let _ = writeln!(out, "y0 {}", f32s(y.get(..8).unwrap_or(&[])));
    let _ = writeln!(out, "fnv64 {:016x}", fnv64(&y));
    out
}

fn expert_case(
    out: &mut String,
    name: &str,
    stream: &mut SplitMix64,
    h: usize,
    i: usize,
    n: usize,
) {
    let gu_codes: Vec<u8> = (0..2 * i * h)
        .map(|_| (stream.next() >> 60) as u8)
        .collect();
    let gu_e8m0: Vec<u8> = (0..2 * i * h / BLOCK_LEN)
        .map(|_| 121 + (stream.next() >> 61) as u8)
        .collect();
    let dn_codes: Vec<u8> = (0..h * i).map(|_| (stream.next() >> 60) as u8).collect();
    let dn_e8m0: Vec<u8> = (0..h * i / BLOCK_LEN)
        .map(|_| 121 + (stream.next() >> 61) as u8)
        .collect();
    let _ = writeln!(
        out,
        "case expert {name} hidden {h} intermediate {i} rows {n}"
    );
    let _ = writeln!(out, "gate_up_codes {}", nibbles(&gu_codes));
    let _ = writeln!(out, "gate_up_e8m0 {}", bytes(&gu_e8m0));
    let _ = writeln!(out, "down_codes {}", nibbles(&dn_codes));
    let _ = writeln!(out, "down_e8m0 {}", bytes(&dn_e8m0));
    for _ in 0..n {
        let x: Vec<f32> = (0..h).map(|_| stream.unit_signed()).collect();
        let (q, d) = quantized(&x);
        let y = definition::expert((&gu_codes, &gu_e8m0), (&dn_codes, &dn_e8m0), i, &q, &d)
            .unwrap_or_default();
        let _ = writeln!(out, "q {}", int8s(&q));
        let _ = writeln!(out, "d {}", f32s(&d));
        let _ = writeln!(out, "y {}", f32s(&y));
    }
}

/// The canonical planes and quantized rows of a `generated` case.
pub struct Generated {
    pub gate_up_codes: Vec<u8>,
    pub gate_up_e8m0: Vec<u8>,
    pub down_codes: Vec<u8>,
    pub down_e8m0: Vec<u8>,
    pub x: Vec<(Vec<i8>, Vec<f32>)>,
}

/// The inputs of a `generated` case, drawn as the header states.
#[must_use]
pub fn generated_inputs(h: usize, i: usize, n: usize, seed: u64) -> Generated {
    let mut s = SplitMix64(seed);
    let gate_up_codes = (0..2 * i * h).map(|_| (s.next() >> 60) as u8).collect();
    let gate_up_e8m0 = (0..2 * i * h / BLOCK_LEN)
        .map(|_| 121 + (s.next() >> 61) as u8)
        .collect();
    let down_codes = (0..h * i).map(|_| (s.next() >> 60) as u8).collect();
    let down_e8m0 = (0..h * i / BLOCK_LEN)
        .map(|_| 121 + (s.next() >> 61) as u8)
        .collect();
    let x = (0..n)
        .map(|_| quantized(&(0..h).map(|_| s.unit_signed()).collect::<Vec<_>>()))
        .collect();
    Generated {
        gate_up_codes,
        gate_up_e8m0,
        down_codes,
        down_e8m0,
        x,
    }
}

/// The definition's outputs of a `generated` case, row by row.
#[must_use]
pub fn generated_expert(h: usize, i: usize, n: usize, seed: u64) -> Vec<f32> {
    let g = generated_inputs(h, i, n, seed);
    g.x.iter()
        .flat_map(|(q, d)| {
            definition::expert(
                (&g.gate_up_codes, &g.gate_up_e8m0),
                (&g.down_codes, &g.down_e8m0),
                i,
                q,
                d,
            )
            .unwrap_or_default()
        })
        .collect()
}

/// The v2 fixture's header (v1 stays as it was: a frozen golden is never rewritten).
pub const HEADER_V2: &str = "\
# tenta-w4a8 goldens v2: the W4A8 int8 expert product, definition version 1
# (decisions/ADR-0050-amendment-2026-11-12-w4a8-int8-expert-product.md).
# Written by `cargo run -p tenta-w4a8 --example w4a8_goldens -- v2` from the crate's scalar
# definition; runtime/crates/w4a8/tests/goldens.rs holds the definition, tenta-reference and every
# CPU kernel to these lines, and a device kernel (gfx1201, CUDA, Metal) is checked against them.
# v1 (w4a8-goldens-v1.txt) is kept: most of its product outputs are infinite or NaN (its scales are
# the edges), it has no case of 4 to 7 blocks and its K = 2560 case is only a digest. v2 adds:
#   - products at typical scales (E8M0 121..=128, activations Q8B32 of values in [-1, 1)) for
#     K = 160 (5 blocks, four pieces), 224 (7 blocks, four uneven pieces), 320 (10 blocks, eight
#     uneven pieces), 640 and 2560 (eight pieces), every output finite and given literally, the
#     first and last on a partial row group;
#   - `signed-zero-and-nan`: plane rows 0-7 are +12 everywhere under E8M0 0 (s = 2^-128), rows 8-15
#     random under E8M0 254 (s = 2^126). Activation 0 is q = -1 everywhere under d = 2^-30: rows 0-7
#     have I = -384 < 0 in every block under c = f32(2^-158) = +0, every partial -0.0, and a piece
#     summed from +0.0 answers +0.0 (one summed from its first partial would answer -0.0).
#     Activation 1 is q = 0 under d = 2^10: rows 8-15 have I = 0 under c = f32(2^136) = +inf, so
#     0 * inf is NaN and the answer the canonical NaN; rows 0-7 answer +0.0.
#
# Encoding and sections: as v1 (`case product <name> rows <R> columns <K> acts <N>`, then codes,
# e8m0, and per activation q, d, out).
";

/// The E8M0 bytes of a typical plane: `s` from 2^-7 to 2^0.
fn typical_scale(stream: &mut SplitMix64) -> u8 {
    121 + (stream.next() >> 61) as u8
}

fn typical_product_case(
    out: &mut String,
    name: &str,
    stream: &mut SplitMix64,
    rows: usize,
    columns: usize,
    acts: usize,
) {
    let blocks = columns / BLOCK_LEN;
    let codes: Vec<u8> = (0..rows * columns)
        .map(|_| (stream.next() >> 60) as u8)
        .collect();
    let e8m0: Vec<u8> = (0..rows * blocks).map(|_| typical_scale(stream)).collect();
    let rows_of_acts: Vec<(Vec<i8>, Vec<f32>)> = (0..acts)
        .map(|_| {
            quantized(
                &(0..columns)
                    .map(|_| stream.unit_signed())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    literal_product_case(out, name, rows, columns, &codes, &e8m0, &rows_of_acts);
}

fn literal_product_case(
    out: &mut String,
    name: &str,
    rows: usize,
    columns: usize,
    codes: &[u8],
    e8m0: &[u8],
    acts: &[(Vec<i8>, Vec<f32>)],
) {
    let _ = writeln!(
        out,
        "case product {name} rows {rows} columns {columns} acts {}",
        acts.len()
    );
    let _ = writeln!(out, "codes {}", nibbles(codes));
    let _ = writeln!(out, "e8m0 {}", bytes(e8m0));
    for (q, d) in acts {
        let o = definition::product(codes, e8m0, rows, q, d).unwrap_or_default();
        let _ = writeln!(out, "q {}", int8s(q));
        let _ = writeln!(out, "d {}", f32s(d));
        let _ = writeln!(out, "out {}", f32s(&o));
    }
}

/// One activation row: its Q8B32 codes and scales.
pub type QuantizedRow = (Vec<i8>, Vec<f32>);

/// The signed-zero and zero-times-infinity plane and activations (the header's
/// `signed-zero-and-nan`), at `columns`.
#[must_use]
pub fn signed_zero_case(
    stream: &mut SplitMix64,
    columns: usize,
) -> (Vec<u8>, Vec<u8>, Vec<QuantizedRow>) {
    let (rows, blocks) = (16, columns / BLOCK_LEN);
    let codes: Vec<u8> = (0..rows * columns)
        .map(|i| {
            if i / columns < 8 {
                7
            } else {
                (stream.next() >> 60) as u8
            }
        })
        .collect();
    let e8m0: Vec<u8> = (0..rows * blocks)
        .map(|i| if i / blocks < 8 { 0 } else { 254 })
        .collect();
    let acts = vec![
        (
            vec![-1_i8; columns],
            vec![f32::from_bits(0x3080_0000); blocks],
        ), // 2^-30
        (vec![0_i8; columns], vec![1024.0; blocks]),
    ];
    (codes, e8m0, acts)
}

/// The whole v2 fixture text.
#[must_use]
pub fn fixture_text_v2() -> String {
    let mut out = String::from(HEADER_V2);
    let mut stream = SplitMix64(0x7e57_a8a8_0000_0002);
    typical_product_case(&mut out, "k160-five-blocks", &mut stream, 20, 160, 3);
    typical_product_case(&mut out, "k224-seven-blocks", &mut stream, 16, 224, 3);
    typical_product_case(&mut out, "k320-ten-blocks", &mut stream, 32, 320, 3);
    typical_product_case(&mut out, "k640-twenty-blocks", &mut stream, 32, 640, 2);
    typical_product_case(&mut out, "k2560-eighty-blocks", &mut stream, 24, 2560, 2);
    let (codes, e8m0, acts) = signed_zero_case(&mut stream, 320);
    literal_product_case(
        &mut out,
        "signed-zero-and-nan",
        16,
        320,
        &codes,
        &e8m0,
        &acts,
    );
    out
}
