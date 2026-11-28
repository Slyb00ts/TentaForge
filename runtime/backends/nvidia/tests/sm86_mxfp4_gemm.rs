// =============================================================================
// File: sm86_mxfp4_gemm.rs
// Description: The BF16-`mma` W4A4 MXFP4 product (`mxfp4_w4a4_gemm_s8`) on a real sm_86 card: random
//              MXFP4 weights, activations quantised as Quark does (the reference crate), compared with
//              the exact f64 product of the decoded values - bit for bit where every sum is exact in f32,
//              within a bound relative to the sum of term magnitudes otherwise - and checked row-invariant
//              (a token alone, in a batch, and in reversed order gives the same bits); the tiled product of
//              prompt passes (`mxfp4_w4a4_gemm_s8_tiled`, also cut into parts) is checked bit for bit against it, whole and as a
//              tensor-parallel rank's pieces added by the rank tree. Ignored by default
//              (a GPU process on card 0); run by name with `--ignored`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::mxfp4_gemm_s8::{
    TILED_S8_TOKENS, TILED_S8_WIDE_TOKENS, decode_launch_config_pieces, launch_config,
    launch_config_pieces, mxfp4_decode_activations, mxfp4_decode_activations_paired,
    mxfp4_w4a4_gemm_s8, mxfp4_w4a4_gemm_s8_paired, mxfp4_w4a4_gemm_s8_pieces,
    mxfp4_w4a4_gemm_s8_tiled, mxfp4_w4a4_gemm_s8_tiled_parts, repack_weights, tiled_launch_config,
    tiled_parts_launch_config, token_groups, tree_parts_f32, tree_parts_launch_config,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_reference::mxfp4::{
    E2M1_MAGNITUDES, e2m1_value, e8m0_value, quark_e2m1_round, quark_even_scale, quark_mxfp4_qdq,
};
use tenta_tensor_parallel::partition::rank_tree_sum;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn code_of(value: f32) -> u8 {
    let magnitude = E2M1_MAGNITUDES
        .iter()
        .position(|&m| m == value.abs())
        .expect("a rounded E2M1 value");
    u8::try_from(magnitude).unwrap() | if value < 0.0 { 8 } else { 0 }
}

fn pack_block(codes: &[u8; 32]) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for (j, byte) in bytes.iter_mut().enumerate() {
        *byte = codes[j] | (codes[j + 16] << 4);
    }
    bytes
}

struct Case {
    k: usize,
    n: usize,
    w_data: Vec<u8>,
    w_scale: Vec<u8>,
    /// per token: code bytes and scale bytes
    x_data: Vec<Vec<u8>>,
    x_scale: Vec<Vec<u8>>,
    expected: Vec<f64>,
    magnitude: Vec<f64>,
}

fn case(k: usize, n: usize, m: usize, wide: bool, seed: u64) -> Case {
    case_with(k, n, m, wide, seed, true)
}

/// [`case`], with the exact sums (`expected`, `magnitude`) only when `sums`.
fn case_with(k: usize, n: usize, m: usize, wide: bool, seed: u64, sums: bool) -> Case {
    let mut rng = Rng(seed);
    let blocks = k / 32;
    let (mut w_data, mut w_scale) = (Vec::new(), Vec::new());
    let mut w_vals = vec![0f64; if sums { n * k } else { 0 }];
    for row in 0..n {
        for b in 0..blocks {
            let scale = if wide {
                100 + (rng.next() % 51) as u8
            } else {
                120 + (rng.next() % 8) as u8
            };
            let mut codes = [0u8; 32];
            for (e, c) in codes.iter_mut().enumerate() {
                *c = (rng.next() & 15) as u8;
                if sums {
                    w_vals[row * k + b * 32 + e] =
                        f64::from(e2m1_value(*c)) * f64::from(e8m0_value(scale));
                }
            }
            w_data.extend_from_slice(&pack_block(&codes));
            w_scale.push(scale);
        }
    }
    let (mut x_data, mut x_scale) = (Vec::new(), Vec::new());
    let mut x_vals = vec![0f64; if sums { m * k } else { 0 }];
    for tok in 0..m {
        let (mut data, mut scales) = (Vec::new(), Vec::new());
        for b in 0..blocks {
            let gain = if wide {
                2.0f32.powi((rng.next() % 17) as i32 - 8)
            } else {
                1.0
            };
            let mut block = [0f32; 32];
            for v in &mut block {
                let u = (rng.unit() + rng.unit() + rng.unit() - 1.5) * 2.0;
                *v = gain
                    * if rng.next().is_multiple_of(97) {
                        u * 20.0
                    } else {
                        u
                    };
            }
            let scale = quark_even_scale(block.iter().fold(0f32, |a, v| a.max(v.abs())));
            let mut qdq = block;
            quark_mxfp4_qdq(&mut qdq);
            let mut codes = [0u8; 32];
            for (e, c) in codes.iter_mut().enumerate() {
                let q = quark_e2m1_round(block[e] / scale);
                *c = code_of(if q == 0.0 { 0.0 } else { q });
                let dec = e2m1_value(*c) * scale;
                assert_eq!(dec.to_bits(), qdq[e].to_bits());
                if sums {
                    x_vals[tok * k + b * 32 + e] = f64::from(dec);
                }
            }
            data.extend_from_slice(&pack_block(&codes));
            scales.push(u8::try_from(scale.to_bits() >> 23).unwrap());
        }
        x_data.push(data);
        x_scale.push(scales);
    }
    let (mut expected, mut magnitude) = (Vec::new(), Vec::new());
    for tok in 0..if sums { m } else { 0 } {
        for row in 0..n {
            let terms = (0..k).map(|i| w_vals[row * k + i] * x_vals[tok * k + i]);
            expected.push(terms.clone().sum());
            magnitude.push(terms.map(f64::abs).sum());
        }
    }
    Case {
        k,
        n,
        w_data,
        w_scale,
        x_data,
        x_scale,
        expected,
        magnitude,
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Runs the kernel on tokens `order` of `case` and returns `out[position][row]`.
fn run(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    map: &ModuleMap,
    case: &Case,
    order: &[usize],
) -> Vec<f32> {
    run_pieces(card, map, case, order, 8)
}

/// [`run`] with the product cut into `pieces` warps over the case's `K`.
fn run_pieces(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    map: &ModuleMap,
    case: &Case,
    order: &[usize],
    pieces: u32,
) -> Vec<f32> {
    let kernel = mxfp4_w4a4_gemm_s8_pieces(
        Target::Sm86,
        token_groups(order.len() as u32),
        pieces as usize,
    )
    .expect("builds");
    let loaded = map
        .load(card, &kernel.descriptor, &kernel.image)
        .expect("loads");
    let decoder = mxfp4_decode_activations(Target::Sm86).expect("builds");
    let decode = map
        .load(card, &decoder.descriptor, &decoder.image)
        .expect("loads");
    let m = order.len();
    let x_data: Vec<u8> = order.iter().flat_map(|&t| case.x_data[t].clone()).collect();
    let x_scale: Vec<u8> = order
        .iter()
        .flat_map(|&t| case.x_scale[t].clone())
        .collect();
    let upload = |bytes: &[u8]| {
        let buffer = card.alloc(bytes.len().max(16)).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    };
    let (packed, packed_scales) = repack_weights(&case.w_data, &case.w_scale, case.n, case.k);
    let (wd, ws) = (upload(&packed), upload(&packed_scales));
    let (xd, xs) = (upload(&x_data), upload(&x_scale));
    let xb = card.alloc(m * case.k).unwrap();
    let xsf = card.alloc(m * case.k / 8).unwrap();
    let out = card.alloc(m * case.n * 4).unwrap();
    out.fill(0xff).unwrap();
    decode
        .launch(
            &decode_launch_config_pieces(case.k as u32, m as u32, pieces).expect("shape"),
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&xs),
                Arg::Ptr(&xb),
                Arg::Ptr(&xsf),
                Arg::U32(case.k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .expect("decode launch");
    let config =
        launch_config_pieces(case.k as u32, case.n as u32, m as u32, pieces).expect("shape");
    loaded
        .launch(
            &config,
            &[
                Arg::Ptr(&wd),
                Arg::Ptr(&ws),
                Arg::Ptr(&xb),
                Arg::Ptr(&xsf),
                Arg::Ptr(&out),
                Arg::U32(case.k as u32),
                Arg::U32(case.n as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .expect("launch");
    card.synchronize().unwrap();
    let mut bytes = vec![0u8; m * case.n * 4];
    out.read(&mut bytes).unwrap();
    floats(&bytes)
}

#[test]
#[ignore = "opens card 0"]
fn bf16_mma_mxfp4_product_matches_the_exact_sum_and_is_row_invariant() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    assert_eq!(card.info().compute_capability, (8, 6));
    let map = ModuleMap::new();
    for (k, n, m, wide) in [
        (1024, 16, 1, false),
        (1024, 64, 11, false),
        (4096, 128, 1, false),
        (1024, 32, 64, false),
        (5120, 48, 9, false),
        (1024, 64, 11, true),
        (1024, 32, 40, false),
        (1024, 16, 33, true),
        (4096, 64, 24, true),
        (1024, 48, 17, false),
        (5120, 32, 20, true),
        (2048, 16, 28, false),
    ] {
        let case = case(
            k,
            n,
            m,
            wide,
            0x9e37_79b9_7f4a_7c15 ^ (k * 31 + n * 7 + m) as u64,
        );
        let all: Vec<usize> = (0..m).collect();
        let got = run(&card, &map, &case, &all);
        for (i, &out) in got.iter().enumerate() {
            let (exact, mag) = (case.expected[i], case.magnitude[i]);
            let value = f64::from(out);
            if wide {
                assert!(
                    (value - exact).abs() <= 1e-5 * mag + 1e-30,
                    "k={k} n={n} m={m} wide: out[{i}] = {value}, exact {exact}, magnitude {mag}"
                );
            } else {
                assert_eq!(
                    out.to_bits(),
                    (exact as f32).to_bits(),
                    "k={k} n={n} m={m}: out[{i}] = {value}, exact {exact}"
                );
            }
        }
        // row invariance: reversed batch, and every token alone
        let reversed: Vec<usize> = (0..m).rev().collect();
        let back = run(&card, &map, &case, &reversed);
        for (position, &token) in reversed.iter().enumerate() {
            assert_eq!(
                &back[position * n..(position + 1) * n],
                &got[token * n..(token + 1) * n],
                "k={k} m={m}: token {token} changed in a reversed batch"
            );
        }
        for token in [0, m / 2, m - 1] {
            let alone = run(&card, &map, &case, &[token]);
            assert_eq!(
                &alone[..],
                &got[token * n..(token + 1) * n],
                "k={k} m={m}: token {token} alone"
            );
        }
        eprintln!("k={k} n={n} m={m} wide={wide}: ok");
    }
}

/// A case's weights on the card, uploaded once for every batch both products run.
struct OnCard {
    wd: tenta_backend_nvidia::driver::DeviceBuffer,
    ws: tenta_backend_nvidia::driver::DeviceBuffer,
}

/// Which product a run takes.
#[derive(Clone, Copy, Debug)]
enum Product {
    /// `mxfp4_w4a4_gemm_s8_g*` (eight pieces).
    S8,
    /// `mxfp4_w4a4_gemm_s8_g*_paired` of this many pieces after the paired decode.
    Paired(u32),
    /// `mxfp4_w4a4_gemm_s8_tiled` of this many row tiles and pieces after the paired decode.
    Tiled(usize, u32),
    /// `mxfp4_w4a4_gemm_s8_tiled_r8_t64` (sixty-four tokens a block) of this many pieces after the paired decode.
    Wide(u32),
    /// `mxfp4_w4a4_gemm_s8_tiled_parts` of four row tiles cut into this many parts, then `tree_parts_f32`.
    Parts(u32),
}

/// Runs `product` over `order`'s tokens; `out[position][row]`.
fn run_on_card(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    map: &ModuleMap,
    case: &Case,
    weights: &OnCard,
    order: &[usize],
    product: Product,
) -> Vec<f32> {
    let m = order.len();
    let (kernel, decoder, config) = match product {
        Product::Parts(parts) => (
            mxfp4_w4a4_gemm_s8_tiled_parts(Target::Sm86, 4, 8, parts as usize).expect("builds"),
            mxfp4_decode_activations_paired(Target::Sm86).expect("builds"),
            tiled_parts_launch_config(case.k as u32, case.n as u32, m as u32, 4, 8, parts)
                .expect("shape"),
        ),
        Product::Tiled(rt, pieces) => (
            mxfp4_w4a4_gemm_s8_tiled(Target::Sm86, rt, pieces as usize, TILED_S8_TOKENS)
                .expect("builds"),
            mxfp4_decode_activations_paired(Target::Sm86).expect("builds"),
            tiled_launch_config(
                case.k as u32,
                case.n as u32,
                m as u32,
                rt as u32,
                pieces,
                TILED_S8_TOKENS,
            )
            .expect("shape"),
        ),
        Product::Wide(pieces) => (
            mxfp4_w4a4_gemm_s8_tiled(Target::Sm86, 8, pieces as usize, TILED_S8_WIDE_TOKENS)
                .expect("builds"),
            mxfp4_decode_activations_paired(Target::Sm86).expect("builds"),
            tiled_launch_config(
                case.k as u32,
                case.n as u32,
                m as u32,
                8,
                pieces,
                TILED_S8_WIDE_TOKENS,
            )
            .expect("shape"),
        ),
        Product::Paired(pieces) => (
            mxfp4_w4a4_gemm_s8_paired(Target::Sm86, token_groups(m as u32), pieces as usize)
                .expect("builds"),
            mxfp4_decode_activations_paired(Target::Sm86).expect("builds"),
            launch_config_pieces(case.k as u32, case.n as u32, m as u32, pieces).expect("shape"),
        ),
        Product::S8 => (
            mxfp4_w4a4_gemm_s8(Target::Sm86, token_groups(m as u32)).expect("builds"),
            mxfp4_decode_activations(Target::Sm86).expect("builds"),
            launch_config(case.k as u32, case.n as u32, m as u32).expect("shape"),
        ),
    };
    let loaded = map
        .load(card, &kernel.descriptor, &kernel.image)
        .expect("loads");
    let decode = map
        .load(card, &decoder.descriptor, &decoder.image)
        .expect("loads");
    let x_data: Vec<u8> = order.iter().flat_map(|&t| case.x_data[t].clone()).collect();
    let x_scale: Vec<u8> = order
        .iter()
        .flat_map(|&t| case.x_scale[t].clone())
        .collect();
    let upload = |bytes: &[u8]| {
        let buffer = card.alloc(bytes.len().max(16)).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    };
    let (xd, xs) = (upload(&x_data), upload(&x_scale));
    let xb = card.alloc(m * case.k).unwrap();
    let xsf = card.alloc(m * case.k / 8).unwrap();
    let out = card.alloc(m * case.n * 4).unwrap();
    out.fill(0xff).unwrap();
    let parts = match product {
        Product::Parts(parts) => parts as usize,
        _ => 1,
    };
    let product_out = if parts > 1 {
        let scratch = card.alloc(parts * m * case.n * 4).unwrap();
        scratch.fill(0xff).unwrap();
        scratch
    } else {
        card.alloc(16).unwrap()
    };
    // the decode is the same for any cut (the engine's granule: one piece)
    decode
        .launch(
            &decode_launch_config_pieces(case.k as u32, m as u32, 1).expect("shape"),
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&xs),
                Arg::Ptr(&xb),
                Arg::Ptr(&xsf),
                Arg::U32(case.k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .expect("decode launch");
    loaded
        .launch(
            &config,
            &[
                Arg::Ptr(&weights.wd),
                Arg::Ptr(&weights.ws),
                Arg::Ptr(&xb),
                Arg::Ptr(&xsf),
                Arg::Ptr(if parts > 1 { &product_out } else { &out }),
                Arg::U32(case.k as u32),
                Arg::U32(case.n as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .expect("launch");
    if parts > 1 {
        let tree = tree_parts_f32(Target::Sm86, parts).expect("builds");
        let tree = map
            .load(card, &tree.descriptor, &tree.image)
            .expect("loads");
        let len = (m * case.n) as u32;
        tree.launch(
            &tree_parts_launch_config(len).expect("shape"),
            &[Arg::Ptr(&product_out), Arg::Ptr(&out), Arg::U32(len)],
            None,
        )
        .expect("tree launch");
    }
    card.synchronize().unwrap();
    let mut bytes = vec![0u8; m * case.n * 4];
    out.read(&mut bytes).unwrap();
    floats(&bytes)
}

fn on_card(card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>, case: &Case) -> OnCard {
    let (packed, packed_scales) = repack_weights(&case.w_data, &case.w_scale, case.n, case.k);
    let upload = |bytes: &[u8]| {
        let buffer = card.alloc(bytes.len().max(16)).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    };
    OnCard {
        wd: upload(&packed),
        ws: upload(&packed_scales),
    }
}

/// The products the engine runs (tiled of 4 and 8 row tiles, of 8 row tiles and 64 tokens a block, the paired eight-warp one of the batch's token
/// groups, and the tiled one of four row tiles cut into four and eight parts joined by the rest of the tree) answer `mxfp4_w4a4_gemm_s8_g*`'s bits for decode batches of 1 to 32 tokens (a token tile partly empty
/// included) and prompt batches from 33 to 256 over the model's contractions (and widths that are not a whole
/// number of the tiled product's row blocks), wide sums included; where every sum is exact it is the exact sum; a
/// token alone, in a batch and in reversed order gives its bits.
#[test]
#[ignore = "opens card 0"]
fn the_tiled_product_is_the_s8_products_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    assert_eq!(card.info().compute_capability, (8, 6));
    let map = ModuleMap::new();
    let batches = [
        1usize, 7, 16, 17, 24, 25, 32, 33, 40, 64, 100, 128, 200, 256,
    ];
    for (k, n, wide, sums) in [
        (1024, 80, false, true),
        (5120, 48, false, true),
        (5120, 1040, true, true),
        (6144, 208, true, false),
        (5120, 17_408, true, false),
        (6144, 5120, true, false),
        (17_408, 5120, true, false),
        (17_408, 1056, false, false),
    ] {
        let largest = *batches.last().unwrap();
        let case = case_with(
            k,
            n,
            if sums { 64 } else { largest },
            wide,
            0x2545_f491_4f6c_dd1d ^ (k * 17 + n) as u64,
            sums,
        );
        let weights = on_card(&card, &case);
        for &m in batches.iter().filter(|&&m| m <= case.x_data.len()) {
            let all: Vec<usize> = (0..m).collect();
            let old = run_on_card(&card, &map, &case, &weights, &all, Product::S8);
            for product in [
                Product::Tiled(4, 8),
                Product::Tiled(8, 8),
                Product::Wide(8),
                Product::Paired(8),
                Product::Parts(4),
                Product::Parts(8),
            ] {
                let new = run_on_card(&card, &map, &case, &weights, &all, product);
                let differ = new
                    .iter()
                    .zip(&old)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ, 0,
                    "k={k} n={n} m={m} {product:?}: outputs differ from the s8 product"
                );
            }
            if sums {
                for (i, &value) in old.iter().enumerate() {
                    let (exact, mag) = (case.expected[i], case.magnitude[i]);
                    if wide {
                        assert!(
                            (f64::from(value) - exact).abs() <= 1e-5 * mag + 1e-30,
                            "k={k} n={n} m={m}: out[{i}] = {value}, exact {exact}"
                        );
                    } else {
                        assert_eq!(
                            value.to_bits(),
                            (exact as f32).to_bits(),
                            "k={k} n={n} m={m}: out[{i}]"
                        );
                    }
                }
            }
            let reversed: Vec<usize> = (0..m).rev().collect();
            let back = run_on_card(
                &card,
                &map,
                &case,
                &weights,
                &reversed,
                Product::Tiled(8, 8),
            );
            for (position, &token) in reversed.iter().enumerate() {
                assert_eq!(
                    &back[position * n..(position + 1) * n],
                    &old[token * n..(token + 1) * n],
                    "k={k} n={n} m={m}: token {token} changed in a reversed batch"
                );
            }
            for token in [0, m / 2, m - 1] {
                let alone =
                    run_on_card(&card, &map, &case, &weights, &[token], Product::Tiled(8, 8));
                assert_eq!(
                    &alone[..],
                    &old[token * n..(token + 1) * n],
                    "k={k} n={n} m={m}: token {token} alone"
                );
            }
            eprintln!("k={k} n={n} m={m} wide={wide}: the tiled product is the s8 product's bits");
        }
    }
}

/// The contraction columns `range` of `case` (weights and every token's activations), as a rank holds them.
fn columns(case: &Case, range: std::ops::Range<usize>) -> Case {
    let (k, n) = (case.k, case.n);
    let slice = |bytes: &[u8], rows: usize, per: usize| -> Vec<u8> {
        (0..rows)
            .flat_map(|r| {
                bytes[r * k / per + range.start / per..r * k / per + range.end / per].to_vec()
            })
            .collect()
    };
    Case {
        k: range.len(),
        n,
        w_data: slice(&case.w_data, n, 2),
        w_scale: slice(&case.w_scale, n, 32),
        x_data: case
            .x_data
            .iter()
            .map(|d| d[range.start / 2..range.end / 2].to_vec())
            .collect(),
        x_scale: case
            .x_scale
            .iter()
            .map(|s| s[range.start / 32..range.end / 32].to_vec())
            .collect(),
        expected: Vec::new(),
        magnitude: Vec::new(),
    }
}

/// A group of 2 or 4 ranks, each holding its `K / ranks` columns and running the product cut into its
/// `8 / ranks` pieces, then adding the ranks' partials by the rank tree, answers the eight-piece product's bits
/// (ADR-0049 canonical depth 3), for wide (inexact) sums too.
#[test]
#[ignore = "opens card 0"]
fn a_ranks_pieces_added_by_the_rank_tree_are_one_cards_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    assert_eq!(card.info().compute_capability, (8, 6));
    let map = ModuleMap::new();
    for (k, n, m) in [
        (6144, 64, 1),
        (17_408, 32, 16),
        (6144, 48, 33),
        (5120, 16, 9),
    ] {
        let case = case(k, n, m, true, 0x51ed_270b ^ (k * 13 + m) as u64);
        let all: Vec<usize> = (0..m).collect();
        let whole = run(&card, &map, &case, &all);
        for ranks in [2usize, 4] {
            let partials: Vec<Vec<f32>> = (0..ranks)
                .map(|r| {
                    let slice = columns(&case, r * k / ranks..(r + 1) * k / ranks);
                    run_pieces(&card, &map, &slice, &all, (8 / ranks) as u32)
                })
                .collect();
            for (i, &want) in whole.iter().enumerate() {
                let parts: Vec<f32> = partials.iter().map(|p| p[i]).collect();
                assert_eq!(
                    rank_tree_sum(&parts).to_bits(),
                    want.to_bits(),
                    "k={k} n={n} m={m} ranks={ranks}: out[{i}]"
                );
            }
            eprintln!(
                "k={k} n={n} m={m} ranks={ranks}: the rank tree of the pieces is one card's bits"
            );
        }
    }
}

/// The products of a rank (tiled and paired over its `8 / ranks` pieces of `K / ranks` columns), added by the rank
/// tree over a group of 2 or 4, answer the one-card s8 product's bits for prompt passes of 33 to 256 tokens and
/// decode steps of 17 to 32 over the split contractions of the 27B (`ffn_down`, `ssm_out`, `attn_output`) and a
/// narrow width.
#[test]
#[ignore = "opens card 0"]
fn a_ranks_prompt_products_added_by_the_rank_tree_are_one_cards_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    assert_eq!(card.info().compute_capability, (8, 6));
    let map = ModuleMap::new();
    for (k, n, m) in [
        (17_408, 5120, 256),
        (6144, 5120, 200),
        (6144, 1040, 64),
        (5120, 48, 33),
        (17_408, 5120, 24),
        (6144, 5120, 32),
        (17_408, 1040, 17),
    ] {
        let case = case_with(k, n, m, true, 0x7f4a_7c15 ^ (k * 11 + n) as u64, false);
        let whole_card = on_card(&card, &case);
        let all: Vec<usize> = (0..m).collect();
        let whole = run_on_card(&card, &map, &case, &whole_card, &all, Product::S8);
        for ranks in [2usize, 4] {
            let pieces = (8 / ranks) as u32;
            let slices: Vec<Case> = (0..ranks)
                .map(|r| columns(&case, r * k / ranks..(r + 1) * k / ranks))
                .collect();
            let held: Vec<OnCard> = slices.iter().map(|c| on_card(&card, c)).collect();
            for product in [
                Product::Tiled(8, pieces),
                Product::Tiled(4, pieces),
                Product::Wide(pieces),
                Product::Paired(pieces),
            ] {
                let partials: Vec<Vec<f32>> = slices
                    .iter()
                    .zip(&held)
                    .map(|(slice, w)| run_on_card(&card, &map, slice, w, &all, product))
                    .collect();
                let differ = whole
                    .iter()
                    .enumerate()
                    .filter(|&(i, want)| {
                        let parts: Vec<f32> = partials.iter().map(|p| p[i]).collect();
                        rank_tree_sum(&parts).to_bits() != want.to_bits()
                    })
                    .count();
                assert_eq!(
                    differ, 0,
                    "k={k} n={n} m={m} ranks={ranks} {product:?}: outputs differ from one card's"
                );
            }
            eprintln!(
                "k={k} n={n} m={m} ranks={ranks}: the rank tree of the prompt products is one card's bits"
            );
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn bf16_mma_mxfp4_product_timing() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let map = ModuleMap::new();
    let time = |loaded: &tenta_backend_nvidia::driver::LoadedKernel,
                config: &tenta_backend_nvidia::kernel::LaunchConfig,
                args: &[Arg<'_>]| {
        loaded.launch(config, args, None).unwrap();
        let (start, stop) = (card.create_event().unwrap(), card.create_event().unwrap());
        start.record(None).unwrap();
        for _ in 0..50 {
            loaded.launch(config, args, None).unwrap();
        }
        stop.record(None).unwrap();
        stop.synchronize().unwrap();
        f64::from(stop.elapsed_ms_since(&start).unwrap()) / 50.0
    };
    for (k, n, batches) in [
        (
            5120usize,
            17408usize,
            &[1usize, 8, 16, 32, 33, 64, 100, 128, 200, 256][..],
        ),
        (17_408, 5120, &[64, 128, 256][..]),
        (5120, 1024, &[33, 64, 128, 256][..]),
        (5120, 48, &[33, 64, 128, 256][..]),
    ] {
        let weights = card.alloc(n * k / 2).unwrap();
        weights.fill(0x35).unwrap();
        let w_scale = card.alloc(n * k / 32).unwrap();
        w_scale.fill(127).unwrap();
        for &m in batches {
            let x = card.alloc(m * k).unwrap();
            x.fill(0x3f).unwrap();
            let xs = card.alloc(m * k / 8).unwrap();
            xs.fill(0x3f).unwrap();
            let out = card.alloc(m * n * 4).unwrap();
            let args = [
                Arg::Ptr(&weights),
                Arg::Ptr(&w_scale),
                Arg::Ptr(&x),
                Arg::Ptr(&xs),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
            ];
            let tops = |ms: f64| 2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12;
            let mut kernels = vec![(
                "s8".to_string(),
                mxfp4_w4a4_gemm_s8(Target::Sm86, token_groups(m as u32)).expect("builds"),
                launch_config(k as u32, n as u32, m as u32).unwrap(),
            )];
            if m > 32 {
                kernels.push((
                    "s8 paired".to_string(),
                    mxfp4_w4a4_gemm_s8_paired(Target::Sm86, token_groups(m as u32), 8)
                        .expect("builds"),
                    launch_config(k as u32, n as u32, m as u32).unwrap(),
                ));
                for rt in [4usize, 8] {
                    kernels.push((
                        format!("tiled rows={}", 16 * rt),
                        mxfp4_w4a4_gemm_s8_tiled(Target::Sm86, rt, 8, TILED_S8_TOKENS)
                            .expect("builds"),
                        tiled_launch_config(
                            k as u32,
                            n as u32,
                            m as u32,
                            rt as u32,
                            8,
                            TILED_S8_TOKENS,
                        )
                        .unwrap(),
                    ));
                }
            }
            for (label, kernel, config) in kernels {
                let loaded = map
                    .load(&card, &kernel.descriptor, &kernel.image)
                    .expect("loads");
                let ms = time(&loaded, &config, &args);
                let a = loaded.attributes();
                eprintln!(
                    "k={k} n={n} m={m} {label}: {:.1} us, {:.1} TOPS ({} registers, {} B shared)",
                    ms * 1e3,
                    tops(ms),
                    a.registers,
                    a.static_shared_bytes
                );
            }
        }
    }
}

/// **Out-of-range scale bytes and empty blocks** (real checkpoints keep E8M0 bytes inside 104..=128 and the host
/// refuses others, but the kernels must still behave the same on any byte): weights and activations get scale
/// bytes 0, 1, 2, 126, 127, 128, 253, 254 and 255 spread over their blocks and some all-zero code blocks, and
/// every new product (tiled with 4 and 8 row tiles, paired) must give the s8 product's bits, with a NaN a NaN. A
/// row or a token whose scale byte is 255 (NaN) answers NaN in every output it takes part in; no other output
/// of a clean row and clean token is NaN unless the s8 product's is.
#[test]
#[ignore = "opens card 1"]
fn out_of_range_scale_bytes_are_the_s8_products_bits_and_a_nan_scale_poisons_only_its_own_row_or_token()
 {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(1).expect("open");
    let map = ModuleMap::new();
    let (k, n, m) = (2048usize, 96usize, 70usize);
    let blocks = k / 32;
    let mut case = case_with(k, n, m, true, 0x51ed_2705_9a0b_c3e1, false);
    let pattern = [0u8, 1, 2, 126, 127, 128, 253, 254];
    let nan_row = 5usize;
    let nan_token = 11usize;
    for row in 0..n {
        for b in 0..blocks {
            case.w_scale[row * blocks + b] = pattern[(row * 7 + b * 3) % pattern.len()];
            if (row + b) % 5 == 0 {
                case.w_data[(row * blocks + b) * 16..(row * blocks + b) * 16 + 16].fill(0);
            }
        }
    }
    case.w_scale[nan_row * blocks + 17] = 255;
    for token in 0..m {
        for b in 0..blocks {
            case.x_scale[token][b] = pattern[(token * 5 + b * 11) % pattern.len()];
            if (token + b) % 7 == 0 {
                case.x_data[token][b * 16..b * 16 + 16].fill(0);
            }
        }
    }
    case.x_scale[nan_token][3] = 255;
    let weights = on_card(&card, &case);
    let all: Vec<usize> = (0..m).collect();
    let old = run_on_card(&card, &map, &case, &weights, &all, Product::S8);
    for product in [
        Product::Tiled(4, 8),
        Product::Tiled(8, 8),
        Product::Paired(8),
    ] {
        let new = run_on_card(&card, &map, &case, &weights, &all, product);
        for (i, (a, b)) in new.iter().zip(&old).enumerate() {
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{product:?}: out[{i}] (token {}, row {}) = {a} against the s8 product's {b}",
                i / n,
                i % n
            );
        }
    }
    for token in 0..m {
        for row in 0..n {
            if row == nan_row || token == nan_token {
                assert!(
                    old[token * n + row].is_nan(),
                    "token {token} row {row} must be NaN"
                );
            }
        }
    }
    eprintln!("out-of-range scale bytes: the new products are the s8 product's bits");
}

/// **The output projections whole or as a rank's pieces** (tp-gap-study B2/B4, card `TENTA_NVIDIA_TIMING_CARD`, else
/// 0): the time of each product the group splits by its contraction, as one card runs it (eight pieces of the whole
/// `K`) and as a rank of a pair and of four runs it (its `K / ranks` columns, `8 / ranks` pieces), at decode and
/// prompt row counts. Every launch reads the next of enough weight copies that no two consecutive ones find the
/// matrix in L2, as in a step (other layers' weights run between two launches of one projection). The activation
/// decode of the same `K` beside it.
#[test]
#[ignore = "opens a card"]
fn split_contraction_products_whole_and_by_rank_timing() {
    let ordinal = std::env::var("TENTA_NVIDIA_TIMING_CARD")
        .ok()
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(ordinal).expect("open");
    let map = ModuleMap::new();
    let time = |launch: &dyn Fn(usize)| {
        launch(0);
        card.synchronize().unwrap();
        let (start, stop) = (card.create_event().unwrap(), card.create_event().unwrap());
        start.record(None).unwrap();
        for i in 0..64 {
            launch(i);
        }
        stop.record(None).unwrap();
        stop.synchronize().unwrap();
        f64::from(stop.elapsed_ms_since(&start).unwrap()) / 64.0 * 1e3
    };
    for (name, k_whole, n) in [
        ("ssm_out/attn_output", 6144usize, 5120usize),
        ("ffn_down", 17_408, 5120),
    ] {
        for &m in &[1usize, 2, 4, 8, 16, 24, 32, 64, 128, 256] {
            let mut line = format!("{name} n={n} m={m}:");
            for ranks in [1usize, 2, 4] {
                let k = k_whole / ranks;
                let pieces = (8 / ranks) as u32;
                // at least 48 MiB of weights in rotation
                let bytes = n * k / 2 + n * k / 32;
                let copies = (48usize << 20).div_ceil(bytes).max(2);
                let weights: Vec<_> = (0..copies)
                    .map(|_| {
                        let w = card.alloc(n * k / 2).unwrap();
                        w.fill(0x35).unwrap();
                        let s = card.alloc(n * k / 32).unwrap();
                        s.fill(127).unwrap();
                        (w, s)
                    })
                    .collect();
                let x = card.alloc(m * k).unwrap();
                x.fill(0x3f).unwrap();
                let xs = card.alloc(m * k / 8).unwrap();
                xs.fill(0x3f).unwrap();
                let qd = card.alloc(m * k / 2).unwrap();
                qd.fill(0x35).unwrap();
                let qs = card.alloc(m * k / 32).unwrap();
                qs.fill(127).unwrap();
                let out = card.alloc(m * n * 4).unwrap();
                let (kernel, config) = if m > 32 {
                    if tenta_backend_nvidia::emitter::kernels::mxfp4_gemm_s8::prompt_product_is_tiled(n as u32, m as u32) {
                        (
                            mxfp4_w4a4_gemm_s8_tiled(Target::Sm86, 8, pieces as usize, TILED_S8_TOKENS).unwrap(),
                            tiled_launch_config(k as u32, n as u32, m as u32, 8, pieces, TILED_S8_TOKENS).unwrap(),
                        )
                    } else {
                        (
                            mxfp4_w4a4_gemm_s8_paired(Target::Sm86, token_groups(m as u32), pieces as usize)
                                .unwrap(),
                            launch_config_pieces(k as u32, n as u32, m as u32, pieces).unwrap(),
                        )
                    }
                } else {
                    (
                        mxfp4_w4a4_gemm_s8_pieces(
                            Target::Sm86,
                            token_groups(m as u32),
                            pieces as usize,
                        )
                        .unwrap(),
                        launch_config_pieces(k as u32, n as u32, m as u32, pieces).unwrap(),
                    )
                };
                let loaded = map
                    .load(&card, &kernel.descriptor, &kernel.image)
                    .expect("loads");
                let product = time(&|i| {
                    let (w, s) = &weights[i % copies];
                    loaded
                        .launch(
                            &config,
                            &[
                                Arg::Ptr(w),
                                Arg::Ptr(s),
                                Arg::Ptr(&x),
                                Arg::Ptr(&xs),
                                Arg::Ptr(&out),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m as u32),
                            ],
                            None,
                        )
                        .unwrap();
                });
                let decoder = if m > 32 {
                    mxfp4_decode_activations_paired(Target::Sm86).unwrap()
                } else {
                    mxfp4_decode_activations(Target::Sm86).unwrap()
                };
                let decode = map
                    .load(&card, &decoder.descriptor, &decoder.image)
                    .unwrap();
                let dc = decode_launch_config_pieces(k as u32, m as u32, 1).unwrap();
                let decoding = time(&|_| {
                    decode
                        .launch(
                            &dc,
                            &[
                                Arg::Ptr(&qd),
                                Arg::Ptr(&qs),
                                Arg::Ptr(&x),
                                Arg::Ptr(&xs),
                                Arg::U32(k as u32),
                                Arg::U32(m as u32),
                            ],
                            None,
                        )
                        .unwrap();
                });
                line.push_str(&format!(
                    " ranks={ranks} (k={k}) product {product:.1} us ({:.0} GB/s) decode {decoding:.1} us;",
                    bytes as f64 / product / 1e3
                ));
            }
            eprintln!("{line}");
        }
    }
}

/// **Decode products by row count** (TF-P02-104 B6, card `TENTA_NVIDIA_TIMING_CARD`, else 0): every candidate kernel
/// for the 27B's products at 1..64 rows, whole and as a rank of a pair and of four (row-split products hold `N /
/// ranks` rows and eight pieces, contraction-split ones `K / ranks` columns and `8 / ranks` pieces), each launch on
/// the next of enough weight copies that none finds its matrix in L2.
#[test]
#[ignore = "opens a card"]
fn decode_product_candidates_timing() {
    use tenta_backend_nvidia::kernel::LaunchConfig;
    let ordinal = std::env::var("TENTA_NVIDIA_TIMING_CARD")
        .ok()
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let rows: Vec<usize> = std::env::var("TENTA_NVIDIA_TIMING_ROWS")
        .ok()
        .map(|s| s.split(',').map(|r| r.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![1, 8, 16, 17, 24, 32, 33, 48, 64]);
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(ordinal).expect("open");
    let map = ModuleMap::new();
    let time = |launch: &dyn Fn(usize)| {
        launch(0);
        card.synchronize().unwrap();
        let (start, stop) = (card.create_event().unwrap(), card.create_event().unwrap());
        start.record(None).unwrap();
        for i in 0..64 {
            launch(i);
        }
        stop.record(None).unwrap();
        stop.synchronize().unwrap();
        f64::from(stop.elapsed_ms_since(&start).unwrap()) / 64.0 * 1e3
    };
    // (name, K, N, split by the contraction)
    for (name, k_whole, n_whole, by_k) in [
        ("ffn_gate/up", 5120usize, 17_408usize, false),
        ("ffn_down", 17_408, 5120, true),
        ("attn_qkv", 5120, 10_240, false),
        ("attn_q", 5120, 12_288, false),
        ("attn_gate", 5120, 6144, false),
        ("ssm_out", 6144, 5120, true),
    ] {
        for ranks in [1usize, 2, 4] {
            let (k, n, pieces) = if by_k {
                (k_whole / ranks, n_whole, 8 / ranks)
            } else {
                (k_whole, n_whole / ranks, 8)
            };
            let bytes = n * k / 2 + n * k / 32;
            let copies = (48usize << 20).div_ceil(bytes).max(2);
            let weights: Vec<_> = (0..copies)
                .map(|_| {
                    let w = card.alloc(n * k / 2).unwrap();
                    w.fill(0x35).unwrap();
                    let s = card.alloc(n * k / 32).unwrap();
                    s.fill(127).unwrap();
                    (w, s)
                })
                .collect();
            for &m in &rows {
                let x = card.alloc(m * k).unwrap();
                x.fill(0x3f).unwrap();
                let xs = card.alloc(m * k / 8).unwrap();
                xs.fill(0x3f).unwrap();
                let out = card.alloc(m * n * 4).unwrap();
                let mut kernels = Vec::new();
                let base =
                    launch_config_pieces(k as u32, n as u32, m as u32, pieces as u32).unwrap();
                for groups in 1..=4usize {
                    let tiles = (m as u32).div_ceil(8 * groups as u32);
                    let config = LaunchConfig {
                        grid: [n as u32 / 16, tiles, 1],
                        ..base
                    };
                    if let Ok(kernel) = mxfp4_w4a4_gemm_s8_pieces(Target::Sm86, groups, pieces) {
                        kernels.push((format!("g{groups}"), kernel, config));
                    }
                    if let Ok(kernel) = mxfp4_w4a4_gemm_s8_paired(Target::Sm86, groups, pieces) {
                        kernels.push((format!("g{groups}p"), kernel, config));
                    }
                }
                for rt in [2usize, 4, 8] {
                    kernels.push((
                        format!("tiled{rt}"),
                        mxfp4_w4a4_gemm_s8_tiled(Target::Sm86, rt, pieces, TILED_S8_TOKENS)
                            .unwrap(),
                        tiled_launch_config(
                            k as u32,
                            n as u32,
                            m as u32,
                            rt as u32,
                            pieces as u32,
                            TILED_S8_TOKENS,
                        )
                        .unwrap(),
                    ));
                }
                let mut line = format!("{name} ranks={ranks} k={k} n={n} m={m}:");
                for (label, kernel, config) in kernels {
                    let Ok(loaded) = map.load(&card, &kernel.descriptor, &kernel.image) else {
                        line.push_str(&format!(" {label} refused;"));
                        continue;
                    };
                    let us = time(&|i| {
                        let (w, s) = &weights[i % copies];
                        loaded
                            .launch(
                                &config,
                                &[
                                    Arg::Ptr(w),
                                    Arg::Ptr(s),
                                    Arg::Ptr(&x),
                                    Arg::Ptr(&xs),
                                    Arg::Ptr(&out),
                                    Arg::U32(k as u32),
                                    Arg::U32(n as u32),
                                    Arg::U32(m as u32),
                                ],
                                None,
                            )
                            .unwrap();
                    });
                    line.push_str(&format!(
                        " {label} {us:.1} ({}r);",
                        loaded.attributes().registers
                    ));
                }
                eprintln!("{line}");
            }
        }
    }
}
