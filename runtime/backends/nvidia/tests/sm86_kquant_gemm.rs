// =============================================================================
// File: sm86_kquant_gemm.rs
// Description: The K-quant kernels of the dense engine (`emitter::kernels::kquant_gemm`) on a real sm_86 card
//              against a straight f32 CPU restatement of their numerics: the activation quantiser bit for bit,
//              the Q4_K, Q5_K and Q6_K products bit for bit on random and extreme weights and activations over
//              every tiling (decode token groups, the prompt tiling), row-invariant (a token alone, in a batch and
//              in reversed order), the split products (q|k|v) against each matrix's own, the Q4_K and Q5_K
//              gathers against the repository's registered decode (`tenta_quant`), the same on the Bielik 7B and
//              Qwen3-Reranker-0.6B Q5_K_M files when they are present, and timings. Ignored by default (a GPU
//              process on card 0); run by name with `--ignored`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{
    chain_launch_config, gather_launch_config, kquant_quantize_activations, product_launch_config,
    product_tiling, q4k_embedding_gather, q4k_gemm, q4k_gemm_chain, q4k_gemm_split,
    q5k_embedding_gather, q5k_gemm, q5k_gemm_chain, q5k_gemm_split, q6k_embedding_gather, q6k_gemm,
    q6k_gemm_chain, q6k_gemm_split, quantize_launch_config, repack_q4k, repack_q5k, repack_q6k,
};
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, fp16_to_f32, standard_alias,
};

/// The Bielik 7B Q4_K_M file (`TENTA_BIELIK`) and the Qwen3-Reranker 0.6B Q5_K_M one (`TENTA_ENCODER_CAUSAL`, else the catalogue's).
fn bielik() -> String {
    std::env::var("TENTA_BIELIK")
        .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned())
}

fn reranker() -> String {
    std::env::var("TENTA_ENCODER_CAUSAL").unwrap_or_else(|_| {
        tenta_test_models::cached("qwen3-reranker-0.6b-q5km/Qwen3-Reranker-0.6B-q5_k_m.gguf")
            .to_owned()
    })
}

/// The K-quant format of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kq {
    Q4,
    Q5,
    Q6,
}

impl Kq {
    /// Bytes of a ggml block of 256 elements.
    const fn raw(self) -> usize {
        match self {
            Kq::Q4 => 144,
            Kq::Q5 => 176,
            Kq::Q6 => 210,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Kq::Q4 => "q4k",
            Kq::Q5 => "q5k",
            Kq::Q6 => "q6k",
        }
    }

    fn repack(self, raw: &[u8], n: usize, k: usize) -> Vec<u8> {
        match self {
            Kq::Q4 => repack_q4k(raw, n, k),
            Kq::Q5 => repack_q5k(raw, n, k),
            Kq::Q6 => repack_q6k(raw, n, k),
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// A finite half: mostly moderate magnitudes, sometimes an extreme (largest, smallest subnormal, zero).
    fn half(&mut self) -> u16 {
        let sign = if self.next().is_multiple_of(3) {
            0x8000
        } else {
            0
        };
        match self.next() % 16 {
            0 => sign | 0x7bff,
            1 => sign | 0x0001,
            2 => sign | (self.next() % 1024) as u16,
            3 => sign,
            _ => sign | ((8 + self.next() % 9) as u16) << 10 | (self.next() % 1024) as u16,
        }
    }
}

// ---- the CPU restatement of the numerics -------------------------------------------------------------------

/// One token's quantised activations: codes, per-block scales and sums.
struct Quantised {
    q: Vec<i8>,
    da: Vec<f32>,
    asum: Vec<i32>,
}

fn quantise(x: &[f32]) -> Quantised {
    let mut out = Quantised {
        q: vec![0; x.len()],
        da: Vec::new(),
        asum: Vec::new(),
    };
    for (b, block) in x.chunks(32).enumerate() {
        // a NaN element makes the block's maximum NaN (`max.NaN`), so the block's scale is NaN
        let amax = block.iter().fold(0f32, |a, v| {
            if a.is_nan() || v.is_nan() {
                f32::NAN
            } else {
                a.max(v.abs())
            }
        });
        let mut sum = 0;
        let da = if amax == 0.0 {
            0.0
        } else {
            let da = amax / 127.0;
            for (e, &v) in block.iter().enumerate() {
                // a NaN quotient (0 / 0) casts to zero, an infinite one saturates
                let q = (v / da).round_ties_even().clamp(-127.0, 127.0) as i32;
                out.q[32 * b + e] = q as i8;
                sum += q;
            }
            da
        };
        out.da.push(da);
        out.asum.push(sum);
    }
    out
}

/// The scale and minimum of sub-block `j` of a Q4_K block's 12 scale bytes (ggml `get_scale_min_k4`).
fn scale_min(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

/// The 256 codes (0..15) of a Q4_K block in element order.
fn q4k_codes(block: &[u8]) -> Vec<i32> {
    (0..256)
        .map(|e| {
            let (c, within) = (e / 64, e % 64);
            let byte = block[16 + 32 * c + within % 32];
            i32::from(if within < 32 { byte & 15 } else { byte >> 4 })
        })
        .collect()
}

/// The 256 values `q - 32` of a Q6_K block in element order (ggml `dequantize_row_q6_K`).
fn q6k_values(block: &[u8]) -> Vec<i32> {
    let mut v = vec![0; 256];
    for half in 0..2 {
        let (ql, qh) = (&block[64 * half..], &block[128 + 32 * half..]);
        for l in 0..32 {
            let y = 128 * half + l;
            v[y] = i32::from((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32;
            v[y + 32] = i32::from((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
            v[y + 64] = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            v[y + 96] = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        }
    }
    v
}

/// The 256 codes (0..31) of a Q5_K block in element order (ggml `dequantize_row_q5_K`: sub-block `j` of chunk
/// `j / 2` the low or high nibbles of `qs[32 (j / 2) ..]`, its high bit bit `j` of `qh[l]`).
fn q5k_codes(block: &[u8]) -> Vec<i32> {
    let (qh, qs) = (&block[16..48], &block[48..176]);
    (0..256)
        .map(|e| {
            let (j, l) = (e / 32, e % 32);
            let byte = qs[32 * (j / 2) + l];
            let nib = if j % 2 == 0 { byte & 15 } else { byte >> 4 };
            i32::from(nib | (((qh[l] >> j) & 1) << 4))
        })
        .collect()
}

/// The product of one weight row (ggml blocks) and one quantised token, exactly as the module defines it.
fn reference(kq: Kq, row: &[u8], x: &Quantised) -> f32 {
    let mut acc = 0f32;
    for (b, block) in row.chunks(kq.raw()).enumerate() {
        if kq == Kq::Q6 {
            let values = q6k_values(block);
            let d = fp16_to_f32(u16::from_le_bytes([block[208], block[209]]));
            for k in 0..16 {
                let s: i32 = (0..16)
                    .map(|e| values[16 * k + e] * i32::from(x.q[256 * b + 16 * k + e]))
                    .sum();
                let da = x.da[8 * b + k / 2];
                acc = da.mul_add((d * f32::from(block[192 + k] as i8)) * s as f32, acc);
            }
        } else {
            let codes = if kq == Kq::Q5 {
                q5k_codes(block)
            } else {
                q4k_codes(block)
            };
            let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            for j in 0..8 {
                let s: i32 = (0..32)
                    .map(|e| codes[32 * j + e] * i32::from(x.q[256 * b + 32 * j + e]))
                    .sum();
                let (sc, m) = scale_min(&block[4..16], j);
                let (da, a) = (x.da[8 * b + j], x.asum[8 * b + j]);
                let t = (d * f32::from(sc)) * s as f32;
                let t = (-(dmin * f32::from(m))).mul_add(a as f32, t);
                acc = da.mul_add(t, acc);
            }
        }
    }
    acc
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

// ---- data --------------------------------------------------------------------------------------------------

/// `n` random ggml rows of `k` elements: every scale byte value, finite halves with extremes.
fn random_weights(kq: Kq, n: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let raw = kq.raw();
    let mut out = Vec::with_capacity(n * k / 256 * raw);
    for _ in 0..n * k / 256 {
        let mut block = vec![0u8; raw];
        for byte in &mut block {
            *byte = rng.byte();
        }
        if kq == Kq::Q6 {
            block[208..210].copy_from_slice(&rng.half().to_le_bytes());
        } else {
            block[0..2].copy_from_slice(&rng.half().to_le_bytes());
            block[2..4].copy_from_slice(&rng.half().to_le_bytes());
        }
        out.extend_from_slice(&block);
    }
    out
}

/// `m` activation rows of `k`: ordinary values with whole blocks of zeros, of subnormals (some so small that
/// `amax / 127` underflows to zero) and signed zeros in every token; tokens `7i + 3` also carry blocks with one
/// value of `3e30` and tokens `7i + 5` one block holding `-f32::MAX` (their outputs may overflow, so they are kept
/// apart from the others, whose outputs must be ordinary numbers).
fn random_activations(m: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let mut x = Vec::with_capacity(m * k);
    for token in 0..m {
        let max_block = (rng.next() as usize) % (k / 32);
        for b in 0..k / 32 {
            let kind = match (token % 7, rng.next() % 12) {
                (5, _) if b == max_block => 4,
                (3, 3) => 3,
                (_, 3 | 4) => 6,
                (_, kind) => kind,
            };
            for e in 0..32 {
                let u = (rng.unit() + rng.unit() + rng.unit() - 1.5) * 2.0;
                x.push(match kind {
                    0 => 0.0,
                    1 => u * 1e-40,
                    2 => {
                        f32::from_bits((rng.next() % 64) as u32)
                            * if e % 2 == 0 { 1.0 } else { -1.0 }
                    }
                    3 if e == 7 => 3.0e30,
                    4 if e == 3 => -f32::MAX,
                    5 if e % 5 == 0 => -0.0,
                    _ => {
                        u * if rng.next().is_multiple_of(97) {
                            40.0
                        } else {
                            1.0
                        }
                    }
                });
            }
        }
    }
    x
}

// ---- the card ------------------------------------------------------------------------------------------------

fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(bytes.len().max(16)).unwrap();
    buffer.write(bytes).unwrap();
    buffer
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_words(buffer: &DeviceBuffer, count: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(&mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

struct Quantiser {
    xq: DeviceBuffer,
    xd: DeviceBuffer,
    xa: DeviceBuffer,
}

fn quantise_on_card(card: &Arc<Card>, map: &ModuleMap, x: &[f32], k: usize) -> Quantiser {
    let m = x.len() / k;
    let kernel = kquant_quantize_activations(target()).unwrap();
    let loaded = map.load(card, &kernel.descriptor, &kernel.image).unwrap();
    let xb = upload(card, &f32_bytes(x));
    let out = Quantiser {
        xq: card.alloc(m * k).unwrap(),
        xd: card.alloc(m * k / 8).unwrap(),
        xa: card.alloc(m * k / 8).unwrap(),
    };
    loaded
        .launch(
            &quantize_launch_config(k as u32, m as u32).unwrap(),
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&out.xq),
                Arg::Ptr(&out.xd),
                Arg::Ptr(&out.xa),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .unwrap();
    out
}

fn product_kernel(
    map: &ModuleMap,
    card: &Arc<Card>,
    kq: Kq,
    rt: u32,
    g: usize,
) -> Arc<LoadedKernel> {
    try_product_kernel(map, card, kq, rt, g).unwrap_or_else(|e| panic!("kernel loads: {e}"))
}

fn try_product_kernel(
    map: &ModuleMap,
    card: &Arc<Card>,
    kq: Kq,
    rt: u32,
    g: usize,
) -> Result<Arc<LoadedKernel>, String> {
    let kernel = match kq {
        Kq::Q4 => q4k_gemm(target(), rt, g),
        Kq::Q5 => q5k_gemm(target(), rt, g),
        Kq::Q6 => q6k_gemm(target(), rt, g),
    }
    .unwrap();
    map.load(card, &kernel.descriptor, &kernel.image)
        .map_err(|e| format!("{}: {e}", kernel.descriptor.name))
}

/// The product of the repacked weights `w` and activations `x` (`[m][k]`) under tiling `(rt, g)`: `out[token][row]`.
#[allow(clippy::too_many_arguments)]
fn product_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    kq: Kq,
    w: &DeviceBuffer,
    x: &[f32],
    k: usize,
    n: usize,
    tiling: (u32, usize),
) -> Vec<f32> {
    let m = x.len() / k;
    let loaded = product_kernel(map, card, kq, tiling.0, tiling.1);
    let mut config =
        product_launch_config(k as u32, n as u32, m as u32, tiling.0, tiling.1).unwrap();
    // a ring past 48 KiB (Q6_K at eight row tiles and eight token groups) is dynamic shared memory
    config.dynamic_shared_bytes = loaded.descriptor().bounds.max_dynamic_shared_bytes;
    launch_product(card, map, &loaded, &config, w, x, k, n)
}

fn chain_kernel(map: &ModuleMap, card: &Arc<Card>, kq: Kq, warps: u32) -> Arc<LoadedKernel> {
    let kernel = match kq {
        Kq::Q4 => q4k_gemm_chain(target(), warps),
        Kq::Q5 => q5k_gemm_chain(target(), warps),
        Kq::Q6 => q6k_gemm_chain(target(), warps),
    }
    .unwrap();
    map.load(card, &kernel.descriptor, &kernel.image)
        .unwrap_or_else(|e| panic!("{}: {e}", kernel.descriptor.name))
}

/// The product of `w` and `x` (`[m][k]`, `m <= 8`) by the chained kernel of `warps` warps.
#[allow(clippy::too_many_arguments)]
fn chain_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    kq: Kq,
    w: &DeviceBuffer,
    x: &[f32],
    k: usize,
    n: usize,
    warps: u32,
) -> Vec<f32> {
    let m = x.len() / k;
    let loaded = chain_kernel(map, card, kq, warps);
    let config = chain_launch_config(k as u32, n as u32, m as u32, warps).unwrap();
    launch_product(card, map, &loaded, &config, w, x, k, n)
}

/// Quantises `x` on the card and launches a product kernel over it: `out[token][row]`.
#[allow(clippy::too_many_arguments)]
fn launch_product(
    card: &Arc<Card>,
    map: &ModuleMap,
    loaded: &LoadedKernel,
    config: &LaunchConfig,
    w: &DeviceBuffer,
    x: &[f32],
    k: usize,
    n: usize,
) -> Vec<f32> {
    let m = x.len() / k;
    let quantised = quantise_on_card(card, map, x, k);
    let out = card.alloc(m * n * 4).unwrap();
    out.fill(0xff).unwrap();
    loaded
        .launch(
            config,
            &[
                Arg::Ptr(w),
                Arg::Ptr(&quantised.xq),
                Arg::Ptr(&quantised.xd),
                Arg::Ptr(&quantised.xa),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    read_words(&out, m * n)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

static TARGET: std::sync::OnceLock<Target> = std::sync::OnceLock::new();

/// The target of the card the test opened (the products are the same definition on both).
fn target() -> Target {
    *TARGET.get().unwrap_or(&Target::Sm86)
}

fn open_card() -> (Arc<Card>, ModuleMap) {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open card 0");
    let chosen = match card.info().compute_capability {
        (8, 6) | (8, 9) => Target::Sm86,
        (12, 1) => Target::Sm121a,
        other => panic!("no K-quant target for compute capability {other:?}"),
    };
    TARGET.set(chosen).ok();
    (card, ModuleMap::new())
}

/// The quantiser writes the codes in the fragment order, `da` and `asum` of the definition, bit for bit, for
/// ordinary, zero, subnormal (and underflowing), huge and signed-zero blocks.
#[test]
#[ignore = "opens card 0"]
fn the_activation_quantiser_is_the_definitions_bits() {
    let (card, map) = open_card();
    for (m, k) in [(1usize, 256usize), (7, 4096), (33, 11264), (100, 256)] {
        let mut rng = Rng(0x1234_5678 ^ (m * 31 + k) as u64);
        let mut x = random_activations(m, k, &mut rng);
        // one NaN element in a block of the first token and of the last: the whole block takes a NaN scale
        x[5] = f32::NAN;
        x[(m - 1) * k + k / 2 + 7] = f32::NAN;
        let got = quantise_on_card(&card, &map, &x, k);
        card.synchronize().unwrap();
        let mut q = vec![0u8; m * k];
        got.xq.read(&mut q).unwrap();
        let (da, asum) = (
            read_words(&got.xd, m * k / 32),
            read_words(&got.xa, m * k / 32),
        );
        for token in 0..m {
            let want = quantise(&x[token * k..(token + 1) * k]);
            for b in 0..k / 32 {
                let i = token * k / 32 + b;
                let got_da = f32::from_bits(da[i]);
                assert!(
                    da[i] == want.da[b].to_bits() || (got_da.is_nan() && want.da[b].is_nan()),
                    "m={m} k={k} token {token} block {b}: da {got_da} against {}",
                    want.da[b]
                );
                assert_eq!(
                    asum[i] as i32, want.asum[b],
                    "m={m} k={k} token {token} block {b}: asum"
                );
                for e in 0..32 {
                    // element e of block b: pair b / 2, lane (e % 16) / 4, half e / 16, block b % 2
                    let at = token * k
                        + 64 * (b / 2)
                        + 16 * ((e % 16) / 4)
                        + 8 * (b % 2)
                        + 4 * (e / 16)
                        + e % 4;
                    assert_eq!(
                        q[at] as i8,
                        want.q[32 * b + e],
                        "m={m} k={k} token {token} block {b} element {e}"
                    );
                }
            }
        }
        eprintln!("quantiser m={m} k={k}: bit-exact");
    }
}

/// Runs every tiling a shape is served by and compares each output with the CPU definition (all rows, or every
/// `stride`-th row and the last for the large widths); every tiling must give the same bits; a token alone and the
/// batch reversed give each token's bits.
fn check_product(
    card: &Arc<Card>,
    map: &ModuleMap,
    kq: Kq,
    k: usize,
    n: usize,
    ms: &[usize],
    seed: u64,
) {
    let mut rng = Rng(seed);
    let raw = random_weights(kq, n, k, &mut rng);
    let w = upload(card, &kq.repack(&raw, n, k));
    let row_bytes = k / 256 * kq.raw();
    let largest = *ms.iter().max().unwrap();
    let x = random_activations(largest, k, &mut rng);
    let stride = if n * k > 4096 * 4096 { 61 } else { 1 };
    let rows: Vec<usize> = (0..n).step_by(stride).chain([n - 1]).collect();
    for &m in ms {
        let xs = &x[..m * k];
        let base = product_on_card(
            card,
            map,
            kq,
            &w,
            xs,
            k,
            n,
            product_tiling(target(), m as u32),
        );
        // the extremes must not swamp the comparison: the outputs of the ordinary tokens are ordinary numbers
        let (mut plain, mut ordinary) = (0, 0);
        for token in (0..m).filter(|t| t % 7 != 3 && t % 7 != 5) {
            plain += n;
            ordinary += base[token * n..(token + 1) * n]
                .iter()
                .filter(|v| v.is_finite() && **v != 0.0)
                .count();
        }
        assert!(
            ordinary * 10 >= plain * 9,
            "{kq:?} k={k} n={n} m={m}: {ordinary} of {plain} ordinary outputs finite and nonzero"
        );
        for token in 0..m {
            let quantised = quantise(&xs[token * k..(token + 1) * k]);
            for &row in &rows {
                let want = reference(kq, &raw[row * row_bytes..(row + 1) * row_bytes], &quantised);
                let got = base[token * n + row];
                assert!(
                    same(got, want),
                    "{kq:?} k={k} n={n} m={m}: token {token} row {row}: {got} ({:08x}) against {want} ({:08x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
        // every other tiling a launch may take answers the same bits
        let mut others: Vec<(u32, usize)> = if m > 32 {
            vec![(2, 4), (4, 8), (1, 1), (8, 2)]
        } else {
            vec![(1, 1), (2, 4), (8, 1), (4, 2), (4, 4)]
        };
        if m > 32 {
            others.push((8, 8));
        }
        for tiling in others {
            if try_product_kernel(map, card, kq, tiling.0, tiling.1).is_err() {
                eprintln!(
                    "tiling {tiling:?} is not loadable on this card (register pressure): skipped"
                );
                continue;
            }
            let other = product_on_card(card, map, kq, &w, xs, k, n, tiling);
            let differ = other
                .iter()
                .zip(&base)
                .filter(|(a, b)| !same(**a, **b))
                .count();
            assert_eq!(
                differ, 0,
                "{kq:?} k={k} n={n} m={m}: tiling {tiling:?} differs"
            );
        }
        // the chained kernels of a decode step answer the same bits (a block for every eight tokens)
        if m <= 32 {
            for warps in [2, 4] {
                let other = chain_on_card(card, map, kq, &w, xs, k, n, warps);
                let differ = other
                    .iter()
                    .zip(&base)
                    .filter(|(a, b)| !same(**a, **b))
                    .count();
                assert_eq!(
                    differ, 0,
                    "{kq:?} k={k} n={n} m={m}: chain of {warps} warps differs"
                );
            }
        }
        // row invariance: reversed, and three tokens alone
        let reversed: Vec<f32> = (0..m)
            .rev()
            .flat_map(|t| xs[t * k..(t + 1) * k].to_vec())
            .collect();
        let back = product_on_card(
            card,
            map,
            kq,
            &w,
            &reversed,
            k,
            n,
            product_tiling(target(), m as u32),
        );
        for position in 0..m {
            let token = m - 1 - position;
            assert!(
                back[position * n..(position + 1) * n]
                    .iter()
                    .zip(&base[token * n..(token + 1) * n])
                    .all(|(a, b)| same(*a, *b)),
                "{kq:?} k={k} n={n} m={m}: token {token} changed reversed"
            );
        }
        for token in [0, m / 2, m - 1] {
            let alone = product_on_card(
                card,
                map,
                kq,
                &w,
                &xs[token * k..(token + 1) * k],
                k,
                n,
                product_tiling(target(), 1),
            );
            assert!(
                alone
                    .iter()
                    .zip(&base[token * n..(token + 1) * n])
                    .all(|(a, b)| same(*a, *b)),
                "{kq:?} k={k} n={n} m={m}: token {token} alone"
            );
        }
        eprintln!(
            "{kq:?} k={k} n={n} m={m}: bit-exact on {} rows ({ordinary} of {plain} outputs of ordinary tokens finite \
             and nonzero), every tiling, row-invariant",
            rows.len()
        );
    }
}

#[test]
#[ignore = "opens card 0"]
fn the_q4k_product_is_the_definitions_bits_and_row_invariant() {
    let (card, map) = open_card();
    check_product(
        &card,
        &map,
        Kq::Q4,
        256,
        16,
        &[1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 100, 128],
        11,
    );
    check_product(&card, &map, Kq::Q4, 4096, 48, &[1, 9, 33, 128], 12);
    check_product(&card, &map, Kq::Q4, 4096, 1024, &[1, 8, 17, 64], 13);
    check_product(&card, &map, Kq::Q4, 11264, 4096, &[2, 33], 14);
    check_product(&card, &map, Kq::Q4, 4096, 11264, &[1, 16, 100], 15);
}

#[test]
/// The GB10 takes four row tiles by two token groups for a step of 17 to 32 tokens and every other card four by four (the
/// choice is by the step's total row count, `product_tiling`): this is the equality that allows it. For each K-quant
/// format that has a product (Q4_K, Q5_K, Q6_K; the Q8_0 products have their own kernels and no tiling choice), a
/// 17-to-32-row step answers every row the bits of the CPU definition under both tilings, under the one-warp, the wide
/// and the chained kernels, and a row alone (a step of one row, another tiling) answers the bits it has inside the step,
/// the batch reversed too, on a mid-size shape and on the served vocabulary heads.
#[ignore = "opens card 0"]
fn the_decode_tiling_by_row_count_gives_a_row_the_same_bits_alone_and_in_a_step_of_17_to_32_rows() {
    let (card, map) = open_card();
    for (kq, seed) in [(Kq::Q4, 41), (Kq::Q5, 42), (Kq::Q6, 43)] {
        check_product(&card, &map, kq, 4096, 1024, &[17, 24, 32], seed);
        check_product(&card, &map, kq, 1024, 3072, &[17, 25, 32], seed + 10);
    }
    check_product(&card, &map, Kq::Q6, 1024, 248_320, &[17, 32], 51);
    check_product(&card, &map, Kq::Q6, 2560, 248_320, &[17, 32], 52);
    check_product(&card, &map, Kq::Q6, 4096, 32_128, &[17, 32], 53);
}

/// **The long narrow decode products a hybrid takes chained on sm_86 answer the definition's bits** (`kquant_chained`:
/// at most 160 tiles of a contraction of 4,096 or more for at most eight tokens): Qwen3.5 4B's feed-forward down products
/// (Q4_K and Q6_K, 9216 -> 2560) and its recurrent output product (Q5_K, 4096 -> 2560), and a 6144 -> 2048 product, under
/// every tiling and the chained kernels, a row alone and in its step.
#[test]
#[ignore = "opens card 0"]
fn the_long_narrow_decode_products_are_the_definitions_bits_under_every_kernel() {
    let (card, map) = open_card();
    check_product(&card, &map, Kq::Q4, 9216, 2560, &[1, 3, 8], 61);
    check_product(&card, &map, Kq::Q6, 9216, 2560, &[1, 3, 8], 62);
    check_product(&card, &map, Kq::Q5, 4096, 2560, &[1, 3, 8], 63);
    check_product(&card, &map, Kq::Q4, 6144, 2048, &[1, 8], 64);
}

#[test]
#[ignore = "opens card 0"]
fn the_q6k_product_is_the_definitions_bits_and_row_invariant() {
    let (card, map) = open_card();
    check_product(
        &card,
        &map,
        Kq::Q6,
        256,
        16,
        &[1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 100, 128],
        21,
    );
    check_product(&card, &map, Kq::Q6, 4096, 48, &[1, 9, 33, 128], 22);
    check_product(&card, &map, Kq::Q6, 4096, 1024, &[1, 8, 17, 64], 23);
    check_product(&card, &map, Kq::Q6, 11264, 4096, &[2, 33], 24);
    check_product(&card, &map, Kq::Q6, 4096, 32128, &[1, 32, 64], 25);
    // the vocabulary heads of the served Qwen 3.5 models (0.8B: 1024 wide, 4B: 2560 wide, 248,320 rows), a decode step of 17 to 32 tokens
    check_product(&card, &map, Kq::Q6, 1024, 248_320, &[17, 24, 32], 26);
    check_product(&card, &map, Kq::Q6, 2560, 248_320, &[17, 32], 27);
}

#[test]
#[ignore = "opens card 0"]
fn the_q5k_product_is_the_definitions_bits_and_row_invariant() {
    let (card, map) = open_card();
    check_product(
        &card,
        &map,
        Kq::Q5,
        256,
        16,
        &[1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 100, 128],
        31,
    );
    // three tiles (an odd number of tiles in every row block), and 65 (an odd last block)
    check_product(&card, &map, Kq::Q5, 4096, 48, &[1, 9, 33, 128], 32);
    check_product(&card, &map, Kq::Q5, 1024, 1040, &[1, 5, 8, 17, 64], 33);
    // the Qwen3-0.6B products: q, gate|up, down
    check_product(&card, &map, Kq::Q5, 1024, 2048, &[1, 8, 32, 33, 256], 34);
    check_product(&card, &map, Kq::Q5, 1024, 3072, &[3, 100], 35);
    check_product(&card, &map, Kq::Q5, 3072, 1024, &[1, 16, 129], 36);
    check_product(&card, &map, Kq::Q5, 11264, 4096, &[2, 33], 37);
    check_product(&card, &map, Kq::Q5, 4096, 11264, &[1, 16, 100], 38);
}

/// The split products (the rows of up to three matrices repacked one after another, each part into its own
/// buffer, as the dense engine's q|k|v) against each matrix's own product, bit for bit, in every tiling the engine
/// loads, three parts and two (an empty third), for decode and prompt token counts; each matrix's own product is
/// the definition's bits (`check_product`), so the parts are too.
#[test]
#[ignore = "opens card 0"]
fn the_split_products_are_each_matrixs_own_bits() {
    let (card, map) = open_card();
    let k = 4096usize;
    for kq in [Kq::Q4, Kq::Q6, Kq::Q5] {
        for parts in [[64usize, 32, 48], [96, 32, 0]] {
            let mut rng = Rng(0x5eed ^ (kq as u64 / 2) ^ parts[2] as u64);
            let raws: Vec<Vec<u8>> = parts
                .iter()
                .map(|&n| {
                    if n == 0 {
                        Vec::new()
                    } else {
                        random_weights(kq, n, k, &mut rng)
                    }
                })
                .collect();
            let repack = |raw: &[u8], n: usize| kq.repack(raw, n, k);
            let mut joined = Vec::new();
            let alone: Vec<Option<DeviceBuffer>> = raws
                .iter()
                .zip(parts)
                .map(|(raw, n)| {
                    (n > 0).then(|| {
                        let packed = repack(raw, n);
                        joined.extend_from_slice(&packed);
                        upload(&card, &packed)
                    })
                })
                .collect();
            let w = upload(&card, &joined);
            let n: usize = parts.iter().sum();
            let x = random_activations(100, k, &mut rng);
            for m in [1usize, 9, 33, 100] {
                let xs = &x[..m * k];
                let quantised = quantise_on_card(&card, &map, xs, k);
                // the dense engine's prompt tile, of Q4_K only
                let deep = matches!(kq, Kq::Q4).then_some((8, 8));
                for tiling in [(1u32, 1usize), (2, 1), (4, 2), (4, 4)]
                    .into_iter()
                    .chain(deep)
                {
                    let kernel = match kq {
                        Kq::Q4 => q4k_gemm_split(target(), tiling.0, tiling.1),
                        Kq::Q5 => q5k_gemm_split(target(), tiling.0, tiling.1),
                        Kq::Q6 => q6k_gemm_split(target(), tiling.0, tiling.1),
                    }
                    .unwrap();
                    let loaded = map.load(&card, &kernel.descriptor, &kernel.image).unwrap();
                    let outs: Vec<DeviceBuffer> = parts
                        .iter()
                        .map(|&p| {
                            let o = card.alloc((m * p * 4).max(16)).unwrap();
                            o.fill(0xff).unwrap();
                            o
                        })
                        .collect();
                    loaded
                        .launch(
                            &product_launch_config(
                                k as u32, n as u32, m as u32, tiling.0, tiling.1,
                            )
                            .unwrap(),
                            &[
                                Arg::Ptr(&w),
                                Arg::Ptr(&quantised.xq),
                                Arg::Ptr(&quantised.xd),
                                Arg::Ptr(&quantised.xa),
                                Arg::Ptr(&outs[0]),
                                Arg::Ptr(&outs[1]),
                                Arg::Ptr(&outs[2]),
                                Arg::U32(k as u32),
                                Arg::U32(n as u32),
                                Arg::U32(m as u32),
                                Arg::U32(parts[0] as u32),
                                Arg::U32(parts[1] as u32),
                            ],
                            None,
                        )
                        .unwrap();
                    card.synchronize().unwrap();
                    for (part, (&p, own)) in parts.iter().zip(&alone).enumerate() {
                        let Some(own) = own else { continue };
                        let want = product_on_card(&card, &map, kq, own, xs, k, p, tiling);
                        let got = read_words(&outs[part], m * p);
                        assert!(
                            got.iter().zip(&want).all(|(a, b)| *a == b.to_bits()),
                            "{kq:?} parts {parts:?} m={m} tiling {tiling:?}: part {part}"
                        );
                    }
                }
            }
            eprintln!("{kq:?} parts {parts:?}: every part its own product's bits");
        }
    }
}

/// The gather of `ids` from a ggml Q4_K or Q5_K table of `vocab` rows of `k`, `[ids][k]` f32 bits.
fn gather_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    kq: Kq,
    table: &[u8],
    ids: &[u32],
    k: usize,
    vocab: usize,
) -> Vec<u32> {
    let kernel = match kq {
        Kq::Q5 => q5k_embedding_gather(target()),
        Kq::Q6 => q6k_embedding_gather(target()),
        Kq::Q4 => q4k_embedding_gather(target()),
    }
    .unwrap();
    let loaded = map.load(card, &kernel.descriptor, &kernel.image).unwrap();
    let (tb, ib) = (
        upload(card, table),
        upload(
            card,
            &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
        ),
    );
    let y = card.alloc(ids.len() * k * 4).unwrap();
    loaded
        .launch(
            &gather_launch_config(ids.len() as u32, k as u32).unwrap(),
            &[
                Arg::Ptr(&tb),
                Arg::Ptr(&ib),
                Arg::Ptr(&y),
                Arg::U32(k as u32),
                Arg::U32(vocab as u32),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    read_words(&y, ids.len() * k)
}

/// The registered storage of a K-quant format (`tenta_quant`, the repository's ground truth).
fn registered_storage(kq: Kq) -> (NumericRegistry, RegisteredSemanticRef) {
    let registry = NumericRegistry::with_standard_formats().expect("registry");
    let alias = match kq {
        Kq::Q4 => "gguf-q4-k",
        Kq::Q5 => "gguf-q5-k",
        Kq::Q6 => "gguf-q6-k",
    };
    let id = standard_alias(&registry, alias).expect("K-quant identity");
    let storage =
        RegisteredSemanticRef::of(registry.resolve(&id).expect("body")).expect("reference");
    (registry, storage)
}

/// The registered decode of one K-quant block.
fn registered_decode(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    block: &[u8],
) -> Vec<u32> {
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: 1,
        input_bytes: block.len() as u64,
        output_elements: 256,
    });
    let mut output = [0u32; 256];
    decode_block(
        registry,
        storage,
        BlockInput {
            bytes: block,
            offset: 0,
            order: ScalarByteOrder::Little,
        },
        &mut output,
        &mut budget,
    )
    .expect("a K-quant block")
    .bits()
    .to_vec()
}

fn check_gather(
    card: &Arc<Card>,
    map: &ModuleMap,
    kq: Kq,
    table: &[u8],
    ids: &[u32],
    k: usize,
    vocab: usize,
) {
    let got = gather_on_card(card, map, kq, table, ids, k, vocab);
    let (registry, storage) = registered_storage(kq);
    let row_bytes = k / 256 * kq.raw();
    for (r, &id) in ids.iter().enumerate() {
        let out = &got[r * k..(r + 1) * k];
        if id as usize >= vocab {
            assert!(
                out.iter().all(|&b| f32::from_bits(b).is_nan()),
                "id {id} past the table is NaN"
            );
            continue;
        }
        let row = &table[id as usize * row_bytes..(id as usize + 1) * row_bytes];
        for (b, block) in row.chunks(kq.raw()).enumerate() {
            let want = registered_decode(&registry, &storage, block);
            for e in 0..256 {
                assert_eq!(
                    out[256 * b + e],
                    want[e],
                    "{kq:?} id {id} block {b} element {e}: {} against {}",
                    f32::from_bits(out[256 * b + e]),
                    f32::from_bits(want[e])
                );
            }
        }
    }
}

/// The gathers are the registered decode bit for bit (negative, zero, subnormal and largest halves, every scale
/// byte); an id past the table is a NaN row.
#[test]
#[ignore = "opens card 0"]
fn the_q4k_q5k_and_q6k_gathers_are_the_registered_decode() {
    let (card, map) = open_card();
    for kq in [Kq::Q4, Kq::Q5, Kq::Q6] {
        for (k, vocab) in [(256usize, 40usize), (4096, 64)] {
            let mut rng = Rng(0xfeed ^ k as u64 ^ ((kq as u64) << 20));
            let table = random_weights(kq, vocab, k, &mut rng);
            let ids: Vec<u32> = (0..vocab as u32)
                .chain([vocab as u32, u32::MAX, 3])
                .collect();
            check_gather(&card, &map, kq, &table, &ids, k, vocab);
            eprintln!("{kq:?} gather k={k} vocab={vocab}: the registered decode's bits");
        }
    }
}

/// The CPU definition's codes and factors of a Q4_K or Q5_K block decoded as the registered decode does
/// (`rn(d * sc * q - dmin * m)`, both products exact) are the registered decode's bits: the definition reads the
/// block as `tenta_quant` does.
fn check_definition_reads_as_registered(
    kq: Kq,
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    block: &[u8],
) {
    let want = registered_decode(registry, storage, block);
    let codes = if kq == Kq::Q5 {
        q5k_codes(block)
    } else {
        q4k_codes(block)
    };
    let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    for (e, &q) in codes.iter().enumerate() {
        let (sc, m) = scale_min(&block[4..16], e / 32);
        let value = (d * f32::from(sc)).mul_add(q as f32, -(dmin * f32::from(m)));
        assert!(
            same(value, f32::from_bits(want[e])),
            "{kq:?} element {e}: the definition's code {q} gives {value}, the registered decode {}",
            f32::from_bits(want[e])
        );
    }
}

/// One tensor's raw bytes from a GGUF file, `(dims, ggml type, bytes)`.
fn file_tensor(path: &str, name: &str) -> Option<(Vec<u64>, u32, Vec<u8>)> {
    let mut gguf = tenta_backend_nvidia::loader::GgufFile::open(path).ok()?;
    let t = gguf.tensors.get(name)?.clone();
    let bytes = gguf.read_tensor(name).ok()?;
    Some((t.dims, t.ty, bytes))
}

fn kind_of(ty: u32) -> Kq {
    match ty {
        12 => Kq::Q4,
        13 => Kq::Q5,
        14 => Kq::Q6,
        other => panic!("ggml type {other} is not a K-quant"),
    }
}

/// The Bielik 7B file's own tensors: the embedding gather of real ids against the registered decode, and the
/// products of a Q4_K (`blk.0.attn_q`), a Q6_K (`blk.0.ffn_down`) and the Q6_K head against the definition.
#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn the_bielik_tensors_are_the_definitions_bits() {
    let Some((dims, ty, table)) = file_tensor(&bielik(), "token_embd.weight") else {
        eprintln!("{} not readable: skipped", bielik());
        return;
    };
    assert_eq!((ty, dims[0]), (12, 4096));
    let (card, map) = open_card();
    let vocab = dims[1] as usize;
    let ids = [1u32, 2, 100, 1000, 31_999, vocab as u32 - 1, 7, 4242];
    check_gather(&card, &map, Kq::Q4, &table, &ids, 4096, vocab);
    eprintln!("bielik token_embd: the registered decode's bits");
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_v.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
    ] {
        let (dims, ty, raw) = file_tensor(&bielik(), name).expect("tensor");
        let (k, n, kq) = (dims[0] as usize, dims[1] as usize, kind_of(ty));
        let w = upload(&card, &kq.repack(&raw, n, k));
        let mut rng = Rng(0xb1e1 ^ n as u64);
        let x: Vec<f32> = (0..3 * k).map(|_| (rng.unit() - 0.5) * 4.0).collect();
        let got = product_on_card(&card, &map, kq, &w, &x, k, n, product_tiling(target(), 3));
        let chained = chain_on_card(&card, &map, kq, &w, &x, k, n, 4);
        assert!(
            chained.iter().zip(&got).all(|(a, b)| same(*a, *b)),
            "{name}: the chained product differs"
        );
        let row_bytes = raw.len() / n;
        for token in 0..3 {
            let quantised = quantise(&x[token * k..(token + 1) * k]);
            for row in (0..n).step_by(97).chain([n - 1]) {
                let want = reference(kq, &raw[row * row_bytes..(row + 1) * row_bytes], &quantised);
                assert!(
                    same(got[token * n + row], want),
                    "{name}: token {token} row {row}"
                );
            }
        }
        eprintln!(
            "bielik {name} ({k} x {n}, {kq:?}): bit-exact on sampled rows, the chained product the same bits"
        );
    }
}

/// Every Q5_K tensor of the Qwen3-Reranker-0.6B Q5_K_M file: the definition reads its blocks as the registered
/// decode does (every block of the sampled rows), and the product of three tokens (decode tiling, the chained
/// form of two and four warps, and the prompt tiling) is the definition's bits on every seventh row and the last.
#[test]
#[ignore = "opens card 0 and reads the Qwen3-Reranker-0.6B Q5_K_M file"]
fn the_reranker_q5k_tensors_are_the_definitions_bits() {
    let Ok(gguf) = tenta_backend_nvidia::loader::GgufFile::open(reranker()) else {
        eprintln!("{} not readable: skipped", reranker());
        return;
    };
    let names: Vec<String> = gguf
        .tensors
        .iter()
        .filter(|(_, t)| t.ty == 13)
        .map(|(name, _)| name.clone())
        .collect();
    drop(gguf);
    assert_eq!(names.len(), 162, "the file's Q5_K tensors");
    let (card, map) = open_card();
    let (registry, storage) = registered_storage(Kq::Q5);
    for (i, name) in names.iter().enumerate() {
        let (dims, ty, raw) = file_tensor(&reranker(), name).expect("tensor");
        assert_eq!(ty, 13);
        let (k, n) = (dims[0] as usize, dims[1] as usize);
        let w = upload(&card, &repack_q5k(&raw, n, k));
        let mut rng = Rng(0x5e5e ^ ((i as u64) << 8));
        let x: Vec<f32> = (0..3 * k).map(|_| (rng.unit() - 0.5) * 4.0).collect();
        let got = product_on_card(
            &card,
            &map,
            Kq::Q5,
            &w,
            &x,
            k,
            n,
            product_tiling(target(), 3),
        );
        for warps in [2, 4] {
            let chained = chain_on_card(&card, &map, Kq::Q5, &w, &x, k, n, warps);
            assert!(
                chained.iter().zip(&got).all(|(a, b)| same(*a, *b)),
                "{name}: the chained product of {warps} warps differs"
            );
        }
        let prompt = product_on_card(
            &card,
            &map,
            Kq::Q5,
            &w,
            &x,
            k,
            n,
            product_tiling(target(), 64),
        );
        assert!(
            prompt.iter().zip(&got).all(|(a, b)| same(*a, *b)),
            "{name}: the prompt tiling differs"
        );
        let row_bytes = raw.len() / n;
        let rows: Vec<usize> = (0..n).step_by(7).chain([n - 1]).collect();
        for &row in &rows {
            for block in raw[row * row_bytes..(row + 1) * row_bytes].chunks(176) {
                check_definition_reads_as_registered(Kq::Q5, &registry, &storage, block);
            }
        }
        let mut ordinary = 0;
        for token in 0..3 {
            let quantised = quantise(&x[token * k..(token + 1) * k]);
            for &row in &rows {
                let want = reference(
                    Kq::Q5,
                    &raw[row * row_bytes..(row + 1) * row_bytes],
                    &quantised,
                );
                let got = got[token * n + row];
                assert!(
                    same(got, want),
                    "{name}: token {token} row {row}: {got} against {want}"
                );
                ordinary += usize::from(got.is_finite() && got != 0.0);
            }
        }
        assert!(
            ordinary * 10 >= 3 * rows.len() * 9,
            "{name}: ordinary outputs"
        );
        eprintln!(
            "reranker {name} ({k} x {n}): bit-exact on {} rows of 3 tokens, every block of them the registered \
             decode, the chained and prompt products the same bits",
            rows.len()
        );
    }
}

fn time(loaded: &LoadedKernel, config: &LaunchConfig, args: &[Arg<'_>], card: &Arc<Card>) -> f64 {
    loaded.launch(config, args, None).unwrap();
    let (start, stop) = (card.create_event().unwrap(), card.create_event().unwrap());
    start.record(None).unwrap();
    for _ in 0..50 {
        loaded.launch(config, args, None).unwrap();
    }
    stop.record(None).unwrap();
    stop.synchronize().unwrap();
    f64::from(stop.elapsed_ms_since(&start).unwrap()) / 50.0 * 1e3
}

/// Kernel times (50 launches each) against the weights' memory bound at 936 GB/s and as `2 K N M` operations.
#[test]
#[ignore = "opens card 0"]
fn kquant_product_timing() {
    let (card, map) = open_card();
    // TENTA_KQ_TIMING=q5k (or q4k, q6k, a comma list) times only those formats
    let only = std::env::var("TENTA_KQ_TIMING").ok();
    for (kq, k, n) in [
        (Kq::Q4, 4096usize, 11264usize),
        (Kq::Q6, 4096, 1024),
        (Kq::Q4, 4096, 1024),
        (Kq::Q4, 4096, 4096),
        (Kq::Q4, 11264, 4096),
        (Kq::Q6, 11264, 4096),
        (Kq::Q6, 4096, 32128),
        (Kq::Q5, 4096, 11264),
        (Kq::Q5, 11264, 4096),
        (Kq::Q4, 1024, 3072),
        (Kq::Q5, 1024, 3072),
        (Kq::Q4, 3072, 1024),
        (Kq::Q5, 3072, 1024),
        (Kq::Q4, 1024, 2048),
        (Kq::Q5, 1024, 2048),
    ] {
        if only
            .as_deref()
            .is_some_and(|list| !list.split(',').any(|f| f == kq.name()))
        {
            continue;
        }
        let bytes = n * k / 256 * kq.raw();
        let w = card.alloc(bytes).unwrap();
        w.fill(0x35).unwrap();
        for m in [1usize, 8, 16, 32, 64, 128, 256] {
            let xq = card.alloc(m * k).unwrap();
            xq.fill(0x11).unwrap();
            let xd = card.alloc(m * k / 8).unwrap();
            xd.fill(0x3c).unwrap();
            let xa = card.alloc(m * k / 8).unwrap();
            xa.fill(0).unwrap();
            let out = card.alloc(m * n * 4).unwrap();
            let args = [
                Arg::Ptr(&w),
                Arg::Ptr(&xq),
                Arg::Ptr(&xd),
                Arg::Ptr(&xa),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
            ];
            let g0 = product_tiling(target(), m as u32).1;
            let mut tilings: Vec<(u32, usize)> = [1u32, 2, 4, 8].map(|rt| (rt, g0)).to_vec();
            if (9..=32).contains(&m) {
                tilings.extend([(1, 1), (2, 1)]);
            }
            if m > 32 {
                tilings.push((2, 8));
                if target() == Target::Sm86 {
                    tilings.push((4, 8));
                }
            }
            if m <= 32 {
                for warps in [2u32, 4] {
                    let loaded = chain_kernel(&map, &card, kq, warps);
                    let config = chain_launch_config(k as u32, n as u32, m as u32, warps).unwrap();
                    let us = time(&loaded, &config, &args, &card);
                    let a = loaded.attributes();
                    eprintln!(
                        "{} k={k} n={n} m={m} chain_w{warps}: {us:.1} us, {:.0} GB/s of weights ({:.0}% of 936), {:.1} TOPS ({} registers, {} B shared)",
                        kq.name(),
                        bytes as f64 / us / 1e3,
                        bytes as f64 / us / 1e3 / 936.0 * 100.0,
                        2.0 * (k * n * m) as f64 / us / 1e6,
                        a.registers,
                        a.static_shared_bytes
                    );
                }
            }
            for (rt, g) in tilings {
                let Ok(loaded) = try_product_kernel(&map, &card, kq, rt, g) else {
                    continue;
                };
                let config = product_launch_config(k as u32, n as u32, m as u32, rt, g).unwrap();
                let us = time(&loaded, &config, &args, &card);
                let a = loaded.attributes();
                eprintln!(
                    "{} k={k} n={n} m={m} r{rt}_g{g}: {us:.1} us, {:.0} GB/s of weights ({:.0}% of 936), {:.1} TOPS ({} registers, {} B shared)",
                    kq.name(),
                    bytes as f64 / us / 1e3,
                    bytes as f64 / us / 1e3 / 936.0 * 100.0,
                    2.0 * (k * n * m) as f64 / us / 1e6,
                    a.registers,
                    a.static_shared_bytes
                );
            }
        }
    }
}
