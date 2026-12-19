// =============================================================================
// File: sm86_q4k_token_gemm.rs
// Description: Muse Glimmer's trained product on a card answers the shared definition (`tenta_quant::token_int8`) bit
//              for bit: the per-token activation quantiser's codes, run sums and scales, the fused norm and gate
//              quantisers over their references' rows, and the runs tile (`q4k_token_gemm`) at every tiling, on ragged
//              token counts, so a token's bits are the same alone and in any batch.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test sm86_q4k_token_gemm -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::q4k_token_gemm::{
    TokenGate, TokenNorm, fused_launch_config, q4k_token_gemm, q4k_token_quantize,
    quantize_launch_config, repack_q4k_runs, tile_launch_config, token_gate_quantize,
    token_gate_reference, token_norm_quantize, token_norm_reference,
};
use tenta_backend_nvidia::kernel::Target;

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A value of mixed sign and scale, so a chain in another order rounds differently.
    fn value(&mut self) -> f32 {
        let bits = self.next();
        let unit = f64::from(bits >> 8) / f64::from(1_u32 << 24) - 0.5;
        (unit * f64::from(1_u32 << (bits & 7)) / 8.0) as f32
    }

    /// A positive normal half of 2^-14 to 2^-6, its mantissa random.
    fn half(&mut self) -> u16 {
        let bits = self.next();
        (((1 + (bits >> 10) % 9) << 10) | (bits & 0x3ff)) as u16
    }

    /// A ggml Q4_K plane of one runs: every block's eight `sc` one value (1 or drawn) and eight `m` one value.
    fn plane(&mut self, rows: usize, columns: usize) -> Vec<u8> {
        let mut plane = Vec::with_capacity(rows * columns / 256 * 144);
        for i in 0..rows * columns / 256 {
            let (d, dmin) = (self.half(), self.half());
            let sc = if i % 3 == 0 {
                1 + (self.next() % 63) as u8
            } else {
                1
            };
            let mv = (self.next() % 64) as u8;
            let mut b = [0u8; 144];
            b[0..2].copy_from_slice(&d.to_le_bytes());
            b[2..4].copy_from_slice(&dmin.to_le_bytes());
            for j in 0..4 {
                b[4 + j] = (sc & 63) | ((sc >> 4) << 6);
                b[8 + j] = (mv & 63) | ((mv >> 4) << 6);
                b[12 + j] = (sc & 0x0f) | ((mv & 0x0f) << 4);
            }
            for byte in &mut b[16..] {
                *byte = self.next() as u8;
            }
            plane.extend_from_slice(&b);
        }
        plane
    }
}

fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

fn read(buffer: &tenta_backend_nvidia::driver::DeviceBuffer, bytes: usize) -> Vec<u8> {
    let mut host = vec![0u8; bytes];
    buffer.read(&mut host).expect("read");
    host
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Token `tok`'s codes, run sums and scale on the card (the module's layout over rows of `k`) are the shared
/// definition's of `row`.
fn assert_quantised(
    row: &[f32],
    tok: usize,
    k: usize,
    (codes, sums, scales): (&[u8], &[f32], &[f32]),
    what: &str,
) {
    let (want_codes, want_sums, want_s) = tenta_quant::quantize_token_int8(row);
    assert!(
        same(scales[tok], want_s),
        "{what}: scale of token {tok}: {} against {want_s}",
        scales[tok]
    );
    for (j, s) in want_sums.iter().enumerate() {
        assert_eq!(
            sums[tok * k / 256 + j],
            *s as f32,
            "{what}: run {j} of token {tok}"
        );
    }
    // the layout: pair p, lane t: elements 4t.., 16+4t.. of block 2p, then of block 2p + 1
    for (e, want) in want_codes.iter().enumerate() {
        let (p, l) = (e / 64, e % 64);
        let (blk, w) = (l / 32, l % 32);
        let (tq, half, i) = ((w % 16) / 4, w / 16, w % 4);
        let at = tok * k + 64 * p + 16 * tq + 8 * blk + 4 * half + i;
        assert_eq!(codes[at] as i8, *want, "{what}: code {e} of token {tok}");
    }
}

fn upload(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    values: &[f32],
) -> tenta_backend_nvidia::driver::DeviceBuffer {
    let buffer = card.alloc(values.len().max(1) * 4).expect("alloc");
    buffer
        .write(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("write");
    buffer
}

/// **The fused quantisers answer their references' rows quantised by the shared definition** (ignored: a card).
///
/// Every norm form (plain, entry, sandwich at the post norm's 1e-8 and the input norm's 1e-5) over Muse's hidden width
/// and a share's, and both gates (SwiGLU over a fused gate-and-up product read in place, the attention's sigmoid gate)
/// over the feed-forward's width, a TP4 rank's and the attention's: the stream a norm writes back is its reference's
/// bits, and every token's codes, run sums and scale are the shared definition's of the reference row, for one token and
/// in batches, with a row of zeros and a row holding a NaN.
#[test]
#[ignore = "needs an sm_86 card"]
fn the_fused_quantisers_are_their_references_bits() {
    let driver = Driver::load().expect("driver");
    let card = driver.open(0).expect("card");
    let target = Target::Sm86;
    let mut draw = Draw(0x0f05_ed17);
    for form in [TokenNorm::Plain, TokenNorm::Entry, TokenNorm::Sandwich] {
        let kernel = token_norm_quantize(target, form).expect("norm");
        let module = card.load_ptx(kernel.image.text()).expect("load");
        let function = module.function(&kernel.descriptor.name).expect("function");
        for w in [6656usize, 3328] {
            let post_gain: Vec<f32> = (0..w).map(|_| 1.0 + draw.value()).collect();
            let gain: Vec<f32> = (0..w).map(|_| 1.0 + draw.value()).collect();
            for m in [1usize, 9, 40] {
                let mut x: Vec<f32> = (0..m * w).map(|_| 16.0 * draw.value()).collect();
                let u: Vec<f32> = (0..m * w).map(|_| 4.0 * draw.value()).collect();
                if m >= 9 {
                    x[3 * w..4 * w].fill(0.0);
                    x[6 * w + 11] = f32::NAN;
                }
                let (xd, ud, pd, gd) = (
                    upload(&card, &x),
                    upload(&card, &u),
                    upload(&card, &post_gain),
                    upload(&card, &gain),
                );
                let (xq, xa, xs) = (
                    card.alloc(m * w).expect("alloc"),
                    card.alloc(m * w / 256 * 4).expect("alloc"),
                    card.alloc(m * 4).expect("alloc"),
                );
                let (eps, post_eps) = (1e-5_f32, 1e-8_f32);
                let cfg = fused_launch_config(w as u32, m as u32).expect("shape");
                function
                    .launch(
                        cfg.grid,
                        cfg.block,
                        cfg.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&xd),
                            Arg::Ptr(&ud),
                            Arg::Ptr(&pd),
                            Arg::Ptr(&gd),
                            Arg::Ptr(&xq),
                            Arg::Ptr(&xa),
                            Arg::Ptr(&xs),
                            Arg::U32(w as u32),
                            Arg::U32(eps.to_bits()),
                            Arg::U32(post_eps.to_bits()),
                        ],
                        None,
                    )
                    .expect("norm");
                card.synchronize().expect("sync");
                let (codes, sums, scales, stream) = (
                    read(&xq, m * w),
                    bytes_f32(&read(&xa, m * w / 256 * 4)),
                    bytes_f32(&read(&xs, m * 4)),
                    bytes_f32(&read(&xd, m * w * 4)),
                );
                let what = format!("{form:?} w={w} m={m}");
                for tok in 0..m {
                    let (normed, after) = token_norm_reference(
                        form,
                        [&x[tok * w..][..w], &u[tok * w..][..w], &post_gain, &gain],
                        eps,
                        post_eps,
                    );
                    for (i, (g, want)) in stream[tok * w..][..w].iter().zip(&after).enumerate() {
                        assert!(
                            same(*g, *want),
                            "{what}: stream {i} of token {tok}: {g} against {want}"
                        );
                    }
                    assert_quantised(&normed, tok, w, (&codes, &sums, &scales), &what);
                }
                eprintln!("{what}: the stream and the codes are the reference's");
            }
        }
    }
    for gate in [TokenGate::Silu, TokenGate::Sigmoid] {
        let kernel = token_gate_quantize(target, gate).expect("gate");
        let module = card.load_ptx(kernel.image.text()).expect("load");
        let function = module.function(&kernel.descriptor.name).expect("function");
        for w in [19968usize, 5120, 4096] {
            for m in [1usize, 9, 40] {
                // the gate's and the up's rows side by side, as one fused product leaves them
                let mut both: Vec<f32> = (0..m * 2 * w).map(|_| 8.0 * draw.value()).collect();
                if m >= 9 {
                    both[3 * 2 * w..4 * 2 * w].fill(0.0);
                    both[6 * 2 * w + w + 5] = f32::NAN;
                }
                let bd = upload(&card, &both);
                let (xq, xa, xs) = (
                    card.alloc(m * w).expect("alloc"),
                    card.alloc(m * w / 256 * 4).expect("alloc"),
                    card.alloc(m * 4).expect("alloc"),
                );
                let cfg = fused_launch_config(w as u32, m as u32).expect("shape");
                let up = bd.view(w * 4, m * 2 * w * 4 - w * 4).expect("view");
                function
                    .launch(
                        cfg.grid,
                        cfg.block,
                        cfg.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&bd),
                            Arg::View(&up),
                            Arg::Ptr(&xq),
                            Arg::Ptr(&xa),
                            Arg::Ptr(&xs),
                            Arg::U32(w as u32),
                            Arg::U32(2 * w as u32),
                            Arg::U32(2 * w as u32),
                        ],
                        None,
                    )
                    .expect("gate");
                card.synchronize().expect("sync");
                let (codes, sums, scales) = (
                    read(&xq, m * w),
                    bytes_f32(&read(&xa, m * w / 256 * 4)),
                    bytes_f32(&read(&xs, m * 4)),
                );
                let what = format!("{gate:?} w={w} m={m}");
                for tok in 0..m {
                    let row = &both[tok * 2 * w..][..2 * w];
                    let gated = token_gate_reference(gate, &row[..w], &row[w..]);
                    assert_quantised(&gated, tok, w, (&codes, &sums, &scales), &what);
                }
                eprintln!("{what}: the codes are the reference's");
            }
        }
    }
}

/// **The card's quantiser and every tiling of the runs tile answer the CPU definition's bits** (ignored: a card).
///
/// Shapes of a few runs and of Muse's widths, token counts from one to past a block's 64, a row of zeros, a row with a
/// NaN; every tiling of a shape must answer the definition's bits for every token, so a token's outputs are the same alone
/// (one token) and inside every batch.
#[test]
#[ignore = "needs an sm_86 card"]
fn the_runs_tile_is_the_definitions_bits_at_every_tiling_and_alone() {
    let driver = Driver::load().expect("driver");
    let card = driver.open(0).expect("card");
    let target = Target::Sm86;
    let quant = q4k_token_quantize(target).expect("quantiser");
    let qm = card.load_ptx(quant.image.text()).expect("load");
    let qf = qm.function(&quant.descriptor.name).expect("function");
    let mut draw = Draw(0x5eed_1234);
    for (n, k) in [(48usize, 512usize), (256, 1024), (128, 6656)] {
        let plane = draw.plane(n, k);
        let wd = card.alloc(n * k / 256 * 2176).expect("alloc");
        wd.write(&repack_q4k_runs(&plane, n, k).expect("runs"))
            .expect("write");
        for m in [1usize, 7, 33, 64, 100] {
            let mut x: Vec<f32> = (0..m * k).map(|_| draw.value()).collect();
            if m >= 7 {
                x[2 * k..3 * k].fill(0.0);
                x[5 * k + 17] = f32::NAN;
            }
            let xd = card.alloc(x.len() * 4).expect("alloc");
            xd.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .expect("write");
            let (xq, xa, xs) = (
                card.alloc(m * k).expect("alloc"),
                card.alloc(m * k / 256 * 4).expect("alloc"),
                card.alloc(m * 4).expect("alloc"),
            );
            let cfg = quantize_launch_config(k as u32, m as u32).expect("shape");
            qf.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xq),
                    Arg::Ptr(&xa),
                    Arg::Ptr(&xs),
                    Arg::U32(k as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )
            .expect("quantise");
            card.synchronize().expect("sync");
            let (codes, sums, scales) = (
                read(&xq, m * k),
                bytes_f32(&read(&xa, m * k / 256 * 4)),
                bytes_f32(&read(&xs, m * 4)),
            );
            for tok in 0..m {
                assert_quantised(
                    &x[tok * k..][..k],
                    tok,
                    k,
                    (&codes, &sums, &scales),
                    "the quantiser",
                );
            }
            let want = tenta_quant::q4_k_runs_int8_product(&plane, n, k, &x).expect("one runs");
            let out = card.alloc(m * n * 4).expect("alloc");
            for rt in [1u32, 2, 4, 8] {
                for groups in [1usize, 2, 4, 8] {
                    let tile = q4k_token_gemm(target, rt, groups).expect("tile");
                    let tm = card.load_ptx(tile.image.text()).expect("load");
                    let tf = tm.function(&tile.descriptor.name).expect("function");
                    let cfg = tile_launch_config(k as u32, n as u32, m as u32, rt, groups)
                        .expect("shape");
                    out.write(&vec![0xffu8; m * n * 4]).expect("poison");
                    tf.launch(
                        cfg.grid,
                        cfg.block,
                        cfg.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wd),
                            Arg::Ptr(&xq),
                            Arg::Ptr(&xa),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&out),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                        ],
                        None,
                    )
                    .expect("tile");
                    card.synchronize().expect("sync");
                    let got = bytes_f32(&read(&out, m * n * 4));
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            same(*g, *w),
                            "r{rt}_g{groups} {n}x{k} m={m}: output {} of token {}: {g} against {w}",
                            i % n,
                            i / n
                        );
                    }
                }
            }
            eprintln!("{n}x{k} m={m}: the quantiser and 16 tilings answer the definition's bits");
        }
    }
}
