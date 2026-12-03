// =============================================================================
// File: sm86_gemma4_head.rs
// Description: Gemma 4's tied head on a card answers the CPU Gemma 4 oracle bit for bit: the output norm's activation
//              blocks of 256 are the oracle's quantiser's, and the Q6_K product its product, at every token count; the
//              token embedding's gather over the head's interleaved table answers the file layout's gather.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test sm86_gemma4_head -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::sync::Arc;
use tenta_backend_cpu::gemma4_oracle;
use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver};
use tenta_backend_nvidia::emitter::kernels::gemma4_head::{
    HEAD_MOST_TOKENS, gemma4_norm_q6_f32, gemma4_q6_k_gather_f32, gemma4_q6_k_gemv,
    head_launch_config, q6_k_interleave,
};
use tenta_backend_nvidia::emitter::kernels::gemma4_kernels::row_launch_config;
use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{
    gather_launch_config, q6k_embedding_gather,
};
use tenta_backend_nvidia::emitter::kernels::rms_norm::rms_norm_reference;
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};
use tenta_quant::Q6_K_BLOCK_BYTES;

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

    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.value()).collect()
    }

    /// A plane of the file's `Q6_K` blocks: random codes and sub-block scales, a `d` between 2^-10 and 2^-3.
    fn plane(&mut self, rows: usize, columns: usize) -> Vec<u8> {
        let mut plane = Vec::with_capacity(rows * columns / 256 * Q6_K_BLOCK_BYTES);
        for _ in 0..rows * columns / 256 {
            for _ in 0..208 / 4 {
                plane.extend_from_slice(&self.next().to_le_bytes());
            }
            let d = 0x1800 + (self.next() % 0x1C00) as u16;
            plane.extend_from_slice(&d.to_le_bytes());
        }
        plane
    }
}

/// The same bits, or a NaN on both sides: a NaN's payload is the device's.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

fn upload(card: &Arc<Card>, data: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(data.len().max(4)).expect("alloc");
    buffer.write(data).expect("write");
    buffer
}

fn bytes_of<T: Copy>(values: &[T], to: fn(T) -> [u8; 4]) -> Vec<u8> {
    values.iter().flat_map(|&v| to(v)).collect()
}

fn read(buffer: &DeviceBuffer, count: usize) -> Vec<u8> {
    let mut out = vec![0_u8; count];
    buffer.read(&mut out).expect("read");
    out
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

fn launch(
    card: &Arc<Card>,
    function: &tenta_backend_nvidia::driver::Function,
    config: LaunchConfig,
    args: &[Arg<'_>],
) {
    function
        .launch(
            config.grid,
            config.block,
            config.dynamic_shared_bytes,
            args,
            None,
        )
        .expect("launch");
    card.synchronize().expect("sync");
}

fn card() -> (Arc<Card>, Target) {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    (card, target)
}

/// **The output norm's blocks of 256 are the oracle's** (ignored: a card): E2B's 1,536-wide rows and 2,560-wide ones,
/// with a row of zeros among them.
#[test]
#[ignore = "a card"]
fn the_output_norm_quantises_as_the_oracle() {
    let (card, target) = card();
    let ptx = gemma4_norm_q6_f32(target).expect("norm");
    let module = card.load_ptx(ptx.image.text()).expect("module");
    let function = module.function(&ptx.descriptor.name).expect("function");
    let mut draw = Draw(0x5eed_1234);
    for (w, m) in [(1536_usize, 3_usize), (2560, 2), (1536, 1)] {
        let mut x = draw.values(w * m);
        if m == 3 {
            x[w..2 * w].fill(0.0);
            // a NaN row: its inverse is NaN, so every block takes a NaN scale, no code and a zero sum
            x[2 * w + 300] = f32::NAN;
        }
        let mut gain: Vec<f32> = (0..w)
            .map(|_| 0.5 + (draw.next() & 0xffff) as f32 / 65_536.0)
            .collect();
        // an infinite gain at one column: only that column's block of each row takes a NaN scale
        if m == 2 {
            gain[700] = f32::INFINITY;
        }
        let (xb, gb) = (
            upload(&card, &bytes_of(&x, f32::to_le_bytes)),
            upload(&card, &bytes_of(&gain, f32::to_le_bytes)),
        );
        let (codes, scales, sums) = (
            upload(&card, &vec![0_u8; w * m]),
            upload(&card, &vec![0_u8; w * m / 256 * 4]),
            upload(&card, &vec![0_u8; w * m / 16 * 4]),
        );
        launch(
            &card,
            &function,
            row_launch_config(w as u32, m as u32).expect("rows"),
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&gb),
                Arg::Ptr(&codes),
                Arg::Ptr(&scales),
                Arg::Ptr(&sums),
                Arg::U32(w as u32),
                Arg::U32(EPS.to_bits()),
            ],
        );
        let normed: Vec<f32> = x
            .chunks_exact(w)
            .flat_map(|row| rms_norm_reference(row, &gain, EPS))
            .collect();
        let (want_codes, want_scales, want_sums) =
            gemma4_oracle::q8_blocks(&normed, m, w, 256).expect("oracle blocks");
        let got_codes = read(&codes, w * m);
        let differing = got_codes
            .iter()
            .zip(&want_codes)
            .filter(|(a, b)| **a != **b as u8)
            .count();
        assert_eq!(differing, 0, "{w}x{m}: {differing} codes differ");
        let got_scales = words(&read(&scales, w * m / 256 * 4));
        for (block, (&got, &want)) in got_scales.iter().zip(&want_scales).enumerate() {
            assert!(
                same(f32::from_bits(got), want),
                "{w}x{m}: block {block}'s scale"
            );
        }
        let want_sum_bits: Vec<u32> = want_sums.iter().map(|&s| s as u32).collect();
        assert_eq!(
            words(&read(&sums, w * m / 16 * 4)),
            want_sum_bits,
            "{w}x{m}: the sums"
        );
        println!("{w} by {m}: the oracle's blocks of 256");
    }
}

/// **The `Q6_K` product is the oracle's** (ignored: a card): every token count of the build at full and short `m`, rows
/// not a multiple of 32, 1,536 and 2,560 columns; the activations the oracle's own blocks of each token's row.
#[test]
#[ignore = "a card"]
fn the_head_product_answers_the_oracle_bit_for_bit() {
    let (card, target) = card();
    let mut draw = Draw(0x0dd_ba11);
    for (n, columns) in [(8_232_usize, 1536_usize), (1_000, 2560)] {
        let plane = draw.plane(n, columns);
        let interleaved = q6_k_interleave(&plane, n, columns).expect("whole blocks");
        let wb = upload(&card, &interleaved);
        for tokens in 1..=HEAD_MOST_TOKENS {
            let ptx = gemma4_q6_k_gemv(target, tokens).expect("head");
            let module = card.load_ptx(ptx.image.text()).expect("module");
            let function = module.function(&ptx.descriptor.name).expect("function");
            for m in [tokens, tokens.div_ceil(2)] {
                let m = m as usize;
                let mut inputs = draw.values(m * columns);
                // a NaN in token 1's first block and an infinity in token 2's last: every output of theirs is NaN
                if m >= 2 {
                    inputs[columns + 5] = f32::NAN;
                }
                if m >= 3 {
                    inputs[3 * columns - 7] = f32::NEG_INFINITY;
                }
                let (codes, scales, sums) =
                    gemma4_oracle::q8_blocks(&inputs, m, columns, 256).expect("oracle blocks");
                let code_bytes: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
                let (xc, xs, xu) = (
                    upload(&card, &code_bytes),
                    upload(&card, &bytes_of(&scales, f32::to_le_bytes)),
                    upload(&card, &bytes_of(&sums, i32::to_le_bytes)),
                );
                let out = upload(&card, &vec![0xff_u8; tokens as usize * n * 4]);
                launch(
                    &card,
                    &function,
                    head_launch_config(columns as u32, n as u32, m as u32, tokens).expect("launch"),
                    &[
                        Arg::Ptr(&wb),
                        Arg::Ptr(&xc),
                        Arg::Ptr(&xs),
                        Arg::Ptr(&xu),
                        Arg::Ptr(&out),
                        Arg::U32(columns as u32),
                        Arg::U32(n as u32),
                        Arg::U32(m as u32),
                    ],
                );
                let want =
                    gemma4_oracle::q6_k_product(&plane, n, columns, &inputs, m).expect("oracle");
                let got = words(&read(&out, tokens as usize * n * 4));
                let differing: Vec<usize> = (0..m * n)
                    .filter(|&i| !same(f32::from_bits(got[i]), want[i]))
                    .collect();
                assert!(
                    differing.is_empty(),
                    "{n}x{columns} t{tokens} m{m}: {} outputs differ, the first {} ({} against {})",
                    differing.len(),
                    differing[0],
                    f32::from_bits(got[differing[0]]),
                    want[differing[0]]
                );
                assert!(
                    got[m * n..].iter().all(|&w| w == u32::MAX),
                    "{n}x{columns} t{tokens} m{m}: a token past m was written"
                );
            }
        }
        println!("{n} rows of {columns}: every token count answers the oracle");
    }
}

/// **The token embedding's gather over the head's interleaved table is the file layout's gather, bit for bit**
/// (ignored: a card): E2B's 1,536-wide rows and 2,560-wide ones, tokens in either half of a group of 32 and in the
/// last, partly filled group, a repeated token, and tokens at and past the vocabulary, whose rows are NaN on both.
#[test]
#[ignore = "a card"]
fn the_interleaved_gather_answers_the_file_layouts_gather() {
    let (card, target) = card();
    let load = |ptx: tenta_backend_nvidia::emitter::PtxKernel| {
        let module = card.load_ptx(ptx.image.text()).expect("module");
        let function = module.function(&ptx.descriptor.name).expect("function");
        (module, function)
    };
    let (_interleaved_module, interleaved_gather) =
        load(gemma4_q6_k_gather_f32(target).expect("gather"));
    let (_file_module, file_gather) = load(q6k_embedding_gather(target).expect("gather"));
    let mut draw = Draw(0x5eed_0f0d);
    for (n, columns) in [(1_000_usize, 1536_usize), (77, 2560)] {
        let plane = draw.plane(n, columns);
        let interleaved = q6_k_interleave(&plane, n, columns).expect("whole blocks");
        let (file_table, interleaved_table) = (upload(&card, &plane), upload(&card, &interleaved));
        let ids: Vec<u32> = vec![
            0,
            31,
            32,
            63,
            n as u32 - 1,
            17,
            17,
            500 % n as u32,
            n as u32,
            u32::MAX,
        ];
        let id_buffer = upload(&card, &bytes_of(&ids, u32::to_le_bytes));
        let config = gather_launch_config(ids.len() as u32, columns as u32).expect("launch");
        let mut rows = Vec::new();
        for (function, table) in [
            (&file_gather, &file_table),
            (&interleaved_gather, &interleaved_table),
        ] {
            let out = upload(&card, &vec![0xff_u8; ids.len() * columns * 4]);
            launch(
                &card,
                function,
                config,
                &[
                    Arg::Ptr(table),
                    Arg::Ptr(&id_buffer),
                    Arg::Ptr(&out),
                    Arg::U32(columns as u32),
                    Arg::U32(n as u32),
                ],
            );
            rows.push(words(&read(&out, ids.len() * columns * 4)));
        }
        let differing = rows[0]
            .iter()
            .zip(&rows[1])
            .filter(|(a, b)| !same(f32::from_bits(**a), f32::from_bits(**b)))
            .count();
        assert_eq!(differing, 0, "{n}x{columns}: {differing} values differ");
        let bad = ids.iter().position(|&id| id >= n as u32).expect("a bad id");
        assert!(
            rows[1][bad * columns..]
                .iter()
                .all(|&w| f32::from_bits(w).is_nan()),
            "{n}x{columns}: a token past the vocabulary is not NaN"
        );
        assert!(
            rows[1][..bad * columns]
                .iter()
                .all(|&w| f32::from_bits(w).is_finite()),
            "{n}x{columns}: a row read is not finite"
        );
        println!("{n} rows of {columns}: the interleaved gather is the file layout's");
    }
}
