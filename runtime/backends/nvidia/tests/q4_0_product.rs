// =============================================================================
// File: q4_0_product.rs
// Description: The Q4_0 product on a card answers the CPU Gemma 4 oracle bit for bit: the activation quantiser's codes and
//              scales, the matrix-vector product at every token count it is built for, and the dense engine's tile
//              product (`kquant_gemm::q40_gemm`) at every tiling, on Gemma 4 E2B's shapes and ragged ones.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test q4_0_product -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use tenta_backend_cpu::gemma4_oracle;
use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{product_launch_config, q40_gemm};
use tenta_backend_nvidia::emitter::kernels::q4_0_gemm::{
    GEMV_MOST_ROWS, GEMV_MOST_TOKENS, gemv_launch_config, q4_0_gemv, q4_0_quantize_f32, q4_0_split,
    quantize_launch_config,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES;

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A value of mixed sign and scale (1/64 to 4), so an addition in another order rounds differently.
    fn value(&mut self) -> f32 {
        let bits = self.next();
        let unit = f64::from(bits >> 8) / f64::from(1_u32 << 24) - 0.5;
        (unit * f64::from(1_u32 << (bits & 7)) / 32.0) as f32
    }

    /// A plane of the file's `Q4_0` blocks: random nibbles under finite `f16` scales of about the file's size.
    fn plane(&mut self, rows: usize, columns: usize) -> Vec<u8> {
        let mut plane = Vec::with_capacity(rows * columns / 32 * Q4_0_BLOCK_BYTES);
        for _ in 0..rows * columns / 32 {
            // a positive normal half of 2^-10 to 2^-2, its mantissa random
            let bits = self.next();
            let scale = (((5 + (bits >> 10) % 9) << 10) | (bits & 0x3ff)) as u16;
            plane.extend_from_slice(&scale.to_le_bytes());
            for _ in 0..16 {
                plane.push(self.next() as u8);
            }
        }
        plane
    }
}

/// The same bits, or a NaN on both sides: a NaN's payload is the device's.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

/// **The card's quantiser and products answer the CPU oracle's bits** (ignored: a card).
///
/// Every shape runs the quantiser and every product built for its token count: the matrix-vector product at each count
/// from the tokens up to [`GEMV_MOST_TOKENS`] and each row count a warp may answer (whole row slots up to
/// [`GEMV_MOST_ROWS`]), and the tile product at every tiling `(row_tiles, groups)` of 1, 2, 4 or 8 each (on a shape of
/// whole 16-row tiles, which the tile product requires). Each answers the oracle's codes, scales and outputs bit for
/// bit, and none writes past its outputs. A block of zeros (scale 0) and a block of subnormal values are in every input.
///
/// **Mutation caught.** A fused step, a step sum that starts from the first term, blocks added out of order or across
/// steps, the high nibbles read as the low, a missing `- 8 sum x` (in the tiles, the bias of their `mma` not taken off
/// or a nibble's offset of eight not taken), a token's piece or scale read from another token's swizzled place, a
/// quantiser that divides by the scale instead of multiplying by the inverse, a token read from another row, or a tile
/// product's step not folded into its total at a super-block's end differs in some output.
#[test]
#[ignore = "a card"]
fn the_q4_0_product_answers_the_cpu_oracle_bit_for_bit() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let load = |ptx: tenta_backend_nvidia::emitter::PtxKernel| {
        let module = card.load_ptx(ptx.image.text()).expect("module");
        let function = module.function(&ptx.descriptor.name).expect("function");
        (module, function)
    };
    let (_quantise_module, quantise) = load(q4_0_quantize_f32(target).expect("quantiser"));
    // the matrix-vector kernels, built as a shape first asks for one
    let mut gemv = std::collections::HashMap::new();
    let tilings: Vec<(u32, usize)> = [1, 2, 4, 8]
        .into_iter()
        .flat_map(|row_tiles| [1, 2, 4, 8].map(|groups| (row_tiles, groups)))
        .collect();
    let tiles: Vec<_> = tilings
        .iter()
        .map(|&(row_tiles, groups)| {
            load(q40_gemm(target, row_tiles, groups).expect("tile product"))
        })
        .collect();
    let mut draw = Draw(0x2545_f491);
    // `(n, k, m)`: E2B's query, key, output, gate, down, per-layer gate and projection at decode and prompt sizes, E4B's
    // key and down at six tokens, and ragged ones around the tiles
    let shapes: [(usize, usize, usize); 23] = [
        (2048, 1536, 1),
        (256, 1536, 3),
        (1536, 2048, 8),
        (6144, 1536, 5),
        (1536, 12288, 2),
        (256, 1536, 7),
        (1536, 256, 4),
        (512, 2560, 6),
        (2560, 10240, 6),
        (4096, 1536, 523),
        (1536, 4096, 65),
        (12288, 1536, 130),
        (1536, 12288, 37),
        (200, 768, 9),
        // a last warp with fewer rows than it answers
        (201, 768, 3),
        (257, 1536, 2),
        // a whole prompt pass of the widest group, a ragged pass, and one token on the tiles
        (256, 1536, 1024),
        (512, 1536, 257),
        (1536, 256, 1),
        // Gemma 4 31B's columns (168 blocks: every width's last round ragged but eight's) and a row of 24 blocks
        (300, 5376, 1),
        // its decode tiles past eight tokens: 42 stages, deeper than the GB10's ring, over 19 row tiles
        (304, 5376, 16),
        (304, 5376, 32),
        (64, 768, 5),
    ];
    for (n, k, m) in shapes {
        let plane = draw.plane(n, k);
        let mut inputs: Vec<f32> = (0..m * k).map(|_| draw.value()).collect();
        // a block of zeros: scale 0, codes 0
        inputs[32..64].fill(0.0);
        // a block of subnormal values and a zero: `127 / amax` is infinite, so the zero's code is `rni(NaN)`, 0, and the
        // others saturate at ±127; the scale is subnormal
        for (index, value) in inputs[64..96].iter_mut().enumerate() {
            let sign = if index % 3 == 0 { -1.0 } else { 1.0 };
            *value = sign * f32::from_bits(0x0000_1000 + 0x37 * index as u32);
        }
        inputs[70] = 0.0;
        // a NaN in token 1's first block and an infinity in token 2's second: each block takes a NaN scale, so every
        // output of those tokens is NaN
        if m >= 2 {
            inputs[k + 5] = f32::NAN;
        }
        if m >= 3 {
            inputs[2 * k + 40] = f32::INFINITY;
        }
        let (codes, scales, _) = gemma4_oracle::q8_blocks(&inputs, m, k, 32).expect("oracle codes");
        let expected =
            gemma4_oracle::q4_0_product(&plane, n, k, &inputs, m).expect("oracle product");
        let (nibbles, wscales) = q4_0_split(&plane, n, k).expect("split");
        let alloc = |data: &[u8]| {
            let buffer = card.alloc(data.len().max(4)).expect("alloc");
            buffer.write(data).expect("write");
            buffer
        };
        let x: Vec<u8> = inputs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (xb, nb, sb) = (alloc(&x), alloc(&nibbles), alloc(&wscales));
        let xc = alloc(&vec![0_u8; m * k]);
        let xr = alloc(&vec![0_u8; m * k / 32 * 8]);
        let (k32, n32, m32) = (k as u32, n as u32, m as u32);
        let config = quantize_launch_config(k32, m32).expect("quantise launch");
        quantise
            .launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&xc),
                    Arg::Ptr(&xr),
                    Arg::U32(k32),
                    Arg::U32(m32),
                ],
                None,
            )
            .expect("quantise");
        card.synchronize().expect("sync");
        let mut got_codes = vec![0_u8; m * k];
        xc.read(&mut got_codes).expect("read");
        let mut got_records = vec![0_u8; m * k / 32 * 8];
        xr.read(&mut got_records).expect("read");
        assert!(
            got_codes.iter().zip(&codes).all(|(a, b)| *a == *b as u8),
            "{n}x{k}x{m}: the codes differ from the oracle's"
        );
        for (block, record) in got_records.as_chunks::<8>().0.iter().enumerate() {
            let scale = f32::from_le_bytes(record[..4].try_into().expect("four"));
            let sum = i32::from_le_bytes(record[4..].try_into().expect("four"));
            assert!(
                same(scale, scales[block]),
                "{n}x{k}x{m}: block {block}'s scale"
            );
            let own: i32 = codes[block * 32..block * 32 + 32]
                .iter()
                .map(|&c| i32::from(c))
                .sum();
            assert_eq!(sum, own, "{n}x{k}x{m}: block {block}'s code sum");
        }
        // every width the card walks a row by: a ragged last round where it does not divide a row's blocks, on a target
        // that walks one
        let walks: Vec<(u32, u32)> = (m32..=GEMV_MOST_TOKENS)
            .flat_map(|tokens| [8, 16, 32].map(|width| (tokens, width)))
            .collect();
        for &(tokens, width) in &walks {
            for rows in (32 / width..=GEMV_MOST_ROWS).step_by((32 / width) as usize) {
                gemv.entry((tokens, width, rows))
                    .or_insert_with(|| load(q4_0_gemv(target, tokens, width, rows).expect("gemv")));
            }
        }
        let mut runs = Vec::new();
        for &(tokens, width) in &walks {
            for rows in (32 / width..=GEMV_MOST_ROWS).step_by((32 / width) as usize) {
                let Some(config) = gemv_launch_config(target, k32, n32, m32, tokens, width, rows)
                else {
                    continue;
                };
                runs.push((
                    format!("gemv_t{tokens}_w{width}_r{rows}"),
                    &gemv[&(tokens, width, rows)].1,
                    config,
                ));
            }
        }
        if n % 16 == 0 {
            for (&(row_tiles, groups), (_, function)) in tilings.iter().zip(&tiles) {
                runs.push((
                    format!("tile_r{row_tiles}_g{groups}"),
                    function,
                    product_launch_config(k32, n32, m32, row_tiles, groups).expect("tile launch"),
                ));
            }
        }
        for (name, function, config) in runs {
            // a guard band of 256 bytes past the outputs, which no kernel may write
            let out = alloc(&vec![0xff_u8; m * n * 4 + 256]);
            function
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&nb),
                        Arg::Ptr(&sb),
                        Arg::Ptr(&xc),
                        Arg::Ptr(&xr),
                        Arg::Ptr(&out),
                        Arg::U32(k32),
                        Arg::U32(n32),
                        Arg::U32(m32),
                    ],
                    None,
                )
                .expect("launch");
            card.synchronize().expect("sync");
            let mut got = vec![0_u8; m * n * 4 + 256];
            out.read(&mut got).expect("read");
            assert!(
                got[m * n * 4..].iter().all(|&b| b == 0xff),
                "{n}x{k}x{m}: {name} wrote past its outputs"
            );
            got.truncate(m * n * 4);
            let mismatched = got
                .as_chunks::<4>()
                .0
                .iter()
                .zip(&expected)
                .filter(|(a, b)| !same(f32::from_le_bytes(**a), **b))
                .count();
            assert_eq!(
                mismatched, 0,
                "{n}x{k}x{m}: {name} differs from the oracle in {mismatched} outputs"
            );
        }
        println!(
            "{n} rows of {k} by {m} tokens: the quantiser and every product answer the oracle's bits"
        );
    }
}
