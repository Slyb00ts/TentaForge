// =============================================================================
// File: affine_product.rs
// Description: An MLX release's affine products on a card answer their definition bit for bit
//              (`q4_0_gemm::affine_gemv_reference`): the matrix-vector product of 4- and 8-bit codes at every token
//              count and row slot it is built for, the tile product (`kquant_gemm::affine_gemm`) at every tiling, and the
//              word table's gather (`q4_0_gemm::affine_gather_reference`), on Gemma 4 31B's shapes and ragged ones.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test affine_product -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{
    affine_gemm, gather_launch_config, product_launch_config,
};
use tenta_backend_nvidia::emitter::kernels::q4_0_gemm::{
    GEMV_MOST_ROWS, GEMV_MOST_TOKENS, affine_gather_f32, affine_gather_reference, affine_gemv,
    affine_gemv_reference, gemv_launch_config, q4_0_quantize_f32, quantize_launch_config,
};
use tenta_backend_nvidia::kernel::Target;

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

    /// A `bfloat16` of either sign, `2^-12` to `2^-2` (a release's scales and biases), its mantissa random.
    fn half(&mut self) -> u16 {
        let bits = self.next();
        let exponent = 115 + (bits >> 8) % 11;
        (((bits >> 20) & 1) << 15 | exponent << 7 | (bits & 0x7f)) as u16
    }

    /// `rows` rows of `columns` affine codes of `bits` as the load packs them, and their group words.
    fn matrix(&mut self, rows: usize, columns: usize, bits: u32) -> (Vec<u8>, Vec<u32>) {
        let codes: Vec<u8> = (0..rows * columns)
            .map(|_| (self.next() >> 7) as u8 & if bits == 4 { 15 } else { 255 })
            .collect();
        let packed = if bits == 8 {
            codes
        } else {
            // `Q4_0`'s block order: byte `i` of a 32-column block its column `i` low and `16 + i` high
            codes
                .as_chunks::<32>()
                .0
                .iter()
                .flat_map(|block| (0..16).map(|i| block[i] | (block[16 + i] << 4)))
                .collect()
        };
        let pairs = (0..rows * columns / 64)
            .map(|_| u32::from(self.half()) | u32::from(self.half()) << 16)
            .collect();
        (packed, pairs)
    }
}

/// The same bits, or a NaN on both sides: a NaN's payload is the device's.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// **The card's affine products and gather answer their definition's bits** (ignored: a card).
///
/// Every shape runs, for 4- and 8-bit codes, the matrix-vector product at each count from the tokens up to
/// [`GEMV_MOST_TOKENS`] and each row slot a warp may answer, and the tile product at every tiling `(row_tiles, groups)` of
/// 1, 2, 4 or 8 each (on a shape of whole 16-row tiles); each answers `affine_gemv_reference` over the card's own
/// activation codes and records bit for bit, and none writes past its outputs. A block of zeros and a NaN token are in
/// every input. The gather answers `affine_gather_reference` for every column of a table's rows, and a NaN row for an id
/// past the vocabulary.
///
/// **Mutation caught.** A fused term, the bias's term left out or taken with the scale's word half, a step sum that starts
/// from the first term, blocks added out of order or across steps, a group word read a block instead of a pair, the high
/// nibbles read as the low, an 8-bit block's `ldmatrix` of the wrong block, a code sum read from another token's slot, or
/// a tile product's step not folded into its total at a super-block's end differs in some output.
#[test]
#[ignore = "a card"]
fn the_affine_products_answer_their_definition_bit_for_bit() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    // a kernel's module, function and dynamic shared memory (eight row tiles of 8-bit codes take it)
    let load = |ptx: tenta_backend_nvidia::emitter::PtxKernel| {
        let module = card.load_ptx(ptx.image.text()).expect("module");
        let function = module.function(&ptx.descriptor.name).expect("function");
        (
            module,
            function,
            ptx.descriptor.bounds.max_dynamic_shared_bytes,
        )
    };
    let alloc = |data: &[u8]| {
        let buffer = card.alloc(data.len().max(4)).expect("alloc");
        buffer.write(data).expect("write");
        buffer
    };
    let (_quantise_module, quantise, _) = load(q4_0_quantize_f32(target).expect("quantiser"));
    let mut gemv = std::collections::HashMap::new();
    let tilings: Vec<(u32, usize)> = [1, 2, 4, 8]
        .into_iter()
        .flat_map(|row_tiles| [1, 2, 4, 8].map(|groups| (row_tiles, groups)))
        .collect();
    let tiles: Vec<Vec<_>> = [4, 8]
        .map(|bits| {
            tilings
                .iter()
                .map(|&(row_tiles, groups)| {
                    load(affine_gemm(target, row_tiles, groups, bits).expect("tile product"))
                })
                .collect()
        })
        .into();
    let mut draw = Draw(0x2545_f491);
    // `(n, k, m)`: 31B's query, output, gate and down rows at decode and prompt sizes, and ragged ones around the tiles
    let shapes: [(usize, usize, usize); 10] = [
        (1024, 5376, 1),
        (512, 5376, 7),
        (5376, 1024, 8),
        (256, 2560, 130),
        (2048, 1536, 523),
        (1536, 4096, 37),
        // a last warp with fewer rows than it answers
        (201, 768, 3),
        // a whole prompt pass of the widest group, a ragged pass, and one token on the tiles
        (256, 1536, 1024),
        (512, 1536, 257),
        (1536, 256, 1),
    ];
    for (index, (n, k, m)) in shapes.into_iter().enumerate() {
        let bits = if index % 2 == 0 { 4 } else { 8 };
        for bits in [bits, 12 - bits] {
            let (codes, pairs) = draw.matrix(n, k, bits);
            let mut inputs: Vec<f32> = (0..m * k).map(|_| draw.value()).collect();
            inputs[32..64].fill(0.0);
            if m >= 2 {
                inputs[k + 5] = f32::NAN;
            }
            let x: Vec<u8> = inputs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (xb, wb, pb) = (alloc(&x), alloc(&codes), alloc(&bytes_of(&pairs)));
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
            let mut x_codes = vec![0_u8; m * k];
            xc.read(&mut x_codes).expect("read");
            let mut records = vec![0_u8; m * k / 32 * 8];
            xr.read(&mut records).expect("read");
            let x_codes: Vec<i8> = x_codes.iter().map(|&c| c as i8).collect();
            let x_blocks: Vec<(f32, i32)> = records
                .as_chunks::<8>()
                .0
                .iter()
                .map(|r| {
                    (
                        f32::from_le_bytes(r[..4].try_into().expect("four")),
                        i32::from_le_bytes(r[4..].try_into().expect("four")),
                    )
                })
                .collect();
            let row_bytes = k * bits as usize / 8;
            let expected: Vec<f32> = (0..m)
                .flat_map(|token| (0..n).map(move |row| (token, row)))
                .map(|(token, row)| {
                    affine_gemv_reference(
                        (
                            &codes[row * row_bytes..(row + 1) * row_bytes],
                            &pairs[row * k / 64..(row + 1) * k / 64],
                        ),
                        (
                            &x_codes[token * k..(token + 1) * k],
                            &x_blocks[token * k / 32..(token + 1) * k / 32],
                        ),
                        bits,
                    )
                })
                .collect();
            // every width the card walks a row by: a ragged last round where it does not divide a row's blocks, on a
            // target that walks one
            let mut runs = Vec::new();
            for (tokens, width) in
                (m32..=GEMV_MOST_TOKENS).flat_map(|t| [8, 16, 32].map(|w| (t, w)))
            {
                for rows in (32 / width..=GEMV_MOST_ROWS).step_by((32 / width) as usize) {
                    let Some(config) =
                        gemv_launch_config(target, k32, n32, m32, tokens, width, rows)
                    else {
                        continue;
                    };
                    gemv.entry((bits, tokens, width, rows)).or_insert_with(|| {
                        load(affine_gemv(target, tokens, width, rows, bits).expect("gemv"))
                    });
                    runs.push((
                        format!("gemv_t{tokens}_w{width}_r{rows}"),
                        (bits, tokens, width, rows),
                        None,
                        config,
                    ));
                }
            }
            if n % 16 == 0 {
                for (at, &(row_tiles, groups)) in tilings.iter().enumerate() {
                    runs.push((
                        format!("tile_r{row_tiles}_g{groups}"),
                        (0, 0, 0, 0),
                        Some(at),
                        product_launch_config(k32, n32, m32, row_tiles, groups)
                            .expect("tile launch"),
                    ));
                }
            }
            for (name, key, tile, config) in runs {
                let (_, function, dynamic) = match tile {
                    Some(at) => &tiles[usize::from(bits == 8)][at],
                    None => &gemv[&key],
                };
                let out = alloc(&vec![0xff_u8; m * n * 4 + 256]);
                function
                    .launch(
                        config.grid,
                        config.block,
                        *dynamic,
                        &[
                            Arg::Ptr(&wb),
                            Arg::Ptr(&pb),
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
                    "{n}x{k}x{m} {bits}-bit: {name} wrote past its outputs"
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
                    "{n}x{k}x{m} {bits}-bit: {name} differs from the definition in {mismatched} outputs"
                );
            }
            println!(
                "{n} rows of {k} by {m} tokens, {bits}-bit: every affine product answers its definition's bits"
            );
        }
    }
    // the gather: rows 0, 7 and the last of a 40-row table of 5376 columns, and an id past it
    for bits in [4, 8] {
        let (vocab, k) = (40_usize, 5376_usize);
        let (codes, pairs) = draw.matrix(vocab, k, bits);
        let (_module, gather, _) = load(affine_gather_f32(target, bits).expect("gather"));
        let ids = [0_u32, 7, 39, 40];
        let (wb, pb) = (alloc(&codes), alloc(&bytes_of(&pairs)));
        let idb = alloc(&bytes_of(&ids));
        let out = alloc(&vec![0_u8; ids.len() * k * 4]);
        let config = gather_launch_config(ids.len() as u32, k as u32).expect("gather launch");
        gather
            .launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(&wb),
                    Arg::Ptr(&pb),
                    Arg::Ptr(&idb),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(vocab as u32),
                ],
                None,
            )
            .expect("gather");
        card.synchronize().expect("sync");
        let mut got = vec![0_u8; ids.len() * k * 4];
        out.read(&mut got).expect("read");
        let got: Vec<f32> = got
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let row_bytes = k * bits as usize / 8;
        for (slot, &id) in ids.iter().enumerate() {
            for j in 0..k {
                let want = if (id as usize) < vocab {
                    let id = id as usize;
                    affine_gather_reference(
                        (
                            &codes[id * row_bytes..(id + 1) * row_bytes],
                            &pairs[id * k / 64..(id + 1) * k / 64],
                        ),
                        j,
                        bits,
                    )
                } else {
                    f32::NAN
                };
                assert!(
                    same(got[slot * k + j], want),
                    "{bits}-bit gather: id {id} column {j}"
                );
            }
        }
        println!("{bits}-bit gather answers its definition's values");
    }
}
