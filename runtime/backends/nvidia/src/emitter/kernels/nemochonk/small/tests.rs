// =============================================================================
// File: tests.rs
// Description: The small matrices of a Nano prompt block as text, and on a card against their definition in binary64.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::small
// =============================================================================

use super::*;

#[test]
fn a_launch_takes_whole_views_alone() {
    const WIDE: Target = Target::Sm121a;
    for (target, of, rows, tokens, grid) in [
        (WIDE, SmallRows::Rates, 72, 1, [1, 1, 1]),
        (WIDE, SmallRows::Rates, 72, 129, [1, 2, 1]),
        (WIDE, SmallRows::One, 512, 2048, [8, 16, 1]),
        (WIDE, SmallRows::One, 128, 128, [2, 1, 1]),
        (Target::Sm86, SmallRows::Rates, 72, 129, [1, 3, 1]),
        (Target::Sm89, SmallRows::One, 512, 2048, [8, 32, 1]),
    ] {
        let views = [rows * PACKED_ROW, tokens * TOKEN_ROW, 4 * rows * tokens].map(|n| n as usize);
        let launch = nano_small_rows_grid(target, of, [rows, tokens], views).unwrap();
        let warps = block_of(target)[1];
        assert_eq!((launch.grid, launch.block), (grid, [32, warps, 1]));
        for i in 0..3 {
            let mut short = views;
            short[i] -= 1;
            assert!(nano_small_rows_grid(target, of, [rows, tokens], short).is_none());
        }
    }
    let fits = |rows: u32| [rows * PACKED_ROW, TOKEN_ROW, 4 * rows].map(|n| n as usize);
    assert!(nano_small_rows_grid(WIDE, SmallRows::Rates, [24, 1], fits(24)).is_none());
    assert!(nano_small_rows_grid(WIDE, SmallRows::One, [72, 1], fits(72)).is_none());
    assert!(nano_small_rows_grid(WIDE, SmallRows::One, [64, 0], [64 * 3264, 0, 0]).is_none());
}

#[test]
fn every_output_is_stored_once() {
    for target in Target::ALL {
        let shared = match target {
            Target::Sm86 | Target::Sm89 => [46_080, 36_864],
            Target::Sm121a => [64_512, 55_296],
        };
        for (of, shared) in [SmallRows::Rates, SmallRows::One].into_iter().zip(shared) {
            let kernel = nano_small_rows(target, of).unwrap();
            let bounds = &kernel.descriptor.bounds;
            assert_eq!(bounds.exact_block, Some([32, block_of(target)[1], 1]));
            assert_eq!(
                (bounds.static_shared_bytes, bounds.max_local_bytes),
                (shared, 0)
            );
            let text = kernel.image.text();
            // 128 columns a turn, sixteen a product, of all rows of the block by sixteen tokens of the warp's own.
            let own = OWN_TOKENS as usize;
            let products = 8 * of.rows() as usize / 8 * (own / 16);
            assert_eq!(text.matches("mma.sync.aligned.m16n8k16").count(), products);
            let stores = of.rows() as usize * own / 32 / 2;
            assert_eq!(text.matches("st.global.v2.f32").count(), stores);
        }
    }
}

/// Hardware run. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver, ModuleMap};
    use std::time::Instant;
    use tenta_quant::{f32_to_fp16, fp16_to_f32};

    const WIDTH: usize = COLUMNS as usize;

    fn noise(seed: &mut u32) -> f32 {
        let mut one = || {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        2. * (one() + one() + one())
    }

    /// The outputs are near the products of the weights and the FP16 rows. A token has the same bits alone and in every
    /// place of a pass, a pass stores nothing behind its last token, and a value without a number stays in its row.
    #[test]
    #[ignore = "opens card 0"]
    fn the_small_products_of_a_prompt_row_are_its_own_on_a_card() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let mut seed = 77;
        const TOKENS: usize = 2048;
        let mut rows: Vec<f32> = (0..TOKENS * WIDTH).map(|_| noise(&mut seed)).collect();
        let input = card.alloc(TOKENS * TOKEN_ROW as usize).unwrap();
        for (of, matrices) in [
            (SmallRows::Rates, vec![72_usize, 24]),
            (SmallRows::One, vec![128]),
            (SmallRows::One, vec![512]),
        ] {
            let kernel = nano_small_rows(target, of).unwrap();
            let program = modules
                .load(&card, &kernel.descriptor, &kernel.image)
                .unwrap();
            println!("{of:?} {} registers", program.attributes().registers);
            // The file's blocks: a scale in FP16 and 32 codes.
            let banks: Vec<Vec<u8>> = matrices
                .iter()
                .map(|rows| {
                    let block = |_| {
                        let scale = f32_to_fp16(1e-3 * (1.5 + noise(&mut seed)));
                        let mut block = scale.to_le_bytes().to_vec();
                        block.extend((0..32).map(|_| (42. * noise(&mut seed)) as i8 as u8));
                        block
                    };
                    (0..rows * WIDTH / 32).flat_map(block).collect()
                })
                .collect();
            let weights: Vec<_> = banks
                .iter()
                .map(|bank| {
                    let buffer = card.alloc(bank.len()).unwrap();
                    buffer.write(bank).unwrap();
                    buffer
                })
                .collect();
            let outs: Vec<_> = matrices
                .iter()
                .map(|rows| card.alloc(4 * rows * TOKENS).unwrap())
                .collect();
            let give = |rows: &[f32]| {
                let bytes: Vec<_> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
                input.view(0, bytes.len()).unwrap().write(&bytes).unwrap();
            };
            let launch = |tokens: usize| {
                let first = [matrices[0], tokens].map(|n| n as u32);
                let views = [
                    weights[0].len(),
                    tokens * TOKEN_ROW as usize,
                    4 * matrices[0] * tokens,
                ];
                let grid = nano_small_rows_grid(target, of, first, views).unwrap();
                let mut args = vec![Arg::Ptr(&weights[0]), Arg::Ptr(&input), Arg::Ptr(&outs[0])];
                args.extend(first.map(Arg::U32));
                if let Some(rows) = matrices.get(1) {
                    args.extend([Arg::Ptr(&weights[1]), Arg::Ptr(&outs[1])]);
                    args.extend([*rows as u32, 0].map(Arg::U32));
                }
                program.launch(&grid, &args, None).unwrap();
            };
            // The outputs of a pass, those of a token of every matrix side by side.
            let run = |tokens: usize| {
                for out in &outs {
                    out.view(0, out.len()).unwrap().fill(0x5a).unwrap();
                }
                launch(tokens);
                let planes: Vec<Vec<u8>> = outs
                    .iter()
                    .zip(&matrices)
                    .map(|(out, rows)| {
                        let mut raw = vec![0; out.len()];
                        out.read(&mut raw).unwrap();
                        let behind = raw.split_off(4 * rows * tokens);
                        assert!(behind.iter().all(|byte| *byte == 0x5a), "{tokens} tokens");
                        raw
                    })
                    .collect();
                (0..tokens)
                    .map(|token| {
                        let own = planes.iter().zip(&matrices);
                        own.flat_map(|(plane, rows)| &plane[4 * rows * token..][..4 * rows])
                            .copied()
                            .collect()
                    })
                    .collect::<Vec<Vec<u8>>>()
            };
            give(&rows);
            let whole = run(TOKENS);
            let file = banks.concat();
            let (mut off, mut size) = (0., 0.);
            for token in (0..TOKENS).step_by(97) {
                for (row, weights) in file.chunks(PACKED_ROW as usize).enumerate().step_by(5) {
                    let blocks = weights.chunks(PACKED as usize);
                    let columns = rows[token * WIDTH..][..WIDTH].chunks(32);
                    let exact: f64 = blocks
                        .zip(columns)
                        .map(|(block, columns)| {
                            let scale = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                            let pairs = block[2..].iter().zip(columns);
                            let sum: f64 = pairs
                                .map(|(code, x)| {
                                    f64::from(*code as i8) * f64::from(fp16_to_f32(f32_to_fp16(*x)))
                                })
                                .sum();
                            sum * f64::from(scale)
                        })
                        .sum();
                    let found = whole[token][4 * row..][..4].try_into().unwrap();
                    off += (f64::from(f32::from_le_bytes(found)) - exact).powi(2);
                    size += exact * exact;
                }
            }
            let off = (off / size).sqrt();
            println!("off by {:.5} % of the exact outputs", 100. * off);
            assert!(off < 1e-4);
            for tokens in [1, 2, 33, 129, 1000] {
                assert!(run(tokens) == whole[..tokens], "{tokens} tokens");
            }
            for token in [1, 31, 64, 127, 2047] {
                give(&rows[token * WIDTH..][..WIDTH]);
                assert!(run(1)[0] == whole[token], "token {token} alone");
            }
            let kept = [(70, 9), (200, 3071)].map(|(token, column)| {
                let at = token * WIDTH + column;
                (
                    at,
                    std::mem::replace(&mut rows[at], if token == 70 { 1e6 } else { f32::NAN }),
                )
            });
            give(&rows);
            for (token, found) in run(300).into_iter().enumerate() {
                if [70, 200].contains(&token) {
                    let words = found.as_chunks::<4>().0.iter();
                    let lost = words.filter(|b| !f32::from_le_bytes(**b).is_finite());
                    assert_eq!(lost.count(), found.len() / 4, "token {token}");
                } else {
                    assert!(found == whole[token], "token {token}");
                }
            }
            for (at, value) in kept {
                rows[at] = value;
            }
            give(&rows);
            let mut times: Vec<_> = (0..9)
                .map(|_| {
                    card.synchronize().unwrap();
                    let from = Instant::now();
                    launch(TOKENS);
                    card.synchronize().unwrap();
                    from.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "{TOKENS} tokens in {:.3} ms, the launch and the wait with them",
                times[4]
            );
        }
    }
}
