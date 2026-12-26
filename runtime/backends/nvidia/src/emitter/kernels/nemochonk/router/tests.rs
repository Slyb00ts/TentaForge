// =============================================================================
// File: tests.rs
// Description: The router's scores on the FP16 units as text, and on a card against their definition in binary64.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::router
// =============================================================================

use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const BANK: usize = EXPERTS as usize * HALF_ROW;
const SCORES: usize = 4 * EXPERTS as usize;

#[test]
fn a_launch_reads_to_the_end_of_its_last_block() {
    for (tokens, blocks) in [(1, 1), (127, 1), (128, 1), (129, 2), (2048, 16)] {
        let views = [BANK, 128 * blocks * HALF_ROW, tokens * SCORES];
        let grid = nano_router_rows_grid(tokens, views).unwrap();
        assert_eq!((grid.grid, grid.block), ([8, blocks as u32, 1], [32, 4, 1]));
        for i in 0..3 {
            let mut short = views;
            short[i] -= 1;
            assert!(nano_router_rows_grid(tokens, short).is_none());
        }
    }
    assert!(nano_router_rows_grid(0, [usize::MAX; 3]).is_none());
}

#[test]
fn a_stage_is_multiplied_while_the_next_one_fills() {
    for target in TARGETS {
        let kernel = nano_router_rows(target).unwrap();
        let bounds = &kernel.descriptor.bounds;
        assert_eq!(bounds.exact_block, Some([32, 4, 1]));
        assert_eq!(
            (bounds.static_shared_bytes, bounds.max_local_bytes),
            (49_152, 0)
        );
        let (start, turns) = kernel.image.text().split_once("next_turn:").unwrap();
        let (turn, end) = turns.split_once("bra next_turn;").unwrap();
        let count = |op: &str| [start, turn, end].map(|part| part.matches(op).count());
        // 64 columns, sixteen a product, of 32 experts by 64 tokens a warp, in either stage.
        assert_eq!(
            count("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
            [0, 128, 0]
        );
        assert_eq!(count("cp.async.cg.shared.global"), [8, 16, 0]);
        assert_eq!(count("cvt.rn.f16.f32"), [32, 64, 0]);
        assert_eq!(count("st.global.f32"), [0, 0, 64]);
    }
}

/// Hardware run. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver, ModuleMap};
    use std::time::Instant;
    use tenta_quant::{f32_to_fp16, fp16_to_f32};

    const TOKENS: usize = 2048;

    fn noise(seed: &mut u32) -> f32 {
        let mut one = || {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        2. * (one() + one() + one())
    }

    /// The scores are near the products of the BF16 weights and the FP16 rows, a token has the same bits alone and in every
    /// place of a pass, a pass stores nothing behind its last token, and a value without a number stays in its row.
    #[test]
    #[ignore = "opens card 0"]
    fn the_scores_of_a_prompt_row_are_its_own_on_a_card() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let kernel = nano_router_rows(target).unwrap();
        let router = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        println!("{} registers", router.attributes().registers);
        let mut seed = 30;
        let width = COLUMNS as usize;
        let weights: Vec<u32> = (0..EXPERTS as usize * width)
            .map(|_| (0.02 * noise(&mut seed)).to_bits() & 0xffff_0000)
            .collect();
        let rows: Vec<u16> = (0..TOKENS * width)
            .map(|_| f32_to_fp16(noise(&mut seed)))
            .collect();
        let bank = card.alloc(BANK).unwrap();
        let bytes: Vec<_> = weights
            .iter()
            .flat_map(|w| ((w >> 16) as u16).to_le_bytes())
            .collect();
        bank.write(&bytes).unwrap();
        let input = card.alloc(TOKENS * HALF_ROW).unwrap();
        let out = card.alloc(TOKENS * SCORES).unwrap();
        let give = |rows: &[u16]| {
            let bytes: Vec<_> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            input.view(0, bytes.len()).unwrap().write(&bytes).unwrap();
        };
        let run = |tokens: usize| {
            out.view(0, out.len()).unwrap().fill(0x5a).unwrap();
            let grid = nano_router_rows_grid(tokens, [bank.len(), input.len(), out.len()]).unwrap();
            let args = [
                Arg::Ptr(&bank),
                Arg::Ptr(&input),
                Arg::Ptr(&out),
                Arg::U32(tokens as u32),
            ];
            router.launch(&grid, &args, None).unwrap();
            let mut raw = vec![0; out.len()];
            out.read(&mut raw).unwrap();
            let (stored, rest) = raw.split_at(tokens * SCORES);
            assert!(
                rest.iter().all(|byte| *byte == 0x5a),
                "{tokens} tokens store behind them"
            );
            stored.to_vec()
        };
        give(&rows);
        let whole = run(TOKENS);
        let (mut off, mut size) = (0., 0.);
        for token in (0..TOKENS).step_by(97) {
            for expert in (0..EXPERTS as usize).step_by(7) {
                let pairs = weights[expert * width..][..width]
                    .iter()
                    .zip(&rows[token * width..]);
                let exact: f64 = pairs
                    .map(|(w, x)| f64::from(f32::from_bits(*w)) * f64::from(fp16_to_f32(*x)))
                    .sum();
                let at = token * SCORES + 4 * expert;
                let found = f32::from_le_bytes(whole[at..at + 4].try_into().unwrap());
                off += (f64::from(found) - exact).powi(2);
                size += exact * exact;
            }
        }
        let off = (off / size).sqrt();
        println!("off by {:.4} % of the exact scores", 100. * off);
        assert!(off < 1e-3);
        for tokens in [1, 2, 63, 129, 1000] {
            assert!(run(tokens) == whole[..tokens * SCORES], "{tokens} tokens");
        }
        for token in [1, 64, 127, 700, 2047] {
            give(&rows[token * width..][..width]);
            assert!(
                run(1) == whole[token * SCORES..][..SCORES],
                "token {token} alone"
            );
        }
        let mut broken = rows.clone();
        broken[70 * width + 9] = 0x7e00;
        broken[200 * width + 3071] = 0x7c00;
        give(&broken);
        let found = run(300);
        for token in 0..300 {
            let own = token * SCORES..(token + 1) * SCORES;
            let numbers = found[own.clone()].as_chunks::<4>().0.iter();
            let lost = numbers
                .map(|b| f32::from_le_bytes(*b))
                .all(|v| !v.is_finite());
            assert_eq!(lost, [70, 200].contains(&token), "token {token}");
            assert!(lost || found[own.clone()] == whole[own], "token {token}");
        }
        give(&rows);
        let mut times: Vec<_> = (0..9)
            .map(|_| {
                let grid =
                    nano_router_rows_grid(TOKENS, [bank.len(), input.len(), out.len()]).unwrap();
                let args = [
                    Arg::Ptr(&bank),
                    Arg::Ptr(&input),
                    Arg::Ptr(&out),
                    Arg::U32(TOKENS as u32),
                ];
                card.synchronize().unwrap();
                let from = Instant::now();
                router.launch(&grid, &args, None).unwrap();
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
