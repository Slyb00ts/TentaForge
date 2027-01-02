// =============================================================================
// File: experts.rs
// Description: The BF16 products of Nano's MXFP4 experts as text, their tiles, their scales and the bound of their sums.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::bf16::tests::experts
// =============================================================================

use super::*;
use crate::emitter::kernels::nemochonk::bf16::experts::*;

#[test]
fn a_tile_names_its_matrix_its_rows_and_its_lines() {
    let jobs: Vec<(usize, usize)> = [(7, 33), (2, 1), (511, 5)]
        .into_iter()
        .flat_map(|(matrix, rows)| (0..rows).map(move |row| (matrix, 3 * row + matrix)))
        .collect();
    for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
        let [rows, columns] = expert.shape().map(|n| n as usize);
        assert_eq!(expert.bytes(), rows * columns / 32 * 17);
        let sizes = [
            512 * expert.bytes(),
            2 * columns * 524,
            expert.line() * jobs.len(),
        ];
        assert_eq!(tile_count(&jobs), 4);
        let mut tiles = vec![0; 4 * TILE_BYTES];
        let grid = expert.address(&jobs, sizes, &mut tiles).unwrap();
        assert_eq!(grid.grid, [rows as u32 / 256, 4, 1]);
        assert_eq!(grid.block, [32, 4, 1]);
        let (words, rest) = tiles.as_chunks::<4>();
        assert!(rest.is_empty());
        let words: Vec<usize> = words
            .iter()
            .map(|b| u32::from_le_bytes(*b) as usize)
            .collect();
        let mut named = Vec::new();
        for tile in words.chunks(TILE_BYTES / 4) {
            let (head, rows) = tile.split_at(4);
            assert_eq!([head[2], head[3]], [named.len(), 0]);
            named.extend(rows[..head[1]].iter().map(|&row| (head[0], row)));
            // the places behind the last row repeat it, so that no lane reads past the rows
            assert!(rows[head[1]..].iter().all(|&row| row == rows[head[1] - 1]));
        }
        assert_eq!(named, jobs);
        for i in 0..3 {
            let mut short = sizes;
            short[i] -= 1;
            let mut kept = vec![9; tiles.len()];
            assert!(expert.address(&jobs, short, &mut kept).is_none());
            assert!(kept.iter().all(|&b| b == 9));
        }
        assert!(expert.address(&jobs, sizes, &mut tiles[1..]).is_none());
        assert!(expert.address(&[], sizes, &mut []).is_none());
        assert!(expert.grid(65_535).is_some() && expert.grid(65_536).is_none());
    }
}

/// A descriptor names matrices and rows in 32 bits. A job past them is refused before a byte of any tile changes, also where the views
/// would hold it, and the last one that they name is taken.
#[test]
fn a_job_past_32_bits_is_refused_before_a_tile_is_written() {
    let last = u32::MAX as usize;
    let views = [usize::MAX; 3];
    for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
        for jobs in [
            vec![(last + 1, 0)],
            vec![(0, last + 1)],
            vec![(0, 0), (last + 1, 0)],
            vec![(0, 0), (1, last + 1)],
            vec![(0, 0), (0, last + 1)],
        ] {
            let mut kept = vec![9; tile_count(&jobs) * TILE_BYTES];
            let refused = expert.address(&jobs, views, &mut kept).is_none();
            assert!(refused, "{expert:?} {jobs:?}");
            assert!(kept.iter().all(|&b| b == 9), "{expert:?} {jobs:?}");
        }
        let mut tile = vec![9; TILE_BYTES];
        assert!(expert.address(&[(last, last)], views, &mut tile).is_some());
        assert_eq!(tile[..4], [255; 4]);
        assert!(tile[16..].iter().all(|&b| b == 255));
    }
}

/// The largest scale is the last whose worst row stays below the end of FP32, in whole numbers: six times the columns times the largest
/// rounded value. That is 9/16 and 3/4 of the end. The errors of a sum add less than four parts in 100,000 and a few of the
/// least FP32 values, which `the_sums_of_a_block_keep_the_bound` takes from the bound.
#[test]
fn the_largest_scale_is_the_last_without_an_overflow() {
    for (expert, largest, share) in [
        (ExpertMatrix::Up, 64, 0.5625),
        (ExpertMatrix::Down, 8, 0.75),
    ] {
        let [_, columns] = expert.shape();
        let most = |code: u8| f64::from(6 * columns) * 2f64.powi(largest + i32::from(code) - 127);
        let (limit, end) = (expert.most_scale(), 2f64.powi(128));
        assert_eq!(most(limit), share * end);
        let lost = 520. * 2f64.powi(-149);
        assert!(most(limit) * 1.00004 + lost < end && most(limit + 1) > end);
        assert!(expert.takes(&[0, 1, limit]) && expert.takes(&[]));
        assert!(!expert.takes(&[0, limit + 1]) && !expert.takes(&[255]));
        // what the unit itself holds: twice a digit and the lift, over a block
        assert!(32. * 12. * 2f64.powi(7 + largest) < end);
    }
}

/// Two products of the unit a block and one rounding behind each keep the error under the bound of the decision, if an instruction
/// loses at most the last place of its largest magnitude for each term and for its result.
#[test]
fn the_sums_of_a_block_keep_the_bound() {
    for target in Target::ALL {
        for expert in [ExpertMatrix::Up, ExpertMatrix::Down] {
            let [rows, columns] = expert.shape();
            let units = f64::from(2 * 34 + columns / 32);
            let units = units / (1. - units * 2f64.powi(-24));
            let bound = 2 * columns / 16 + k_slices(target, columns, rows);
            assert!(units <= f64::from(bound), "{target:?} {expert:?}");
            // what the largest scale leaves room for
            assert!(bound <= 520 && f64::from(bound) * 2f64.powi(-24) < 0.00004);
            // half of the least value for each block
            assert!(f64::from(columns / 32) / 2. <= f64::from(bound));
        }
    }
}

#[test]
fn a_block_is_decoded_once_for_the_rows_of_its_tile() {
    for target in Target::ALL {
        for (expert, lay) in FORMS {
            let kernel = nano_bf16_experts(target, expert, lay).unwrap();
            let text = kernel.image.text();
            let bounds = &kernel.descriptor.bounds;
            assert_eq!(bounds.exact_block, Some([32, 4, 1]));
            assert_eq!((bounds.static_shared_bytes, bounds.max_local_bytes), (0, 0));
            // no sum takes a subnormal number for zero; the model's function behind them is that of every exact product
            let (sums, _) = text.split_once("summed:").unwrap();
            assert!(!sums.contains(".ftz"));
            for eights in 1..=4 {
                let (_, rest) = text.split_once(&format!("turn_{eights}:")).unwrap();
                let (turn, _) = rest.split_once(&format!("turn_{eights};")).unwrap();
                let count = |op: &str| turn.matches(op).count();
                // four blocks of 64 matrix rows, each in two products and one addition
                assert_eq!(count("mma.sync.aligned.m16n8k16"), 4 * 4 * 2 * eights);
                assert_eq!(count("fma.rn.f32"), 4 * 4 * 4 * eights);
                assert_eq!(count("fma.rn.bf16x2"), 4 * 4 * eights);
                assert_eq!(count("max.u32"), 4 * 8);
                // the tables of the digits
                assert_eq!(count("0x40403f00"), 4 * 16);
            }
            let asks = text.contains("prefetch.global.L2");
            assert_eq!(asks, matches!(target, Target::Sm121a));
        }
        assert!(nano_bf16_experts(target, ExpertMatrix::Up, Lay::Columns).is_err());
    }
}
