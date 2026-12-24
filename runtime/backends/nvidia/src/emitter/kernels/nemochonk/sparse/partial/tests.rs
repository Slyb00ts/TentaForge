// =============================================================================
// File: tests.rs
// Description: The partial sums of a prompt block as text, and on a card against the one-warp program.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::sparse::partial
// =============================================================================

use super::whole::{TILE_PEAKS, TILE_SCORES, nano_row_grids, nano_row_scores, nano_row_sums};
use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];

#[test]
fn a_row_is_scored_by_tiles_and_summed_by_one_block() {
    let room = [usize::MAX; 8];
    let lanes = [[33, 40, 0, 0], [2048, 5000, 33, 32], [1, 1, 0, 1056]];
    let [scores, sums] = nano_row_grids(&lanes, [7, 4096], room).unwrap();
    assert_eq!((scores.grid, scores.block), ([64, 3, 1], [32, 2, 1]));
    assert_eq!((sums.grid, sums.block), ([3, 1, 1], [32, 4, 1]));
    assert!(nano_row_grids(&lanes[1..], [7, 4096], room).is_none());
    let exact = [
        5000 * 256,
        5000 * 256,
        10 * 16384,
        4 * 2081,
        48,
        67 * TILE_SCORES,
        67 * TILE_PEAKS,
        10 * 16384,
    ];
    assert!(nano_row_grids(&lanes, [7, 4096], exact).is_some());
    for i in 0..exact.len() {
        let mut short = exact;
        short[i] -= 1;
        assert!(nano_row_grids(&lanes, [7, 4096], short).is_none());
    }
}

#[test]
fn the_sums_of_a_row_leave_its_block_once() {
    for target in TARGETS {
        let [scores, sums] = [nano_row_scores(target), nano_row_sums(target)].map(Result::unwrap);
        for (kernel, warps, shared) in [(&scores, 2, 8192), (&sums, 4, 24576)] {
            let bounds = &kernel.descriptor.bounds;
            assert_eq!(bounds.exact_block, Some([32, warps, 1]));
            assert_eq!(
                (bounds.static_shared_bytes, bounds.max_local_bytes),
                (shared, 0)
            );
        }
        let count = |part: &str, op: &str| part.matches(op).count();
        let text = scores.image.text();
        // A score and a peak a head, and no sum.
        assert_eq!(count(text, "st.global.f32"), 2 * 8);
        let (start, tiles) = sums.image.text().split_once("next_tile:").unwrap();
        let (tile, end) = tiles.split_once("bra next_tile;").unwrap();
        // The next tile is on its way before the block works on its own.
        assert_eq!([start, tile].map(|part| count(part, "cp.async.cg")), [4, 4]);
        assert!(tile.find("cp.async.cg").unwrap() < tile.find("four_positions:").unwrap());
        assert_eq!([start, tile].map(|part| count(part, "st.global")), [0, 0]);
        assert_eq!(count(end, "st.global.f32"), 32);
        assert_eq!(count(end, "st.global.b32"), 1);
    }
}

/// The slots of the lanes and the meetings of their sums, as the program orders them, against those of `nano_partial`.
#[test]
fn a_lane_ends_with_the_score_of_its_position() {
    let part = |lane: u32, position: u32| {
        let mixed = (lane * 32 + position).wrapping_mul(0x9E37_79B1);
        ((mixed >> 8) as f32 / (1 << 23) as f32 - 1.)
            * if lane.is_multiple_of(3) { 4096. } else { 1. }
    };
    let mut held: Vec<Vec<f32>> = (0..32)
        .map(|lane| {
            (0..32)
                .map(|slot| part(reversed(lane), slot ^ lane))
                .collect()
        })
        .collect();
    for distance in [1, 2, 4, 8, 16] {
        held = (0..32)
            .map(|lane: usize| {
                let [own, other] =
                    [&held[lane], &held[lane ^ distance]].map(|v| v.as_chunks::<2>().0);
                own.iter()
                    .zip(other)
                    .map(|(own, other)| own[0] + other[1])
                    .collect()
            })
            .collect();
    }
    for (position, found) in held.iter().enumerate() {
        let mut lanes: [f32; 32] = std::array::from_fn(|lane| part(lane as u32, position as u32));
        for distance in [16, 8, 4, 2, 1] {
            lanes = std::array::from_fn(|i| lanes[i] + lanes[i ^ distance]);
        }
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].to_bits(), lanes[0].to_bits(), "{position}");
    }
}

/// Hardware run. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::super::super::super::{nano_partial, nano_partial_grid};
    use super::super::super::{fold, fold_grid};
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, ModuleMap};
    use std::sync::Arc;

    fn buffer(card: &Arc<Card>, words: &[u32]) -> DeviceBuffer {
        let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = card.alloc(bytes.len()).unwrap();
        buffer.write(&bytes).unwrap();
        buffer
    }

    fn words(buffer: &DeviceBuffer) -> Vec<u32> {
        let mut bytes = vec![0; buffer.len()];
        buffer.read(&mut bytes).unwrap();
        let words = bytes.as_chunks::<4>().0;
        words.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }

    /// The FP8 planes, the lists, the lanes and the queries of a group of 69 rows.
    fn inputs(card: &Arc<Card>) -> ([DeviceBuffer; 2], Vec<u32>, Vec<[u32; 4]>, Vec<u32>) {
        const CAPACITY: u32 = 4100;
        let mut seed = 142_u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        // Every code but the two that are no number, which the cache never holds.
        let mut plane = || {
            let codes = (0..64 * CAPACITY).map(|_| {
                let code = noise();
                let numbers = code & 0x7f7f_7f7f;
                let last = numbers & (numbers >> 1) & (numbers >> 2) & (numbers >> 3);
                let full = last & (last >> 3) & 0x0101_0101;
                (code | code << 24) & !full
            });
            buffer(card, &codes.collect::<Vec<_>>())
        };
        let planes = [plane(), plane()];
        // Prefixes of every length to two tiles, some longer ones, and chosen positions behind the shared list.
        let mut list: Vec<u32> = (0..2048).collect();
        let mut chosen: Vec<u32> = (0..CAPACITY)
            .filter(|p| p % 2 == 0 || p % 97 == 5)
            .collect();
        chosen.truncate(2048);
        list.extend(&chosen);
        let mut lanes: Vec<[u32; 4]> = (1..=64).map(|n| [n, n, 0, 0]).collect();
        lanes.extend([100, 777, 2047, 2048].map(|n| [n, n, 0, 0]));
        lanes.push([2048, CAPACITY, 2048, 0]);
        let mut queries: Vec<u32> = (0..4096 * lanes.len())
            .map(|_| ((noise() as f32 / (1 << 23) as f32 - 1.) * 3.).to_bits())
            .collect();
        // One head whose queries are large enough that a new peak leaves nothing of the sums before it.
        for q in &mut queries[4096 * 65 + 256..][..256] {
            *q = (f32::from_bits(*q) * 1e3).to_bits();
        }
        (planes, list, lanes, queries)
    }

    /// The lanes with the first record of each, and the records of all.
    fn placed(lanes: &[[u32; 4]]) -> (Vec<[u32; 4]>, usize) {
        let mut records = 0;
        let mut lanes = lanes.to_vec();
        for lane in &mut lanes {
            lane[3] = records;
            records += 16 * lane[0].div_ceil(32);
        }
        (lanes, records as usize)
    }

    /// The rows of a group, and each alone, against the records and the folds of a pass of one row.
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_has_the_bits_of_its_records_and_folds_on_a_card() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.unwrap();
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let one = [load(nano_partial(target, false)), load(fold(target))];
        let rows = [load(nano_row_scores(target)), load(nano_row_sums(target))];
        let (planes, list, lanes, queries) = inputs(&card);
        let list = buffer(&card, &list);
        // The finished rows, and the word that a refused value raises. The rows start behind an empty one.
        let run = |many: bool, lanes: &[[u32; 4]], queries: &[u32]| {
            let (lanes, records) = placed(lanes);
            let queries = buffer(&card, &[&[0; 4096], queries].concat());
            let table = buffer(&card, lanes.as_flattened());
            let out = buffer(&card, &vec![7; 4096 * (lanes.len() + 1)]);
            let raised = buffer(&card, &vec![0; lanes.len()]);
            let [keys, values] = &planes;
            // Contiguous rows of 256 bytes are blocks that follow each other.
            let [first, block] = [1, 4096].map(Arg::U32);
            let [last, flag] = [Arg::Ptr(&out), Arg::Ptr(&raised)];
            let whole = [keys, values, &queries, &list, &table].map(Arg::Ptr);
            let [k, v, q, l, t] = whole;
            if many {
                let scores = buffer(&card, &vec![0; records / 16 * TILE_SCORES / 4]);
                let peaks = buffer(&card, &vec![0; records / 16 * TILE_PEAKS / 4]);
                let views = [keys, values, &queries, &list, &table, &scores, &peaks, &out];
                let grids = nano_row_grids(&lanes, [1, 4096], views.map(DeviceBuffer::len));
                let [scored, summed] = grids.unwrap();
                let [s, p] = [&scores, &peaks].map(Arg::Ptr);
                let args = [k, q, l, t, s, p, first, block];
                rows[0].launch(&scored, &args, None).unwrap();
                let args = [v, l, t, s, p, last, flag, first, block];
                rows[1].launch(&summed, &args, None).unwrap();
                card.synchronize().unwrap();
            } else {
                let sums = buffer(&card, &vec![0; 256 * records]);
                let marks = buffer(&card, &vec![0; 2 * records]);
                let slices = buffer(&card, &vec![0; 32 * lanes.len()]);
                let views = [keys, values, &queries, &list, &table, &sums, &marks];
                let grid =
                    nano_partial_grid(&lanes, [1, 4096], false, views.map(DeviceBuffer::len));
                let [s, m, slice] = [&sums, &marks, &slices].map(Arg::Ptr);
                let args = [k, v, q, l, t, s, m, first, block];
                one[0].launch(&grid.unwrap(), &args, None).unwrap();
                let views = [&sums, &marks, &table, &out, &slices];
                let grid = fold_grid(&lanes, 1, views.map(DeviceBuffer::len));
                let args = [s, m, t, last, slice, flag, first, Arg::U32(1)];
                one[1].launch(&grid.unwrap(), &args, None).unwrap();
                card.synchronize().unwrap();
            }
            let out = words(&out);
            assert!(out[..4096].iter().all(|v| *v == 7));
            (out[4096..].to_vec(), words(&raised))
        };
        let expected = run(false, &lanes, &queries);
        assert!(expected.1.iter().all(|word| *word == 0));
        assert!(expected.0.iter().all(|v| f32::from_bits(*v).is_finite()));
        assert!(run(true, &lanes, &queries) == expected, "a group");
        for (i, lane) in lanes.iter().enumerate() {
            let own = 4096 * i..4096 * (i + 1);
            let alone = run(true, &[*lane], &queries[own.clone()]);
            assert!(alone == (expected.0[own].to_vec(), vec![0]), "row {i}");
        }
        // A position past the row's prefix and a query without a number raise the word.
        for (visible, raised) in [(50, 0), (49, 1)] {
            let chosen = [20, visible, 30, 0];
            assert_eq!(run(true, &[chosen], &queries[..4096]).1, [raised]);
        }
        let mut broken = queries[..4096].to_vec();
        broken[256 * 9 + 77] = f32::NAN.to_bits();
        assert_eq!(run(true, &[lanes[39]], &broken).1, [1]);
        // Only that of its own row.
        let mut group = queries.clone();
        group[4096 * 40 + 77] = f32::NAN.to_bits();
        let found = run(true, &lanes, &group);
        for (i, word) in found.1.iter().enumerate() {
            assert_eq!(*word, u32::from(i == 40), "row {i}");
            let own = 4096 * i..4096 * (i + 1);
            assert!(
                i == 40 || found.0[own.clone()] == expected.0[own],
                "row {i}"
            );
        }
    }
}
