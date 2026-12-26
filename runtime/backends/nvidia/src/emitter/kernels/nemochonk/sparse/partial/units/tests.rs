// =============================================================================
// File: tests.rs
// Description: The attention of a prompt row on the FP16 units as text, and on a card against its definition in binary64.
// Example: cargo test -p tenta-backend-nvidia --features nvidia sparse::partial::units
// =============================================================================

use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];

#[test]
fn a_block_owns_a_row() {
    let room = [usize::MAX; 6];
    let lanes = [[33, 40, 0, 0], [2048, 5000, 33, 32], [1, 1, 0, 1056]];
    let grid = nano_row_attend_grid(&lanes, [7, 4096], room).unwrap();
    assert_eq!((grid.grid, grid.block), ([3, 1, 1], [32, 2, 1]));
    assert!(nano_row_attend_grid(&lanes[1..], [7, 4096], room).is_none());
    let exact = [5000 * 256, 5000 * 256, 10 * 16384, 4 * 2081, 48, 10 * 16384];
    assert!(nano_row_attend_grid(&lanes, [7, 4096], exact).is_some());
    for i in 0..exact.len() {
        let mut short = exact;
        short[i] -= 1;
        assert!(nano_row_attend_grid(&lanes, [7, 4096], short).is_none());
    }
}

#[test]
fn a_turn_scores_and_adds_on_the_unit() {
    for target in TARGETS {
        let kernel = nano_row_attend(target).unwrap();
        let bounds = &kernel.descriptor.bounds;
        assert_eq!(bounds.exact_block, Some([32, 2, 1]));
        assert_eq!(
            (bounds.static_shared_bytes, bounds.max_local_bytes),
            (2176, 0)
        );
        let (start, turns) = kernel.image.text().split_once("next_turn:").unwrap();
        let (turn, end) = turns.split_once("bra next_turn;").unwrap();
        let count = |part: &str, op: &str| part.matches(op).count();
        // 64 positions of sixteen heads: the scores of half of them, and half of the columns of all.
        let unit = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
        assert_eq!(
            [start, turn, end].map(|part| count(part, unit)),
            [0, 128, 0]
        );
        assert_eq!(count(turn, "st.global"), 0);
        assert_eq!(count(end, "st.global.v4.f32"), 16);
        // Only the GB10 has an instruction that widens a code.
        let widened = if target == Target::Sm121a { 256 } else { 0 };
        assert_eq!(count(turn, "cvt.rn.f16x2.e4m3x2"), widened);
    }
}

/// The FP32 value of an E4M3 code that is a number.
fn value(code: u8) -> f32 {
    let bits = u32::from(code & 0x80) << 24 | u32::from(code & 0x7f) << 20;
    f32::from_bits(bits) * 2f32.powi(120)
}

/// The FP16 value that `halves` gives a code without the GB10's instruction.
#[test]
fn the_bits_of_a_code_are_a_256th_of_it() {
    for code in (0..=u8::MAX).filter(|code| code & 0x7f != 0x7f) {
        let two = u32::from(code) << 8;
        let half = ((two & 0x7f00) >> 1 | two & 0x8000) as u16;
        let [sign, exponent, rest] = [half >> 15, half >> 10 & 31, half & 1023].map(f32::from);
        let size = if exponent == 0. {
            rest * 2f32.powi(-24)
        } else {
            (1024. + rest) * 2f32.powi(exponent as i32 - 25)
        };
        let half = if sign == 1. { -size } else { size };
        assert_eq!(half.to_bits(), (value(code) / 256.).to_bits(), "{code}");
    }
}

/// Hardware run. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, ModuleMap};
    use std::sync::Arc;
    use std::time::Instant;

    const CAPACITY: usize = 4096 + 16;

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

    /// Numbers around zero, three of four below one.
    fn noise() -> impl FnMut() -> f32 {
        let mut seed = 142_u32;
        move || {
            let mut one = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
            };
            2. * (one() + one() + one())
        }
    }

    /// The code nearest to a value.
    fn coded(value: f32) -> u8 {
        let size = value.abs();
        let code = (0..0x7f_u8).min_by(|a, b| {
            let far = |code: u8| (super::value(code) - size).abs();
            far(*a).total_cmp(&far(*b))
        });
        code.unwrap() | if value < 0. { 0x80 } else { 0 }
    }

    /// A row's answer in binary64 from the queries, the codes and its places.
    fn defined(queries: &[f32], planes: &[Vec<u8>; 2], places: &[u32]) -> Vec<f64> {
        let line = |plane: &'_ [u8], place: u32| -> Vec<f64> {
            let codes = &plane[256 * place as usize..][..256];
            codes.iter().map(|code| f64::from(value(*code))).collect()
        };
        let keys: Vec<_> = places.iter().map(|p| line(&planes[0], *p)).collect();
        let values: Vec<_> = places.iter().map(|p| line(&planes[1], *p)).collect();
        let heads = queries.as_chunks::<256>().0.iter().flat_map(|query| {
            let score = |key: &Vec<f64>| {
                let pairs = query.iter().zip(key);
                pairs.map(|(q, k)| f64::from(*q) * k).sum::<f64>() / 16.
            };
            let scores: Vec<_> = keys.iter().map(score).collect();
            let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let shares: Vec<_> = scores.iter().map(|s| (s - best).exp()).collect();
            let mass: f64 = shares.iter().sum();
            let sum = |column: usize| {
                let parts = shares
                    .iter()
                    .zip(&values)
                    .map(|(share, v)| share * v[column]);
                parts.sum::<f64>() / mass
            };
            (0..256).map(sum).collect::<Vec<_>>()
        });
        heads.collect()
    }

    /// Every row of a group is near its definition, has the same bits alone, and raises its own word only.
    #[test]
    #[ignore = "opens card 0"]
    fn a_prompt_row_attends_as_defined_on_a_card() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let kernel = nano_row_attend(target).unwrap();
        let program = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        let mut noise = noise();
        let planes: [Vec<u8>; 2] =
            [(); 2].map(|()| (0..256 * CAPACITY).map(|_| coded(noise())).collect());
        // A block of the pool holds both planes of its sixteen positions.
        let pool: Vec<u8> = planes[0]
            .chunks(4096)
            .zip(planes[1].chunks(4096))
            .flat_map(|(keys, values)| [keys, values].concat())
            .collect();
        let pool: Vec<u32> = pool
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let pool = buffer(&card, &pool);
        let mut list: Vec<u32> = (0..2048).collect();
        list.extend((0..CAPACITY as u32).filter(|p| p % 2 == 0).take(2048));
        let mut lanes: Vec<[u32; 4]> = [1, 2, 31, 32, 33, 63, 64, 65, 100, 777, 2047, 2048]
            .map(|n| [n, n, 0, 0])
            .to_vec();
        lanes.push([2048, CAPACITY as u32, 2048, 0]);
        let placed = |lanes: &[[u32; 4]]| {
            let mut records = 0;
            let mut lanes = lanes.to_vec();
            for lane in &mut lanes {
                lane[3] = records;
                records += 16 * lane[0].div_ceil(32);
            }
            lanes
        };
        let queries: Vec<f32> = (0..4096 * lanes.len()).map(|_| 2. * noise()).collect();
        let listed = buffer(&card, &list);
        let run = |lanes: &[[u32; 4]], queries: &[f32]| {
            let lanes = placed(lanes);
            let bits: Vec<u32> = queries.iter().map(|q| q.to_bits()).collect();
            let queries = buffer(&card, &[&[0; 4096], &bits[..]].concat());
            let table = buffer(&card, lanes.as_flattened());
            let out = buffer(&card, &vec![7; 4096 * (lanes.len() + 1)]);
            let raised = buffer(&card, &vec![0; lanes.len()]);
            let [keys, values] = [0, 4096].map(|at| pool.view(at, pool.len() - at).unwrap());
            let sizes = [keys.len(), values.len()];
            let rest = [&queries, &listed, &table, &out].map(DeviceBuffer::len);
            let sizes = [sizes[0], sizes[1], rest[0], rest[1], rest[2], rest[3]];
            let grid = nano_row_attend_grid(&lanes, [1, 8192], sizes).unwrap();
            let [first, block] = [1, 8192].map(Arg::U32);
            let [q, l, t, o, r] = [&queries, &listed, &table, &out, &raised].map(Arg::Ptr);
            let args = [
                Arg::View(&keys),
                Arg::View(&values),
                q,
                l,
                t,
                o,
                r,
                first,
                block,
            ];
            program.launch(&grid, &args, None).unwrap();
            card.synchronize().unwrap();
            let out = words(&out);
            assert!(out[..4096].iter().all(|v| *v == 7));
            (out[4096..].to_vec(), words(&raised))
        };
        let group = run(&lanes, &queries);
        assert!(group.1.iter().all(|word| *word == 0));
        for (i, lane) in lanes.iter().enumerate() {
            let own = 4096 * i..4096 * (i + 1);
            let places = &list[lane[2] as usize..][..lane[0] as usize];
            let exact = defined(&queries[own.clone()], &planes, places);
            let [mut off, mut size] = [0.; 2];
            for (found, exact) in group.0[own.clone()].iter().zip(&exact) {
                off += (f64::from(f32::from_bits(*found)) - exact).powi(2);
                size += exact * exact;
            }
            let off = (off / size).sqrt();
            println!("{} positions: off by {:.4} %", lane[0], 100. * off);
            assert!(off < 1e-3, "row {i}");
            let alone = run(&[*lane], &queries[own.clone()]);
            assert!(alone == (group.0[own].to_vec(), vec![0]), "row {i}");
        }
        // A position past what the row may read, and a query without a number.
        for (visible, raised) in [(50, 0), (49, 1)] {
            assert_eq!(run(&[[20, visible, 30, 0]], &queries[..4096]).1, [raised]);
        }
        for broken in [f32::NAN, f32::INFINITY, 1e6] {
            let mut some = queries.clone();
            some[4096 * 4 + 2077] = broken;
            let found = run(&lanes, &some);
            for (i, word) in found.1.iter().enumerate() {
                assert_eq!(*word, u32::from(i == 4), "row {i}");
                let own = 4096 * i..4096 * (i + 1);
                assert!(i == 4 || found.0[own.clone()] == group.0[own], "row {i}");
            }
        }
        // What a pass of 2,048 rows takes, over its first positions and over picked ones.
        for (name, first, visible) in [("first", 0, 2048), ("picked", 2048, CAPACITY as u32)] {
            let rows = 2048;
            let lanes = placed(&vec![[2048, visible, first, 0]; rows]);
            let queries = buffer(&card, &vec![1f32.to_bits(); 4096 * rows]);
            let table = buffer(&card, lanes.as_flattened());
            let out = buffer(&card, &vec![0; 4096 * rows]);
            let raised = buffer(&card, &vec![0; rows]);
            let [keys, values] = [0, 4096].map(|at| pool.view(at, pool.len() - at).unwrap());
            let rest = [&queries, &listed, &table, &out].map(DeviceBuffer::len);
            let sizes = [keys.len(), values.len(), rest[0], rest[1], rest[2], rest[3]];
            let grid = nano_row_attend_grid(&lanes, [0, 8192], sizes).unwrap();
            let [first, block] = [0, 8192].map(Arg::U32);
            let [q, l, t, o, r] = [&queries, &listed, &table, &out, &raised].map(Arg::Ptr);
            let args = [
                Arg::View(&keys),
                Arg::View(&values),
                q,
                l,
                t,
                o,
                r,
                first,
                block,
            ];
            let mut least = f64::INFINITY;
            for _ in 0..12 {
                let from = Instant::now();
                program.launch(&grid, &args, None).unwrap();
                card.synchronize().unwrap();
                least = least.min(from.elapsed().as_secs_f64());
            }
            println!(
                "{name}: {:.3} ms for {rows} rows of 2,048 positions",
                1e3 * least
            );
        }
    }
}
