// =============================================================================
// File: tests.rs
// Description: The Nano index, selection and fold programs as text, and on a card against the host's definitions.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::sparse
// =============================================================================

use super::tops::{first_top, scored, tiled};
use super::units::{index_units, index_units_grid};
use super::*;

#[test]
fn every_program_builds_without_other_memory() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for build in [index_mean, index_norm, cache_rows, index_scan, fold] {
            let bounds = build(target).unwrap().descriptor.bounds;
            assert_eq!(bounds.max_local_bytes, 0);
            assert!(bounds.static_shared_bytes <= 1088);
        }
        let bounds = index_pick(target).unwrap().descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        assert!(
            bounds.static_shared_bytes
                <= if target == Target::Sm121a {
                    49_152
                } else {
                    1_088
                }
        );
        for scanned in SCAN_WIDTHS {
            let bounds = index_scan_for(target, scanned).unwrap().descriptor.bounds;
            assert_eq!([bounds.max_local_bytes, bounds.static_shared_bytes], [0; 2]);
        }
        // The bits of a million positions' tiles, the kept ones, and the scores that a row holds.
        let bounds = long_index_pick(target).unwrap().descriptor.bounds;
        assert_eq!([bounds.max_local_bytes, bounds.static_shared_bytes], [0; 2]);
        let shared = index_pick_grid(1, true).unwrap().dynamic_shared_bytes;
        assert_eq!(shared, 1_088 + 2 * 8_192 + 4_096 + 16 + 6 * 13_296);
        assert!(shared <= target.most_shared()[1]);
        let bounds = index_units(target).unwrap().descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        let queries = match target {
            Target::Sm86 | Target::Sm89 => 9_216,
            Target::Sm121a => 18_432,
        };
        assert_eq!(bounds.static_shared_bytes, 2 * 18_432 + queries);
        // The squares of the widest row, and what the lanes find in them.
        let bounds = index_mean_wide(target).unwrap().descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        assert_eq!(bounds.static_shared_bytes, 24_576 + 1_536);
    }
}

#[test]
fn index_scans_reject_bad_widths_and_cover_the_last_partial_group() {
    for width in [0, 3, 16] {
        assert!(index_scan_grid_for(11, 4097, width).is_none());
        assert!(index_scan_for(Target::Sm121a, width).is_err());
    }
    for width in SCAN_WIDTHS {
        let launch = index_scan_grid_for(11, 4097, width).unwrap();
        assert_eq!(launch.grid[1], 11u32.div_ceil(width));
        assert_eq!(launch.grid[0], 4097u32.div_ceil(SCAN_WARPS * WALKED));
    }
}

#[test]
fn a_launch_covers_every_row_and_position() {
    let grids = index_norm_grids(33, 3072).unwrap().map(|g| g.grid);
    assert_eq!(grids, [[2, 1, 1], [24, 33, 1]]);
    assert_eq!(index_mean_wide_grid(64, 3072).unwrap().grid, [64, 1, 1]);
    for (rows, width) in [(0, 128), (65, 128), (1, 64), (1, 200), (1, 3200)] {
        assert!(
            index_mean_wide_grid(rows, width).is_none(),
            "{rows} {width}"
        );
    }
    assert_eq!(cache_rows_grid(7).unwrap().grid, [5, 7, 1]);
    assert_eq!(index_scan_grid(9, 2049).unwrap().grid, [17, 2, 1]);
    assert_eq!(index_scan_grid_for(1, 2049, 1).unwrap().grid, [17, 1, 1]);
    assert_eq!(index_scan_grid_for(3, 2049, 4).unwrap().grid, [17, 1, 1]);
    for (target, blocks) in [(Target::Sm86, 3), (Target::Sm89, 3), (Target::Sm121a, 2)] {
        let grid = |rows, visible| index_units_grid(target, rows, visible);
        assert_eq!(grid(17, 1025).unwrap().grid, [blocks, 2, 1]);
        assert!(grid(0, 1).is_none() && grid(1, 0).is_none());
    }
    assert_eq!(index_pick_grid(3, false).unwrap().grid, [3, 1, 1]);
    assert!(index_norm_grids(0, 128).is_none() && index_norm_grids(1, 64).is_none());
    assert!(cache_rows_grid(0).is_none());
    assert!(cache_rows_grid(1 << 16).is_none() && index_pick_grid(0, true).is_none());
    assert!(index_scan_grid(0, 1).is_none() && index_scan_grid(1, 0).is_none());
    assert!(index_scan_grid(1, (1 << 20) + 1).is_none());
}

/// A row has tops from the first whole tile past the kept ones on, a word for each whole tile, behind a whole number of them.
#[test]
fn a_long_row_has_a_top_for_every_whole_tile() {
    for (visible, words) in [(1, 1), (32_783, 32_783), (32_784, 34_833), (32_785, 34_849)] {
        assert_eq!(scored(visible), words, "{visible}");
        assert_eq!(tiled(visible), words > visible);
    }
    assert_eq!(first_top(32_785), 32_800);
    assert_eq!(scored(1 << 20), (1 << 20) + (1 << 16));
    assert!((1..1 << 17).all(|n| scored(n) <= scored(n + 1)));
}

#[test]
fn a_fold_ends_inside_every_view() {
    let lanes = [[33, 40, 0, 0], [0, 0, 33, 32], [2048, 5000, 33, 32]];
    let records = 32 + 1024;
    let needs = [records * 1024, records * 8, 48, 5 * 16_384, 3 * 128];
    assert_eq!(fold_grid(&lanes, 2, needs).unwrap().grid, [16, 3, 1]);
    for short in 0..needs.len() {
        let mut sizes = needs;
        sizes[short] -= 1;
        assert!(fold_grid(&lanes, 2, sizes).is_none(), "{short}");
    }
}

/// The steps that [`power`] writes, on the host.
fn power_steps(x: f32, per: f64) -> f32 {
    let d = f64::from(x.max(-160.));
    let shifted = d.mul_add(per, SHIFT);
    let r = d.mul_add(per, SHIFT - shifted);
    let turn = shifted.to_bits();
    let power = f64::from_bits(POWERS[(turn % 32) as usize].wrapping_add(turn << 47));
    let [c3, c2, c1] = CUBIC.map(f64::from_bits);
    let low = r.mul_add(c1, 1.);
    ((r.mul_add(c3, c2)).mul_add(r * r, low) * power) as f32
}

#[test]
fn a_tile_weighs_what_the_host_library_says() {
    assert_eq!(power_steps(0., 1.).to_bits(), 1f32.to_bits());
    assert_eq!(power_steps(-1., 1.), 0.5);
    assert_eq!(power_steps(-149., 1.), f32::from_bits(1));
    assert_eq!(power_steps(-151., 1.), 0.);
    assert_eq!(power_steps(-f32::MAX, 1.), 0.);
    // The GNU library has these very steps. Another may round a value in 2^20 the other way.
    let step = 9973;
    let words = (0x8000_0000_u32..0xc316_0000).step_by(step);
    let count = words.len();
    let other = words
        .map(f32::from_bits)
        .filter(|&x| power_steps(x, 1.).to_bits() != x.exp2().to_bits())
        .count();
    if cfg!(all(target_os = "linux", target_env = "gnu")) {
        assert_eq!(other, 0);
    }
    assert!(other <= count / 1000, "{other} of {count}");
}

/// The router's sigmoid takes the exponential of any finite score, whose power [`power`] then holds below 2^129.
#[test]
fn the_exponential_is_what_the_host_library_says() {
    let step = 9973;
    let words = (0..0x7f80_0000_u32).chain(0x8000_0000..0xff80_0000);
    let (mut count, mut other) = (0, 0);
    for x in words.step_by(step).map(f32::from_bits) {
        let found = power_steps(x.min(89.), std::f64::consts::LOG2_E);
        count += 1;
        other += usize::from(found.to_bits() != x.exp().to_bits());
    }
    if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        assert_eq!(other, 0);
    }
    assert!(other <= count / 100, "{other} of {count}");
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
    use std::sync::Arc;
    use tenta_numerics::nano_cache::target_row;
    use tenta_tensor_parallel::nemochonk::selected_positions;

    struct Bench {
        card: Arc<Card>,
        modules: ModuleMap,
        target: Target,
        seed: u64,
    }

    fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    impl Bench {
        fn open() -> Self {
            let card = Driver::load().unwrap().open(0).unwrap();
            let target = crate::engine::target_of(&card).unwrap();
            Self {
                card,
                modules: ModuleMap::new(),
                target,
                seed: 0x9e37_79b9_7f4a_7c15,
            }
        }

        fn next(&mut self) -> u64 {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 7;
            self.seed ^= self.seed << 17;
            self.seed
        }

        fn row(&mut self, values: usize) -> Vec<f32> {
            let mut value = || {
                let bits = self.next();
                let unit = (bits >> 40) as f32 / (1 << 24) as f32 - 0.5;
                unit * [0.01, 1., 1., 8.][(bits & 3) as usize]
            };
            (0..values).map(|_| value()).collect()
        }

        fn load(&self, build: fn(Target) -> Result<PtxKernel, EmitError>) -> Arc<LoadedKernel> {
            let kernel = build(self.target).unwrap();
            let loaded = self
                .modules
                .load(&self.card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        }

        fn buffer(&self, bytes: &[u8]) -> DeviceBuffer {
            let buffer = self.card.alloc(bytes.len()).unwrap();
            buffer.write(bytes).unwrap();
            buffer
        }

        fn floats(&self, values: &[f32]) -> DeviceBuffer {
            self.buffer(&bytes(values.iter().map(|v| v.to_bits())))
        }

        fn words(&self, buffer: &DeviceBuffer) -> Vec<u32> {
            let mut read = vec![1; buffer.len()];
            buffer.read(&mut read).unwrap();
            let words = read.as_chunks::<4>().0;
            words.iter().map(|w| u32::from_le_bytes(*w)).collect()
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_row_is_normalized_to_the_bits_of_the_host() {
        let mut bench = Bench::open();
        let programs = [index_mean, index_norm].map(|build| bench.load(build));
        for (width, rows) in [(128, 1), (128, 33), (3072, 1), (3072, 40), (3072, 1024)] {
            let mut x = bench.row(width * rows);
            x[..width].iter_mut().for_each(|v| *v *= 1e-4);
            if rows > 2 {
                x[width..2 * width].fill(-0.);
            }
            let [gain, bias] = [0; 2].map(|_| bench.row(width));
            let places = [&gain, &bias].map(|v| bench.floats(v));
            let raised = bench.buffer(&vec![0; 4 * rows]);
            let values = bench.floats(&x);
            let spread = bench.buffer(&vec![0; SPREAD * rows]);
            let [mean, scale] = index_norm_grids(rows as u32, width as u32).unwrap();
            let run = || {
                let width = Arg::U32(width as u32);
                let args = [
                    Arg::Ptr(&values),
                    Arg::Ptr(&spread),
                    width,
                    Arg::U32(rows as u32),
                ];
                programs[0].launch(&mean, &args, None).unwrap();
                let args = [
                    Arg::Ptr(&values),
                    Arg::Ptr(&spread),
                    Arg::Ptr(&places[0]),
                    Arg::Ptr(&places[1]),
                    Arg::Ptr(&raised),
                    width,
                ];
                programs[1].launch(&scale, &args, None).unwrap();
            };
            run();
            let found = bench.words(&values);
            assert!(bench.words(&raised).iter().all(|word| *word == 0));
            for (row, found) in x.chunks(width).zip(found.chunks(width)) {
                let expected = crate::nano_attention::normalize(row, &gain, &bias).unwrap();
                assert!(
                    expected
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(found.iter().copied())
                );
            }
            x[width * rows - 1] = f32::INFINITY;
            values.write(&bytes(x.iter().map(|v| v.to_bits()))).unwrap();
            run();
            let raised = bench.words(&raised);
            let raised = raised.iter().enumerate();
            assert!(
                raised
                    .into_iter()
                    .all(|(row, word)| *word == u32::from(row == rows - 1))
            );
        }
    }

    /// The lanes that share a row leave the words of the lane that has it alone, whatever its values are: a range that
    /// one sum cannot take without rounding, a few large ones, ties, zeros, and what has no exponent of its own.
    #[test]
    #[ignore = "opens card 0"]
    fn a_shared_row_has_the_mean_and_the_deviation_of_one_lane() {
        let mut bench = Bench::open();
        let [alone, shared] = [index_mean, index_mean_wide].map(|build| bench.load(build));
        let rows = 40;
        for width in [128, 3072] {
            let mut x = bench.row(width * rows);
            for (kind, row) in x.chunks_mut(width).enumerate() {
                for (i, v) in row.iter_mut().enumerate() {
                    let bits = bench.next();
                    *v = match kind % 10 {
                        0 => *v,
                        1 => *v * if bits.is_multiple_of(400) { 300. } else { 1. },
                        2 => *v * f32::exp2((bits % 200) as f32 - 100.),
                        3 => -0.,
                        4 => [0., -0., 1.5, -2.25][(bits & 3) as usize],
                        5 => f32::from_bits((bits % 10) as u32 | (bits as u32 & (1 << 31))),
                        6 => (bits % 7) as f32 * 0.5 - 1.5,
                        7 => 5. + *v * 1e-3,
                        8 => *v * f32::exp2(-((i / 64) as f32)),
                        _ => 3e38_f32.copysign(*v),
                    };
                }
            }
            let values = bench.floats(&x);
            let spread = [0, 1].map(|fill| bench.buffer(&vec![fill; SPREAD * rows]));
            let [width, count] = [width, rows].map(|n| n as u32);
            let [grid, _] = index_norm_grids(count, width).unwrap();
            let args = [Arg::Ptr(&values), Arg::Ptr(&spread[0]), Arg::U32(width)];
            let own = [args.as_slice(), &[Arg::U32(count)]].concat();
            alone.launch(&grid, &own, None).unwrap();
            let grid = index_mean_wide_grid(count, width).unwrap();
            let args = [Arg::Ptr(&values), Arg::Ptr(&spread[1]), Arg::U32(width)];
            shared.launch(&grid, &args, None).unwrap();
            let [alone, shared] = spread.each_ref().map(|b| bench.words(b));
            for (row, (a, b)) in alone.chunks(4).zip(shared.chunks(4)).enumerate() {
                assert_eq!(a, b, "row {row} of width {width}");
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_cache_row_holds_the_codes_of_the_host() {
        let mut bench = Bench::open();
        let store = bench.load(cache_rows);
        for rows in [1, 7, 256] {
            // Every magnitude that has a code, its ties, and what saturates.
            let mut x = bench.row(640 * rows);
            for v in &mut x {
                let bits = bench.next();
                match bits % 4 {
                    0 => *v *= f32::exp2((bits >> 8) as f32 % 24. - 12.),
                    1 => *v = (bits >> 8) as f32 % 64. / 1024.,
                    2 => *v = f32::from_bits((*v * 300.).to_bits() & 0xfff8_0000),
                    _ => {}
                }
            }
            // The planes of a block hold a row each 256, 256 and 128 values apart.
            let plane = |at: usize, width: usize| {
                let x = &x;
                (0..rows).flat_map(move |r| x[640 * r + at..][..width].iter().copied())
            };
            let planes: Vec<f32> = plane(0, 256)
                .chain(plane(256, 256))
                .chain(plane(512, 128))
                .collect();
            let from = bench.floats(&planes);
            // One block of the pool holds sixteen rows of each plane, and the rows of a pass lie anywhere in them.
            const BLOCK: usize = 640 * 16;
            let slots = rows.next_multiple_of(16);
            let places: Vec<u32> = (0..rows).map(|r| (r * 37 % slots) as u32).collect();
            let pool = bench.buffer(&vec![0x55; slots * 640]);
            let cache = [0, 4096, 8192].map(|at| pool.view(at, pool.len() - at).unwrap());
            let slot = bench.buffer(&bytes(places.iter().copied()));
            let raised = bench.buffer(&vec![0; 4 * rows]);
            let run = || {
                let args = [
                    Arg::Ptr(&from),
                    Arg::View(&cache[0]),
                    Arg::View(&cache[1]),
                    Arg::View(&cache[2]),
                    Arg::Ptr(&slot),
                    Arg::Ptr(&raised),
                    Arg::U32(rows as u32),
                    Arg::U32(BLOCK as u32),
                ];
                let grid = cache_rows_grid(rows as u32).unwrap();
                store.launch(&grid, &args, None).unwrap();
                let raised = bench.words(&raised).into_iter().enumerate();
                let raised = raised.filter(|(_, word)| *word != 0);
                raised.map(|(row, _)| row).collect::<Vec<_>>()
            };
            assert_eq!(run(), [0; 0]);
            let mut found = vec![0; pool.len()];
            pool.read(&mut found).unwrap();
            for (r, row) in x.as_chunks::<640>().0.iter().enumerate() {
                let expected = target_row(row).unwrap();
                let place = places[r] as usize;
                let (block, slot) = (&found[place / 16 * BLOCK..], place % 16);
                assert_eq!(&expected[..256], &block[256 * slot..][..256]);
                assert_eq!(&expected[256..512], &block[4096 + 256 * slot..][..256]);
                assert_eq!(&expected[512..], &block[8192 + 128 * slot..][..128]);
            }
            let written = found.iter().filter(|code| **code != 0x55).count();
            assert!(written <= 640 * rows, "a row past those of the pass");
            for (at, bad, row) in [
                (3, f32::NAN, 0),
                (planes.len() - 1, f32::NEG_INFINITY, rows - 1),
            ] {
                let mut planes = planes.clone();
                planes[at] = bad;
                raised.write(&vec![0; 4 * rows]).unwrap();
                from.write(&bytes(planes.iter().map(|v| v.to_bits())))
                    .unwrap();
                assert_eq!(run(), [row]);
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_best_positions_are_those_of_the_host() {
        const STRIDE: usize = 9000;
        let mut bench = Bench::open();
        let picks = [index_pick, long_index_pick].map(|build| bench.load(build));
        let seen = [2048, 2049, 2050, 2303, 2305, 4096, 5001, 8192, 8193, STRIDE];
        // Scores that are all different, that take few values, both zeros, one value, and falling ones.
        for ((pick, long), kind) in picks
            .iter()
            .zip([false, true])
            .flat_map(|pick| (0..6).map(move |kind| (pick, kind)))
        {
            let rows: Vec<Vec<f32>> = (0..seen.len())
                .map(|_| {
                    let mut row = bench.row(STRIDE);
                    for (i, v) in row.iter_mut().enumerate() {
                        *v = match kind {
                            0 => *v,
                            1 => (*v * 4.).round(),
                            2 if i % 3 == 0 => -0.,
                            2 => 0.,
                            3 => -1.5,
                            4 => -(i as f32),
                            _ => v.max(0.),
                        };
                    }
                    row
                })
                .collect();
            let scores = bench.floats(&rows.concat());
            let lanes = seen
                .iter()
                .enumerate()
                .flat_map(|(i, &n)| [n.min(2048) as u32, n as u32, 2048 * i as u32, 0]);
            let lanes = bench.buffer(&bytes(lanes));
            // The blocks of the seat lie behind the lists, in no order of theirs.
            let blocks = STRIDE.div_ceil(16);
            let table: Vec<u32> = (0..blocks).map(|i| (i * 100 % blocks) as u32).collect();
            let listed = 2048 * seen.len();
            let lists = vec![u32::MAX; listed]
                .into_iter()
                .chain(table.iter().copied());
            let lists = bench.buffer(&bytes(lists));
            let reach = seen.iter().enumerate();
            let reach = reach.flat_map(|(i, &n)| [n, listed, i * STRIDE, 0].map(|n| n as u32));
            let reach = bench.buffer(&bytes(reach));
            let raised = bench.buffer(&vec![0; 4 * seen.len()]);
            let run = || {
                let args = [
                    Arg::Ptr(&scores),
                    Arg::Ptr(&lanes),
                    Arg::Ptr(&lists),
                    Arg::Ptr(&reach),
                    Arg::Ptr(&raised),
                ];
                let grid = index_pick_grid(seen.len() as u32, long).unwrap();
                pick.launch(&grid, &args, None).unwrap();
                let raised = bench.words(&raised).into_iter().enumerate();
                let raised = raised.filter(|(_, word)| *word != 0);
                raised.map(|(row, _)| row).collect::<Vec<_>>()
            };
            assert_eq!(run(), [0; 0]);
            let found = bench.words(&lists);
            for ((&n, row), found) in seen.iter().zip(&rows).zip(found.chunks(2048)) {
                if n <= 2048 {
                    assert!(found.iter().all(|&p| p == u32::MAX));
                    continue;
                }
                let expected = selected_positions(&[&row[..n]], n).unwrap();
                let expected = expected
                    .into_iter()
                    .map(|p| table[p / 16] * 16 + (p % 16) as u32);
                assert!(
                    expected.eq(found.iter().copied()),
                    "kind {kind}, {n} positions"
                );
            }
            // A row never looks past its own prefix.
            let place = |row: usize, at: usize| scores.view(4 * (row * STRIDE + at), 4).unwrap();
            place(1, 2049).write(&f32::NAN.to_le_bytes()).unwrap();
            assert_eq!(run(), [0; 0]);
            place(1, 2048).write(&f32::INFINITY.to_le_bytes()).unwrap();
            assert_eq!(run(), [1]);
        }
    }

    /// The score of one row at one position, summed as the warp does.
    fn score(keys: &[f32], queries: &[f32], weights: &[f32]) -> f32 {
        let scale = 512f32.sqrt().recip();
        let dots = queries.chunks(128).map(|query| {
            let mut lanes: Vec<f32> = keys
                .chunks(4)
                .zip(query.chunks(4))
                .map(|(k, q)| (1..4).fold(q[0] * k[0], |sum, i| q[i].mul_add(k[i], sum)))
                .collect();
            while lanes.len() > 1 {
                let half = lanes.len() / 2;
                lanes = (0..half).map(|i| lanes[i] + lanes[i + half]).collect();
            }
            lanes[0]
        });
        let weighed = dots.zip(weights);
        weighed.fold(0., |sum, (dot, w)| dot.max(0.).mul_add(w * scale, sum))
    }

    /// The most that the units may be off: what the rounded queries and the sums lose of the products' sizes.
    fn slack(keys: &[f32], queries: &[f32], weights: &[f32]) -> f32 {
        let sizes = queries.chunks(128).map(|query| {
            let sizes = keys.iter().zip(query).map(|(k, q)| (k * q).abs());
            sizes.sum::<f32>()
        });
        let weighed = sizes.zip(weights).map(|(size, w)| size * w.abs());
        weighed.sum::<f32>() * 512f32.sqrt().recip() / 1024.
    }

    /// A long row has the picks of a walk over every score, whatever its scores are: also where every kept tile has only one
    /// that counts, where all are equal or fall, where every score of it is on the floor, and where the tile that its
    /// sight ends in has the best ones. The tops of tiles past its sight never count.
    #[test]
    #[ignore = "opens card 0"]
    fn a_long_row_picks_what_the_host_does() {
        let mut bench = Bench::open();
        let pick = bench.load(long_index_pick);
        let seen = [
            32_783,
            32_784,
            32_785,
            34_000,
            65_535,
            98_304,
            131_077,
            223_501,
            1 << 20,
        ];
        const KINDS: usize = 18;
        for (kind, n) in (0..KINDS).flat_map(|kind| seen.map(|n| (kind, n))) {
            // The scan of the row's block saw some positions more, and they are the best of all.
            let visible = (n + 37).min(1 << 20);
            let mut row = bench.row(visible);
            for (i, v) in row.iter_mut().enumerate() {
                *v = match kind {
                    0 => *v,
                    1 => (*v * 4.).round(),
                    2 if i % 3 == 0 => -0.,
                    2 => 0.,
                    3 => -1.5,
                    4 => -(i as f32),
                    5 => i as f32,
                    // one position of every tile is far above the others, all of them equal
                    6 => f32::from(i % 16 == i / 16 % 16) * 9. + v.min(1.),
                    // whole runs are high, the rest is low
                    7 => *v + f32::from(i / 512 % 9 == 0) * 20.,
                    // the last tile is the best
                    8 => v.min(4.) + f32::from(i >= n / 16 * 16) * 100.,
                    9 => v.max(0.),
                    // One bin at the floor covers 1,280 tiles. Include
                    // just below, exactly and just above both cutoffs.
                    10..=15 => {
                        let j = [2047, 2048, 2049, 13295, 13296, 13297][kind - 10];
                        let slot = (i % 16) * 1280 + i / 16;
                        if i / 16 >= 1280 || slot >= j {
                            -1.0
                        } else if slot.is_multiple_of(2) {
                            -0.0
                        } else {
                            0.0
                        }
                    }
                    // Both clipped bins, even when scaling overflows.
                    16 if i / 16 < 1280 => f32::MAX,
                    16 => -f32::MAX,
                    // The last partial tile makes up the only shortfall.
                    _ if i >= n / 16 * 16 => 7.0,
                    _ if i / 16 < 1280 && (i % 16) * 1280 + i / 16 < 2047 => 4.125,
                    _ => -0.125,
                };
                if i >= n {
                    *v = 1e30;
                }
            }
            let words = scanned(&row);
            let scores = bench.floats(&words);
            let lanes = bench.buffer(&bytes([2048, n as u32, 0, 0]));
            let blocks = visible.div_ceil(16);
            let table: Vec<u32> = (0..blocks).map(|i| (blocks - 1 - i) as u32).collect();
            let lists = vec![u32::MAX; 2048].into_iter();
            let lists = bench.buffer(&bytes(lists.chain(table.iter().copied())));
            let reach = [n, 2048, 0, first_top(visible)].map(|n| n as u32);
            let reach = bench.buffer(&bytes(reach));
            let raised = bench.buffer(&[0; 4]);
            let run = || {
                let args = [&scores, &lanes, &lists, &reach, &raised].map(Arg::Ptr);
                pick.launch(&index_pick_grid(1, true).unwrap(), &args, None)
                    .unwrap();
                bench.words(&raised)[0]
            };
            assert_eq!(run(), 0, "kind {kind}, {n} positions");
            let found = bench.words(&lists);
            let expected = selected_positions(&[&row[..n]], n).unwrap().into_iter();
            let expected = expected.map(|p| table[p / 16] * 16 + (p % 16) as u32);
            assert!(
                expected.eq(found[..2048].iter().copied()),
                "kind {kind}, {n} positions"
            );
            if tiled(n) {
                // A scan leaves a top that is no number where a score is none, and the last tile is read itself.
                let put = |at: usize| scores.view(4 * at, 4).unwrap();
                let top = first_top(visible) + n / 32;
                let before = words[top];
                put(top).write(&f32::NAN.to_le_bytes()).unwrap();
                assert_eq!(run(), 1, "kind {kind}, {n} positions");
                put(top).write(&before.to_le_bytes()).unwrap();
                raised.view(0, 4).unwrap().write(&[0; 4]).unwrap();
                assert_eq!(run(), 0);
                if n % 16 != 0 {
                    put(n - 1).write(&f32::INFINITY.to_le_bytes()).unwrap();
                    assert_eq!(run(), 1, "kind {kind}, {n} positions");
                }
            }
        }
    }

    /// The words that a scan leaves of a row of scores: the scores, and its tops where it has any.
    fn scanned(row: &[f32]) -> Vec<f32> {
        let mut words = row.to_vec();
        if tiled(row.len()) {
            words.resize(first_top(row.len()), f32::NAN);
            let whole = row.as_chunks::<16>().0.iter();
            words.extend(whole.map(|tile| tile.iter().copied().fold(f32::MIN, f32::max)));
        }
        assert_eq!(words.len(), scored(row.len()));
        words
    }

    /// The rows of scores that `a_long_texts_picks_are_those_of_every_score_in_mxfp4` keeps of the model: for each how many
    /// positions it sees, then their scores.
    fn real_rows() -> Vec<Vec<f32>> {
        let bytes = std::fs::read(tenta_test_models::path(crate::nano_attention::REAL_ROWS));
        let bytes = bytes.expect("the scores of a real text");
        let (mut words, mut rows) = (bytes.as_chunks::<4>().0.iter(), Vec::new());
        while let Some(count) = words.next() {
            let row = words.by_ref().take(u32::from_le_bytes(*count) as usize);
            rows.push(row.map(|word| f32::from_le_bytes(*word)).collect());
        }
        rows
    }

    /// The rows of a real text have the picks of a walk over every score. Their scores stand on or above the last kept top far
    /// more often than made-up ones do.
    #[test]
    #[ignore = "opens card 0 and reads the kept scores of a real text"]
    fn a_real_row_picks_what_the_host_does() {
        let bench = Bench::open();
        let pick = bench.load(long_index_pick);
        let rows = real_rows();
        assert!(rows.iter().filter(|row| tiled(row.len())).count() > 16);
        for row in &rows {
            let (n, scores) = (row.len(), bench.floats(&scanned(row)));
            let lanes = bench.buffer(&bytes([2048, n as u32, 0, 0]));
            let table = 0..n.div_ceil(16) as u32;
            let lists = bench.buffer(&bytes(std::iter::repeat_n(u32::MAX, 2048).chain(table)));
            let reach = [n, 2048, 0, first_top(n)].map(|n| n as u32);
            let (reach, raised) = (bench.buffer(&bytes(reach)), bench.buffer(&[0; 4]));
            let args = [&scores, &lanes, &lists, &reach, &raised].map(Arg::Ptr);
            pick.launch(&index_pick_grid(1, true).unwrap(), &args, None)
                .unwrap();
            assert_eq!(bench.words(&raised), [0]);
            let expected = selected_positions(&[row], n).unwrap().into_iter();
            let found = &bench.words(&lists)[..2048];
            assert!(expected.map(|p| p as u32).eq(found.iter().copied()), "{n}");
        }
    }

    /// How long a launch of 2 and of 48 rows takes over the scores of a real text and over made-up ones, beside the walk over
    /// every score.
    #[test]
    #[ignore = "opens card 0 and reads the kept scores of a real text; a measurement"]
    fn a_long_rows_pick_is_timed() {
        const ROWS: usize = 48;
        let mut bench = Bench::open();
        let programs = [
            ("over the tops", bench.load(long_index_pick)),
            ("every score", bench.load(index_pick)),
        ];
        let mut real = real_rows();
        real.sort_by_key(Vec::len);
        let made =
            [10_000, 100_000, 200_000].map(|n| (0..4).map(|_| bench.row(n)).collect::<Vec<_>>());
        let groups = real
            .chunk_by(|a, b| b.len() - a.len() < 10_000)
            .map(|rows| ("real", rows))
            .chain(made.iter().map(|rows| ("made-up", rows.as_slice())));
        for ((kind, own), many) in groups.flat_map(|group| [2, ROWS].map(|many| (group, many))) {
            let (mut scores, mut reach) = (Vec::new(), Vec::new());
            for row in own.iter().cycle().take(many) {
                let at = scores.len();
                scores.extend(scanned(row));
                let top = if tiled(row.len()) {
                    at + first_top(row.len())
                } else {
                    0
                };
                let words = [row.len(), 2048 * many, at, top];
                reach.extend(words.map(|n| n as u32));
            }
            let lanes = (0..many as u32).flat_map(|row| [2048, 0, 2048 * row, 0]);
            let table = 0..own.last().unwrap().len().div_ceil(16) as u32;
            let lists = std::iter::repeat_n(u32::MAX, 2048 * many).chain(table);
            let [lanes, lists] = [bytes(lanes), bytes(lists)].map(|b| bench.buffer(&b));
            let (scores, reach) = (bench.floats(&scores), bench.buffer(&bytes(reach)));
            let raised = bench.buffer(&vec![0; 4 * many]);
            let args = [&scores, &lanes, &lists, &reach, &raised].map(Arg::Ptr);
            for (name, program) in &programs {
                let run = |times: usize| {
                    let from = std::time::Instant::now();
                    for _ in 0..times {
                        program
                            .launch(
                                &index_pick_grid(many as u32, *name == "over the tops").unwrap(),
                                &args,
                                None,
                            )
                            .unwrap();
                    }
                    assert!(bench.words(&raised).iter().all(|word| *word == 0));
                    from.elapsed().as_secs_f64() * 1e6 / times as f64
                };
                run(20);
                println!(
                    "{kind} rows of {} positions, {name}: {:.0} us for {many} rows",
                    own.last().unwrap().len(),
                    run(100)
                );
            }
        }
    }

    /// Both scans leave the largest score of every whole tile behind each row of a long scan, and a NaN where one of them is
    /// not finite.
    #[test]
    #[ignore = "opens card 0"]
    fn a_long_scan_leaves_the_top_of_every_tile() {
        let mut bench = Bench::open();
        const VISIBLE: usize = 33_001;
        const ROWS: usize = 21;
        let codes: Vec<u8> = (0..128 * VISIBLE.next_multiple_of(16))
            .map(|_| {
                let bits = bench.next();
                (bits % 0x48) as u8 | ((bits >> 9) as u8 & 0x80)
            })
            .collect();
        let index = bench.buffer(&codes);
        let queries = bench.row(512 * ROWS);
        let mut weights = bench.row(4 * ROWS);
        // The scores of one row leave what FP32 holds, and some of them are infinities of either sign.
        weights[4 * 5..][..4].copy_from_slice(&[f32::MAX, -f32::MAX, f32::MAX, 1.]);
        let [queries, weights] = [&queries, &weights].map(|v| bench.floats(v));
        let stride = scored(VISIBLE);
        for (build, units) in [(index_scan as fn(Target) -> _, false), (index_units, true)] {
            let scores = bench.buffer(&vec![0xff; 4 * ROWS * stride + 64]);
            let args = [
                Arg::Ptr(&index),
                Arg::Ptr(&queries),
                Arg::Ptr(&weights),
                Arg::Ptr(&scores),
                Arg::U32(ROWS as u32),
                Arg::U32(VISIBLE as u32),
                Arg::U32(stride as u32),
                Arg::U32(16 * 128),
                Arg::U64(0),
            ];
            let grid = if units {
                index_units_grid(bench.target, ROWS as u32, VISIBLE as u32)
            } else {
                index_scan_grid(ROWS as u32, VISIBLE as u32)
            };
            bench
                .load(build)
                .launch(&grid.unwrap(), &args, None)
                .unwrap();
            let found = bench.words(&scores);
            assert!(found[ROWS * stride..].iter().all(|&w| w == u32::MAX));
            let mut odd = 0;
            for (i, row) in found[..ROWS * stride].chunks(stride).enumerate() {
                let (scores, tops) = row.split_at(first_top(VISIBLE));
                assert!(scores[VISIBLE..].iter().all(|&w| w == u32::MAX));
                for (at, (tile, &top)) in scores.as_chunks::<16>().0.iter().zip(tops).enumerate() {
                    let tile = tile.map(f32::from_bits);
                    let top = f32::from_bits(top);
                    if tile.iter().all(|v| v.is_finite()) {
                        let most = tile.into_iter().fold(f32::MIN, f32::max);
                        assert!(
                            top == most,
                            "units {units}, row {i}, tile {at}: {top}, {most}"
                        );
                    } else {
                        odd += 1;
                        assert!(top.is_nan(), "units {units}, row {i}, tile {at}: {top}");
                    }
                }
            }
            assert!(odd > 0);
        }
    }

    /// The exact program has the bits of the warp's order. That of the units has the same ones for a row alone and in any
    /// group, next to the exact ones.
    #[test]
    #[ignore = "opens card 0"]
    fn a_position_scores_the_same_alone_and_in_any_group() {
        let mut bench = Bench::open();
        let programs = [bench.load(index_scan), bench.load(index_units)];
        let visible = 1_300_usize;
        let codes: Vec<u8> = (0..128 * visible)
            .map(|_| {
                let bits = bench.next();
                (bits % 0x48) as u8 | ((bits >> 9) as u8 & 0x80)
            })
            .collect();
        // The positions as rows of one plane, and in blocks of a pool whose other planes lie between them.
        const BLOCK: usize = 640 * 16;
        let blocks = visible.div_ceil(16);
        let table: Vec<u32> = (0..blocks).map(|i| (i * 7 % blocks) as u32).collect();
        let mut pool = vec![0x7f; blocks * BLOCK];
        for (rows, &block) in codes.chunks(16 * 128).zip(&table) {
            pool[block as usize * BLOCK..][..rows.len()].copy_from_slice(rows);
        }
        let mut plane = codes.clone();
        plane.resize(blocks * 16 * 128, 0x7f);
        let (index, pool) = (bench.buffer(&plane), bench.buffer(&pool));
        let table = bench.buffer(&bytes(table));
        let cases = [(&index, 16 * 128, 0), (&pool, BLOCK, table.address())];
        let keys: Vec<f32> = codes
            .iter()
            .map(|&code| crate::emitter::kernels::kv_e4m3::e4m3_decode_bits(code).unwrap())
            .collect();
        const MOST: usize = 29;
        let queries = bench.row(512 * MOST);
        let weights = bench.row(4 * MOST);
        let places = [&queries, &weights].map(|v| bench.floats(v));
        // `rows` rows from the `first` on, over the first `seen` positions.
        let run = |units: bool, [first, rows, seen]: [usize; 3], case| {
            let (index, block, table): (&DeviceBuffer, usize, u64) = case;
            let queries = places[0].view(2048 * first, 2048 * rows).unwrap();
            let weights = places[1].view(16 * first, 16 * rows).unwrap();
            let scores = bench.buffer(&vec![0xff; 4 * rows * seen + 64]);
            let args = [
                Arg::Ptr(index),
                Arg::View(&queries),
                Arg::View(&weights),
                Arg::Ptr(&scores),
                Arg::U32(rows as u32),
                Arg::U32(seen as u32),
                Arg::U32(seen as u32),
                Arg::U32(block as u32),
                Arg::U64(table),
            ];
            let grid = if units {
                index_units_grid(bench.target, rows as u32, seen as u32)
            } else {
                index_scan_grid(rows as u32, seen as u32)
            };
            let program = &programs[usize::from(units)];
            program.launch(&grid.unwrap(), &args, None).unwrap();
            let mut found = bench.words(&scores);
            assert!(found[rows * seen..].iter().all(|&w| w == u32::MAX));
            found.truncate(rows * seen);
            found
        };
        let alone: Vec<Vec<u32>> = (0..MOST)
            .map(|row| run(true, [row, 1, visible], cases[0]))
            .collect();
        for (rows, seen, case) in [1, 7, 16, MOST]
            .into_iter()
            .flat_map(|rows| [1, 300, visible].map(|seen| (rows, seen)))
            .flat_map(|(rows, seen)| cases.map(|case| (rows, seen, case)))
        {
            let [exact, units] = [false, true].map(|units| run(units, [0, rows, seen], case));
            for (i, (exact, units)) in exact.iter().zip(units).enumerate() {
                let (row, position) = (i / seen, i % seen);
                let keys = &keys[128 * position..][..128];
                let (queries, weights) = (&queries[512 * row..][..512], &weights[4 * row..][..4]);
                let expected = score(keys, queries, weights);
                assert_eq!(*exact, expected.to_bits(), "row {row}, position {position}");
                assert_eq!(
                    units, alone[row][position],
                    "row {row}, position {position}"
                );
                let off = (f32::from_bits(units) - expected).abs();
                assert!(
                    off <= slack(keys, queries, weights),
                    "row {row}, position {position}: {off} off {expected}"
                );
            }
        }
        // A value of a query that FP16 cannot hold leaves no score that is a number.
        places[0]
            .view(4, 4)
            .unwrap()
            .write(&1e6_f32.to_le_bytes())
            .unwrap();
        let found = run(true, [0, 2, 300], cases[0]);
        let numbers = found.iter().filter(|&&w| f32::from_bits(w).is_finite());
        assert_eq!(numbers.count(), 300);
    }
}
