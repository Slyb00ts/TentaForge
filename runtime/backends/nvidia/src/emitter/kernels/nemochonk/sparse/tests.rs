// =============================================================================
// File: tests.rs
// Description: The Nano index, selection and fold programs as text, and on a card against the host's definitions.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::sparse
// =============================================================================

use super::*;

#[test]
fn every_program_builds_without_other_memory() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for build in [
            index_mean, index_norm, cache_rows, index_scan, index_pick, fold,
        ] {
            let bounds = build(target).unwrap().descriptor.bounds;
            assert_eq!(bounds.max_local_bytes, 0);
            assert!(bounds.static_shared_bytes <= 1088);
        }
        // The squares of the widest row, and what the lanes find in them.
        let bounds = index_mean_wide(target).unwrap().descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        assert_eq!(bounds.static_shared_bytes, 24_576 + 1_536);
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
    assert_eq!(index_scan_grid(9, 2049).unwrap().grid, [65, 2, 1]);
    assert_eq!(index_pick_grid(3).unwrap().grid, [3, 1, 1]);
    assert!(index_norm_grids(0, 128).is_none() && index_norm_grids(1, 64).is_none());
    assert!(cache_rows_grid(0).is_none());
    assert!(cache_rows_grid(1 << 16).is_none() && index_pick_grid(0).is_none());
    assert!(index_scan_grid(0, 1).is_none() && index_scan_grid(1, 0).is_none());
    assert!(index_scan_grid(1, (1 << 20) + 1).is_none());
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
            let raised = bench.buffer(&[0; 16]);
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
            assert_eq!(bench.words(&raised)[0], 0);
            for (row, found) in x.chunks(width).zip(found.chunks(width)) {
                let expected = crate::nano_sparse::normalize(row, &gain, &bias).unwrap();
                assert!(
                    expected
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(found.iter().copied())
                );
            }
            x[width - 1] = f32::INFINITY;
            values.write(&bytes(x.iter().map(|v| v.to_bits()))).unwrap();
            run();
            assert_eq!(bench.words(&raised)[0], 1);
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
            let cache = [256, 256, 128].map(|width| bench.buffer(&vec![0x55; rows * width]));
            let raised = bench.buffer(&[0; 16]);
            let run = || {
                let args = [
                    Arg::Ptr(&from),
                    Arg::Ptr(&cache[0]),
                    Arg::Ptr(&cache[1]),
                    Arg::Ptr(&cache[2]),
                    Arg::Ptr(&raised),
                    Arg::U32(rows as u32),
                ];
                let grid = cache_rows_grid(rows as u32).unwrap();
                store.launch(&grid, &args, None).unwrap();
                bench.words(&raised)[0]
            };
            assert_eq!(run(), 0);
            let found = [0, 1, 2].map(|i| {
                let mut read = vec![0; cache[i].len()];
                cache[i].read(&mut read).unwrap();
                read
            });
            for (r, row) in x.as_chunks::<640>().0.iter().enumerate() {
                let expected = target_row(row).unwrap();
                assert_eq!(&expected[..256], &found[0][256 * r..][..256]);
                assert_eq!(&expected[256..512], &found[1][256 * r..][..256]);
                assert_eq!(&expected[512..], &found[2][128 * r..][..128]);
            }
            for (at, bad) in [(3, f32::NAN), (planes.len() - 1, f32::NEG_INFINITY)] {
                let mut planes = planes.clone();
                planes[at] = bad;
                raised.write(&[0; 16]).unwrap();
                from.write(&bytes(planes.iter().map(|v| v.to_bits())))
                    .unwrap();
                assert_eq!(run(), 1);
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_best_positions_are_those_of_the_host() {
        const STRIDE: usize = 9000;
        let mut bench = Bench::open();
        let pick = bench.load(index_pick);
        let seen = [2048, 2049, 2050, 2303, 2305, 4096, 5001, 8192, 8193, STRIDE];
        // Scores that are all different, that take few values, both zeros, one value, and falling ones.
        for kind in 0..6 {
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
            let lists = bench.buffer(&vec![0xff; seen.len() * 8192]);
            let raised = bench.buffer(&[0; 16]);
            let run = || {
                let args = [
                    Arg::Ptr(&scores),
                    Arg::Ptr(&lanes),
                    Arg::Ptr(&lists),
                    Arg::Ptr(&raised),
                    Arg::U32(STRIDE as u32),
                ];
                let grid = index_pick_grid(seen.len() as u32).unwrap();
                pick.launch(&grid, &args, None).unwrap();
                bench.words(&raised)[0]
            };
            assert_eq!(run(), 0);
            let found = bench.words(&lists);
            for ((&n, row), found) in seen.iter().zip(&rows).zip(found.chunks(2048)) {
                if n <= 2048 {
                    assert!(found.iter().all(|&p| p == u32::MAX));
                    continue;
                }
                let expected = selected_positions(&[&row[..n]], n).unwrap();
                let expected = expected.into_iter().map(|p| p as u32);
                assert!(
                    expected.eq(found.iter().copied()),
                    "kind {kind}, {n} positions"
                );
            }
            // A row never looks past its own prefix.
            let place = |row: usize, at: usize| scores.view(4 * (row * STRIDE + at), 4).unwrap();
            place(1, 2049).write(&f32::NAN.to_le_bytes()).unwrap();
            assert_eq!(run(), 0);
            place(1, 2048).write(&f32::INFINITY.to_le_bytes()).unwrap();
            assert_eq!(run(), 1);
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

    #[test]
    #[ignore = "opens card 0"]
    fn a_position_scores_the_same_alone_and_in_any_group() {
        let mut bench = Bench::open();
        let scan = bench.load(index_scan);
        let visible = 300;
        let codes: Vec<u8> = (0..128 * visible)
            .map(|_| {
                let bits = bench.next();
                (bits % 0x48) as u8 | ((bits >> 9) as u8 & 0x80)
            })
            .collect();
        let index = bench.buffer(&codes);
        let keys: Vec<f32> = codes
            .iter()
            .map(|&code| crate::emitter::kernels::kv_e4m3::e4m3_decode_bits(code).unwrap())
            .collect();
        for rows in [1, 7, 8, 16, 29] {
            let queries = bench.row(512 * rows);
            let weights = bench.row(4 * rows);
            let places = [&queries, &weights].map(|v| bench.floats(v));
            let scores = bench.buffer(&vec![0xff; 4 * rows * visible + 64]);
            let args = [
                Arg::Ptr(&index),
                Arg::Ptr(&places[0]),
                Arg::Ptr(&places[1]),
                Arg::Ptr(&scores),
                Arg::U32(rows as u32),
                Arg::U32(visible as u32),
            ];
            let grid = index_scan_grid(rows as u32, visible as u32).unwrap();
            scan.launch(&grid, &args, None).unwrap();
            let found = bench.words(&scores);
            assert!(found[rows * visible..].iter().all(|&w| w == u32::MAX));
            for (i, found) in found[..rows * visible].iter().enumerate() {
                let (row, position) = (i / visible, i % visible);
                let expected = score(
                    &keys[128 * position..][..128],
                    &queries[512 * row..][..512],
                    &weights[4 * row..][..4],
                );
                assert_eq!(*found, expected.to_bits(), "row {row}, position {position}");
            }
        }
    }
}
