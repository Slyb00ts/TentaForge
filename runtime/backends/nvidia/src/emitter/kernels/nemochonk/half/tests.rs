// =============================================================================
// File: tests.rs
// Description: The FP16 prompt products as text, and on a card against an f64 sum, their own tiles and a row alone.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::half
// =============================================================================

use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const DENSE: [HalfForm; 3] = [
    HalfForm::Dense { tiles: 2 },
    HalfForm::Dense { tiles: 4 },
    HalfForm::Dense { tiles: 8 },
];

#[test]
fn a_lane_finds_its_columns_side_by_side() {
    let mut places: Vec<_> = (0..64).map(half_place).collect();
    for lane in 0..4 {
        for half in 0..2 {
            let first = 16 * half + 4 * lane;
            assert_eq!(places[first], 8 * lane + 4 * half);
            assert!((0..4).all(|i| places[first + i] == places[first] + i));
        }
    }
    places.sort_unstable();
    assert!(places.into_iter().eq(0..64));
}

#[test]
fn every_program_runs_on_the_matrix_unit_without_other_memory() {
    for target in TARGETS {
        for (matrix, columns) in [
            (DENSE[0], 3072),
            (DENSE[1], 1536),
            (DENSE[2], 12288),
            (HalfForm::Routed, 768),
            (HalfForm::Routed, 4096),
        ] {
            for out in [HalfOut::Plain, HalfOut::Activated] {
                let kernel = half_product(target, matrix, columns, out).unwrap();
                let bounds = kernel.descriptor.bounds;
                assert_eq!((bounds.max_local_bytes, bounds.static_shared_bytes), (0, 0));
                assert!(kernel.image.text().contains("mma.sync"));
            }
        }
        half_rows(target).unwrap();
    }
    for columns in [0, 64, 130, 1 << 17] {
        assert!(half_product(Target::Sm121a, DENSE[0], columns, HalfOut::Plain).is_err());
    }
}

#[test]
fn a_launch_covers_every_row_and_token_once() {
    for tiles in [2, 4, 8] {
        for (rows, tokens) in [(16, 1), (72, 17), (4608, 1024), (3072, 65)] {
            let grid = half_dense_grid(tiles, HalfOut::Plain, [rows, tokens]);
            let grid = grid.unwrap().grid;
            assert_eq!(grid, [tokens.div_ceil(8 * tiles), rows.div_ceil(64), 1]);
        }
        assert!(half_dense_grid(tiles, HalfOut::Plain, [15, 4]).is_none());
        assert!(half_dense_grid(tiles, HalfOut::Plain, [16, 0]).is_none());
        assert!(half_dense_grid(tiles, HalfOut::Activated, [72, 4]).is_none());
        let wide = 8 * tiles as usize;
        assert_eq!(
            [1, wide, wide + 1].map(|n| half_dense_tokens(tiles, n)),
            [wide, wide, 2 * wide]
        );
    }
    assert!(half_rows_grid(255).is_none() && half_rows_grid(0).is_none());
    assert_eq!(half_rows_grid(256).unwrap().grid, [1, 4, 1]);
}

#[test]
fn a_tile_names_its_matrix_its_rows_and_its_lines() {
    let (shape, matrix) = ([768, 4096], 768 / 32 * 17 * 4096);
    let jobs: Vec<_> = (0..40).map(|i| (3, i)).chain([(1, 7)]).collect();
    let header = half_header(&jobs);
    assert_eq!(header, 3 * HALF_TILE);
    let (input, output) = (40 * 1536, jobs.len() * 2 * 4096);
    let mut bytes = vec![0; header];
    let at = header + 4096;
    let bank = 4 * matrix as u64;
    let up = HalfOut::Activated;
    let launch = half_descriptors(shape, bank, &jobs, up, at, [input, output], &mut bytes);
    assert_eq!(launch.unwrap().grid, [64, 3, 1]);
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as usize)
        .collect();
    let tiles = words.as_chunks::<{ HALF_TILE / 4 }>().0;
    let heads: Vec<_> = tiles
        .iter()
        .map(|tile| [tile[0], tile[1], tile[2]])
        .collect();
    assert_eq!(
        heads,
        [[3 * matrix, 32, 0], [3 * matrix, 8, 32], [matrix, 1, 40]]
    );
    assert_eq!(tiles[1][4..6], [at + 32 * 1536, at + 33 * 1536]);
    // A lane past the last token reads the last one.
    assert!(tiles[2][4..].iter().all(|&row| row == at + 7 * 1536));
    let mut refuse = |jobs: &[(usize, usize)], at, sizes| {
        half_descriptors(shape, bank, jobs, up, at, sizes, &mut bytes).is_none()
    };
    assert!(refuse(&jobs, header - 16, [input, output]));
    assert!(refuse(&jobs, at + 8, [input, output]));
    assert!(refuse(&jobs, at, [input, output - 2]));
    assert!(refuse(&jobs, at, [input - 1536 * 8, output]));
    let mut far = jobs.clone();
    far[40].0 = 4;
    assert!(refuse(&far, at, [input, output]));
}

/// Hardware runs. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
    use std::sync::Arc;
    use tenta_quant::{f32_to_fp16, fp16_to_f32};

    struct Bench {
        card: Arc<Card>,
        modules: ModuleMap,
        target: Target,
        seed: u64,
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
                unit * [0.01, 1.0, 1.0, 8.0][(bits & 3) as usize]
            };
            (0..values).map(|_| value()).collect()
        }

        fn load(&self, kernel: &PtxKernel) -> Arc<LoadedKernel> {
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

        /// Run with guard words around the output, which show a store outside it.
        fn answer(
            &self,
            bytes: usize,
            run: impl FnOnce(&crate::driver::DeviceView<'_>),
        ) -> Vec<u8> {
            let buffer = self.card.alloc(bytes + 512).unwrap();
            buffer.fill(0xa5).unwrap();
            run(&buffer.view(256, bytes).unwrap());
            let mut read = vec![0; bytes + 512];
            buffer.read(&mut read).unwrap();
            assert!(
                read[..256]
                    .iter()
                    .chain(&read[256 + bytes..])
                    .all(|&b| b == 0xa5)
            );
            read[256..256 + bytes].to_vec()
        }
    }

    fn halves(rows: &[f32]) -> Vec<u8> {
        let mut bytes = vec![0; 2 * rows.len()];
        for (i, &v) in rows.iter().enumerate() {
            bytes[2 * half_place(i)..][..2].copy_from_slice(&f32_to_fp16(v).to_le_bytes());
        }
        bytes
    }

    /// A stored matrix and its values: `Q8_0` or MXFP4 rows.
    fn matrix(bench: &mut Bench, matrix: HalfForm, values: usize) -> (Vec<u8>, Vec<f64>) {
        let (mut bytes, mut weights) = (Vec::new(), Vec::new());
        for _ in 0..values / 32 {
            let bits = bench.next();
            if let HalfForm::Dense { .. } = matrix {
                let scale = f32_to_fp16(1e-4 + (bits % 977) as f32 * 1e-5);
                bytes.extend(scale.to_le_bytes());
                for _ in 0..32 {
                    let code = bench.next() as i8;
                    bytes.push(code.cast_unsigned());
                    weights.push(f64::from(code) * f64::from(fp16_to_f32(scale)));
                }
            } else {
                let scale = 118 + (bits % 9) as u8;
                bytes.push(scale);
                let codes: [u8; 16] = std::array::from_fn(|_| bench.next() as u8);
                bytes.extend(codes);
                for shift in [0, 4] {
                    for code in codes {
                        let code = usize::from(code >> shift);
                        let value = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][code & 7];
                        let sign = if code & 8 == 0 { 1. } else { -1. };
                        weights.push(sign * value * 2f64.powi(i32::from(scale) - 127));
                    }
                }
            }
        }
        (bytes, weights)
    }

    /// Every output of `[tokens, rows]` near the f64 sum over the rounded row, and near its activation where one is
    /// stored.
    fn near(
        bytes: &[u8],
        out: HalfOut,
        x: &[f32],
        weights: &[f64],
        [k, n]: [usize; 2],
        case: &str,
    ) {
        for (t, line) in bytes.chunks_exact(out.bytes() as usize * n).enumerate() {
            let x: Vec<_> = x[t * k..][..k]
                .iter()
                .map(|&v| f64::from(fp16_to_f32(f32_to_fp16(v))))
                .collect();
            for r in [0, 1, n / 2, n - 9, n - 1] {
                let terms = x.iter().zip(&weights[r * k..][..k]).map(|(x, w)| x * w);
                let sum: f64 = terms.clone().sum();
                let size = terms.map(|v| v * v).sum::<f64>().sqrt();
                let (own, sum, size) = if out == HalfOut::Plain {
                    let own = line.as_chunks::<4>().0[r];
                    (f64::from(f32::from_le_bytes(own)), sum, 3e-5 * size)
                } else {
                    let own = line.as_chunks::<2>().0[half_place(r)];
                    let up = |sum: f64| (16. * (sum.max(0.) / 16.).tanh()).powi(2);
                    let slack = 1e-5 + 2e-3 * up(sum) + 64. * 3e-5 * size;
                    (
                        f64::from(fp16_to_f32(u16::from_le_bytes(own))),
                        up(sum),
                        slack,
                    )
                };
                assert!(
                    (own - sum).abs() <= size,
                    "{case} token {t} row {r}: {own} {sum}"
                );
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_dense_row_has_the_same_bits_alone_and_in_every_tile() {
        let mut bench = Bench::open();
        for (k, n) in [
            (768, 3072),
            (1536, 72),
            (3072, 224),
            (4096, 16),
            (12288, 130),
        ] {
            let (bytes, weights) = matrix(&mut bench, DENSE[0], n * k);
            let bank = bench.buffer(&bytes);
            for (tokens, out) in [
                (1, HalfOut::Plain),
                (17, HalfOut::Plain),
                (130, HalfOut::Plain),
                (39, HalfOut::Activated),
            ] {
                if out == HalfOut::Activated && n % 32 != 0 {
                    continue;
                }
                let x = bench.row(tokens * k);
                // A tile may read behind the last token, where nothing is a number.
                let mut rows = halves(&x);
                rows.resize(rows.len() + 64 * 2 * k, 0xff);
                let input = bench.buffer(&rows);
                let line = out.bytes() as usize * n;
                let run = |matrix: HalfForm, first: usize, count: usize| {
                    let HalfForm::Dense { tiles } = matrix else {
                        unreachable!()
                    };
                    let kernel = half_product(bench.target, matrix, k as u32, out).unwrap();
                    let module = bench.load(&kernel);
                    let grid = half_dense_grid(tiles, out, [n as u32, count as u32]).unwrap();
                    let reads = half_dense_tokens(tiles, count);
                    let rows = input.view(first * 2 * k, reads * 2 * k).unwrap();
                    bench.answer(count * line, |to| {
                        assert!(half_views(
                            matrix,
                            out,
                            [bank.address(), rows.address(), to.address()]
                        ));
                        let args = [
                            Arg::Ptr(&bank),
                            Arg::View(&rows),
                            Arg::View(to),
                            Arg::U32(n as u32),
                            Arg::U32(count as u32),
                        ];
                        module.launch(&grid, &args, None).unwrap();
                    })
                };
                let case = format!("[{n}, {k}] over {tokens} {out:?}");
                let answers = DENSE.map(|matrix| run(matrix, 0, tokens));
                near(&answers[0], out, &x, &weights, [k, n], &case);
                assert!(answers.iter().all(|a| a == &answers[0]), "{case}");
                for t in [0, tokens / 2, tokens - 1] {
                    let alone = run(DENSE[0], t, 1);
                    assert!(
                        alone == answers[0][t * line..][..line],
                        "{case} token {t} alone"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_pick_has_the_same_bits_alone_and_in_every_tile() {
        let mut bench = Bench::open();
        for (k, n, out) in [(768, 4096, HalfOut::Activated), (4096, 768, HalfOut::Plain)] {
            let experts = 5;
            let (bytes, weights) = matrix(&mut bench, HalfForm::Routed, experts * n * k);
            let bank = bench.buffer(&bytes);
            let tokens = 37;
            let x = bench.row(tokens * k);
            let rows = halves(&x);
            let line = out.bytes() as usize * n;
            let kernel = half_product(bench.target, HalfForm::Routed, k as u32, out).unwrap();
            let module = bench.load(&kernel);
            let run = |jobs: &[(usize, usize)], gap: usize| {
                let header = half_header(jobs);
                let mut packet = vec![0; header + gap];
                let shape = [k as u32, n as u32];
                let sizes = [rows.len(), jobs.len() * line];
                let at = header + gap;
                let bytes = bank.len() as u64;
                let grid =
                    half_descriptors(shape, bytes, jobs, out, at, sizes, &mut packet[..header]);
                packet.extend(&rows);
                let packet = bench.buffer(&packet);
                bench.answer(sizes[1], |to| {
                    let args = [
                        Arg::Ptr(&bank),
                        Arg::Ptr(&packet),
                        Arg::View(to),
                        Arg::U32(n as u32),
                    ];
                    module.launch(&grid.unwrap(), &args, None).unwrap();
                })
            };
            // Tiles of 32, 5, 9, 1 and 17 tokens, so every token count of the loop runs.
            let picks = [(4, 0..37), (0, 3..12), (2, 36..37), (1, 11..28)];
            let jobs: Vec<_> = picks
                .into_iter()
                .flat_map(|(id, tokens)| tokens.map(move |t| (id, t)))
                .collect();
            let together = run(&jobs, 0);
            assert!(together == run(&jobs, 4096), "rows behind a gap");
            for (i, &(id, t)) in jobs.iter().enumerate() {
                let own = &together[i * line..][..line];
                let case = format!("expert {id} token {t}");
                let weights = &weights[id * n * k..][..n * k];
                near(own, out, &x[t * k..][..k], weights, [k, n], &case);
                if i % 7 == 0 {
                    assert!(own == run(&[(id, t)], 0), "{case} alone");
                }
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn rows_are_rounded_as_the_host_rounds_them_and_a_value_outside_is_raised() {
        let mut bench = Bench::open();
        let module = bench.load(&half_rows(bench.target).unwrap());
        for values in [256, 768, 3072 * 5] {
            let mut x = bench.row(values);
            // ties, subnormals and the largest value that still rounds inside
            x[..6].copy_from_slice(&[1.000_488_3, 1.001_464_8, 6e-8, -3e-8, 65519.99, -0.0]);
            let run = |x: &[f32]| {
                let input =
                    bench.buffer(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let raised = bench.buffer(&[0; 16]);
                let answer = bench.answer(2 * values, |to| {
                    let args = [
                        Arg::Ptr(&input),
                        Arg::View(to),
                        Arg::Ptr(&raised),
                        Arg::U32(values as u32),
                    ];
                    let grid = half_rows_grid(values as u32).unwrap();
                    module.launch(&grid, &args, None).unwrap();
                });
                let mut word = [0; 16];
                raised.read(&mut word).unwrap();
                (answer, word != [0; 16])
            };
            let (answer, raised) = run(&x);
            assert!(answer == halves(&x) && !raised, "{values}");
            for bad in [65520., -70000., f32::INFINITY, f32::NAN] {
                let mut x = x.clone();
                x[values - 3] = bad;
                assert!(run(&x).1, "{bad} at the end of {values}");
            }
        }
    }
}
