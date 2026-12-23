// =============================================================================
// File: tests.rs
// Description: The INT8 prompt products as text, and on a card against their definition, in every tile and a row alone.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::int8
// =============================================================================

use super::*;

const TARGETS: [Target; 3] = [Target::Sm86, Target::Sm89, Target::Sm121a];
const DENSE: [Int8Form; 4] = [
    Int8Form::Dense { tiles: 2 },
    Int8Form::Dense { tiles: 4 },
    Int8Form::Dense { tiles: 8 },
    Int8Form::Dense { tiles: 16 },
];

#[test]
fn a_lane_finds_its_columns_side_by_side() {
    let mut places: Vec<_> = (0..128).map(int8_place).collect();
    for lane in 0..4 {
        for block in 0..4 {
            let at = |half: usize, i: usize| places[32 * block + 16 * half + 4 * lane + i];
            let first = 64 * (block / 2) + 32 * (block % 2) + 4 * lane;
            assert!((0..8).all(|i| at(i % 2, i / 2) == first + i % 4 + 16 * (i / 4)));
        }
    }
    places.sort_unstable();
    assert!(places.into_iter().eq(0..128));
}

#[test]
fn every_program_runs_on_the_matrix_unit_without_local_memory() {
    for target in TARGETS {
        for (matrix, columns) in [
            (DENSE[0], 3072),
            (DENSE[1], 1536),
            (DENSE[2], 12288),
            (DENSE[3], 3072),
            (Int8Form::Routed, 768),
            (Int8Form::Routed, 4096),
        ] {
            for out in [Int8Out::Plain, Int8Out::Activated] {
                let kernel = int8_product(target, matrix, columns, out).unwrap();
                let bounds = kernel.descriptor.bounds;
                assert_eq!(bounds.max_local_bytes, 0);
                let shared = [bounds.static_shared_bytes, bounds.max_dynamic_shared_bytes];
                assert_eq!(shared, matrix.shared());
                assert!(
                    kernel
                        .image
                        .text()
                        .contains("m16n8k32.row.col.s32.s8.s8.s32")
                );
            }
        }
        int8_rows(target).unwrap();
    }
    for columns in [0, 128, 260, 1 << 17] {
        assert!(int8_product(Target::Sm121a, DENSE[0], columns, Int8Out::Plain).is_err());
    }
}

#[test]
fn a_launch_covers_every_row_and_token_once() {
    for tiles in [2, 4, 8, 16] {
        for (rows, tokens) in [(16, 1), (72, 17), (4608, 1024), (3072, 65)] {
            let grid = int8_dense_grid(tiles, Int8Out::Plain, [rows, tokens]);
            let grid = grid.unwrap().grid;
            assert_eq!(grid, [tokens.div_ceil(8 * tiles), rows.div_ceil(64), 1]);
        }
        assert!(int8_dense_grid(tiles, Int8Out::Plain, [15, 4]).is_none());
        assert!(int8_dense_grid(tiles, Int8Out::Plain, [16, 0]).is_none());
        assert!(int8_dense_grid(tiles, Int8Out::Activated, [72, 4]).is_none());
        let wide = 8 * tiles as usize;
        assert_eq!(
            [1, wide, wide + 1].map(|n| int8_dense_tokens(tiles, n)),
            [wide, wide, 2 * wide]
        );
    }
    for shape in [[255, 1], [0, 1], [256, 0]] {
        assert!(int8_rows_grid(shape).is_none());
    }
    assert_eq!(int8_rows_grid([3072, 5]).unwrap().grid, [3, 5, 1]);
    assert_eq!(int8_rows_grid([768, 1]).unwrap().grid, [1, 1, 1]);
}

#[test]
fn a_tile_names_its_matrix_its_rows_and_its_lines() {
    let (shape, matrix) = ([768, 4096], 768 / 32 * 17 * 4096);
    let jobs: Vec<_> = (0..40).map(|i| (3, i)).chain([(1, 7)]).collect();
    let header = int8_header(&jobs);
    assert_eq!(header, 3 * INT8_TILE);
    let (input, output) = (40 * 864, jobs.len() * 4608);
    let mut bytes = vec![0; header];
    let at = header + 4096;
    let bank = 4 * matrix as u64;
    let up = Int8Out::Activated;
    let launch = int8_descriptors(shape, bank, &jobs, up, at, [input, output], &mut bytes);
    assert_eq!(launch.unwrap().grid, [8, 3, 1]);
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as usize)
        .collect();
    let tiles = words.as_chunks::<{ INT8_TILE / 4 }>().0;
    let heads: Vec<_> = tiles
        .iter()
        .map(|tile| [tile[0], tile[1], tile[2]])
        .collect();
    assert_eq!(
        heads,
        [[3 * matrix, 32, 0], [3 * matrix, 8, 32], [matrix, 1, 40]]
    );
    assert_eq!(tiles[1][4..6], [at + 32 * 864, at + 33 * 864]);
    // A lane past the last token reads the last one.
    assert!(tiles[2][4..].iter().all(|&row| row == at + 7 * 864));
    let mut refuse = |jobs: &[(usize, usize)], at, sizes| {
        int8_descriptors(shape, bank, jobs, up, at, sizes, &mut bytes).is_none()
    };
    assert!(refuse(&jobs, header - 16, [input, output]));
    assert!(refuse(&jobs, at + 8, [input, output]));
    assert!(refuse(&jobs, at, [input, output - 2]));
    assert!(refuse(&jobs, at, [input - 864 * 8, output]));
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

    /// A stored matrix: its bytes and, for every block, its integer codes and its scale.
    struct Matrix {
        bytes: Vec<u8>,
        codes: Vec<[i32; 32]>,
        scales: Vec<f32>,
    }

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

    /// A row's blocks as the definition has them: each one's codes and its scale.
    fn blocks(row: &[f32]) -> Vec<([i32; 32], f32)> {
        let block = |values: &[f32; 32]| {
            let most = values.iter().fold(0f32, |most, v| most.max(v.abs()));
            if most < 2f32.powi(-100) {
                return ([0; 32], 0.);
            }
            let by = f64::from(127. / most);
            let code = |v: f32| (f64::from(v) * by).round_ties_even() as i32;
            (values.map(code), most / 127.)
        };
        row.as_chunks::<32>().0.iter().map(block).collect()
    }

    /// FP32 rows of `columns` as rows of codes.
    fn coded(rows: &[f32], columns: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for row in rows.chunks_exact(columns) {
            let blocks = blocks(row);
            let at = bytes.len();
            bytes.resize(at + columns, 0);
            for (i, code) in blocks.iter().flat_map(|block| block.0).enumerate() {
                bytes[at + int8_place(i)] = (code as i8).cast_unsigned();
            }
            bytes.extend(blocks.iter().flat_map(|block| block.1.to_le_bytes()));
        }
        bytes
    }

    fn matrix(bench: &mut Bench, matrix: Int8Form, values: usize) -> Matrix {
        let (mut bytes, mut codes, mut scales) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..values / 32 {
            let bits = bench.next();
            if let Int8Form::Dense { .. } = matrix {
                let scale = f32_to_fp16(1e-4 + (bits % 977) as f32 * 1e-5);
                let own: [i8; 32] = std::array::from_fn(|_| bench.next() as i8);
                bytes.extend(scale.to_le_bytes());
                bytes.extend(own.map(i8::cast_unsigned));
                codes.push(own.map(i32::from));
                scales.push(fp16_to_f32(scale));
            } else {
                let scale = 118 + (bits % 9) as u8;
                let own: [u8; 16] = std::array::from_fn(|_| bench.next() as u8);
                bytes.push(scale);
                bytes.extend(own);
                codes.push(std::array::from_fn(|i| {
                    let code = usize::from(own[i % 16] >> (4 * (i / 16)));
                    let value = [0, 1, 2, 3, 4, 6, 8, 12][code & 7];
                    if code & 8 == 0 { value } else { -value }
                }));
                scales.push(2f32.powi(i32::from(scale) - 128));
            }
        }
        Matrix {
            bytes,
            codes,
            scales,
        }
    }

    /// The definition's sum of row `r` of a matrix of `k` columns over one token.
    fn sum(matrix: &Matrix, first: usize, token: &[([i32; 32], f32)]) -> f32 {
        let own = matrix.codes[first..].iter().zip(&matrix.scales[first..]);
        own.zip(token).fold(0f32, |sum, ((codes, w), (x, d))| {
            let dot: i32 = codes.iter().zip(x).map(|(w, x)| w * x).sum();
            (dot as f32).mul_add(w * d, sum)
        })
    }

    /// Every plain output with the definition's bits, and a stored activation within a code and the device's exponential
    /// of the activation of the definition's sum.
    fn holds(
        bytes: &[u8],
        out: Int8Out,
        x: &[f32],
        (matrix, first): (&Matrix, usize),
        [k, n]: [usize; 2],
        case: &str,
    ) {
        for (t, line) in bytes.chunks_exact(out.line(n)).enumerate() {
            let token = blocks(&x[t * k..][..k]);
            for r in [0, 1, n / 2, n - 9, n - 1] {
                let sum = sum(matrix, first + r * k / 32, &token);
                if out == Int8Out::Plain {
                    let own = f32::from_le_bytes(line.as_chunks::<4>().0[r]);
                    assert_eq!(own.to_bits(), sum.to_bits(), "{case} token {t} row {r}");
                    continue;
                }
                let scale = f32::from_le_bytes(line[n..].as_chunks::<4>().0[r / 32]);
                let own = f32::from(line[int8_place(r)].cast_signed()) * scale;
                let up = (16. * (sum.max(0.) / 16.).tanh()).powi(2);
                let slack = 0.51 * scale + 1e-5 + 1e-4 * up;
                assert!(
                    (own - up).abs() <= slack,
                    "{case} token {t} row {r}: {own} {up} {scale}"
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
            let weights = matrix(&mut bench, DENSE[0], n * k);
            let bank = bench.buffer(&weights.bytes);
            for (tokens, out) in [
                (1, Int8Out::Plain),
                (17, Int8Out::Plain),
                (130, Int8Out::Plain),
                (39, Int8Out::Activated),
                (200, Int8Out::Activated),
            ] {
                if out == Int8Out::Activated && n % 128 != 0 {
                    continue;
                }
                let x = bench.row(tokens * k);
                // A tile may read behind the last token, where nothing is a number.
                let mut rows = coded(&x, k);
                let step = int8_row_bytes(k);
                rows.resize(rows.len() + 128 * step, 0xff);
                let input = bench.buffer(&rows);
                let line = out.line(n);
                let run = |matrix: Int8Form, first: usize, count: usize| {
                    let Int8Form::Dense { tiles } = matrix else {
                        unreachable!()
                    };
                    let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
                    let module = bench.load(&kernel);
                    let grid = int8_dense_grid(tiles, out, [n as u32, count as u32]).unwrap();
                    let reads = int8_dense_tokens(tiles, count);
                    let rows = input.view(first * step, reads * step).unwrap();
                    bench.answer(count * line, |to| {
                        assert!(int8_views(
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
                holds(&answers[0], out, &x, (&weights, 0), [k, n], &case);
                for (answer, matrix) in answers.iter().zip(DENSE) {
                    assert!(answer == &answers[0], "{case} {matrix:?}");
                }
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
        for (k, n, out) in [(768, 4096, Int8Out::Activated), (4096, 768, Int8Out::Plain)] {
            let experts = 5;
            let weights = matrix(&mut bench, Int8Form::Routed, experts * n * k);
            let bank = bench.buffer(&weights.bytes);
            let tokens = 37;
            let x = bench.row(tokens * k);
            let rows = coded(&x, k);
            let line = out.line(n);
            let kernel = int8_product(bench.target, Int8Form::Routed, k as u32, out).unwrap();
            let module = bench.load(&kernel);
            let run = |jobs: &[(usize, usize)], gap: usize| {
                let header = int8_header(jobs);
                let mut packet = vec![0; header + gap];
                let shape = [k as u32, n as u32];
                let sizes = [rows.len(), jobs.len() * line];
                let at = header + gap;
                let bytes = bank.len() as u64;
                let grid =
                    int8_descriptors(shape, bytes, jobs, out, at, sizes, &mut packet[..header]);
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
                let own_weights = (&weights, id * n * k / 32);
                holds(own, out, &x[t * k..][..k], own_weights, [k, n], &case);
                if i % 7 == 0 {
                    assert!(own == run(&[(id, t)], 0), "{case} alone");
                }
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn rows_are_coded_as_the_host_codes_them_and_no_number_is_raised() {
        let mut bench = Bench::open();
        let module = bench.load(&int8_rows(bench.target).unwrap());
        for [columns, tokens] in [[256, 1], [768, 3], [3072, 5]] {
            let mut x = bench.row(columns * tokens);
            // a block of zeros, one of the least magnitudes, one with ties and one of the largest numbers
            x[..32].fill(-0.0);
            x[32..64].fill(1e-38);
            for (i, value) in x[64..96].iter_mut().enumerate() {
                *value = i as f32 / 2. - 4.;
            }
            x[70] = 127.;
            x[100] = f32::MAX;
            let run = |x: &[f32]| {
                let input =
                    bench.buffer(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                let raised = bench.buffer(&[0; 16]);
                let answer = bench.answer(tokens * int8_row_bytes(columns), |to| {
                    let args = [
                        Arg::Ptr(&input),
                        Arg::View(to),
                        Arg::Ptr(&raised),
                        Arg::U32(columns as u32),
                    ];
                    let grid = int8_rows_grid([columns as u32, tokens as u32]).unwrap();
                    module.launch(&grid, &args, None).unwrap();
                });
                let mut word = [0; 16];
                raised.read(&mut word).unwrap();
                (answer, word != [0; 16])
            };
            let (answer, raised) = run(&x);
            assert!(answer == coded(&x, columns) && !raised, "{columns}");
            for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                let mut x = x.clone();
                let last = x.len() - 3;
                x[last] = bad;
                assert!(run(&x).1, "{bad} at the end of {columns}");
            }
        }
    }
}
