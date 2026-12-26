// =============================================================================
// File: tests.rs
// Description: The program over a turned Q8_0 matrix as text, and on a card against the one-row program over the file's rows.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_product::q8_columns
// =============================================================================

use super::*;

/// The columns of the shared branch and of a dense layer, and the rows of both.
const WIDTHS: [u32; 2] = [4096, 12_288];
const HEIGHT: u32 = 3072;

#[test]
fn the_programs_have_no_local_memory_and_refuse_other_shapes() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for columns in WIDTHS {
            assert!((1..=MOST_TOKENS).contains(&q8_columns_pay(columns)));
            for tokens in 1..=MOST_TOKENS {
                let kernel = q8_columns(target, columns, tokens).unwrap();
                assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
            }
        }
        let kernel = turn_q8(target).unwrap();
        assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
        assert!(q8_columns(target, 4096, 0).is_err());
        assert!(q8_columns(target, 4096, MOST_TOKENS + 1).is_err());
        assert!(q8_columns(target, 3072, 1).is_err());
    }
    assert_eq!(q8_columns_grid(4096, HEIGHT).unwrap().grid, [24, 1, 1]);
    assert_eq!(turn_q8_grid(4096, HEIGHT).unwrap().grid, [1536, 1, 1]);
    assert!(q8_columns_grid(4096, 100).is_none() && q8_columns_grid(768, HEIGHT).is_none());
    assert_eq!(
        u64::from(tile_bytes(4096)) * u64::from(HEIGHT / TILE),
        13_369_344
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::super::super::coordinator_product;
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
    use crate::emitter::kernels::nano_prefill::prefill_product;
    use std::sync::Arc;
    use std::time::Instant;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 >> 11
        }
    }

    struct Bench {
        card: Arc<Card>,
        target: Target,
        modules: ModuleMap,
        random: Random,
    }

    impl Bench {
        fn open() -> Self {
            let card = Driver::load().unwrap().open(0).unwrap();
            Self {
                target: crate::engine::target_of(&card).unwrap(),
                card,
                modules: ModuleMap::new(),
                random: Random(0x1225_2026),
            }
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

        /// Codes of every kind under scales of either sign, some of them denormal.
        fn matrix(&mut self, columns: u32) -> Vec<u8> {
            let bytes = (columns / 32 * 34 * HEIGHT) as usize;
            let mut rows: Vec<u8> = (0..bytes / 8 + 1)
                .flat_map(|_| {
                    let [a, b] = [self.random.next(), self.random.next()];
                    (a ^ b << 17).to_le_bytes()
                })
                .collect();
            rows.truncate(bytes);
            for (i, block) in rows.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                let exponent = if i % 101 == 0 { 0 } else { 4 + block[1] % 8 };
                block[1] = block[1] & 0x83 | exponent << 2;
            }
            rows
        }

        /// A row with so many values of a thousand that are not zero.
        fn row(&mut self, columns: u32, share: u64) -> Vec<f32> {
            let mut value = || {
                let live = self.random.next() % 1000 < share;
                let value = (self.random.next() % 2000) as f32 / 700.;
                if live { value } else { 0. }
            };
            (0..columns).map(|_| value()).collect()
        }

        fn turned(&self, rows: &DeviceBuffer, columns: u32) -> DeviceBuffer {
            let copy = self.card.alloc(rows.len()).unwrap();
            let program = self.load(&turn_q8(self.target).unwrap());
            let grid = turn_q8_grid(columns, HEIGHT).unwrap();
            let args = [Arg::Ptr(rows), Arg::Ptr(&copy), Arg::U32(columns)];
            program.launch(&grid, &args, None).unwrap();
            copy
        }

        fn read(&self, from: &DeviceBuffer, bytes: usize) -> Vec<f32> {
            let mut found = vec![0; from.len()];
            from.read(&mut found).unwrap();
            assert!(found[bytes..].iter().all(|&b| b == 0x7f));
            let words = found[..bytes].as_chunks::<4>().0.iter();
            words.map(|word| f32::from_le_bytes(*word)).collect()
        }
    }

    /// One to four tokens have the sums of the program over the file's rows, whatever share of the columns has a value. A
    /// value that is no number, or none that a sum holds, reaches the same sums.
    #[test]
    #[ignore = "opens card 0"]
    fn turned_bytes_have_the_sums_of_the_files_rows_on_a_card() {
        let mut bench = Bench::open();
        for columns in WIDTHS {
            let bytes = bench.matrix(columns);
            let rows = bench.buffer(&bytes);
            let turned = bench.turned(&rows, columns);
            // the copy holds every code and scale at its place
            let mut copy = vec![0; bytes.len()];
            turned.read(&mut copy).unwrap();
            for _ in 0..4000 {
                let r = (bench.random.next() % u64::from(HEIGHT)) as usize;
                let c = (bench.random.next() % u64::from(columns)) as usize;
                let block = &bytes[(r * columns as usize / 32 + c / 32) * 34..][..34];
                let tile = r / TILE as usize * tile_bytes(columns) as usize;
                let [side, wide] = [TILE as usize, columns as usize];
                assert_eq!(copy[tile + c * side + r % side], block[2 + c % 32]);
                let scale = tile + (wide + 2 * (c / 32)) * side + 2 * (r % side);
                assert_eq!(copy[scale..scale + 2], block[..2]);
            }
            let shares = [0, 1, 260, 490, 1000, 30, 700];
            let mut x: Vec<f32> = shares
                .iter()
                .flat_map(|&share| bench.row(columns, share))
                .collect();
            let wide = columns as usize;
            [x[wide + 5], x[2 * wide - 1], x[5 * wide]] = [f32::NAN, f32::INFINITY, f32::MAX];
            let input: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let input = bench.buffer(&input);
            let line = 4 * HEIGHT as usize;
            let (kernel, grid) =
                coordinator_product(bench.target, 8, columns, HEIGHT, bytes.len() as u64, false)
                    .unwrap();
            let plain = bench.load(&kernel);
            let want: Vec<f32> = (0..shares.len())
                .flat_map(|token| {
                    let out = bench.card.alloc(line + 256).unwrap();
                    out.fill(0x7f).unwrap();
                    let row = input.view(4 * wide * token, 4 * wide).unwrap();
                    let args = [
                        Arg::Ptr(&rows),
                        Arg::View(&row),
                        Arg::Ptr(&out),
                        Arg::U32(columns),
                    ];
                    plain.launch(&grid, &args, None).unwrap();
                    bench.read(&out, line)
                })
                .collect();
            assert!(want.iter().any(|v| v.is_nan()));
            assert!(want.iter().any(|v| v.is_finite() && *v != 0.));
            let grid = q8_columns_grid(columns, HEIGHT).unwrap();
            for tokens in 1..=MOST_TOKENS as usize {
                let kernel = q8_columns(bench.target, columns, tokens as u32).unwrap();
                let program = bench.load(&kernel);
                for first in 0..=shares.len() - tokens {
                    let out = bench.card.alloc(tokens * line + 256).unwrap();
                    out.fill(0x7f).unwrap();
                    let own = input.view(4 * wide * first, 4 * wide * tokens).unwrap();
                    let args = [
                        Arg::Ptr(&turned),
                        Arg::View(&own),
                        Arg::Ptr(&out),
                        Arg::U32(HEIGHT),
                    ];
                    program.launch(&grid, &args, None).unwrap();
                    let found = bench.read(&out, tokens * line);
                    let want = &want[first * HEIGHT as usize..];
                    for (at, (found, want)) in found.iter().zip(want).enumerate() {
                        let same =
                            want.is_nan() && found.is_nan() || want.to_bits() == found.to_bits();
                        assert!(
                            same,
                            "{columns} columns, {tokens} tokens from {first}, value {at}: {want} is {found}"
                        );
                    }
                }
            }
        }
    }

    /// The time of a lone row and of two to four over as many matrices as the model has, by row and by column. A diagnostic.
    #[test]
    #[ignore = "opens card 0 and measures"]
    fn turned_bytes_are_timed_beside_the_files_rows() {
        let mut bench = Bench::open();
        for (columns, share, layers) in [(4096, 491, 28), (12_288, 261, 4)] {
            let bytes = bench.matrix(columns);
            let rows: Vec<_> = (0..layers).map(|_| bench.buffer(&bytes)).collect();
            let turned: Vec<_> = rows.iter().map(|m| bench.turned(m, columns)).collect();
            let x: Vec<u8> = (0..4)
                .flat_map(|_| bench.row(columns, share))
                .flat_map(f32::to_le_bytes)
                .collect();
            let input = bench.buffer(&x);
            let out = bench.card.alloc(16 * HEIGHT as usize).unwrap();
            let (kernel, grid) =
                coordinator_product(bench.target, 8, columns, HEIGHT, bytes.len() as u64, false)
                    .unwrap();
            let plain = bench.load(&kernel);
            let time = |run: &dyn Fn(usize)| {
                let mut times: Vec<f64> = (0..12)
                    .map(|_| {
                        bench.card.synchronize().unwrap();
                        let start = Instant::now();
                        (0..layers).for_each(run);
                        bench.card.synchronize().unwrap();
                        start.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                times[times.len() / 2]
            };
            let by_row = time(&|layer| {
                let args = [
                    Arg::Ptr(&rows[layer]),
                    Arg::Ptr(&input),
                    Arg::Ptr(&out),
                    Arg::U32(columns),
                ];
                plain.launch(&grid, &args, None).unwrap();
            });
            println!("{columns} columns, {layers} matrices, by row: 1 token {by_row:.3} ms");
            for tokens in 2..=MOST_TOKENS {
                let size = |n: u32| 4 * u64::from(n) * u64::from(tokens);
                let sizes = [bytes.len() as u64, size(columns), size(HEIGHT)];
                let rows_of = [HEIGHT, tokens];
                let (kernel, grid) =
                    prefill_product(bench.target, 8, columns, rows_of, sizes, false).unwrap();
                let program = bench.load(&kernel);
                let own = time(&|layer| {
                    let args = [
                        Arg::Ptr(&rows[layer]),
                        Arg::Ptr(&input),
                        Arg::Ptr(&out),
                        Arg::U32(HEIGHT),
                        Arg::U32(tokens),
                    ];
                    program.launch(&grid, &args, None).unwrap();
                });
                println!("  by row: {tokens} tokens {own:.3} ms");
            }
            let grid = q8_columns_grid(columns, HEIGHT).unwrap();
            for tokens in 1..=MOST_TOKENS {
                let kernel = q8_columns(bench.target, columns, tokens).unwrap();
                let program = bench.load(&kernel);
                let own = time(&|layer| {
                    let args = [
                        Arg::Ptr(&turned[layer]),
                        Arg::Ptr(&input),
                        Arg::Ptr(&out),
                        Arg::U32(HEIGHT),
                    ];
                    program.launch(&grid, &args, None).unwrap();
                });
                println!("  by column: {tokens} tokens {own:.3} ms");
            }
        }
    }
}
