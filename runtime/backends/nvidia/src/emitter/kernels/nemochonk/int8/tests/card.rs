// =============================================================================
// File: card.rs
// Description: The INT8 prompt products on a card against their definition, in every tile and a row alone, and their time.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::int8::tests::card -- --ignored
// =============================================================================

//! Every other GPU process of the card must be stopped first.

use super::*;
use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
use std::sync::Arc;

struct Bench {
    card: Arc<Card>,
    modules: ModuleMap,
    target: Target,
    noise: Noise,
}

impl Bench {
    fn open() -> Self {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        Self {
            card,
            modules: ModuleMap::new(),
            target,
            noise: Noise::new(),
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

    /// Run with guard words around the output, which show a store outside it.
    fn answer(&self, bytes: usize, run: impl FnOnce(&crate::driver::DeviceView<'_>)) -> Vec<u8> {
        let buffer = self.card.alloc(bytes + 512).unwrap();
        buffer.fill(0xa5).unwrap();
        run(&buffer.view(256, bytes).unwrap());
        let mut read = vec![0; bytes + 512];
        buffer.read(&mut read).unwrap();
        let mut guards = read[..256].iter().chain(&read[256 + bytes..]);
        assert!(guards.all(|&b| b == 0xa5));
        read[256..256 + bytes].to_vec()
    }
}

/// The last argument of a program over weights that have a grid.
fn tabled(bench: &Bench, weights: Int8Weights) -> Option<DeviceBuffer> {
    weights.tabled().then(|| bench.buffer(&table(weights)))
}

/// Some rows of a matrix of `n`, at its edges and inside.
fn some(n: usize) -> [usize; 6] {
    [0, 1, n / 2, n / 2 + 7, n - 9, n - 1]
}

fn holds_some(
    line: &[u8],
    out: Int8Out,
    (bank, first): (&[Vec<Group>], usize),
    n: usize,
    token: &[f32],
    case: &str,
) {
    let token = blocks(token);
    for r in some(n) {
        let sum = answer(&bank[first + r], &token);
        if out == Int8Out::Plain {
            let own = f32::from_le_bytes(line.as_chunks::<4>().0[r]);
            assert_eq!(own.to_bits(), sum.to_bits(), "{case} row {r}");
            continue;
        }
        let scale = f32::from_le_bytes(line[n..].as_chunks::<4>().0[r / 32]);
        let own = f32::from(line[int8_place(r)].cast_signed()) * scale;
        let up = (16. * (sum.max(0.) / 16.).tanh()).powi(2);
        let slack = 0.51 * scale + 1e-5 + 1e-4 * up;
        assert!((own - up).abs() <= slack, "{case} row {r}: {own} {up}");
    }
}

#[test]
#[ignore = "opens card 0"]
fn a_dense_row_has_the_same_bits_alone_and_in_every_tile() {
    let mut bench = Bench::open();
    for weights in ALL {
        let table = tabled(&bench, weights);
        for (k, n) in [
            (768, 3072),
            (1536, 72),
            (3072, 224),
            (4096, 16),
            (12288, 130),
        ] {
            let stored = bench.noise.matrix(weights, [n, k]);
            let own = all_groups(weights, &stored, k);
            let bank = bench.buffer(&stored);
            for (tokens, out) in [
                (17, Int8Out::Plain),
                (130, Int8Out::Plain),
                (200, Int8Out::Activated),
            ] {
                if out == Int8Out::Activated && n % 128 != 0 {
                    continue;
                }
                let x = bench.noise.row(tokens * k);
                // A tile may read behind the last token, where nothing is a number.
                let mut rows = coded(&x, k);
                let step = int8_row_bytes(k);
                rows.resize(rows.len() + 128 * step, 0xff);
                let input = bench.buffer(&rows);
                let line = out.line(n);
                let run = |(tiles, ahead): (u32, bool), first: usize, count: usize| {
                    let matrix = dense(weights, tiles, ahead);
                    let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
                    let module = bench.load(&kernel);
                    let grid = int8_dense_grid(weights, tiles, out, [n as u32, count as u32]);
                    let reads = int8_dense_tokens(tiles, count);
                    let rows = input.view(first * step, reads * step).unwrap();
                    bench.answer(count * line, |to| {
                        let views = [bank.address(), rows.address(), to.address()];
                        assert!(int8_views(out, views));
                        let mut args = vec![
                            Arg::Ptr(&bank),
                            Arg::View(&rows),
                            Arg::View(to),
                            Arg::U32(n as u32),
                            Arg::U32(count as u32),
                        ];
                        args.extend(table.as_ref().map(Arg::Ptr));
                        module.launch(&grid.unwrap(), &args, None).unwrap();
                    })
                };
                let case = format!("{weights:?} [{n}, {k}] over {tokens} {out:?}");
                let first = run((2, false), 0, tokens);
                for (t, line) in first.chunks_exact(line).enumerate() {
                    let token = &x[t * k..][..k];
                    holds_some(line, out, (&own, 0), n, token, &format!("{case} token {t}"));
                }
                let widest = weights.widest(bench.target);
                for tile in [2, 4, 8, widest].map(|n| [(n, false), (n, true)]).concat() {
                    assert!(run(tile, 0, tokens) == first, "{case} {tile:?}");
                }
                // blocks of one tile, short and full, from a token inside the longer one
                for (n, count) in [(2, 1), (4, 25), (8, 39), (8, 64), (widest, 8 * widest)] {
                    let count = (count as usize).min(tokens);
                    for t in [0, (tokens - count) / 2, tokens - count] {
                        let own = &first[t * line..][..count * line];
                        assert!(run((n, true), t, count) == own, "{case} {count} from {t}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn a_pick_has_the_same_bits_alone_and_in_every_tile() {
    let mut bench = Bench::open();
    for weights in ALL {
        let table = tabled(&bench, weights);
        for (k, n, out) in [(768, 4096, Int8Out::Activated), (4096, 768, Int8Out::Plain)] {
            let experts = 5;
            let stored = bench.noise.matrix(weights, [experts * n, k]);
            let own = all_groups(weights, &stored, k);
            let bank = bench.buffer(&stored);
            let tokens = 37;
            let x = bench.noise.row(tokens * k);
            let rows = coded(&x, k);
            let line = out.line(n);
            let kernel = int8_product(bench.target, routed(weights), k as u32, out).unwrap();
            let module = bench.load(&kernel);
            let run = |jobs: &[(usize, usize)], gap: usize| {
                let header = int8_header(jobs);
                let mut packet = vec![0; header + gap];
                let shape = [k as u32, n as u32];
                let sizes = [rows.len(), jobs.len() * line];
                let (at, size) = (header + gap, bank.len() as u64);
                let to = &mut packet[..header];
                let grid = int8_descriptors((weights, shape), size, jobs, out, at, sizes, to);
                packet.extend(&rows);
                let packet = bench.buffer(&packet);
                bench.answer(sizes[1], |to| {
                    let mut args = vec![
                        Arg::Ptr(&bank),
                        Arg::Ptr(&packet),
                        Arg::View(to),
                        Arg::U32(n as u32),
                    ];
                    args.extend(table.as_ref().map(Arg::Ptr));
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
                let line = &together[i * line..][..line];
                let case = format!("{weights:?} expert {id} token {t}");
                holds_some(line, out, (&own, id * n), n, &x[t * k..][..k], &case);
                if i % 7 == 0 {
                    assert!(line == run(&[(id, t)], 0), "{case} alone");
                }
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
        let mut x = bench.noise.row(columns * tokens);
        // a block of zeros, one of the least magnitudes, one with ties and one of the largest numbers
        x[..32].fill(-0.0);
        x[32..64].fill(1e-38);
        for (i, value) in x[64..96].iter_mut().enumerate() {
            *value = i as f32 / 2. - 4.;
        }
        x[70] = 127.;
        x[100] = f32::MAX;
        let run = |x: &[f32]| {
            let input = bench.buffer(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let raised = bench.buffer(&vec![0; 4 * tokens]);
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
            let mut words = vec![0; 4 * tokens];
            raised.read(&mut words).unwrap();
            let words = words.as_chunks::<4>().0.iter();
            (
                answer,
                words.map(|word| *word != [0; 4]).collect::<Vec<_>>(),
            )
        };
        let (answer, raised) = run(&x);
        assert!(answer == coded(&x, columns), "{columns}");
        assert_eq!(raised, vec![false; tokens]);
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for row in 0..tokens {
                let mut x = x.clone();
                x[(row + 1) * columns - 3] = bad;
                let own: Vec<_> = (0..tokens).map(|other| other == row).collect();
                assert_eq!(run(&x).1, own, "{bad} at the end of row {row} of {columns}");
            }
        }
    }
}

/// Milliseconds of one of `runs` launches. The first settles clocks and code, then the queue holds only this kernel.
fn time(bench: &Bench, runs: usize, run: &dyn Fn(usize)) -> f64 {
    run(runs - 1);
    bench.card.synchronize().unwrap();
    let started = std::time::Instant::now();
    (0..runs).for_each(run);
    bench.card.synchronize().unwrap();
    started.elapsed().as_secs_f64() * 1e3 / runs as f64
}

/// Bytes no cache of a card or its host holds together.
const COLD: usize = 96 << 20;

/// A diagnostic for choosing a tile, never a gate result: kernel time alone, on noise. Every launch reads a copy of the
/// matrix that no cache holds: the copies together pass [`COLD`] bytes.
#[test]
#[ignore = "opens card 0"]
fn dense_tiles_are_timed_beside_the_exact_product() {
    use crate::emitter::kernels::nano_prefill::prefill_product;
    let mut bench = Bench::open();
    for (weights, k, n) in [
        (Int8Weights::Q8_0, 3072, 9216),
        (Int8Weights::Q6K, 3072, 9216),
        (Int8Weights::Q6K, 3072, 1536),
        (Int8Weights::Q6K, 12288, 3072),
        (Int8Weights::Q5K, 4096, 3072),
        (Int8Weights::Q4K, 3072, 9216),
        (Int8Weights::Q4K, 12288, 3072),
        (Int8Weights::Iq4Xs, 3072, 9216),
    ] {
        let most = 1024;
        let stored = bench.noise.matrix(weights, [n, k]);
        let runs = COLD.div_ceil(stored.len()).max(4);
        let copies: Vec<_> = (0..runs).map(|_| bench.buffer(&stored)).collect();
        let x = bench.noise.row(most * k);
        let input = bench.buffer(&coded(&x, k));
        let out = bench.card.alloc(4 * n * most).unwrap();
        let widest = weights.widest(bench.target);
        // short blocks in the tile that holds them, a long one in every tile
        let short = [(1, 2), (16, 2), (32, 4), (39, 8), (64, 8), (128, widest)];
        let long = TILES.into_iter().filter(|&tiles| tiles <= widest);
        let blocks = short.into_iter().chain(long.map(|tiles| (most, tiles)));
        for (tokens, tiles, ahead) in blocks.flat_map(|(n, t)| [(n, t, false), (n, t, true)]) {
            let [rows, count] = [n, tokens].map(|n| n as u32);
            let matrix = dense(weights, tiles, ahead);
            let kernel = int8_product(bench.target, matrix, k as u32, Int8Out::Plain).unwrap();
            let module = bench.load(&kernel);
            let grid = int8_dense_grid(weights, tiles, Int8Out::Plain, [rows, count]).unwrap();
            let ms = time(&bench, runs, &|run| {
                let args = [
                    Arg::Ptr(&copies[run]),
                    Arg::Ptr(&input),
                    Arg::Ptr(&out),
                    Arg::U32(rows),
                    Arg::U32(count),
                ];
                module.launch(&grid, &args, None).unwrap();
            });
            let registers = module.attributes().registers;
            let rate = 2e-9 * (n * k * tokens) as f64 / ms;
            let read = stored.len() as f64 * 1e-6 / ms;
            eprintln!(
                "{weights:?} [{n}, {k}] over {tokens} tiles {tiles} ahead {ahead}: {ms:.4} ms, {rate:.1} TOP/s, \
                 the matrix at {read:.0} GB/s, {registers} registers"
            );
        }
        let tokens = most;
        let [rows, count] = [n, tokens].map(|n| n as u32);
        let products = 2e-9 * (n * k * tokens) as f64;
        let case = format!("{weights:?} [{n}, {k}] over {tokens}");
        let plain: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = bench.buffer(&plain);
        let sizes = [stored.len(), plain.len(), 4 * n * tokens].map(|n| n as u64);
        let code = definition::code(weights);
        let exact = prefill_product(bench.target, code, k as u32, [rows, count], sizes, false);
        let (kernel, grid) = exact.unwrap();
        let module = bench.load(&kernel);
        let ms = time(&bench, 1, &|run| {
            let args = [
                Arg::Ptr(&copies[run]),
                Arg::Ptr(&input),
                Arg::Ptr(&out),
                Arg::U32(rows),
                Arg::U32(count),
            ];
            module.launch(&grid, &args, None).unwrap();
        });
        eprintln!("{case} exact: {ms:.3} ms, {:.1} TOP/s", products / ms);
    }
}

/// The same for the picks of a prompt block of 1,024 tokens over 512 experts, ten a token.
#[test]
#[ignore = "opens card 0"]
fn picks_are_timed_beside_the_exact_product() {
    use crate::emitter::kernels::nano_prefill::experts::{
        Matrices, expert_tiles, tile_descriptors, tile_header,
    };
    let mut bench = Bench::open();
    let (experts, tokens, runs) = (512, 1024, 3);
    for weights in [
        Int8Weights::Mxfp4,
        Int8Weights::Iq3S,
        Int8Weights::Iq3Xxs,
        Int8Weights::Iq2S,
        Int8Weights::Iq2Xs,
        Int8Weights::Iq2Xxs,
        Int8Weights::Iq1S,
    ] {
        let table = tabled(&bench, weights);
        for (k, n, out) in [(768, 4096, Int8Out::Activated), (4096, 768, Int8Out::Plain)] {
            let one = bench.noise.matrix(weights, [n, k]);
            let bank = bench.card.alloc(experts * one.len()).unwrap();
            for i in 0..experts {
                bank.view(i * one.len(), one.len())
                    .unwrap()
                    .write(&one)
                    .unwrap();
            }
            let mut jobs: Vec<_> = (0..10 * tokens)
                .map(|i| (bench.noise.next() as usize % experts, i / 10))
                .collect();
            jobs.sort_unstable();
            jobs.dedup();
            let x = bench.noise.row(tokens * k);
            let shape = [k, n].map(|n| n as u32);
            let to = bench.card.alloc(jobs.len() * 4 * n).unwrap();
            let products = 2e-9 * (n * k * jobs.len()) as f64;
            let case = format!("{weights:?} [{n}, {k}] {} jobs", jobs.len());

            let input = coded(&x, k);
            let mut packet = vec![0; int8_header(&jobs)];
            let (at, sizes) = (packet.len(), [input.len(), jobs.len() * out.line(n)]);
            let size = bank.len() as u64;
            let grid = int8_descriptors((weights, shape), size, &jobs, out, at, sizes, &mut packet);
            packet.extend(&input);
            let packet = bench.buffer(&packet);
            let kernel = int8_product(bench.target, routed(weights), k as u32, out).unwrap();
            let module = bench.load(&kernel);
            let mut args = vec![
                Arg::Ptr(&bank),
                Arg::Ptr(&packet),
                Arg::Ptr(&to),
                Arg::U32(n as u32),
            ];
            args.extend(table.as_ref().map(Arg::Ptr));
            let grid = grid.unwrap();
            let ms = time(&bench, runs, &|_| {
                module.launch(&grid, &args, None).unwrap()
            });
            let (rate, read) = (products / ms, bank.len() as f64 * 1e-6 / ms);
            let registers = module.attributes().registers;
            eprintln!(
                "{case}: {ms:.3} ms, {rate:.1} TOP/s, the bank at {read:.0} GB/s, {registers} registers"
            );

            let mut packet = vec![0; tile_header(&jobs)];
            let from = Matrices {
                ggml: definition::code(weights),
                columns: k as u32,
                rows: n as u32,
                bytes: size,
            };
            let sizes = [4 * x.len(), jobs.len() * 4 * n];
            let grid = tile_descriptors(from, &jobs, sizes, &mut packet).unwrap();
            packet.extend(x.iter().flat_map(|v| v.to_le_bytes()));
            let packet = bench.buffer(&packet);
            let (code, up) = (definition::code(weights), out == Int8Out::Activated);
            let module = bench.load(&expert_tiles(bench.target, code, k as u32, up).unwrap());
            args[1] = Arg::Ptr(&packet);
            let ms = time(&bench, 1, &|_| module.launch(&grid, &args, None).unwrap());
            eprintln!("{case} exact: {ms:.3} ms, {:.1} TOP/s", products / ms);
        }
    }
}
