// =============================================================================
// File: card.rs
// Description: The INT8 prompt products on a card against their definition, in every tile and a row alone, and their time.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::int8::tests::card -- --ignored
// =============================================================================

//! Every other GPU process of the card must be stopped first.

use super::*;
use crate::driver::{Arg, Card, DeviceBuffer, Driver, GrowableBuffer, LoadedKernel, ModuleMap};
use std::sync::Arc;
use tenta_execution_artifact::{LineOrder, turn_mxfp4_tiles};
use tenta_quant::coarse_rows;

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
        loaded.unwrap_or_else(|e| panic!("{}: {e:?}", kernel.descriptor.name))
    }

    fn buffer(&self, bytes: &[u8]) -> DeviceBuffer {
        let buffer = self.card.alloc(bytes.len()).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    }

    /// `bytes` where a mapping begins and, in a mapping of their own, where it ends, with nothing mapped before and behind either: a
    /// read outside them is a fault. The first of the answer holds the memory of the others.
    fn at_the_edges(&self, bytes: &[u8]) -> ([GrowableBuffer; 2], [DeviceBuffer; 2]) {
        let granule = self.card.growable_granule().unwrap();
        let mapped = bytes.len().next_multiple_of(granule);
        let edges = [granule, granule + mapped - bytes.len()].map(|at| {
            let mut range = self.card.reserve_growable(mapped + 2 * granule, 1).unwrap();
            range.map(granule, mapped).unwrap();
            let edge = range.buffer().alias(at, bytes.len()).unwrap();
            edge.write(bytes).unwrap();
            (range, edge)
        });
        let [(first, begins), (last, ends)] = edges;
        ([first, last], [begins, ends])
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
    (weights, bank): (Int8Weights, &[Vec<Group>]),
    token: &[f32],
    case: &str,
) {
    let token = blocks(token);
    let n = bank.len();
    for r in some(n) {
        let sum = answer(weights, &bank[r], &token);
        if out == Int8Out::Plain {
            let own = f32::from_le_bytes(line.as_chunks::<4>().0[r]);
            assert_eq!(own.to_bits(), sum.to_bits(), "{case} row {r}");
            continue;
        }
        if out == Int8Out::Halves {
            let own = u16::from_le_bytes(line.as_chunks::<2>().0[r]);
            assert_eq!(own, tenta_quant::f32_to_fp16(sum), "{case} row {r}");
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
    for weights in ALL.into_iter().chain([Int8Weights::Spans]) {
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
                (130, Int8Out::Halves),
                (200, Int8Out::Activated),
            ] {
                if out == Int8Out::Activated && n % 128 != 0 {
                    continue;
                }
                let x = bench.noise.row(tokens * k);
                // A tile may read behind the last token, where nothing is a number.
                let mut rows = coded(&x, k);
                let step = int8_row_bytes(k);
                rows.resize(rows.len() + 192 * step, 0xff);
                let input = bench.buffer(&rows);
                let line = out.line(Int8Codes::Eight, n);
                let run = |(tiles, ahead): (u32, bool), first: usize, count: usize| {
                    let matrix = dense((weights, out), tiles, ahead);
                    let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
                    let module = bench.load(&kernel);
                    let grid = int8_dense_grid(matrix, out, [n as u32, count as u32]);
                    let reads = int8_dense_tokens(matrix, count);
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
                    holds_some(
                        line,
                        out,
                        (weights, &own),
                        token,
                        &format!("{case} token {t}"),
                    );
                }
                let widest = weights.widest(bench.target, out);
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

/// The tensor maps of the tile of boxes over a matrix of `[rows, columns]` and so many tokens.
fn box_maps(
    bench: &Bench,
    [bank, input]: [&crate::driver::DeviceView<'_>; 2],
    [n, k, count]: [usize; 3],
) -> [[u8; 128]; 3] {
    let scales = input.part(k, count * int8_row_bytes(k) - k).unwrap();
    let views = [bank, input, &scales].into_iter().zip([n, count, count]);
    let maps = int8_boxes(k as u32).into_iter().zip(views);
    let maps: Vec<_> = maps
        .map(|(own, (view, rows))| {
            let [inner, stride] = [own.inner, own.stride].map(u64::from);
            let map = bench.card.encode_tensor_map_2d(
                view,
                inner,
                rows as u64,
                stride,
                own.width,
                own.rows,
                own.swizzle,
            );
            map.unwrap()
        })
        .collect();
    maps.try_into().unwrap()
}

/// Every matrix of a prompt that the card copies with one scale a span, `[rows, columns]` and what is stored of it, and some
/// whose last box of rows begins inside the one before.
const SPANNED: [([usize; 2], Int8Out); 12] = [
    ([9216, 3072], Int8Out::Activated),
    ([3072, 9216], Int8Out::Plain),
    ([3072, 3072], Int8Out::Halves),
    ([1536, 3072], Int8Out::Activated),
    ([3072, 1536], Int8Out::Plain),
    ([768, 3072], Int8Out::Plain),
    ([3072, 768], Int8Out::Plain),
    ([4096, 3072], Int8Out::Plain),
    ([3072, 4096], Int8Out::Plain),
    ([224, 256], Int8Out::Plain),
    ([130, 1536], Int8Out::Halves),
    ([128, 512], Int8Out::Activated),
];

#[test]
#[ignore = "opens card 0"]
fn a_tile_of_boxes_has_the_other_tiles_bits() {
    let mut bench = Bench::open();
    if !int8_boxed(bench.target, Int8Weights::Spans, 24) {
        eprintln!("this card has no tile of boxes");
        return;
    }
    let other = |out| dense((Int8Weights::Spans, out), 8, false);
    for ([n, k], out) in SPANNED {
        let stored = bench.noise.matrix(Int8Weights::Spans, [n, k]);
        let bank = bench.buffer(&stored);
        let most = 600;
        let mut x = bench.noise.row(most * k);
        // a row of zeros and a row with no number, which no other row may know
        x[5 * k..6 * k].fill(0.);
        x[300 * k + 40] = f32::NAN;
        let step = int8_row_bytes(k);
        let mut rows = coded(&x, k);
        rows.resize(rows.len() + 192 * step, 0xff);
        let input = bench.buffer(&rows);
        let line = out.line(Int8Codes::Eight, n);
        let [own, today] = [BOXES, other(out)].map(|matrix| {
            let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
            (matrix, bench.load(&kernel))
        });
        let run = |(matrix, module): &(Int8Matrix, Arc<LoadedKernel>), first, count: usize| {
            let grid = int8_dense_grid(*matrix, out, [n as u32, count as u32]).unwrap();
            let reads = int8_dense_tokens(*matrix, count);
            let rows = input.view(first * step, reads * step).unwrap();
            let boxed = matrix.form == Int8Form::Boxes;
            let whole = bank.view(0, bank.len()).unwrap();
            let maps = boxed.then(|| box_maps(&bench, [&whole, &rows], [n, k, count]));
            bench.answer(count * line, |to| {
                let mut args = vec![
                    Arg::Ptr(&bank),
                    Arg::View(&rows),
                    Arg::View(to),
                    Arg::U32(n as u32),
                    Arg::U32(count as u32),
                ];
                args.extend(maps.iter().flatten().map(Arg::Map));
                module.launch(&grid, &args, None).unwrap();
            })
        };
        let right = run(&today, 0, most);
        for (first, count) in [(0, most), (0, 1), (7, 192), (100, 257), (3, 576), (599, 1)] {
            let answer = run(&own, first, count);
            let wrong = answer
                .chunks_exact(line)
                .zip(right[first * line..].chunks_exact(line))
                .position(|(a, b)| a != b);
            assert_eq!(
                wrong, None,
                "[{n}, {k}] {out:?} {count} tokens from {first}"
            );
        }
        eprintln!("[{n}, {k}] {out:?}: equal");
    }
}

/// A diagnostic, never a gate result: the tile of boxes beside today's over the blocks of a long prompt, kernel time alone.
#[test]
#[ignore = "opens card 0"]
fn boxes_are_timed_beside_the_tile_of_lanes() {
    let mut bench = Bench::open();
    let most = 2048;
    for ([n, k], out) in SPANNED.into_iter().filter(|([n, _], _)| *n >= 768) {
        let stored = bench.noise.matrix(Int8Weights::Spans, [n, k]);
        let bank = bench.buffer(&stored);
        let step = int8_row_bytes(k);
        let few = coded(&bench.noise.row(256 * k), k);
        let input = bench.buffer(&few.repeat((most + 192) / 256 + 1));
        let to = bench
            .card
            .alloc(most * out.line(Int8Codes::Eight, n))
            .unwrap();
        let lanes = dense((Int8Weights::Spans, out), 24, false);
        let programs = [lanes, BOXES].map(|matrix| {
            let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
            (matrix, bench.load(&kernel))
        });
        for tokens in [2048usize, 1024, 400, 257] {
            let ms = |(matrix, module): &(Int8Matrix, Arc<LoadedKernel>)| {
                let grid = int8_dense_grid(*matrix, out, [n as u32, tokens as u32]).unwrap();
                let reads = int8_dense_tokens(*matrix, tokens);
                let rows = input.view(0, reads * step).unwrap();
                let whole = bank.view(0, bank.len()).unwrap();
                let boxed = matrix.form == Int8Form::Boxes;
                let maps = boxed.then(|| box_maps(&bench, [&whole, &rows], [n, k, tokens]));
                time(&bench, 40, &|_| {
                    let mut args = vec![
                        Arg::Ptr(&bank),
                        Arg::View(&rows),
                        Arg::Ptr(&to),
                        Arg::U32(n as u32),
                        Arg::U32(tokens as u32),
                    ];
                    args.extend(maps.iter().flatten().map(Arg::Map));
                    module.launch(&grid, &args, None).unwrap();
                })
            };
            let rounds: Vec<_> = (0..3)
                .map(|_| [ms(&programs[0]), ms(&programs[1])])
                .collect();
            let [lanes, boxes] = [0, 1].map(|i| {
                let mut own: Vec<_> = rounds.iter().map(|round| round[i]).collect();
                own.sort_by(f64::total_cmp);
                own[1]
            });
            eprintln!(
                "[{n}, {k}] {out:?} over {tokens}: lanes {lanes:.4} ms, boxes {boxes:.4} ms, {:+.1} %, {} and {} registers",
                100. * (boxes / lanes - 1.),
                programs[0].1.attributes().registers,
                programs[1].1.attributes().registers
            );
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn a_decode_row_has_the_shared_definitions_bits_alone_and_among_31_others() {
    let mut bench = Bench::open();
    let coder = bench.load(&int8_rows(bench.target, Int8Codes::Sixteen).unwrap());
    let codes = Int8Codes::Sixteen;
    for weights in ALL {
        let table = tabled(&bench, weights);
        for [k, n] in [
            [768, 3072],
            [1536, 72],
            [3072, 224],
            [4096, 16],
            [12288, 130],
        ] {
            let stored = bench.noise.matrix(weights, [n, k]);
            let bank = bench.buffer(&stored);
            let seats = 32;
            let mut x = bench.noise.row(seats * k);
            // the last seat has no number, and no other seat may know
            x[(seats - 1) * k + 40] = f32::NAN;
            let plain: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let plain = bench.buffer(&plain);
            let raised = bench.buffer(&[0; 4 * 40]);
            let step = codes.row_bytes(k);
            // a tile reads whole, and behind the last seat nothing is a number
            let input = bench.card.alloc(2 * seats * step).unwrap();
            input.fill(0xff).unwrap();
            let grid = int8_rows_grid([k as u32, seats as u32]).unwrap();
            let args = [
                Arg::Ptr(&plain),
                Arg::View(&input.view(0, seats * step).unwrap()),
                Arg::Ptr(&raised),
                Arg::U32(k as u32),
            ];
            coder.launch(&grid, &args, None).unwrap();
            for out in [Int8Out::Plain, Int8Out::Activated] {
                if out == Int8Out::Activated && n % 128 != 0 {
                    continue;
                }
                let line = out.line(codes, n);
                let programs = [1, 2, 4, 8].map(|tiles| {
                    let matrix = wide(weights, tiles, true);
                    let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
                    (matrix, bench.load(&kernel))
                });
                let run = |tiles: usize, first: usize, count: usize| {
                    let (matrix, module) = &programs[tiles.ilog2() as usize];
                    let grid = int8_dense_grid(*matrix, out, [n as u32, count as u32]);
                    let reads = int8_dense_tokens(*matrix, count);
                    let rows = input.view(first * step, reads * step).unwrap();
                    bench.answer(count * line, |to| {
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
                let case = format!("{weights:?} [{n}, {k}] {out:?}");
                let alone: Vec<u8> = (0..seats).flat_map(|seat| run(1, seat, 1)).collect();
                for seat in [0, 17, seats - 1] {
                    let line = &alone[seat * line..][..line];
                    let sums = int16_answers(weights, &stored, &x[seat * k..][..k]);
                    if out == Int8Out::Plain || seat + 1 < seats {
                        holds_sums(line, out, codes, &sums, &format!("{case} seat {seat}"));
                    }
                }
                for count in 1..=32 {
                    for tiles in [1, 2, 4, 8] {
                        // the seats up to the first one's place that a whole tile still reads
                        let first = (seats - count) / 4 * 4;
                        let own = &alone[first * line..][..count * line];
                        let same = run(tiles, first, count) == own;
                        assert!(
                            same,
                            "{case} {count} seats from {first} in tiles of {tiles}"
                        );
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
    let files = ALL.into_iter().map(|weights| (weights, weights));
    for (weights, file) in files.chain([(Int8Weights::Mxfp4Columns, Int8Weights::Mxfp4)]) {
        let table = tabled(&bench, weights);
        for (k, n, out) in [(768, 4096, Int8Out::Activated), (4096, 768, Int8Out::Plain)] {
            // the engine turns a bank of down matrices alone
            if weights != file && out != Int8Out::Plain {
                continue;
            }
            let experts = 5;
            let mut stored = bench.noise.matrix(file, [experts * n, k]);
            let own = all_groups(file, &stored, k);
            if weights != file {
                let rows = stored.clone();
                turn_mxfp4_tiles(LineOrder::Plain, &rows, k, &mut stored).unwrap();
            }
            let bank = bench.buffer(&stored);
            let tokens = 141;
            let x = bench.noise.row(tokens * k);
            let rows = coded(&x, k);
            let line = out.line(Int8Codes::Eight, n);
            let tiles = [8, weights.picked(bench.target)].map(|tiles| {
                let matrix = picking(weights, tiles);
                let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
                (matrix, bench.load(&kernel))
            });
            let run = |jobs: &[(usize, usize)], gap: usize, wide: usize| {
                let (matrix, module) = &tiles[wide];
                let matrix = *matrix;
                let header = int8_header(matrix, jobs);
                let mut packet = vec![0; header + gap];
                let shape = [k as u32, n as u32];
                let sizes = [rows.len(), jobs.len() * line];
                let (at, size) = (header + gap, bank.len() as u64);
                let to = &mut packet[..header];
                let grid = int8_descriptors((matrix, shape), size, jobs, out, at, sizes, to);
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
            // full tiles and parts of one, of either width
            let picks = [
                (4, 0..141),
                (0, 3..12),
                (2, 36..37),
                (1, 11..28),
                (3, 0..70),
            ];
            let jobs: Vec<_> = picks
                .into_iter()
                .flat_map(|(id, tokens)| tokens.map(move |t| (id, t)))
                .collect();
            let together = run(&jobs, 0, 0);
            assert!(together == run(&jobs, 4096, 0), "rows behind a gap");
            assert!(together == run(&jobs, 0, 1), "tiles of the other width");
            for (i, &(id, t)) in jobs.iter().enumerate() {
                let line = &together[i * line..][..line];
                let case = format!("{weights:?} expert {id} token {t}");
                let rows = &own[id * n..][..n];
                holds_some(line, out, (file, rows), &x[t * k..][..k], &case);
                if i % 23 == 0 {
                    assert!(line == run(&[(id, t)], 0, i / 23 % 2), "{case} alone");
                }
            }
        }
    }
}

/// The lines of the FP32 rows at `input` over `banks`, each with its rows, by one launch of a program of few rows.
fn alone(
    bench: &Bench,
    (matrix, columns, out): (Int8Matrix, usize, Int8Out),
    input: &DeviceBuffer,
    banks: &[(DeviceBuffer, usize)],
    table: Option<&DeviceBuffer>,
) -> Vec<Vec<u8>> {
    let kernel = int8_product(bench.target, matrix, columns as u32, out).unwrap();
    let module = bench.load(&kernel);
    let tokens = walked(matrix);
    let rows: Vec<_> = banks.iter().map(|bank| bank.1 as u32).collect();
    let (grid, firsts, turns) = int8_lone_grid(
        matrix,
        columns as u32,
        &rows,
        bench.card.info().multiprocessors,
    )
    .unwrap();
    let ends: Vec<_> = rows
        .iter()
        .scan(0, |end, &rows| {
            *end += 4 * rows as usize * tokens;
            Some(*end)
        })
        .collect();
    let line = |part: usize| [ends[part] - 4 * banks[part].1 * tokens, ends[part]];
    let all = bench.answer(ends[banks.len() - 1], |to| {
        let of = |part: usize| Arg::U64(to.address() + line(part)[0] as u64);
        let mut args = vec![
            Arg::Ptr(&banks[0].0),
            Arg::Ptr(input),
            of(0),
            Arg::U32(rows[0]),
        ];
        args.extend(table.map(Arg::Ptr));
        for part in 1..banks.len() {
            let words = [rows[part], firsts[part]].map(Arg::U32);
            args.extend([Arg::Ptr(&banks[part].0), of(part)]);
            args.extend(words);
        }
        args.extend(turns.map(Arg::U32));
        module.launch(&grid, &args, None).unwrap();
    });
    (0..banks.len())
        .map(|part| all[line(part)[0]..line(part)[1]].to_vec())
        .collect()
}

#[test]
#[ignore = "opens card 0"]
fn a_lone_row_has_the_bits_that_it_has_among_others() {
    let mut bench = Bench::open();
    let codes = Int8Codes::Sixteen;
    let coder = bench.load(&int8_rows(bench.target, codes).unwrap());
    let raised = bench.buffer(&[0; 4 * 40]);
    for weights in ALL {
        let table = tabled(&bench, weights);
        for (columns, parts, out) in [
            (3072, vec![3072, 9216, 4608, 72, 24, 1536], Int8Out::Plain),
            (3072, vec![4096, 256], Int8Out::Plain),
            (1536, vec![3072], Int8Out::Plain),
            (12288, vec![3072], Int8Out::Plain),
            (768, vec![3072], Int8Out::Plain),
            (3072, vec![12288], Int8Out::Activated),
        ] {
            let mut all = bench.noise.row(MOST_WALKED as usize * columns);
            if parts.len() == 2 {
                all[40] = f32::INFINITY;
            }
            let x = &all[..columns];
            let bytes = |x: &[f32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            let input = bench.buffer(&bytes(&all));
            let banks: Vec<_> = parts
                .iter()
                .map(|&rows| {
                    let stored = bench.noise.matrix(weights, [rows, columns]);
                    (bench.buffer(&stored), rows)
                })
                .collect();
            let own: Vec<_> = all
                .chunks_exact(columns)
                .map(|x| {
                    let shape = (lone(weights, banks.len()), columns, out);
                    alone(
                        &bench,
                        shape,
                        &bench.buffer(&bytes(x)),
                        &banks,
                        table.as_ref(),
                    )
                })
                .collect();
            for matrix in lones(weights, banks.len()).into_iter().skip(1) {
                let shape = (matrix, columns, out);
                let answers = alone(&bench, shape, &input, &banks, table.as_ref());
                for (part, lines) in answers.iter().enumerate() {
                    let rows = lines.chunks_exact(4 * parts[part]);
                    for (token, line) in rows.enumerate() {
                        assert!(
                            line == own[token][part],
                            "{matrix:?} {columns} {parts:?} {out:?}: row {token}"
                        );
                    }
                }
            }
            let lines = &own[0];
            let mut among = int16_coded(x, columns);
            among.resize(4 * codes.row_bytes(columns), 0xff);
            let among = bench.buffer(&among);
            for ((bank, rows), line) in banks.iter().zip(lines) {
                let case = format!("{weights:?} [{rows}, {columns}] {out:?}");
                let matrix = wide(weights, 1, true);
                let kernel = int8_product(bench.target, matrix, columns as u32, out).unwrap();
                let module = bench.load(&kernel);
                let grid = int8_dense_grid(matrix, out, [*rows as u32, 1]).unwrap();
                let tile = bench.answer(out.line(codes, *rows), |to| {
                    let mut args = vec![Arg::Ptr(bank), Arg::Ptr(&among), Arg::View(to)];
                    args.extend([*rows as u32, 1].map(Arg::U32));
                    args.extend(table.as_ref().map(Arg::Ptr));
                    module.launch(&grid, &args, None).unwrap();
                });
                if out == Int8Out::Plain {
                    assert!(line == &tile, "{case}");
                    continue;
                }
                // a tile stores the codes of the numbers that a lone row's line has
                let line = bench.buffer(line);
                let own = bench.card.alloc(tile.len()).unwrap();
                own.write(&tile).unwrap();
                let grid = int8_rows_grid([*rows as u32, 1]).unwrap();
                let args = [
                    Arg::Ptr(&line),
                    Arg::Ptr(&own),
                    Arg::Ptr(&raised),
                    Arg::U32(*rows as u32),
                ];
                coder.launch(&grid, &args, None).unwrap();
                let mut read = vec![0; tile.len()];
                own.read(&mut read).unwrap();
                assert!(read == tile, "{case}");
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn a_decode_rows_pick_has_the_shared_definitions_bits_alone_and_in_every_tile() {
    let mut bench = Bench::open();
    let codes = Int8Codes::Sixteen;
    for weights in ALL {
        let table = tabled(&bench, weights);
        for (k, n, out) in [(768, 4096, Int8Out::Activated), (4096, 768, Int8Out::Plain)] {
            let stored = bench.noise.matrix(weights, [5 * n, k]);
            let size = stored.len() / 5;
            let bank = bench.buffer(&stored);
            let mut x = bench.noise.row(32 * k);
            if out == Int8Out::Plain {
                x[31 * k + 40] = f32::NAN;
            }
            let rows = int16_coded(&x, k);
            let matrix = Int8Matrix {
                codes,
                ..routed(weights)
            };
            let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
            let module = bench.load(&kernel);
            let line = out.line(codes, n);
            let run = |jobs: &[(usize, usize)]| {
                let (packet, tiles) = picked(jobs, size, codes.row_bytes(k), &rows);
                let packet = bench.buffer(&packet);
                let grid = int8_picks_grid(matrix, [k as u32, n as u32], out, tiles);
                bench.answer(jobs.len() * line, |to| {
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
            // all 32 seats on one matrix, then tiles of three, two and one
            let picks = [(4, 0..32), (0, 3..10), (2, 30..32), (1, 11..12)];
            let jobs: Vec<_> = picks
                .into_iter()
                .flat_map(|(id, seats)| seats.map(move |seat| (id, seat)))
                .collect();
            let together = run(&jobs);
            for (i, &(id, seat)) in jobs.iter().enumerate() {
                let own = &together[i * line..][..line];
                let case = format!("{weights:?} [{n}, {k}] expert {id} seat {seat}");
                assert!(own == run(&[(id, seat)]), "{case} alone");
                if i % 9 == 0 {
                    let matrix = &stored[id * size..][..size];
                    let sums = int16_answers(weights, matrix, &x[seat * k..][..k]);
                    holds_sums(own, out, codes, &sums, &case);
                }
            }
        }
    }
}

#[test]
#[ignore = "opens card 0"]
fn rows_are_coded_as_the_host_codes_them_and_no_number_is_raised() {
    let mut bench = Bench::open();
    let codes = [Int8Codes::Eight, Int8Codes::Sixteen];
    let sizes = [[256, 1], [768, 3], [3072, 5]];
    for (codes, [columns, tokens]) in codes.into_iter().flat_map(|c| sizes.map(|s| (c, s))) {
        let module = bench.load(&int8_rows(bench.target, codes).unwrap());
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
            let answer = bench.answer(tokens * codes.row_bytes(columns), |to| {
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
        let (mut answer, raised) = run(&x);
        let own = match codes {
            Int8Codes::Eight => coded(&x, columns),
            Int8Codes::Sixteen => {
                // no program reads or writes the scales behind the high halves
                let own = int16_coded(&x, columns);
                let spare = columns / 8;
                let rows = answer.chunks_exact_mut(codes.row_bytes(columns));
                for (row, own) in rows.zip(own.chunks_exact(codes.row_bytes(columns))) {
                    let at = row.len() - spare;
                    row[at..].copy_from_slice(&own[at..]);
                }
                own
            }
        };
        assert!(answer == own, "{codes:?} {columns}");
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

/// The copy with one scale a span has the host definition's bytes, over matrices of a prompt's shapes.
#[test]
#[ignore = "opens card 0"]
fn a_copy_with_one_scale_a_span_has_the_hosts_bytes() {
    let mut bench = Bench::open();
    let module = bench.load(&int8_spans(bench.target).unwrap());
    for [columns, rows] in [[768, 3072], [3072, 224], [12288, 131]] {
        let file = bench.noise.matrix(Int8Weights::Q8_0, [rows, columns]);
        let own = spanned(&file, columns);
        let bank = bench.buffer(&file);
        let shape = [columns, rows].map(|n| n as u32);
        let grid = int8_spans_grid(shape).unwrap();
        let answer = bench.answer(own.len(), |to| {
            let args = [Arg::Ptr(&bank), Arg::View(to), Arg::U32(shape[0])];
            module.launch(&grid, &args, None).unwrap();
        });
        assert!(answer == own, "[{rows}, {columns}]");
    }
}

/// Counts, over every FP32 number that there is, where a tile's own activation is not a 256th of the shared one, where its
/// scale and its factor of a largest value of such are not the shared ones, and how many largest values there were.
/// Below 2^-126 the 256th loses bits, but no scale is less than 2^-100, so either value is code 0 and both count as none.
fn counts(target: Target) -> PtxKernel {
    use super::super::{activate, block_scale};
    let mut k = KernelBuilder::new(target, "nano_counts").unwrap();
    k.exact_block([256, 1, 1]).unwrap();
    k.param("out", ArgKind::Ptr).unwrap();
    let out = k.ld_param("out").unwrap();
    let [first, i, bits, tmp] = [0; 4].map(|_| k.reg(RegClass::B32));
    let counted = [0; 4].map(|_| k.reg(RegClass::B32));
    let [long, short, most, whole] = [0; 4].map(|_| k.reg(RegClass::F32));
    let [p, q, none] = [0; 3].map(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {first}, %tid.x;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {first}, {tmp}, 256, {first};"));
    k.line(format!("mul.lo.u32 {first}, {first}, 4096;"));
    for reg in counted.iter().chain([&i]) {
        k.line(format!("mov.b32 {reg}, 0;"));
    }
    k.label("next").unwrap();
    k.line(format!("add.u32 {bits}, {first}, {i};"));
    for x in [long, short, most] {
        k.line(format!("mov.b32 {x}, {bits};"));
    }
    crate::emitter::kernels::nano_prefill::activated(&mut k, long);
    activate::activated(&mut k, short);
    k.line(format!("setp.lt.f32 {p}, {short}, 0f00800000;"));
    k.line(format!("@{p} mov.b32 {short}, 0f00000000;"));
    k.line(format!("setp.lt.f32 {p}, {long}, 0f04800000;"));
    k.line(format!("@{p} mov.b32 {long}, 0f00000000;"));
    k.line(format!("mul.rn.f32 {short}, {short}, 0f43800000;"));
    k.line(format!("mul.rn.f32 {whole}, {most}, 0f43800000;"));
    let shared = block_scale(&mut k, Int8Codes::Eight, whole);
    let [scale, by] = activate::scale(&mut k, most);
    k.line(format!("mul.rn.f32 {by}, {by}, 0f3B800000;"));
    // no activated sum is negative or above 256, so what is, has no scale to compare
    k.line(format!("setp.geu.f32 {p}, {most}, 0f00000000;"));
    k.line(format!("setp.gt.f32 {q}, {most}, 0f3F800000;"));
    k.line(format!("not.pred {q}, {q};"));
    k.line(format!("and.pred {q}, {p}, {q};"));
    let pairs = [[long, short], [shared[0], scale], [shared[1], by]];
    for (at, pair) in pairs.into_iter().enumerate() {
        // no number has one form here
        let [a, b] = pair.map(|x| {
            let form = k.reg(RegClass::B32);
            k.line(format!("mov.b32 {form}, {x};"));
            k.line(format!("testp.notanumber.f32 {none}, {x};"));
            k.line(format!("@{none} mov.b32 {form}, 0x7fc00000;"));
            form
        });
        k.line(format!("setp.ne.u32 {p}, {a}, {b};"));
        if at > 0 {
            k.line(format!("and.pred {p}, {p}, {q};"));
        }
        k.line(format!("@{p} add.u32 {}, {}, 1;", counted[at], counted[at]));
    }
    k.line(format!("@{q} add.u32 {}, {}, 1;", counted[3], counted[3]));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line(format!("setp.lt.u32 {p}, {i}, 4096;"));
    k.line(format!("@{p} bra next;"));
    for (at, count) in counted.into_iter().enumerate() {
        k.line(format!(
            "atom.global.add.u32 {tmp}, [{out}+{}], {count};",
            4 * at
        ));
    }
    k.line("ret;");
    k.finish().unwrap()
}

/// A tile's activation and scales have the shared ones' bits for every number.
#[test]
#[ignore = "opens card 0"]
fn an_activated_sum_and_its_scale_have_the_shared_bits_for_every_number() {
    let bench = Bench::open();
    let module = bench.load(&counts(bench.target));
    let out = bench.buffer(&[0; 16]);
    let grid = LaunchConfig {
        grid: [4096, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    };
    module.launch(&grid, &[Arg::Ptr(&out)], None).unwrap();
    let mut words = [0; 16];
    out.read(&mut words).unwrap();
    let words: Vec<_> = words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    // zero to one, the negative zero, and what is no number
    let largest = 0x3f80_0001 + 1 + 2 * 0x7f_ffff;
    assert_eq!(words, [0, 0, 0, largest]);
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
        (Int8Weights::Spans, 3072, 9216),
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
        // the widest tile reads whole ones, behind the last token too
        let mut rows = coded(&x, k);
        rows.resize(rows.len() + 192 * int8_row_bytes(k), 0);
        let input = bench.buffer(&rows);
        let out = bench.card.alloc(4 * n * most).unwrap();
        let widest = weights.widest(bench.target, Int8Out::Plain);
        // short blocks in the tile that holds them, a long one in every tile
        let short = [(1, 2), (16, 2), (32, 4), (39, 8), (64, 8), (128, widest)];
        let long = TILES.into_iter().filter(|&tiles| tiles <= widest);
        let blocks = short.into_iter().chain(long.map(|tiles| (most, tiles)));
        for (tokens, tiles, ahead) in blocks.flat_map(|(n, t)| [(n, t, false), (n, t, true)]) {
            let [rows, count] = [n, tokens].map(|n| n as u32);
            let matrix = dense((weights, Int8Out::Plain), tiles, ahead);
            let kernel = int8_product(bench.target, matrix, k as u32, Int8Out::Plain).unwrap();
            let module = bench.load(&kernel);
            let grid = int8_dense_grid(matrix, Int8Out::Plain, [rows, count]).unwrap();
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
        // the copy is no encoding of a file, so no exact product reads it
        if weights == Int8Weights::Spans {
            continue;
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

/// Every matrix of a prompt that a card of a tensor group lays in the order of its lanes, `[rows, columns]` and what is stored of it.
const THREADED: [([usize; 2], Int8Out); 10] = [
    ([3072, 3072], Int8Out::Halves),
    ([9216, 3072], Int8Out::Halves),
    ([4608, 3072], Int8Out::Halves),
    ([1536, 3072], Int8Out::Plain),
    ([3072, 1536], Int8Out::Plain),
    ([12288, 3072], Int8Out::Activated),
    ([3072, 12288], Int8Out::Plain),
    ([4096, 3072], Int8Out::Activated),
    ([768, 3072], Int8Out::Plain),
    ([3072, 768], Int8Out::Plain),
];

/// A card lays every such matrix as the definition does, and its products have the bits of those over the file's rows for a block of
/// any length. The launches of either are timed in a row, the file's first and last: a diagnostic, never a gate result.
#[test]
#[ignore = "opens card 0"]
fn weights_in_the_order_of_the_lanes_leave_the_bits_of_the_file_on_a_card() {
    let mut bench = Bench::open();
    let lay = bench.load(&int8_threads(bench.target).unwrap());
    for ([n, k], out) in THREADED {
        let stored = bench.noise.matrix(Int8Weights::Q8_0, [n, k]);
        let file = bench.buffer(&stored);
        let own = bench.answer(stored.len(), |to| {
            let args = [Arg::Ptr(&file), Arg::View(to), Arg::U32(k as u32)];
            let grid = int8_threads_grid([k as u32, n as u32]).unwrap();
            lay.launch(&grid, &args, None).unwrap();
        });
        assert!(own == threaded(&stored, k), "[{n}, {k}] as laid");
        let runs = COLD.div_ceil(stored.len()).clamp(4, 24);
        let copies =
            [&stored, &own].map(|bytes| (0..runs).map(|_| bench.buffer(bytes)).collect::<Vec<_>>());
        let most = 1024;
        let mut rows = coded(&bench.noise.row(most * k), k);
        rows.resize(rows.len() + 192 * int8_row_bytes(k), 0xff);
        let input = bench.buffer(&rows);
        let line = out.line(Int8Codes::Eight, n);
        for tokens in [1, 8, 17, 64, 128, 256, 512, 1024] {
            let tiles = [2, 4, 8, 16];
            let tiles = *tiles.iter().find(|&&t| tokens <= 8 * t).unwrap_or(&16);
            let one = tokens <= 8 * tiles;
            let programs = [Int8Weights::Q8_0, Int8Weights::Threads].map(|weights| {
                let matrix = dense((weights, out), tiles as u32, one);
                let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
                let grid = int8_dense_grid(matrix, out, [n as u32, tokens as u32]);
                (bench.load(&kernel), grid.unwrap())
            });
            let launch = |of: usize, copy: usize, to: Arg<'_>| {
                let (module, grid) = &programs[of];
                let args = [
                    Arg::Ptr(&copies[of][copy]),
                    Arg::Ptr(&input),
                    to,
                    Arg::U32(n as u32),
                    Arg::U32(tokens as u32),
                ];
                module.launch(grid, &args, None).unwrap();
            };
            let answers =
                [0, 1].map(|of| bench.answer(tokens * line, |to| launch(of, 0, Arg::View(to))));
            let case = format!("[{n}, {k}] {out:?} over {tokens}");
            assert!(answers[0] == answers[1], "{case}");
            let room = bench.card.alloc(tokens * line).unwrap();
            let us = [0, 1, 1, 0]
                .map(|of| 1e3 * time(&bench, runs, &|run| launch(of, run, Arg::Ptr(&room))));
            let own = [0, 1].map(|of| {
                let own = programs[of].0.attributes();
                format!("{own:?}")
            });
            eprintln!(
                "{case}: file {:.1} {:.1}, lanes {:.1} {:.1} us; {} | {}",
                us[0], us[3], us[1], us[2], own[0], own[1]
            );
        }
    }
}

/// The laying of such a matrix and its products read nothing outside it: they run where its mapping begins and where it ends.
#[test]
#[ignore = "opens card 0"]
fn a_matrix_at_the_edges_of_its_mapping_is_all_that_is_read() {
    let mut bench = Bench::open();
    let lay = bench.load(&int8_threads(bench.target).unwrap());
    for ([n, k], out) in THREADED {
        let stored = bench.noise.matrix(Int8Weights::Q8_0, [n, k]);
        let own = threaded(&stored, k);
        let (_files, files) = bench.at_the_edges(&stored);
        for file in &files {
            let laid = bench.answer(stored.len(), |to| {
                let args = [Arg::Ptr(file), Arg::View(to), Arg::U32(k as u32)];
                let grid = int8_threads_grid([k as u32, n as u32]).unwrap();
                lay.launch(&grid, &args, None).unwrap();
            });
            assert!(laid == own, "[{n}, {k}] as laid");
        }
        let (_banks, banks) = bench.at_the_edges(&own);
        let mut rows = coded(&bench.noise.row(256 * k), k);
        rows.resize(rows.len() + 192 * int8_row_bytes(k), 0xff);
        let input = bench.buffer(&rows);
        let line = out.line(Int8Codes::Eight, n);
        for (tokens, tiles, ahead) in [
            (1, 2, true),
            (17, 4, true),
            (64, 8, true),
            (64, 8, false),
            (256, 16, false),
        ] {
            let matrix = dense((Int8Weights::Threads, out), tiles, ahead);
            let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
            let grid = int8_dense_grid(matrix, out, [n as u32, tokens as u32]).unwrap();
            let module = bench.load(&kernel);
            let [first, last] = [0, 1].map(|edge| {
                bench.answer(tokens * line, |to| {
                    let args = [
                        Arg::Ptr(&banks[edge]),
                        Arg::Ptr(&input),
                        Arg::View(to),
                        Arg::U32(n as u32),
                        Arg::U32(tokens as u32),
                    ];
                    module.launch(&grid, &args, None).unwrap();
                })
            });
            assert!(first == last, "[{n}, {k}] over {tokens}");
        }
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
        Int8Weights::Q8_0,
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
            let matrix = picking(weights, weights.picked(bench.target));
            let mut packet = vec![0; int8_header(matrix, &jobs)];
            let (at, sizes) = (
                packet.len(),
                [input.len(), jobs.len() * out.line(Int8Codes::Eight, n)],
            );
            let size = bank.len() as u64;
            let grid = int8_descriptors((matrix, shape), size, &jobs, out, at, sizes, &mut packet);
            packet.extend(&input);
            let packet = bench.buffer(&packet);
            let kernel = int8_product(bench.target, matrix, k as u32, out).unwrap();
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

            let (code, up) = (definition::code(weights), out == Int8Out::Activated);
            let Ok(exact) = expert_tiles(bench.target, code, k as u32, up) else {
                continue;
            };
            let mut packet = vec![0; tile_header(&jobs)];
            let from = Matrices {
                ggml: code,
                columns: k as u32,
                rows: n as u32,
                bytes: size,
            };
            let sizes = [4 * x.len(), jobs.len() * 4 * n];
            let grid = tile_descriptors(from, &jobs, sizes, &mut packet).unwrap();
            packet.extend(x.iter().flat_map(|v| v.to_le_bytes()));
            let packet = bench.buffer(&packet);
            let module = bench.load(&exact);
            args[1] = Arg::Ptr(&packet);
            let ms = time(&bench, 1, &|_| module.launch(&grid, &args, None).unwrap());
            eprintln!("{case} exact: {ms:.3} ms, {:.1} TOP/s", products / ms);
        }
    }
}

/// The programs of a proposal over noise: the copy, the candidates and the pick are those of the definitions, and a readout that
/// holds no number proposes none.
#[test]
#[ignore = "opens card 0"]
fn a_proposal_is_the_best_of_the_candidates_of_the_shared_definition() {
    let mut bench = Bench::open();
    let units = bench.card.info().multiprocessors;
    let (rows, columns, readouts) = (2048, 3072, 3);
    let mut answered = bench.noise.row(readouts * columns);
    answered[columns + 5] = f32::NAN;
    let plain: Vec<u8> = answered.iter().flat_map(|v| v.to_le_bytes()).collect();
    let input = bench.buffer(&plain);
    for weights in [
        Int8Weights::Q8_0,
        Int8Weights::Q5K,
        Int8Weights::Q6K,
        Int8Weights::Mxfp4,
        Int8Weights::Q4K,
        Int8Weights::Iq4Xs,
    ] {
        let shape = [rows as u32, columns as u32];
        assert!(coarse_takes(weights, shape));
        let stored = bench.noise.matrix(weights, [rows, columns]);
        let groups = all_groups(weights, &stored, columns);
        let decode = |row: usize, out: &mut [f32]| {
            let values = groups[row].iter().flat_map(|(codes, scale, least)| {
                codes.iter().map(move |&code| code as f32 * scale - least)
            });
            out.iter_mut()
                .zip(values)
                .for_each(|(to, value)| *to = value);
            Some(())
        };
        let mut copy = vec![0; coarse_rows::bytes(rows, columns)];
        coarse_rows::lay([rows, columns], decode, &mut copy).unwrap();
        let matrix = bench.buffer(&stored);
        let program = bench.load(&coarse_bands(bench.target, weights, columns as u32).unwrap());
        let grid = coarse_bands_grid(weights, shape).unwrap();
        let laid = bench.answer(copy.len(), |to| {
            let args = [Arg::Ptr(&matrix), Arg::View(to)];
            program.launch(&grid, &args, None).unwrap();
        });
        assert!(laid == copy, "{weights:?} copy");
        let bands = bench.buffer(&copy);
        let count = coarse_rows::count(rows);
        let planes = bench
            .card
            .alloc(readouts * coarse_planes_bytes(columns as u32))
            .unwrap();
        let picks = bench.card.alloc(readouts * 8).unwrap();
        let program = bench.load(&coarse_planes(bench.target, columns as u32).unwrap());
        let grid = coarse_planes_grid(columns as u32, readouts as u32);
        let args = [&input, &planes, &picks].map(Arg::Ptr);
        program.launch(&grid, &args, None).unwrap();
        let program = bench.load(&coarse_scan(bench.target, columns as u32).unwrap());
        let (grid, turns) = coarse_scan_grid([rows as u32, readouts as u32], units);
        let listed = bench.answer(readouts * count * 4, |to| {
            let mut args = vec![Arg::Ptr(&bands), Arg::Ptr(&planes), Arg::View(to)];
            args.extend([(rows / coarse_rows::POOL) as u32, turns].map(Arg::U32));
            program.launch(&grid, &args, None).unwrap();
        });
        // Three readouts leave a partial group at every wider launch.
        for width in [2, 4, 8] {
            let program =
                bench.load(&coarse_scan_group(bench.target, columns as u32, width).unwrap());
            let (grid, turns) =
                coarse_scan_group_grid([rows as u32, readouts as u32], units, width);
            let together = bench.answer(listed.len(), |to| {
                let mut args = vec![Arg::Ptr(&bands), Arg::Ptr(&planes), Arg::View(to)];
                args.extend(
                    [(rows / coarse_rows::POOL) as u32, turns, readouts as u32].map(Arg::U32),
                );
                program.launch(&grid, &args, None).unwrap();
            });
            assert!(
                together == listed,
                "{weights:?} candidates at width {width}"
            );
        }
        let words = |bytes: &[u8]| -> Vec<u32> {
            let words = bytes.as_chunks::<4>().0.iter();
            words.map(|word| u32::from_le_bytes(*word)).collect()
        };
        let mut hushed = [u32::MAX; COARSE_HUSHED];
        for round in 0..2 {
            let list = bench.buffer(&listed);
            // the words this round is told to leave out; its picks join them for the next one
            let told = hushed;
            let silent: Vec<u8> = told.iter().flat_map(|word| word.to_le_bytes()).collect();
            let silent = bench.buffer(&silent);
            let program = bench.load(&coarse_picks(bench.target, weights, columns as u32).unwrap());
            let (grid, turns) = coarse_picks_grid(weights, shape, readouts as u32, units).unwrap();
            picks.write(&vec![0; readouts * 8]).unwrap();
            let left = bench.answer(readouts * count * 4, |to| {
                let mut args = vec![Arg::Ptr(&matrix), Arg::Ptr(&input), Arg::Ptr(&list)];
                args.extend([Arg::Ptr(&silent), Arg::Ptr(&picks), Arg::View(to)]);
                args.extend([count as u32, turns].map(Arg::U32));
                program.launch(&grid, &args, None).unwrap();
            });
            let mut found = vec![0; readouts * 8];
            picks.read(&mut found).unwrap();
            for (at, readout) in answered.chunks(columns).enumerate() {
                let own = coarse_rows::candidates(&copy, columns, readout);
                let list = words(&listed[at * count * 4..][..count * 4]);
                assert!(list == own, "{weights:?} candidates of readout {at}");
                let word = u64::from_le_bytes(found[at * 8..][..8].try_into().unwrap());
                let left = words(&left[at * count * 4..][..count * 4]);
                let silent = f32::NEG_INFINITY.to_bits();
                if at == 1 {
                    assert_eq!(word, 0, "{weights:?}: a readout without a number");
                    assert!(left.iter().all(|own| *own == silent));
                    continue;
                }
                let scores = int16_answers(weights, &stored, readout);
                for (token, left) in own.iter().zip(left) {
                    let whole = scores[*token as usize].to_bits();
                    let wanted = if told.contains(token) { silent } else { whole };
                    assert_eq!(left, wanted, "{weights:?} score of {token}");
                }
                let kept = own.iter().filter(|token| !told.contains(token));
                let best = kept.fold(None, |best: Option<u32>, &token| match best {
                    Some(own) if scores[own as usize] >= scores[token as usize] => Some(own),
                    _ => Some(token),
                });
                let token = !(word as u32);
                assert_eq!(Some(token), best, "{weights:?} readout {at} round {round}");
                let bits = (word >> 32) as u32;
                let bits = if bits >> 31 == 1 {
                    bits & !(1 << 31)
                } else {
                    !bits
                };
                assert_eq!(bits, scores[token as usize].to_bits(), "{weights:?} score");
                hushed[at] = token;
            }
        }
    }
}

/// **What the head says of its pick is the pick's share of the softmax over the row's scores**, scores of negative infinity left
/// out, and a row's share has the same bits alone and beside others.
#[test]
#[ignore = "opens card 0"]
fn a_share_is_the_greatest_scores_part_of_its_softmax() {
    let mut bench = Bench::open();
    let program = bench.load(&head_shares(bench.target).unwrap());
    let (count, rows) = (8 * SHARES_TURN as usize, 5);
    let mut scores = bench.noise.row(rows * count);
    // rows as sure as a head is of a word it copies, down to one that knows nothing, and one without a number
    for (row, own) in scores.chunks_mut(count).enumerate() {
        let spread = [1., 4., 0., 9., 1.][row];
        own.iter_mut().for_each(|value| *value *= spread);
        own[37 * row + 5] = [12., 60., 0., 25., f32::NAN][row];
        own[count - 1 - row] = f32::NEG_INFINITY;
    }
    let run = |scores: &[f32]| {
        let rows = scores.len() / count;
        let bytes: Vec<u8> = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = bench.buffer(&bytes);
        let grid = head_shares_grid(count as u32, rows as u32).unwrap();
        let answer = bench.answer(4 * rows, |to| {
            let args = [Arg::Ptr(&input), Arg::View(to), Arg::U32(count as u32)];
            program.launch(&grid, &args, None).unwrap();
        });
        let words = answer.as_chunks::<4>().0.iter();
        words
            .map(|word| f32::from_le_bytes(*word))
            .collect::<Vec<_>>()
    };
    let beside = run(&scores);
    for (row, own) in scores.chunks(count).enumerate() {
        let alone = run(own);
        assert_eq!(alone[0].to_bits(), beside[row].to_bits(), "row {row}");
        if row == 4 {
            assert!(alone[0].is_nan());
            continue;
        }
        let wanted = coarse_rows::share(own);
        let off = (f64::from(alone[0]) / wanted - 1.).abs();
        eprintln!(
            "row {row}: share {} wanted {wanted} off {off:.1e}",
            alone[0]
        );
        assert!(
            off < coarse_rows::SHARE_BOUND,
            "row {row}: {} for {wanted}",
            alone[0]
        );
    }
    assert_eq!(head_shares_grid(count as u32 + 4, 1), None);
}

/// Both banks of experts of noise as the GB10 has them, the file's up matrices and turned down ones, and the programs that
/// multiply them: the two of a narrow pass and the one of a wide pass.
struct Experts {
    banks: [DeviceBuffer; 2],
    apart: [(Int8Matrix, Int8Out, Arc<LoadedKernel>); 2],
    ring: Arc<LoadedKernel>,
    activations: DeviceBuffer,
    experts: usize,
}

/// Columns and rows of the matrices of either bank.
const SHAPES: [[u32; 2]; 2] = [[768, 4096], [4096, 768]];
const LINE: usize = 4 * 768;

impl Experts {
    fn new(bench: &mut Bench, experts: usize) -> Option<Self> {
        let weights = [Int8Weights::Mxfp4, Int8Weights::Mxfp4Columns];
        if !int8_rings(bench.target, weights) {
            return None;
        }
        let banks = [0, 1].map(|i| {
            let [columns, rows] = SHAPES[i].map(|n| n as usize);
            let file = bench
                .noise
                .matrix(Int8Weights::Mxfp4, [experts * rows, columns]);
            let mut own = file.clone();
            if i == 1 {
                turn_mxfp4_tiles(LineOrder::Plain, &file, columns, &mut own).unwrap();
            }
            bench.buffer(&own)
        });
        let apart = [0, 1].map(|i| {
            let matrix = Int8Matrix {
                weights: weights[i],
                form: Int8Form::Routed {
                    tiles: weights[i].picked(bench.target),
                },
                codes: Int8Codes::Eight,
            };
            let out = [Int8Out::Activated, Int8Out::Plain][i];
            let kernel = int8_product(bench.target, matrix, SHAPES[i][0], out).unwrap();
            (matrix, out, bench.load(&kernel))
        });
        let ring = bench.load(&int8_ring(bench.target).unwrap());
        Some(Self {
            banks,
            apart,
            ring,
            activations: bench.card.alloc(24 / 12 * INT8_RING_BYTES).unwrap(),
            experts,
        })
    }

    /// The lines of `jobs` over the rows of codes `input` by the up launch and the down launch behind it.
    fn apart(&self, bench: &Bench, jobs: &[(usize, usize)], input: &[u8]) -> Vec<u8> {
        let lines: Vec<_> = jobs.iter().enumerate().map(|(i, job)| (job.0, i)).collect();
        let mut rows = bench.buffer(input);
        let mut last = Vec::new();
        for (i, jobs) in [jobs, &lines].into_iter().enumerate() {
            let (matrix, out, module) = &self.apart[i];
            let header = int8_header(*matrix, jobs);
            let line = out.line(Int8Codes::Eight, SHAPES[i][1] as usize);
            // the rows of codes follow their descriptors
            let packet = bench.card.alloc(header + rows.len()).unwrap();
            let mut descriptors = vec![0; header];
            let sizes = [rows.len(), jobs.len() * line];
            let bank = self.banks[i].len() as u64;
            let grid = int8_descriptors(
                (*matrix, SHAPES[i]),
                bank,
                jobs,
                *out,
                header,
                sizes,
                &mut descriptors,
            );
            packet.view(0, header).unwrap().write(&descriptors).unwrap();
            let mut read = vec![0; rows.len()];
            rows.read(&mut read).unwrap();
            packet
                .view(header, read.len())
                .unwrap()
                .write(&read)
                .unwrap();
            last = bench.answer(sizes[1], |to| {
                let args = [
                    Arg::Ptr(&self.banks[i]),
                    Arg::Ptr(&packet),
                    Arg::View(to),
                    Arg::U32(SHAPES[i][1]),
                ];
                module.launch(&grid.unwrap(), &args, None).unwrap();
            });
            rows = bench.buffer(&last);
        }
        last
    }

    /// The same lines by one launch over a ring of so many `tiles`, whose state `spoil` may spoil, the fault word behind it, and
    /// the launch's milliseconds.
    fn ring(
        &self,
        bench: &Bench,
        jobs: &[(usize, usize)],
        input: &[u8],
        tiles: u32,
        spoil: impl Fn(&mut [u8]),
    ) -> (Vec<u8>, u32, f64) {
        let mut packet = vec![0; int8_ring_header(jobs)];
        let at = packet.len();
        let sizes = [input.len(), jobs.len() * LINE];
        let bank = [0, 1].map(|i| self.banks[i].len() as u64);
        let on = [tiles, bench.card.info().multiprocessors];
        let (count, grid) = int8_ring_descriptors(bank, jobs, at, sizes, on, &mut packet).unwrap();
        spoil(&mut packet[count as usize * int8_tile(INT8_RING_TOKENS)..]);
        let state = packet.clone();
        packet.extend(input);
        let packet = bench.buffer(&packet);
        let fault = bench.buffer(&[0; 4]);
        let mut best = f64::MAX;
        let lines = bench.answer(sizes[1], |to| {
            let args = [
                Arg::Ptr(&self.banks[0]),
                Arg::Ptr(&self.banks[1]),
                Arg::Ptr(&packet),
                Arg::Ptr(&self.activations),
                Arg::View(to),
                Arg::Ptr(&fault),
                Arg::U32(count),
                Arg::U32(tiles),
            ];
            // a second launch finds the state that the packet's next write leaves, as in a pass
            for _ in 0..3 {
                packet.view(0, at).unwrap().write(&state).unwrap();
                bench.card.synchronize().unwrap();
                let began = std::time::Instant::now();
                self.ring.launch(&grid, &args, None).unwrap();
                bench.card.synchronize().unwrap();
                best = best.min(began.elapsed().as_secs_f64() * 1e3);
            }
        });
        let mut word = [0; 4];
        fault.read(&mut word).unwrap();
        (lines, u32::from_le_bytes(word), best)
    }
}

/// Jobs of noise over `experts`, ten a row, side by side by expert. Nobody picks the expert 2.
fn picks(bench: &mut Bench, experts: usize, rows: usize) -> Vec<(usize, usize)> {
    let mut jobs: Vec<_> = (0..10 * rows)
        .map(|i| (bench.noise.next() as usize % experts, i / 10))
        .filter(|job| job.0 != 2)
        .collect();
    jobs.sort_unstable();
    jobs.dedup();
    jobs
}

/// Short last blocks, experts that nobody picked and one that every row did, over the shortest ring, the pass's and a longer one.
#[test]
#[ignore = "opens card 0"]
fn a_ring_of_activations_has_the_bits_of_two_launches() {
    let mut bench = Bench::open();
    let Some(own) = Experts::new(&mut bench, 7) else {
        return;
    };
    let rows = 700;
    let input = coded(&bench.noise.row(rows * 768), 768);
    let mut cases: Vec<Vec<(usize, usize)>> = [1, 7, 8, 9, 87, 88, 89, 95, 96, 97, 176, 177, 400]
        .into_iter()
        .map(|count| (0..count).map(|t| (3, 5 + t)).collect())
        .collect();
    cases.push((0..rows).map(|t| (6, t)).collect());
    let few = (0..3).map(|t| (5, 9 * t));
    cases.push((0..rows).map(|t| (0, t)).chain(few).collect());
    cases.push(picks(&mut bench, own.experts, rows));
    for jobs in cases {
        let apart = own.apart(&bench, &jobs, &input);
        for tiles in [4, 8, 12, 24] {
            let (ring, fault, _) = own.ring(&bench, &jobs, &input, tiles, |_| ());
            assert_eq!(fault, 0);
            for (i, job) in jobs.iter().enumerate() {
                let [old, new] = [&apart, &ring].map(|all| &all[i * LINE..][..LINE]);
                let off = old.iter().zip(new).filter(|(a, b)| a != b).count();
                let many = jobs.len();
                assert_eq!(off, 0, "ring of {tiles}: line {i} of {many} jobs, {job:?}");
            }
        }
    }
}

/// A piece that nobody ends costs the pass its answer and not the card: the waits for it end, the word is raised, the launch is
/// over, and the next one has its bits.
#[test]
#[ignore = "opens card 0"]
fn a_piece_that_is_never_over_ends_the_ring_with_a_fault() {
    let mut bench = Bench::open();
    let Some(own) = Experts::new(&mut bench, 7) else {
        return;
    };
    let rows = 700;
    let input = coded(&bench.noise.row(rows * 768), 768);
    let jobs = picks(&mut bench, own.experts, rows);
    let (whole, fault, _) = own.ring(&bench, &jobs, &input, 12, |_| ());
    assert_eq!(fault, 0);
    // a count that starts at one never is what a wait expects: the ups of a tile, and the downs of one
    for word in [16 + 8 * 5, 16 + 8 * 5 + 4] {
        let (_, fault, took) = own.ring(&bench, &jobs, &input, 12, |state| state[word] = 1);
        assert_eq!(fault, INT8_RING_FAULT);
        // the first launch waited; those behind it found the word raised
        assert!(took < 1000., "{took} ms");
    }
    let (again, fault, _) = own.ring(&bench, &jobs, &input, 12, |_| ());
    assert_eq!(fault, 0);
    assert!(again == whole);
}

/// A diagnostic, never a gate result: 4,096 rows that pick ten of 128 experts.
#[test]
#[ignore = "opens card 0"]
fn a_ring_of_activations_is_timed() {
    let mut bench = Bench::open();
    let Some(own) = Experts::new(&mut bench, 128) else {
        return;
    };
    let rows = 4096;
    let input = coded(&bench.noise.row(rows * 768), 768);
    let jobs = picks(&mut bench, own.experts, rows);
    for tiles in [8, 12, 24] {
        let (_, fault, took) = own.ring(&bench, &jobs, &input, tiles, |_| ());
        assert_eq!(fault, 0);
        let products = (2 * jobs.len() * 768 * 4096) as f64 * 1e-9;
        let attributes = own.ring.attributes();
        eprintln!(
            "ring of {tiles}: {:.1} TOP/s, {took:.2} ms, {} registers, {} bytes of stack",
            products / took,
            attributes.registers,
            attributes.local_bytes
        );
    }
}
