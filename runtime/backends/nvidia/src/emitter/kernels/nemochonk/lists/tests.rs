// =============================================================================
// File: tests.rs
// Description: The programs that list a wide pass's picks, as text and on a card against the host's lists.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::lists
// =============================================================================

use super::*;

#[test]
fn the_programs_build_for_every_card() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for parts in [1, 2, 4] {
            let lists = NanoLists { parts, tokens: 64 };
            for (step, bars) in ListStep::ALL.into_iter().zip([2, 1, 1]) {
                let kernel = lists.program(target, step).unwrap();
                assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
                assert_eq!(kernel.image.text().matches("bar.sync 0;").count(), bars);
            }
        }
    }
    // the most rows have more tiles of sixteen tokens or fewer than a list counts
    for (parts, tokens) in [(0, 64), (9, 64), (1, 48), (1, 256), (1, 8), (4, 16)] {
        let lists = NanoLists { parts, tokens };
        let kernel = lists.program(Target::Sm86, ListStep::Tiles);
        assert!(kernel.is_err());
    }
}

/// A list has room for the tiles of any picks: those of rows that all pick alike, and of rows that spread over every expert.
#[test]
fn a_list_has_room_for_any_picks() {
    let lists = NanoLists {
        parts: 1,
        tokens: 64,
    };
    for rows in [1, 6, 7, 51, 52, 640, 3584, 7168, LISTED_ROWS] {
        let picks = rows * 10;
        let most = |experts: usize| {
            let each = picks / experts;
            let more = picks % experts;
            more * (each + 1).div_ceil(64) + (experts - more) * each.div_ceil(64)
        };
        let worst = (10..=picks.min(512)).map(most).max().unwrap();
        assert!(worst <= lists.most(rows), "{rows}");
        assert!(lists.most(rows) <= picks.div_ceil(64) + 512);
    }
    assert!(NanoLists::grid(ListStep::Marks, 0).is_none());
    assert!(NanoLists::grid(ListStep::Marks, LISTED_ROWS + 1).is_none());
    let grid = NanoLists::grid(ListStep::Marks, 129).unwrap();
    assert_eq!((grid.grid, grid.block), ([2, 1, 1], [512, 1, 1]));
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver, ModuleMap};
    use crate::emitter::kernels::nano_prefill::experts::side_by_side;
    use crate::emitter::kernels::nemochonk::int8::{
        Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, int8_descriptors, int8_header,
        int8_row_bytes,
    };

    /// The lists of every number of rows and parts are the host's, and the heads name the lines of their picks.
    #[test]
    #[ignore = "opens card 0"]
    fn the_lists_are_those_of_the_host() {
        const LATENT: usize = 768;
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let matrix = Int8Matrix {
            weights: Int8Weights::Mxfp4Tiles,
            form: Int8Form::Routed {
                tiles: Int8Weights::Mxfp4Tiles.picked(target),
            },
            codes: Int8Codes::Eight,
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as usize
        };
        for parts in [1, 2, 4] {
            let lists = NanoLists {
                parts: parts as u32,
                tokens: matrix.tokens(),
            };
            let units = 1024;
            let steps = ListStep::ALL.map(|step| {
                let kernel = lists.program(target, step).unwrap();
                let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
                loaded.unwrap()
            });
            for (case, rows) in [1, 7, 128, 129, 700, 3584, 7168, LISTED_ROWS]
                .into_iter()
                .enumerate()
            {
                // from picks that spread to picks that a few experts take
                let most = [512, 40, 512, 12][case % 4];
                let picks: Vec<Vec<usize>> = (0..rows)
                    .map(|_| {
                        let mut own = Vec::new();
                        while own.len() < 10 {
                            let expert = match next() % 4 {
                                0 => next() % 12,
                                _ => next() % most,
                            };
                            if !own.contains(&expert) {
                                own.push(expert);
                            }
                        }
                        own
                    })
                    .collect();
                let mut heads = vec![0_u8; rows * NANO_PACKET_HEAD];
                for (head, own) in heads
                    .as_chunks_mut::<NANO_PACKET_HEAD>()
                    .0
                    .iter_mut()
                    .zip(&picks)
                {
                    for (pick, &expert) in own.iter().enumerate() {
                        head[4 * pick..][..4].copy_from_slice(&(next() as u32).to_le_bytes());
                        head[40 + 4 * pick..][..4].copy_from_slice(&(expert as u32).to_le_bytes());
                    }
                }

                // the host's: every pick, those of an expert side by side in the order of their rows
                let mut jobs: Vec<_> = picks
                    .iter()
                    .enumerate()
                    .flat_map(|(row, own)| {
                        own.iter()
                            .enumerate()
                            .map(move |(pick, &expert)| (expert, row, pick))
                    })
                    .collect();
                side_by_side(&mut jobs, |job| job.0);
                let mut expected = heads.clone();
                for (line, &(_, row, pick)) in jobs.iter().enumerate() {
                    let at = row * NANO_PACKET_HEAD + 40 + 4 * pick;
                    let place = NANO_LOCAL_ROW + line as u32;
                    expected[at..at + 4].copy_from_slice(&place.to_le_bytes());
                }
                let stride = lists.bytes(rows);
                let codes = (parts + 1) * stride;
                let coded = rows * int8_row_bytes(LATENT);
                let lines = codes + coded;
                let line = int8_row_bytes(units);
                let bytes = [LATENT, units].map(|columns| {
                    let rows = if columns == LATENT { units } else { LATENT };
                    matrix.weights.stride(columns as u32).unwrap() as usize * rows
                });
                let host: Vec<Vec<u8>> = (0..=parts)
                    .map(|list| {
                        let up = list < parts;
                        let jobs: Vec<_> = jobs
                            .iter()
                            .enumerate()
                            .map(|(line, &(expert, row, _))| match up {
                                true => (expert * parts + list, row),
                                false => (expert, line),
                            })
                            .collect();
                        let mut bytes_of = vec![0; int8_header(matrix, &jobs)];
                        let (shape, bank, from, out, inputs) = match up {
                            true => (
                                [LATENT, units],
                                bytes[0] * 512 * parts,
                                codes,
                                Int8Out::Activated,
                                coded,
                            ),
                            false => (
                                [units, LATENT],
                                bytes[1] * 512,
                                lines,
                                Int8Out::Plain,
                                jobs.len() * line,
                            ),
                        };
                        int8_descriptors(
                            (matrix, shape.map(|n| n as u32)),
                            bank as u64,
                            &jobs,
                            out,
                            from - list * stride,
                            [inputs, jobs.len() * out.line(Int8Codes::Eight, shape[1])],
                            &mut bytes_of,
                        )
                        .unwrap();
                        bytes_of
                    })
                    .collect();

                let buffer = |bytes: usize| {
                    let buffer = card.alloc(bytes).unwrap();
                    buffer.view(0, bytes).unwrap().fill(0xa5).unwrap();
                    buffer
                };
                let own = buffer(heads.len());
                own.write(&heads).unwrap();
                let [marks, starts] = [LIST_MARKS, LIST_STARTS].map(buffer);
                let to = buffer((parts + 1) * stride);
                let words = |words: &[usize]| {
                    let words = words.iter().map(|&n| Arg::U32(n as u32));
                    words.collect::<Vec<_>>()
                };
                let chunks = NanoLists::chunks(rows);
                let args = [
                    [vec![Arg::Ptr(&own), Arg::Ptr(&marks)], words(&[rows])].concat(),
                    [
                        vec![Arg::Ptr(&marks), Arg::Ptr(&starts), Arg::Ptr(&to)],
                        words(&[stride, chunks, lists.most(rows)]),
                    ]
                    .concat(),
                    [
                        vec![
                            Arg::Ptr(&own),
                            Arg::Ptr(&marks),
                            Arg::Ptr(&starts),
                            Arg::Ptr(&to),
                        ],
                        words(&[
                            stride,
                            chunks,
                            bytes[0],
                            bytes[1],
                            codes,
                            lines,
                            int8_row_bytes(LATENT),
                            line,
                        ]),
                    ]
                    .concat(),
                ];
                for _ in 0..2 {
                    own.write(&heads).unwrap();
                    card.synchronize().unwrap();
                    let began = std::time::Instant::now();
                    for ((step, program), args) in ListStep::ALL.iter().zip(&steps).zip(&args) {
                        let grid = NanoLists::grid(*step, rows).unwrap();
                        program.launch(&grid, args, None).unwrap();
                    }
                    card.synchronize().unwrap();
                    eprintln!(
                        "{parts} parts, {rows} rows: {} of {} tiles, {:.0} us",
                        host[0].len() / int8_tile(matrix.tokens() as usize),
                        lists.most(rows),
                        began.elapsed().as_secs_f64() * 1e6
                    );
                }
                let read = |buffer: &crate::driver::DeviceBuffer| {
                    let mut bytes = vec![0; buffer.len()];
                    buffer.read(&mut bytes).unwrap();
                    bytes
                };
                assert!(read(&own) == expected, "the places of {rows} rows");
                for (list, (found, host)) in read(&to).chunks_exact(stride).zip(&host).enumerate() {
                    assert!(found[..host.len()] == host[..], "list {list}, {rows} rows");
                    let rest = found[host.len()..].chunks_exact(lists.tile() as usize);
                    for tile in rest {
                        assert_eq!(tile[4..8], [0; 4], "a tile behind the last one");
                    }
                }
            }
        }
    }
}
