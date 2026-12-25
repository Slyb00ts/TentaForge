// =============================================================================
// File: tests.rs
// Description: The exact tile of a turned bank as text, and on a card against the tile over the file's rows.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_prefill::columns
// =============================================================================

use super::*;

const COLUMNS: u32 = 4096;
const HEIGHT: u32 = 768;

fn bank(experts: u64) -> Matrices {
    Matrices {
        ggml: 39,
        columns: COLUMNS,
        rows: HEIGHT,
        bytes: experts * u64::from(COLUMNS / 32 * 17 * HEIGHT),
    }
}

#[test]
fn the_program_has_no_local_memory_and_a_block_a_turned_tile() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        let kernel = column_tiles(target, COLUMNS).unwrap();
        assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
        assert!(column_tiles(target, 768).is_err());
    }
    let (matrix, launch) = column_grid(bank(512), 40).unwrap();
    assert_eq!(matrix, 1_671_168);
    assert_eq!(launch.grid, [3, 40, 1]);
    let whole = bank(512);
    for from in [
        Matrices { ggml: 21, ..whole },
        Matrices { rows: 128, ..whole },
        Matrices {
            bytes: whole.bytes + 16,
            ..whole
        },
    ] {
        assert!(column_grid(from, 40).is_none());
    }
    assert!(column_grid(whole, 0).is_none());
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver, ModuleMap};
    use crate::emitter::kernels::nano_prefill::experts::{
        expert_tiles, tile_descriptors, tile_header, turned_descriptors,
    };
    use tenta_execution_artifact::{LineOrder, turn_mxfp4_tiles};

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 >> 11
        }
    }

    /// Every tile of one to four tokens has the sums of the file's rows, whatever share of its columns has a value, but for
    /// the sign of a zero. A value that is no number, or none that a sum holds, reaches the same sums.
    #[test]
    #[ignore = "opens card 0"]
    fn a_turned_bank_has_the_sums_of_the_files_rows_on_a_card() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let mut random = Random(0x1225_2026);
        let from = bank(5);
        let mut rows: Vec<u8> = (0..from.bytes).map(|_| random.next() as u8).collect();
        for (i, block) in rows.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            block[0] = if i % 97 < 90 {
                112 + block[0] % 16
            } else {
                block[0] % 253
            };
        }
        let mut turned = vec![0; rows.len()];
        turn_mxfp4_tiles(LineOrder::Plain, &rows, COLUMNS as usize, &mut turned).unwrap();
        let shares = [0, 1, 40, 160, 220, 500, 1000];
        let tokens = 3 * shares.len();
        let mut x: Vec<f32> = (0..tokens * COLUMNS as usize)
            .map(|i| {
                let live = random.next() % 1000 < shares[i / COLUMNS as usize % shares.len()];
                let value = (random.next() % 2000) as f32 / 700.;
                let sign = if random.next().is_multiple_of(2) {
                    1.
                } else {
                    -1.
                };
                sign * if live { value } else { 0. }
            })
            .collect();
        let row = COLUMNS as usize;
        [x[2 * row + 5], x[3 * row + 4095], x[4 * row]] = [f32::NAN, f32::INFINITY, f32::MAX];
        // tiles of one token to four, and an expert of several tiles
        let counts = [1, 2, 3, 4, tokens];
        let jobs: Vec<_> = counts
            .into_iter()
            .enumerate()
            .flat_map(|(expert, count)| {
                (0..count).map(move |t| (expert, (5 * expert + t) % tokens))
            })
            .collect();
        let sizes = [4 * x.len(), 4 * jobs.len() * HEIGHT as usize];
        let run = |bytes: &[u8], turned: bool| -> Vec<f32> {
            let mut packet = vec![0; tile_header(&jobs)];
            let (address, kernel): (fn(_, _, _, &mut [u8]) -> _, _) = if turned {
                (turned_descriptors, column_tiles(target, COLUMNS))
            } else {
                (tile_descriptors, expert_tiles(target, 39, COLUMNS, false))
            };
            let grid: Option<LaunchConfig> = address(from, &jobs, sizes, &mut packet);
            packet.extend(x.iter().flat_map(|v| v.to_le_bytes()));
            let kernel = kernel.unwrap();
            let program = modules
                .load(&card, &kernel.descriptor, &kernel.image)
                .unwrap();
            let [weights, input] = [bytes, packet.as_slice()].map(|bytes| {
                let buffer = card.alloc(bytes.len()).unwrap();
                buffer.write(bytes).unwrap();
                buffer
            });
            let out = card.alloc(sizes[1] + 256).unwrap();
            out.fill(0x7f).unwrap();
            let args = [
                Arg::Ptr(&weights),
                Arg::Ptr(&input),
                Arg::Ptr(&out),
                Arg::U32(HEIGHT),
            ];
            program.launch(&grid.unwrap(), &args, None).unwrap();
            let mut found = vec![0; out.len()];
            out.read(&mut found).unwrap();
            assert!(found[sizes[1]..].iter().all(|&b| b == 0x7f));
            let words = found[..sizes[1]].as_chunks::<4>().0.iter();
            words.map(|word| f32::from_le_bytes(*word)).collect()
        };
        let [want, found] = [run(&rows, false), run(&turned, true)];
        assert!(want.iter().any(|v| v.is_nan()) && want.iter().any(|v| v.is_finite() && *v != 0.));
        for (at, (want, found)) in want.iter().zip(&found).enumerate() {
            let same = want.is_nan() && found.is_nan() || (want + 0.).to_bits() == found.to_bits();
            let (job, row) = (jobs[at / HEIGHT as usize], at % HEIGHT as usize);
            assert!(
                same,
                "expert and token {job:?} row {row}: {want} is {found}"
            );
        }
    }
}
