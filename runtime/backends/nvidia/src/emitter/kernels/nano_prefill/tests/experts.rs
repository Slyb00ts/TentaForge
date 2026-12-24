// =============================================================================
// File: experts.rs
// Description: The expert tiles against a job a pick, interpreted on the host and run on a card.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib nano_prefill::tests::experts
// =============================================================================

use super::*;
use crate::emitter::kernels::nano_prefill::experts::{
    CUT, ExpertTileShape, Matrices, TILE, cut_for, expert_tiles, pack, program, shares_tiles,
    side_by_side, tile_descriptors, tile_grid, tile_header, tile_views, tiles,
};
use crate::emitter::kernels::nano_product::{block_descriptors, experts};
use crate::nano_cache::{MIN_SLOTS, Unbound};

/// Every encoding of an expert bank in the UD-Q3_K_XL and UD-IQ2_XXS files.
const TYPES: [u32; 7] = [39, 21, 18, 16, 17, 19, 22];

/// Exponents that reach subnormal, ordinary, largest, infinite and NaN weights.
const SCALES: [u8; 11] = [0, 1, 2, 60, 126, 127, 128, 200, 253, 254, 255];

const fn cut([rows, tokens, warps, resident]: [u32; 4]) -> ExpertTileShape {
    ExpertTileShape {
        rows,
        tokens,
        warps,
        resident,
        ahead: 0,
    }
}

/// The cuts that the card's timing test tries. The first one is the one in use.
const CUTS: [ExpertTileShape; 9] = [
    CUT,
    cut([2, 4, 1, 12]),
    cut([2, 4, 4, 3]),
    cut([1, 4, 2, 10]),
    cut([4, 4, 2, 3]),
    cut([1, 8, 2, 6]),
    cut([2, 8, 2, 3]),
    cut([4, 2, 2, 6]),
    cut([2, 2, 2, 10]),
];

/// Columns and bytes of a block of the encoding, and the alignment of a row.
fn block(ggml: u32) -> [usize; 3] {
    match ggml {
        39 => [32, 17, 4],
        21 => [256, 110, 2],
        18 => [256, 98, 2],
        16 => [256, 66, 2],
        17 => [256, 74, 2],
        19 => [256, 50, 2],
        22 => [256, 82, 2],
        _ => panic!("no expert bank of type {ggml}"),
    }
}

/// The smallest alignment the module states for a lane table.
fn table_align(ggml: u32) -> u64 {
    if matches!(ggml, 18 | 21) { 4 } else { 8 }
}

fn table(ggml: u32) -> Vec<u8> {
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    product_table(&registry, ggml).unwrap()
}

/// Matrices, input rows and the picks of one launch.
struct Case {
    from: Matrices,
    bank: Vec<u8>,
    inputs: Vec<u8>,
    jobs: Vec<(usize, usize)>,
}

impl Case {
    /// `picks[i]` tokens pick matrix `i`. The picks deal the tokens out in turn, so none has a matrix twice.
    fn new(
        random: &mut Random,
        ggml: u32,
        [columns, rows]: [u32; 2],
        picks: &[usize],
        tame: bool,
    ) -> Self {
        let [width, size, _] = block(ggml);
        let matrix = columns as usize / width * size * rows as usize;
        let mut bank: Vec<u8> = (0..matrix * picks.len())
            .map(|_| random.next() as u8)
            .collect();
        for block in bank.chunks_exact_mut(size) {
            let any = random.next();
            if ggml == 39 {
                block[0] = if tame {
                    118 + (any % 6) as u8
                } else {
                    SCALES[any as usize % SCALES.len()]
                };
                continue;
            }
            let half = if tame {
                0x2000 | (any & 0x83ff) as u16
            } else {
                HALVES[any as usize % HALVES.len()]
            };
            block[..2].copy_from_slice(&half.to_le_bytes());
        }
        let tokens = picks.iter().copied().max().unwrap();
        let taken = picks
            .iter()
            .enumerate()
            .flat_map(|(matrix, &count)| std::iter::repeat_n(matrix, count));
        Self {
            from: Matrices {
                ggml,
                columns,
                rows,
                bytes: bank.len() as u64,
            },
            jobs: taken
                .enumerate()
                .map(|(place, matrix)| (matrix, place % tokens))
                .collect(),
            inputs: random.activations(tokens as u32 * columns),
            bank,
        }
    }

    fn output(&self) -> usize {
        4 * self.from.rows as usize * self.jobs.len()
    }

    /// The descriptors with the input rows behind them.
    fn packet(&self, cut: ExpertTileShape) -> (LaunchConfig, Vec<u8>) {
        let mut packet = vec![0; tiles(&self.jobs, cut).count() * cut.header()];
        let bytes = [self.inputs.len(), self.output()];
        let launch = pack(cut, self.from, &self.jobs, bytes, &mut packet).unwrap();
        packet.extend(&self.inputs);
        (launch, packet)
    }
}

/// The interpreted tiles over a case.
fn tiled(case: &Case, cut: ExpertTileShape, activate: bool) -> Vec<u32> {
    tiled_on(Target::Sm121a, case, cut, activate)
}

/// [`tiled`] by the program of `target`. The sources stand at the smallest alignment the module states.
fn tiled_on(target: Target, case: &Case, cut: ExpertTileShape, activate: bool) -> Vec<u32> {
    let Matrices {
        ggml,
        columns,
        rows,
        ..
    } = case.from;
    let (launch, packet) = case.packet(cut);
    let kernel = program(target, ggml, columns, cut, activate).unwrap();
    let mut memory = Memory::default();
    let views = [
        memory.add(case.bank.clone(), block(ggml)[2] as u64),
        memory.add(packet, 16),
        memory.add(vec![0xaa; case.output()], 4),
    ];
    assert!(tile_views(ggml, views));
    let mut args = vec![views[0], views[1], views[2], u64::from(rows)];
    if ggml != 39 {
        args.push(memory.add(table(ggml), table_align(ggml)));
    }
    interpret(&kernel, &launch, &args, &mut memory);
    assert_eq!(4 * memory.stores.len(), case.output());
    assert!(memory.stores.values().all(|&count| count == 1));
    words(&memory.buffers[2].1)
}

/// The one-token kernel over every pick, which runs the body of the grouped one.
fn one_pick_at_a_time(case: &Case, activate: bool) -> Vec<u32> {
    let Matrices {
        ggml,
        columns,
        rows,
        ..
    } = case.from;
    let [width, size, _] = block(ggml);
    let matrix = columns as usize / width * size * rows as usize;
    let input = 4 * columns as usize;
    case.jobs
        .iter()
        .flat_map(|&(id, row)| {
            let weights = &case.bank[id * matrix..(id + 1) * matrix];
            let inputs = &case.inputs[row * input..(row + 1) * input];
            let sources = [weights, inputs];
            one_token_at_a_time(Target::Sm86, ggml, columns, [rows, 1], sources, activate)
        })
        .collect()
}

// Every number of tokens a tile can have, whole tiles before a short one, and matrices without a pick.
#[test]
fn a_tile_answers_the_one_token_kernels_bits() {
    let mut random = Random(142);
    for ggml in TYPES {
        for (shape, picks, tame) in [
            ([256, 32], &[1, 2, 0, 3, 4, 5, 9][..], true),
            ([256, 32], &[4, 3], false),
            ([768, 64], &[2, 5], true),
        ] {
            let case = Case::new(&mut random, ggml, shape, picks, tame);
            for activate in [false, true] {
                let name = format!("type {ggml} {shape:?} {picks:?} up {activate}");
                let expected = one_pick_at_a_time(&case, activate);
                assert_same(&tiled(&case, CUT, activate), &expected, &name);
            }
        }
    }
}

// One, two and three turns of the MXFP4 loop. The bank and the inputs end with their last turn, so a turn that
// asks for one more leaves its buffer. A bank under one scale shows what the sums of mixed ones hide. Both ways of
// reading the scales answer the same bits.
#[test]
fn an_mxfp4_tile_never_reads_past_its_last_turn() {
    let mut random = Random(324);
    for columns in [128, 256, 384] {
        for scale in [None, Some(0), Some(1), Some(254), Some(255)] {
            let shape = [columns, 32];
            let mut case = Case::new(&mut random, 39, shape, &[1, 2, 3, 4], true);
            if let Some(scale) = scale {
                for block in case.bank.as_chunks_mut::<17>().0 {
                    block[0] = scale;
                }
            }
            for activate in [false, true] {
                let expected = one_pick_at_a_time(&case, activate);
                for target in [Target::Sm86, Target::Sm121a] {
                    let name =
                        format!("{target:?} {columns} columns scale {scale:?} up {activate}");
                    let answers = tiled_on(target, &case, CUT, activate);
                    assert_same(&answers, &expected, &name);
                }
            }
        }
    }
}

/// The interpreted one-row program of a target over every pick, each a job of the grouped launch.
fn picked(target: Target, case: &Case, activate: bool) -> Vec<u32> {
    let Matrices {
        ggml,
        columns,
        rows,
        bytes,
    } = case.from;
    let mut packet = vec![0; 16 * case.jobs.len()];
    let launch = block_descriptors(
        (target, ggml),
        (columns, rows),
        bytes,
        &case.jobs,
        case.inputs.len(),
        case.output(),
        &mut packet,
    )
    .unwrap();
    packet.extend(&case.inputs);
    let kernel = if activate {
        nano_up(target, ggml, true)
    } else {
        experts(target, ggml)
    }
    .unwrap();
    let mut memory = Memory::default();
    let mut args = vec![
        memory.add(case.bank.clone(), block(ggml)[2] as u64),
        memory.add(packet, 16),
        memory.add(vec![0xaa; case.output()], 4),
    ];
    args.push(u64::from(columns));
    interpret(&kernel, &launch, &args, &mut memory);
    assert_eq!(4 * memory.stores.len(), case.output());
    assert!(memory.stores.values().all(|&count| count == 1));
    words(&memory.buffers[2].1)
}

// The one-row program that gives a warp eight rows, over one, two and three pairs of its turns and every scale. The
// smallest and largest scales also stand alone: beside others a sum hides or ends them. The sources end with their last
// turn here too.
#[test]
fn picked_mxfp4_rows_of_a_shared_warp_answer_the_one_token_kernels_bits() {
    let mut random = Random(86);
    let every: Vec<u8> = (0..=255).collect();
    let short = [&[][..], &[0], &[1], &[254], &[255], &every];
    for (columns, scales) in [(256, &short[..]), (512, &short[5..]), (768, &short[5..])] {
        for (scales, i) in scales.iter().zip(0..) {
            let shape = [columns, 64];
            let mut case = Case::new(&mut random, 39, shape, &[1, 2, 1], true);
            let blocks = case.bank.as_chunks_mut::<17>().0.iter_mut();
            for (block, &scale) in blocks.zip(scales.iter().cycle()) {
                block[0] = scale;
            }
            let activate = i % 2 == 1;
            let expected = one_pick_at_a_time(&case, activate);
            let name = format!("{columns} columns scales {scales:?} up {activate}");
            let answers = picked(Target::Sm86, &case, activate);
            assert_same(&answers, &expected, &name);
        }
    }
}

// Every grid entry, sign mask and multiplier of the IQ types, each decoded once for several tokens.
#[test]
fn a_tile_answers_with_the_registrys_weights() {
    let mut random = Random(272);
    for ggml in TYPES.into_iter().filter(|&ggml| ggml != 39) {
        let mut case = Case::new(&mut random, ggml, [256, 64], &[3], true);
        let bank = counted(&mut random, ggml, 64);
        assert_eq!(bank.len(), case.bank.len());
        case.bank = bank;
        let expected = registry_answers(ggml, 256, 3, [&case.bank, &case.inputs]);
        assert_same(
            &tiled(&case, CUT, false),
            &expected,
            &format!("type {ggml}"),
        );
    }
}

#[test]
fn every_cut_answers_the_same_bits() {
    let mut random = Random(143);
    for ggml in TYPES {
        let case = Case::new(&mut random, ggml, [256, 64], &[9, 1, 2], true);
        let expected = tiled(&case, CUT, false);
        for cut in &CUTS[1..] {
            let name = format!("type {ggml} {cut:?}");
            assert_same(&tiled(&case, *cut, false), &expected, &name);
        }
    }
}

/// The programs of a decode pass under the launch that the pass has. A store behind the lines or a second one of a word
/// shows in the interpreter.
#[test]
fn a_pass_stores_every_line_of_its_tiles_once() {
    let mut random = Random(77);
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for ggml in TYPES {
            for (shape, up) in [([256, 128], true), ([256, 64], false)] {
                let case = Case::new(&mut random, ggml, shape, &[3, 1, 2], true);
                let cut = cut_for(target, ggml);
                let (_, packet) = case.packet(cut);
                let count = tiles(&case.jobs, cut).count();
                let launch = tile_grid(case.from, count).unwrap();
                let kernel = expert_tiles(target, ggml, shape[0], up).unwrap();
                let mut memory = Memory::default();
                let mut args = vec![
                    memory.add(case.bank.clone(), block(ggml)[2] as u64),
                    memory.add(packet, 16),
                    memory.add(vec![0xaa; case.output()], 4),
                    u64::from(shape[1]),
                ];
                if ggml != 39 {
                    args.push(memory.add(table(ggml), table_align(ggml)));
                }
                interpret(&kernel, &launch, &args, &mut memory);
                let name = format!("type {ggml} {shape:?} up {up} on {target:?}");
                assert_eq!(4 * memory.stores.len(), case.output(), "{name}");
                assert!(memory.stores.values().all(|&count| count == 1), "{name}");
                assert_same(
                    &words(&memory.buffers[2].1),
                    &one_pick_at_a_time(&case, up),
                    &name,
                );
            }
        }
    }
}

#[test]
fn jobs_of_one_matrix_meet_in_the_order_they_had() {
    let given = [
        (7, 0),
        (3, 1),
        (9, 2),
        (3, 10),
        (7, 11),
        (3, 20),
        (5, 21),
        (3, 30),
        (3, 41),
    ];
    let mut jobs = given;
    side_by_side(&mut jobs, |job| job.0);
    let places = [1, 10, 20, 30, 41, 0, 11, 21, 2];
    assert!(jobs.iter().map(|job| job.1).eq(places));
    assert!(jobs.iter().all(|job| given.contains(job)));
    let sizes: Vec<_> = tiles(&jobs, CUT).map(<[_]>::len).collect();
    assert_eq!(sizes, [4, 1, 2, 1, 1]);
    // Only the last two had met before.
    assert_eq!(tiles(&given, CUT).count(), given.len() - 1);
}

/// The picks of a block's tokens in gate order, each an expert and its output line. Every other pick of a token
/// comes from twelve experts that the tokens share.
fn gate(random: &mut Random, [tokens, experts]: [usize; 2]) -> Vec<(usize, usize)> {
    let mut gate = Vec::new();
    for token in 0..tokens {
        let mut route = Vec::new();
        while route.len() < MIN_SLOTS {
            let among = if route.len() % 2 == 0 { 12 } else { experts };
            let expert = random.next() as usize % among;
            if !route.contains(&expert) {
                route.push(expert);
            }
        }
        gate.extend(route.into_iter().zip(token * MIN_SLOTS..));
    }
    gate
}

/// The road of a cached one-card target without its card. A block chooses slots in gate order, fills the
/// missing experts and only then brings the picks of a slot together. Every block must miss exactly the experts
/// that a recency list in gate order has lost, and the last one must have the answers of the whole bank.
#[test]
fn a_cached_block_reads_the_slots_it_filled() {
    const EXPERTS: usize = 30;
    const TOKENS: usize = 2;
    const ROWS: usize = 32;
    // The smallest cache that holds every block of this many tokens at once.
    const SLOTS: usize = TOKENS * MIN_SLOTS;
    let mut random = Random(183);
    for ggml in TYPES {
        let shape = [256, ROWS as u32];
        let whole = Case::new(&mut random, ggml, shape, &[TOKENS; EXPERTS], true);
        let matrix = whole.bank.len() / EXPERTS;
        let mut bound = Unbound::new((), SLOTS).bind([0]).unwrap();
        let mut card = vec![0xff; SLOTS * matrix];
        let mut recent: Vec<usize> = Vec::new();
        let mut filled = Vec::new();
        let (mut picks, mut jobs) = (Vec::new(), Vec::new());
        for _ in 0..8 {
            picks = gate(&mut random, [TOKENS, EXPERTS]);
            let turns = bound.plan_block(0, picks.iter().map(|job| job.0)).unwrap();
            // The whole block fits. Groups may overlap, but there must
            // be exactly one barrier and no slot reuse before it.
            assert!(!turns.is_empty());
            for i in 0..turns.len() {
                assert_eq!(bound.overlap(i), Some(i + 1 < turns.len()));
            }
            let mut missing = Vec::new();
            for (expert, _) in &picks {
                if !recent.contains(expert) && !missing.contains(expert) {
                    missing.push(*expert);
                }
            }
            let fills = (0..turns.len()).flat_map(|i| bound.fills(i).unwrap());
            assert!(fills.clone().map(|fill| &fill.expert).eq(&missing));
            for fill in fills {
                let source = &whole.bank[fill.expert * matrix..][..matrix];
                card[fill.slot * matrix..][..matrix].copy_from_slice(source);
            }
            filled.push(missing.len());
            jobs = turns
                .iter()
                .flatten()
                .map(|&(job, slot)| (slot, picks[job].1))
                .collect();
            side_by_side(&mut jobs, |job| job.0);

            bound.commit();
            for (expert, _) in &picks {
                recent.retain(|id| id != expert);
                recent.push(*expert);
            }
            recent.drain(..recent.len().saturating_sub(SLOTS));
        }
        // Some expert lost its slot and came back, and the last block both filled slots and found others.
        assert!(filled.iter().sum::<usize>() > EXPERTS, "{filled:?}");
        assert!((1..MIN_SLOTS).contains(&filled[7]), "{filled:?}");

        let [cached, direct] = [(&card, &jobs), (&whole.bank, &picks)].map(|(bank, jobs)| Case {
            from: Matrices {
                bytes: bank.len() as u64,
                ..whole.from
            },
            bank: bank.clone(),
            inputs: whole.inputs.clone(),
            jobs: jobs.iter().map(|&(id, to)| (id, to / MIN_SLOTS)).collect(),
        });
        let answers = tiled(&cached, CUT, true);
        let mut restored = vec![0; answers.len()];
        for ((_, to), line) in jobs.iter().zip(answers.as_chunks::<ROWS>().0) {
            restored[to * ROWS..][..ROWS].copy_from_slice(line);
        }
        let expected = one_pick_at_a_time(&direct, true);
        assert_same(&restored, &expected, &format!("type {ggml}"));
    }
}

/// The same road with fewer slots than a block has experts. Each turn fills its slots, some of them read by the turn
/// before, and answers its own picks into its own part of the work. The lines must be those of the whole bank.
#[test]
fn a_block_past_the_slots_answers_turn_by_turn() {
    const EXPERTS: usize = 30;
    const TOKENS: usize = 3;
    const ROWS: usize = 32;
    let mut random = Random(439);
    for ggml in TYPES {
        let shape = [256, ROWS as u32];
        let whole = Case::new(&mut random, ggml, shape, &[TOKENS; EXPERTS], true);
        let matrix = whole.bank.len() / EXPERTS;
        let of = |bank: &[u8], jobs: &[(usize, usize)]| Case {
            from: Matrices {
                bytes: bank.len() as u64,
                ..whole.from
            },
            bank: bank.to_vec(),
            inputs: whole.inputs.clone(),
            jobs: jobs.iter().map(|&(id, to)| (id, to / MIN_SLOTS)).collect(),
        };
        let mut bound = Unbound::new((), MIN_SLOTS).bind([0]).unwrap();
        let mut card = vec![0xff; MIN_SLOTS * matrix];
        // The second block finds experts of the first one, whose last turn chose what stays.
        for block in 0..2 {
            let picks = gate(&mut random, [TOKENS, EXPERTS]);
            let turns = bound.plan_block(0, picks.iter().map(|job| job.0)).unwrap();
            assert!(turns.len() > 1, "type {ggml} block {block}");
            let mut restored = vec![0; picks.len() * ROWS];
            for (at, turn) in turns.iter().enumerate() {
                for fill in bound.fills(at).unwrap() {
                    let source = &whole.bank[fill.expert * matrix..][..matrix];
                    card[fill.slot * matrix..][..matrix].copy_from_slice(source);
                }
                let jobs = turn.iter().map(|&(job, slot)| (slot, picks[job].1));
                let mut jobs: Vec<_> = jobs.collect();
                side_by_side(&mut jobs, |job| job.0);
                let answers = tiled(&of(&card, &jobs), CUT, true);
                for ((_, to), line) in jobs.iter().zip(answers.as_chunks::<ROWS>().0) {
                    restored[to * ROWS..][..ROWS].copy_from_slice(line);
                }
            }
            bound.commit();
            let expected = one_pick_at_a_time(&of(&whole.bank, &picks), true);
            assert_same(&restored, &expected, &format!("type {ggml} block {block}"));
        }
    }
}

#[test]
fn a_tile_launch_needs_the_exact_packet() {
    let jobs = [(1, 0), (1, 2), (0, 1), (7, 3)];
    for ggml in TYPES {
        let [width, size, align] = block(ggml);
        let matrix = 768 / width * size * 4096;
        let bank = Matrices {
            ggml,
            columns: 768,
            rows: 4096,
            bytes: 8 * matrix as u64,
        };
        let bytes = [4 * 4 * 768, 4 * 4 * 4096];
        assert_eq!(tile_header(&jobs), 3 * TILE);
        let mut own = [0xaa; 3 * TILE];
        let launch = tile_descriptors(bank, &jobs, bytes, &mut own).unwrap();
        assert_eq!((launch.grid, launch.block), ([128, 3, 1], [32, 2, 1]));
        // Matrix 0, one token, output line 2, then its input row four times.
        let row = 3 * TILE as u32 + 4 * 768;
        assert_eq!(
            words(&own[TILE..2 * TILE]),
            [0, 1, 2, 0, row, row, row, row]
        );

        let refused = |bank, jobs: &[(usize, usize)], bytes, length: usize| {
            let mut own = vec![0xaa; length];
            assert!(tile_descriptors(bank, jobs, bytes, &mut own).is_none());
            assert!(own.iter().all(|&byte| byte == 0xaa));
        };
        for (at, wrong) in [(0, (8, 0)), (3, (7, 4))] {
            let mut jobs = jobs;
            jobs[at] = wrong;
            refused(bank, &jobs, bytes, tile_header(&jobs));
        }
        refused(bank, &[], [bytes[0], 0], 0);
        for length in [0, 2 * TILE, 3 * TILE - 1, 4 * TILE] {
            refused(bank, &jobs, bytes, length);
        }
        let [input, output] = bytes;
        for wrong in [
            [input - 4, output],
            [input + 4, output],
            [input, output - 4],
            [input, output + 4],
        ] {
            refused(bank, &jobs, wrong, 3 * TILE);
        }
        for wrong in [
            Matrices { ggml: 12, ..bank },
            Matrices { columns: 0, ..bank },
            Matrices {
                columns: 800,
                ..bank
            },
            Matrices { rows: 0, ..bank },
            Matrices { rows: 4080, ..bank },
            Matrices {
                bytes: bank.bytes - 1,
                ..bank
            },
        ] {
            refused(wrong, &jobs, bytes, 3 * TILE);
        }

        let at = 1 << 20;
        assert!(shares_tiles(ggml) && tile_views(ggml, [at; 3]));
        for (i, step) in [align as u64, 16, 4].into_iter().enumerate() {
            let mut moved = [at; 3];
            moved[i] += step / 2;
            assert!(!tile_views(ggml, moved), "type {ggml} view {i}");
        }
    }
    assert!(!shares_tiles(8) && !tile_views(8, [0; 3]));
    assert!(expert_tiles(Target::Sm121a, 8, 768, true).is_err());
    assert!(expert_tiles(Target::Sm121a, 39, 800, true).is_err());
}

#[test]
fn a_tile_reads_its_matrix_once_for_all_its_tokens() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for ggml in TYPES {
            let reference = nano_up(target, ggml, true).unwrap();
            let reference = activations(reference.image.text());
            for up in [false, true] {
                let reads = [2, 4, 8].map(|tokens| {
                    let module =
                        program(target, ggml, 768, ExpertTileShape { tokens, ..CUT }, up).unwrap();
                    let bounds = module.descriptor.bounds;
                    assert_eq!((bounds.max_local_bytes, bounds.static_shared_bytes), (0, 0));
                    let text = module.image.text();
                    let own = activations(text);
                    assert_eq!(own.is_empty(), !up);
                    assert!(own.iter().all(|lines| *lines == reference[0]));
                    let turn = if ggml == 39 {
                        format!("turn_loop_{tokens}")
                    } else {
                        String::from("turn_loop")
                    };
                    let (_, rest) = text.split_once(&format!("{turn}:")).unwrap();
                    let (turn, rest) = rest.split_once(&format!("{turn};")).unwrap();
                    // Only the descriptor is read again.
                    assert_eq!(rest.matches("ld.global").count(), 1);
                    let inputs = turn.matches("ld.global.v4.f32").count();
                    let groups = if ggml == 39 { 4 } else { 8 };
                    assert_eq!(inputs, groups * 2 * tokens as usize, "type {ggml}");
                    // The lanes of a warp touch 512 bytes of each token, 32 at a time.
                    let touches = if ggml == 39 { tokens as usize / 2 } else { 0 };
                    turn.matches("ld.global").count() - inputs - touches
                });
                assert!(reads[0] > 0 && reads.iter().all(|&n| n == reads[0]));
            }
        }
    }
}

// A short MXFP4 tile takes the loop of its own token count, which neither reads nor sums a repeated token.
#[test]
fn an_mxfp4_tile_has_a_loop_for_every_token_count() {
    for tokens in [2, 4, 8] {
        let cut = ExpertTileShape { tokens, ..CUT };
        let module = program(Target::Sm121a, 39, 768, cut, true).unwrap();
        let text = module.image.text();
        for count in 1..=tokens as usize {
            let (_, turn) = text.split_once(&format!("turn_loop_{count}:")).unwrap();
            let (turn, _) = turn.split_once(&format!("turn_loop_{count};")).unwrap();
            assert_eq!(turn.matches("ld.global.v4.f32").count(), 4 * 2 * count);
            // Eight columns a token in each of a row's four blocks, and one that turns an infinite scale into a NaN.
            let sums = 4 * cut.rows as usize * (8 * count + 1);
            assert_eq!(turn.matches("fma.rn.f32").count(), sums);
            if count < tokens as usize {
                let (before, _) = text
                    .split_once(&format!("bra.uni more_than_{count};"))
                    .unwrap();
                let test = before.lines().rev().nth(1).unwrap().trim();
                assert!(test.starts_with("setp.gt.u32 "), "{test}");
                assert!(test.ends_with(&format!(", {count};")), "{test}");
            }
        }
        assert!(!text.contains(&format!("turn_loop_{}:", tokens + 1)));
    }
}

// On sm_121a a row group reads the four scales of a turn once, a lane each, and shares them by a shuffle.
#[test]
fn an_mxfp4_row_group_shares_its_scales_on_sm_121a() {
    for (target, reads, shuffles) in [(Target::Sm86, 4, 0), (Target::Sm121a, 1, 4)] {
        let module = expert_tiles(target, 39, 768, false).unwrap();
        let (_, turn) = module.image.text().split_once("turn_loop_4:").unwrap();
        let (turn, _) = turn.split_once("turn_loop_4;").unwrap();
        let rows = CUT.rows as usize;
        assert_eq!(turn.matches("ld.global.u8").count(), reads * rows);
        assert_eq!(turn.matches("shfl.sync.idx.b32").count(), shuffles * rows);
        for block in 0..shuffles {
            let shuffle = format!(", {block}, 0x1c1f, 0xffffffff;");
            assert_eq!(turn.matches(&shuffle).count(), rows);
        }
    }
}

/// Hardware runs. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::super::card::Bench;
    use super::*;
    use crate::driver::{Arg, DeviceBuffer, LoadedKernel};
    use crate::emitter::kernels::nano_product::{
        block_descriptors, expert_cut, experts, nano_product, product_grid,
    };
    use std::sync::Arc;
    use std::time::Instant;

    /// The two shapes of an expert, and whether its product is the activated one.
    const SHAPES: [([u32; 2], bool); 2] = [([768, 4096], true), ([4096, 768], false)];

    /// A loaded program with its packet on the card.
    struct Pass {
        module: Arc<LoadedKernel>,
        launch: LaunchConfig,
        packet: DeviceBuffer,
        /// The one number the program takes: a tile the rows of a matrix, a grouped job its columns.
        extent: u32,
    }

    impl Pass {
        /// The tiles of a cut, or without one the grouped program with a job a pick.
        fn new(
            bench: &Bench,
            case: &Case,
            cut: Option<ExpertTileShape>,
            activate: bool,
        ) -> Result<Self, String> {
            let Matrices {
                ggml,
                columns,
                rows,
                bytes,
            } = case.from;
            let target = bench.target;
            let (kernel, (launch, packet), extent) = if let Some(cut) = cut {
                let kernel = program(target, ggml, columns, cut, activate);
                (kernel, case.packet(cut), rows)
            } else {
                let kernel = if activate {
                    nano_up(target, ggml, true)
                } else {
                    experts(target, ggml)
                };
                let mut packet = vec![0; 16 * case.jobs.len()];
                let launch = block_descriptors(
                    (target, ggml),
                    (columns, rows),
                    bytes,
                    &case.jobs,
                    case.inputs.len(),
                    case.output(),
                    &mut packet,
                );
                packet.extend(&case.inputs);
                (kernel, (launch.unwrap(), packet), columns)
            };
            Ok(Self {
                module: bench.try_load(&kernel.unwrap())?,
                launch,
                packet: bench.buffer(&packet, 0),
                extent,
            })
        }

        fn run(&self, ggml: u32, bank: &DeviceBuffer, out: u64, table: &DeviceBuffer) {
            let mut args = vec![
                Arg::Ptr(bank),
                Arg::Ptr(&self.packet),
                Arg::U64(out),
                Arg::U32(self.extent),
            ];
            if ggml != 39 {
                args.push(Arg::Ptr(table));
            }
            self.module.launch(&self.launch, &args, None).unwrap();
        }
    }

    /// The program of one row a warp, launched for one pick after another.
    fn one_pick_a_launch(bench: &Bench, case: &Case, activate: bool) -> Vec<u32> {
        let Matrices {
            ggml,
            columns,
            rows,
            bytes,
        } = case.from;
        let matrices = case.jobs.iter().map(|&(id, _)| id + 1).max().unwrap();
        let matrix = bytes / matrices as u64;
        let kernel = if activate {
            nano_up(bench.target, ggml, false)
        } else {
            nano_product(bench.target, ggml)
        };
        let module = bench.try_load(&kernel.unwrap()).unwrap();
        let launch = product_grid(ggml, columns, rows, matrix).unwrap();
        let [bank, inputs] = [&case.bank, &case.inputs].map(|bytes| bench.buffer(bytes, 0));
        let out = bench.card.alloc(case.output()).unwrap();
        for (i, &(id, row)) in case.jobs.iter().enumerate() {
            let args = [
                Arg::U64(bank.address() + id as u64 * matrix),
                Arg::U64(inputs.address() + u64::from(4 * columns) * row as u64),
                Arg::U64(out.address() + u64::from(4 * rows) * i as u64),
                Arg::U32(columns),
            ];
            module.launch(&launch, &args, None).unwrap();
        }
        let mut read = vec![0; case.output()];
        out.read(&mut read).unwrap();
        words(&read)
    }

    /// The picks of a decoded row are the bits of a launch a pick whatever rows a warp has, at both shapes of an expert.
    #[test]
    #[ignore = "opens card 0"]
    fn picked_mxfp4_rows_answer_one_launch_a_pick_on_a_card() {
        let bench = Bench::open();
        let table = bench.table(39);
        let mut random = Random(1024);
        let [_, rows] = expert_cut(bench.target, 39);
        for (shape, activate) in SHAPES {
            for (picks, tame) in [(&[1; 10][..], true), (&[1; 10], false), (&[3, 1, 2], false)] {
                let case = Case::new(&mut random, 39, shape, picks, tame);
                let bank = bench.buffer(&case.bank, 0);
                let out = bench.card.alloc(case.output()).unwrap();
                let pass = Pass::new(&bench, &case, None, activate).unwrap();
                pass.run(39, &bank, out.address(), &table);
                let mut read = vec![0; case.output()];
                out.read(&mut read).unwrap();
                let registers = pass.module.attributes().registers;
                let name = format!("{shape:?} {picks:?} {rows} rows a warp, {registers} registers");
                eprintln!("{name}");
                assert_same(
                    &words(&read),
                    &one_pick_a_launch(&bench, &case, activate),
                    &name,
                );
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_tile_answers_the_grouped_kernels_bits_on_a_card() {
        let bench = Bench::open();
        let mut random = Random(142);
        for ggml in TYPES {
            let table = bench.table(ggml);
            for (shape, activate) in SHAPES {
                for (picks, tame) in [(&[1, 2, 3, 4, 5, 9, 0, 16][..], true), (&[4, 3], false)] {
                    let name = format!("type {ggml} {shape:?} {picks:?}");
                    let case = Case::new(&mut random, ggml, shape, picks, tame);
                    let bank = bench.buffer(&case.bank, 0);
                    let output = case.output();
                    let answers = [Some(CUT), None].map(|cut| {
                        let pass = Pass::new(&bench, &case, cut, activate).unwrap();
                        let used = pass.module.attributes();
                        eprintln!(
                            "{name} {}: registers {} local {}",
                            if cut.is_some() { "tiles" } else { "grouped" },
                            used.registers,
                            used.local_bytes
                        );
                        // Guard words around the output show a store outside it.
                        let buffer = bench.card.alloc(output + 512).unwrap();
                        buffer.fill(0xa5).unwrap();
                        let out = buffer.view(256, output).unwrap().address();
                        let views = [bank.address(), pass.packet.address(), out];
                        assert!(tile_views(ggml, views));
                        pass.run(ggml, &bank, out, &table);
                        let mut read = vec![0; output + 512];
                        buffer.read(&mut read).unwrap();
                        let (before, rest) = read.split_at(256);
                        let (out, after) = rest.split_at(output);
                        assert!(before.iter().chain(after).all(|&byte| byte == 0xa5));
                        words(out)
                    });
                    assert_same(&answers[0], &answers[1], &name);
                }
            }
        }
    }

    /// A diagnostic for choosing `CUT`, never a gate result: kernel time alone. 160 picks of 73 experts are
    /// the 16-token blocks of the Story prompt on average. The bank is one matrix 128 times over, so that no
    /// cache holds it.
    #[test]
    #[ignore = "opens card 0"]
    fn cuts_of_an_expert_tile_are_timed_beside_the_grouped_jobs() {
        let bench = Bench::open();
        let mut random = Random(142);
        let repeats = 16_u32;
        let mut picks = vec![16, 12, 9, 7, 6, 5, 5, 4, 4, 4];
        picks.extend([2; 25]);
        picks.extend([1; 38]);
        assert_eq!((picks.len(), picks.iter().sum::<usize>()), (73, 160));
        for ggml in TYPES {
            let table = bench.table(ggml);
            for (shape, activate) in SHAPES {
                let mut case = Case::new(&mut random, ggml, shape, &[16], true);
                let matrix = case.bank.len();
                case.from.bytes = 128 * matrix as u64;
                let taken = picks
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &count)| std::iter::repeat_n(53 * i % 128, count));
                case.jobs = taken.enumerate().map(|(i, id)| (id, i % 16)).collect();
                let bank = bench.buffer(&case.bank.repeat(128), 0);
                let out = bench.card.alloc(case.output()).unwrap();
                let products = shape.map(f64::from).iter().product::<f64>() * 160.;
                for cut in std::iter::once(None).chain(CUTS.map(Some)) {
                    let name = match cut {
                        Some(cut) => format!("type {ggml} {shape:?} {cut:?}"),
                        None => format!("type {ggml} {shape:?} a job a pick"),
                    };
                    let pass = match Pass::new(&bench, &case, cut, activate) {
                        Ok(pass) => pass,
                        Err(refusal) => {
                            eprintln!("{name}: {refusal}");
                            continue;
                        }
                    };
                    // The first run settles clocks and code, then the queue holds only this kernel.
                    let run = || pass.run(ggml, &bank, out.address(), &table);
                    run();
                    bench.card.synchronize().unwrap();
                    let started = Instant::now();
                    for _ in 0..repeats {
                        run();
                    }
                    bench.card.synchronize().unwrap();
                    let ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(repeats);
                    let reads = f64::from(pass.launch.grid[1]) * matrix as f64;
                    eprintln!(
                        "{name}: {ms:.3} ms, {:.0} G products/s, {:.0} GB/s of weights, registers {}",
                        products / ms / 1e6,
                        reads / ms / 1e6,
                        pass.module.attributes().registers
                    );
                }
            }
        }
    }
}
