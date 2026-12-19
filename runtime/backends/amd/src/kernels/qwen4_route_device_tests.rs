// =============================================================================
// File: qwen4_route_device_tests.rs
// Description: Card tests of the qwen4exp router and sort (ADR-0068, schedule class 5 in the mixed engine): 256 experts'
//              logits, the top eight renormalised and the shared expert's gate logit against the oracle's router, and the
//              counting sort over 256 experts against a host counting sort.
// Example: cargo test -p tenta-backend-amd --features amd qwen4_route -- --ignored
// =============================================================================

//! The router's oracle is `tenta_reference::olmoe::{router_logits, route}` under the qwen4exp record (softmax over
//! every expert, the chosen renormalised, scale one), the very functions `tenta_reference::qwen4_exp` routes by; the
//! shared expert's gate is the same product over the router row past the last expert. Both bit for bit.

use tenta_reference::olmoe::{RouterSpec, route, router_logits};

use super::program::{Dispatch, Program};
use super::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;

/// The router's passes of four experts, the rows a workgroup scores and one row's partials (`schedule::routed`'s
/// `ROUTE_E256_PASSES`, `ROUTE_E256_PARTIAL_ROWS` and `ROUTE_E256_PARTIAL_BYTES`).
const ROUTE_E256_PASSES: usize = 65;
const ROUTE_E256_PARTIAL_ROWS: usize = 8;
const ROUTE_E256_PARTIAL_BYTES: usize = 257 * 16 * 4;

/// `schedule::routed::route_partials_workgroups`: a workgroup a pass of every eight rows.
const fn route_partials_workgroups(rows: usize) -> u32 {
    (rows.div_ceil(ROUTE_E256_PARTIAL_ROWS) * ROUTE_E256_PASSES) as u32
}

const HIDDEN: usize = 2_048;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const TILE: usize = 16;
const EMPTY: u32 = u32::MAX;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

/// A well-mixed integer, a function of the seed and the index only.
fn mix(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 31;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 29)
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read_words(buffer: &MemoryBuffer, count: usize) -> Vec<u32> {
    let mut bytes = vec![0_u8; count * 4];
    buffer.read(0, &mut bytes).expect("read");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

fn same(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

/// **The qwen4exp router answers the oracle bit for bit, its shared gate logit too.**
///
/// A synthetic router of 256 experts and the shared gate's row past them (scaled as a trained router's logits are, a
/// few units), thirty-seven rows (eight a partials workgroup, the last workgroup five): every logit, the eight experts in ascending index, their renormalised weights and the shared
/// gate's logit.
///
/// **Mutation caught:** the shared row's partials folded in another order or read from a lane past sixteen, a selection
/// that ranks the shared row, a normaliser over every expert, a key whose index field is narrower than 256 experts, a partials
/// workgroup whose rows share one sum or read one row's values, a row past the count stored over the next row's place.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_router_answers_the_oracle_bit_for_bit() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let router: Vec<f32> = (0..(EXPERTS + 1) * HIDDEN)
        .map(|index| pseudo_random(0x4e1, index) / 32.0)
        .collect();
    let rows = 37;
    let hidden: Vec<f32> = (0..rows * HIDDEN)
        .map(|index| pseudo_random(0x77 + (index / HIDDEN) as u64, index % HIDDEN))
        .collect();
    let router_buffer = upload(&runner, &floats(&router));
    let input = upload(&runner, &floats(&hidden));
    let routes = upload(&runner, &vec![0xa5; rows * 2 * TOP_K * 4]);
    let logits = upload(&runner, &vec![0xa5; rows * EXPERTS * 4]);
    let shared = upload(&runner, &vec![0xa5; rows * 4]);
    let partials = upload(&runner, &vec![0xa5; rows * ROUTE_E256_PARTIAL_BYTES]);
    runner
        .submit(&[
            Dispatch {
                program: Program::MoeRoutePartialsE256,
                barrier: true,
                workgroups: route_partials_workgroups(rows),
                arguments: vec![
                    (0, partials.va()),
                    (8, input.va()),
                    (16, router_buffer.va()),
                    (24, HIDDEN as u64),
                    (28, rows as u64),
                ],
            },
            Dispatch {
                program: Program::MoeRouteE256Shared,
                barrier: true,
                workgroups: rows as u32,
                arguments: vec![
                    (0, routes.va()),
                    (8, input.va()),
                    (16, router_buffer.va()),
                    (24, HIDDEN as u64),
                    (28, 1),
                    (32, u64::from(1.0_f32.to_bits())),
                    (40, logits.va()),
                    (48, shared.va()),
                    (56, partials.va()),
                ],
            },
        ])
        .expect("the router runs");
    let got_routes = read_words(&routes, rows * 2 * TOP_K);
    let got_logits = logits.read_f32(0, rows * EXPERTS).expect("read");
    let got_shared = shared.read_f32(0, rows).expect("read");
    let spec = RouterSpec {
        normalise_topk: true,
        ..RouterSpec::olmoe(EXPERTS, TOP_K)
    };
    let scored = RouterSpec::olmoe(EXPERTS + 1, TOP_K);
    let mut differing = Vec::new();
    for (row, values) in hidden.as_chunks::<HIDDEN>().0.iter().enumerate() {
        let all = router_logits(&scored, &router, values);
        let want_logits = &all[..EXPERTS];
        for (expert, (want, got)) in want_logits
            .iter()
            .zip(&got_logits[row * EXPERTS..(row + 1) * EXPERTS])
            .enumerate()
        {
            if !same(*want, *got) {
                differing.push(format!(
                    "row {row} logit {expert}: {want:e} against {got:e}"
                ));
            }
        }
        if !same(all[EXPERTS], got_shared[row]) {
            differing.push(format!(
                "row {row} shared gate: {:e} against {:e}",
                all[EXPERTS], got_shared[row]
            ));
        }
        let want = route(&spec, want_logits).expect("the oracle routes");
        let got = &got_routes[row * 2 * TOP_K..(row + 1) * 2 * TOP_K];
        let experts: Vec<usize> = got[..TOP_K].iter().map(|word| *word as usize).collect();
        if experts != want.experts {
            differing.push(format!(
                "row {row} experts {experts:?} against {:?}",
                want.experts
            ));
        }
        for (slot, (want, got)) in want.weights.iter().zip(&got[TOP_K..]).enumerate() {
            if !same(*want, f32::from_bits(*got)) {
                differing.push(format!(
                    "row {row} weight {slot}: {want:e} against {:e}",
                    f32::from_bits(*got)
                ));
            }
        }
    }
    println!("qwen4 router rows={rows} differing={}", differing.len());
    assert!(differing.is_empty(), "{differing:#?}");
}

fn capacity(rows: usize) -> usize {
    ((TOP_K * rows).div_ceil(TILE) + EXPERTS.min(TOP_K * rows)).next_power_of_two()
}

/// **The sort over 256 experts places every pair where a host counting sort does.**
///
/// Passes of 1, 7, 100 and 256 rows of synthetic routes over 256 experts (expert 200 in every row, so it spans several
/// tiles; expert 13 in none): the tile table, every slot, every pair's place and every count, word for word.
///
/// **Mutation caught:** a lane past the sixty-fourth expert never counting, an expert's first tile off by the tiles of
/// the experts past the first wave, a tile table not emptied past its last tile.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_sort_places_every_pair_as_a_host_counting_sort() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for rows in [1_usize, 7, 100, 256] {
        let mut routes = Vec::with_capacity(rows * 2 * TOP_K);
        for row in 0..rows {
            let mut chosen = vec![200_u32];
            let mut index = 0_usize;
            while chosen.len() < TOP_K {
                let candidate = (mix(0x33 + row as u64, index) % EXPERTS as u64) as u32;
                index += 1;
                if candidate != 13 && !chosen.contains(&candidate) {
                    chosen.push(candidate);
                }
            }
            chosen.sort_unstable();
            routes.extend(&chosen);
            routes.extend((0..TOP_K).map(|slot| (0.125_f32 * (slot + 1) as f32).to_bits()));
        }
        // the host's counting sort
        let capacity = capacity(rows);
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); EXPERTS];
        for row in 0..rows {
            for slot in 0..TOP_K {
                members[routes[row * 2 * TOP_K + slot] as usize].push((row * TOP_K + slot) as u32);
            }
        }
        let mut tiles = vec![EMPTY; capacity];
        let mut slots = vec![EMPTY; capacity * TILE];
        let mut places = vec![0_u32; rows * TOP_K];
        let mut first = 0;
        for (expert, pairs) in members.iter().enumerate() {
            for (at, pair) in pairs.iter().enumerate() {
                slots[first * TILE + at] = *pair;
                places[*pair as usize] = (first * TILE + at) as u32;
            }
            for tile in 0..pairs.len().div_ceil(TILE) {
                tiles[first + tile] = expert as u32;
            }
            first += pairs.len().div_ceil(TILE);
        }
        let counts: Vec<u32> = members.iter().map(|pairs| pairs.len() as u32).collect();
        let route_buffer = upload(
            &runner,
            &routes
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let tile_buffer = upload(&runner, &vec![0x5a; capacity * 4]);
        let slot_buffer = upload(&runner, &vec![0x5a; capacity * TILE * 4]);
        let place_buffer = upload(&runner, &vec![0x5a; rows * TOP_K * 4]);
        let count_buffer = upload(&runner, &vec![0x5a; EXPERTS * 4]);
        runner
            .submit(&[Dispatch {
                program: Program::MoeGroupE256,
                barrier: true,
                workgroups: super::program::moe_group_e256_workgroups(rows),
                arguments: vec![
                    (0, route_buffer.va()),
                    (8, tile_buffer.va()),
                    (16, slot_buffer.va()),
                    (24, place_buffer.va()),
                    (32, rows as u64),
                    (36, capacity as u64),
                    (40, count_buffer.va()),
                ],
            }])
            .expect("the sort runs");
        assert_eq!(
            read_words(&tile_buffer, capacity),
            tiles,
            "tiles at {rows} rows"
        );
        assert_eq!(
            read_words(&slot_buffer, capacity * TILE),
            slots,
            "slots at {rows} rows"
        );
        assert_eq!(
            read_words(&place_buffer, rows * TOP_K),
            places,
            "places at {rows} rows"
        );
        assert_eq!(
            read_words(&count_buffer, EXPERTS),
            counts,
            "counts at {rows} rows"
        );
        println!("qwen4 sort rows={rows} matches");
    }
}

/// **A one-row pass's route writes the sort's words itself** (the decode fusion series): over eight inputs, the route
/// given the tile table, the slots, the places and the counts writes them word for word as `MoeGroupE256` does after
/// the plain route, buffers armed with a pattern neither writes, and the routes themselves unchanged.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_a_one_row_route_writes_the_sorts_words() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let router: Vec<f32> = (0..(EXPERTS + 1) * HIDDEN)
        .map(|index| pseudo_random(0x4e2, index) / 32.0)
        .collect();
    let router_buffer = upload(&runner, &floats(&router));
    let capacity = capacity(1);
    let mut differing = Vec::new();
    for case in 0..8_u64 {
        let hidden: Vec<f32> = (0..HIDDEN)
            .map(|index| pseudo_random(0x900 + case, index))
            .collect();
        let input = upload(&runner, &floats(&hidden));
        let mut words = Vec::new();
        for fused in [false, true] {
            let routes = upload(&runner, &[0xa5; 2 * TOP_K * 4]);
            let shared = upload(&runner, &[0xa5; 4]);
            let partials = upload(&runner, &vec![0xa5; ROUTE_E256_PARTIAL_BYTES]);
            let tiles = upload(&runner, &vec![0x5a; capacity * 4]);
            let slots = upload(&runner, &vec![0x5a; capacity * TILE * 4]);
            let places = upload(&runner, &[0x5a; TOP_K * 4]);
            let counts = upload(&runner, &vec![0x5a; EXPERTS * 4]);
            let mut route = vec![
                (0, routes.va()),
                (8, input.va()),
                (16, router_buffer.va()),
                (24, HIDDEN as u64),
                (28, 1),
                (32, u64::from(1.0_f32.to_bits())),
                (40, 0),
                (48, shared.va()),
                (56, partials.va()),
            ];
            if fused {
                route.extend([
                    (0x40, tiles.va()),
                    (0x48, slots.va()),
                    (0x50, places.va()),
                    (0x58, counts.va()),
                    (0x60, capacity as u64),
                ]);
            }
            let mut plan = vec![
                Dispatch {
                    program: Program::MoeRoutePartialsE256,
                    barrier: true,
                    workgroups: route_partials_workgroups(1),
                    arguments: vec![
                        (0, partials.va()),
                        (8, input.va()),
                        (16, router_buffer.va()),
                        (24, HIDDEN as u64),
                        (28, 1),
                    ],
                },
                Dispatch {
                    program: Program::MoeRouteE256Shared,
                    barrier: true,
                    workgroups: 1,
                    arguments: route,
                },
            ];
            if !fused {
                plan.push(Dispatch {
                    program: Program::MoeGroupE256,
                    barrier: true,
                    workgroups: super::program::moe_group_e256_workgroups(1),
                    arguments: vec![
                        (0, routes.va()),
                        (8, tiles.va()),
                        (16, slots.va()),
                        (24, places.va()),
                        (32, 1),
                        (36, capacity as u64),
                        (40, counts.va()),
                    ],
                });
            }
            runner.submit(&plan).expect("the route runs");
            words.push([
                read_words(&routes, 2 * TOP_K),
                read_words(&tiles, capacity),
                read_words(&slots, capacity * TILE),
                read_words(&places, TOP_K),
                read_words(&counts, EXPERTS),
            ]);
        }
        for (name, (want, got)) in ["routes", "tiles", "slots", "places", "counts"]
            .iter()
            .zip(words[0].iter().zip(&words[1]))
        {
            if want != got {
                differing.push(format!("case {case} {name}: {want:?} against {got:?}"));
            }
        }
    }
    println!("qwen4 one-row route sort differing={}", differing.len());
    assert!(differing.is_empty(), "{differing:#?}");
}

/// `schedule::routed`'s rows a `MoeRoutePartialsE256Rows` workgroup scores and the count from which a pass runs it.
const ROUTE_E256_ROWS_ROWS: usize = 8;
const ROUTE_E256_ROWS_FROM: usize = 128;

/// **The two router partials programs write the same words for every row at any count, and nothing past it.**
///
/// `schedule::routed::route_partials_dispatch` chooses `MoeRoutePartialsE256Rows` for a pass of
/// [`ROUTE_E256_ROWS_FROM`] rows or more and `MoeRoutePartialsE256` below, so a row's partials, and every logit,
/// route and weight folded from them, must not depend on which ran. Counts on both sides of the threshold and of a
/// workgroup's eight rows, a pass of one row and a joined pass's 2,048: each program writes into a buffer of `0xa5`
/// words eight rows longer than the count, and every word of the two buffers is compared, the ones past the count too.
/// The router carries signed zeros, denormals and values near `f32`'s range beside a trained router's scale, so a
/// fused or reordered sum would round apart. The rows' device time beside the decode program's at one and eight
/// passes' rows is printed (diagnostic).
///
/// **Mutation caught:** a product fused into its sum, terms summed in another order or from another start, a quad
/// stored at another partial's or expert's place, the shared gate's row scored for the wrong row or not at all, a row
/// past the count stored, a workgroup's rows reading one row's values.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_two_router_partials_programs_write_the_same_words() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let router: Vec<f32> = (0..(EXPERTS + 1) * HIDDEN)
        .map(|index| match mix(0x5e7, index) % 97 {
            0 => -0.0,
            1 => f32::from_bits(1 + (mix(0x5e8, index) % 0x007f_ffff) as u32),
            2 => 1.0e18 * pseudo_random(0x5e9, index),
            _ => pseudo_random(0x4e1, index) / 32.0,
        })
        .collect();
    let most = 2_048;
    let hidden: Vec<f32> = (0..most * HIDDEN)
        .map(|index| match mix(0x6a1, index) % 89 {
            0 => 0.0,
            1 => -f32::from_bits(1 + (mix(0x6a2, index) % 0x007f_ffff) as u32),
            _ => pseudo_random(0x77 + (index / HIDDEN) as u64, index % HIDDEN),
        })
        .collect();
    let router_buffer = upload(&runner, &floats(&router));
    let input = upload(&runner, &floats(&hidden));
    let words = ROUTE_E256_PARTIAL_BYTES / 4;
    let mut differing = Vec::new();
    for rows in [
        1, 7, 8, 9, 15, 16, 17, 37, 127, 128, 129, 255, 256, 1_000, 1_024, 2_040, 2_047, 2_048,
    ] {
        let length = (rows + ROUTE_E256_ROWS_ROWS).min(most + ROUTE_E256_ROWS_ROWS)
            * ROUTE_E256_PARTIAL_BYTES;
        let run = |runner: &mut DispatchRunner, program: Program, workgroups: u32| {
            let out = upload(runner, &vec![0xa5; length]);
            let arguments = vec![
                (0, out.va()),
                (8, input.va()),
                (16, router_buffer.va()),
                (24, HIDDEN as u64),
                (28, rows as u64),
            ];
            runner
                .submit(&[Dispatch {
                    program,
                    barrier: true,
                    workgroups,
                    arguments,
                }])
                .expect("the partials run");
            read_words(&out, length / 4)
        };
        let decode = run(
            &mut runner,
            Program::MoeRoutePartialsE256,
            route_partials_workgroups(rows),
        );
        let prompt = run(
            &mut runner,
            Program::MoeRoutePartialsE256Rows,
            rows.div_ceil(ROUTE_E256_ROWS_ROWS) as u32,
        );
        for (at, (want, got)) in decode.iter().zip(&prompt).enumerate() {
            if want != got && differing.len() < 32 {
                differing.push(format!(
                    "rows {rows}: row {} scored {} partial {}: {want:#x} against {got:#x}",
                    at / words,
                    at % words / 16,
                    at % 16
                ));
            }
        }
        let untouched = decode[rows * words..]
            .iter()
            .all(|word| *word == 0xa5a5_a5a5);
        if !untouched {
            differing.push(format!(
                "rows {rows}: the decode program wrote past the count"
            ));
        }
    }
    const { assert!(ROUTE_E256_ROWS_FROM > 1 && ROUTE_E256_ROWS_FROM <= 2_048) };
    for rows in [64, 128, 256, 512, 1_024, 2_048] {
        let out = upload(&runner, &vec![0; rows * ROUTE_E256_PARTIAL_BYTES]);
        let arguments = vec![
            (0, out.va()),
            (8, input.va()),
            (16, router_buffer.va()),
            (24, HIDDEN as u64),
            (28, rows as u64),
        ];
        let mut time = |program: Program, workgroups: u32| {
            let plan: Vec<Dispatch> = (0..20)
                .map(|_| Dispatch {
                    program,
                    barrier: true,
                    workgroups,
                    arguments: arguments.clone(),
                })
                .collect();
            runner.submit(&plan).expect("warm");
            runner.submit(&plan).expect("timed").as_secs_f64() * 1e6 / 20.0
        };
        let decode = time(
            Program::MoeRoutePartialsE256,
            route_partials_workgroups(rows),
        );
        let prompt = time(
            Program::MoeRoutePartialsE256Rows,
            rows.div_ceil(ROUTE_E256_ROWS_ROWS) as u32,
        );
        println!(
            "qwen4 router partials rows={rows} decode_us={decode:.1} rows_us={prompt:.1} (diagnostic)"
        );
    }
    println!(
        "qwen4 router partials programs differing={}",
        differing.len()
    );
    assert!(differing.is_empty(), "{differing:#?}");
}
