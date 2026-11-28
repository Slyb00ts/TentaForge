// =============================================================================
// File: routed_experts_device_tests.rs
// Description: The routed feed-forward's programs on the card (OLMoE, ADR-0066, the AMD design note's slice S6): the router against the CPU oracle bit for bit on the real layer-0 router and on hostile logits, the sort against a host counting sort, every expert-sorted row against the sixteen-token products on its plane, the combine against the oracle bit for bit, and the whole block's rows alone against the same rows inside batches of 2, 8 and 32.
// Example: cargo test -p tenta-backend-amd --features amd --lib routed_experts -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the routed feed-forward's programs promise, one at a time and then chained** (design
//! note §4.2 and slice S6), before any engine runs them (slice S7):
//!
//! - `MoeRoute` answers `tenta_reference::olmoe::router_logits` and `route` **bit for bit** — the
//!   logits, the chosen experts and their weights — on OLMoE's own layer-0 router (`F32`, read from
//!   the frozen file) over injected hidden rows, with and without the top-k normalisation and a
//!   routed scale, and on hostile logits: all equal, ties across the eighth place, NaN, infinities,
//!   denormals and an infinite router row (ADR-0066 tests 1 and 4).
//! - `MoeGroup` places every pair exactly where a host counting sort does: the tile table, every
//!   sorted row's pair, every pair's sorted row and each expert's count, an expert with no rows and
//!   one spanning several tiles included.
//! - `MoeGatherHalf` + `Q4GemmF16Experts` / `Q6GemmF16Experts`: every expert-sorted row's output is
//!   the bits `PrefillHalf` + `Q4GemmF16T16` / `Q6GemmF16T16` answer for that row over its expert's
//!   plane, alone in a tile and among fifteen other rows at another place of the tile.
//! - `MoeCombine` answers `x + tenta_reference::olmoe::combine` bit for bit, whatever order the
//!   terms are listed in.
//! - The chained block (router, sort, gather, gate and up, `SiluHalf`, down, combine): a row's
//!   answer is the same bits alone and inside passes of 2, 8 and 32 rows with other neighbours, and
//!   it agrees with a host reference that decodes the planes through `tenta-quant` and computes in
//!   binary64.
//!
//! The real-file tests are SKIPPED (they print so and pass) when the frozen OLMoE file is absent.

use std::collections::BTreeMap;
use std::path::Path;

use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
};
use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::olmoe::{RouterSpec, combine, route, router_logits};

use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, gemm_arguments, half_arguments, silu_half_arguments, sliced_workgroups,
};
use crate::memory::MemoryBuffer;

/// The frozen OLMoE file (`FrozenModelProfile::Olmoe1b7bQ4Km`).
fn model_file() -> &'static str {
    tenta_test_models::path("olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf")
}
const HIDDEN: usize = 2_048;
const WIDTH: usize = 1_024;
const EXPERTS: usize = 64;
const TOP_K: usize = 8;
const TILE: usize = 16;
/// Rows of one workgroup of the sixteen-token products: two waves of sixteen.
const PRODUCT_ROWS: usize = 32;
const EMPTY: u32 = u32::MAX;

/// A deterministic value in `[-1.96, 1.96]`, a function of the seed and the index only.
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

fn zeroed(runner: &DispatchRunner, bytes: usize) -> MemoryBuffer {
    runner
        .allocate_device(bytes.max(4) as u64)
        .expect("a buffer")
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn words(values: &[u32]) -> Vec<u8> {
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

/// The tile table's length for a pass of `rows`: a power of two holding the last, partly filled
/// tile of every expert the pass's pairs can reach (at most `min(EXPERTS, TOP_K · rows)`) beside
/// its whole tiles, the engine's `routed_tiles` (sixteen for one row, 128 from eight rows).
fn capacity(rows: usize) -> usize {
    ((TOP_K * rows).div_ceil(TILE) + EXPERTS.min(TOP_K * rows)).next_power_of_two()
}

/// Equal bits, or both NaN (a NaN's payload is the arithmetic's, not a definition's).
fn same(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

// ----------------------------------------------------------------------------------------------
// The programs' argument blocks, word by word as the sources read them.
// ----------------------------------------------------------------------------------------------

fn route_arguments(
    routes: u64,
    hidden: u64,
    router: u64,
    normalise: bool,
    scale: f32,
    logits: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, routes),
        (8, hidden),
        (16, router),
        (24, HIDDEN as u64),
        (28, u64::from(normalise)),
        (32, u64::from(scale.to_bits())),
        (40, logits),
    ]
}

fn group_arguments(
    routes: u64,
    tiles: u64,
    slots: u64,
    places: u64,
    rows: usize,
    capacity: usize,
    counts: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, routes),
        (8, tiles),
        (16, slots),
        (24, places),
        (32, rows as u64),
        (36, capacity as u64),
        (40, counts),
    ]
}

fn gather_arguments(
    output: u64,
    input: u64,
    columns: usize,
    slots: u64,
    shift: u32,
) -> Vec<(usize, u64)> {
    let mut arguments = half_arguments(output, input, columns);
    arguments.push((32, slots));
    arguments.push((40, u64::from(shift)));
    arguments
}

/// One expert product of the block: its program, its planes (expert `e`'s at `planes + e *
/// plane_bytes`) and the plane's `rows` by `columns`.
struct ExpertPlanes {
    program: Program,
    planes: u64,
    plane_bytes: usize,
    rows: usize,
    columns: usize,
    /// Zero for the file's row-major planes, five for the interleaved resident layout.
    group_shift: u32,
}

/// The expert product over a pass's tiles: its grid tile-major (the plane's row groups in the low
/// bits, so `gemm_arguments`' shift and mask words are theirs), every tile of the table's length,
/// empty ones included, then the table and one plane's bytes.
fn experts_dispatch(
    product: &ExpertPlanes,
    output: u64,
    activation: u64,
    capacity: usize,
    tiles: u64,
) -> Dispatch {
    let groups = product.rows
        / if product.program == Program::Q4GemmF16Experts {
            64
        } else {
            PRODUCT_ROWS
        };
    let mut arguments = gemm_arguments(
        output,
        product.planes,
        activation,
        product.rows,
        product.columns,
        groups,
        0,
        false,
        product.group_shift,
    );
    arguments.push((128, tiles));
    arguments.push((136, product.plane_bytes as u64));
    Dispatch {
        program: product.program,
        barrier: true,
        workgroups: (groups * capacity) as u32,
        arguments,
    }
}

fn combine_arguments(
    output: u64,
    residual: u64,
    experts: u64,
    routes: u64,
    places: u64,
) -> Vec<(usize, u64)> {
    vec![
        (0, output),
        (8, residual),
        (16, experts),
        (24, routes),
        (32, places),
        (40, HIDDEN as u64),
        (44, u64::from((HIDDEN / 256).trailing_zeros())),
    ]
}

fn combine_workgroups(rows: usize) -> u32 {
    (rows * HIDDEN / 256) as u32
}

// ----------------------------------------------------------------------------------------------
// The router.
// ----------------------------------------------------------------------------------------------

/// `MoeRoute` over `rows` hidden rows: the sixteen route words of each row and its logits.
fn route_on_card(
    runner: &mut DispatchRunner,
    router: &MemoryBuffer,
    hidden: &[f32],
    normalise: bool,
    scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let rows = hidden.len() / HIDDEN;
    let input = upload(runner, &floats(hidden));
    let routes = upload(runner, &vec![0xa5; rows * 2 * TOP_K * 4]);
    let logits = upload(runner, &vec![0xa5; rows * EXPERTS * 4]);
    runner
        .submit(&[Dispatch {
            program: Program::MoeRoute,
            barrier: true,
            workgroups: rows as u32,
            arguments: route_arguments(
                routes.va(),
                input.va(),
                router.va(),
                normalise,
                scale,
                logits.va(),
            ),
        }])
        .expect("the router runs");
    (
        read_words(&routes, rows * 2 * TOP_K),
        logits.read_f32(0, rows * EXPERTS).expect("read"),
    )
}

/// Every row's logits, experts and weights against the oracle's; answers the rows that differ.
fn router_mismatches(
    router: &[f32],
    hidden: &[f32],
    spec: &RouterSpec,
    routes: &[u32],
    logits: &[f32],
) -> Vec<String> {
    let mut differing = Vec::new();
    for (row, values) in hidden.as_chunks::<HIDDEN>().0.iter().enumerate() {
        let want_logits = router_logits(spec, router, values);
        let got_logits = &logits[row * EXPERTS..(row + 1) * EXPERTS];
        for (expert, (want, got)) in want_logits.iter().zip(got_logits).enumerate() {
            if !same(*want, *got) {
                differing.push(format!(
                    "row {row} logit {expert}: {want:e} against {got:e}"
                ));
            }
        }
        let want = route(spec, &want_logits).expect("the oracle routes");
        let got = &routes[row * 2 * TOP_K..(row + 1) * 2 * TOP_K];
        let experts: Vec<usize> = got[..TOP_K].iter().map(|word| *word as usize).collect();
        let weights: Vec<f32> = got[TOP_K..]
            .iter()
            .map(|word| f32::from_bits(*word))
            .collect();
        if experts != want.experts {
            differing.push(format!(
                "row {row} experts {experts:?} against {:?}",
                want.experts
            ));
        }
        for (slot, (want, got)) in want.weights.iter().zip(&weights).enumerate() {
            if !same(*want, *got) {
                differing.push(format!(
                    "row {row} weight {slot}: {want:e} ({:#x}) against {got:e} ({:#x})",
                    want.to_bits(),
                    got.to_bits()
                ));
            }
        }
    }
    differing
}

fn open_model() -> Option<ReferenceGguf> {
    if !Path::new(model_file()).exists() {
        println!(
            "routed-experts SKIPPED: {model_file} is absent",
            model_file = model_file()
        );
        return None;
    }
    Some(ReferenceGguf::open(model_file()).expect("the frozen OLMoE file opens"))
}

/// Layer `layer`'s router: sixty-four expert rows of the hidden width, `F32`.
fn router_of(model: &ReferenceGguf, layer: usize) -> Vec<f32> {
    let tensor = model
        .tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
        .expect("the router");
    let bytes = model.read_rows(tensor, 0, EXPERTS).expect("its rows");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// Injected hidden rows: a function of the seed and the row's index, so a row is the same row in
/// any pass.
fn hidden_rows(seeds: &[u64]) -> Vec<f32> {
    seeds
        .iter()
        .flat_map(|seed| (0..HIDDEN).map(move |index| pseudo_random(*seed, index) * 1.3))
        .collect()
}

/// **ADR-0066 test 1 on the card: the router answers the oracle bit for bit.**
///
/// Forty injected rows over OLMoE's layer-0 router (and layer 9's), the logits, the experts and
/// the weights of each against `router_logits` and `route`; then the same rows with the top-k
/// normalisation and a routed scale of 2.5, which OLMoE does not use but the record allows.
///
/// **Mutation caught:** a fused multiply-add in the product, the partials summed in another order,
/// the selection on the weights instead of the raw logits, the normaliser over the chosen experts
/// where it should be over all, an unsorted chosen set, or a division that is not correctly
/// rounded.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_router_answers_the_oracle_bit_for_bit_on_olmoes_router() {
    let Some(model) = open_model() else {
        return;
    };
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let seeds: Vec<u64> = (0..40).map(|row| 0x700 + row).collect();
    let hidden = hidden_rows(&seeds);
    for layer in [0, 9] {
        let router = router_of(&model, layer);
        let router_buffer = upload(&runner, &floats(&router));
        for (normalise, scale) in [(false, 1.0_f32), (true, 2.5)] {
            let spec = RouterSpec {
                normalise_topk: normalise,
                routed_scale: scale,
                ..RouterSpec::olmoe(EXPERTS, TOP_K)
            };
            let (routes, logits) =
                route_on_card(&mut runner, &router_buffer, &hidden, normalise, scale);
            let differing = router_mismatches(&router, &hidden, &spec, &routes, &logits);
            println!(
                "routed-experts router layer={layer} normalise={normalise} scale={scale} rows={} differing={}",
                seeds.len(),
                differing.len()
            );
            assert!(differing.is_empty(), "{differing:#?}");
        }
    }
}

/// A router that injects one row of logits: expert `i`'s row holds `values[i]` at column zero and
/// zeros elsewhere, so the hidden row `(1, 0, 0, ...)` has logit `values[i]` exactly — every other
/// term is `0 * 0`. One router a row: a NaN or an infinity at another row's column would reach
/// every row through `NaN * 0`.
fn injecting_router(values: &[f32; EXPERTS]) -> (Vec<f32>, Vec<f32>) {
    let mut router = vec![0.0_f32; EXPERTS * HIDDEN];
    for (expert, value) in values.iter().enumerate() {
        router[expert * HIDDEN] = *value;
    }
    let mut hidden = vec![0.0_f32; HIDDEN];
    hidden[0] = 1.0;
    (router, hidden)
}

/// **ADR-0066 test 4 on the card: the selection order and the weights on hostile logits.**
///
/// Every row bit for bit the oracle's (a NaN weight against a NaN weight): all logits equal (the
/// eight lowest indices, each `1/64`); twelve experts tied above the rest across the eighth place
/// (the eight lowest of them); ties at the eighth place below a clear leader; NaN at most experts,
/// below every number, and at every expert; a positive and a negative infinity; denormal logits
/// beside zeros; logits a thousand apart (an `exp` that underflows); and one expert's router row
/// infinite under an ordinary hidden row.
///
/// **Mutation run (2026-11-05):** equal values ranked by descending index (the key's index term not
/// reversed) — 18 words differ here, while the real-router test, whose logits never tie, still
/// passes. By the cases' construction it also catches NaN ranked above the numbers, `-0` and `+0`
/// ranked apart and denormals flushed (not run as mutations).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_selection_keeps_adr_0066s_order_on_hostile_logits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut rows: Vec<[f32; EXPERTS]> = Vec::new();
    rows.push([0.0; EXPERTS]);
    let mut tied = [-1.0_f32; EXPERTS];
    for expert in [3, 9, 17, 20, 33, 40, 41, 50, 55, 60, 61, 63] {
        tied[expert] = 5.0;
    }
    rows.push(tied);
    let mut boundary = [-3.0_f32; EXPERTS];
    boundary[40] = 9.0;
    for expert in [2, 7, 12, 30, 31, 44, 45, 52, 58, 62] {
        boundary[expert] = 1.5;
    }
    rows.push(boundary);
    let mut nan = [f32::NAN; EXPERTS];
    for (expert, value) in [(10, 0.5_f32), (20, -7.0), (35, 2.0), (63, -0.25)] {
        nan[expert] = value;
    }
    rows.push(nan);
    rows.push([f32::NAN; EXPERTS]);
    let mut negative_nan = [f32::from_bits(0xffc0_0001); EXPERTS];
    negative_nan[1] = f32::NEG_INFINITY;
    rows.push(negative_nan);
    let mut infinite = [0.25_f32; EXPERTS];
    infinite[17] = f32::INFINITY;
    infinite[4] = f32::NEG_INFINITY;
    rows.push(infinite);
    let mut all_negative_infinity = [f32::NEG_INFINITY; EXPERTS];
    all_negative_infinity[50] = -3.0;
    rows.push(all_negative_infinity);
    let mut denormal = [0.0_f32; EXPERTS];
    for (expert, bits) in [
        (5_usize, 1_u32),
        (6, 2),
        (40, 0x0040_0000),
        (41, 0x8000_0001),
    ] {
        denormal[expert] = f32::from_bits(bits);
    }
    rows.push(denormal);
    let spread: [f32; EXPERTS] = std::array::from_fn(|expert| 1_000.0 - 31.0 * expert as f32);
    rows.push(spread);
    let near: [f32; EXPERTS] = std::array::from_fn(|expert| {
        f32::from_bits(0x3f80_0000 + (expert as u32 % 5)) * if expert % 2 == 0 { 1.0 } else { -1.0 }
    });
    rows.push(near);
    let mut cases: Vec<(Vec<f32>, Vec<f32>)> = rows.iter().map(injecting_router).collect();
    // An ordinary row over a router whose expert 7 is infinite: its logit is +inf or NaN.
    let mut router: Vec<f32> = (0..EXPERTS * HIDDEN)
        .map(|index| pseudo_random(0x92, index) / 16.0)
        .collect();
    for column in 0..HIDDEN {
        router[7 * HIDDEN + column] = f32::INFINITY;
    }
    cases.push((
        router,
        (0..HIDDEN)
            .map(|index| pseudo_random(0x91, index))
            .collect(),
    ));
    for (normalise, scale) in [(false, 1.0_f32), (true, 0.5)] {
        let spec = RouterSpec {
            normalise_topk: normalise,
            routed_scale: scale,
            ..RouterSpec::olmoe(EXPERTS, TOP_K)
        };
        let mut chosen = Vec::new();
        let mut differing = Vec::new();
        for (case, (router, hidden)) in cases.iter().enumerate() {
            let router_buffer = upload(&runner, &floats(router));
            let (routes, logits) =
                route_on_card(&mut runner, &router_buffer, hidden, normalise, scale);
            differing.extend(
                router_mismatches(router, hidden, &spec, &routes, &logits)
                    .into_iter()
                    .map(|line| format!("case {case}: {line}")),
            );
            chosen.push(routes[..TOP_K].to_vec());
        }
        println!(
            "routed-experts hostile normalise={normalise} cases={} differing={}",
            cases.len(),
            differing.len()
        );
        assert!(differing.is_empty(), "{differing:#?}");
        // The rules spelled out beside the oracle's word for them: all equal, the eight lowest
        // indices; twelve tied, the eight lowest of them; the leader, then the seven lowest of the
        // tied ten; NaN below every number, the four numbers then the four lowest-index NaNs; all
        // NaN, the eight lowest.
        assert_eq!(chosen[0], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(chosen[1], [3, 9, 17, 20, 33, 40, 41, 50]);
        assert_eq!(chosen[2], [2, 7, 12, 30, 31, 40, 44, 45]);
        assert_eq!(chosen[3], [0, 1, 2, 3, 10, 20, 35, 63]);
        assert_eq!(chosen[4], [0, 1, 2, 3, 4, 5, 6, 7]);
        // denormals kept: three tiny positives above the zeros, a tiny negative below them
        assert_eq!(chosen[8], [0, 1, 2, 3, 4, 5, 6, 40]);
    }
}

// ----------------------------------------------------------------------------------------------
// The sort.
// ----------------------------------------------------------------------------------------------

/// What `MoeGroup` writes, computed on the host.
#[derive(Debug, PartialEq)]
struct Sorted {
    tiles: Vec<u32>,
    slots: Vec<u32>,
    places: Vec<u32>,
    counts: Vec<u32>,
}

fn sort_on_host(routes: &[u32], rows: usize) -> Sorted {
    let capacity = capacity(rows);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); EXPERTS];
    for row in 0..rows {
        for slot in 0..TOP_K {
            let expert = routes[row * 2 * TOP_K + slot] as usize;
            members[expert].push((row * TOP_K + slot) as u32);
        }
    }
    let mut tiles = vec![EMPTY; capacity];
    let mut slots = vec![EMPTY; capacity * TILE];
    let mut places = vec![0_u32; rows * TOP_K];
    let mut first = 0;
    for (expert, pairs) in members.iter().enumerate() {
        for (at, pair) in pairs.iter().enumerate() {
            let place = first * TILE + at;
            slots[place] = *pair;
            places[*pair as usize] = place as u32;
        }
        for tile in 0..pairs.len().div_ceil(TILE) {
            tiles[first + tile] = expert as u32;
        }
        first += pairs.len().div_ceil(TILE);
    }
    Sorted {
        tiles,
        slots,
        places,
        counts: members.iter().map(|pairs| pairs.len() as u32).collect(),
    }
}

struct SortBuffers {
    tiles: MemoryBuffer,
    slots: MemoryBuffer,
    places: MemoryBuffer,
    counts: MemoryBuffer,
}

fn sort_buffers(runner: &DispatchRunner, rows: usize) -> SortBuffers {
    let capacity = capacity(rows);
    SortBuffers {
        tiles: upload(runner, &vec![0x5a; capacity * 4]),
        slots: upload(runner, &vec![0x5a; capacity * TILE * 4]),
        places: upload(runner, &vec![0x5a; rows * TOP_K * 4]),
        counts: upload(runner, &vec![0x5a; EXPERTS * 4]),
    }
}

fn group_dispatch(routes: u64, buffers: &SortBuffers, rows: usize) -> Dispatch {
    Dispatch {
        program: Program::MoeGroup,
        barrier: true,
        workgroups: 1,
        arguments: group_arguments(
            routes,
            buffers.tiles.va(),
            buffers.slots.va(),
            buffers.places.va(),
            rows,
            capacity(rows),
            buffers.counts.va(),
        ),
    }
}

fn read_sorted(buffers: &SortBuffers, rows: usize) -> Sorted {
    let capacity = capacity(rows);
    Sorted {
        tiles: read_words(&buffers.tiles, capacity),
        slots: read_words(&buffers.slots, capacity * TILE),
        places: read_words(&buffers.places, rows * TOP_K),
        counts: read_words(&buffers.counts, EXPERTS),
    }
}

/// Synthetic routes: each row's eight distinct experts in ascending order, never expert 13, expert
/// 5 in every row (so it spans several tiles) and the rest a function of the row.
fn synthetic_routes(rows: usize) -> Vec<u32> {
    let mut routes = Vec::with_capacity(rows * 2 * TOP_K);
    for row in 0..rows {
        let mut chosen = vec![5_u32];
        let mut index = 0;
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
    routes
}

/// **The sort places every pair where a host counting sort does.**
///
/// Passes of 1, 2, 7, 32, 100 and 256 rows of synthetic routes (one expert in every row, so it
/// spans several tiles, and one in none): the whole tile table to its length, every slot (padding
/// rows included), every pair's place and every count, word for word.
///
/// **Mutation caught:** a pair placed out of `(row, slot)` order, an expert's first tile off by its
/// own tiles, a tile table not emptied past its last tile, a padding slot left unwritten.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_sort_places_every_pair_as_a_host_counting_sort() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for rows in [1_usize, 2, 7, 32, 100, 256] {
        let routes = synthetic_routes(rows);
        let route_buffer = upload(&runner, &words(&routes));
        let buffers = sort_buffers(&runner, rows);
        runner
            .submit(&[group_dispatch(route_buffer.va(), &buffers, rows)])
            .expect("the sort runs");
        let got = read_sorted(&buffers, rows);
        let want = sort_on_host(&routes, rows);
        assert_eq!(want.counts[13], 0);
        assert!(want.counts[5] as usize == rows);
        println!(
            "routed-experts sort rows={rows} capacity={} tiles_used={} equal={}",
            capacity(rows),
            want.tiles.iter().filter(|tile| **tile != EMPTY).count(),
            got == want
        );
        assert_eq!(got, want, "a pass of {rows} rows");
    }
}

// ----------------------------------------------------------------------------------------------
// The expert products and the chained block, on the real planes.
// ----------------------------------------------------------------------------------------------

/// One layer's routed tensors, resident as the file stores them (row-major, so a group shift of
/// zero), each expert's plane after the one before.
struct Layer {
    router: Vec<f32>,
    router_buffer: MemoryBuffer,
    gate: MemoryBuffer,
    up: MemoryBuffer,
    down: MemoryBuffer,
    gate_bytes: Vec<u8>,
    up_bytes: Vec<u8>,
    down_bytes: Vec<u8>,
    /// Whether the down planes are `Q6_K` (else `Q4_K`).
    down_q6: bool,
    /// The layout of the planes on the card: zero row-major, five interleaved.
    group_shift: u32,
}

impl Layer {
    fn load(runner: &DispatchRunner, model: &ReferenceGguf, layer: usize) -> Self {
        let tensor = |part: &str| {
            let tensor = model
                .tensor(&format!("blk.{layer}.{part}.weight"))
                .expect("the tensor");
            let rows = tensor.rows().expect("its rows");
            (
                model.read_rows(tensor, 0, rows).expect("its bytes"),
                tensor.quantization,
            )
        };
        let (gate_bytes, gate_format) = tensor("ffn_gate_exps");
        let (up_bytes, up_format) = tensor("ffn_up_exps");
        let (down_bytes, down_format) = tensor("ffn_down_exps");
        use tenta_reference::gguf::ReferenceQuantization as Format;
        assert_eq!((gate_format, up_format), (Format::Q4K, Format::Q4K));
        let down_q6 = match down_format {
            Format::Q6K => true,
            Format::Q4K => false,
            other => panic!("layer {layer}'s down planes are {other:?}"),
        };
        let router = router_of(model, layer);
        Self {
            router_buffer: upload(runner, &floats(&router)),
            router,
            gate: upload(runner, &gate_bytes),
            up: upload(runner, &up_bytes),
            down: upload(runner, &down_bytes),
            gate_bytes,
            up_bytes,
            down_bytes,
            down_q6,
            group_shift: 0,
        }
    }

    /// **The same layer with every expert plane in the interleaved resident layout** (ADR-0016's
    /// 32-row groups, `tenta_execution_artifact::write_resident_tensor` a plane): what the routed
    /// engine's load writes into its arena.
    fn interleaved(&self, runner: &DispatchRunner) -> Self {
        let interleave = |bytes: &[u8], rows: usize, columns: usize, q6: bool| -> Vec<u8> {
            let block = if q6 { 210 } else { 144 };
            let plane = rows * (columns / 256) * block;
            let hash = tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("tentaforge-model-source", 1).expect("a schema"),
                [7; 32],
            );
            let record = tenta_execution_artifact::ResidentMetadataSource {
                name: "blk.0.ffn_gate_exps.weight".to_owned(),
                source_artifact_hash: hash.clone(),
                source_byte_offset: 0,
                source_byte_length: plane as u64,
                source_dimensions: vec![columns as u64, rows as u64],
                source_encoding: if q6 { 4 } else { 3 },
                source_content_hash: hash,
                destination_span: 0,
                destination_offset: 0,
                destination_length: plane as u64,
                destination_rows: rows as u32,
                destination_columns: columns as u32,
                destination_groups: (rows / 32) as u32,
                destination_encoding: if q6 { 8 } else { 7 },
                destination_group_shift: 5,
                destination_row_padding: 0,
                destination_block_bytes: block as u32,
                destination_alignment: 256,
            };
            let mut out = vec![0_u8; bytes.len()];
            for (source, destination) in bytes.chunks(plane).zip(out.chunks_mut(plane)) {
                tenta_execution_artifact::write_resident_tensor(&record, source, destination)
                    .expect("a plane transcoded");
            }
            assert_ne!(out, bytes, "the interleaved layout moves the blocks");
            out
        };
        let gate = interleave(&self.gate_bytes, WIDTH, HIDDEN, false);
        let up = interleave(&self.up_bytes, WIDTH, HIDDEN, false);
        let down = interleave(&self.down_bytes, HIDDEN, WIDTH, self.down_q6);
        Self {
            router: self.router.clone(),
            router_buffer: upload(runner, &floats(&self.router)),
            gate: upload(runner, &gate),
            up: upload(runner, &up),
            down: upload(runner, &down),
            gate_bytes: self.gate_bytes.clone(),
            up_bytes: self.up_bytes.clone(),
            down_bytes: self.down_bytes.clone(),
            down_q6: self.down_q6,
            group_shift: 5,
        }
    }

    const fn gate_plane_bytes() -> usize {
        WIDTH * (HIDDEN / 256) * 144
    }

    const fn down_plane_bytes(&self) -> usize {
        HIDDEN * (WIDTH / 256) * if self.down_q6 { 210 } else { 144 }
    }

    const fn down_program(&self) -> Program {
        if self.down_q6 {
            Program::Q6GemmF16Experts
        } else {
            Program::Q4GemmF16Experts
        }
    }

    const fn down_dense_program(&self) -> Program {
        if self.down_q6 {
            Program::Q6GemmF16T16
        } else {
            Program::Q4GemmF16T16
        }
    }
}

/// Everything one pass of the chained block wrote.
struct Block {
    routes: Vec<u32>,
    sorted: Sorted,
    gate: Vec<f32>,
    up: Vec<f32>,
    experts: Vec<f32>,
    output: Vec<f32>,
}

/// **The routed feed-forward of `hidden`'s rows, chained in one submission**: router, sort,
/// gather, gate and up, `SiluHalf`, down, combine into `residual`.
fn block_on_card(
    runner: &mut DispatchRunner,
    layer: &Layer,
    hidden: &[f32],
    residual: &[f32],
) -> Block {
    let rows = hidden.len() / HIDDEN;
    let capacity = capacity(rows);
    let sorted_rows = capacity * TILE;
    let input = upload(runner, &floats(hidden));
    let residual = upload(runner, &floats(residual));
    let routes = zeroed(runner, rows * 2 * TOP_K * 4);
    let buffers = sort_buffers(runner, rows);
    let tile = zeroed(runner, sorted_rows * HIDDEN * 2);
    let gate = zeroed(runner, sorted_rows * WIDTH * 4);
    let up = zeroed(runner, sorted_rows * WIDTH * 4);
    let activated = zeroed(runner, sorted_rows * WIDTH * 2);
    let experts = zeroed(runner, sorted_rows * HIDDEN * 4);
    let output = zeroed(runner, rows * HIDDEN * 4);
    let plan = [
        Dispatch {
            program: Program::MoeRoute,
            barrier: true,
            workgroups: rows as u32,
            arguments: route_arguments(
                routes.va(),
                input.va(),
                layer.router_buffer.va(),
                false,
                1.0,
                0,
            ),
        },
        group_dispatch(routes.va(), &buffers, rows),
        Dispatch {
            program: Program::MoeGatherHalf,
            barrier: true,
            workgroups: sliced_workgroups(HIDDEN, sorted_rows),
            arguments: gather_arguments(
                tile.va(),
                input.va(),
                HIDDEN,
                buffers.slots.va(),
                TOP_K.trailing_zeros(),
            ),
        },
        experts_dispatch(
            &ExpertPlanes {
                program: Program::Q4GemmF16Experts,
                planes: layer.gate.va(),
                plane_bytes: Layer::gate_plane_bytes(),
                rows: WIDTH,
                columns: HIDDEN,
                group_shift: layer.group_shift,
            },
            gate.va(),
            tile.va(),
            capacity,
            buffers.tiles.va(),
        ),
        experts_dispatch(
            &ExpertPlanes {
                program: Program::Q4GemmF16Experts,
                planes: layer.up.va(),
                plane_bytes: Layer::gate_plane_bytes(),
                rows: WIDTH,
                columns: HIDDEN,
                group_shift: layer.group_shift,
            },
            up.va(),
            tile.va(),
            capacity,
            buffers.tiles.va(),
        ),
        Dispatch {
            program: Program::SiluHalf,
            barrier: true,
            workgroups: sliced_workgroups(WIDTH, sorted_rows),
            arguments: silu_half_arguments(activated.va(), gate.va(), up.va(), WIDTH),
        },
        experts_dispatch(
            &ExpertPlanes {
                program: layer.down_program(),
                planes: layer.down.va(),
                plane_bytes: layer.down_plane_bytes(),
                rows: HIDDEN,
                columns: WIDTH,
                group_shift: layer.group_shift,
            },
            experts.va(),
            activated.va(),
            capacity,
            buffers.tiles.va(),
        ),
        Dispatch {
            program: Program::MoeCombine,
            barrier: true,
            workgroups: combine_workgroups(rows),
            arguments: combine_arguments(
                output.va(),
                residual.va(),
                experts.va(),
                routes.va(),
                buffers.places.va(),
            ),
        },
    ];
    runner.submit(&plan).expect("the routed block runs");
    Block {
        routes: read_words(&routes, rows * 2 * TOP_K),
        sorted: read_sorted(&buffers, rows),
        gate: gate.read_f32(0, sorted_rows * WIDTH).expect("read"),
        up: up.read_f32(0, sorted_rows * WIDTH).expect("read"),
        experts: experts.read_f32(0, sorted_rows * HIDDEN).expect("read"),
        output: output.read_f32(0, rows * HIDDEN).expect("read"),
    }
}

/// `PrefillHalf` then the sixteen-token product over one plane, for one tile of sixteen rows
/// (`rows` row-major `f32`, `columns` wide); its `outputs` rows, row-major.
fn dense_on_card(
    runner: &mut DispatchRunner,
    program: Program,
    plane: u64,
    rows: &[f32],
    columns: usize,
    outputs: usize,
) -> Vec<f32> {
    assert_eq!(rows.len(), TILE * columns);
    let input = upload(runner, &floats(rows));
    let tile = zeroed(runner, TILE * columns * 2);
    let output = zeroed(runner, TILE * outputs * 4);
    runner
        .submit(&[
            Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, TILE),
                arguments: half_arguments(tile.va(), input.va(), columns),
            },
            Dispatch {
                program,
                barrier: true,
                workgroups: (outputs / PRODUCT_ROWS) as u32,
                arguments: gemm_arguments(
                    output.va(),
                    plane,
                    tile.va(),
                    outputs,
                    columns,
                    1,
                    0,
                    false,
                    0,
                ),
            },
        ])
        .expect("the dense product runs");
    output.read_f32(0, TILE * outputs).expect("read")
}

/// `SiluHalf` then the sixteen-token product over one plane, for one tile of sixteen rows of gate
/// and up outputs.
fn dense_down_on_card(
    runner: &mut DispatchRunner,
    program: Program,
    plane: u64,
    gate: &[f32],
    up: &[f32],
) -> Vec<f32> {
    let gate = upload(runner, &floats(gate));
    let up = upload(runner, &floats(up));
    let tile = zeroed(runner, TILE * WIDTH * 2);
    let output = zeroed(runner, TILE * HIDDEN * 4);
    runner
        .submit(&[
            Dispatch {
                program: Program::SiluHalf,
                barrier: true,
                workgroups: sliced_workgroups(WIDTH, TILE),
                arguments: silu_half_arguments(tile.va(), gate.va(), up.va(), WIDTH),
            },
            Dispatch {
                program,
                barrier: true,
                workgroups: (HIDDEN / PRODUCT_ROWS) as u32,
                arguments: gemm_arguments(
                    output.va(),
                    plane,
                    tile.va(),
                    HIDDEN,
                    WIDTH,
                    1,
                    0,
                    false,
                    0,
                ),
            },
        ])
        .expect("the dense down product runs");
    output.read_f32(0, TILE * HIDDEN).expect("read")
}

fn differing_bits(left: &[f32], right: &[f32]) -> usize {
    left.iter()
        .zip(right)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// **Every expert-sorted row answers the sixteen-token product's bits for that row on its plane.**
///
/// A pass of 37 rows through layer 0 (`Q6_K` down planes) and layer 2 (`Q4_K` down planes): for
/// sixteen of its pairs, chosen across experts, the row's gate, up and down outputs are compared
/// with `PrefillHalf` + `Q4GemmF16T16` (gate, up) and `SiluHalf` + `Q4GemmF16T16`/`Q6GemmF16T16`
/// (down) on the expert's plane, the row alone at the head of an otherwise zero tile and again at
/// place 11 among fifteen unrelated rows. Every element equal.
///
/// **Mutation caught:** a tile reading another expert's plane, a gathered row read from the wrong
/// source row, a padding slot that is not zero, or a product whose row depends on its neighbours.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_sorted_rows_expert_outputs_are_the_sixteen_token_products_bits() {
    let Some(model) = open_model() else {
        return;
    };
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = 37;
    let seeds: Vec<u64> = (0..rows as u64).map(|row| 0x1100 + row).collect();
    let hidden = hidden_rows(&seeds);
    let neighbours = hidden_rows(&(0..TILE as u64).map(|row| 0x2200 + row).collect::<Vec<_>>());
    for layer_index in [0_usize, 2] {
        let layer = Layer::load(&runner, &model, layer_index);
        let block = block_on_card(&mut runner, &layer, &hidden, &vec![0.0; rows * HIDDEN]);
        assert_eq!(block.sorted, sort_on_host(&block.routes, rows));
        let mut checked = 0;
        let mut seen_experts = BTreeMap::new();
        for pair in (0..rows * TOP_K).step_by(19).take(16) {
            let (row, slot) = (pair / TOP_K, pair % TOP_K);
            let expert = block.routes[row * 2 * TOP_K + slot] as usize;
            *seen_experts.entry(expert).or_insert(0) += 1;
            let place = block.sorted.places[pair] as usize;
            let source = &hidden[row * HIDDEN..(row + 1) * HIDDEN];
            for (at, background) in [(0_usize, None), (11, Some(&neighbours))] {
                let mut tile = background
                    .cloned()
                    .unwrap_or_else(|| vec![0.0; TILE * HIDDEN]);
                tile[at * HIDDEN..(at + 1) * HIDDEN].copy_from_slice(source);
                let gate_plane = layer.gate.va() + (expert * Layer::gate_plane_bytes()) as u64;
                let up_plane = layer.up.va() + (expert * Layer::gate_plane_bytes()) as u64;
                let gate = dense_on_card(
                    &mut runner,
                    Program::Q4GemmF16T16,
                    gate_plane,
                    &tile,
                    HIDDEN,
                    WIDTH,
                );
                let up = dense_on_card(
                    &mut runner,
                    Program::Q4GemmF16T16,
                    up_plane,
                    &tile,
                    HIDDEN,
                    WIDTH,
                );
                let gate_row = &gate[at * WIDTH..(at + 1) * WIDTH];
                let up_row = &up[at * WIDTH..(at + 1) * WIDTH];
                let sorted_gate = &block.gate[place * WIDTH..(place + 1) * WIDTH];
                let sorted_up = &block.up[place * WIDTH..(place + 1) * WIDTH];
                assert_eq!(
                    (
                        differing_bits(gate_row, sorted_gate),
                        differing_bits(up_row, sorted_up)
                    ),
                    (0, 0),
                    "layer {layer_index} pair {pair} (expert {expert}) gate/up at tile place {at}"
                );
                // the down product of the same row's activations, at the same place of a tile
                let mut gate_tile = vec![0.0_f32; TILE * WIDTH];
                let mut up_tile = vec![0.0_f32; TILE * WIDTH];
                if background.is_some() {
                    for (index, value) in gate_tile.iter_mut().enumerate() {
                        *value = pseudo_random(0x3300, index) * 4.0;
                    }
                    for (index, value) in up_tile.iter_mut().enumerate() {
                        *value = pseudo_random(0x3301, index);
                    }
                }
                gate_tile[at * WIDTH..(at + 1) * WIDTH].copy_from_slice(sorted_gate);
                up_tile[at * WIDTH..(at + 1) * WIDTH].copy_from_slice(sorted_up);
                let down_plane = layer.down.va() + (expert * layer.down_plane_bytes()) as u64;
                let down = dense_down_on_card(
                    &mut runner,
                    layer.down_dense_program(),
                    down_plane,
                    &gate_tile,
                    &up_tile,
                );
                let differing = differing_bits(
                    &down[at * HIDDEN..(at + 1) * HIDDEN],
                    &block.experts[place * HIDDEN..(place + 1) * HIDDEN],
                );
                assert_eq!(
                    differing, 0,
                    "layer {layer_index} pair {pair} (expert {expert}) down at tile place {at}"
                );
                checked += 1;
            }
        }
        println!(
            "routed-experts products layer={layer_index} down_q6={} rows={rows} pairs_checked={checked} experts={} differing=0",
            layer.down_q6,
            seen_experts.len()
        );
    }
}

// ----------------------------------------------------------------------------------------------
// The combine.
// ----------------------------------------------------------------------------------------------

/// **The combine is the oracle's, bit for bit.**
///
/// Twenty rows of synthetic routes with weights from `2^-20` to `2^10`, expert outputs whose
/// magnitudes span `2^-30` to `2^30` (so the order of the additions moves the rounding), placed by
/// the card's own sort: every element `x + combine(...)` exactly, the oracle handed the terms in
/// descending expert order (it sorts them itself).
///
/// **Mutation run (2026-11-05):** the slots added in descending expert order — 10,505 of the 40,960
/// elements differ. By construction it also catches a fused multiply-add or the residual added before
/// the terms (not run as mutations).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_combine_is_the_oracles_bit_for_bit() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = 20;
    let mut routes = synthetic_routes(rows);
    for row in 0..rows {
        for slot in 0..TOP_K {
            let exponent = ((row * 7 + slot * 3) % 31) as i32 - 20;
            let weight =
                2.0_f32.powi(exponent) * (1.0 + pseudo_random(0x55, row * TOP_K + slot) / 4.0);
            routes[row * 2 * TOP_K + TOP_K + slot] = weight.to_bits();
        }
    }
    let route_buffer = upload(&runner, &words(&routes));
    let buffers = sort_buffers(&runner, rows);
    runner
        .submit(&[group_dispatch(route_buffer.va(), &buffers, rows)])
        .expect("the sort runs");
    let sorted = read_sorted(&buffers, rows);
    assert_eq!(sorted, sort_on_host(&routes, rows));
    let sorted_rows = capacity(rows) * TILE;
    let experts: Vec<f32> = (0..sorted_rows * HIDDEN)
        .map(|index| {
            let exponent = ((index * 13) % 61) as i32 - 30;
            pseudo_random(0x56, index) * 2.0_f32.powi(exponent)
        })
        .collect();
    let residual: Vec<f32> = (0..rows * HIDDEN)
        .map(|index| pseudo_random(0x57, index) * 3.0)
        .collect();
    let expert_buffer = upload(&runner, &floats(&experts));
    let residual_buffer = upload(&runner, &floats(&residual));
    let output = zeroed(&runner, rows * HIDDEN * 4);
    runner
        .submit(&[Dispatch {
            program: Program::MoeCombine,
            barrier: true,
            workgroups: combine_workgroups(rows),
            arguments: combine_arguments(
                output.va(),
                residual_buffer.va(),
                expert_buffer.va(),
                route_buffer.va(),
                buffers.places.va(),
            ),
        }])
        .expect("the combine runs");
    let got = output.read_f32(0, rows * HIDDEN).expect("read");
    let mut differing = 0;
    for row in 0..rows {
        let mut terms: Vec<(usize, f32, &[f32])> = (0..TOP_K)
            .map(|slot| {
                let place = sorted.places[row * TOP_K + slot] as usize;
                (
                    routes[row * 2 * TOP_K + slot] as usize,
                    f32::from_bits(routes[row * 2 * TOP_K + TOP_K + slot]),
                    &experts[place * HIDDEN..(place + 1) * HIDDEN],
                )
            })
            .collect();
        terms.reverse();
        let ffn = combine(HIDDEN, &terms).expect("the oracle combines");
        for column in 0..HIDDEN {
            let want = residual[row * HIDDEN + column] + ffn[column];
            if want.to_bits() != got[row * HIDDEN + column].to_bits() {
                differing += 1;
            }
        }
    }
    println!(
        "routed-experts combine rows={rows} elements={} differing={differing}",
        rows * HIDDEN
    );
    assert_eq!(differing, 0);
}

// ----------------------------------------------------------------------------------------------
// The chained block: row invariance and agreement.
// ----------------------------------------------------------------------------------------------

/// **A row's answer through the whole routed block is its own: alone, and inside passes of 2, 8
/// and 32 rows with different neighbours, the same bits** (design note §4.2; ADR-0066 test 2 at the
/// programs' level, before S7 runs it through the engine).
///
/// Layers 0 (`Q6_K` down planes) and 2 (`Q4_K`). Rows 3 and 21 of a fixed set: each alone, then at
/// the head, the end and the middle of passes whose other rows come from other seeds — the pass's
/// expert tiles, their fill and every tile's neighbours differ every time. The route words and the
/// output row must be the same bits. Then the sixteen pairs of two rows are held to binary64 over
/// rows decoded through `tenta-quant`, stage by stage: thirty-two of each pair's gate and up outputs
/// against `W h`, and thirty-two of its down outputs against `Wdown a`, `a` the SiLU product of the
/// card's own gate and up outputs; each within `1e-2` of the sample's largest magnitude (the card's
/// operands are half precision). The routes are held to the oracle's bit for bit on the way.
///
/// **Mutation caught:** a product whose row depends on its tile's neighbours, a combine reading
/// another row's slots or places, a sort whose layout leaks into a row's arithmetic.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_rows_routed_block_answer_is_its_own_alone_and_in_any_batch() {
    let Some(model) = open_model() else {
        return;
    };
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let residual_of = |seeds: &[u64]| -> Vec<f32> {
        seeds
            .iter()
            .flat_map(|seed| (0..HIDDEN).map(move |index| pseudo_random(seed + 0x9000, index)))
            .collect()
    };
    for layer_index in [0_usize, 2] {
        let layer = Layer::load(&runner, &model, layer_index);
        for subject in [0x4003_u64, 0x4021] {
            let alone = block_on_card(
                &mut runner,
                &layer,
                &hidden_rows(&[subject]),
                &residual_of(&[subject]),
            );
            for (count, at, neighbour_seed) in [
                (2_usize, 1_usize, 0x5000_u64),
                (2, 0, 0x5100),
                (8, 5, 0x5200),
                (8, 0, 0x5300),
                (32, 0, 0x5400),
                (32, 31, 0x5500),
                (32, 13, 0x5600),
            ] {
                let seeds: Vec<u64> = (0..count)
                    .map(|row| {
                        if row == at {
                            subject
                        } else {
                            neighbour_seed + row as u64
                        }
                    })
                    .collect();
                let batch = block_on_card(
                    &mut runner,
                    &layer,
                    &hidden_rows(&seeds),
                    &residual_of(&seeds),
                );
                assert_eq!(
                    batch.routes[at * 2 * TOP_K..(at + 1) * 2 * TOP_K],
                    alone.routes[..],
                    "layer {layer_index} row {subject:#x} routes inside {count} at {at}"
                );
                let differing =
                    differing_bits(&batch.output[at * HIDDEN..(at + 1) * HIDDEN], &alone.output);
                println!(
                    "routed-experts block layer={layer_index} row={subject:#x} batch={count} at={at} differing={differing}"
                );
                assert_eq!(differing, 0, "layer {layer_index} inside {count} at {at}");
            }
        }
        // The agreement, stage by stage: every pair of two rows, a sample of each product's
        // outputs against binary64 over the planes' decoded rows.
        let seeds = [0x4003_u64, 0x4021];
        let hidden = hidden_rows(&seeds);
        let block = block_on_card(&mut runner, &layer, &hidden, &vec![0.0; 2 * HIDDEN]);
        let reference = Reference::new();
        let spec = RouterSpec::olmoe(EXPERTS, TOP_K);
        let (mut gate_error, mut down_error) = (0.0_f64, 0.0_f64);
        for row in 0..seeds.len() {
            let h = &hidden[row * HIDDEN..(row + 1) * HIDDEN];
            let oracle = route(&spec, &router_logits(&spec, &layer.router, h)).expect("routed");
            let words = &block.routes[row * 2 * TOP_K..(row + 1) * 2 * TOP_K];
            assert_eq!(
                words[..TOP_K]
                    .iter()
                    .map(|word| *word as usize)
                    .collect::<Vec<_>>(),
                oracle.experts
            );
            assert!(
                oracle
                    .weights
                    .iter()
                    .zip(&words[TOP_K..])
                    .all(|(want, got)| want.to_bits() == *got)
            );
            let h: Vec<f64> = h.iter().map(|value| f64::from(*value)).collect();
            for (slot, word) in words[..TOP_K].iter().enumerate() {
                let expert = *word as usize;
                let place = block.sorted.places[row * TOP_K + slot] as usize;
                for (bytes, sorted) in [
                    (&layer.gate_bytes, &block.gate),
                    (&layer.up_bytes, &block.up),
                ] {
                    let got = &sorted[place * WIDTH..(place + 1) * WIDTH];
                    let rows: Vec<usize> = (0..WIDTH).step_by(WIDTH / AGREEMENT_SAMPLES).collect();
                    let want = reference.sampled(bytes, false, expert * WIDTH, &rows, &h);
                    gate_error = gate_error.max(relative_error(&want, &rows, got));
                }
                // the down product's own input, as the card's gate and up outputs make it
                let activated: Vec<f64> = block.gate[place * WIDTH..(place + 1) * WIDTH]
                    .iter()
                    .zip(&block.up[place * WIDTH..(place + 1) * WIDTH])
                    .map(|(g, u)| {
                        let (g, u) = (f64::from(*g), f64::from(*u));
                        g / (1.0 + (-g).exp()) * u
                    })
                    .collect();
                let rows: Vec<usize> = (0..HIDDEN).step_by(HIDDEN / AGREEMENT_SAMPLES).collect();
                let want = reference.sampled(
                    &layer.down_bytes,
                    layer.down_q6,
                    expert * HIDDEN,
                    &rows,
                    &activated,
                );
                let got = &block.experts[place * HIDDEN..(place + 1) * HIDDEN];
                down_error = down_error.max(relative_error(&want, &rows, got));
            }
        }
        println!(
            "routed-experts agreement layer={layer_index} pairs={} gate_up_relative={gate_error:.3e} down_relative={down_error:.3e}",
            seeds.len() * TOP_K
        );
        assert!(gate_error <= 1e-2 && down_error <= 1e-2);
    }
}

/// **The interleaved resident planes answer the row-major planes' bits** (slice S7: the routed
/// engine's arena holds every expert plane in ADR-0016's 32-row groups, and S6 ran the file's
/// row-major planes only): a pass of 37 rows through the chained block on layers 0 (`Q6_K` down)
/// and 2 (`Q4_K` down), once over the file's planes at group shift 0 and once over the same planes
/// transcoded a plane at a time and read at group shift 5 — the routes, the sort, every sorted
/// row's gate, up and down outputs and every output row equal, bit for bit.
///
/// **Mutation caught:** an expert product that ignores its group shift (the interleaved planes then
/// read as row-major), a transcode that moves a plane's rows into another expert's plane, or a
/// plane stride other than one plane's bytes.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_interleaved_expert_planes_answer_the_row_major_planes_bits() {
    let Some(model) = open_model() else {
        return;
    };
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = 37;
    let seeds: Vec<u64> = (0..rows as u64).map(|row| 0x7100 + row).collect();
    let hidden = hidden_rows(&seeds);
    let residual: Vec<f32> = (0..rows * HIDDEN)
        .map(|index| pseudo_random(0x7300, index))
        .collect();
    for layer_index in [0_usize, 2] {
        let row_major = Layer::load(&runner, &model, layer_index);
        let interleaved = row_major.interleaved(&runner);
        let plain = block_on_card(&mut runner, &row_major, &hidden, &residual);
        let resident = block_on_card(&mut runner, &interleaved, &hidden, &residual);
        assert_eq!(plain.routes, resident.routes);
        assert_eq!(plain.sorted, resident.sorted);
        let differing = [
            differing_bits(&plain.gate, &resident.gate),
            differing_bits(&plain.up, &resident.up),
            differing_bits(&plain.experts, &resident.experts),
            differing_bits(&plain.output, &resident.output),
        ];
        println!(
            "routed-experts interleaved layer={layer_index} down_q6={} differing(gate,up,down,output)={differing:?}",
            row_major.down_q6
        );
        assert_eq!(differing, [0; 4], "layer {layer_index}");
    }
}

/// Outputs a stage's agreement samples of each product.
const AGREEMENT_SAMPLES: usize = 32;

/// The largest difference between the sampled `want` and the card's outputs at those rows, over
/// the largest sampled magnitude.
fn relative_error(want: &[f64], rows: &[usize], got: &[f32]) -> f64 {
    let peak = want
        .iter()
        .fold(0.0_f64, |peak, value| peak.max(value.abs()));
    let worst = want.iter().zip(rows).fold(0.0_f64, |worst, (want, row)| {
        worst.max((want - f64::from(got[*row])).abs())
    });
    worst / peak.max(f64::MIN_POSITIVE)
}

/// Binary64 over planes decoded through the `tenta-quant` registry.
struct Reference {
    registry: NumericRegistry,
    q4: RegisteredSemanticRef,
    q6: RegisteredSemanticRef,
}

impl Reference {
    fn new() -> Self {
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&standard_alias(&registry, name).expect("the alias"))
                    .expect("the body"),
            )
            .expect("the reference")
        };
        let (q4, q6) = (reference("gguf-q4-k"), reference("gguf-q6-k"));
        Self { registry, q4, q6 }
    }

    /// The rows `first..first + count` of a plane of `columns`, decoded.
    fn rows(&self, bytes: &[u8], q6: bool, first: usize, count: usize, columns: usize) -> Vec<f32> {
        let block_bytes = if q6 { 210 } else { 144 };
        let row_bytes = columns / K_QUANT_ELEMENTS * block_bytes;
        let source = &bytes[first * row_bytes..(first + count) * row_bytes];
        let blocks = source.len() / block_bytes;
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: blocks as u64,
            input_bytes: source.len() as u64,
            output_elements: (blocks * K_QUANT_ELEMENTS) as u64,
        });
        let storage = if q6 { &self.q6 } else { &self.q4 };
        let mut values = Vec::with_capacity(blocks * K_QUANT_ELEMENTS);
        for block in source.chunks_exact(block_bytes) {
            let mut bits = [0_u32; K_QUANT_ELEMENTS];
            decode_block(
                &self.registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut bits,
                &mut budget,
            )
            .expect("a block");
            values.extend(bits.map(f32::from_bits));
        }
        values
    }

    /// Rows `rows` of the plane whose first row is `first` (each `input.len()` wide), each the
    /// binary64 dot product of its decoded weights with `input`.
    fn sampled(
        &self,
        bytes: &[u8],
        q6: bool,
        first: usize,
        rows: &[usize],
        input: &[f64],
    ) -> Vec<f64> {
        rows.iter()
            .map(|row| {
                self.rows(bytes, q6, first + row, 1, input.len())
                    .iter()
                    .zip(input)
                    .map(|(w, x)| f64::from(*w) * x)
                    .sum::<f64>()
            })
            .collect()
    }
}
