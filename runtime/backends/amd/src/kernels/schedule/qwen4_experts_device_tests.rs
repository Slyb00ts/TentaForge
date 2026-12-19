// =============================================================================
// File: qwen4_experts_device_tests.rs
// Description: Card test of the routed experts' one-row products (the decode fusion series): Qwen4's routed block at
//              one row, its experts through Q4GemmF16ExpertsGluT1 and Q4GemmF16ExpertsT1 over the row's flat half,
//              against the same block through the gather, the sixteen-token tile products and SiluHalf, bit for bit.
// Example: cargo test -p tenta-backend-amd --release --lib qwen4_experts -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The one-row products are the tile products' column zero.** Both run the same weights and matrix steps; the
//! fused gate and up read the row's flat half where the tile read the gathered tile, and compute `SiluHalf`'s
//! operations in its order on the sums it would have read back, so every expert's row and the combined row must be the
//! gather road's bits. The planes are random `Q4_K` blocks over all 256 experts (finite scales), the router random, so
//! the eight experts land anywhere in the table.

use super::routed::{
    RoutedAddresses, RoutedBuffers, SharedRouter, routed_block, routed_block_roads,
};
use super::*;
use crate::memory::MemoryBuffer;
use tenta_core_types::MoeShape;
use tenta_schedule::mixed::RoutedLayer;

const HIDDEN: usize = 2_048;
const WIDTH: usize = 512;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;

fn mix(seed: u64, index: usize) -> u64 {
    let mut z = seed
        .wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x6a09_e667_f3bc_c909);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A value in `[-1, 1)` from the seed and the index alone.
fn unit(seed: u64, index: usize) -> f32 {
    ((mix(seed, index) >> 40) as f32 / 8_388_608.0) - 1.0
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("allocated");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// **Random `Q4_K` blocks with finite scales**: every 144-byte block's `d` and `dmin` small halves of either sign.
fn q4k_blocks(seed: u64, bytes: usize) -> Vec<u8> {
    let mut out: Vec<u8> = (0..bytes.div_ceil(8))
        .flat_map(|index| mix(seed, index).to_le_bytes())
        .take(bytes)
        .collect();
    for (block, chunk) in out.as_chunks_mut::<144>().0.iter_mut().enumerate() {
        let d = half_bits(unit(seed ^ 0xd, block) * 0.000_5);
        let m = half_bits(unit(seed ^ 0x3, block) * 0.000_2);
        chunk[0..2].copy_from_slice(&d.to_le_bytes());
        chunk[2..4].copy_from_slice(&m.to_le_bytes());
    }
    out
}

/// A finite half's bits near `value` (truncated; zero below `2^-14`): the planes' scales need only be finite.
fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    sign | ((exponent.min(30) as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

fn expert_plane(rows: usize, columns: usize) -> Plane {
    let mut plane = Plane::row_major(0, rows, columns, Kind::Q4, 144);
    plane.group_shift = 5;
    plane
}

/// **Qwen4's routed block at one row answers the gather road's bits with the one-row products.**
///
/// Three rows of input (one block each, each its own seeds, one with entries of `2^6` and `-0`): the combined row and
/// every chosen expert's down row, word for word, and the one-row plan carries neither the gather, `SiluHalf` nor
/// `MoeCombine` (the down product's last wave a row group combines it; one counter buffer serves every case, so a
/// counter left anywhere but zero fails the next).
///
/// **Mutation caught:** the gate and up sums swapped in the activation (every word of every case differs). Multiplying
/// `silu`'s reciprocal before the up sum moves single `f32` roundings that the half conversion then hides, and this
/// test does not see it: that order is held by the source, beside `SiluHalf`'s.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_one_row_experts_answer_the_gather_roads_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let gate = expert_plane(WIDTH, HIDDEN);
    let up = expert_plane(WIDTH, HIDDEN);
    let down = expert_plane(HIDDEN, WIDTH);
    let plane_bytes = RoutedLayer::plane_bytes_of(&gate);
    let down_bytes = RoutedLayer::plane_bytes_of(&down);
    let tensors = [
        upload(&runner, &q4k_blocks(0x91, plane_bytes * EXPERTS)),
        upload(&runner, &q4k_blocks(0x92, plane_bytes * EXPERTS)),
        upload(&runner, &q4k_blocks(0x93, down_bytes * EXPERTS)),
    ];
    let layer = RoutedLayer {
        router: 0,
        router_bf16: false,
        experts: EXPERTS,
        top_k: TOP_K,
        width: WIDTH,
        normalise: true,
        scale: 1.0,
        gate_plane_bytes: plane_bytes,
        up_plane_bytes: plane_bytes,
        down_plane_bytes: down_bytes,
    };
    let moe = MoeShape {
        expert_count: EXPERTS,
        top_k: TOP_K,
        expert_width: WIDTH,
        shared_experts: 1,
        shared_width: WIDTH,
        moe_layers: 40,
        shared_gate: true,
    };
    let mut shape = stream_layer::tests::qwen4_35b();
    shape.moe = Some(moe);
    let router: Vec<f32> = (0..(EXPERTS + 1) * HIDDEN)
        .map(|index| unit(0x4e1, index) / 16.0)
        .collect();
    let router = upload(&runner, &floats(&router));
    let buffers = [
        RoutedBuffers::allocate(&runner, &moe, HIDDEN, 1).expect("buffers"),
        RoutedBuffers::allocate(&runner, &moe, HIDDEN, 1).expect("buffers"),
    ];
    let residual: Vec<f32> = (0..HIDDEN).map(|index| unit(0x5e, index)).collect();
    let residual = upload(&runner, &floats(&residual));
    let mut differing = Vec::new();
    for case in 0..3_u64 {
        let mut row: Vec<f32> = (0..HIDDEN).map(|index| unit(0x700 + case, index)).collect();
        if case == 2 {
            row[5] = 64.0;
            row[77] = -0.0;
            row[1_000] = -64.0;
        }
        let normed = upload(&runner, &floats(&row));
        let flat_half = upload(&runner, &vec![0xa5; HIDDEN * 2]);
        let outputs = [
            upload(&runner, &vec![0x5a; HIDDEN * 4]),
            upload(&runner, &vec![0x5a; HIDDEN * 4]),
        ];
        let logits = [upload(&runner, &[0xa5; 4]), upload(&runner, &[0xa5; 4])];
        let partials = [
            upload(&runner, &vec![0xa5; routed::ROUTE_E256_PARTIAL_BYTES]),
            upload(&runner, &vec![0xa5; routed::ROUTE_E256_PARTIAL_BYTES]),
        ];
        let mut experts_rows = Vec::new();
        for (road, fused) in [false, true].into_iter().enumerate() {
            let at = RoutedAddresses {
                normed: normed.va(),
                hidden: outputs[road].va(),
                residual: Some(residual.va()),
                flat_half: fused.then(|| flat_half.va()),
                pair_tiles: false,
                shared_logit: Some(SharedRouter {
                    logit: logits[road].va(),
                    partials: partials[road].va(),
                }),
                router: router.va(),
                planes: [tensors[0].va(), tensors[1].va(), tensors[2].va()],
            };
            let mut plan = vec![half(flat_half.va(), normed.va(), HIDDEN, 1)];
            plan.extend(routed_block(
                &shape,
                &layer,
                [&gate, &up, &down],
                buffers[road].addresses(),
                at,
                1,
            ));
            let programs: Vec<Program> = plan.iter().map(|dispatch| dispatch.program).collect();
            assert_eq!(
                programs.contains(&Program::Q4GemmF16ExpertsGluT1),
                fused,
                "{programs:?}"
            );
            assert_eq!(
                programs.contains(&Program::MoeGatherHalf)
                    || programs.contains(&Program::SiluHalf)
                    || programs.contains(&Program::MoeCombine),
                !fused,
                "{programs:?}"
            );
            runner.submit(&plan).expect("the block runs");
            let places = buffers[road].places_read(TOP_K).expect("places");
            let mut rows = Vec::new();
            for place in places {
                rows.push(
                    buffers[road]
                        .experts_read(place as usize, HIDDEN)
                        .expect("an expert's row"),
                );
            }
            experts_rows.push((rows, outputs[road].read_f32(0, HIDDEN).expect("read")));
        }
        let (want_rows, want) = &experts_rows[0];
        let (got_rows, got) = &experts_rows[1];
        for (slot, (want, got)) in want_rows.iter().zip(got_rows).enumerate() {
            let count = want
                .iter()
                .zip(got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if count > 0 {
                differing.push(format!(
                    "case {case} slot {slot}: {count} of {HIDDEN} words"
                ));
            }
        }
        let count = want
            .iter()
            .zip(got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if count > 0 {
            differing.push(format!("case {case} combined: {count} of {HIDDEN} words"));
        }
        let finite = got.iter().filter(|value| value.is_finite()).count();
        println!(
            "qwen4 one-row experts case={case} finite={finite} first={:e}",
            got[0]
        );
    }
    println!("qwen4 one-row experts differing={}", differing.len());
    assert!(differing.is_empty(), "{differing:#?}");
}

/// **A gathered tile's gate and up fused with their activation answer the three launches' bits**, a prompt's or a
/// decode step's (`Q4GemmF16ExpertsGlu` against the gate product, the up product and `SiluHalf`, 2026-12-19): the same
/// gathered tiles through both roads of [`routed_block_roads`], every row's combined output and every expert row of the
/// last sub-pass compared word for word. The counts are a lone row (eight experts of one row each, every other expert's
/// tiles empty), the widths a decode step pads to (2, as the pair gathers, 9, 16 and 128), rows that leave a tile
/// part-filled, and several sub-passes of the buffers' rows. The rows hold a zero row, signed zeros and large values,
/// so a `SiLU` near its saturation is walked too.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_tiles_fused_glu_answers_the_three_launches_bits() {
    const CAPACITY: usize = 512;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let gate = expert_plane(WIDTH, HIDDEN);
    let up = expert_plane(WIDTH, HIDDEN);
    let down = expert_plane(HIDDEN, WIDTH);
    let plane_bytes = RoutedLayer::plane_bytes_of(&gate);
    let down_bytes = RoutedLayer::plane_bytes_of(&down);
    let tensors = [
        upload(&runner, &q4k_blocks(0xa1, plane_bytes * EXPERTS)),
        upload(&runner, &q4k_blocks(0xa2, plane_bytes * EXPERTS)),
        upload(&runner, &q4k_blocks(0xa3, down_bytes * EXPERTS)),
    ];
    let layer = RoutedLayer {
        router: 0,
        router_bf16: false,
        experts: EXPERTS,
        top_k: TOP_K,
        width: WIDTH,
        normalise: true,
        scale: 1.0,
        gate_plane_bytes: plane_bytes,
        up_plane_bytes: plane_bytes,
        down_plane_bytes: down_bytes,
    };
    let moe = MoeShape {
        expert_count: EXPERTS,
        top_k: TOP_K,
        expert_width: WIDTH,
        shared_experts: 1,
        shared_width: WIDTH,
        moe_layers: 40,
        shared_gate: true,
    };
    let mut shape = stream_layer::tests::qwen4_35b();
    shape.moe = Some(moe);
    let router: Vec<f32> = (0..(EXPERTS + 1) * HIDDEN)
        .map(|index| unit(0x4e2, index) / 16.0)
        .collect();
    let router = upload(&runner, &floats(&router));
    let buffers = [
        RoutedBuffers::allocate(&runner, &moe, HIDDEN, CAPACITY).expect("buffers"),
        RoutedBuffers::allocate(&runner, &moe, HIDDEN, CAPACITY).expect("buffers"),
    ];
    let mut differing = Vec::new();
    // a lone row (eight experts of one row, the rest of none), a decode step's widths (2 on the pair, 9, 16, 128) and a
    // prompt's
    for count in [1_usize, 2, 9, 16, 37, 128, 300, 1_100] {
        let mut rows: Vec<f32> = (0..count * HIDDEN)
            .map(|index| unit(0x800 + count as u64, index) * 4.0)
            .collect();
        rows[..HIDDEN].fill(0.0);
        if count > 1 {
            rows[HIDDEN + 5] = 64.0;
            rows[HIDDEN + 77] = -0.0;
            rows[HIDDEN + 1_000] = -64.0;
        }
        let normed = upload(&runner, &floats(&rows));
        let residual: Vec<f32> = (0..count * HIDDEN).map(|index| unit(0x5f, index)).collect();
        let residual = upload(&runner, &floats(&residual));
        let mut answers = Vec::new();
        for (road, fuse) in [false, true].into_iter().enumerate() {
            let output = upload(&runner, &vec![0x5a; count * HIDDEN * 4]);
            let logits = upload(&runner, &vec![0xa5; count * 4]);
            let partials = upload(
                &runner,
                &vec![0xa5; count * routed::ROUTE_E256_PARTIAL_BYTES],
            );
            let at = RoutedAddresses {
                normed: normed.va(),
                hidden: output.va(),
                residual: Some(residual.va()),
                flat_half: None,
                pair_tiles: false,
                shared_logit: Some(SharedRouter {
                    logit: logits.va(),
                    partials: partials.va(),
                }),
                router: router.va(),
                planes: [tensors[0].va(), tensors[1].va(), tensors[2].va()],
            };
            let plan = routed_block_roads(
                &shape,
                &layer,
                [&gate, &up, &down],
                buffers[road].addresses(),
                at,
                count,
                fuse,
            );
            let programs: Vec<Program> = plan.iter().map(|dispatch| dispatch.program).collect();
            // no flat half named, so every count gathers its tiles, a lone row's too
            assert_eq!(
                programs.contains(&Program::Q4GemmF16ExpertsGlu),
                fuse,
                "{count}: {programs:?}"
            );
            assert_eq!(
                programs.contains(&Program::SiluHalf),
                !fuse,
                "{count}: {programs:?}"
            );
            runner.submit(&plan).expect("the block runs");
            let last = (count - 1) / CAPACITY * CAPACITY;
            let places = buffers[road]
                .places_read((count - last) * TOP_K)
                .expect("places");
            let mut expert_rows = Vec::new();
            for place in places {
                expert_rows.push(
                    buffers[road]
                        .experts_read(place as usize, HIDDEN)
                        .expect("an expert's row"),
                );
            }
            answers.push((
                expert_rows,
                output.read_f32(0, count * HIDDEN).expect("read"),
            ));
        }
        let (want_rows, want) = &answers[0];
        let (got_rows, got) = &answers[1];
        for (slot, (want, got)) in want_rows.iter().zip(got_rows).enumerate() {
            let words = want
                .iter()
                .zip(got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if words > 0 {
                differing.push(format!(
                    "{count} rows slot {slot}: {words} of {HIDDEN} words"
                ));
            }
        }
        let words = want
            .iter()
            .zip(got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let finite = got.iter().filter(|value| value.is_finite()).count();
        if words > 0 {
            differing.push(format!(
                "{count} rows combined: {words} of {} words",
                count * HIDDEN
            ));
        }
        println!(
            "qwen4 tile glu rows={count} finite={finite} of {}",
            count * HIDDEN
        );
    }
    println!("qwen4 tile glu differing={}", differing.len());
    assert!(differing.is_empty(), "{differing:#?}");
}
