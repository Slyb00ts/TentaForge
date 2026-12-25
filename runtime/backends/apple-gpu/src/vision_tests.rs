// =============================================================================
// File: vision_tests.rs
// Description: The Metal vision tower against the CPU reference tower and libmtmd's retained rows (ADR-0065, TF-P02-104): the same patches through `VisionEngine::encode`, rows compared by cosine and relative L2, and the tower's time per window.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu vision -- --ignored --nocapture
// =============================================================================

//! **Ignored, and loud when an input is missing.** the BF16 mmproj is
//! `bench/mmproj-Qwen3.8-27B-BF16.gguf` of the test models' directory; the patches and libmtmd's rows are the
//! retained ones in `evidence/TF-P02-104/qwen-vl-reference`.

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::vision::VisionEngine;
use crate::whisper::EncoderKernels;
use tenta_vision_tower::VisionTower;

fn mmproj() -> std::path::PathBuf {
    std::path::PathBuf::from(tenta_test_models::path(
        "bench/mmproj-Qwen3.8-27B-BF16.gguf",
    ))
}

fn reference_file(name: &str) -> Vec<f32> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/qwen-vl-reference")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn half_rows(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| tenta_quant::fp16_to_f32(u16::from_le_bytes(*b)))
        .collect()
}

/// (worst row cosine, worst row relative L2) over rows of `width`.
fn compare(a: &[f32], b: &[f32], width: usize) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut cosine, mut l2) = (1.0_f64, 0.0_f64);
    for (x, y) in a.chunks(width).zip(b.chunks(width)) {
        let (mut dot, mut nx, mut ny, mut diff) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (p, q) in x.iter().zip(y) {
            let (p, q) = (f64::from(*p), f64::from(*q));
            dot += p * q;
            nx += p * p;
            ny += q * q;
            diff += (p - q) * (p - q);
        }
        cosine = cosine.min(dot / (nx.sqrt() * ny.sqrt()));
        l2 = l2.max((diff / ny).sqrt());
    }
    (cosine, l2)
}

#[test]
#[ignore = "reads the BF16 mmproj and the retained libmtmd dumps"]
fn the_metal_tower_matches_the_reference_and_libmtmd() {
    let tower = VisionTower::load(mmproj()).expect("the mmproj loads");
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let started = std::time::Instant::now();
    let mut engine = VisionEngine::new(&device, tower.parts()).expect("the engine builds");
    eprintln!("engine built in {:?}", started.elapsed());
    let width = tower.shape().output_width;
    for (grid_w, grid_h, patches, libmtmd) in [
        (8, 6, "patches-128x96.f32", "emb-128x96.f32"),
        (10, 6, "patches-150x110.f32", "emb-150x110-tip.f32"),
    ] {
        let patches = reference_file(patches);
        let libmtmd = reference_file(libmtmd);
        let want = tower
            .forward(grid_w, grid_h, &patches)
            .expect("the reference runs");
        let seconds = engine
            .encode(&device, (grid_w, grid_h), &patches, 0..engine.parts())
            .expect("the Metal tower runs");
        let got = half_rows(&engine.rows()[..2 * want.len()]);
        let (cosine, l2) = compare(&got, &want, width);
        let (cosine_mtmd, l2_mtmd) = compare(&got, &libmtmd, width);
        eprintln!(
            "{grid_w}x{grid_h}: {} rows, device {:.2} ms; vs reference cosine {cosine:.7} l2 {l2:.2e}; \
             vs libmtmd cosine {cosine_mtmd:.7} l2 {l2_mtmd:.2e}",
            want.len() / width,
            seconds * 1e3
        );
        assert!(cosine > 0.9999, "the rows follow the reference tower");
        assert!(cosine_mtmd > 0.9999, "the rows follow libmtmd");
    }
}

/// Deterministic patches in [-1, 1] (xorshift64*), for windows no retained dump covers.
fn synthetic_patches(count: usize, values: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    (0..count * values)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let word = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
            (word as f32 / (1_u64 << 23) as f32) - 1.0
        })
        .collect()
}

#[test]
#[ignore = "reads the BF16 mmproj; a timing, and the larger windows against the reference"]
fn the_metal_tower_on_larger_windows() {
    let tower = VisionTower::load(mmproj()).expect("the mmproj loads");
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let mut engine = VisionEngine::new(&device, tower.parts()).expect("the engine builds");
    let width = tower.shape().output_width;
    let values = tower.shape().patch_values();
    for (grid_w, grid_h, check) in [
        (24, 20, true),
        (28, 28, false),
        (32, 32, true),
        (146, 10, true),
        (10, 146, true),
        (64, 48, false),
        (64, 64, false),
        (128, 128, false),
    ] {
        let patches = synthetic_patches(grid_w * grid_h, values);
        // One warm run, then the median of five.
        engine
            .encode(&device, (grid_w, grid_h), &patches, 0..engine.parts())
            .expect("the Metal tower runs");
        let mut spans = Vec::new();
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let seconds = engine
                .encode(&device, (grid_w, grid_h), &patches, 0..engine.parts())
                .expect("the Metal tower runs");
            spans.push((started.elapsed().as_secs_f64() * 1e3, seconds * 1e3));
        }
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (wall, device_ms) = spans[spans.len() / 2];
        let mut line = format!(
            "{grid_w}x{grid_h} ({} rows): wall {wall:.1} ms, device {device_ms:.1} ms",
            grid_w * grid_h / 4
        );
        if check {
            let want = tower
                .forward(grid_w, grid_h, &patches)
                .expect("the reference runs");
            let got = half_rows(&engine.rows()[..2 * want.len()]);
            let (cosine, l2) = compare(&got, &want, width);
            line.push_str(&format!("; vs reference cosine {cosine:.7} l2 {l2:.2e}"));
            assert!(cosine > 0.9999);
        }
        eprintln!("{line}");
    }
}

/// **The plain vision kernels answer right on this device** (the simdgroup-matrix kernels a device without
/// the hand layout runs, forced here, and the scalar reference): the open-time known-answer tests pass,
/// the device really opened, no model file read.
#[test]
#[ignore = "opens the Metal device"]
fn the_plain_vision_kernels_pass_their_known_answers_on_this_device() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    for kernels in [EncoderKernels::Simdgroup, EncoderKernels::Scalar] {
        let pipelines = crate::vision::Pipelines::compile_with(&device, kernels)
            .expect("the plain kernels answer right");
        assert_eq!(pipelines.kernels(), kernels);
    }
}

/// **The simdgroup-matrix tower attention gives a query row the same bits at every query count**:
/// rows 0..M of an M = 1, 7, 33 and 1500 query call over 1500 keys (two heads of the 96 slot, half
/// rows read at a fused row stride) equal those rows of the 2048-query call bit for bit. **Against
/// the scalar reference** (`vt_plain_attention`: exact f32 probabilities, the same half output)
/// every element differs by at most 2^-10: rounding, not meaning.
#[test]
#[ignore = "opens the Metal device"]
fn the_simdgroup_tower_attention_gives_a_row_one_order_at_every_query_count() {
    use crate::whisper_tests::{ORDER_COUNTS, ORDER_FULL, buffer_of, dispatch, half_noise, halves};
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let library = device
        .compile(&format!(
            "{}\n{}",
            crate::whisper::WHISPER_SOURCE,
            crate::vision::VISION_SOURCE
        ))
        .expect("the tower source compiles");
    let fast = device
        .pipeline(&library, "vt_sg_attention")
        .expect("a pipeline");
    let scalar = device
        .pipeline(&library, "vt_plain_attention")
        .expect("a pipeline");
    let (heads, keys) = (2_usize, 1500_usize);
    let width = heads * 96;
    let stride = 3 * width;
    let q = half_noise(ORDER_FULL * stride, 8);
    let k = half_noise(keys * stride, 9);
    let v = half_noise(keys * stride, 10);
    let (q_buffer, k_buffer, v_buffer) = (
        buffer_of(&device, &halves(&q)),
        buffer_of(&device, &halves(&k)),
        buffer_of(&device, &halves(&v)),
    );
    let words = |queries: usize| {
        [
            queries as u32,
            keys as u32,
            heads as u32,
            stride as u32,
            0.5_f32.to_bits(),
        ]
    };
    let run = |pipeline: &crate::device::MetalPipeline, kernels: EncoderKernels, queries: usize| {
        let mut out = device.allocate(queries * width * 2).expect("a buffer");
        dispatch(
            &device,
            pipeline,
            &[&q_buffer, &k_buffer, &v_buffer],
            &mut out,
            &words(queries),
            kernels.attention_grid(heads, queries),
        );
        out.as_bytes().to_vec()
    };
    let full = run(&fast, EncoderKernels::Simdgroup, ORDER_FULL);
    for queries in ORDER_COUNTS {
        assert!(
            run(&fast, EncoderKernels::Simdgroup, queries) == full[..queries * width * 2],
            "a {queries}-query call moves a row's bits"
        );
    }
    let reference = half_rows(&run(&scalar, EncoderKernels::Scalar, ORDER_FULL));
    let got = half_rows(&full);
    let worst = got
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("simdgroup tower attention vs scalar: worst difference {worst:e}");
    assert!(worst <= f32::powi(2.0, -10), "worst difference {worst}");
}

/// **What a load of the tower holds is what its price names**: the engine's own arena, laid out here from a small tower's
/// parts, and a window whose every buffer holds what is written into it.
///
/// **Mutation.** Leave the alignment of a matrix out of the price: short.
#[test]
fn a_tower_is_priced_at_what_its_load_lays_out() {
    use tenta_vision_tower::{BlockWeights, StoredMatrix, TowerParts, TowerShape};
    let shape = TowerShape {
        hidden: 128,
        heads: 4,
        ffn: 300,
        blocks: 2,
        patch: 16,
        position_side: 4,
        output_width: 130,
        layer_norm_eps: 1e-6,
        rope_theta: 10_000.0,
    };
    let (h, f, m) = (shape.hidden, shape.ffn, shape.merged_width());
    let matrix = |outputs: usize, inputs: usize| {
        StoredMatrix::from_bf16(inputs, outputs, vec![0x3f80; outputs * inputs]).expect("a matrix")
    };
    let block = || BlockWeights {
        ln1_weight: vec![1.0; h],
        ln1_bias: vec![1.0; h],
        qkv: matrix(3 * h, h),
        qkv_bias: vec![1.0; 3 * h],
        out: matrix(h, h),
        out_bias: vec![1.0; h],
        ln2_weight: vec![1.0; h],
        ln2_bias: vec![1.0; h],
        up: matrix(f, h),
        up_bias: vec![1.0; f],
        down: matrix(h, f),
        down_bias: vec![1.0; h],
    };
    let taps = h * shape.patch_values();
    let parts = TowerParts {
        shape,
        patch_weight0: vec![0.5; taps],
        patch_weight1: vec![0.5; taps],
        patch_bias: vec![1.0; h],
        position_table: vec![0.0; 16 * h],
        blocks: vec![block(), block()],
        post_ln_weight: vec![1.0; h],
        post_ln_bias: vec![1.0; h],
        merger_up: matrix(m, m),
        merger_up_bias: vec![1.0; m],
        merger_down: matrix(130, m),
        merger_down_bias: vec![1.0; 130],
    };
    let (arena, constants_base, _) =
        crate::vision::laid_out(&parts).expect("the parts are laid out");
    assert_eq!(
        crate::vision::staged_bytes(&parts.shape),
        (arena.len(), constants_base)
    );
}
