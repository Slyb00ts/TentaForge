// =============================================================================
// File: vision_tower_device_tests.rs
// Description: The vision tower engine on the card (ADR-0065 S2) against the CPU oracle `tenta-vision-tower` and libmtmd's rows: the real Qwen 3.8 mmproj (BF16) loaded through the oracle's GGUF reading, converted to half and padded, one 8 x 6 window and one 32 x 32 window compared row by row, and the time of a window at 8 x 6, 32 x 32, 64 x 64 and 128 x 128 patches. Every test opens /dev/kfd and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --lib vision_tower_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Inputs.** `TENTA_MMPROJ_BF16` (default `<test models>/mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf`),
//! `TENTA_VISION_PATCHES` and `TENTA_VISION_ROWS` (default the evidence's `qwen-vl-reference`
//! `patches-128x96.f32` and `emb-128x96.f32`, libmtmd's rows for the 8 x 6 grid).

use std::path::PathBuf;
use std::time::Instant;

use super::vision_tower::{
    AmdVisionShape, AmdVisionTowerEngine, HalfConversion, HalfMatrix, VisionBlockSource,
    VisionTowerRefusal, VisionTowerSource,
};
use crate::submit::NativeContext;
use tenta_vision_tower::{StoredMatrix, TowerParts, VisionTower};

fn path(variable: &str, default: &str) -> PathBuf {
    std::env::var_os(variable).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

fn evidence(file: &str) -> String {
    format!(
        "{}/../../../evidence/TF-P02-104/qwen-vl-reference/{file}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn floats(file: &PathBuf) -> Vec<f32> {
    std::fs::read(file)
        .unwrap_or_else(|error| panic!("{}: {error}", file.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn half_matrix(
    name: &str,
    matrix: &StoredMatrix,
    conversion: &mut HalfConversion,
) -> Result<HalfMatrix, VisionTowerRefusal> {
    HalfMatrix::convert(
        name,
        matrix.outputs(),
        matrix.inputs(),
        conversion,
        |o, row| matrix.row_into(o, row),
    )
}

/// **The engine's source from the oracle's parts**: the same file's weights, each matrix converted
/// to half under the engine's rule (exact, or a subnormal rounding counted, else refused by name).
fn source_of(parts: &TowerParts) -> Result<VisionTowerSource, VisionTowerRefusal> {
    let s = &parts.shape;
    let shape = AmdVisionShape {
        hidden: s.hidden,
        heads: s.heads,
        ffn: s.ffn,
        blocks: s.blocks,
        patch_values: s.patch_values(),
        position_side: s.position_side,
        output_width: s.output_width,
        layer_norm_eps: s.layer_norm_eps,
        rope_theta: s.rope_theta,
    };
    let mut conversion = HalfConversion::default();
    let mut blocks = Vec::with_capacity(parts.blocks.len());
    for (i, block) in parts.blocks.iter().enumerate() {
        let name = |suffix: &str| format!("v.blk.{i}.{suffix}");
        blocks.push(VisionBlockSource {
            ln1_weight: block.ln1_weight.clone(),
            ln1_bias: block.ln1_bias.clone(),
            qkv: half_matrix(&name("attn_qkv.weight"), &block.qkv, &mut conversion)?,
            qkv_bias: block.qkv_bias.clone(),
            out: half_matrix(&name("attn_out.weight"), &block.out, &mut conversion)?,
            out_bias: block.out_bias.clone(),
            ln2_weight: block.ln2_weight.clone(),
            ln2_bias: block.ln2_bias.clone(),
            up: half_matrix(&name("ffn_up.weight"), &block.up, &mut conversion)?,
            up_bias: block.up_bias.clone(),
            down: half_matrix(&name("ffn_down.weight"), &block.down, &mut conversion)?,
            down_bias: block.down_bias.clone(),
        });
    }
    Ok(VisionTowerSource {
        shape,
        patch_taps: [parts.patch_weight0.clone(), parts.patch_weight1.clone()],
        patch_bias: parts.patch_bias.clone(),
        position_table: parts.position_table.clone(),
        blocks,
        post_ln_weight: parts.post_ln_weight.clone(),
        post_ln_bias: parts.post_ln_bias.clone(),
        merger_up: half_matrix("mm.0.weight", &parts.merger_up, &mut conversion)?,
        merger_up_bias: parts.merger_up_bias.clone(),
        merger_down: half_matrix("mm.2.weight", &parts.merger_down, &mut conversion)?,
        merger_down_bias: parts.merger_down_bias.clone(),
        conversion,
    })
}

/// The oracle and the engine built from the same file on the primary card.
fn load(max_patches: usize) -> (VisionTower, AmdVisionTowerEngine) {
    let file = path(
        "TENTA_MMPROJ_BF16",
        tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
    );
    let began = Instant::now();
    let tower = VisionTower::load(&file).expect("the oracle loads the mmproj");
    let read = began.elapsed();
    let began = Instant::now();
    let source = source_of(tower.parts()).expect("every matrix converts to half");
    let converted = began.elapsed();
    let context = NativeContext::open_primary().expect("the card");
    let began = Instant::now();
    let engine =
        AmdVisionTowerEngine::new(&context, &source, max_patches).expect("the engine builds");
    let built = began.elapsed();
    let c = engine.conversion();
    let b = engine.bytes();
    println!(
        "vision-s2 load file={} read={:.0} ms convert={:.0} ms build={:.0} ms",
        file.display(),
        read.as_secs_f64() * 1e3,
        converted.as_secs_f64() * 1e3,
        built.as_secs_f64() * 1e3
    );
    println!(
        "vision-s2 half values={} subnormal-rounded={} flushed-to-zero={} summed-taps-rounded={}",
        c.values, c.subnormal_rounded, c.flushed_to_zero, c.summed_rounded
    );
    println!(
        "vision-s2 bytes max-patches={} weights={:.1} MiB working={:.1} MiB host={:.1} MiB",
        engine.max_patches(),
        b.weights as f64 / 1048576.0,
        b.working as f64 / 1048576.0,
        b.host as f64 / 1048576.0
    );
    (tower, engine)
}

/// Per row: cosine and relative L2 error of `got` against `want`.
fn compare(got: &[f32], want: &[f32], width: usize) -> Vec<(f64, f64)> {
    got.chunks_exact(width)
        .zip(want.chunks_exact(width))
        .map(|(g, w)| {
            let (mut dot, mut gg, mut ww, mut dd) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (a, b) in g.iter().zip(w) {
                let (a, b) = (f64::from(*a), f64::from(*b));
                dot += a * b;
                gg += a * a;
                ww += b * b;
                dd += (a - b) * (a - b);
            }
            (dot / (gg.sqrt() * ww.sqrt()), (dd / ww).sqrt())
        })
        .collect()
}

fn report(label: &str, rows: &[(f64, f64)]) -> (f64, f64) {
    let mut worst = (1.0_f64, 0.0_f64);
    for (row, (cosine, relative)) in rows.iter().enumerate() {
        if rows.len() <= 16 {
            println!("vision-s2 {label} row={row:>3} cosine={cosine:.6} rel-l2={relative:.3e}");
        }
        worst = (worst.0.min(*cosine), worst.1.max(*relative));
    }
    println!(
        "vision-s2 {label} rows={} worst-cosine={:.6} worst-rel-l2={:.3e}",
        rows.len(),
        worst.0,
        worst.1
    );
    worst
}

/// A smooth synthetic image's patches (values in [-1, 1], each channel its own pattern), in
/// merge-group order: an attention over many tokens closer to a photograph's than noise.
fn synthetic_patches(grid_w: usize, grid_h: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(grid_w * grid_h * 768);
    for t in 0..grid_w * grid_h {
        let (row, col) = super::vision_tower::merge_position(t, grid_w);
        for c in 0..3 {
            for ky in 0..16 {
                for kx in 0..16 {
                    let (y, x) = ((row * 16 + ky) as f32, (col * 16 + kx) as f32);
                    let v = 0.6 * (x * 0.05 + c as f32).sin() * (y * 0.031).cos()
                        + 0.3 * ((x + y) * 0.013 * (c + 1) as f32).sin();
                    out.push(v.clamp(-1.0, 1.0));
                }
            }
        }
    }
    out
}

/// **The engine's rows against the oracle's and libmtmd's** on the evidence's 8 x 6 window (the
/// 128 x 96 image), and against the oracle on a 32 x 32 synthetic window. Every row's cosine with the
/// oracle must be at least 0.999.
#[test]
#[ignore = "opens /dev/kfd and needs the 931 MB Qwen 3.8 mmproj"]
fn engine_matches_reference_rows() {
    let (tower, mut engine) = load(1024);
    let width = engine.shape().output_width;
    let patches = floats(&path(
        "TENTA_VISION_PATCHES",
        &evidence("patches-128x96.f32"),
    ));
    let mtmd = floats(&path("TENTA_VISION_ROWS", &evidence("emb-128x96.f32")));
    let began = Instant::now();
    let oracle = tower.forward(8, 6, &patches).expect("the oracle runs");
    println!(
        "vision-s2 oracle grid=8x6 ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let got = engine.encode_image(8, 6, &patches).expect("the card runs");
    assert_eq!(got.len(), 12 * width);
    assert!(got.iter().all(|v| v.is_finite()), "a row is not finite");
    let against_oracle = report("8x6 card-vs-oracle", &compare(&got, &oracle, width));
    report("8x6 card-vs-libmtmd", &compare(&got, &mtmd, width));
    report("8x6 oracle-vs-libmtmd", &compare(&oracle, &mtmd, width));
    // a second call on the same grid answers the same bits (no state carried between windows)
    let again = engine.encode_image(8, 6, &patches).expect("the card runs");
    assert!(
        got.iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a repeated window answered other bits"
    );
    assert!(
        against_oracle.0 >= 0.999,
        "8x6: a row's cosine with the oracle is {:.6}",
        against_oracle.0
    );

    let large = synthetic_patches(32, 32);
    let began = Instant::now();
    let oracle = tower.forward(32, 32, &large).expect("the oracle runs");
    println!(
        "vision-s2 oracle grid=32x32 ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let got = engine.encode_image(32, 32, &large).expect("the card runs");
    let worst = report("32x32 card-vs-oracle", &compare(&got, &oracle, width));
    assert!(
        worst.0 >= 0.999,
        "32x32: a row's cosine with the oracle is {:.6}",
        worst.0
    );
    // a side longer than 128 patches, each way
    for (grid_w, grid_h) in [(146, 6), (6, 146)] {
        let long = synthetic_patches(grid_w, grid_h);
        let oracle = tower.forward(grid_w, grid_h, &long);
        let oracle = oracle.expect("the oracle runs");
        let got = engine.encode_image(grid_w, grid_h, &long);
        let got = got.expect("the card runs");
        let label = format!("{grid_w}x{grid_h} card-vs-oracle");
        let worst = report(&label, &compare(&got, &oracle, width));
        assert!(worst.0 >= 0.999, "{label}: cosine {:.6}", worst.0);
    }
    // back to the small grid: the position rows and the rotary table are rebuilt, the transposed
    // values' padding is cleared, and the answer is the first call's bits
    let small = engine.encode_image(8, 6, &patches).expect("the card runs");
    assert!(
        small
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the 8x6 window after a 32x32 one answered other bits"
    );
    // 6 x 6 (36 patches, the transposed values padded to 48 keys) after the wider window: the
    // padding columns are zeros again, so the answer is a fresh engine's
    let six = synthetic_patches(6, 6);
    let after = engine.encode_image(6, 6, &six).expect("the card runs");
    let oracle = tower.forward(6, 6, &six).expect("the oracle runs");
    let worst = report("6x6 card-vs-oracle", &compare(&after, &oracle, width));
    assert!(worst.0 >= 0.999, "6x6: cosine {:.6}", worst.0);
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// **The time of one window**, end to end on the host (the patches converted and written, the
/// tables when the grid is new, the chain, the answer read back): cold is the first window of a
/// grid, warm the median of five more.
#[test]
#[ignore = "opens /dev/kfd and needs the 931 MB Qwen 3.8 mmproj"]
fn engine_times_every_window_size() {
    let (_tower, mut engine) = load(16_384);
    for (grid_w, grid_h) in [(8_usize, 6_usize), (32, 32), (64, 64), (128, 128)] {
        let patches = synthetic_patches(grid_w, grid_h);
        let began = Instant::now();
        let rows = engine
            .encode_image(grid_w, grid_h, &patches)
            .expect("the card runs");
        let cold = began.elapsed().as_secs_f64() * 1e3;
        assert!(rows.iter().all(|v| v.is_finite()), "a row is not finite");
        let warm: Vec<f64> = (0..5)
            .map(|_| {
                let began = Instant::now();
                engine
                    .encode_image(grid_w, grid_h, &patches)
                    .expect("the card runs");
                began.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        println!(
            "vision-s2 time grid={grid_w}x{grid_h} patches={} rows={} cold={cold:.2} ms warm-median={:.2} ms warm={warm:.2?}",
            grid_w * grid_h,
            grid_w * grid_h / 4,
            median(warm.clone())
        );
    }
    // where the time of the largest window goes, one dispatch at a time
    let patches = synthetic_patches(64, 64);
    engine.runner_mut().profile = Some(std::collections::BTreeMap::new());
    engine
        .encode_image(64, 64, &patches)
        .expect("the card runs");
    let profile = engine.runner_mut().profile.take().unwrap_or_default();
    let mut by_kernel: std::collections::BTreeMap<String, (u32, f64)> =
        std::collections::BTreeMap::new();
    for ((kernel, _), (count, seconds)) in profile {
        let cell = by_kernel.entry(format!("{kernel:?}")).or_insert((0, 0.0));
        cell.0 += count;
        cell.1 += seconds;
    }
    for (kernel, (count, seconds)) in by_kernel {
        println!(
            "vision-s2 profile grid=64x64 kernel={kernel} dispatches={count} ms={:.2}",
            seconds * 1e3
        );
    }
}
