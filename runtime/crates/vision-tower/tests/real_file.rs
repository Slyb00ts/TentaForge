// =============================================================================
// File: real_file.rs
// Description: The vision tower reference against the real Qwen 3.8 mmproj (ignored: the 931 MB file is not part of the tree). Reads `TENTA_MMPROJ_BF16`, runs one window and, when reference rows are given, prints and checks the largest absolute and relative differences.
// Example: TENTA_MMPROJ_BF16=/models/mmproj-Qwen3.8-27B-BF16.gguf cargo test --release -p tenta-vision-tower -- --ignored --nocapture
// =============================================================================

//! Environment:
//!
//! - `TENTA_MMPROJ_BF16` (required): the mmproj GGUF (the BF16 or the Q8_0 file).
//! - `TENTA_MMPROJ_GRID` (optional, `WxH`, default `32x32`): the patch grid of the window.
//! - `TENTA_MMPROJ_REF_PATCHES` (optional): little-endian `f32` patches, `W * H * 768` values in
//!   merge-group order. Without it the window is a deterministic synthetic one (and no reference
//!   rows can be compared).
//! - `TENTA_MMPROJ_REF_ROWS` (optional, needs the patches): little-endian `f32` rows the reference
//!   implementation answered for those patches, `(W / 2) * (H / 2) * 5120` values.
//! - `TENTA_MMPROJ_MAX_ABS` (optional): the largest absolute difference accepted; without it the
//!   differences are printed and only the shape and finiteness are checked.

use std::time::Instant;

use tenta_vision_tower::VisionTower;

fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    assert_eq!(bytes.len() % 4, 0, "{path} is not whole f32 values");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn grid() -> (usize, usize) {
    let text = std::env::var("TENTA_MMPROJ_GRID").unwrap_or_else(|_| "32x32".to_owned());
    let (w, h) = text.split_once('x').expect("TENTA_MMPROJ_GRID is WxH");
    (
        w.parse().expect("grid width"),
        h.parse().expect("grid height"),
    )
}

#[test]
#[ignore = "needs the 931 MB Qwen 3.8 mmproj file (TENTA_MMPROJ_BF16)"]
fn real_file_matches_reference_rows() {
    let path = std::env::var("TENTA_MMPROJ_BF16").expect("TENTA_MMPROJ_BF16 names the mmproj GGUF");
    let start = Instant::now();
    let tower = VisionTower::load(&path).expect("load");
    let sha: String = tower
        .source_sha256()
        .map(|d| d.iter().map(|b| format!("{b:02x}")).collect())
        .unwrap_or_default();
    println!(
        "loaded {path} in {:.1} s, sha256 {sha}, shape {:?}",
        start.elapsed().as_secs_f64(),
        tower.shape()
    );
    let (grid_w, grid_h) = grid();
    let values = tower.shape().patch_values();
    let patches = match std::env::var("TENTA_MMPROJ_REF_PATCHES") {
        Ok(p) => read_f32(&p),
        Err(_) => (0..grid_w * grid_h * values)
            .map(|i| ((i * 2_654_435_761) % 2001) as f32 / 1000.0 - 1.0)
            .collect(),
    };
    let start = Instant::now();
    let rows = tower.forward(grid_w, grid_h, &patches).expect("forward");
    println!(
        "forward {grid_w}x{grid_h} in {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let width = tower.shape().output_width;
    assert_eq!(rows.len(), (grid_w / 2) * (grid_h / 2) * width);
    assert!(rows.iter().all(|v| v.is_finite()));
    let Ok(reference) = std::env::var("TENTA_MMPROJ_REF_ROWS") else {
        println!("no TENTA_MMPROJ_REF_ROWS: shape and finiteness only");
        return;
    };
    assert!(
        std::env::var("TENTA_MMPROJ_REF_PATCHES").is_ok(),
        "reference rows need the patches they were computed from (TENTA_MMPROJ_REF_PATCHES)"
    );
    let expected = read_f32(&reference);
    assert_eq!(expected.len(), rows.len(), "reference row count");
    let (mut max_abs, mut max_rel, mut worst) = (0.0_f64, 0.0_f64, 0usize);
    for (i, (a, b)) in rows.iter().zip(&expected).enumerate() {
        let d = (f64::from(*a) - f64::from(*b)).abs();
        let rel = d / f64::from(*b).abs().max(1e-6);
        if d > max_abs {
            max_abs = d;
            worst = i;
        }
        max_rel = max_rel.max(rel);
    }
    println!(
        "max abs diff {max_abs:e} (row {}, column {}), max rel diff {max_rel:e}",
        worst / width,
        worst % width
    );
    for (row, (mine, theirs)) in rows.chunks(width).zip(expected.chunks(width)).enumerate() {
        let (mut diff, mut norm, mut dot, mut mine_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (a, b) in mine.iter().zip(theirs) {
            let (a, b) = (f64::from(*a), f64::from(*b));
            diff += (a - b) * (a - b);
            norm += b * b;
            dot += a * b;
            mine_sq += a * a;
        }
        println!(
            "row {row}: relative L2 error {:.3e}, cosine {:.6}",
            (diff / norm).sqrt(),
            dot / (norm.sqrt() * mine_sq.sqrt())
        );
    }
    if let Ok(out) = std::env::var("TENTA_MMPROJ_DUMP_ROWS") {
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&out, bytes).expect("dump rows");
    }
    if let Ok(limit) = std::env::var("TENTA_MMPROJ_MAX_ABS") {
        let limit: f64 = limit.parse().expect("TENTA_MMPROJ_MAX_ABS is a number");
        assert!(max_abs <= limit, "max abs diff {max_abs:e} above {limit:e}");
    }
}
