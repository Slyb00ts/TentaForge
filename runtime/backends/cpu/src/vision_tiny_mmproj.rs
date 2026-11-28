// =============================================================================
// File: vision_tiny_mmproj.rs
// Description: Test support for the CPU vision tower (ADR-0065): a tiny `qwen3vl_merger` mmproj written by the workspace's GGUF writer (two blocks, hidden 16, patch 4, BF16 matrices, rows of 16 or of a text model's hidden width) and smooth synthetic patch rows in merge-group order; shared by the crate's own tests and the conformance test's worker checks.
// Example: write_tiny_mmproj(&path); let patches = synthetic_patches(4, 2, 4);
// =============================================================================

use std::path::Path;

/// A smooth synthetic image's patches of `values` a patch (3 channels of `patch x patch`), in
/// merge-group order.
pub fn synthetic_patches(grid_w: usize, grid_h: usize, patch: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(grid_w * grid_h * 3 * patch * patch);
    for t in 0..grid_w * grid_h {
        // merge-group order: each 2 x 2 cell in row-major order, its patches row-major within it
        let (cell, within) = (t / 4, t % 4);
        let (row, col) = (
            (cell / (grid_w / 2)) * 2 + within / 2,
            (cell % (grid_w / 2)) * 2 + within % 2,
        );
        for c in 0..3 {
            for ky in 0..patch {
                for kx in 0..patch {
                    let (y, x) = ((row * patch + ky) as f32, (col * patch + kx) as f32);
                    let v = 0.6 * (x * 0.05 + c as f32).sin() * (y * 0.031).cos()
                        + 0.3 * ((x + y) * 0.013 * (c + 1) as f32).sin();
                    out.push(v.clamp(-1.0, 1.0));
                }
            }
        }
    }
    out
}

/// The tiny tower's geometry: hidden 16 over two heads of 8, feed-forward 32, two blocks, patch 4
/// (48 values), a 3 x 3 position table, rows of 16.
pub const TINY: (u64, u64, u64, u64, u64, u64, u64) = (16, 2, 32, 2, 4, 3, 16);

/// A value of tensor `seed` at `index`: deterministic, exact in BF16, in `[-0.5, 0.5]`.
fn tiny_value(seed: usize, index: usize) -> f32 {
    let h = ((seed as u64 * 0x9e37_79b9 + index as u64 + 1).wrapping_mul(0x2545_f491_4f6c_dd1d)
        >> 40) as u32;
    (f32::from_bits(((h % 256) as f32 / 256.0 - 0.5).to_bits() & 0xffff_0000)).clamp(-0.5, 0.5)
}

/// Writes the tiny `qwen3vl_merger` mmproj to `path`: matrices BF16, everything else F32.
pub fn write_tiny_mmproj(path: &Path) {
    write_tiny_mmproj_rows(path, TINY.6);
}

/// [`write_tiny_mmproj`] with rows `out` values wide: the tiny tower projecting to a text model's
/// hidden width, so a `qwen35-hybrid` can be paired with it (ABI 38).
pub fn write_tiny_mmproj_rows(path: &Path, out: u64) {
    use tenta_model_formats::{PlannedTensor, QuantizationType as Q, WrittenValue, write_gguf};
    let (h, heads, f, blocks, p, side, _) = TINY;
    let m = 4 * h;
    let mut tensors: Vec<(PlannedTensor, Vec<u8>)> = Vec::new();
    let mut add = |name: String, dims: Vec<u64>, q: Q| {
        let seed = tensors.len();
        let count: u64 = dims.iter().product();
        let values = (0..count as usize).map(|i| {
            // the LayerNorm gains near one, everything else small
            let v = tiny_value(seed, i);
            if name.ends_with("ln1.weight")
                || name.ends_with("ln2.weight")
                || name.ends_with("post_ln.weight")
            {
                1.0 + v / 4.0
            } else {
                v
            }
        });
        let bytes: Vec<u8> = match q {
            Q::Bf16 => values
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            _ => values.flat_map(f32::to_le_bytes).collect(),
        };
        tensors.push((
            PlannedTensor {
                name,
                dimensions: dims,
                quantization: q,
            },
            bytes,
        ));
    };
    add("v.patch_embd.weight".into(), vec![p, p, 3, h], Q::F32);
    add("v.patch_embd.weight.1".into(), vec![p, p, 3, h], Q::F32);
    add("v.patch_embd.bias".into(), vec![h], Q::F32);
    add(
        "v.position_embd.weight".into(),
        vec![h, side * side],
        Q::F32,
    );
    for block in 0..blocks {
        for (suffix, dims, q) in [
            ("ln1.weight", vec![h], Q::F32),
            ("ln1.bias", vec![h], Q::F32),
            ("attn_qkv.weight", vec![h, 3 * h], Q::Bf16),
            ("attn_qkv.bias", vec![3 * h], Q::F32),
            ("attn_out.weight", vec![h, h], Q::Bf16),
            ("attn_out.bias", vec![h], Q::F32),
            ("ln2.weight", vec![h], Q::F32),
            ("ln2.bias", vec![h], Q::F32),
            ("ffn_up.weight", vec![h, f], Q::Bf16),
            ("ffn_up.bias", vec![f], Q::F32),
            ("ffn_down.weight", vec![f, h], Q::Bf16),
            ("ffn_down.bias", vec![h], Q::F32),
        ] {
            add(format!("v.blk.{block}.{suffix}"), dims, q);
        }
    }
    add("v.post_ln.weight".into(), vec![h], Q::F32);
    add("v.post_ln.bias".into(), vec![h], Q::F32);
    add("mm.0.weight".into(), vec![m, m], Q::Bf16);
    add("mm.0.bias".into(), vec![m], Q::F32);
    add("mm.2.weight".into(), vec![m, out], Q::Bf16);
    add("mm.2.bias".into(), vec![out], Q::F32);
    let u32v = |v: u64| WrittenValue::Uint32(v as u32);
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("clip".into()),
        ),
        (
            "clip.projector_type".to_owned(),
            WrittenValue::String("qwen3vl_merger".into()),
        ),
        ("clip.vision.projection_dim".to_owned(), u32v(out)),
        ("clip.vision.patch_size".to_owned(), u32v(p)),
        ("clip.vision.embedding_length".to_owned(), u32v(h)),
        ("clip.vision.feed_forward_length".to_owned(), u32v(f)),
        ("clip.vision.block_count".to_owned(), u32v(blocks)),
        ("clip.vision.attention.head_count".to_owned(), u32v(heads)),
        ("clip.vision.spatial_merge_size".to_owned(), u32v(2)),
        (
            "clip.vision.attention.layer_norm_epsilon".to_owned(),
            WrittenValue::Float32(1e-6),
        ),
        (
            "clip.vision.image_mean".to_owned(),
            WrittenValue::Float32Array(vec![0.5, 0.5, 0.5]),
        ),
        (
            "clip.vision.image_std".to_owned(),
            WrittenValue::Float32Array(vec![0.5, 0.5, 0.5]),
        ),
    ];
    let planned: Vec<PlannedTensor> = tensors.iter().map(|(t, _)| t.clone()).collect();
    let file = std::fs::File::create(path).expect("create");
    write_gguf(
        std::io::BufWriter::new(file),
        &metadata,
        &planned,
        |index, buffer| {
            buffer.extend_from_slice(&tensors[index].1);
            Ok(())
        },
    )
    .expect("write");
}
