// =============================================================================
// File: tests.rs
// Description: Hand-checkable controls of the vision tower reference: rotary pairing and sections, the position table interpolation, GELU, the merge order (against `qwen-vl-patches` v1), two-token attention, an end-to-end tower whose blocks are zero, input refusals, the weight decoders and a GGUF round trip through the workspace's reader.
// Example: cargo test -p tenta-vision-tower
// =============================================================================

use super::*;
use crate::ops::{Finish, attention, dot, gelu, layer_norm, linear, rotate_head};
use crate::position::{
    interpolate_table, merge_group_coordinates, merge_group_index, merge_group_position,
};
use crate::weights::{bf16_to_f32, dequantize_q8_0};
use tenta_quant::fp16_to_f32 as f16_to_f32;

/// A deterministic value in `[-1, 1)` for seed `i` (a multiplicative hash, nothing more).
fn wiggle(i: usize) -> f32 {
    let h = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
    (h as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// Values that are exact in BF16, F16 and Q8_0 with scale 1/8: `k / 8` for an integer `k` in
/// `[-8, 8]`.
fn dyadic(i: usize, salt: usize) -> f32 {
    let k = ((i * 7 + salt * 13) % 17) as i32 - 8;
    k as f32 / 8.0
}

fn tiny_shape(blocks: usize) -> TowerShape {
    TowerShape {
        hidden: 8,
        heads: 2,
        ffn: 32,
        blocks,
        patch: 2,
        position_side: 3,
        output_width: 6,
        layer_norm_eps: 1e-6,
        rope_theta: 10_000.0,
    }
}

fn matrix(inputs: usize, outputs: usize, salt: usize) -> StoredMatrix {
    let values = (0..inputs * outputs).map(|i| dyadic(i, salt)).collect();
    StoredMatrix::from_f32(inputs, outputs, values).expect("matrix")
}

fn vector(len: usize, salt: usize) -> Vec<f32> {
    (0..len).map(|i| dyadic(i, salt)).collect()
}

fn tiny_parts(shape: TowerShape) -> TowerParts {
    let (h, f) = (shape.hidden, shape.ffn);
    let blocks = (0..shape.blocks)
        .map(|b| {
            let s = 100 * (b + 1);
            BlockWeights {
                ln1_weight: vector(h, s + 1),
                ln1_bias: vector(h, s + 2),
                qkv: matrix(h, 3 * h, s + 3),
                qkv_bias: vector(3 * h, s + 4),
                out: matrix(h, h, s + 5),
                out_bias: vector(h, s + 6),
                ln2_weight: vector(h, s + 7),
                ln2_bias: vector(h, s + 8),
                up: matrix(h, f, s + 9),
                up_bias: vector(f, s + 10),
                down: matrix(f, h, s + 11),
                down_bias: vector(h, s + 12),
            }
        })
        .collect();
    let m = shape.merged_width();
    TowerParts {
        patch_weight0: vector(h * shape.patch_values(), 1),
        patch_weight1: vector(h * shape.patch_values(), 2),
        patch_bias: vector(h, 3),
        position_table: vector(shape.position_side * shape.position_side * h, 4),
        blocks,
        post_ln_weight: vector(h, 5),
        post_ln_bias: vector(h, 6),
        merger_up: matrix(m, m, 7),
        merger_up_bias: vector(m, 8),
        merger_down: matrix(m, shape.output_width, 9),
        merger_down_bias: vector(shape.output_width, 10),
        shape,
    }
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn rotary_pairs_channel_j_with_j_plus_half_and_splits_row_and_column() {
    // head_dim 8: pairs (0,4) (1,5) (2,6) (3,7); pairs 0,1 read the row, 2,3 the column, each
    // section's frequencies theta^0 and theta^(-2/4).
    let theta = 100.0_f64;
    let (row, col) = (2usize, 3usize);
    let mut head = [1.0_f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    rotate_head(&mut head, row, col, theta);
    let angles = [2.0, 2.0 * 0.1, 3.0, 3.0 * 0.1];
    for (j, angle) in angles.iter().enumerate() {
        let (a, b) = (f64::from(head[j]), f64::from(head[j + 4]));
        assert!(close(a, f64::cos(*angle), 1e-7), "pair {j} cos: {a}");
        assert!(close(b, f64::sin(*angle), 1e-7), "pair {j} sin: {b}");
    }
}

#[test]
fn rotary_at_qwen_width_turns_pair_18_by_the_column() {
    // head_dim 72: 36 pairs, pair j with j + 36; pairs 0..18 row, 18..36 column, each restarting at
    // theta^0. A unit vector on channel 18 turns by `col` exactly (frequency theta^0).
    let mut head = [0.0_f32; 72];
    head[18] = 1.0;
    head[17] = 1.0;
    rotate_head(&mut head, 5, 7, 10_000.0);
    assert!(close(f64::from(head[18]), 7.0_f64.cos(), 1e-7));
    assert!(close(f64::from(head[18 + 36]), 7.0_f64.sin(), 1e-7));
    // Pair 17 is the row section's last: angle 5 * 10000^(-2*17/36).
    let angle = 5.0 * 10_000.0_f64.powf(-34.0 / 36.0);
    assert!(close(f64::from(head[17]), angle.cos(), 1e-7));
    assert!(close(f64::from(head[17 + 36]), angle.sin(), 1e-7));
    // Position (0, 0) is the identity.
    let mut still = [0.5_f32; 72];
    rotate_head(&mut still, 0, 0, 10_000.0);
    assert!(still.iter().all(|v| *v == 0.5));
}

#[test]
fn position_table_at_its_own_size_is_the_table() {
    let (side, hidden) = (48, 3);
    let table: Vec<f32> = (0..side * side * hidden).map(wiggle).collect();
    let out = interpolate_table(&table, side, hidden, side, side).expect("table");
    assert_eq!(out.len(), table.len());
    for (a, b) in out.iter().zip(&table) {
        assert_eq!(a.to_bits(), f64::from(*b).to_bits());
    }
}

#[test]
fn position_table_interpolates_with_aligned_corners() {
    // A 2 x 2 table of one channel, value 10 * x + 100 * y at cell (x, y), stretched to 4 x 4 with
    // aligned corners: the destination (i, j) reads source (i / 3, j / 3), and a bilinear table of a
    // bilinear function is that function: 10 * i / 3 + 100 * j / 3.
    let table = [0.0_f32, 10.0, 100.0, 110.0];
    let out = interpolate_table(&table, 2, 1, 4, 4).expect("table");
    for j in 0..4 {
        for i in 0..4 {
            let expect = 10.0 * i as f64 / 3.0 + 100.0 * j as f64 / 3.0;
            assert!(
                close(out[j * 4 + i], expect, 1e-4),
                "({i},{j}) {}",
                out[j * 4 + i]
            );
        }
    }
    // Corners are the table's corners exactly.
    assert_eq!(out[0], 0.0);
    assert_eq!(out[15], 110.0);
    // A 48 x 48 table taken to 48 wide, 24 high keeps every column of a row it lands on exactly:
    // row 0 of the answer is row 0 of the table.
    let (side, hidden) = (48, 2);
    let big: Vec<f32> = (0..side * side * hidden).map(wiggle).collect();
    let half = interpolate_table(&big, side, hidden, 48, 24).expect("table");
    for (a, b) in half.iter().take(48 * hidden).zip(&big) {
        assert_eq!(a.to_bits(), f64::from(*b).to_bits());
    }
}

#[test]
fn gelu_matches_the_tanh_form() {
    // Expectations from `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` evaluated in Python.
    let cases = [
        (0.0, 0.0),
        (1.0, 0.841_191_990_608_276_8),
        (-1.0, -0.158_808_009_391_723_3),
        (2.0, 1.954_597_694_087_775),
        (-3.0, -0.003_637_392_081_772_994_3),
    ];
    for (x, y) in cases {
        assert!(close(gelu(x), y, 1e-15), "gelu({x}) = {}", gelu(x));
    }
}

#[test]
fn merge_order_matches_qwen_vl_patches() {
    // 4 x 4 grid: cell (0,0) holds patches 0, 1, 4, 5 (raster index row * 4 + col), cell (0,1)
    // 2, 3, 6, 7, and so on: the order `qwen_vl_patches` writes.
    let order = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
    let coords = merge_group_coordinates(4, 4);
    for (index, raster) in order.iter().enumerate() {
        let (row, col) = merge_group_position(index, 4);
        assert_eq!(row * 4 + col, *raster, "index {index}");
        assert_eq!(coords[index], (row, col));
        assert_eq!(merge_group_index(row, col, 4), index);
    }
    // A wide grid round-trips too.
    for index in 0..(10 * 6) {
        let (row, col) = merge_group_position(index, 10);
        assert!(row < 6 && col < 10);
        assert_eq!(merge_group_index(row, col, 10), index);
    }
}

#[test]
fn merge_order_is_the_order_qwen_vl_patches_writes() {
    use tenta_tensor_processors::vision_patches::{
        QWEN3_VL_SPEC, VisionPatchSpec, patch_values, qwen_vl_patches,
    };
    // A 64 x 96 frame whose every pixel encodes its patch's raster index; the first value of the
    // patch at merge-group index i must be the patch at merge_group_position(i).
    let (w, h) = (64usize, 96usize);
    let grid_w = w / 16;
    let mut rgb = vec![0_u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let raster = (y / 16) * grid_w + x / 16;
            for c in 0..3 {
                rgb[3 * (y * w + x) + c] = (raster * 10) as u8;
            }
        }
    }
    let spec = VisionPatchSpec {
        min_tokens: 1,
        ..QWEN3_VL_SPEC
    };
    let out = qwen_vl_patches(&rgb, w as u32, h as u32, &spec).expect("patches");
    assert_eq!((out.grid_w as usize, out.grid_h as usize), (4, 6));
    let per = patch_values(&spec);
    for index in 0..24 {
        let (row, col) = merge_group_position(index, grid_w);
        let raster = row * grid_w + col;
        let expect = (f32::from((raster * 10) as u8) / 255.0 - 0.5) / 0.5;
        assert_eq!(out.patches[index * per].to_bits(), expect.to_bits());
    }
}

#[test]
fn attention_of_two_tokens_matches_a_hand_computation() {
    // One head of width 4, two tokens, rotary not applied. q0 = (1, 0, 0, 0), q1 = (0, 2, 0, 0);
    // k0 = (1, 0, 0, 0), k1 = (0, 1, 0, 0); v0 = (1, 2, 3, 4), v1 = (-1, 0, 1, 0).
    let shape = TowerShape {
        hidden: 4,
        heads: 1,
        ..tiny_shape(0)
    };
    let qkv = [
        1.0, 0.0, 0.0, 0.0, /* k0 */ 1.0, 0.0, 0.0, 0.0, /* v0 */ 1.0, 2.0, 3.0, 4.0,
        /* q1 */ 0.0, 2.0, 0.0, 0.0, /* k1 */ 0.0, 1.0, 0.0, 0.0, /* v1 */ -1.0,
        0.0, 1.0, 0.0_f32,
    ];
    let out = attention(&qkv, (shape.hidden, shape.head_dim()), 2).expect("attention");
    // Scale 1/sqrt(4) = 1/2. Token 0: scores (1/2, 0); token 1: scores (0, 1).
    let mix = |s0: f64, s1: f64| {
        let (e0, e1) = (s0.exp(), s1.exp());
        let (p0, p1) = (e0 / (e0 + e1), e1 / (e0 + e1));
        [p0 - p1, 2.0 * p0, 3.0 * p0 + p1, 4.0 * p0]
    };
    let expect: Vec<f64> = mix(0.5, 0.0).into_iter().chain(mix(0.0, 1.0)).collect();
    for (a, b) in out.iter().zip(&expect) {
        assert!(close(f64::from(*a), *b, 1e-6), "{a} vs {b}");
    }
}

#[test]
fn dot_and_linear_round_once_and_ignore_chunking() {
    // 5 elements: four lanes and a tail.
    let a = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
    let b = [0.5_f32, 0.25, -1.0, 2.0, 0.125];
    assert_eq!(dot(&a, &b), 0.5 + 0.5 - 3.0 + 8.0 + 0.625);
    // A linear layer gives each token the answer it gives alone.
    let m = matrix(8, 5, 3);
    let bias = vector(5, 4);
    let x: Vec<f32> = (0..8 * 37).map(wiggle).collect();
    let all = linear(&x, &m, &bias, Finish::Gelu).expect("linear");
    for t in 0..37 {
        let one = linear(&x[t * 8..(t + 1) * 8], &m, &bias, Finish::Gelu).expect("one");
        assert_eq!(&all[t * 5..(t + 1) * 5], one.as_slice());
    }
}

#[test]
fn layer_norm_normalises_a_row() {
    let x = [1.0_f32, 2.0, 3.0, 4.0];
    let y = layer_norm(&x, 4, &[1.0; 4], &[0.0; 4], 0.0).expect("norm");
    // mean 2.5, variance 1.25.
    let inv = 1.0 / 1.25_f64.sqrt();
    for (v, x) in y.iter().zip(x) {
        assert!(close(f64::from(*v), (f64::from(x) - 2.5) * inv, 1e-7));
    }
}

#[test]
fn a_tower_of_zero_blocks_is_embedding_norm_and_merger() {
    // With every block weight and bias zero, attention adds zero and so does the MLP, so the rows
    // are the merger of the post-normed patch embeddings. Recompute that by hand.
    let shape = tiny_shape(2);
    let mut parts = tiny_parts(shape);
    for block in &mut parts.blocks {
        for v in [
            &mut block.qkv_bias,
            &mut block.out_bias,
            &mut block.up_bias,
            &mut block.down_bias,
        ] {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
        let (h, f) = (shape.hidden, shape.ffn);
        block.qkv = StoredMatrix::from_f32(h, 3 * h, vec![0.0; 3 * h * h]).expect("qkv");
        block.out = StoredMatrix::from_f32(h, h, vec![0.0; h * h]).expect("out");
        block.up = StoredMatrix::from_f32(h, f, vec![0.0; h * f]).expect("up");
        block.down = StoredMatrix::from_f32(f, h, vec![0.0; f * h]).expect("down");
    }
    let tower = VisionTower::from_parts(parts.clone()).expect("tower");
    let (grid_w, grid_h) = (4, 2);
    let values = shape.patch_values();
    let patches: Vec<f32> = (0..grid_w * grid_h * values).map(wiggle).collect();
    let rows = tower.forward(grid_w, grid_h, &patches).expect("forward");
    assert_eq!(rows.len(), 2 * shape.output_width);

    let positions =
        interpolate_table(&parts.position_table, 3, shape.hidden, grid_w, grid_h).expect("pos");
    let h = shape.hidden;
    let mut normed = Vec::new();
    for t in 0..grid_w * grid_h {
        let (row, col) = merge_group_position(t, grid_w);
        let patch = &patches[t * values..(t + 1) * values];
        let embedded: Vec<f32> = (0..h)
            .map(|o| {
                let w0 = &parts.patch_weight0[o * values..(o + 1) * values];
                let w1 = &parts.patch_weight1[o * values..(o + 1) * values];
                let mut s =
                    f64::from(parts.patch_bias[o]) + positions[(row * grid_w + col) * h + o];
                for k in 0..values {
                    s += f64::from(w0[k]) * f64::from(patch[k]);
                    s += f64::from(w1[k]) * f64::from(patch[k]);
                }
                s as f32
            })
            .collect();
        let mean = embedded.iter().map(|v| f64::from(*v)).sum::<f64>() / h as f64;
        let var = embedded
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / h as f64;
        let inv = 1.0 / (var + f64::from(shape.layer_norm_eps)).sqrt();
        for ((e, w), b) in embedded
            .iter()
            .zip(&parts.post_ln_weight)
            .zip(&parts.post_ln_bias)
        {
            normed.push((f64::from(*e) - mean) * inv * f64::from(*w) + f64::from(*b));
        }
    }
    let m = shape.merged_width();
    let mut row = vec![0.0_f32; m];
    let mut row2 = vec![0.0_f32; m];
    for cell in 0..2 {
        let merged = &normed[cell * m..(cell + 1) * m];
        let hidden1: Vec<f64> = (0..m)
            .map(|o| {
                assert!(parts.merger_up.row_into(o, &mut row));
                let s: f64 = row.iter().zip(merged).map(|(w, x)| f64::from(*w) * x).sum();
                gelu(s + f64::from(parts.merger_up_bias[o]))
            })
            .collect();
        for o in 0..shape.output_width {
            assert!(parts.merger_down.row_into(o, &mut row2));
            let s: f64 = row2
                .iter()
                .zip(&hidden1)
                .map(|(w, x)| f64::from(*w) * x)
                .sum::<f64>()
                + f64::from(parts.merger_down_bias[o]);
            let got = f64::from(rows[cell * shape.output_width + o]);
            // The hand path skips the intermediate binary32 roundings, so allow their size.
            assert!(
                close(got, s, 1e-4 * (1.0 + s.abs())),
                "cell {cell} out {o}: {got} vs {s}"
            );
        }
    }
}

#[test]
fn a_full_tiny_tower_runs_and_is_deterministic() {
    let tower = VisionTower::from_parts(tiny_parts(tiny_shape(2))).expect("tower");
    let values = tower.shape().patch_values();
    let patches: Vec<f32> = (0..6 * 4 * values).map(wiggle).collect();
    let a = tower.forward(6, 4, &patches).expect("forward");
    let b = tower.forward(6, 4, &patches).expect("forward");
    assert_eq!(a.len(), 3 * 2 * 6);
    assert!(a.iter().all(|v| v.is_finite()));
    assert_eq!(a, b);
}

#[test]
fn bad_windows_are_refused_before_any_work() {
    let tower = VisionTower::from_parts(tiny_parts(tiny_shape(1))).expect("tower");
    let values = tower.shape().patch_values();
    assert!(matches!(
        tower.forward(3, 2, &vec![0.0; 6 * values]),
        Err(VisionError::GridNotEven { .. })
    ));
    assert!(matches!(
        tower.forward(0, 2, &[]),
        Err(VisionError::GridEmpty { .. })
    ));
    assert!(matches!(
        tower.forward(130, 128, &[]),
        Err(VisionError::GridTooLarge { .. })
    ));
    // a side is as long as its patches allow
    for (grid_w, grid_h) in [(130, 2), (2, 130)] {
        let rows = tower.forward(grid_w, grid_h, &vec![0.25; 260 * values]);
        let width = tower.shape().output_width;
        assert_eq!(rows.expect("a long picture").len(), 65 * width);
    }
    assert!(matches!(
        tower.forward(2, 2, &vec![0.0; 4 * values - 1]),
        Err(VisionError::PatchLength { .. })
    ));
    let mut nan = vec![0.0; 4 * values];
    nan[3] = f32::NAN;
    assert!(matches!(
        tower.forward(2, 2, &nan),
        Err(VisionError::NonFiniteInput)
    ));
    // Parts that do not fit are refused too.
    let mut parts = tiny_parts(tiny_shape(1));
    parts.patch_bias.pop();
    assert!(matches!(
        VisionTower::from_parts(parts),
        Err(VisionError::Parts(_))
    ));
}

#[test]
fn weight_decoders_are_exact() {
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_to_f32(0xc040), -3.0);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
    assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    // One Q8_0 block: scale 0.5 (f16 0x3800), codes 0, 1, -1, 127, -128, then zeros.
    let mut block = vec![0x00, 0x38];
    block.extend([0u8, 1, 0xff, 127, 0x80]);
    block.resize(34, 0);
    let mut out = [9.0_f32; 32];
    assert!(dequantize_q8_0(&block, &mut out));
    assert_eq!(&out[..5], &[0.0, 0.5, -0.5, 63.5, -64.0]);
    assert!(out[5..].iter().all(|v| *v == 0.0));
}

/// Writes `parts` as a `qwen3vl_merger` mmproj GGUF: block matrices BF16 (down F16), `mm.0` and
/// `mm.2` Q8_0 with scale 1/8, everything else F32.
fn write_tiny_gguf(parts: &TowerParts, path: &std::path::Path) {
    use tenta_model_formats::{PlannedTensor, QuantizationType as Q, WrittenValue, write_gguf};
    let s = parts.shape;
    let (h, f) = (s.hidden as u64, s.ffn as u64);
    let m = s.merged_width() as u64;
    let side2 = (s.position_side * s.position_side) as u64;
    let p = s.patch as u64;
    let mut tensors: Vec<(PlannedTensor, Vec<u8>)> = Vec::new();
    let f32_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let bf16_bytes = |v: &[f32]| {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    // Every value is k/8 with |k| <= 8: F16 exponent bias 15, so the bits are built from f32.
    let f16_bits = |x: f32| -> u16 {
        if x == 0.0 {
            return 0;
        }
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mantissa = ((bits >> 13) & 0x3ff) as u16;
        sign | ((exponent as u16) << 10) | mantissa
    };
    let f16_bytes = |v: &[f32]| {
        v.iter()
            .flat_map(|x| f16_bits(*x).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let q8_bytes = |v: &[f32]| {
        let mut out = Vec::new();
        for block in v.chunks(32) {
            out.extend(f16_bits(0.125).to_le_bytes());
            out.extend(block.iter().map(|x| ((x * 8.0) as i8).cast_unsigned()));
        }
        out
    };
    let matrix_values = |matrix: &StoredMatrix| {
        let mut row = vec![0.0; matrix.inputs()];
        let mut all = Vec::new();
        for o in 0..matrix.outputs() {
            assert!(matrix.row_into(o, &mut row));
            all.extend_from_slice(&row);
        }
        all
    };
    let mut add = |name: String, dims: Vec<u64>, q: Q, bytes: Vec<u8>| {
        tensors.push((
            PlannedTensor {
                name,
                dimensions: dims,
                quantization: q,
            },
            bytes,
        ));
    };
    add(
        "v.patch_embd.weight".into(),
        vec![p, p, 3, h],
        Q::F32,
        f32_bytes(&parts.patch_weight0),
    );
    add(
        "v.patch_embd.weight.1".into(),
        vec![p, p, 3, h],
        Q::F32,
        f32_bytes(&parts.patch_weight1),
    );
    add(
        "v.patch_embd.bias".into(),
        vec![h],
        Q::F32,
        f32_bytes(&parts.patch_bias),
    );
    add(
        "v.position_embd.weight".into(),
        vec![h, side2],
        Q::F32,
        f32_bytes(&parts.position_table),
    );
    for (i, b) in parts.blocks.iter().enumerate() {
        let n = |suffix: &str| format!("v.blk.{i}.{suffix}");
        add(n("ln1.weight"), vec![h], Q::F32, f32_bytes(&b.ln1_weight));
        add(n("ln1.bias"), vec![h], Q::F32, f32_bytes(&b.ln1_bias));
        add(
            n("attn_qkv.weight"),
            vec![h, 3 * h],
            Q::Bf16,
            bf16_bytes(&matrix_values(&b.qkv)),
        );
        add(
            n("attn_qkv.bias"),
            vec![3 * h],
            Q::F32,
            f32_bytes(&b.qkv_bias),
        );
        add(
            n("attn_out.weight"),
            vec![h, h],
            Q::Bf16,
            bf16_bytes(&matrix_values(&b.out)),
        );
        add(n("attn_out.bias"), vec![h], Q::F32, f32_bytes(&b.out_bias));
        add(n("ln2.weight"), vec![h], Q::F32, f32_bytes(&b.ln2_weight));
        add(n("ln2.bias"), vec![h], Q::F32, f32_bytes(&b.ln2_bias));
        add(
            n("ffn_up.weight"),
            vec![h, f],
            Q::Bf16,
            bf16_bytes(&matrix_values(&b.up)),
        );
        add(n("ffn_up.bias"), vec![f], Q::F32, f32_bytes(&b.up_bias));
        add(
            n("ffn_down.weight"),
            vec![f, h],
            Q::F16,
            f16_bytes(&matrix_values(&b.down)),
        );
        add(n("ffn_down.bias"), vec![h], Q::F32, f32_bytes(&b.down_bias));
    }
    add(
        "v.post_ln.weight".into(),
        vec![h],
        Q::F32,
        f32_bytes(&parts.post_ln_weight),
    );
    add(
        "v.post_ln.bias".into(),
        vec![h],
        Q::F32,
        f32_bytes(&parts.post_ln_bias),
    );
    add(
        "mm.0.weight".into(),
        vec![m, m],
        Q::Q8_0,
        q8_bytes(&matrix_values(&parts.merger_up)),
    );
    add(
        "mm.0.bias".into(),
        vec![m],
        Q::F32,
        f32_bytes(&parts.merger_up_bias),
    );
    let ow = s.output_width as u64;
    add(
        "mm.2.weight".into(),
        vec![m, ow],
        Q::Q8_0,
        q8_bytes(&matrix_values(&parts.merger_down)),
    );
    add(
        "mm.2.bias".into(),
        vec![ow],
        Q::F32,
        f32_bytes(&parts.merger_down_bias),
    );
    let u32v = |v: usize| WrittenValue::Uint32(v as u32);
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("clip".into()),
        ),
        (
            "clip.projector_type".to_owned(),
            WrittenValue::String("qwen3vl_merger".into()),
        ),
        (
            "clip.vision.projection_dim".to_owned(),
            u32v(s.output_width),
        ),
        ("clip.vision.patch_size".to_owned(), u32v(s.patch)),
        ("clip.vision.embedding_length".to_owned(), u32v(s.hidden)),
        ("clip.vision.feed_forward_length".to_owned(), u32v(s.ffn)),
        ("clip.vision.block_count".to_owned(), u32v(s.blocks)),
        ("clip.vision.attention.head_count".to_owned(), u32v(s.heads)),
        ("clip.vision.spatial_merge_size".to_owned(), u32v(2)),
        (
            "clip.vision.attention.layer_norm_epsilon".to_owned(),
            WrittenValue::Float32(s.layer_norm_eps),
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

#[test]
fn a_gguf_written_in_bf16_f16_and_q8_0_loads_to_the_same_tower() {
    // hidden 8: mm.0 and mm.2 take 32 inputs, a whole Q8_0 block a row.
    let shape = tiny_shape(2);
    let parts = tiny_parts(shape);
    let path = std::env::temp_dir().join(format!(
        "tenta-vision-tower-{}-roundtrip.gguf",
        std::process::id()
    ));
    write_tiny_gguf(&parts, &path);
    let loaded = VisionTower::load(&path);
    let _ = std::fs::remove_file(&path);
    let loaded = loaded.expect("load");
    assert_eq!(*loaded.shape(), shape);
    assert!(loaded.source_sha256().is_some());
    let reference = VisionTower::from_parts(parts).expect("tower");
    let values = shape.patch_values();
    let patches: Vec<f32> = (0..4 * 2 * values).map(wiggle).collect();
    assert_eq!(
        loaded.forward(4, 2, &patches).expect("loaded"),
        reference.forward(4, 2, &patches).expect("reference")
    );
}

#[test]
fn a_gguf_with_a_wrong_shape_is_refused_by_name() {
    // A file whose `mm.2` is 7 wide while its metadata says 6.
    let shape = tiny_shape(1);
    let path = std::env::temp_dir().join(format!(
        "tenta-vision-tower-{}-shape.gguf",
        std::process::id()
    ));
    let mut wrong = tiny_parts(shape);
    wrong.shape.output_width = 7;
    wrong.merger_down = matrix(shape.merged_width(), 7, 9);
    wrong.merger_down_bias = vector(7, 10);
    write_tiny_gguf(&wrong, &path);
    let bytes = std::fs::read(&path).expect("read");
    // Patch the u32 value of `clip.vision.projection_dim` (7) back to 6 so metadata and tensor
    // disagree.
    let key = b"clip.vision.projection_dim";
    let at = bytes
        .windows(key.len())
        .position(|w| w == key)
        .expect("key");
    let value_at = at + key.len() + 4;
    let mut patched = bytes.clone();
    patched[value_at..value_at + 4].copy_from_slice(&6u32.to_le_bytes());
    std::fs::write(&path, patched).expect("write");
    let loaded = VisionTower::load(&path);
    let _ = std::fs::remove_file(&path);
    match loaded {
        Err(VisionError::TensorShape { name, .. }) => assert_eq!(name, "mm.2.weight"),
        other => panic!("expected a shape refusal, got {other:?}"),
    }
}
