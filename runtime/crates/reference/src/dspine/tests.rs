// =============================================================================
// File: dspine/tests.rs
// Description: The DSpine reference's invariants: the anchor sender row is the TSV row, the walk is
//              the publisher's chain over the full table, the refined score is the table form, the
//              window and the block's causality, the bridge leaves row 0 alone, the loader's refusals,
//              and the published file's own facts (ignored; they read the 4 GB drafter).
// Example: cargo test -p tenta-reference dspine
// =============================================================================

use super::*;

/// A small drafter of the published form: two layers, both bridged.
fn small_shape() -> DSpineReferenceShape {
    DSpineReferenceShape {
        hidden: 16,
        intermediate: 24,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 4,
        block: 4,
        window: 6,
        code: 8,
        rank: 4,
        top_k: 4,
        vocabulary: 32,
        mask_token: 31,
        target_layers: vec![0, 2],
        bridge_layers: vec![0, 1],
        rope_base: 10_000.0,
        norm_epsilon: 1e-6,
        bridge_epsilon: 1e-6,
    }
}

/// Deterministic values in `[-scale, scale]` from a name, so every tensor differs.
fn values(name: &str, count: usize, scale: f32) -> Vec<f32> {
    let mut state = name.bytes().fold(0x9e37_79b9_u64, |hash, byte| {
        hash.rotate_left(7) ^ u64::from(byte)
    });
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

struct Tensors {
    terminal: f32,
    version: i64,
}

fn small_drafter(tensors: &Tensors) -> Result<DSpineReferenceDrafter, DSpineError> {
    let shape = small_shape();
    let code = shape.code;
    let read = |name: &str, dims: &[usize]| -> Result<Vec<f32>, DSpineError> {
        let count = dims.iter().product();
        Ok(match name {
            "selected_prefix_bridge.out.weight" => {
                let mut zeros = vec![0.0; count];
                zeros[3] = tensors.terminal;
                zeros
            }
            "selected_prefix_bridge.codebook" => {
                // Unit rows, as published.
                let mut rows = values(name, count, 1.0);
                for row in rows.chunks_exact_mut(code) {
                    let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    row.iter_mut().for_each(|x| *x /= norm);
                }
                rows
            }
            name if name.ends_with("norm.weight") => values(name, count, 0.2)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect(),
            _ => values(name, count, 0.5),
        })
    };
    let scalar = |_: &str| Ok(tensors.version);
    DSpineReferenceDrafter::assemble(shape, PlaneFormats::EXACT, &read, &scalar)
}

const GOOD: Tensors = Tensors {
    terminal: 0.0,
    version: 1,
};

fn vocabulary() -> TargetVocabulary {
    let shape = small_shape();
    let count = shape.vocabulary * shape.hidden;
    TargetVocabulary::new(
        shape.vocabulary,
        shape.hidden,
        values("embedding", count, 1.0),
        values("head", count, 1.0),
    )
    .expect("tables")
}

/// A context of `positions` positions of made-up features.
fn context(drafter: &DSpineReferenceDrafter, positions: usize) -> DSpineContext {
    let mut context = drafter.context();
    let width = drafter.shape().feature_width();
    drafter
        .append(
            &mut context,
            &values("features", positions * width, 1.0),
            positions,
        )
        .expect("appended");
    context
}

/// **The anchor row's packed sender is `TSV[anchor]`, at every bridged layer**: the bridge's row 0
/// carries `[G_p; A] √C codebook[anchor]`, the same for every layer because the gates are shared,
/// so an engine can be handed the row instead of holding the codebook.
#[test]
fn the_anchor_rows_packed_sender_is_the_tsv_row_at_every_layer() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let s = drafter.shape().clone();
    for anchor in [0_u32, 5, 30] {
        let sender = drafter.sender_row(anchor).expect("a row");
        for layer in 0..s.layers {
            let mut residual = values(&format!("rows{layer}"), s.block * s.hidden, 2.0);
            let (_, packed) = drafter
                .bridge_write(layer, &mut residual, anchor)
                .expect("a write");
            assert_eq!(
                &packed[s.rank..3 * s.rank],
                &sender[..],
                "anchor {anchor} layer {layer}"
            );
        }
    }
}

/// **The bridge leaves the anchor row alone and moves every other row** (row 0 has no
/// predecessor: its message is zero, `kernels/dspine.py:72,98`).
#[test]
fn a_bridge_write_leaves_row_zero_and_moves_the_others() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let s = drafter.shape().clone();
    let original = values("rows", s.block * s.hidden, 2.0);
    let mut residual = original.clone();
    let (last, _) = drafter.bridge_write(1, &mut residual, 3).expect("a write");
    assert_eq!(residual[..s.hidden], original[..s.hidden]);
    for row in 1..s.block {
        assert_ne!(
            residual[row * s.hidden..(row + 1) * s.hidden],
            original[row * s.hidden..(row + 1) * s.hidden],
            "row {row}"
        );
    }
    assert_eq!(last.raw, original);
    for (row, rms) in last.rms.iter().enumerate() {
        let rows = &original[row * s.hidden..(row + 1) * s.hidden];
        let mean = rows.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / s.hidden as f64;
        assert!((rms - mean.sqrt()).abs() < 1e-12);
    }
}

/// **The greedy walk is the publisher's chain over the full `K × K` table**: scoring every
/// candidate under every sender lane and walking from lane 0 gives the proposals the walk gave.
#[test]
fn the_walk_is_the_chain_over_the_whole_table() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let vocabulary = vocabulary();
    let context = context(&drafter, 9);
    for anchor in [2_u32, 17] {
        let draft = drafter
            .draft(&context, anchor, &vocabulary)
            .expect("a draft");
        assert_eq!(draft.proposals.len(), drafter.shape().block - 1);
        let mut table = Vec::new();
        for (row, candidates) in draft.candidates.iter().enumerate() {
            let senders: Vec<u32> = if row == 0 {
                vec![anchor; candidates.len()]
            } else {
                draft.candidates[row - 1].clone()
            };
            table.push(
                senders
                    .iter()
                    .map(|sender| {
                        drafter
                            .refined_scores(
                                &draft.last_write,
                                row + 1,
                                *sender,
                                candidates,
                                &vocabulary,
                            )
                            .expect("scores")
                    })
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(chain_of_table(&table, &draft.candidates), draft.proposals);
        for (row, candidates) in draft.candidates.iter().enumerate() {
            assert!(candidates.windows(2).all(|pair| pair[0] < pair[1]), "{row}");
            assert!(candidates.contains(&draft.proposals[row]));
        }
    }
}

/// **The refined score is the publisher's table form** `base[c] + rms · (M · TG[c])` with
/// `TG[c] = (E[c] ⊙ w_norm) · W_last` and `base[c] = E[c] · (w_norm ⊙ raw)`
/// (`kernels/dspine.py:247-275,323-347`), computed here in `f64` from the same weights.
#[test]
fn the_refined_score_is_the_publishers_table_form() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let vocabulary = vocabulary();
    let context = context(&drafter, 5);
    let s = drafter.shape().clone();
    let draft = drafter.draft(&context, 4, &vocabulary).expect("a draft");
    let write = &drafter.layers[s.layers - 1]
        .bridge
        .as_ref()
        .expect("bridged")
        .1;
    let row = 2;
    let sender = draft.proposals[row - 2];
    let candidates = &draft.candidates[row - 1];
    let scores = drafter
        .refined_scores(&draft.last_write, row, sender, candidates, &vocabulary)
        .expect("scores");
    let tsv = drafter.sender_row(sender).expect("a row");
    let query = &draft.last_write.query[row * s.rank..(row + 1) * s.rank];
    let message: Vec<f64> = (0..s.rank)
        .map(|r| {
            sigmoid(f64::from(query[r]) + f64::from(tsv[r]) + f64::from(drafter.gate_bias[r]))
                * f64::from(tsv[s.rank + r])
        })
        .collect();
    let raw = &draft.last_write.raw[row * s.hidden..(row + 1) * s.hidden];
    for (candidate, score) in candidates.iter().zip(&scores) {
        let head = vocabulary.head.row(*candidate as usize);
        let base: f64 = (0..s.hidden)
            .map(|h| f64::from(head[h]) * f64::from(drafter.output_norm[h]) * f64::from(raw[h]))
            .sum();
        let tg: Vec<f64> = (0..s.rank)
            .map(|r| {
                (0..s.hidden)
                    .map(|h| {
                        f64::from(head[h])
                            * f64::from(drafter.output_norm[h])
                            * f64::from(write.row(h)[r])
                    })
                    .sum()
            })
            .collect();
        let table = base
            + draft.last_write.rms[row] * message.iter().zip(&tg).map(|(m, t)| m * t).sum::<f64>();
        assert!(
            (table - score).abs() <= 1e-4 * table.abs().max(1.0),
            "{candidate}: {table} against {score}"
        );
    }
}

/// **The window and the block's causality**: a context position no block row can reach changes
/// nothing; the oldest position row 0 reaches changes row 0; a block row never depends on a later
/// one (the anchor's row is the same whatever the mask token is).
#[test]
fn the_window_and_the_blocks_causality_hold() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let vocabulary = vocabulary();
    let s = drafter.shape().clone();
    let positions = 12;
    let width = s.feature_width();
    let features = values("features", positions * width, 1.0);
    let draft_with = |features: &[f32]| {
        let mut context = drafter.context();
        drafter
            .append(&mut context, features, positions)
            .expect("appended");
        drafter.draft(&context, 9, &vocabulary).expect("a draft")
    };
    let base = draft_with(&features);
    // Row 0 at position 12 reaches back to 12 + 1 - 6 = 7: positions 0..7 are out of every row's reach.
    let mut hidden = features.clone();
    hidden[3 * width..4 * width]
        .iter_mut()
        .for_each(|x| *x = -*x);
    assert_eq!(draft_with(&hidden), base);
    let mut seen = features.clone();
    seen[7 * width..8 * width].iter_mut().for_each(|x| *x = -*x);
    let moved = draft_with(&seen);
    assert_ne!(moved.normed[..s.hidden], base.normed[..s.hidden]);
    // Row 1 reaches back to 8, so position 7 moves row 0 alone in the first layer; its effect on
    // later rows comes only through the bridge and later layers. The anchor row ignores the mask:
    let mut other = drafter.clone();
    other.shape.mask_token = 30;
    let mut context = drafter.context();
    drafter
        .append(&mut context, &features, positions)
        .expect("appended");
    let (normed, _) = other.forward(&context, 9, &vocabulary).expect("a forward");
    assert_eq!(normed[..s.hidden], base.normed[..s.hidden]);
    assert_ne!(normed[s.hidden..], base.normed[s.hidden..]);
}

/// **A truncated context drafts as a context that never held the dropped positions.**
#[test]
fn a_truncated_context_is_the_shorter_context() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let vocabulary = vocabulary();
    let width = drafter.shape().feature_width();
    let features = values("features", 10 * width, 1.0);
    let mut long = drafter.context();
    drafter.append(&mut long, &features, 10).expect("appended");
    drafter.truncate(&mut long, 6);
    let mut short = drafter.context();
    drafter
        .append(&mut short, &features[..6 * width], 6)
        .expect("appended");
    assert_eq!(long.positions(), 6);
    assert_eq!(
        drafter.draft(&long, 1, &vocabulary).expect("a draft"),
        drafter.draft(&short, 1, &vocabulary).expect("a draft")
    );
}

/// **The loader's refusals**: a nonzero terminal projection and a version that is not 1.
#[test]
fn a_terminal_projection_or_a_version_the_drafter_lacks_is_refused() {
    let reason = small_drafter(&Tensors {
        terminal: 0.5,
        version: 1,
    })
    .expect_err("refused")
    .to_string();
    assert!(reason.contains("out.weight is not all zero"), "{reason}");
    let reason = small_drafter(&Tensors {
        terminal: 0.0,
        version: 2,
    })
    .expect_err("refused")
    .to_string();
    assert!(reason.contains("version 1"), "{reason}");
}

/// **The candidates are the `top_k` largest, ascending by id, a tie at the cut to the lower id.**
#[test]
fn the_candidates_are_the_largest_ascending_by_id() {
    let drafter = small_drafter(&GOOD).expect("assembled");
    let mut logits = vec![0.0_f32; 32];
    logits[20] = 5.0;
    logits[3] = 4.0;
    logits[9] = 3.0;
    logits[11] = 2.0;
    logits[12] = 2.0;
    assert_eq!(drafter.candidates_of(&logits), [3, 9, 11, 20]);
}

/// **The quantized formats round as they say**: E4M3 holds its own values and caps at 448, a tie
/// goes to the even code; `Q8_0` and MXFP4 move a weight by at most half a step of its block.
#[test]
fn the_measured_formats_round_as_they_say() {
    let table = e4m3_positive();
    assert_eq!(table.len(), 126);
    assert_eq!(table.last(), Some(&448.0));
    for value in &table {
        assert_eq!(round_e4m3(*value, &table), *value);
        assert_eq!(round_e4m3(-*value, &table), -*value);
    }
    // 1.0 (code 0x38) and 1.125 (0x39): the midpoint goes to the even code.
    assert_eq!(round_e4m3(1.0625, &table), 1.0);
    assert_eq!(round_e4m3(1000.0, &table), 448.0);
    let original = values("plane", 256 * 64, 1.0);
    for format in [
        PlaneFormat::Q8_0,
        PlaneFormat::Fp8E4m3Block128,
        PlaneFormat::Mxfp4,
    ] {
        let rounded = Matrix::new(256, 64, original.clone())
            .quantize(format, false)
            .expect("rounded");
        let largest = original
            .iter()
            .zip(rounded.values())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let bound = match format {
            PlaneFormat::Q8_0 => 1.0 / 127.0,
            PlaneFormat::Fp8E4m3Block128 => 1.0 / 16.0,
            _ => 1.0,
        };
        assert!(largest > 0.0 && largest <= bound, "{format:?}: {largest}");
    }
}

/// The published drafter's directory on the card machine.
fn published_file() -> &'static str {
    tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16")
}

/// **The published drafter's facts** (`tencent/Qwen3.8-27B-DSpine-b16` at `ea909c0f5fab`): it loads
/// (its terminal projection all zero, every version 1), its shape is the design note's, every
/// codebook row has unit length (to its BF16 rounding), and the anchor's packed sender is the TSV
/// row at every layer.
#[test]
#[ignore = "reads the 4 GB published drafter from the card machine's drafter cache"]
fn the_published_drafters_invariants_hold() {
    let drafter = DSpineReferenceDrafter::load(Path::new(published_file()), PlaneFormats::EXACT)
        .expect("loads");
    let s = drafter.shape().clone();
    assert_eq!(
        (
            s.hidden, s.layers, s.block, s.window, s.code, s.rank, s.top_k
        ),
        (5120, 5, 16, 8192, 1024, 512, 16)
    );
    assert_eq!(s.target_layers, [1, 16, 31, 46, 61]);
    assert_eq!(s.bridge_layers, [0, 1, 2, 3, 4]);
    let largest = drafter
        .codebook()
        .values()
        .chunks_exact(s.code)
        .map(|row| {
            (row.iter()
                .map(|x| f64::from(*x).powi(2))
                .sum::<f64>()
                .sqrt()
                - 1.0)
                .abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        largest < 5e-3,
        "a codebook row is {largest} from unit length"
    );
    for anchor in [0_u32, 248_046, 248_070, 100_000] {
        let sender = drafter.sender_row(anchor).expect("a row");
        for layer in 0..s.layers {
            let mut residual = values(&format!("rows{layer}"), s.block * s.hidden, 4.0);
            let (_, packed) = drafter
                .bridge_write(layer, &mut residual, anchor)
                .expect("a write");
            assert_eq!(&packed[s.rank..3 * s.rank], &sender[..]);
        }
    }
}
