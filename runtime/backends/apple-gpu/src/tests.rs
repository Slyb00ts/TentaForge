// =============================================================================
// File: tests.rs
// Description: Platform-independent tests: availability, capabilities and kernel shape refusals.
// Example: cargo test -p tenta-backend-apple-gpu
// =============================================================================

use crate::error::MetalError;
use crate::shape::EncoderAttentionShape;
use crate::shape::{
    AppendShape, AttentionShape, BlockFormat, ConvShape, DeltaShape, ElementwiseShape, GatherShape,
    GemmShape, GemvShape, L2NormShape, MAX_INDEXED_ELEMENTS, PickRecord, PickShape, RmsNormShape,
    RotaryPairing, RotaryShape, fill_elements,
};
use crate::{BACKEND_AVAILABLE, CAPABILITIES_IMPLEMENTED};

#[test]
fn encoder_attention_shape_names_its_tiles_and_bounds_its_rows() {
    // 1025 query rows of one input are seventeen tiles of 64 rows or fewer.
    let shape = EncoderAttentionShape::new(4, 1, 512, 1025, 17, 1025, None, 1.0).unwrap();
    assert_eq!(shape.query_bytes(), 1025 * 4 * 512 * 4);
    assert_eq!(shape.tile_bytes(), 17 * 5 * 4);
    assert!(EncoderAttentionShape::new(4, 1, 512, 0, 1, 1, None, 1.0).is_err());
    assert!(EncoderAttentionShape::new(4, 1, 512, 17, 0, 17, None, 1.0).is_err());
    assert!(EncoderAttentionShape::new(4, 3, 256, 17, 1, 17, Some(512), 1.0).is_err());
    assert!(EncoderAttentionShape::new(4, 1, 513, 17, 1, 17, None, 1.0).is_err());
    assert!(EncoderAttentionShape::new(4, 1, 512, u32::MAX, u32::MAX, 17, None, 1.0).is_err());
    assert!(EncoderAttentionShape::new(4, 1, 512, 17, 1, 17, None, f32::NAN).is_err());
}

#[test]
fn availability_matches_the_target_configuration() {
    assert_eq!(
        BACKEND_AVAILABLE,
        cfg!(all(
            feature = "apple-gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        ))
    );
}

#[test]
fn an_unregistered_backend_declares_no_capabilities() {
    assert!(!std::hint::black_box(CAPABILITIES_IMPLEMENTED));
}

fn refused_kernel(result: Result<impl std::fmt::Debug, MetalError>) -> &'static str {
    match result {
        Err(MetalError::InvalidShape { kernel, .. }) => kernel,
        other => panic!("expected a shape refusal, got {other:?}"),
    }
}

#[test]
fn a_q4_k_shape_is_whole_blocks_and_nonempty() {
    let shape = GemvShape::new(BlockFormat::Q4K, 17_408, 5_120).expect("a Qwen FFN shape");
    assert_eq!(shape.blocks_per_row(), 20);
    assert_eq!(shape.weight_bytes(), 17_408 * 20 * 144);
    assert_eq!(shape.input_bytes(), 5_120 * 4);
    assert_eq!(shape.output_bytes(), 17_408 * 4);

    assert_eq!(
        refused_kernel(GemvShape::new(BlockFormat::Q4K, 0, 256)),
        "q4_k_product"
    );
    assert_eq!(
        refused_kernel(GemvShape::new(BlockFormat::Q4K, 4, 0)),
        "q4_k_product"
    );
    assert_eq!(
        refused_kernel(GemvShape::new(BlockFormat::Q4K, 4, 255)),
        "q4_k_product"
    );
    assert_eq!(
        refused_kernel(GemvShape::new(BlockFormat::Q4K, 4, 257)),
        "q4_k_product"
    );
}

#[test]
fn an_rms_norm_shape_needs_rows_columns_and_a_positive_epsilon() {
    let shape = RmsNormShape::new(3, 5_120, 1e-6).expect("three Qwen rows");
    assert_eq!(shape.matrix_bytes(), 3 * 5_120 * 4);
    assert_eq!(shape.weight_bytes(), 5_120 * 4);

    for (rows, columns, epsilon) in [
        (0, 8, 1e-6),
        (1, 0, 1e-6),
        (1, 8, 0.0),
        (1, 8, -1e-6),
        (1, 8, f32::NAN),
        (1, 8, f32::INFINITY),
    ] {
        assert_eq!(
            refused_kernel(RmsNormShape::new(rows, columns, epsilon)),
            "rms_norm_f32"
        );
    }
}

#[test]
fn a_fill_covers_whole_u32s_only() {
    assert_eq!(fill_elements(4096), Ok(1024));
    assert_eq!(refused_kernel(fill_elements(4097)), "fill_u32");
}

#[test]
fn a_gemv_shape_follows_its_block_format() {
    let q6 = GemvShape::new(BlockFormat::Q6K, 248_320, 5_120).expect("a Qwen output head");
    assert_eq!(q6.weight_bytes(), 248_320 * 20 * 210);
    let q8 = GemvShape::new(BlockFormat::Q80, 3, 96).expect("three Q8_0 blocks a row");
    assert_eq!(q8.blocks_per_row(), 3);
    assert_eq!(q8.weight_bytes(), 3 * 3 * 34);
    assert_eq!(
        refused_kernel(GemvShape::new(BlockFormat::Q6K, 1, 128)),
        "q6_k_product"
    );
    assert_eq!(
        refused_kernel(GemvShape::new(BlockFormat::Q80, 1, 48)),
        "q8_0_product"
    );
}

#[test]
fn shapes_refuse_what_their_kernels_cannot_compute() {
    assert_eq!(refused_kernel(ElementwiseShape::new(0)), "elementwise");
    assert_eq!(
        refused_kernel(PickShape::new(0, 3, PickRecord::Whole)),
        "pick_rows_f32"
    );
    assert_eq!(
        refused_kernel(PickShape::new(1, 0, PickRecord::Token)),
        "pick_rows_f32"
    );
    for (rows, heads, width, rotary) in [
        (0, 1, 8, 8),
        (1, 0, 8, 8),
        (1, 1, 8, 0),
        (1, 1, 8, 7),
        (1, 1, 8, 10),
    ] {
        assert_eq!(
            refused_kernel(RotaryShape::new(
                rows,
                heads,
                width,
                rotary,
                RotaryPairing::Split
            )),
            "rotary_f32"
        );
    }
    for (query, kv, width, tokens) in [(0, 1, 8, 1), (4, 3, 8, 1), (4, 2, 257, 1), (4, 2, 8, 0)] {
        assert_eq!(
            refused_kernel(AttentionShape::new(query, kv, width, tokens, 0, 0.125)),
            "attention_f32"
        );
    }
    for scale in [0.0, -0.125, f32::NAN, f32::INFINITY] {
        assert_eq!(
            refused_kernel(AttentionShape::new(4, 2, 8, 1, 0, scale)),
            "attention_f32"
        );
    }
    assert_eq!(
        refused_kernel(AttentionShape::new(4, 2, 8, 2, u32::MAX - 1, 0.125)),
        "attention_f32"
    );
    assert_eq!(refused_kernel(AppendShape::new(0, 0, 1)), "kv_append_f32");
    assert_eq!(
        refused_kernel(AppendShape::new(8, u32::MAX, 1)),
        "kv_append_f32"
    );
    assert_eq!(refused_kernel(L2NormShape::new(1, 8, 0.0)), "l2_norm_f32");
    assert_eq!(
        refused_kernel(ConvShape::new(1, u32::MAX - 100, 4)),
        "causal_conv_silu_f32"
    );
    for kernel in [0, 1, 9] {
        assert_eq!(
            refused_kernel(ConvShape::new(1, 8, kernel)),
            "causal_conv_silu_f32"
        );
    }
    assert_eq!(
        refused_kernel(DeltaShape::new(1, 1, 1, 129, 0.1)),
        "gated_delta_f32"
    );
    assert_eq!(
        refused_kernel(DeltaShape::new(1, 1, 1, 128, 0.0)),
        "gated_delta_f32"
    );
    let delta = DeltaShape::new(2, 16, 48, 128, 0.088).expect("the Qwen 3.8 recurrence");
    assert_eq!(delta.channels(), 10_240);
    assert_eq!(delta.state_bytes(), 48 * 128 * 128 * 4);
    let append = AppendShape::new(4 * 256, 70_000, 3).expect("three rows past 70,000");
    assert_eq!(append.first_element(), 70_000 * 1_024);
    assert!(ElementwiseShape::new(MAX_INDEXED_ELEMENTS).is_ok());
    assert_eq!(
        refused_kernel(ElementwiseShape::new(MAX_INDEXED_ELEMENTS + 1)),
        "elementwise"
    );
    assert_eq!(
        refused_kernel(ElementwiseShape::new(u32::MAX - 4_000)),
        "elementwise"
    );
    assert_eq!(
        refused_kernel(PickShape::new(1, u32::MAX, PickRecord::Whole)),
        "pick_rows_f32"
    );
    assert_eq!(
        refused_kernel(RotaryShape::new(
            1 << 16,
            1 << 8,
            512,
            512,
            RotaryPairing::Split
        )),
        "rotary_f32"
    );
    assert_eq!(
        refused_kernel(GatherShape::new(BlockFormat::Q80, 10, 32, 1)),
        "rows_f32"
    );
    assert_eq!(
        refused_kernel(GatherShape::new(BlockFormat::Q4K, 10, 256, 0)),
        "rows_f32"
    );
    assert_eq!(
        refused_kernel(GatherShape::new(BlockFormat::Q4K, 10, 100, 1)),
        "rows_f32"
    );
    let shape = RotaryShape::new(2, 1, 8, 8, RotaryPairing::Split).expect("a shape");
    assert_eq!(refused_kernel(shape.table(10_000.0, &[0])), "rotary_f32");
    assert_eq!(refused_kernel(shape.table(0.0, &[0, 1])), "rotary_f32");
}

/// **Three equal ids a row are the plain table; the streams split the pairs 11, 11, 10.** A row
/// whose ids are `[7, 20, 30]` turns pair 0 by 7, pair 1 by 20, pair 2 by 30, pair 3 by 7 again and
/// every pair past the sections (30, 31) by `t`/`row` as `imrope_stream` places them.
///
/// **Mutation caught:** a stream order of `[t, col, row]`, a table that turns every pair by `t`.
#[test]
fn the_imrope_table_takes_each_pair_from_its_stream() {
    let shape = RotaryShape::new(2, 1, 64, 64, RotaryPairing::Split).expect("a shape");
    let plain = shape.table(10_000.0, &[5, 9]).expect("plain");
    assert_eq!(
        shape.table_ids(10_000.0, &[[5; 3], [9; 3]]).expect("ids"),
        plain,
        "equal ids are the plain rotary"
    );
    let ids = shape
        .table_ids(10_000.0, &[[7, 20, 30], [1, 1, 1]])
        .expect("ids");
    for (pair, want) in [(0_u32, 7_u32), (1, 20), (2, 30), (3, 7), (31, 20)] {
        let frequency = 10_000.0_f32.powf(-((2 * pair) as f32) / 64.0);
        let (sin, cos) = (want as f32 * frequency).sin_cos();
        assert_eq!(
            &ids[pair as usize * 2..pair as usize * 2 + 2],
            &[cos, sin],
            "pair {pair}"
        );
    }
    assert!(shape.table_ids(10_000.0, &[[0; 3]]).is_err());
}

/// The table is the reference's own arithmetic: applying it on the CPU reproduces
/// `tenta_reference::qwen::rotate_head` and `rotary_interleaved` bit for bit, at positions where a
/// different frequency or angle formula would show.
#[test]
fn the_rotary_table_is_the_references_arithmetic() {
    let head: Vec<f32> = (0..256).map(|index| (index as f32 * 0.37).sin()).collect();
    for (rotary_width, base) in [(64u32, 10_000_000.0f32), (256, 10_000.0)] {
        let positions = [0u32, 1, 4_095, 262_143];
        let split = RotaryShape::new(4, 1, 256, rotary_width, RotaryPairing::Split).expect("split");
        let table = split.table(base, &positions).expect("a table");
        for (row, position) in positions.iter().enumerate() {
            let mut expected = head.clone();
            tenta_reference::qwen::rotate_head(
                &mut expected,
                *position as usize,
                rotary_width as usize,
                base,
            );
            let pairs = rotary_width as usize / 2;
            let mut rotated = head.clone();
            for pair in 0..pairs {
                let (cos, sin) = (
                    table[(row * pairs + pair) * 2],
                    table[(row * pairs + pair) * 2 + 1],
                );
                let (low, high) = (head[pair], head[pair + pairs]);
                rotated[pair] = low * cos - high * sin;
                rotated[pair + pairs] = low * sin + high * cos;
            }
            assert_eq!(
                rotated, expected,
                "split, position {position}, width {rotary_width}"
            );
        }
    }
    let adjacent = RotaryShape::new(2, 1, 128, 128, RotaryPairing::Adjacent).expect("adjacent");
    let positions = [3u32, 16_383];
    let table = adjacent.table(10_000.0, &positions).expect("a table");
    for (row, position) in positions.iter().enumerate() {
        let expected = tenta_reference::rotary_interleaved(&head[..128], *position, 10_000.0)
            .expect("reference");
        let rotated: Vec<f32> = head[..128]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(pair, values)| {
                let (cos, sin) = (
                    table[(row * 64 + pair) * 2],
                    table[(row * 64 + pair) * 2 + 1],
                );
                [
                    values[0] * cos - values[1] * sin,
                    values[0] * sin + values[1] * cos,
                ]
            })
            .collect();
        assert_eq!(rotated, expected, "adjacent, position {position}");
    }
}

/// The kernel's 64-bit offset cannot be exercised on a 16 GB machine; the words the host packs
/// for it can, here on every platform.
#[test]
fn the_append_offset_is_packed_as_two_words() {
    // 5,000,000 rows of 1,024 elements: element 5,120,000,000, which is 2^32 + 825,032,704.
    let shape = AppendShape::new(1_024, 5_000_000, 3).expect("rows past 2^32 elements");
    assert_eq!(shape.words(), [3_072, 825_032_704, 1]);
}

#[test]
fn a_gemm_shape_follows_its_block_format_and_refuses_what_it_cannot_index() {
    let q8 = GemmShape::new(BlockFormat::Q80, 7, 9, 32).expect("one Q8_0 block a row");
    assert_eq!(q8.input_bytes(), 7 * 32 * 4);
    assert_eq!(q8.output_bytes(), 7 * 9 * 4);
    assert!(GemmShape::new(BlockFormat::Q6K, 1, 1, 256).is_ok());
    for (format, tokens, rows, columns) in [
        (BlockFormat::Q80, 1, 1, 48),
        (BlockFormat::Q4K, 1, 1, 32),
        (BlockFormat::Q80, 0, 1, 32),
        (BlockFormat::Q80, 1, 0, 32),
        (BlockFormat::Q80, 1, MAX_INDEXED_ELEMENTS + 1, 32),
        (BlockFormat::Q80, MAX_INDEXED_ELEMENTS + 1, 1, 32),
    ] {
        assert_eq!(
            refused_kernel(GemmShape::new(format, tokens, rows, columns)),
            "matrix_product",
            "{format:?} {tokens}x{rows}x{columns}"
        );
    }
}

/// **A paged cache's shape and its table check, as values**: empty and overflowing caches are
/// refused; a table is read for exactly `ceil(positions / block)` entries, each below the block
/// count; a short table and an out-of-range entry are refused; the append's positions add up.
///
/// **Mutation.** Let `admit_table` accept an entry equal to the block count, or read one entry
/// fewer than the positions need: this fails.
#[test]
fn a_paged_cache_checks_its_table() {
    use crate::shape::{KvPaging, PagedAppendShape};
    for (row, block, blocks) in [(0u32, 16u32, 4u32), (1024, 0, 4), (1024, 16, 0)] {
        assert!(
            KvPaging::new(row, block, blocks).is_err(),
            "{row} {block} {blocks}"
        );
    }
    assert!(
        KvPaging::new(u32::MAX, u32::MAX, u32::MAX).is_err(),
        "overflows u64"
    );
    let paging = KvPaging::new(1024, 16, 4).expect("a paging");
    assert_eq!(paging.key_cache_bytes(), 1024 * 16 * 4 * 2);
    assert_eq!(paging.table_entries(1), 1);
    assert_eq!(paging.table_entries(16), 1);
    assert_eq!(paging.table_entries(17), 2);
    let table = |entries: &[u32]| -> Vec<u8> {
        entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect()
    };
    assert!(paging.admit_table(&table(&[3, 0]), 32).is_ok());
    assert!(
        paging.admit_table(&table(&[3, 0, 99]), 32).is_ok(),
        "an entry past the positions is not read"
    );
    assert!(
        paging.admit_table(&table(&[3, 4]), 32).is_err(),
        "block 4 of 4"
    );
    assert!(
        paging.admit_table(&table(&[3]), 17).is_err(),
        "one entry short"
    );
    let append = PagedAppendShape::new(paging, 15, 2).expect("a shape");
    assert_eq!(
        (append.positions(), append.count(), append.source_bytes()),
        (17, 2048, 8192)
    );
    assert!(PagedAppendShape::new(paging, 0, 0).is_err());
    assert!(PagedAppendShape::new(paging, u32::MAX, 1).is_err());
}

/// **The strided and grouped norms and the gate check their geometry, as values**: a stride
/// shorter than a row, rows that are not whole groups, a group longer than its stride and a gate
/// stride shorter than a row are refused; the byte extents end at the last row.
///
/// **Mutation.** Compute a strided input's bytes as `rows * stride` or a grouped norm's as
/// `rows * width`: the extents change and this fails.
#[test]
fn strided_rows_and_the_gate_check_their_geometry() {
    use crate::shape::GateShape;
    let norm = RmsNormShape::new(3, 256, 1e-6).expect("a shape");
    assert_eq!(norm.input_bytes(), 3 * 256 * 4);
    let strided = norm.with_input_stride(512).expect("a stride");
    assert_eq!(strided.input_bytes(), (2 * 512 + 256) * 4);
    assert_eq!(strided.matrix_bytes(), 3 * 256 * 4);
    assert!(norm.with_input_stride(255).is_err());

    let l2 = L2NormShape::new(32, 128, 1e-6).expect("a shape");
    assert_eq!(l2.bytes(), 32 * 128 * 4);
    let grouped = l2.grouped(16, 10_240).expect("groups");
    assert_eq!(grouped.bytes(), (10_240 + 16 * 128) * 4);
    assert!(l2.grouped(5, 10_240).is_err());
    assert!(l2.grouped(16, 16 * 128 - 1).is_err());
    assert!(l2.grouped(0, 10_240).is_err());

    let gate = GateShape::new(4, 256, 512).expect("a shape");
    assert_eq!((gate.count(), gate.value_bytes()), (1024, 4096));
    assert_eq!(gate.gate_bytes(), (3 * 512 + 256) * 4);
    assert!(GateShape::new(4, 256, 255).is_err());
    assert!(GateShape::new(0, 256, 512).is_err());
}
