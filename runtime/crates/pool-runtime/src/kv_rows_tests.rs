// =============================================================================
// File: kv_rows_tests.rs
// Description: Tests of the pool's per-layer row layout: `KvRows` of every registered shape answers the figures the old rule priced (captured before slice 4's edit, Gemma 4 E2B's honest ones beside them) and no shape but kind 16's carries a layout, E2B's rows and its shared layers at their producers' places, and the refusals.
// Example: cargo test -p tenta-pool-runtime kv_rows
// =============================================================================

use super::{KvRows, RowPlace, closed_gemma4};
use tenta_cache::kv_extents::budget_range_blocks;
use tenta_core_types::{AttentionWidths, KvLayout, ModelShape};

/// The positions of a pool block on every backend's row, and an `f16` element.
const ROW_BLOCK_POSITIONS: u64 = 16;
const HALF: u64 = 2;
/// The budget the priced pool is cut from.
const BUDGET: u64 = 8 << 30;

/// **`KvRows` answers every registered shape the figures the old rule priced, and E2B its honest ones** (ADR-0016
/// amendment of 2026-12-02, slice 4): its pool rows, its row width, its key and value bytes a position, a row's block
/// bytes a side, and the blocks an 8 GiB budget backs (`budget_range_blocks`). The figures were captured before the
/// edit from the old rule (`attention_layers` rows of `kv_elements`); Gemma 4 E2B's are its honest ones, where the old
/// rule priced 35 rows of 512 (71,680 bytes a position, 7,489 blocks).
///
/// **What this holds and what it does not.** It holds `KvRows`, which only the CPU oracle reads today. The backends'
/// pricing roads (AMD's and the Apple GPU's `kv_block_bytes`, NVIDIA's `engine_shape`, `kv_budget`, `POOL_ONE_BUDGET`,
/// the stores, the prefix cache) read no layout; what keeps them unchanged is that no shape but kind 16's carries one,
/// which this test asserts for every registered shape (and `tenta-model-formats`' `read_shape` holds for a file's
/// shape), and that every placement word refuses a Gemma 4 shape by name until its slice adopts `KvRows`.
///
/// **Mutation caught:** a shape's rows counted over every layer (the hybrids' rise), a row width other than the
/// widest owning layer's, E2B's sliding layers given a row each (15 rows), or a layout on a shape of another kind.
#[test]
fn kv_rows_answer_the_old_rule_for_every_registered_shape_and_e2b_honestly() {
    // (name, rows, row elements, bytes a position (both sides), a row's block bytes a side, blocks under 8 GiB)
    let expected: [(&str, usize, usize, u64, u64, usize); 20] = [
        ("bielik-7b", 40, 1024, 163_840, 32_768, 3_276),
        ("bielik-11b", 50, 1024, 204_800, 32_768, 2_621),
        ("qwen38-27b-mixed", 16, 1024, 65_536, 32_768, 8_192),
        ("jina-v5-small", 28, 1024, 114_688, 32_768, 4_681),
        ("qwen3-reranker-0.6b", 28, 1024, 114_688, 32_768, 4_681),
        ("jina-v5-small-mlx", 28, 1024, 114_688, 32_768, 4_681),
        ("jina-reranker-v3", 28, 1024, 114_688, 32_768, 4_681),
        ("qwen3-reranker-4b", 36, 1024, 147_456, 32_768, 3_640),
        ("qwen35-0.8b", 6, 512, 12_288, 16_384, 43_690),
        ("qwen35-4b", 8, 1024, 32_768, 32_768, 16_384),
        ("qwen38-27b", 16, 1024, 65_536, 32_768, 8_192),
        ("llama-bidirectional-1b", 16, 512, 32_768, 16_384, 16_384),
        ("embeddinggemma2", 24, 512, 49_152, 16_384, 10_922),
        ("olmoe-1b-7b", 16, 2048, 131_072, 65_536, 4_096),
        ("qwen3-asr-1.7b", 28, 1024, 114_688, 32_768, 4_681),
        ("qwen38-flash-next", 12, 512, 24_576, 16_384, 21_845),
        // 9 rows of 512: 4,608 elements a position, 18,432 bytes (the old rule: 71,680)
        ("gemma4-e2b", 9, 512, 18_432, 16_384, 29_127),
        // 16 rows of 1,024: each run of five sliding layers (2 x 256) takes three rows, the third half empty, each full
        // layer (2 x 512) one; 65,536 bytes a position where its 14,336 elements need 57,344
        ("gemma4-e4b", 16, 1024, 65_536, 32_768, 8_192),
        // 48 rows of 2,048: a sliding layer (8 x 256) fills a row, a full layer (1 x 512) takes a quarter of one; 393,216
        // bytes a position where its 86,016 elements need 344,064
        ("gemma4-12b", 48, 2048, 393_216, 65_536, 1_365),
        // 60 rows of 4,096: a sliding layer (16 x 256) fills a row, a full layer (4 x 512) half of one; 983,040 bytes a
        // position where its 225,280 elements need 901,120
        ("gemma4-31b", 60, 4096, 983_040, 131_072, 546),
    ];
    let shapes = tenta_execution_artifact::registered_shapes().expect("the registered shapes");
    assert_eq!(shapes.len(), expected.len(), "a registered shape untested");
    for ((name, shape), (want, rows, row, position, block, pool)) in shapes.iter().zip(expected) {
        assert_eq!(*name, want);
        let layout = KvRows::of(shape).expect(name);
        let block_bytes = layout.block_bytes(ROW_BLOCK_POSITIONS, HALF).expect(name);
        let got = (
            layout.rows(),
            layout.row_elements(),
            layout.elements_per_position() as u64 * 2 * HALF,
            block_bytes,
            budget_range_blocks(BUDGET, layout.rows(), [block_bytes, block_bytes], 1 << 20),
        );
        assert_eq!(got, (rows, row, position, block, pool), "{name}");
        // only kind 16 states a layout: every other shape reaches the pricing roads as it did before slice 4
        assert_eq!(
            shape.kv_layout.is_some(),
            name.starts_with("gemma4-"),
            "{name}"
        );
        // the shape's own count agrees with the rows wherever no layer is packed beside another
        if shape.kv_layout.is_none() {
            assert_eq!(
                shape.kv_elements_per_position(),
                layout.elements_per_position(),
                "{name}"
            );
            assert_eq!(shape.kv_layers(), layout.rows(), "{name}");
        }
    }
}

/// **E2B's rows: its sliding layers two a row, its full layers a row each, its shared layers at their producers'
/// places.** Layers 0 to 3 fill rows 0 and 1, layer 4 (full) row 2, and so on to layer 14 (full) in row 8; layer 15 on
/// reads the place of layer 13 (sliding, row 7 at 256) or of layer 14 (full, row 8 at 0), and owns none.
///
/// **Mutation caught:** a shared layer given a row of its own, or mapped to a layer other than its producer.
#[test]
fn e2b_packs_its_owning_layers_and_maps_its_shared_layers_to_their_producers() {
    let (shape, block) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(0);
    let rows = KvRows::of(&shape).expect("E2B's rows");
    assert_eq!((rows.rows(), rows.row_elements()), (9, 512));
    assert_eq!(shape.kv_layers(), 15);
    assert_eq!(shape.kv_elements_per_position(), 4_608);
    let place = |row, offset, width| Some(RowPlace { row, offset, width });
    assert_eq!(rows.place(0), place(0, 0, 256));
    assert_eq!(rows.place(1), place(0, 256, 256));
    assert_eq!(rows.place(3), place(1, 256, 256));
    assert_eq!(rows.place(4), place(2, 0, 512));
    assert_eq!(rows.place(13), place(7, 256, 256));
    assert_eq!(rows.place(14), place(8, 0, 512));
    for (layer, row) in block.layers.iter().enumerate() {
        assert_eq!(
            rows.place(layer),
            rows.place(row.producer as usize),
            "layer {layer} reads its producer's place"
        );
    }
    // no two owning layers share elements of a row
    let mut taken = vec![[false; 512]; rows.rows()];
    for layer in 0..block.owning_layers() as usize {
        let it = rows.place(layer).expect("an owning layer's place");
        for element in &mut taken[it.row][it.offset..it.offset + it.width] {
            assert!(!*element, "layer {layer} overlaps");
            *element = true;
        }
    }
    assert!(
        taken.iter().flatten().all(|element| *element),
        "no row left half empty"
    );
    assert_eq!(rows.place(35), None);
}

/// **E4B's rows** (slice 9): each run of five sliding layers (two heads of 256, 512 elements) takes rows two a row, the
/// fifth alone in a half-empty row, and each full layer (two heads of 512) a row of 1,024; the shared layers read layer
/// 22's place (sliding, the fifth of its run, row 14 at 0) or layer 23's (full, row 15).
///
/// **Mutation caught:** a shared layer given a row of its own, or mapped to a layer other than its producer.
#[test]
fn e4b_packs_its_owning_layers_and_maps_its_shared_layers_to_their_producers() {
    let (shape, block) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(1);
    let rows = KvRows::of(&shape).expect("E4B's rows");
    assert_eq!((rows.rows(), rows.row_elements()), (16, 1024));
    assert_eq!(shape.kv_layers(), 24);
    let place = |row, offset, width| Some(RowPlace { row, offset, width });
    assert_eq!(rows.place(0), place(0, 0, 512));
    assert_eq!(rows.place(1), place(0, 512, 512));
    assert_eq!(rows.place(4), place(2, 0, 512));
    assert_eq!(rows.place(5), place(3, 0, 1024));
    assert_eq!(rows.place(22), place(14, 0, 512));
    assert_eq!(rows.place(23), place(15, 0, 1024));
    for (layer, row) in block.layers.iter().enumerate() {
        assert_eq!(
            rows.place(layer),
            rows.place(row.producer as usize),
            "{layer}"
        );
    }
    assert_eq!(rows.place(42), None);
}

/// **A layout that leaves a row's tail unfilled says so in its price**: three owning layers of 256, 512 and 256 take
/// three rows (the 512 opens a row, the last 256 its own), never a place that crosses a row's end.
#[test]
fn a_layer_that_does_not_fit_opens_the_next_row() {
    let narrow = AttentionWidths {
        kv_elements: 256,
        head_dim: 256,
        rotated_pairs: 128,
        window: Some(64),
    };
    let wide = AttentionWidths {
        kv_elements: 512,
        head_dim: 512,
        rotated_pairs: 64,
        window: None,
    };
    let layout = KvLayout::new(&[true, false, true, true], 3, narrow, wide).expect("a layout");
    let mut shape: ModelShape = tenta_execution_artifact::dense_native_shapes()[0];
    shape.layers = 4;
    shape.kv_layout = Some(layout);
    let rows = KvRows::of(&shape).expect("rows");
    assert_eq!((rows.rows(), rows.row_elements()), (3, 512));
    assert_eq!(rows.place(2).map(|it| (it.row, it.offset)), Some((2, 0)));
    assert_eq!(
        rows.place(3),
        rows.place(2),
        "the shared layer reads layer 2"
    );
}

/// The placement words' shape of `shape`: every figure `ModelShapeRepr::is_exactly` compares.
fn repr_of(shape: &ModelShape) -> tenta_device::plugin::repr::ModelShapeRepr {
    tenta_device::plugin::repr::ModelShapeRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
        layers: shape.layers as u64,
        hidden: shape.hidden as u64,
        feed_forward: shape.feed_forward as u64,
        query_heads: shape.query_heads as u64,
        kv_heads: shape.kv_heads as u64,
        head_dim: shape.head_dim as u64,
        kv_elements: shape.kv_elements as u64,
        rotary_dim: shape.rotary_dim as u64,
        rope_base_bits: shape.rope_base.to_bits(),
        epsilon_bits: shape.epsilon.to_bits(),
        context: shape.context as u64,
        vocabulary: shape.vocabulary as u64,
        recurrence_present: u32::from(shape.recurrence.is_some()),
        recurrence_reserved: 0,
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
        stream: tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
    }
}

/// **A kind-16 shape is recognised from its placement words alone, and no other registered shape is**: E2B's wire shape
/// answers its honest shape (its layout, so 9 rows of 512) and its block; every other registered shape answers `None`.
///
/// **Mutation caught:** the comparison dropped (every shape answers E2B), the honest shape replaced by the wire one
/// (no layout: 35 rows), or a wire shape whose key/value elements are not its heads times its head (the 12B's, read
/// from its widest layer alone).
#[test]
fn a_closed_gemma4_shape_is_found_from_its_placement_words_alone() {
    let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
    for (shape, block) in &closed {
        // every closed shape crosses the placement words: its wire figures hold `ModelShapeRepr`'s rules
        repr_of(shape).admit().expect("a wire shape the words read");
        let (honest, found) = closed_gemma4(&repr_of(shape)).expect("a closed shape");
        assert_eq!(&honest, shape);
        assert_eq!(&found, block);
    }
    // E2B, the first file: its honest shape's layout, never the wire shape's 35 rows
    let (e2b, _) = closed_gemma4(&repr_of(&closed[0].0)).expect("E2B is closed");
    let rows = KvRows::of(&e2b).expect("rows");
    assert_eq!((rows.rows(), rows.row_elements()), (9, 512));
    let mut others = 0;
    for (name, shape) in tenta_execution_artifact::registered_shapes().expect("the registry") {
        if closed.iter().any(|(known, _)| *known == shape) {
            continue;
        }
        assert!(closed_gemma4(&repr_of(&shape)).is_none(), "{name}");
        others += 1;
    }
    assert!(others > 10, "{others} other shapes");
}
