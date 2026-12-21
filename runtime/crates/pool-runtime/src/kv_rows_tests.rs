// =============================================================================
// File: kv_rows_tests.rs
// Description: Tests of the pool's per-layer row layout: `KvRows` of every registered shape answers the figures the old rule priced (captured before slice 4's edit, Gemma 4 E2B's honest ones beside them) and no shape but kind 16's carries a layout, E2B's rows and its shared layers at their producers' places, and the refusals.
// Example: cargo test -p tenta-pool-runtime kv_rows
// =============================================================================

use super::{
    KvLane, KvRows, LAYOUT_OF_NO_SIZE, LAYOUT_ROPE_BASE_NOT_POSITIVE, LayeredShape,
    MUSE_GLIMMER_PRICED_BY_NO_ROAD, RowPlace, gemma4_or_refused, layered_of,
};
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
        // 14 rows of 1,024: two sliding layers (2 x 256) a row, the fifth of a run filling the half the run before left,
        // each full layer (2 x 512) a row; 57,344 bytes a position, what its 14,336 elements need (16 rows and 65,536
        // bytes when a layer went only into the last row)
        ("gemma4-e4b", 14, 1024, 57_344, 32_768, 9_362),
        // 42 rows of 2,048: a sliding layer (8 x 256) fills a row, the full layers (1 x 512) four a row; 344,064 bytes a
        // position, what its 86,016 elements need (48 rows and 393,216 bytes when a layer went only into the last row)
        ("gemma4-12b", 42, 2048, 344_064, 65_536, 1_560),
        // 55 rows of 4,096: a sliding layer (16 x 256) fills a row, the full layers (4 x 512) two a row; 901,120 bytes a
        // position, what its 225,280 elements need (60 rows and 983,040 bytes when a layer went only into the last row)
        ("gemma4-31b", 55, 4096, 901_120, 131_072, 595),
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

/// **E4B's rows** (slice 9; the first row with room since 2026-12-04): its sliding layers (two heads of 256, 512
/// elements) two a row and each full layer (two heads of 512) a row of 1,024. The fifth sliding layer of a run is left
/// alone in a half row (layer 4, row 2 at 0); the next run's first sliding layer fills that half (layer 6, row 2 at 512)
/// rather than opening a row. The shared layers read layer 22's place (sliding, row 12 at 512) or layer 23's (full,
/// row 13).
///
/// **Mutation caught:** a shared layer given a row of its own or mapped to a layer other than its producer, or a layer
/// placed only in the last row (16 rows).
#[test]
fn e4b_packs_its_owning_layers_and_maps_its_shared_layers_to_their_producers() {
    let (shape, block) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(1);
    let rows = KvRows::of(&shape).expect("E4B's rows");
    assert_eq!((rows.rows(), rows.row_elements()), (14, 1024));
    assert_eq!(shape.kv_layers(), 24);
    let place = |row, offset, width| Some(RowPlace { row, offset, width });
    assert_eq!(rows.place(0), place(0, 0, 512));
    assert_eq!(rows.place(1), place(0, 512, 512));
    assert_eq!(rows.place(4), place(2, 0, 512));
    assert_eq!(rows.place(5), place(3, 0, 1024));
    assert_eq!(rows.place(6), place(2, 512, 512));
    assert_eq!(rows.place(7), place(4, 0, 512));
    assert_eq!(rows.place(22), place(12, 512, 512));
    assert_eq!(rows.place(23), place(13, 0, 1024));
    for (layer, row) in block.layers.iter().enumerate() {
        assert_eq!(
            rows.place(layer),
            rows.place(row.producer as usize),
            "{layer}"
        );
    }
    assert_eq!(rows.place(42), None);
}

/// **The 12B's rows** (2026-12-04): each sliding layer (eight heads of 256) fills a row of 2,048, and the full layers
/// (one head of 512) share rows four a row in layer order. Layers 5, 11, 17 and 23 fill row 5; layers 29, 35, 41 and 47
/// fill row 26. Every owning layer's place lies inside its row and overlaps no other.
///
/// **Mutation caught:** a full layer given a row of its own (48 rows), or two layers on one place.
#[test]
fn the_12b_packs_its_full_layers_four_a_row() {
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(2);
    let rows = KvRows::of(&shape).expect("the 12B's rows");
    assert_eq!((rows.rows(), rows.row_elements()), (42, 2048));
    let place = |row, offset, width| Some(RowPlace { row, offset, width });
    assert_eq!(rows.place(0), place(0, 0, 2048));
    assert_eq!(rows.place(4), place(4, 0, 2048));
    assert_eq!(rows.place(5), place(5, 0, 512));
    assert_eq!(rows.place(6), place(6, 0, 2048));
    assert_eq!(rows.place(11), place(5, 512, 512));
    assert_eq!(rows.place(17), place(5, 1024, 512));
    assert_eq!(rows.place(23), place(5, 1536, 512));
    assert_eq!(rows.place(29), place(26, 0, 512));
    assert_eq!(rows.place(47), place(26, 1536, 512));
    assert_eq!(rows.place(46), place(41, 0, 2048));
    let mut taken = vec![vec![false; 2048]; rows.rows()];
    for layer in 0..shape.layers {
        let it = rows.place(layer).expect("every 12B layer owns its place");
        assert!(
            it.offset + it.width <= 2048,
            "layer {layer} crosses its row's end"
        );
        for element in &mut taken[it.row][it.offset..it.offset + it.width] {
            assert!(!*element, "layer {layer} overlaps");
            *element = true;
        }
    }
}

/// **A layer that does not fit opens the next row, and a later one fills the room an earlier row left**: three owning
/// layers of 256, 512 and 256 take two rows. The 512 opens row 1 and the last 256 goes back beside the first, never to
/// a place that crosses a row's end.
///
/// **Mutation caught:** a layer placed only in the last row (three rows), or one placed past a row's end.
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
    assert_eq!((rows.rows(), rows.row_elements()), (2, 512));
    assert_eq!(rows.place(1).map(|it| (it.row, it.offset)), Some((1, 0)));
    assert_eq!(rows.place(2).map(|it| (it.row, it.offset)), Some((0, 256)));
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
        gdp: [0; 4],
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
        stream: tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
        kv_layout: tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
        suppressed: tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **A kind-16 or kind-18 shape is recognised from its placement words alone, and no other registered shape is**: E2B's wire shape
/// answers its honest shape (its layout, so 9 rows of 512) and its block; every other registered shape answers `None`.
/// A fine-tune's vocabulary, context, rotary base and epsilon are its own (ADR-0070); a layout beside figures of no
/// size is refused by name.
///
/// **Mutation caught:** the comparison dropped (every shape answers E2B), the honest shape replaced by the wire one
/// (no layout: 35 rows), a wire shape whose key/value elements are not its heads times its head (the 12B's, read
/// from its widest layer alone), a fine-tune's rotary base or epsilon held to the size's, a layout of no size
/// answered `None` (priced by its widest figures), or a rotary base that is not positive refused as a size's miss.
#[test]
fn a_layered_shape_is_found_from_its_placement_words_alone() {
    let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
    for (shape, block) in &closed {
        // every closed shape crosses the placement words: its wire figures hold `ModelShapeRepr`'s rules
        repr_of(shape).admit().expect("a wire shape the words read");
        let (honest, found) = gemma4(&repr_of(shape))
            .expect("a size")
            .expect("a closed shape");
        assert_eq!(&honest, shape);
        assert_eq!(&found, block);
    }
    // E2B, the first file: its honest shape's layout, never the wire shape's 35 rows
    let (e2b, _) = gemma4(&repr_of(&closed[0].0))
        .expect("a size")
        .expect("E2B is closed");
    let rows = KvRows::of(&e2b).expect("rows");
    assert_eq!((rows.rows(), rows.row_elements()), (9, 512));
    let muse_glimmer = tenta_execution_artifact::muse_glimmer_30b_block()
        .model_shape()
        .expect("Muse Glimmer's shape");
    let mut others = 0;
    for (name, shape) in tenta_execution_artifact::registered_shapes().expect("the registry") {
        if closed.iter().any(|(known, _)| *known == shape) || shape == muse_glimmer {
            continue;
        }
        assert_eq!(layered_of(&repr_of(&shape)), Ok(None), "{name}");
        others += 1;
    }
    assert!(others > 10, "{others} other shapes");
    // **a fine-tune of a supported size** (another vocabulary, context, rotary base and epsilon: the file's own,
    // ADR-0070) answers its size's honest shape and a sizing block with those four figures; the same figures with no
    // layout answer none, and another size's figures beside a layout are refused by name
    for (shape, block) in &closed {
        let mut tuned = *shape;
        tuned.vocabulary += 256;
        tuned.context /= 2;
        tuned.rope_base *= 2.0;
        tuned.epsilon *= 10.0;
        let (honest, found) = gemma4(&repr_of(&tuned))
            .expect("a size")
            .expect("a fine-tune");
        assert_eq!(honest, tuned);
        assert_eq!(found.vocabulary as usize, tuned.vocabulary);
        assert_eq!(found.context as usize, tuned.context);
        assert_eq!(found.full_rope_base_bits, tuned.rope_base.to_bits());
        assert_eq!(found.epsilon_bits, tuned.epsilon.to_bits());
        assert_eq!(found.sliding_rope_base_bits, block.sliding_rope_base_bits);
        assert_eq!(found.layers, block.layers);
        let mut bare = repr_of(&tuned);
        bare.kv_layout = tenta_device::plugin::repr::KvLayoutRepr::NONE;
        assert_eq!(gemma4(&bare), Ok(None));
        let mut other = repr_of(&tuned);
        other.hidden += 256;
        assert_eq!(gemma4(&other), Err(LAYOUT_OF_NO_SIZE));
        // a rotary base that is not positive is refused by its own sentence, before any size is looked for
        for base in [0.0_f32, -10_000.0, f32::NAN] {
            let mut unrotated = repr_of(&tuned);
            unrotated.rope_base_bits = base.to_bits();
            assert_eq!(gemma4(&unrotated), Err(LAYOUT_ROPE_BASE_NOT_POSITIVE));
        }
    }
}

/// [`layered_of`] on a road that prices Gemma 4 alone, as every backend's placement asks it today.
fn gemma4(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Result<Option<(ModelShape, tenta_execution_artifact::Gemma4Metadata)>, &'static str> {
    layered_of(shape).and_then(gemma4_or_refused)
}

/// **Muse Glimmer's shape (kind 18) is recognised from its placement words alone, by the one dispatch** (ADR-0016
/// amendment of 2026-12-19): its wire shape answers its honest shape (its layout: 52 layers, 13 full, every one of one
/// width) and its sizing block, a fine-tune's vocabulary, context, rotary base and epsilon the wire's; the same figures
/// with no layout answer none, another width beside its layout is refused by the shared sentence, and a road that prices
/// Gemma 4 alone refuses it by its own sentence, never as a layout of no size.
///
/// **Mutation caught:** the Muse Glimmer arm dropped (its layout refused as no size, the blocker of 2026-12-19), the
/// wire's four figures held to the closed block's, or [`gemma4_or_refused`] answering `None` for it (priced as one
/// lane by its widest figures).
#[test]
fn a_muse_glimmer_shape_is_found_by_the_one_dispatch() {
    let block = tenta_execution_artifact::muse_glimmer_30b_block();
    let shape = block.model_shape().expect("the closed shape");
    repr_of(&shape)
        .admit()
        .expect("a wire shape the words read");
    let Ok(Some(LayeredShape::MuseGlimmer {
        shape: honest,
        block: found,
    })) = layered_of(&repr_of(&shape))
    else {
        panic!("Muse Glimmer's shape is recognised");
    };
    assert_eq!(honest, shape);
    assert_eq!(found, block);
    let rows = KvRows::of(&honest).expect("rows");
    assert!(rows.rows() > 0);
    assert_eq!(
        gemma4(&repr_of(&shape)),
        Err(MUSE_GLIMMER_PRICED_BY_NO_ROAD)
    );
    let mut tuned = shape;
    tuned.vocabulary += 256;
    tuned.context /= 2;
    tuned.rope_base *= 2.0;
    tuned.epsilon *= 10.0;
    let Ok(Some(LayeredShape::MuseGlimmer {
        shape: honest,
        block: found,
    })) = layered_of(&repr_of(&tuned))
    else {
        panic!("a fine-tune of Muse Glimmer is recognised");
    };
    assert_eq!(honest, tuned);
    assert_eq!(found.vocabulary as usize, tuned.vocabulary);
    assert_eq!(found.context as usize, tuned.context);
    assert_eq!(found.rope_base_bits, tuned.rope_base.to_bits());
    assert_eq!(found.epsilon_bits, tuned.epsilon.to_bits());
    assert_eq!(found.layers, block.layers);
    let mut bare = repr_of(&tuned);
    bare.kv_layout = tenta_device::plugin::repr::KvLayoutRepr::NONE;
    assert_eq!(layered_of(&bare), Ok(None));
    let mut other = repr_of(&tuned);
    other.hidden += 256;
    assert_eq!(layered_of(&other), Err(LAYOUT_OF_NO_SIZE));
    let mut unrotated = repr_of(&tuned);
    unrotated.rope_base_bits = 0.0_f32.to_bits();
    assert_eq!(layered_of(&unrotated), Err(LAYOUT_ROPE_BASE_NOT_POSITIVE));
}

/// **Every Gemma 4 shape's rows can be staged** (the review of 2026-12-05): a staged pass reads a row its layers share
/// apart once a reading, and each row's every reading falls in one of the two staging sets. E2B and E4B read every row
/// in one run (a load a row, the sets the rows' parity); the 12B's rows 5 and 26 are read four times each (48 loads
/// over 42 rows, each full row in set 1), the 31B's full rows twice each (60 loads over 55 rows).
///
/// **Mutation caught:** a row read again apart continuing its first load (the 12B's row 5 read after row 7 took its
/// set), or a row's set taken from its index where its readings fall in the other set.
#[test]
fn every_gemma4_shapes_rows_take_one_staging_set_each() {
    let shapes = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
    assert_eq!(shapes.len(), 4);
    for ((shape, _), (name, loads)) in
        shapes
            .iter()
            .zip([("e2b", 9), ("e4b", 14), ("12b", 48), ("31b", 60)])
    {
        let rows = KvRows::of(shape).expect("the rows");
        let sets = rows
            .stage_sets(&rows.one_lane())
            .unwrap_or_else(|| panic!("{name}: no staging sets"));
        let reads: Vec<Option<usize>> = (0..shape.layers)
            .filter_map(|layer| rows.place(layer))
            .map(|place| Some(place.row))
            .collect();
        let (by_read, rows_of) = crate::stage_reads::loads_of_rows(&reads);
        assert_eq!(rows_of.len(), loads, "{name}");
        for (load, row) in rows_of.iter().enumerate() {
            assert_eq!(
                sets[*row],
                load % crate::stage_reads::STAGE_SETS,
                "{name} load {load} row {row}"
            );
        }
        // each load's last reading before the first reading of the load two after it
        for load in 0..loads - crate::stage_reads::STAGE_SETS {
            let at = |wanted: usize| {
                by_read
                    .iter()
                    .enumerate()
                    .filter(move |(_, read)| **read == Some(wanted))
            };
            let last = at(load).map(|(index, _)| index).max().expect("read");
            let first = at(load + 2).map(|(index, _)| index).min().expect("read");
            assert!(last < first, "{name} load {load}");
        }
        if name == "12b" {
            assert_eq!((sets[5], sets[26]), (1, 1));
            assert_eq!(rows_of.iter().filter(|row| **row == 5).count(), 4);
        }
        if name == "e2b" || name == "e4b" {
            assert_eq!(
                sets,
                (0..rows.rows()).map(|row| row % 2).collect::<Vec<_>>(),
                "{name}"
            );
        }
    }
}

/// **Every registered shape's lanes** (ADR-0069 amendment of 2026-12-05, decision 2): a shape of one kind is one lane
/// of every row, unwindowed, so its pool is what it was; a Gemma 4 shape's rows group by kind into lanes of the
/// greatest common divisor of its kinds' row counts, each lane's rows of one window.
///
/// **Mutation caught:** a row's kind other than its layers' window,
/// a lane of rows of two kinds, a width other than the divisor (the 12B's 21 lanes become 42 of
/// one row or 1 of 42), a lane's slot that does not name its row, or a one-kind shape cut into several lanes.
#[test]
fn every_registered_shape_answers_its_lanes() {
    // (name, rows a lane, sliding lanes, full lanes)
    let gemma = [
        ("gemma4-e2b", 3, 2, 1),
        ("gemma4-e4b", 2, 5, 2),
        ("gemma4-12b", 2, 20, 1),
        ("gemma4-31b", 5, 10, 1),
    ];
    for (name, shape) in tenta_execution_artifact::registered_shapes().expect("the registry") {
        let rows = KvRows::of(&shape).expect(name);
        // every owning layer lies in a row of its own window
        for layer in 0..shape.layers {
            if let (Some(kv), Some(place)) = (shape.layer_kv(layer), rows.place(layer)) {
                assert_eq!(
                    rows.row_window(place.row),
                    kv.widths.window,
                    "{name} layer {layer}"
                );
            }
        }
        let lanes = rows.lanes();
        for (lane, KvLane { window, rows: held }) in lanes.lanes().iter().enumerate() {
            assert_eq!(held.len(), lanes.width(), "{name}");
            for (slot, row) in held.iter().enumerate() {
                assert_eq!(rows.row_window(*row), *window, "{name} row {row}");
                assert_eq!(lanes.of_row(*row), Some((lane, slot)), "{name} row {row}");
            }
        }
        match gemma.iter().find(|(known, ..)| *known == name) {
            Some((_, width, sliding, full)) => {
                let count = |windowed: bool| {
                    lanes
                        .lanes()
                        .iter()
                        .filter(|lane| lane.window.is_some() == windowed)
                        .count()
                };
                assert_eq!(
                    (lanes.width(), count(true), count(false)),
                    (*width, *sliding, *full),
                    "{name}"
                );
            }
            None => {
                assert_eq!(lanes.lanes().len(), 1, "{name}");
                assert_eq!(lanes.width(), rows.rows(), "{name}");
                assert_eq!(lanes.lanes()[0].window, None, "{name}");
                assert_eq!(
                    lanes.lanes()[0].rows,
                    (0..rows.rows()).collect::<Vec<_>>(),
                    "{name}"
                );
            }
        }
    }
}

/// **One lane of every row is the pool before the lanes** (decision 8): on every registered shape, the one lane holds
/// every row in row order, a row's slot is the row itself, and the seat's lanes over it are one unwindowed lane.
///
/// **Mutation caught:** a one-lane layout that windows its lane, reorders its rows or names another slot for a row.
#[test]
fn one_lane_of_every_row_is_the_pool_before_the_lanes() {
    for (name, shape) in tenta_execution_artifact::registered_shapes().expect("the registry") {
        let rows = KvRows::of(&shape).expect(name);
        let lanes = rows.one_lane();
        assert_eq!(lanes.width(), rows.rows(), "{name}");
        assert_eq!(lanes.lanes().len(), 1, "{name}");
        assert_eq!(lanes.lanes()[0].window, None, "{name}");
        for row in 0..rows.rows() {
            assert_eq!(lanes.of_row(row), Some((0, row)), "{name}");
        }
        assert_eq!(
            crate::SeatLanes::of(&lanes, 16, 3, 256),
            Some(crate::SeatLanes::one(3, 16)),
            "{name}"
        );
    }
}

/// **A drafter's attached layers take whole full lanes after the model's** (ADR-0050 amendment of 2026-12-08, plan role
/// 24 `drafter-lane`): the 31B's five drafter layers fill one lane of its width five, the 12B's take three lanes of two
/// (one row left over), and E2B's one lane of three; the attached rows follow the model's, no model layer is placed in
/// them, `g` and the model's own lanes are unchanged, and a pool of one lane holds them in its one lane. A request is
/// promised the attached lanes as full lanes (every position, may go below the card).
///
/// **Mutation caught:** the attached rows merged into the model's full kind (the 31B's `g` becomes ten), counted in
/// layers rather than whole lanes, left out of `rows()`, or promised as a ring.
#[test]
fn attached_layers_take_whole_full_lanes_after_the_models() {
    let shapes = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
    // (index, lane width, the model's lanes, the attached lanes of five drafter layers)
    for (index, width, model_lanes, attached_lanes) in [(0, 3, 3, 2), (2, 2, 21, 3), (3, 5, 11, 1)]
    {
        let (shape, _) = shapes[index];
        let model = KvRows::of(&shape).expect("the rows");
        let rows = model.clone().with_attached(5);
        assert_eq!(rows.attached_lanes(), attached_lanes, "shape {index}");
        assert_eq!(rows.rows(), model.rows() + attached_lanes * width);
        assert_eq!(model.lanes().lanes(), &rows.lanes().lanes()[..model_lanes]);
        let lanes = rows.lanes();
        assert_eq!(lanes.width(), width, "shape {index}");
        assert_eq!(lanes.lanes().len(), model_lanes + attached_lanes);
        for layer in 0..5 {
            let row = rows.attached_row(layer).expect("an attached row");
            assert_eq!(row, model.rows() + layer);
            assert_eq!(
                lanes.of_row(row),
                Some((model_lanes + layer / width, layer % width))
            );
            assert_eq!(rows.row_window(row), None);
        }
        assert_eq!(rows.attached_row(5), None);
        assert!((0..shape.layers).all(|layer| rows.place(layer) == model.place(layer)));
        for lane in &lanes.lanes()[model_lanes..] {
            assert_eq!(lane.window, None);
        }
        let one = rows.one_lane();
        assert_eq!((one.width(), one.lanes().len()), (rows.rows(), 1));
        // a request of 4,096 positions: each attached lane is promised whole, every block of it may go below the card
        let (with, without) = (
            lanes.request_blocks(4_096, 1_024, 16),
            model.lanes().request_blocks(4_096, 1_024, 16),
        );
        assert_eq!(with.card_only, without.card_only);
        assert_eq!(
            with.may_go_below,
            without.may_go_below + attached_lanes * 256
        );
    }
    let (shape, _) = shapes[3];
    let none = KvRows::of(&shape).expect("the rows").with_attached(0);
    assert_eq!((none.attached_lanes(), none.attached_row(0)), (0, None));
    assert_eq!(none, KvRows::of(&shape).expect("the rows"));
}
