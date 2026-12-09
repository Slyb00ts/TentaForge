//! Host tests of the stream engine: its shape's admission and figures and the working set's parts. No card is touched.

use super::*;

/// Qwen4-35B-A3B's engine shape (`qwen4exp` GGUF's figures).
fn engine() -> EngineShape {
    EngineShape {
        layers: 40,
        hidden: 2048,
        q_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_base: 1.0e7,
        eps: 1.0e-6,
        width: 128,
        key_heads: 16,
        value_heads: 32,
        taps: 4,
        interval: 4,
        vocabulary: 248_320,
        feed_forward: 512,
    }
}

/// Its stream shape: four branches of rank 256, 256 experts of 512 (top 8), a shared expert of 512, the table's 16
/// heads of 128 at layer 1 with a convolution of 4 taps at a dilation of 3, the index budget 2048 in blocks of 4, the
/// indexer's 4 query heads of 128.
fn shape() -> StreamEngineShape {
    StreamEngineShape::of_widths(
        &engine(),
        1,
        [4, 256, 256, 8, 512, 512, 16, 128, 4, 3, 2048, 4, 4, 128],
    )
    .expect("Qwen4-35B-A3B's shape")
}

fn limits(seats: usize, max_rows: usize) -> EngineLimits {
    EngineLimits {
        seats,
        pool_blocks: 256,
        max_blocks: 128,
        max_rows,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    }
}

#[test]
fn qwen4_35b_a3bs_shape_is_admitted_with_its_figures() {
    let s = shape();
    assert_eq!(s.stream_width(), 8192);
    assert_eq!(
        s.down_inject_rows(),
        272,
        "rank 256 and 4 inject rows, padded to a 16-row tile"
    );
    assert_eq!(s.table_values(), 2048);
    assert_eq!(s.history_rows(), 9);
    let attention: Vec<usize> = (0..40).filter(|l| s.is_attention(*l)).collect();
    assert_eq!(attention, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    // a page: 30 GDN layers' f32 states (32 x 128 x 128) and windows (4 x 8192), 9 x 8192 history rows, and the 10 QSA
    // layers' rings of 4 raw indexer keys of 128
    assert_eq!(
        s.page_bytes(recurrence::StateFormat::F32),
        30 * (32 * 128 * 128 * 4 + 4 * 8192 * 4) + 9 * 8192 * 4 + 10 * 4 * 128 * 4
    );
    assert_eq!(
        s.page_bytes(recurrence::StateFormat::F16),
        30 * (32 * 128 * 128 * 2 + 4 * 8192 * 4) + 9 * 8192 * 4 + 10 * 4 * 128 * 4
    );
    // a pool block's indexer lane: four pooled f16 keys of 128; a row of a 128-block seat sees 512 indexer blocks
    assert_eq!(s.index_lane_bytes(), 4 * 128 * 2);
    assert_eq!(s.index_blocks(128), 512);
    assert_eq!(s.select_words(128), 16);
}

#[test]
fn a_shape_outside_the_kernels_is_refused_by_name() {
    let mut wide = engine();
    wide.head_dim = 128;
    let refused = StreamEngineShape::of_widths(
        &wide,
        1,
        [4, 256, 256, 8, 512, 512, 16, 128, 4, 3, 2048, 4, 4, 128],
    )
    .expect_err("a head of 128");
    assert!(refused.0.contains("attention head"), "{refused}");
    let refused = StreamEngineShape::of_widths(
        &engine(),
        1,
        [4, 256, 250, 8, 512, 512, 16, 128, 4, 3, 2048, 4, 4, 128],
    )
    .expect_err("250 experts");
    assert!(refused.0.contains("routed block"), "{refused}");
    let refused = StreamEngineShape::of_widths(
        &engine(),
        40,
        [4, 256, 256, 8, 512, 512, 16, 128, 4, 3, 2048, 4, 4, 128],
    )
    .expect_err("a table layer past the layers");
    assert!(refused.0.contains("n-gram layer"), "{refused}");
    let refused = StreamEngineShape::of_widths(
        &engine(),
        1,
        [4, 256, 256, 8, 512, 512, 16, 128, 4, 3, 2048, 8, 4, 128],
    )
    .expect_err("an indexer block of 8");
    assert!(refused.0.contains("indexer"), "{refused}");
}

#[test]
fn the_working_set_prices_every_buffer_the_build_allocates() {
    let s = shape();
    let l = limits(4, 128);
    let sizes = step_sizes(&s, &l);
    // every buffer the build takes is named once
    let mut names: Vec<&str> = sizes.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), sizes.len());
    assert!(sizes.iter().all(|(_, bytes)| *bytes > 0));
    // four pages: 30 states and 30 windows, the histories, then the 10 indexer rings
    let pages = page_allocations(&s, &l, recurrence::StateFormat::F32);
    assert_eq!(pages.len(), 71);
    assert_eq!(
        pages.iter().sum::<u64>(),
        4 * s.page_bytes(recurrence::StateFormat::F32)
    );
    let parts = working_parts(&s, &l, 4, false);
    let floor: u64 = sizes.iter().map(|(_, bytes)| bytes).sum::<u64>() + pages.iter().sum::<u64>();
    let priced: u64 = parts.pass_scratch.iter().sum();
    assert!(priced >= floor, "{priced} below the buffers' {floor}");
    assert_eq!(parts.host_resident_weights, 248_320 * 2048 / 32 * 34);
    // a pass wider than the routed group kernel is cut to it
    let wide = step_sizes(&s, &limits(4, 512));
    assert_eq!(wide, sizes);
    // the pages are one a seat below the fixed count
    assert_eq!(stream_state_pages(&limits(2, 128)), 2);
    assert_eq!(stream_state_pages(&limits(64, 128)), STREAM_STATE_PAGES);
}

#[test]
fn the_pool_holds_a_key_and_a_value_pool_and_an_indexer_lane_of_every_qsa_layer() {
    let pools = pool_allocations(&shape(), &limits(4, 128));
    assert_eq!(pools.len(), 30);
    // 2 key heads x 16 positions x 256 values in f16
    assert!(
        pools[..20]
            .iter()
            .all(|bytes| *bytes == 256 * 2 * 16 * 256 * 2)
    );
    // four pooled f16 keys of 128 a block
    assert!(pools[20..].iter().all(|bytes| *bytes == 256 * 4 * 128 * 2));
}

#[test]
fn the_cut_reads_neither_the_word_table_nor_the_drafter() {
    assert!(!read_by_the_cut("token_embd.weight"));
    assert!(!read_by_the_cut("per_layer_token_embd.weight"));
    assert!(read_by_the_cut("blk.3.indexer.k_proj.weight"));
    assert!(!read_by_the_cut("blk.40.nextn.eh_proj.weight"));
    assert!(read_by_the_cut("blk.3.attn_q.weight"));
    assert!(read_by_the_cut("output.weight"));
}
