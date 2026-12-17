//! Host tests of the stream engine: its shape's admission and figures, the working set's parts, its pool's arenas of two
//! block sizes in extents and its pages taken and trimmed. No card is touched.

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
    let sizes = step_sizes(&s, &l, 128);
    // every buffer the build takes is named once
    let mut names: Vec<&str> = sizes.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), sizes.len());
    assert!(sizes.iter().all(|(_, bytes)| *bytes > 0));
    // a page a seat outside the one budget: 30 states and 30 windows, the histories, then the 10 indexer rings
    let pages = page_allocations(&s, &l, recurrence::StateFormat::F32);
    assert_eq!(pages.len(), 71);
    assert_eq!(
        pages.iter().sum::<u64>(),
        4 * s.page_bytes(recurrence::StateFormat::F32)
    );
    let parts = working_parts(&s, &l, 4, (false, false));
    let floor: u64 = sizes.iter().map(|(_, bytes)| bytes).sum::<u64>() + pages.iter().sum::<u64>();
    let priced: u64 = parts.pass_scratch.iter().sum();
    assert!(priced >= floor, "{priced} below the buffers' {floor}");
    assert_eq!(parts.host_resident_weights, 248_320 * 2048 / 32 * 34);
    // under the one budget the pages are records of `P`: the working set prices the step buffers alone, at any seat count
    let one = working_parts(&s, &l, 4, (false, true));
    let buffers: u64 = sizes.iter().map(|(_, bytes)| bytes).sum();
    let priced_one: u64 = one.pass_scratch.iter().sum();
    assert!(priced_one >= buffers && priced_one < floor, "{priced_one}");
    assert_eq!(
        page_allocations(&s, &limits(64, 128), recurrence::StateFormat::F32)
            .iter()
            .sum::<u64>(),
        64 * s.page_bytes(recurrence::StateFormat::F32),
        "a page a seat: no fixed count"
    );
    // a floor wider than the pass ceiling is cut to it
    assert_eq!(step_sizes(&s, &limits(4, 512), 128), sizes);
    assert_eq!(wide_rows(&limits(4, 512)), (128, STREAM_WIDE_ROWS));
}

/// **A wide pass's buffers are the pass scratch, priced at the floor**: the buffers a wide pass writes whole follow its
/// 2,048 rows, the ones it reads a piece at a time (the seat table, the indexer's scores and selection, the attention's
/// workspace) and the head's stay at the floor's, and the working set prices every buffer that grows at the floor, so
/// the gigabyte past it is never a permanent part.
///
/// **Mutation caught:** the table or the scores sized by the wide rows (a 2,048-row table of every block), or the working
/// set priced at the wide pass.
#[test]
fn a_wide_passs_buffers_grow_past_the_floor_and_are_priced_at_it() {
    let s = shape();
    let l = limits(4, 128);
    let (floor, wide) = (
        step_sizes(&s, &l, 128),
        step_sizes(&s, &l, STREAM_WIDE_ROWS),
    );
    let of = |sizes: &[(&str, u64)], name: &str| {
        sizes
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, bytes)| *bytes)
            .unwrap()
    };
    for name in [
        "stream",
        "x",
        "expert_out",
        "z",
        "attended",
        "index_q",
        "table_rows",
    ] {
        assert_eq!(
            of(&wide, name),
            16 * of(&floor, name),
            "{name} follows the rows"
        );
    }
    for name in [
        "table",
        "index_scores",
        "select",
        "flash_work",
        "logits",
        "x_last",
    ] {
        assert_eq!(
            of(&wide, name),
            of(&floor, name),
            "{name} stays at the floor"
        );
    }
    let floor_sum: u64 = floor.iter().map(|(_, bytes)| bytes).sum();
    let wide_sum: u64 = wide.iter().map(|(_, bytes)| bytes).sum();
    // (770 MB past the floor since the phases share their buffers, `SHARED_STEP_BUFFERS`; 1.15 GB before)
    assert!(
        wide_sum - floor_sum > 640 << 20,
        "{wide_sum} against {floor_sum}"
    );
    let priced: u64 = working_parts(&s, &l, 4, (false, true))
        .pass_scratch
        .iter()
        .sum();
    assert!(
        priced < floor_sum + (64 << 20),
        "the working set {priced} prices the wide pass, not the floor's {floor_sum}"
    );
}

#[test]
fn the_pool_holds_a_key_and_a_value_pool_and_an_indexer_lane_of_every_qsa_layer() {
    let pools = pool_allocations(&shape(), &limits(4, 128));
    assert_eq!(pools.len(), 30);
    // 2 key heads x 16 positions x 256 values in f16
    assert!(
        pools[..20]
            .iter()
            .all(|arena| *arena == (256, 2 * 16 * 256 * 2))
    );
    // four pooled f16 keys of 128 a block
    assert!(pools[20..].iter().all(|arena| *arena == (256, 4 * 128 * 2)));
}

/// **Extent `i` of every arena is the bytes of the same blocks** (arenas of two block sizes, `pool.rs`): on a card of 2 MiB
/// granules the stream engine's extent is 2,048 blocks, a key or value pool's extent 32 MiB and a lane's 2 MiB, so extent
/// `i` of a lane is `[2 MiB i, 2 MiB (i + 1))` and of a pool `[32 MiB i, 32 MiB (i + 1))`, the blocks `[2,048 i, 2,048
/// (i + 1))` in both; each arena's reservation is whole extents, so its last extent is whole too; and the resolve answers a
/// lane's blocks at the lane's bytes and a pool's at the pool's.
///
/// **Mutation.** Range a lane by the pool's extent (32 MiB), or resolve a lane's block at the pool's block: this fails.
#[test]
fn every_arena_maps_the_same_blocks_of_an_extent_at_its_own_block() {
    use crate::engine::pool_device::{NvidiaResolve, arena_extent_bytes, extent_range_in};
    use tenta_pool_runtime::{ArenaId, DeviceAddr, Loc, Resolve};
    let s = shape();
    let granule = 2 << 20;
    // 5,000 blocks: three extents, the last one in part
    let l = EngineLimits {
        pool_blocks: 5_000,
        ..limits(4, 128)
    };
    let arenas = pool_allocations(&s, &l);
    let sizes: Vec<usize> = arenas.iter().map(|(_, block)| *block).collect();
    let blocks = pool::stream_extent_blocks(&sizes, granule);
    assert_eq!(blocks, 2_048);
    let pool_block = sizes[0];
    let pool_extent = blocks * pool_block;
    assert_eq!(pool_extent, 32 << 20);
    for (arena, &(count, block)) in arenas.iter().enumerate() {
        let extent = arena_extent_bytes((pool_extent, blocks), pool_block, block);
        assert_eq!(
            extent,
            blocks * block,
            "arena {arena}: the extent's blocks at its block"
        );
        assert!(
            extent.is_multiple_of(granule),
            "arena {arena}: whole granules"
        );
        // the reservation `pool::pool_arena` makes: whole extents over the arena's blocks
        let reserved = count.div_ceil(blocks) * extent;
        assert_eq!(reserved / extent, 3);
        for index in 0..3_u32 {
            let (from, len) = extent_range_in(extent, index, reserved).expect("an extent");
            assert_eq!((from, len), (index as usize * extent, extent));
            assert_eq!(
                from / block,
                index as usize * blocks,
                "the same first block"
            );
        }
        assert_eq!(
            extent_range_in(extent, 3, reserved),
            None,
            "past the reservation"
        );
    }
    // a lane's extent 1: its blocks 2,048..4,095 at the lane's bytes
    let lane = 25;
    let lane_extent = arena_extent_bytes((pool_extent, blocks), pool_block, sizes[lane]);
    assert_eq!(lane_extent, 2 << 20);
    assert_eq!(
        extent_range_in(lane_extent, 1, 3 * lane_extent),
        Some((2 << 20, 2 << 20))
    );
    let resolve = NvidiaResolve {
        pools: (0..30_u64).map(|arena| arena << 40).collect(),
        block_bytes: pool_block as u64,
        arena_block_bytes: sizes.iter().map(|block| *block as u64).collect(),
        resident: 5_000,
        store: None,
        pages: Vec::new(),
        mapped: 4_096,
        disk: None,
    };
    let at = |arena: u64, block: u64, bytes: u64| DeviceAddr((arena << 40) + block * bytes);
    assert_eq!(
        resolve.pieces(ArenaId(lane as u32), 2_048, 3),
        vec![(at(lane as u64, 2_048, 1_024), 3 * 1_024)]
    );
    assert_eq!(
        resolve.pieces(ArenaId(3), 2_048, 3),
        vec![(at(3, 2_048, 16_384), 3 * 16_384)]
    );
    assert_eq!(
        resolve.resolve(Loc::Block {
            arena: ArenaId(lane as u32),
            block: 4_095,
            offset: 1_024 + 7,
        }),
        Some(DeviceAddr(at(lane as u64, 4_096, 1_024).0 + 7)),
        "an offset past a lane's block is the next block's"
    );
    // what the frontier maps (4,096 blocks) holds a lane's mapped blocks and no lane byte past them
    assert!(resolve.holds(at(lane as u64, 0, 1_024).0, 4_096 * 1_024));
    assert!(!resolve.holds(at(lane as u64, 0, 1_024).0, 4_096 * 1_024 + 1));
}

/// **A page taken maps every arena up to it, and the trim gives the pages past the highest held back** (the one budget's
/// pages, `pool.rs`, over the shared page table): scripted arenas of Qwen4-35B-A3B's page parts at a 2 MiB granule, each
/// map and unmap the pure ranges the engine asks its arenas for. Three seats take pages 0, 1 and 2 (each mapping its page in
/// every arena), seats 2 and 1 go, the trim unmaps every granule past page 0 that page 0 does not share, and the next seat
/// takes page 1 again through a map, zeroed because a seat held it.
///
/// **Mutation.** Trim to the pages held rather than the highest one, keep the granule the live page shares, or skip the map
/// of a page past a lowered frontier: this fails.
#[test]
fn a_page_is_taken_by_its_map_and_given_back_by_the_trim() {
    use crate::engine::pages::{PageMemory, PageTake, RecurrentPagePool};
    let s = shape();
    let granule = 2 << 20;
    let format = recurrence::StateFormat::F32;
    let l = limits(4, 128);
    // every arena's page bytes: the page parts' order does not matter to the frontier
    let parts: Vec<usize> = page_allocations(&s, &l, format)
        .iter()
        .map(|bytes| (*bytes / l.pages() as u64) as usize)
        .collect();
    assert_eq!(parts.iter().sum::<usize>() as u64, s.page_bytes(format));
    struct Arenas {
        parts: Vec<(usize, usize)>,
        reserved: Vec<usize>,
        mapped_pages: usize,
        mapped: Vec<usize>,
        zeroed: Vec<usize>,
    }
    impl PageMemory for Arenas {
        fn map_up_to(&mut self, page: usize) -> R<bool> {
            if page < self.mapped_pages {
                return Ok(true);
            }
            let (ranges, needed) = pool::page_ranges(&self.parts, self.mapped_pages, page);
            let mut granules = 0;
            for ((from, len), (mapped, (_, granule))) in
                ranges.iter().zip(self.mapped.iter_mut().zip(&self.parts))
            {
                let end = (from + len).next_multiple_of(*granule);
                granules += end.saturating_sub(*mapped);
                *mapped = (*mapped).max(end);
            }
            assert_eq!(granules, needed, "the map takes the granules it priced");
            self.mapped_pages = page + 1;
            Ok(true)
        }
        fn zero(&mut self, page: usize) -> R<()> {
            self.zeroed.push(page);
            Ok(())
        }
        fn frontier(&self) -> Option<usize> {
            Some(self.mapped_pages)
        }
    }
    let mut arenas = Arenas {
        parts: parts.iter().map(|one| (*one, granule)).collect(),
        reserved: parts
            .iter()
            .map(|one| (4 * one).next_multiple_of(granule))
            .collect(),
        mapped_pages: 0,
        mapped: vec![0; parts.len()],
        zeroed: Vec::new(),
    };
    let mut table = RecurrentPagePool::new(4, 4, s.page_bytes(format));
    for seat in 0..3 {
        assert_eq!(
            table.take(seat, &mut arenas).unwrap(),
            PageTake::Taken(seat)
        );
    }
    assert_eq!(arenas.mapped_pages, 3);
    // a state arena's page is a granule: three mapped; a ring's 2 KiB: one granule holds all three
    let state = parts.iter().position(|one| *one == 2 << 20).unwrap();
    let ring = parts.iter().position(|one| *one == 4 * 128 * 4).unwrap();
    assert_eq!(
        (arenas.mapped[state], arenas.mapped[ring]),
        (3 << 21, 2 << 20)
    );
    table.give_back(2);
    table.give_back(1);
    assert_eq!(table.top(), 1);
    // the trim: every arena past page 0, the granule page 0 shares kept
    let mut freed = 0;
    for (index, &(one, granule)) in arenas.parts.iter().enumerate() {
        if let Some((from, len)) = pool::trim_range(
            (one, granule, arenas.reserved[index]),
            arenas.mapped_pages,
            table.top(),
        ) {
            let kept = from.next_multiple_of(granule);
            freed += arenas.mapped[index].saturating_sub(kept);
            assert!(
                from + len >= arenas.mapped[index],
                "arena {index}: every mapped granule past page 0 is in the range"
            );
            arenas.mapped[index] = kept;
        }
    }
    arenas.mapped_pages = table.top();
    table.note_frontier(arenas.frontier());
    assert_eq!(arenas.mapped[state], 2 << 20, "page 0's granule stays");
    assert_eq!(
        arenas.mapped[ring],
        2 << 20,
        "the granule page 0 shares stays"
    );
    assert!(
        freed >= 2 * (30 << 21),
        "two pages of every state arena go back: {freed}"
    );
    assert_eq!(table.spare_pages(), 0, "no free page has memory behind it");
    // page 1 is taken again through a map, and zeroed: a seat held it
    assert_eq!(table.take(3, &mut arenas).unwrap(), PageTake::Taken(1));
    assert_eq!(arenas.mapped_pages, 2);
    assert_eq!(arenas.zeroed, vec![1]);
}

#[test]
fn the_cut_reads_neither_the_word_table_nor_the_drafter() {
    assert!(!read_by_the_cut("token_embd.weight"));
    assert!(!read_by_the_cut("per_layer_token_embd.weight"));
    assert!(read_by_the_cut("blk.3.indexer.k_proj.weight"));
    assert!(!read_by_the_cut("blk.40.nextn.eh_proj.weight"));
    assert!(read_by_the_cut("blk.3.attn_q.weight"));
    assert!(read_by_the_cut("output.weight"));
    assert!(!read_by_the_cut("blk.3.attn_k.cache_scale"));
}

/// **A wide pass is no wider than the shape's group kernel orders**: Qwen4-35B-A3B's 256 experts at top-k 8 join 2,048
/// rows; 512 experts fill the bitmap at 1,024; top-k 32 would wrap the 16-bit slot count at 2,048 rows and joins 1,920
/// (whole floor passes). Catches a wide pass read from the scratch alone, and a bound off by a floor pass.
#[test]
fn a_wide_pass_is_no_wider_than_the_group_kernel_orders() {
    let mut s = shape();
    assert_eq!(widest_pass_rows(&s), STREAM_WIDE_ROWS);
    s.experts = 512;
    assert_eq!(widest_pass_rows(&s), 1_024);
    s.experts = 256;
    s.top_k = 32;
    assert_eq!(widest_pass_rows(&s), 1_920);
    s.experts = 992;
    s.top_k = 8;
    assert_eq!(widest_pass_rows(&s), 512);
}

/// **A decode graph's nodes are counted as the pass launches them**: Qwen4-35B-A3B's graph of 1 to 8 rows on the GB10 is
/// 1,284 nodes since the decode pass's readers sum their products' slices and a block's write is its next read's norm
/// (1,734 before, the count `cuGraphGetNodes` read of each graph the card test recorded on 2026-12-09; the card test
/// holds every recorded graph to this count): a GDN layer 30 launches (41 before), a QSA layer 37 (49), the n-gram layer
/// 7, the final read and the head 7. A pass wider than an attention launch's rows adds a split and a combine a QSA layer.
///
/// **Mutation caught:** a launch dropped from or added to the count (a product's slice sum, the indexer's four launches,
/// the write on its own before the n-gram layer, the merged `[beta | alpha]`).
#[test]
fn a_decode_graphs_nodes_are_what_its_capture_counted() {
    let s = shape();
    for m in 1..=SLICED_DECODE_ROWS {
        assert_eq!(graph::decode_graph_nodes(&s, Target::Sm121a, m, 8), 1_284);
    }
    assert_eq!(
        graph::decode_graph_nodes(&s, Target::Sm121a, 8, 4),
        1_284 + 20
    );
    // the 3090's rule cuts `z` (2,048 x 4,096) in two as well, its sum one launch more a GDN layer
    assert_eq!(
        graph::decode_graph_nodes(&s, Target::Sm86, 1, 8),
        1_284 + 30
    );
}

/// **Verification's bytes**: the verify lanes are pages past the seats' in every page arena (outside the one budget,
/// priced there), and the saved sets are fixed: two sets of a verify pass's 64 rows, each GDN layer's convolution input
/// and its two coefficients, the n-gram layer's normed rows and each QSA layer's raw indexer keys, then the run arrays.
/// An engine with no lane prices none of it.
///
/// **Mutation.** Leave the shadows out of the arenas, or price one saved set: this fails.
#[test]
fn the_verify_lanes_are_pages_and_the_saved_sets_are_fixed() {
    let s = shape();
    let none = limits(4, 128);
    assert!(verify::verify_sizes(&s, &none).is_empty());
    let lanes = EngineLimits {
        verify_lanes: 2,
        ..none
    };
    let page = s.page_bytes(recurrence::StateFormat::F32);
    assert_eq!(
        page_allocations(&s, &lanes, recurrence::StateFormat::F32)
            .iter()
            .sum::<u64>(),
        6 * page,
        "four seats' pages and two shadows"
    );
    let sizes = verify::verify_sizes(&s, &lanes);
    // a set: 30 GDN layers of three buffers, the normed rows, 10 QSA layers' keys; then 2 x 4 run arrays and 2 replay
    assert_eq!(sizes.len(), 2 * (3 * 30 + 1 + 10) + 10);
    let set = 30 * 64 * (8192 + 2 * 32) * 4 + 64 * 8192 * 4 + 10 * 64 * 128 * 4;
    let words = 10 * 64 * 4;
    assert_eq!(sizes.iter().sum::<u64>(), 2 * set + words);
    let with = working_parts(&s, &lanes, 4, (false, true));
    let without = working_parts(&s, &none, 4, (false, true));
    // (the sets' buffers under a granule join the step buffers' shared small allocation, whose last granule's slack
    // they may fill)
    assert!(
        with.pass_scratch.iter().sum::<u64>()
            >= without.pass_scratch.iter().sum::<u64>() + 2 * set - crate::engine::held::GRANULE,
        "the saved sets are priced"
    );
}

/// **A shared step buffer's host holds its guest**: every guest of [`SHARED_STEP_BUFFERS`] is priced by no entry of its
/// own, and its host's bytes a row are at least the guest's own (a QSA layer's query with its gate, `2 x q_heads x
/// head_dim` floats; its rows and gates and attention outputs, `q_heads x head_dim`; the n-gram layer's normed stream, a
/// read's branch rows; the routed experts' `top_k x expert_width` gate and up slots).
///
/// **Mutation.** Price `mixed` at the GDN layer's channels alone, or price a guest again: this fails.
#[test]
fn a_shared_buffers_host_holds_its_guest() {
    let s = shape();
    let l = limits(4, 128);
    let sizes = step_sizes(&s, &l, 128);
    let of = |name: &str| sizes.iter().find(|(n, _)| *n == name).map(|(_, b)| *b);
    let e = &s.engine;
    let qd = u64::from(e.q_heads * e.head_dim);
    let stream = u64::from(s.stream_width());
    let slot_row = u64::from(s.top_k * s.expert_width);
    let guest = |name: &str| match name {
        "qfull" => 2 * qd,
        "normed" | "up" => stream,
        "gate" | "up_slots" => slot_row,
        _ => qd,
    } * 128
        * 4;
    for (name, host) in SHARED_STEP_BUFFERS {
        assert_eq!(of(name), None, "{name} is its host's");
        let host = of(host).expect("the host is priced");
        assert!(host >= guest(name), "{name}: {host} below {}", guest(name));
    }
}

/// **A piece's indexer scores are cut in slices that cover its rows once**, each at most the rows the buffer holds at the
/// piece's stride in whole [`SCORE_SLICE_ROWS`] (never below one), whole seats where a seat fits a slice and a seat's
/// whole tiles of 32 rows otherwise (its last run the rest).
///
/// **Mutation.** Step a long seat by the slice's rows less one, or put two seats' rows of 48 in one slice: this fails.
#[test]
fn a_pieces_scores_are_taken_in_slices_that_cover_its_rows_once() {
    for (seats, per, fit) in [
        (128, 1, 32),
        (128, 1, 1024),
        (5, 1, 0),
        (4, 32, 100),
        (3, 7, 32),
        (1, 128, 32),
        (1, 128, 4096),
        (1, 2048, 70),
        (2, 100, 32),
        (2, 48, 32),
    ] {
        let slices = step::score_slices(seats, per, fit);
        let cap = (fit / SCORE_SLICE_ROWS * SCORE_SLICE_ROWS).max(SCORE_SLICE_ROWS);
        let mut next = 0;
        for &(first, here, rows) in &slices {
            assert_eq!(
                first, next,
                "{seats} x {per}: slices in order, none skipped"
            );
            assert!(here * rows <= cap, "{seats} x {per}: a slice past its rows");
            assert!(rows == per || (here == 1 && first % per % SCORE_SLICE_ROWS == 0));
            next += here * rows;
        }
        assert_eq!(next, seats * per, "{seats} x {per}: every row once");
    }
}
