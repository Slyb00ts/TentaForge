// =============================================================================
// File: kv_stream_tests.rs
// Description: Tests of a pass's streamed key/value history (ADR-0069 B3, commit 3; the dense step and the hybrid
//              pass's attention layers): cached layers' appends and attention encoded by the engines' own
//              `encode_layer`, a seat with blocks spilled to the real disk tier read through the plan, the pool's copy
//              queue and the window, against the same pass with the seat resident, bit for bit; and the plan's host
//              checks (no plan where nothing is on disk, the chunk grid, a write-back on the tier refused, a recurrent
//              seat's restart over blocks on disk refused).
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu kv_stream -- --include-ignored
// =============================================================================

//! **Why cached layers and not the engines.** No dense or hybrid engine of this backend runs without a real model's
//! sealed arena (its plan is read from the resident metadata), so these tests run the lowest level that holds every
//! piece of the streamed road both engines run: their one `encode_layer` (the appends, the resident runs, the prefix
//! part, each round's cut, stage-in and parts, the combine), `StreamedPass::of` over a real `SeatPool` whose seat was
//! spilled to a real `KvDisk` by the shared spill road, the window cut and registered as `StreamWindow::cut` does, and
//! the pool's `HostCopyQueue` reading the sealed tier. A pass of several cached layers encodes them in one command
//! stream as the hybrid pass does (its attention layers the pool's ordinals, one partials buffer and one carry for
//! all). `DenseEngine::run_pass` and `HybridEngine::pass` add the layer loop (the hybrid's recurrent layers between)
//! and the set around it.

use super::*;
use crate::device_tests::open;
use crate::placement::{CacheKind, SeatPlan};
use crate::pool_spill::attach_disk_store;
use crate::pool_view::{AppleBacking, ArenaHost};
use std::time::{Duration, Instant};
use tenta_pool_runtime::spill_jobs::SpillCause;
use tenta_pool_runtime::{ArenaKind, SpillHost as _};

/// The pool's blocks: two seats of 256.
const POOL_BLOCKS: usize = 512;

/// xorshift64*: deterministic test data.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn signed_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    fn rows(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.signed_unit() * scale).collect()
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read_f32s(buffer: &MetalBuffer) -> Vec<f32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **The cached layers of a model**: its pool and each cached layer's key and value caches (`2 l`, `2 l + 1`): a dense
/// model's one layer, or a hybrid's attention layers, the pool's ordinals `0, 1, ..` (its recurrent layers hold no
/// arena, `crate::hybrid::HybridEngine`'s `ArenaHost::arenas`).
struct Cached {
    pool: SeatPool,
    caches: Vec<MetalBuffer>,
}

impl ArenaHost for Cached {
    fn pool(&self) -> &SeatPool {
        &self.pool
    }

    fn pool_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    fn arenas(&self) -> Vec<(ArenaKind, &MetalBuffer)> {
        self.caches
            .chunks(2)
            .zip(0_u32..)
            .flat_map(|(pair, layer)| {
                [
                    (ArenaKind::Key { layer }, &pair[0]),
                    (ArenaKind::Value { layer }, &pair[1]),
                ]
            })
            .collect()
    }

    fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer> {
        self.caches.iter_mut().collect()
    }

    fn replace_arenas(&mut self, _device: &MetalDevice, blocks: usize) -> AppleResult<()> {
        assert_eq!(blocks, POOL_BLOCKS, "the test's pool is cut whole");
        Ok(())
    }

    fn replace_arenas_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        _moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        self.replace_arenas(device, blocks)
    }

    fn pending_verify(&self) -> bool {
        false
    }
}

/// The heads of a case: query heads, key-value heads and their width.
#[derive(Clone, Copy, Debug)]
struct Heads {
    query: u32,
    kv: u32,
    width: u32,
}

impl Heads {
    const fn kv_elements(self) -> usize {
        (self.kv * self.width) as usize
    }

    const fn query_elements(self) -> usize {
        (self.query * self.width) as usize
    }
}

/// The test's own directory under the build directory (`runtime/target`).
fn directory() -> std::path::PathBuf {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/apple-gpu-kv-stream-test");
    std::fs::create_dir_all(&directory).expect("the test's directory");
    directory
}

/// `layers` cached layers of `heads` in `cache`, their pool cut whole; with `store`, a disk store of 128 slots attached.
fn cached(
    device: &MetalDevice,
    heads: Heads,
    cache: CacheKind,
    store: bool,
    layers: usize,
) -> Cached {
    cached_with(device, heads, cache, store, layers, POOL_BLOCKS)
}

/// [`cached`] over a pool of `pool_blocks` blocks.
fn cached_with(
    device: &MetalDevice,
    heads: Heads,
    cache: CacheKind,
    store: bool,
    layers: usize,
    pool_blocks: usize,
) -> Cached {
    let mut pool = SeatPool::new(
        device,
        heads.kv * heads.width,
        heads.width,
        SeatPlan {
            seats: 2,
            window: 4096,
            pool_blocks,
            cache,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        },
    )
    .expect("a pool");
    pool.start_lazy(pool_blocks, 2).expect("the pool cut whole");
    let paging = pool.paging();
    let caches = (0..layers)
        .flat_map(|_| {
            [
                device.allocate(paging.key_cache_bytes()).expect("keys"),
                device.allocate(paging.value_cache_bytes()).expect("values"),
            ]
        })
        .collect();
    let mut host = Cached { pool, caches };
    if store {
        let slot = (paging.key_block_bytes() + paging.value_block_bytes()) as u64;
        attach_disk_store(
            &mut host,
            &directory(),
            128 * slot * layers as u64,
            false,
            64,
        )
        .expect("the store");
    }
    host
}

/// One run's rows: its keys, values and queries.
struct Rows {
    keys: Vec<f32>,
    values: Vec<f32>,
    query: Vec<f32>,
}

fn rows_of(numbers: &mut Numbers, heads: Heads, count: usize) -> Rows {
    Rows {
        keys: numbers.rows(count * heads.kv_elements(), 2.0),
        values: numbers.rows(count * heads.kv_elements(), 1.0),
        query: numbers.rows(count * heads.query_elements(), 2.0),
    }
}

/// What a pass answered: each cached layer's attended rows, and the plan's round count and write-backs where it streamed.
struct Answer {
    attended: Vec<Vec<f32>>,
    /// The plan's rounds, its write-backs, the span's start and end, and the blocks its rounds stage.
    streamed: Option<(
        usize,
        Vec<tenta_pool_runtime::stream_plan::StagedRun>,
        u32,
        u32,
        u32,
    )>,
}

/// **One pass of seat 0's `rows` (one a cached layer) from position `first`** through the engines' own `encode_layer`
/// (their run shapes, their tables, their set), every cached layer in one command stream as the dense and the hybrid
/// pass encode them (the partials and the carry shared by the layers, each layer staged by its ordinal), through
/// `window` where the seat has blocks on disk.
#[allow(clippy::too_many_lines)]
fn pass(
    device: &MetalDevice,
    kernels: &KernelSet,
    host: &mut Cached,
    heads: Heads,
    window: Option<&mut StreamWindow>,
    (first, rows, verify): (usize, &[Rows], bool),
) -> Answer {
    let layers = host.caches.len() / 2;
    assert_eq!(rows.len(), layers, "one row set a cached layer");
    let count = rows[0].query.len() / heads.query_elements();
    host.pool
        .map_through(0, first + count)
        .expect("the pass's blocks");
    let attention = AttentionShape::new(
        heads.query,
        heads.kv,
        heads.width,
        count as u32,
        first as u32,
        (heads.width as f32).sqrt().recip(),
    )
    .expect("a shape");
    // the engines' choice (`run_pass`, the hybrid `pass`): a decode or verify row runs the chunk partials
    let split = (verify || count < crate::engine::ATTENTION_PROMPT_MIN_ROWS)
        && KernelSet::attention_chunk_serves(attention);
    let runs = vec![AttentionRun {
        append: PagedAppendShape::new(host.pool.paging(), first as u32, count as u32)
            .expect("an append"),
        attention,
        split,
        partials_at: 0,
        offset: 0,
        rows: count,
    }];
    let stream = StreamedPass::of(
        device,
        &host.pool,
        window.as_deref(),
        &[(0, first, count)],
        0,
    )
    .expect("the pass's plan");
    let streamed = stream.as_ref().map(|stream| {
        (
            stream.plan().rounds.len(),
            stream
                .plan()
                .rounds
                .iter()
                .flat_map(|round| round.write_back.clone())
                .collect(),
            stream.plan().stream_from[0],
            stream.plan().stream_until[0],
            stream
                .plan()
                .rounds
                .iter()
                .flat_map(|round| &round.stage_in)
                .map(|run| run.count)
                .sum(),
        )
    });
    let (carries, carry_bytes) = stream
        .as_ref()
        .map_or((Vec::new(), 0), |stream| stream.carries(&runs));
    assert_eq!(carries.iter().flatten().count() > 0, carry_bytes > 0);
    let mut window = window;
    let carry = window
        .as_deref_mut()
        .map(|window| window.take_carry(device, carry_bytes).expect("a carry"));
    let mut store = stream
        .as_ref()
        .and_then(|_| host.pool.jobs_mut().take_store());
    let partials = KernelSet::attention_chunk_bytes(attention).max(4);
    let outputs = count * heads.query_elements();
    // the set: the caches, then each layer's keys, values, queries and attended rows, the partials and the carry
    let mut set: Vec<MetalBuffer> = std::mem::take(&mut host.caches);
    let rows_at = |layer: usize| 2 * layers + 4 * layer;
    for layer_rows in rows {
        for bytes in [
            f32_bytes(&layer_rows.keys),
            f32_bytes(&layer_rows.values),
            f32_bytes(&layer_rows.query),
        ] {
            set.push(crate::engine::uploaded(device, &bytes).expect("rows"));
        }
        set.push(device.allocate(outputs * 4).expect("attended"));
    }
    let partials_slot = set.len();
    set.push(device.allocate(partials).expect("partials"));
    let carried = carry.is_some();
    if let Some(carry) = carry {
        set.push(carry);
    }
    let tables: Vec<MetalView<'_>> = vec![
        stream
            .as_ref()
            .and_then(|stream| stream.card_table(0))
            .map_or_else(|| host.pool.row(0), Ok)
            .expect("the run's table"),
    ];
    let window_ref = window.as_deref();
    {
        let mut batch = device.batch_with(&mut set, true).expect("a batch");
        for layer in 0..layers {
            let streamed = match (&stream, window_ref, store.as_mut()) {
                (Some(stream), Some(window), Some(store)) => Some(Streamed {
                    stream,
                    window,
                    store,
                    carry: partials_slot + 1,
                    layer,
                }),
                (None, ..) => None,
                _ => panic!("a streamed pass with its window and store"),
            };
            let at = rows_at(layer);
            encode_layer(
                &mut batch,
                kernels,
                host.pool.paging(),
                &runs,
                &tables,
                LayerSlots {
                    key_rows: at,
                    value_rows: at + 1,
                    keys: 2 * layer,
                    values: 2 * layer + 1,
                    query: at + 2,
                    attended: at + 3,
                    partials: partials_slot,
                    kv_row_bytes: heads.kv_elements() * 4,
                    query_row_bytes: heads.query_elements() * 4,
                },
                streamed,
            )
            .expect("the layer encodes");
        }
        batch.finish().expect("the pass runs");
    }
    drop(tables);
    if let Some(store) = store.take() {
        host.pool.jobs_mut().set_store(store);
    }
    if carried && let Some(window) = window {
        window.keep_carry(set.pop().expect("the carry"));
    }
    let attended = (0..layers)
        .map(|layer| read_f32s(&set[rows_at(layer) + 3])[..outputs].to_vec())
        .collect();
    set.truncate(2 * layers);
    host.caches = set;
    host.pool.set_held(0, first + count);
    Answer { attended, streamed }
}

/// Runs `work` over the layer's backing, the shared pool lent for it.
fn over_backing<R>(
    host: &mut Cached,
    device: &MetalDevice,
    work: impl FnOnce(&mut AppleBacking<'_, Cached>) -> R,
) -> R {
    let shared = host.pool_mut().lend_shared().expect("the pool is here");
    let mut backing = AppleBacking {
        shared,
        host,
        device,
    };
    let answer = work(&mut backing);
    let AppleBacking { shared, host, .. } = backing;
    host.pool_mut().return_shared(shared);
    answer
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(30)
}

/// **Spills up to `count` of seat 0's oldest unfrozen blocks below `before`** to the disk tier, landed.
fn spill(host: &mut Cached, device: &MetalDevice, before: usize, count: usize) -> usize {
    over_backing(host, device, |backing| {
        let planned = {
            let (pool, mut spill) = backing.spill_parts();
            pool.start_spill_job(&mut spill, &[(0, before)], count, SpillCause::Step)
                .expect("the spill job")
        };
        assert!(
            tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline())
                .expect("the spill landed")
        );
        planned
    })
}

/// **Fills every block of seat 0 on the disk tier back onto the card**, landed.
fn fill_back(host: &mut Cached, device: &MetalDevice) {
    over_backing(host, device, |backing| {
        let fill = backing
            .shared
            .table
            .plan_fill(0, POOL_BLOCKS)
            .expect("the fill");
        {
            let (pool, mut spill) = backing.spill_parts();
            pool.enqueue_moves(&mut spill, Vec::new(), vec![fill], SpillCause::Fill)
                .expect("the fill job");
        }
        assert!(
            tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline())
                .expect("the fill landed")
        );
    });
    assert!(!host.pool.body_on_disk(0), "every block back on the card");
}

/// The bytes positions `[first, end)` of seat 0 hold in both caches of every cached layer, read through its row.
fn position_bytes(host: &Cached, first: usize, end: usize) -> Vec<u8> {
    let paging = host.pool.paging();
    let blocks = host
        .pool
        .mapped_blocks(0, end.div_ceil(16))
        .expect("the seat's blocks on the card");
    let mut bytes = Vec::new();
    for (cache, block_bytes) in host
        .caches
        .iter()
        .zip([paging.key_block_bytes(), paging.value_block_bytes()].repeat(host.caches.len() / 2))
    {
        // a position's elements, then (FP8) its heads' scales after the block's sixteen rows of codes
        let row = paging.row_elements() as usize;
        let (element_bytes, scales) = match paging.format() {
            crate::shape::KvCacheFormat::Half => (2, 0),
            crate::shape::KvCacheFormat::Fp8 { head_width } => (1, row / head_width as usize * 4),
        };
        for position in first..end {
            let base = blocks[position / 16] as usize * block_bytes;
            let at = base + position % 16 * row * element_bytes;
            bytes.extend_from_slice(&cache.as_bytes()[at..at + row * element_bytes]);
            let at = base + 16 * row + position % 16 * scales;
            bytes.extend_from_slice(&cache.as_bytes()[at..at + scales]);
        }
    }
    bytes
}

/// One case of the streamed road.
#[derive(Clone, Copy, Debug)]
struct Case {
    heads: Heads,
    /// The cached layers a pass steps: a dense model's one, or a hybrid's attention layers (the pool's ordinals).
    layers: usize,
    cache: CacheKind,
    history: usize,
    /// The step's rows, and whether it is a verify.
    rows: usize,
    verify: bool,
    /// The positions of seat 0 published as a prefix (frozen: never spilled, the resident prefix).
    frozen: usize,
    /// Blocks spilled to the tier, and the window's slots.
    spilled: usize,
    slots: u32,
    /// Whether the plan must cut the seat's span into parts.
    parts: bool,
}

/// **A pass whose seat holds blocks on the disk tier has the resident pass's bits, and leaves the pool holding its
/// rows**: the same history written to a layer with no store (A) and to one with a store (B); B's oldest blocks
/// spilled to the tier (a published prefix staying on the card); the same step on both, A resident, B through the
/// plan, the queue and the window: every attended element equal bit for bit. No write-back is copied (the plan's
/// write-backs name card blocks alone), the step's new rows are in B's pool exactly as in A's, and after B's blocks
/// are filled back the next step (one decode row, resident on both) is equal bit for bit too.
fn streamed_matches_resident(device: &MetalDevice, kernels: &KernelSet, case: Case, seed: u64) {
    let label = format!("{case:?}");
    let heads = case.heads;
    let mut numbers = Numbers(seed);
    let mut layer_rows = |count: usize| -> Vec<Rows> {
        (0..case.layers)
            .map(|_| rows_of(&mut numbers, heads, count))
            .collect()
    };
    let history = layer_rows(case.history);
    let step = layer_rows(case.rows);
    let next = layer_rows(1);
    let mut resident = cached(device, heads, case.cache, false, case.layers);
    let mut stored = cached(device, heads, case.cache, true, case.layers);
    let mut window = StreamWindow::cut(
        device,
        &stored.pool,
        case.slots,
        64,
        crate::shape::prompt_carry_bytes(heads.query as usize, 64, heads.width as usize),
    )
    .expect("the window");
    pass(
        device,
        kernels,
        &mut resident,
        heads,
        None,
        (0, &history, false),
    );
    let written = pass(
        device,
        kernels,
        &mut stored,
        heads,
        Some(&mut window),
        (0, &history, false),
    );
    assert!(written.streamed.is_none(), "{label}: nothing on disk yet");
    if case.frozen > 0 {
        stored
            .pool
            .share(0, case.frozen)
            .expect("a published prefix");
    }
    // the keep tail of the attach's rule (64-position steps: five blocks) stays on the card
    let before = case.history / 16 - 5;
    assert_eq!(
        spill(&mut stored, device, before, case.spilled),
        case.spilled,
        "{label}: the spill"
    );
    assert!(stored.pool.body_on_disk(0), "{label}: blocks on disk");
    let card = pass(
        device,
        kernels,
        &mut resident,
        heads,
        None,
        (case.history, &step, case.verify),
    );
    let disk = pass(
        device,
        kernels,
        &mut stored,
        heads,
        Some(&mut window),
        (case.history, &step, case.verify),
    );
    let (rounds, write_back, from, until, staged) = disk.streamed.expect("the pass streamed");
    // the room road's spill leaves the newest blocks on the card: a resident tail, attended in place, staged by no
    // round (the span's blocks, each once, and none from its end on)
    let reach = (case.history + case.rows).div_ceil(16) as u32 * 16;
    assert!(
        until < reach,
        "{label}: a resident tail from {until} before {reach}"
    );
    assert_eq!(until % 64, 0, "{label}: the tail begins on the chunk grid");
    assert_eq!(
        staged,
        (until - from) / 16,
        "{label}: only the span's blocks are staged"
    );
    assert_eq!(rounds > 1, case.parts, "{label}: {rounds} rounds");
    // a published prefix of a chunk or more is read in place, as the span's first part
    assert_eq!(
        from,
        case.frozen as u32 / 64 * 64,
        "{label}: the span's start"
    );
    let store_first = stored.pool.store_base().expect("a store");
    assert!(
        write_back
            .iter()
            .all(|run| run.store_first + run.count <= store_first),
        "{label}: a write-back names card blocks alone, and none is copied"
    );
    for (layer, (card, disk)) in card.attended.iter().zip(&disk.attended).enumerate() {
        for (index, (left, right)) in card.iter().zip(disk).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "{label}: layer {layer}'s element {index} streamed against resident"
            );
        }
    }
    fill_back(&mut stored, device);
    let end = case.history + case.rows;
    assert!(
        position_bytes(&resident, case.history, end) == position_bytes(&stored, case.history, end),
        "{label}: the pool holds the step's rows"
    );
    let card = pass(
        device,
        kernels,
        &mut resident,
        heads,
        None,
        (end, &next, false),
    );
    let after = pass(
        device,
        kernels,
        &mut stored,
        heads,
        None,
        (end, &next, false),
    );
    assert!(
        after.streamed.is_none(),
        "{label}: filled back, read in place"
    );
    for (layer, (card, after)) in card.attended.iter().zip(&after.attended).enumerate() {
        for (index, (left, right)) in card.iter().zip(after).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "{label}: the next step's layer {layer} element {index}"
            );
        }
    }
}

const NARROW: Heads = Heads {
    query: 32,
    kv: 8,
    width: 128,
};

const WIDE: Heads = Heads {
    query: 16,
    kv: 4,
    width: 256,
};

/// **Decode and verify rows of a seat on the disk tier have the resident bits** (half and FP8 caches, heads of 128
/// and 256): a span the window holds whole (one round, from position 0), a span past it in parts of whole chunks, and
/// a published prefix read in place as the first part with its last card blocks staged from the pool.
///
/// **Mutation.** Each failed this test: the stage-in dropped (the window read stale); the resident prefix's part
/// skipped; the plan cut on a split of one block (16 positions) instead of one chunk; the on-disk check dropped.
#[test]
#[ignore = "opens the Metal device"]
fn decode_and_verify_rows_of_a_seat_on_disk_have_the_resident_bits() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let cases = [
        // one decode row, the span whole in the window
        Case {
            heads: NARROW,
            layers: 1,
            cache: CacheKind::Half,
            history: 600,
            rows: 1,
            verify: false,
            frozen: 0,
            spilled: 24,
            slots: 64,
            parts: false,
        },
        // one decode row, past the window: parts of two chunks
        Case {
            heads: NARROW,
            layers: 1,
            cache: CacheKind::Half,
            history: 600,
            rows: 1,
            verify: false,
            frozen: 0,
            spilled: 24,
            slots: 8,
            parts: true,
        },
        // a verify run after a published prefix of six blocks (the span from block 4: blocks 4 and 5 staged from the
        // pool), in parts
        Case {
            heads: WIDE,
            layers: 1,
            cache: CacheKind::Half,
            history: 400,
            rows: 6,
            verify: true,
            frozen: 96,
            spilled: 12,
            slots: 8,
            parts: true,
        },
        // FP8, one decode row, parts
        Case {
            heads: NARROW,
            layers: 1,
            cache: CacheKind::Fp8,
            history: 520,
            rows: 1,
            verify: false,
            frozen: 0,
            spilled: 20,
            slots: 12,
            parts: true,
        },
        // FP8, a verify run of heads of 256 after a prefix, whole in the window
        Case {
            heads: WIDE,
            layers: 1,
            cache: CacheKind::Fp8,
            history: 300,
            rows: 4,
            verify: true,
            frozen: 64,
            spilled: 8,
            slots: 64,
            parts: false,
        },
    ];
    for (index, case) in cases.into_iter().enumerate() {
        streamed_matches_resident(device, kernels, case, 0x5eed_5700 + index as u64);
    }
}

/// **A prompt chunk of a seat on the disk tier has the resident bits** (the carried running maximum, sum and
/// accumulation): half and FP8, heads of 128 and 256, from position 0 whole and in parts, and after a published prefix
/// read in place (its carry written by the prefix's part, resumed by the window's).
///
/// **Mutation.** Each failed this test: the prefix part flagged last (it wrote the output and the window's part
/// restarted the sums); a window part flagged first after the prefix; a whole round flagged first after the prefix; a
/// part before the last bound to the span's end; the resident prefix's part skipped; the stage-in dropped.
#[test]
#[ignore = "opens the Metal device"]
fn a_prompt_chunk_of_a_seat_on_disk_has_the_resident_bits() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let cases = [
        Case {
            heads: NARROW,
            layers: 1,
            cache: CacheKind::Half,
            history: 320,
            rows: 64,
            verify: false,
            frozen: 0,
            spilled: 12,
            slots: 64,
            parts: false,
        },
        Case {
            heads: NARROW,
            layers: 1,
            cache: CacheKind::Half,
            history: 320,
            rows: 64,
            verify: false,
            frozen: 0,
            spilled: 12,
            slots: 8,
            parts: true,
        },
        Case {
            heads: WIDE,
            layers: 1,
            cache: CacheKind::Half,
            history: 400,
            rows: 48,
            verify: false,
            frozen: 96,
            spilled: 12,
            slots: 8,
            parts: true,
        },
        Case {
            heads: WIDE,
            layers: 1,
            cache: CacheKind::Fp8,
            history: 320,
            rows: 64,
            verify: false,
            frozen: 128,
            spilled: 6,
            slots: 64,
            parts: false,
        },
        Case {
            heads: NARROW,
            layers: 1,
            cache: CacheKind::Fp8,
            history: 320,
            rows: 40,
            verify: false,
            frozen: 0,
            spilled: 12,
            slots: 8,
            parts: true,
        },
    ];
    for (index, case) in cases.into_iter().enumerate() {
        streamed_matches_resident(device, kernels, case, 0x5eed_9700 + index as u64);
    }
}

/// **A pass with no seat on disk builds no plan and allocates nothing**: on a pool with no store, and on one with a
/// store and a window whose seat holds every block on the card, `StreamedPass::of` answers `None` and the device holds
/// not one byte more.
///
/// **Mutation.** Drop the on-disk check (a card-only pass then asks for a window and plans): this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_pass_with_no_seat_on_disk_builds_no_plan_and_allocates_nothing() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let mut plain = cached(device, NARROW, CacheKind::Half, false, 1);
    let mut stored = cached(device, NARROW, CacheKind::Half, true, 1);
    let window = StreamWindow::cut(device, &stored.pool, 64, 64, 4).expect("the window");
    for host in [&mut plain, &mut stored] {
        host.pool.map_through(0, 600).expect("the seat's blocks");
        host.pool.set_held(0, 600);
        let before = device.device_allocated_bytes();
        for runs in [[(0, 599, 1)], [(0, 536, 64)]] {
            // with the window and without it: a card-only pass never asks for one
            for window in [Some(&window), None] {
                assert!(
                    StreamedPass::of(device, &host.pool, window, &runs, 0)
                        .expect("no refusal")
                        .is_none()
                );
            }
        }
        assert_eq!(device.device_allocated_bytes(), before, "nothing allocated");
    }
}

/// **The tier's mapping is priced as the file's, never the device's** (`decisions/ADR-0069-amendment-2026-11-25-a-tier-
/// read-in-place.md`, decisions 4 to 6): cutting a window over an unsealed tier maps its file once, there, and
/// `currentAllocatedSize` grows by the mapping's whole length, which every read of the device's count here takes out by
/// name, so the count and the room the device can give move by the window's own buffers alone; dropping the window
/// unmaps it. A sealed tier lends no file: nothing is mapped and its blocks take the copy road.
///
/// **Mutations (run).** The device count read without the mapped bytes taken out (`device_count`): the count grows by
/// the mapping. The mapped bytes never given back at the drop: the count after the drop is short by them.
#[test]
#[ignore = "opens the Metal device"]
fn a_tier_mapped_at_the_cut_is_priced_as_the_files_and_a_sealed_tier_is_never_mapped() {
    use std::sync::atomic::Ordering::Relaxed;
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let raw = || {
        crate::device::allocated_now(&crate::ffi::MtlDevice::system_default().expect("the device"))
            as u64
    };
    for sealed in [false, true] {
        let mut host = cached(device, NARROW, CacheKind::Half, false, 1);
        let paging = host.pool.paging();
        let slot = (paging.key_block_bytes() + paging.value_block_bytes()) as u64;
        attach_disk_store(&mut host, &directory(), 128 * slot, sealed, 64).expect("the store");
        let (raw_before, count_before, mapped_before) = (
            raw(),
            device.device_allocated_bytes() as u64,
            crate::device::MAPPED_FILE_BYTES.load(Relaxed),
        );
        let window = StreamWindow::cut(device, &host.pool, 64, 64, 4).expect("the window");
        let mapped = crate::device::MAPPED_FILE_BYTES.load(Relaxed) - mapped_before;
        let own = window
            .keys
            .iter()
            .chain(&window.values)
            .map(|buffer| buffer.allocated_bytes() as u64)
            .sum::<u64>()
            + window
                .carry
                .as_ref()
                .map_or(0, |carry| carry.allocated_bytes() as u64);
        assert_eq!(
            window.reads_in_place(),
            !sealed,
            "sealed={sealed}: mapped exactly where unsealed"
        );
        if sealed {
            assert_eq!(mapped, 0, "a sealed tier is never mapped");
        } else {
            let length = window.mapped.as_ref().expect("the mapping").length() as u64;
            assert!(
                length >= 128 * slot,
                "the tier's whole file is mapped: {length}"
            );
            assert_eq!(mapped, length, "the mapping is named by its length");
            assert_eq!(
                raw() - raw_before,
                own + length,
                "the device's own counter counts the no-copy buffer's whole length"
            );
        }
        assert_eq!(
            device.device_allocated_bytes() as u64 - count_before,
            own,
            "sealed={sealed}: the device's count, the mapping taken out, grows by the window's own buffers alone"
        );
        drop(window);
        assert_eq!(
            crate::device::MAPPED_FILE_BYTES.load(Relaxed),
            mapped_before,
            "the drop unmaps and gives the name back"
        );
        // the window's own buffers may stay in the device's reuse pool; the mapping's length leaves the device's own
        // counter with the buffer over it, and the count reads what is left exactly as the counter does
        assert_eq!(
            device.device_allocated_bytes() as u64 - count_before,
            raw() - raw_before,
            "sealed={sealed}: after the drop the device's count and its own counter agree: the buffer over the mapping is gone"
        );
        assert!(
            raw() - raw_before <= own,
            "sealed={sealed}: no part of the mapping is still counted"
        );
    }
}

/// A hybrid's attention heads of 256 (two key-value heads, as the Qwen3.5 and Qwen3-Next attention layers).
const HYBRID_WIDE: Heads = Heads {
    query: 16,
    kv: 2,
    width: 256,
};

/// A hybrid's attention heads of 128.
const HYBRID_NARROW: Heads = Heads {
    query: 8,
    kv: 2,
    width: 128,
};

/// **The hybrid pass's attention layers of a seat on the disk tier have the resident bits** (`HybridEngine::pass`, its
/// step, prompt and `verify_batch`): two and three attention layers of one pool (a hybrid's recurrent layers hold no
/// arena, so its attention layers are the pool's ordinals), each with its own history, encoded in one command stream
/// as the hybrid pass encodes them (one partials buffer and one carry for every layer, each layer's rounds staged from
/// its own arenas by its ordinal); decode, verify and a prompt chunk, half and FP8, heads of 128 and 256, the window
/// whole and in parts, with and without a published prefix. The recurrent layers are not on this road: their state is
/// not in the pool's blocks.
///
/// **Mutation.** Each failed this test: every layer staged as ordinal 0 (`stage(store, round, 0, ..)`: layer 1 read
/// layer 0's history); the stage-in dropped; the resident prefix's part skipped.
#[test]
#[ignore = "opens the Metal device"]
fn hybrid_attention_layers_of_a_seat_on_disk_have_the_resident_bits() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let cases = [
        // decode, three attention layers, the span whole in the window
        Case {
            heads: HYBRID_WIDE,
            layers: 3,
            cache: CacheKind::Half,
            history: 600,
            rows: 1,
            verify: false,
            frozen: 0,
            spilled: 24,
            slots: 64,
            parts: false,
        },
        // decode, FP8, past the window
        Case {
            heads: HYBRID_NARROW,
            layers: 2,
            cache: CacheKind::Fp8,
            history: 600,
            rows: 1,
            verify: false,
            frozen: 0,
            spilled: 24,
            slots: 8,
            parts: true,
        },
        // `verify_batch`'s rows after a published prefix, in parts
        Case {
            heads: HYBRID_WIDE,
            layers: 2,
            cache: CacheKind::Half,
            history: 400,
            rows: 6,
            verify: true,
            frozen: 96,
            spilled: 12,
            slots: 8,
            parts: true,
        },
        // verify, FP8, three layers, after a prefix, whole
        Case {
            heads: HYBRID_NARROW,
            layers: 3,
            cache: CacheKind::Fp8,
            history: 300,
            rows: 4,
            verify: true,
            frozen: 64,
            spilled: 8,
            slots: 64,
            parts: false,
        },
        // a prompt chunk, FP8, after a prefix, in parts (the carry shared by the layers)
        Case {
            heads: HYBRID_WIDE,
            layers: 2,
            cache: CacheKind::Fp8,
            history: 400,
            rows: 48,
            verify: false,
            frozen: 96,
            spilled: 12,
            slots: 8,
            parts: true,
        },
        // a prompt chunk, half, from position 0, whole
        Case {
            heads: HYBRID_NARROW,
            layers: 2,
            cache: CacheKind::Half,
            history: 320,
            rows: 64,
            verify: false,
            frozen: 0,
            spilled: 12,
            slots: 64,
            parts: false,
        },
    ];
    for (index, case) in cases.into_iter().enumerate() {
        streamed_matches_resident(device, kernels, case, 0x5eed_4b00 + index as u64);
    }
}

/// **A hybrid pass whose runs' seats have nothing on disk builds no plan and allocates nothing, and a recurrent seat's
/// start again at 0 over blocks on disk lets them go and runs resident** (tiering never changes what a word answers):
/// two attention layers, two seats, seat 0's blocks spilled to the tier and seat 1 on the card. Passes of seat 1 alone
/// (a decode row, a prompt chunk), with the window and without, answer `None` and the device holds not one byte more;
/// a pass of both seats plans. `restart_lets_the_tier_go` leaves a step from where the seat stands and seat 1's start
/// again untouched; seat 0's start again gives every block back (every disk slot free again), after which its pass from
/// 0 plans nothing: the resident road, the bits of a seat that never spilled. A start again whose map cannot fit after
/// the give-back is refused with the seat untouched (still on the tier, where it stood, every slot held).
///
/// **Mutation.** Each failed this test: the runs' own on-disk check dropped (`StreamedPass::of` asked seat 1's pass for
/// a window); the give-back dropped (seat 0's pass from 0 planned a stream); the trial dropped (the refused start again
/// let the tier go).
#[test]
#[ignore = "opens the Metal device"]
fn a_hybrid_pass_with_no_run_on_disk_builds_nothing_and_a_restart_on_disk_runs_resident() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let mut host = cached(device, HYBRID_WIDE, CacheKind::Half, true, 2);
    let window = StreamWindow::cut(device, &host.pool, 64, 64, 4).expect("the window");
    for seat in [0, 1] {
        host.pool.map_through(seat, 600).expect("the seat's blocks");
        host.pool.set_held(seat, 600);
    }
    assert_eq!(spill(&mut host, device, 600 / 16 - 5, 8), 8, "the spill");
    assert!(host.pool.body_on_disk(0) && !host.pool.body_on_disk(1));
    let before = device.device_allocated_bytes();
    for runs in [[(1, 599, 1)], [(1, 536, 64)]] {
        for window in [Some(&window), None] {
            assert!(
                StreamedPass::of(device, &host.pool, window, &runs, 0)
                    .expect("no refusal")
                    .is_none()
            );
        }
    }
    assert_eq!(device.device_allocated_bytes(), before, "nothing allocated");
    assert!(
        StreamedPass::of(
            device,
            &host.pool,
            Some(&window),
            &[(0, 600, 1), (1, 600, 1)],
            0
        )
        .expect("planned")
        .is_some()
    );
    let spilled = host.pool.store_figures();
    restart_lets_the_tier_go(&mut host.pool, &[(0, 600, 601)]).expect("from where it stands");
    restart_lets_the_tier_go(&mut host.pool, &[(1, 0, 64)])
        .expect("a seat on the card starts again");
    assert_eq!(host.pool.store_figures(), spilled, "nothing given");
    assert_eq!((host.pool.held(0), host.pool.held(1)), (600, 600));
    // a start again whose map cannot fit once its blocks are given back is refused with nothing moved
    let too_far = host.pool.window() * 4;
    assert!(restart_lets_the_tier_go(&mut host.pool, &[(0, 0, too_far)]).is_err());
    assert!(
        host.pool.body_on_disk(0),
        "a refused start again keeps the seat on the tier"
    );
    assert_eq!(host.pool.held(0), 600, "and where it stood");
    assert_eq!(
        host.pool.store_figures(),
        spilled,
        "every disk slot still held"
    );
    restart_lets_the_tier_go(&mut host.pool, &[(0, 0, 64)]).expect("seat 0 starts again");
    assert!(!host.pool.body_on_disk(0), "seat 0 holds nothing on disk");
    assert_eq!(host.pool.held(0), 0);
    let (slots, free, leaving) = host.pool.store_figures();
    assert_eq!((free, leaving), (slots, 0), "every disk slot free again");
    host.pool.map_through(0, 64).expect("seat 0 from 0");
    assert!(
        StreamedPass::of(device, &host.pool, Some(&window), &[(0, 0, 64)], 0)
            .expect("no refusal")
            .is_none(),
        "a start again runs resident"
    );
}

/// **A start again over the tier whose call is longer than its keep tail gets its room before its give-back**: seat 0
/// spilled (its keep tail on the card), seat 1 beside it on the card, and a start again of seat 0 through ten blocks past
/// what its own card blocks and the pool's free ones hold. Without the room the trial refuses (nothing moved); with the
/// room road asked [`room_a_restart_asks`]'s figure (seat 1's oldest blocks spill to the tier), the trial maps, the
/// give-back runs and the seat maps its whole call from 0.
///
/// **Mutation.** Leave the trial's shortfall out of the asked reach (the road asked only for what the seat holds and
/// the free blocks): the road makes nothing, the trial still refuses and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_start_again_over_the_tier_gets_its_room_before_its_give_back() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    // 280 blocks: seat 1 fills its window beside seat 0 and leaves the pool no free block
    let mut host = cached_with(device, HYBRID_WIDE, CacheKind::Half, true, 2, 280);
    for seat in [0, 1] {
        host.pool.map_through(seat, 600).expect("the seat's blocks");
        host.pool.set_held(seat, 600);
    }
    assert_eq!(spill(&mut host, device, 600 / 16 - 5, 8), 8, "the spill");
    // the other seats take the pool down to five free blocks, so the start again needs the room road
    for seat in 1..host.pool.seats() {
        let free = host.pool.free_blocks();
        if free <= 5 {
            break;
        }
        let held = host.pool.held(seat);
        let to = (held + (free - 5) * 16).min(host.pool.window());
        host.pool.map_through(seat, to).expect("a seat beside it");
        host.pool.set_held(seat, to);
    }
    let on_disk = host.pool.blocks_on_disk(0);
    assert_eq!(on_disk, 8);
    let card = host.pool.held_blocks(0) - on_disk;
    let reach = (card + host.pool.free_blocks() + 10) * 16;
    assert!(
        reach <= host.pool.window(),
        "the fixture's window holds the call"
    );
    let steps = [(0, 0, reach)];
    assert!(
        host.pool.maps_once_given_back(&[0], &[(0, reach)]).is_err(),
        "no room before the room road"
    );
    let short = host
        .pool
        .shortfall_once_given_back(&[0], &[(0, reach)])
        .expect("the trial's count");
    assert_eq!(
        short, 10,
        "ten blocks past the card blocks and the free ones"
    );
    let asks = room_a_restart_asks(&host.pool, &steps).expect("the ask");
    assert_eq!(asks.len(), 1);
    crate::pool_view::back_for(&mut host, device, &asks).expect("the room road makes the room");
    restart_lets_the_tier_go(&mut host.pool, &steps)
        .expect("the trial maps and the seat lets the tier go");
    assert!(!host.pool.body_on_disk(0));
    host.pool
        .map_through(0, reach)
        .expect("the whole call maps from 0");
}

/// **A promise past the card under one budget is held for the card's part alone** (ADR-0069 B3, decision 9 of the
/// amendment of 2026-11-23): the table promises the one tiered seat over the card's free blocks and the disk store's
/// free slots together, and the store's part is spilled there by the room road, so the device's ledger holds only the
/// rest. A pool of 200 blocks cut whole (the tier's card), under a budget of those and forty more, with a store of 128
/// slots: seat 0's whole window of 256 blocks is the tier's, 56 past the cut, all the store's; a request the card holds
/// beside it is promised (the tiered seat gives way, its unmapped promise charged to the store first).
///
/// **Mutation.** Hold the store's part on the card too (the tiered seat's store part left in `hold_promises`'s count):
/// the ledger refuses the hold of 56 blocks past the forty, the promise comes back short and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_promise_past_the_card_holds_only_the_cards_part_under_one_budget() {
    let opened = &match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let mut host = cached_with(device, HYBRID_WIDE, CacheKind::Half, true, 2, 200);
    let page = 16_384;
    let ledger = tenta_cache::device_ledger::DeviceLedger::new();
    let paging = host.pool.paging();
    let block = (paging.key_block_bytes() + paging.value_block_bytes()) as u64 * 2;
    let committed = host.pool.committed_blocks() as u64;
    let bytes = (committed + 40) * block + 8 * page;
    host.pool
        .hold_under(&ledger, bytes, 4, page)
        .expect("the budget holds the caches as cut");
    assert_eq!(
        (
            committed,
            host.pool.store_free(),
            host.pool.tier_card_blocks()
        ),
        (200, 128, 200)
    );
    assert_eq!(
        host.pool.reserve(0, host.pool.window()).expect("an answer"),
        None,
        "the promise is held: the card's part on the ledger, the rest on the store"
    );
    assert_eq!(host.pool.tiered_seat(), Some(0));
    assert_eq!(
        host.pool.reserve(1, 16).expect("an answer"),
        None,
        "the tiered seat gives way: a request the card holds is promised beside it"
    );
    assert_eq!(host.pool.tiered_seat(), Some(0), "the tier stays seat 0's");
}

/// The plan's rows of one seat over `table` for positions `[first, end)`.
fn plan_rows(table: &[u32], first: u32, end: u32) -> Vec<StreamRow<'_>> {
    (first..end)
        .map(|position| StreamRow {
            slot: 0,
            position,
            table,
        })
        .collect()
}

/// A geometry of a store from block 512, sixteen positions a block, `slots` window slots.
const fn geometry(slots: u32, rows: usize) -> StreamGeometry {
    StreamGeometry {
        store_first: 512,
        block_positions: 16,
        window_slots: slots,
        part_rows: 64,
        table_blocks: 256,
        max_rows: rows,
    }
}

/// **Every boundary the plan answers this device lies on the 64-position chunk grid** (the coordinator's condition of
/// ADR-0069 B3 commit 3): a seat whose resident prefix ends 16, 32 and 48 positions past a chunk boundary (one, two and
/// three card blocks past it) is streamed from that chunk's start, and every part's first position and every end but
/// the span's own are whole chunks, for a decode row and a prompt chunk, the window whole and in parts. The plan is the
/// crate's (`KvStreamPlan::of` with a split of one chunk); nothing is rounded here.
///
/// **Mutation.** Plan with a split of one block (16 positions): this fails.
#[test]
fn every_boundary_of_the_plan_lies_on_the_chunk_grid() {
    for chunks in [2_u32, 5] {
        for past in [16_u32, 32, 48] {
            let lead = (chunks * 64 + past) / 16;
            // the resident prefix's card blocks, then the tier's, then the card blocks the step writes
            let table: Vec<u32> = (0..lead).chain(512..512 + 30).chain(100..110).collect();
            let history = (lead + 30) * 16;
            for (first, end) in [(history, history + 1), (history, history + 64)] {
                for slots in [8_u32, 64] {
                    let rows = plan_rows(&table, first, end);
                    let plan = checked_plan(&rows, geometry(slots, rows.len()))
                        .expect("the plan")
                        .expect("a streamed pass");
                    let from = plan.stream_from[0];
                    assert_eq!(
                        from,
                        chunks * 64,
                        "prefix past {past}: from the chunk's start"
                    );
                    assert!(plan.stream_from.iter().all(|at| *at == from));
                    for part in plan.rounds.iter().filter_map(|round| round.part) {
                        assert_eq!(part.first % 64, 0, "{part:?}");
                        assert!(part.is_last || part.end % 64 == 0, "{part:?}");
                    }
                    assert_eq!(
                        plan.rounds.iter().any(|round| round.part.is_some()),
                        slots == 8,
                        "{slots} slots"
                    );
                }
            }
        }
    }
}

/// **A write-back naming a store id is refused by name, before any dispatch**: a seat whose step writes a block on the
/// tier (a broken keep tail) is refused `INVALID` naming [`TIERED`]; the same step over a card block is planned.
///
/// **Mutation.** Drop the write-back check: this fails.
#[test]
fn a_write_back_naming_a_store_id_is_refused_by_name() {
    // the step writes position 100 (block 6), which the table names on the tier
    let table: Vec<u32> = (512..520).collect();
    let rows = plan_rows(&table, 100, 101);
    match checked_plan(&rows, geometry(64, 1)) {
        Err(AppleRefusal::InputRefused(reason)) => assert_eq!(reason, TIERED),
        other => panic!("refused by name, not {other:?}"),
    }
    let table: Vec<u32> = (512..518).chain([7, 8]).collect();
    let rows = plan_rows(&table, 100, 101);
    assert!(
        checked_plan(&rows, geometry(64, 1))
            .expect("planned")
            .is_some()
    );
}

/// **A run's prompt attention is cut by its own rows and the model's widths, at the device's bound** (the coordinator's
/// rule of 2026-11-25): the 27B shape's 24 heads of 256 at a 512-row pass in two pieces of 256, a pass of 300 whole, 400
/// as 256 and 144, 640 as two of 320; the 4B's 16 heads of 256 and the Bielik 7B and 11B's 32 heads of 128 whole at 512; no bound cuts none.
/// Mutation: cut by anything but the bound (a fixed 256 rows, the 4B in two) and this fails.
#[test]
fn a_prompt_attention_is_cut_where_its_groups_pass_the_bound() {
    let bound = Some(32_768);
    assert_eq!(super::prompt_attention_pieces(512, 24, 256, bound), 256);
    assert_eq!(super::prompt_attention_pieces(511, 24, 256, bound), 256);
    assert_eq!(super::prompt_attention_pieces(400, 24, 256, bound), 256);
    assert_eq!(super::prompt_attention_pieces(300, 24, 256, bound), 300);
    assert_eq!(super::prompt_attention_pieces(640, 24, 256, bound), 320);
    assert_eq!(super::prompt_attention_pieces(256, 24, 256, bound), 256);
    assert_eq!(super::prompt_attention_pieces(512, 16, 256, bound), 512);
    assert_eq!(super::prompt_attention_pieces(512, 32, 128, bound), 512);
    assert_eq!(super::prompt_attention_pieces(512, 24, 256, None), 512);
    assert_eq!(super::prompt_attention_pieces(1, 24, 256, bound), 1);
}
