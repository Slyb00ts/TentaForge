// =============================================================================
// File: stream_routed.rs
// Description: The routed feed-forward kernels of a class-5 model (`emitter::kernels::stream_routed`, TF-P02-140
//              slice F1a) on a real card: `stream_route_logits` then `stream_route_rule`, and `stream_group`, against `tenta_schedule::routed`'s host
//              functions bit for bit, the grouped Q4_K products against the ungrouped `q4k_gemm` of each slot's expert
//              and row bit for bit at every tiling, `stream_combine` against the host combine, and a row's output the
//              same alone and in a batch through the whole road. Ignored by default (a GPU process on card 0); run by
//              name with `--ignored`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, LoadedKernel, ModuleMap};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{
    kquant_quantize_activations, kquant_silu_quantize_activations, product_launch_config, q4k_gemm,
    quantize_launch_config, repack_q4k,
};
use tenta_backend_nvidia::emitter::kernels::stream_routed::{
    LOGIT_ROW_ROWS, QuantisedRow, combine_launch_config, combine_reference, group_launch_config,
    grouped_launch_config, grouped_tiling, logit_wide, q4k_row_product, quantise_row,
    route_logits_bytes, route_logits_launch_config, route_logits_rows_launch_config,
    route_reference, route_rule_launch_config, shared_act_launch_config, stream_combine,
    stream_down, stream_gate_up, stream_group, stream_route_logits, stream_route_logits_rows,
    stream_route_rule, stream_shared_act_q8, work_list_bytes, work_words,
};
use tenta_backend_nvidia::emitter::kernels::{elementwise, k_slices, q8_gemm};
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};
use tenta_schedule::routed::{RoutedOrder, routed_order};

const HIDDEN: usize = 2048;
const WIDTH: usize = 512;
const TOP_K: usize = 8;
/// Bytes of a ggml Q4_K block of 256.
const Q4K: usize = 144;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    /// A finite half of moderate magnitude.
    fn half(&mut self) -> u16 {
        let sign = if self.next().is_multiple_of(3) {
            0x8000
        } else {
            0
        };
        sign | ((8 + self.next() % 6) as u16) << 10 | (self.next() % 1024) as u16
    }
}

/// `n` random ggml Q4_K rows of `k`.
fn random_q4k(n: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * k / 256 * Q4K);
    for _ in 0..n * k / 256 {
        let mut block = [0u8; Q4K];
        for byte in &mut block {
            *byte = (rng.next() >> 24) as u8;
        }
        block[0..2].copy_from_slice(&rng.half().to_le_bytes());
        block[2..4].copy_from_slice(&rng.half().to_le_bytes());
        out.extend_from_slice(&block);
    }
    out
}

fn random_rows(m: usize, k: usize, scale: f32, rng: &mut Rng) -> Vec<f32> {
    (0..m * k).map(|_| rng.unit() * scale).collect()
}

/// `m` rows of distinct ascending experts.
fn random_ids(m: usize, experts: usize, rng: &mut Rng) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..m {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < TOP_K {
            let e = (rng.next() % experts as u64) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        row.sort_unstable();
        ids.extend(row);
    }
    ids
}

// ---- the card ------------------------------------------------------------------------------------------------

static TARGET: std::sync::OnceLock<Target> = std::sync::OnceLock::new();

fn target() -> Target {
    *TARGET.get().unwrap_or(&Target::Sm86)
}

fn open_card() -> (Arc<Card>, ModuleMap) {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open card 0");
    let chosen = match card.info().compute_capability {
        (8, 6) => Target::Sm86,
        (8, 9) => Target::Sm89,
        (12, 1) => Target::Sm121a,
        other => panic!("no target for compute capability {other:?}"),
    };
    TARGET.set(chosen).ok();
    (card, ModuleMap::new())
}

fn load(map: &ModuleMap, card: &Arc<Card>, kernel: &PtxKernel) -> Arc<LoadedKernel> {
    map.load(card, &kernel.descriptor, &kernel.image)
        .unwrap_or_else(|e| panic!("{}: {e}", kernel.descriptor.name))
}

fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(bytes.len().max(16)).unwrap();
    buffer.write(bytes).unwrap();
    buffer
}

fn zeros(card: &Arc<Card>, bytes: usize) -> DeviceBuffer {
    let buffer = card.alloc(bytes.max(16)).unwrap();
    buffer.fill(0xff).unwrap();
    buffer
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_words(buffer: &DeviceBuffer, count: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(&mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn same(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

struct Quantised {
    xq: DeviceBuffer,
    xd: DeviceBuffer,
    xa: DeviceBuffer,
}

impl Quantised {
    fn new(card: &Arc<Card>, m: usize, k: usize) -> Self {
        Self {
            xq: card.alloc(m * k).unwrap(),
            xd: card.alloc(m * k / 8).unwrap(),
            xa: card.alloc(m * k / 8).unwrap(),
        }
    }
}

fn quantise_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    x: &DeviceBuffer,
    m: usize,
    k: usize,
) -> Quantised {
    let loaded = load(map, card, &kquant_quantize_activations(target()).unwrap());
    let out = Quantised::new(card, m, k);
    loaded
        .launch(
            &quantize_launch_config(k as u32, m as u32).unwrap(),
            &[
                Arg::Ptr(x),
                Arg::Ptr(&out.xq),
                Arg::Ptr(&out.xd),
                Arg::Ptr(&out.xa),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .unwrap();
    out
}

/// The routed weights of one layer: the router, the shared gate, and the two expert stacks (ggml bytes and their
/// repacked copies on the card).
struct Layer {
    experts: usize,
    router: Vec<f32>,
    shared_gate: Vec<f32>,
    gate_up_raw: Vec<u8>,
    router_card: DeviceBuffer,
    shared_gate_card: DeviceBuffer,
    gate_up: DeviceBuffer,
    down: DeviceBuffer,
}

impl Layer {
    fn new(card: &Arc<Card>, experts: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let router = random_rows(experts, HIDDEN, 0.05, &mut rng);
        let shared_gate = random_rows(1, HIDDEN, 0.05, &mut rng);
        // each expert's gate rows, then its up rows (a merged `ffn_gate_up_exps`)
        let gate_up_raw = random_q4k(experts * 2 * WIDTH, HIDDEN, &mut rng);
        let down_raw = random_q4k(experts * HIDDEN, WIDTH, &mut rng);
        Self {
            experts,
            router_card: upload(card, &f32_bytes(&router)),
            shared_gate_card: upload(card, &f32_bytes(&shared_gate)),
            gate_up: upload(card, &repack_q4k(&gate_up_raw, experts * 2 * WIDTH, HIDDEN)),
            down: upload(card, &repack_q4k(&down_raw, experts * HIDDEN, WIDTH)),
            router,
            shared_gate,
            gate_up_raw,
        }
    }

    const fn gate_up_bytes(&self) -> usize {
        2 * WIDTH * HIDDEN / 256 * Q4K
    }

    const fn down_bytes(&self) -> usize {
        HIDDEN * WIDTH / 256 * Q4K
    }
}

/// The route of `m` rows on the card (the tiled logits, then the rule a row): ids, weights and gate logits.
fn route_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    layer: &Layer,
    x: &DeviceBuffer,
    m: usize,
) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    let experts = layer.experts as u32;
    // the engine's choice: a decode pass's narrow blocks, a wider pass's tiles (the same chains)
    let (logits_kernel, config) = if m as u32 <= LOGIT_ROW_ROWS {
        (
            load(
                map,
                card,
                &stream_route_logits_rows(target(), experts).unwrap(),
            ),
            route_logits_rows_launch_config(m as u32, HIDDEN as u32, experts).unwrap(),
        )
    } else {
        (
            load(
                map,
                card,
                &stream_route_logits(target(), experts, logit_wide(m as u32)).unwrap(),
            ),
            route_logits_launch_config(m as u32, HIDDEN as u32, experts, logit_wide(m as u32))
                .unwrap(),
        )
    };
    let rule_kernel = load(map, card, &stream_route_rule(target(), experts).unwrap());
    let (ids, weights, gates) = (
        zeros(card, m * TOP_K * 4),
        zeros(card, m * TOP_K * 4),
        zeros(card, m * 4),
    );
    let logits = zeros(card, route_logits_bytes(m as u32, experts) as usize);
    logits_kernel
        .launch(
            &config,
            &[
                Arg::Ptr(x),
                Arg::Ptr(&layer.router_card),
                Arg::Ptr(&layer.shared_gate_card),
                Arg::Ptr(&logits),
                Arg::Ptr(&gates),
                Arg::U32(HIDDEN as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .unwrap();
    rule_kernel
        .launch(
            &route_rule_launch_config(m as u32, experts, TOP_K as u32).unwrap(),
            &[
                Arg::Ptr(&logits),
                Arg::Ptr(&ids),
                Arg::Ptr(&weights),
                Arg::U32(TOP_K as u32),
            ],
            None,
        )
        .unwrap();
    (ids, weights, gates)
}

/// The group of a pass on the card: order, slot_of, offsets, work.
struct Grouped {
    order: DeviceBuffer,
    slot_of: DeviceBuffer,
    offsets: DeviceBuffer,
    work: DeviceBuffer,
}

fn group_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    ids: &DeviceBuffer,
    m: usize,
    experts: usize,
    groups: usize,
) -> Grouped {
    group_on_card_from(card, map, ids, (m, experts, groups), 0)
}

/// [`group_on_card`] of a group's rank: its own experts `[first, first + experts)` alone.
fn group_on_card_from(
    card: &Arc<Card>,
    map: &ModuleMap,
    ids: &DeviceBuffer,
    (m, experts, groups): (usize, usize, usize),
    first: u32,
) -> Grouped {
    let loaded = load(map, card, &stream_group(target()).unwrap());
    let slots = m * TOP_K;
    let out = Grouped {
        order: zeros(card, slots * 4),
        slot_of: zeros(card, slots * 4),
        offsets: zeros(card, (experts + 1) * 4),
        work: zeros(
            card,
            work_list_bytes(slots as u32, experts as u32, groups) as usize,
        ),
    };
    loaded
        .launch(
            &group_launch_config(m as u32, experts as u32, TOP_K as u32, 8 * groups as u32)
                .unwrap(),
            &[
                Arg::Ptr(ids),
                Arg::Ptr(&out.order),
                Arg::Ptr(&out.slot_of),
                Arg::Ptr(&out.offsets),
                Arg::Ptr(&out.work),
                Arg::U32(m as u32),
                Arg::U32(TOP_K as u32),
                Arg::U32(experts as u32),
                Arg::U32(8 * groups as u32),
                Arg::U32(first),
            ],
            None,
        )
        .unwrap();
    out
}

/// Uploads a host order: `order` and the work list in the device's layout.
fn upload_order(card: &Arc<Card>, order: &RoutedOrder) -> (DeviceBuffer, DeviceBuffer) {
    (
        upload(card, &u32_bytes(&order.order)),
        upload(card, &u32_bytes(&work_words(order))),
    )
}

fn launch_config(loaded: &LoadedKernel, mut config: LaunchConfig) -> LaunchConfig {
    config.dynamic_shared_bytes = loaded.descriptor().bounds.max_dynamic_shared_bytes;
    config
}

/// The grouped gate and up products of the `m` rows `x` quantised: `gate[slots][WIDTH]`, `up[slots][WIDTH]`.
#[allow(clippy::too_many_arguments)]
fn gate_up_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    layer: &Layer,
    x: &Quantised,
    order: &DeviceBuffer,
    work: &DeviceBuffer,
    slots: usize,
    tiling: (u32, usize),
) -> (DeviceBuffer, DeviceBuffer) {
    let loaded = load(
        map,
        card,
        &stream_gate_up(target(), tiling.0, tiling.1).unwrap(),
    );
    let (gate, up) = (
        zeros(card, slots * WIDTH * 4),
        zeros(card, slots * WIDTH * 4),
    );
    let config = grouped_launch_config(
        HIDDEN as u32,
        2 * WIDTH as u32,
        slots as u32,
        layer.experts as u32,
        tiling.0,
        tiling.1,
    )
    .unwrap();
    loaded
        .launch(
            &launch_config(&loaded, config),
            &[
                Arg::Ptr(&layer.gate_up),
                Arg::Ptr(&x.xq),
                Arg::Ptr(&x.xd),
                Arg::Ptr(&x.xa),
                Arg::Ptr(&gate),
                Arg::Ptr(&up),
                Arg::Ptr(&up),
                Arg::Ptr(work),
                Arg::Ptr(order),
                Arg::U32(HIDDEN as u32),
                Arg::U32(2 * WIDTH as u32),
                Arg::U32(slots as u32),
                Arg::U32(WIDTH as u32),
                Arg::U32(WIDTH as u32),
                Arg::U32(TOP_K as u32),
            ],
            None,
        )
        .unwrap();
    (gate, up)
}

/// `silu(gate) * up` quantised for the down product.
fn silu_quantise_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    slots: usize,
) -> Quantised {
    let loaded = load(
        map,
        card,
        &kquant_silu_quantize_activations(target()).unwrap(),
    );
    let out = Quantised::new(card, slots, WIDTH);
    loaded
        .launch(
            &quantize_launch_config(WIDTH as u32, slots as u32).unwrap(),
            &[
                Arg::Ptr(gate),
                Arg::Ptr(up),
                Arg::Ptr(&out.xq),
                Arg::Ptr(&out.xd),
                Arg::Ptr(&out.xa),
                Arg::U32(WIDTH as u32),
                Arg::U32(slots as u32),
            ],
            None,
        )
        .unwrap();
    out
}

/// The grouped down products of the positions' own activations: `o[slots][HIDDEN]`.
fn down_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    layer: &Layer,
    h: &Quantised,
    work: &DeviceBuffer,
    slots: usize,
    tiling: (u32, usize),
) -> DeviceBuffer {
    let loaded = load(
        map,
        card,
        &stream_down(target(), tiling.0, tiling.1).unwrap(),
    );
    let o = zeros(card, slots * HIDDEN * 4);
    let config = grouped_launch_config(
        WIDTH as u32,
        HIDDEN as u32,
        slots as u32,
        layer.experts as u32,
        tiling.0,
        tiling.1,
    )
    .unwrap();
    loaded
        .launch(
            &launch_config(&loaded, config),
            &[
                Arg::Ptr(&layer.down),
                Arg::Ptr(&h.xq),
                Arg::Ptr(&h.xd),
                Arg::Ptr(&h.xa),
                Arg::Ptr(&o),
                Arg::Ptr(work),
                Arg::U32(WIDTH as u32),
                Arg::U32(HIDDEN as u32),
                Arg::U32(slots as u32),
            ],
            None,
        )
        .unwrap();
    o
}

/// The ungrouped `q4k_gemm` of `n` rows at `w` (an expert's alias) and `m` quantised rows: `[m][n]` bits.
#[allow(clippy::too_many_arguments)]
fn ungrouped_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    w: &DeviceBuffer,
    x: &Quantised,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<u32> {
    let (rt, groups) = (4, 4);
    let loaded = load(map, card, &q4k_gemm(target(), rt, groups).unwrap());
    let out = zeros(card, m * n * 4);
    let config = product_launch_config(k as u32, n as u32, m as u32, rt, groups).unwrap();
    loaded
        .launch(
            &launch_config(&loaded, config),
            &[
                Arg::Ptr(w),
                Arg::Ptr(&x.xq),
                Arg::Ptr(&x.xd),
                Arg::Ptr(&x.xa),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    read_words(&out, m * n)
}

/// The combine on the card.
#[allow(clippy::too_many_arguments)]
fn combine_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    o: &DeviceBuffer,
    slot_of: &DeviceBuffer,
    weights: &DeviceBuffer,
    shared: &DeviceBuffer,
    gates: &DeviceBuffer,
    m: usize,
) -> Vec<u32> {
    let loaded = load(map, card, &stream_combine(target()).unwrap());
    let out = zeros(card, m * HIDDEN * 4);
    loaded
        .launch(
            &combine_launch_config(m as u32, HIDDEN as u32, TOP_K as u32).unwrap(),
            &[
                Arg::Ptr(o),
                Arg::Ptr(slot_of),
                Arg::Ptr(weights),
                Arg::Ptr(shared),
                Arg::Ptr(gates),
                Arg::Ptr(&out),
                Arg::U32(HIDDEN as u32),
                Arg::U32(TOP_K as u32),
                Arg::U32(1),
                Arg::U32((m * HIDDEN) as u32),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    read_words(&out, m * HIDDEN)
}

// ---- the tests -------------------------------------------------------------------------------------------------

/// `stream_route_logits` (`stream_route_logits_rows` up to its eight rows, as the engine chooses) then `stream_route_rule`
/// is `tenta_schedule::routed::route_row` of the ascending logits, and the gate logit the ascending
/// product, bit for bit: ordinary rows, a zero row (every logit equal, the lowest experts chosen), a row with a
/// NaN (every weight NaN), at 1 to 9, 128, 129, 511, 512 and 2,048 rows (each tile of `logit_wide`); `stream_group` of the card's ids is `routed_order`'s order,
/// positions, offsets and work list at every token tile, and of host ids over 1,024 experts.
#[test]
#[ignore = "opens card 0"]
fn the_route_and_the_group_are_the_schedules_bits() {
    let (card, map) = open_card();
    for experts in [64usize, 256] {
        let layer = Layer::new(&card, experts, 0x7e57 ^ experts as u64);
        for m in [1usize, 3, 7, 8, 9, 128, 129, 511, 512, 2048] {
            let mut rng = Rng(0xa11ce ^ (m * 131 + experts) as u64);
            let mut x = random_rows(m, HIDDEN, 1.0, &mut rng);
            if m > 2 {
                x[HIDDEN..2 * HIDDEN].fill(0.0);
                x[2 * HIDDEN + 17] = f32::NAN;
            }
            let xb = upload(&card, &f32_bytes(&x));
            let (ids, weights, gates) = route_on_card(&card, &map, &layer, &xb, m);
            card.synchronize().unwrap();
            let (got_ids, got_weights, got_gates) = (
                read_words(&ids, m * TOP_K),
                read_words(&weights, m * TOP_K),
                read_words(&gates, m),
            );
            for row in 0..m {
                let (want, gate) = route_reference(
                    &x[row * HIDDEN..(row + 1) * HIDDEN],
                    &layer.router,
                    &layer.shared_gate,
                    TOP_K,
                );
                assert_eq!(
                    &got_ids[row * TOP_K..(row + 1) * TOP_K],
                    want.experts.as_slice(),
                    "experts {experts} m={m}: row {row}'s experts"
                );
                for (rank, w) in want.weights.iter().enumerate() {
                    assert!(
                        same(got_weights[row * TOP_K + rank], w.to_bits()),
                        "experts {experts} m={m}: row {row} rank {rank}: {} against {w}",
                        f32::from_bits(got_weights[row * TOP_K + rank])
                    );
                }
                assert!(
                    same(got_gates[row], gate.to_bits()),
                    "row {row}'s gate logit"
                );
            }
            for groups in [1usize, 2, 4] {
                let grouped = group_on_card(&card, &map, &ids, m, experts, groups);
                card.synchronize().unwrap();
                check_group(&grouped, &got_ids, m, experts, groups);
            }
            eprintln!("experts {experts} m={m}: route and group bit-exact");
        }
    }
    // the group alone over its widest shapes: 128 rows of 1,024 experts, a wide prompt pass's 2,048 rows of 256
    let mut rng = Rng(0x9e0);
    for (m, experts) in [
        (128usize, 1024usize),
        (128, 8),
        (3, 1000),
        (2048, 256),
        (1000, 64),
        (2047, 32),
    ] {
        let host_ids = random_ids(m, experts, &mut rng);
        let ids = upload(&card, &u32_bytes(&host_ids));
        for groups in [1usize, 4] {
            let grouped = group_on_card(&card, &map, &ids, m, experts, groups);
            card.synchronize().unwrap();
            check_group(&grouped, &host_ids, m, experts, groups);
        }
        eprintln!("group of host ids, m={m} experts {experts}: bit-exact");
    }
}

/// **A rank's group orders its own experts alone, the boundary between two ranks' experts exact** (design A,
/// `tp::stream_group`): the kernel's `first` word against an oracle written here from the definition, not from
/// `routed_order`. Of 256 experts, rank 0 owns 0..128 and rank 1 128..256; rows that straddle 127 and 128 (eight experts
/// ending at 127, crossing it, starting at 128, and the two ranks' ends 0 and 255) beside random rows. For each rank: each
/// own expert `e` takes the slots whose id is `first + e`, in slot order, at its offset (the counts' running sum); every
/// other slot's `slot_of` is `0xffffffff`; the work list cuts each own expert's run into tiles of `8 g` positions.
///
/// **Mutations caught** (reasoned, not run): `first` ignored (rank 1 reads ids 128.. as out of range and orders nothing,
/// or ids below 128 as its own); a bound of `<=` (expert 128 counted on rank 0 at local 128, past its offsets); a slot of
/// another rank's expert left unmarked (its `slot_of` stale).
#[test]
#[ignore = "opens card 0"]
fn a_ranks_group_orders_its_own_experts_alone() {
    const EXPERTS: usize = 256;
    const OWN: usize = 128;
    let (card, map) = open_card();
    let mut rng = Rng(0xb0_0128);
    for m in [4usize, 7, 129, 2048] {
        let mut ids = random_ids(m, EXPERTS, &mut rng);
        let straddling: [[u32; TOP_K]; 4] = [
            [120, 121, 122, 123, 124, 125, 126, 127],
            [124, 125, 126, 127, 128, 129, 130, 131],
            [128, 129, 130, 131, 132, 133, 134, 135],
            [0, 1, 2, 127, 128, 253, 254, 255],
        ];
        for (row, chosen) in straddling.iter().enumerate() {
            ids[row * TOP_K..(row + 1) * TOP_K].copy_from_slice(chosen);
        }
        let on_card = upload(&card, &u32_bytes(&ids));
        for (rank, first) in [(0usize, 0u32), (1, OWN as u32)] {
            for groups in [1usize, 4] {
                let tokens = 8 * groups as u32;
                let grouped = group_on_card_from(&card, &map, &on_card, (m, OWN, groups), first);
                card.synchronize().unwrap();
                // the oracle: own experts' slots in slot order, every other slot unplaced
                let mut runs: Vec<Vec<u32>> = vec![Vec::new(); OWN];
                for (slot, &id) in ids.iter().enumerate() {
                    if (first..first + OWN as u32).contains(&id) {
                        runs[(id - first) as usize].push(slot as u32);
                    }
                }
                let mut offsets = vec![0u32];
                let mut order = Vec::new();
                let mut slot_of = vec![0xffff_ffff_u32; ids.len()];
                let mut work = Vec::new();
                for (expert, run) in runs.iter().enumerate() {
                    let start = order.len() as u32;
                    for (at, &slot) in run.iter().enumerate() {
                        slot_of[slot as usize] = start + at as u32;
                    }
                    order.extend(run);
                    offsets.push(order.len() as u32);
                    let mut done = 0u32;
                    while done < run.len() as u32 {
                        let count = (run.len() as u32 - done).min(tokens);
                        work.extend([expert as u32, start + done, count, 0]);
                        done += tokens;
                    }
                }
                let what = format!("rank {rank} m={m} groups {groups}");
                assert!(
                    !order.is_empty() && order.len() < ids.len(),
                    "{what}: both ranks own slots"
                );
                assert_eq!(
                    read_words(&grouped.offsets, OWN + 1),
                    offsets,
                    "{what}: offsets"
                );
                assert_eq!(
                    read_words(&grouped.order, order.len()),
                    order,
                    "{what}: order"
                );
                assert_eq!(
                    read_words(&grouped.slot_of, ids.len()),
                    slot_of,
                    "{what}: slot_of"
                );
                let mut words = vec![(work.len() / 4) as u32, 0, 0, 0];
                words.extend(work);
                assert_eq!(
                    read_words(&grouped.work, words.len()),
                    words,
                    "{what}: the work list"
                );
            }
        }
        eprintln!("m={m}: both ranks' groups match the oracle at the 127/128 boundary");
    }
}

fn check_group(grouped: &Grouped, ids: &[u32], m: usize, experts: usize, groups: usize) {
    let slots = m * TOP_K;
    let want = routed_order(ids, TOP_K, experts, 8 * groups).unwrap();
    assert_eq!(read_words(&grouped.order, slots), want.order, "order");
    assert_eq!(read_words(&grouped.slot_of, slots), want.slot_of, "slot_of");
    assert_eq!(
        read_words(&grouped.offsets, experts + 1),
        want.offsets,
        "offsets"
    );
    let words = work_words(&want);
    assert_eq!(
        read_words(&grouped.work, words.len()),
        words,
        "the work list (m={m}, experts {experts}, groups {groups})"
    );
}

/// The grouped products are the ungrouped `q4k_gemm` of each slot's expert and row, bit for bit, at every tiling:
/// gate and up against the expert's `[gate | up]` matrix and the pass's rows, down against the expert's down matrix
/// and the positions' own activations; and a few outputs against the CPU definition.
#[test]
#[ignore = "opens card 0"]
fn the_grouped_products_are_the_ungrouped_products_bits() {
    let (card, map) = open_card();
    let experts = 64usize;
    let layer = Layer::new(&card, experts, 0x6e0);
    for m in [1usize, 5, 33, 128, 2048] {
        let mut rng = Rng(0xbead ^ m as u64);
        let x = random_rows(m, HIDDEN, 1.0, &mut rng);
        let ids = random_ids(m, experts, &mut rng);
        let slots = m * TOP_K;
        let xb = upload(&card, &f32_bytes(&x));
        let quantised = quantise_on_card(&card, &map, &xb, m, HIDDEN);
        let mut base: Option<(Vec<u32>, Vec<u32>)> = None;
        let mut tilings = vec![grouped_tiling(slots as u32, experts as u32)];
        tilings.extend([(1u32, 1usize), (2, 1), (4, 2), (4, 4), (8, 2)]);
        for tiling in tilings {
            let order = routed_order(&ids, TOP_K, experts, 8 * tiling.1).unwrap();
            let (order_card, work) = upload_order(&card, &order);
            let (gate, up) = gate_up_on_card(
                &card,
                &map,
                &layer,
                &quantised,
                &order_card,
                &work,
                slots,
                tiling,
            );
            let h = silu_quantise_on_card(&card, &map, &gate, &up, slots);
            let o = down_on_card(&card, &map, &layer, &h, &work, slots, tiling);
            card.synchronize().unwrap();
            let (gate_bits, up_bits, o_bits) = (
                read_words(&gate, slots * WIDTH),
                read_words(&up, slots * WIDTH),
                read_words(&o, slots * HIDDEN),
            );
            if let Some((first_gate, first_o)) = &base {
                assert_eq!(&gate_bits, first_gate, "m={m} tiling {tiling:?}: gate");
                assert_eq!(&o_bits, first_o, "m={m} tiling {tiling:?}: down");
                continue;
            }
            // each used expert's ungrouped products, row by row and position by position
            let used: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
            for &e in &used {
                let w = layer
                    .gate_up
                    .alias(e as usize * layer.gate_up_bytes(), layer.gate_up_bytes())
                    .unwrap();
                let whole = ungrouped_on_card(&card, &map, &w, &quantised, m, HIDDEN, 2 * WIDTH);
                let down_w = layer
                    .down
                    .alias(e as usize * layer.down_bytes(), layer.down_bytes())
                    .unwrap();
                let down = ungrouped_on_card(&card, &map, &down_w, &h, slots, WIDTH, HIDDEN);
                let begin = order.offsets[e as usize] as usize;
                let end = order.offsets[e as usize + 1] as usize;
                for position in begin..end {
                    let row = order.order[position] as usize / TOP_K;
                    for r in 0..WIDTH {
                        assert!(
                            same(gate_bits[position * WIDTH + r], whole[row * 2 * WIDTH + r]),
                            "m={m} expert {e} position {position}: gate row {r}"
                        );
                        assert!(
                            same(
                                up_bits[position * WIDTH + r],
                                whole[row * 2 * WIDTH + WIDTH + r]
                            ),
                            "m={m} expert {e} position {position}: up row {r}"
                        );
                    }
                    for r in 0..HIDDEN {
                        assert!(
                            same(o_bits[position * HIDDEN + r], down[position * HIDDEN + r]),
                            "m={m} expert {e} position {position}: down row {r}"
                        );
                    }
                }
            }
            // a few outputs of the first position against the CPU definition
            let first = order.order[0] as usize;
            let expert = ids[first] as usize;
            let own: QuantisedRow = quantise_row(&x[(first / TOP_K) * HIDDEN..][..HIDDEN]);
            let row_bytes = HIDDEN / 256 * Q4K;
            for r in [0usize, 7, WIDTH - 1, WIDTH, 2 * WIDTH - 1] {
                let at = (expert * 2 * WIDTH + r) * row_bytes;
                let want = q4k_row_product(&layer.gate_up_raw[at..at + row_bytes], &own);
                let got = if r < WIDTH {
                    gate_bits[r]
                } else {
                    up_bits[r - WIDTH]
                };
                assert!(
                    same(got, want.to_bits()),
                    "m={m}: row {r} against the definition"
                );
            }
            base = Some((gate_bits, o_bits));
            eprintln!("m={m} tiling {tiling:?}: every slot the ungrouped product's bits");
        }
        eprintln!("m={m}: every tiling the same bits");
    }
}

/// The whole road on the card: route, group, gate and up, `silu * up`, down, combine. The combine is the host's
/// over the card's own order and outputs, bit for bit; and a row's output is the same alone and in a batch of 33 or of
/// a wide prompt pass's 2,048 (every tiling of the grouped products, and the group's bitmap at 64 words an expert), and
/// each of the wide batch's 128-row pieces is that piece's own pass.
#[test]
#[ignore = "opens card 0"]
fn a_rows_routed_output_is_its_own_alone_and_in_a_batch() {
    let (card, map) = open_card();
    let experts = 64usize;
    let layer = Layer::new(&card, experts, 0x50);
    let mut rng = Rng(0x10e);
    for m in [33usize, 2048] {
        let x = random_rows(m, HIDDEN, 1.0, &mut rng);
        let shared = random_rows(m, HIDDEN, 1.0, &mut rng);
        let run = |rows: &[f32], shared_rows: &[f32]| -> Vec<u32> {
            let m = rows.len() / HIDDEN;
            let slots = m * TOP_K;
            let xb = upload(&card, &f32_bytes(rows));
            let (ids, weights, gates) = route_on_card(&card, &map, &layer, &xb, m);
            let tiling = grouped_tiling(slots as u32, experts as u32);
            let grouped = group_on_card(&card, &map, &ids, m, experts, tiling.1);
            let quantised = quantise_on_card(&card, &map, &xb, m, HIDDEN);
            let (gate, up) = gate_up_on_card(
                &card,
                &map,
                &layer,
                &quantised,
                &grouped.order,
                &grouped.work,
                slots,
                tiling,
            );
            let h = silu_quantise_on_card(&card, &map, &gate, &up, slots);
            let o = down_on_card(&card, &map, &layer, &h, &grouped.work, slots, tiling);
            let shared_card = upload(&card, &f32_bytes(shared_rows));
            let y = combine_on_card(
                &card,
                &map,
                &o,
                &grouped.slot_of,
                &weights,
                &shared_card,
                &gates,
                m,
            );
            // the combine against the host's, over the card's own order and outputs
            let host_ids = read_words(&ids, slots);
            let order = routed_order(&host_ids, TOP_K, experts, 8 * tiling.1).unwrap();
            let w: Vec<f32> = read_words(&weights, slots)
                .into_iter()
                .map(f32::from_bits)
                .collect();
            let o_host: Vec<f32> = read_words(&o, slots * HIDDEN)
                .into_iter()
                .map(f32::from_bits)
                .collect();
            let g: Vec<f32> = read_words(&gates, m)
                .into_iter()
                .map(f32::from_bits)
                .collect();
            let want = combine_reference(&order, &w, &o_host, HIDDEN, shared_rows, &g).unwrap();
            assert!(
                y.iter().zip(&want).all(|(a, b)| same(*a, b.to_bits())),
                "m={m}: the combine against the host's"
            );
            y
        };
        let batch = run(&x, &shared);
        for row in [0usize, 16, m - 1] {
            let alone = run(
                &x[row * HIDDEN..(row + 1) * HIDDEN],
                &shared[row * HIDDEN..(row + 1) * HIDDEN],
            );
            assert_eq!(
                alone,
                batch[row * HIDDEN..(row + 1) * HIDDEN].to_vec(),
                "row {row} alone against the batch"
            );
        }
        // reversed: every row the same bits at another place
        let reversed: Vec<f32> = (0..m)
            .rev()
            .flat_map(|r| x[r * HIDDEN..(r + 1) * HIDDEN].to_vec())
            .collect();
        let reversed_shared: Vec<f32> = (0..m)
            .rev()
            .flat_map(|r| shared[r * HIDDEN..(r + 1) * HIDDEN].to_vec())
            .collect();
        let back = run(&reversed, &reversed_shared);
        for position in 0..m {
            let row = m - 1 - position;
            assert_eq!(
                back[position * HIDDEN..(position + 1) * HIDDEN],
                batch[row * HIDDEN..(row + 1) * HIDDEN],
                "row {row} reversed"
            );
        }
        // a wide pass's rows are each 128-row pass's: the batch cut in passes of 128 answers the same rows
        if m > 128 {
            for (piece, at) in (0..m).step_by(128).enumerate() {
                let end = (at + 128).min(m);
                let cut = run(
                    &x[at * HIDDEN..end * HIDDEN],
                    &shared[at * HIDDEN..end * HIDDEN],
                );
                assert_eq!(
                    cut,
                    batch[at * HIDDEN..end * HIDDEN].to_vec(),
                    "the wide pass's piece {piece} against its own pass"
                );
            }
        }
        eprintln!("the routed road: a row's output its own alone, in a batch of {m} and reversed");
    }
}

/// `planes` (`slices` planes of `count` values) summed by `sum_slices` into a new buffer.
fn summed_on_card(
    card: &Arc<Card>,
    map: &ModuleMap,
    planes: &DeviceBuffer,
    count: usize,
    slices: usize,
) -> DeviceBuffer {
    let sum = load(map, card, &k_slices::sum_slices(target()).unwrap());
    let out = zeros(card, count * 4);
    sum.launch(
        &k_slices::sum_launch_config(count as u32).unwrap(),
        &[
            Arg::Ptr(planes),
            Arg::Ptr(&out),
            Arg::U32(count as u32),
            Arg::U32(slices as u32),
        ],
        None,
    )
    .unwrap();
    out
}

/// **The shared expert's fused launches are the unfused chain's bits, alone and in a batch** (TF-P02-140, the Stream
/// engine's decode fusion): `stream_shared_act_q8` over the gate's and up's 1 and 8 slice planes (512 wide) against
/// `sum_slices` of each, `silu_gate_f32` and `q8_quantize_f32` launched in turn, every code and scale the same bits; and
/// `stream_combine` reading the down product's 1 and 2 planes against `sum_slices` and the combine over the sum, every
/// output the same bits; at one, three and eight rows, each row of the batch of eight its own alone.
///
/// **Mutation caught.** The planes summed in another order or at another plane stride, the silu's operands swapped, a
/// code block quantised across two warps' elements, the combine's shared term read from plane 0 only.
#[test]
#[ignore = "opens card 0"]
fn the_shared_experts_fused_launches_are_the_unfused_chains_bits() {
    let (card, map) = open_card();
    let t = target();
    let mut rng = Rng(0x5a17_ed00_0000_0001);
    let act = load(&map, &card, &stream_shared_act_q8(t).unwrap());
    let silu = load(&map, &card, &elementwise::silu_gate_f32(t).unwrap());
    let quant = load(&map, &card, &q8_gemm::q8_quantize_f32(t).unwrap());
    let combine = load(&map, &card, &stream_combine(t).unwrap());
    let read_bytes = |buffer: &DeviceBuffer, count: usize| {
        let mut bytes = vec![0u8; count];
        buffer.read(&mut bytes).unwrap();
        bytes
    };
    // the fused activations' codes and scales of `m` rows from `gate` and `up` planes
    let fused_act = |gate: &[f32], up: &[f32], m: usize, slices: usize| {
        let (g, u) = (
            upload(&card, &f32_bytes(gate)),
            upload(&card, &f32_bytes(up)),
        );
        let (codes, scales) = (zeros(&card, m * WIDTH), zeros(&card, m * WIDTH / 32 * 4));
        act.launch(
            &shared_act_launch_config(m as u32, WIDTH as u32).unwrap(),
            &[
                Arg::Ptr(&g),
                Arg::Ptr(&u),
                Arg::Ptr(&codes),
                Arg::Ptr(&scales),
                Arg::U32((m * WIDTH) as u32),
                Arg::U32(slices as u32),
                Arg::U32((m * WIDTH) as u32),
            ],
            None,
        )
        .unwrap();
        card.synchronize().unwrap();
        (
            read_bytes(&codes, m * WIDTH),
            read_words(&scales, m * WIDTH / 32),
        )
    };
    for slices in [1usize, 8] {
        let m = 8usize;
        let gate = random_rows(slices * m, WIDTH, 6.0, &mut rng);
        let up = random_rows(slices * m, WIDTH, 6.0, &mut rng);
        // the unfused chain
        let (g, u) = (
            upload(&card, &f32_bytes(&gate)),
            upload(&card, &f32_bytes(&up)),
        );
        let count = m * WIDTH;
        let (g, u) = if slices > 1 {
            (
                summed_on_card(&card, &map, &g, count, slices),
                summed_on_card(&card, &map, &u, count, slices),
            )
        } else {
            (g, u)
        };
        let a = zeros(&card, count * 4);
        silu.launch(
            &LaunchConfig {
                grid: [(count as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
                dynamic_shared_bytes: 0,
            },
            &[
                Arg::Ptr(&g),
                Arg::Ptr(&u),
                Arg::Ptr(&a),
                Arg::U32(count as u32),
            ],
            None,
        )
        .unwrap();
        let (codes, scales) = (zeros(&card, count), zeros(&card, count / 32 * 4));
        quant
            .launch(
                &q8_gemm::quantize_launch_config(WIDTH as u32, m as u32).unwrap(),
                &[
                    Arg::Ptr(&a),
                    Arg::Ptr(&codes),
                    Arg::Ptr(&scales),
                    Arg::U32(WIDTH as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let (want_codes, want_scales) =
            (read_bytes(&codes, count), read_words(&scales, count / 32));
        let (got_codes, got_scales) = fused_act(&gate, &up, m, slices);
        assert_eq!(got_codes, want_codes, "{slices} slices: the codes");
        assert!(
            got_scales
                .iter()
                .zip(&want_scales)
                .all(|(a, b)| same(*a, *b)),
            "{slices} slices: the scales"
        );
        // a batch's rows: the first one, three and each row alone
        for rows in [(0usize, 1usize), (2, 3), (5, 1), (7, 1)] {
            let cut = |planes: &[f32]| -> Vec<f32> {
                (0..slices)
                    .flat_map(|s| {
                        planes[(s * m + rows.0) * WIDTH..(s * m + rows.0 + rows.1) * WIDTH].to_vec()
                    })
                    .collect()
            };
            let (c, sc) = fused_act(&cut(&gate), &cut(&up), rows.1, slices);
            assert_eq!(
                c,
                want_codes[rows.0 * WIDTH..(rows.0 + rows.1) * WIDTH],
                "{slices} slices: rows {rows:?}' codes"
            );
            assert!(
                sc.iter()
                    .zip(&want_scales[rows.0 * WIDTH / 32..])
                    .all(|(a, b)| same(*a, *b)),
                "{slices} slices: rows {rows:?}' scales"
            );
        }
    }
    // the combine over the down product's planes
    for slices in [1usize, 2] {
        for m in [1usize, 3, 8] {
            let positions = m * TOP_K;
            let o = upload(
                &card,
                &f32_bytes(&random_rows(positions, HIDDEN, 3.0, &mut rng)),
            );
            let slot_of: Vec<u32> = (0..positions as u32).rev().collect();
            let slot_of = upload(&card, &u32_bytes(&slot_of));
            let weights = upload(&card, &f32_bytes(&random_rows(m, TOP_K, 1.0, &mut rng)));
            let gates = upload(&card, &f32_bytes(&random_rows(m, 1, 4.0, &mut rng)));
            let planes = upload(
                &card,
                &f32_bytes(&random_rows(slices * m, HIDDEN, 5.0, &mut rng)),
            );
            let shared = if slices > 1 {
                summed_on_card(&card, &map, &planes, m * HIDDEN, slices)
            } else {
                upload(&card, &[])
            };
            let run = |shared: &DeviceBuffer, slices: usize| {
                let out = zeros(&card, m * HIDDEN * 4);
                combine
                    .launch(
                        &combine_launch_config(m as u32, HIDDEN as u32, TOP_K as u32).unwrap(),
                        &[
                            Arg::Ptr(&o),
                            Arg::Ptr(&slot_of),
                            Arg::Ptr(&weights),
                            Arg::Ptr(shared),
                            Arg::Ptr(&gates),
                            Arg::Ptr(&out),
                            Arg::U32(HIDDEN as u32),
                            Arg::U32(TOP_K as u32),
                            Arg::U32(slices as u32),
                            Arg::U32((m * HIDDEN) as u32),
                        ],
                        None,
                    )
                    .unwrap();
                card.synchronize().unwrap();
                read_words(&out, m * HIDDEN)
            };
            let fused = run(&planes, slices);
            let chain = if slices > 1 {
                run(&shared, 1)
            } else {
                fused.clone()
            };
            assert_eq!(fused, chain, "the combine over {slices} planes, {m} rows");
        }
    }
    eprintln!(
        "{t:?}: the shared expert's fused launches are the unfused chain's bits, rows alone the batch's"
    );
}

/// **Diagnostic**: a decode row's router logits (256 experts and the shared gate of 2,048), `stream_route_logits_rows`
/// against the tiled `stream_route_logits`, the router rotated over `COPIES` copies (32: 64 MB, past the L2, so each
/// launch reads its 2 MB from memory; 1: the router in the L2). The printed figure is wall time a launch over 4,000
/// queued launches after 20,000 to raise the clock, so a short kernel's figure holds its launches' issue too; the
/// kernel's own time is read under `nsys` (`cuda_gpu_kern_sum`).
#[test]
#[ignore = "opens card 0"]
fn the_decode_router_times() {
    const COPIES: usize = 32;
    let (card, map) = open_card();
    let experts = 256u32;
    let mut rng = Rng(0x7140);
    let copies: Vec<(DeviceBuffer, DeviceBuffer)> = (0..COPIES)
        .map(|_| {
            (
                upload(&card, &f32_bytes(&random_rows(256, HIDDEN, 0.05, &mut rng))),
                upload(&card, &f32_bytes(&random_rows(1, HIDDEN, 0.05, &mut rng))),
            )
        })
        .collect();
    let x = upload(&card, &f32_bytes(&random_rows(1, HIDDEN, 1.0, &mut rng)));
    let logits = zeros(&card, route_logits_bytes(1, experts) as usize);
    let gates = zeros(&card, 16);
    for (name, kernel, config) in [
        (
            "rows",
            load(
                &map,
                &card,
                &stream_route_logits_rows(target(), experts).unwrap(),
            ),
            route_logits_rows_launch_config(1, HIDDEN as u32, experts).unwrap(),
        ),
        (
            "tiled",
            load(
                &map,
                &card,
                &stream_route_logits(target(), experts, logit_wide(1)).unwrap(),
            ),
            route_logits_launch_config(1, HIDDEN as u32, experts, logit_wide(1)).unwrap(),
        ),
    ] {
        let run = |i: usize| {
            kernel
                .launch(
                    &config,
                    &[
                        Arg::Ptr(&x),
                        Arg::Ptr(&copies[i % COPIES].0),
                        Arg::Ptr(&copies[i % COPIES].1),
                        Arg::Ptr(&logits),
                        Arg::Ptr(&gates),
                        Arg::U32(HIDDEN as u32),
                        Arg::U32(1),
                    ],
                    None,
                )
                .unwrap();
        };
        for i in 0..20_000 {
            run(i);
        }
        card.synchronize().unwrap();
        let start = std::time::Instant::now();
        for i in 0..4000 {
            run(i);
        }
        card.synchronize().unwrap();
        eprintln!(
            "diagnostic: router of {experts} x {HIDDEN}, one row, {name}: {:.1} us a launch",
            start.elapsed().as_secs_f64() * 1e6 / 4000.0
        );
    }
}
