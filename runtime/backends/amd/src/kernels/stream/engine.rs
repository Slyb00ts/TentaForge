// =============================================================================
// File: engine.rs
// Description: The Flash-Next class-5 engine on the AMD pair (ADR-0068, TF-P02-138 F3b): the four-branch f32 stream, the gated residual reads and writes and the final mixer, Gated DeltaNet at 16/48 heads, QSA's dense attention below its sparse threshold, the n-gram layer from the host table, the routed feed-forward with its sigmoid-gated shared expert, experts owned by rank e mod N with their homes on the card or in host memory, the dense part replicated on every rank, and the BF16 exchange of the routed partials.
// Example: let mut loading = StreamEngine::open(config, plan, cards)?; ...; let mut engine = loading.seal(table, ngram)?; let rows = engine.forward(&pass, LogitRows::Last)?;
// =============================================================================

//! **The composition of this first slice** (ADR-0068 §3, written down where it differs). Every rank
//! holds the whole dense part and computes it identically, so the stream is the same on every rank
//! with no exchange for the attention, the recurrence, the gated residuals, the router or the n-gram
//! layer; the experts are owned by rank `e mod N` (ADR-0068 owner decision 2) and each rank's routed
//! partial `P_r` (W4A8 §8.1-§8.2, the shared expert whole on rank 0) crosses once a routed layer,
//! rounded to BF16 (`STREAM_OP_WRITE_EXCHANGE`: `y = bf16(P_0) + bf16(P_1)`, the rank tree of a pair), and
//! every rank writes the same `R_b += 2 sigmoid(v_b) · y`. ADR-0068 §3's tensor split of the dense
//! part is the next step: it changes which rank computes which head, never the stream's values
//! beyond the exchange's rounding, and it is what takes the dense bytes off the critical path.
//!
//! **Segments and the host** (ADR-0068 §6.1's turns are the next step): a pass is cut where the
//! host acts. Segment A of layer `l` runs the previous layer's exchange write, the n-gram layer at
//! its layer, the attention-side gated read, the mixer (Gated DeltaNet or QSA), its write, the
//! feed-forward gated read, `Q8B32(x)` and the router's 513 logits into host pages; the host
//! chooses each row's experts and writes each rank's tables; segment B runs each rank's experts
//! (wherever their units live: the W4A8 programs read a unit on the card or in host memory alike)
//! and the combine into the rank's partial; the host hands each rank the other's partial.
//!
//! **A row's bits are its own** (CLAUDE.md, one path): every program computes a row from that row
//! (and its seat's state) in an order fixed by the row's own width and position; the router's
//! choice reads the row's logits alone; the experts' grouping and homes move no bit (W4A8 §8).

use std::io;

use tenta_core_types::ModelShape;

use super::route::{RankTables, RouterShape, RowRoute, rank_tables, route_row};
use super::{
    NormStrides, Operand, STREAM_OP_ADD, STREAM_OP_BROADCAST, STREAM_OP_COPY, STREAM_OP_KV_APPEND,
    STREAM_OP_MIX, STREAM_OP_ROTARY, STREAM_OP_SIGMOID_GATE, STREAM_OP_SILU, STREAM_OP_WRITE,
    STREAM_OP_WRITE_EXCHANGE, STREAM_OP_WRITE_EXCHANGE_F32, StreamDispatch, StreamRunner,
    attention, conv_causal, delta_rule, dense, norm, ops, plane_bytes, ple_conv, ple_gate, product,
    quantize,
};
use crate::kernels::w4a8::{COMBINE_SLOTS, ROWS_PER_PASS, SLOT_BYTES, TILE_PAIRS, W4a8Dispatch};
use crate::memory::MemoryBuffer;
use crate::submit::NativeContext;
use tenta_ngram::{NgramGather, NgramSeat, TableRows};

/// Bytes of one expert unit (ADR-0068 §4.1).
pub const UNIT_BYTES: usize = 2_613_248;
/// Units one home allocation holds.
const UNITS_PER_CHUNK: usize = 256;
/// The read gate's contraction padded to whole product steps.
const UP_COLUMNS: usize = 512;
/// The bump area a segment's host-written tables live in, a rank.
const TABLE_BYTES: usize = 16 << 20;
/// Bytes of a GDN window row of one layer (three channels' rows of `f32`).
const fn window_bytes(channels: usize) -> usize {
    3 * channels * 4
}

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

/// **What the engine computes**, from the model's shape (ADR-0068 §13.1) and the closed values of
/// this profile.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamConfig {
    pub hidden: usize,
    pub branches: usize,
    pub branch_rank: usize,
    pub vocabulary: usize,
    pub attends: Vec<bool>,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_base: f64,
    pub key_heads: usize,
    pub value_heads: usize,
    pub state: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub table_layer: usize,
    pub eos: u32,
    pub epsilon: f32,
}

impl StreamConfig {
    /// **The engine's reading of a routed-stream shape**; anything this slice does not compute is
    /// refused by name.
    ///
    /// # Errors
    ///
    /// A shape without the stream, recurrence or routed blocks, or one whose widths are not the
    /// ones these programs are cut for.
    pub fn of(shape: &ModelShape, eos: u32, rope_base: f64) -> io::Result<Self> {
        let stream = shape
            .stream
            .as_ref()
            .ok_or_else(|| invalid("a class-5 shape names its residual stream"))?;
        let recurrence = shape
            .recurrence
            .as_ref()
            .ok_or_else(|| invalid("a class-5 shape names its recurrence"))?;
        let moe = shape
            .moe
            .as_ref()
            .ok_or_else(|| invalid("a class-5 shape names its routed block"))?;
        let config = Self {
            hidden: shape.hidden,
            branches: stream.branches,
            branch_rank: stream.branch_rank,
            vocabulary: shape.vocabulary,
            attends: (0..shape.layers)
                .map(|layer| recurrence.attends(layer))
                .collect(),
            query_heads: shape.query_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            rotary_dim: shape.rotary_dim,
            rope_base,
            key_heads: recurrence.key_heads,
            value_heads: recurrence.value_heads,
            state: recurrence.state,
            experts: moe.expert_count,
            top_k: moe.top_k,
            expert_width: moe.expert_width,
            table_layer: stream.table_layer,
            eos,
            epsilon: shape.epsilon,
        };
        config.admit()?;
        Ok(config)
    }

    /// The widths these programs are cut for (ADR-0068 §14's gaps, closed at these values).
    fn admit(&self) -> io::Result<()> {
        let refuse = |what: &str| Err(invalid(format!("the class-5 engine computes {what}")));
        if self.branches != 4 || !self.hidden.is_multiple_of(super::STREAM_PRODUCT_STEP) {
            return refuse("four branches of whole 256-element steps");
        }
        if self.branch_rank + self.branches > UP_COLUMNS || !self.branch_rank.is_multiple_of(32) {
            return refuse("a read gate of at most 508 ranks in whole blocks");
        }
        if self.head_dim != super::STREAM_ATTENTION_HEAD
            || self.kv_heads != 2
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.rotary_dim != 64
        {
            return refuse("QSA of 256-wide heads over two key heads, 64 of them rotated");
        }
        if self.state != 128
            || !self.value_heads.is_multiple_of(self.key_heads)
            || !(self.key_heads * self.state).is_multiple_of(super::STREAM_PRODUCT_STEP)
        {
            return refuse("Gated DeltaNet of 128-wide heads, value heads a multiple of key heads");
        }
        if self.top_k > COMBINE_SLOTS || !self.expert_width.is_multiple_of(32) {
            return refuse("at most fifteen experts a row of whole 32-element blocks");
        }
        if self.table_layer >= self.attends.len() {
            return refuse("an n-gram layer inside the model");
        }
        Ok(())
    }

    const fn width(&self) -> usize {
        self.branches * self.hidden
    }

    /// The read gate's rows: the down map's ranks, then the write scalars' branches.
    const fn mix_rows(&self) -> usize {
        self.branch_rank + self.branches
    }

    const fn key_span(&self) -> usize {
        self.key_heads * self.state
    }

    const fn channels(&self) -> usize {
        2 * self.key_span() + self.value_heads * self.state
    }

    const fn inner(&self) -> usize {
        self.value_heads * self.state
    }

    const fn attention_inner(&self) -> usize {
        self.query_heads * self.head_dim
    }

    fn recurrent_layers(&self) -> usize {
        self.attends.iter().filter(|attends| !**attends).count()
    }

    fn attention_layers(&self) -> usize {
        self.attends.iter().filter(|attends| **attends).count()
    }
}

/// **A rank's share of the dense part** (ADR-0068 §3): its key heads and the value heads that read
/// them, its query heads and key/value heads, or the whole of each where the dense part is
/// replicated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Share {
    key_heads: usize,
    first_key_head: usize,
    value_heads: usize,
    query_heads: usize,
    first_query_head: usize,
    kv_heads: usize,
    first_kv_head: usize,
}

impl Share {
    /// Rank `rank` of `ranks`'s share: split by heads under a tensor composition, whole otherwise.
    fn of(config: &StreamConfig, rank: usize, ranks: usize, tensor: bool) -> io::Result<Self> {
        if !tensor || ranks == 1 {
            return Ok(Self {
                key_heads: config.key_heads,
                first_key_head: 0,
                value_heads: config.value_heads,
                query_heads: config.query_heads,
                first_query_head: 0,
                kv_heads: config.kv_heads,
                first_kv_head: 0,
            });
        }
        if !config.key_heads.is_multiple_of(ranks) || ranks > config.kv_heads {
            return Err(invalid(format!(
                "a tensor composition of {ranks} cards splits {} key heads and at most {} \
                 key/value heads in this slice",
                config.key_heads, config.kv_heads
            )));
        }
        let key_heads = config.key_heads / ranks;
        let kv_heads = config.kv_heads / ranks;
        let query_heads = config.query_heads / ranks;
        Ok(Self {
            key_heads,
            first_key_head: rank * key_heads,
            value_heads: config.value_heads / ranks,
            query_heads,
            first_query_head: rank * query_heads,
            kv_heads,
            first_kv_head: rank * kv_heads,
        })
    }

    const fn key_span(&self, config: &StreamConfig) -> usize {
        self.key_heads * config.state
    }

    const fn channels(&self, config: &StreamConfig) -> usize {
        2 * self.key_span(config) + self.value_heads * config.state
    }

    const fn inner(&self, config: &StreamConfig) -> usize {
        self.value_heads * config.state
    }

    const fn attention_inner(&self, config: &StreamConfig) -> usize {
        self.query_heads * config.head_dim
    }

    const fn kv_width(&self, config: &StreamConfig) -> usize {
        2 * self.kv_heads * config.head_dim
    }

    /// **The checkpoint's value head of this share's value head `local`** (gap G13): local value
    /// head `v` reads local key head `v mod key_heads` (the delta rule's tiling), which is the
    /// checkpoint's key head `first + v mod key_heads`; the checkpoint's value head `j` reads key
    /// head `j / ratio`, so `j = ratio (first + v mod key_heads) + v / key_heads`.
    fn value_source(&self, config: &StreamConfig, local: usize) -> usize {
        let ratio = config.value_heads / config.key_heads;
        ratio * (self.first_key_head + local % self.key_heads) + local / self.key_heads
    }
}

/// **The serving cut of an engine**: the seats, the window a seat holds, the widest pass, and how
/// many of its experts each rank homes on its card (the rest in host memory, ADR-0068 §4.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamPlan {
    /// Whether the dense part is split across the ranks by heads (ADR-0068 §3) or replicated.
    pub tensor: bool,
    /// Whether the exchange adds the ranks' partials as they are (`--exchange-precision f32`)
    /// rather than rounded to BF16 (the default, W4A8 §8.3).
    pub exchange_f32: bool,
    pub seats: usize,
    pub window: usize,
    pub max_rows: usize,
    pub card_units: Vec<usize>,
}

/// The rows a pass answers logits for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogitRows {
    /// Every row's.
    All,
    /// Each seat's last row of the pass.
    Last,
    /// None.
    None,
}

/// One row of a pass: its seat and its token; its position is where the seat stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassRow {
    pub seat: usize,
    pub token: u32,
}

/// Where a gated residual's tensors are, on a card.
#[derive(Clone, Copy, Debug, Default)]
struct ResidualAt {
    norm: u64,
    down: u64,
    up: u64,
    rows: usize,
}

#[derive(Clone, Copy, Debug)]
enum MixerAt {
    Delta {
        index: usize,
        qkv: u64,
        z: u64,
        ab: u64,
        conv: u64,
        dt_bias: u64,
        ssm_a: u64,
        norm: u64,
        out: u64,
    },
    Attention {
        index: usize,
        q: u64,
        kv: u64,
        o: u64,
        q_norm: u64,
        k_norm: u64,
    },
}

#[derive(Clone, Copy, Debug)]
struct LayerAt {
    attention_residual: ResidualAt,
    feed_forward_residual: ResidualAt,
    mixer: MixerAt,
    router: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct NgramAt {
    key: u64,
    value: u64,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv: u64,
}

/// A card's scratch, cut for `rows` rows.
struct Scratch {
    stream: MemoryBuffer,
    normed: MemoryBuffer,
    mix: MemoryBuffer,
    gated: MemoryBuffer,
    wide: MemoryBuffer,
    x: MemoryBuffer,
    x_codes: MemoryBuffer,
    x_scales: MemoryBuffer,
    y: MemoryBuffer,
    qkv: MemoryBuffer,
    z: MemoryBuffer,
    ab: MemoryBuffer,
    convolved: MemoryBuffer,
    o: MemoryBuffer,
    o_codes: MemoryBuffer,
    o_scales: MemoryBuffer,
    q: MemoryBuffer,
    kv: MemoryBuffer,
    ple_keys: MemoryBuffer,
    ple_values: MemoryBuffer,
    ple_queries: MemoryBuffer,
    a_codes: MemoryBuffer,
    a_scales: MemoryBuffer,
    expert_out: MemoryBuffer,
    head_input: MemoryBuffer,
    /// The matrix programs' operand layout of an input (the experts' or a dense plane's).
    layout_codes: MemoryBuffer,
    layout_scales: MemoryBuffer,
    /// The router's logits of the pass on the card, before their copy to the host pages.
    router: MemoryBuffer,
}

/// A card's per-seat state.
struct SeatMemory {
    states: MemoryBuffer,
    windows: MemoryBuffer,
    cache: MemoryBuffer,
    history: MemoryBuffer,
}

/// The host pages a card and the host both use.
struct HostPages {
    inputs: MemoryBuffer,
    router: MemoryBuffer,
    exchange: MemoryBuffer,
    logits: Option<MemoryBuffer>,
    tables: MemoryBuffer,
    /// Where the next table goes in [`Self::tables`].
    cursor: usize,
}

/// Offsets of the pass inputs in [`HostPages::inputs`].
struct InputLayout {
    embedded: usize,
    ngram: usize,
    positions: usize,
    slots: usize,
    records: usize,
    seats: usize,
    bytes: usize,
}

impl InputLayout {
    fn of(rows: usize, hidden: usize) -> Self {
        let embedded = 0;
        let ngram = embedded + rows * hidden * 4;
        let positions = ngram + rows * hidden * 4;
        let slots = positions + rows * 4;
        let records = slots + rows * 4;
        let seats = records + rows * 8;
        let bytes = seats + rows * 4;
        Self {
            embedded,
            ngram,
            positions,
            slots,
            records,
            seats,
            bytes,
        }
    }
}

/// One card of the composition.
struct Rank {
    index: usize,
    share: Share,
    runner: StreamRunner,
    dense: Option<MemoryBuffer>,
    layers: Vec<LayerAt>,
    final_mixer: ResidualAt,
    ngram: NgramAt,
    head: Option<u64>,
    rope: MemoryBuffer,
    /// Each layer's experts' unit addresses, zero for an expert another rank owns.
    units: Vec<Vec<u64>>,
    /// Each layer's shared expert unit's address on rank zero, zero elsewhere.
    shared_units: Vec<u64>,
    shared_chunk: Option<MemoryBuffer>,
    card_chunks: Vec<MemoryBuffer>,
    host_chunks: Vec<MemoryBuffer>,
    scratch: Scratch,
    seats: SeatMemory,
    pages: HostPages,
    /// Where each owned expert lives: `(layer, expert) → (on the card, chunk, slot)`.
    homes: std::collections::HashMap<(usize, usize), (bool, usize, usize)>,
    card_homed: usize,
    host_homed: usize,
    /// Each layer's experts this rank homes in host memory.
    host_experts: Vec<Vec<bool>>,
}

/// **What the passes read from host memory** (ADR-0068 §4.8's counters): routed slots (an expert a
/// pass) and routed pairs (a row of an expert) whose unit is host-homed, against all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HomeCounters {
    pub slots: u64,
    pub host_slots: u64,
    pub pairs: u64,
    pub host_pairs: u64,
    /// Seconds the host waited for the cards' segments, and seconds of its own work between them
    /// (the pass's inputs, the router, the tables, the exchange's copies): diagnostic.
    pub card_seconds: f64,
    pub host_seconds: f64,
    /// Segments run.
    pub segments: u64,
}

impl Rank {
    /// A table in the host pages: its bytes written now, its address answered.
    fn table(&mut self, bytes: &[u8]) -> io::Result<u64> {
        let at = self.pages.cursor.next_multiple_of(256);
        if at + bytes.len() > TABLE_BYTES {
            return Err(invalid("a segment's tables outgrew their pages"));
        }
        self.pages.tables.write(at, bytes)?;
        self.pages.cursor = at + bytes.len();
        Ok(self.pages.tables.va() + at as u64)
    }

    fn slot(&mut self, plane: u64, rows: usize) -> io::Result<u64> {
        let entry = crate::kernels::w4a8::slot_entry(plane, 0, rows as u32);
        self.table(&entry)
    }

    /// **A dense plane's input as its programs read it** ([`super::dense`]): the rows' codes and
    /// scales as they are under the vector programs, else their operand layout over the identity
    /// row list, its dispatch pushed to `plan`.
    fn dense_input(
        &mut self,
        plan: &mut Vec<StreamDispatch>,
        x: (u64, u64),
        width: usize,
        rows: usize,
    ) -> io::Result<(u64, u64)> {
        let pass = super::ExpertPass::for_rows(rows);
        let pairs = pass.covered(rows);
        let identity: Vec<u32> = (0..pairs + ROWS_PER_PASS)
            .map(|pair| if pair < rows { pair as u32 } else { 0 })
            .collect();
        let row_list = self.table(&u32_bytes(&identity))?;
        let layout = (
            self.scratch.layout_codes.va(),
            self.scratch.layout_scales.va(),
        );
        Ok(match pass.operand(row_list, x, layout, width, pairs) {
            Some(dispatch) => {
                plan.push(dispatch);
                layout
            }
            None => x,
        })
    }
}

/// **A load in progress**: the cards opened, the experts' homes cut, the dense tensors staged on
/// the host until the seal lays them out.
pub struct StreamLoading {
    config: StreamConfig,
    plan: StreamPlan,
    ranks: Vec<Rank>,
    staged: std::collections::HashMap<String, Vec<u8>>,
    embedding: Vec<u8>,
    written_units: usize,
    /// A unit tensor's bytes past its last whole unit, and the next unit's index, while its
    /// writes arrive ([`StreamLoading::write`]).
    carried: std::collections::HashMap<String, (Vec<u8>, usize)>,
}

/// **The engine**, sealed.
pub struct StreamEngine {
    config: StreamConfig,
    plan: StreamPlan,
    ranks: Vec<Rank>,
    embedding: Vec<u8>,
    table: Box<dyn TableRows>,
    ngram: NgramGather,
    seats: Vec<SeatState>,
    counters: HomeCounters,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SeatState {
    position: usize,
    ngram: NgramSeat,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_bf16(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

fn bf16_bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A zero-centred norm's effective weight `1 + w`, from its BF16 `w`.
fn centred(bytes: &[u8]) -> Vec<f32> {
    bf16s(bytes)
        .into_iter()
        .map(|w| 1.0 + bf16_to_f32(w))
        .collect()
}

fn plain(bytes: &[u8]) -> Vec<f32> {
    bf16s(bytes).into_iter().map(bf16_to_f32).collect()
}

/// A BF16 matrix scaled by a power of two: exact while no value leaves the normal range.
fn scaled(bytes: &[u8], factor: f32) -> Vec<u16> {
    bf16s(bytes)
        .into_iter()
        .map(|w| f32_to_bf16(bf16_to_f32(w) * factor))
        .collect()
}

/// The rows of an `mxfp4-unit-r16` plane (`rows × columns`) in another order: stored row group
/// `g` is source row group `order[g]`.
fn permute_row_groups(plane: &[u8], columns: usize, order: &[usize]) -> Vec<u8> {
    let group = columns / 32 * 272;
    let mut out = Vec::with_capacity(plane.len());
    for source in order {
        out.extend_from_slice(&plane[source * group..(source + 1) * group]);
    }
    out
}

/// Column blocks of an `mxfp4-unit-r16` plane (`rows × columns`) chosen and ordered, in every row
/// group: the result's block `b` is the source's block `order[b]` (a share of a contraction).
fn select_column_blocks(plane: &[u8], rows: usize, columns: usize, order: &[usize]) -> Vec<u8> {
    let blocks = columns / 32;
    let mut out = vec![0; rows.div_ceil(16) * order.len() * 272];
    for group in 0..rows.div_ceil(16) {
        for (stored, source) in order.iter().enumerate() {
            let from = (group * blocks + source) * 272;
            let to = (group * order.len() + stored) * 272;
            out[to..to + 272].copy_from_slice(&plane[from..from + 272]);
        }
    }
    out
}

impl StreamLoading {
    fn stage(&self, name: &str) -> io::Result<&[u8]> {
        self.staged
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("the class-5 load did not receive `{name}`")))
    }

    /// **A dense tensor's resident bytes** (BF16 as stored, an MXFP4 matrix in `mxfp4-unit-r16`),
    /// staged until the seal.
    pub fn dense(&mut self, name: &str, bytes: Vec<u8>) {
        self.staged.insert(name.to_owned(), bytes);
    }

    /// **A piece of a source's resident bytes, in order** (`offset` within the source): what a model
    /// load's chunks deliver, placed by the source's name. A layer's expert units are cut into units
    /// as their bytes arrive (a unit is not a whole number of chunks); the shared expert's unit, the
    /// embedding and every dense tensor are gathered whole; the MTP module's sources are not read
    /// (the drafter is F7).
    ///
    /// # Errors
    ///
    /// A piece out of order, a unit name without a layer, or a placement refused.
    pub fn write(&mut self, name: &str, offset: u64, bytes: &[u8]) -> io::Result<()> {
        if name.starts_with("mtp.") {
            return Ok(());
        }
        let units = name.ends_with(".mlp.expert_units");
        let shared = name.ends_with(".mlp.shared_expert_unit");
        if units || shared {
            let layer: usize = name
                .split('.')
                .nth(1)
                .and_then(|layer| layer.parse().ok())
                .ok_or_else(|| invalid(format!("`{name}` names no layer")))?;
            let (mut carry, mut next) = self.carried.remove(name).unwrap_or_default();
            if offset != (next * UNIT_BYTES + carry.len()) as u64 {
                return Err(invalid(format!("`{name}`'s bytes arrive out of order")));
            }
            carry.extend_from_slice(bytes);
            let mut at = 0;
            while carry.len() - at >= UNIT_BYTES {
                let unit = &carry[at..at + UNIT_BYTES];
                if shared {
                    self.shared_unit(layer, unit)?;
                } else {
                    self.unit(layer, next, unit)?;
                }
                next += 1;
                at += UNIT_BYTES;
            }
            carry.drain(..at);
            self.carried.insert(name.to_owned(), (carry, next));
            return Ok(());
        }
        let target = if name == "embed_tokens.weight" {
            &mut self.embedding
        } else {
            self.staged.entry(name.to_owned()).or_default()
        };
        if offset != target.len() as u64 {
            return Err(invalid(format!("`{name}`'s bytes arrive out of order")));
        }
        target.extend_from_slice(bytes);
        Ok(())
    }

    /// The embedding's BF16 rows, kept on the host (ADR-0068 §4.5).
    pub fn embedding(&mut self, bytes: Vec<u8>) {
        self.embedding = bytes;
    }

    /// **Expert `expert` of layer `layer`**, re-laid: into its owner's home.
    ///
    /// # Errors
    ///
    /// A unit of the wrong length, or a write refused.
    pub fn unit(&mut self, layer: usize, expert: usize, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() != UNIT_BYTES {
            return Err(invalid("an expert unit of the wrong length"));
        }
        let owner = expert % self.ranks.len();
        let rank = &mut self.ranks[owner];
        let (card, chunk, slot) = *rank
            .homes
            .get(&(layer, expert))
            .ok_or_else(|| invalid(format!("expert {expert} of layer {layer} has no home")))?;
        let buffer = if card {
            &mut rank.card_chunks[chunk]
        } else {
            &mut rank.host_chunks[chunk]
        };
        buffer.write(slot * UNIT_BYTES, bytes)?;
        self.written_units += 1;
        Ok(())
    }

    /// **Layer `layer`'s shared expert unit**, on rank zero.
    ///
    /// # Errors
    ///
    /// A unit of the wrong length, or a write refused.
    pub fn shared_unit(&mut self, layer: usize, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() != UNIT_BYTES {
            return Err(invalid("a shared unit of the wrong length"));
        }
        let rank = &mut self.ranks[0];
        let chunk = rank
            .shared_chunk
            .as_mut()
            .ok_or_else(|| invalid("rank zero holds no shared units"))?;
        chunk.write(layer * UNIT_BYTES, bytes)
    }

    /// Each rank's experts on its card and in host memory.
    #[must_use]
    pub fn homes(&self) -> Vec<(usize, usize)> {
        self.ranks
            .iter()
            .map(|rank| (rank.card_homed, rank.host_homed))
            .collect()
    }

    /// **The seal**: every dense tensor transformed into the layout its program reads (zero-centred
    /// norms as `1 + w`, the read gate's down map and write scalars scaled by `1/4`, the up map
    /// padded, the recurrence's value heads in the delta rule's order, the router with the shared
    /// gate as its last row), each rank's share of the mixers cut out, and written to every rank's
    /// card; the table's reader kept, with `ngram`, the gather of the artifact's own table (its hash from the stream
    /// block's buffers, its rows' encoding and width: ADR-0068 amendment of 2026-12-08, never assumed from one model).
    ///
    /// # Errors
    ///
    /// A missing tensor, units not all written, memory refused, or a table whose heads are not the model's width or
    /// whose end-of-text id is not the model's.
    pub fn seal(
        mut self,
        table: Box<dyn TableRows>,
        ngram: NgramGather,
    ) -> io::Result<StreamEngine> {
        let config = self.config.clone();
        if ngram.token_values() != config.hidden || ngram.hash().eos() != config.eos {
            return Err(invalid(format!(
                "the n-gram table gives {} values a token where the model is {} wide, or another end-of-text id",
                ngram.token_values(),
                config.hidden
            )));
        }
        let expected = config.attends.len() * config.experts;
        if self.written_units != expected {
            return Err(invalid(format!(
                "the class-5 load wrote {} of {expected} expert units",
                self.written_units
            )));
        }
        for index in 0..self.ranks.len() {
            let share = self.ranks[index].share;
            let image = self.rank_image(share, index == 0)?;
            let rank = &mut self.ranks[index];
            let mut arena = rank.runner.device(image.bytes.len() as u64)?;
            arena.write(0, &image.bytes)?;
            let base = arena.va();
            rank.layers = image
                .layers
                .iter()
                .map(|layer| layer.shifted(base))
                .collect();
            rank.final_mixer = image.final_mixer.shifted(base);
            rank.ngram = image.ngram.shifted(base);
            rank.head = image.head.map(|at| base + at);
            rank.dense = Some(arena);
        }
        self.staged.clear();
        Ok(StreamEngine {
            seats: vec![SeatState::default(); self.plan.seats],
            config,
            plan: self.plan,
            ranks: self.ranks,
            embedding: self.embedding,
            table,
            ngram,
            counters: HomeCounters::default(),
        })
    }

    /// **One rank's dense image**, offsets from its start: the gated residuals, the router and the
    /// n-gram layer whole, the mixers' share, the head on rank zero.
    fn rank_image(&self, share: Share, head: bool) -> io::Result<RankImage> {
        let config = &self.config;
        let mut image: Vec<u8> = Vec::new();
        let mut place = |bytes: &[u8]| -> u64 {
            let at = image.len().next_multiple_of(4_096);
            image.resize(at, 0);
            image.extend_from_slice(bytes);
            at as u64
        };
        let width = config.width();
        let hidden = config.hidden;
        let residual = |prefix: &str,
                        inject: bool,
                        place: &mut dyn FnMut(&[u8]) -> u64|
         -> io::Result<ResidualAt> {
            let norm = centred(self.stage(&format!("{prefix}.hc_norm.weight"))?);
            let mut down = scaled(
                self.stage(&format!("{prefix}.input_mix_weight_down.weight"))?,
                0.25,
            );
            let mut rows = config.branch_rank;
            if inject {
                down.extend(scaled(
                    self.stage(&format!("{prefix}.block_inject_weight.weight"))?,
                    0.25,
                ));
                rows += config.branches;
            }
            let up = bf16s(self.stage(&format!("{prefix}.input_mix_weight_up.weight"))?);
            let mut padded = vec![0_u16; width * UP_COLUMNS];
            for row in 0..width {
                padded[row * UP_COLUMNS..row * UP_COLUMNS + config.branch_rank]
                    .copy_from_slice(&up[row * config.branch_rank..(row + 1) * config.branch_rank]);
            }
            Ok(ResidualAt {
                norm: place(&f32_bytes(&norm)),
                down: place(&bf16_bytes(&down)),
                up: place(&bf16_bytes(&padded)),
                rows,
            })
        };
        let value_order: Vec<usize> = (0..share.value_heads)
            .map(|local| share.value_source(config, local))
            .collect();
        let state = config.state;
        let head_dim = config.head_dim;
        let mut layers = Vec::with_capacity(config.attends.len());
        let (mut deltas, mut attentions) = (0, 0);
        for (layer, attends) in config.attends.iter().enumerate() {
            let prefix = format!("layers.{layer}");
            let attention_residual =
                residual(&format!("{prefix}.attn_hyper_connection"), true, &mut place)?;
            let feed_forward_residual =
                residual(&format!("{prefix}.mlp_hyper_connection"), true, &mut place)?;
            let mixer = if *attends {
                let at = format!("{prefix}.self_attn");
                // a query head is 512 rows (its query, then its gate): 32 groups of sixteen
                let groups_per_query = 2 * head_dim / 16;
                let q_order: Vec<usize> = (share.first_query_head
                    ..share.first_query_head + share.query_heads)
                    .flat_map(|head| {
                        (0..groups_per_query).map(move |g| head * groups_per_query + g)
                    })
                    .collect();
                let q = permute_row_groups(
                    self.stage(&format!("{at}.q_proj.weight"))?,
                    hidden,
                    &q_order,
                );
                let groups_per_kv = head_dim / 16;
                let kv_order: Vec<usize> = (share.first_kv_head
                    ..share.first_kv_head + share.kv_heads)
                    .flat_map(|head| (0..groups_per_kv).map(move |g| head * groups_per_kv + g))
                    .collect();
                let mut kv = permute_row_groups(
                    self.stage(&format!("{at}.k_proj.weight"))?,
                    hidden,
                    &kv_order,
                );
                kv.extend(permute_row_groups(
                    self.stage(&format!("{at}.v_proj.weight"))?,
                    hidden,
                    &kv_order,
                ));
                let blocks_per_head = head_dim / 32;
                let o_order: Vec<usize> = (share.first_query_head
                    ..share.first_query_head + share.query_heads)
                    .flat_map(|head| (0..blocks_per_head).map(move |b| head * blocks_per_head + b))
                    .collect();
                let o = select_column_blocks(
                    self.stage(&format!("{at}.o_proj.weight"))?,
                    hidden,
                    config.attention_inner(),
                    &o_order,
                );
                let q_norm = centred(self.stage(&format!("{at}.q_norm.weight"))?);
                let k_norm = centred(self.stage(&format!("{at}.k_norm.weight"))?);
                attentions += 1;
                MixerAt::Attention {
                    index: attentions - 1,
                    q: place(&q),
                    kv: place(&kv),
                    o: place(&o),
                    q_norm: place(&f32_bytes(&q_norm)),
                    k_norm: place(&f32_bytes(&k_norm)),
                }
            } else {
                let at = format!("{prefix}.linear_attn");
                let key_groups = config.key_span() / 16;
                let head_groups = state / 16;
                let key_heads: Vec<usize> =
                    (share.first_key_head..share.first_key_head + share.key_heads).collect();
                let mut order: Vec<usize> = Vec::new();
                for part in 0..2 {
                    for head in &key_heads {
                        order.extend(
                            (0..head_groups).map(|g| part * key_groups + head * head_groups + g),
                        );
                    }
                }
                for source in &value_order {
                    order.extend(
                        (0..head_groups).map(|g| 2 * key_groups + source * head_groups + g),
                    );
                }
                let qkv = permute_row_groups(
                    self.stage(&format!("{at}.in_proj_qkv.weight"))?,
                    hidden,
                    &order,
                );
                let z_order: Vec<usize> = value_order
                    .iter()
                    .flat_map(|source| (0..head_groups).map(move |g| source * head_groups + g))
                    .collect();
                let z = permute_row_groups(
                    self.stage(&format!("{at}.in_proj_z.weight"))?,
                    hidden,
                    &z_order,
                );
                let blocks_per_head = state / 32;
                let out_order: Vec<usize> = value_order
                    .iter()
                    .flat_map(|source| {
                        (0..blocks_per_head).map(move |b| source * blocks_per_head + b)
                    })
                    .collect();
                let out = select_column_blocks(
                    self.stage(&format!("{at}.out_proj.weight"))?,
                    hidden,
                    config.inner(),
                    &out_order,
                );
                let a = bf16s(self.stage(&format!("{at}.in_proj_a.weight"))?);
                let b = bf16s(self.stage(&format!("{at}.in_proj_b.weight"))?);
                let mut ab = Vec::with_capacity(2 * share.value_heads * hidden);
                for source in &value_order {
                    ab.extend_from_slice(&a[source * hidden..(source + 1) * hidden]);
                }
                for source in &value_order {
                    ab.extend_from_slice(&b[source * hidden..(source + 1) * hidden]);
                }
                let conv = plain(self.stage(&format!("{at}.conv1d.weight"))?);
                let channels = share.channels(config);
                let local_key_span = share.key_span(config);
                let mut conv_stored = vec![0.0_f32; channels * 4];
                for channel in 0..channels {
                    let source = if channel < 2 * local_key_span {
                        let part = channel / local_key_span;
                        let within = channel % local_key_span;
                        part * config.key_span() + share.first_key_head * state + within
                    } else {
                        let value = channel - 2 * local_key_span;
                        2 * config.key_span() + value_order[value / state] * state + value % state
                    };
                    conv_stored[channel * 4..channel * 4 + 4]
                        .copy_from_slice(&conv[source * 4..source * 4 + 4]);
                }
                let a_log = plain(self.stage(&format!("{at}.A_log"))?);
                let dt_bias = plain(self.stage(&format!("{at}.dt_bias"))?);
                let ssm_a: Vec<f32> = value_order
                    .iter()
                    .map(|source| -(f64::from(a_log[*source]).exp() as f32))
                    .collect();
                let dt: Vec<f32> = value_order.iter().map(|source| dt_bias[*source]).collect();
                let norm = plain(self.stage(&format!("{at}.norm.weight"))?);
                deltas += 1;
                MixerAt::Delta {
                    index: deltas - 1,
                    qkv: place(&qkv),
                    z: place(&z),
                    ab: place(&bf16_bytes(&ab)),
                    conv: place(&f32_bytes(&conv_stored)),
                    dt_bias: place(&f32_bytes(&dt)),
                    ssm_a: place(&f32_bytes(&ssm_a)),
                    norm: place(&f32_bytes(&norm)),
                    out: place(&out),
                }
            };
            let mut router = self.stage(&format!("{prefix}.mlp.gate.weight"))?.to_vec();
            router
                .extend_from_slice(self.stage(&format!("{prefix}.mlp.shared_expert_gate.weight"))?);
            layers.push(LayerAt {
                attention_residual,
                feed_forward_residual,
                mixer,
                router: place(&router),
            });
        }
        let final_mixer = residual("hyper_connection_mixer", false, &mut place)?;
        let ple = format!("layers.{}.ple", config.table_layer);
        let ngram = NgramAt {
            key: place(self.stage(&format!("{ple}.key_proj.weight"))?),
            value: place(self.stage(&format!("{ple}.value_proj.weight"))?),
            norm_key: place(&f32_bytes(&centred(
                self.stage(&format!("{ple}.norm_key.weight"))?,
            ))),
            norm_query: place(&f32_bytes(&centred(
                self.stage(&format!("{ple}.norm_query.weight"))?,
            ))),
            norm_conv: place(&f32_bytes(&centred(
                self.stage(&format!("{ple}.norm_conv.weight"))?,
            ))),
            conv: place(&f32_bytes(&plain(
                self.stage(&format!("{ple}.conv1d.weight"))?,
            ))),
        };
        let head = if head {
            Some(place(self.stage("lm_head.weight")?))
        } else {
            None
        };
        Ok(RankImage {
            bytes: image,
            layers,
            final_mixer,
            ngram,
            head,
        })
    }
}

/// One rank's dense image and where each tensor is in it.
struct RankImage {
    bytes: Vec<u8>,
    layers: Vec<LayerAt>,
    final_mixer: ResidualAt,
    ngram: NgramAt,
    head: Option<u64>,
}

impl ResidualAt {
    const fn shifted(self, base: u64) -> Self {
        Self {
            norm: base + self.norm,
            down: base + self.down,
            up: base + self.up,
            rows: self.rows,
        }
    }
}

impl NgramAt {
    const fn shifted(self, base: u64) -> Self {
        Self {
            key: base + self.key,
            value: base + self.value,
            norm_key: base + self.norm_key,
            norm_query: base + self.norm_query,
            norm_conv: base + self.norm_conv,
            conv: base + self.conv,
        }
    }
}

impl LayerAt {
    const fn shifted(self, base: u64) -> Self {
        Self {
            attention_residual: self.attention_residual.shifted(base),
            feed_forward_residual: self.feed_forward_residual.shifted(base),
            mixer: match self.mixer {
                MixerAt::Delta {
                    index,
                    qkv,
                    z,
                    ab,
                    conv,
                    dt_bias,
                    ssm_a,
                    norm,
                    out,
                } => MixerAt::Delta {
                    index,
                    qkv: base + qkv,
                    z: base + z,
                    ab: base + ab,
                    conv: base + conv,
                    dt_bias: base + dt_bias,
                    ssm_a: base + ssm_a,
                    norm: base + norm,
                    out: base + out,
                },
                MixerAt::Attention {
                    index,
                    q,
                    kv,
                    o,
                    q_norm,
                    k_norm,
                } => MixerAt::Attention {
                    index,
                    q: base + q,
                    kv: base + kv,
                    o: base + o,
                    q_norm: base + q_norm,
                    k_norm: base + k_norm,
                },
            },
            router: base + self.router,
        }
    }
}

impl StreamEngine {
    /// **Opens the composition**: a rank a card in `cards` order, each with its runner, scratch,
    /// seat state, host pages and its experts' homes (`plan.card_units[r]` of its experts on its
    /// card in layer-then-expert order, the rest in host memory).
    ///
    /// # Errors
    ///
    /// A card or memory refused, or a plan this engine cannot cut.
    pub fn open(
        config: StreamConfig,
        plan: StreamPlan,
        cards: Vec<NativeContext>,
    ) -> io::Result<StreamLoading> {
        if cards.is_empty() || plan.card_units.len() != cards.len() {
            return Err(invalid("a class-5 composition names a home budget a card"));
        }
        if plan.max_rows == 0 || plan.seats == 0 || plan.window == 0 {
            return Err(invalid("a class-5 plan holds rows, seats and a window"));
        }
        let ranks = cards.len();
        let layers = config.attends.len();
        let mut opened = Vec::with_capacity(ranks);
        for (index, context) in cards.into_iter().enumerate() {
            let share = Share::of(&config, index, ranks, plan.tensor)?;
            let runner = StreamRunner::open(context)?;
            let owned: Vec<(usize, usize)> = (0..layers)
                .flat_map(|layer| {
                    (0..config.experts)
                        .filter(move |expert| expert % ranks == index)
                        .map(move |expert| (layer, expert))
                })
                .collect();
            let card_homed = plan.card_units[index].min(owned.len());
            let host_homed = owned.len() - card_homed;
            let mut card_chunks = Vec::new();
            for chunk in 0..card_homed.div_ceil(UNITS_PER_CHUNK) {
                let units = (card_homed - chunk * UNITS_PER_CHUNK).min(UNITS_PER_CHUNK);
                card_chunks.push(runner.device((units * UNIT_BYTES) as u64)?);
            }
            let mut host_chunks = Vec::new();
            for chunk in 0..host_homed.div_ceil(UNITS_PER_CHUNK) {
                let units = (host_homed - chunk * UNITS_PER_CHUNK).min(UNITS_PER_CHUNK);
                host_chunks.push(runner.host_home((units * UNIT_BYTES) as u64)?);
            }
            let mut homes = std::collections::HashMap::with_capacity(owned.len());
            let mut units = vec![vec![0_u64; config.experts]; layers];
            let mut host_experts = vec![vec![false; config.experts]; layers];
            for (order, (layer, expert)) in owned.iter().enumerate() {
                let (card, place) = if order < card_homed {
                    (true, order)
                } else {
                    (false, order - card_homed)
                };
                let (chunk, slot) = (place / UNITS_PER_CHUNK, place % UNITS_PER_CHUNK);
                let buffer = if card {
                    &card_chunks[chunk]
                } else {
                    &host_chunks[chunk]
                };
                units[*layer][*expert] = buffer.va() + (slot * UNIT_BYTES) as u64;
                host_experts[*layer][*expert] = !card;
                homes.insert((*layer, *expert), (card, chunk, slot));
            }
            let (shared_chunk, shared_units) = if index == 0 {
                let chunk = runner.device((layers * UNIT_BYTES) as u64)?;
                let addresses = (0..layers)
                    .map(|layer| chunk.va() + (layer * UNIT_BYTES) as u64)
                    .collect();
                (Some(chunk), addresses)
            } else {
                (None, vec![0; layers])
            };
            let ranks = plan.card_units.len();
            let scratch = Scratch::cut(&runner, &config, plan.max_rows, ranks)?;
            let seats = SeatMemory::cut(&runner, &config, &plan, share)?;
            let inputs = InputLayout::of(plan.max_rows, config.hidden);
            let pages = HostPages {
                inputs: runner.shared(inputs.bytes as u64)?,
                router: runner.shared((plan.max_rows * (config.experts + 1) * 4) as u64)?,
                exchange: runner.shared((ranks * plan.max_rows * config.hidden * 4) as u64)?,
                logits: if index == 0 {
                    Some(runner.shared((plan.max_rows * config.vocabulary * 4) as u64)?)
                } else {
                    None
                },
                tables: runner.shared(TABLE_BYTES as u64)?,
                cursor: 0,
            };
            let mut rope = runner.device((plan.window * 64 * 4) as u64)?;
            rope.write(0, &f32_bytes(&rope_table(&config, plan.window)))?;
            opened.push(Rank {
                index,
                share,
                runner,
                dense: None,
                layers: Vec::new(),
                final_mixer: ResidualAt::default(),
                ngram: NgramAt::default(),
                head: None,
                rope,
                units,
                shared_units,
                shared_chunk,
                card_chunks,
                host_chunks,
                scratch,
                seats,
                pages,
                homes,
                card_homed,
                host_homed,
                host_experts,
            });
        }
        Ok(StreamLoading {
            config,
            plan,
            ranks: opened,
            staged: std::collections::HashMap::new(),
            embedding: Vec::new(),
            written_units: 0,
            carried: std::collections::HashMap::new(),
        })
    }

    #[must_use]
    pub const fn config(&self) -> &StreamConfig {
        &self.config
    }

    #[must_use]
    pub const fn plan(&self) -> &StreamPlan {
        &self.plan
    }

    /// Each rank's experts on its card and in host memory.
    #[must_use]
    pub fn homes(&self) -> Vec<(usize, usize)> {
        self.ranks
            .iter()
            .map(|rank| (rank.card_homed, rank.host_homed))
            .collect()
    }

    /// **Prints each rank's device stamps since the last report** (`--diagnostics gpu-stamps`,
    /// `tenta_backend_amd::diagnostics::gpu_stamps`, asked before the engine opens): a profile of a
    /// phase, every interval labelled `stage/program`, and starts them again.
    pub fn report_stamps(&mut self) {
        for rank in &mut self.ranks {
            rank.runner.report_stamps();
        }
    }

    /// What the passes so far read from host memory.
    #[must_use]
    pub const fn counters(&self) -> HomeCounters {
        self.counters
    }

    /// The positions seat `seat` holds.
    #[must_use]
    pub fn position(&self, seat: usize) -> usize {
        self.seats.get(seat).map_or(0, |state| state.position)
    }

    /// **Empties a seat**: its state, its windows, its n-gram history and its position.
    ///
    /// # Errors
    ///
    /// A seat past the plan's, or memory refused.
    pub fn reset(&mut self, seat: usize) -> io::Result<()> {
        if seat >= self.plan.seats {
            return Err(invalid("a seat past the plan's"));
        }
        let config = &self.config;
        let history = super::STREAM_PLE_HISTORY * config.width() * 4;
        for rank in &mut self.ranks {
            let share = rank.share;
            let state_bytes = config.recurrent_layers() * share.inner(config) * config.state * 4;
            let window = config.recurrent_layers() * window_bytes(share.channels(config));
            rank.seats
                .states
                .zero_range(seat * state_bytes, state_bytes)?;
            rank.seats.windows.zero_range(seat * window, window)?;
            rank.seats.history.zero_range(seat * history, history)?;
        }
        self.seats[seat] = SeatState::default();
        Ok(())
    }

    /// **One pass**: `rows` (each seat's rows consecutive, in order) through every layer, each
    /// row at the position its seat stands at; answers the logits `logits` asks for, in row order.
    ///
    /// # Errors
    ///
    /// Rows past the plan, a seat past its window, a token outside the vocabulary, a table read or
    /// a card that fails.
    pub fn forward(&mut self, rows: &[PassRow], logits: LogitRows) -> io::Result<Vec<Vec<f32>>> {
        self.pass(rows, logits, self.config.attends.len())
    }

    /// **The stream after the first `layers` layers** of a pass of `rows` (the four branches, every
    /// row), read back from rank zero: the layer-by-layer check against the oracle's streams.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`].
    pub fn stream_after(&mut self, rows: &[PassRow], layers: usize) -> io::Result<Vec<Vec<f32>>> {
        if layers > self.config.attends.len() {
            return Err(invalid("a stream past the model's layers"));
        }
        self.pass(rows, LogitRows::None, layers)?;
        let width = self.config.width();
        (0..rows.len())
            .map(|row| {
                self.ranks[0]
                    .scratch
                    .stream
                    .read_f32(row * width * 4, width)
            })
            .collect()
    }

    fn pass(
        &mut self,
        rows: &[PassRow],
        logits: LogitRows,
        limit: usize,
    ) -> io::Result<Vec<Vec<f32>>> {
        let started = std::time::Instant::now();
        let card_before = self.counters.card_seconds;
        let answer = self.pass_timed(rows, logits, limit);
        let total = started.elapsed().as_secs_f64();
        self.counters.host_seconds += total - (self.counters.card_seconds - card_before);
        answer
    }

    fn pass_timed(
        &mut self,
        rows: &[PassRow],
        logits: LogitRows,
        limit: usize,
    ) -> io::Result<Vec<Vec<f32>>> {
        let count = rows.len();
        if count == 0 || count > self.plan.max_rows {
            return Err(invalid("a class-5 pass of one row to the plan's widest"));
        }
        let runs = seat_runs(rows)?;
        let config = self.config.clone();
        let hidden = config.hidden;
        // the pass's inputs, on the host
        let layout = InputLayout::of(self.plan.max_rows, hidden);
        let mut embedded = vec![0.0_f32; count * hidden];
        let mut ngram = vec![0.0_f32; count * hidden];
        let mut positions = Vec::with_capacity(count);
        let mut slots = Vec::with_capacity(count);
        let mut records = Vec::with_capacity(2 * count);
        let mut seat_words = Vec::with_capacity(count);
        let mut table_rows: Vec<u64> = Vec::with_capacity(count * self.ngram.hash().heads());
        for (index, row) in rows.iter().enumerate() {
            let seat = self
                .seats
                .get_mut(row.seat)
                .ok_or_else(|| invalid("a row of a seat past the plan's"))?;
            if seat.position >= self.plan.window {
                return Err(invalid("a seat past its window"));
            }
            let token = row.token as usize;
            if token >= config.vocabulary {
                return Err(invalid("a token outside the vocabulary"));
            }
            for (value, pair) in embedded[index * hidden..(index + 1) * hidden]
                .iter_mut()
                .zip(
                    self.embedding[token * hidden * 2..(token + 1) * hidden * 2]
                        .as_chunks::<2>()
                        .0,
                )
            {
                *value = bf16_to_f32(u16::from_le_bytes(*pair));
            }
            self.ngram
                .rows_of(row.token, &mut seat.ngram, &mut table_rows);
            positions.push(seat.position as u32);
            let first = row.seat * self.plan.window;
            slots.push((first + seat.position) as u32);
            records.extend([first as u32, seat.position as u32]);
            seat_words.push(row.seat as u32);
            seat.position += 1;
        }
        // the pass's n-gram rows, read at once, each head's values in head order
        self.ngram
            .gather(self.table.as_mut(), &table_rows, &mut ngram)?;
        for rank in &mut self.ranks {
            rank.pages
                .inputs
                .write(layout.embedded, &f32_bytes(&embedded))?;
            rank.pages.inputs.write(layout.ngram, &f32_bytes(&ngram))?;
            rank.pages
                .inputs
                .write(layout.positions, &u32_bytes(&positions))?;
            rank.pages.inputs.write(layout.slots, &u32_bytes(&slots))?;
            rank.pages
                .inputs
                .write(layout.records, &u32_bytes(&records))?;
            rank.pages
                .inputs
                .write(layout.seats, &u32_bytes(&seat_words))?;
        }
        let layers = config.attends.len();
        let ranks = self.ranks.len();
        let split = self.plan.tensor && ranks > 1;
        for layer in 0..=limit {
            // segment A: the previous layer's write, then this layer up to its router (up to its
            // mixer's partial when the mixer is split)
            let mut plans = Vec::with_capacity(ranks);
            for rank in &mut self.ranks {
                rank.pages.cursor = 0;
                let mut plan = Vec::new();
                if layer == 0 {
                    let s = &rank.scratch;
                    plan.push(ops(
                        STREAM_OP_BROADCAST,
                        hidden,
                        count,
                        Operand::new(s.stream.va(), config.width()),
                        Operand::new(rank.pages.inputs.va() + layout.embedded as u64, hidden),
                        Operand::default(),
                        Operand::default(),
                        [0; 3],
                    )?);
                } else {
                    plan.push(exchange_write(rank, &config, &self.plan, count)?);
                }
                super::stage(&mut plan, 0, if layer == 0 { "embed" } else { "moe_write" });
                if layer < limit {
                    segment_a(
                        rank, &config, &self.plan, layer, count, &runs, &layout, &mut plan,
                    )?;
                } else if rank.index == 0 && limit == layers && logits != LogitRows::None {
                    finish(rank, &config, count, &logits, &runs, &mut plan)?;
                }
                plans.push(plan);
            }
            self.run(&plans)?;
            if layer == limit {
                break;
            }
            if split {
                self.exchange(count)?;
                let plans = self
                    .ranks
                    .iter()
                    .map(|rank| segment_mixer_write(rank, &config, &self.plan, layer, count))
                    .collect::<io::Result<Vec<_>>>()?;
                self.run(&plans)?;
            }
            // the router, on the host
            let mut router = vec![0.0_f32; count * (config.experts + 1)];
            self.ranks[0].pages.router.read_f32_into(0, &mut router)?;
            let shape = RouterShape {
                experts: config.experts,
                top_k: config.top_k,
            };
            let routes: Vec<RowRoute> = router
                .chunks(config.experts + 1)
                .map(|row| route_row(&row[..config.experts], row[config.experts], shape))
                .collect();
            // segment B: each rank's experts and its partial
            let mut plans = Vec::with_capacity(ranks);
            for rank in &mut self.ranks {
                rank.pages.cursor = 0;
                let shared = (rank.index == 0).then(|| rank.shared_units[layer]);
                let mut slots = std::collections::BTreeSet::new();
                for route in &routes {
                    for expert in &route.experts {
                        if *expert as usize % ranks == rank.index {
                            slots.insert(*expert as usize);
                            let host = rank.host_experts[layer][*expert as usize];
                            self.counters.pairs += 1;
                            self.counters.host_pairs += u64::from(host);
                        }
                    }
                }
                self.counters.slots += slots.len() as u64;
                self.counters.host_slots += slots
                    .iter()
                    .filter(|expert| rank.host_experts[layer][**expert])
                    .count() as u64;
                let units = rank.units[layer].clone();
                let tables = rank_tables(
                    &routes,
                    rank.index,
                    ranks,
                    |expert| units[expert as usize],
                    shared,
                    SLOT_BYTES,
                    COMBINE_SLOTS,
                );
                plans.push(segment_b(rank, &config, &self.plan, count, &tables)?);
            }
            self.run(&plans)?;
            if ranks > 1 {
                self.exchange(count)?;
            }
        }
        // the logits rank zero wrote
        let vocabulary = config.vocabulary;
        let wanted: Vec<usize> = match logits {
            LogitRows::All => (0..count).collect(),
            LogitRows::Last => runs.iter().map(|run| run.start + run.length - 1).collect(),
            LogitRows::None => Vec::new(),
        };
        let mut answers = Vec::with_capacity(wanted.len());
        if let Some(pages) = self.ranks[0].pages.logits.as_ref() {
            for (index, _) in wanted.iter().enumerate() {
                let mut row = vec![0.0_f32; vocabulary];
                pages.read_f32_into(index * vocabulary * 4, &mut row)?;
                answers.push(row);
            }
        }
        Ok(answers)
    }

    /// **The exchange**: each rank's partial (its slot of its own exchange pages) copied into the
    /// same slot of every other rank's pages, so every rank holds every partial.
    fn exchange(&mut self, count: usize) -> io::Result<()> {
        let slot = self.plan.max_rows * self.config.hidden * 4;
        let bytes = count * self.config.hidden * 4;
        let mut partials = vec![vec![0_u8; bytes]; self.ranks.len()];
        for (index, rank) in self.ranks.iter().enumerate() {
            rank.pages
                .exchange
                .read(index * slot, &mut partials[index])?;
        }
        for rank in &mut self.ranks {
            for (index, partial) in partials.iter().enumerate() {
                if index != rank.index {
                    rank.pages.exchange.write(index * slot, partial)?;
                }
            }
        }
        Ok(())
    }

    /// Publishes every rank's plan, then waits for every one.
    fn run(&mut self, plans: &[Vec<StreamDispatch>]) -> io::Result<()> {
        let started = std::time::Instant::now();
        let answer = self.run_plans(plans);
        self.counters.card_seconds += started.elapsed().as_secs_f64();
        self.counters.segments += 1;
        answer
    }

    fn run_plans(&mut self, plans: &[Vec<StreamDispatch>]) -> io::Result<()> {
        for (rank, plan) in self.ranks.iter_mut().zip(plans) {
            if !plan.is_empty() {
                rank.runner.publish(plan)?;
            }
        }
        let mut first_error = None;
        for rank in &mut self.ranks {
            if let Err(error) = rank.runner.wait() {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// **The rotary table**: for each position `p` and pair `i < 32`, `cos(p · base^(−2i/64))` then
/// the sines, the angle in binary64 and each value rounded once.
fn rope_table(config: &StreamConfig, window: usize) -> Vec<f32> {
    let pairs = config.rotary_dim / 2;
    let mut table = Vec::with_capacity(window * 2 * pairs);
    for position in 0..window {
        let angles: Vec<f64> = (0..pairs)
            .map(|i| {
                position as f64
                    * config
                        .rope_base
                        .powf(-(2.0 * i as f64) / config.rotary_dim as f64)
            })
            .collect();
        table.extend(angles.iter().map(|angle| angle.cos() as f32));
        table.extend(angles.iter().map(|angle| angle.sin() as f32));
    }
    table
}

/// A seat's consecutive rows of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SeatRun {
    seat: usize,
    start: usize,
    length: usize,
}

fn seat_runs(rows: &[PassRow]) -> io::Result<Vec<SeatRun>> {
    let mut runs: Vec<SeatRun> = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if run.seat == row.seat => run.length += 1,
            _ => {
                if runs.iter().any(|run| run.seat == row.seat) {
                    return Err(invalid("a seat's rows of a pass are consecutive"));
                }
                runs.push(SeatRun {
                    seat: row.seat,
                    start: index,
                    length: 1,
                });
            }
        }
    }
    Ok(runs)
}

impl Scratch {
    fn cut(
        runner: &StreamRunner,
        config: &StreamConfig,
        rows: usize,
        ranks: usize,
    ) -> io::Result<Self> {
        let f32s = |count: usize| runner.device((rows * count * 4) as u64);
        let width = config.width();
        // a rank's pairs placed for the matrix programs: every route and the shared expert's rows,
        // each slot's first on a tile and each class of slots on a whole tile, whole tiles
        let slots = (rows * config.top_k).min(config.experts.div_ceil(ranks)) + 1;
        let pairs = (rows * (config.top_k + 1) + slots * (TILE_PAIRS - 1) + 2 * TILE_PAIRS)
            .next_multiple_of(TILE_PAIRS);
        // the experts' input over the pairs, or a dense plane's (at most the whole mixer's width)
        // over the rows
        let dense_width = config
            .hidden
            .max(config.inner())
            .max(config.attention_inner());
        let layout = (pairs * config.hidden).max(rows.next_multiple_of(TILE_PAIRS) * dense_width);
        Ok(Self {
            stream: f32s(width)?,
            normed: f32s(width)?,
            mix: f32s(config.mix_rows())?,
            gated: f32s(UP_COLUMNS)?,
            wide: f32s(width)?,
            x: f32s(config.hidden)?,
            x_codes: runner.device((rows * config.hidden) as u64)?,
            x_scales: f32s(config.hidden / 32)?,
            y: f32s(config.hidden)?,
            qkv: f32s(config.channels())?,
            z: f32s(config.inner())?,
            ab: f32s(2 * config.value_heads)?,
            convolved: f32s(config.channels())?,
            o: f32s(config.inner().max(config.attention_inner()))?,
            o_codes: runner.device((rows * config.inner().max(config.attention_inner())) as u64)?,
            o_scales: f32s(config.inner().max(config.attention_inner()) / 32)?,
            q: f32s(2 * config.attention_inner())?,
            kv: f32s(2 * config.kv_heads * config.head_dim)?,
            ple_keys: f32s(width)?,
            ple_values: f32s(config.hidden)?,
            ple_queries: f32s(width)?,
            a_codes: runner.device((pairs * config.expert_width) as u64)?,
            a_scales: runner.device((pairs * config.expert_width / 32 * 4) as u64)?,
            expert_out: runner.device((pairs * config.hidden * 4) as u64)?,
            head_input: f32s(config.hidden)?,
            layout_codes: runner.device(layout as u64)?,
            layout_scales: runner.device((layout / 32 * 4) as u64)?,
            router: f32s(config.experts + 1)?,
        })
    }
}

impl SeatMemory {
    fn cut(
        runner: &StreamRunner,
        config: &StreamConfig,
        plan: &StreamPlan,
        share: Share,
    ) -> io::Result<Self> {
        let seats = plan.seats as u64;
        Ok(Self {
            states: runner.device(
                seats * (config.recurrent_layers() * share.inner(config) * config.state * 4) as u64,
            )?,
            windows: runner.device(
                seats * (config.recurrent_layers() * window_bytes(share.channels(config))) as u64,
            )?,
            cache: runner.device(
                (config.attention_layers() * plan.seats * plan.window * share.kv_width(config) * 2)
                    as u64,
            )?,
            history: runner
                .device(seats * (super::STREAM_PLE_HISTORY * config.width() * 4) as u64)?,
        })
    }
}

/// **The gated residual's read** of `rows` rows (the F0 note §5.1): the grouped norm, the down map
/// (and the write pre-activations) over the normed stream, `silu`, the up map, and the branch mean
/// of the sigmoid gates times the normed stream into `x`.
fn residual_read(
    rank: &Rank,
    config: &StreamConfig,
    at: ResidualAt,
    rows: usize,
    x: u64,
    plan: &mut Vec<StreamDispatch>,
) -> io::Result<()> {
    let s = &rank.scratch;
    let (width, hidden) = (config.width(), config.hidden);
    plan.push(norm(
        s.normed.va(),
        s.stream.va(),
        at.norm,
        hidden,
        config.branches,
        rows,
        NormStrides {
            row: width,
            group: hidden,
        },
        NormStrides {
            row: width,
            group: hidden,
        },
        config.branches,
        config.epsilon,
        None,
    )?);
    plan.push(product(
        s.mix.va(),
        at.down,
        s.normed.va(),
        at.rows,
        width,
        rows,
        width,
        config.mix_rows(),
    )?);
    plan.push(ops(
        STREAM_OP_SILU,
        config.branch_rank,
        rows,
        Operand::new(s.gated.va(), UP_COLUMNS),
        Operand::new(s.mix.va(), config.mix_rows()),
        Operand::default(),
        Operand::default(),
        [0; 3],
    )?);
    plan.push(product(
        s.wide.va(),
        at.up,
        s.gated.va(),
        width,
        UP_COLUMNS,
        rows,
        UP_COLUMNS,
        width,
    )?);
    plan.push(ops(
        STREAM_OP_MIX,
        hidden,
        rows,
        Operand::new(x, hidden),
        Operand::new(s.wide.va(), width),
        Operand::default(),
        Operand::new(s.normed.va(), width),
        [0; 3],
    )?);
    Ok(())
}

/// `rows` rows of `width` values from `from` to `to`, every bit (one coalesced read and write a row).
fn copy_rows(from: u64, to: u64, width: usize, rows: usize) -> io::Result<StreamDispatch> {
    ops(
        STREAM_OP_COPY,
        width,
        rows,
        Operand::new(to, width),
        Operand::new(from, width),
        Operand::default(),
        Operand::default(),
        [0; 3],
    )
}

/// The gated residual's write of `y` into the stream, from the pre-activations the read left.
fn residual_write(
    rank: &Rank,
    config: &StreamConfig,
    rows: usize,
    y: u64,
    plan: &mut Vec<StreamDispatch>,
) -> io::Result<()> {
    let s = &rank.scratch;
    plan.push(ops(
        STREAM_OP_WRITE,
        config.hidden,
        rows,
        Operand::new(s.stream.va(), config.width()),
        Operand::new(y, config.hidden),
        Operand::new(s.mix.va(), config.mix_rows()),
        Operand::default(),
        [config.branch_rank as u32, 0, 0],
    )?);
    Ok(())
}

/// **Segment A of layer `layer`**: the n-gram layer at its layer, the mixer's read, the mixer, its
/// write, the feed-forward's read, `Q8B32(x)` and the router's logits into the host pages.
#[allow(clippy::too_many_arguments)]
fn segment_a(
    rank: &mut Rank,
    config: &StreamConfig,
    plan_cut: &StreamPlan,
    layer: usize,
    rows: usize,
    runs: &[SeatRun],
    layout: &InputLayout,
    plan: &mut Vec<StreamDispatch>,
) -> io::Result<()> {
    let (width, hidden) = (config.width(), config.hidden);
    let at = rank.layers[layer];
    let from = plan.len();
    if layer == config.table_layer {
        let s = &rank.scratch;
        let ngram = rank.ngram;
        // the pass's n-gram rows staged from the host pages into the card's memory once, in whole
        // coalesced rows: the products read their input once a output row, which over the link
        // (uncached host pages) cost a third of a pass (window a49-f3c 15:07)
        plan.push(ops(
            STREAM_OP_COPY,
            hidden,
            rows,
            Operand::new(s.x.va(), hidden),
            Operand::new(rank.pages.inputs.va() + layout.ngram as u64, hidden),
            Operand::default(),
            Operand::default(),
            [0; 3],
        )?);
        let input = s.x.va();
        plan.push(product(
            s.ple_keys.va(),
            ngram.key,
            input,
            width,
            hidden,
            rows,
            hidden,
            width,
        )?);
        plan.push(product(
            s.ple_values.va(),
            ngram.value,
            input,
            hidden,
            hidden,
            rows,
            hidden,
            hidden,
        )?);
        let grouped = NormStrides {
            row: width,
            group: hidden,
        };
        plan.push(norm(
            s.ple_keys.va(),
            s.ple_keys.va(),
            ngram.norm_key,
            hidden,
            config.branches,
            rows,
            grouped,
            grouped,
            config.branches,
            config.epsilon,
            None,
        )?);
        plan.push(norm(
            s.ple_queries.va(),
            s.stream.va(),
            ngram.norm_query,
            hidden,
            config.branches,
            rows,
            grouped,
            grouped,
            config.branches,
            config.epsilon,
            None,
        )?);
        plan.push(ple_gate(
            s.wide.va(),
            s.ple_keys.va(),
            s.ple_queries.va(),
            s.ple_values.va(),
            hidden,
            config.branches,
            rows,
        )?);
        plan.push(norm(
            s.normed.va(),
            s.wide.va(),
            ngram.norm_conv,
            hidden,
            config.branches,
            rows,
            grouped,
            grouped,
            config.branches,
            config.epsilon,
            None,
        )?);
        plan.push(ple_conv(
            s.stream.va(),
            s.wide.va(),
            s.normed.va(),
            ngram.conv,
            rank.seats.history.va(),
            rank.pages.inputs.va() + layout.seats as u64,
            rows,
            width,
        )?);
    }
    super::stage(plan, from, "ple");
    let from = plan.len();
    residual_read(
        rank,
        config,
        at.attention_residual,
        rows,
        rank.scratch.x.va(),
        plan,
    )?;
    let split = plan_cut.tensor && plan_cut.card_units.len() > 1;
    let share = rank.share;
    // the mixer's output goes to `y` on the card; a split mixer's partial is then copied to the
    // exchange in whole coalesced rows (the product's own stores to the uncached host pages cost
    // a fifth of a pass, window a49-f3c 15:07)
    let target = rank.scratch.y.va();
    let exchange = split
        .then(|| rank.pages.exchange.va() + (rank.index * plan_cut.max_rows * hidden * 4) as u64);
    let s = &rank.scratch;
    plan.push(quantize(
        s.x.va(),
        s.x_codes.va(),
        s.x_scales.va(),
        rows,
        hidden,
    ));
    super::stage(plan, from, "mixer_read");
    let from = plan.len();
    match at.mixer {
        MixerAt::Delta {
            index,
            qkv,
            z,
            ab,
            conv,
            dt_bias,
            ssm_a,
            norm: gdn_norm,
            out,
        } => {
            let channels = share.channels(config);
            let inner = share.inner(config);
            let qkv_table = rank.slot(qkv, rows)?;
            let z_table = rank.slot(z, rows)?;
            let out_table = rank.slot(out, rows)?;
            let x = (rank.scratch.x_codes.va(), rank.scratch.x_scales.va());
            let x = rank.dense_input(plan, x, hidden, rows)?;
            let s = &rank.scratch;
            plan.push(dense(qkv_table, x, s.qkv.va(), channels, hidden, rows));
            plan.push(dense(z_table, x, s.z.va(), inner, hidden, rows));
            plan.push(product(
                s.ab.va(),
                ab,
                s.x.va(),
                2 * share.value_heads,
                hidden,
                rows,
                hidden,
                2 * share.value_heads,
            )?);
            let state_bytes = (inner * config.state * 4) as u64;
            let window = window_bytes(channels) as u64;
            let layers = config.recurrent_layers() as u64;
            super::stage(plan, from, "gdn_proj");
            let from = plan.len();
            for run in runs {
                let seat = run.seat as u64;
                let row =
                    |buffer: &MemoryBuffer, per: usize| buffer.va() + (run.start * per * 4) as u64;
                plan.push(conv_causal(
                    row(&s.convolved, channels),
                    row(&s.qkv, channels),
                    rank.seats.windows.va() + (seat * layers + index as u64) * window,
                    conv,
                    channels,
                    run.length,
                    config.state,
                    share.key_heads,
                    2 * share.key_heads,
                ));
                plan.push(delta_rule(
                    row(&s.o, inner),
                    rank.seats.states.va() + (seat * layers + index as u64) * state_bytes,
                    row(&s.convolved, channels),
                    share.key_span(config),
                    channels,
                    row(&s.ab, 2 * share.value_heads),
                    share.value_heads,
                    share.key_heads,
                    config.state,
                    run.length,
                    dt_bias,
                    ssm_a,
                ));
            }
            super::stage(plan, from, "gdn_recur");
            let heads = NormStrides {
                row: inner,
                group: config.state,
            };
            plan.push(norm(
                s.o.va(),
                s.o.va(),
                gdn_norm,
                config.state,
                share.value_heads,
                rows,
                heads,
                heads,
                1,
                config.epsilon,
                None,
            )?);
            plan.push(ops(
                STREAM_OP_SIGMOID_GATE,
                inner,
                rows,
                Operand::new(s.o.va(), inner),
                Operand::new(s.o.va(), inner),
                Operand::new(s.z.va(), inner),
                Operand::default(),
                [inner as u32, 0, 0],
            )?);
            plan.push(quantize(
                s.o.va(),
                s.o_codes.va(),
                s.o_scales.va(),
                rows,
                inner,
            ));
            let o_in = (s.o_codes.va(), s.o_scales.va());
            let o_in = rank.dense_input(plan, o_in, inner, rows)?;
            plan.push(dense(out_table, o_in, target, hidden, inner, rows));
            if let Some(exchange) = exchange {
                plan.push(copy_rows(target, exchange, hidden, rows)?);
            }
            super::stage(plan, from, "gdn_out");
        }
        MixerAt::Attention {
            index,
            q,
            kv,
            o,
            q_norm,
            k_norm,
        } => {
            let inner = share.attention_inner(config);
            let head = config.head_dim;
            let kv_width = share.kv_width(config);
            let q_table = rank.slot(q, rows)?;
            let kv_table = rank.slot(kv, rows)?;
            let o_table = rank.slot(o, rows)?;
            let x = (rank.scratch.x_codes.va(), rank.scratch.x_scales.va());
            let x = rank.dense_input(plan, x, hidden, rows)?;
            let s = &rank.scratch;
            plan.push(dense(q_table, x, s.q.va(), 2 * inner, hidden, rows));
            plan.push(dense(kv_table, x, s.kv.va(), kv_width, hidden, rows));
            super::stage(plan, from, "qsa_proj");
            let from = plan.len();
            let query_heads = NormStrides {
                row: 2 * inner,
                group: 2 * head,
            };
            plan.push(norm(
                s.q.va(),
                s.q.va(),
                q_norm,
                head,
                share.query_heads,
                rows,
                query_heads,
                query_heads,
                1,
                config.epsilon,
                None,
            )?);
            let key_heads = NormStrides {
                row: kv_width,
                group: head,
            };
            plan.push(norm(
                s.kv.va(),
                s.kv.va(),
                k_norm,
                head,
                share.kv_heads,
                rows,
                key_heads,
                key_heads,
                1,
                config.epsilon,
                None,
            )?);
            let positions = rank.pages.inputs.va() + layout.positions as u64;
            plan.push(ops(
                STREAM_OP_ROTARY,
                share.query_heads * config.rotary_dim / 2,
                rows,
                Operand::default(),
                Operand::new(s.q.va(), 2 * inner),
                Operand::new(positions, 1),
                Operand::new(rank.rope.va(), 0),
                [(2 * head) as u32, 0, 0],
            )?);
            plan.push(ops(
                STREAM_OP_ROTARY,
                share.kv_heads * config.rotary_dim / 2,
                rows,
                Operand::default(),
                Operand::new(s.kv.va(), kv_width),
                Operand::new(positions, 1),
                Operand::new(rank.rope.va(), 0),
                [head as u32, 0, 0],
            )?);
            let cache = rank.seats.cache.va()
                + (index * plan_cut.seats * plan_cut.window * kv_width * 2) as u64;
            plan.push(ops(
                STREAM_OP_KV_APPEND,
                kv_width,
                rows,
                Operand::new(cache, 0),
                Operand::new(s.kv.va(), kv_width),
                Operand::new(rank.pages.inputs.va() + layout.slots as u64, 1),
                Operand::default(),
                [kv_width as u32, 0, 0],
            )?);
            super::stage(plan, from, "qsa_prep");
            let from = plan.len();
            plan.push(attention(
                s.o.va(),
                s.q.va(),
                cache,
                rank.pages.inputs.va() + layout.records as u64,
                share.kv_heads,
                share.query_heads / share.kv_heads,
                2 * inner,
                2 * head,
                rows,
                kv_width,
                share.kv_heads * head,
            )?);
            super::stage(plan, from, "qsa_attention");
            let from = plan.len();
            plan.push(ops(
                STREAM_OP_SIGMOID_GATE,
                inner,
                rows,
                Operand::new(s.o.va(), inner),
                Operand::new(s.o.va(), inner),
                Operand::new(s.q.va(), 2 * inner),
                Operand::default(),
                [head as u32, (2 * head) as u32, head as u32],
            )?);
            plan.push(quantize(
                s.o.va(),
                s.o_codes.va(),
                s.o_scales.va(),
                rows,
                inner,
            ));
            let o_in = (s.o_codes.va(), s.o_scales.va());
            let o_in = rank.dense_input(plan, o_in, inner, rows)?;
            plan.push(dense(o_table, o_in, target, hidden, inner, rows));
            if let Some(exchange) = exchange {
                plan.push(copy_rows(target, exchange, hidden, rows)?);
            }
            super::stage(plan, from, "qsa_out");
        }
    }
    if !split {
        let s = &rank.scratch;
        let from = plan.len();
        residual_write(rank, config, rows, s.y.va(), plan)?;
        super::stage(plan, from, "mixer_write");
        feed_forward_read(rank, config, layer, rows, plan)?;
    }
    Ok(())
}

/// **The feed-forward's read and the router**: the gated read, `Q8B32(x)` and the router's 513
/// logits into the host pages.
fn feed_forward_read(
    rank: &Rank,
    config: &StreamConfig,
    layer: usize,
    rows: usize,
    plan: &mut Vec<StreamDispatch>,
) -> io::Result<()> {
    let hidden = config.hidden;
    let at = rank.layers[layer];
    let from = plan.len();
    residual_read(
        rank,
        config,
        at.feed_forward_residual,
        rows,
        rank.scratch.x.va(),
        plan,
    )?;
    let s = &rank.scratch;
    plan.push(quantize(
        s.x.va(),
        s.x_codes.va(),
        s.x_scales.va(),
        rows,
        hidden,
    ));
    super::stage(plan, from, "moe_read");
    let from = plan.len();
    // the logits on the card, then one coalesced copy to the host pages the router reads: the
    // product's own stores into the uncached pages cost more than its arithmetic (window a49-f3c
    // 18:16, a matrix-unit product: 279 -> 710 ms of a 2K prompt)
    plan.push(product(
        s.router.va(),
        at.router,
        s.x.va(),
        config.experts + 1,
        hidden,
        rows,
        hidden,
        config.experts + 1,
    )?);
    plan.push(copy_rows(
        s.router.va(),
        rank.pages.router.va(),
        config.experts + 1,
        rows,
    )?);
    super::stage(plan, from, "router");
    Ok(())
}

/// **Segment A2 of a split mixer**: the exchange's write of the mixer's partials, then the
/// feed-forward's read and the router.
fn segment_mixer_write(
    rank: &Rank,
    config: &StreamConfig,
    plan_cut: &StreamPlan,
    layer: usize,
    rows: usize,
) -> io::Result<Vec<StreamDispatch>> {
    let mut plan = vec![exchange_write(rank, config, plan_cut, rows)?];
    super::stage(&mut plan, 0, "mixer_write");
    feed_forward_read(rank, config, layer, rows, &mut plan)?;
    Ok(plan)
}

/// The write of `y = bf16(P_0) + bf16(P_1)` from the exchange's two slots (a pair's rank tree).
fn exchange_write(
    rank: &Rank,
    config: &StreamConfig,
    plan_cut: &StreamPlan,
    rows: usize,
) -> io::Result<StreamDispatch> {
    let hidden = config.hidden;
    let s = &rank.scratch;
    let exchange = rank.pages.exchange.va();
    let slot = (plan_cut.max_rows * hidden * 4) as u64;
    ops(
        if plan_cut.card_units.len() == 1 {
            STREAM_OP_WRITE
        } else if plan_cut.exchange_f32 {
            STREAM_OP_WRITE_EXCHANGE_F32
        } else {
            STREAM_OP_WRITE_EXCHANGE
        },
        hidden,
        rows,
        Operand::new(s.stream.va(), config.width()),
        Operand::new(exchange, hidden),
        Operand::new(s.mix.va(), config.mix_rows()),
        Operand::new(exchange + slot, hidden),
        [config.branch_rank as u32, 0, 0],
    )
}

/// **Segment B**: the rank's experts (and the shared expert on rank zero), their combine into the
/// rank's partial in the host pages.
fn segment_b(
    rank: &mut Rank,
    config: &StreamConfig,
    plan_cut: &StreamPlan,
    rows: usize,
    tables: &RankTables,
) -> io::Result<Vec<StreamDispatch>> {
    let hidden = config.hidden;
    let width = config.expert_width;
    let mut plan = Vec::new();
    let partial = rank.pages.exchange.va() + (rank.index * plan_cut.max_rows * hidden * 4) as u64;
    let class_tables = tables
        .classes
        .iter()
        .map(|class| rank.table(&class.table))
        .collect::<io::Result<Vec<u64>>>()?;
    let row_list = rank.table(&u32_bytes(&tables.row_list))?;
    let routes = rank.table(&u32_bytes(&tables.routes))?;
    let weights = rank.table(&f32_bytes(&tables.weights))?;
    let s = &rank.scratch;
    let layout = (s.layout_codes.va(), s.layout_scales.va());
    let plain = (s.x_codes.va(), s.x_scales.va());
    if tables.layout_pairs > 0 {
        plan.extend(super::ExpertPass::FourTile.operand(
            row_list,
            plain,
            layout,
            hidden,
            tables.layout_pairs,
        ));
    }
    let a = (s.a_codes.va(), s.a_scales.va());
    // each class of slots by the programs of its own rows: the products of each in turn
    for (class, table) in tables.classes.iter().zip(&class_tables) {
        let x = if class.pass == super::ExpertPass::Vector {
            plain
        } else {
            layout
        };
        plan.push(class.pass.gate_up(
            *table,
            row_list,
            x,
            a,
            hidden,
            width,
            class.slots,
            class.most_rows,
        ));
    }
    for (class, table) in tables.classes.iter().zip(&class_tables) {
        plan.push(class.pass.down(
            *table,
            plane_bytes(2 * width, hidden) as u64,
            a,
            s.expert_out.va(),
            hidden,
            width,
            class.slots,
            class.most_rows,
        ));
    }
    let shared = tables
        .shared_first
        .map_or(0, |first| s.expert_out.va() + (first * hidden * 4) as u64);
    super::stage(&mut plan, 0, "experts");
    plan.push(StreamDispatch::w4a8(&W4a8Dispatch::combine(
        partial,
        s.expert_out.va(),
        routes,
        weights,
        shared,
        hidden as u32,
        rows as u32,
    )));
    super::stage(&mut plan, 0, "combine");
    Ok(plan)
}

/// **The final segment on rank zero**: the final mixer's read (the mean alone) and the head over
/// the rows whose logits are asked for.
fn finish(
    rank: &mut Rank,
    config: &StreamConfig,
    rows: usize,
    logits: &LogitRows,
    runs: &[SeatRun],
    plan: &mut Vec<StreamDispatch>,
) -> io::Result<()> {
    let hidden = config.hidden;
    let head = rank
        .head
        .ok_or_else(|| invalid("rank zero holds the head"))?;
    let pages = rank
        .pages
        .logits
        .as_ref()
        .map(MemoryBuffer::va)
        .ok_or_else(|| invalid("rank zero holds the logits' pages"))?;
    residual_read(
        rank,
        config,
        rank.final_mixer,
        rows,
        rank.scratch.head_input.va(),
        plan,
    )?;
    let input = rank.scratch.head_input.va();
    let wanted: Vec<usize> = match logits {
        LogitRows::All => (0..rows).collect(),
        LogitRows::Last => runs.iter().map(|run| run.start + run.length - 1).collect(),
        LogitRows::None => Vec::new(),
    };
    if wanted.len() == rows {
        plan.push(product(
            pages,
            head,
            input,
            config.vocabulary,
            hidden,
            rows,
            hidden,
            config.vocabulary,
        )?);
    } else {
        for (index, row) in wanted.iter().enumerate() {
            plan.push(product(
                pages + (index * config.vocabulary * 4) as u64,
                head,
                input + (row * hidden * 4) as u64,
                config.vocabulary,
                hidden,
                1,
                hidden,
                config.vocabulary,
            )?);
        }
    }
    let _ = STREAM_OP_ADD;
    super::stage(plan, 0, "head");
    Ok(())
}
