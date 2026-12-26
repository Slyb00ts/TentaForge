// =============================================================================
// File: stream/mod.rs
// Description: NVIDIA's `Stream` resident engine for the gated-residual routed family (profile kind 14 `qwen4-exp`
//              version 2, schedule class 5, Qwen4-35B-A3B from a llama.cpp `qwen4exp` GGUF) on one card: the shape it
//              runs, the cut of its weights by their GGUF names (the routed experts repacked per expert, each expert's
//              gate rows beside its up rows), its step buffers, its kernels, the seats' recurrent pages (the GDN
//              states, the convolution windows and the n-gram layer's history) and the host's own part (the word
//              table's `Q8_0` rows); the n-gram table's rows of a step are the host's, staged by the step's side rows
//              (ABI 78). The pass is `step.rs`'s, the serving words `serve.rs`'s.
// Example: let cut = NvidiaStreamEngine::cut(&card, &metadata, &shape, limits, StateFormat::F32)?;
// =============================================================================

//! **What this engine is.** Every definition is the oracle's (`tenta-reference` `qwen4_exp`) with llama.cpp's encoding
//! of the family (ADR-0068 amendment of 2026-12-08, decision 8), as `evidence/TF-P02-140/nvidia-stream-engine-design-20261208.md`
//! lays the pass out. The shared mechanisms are the shared crates' (`tenta-ngram`'s hash, seat history and row reads, all
//! three on the host since ABI 78: `tenta_pool_runtime::side_rows` gathers a step's table rows and `stage_side_rows`
//! hands them over; `tenta-schedule`'s routed order the `stream_group` kernel follows); this module holds the device
//! side alone.
//!
//! **The QSA layers' indexer** (F2b, ADR-0068 §9) runs at every length: its pooled keys are a lane of each pool block, the
//! open block's raw keys a ring of the seat's page, and every row's selection a mask the attention reads (`stream_qsa`,
//! `pass_attention::selected_flash_decode`).
//!
//! **Under the one byte budget** (`pool.rs`) the key/value pools and the indexer lanes are reservations the shared pool
//! manager maps in extents whole granules in every arena, and the seats' recurrent pages are records of `P` mapped as
//! seats take them, every map a grant of the card's ledger; outside it both are allocated whole at the cut.
//!
//! **A decode pass replays a recorded graph** of its launches (`graph.rs`), one a row count of 1 to [`SLICED_DECODE_ROWS`],
//! retargeted where the pass's reach moves: the same launches as the plain pass, the same bits.
//!
//! **Verification** (group 22, `verify.rs`): a verify pass is a decode pass of its runs' rows, its recurrences walking
//! each run into the seat's verify shadow (a page of the same arenas), committed by adopting the shadow or replaying the
//! kept rows. **The drafter** (`dflash.rs`): the shared DFlash 2 drafter as the program's child, its taps captured inside
//! every pass and its recorded graphs. A verify pass whose runs are of one length replays a recorded graph too
//! (`graph::verify_graph_key`).

pub(crate) mod chain;
pub(crate) mod cut;
pub(crate) mod dflash;
mod embed;
mod graph;
pub(crate) mod group;
mod pool;
pub(crate) use pool::{PageMaps, page_arena, pool_arena, stream_extent_blocks};
mod serve;
pub(crate) mod span;
pub(crate) mod step;
#[cfg(test)]
mod tests;
pub(crate) mod verify;

use std::sync::{Arc, Mutex};

use crate::driver::{Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::{
    attention_prep, bf16_gemm, delta_group, elementwise, greedy_pick, k_slices, kquant_gemm,
    q8_gemm, recurrence, recurrence_runs, rotary, stream_ngram, stream_qsa, stream_residual,
    stream_routed,
};
use crate::engine::held::{self, HeldKind};
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, DeltaGroup, DeltaSplit, EngineError, EngineLimits, EngineShape,
    FlashDecode, e, fail, load_kernel,
};
use crate::kernel::Target;
use crate::span_wave::SPAN_HANDOFF_SLOTS;
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};
use tenta_device::plugin::repr::StepSideRows;
use tenta_execution_artifact::{
    ResidentMetadata, ResidentMetadataSource, StreamEncoding, StreamForm, StreamGateUp,
    StreamMixerTensors, StreamPair, StreamResidualTensors, StreamTensor, StreamTensors,
};
use tenta_ngram::{NgramHash, RowEncoding};
use tenta_pool_runtime::transfer::{STREAM_BANK_BYTES, STREAM_BANKS};

type R<T> = Result<T, EngineError>;

#[cfg(test)]
pub(crate) use graph::SM86_GROUP_RANK_GRAPH_BYTES;
pub(crate) use graph::graph_parts;

/// The indexer's block of positions (`indexer_compress_ratio`), its query heads and their width, as its kernels
/// (`stream_qsa`) are written for.
pub(crate) const INDEX_BLOCK: u32 = 4;
pub(crate) const INDEX_HEADS: u32 = 4;
pub(crate) const INDEX_WIDTH: u32 = 128;

/// The most rows one pass of this engine carries but a wide prompt pass (the pass ceiling, CLAUDE.md): the floor of its
/// step buffers.
pub(crate) const STREAM_MAX_ROWS: usize = 128;

/// **The most rows a wide prompt pass carries** (one seat's chunk run, ABI 72 group 48): the routed group kernel's
/// bound, its step buffers' rows past [`STREAM_MAX_ROWS`] the pass scratch record of `P` (ADR-0067 amendment of
/// 2026-12-08), mapped while a run stands.
pub(crate) const STREAM_WIDE_ROWS: usize = stream_routed::GROUP_MAX_ROWS as usize;

/// Bytes of one `Q8_0` block of 32 values.
const Q8_BLOCK_BYTES: usize = 34;

/// **The shape the stream engine runs**: the hybrid shape's figures and the stream block's, the routed block's and the
/// n-gram table's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StreamEngineShape {
    pub(crate) engine: EngineShape,
    pub(crate) branches: u32,
    pub(crate) rank: u32,
    pub(crate) experts: u32,
    pub(crate) top_k: u32,
    pub(crate) expert_width: u32,
    pub(crate) shared_width: u32,
    pub(crate) table_layer: usize,
    pub(crate) table_heads: u32,
    pub(crate) table_width: u32,
    pub(crate) table_conv_kernel: u32,
    pub(crate) table_conv_dilation: u32,
    pub(crate) index_budget: u32,
    pub(crate) index_block: u32,
    /// The indexer's query heads and their width (its one key is as wide).
    pub(crate) index_heads: u32,
    pub(crate) index_width: u32,
    /// **The layers this engine runs** (`stage_start..stage_end`): the whole model's on one card, a stage's range of a
    /// span by layers (group 23). Every count below (the pages, the pool's arenas, the weights) is the range's.
    pub(crate) stage_start: usize,
    pub(crate) stage_end: usize,
    /// **The engine's place in a tensor group** (design A, `stream::group`): its whole experts and its sequence slice;
    /// `None` on one card and on a span's stage. The heads above are the rank's own and `shared_width` its shared expert's
    /// laid width.
    pub(crate) group: Option<group::GroupPlace>,
    /// **The pool holds E4M3 codes** (`--kv-cache fp8`, ADR-0050 amendment of 2026-12-15): a byte an element in the half
    /// pool's layout ([`crate::emitter::kernels::kv_e4m3::block_bytes`]), written by `attention_prep_e4m3` and read by
    /// the selected E4M3 kernels under the layers' static scales; the indexer lane stays `f16`.
    pub(crate) kv_e4m3: bool,
}

impl StreamEngineShape {
    /// **The shape of a `qwen4-exp` model** from its engine shape and its metadata's model shape, or the refusal of one
    /// this engine's kernels do not run (by name).
    ///
    /// # Errors
    /// A shape without the stream or the routed block, or one outside the kernels' contracts.
    pub(crate) fn of(engine: &EngineShape, model: &tenta_core_types::ModelShape) -> R<Self> {
        let stream = model
            .stream
            .as_ref()
            .ok_or("a qwen4-exp shape without its stream block")?;
        let moe = model
            .moe
            .as_ref()
            .ok_or("a qwen4-exp shape without its routed block")?;
        let widths = [
            stream.branches,
            stream.branch_rank,
            moe.expert_count,
            moe.top_k,
            moe.expert_width,
            moe.shared_width,
            stream.table_heads,
            stream.table_width,
            stream.table_conv_kernel,
            stream.table_conv_dilation,
            stream.index_budget,
            stream.index_block,
            stream.index_heads,
            stream.index_head_dim,
        ]
        .map(|value| value as u64);
        if stream.index_kv_heads != 1 {
            return Err(EngineError(
                "the stream engine runs an indexer of one key head only".into(),
            ));
        }
        Self::of_widths(engine, stream.table_layer as u64, widths)
    }

    /// **The shape of a `qwen4-exp` model from the host's word** (`ModelShapeRepr`'s routed and stream blocks), as
    /// [`Self::of`] reads the metadata's.
    ///
    /// # Errors
    /// As [`Self::of`].
    pub(crate) fn of_repr(
        engine: &EngineShape,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
    ) -> R<Self> {
        let (stream, moe) = (&shape.stream, &shape.moe);
        if stream.stream_present == 0 || moe.moe_present == 0 {
            return Err(EngineError(
                "a qwen4-exp shape without its stream or routed block".into(),
            ));
        }
        Self::of_widths(
            engine,
            stream.table_layer,
            [
                stream.branches,
                stream.branch_rank,
                moe.expert_count,
                moe.top_k,
                moe.expert_width,
                moe.shared_width,
                stream.table_heads,
                stream.table_width,
                stream.table_conv_kernel,
                stream.table_conv_dilation,
                stream.index_budget,
                stream.index_block,
                stream.index_heads,
                stream.index_head_dim,
            ],
        )
    }

    /// The shape of its widths (in [`Self::of_repr`]'s order), admitted.
    fn of_widths(engine: &EngineShape, table_layer: u64, widths: [u64; 14]) -> R<Self> {
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError("a stream width past 32 bits".into()))
        };
        let [
            branches,
            rank,
            experts,
            top_k,
            expert_width,
            shared_width,
            table_heads,
            table_width,
            table_conv_kernel,
            table_conv_dilation,
            index_budget,
            index_block,
            index_heads,
            index_width,
        ] = widths;
        let shape = Self {
            engine: *engine,
            branches: narrow(branches)?,
            rank: narrow(rank)?,
            experts: narrow(experts)?,
            top_k: narrow(top_k)?,
            expert_width: narrow(expert_width)?,
            shared_width: narrow(shared_width)?,
            table_layer: usize::try_from(table_layer)
                .map_err(|_| EngineError("the table layer past the host".into()))?,
            table_heads: narrow(table_heads)?,
            table_width: narrow(table_width)?,
            table_conv_kernel: narrow(table_conv_kernel)?,
            table_conv_dilation: narrow(table_conv_dilation)?,
            index_budget: narrow(index_budget)?,
            index_block: narrow(index_block)?,
            index_heads: narrow(index_heads)?,
            index_width: narrow(index_width)?,
            stage_start: 0,
            stage_end: engine.layers,
            group: None,
            kv_e4m3: false,
        };
        shape.admit()?;
        Ok(shape)
    }

    /// The kernels' contracts, each refused by name.
    fn admit(&self) -> R<()> {
        let e = &self.engine;
        let refuse = |what: &str| Err(EngineError(format!("the stream engine runs no {what}")));
        if e.head_dim != attention_prep::HEAD_WIDTH {
            return refuse("attention head of other than 256");
        }
        if e.hidden == 0 || !e.hidden.is_multiple_of(256) {
            return refuse("hidden width that is not whole 256-element steps");
        }
        if self.branches == 0
            || self.branches > 8
            || self.rank == 0
            || !self.rank.is_multiple_of(256)
        {
            return refuse("gated residual of that branch count or rank");
        }
        if self.experts == 0
            || !self.experts.is_multiple_of(32)
            || self.experts > stream_routed::ROUTE_MAX_EXPERTS
            || self.top_k == 0
            || self.top_k > stream_routed::MAX_TOP_K
        {
            return refuse("routed block of that expert count or top k");
        }
        if self.expert_width == 0
            || !self.expert_width.is_multiple_of(256)
            || self.shared_width == 0
            || !self.shared_width.is_multiple_of(32)
        {
            return refuse("expert of that width");
        }
        if self.table_heads == 0
            || !(self.table_heads * self.table_width).is_multiple_of(256)
            || !self.table_width.is_multiple_of(32)
            || self.table_layer >= e.layers
            || !(2..=8).contains(&self.table_conv_kernel)
            || !(1..=8).contains(&self.table_conv_dilation)
        {
            return refuse("n-gram layer of that shape");
        }
        if e.width == 0 || e.value_heads == 0 || e.key_heads == 0 || e.taps == 0 || e.interval == 0
        {
            return refuse("shape without its recurrence");
        }
        if e.rotary_dim == 0
            || e.rotary_dim > e.head_dim as usize
            || !e.rotary_dim.is_multiple_of(2)
        {
            return refuse("rotary of that width");
        }
        // the indexer's kernels (`stream_qsa`): blocks of 4 a pool block's 16 positions hold whole, 4 query heads of 128
        // and one key, the rotary of 64 (half 32) its prep reads, a budget of the select kernel's 512 blocks
        if self.index_block != INDEX_BLOCK
            || self.index_heads != INDEX_HEADS
            || self.index_width != INDEX_WIDTH
            || e.rotary_dim != 2 * stream_qsa::INDEX_ROTARY_HALF as usize
            || self.index_budget != stream_qsa::INDEX_BUDGET_BLOCKS * self.index_block
        {
            return refuse("indexer of that shape");
        }
        Ok(())
    }

    /// **Bytes of a pool block's indexer lane, a layer**: the pooled `f16` key of each of its blocks of
    /// [`Self::index_block`] positions.
    pub(crate) const fn index_lane_bytes(&self) -> u64 {
        (CUDA_POOL_BLOCK_POSITIONS / self.index_block) as u64 * self.index_width as u64 * 2
    }

    /// **Bytes of a seat's ring of raw indexer keys, a layer**: the `f32` raw keys of its open block's positions.
    pub(crate) const fn index_ring_bytes(&self) -> u64 {
        self.index_block as u64 * self.index_width as u64 * 4
    }

    /// The indexer's blocks a row of a seat of `max_blocks` pool blocks may see: the scores' stride.
    pub(crate) const fn index_blocks(&self, max_blocks: usize) -> u64 {
        max_blocks as u64 * (CUDA_POOL_BLOCK_POSITIONS / self.index_block) as u64
    }

    /// The selection mask's words a row: one bit an indexer block.
    pub(crate) const fn select_words(&self, max_blocks: usize) -> u64 {
        self.index_blocks(max_blocks).div_ceil(32)
    }

    /// **The shape of one stage of a span by layers**: the same model, running `layers` (a non-empty range inside it).
    ///
    /// # Errors
    /// An empty range or one past the model's layers.
    pub(crate) fn stage(self, layers: std::ops::Range<usize>) -> R<Self> {
        if layers.is_empty() || layers.end > self.engine.layers {
            return Err(EngineError(format!(
                "a stage of layers {layers:?} of a model of {}",
                self.engine.layers
            )));
        }
        Ok(Self {
            stage_start: layers.start,
            stage_end: layers.end,
            ..self
        })
    }

    /// **The same shape over a pool of E4M3 codes** (`codes`) or of half precision.
    pub(crate) const fn with_codes(self, codes: bool) -> Self {
        Self {
            kv_e4m3: codes,
            ..self
        }
    }

    /// **Bytes of a key or a value pool's block, a layer**: half precision two bytes an element, codes one.
    pub(crate) const fn kv_half_bytes(&self) -> u64 {
        crate::engine::pool_block_bytes_of(&self.engine, self.kv_e4m3) / 2
    }

    /// **Bytes of one pool block of one cached layer**, keys and values together ([`Self::kv_half_bytes`] twice).
    pub(crate) const fn kv_block_bytes(&self) -> u64 {
        2 * self.kv_half_bytes()
    }

    /// **The shape of a group's rank**: the same model at `place`, its shared expert laid at `shared_laid` rows (the
    /// heads are the rank's engine shape's, [`group::RankCut::engine_shape`]).
    pub(crate) const fn in_group(self, place: group::GroupPlace, shared_laid: u32) -> Self {
        Self {
            group: Some(place),
            shared_width: shared_laid,
            ..self
        }
    }

    /// **The experts this engine orders and their first**: every expert from zero on one card, a rank's own whole experts
    /// in a group.
    pub(crate) const fn own_experts(&self) -> (u32, u32) {
        match self.group {
            Some(place) => (place.own_experts, place.first_expert),
            None => (self.experts, 0),
        }
    }

    /// **Whether this engine runs the final mix and the head**: the last stage, and in a group rank zero alone.
    pub(crate) const fn holds_head(&self) -> bool {
        self.last_stage()
            && match self.group {
                Some(place) => place.rank == 0,
                None => true,
            }
    }

    /// The layers this engine runs.
    pub(crate) const fn stage_layers(&self) -> std::ops::Range<usize> {
        self.stage_start..self.stage_end
    }

    /// Whether this engine runs the model's first layer (it embeds a pass's rows).
    pub(crate) const fn first_stage(&self) -> bool {
        self.stage_start == 0
    }

    /// Whether this engine runs the model's last layer (it holds the final mix and the head).
    pub(crate) const fn last_stage(&self) -> bool {
        self.stage_end == self.engine.layers
    }

    /// Whether this engine runs the n-gram layer (it holds the table's products and the seats' histories).
    pub(crate) const fn holds_table(&self) -> bool {
        self.stage_start <= self.table_layer && self.table_layer < self.stage_end
    }

    /// The QSA layers this engine runs.
    pub(crate) fn stage_attention_layers(&self) -> usize {
        self.stage_layers()
            .filter(|layer| self.is_attention(*layer))
            .count()
    }

    /// Whether layer `layer` is a QSA layer (one in every `interval`, the last of each run).
    pub(crate) const fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.engine.interval)
    }

    /// The stream's values a row: `branches` copies of the hidden width.
    pub(crate) const fn stream_width(&self) -> u32 {
        self.branches * self.engine.hidden
    }

    /// The rows of a residual read's `down` and `inject` product: the rank and one scalar a branch, padded to whole
    /// 16-row tiles.
    pub(crate) const fn down_inject_rows(&self) -> u32 {
        (self.rank + self.branches).next_multiple_of(16)
    }

    /// The n-gram layer's input values a row: its heads' table rows concatenated.
    pub(crate) const fn table_values(&self) -> u32 {
        self.table_heads * self.table_width
    }

    /// The stream rows of a seat's n-gram convolution history.
    pub(crate) const fn history_rows(&self) -> u32 {
        (self.table_conv_kernel - 1) * self.table_conv_dilation
    }

    /// Bytes of one seat's recurrent page: every GDN layer's state and convolution window, the n-gram history and every
    /// QSA layer's ring of raw indexer keys ([`Self::page_places`]).
    pub(crate) fn page_bytes(&self, format: recurrence::StateFormat) -> u64 {
        self.page_places(format).bytes as u64
    }

    /// **Where the parts of a page lie in it**, one behind another in the snapshot's order.
    pub(crate) fn page_places(&self, format: recurrence::StateFormat) -> PagePlaces {
        let e = &self.engine;
        let mut bytes = 0;
        let mut take = |part: usize| {
            let at = bytes;
            bytes += part;
            at
        };
        let mut mixers: Vec<[usize; 2]> = self
            .stage_layers()
            .map(|layer| {
                if self.is_attention(layer) {
                    [0; 2]
                } else {
                    [
                        take(crate::engine::state_page_bytes(e, format)),
                        take(window_bytes(e) as usize),
                    ]
                }
            })
            .collect();
        let history = take(
            usize::from(self.holds_table())
                * self.history_rows() as usize
                * self.stream_width() as usize
                * 4,
        );
        // a seat restored or continued at a position inside a block pools that block's earlier keys from its rings
        for (layer, places) in self.stage_layers().zip(&mut mixers) {
            if self.is_attention(layer) {
                places[0] = take(self.index_ring_bytes() as usize);
            }
        }
        PagePlaces {
            mixers,
            history,
            bytes,
        }
    }

    /// **The bytes from one page to the next, what a seat's record takes of `P`** on a card that maps `granule` bytes at a
    /// time: whole granules, so that a page is mapped in one piece and no two pages share one.
    pub(crate) fn page_record_bytes(&self, format: recurrence::StateFormat, granule: u64) -> u64 {
        self.page_bytes(format).next_multiple_of(granule.max(1))
    }
}

/// **Where the parts of a seat's recurrent page lie in it** ([`StreamEngineShape::page_places`]).
pub(crate) struct PagePlaces {
    /// The parts of each of the engine's layers: a GDN layer's state and window, a QSA layer's ring (its second unread).
    pub(crate) mixers: Vec<[usize; 2]>,
    /// The n-gram history, empty on an engine without the layer.
    pub(crate) history: usize,
    /// The bytes of the whole page.
    pub(crate) bytes: usize,
}

/// Bytes of one seat's convolution window in one GDN layer.
fn window_bytes(e: &EngineShape) -> u64 {
    u64::from(e.taps) * u64::from(crate::engine::channels(e)) * 4
}

/// **A `Q8_0` matrix on the card**: its codes tile-major and its scales as the file's `f16` (row-major, `k / 32` a row,
/// widened in the kernels: `q8_gemm`'s `_f16_scales` builders), `n` rows (padded to whole tiles with zero rows) of `k`.
pub(crate) struct Q8 {
    pub(crate) codes: DeviceBuffer,
    pub(crate) scales: DeviceBuffer,
    pub(crate) k: u32,
    pub(crate) n: u32,
}

/// **A `BF16` matrix on the card**, row-major as stored, `n` rows (padded with zero rows to whole tiles) of `k`.
pub(crate) struct Bf16 {
    pub(crate) w: DeviceBuffer,
    pub(crate) k: u32,
    pub(crate) n: u32,
}

/// A product of the gated residual, of whichever encoding the file stores it in.
pub(crate) enum StreamMatrix {
    Q8(Q8),
    Bf16(Bf16),
}

impl StreamMatrix {
    pub(crate) const fn n(&self) -> u32 {
        match self {
            Self::Q8(w) => w.n,
            Self::Bf16(w) => w.n,
        }
    }

    /// Whether its activations are `Q8_0` codes (the kernels before it write them).
    pub(crate) const fn q8(&self) -> bool {
        matches!(self, Self::Q8(_))
    }
}

/// **A gated residual read**: the grouped norm's gains, `[down | inject]` and `up`.
pub(crate) struct Residual {
    pub(crate) norm: DeviceBuffer,
    pub(crate) down_inject: StreamMatrix,
    pub(crate) up: StreamMatrix,
}

/// A GDN mixer: its products, its constants, and its arenas of the seats' pages.
pub(crate) struct Gdn {
    pub(crate) qkv_gate: Q8,
    pub(crate) beta_alpha: Bf16,
    pub(crate) conv: DeviceBuffer,
    pub(crate) a: DeviceBuffer,
    pub(crate) dt_bias: DeviceBuffer,
    pub(crate) norm: DeviceBuffer,
    pub(crate) out: Q8,
    /// `[page][taps][channels]` `f32`.
    pub(crate) window: DeviceBuffer,
    /// `[page][value heads][width][width]` in the state format.
    pub(crate) state: DeviceBuffer,
}

/// A QSA mixer: its products, its head norms and its layer of the key/value pool.
pub(crate) struct Qsa {
    pub(crate) q: Q8,
    pub(crate) k: Q8,
    pub(crate) v: Q8,
    pub(crate) q_norm: DeviceBuffer,
    pub(crate) k_norm: DeviceBuffer,
    pub(crate) out: Q8,
    pub(crate) k_pool: DeviceBuffer,
    pub(crate) v_pool: DeviceBuffer,
    /// The indexer's products (`BF16`: the query heads, then the one raw key) and its head norms.
    pub(crate) index_q: Bf16,
    pub(crate) index_k: Bf16,
    pub(crate) index_q_norm: DeviceBuffer,
    pub(crate) index_k_norm: DeviceBuffer,
    /// The indexer lane of the pool: each pool block's pooled keys (`f16`, [`StreamEngineShape::index_lane_bytes`]).
    pub(crate) index_keys: DeviceBuffer,
    /// The seats' rings of raw indexer keys (`f32`, a page's [`StreamEngineShape::index_ring_bytes`]).
    pub(crate) index_ring: DeviceBuffer,
    /// **The layer's static cache scales** (`k_scale`, `v_scale`) an E4M3 pool's codes are written and read under: the
    /// file's `blk.<layer>.attn_k.cache_scale` and `attn_v.cache_scale` where it declares them (kept on the host,
    /// [`Namer::cache_scales`]), else [`STREAM_CACHE_SCALES`]; a half pool reads neither.
    pub(crate) cache_scales: (f32, f32),
}

pub(crate) enum StreamMixer {
    Gdn(Box<Gdn>),
    Qsa(Box<Qsa>),
}

/// **The routed feed-forward**: the router and the shared gate's row (`f32`), every expert's `[gate | up]` rows and its
/// `down` rows repacked by `repack_q4k` per expert, and the shared expert.
pub(crate) struct Routed {
    pub(crate) router: DeviceBuffer,
    pub(crate) shared_gate: DeviceBuffer,
    pub(crate) gate_up: DeviceBuffer,
    pub(crate) down: DeviceBuffer,
    pub(crate) shared: [Q8; 3],
}

/// **The n-gram layer**: its two products, its depthwise convolution's `BF16` taps, its three norms and the seats'
/// histories (`[page][history rows][stream width]` `f32`).
pub(crate) struct Ngram {
    pub(crate) key: Q8,
    pub(crate) value: Q8,
    pub(crate) conv: DeviceBuffer,
    pub(crate) norm_key: DeviceBuffer,
    pub(crate) norm_query: DeviceBuffer,
    pub(crate) norm_conv: DeviceBuffer,
    pub(crate) history: DeviceBuffer,
}

pub(crate) struct StreamLayer {
    pub(crate) attn: Residual,
    pub(crate) mixer: StreamMixer,
    pub(crate) ffn: Residual,
    pub(crate) routed: Routed,
}

/// The kernels of the pass.
pub(crate) struct Kernels {
    pub(crate) _modules: Vec<Arc<LoadedModule>>,
    pub(crate) q8_quant: Function,
    /// A decode pass's `Q8` product of one slice (`q8_gemm_s8_decode_f16_scales`: a wide matrix, its loads a ring deep, a merged
    /// matrix's two products written to their own outputs in one launch).
    pub(crate) q8_decode: Function,
    /// The `Q8` product of a pass of up to [`WARP_PRODUCT_ROWS`] rows (`q8_gemm_s8_sliced_g{1,2,4}_f16_scales`, one a count of
    /// [`SLICED_GROUPS`]), its contraction cut into the slices of [`k_slices::k_slices`], one a block-plane, summed by
    /// [`Self::sum_slices`].
    pub(crate) q8_sliced: Vec<Function>,
    /// The prompt rows' `Q8` product (`q8_gemm_s8_tiled_sliced_f16_scales`, staged through shared memory, the same slices summed in
    /// the block), the same bits as [`Self::q8_sliced`]'s at every row count, and its ring's stages (the main engine's:
    /// four on sm_121a): on blocks of 128 weight rows, then of 64 ([`q8_gemm::takes_narrow_blocks`]).
    pub(crate) q8_tiled: [Function; 2],
    pub(crate) q8_tiled_stages: u32,
    /// A decode pass's `BF16` product (`bf16_gemm_sliced`), the slices of [`k_slices::k_slices`].
    pub(crate) bf16_sliced: Function,
    /// The prompt rows' `BF16` products (`bf16_gemm_tiled`, one a [`bf16_gemm::TiledBlock::ALL`] block) over rows
    /// rounded once by `round_bf16`: the same bits as [`Self::bf16_sliced`]'s.
    pub(crate) bf16_tiled: Vec<Function>,
    /// The decode road's sum of a product's slices in ascending order (`sum_slices`).
    pub(crate) sum_slices: Function,
    /// The decode road's sums of up to [`k_slices::SLICE_SETS`] products' slices in one launch (`sum_slice_sets`).
    pub(crate) sum_sets: Function,
    pub(crate) round_bf16: Function,
    /// The grouped norm, plain and with `Q8_0` codes.
    pub(crate) norm: [Function; 2],
    /// The mix's scalars, plain and with `Q8_0` codes.
    pub(crate) mix_scalars: [Function; 2],
    pub(crate) mix_read: Function,
    pub(crate) write: Function,
    /// A block's write and its next read's norm in one launch (`stream_write_norm`), plain and with `Q8_0` codes,
    /// where the hidden width is one the kernel holds ([`fused_write`]).
    pub(crate) write_norm: Option<[Function; 2]>,
    pub(crate) ngram_decode: Function,
    pub(crate) ngram_gate: Function,
    pub(crate) ngram_conv: Function,
    pub(crate) conv: Function,
    pub(crate) conv_chunk: Function,
    pub(crate) conv_commit: Function,
    pub(crate) delta: Function,
    pub(crate) delta_group: DeltaGroup,
    /// A verify pass's and a commit's recurrences over runs (`conv_silu_runs_f32`, `delta_rule_runs_f32_in` with the
    /// sigmoid gate): each run from the page it reads to the page it writes, op for op [`Self::conv`]'s and
    /// [`Self::delta`]'s row by row.
    pub(crate) conv_runs: Function,
    pub(crate) delta_runs: Function,
    pub(crate) prep: Function,
    pub(crate) flash: FlashDecode,
    /// The QSA indexer's kernels (`stream_qsa`): its queries and pooled keys, the open blocks' rings, the scores of a
    /// tile of a seat's rows or of one row, and the selection.
    pub(crate) index_prep: Function,
    pub(crate) index_ring: Function,
    pub(crate) index_scores: Function,
    pub(crate) index_scores_row: Function,
    pub(crate) index_select: Function,
    /// The router: its logits over a tile of rows (the narrow tile's kernel, then the wide one's, a decode
    /// pass's with a warp a column, `route_logits_rows`: the same bits), then each row's rule (`stream_routed`).
    pub(crate) route_logits: Vec<Function>,
    pub(crate) route_logits_rows: Function,
    pub(crate) route_rule: Function,
    pub(crate) group: Function,
    /// `stream_gate_up` and `stream_down` for each tiling of [`ROUTED_TILINGS`].
    pub(crate) gate_up: Vec<Function>,
    pub(crate) down: Vec<Function>,
    pub(crate) combine: Function,
    pub(crate) kq_quant: Function,
    pub(crate) kq_silu_quant: Function,
    /// The shared expert's activations and their codes from its gate's and up's slices (`stream_shared_act_q8`).
    pub(crate) shared_act: Function,
    pub(crate) gather_last: Function,
    pub(crate) greedy: Function,
}

/// **The most rows of a decode pass's products**: a pass of up to this many rows takes the sliced decode products
/// (`q8_gemm_s8_sliced`, `bf16_gemm_sliced`, their slices summed by `sum_slices`), a wider one the tiled products, which sum
/// the same slices in the block: the same bits at every row count.
pub(crate) const SLICED_DECODE_ROWS: u32 = 8;

/// **The most rows of a pass whose products run in the warp**: from nine rows on a warp takes two groups of eight tokens, from
/// 17 on four, the weights read once for all of them ([`warp_groups`]); a wider pass takes the tiled products. Every form
/// holds the same bits (`k_slices`' card tests), so this is a cost choice alone.
pub(crate) const WARP_PRODUCT_ROWS: u32 = 32;

/// **The most rows of a pass whose residual reads run in the warp on `target`** (`read`'s `[down | inject]`, 81 a pass of
/// Qwen4-35B-A3B): a long narrow product costs the tile a launch whatever its rows. 8,192 x 272, the tile against the
/// warp: on one RTX 3090 124 against 51 us at 256 rows and 150 against 114 at 512, on the GB10 80 against 52 at 128 and 81
/// against 84 at 256; sm_89 was not measured and keeps the tile. The slices' planes lie in the mixers' `mixed`, which holds
/// a row of the stream's width and stands empty between two layers.
pub(crate) const fn warp_read_rows(target: Target) -> u32 {
    match target {
        Target::Sm86 => 512,
        Target::Sm89 => WARP_PRODUCT_ROWS,
        Target::Sm121a => 128,
    }
}

/// The groups of eight tokens the sliced products are loaded for ([`Kernels::q8_sliced`]).
pub(crate) const SLICED_GROUPS: [u32; 3] = [1, 2, 4];

/// **Which of [`SLICED_GROUPS`] a product of `m` rows in the warp takes**: the fewest that hold its rows, the most where
/// none does.
pub(crate) fn warp_groups(m: u32) -> usize {
    SLICED_GROUPS
        .iter()
        .position(|groups| m <= 8 * groups)
        .unwrap_or(SLICED_GROUPS.len() - 1)
}

/// **The regions of a decode pass's slice planes**: the QSA layer's key, value and the indexer's two products leave their
/// planes at once for one sum (`sum_slice_sets`), the shared expert's gate and up for its activations' launch.
pub(crate) const SLICE_REGIONS: usize = k_slices::SLICE_SETS;

/// **Whether a block's write is its next read's norm** (`stream_write_norm`, one launch): a hidden width of whole
/// 256-element strides, at most [`stream_residual::WRITE_NORM_MOST_PER_THREAD`] a thread; else the write launches on
/// its own.
pub(crate) const fn fused_write(hidden: u32) -> bool {
    hidden > 0
        && hidden.is_multiple_of(stream_residual::RESIDUAL_THREADS)
        && hidden / stream_residual::RESIDUAL_THREADS <= stream_residual::WRITE_NORM_MOST_PER_THREAD
}

/// The bytes of one slice region: [`WARP_PRODUCT_ROWS`] rows of [`k_slices::SLICE_PARTS_WIDTH`] partial sums.
const fn slice_region_bytes() -> u64 {
    WARP_PRODUCT_ROWS as u64 * k_slices::SLICE_PARTS_WIDTH as u64 * 4
}

/// **The rows of the indexer's scores buffer** (`step::score_slices`): it holds this many rows at the engine's whole
/// reach, so a pass whose rows see past 256K positions takes its scores a slice of these rows at a time, a shorter one
/// more rows a slice at its own stride (a row's scores and selection are its own). Whole tiles of `qsa_index_scores`
/// ([`stream_qsa::SCORE_TILE_ROWS`]).
pub(crate) const SCORE_SLICE_ROWS: u32 = stream_qsa::SCORE_TILE_ROWS;

/// The tilings `stream_routed::grouped_tiling` answers, each loaded once.
pub(crate) const ROUTED_TILINGS: [(u32, usize); 3] = [(2, 1), (4, 2), (4, 4)];

/// **The step buffers**, each sized for the engine's widest pass ([`StepSizes`]).
pub(crate) struct Buffers {
    pub(crate) ids: DeviceBuffer,
    pub(crate) pos: DeviceBuffer,
    pub(crate) lens: DeviceBuffer,
    pub(crate) pages: DeviceBuffer,
    pub(crate) starts: DeviceBuffer,
    pub(crate) counts: DeviceBuffer,
    pub(crate) table: DeviceBuffer,
    pub(crate) table_rows: DeviceBuffer,
    pub(crate) stream: DeviceBuffer,
    pub(crate) n: DeviceBuffer,
    pub(crate) n_codes: DeviceBuffer,
    pub(crate) n_scale: DeviceBuffer,
    pub(crate) di: DeviceBuffer,
    pub(crate) low: DeviceBuffer,
    pub(crate) low_codes: DeviceBuffer,
    pub(crate) low_scale: DeviceBuffer,
    pub(crate) scalars: DeviceBuffer,
    pub(crate) up: DeviceBuffer,
    pub(crate) x: DeviceBuffer,
    pub(crate) x_codes: DeviceBuffer,
    pub(crate) x_scale: DeviceBuffer,
    pub(crate) y: DeviceBuffer,
    pub(crate) mixed: DeviceBuffer,
    pub(crate) z: DeviceBuffer,
    pub(crate) beta: DeviceBuffer,
    pub(crate) alpha: DeviceBuffer,
    pub(crate) conv_out: DeviceBuffer,
    pub(crate) attended: DeviceBuffer,
    /// The codes and scales of the widest `Q8_0` input past the block input (the mixers' outputs, the shared
    /// expert's `down`).
    pub(crate) a_codes: DeviceBuffer,
    pub(crate) a_scale: DeviceBuffer,
    pub(crate) qfull: DeviceBuffer,
    pub(crate) kproj: DeviceBuffer,
    pub(crate) vproj: DeviceBuffer,
    pub(crate) qrow: DeviceBuffer,
    pub(crate) qgate: DeviceBuffer,
    pub(crate) attn_out: DeviceBuffer,
    pub(crate) attn_gated: DeviceBuffer,
    pub(crate) flash_work: DeviceBuffer,
    /// **The rotary table in host memory the card reads in place** (`[position][rotary_dim / 2]` cosines, then sines):
    /// the whole window's rows, read a few hundred bytes a row by the two prep kernels, so the card keeps none of them.
    pub(crate) rotary: HostRotaryTable,
    pub(crate) route_logits: DeviceBuffer,
    pub(crate) x_bf16: DeviceBuffer,
    /// A decode pass's products' partial sums, one plane a slice (`[slices][m][n]`, at most [`WARP_PRODUCT_ROWS`] rows
    /// of [`k_slices::SLICE_PARTS_WIDTH`]), in [`SLICE_REGIONS`] regions so several products' planes stand until one
    /// launch reads them all; held for [`Self::slice_regions`], which alias it.
    pub(crate) _slice_parts: DeviceBuffer,
    /// [`Self::slice_parts`]' regions, one a product whose planes wait for their reader.
    pub(crate) slice_regions: Vec<DeviceBuffer>,
    pub(crate) route_ids: DeviceBuffer,
    pub(crate) route_weights: DeviceBuffer,
    pub(crate) gate_logits: DeviceBuffer,
    pub(crate) order: DeviceBuffer,
    pub(crate) slot_of: DeviceBuffer,
    pub(crate) offsets: DeviceBuffer,
    pub(crate) work: DeviceBuffer,
    pub(crate) kq_codes: DeviceBuffer,
    pub(crate) kq_scale: DeviceBuffer,
    pub(crate) kq_sum: DeviceBuffer,
    pub(crate) gate: DeviceBuffer,
    pub(crate) gate_up_unused: DeviceBuffer,
    pub(crate) up_slots: DeviceBuffer,
    pub(crate) down_codes: DeviceBuffer,
    pub(crate) down_scale: DeviceBuffer,
    pub(crate) down_sum: DeviceBuffer,
    pub(crate) expert_out: DeviceBuffer,
    pub(crate) shared_gate_out: DeviceBuffer,
    pub(crate) shared_up_out: DeviceBuffer,
    pub(crate) shared_out: DeviceBuffer,
    pub(crate) e: DeviceBuffer,
    pub(crate) e_codes: DeviceBuffer,
    pub(crate) e_scale: DeviceBuffer,
    pub(crate) keys: DeviceBuffer,
    pub(crate) value: DeviceBuffer,
    pub(crate) gated: DeviceBuffer,
    pub(crate) normed: DeviceBuffer,
    pub(crate) x_last: DeviceBuffer,
    pub(crate) last_codes: DeviceBuffer,
    pub(crate) last_scale: DeviceBuffer,
    pub(crate) logits: DeviceBuffer,
    pub(crate) picked: DeviceBuffer,
    pub(crate) index_q: DeviceBuffer,
    pub(crate) index_k: DeviceBuffer,
    pub(crate) index_q_rotated: DeviceBuffer,
    pub(crate) index_scores: DeviceBuffer,
    pub(crate) select: DeviceBuffer,
}

/// **The rotary table, pinned host pages mapped into the card's address space**: the cosines and the sines of every
/// position of the window, each `[position][rotary_dim / 2]` `f32`s, and the device addresses the kernels read them at.
pub(crate) struct HostRotaryTable {
    _cos: crate::driver::PinnedBuffer,
    _sin: crate::driver::PinnedBuffer,
    pub(crate) cos_at: u64,
    pub(crate) sin_at: u64,
}

impl HostRotaryTable {
    /// Pins and maps the two tables and writes them.
    ///
    /// # Errors
    /// The pinning's or the mapping's refusal.
    fn new(card: &Arc<Card>, cos: &[f32], sin: &[f32]) -> R<Self> {
        let pinned = |values: &[f32]| -> R<(crate::driver::PinnedBuffer, u64)> {
            let words: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            let (mut buffer, at) = card.alloc_pinned_mapped(words.len().max(4)).map_err(fail)?;
            buffer.copy_in(0, &words).map_err(fail)?;
            Ok((buffer, at))
        };
        let ((cos, cos_at), (sin, sin_at)) = (pinned(cos)?, pinned(sin)?);
        Ok(Self {
            _cos: cos,
            _sin: sin,
            cos_at,
            sin_at,
        })
    }
}

/// **The host bytes of the rotary table** ([`HostRotaryTable`]): the window's positions, cosines and sines.
#[must_use]
pub(crate) fn rotary_table_bytes(shape: &StreamEngineShape, limits: &EngineLimits) -> u64 {
    let positions = limits.max_blocks as u64 * u64::from(CUDA_POOL_BLOCK_POSITIONS);
    2 * positions * (shape.engine.rotary_dim as u64 / 2) * 4
}

/// **The step buffers a pass's phases share** (guest, host): a QSA layer's buffers live in a GDN layer's and the n-gram
/// layer's, the n-gram layer's normed rows in a GDN layer's `mixed`, a read's branch rows (`up`) and the routed experts'
/// gate and up slots in a GDN layer's temporaries. The phases run one after another on the engine's one stream, each
/// writing a buffer before it reads it, and none reads another's after it ends (a read's rows are spent by its own
/// `mix_read`, the slots by `kq_silu_quant`), so a guest is the host's bytes ([`step_sizes`] prices the host as wide as
/// its widest guest). The n-gram layer's `gated` and `value` lend nothing:
/// a verify commit's replay reads `gated` past the pass.
pub(crate) const SHARED_STEP_BUFFERS: [(&str, &str); 9] = [
    ("qfull", "mixed"),
    ("normed", "mixed"),
    ("qrow", "conv_out"),
    ("qgate", "keys"),
    ("attn_out", "z"),
    ("attn_gated", "attended"),
    ("up", "conv_out"),
    ("gate", "z"),
    ("up_slots", "attended"),
];

/// **The bytes of every step buffer of an engine of `shape` over `limits` for passes of `rows` rows**, in [`Buffers`]'
/// order: the one list the build allocates and the working set prices, so the two agree by construction. A buffer a pass
/// writes whole follows `rows` (the floor's [`STREAM_MAX_ROWS`] or a wide pass's [`STREAM_WIDE_ROWS`]); one a wide pass
/// reads a piece at a time (the seat table cut to the pass's reach, the indexer's scores and selection, the attention's
/// workspace) and the head's stay at the floor.
#[must_use]
pub(crate) fn step_sizes(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    rows: usize,
) -> Vec<(&'static str, u64)> {
    let e = &shape.engine;
    let floor = limits.max_rows.min(STREAM_MAX_ROWS) as u64;
    let rows = rows as u64;
    let seats = limits.seats.max(1) as u64;
    let hidden = u64::from(e.hidden);
    let stream = u64::from(shape.stream_width());
    let di = u64::from(shape.down_inject_rows());
    let rank = u64::from(shape.rank);
    let channels = u64::from(crate::engine::channels(e));
    let inner = u64::from(e.value_heads * e.width);
    let coefficients = u64::from(crate::engine::coefficient_rows(e));
    let qd = u64::from(e.q_heads * e.head_dim);
    let kv = u64::from(e.kv_heads * e.head_dim);
    let top_k = u64::from(shape.top_k);
    let slots = rows * top_k;
    let width = u64::from(shape.expert_width);
    let shared = u64::from(shape.shared_width);
    let table = u64::from(shape.table_values());
    // the widest input a `Q8_0` product reads past the block input: the mixers' outputs and the shared `down`
    let widest = inner.max(qd).max(shared).max(stream).max(table);
    let logit_rows = limits.logit_rows().min(STREAM_MAX_ROWS) as u64;
    // by the pass rows the engine is built over (`NvidiaStreamEngine::cut`): a launch carries no more of them
    let built = EngineLimits {
        max_rows: limits.max_rows.min(STREAM_MAX_ROWS),
        ..*limits
    };
    let flash = crate::engine::flash_decode_bytes(e.head_dim, e.q_heads, e.kv_heads, &built);
    let (_, groups) = stream_routed::grouped_tiling(slots as u32, shape.experts);
    let work = u64::from(stream_routed::work_list_bytes(
        slots as u32,
        shape.experts,
        ROUTED_TILINGS
            .iter()
            .map(|(_, groups)| *groups)
            .max()
            .unwrap_or(groups),
    ));
    let table_bytes = u64::from(shape.table_heads)
        * RowEncoding::Iq4Nl
            .row_bytes(shape.table_width as usize)
            .unwrap_or(0) as u64;
    vec![
        ("ids", rows * 4),
        ("pos", rows * 4),
        ("lens", rows * 4),
        ("pages", rows * 4),
        ("starts", rows * 4),
        ("counts", rows * 4),
        ("table", floor * limits.max_blocks as u64 * 4),
        ("table_rows", rows * table_bytes),
        ("stream", rows * stream * 4),
        ("n", rows * stream * 4),
        ("n_codes", rows * stream),
        ("n_scale", rows * stream / 32 * 4),
        ("di", rows * di * 4),
        ("low", rows * rank * 4),
        ("low_codes", rows * rank),
        ("low_scale", rows * rank / 32 * 4),
        ("scalars", rows * u64::from(shape.branches) * 4),
        ("x", rows * hidden * 4),
        // a prompt pass's BF16 products' input rounded once, as wide as the widest (the stream's `down_inject`)
        ("x_bf16", rows * u64::from(shape.stream_width()) * 2),
        // a decode pass's products' slices (`k_slices`), the same at every pass width, a region a product read later
        ("slice_parts", SLICE_REGIONS as u64 * slice_region_bytes()),
        ("x_codes", rows * hidden),
        ("x_scale", rows * hidden / 32 * 4),
        ("y", rows * hidden * 4),
        // a mixer's buffers, each as wide as the widest of the other phases' buffers it lends itself to
        // ([`SHARED_STEP_BUFFERS`]): a GDN layer's, a QSA layer's, the n-gram layer's, a read's and the routed experts'
        // never stand at once
        ("mixed", rows * channels.max(2 * qd).max(stream) * 4),
        ("z", rows * inner.max(qd).max(top_k * width) * 4),
        ("beta", rows * coefficients * 4),
        ("alpha", rows * coefficients * 4),
        ("conv_out", rows * channels.max(qd).max(stream) * 4),
        ("attended", rows * inner.max(qd).max(top_k * width) * 4),
        ("a_codes", rows * widest),
        ("a_scale", rows * widest / 32 * 4),
        ("kproj", rows * kv * 4),
        ("vproj", rows * kv * 4),
        ("flash_work", flash),
        (
            "route_logits",
            stream_routed::route_logits_bytes(rows as u32, shape.experts),
        ),
        ("route_ids", slots * 4),
        ("route_weights", slots * 4),
        ("gate_logits", rows * 4),
        ("order", slots * 4),
        ("slot_of", slots * 4),
        ("offsets", (u64::from(shape.experts) + 1) * 4),
        ("work", work),
        ("kq_codes", rows * hidden),
        ("kq_scale", rows * hidden / 32 * 4),
        ("kq_sum", rows * hidden / 32 * 4),
        ("gate_up_unused", 16),
        ("down_codes", slots * width),
        ("down_scale", slots * width / 32 * 4),
        ("down_sum", slots * width / 32 * 4),
        ("expert_out", slots * hidden * 4),
        ("shared_gate_out", rows * shared * 4),
        ("shared_up_out", rows * shared * 4),
        ("shared_out", rows * hidden * 4),
        ("e", rows * table * 4),
        ("e_codes", rows * table),
        ("e_scale", rows * table / 32 * 4),
        ("keys", rows * stream.max(qd) * 4),
        ("value", rows * hidden * 4),
        ("gated", rows * stream * 4),
        ("x_last", seats.min(floor) * hidden * 4),
        // the head's rows: a seat's last row, or every row of a verify pass (at most the logit rows)
        ("last_codes", seats.max(logit_rows).min(floor) * hidden),
        (
            "last_scale",
            seats.max(logit_rows).min(floor) * hidden / 32 * 4,
        ),
        ("logits", logit_rows * u64::from(e.vocabulary) * 4),
        ("picked", logit_rows * 16),
        // the indexer's: its products, its rotated queries, a row's scores of every block it may see and its selection
        (
            "index_q",
            rows * u64::from(shape.index_heads * shape.index_width) * 4,
        ),
        ("index_k", rows * u64::from(shape.index_width) * 4),
        (
            "index_q_rotated",
            rows * u64::from(shape.index_heads * shape.index_width) * 4,
        ),
        (
            "index_scores",
            floor.min(u64::from(SCORE_SLICE_ROWS)) * shape.index_blocks(limits.max_blocks) * 4,
        ),
        ("select", floor * shape.select_words(limits.max_blocks) * 4),
    ]
}

/// **The bytes the seats' recurrent pages take on the card outside the one budget**: `limits.pages()` pages of
/// [`StreamEngineShape::page_bytes`] (one a seat) and the verify shadows past them, in one allocation. Under the one
/// budget the same pages are a reservation whose pages are records of `P`, mapped as seats take them.
#[must_use]
pub(crate) fn page_allocation(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    format: recurrence::StateFormat,
) -> u64 {
    // the seats' pages and the verify shadows past them (group 22, `verify.rs`); a cut prompt pass's walk is a record of
    // `P` under the one budget alone (`cut.rs`)
    (limits.pages() + limits.verify_lanes) as u64 * shape.page_bytes(format)
}

/// **The rows of a pass at the floor and of a wide pass** of an engine over `limits`: its step buffers' floor and the
/// widest pass their tails reach.
#[must_use]
pub(crate) fn wide_rows(limits: &EngineLimits) -> (usize, usize) {
    let floor = limits.max_rows.min(STREAM_MAX_ROWS);
    (floor, STREAM_WIDE_ROWS.max(floor))
}

/// **The widest pass `shape`'s group kernel orders** (`stream_group`): its bitmap holds `experts` words a 32 rows
/// ([`stream_routed::GROUP_MAX_BITMAP_WORDS`]) and its packed counts a pass's slots in 16 bits
/// ([`stream_routed::GROUP_MAX_SLOTS`]), at most [`STREAM_WIDE_ROWS`], in whole floor passes ([`STREAM_MAX_ROWS`]).
/// A chunk run joins no pass wider, so a shape the group kernel orders narrower is cut before any effect.
#[must_use]
pub(crate) fn widest_pass_rows(shape: &StreamEngineShape) -> usize {
    let bitmap = 32 * (stream_routed::GROUP_MAX_BITMAP_WORDS / shape.experts.max(1));
    let slots = stream_routed::GROUP_MAX_SLOTS / shape.top_k.max(1);
    let widest = (bitmap.min(slots) as usize).min(STREAM_WIDE_ROWS);
    widest - widest % STREAM_MAX_ROWS
}

/// **The pass scratch's words**: the wide passes a chunk run's pass scratch record is taken for, each a whole number of
/// the floor's passes (the narrowest that holds a run's widest pass is mapped).
pub(crate) const WIDE_WORDS: [usize; 4] = [256, 512, 1_024, STREAM_WIDE_ROWS];

/// **The working set of an engine of `shape` over `limits`**: every step buffer ([`step_sizes`], at the floor where its
/// rows past it are the pass scratch's, [`held::held_at_the_floor`]), the sampled picker's
/// parameters and records and, outside the one budget, the seats' recurrent pages ([`page_allocation`]), each an
/// allocation in the card's granule; the word table's `Q8_0` rows are host-resident weights. The key/value pool is the
/// host's `P`, and under the one budget (`one_budget`) the pages are records of it, priced by no working set.
#[must_use]
pub(crate) fn working_parts(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    state_value_bytes: u32,
    (integrated, one_budget): (bool, bool),
) -> tenta_pool_runtime::WorkingParts {
    let format = if state_value_bytes == 2 {
        recurrence::StateFormat::F16
    } else {
        recurrence::StateFormat::F32
    };
    let capacity = limits.logit_rows().min(STREAM_MAX_ROWS) as u64;
    // every buffer at the floor where it grows (its rows past the floor the pass scratch record of `P`), else whole
    let (floor, wide) = wide_rows(limits);
    let at = |rows: usize| -> Vec<u64> {
        step_sizes(shape, limits, rows)
            .into_iter()
            .map(|(_, bytes)| bytes)
            .collect()
    };
    let mut sizes = held::held_at_the_floor(
        &at(floor),
        &at(wide),
        (floor, wide),
        held::TailRule::WideGranules,
    );
    sizes.extend([
        crate::emitter::kernels::sampled_pick::PARAMS_BYTES as u64 * capacity,
        crate::emitter::kernels::sampled_pick::SAMPLED_RECORD_BYTES as u64 * capacity,
    ]);
    if !one_budget {
        sizes.push(page_allocation(shape, limits, format));
    }
    // verification's saved sets and run arrays (fixed: the shadows are pages)
    sizes.extend(verify::verify_sizes(shape, limits));
    // a cut prompt pass's kept stream and table, under the one budget only (ABI 80)
    sizes.extend(cut::cut_sizes(shape, limits, one_budget));
    let e = &shape.engine;
    tenta_pool_runtime::WorkingParts {
        pass_scratch: held::held_allocations(sizes, integrated),
        host_resident_weights: u64::from(shape.first_stage())
            * u64::from(e.vocabulary)
            * u64::from(e.hidden)
            / 32
            * Q8_BLOCK_BYTES as u64,
        host_held: pinned_pieces(shape, limits, one_budget).iter().sum(),
        ..tenta_pool_runtime::WorkingParts::default()
    }
}

/// **A stage's working parts on a span by layers** (`span::NvidiaStreamSpan`, ABI 56 `plan_stage_working_set`): the
/// stage's own engine (`shape` cut to its layers) outside the one budget, every step buffer mapped for good at the stage's
/// widest word (a span takes no pass scratch record of `P`), and, on every stage but the first, its inbox of
/// [`SPAN_HANDOFF_SLOTS`] hand-off slots of the widest word's stream rows as the exchange part.
#[must_use]
pub(crate) fn stage_working_parts(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    state_value_bytes: u32,
    integrated: bool,
) -> tenta_pool_runtime::WorkingParts {
    let format = if state_value_bytes == 2 {
        recurrence::StateFormat::F16
    } else {
        recurrence::StateFormat::F32
    };
    let capacity = limits.logit_rows().min(STREAM_MAX_ROWS) as u64;
    let (floor, _) = wide_rows(limits);
    let wide = widest_pass_rows(shape).max(floor);
    let mut sizes: Vec<u64> = step_sizes(shape, limits, wide)
        .into_iter()
        .map(|(_, bytes)| bytes)
        .collect();
    sizes.extend([
        crate::emitter::kernels::sampled_pick::PARAMS_BYTES as u64 * capacity,
        crate::emitter::kernels::sampled_pick::SAMPLED_RECORD_BYTES as u64 * capacity,
    ]);
    sizes.push(page_allocation(shape, limits, format));
    sizes.extend(verify::verify_sizes(shape, limits));
    sizes.extend(cut::cut_sizes(shape, limits, false));
    let exchange = if shape.first_stage() {
        Vec::new()
    } else {
        vec![(wide * shape.stream_width() as usize * 4) as u64; SPAN_HANDOFF_SLOTS]
    };
    let e = &shape.engine;
    tenta_pool_runtime::WorkingParts {
        pass_scratch: held::held_allocations(sizes, integrated),
        exchange,
        host_resident_weights: u64::from(shape.first_stage())
            * u64::from(e.vocabulary)
            * u64::from(e.hidden)
            / 32
            * Q8_BLOCK_BYTES as u64,
        host_held: pinned_pieces(shape, limits, false).iter().sum(),
        ..tenta_pool_runtime::WorkingParts::default()
    }
}

/// **The page-locked buffers of an engine of `shape` over `limits`**, one entry a registration: a chained round's staging,
/// pick slots and turn pages ([`chain`]), the page that a pass's embedded rows leave the host from ([`embed`]), the
/// rotary table and, on an engine that `moves_images` (one card under the one budget), the card transfer's staging banks.
#[must_use]
pub(crate) fn pinned_pieces(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
    moves_images: bool,
) -> Vec<u64> {
    let mut pieces = chain::chain_pinned_pieces(shape, limits, side_row_bytes(shape));
    pieces.extend(embed::page_bytes(shape, limits).map(|bytes| bytes as u64));
    pieces.push(rotary_table_bytes(shape, limits));
    if moves_images {
        pieces.extend([STREAM_BANK_BYTES as u64; STREAM_BANKS]);
    }
    pieces
}

/// **The bytes of one n-gram side row**: the table's row in its encoding (ABI 78), `table_heads` of them a step row; zero
/// for a width the encoding cannot hold (refused at the build).
#[must_use]
pub(crate) fn side_row_bytes(shape: &StreamEngineShape) -> usize {
    RowEncoding::Iq4Nl
        .row_bytes(shape.table_width as usize)
        .unwrap_or(0)
}

/// **The static scales an E4M3 pool's codes are read under where the file declares none** (`k_scale`, `v_scale`): 1,
/// vLLM's default for a static FP8 cache without a checkpoint's scales, as `engine::layer_cache_scales` answers (a
/// llama.cpp `qwen4exp` GGUF declares none). A file that declares a layer's scales is read under them
/// ([`Qsa::cache_scales`], folded out of the readers as decision A defines).
pub(crate) const STREAM_CACHE_SCALES: (f32, f32) = (1.0, 1.0);

/// **The key/value pool's arenas, `(blocks, bytes a block)`**: a key and a value pool of `pool_blocks` blocks for every
/// QSA layer, then every QSA layer's indexer lane (the pooled keys, [`StreamEngineShape::index_lane_bytes`] a block),
/// which the host prices as part of a block's key half (`plugin::placement::kv_block_bytes`); the arena order of the pool
/// device (`pool.rs`).
#[must_use]
pub(crate) fn pool_allocations(
    shape: &StreamEngineShape,
    limits: &EngineLimits,
) -> Vec<(usize, usize)> {
    let half = shape.kv_half_bytes() as usize;
    let blocks = limits.pool_blocks.max(1);
    let mut arenas = vec![(blocks, half); 2 * shape.stage_attention_layers()];
    arenas.extend(std::iter::repeat_n(
        (blocks, shape.index_lane_bytes() as usize),
        shape.stage_attention_layers(),
    ));
    arenas
}

/// **One tensor's record**, by its GGUF name, from the metadata's sources (sorted by name).
fn source<'a>(sources: &'a [ResidentMetadataSource], name: &str) -> R<&'a ResidentMetadataSource> {
    sources
        .binary_search_by(|source| source.name.as_str().cmp(name))
        .ok()
        .map(|at| &sources[at])
        .ok_or_else(|| EngineError(format!("the qwen4-exp file holds no {name}")))
}

/// A record's two inner dimensions `(k, n)` (GGUF order: the columns first), and the outer one (`1` for a matrix).
fn dims(source: &ResidentMetadataSource) -> R<(u32, u32, u32)> {
    let d = &source.source_dimensions;
    let narrow = |value: u64| {
        u32::try_from(value)
            .map_err(|_| EngineError(format!("{}: a dimension past 32 bits", source.name)))
    };
    match d.as_slice() {
        [k] => Ok((narrow(*k)?, 1, 1)),
        [k, n] => Ok((narrow(*k)?, narrow(*n)?, 1)),
        [k, n, outer] => Ok((narrow(*k)?, narrow(*n)?, narrow(*outer)?)),
        _ => Err(EngineError(format!(
            "{}: {} dimensions",
            source.name,
            d.len()
        ))),
    }
}

/// **The one record of a pair the engine reads merged** (llama.cpp's `hc_*_down_inject`, `attn_qkv_gate`,
/// `ssm_beta_alpha`), or the refusal by name of a file that stores the two apart.
fn merged(pair: &StreamPair) -> R<&StreamTensor> {
    pair.merged().ok_or_else(|| {
        EngineError(format!(
            "{} and {} are two records; the stream engine reads the pair merged, as llama.cpp's converter writes it",
            pair.tensors().first().map_or("", |tensor| tensor.name.as_str()),
            pair.tensors().last().map_or("", |tensor| tensor.name.as_str())
        ))
    })
}

/// The encodings the stream profile keeps (`tenta_execution_artifact::STREAM_GGUF_*`).
const F32: u32 = tenta_execution_artifact::STREAM_GGUF_F32;
const BF16: u32 = tenta_execution_artifact::STREAM_GGUF_BF16;
const Q4_K: u32 = tenta_execution_artifact::STREAM_GGUF_Q4_K;
const Q8_0: u32 = tenta_execution_artifact::STREAM_GGUF_Q8_0;

/// **The cut's naming of tensors**: the card, the sources and the fill.
struct Namer<'a> {
    card: &'a Arc<Card>,
    sources: &'a [ResidentMetadataSource],
    fill: &'a mut WeightFill,
    /// **A group's rank's pieces** by tensor name (`stream::group`): a named tensor's destination is its piece's;
    /// `None` on one card.
    pieces: Option<&'a std::collections::HashMap<String, group::RankPiece>>,
}

impl Namer<'_> {
    /// The piece of `name` this engine holds; `None` where it holds the tensor whole.
    fn piece(&self, name: &str) -> Option<&group::RankPiece> {
        self.pieces.and_then(|pieces| pieces.get(name))
    }

    fn record(&self, name: &str, encodings: &[u32]) -> R<(u32, u32, u32)> {
        let record = source(self.sources, name)?;
        if !encodings.contains(&record.source_encoding) {
            return Err(EngineError(format!(
                "{name} is stored in encoding {}; the stream engine reads it in {encodings:?} only",
                record.source_encoding
            )));
        }
        dims(record)
    }

    fn encoding(&self, name: &str) -> R<u32> {
        Ok(source(self.sources, name)?.source_encoding)
    }

    /// A `Q8_0` matrix of `k` columns, its rows padded to whole tiles (a rank's piece of it where it holds one: its
    /// rows or columns, `k` and `n` the whole tensor's).
    fn q8(&mut self, name: &str, k: u32, n: u32) -> R<Q8> {
        let (kk, nn, outer) = self.record(name, &[Q8_0])?;
        if (kk, nn, outer) != (k, n, 1) || !k.is_multiple_of(256) {
            return Err(EngineError(format!(
                "{name} is {nn} rows of {kk} ({outer} planes), not {n} rows of {k}"
            )));
        }
        let (k, n) = self
            .piece(name)
            .map_or((k, n), |piece| (piece.columns(k), piece.rows(n)));
        if !k.is_multiple_of(256) {
            return Err(EngineError(format!(
                "{name}: a rank's piece of {k} columns is no whole 256-element step"
            )));
        }
        let padded = n.next_multiple_of(16);
        let (data, scale) = (
            padded as usize * k as usize,
            padded as usize * k as usize / 32 * 2,
        );
        let codes = held::packed_weight_of(self.card, data)?;
        let scales = held::packed_weight_of(self.card, scale)?;
        self.fill.name_split(
            name,
            (&codes, &scales),
            (data, scale),
            (WeightForm::Q8HalfTiles { k }, Pull::Q8),
        )?;
        Ok(Q8 {
            codes,
            scales,
            k,
            n: padded,
        })
    }

    /// A `BF16` matrix of `k` columns, tile-major, its rows padded with zero rows to whole tiles (the destination
    /// registered at its padded length, as `q8`'s is: the repack's last run lands the zero rows too).
    fn bf16(&mut self, name: &str, k: u32, n: u32) -> R<Bf16> {
        let (kk, nn, outer) = self.record(name, &[BF16])?;
        if (kk, nn, outer) != (k, n, 1) || !k.is_multiple_of(256) {
            return Err(EngineError(format!(
                "{name} is {nn} rows of {kk} ({outer} planes), not {n} rows of {k}"
            )));
        }
        let n = self.piece(name).map_or(n, |piece| piece.rows(n));
        let padded = n.next_multiple_of(16);
        let w = held::packed_weight_of(self.card, padded as usize * k as usize * 2)?;
        w.fill(0).map_err(fail)?;
        self.fill.name(
            name,
            &w,
            (0, padded as usize * k as usize * 2),
            (WeightForm::Bf16Tiles { k }, Pull::Bf16),
        )?;
        Ok(Bf16 { w, k, n: padded })
    }

    /// A residual product in the file's encoding (`Q8_0` or `BF16`).
    fn product(&mut self, name: &str, k: u32, n: u32) -> R<StreamMatrix> {
        match self.encoding(name)? {
            Q8_0 => self.q8(name, k, n).map(StreamMatrix::Q8),
            BF16 => self.bf16(name, k, n).map(StreamMatrix::Bf16),
            other => Err(EngineError(format!(
                "{name} is stored in encoding {other}; the gated residual reads Q8_0 or BF16"
            ))),
        }
    }

    /// **A QSA layer's declared cache scales, kept on the host** (`F32 [1]` each, the launch words of an E4M3 pool):
    /// `None` where the file names neither (the layer reads [`STREAM_CACHE_SCALES`]), the two names where it names both.
    ///
    /// # Errors
    /// One declared without the other, or a tensor of either name that is not one `f32`.
    fn cache_scales(&mut self, layer: usize) -> R<Option<[String; 2]>> {
        let names = [
            format!("blk.{layer}.attn_k.cache_scale"),
            format!("blk.{layer}.attn_v.cache_scale"),
        ];
        let named = names
            .clone()
            .map(|name| source(self.sources, &name).is_ok());
        match named {
            [false, false] => return Ok(None),
            [true, true] => {}
            _ => {
                return Err(EngineError(format!(
                    "blk.{layer} declares one of its two cache scales"
                )));
            }
        }
        for name in &names {
            let (k, n, outer) = self.record(name, &[F32])?;
            if u64::from(k) * u64::from(n) * u64::from(outer) != 1 {
                return Err(EngineError(format!("{name} is not F32 [1]")));
            }
            self.fill
                .name_host(name, 4, (WeightForm::Copy, Pull::F32s))?;
        }
        Ok(Some(names))
    }

    /// An `f32` vector of `values` values.
    fn vector(&mut self, name: &str, values: u64) -> R<DeviceBuffer> {
        let (k, n, outer) = self.record(name, &[F32])?;
        if u64::from(k) * u64::from(n) * u64::from(outer) != values {
            return Err(EngineError(format!(
                "{name} holds {} values, not {values}",
                u64::from(k) * u64::from(n) * u64::from(outer)
            )));
        }
        let values = self
            .piece(name)
            .map_or(values, |piece| piece.values(values));
        let bytes = values as usize * 4;
        let buffer = held::packed_weight_of(self.card, bytes)?;
        self.fill
            .name(name, &buffer, (0, bytes), (WeightForm::Copy, Pull::F32s))?;
        Ok(buffer)
    }

    /// A `BF16` record of `values` values as its bytes (the n-gram convolution's taps).
    fn bf16_bytes(&mut self, name: &str, values: u64) -> R<DeviceBuffer> {
        let (k, n, outer) = self.record(name, &[BF16])?;
        if u64::from(k) * u64::from(n) * u64::from(outer) != values {
            return Err(EngineError(format!(
                "{name} holds another count of values than {values}"
            )));
        }
        let bytes = values as usize * 2;
        let buffer = held::packed_weight_of(self.card, bytes)?;
        self.fill
            .name(name, &buffer, (0, bytes), (WeightForm::Copy, Pull::Bf16))?;
        Ok(buffer)
    }

    /// **The routed experts' `[gate | up]` stack**: every expert's gate rows then its up rows, `2 * width` rows of
    /// `hidden` an expert, repacked by `repack_q4k` (the merged record as it lies, or the two records each landing an
    /// expert's rows at its place in the stack).
    fn gate_up(&mut self, stacks: &StreamGateUp, shape: &StreamEngineShape) -> R<DeviceBuffer> {
        let (hidden, width, experts) = (shape.engine.hidden, shape.expert_width, shape.experts);
        let row = hidden as usize / 256 * 144;
        let chunk = width as usize * row;
        // a rank's whole experts (`stream::group`): the planes it holds
        let (held_experts, _) = shape.own_experts();
        let buffer = held::packed_weight_of(self.card, 2 * chunk * held_experts as usize)?;
        match stacks {
            StreamGateUp::Merged(merged) => {
                let dims = self.record(&merged.name, &[Q4_K])?;
                if dims != (hidden, 2 * width, experts) {
                    return Err(EngineError(format!("{} is {dims:?}", merged.name)));
                }
                self.fill.name(
                    &merged.name,
                    &buffer,
                    (0, 2 * chunk * held_experts as usize),
                    (WeightForm::Q4kTiles { k: hidden }, Pull::KQuantRows),
                )?;
            }
            StreamGateUp::Split { gate, up } => {
                for (tensor, offset) in [(gate, 0), (up, chunk)] {
                    let name = &tensor.name;
                    let dims = self.record(name, &[Q4_K])?;
                    if dims != (hidden, width, experts) {
                        return Err(EngineError(format!(
                            "{name} is {dims:?}, not {experts} experts of {width} rows of {hidden}"
                        )));
                    }
                    self.fill.name_strided(
                        name,
                        &buffer,
                        (offset, chunk, 2 * chunk, held_experts as usize),
                        (WeightForm::Q4kTiles { k: hidden }, Pull::KQuantRows),
                    )?;
                }
            }
        }
        Ok(buffer)
    }

    /// The routed experts' `down` stack: `hidden` rows of `width` an expert, repacked by `repack_q4k`.
    fn down(&mut self, name: &str, shape: &StreamEngineShape) -> R<DeviceBuffer> {
        let (hidden, width, experts) = (shape.engine.hidden, shape.expert_width, shape.experts);
        let dims = self.record(name, &[Q4_K])?;
        if dims != (width, hidden, experts) {
            return Err(EngineError(format!(
                "{name} is {dims:?}, not {experts} experts of {hidden} rows of {width}"
            )));
        }
        let (held_experts, _) = shape.own_experts();
        let bytes = hidden as usize * (width as usize / 256 * 144) * held_experts as usize;
        let buffer = held::packed_weight_of(self.card, bytes)?;
        self.fill.name(
            name,
            &buffer,
            (0, bytes),
            (WeightForm::Q4kTiles { k: width }, Pull::KQuantRows),
        )?;
        Ok(buffer)
    }
}

/// **NVIDIA's `Stream` engine** (see the module's doc).
pub struct NvidiaStreamEngine {
    pub(crate) _card: Arc<Card>,
    /// **The tokens no pick of the model's rows answers** (ABI 85): masked out of the head's rows right after the head
    /// (on the engine that runs the head: one card's, a span's last stage's, a group's rank zero's); `None` for a model
    /// that names none.
    pub(crate) suppressed: Option<crate::suppressed::SuppressedMask>,
    pub(crate) stream: Stream,
    pub(crate) target: Target,
    pub(crate) shape: StreamEngineShape,
    pub(crate) limits: EngineLimits,
    pub(crate) state_format: recurrence::StateFormat,
    pub(crate) kernels: Kernels,
    pub(crate) layers: Vec<StreamLayer>,
    /// The n-gram layer, on the engine that runs it (a span's stage may not).
    pub(crate) ngram: Option<Ngram>,
    /// The final mix and the head, on the engine that runs the last layer.
    pub(crate) final_mix: Option<Residual>,
    pub(crate) head: Option<Q8>,
    /// The word table's `Q8_0` rows, decoded on the host into the step's stream (empty past a span's first stage).
    pub(crate) embedding: Vec<u8>,
    pub(crate) buffers: Buffers,
    /// **The pass scratch's growable step-buffer tails** ([`held::StepTails`]): the step buffers that follow a pass's rows
    /// are reserved at [`STREAM_WIDE_ROWS`] and mapped at the floor; a chunk run's wide passes carry at most their mapped
    /// rows, mapped from `P` while the run stands.
    pub(crate) tails: held::StepTails,
    /// `[seat][max_blocks]` pool block ids.
    pub(crate) tables: Vec<u32>,
    /// **The side rows the host staged for the next step word** (ABI 78, group 50): each row's n-gram table rows, read
    /// by a pass in its own rows' order; a stage replaces the one before.
    pub(crate) side_rows: Mutex<Option<StepSideRows>>,
    /// Bytes of one table row in its encoding (`IQ4_NL`), what a staged side row must be.
    pub(crate) side_row_bytes: usize,
    /// **Where the host embeds a pass's rows**; `None` on a span's later stage.
    pub(crate) embedded: Option<embed::EmbeddedRows>,
    /// **Which page each seat holds** (the shared page table, `engine::pages`): pages taken as seats first need state,
    /// zeroed when taken again; records of `P` under the one budget.
    pub(crate) state_pages: Mutex<crate::engine::pages::RecurrentPagePool>,
    /// **The seats' pages** ([`Self::page`]): page `p` in one run from `p * page_record` on, every kernel's part of it at
    /// its place ([`StreamEngineShape::page_places`]).
    pub(crate) page_memory: DeviceBuffer,
    /// The bytes from one page to the next ([`StreamEngineShape::page_record_bytes`]).
    pub(crate) page_record: usize,
    /// **The reservation of the pages under the one budget** and the pages mapped in it (`pool::PageMaps`); empty outside
    /// it.
    pub(crate) page_maps: Mutex<pool::PageMaps>,
    /// **The pool's arenas of the one budget** (every QSA layer's keys, then its values: the pool device's arena order),
    /// each reserved in whole extents; empty outside it.
    pub(crate) pool_maps: Vec<crate::driver::GrowableBuffer>,
    /// **Every QSA layer's indexer lane under the one budget**, mapped whole at the build for every block of the pool and
    /// charged to the card's account with the pools (records of `P`, `pool::lane_arena`); empty outside it.
    pub(crate) lane_maps: Vec<crate::driver::GrowableBuffer>,
    /// **The host store's indexer lanes on the card** (`pool::LaneStore`, ADR-0069 amendment of 2026-12-13): `None`
    /// until a store is enabled under the one budget, and again once a disk tier opens below it.
    pub(crate) lane_store: Option<pool::LaneStore>,
    /// The pool blocks mapped in every arena from block zero (the one budget's frontier).
    pub(crate) pool_frontier: usize,
    /// The card's transfer jobs the pool device lends the shared spill roads (a spill into the host store is a job on it).
    pub(crate) transfer: crate::engine::transfer::TransferJobs,
    /// **The host key/value store** (plan role `kv-host-store`, the dense engine's member [`KvStreamSide`]): nothing until
    /// the seal grants one ([`Self::enable_store`]), then the block ids past the card's pool, every slot its QSA layers'
    /// keys, values and indexer lanes, in one chunk mapped into the card's address space and read in place.
    ///
    /// [`KvStreamSide`]: crate::engine::kv_stream::KvStreamSide
    pub(crate) kv: crate::engine::kv_stream::KvStreamSide,
    /// **The card's account the engine's maps are charged to**, once it joined the ledger (`pool::attach_ledger`).
    pub(crate) ledger: Option<Arc<tenta_cache::device_ledger::Account>>,
    /// **Verification** (group 22, `verify.rs`): the saved sets, the run arrays and the pending runs; `None` until the
    /// seal enables it.
    pub(crate) verify: Option<verify::VerifyState>,
    /// **The DFlash 2 drafter** (`dflash.rs`), a child of the program: its taps captured inside every pass, its appends
    /// behind it; `None` until one is attached.
    pub(crate) drafter: Option<Box<dflash::StreamDrafter>>,
    /// **The prompt pass a cut left at a layer's end** (ABI 80, `stream::cut`), given up by any other pass naming its
    /// seats and by every word that moves them.
    pub(crate) pass_cut: Mutex<Option<cut::ChunkCut>>,
    /// **A cut pass's stream and table kept between its segments**, allocated under the one budget only (`None`: no pass
    /// is cut).
    pub(crate) cut_kept: Option<cut::CutKept>,
    /// **The pinned memory a chained greedy round goes through** (group 41, ABI 79; `stream::chain`).
    pub(crate) chain: Mutex<chain::ChainMemory>,
    /// Whether a pass's row words go through the chain's staging in the stream's order (a chained round's) rather than
    /// synchronous copies.
    pub(crate) staged_puts: std::cell::Cell<bool>,
    /// Whether a chained round's token-dependent words land behind it (ABI 79): its pass writes none of them.
    pub(crate) behind_rows: std::cell::Cell<bool>,
    /// **The pass the staging windows' plan is for** (seat and first position, [`step::StagedFor`]): set where a pass
    /// plans its staged history, cleared by every other pass's write and by the windows' unmap, so a staged layer reads
    /// only the history its own pass planned.
    pub(crate) staged_for: Option<step::StagedFor>,
    /// **One layer's time on the last cut segment**: how many layers the next segment runs within its budget.
    pub(crate) cut_prices: tenta_schedule::layer_prices::LayerPrices,
    /// The segments the cut passes ran (tests and the served count).
    pub(crate) cut_segments: usize,
    /// The rows a seat of the last step carried, and how many seats.
    pub(crate) last_per_seat: usize,
    pub(crate) last_seats: usize,
    /// The decode grid cells `PassAttention` reads (0: the plan's).
    pub(crate) decode_grid: std::cell::Cell<u32>,
    pub(crate) launched_grid: std::cell::Cell<u32>,
    /// The sampled pick kernel over the logits.
    pub(crate) sampler: crate::sampled_picker::SampledPicker,
    /// **The recorded graphs of a decode pass's launches** by its rows (`graph.rs`), each at the reach it was recorded at.
    pub(crate) graph_set: crate::engine::graphs::DecodeGraphSet,
    /// The most rows of a decode pass that records a graph ([`graph::decode_graph_rows`]; zero with graphs off).
    pub(crate) graph_rows: u32,
    /// **The recorded graphs of verify passes** by their key ([`graph::verify_graph_key`]), each at the reach it was
    /// recorded at.
    pub(crate) verify_graphs: crate::engine::graphs::DecodeGraphSet,
    pub(crate) weights_held: u64,
    pub(crate) steps_held: u64,
    pub(crate) _class_accounts: Vec<tenta_cache::device_ledger::Account>,
    /// The reservations the packed weights and the small step buffers lie in: kept while the engine lives, and dropped
    /// after every buffer above that is a range of them (a write into a dropped one lands in unmapped memory: on a
    /// one-memory card the copy is the CPU's, and the process faults).
    pub(crate) _packed_weights: Option<crate::driver::GrowableBuffer>,
    pub(crate) _small_steps: Option<crate::driver::GrowableBuffer>,
    /// **A group's rank's exchange** (design A, `tp::stream_group`): each mixer's and each routed block's partial output
    /// is all-reduced with the other ranks' before the residual's write; `None` on one card.
    pub(crate) exchange: std::cell::RefCell<Option<Box<dyn crate::engine::Exchange>>>,
}

impl NvidiaStreamEngine {
    /// **The width its QSA attention accumulates in** (the plan's, else the architecture's rule): its decode and its
    /// prompt tiles are built for it at the load. The prompt attention is the half-probability tensor-core one at every
    /// length: there is no `f32`-probability road.
    pub(crate) const fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        Some(self.kernels.flash.plan.accumulate)
    }

    /// **Masks the model's suppressed tokens out of every row the head answers** (ABI 85), over the whole vocabulary.
    ///
    /// # Errors
    /// The mask kernel's load or its list's upload.
    pub(crate) fn set_suppressed(
        &mut self,
        ids: &[u32],
        vocabulary: u32,
    ) -> Result<(), crate::engine::EngineError> {
        self.suppressed =
            crate::suppressed::SuppressedMask::load(&self._card, ids, (0, vocabulary))?;
        Ok(())
    }

    /// **A block of a pool cut outside the one budget, its indexer lanes with it** (a span's stage, a group's rank):
    /// each QSA layer's key and value halves (the engine's own `pool_block_bytes`, which the one budget prices alone
    /// since it maps the lanes whole) and each QSA layer's indexer lane, which such a pool allocates a block of beside
    /// its key and value pools ([`pool_allocations`]). The one figure a span's and a group's pool block sum over their
    /// engines.
    pub(crate) fn pool_block_bytes_with_lanes(&self) -> Option<u64> {
        crate::plugin::StepEngine::pool_block_bytes(self).map(|bytes| {
            bytes + self.shape.stage_attention_layers() as u64 * self.shape.index_lane_bytes()
        })
    }
}

impl NvidiaStreamEngine {
    /// **The engine of a `qwen4-exp` model, cut before its weights are read**: its shape checked, every weight's
    /// destination named by its GGUF name, its step buffers, its pages and its pool allocated (under `one_budget`
    /// reserved, mapped as the shared manager backs the pool and as seats take pages), its kernels loaded.
    ///
    /// # Errors
    /// A shape, a tensor or a state format this engine does not run (by name), or a driver refusal.
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cut(
        card: &Arc<Card>,
        metadata: &ResidentMetadata,
        engine: &EngineShape,
        limits: EngineLimits,
        state_format: recurrence::StateFormat,
        (one_budget, kv_e4m3): (bool, bool),
        stage: Option<std::ops::Range<usize>>,
        rank_cut: Option<&group::RankCut>,
    ) -> R<EngineCut<Self>> {
        // a group's rank (design A) runs its own heads, experts and shared rows, outside the one budget
        let shape = match rank_cut {
            Some(_) if one_budget => {
                return Err(EngineError(
                    "a tensor group's rank runs outside the one budget".into(),
                ));
            }
            Some(_) if stage.is_some() => {
                return Err(EngineError(
                    "a tensor group's rank is no stage of a span".into(),
                ));
            }
            Some(cut) => StreamEngineShape::of(&cut.engine_shape(engine), &metadata.shape)?
                .in_group(cut.place, cut.share.shared_laid as u32),
            None => StreamEngineShape::of(engine, &metadata.shape)?,
        };
        // a span's stage (group 23) runs its range of the model's layers, under no one budget
        let shape = match stage {
            Some(layers) if one_budget => {
                return Err(EngineError(format!(
                    "a stage of layers {layers:?}: a span by layers runs outside the one budget"
                )));
            }
            Some(layers) => shape.stage(layers)?,
            None => shape,
        }
        .with_codes(kv_e4m3);
        if state_format == recurrence::StateFormat::Bf16 {
            return Err(EngineError(
                "the stream engine's prompt delta rule takes no BF16 state".into(),
            ));
        }

        if limits.seats == 0 || limits.max_rows == 0 || limits.max_blocks == 0 {
            return Err(EngineError(
                "a stream engine of no seat, row or block".into(),
            ));
        }
        let limits = EngineLimits {
            max_rows: limits.max_rows.min(STREAM_MAX_ROWS),
            ..limits
        };
        let Some(stream_block) = metadata.routed_stream.as_ref() else {
            return Err(EngineError(
                "a qwen4-exp model without its stream block".into(),
            ));
        };
        let StreamEncoding::Stored {
            form: StreamForm::LlamaCpp,
            table: table_tensor,
        } = &stream_block.encoding
        else {
            return Err(EngineError(
                "the stream engine runs a llama.cpp qwen4exp GGUF (profile version 3 in llama.cpp's form) only; an MLX \
                 release's checkpoint form is not read here"
                    .into(),
            ));
        };
        if table_tensor.encoding != RowEncoding::Iq4Nl {
            return Err(EngineError(format!(
                "the n-gram table is {}; the stream engine decodes IQ4_NL rows",
                table_tensor.encoding.name()
            )));
        }
        let t = crate::engine::target_of(card)?;
        let hash = NgramHash::from_buffers(
            stream_block.table.order as usize,
            stream_block.table.heads_per_order as usize,
            &stream_block.table.multipliers,
            &stream_block.table.sizes,
            &stream_block.table.offsets,
            table_tensor.rows,
            stream_block.table.eos,
        )
        .map_err(|error| EngineError(error.to_string()))?;
        if hash.heads() != shape.table_heads as usize {
            return Err(EngineError(format!(
                "the n-gram hash has {} heads and the shape {}",
                hash.heads(),
                shape.table_heads
            )));
        }
        // a step's side rows are the table's rows in their encoding, `table_heads` a row (ABI 78)
        let side_row_bytes = RowEncoding::Iq4Nl
            .row_bytes(shape.table_width as usize)
            .map_err(|error| EngineError(error.to_string()))?;
        let weights_held = held::Held::open(card, HeldKind::Weights);
        let steps_held = held::Held::open(card, HeldKind::Steps);
        let e = shape.engine;
        let (hidden, stream_width, rank, branches) =
            (e.hidden, shape.stream_width(), shape.rank, shape.branches);
        let mut fill = WeightFill::default();
        let mut namer = Namer {
            card,
            sources: &metadata.sources,
            fill: &mut fill,
            pieces: rank_cut.map(|cut| &cut.pieces),
        };
        // the seats' pages and the verify shadows past them
        let pages = limits.pages() + limits.verify_lanes + cut::cut_pages(one_budget);
        // the whole model's figures a tensor is named by (a rank's piece of it is the namer's)
        let channels = crate::engine::channels(engine);
        let inner = engine.value_heads * engine.width;
        let coefficients = crate::engine::coefficient_rows(&e);
        let qd = engine.q_heads * engine.head_dim;
        let kv = engine.kv_heads * engine.head_dim;
        let whole_shared = rank_cut.map_or(shape.shared_width, |cut| {
            cut.share.shared_rows.len() as u32 * cut.place.ranks
        });
        let pool = pool_allocations(&shape, &limits);
        // under the one budget the key and value pools are reserved in extents whole granules in each, the indexer lanes
        // mapped whole (`pool::lane_arena`), and the pages' arenas for every page with nothing mapped
        let granule = if one_budget {
            Some(card.growable_granule().map_err(fail)?)
        } else {
            None
        };
        let extent_blocks =
            granule.map(|granule| pool::stream_extent_blocks(&[pool[0].1], granule));
        let (mut kv_maps, mut lane_maps, mut page_maps) = (Vec::new(), Vec::new(), Vec::new());
        // a seat's page is one run of memory, every layer's part at its place in it
        let places = shape.page_places(state_format);
        let page_record = shape.page_record_bytes(state_format, granule.unwrap_or(1) as u64);
        let page_stride = u32::try_from(page_record)
            .map_err(|_| EngineError(format!("a seat's page of {page_record} bytes")))?;
        let page_record = page_stride as usize;
        let page_memory = pool::page_arena(card, (pages, page_record), one_budget, &mut page_maps)?;
        // a layer's part of page zero and of every page after it, `page_record` bytes apart
        let part_from = |at: usize| {
            page_memory
                .alias(at, page_memory.len().saturating_sub(at))
                .map_err(fail)
        };
        // the tensors every backend reads, by name, encodings and dimensions (`tenta_execution_artifact::StreamTensors`)
        let tensors =
            StreamTensors::of_sources(&metadata.shape, StreamForm::LlamaCpp, &metadata.sources)
                .and_then(|tensors| tensors.admit(&metadata.sources).map(|()| tensors))
                .map_err(|refusal| EngineError(refusal.to_string()))?;
        let mut layers = Vec::with_capacity(shape.stage_layers().len());
        let mut declared_scales: Vec<(usize, [String; 2])> = Vec::new();
        for (l, named) in tensors
            .layers
            .iter()
            .enumerate()
            .filter(|(l, _)| shape.stage_layers().contains(l))
        {
            let residual = |namer: &mut Namer<'_>, r: &StreamResidualTensors| -> R<Residual> {
                Ok(Residual {
                    norm: namer.vector(&r.norm.name, r.norm.values())?,
                    down_inject: namer.product(
                        &merged(&r.down_inject)?.name,
                        stream_width,
                        rank + branches,
                    )?,
                    up: namer.product(&r.up.name, rank, stream_width)?,
                })
            };
            let attn = residual(&mut namer, &named.attn)?;
            // a pool of codes reads the layer's declared scales, read back once the fill has landed them
            if shape.kv_e4m3
                && shape.is_attention(l)
                && let Some(names) = namer.cache_scales(l)?
            {
                declared_scales.push((layers.len(), names));
            }
            let mixer = match &named.mixer {
                StreamMixerTensors::Qsa(t) if shape.is_attention(l) => {
                    let StreamPair::Split {
                        first: index_q,
                        second: index_k,
                    } = &t.index_qk
                    else {
                        return Err(EngineError(format!(
                            "layer {l}'s indexer joins its query and key in one record; the stream engine reads \
                             llama.cpp's indexer.q_proj and indexer.k_proj"
                        )));
                    };
                    StreamMixer::Qsa(Box::new(Qsa {
                        q: namer.q8(&t.q.name, hidden, 2 * qd)?,
                        k: namer.q8(&t.k.name, hidden, kv)?,
                        v: namer.q8(&t.v.name, hidden, kv)?,
                        q_norm: namer.vector(&t.q_norm.name, u64::from(e.head_dim))?,
                        k_norm: namer.vector(&t.k_norm.name, u64::from(e.head_dim))?,
                        out: namer.q8(&t.out.name, qd, hidden)?,
                        k_pool: pool::pool_arena(card, pool[0], extent_blocks, &mut kv_maps)?,
                        v_pool: pool::pool_arena(card, pool[1], extent_blocks, &mut kv_maps)?,
                        index_q: namer.bf16(
                            &index_q.name,
                            hidden,
                            shape.index_heads * shape.index_width,
                        )?,
                        index_k: namer.bf16(&index_k.name, hidden, shape.index_width)?,
                        index_q_norm: namer
                            .vector(&t.index_q_norm.name, u64::from(shape.index_width))?,
                        index_k_norm: namer
                            .vector(&t.index_k_norm.name, u64::from(shape.index_width))?,
                        index_keys: pool::lane_arena(
                            card,
                            pool[2 * shape.stage_attention_layers()],
                            granule,
                            &mut lane_maps,
                        )?,
                        index_ring: part_from(places.mixers[layers.len()][0])?,
                        cache_scales: STREAM_CACHE_SCALES,
                    }))
                }
                StreamMixerTensors::Gdn(t) if !shape.is_attention(l) => {
                    StreamMixer::Gdn(Box::new(Gdn {
                        qkv_gate: namer.q8(&merged(&t.qkv_gate)?.name, hidden, channels + inner)?,
                        beta_alpha: namer.bf16(
                            &merged(&t.beta_alpha)?.name,
                            hidden,
                            2 * engine.value_heads,
                        )?,
                        conv: namer.vector(&t.conv.name, u64::from(e.taps * channels))?,
                        a: namer.vector(&t.a.name, u64::from(engine.value_heads))?,
                        dt_bias: namer.vector(&t.dt_bias.name, u64::from(engine.value_heads))?,
                        norm: namer.vector(&t.norm.name, u64::from(e.width))?,
                        out: namer.q8(&t.out.name, inner, hidden)?,
                        window: part_from(places.mixers[layers.len()][1])?,
                        state: part_from(places.mixers[layers.len()][0])?,
                    }))
                }
                _ => {
                    return Err(EngineError(format!(
                        "layer {l}'s mixer is not the engine shape's"
                    )));
                }
            };
            let ffn = residual(&mut namer, &named.ffn)?;
            let r = &named.routed;
            let routed = Routed {
                router: namer.vector(&r.router.name, r.router.values())?,
                shared_gate: namer.vector(&r.shared_gate.name, r.shared_gate.values())?,
                gate_up: namer.gate_up(&r.gate_up, &shape)?,
                down: namer.down(&r.down.name, &shape)?,
                shared: [
                    namer.q8(&r.shared[0].name, hidden, whole_shared)?,
                    namer.q8(&r.shared[1].name, hidden, whole_shared)?,
                    namer.q8(&r.shared[2].name, whole_shared, hidden)?,
                ],
            };
            layers.push(StreamLayer {
                attn,
                mixer,
                ffn,
                routed,
            });
        }
        // the gated coefficient rows are the value heads, one tile here (the products' rows are read in two halves)
        if coefficients != e.value_heads {
            return Err(EngineError(
                "the stream engine reads beta and alpha as two whole tiles of value heads".into(),
            ));
        }
        let g = &tensors.ngram;
        let table_values = shape.table_values();
        let ngram = if !shape.holds_table() {
            None
        } else {
            Some(Ngram {
                key: namer.q8(&g.key.name, table_values, stream_width)?,
                value: namer.q8(&g.value.name, table_values, hidden)?,
                conv: namer.bf16_bytes(
                    &g.conv.name,
                    u64::from(shape.table_conv_kernel) * u64::from(stream_width),
                )?,
                norm_key: namer.vector(&g.norm_key.name, u64::from(stream_width))?,
                norm_query: namer.vector(&g.norm_query.name, u64::from(stream_width))?,
                norm_conv: namer.vector(&g.norm_conv.name, u64::from(stream_width))?,
                history: part_from(places.history)?,
            })
        };
        let m = &tensors.final_mix;
        let (final_mix, head) = if shape.holds_head() {
            (
                Some(Residual {
                    norm: namer.vector(&m.norm.name, u64::from(stream_width))?,
                    down_inject: namer.product(
                        &merged(&m.down_inject)?.name,
                        stream_width,
                        rank,
                    )?,
                    up: namer.product(&m.up.name, rank, stream_width)?,
                }),
                Some(namer.q8(&tensors.head.name, hidden, e.vocabulary)?),
            )
        } else {
            (None, None)
        };
        // the word table stays on the host: its `Q8_0` rows, decoded a row a step (by the first stage alone)
        if shape.first_stage() {
            let (k, vocabulary, _) = namer.record("token_embd.weight", &[Q8_0])?;
            if k != hidden || vocabulary != e.vocabulary {
                return Err(EngineError(format!(
                    "token_embd.weight is {vocabulary} rows of {k}, not {} of {hidden}",
                    e.vocabulary
                )));
            }
            let embedding_row = hidden as usize / 32 * Q8_BLOCK_BYTES;
            namer.fill.name_host(
                "token_embd.weight",
                embedding_row * vocabulary as usize,
                (
                    WeightForm::Plain {
                        step: 272,
                        k: hidden,
                    },
                    Pull::Record,
                ),
            )?;
        }
        let kernels = Self::kernels(
            card,
            t,
            &shape,
            &limits,
            state_format,
            recurrence::PageStride::Bytes(page_stride),
        )?;
        let (floor, wide) = wide_rows(&limits);
        let mut tails = held::StepTails::under(held::TailRule::WideGranules, floor, wide);
        let buffers = Self::buffers(card, &shape, &limits, &mut tails)?;
        let (weights_held, packed_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .map_err(fail)?;
        let sampler = crate::sampled_picker::SampledPicker::new(
            card,
            t,
            limits.logit_rows().min(STREAM_MAX_ROWS),
        )?;
        // one card's engine under the one budget moves images (groups 30, 43 and 44); a stage and a rank move none
        let transfer = crate::engine::transfer::TransferJobs::new(card, one_budget)
            .map_err(|refusal| EngineError(format!("the card's transfer side: {refusal:?}")))?;
        let embedded = embed::EmbeddedRows::new(card, &shape, &limits)?;
        let cut_kept = cut::CutKept::new(card, &shape, &limits, one_budget)?;
        // a chained round's pinned memory; its turn only where a stream of the card waits on a host word (the open probe)
        let chain_memory = chain::ChainMemory::new(
            card,
            &chain::chain_pinned_pieces(&shape, &limits, side_row_bytes),
            card.stream_wait_gate().is_ok(),
        )?;
        let card = Arc::clone(card);
        Ok(EngineCut::new(fill, move |fill: &mut WeightFill| {
            let mut layers = layers;
            for (at, names) in &declared_scales {
                let mut read = |name: &str| -> R<f32> {
                    let bytes = fill
                        .take_host(name)
                        .ok_or_else(|| EngineError(format!("{name} was not placed")))?;
                    let value = <[u8; 4]>::try_from(bytes.as_slice())
                        .map(f32::from_le_bytes)
                        .map_err(|_| EngineError(format!("{name} is not one f32")))?;
                    if !(value.is_normal() && value > 0.0) {
                        return Err(EngineError(format!(
                            "{name} is {value}, not a positive normal scale"
                        )));
                    }
                    Ok(value)
                };
                let scales = (read(&names[0])?, read(&names[1])?);
                if let Some(StreamMixer::Qsa(qsa)) =
                    layers.get_mut(*at).map(|layer| &mut layer.mixer)
                {
                    qsa.cache_scales = scales;
                }
            }
            let embedding = if shape.first_stage() {
                fill.take_host("token_embd.weight")
                    .ok_or("the word table was not placed")?
            } else {
                Vec::new()
            };
            Ok(Self {
                _card: card,
                suppressed: None,
                stream,
                target: t,
                shape,
                limits,
                state_format,
                kernels,
                layers,
                ngram,
                final_mix,
                head,
                embedding,
                buffers,
                tails,
                tables: vec![0; limits.seats * limits.max_blocks],
                side_rows: Mutex::new(None),
                embedded,
                side_row_bytes,
                state_pages: Mutex::new(crate::engine::pages::RecurrentPagePool::with_shadows(
                    limits.seats,
                    limits.pages(),
                    limits.verify_lanes + cut::cut_pages(one_budget),
                    limits.verify_lanes > 0,
                    page_record as u64,
                )),
                page_memory,
                page_record,
                page_maps: Mutex::new(pool::PageMaps {
                    arenas: page_maps,
                    mapped_pages: 0,
                }),
                pool_maps: kv_maps,
                lane_maps,
                lane_store: None,
                pool_frontier: 0,
                transfer,
                kv: crate::engine::kv_stream::KvStreamSide::default(),
                ledger: None,
                verify: None,
                drafter: None,
                pass_cut: Mutex::new(None),
                cut_kept,
                chain: Mutex::new(chain_memory),
                staged_puts: std::cell::Cell::new(false),
                behind_rows: std::cell::Cell::new(false),
                staged_for: None,
                cut_prices: tenta_schedule::layer_prices::LayerPrices::new(),
                cut_segments: 0,
                last_per_seat: 0,
                last_seats: 0,
                decode_grid: std::cell::Cell::new(0),
                launched_grid: std::cell::Cell::new(0),
                sampler,
                // a group's rank records its decode pass with its exchange in it, as one card does (`stream::graph`)
                graph_set: graph::decode_graph_set(graph::decode_graph_rows(&limits)),
                graph_rows: graph::decode_graph_rows(&limits),
                verify_graphs: graph::verify_graph_set(),
                exchange: std::cell::RefCell::new(None),
                weights_held,
                steps_held,
                _class_accounts: class_accounts,
                _packed_weights: packed_weights,
                _small_steps: small_steps,
            })
        }))
    }

    /// The kernels of the pass on target `t`.
    #[allow(clippy::too_many_lines)]
    fn kernels(
        card: &Arc<Card>,
        t: Target,
        shape: &StreamEngineShape,
        limits: &EngineLimits,
        state_format: recurrence::StateFormat,
        pages: recurrence::PageStride,
    ) -> R<Kernels> {
        let mut keep = Vec::new();
        let e = &shape.engine;
        let gate = recurrence::OutputGate::Sigmoid;
        let parts = delta_group::delta_group_column_parts(t, state_format, e.value_heads);
        let output = if parts == 1 {
            delta_group::DeltaGroupOutput::Final
        } else {
            delta_group::DeltaGroupOutput::Raw
        };
        // the main engine's ring: four stages on the GB10, the shared default elsewhere
        let q8_tiled_stages = if t == Target::Sm121a {
            4
        } else {
            crate::emitter::kernels::mxfp4_gemm::TILED_STAGES
        };
        let plan = crate::engine::flash_decode_plan(t, e.head_dim, e.q_heads, e.kv_heads, limits)
            .ok_or_else(|| {
            crate::engine::unserved_attention(e.head_dim, e.q_heads, e.kv_heads)
        })?;
        let mut gate_up = Vec::new();
        let mut down = Vec::new();
        for (row_tiles, groups) in ROUTED_TILINGS {
            gate_up.push(load_kernel(
                card,
                e_(stream_routed::stream_gate_up(t, row_tiles, groups))?,
                &mut keep,
            )?);
            down.push(load_kernel(
                card,
                e_(stream_routed::stream_down(t, row_tiles, groups))?,
                &mut keep,
            )?);
        }
        Ok(Kernels {
            q8_quant: load_kernel(card, e_(q8_gemm::q8_quantize_f32(t))?, &mut keep)?,
            q8_decode: load_kernel(
                card,
                e_(q8_gemm::q8_gemm_s8_decode_f16_scales(t))?,
                &mut keep,
            )?,
            q8_sliced: SLICED_GROUPS
                .iter()
                .map(|groups| {
                    load_kernel(
                        card,
                        e_(q8_gemm::q8_gemm_s8_sliced_f16_scales(t, *groups))?,
                        &mut keep,
                    )
                })
                .collect::<R<_>>()?,
            q8_tiled: [
                load_kernel(
                    card,
                    e_(q8_gemm::q8_gemm_s8_tiled_sliced_f16_scales(
                        t,
                        q8_tiled_stages,
                    ))?,
                    &mut keep,
                )?,
                load_kernel(
                    card,
                    e_(q8_gemm::q8_gemm_s8_tiled_sliced_f16_scales_r64(
                        t,
                        q8_tiled_stages,
                    ))?,
                    &mut keep,
                )?,
            ],
            q8_tiled_stages,
            bf16_sliced: load_kernel(card, e_(bf16_gemm::bf16_gemm_sliced(t))?, &mut keep)?,
            bf16_tiled: bf16_gemm::TiledBlock::ALL
                .iter()
                .map(|block| {
                    load_kernel(card, e_(bf16_gemm::bf16_gemm_tiled(t, *block))?, &mut keep)
                })
                .collect::<R<Vec<_>>>()?,
            sum_slices: load_kernel(card, e_(k_slices::sum_slices(t))?, &mut keep)?,
            sum_sets: load_kernel(card, e_(k_slices::sum_slice_sets(t))?, &mut keep)?,
            round_bf16: load_kernel(card, e_(bf16_gemm::round_rows_bf16(t))?, &mut keep)?,
            norm: [
                load_kernel(
                    card,
                    e_(stream_residual::stream_norm_f32(t, false))?,
                    &mut keep,
                )?,
                load_kernel(
                    card,
                    e_(stream_residual::stream_norm_f32(t, true))?,
                    &mut keep,
                )?,
            ],
            mix_scalars: [
                load_kernel(
                    card,
                    e_(stream_residual::stream_mix_scalars_f32(t, false))?,
                    &mut keep,
                )?,
                load_kernel(
                    card,
                    e_(stream_residual::stream_mix_scalars_f32(t, true))?,
                    &mut keep,
                )?,
            ],
            mix_read: load_kernel(
                card,
                e_(stream_residual::stream_mix_read_f32(t, true))?,
                &mut keep,
            )?,
            write: load_kernel(card, e_(stream_residual::stream_write_f32(t))?, &mut keep)?,
            write_norm: if fused_write(e.hidden) {
                Some([
                    load_kernel(
                        card,
                        e_(stream_residual::stream_write_norm_f32(t, false, e.hidden))?,
                        &mut keep,
                    )?,
                    load_kernel(
                        card,
                        e_(stream_residual::stream_write_norm_f32(t, true, e.hidden))?,
                        &mut keep,
                    )?,
                ])
            } else {
                None
            },
            ngram_decode: load_kernel(
                card,
                e_(stream_ngram::ngram_iq4nl_decode_f32(t, true))?,
                &mut keep,
            )?,
            ngram_gate: load_kernel(card, e_(stream_ngram::ngram_gate_f32(t))?, &mut keep)?,
            ngram_conv: load_kernel(
                card,
                e_(stream_ngram::ngram_conv_f32(
                    t,
                    shape.table_conv_kernel,
                    shape.table_conv_dilation,
                    pages,
                ))?,
                &mut keep,
            )?,
            conv: load_kernel(card, e_(recurrence::conv_silu_f32(t, pages))?, &mut keep)?,
            conv_runs: load_kernel(
                card,
                e_(recurrence_runs::conv_silu_runs_f32(t, pages))?,
                &mut keep,
            )?,
            delta_runs: load_kernel(
                card,
                e_(recurrence_runs::delta_rule_runs_f32_in(
                    t,
                    e.width,
                    state_format,
                    gate,
                    pages,
                ))?,
                &mut keep,
            )?,
            conv_chunk: load_kernel(
                card,
                e_(recurrence::conv_silu_chunk_f32(t, pages))?,
                &mut keep,
            )?,
            conv_commit: load_kernel(
                card,
                e_(recurrence::conv_window_commit_f32(t, pages))?,
                &mut keep,
            )?,
            delta: load_kernel(
                card,
                e_(recurrence::delta_rule_f32_in(
                    t,
                    e.width,
                    state_format,
                    gate,
                    pages,
                ))?,
                &mut keep,
            )?,
            delta_group: DeltaGroup {
                kernel: load_kernel(
                    card,
                    e_(delta_group::delta_group_f32(
                        t,
                        e.width,
                        state_format,
                        output,
                        gate,
                        pages,
                    ))?,
                    &mut keep,
                )?,
                format: state_format,
                parts,
                output,
                finish: if parts == 1 {
                    None
                } else {
                    Some(load_kernel(
                        card,
                        e_(recurrence::delta_finish_f32(t, e.width, gate))?,
                        &mut keep,
                    )?)
                },
                // the split launch reads records the engine does not hold: the one kernel, the same bits
                split: None::<DeltaSplit>,
                // the Stream engine's convolution keeps its own road
                conv: None,
            },
            prep: load_kernel(
                card,
                e_(if shape.kv_e4m3 {
                    attention_prep::attention_prep_e4m3(t)
                } else {
                    attention_prep::attention_prep_f16(t)
                })?,
                &mut keep,
            )?,
            // the QSA attention reads each row's selection (the indexer's mask), at every length: the same kernels for a row
            // alone and in any batch, decided at the load
            flash: crate::engine::pass_attention::selected_flash_decode(
                card,
                (e.head_dim, shape.kv_e4m3),
                plan,
                &mut keep,
            )?,
            index_prep: load_kernel(card, e_(stream_qsa::qsa_index_prep(t, pages))?, &mut keep)?,
            index_ring: load_kernel(card, e_(stream_qsa::qsa_index_ring(t, pages))?, &mut keep)?,
            index_scores: load_kernel(card, e_(stream_qsa::qsa_index_scores(t))?, &mut keep)?,
            index_scores_row: load_kernel(
                card,
                e_(stream_qsa::qsa_index_scores_row(t))?,
                &mut keep,
            )?,
            index_select: load_kernel(card, e_(stream_qsa::qsa_index_select(t))?, &mut keep)?,
            route_logits: [false, true]
                .into_iter()
                .map(|wide| {
                    load_kernel(
                        card,
                        e_(stream_routed::stream_route_logits(t, shape.experts, wide))?,
                        &mut keep,
                    )
                })
                .collect::<Result<_, _>>()?,
            route_logits_rows: load_kernel(
                card,
                e_(stream_routed::stream_route_logits_rows(t, shape.experts))?,
                &mut keep,
            )?,
            route_rule: load_kernel(
                card,
                e_(stream_routed::stream_route_rule(t, shape.experts))?,
                &mut keep,
            )?,
            group: load_kernel(card, e_(stream_routed::stream_group(t))?, &mut keep)?,
            gate_up,
            down,
            combine: load_kernel(card, e_(stream_routed::stream_combine(t))?, &mut keep)?,
            kq_quant: load_kernel(
                card,
                e_(kquant_gemm::kquant_quantize_activations(t))?,
                &mut keep,
            )?,
            kq_silu_quant: load_kernel(
                card,
                e_(kquant_gemm::kquant_silu_quantize_activations(t))?,
                &mut keep,
            )?,
            shared_act: load_kernel(card, e_(stream_routed::stream_shared_act_q8(t))?, &mut keep)?,
            gather_last: load_kernel(card, e_(elementwise::gather_last_rows_f32(t))?, &mut keep)?,
            greedy: load_kernel(card, e_(greedy_pick::greedy_pick_f32(t))?, &mut keep)?,
            _modules: keep,
        })
    }

    /// The step buffers of [`step_sizes`], zeroed, the rotary table written: each that follows a pass's rows reserved at
    /// the wide pass's bytes and mapped at the floor's ([`held::StepTails::zeros`]), every other whole.
    fn buffers(
        card: &Arc<Card>,
        shape: &StreamEngineShape,
        limits: &EngineLimits,
        tails: &mut held::StepTails,
    ) -> R<Buffers> {
        let floor = step_sizes(shape, limits, tails.floor_rows());
        let wide = step_sizes(shape, limits, wide_rows(limits).1);
        let mut made = std::collections::HashMap::with_capacity(floor.len());
        for ((name, low), (_, high)) in floor.iter().zip(&wide) {
            made.insert(*name, tails.zeros(card, *low, *high)?);
        }
        for (guest, host) in SHARED_STEP_BUFFERS {
            let host = made
                .get(host)
                .ok_or_else(|| EngineError(format!("no step buffer {host}")))?;
            let view = host.alias(0, host.len()).map_err(fail)?;
            made.insert(guest, view);
        }
        let mut take = |name: &str| {
            made.remove(name)
                .ok_or_else(|| EngineError(format!("no step buffer {name}")))
        };
        let e = &shape.engine;
        let positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        let (cos, sin) = rotary::rotary_table(e.rope_base, e.rotary_dim, positions);
        let slice_parts = take("slice_parts")?;
        let region = slice_region_bytes() as usize;
        let slice_regions = (0..SLICE_REGIONS)
            .map(|at| slice_parts.alias(at * region, region).map_err(fail))
            .collect::<R<Vec<_>>>()?;
        let buffers = Buffers {
            ids: take("ids")?,
            pos: take("pos")?,
            lens: take("lens")?,
            pages: take("pages")?,
            starts: take("starts")?,
            counts: take("counts")?,
            table: take("table")?,
            table_rows: take("table_rows")?,
            stream: take("stream")?,
            n: take("n")?,
            n_codes: take("n_codes")?,
            n_scale: take("n_scale")?,
            di: take("di")?,
            low: take("low")?,
            low_codes: take("low_codes")?,
            low_scale: take("low_scale")?,
            scalars: take("scalars")?,
            up: take("up")?,
            x: take("x")?,
            x_codes: take("x_codes")?,
            x_scale: take("x_scale")?,
            y: take("y")?,
            mixed: take("mixed")?,
            z: take("z")?,
            beta: take("beta")?,
            alpha: take("alpha")?,
            conv_out: take("conv_out")?,
            attended: take("attended")?,
            a_codes: take("a_codes")?,
            a_scale: take("a_scale")?,
            qfull: take("qfull")?,
            kproj: take("kproj")?,
            vproj: take("vproj")?,
            qrow: take("qrow")?,
            qgate: take("qgate")?,
            attn_out: take("attn_out")?,
            attn_gated: take("attn_gated")?,
            flash_work: take("flash_work")?,
            rotary: HostRotaryTable::new(card, &cos, &sin)?,
            route_logits: take("route_logits")?,
            x_bf16: take("x_bf16")?,
            _slice_parts: slice_parts,
            slice_regions,
            route_ids: take("route_ids")?,
            route_weights: take("route_weights")?,
            gate_logits: take("gate_logits")?,
            order: take("order")?,
            slot_of: take("slot_of")?,
            offsets: take("offsets")?,
            work: take("work")?,
            kq_codes: take("kq_codes")?,
            kq_scale: take("kq_scale")?,
            kq_sum: take("kq_sum")?,
            gate: take("gate")?,
            gate_up_unused: take("gate_up_unused")?,
            up_slots: take("up_slots")?,
            down_codes: take("down_codes")?,
            down_scale: take("down_scale")?,
            down_sum: take("down_sum")?,
            expert_out: take("expert_out")?,
            shared_gate_out: take("shared_gate_out")?,
            shared_up_out: take("shared_up_out")?,
            shared_out: take("shared_out")?,
            e: take("e")?,
            e_codes: take("e_codes")?,
            e_scale: take("e_scale")?,
            keys: take("keys")?,
            value: take("value")?,
            gated: take("gated")?,
            normed: take("normed")?,
            x_last: take("x_last")?,
            last_codes: take("last_codes")?,
            last_scale: take("last_scale")?,
            logits: take("logits")?,
            picked: take("picked")?,
            index_q: take("index_q")?,
            index_k: take("index_k")?,
            index_q_rotated: take("index_q_rotated")?,
            index_scores: take("index_scores")?,
            select: take("select")?,
        };
        Ok(buffers)
    }

    /// **The bytes the pass scratch takes past the floor for each of the wide words** ([`WIDE_WORDS`]), with the floor's
    /// rows; `None` where no step buffer grows.
    #[must_use]
    pub(crate) fn pass_scratch_words(&self) -> Option<tenta_pool_runtime::PassScratchWords> {
        if self.tails.is_empty() {
            return None;
        }
        Some(tenta_pool_runtime::PassScratchWords::new(
            self.tails.floor_rows(),
            WIDE_WORDS.map(|word| (word, self.tails.bytes_at(word))),
        ))
    }

    /// **The rows a wide pass may carry now**: the pass scratch's mapped rows (the floor's with none mapped), at most
    /// [`Self::widest_word_rows`].
    #[must_use]
    pub(crate) fn wide_pass_rows(&self) -> usize {
        self.tails.mapped_rows().min(self.widest_word_rows())
    }

    /// **The rows the widest pass carries once its scratch is mapped**: what the shape's group kernel orders
    /// ([`widest_pass_rows`]), the floor's at least. The blocks one step can write are its blocks and one more (a host
    /// store's spill rule keeps them on the card, `span::stream_past_the_pool`).
    #[must_use]
    pub(crate) fn widest_word_rows(&self) -> usize {
        widest_pass_rows(&self.shape).max(self.tails.floor_rows())
    }

    /// The bytes the weights and the step buffers hold on the card, as the build counted them.
    #[must_use]
    pub(crate) const fn held_on_card_bytes(&self) -> (u64, u64) {
        (self.weights_held, self.steps_held)
    }

    /// **The side rows the host stages for the next step word** (ABI 78): `table_heads` rows of the table's encoding a
    /// step row, whatever else they name admitted here and nothing kept on a refusal.
    ///
    /// # Errors
    /// Rows of another count or size than the table's.
    pub(crate) fn stage_side_rows(&self, rows: StepSideRows) -> R<()> {
        if rows.heads() != self.shape.table_heads
            || rows.row_bytes() as usize != self.side_row_bytes
        {
            return Err(EngineError(format!(
                "side rows of {} heads of {} bytes; the n-gram table's are {} of {}",
                rows.heads(),
                rows.row_bytes(),
                self.shape.table_heads,
                self.side_row_bytes
            )));
        }
        *self
            .side_rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rows);
        Ok(())
    }

    /// **Zeroes seat `slot`'s page** (its states, windows and n-gram convolution history); a seat with no page has
    /// nothing on the card.
    ///
    /// # Errors
    /// A seat outside the engine's, or a driver refusal.
    pub(crate) fn reset(&self, slot: usize) -> R<()> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        if let Some(page) = self.page_held(slot) {
            self.zero_page(page as usize)?;
        }
        Ok(())
    }

    /// **Zeroes page `page`**, every part of it, and waits for it.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn zero_page(&self, page: usize) -> R<()> {
        self.page(page)?.fill_async(0, &self.stream).map_err(fail)?;
        self.stream.synchronize().map_err(fail)
    }

    /// **Gives seat `slot`'s page back** to the page table: zeroed when it is next taken.
    ///
    /// # Errors
    /// A seat outside the engine's.
    pub(crate) fn release(&self, slot: usize) -> R<()> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        self.give_page_back(slot);
        Ok(())
    }

    /// **Page `page`**, its parts in the snapshot's order ([`StreamEngineShape::page_places`]): every GDN layer's state then
    /// its window, in layer order, the n-gram history, then every QSA layer's ring of raw indexer keys.
    ///
    /// # Errors
    /// A page past the engine's.
    pub(crate) fn page(&self, page: usize) -> R<crate::driver::DeviceView<'_>> {
        self.page_memory
            .view(page * self.page_record, self.snapshot_bytes() as usize)
            .map_err(fail)
    }

    /// Bytes of a snapshot page: the card's page (the seat's n-gram token history is the host's, ABI 78).
    pub(crate) fn snapshot_bytes(&self) -> u64 {
        self.shape.page_bytes(self.state_format)
    }

    /// **Seat `slot`'s word-table row decoded** (`Q8_0`: each block's `f16` scale times its codes, ggml's
    /// `dequantize_row_q8_0`) into `out`.
    ///
    /// # Errors
    /// A token past the table.
    pub(crate) fn embedding_row(&self, token: u32, out: &mut [f32]) -> R<()> {
        let hidden = self.shape.engine.hidden as usize;
        let row = hidden / 32 * Q8_BLOCK_BYTES;
        let bytes = self
            .embedding
            .get(token as usize * row..(token as usize + 1) * row)
            .ok_or_else(|| EngineError(format!("token {token} is past the word table")))?;
        for (block, values) in bytes
            .as_chunks::<Q8_BLOCK_BYTES>()
            .0
            .iter()
            .zip(out.chunks_mut(32))
        {
            let scale = crate::emitter::kernels::attention::f16_bits_to_f32(u16::from_le_bytes([
                block[0], block[1],
            ]));
            for (value, code) in values.iter_mut().zip(&block[2..]) {
                *value = scale * f32::from(*code as i8);
            }
        }
        Ok(())
    }
}

/// The emitter's result as the engine's.
fn e_<T>(result: Result<T, crate::emitter::EmitError>) -> R<T> {
    e(result)
}

/// **The bytes the stream engine's weights take on its card** (`NvidiaStreamEngine::cut`), priced from the manifest's tensors
/// as the cut allocates them, packed ([`held::packed_bytes`]): a `Q8_0` matrix its codes and `f16` scales of its rows padded to
/// whole tiles, a `BF16` matrix its rows padded to whole tiles, a `Q4_K` expert stack its blocks, an `f32` vector its
/// values; the word table stays on the host, and the drafter's records are not read. `None` for a
/// record of another encoding.
#[must_use]
pub(crate) fn weight_sizes(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> Option<Vec<u64>> {
    let mut sizes = Vec::with_capacity(tensors.len() * 2);
    for tensor in tensors {
        if !read_by_the_cut(&tensor.name) {
            continue;
        }
        let d = &tensor.dimensions;
        let k = *d.first()?;
        let n = d.get(1).copied().unwrap_or(1);
        let outer = d.get(2).copied().unwrap_or(1);
        match tensor.encoding {
            F32 => sizes.push(k * n * outer * 4),
            BF16 if tensor.name.ends_with("ple_conv1d.weight") => sizes.push(k * n * 2),
            BF16 => sizes.push(n.next_multiple_of(16) * k * 2),
            Q8_0 => {
                let padded = n.next_multiple_of(16);
                sizes.push(padded * k);
                sizes.push(padded * k / 32 * 2);
            }
            // the gate and up stacks share one buffer of both, priced at the gate's record
            Q4_K if tensor.name.ends_with("ffn_up_exps.weight") => {}
            Q4_K if tensor.name.ends_with("ffn_gate_exps.weight") => {
                sizes.push(2 * n * outer * (k / 256 * 144));
            }
            Q4_K => sizes.push(n * outer * (k / 256 * 144)),
            _ => return None,
        }
    }
    Some(sizes)
}

/// Whether the cut names tensor `name` on the card: every record but the word table (host) and the drafter's (F4).
fn read_by_the_cut(name: &str) -> bool {
    name != "token_embd.weight"
        && !name.ends_with(".cache_scale")
        && !name.contains(".nextn.")
        && !name.starts_with("per_layer_token_embd")
}
