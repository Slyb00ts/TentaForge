// =============================================================================
// File: residency.rs
// Description: Sharded residency (ADR-0049 decision 6, slice S24-4): which bytes of a model's
//              weight arena each rank of a tensor group holds — its shares of the split tensors,
//              cut by the partition core, and every replicated tensor whole — and what a rank's
//              card holds of the weights. The one rule the backend's arena window, the span's
//              ledger on the host and the planner read.
// Example: let ranges = model.rank_ranges(&[(0, model.arena_bytes)], rank, ranks, attention)?;
// =============================================================================

//! **What a rank holds.** A rank of a tensor group of the hybrid engine keeps:
//!
//! - of each feed-forward, its rows of the gate and up projections (a run of each) and its
//!   contraction steps of the down projection (one run a 32-row group, or a row of a row-major
//!   plane), cut by [`partition::feed_forward_shares`](crate::partition::feed_forward_shares);
//! - of each recurrent layer, when the recurrence splits by value heads, every key and query row
//!   of `attn_qkv` and its own heads' value rows, its heads' rows of `attn_gate` and its heads'
//!   steps of `ssm_out` ([`partition::recurrence_shares`](crate::partition::recurrence_shares));
//! - of each full-attention layer, when attention splits by key heads ([`attention_split`], the
//!   backend's cache split), its key heads' rows of `attn_k` and `attn_v` and the rows of `attn_q`
//!   of the query heads that read them
//!   ([`partition::key_head_shares`](crate::partition::key_head_shares)), and past a pair its
//!   query heads' contraction steps of `attn_output` (slice S24-7);
//! - everything else whole: the embedding, the vocabulary head, the norms, the recurrent
//!   coefficient projections, the convolution and a pair's attention output projection.
//!
//! **Why the contraction shards need no copy.** An interleaved plane stores a 32-row group as its
//! steps one after another (ADR-0016), so a rank's steps of a group are one run of the arena; its
//! runs, packed in arena order with the bytes between them left out, are exactly the plane a
//! product over its steps reads — the repack `kernels::split::contraction_share` makes, without a
//! copy. A row share is one run. Every run starts and ends on a 32-row group and a 256-column
//! step, so an MXFP4 product's 128-row workgroup tile and its 256-column step are whole in it: the
//! partition's units are whole tiles and whole steps by construction.
//!
//! **A rank of the dense engine's group** (ADR-0049 slice S24-5) keeps its rows of each
//! feed-forward's gate and up projections and its steps of the down projection the same way, and
//! — since slice S24-7b, where its attention splits by key heads — its key heads' rows of `attn_k`
//! and `attn_v`, its query heads' rows of `attn_q` (a query head's rows are its own, no gate beside
//! them) and past a pair its query heads' steps of `attn_output`; everything else whole: every pass
//! of a dense group runs tensor-parallel, so no card needs the bytes another rank holds.
//!
//! **A dense group's tied vocabulary head** ([`vocabulary_head_shares`], the 12B pair's decode lever
//! of 2026-12-12) stays whole on every rank, since it is the embedding every rank gathers from, but
//! its product is split by rows: each rank computes its whole tiles of every row of logits into a
//! buffer of whole rows on every card, and every rank's soft cap and pick read the whole row (one
//! definition of a pick, `GreedyPickRepr::of_row` and `SampledPickRepr::of_row` over the joined
//! row). A row of logits depends on its own weights alone, so each logit is the bits a card
//! computing the whole head writes, and the picks are the replicated head's bits.
//!
//! **One rule, two readers.** The host reads a model off its execution manifest
//! ([`ShardModel::of_manifest`]); the backend builds the same [`ShardModel`] from the planes its
//! engine reads and refuses a load whose two disagree, so the bytes a span's ledger charges a card
//! are the bytes the backend places there.
//!
//! **The own-heads cut** (TF-P02-104, the NVIDIA backend's hybrid group, [`OwnHeadsShape`]) is the
//! second option of the hybrid engine's residency: a rank keeps only the key heads its value heads
//! read, its value heads' coefficient rows, convolution channels and per-head vectors, its query
//! heads' columns of `attn_output` at every group size and its rows of the vocabulary head. It is a
//! function of the model's shape alone (the backend loads its shards tensor by tensor, with no
//! arena), and the AMD backend's cut above is unchanged by it.

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::partition::{
    AttentionPlace, AttentionShare, RecurrenceShare, STEP_COLUMNS, attention_places,
    feed_forward_shares, grid_places, key_head_shares, pair_runs_today, recurrence_shares,
    row_tile_shares,
};
use std::ops::Range;

/// Rows of one interleaved group (ADR-0016): the unit an interleaved plane's row runs are cut on.
use tenta_execution_artifact::INTERLEAVE_ROWS as GROUP_ROWS;

#[path = "residency_stream_group.rs"]
mod stream_group;
pub use stream_group::{
    StreamAttentionPlace, StreamGroupShape, StreamGroupShare, stream_attention_places,
    whole_expert_shares,
};

/// **What a card of a tensor-parallel pair holds for the exchange** beside its share of the model:
/// two exchange buffers and a partial of a 256-row pass, the head's buffer of 64 whole logits rows (32 until TF-P02-101)
/// of a vocabulary up to a quarter of a million, the handoff signals, with room to spare.
pub const PAIR_EXCHANGE_BYTES: u64 = 256 << 20;

/// **The bytes one more sender past the pair's one takes on a card**: its two receive slots and
/// one intermediate sum of the rank tree (a group of `N` cuts `N − 2` of them, ADR-0049 rule 2),
/// each a 2,048-row FP8 prompt pass of a hidden width up to 8,192 in f32 (64 MiB each).
pub const SENDER_SLOT_BYTES: u64 = 3 * (64 << 20);

/// **What a card of a group of `ranks` holds for the exchange**: the pair's
/// [`PAIR_EXCHANGE_BYTES`] and, for every sender past the pair's one, two receive slots (the AMD
/// backend's `kernels::group::ReceiveSlots` cuts two a sender) and one of the rank tree's
/// intermediate sums (both engines cut `N − 2`).
///
/// # Errors
///
/// A group of fewer than two cards.
pub fn exchange_bytes(ranks: usize) -> TensorParallelResult<u64> {
    if ranks < 2 {
        return Err(refused(format!("a tensor-parallel group of {ranks} cards")));
    }
    let extra = u64::try_from(ranks - 2).map_err(|_| TensorParallelError::Overflow {
        what: "a group's senders",
    })?;
    Ok(PAIR_EXCHANGE_BYTES.saturating_add(extra.saturating_mul(SENDER_SLOT_BYTES)))
}

fn refused(reason: String) -> TensorParallelError {
    TensorParallelError::Residency { reason }
}

/// **Which engine runs the model**: both engines' ranks hold their shards; the hybrid engine also
/// splits its recurrence and (a pair) its attention, the dense engine its feed-forward alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardEngine {
    Hybrid,
    Dense,
}

impl ShardEngine {
    /// **The engine of an execution manifest's schedule class**: 0 the dense engine, 1 the hybrid
    /// engine (its attention-only models included), 4 the hybrid engine's routed schedule (ADR-0066
    /// amendment of 2026-11-05; its group, the ADR-0049 amendment of 2026-12-07).
    ///
    /// # Errors
    ///
    /// A schedule class no engine runs.
    pub fn of_schedule_class(class: u32) -> TensorParallelResult<Self> {
        match class {
            0 => Ok(Self::Dense),
            // the hybrid engine's routed schedule (4) and its routed stream (5, ADR-0068)
            1 | 4 | 5 => Ok(Self::Hybrid),
            other => Err(refused(format!("schedule class {other} has no engine"))),
        }
    }
}

/// **The encoding a split tensor is resident in**, as far as a split depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneClass {
    Mxfp4,
    Q8,
    Q4,
    Q6,
    Bf16,
    /// NVFP4 kept as NVFP4 (code 5, `amd-qwen36-nvfp4`): a row's 144-byte steps, its tensor scale a
    /// tensor of its own, so a row or step run is a run of the plane like any other.
    Nvfp4,
    /// **FP8 E4M3 as released, one scale a row** (code 199, `fp8-e4m3-channel`, TF-P02-139): the
    /// codes, rows interleaved in 32s and step-major, then one `f32` scale a stored row after them,
    /// so a row's run is its codes' run and its scales' run ([`ShardTensor::row_runs`]).
    Fp8,
    Other,
}

impl PlaneClass {
    /// The class of an ADR-0016 destination encoding code (`tenta_schedule::dense::plane_of`'s
    /// table): `Q4_K` 3 and 7, `Q6_K` 4 and 8, `Q8_0` 6 and its row-major 9 (a GGUF `Q8_0` tensor kept as stored, the
    /// routed stream's and Gemma 4's), MXFP4 and BF16 at their registry codes.
    #[must_use]
    pub const fn of_encoding(code: u32) -> Self {
        match code {
            3 | 7 => Self::Q4,
            4 | 8 => Self::Q6,
            6 | 9 => Self::Q8,
            tenta_core_types::encoding_code::MXFP4_RESIDENT => Self::Mxfp4,
            tenta_core_types::encoding_code::BF16_RESIDENT => Self::Bf16,
            5 => Self::Nvfp4,
            tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT => Self::Fp8,
            _ => Self::Other,
        }
    }

    /// **Whether a destination encoding is resident interleaved** in 32-row groups: every code
    /// but the F32 copy (0), the row-major `Q4_K` and `Q6_K` of the dense profile (3, 4), `Q8_0` as
    /// GGUF stores it (9, row-major in the arena, interleaved by an engine that re-lays it as it lands) and
    /// `Q4_0` as GGUF stores it (`Q4_0_SOURCE`, Gemma 4's matrices: row-major in the arena a rank's
    /// runs are cut from, laid out interleaved on the card only once its engine is made).
    #[must_use]
    pub const fn interleaves(code: u32) -> bool {
        !matches!(
            code,
            0 | 3 | 4 | 9 | tenta_core_types::encoding_code::Q4_0_SOURCE
        )
    }
}

// Gemma 4's `Q4_0` matrices are row-major in the arena a rank's runs are cut from (the review of `03ee2ad02`, L1)
const _: () = assert!(!PlaneClass::interleaves(
    tenta_core_types::encoding_code::Q4_0_SOURCE
));

impl PlaneClass {
    /// The rows of one tile of the products over the class: the MXFP4, BF16, NVFP4 and FP8 products
    /// answer 128 rows a workgroup, every other one a group of 32.
    #[must_use]
    pub const fn row_tile(self) -> usize {
        match self {
            Self::Mxfp4 | Self::Bf16 | Self::Nvfp4 | Self::Fp8 => 128,
            _ => GROUP_ROWS,
        }
    }
}

/// **One split tensor of the arena**: where it is, what it occupies, its stored rows and columns,
/// its class and whether it is interleaved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardTensor {
    pub offset: u64,
    pub length: u64,
    pub rows: usize,
    pub columns: usize,
    pub class: PlaneClass,
    pub interleaved: bool,
}

impl ShardTensor {
    fn end(&self) -> TensorParallelResult<u64> {
        self.offset
            .checked_add(self.length)
            .ok_or(TensorParallelError::Overflow {
                what: "a tensor's extent",
            })
    }

    /// **An FP8 record's codes as a tensor of their own** and where its rows' scales start: the codes
    /// are `rows · columns` bytes, one a value, and the scales the `4 · rows` bytes after them.
    fn fp8_codes(&self) -> TensorParallelResult<(Self, u64)> {
        let overflow = || TensorParallelError::Overflow {
            what: "an FP8 record's extent",
        };
        let rows = u64::try_from(self.rows).map_err(|_| overflow())?;
        let columns = u64::try_from(self.columns).map_err(|_| overflow())?;
        let codes = rows.checked_mul(columns).ok_or_else(overflow)?;
        if codes.checked_add(rows.checked_mul(4).ok_or_else(overflow)?) != Some(self.length) {
            return Err(refused(format!(
                "an FP8 record of {} bytes at {} is not {} rows of {} codes and their scales",
                self.length, self.offset, self.rows, self.columns
            )));
        }
        let scales = self.offset.checked_add(codes).ok_or_else(overflow)?;
        Ok((
            Self {
                length: codes,
                class: PlaneClass::Other,
                ..*self
            },
            scales,
        ))
    }

    /// The bytes one row occupies: the length over the rows, exactly.
    fn row_bytes(&self) -> TensorParallelResult<u64> {
        let rows = u64::try_from(self.rows).map_err(|_| TensorParallelError::Overflow {
            what: "a tensor's rows",
        })?;
        if rows == 0 || !self.length.is_multiple_of(rows) {
            return Err(refused(format!(
                "a tensor of {} bytes at {} is not {} whole rows",
                self.length, self.offset, self.rows
            )));
        }
        Ok(self.length / rows)
    }

    /// The tensor's 256-column contraction steps.
    fn steps(&self) -> TensorParallelResult<usize> {
        if self.columns == 0 || !self.columns.is_multiple_of(STEP_COLUMNS) {
            return Err(refused(format!(
                "a tensor of {} columns at {} is not whole {STEP_COLUMNS}-column steps",
                self.columns, self.offset
            )));
        }
        Ok(self.columns / STEP_COLUMNS)
    }

    /// **The planes of an expert tensor of `experts` planes laid end to end** (ADR-0049 amendment of
    /// 2026-12-07), each a tensor of this one's rows and columns; this tensor alone for one plane.
    ///
    /// # Errors
    ///
    /// A length that is not `experts` equal planes.
    pub fn planes(&self, experts: usize) -> TensorParallelResult<Vec<Self>> {
        if experts <= 1 {
            return Ok(vec![*self]);
        }
        let count = u64::try_from(experts).map_err(|_| TensorParallelError::Overflow {
            what: "an expert count",
        })?;
        if !self.length.is_multiple_of(count) {
            return Err(refused(format!(
                "an expert tensor of {} bytes is not {experts} equal planes",
                self.length
            )));
        }
        let length = self.length / count;
        (0..count)
            .map(|expert| {
                Ok(Self {
                    offset: expert
                        .checked_mul(length)
                        .and_then(|bytes| self.offset.checked_add(bytes))
                        .ok_or(TensorParallelError::Overflow {
                            what: "an expert plane's offset",
                        })?,
                    length,
                    ..*self
                })
            })
            .collect()
    }

    /// **The runs of the arena that hold `rows` of this tensor**, one a range. An interleaved
    /// tensor's ranges lie on whole 32-row groups.
    ///
    /// # Errors
    ///
    /// A range that leaves the tensor or cuts a group of an interleaved one, or a tensor that is not
    /// whole rows.
    pub fn row_runs(&self, rows: &[Range<usize>]) -> TensorParallelResult<Vec<(u64, u64)>> {
        if self.class == PlaneClass::Fp8 {
            // an FP8 record's rows: their codes' runs, then their scales' runs (four bytes a row)
            let (codes, scales) = self.fp8_codes()?;
            let mut runs = codes.row_runs(rows)?;
            for range in rows {
                let at = |row: usize| {
                    u64::try_from(row)
                        .ok()
                        .and_then(|row| row.checked_mul(4))
                        .and_then(|bytes| scales.checked_add(bytes))
                        .ok_or(TensorParallelError::Overflow {
                            what: "a scale run's offset",
                        })
                };
                runs.push((at(range.start)?, at(range.end)?));
            }
            return Ok(runs);
        }
        let row_bytes = self.row_bytes()?;
        let mut runs = Vec::with_capacity(rows.len());
        for range in rows {
            if range.is_empty() || range.end > self.rows {
                return Err(refused(format!(
                    "rows {range:?} of a tensor of {} rows",
                    self.rows
                )));
            }
            if self.interleaved
                && (!range.start.is_multiple_of(GROUP_ROWS)
                    || !range.end.is_multiple_of(GROUP_ROWS))
            {
                return Err(refused(format!(
                    "rows {range:?} of an interleaved tensor cut a group of {GROUP_ROWS}"
                )));
            }
            let at = |row: usize| -> TensorParallelResult<u64> {
                u64::try_from(row)
                    .ok()
                    .and_then(|row| row.checked_mul(row_bytes))
                    .and_then(|bytes| self.offset.checked_add(bytes))
                    .ok_or(TensorParallelError::Overflow {
                        what: "a row run's offset",
                    })
            };
            runs.push((at(range.start)?, at(range.end)?));
        }
        Ok(runs)
    }

    /// **The runs of the arena that hold contraction steps `steps` of every row**: one a 32-row
    /// group of an interleaved tensor, one a row of a row-major one. Packed in order, they are the
    /// plane a product over those steps reads.
    ///
    /// # Errors
    ///
    /// Steps that are empty or leave the tensor, a tensor that is not whole rows of whole steps, or
    /// an interleaved one that is not whole groups.
    pub fn step_runs(&self, steps: &Range<usize>) -> TensorParallelResult<Vec<(u64, u64)>> {
        if self.class == PlaneClass::Fp8 {
            // an FP8 record's steps of every row: its codes' runs, then every row's scale
            let (codes, scales) = self.fp8_codes()?;
            let mut runs = codes.step_runs(steps)?;
            runs.push((scales, self.end()?));
            return Ok(runs);
        }
        let whole = self.steps()?;
        if steps.is_empty() || steps.end > whole {
            return Err(refused(format!(
                "contraction steps {steps:?} of a tensor of {whole}"
            )));
        }
        let row_bytes = self.row_bytes()?;
        let whole_u64 = u64::try_from(whole).map_err(|_| TensorParallelError::Overflow {
            what: "a step count",
        })?;
        if !row_bytes.is_multiple_of(whole_u64) {
            return Err(refused(format!(
                "a row of {row_bytes} bytes is not {whole} whole steps"
            )));
        }
        let block = row_bytes / whole_u64;
        let word = |value: usize| -> TensorParallelResult<u64> {
            u64::try_from(value).map_err(|_| TensorParallelError::Overflow { what: "a run" })
        };
        let (start, held) = (word(steps.start)?, word(steps.len())?);
        let (units, unit_rows) = if self.interleaved {
            if !self.rows.is_multiple_of(GROUP_ROWS) {
                return Err(refused(format!(
                    "an interleaved tensor of {} rows is not whole groups of {GROUP_ROWS}",
                    self.rows
                )));
            }
            (self.rows / GROUP_ROWS, word(GROUP_ROWS)?)
        } else {
            (self.rows, 1)
        };
        let overflow = || TensorParallelError::Overflow { what: "a step run" };
        let unit_bytes = unit_rows.checked_mul(row_bytes).ok_or_else(overflow)?;
        let skipped = unit_rows
            .checked_mul(start)
            .and_then(|bytes| bytes.checked_mul(block))
            .ok_or_else(overflow)?;
        let kept = unit_rows
            .checked_mul(held)
            .and_then(|bytes| bytes.checked_mul(block))
            .ok_or_else(overflow)?;
        (0..units)
            .map(|unit| {
                let from = word(unit)?
                    .checked_mul(unit_bytes)
                    .and_then(|bytes| bytes.checked_add(skipped))
                    .and_then(|bytes| self.offset.checked_add(bytes))
                    .ok_or_else(overflow)?;
                Ok((from, from.checked_add(kept).ok_or_else(overflow)?))
            })
            .collect()
    }
}

/// One recurrent layer's split tensors: `attn_qkv`, `attn_gate` and `ssm_out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardMixer {
    pub qkv: ShardTensor,
    pub gate: ShardTensor,
    pub out: ShardTensor,
}

/// One full-attention layer's split tensors: `attn_q`, `attn_k` and `attn_v`, and `attn_output`,
/// whose contraction the group splits where [`layered_output_splits`] says so (past a pair for a shape of one kind, at
/// every size for one of layer kinds). `key` and `value` are
/// always present for a shape of one kind; a shape that names layer kinds ([`ShapeFacts::layer_kinds`]) may lack them:
/// a shared layer reads an earlier layer's cache and projects neither, and Gemma 4's 12B and 31B full layers take
/// their values from their keys and carry no `attn_v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardAttention {
    pub query: ShardTensor,
    pub key: Option<ShardTensor>,
    pub value: Option<ShardTensor>,
    pub output: Option<ShardTensor>,
    /// **A gated attention's output gate** (`attn_gate` beside `attn_q` in a layer with no recurrent projection: Muse
    /// Glimmer's `attn · sigmoid(gate)`, ADR-0049 amendment of 2026-12-19): a row a query head's column of the attended
    /// row, so it is cut by the heads whose output columns the rank projects, wherever the output projection is cut;
    /// `None` for every other attention.
    pub gate: Option<ShardTensor>,
}

/// **One layer's split tensors**: the feed-forward, and the recurrent or attention projections a
/// split may cut. `partial_mixer` marks a layer with some but not all of the recurrent three, whose
/// recurrence the engine never splits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardLayer {
    pub ffn_gate: ShardTensor,
    pub ffn_up: ShardTensor,
    pub ffn_down: ShardTensor,
    /// **The expert planes each feed-forward tensor is** (ADR-0049 amendment of 2026-12-07): one for a dense
    /// feed-forward; a routed layer's `ffn_{gate,up,down}_exps` are `experts` planes laid end to end, each of the
    /// tensor's `rows` and `columns`, and a rank keeps of each plane the runs one plane's share is.
    pub experts: usize,
    pub mixer: Option<ShardMixer>,
    pub partial_mixer: bool,
    pub attention: Option<ShardAttention>,
    /// **A routed stream's shared expert** (`ffn_{gate,up,down}_shexp`, ADR-0068 beside ADR-0049): split by its width
    /// as a dense feed-forward is ([`ShardModel::shared_rows`]), its partial summed with the routed experts' in the
    /// layer's one exchange; `None` for every other layer.
    pub shared: Option<[ShardTensor; 3]>,
}

/// The recurrence's heads and state, as a split reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrenceFacts {
    pub value_heads: usize,
    pub key_heads: usize,
    pub state: usize,
}

/// **The shape figures a split reads**, as the host's ABI shape or the backend's own shape carry
/// them, and **the engine that runs the shape**: the attention's split programs are an engine's
/// own (ADR-0049 S24-7b review M1), so the hybrid engine's attention-only models — a shape with no
/// recurrence, which the dense engine's geometry rule would otherwise read as its own — are
/// judged by the hybrid engine's programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeFacts {
    pub engine: ShardEngine,
    pub layers: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub recurrence: Option<RecurrenceFacts>,
    /// **The key/value layers stated one by one** (ABI 75, `ModelShapeRepr::kv_layout`): Gemma 4's two attention
    /// kinds and its shared key/value layers, where `kv_heads` and `head_dim` are the widest kind's. `None` for a model
    /// whose every layer is of the shape's one kind. A shape that names one is cut layer by layer
    /// ([`layer_attention_split`]); the group rule [`attention_split`] keeps it whole.
    pub layer_kinds: Option<tenta_core_types::KvLayout>,
}

impl ShapeFacts {
    /// **Layer `layer`'s own figures**: its kind's key/value heads and head width where the shape names layer kinds,
    /// the shape itself otherwise. The answer names no layer kinds, so the group rule reads it as one kind.
    #[must_use]
    pub fn of_layer(&self, layer: usize) -> Self {
        match self.layer_kinds {
            None => *self,
            Some(layout) => {
                let kind = layout.kind_of(layer);
                Self {
                    kv_heads: kind.kv_elements / kind.head_dim.max(1),
                    head_dim: kind.head_dim,
                    layer_kinds: None,
                    ..*self
                }
            }
        }
    }

    /// **Whether this is the routed engine's attention** (OLMoE, ADR-0066): the hybrid engine's attention-only shape of
    /// sixteen query heads over sixteen key heads of [`ROUTED_SHARE_HEAD_DIM`], whose query and key are normed over the
    /// whole projection: the AMD engine's `Mha128x16`, which also asks for the routed feed-forward these facts do not
    /// carry (the hybrid engine runs no attention-only shape of these heads without one, and its cut refuses a split
    /// it has no reader for by name). A split card projects the query and key whole (their planes stay whole on every
    /// card) and caches, attends and projects its own heads' values.
    #[must_use]
    pub const fn routed(&self) -> bool {
        matches!(self.engine, ShardEngine::Hybrid)
            && self.recurrence.is_none()
            && self.layer_kinds.is_none()
            && self.head_dim == ROUTED_SHARE_HEAD_DIM
            && self.query_heads == 16
            && self.kv_heads == 16
    }

    /// **Whether this is the hybrid engine's grouped plain attention** (Qwen3-Reranker 4B, TF-P02-079 slice 4): an
    /// attention-only shape of heads of [`PLAIN_SHARE_HEAD_DIM`], [`PLAIN_SHARE_GROUP`] query heads a key head, no output
    /// gate and a norm a head. A split card projects, norms, turns, caches and attends its own heads alone, as the
    /// gated shapes' cards do (the AMD engine's `Plain128x32` and its share programs).
    #[must_use]
    pub const fn plain_grouped(&self) -> bool {
        matches!(self.engine, ShardEngine::Hybrid)
            && self.recurrence.is_none()
            && self.layer_kinds.is_none()
            && self.head_dim == PLAIN_SHARE_HEAD_DIM
            && self.kv_heads > 0
            && self.query_heads == self.kv_heads * PLAIN_SHARE_GROUP
    }

    /// **Whether layer `layer` caches keys and values of its own**: every layer of a shape with no layer kinds; an
    /// owning layer of one that names them (a shared layer reads an earlier layer's cache and holds none).
    #[must_use]
    pub fn caches(&self, layer: usize) -> bool {
        self.layer_kinds
            .is_none_or(|layout| layout.producer(layer) == Some(layer))
    }
}

/// **The model as a split sees it**: its engine, its arena's length, each layer's split tensors and
/// the shape figures the shares are cut by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardModel {
    pub engine: ShardEngine,
    pub arena_bytes: u64,
    pub layers: Vec<ShardLayer>,
    pub shape: ShapeFacts,
}

/// **A split tensor's extent and the runs of it a rank keeps**, and the piece those runs pack
/// into: `rows` stored rows of `columns` elements a plane (an expert tensor's `experts` planes are
/// each a piece of that shape, end to end). A row share keeps the tensor's columns, a contraction
/// share its rows, so a reader of the packed runs takes the piece's shape from here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitRuns {
    pub extent: (u64, u64),
    pub kept: Vec<(u64, u64)>,
    pub rows: usize,
    pub columns: usize,
}

/// **What keeps a pair's attention whole whatever its shape**: the narrow int4/fp8-e4m3 cache,
/// whose readers have no split program, and the engine's own replicated, vector and one-key-head
/// attention roads (`replicated`, `vector_attention`, `one_kv_head`; never taken by a serving load,
/// which reads [`AttentionInputs::of_cache`]). The host reads the cache from the placement report's
/// key encoding; the backend from its cut.
///
/// **What the grid reads beside them** (ADR-0049 slice S24-8): whether the cache is the hybrid
/// engine's FP8 E4M3 cache (`fp8_cache`; the grid's programs read a half-precision cache, so a grid
/// over an FP8 cache keeps the attention whole by name), and `grid_slices`, which lays a group of at
/// most as many cards as key heads out as a grid of that many sequence slices instead of its
/// key-head shares (a test's layout; a load reads none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionInputs {
    pub narrow_cache: bool,
    pub replicated: bool,
    pub vector_attention: bool,
    pub one_kv_head: bool,
    pub fp8_cache: bool,
    pub grid_slices: Option<usize>,
}

impl AttentionInputs {
    /// The inputs of a load whose cache is narrow or FP8 or neither.
    #[must_use]
    pub fn of_cache(narrow_cache: bool, fp8_cache: bool) -> Self {
        Self {
            narrow_cache,
            fp8_cache,
            ..Self::default()
        }
    }
}

/// **The share shapes the hybrid engine's split attention programs are emitted for** (ADR-0049 slice
/// S24-7): a card of a split attention holds one or two key heads of [`ATTENTION_SHARE_HEAD_DIM`]
/// elements, each read by [`ATTENTION_SHARE_GROUP`] gated query heads — the AMD backend's six- and
/// twelve-head prompt programs (`AttentionFlashWideH6`, `..H12` and their FP8 forms) and its cache
/// appends of rows of 256 and 512. A share of any other count of key heads keeps the attention
/// whole.
pub const ATTENTION_SHARE_KEY_HEADS: [usize; 2] = [1, 2];

/// The head width of every share shape the split attention programs are emitted for.
pub const ATTENTION_SHARE_HEAD_DIM: usize = 256;

/// The query heads a key head of every share shape the split attention programs are emitted for.
pub const ATTENTION_SHARE_GROUP: usize = 6;

/// **The share shapes the routed engine's split attention programs are emitted for** (OLMoE, the group's split
/// cache): a card holds four or eight key heads of [`ROUTED_SHARE_HEAD_DIM`] elements, one query head each — the AMD
/// backend's prompt, decode and verify readers at four and eight heads (`AttentionFlashMha128H4`, `..H8` and their
/// decode and verify forms). OLMoE's sixteen key heads over a pair or a group of four are both. Its query and key are
/// normed over the whole projection before any head is turned, so a card projects them whole and caches and attends
/// its own heads ([`ShapeFacts::routed`]).
pub const ROUTED_SHARE_KEY_HEADS: [usize; 2] = [4, 8];

/// The head width of every share shape the routed engine's split programs are emitted for.
pub const ROUTED_SHARE_HEAD_DIM: usize = 128;

/// **The share shapes the hybrid engine's grouped plain attention is split by** (Qwen3-Reranker 4B, the owner's rule
/// that a group's cache is never whole on a rank): a card holds two or four key heads of [`PLAIN_SHARE_HEAD_DIM`], each
/// read by [`PLAIN_SHARE_GROUP`] query heads — the AMD backend's prompt readers at eight and sixteen heads
/// (`AttentionFlashH128x32H8`, `..H16`) and its appends of rows of 256 and 512. The reranker's eight key heads over a
/// pair or a group of four are both ([`ShapeFacts::plain_grouped`]).
pub const PLAIN_SHARE_KEY_HEADS: [usize; 2] = [2, 4];

/// The head width of the grouped plain attention's share shapes.
pub const PLAIN_SHARE_HEAD_DIM: usize = 128;

/// The query heads a key head of the grouped plain attention's share shapes.
pub const PLAIN_SHARE_GROUP: usize = 4;

/// **The share shape of a routed stream's split attention** (ADR-0049 amendment of 2026-12-11): Qwen4-35B-A3B's card
/// of a pair holds one key head of [`ATTENTION_SHARE_HEAD_DIM`] read by [`STREAM_SHARE_GROUP`] gated query heads (the
/// AMD backend's `AttentionFlashWideQ8Kv1` and `AttentionHeadRowsQ8Kv1`, its indexed reader and append over a row of
/// 256), every block key of the replicated indexer beside it.
pub const STREAM_SHARE_KEY_HEADS: [usize; 1] = [1];

/// **The share shapes of Qwen3.5's small hybrids** (0.8B: 8 gated query heads over 2 key heads of 256; 4B: 16 over 4):
/// a card holds one or two key heads and the four query heads that read each — the AMD backend's `AttentionFlashWideQ4`
/// and `AttentionFlashWideQ8` prompt programs and its cache appends of rows of 256 and 512. The 0.8B splits on a pair,
/// the 4B on two to four cards; every other count is refused by the never-whole rule.
pub const SMALL_SHARE_KEY_HEADS: [usize; 2] = [1, 2];

/// The query heads a key head of Qwen3.5's small hybrids' share shapes.
pub const SMALL_SHARE_GROUP: usize = 4;

/// The query heads a key head of the routed stream's share shape.
pub const STREAM_SHARE_GROUP: usize = 8;

/// **The share shapes the dense engine's split attention programs are emitted for** (ADR-0049 slice
/// S24-7b): a card holds one to four key heads of [`DENSE_SHARE_HEAD_DIM`] elements, each read by
/// [`DENSE_SHARE_GROUP`] query heads — the AMD backend's prompt, fused decode and verify-row
/// attentions at four, eight, twelve and sixteen heads (`AttentionFlashH4` .. `H16`,
/// `AttentionDecodeFusedH4` .. `H16`, `AttentionDecodeRowsH4` .. `H16`) and its appends of rows of
/// 128, 256, 384 and 512. Bielik 7B's eight key heads over two to eight cards are every one of them:
/// `4, 4`; `2, 3, 3`; two each; `1, 2, 1, 2, 2`; one or two each on six and seven; one each on eight.
pub const DENSE_SHARE_KEY_HEADS: [usize; 4] = [1, 2, 3, 4];

/// The head width of every share shape the dense engine's split programs are emitted for.
pub const DENSE_SHARE_HEAD_DIM: usize = 128;

/// The query heads a key head of every share shape the dense engine's split programs are emitted
/// for.
pub const DENSE_SHARE_GROUP: usize = 4;

/// **Why a group's attention stays whole on every card** — each card attends every head and caches
/// every key head — by name, as the startup line prints it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WholeAttention {
    /// One card: nothing to split.
    OneCard,
    /// A shape the split programs are not emitted for (another head width or grouping).
    Shape,
    /// The narrow int4/fp8-e4m3 cache, whose readers have no split program.
    NarrowCache,
    /// An attention road of the engine keeps it whole (replicated, vector or one-key-head
    /// attention).
    Diagnostic,
    /// A card's share of key heads is a count no split program is emitted for
    /// ([`ATTENTION_SHARE_KEY_HEADS`]).
    Share,
    /// **A grid over the hybrid engine's FP8 E4M3 cache** (ADR-0049 slice S24-8): the grid's slice
    /// programs and their merge read a half-precision cache; the FP8 cache's stepping programs have
    /// no slice form, so such a group keeps the attention whole.
    GridCache,
    /// **A grid of the dense engine**: its slice programs are not written (a span is at most eight
    /// devices and Bielik 7B's eight key heads give every card of one a key head, so no served dense
    /// group needs one).
    GridEngine,
    /// **A grid whose slices do not each project a unit of the output projection** (more slices
    /// than its key-head group's query heads in whole steps): the rule places such a card, which
    /// would add an empty partial; the engines do not write that partial.
    GridOutput,
    /// **A grid asked for (`grid_slices`) is one the group cannot form**: slices that do not divide the
    /// group, or key-head groups that do not divide the key heads.
    GridSlices,
    /// **A grid of more sequence slices than one merge reads** ([`GRID_MERGE_SLICES`], ADR-0049
    /// slice S24-12b): the merge program folds at most eight slices' partial-softmax records a row,
    /// so a grid of nine or more slices (Qwen 3.8's four key heads over 9, 11, 13 .. cards, `1×9`
    /// and the like) keeps the attention whole until the merge is generalized.
    GridMerge,
}

impl WholeAttention {
    /// The reason's spelling on the startup line.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::OneCard => "one-card",
            Self::Shape => "shape-has-no-split-program",
            Self::NarrowCache => "narrow-cache",
            Self::Diagnostic => "diagnostic",
            Self::Share => "share-has-no-program",
            Self::GridCache => "grid-needs-half-cache",
            Self::GridEngine => "grid-has-no-dense-programs",
            Self::GridOutput => "grid-slice-without-output",
            Self::GridSlices => "grid-slices-do-not-divide",
            Self::GridMerge => "grid-slices-past-merge",
        }
    }
}

/// **The most sequence slices one grid merge folds** (ADR-0049 slice S24-8; kernel-forge's
/// `attention_grid_merge::MERGE_SOURCES`, the backend's `GRID_MERGE_SOURCES`): the program's eight
/// record pointers. A grid of more slices is whole by name ([`WholeAttention::GridMerge`]) — the one
/// rule host, planner and backend read, so none of them plans a merge no program runs.
pub const GRID_MERGE_SLICES: usize = 8;

/// **How a group's attention is laid out on its cards**: whole on every card, for a reason;
/// divided by key heads (ADR-0049 rule 1 over key heads,
/// [`partition::key_head_shares`](crate::partition::key_head_shares)); or a grid of key-head groups by sequence
/// slices (slice S24-8, [`partition::attention_places`](crate::partition::attention_places)), which is also a layer's
/// own cut where the cards do not divide its key heads (ADR-0049 amendment of 2026-12-12: a tensor group never holds a
/// key head's cache whole on two cards, so the query-head shares over replicated key heads of 2026-12-06 are gone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttentionSplit {
    Whole(WholeAttention),
    KeyHeads(Vec<AttentionShare>),
    Grid(Vec<AttentionPlace>),
}

impl AttentionSplit {
    /// The layout's spelling on the startup line: `key-heads 1,1,2` (each card's key heads),
    /// `grid 2x3` (key-head groups by slices), or `whole reason=..`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Whole(why) => format!("whole reason={}", why.reason()),
            Self::KeyHeads(shares) => {
                let keys: Vec<String> = shares
                    .iter()
                    .map(|share| share.key.len().to_string())
                    .collect();
                format!("key-heads {}", keys.join(","))
            }
            Self::Grid(places) => {
                let slices = places.first().map_or(1, |place| place.slices);
                format!("grid {}x{slices}", places.len() / slices.max(1))
            }
        }
    }

    /// **The key heads each card caches**, in rank order, of a layer of `kv_heads` key heads: its
    /// share's; its key-head group's on a grid (for its own slice's blocks, [`Self::cache_slices`]); every key head
    /// where the attention stays whole.
    #[must_use]
    pub fn cache_key_heads(&self, ranks: usize, kv_heads: usize) -> Vec<usize> {
        match self {
            Self::KeyHeads(shares) => shares.iter().map(|share| share.key.len()).collect(),
            Self::Grid(places) => places.iter().map(|place| place.key.len()).collect(),
            Self::Whole(_) => vec![kv_heads; ranks.max(1)],
        }
    }

    /// **The sequence slices each card's cache is one of**, in rank order: its grid place's slices (it holds every
    /// `s`-th block of a seat), one everywhere else.
    #[must_use]
    pub fn cache_slices(&self, ranks: usize) -> Vec<usize> {
        match self {
            Self::Grid(places) => places.iter().map(|place| place.slices).collect(),
            Self::Whole(_) | Self::KeyHeads(_) => vec![1; ranks.max(1)],
        }
    }

    /// **The cut a rank's residency follows** ([`ShardModel::split_runs`]).
    #[must_use]
    pub fn cut(&self) -> AttentionCut {
        match self {
            Self::Whole(_) => AttentionCut::Whole,
            Self::KeyHeads(_) => AttentionCut::Split,
            Self::Grid(places) => AttentionCut::Grid {
                slices: places.first().map_or(1, |place| place.slices),
            },
        }
    }

    /// **Every card's place**, in rank order: its key-head share as a place of one slice, or its
    /// grid place; `None` where the attention stays whole.
    ///
    /// # Errors
    ///
    /// None today; kept fallible for a form a place cannot state.
    pub fn places(&self) -> TensorParallelResult<Option<Vec<AttentionPlace>>> {
        match self {
            Self::Whole(_) => Ok(None),
            Self::KeyHeads(shares) => Ok(Some(
                shares
                    .iter()
                    .enumerate()
                    .map(|(rank, share)| AttentionPlace {
                        query: share.query.clone(),
                        key: share.key.clone(),
                        output: share.query.clone(),
                        slice: 0,
                        slices: 1,
                        group: rank..rank + 1,
                    })
                    .collect(),
            )),
            Self::Grid(places) => Ok(Some(places.clone())),
        }
    }

    /// **Whether the attention output projection splits by its contraction**: for the key-head
    /// shares as `shape` answers it ([`layered_output_splits`]: past a pair for a shape of one kind, whose
    /// pair gathers its attended rows whole; at every size for a shape of layer kinds), always on a grid, whose slices'
    /// merged heads are each one card's.
    #[must_use]
    pub const fn output_splits(&self, shape: &ShapeFacts, ranks: usize) -> bool {
        match self {
            Self::Whole(_) => false,
            Self::KeyHeads(_) => layered_output_splits(shape, ranks),
            Self::Grid(_) => true,
        }
    }
}

/// **The cut of a split attention a rank's residency follows** ([`ShardModel::split_runs`]): whole;
/// split by the rule of the group's size — key-head shares up to the key heads, the grid past them
/// ([`partition::attention_places`](crate::partition::attention_places)); or a grid of `slices`
/// sequence slices asked by `grid_slices`. `true` and `false` are the split
/// and whole cuts, as the callers before slice S24-8 passed them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionCut {
    #[default]
    Whole,
    Split,
    /// **Each layer by its own cut** ([`layer_attention_split`] with no input keeping the attention whole; ADR-0049
    /// amendments of 2026-12-06 and 2026-12-12): a shape that names layer kinds ([`ShapeFacts::layer_kinds`]), whose
    /// layers are cut by key heads where the cards divide them and in sequence slices otherwise
    /// ([`AttentionSplit::Grid`]), the group rule's cut on every layer of a shape of one kind. A load whose inputs keep the attention whole (the narrow cache, a diagnostic) asks
    /// [`Self::Whole`]: every layer's cut is whole then.
    Layered,
    Grid {
        slices: usize,
    },
}

impl From<bool> for AttentionCut {
    fn from(split: bool) -> Self {
        if split { Self::Split } else { Self::Whole }
    }
}

/// **How a group of `ranks` lays its attention out** (ADR-0049 slices S24-7, S24-7b and S24-8):
///
/// - **by key heads** — each card its floor share of the key heads and the query heads that read
///   them — for a group of at most as many cards as key heads, a shape whose every share is one the
///   split programs are emitted for, over a half-precision cache (or the hybrid engine's FP8 one)
///   with no diagnostic keeping it whole;
/// - **as the grid** past the key heads (slice S24-8): `g = gcd(N, key heads)` key-head groups of
///   `s = N / g` sequence slices ([`partition::attention_places`](crate::partition::attention_places)),
///   for the hybrid engine's gated heads of 256 over a half-precision cache, a key-head group of a
///   share the split programs exist for (one, two or every key head) and every slice projecting at
///   least one unit of the output projection. `grid_slices` asks the same
///   grid of a group of at most as many cards as key heads, with that many slices;
/// - **whole** on every card otherwise, by name.
///
/// A hybrid shape's shares are [`ATTENTION_SHARE_KEY_HEADS`] key heads of
/// [`ATTENTION_SHARE_HEAD_DIM`], [`ATTENTION_SHARE_GROUP`] query heads a key head (the hybrid
/// engine's other attention-only models, with no recurrence, have no split program); the routed engine's
/// ([`ShapeFacts::routed`], OLMoE) are [`ROUTED_SHARE_KEY_HEADS`] key heads of [`ROUTED_SHARE_HEAD_DIM`], one query
/// head each, and it has no grid; the grouped plain attention's ([`ShapeFacts::plain_grouped`], Qwen3-Reranker 4B) are
/// [`PLAIN_SHARE_KEY_HEADS`] key heads of [`PLAIN_SHARE_HEAD_DIM`], [`PLAIN_SHARE_GROUP`] query heads each, and it has no
/// grid; the dense engine's
/// ([`ShapeFacts::engine`]) shares are [`DENSE_SHARE_KEY_HEADS`] key heads of
/// [`DENSE_SHARE_HEAD_DIM`], [`DENSE_SHARE_GROUP`] query heads a key head, and it has no grid. The
/// AMD backend refuses a load whose cut decides otherwise (the hybrid engine's
/// `splits_cache_by_key_heads` and the dense engine's `chunk::tensor::dense_cache_split` read the
/// same inputs), so the host's charge and the card's bytes follow one rule.
#[must_use]
pub fn attention_split(
    shape: &ShapeFacts,
    ranks: usize,
    inputs: AttentionInputs,
) -> AttentionSplit {
    let whole = AttentionSplit::Whole;
    if ranks < 2 {
        return whole(WholeAttention::OneCard);
    }
    // **a shape of two attention kinds is cut layer by layer** ([`layer_attention_split`], ADR-0049 amendment of
    // 2026-12-06): its widest figures describe no layer, so the group rule has no split program for them
    if shape.layer_kinds.is_some() {
        return whole(WholeAttention::Shape);
    }
    // **The engine decides whose programs a share needs** (S24-7b review M1): the dense engine's,
    // or the hybrid engine's, whose split programs are a recurrent shape's gated attention, OLMoE's routed heads and
    // the reranker's grouped plain heads — its other attention-only models keep their attention whole
    let (head_dim, group, share_key_heads): (usize, usize, &[usize]) = match shape.engine {
        ShardEngine::Dense => (
            DENSE_SHARE_HEAD_DIM,
            DENSE_SHARE_GROUP,
            &DENSE_SHARE_KEY_HEADS,
        ),
        ShardEngine::Hybrid
            if shape.recurrence.is_some()
                && shape.kv_heads > 0
                && shape.query_heads == shape.kv_heads * STREAM_SHARE_GROUP =>
        {
            (
                ATTENTION_SHARE_HEAD_DIM,
                STREAM_SHARE_GROUP,
                &STREAM_SHARE_KEY_HEADS,
            )
        }
        // Qwen3.5's small hybrids (0.8B and 4B): four gated query heads a key head of 256, one or two key heads a card
        ShardEngine::Hybrid
            if shape.recurrence.is_some()
                && shape.kv_heads > 0
                && shape.query_heads == shape.kv_heads * SMALL_SHARE_GROUP =>
        {
            (
                ATTENTION_SHARE_HEAD_DIM,
                SMALL_SHARE_GROUP,
                &SMALL_SHARE_KEY_HEADS,
            )
        }
        ShardEngine::Hybrid if shape.recurrence.is_some() => (
            ATTENTION_SHARE_HEAD_DIM,
            ATTENTION_SHARE_GROUP,
            &ATTENTION_SHARE_KEY_HEADS,
        ),
        // the routed engine's (OLMoE): one query head a key head, its key-head shares and no grid
        ShardEngine::Hybrid if shape.routed() => {
            (ROUTED_SHARE_HEAD_DIM, 1, &ROUTED_SHARE_KEY_HEADS)
        }
        // the grouped plain attention (Qwen3-Reranker 4B): its key-head shares and no grid
        ShardEngine::Hybrid if shape.plain_grouped() => (
            PLAIN_SHARE_HEAD_DIM,
            PLAIN_SHARE_GROUP,
            &PLAIN_SHARE_KEY_HEADS,
        ),
        ShardEngine::Hybrid => return whole(WholeAttention::Shape),
    };
    if shape.head_dim != head_dim
        || shape.kv_heads == 0
        || shape.query_heads != shape.kv_heads * group
    {
        return whole(WholeAttention::Shape);
    }
    if inputs.narrow_cache {
        return whole(WholeAttention::NarrowCache);
    }
    if inputs.replicated || inputs.vector_attention || inputs.one_kv_head {
        return whole(WholeAttention::Diagnostic);
    }
    // the diagnostic grid is the hybrid engine's alone (S24-8 review L1): the dense engine runs no
    // grid, so asking one of a dense group keeps its key-head shares, as its cache split does
    let asked = inputs
        .grid_slices
        .filter(|slices| *slices > 1 && shape.engine == ShardEngine::Hybrid);
    if ranks <= shape.kv_heads && asked.is_none() {
        return match key_head_shares(shape.query_heads, shape.kv_heads, ranks) {
            Ok(shares)
                if shares
                    .iter()
                    .all(|share| share_key_heads.contains(&share.key.len())) =>
            {
                AttentionSplit::KeyHeads(shares)
            }
            Ok(_) => whole(WholeAttention::Share),
            Err(_) => whole(WholeAttention::Shape),
        };
    }
    // **The grid** (slice S24-8): past the key heads, or asked by the diagnostic
    // the routed stream's engine runs no grid either, nor Qwen3.5's small hybrids (no slice program of four heads a key
    // head is emitted)
    if shape.engine == ShardEngine::Dense
        || shape.routed()
        || shape.plain_grouped()
        || group == STREAM_SHARE_GROUP
        || group == SMALL_SHARE_GROUP
    {
        return whole(WholeAttention::GridEngine);
    }
    if inputs.fp8_cache {
        return whole(WholeAttention::GridCache);
    }
    let places = match asked {
        Some(slices) if ranks <= shape.kv_heads => grid_places(
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            ranks,
            slices,
        ),
        _ => attention_places(shape.query_heads, shape.kv_heads, shape.head_dim, ranks),
    };
    let Ok(places) = places else {
        return whole(WholeAttention::GridSlices);
    };
    if places
        .first()
        .is_some_and(|place| place.slices > GRID_MERGE_SLICES)
    {
        return whole(WholeAttention::GridMerge);
    }
    // a key-head group of every key head runs the whole programs' geometry
    let programs = |keys: usize| share_key_heads.contains(&keys) || keys == shape.kv_heads;
    if !places.iter().all(|place| programs(place.key.len())) {
        return whole(WholeAttention::Share);
    }
    if places.iter().any(|place| place.output.is_empty()) {
        return whole(WholeAttention::GridOutput);
    }
    AttentionSplit::Grid(places)
}

/// **Whether a group's attention splits** — by key heads or as the grid ([`attention_split`]).
#[must_use]
pub fn attention_splits(shape: &ShapeFacts, ranks: usize, inputs: AttentionInputs) -> bool {
    !matches!(
        attention_split(shape, ranks, inputs),
        AttentionSplit::Whole(_)
    )
}

/// **The refusal of a group a layer of which is cut in sequence slices, by an engine that runs no slice program for it**
/// (ADR-0049 amendment of 2026-12-12): NVIDIA's ranks until they adopt the slice programs, AMD's where its table writes
/// none for the layer's shape or the group's slices are not a power of two. A grid holds no key head whole, so the
/// shared rule refuses none of it.
pub const SEQUENCE_SLICES_REFUSED: &str = "a layer's key heads do not divide over the group's cards, so the shared \
     rule cuts it in sequence slices, which this engine runs no slice program for: a tensor group's cache is never \
     whole on a rank";

/// **Why a group of `ranks` is refused rather than served with a rank holding its attention or cache whole** (the
/// owner's rule: a tensor group's key/value cache is always split over its cards). `None` where every layer is cut by
/// key heads (or, for a shape of no layer kinds, as a grid), and on one card. Every other layout is refused by name, at placement and at the cut:
///
/// - a shape no split program is emitted for, a share count, a grid of the dense or routed engine, a grid over the FP8
///   cache, a grid the slices cannot form or merge, and the narrow cache (its readers have no split form);
/// - a diagnostic road that keeps the attention whole (no served start reaches one).
///
/// A shape of layer kinds whose cards cannot cut a layer by key heads (Gemma 4 E2B's one key head a kind) is cut in
/// sequence slices, which hold no key head whole: an engine that runs no slice program for it refuses it by name at its
/// own cut ([`SEQUENCE_SLICES_REFUSED`]).
#[must_use]
pub fn whole_cache_refusal(
    shape: &ShapeFacts,
    ranks: usize,
    inputs: AttentionInputs,
) -> Option<String> {
    if ranks < 2 {
        return None;
    }
    let never = "a tensor group's cache is never whole on a rank";
    if shape.layer_kinds.is_some() {
        for layer in 0..shape.layers {
            match layer_attention_split(shape, layer, ranks, inputs) {
                AttentionSplit::KeyHeads(_) => {}
                // (a grid holds no key head whole: each card its every `s`-th block; an engine with no slice program
                // for the layer refuses it by name at its own cut)
                AttentionSplit::Grid(_) => {}
                AttentionSplit::Whole(why) => {
                    return Some(format!(
                        "layer {layer}'s attention would stay whole on every card of {ranks} ({}): {never}",
                        why.reason()
                    ));
                }
            }
        }
        return None;
    }
    match attention_split(shape, ranks, inputs) {
        AttentionSplit::Whole(WholeAttention::OneCard) => None,
        AttentionSplit::Whole(why) => Some(format!(
            "a group of {ranks} would hold the attention of {} query heads over {} key heads of {} whole on every \
             card ({}): {never}",
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            why.reason()
        )),
        _ => None,
    }
}

/// **The key heads each card of a group of `ranks` caches**, in rank order: its share where the
/// attention splits by key heads, its key-head group's on a grid, every key head where it stays
/// whole ([`attention_split`]). What a card's cache row is (`key heads × head_dim` elements), on
/// the host and in the backend.
#[must_use]
pub fn cache_key_heads(shape: &ShapeFacts, ranks: usize, inputs: AttentionInputs) -> Vec<usize> {
    attention_split(shape, ranks, inputs).cache_key_heads(ranks, shape.kv_heads)
}

/// **The sequence slices each card's cache is one of**, in rank order (ADR-0049 slice S24-8): a
/// card of a grid holds every `s`-th block of a seat, so a block of the group's pool costs it
/// `1/s` of a block of its row; one everywhere else.
#[must_use]
pub fn cache_slices(shape: &ShapeFacts, ranks: usize, inputs: AttentionInputs) -> Vec<usize> {
    match attention_split(shape, ranks, inputs) {
        AttentionSplit::Grid(places) => places.iter().map(|place| place.slices).collect(),
        _ => vec![1; ranks.max(1)],
    }
}

/// **The key heads the busiest card of a group of `ranks` caches**: what a block of the group's
/// one pool costs the card that holds the most of it, with [`busiest_cache_slices`].
#[must_use]
pub fn busiest_cache_key_heads(shape: &ShapeFacts, ranks: usize, inputs: AttentionInputs) -> usize {
    busiest_cache_share(shape, ranks, inputs).0
}

/// **The busiest card's cache share as `(key heads, slices)`**: the card whose `key heads /
/// slices` is the most — the key heads its row holds and the slices it holds one of — which is
/// what a block of the group's one pool costs it (a grid's cards all hold the same).
#[must_use]
pub fn busiest_cache_share(
    shape: &ShapeFacts,
    ranks: usize,
    inputs: AttentionInputs,
) -> (usize, usize) {
    cache_key_heads(shape, ranks, inputs)
        .into_iter()
        .zip(cache_slices(shape, ranks, inputs))
        // `a / s > b / t` as `a·t > b·s`; ties keep the first
        .reduce(|most, card| {
            if card.0 * most.1 > most.0 * card.1 {
                card
            } else {
                most
            }
        })
        .unwrap_or((shape.kv_heads, 1))
}

/// **What one block of a group's one pool costs a card that caches `keys` of `kv_heads` key heads
/// and holds one of `slices` sequence slices** (ABI 23 group 25's `cache_bytes_per_block`): the
/// whole block of one card — every key head, key and value halves together — over the key heads it
/// does not cache and the slices it does not hold, rounded up so a card is never charged less than
/// it holds. A block is linear in its key heads (a row of `key heads × head_dim` elements, and an
/// FP8 row's one scale a key head), and a grid's card holds one block of every `s`.
#[must_use]
pub fn rank_block_bytes(whole_block: u64, kv_heads: usize, keys: usize, slices: usize) -> u64 {
    let denominator = kv_heads.max(1) as u128 * slices.max(1) as u128;
    u64::try_from((u128::from(whole_block) * keys as u128).div_ceil(denominator))
        .unwrap_or(u64::MAX)
}

/// **How a group of `ranks` lays out layer `layer`'s attention** (ADR-0049 amendments of 2026-12-06 and 2026-12-12, a
/// layer's own cut): the group rule [`attention_split`] for a shape of one kind; for a shape that names layer kinds
/// ([`ShapeFacts::layer_kinds`]), the layer's own kind cut **by key heads where the cards divide them** (each card an
/// equal share of the key heads and the query heads that read them) and **in sequence slices otherwise**: the grid of
/// `g = gcd(N, key heads)` key-head groups by `s = N / g` slices ([`grid_places`]), each card caching its group's key
/// heads for every `s`-th block of a seat, attending its group's query heads over them, and projecting its share of
/// them once their slices' records are combined ([`crate::partition::combine_slice_records`]): no key head's cache is
/// whole on two cards. Whole on one card, over the narrow cache and under a diagnostic that keeps the attention whole;
/// by name where no grid forms (slices past [`GRID_MERGE_SLICES`], a slice that would project no unit of the output).
/// A shared layer is cut as the layer whose cache it reads (they are of one kind). Which engine runs the cut is the
/// engine's to answer: every road that has no program for a form refuses it by name.
#[must_use]
pub fn layer_attention_split(
    shape: &ShapeFacts,
    layer: usize,
    ranks: usize,
    inputs: AttentionInputs,
) -> AttentionSplit {
    if shape.layer_kinds.is_none() {
        return attention_split(shape, ranks, inputs);
    }
    let whole = AttentionSplit::Whole;
    if ranks < 2 {
        return whole(WholeAttention::OneCard);
    }
    let own = shape.of_layer(layer);
    if own.kv_heads == 0 || own.head_dim == 0 || !own.query_heads.is_multiple_of(own.kv_heads) {
        return whole(WholeAttention::Shape);
    }
    if inputs.narrow_cache {
        return whole(WholeAttention::NarrowCache);
    }
    if inputs.replicated || inputs.vector_attention || inputs.one_kv_head {
        return whole(WholeAttention::Diagnostic);
    }
    // **each kind by its own rule** (ADR-0049 amendment of 2026-12-12, decision 1 as amended on 2026-12-12 for a pair
    // whose kinds split differently): a layer whose key heads the cards divide is cut by key heads, each card caching
    // its heads for every position of the group table's blocks of `16·s` positions; a layer whose key heads they do
    // not divide is cut in the `s` sequence slices of that one table. No key head's cache is whole on two cards either
    // way.
    let slices = layered_slices(shape, ranks);
    if slices == 1 || own.kv_heads.is_multiple_of(ranks) {
        return key_head_shares(own.query_heads, own.kv_heads, ranks)
            .map_or(whole(WholeAttention::Shape), AttentionSplit::KeyHeads);
    }
    if slices > GRID_MERGE_SLICES {
        return whole(WholeAttention::GridMerge);
    }
    let Ok(places) = grid_places(own.query_heads, own.kv_heads, own.head_dim, ranks, slices) else {
        return whole(WholeAttention::GridSlices);
    };
    if places.iter().any(|place| place.output.is_empty()) {
        return whole(WholeAttention::GridOutput);
    }
    AttentionSplit::Grid(places)
}

/// **The sequence slices of a layered shape's group of `ranks`** (ADR-0049 amendment of 2026-12-12, decision 1):
/// `s = N / G`, `G = gcd(N, every layer's key heads)`, one for every layer, since the group's pool has one table and one
/// block. One where the cards divide every layer's key heads (the key-head split), and on one card; one for a shape of
/// no layer kinds (its own rule, [`attention_split`]).
#[must_use]
pub fn layered_slices(shape: &ShapeFacts, ranks: usize) -> usize {
    if shape.layer_kinds.is_none() || ranks < 2 {
        return 1;
    }
    let common = (0..shape.layers).fold(ranks, |common, layer| {
        crate::partition::gcd(common, shape.of_layer(layer).kv_heads.max(1))
    });
    ranks / common.max(1)
}

/// **The positions of a block of a layered shape's group table** (ADR-0049 amendment of 2026-12-12, decision 1):
/// [`GRID_BLOCK_POSITIONS`] times [`layered_slices`], so block `i` of a seat holds positions `16·(c + i·s)` to
/// `16·(c + i·s) + 15` on slice `c` and every card stores exactly its own sixteen rows of every block: its pool is
/// `1/s` of one card's, the table, the lanes and the rings the host's. Sixteen where nothing is sliced.
#[must_use]
pub fn layered_block_positions(shape: &ShapeFacts, ranks: usize) -> usize {
    crate::partition::GRID_BLOCK_POSITIONS * layered_slices(shape, ranks)
}

/// **The sequence slices each card's cache of layer `layer` is one of**, in rank order ([`layer_attention_split`]): its
/// grid place's where the layer is cut in sequence slices, one otherwise. A card's share of a block of the group's pool
/// in that layer is `1/s` of a block of its row ([`rank_block_bytes`]).
#[must_use]
pub fn layer_cache_slices(
    shape: &ShapeFacts,
    layer: usize,
    ranks: usize,
    inputs: AttentionInputs,
) -> Vec<usize> {
    layer_attention_split(shape, layer, ranks, inputs).cache_slices(ranks)
}

/// **The key heads each card caches of layer `layer`**, in rank order ([`layer_attention_split`]): none for a shared
/// layer (it reads an earlier layer's cache, [`ShapeFacts::caches`]); its share's or its grid group's otherwise (the
/// latter for its own slice's blocks, [`layer_cache_slices`]), every key head of its kind where the attention stays
/// whole.
#[must_use]
pub fn layer_cache_key_heads(
    shape: &ShapeFacts,
    layer: usize,
    ranks: usize,
    inputs: AttentionInputs,
) -> Vec<usize> {
    if !shape.caches(layer) {
        return vec![0; ranks.max(1)];
    }
    layer_attention_split(shape, layer, ranks, inputs)
        .cache_key_heads(ranks, shape.of_layer(layer).kv_heads)
}

/// **Why a rank of a layered cut cannot be stated** ([`layered_rank_heads`], [`layered_rank_shape`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankCutRefusal {
    /// The shape states no layer kinds.
    NoLayerKinds,
    /// A rank past its group.
    PastGroup,
    /// A layer the rule keeps whole in a group.
    WholeLayer,
    /// **A layer the rule cuts in sequence slices** (ADR-0049 amendment of 2026-12-12) on an engine that runs no slice
    /// program for it: refused by name at that engine's cut.
    SequenceSlices,
    /// A share whose query heads are not whole groups of the several key heads they read.
    Unaligned,
    /// A rank whose query heads differ between the layers of one kind (a kind's layers run one program).
    QueryHeadsDiffer,
    /// A rank that holds different key heads of the layers of one attention kind.
    KindKeyHeadsDiffer,
    /// A rank's layout the shape's rules do not admit.
    Layout,
}

impl RankCutRefusal {
    /// The refusal's words, as the backends name it.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::NoLayerKinds => "a Gemma 4 shape that states no layer kinds",
            Self::PastGroup => "a Gemma 4 rank past its group",
            Self::WholeLayer => "a Gemma 4 group a layer of which the residency rule keeps whole",
            Self::SequenceSlices => SEQUENCE_SLICES_REFUSED,
            Self::Unaligned => {
                "a Gemma 4 rank whose query heads are not whole groups of the key heads they read"
            }
            Self::QueryHeadsDiffer => {
                "a Gemma 4 rank whose query heads differ between the layers of one kind"
            }
            Self::KindKeyHeadsDiffer => {
                "a Gemma 4 rank that holds different key heads of one attention kind"
            }
            Self::Layout => "a Gemma 4 rank's layout",
        }
    }
}

impl std::fmt::Display for RankCutRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.reason())
    }
}

impl std::error::Error for RankCutRefusal {}

/// **Rank `rank`'s heads of every layer of a layered shape (`facts`, Gemma 4's) in a group of `ranks`**: each layer's
/// own cut ([`layer_attention_split`] with no input keeping the attention whole, the cut `ShardModel::split_runs` reads a
/// rank's runs by), its query heads and the key heads they read. One card is every layer's every head. The one rule both
/// backends cut a rank's programs and pool by, and the host counts a group's seats by.
///
/// # Errors
///
/// A shape of no layer kinds, a rank past its group, a layer the rule keeps whole, a share that is not whole key-head
/// groups and reads several key heads (the tiled attention maps a local query head to its local key head by the share's
/// own group), or query heads that differ between layers.
pub fn layered_rank_heads(
    facts: &ShapeFacts,
    rank: usize,
    ranks: usize,
) -> Result<Vec<AttentionShare>, RankCutRefusal> {
    if facts.layer_kinds.is_none() {
        return Err(RankCutRefusal::NoLayerKinds);
    }
    let heads = layered_rank_places(facts, rank, ranks)?
        .into_iter()
        .map(|place| AttentionShare {
            query: place.query,
            key: place.key,
        })
        .collect::<Vec<_>>();
    let aligned = heads.iter().enumerate().all(|(layer, share)| {
        let group = facts.query_heads / facts.of_layer(layer).kv_heads.max(1);
        share.key.len() == 1
            || (share.query.start.is_multiple_of(group) && share.query.end.is_multiple_of(group))
    });
    if !aligned {
        return Err(RankCutRefusal::Unaligned);
    }
    // (one count a kind: a kind's layers run one program; the kinds may differ where one is cut by key heads and the other
    // in sequence slices, the rank's block stating its widest, `layered_rank_shape`)
    let windowed = |layer: usize| {
        facts
            .layer_kinds
            .as_ref()
            .is_some_and(|layout| layout.is_windowed(layer))
    };
    let kind_heads = |kind: bool| {
        heads
            .iter()
            .enumerate()
            .filter(move |(layer, _)| windowed(*layer) == kind)
            .map(|(_, share)| share.query.len())
    };
    if [true, false]
        .into_iter()
        .any(|kind| kind_heads(kind).min() != kind_heads(kind).max())
    {
        return Err(RankCutRefusal::QueryHeadsDiffer);
    }
    Ok(heads)
}

/// **Rank `rank`'s place in every layer of a layered shape (`facts`) in a group of `ranks`**: each layer's own cut, as
/// [`layered_rank_heads`] reads it, with the query heads whose output columns the rank projects and its sequence slice
/// (ADR-0049 amendment of 2026-12-12): a layer cut by key heads projects its own query heads and holds every position
/// (slice zero of one); a layer cut in sequence slices is the rank's grid place ([`crate::partition::grid_places`]),
/// its group's query and key heads over its every `s`-th block, projecting its share of the group's heads once its
/// slices' records are combined. One card is every layer's every head.
///
/// # Errors
///
/// A rank past its group, or a layer the rule keeps whole.
pub fn layered_rank_places(
    facts: &ShapeFacts,
    rank: usize,
    ranks: usize,
) -> Result<Vec<crate::partition::AttentionPlace>, RankCutRefusal> {
    (0..facts.layers)
        .map(|layer| {
            let own = facts.of_layer(layer);
            if ranks < 2 {
                return Ok(crate::partition::AttentionPlace {
                    query: 0..facts.query_heads,
                    key: 0..own.kv_heads,
                    output: 0..facts.query_heads,
                    slice: 0,
                    slices: 1,
                    group: 0..1,
                });
            }
            match layer_attention_split(facts, layer, ranks, AttentionInputs::default()) {
                AttentionSplit::KeyHeads(shares) => shares
                    .into_iter()
                    .nth(rank)
                    .map(|share| crate::partition::AttentionPlace {
                        output: share.query.clone(),
                        query: share.query,
                        key: share.key,
                        slice: 0,
                        slices: 1,
                        group: rank..rank + 1,
                    })
                    .ok_or(RankCutRefusal::PastGroup),
                AttentionSplit::Grid(places) => places
                    .into_iter()
                    .nth(rank)
                    .ok_or(RankCutRefusal::PastGroup),
                AttentionSplit::Whole(_) => Err(RankCutRefusal::WholeLayer),
            }
        })
        .collect()
}

/// **A rank's shape, of `heads` ([`layered_rank_heads`]) of the layered `shape`**: its share's query heads and, each
/// attention kind, its share's key heads, every other figure the model's. Its pool's rows are `KvRows::of` it (a rank's
/// row is its widest owning layer's), so its lanes may group otherwise than the model's.
///
/// # Errors
///
/// A shape of no layer kinds, a kind whose layers the rank holds different key heads of, or a layout the rules refuse.
pub fn layered_rank_shape(
    shape: &tenta_core_types::ModelShape,
    heads: &[AttentionShare],
) -> Result<tenta_core_types::ModelShape, RankCutRefusal> {
    let layout = shape.kv_layout.ok_or(RankCutRefusal::NoLayerKinds)?;
    let share = |windowed: bool,
                 kind: tenta_core_types::AttentionWidths|
     -> Result<tenta_core_types::AttentionWidths, RankCutRefusal> {
        let mut keys = heads
            .iter()
            .enumerate()
            .filter(|(layer, _)| layout.is_windowed(*layer) == windowed)
            .map(|(_, share)| share.key.len());
        let first = keys
            .next()
            .unwrap_or(kind.kv_elements / kind.head_dim.max(1));
        if keys.any(|count| count != first) {
            return Err(RankCutRefusal::KindKeyHeadsDiffer);
        }
        Ok(tenta_core_types::AttentionWidths {
            kv_elements: first * kind.head_dim,
            ..kind
        })
    };
    let windowed: Vec<bool> = (0..layout.layers())
        .map(|layer| layout.is_windowed(layer))
        .collect();
    let kv_layout = tenta_core_types::KvLayout::new(
        &windowed,
        layout.owning_layers(),
        share(true, layout.windowed_kind())?,
        share(false, layout.full_kind())?,
    )
    .ok_or(RankCutRefusal::Layout)?;
    // the widest kind's figures beside the layout, as ABI 75 holds them (`KvLayout::widest`)
    let (kv_heads, head_dim) = kv_layout.widest();
    Ok(tenta_core_types::ModelShape {
        query_heads: heads
            .iter()
            .map(|share| share.query.len())
            .max()
            .unwrap_or(shape.query_heads),
        kv_heads,
        head_dim,
        kv_elements: kv_heads * head_dim,
        kv_layout: Some(kv_layout),
        ..*shape
    })
}

/// **The shape whose rows lay rank `rank`'s pool** in a group of `ranks` of the layered `shape` (ADR-0049 amendment of
/// 2026-12-12, each kind by its own rule), the one rule the host's count of a group's lanes and a backend's pool read.
/// **A group cut in sequence slices** ([`layered_slices`] past one: the group's table holds `16 · s` positions a block)
/// lays a rank's pool by its key-head group's shape, every layer's query and key heads over the `G = N / s` key-head
/// groups, group `rank / s`'s (`partition::grid_places`): so the pool a rank lays is the pool the host prices
/// ([`layer_cache_key_heads`] over `1/s` of the blocks, its group's heads of every layer). Where `G` is one (E2B, the
/// 12B) that is the model's own shape, as it always was: a sliced group's pool is the uniform cut's (its rows, lanes and
/// slots), a lane cut by key heads reading each of its layers at `1/s` of the place in `s` tiles of a row. Where `G` is
/// two (Muse Glimmer 30B on four cards, ADR-0049 amendment of 2026-12-19) a rank's row holds its group's one key head,
/// a quarter of one card's bytes over a block of the table. **A group cut by key heads alone** lays it by the rank's own
/// shape ([`layered_rank_shape`]); one card by the model's own.
///
/// # Errors
///
/// A rank past its group, or what [`layered_rank_heads`] and [`layered_rank_shape`] refuse.
pub fn layered_pool_shape(
    shape: &tenta_core_types::ModelShape,
    rank: usize,
    ranks: usize,
) -> Result<tenta_core_types::ModelShape, RankCutRefusal> {
    let facts = ShapeFacts::of_dense(shape);
    let slices = layered_slices(&facts, ranks);
    if ranks < 2 || slices == ranks {
        return Ok(*shape);
    }
    if slices > 1 {
        if rank >= ranks {
            return Err(RankCutRefusal::PastGroup);
        }
        let (groups, group) = (ranks / slices, rank / slices);
        let heads = (0..facts.layers)
            .map(|layer| {
                // (`layered_slices` divides every layer's key heads by the groups)
                let keys = facts.of_layer(layer).kv_heads / groups;
                let per_key = facts.query_heads / facts.of_layer(layer).kv_heads.max(1);
                let key = group * keys..(group + 1) * keys;
                AttentionShare {
                    query: key.start * per_key..key.end * per_key,
                    key,
                }
            })
            .collect::<Vec<_>>();
        return layered_rank_shape(shape, &heads);
    }
    layered_rank_heads(&facts, rank, ranks).and_then(|heads| layered_rank_shape(shape, &heads))
}

/// **Whether a key-head split's output projection is split by its contraction, for a shape of one kind** (ADR-0049
/// slice S24-7): past a pair each card projects its own heads' columns of the attended row into a partial
/// that is all-reduced by the rank tree, as a feed-forward's down projection is; a pair gathers the
/// attended rows whole on both cards and projects them whole, as it always did (its bits are one
/// card's). Asked only through [`layered_output_splits`], which reads the shape.
const fn attention_output_splits(ranks: usize) -> bool {
    ranks > 2
}

/// **Whether a layered cut's output projection is split by its contraction** (ADR-0049 amendment of 2026-12-06,
/// design 1 of (b)): a shape that names layer kinds (Gemma 4) has one road at every group size, a pair included: each
/// card projects its own query heads' columns of its attended rows into a partial the group all-reduces, so no pair
/// gathers its attended rows (a pair's sum is not one card's bits there; its bar is the oracle's bound and solo
/// against batch). A shape of one kind keeps its pair whole and splits past it. **The one answer**: every caller, the
/// residency's runs, [`AttentionSplit::output_splits`] and a backend's engines, asks this.
#[must_use]
pub const fn layered_output_splits(shape: &ShapeFacts, ranks: usize) -> bool {
    if shape.layer_kinds.is_some() {
        ranks > 1
    } else {
        attention_output_splits(ranks)
    }
}

impl ShapeFacts {
    /// **The dense engine's figures of `shape`**, its layer kinds (Gemma 4's) with them: what a layered cut
    /// ([`layered_rank_heads`]) reads.
    #[must_use]
    pub const fn of_dense(shape: &tenta_core_types::ModelShape) -> Self {
        Self {
            engine: ShardEngine::Dense,
            layers: shape.layers,
            query_heads: shape.query_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            recurrence: None,
            layer_kinds: shape.kv_layout,
        }
    }

    /// **The shape figures the residency rule reads, off the ABI's shape**, run by `engine` (the
    /// manifest's schedule class, [`ShardEngine::of_schedule_class`]), and **by the dense engine
    /// wherever the shape states its layer kinds** (`layout_present == 1`, ABI 75: Gemma 4, whose
    /// program is the dense engine's though its manifest's class reads the hybrid one; the
    /// coordinator, 2026-12-06).
    ///
    /// # Errors
    ///
    /// A figure past the host's word.
    pub fn of_abi(
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        engine: ShardEngine,
    ) -> TensorParallelResult<Self> {
        let word = |value: u64| {
            usize::try_from(value).map_err(|_| TensorParallelError::Overflow {
                what: "a shape figure",
            })
        };
        let engine = if shape.kv_layout.layout_present == 1 {
            ShardEngine::Dense
        } else {
            engine
        };
        Ok(Self {
            engine,
            layers: word(shape.layers)?,
            query_heads: word(shape.query_heads)?,
            kv_heads: word(shape.kv_heads)?,
            head_dim: word(shape.head_dim)?,
            layer_kinds: shape.kv_layout.layout(shape.layers),
            recurrence: if shape.recurrence_present != 0 {
                Some(RecurrenceFacts {
                    value_heads: word(shape.recurrence_value_heads)?,
                    key_heads: word(shape.recurrence_key_heads)?,
                    state: word(shape.recurrence_state)?,
                })
            } else {
                None
            },
        })
    }
}

/// **An MLX release's affine plane at its own columns** (the release door's ADR-0016 amendment of 2026-12-07, its note of
/// 2026-12-11): the manifest states an affine source's code words (`columns · bits / 32` a row), so its columns are
/// `columns`, the width the model's other planes give it (never the plane's bytes: one length is several settings', a
/// 4-bit group-64 row of `C` columns a 2-bit group-128 row of `2C`), and the columns fix its bits, `32 · words /
/// columns`, held to the plane's bytes: an MLX group of those bits lays `rows × columns` out in exactly its length.
/// Any other plane is answered as it is.
///
/// # Errors
///
/// An affine plane whose bytes no MLX setting of those columns lays out.
fn affine_columns(
    tensor: ShardTensor,
    affine: bool,
    columns: usize,
) -> TensorParallelResult<ShardTensor> {
    if !affine {
        return Ok(tensor);
    }
    let words = tensor.columns;
    let laid = |bits: u32| {
        tenta_execution_artifact::AFFINE_GROUPS.iter().any(|group| {
            tenta_execution_artifact::AffineResident::new(bits, *group)
                .and_then(|layout| layout.tensor_bytes(tensor.rows, columns))
                .is_ok_and(|bytes| bytes as u64 == tensor.length)
        })
    };
    let bits = (columns > 0 && (words * 32).is_multiple_of(columns))
        .then(|| u32::try_from(words * 32 / columns).ok())
        .flatten();
    match bits {
        Some(bits) if laid(bits) => Ok(ShardTensor { columns, ..tensor }),
        _ => Err(refused(format!(
            "an affine plane of {words} code words a row at {} is not {} rows of {columns} columns in any MLX setting",
            tensor.offset, tensor.rows
        ))),
    }
}

/// **A routed stream's joined recurrent projection `[q k v | z]` cut into its two planes** (ADR-0068): the
/// projection's rows (two key-head groups and the value heads, each of the state's width) and the gate's (the value
/// heads'), each a run of the plane's rows, as the engine reads them apart.
///
/// # Errors
///
/// A shape with no recurrence, or a plane whose rows are not the two together.
fn joined_qkv_gate(
    joined: &ShardTensor,
    shape: &ShapeFacts,
) -> TensorParallelResult<(ShardTensor, ShardTensor)> {
    let Some(facts) = shape.recurrence else {
        return Err(refused(
            "a joined recurrent projection in a shape with no recurrence".to_owned(),
        ));
    };
    let qkv_rows = (2 * facts.key_heads + facts.value_heads) * facts.state;
    let gate_rows = facts.value_heads * facts.state;
    if joined.rows != qkv_rows + gate_rows || !joined.length.is_multiple_of(joined.rows as u64) {
        return Err(refused(format!(
            "a joined recurrent projection of {} rows is not {qkv_rows} projection rows and {gate_rows} gate rows",
            joined.rows
        )));
    }
    let row_bytes = joined.length / joined.rows as u64;
    let qkv = ShardTensor {
        length: row_bytes * qkv_rows as u64,
        rows: qkv_rows,
        ..*joined
    };
    let gate = ShardTensor {
        offset: joined.offset + qkv.length,
        length: row_bytes * gate_rows as u64,
        rows: gate_rows,
        ..*joined
    };
    Ok((qkv, gate))
}

impl ShardModel {
    /// **The model a manifest describes**: per layer, the `blk.N.` tensors a split cuts, by their
    /// GGUF names, at their arena offsets and lengths, with their stored rows and columns
    /// (`ne1`, `ne0`) and encoding. The arena is the extent of the weights tensors.
    ///
    /// # Errors
    ///
    /// A schedule class with no engine, a layer with no feed-forward, or a split tensor that is
    /// not two-dimensional.
    pub fn of_manifest(
        manifest: &tenta_execution_artifact::ExecutionManifest,
        shape: &ShapeFacts,
    ) -> TensorParallelResult<Self> {
        // (a shape of layer kinds is the dense engine's whatever its class reads, [`ShapeFacts::of_abi`])
        let engine = match shape.layer_kinds {
            Some(_) => ShardEngine::Dense,
            None => ShardEngine::of_schedule_class(manifest.schedule_class)?,
        };
        let weights: Vec<&tenta_execution_artifact::ManifestTensorDescriptor> = manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == tenta_execution_artifact::COMPONENT_WEIGHTS)
            .collect();
        Self::of_weights(engine, &weights, shape)
    }

    /// [`Self::of_manifest`] over the manifest's weights tensors, for `engine`.
    fn of_weights(
        engine: ShardEngine,
        weights: &[&tenta_execution_artifact::ManifestTensorDescriptor],
        shape: &ShapeFacts,
    ) -> TensorParallelResult<Self> {
        let arena_bytes = weights
            .iter()
            .map(|tensor| tensor.offset.saturating_add(tensor.length))
            .max()
            .unwrap_or(0);
        let by_name: std::collections::BTreeMap<
            &str,
            &tenta_execution_artifact::ManifestTensorDescriptor,
        > = weights
            .iter()
            .map(|tensor| (tensor.name.as_str(), *tensor))
            .collect();
        let tensor = |layer: usize, role: &str| -> TensorParallelResult<Option<ShardTensor>> {
            let Some(found) = by_name.get(format!("blk.{layer}.{role}.weight").as_str()) else {
                return Ok(None);
            };
            // an expert tensor (`_exps`, ADR-0049 amendment of 2026-12-07) is `[in, out, experts]`: its planes are
            // read one at a time ([`ShardLayer::experts`])
            let (columns, rows) = match found.dimensions.as_slice() {
                [columns, rows] => (columns, rows),
                [columns, rows, _] if role.ends_with("_exps") => (columns, rows),
                _ => {
                    return Err(refused(format!(
                        "tensor {} has {} dimensions and a split reads two",
                        found.name,
                        found.dimensions.len()
                    )));
                }
            };
            let word = |value: u64| {
                usize::try_from(value).map_err(|_| TensorParallelError::Overflow {
                    what: "a tensor's dimensions",
                })
            };
            Ok(Some(ShardTensor {
                offset: found.offset,
                length: found.length,
                rows: word(*rows)?,
                columns: word(*columns)?,
                class: PlaneClass::of_encoding(found.encoding),
                interleaved: PlaneClass::interleaves(found.encoding),
            }))
        };
        // the experts of a routed layer, off its gate tensor's third dimension; `None` for a dense layer
        let expert_count = |layer: usize| -> TensorParallelResult<Option<usize>> {
            let Some(found) = by_name.get(format!("blk.{layer}.ffn_gate_exps.weight").as_str())
            else {
                return Ok(None);
            };
            match found.dimensions.as_slice() {
                [_, _, experts] if *experts > 0 => {
                    usize::try_from(*experts)
                        .map(Some)
                        .map_err(|_| TensorParallelError::Overflow {
                            what: "an expert count",
                        })
                }
                _ => Err(refused(format!(
                    "expert tensor {} is not [in, out, experts]",
                    found.name
                ))),
            }
        };
        let layers = (0..shape.layers)
            .map(|layer| {
                let feed = |role: &str| {
                    tensor(layer, role)?.ok_or_else(|| {
                        refused(format!("layer {layer} names no {role} for a split to cut"))
                    })
                };
                // **a routed layer's feed-forward is its expert tensors** (ADR-0049 amendment of 2026-12-07)
                let (ffn_gate, ffn_up, ffn_down, experts) = match expert_count(layer)? {
                    Some(experts) => (
                        feed("ffn_gate_exps")?,
                        feed("ffn_up_exps")?,
                        feed("ffn_down_exps")?,
                        experts,
                    ),
                    None => (feed("ffn_gate")?, feed("ffn_up")?, feed("ffn_down")?, 1),
                };
                // (an MLX release's affine plane states its code words' columns: its own are the model's, the gate's
                // and the up's the down's rows, the down's the gate's rows)
                let affine = |role: &str| {
                    by_name
                        .get(format!("blk.{layer}.{role}.weight").as_str())
                        .is_some_and(|found| {
                            found.encoding == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
                        })
                };
                let hidden = ffn_down.rows;
                // (the output's contraction is the layer's heads by its own head width, from the shape: a gated query
                // projection's rows are twice it)
                let attended = shape.query_heads * shape.of_layer(layer).head_dim;
                let (ffn_gate, ffn_up, ffn_down) = (
                    affine_columns(ffn_gate, affine("ffn_gate"), hidden)?,
                    affine_columns(ffn_up, affine("ffn_up"), hidden)?,
                    affine_columns(ffn_down, affine("ffn_down"), ffn_gate.rows)?,
                );
                let (qkv, gate) = match (
                    tensor(layer, "attn_qkv")?,
                    tensor(layer, "attn_gate")?,
                    tensor(layer, "attn_qkv_gate")?,
                ) {
                    // **a routed stream's recurrence joins its projection and gate in one plane** (`[q k v | z]`,
                    // ADR-0068): its two row ranges, as the engine reads them apart
                    (None, None, Some(joined)) => {
                        let (qkv, gate) = joined_qkv_gate(&joined, shape)?;
                        (Some(qkv), Some(gate))
                    }
                    (qkv, gate, _) => (qkv, gate),
                };
                let shared = match (
                    tensor(layer, "ffn_gate_shexp")?,
                    tensor(layer, "ffn_up_shexp")?,
                    tensor(layer, "ffn_down_shexp")?,
                ) {
                    (Some(gate), Some(up), Some(down)) => Some([gate, up, down]),
                    (None, None, None) => None,
                    _ => {
                        return Err(refused(format!(
                            "layer {layer} names some of its shared expert's planes but not all three"
                        )));
                    }
                };
                // **a gated attention's output gate** (`attn_gate` beside `attn_q`, with no `attn_qkv` and no `ssm_out`):
                // the attention's, never a recurrence's
                let out = tensor(layer, "ssm_out")?;
                let (gate, attention_gate) = match (qkv, gate, out) {
                    (None, Some(gate), None)
                        if by_name.contains_key(format!("blk.{layer}.attn_q.weight").as_str()) =>
                    {
                        (None, Some(affine_columns(gate, affine("attn_gate"), hidden)?))
                    }
                    (_, gate, _) => (gate, None),
                };
                let (mixer, partial_mixer) = match (qkv, gate, out) {
                    (Some(qkv), Some(gate), Some(out)) => {
                        (Some(ShardMixer { qkv, gate, out }), false)
                    }
                    (None, None, None) => (None, false),
                    _ => (None, true),
                };
                let attention = match (
                    tensor(layer, "attn_q")?,
                    tensor(layer, "attn_k")?,
                    tensor(layer, "attn_v")?,
                ) {
                    (Some(query), Some(key), Some(value)) => Some(ShardAttention {
                        query: affine_columns(query, affine("attn_q"), hidden)?,
                        key: Some(affine_columns(key, affine("attn_k"), hidden)?),
                        value: Some(affine_columns(value, affine("attn_v"), hidden)?),
                        output: tensor(layer, "attn_output")?
                            .map(|output| affine_columns(output, affine("attn_output"), attended))
                            .transpose()?,
                        gate: attention_gate,
                    }),
                    // **a shape of layer kinds**: a shared layer projects no keys or values, a layer whose values
                    // are its keys no values; a layer that caches projects its keys
                    (Some(query), key, value) if shape.layer_kinds.is_some() => {
                        if shape.caches(layer) && key.is_none() {
                            return Err(refused(format!(
                                "layer {layer} caches its keys and values and names no attn_k for a split to cut"
                            )));
                        }
                        Some(ShardAttention {
                            query: affine_columns(query, affine("attn_q"), hidden)?,
                            key: key
                                .map(|key| affine_columns(key, affine("attn_k"), hidden))
                                .transpose()?,
                            value: value
                                .map(|value| affine_columns(value, affine("attn_v"), hidden))
                                .transpose()?,
                            output: tensor(layer, "attn_output")?
                                .map(|output| affine_columns(output, affine("attn_output"), attended))
                                .transpose()?,
                            gate: attention_gate,
                        })
                    }
                    _ => None,
                };
                Ok(ShardLayer {
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    experts,
                    mixer,
                    partial_mixer,
                    attention,
                    shared,
                })
            })
            .collect::<TensorParallelResult<Vec<_>>>()?;
        Ok(Self {
            engine,
            arena_bytes,
            layers,
            shape: ShapeFacts { engine, ..*shape },
        })
    }

    /// **The rows of `layer`'s shared expert rank `rank` of `ranks` computes** (a routed stream's, ADR-0068): its gate
    /// and up rows and, divided by 256, its contraction steps of the down product, in units of `lcm(row tile, 256)`
    /// rows as a feed-forward's. The shared expert's planes are the engine's `Q8_0` products as well as the routed
    /// experts' classes.
    ///
    /// # Errors
    ///
    /// A layer with no shared expert, planes whose widths disagree or whose units do not divide between the cards.
    pub fn shared_rows(
        &self,
        layer: &ShardLayer,
        rank: usize,
        ranks: usize,
    ) -> TensorParallelResult<Range<usize>> {
        let Some([gate, up, down]) = layer.shared.as_ref() else {
            return Err(refused("a layer with no shared expert".to_owned()));
        };
        if down.columns != gate.rows || up.rows != gate.rows {
            return Err(refused(
                "a shared expert whose down contraction is not its gate's width".to_owned(),
            ));
        }
        let shares = feed_forward_shares(gate.rows, gate.class.row_tile(), ranks)?;
        if !pair_runs_today(&shares) {
            return Err(refused(format!(
                "{} shared expert contraction blocks do not divide between {ranks} cards",
                gate.rows / STEP_COLUMNS
            )));
        }
        shares
            .get(rank)
            .cloned()
            .ok_or(TensorParallelError::RankOutsideGroup { rank, ranks })
    }

    /// **The rows of `layer`'s feed-forward rank `rank` of `ranks` computes**: its gate and up rows
    /// and, divided by 256, its contraction steps of the down product (rule 1 over units of
    /// `lcm(row tile, 256)` rows). A pair is refused an odd unit count, as it always was. The
    /// hybrid engine splits `Q4_K`, `Q6_K`, `Q8_0` (the reranker's), MXFP4, NVFP4 and FP8 planes; the dense engine splits a plane of any
    /// encoding its products read, in units of `lcm(32, 256)` rows.
    ///
    /// # Errors
    ///
    /// A hybrid plane the engine does not split, a down contraction that is not the gate's width,
    /// or a width the partition core refuses.
    pub fn feed_forward_rows(
        &self,
        layer: &ShardLayer,
        rank: usize,
        ranks: usize,
    ) -> TensorParallelResult<Range<usize>> {
        let tile = match self.engine {
            ShardEngine::Hybrid => {
                for plane in [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down] {
                    if !matches!(
                        plane.class,
                        PlaneClass::Q4
                            | PlaneClass::Q6
                            | PlaneClass::Q8
                            | PlaneClass::Mxfp4
                            | PlaneClass::Nvfp4
                            | PlaneClass::Fp8
                    ) {
                        return Err(refused(
                            "a tensor-parallel feed-forward plane is Q4_K, Q6_K, Q8_0, MXFP4, \
                             NVFP4 or FP8 channel"
                                .to_owned(),
                        ));
                    }
                }
                layer.ffn_gate.class.row_tile()
            }
            ShardEngine::Dense => GROUP_ROWS,
        };
        if layer.ffn_down.columns != layer.ffn_gate.rows || layer.ffn_up.rows != layer.ffn_gate.rows
        {
            return Err(refused(
                "a feed-forward whose down contraction is not its gate's width".to_owned(),
            ));
        }
        let shares = feed_forward_shares(layer.ffn_gate.rows, tile, ranks)?;
        if !pair_runs_today(&shares) {
            return Err(refused(format!(
                "{} contraction blocks do not divide between {ranks} cards",
                layer.ffn_gate.rows / STEP_COLUMNS
            )));
        }
        shares
            .get(rank)
            .cloned()
            .ok_or(TensorParallelError::RankOutsideGroup { rank, ranks })
    }

    /// **Rank `rank`'s value heads, when the recurrence splits by them**: rule 1 over units of
    /// value heads whose columns are whole steps (a pair's odd unit count keeps it whole), and only
    /// when every recurrent layer's `attn_qkv`, `attn_gate` and `ssm_out` are interleaved `Q8_0` or
    /// MXFP4 of the recurrence's rows and columns — all or none, since a layer that kept its mixer
    /// whole would read the state a card does not walk. `None` keeps the recurrence whole.
    #[must_use]
    pub fn recurrence_share(&self, rank: usize, ranks: usize) -> Option<RecurrenceShare> {
        if self.engine != ShardEngine::Hybrid {
            return None;
        }
        let recurrence = self.shape.recurrence?;
        let shares = recurrence_shares(
            recurrence.value_heads,
            recurrence.key_heads,
            recurrence.state,
            ranks,
        )
        .ok()?;
        let heads: Vec<Range<usize>> = shares.iter().map(|share| share.heads.clone()).collect();
        if !pair_runs_today(&heads) {
            return None;
        }
        let key = recurrence.key_heads * recurrence.state;
        let values = recurrence.value_heads * recurrence.state;
        let cuts = |tensor: &ShardTensor| {
            matches!(
                tensor.class,
                PlaneClass::Q8 | PlaneClass::Mxfp4 | PlaneClass::Fp8
            ) && tensor.interleaved
        };
        let share = shares.into_iter().nth(rank)?;
        let whole = (share.heads.len() * recurrence.state).is_multiple_of(STEP_COLUMNS);
        self.layers
            .iter()
            .all(|layer| match (&layer.mixer, layer.partial_mixer) {
                (None, false) => true,
                (Some(mixer), false) => {
                    [&mixer.qkv, &mixer.gate, &mixer.out].into_iter().all(cuts)
                        && mixer.qkv.rows == 2 * key + values
                        && mixer.gate.rows == values
                        && mixer.out.columns == values
                }
                (_, true) => false,
            })
            .then_some(share)
            .filter(|_| whole)
    }

    /// **The value heads of the recurrent state rank `rank` of `ranks` holds** (TF-P02-099): its
    /// own share where the recurrence splits by heads ([`Self::recurrence_share`]) — the delta rule
    /// walks those alone, so a byte of any other head would be stale and never read — and every
    /// value head where the recurrence stays whole. The rank's state, its verify shadow and its
    /// snapshot and swap pages are cut for these heads only. `None` for a model with no
    /// recurrence.
    #[must_use]
    pub fn held_state_heads(&self, rank: usize, ranks: usize) -> Option<Range<usize>> {
        let recurrence = self.shape.recurrence?;
        Some(
            self.recurrence_share(rank, ranks)
                .map_or(0..recurrence.value_heads, |share| share.heads),
        )
    }

    /// **The most value heads of the recurrent state any rank of `ranks` holds**
    /// ([`Self::held_state_heads`]): what the working set a group's rank opens is predicted at, so
    /// the busiest rank is charged what its cut allocates. `None` for a model with no recurrence.
    #[must_use]
    pub fn busiest_state_heads(&self, ranks: usize) -> Option<usize> {
        (0..ranks.max(1))
            .map(|rank| self.held_state_heads(rank, ranks).map(|heads| heads.len()))
            .max()
            .flatten()
    }

    /// **Rank `rank`'s attention place, when attention splits** (`cut`, the backend's cache split):
    /// its key heads by rule 1 and the query heads that read them (slice S24-7), or its grid place
    /// past the key heads or under `grid_slices` (slice S24-8).
    fn attention_place(
        &self,
        rank: usize,
        ranks: usize,
        cut: AttentionCut,
    ) -> TensorParallelResult<Option<AttentionPlace>> {
        let shape = &self.shape;
        // **a shape of layer kinds is cut layer by layer alone** (the a2 review's M1): the model-wide key-head split and
        // grid read its widest figures, which describe no layer
        if shape.layer_kinds.is_some()
            && matches!(cut, AttentionCut::Split | AttentionCut::Grid { .. })
        {
            return Err(refused(
                "a shape of two attention kinds is cut layer by layer (AttentionCut::Layered): its widest figures \
                 describe no layer for a model-wide split or grid"
                    .to_owned(),
            ));
        }
        let places = match cut {
            AttentionCut::Whole => return Ok(None),
            AttentionCut::Split => {
                attention_places(shape.query_heads, shape.kv_heads, shape.head_dim, ranks)?
            }
            AttentionCut::Grid { slices } => grid_places(
                shape.query_heads,
                shape.kv_heads,
                shape.head_dim,
                ranks,
                slices,
            )?,
            // a layered cut has no place of the model's: [`Self::split_runs`] asks each layer's
            AttentionCut::Layered => return Ok(None),
        };
        places
            .into_iter()
            .nth(rank)
            .map(Some)
            .ok_or(TensorParallelError::RankOutsideGroup { rank, ranks })
    }

    /// **Rank `rank`'s place in layer `layer`'s own cut** ([`layer_attention_split`] with no input keeping the attention
    /// whole): its key-head share, the query heads it projects the output of being its own, or its grid place; `None`
    /// where the layer's attention stays whole.
    fn layer_place(
        &self,
        layer: usize,
        rank: usize,
        ranks: usize,
    ) -> TensorParallelResult<Option<AttentionPlace>> {
        let shares =
            match layer_attention_split(&self.shape, layer, ranks, AttentionInputs::default()) {
                AttentionSplit::Whole(_) => return Ok(None),
                AttentionSplit::KeyHeads(shares) => shares,
                AttentionSplit::Grid(places) => {
                    return places
                        .into_iter()
                        .nth(rank)
                        .map(Some)
                        .ok_or(TensorParallelError::RankOutsideGroup { rank, ranks });
                }
            };
        let share = shares
            .into_iter()
            .nth(rank)
            .ok_or(TensorParallelError::RankOutsideGroup { rank, ranks })?;
        Ok(Some(AttentionPlace {
            output: share.query.clone(),
            query: share.query,
            key: share.key,
            slice: 0,
            slices: 1,
            group: rank..rank + 1,
        }))
    }

    /// **Every split tensor of the model and the runs of it rank `rank` of `ranks` keeps**, in arena
    /// order of the layers: the feed-forward of every layer, and the hybrid engine's recurrence and
    /// attention where they split.
    ///
    /// # Errors
    ///
    /// A feed-forward the group cannot split ([`Self::feed_forward_rows`]), a group the partition
    /// core refuses, or a split tensor that is not whole rows, groups or steps.
    pub fn split_runs(
        &self,
        rank: usize,
        ranks: usize,
        attention: impl Into<AttentionCut>,
    ) -> TensorParallelResult<Vec<SplitRuns>> {
        let mut runs = Vec::new();
        let recurrence = self.recurrence_share(rank, ranks);
        // both engines split attention by key heads where the group's cut does (the hybrid engine
        // since S24-7, the dense engine since S24-7b); the hybrid engine's grid past its key heads
        // (S24-8): its key-head group's rows, and its output share's steps
        let cut = attention.into();
        let output_splits = match cut {
            AttentionCut::Whole => false,
            AttentionCut::Split => {
                layered_output_splits(&self.shape, ranks) || ranks > self.shape.kv_heads
            }
            // a layer's own: at every size for a shape of layer kinds, past a pair for one of one kind
            AttentionCut::Layered => layered_output_splits(&self.shape, ranks),
            AttentionCut::Grid { .. } => true,
        };
        let attention = self.attention_place(rank, ranks, cut)?;
        // a split tensor's kept runs and the piece they pack into, `(rows, columns)` a plane
        let split = |tensor: &ShardTensor,
                     kept: Vec<(u64, u64)>,
                     (rows, columns): (usize, usize)|
         -> TensorParallelResult<SplitRuns> {
            Ok(SplitRuns {
                extent: (tensor.offset, tensor.end()?),
                kept,
                rows,
                columns,
            })
        };
        for (index, layer) in self.layers.iter().enumerate() {
            let rows = self.feed_forward_rows(layer, rank, ranks)?;
            let steps = rows.start / STEP_COLUMNS..rows.end / STEP_COLUMNS;
            // each expert plane's share, in plane order (one plane for a dense feed-forward)
            for (tensor, by_rows) in [
                (&layer.ffn_gate, true),
                (&layer.ffn_up, true),
                (&layer.ffn_down, false),
            ] {
                let mut kept = Vec::new();
                for plane in tensor.planes(layer.experts)? {
                    kept.extend(if by_rows {
                        plane.row_runs(std::slice::from_ref(&rows))?
                    } else {
                        plane.step_runs(&steps)?
                    });
                }
                let piece = if by_rows {
                    (rows.len(), tensor.columns)
                } else {
                    (tensor.rows, steps.len() * STEP_COLUMNS)
                };
                runs.push(split(tensor, kept, piece)?);
            }
            // a routed stream's shared expert, by its own width
            if let Some([gate, up, down]) = layer.shared.as_ref() {
                let rows = self.shared_rows(layer, rank, ranks)?;
                let steps = rows.start / STEP_COLUMNS..rows.end / STEP_COLUMNS;
                for tensor in [gate, up] {
                    runs.push(split(
                        tensor,
                        tensor.row_runs(std::slice::from_ref(&rows))?,
                        (rows.len(), tensor.columns),
                    )?);
                }
                runs.push(split(
                    down,
                    down.step_runs(&steps)?,
                    (down.rows, steps.len() * STEP_COLUMNS),
                )?);
            }
            if let (Some(share), Some(mixer), Some(facts)) = (
                recurrence.as_ref(),
                layer.mixer.as_ref(),
                self.shape.recurrence,
            ) {
                let state = facts.state;
                let key = facts.key_heads * state;
                let mine = share.heads.start * state..share.heads.end * state;
                runs.push(split(
                    &mixer.qkv,
                    mixer
                        .qkv
                        .row_runs(&[0..2 * key, 2 * key + mine.start..2 * key + mine.end])?,
                    (2 * key + mine.len(), mixer.qkv.columns),
                )?);
                runs.push(split(
                    &mixer.gate,
                    mixer.gate.row_runs(std::slice::from_ref(&mine))?,
                    (mine.len(), mixer.gate.columns),
                )?);
                runs.push(split(
                    &mixer.out,
                    mixer
                        .out
                        .step_runs(&(mine.start / STEP_COLUMNS..mine.end / STEP_COLUMNS))?,
                    (mixer.out.rows, mine.len()),
                )?);
            }
            // the layer's own place under a layered cut (its kind's heads and width), the model's otherwise
            let (place, own) = if cut == AttentionCut::Layered {
                (
                    self.layer_place(index, rank, ranks)?,
                    self.shape.of_layer(index),
                )
            } else {
                (attention.clone(), self.shape)
            };
            if let (Some(share), Some(planes)) = (place.as_ref(), layer.attention.as_ref()) {
                // **the routed engine's query and key stay whole** on every card: each is normed over the whole
                // projection before a head is turned, so a card projects both whole and keeps its own heads
                let routed = own.routed();
                // a hybrid query head's rows beside its gate's; a dense query head's are its own
                // (a shape of layer kinds is Gemma 4's, whose query heads have no gate on either engine)
                let query_rows = match self.engine {
                    // (the grouped plain attention's query heads have no gate)
                    ShardEngine::Hybrid
                        if self.shape.layer_kinds.is_none() && !self.shape.plain_grouped() =>
                    {
                        own.head_dim * 2
                    }
                    ShardEngine::Hybrid | ShardEngine::Dense => own.head_dim,
                };
                let kv_rows = own.head_dim;
                let queries = share.query.start * query_rows..share.query.end * query_rows;
                if !routed {
                    runs.push(split(
                        &planes.query,
                        planes.query.row_runs(std::slice::from_ref(&queries))?,
                        (queries.len(), planes.query.columns),
                    )?);
                }
                // a grid's key heads are a run of every card of its key-head group; a layer with no keys or values
                // of its own (a shared one, or values that are its keys) cuts none of the missing
                let keys = share.key.start * kv_rows..share.key.end * kv_rows;
                let keys_split = if routed { None } else { planes.key.as_ref() };
                for plane in [keys_split, planes.value.as_ref()].into_iter().flatten() {
                    runs.push(split(
                        plane,
                        plane.row_runs(std::slice::from_ref(&keys))?,
                        (keys.len(), plane.columns),
                    )?);
                }
                // past a pair (and on every grid), the output projection's steps over the columns
                // of the heads this card projects
                if output_splits || share.slices > 1 {
                    let output = planes.output.as_ref().ok_or_else(|| {
                        refused(
                            "a split attention past a pair names no attn_output to cut".to_owned(),
                        )
                    })?;
                    let columns =
                        share.output.start * own.head_dim..share.output.end * own.head_dim;
                    if !columns.start.is_multiple_of(STEP_COLUMNS)
                        || !columns.end.is_multiple_of(STEP_COLUMNS)
                        || output.columns != own.query_heads * own.head_dim
                    {
                        return Err(refused(format!(
                            "query columns {columns:?} of an attention output of {} columns are \
                             not whole {STEP_COLUMNS}-column steps",
                            output.columns
                        )));
                    }
                    runs.push(split(
                        output,
                        output.step_runs(
                            &(columns.start / STEP_COLUMNS..columns.end / STEP_COLUMNS),
                        )?,
                        (output.rows, columns.len()),
                    )?);
                    // a gated attention's gate: the rows of the same heads, one a column of the attended row
                    if let Some(gate) = planes.gate.as_ref() {
                        if gate.rows != output.columns {
                            return Err(refused(format!(
                                "an attention gate of {} rows over an attention output of {} columns",
                                gate.rows, output.columns
                            )));
                        }
                        runs.push(split(
                            gate,
                            gate.row_runs(std::slice::from_ref(&columns))?,
                            (columns.len(), gate.columns),
                        )?);
                    }
                }
            }
        }
        Ok(runs)
    }

    /// **The ranges of the arena rank `rank` holds of `base`** (the ranges its stage keeps): `base`
    /// with every byte of a split tensor the rank does not keep left out, merged and in arena
    /// order. The packed form of these ranges is the rank's arena.
    ///
    /// # Errors
    ///
    /// What [`Self::split_runs`] refuses, or split tensors that overlap.
    pub fn rank_ranges(
        &self,
        base: &[(u64, u64)],
        rank: usize,
        ranks: usize,
        attention: impl Into<AttentionCut>,
    ) -> TensorParallelResult<Vec<(u64, u64)>> {
        let mut holes = holes_of(&self.split_runs(rank, ranks, attention)?)?;
        holes.sort_unstable();
        if holes
            .windows(2)
            .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
        {
            return Err(refused("split tensors that overlap".to_owned()));
        }
        Ok(subtract(base, &holes))
    }

    /// **The weight bytes rank `rank`'s card holds**: its arena, the whole model less the split
    /// bytes it does not keep (both engines since slice S24-5: the dense engine's contraction
    /// shards are packed runs of its arena, as the hybrid's are, and nothing is repacked beside it).
    ///
    /// # Errors
    ///
    /// What [`Self::rank_ranges`] refuses.
    pub fn rank_weight_bytes(
        &self,
        rank: usize,
        ranks: usize,
        attention: impl Into<AttentionCut>,
    ) -> TensorParallelResult<u64> {
        Ok(self
            .rank_ranges(&[(0, self.arena_bytes)], rank, ranks, attention)?
            .iter()
            .map(|(start, end)| end - start)
            .sum())
    }

    /// **The weight bytes the busiest card of a group of `ranks` holds**: the most any rank's
    /// [`Self::rank_weight_bytes`] is.
    ///
    /// # Errors
    ///
    /// What [`Self::rank_ranges`] refuses for any rank.
    pub fn busiest_weight_bytes(
        &self,
        ranks: usize,
        attention: impl Into<AttentionCut>,
    ) -> TensorParallelResult<u64> {
        let attention = attention.into();
        (0..ranks).try_fold(0_u64, |most, rank| {
            Ok(most.max(self.rank_weight_bytes(rank, ranks, attention)?))
        })
    }
}

/// The bytes of each split tensor's extent no kept run covers.
fn holes_of(splits: &[SplitRuns]) -> TensorParallelResult<Vec<(u64, u64)>> {
    let mut holes = Vec::new();
    for split in splits {
        let mut kept = split.kept.clone();
        kept.sort_unstable();
        let mut at = split.extent.0;
        for (start, end) in kept {
            if start < at || end > split.extent.1 || start > end {
                return Err(refused(format!(
                    "a kept run {start}..{end} outside or across another of its tensor at {}",
                    split.extent.0
                )));
            }
            if start > at {
                holes.push((at, start));
            }
            at = end;
        }
        if at < split.extent.1 {
            holes.push((at, split.extent.1));
        }
    }
    Ok(holes)
}

/// `base` less `holes` (sorted, disjoint), merged.
fn subtract(base: &[(u64, u64)], holes: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut kept: Vec<(u64, u64)> = Vec::new();
    let mut push = |start: u64, end: u64| {
        if start >= end {
            return;
        }
        match kept.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => kept.push((start, end)),
        }
    };
    let mut ranges: Vec<(u64, u64)> = base.to_vec();
    ranges.sort_unstable();
    for (start, end) in ranges {
        let mut at = start;
        for (hole_start, hole_end) in holes {
            if *hole_end <= at || *hole_start >= end {
                continue;
            }
            push(at, (*hole_start).max(at));
            at = at.max(*hole_end);
            if at >= end {
                break;
            }
        }
        push(at, end);
    }
    kept
}

/// **The hybrid model as a group of the own-heads cut reads it** (TF-P02-104, the NVIDIA tensor
/// group): the whole model's figures every share and byte count is a function of, and the rows of
/// the products' tile (`row_tile`) a feed-forward share and a vocabulary-head share are whole tiles
/// of. Layer `l` is a full-attention layer when `(l + 1) % interval == 0`, a recurrent layer
/// otherwise.
///
/// **What a rank holds** (rank `r` of `N`, [`Self::shares`]):
///
/// - of each feed-forward, its rows of `ffn_gate` and `ffn_up` and the same contraction columns of
///   `ffn_down` ([`partition::feed_forward_shares`](crate::partition::feed_forward_shares) over
///   `row_tile`);
/// - of each recurrent layer, its value heads
///   ([`partition::recurrence_shares`](crate::partition::recurrence_shares)) and **only the key
///   heads they read**: value head `v` reads key head `v mod key_heads`, so the rank's `j`-th local
///   key head is the key head of its `j`-th value head, `(first value head + j) mod key_heads` — not
///   always a contiguous run (four ranks of Qwen 3.8: rank 1's value heads 12..24 read key heads
///   12..16 then 0..8) — and a share with more value heads than there are key heads holds each key
///   head once, `key_heads` of them, because the kernel reads local key head `j mod` the local count
///   (two ranks of Qwen 3.8: 16 local key heads, not 24). Its rows of `attn_qkv` are its
///   local key heads' query rows, the same key heads' key rows and its value heads' value rows, in
///   that order ([`OwnHeadsShare::qkv_rows`]), and the convolution's channels are the same rows; its
///   value heads' rows of `attn_gate`, of `ssm_alpha` and `ssm_beta` and of `ssm_a` and
///   `ssm_dt.bias`, and their contraction columns of `ssm_out`;
/// - of each full-attention layer, its key/value heads
///   ([`partition::key_head_shares`](crate::partition::key_head_shares)): their rows of `attn_k` and
///   `attn_v`, the rows of `attn_q` of the query heads that read them (each query head's query and
///   gate rows, `2 · head_dim`), and those query heads' contraction columns of `attn_output` — at
///   every group size, a pair included (where [`layered_output_splits`] keeps a shape of one kind's
///   pair's output projection whole);
/// - its rows of the **vocabulary head**
///   ([`partition::row_tile_shares`](crate::partition::row_tile_shares) over `row_tile`), so each
///   rank computes its rows of the logits;
/// - everything else whole: the embedding, every norm (`ssm_norm`, the query and key norms and the
///   output norm included).
///
/// **Rows and allocated bytes.** [`Self::rank_weight_bytes`] counts what a rank loads: its rows as
/// above (a key head held twice counted twice, since the rank uploads it twice), and apart from them
/// the zero rows a backend whose coefficient products read whole `row_tile`-row tiles appends to
/// its `ssm_alpha` and `ssm_beta` shares ([`RankWeightBytes::padding`]): the rule's rows are the
/// real ones ([`OwnHeadsShare::value_heads`]), the pad is the backend's.
///
/// **Beside the arena rule.** The AMD backend's hybrid cut ([`ShardModel`]) keeps every key and
/// query row of `attn_qkv`, the coefficient projections, the convolution and the vocabulary head
/// whole on every rank; it is unchanged and is not this rule. A backend states which cut it holds
/// by the description it reads: a [`ShardModel`] off its arena, or this one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnHeadsShape {
    pub layers: usize,
    pub interval: usize,
    pub hidden: usize,
    pub feed_forward: usize,
    pub vocabulary: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub recurrence: RecurrenceFacts,
    /// The convolution's taps a channel.
    pub taps: usize,
    /// Rows of one tile of the products a feed-forward and a vocabulary-head share are whole tiles of.
    pub row_tile: usize,
}

/// **One rank's share under the own-heads cut** ([`OwnHeadsShape::shares`]): heads and rows of the
/// whole model, each range in the whole model's numbering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnHeadsShare {
    pub rank: usize,
    pub ranks: usize,
    /// Rows of `ffn_gate` and `ffn_up`, which are the contraction columns of `ffn_down`.
    pub feed_forward: Range<usize>,
    /// The recurrence's value heads: rows of `ssm_alpha`, `ssm_beta`, `ssm_a` and `ssm_dt.bias`;
    /// times the state, rows of `attn_gate`, value rows of `attn_qkv` and columns of `ssm_out`.
    pub value_heads: Range<usize>,
    /// The key heads held, in order: local key head `j` is key head `(value_heads.start + j) mod
    /// key_heads`, for `j` below the smaller of the value heads held and `key_heads`.
    pub key_heads: Vec<usize>,
    /// Query heads of the full attention (rows of `attn_q`, columns of `attn_output`).
    pub query_heads: Range<usize>,
    /// The key/value heads those query heads read (rows of `attn_k` and `attn_v`, the rank's cache).
    pub kv_heads: Range<usize>,
    /// Rows of the vocabulary head.
    pub head: Range<usize>,
}

/// **The weight bytes a rank of the own-heads cut loads**, by encoding: the MXFP4 planes (`k / 2`
/// code bytes and `k / 32` scale bytes a row of `k`), the zero rows appended to the coefficient
/// products' shares, the BF16 embedding and vocabulary head, and the f32 norms and recurrent
/// vectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankWeightBytes {
    pub mxfp4: u64,
    pub padding: u64,
    pub bf16: u64,
    pub f32: u64,
}

impl RankWeightBytes {
    /// Every byte the rank allocates for its weights, the padding included.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.mxfp4 + self.padding + self.bf16 + self.f32
    }
}

/// The bytes of an MXFP4 matrix of `rows` rows of `k` elements: `k / 2` code bytes and `k / 32`
/// E8M0 scale bytes a row.
fn mxfp4_bytes(rows: usize, k: usize) -> TensorParallelResult<u64> {
    let overflow = || TensorParallelError::Overflow {
        what: "an MXFP4 plane's bytes",
    };
    if !k.is_multiple_of(32) {
        return Err(refused(format!(
            "an MXFP4 row of {k} elements is not whole 32-element blocks"
        )));
    }
    let row = u64::try_from(k / 2 + k / 32).map_err(|_| overflow())?;
    u64::try_from(rows)
        .ok()
        .and_then(|rows| rows.checked_mul(row))
        .ok_or_else(overflow)
}

/// `count` elements of `width` bytes.
fn element_bytes(count: usize, width: u64) -> TensorParallelResult<u64> {
    u64::try_from(count)
        .ok()
        .and_then(|count| count.checked_mul(width))
        .ok_or(TensorParallelError::Overflow {
            what: "a tensor's bytes",
        })
}

impl OwnHeadsShape {
    /// Whether layer `layer` is a full-attention layer.
    #[must_use]
    pub const fn full_attention(&self, layer: usize) -> bool {
        self.interval != 0 && (layer + 1).is_multiple_of(self.interval)
    }

    /// **Every rank's share of a group of `ranks`**, in rank order.
    ///
    /// # Errors
    ///
    /// A layer interval of zero, a group of fewer than two cards, or a dimension the partition core
    /// refuses for the group: a
    /// feed-forward that is not whole units of `lcm(row_tile, 256)` rows, value heads that are not
    /// whole step units, more cards than key/value heads, or fewer vocabulary tiles than cards.
    pub fn shares(&self, ranks: usize) -> TensorParallelResult<Vec<OwnHeadsShare>> {
        if self.interval == 0 {
            return Err(refused("a hybrid model of layer interval zero".to_owned()));
        }
        if ranks < 2 {
            return Err(refused(format!(
                "a group of {ranks} cards: one card holds the whole model, every key head once"
            )));
        }
        let recurrence = self.recurrence;
        let feed = feed_forward_shares(self.feed_forward, self.row_tile, ranks)?;
        let values = recurrence_shares(
            recurrence.value_heads,
            recurrence.key_heads,
            recurrence.state,
            ranks,
        )?;
        let attention = key_head_shares(self.query_heads, self.kv_heads, ranks)?;
        let head = row_tile_shares(self.vocabulary, self.row_tile, ranks)?;
        Ok(feed
            .into_iter()
            .zip(values)
            .zip(attention)
            .zip(head)
            .enumerate()
            .map(|(rank, (((feed_forward, values), attention), head))| {
                let value_heads = values.heads;
                OwnHeadsShare {
                    rank,
                    ranks,
                    feed_forward,
                    // value head v reads key head v mod key_heads, and the kernel maps a local value head to a
                    // local key head the same way, so a rank holds min(its value heads, key_heads) key heads
                    // starting at the key head of its first value head
                    key_heads: (0..value_heads.len().min(recurrence.key_heads))
                        .map(|j| (value_heads.start + j) % recurrence.key_heads)
                        .collect(),
                    value_heads,
                    query_heads: attention.query,
                    kv_heads: attention.key,
                    head,
                }
            })
            .collect())
    }

    /// **The weight bytes `share`'s rank loads** (the rows of [`Self::shares`], by encoding).
    ///
    /// # Errors
    ///
    /// A contraction that is not whole MXFP4 blocks, or a count past the host's word.
    pub fn rank_weight_bytes(
        &self,
        share: &OwnHeadsShare,
    ) -> TensorParallelResult<RankWeightBytes> {
        let state = self.recurrence.state;
        let hidden = self.hidden;
        let feed = share.feed_forward.len();
        let values = share.value_heads.len();
        let channels = share.qkv_channels(self);
        let queries = share.query_heads.len();
        let kv = share.kv_heads.len();
        let tile = self.row_tile.max(1);
        let feed_forward = [
            mxfp4_bytes(feed, hidden)?,
            mxfp4_bytes(feed, hidden)?,
            mxfp4_bytes(hidden, feed)?,
        ];
        let recurrent = [
            mxfp4_bytes(channels, hidden)?,
            mxfp4_bytes(values * state, hidden)?,
            mxfp4_bytes(values, hidden)?,
            mxfp4_bytes(values, hidden)?,
            mxfp4_bytes(hidden, values * state)?,
        ];
        let pad = mxfp4_bytes(values.next_multiple_of(tile) - values, hidden)?;
        let attention = [
            mxfp4_bytes(queries * 2 * self.head_dim, hidden)?,
            mxfp4_bytes(kv * self.head_dim, hidden)?,
            mxfp4_bytes(kv * self.head_dim, hidden)?,
            mxfp4_bytes(hidden, queries * self.head_dim)?,
        ];
        let recurrent_f32 = element_bytes(channels * self.taps + 2 * values + state, 4)?;
        let attention_f32 = element_bytes(2 * self.head_dim, 4)?;
        let norms = element_bytes(2 * hidden, 4)?;
        let overflow = || TensorParallelError::Overflow {
            what: "a rank's weight bytes",
        };
        let mut bytes = RankWeightBytes {
            mxfp4: 0,
            padding: 0,
            bf16: element_bytes(self.vocabulary * hidden + share.head.len() * hidden, 2)?,
            f32: element_bytes(hidden, 4)?,
        };
        let add = |into: &mut u64, more: u64| -> TensorParallelResult<()> {
            *into = into.checked_add(more).ok_or_else(overflow)?;
            Ok(())
        };
        for layer in 0..self.layers {
            for plane in feed_forward {
                add(&mut bytes.mxfp4, plane)?;
            }
            add(&mut bytes.f32, norms)?;
            if self.full_attention(layer) {
                for plane in attention {
                    add(&mut bytes.mxfp4, plane)?;
                }
                add(&mut bytes.f32, attention_f32)?;
            } else {
                for plane in recurrent {
                    add(&mut bytes.mxfp4, plane)?;
                }
                add(&mut bytes.padding, 2 * pad)?;
                add(&mut bytes.f32, recurrent_f32)?;
            }
        }
        Ok(bytes)
    }

    /// **The weight bytes the busiest rank of a group of `ranks` loads**, its padding included.
    ///
    /// # Errors
    ///
    /// What [`Self::shares`] and [`Self::rank_weight_bytes`] refuse.
    pub fn busiest_weight_bytes(&self, ranks: usize) -> TensorParallelResult<u64> {
        self.shares(ranks)?.iter().try_fold(0_u64, |most, share| {
            Ok(most.max(self.rank_weight_bytes(share)?.total()))
        })
    }
}

impl OwnHeadsShare {
    /// The rank's rows of `attn_qkv` (and channels of the convolution): one row of each local key
    /// head's query and key rows and of its value heads' value rows.
    fn qkv_channels(&self, shape: &OwnHeadsShape) -> usize {
        (2 * self.key_heads.len() + self.value_heads.len()) * shape.recurrence.state
    }

    /// **The rows of `attn_qkv` the rank holds, in its order** — which are also the channels of the
    /// convolution it holds: each local key head's query rows, then each local key head's key rows,
    /// then its value heads' value rows (one run).
    #[must_use]
    pub fn qkv_rows(&self, shape: &OwnHeadsShape) -> Vec<Range<usize>> {
        let state = shape.recurrence.state;
        let key_span = shape.recurrence.key_heads * state;
        let heads = |base: usize| {
            self.key_heads
                .iter()
                .map(move |&head| base + head * state..base + (head + 1) * state)
        };
        heads(0)
            .chain(heads(key_span))
            .chain(std::iter::once(
                2 * key_span + self.value_heads.start * state
                    ..2 * key_span + self.value_heads.end * state,
            ))
            .collect()
    }

    /// The rank's rows of `attn_gate`, which are also its contraction columns of `ssm_out`.
    #[must_use]
    pub fn value_rows(&self, shape: &OwnHeadsShape) -> Range<usize> {
        let state = shape.recurrence.state;
        self.value_heads.start * state..self.value_heads.end * state
    }

    /// The rank's rows of `attn_q`: its query heads' query and gate rows.
    #[must_use]
    pub fn query_rows(&self, shape: &OwnHeadsShape) -> Range<usize> {
        let rows = 2 * shape.head_dim;
        self.query_heads.start * rows..self.query_heads.end * rows
    }

    /// The rank's rows of `attn_k` and of `attn_v`.
    #[must_use]
    pub fn kv_rows(&self, shape: &OwnHeadsShape) -> Range<usize> {
        self.kv_heads.start * shape.head_dim..self.kv_heads.end * shape.head_dim
    }

    /// The rank's contraction columns of `attn_output`: its query heads' attended columns.
    #[must_use]
    pub fn output_columns(&self, shape: &OwnHeadsShape) -> Range<usize> {
        self.query_heads.start * shape.head_dim..self.query_heads.end * shape.head_dim
    }
}

/// **The rows of a dense group's tied vocabulary head each rank computes** (the module's doc): the
/// head's rows in whole tiles of `tile` rows over `ranks` cards
/// ([`row_tile_shares`]), or `None` where the group keeps the product whole: one card, a
/// vocabulary of fewer tiles than cards or not of whole tiles (no rank computes a partial tile, for
/// any count of cards), or a pair whose halves differ (every rank of a pair computes the same count
/// of rows). The same answer on every rank and on the host, so every card
/// of a group cuts the head's exchange or none does.
#[must_use]
pub fn vocabulary_head_shares(
    vocabulary: usize,
    tile: usize,
    ranks: usize,
) -> Option<Vec<Range<usize>>> {
    if ranks < 2 || tile == 0 || !vocabulary.is_multiple_of(tile) {
        return None;
    }
    row_tile_shares(vocabulary, tile, ranks)
        .ok()
        .filter(|shares| pair_runs_today(shares) && shares.iter().all(|share| !share.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An affine plane is read at the model's columns, held to its bytes**: a 4-bit plane at group 64 of 256 rows and
    /// 1,024 columns states 128 code words a row; it is answered at 1,024 columns, and refused at a width no MLX setting
    /// lays out in its bytes; a plane of another encoding is answered as it is.
    ///
    /// **Mutation caught:** an affine plane cut at its code words' columns (the split reads a down contraction of an
    /// eighth of the gate's width and refuses the model).
    #[test]
    fn an_affine_plane_is_read_at_the_models_columns() {
        let layout = tenta_execution_artifact::AffineResident::new(4, 64).expect("a setting");
        let plane = ShardTensor {
            offset: 0,
            length: layout.tensor_bytes(256, 1024).expect("bytes") as u64,
            rows: 256,
            columns: 128,
            class: PlaneClass::Other,
            interleaved: true,
        };
        assert_eq!(
            affine_columns(plane, true, 1024)
                .expect("its columns")
                .columns,
            1024
        );
        assert!(affine_columns(plane, true, 1536).is_err());
        // a 4-bit group-64 plane of C columns is a 2-bit group-128 plane's bytes at 2C: read at the model's C, it is
        // the 4-bit one, and the 2C reading is never taken
        let two_bit = tenta_execution_artifact::AffineResident::new(2, 128).expect("a setting");
        assert_eq!(
            two_bit.tensor_bytes(256, 2048).expect("bytes"),
            layout.tensor_bytes(256, 1024).expect("bytes")
        );
        assert_eq!(
            affine_columns(plane, true, 1024)
                .expect("its columns")
                .columns,
            1024
        );
        assert_eq!(affine_columns(plane, false, 1024).expect("as it is"), plane);
    }

    const MXFP4_STEP: u64 = 136;

    fn mxfp4(offset: u64, rows: usize, columns: usize) -> ShardTensor {
        ShardTensor {
            offset,
            length: rows as u64 * (columns / 256) as u64 * MXFP4_STEP,
            rows,
            columns,
            class: PlaneClass::Mxfp4,
            interleaved: true,
        }
    }

    /// ADR-0016's address of a row's step in an interleaved plane, written out again so the runs
    /// are held to the formula and not to their own reading of it.
    fn address(row: usize, step: usize, steps: usize, block: usize) -> usize {
        (row / 32) * steps * 32 * block + step * 32 * block + (row % 32) * block
    }

    /// **Qwen 3.8 27B's split tensors at full scale** (MXFP4, 136-byte steps): 64 layers, every
    /// fourth full attention, laid out one after another in the order the manifest names them.
    fn qwen38() -> ShardModel {
        let mut at = 0_u64;
        let mut next = |rows: usize, columns: usize| {
            let tensor = mxfp4(at, rows, columns);
            at += tensor.length;
            tensor
        };
        let mut layers = Vec::new();
        for layer in 0..64 {
            let full = (layer + 1) % 4 == 0;
            let attention = full.then(|| ShardAttention {
                query: next(12_288, 5_120),
                key: Some(next(1_024, 5_120)),
                value: Some(next(1_024, 5_120)),
                output: Some(next(5_120, 6_144)),
                gate: None,
            });
            let mixer = (!full).then(|| ShardMixer {
                qkv: next(10_240, 5_120),
                gate: next(6_144, 5_120),
                out: next(5_120, 6_144),
            });
            layers.push(ShardLayer {
                ffn_gate: next(17_408, 5_120),
                ffn_up: next(17_408, 5_120),
                ffn_down: next(5_120, 17_408),
                experts: 1,
                mixer,
                partial_mixer: false,
                shared: None,
                attention,
            });
        }
        // the head and the embedding past the layers, whole on every card
        let arena_bytes = at + 2 * 248_320 * 5_120 * 2;
        ShardModel {
            engine: ShardEngine::Hybrid,
            arena_bytes,
            layers,
            shape: ShapeFacts {
                layer_kinds: None,
                engine: ShardEngine::Hybrid,
                layers: 64,
                query_heads: 24,
                kv_heads: 4,
                head_dim: 256,
                recurrence: Some(RecurrenceFacts {
                    value_heads: 48,
                    key_heads: 16,
                    state: 128,
                }),
            },
        }
    }

    fn bytes(ranges: &[(u64, u64)]) -> u64 {
        ranges.iter().map(|(start, end)| end - start).sum()
    }

    /// **A contraction share's runs, packed, are the plane `contraction_share` repacks**: every
    /// block of the packed runs is the block the whole plane holds at its row and the rank's step,
    /// for groups of one to five cards, interleaved and row-major.
    ///
    /// **Mutation caught:** the group stride dropped, the skipped steps not counted, or a run a
    /// row where it should be a group.
    #[test]
    fn packed_step_runs_are_the_repacked_share() {
        for interleaved in [true, false] {
            let (rows, steps, block) = (96_usize, 10_usize, 136_usize);
            let tensor = ShardTensor {
                offset: 1_000,
                length: (rows * steps * block) as u64,
                rows,
                columns: steps * 256,
                class: PlaneClass::Mxfp4,
                interleaved,
            };
            let at = |row: usize, step: usize, steps: usize| {
                if interleaved {
                    address(row, step, steps, block)
                } else {
                    (row * steps + step) * block
                }
            };
            for ranks in 1..=5 {
                let shares = crate::partition::floor_partition(steps, ranks).unwrap();
                let mut total = 0;
                for share in shares {
                    let runs = tensor.step_runs(&share).unwrap();
                    // the packed bytes: each run in order, offsets relative to the plane
                    let packed: Vec<usize> = runs
                        .iter()
                        .flat_map(|(start, end)| (*start as usize - 1_000)..(*end as usize - 1_000))
                        .collect();
                    assert_eq!(packed.len(), rows * share.len() * block);
                    for row in 0..rows {
                        for local in 0..share.len() {
                            let mine = at(row, local, share.len());
                            assert_eq!(
                                packed[mine],
                                at(row, share.start + local, steps),
                                "row {row} step {local} of {share:?} interleaved={interleaved}"
                            );
                        }
                    }
                    total += packed.len();
                }
                assert_eq!(
                    total as u64, tensor.length,
                    "{ranks} cards cover the plane once"
                );
            }
        }
    }

    /// **A pair of Qwen 3.8 cards each holds half of every split tensor and every replicated byte**
    /// (numbers written out): the feed-forward's 9.09 GB, the recurrent value and gate rows and
    /// `ssm_out`'s 2.41 GB and the attention's query and key heads' 0.62 GB split in halves, so a
    /// card holds the whole arena less 6.06 GB; the two cards' kept runs of every split tensor are
    /// disjoint and cover it.
    ///
    /// **Mutation caught:** a rank keeping another's rows, the query and key rows of `attn_qkv`
    /// split rather than replicated, or a split tensor missing from the holes.
    #[test]
    fn a_pair_of_qwen38_cards_holds_half_of_every_split_tensor() {
        let model = qwen38();
        let feed_forward = 64 * 3 * 17_408 * 20 * 136_u64;
        let recurrent = 48 * (6_144 * 20 + 6_144 * 20 + 5_120 * 24) * 136_u64;
        let attention = 16 * (12_288 + 1_024 + 1_024) * 20 * 136_u64;
        assert_eq!(feed_forward, 9_091_153_920);
        assert_eq!(recurrent, 2_406_481_920);
        assert_eq!(attention, 623_902_720);
        let split = feed_forward + recurrent + attention;
        for rank in 0..2 {
            assert_eq!(
                model.rank_weight_bytes(rank, 2, true).unwrap(),
                model.arena_bytes - split / 2,
                "rank {rank}"
            );
        }
        // without the attention split, the attention stays whole
        assert_eq!(
            model.rank_weight_bytes(0, 2, false).unwrap(),
            model.arena_bytes - (feed_forward + recurrent) / 2
        );
        // the two ranks' kept runs of each tensor cover it, and only attn_qkv's query and key rows
        // are on both
        let (first, second) = (
            model.split_runs(0, 2, true).unwrap(),
            model.split_runs(1, 2, true).unwrap(),
        );
        assert_eq!(first.len(), second.len());
        let qkv = model.layers[0].mixer.unwrap().qkv;
        let row = 20 * 136_u64;
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(a.extent, b.extent);
            let mut both: Vec<(u64, u64)> = a.kept.iter().chain(&b.kept).copied().collect();
            both.sort_unstable();
            assert!(
                subtract(&[a.extent], &both).is_empty(),
                "{:?} covered",
                a.extent
            );
            let length = a.extent.1 - a.extent.0;
            let replicated = if length == qkv.length { 4_096 * row } else { 0 };
            assert_eq!(bytes(&both), length + replicated, "{:?}", a.extent);
        }
        // every key and query row of a recurrent layer's attn_qkv is on both cards
        for runs in [&first, &second] {
            assert_eq!(runs[3].kept[0], (qkv.offset, qkv.offset + 4_096 * row));
        }
    }

    /// The bytes of one key head's unit of Qwen 3.8's sixteen attention layers a card holds when
    /// the attention splits (MXFP4, 136-byte steps): its six query heads' rows of `attn_q` (512
    /// rows each, beside their gates) and its 256 rows of `attn_k` and of `attn_v`, over 20 steps;
    /// past a pair also its six query heads' steps of `attn_output` (5,120 rows, one step a head).
    fn qwen38_attention_unit(output: bool) -> u64 {
        let rows = 6 * 512 + 2 * 256;
        let projections = rows * 20 * 136_u64;
        assert_eq!(projections, 9_748_480);
        let output = if output { 6 * 5_120 * 136_u64 } else { 0 };
        16 * (projections + output)
    }

    /// **Past the pair, a rank holds its floor shares** (ADR-0049 slices S24-6 and S24-7): three
    /// cards hold 22, 23 and 23 of the feed-forward's 68 units, 8 of the recurrence's 24 units
    /// each, and 1, 1 and 2 of the attention's four key heads — each key head's six query heads'
    /// rows of `attn_q`, its rows of `attn_k` and `attn_v`, and its query heads' steps of
    /// `attn_output`, which a group of more than two splits. The busiest card is the one with 23
    /// units and two key heads.
    ///
    /// **Mutation caught:** the attention left whole past a pair, a query-head split (three cards
    /// would hold eight query heads and two key heads each), or the output projection kept whole.
    #[test]
    fn three_cards_hold_their_floor_shares() {
        let model = qwen38();
        let none = AttentionInputs::default();
        assert!(attention_splits(&model.shape, 3, none));
        assert_eq!(cache_key_heads(&model.shape, 3, none), [1, 1, 2]);
        let feed_forward_unit = 3 * 256 * 20 * 136_u64 * 64;
        let recurrent = 48 * (6_144 * 20 + 6_144 * 20 + 5_120 * 24) * 136_u64;
        let feed_forward = 68 * feed_forward_unit;
        let unit = qwen38_attention_unit(true);
        assert_eq!(unit, 222_822_400);
        for (rank, units, keys) in [(0, 22_u64, 1_u64), (1, 23, 1), (2, 23, 2)] {
            assert_eq!(
                model.rank_weight_bytes(rank, 3, true).unwrap(),
                model.arena_bytes - feed_forward + units * feed_forward_unit - recurrent
                    + recurrent / 3
                    - 4 * unit
                    + keys * unit,
                "rank {rank}"
            );
        }
        assert_eq!(
            model.busiest_weight_bytes(3, true).unwrap(),
            model.rank_weight_bytes(2, 3, true).unwrap()
        );
        // the attention whole, as the backend keeps it under a narrow cache or a diagnostic
        assert_eq!(
            model.rank_weight_bytes(0, 3, false).unwrap(),
            model.arena_bytes - feed_forward + 22 * feed_forward_unit - recurrent + recurrent / 3
        );
    }

    /// **Every group of three to eight cards holds Qwen 3.8 in its floor shares** (ADR-0049 slices
    /// S24-6, S24-7 and S24-8): rank `r` holds `floor((r+1)·68/N) − floor(r·68/N)` of the
    /// feed-forward's 68 units, the same rule's share of the recurrence's 24 two-head units and,
    /// for groups of three and four, its floor share of the four key heads; past four cards, its
    /// place on the grid — its key-head group's rows of `attn_q`, `attn_k` and `attn_v` (all four key
    /// heads at five and seven cards, two at six, one at eight) and the steps of `attn_output` of the
    /// query heads its slice projects (`4, 5, 5, 5, 5` at five cards; `4` each at six; `3, 3, 4, 3,
    /// 4, 3, 4` at seven; `3` each at eight). Shares differ by at most one unit.
    ///
    /// **Mutation caught:** a rank's share taken as `units / N` (the remainders lost), the
    /// recurrence's share by heads rather than two-head units, the attention kept whole anywhere,
    /// a grid card's output share taken as its key-head group's every head (the rank tree would
    /// add a group's projection `s` times) or its rows taken as a key-head share.
    #[test]
    fn every_group_to_eight_holds_its_floor_shares_of_qwen38() {
        let model = qwen38();
        let feed_forward_unit = 3 * 256 * 20 * 136_u64 * 64;
        let feed_forward = 68 * feed_forward_unit;
        let recurrent = 48 * (6_144 * 20 + 6_144 * 20 + 5_120 * 24) * 136_u64;
        let recurrent_unit = recurrent / 24;
        assert_eq!(recurrent_unit * 24, recurrent);
        let unit = qwen38_attention_unit(true);
        let projections = qwen38_attention_unit(false);
        let output_head = 16 * 5_120 * 136_u64;
        assert_eq!(unit, projections + 6 * output_head);
        // the shares written out for the counts that do not divide
        let written: [(usize, &[u64], &[u64]); 3] = [
            (5, &[13, 14, 13, 14, 14], &[4, 5, 5, 5, 5]),
            (7, &[9, 10, 10, 9, 10, 10, 10], &[3, 3, 4, 3, 4, 3, 4]),
            (8, &[8, 9, 8, 9, 8, 9, 8, 9], &[3, 3, 3, 3, 3, 3, 3, 3]),
        ];
        // the grid's places: key heads of a card's group, query heads its slice projects
        let grids: [(usize, usize, &[u64]); 4] = [
            (5, 4, &[4, 5, 5, 5, 5]),
            (6, 2, &[4, 4, 4, 4, 4, 4]),
            (7, 4, &[3, 3, 4, 3, 4, 3, 4]),
            (8, 1, &[3; 8]),
        ];
        for ranks in 3..=8 {
            let none = AttentionInputs::default();
            assert!(attention_splits(&model.shape, ranks, none), "{ranks}");
            let keys = cache_key_heads(&model.shape, ranks, none);
            let grid = grids.iter().find(|(n, ..)| *n == ranks);
            assert_eq!(
                matches!(
                    attention_split(&model.shape, ranks, none),
                    AttentionSplit::Grid(_)
                ),
                grid.is_some(),
                "{ranks}"
            );
            let ffn = crate::partition::floor_partition(68, ranks).unwrap();
            let heads = crate::partition::floor_partition(24, ranks).unwrap();
            if let Some((_, units, recurrence)) = written.iter().find(|(n, ..)| *n == ranks) {
                let lengths: Vec<u64> = ffn.iter().map(|share| share.len() as u64).collect();
                assert_eq!(lengths, *units, "{ranks}");
                let lengths: Vec<u64> = heads.iter().map(|share| share.len() as u64).collect();
                assert_eq!(lengths, *recurrence, "{ranks}");
            }
            for rank in 0..ranks {
                let attention_bytes = match grid {
                    Some((_, group_keys, outputs)) => {
                        assert_eq!(keys[rank], *group_keys, "rank {rank} of {ranks}");
                        *group_keys as u64 * projections + outputs[rank] * output_head
                    }
                    None => keys[rank] as u64 * unit,
                };
                assert_eq!(
                    model.rank_weight_bytes(rank, ranks, true).unwrap(),
                    model.arena_bytes - feed_forward + ffn[rank].len() as u64 * feed_forward_unit
                        - recurrent
                        + heads[rank].len() as u64 * recurrent_unit
                        - 4 * unit
                        + attention_bytes,
                    "rank {rank} of {ranks}"
                );
            }
            // every query head's output columns are held by one card of the group
            let held: u64 = (0..ranks)
                .map(|rank| {
                    model.rank_weight_bytes(rank, ranks, true).unwrap() + 4 * unit
                        - model.rank_weight_bytes(rank, ranks, false).unwrap()
                })
                .sum();
            let group_rows: u64 = keys.iter().map(|keys| *keys as u64 * projections).sum();
            assert_eq!(held - group_rows, 24 * output_head, "{ranks}");
        }
    }

    /// **Past eight cards a grid is laid out only where one merge folds its slices** (ADR-0049 slice
    /// S24-12b): Qwen 3.8's four key heads over nine to thirty-two cards form `gcd(N, 4)` key-head
    /// groups by `N / gcd` slices; nine or more slices are whole by name (the merge reads eight), and
    /// a slice that projects no output head (28 and 32 cards: six query heads a group over seven or
    /// eight slices) is whole as before.
    ///
    /// **Mutation caught:** dropping the merge bound plans a `1x9` grid the merge cannot fold.
    #[test]
    fn a_grid_past_eight_cards_is_laid_out_only_where_one_merge_folds_it() {
        let qwen = qwen38().shape;
        let none = AttentionInputs::default();
        let labels: Vec<(usize, String)> = (9..=32)
            .map(|ranks| (ranks, attention_split(&qwen, ranks, none).label()))
            .collect();
        for (ranks, label) in &labels {
            let expected = match ranks {
                10 => "grid 2x5",
                12 => "grid 4x3",
                14 => "grid 2x7",
                16 => "grid 4x4",
                20 => "grid 4x5",
                24 => "grid 4x6",
                28 | 32 => "whole reason=grid-slice-without-output",
                _ => "whole reason=grid-slices-past-merge",
            };
            assert_eq!(label, expected, "{ranks} cards");
        }
        assert!(matches!(
            attention_split(&qwen, 9, none),
            AttentionSplit::Whole(WholeAttention::GridMerge)
        ));
    }

    /// **How a group lays its attention out, by name** (ADR-0049 slices S24-7 and S24-7b): by key
    /// heads where every card's share is a shape the split programs are emitted for — one or two
    /// key heads of 256 read by six gated query heads each for the hybrid engine, one to four key
    /// heads of 128 read by four query heads each for the dense engine — and whole on every card
    /// otherwise, with the reason the startup line prints. A hybrid share of three key heads (eight
    /// over three cards) has no program; a group past the key heads is the grid's.
    ///
    /// **Mutation caught:** a share of a count the programs do not run admitted (the backend would
    /// dispatch a twelve-head program over eighteen heads), the grid's groups split, the dense
    /// engine's shares taken by the hybrid rule (no share of three key heads), or a dense shape of
    /// another geometry split.
    #[test]
    fn a_groups_attention_is_split_by_key_heads_or_whole_by_name() {
        let qwen = qwen38().shape;
        let none = AttentionInputs::default();
        let keys = |shape: &ShapeFacts, ranks| cache_key_heads(shape, ranks, none);
        assert_eq!(keys(&qwen, 2), [2, 2]);
        assert_eq!(keys(&qwen, 3), [1, 1, 2]);
        assert_eq!(keys(&qwen, 4), [1, 1, 1, 1]);
        assert_eq!(busiest_cache_key_heads(&qwen, 3, none), 2);
        assert_eq!(busiest_cache_key_heads(&qwen, 4, none), 1);
        // past the key heads the grid (S24-8): every key head on a card of five, two of six, one
        // of eight, each holding a fifth, a third or a half of the positions
        assert_eq!(busiest_cache_key_heads(&qwen, 5, none), 4);
        assert_eq!(busiest_cache_share(&qwen, 5, none), (4, 5));
        assert_eq!(busiest_cache_share(&qwen, 6, none), (2, 3));
        assert_eq!(busiest_cache_share(&qwen, 7, none), (4, 7));
        assert_eq!(busiest_cache_share(&qwen, 8, none), (1, 2));
        assert_eq!(busiest_cache_share(&qwen, 3, none), (2, 1));
        assert_eq!(attention_split(&qwen, 3, none).label(), "key-heads 1,1,2");
        assert_eq!(attention_split(&qwen, 5, none).label(), "grid 1x5");
        assert_eq!(attention_split(&qwen, 6, none).label(), "grid 2x3");
        assert_eq!(attention_split(&qwen, 7, none).label(), "grid 1x7");
        assert_eq!(attention_split(&qwen, 8, none).label(), "grid 4x2");
        // the grid over the FP8 cache keeps the attention whole by name; key heads still split
        let fp8 = AttentionInputs {
            fp8_cache: true,
            ..none
        };
        assert_eq!(
            attention_split(&qwen, 6, fp8),
            AttentionSplit::Whole(WholeAttention::GridCache)
        );
        assert_eq!(cache_key_heads(&qwen, 4, fp8), [1, 1, 1, 1]);
        // the diagnostic's grid at a pair: one key-head group of two slices, twelve heads each
        let forced = |slices| AttentionInputs {
            grid_slices: Some(slices),
            ..none
        };
        assert_eq!(attention_split(&qwen, 2, forced(2)).label(), "grid 1x2");
        assert_eq!(busiest_cache_share(&qwen, 2, forced(2)), (4, 2));
        assert_eq!(attention_split(&qwen, 4, forced(2)).label(), "grid 2x2");
        assert_eq!(
            attention_split(&qwen, 3, forced(2)),
            AttentionSplit::Whole(WholeAttention::GridSlices)
        );
        // one slice asked is no grid
        assert_eq!(
            attention_split(&qwen, 2, forced(1)).label(),
            "key-heads 2,2"
        );
        assert_eq!(
            attention_split(&qwen, 1, none),
            AttentionSplit::Whole(WholeAttention::OneCard)
        );
        // eight key heads of a wider model: two a card over four, three on some card over three
        let wide = ShapeFacts {
            query_heads: 48,
            kv_heads: 8,
            ..qwen
        };
        assert_eq!(keys(&wide, 4), [2, 2, 2, 2]);
        assert_eq!(keys(&wide, 8), [1; 8]);
        assert_eq!(
            attention_split(&wide, 3, none),
            AttentionSplit::Whole(WholeAttention::Share)
        );
        assert_eq!(keys(&wide, 3), [8, 8, 8]);
        // another head width or grouping has no split program
        for shape in [
            ShapeFacts {
                head_dim: 128,
                ..qwen
            },
            // (four query heads a key head is Qwen3.5's small hybrids', which split: five is no program's)
            ShapeFacts {
                query_heads: 20,
                ..qwen
            },
        ] {
            assert_eq!(
                attention_split(&shape, 2, none),
                AttentionSplit::Whole(WholeAttention::Shape)
            );
        }
        // **the dense engine's shares** (S24-7b): Bielik's eight key heads of 128, four query
        // heads each, one to four key heads a card from a pair to eight cards; past them the grid
        let dense = bielik().shape;
        assert_eq!(keys(&dense, 2), [4, 4]);
        assert_eq!(keys(&dense, 3), [2, 3, 3]);
        assert_eq!(keys(&dense, 4), [2; 4]);
        assert_eq!(keys(&dense, 5), [1, 2, 1, 2, 2]);
        assert_eq!(keys(&dense, 8), [1; 8]);
        for ranks in 2..=8 {
            assert!(attention_splits(&dense, ranks, none), "{ranks}");
            assert_eq!(keys(&dense, ranks).iter().sum::<usize>(), 8, "{ranks}");
        }
        assert_eq!(attention_split(&dense, 3, none).label(), "key-heads 2,3,3");
        assert_eq!(busiest_cache_key_heads(&dense, 3, none), 3);
        // past the dense engine's key heads the grid's shape is defined (the partition core) and no
        // dense grid program is written: whole by name
        assert_eq!(
            attention_split(&dense, 9, none),
            AttentionSplit::Whole(WholeAttention::GridEngine)
        );
        assert_eq!(keys(&dense, 9), [8; 9]);
        // the diagnostic's grid is the hybrid engine's alone (S24-8 review L1): a dense group it
        // is set for keeps its key-head shares, which its backend's cache split also cuts
        let asked = AttentionInputs {
            grid_slices: Some(2),
            ..none
        };
        assert_eq!(attention_split(&dense, 2, asked).label(), "key-heads 4,4");
        assert_eq!(keys(&dense, 4), cache_key_heads(&dense, 4, asked));
        assert_eq!(busiest_cache_share(&dense, 2, asked), (4, 1));
        // a dense shape of another head width or grouping has no split program
        for shape in [
            ShapeFacts {
                head_dim: 64,
                ..dense
            },
            ShapeFacts {
                query_heads: 16,
                ..dense
            },
        ] {
            assert_eq!(
                attention_split(&shape, 2, none),
                AttentionSplit::Whole(WholeAttention::Shape)
            );
        }
        // **the engine, not the absence of a recurrence, chooses the rule** (review M1): the hybrid engine's
        // attention-only models of another grouping (Qwen3 0.6B's 16 heads of 128 over 8) keep it whole
        let attention_only = ShapeFacts {
            engine: ShardEngine::Hybrid,
            query_heads: 16,
            ..dense
        };
        for ranks in 2..=8 {
            assert_eq!(
                attention_split(&attention_only, ranks, none),
                AttentionSplit::Whole(WholeAttention::Shape),
                "{ranks}"
            );
            assert_eq!(busiest_cache_key_heads(&attention_only, ranks, none), 8);
        }
        assert!(attention_output_splits(3) && !attention_output_splits(2));
    }

    /// **The routed engine's cache is split by key heads** (OLMoE's sixteen heads of 128, one query head each; the
    /// owner's rule that a group's cache is never whole on every rank): eight key heads a card on a pair, four on a
    /// group of four, and whole by name where no share program exists (three, five to eight cards: no grid). The
    /// query and key planes stay whole on every card, the values are the card's heads'.
    ///
    /// **Mutation caught:** the routed shape kept whole (each card holding all sixteen key heads), a grid cut for it,
    /// a share of two key heads admitted, or its query and key planes cut by heads before their whole-vector norm.
    #[test]
    fn the_routed_engines_cache_is_split_by_key_heads() {
        let routed = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 16,
            query_heads: 16,
            kv_heads: 16,
            head_dim: 128,
            recurrence: None,
        };
        assert!(routed.routed());
        let none = AttentionInputs::of_cache(false, false);
        assert_eq!(attention_split(&routed, 2, none).label(), "key-heads 8,8");
        assert_eq!(cache_key_heads(&routed, 2, none), [8, 8]);
        assert_eq!(cache_key_heads(&routed, 4, none), [4; 4]);
        assert_eq!(busiest_cache_share(&routed, 4, none), (4, 1));
        for ranks in [3, 5, 6, 7, 8] {
            assert!(
                matches!(
                    attention_split(&routed, ranks, none),
                    AttentionSplit::Whole(_)
                ),
                "{ranks}"
            );
        }
        // the narrow cache keeps it whole, as every engine's
        assert_eq!(
            attention_split(&routed, 2, AttentionInputs::of_cache(true, false)),
            AttentionSplit::Whole(WholeAttention::NarrowCache)
        );
        // a grouped attention-only shape of the hybrid engine is not the routed one
        assert!(
            !ShapeFacts {
                kv_heads: 4,
                ..routed
            }
            .routed()
        );
    }

    /// **No group holds its attention or cache whole on a rank** (the owner's rule): a group whose layout keeps the
    /// cache whole is refused by name, whatever the reason (a shape without a split program, the narrow cache, a
    /// diagnostic, a routed group past its shares), and one card and a split are not; the Qwen3.5 small gated shapes
    /// keep their whole road until their share programs land.
    ///
    /// **Mutation caught:** a reason left out of the refusal (the narrow cache or a diagnostic served whole), one card
    /// refused, or a small gated pair left without a road.
    #[test]
    fn no_group_holds_its_cache_whole_on_a_rank() {
        let recurrence = Some(RecurrenceFacts {
            value_heads: 16,
            key_heads: 16,
            state: 128,
        });
        let routed = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 16,
            query_heads: 16,
            kv_heads: 16,
            head_dim: 128,
            recurrence: None,
        };
        let none = AttentionInputs::default();
        assert_eq!(whole_cache_refusal(&routed, 1, none), None);
        assert_eq!(whole_cache_refusal(&routed, 2, none), None);
        for ranks in [3, 5, 8] {
            let why = whole_cache_refusal(&routed, ranks, none).expect("refused");
            assert!(why.contains("never whole"), "{why}");
        }
        let narrow = whole_cache_refusal(&routed, 2, AttentionInputs::of_cache(true, false))
            .expect("the narrow cache refused");
        assert!(narrow.contains("narrow-cache"), "{narrow}");
        // an attention-only shape of the hybrid engine no split program reads (Qwen3 0.6B's heads)
        let plain = ShapeFacts {
            query_heads: 16,
            kv_heads: 8,
            ..routed
        };
        let why = whole_cache_refusal(&plain, 2, none).expect("refused");
        assert!(why.contains("shape-has-no-split-program"), "{why}");
        // the grouped plain attention (Qwen3-Reranker 4B) splits on a pair and a group of four, and is refused past them
        let reranker = ShapeFacts {
            query_heads: 32,
            ..plain
        };
        assert_eq!(whole_cache_refusal(&reranker, 2, none), None);
        assert_eq!(whole_cache_refusal(&reranker, 4, none), None);
        assert!(whole_cache_refusal(&reranker, 8, none).is_some());
        // the small gated shapes (Qwen3.5 0.8B: 8 query heads over 2 of 256) split on a pair and are refused past it:
        // no whole road is left
        let small = ShapeFacts {
            query_heads: 8,
            kv_heads: 2,
            head_dim: ATTENTION_SHARE_HEAD_DIM,
            recurrence,
            ..routed
        };
        assert_eq!(whole_cache_refusal(&small, 2, none), None);
        assert!(whole_cache_refusal(&small, 4, none).is_some());
    }

    /// **Qwen3.5's small hybrids split their cache by key heads** (0.8B: 8 gated query heads over 2 key heads of 256;
    /// 4B: 16 over 4; the owner's rule that a group's cache is never whole on a rank): one or two key heads a card, four
    /// gated query heads each (the 0.8B on a pair, the 4B on two to four cards), never a grid, and every other count
    /// refused by name.
    ///
    /// **Mutation caught:** the whole road kept for these shapes, a grid cut for them, a share of three or four key heads
    /// admitted, or their query rows read without the gate.
    #[test]
    fn the_small_hybrids_caches_are_split_by_key_heads() {
        let recurrence = Some(RecurrenceFacts {
            value_heads: 16,
            key_heads: 16,
            state: 128,
        });
        let small = |query_heads, kv_heads| ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 24,
            query_heads,
            kv_heads,
            head_dim: 256,
            recurrence,
        };
        let none = AttentionInputs::of_cache(false, false);
        let (tiny, four) = (small(8, 2), small(16, 4));
        assert_eq!(attention_split(&tiny, 2, none).label(), "key-heads 1,1");
        assert_eq!(attention_split(&four, 2, none).label(), "key-heads 2,2");
        assert_eq!(attention_split(&four, 3, none).label(), "key-heads 1,1,2");
        assert_eq!(attention_split(&four, 4, none).label(), "key-heads 1,1,1,1");
        for (shape, ranks) in [(tiny, 2), (four, 2), (four, 3), (four, 4)] {
            assert_eq!(whole_cache_refusal(&shape, ranks, none), None, "{ranks}");
        }
        for (shape, ranks) in [(tiny, 3), (tiny, 4), (four, 5), (four, 8)] {
            assert!(
                matches!(
                    attention_split(&shape, ranks, none),
                    AttentionSplit::Whole(_)
                ),
                "{ranks}"
            );
            assert!(
                whole_cache_refusal(&shape, ranks, none).is_some(),
                "{ranks}"
            );
        }
    }

    /// **The reranker's cache is split by key heads** (Qwen3-Reranker 4B: 32 query heads over 8 key heads of 128, no
    /// recurrence, no gate; the owner's rule that a group's cache is never whole on every rank): four key heads a card on
    /// a pair, two on a group of four, its query planes cut by heads with no gate rows, and whole by name where no share
    /// program exists (three and five to eight cards: one key head a card has no append, and there is no grid).
    ///
    /// **Mutation caught:** the shape kept whole (each card holding all eight key heads), a grid cut for it, a share of
    /// one key head admitted, or its query rows read as gated (twice the head width a head).
    #[test]
    fn the_rerankers_cache_is_split_by_key_heads() {
        let reranker = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 36,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            recurrence: None,
        };
        assert!(reranker.plain_grouped() && !reranker.routed());
        let none = AttentionInputs::of_cache(false, false);
        assert_eq!(attention_split(&reranker, 2, none).label(), "key-heads 4,4");
        assert_eq!(cache_key_heads(&reranker, 2, none), [4, 4]);
        assert_eq!(cache_key_heads(&reranker, 4, none), [2; 4]);
        for ranks in [3, 5, 6, 7, 8] {
            assert!(
                matches!(
                    attention_split(&reranker, ranks, none),
                    AttentionSplit::Whole(_)
                ),
                "{ranks}"
            );
        }
        assert_eq!(
            attention_split(&reranker, 2, AttentionInputs::of_cache(true, false)),
            AttentionSplit::Whole(WholeAttention::NarrowCache)
        );
        // a recurrent shape of the same heads is not the plain one
        assert!(
            !ShapeFacts {
                recurrence: Some(RecurrenceFacts {
                    value_heads: 32,
                    key_heads: 16,
                    state: 128,
                }),
                ..reranker
            }
            .plain_grouped()
        );
    }

    /// **A group whose feed-forward cannot give every card a unit is refused by name, and a
    /// recurrence that cannot stays whole on every card** (ADR-0049 slice S24-6): five units of 256
    /// rows over six to eight cards, and a recurrence of three two-head units over four cards.
    ///
    /// **Mutation caught:** a rank given an empty share (a card that computes nothing yet waits on
    /// the exchange), or a group refused for a recurrence it can run whole.
    #[test]
    fn a_group_wider_than_its_units_is_refused_or_kept_whole() {
        let mut narrow = qwen38();
        narrow.layers[0].ffn_gate.rows = 256 * 5;
        narrow.layers[0].ffn_up.rows = 256 * 5;
        narrow.layers[0].ffn_down.columns = 256 * 5;
        let layer = narrow.layers[0];
        assert_eq!(
            narrow.feed_forward_rows(&layer, 4, 5).unwrap(),
            1_024..1_280
        );
        for ranks in 6..=8 {
            let refusal = narrow
                .feed_forward_rows(&layer, 0, ranks)
                .unwrap_err()
                .to_string();
            assert!(
                refusal.contains(&format!("5 units do not give each of {ranks} cards one")),
                "{refusal}"
            );
        }
        // three two-head units of 128 split over three cards and not over four, where the
        // residency rule and the backend's `HeadSplit::of` both keep the recurrence whole
        assert!(crate::partition::recurrence_shares(6, 2, 128, 3).is_ok());
        assert!(crate::partition::recurrence_shares(6, 2, 128, 4).is_err());
        let qwen = qwen38();
        assert!(qwen.recurrence_share(7, 8).is_some(), "24 units over eight");
    }

    /// **The recurrence splits all or none**: one recurrent layer whose `ssm_out` is `Q4_K` keeps
    /// every recurrent layer whole, as the backend's split does; a partial mixer too; and a pair's
    /// odd count of feed-forward units is refused, as main refused it.
    #[test]
    fn a_recurrence_one_layer_cannot_cut_stays_whole() {
        let mut model = qwen38();
        assert!(model.recurrence_share(0, 2).is_some());
        if let Some(mixer) = model.layers[5].mixer.as_mut() {
            mixer.out.class = PlaneClass::Q4;
        }
        assert!(model.recurrence_share(0, 2).is_none());
        let feed_forward = 64 * 3 * 17_408 * 20 * 136_u64;
        assert_eq!(
            model.rank_weight_bytes(1, 2, false).unwrap(),
            model.arena_bytes - feed_forward / 2
        );
        let mut partial = qwen38();
        partial.layers[0].partial_mixer = true;
        assert!(partial.recurrence_share(0, 2).is_none());
        let mut odd = qwen38();
        odd.layers[0].ffn_gate.rows = 256 * 67;
        odd.layers[0].ffn_up.rows = 256 * 67;
        odd.layers[0].ffn_down.columns = 256 * 67;
        assert!(odd.split_runs(0, 2, false).is_err());
    }

    /// **A rank holds the recurrent state of its own value heads only, for any group size, and
    /// every head where the recurrence stays whole** (TF-P02-099): Qwen 3.8's 48 heads are 24 a
    /// rank of a pair, 16 of three, 6 of eight, the ranks' heads tile the model's in order, and the
    /// busiest rank is what a group's working set is cut at; a recurrence one layer cannot cut, or
    /// a model with none, keeps every head (or none) on every rank.
    ///
    /// **Mutation caught:** a rank holding the whole state while it walks a share (the waste this
    /// rule removes), a share that skips or repeats a head, or the busiest rank read as the least.
    #[test]
    fn a_rank_holds_the_state_of_the_heads_it_walks() {
        let model = qwen38();
        for ranks in 1..=8 {
            let held: Vec<Range<usize>> = (0..ranks)
                .map(|rank| model.held_state_heads(rank, ranks).unwrap())
                .collect();
            let mut next = 0;
            for heads in &held {
                assert_eq!(heads.start, next, "{ranks}: {held:?}");
                next = heads.end;
            }
            assert_eq!(next, 48, "{ranks}: {held:?}");
            let busiest = held.iter().map(ExactSizeIterator::len).max().unwrap();
            assert_eq!(model.busiest_state_heads(ranks), Some(busiest));
            if ranks > 1 && model.recurrence_share(0, ranks).is_some() {
                assert!(busiest < 48, "{ranks}: a split rank holds its share alone");
            }
        }
        assert_eq!(model.held_state_heads(0, 2), Some(0..24));
        assert_eq!(model.held_state_heads(1, 2), Some(24..48));
        assert_eq!(model.busiest_state_heads(2), Some(24));
        assert_eq!(model.busiest_state_heads(8), Some(6));
        let mut whole = qwen38();
        if let Some(mixer) = whole.layers[5].mixer.as_mut() {
            mixer.out.class = PlaneClass::Q4;
        }
        assert_eq!(whole.held_state_heads(1, 2), Some(0..48));
        assert_eq!(whole.busiest_state_heads(2), Some(48));
        assert_eq!(bielik().held_state_heads(0, 2), None);
        assert_eq!(bielik().busiest_state_heads(2), None);
    }

    /// A row-major `Q4_K` plane (144 bytes a 256-column step), the dense profile's resident form.
    fn q4_row_major(offset: u64, rows: usize, columns: usize) -> ShardTensor {
        ShardTensor {
            offset,
            length: rows as u64 * (columns / 256) as u64 * 144,
            rows,
            columns,
            class: PlaneClass::Q4,
            interleaved: false,
        }
    }

    /// **OLMoE's routed layers at full scale, interleaved `Q4_K`** (ADR-0049 amendment of
    /// 2026-12-07): 16 layers of a 2,048-wide model, 16 query heads over 16 key heads of 128, and
    /// three expert tensors of 64 planes each (gate and up 1,024 by 2,048, down 2,048 by 1,024).
    fn olmoe() -> ShardModel {
        let mut at = 0_u64;
        let mut next = |rows: usize, columns: usize, planes: usize| {
            let one = q4_row_major(at, rows, columns);
            let tensor = ShardTensor {
                length: one.length * planes as u64,
                interleaved: true,
                ..one
            };
            at += tensor.length;
            tensor
        };
        let layers = (0..16)
            .map(|_| ShardLayer {
                attention: Some(ShardAttention {
                    query: next(2_048, 2_048, 1),
                    key: Some(next(2_048, 2_048, 1)),
                    value: Some(next(2_048, 2_048, 1)),
                    output: Some(next(2_048, 2_048, 1)),
                    gate: None,
                }),
                ffn_gate: next(1_024, 2_048, 64),
                ffn_up: next(1_024, 2_048, 64),
                ffn_down: next(2_048, 1_024, 64),
                experts: 64,
                mixer: None,
                partial_mixer: false,
                shared: None,
            })
            .collect();
        ShardModel {
            engine: ShardEngine::Hybrid,
            arena_bytes: at,
            layers,
            shape: ShapeFacts {
                layer_kinds: None,
                engine: ShardEngine::Hybrid,
                layers: 16,
                query_heads: 16,
                kv_heads: 16,
                head_dim: 128,
                recurrence: None,
            },
        }
    }

    /// **A routed stream's rank holds its share of the shared expert's width beside every expert's** (ADR-0068 beside
    /// ADR-0049; numbers written out): Qwen4-35B-A3B's 512-wide shared expert of a 2,048-wide model, a pair's rank
    /// keeping 256 of its gate's and up's rows and one of its down plane's two steps, so the shared expert's bytes
    /// halve with the experts'.
    ///
    /// **Mutation caught:** the shared expert kept whole on every card (its bytes not halved), or its down plane cut
    /// by rows.
    #[test]
    fn a_routed_streams_rank_holds_its_share_of_the_shared_expert() {
        let mut model = olmoe();
        let mut at = model.arena_bytes;
        let mut next = |rows: usize, columns: usize| {
            let tensor = q4_row_major(at, rows, columns);
            at += tensor.length;
            tensor
        };
        let shared_bytes = 3 * 512 * 8 * 144_u64;
        for layer in &mut model.layers {
            layer.shared = Some([next(512, 2_048), next(512, 2_048), next(2_048, 512)]);
        }
        model.arena_bytes = at;
        let without = olmoe()
            .rank_weight_bytes(0, 2, AttentionCut::Whole)
            .expect("a routed rank");
        for rank in 0..2 {
            assert_eq!(
                model
                    .rank_weight_bytes(rank, 2, AttentionCut::Whole)
                    .expect("a stream's rank"),
                without + 16 * shared_bytes / 2,
                "rank {rank}"
            );
            assert_eq!(
                model
                    .shared_rows(&model.layers[0], rank, 2)
                    .expect("its rows"),
                rank * 256..(rank + 1) * 256
            );
        }
    }

    /// **A routed stream's pair splits its attention and cache by key head** (ADR-0049 amendment of 2026-12-11; numbers
    /// written out): Qwen4-35B-A3B's 16 query heads over 2 key heads of 256 give each card of a pair one key head and its
    /// eight query heads; four cards, which would need a grid the routed stream's engine does not run, and the narrow
    /// cache keep it whole (the engine then refuses the group by name).
    ///
    /// **Mutation caught:** the stream's share group read as the hybrid's six (its attention kept whole on a pair), or a
    /// grid placed past the key heads.
    #[test]
    fn a_routed_streams_pair_splits_its_attention_by_key_head() {
        let shape = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 40,
            query_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            recurrence: Some(RecurrenceFacts {
                value_heads: 32,
                key_heads: 16,
                state: 128,
            }),
        };
        let inputs = AttentionInputs::default();
        let AttentionSplit::KeyHeads(shares) = attention_split(&shape, 2, inputs) else {
            panic!("a pair splits by key head");
        };
        assert_eq!(
            shares
                .iter()
                .map(|share| (share.query.clone(), share.key.clone()))
                .collect::<Vec<_>>(),
            vec![(0..8, 0..1), (8..16, 1..2)]
        );
        assert_eq!(cache_key_heads(&shape, 2, inputs), vec![1, 1]);
        assert_eq!(
            attention_split(&shape, 4, inputs),
            AttentionSplit::Whole(WholeAttention::GridEngine)
        );
        assert_eq!(
            attention_split(&shape, 2, AttentionInputs::of_cache(true, false)),
            AttentionSplit::Whole(WholeAttention::NarrowCache)
        );
    }

    /// **A routed stream's joined recurrent projection is its two planes** (`[q k v | z]`, ADR-0068): Qwen4-35B-A3B's
    /// 16 key heads and 32 value heads of 128, 8,192 projection rows then 4,096 gate rows of one `Q8_0` plane.
    ///
    /// **Mutation caught:** the gate read from the plane's start, or the projection's rows counted without the
    /// key heads' two groups.
    #[test]
    fn a_joined_recurrent_projection_is_its_two_planes() {
        let shape = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 40,
            query_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            recurrence: Some(RecurrenceFacts {
                value_heads: 32,
                key_heads: 16,
                state: 128,
            }),
        };
        let row = 2_048 / 32 * 34;
        let joined = ShardTensor {
            offset: 4_096,
            length: 12_288 * row,
            rows: 12_288,
            columns: 2_048,
            class: PlaneClass::Q8,
            interleaved: false,
        };
        let (qkv, gate) = joined_qkv_gate(&joined, &shape).expect("the two planes");
        assert_eq!(
            (qkv.offset, qkv.rows, qkv.length),
            (4_096, 8_192, 8_192 * row)
        );
        assert_eq!(
            (gate.offset, gate.rows, gate.length),
            (4_096 + 8_192 * row, 4_096, 4_096 * row)
        );
        assert!(
            joined_qkv_gate(
                &ShardTensor {
                    rows: 12_000,
                    ..joined
                },
                &shape
            )
            .is_err(),
            "a plane of other rows"
        );
    }

    /// **A routed rank holds its share of every expert's width and the attention whole**
    /// (ADR-0049 amendment of 2026-12-07; numbers written out): of each of the 64 planes, a pair's
    /// rank keeps 512 of the gate's and the up's 1,024 rows (one run each) and two of the down
    /// plane's four steps (one run a 32-row group, 64 groups), so a layer's expert bytes halve and
    /// its 4 · 2,048 · 8 · 144 attention bytes stay; rank 1's first gate run starts half a plane in.
    ///
    /// **Mutation caught:** the expert tensor read as one plane (one run, the half of the experts
    /// rather than of every expert), or an expert's runs at the wrong stride.
    #[test]
    fn a_routed_rank_holds_its_share_of_every_experts_width() {
        let model = olmoe();
        let attention = 4 * 2_048 * 8 * 144_u64;
        let plane = 1_024 * 8 * 144_u64;
        let experts = 3 * 64 * plane;
        assert_eq!(model.arena_bytes, 16 * (attention + experts));
        for rank in 0..2 {
            assert_eq!(
                model
                    .rank_weight_bytes(rank, 2, AttentionCut::Whole)
                    .expect("a routed rank"),
                16 * (attention + experts / 2),
                "rank {rank}"
            );
        }
        let runs = model
            .split_runs(1, 2, AttentionCut::Whole)
            .expect("the runs");
        // the three expert tensors of each layer, nothing of the attention
        assert_eq!(runs.len(), 16 * 3);
        let gate = &model.layers[0].ffn_gate;
        assert_eq!(runs[0].kept.len(), 64);
        assert_eq!(
            runs[0].kept[0],
            (gate.offset + plane / 2, gate.offset + plane)
        );
        assert_eq!(
            runs[0].kept[63],
            (
                gate.offset + 63 * plane + plane / 2,
                gate.offset + 64 * plane
            )
        );
        assert_eq!(runs[2].kept.len(), 64 * 64);
        assert_eq!(
            runs[2].kept.iter().map(|(a, b)| b - a).sum::<u64>(),
            64 * plane / 2
        );
    }

    /// **Bielik 7B v3's split tensors at full scale** (the dense engine; every plane row-major
    /// `Q4_K` here, where the file's `ffn_down` is `Q6_K`): 40 layers of a 4,096-wide model with an
    /// 11,264-wide feed-forward (44 units of 256) over 32 query heads and 8 key heads of 128, the
    /// head and the embedding past the layers.
    fn bielik() -> ShardModel {
        let mut at = 0_u64;
        let mut next = |rows: usize, columns: usize| {
            let tensor = q4_row_major(at, rows, columns);
            at += tensor.length;
            tensor
        };
        let layers = (0..40)
            .map(|_| ShardLayer {
                attention: Some(ShardAttention {
                    query: next(4_096, 4_096),
                    key: Some(next(1_024, 4_096)),
                    value: Some(next(1_024, 4_096)),
                    output: Some(next(4_096, 4_096)),
                    gate: None,
                }),
                ffn_gate: next(11_264, 4_096),
                ffn_up: next(11_264, 4_096),
                ffn_down: next(4_096, 11_264),
                experts: 1,
                mixer: None,
                partial_mixer: false,
                shared: None,
            })
            .collect();
        ShardModel {
            engine: ShardEngine::Dense,
            arena_bytes: at + 2 * 32_128 * 16 * 144,
            layers,
            shape: ShapeFacts {
                layer_kinds: None,
                engine: ShardEngine::Dense,
                layers: 40,
                query_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                recurrence: None,
            },
        }
    }

    /// **A dense rank holds its floor share of every feed-forward and, where its attention splits,
    /// of the attention; every other byte whole** (ADR-0049 slices S24-5 and S24-7b; numbers written
    /// out): a feed-forward unit is 256 rows of the gate and the up projection and one 256-column
    /// step of each of the down projection's 4,096 rows, `3 · 256 · 16 · 144` bytes a layer, and
    /// Bielik's 44 units go 22/22 over a pair, 14/15/15 over three cards, 11 each over four,
    /// 8/9/9/9/9 over five and 5/6/5/6/5/6/5/6 over eight. A key head is its four query heads' 512
    /// rows of `attn_q` and its 128 rows of each of `attn_k` and `attn_v` — `768 · 16 · 144` bytes a
    /// layer, exactly a feed-forward unit here — and past a pair its query heads' two steps of each
    /// of `attn_output`'s 4,096 rows; its key heads go `4, 4`, `2, 3, 3`, two each, `1, 2, 1, 2, 2`
    /// and one each.
    ///
    /// **Mutation caught:** the dense engine kept whole (the S24-4 rule), a rank keeping another's
    /// rows, a dense query head's rows read with a gate beside them (the hybrid rule), the output
    /// projection cut on a pair, or the attention cut where it was not asked for.
    #[test]
    fn a_dense_rank_holds_its_floor_share_of_every_feed_forward() {
        let model = bielik();
        let unit = 3 * 256 * 16 * 144_u64 * 40;
        assert_eq!(unit, 70_778_880);
        let feed_forward = 44 * unit;
        let key_head = 768 * 16 * 144_u64 * 40;
        assert_eq!(key_head, unit);
        let output_head = 4_096 * 2 * 144_u64 * 40;
        for (ranks, shares, keys) in [
            (2, vec![22_u64, 22], vec![4_u64, 4]),
            (3, vec![14, 15, 15], vec![2, 3, 3]),
            (4, vec![11, 11, 11, 11], vec![2, 2, 2, 2]),
            (5, vec![8, 9, 9, 9, 9], vec![1, 2, 1, 2, 2]),
            (8, vec![5, 6, 5, 6, 5, 6, 5, 6], vec![1; 8]),
        ] {
            for (rank, units) in shares.iter().enumerate() {
                assert_eq!(
                    model.rank_weight_bytes(rank, ranks, false).unwrap(),
                    model.arena_bytes - feed_forward + units * unit,
                    "rank {rank} of {ranks}, attention whole"
                );
                let output = if ranks > 2 {
                    (8 - keys[rank]) * output_head
                } else {
                    0
                };
                assert_eq!(
                    model.rank_weight_bytes(rank, ranks, true).unwrap(),
                    model.arena_bytes - feed_forward + units * unit
                        - (8 - keys[rank]) * key_head
                        - output,
                    "rank {rank} of {ranks}, attention split"
                );
            }
            // the ranks' kept runs of every split tensor are disjoint and cover it
            let all: Vec<Vec<SplitRuns>> = (0..ranks)
                .map(|rank| model.split_runs(rank, ranks, true).unwrap())
                .collect();
            assert_eq!(
                all[0].len(),
                if ranks > 2 { 7 * 40 } else { 6 * 40 },
                "the feed-forward's three planes and the attention's three (four past a pair)"
            );
            for tensor in 0..all[0].len() {
                let extent = all[0][tensor].extent;
                let mut both: Vec<(u64, u64)> = all
                    .iter()
                    .flat_map(|runs| runs[tensor].kept.iter().copied())
                    .collect();
                both.sort_unstable();
                assert!(
                    both.windows(2).all(|pair| pair[0].1 <= pair[1].0),
                    "disjoint"
                );
                assert!(subtract(&[extent], &both).is_empty(), "covered");
                assert_eq!(bytes(&both), extent.1 - extent.0);
            }
            assert_eq!(
                model.busiest_weight_bytes(ranks, false).unwrap(),
                model.arena_bytes - feed_forward + shares.iter().max().unwrap() * unit
            );
        }
        // a row-major down plane's share is one run a row, packed: 4,096 runs of 14 steps
        let runs = model.split_runs(0, 3, false).unwrap();
        assert_eq!(runs[2].kept.len(), 4_096);
        assert_eq!(runs[2].kept[0].1 - runs[2].kept[0].0, 14 * 144);
        // a pair's odd count of units (Llama 7B's 11,008 is 43) is refused, as main refused it;
        // three cards take it
        let mut odd = bielik();
        for layer in &mut odd.layers {
            layer.ffn_gate = q4_row_major(layer.ffn_gate.offset, 11_008, 4_096);
            layer.ffn_up = q4_row_major(layer.ffn_up.offset, 11_008, 4_096);
            layer.ffn_down = q4_row_major(layer.ffn_down.offset, 4_096, 11_008);
        }
        assert!(odd.split_runs(0, 2, false).is_err());
        let shares: Vec<usize> = (0..3)
            .map(|rank| {
                let rows = odd.feed_forward_rows(&odd.layers[0], rank, 3).unwrap();
                rows.len() / 256
            })
            .collect();
        assert_eq!(shares, [14, 14, 15]);
        // **a dense plane of any encoding its products read is split** (Q8_0, F16, BF16: the
        // dense engine has no class rule), and its units are 256 rows whatever the tile
        for class in [PlaneClass::Q8, PlaneClass::Other, PlaneClass::Bf16] {
            let mut other = model.clone();
            for layer in &mut other.layers {
                for plane in [&mut layer.ffn_gate, &mut layer.ffn_up, &mut layer.ffn_down] {
                    plane.class = class;
                }
            }
            assert_eq!(
                other.rank_weight_bytes(1, 2, false).unwrap(),
                other.arena_bytes - feed_forward / 2,
                "{class:?}"
            );
        }
        // the hybrid engine refuses a class its feed-forward products do not split (`F16`), and splits a `Q8_0` one
        // (the reranker's)
        let mut hybrid = qwen38();
        hybrid.layers[0].ffn_up.class = PlaneClass::Other;
        assert!(hybrid.rank_weight_bytes(0, 2, false).is_err());
        hybrid.layers[0].ffn_up.class = PlaneClass::Q8;
        assert!(hybrid.rank_weight_bytes(0, 2, false).is_ok());
    }

    /// **A split's piece is what its kept runs pack into** ([`SplitRuns::rows`] and
    /// [`SplitRuns::columns`]): over every split tensor of Qwen 3.8 (MXFP4, its recurrence and
    /// attention split, the output projection cut past a pair), Bielik 7B (row-major `Q4_K`) and
    /// OLMoE's 64 expert planes (interleaved `Q4_K`), a rank's kept bytes are its piece's rows of its
    /// columns' steps, every plane; a row share keeps the tensor's columns, a contraction share its
    /// rows. Written out for Bielik's pair: rank 1's `ffn_gate` piece is 5,632 rows of 4,096 and its
    /// `ffn_down` piece 4,096 rows of 5,632.
    ///
    /// **Mutation caught:** a contraction share stated in steps rather than columns, a row share
    /// stated with the tensor's rows, or `attn_qkv`'s replicated query and key rows left out of its
    /// piece.
    #[test]
    fn a_splits_piece_is_what_its_runs_pack_into() {
        for (model, step, experts, cut) in [
            (qwen38(), 136_u64, 1_u64, AttentionCut::Split),
            (bielik(), 144, 1, AttentionCut::Split),
            (bielik(), 144, 1, AttentionCut::Whole),
            (olmoe(), 144, 64, AttentionCut::Whole),
        ] {
            for ranks in 2..=4 {
                for rank in 0..ranks {
                    let Ok(runs) = model.split_runs(rank, ranks, cut) else {
                        // OLMoE's 1,024 rows are four units, which three cards do not divide
                        assert_eq!(ranks, 3);
                        continue;
                    };
                    for split in runs {
                        assert_eq!(
                            bytes(&split.kept),
                            experts * (split.rows * split.columns / 256) as u64 * step,
                            "{:?} rank {rank} of {ranks}",
                            split.extent
                        );
                    }
                }
            }
        }
        let runs = bielik().split_runs(1, 2, AttentionCut::Split).unwrap();
        assert_eq!((runs[0].rows, runs[0].columns), (5_632, 4_096));
        assert_eq!((runs[2].rows, runs[2].columns), (4_096, 5_632));
        // the pair's query heads: 16 of 128 rows, every column; the output projection stays whole
        assert_eq!((runs[3].rows, runs[3].columns), (2_048, 4_096));
        assert_eq!(runs.len(), 6 * 40);
    }

    /// **The attention splits only where nothing keeps it whole**: the pair's shape over a
    /// half-precision or FP8 cache, never over the narrow int4/fp8-e4m3 cache or under a
    /// diagnostic the backend reads.
    ///
    /// **Mutation caught:** any input ignored (the host would charge a split the card does not
    /// make).
    #[test]
    fn a_narrow_cache_or_a_diagnostic_keeps_the_attention_whole() {
        let shape = qwen38().shape;
        let none = AttentionInputs::default();
        assert!(attention_splits(&shape, 2, none));
        for inputs in [
            AttentionInputs {
                narrow_cache: true,
                ..none
            },
            AttentionInputs {
                replicated: true,
                ..none
            },
            AttentionInputs {
                vector_attention: true,
                ..none
            },
            AttentionInputs {
                one_kv_head: true,
                ..none
            },
        ] {
            assert!(!attention_splits(&shape, 2, inputs), "{inputs:?}");
        }
        let mut dense = shape;
        dense.recurrence = None;
        assert!(!attention_splits(&dense, 2, none));
    }

    /// **A rank's ranges are its stage's less the split bytes it does not keep**, merged: a base
    /// that stops short of a tensor cuts it, and adjacent kept bytes are one range.
    #[test]
    fn a_ranks_ranges_are_its_base_less_its_holes() {
        assert_eq!(
            subtract(&[(0, 100)], &[(10, 20), (30, 40)]),
            [(0, 10), (20, 30), (40, 100)]
        );
        assert_eq!(
            subtract(&[(0, 15), (35, 50)], &[(10, 20), (30, 40)]),
            [(0, 10), (40, 50)]
        );
        assert_eq!(subtract(&[(0, 10), (10, 20)], &[]), [(0, 20)]);
        let model = qwen38();
        let ranges = model
            .rank_ranges(&[(0, model.arena_bytes)], 1, 2, true)
            .unwrap();
        // the arena less half of the 9,091,153,920 + 2,406,481,920 + 623,902,720 split bytes
        assert_eq!(
            bytes(&ranges),
            model.arena_bytes - (9_091_153_920 + 2_406_481_920 + 623_902_720) / 2
        );
        assert!(ranges.windows(2).all(|pair| pair[0].1 < pair[1].0));
        assert_eq!(
            ranges.last().unwrap().1,
            model.arena_bytes,
            "the tail is whole"
        );
    }

    /// **Row runs of an interleaved tensor lie on whole groups; a range that cuts one, leaves the
    /// tensor, or a tensor that is not whole rows is refused.**
    #[test]
    fn runs_that_cut_a_group_or_leave_the_tensor_are_refused() {
        let tensor = mxfp4(0, 256, 512);
        assert!(tensor.row_runs(std::slice::from_ref(&(16..64))).is_err());
        assert!(tensor.row_runs(std::slice::from_ref(&(0..288))).is_err());
        assert!(tensor.step_runs(&(1..3)).is_err());
        assert!(tensor.step_runs(&(1..1)).is_err());
        let mut short = tensor;
        short.length -= 1;
        assert!(short.row_runs(std::slice::from_ref(&(0..32))).is_err());
        assert_eq!(
            tensor.row_runs(std::slice::from_ref(&(32..64))).unwrap(),
            [(32 * 272, 64 * 272)]
        );
    }

    /// **The exchange a card of a group holds**: the pair's 256 MiB and 192 MiB for every sender
    /// past it (two slots and one intermediate sum of the rank tree); no group of one.
    ///
    /// **Mutation caught:** the tree's intermediate sum left out of a sender's bytes.
    #[test]
    fn the_exchange_grows_by_a_senders_slots() {
        assert_eq!(exchange_bytes(2).unwrap(), 256 << 20);
        assert_eq!(exchange_bytes(4).unwrap(), (256 << 20) + 2 * (192 << 20));
        assert!(exchange_bytes(1).is_err());
    }

    /// **A rank's block is the whole block over the key heads it does not cache and the slices it
    /// does not hold** (ABI 23): Qwen 3.8's four key heads, a whole block of `2·P` — the pair's
    /// two key heads a card cost `P`, three cards' busiest `1, 1, 2` the same, four one each `P/2`,
    /// a grid of five (every key head, a fifth of the blocks) `2P/5` rounded up, six two key heads
    /// for a third `P/3`, seven every key head for a seventh, eight one key head for a half `P/4`;
    /// the FP8 cache keeps a grid whole (`2P`); a narrow cache or a diagnostic keeps every group
    /// whole. Bielik 7B's eight key heads: `4, 4` half, `2, 3, 3`'s busiest three eighths, two a
    /// quarter, `1, 2, 1, 2, 2` a quarter, one an eighth.
    ///
    /// **Mutation caught:** a grid card charged its whole row (slices ignored), the least loaded
    /// card's share taken for the group's, or the figure rounded down.
    #[test]
    fn a_ranks_block_is_its_share_of_the_whole_block() {
        const P: u64 = 64 << 10;
        let busiest = |facts: &ShapeFacts, ranks: usize, inputs: AttentionInputs| {
            let (keys, slices) = busiest_cache_share(facts, ranks, inputs);
            rank_block_bytes(2 * P, facts.kv_heads, keys, slices)
        };
        let hybrid = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Hybrid,
            layers: 64,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            recurrence: Some(RecurrenceFacts {
                value_heads: 48,
                key_heads: 16,
                state: 128,
            }),
        };
        let none = AttentionInputs::default();
        for (ranks, block) in [
            (2, P),
            (3, P),
            (4, P / 2),
            (5, (2 * P * 4).div_ceil(4 * 5)),
            (6, (2 * P * 2).div_ceil(4 * 3)),
            (7, (2 * P * 4).div_ceil(4 * 7)),
            (8, P / 4),
        ] {
            assert_eq!(busiest(&hybrid, ranks, none), block, "{ranks}");
        }
        assert_eq!(busiest(&hybrid, 5, none), 26_215);
        let fp8 = AttentionInputs {
            fp8_cache: true,
            ..none
        };
        for ranks in 5..=8 {
            assert_eq!(busiest(&hybrid, ranks, fp8), 2 * P);
        }
        let forced = AttentionInputs {
            grid_slices: Some(2),
            ..none
        };
        assert_eq!(busiest(&hybrid, 2, forced), P);
        assert_eq!(busiest(&hybrid, 4, forced), P / 2);
        for inputs in [
            AttentionInputs {
                narrow_cache: true,
                ..none
            },
            AttentionInputs {
                replicated: true,
                ..none
            },
        ] {
            for ranks in 2..=8 {
                assert_eq!(busiest(&hybrid, ranks, inputs), 2 * P);
            }
        }
        let dense = ShapeFacts {
            layer_kinds: None,
            engine: ShardEngine::Dense,
            layers: 40,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            recurrence: None,
        };
        for (ranks, block) in [
            (2, P),
            (3, P / 4 * 3),
            (4, P / 2),
            (5, P / 2),
            (6, P / 2),
            (7, P / 2),
            (8, P / 4),
        ] {
            assert_eq!(busiest(&dense, ranks, none), block, "{ranks}");
        }
    }

    /// **Qwen 3.8 27B as the own-heads cut reads it** (the NVIDIA engine's shape of the GGUF).
    fn qwen38_own_heads() -> OwnHeadsShape {
        OwnHeadsShape {
            layers: 64,
            interval: 4,
            hidden: 5_120,
            feed_forward: 17_408,
            vocabulary: 248_320,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            recurrence: RecurrenceFacts {
                value_heads: 48,
                key_heads: 16,
                state: 128,
            },
            taps: 4,
            row_tile: 16,
        }
    }

    /// **The arena rule's answers for Qwen 3.8 at two and four cards, written out** (the AMD
    /// backend's cut, which the own-heads cut beside it leaves as it was): the fixture's arena of
    /// 18,009,292,800 bytes, of which a card of a pair holds 11,948,523,520 and a card of four
    /// 8,717,598,720 — every key and query row of `attn_qkv` and the vocabulary head whole on each.
    ///
    /// **Mutation caught:** the own-heads cut leaking into the arena rule (a pair's card would hold
    /// fewer `attn_qkv` rows and a share of the head).
    #[test]
    fn the_arena_rule_holds_qwen38_as_it_did() {
        let model = qwen38();
        assert_eq!(model.arena_bytes, 18_009_292_800);
        for rank in 0..2 {
            assert_eq!(
                model.rank_weight_bytes(rank, 2, true).unwrap(),
                11_948_523_520
            );
        }
        for rank in 0..4 {
            assert_eq!(
                model.rank_weight_bytes(rank, 4, true).unwrap(),
                8_717_598_720
            );
        }
        let qkv = model.layers[0].mixer.unwrap().qkv;
        let runs = model.split_runs(1, 4, true).unwrap();
        assert_eq!(runs[3].kept[0], (qkv.offset, qkv.offset + 4_096 * 20 * 136));
    }

    /// **The own-heads cut of Qwen 3.8 27B at two and four cards, every share written out**: a
    /// card of `N` holds `17,408 / N` feed-forward rows, `48 / N` value heads and the key heads they
    /// read (`v mod 16`: a pair's card 16 of them, rank 1's from 8 round to 8; a card of four 12 distinct
    /// ones, rank 1's not a run), `24 / N` query heads over `4 / N` key/value heads, and `248,320 / N`
    /// rows of the vocabulary head. Its rows of `attn_qkv` are `3 · 128` a local key head (a pair:
    /// 7,168 of 10,240), of `attn_gate` its value heads' 128 each.
    ///
    /// **Mutation caught:** the key heads taken as a contiguous floor share of the key heads
    /// (`v · 16 / 48`), a key head read twice held once, the query rows counted without their gates,
    /// or the head kept whole.
    #[test]
    fn the_own_heads_cut_of_qwen38_at_two_and_four_cards() {
        let shape = qwen38_own_heads();
        let pair = shape.shares(2).unwrap();
        let four = shape.shares(4).unwrap();
        for (rank, share) in pair.iter().enumerate() {
            assert_eq!(share.feed_forward, 8_704 * rank..8_704 * (rank + 1));
            assert_eq!(share.value_heads, 24 * rank..24 * (rank + 1));
            assert_eq!(share.query_heads, 12 * rank..12 * (rank + 1));
            assert_eq!(share.kv_heads, 2 * rank..2 * (rank + 1));
            assert_eq!(share.head, 124_160 * rank..124_160 * (rank + 1));
            assert_eq!(share.value_rows(&shape), 3_072 * rank..3_072 * (rank + 1));
            assert_eq!(share.query_rows(&shape), 6_144 * rank..6_144 * (rank + 1));
            assert_eq!(share.kv_rows(&shape), 512 * rank..512 * (rank + 1));
            assert_eq!(
                share.output_columns(&shape),
                3_072 * rank..3_072 * (rank + 1)
            );
            let rows: usize = share.qkv_rows(&shape).iter().map(Range::len).sum();
            assert_eq!(rows, 7_168);
        }
        // 24 value heads read 16 key heads: each is held once (the kernel reads local key head j mod 16)
        assert_eq!(pair[0].key_heads, (0..16).collect::<Vec<usize>>());
        assert_eq!(
            pair[1].key_heads,
            (8..16).chain(0..8).collect::<Vec<usize>>()
        );
        for (rank, share) in four.iter().enumerate() {
            assert_eq!(share.feed_forward, 4_352 * rank..4_352 * (rank + 1));
            assert_eq!(share.value_heads, 12 * rank..12 * (rank + 1));
            assert_eq!(share.query_heads, 6 * rank..6 * (rank + 1));
            assert_eq!(share.kv_heads, rank..rank + 1);
            assert_eq!(share.head, 62_080 * rank..62_080 * (rank + 1));
            let rows: usize = share.qkv_rows(&shape).iter().map(Range::len).sum();
            assert_eq!(rows, 4_608);
        }
        assert_eq!(four[0].key_heads, (0..12).collect::<Vec<usize>>());
        assert_eq!(four[1].key_heads, [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            four[2].key_heads,
            (8..16).chain(0..4).collect::<Vec<usize>>()
        );
        assert_eq!(four[3].key_heads, (4..16).collect::<Vec<usize>>());
        // rank 1's attn_qkv: key heads 12..16 then 0..8 of the query rows, the same of the key
        // rows (2,048 past), then its value rows (4,096 past)
        let runs = four[1].qkv_rows(&shape);
        assert_eq!(runs.len(), 25);
        assert_eq!((runs[0].clone(), runs[4].clone()), (1_536..1_664, 0..128));
        assert_eq!(
            (runs[12].clone(), runs[16].clone()),
            (3_584..3_712, 2_048..2_176)
        );
        assert_eq!(runs[24], 4_096 + 1_536..4_096 + 3_072);
        // eight cards cannot divide four key/value heads; the rule refuses rather than replicate
        assert!(shape.shares(8).is_err());
    }

    /// **The weight bytes a card of the own-heads cut loads, written out** (Qwen 3.8 27B, MXFP4 at
    /// `17/32` bytes an element, the BF16 embedding and head at two, the f32 vectors at four):
    ///
    /// - a pair's card: MXFP4 7,002,890,240 (feed-forward 71,024,640 a layer; a recurrent layer
    ///   41,909,760: `attn_qkv` 25,067,520, `attn_gate` and `ssm_out` 8,355,840 each, `ssm_alpha`
    ///   and `ssm_beta` 65,280 each; an attention layer 27,852,800), padding 2,088,960 (eight zero
    ///   rows of each coefficient product a recurrent layer), BF16 3,814,195,200 (the embedding's
    ///   2,542,796,800 and 124,160 rows of the head), f32 9,786,368: 10,828,960,768 in all;
    /// - a card of four: MXFP4 3,501,445,120, padding 1,044,480 (four zero rows each), BF16
    ///   3,178,496,000, f32 6,242,816: 6,687,228,416 in all.
    ///
    /// **Mutation caught:** the padding counted as rows (or dropped), the head counted whole, a key
    /// head read twice counted once, or the attention output projection kept whole at a pair.
    #[test]
    fn a_card_of_the_own_heads_cut_loads_its_bytes_of_qwen38() {
        let shape = qwen38_own_heads();
        assert_eq!(mxfp4_bytes(17_408, 5_120).unwrap(), 47_349_760);
        assert_eq!(
            3 * mxfp4_bytes(8_704, 5_120).unwrap(),
            71_024_640,
            "a pair's feed-forward a layer"
        );
        assert_eq!(mxfp4_bytes(9_216, 5_120).unwrap(), 25_067_520);
        assert_eq!(mxfp4_bytes(5_120, 3_072).unwrap(), 8_355_840);
        assert_eq!(mxfp4_bytes(24, 5_120).unwrap(), 65_280);
        let expected = [
            (
                2,
                RankWeightBytes {
                    mxfp4: 6_735_503_360,
                    padding: 2_088_960,
                    bf16: 3_814_195_200,
                    f32: 8_213_504,
                },
                10_560_001_024,
            ),
            (
                4,
                RankWeightBytes {
                    mxfp4: 3_501_445_120,
                    padding: 1_044_480,
                    bf16: 3_178_496_000,
                    f32: 6_242_816,
                },
                6_687_228_416,
            ),
        ];
        for (ranks, bytes, total) in expected {
            for share in shape.shares(ranks).unwrap() {
                let held = shape.rank_weight_bytes(&share).unwrap();
                assert_eq!(held, bytes, "rank {} of {ranks}", share.rank);
                assert_eq!(held.total(), total);
            }
            assert_eq!(shape.busiest_weight_bytes(ranks).unwrap(), total);
        }
    }

    /// **Every split tensor of the own-heads cut is held once by the group** (two to four cards of
    /// Qwen 3.8, every rank count the partition core admits): the feed-forward rows, value heads,
    /// query heads, key/value heads and head rows of the ranks partition the whole, in rank order;
    /// every key head is read by some card, each card's local key heads are its value heads' modulo
    /// the key heads; and the ranks' MXFP4 bytes together are the whole model's 12,936,232,960 and,
    /// past it, exactly the query and key rows of the key heads held more than once.
    ///
    /// **Mutation caught:** a share overlapping or missing its neighbour, a key head no card holds,
    /// or a byte count that charges a split tensor to every card.
    #[test]
    fn the_own_heads_cut_holds_every_split_tensor_once() {
        let shape = qwen38_own_heads();
        let whole = |ranks: usize| shape.shares(ranks).unwrap();
        let tiles = |ranges: Vec<Range<usize>>, end: usize| {
            let mut at = 0;
            for range in ranges {
                assert_eq!(range.start, at);
                assert!(range.end > range.start);
                at = range.end;
            }
            assert_eq!(at, end);
        };
        // one card's planes: every key head once, nothing split
        let whole_mxfp4 = 64 * 3 * mxfp4_bytes(17_408, 5_120).unwrap()
            + 48 * (mxfp4_bytes(10_240, 5_120).unwrap()
                + mxfp4_bytes(6_144, 5_120).unwrap()
                + 2 * mxfp4_bytes(48, 5_120).unwrap()
                + mxfp4_bytes(5_120, 6_144).unwrap())
            + 16 * (mxfp4_bytes(12_288, 5_120).unwrap()
                + 2 * mxfp4_bytes(1_024, 5_120).unwrap()
                + mxfp4_bytes(5_120, 6_144).unwrap());
        assert_eq!(whole_mxfp4, 12_936_232_960);
        assert!(shape.shares(1).is_err());
        let key_row_pair = 2 * mxfp4_bytes(128, 5_120).unwrap();
        for ranks in 2..=4 {
            let shares = whole(ranks);
            let field = |pick: fn(&OwnHeadsShare) -> Range<usize>| -> Vec<Range<usize>> {
                shares.iter().map(pick).collect()
            };
            tiles(field(|share| share.feed_forward.clone()), 17_408);
            tiles(field(|share| share.value_heads.clone()), 48);
            tiles(field(|share| share.query_heads.clone()), 24);
            tiles(field(|share| share.kv_heads.clone()), 4);
            tiles(field(|share| share.head.clone()), 248_320);
            tiles(
                shares
                    .iter()
                    .map(|share| share.value_rows(&shape))
                    .collect(),
                6_144,
            );
            tiles(
                shares
                    .iter()
                    .map(|share| share.query_rows(&shape))
                    .collect(),
                12_288,
            );
            tiles(
                shares.iter().map(|share| share.kv_rows(&shape)).collect(),
                1_024,
            );
            tiles(
                shares
                    .iter()
                    .map(|share| share.output_columns(&shape))
                    .collect(),
                6_144,
            );
            let mut read = [0_usize; 16];
            for share in &shares {
                assert_eq!(share.key_heads.len(), share.value_heads.len().min(16));
                for (local, &key) in share.key_heads.iter().enumerate() {
                    assert_eq!(key, (share.value_heads.start + local) % 16);
                    read[key] += 1;
                }
                // the value rows of attn_qkv are the last run, the rank's own
                let runs = share.qkv_rows(&shape);
                assert_eq!(
                    runs.last().unwrap().clone(),
                    4_096 + share.value_rows(&shape).start..4_096 + share.value_rows(&shape).end
                );
            }
            assert!(read.iter().all(|&count| count > 0), "{ranks}: {read:?}");
            let holdings: usize = read.iter().sum();
            let mxfp4: u64 = shares
                .iter()
                .map(|share| shape.rank_weight_bytes(share).unwrap().mxfp4)
                .sum();
            assert_eq!(
                mxfp4,
                whole_mxfp4 + (holdings - 16) as u64 * key_row_pair * 48,
                "{ranks}"
            );
        }
    }

    /// **An FP8 record's row and step runs are its codes' and its scales'** (TF-P02-139): a pair's
    /// two row shares of a 256-row record keep each half's codes and each half's scales, the two
    /// shares together every byte once; a step share keeps every group's steps and every row's scale,
    /// so a rank's packed runs are a record of its rows (or steps) whose scales follow its codes.
    #[test]
    fn an_fp8_records_runs_are_its_codes_then_its_scales() {
        use super::{PlaneClass, ShardTensor};
        let (rows, columns, offset) = (256_usize, 1_024_usize, 4_096_u64);
        let record = ShardTensor {
            offset,
            length: (rows * columns + 4 * rows) as u64,
            rows,
            columns,
            class: PlaneClass::of_encoding(tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT),
            interleaved: true,
        };
        assert_eq!(record.class, PlaneClass::Fp8);
        let codes = (rows * columns) as u64;
        let first = record
            .row_runs(std::slice::from_ref(&(0..128)))
            .expect("rows");
        assert_eq!(
            first,
            vec![
                (offset, offset + 128 * 1_024),
                (offset + codes, offset + codes + 512)
            ]
        );
        let second = record
            .row_runs(std::slice::from_ref(&(128..256)))
            .expect("rows");
        assert_eq!(
            second,
            vec![
                (offset + 128 * 1_024, offset + codes),
                (offset + codes + 512, offset + codes + 1_024)
            ]
        );
        let steps = record.step_runs(&(2..4)).expect("steps");
        // eight groups of 32 rows, each its steps 2 and 3, then every scale
        assert_eq!(steps.len(), 9);
        assert_eq!(steps[0], (offset + 2 * 32 * 256, offset + 4 * 32 * 256));
        assert_eq!(steps[1].0, offset + 4 * 32 * 256 + 2 * 32 * 256);
        assert_eq!(steps[8], (offset + codes, offset + codes + 1_024));
        // a record of the wrong length is refused by name
        let short = ShardTensor {
            length: record.length - 4,
            ..record
        };
        assert!(short.row_runs(std::slice::from_ref(&(0..128))).is_err());
        assert!(short.step_runs(&(0..2)).is_err());
        assert_eq!(PlaneClass::of_encoding(5), PlaneClass::Nvfp4);
        // a GGUF `Q8_0` tensor kept as stored is a `Q8_0` plane, row-major (the routed stream's, ABI 83's series)
        assert_eq!(PlaneClass::of_encoding(9), PlaneClass::Q8);
        assert!(!PlaneClass::interleaves(9));
        assert_eq!(PlaneClass::Fp8.row_tile(), 128);
        assert_eq!(PlaneClass::Nvfp4.row_tile(), 128);
    }

    /// **A Gemma 4 layer whose key heads the cards do not divide is cut in sequence slices** (ADR-0049 amendment of
    /// 2026-12-12, each kind by its own rule): for the four sizes over two to eight cards, such a layer a grid of
    /// `G = gcd(N, every layer's key heads)` key-head groups by `N / G` slices (one table, one block of `16·s`
    /// positions), a layer whose key heads they divide cut by key heads over the same blocks; every query head attended by each slice of its group and projected by exactly one
    /// card; no key head cached by two key-head groups, each card caching its group's key heads for one slice of the
    /// blocks; the output projection split at every size, a pair included.
    ///
    /// **Mutation caught:** the replicated query-head shares answered again (a key head cached whole on two cards), a
    /// slice count that is not `N / G`, or a layer whose key heads the cards do not divide cut by key heads.
    #[test]
    fn a_layer_whose_key_heads_do_not_divide_the_cards_is_cut_in_sequence_slices() {
        let none = AttentionInputs::default();
        for (name, facts, layout) in gemma4_facts() {
            for ranks in 2..=8 {
                for layer in 0..facts.layers {
                    let own = facts.of_layer(layer);
                    let split = layer_attention_split(&facts, layer, ranks, none);
                    let common = (0..facts.layers).fold(ranks, |common, other| {
                        crate::partition::gcd(common, facts.of_layer(other).kv_heads)
                    });
                    if common == ranks || own.kv_heads.is_multiple_of(ranks) {
                        assert!(
                            matches!(split, AttentionSplit::KeyHeads(_)),
                            "{name} {layer} {ranks}"
                        );
                        continue;
                    }
                    let AttentionSplit::Grid(places) = &split else {
                        panic!("{name} {layer} {ranks}: {split:?}");
                    };
                    let groups = common;
                    let slices = ranks / groups;
                    assert_eq!(layered_slices(&facts, ranks), slices);
                    assert_eq!(places.len(), ranks);
                    let mut projected = vec![0_usize; own.query_heads];
                    let mut attended = vec![0_usize; own.query_heads];
                    for place in places {
                        assert_eq!(place.slices, slices, "{name} {layer} {ranks}");
                        assert_eq!(place.key.len(), own.kv_heads / groups);
                        for head in place.output.clone() {
                            projected[head] += 1;
                        }
                        for head in place.query.clone() {
                            attended[head] += 1;
                        }
                    }
                    assert!(
                        projected.iter().all(|count| *count == 1),
                        "{name} {layer} {ranks}"
                    );
                    assert!(
                        attended.iter().all(|count| *count == slices),
                        "{name} {layer} {ranks}"
                    );
                    // every key head cached by one key-head group only, each card a slice of its blocks
                    let cached: usize = split.cache_key_heads(ranks, own.kv_heads).iter().sum();
                    assert_eq!(cached, own.kv_heads * slices);
                    assert_eq!(split.cache_slices(ranks), vec![slices; ranks]);
                    if layout.producer(layer) == Some(layer) {
                        assert_eq!(
                            layer_cache_slices(&facts, layer, ranks, none),
                            vec![slices; ranks]
                        );
                    }
                    assert!(split.output_splits(&facts, ranks));
                }
            }
        }
    }

    /// **The one combine of a row's slice records** (ADR-0049 amendment of 2026-12-12): records combined in ascending
    /// slice order answer the softmax of the whole row within rounding; one slice is its own normalized row bit for bit;
    /// an empty slice (minus infinity, no total) weighs nothing; and the order is part of the definition (another order
    /// may round otherwise, so no caller reorders).
    ///
    /// **Mutation caught:** the maximum left unclamped (an empty first slice gives a NaN), or the weights taken against
    /// the first slice's maximum instead of the largest.
    #[test]
    fn slice_records_combine_in_ascending_order_to_the_rows_softmax() {
        use crate::partition::{SliceRecord, combine_slice_records, slice_record_words};
        assert_eq!(slice_record_words(256) * 4, 1_040);
        assert_eq!(slice_record_words(512) * 4, 2_064);
        // a row of eight scores over values of two elements, cut into slices of positions
        let scores = [0.5_f32, -1.25, 3.0, 2.5, -0.75, 1.0, 0.25, 4.0];
        let values: Vec<[f32; 2]> = (0..8)
            .map(|at| [at as f32 * 0.5 - 1.0, 2.0 - at as f32])
            .collect();
        let record = |positions: &[usize]| -> SliceRecord {
            let maximum = positions
                .iter()
                .fold(f32::NEG_INFINITY, |most, at| most.max(scores[*at]));
            let mut accumulator = vec![0.0_f32; 2];
            let mut total = 0.0_f32;
            for at in positions {
                let weight = (scores[*at] - maximum).exp();
                total += weight;
                for (sum, value) in accumulator.iter_mut().zip(values[*at]) {
                    *sum += weight * value;
                }
            }
            SliceRecord {
                accumulator,
                maximum,
                total,
            }
        };
        let whole: Vec<f32> = {
            let maximum = scores
                .iter()
                .fold(f32::NEG_INFINITY, |most, score| most.max(*score));
            let weights: Vec<f64> = scores
                .iter()
                .map(|score| f64::from(score - maximum).exp())
                .collect();
            let total: f64 = weights.iter().sum();
            (0..2)
                .map(|element| {
                    (weights
                        .iter()
                        .zip(&values)
                        .map(|(weight, value)| weight * f64::from(value[element]))
                        .sum::<f64>()
                        / total) as f32
                })
                .collect()
        };
        let natural = std::f32::consts::LOG2_E;
        // two slices of whole blocks interleaved, as a grid holds them
        let two = [record(&[0, 1, 4, 5]), record(&[2, 3, 6, 7])];
        let combined = combine_slice_records(&two, natural).unwrap();
        for (got, want) in combined.iter().zip(&whole) {
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
        // one slice is its own row
        let one = record(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let alone = combine_slice_records(std::slice::from_ref(&one), natural).unwrap();
        let reciprocal = one.total.recip();
        assert_eq!(
            alone,
            one.accumulator
                .iter()
                .map(|sum| reciprocal * sum)
                .collect::<Vec<_>>()
        );
        // an empty slice first weighs nothing, and no NaN comes of it
        let empty = SliceRecord {
            accumulator: vec![0.0; 2],
            maximum: f32::NEG_INFINITY,
            total: 0.0,
        };
        let with_empty =
            combine_slice_records(&[empty, two[0].clone(), two[1].clone()], natural).unwrap();
        assert_eq!(with_empty, combined);
        assert!(combine_slice_records(&[], natural).is_err());
        let narrow = SliceRecord {
            accumulator: vec![0.0],
            ..two[0].clone()
        };
        assert!(combine_slice_records(&[two[0].clone(), narrow], natural).is_err());
    }

    /// **The group-wide rule keeps its forms, and Bielik's and Qwen's cuts are
    /// what they were** (ADR-0049 amendment of 2026-12-06): Bielik 7B's eight key heads split by key
    /// heads up to eight cards, Qwen 3.8's attention by key heads up to its four and as the grid past
    /// them, and Bielik's layered cut is its group cut on every layer.
    #[test]
    fn the_group_rule_keeps_its_forms_and_a_layered_cut_of_one_kind_is_the_group_cut() {
        let none = AttentionInputs::default();
        let dense = bielik();
        for ranks in 2..=8 {
            let split = attention_split(&dense.shape, ranks, none);
            assert!(
                matches!(split, AttentionSplit::KeyHeads(_)),
                "{ranks}: {split:?}"
            );
            assert_eq!(split.cut(), AttentionCut::Split);
        }
        let qwen = qwen38().shape;
        for ranks in 2..=8 {
            let split = attention_split(&qwen, ranks, none);
            if ranks <= qwen.kv_heads {
                assert!(
                    matches!(split, AttentionSplit::KeyHeads(_)),
                    "{ranks}: {split:?}"
                );
            }
        }
        // the exact shares, pinned: (key heads, query heads) of each card
        let ranges = |split: AttentionSplit| -> Vec<(Range<usize>, Range<usize>)> {
            let AttentionSplit::KeyHeads(shares) = split else {
                panic!("{split:?}");
            };
            shares
                .into_iter()
                .map(|share| (share.key, share.query))
                .collect()
        };
        assert_eq!(
            ranges(attention_split(&dense.shape, 2, none)),
            vec![(0..4, 0..16), (4..8, 16..32)]
        );
        assert_eq!(
            ranges(attention_split(&dense.shape, 3, none)),
            vec![(0..2, 0..8), (2..5, 8..20), (5..8, 20..32)]
        );
        assert_eq!(
            ranges(attention_split(&qwen, 2, none)),
            vec![(0..2, 0..12), (2..4, 12..24)]
        );
        assert_eq!(
            ranges(attention_split(&qwen, 3, none)),
            vec![(0..1, 0..6), (1..2, 6..12), (2..4, 12..24)]
        );
        assert!(matches!(
            attention_split(&qwen, 5, none),
            AttentionSplit::Grid(_)
        ));
        // a layered cut of a shape of one kind is the group rule's on every layer
        for ranks in [2, 3, 4, 8] {
            for rank in 0..ranks {
                assert_eq!(
                    dense
                        .split_runs(rank, ranks, AttentionCut::Layered)
                        .unwrap(),
                    dense.split_runs(rank, ranks, AttentionCut::Split).unwrap(),
                    "{rank} of {ranks}"
                );
            }
        }
    }

    /// Gemma 4's closed shapes as the ABI carries them (ABI 75): the widest figures and the layout block, read back by
    /// `ShapeFacts::of_abi` for the dense engine.
    /// **A pair whose layer kinds split differently cuts each kind by its own rule, and no other pair moves** (ADR-0049
    /// amendment of 2026-12-12 for such a pair): the 12B's sliding layers by key heads and its full layers in two sequence
    /// slices of the one table's 32-position blocks, a rank's sliding layers reading eight query heads and its full layers
    /// sixteen, its block stating the widest; E2B's pair stays every layer in slices, E4B's and the 31B's every layer by
    /// key heads, each rank's places what the one-cut rule answered.
    ///
    /// **Mutation caught:** the key-head branch taken where a kind's heads do not divide the cards (a full layer's one
    /// key head), a pair that divides every kind sliced, or a rank's differing kinds refused as one kind.
    #[test]
    fn a_pair_cuts_each_kind_by_its_own_rule_and_no_other_pair_moves() {
        let by_name = |wanted: &str| {
            gemma4_facts()
                .into_iter()
                .find(|(name, ..)| *name == wanted)
                .expect("a closed shape")
        };
        for (name, sliced) in [
            ("gemma4-e2b", true),
            ("gemma4-e4b", false),
            ("gemma4-31b", false),
        ] {
            let (_, facts, _) = by_name(name);
            for rank in 0..2 {
                let places = layered_rank_places(&facts, rank, 2).expect("a rank's places");
                for (layer, place) in places.iter().enumerate() {
                    let own = facts.of_layer(layer);
                    if sliced {
                        assert_eq!((place.slice, place.slices), (rank, 2), "{name} {layer}");
                        assert_eq!(place.key, 0..own.kv_heads, "{name} {layer}");
                        assert_eq!(place.query, 0..facts.query_heads, "{name} {layer}");
                    } else {
                        let keys = own.kv_heads / 2;
                        assert_eq!((place.slice, place.slices), (0, 1), "{name} {layer}");
                        assert_eq!(place.key, rank * keys..(rank + 1) * keys, "{name} {layer}");
                        assert_eq!(place.output, place.query, "{name} {layer}");
                    }
                }
                assert!(layered_rank_heads(&facts, rank, 2).is_ok(), "{name}");
            }
            assert_eq!(
                layered_block_positions(&facts, 2),
                if sliced { 32 } else { 16 }
            );
        }
        let (_, b12, layout) = by_name("gemma4-12b");
        assert_eq!(layered_block_positions(&b12, 2), 32);
        for rank in 0..2 {
            let places = layered_rank_places(&b12, rank, 2).expect("the 12B's places");
            let heads = layered_rank_heads(&b12, rank, 2).expect("the 12B's rank");
            for (layer, (place, share)) in places.iter().zip(&heads).enumerate() {
                if layout.is_windowed(layer) {
                    assert_eq!((place.slice, place.slices), (0, 1), "{layer}");
                    assert_eq!(place.key, rank * 4..rank * 4 + 4, "{layer}");
                    assert_eq!(share.query.len(), 8, "{layer}");
                } else {
                    assert_eq!((place.slice, place.slices), (rank, 2), "{layer}");
                    assert_eq!(place.key, 0..1, "{layer}");
                    assert_eq!(share.query.len(), 16, "{layer}");
                }
            }
        }
    }

    fn gemma4_facts() -> Vec<(&'static str, ShapeFacts, tenta_core_types::KvLayout)> {
        tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .zip(tenta_execution_artifact::GEMMA4_TEXT_SHAPE_NAMES)
            .map(|((shape, _), name)| {
                let mut repr = tenta_device::plugin::conformance::conformance_shape();
                repr.layers = shape.layers as u64;
                repr.query_heads = shape.query_heads as u64;
                repr.kv_heads = shape.kv_heads as u64;
                repr.head_dim = shape.head_dim as u64;
                repr.kv_layout =
                    tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref());
                let facts = ShapeFacts::of_abi(&repr, ShardEngine::Dense).expect("facts");
                // **a shape of layer kinds is the dense engine's whatever the manifest's class reads** (the
                // coordinator, 2026-12-06: Gemma 4's class 1 reads the hybrid engine)
                assert_eq!(
                    ShapeFacts::of_abi(&repr, ShardEngine::Hybrid)
                        .expect("facts")
                        .engine,
                    ShardEngine::Dense,
                    "{name}"
                );
                let layout = shape.kv_layout.expect("a Gemma 4 layout");
                assert_eq!(
                    facts.layer_kinds,
                    Some(layout),
                    "{name}: the block reads back"
                );
                (name, facts, layout)
            })
            .collect()
    }

    /// **A Gemma 4 layer is cut by its own kind** (ADR-0049 amendments of 2026-12-06 and 2026-12-12): by key heads where
    /// the cards divide the kind's key heads, in sequence slices otherwise; every query head projected by one card; a
    /// shared layer caches nothing; the group rule keeps a two-kind shape whole; and a shape of one kind answers the group
    /// rule on every layer.
    #[test]
    fn a_gemma4_layer_is_cut_by_its_own_kind() {
        let none = AttentionInputs::default();
        for (name, facts, layout) in gemma4_facts() {
            for ranks in 2..=8 {
                assert_eq!(
                    attention_split(&facts, ranks, none),
                    AttentionSplit::Whole(WholeAttention::Shape),
                    "{name}: the group rule has no program for the widest figures"
                );
                for layer in 0..facts.layers {
                    let kind = layout.kind_of(layer);
                    let kv_heads = kind.kv_elements / kind.head_dim;
                    let split = layer_attention_split(&facts, layer, ranks, none);
                    // one cut for every layer: the group's slices, its blocks of 16·s positions
                    let slices = layered_slices(&facts, ranks);
                    assert_eq!(
                        layered_block_positions(&facts, ranks),
                        16 * slices,
                        "{name} {ranks}"
                    );
                    match &split {
                        AttentionSplit::KeyHeads(shares) => {
                            // (a kind the cards divide is cut by key heads beside a sliced kind, over the same blocks)
                            assert!(kv_heads.is_multiple_of(ranks), "{name} {layer} {ranks}");
                            assert!(
                                shares
                                    .iter()
                                    .all(|share| share.key.len() == kv_heads / ranks)
                            );
                        }
                        AttentionSplit::Grid(places) => {
                            assert!(slices > 1, "{name} {layer} {ranks}");
                            assert!(
                                places.iter().all(|place| place.slices == slices),
                                "{name} {layer} {ranks}"
                            );
                        }
                        other => panic!("{name} {layer} {ranks}: {other:?}"),
                    }
                    let places = split.places().unwrap().unwrap();
                    let mut seen = vec![0_usize; facts.query_heads];
                    for place in &places {
                        for head in place.output.clone() {
                            seen[head] += 1;
                        }
                    }
                    assert!(
                        seen.iter().all(|count| *count == 1),
                        "{name} {layer} {ranks}"
                    );
                    let cached = layer_cache_key_heads(&facts, layer, ranks, none);
                    if layout.producer(layer) == Some(layer) {
                        assert_eq!(cached, split.cache_key_heads(ranks, kv_heads));
                        // every key head over every position once: a card's heads over its slices
                        let held: usize = cached
                            .iter()
                            .zip(split.cache_slices(ranks))
                            .map(|(keys, slices)| keys * ranks / slices)
                            .sum();
                        assert_eq!(held, kv_heads * ranks, "{name} {layer} {ranks}");
                    } else {
                        assert_eq!(cached, vec![0; ranks], "{name} {layer}: a shared layer");
                    }
                }
            }
        }
        // the pins of the plan's table
        let by_name = |wanted: &str| {
            gemma4_facts()
                .into_iter()
                .find(|(name, ..)| *name == wanted)
                .expect("a closed shape")
        };
        let label = |facts: &ShapeFacts, layer: usize, ranks: usize| {
            layer_attention_split(facts, layer, ranks, none).label()
        };
        let (_, b31, layout31) = by_name("gemma4-31b");
        let (sliding, full) = (
            (0..b31.layers)
                .find(|layer| layout31.is_windowed(*layer))
                .expect("sliding"),
            (0..b31.layers)
                .find(|layer| !layout31.is_windowed(*layer))
                .expect("full"),
        );
        assert_eq!(label(&b31, sliding, 2), "key-heads 8,8");
        assert_eq!(label(&b31, full, 2), "key-heads 2,2");
        assert_eq!(label(&b31, full, 4), "key-heads 1,1,1,1");
        assert_eq!(label(&b31, full, 8), "grid 4x2");
        // (eight cards divide the sliding layers' sixteen key heads: each kind by its own rule)
        assert_eq!(label(&b31, sliding, 8), "key-heads 2,2,2,2,2,2,2,2");
        assert_eq!(label(&b31, full, 3), "grid 1x3");
        assert_eq!(layered_block_positions(&b31, 2), 16);
        assert_eq!(layered_block_positions(&b31, 8), 32);
        let (_, b12, layout12) = by_name("gemma4-12b");
        let full12 = (0..b12.layers)
            .find(|layer| !layout12.is_windowed(*layer))
            .expect("full");
        // **each kind by its own rule** (the amendment of 2026-12-12 for a pair whose kinds split differently): the 12B's
        // sliding layers by key heads, four a card over the table's 32-position blocks, its full layers' one key head in
        // two slices of them
        assert_eq!(label(&b12, 0, 2), "key-heads 4,4");
        assert_eq!(label(&b12, full12, 2), "grid 1x2");
        assert_eq!(layer_cache_key_heads(&b12, 0, 2, none), vec![4, 4]);
        assert_eq!(layer_cache_slices(&b12, 0, 2, none), vec![1, 1]);
        assert_eq!(label(&b12, 0, 4), "key-heads 2,2,2,2");
        assert_eq!(label(&b12, full12, 4), "grid 1x4");
        assert_eq!(layered_block_positions(&b12, 2), 32);
        assert_eq!(layered_block_positions(&b12, 4), 64);
        assert_eq!(layer_cache_key_heads(&b12, full12, 2, none), vec![1, 1]);
        assert_eq!(layer_cache_slices(&b12, full12, 2, none), vec![2, 2]);
        let (_, e2b, layout2) = by_name("gemma4-e2b");
        assert_eq!(label(&e2b, 0, 2), "grid 1x2");
        assert_eq!(layout2.owning_layers(), 15);
        assert_eq!(layer_cache_key_heads(&e2b, 34, 2, none), vec![0, 0]);
        let (_, e4b, _) = by_name("gemma4-e4b");
        assert_eq!(label(&e4b, 0, 2), "key-heads 1,1");
        assert_eq!(layered_block_positions(&e4b, 2), 16);
        assert_eq!(label(&e4b, 0, 4), "grid 2x2");
        assert_eq!(layered_block_positions(&e2b, 2), 32);
        assert_eq!(layered_block_positions(&e2b, 3), 48);
        // what keeps an attention whole keeps a layer's whole
        assert_eq!(
            layer_attention_split(&b31, 0, 2, AttentionInputs::of_cache(true, false)),
            AttentionSplit::Whole(WholeAttention::NarrowCache)
        );
        assert_eq!(
            layer_attention_split(&b31, 0, 1, none),
            AttentionSplit::Whole(WholeAttention::OneCard)
        );
        // a shape of one kind: every layer answers the group rule, and every layer caches
        let dense = bielik().shape;
        for ranks in 1..=8 {
            for layer in 0..dense.layers {
                assert_eq!(
                    layer_attention_split(&dense, layer, ranks, none),
                    attention_split(&dense, ranks, none)
                );
                assert!(dense.caches(layer));
                assert_eq!(dense.of_layer(layer), dense);
            }
        }
    }

    /// **A Gemma 4 model's split tensors at full scale**, as its block states them (every plane row-major `Q4_K`
    /// here): per layer its query rows of its kind's width, its keys where it caches, its values where it caches and
    /// owns them (the 12B's and the 31B's full layers take theirs from their keys), its output projection and its
    /// feed-forward, over the layered facts.
    fn gemma4_model(name: &str) -> ShardModel {
        let (_, facts, _) = gemma4_facts()
            .into_iter()
            .find(|(known, ..)| *known == name)
            .expect("a closed shape");
        let (_, block) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .zip(tenta_execution_artifact::GEMMA4_TEXT_SHAPE_NAMES)
            .find(|(_, known)| *known == name)
            .expect("a closed shape")
            .0;
        let hidden = block.hidden as usize;
        let mut at = 0_u64;
        let mut next = |rows: usize, columns: usize| {
            let tensor = q4_row_major(at, rows, columns);
            at += tensor.length;
            tensor
        };
        let layers = block
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let width = layer.head_width as usize;
                let caches = layer.producer as usize == index;
                let queries = block.query_heads as usize * width;
                let kv = layer.kv_heads as usize * width;
                let query = next(queries, hidden);
                let key = caches.then(|| next(kv, hidden));
                let value = (caches && layer.values == tenta_execution_artifact::GEMMA4_VALUES_OWN)
                    .then(|| next(kv, hidden));
                let output = Some(next(hidden, queries));
                let feed = layer.feed_forward as usize;
                ShardLayer {
                    attention: Some(ShardAttention {
                        query,
                        key,
                        value,
                        output,
                        gate: None,
                    }),
                    ffn_gate: next(feed, hidden),
                    ffn_up: next(feed, hidden),
                    ffn_down: next(hidden, feed),
                    experts: 1,
                    mixer: None,
                    partial_mixer: false,
                    shared: None,
                }
            })
            .collect();
        ShardModel {
            engine: ShardEngine::Dense,
            arena_bytes: at,
            layers,
            shape: ShapeFacts {
                engine: ShardEngine::Dense,
                ..facts
            },
        }
    }

    /// **A Gemma 4 rank keeps each layer's runs by the layer's own cut** (ADR-0049 amendments of 2026-12-06 and
    /// 2026-12-12): each rank's kept runs of a layer are, position for position, its place's query rows at the layer's
    /// width (a grid card's are its key-head group's, which it attends over its slice), its place's key heads' rows of
    /// the keys and, where the layer owns them, the values, nothing of keys or values for a shared layer, and at every
    /// group size, a pair included, the output projection's steps over the columns of the query heads it projects; the
    /// 31B's full layer at three cards is pinned.
    ///
    /// **Mutation caught:** the model's widest width used for a layer's rows, a missing `attn_v` refused or cut, a
    /// place's rows shifted, a pair's output kept whole (gathered) instead of cut to its columns, or a grid card's output
    /// cut over the query heads it attends instead of those it projects.
    #[test]
    fn a_gemma4_rank_keeps_each_layers_runs_by_its_own_cut() {
        let none = AttentionInputs::default();
        // a rank's kept runs of `tensor`, empty where it keeps none of it
        let kept_of = |runs: &[SplitRuns], tensor: &ShardTensor| -> Vec<(u64, u64)> {
            runs.iter()
                .filter(|run| run.extent.0 == tensor.offset)
                .flat_map(|run| run.kept.clone())
                .collect()
        };
        for name in tenta_execution_artifact::GEMMA4_TEXT_SHAPE_NAMES {
            let model = gemma4_model(name);
            for ranks in [2, 3, 4] {
                let per_rank: Vec<Vec<SplitRuns>> = (0..ranks)
                    .map(|rank| {
                        model
                            .split_runs(rank, ranks, AttentionCut::Layered)
                            .unwrap_or_else(|error| panic!("{name} {rank}/{ranks}: {error}"))
                    })
                    .collect();
                for (index, layer) in model.layers.iter().enumerate() {
                    let planes = layer.attention.expect("attention");
                    let width = model.shape.of_layer(index).head_dim;
                    let Some(places) = layer_attention_split(&model.shape, index, ranks, none)
                        .places()
                        .unwrap()
                    else {
                        for runs in &per_rank {
                            assert!(kept_of(runs, &planes.query).is_empty(), "{name} {index}");
                        }
                        continue;
                    };
                    let output = planes.output.expect("attn_output");
                    for (rank, (share, runs)) in places.iter().zip(&per_rank).enumerate() {
                        let at = |what: &str| {
                            format!("{name} layer {index} rank {rank}/{ranks}: {what}")
                        };
                        let queries = share.query.start * width..share.query.end * width;
                        assert_eq!(
                            kept_of(runs, &planes.query),
                            planes
                                .query
                                .row_runs(std::slice::from_ref(&queries))
                                .unwrap(),
                            "{}",
                            at("query")
                        );
                        let keys = share.key.start * width..share.key.end * width;
                        for plane in [planes.key, planes.value].into_iter().flatten() {
                            assert_eq!(
                                kept_of(runs, &plane),
                                plane.row_runs(std::slice::from_ref(&keys)).unwrap(),
                                "{}",
                                at("keys or values")
                            );
                        }
                        let steps = share.output.start * width / STEP_COLUMNS
                            ..share.output.end * width / STEP_COLUMNS;
                        let outputs = kept_of(runs, &output);
                        // one road at every size, a pair included: no pair gathers
                        assert_eq!(
                            outputs,
                            output.step_runs(&steps).unwrap(),
                            "{}",
                            at("output")
                        );
                    }
                    // a shared layer has neither plane, a caching layer its keys
                    assert_eq!(
                        planes.key.is_some(),
                        model.shape.caches(index),
                        "{name} {index}"
                    );
                    assert!(
                        planes.value.is_none() || planes.key.is_some(),
                        "{name} {index}"
                    );
                }
            }
        }
        // the 31B's full layer at three cards, pinned: a grid of one key-head group by three slices, each card attending
        // all 32 query heads over every key head for a third of the blocks, and projecting heads 0..10, 10..21 and
        // 21..32 (512 columns a head)
        let b31 = gemma4_model("gemma4-31b");
        let full = (0..b31.layers.len())
            .find(|layer| {
                b31.shape.caches(*layer)
                    && b31
                        .shape
                        .layer_kinds
                        .is_some_and(|layout| !layout.is_windowed(*layer))
            })
            .expect("a full layer");
        let AttentionSplit::Grid(places) = layer_attention_split(&b31.shape, full, 3, none) else {
            panic!("the 31B's full layer at three cards is cut in sequence slices");
        };
        // (attended query heads, cached key heads, projected query heads, slice) of each card
        type Pinned = (Range<usize>, Range<usize>, Range<usize>, usize);
        let pinned: Vec<Pinned> = places
            .iter()
            .map(|place| {
                (
                    place.query.clone(),
                    place.key.clone(),
                    place.output.clone(),
                    place.slice,
                )
            })
            .collect();
        assert_eq!(
            pinned,
            vec![
                (0..32, 0..4, 0..10, 0),
                (0..32, 0..4, 10..21, 1),
                (0..32, 0..4, 21..32, 2)
            ]
        );
        let planes = b31.layers[full].attention.expect("attention");
        let output = planes.output.expect("attn_output");
        let key = planes.key.expect("the full layer's keys");
        assert_eq!(output.columns, 32 * 512);
        assert!(
            planes.value.is_none(),
            "the 31B's full layer takes its values from its keys"
        );
        for (rank, columns) in [(0, 0..5_120), (1, 5_120..10_752), (2, 10_752..16_384)] {
            let runs = b31.split_runs(rank, 3, AttentionCut::Layered).unwrap();
            assert_eq!(
                kept_of(&runs, &output),
                output
                    .step_runs(&(columns.start / STEP_COLUMNS..columns.end / STEP_COLUMNS))
                    .unwrap(),
                "rank {rank}"
            );
            let heads = &pinned[rank].1;
            assert_eq!(
                kept_of(&runs, &key),
                key.row_runs(std::slice::from_ref(&(heads.start * 512..heads.end * 512)))
                    .unwrap(),
                "rank {rank}"
            );
        }
        // the model-wide cuts read the widest figures, which describe no layer: refused by name (the a2 review's M1)
        for cut in [AttentionCut::Split, AttentionCut::Grid { slices: 2 }] {
            let error = b31.split_runs(0, 2, cut).unwrap_err().to_string();
            assert!(error.contains("layer by layer"), "{error}");
        }
        assert!(b31.split_runs(0, 2, AttentionCut::Whole).is_ok());
        // the 12B's full layer over a pair: one key head of 512, each card its slice of the blocks, no values of its own
        let b12 = gemma4_model("gemma4-12b");
        let full = (0..b12.layers.len())
            .find(|layer| {
                b12.shape.caches(*layer)
                    && b12
                        .shape
                        .layer_kinds
                        .is_some_and(|layout| !layout.is_windowed(*layer))
            })
            .expect("a full layer");
        assert!(
            b12.layers[full]
                .attention
                .expect("attention")
                .value
                .is_none()
        );
        assert_eq!(layer_cache_key_heads(&b12.shape, full, 2, none), vec![1, 1]);
        assert_eq!(layer_cache_slices(&b12.shape, full, 2, none), vec![2, 2]);
    }

    /// **A Gemma 4 manifest's attention tensors are read by its layer kinds** (`of_manifest`'s arm for a shape of layer
    /// kinds, the review of 5dbbe64cb): a shared layer names no `attn_k` or `attn_v` and is admitted with neither, a
    /// layer whose values are its keys names no `attn_v` and is admitted with its keys, and a caching layer with no
    /// `attn_k` is refused by name; a shape of one kind with a layer short of its keys has no attention to cut.
    #[test]
    fn a_gemma4_manifest_is_read_by_its_layer_kinds() {
        let hash = tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("test", 1).unwrap(),
            [0; 32],
        );
        let (_, e2b, layout) = gemma4_facts()
            .into_iter()
            .find(|(name, ..)| *name == "gemma4-e2b")
            .expect("E2B");
        let shared = (0..e2b.layers)
            .find(|layer| !e2b.caches(*layer))
            .expect("a shared layer");
        let tensors_of =
            |missing: &[(usize, &str)]| -> Vec<tenta_execution_artifact::ManifestTensorDescriptor> {
                let mut at = 0_u64;
                let mut tensors = Vec::new();
                for layer in 0..e2b.layers {
                    let width = layout.kind_of(layer).head_dim as u64;
                    for (role, rows, columns) in [
                        ("attn_q", 8 * width, 1_536),
                        ("attn_k", width, 1_536),
                        ("attn_v", width, 1_536),
                        ("attn_output", 1_536, 8 * width),
                        ("ffn_gate", 6_144, 1_536),
                        ("ffn_up", 6_144, 1_536),
                        ("ffn_down", 1_536, 6_144),
                    ] {
                        if missing.contains(&(layer, role)) {
                            continue;
                        }
                        let length = rows * (columns / 256) * 144;
                        tensors.push(tenta_execution_artifact::ManifestTensorDescriptor {
                            role: 0,
                            name: format!("blk.{layer}.{role}.weight"),
                            dimensions: vec![columns, rows],
                            // Q4_K ([`PlaneClass::of_encoding`])
                            encoding: 3,
                            span: tenta_execution_artifact::COMPONENT_WEIGHTS,
                            offset: at,
                            length,
                            alignment: 256,
                            chunks: Vec::new(),
                            hash: hash.clone(),
                            provenance: String::new(),
                        });
                        at += length;
                    }
                }
                tensors
            };
        let read = |missing: &[(usize, &str)], shape: &ShapeFacts| {
            let tensors = tensors_of(missing);
            let weights: Vec<_> = tensors.iter().collect();
            ShardModel::of_weights(ShardEngine::Dense, &weights, shape)
        };
        // a shared layer with neither, and a layer whose values are its keys with no attn_v
        let model = read(
            &[(shared, "attn_k"), (shared, "attn_v"), (0, "attn_v")],
            &e2b,
        )
        .unwrap();
        let shared_planes = model.layers[shared]
            .attention
            .expect("the shared layer's queries");
        assert_eq!((shared_planes.key, shared_planes.value), (None, None));
        let first = model.layers[0].attention.expect("layer 0");
        assert!(first.key.is_some() && first.value.is_none());
        // a caching layer with no attn_k: refused by name
        let error = read(&[(0, "attn_k")], &e2b).unwrap_err().to_string();
        assert!(
            error.contains("layer 0 caches") && error.contains("attn_k"),
            "{error}"
        );
        // a shape of one kind: a layer short of its keys has no attention to cut, as before
        let one_kind = ShapeFacts {
            layer_kinds: None,
            ..e2b
        };
        let model = read(&[(0, "attn_k")], &one_kind).unwrap();
        assert!(model.layers[0].attention.is_none());
        assert!(model.layers[1].attention.is_some());
    }

    /// **Muse Glimmer 1.5 30B's gated attention is cut with its output** (ADR-0049 amendment of 2026-12-19): its
    /// `attn_gate` (a row a query head's column of the attended row) is read as the attention's gate, never a
    /// recurrence's, and each rank keeps the gate's rows of the heads whose output columns it projects. On two cards
    /// (the key-head split) rank `r` keeps sixteen heads of every projection; on four (the grid of two key-head groups
    /// by two sequence slices) rank `r` keeps its group's sixteen query heads and one key head, and the gate's rows and
    /// the output's columns of its own eight; the feed-forward's units are 39 and 39, then 19, 20, 19 and 20.
    ///
    /// **Mutation caught:** the gate taken as a partial mixer (no attention to cut), cut by the attended query heads
    /// instead of the projected ones, or left whole beside a cut output.
    #[test]
    fn a_gated_attentions_gate_is_cut_with_its_output() {
        let hash = tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("test", 1).unwrap(),
            [0; 32],
        );
        let block = tenta_execution_artifact::muse_glimmer_30b_block();
        let facts = ShapeFacts::of_dense(&block.model_shape().expect("the 30B's shape"));
        let (hidden, head) = (block.hidden as u64, u64::from(block.head_width));
        let (queries, keys) = (
            u64::from(block.query_heads) * head,
            u64::from(block.kv_heads) * head,
        );
        let feed = u64::from(block.feed_forward);
        let mut at = 0_u64;
        let mut tensors = Vec::new();
        for layer in 0..facts.layers {
            for (role, rows, columns) in [
                ("attn_q", queries, hidden),
                ("attn_k", keys, hidden),
                ("attn_v", keys, hidden),
                ("attn_gate", queries, hidden),
                ("attn_output", hidden, queries),
                ("ffn_gate", feed, hidden),
                ("ffn_up", feed, hidden),
                ("ffn_down", hidden, feed),
            ] {
                let length = rows * (columns / 256) * 144;
                tensors.push(tenta_execution_artifact::ManifestTensorDescriptor {
                    role: 0,
                    name: format!("blk.{layer}.{role}.weight"),
                    dimensions: vec![columns, rows],
                    // Q4_K ([`PlaneClass::of_encoding`])
                    encoding: 3,
                    span: tenta_execution_artifact::COMPONENT_WEIGHTS,
                    offset: at,
                    length,
                    alignment: 256,
                    chunks: Vec::new(),
                    hash: hash.clone(),
                    provenance: String::new(),
                });
                at += length;
            }
        }
        let weights: Vec<_> = tensors.iter().collect();
        let model = ShardModel::of_weights(ShardEngine::Dense, &weights, &facts).unwrap();
        for layer in &model.layers {
            assert!(layer.mixer.is_none() && !layer.partial_mixer);
            let planes = layer.attention.expect("the attention");
            assert_eq!(planes.gate.map(|gate| gate.rows), Some(4_096));
        }
        let kept_of = |runs: &[SplitRuns], tensor: &ShardTensor| -> Vec<(u64, u64)> {
            runs.iter()
                .filter(|run| run.extent.0 == tensor.offset)
                .flat_map(|run| run.kept.clone())
                .collect()
        };
        let heads = |range: std::ops::Range<usize>| range.start * 128..range.end * 128;
        // (ranks, rank) -> (query heads, key head, projected heads, feed-forward units)
        let cases: [(usize, usize, [std::ops::Range<usize>; 3], usize); 6] = [
            (2, 0, [0..16, 0..1, 0..16], 39),
            (2, 1, [16..32, 1..2, 16..32], 39),
            (4, 0, [0..16, 0..1, 0..8], 19),
            (4, 1, [0..16, 0..1, 8..16], 20),
            (4, 2, [16..32, 1..2, 16..24], 19),
            (4, 3, [16..32, 1..2, 24..32], 20),
        ];
        for (ranks, rank, [query, key, projected], units) in cases {
            let runs = model
                .split_runs(rank, ranks, AttentionCut::Layered)
                .unwrap_or_else(|error| panic!("rank {rank} of {ranks}: {error}"));
            for (index, layer) in model.layers.iter().enumerate() {
                let at = |what: &str| format!("layer {index} rank {rank}/{ranks}: {what}");
                let planes = layer.attention.expect("the attention");
                let (gate, output) = (planes.gate.unwrap(), planes.output.unwrap());
                assert_eq!(
                    kept_of(&runs, &planes.query),
                    planes.query.row_runs(&[heads(query.clone())]).unwrap(),
                    "{}",
                    at("query")
                );
                for plane in [planes.key.unwrap(), planes.value.unwrap()] {
                    assert_eq!(
                        kept_of(&runs, &plane),
                        plane.row_runs(&[heads(key.clone())]).unwrap(),
                        "{}",
                        at("keys and values")
                    );
                }
                let columns = heads(projected.clone());
                assert_eq!(
                    kept_of(&runs, &gate),
                    gate.row_runs(std::slice::from_ref(&columns)).unwrap(),
                    "{}",
                    at("gate")
                );
                assert_eq!(
                    kept_of(&runs, &output),
                    output
                        .step_runs(&(columns.start / STEP_COLUMNS..columns.end / STEP_COLUMNS))
                        .unwrap(),
                    "{}",
                    at("output")
                );
                assert_eq!(
                    model.feed_forward_rows(layer, rank, ranks).unwrap().len(),
                    units * 256,
                    "{}",
                    at("feed-forward")
                );
            }
        }
    }

    #[test]
    fn a_dense_groups_vocabulary_head_is_split_in_whole_tiles_or_not_at_all() {
        // Gemma 4's 262,144 rows over a pair: two halves of whole 32-row tiles
        assert_eq!(
            vocabulary_head_shares(262_144, 32, 2),
            Some(vec![0..131_072, 131_072..262_144])
        );
        // four ranks: every share whole tiles, together every row once
        let four = vocabulary_head_shares(262_144, 32, 4).expect("four ranks");
        assert_eq!(four.len(), 4);
        assert!(
            four.iter()
                .all(|share| share.start % 32 == 0 && !share.is_empty())
        );
        assert_eq!(four.iter().map(|share| share.len()).sum::<usize>(), 262_144);
        assert!(four.windows(2).all(|pair| pair[0].end == pair[1].start));
        // one card keeps the head whole, and so does a pair whose halves would differ
        assert_eq!(vocabulary_head_shares(262_144, 32, 1), None);
        assert_eq!(vocabulary_head_shares(96, 32, 2), None);
        // fewer tiles than cards
        assert_eq!(vocabulary_head_shares(32, 32, 2), None);
        // a vocabulary of no whole tiles keeps the head whole for any count of cards, never a partial last tile
        assert_eq!(vocabulary_head_shares(262_144 + 16, 32, 4), None);
        assert_eq!(vocabulary_head_shares(262_144 + 16, 32, 8), None);
    }

    /// **A sliced group lays a rank's pool by its key-head group's shape** (the coordinator, 2026-12-19): Muse Glimmer
    /// 30B on four cards (two key-head groups by two slices) lays each rank's rows by its group's one key head of 128 and
    /// sixteen query heads, a quarter of one card's bytes over a table block of 32 positions, which is what the host
    /// prices ([`layer_cache_key_heads`] over the slices); its pair is the key-head split's own shape. On every closed
    /// Gemma 4 shape and a group of two, four and eight, a sliced group of one key-head group (E2B, the 12B) lays the
    /// model's own rows as it did, a sliced group of several (E4B on four and eight, the 31B on eight) its key-head
    /// group's, every layer's key heads over the groups, and a group cut by key heads alone the rank's own shape.
    ///
    /// **Mutation caught:** the grid's pool laid by the model's own rows (twice what the host prices), the group read as
    /// `rank % s` instead of `rank / s`, or a sliced group of one key-head group narrowed.
    #[test]
    fn a_sliced_groups_pool_is_its_key_head_groups() {
        let block = tenta_execution_artifact::muse_glimmer_30b_block();
        let shape = block.model_shape().expect("the 30B's shape");
        let facts = ShapeFacts::of_dense(&shape);
        assert_eq!(layered_slices(&facts, 4), 2);
        for rank in 0..4 {
            let own = layered_pool_shape(&shape, rank, 4).expect("a grid rank's pool");
            assert_eq!((own.query_heads, own.kv_heads, own.head_dim), (16, 1, 128));
            // a card holds its sixteen positions of a 32-position block, a row of its group's head
            assert_eq!(4 * 16 * own.kv_elements, 32 * shape.kv_elements);
            let cached = layer_cache_key_heads(&facts, 0, 4, AttentionInputs::default());
            assert_eq!(own.kv_heads, cached[rank]);
            let heads = layered_rank_heads(&facts, rank, 4).expect("the rank's heads");
            assert_eq!(heads[0].key, rank / 2..rank / 2 + 1);
            assert_eq!(
                layered_rank_shape(&shape, &heads).expect("the group's shape"),
                own
            );
        }
        assert!(layered_pool_shape(&shape, 4, 4).is_err());
        for rank in 0..2 {
            let own = layered_pool_shape(&shape, rank, 2).expect("a pair rank's pool");
            assert_eq!((own.query_heads, own.kv_heads, own.head_dim), (16, 1, 128));
        }
        let mut narrowed = Vec::new();
        for (gemma, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let facts = ShapeFacts::of_dense(&gemma);
            for ranks in [2, 4, 8] {
                let slices = layered_slices(&facts, ranks);
                for rank in 0..ranks {
                    let pooled = layered_pool_shape(&gemma, rank, ranks);
                    if slices == ranks {
                        assert_eq!(pooled, Ok(gemma), "{} layers, {ranks} ranks", gemma.layers);
                    } else if slices > 1 {
                        let pooled = pooled.expect("a key-head group's shape");
                        let groups = ranks / slices;
                        assert_eq!(
                            (pooled.query_heads * groups, pooled.kv_heads * groups),
                            (gemma.query_heads, gemma.kv_heads),
                            "{} layers, rank {rank} of {ranks}",
                            gemma.layers
                        );
                        narrowed.push((gemma.layers, ranks));
                    } else {
                        assert_eq!(
                            pooled,
                            layered_rank_heads(&facts, rank, ranks)
                                .and_then(|heads| layered_rank_shape(&gemma, &heads)),
                            "{} layers, rank {rank} of {ranks}",
                            gemma.layers
                        );
                    }
                }
            }
        }
        narrowed.dedup();
        // E4B (42 layers) on four and eight, the 31B (60 layers) on eight
        assert_eq!(narrowed, vec![(42, 4), (42, 8), (60, 8)]);
    }
}
