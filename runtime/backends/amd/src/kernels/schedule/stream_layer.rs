// =============================================================================
// File: stream_layer.rs
// Description: The routed stream of a qwen4exp model in the mixed engine (ADR-0068, schedule class 5): the buffers of
//              the four-branch residual and its gated reads and writes, and the dispatches that read the stream into a
//              block's input, write a block's output back into it, broadcast the embedding into it and gate the shared
//              expert beside the routed block.
// Example: let bytes = stream_working_bytes(&shape, stream_rows(pass, seats), window);
// =============================================================================

//! **The mixer and the feed-forward are the hybrid's; only their input and output move.** A layer of the routed stream
//! reads its four branches (`R`, `branches · hidden` a row) into one block input `x` — the grouped zero-centred norm,
//! the `down`-and-inject product, `silu` of its rank columns over the branches' count, the `up` product, and the mean
//! of each branch's sigmoid gate times its normed branch — which the engine leaves in the rows the hybrid's own norm
//! wrote (`normed` and its half form), and clears the residual row the block adds itself into, so that after the block
//! `hidden` holds the block's output `y` alone. The write then adds `2 σ(v_b / branches) · y` into each branch.
//!
//! **The division by the branches' count is a weight here.** The oracle (`tenta_reference::qwen4_exp`) divides the
//! `down`-and-inject product by the branches' count before the `silu` and inside the write's sigmoid; the product is
//! linear and the count is four, so the engine normalises the stream a second time against the norm's weight times a
//! quarter (exact in `f32`, written when the norm lands) and feeds the products from that: the same rows to the last
//! bit of every rounding but the half-precision operand's, which a power of two does not move either.

use std::io;

use tenta_core_types::ModelShape;

use crate::kernels::int4_attention::PREFILL_TOKEN_TILE;
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{DispatchRunner, allocation_bytes};
use crate::kernels::stream::{
    FusedWrite, NormStrides, Operand, Quartered, STREAM_OP_BROADCAST, STREAM_OP_MIX,
    STREAM_OP_MIX_STREAM, STREAM_OP_SIGMOID_GATE, STREAM_OP_SILU, STREAM_OP_SILU_MUL,
    STREAM_OP_WRITE, norm, ops, ple_conv, ple_gate,
};
use crate::memory::MemoryBuffer;

/// **The rows the stream's products write a padded row of**: a `down`-and-inject plane's rows are padded to the
/// engine's row groups, so its output row is this many columns at most.
const MIX_ROWS_MULTIPLE: usize = 128;

/// **The most planes a layer's mixer output is cut into** (`product::contraction_slices` of a 2,048-row plane of 4,096
/// columns: two); a plane cut into more writes `hidden` whole.
pub(crate) const MIXER_SLICES: usize = 2;

/// **The rows a one-row product's workgroup writes** (`gemm_q8::stream_fold`'s key): a fold key answers this many
/// columns.
pub(super) const FOLD_GROUP_ROWS: usize = 32;

/// **The rows the stream's buffers are cut for**: every row a pass of the engine can carry (its prompt pass, a batched
/// step of the seats, a verify pass).
#[must_use]
pub(crate) fn stream_rows(pass: usize, seats: usize) -> usize {
    pass.max(seats.min(super::BATCH_TILE))
        .max(super::VERIFY_PASS_ROWS)
}

/// **Where each of the stream's buffers stands in its one allocation**, in bytes from its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StreamLayout {
    /// The rows every row-wide buffer holds.
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    pub(crate) branches: usize,
    /// `branches · hidden`, a stream row.
    pub(crate) width: usize,
    /// The read's low rank (the `up` product's columns).
    pub(crate) rank: usize,
    /// The most columns a `down`-and-inject product writes a row.
    pub(crate) mix_columns: usize,
    /// The gated reads a model makes: two a layer and the final mixer's.
    pub(crate) reads: usize,
    /// The most output planes a cut `down`-and-inject product writes (`product::contraction_slices`), and the elements
    /// between two of them in the mix rows (`rows · mix_columns`).
    pub(crate) slices: usize,
    pub(crate) mix_slice: usize,
    /// A layer's mixer output cut by its contraction ([`MIXER_SLICES`] planes of `hidden` `f32` a row), and the
    /// elements between two planes (`rows · hidden`).
    pub(crate) mixer: u64,
    pub(crate) mixer_slice: usize,
    /// The four branches (`f32`, `width` a row).
    pub(crate) stream: u64,
    /// The stream normalised against the norm's weight (`f32`, `width` a row): the mean's branches.
    pub(crate) normed: u64,
    /// The `up` product's output (`f32`, `width` a row). The read's norm writes no quarter rows here: the products read
    /// only their half form (2026-12-17), and only a card test names them.
    pub(crate) quarter: u64,
    /// The products' half-precision operand (`width` halves a row).
    pub(crate) half: u64,
    /// The `down`-and-inject product's output (`f32`, `mix_columns` a row), one plane a slice of its contraction.
    pub(crate) mix: u64,
    /// `silu` of the rank columns (`f32`, `rank` a row), then its half form (`rank` halves a row).
    pub(crate) low: u64,
    pub(crate) low_half: u64,
    /// Rows of zeros (`f32`, `hidden` a row): the residual the routed block's combine adds into, and the n-gram
    /// convolution's seats word.
    pub(crate) zeros: u64,
    /// The shared expert's gate logit (`f32`, one a row), written by the router.
    pub(crate) shared_logit: u64,
    /// **The one-row read's fold counters** ([`FOLD_GROUP_ROWS`]): a read's `fold_words` words, its `down` product's
    /// keys (`rank / 32`) then its `up` product's (`hidden / 32`), each back at zero when its product ends.
    pub(crate) fold: u64,
    pub(crate) fold_words: usize,
    /// The router's partials (`routed::ROUTE_E256_PARTIAL_BYTES` a row), written by `MoeRoutePartialsE256`.
    pub(crate) route_partials: u64,
    /// Values of a row's n-gram table rows (`table_heads · table_width`).
    pub(crate) values: usize,
    /// The pass's table rows decoded (`f32`, `values` a row), written by the host before the pass.
    pub(crate) ngram_in: u64,
    /// The n-gram layer's `V` (`f32`, `hidden` a row).
    pub(crate) ple_values: u64,
    /// The stream normalised against the n-gram layer's query norm (`f32`, `width` a row).
    pub(crate) ple_queries: u64,
    /// The gated values, each branch's (`f32`, `width` a row).
    pub(crate) ple_gated: u64,
    /// **The sparse attention's indexer** (ADR-0068 §9), `None` for a stream without one.
    pub(crate) index: Option<IndexLayout>,
    /// The allocation's bytes.
    pub(crate) bytes: u64,
}

/// **What a prompt pass cut at a layer's end keeps between its segments** (ABI 80, ADR-0013 amendment of 2026-12-10 on a
/// prompt pass cut by its layers), its own allocation beside the engine's, in bytes from its start: the `hidden` rows (the
/// residual, or a routed stream's pending write's `y`), a routed stream's own rows ([`CutStream`]) or a hybrid drafter's
/// projected context, which the passes run between the segments write over, and the seat's record the cut pass walks in
/// place of the seat's own ([`CutRecord`]).
/// Cut and priced only for a load that can cut ([`CutLayout::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutLayout {
    /// `None` for a hybrid without a stream: its layers hand on the residual rows alone.
    pub(crate) stream: Option<CutStream>,
    pub(crate) hidden: u64,
    /// What a drafter attached to a hybrid has projected of the layers behind the cut
    /// (`Drafter::context_between_captures`); `None` for a routed stream.
    pub(crate) context: Option<u64>,
    pub(crate) record: CutRecord,
    /// The allocation's bytes.
    pub(crate) bytes: u64,
}

/// **What a routed stream's cut keeps besides** ([`CutLayout`]): the stream rows and the mix rows (the pending write's
/// sigmoid inputs, every plane).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutStream {
    pub(crate) rows: u64,
    pub(crate) mix: u64,
}

/// **What a load is, as far as whether it cuts its prompt passes** ([`CutLayout::of`]): known alike to the placement
/// words that price it and to the engine's `finish` that cuts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutLoad {
    /// The load runs every layer: no stage of a span (one card, or a rank of a tensor group).
    pub(crate) every_layer: bool,
    /// The load is a rank of a tensor group, whose lone prompt pass a cut walks one record (a group cuts no packed
    /// pass), every rank at the layer its rank 0 chose. (A member across processes never loads a routed stream: it is
    /// refused by name, `placement::STREAM_SPAN_REFUSAL`, before anything is cut.)
    pub(crate) group: bool,
    /// The load is a grid card (its cache cut in sequence slices, ADR-0049 S24-8), whose passes are never cut.
    pub(crate) grid: bool,
    /// Its key/value cache is the FP8 one (it reads the store through a ring, `kv_stream`).
    pub(crate) fp8_cache: bool,
    /// Its plan names a key/value disk tier (role 21): a staged request's passes read through the stage.
    pub(crate) disk_tier: bool,
}

impl CutLayout {
    /// **The one predicate of a load that cuts a lone prompt pass at a layer's end** (ABI 80), and the regions it keeps,
    /// `None` for every other load (nothing is cut or priced for it): a recurrent model of every layer on one card, a
    /// routed stream's also as a rank of a tensor group, its cache half precision and no disk tier below it, whose rows
    /// (`stream`'s, else the `pass` rows of a hybrid without one) and whole record move by whole copy granules. What only
    /// a served engine knows (a drafter attached after the load, a priced timing, a seat's rows that are not plain text)
    /// is asked again at each pass (`ScheduleEngine::cuts_prompt_passes`).
    #[must_use]
    pub(crate) fn of(
        shape: &ModelShape,
        (stream, pass): (Option<&StreamLayout>, usize),
        load: CutLoad,
    ) -> Option<Self> {
        let recurrent = shape
            .recurrence
            .as_ref()
            .is_some_and(|recurrence| recurrence.attention_layers(shape.layers) < shape.layers);
        let record = cut_record_bytes(shape);
        let rows = stream.map_or(pass, |stream| stream.rows);
        let whole = |bytes: usize| bytes.is_multiple_of(super::COPY_GRANULE);
        // (a pass's residual rows go in tiles, whatever a row's width: the 27B's row is two and a half granules)
        let whole_rows = whole(PREFILL_TOKEN_TILE * shape.hidden * 4)
            && stream.is_none_or(|stream| {
                whole(stream.width * 4)
                    && whole(stream.hidden * 4)
                    && whole(stream.slices * stream.mix_slice * 4)
            });
        if !(recurrent
            && shape.stream.is_some() == stream.is_some()
            && load.every_layer
            // (a hybrid's ranks leave a sum half added between two layers, which no cut keeps)
            && !(load.group && stream.is_none())
            && !load.grid
            && !load.fp8_cache
            && !load.disk_tier
            && whole_rows
            && whole(record))
        {
            return None;
        }
        let mut at = 0_u64;
        let mut take = |bytes: usize| {
            let start = at;
            at = (at + bytes as u64).next_multiple_of(256);
            start
        };
        let stream_rows = stream.map(|stream| take(rows * stream.width * 4));
        let hidden = take(rows * shape.hidden * 4);
        let context = stream.is_none().then(|| take(rows * shape.hidden * 4));
        let kept = stream.zip(stream_rows).map(|(stream, rows)| CutStream {
            rows,
            mix: take(stream.slices * stream.mix_slice * 4),
        });
        // one record a run of the widest packed pass the stream was cut for (ABI 82): a pass of `rows` rows packs at
        // most `rows / CHUNK_TOKENS` whole chunks a cut walks
        // (a group's rank walks the lone pass's one record, and so does a hybrid, whose packed passes the host never
        // offers a budget: `tenta`'s `backend::packed_cut`)
        let records = if load.group || stream.is_none() {
            1
        } else {
            (rows / crate::kernels::working::CHUNK_TOKENS).max(1)
        };
        let stride =
            (record + super::record_layout::STATE_TAIL_BYTES as usize).next_multiple_of(256);
        let record = CutRecord {
            at: take(stride * records),
            bytes: record,
            stride: stride as u64,
            records,
        };
        Some(Self {
            stream: kept,
            hidden,
            context,
            record,
            bytes: at,
        })
    }
}

/// **The records a cut prompt pass walks** (ABI 80, and ABI 82 for a packed pass: one a run): each run's seat's states,
/// windows and history copied at its first segment, walked by every segment and copied back over the seat's record by
/// its last, so every other word on the seat reads the record its last committed pass left; a cut given up is
/// forgotten, nothing to give back. `records` copies `stride` bytes apart from `at`, each `bytes` of the record, then
/// the tail the chunked delta rule reads past its last row ([`super::record_layout::STATE_TAIL_BYTES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutRecord {
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) stride: u64,
    pub(crate) records: usize,
}

impl CutRecord {
    /// The offset of the `run`th copy in the cut's allocation.
    pub(crate) const fn copy(&self, run: usize) -> u64 {
        self.at + self.stride * run as u64
    }
}

/// **The bytes of one seat's whole record on a card that walks every head** (`shape`'s recurrent layers' states and
/// windows, then the stream's history), rounded up to the copy program's granule of 8,192 bytes: what a cut prompt
/// pass copies ([`CutRecord`]); zero for a shape with no recurrence.
#[must_use]
pub(crate) fn cut_record_bytes(shape: &ModelShape) -> usize {
    shape.recurrence.as_ref().map_or(0, |recurrence| {
        let recurrent = shape.layers - recurrence.attention_layers(shape.layers);
        let state = recurrence.value_heads * recurrence.state * recurrence.state;
        let window = (recurrence.conv_kernel - 1) * recurrence.conv_channels();
        ((recurrent * (state + window) + shape_history_elements(shape)) * 4).next_multiple_of(8_192)
    })
}

/// **The rows the indexer scores at once**: a pass's rows are scored and selected in runs of this many, so the score
/// rows are this many whatever the pass.
pub(crate) const SCORE_ROWS: usize = 256;

/// **Where the indexer's buffers stand in the stream's allocation** (ADR-0068 §9, `tenta_schedule::qsa`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndexLayout {
    /// The index queries' product (`f32`, 512 a row) and the raw keys' (`f32`, 128 a row).
    pub(crate) queries: u64,
    pub(crate) keys: u64,
    /// The turned queries (`f32`, 512 a row).
    pub(crate) turned: u64,
    /// [`SCORE_ROWS`] rows of scores, `stride` `f32` a row.
    pub(crate) scores: u64,
    pub(crate) stride: usize,
    /// Every row's mask (`u32`, `words` a row).
    pub(crate) masks: u64,
    pub(crate) words: usize,
    /// The rotary's turn table (32 pairs of `f32`), written at the allocation.
    pub(crate) turns: u64,
}

impl IndexLayout {
    /// **The most blocks a row may select among**: one workgroup's words of `qsa_index_select` (1,024 threads, a
    /// word each).
    pub(crate) const MOST_WORDS: usize = 1_024;

    /// The words a row of a window of `window` positions takes, `None` past [`Self::MOST_WORDS`]: its last position's
    /// blocks (the indexer runs a pass's real rows alone, every one before the window's end).
    #[must_use]
    pub(crate) const fn words(window: usize) -> Option<usize> {
        let words = tenta_schedule::qsa::mask_words(tenta_schedule::qsa::attended_blocks(
            window.saturating_sub(1),
        ));
        if words > Self::MOST_WORDS {
            None
        } else {
            Some(words)
        }
    }
}

impl StreamLayout {
    /// The layout of `shape`'s stream for `rows` rows, `None` for a shape without one.
    #[must_use]
    pub(crate) fn of(shape: &ModelShape, rows: usize, window: usize) -> Option<Self> {
        let stream = shape.stream.as_ref()?;
        let (hidden, branches, rank) = (shape.hidden, stream.branches, stream.branch_rank);
        let width = branches * hidden;
        let mix_columns = (rank + branches).next_multiple_of(MIX_ROWS_MULTIPLE);
        let reads = 2 * shape.layers + 1;
        let slices = 1_usize << crate::kernels::product::MOST_SLICES_SHIFT;
        let mix_slice = rows * mix_columns;
        let mut at = 0_u64;
        let mut take = |bytes: usize| {
            let start = at;
            at = (at + bytes as u64).next_multiple_of(256);
            start
        };
        let stream_at = take(rows * width * 4);
        let normed = take(rows * width * 4);
        let quarter = take(rows * width * 4);
        let half = take(rows * width * 2);
        let mix = take(slices * mix_slice * 4);
        let mixer_slice = rows * hidden;
        let mixer = take(MIXER_SLICES * mixer_slice * 4);
        let low = take(rows * rank * 4);
        let low_half = take(rows * rank * 2);
        let zeros = take(rows * hidden * 4);
        let shared_logit = take(rows * 4);
        let fold_words = rank.div_ceil(FOLD_GROUP_ROWS) + hidden.div_ceil(FOLD_GROUP_ROWS);
        let fold = take(reads * fold_words * 4);
        let route_partials = take(rows * super::routed::ROUTE_E256_PARTIAL_BYTES);
        let values = stream.table_heads * stream.table_width;
        let ngram_in = take(rows * values * 4);
        let ple_values = take(rows * hidden * 4);
        let ple_queries = take(rows * width * 4);
        let ple_gated = take(rows * width * 4);
        // a window past the selection's words is refused at the admission (`IndexLayout::words`); cut it whole here
        let index = (stream.index_heads > 0).then(|| {
            let words = IndexLayout::words(window).unwrap_or(IndexLayout::MOST_WORDS);
            let (heads, width) = (stream.index_heads, stream.index_head_dim);
            IndexLayout {
                queries: take(rows * heads * width * 4),
                keys: take(rows * width * 4),
                turned: take(rows * heads * width * 4),
                scores: take(SCORE_ROWS * words * 32 * 4),
                stride: words * 32,
                masks: take(rows * words * 4),
                words,
                turns: take(8 * tenta_schedule::qsa::INDEX_ROTARY_HALF),
            }
        });
        Some(Self {
            rows,
            hidden,
            branches,
            width,
            rank,
            mix_columns,
            reads,
            slices,
            mix_slice,
            mixer,
            mixer_slice,
            stream: stream_at,
            normed,
            quarter,
            half,
            mix,
            low,
            low_half,
            zeros,
            shared_logit,
            fold,
            fold_words,
            route_partials,
            values,
            ngram_in,
            ple_values,
            ple_queries,
            ple_gated,
            index,
            bytes: at,
        })
    }
}

/// **Elements of one seat's n-gram convolution history** (ADR-0068): the last `(kernel - 1) · dilation` normed rows
/// of the stream, `branches · hidden` each.
#[must_use]
pub(crate) fn ngram_history_elements(
    stream: &tenta_core_types::StreamShape,
    hidden: usize,
) -> usize {
    stream.table_conv_kernel.saturating_sub(1)
        * stream.table_conv_dilation
        * stream.branches
        * hidden
}

/// **Elements of one seat's sparse-attention rings** (ADR-0068 §9, `qsa_index_prep`): a sparse layer's raw index
/// keys of the seat's open block, one slot a position of the block; zero for a stream without an indexer.
#[must_use]
pub(crate) fn ring_elements(
    stream: &tenta_core_types::StreamShape,
    attention_layers: usize,
) -> usize {
    if stream.index_heads == 0 {
        return 0;
    }
    attention_layers * stream.index_block * stream.index_head_dim
}

/// **Elements a seat's record keeps past its windows** (ADR-0068): the n-gram history, then the sparse layers' rings
/// ([`ring_at`]); both move with the record, so a copy, a snapshot or an image carries them.
#[must_use]
pub(crate) fn history_elements(
    stream: &tenta_core_types::StreamShape,
    hidden: usize,
    attention_layers: usize,
) -> usize {
    ngram_history_elements(stream, hidden) + ring_elements(stream, attention_layers)
}

/// **Bytes from a record's history to sparse layer `attention_index`'s ring** (four slots of `index_head_dim` `f32`).
#[must_use]
pub(crate) fn ring_at(
    stream: &tenta_core_types::StreamShape,
    hidden: usize,
    attention_index: usize,
) -> u64 {
    ((ngram_history_elements(stream, hidden)
        + attention_index * stream.index_block * stream.index_head_dim)
        * 4) as u64
}

/// [`history_elements`] of `shape`, zero for a shape without a stream.
#[must_use]
pub(crate) fn shape_history_elements(shape: &ModelShape) -> usize {
    shape.stream.as_ref().map_or(0, |stream| {
        let attention_layers = shape
            .recurrence
            .as_ref()
            .map_or(shape.layers, |recurrence| {
                recurrence.attention_layers(shape.layers)
            });
        history_elements(stream, shape.hidden, attention_layers)
    })
}

/// **The stream's buffers as a working set prices them**: one allocation, or none for a shape without a stream.
#[must_use]
pub(crate) fn stream_working_bytes(shape: &ModelShape, rows: usize, window: usize) -> Vec<u64> {
    StreamLayout::of(shape, rows, window)
        .map(|layout| vec![allocation_bytes(layout.bytes)])
        .unwrap_or_default()
}

/// **The regions a cut prompt pass keeps as a working set prices them** ([`CutLayout::of`]): one allocation for a load
/// that cuts, none for any other, of passes of `pass` rows (a stream's buffers hold `stream_rows`).
#[must_use]
pub(crate) fn cut_working_bytes(
    shape: &ModelShape,
    (pass, stream_rows): (usize, usize),
    window: usize,
    load: CutLoad,
) -> Vec<u64> {
    let stream = StreamLayout::of(shape, stream_rows, window);
    CutLayout::of(shape, (stream.as_ref(), pass), load)
        .map(|cut| vec![allocation_bytes(cut.bytes)])
        .unwrap_or_default()
}

/// **The regions a cut prompt pass keeps** ([`CutLayout`]), cut once at the load beside the stream's buffers.
pub(super) struct CutScratch {
    pub(super) layout: CutLayout,
    buffer: MemoryBuffer,
}

impl CutScratch {
    /// Cuts `layout`'s one allocation (every region is written before it is read).
    pub(super) fn allocate(runner: &DispatchRunner, layout: CutLayout) -> io::Result<Self> {
        Ok(Self {
            layout,
            buffer: runner.allocate_device(layout.bytes)?,
        })
    }

    /// The device address of a region at `offset` of the allocation.
    pub(super) fn at(&self, offset: u64) -> u64 {
        self.buffer.va() + offset
    }

    /// **The rows a cut of `count` rows keeps between two segments**: where each lies in the pass's own buffers, where its
    /// copy lies here, and its bytes. The `hidden` rows, and a routed stream's own rows and mix rows.
    pub(super) fn rows(
        &self,
        work: &super::Scratch,
        count: usize,
        hidden: usize,
    ) -> Vec<(u64, u64, usize)> {
        let mut rows = Vec::with_capacity(3);
        if let (Some(stream), Some(kept)) = (work.stream.as_ref(), self.layout.stream) {
            let layout = &stream.layout;
            rows.push((
                stream.at(layout.stream),
                self.at(kept.rows),
                count * layout.width * 4,
            ));
            rows.push((
                stream.at(layout.mix),
                self.at(kept.mix),
                layout.slices * layout.mix_slice * 4,
            ));
        }
        rows.push((
            work.core.hidden.va(),
            self.at(self.layout.hidden),
            count * hidden * 4,
        ));
        rows
    }
}

/// The stream's buffers, cut and cleared.
pub(super) struct StreamScratch {
    pub(super) layout: StreamLayout,
    buffer: MemoryBuffer,
}

impl StreamScratch {
    /// Cuts `layout`'s one allocation, cleared (its zeros are read as zeros).
    /// Cuts `layout`'s one allocation, cleared (its zeros are read as zeros), with the indexer's turn table of a
    /// rotary base of `theta` written where it has one.
    pub(super) fn allocate(
        runner: &DispatchRunner,
        layout: StreamLayout,
        theta: f32,
    ) -> io::Result<Self> {
        let mut buffer = runner.allocate_device(layout.bytes)?;
        buffer.zero()?;
        if let Some(index) = layout.index {
            let turns: Vec<f32> = tenta_schedule::qsa::turn_table(theta)
                .iter()
                .flat_map(|&(high, low)| [high, low])
                .collect();
            buffer.write_f32(index.turns as usize, &turns)?;
        }
        Ok(Self { layout, buffer })
    }

    /// The device address of a buffer at `offset` of the allocation.
    pub(super) fn at(&self, offset: u64) -> u64 {
        self.buffer.va() + offset
    }

    /// **Writes a pass's decoded n-gram table rows** (`values` a row, row after row from the pass's first).
    pub(super) fn write_ngram_rows(&mut self, values: &[f32]) -> io::Result<()> {
        let layout = self.layout;
        if !values.len().is_multiple_of(layout.values) || values.len() / layout.values > layout.rows
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "n-gram rows of another width, or past the rows the stream was cut for",
            ));
        }
        self.buffer.write_f32(layout.ngram_in as usize, values)
    }
}

/// **One seat's consecutive rows of a pass**, as the n-gram convolution walks them: the pass row it starts at, its
/// rows, and where its history stands (the record's address).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NgramRun {
    pub(super) first: usize,
    pub(super) rows: usize,
    pub(super) history: u64,
}

/// **The n-gram layer's places, for the dispatches that compute it.**
pub(super) struct NgramAt<'a> {
    /// The three norms' weights and the convolution's taps (`[channel][tap]`) in the vector table.
    pub(super) norm_key: u64,
    pub(super) norm_query: u64,
    pub(super) norm_conv: u64,
    pub(super) conv: u64,
    /// `(activation, output) -> dispatches` of `K = ple_key e` (`width` a row) and `V = ple_value e` (`hidden`).
    pub(super) key: &'a dyn Fn(u64, u64) -> Vec<Dispatch>,
    pub(super) value: &'a dyn Fn(u64, u64) -> Vec<Dispatch>,
    /// `(output, input, width) -> dispatch`: the half form of `width`-wide rows in the pass's layout.
    pub(super) half: &'a dyn Fn(u64, u64, usize) -> Dispatch,
}

/// **The n-gram layer over `count` rows** (`tenta_reference::qwen4_exp`'s `Ple::step`): `K` and `V` from the decoded
/// table rows, each branch's gate of `V` by its normed key against its normed stream, the gated rows' norm, and each
/// run's dilated convolution over its seat's history added with the gated rows into the stream. The keys land in the
/// quarter rows and the convolution's normed rows in the normed rows, both of which the next read writes first.
pub(super) fn ngram(
    scratch: &StreamScratch,
    at: &NgramAt<'_>,
    count: usize,
    runs: &[NgramRun],
    epsilon: f32,
) -> io::Result<Vec<Dispatch>> {
    let l = scratch.layout;
    if count > l.rows
        || runs
            .iter()
            .any(|run| run.rows == 0 || run.first + run.rows > count)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "an n-gram pass past the rows its buffers were cut for",
        ));
    }
    let strides = NormStrides {
        row: l.width,
        group: l.hidden,
    };
    let grouped = |out: u64, input: u64, weight: u64| {
        norm(
            out, input, weight, l.hidden, l.branches, count, strides, strides, l.branches, epsilon,
            None,
        )
        .and_then(|dispatch| dispatch.mixed())
        .map_err(refused)
    };
    let keys = scratch.at(l.quarter);
    let mut plan = Vec::with_capacity(8 + runs.len());
    plan.push((at.half)(
        scratch.at(l.half),
        scratch.at(l.ngram_in),
        l.values,
    ));
    plan.extend((at.key)(scratch.at(l.half), keys));
    plan.extend((at.value)(scratch.at(l.half), scratch.at(l.ple_values)));
    plan.push(grouped(keys, keys, at.norm_key)?);
    plan.push(grouped(
        scratch.at(l.ple_queries),
        scratch.at(l.stream),
        at.norm_query,
    )?);
    plan.push(
        ple_gate(
            scratch.at(l.ple_gated),
            keys,
            scratch.at(l.ple_queries),
            scratch.at(l.ple_values),
            l.hidden,
            l.branches,
            count,
        )
        .and_then(|dispatch| dispatch.mixed())
        .map_err(refused)?,
    );
    plan.push(grouped(
        scratch.at(l.normed),
        scratch.at(l.ple_gated),
        at.norm_conv,
    )?);
    // a run a dispatch, its seat's history at the record's address: every row of a dispatch is seat zero's, the word
    // read from the zero rows
    let row = (l.width * 4) as u64;
    for (index, run) in runs.iter().enumerate() {
        let first = run.first as u64 * row;
        let mut dispatch = ple_conv(
            scratch.at(l.stream) + first,
            scratch.at(l.ple_gated) + first,
            scratch.at(l.normed) + first,
            at.conv,
            run.history,
            scratch.at(l.zeros),
            run.rows,
            l.width,
        )
        .and_then(|dispatch| dispatch.mixed())
        .map_err(refused)?;
        // the runs' rows and histories are apart: only the first waits for the norm before it
        dispatch.barrier = index == 0;
        plan.push(dispatch);
    }
    Ok(plan)
}

/// **The read `read` of the stream, for the dispatches that compute it**: its norm's weight in the vector table, and
/// the two products as the engine dispatches them (`down`-and-inject first, then `up`), each from the operand it is
/// handed.
pub(super) struct ReadAt<'a> {
    /// The read's index (two a layer, then the final mixer's).
    pub(super) read: usize,
    /// The norm's weight in the vector table.
    pub(super) norm: u64,
    /// Rows the `down`-and-inject product writes a row (its plane's rows).
    pub(super) mix_columns: usize,
    /// The output planes the `down`-and-inject product writes, one a slice of its contraction (one: not cut), each
    /// [`StreamLayout::mix_slice`] elements past the one before.
    pub(super) slices: usize,
    /// `(activation, output, rows) -> dispatches` of the `down`-and-inject product.
    pub(super) down: &'a dyn Fn(u64, u64, usize) -> Vec<Dispatch>,
    /// The same of the `up` product.
    pub(super) up: &'a dyn Fn(u64, u64, usize) -> Vec<Dispatch>,
}

fn refused(error: io::Error) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("a stream dispatch: {error}"),
    )
}

/// **A block's write into the stream not yet dispatched** (`count` rows of `y`, the inputs its read left `mix_columns`
/// wide over `slices` planes): the next read's norm runs it first ([`read`]), or [`write`] dispatches it alone where
/// anything else reads the stream first (the n-gram layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingWrite {
    pub(super) count: usize,
    pub(super) mix_columns: usize,
    pub(super) slices: usize,
    pub(super) y: u64,
    /// The planes `y` is summed over (one: `y` whole) and the elements between two.
    pub(super) y_slices: usize,
    pub(super) y_slice: usize,
    /// **A pair's received partial `y` is added to** (`y` then this card's own partial; the pair scaling series of
    /// 2026-12-12), its forms and the real rows: [`FusedWrite::received`]. Only a read's norm adds it.
    pub(super) received: Option<(u64, u32, u32)>,
}

/// **The gated read of `count` rows into `x`** (`hidden` `f32` a row): the two norms, `down`-and-inject, `silu`,
/// `up` and the branches' mean, the norm first running `before`, the block's write the read follows, where there is
/// one. The write's sigmoid inputs stay in the mix rows for the next [`PendingWrite`].
pub(super) fn read(
    scratch: &StreamScratch,
    at: &ReadAt<'_>,
    count: usize,
    epsilon: f32,
    x: u64,
    x_half: Option<u64>,
    before: Option<PendingWrite>,
) -> io::Result<Vec<Dispatch>> {
    // **Several rows' read runs in chunks of [`READ_CHUNK_ROWS`]** (2026-12-19): each of its five steps is row-local, so
    // a chunk's are the read's bits for its rows, and a chunk's stream, half tiles, gate rows and mix (about 30 MB at 512
    // rows) stay in the card's 64 MB Infinity Cache from the norm that writes them to the mix that reads them, where a
    // read of 1,024 rows (about 60 MB) went to memory between its steps. A pending write is cut with it, where its
    // inputs are as wide as the read's own (a chunk's `down` product then writes over no row a later chunk's norm reads).
    let cuts =
        count > READ_CHUNK_ROWS && before.is_none_or(|write| write.mix_columns == at.mix_columns);
    if !cuts {
        return read_folding(scratch, at, count, epsilon, x, x_half, before, true, 0);
    }
    let l = scratch.layout;
    let mut plan = Vec::new();
    let mut first = 0;
    while first < count {
        let rows = READ_CHUNK_ROWS.min(count - first);
        let before = before.map(|write| write.rows(first, rows, l.hidden));
        plan.extend(read_folding(
            scratch,
            at,
            rows,
            epsilon,
            x + (first * l.hidden * 4) as u64,
            x_half.map(|half| half + (first * l.hidden * 2) as u64),
            before,
            true,
            first,
        )?);
        first += rows;
    }
    Ok(plan)
}

/// **The rows a chunk of a read runs at once** ([`read`]): a multiple of the products' sixteen-row tile.
pub(super) const READ_CHUNK_ROWS: usize = 512;
const _: () = assert!(READ_CHUNK_ROWS.is_multiple_of(16));

impl PendingWrite {
    /// **The write of rows `first..first + rows`**: `y`'s rows from `first` in each of its planes, a pair's received
    /// partial's from `first` in its form (two bytes a value where bit 1 of the forms says BF16) and its real rows less
    /// the ones before.
    fn rows(self, first: usize, rows: usize, hidden: usize) -> Self {
        Self {
            count: rows,
            y: self.y + (first * hidden * 4) as u64,
            received: self.received.map(|(at, forms, real)| {
                let bytes = if forms & 2 != 0 { 2 } else { 4 };
                (
                    at + (first * hidden * bytes) as u64,
                    forms,
                    (real as usize).saturating_sub(first).min(rows) as u32,
                )
            }),
            ..self
        }
    }
}

/// **Whether a product can run a fold at its end** ([`fold`]): one dispatch of a one-row `Q8_0` or BF16 product.
fn foldable(products: &[Dispatch]) -> bool {
    matches!(
        products,
        [product] if matches!(product.program, Program::Q8GemmF16T1 | Program::Bf16GemmF16T1)
    )
}

/// **The fold word of a one-row product** (`gemm_q8::stream_fold`): its counters, `out` and its half form, the normed
/// rows `c`, the fold, the waves a key waits for (every wave of `keyed` workgroups), the fold's width and the row groups
/// a key stands for.
#[allow(clippy::too_many_arguments)]
pub(super) fn fold(
    product: &mut Dispatch,
    counters: u64,
    out: u64,
    half: Option<u64>,
    c: u64,
    operation: u64,
    keyed: usize,
    width: usize,
    groups: usize,
) {
    let waves = usize::from(product.program.threads()) / 32;
    let at = crate::kernels::product::STREAM_FOLD_ARGUMENT;
    product.arguments.extend([
        (at, counters),
        (at + 0x08, out),
        (at + 0x10, half.unwrap_or(0)),
        (at + 0x18, c),
        (at + 0x20, operation | (((keyed * waves) as u64) << 32)),
        (at + 0x28, width as u64 | ((groups as u64) << 32)),
    ]);
}

/// [`read`], its `silu` run by the `down` product's last waves and its mean by the `up` product's where `folds` and the
/// pass is one row of the one-row products (`gemm_q8::stream_fold`: `StreamOps`' bits, two launches fewer a read).
#[allow(clippy::too_many_arguments)]
fn read_folding(
    scratch: &StreamScratch,
    at: &ReadAt<'_>,
    count: usize,
    epsilon: f32,
    x: u64,
    x_half: Option<u64>,
    before: Option<PendingWrite>,
    folds: bool,
    first: usize,
) -> io::Result<Vec<Dispatch>> {
    let l = scratch.layout;
    if let Some(write) = before
        && (write.count != count || !(1..=l.slices).contains(&write.slices))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a stream write of {} rows over {} slices fused into a read of {count} rows",
                write.count, write.slices
            ),
        ));
    }
    if first + count > l.rows
        || at.mix_columns > l.mix_columns
        || at.read >= l.reads
        || !(1..=l.slices).contains(&at.slices)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a stream read of {count} rows, {} columns and {} slices (read {}) past the {} rows, {} columns and {} \
                 slices its buffers were cut for",
                at.mix_columns, at.slices, at.read, l.rows, l.mix_columns, l.slices
            ),
        ));
    }
    let strides = NormStrides {
        row: l.width,
        group: l.hidden,
    };
    // **the rows from `first` of every row-wide buffer** ([`read`]'s chunks): `f32` rows `bytes` a row, and the products'
    // half tiles, whose sixteen-row groups stand row for row (`first` a multiple of sixteen)
    let row = |buffer: u64, bytes: usize| scratch.at(buffer) + (first * bytes) as u64;
    let (stream, half, quarter) = (
        row(l.stream, l.width * 4),
        row(l.half, l.width * 2),
        row(l.quarter, l.width * 4),
    );
    let (mix, low, low_half) = (
        row(l.mix, at.mix_columns * 4),
        row(l.low, l.rank * 4),
        row(l.low_half, l.rank * 2),
    );
    let mut plan = Vec::with_capacity(9);
    // **One norm writes the normed rows and the half form of their quarter** (the read was two norms, the second over
    // the gains times a quarter, and a conversion): `(x · r) · w · 0.25` is the second norm's `(x · r) · (w / 4)` bit for
    // bit, a power of two's product being exact. One row's half form is the single-token products' flat order, several
    // rows' the products' tile (`PrefillHalf`'s layout, its conversion gone). The quarter's `f32` rows are not stored:
    // the `up` product overwrote them before anything read them (2026-12-17, a quarter of the norm's bytes)
    let flat = count == 1;
    // **Several rows' read stores no normed rows** (a prompt's or a decode step's, 2026-12-19): the norm stores each row's four scales at
    // the normed buffer's start in their place, and the mix recomputes `(x · r) · w` from the stream bit for bit
    // (`STREAM_OP_MIX_STREAM`): 32 MB a read of 1,024 rows neither written nor read back. One row keeps its rows, which
    // its folded `up` product reads.
    let scales = (!flat).then(|| row(l.normed, l.branches * 4));
    plan.push(
        norm(
            if scales.is_some() {
                0
            } else {
                scratch.at(l.normed)
            },
            stream,
            at.norm,
            l.hidden,
            l.branches,
            count,
            strides,
            strides,
            l.branches,
            epsilon,
            Some(Quartered {
                rows: None,
                half: Some(half),
                tile: !flat,
            }),
        )
        .map(|dispatch| match scales {
            Some(at) => dispatch.with_scales(at),
            None => dispatch,
        })
        .and_then(|dispatch| match before {
            Some(write) => dispatch.with_write(FusedWrite {
                y: Operand::new(write.y, l.hidden),
                inputs: Operand::new(row(l.mix, write.mix_columns * 4), write.mix_columns),
                first: l.rank as u32,
                slices: write.slices as u32,
                slice_stride: l.mix_slice as u32,
                y_slices: write.y_slices as u32,
                y_slice_stride: write.y_slice as u32,
                received: write.received,
            }),
            None => Ok(dispatch),
        })
        .and_then(|dispatch| dispatch.mixed())
        .map_err(refused)?,
    );
    let counters = scratch.at(l.fold) + (at.read * l.fold_words * 4) as u64;
    let up_counters = counters + (l.rank.div_ceil(FOLD_GROUP_ROWS) * 4) as u64;
    let mut down = (at.down)(half, mix, count);
    // a key of the `down` product is its row group, met by every slice's workgroup of it
    let folds_silu = folds && flat && foldable(&down);
    if folds_silu {
        fold(
            &mut down[0],
            counters,
            low,
            Some(low_half),
            0,
            crate::kernels::product::STREAM_FOLD_SILU,
            at.slices,
            l.rank,
            u32::MAX as usize,
        );
    }
    plan.extend(down);
    if !folds_silu {
        plan.push(
            ops(
                STREAM_OP_SILU,
                l.rank,
                count,
                Operand::new(low, l.rank),
                Operand::new(mix, at.mix_columns),
                Operand::default(),
                Operand::default(),
                [0; 3],
            )
            .map(|dispatch| {
                let dispatch = dispatch.with_slices(at.slices as u32, l.mix_slice as u32);
                if flat {
                    dispatch.with_flat_half(low_half)
                } else {
                    dispatch.with_tile_half(low_half)
                }
            })
            .and_then(|dispatch| dispatch.mixed())
            .map_err(refused)?,
        );
    }
    // the `up` product's output lands in the quarter rows' buffer, which the norm above no longer writes
    let mut up = (at.up)(low_half, quarter, count);
    // a key of the `up` product is a row group of one branch, met by the four branches' workgroups of it
    let folds_mix = folds
        && flat
        && foldable(&up)
        && l.branches == 4
        && l.hidden.is_multiple_of(FOLD_GROUP_ROWS)
        && !up[0]
            .arguments
            .iter()
            .any(|&(word, _)| word == crate::kernels::product::SLICE_ARGUMENT);
    if folds_mix {
        fold(
            &mut up[0],
            up_counters,
            x,
            x_half,
            scratch.at(l.normed),
            crate::kernels::product::STREAM_FOLD_MIX,
            l.branches,
            l.hidden,
            l.hidden / FOLD_GROUP_ROWS,
        );
    }
    plan.extend(up);
    if folds_mix {
        return Ok(plan);
    }
    plan.push(
        match scales {
            Some(scales) => ops(
                STREAM_OP_MIX_STREAM,
                l.hidden,
                count,
                Operand::new(x, l.hidden),
                Operand::new(quarter, l.width),
                Operand::new(scales, l.branches),
                Operand::new(stream, l.width),
                // the norm's gains are one group a branch (its `weight_groups`)
                [l.hidden as u32, 0, 0],
            )
            .map(|dispatch| dispatch.with_gains(at.norm)),
            None => ops(
                STREAM_OP_MIX,
                l.hidden,
                count,
                Operand::new(x, l.hidden),
                Operand::new(quarter, l.width),
                Operand::default(),
                Operand::new(scratch.at(l.normed), l.width),
                [0; 3],
            ),
        }
        .map(|dispatch| match x_half {
            Some(half) if flat => dispatch.with_flat_half(half),
            Some(half) => dispatch.with_tile_half(half),
            None => dispatch,
        })
        .and_then(|dispatch| dispatch.mixed())
        .map_err(refused)?,
    );
    // `x`'s half form for the block's products: written by the mix, one row's flat or several rows' tile
    Ok(plan)
}

/// **The gated write `pending` as a launch of its own**: its `count` rows of `y` (`hidden` `f32` a row) into the
/// stream, the sigmoid inputs the read `mix_columns` wide left in the mix rows past the rank columns, summed over the
/// read's `slices` output planes.
pub(super) fn write(scratch: &StreamScratch, pending: PendingWrite) -> io::Result<Dispatch> {
    let PendingWrite {
        count,
        mix_columns,
        slices,
        y,
        y_slices,
        ..
    } = pending;
    let l = scratch.layout;
    if y_slices > 1 || pending.received.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a stream write of a cut `y` dispatched without a norm to add its planes",
        ));
    }
    if !(1..=l.slices).contains(&slices) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a stream write over {slices} slices; its buffers hold {}",
                l.slices
            ),
        ));
    }
    ops(
        STREAM_OP_WRITE,
        l.hidden,
        count,
        Operand::new(scratch.at(l.stream), l.width),
        Operand::new(y, l.hidden),
        Operand::new(scratch.at(l.mix), mix_columns),
        Operand::default(),
        [l.rank as u32, 0, 0],
    )
    .map(|dispatch| dispatch.with_slices(slices as u32, l.mix_slice as u32))
    .and_then(|dispatch| dispatch.mixed())
    .map_err(refused)
}

/// **The embedding's rows broadcast into the four branches.**
pub(super) fn broadcast(scratch: &StreamScratch, count: usize, rows: u64) -> io::Result<Dispatch> {
    let l = scratch.layout;
    ops(
        STREAM_OP_BROADCAST,
        l.hidden,
        count,
        Operand::new(scratch.at(l.stream), l.width),
        Operand::new(rows, l.hidden),
        Operand::default(),
        Operand::default(),
        [0; 3],
    )
    .and_then(|dispatch| dispatch.mixed())
    .map_err(refused)
}

/// **The shared expert's gated activation**: `silu(gate) · up` of `count` rows `width` wide, each operand summed over its
/// `slices` planes `slice` elements apart, as the half form at `out` its product reads: a single row's in the
/// single-token product's order, several rows' in the products' sixteen-token tile (`PrefillHalf`'s layout).
pub(super) fn silu_mul(
    count: usize,
    width: usize,
    slices: usize,
    slice: usize,
    gate: u64,
    up: u64,
    out: u64,
) -> io::Result<Dispatch> {
    ops(
        STREAM_OP_SILU_MUL,
        width,
        count,
        Operand::new(out, width),
        Operand::new(gate, width),
        Operand::default(),
        Operand::new(up, width),
        [0; 3],
    )
    .and_then(|dispatch| {
        let dispatch = dispatch.with_slices(slices as u32, slice as u32);
        let dispatch = if count == 1 {
            dispatch.with_flat_half(out)
        } else {
            dispatch.with_tile_half(out)
        };
        dispatch.mixed()
    })
    .map_err(refused)
}

/// **The shared expert's output gated in place**: `shared = shared · σ(logit)` (one logit a row, the router's). The routed
/// combine then adds the experts' sum into it: `gated + ffn`, which is `(+0 + ffn) + gated` — the routed experts' sum
/// first, as the oracle adds them — bit for bit, an `f32` addition being commutative and the combine's sum never `-0`.
pub(super) fn shared_gate(
    scratch: &StreamScratch,
    count: usize,
    shared: u64,
) -> io::Result<Dispatch> {
    let l = scratch.layout;
    ops(
        STREAM_OP_SIGMOID_GATE,
        l.hidden,
        count,
        Operand::new(shared, l.hidden),
        Operand::new(shared, l.hidden),
        Operand::new(scratch.at(l.shared_logit), 1),
        Operand::default(),
        // b[(j / 1) · 0 + j mod 1 + 0]: the row's one logit for every column
        [1, 0, 0],
    )
    .and_then(|dispatch| dispatch.mixed())
    .map_err(refused)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tenta_core_types::{MoeShape, RecurrenceShape, StreamShape};

    /// **A window of 131,072 positions fits the selection's words**: its last position sees 32,768 blocks, the
    /// selection's most; one position more is refused.
    #[test]
    fn a_window_of_131072_positions_takes_the_most_words() {
        assert_eq!(IndexLayout::words(131_072), Some(IndexLayout::MOST_WORDS));
        assert_eq!(IndexLayout::words(131_073), None);
        assert_eq!(IndexLayout::words(1), Some(1));
        // the longest window the host is told of is the one the load admits
        let longest =
            super::super::SPARSE_ATTENTION_MOST_BLOCKS * tenta_schedule::qsa::BLOCK_POSITIONS;
        assert_eq!(longest, 131_072);
        assert!(IndexLayout::words(longest).is_some());
        assert!(IndexLayout::words(longest + 1).is_none());
    }

    /// **Qwen4-35B-A3B's shape** as its GGUF states it: 40 layers of 2,048, four branches over a rank of 256.
    pub(crate) fn qwen4_35b() -> ModelShape {
        ModelShape {
            kv_layout: None,
            moe: Some(MoeShape {
                expert_count: 256,
                top_k: 8,
                expert_width: 512,
                shared_experts: 1,
                shared_width: 512,
                moe_layers: 40,
                shared_gate: true,
            }),
            layers: 40,
            hidden: 2_048,
            feed_forward: 512,
            query_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            kv_elements: 512,
            rotary_dim: 64,
            rope_base: 10_000_000.0,
            epsilon: 1e-6,
            context: 4_096,
            vocabulary: 248_320,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads: 32,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
            stream: Some(StreamShape {
                branches: 4,
                branch_rank: 256,
                index_heads: 4,
                index_kv_heads: 1,
                index_head_dim: 128,
                index_budget: 2_048,
                index_block: 4,
                table_layer: 1,
                table_rows: 160_003_584 / 128,
                table_width: 128,
                table_heads: 16,
                table_conv_kernel: 4,
                table_conv_dilation: 3,
                draft_layers: 0,
            }),
        }
    }

    /// **The layout holds every buffer apart, each 256-byte aligned, inside the allocation.**
    #[test]
    fn the_layout_holds_every_buffer_apart() {
        let shape = qwen4_35b();
        let l = StreamLayout::of(&shape, 256, 32_768).expect("a stream shape");
        let spans = [
            (l.stream, 256 * l.width * 4),
            (l.normed, 256 * l.width * 4),
            (l.quarter, 256 * l.width * 4),
            (l.half, 256 * l.width * 2),
            (l.mix, l.slices * 256 * l.mix_columns * 4),
            (l.low, 256 * l.rank * 4),
            (l.low_half, 256 * l.rank * 2),
            (l.zeros, 256 * l.hidden * 4),
            (l.shared_logit, 256 * 4),
            (
                l.route_partials,
                256 * super::super::routed::ROUTE_E256_PARTIAL_BYTES,
            ),
            (l.ngram_in, 256 * l.values * 4),
            (l.ple_values, 256 * l.hidden * 4),
            (l.ple_queries, 256 * l.width * 4),
            (l.ple_gated, 256 * l.width * 4),
        ];
        for pair in spans.windows(2) {
            assert!(pair[0].0 + pair[0].1 as u64 <= pair[1].0);
        }
        assert!(spans.iter().all(|(at, _)| at % 256 == 0));
        let (last, length) = spans[spans.len() - 1];
        assert!(last + length as u64 <= l.bytes);
        assert_eq!(
            (l.width, l.rank, l.mix_columns, l.reads),
            (8_192, 256, 384, 81)
        );
        let mut plain = shape;
        plain.stream = None;
        assert!(stream_working_bytes(&plain, 256, 32_768).is_empty());
    }

    /// **The regions a cut prompt pass keeps are cut and priced only for a load that can cut** (ABI 80): a load of every
    /// layer (one card, or a routed stream's group's rank), a half-precision cache and no disk tier answer them, apart and
    /// inside their allocation, a rank and a hybrid without a stream one record; a stage, a grid card, the FP8 cache, a disk
    /// tier, a hybrid's rank and a shape without a recurrence answer none, and the price is the cut's.
    ///
    /// **Mutation caught.** The predicate answering a region for a load of any one of those kinds (81.8 MB priced and
    /// held for a load that never cuts), or the price read off another predicate than the cut's.
    #[test]
    fn the_cut_regions_are_a_cutting_loads_alone() {
        let shape = qwen4_35b();
        let stream = StreamLayout::of(&shape, 256, 32_768).expect("a stream shape");
        let cuts = CutLoad {
            every_layer: true,
            group: false,
            grid: false,
            fp8_cache: false,
            disk_tier: false,
        };
        let cut = CutLayout::of(&shape, (Some(&stream), 256), cuts).expect("a load that cuts");
        let kept = cut.stream.expect("a stream's rows");
        assert_eq!(cut.context, None);
        let spans = [
            (kept.rows, 256 * stream.width * 4),
            (cut.hidden, 256 * stream.hidden * 4),
            (kept.mix, stream.slices * stream.mix_slice * 4),
            (cut.record.at, cut.record.bytes),
        ];
        for pair in spans.windows(2) {
            assert!(pair[0].0 + pair[0].1 as u64 <= pair[1].0);
        }
        assert!(cut.record.at + cut.record.bytes as u64 <= cut.bytes);
        assert_eq!(cut.record.bytes, cut_record_bytes(&shape));
        assert_eq!(cut.record.records, 1);
        // a stream cut for the packed pass walks one record a whole chunk it packs (ABI 82), each apart
        let wide = StreamLayout::of(&shape, 2_048, 32_768).expect("a stream shape");
        let packed = CutLayout::of(&shape, (Some(&wide), 256), cuts).expect("a load that cuts");
        assert_eq!(packed.record.records, 8);
        assert!(
            packed.record.stride
                >= packed.record.bytes as u64 + super::super::record_layout::STATE_TAIL_BYTES
        );
        assert!(packed.record.copy(7) + packed.record.stride <= packed.bytes);
        assert_eq!(
            cut_working_bytes(&shape, (256, 256), 32_768, cuts),
            vec![allocation_bytes(cut.bytes)]
        );
        // a group's rank walks one record whatever its pass (it cuts a lone pass alone, every rank at its rank 0's
        // layer)
        let rank = CutLayout::of(
            &shape,
            (Some(&wide), 256),
            CutLoad {
                group: true,
                ..cuts
            },
        )
        .expect("a rank that cuts");
        assert_eq!(rank.record.records, 1);
        assert_eq!((rank.stream, rank.hidden), (packed.stream, packed.hidden));
        assert!(rank.bytes < packed.bytes);
        let mut hybrid = shape;
        hybrid.stream = None;
        // Qwen3.8 27B's width: a row of it is no whole number of the copy program's steps
        hybrid.hidden = 5_120;
        for load in [
            CutLoad {
                every_layer: false,
                ..cuts
            },
            CutLoad {
                group: true,
                grid: true,
                ..cuts
            },
            CutLoad {
                fp8_cache: true,
                ..cuts
            },
            CutLoad {
                disk_tier: true,
                ..cuts
            },
        ] {
            let of = |shape: &ModelShape, stream| CutLayout::of(shape, (stream, 256), load);
            assert_eq!(of(&shape, Some(&stream)), None, "{load:?}");
            assert_eq!(of(&hybrid, None), None, "{load:?}");
            for shape in [&shape, &hybrid] {
                assert!(cut_working_bytes(shape, (256, 256), 32_768, load).is_empty());
            }
        }
        // a hybrid without a stream keeps its residual rows, its drafter's context and one record, on a whole card alone
        let own = CutLayout::of(&hybrid, (None, 256), cuts).expect("a hybrid that cuts");
        assert_eq!((own.stream, own.record.records), (None, 1));
        let context = own.context.expect("room for a drafter's context");
        let rows = (256 * hybrid.hidden * 4) as u64;
        assert!(own.hidden + rows <= context && context + rows <= own.record.at);
        assert!(own.record.at + own.record.stride <= own.bytes);
        assert_eq!(
            cut_working_bytes(&hybrid, (256, 2_048), 32_768, cuts),
            vec![allocation_bytes(own.bytes)]
        );
        let rank = CutLoad {
            group: true,
            ..cuts
        };
        assert_eq!(CutLayout::of(&hybrid, (None, 256), rank), None);
        // and a model that folds no state cuts nothing here
        let mut rewinds = hybrid;
        rewinds.recurrence = None;
        assert_eq!(CutLayout::of(&rewinds, (None, 256), cuts), None);
    }
}
