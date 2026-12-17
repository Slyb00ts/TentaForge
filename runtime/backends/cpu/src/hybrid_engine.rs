// =============================================================================
// File: hybrid_engine.rs
// Description: The CPU's hybrid Qwen3.5 model (`qwen35-hybrid`, ADR-0016 amendment of 2026-10-06) as a sealed program over its resident arena — every plane admitted at the CPU's strides and read in place, interleaved — and the seat it runs on: the fp16 key and value caches of the attention layers, the f32 recurrent state and convolution window of the others, and the working buffers of one chunk, all allocated when the seat is made.
// Example: let program = HybridProgram::new(&metadata, &constants, weights.len())?; let seat = program.seat(positions)?;
// =============================================================================

//! **What this module is (TF-P02-104 slice 1).** The data a hybrid step reads and writes, and
//! nothing that steps yet: the step itself is slice 2 (the operations and their order are
//! `tenta_reference::qwen35`'s, the products [`crate::dense_kernels`]'s) and the words that run it
//! are slice 3. What is here is what slice 2 plugs into, fixed now so that the load, the seal and the
//! placement ledger already answer the bytes a running seat holds.
//!
//! **The planes are read where they lie.** `qwen35-hybrid` keeps every matrix in the producer's
//! interleaved layout (ADR-0016's mixed recipe: groups of 32 rows, `Q4_K` as code 7, `Q5_K` as 121,
//! `Q6_K` as 8, `Q8_0` as the 272-byte step of code 6) — on every backend, not only AMD: the
//! manifest is the one the Apple GPU reads. The CPU reads that layout through
//! [`Layout::Interleaved`] rather than keeping a second, row-major copy: a copy would double the
//! weights' memory for no change in any bit (an interleaved plane and the same blocks row-major
//! answer the same products, `interleaved_planes_answer_the_row_major_bits_and_the_fixed_tree`).
//! No matrix of the profile is `F32`: the `F32` tensors (norms, the convolution taps, `ssm_a`,
//! `ssm_dt.bias`) are the constants span's, copied into the program's vector arena.
//!
//! **A seat.** Each attention layer (one in `full_attention_interval`) keeps a key and a value cache
//! of `positions × kv_heads × head_dim` half-precision values, as the seat's record of its load's
//! key/value pool ([`crate::kv_arena`], ADR-0069 B3: blocks of sixteen positions of the layer's key
//! and value arenas, read through the record's row of the shared block table); each recurrent layer keeps its state,
//! `value_heads` squares of `state × state` `f32` values, and its convolution window, the last
//! `conv_kernel − 1` rows of every channel. A seat's working buffers serve one chunk of at most
//! [`HYBRID_CHUNK_TOKENS`] tokens: the per-token rows of every role ([`pass_rows`]), the cells the
//! products write, and each pool participant's attention scores over the served window. Nothing is
//! allocated by a step; [`HybridSeat::allocations`] lists what the seat holds, and
//! [`seat_allocations`] the same list from the shape alone, which is what a begin reserves.

use crate::dense_kernels::{BLOCK_ELEMENTS, Layout, Quant, plane_bytes};
use crate::kv_arena::{CpuKvArenas, KvRecord};
use std::io;
use std::sync::atomic::AtomicU32;
use tenta_execution_artifact::ResidentMetadata;
use tenta_schedule::image_rows::ImageCursor;
use tenta_schedule::imrope::SeatRope;
use tenta_schedule::mixed::{MixedPlan, mixed_plan};
use tenta_schedule::plane::{Kind, Plane};

/// The most tokens one chunk of a step carries; a longer prompt is cut into chunks of this many.
pub(crate) const HYBRID_CHUNK_TOKENS: usize = 256;

/// **The most participants a hybrid step leases**, each with its own attention scores while a step
/// attends and its own dequantized tile while a product runs: a spanning lease over every L3 domain
/// (`WorkerPool::lease_spanning`), because both halves of a step want the whole machine — a decoded
/// token streams every weight once (a 7950X reads 62.9 GB/s from one of its two domains and 72.7
/// GB/s from both, TF-P02-104 speed evidence) and a prompt pass is compute-bound. Thirty-two covers a
/// 32-core machine; the pool grants fewer where the machine has fewer cores or is loaded.
pub(crate) const PARTICIPANTS: usize = 32;

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// **The widths of a hybrid model**, from its declared shape: the attention's, the recurrence's
/// and the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HybridWidths {
    pub hidden: usize,
    pub feed_forward: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub state: usize,
    pub conv_kernel: usize,
    pub vocabulary: usize,
}

impl HybridWidths {
    /// The rows of a gated `attn_q`: each head's query and its output gate.
    pub(crate) const fn query_rows(&self) -> usize {
        2 * self.query_heads * self.head_dim
    }

    /// Key (or value) elements of one position of one attention layer.
    pub(crate) const fn kv(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// What a parts scratch of this model is sized by ([`PartsWidths`]).
    pub(crate) const fn parts(&self) -> PartsWidths {
        PartsWidths {
            query_heads: self.query_heads,
            head_dim: self.head_dim,
            row_bytes: self.kv() * 2,
        }
    }

    /// The attention's output row, the input of `attn_output`.
    pub(crate) const fn attended(&self) -> usize {
        self.query_heads * self.head_dim
    }

    /// The query, key and value streams of one recurrent row: the convolution's channels.
    pub(crate) const fn channels(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.state
    }

    /// Value heads by the state width: the recurrence's output row.
    pub(crate) const fn inner(&self) -> usize {
        self.value_heads * self.state
    }

    /// One recurrent layer's state: a `state × state` square a value head.
    pub(crate) const fn state_elements(&self) -> usize {
        self.value_heads * self.state * self.state
    }

    /// The convolution window carried across steps: `conv_kernel − 1` rows of every channel.
    pub(crate) const fn window_elements(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.channels()
    }

    /// The widest row any product of a layer answers.
    pub(crate) fn widest_rows(&self) -> usize {
        [
            self.query_rows(),
            self.kv(),
            self.hidden,
            self.channels(),
            self.inner(),
            self.value_heads,
            self.feed_forward,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// The widest input any product reads.
    pub(crate) fn widest_columns(&self) -> usize {
        self.hidden
            .max(self.attended())
            .max(self.inner())
            .max(self.feed_forward)
    }

    /// **The vector arena's length the shape implies** (the Apple engine's rule): per attention
    /// layer its two norms and its query and key head norms, per recurrent layer its two norms, the
    /// `ssm_norm`, the convolution taps, `ssm_a` and `ssm_dt.bias`, and the output norm.
    pub(crate) const fn vector_elements(&self, layers: usize, attention_layers: usize) -> usize {
        let full = 2 * self.hidden + 2 * self.head_dim;
        let recurrent = 2 * self.hidden
            + self.state
            + self.conv_kernel * self.channels()
            + 2 * self.value_heads;
        attention_layers * full + (layers - attention_layers) * recurrent + self.hidden
    }
}

/// The roles of a chunk's per-token rows, in the order [`pass_rows`] sizes them.
pub(crate) const PASS_ROLES: usize = 18;

/// **Elements per token of each working row** of a chunk: the hidden state, the normed row and the
/// projected row; the attention's query projection (query and gate), key, value and attended row;
/// the recurrence's mixed and convolved streams, `z`, alpha, beta, the rule's output and its gated
/// form; the feed-forward's gate, up and activation; and the rotary's cosines and sines.
pub(crate) const fn pass_rows(widths: &HybridWidths) -> [usize; PASS_ROLES] {
    [
        widths.hidden,
        widths.hidden,
        widths.hidden,
        widths.query_rows(),
        widths.kv(),
        widths.kv(),
        widths.attended(),
        widths.channels(),
        widths.channels(),
        widths.inner(),
        widths.value_heads,
        widths.value_heads,
        widths.inner(),
        widths.inner(),
        widths.feed_forward,
        widths.feed_forward,
        widths.feed_forward,
        widths.rotary_dim,
    ]
}

/// What an allocation of a seat is, for the placement ledger: the persistent state a seat carries
/// between steps (the ledger's cache), or the working buffers of one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Holding {
    Cache,
    Working,
}

/// **Every allocation a seat of `positions` positions holds, from the shape alone**, in the order
/// [`HybridProgram::seat`] makes them: per attention layer its record's blocks of the key arena and
/// of the value arena (ADR-0069 B3: the window's positions, the last block short), per recurrent
/// layer its state and window, the record's row of the block table and the two tables that hold the
/// states and windows, then the working rows, the product cells and the participants' attention
/// scores. Bytes, before page rounding.
pub(crate) fn seat_allocations(
    widths: &HybridWidths,
    layers: usize,
    attention_layers: usize,
    positions: usize,
) -> Option<Vec<(Holding, u64)>> {
    let recurrent = layers.checked_sub(attention_layers)?;
    let bytes = |elements: usize, size: usize| u64::try_from(elements.checked_mul(size)?).ok();
    let chunk = HYBRID_CHUNK_TOKENS.min(positions);
    let cache = bytes(positions.checked_mul(widths.kv())?, 2)?;
    let state = bytes(widths.state_elements(), 4)?;
    let window = bytes(widths.window_elements(), 4)?;
    let table = std::mem::size_of::<Vec<f32>>();
    // the record's row of the block table: a block of the window an entry (none without attention)
    let block_row = if attention_layers == 0 || widths.kv() == 0 {
        0
    } else {
        bytes(
            positions.div_ceil(crate::placement::CPU_CACHE_BLOCK_POSITIONS),
            std::mem::size_of::<u32>(),
        )?
    };
    let mut list = Vec::new();
    for _ in 0..attention_layers {
        list.push((Holding::Cache, cache));
        list.push((Holding::Cache, cache));
    }
    for _ in 0..recurrent {
        list.push((Holding::Cache, state));
        list.push((Holding::Cache, window));
    }
    list.push((Holding::Cache, block_row));
    for count in [recurrent, recurrent] {
        list.push((Holding::Cache, bytes(count, table)?));
    }
    let row: usize = pass_rows(widths).iter().sum();
    list.push((Holding::Working, bytes(chunk.checked_mul(row)?, 4)?));
    let cells = chunk
        .checked_mul(widths.widest_rows())?
        .max(widths.vocabulary);
    list.push((Holding::Working, bytes(cells, 4)?));
    let scores = PARTICIPANTS.checked_mul(positions.checked_add(widths.head_dim)?)?;
    list.push((Holding::Working, bytes(scores, 4)?));
    Some(list)
}

/// The page-charged bytes of `list`, cache and working apart.
pub(crate) fn charged(list: &[(Holding, u64)], page: u64) -> Option<(u64, u64)> {
    let mut sums = (0_u64, 0_u64);
    for (holding, bytes) in list {
        let charge = crate::memory_budget::charge(*bytes, page).ok()?;
        let sum = match holding {
            Holding::Cache => &mut sums.0,
            Holding::Working => &mut sums.1,
        };
        *sum = sum.checked_add(charge)?;
    }
    Some(sums)
}

/// **The transient tiles the products dequantize into** while a seat steps: each pool participant
/// holds four rows of the widest input or a prompt product's blocked column block and carried
/// lanes (`dense_kernels::products_scratch`), allocated once a step that needs them. Reserved beside a seat, never held by
/// it (the encoder's worker peak, for the same reason).
pub(crate) fn worker_peak(widths: &HybridWidths) -> Option<u64> {
    let tile = crate::dense_kernels::products_scratch(widths.widest_columns());
    u64::try_from(PARTICIPANTS.checked_mul(tile)?)
        .ok()?
        .checked_mul(4)
}

/// A weight plane as the CPU reads it: where it starts in the weights arena, its block encoding
/// and layout, the rows a product reads and the columns it multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HybridPlane {
    pub quant: Quant,
    pub layout: Layout,
    pub offset: usize,
    /// The rows a product answers: the model's real rows, never the producer's padding.
    pub rows: usize,
    /// The rows the plane stores, padding included.
    pub stored_rows: usize,
    pub columns: usize,
}

impl HybridPlane {
    /// **Admits a plane as the matrix its role names**: an encoding the CPU computes, at the CPU's
    /// stride, in a layout it reads, with the columns the role multiplies and at least the rows it
    /// answers, its groups those rows' and its bytes inside the weights arena.
    fn of(
        plane: Option<Plane>,
        rows: usize,
        columns: usize,
        arena: usize,
        what: &str,
    ) -> io::Result<Self> {
        let plane = plane.ok_or_else(|| invalid(format!("the plan lost its {what} plane")))?;
        let quant = quant_of(plane.kind).ok_or_else(|| {
            invalid(format!(
                "the {what} plane is {:?}, which the CPU does not compute",
                plane.kind
            ))
        })?;
        let layout = match plane.group_shift {
            0 => Layout::RowMajor,
            5 => Layout::Interleaved,
            other => {
                return Err(invalid(format!(
                    "the {what} plane's group shift {other} is no layout the CPU reads"
                )));
            }
        };
        let offset = usize::try_from(plane.offset).map_err(|_| invalid("a plane offset"))?;
        let stored = plane.rows;
        let whole = layout == Layout::RowMajor
            || stored.is_multiple_of(crate::dense_kernels::INTERLEAVE_ROWS);
        if plane.block_bytes != quant.block_bytes()
            || plane.columns != columns
            || columns == 0
            || !columns.is_multiple_of(BLOCK_ELEMENTS)
            || stored < rows
            || plane.groups != rows.div_ceil(32)
            || !whole
            || plane.bytes != plane_bytes(quant, stored, columns)
            || offset
                .checked_add(plane.bytes)
                .is_none_or(|end| end > arena)
        {
            return Err(invalid(format!(
                "a {what} plane of {stored} rows ({} groups) by {} columns, {} bytes at {offset}, \
                 and the shape reads {rows} by {columns} from an arena of {arena}",
                plane.groups, plane.columns, plane.bytes
            )));
        }
        Ok(Self {
            quant,
            layout,
            offset,
            rows,
            stored_rows: stored,
            columns,
        })
    }

    /// **What the integer product reads of this plane**: its format class (`Q4_K`, `Q5_K`, `Q6_K`, resident `Q8`) and its place in the arena. The encoding code names the format
    /// only (the layout is stated to the job beside it), the stored rows are the plane's, padding included.
    pub(crate) fn geometry(&self) -> (crate::encoder_int::PlaneGeometry, bool) {
        let encoding = match self.quant {
            Quant::Q4K => 7,
            Quant::Q6K => 8,
            Quant::Q5K => tenta_core_types::encoding_code::Q5_K_RESIDENT,
            Quant::Q8 | Quant::F16 => 6,
            Quant::Q40 => tenta_core_types::encoding_code::Q4_0_SOURCE,
        };
        (
            crate::encoder_int::PlaneGeometry {
                encoding,
                rows: self.stored_rows,
                padding: self.stored_rows - self.rows,
                columns: self.columns,
                block_bytes: self.quant.block_bytes(),
                length: plane_bytes(self.quant, self.stored_rows, self.columns) as u64,
                offset: self.offset as u64,
            },
            self.layout == Layout::RowMajor,
        )
    }

    /// The format class the integer product reads this plane as, `None` for a plane it does not read (half precision).
    pub(crate) fn int_format(&self) -> Option<crate::encoder_int::IntFormat> {
        use crate::encoder_int::IntFormat;
        match self.quant {
            Quant::Q4K => Some(IntFormat::Q4),
            Quant::Q5K => Some(IntFormat::Q5),
            Quant::Q6K => Some(IntFormat::Q6),
            Quant::Q8 | Quant::Q40 => Some(IntFormat::Q8),
            Quant::F16 => None,
        }
    }

    /// The plane's bytes in the weights arena.
    pub(crate) fn bytes<'a>(&self, arena: &'a [u8]) -> io::Result<&'a [u8]> {
        let length = plane_bytes(self.quant, self.stored_rows, self.columns);
        arena
            .get(self.offset..self.offset + length)
            .ok_or_else(|| invalid("a plane lies outside the weights arena"))
    }
}

/// The CPU product of a resident block encoding, or `None`.
const fn quant_of(kind: Kind) -> Option<Quant> {
    match kind {
        Kind::Q4 => Some(Quant::Q4K),
        Kind::Q5 => Some(Quant::Q5K),
        Kind::Q6 => Some(Quant::Q6K),
        Kind::Q8 => Some(Quant::Q8),
        _ => None,
    }
}

/// The stride of a resident block the CPU's kernels read, for `mixed_plan`'s admission; zero for an
/// encoding they do not.
fn cpu_block_bytes(kind: Kind) -> usize {
    quant_of(kind).map_or(0, Quant::block_bytes)
}

/// A layer's mixer: gated full attention or the gated delta rule. Vector fields are offsets into the
/// program's vector arena.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mixer {
    Attention {
        query: HybridPlane,
        key: HybridPlane,
        value: HybridPlane,
        output: HybridPlane,
        query_norm: usize,
        key_norm: usize,
    },
    Recurrence {
        qkv: HybridPlane,
        gate: HybridPlane,
        alpha: HybridPlane,
        beta: HybridPlane,
        output: HybridPlane,
        ssm_norm: usize,
        conv: usize,
        ssm_a: usize,
        dt_bias: usize,
    },
}

/// One layer: its mixer, the feed-forward and the two norms around them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HybridLayer {
    pub mixer: Mixer,
    pub ffn_gate: HybridPlane,
    pub ffn_up: HybridPlane,
    pub ffn_down: HybridPlane,
    pub attn_norm: usize,
    pub post_norm: usize,
}

/// **A sealed hybrid model**: its layers, the embedding the prompt's rows are gathered from, the
/// head (the embedding itself where the file ties them), the vector arena and the constants of the
/// shape.
#[derive(Debug)]
pub(crate) struct HybridProgram {
    pub widths: HybridWidths,
    pub layers: Vec<HybridLayer>,
    pub embedding: HybridPlane,
    pub head: HybridPlane,
    pub output_norm: usize,
    pub vectors: Vec<f32>,
    /// **The words no row answers** (ABI 85): set to negative infinity in every logits row a call writes.
    pub suppressed: Vec<u32>,
    pub epsilon: f32,
    pub rope_base: f32,
    /// The declared interval, held at the seal; the layers' mixers are what a step reads.
    #[allow(dead_code)]
    pub full_attention_interval: usize,
    /// **The image placeholder whose rows a paired tower's rows replace** (ABI 38, ADR-0065 §4):
    /// the Qwen 3.5 family's `<|image_pad|>` where the vocabulary holds it, `None` otherwise (a
    /// model that takes no image rows).
    pub image_token: Option<u32>,
    /// **The product a prompt token's planes are read by** (`prefill_rows`): the integer one (activations
    /// quantised to `Q8` blocks, dotted against the planes' own codes) or the exact `f32` one. A token is a
    /// prompt token or a decode token by the word that carries it (no CPU word carries both), and a row's bits
    /// are the same alone and in any batch of its own class. Set by the load's plan at the seal.
    pub prompt_compute: crate::encoder_int::Compute,
    /// **The product a decode token's planes and every token's vocabulary head are read by** (the step words, and the
    /// head of a prompt's deciding row too, so a token's head is one function on both roads): the integer one or the
    /// exact `f32` one, the plan's `decode-activation` (owner decision of 2026-11-25; the exact one where the plan names
    /// none). Set by the load's plan at the seal.
    pub decode_compute: crate::encoder_int::Compute,
    /// **The scores and sums of a row group attended part by part** (`kv_stream::attend_parts`: a seat past the stream
    /// window, a long context in memory): one buffer a load, a pass at a time, sized for the window and charged at the
    /// seal ([`Self::hold_parts`], [`parts_bytes`]); empty where no pass of the load reads in parts.
    pub parts: std::sync::Mutex<Vec<f32>>,
}

/// **The key bytes of a row's context (its positions times a position's key row) from which a pass in memory reads
/// that context in parts** (the x86-64 figure, measured on a Ryzen 9 7950X with two hybrids,
/// `evidence/TF-P02-104/cpu-attention-in-parts-20261124.md`): below it a task a row head scans its own context, and
/// the tasks in flight share the context's keys and values in the cache; past it (12 MiB of keys, 24 MiB with the
/// values, against that host's 32 MiB of last-level cache a core group) those scans leave the cache and a chunk's
/// time grows faster than its context (three times the parts' at 32K positions of 1 KiB), so a seat's rows share one
/// pass over the context, a part at a time. A function of the row's own context, never of the batch; both roads
/// answer the same bits.
///
/// **One figure a target architecture** (the GB10's Cortex-X925 and A725 cores, 3 x 8 MiB of last-level cache,
/// 2026-11-25, the same report's aarch64 section: the parts road lost every cell past 12 MiB by 1.3 to 2.4 %, up to
/// 33 MiB of keys a layer, with no crossing): on aarch64 no context in memory is read in parts (a seat past the
/// stream window still is, the tier's road).
///
/// `None` is "never": the architecture's answer is read as an `Option`, so no comparison is written against a
/// threshold no row can reach ([`reads_in_parts`]).
#[cfg(not(target_arch = "aarch64"))]
pub(crate) const IN_MEMORY_PARTS_KEY_BYTES: Option<usize> = Some(12 << 20);

/// [`IN_MEMORY_PARTS_KEY_BYTES`] on aarch64: never.
#[cfg(target_arch = "aarch64")]
pub(crate) const IN_MEMORY_PARTS_KEY_BYTES: Option<usize> = None;

/// **[`IN_MEMORY_PARTS_KEY_BYTES`] as the bytes a step compares a seat's rows to** (a step's `parts_from`, which a
/// test sets to take either road): the figure, or one no row reaches where the answer is never.
pub(crate) const IN_PLACE_PARTS_KEY_BYTES: usize = match IN_MEMORY_PARTS_KEY_BYTES {
    Some(bytes) => bytes,
    None => usize::MAX,
};

/// Whether this target reads any context in memory in parts ([`IN_MEMORY_PARTS_KEY_BYTES`]).
#[cfg(test)]
pub(crate) const IN_MEMORY_PARTS: bool = IN_MEMORY_PARTS_KEY_BYTES.is_some();

/// **The fewest rows of a seat a pass in memory reads in parts**: the gain is the rows that share one pass over the
/// context (the same report's group table: a 33K prompt 170.9 s a task a row head, 132.6 s by groups of eight rows,
/// 166.7 s by groups of four), so a shorter run of a seat's rows, a decode row among them, keeps the task a row head.
pub(crate) const IN_PLACE_PARTS_MIN_ROWS: usize = 8;

/// The positions of one part of a context read in parts in memory: a grain of blocks.
pub(crate) const IN_PLACE_PART_POSITIONS: usize =
    crate::kv_arena::CPU_RUN_GRAIN * crate::placement::CPU_CACHE_BLOCK_POSITIONS;

/// **What a model's parts scratch is sized by** (a hybrid's, [`HybridWidths::parts`]; a dense decoder's,
/// `DenseProgram::parts_widths`): its query heads, a head's width and the bytes of a position's key row (zero for a
/// model with no attention).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartsWidths {
    pub query_heads: usize,
    pub head_dim: usize,
    pub row_bytes: usize,
}

/// **Whether a load of `positions` positions reads a context in parts**: its plan names the key/value disk tier (a seat
/// past the stream window is attended in parts), or a row at the window's end reaches
/// [`IN_MEMORY_PARTS_KEY_BYTES`] where the architecture states one.
pub(crate) const fn reads_in_parts(widths: PartsWidths, positions: usize, tiered: bool) -> bool {
    if widths.row_bytes == 0 {
        return false;
    }
    tiered
        || match IN_MEMORY_PARTS_KEY_BYTES {
            Some(from) => positions.saturating_mul(widths.row_bytes) >= from,
            None => false,
        }
}

/// **The values a load's parts scratch holds for a window of `positions`** ([`HybridProgram::parts`], a dense
/// decoder's): a group of [`crate::kv_tier::CPU_PART_ROWS`] rows, every query head's scores over the window and its
/// sums.
pub(crate) fn parts_elements(widths: PartsWidths, positions: usize) -> Option<usize> {
    (crate::kv_tier::CPU_PART_ROWS as usize)
        .checked_mul(widths.query_heads)?
        .checked_mul(positions.checked_add(widths.head_dim)?)
}

/// **The bytes of a load's parts scratch**, before page rounding: zero where the load reads no context in parts
/// ([`reads_in_parts`]). The plan's working-set word and the seal price it by this one figure.
pub(crate) fn parts_bytes(widths: PartsWidths, positions: usize, tiered: bool) -> Option<u64> {
    if !reads_in_parts(widths, positions, tiered) {
        return Some(0);
    }
    u64::try_from(parts_elements(widths, positions)?.checked_mul(4)?).ok()
}

impl HybridProgram {
    /// **Makes the load's parts scratch** for a window of `positions` (the seal, once): allocated and touched whole, so
    /// no pass grows it. Nothing where the load reads no context in parts.
    ///
    /// # Errors
    /// A scratch the allocator refuses or a figure past a word.
    pub(crate) fn hold_parts(&self, positions: usize, tiered: bool) -> io::Result<()> {
        if !reads_in_parts(self.widths.parts(), positions, tiered) {
            return Ok(());
        }
        let elements = parts_elements(self.widths.parts(), positions)
            .ok_or_else(|| invalid("the parts scratch is past a word"))?;
        let held = zeroed::<f32>(elements)?;
        *self
            .parts
            .lock()
            .map_err(|_| invalid("the parts scratch is poisoned"))? = held;
        Ok(())
    }

    /// **The program of a `qwen35-hybrid` manifest**: the neutral mixed plan admitted at the CPU's
    /// strides, every plane held to the role it plays in the declared shape, the layer kinds to the
    /// shape's interval, and the vector arena to the length the shape implies.
    pub(crate) fn new(
        metadata: &ResidentMetadata,
        constants: &[u8],
        arena: usize,
    ) -> io::Result<Self> {
        let plan: MixedPlan = mixed_plan(metadata, constants, cpu_block_bytes)?;
        let shape = plan.shape;
        let recurrence = shape
            .recurrence
            .ok_or_else(|| invalid("a hybrid model declares its recurrence"))?;
        if plan.bidirectional || !plan.head_norms || plan.rope_table.is_some() {
            return Err(invalid(
                "a qwen35 hybrid is causal, normalises its query and key heads and turns them by \
                 the plain base",
            ));
        }
        let widths = HybridWidths {
            hidden: shape.hidden,
            feed_forward: shape.feed_forward,
            query_heads: shape.query_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            rotary_dim: shape.rotary_dim,
            key_heads: recurrence.key_heads,
            value_heads: recurrence.value_heads,
            state: recurrence.state,
            conv_kernel: recurrence.conv_kernel,
            vocabulary: plan.vocabulary,
        };
        admit_widths(
            &widths,
            shape.kv_elements,
            recurrence.full_attention_interval,
        )?;
        if widths.vocabulary != shape.vocabulary {
            return Err(invalid(
                "the head's rows and the declared vocabulary disagree",
            ));
        }
        let interval = recurrence.full_attention_interval;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(plan.layers.len())
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
        for (ordinal, layer) in plan.layers.iter().enumerate() {
            let full = layer.query.is_some();
            if full != (ordinal + 1).is_multiple_of(interval) {
                return Err(invalid(format!(
                    "layer {ordinal} is {} and the interval of {interval} says otherwise",
                    if full { "full attention" } else { "recurrent" }
                )));
            }
            let w = &widths;
            let mixer = if full {
                Mixer::Attention {
                    query: HybridPlane::of(layer.query, w.query_rows(), w.hidden, arena, "query")?,
                    key: HybridPlane::of(layer.key, w.kv(), w.hidden, arena, "key")?,
                    value: HybridPlane::of(layer.value, w.kv(), w.hidden, arena, "value")?,
                    output: HybridPlane::of(
                        layer.output,
                        w.hidden,
                        w.attended(),
                        arena,
                        "attention output",
                    )?,
                    query_norm: index(layer.q_norm)?,
                    key_norm: index(layer.k_norm)?,
                }
            } else {
                Mixer::Recurrence {
                    qkv: HybridPlane::of(layer.qkv, w.channels(), w.hidden, arena, "qkv")?,
                    gate: HybridPlane::of(
                        layer.gate,
                        w.inner(),
                        w.hidden,
                        arena,
                        "recurrence gate",
                    )?,
                    alpha: HybridPlane::of(layer.alpha, w.value_heads, w.hidden, arena, "alpha")?,
                    beta: HybridPlane::of(layer.beta, w.value_heads, w.hidden, arena, "beta")?,
                    output: HybridPlane::of(
                        layer.ssm_out,
                        w.hidden,
                        w.inner(),
                        arena,
                        "recurrence output",
                    )?,
                    ssm_norm: index(layer.ssm_norm)?,
                    conv: index(layer.conv)?,
                    ssm_a: index(layer.ssm_a)?,
                    dt_bias: index(layer.dt_bias)?,
                }
            };
            layers.push(HybridLayer {
                mixer,
                ffn_gate: HybridPlane::of(
                    Some(layer.ffn_gate),
                    w.feed_forward,
                    w.hidden,
                    arena,
                    "ffn gate",
                )?,
                ffn_up: HybridPlane::of(
                    Some(layer.ffn_up),
                    w.feed_forward,
                    w.hidden,
                    arena,
                    "ffn up",
                )?,
                ffn_down: HybridPlane::of(
                    Some(layer.ffn_down),
                    w.hidden,
                    w.feed_forward,
                    arena,
                    "ffn down",
                )?,
                attn_norm: index(layer.attn_norm)?,
                post_norm: index(layer.post_norm)?,
            });
        }
        let attention_layers = layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attention { .. }))
            .count();
        if layers.len() != shape.layers || attention_layers != shape.layers / interval {
            return Err(invalid("the layers and the declared shape disagree"));
        }
        if plan.vector_values.len() != widths.vector_elements(layers.len(), attention_layers) {
            return Err(invalid(format!(
                "the manifest's vectors hold {} values and this shape's hold {}",
                plan.vector_values.len(),
                widths.vector_elements(layers.len(), attention_layers)
            )));
        }
        let head = HybridPlane::of(
            Some(plan.head),
            widths.vocabulary,
            widths.hidden,
            arena,
            "head",
        )?;
        // the embedding is gathered a row at a time through the same block reader
        let embedding_source = metadata
            .sources
            .get(metadata.embedding_source_index as usize)
            .ok_or_else(|| invalid("the embedding source is not in the manifest"))?;
        let embedding_plane = tenta_schedule::dense::plane_of(embedding_source, cpu_block_bytes)?;
        if plan.embedding_kind != embedding_plane.kind
            || plan.embedding_offset != embedding_plane.offset
        {
            return Err(invalid("the embedding and its record disagree"));
        }
        let embedding = HybridPlane::of(
            Some(embedding_plane),
            widths.vocabulary,
            widths.hidden,
            arena,
            "embedding",
        )?;
        // **the vector arena held at its length**: the plan grows it value by value, so its allocation can be up to twice
        // what it holds (0.8B: 3,433,088 B allocated for 2,002,816 B held); the program keeps an exact copy, the same values
        let mut vectors = Vec::new();
        vectors
            .try_reserve_exact(plan.vector_values.len())
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
        vectors.extend_from_slice(&plan.vector_values);
        drop(plan.vector_values);
        Ok(Self {
            parts: std::sync::Mutex::new(Vec::new()),
            suppressed: Vec::new(),
            widths,
            layers,
            embedding,
            head,
            output_norm: index(plan.output_norm)?,
            vectors,
            epsilon: shape.epsilon,
            rope_base: shape.rope_base,
            full_attention_interval: interval,
            image_token: (tenta_schedule::image_rows::QWEN35_IMAGE_PAD_TOKEN as usize)
                .lt(&widths.vocabulary)
                .then_some(tenta_schedule::image_rows::QWEN35_IMAGE_PAD_TOKEN),
            // the exact products until the load's plan says otherwise (`encoder_load::seal`)
            prompt_compute: crate::encoder_int::Compute::Exact,
            decode_compute: crate::encoder_int::Compute::Exact,
        })
    }

    /// Layers whose mixer is full attention.
    pub(crate) fn attention_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Attention { .. }))
            .count()
    }

    /// **The host bytes the program copied out of the constants span**: the vector arena and the
    /// layer table, as allocated.
    pub(crate) fn copied_bytes(&self) -> u64 {
        (self.vectors.capacity() * std::mem::size_of::<f32>()
            + self.layers.capacity() * std::mem::size_of::<HybridLayer>()) as u64
    }

    /// **A seat of `positions` positions with a key/value pool of its own** (one record), every
    /// buffer zeroed and allocated now, fallibly: a seat alone, as an engine test or a probe makes it.
    pub(crate) fn seat(&self, positions: usize) -> io::Result<HybridSeat> {
        if positions == 0 {
            return Err(invalid("a seat holds at least one position"));
        }
        self.seat_in(&self.kv_pool(positions, 1)?)
    }

    /// **The key/value pool of `ids` seats of `positions` positions** over this program's attention
    /// layers (ADR-0069 B3), nothing backed.
    pub(crate) fn kv_pool(
        &self,
        positions: usize,
        ids: usize,
    ) -> io::Result<std::sync::Arc<CpuKvArenas>> {
        positions
            .checked_mul(self.widths.kv())
            .ok_or_else(|| invalid("a seat's cache overflows"))?;
        CpuKvArenas::new(self.attention_layers(), self.widths.kv(), positions, ids)
    }

    /// **A seat whose key/value caches are a record of `pool`** (its whole window of blocks), every
    /// other buffer zeroed and allocated now, fallibly.
    pub(crate) fn seat_in(&self, pool: &std::sync::Arc<CpuKvArenas>) -> io::Result<HybridSeat> {
        if pool.layers() != self.attention_layers() || pool.row() != self.widths.kv() {
            return Err(invalid("a key/value pool of another program"));
        }
        let kv = pool.record()?;
        self.seat_of(kv)
    }

    /// **A seat over the key/value record `kv`** of a pool of this program, mapped through any of its window's
    /// positions (a seat grows block by block before the step that reaches past them, `seat_lifecycle::grow_claimed`).
    pub(crate) fn seat_of(&self, kv: KvRecord) -> io::Result<HybridSeat> {
        let w = &self.widths;
        let positions = kv.pool().capacity();
        if kv.pool().layers() != self.attention_layers() {
            return Err(invalid(
                "a seat's record is a key/value pool of this program",
            ));
        }
        let recurrent = self.layers.len() - self.attention_layers();
        let mut states = table(recurrent)?;
        let mut windows = table(recurrent)?;
        for _ in 0..recurrent {
            states.push(zeroed::<f32>(w.state_elements())?);
            windows.push(zeroed::<f32>(w.window_elements())?);
        }
        let chunk = HYBRID_CHUNK_TOKENS.min(positions);
        let row: usize = pass_rows(w).iter().sum();
        let rows = zeroed::<f32>(chunk * row)?;
        let count = (chunk * w.widest_rows()).max(w.vocabulary);
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(count)
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
        cells.extend((0..count).map(|_| AtomicU32::new(0)));
        let scores = zeroed::<f32>(PARTICIPANTS * (positions + w.head_dim))?;
        Ok(HybridSeat {
            kv,
            states,
            windows,
            rows,
            cells,
            scores,
            capacity: positions,
            chunk,
            held: 0,
            rope: SeatRope::default(),
            images: ImageCursor::default(),
        })
    }
}

fn index(offset: u64) -> io::Result<usize> {
    usize::try_from(offset).map_err(|_| invalid("a vector offset"))
}

/// **The widths a CPU hybrid computes**: attention heads that tile, a rotary inside the head, a
/// recurrence whose key heads tile its value heads, a window of at least one row, and widths small
/// enough that no figure of a seat overflows.
pub(crate) fn admit_widths(
    widths: &HybridWidths,
    kv_elements: usize,
    interval: usize,
) -> io::Result<()> {
    let w = widths;
    let bounded = [
        w.hidden,
        w.feed_forward,
        w.head_dim,
        w.state,
        w.query_rows(),
        w.channels(),
    ]
    .iter()
    .all(|width| (1..=1 << 17).contains(width));
    if !bounded
        || w.query_heads == 0
        || w.kv_heads == 0
        || !w.query_heads.is_multiple_of(w.kv_heads)
        || kv_elements != w.kv()
        || w.rotary_dim == 0
        || !w.rotary_dim.is_multiple_of(2)
        || w.rotary_dim > w.head_dim
        || w.key_heads == 0
        || !w.value_heads.is_multiple_of(w.key_heads)
        || w.conv_kernel < 2
        || w.conv_kernel > 16
        || interval < 2
        || w.vocabulary == 0
        || w.vocabulary > 1 << 24
        || !w.hidden.is_multiple_of(BLOCK_ELEMENTS)
        || !w.feed_forward.is_multiple_of(BLOCK_ELEMENTS)
        || !w.attended().is_multiple_of(BLOCK_ELEMENTS)
        || !w.inner().is_multiple_of(BLOCK_ELEMENTS)
    {
        return Err(invalid(format!(
            "a hybrid of {w:?} with {kv_elements} cache elements and an interval of {interval} is \
             not one the CPU computes"
        )));
    }
    Ok(())
}

fn table<T>(count: usize) -> io::Result<Vec<Vec<T>>> {
    let mut list = Vec::new();
    list.try_reserve_exact(count)
        .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
    Ok(list)
}

fn zeroed<T: Default + Clone>(length: usize) -> io::Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(length)
        .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e.to_string()))?;
    buffer.resize(length, T::default());
    Ok(buffer)
}

/// **A hybrid seat**: the persistent state of every layer and the working buffers of one chunk.
/// A seat that cannot rewind (CLAUDE.md, "Models and IR"): a step starts at zero or where `held`
/// stands.
#[derive(Debug)]
pub(crate) struct HybridSeat {
    /// **The seat's record of its load's key/value pool** (ADR-0069 B3): every attention layer's
    /// half-precision keys and values, `capacity` positions in blocks of sixteen, position `p` in
    /// block `kv.blocks()[p / 16]`.
    pub kv: KvRecord,
    /// The `f32` state of each recurrent layer, `value_heads × state × state`.
    pub states: Vec<Vec<f32>>,
    /// The `f32` convolution window of each recurrent layer, `(conv_kernel − 1) × channels`.
    pub windows: Vec<Vec<f32>>,
    /// The per-token working rows of one chunk, role after role ([`pass_rows`]).
    pub rows: Vec<f32>,
    /// The cells the products write, token-major.
    pub cells: Vec<AtomicU32>,
    /// Each pool participant's attention scores over the served window and its head's result.
    pub scores: Vec<f32>,
    /// The positions the seat has room for.
    pub capacity: usize,
    /// The most tokens one chunk of a step carries.
    pub chunk: usize,
    /// The positions the seat holds.
    pub held: usize,
    /// **The seat's image runs and the rotary shift they add** (TF-P02-104 slice 4): where each
    /// image stands in the seat's sequence, which places every row's IMROPE ids. Plain (no run) for
    /// a seat that took no image; it travels with the seat through a park.
    pub rope: SeatRope,
    /// **What the seat has taken of its paired tower seat's rows** (ABI 38): the consumed count and
    /// whether its last prompt token was a pad. It travels with the seat through a park.
    pub images: ImageCursor,
}

impl HybridSeat {
    /// **Every byte of the seat zeroed and no position held** (a spare record handed to another seat, ADR-0069 step 4:
    /// `RecordDevice::zero_record`'s rule): its caches, states, windows, working rows, cells and scores, as an allocation
    /// that made it would leave them. Its key/value blocks are the ones its row holds now; a row with a block on the
    /// disk tier is refused by name ([`crate::kv_arena::KvRecord::zero`]), after every other part is zeroed.
    ///
    /// # Errors
    /// As [`crate::kv_arena::KvRecord::zero`].
    pub(crate) fn zero(&mut self) -> io::Result<()> {
        let blocks = self.kv.zero();
        for plane in self.states.iter_mut().chain(self.windows.iter_mut()) {
            plane.fill(0.0);
        }
        self.rows.fill(0.0);
        for cell in &self.cells {
            cell.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.scores.fill(0.0);
        self.forget_positions();
        blocks
    }

    /// **The seat starts over**: no position held, no image run, no image row taken. Its
    /// recurrent states and windows are cleared by the next step from position zero.
    pub(crate) fn forget_positions(&mut self) {
        self.held = 0;
        self.rope = SeatRope::default();
        self.images = ImageCursor::default();
    }

    /// **What the seat holds, allocation by allocation**, read off its buffers' capacities in the
    /// order [`seat_allocations`] lists them; the record's row of the block table by its entries (the
    /// row is the table's answer, a block an entry: its capacity is whatever that answer was built with).
    pub(crate) fn allocations(&self) -> Vec<(Holding, u64)> {
        let bytes = |capacity: usize, size: usize| (capacity * size) as u64;
        let mut list = Vec::new();
        for _ in 0..self.kv.pool().layers() {
            list.push((Holding::Cache, self.kv.arena_bytes()));
            list.push((Holding::Cache, self.kv.arena_bytes()));
        }
        for (state, window) in self.states.iter().zip(&self.windows) {
            list.push((Holding::Cache, bytes(state.capacity(), 4)));
            list.push((Holding::Cache, bytes(window.capacity(), 4)));
        }
        list.push((
            Holding::Cache,
            bytes(self.kv.blocks().len(), std::mem::size_of::<u32>()),
        ));
        let table = std::mem::size_of::<Vec<f32>>();
        for capacity in [self.states.capacity(), self.windows.capacity()] {
            list.push((Holding::Cache, bytes(capacity, table)));
        }
        list.push((Holding::Working, bytes(self.rows.capacity(), 4)));
        list.push((Holding::Working, bytes(self.cells.capacity(), 4)));
        list.push((Holding::Working, bytes(self.scores.capacity(), 4)));
        list
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **`zeroed` writes every byte it makes** (the invariant the CPU's placement report rests on: what the ledger backs
    /// is resident at once, so the report never falls below the live room through the backend's own holdings): 64 MiB
    /// made raises the process's resident memory by at least 48 MiB.
    ///
    /// **Mutation caught:** the helper answering a zeroed allocation the kernel has not faulted in.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_zeroed_buffer_is_written_when_it_is_made() {
        const BYTES: u64 = 64 << 20;
        assert!(crate::placement::written_at_once(BYTES, || {
            zeroed::<f32>((BYTES / 4) as usize).expect("a buffer")
        }));
    }

    /// Qwen3.5-0.8B's widths (ADR-0016 amendment of 2026-10-06).
    pub(crate) const SMALL: HybridWidths = HybridWidths {
        hidden: 1024,
        feed_forward: 3584,
        query_heads: 8,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        key_heads: 16,
        value_heads: 16,
        state: 128,
        conv_kernel: 4,
        vocabulary: 248_320,
    };

    /// **A seat's buffers are the list its shape names, buffer for buffer**, at a window shorter
    /// and longer than a chunk, and the figures are the ones written out by hand for the 0.8B model.
    ///
    /// **Mutation caught:** a buffer the seat allocates and the list forgets (or the reverse), a
    /// width of a role counted twice or not at all, a chunk that is not cut to the window.
    #[test]
    fn a_seats_buffers_are_the_list_its_shape_names() {
        // 24 layers, 6 of them attention (every fourth)
        let program = HybridProgram {
            parts: std::sync::Mutex::new(Vec::new()),
            suppressed: Vec::new(),
            widths: SMALL,
            layers: Vec::new(),
            embedding: HybridPlane {
                quant: Quant::Q6K,
                layout: Layout::Interleaved,
                offset: 0,
                rows: 0,
                stored_rows: 0,
                columns: 0,
            },
            head: HybridPlane {
                quant: Quant::Q6K,
                layout: Layout::Interleaved,
                offset: 0,
                rows: 0,
                stored_rows: 0,
                columns: 0,
            },
            output_norm: 0,
            vectors: Vec::new(),
            epsilon: 1e-6,
            rope_base: 1e7,
            full_attention_interval: 4,
            image_token: None,
            prompt_compute: crate::encoder_int::Compute::Exact,
            decode_compute: crate::encoder_int::Compute::Exact,
        };
        assert!(program.seat(0).is_err());
        for positions in [100_usize, 4096] {
            // a seat of a program with no layers holds its working buffers only
            let empty = program.seat(positions).expect("a seat");
            assert_eq!(
                Some(empty.allocations()),
                seat_allocations(&SMALL, 0, 0, positions)
            );
            let chunk = 256.min(positions);
            let list = seat_allocations(&SMALL, 24, 6, positions).expect("a list");
            let (cache, working) = charged(&list, 1).expect("charged");
            // the record's blocks of the key and value arenas (the window's positions, the last block short), the
            // record's row of the block table (a block of sixteen positions an entry) and the states' and windows' tables
            let by_hand_cache = 6 * 2 * positions * 512 * 2
                + 18 * (16 * 128 * 128 * 4 + 3 * (2 * 16 + 16) * 128 * 4)
                + positions.div_ceil(16) * 4
                + 2 * 18 * 24;
            let row =
                3 * 1024 + 2 * 2048 + 2 * 512 + 2048 + 2 * 6144 + 3 * 2048 + 2 * 16 + 3 * 3584 + 64;
            let by_hand_working =
                chunk * row * 4 + (chunk * 6144).max(248_320) * 4 + 32 * (positions + 256) * 4;
            assert_eq!(
                (cache, working),
                (by_hand_cache as u64, by_hand_working as u64)
            );
        }
    }

    /// **The 0.8B and 4B models fit a 16 GiB machine's measured resident budget with a whole window; the 27B does
    /// not fit it by its weights alone** (ADR-0016 amendments of 2026-11-01 and 2026-11-17: every model is held to
    /// `MemAvailable − max(min_free, MemTotal / 16, 2 GiB)`, here 12 GiB available less the 2 GiB floor).
    #[test]
    fn the_small_hybrids_fit_a_small_machine_and_the_27b_does_not() {
        let four_b = HybridWidths {
            hidden: 2560,
            feed_forward: 9216,
            query_heads: 16,
            kv_heads: 4,
            value_heads: 32,
            ..SMALL
        };
        let page = 4096;
        let seat = |widths: &HybridWidths, layers, positions| {
            let (cache, working) = charged(
                &seat_allocations(widths, layers, layers / 4, positions).expect("a list"),
                page,
            )
            .expect("charged");
            cache + working + worker_peak(widths).expect("a peak")
        };
        let budget = crate::memory_budget::ResidentBudget::measure(
            Some(16 << 30),
            Some(12 << 30),
            Some(45 << 20),
        )
        .expect("measured")
        .budget;
        assert_eq!(budget, 10 << 30);
        assert!(532_517_120 + seat(&SMALL, 24, 8192) < budget);
        assert!(2_740_937_888 + seat(&four_b, 32, 8192) < budget);
        assert!(
            16_810_714_336 > budget,
            "the 27B's weights alone exceed the small machine's budget"
        );
    }
}
