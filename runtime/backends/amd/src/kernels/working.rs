// =============================================================================
// File: working.rs
// Description: The buffers one pass writes into and reads back, and the widths they are cut from. Both plan builders own one of these; what a stage writes has one name whichever family is running.
// Example: let working = Working::allocate(&context, Widths::of(&shape, CHUNK))?;
// =============================================================================

//! **Thirteen allocations were written twice, with the same arithmetic and different names.**
//!
//! The dense engine cut `query`, `attention`, `gate` and `up`; the mixed one cut `queries`,
//! `attended`, `feed_a` and `feed_b`. Same role, same formula, and no reader could see it. Two of
//! the thirteen had already come apart in form: the half-precision scratch is `chunk * widest * 2`
//! in one and `chunk * hidden * 2` in the other, which agree only because a dense model has no
//! wider row than its own width — and the key staging is cut from `KV_ELEMENTS` in one and from
//! `caller_cache_row` in the other, which agree because that function *refuses* any model whose
//! cache row is not the one the append kernel was generated for.
//!
//! What is **not** here is what only one family has: the recurrent state and its convolution
//! window, the quantized activation planes, the attention scratch each engine packs its own way,
//! and the logits, which one engine cuts from a bound and the other from the vocabulary it read.
//! A buffer joins this set when the two roles are the same role, not when the two names are close.
//!
//! **`token_ids` is not here, and the reason is worth writing down.** Both engines cut one dword a
//! token and the host writes it every pass, but the dense engine puts it in device memory and the
//! mixed one in host memory. A kilobyte either way is nothing beside the weights the same pass
//! reads, so neither is wrong — but nothing in this tree says which was chosen or why, and folding
//! them would silently move one of them across the aperture. It stays two allocations until
//! somebody decides which residency it should have.

use std::io;

use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_core_types::ModelShape;

use super::selection::{SELECTION_PAGE_BYTES, SELECTION_PAGES, SelectionBuffer};

/// Tokens one pass covers, which is what the matrix products tile to.
///
/// The matrix kernels cover sixty-four tokens per workgroup and reach their full rate from two
/// hundred and fifty-six, so a pass is sized in whole multiples of that.
///
/// One constant since `TF-P02-055` step five. It was `CHUNK_TOKENS` in the dense engine and `CHUNK`
/// in the mixed one, both `256`, each sizing its own copy of the same buffers.
pub const CHUNK_TOKENS: usize = 256;

/// The widest prompt pass a plan may name: the reference design's 8192-token chunks.
pub const PASS_LIMIT: usize = 8_192;

/// Whether `rows` is a prompt pass this backend cuts: a power of two from [`CHUNK_TOKENS`] to
/// [`PASS_LIMIT`].
#[must_use]
pub const fn is_pass(rows: usize) -> bool {
    rows.is_power_of_two() && rows >= CHUNK_TOKENS && rows <= PASS_LIMIT
}

/// **The longest prompt pass this backend cuts for any model** (ABI 19's
/// `prefill_chunk_positions`, its longest pass): the FP8 prompt mode's 2,048 rows; a model's own
/// pass is its plan's (ABI 22) and at most this.
#[must_use]
pub const fn longest_pass() -> usize {
    crate::kernels::precision::FP8_PROMPT_PASS
}

/// **Computes a prompt pass's padding too**, as every pass did before 2026-12-25: what a device test compares against.
#[cfg(test)]
pub(crate) static KEEPS_PADDING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether a device test asked for the padding ([`KEEPS_PADDING`]); never outside a test.
pub(crate) fn keeps_padding() -> bool {
    #[cfg(test)]
    return KEEPS_PADDING.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// **The widths one pass is cut for.**
///
/// Every field is a fact about the model, and [`Widths::of`] is the one derivation of them from a
/// declared shape.
#[derive(Clone, Copy, Debug)]
pub struct Widths {
    /// Tokens the buffers hold.
    pub chunk: usize,
    /// The model width.
    pub hidden: usize,
    /// **The widest row any stage hands on in half precision.**
    ///
    /// The half-precision scratch is one buffer serving several stages, so it is cut for the widest
    /// of them: the model width, the query rows, or — where a model has one — the recurrence's own
    /// value width.
    pub widest: usize,
    /// The feed-forward width behind every block.
    pub feed_forward: usize,
    /// Elements one token's query rows occupy: query heads times the head width.
    pub query: usize,
    /// Elements one cache position occupies: grouped key heads times the head width.
    pub cache_row: usize,
}

impl Widths {
    /// The widths a declared shape implies, for a pass of `chunk` tokens.
    #[must_use]
    pub fn of(shape: &ModelShape, chunk: usize) -> Self {
        let query = shape.query_heads * shape.head_dim;
        Self {
            chunk,
            hidden: shape.hidden,
            widest: shape.hidden.max(query).max(
                shape
                    .recurrence
                    .map_or(0, |recurrence| recurrence.value_heads * recurrence.state),
            ),
            feed_forward: shape.feed_forward,
            query,
            cache_row: shape.kv_elements,
        }
    }
}

/// **The buffers one pass writes into and reads back.**
///
/// Everything here is device memory except the two the host reads or writes by hand: the token
/// identifiers a pass is given, and the word a selection lands in.
#[derive(Debug)]
pub struct Working {
    /// The residual stream itself. A block's contribution is added onto it in place, so there is no
    /// copy and no second buffer.
    pub hidden: MemoryBuffer,
    /// The normalized row a block's products read.
    pub normed: MemoryBuffer,
    /// The half-precision operand the matrix products read, cut for [`Widths::widest`].
    pub half_hidden: MemoryBuffer,
    /// The same, at the feed-forward width.
    pub half_feed: MemoryBuffer,
    /// Where a block's output projection lands before it is folded into the residual.
    pub projected: MemoryBuffer,
    /// The rotated query rows the attention reads.
    pub query: MemoryBuffer,
    /// Where the attention leaves what it folded.
    pub attended: MemoryBuffer,
    /// **Where the projections write a pass's keys and values before one pass narrows them into
    /// the cache.** A pass is at most `chunk` tokens, so these do not grow with the context.
    pub key_stage: MemoryBuffer,
    pub value_stage: MemoryBuffer,
    /// The two feed-forward products the gated activation reads.
    pub feed_a: MemoryBuffer,
    pub feed_b: MemoryBuffer,
    /// The word a selection lands in, host-read through its own gate.
    pub selection: SelectionBuffer,
}

impl Working {
    /// **The bytes of every device buffer [`Self::allocate`] cuts, in the order it cuts them**:
    /// the residual, the normed row, the two half-precision operands, the projection, the query
    /// and attended rows, the key and value stages and the two feed-forward products. The word a
    /// selection lands in is host memory and is not here.
    ///
    /// One list the allocation reads and a working-set prediction sums (ADR-0039), so the figure a
    /// host is told before any load is the figure the engine then allocates.
    #[must_use]
    pub const fn device_bytes(widths: Widths) -> [u64; 11] {
        let values = (widths.chunk * widths.hidden * 4) as u64;
        let feed = (widths.chunk * widths.feed_forward * 4) as u64;
        let query = (widths.chunk * widths.query * 4) as u64;
        let stage = (widths.chunk * widths.cache_row * 4) as u64;
        [
            values,
            values,
            (widths.chunk * widths.widest * 2) as u64,
            feed / 2,
            values,
            query,
            query,
            stage,
            stage,
            feed,
            feed,
        ]
    }

    /// Cuts every buffer of one pass from the widths, in one place.
    pub fn allocate(context: &NativeContext, widths: Widths) -> io::Result<Self> {
        // **Cut and cleared.** The mixed engine's allocator zeroed every buffer it opened and the
        // dense engine's did not, and nothing in either recorded whether anything depended on it.
        // Clearing is the direction that cannot break a caller: a stage that reads before it writes
        // reads a zero rather than whatever the driver handed back, which is a wrong answer that
        // repeats instead of one that moves. It is paid once, at open.
        let device = |bytes: u64| -> io::Result<MemoryBuffer> {
            let mut buffer = MemoryBuffer::allocate(context, bytes, MemoryKind::DeviceData)?;
            buffer.zero()?;
            Ok(buffer)
        };
        let [
            hidden,
            normed,
            half_hidden,
            half_feed,
            projected,
            query,
            attended,
            key_stage,
            value_stage,
            feed_a,
            feed_b,
        ] = Self::device_bytes(widths);
        Ok(Self {
            hidden: device(hidden)?,
            normed: device(normed)?,
            half_hidden: device(half_hidden)?,
            half_feed: device(half_feed)?,
            projected: device(projected)?,
            query: device(query)?,
            attended: device(attended)?,
            key_stage: device(key_stage)?,
            value_stage: device(value_stage)?,
            feed_a: device(feed_a)?,
            feed_b: device(feed_b)?,
            selection: SelectionBuffer::new({
                let mut word = MemoryBuffer::allocate(
                    context,
                    (SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64,
                    MemoryKind::HostData,
                )?;
                word.zero()?;
                word
            })?,
        })
    }
}
