// =============================================================================
// File: post_norm.rs
// Description: The post-norm cross-encoder on one AMD card (profile kind 15, ADR-0043 amendment of 2026-12-01, the AMD levers of 2026-12-02): the RoBERTa-style encoder of the Polish reranker over its F32 weights as stored, every product and activation f32, the sequences of one encode word packed into passes of up to 16,384 rows (attention per sequence), answering each sequence's first or last hidden row.
// Example: let mut cut = PostNormCut::new(&context, &metadata, window)?; cut.place(offset, bytes)?; let engine = cut.finish(&constants)?;
// =============================================================================

//! **The model** (the CPU oracle's, `tenta-backend-cpu`'s `post_norm_engine`): `x = LayerNorm(token[id] +
//! position[t])`; then each layer, post-norm, `x = LayerNorm(x + O·attention(Qx+q, Kx+k, Vx+v) + o)` and
//! `x = LayerNorm(x + D·GELU(Ux+u) + d)`; bidirectional attention of `heads` heads scaled by `1/√(head width)`.
//!
//! **A pass of many sequences** (the AMD levers of 2026-12-02): the inputs of one encode word are cut
//! into passes of at most [`post_norm_pass_rows`] rows, in their order, each sequence whole in one pass; every
//! value `f32`, every row token-major (`[rows, hidden]`), every program one of the encoder's list
//! ([`PostNormKernel`]) on its own code buffer ([`WhisperRunner`]):
//!
//! - the embedding gather of the ids and of each sequence's positions `0..n`, their Add, the LayerNorm
//!   into the stream `x`;
//! - per layer: the query, key and value products of `x` side by side in one row of `3 · hidden`
//!   (three [`LinearArguments`] that run beside one another, the weights `[out, in]` as stored, the
//!   bias in the epilogue); the attention of each sequence over its own rows
//!   ([`AttentionArguments`], one table of blocks of 32 queries);
//!   the output product with the residual `x` in its epilogue; the LayerNorm into `x`; the up product
//!   with the GELU in its epilogue (the graph chain's `((erf(u · (1/√2)) + 1) · u) · 0.5`, Erf-13,
//!   the same bits as the chain program); the down product with the residual; the LayerNorm into `x`;
//! - the rows asked for read from `x`.
//!
//! **Numerics.** Weights as released (F32). A product's output is `Σ_k` ascending from `+0`, one
//! `fma` a column, then the bias, then the residual or the GELU, each rounded once, whatever its
//! tile (the narrow tile up to 256 rows, the scalar-weight tile past them, held to the same bits).
//! The attention is the encoder's flash attention: a score one `fma` a dimension ascending, key
//! tiles of 32 from the sequence's first row, `v_exp_f32` weights with an online rescale, held
//! within `2e-5` of an `f64` definition. The LayerNorm a lane a row, the graph LayerNorm's bits (its
//! ascending serial sums), denormals kept. No bit identity with the CPU oracle is claimed; it is a
//! tolerance. **A sequence's rows are a function of its own rows and length alone**: a product's
//! tile changes only which workgroup computes an output, a LayerNorm and the GELU are row- and
//! element-wise, and the attention reads one sequence's rows; so a sequence is the same bits alone
//! or packed beside any other in one pass.

use std::io;

use super::fences::{Extents, Reach};
use super::whisper_runner::WhisperRunner;
use crate::emitter::graph_program::{
    EmbeddingArguments, GatherArguments, GatherGeometry, GraphArgumentError,
};
use crate::emitter::post_norm_program::{
    AttentionArguments, LayerNormArguments, LinearArguments, POST_NORM_ATTENTION_BLOCK_BYTES,
    POST_NORM_ATTENTION_HEAD_WIDTH, POST_NORM_ATTENTION_TILE, PostNormArgumentError,
    PostNormKernel, attention_blocks,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_execution_artifact::{PostNormMetadata, ResidentMetadata, post_norm_pass_rows};

/// The geometry buffer: the embedding's Add's block.
const GEOMETRY_BYTES: u64 = 256;

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

fn argument(error: GraphArgumentError) -> io::Error {
    invalid(format!("a post-norm dispatch: {error:?}"))
}

fn own_argument(error: PostNormArgumentError) -> io::Error {
    invalid(format!("a post-norm dispatch: {}", error.0))
}

/// **A post-norm encoder's geometry**, the block's words as host sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AmdPostNormShape {
    pub hidden: usize,
    pub heads: usize,
    pub feed_forward: usize,
    pub layers: usize,
    pub positions: usize,
    pub vocabulary: usize,
    pub epsilon: f32,
}

impl AmdPostNormShape {
    /// The block's geometry, admitted.
    ///
    /// # Errors
    /// A block the profile refuses.
    pub(crate) fn of(block: &PostNormMetadata) -> io::Result<Self> {
        block
            .admit()
            .map_err(|error| invalid(format!("the post-norm block: {error}")))?;
        let size = |value: u32| usize::try_from(value).map_err(|_| invalid("a post-norm size"));
        Ok(Self {
            hidden: size(block.hidden)?,
            heads: size(block.heads)?,
            feed_forward: size(block.feed_forward)?,
            layers: size(block.layers)?,
            positions: size(block.positions)?,
            vocabulary: size(block.vocabulary)?,
            epsilon: f32::from_bits(block.epsilon_bits),
        })
    }

    const fn head_width(&self) -> usize {
        self.hidden / self.heads
    }
}

/// The values of the work buffer a pass of `rows` takes: the query, key and value rows of `3 · hidden`
/// (a tile of rows more, which the attention's last tile reads past the last sequence) and the
/// attention's result, or the up product's rows, whichever is longer (the up product writes over the
/// first two once they are read).
const fn work_values(shape: &AmdPostNormShape, rows: u64) -> u64 {
    let (h, f) = (shape.hidden as u64, shape.feed_forward as u64);
    let attention = (rows + POST_NORM_ATTENTION_TILE) * 3 * h + rows * h;
    let up = rows * f;
    if attention > up { attention } else { up }
}

/// **The buffers an engine cut for a window of `window` tokens asks for**, in bytes before the page
/// rounding, every one on the card: `ids, x, y, work, blocks, geometry`, each for a pass of
/// [`post_norm_pass_rows`]. The one list [`PostNormCut::finish`] allocates and the pricing word sums
/// ([`post_norm_working_set`]).
pub(crate) fn scratch_bytes(shape: &AmdPostNormShape, window: usize) -> [u64; 6] {
    let rows = post_norm_pass_rows(window) as u64;
    let h = shape.hidden as u64;
    [
        // the token ids, then the position ids, `int64` each
        2 * rows * 8,
        rows * h * 4,
        rows * h * 4,
        work_values(shape, rows) * 4,
        // a block a sequence at most (a sequence of one token is one block)
        rows * POST_NORM_ATTENTION_BLOCK_BYTES,
        GEOMETRY_BYTES,
    ]
}

/// The bytes a buffer of `bytes` takes once allocated: its page rounding.
const fn allocated(bytes: u64) -> u64 {
    let bytes = if bytes < 4 { 4 } else { bytes };
    bytes.next_multiple_of(4096)
}

/// The end of span `span`'s last source.
fn span_end(metadata: &ResidentMetadata, span: u32) -> Option<u64> {
    metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == span)
        .map(|source| source.destination_offset + source.destination_length)
        .max()
}

fn shape_of(metadata: &ResidentMetadata) -> io::Result<AmdPostNormShape> {
    AmdPostNormShape::of(
        metadata
            .post_norm
            .as_ref()
            .ok_or_else(|| invalid("a post-norm image carries the post-norm block"))?,
    )
}

/// **The weights a post-norm encoder puts on the card** (ABI 57 `device_weight_bytes`): the weights
/// span and the constants span, each a buffer rounded to the page, as [`AmdPostNormEngine::placement`]
/// counts them once loaded.
///
/// # Errors
/// A metadata with no post-norm block or no planes.
pub(crate) fn post_norm_weight_bytes(metadata: &ResidentMetadata) -> io::Result<u64> {
    shape_of(metadata)?;
    let arena = span_end(metadata, 0).ok_or_else(|| invalid("a post-norm image with no planes"))?;
    Ok(allocated(arena) + allocated(span_end(metadata, 1).unwrap_or(0)))
}

/// **What a post-norm engine holds beside its weights** (ABI 51's parts, priced from the resident
/// metadata, ABI 58): the runner's code and queue on the card (`code`), one sequence's buffers at the
/// pass's buffers at the window's pass rows on the card (`pass_scratch`), and the runner's arguments
/// in host memory (`host_held_bytes`).
///
/// # Errors
/// A metadata with no post-norm block, or a window past its position table or of no token.
pub(crate) fn post_norm_working_set(
    metadata: &ResidentMetadata,
    window: u64,
    cwsr_size: u32,
) -> io::Result<tenta_device::plugin::repr::WorkingSetRepr> {
    let shape = shape_of(metadata)?;
    let window = admit_window(&shape, window)?;
    let mut runner = WhisperRunner::<PostNormKernel>::card_bytes().to_vec();
    runner.extend(crate::queue::device_buffer_bytes(cwsr_size));
    let scratch: Vec<u64> = scratch_bytes(&shape, window)
        .iter()
        .map(|bytes| allocated(*bytes))
        .collect();
    super::whisper::runner_working_set(&runner, &scratch, 0)
        .map_err(|past| invalid(past.to_string()))
}

/// A window of 1 to the position table's rows, as a host size.
fn admit_window(shape: &AmdPostNormShape, window: u64) -> io::Result<usize> {
    usize::try_from(window)
        .ok()
        .filter(|window| (1..=shape.positions).contains(window))
        .ok_or_else(|| {
            invalid(format!(
                "a post-norm window of {window} positions; 1 to {} are taken",
                shape.positions
            ))
        })
}

/// **The weights span between its cut and the seal**: one arena on the card, written straight into as
/// the load's chunks arrive.
pub(crate) struct PostNormCut {
    context: NativeContext,
    metadata: ResidentMetadata,
    shape: AmdPostNormShape,
    window: usize,
    arena: MemoryBuffer,
}

impl PostNormCut {
    /// Cuts the arena for `metadata`'s weights span on `context`'s card, for sequences of up to `window`
    /// tokens.
    ///
    /// # Errors
    /// A block the engine does not compute, a window past the position table, or the card's refusal.
    pub(crate) fn new(
        context: &NativeContext,
        metadata: &ResidentMetadata,
        window: u64,
    ) -> io::Result<Self> {
        let shape = shape_of(metadata)?;
        let window = admit_window(&shape, window)?;
        let end =
            span_end(metadata, 0).ok_or_else(|| invalid("a post-norm image with no planes"))?;
        let mut arena = MemoryBuffer::allocate(context, allocated(end), MemoryKind::DeviceData)?;
        // the model's weights on the card's ledger (ADR-0069 step 2a)
        arena.hold_as(crate::memory::ChargedAs::Weights);
        arena.zero()?;
        Ok(Self {
            context: context.clone(),
            metadata: metadata.clone(),
            shape,
            window,
            arena,
        })
    }

    /// The bytes the arena was cut for.
    pub(crate) fn arena_bytes(&self) -> u64 {
        self.arena.size() as u64
    }

    /// Places one verified-or-being-verified weights write at its arena offset.
    ///
    /// # Errors
    /// A write past the arena, or the card's refusal.
    pub(crate) fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let at = usize::try_from(offset).map_err(|_| invalid("a weights offset"))?;
        self.arena.write(at, bytes)
    }

    /// **The engine**: the constants on the card, every buffer of one sequence at the window, the
    /// programs emitted. Called by the seal alone, after every leaf is verified.
    ///
    /// # Errors
    /// A source missing or of another geometry, or the card's refusal.
    pub(crate) fn finish(self, constants: &[u8]) -> io::Result<AmdPostNormEngine> {
        AmdPostNormEngine::new(self, constants)
    }
}

/// One product's weight `[rows][columns]` and its bias, on the card.
#[derive(Clone, Copy)]
struct Linear {
    weight: u64,
    bias: u64,
    rows: u64,
    columns: u64,
}

#[derive(Clone, Copy)]
struct Norm {
    gain: u64,
    bias: u64,
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    attention_norm: Norm,
    up: Linear,
    down: Linear,
    output_norm: Norm,
}

/// Reads the image's sources by name, each held to its span and size.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    arena: u64,
    constants: u64,
}

impl Sources<'_> {
    fn find(&self, name: &str, span: u32, elements: u64) -> io::Result<u64> {
        let source = self
            .metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| invalid(format!("the post-norm image has no `{name}`")))?;
        if source.destination_span != span
            || source.destination_encoding != 0
            || source.destination_length != elements * 4
        {
            return Err(invalid(format!(
                "`{name}` is not {elements} F32 values in span {span}"
            )));
        }
        Ok(source.destination_offset
            + if span == 0 {
                self.arena
            } else {
                self.constants
            })
    }

    fn norm(&self, prefix: &str, width: u64) -> io::Result<Norm> {
        Ok(Norm {
            gain: self.find(&format!("{prefix}.weight"), 1, width)?,
            bias: self.find(&format!("{prefix}.bias"), 1, width)?,
        })
    }

    fn linear(&self, prefix: &str, rows: u64, columns: u64) -> io::Result<Linear> {
        Ok(Linear {
            weight: self.find(&format!("{prefix}.weight"), 0, rows * columns)?,
            bias: self.find(&format!("{prefix}.bias"), 1, rows)?,
            rows,
            columns,
        })
    }
}

/// The device buffers of one pass at the window's pass rows.
struct Scratch {
    ids: MemoryBuffer,
    x: MemoryBuffer,
    y: MemoryBuffer,
    work: MemoryBuffer,
    blocks: MemoryBuffer,
    geometry: MemoryBuffer,
}

/// **The bytes this engine holds**, for the placement ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PostNormBytes {
    /// The weights arena and the constants, on the card.
    pub weights: u64,
    /// One pass's buffers and the code, on the card.
    pub working: u64,
    /// The runner's argument arena, in host memory.
    pub host: u64,
}

/// Which hidden row of a sequence an encode answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PostNormRow {
    First,
    Last,
}

/// **The post-norm encoder of one model on one card.**
pub struct AmdPostNormEngine {
    context: NativeContext,
    /// What the card had free when the engine's context opened, as every engine's report reads it.
    opened_with: u64,
    runner: WhisperRunner<PostNormKernel>,
    shape: AmdPostNormShape,
    window: usize,
    /// The rows one pass holds ([`post_norm_pass_rows`] of the window).
    pass: usize,
    _arena: MemoryBuffer,
    _constants: MemoryBuffer,
    token_table: u64,
    position_table: u64,
    embedding_norm: Norm,
    layers: Vec<Layer>,
    scratch: Scratch,
    bytes: PostNormBytes,
    /// **Every buffer of the engine's**, which its dispatches' stated ranges are cut by ([`super::fences`]).
    extents: Extents,
}

// SAFETY: as for `ResidentEngine`: the buffers are mapped KFD allocations owned by the process, and
// every engine lives inside `AmdBackend`, reached through its lock by one thread at a time.
unsafe impl Send for AmdPostNormEngine {}

fn device(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(context, allocated(bytes), MemoryKind::DeviceData)?;
    buffer.zero()?;
    Ok(buffer)
}

impl AmdPostNormEngine {
    fn new(cut: PostNormCut, constants: &[u8]) -> io::Result<Self> {
        let PostNormCut {
            context,
            metadata,
            shape,
            window,
            arena,
        } = cut;
        let length = usize::try_from(span_end(&metadata, 1).unwrap_or(0))
            .ok()
            .filter(|length| *length <= constants.len())
            .ok_or_else(|| invalid("the post-norm constants are shorter than their sources"))?;
        let mut constants_buffer = device(&context, length as u64)?;
        // the biases and norms are the model's weights, priced and charged as such
        constants_buffer.hold_as(crate::memory::ChargedAs::Weights);
        constants_buffer.write(0, &constants[..length])?;
        let sources = Sources {
            metadata: &metadata,
            arena: arena.va(),
            constants: constants_buffer.va(),
        };
        let (h, f) = (shape.hidden as u64, shape.feed_forward as u64);
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            layers.push(Layer {
                query: sources.linear(&name("attn_q"), h, h)?,
                key: sources.linear(&name("attn_k"), h, h)?,
                value: sources.linear(&name("attn_v"), h, h)?,
                output: sources.linear(&name("attn_output"), h, h)?,
                attention_norm: sources.norm(&name("attn_output_norm"), h)?,
                up: sources.linear(&name("ffn_up"), f, h)?,
                down: sources.linear(&name("ffn_down"), h, f)?,
                output_norm: sources.norm(&name("layer_output_norm"), h)?,
            });
        }
        let token_table = sources.find("token_embd.weight", 0, shape.vocabulary as u64 * h)?;
        let position_table = sources.find("position_embd.weight", 0, shape.positions as u64 * h)?;
        let embedding_norm = sources.norm("token_embd_norm", h)?;
        if shape.hidden % shape.heads != 0
            || shape.head_width() as u64 != POST_NORM_ATTENTION_HEAD_WIDTH
            || !shape.heads.is_power_of_two()
        {
            return Err(invalid(
                "the post-norm attention takes a power-of-two count of heads of 64",
            ));
        }
        let sizes = scratch_bytes(&shape, window);
        let scratch = Scratch {
            ids: device(&context, sizes[0])?,
            x: device(&context, sizes[1])?,
            y: device(&context, sizes[2])?,
            work: device(&context, sizes[3])?,
            blocks: device(&context, sizes[4])?,
            geometry: device(&context, sizes[5])?,
        };
        let runner = WhisperRunner::<PostNormKernel>::open(&context)?;
        let runner_bytes = WhisperRunner::<PostNormKernel>::card_bytes();
        let bytes = PostNormBytes {
            weights: arena.size() as u64 + constants_buffer.size() as u64,
            working: runner_bytes
                .iter()
                .map(|bytes| allocated(*bytes))
                .sum::<u64>()
                + sizes.iter().map(|bytes| allocated(*bytes)).sum::<u64>(),
            host: 0,
        };
        let extents = Extents::new(
            [
                &arena,
                &constants_buffer,
                &scratch.ids,
                &scratch.x,
                &scratch.y,
                &scratch.work,
                &scratch.blocks,
                &scratch.geometry,
            ]
            .map(|buffer| buffer.va()..buffer.va() + buffer.size() as u64),
        );
        Ok(Self {
            opened_with: context.opened_with(),
            context,
            runner,
            shape,
            window,
            pass: post_norm_pass_rows(window),
            _arena: arena,
            _constants: constants_buffer,
            token_table,
            position_table,
            embedding_norm,
            layers,
            scratch,
            bytes,
            extents,
        })
    }

    /// The model's shape.
    #[must_use]
    pub(crate) const fn shape(&self) -> &AmdPostNormShape {
        &self.shape
    }

    /// The longest sequence the engine was cut for.
    #[must_use]
    pub(crate) const fn window(&self) -> usize {
        self.window
    }

    /// The card this engine runs on.
    #[must_use]
    pub(crate) const fn card(&self) -> &NativeContext {
        &self.context
    }

    /// **The pool this engine holds**: none (a sequence's buffers are the working set).
    #[must_use]
    pub(crate) const fn kv_pool(&self) -> crate::kernels::chunk::KvPool {
        crate::kernels::chunk::KvPool::reported(
            0,
            0,
            0,
            None,
            crate::kernels::chunk::KvPoolSize::Whole,
            None,
        )
    }

    /// **Where this engine put what it needed**, off the card's ledger, as every engine reports it:
    /// the weights whole on the card, no cache.
    ///
    /// # Errors
    /// The card's refusal to answer its memory.
    pub(crate) fn placement(
        &self,
    ) -> io::Result<(
        crate::kernels::chunk::Placement,
        crate::memory::RetentionReport,
    )> {
        let ledger = self.context.resident();
        let plan = crate::kernels::chunk::Placement::reported(
            self.opened_with,
            self.context.device_memory()?.available(),
            self.bytes.weights,
            self.bytes.weights,
            0,
            &[] as &[&[MemoryBuffer]],
            ledger.on_the_card(),
            ledger.in_host_memory(),
        );
        Ok((plan, self.context.retention_report()))
    }

    /// **One hidden row of one sequence** (`hidden` values into `into`): the sequence's pass alone
    /// on the card, its first or its last row answered.
    ///
    /// # Errors
    /// As [`Self::encode_many`].
    #[cfg(test)]
    pub(crate) fn encode(
        &mut self,
        tokens: &[u32],
        row: PostNormRow,
        into: &mut [f32],
    ) -> io::Result<()> {
        let mut answers = vec![Vec::new()];
        self.encode_many(&[(tokens, row)], &mut answers)?;
        into.copy_from_slice(&answers[0]);
        Ok(())
    }

    /// **Many sequences' rows**, each `(tokens, row)` answered into its own destination: the inputs
    /// cut in their order into passes of at most the pass's rows, each sequence whole in one pass.
    ///
    /// # Errors
    /// An empty sequence, one past the window, a token past the vocabulary, a destination of another
    /// count (each before anything runs), or the card's refusal.
    pub(crate) fn encode_many(
        &mut self,
        inputs: &[(&[u32], PostNormRow)],
        into: &mut [Vec<f32>],
    ) -> io::Result<()> {
        if inputs.len() != into.len() {
            return Err(invalid("a post-norm answer a sequence"));
        }
        for (tokens, _) in inputs {
            let n = tokens.len();
            if n == 0 || n > self.window {
                return Err(invalid(format!(
                    "a post-norm sequence holds 1 to {} tokens, not {n}",
                    self.window
                )));
            }
            if let Some(token) = tokens
                .iter()
                .find(|token| **token as usize >= self.shape.vocabulary)
            {
                return Err(invalid(format!(
                    "token {token} is past the vocabulary of {}",
                    self.shape.vocabulary
                )));
            }
        }
        let mut first = 0;
        while first < inputs.len() {
            let mut last = first;
            let mut rows = 0;
            while last < inputs.len() && rows + inputs[last].0.len() <= self.pass {
                rows += inputs[last].0.len();
                last += 1;
            }
            let pass = &inputs[first..last];
            let lengths: Vec<usize> = pass.iter().map(|(tokens, _)| tokens.len()).collect();
            self.write_pass(pass.iter().map(|(tokens, _)| *tokens))?;
            let outcome = self
                .pass(&lengths, self.layers.len())
                .and_then(|()| self.runner.flush());
            if outcome.is_err() {
                self.runner.discard();
            }
            outcome?;
            let h = self.shape.hidden;
            let mut at = 0;
            for ((tokens, row), answer) in pass.iter().zip(&mut into[first..last]) {
                let index = match row {
                    PostNormRow::First => 0,
                    PostNormRow::Last => tokens.len() - 1,
                };
                answer.resize(h, 0.0);
                self.scratch.x.read_f32_into((at + index) * h * 4, answer)?;
                at += tokens.len();
            }
            first = last;
        }
        Ok(())
    }

    /// The dispatch road, for the checks' per-dispatch profile.
    #[cfg(test)]
    pub(crate) fn runner_mut(&mut self) -> &mut WhisperRunner<PostNormKernel> {
        &mut self.runner
    }

    /// **The stream after the first `layers` layers** of one pass of `sequences` (`rows x hidden`
    /// values, the sequences' rows in their order), for the checks that hold each stage to the host's
    /// definition.
    #[cfg(test)]
    pub(crate) fn stream_after(
        &mut self,
        sequences: &[&[u32]],
        layers: usize,
    ) -> io::Result<Vec<f32>> {
        self.write_pass(sequences.iter().copied())?;
        let lengths: Vec<usize> = sequences.iter().map(|tokens| tokens.len()).collect();
        self.pass(&lengths, layers)?;
        self.runner.flush()?;
        let rows: usize = lengths.iter().sum();
        self.scratch.x.read_f32(0, rows * self.shape.hidden)
    }

    /// The pass's token ids, then its position ids (each sequence's `0..n`), then its attention's
    /// blocks, on the card.
    fn write_pass<'a>(
        &mut self,
        sequences: impl Iterator<Item = &'a [u32]> + Clone,
    ) -> io::Result<()> {
        let tokens: Vec<u8> = sequences
            .clone()
            .flat_map(|tokens| tokens.iter().map(|token| i64::from(*token)))
            .flat_map(i64::to_le_bytes)
            .collect();
        let positions: Vec<u8> = sequences
            .clone()
            .flat_map(|tokens| 0..tokens.len() as i64)
            .flat_map(i64::to_le_bytes)
            .collect();
        let mut first = 0_u64;
        let spans: Vec<(u64, u64)> = sequences
            .map(|tokens| {
                let span = (first, tokens.len() as u64);
                first += tokens.len() as u64;
                span
            })
            .collect();
        self.scratch.ids.write(0, &tokens)?;
        self.scratch.ids.write(self.pass * 8, &positions)?;
        self.scratch.blocks.write(0, &attention_blocks(&spans))?;
        Ok(())
    }

    /// Queues one pass of sequences of `lengths` (their ids and blocks written) through its first
    /// `layers` layers, the stream left in `x`.
    #[allow(clippy::too_many_lines)]
    fn pass(&mut self, lengths: &[usize], layers: usize) -> io::Result<()> {
        let s = self.shape;
        let (h, f) = (s.hidden as u64, s.feed_forward as u64);
        let w: u64 = lengths.iter().map(|n| *n as u64).sum();
        let blocks: u64 = lengths
            .iter()
            .map(|n| (*n as u64).div_ceil(POST_NORM_ATTENTION_TILE))
            .sum();
        let epsilon = s.epsilon.to_bits();
        let sc = &self.scratch;
        let (ids, x, y, work) = (sc.ids.va(), sc.x.va(), sc.y.va(), sc.work.va());
        let table = sc.blocks.va();
        let positions = ids + self.pass as u64 * 8;
        // the query, key and value rows side by side; the attention's result after a tile of rows
        // more; the up product over both once they are read
        let qkv = work;
        let context = work + (self.pass as u64 + POST_NORM_ATTENTION_TILE) * 3 * h * 4;
        let up = work;
        let geometry = sc.geometry.va();
        // (the stated ranges: the query, key and value rows and the attention's result are apart in the work buffer,
        // so the output product reads a result written since the last acquire into bytes no one read since)
        let work_end = work + sc.work.size() as u64;
        let (qkv_rows, context_rows) = (
            Reach::Bytes(qkv, context - qkv),
            Reach::Bytes(context, work_end.saturating_sub(context)),
        );
        let same = GatherGeometry::broadcast(&[w * h], &[w * h]).map_err(argument)?;
        let block = same.encode().map_err(argument)?;
        if block.len() as u64 > GEOMETRY_BYTES {
            return Err(invalid("a post-norm geometry block past its buffer"));
        }
        self.scratch.geometry.write(0, &block)?;
        let runner = &mut self.runner;
        let extents = &self.extents;
        // `dst [w, rows] = src [w, columns] · weightᵀ + bias (+ residual)`, rows `stride` apart; `(dst, src)` reach
        // what `reaches` names
        let product = |runner: &mut WhisperRunner<PostNormKernel>,
                       (dst, src): (u64, u64),
                       reaches: (Reach, Reach),
                       linear: &Linear,
                       residual: Option<u64>,
                       stride: u64,
                       gelu: bool,
                       beside: bool|
         -> io::Result<()> {
            let args = LinearArguments::new(
                dst,
                src,
                linear.weight,
                linear.bias,
                residual,
                w,
                linear.columns,
                linear.rows,
            )
            .and_then(|args| args.with_stride(stride))
            .and_then(|args| if gelu { args.with_gelu() } else { Ok(args) })
            .map_err(own_argument)?;
            runner.state_next(
                extents,
                &[
                    reaches.1,
                    Reach::Buffer(linear.weight),
                    Reach::Buffer(linear.bias),
                    Reach::Buffer(residual.unwrap_or(0)),
                ],
                &[reaches.0],
            );
            if beside {
                runner.push_beside(args.kernel(), args.workgroups(), &args.kernarg())
            } else {
                runner.push(args.kernel(), args.workgroups(), &args.kernarg())
            }
        };
        let norm = |runner: &mut WhisperRunner<PostNormKernel>, dst: u64, src: u64, gain: &Norm| {
            let args = LayerNormArguments::new(dst, src, gain.gain, gain.bias, w, h, epsilon)
                .map_err(own_argument)?;
            runner.state_next(
                extents,
                &[
                    Reach::Buffer(src),
                    Reach::Buffer(gain.gain),
                    Reach::Buffer(gain.bias),
                ],
                &[Reach::Buffer(dst)],
            );
            runner.push(
                PostNormKernel::LayerNorm,
                args.workgroups(),
                &args.kernarg(),
            )
        };
        // the embedding: the token rows, each sequence's position rows, their sum, the norm
        let tokens = EmbeddingArguments::new(y, self.token_table, ids, w, s.vocabulary as u64, h)
            .map_err(argument)?;
        runner.state_next(
            extents,
            &[Reach::Buffer(self.token_table), Reach::Buffer(ids)],
            &[Reach::Buffer(y)],
        );
        runner.push(
            PostNormKernel::Embedding,
            tokens.workgroups(),
            &tokens.kernarg(),
        )?;
        let rows = EmbeddingArguments::new(
            work,
            self.position_table,
            positions,
            w,
            s.positions as u64,
            h,
        )
        .map_err(argument)?;
        runner.state_next(
            extents,
            &[Reach::Buffer(self.position_table), Reach::Buffer(positions)],
            &[Reach::Buffer(work)],
        );
        runner.push_beside(
            PostNormKernel::Embedding,
            rows.workgroups(),
            &rows.kernarg(),
        )?;
        let sum = GatherArguments::new(
            crate::emitter::graph_program::GraphKernel::Add,
            y,
            [y, work],
            geometry,
            &same,
            0,
        )
        .map_err(argument)?;
        runner.state_next(
            extents,
            &[
                Reach::Buffer(y),
                Reach::Buffer(work),
                Reach::Buffer(geometry),
            ],
            &[Reach::Buffer(y)],
        );
        runner.push(PostNormKernel::Add, sum.workgroups(), &sum.kernarg())?;
        norm(runner, x, y, &self.embedding_norm)?;
        let attention = AttentionArguments::new(
            context,
            qkv,
            qkv + h * 4,
            qkv + 2 * h * 4,
            table,
            blocks,
            w,
            3 * h,
            h,
            s.heads as u64,
            1.0 / (s.head_width() as f32).sqrt(),
        )
        .map_err(own_argument)?;
        for layer in self.layers.iter().take(layers) {
            // attention: the query, key and value products side by side in a row, each sequence
            // over its own rows
            let rows = (qkv_rows, Reach::Buffer(x));
            product(
                runner,
                (qkv, x),
                rows,
                &layer.query,
                None,
                3 * h,
                false,
                false,
            )?;
            product(
                runner,
                (qkv + h * 4, x),
                rows,
                &layer.key,
                None,
                3 * h,
                false,
                true,
            )?;
            product(
                runner,
                (qkv + 2 * h * 4, x),
                rows,
                &layer.value,
                None,
                3 * h,
                false,
                true,
            )?;
            runner.state_next(extents, &[qkv_rows, Reach::Buffer(table)], &[context_rows]);
            runner.push(
                PostNormKernel::Attention,
                attention.workgroups(),
                &attention.kernarg(),
            )?;
            // the output product and the residual, the norm
            product(
                runner,
                (y, context),
                (Reach::Buffer(y), context_rows),
                &layer.output,
                Some(x),
                h,
                false,
                false,
            )?;
            norm(runner, x, y, &layer.attention_norm)?;
            // the feed-forward, the GELU in the up product's epilogue (its rows over the work buffer whole)
            product(
                runner,
                (up, x),
                (Reach::Buffer(up), Reach::Buffer(x)),
                &layer.up,
                None,
                f,
                true,
                false,
            )?;
            product(
                runner,
                (y, up),
                (Reach::Buffer(y), Reach::Buffer(up)),
                &layer.down,
                Some(x),
                h,
                false,
                false,
            )?;
            norm(runner, x, y, &layer.output_norm)?;
        }
        Ok(())
    }
}
