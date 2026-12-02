// =============================================================================
// File: post_norm.rs
// Description: The post-norm cross-encoder on one AMD card (profile kind 15, ADR-0043 amendment of 2026-12-01): the RoBERTa-style encoder of the Polish reranker as a chain of the tensor-graph programs over its F32 weights as stored, every product and activation f32, one sequence a chain, answering the first or the last hidden row.
// Example: let mut cut = PostNormCut::new(&context, &metadata, window)?; cut.place(offset, bytes)?; let engine = cut.finish(&constants)?;
// =============================================================================

//! **The model** (the CPU oracle's, `tenta-backend-cpu`'s `post_norm_engine`): `x = LayerNorm(token[id] +
//! position[t])`; then each layer, post-norm, `x = LayerNorm(x + O·attention(Qx+q, Kx+k, Vx+v) + o)` and
//! `x = LayerNorm(x + D·GELU(Ux+u) + d)`; bidirectional attention of `heads` heads scaled by `1/√(head width)`.
//!
//! **The chain of one sequence of `n` tokens**, every value `f32`, every program a tensor-graph program
//! ([`GraphKernel`]) on its own code buffer ([`WhisperRunner`] over the graph list):
//!
//! - the embedding gather of the ids, the Add of the position rows `0..n`, the LayerNorm into the stream `x`
//!   (`[n, h]`, token-major);
//! - per layer: `x` transposed into `t` (`[h, n]`); the query, key and value products as the tiled
//!   pointwise product over `t` with the weights `[out, in]` as stored and the bias in its epilogue, into
//!   `[h, n]` each; the query times the scale (exact: the scale is a power of two); the query and the value
//!   transposed per head into `[heads, n, d]`; per group of heads the scores `q · kᵀ` and the context
//!   `softmax(scores) · v` as the tiled MatMul over batched operands; the context transposed back into
//!   `[h, n]`; the output product; the residual Add with `t`; the transpose into `[n, h]` and the
//!   LayerNorm into `x`; then the up product, the GELU (`0.5 · u · (1 + erf(u / √2))` as one chain of the
//!   chain program, binary32 `erf`), the down product, the residual, the transpose and the LayerNorm;
//! - the last layer's last LayerNorm writes only the rows asked for.
//!
//! **Numerics.** Weights as released (F32), every product `Σ_k` ascending from `+0` as `acc + f32(a · b)`
//! (the graph programs' `matmul-9-s11-v1` order), the softmax the graph program's `tenta-exp` in binary64,
//! LayerNorm the graph program's, denormals kept. No bit identity with the CPU oracle is claimed; it is a
//! tolerance. **A sequence is a chain of its own**, its every dispatch a function of its own length (the
//! heads a score group holds included, [`score_heads`]), so its rows are the same bits alone or beside
//! any other sequence in one word.

use std::io;

use super::whisper_runner::WhisperRunner;
use crate::emitter::graph_program::{
    ChainArguments, ChainKind, ConvArguments, EmbeddingArguments, GRAPH_ADD_MUL, GatherArguments,
    GatherGeometry, GraphArgumentError, GraphConvShape, GraphKernel, LayerNormArguments,
    SoftmaxArguments, TranscendOperation, TransposeTileArguments,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_execution_artifact::{PostNormMetadata, ResidentMetadata};

/// The bytes the score buffer holds at most beside one head's scores: a group of heads takes what fits.
const SCORE_BYTES: u64 = 256 << 20;
/// The elements one GELU chain dispatch covers at most (the chain program's offsets stay below 2²⁴).
const GELU_PIECE: u64 = 1 << 23;
/// The geometry buffer: the four scalars, then one 256-byte slot a geometry block.
const GEOMETRY_SLOT: u64 = 256;
/// The scalars at the geometry buffer's start: `1/√2`, `1`, `1/2` and the attention's scale.
const SCALARS: u64 = 16;

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

fn argument(error: GraphArgumentError) -> io::Error {
    invalid(format!("a post-norm dispatch: {error:?}"))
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

/// **The heads one score group holds for a sequence of `n` tokens**: as many as fit [`SCORE_BYTES`], at
/// least one. A function of the sequence's own length alone.
pub(crate) fn score_heads(shape: &AmdPostNormShape, n: usize) -> usize {
    let one = (n as u64) * (n as u64) * 4;
    usize::try_from(SCORE_BYTES / one.max(1))
        .unwrap_or(usize::MAX)
        .clamp(1, shape.heads)
}

/// **The buffers an engine cut for a window of `window` tokens asks for**, in bytes before the page
/// rounding, every one on the card: `ids, x, y, t, qkv, q, v, scores, up, geometry, answer`. The one list
/// [`PostNormCut::finish`] allocates and the pricing word sums ([`post_norm_working_set`]).
pub(crate) fn scratch_bytes(shape: &AmdPostNormShape, window: usize) -> [u64; 11] {
    let (w, h, f) = (
        window as u64,
        shape.hidden as u64,
        shape.feed_forward as u64,
    );
    let one = w * w * 4;
    let scores = (shape.heads as u64 * one).min(SCORE_BYTES.max(one));
    let pieces = (f * w).div_ceil(GELU_PIECE);
    [
        w * 8,
        w * h * 4,
        w * h * 4,
        w * h * 4,
        3 * w * h * 4,
        w * h * 4,
        w * h * 4,
        scores,
        w * f * 4,
        SCALARS + GEOMETRY_SLOT * (4 + pieces),
        2 * h * 4,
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
/// window on the card (`pass_scratch`), and the runner's arguments in host memory (`host_held_bytes`).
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
    let (code, arguments) = WhisperRunner::<GraphKernel>::bytes();
    let mut runner = vec![code];
    runner.extend(crate::queue::device_buffer_bytes(cwsr_size));
    let scratch: Vec<u64> = scratch_bytes(&shape, window)
        .iter()
        .map(|bytes| allocated(*bytes))
        .collect();
    super::whisper::runner_working_set(&runner, &scratch, arguments.next_multiple_of(4096))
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

/// The device buffers of one sequence at the window.
struct Scratch {
    ids: MemoryBuffer,
    x: MemoryBuffer,
    y: MemoryBuffer,
    t: MemoryBuffer,
    qkv: MemoryBuffer,
    q: MemoryBuffer,
    v: MemoryBuffer,
    scores: MemoryBuffer,
    up: MemoryBuffer,
    geometry: MemoryBuffer,
    answer: MemoryBuffer,
}

/// **The bytes this engine holds**, for the placement ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PostNormBytes {
    /// The weights arena and the constants, on the card.
    pub weights: u64,
    /// One sequence's buffers and the code, on the card.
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
    runner: WhisperRunner<GraphKernel>,
    shape: AmdPostNormShape,
    window: usize,
    _arena: MemoryBuffer,
    _constants: MemoryBuffer,
    token_table: u64,
    position_table: u64,
    embedding_norm: Norm,
    layers: Vec<Layer>,
    scratch: Scratch,
    bytes: PostNormBytes,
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
        if shape.hidden % shape.heads != 0 {
            return Err(invalid("the post-norm heads do not divide the width"));
        }
        let sizes = scratch_bytes(&shape, window);
        let mut scratch = Scratch {
            ids: device(&context, sizes[0])?,
            x: device(&context, sizes[1])?,
            y: device(&context, sizes[2])?,
            t: device(&context, sizes[3])?,
            qkv: device(&context, sizes[4])?,
            q: device(&context, sizes[5])?,
            v: device(&context, sizes[6])?,
            scores: device(&context, sizes[7])?,
            up: device(&context, sizes[8])?,
            geometry: device(&context, sizes[9])?,
            answer: device(&context, sizes[10])?,
        };
        let scale = 1.0 / (shape.head_width() as f32).sqrt();
        scratch
            .geometry
            .write_f32(0, &[std::f32::consts::FRAC_1_SQRT_2, 1.0, 0.5, scale])?;
        let runner = WhisperRunner::<GraphKernel>::open(&context)?;
        let (code, arguments) = WhisperRunner::<GraphKernel>::bytes();
        let bytes = PostNormBytes {
            weights: arena.size() as u64 + constants_buffer.size() as u64,
            working: allocated(code) + sizes.iter().map(|bytes| allocated(*bytes)).sum::<u64>(),
            host: arguments.next_multiple_of(4096),
        };
        Ok(Self {
            opened_with: context.opened_with(),
            context,
            runner,
            shape,
            window,
            _arena: arena,
            _constants: constants_buffer,
            token_table,
            position_table,
            embedding_norm,
            layers,
            scratch,
            bytes,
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

    /// **One hidden row of one sequence** (`hidden` values into `into`): the sequence's chain run alone
    /// on the card, its first or its last row answered.
    ///
    /// # Errors
    /// An empty sequence, one past the window, a token past the vocabulary, a destination of another
    /// width (each before anything runs), or the card's refusal.
    pub(crate) fn encode(
        &mut self,
        tokens: &[u32],
        row: PostNormRow,
        into: &mut [f32],
    ) -> io::Result<()> {
        let n = tokens.len();
        if n == 0 || n > self.window {
            return Err(invalid(format!(
                "a post-norm sequence holds 1 to {} tokens, not {n}",
                self.window
            )));
        }
        if into.len() != self.shape.hidden {
            return Err(invalid("a post-norm answer is one hidden row"));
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
        let ids: Vec<u8> = tokens
            .iter()
            .flat_map(|token| i64::from(*token).to_le_bytes())
            .collect();
        self.scratch.ids.write(0, &ids)?;
        let row = match row {
            PostNormRow::First => 0,
            PostNormRow::Last => n - 1,
        };
        let outcome = self
            .chain(n, Some(row), self.layers.len())
            .and_then(|()| self.runner.flush());
        if outcome.is_err() {
            self.runner.discard();
        }
        outcome?;
        self.scratch.answer.read_f32_into(0, into)
    }

    /// **The stream after the first `layers` layers** (`n x hidden` values), for the checks that hold
    /// each stage to the host's definition.
    #[cfg(test)]
    pub(crate) fn stream_after(&mut self, tokens: &[u32], layers: usize) -> io::Result<Vec<f32>> {
        let ids: Vec<u8> = tokens
            .iter()
            .flat_map(|token| i64::from(*token).to_le_bytes())
            .collect();
        self.scratch.ids.write(0, &ids)?;
        self.chain(tokens.len(), None, layers)?;
        self.runner.flush()?;
        self.scratch.x.read_f32(0, tokens.len() * self.shape.hidden)
    }

    /// Queues one sequence's chain of `n` tokens through its first `layers` layers; with `row`, the
    /// last layer's last LayerNorm writes that row alone into `answer`.
    #[allow(clippy::too_many_lines)]
    fn chain(&mut self, n: usize, row: Option<usize>, layers: usize) -> io::Result<()> {
        let s = self.shape;
        let (h, f, d) = (
            s.hidden as u64,
            s.feed_forward as u64,
            s.head_width() as u64,
        );
        let heads = s.heads as u64;
        let w = n as u64;
        let epsilon = s.epsilon.to_bits();
        let sc = &self.scratch;
        let (ids, x, y, t) = (sc.ids.va(), sc.x.va(), sc.y.va(), sc.t.va());
        let (qkv, q, v, scores, up) = (
            sc.qkv.va(),
            sc.q.va(),
            sc.v.va(),
            sc.scores.va(),
            sc.up.va(),
        );
        let (q_t, k_t, v_t) = (qkv, qkv + w * h * 4, qkv + 2 * w * h * 4);
        let geometry = sc.geometry.va();
        let (inverse_root_two, one, half, scale) =
            (geometry, geometry + 4, geometry + 8, geometry + 12);
        // the geometry blocks of this length: the elementwise Add, the scale's Mul and the GELU's pieces
        let slot = |k: u64| geometry + SCALARS + k * GEOMETRY_SLOT;
        let same = GatherGeometry::broadcast(&[w * h], &[w * h]).map_err(argument)?;
        let scalar = GatherGeometry::broadcast(&[w * h], &[1]).map_err(argument)?;
        let mut blocks: Vec<(u64, Vec<u8>)> = vec![
            (slot(0), same.encode().map_err(argument)?),
            (slot(1), scalar.encode().map_err(argument)?),
        ];
        let gelu_ops = [
            (ChainKind::Mul, false),
            (ChainKind::Transcend(TranscendOperation::Erf), false),
            (ChainKind::Add, false),
            (ChainKind::Mul, false),
            (ChainKind::Mul, false),
        ];
        let mut gelus = Vec::new();
        let count = w * f;
        let mut start = 0;
        while start < count {
            let piece = GELU_PIECE.min(count - start);
            let at = up + start * 4;
            let dims = [piece];
            let operands: [(u64, &[u64]); 6] = [
                (at, &dims),
                (inverse_root_two, &[1]),
                (at, &dims),
                (one, &[1]),
                (at, &dims),
                (half, &[1]),
            ];
            let address = slot(2 + gelus.len() as u64);
            let args =
                ChainArguments::new(at, address, &dims, &operands, &gelu_ops).map_err(argument)?;
            blocks.push((address, args.block().map_err(argument)?));
            gelus.push(args);
            start += piece;
        }
        for (address, block) in &blocks {
            if block.len() as u64 > GEOMETRY_SLOT {
                return Err(invalid("a post-norm geometry block past its slot"));
            }
            self.scratch
                .geometry
                .write((address - geometry) as usize, block)?;
        }
        let runner = &mut self.runner;
        let add = |runner: &mut WhisperRunner<GraphKernel>,
                   dst: u64,
                   a: u64,
                   b: u64,
                   flags: u32,
                   geometry: (u64, &GatherGeometry)|
         -> io::Result<()> {
            let args =
                GatherArguments::new(GraphKernel::Add, dst, [a, b], geometry.0, geometry.1, flags)
                    .map_err(argument)?;
            runner.push(GraphKernel::Add, args.workgroups(), &args.kernarg())
        };
        let transpose = |runner: &mut WhisperRunner<GraphKernel>,
                         dst: u64,
                         src: u64,
                         dims: &[u64],
                         beside: bool|
         -> io::Result<()> {
            let perm: Vec<usize> = match dims.len() {
                2 => vec![1, 0],
                _ => vec![0, 2, 1],
            };
            let args = TransposeTileArguments::new(dst, src, dims, &perm).map_err(argument)?;
            if beside {
                runner.push_beside(
                    GraphKernel::TransposeTile,
                    args.workgroups(),
                    &args.kernarg(),
                )
            } else {
                runner.push(
                    GraphKernel::TransposeTile,
                    args.workgroups(),
                    &args.kernarg(),
                )
            }
        };
        let pointwise = GraphConvShape {
            group: 1,
            kernel: [1, 1],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        // `dst [rows, n] = weight [rows, columns] · src [columns, n] + bias`
        let product = |runner: &mut WhisperRunner<GraphKernel>,
                       dst: u64,
                       src: u64,
                       linear: &Linear,
                       beside: bool|
         -> io::Result<()> {
            let args = ConvArguments::new(
                GraphKernel::ConvPointwiseTile,
                dst,
                src,
                linear.weight,
                Some(linear.bias),
                false,
                &[1, linear.columns, 1, w],
                &[linear.rows, linear.columns, 1, 1],
                pointwise,
            )
            .map_err(argument)?;
            if beside {
                runner.push_beside(
                    GraphKernel::ConvPointwiseTile,
                    args.workgroups(),
                    &args.kernarg(),
                )
            } else {
                runner.push(
                    GraphKernel::ConvPointwiseTile,
                    args.workgroups(),
                    &args.kernarg(),
                )
            }
        };
        let norm = |runner: &mut WhisperRunner<GraphKernel>,
                    dst: u64,
                    src: u64,
                    gain: &Norm,
                    rows: u64|
         -> io::Result<()> {
            let args =
                LayerNormArguments::new(dst, src, gain.gain, Some(gain.bias), &[rows, h], epsilon)
                    .map_err(argument)?;
            runner.push(GraphKernel::LayerNorm, args.workgroups(), &args.kernarg())
        };
        let same = (slot(0), &same);
        let scalar = (slot(1), &scalar);
        // the embedding: the token rows, the position rows `0..n`, the norm
        let gather = EmbeddingArguments::new(y, self.token_table, ids, w, s.vocabulary as u64, h)
            .map_err(argument)?;
        runner.push(
            GraphKernel::Embedding,
            gather.workgroups(),
            &gather.kernarg(),
        )?;
        add(runner, y, y, self.position_table, 0, same)?;
        norm(runner, x, y, &self.embedding_norm, w)?;
        let group = score_heads(&s, n) as u64;
        let last = self.layers.len() - 1;
        for (index, layer) in self.layers.iter().enumerate().take(layers) {
            // attention: t = xᵀ; the three products; the query scaled; q and v per head
            transpose(runner, t, x, &[w, h], false)?;
            product(runner, q_t, t, &layer.query, false)?;
            product(runner, k_t, t, &layer.key, true)?;
            product(runner, v_t, t, &layer.value, true)?;
            add(runner, q_t, q_t, scale, GRAPH_ADD_MUL, scalar)?;
            transpose(runner, q, q_t, &[heads, d, w], false)?;
            transpose(runner, v, v_t, &[heads, d, w], true)?;
            let mut first = 0;
            while first < heads {
                let g = group.min(heads - first);
                let at = first * w * d * 4;
                let scored =
                    ConvArguments::matmul_tile(scores, q + at, k_t + at, &[g, w, d], &[g, d, w])
                        .map_err(argument)?;
                runner.push(
                    GraphKernel::ConvPointwiseTile,
                    scored.workgroups(),
                    &scored.kernarg(),
                )?;
                let softmax =
                    SoftmaxArguments::new(scores, scores, &[g, w, w]).map_err(argument)?;
                runner.push(
                    GraphKernel::Softmax,
                    softmax.workgroups(),
                    &softmax.kernarg(),
                )?;
                // the context into q's rows of these heads, which their scores have read
                let context =
                    ConvArguments::matmul_tile(q + at, scores, v + at, &[g, w, w], &[g, w, d])
                        .map_err(argument)?;
                runner.push(
                    GraphKernel::ConvPointwiseTile,
                    context.workgroups(),
                    &context.kernarg(),
                )?;
                first += g;
            }
            // the context back to `[h, n]`, the output product, the residual, `[n, h]`, the norm
            transpose(runner, q_t, q, &[heads, w, d], false)?;
            product(runner, k_t, q_t, &layer.output, false)?;
            add(runner, v_t, k_t, t, 0, same)?;
            transpose(runner, y, v_t, &[h, w], false)?;
            norm(runner, x, y, &layer.attention_norm, w)?;
            // the feed-forward
            transpose(runner, t, x, &[w, h], false)?;
            product(runner, up, t, &layer.up, false)?;
            for gelu in &gelus {
                runner.push(GraphKernel::Chain, gelu.workgroups(), &gelu.kernarg())?;
            }
            product(runner, q_t, up, &layer.down, false)?;
            add(runner, k_t, q_t, t, 0, same)?;
            transpose(runner, y, k_t, &[h, w], false)?;
            if let Some(row) = row.filter(|_| index == last) {
                // only the row asked for: a LayerNorm row is a wave of its own, the same bits alone
                let answer = self.scratch.answer.va();
                norm(
                    runner,
                    answer,
                    y + row as u64 * h * 4,
                    &layer.output_norm,
                    1,
                )?;
            } else {
                norm(runner, x, y, &layer.output_norm, w)?;
            }
        }
        Ok(())
    }
}
