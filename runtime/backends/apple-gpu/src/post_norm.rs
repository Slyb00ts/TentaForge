// =============================================================================
// File: post_norm.rs
// Description: The post-norm encoder on Metal (profile kind 15, ADR-0043 amendment of 2026-12-01): the RoBERTa-style cross-encoder read in place from its F32 planes, every value f32, a sequence's rows the same bits alone and beside any other in one pass.
// Example: let answers = engine.encode(device, arena, 0, &[&tokens], ENCODE_OUTPUT_FIRST_HIDDEN)?;
// =============================================================================

//! **What this is.** The Apple GPU's engine of the Polish reranker, held to the CPU oracle
//! (`tenta-backend-cpu`'s `post_norm_engine`) by the frozen logits, not by its bits. It reads the
//! `post-norm-encoder` image the producer lays out: every matrix and both tables an `F32` plane of the
//! weights span, read in place from the sealed arena; every vector a constant, copied into one buffer
//! at the cut.
//!
//! **The model.** `x = LayerNorm(token[id] + position[t])` with the position table's row `t`; then
//! each layer, post-norm: `x = LayerNorm(x + O·attention(Qx+q, Kx+k, Vx+v) + o)` and
//! `x = LayerNorm(x + D·GELU(Ux+u) + d)`. The attention is bidirectional within a sequence, heads of
//! sixty-four scaled by `1/8`.
//!
//! **Numerics.** Every value is `f32`. A product is `pn_gemm_f32` on the simdgroup matrix unit: each
//! output one sum over its inputs in ascending steps of eight, the same steps for every row whatever
//! tile serves it, then the bias, the exact GELU and the residual added after it. LayerNorm is
//! `ws_layer_norm` (the row's mean, then its mean squared deviation, each a fixed reduction of 256
//! threads). The attention is `pn_attention` on the matrix unit: tiles of 32 queries from their
//! sequence's first row, the keys in ascending steps of 32, an online softmax whose rescale is a
//! diagonal product, and values past the sequence staged as zeros. **No sum's order depends on where a row sits in the pass
//! or on what else the pass holds**, so a sequence's rows are the same bits alone and beside any
//! other sequence (`post_norm_tests`).
//!
//! **One pass.** Several sequences share one pass: their rows lie one after another, every product
//! and norm runs over all of them, and each row's attention reads its own sequence's keys (the
//! tiles in `ATTENTION_TILES`). A pass holds `pass_rows` rows (`tenta_execution_artifact::post_norm_pass_rows`: sixteen sequences of the
//! window, at most 16,384 rows, never under the window), a sequence at most the window's; the engine cuts a longer call into passes
//! in input order. Each pass is one command buffer.

use crate::device::{MetalBuffer, MetalDevice, MetalPipeline};
use crate::error::MetalError;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::whisper::{EXTERNAL, Part, Pass, narrow, run, whole};
use tenta_device::plugin::repr::{
    ENCODE_OUTPUT_FIRST_HIDDEN, ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN,
};
use tenta_execution_artifact::ResidentMetadata;

/// The Metal source of the post-norm encoder's own kernels, compiled after `WHISPER_SOURCE`.
pub(crate) const POST_NORM_SOURCE: &str = include_str!("post_norm.metal");

/// The rows from which a pass's products take the wide tile (`pn_gemm_f32_wide`, two simdgroups of 32 rows by 64
/// columns) over the narrow one (`pn_gemm_f32_narrow`, one simdgroup of 32 by 32): the wide reloads A half as often,
/// the narrow keeps more threadgroups on a short pass and pads a sequence to 32 rows, not 64. Measured on the Polish
/// reranker in group 20, 512-token pairs (M5 Max): the narrow is faster up to four pairs (2,048 rows: 0.1124 against
/// 0.1138 s), the two are even at six (3,072 rows: 0.1645 against 0.1641 s), and the wide is faster past them (sixteen:
/// 0.405 against 0.417 s). Both give the same bits:
/// `post_norm_tests::the_wide_tile_answers_the_narrow_tiles_bits` holds sequences alone below this and together above it.
pub(crate) const GEMM_WIDE_ROWS: usize = 3072;

/// The queries one threadgroup of `pn_attention` takes, from its sequence's first row.
const ATTENTION_TILE_ROWS: usize = 32;

/// The head width `pn_attention` computes.
const ATTENTION_HEAD_WIDTH: usize = 64;

/// The threads `ws_layer_norm` reduces a row with.
const LAYER_NORM_THREADS: usize = 256;

// The pass's buffers, by slot in the set. Slot 0 stands in for the sealed arena, which the pass
// binds in its place (`whisper::EXTERNAL`).
const VECTORS: usize = 1;
const X: usize = 2;
const SUM: usize = 3;
const QUERIES: usize = 4;
const KEYS: usize = 5;
const VALUES: usize = 6;
const CONTEXT: usize = 7;
const WIDE: usize = 8;
const MAP: usize = 9;
const ATTENTION_TILES: usize = 10;
const SLOTS: usize = 11;

fn malformed(reason: impl Into<String>) -> AppleRefusal {
    AppleRefusal::ModelManifest(reason.into())
}

/// **The geometry the engine runs**, the post-norm block's words as host sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PostNormGeometry {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) feed_forward: usize,
    pub(crate) layers: usize,
    pub(crate) positions: usize,
    pub(crate) vocabulary: usize,
    pub(crate) epsilon: f32,
}

/// A plane of the weights span: its byte offset in the sealed arena and its length.
#[derive(Clone, Copy, Debug)]
struct Plane {
    offset: usize,
    bytes: usize,
}

impl Plane {
    const fn part(self) -> Part {
        Part {
            slot: EXTERNAL,
            offset: self.offset,
            length: self.bytes,
        }
    }
}

/// A vector copied into the engine's vector buffer: its byte offset there and its length.
#[derive(Clone, Copy, Debug)]
struct Vector {
    offset: usize,
    bytes: usize,
}

impl Vector {
    const fn part(self) -> Part {
        Part {
            slot: VECTORS,
            offset: self.offset,
            length: self.bytes,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Linear {
    plane: Plane,
    bias: Vector,
}

#[derive(Clone, Copy, Debug)]
struct Norm {
    weight: Vector,
    bias: Vector,
}

#[derive(Clone, Copy, Debug)]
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

/// Reads the image's sources by name, each held to its span, its `F32` encoding and its size.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    weights_base: usize,
    weights_length: usize,
    constants: &'a [u8],
    vectors: Vec<u8>,
}

impl Sources<'_> {
    fn find(&self, name: &str, span: u32, elements: usize) -> AppleResult<usize> {
        let source = self
            .metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| malformed(format!("the post-norm image has no `{name}`")))?;
        let start = usize::try_from(source.destination_offset)
            .map_err(|_| malformed(format!("`{name}` lies past this host's addresses")))?;
        let bytes = elements
            .checked_mul(4)
            .ok_or_else(|| malformed(format!("`{name}` overflows")))?;
        if source.destination_span != span
            || source.destination_encoding != 0
            || source.destination_length != bytes as u64
        {
            return Err(malformed(format!(
                "`{name}` is not {elements} F32 values in span {span}"
            )));
        }
        let within = if span == 0 {
            self.weights_length
        } else {
            self.constants.len()
        };
        if start.checked_add(bytes).is_none_or(|end| end > within) {
            return Err(malformed(format!("`{name}` lies past its span")));
        }
        Ok(start)
    }

    fn plane(&self, name: &str, rows: usize, columns: usize) -> AppleResult<Plane> {
        let elements = rows
            .checked_mul(columns)
            .ok_or_else(|| malformed(format!("`{name}` overflows")))?;
        let start = self.find(name, 0, elements)?;
        Ok(Plane {
            offset: self.weights_base + start,
            bytes: elements * 4,
        })
    }

    fn vector(&mut self, name: &str, count: usize) -> AppleResult<Vector> {
        let start = self.find(name, 1, count)?;
        let offset = self.vectors.len();
        self.vectors
            .extend_from_slice(&self.constants[start..start + count * 4]);
        Ok(Vector {
            offset,
            bytes: count * 4,
        })
    }

    fn linear(&mut self, prefix: &str, rows: usize, columns: usize) -> AppleResult<Linear> {
        Ok(Linear {
            plane: self.plane(&format!("{prefix}.weight"), rows, columns)?,
            bias: self.vector(&format!("{prefix}.bias"), rows)?,
        })
    }

    fn norm(&mut self, prefix: &str, width: usize) -> AppleResult<Norm> {
        Ok(Norm {
            weight: self.vector(&format!("{prefix}.weight"), width)?,
            bias: self.vector(&format!("{prefix}.bias"), width)?,
        })
    }
}

/// The words every dispatch of one pass reads.
struct Words {
    rows: usize,
    rows_word: u32,
    hidden: u32,
    wide: u32,
    heads: usize,
    epsilon: u32,
    scale: u32,
}

/// `into = input . linear^T + bias`, then the exact GELU where `gelu`, then the residual stream where `residual`.
fn gemm<'s>(
    pass: &mut Pass<'s>,
    pipelines: &'s Pipelines,
    words: &Words,
    (input, linear, into): (usize, Linear, usize),
    (gelu, residual): (bool, bool),
    (columns, depth): (u32, u32),
) -> Result<(), MetalError> {
    let flags = if gelu { 2 } else { 0 } | if residual { 4 } else { 0 };
    let (pipeline, tile_columns, tile_rows) = if words.rows >= GEMM_WIDE_ROWS {
        (&pipelines.gemm_wide, 64, 64)
    } else {
        (&pipelines.gemm_narrow, 32, 32)
    };
    run(
        pass,
        pipeline,
        [
            whole(input),
            linear.plane.part(),
            linear.bias.part(),
            whole(if residual { X } else { input }),
        ],
        [whole(into)],
        &[words.rows_word, columns, depth, flags],
        [
            (columns as usize).div_ceil(tile_columns),
            words.rows.div_ceil(tile_rows),
            1,
        ],
        [tile_rows, 1, 1],
    )
}

/// The residual stream `X` as the LayerNorm `norm` of the sum a layer left in `SUM`.
fn layer_norm<'s>(
    pass: &mut Pass<'s>,
    pipelines: &'s Pipelines,
    words: &Words,
    norm: Norm,
) -> Result<(), MetalError> {
    run(
        pass,
        &pipelines.layer_norm,
        [whole(SUM), norm.weight.part(), norm.bias.part()],
        [whole(X)],
        &[words.hidden, words.epsilon],
        [words.rows, 1, 1],
        [LAYER_NORM_THREADS, 1, 1],
    )
}

struct Pipelines {
    gemm_narrow: MetalPipeline,
    gemm_wide: MetalPipeline,
    layer_norm: MetalPipeline,
    embed: MetalPipeline,
    attention: MetalPipeline,
}

impl Pipelines {
    fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(&format!(
            "{}\n{POST_NORM_SOURCE}",
            crate::whisper::WHISPER_SOURCE
        ))?;
        Ok(Self {
            gemm_narrow: device.pipeline(&library, "pn_gemm_f32_narrow")?,
            gemm_wide: device.pipeline(&library, "pn_gemm_f32_wide")?,
            layer_norm: device.pipeline(&library, "ws_layer_norm")?,
            embed: device.pipeline(&library, "pn_embed")?,
            attention: device.pipeline(&library, "pn_attention")?,
        })
    }
}

/// **A sealed post-norm encoder and its seats** (group 20, ABI 68's first position).
pub(crate) struct PostNormEngine {
    shape: PostNormGeometry,
    pipelines: Pipelines,
    token_table: Plane,
    position_table: Plane,
    embedding_norm: Norm,
    layers: Vec<Layer>,
    /// The pass's buffers, by slot ([`SLOTS`]); the vectors at [`VECTORS`].
    set: Vec<MetalBuffer>,
    /// The longest sequence: the load's window.
    window: usize,
    /// The rows one pass holds, the window or more.
    capacity: usize,
    /// The seats' bookkeeping: a seat holds nothing between calls.
    pool: crate::seats::SeatPool,
}

impl PostNormEngine {
    /// **Cuts the engine from the sealed image**: the planes found by name in the weights span (read in
    /// place from the arena at `weights_base`), the vectors copied out of `constants`, one pass's
    /// buffers at `pass_rows` rows (sequences of up to `window` tokens share a pass), admitted against the device's room
    /// first, and `seats` seats that hold
    /// nothing between calls (ids alone: no record is charged to a pool's budget).
    ///
    /// # Errors
    ///
    /// An image without the post-norm block or with a source missing or of another shape, a head width
    /// the attention does not compute, a window past the position table, a pass shorter than the window, or the
    /// device's refusal.
    pub(crate) fn from_resident(
        device: &MetalDevice,
        metadata: &ResidentMetadata,
        (weights_base, weights_length): (usize, usize),
        constants: &[u8],
        (seats, window, pass_rows): (usize, usize, usize),
        (account_cap, owner): (u64, u64),
    ) -> AppleResult<Self> {
        let block = metadata
            .post_norm
            .as_ref()
            .ok_or_else(|| malformed("a post-norm image carries the post-norm block"))?;
        block
            .admit()
            .map_err(|error| malformed(format!("the post-norm block: {error}")))?;
        let size = |value: u32| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
        let shape = PostNormGeometry {
            hidden: size(block.hidden)?,
            heads: size(block.heads)?,
            feed_forward: size(block.feed_forward)?,
            layers: size(block.layers)?,
            positions: size(block.positions)?,
            vocabulary: size(block.vocabulary)?,
            epsilon: f32::from_bits(block.epsilon_bits),
        };
        if shape.hidden != shape.heads * ATTENTION_HEAD_WIDTH {
            return Err(AppleRefusal::NotComputed(format!(
                "the Metal post-norm encoder computes heads of {ATTENTION_HEAD_WIDTH}, not {} over {} heads",
                shape.hidden, shape.heads
            )));
        }
        if !shape.feed_forward.is_multiple_of(64) {
            return Err(AppleRefusal::NotComputed(format!(
                "the Metal post-norm product cuts widths of whole 64s, not a feed-forward of {}",
                shape.feed_forward
            )));
        }
        if window == 0 || window > shape.positions {
            return Err(malformed(format!(
                "a post-norm window of {window} positions, past the table's {}",
                shape.positions
            )));
        }
        let (h, f) = (shape.hidden, shape.feed_forward);
        let mut sources = Sources {
            metadata,
            weights_base,
            weights_length,
            constants,
            vectors: Vec::new(),
        };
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
        let token_table = sources.plane("token_embd.weight", shape.vocabulary, h)?;
        let position_table = sources.plane("position_embd.weight", shape.positions, h)?;
        let embedding_norm = sources.norm("token_embd_norm", h)?;
        if pass_rows < window {
            return Err(malformed(format!(
                "a post-norm pass of {pass_rows} rows under its window of {window}"
            )));
        }
        let capacity = pass_rows;
        // the buffers the working-set word prices, in its order: the arena's stand-in, the vectors, one pass's rows
        let sizes = crate::placement::post_norm_buffers(
            h as u64,
            f as u64,
            shape.layers as u64,
            capacity as u64,
        )
        .ok_or(AppleRefusal::OutOfRange)?;
        if sizes[1] != sources.vectors.len() as u64 {
            return Err(malformed(
                "the post-norm image's vectors are not the ones its block names",
            ));
        }
        let page = crate::platform::page_bytes()
            .ok_or(AppleRefusal::PlacementUnanswered("no Metal page size"))?;
        // the seats' table the pool allocates after them, as the working-set word prices it
        let table = crate::placement::block_table_bytes(seats as u64, 1)
            .ok_or(AppleRefusal::OutOfRange)?
            .max(4);
        let needed = sizes
            .iter()
            .chain(&[table])
            .try_fold(0_u64, |total, bytes| {
                total.checked_add(crate::placement::charged(*bytes, page))
            })
            .ok_or(AppleRefusal::OutOfRange)?;
        let free = device.room_now();
        if needed > free {
            return Err(device.named(AppleRefusal::OutOfDeviceMemory {
                charged: needed,
                free,
            }));
        }
        let pipelines = Pipelines::compile(device)?;
        let mut set = Vec::with_capacity(SLOTS);
        for bytes in sizes {
            set.push(
                device.allocate(usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)?)?,
            );
        }
        set[VECTORS].write(&sources.vectors)?;
        let pool = crate::seats::SeatPool::new(
            device,
            1,
            1,
            crate::placement::SeatPlan {
                seats,
                window: 1,
                pool_blocks: seats,
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap,
                owner,
                recurrent_state_f32: false,
            },
        )?;
        Ok(Self {
            shape,
            pipelines,
            token_table,
            position_table,
            embedding_norm,
            layers,
            set,
            window,
            capacity,
            pool,
        })
    }

    pub(crate) const fn shape(&self) -> &PostNormGeometry {
        &self.shape
    }

    /// The longest sequence one encode takes: the load's window.
    pub(crate) const fn window(&self) -> usize {
        self.window
    }

    /// The rows one pass holds (`tenta_execution_artifact::post_norm_pass_rows`), the window or more.
    pub(crate) const fn pass_rows(&self) -> usize {
        self.capacity
    }

    pub(crate) const fn seat_pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    pub(crate) const fn seat_pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        Ok(crate::placement::SeatFigures {
            held_positions: 0,
            held_blocks: 0,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.free_blocks() as u64,
            cache_bytes: 0,
            occupancy: self.pool.occupancy(seat),
            rewinds: true,
        })
    }

    /// **Whether this input is one the engine answers on this seat**: a sequence of one to
    /// [`Self::window`] tokens of the vocabulary, the first, last or mean hidden row (a post-norm
    /// encoder has no vocabulary head), and no selected ids.
    ///
    /// # Errors
    ///
    /// The seat's refusal, `NoEngine` for selected logits, `MalformedStepPayload` for the rest.
    pub(crate) fn check_encode(
        &self,
        seat: usize,
        tokens: &[u32],
        output: u32,
        selected: &[u32],
    ) -> AppleResult<()> {
        if !matches!(
            output,
            ENCODE_OUTPUT_FIRST_HIDDEN | ENCODE_OUTPUT_HIDDEN | ENCODE_OUTPUT_MEAN_HIDDEN
        ) {
            return Err(AppleRefusal::NoEngine(
                "a post-norm encoder has no vocabulary head: it answers hidden rows only",
            ));
        }
        self.pool.admit(seat)?;
        if tokens.is_empty()
            || tokens.len() > self.window
            || tokens
                .iter()
                .any(|token| *token as usize >= self.shape.vocabulary)
            || !selected.is_empty()
        {
            return Err(AppleRefusal::MalformedStepPayload(
                "post-norm encoder input or output",
            ));
        }
        Ok(())
    }

    /// **Encodes `inputs` on `seat` and answers each one's row** by `output`: the first row, the last
    /// row, or the mean of every row (each column summed in `f64` in ascending position order and
    /// rounded once). The inputs share passes of at most `pass_rows` rows, in order; an input's answer
    /// is the same bits whatever shares its pass.
    ///
    /// # Errors
    ///
    /// An input [`Self::check_encode`] refuses (nothing is run), or the device's refusal.
    pub(crate) fn encode(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        inputs: &[&[u32]],
        output: u32,
    ) -> AppleResult<Vec<Vec<f32>>> {
        for input in inputs {
            self.check_encode(seat, input, output, &[])?;
        }
        let mut answers = Vec::with_capacity(inputs.len());
        let mut first = 0;
        while first < inputs.len() {
            let mut end = first;
            let mut rows = 0;
            while end < inputs.len() && rows + inputs[end].len() <= self.capacity {
                rows += inputs[end].len();
                end += 1;
            }
            answers.extend(self.pass(device, arena, &inputs[first..end], output)?);
            first = end;
        }
        Ok(answers)
    }

    /// One pass over `inputs`, whose rows together fit the pass.
    fn pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        inputs: &[&[u32]],
        output: u32,
    ) -> AppleResult<Vec<Vec<f32>>> {
        let rows: usize = inputs.iter().map(|input| input.len()).sum();
        let (h, f) = (self.shape.hidden, self.shape.feed_forward);
        // each row's token id and position, then the attention's tiles: a sequence's queries from its own first row
        // in tiles of `ATTENTION_TILE_ROWS`, each its sequence's first row, its length and the tile's first query
        let mut map = Vec::with_capacity(rows * 8);
        let mut tiles = Vec::with_capacity(rows * 16);
        let mut start = 0_u32;
        for input in inputs {
            let length = narrow(input.len())?;
            for (position, token) in input.iter().enumerate() {
                map.extend(token.to_le_bytes());
                map.extend(narrow(position)?.to_le_bytes());
            }
            for query in (0..length).step_by(ATTENTION_TILE_ROWS) {
                for word in [start, length, start + query, 0] {
                    tiles.extend(word.to_le_bytes());
                }
            }
            start += length;
        }
        let tile_count = tiles.len() / 16;
        self.set[MAP].as_bytes_mut()[..map.len()].copy_from_slice(&map);
        self.set[ATTENTION_TILES].as_bytes_mut()[..tiles.len()].copy_from_slice(&tiles);
        let rows_word = narrow(rows)?;
        let words = Words {
            rows,
            rows_word,
            hidden: narrow(h)?,
            wide: narrow(f)?,
            heads: self.shape.heads,
            epsilon: self.shape.epsilon.to_bits(),
            scale: (1.0 / (ATTENTION_HEAD_WIDTH as f32).sqrt()).to_bits(),
        };
        let pipelines = &self.pipelines;
        let mut pass = Pass {
            batch: device.batch(&mut self.set)?,
            arena: Some(arena),
            bases: Vec::new(),
        };
        run(
            &mut pass,
            &pipelines.embed,
            [
                self.token_table.part(),
                self.position_table.part(),
                whole(MAP),
            ],
            [whole(SUM)],
            &[rows_word, words.hidden],
            [h.div_ceil(64), rows, 1],
            [64, 1, 1],
        )?;
        layer_norm(&mut pass, pipelines, &words, self.embedding_norm)?;
        for layer in &self.layers {
            let (hidden, wide) = (words.hidden, words.wide);
            gemm(
                &mut pass,
                pipelines,
                &words,
                (X, layer.query, QUERIES),
                (false, false),
                (hidden, hidden),
            )?;
            gemm(
                &mut pass,
                pipelines,
                &words,
                (X, layer.key, KEYS),
                (false, false),
                (hidden, hidden),
            )?;
            gemm(
                &mut pass,
                pipelines,
                &words,
                (X, layer.value, VALUES),
                (false, false),
                (hidden, hidden),
            )?;
            run(
                &mut pass,
                &pipelines.attention,
                [
                    whole(QUERIES),
                    whole(KEYS),
                    whole(VALUES),
                    whole(ATTENTION_TILES),
                ],
                [whole(CONTEXT)],
                &[rows_word, narrow(words.heads)?, words.scale],
                [tile_count, words.heads, 1],
                [128, 1, 1],
            )?;
            gemm(
                &mut pass,
                pipelines,
                &words,
                (CONTEXT, layer.output, SUM),
                (false, true),
                (hidden, hidden),
            )?;
            layer_norm(&mut pass, pipelines, &words, layer.attention_norm)?;
            gemm(
                &mut pass,
                pipelines,
                &words,
                (X, layer.up, WIDE),
                (true, false),
                (wide, hidden),
            )?;
            gemm(
                &mut pass,
                pipelines,
                &words,
                (WIDE, layer.down, SUM),
                (false, true),
                (hidden, wide),
            )?;
            layer_norm(&mut pass, pipelines, &words, layer.output_norm)?;
        }
        pass.batch.finish()?;
        crate::device::profile_report(&format!(
            "post-norm encoder pass of {} inputs",
            inputs.len()
        ));
        Ok(self.answers(inputs, output))
    }

    /// Each input's row of the residual stream the last pass left, by `output`.
    fn answers(&self, inputs: &[&[u32]], output: u32) -> Vec<Vec<f32>> {
        let h = self.shape.hidden;
        let x = self.set[X].as_bytes();
        let row = |index: usize| -> Vec<f32> {
            x[index * h * 4..(index + 1) * h * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        let mut start = 0;
        let mut answers = Vec::with_capacity(inputs.len());
        for input in inputs {
            let n = input.len();
            answers.push(match output {
                ENCODE_OUTPUT_FIRST_HIDDEN => row(start),
                ENCODE_OUTPUT_HIDDEN => row(start + n - 1),
                _ => {
                    let mut sums = vec![0.0_f64; h];
                    for index in start..start + n {
                        for (sum, value) in sums.iter_mut().zip(row(index)) {
                            *sum += f64::from(value);
                        }
                    }
                    sums.iter().map(|sum| (sum / n as f64) as f32).collect()
                }
            });
            start += n;
        }
        answers
    }
}
