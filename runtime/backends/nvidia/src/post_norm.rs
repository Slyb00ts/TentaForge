// =============================================================================
// File: post_norm.rs
// Description: The post-norm encoder on NVIDIA (profile kind 15, the Polish reranker, ADR-0043 amendment of 2026-12-01):
//              RoBERTa's learned positions, a LayerNorm after every residual, bidirectional attention and the erf GELU,
//              every weight and every value in `f32`, several whole sequences a pass.
// Example: let mut engine = NvidiaPostNormEngine::from_tensors(&card, shape, &mut tensors, shape.pass_rows())?; engine.answers(&[&ids], 4)?;
// =============================================================================

//! **The graph** is the CPU oracle's (`tenta-backend-cpu`'s `post_norm_engine`): `x = LN(token[id] + position[t])`, then a
//! layer `x = LN(x + O attention(x) + o)` and `x = LN(x + D GELU(U x + u) + d)`, the attention over the sequence's own
//! rows, every head scaled by `1 / sqrt(head width)`.
//!
//! **Numerics.** The weights are the release's `f32` values, never rounded. A product is
//! [`post_norm_kernels::post_norm_linear_f32`]: one `fma` a column in ascending order, the bias, the residual and the GELU
//! after it. The LayerNorm, the attention and the GELU are the `f32` kernels of the Whisper and text encoders (the GELU's erf
//! is Abramowitz and Stegun's 7.1.28, within about 3e-7 of the exact erf the CPU takes). A row's bits
//! are a function of its own sequence alone: no product, norm or attention reads another sequence's rows or depends on
//! how many a pass carries. No bit identity with the CPU is claimed (its sums run in other orders); the oracle is the
//! frozen reference's logits.

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule};
use crate::emitter::kernels::{post_norm_kernels, whisper_kernels};
use crate::engine::held::{self, HeldKind};
use crate::engine::{EngineError, e, f, fail, load_kernel};
use crate::kernel::Target;
use crate::vision::{VisionTensors, pull_tensor, table_cut, vector_at};
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};
use post_norm_kernels::LinearTile;
use tenta_device::plugin::repr::{
    ENCODE_OUTPUT_FIRST_HIDDEN, ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN,
};

type R<T> = Result<T, EngineError>;

/// **The geometry of a post-norm encoder**, the block's words as host sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NvidiaPostNormShape {
    /// `roberta.embedding_length` (1024).
    pub hidden: usize,
    /// `roberta.attention.head_count` (16).
    pub heads: usize,
    /// `roberta.feed_forward_length` (4096).
    pub feed_forward: usize,
    /// `roberta.block_count` (24).
    pub layers: usize,
    /// The rows of the position table (8,192).
    pub positions: usize,
    /// The rows of the word table.
    pub vocabulary: usize,
    /// The LayerNorms' epsilon.
    pub epsilon: f32,
}

impl NvidiaPostNormShape {
    /// The geometry of a resident post-norm block.
    ///
    /// # Errors
    /// A block that is not admitted or a size past the host's.
    pub fn of(block: &tenta_execution_artifact::PostNormMetadata) -> R<Self> {
        block
            .admit()
            .map_err(|error| EngineError(format!("the post-norm block: {error}")))?;
        let size =
            |value: u32| usize::try_from(value).map_err(|_| EngineError("a post-norm size".into()));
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

    /// Admits a geometry the kernels compute: widths of whole product tiles, heads of a width the attention reads four
    /// values at a time, and a finite positive epsilon.
    ///
    /// # Errors
    /// A geometry the kernels do not compute.
    pub fn admit(&self) -> R<()> {
        let tile = post_norm_kernels::LINEAR_TILE_OUTPUTS as usize;
        if self.hidden == 0
            || !self.hidden.is_multiple_of(tile)
            || self.feed_forward == 0
            || !self.feed_forward.is_multiple_of(tile)
            || self.heads == 0
            || !self.hidden.is_multiple_of(self.heads)
            || self.head_width() != post_norm_kernels::ATTENTION_HEAD as usize
            || self.layers == 0
            || self.positions == 0
            || self.vocabulary == 0
            || u32::try_from(self.vocabulary).is_err()
            // a pass's planes are indexed by 32-bit elements: the query, key and value, and the feed-forward's rows
            || u32::try_from(self.pass_rows() * (3 * self.hidden).max(self.feed_forward)).is_err()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(EngineError(format!(
                "a post-norm geometry the NVIDIA kernels do not compute: {self:?}"
            )));
        }
        Ok(())
    }

    /// The width of one attention head.
    #[must_use]
    pub const fn head_width(&self) -> usize {
        self.hidden / self.heads
    }

    /// The longest sequence: the position table.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.positions
    }

    /// The most rows of one pass: `tenta_execution_artifact::post_norm_pass_rows` of the window (sixteen sequences of it,
    /// at most 16,384 rows, never fewer than the window), the rule of every backend. The engine's cut and the working-set
    /// word both read it.
    #[must_use]
    pub const fn pass_rows(&self) -> usize {
        tenta_execution_artifact::post_norm_pass_rows(self.positions)
    }
}

/// **The step buffers of a pass of `window` rows, in the build's order**: the residual stream, the query, key and value
/// planes, the attention's output, the feed-forward's rows and the token ids.
#[must_use]
pub(crate) fn step_buffer_sizes(hidden: usize, feed_forward: usize, window: usize) -> [u64; 5] {
    let (h, f, w) = (hidden as u64, feed_forward as u64, window as u64);
    [w * h * 4, 3 * w * h * 4, w * h * 4, w * f * 4, w * 4]
}

/// **The weights the build uploads, in its order**, from the manifest's tensors: a layer's query, key and value as one
/// matrix and one bias, its output, its norms, its up and down products, then the word and position tables and the
/// embedding's norm. The classifier's tensors stay on the host. `None` for a layer or a table the tensors do not name.
#[must_use]
pub(crate) fn weight_sizes(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> Option<Vec<u64>> {
    let length = |name: &str| {
        tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .map(|tensor| tensor.length)
    };
    let layers = (0..)
        .take_while(|layer| length(&format!("blk.{layer}.attn_q.weight")).is_some())
        .count();
    let mut sizes = Vec::with_capacity(layers * 12 + 4);
    for layer in 0..layers {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let joined = |part: &str| -> Option<u64> {
            ["attn_q", "attn_k", "attn_v"]
                .iter()
                .map(|head| length(&name(&format!("{head}.{part}"))))
                .sum()
        };
        sizes.extend([joined("weight")?, joined("bias")?]);
        for tensor in [
            "attn_output.weight",
            "attn_output.bias",
            "attn_output_norm.weight",
            "attn_output_norm.bias",
            "ffn_up.weight",
            "ffn_up.bias",
            "ffn_down.weight",
            "ffn_down.bias",
            "layer_output_norm.weight",
            "layer_output_norm.bias",
        ] {
            sizes.push(length(&name(tensor))?);
        }
    }
    for tensor in [
        "token_embd.weight",
        "position_embd.weight",
        "token_embd_norm.weight",
        "token_embd_norm.bias",
    ] {
        sizes.push(length(tensor)?);
    }
    (layers > 0).then_some(sizes)
}

/// A product's weights on the card: `m` rows of `k` `f32` values and `m` biases.
struct Linear {
    w: DeviceBuffer,
    bias: DeviceBuffer,
    k: u32,
    m: u32,
}

/// A LayerNorm's gain and bias.
struct Norm {
    gain: DeviceBuffer,
    bias: DeviceBuffer,
}

struct Layer {
    /// The query, key and value products as one of `3 hidden` rows, written to three planes.
    qkv: Linear,
    out: Linear,
    attention_norm: Norm,
    up: Linear,
    down: Linear,
    output_norm: Norm,
}

/// The three product tiles built for one count of tokens a thread.
struct ProductTiles {
    wide: Function,
    narrow: Function,
    deep: Function,
}

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    /// The product tiles for each count of tokens a thread, from [`post_norm_kernels::LINEAR_FEWEST_ROWS`] up
    /// ([`post_norm_kernels::linear_rows`] chooses one by a pass's rows).
    products: Vec<ProductTiles>,
    /// The card's multiprocessors, which choose a product's tile ([`post_norm_kernels::linear_tile`]).
    multiprocessors: u32,
    embed: Function,
    layer_norm: Function,
    attention: Function,
}

/// The step buffers of one pass of at most `pass_rows` rows.
struct Scratch {
    /// The residual stream, `[row][hidden]`.
    x: DeviceBuffer,
    /// The query, key and value planes, each `[row][hidden]`, one after another.
    qkv: DeviceBuffer,
    /// The attention's output, `[row][hidden]`.
    context: DeviceBuffer,
    /// The feed-forward's rows, `[row][feed_forward]`.
    wide: DeviceBuffer,
    /// The pass's token ids.
    ids: DeviceBuffer,
}

/// **The post-norm encoder of one model on one card.**
pub struct NvidiaPostNormEngine {
    card: Arc<Card>,
    shape: NvidiaPostNormShape,
    pass_rows: usize,
    kernels: Kernels,
    token_table: DeviceBuffer,
    position_table: DeviceBuffer,
    embedding_norm: Norm,
    layers: Vec<Layer>,
    scratch: Scratch,
    weights_held: u64,
    steps_held: u64,
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

fn norm(card: &Arc<Card>, fill: &mut WeightFill, prefix: &str, width: usize) -> R<Norm> {
    let (gain, bias) = (
        held::weight_of(card, width * 4)?,
        held::weight_of(card, width * 4)?,
    );
    vector_at(fill, &format!("{prefix}.weight"), &gain, 0, width)?;
    vector_at(fill, &format!("{prefix}.bias"), &bias, 0, width)?;
    Ok(Norm { gain, bias })
}

/// The products of `prefixes`, each `outputs` rows of `inputs` columns, as one matrix of their rows in order: their
/// `f32` values and biases allocated unwritten and named in `fill` at their offsets.
fn linear(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    prefixes: &[String],
    inputs: usize,
    outputs: usize,
) -> R<Linear> {
    let part = outputs * inputs * 4;
    let w = held::weight_of(card, prefixes.len() * part)?;
    let bias = held::weight_of(card, prefixes.len() * outputs * 4)?;
    for (index, prefix) in prefixes.iter().enumerate() {
        fill.name(
            &format!("{prefix}.weight"),
            &w,
            (index * part, part),
            (
                WeightForm::F32Rows {
                    rows: u32::try_from(outputs).map_err(fail)?,
                    columns: u32::try_from(inputs).map_err(fail)?,
                },
                Pull::F32Matrix,
            ),
        )?;
        vector_at(
            fill,
            &format!("{prefix}.bias"),
            &bias,
            index * outputs,
            outputs,
        )?;
    }
    let narrow = |value: usize| u32::try_from(value).map_err(|_| EngineError("a width".into()));
    Ok(Linear {
        w,
        bias,
        k: narrow(inputs)?,
        m: narrow(prefixes.len() * outputs)?,
    })
}

impl NvidiaPostNormEngine {
    /// Loads the encoder of `source` onto `card` for passes of at most `pass_rows` rows (at most the shape's).
    ///
    /// # Errors
    /// A geometry the kernels do not compute, a tensor missing or of another shape, or a driver refusal.
    pub fn from_tensors(
        card: &Arc<Card>,
        shape: NvidiaPostNormShape,
        source: &mut dyn VisionTensors,
        pass_rows: usize,
    ) -> R<Self> {
        Self::cut(card, shape, pass_rows)?
            .filled_with(&mut |name, pull| pull_tensor(source, name, pull))
    }

    /// **The encoder cut, for its weights to be placed as they arrive** ([`EngineCut`]): what [`Self::from_tensors`] builds
    /// before a tensor is read; its shapes are the encoder's own.
    ///
    /// # Errors
    /// As [`Self::from_tensors`], but for what the tensors' values refuse.
    pub(crate) fn cut(
        card: &Arc<Card>,
        shape: NvidiaPostNormShape,
        pass_rows: usize,
    ) -> R<EngineCut<Self>> {
        let weights_held = held::Held::open(card, HeldKind::Weights);
        let steps_held = held::Held::open(card, HeldKind::Steps);
        shape.admit()?;
        if pass_rows == 0 || pass_rows > shape.pass_rows() {
            return Err(EngineError(format!(
                "a post-norm pass of {pass_rows} rows, not 1 to {}",
                shape.pass_rows()
            )));
        }
        let t: Target = crate::engine::target_of(card)?;
        let mut keep = Vec::new();
        let mut products = Vec::new();
        for rows in post_norm_kernels::LINEAR_FEWEST_ROWS..=post_norm_kernels::LINEAR_MOST_ROWS {
            products.push(ProductTiles {
                wide: load_kernel(
                    card,
                    e(post_norm_kernels::post_norm_linear_f32(t, rows))?,
                    &mut keep,
                )?,
                narrow: load_kernel(
                    card,
                    e(post_norm_kernels::post_norm_linear_narrow_f32(t, rows))?,
                    &mut keep,
                )?,
                deep: load_kernel(
                    card,
                    e(post_norm_kernels::post_norm_linear_deep_f32(t, rows))?,
                    &mut keep,
                )?,
            });
        }
        let kernels = Kernels {
            products,
            multiprocessors: card.info().multiprocessors,
            embed: load_kernel(
                card,
                e(post_norm_kernels::post_norm_embed_f32(t))?,
                &mut keep,
            )?,
            layer_norm: load_kernel(
                card,
                e(whisper_kernels::layer_norm_f32(t, false))?,
                &mut keep,
            )?,
            attention: load_kernel(
                card,
                e(post_norm_kernels::post_norm_attention_f32(t))?,
                &mut keep,
            )?,
            _modules: keep,
        };
        let (h, ff) = (shape.hidden, shape.feed_forward);
        let mut fill = WeightFill::default();
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            layers.push(Layer {
                qkv: linear(
                    card,
                    &mut fill,
                    &[name("attn_q"), name("attn_k"), name("attn_v")],
                    h,
                    h,
                )?,
                out: linear(card, &mut fill, &[name("attn_output")], h, h)?,
                attention_norm: norm(card, &mut fill, &name("attn_output_norm"), h)?,
                up: linear(card, &mut fill, &[name("ffn_up")], h, ff)?,
                down: linear(card, &mut fill, &[name("ffn_down")], ff, h)?,
                output_norm: norm(card, &mut fill, &name("layer_output_norm"), h)?,
            });
        }
        let token_table = table_cut(card, &mut fill, "token_embd.weight", shape.vocabulary, h)?;
        let position_table =
            table_cut(card, &mut fill, "position_embd.weight", shape.positions, h)?;
        let embedding_norm = norm(card, &mut fill, "token_embd_norm", h)?;
        let [x, qkv, context, wide, ids] =
            step_buffer_sizes(h, ff, pass_rows).map(|bytes| bytes as usize);
        let scratch = Scratch {
            x: held::step_zeros(card, x)?,
            qkv: held::step_zeros(card, qkv)?,
            context: held::step_zeros(card, context)?,
            wide: held::step_zeros(card, wide)?,
            ids: held::step_zeros(card, ids)?,
        };
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        let engine = Self {
            card: Arc::clone(card),
            shape,
            pass_rows,
            kernels,
            token_table,
            position_table,
            embedding_norm,
            layers,
            scratch,
            weights_held,
            steps_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
        };
        Ok(EngineCut::of(engine, fill))
    }

    /// The longest sequence.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.shape.window()
    }

    /// The most rows of one pass.
    #[must_use]
    pub const fn pass_rows(&self) -> usize {
        self.pass_rows
    }

    /// The card the engine runs on.
    #[must_use]
    pub const fn card(&self) -> &Arc<Card> {
        &self.card
    }

    /// The geometry the engine runs.
    #[must_use]
    pub const fn shape(&self) -> &NvidiaPostNormShape {
        &self.shape
    }

    /// What the build holds on the card: its weights and its step buffers.
    #[must_use]
    pub const fn held_on_card_bytes(&self) -> (u64, u64) {
        (self.weights_held, self.steps_held)
    }

    /// **Refuses an encode word's inputs before any work** (the encode word asks it, so a request's own fault is `INVALID`,
    /// never a failed engine): an output other than the three hidden rows, a selection of logits, an empty sequence, one
    /// past the window or a token past the vocabulary.
    ///
    /// # Errors
    /// The reason, by name.
    pub fn admit_word(&self, inputs: &[(&[u32], u32, &[u32])]) -> R<()> {
        for &(tokens, output, select) in inputs {
            if !select.is_empty()
                || ![
                    ENCODE_OUTPUT_FIRST_HIDDEN,
                    ENCODE_OUTPUT_HIDDEN,
                    ENCODE_OUTPUT_MEAN_HIDDEN,
                ]
                .contains(&output)
            {
                return Err(EngineError(
                    "a post-norm encoder has no vocabulary head: it answers hidden rows only"
                        .into(),
                ));
            }
            self.admit(&[tokens])?;
        }
        Ok(())
    }

    /// Refuses inputs one pass does not take before any work: an empty sequence, a token past the vocabulary, or rows
    /// past the window.
    fn admit(&self, inputs: &[&[u32]]) -> R<()> {
        let mut rows = 0_usize;
        for tokens in inputs {
            if tokens.is_empty() || tokens.len() > self.window() {
                return Err(EngineError(format!(
                    "a post-norm sequence holds 1 to {} tokens, not {}",
                    self.window(),
                    tokens.len()
                )));
            }
            if let Some(token) = tokens
                .iter()
                .find(|&&token| token as usize >= self.shape.vocabulary)
            {
                return Err(EngineError(format!(
                    "token {token} is past the vocabulary of {}",
                    self.shape.vocabulary
                )));
            }
            rows += tokens.len();
        }
        if inputs.is_empty() || rows > self.pass_rows {
            return Err(EngineError(format!(
                "a post-norm pass of {rows} rows, not 1 to {}",
                self.pass_rows
            )));
        }
        Ok(())
    }

    /// `out = act(x w^T + bias (+ out))` over `rows` rows, the outputs split into parts of `part`.
    fn product(
        &self,
        x: &DeviceBuffer,
        w: &Linear,
        out: &DeviceBuffer,
        rows: u32,
        part: u32,
        flags: u32,
    ) -> R<()> {
        let per_thread = post_norm_kernels::linear_rows(rows);
        let tiles =
            &self.kernels.products[(per_thread - post_norm_kernels::LINEAR_FEWEST_ROWS) as usize];
        let (c, function) =
            match post_norm_kernels::linear_tile(rows, w.m, self.kernels.multiprocessors) {
                LinearTile::Wide => (
                    post_norm_kernels::linear_launch_config(rows, w.m, per_thread),
                    &tiles.wide,
                ),
                LinearTile::Narrow => (
                    post_norm_kernels::linear_narrow_launch_config(rows, w.m, per_thread),
                    &tiles.narrow,
                ),
                LinearTile::Deep => (
                    post_norm_kernels::linear_deep_launch_config(rows, w.m, per_thread),
                    &tiles.deep,
                ),
            };
        let c = c.ok_or("product launch")?;
        function.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(x),
                Arg::Ptr(&w.w),
                Arg::Ptr(&w.bias),
                Arg::Ptr(out),
                Arg::Ptr(out),
                Arg::U32(rows),
                Arg::U32(w.k),
                Arg::U32(w.m),
                Arg::U32(part),
                Arg::U32(flags),
            ],
            None,
        )?;
        Ok(())
    }

    /// The LayerNorm of `rows` rows of the residual stream, in place.
    fn layer_norm(&self, n: &Norm, rows: u32) -> R<()> {
        let c = whisper_kernels::layer_norm_launch_config(rows).ok_or("norm launch")?;
        let x = &self.scratch.x;
        self.kernels.layer_norm.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(x),
                Arg::Ptr(&n.gain),
                Arg::Ptr(&n.bias),
                Arg::Ptr(x),
                Arg::U32(self.shape.hidden as u32),
                f(self.shape.epsilon),
            ],
            None,
        )?;
        Ok(())
    }

    /// The attention of one sequence of `length` rows from row `first` of a pass of `rows` rows (the product writes the
    /// query, key and value planes `rows` rows apart).
    fn attention(&self, first: u32, length: u32, rows: u32) -> R<()> {
        let s = &self.scratch;
        let h = self.shape.hidden;
        let plane = rows as usize * h * 4;
        let (at, bytes) = (first as usize * h * 4, length as usize * h * 4);
        let (q, k, v, out) = (
            s.qkv.view(at, bytes).map_err(fail)?,
            s.qkv.view(plane + at, bytes).map_err(fail)?,
            s.qkv.view(2 * plane + at, bytes).map_err(fail)?,
            s.context.view(at, bytes).map_err(fail)?,
        );
        let c = post_norm_kernels::attention_launch_config(length, self.shape.heads as u32)
            .ok_or("attention launch")?;
        self.kernels.attention.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::View(&q),
                Arg::View(&k),
                Arg::View(&v),
                Arg::View(&out),
                Arg::U32(length),
                Arg::U32(h as u32),
                f(1.0 / (self.shape.head_width() as f32).sqrt()),
            ],
            None,
        )?;
        Ok(())
    }

    /// **Runs `inputs` as one pass**, leaving each sequence's final rows in the residual stream from its first row; the
    /// `(first row, length)` of each.
    fn forward(&mut self, inputs: &[&[u32]]) -> R<Vec<(u32, u32)>> {
        self.admit(inputs)?;
        let h = self.shape.hidden;
        let mut spans = Vec::with_capacity(inputs.len());
        let mut ids = Vec::new();
        for tokens in inputs {
            spans.push((ids.len() as u32, tokens.len() as u32));
            ids.extend_from_slice(tokens);
        }
        let rows = ids.len() as u32;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let s = &self.scratch;
        s.ids
            .view(0, id_bytes.len())
            .and_then(|view| view.write(&id_bytes))
            .map_err(fail)?;
        for &(first, length) in &spans {
            let c =
                post_norm_kernels::embed_launch_config(length, h as u32).ok_or("embed launch")?;
            let (id_view, x_view) = (
                s.ids
                    .view(first as usize * 4, length as usize * 4)
                    .map_err(fail)?,
                s.x.view(first as usize * h * 4, length as usize * h * 4)
                    .map_err(fail)?,
            );
            self.kernels.embed.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::View(&id_view),
                    Arg::Ptr(&self.token_table),
                    Arg::Ptr(&self.position_table),
                    Arg::View(&x_view),
                    Arg::U32(length),
                    Arg::U32(h as u32),
                ],
                None,
            )?;
        }
        self.layer_norm(&self.embedding_norm, rows)?;
        let hidden = h as u32;
        for layer in &self.layers {
            // the query, key and value rows to three planes of the pass's rows each
            self.product(&s.x, &layer.qkv, &s.qkv, rows, hidden, 0)?;
            for &(first, length) in &spans {
                self.attention(first, length, rows)?;
            }
            self.product(
                &s.context,
                &layer.out,
                &s.x,
                rows,
                hidden,
                post_norm_kernels::LINEAR_RESIDUAL,
            )?;
            self.layer_norm(&layer.attention_norm, rows)?;
            self.product(
                &s.x,
                &layer.up,
                &s.wide,
                rows,
                layer.up.m,
                post_norm_kernels::LINEAR_GELU,
            )?;
            self.product(
                &s.wide,
                &layer.down,
                &s.x,
                rows,
                hidden,
                post_norm_kernels::LINEAR_RESIDUAL,
            )?;
            self.layer_norm(&layer.output_norm, rows)?;
        }
        self.card.synchronize().map_err(fail)?;
        // `--diagnostics nvidia-kernel-profile`: the time of each kernel of this pass, by name (diagnostic, to stderr)
        if crate::diagnostics::kernel_profile_on() {
            if let Ok(report) = crate::driver::profile::report() {
                for (name, launches, ms) in report.iter().take(16) {
                    eprintln!(
                        "post-norm profile inputs {} rows {rows} {name}: {launches} launches, {ms:.3} ms",
                        spans.len()
                    );
                }
            }
            crate::driver::profile::reset();
        }
        Ok(spans)
    }

    /// `count` rows of the residual stream from row `first`.
    fn read_rows(&self, first: u32, count: u32) -> R<Vec<f32>> {
        let h = self.shape.hidden;
        let mut bytes = vec![0_u8; count as usize * h * 4];
        self.scratch
            .x
            .view(first as usize * h * 4, bytes.len())
            .and_then(|view| view.read(&mut bytes))
            .map_err(fail)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    /// **Every final row of each input**, `length x hidden` values each, one pass over all of them.
    ///
    /// # Errors
    /// An empty input, a token past the vocabulary, rows past the window, or a driver refusal.
    pub fn all_rows(&mut self, inputs: &[&[u32]]) -> R<Vec<Vec<f32>>> {
        let spans = self.forward(inputs)?;
        spans
            .iter()
            .map(|&(first, length)| self.read_rows(first, length))
            .collect()
    }

    /// **The answers of the encode word for `inputs`**, one pass, `hidden` values each: the first position's final row
    /// (`ENCODE_OUTPUT_FIRST_HIDDEN`), the last position's (`ENCODE_OUTPUT_HIDDEN`) or the mean over every position, summed
    /// in `f64` in ascending position order and rounded once (`ENCODE_OUTPUT_MEAN_HIDDEN`).
    ///
    /// # Errors
    /// Another output (a post-norm encoder has no vocabulary head), or as [`Self::all_rows`].
    pub fn answers(&mut self, inputs: &[&[u32]], output: u32) -> R<Vec<Vec<f32>>> {
        if ![
            ENCODE_OUTPUT_FIRST_HIDDEN,
            ENCODE_OUTPUT_HIDDEN,
            ENCODE_OUTPUT_MEAN_HIDDEN,
        ]
        .contains(&output)
        {
            return Err(EngineError(
                "a post-norm encoder has no vocabulary head: it answers hidden rows only".into(),
            ));
        }
        let spans = self.forward(inputs)?;
        let h = self.shape.hidden;
        spans
            .iter()
            .map(|&(first, length)| match output {
                ENCODE_OUTPUT_FIRST_HIDDEN => self.read_rows(first, 1),
                ENCODE_OUTPUT_HIDDEN => self.read_rows(first + length - 1, 1),
                _ => {
                    let rows = self.read_rows(first, length)?;
                    Ok((0..h)
                        .map(|column| {
                            let sum: f64 =
                                rows.chunks_exact(h).map(|row| f64::from(row[column])).sum();
                            (sum / f64::from(length)) as f32
                        })
                        .collect())
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_execution_artifact::{ManifestTensorDescriptor, PostNormMetadata};

    /// The reranker's block: 24 layers of 1,024 by 4,096, 8,192 positions, 128,064 words, one logit.
    fn reranker() -> PostNormMetadata {
        PostNormMetadata {
            hidden: 1024,
            heads: 16,
            feed_forward: 4096,
            layers: 24,
            positions: 8192,
            vocabulary: 128_064,
            epsilon_bits: 1e-5_f32.to_bits(),
            classes: 1,
        }
    }

    /// Every source of `block` as a manifest record of its `F32` bytes.
    fn tensors(block: &PostNormMetadata) -> Vec<ManifestTensorDescriptor> {
        tenta_execution_artifact::post_norm_source_names(block)
            .into_iter()
            .map(|name| {
                let dimensions =
                    tenta_execution_artifact::post_norm_source_dimensions(block, &name)
                        .expect("a source");
                ManifestTensorDescriptor {
                    role: 0,
                    length: 4 * dimensions.iter().product::<u64>(),
                    name,
                    dimensions,
                    encoding: 0,
                    span: 0,
                    offset: 0,
                    alignment: 0,
                    chunks: Vec::new(),
                    hash: tenta_core_types::ContentHash::new(
                        tenta_core_types::SchemaId::new("tentaforge-model-tensor", 2)
                            .expect("a schema"),
                        [0; 32],
                    ),
                    provenance: String::new(),
                }
            })
            .collect()
    }

    /// **The pricing names the build's uploads**: twelve a layer (the query, key and value joined), then the two tables and
    /// the embedding's norm, every source's bytes but the classifier's, which stays on the host.
    ///
    /// **Mutation caught.** A pricing that counts the classifier, drops a layer's bias or prices the query, key and value
    /// as three buffers (three granule roundings where the build makes one).
    #[test]
    fn the_weights_priced_are_the_builds_uploads() {
        let block = reranker();
        let all = tensors(&block);
        let sizes = weight_sizes(&all).expect("the reranker's weights");
        assert_eq!(sizes.len(), 24 * 12 + 4);
        assert_eq!(&sizes[..2], &[3 * 1024 * 1024 * 4, 3 * 1024 * 4]);
        let classifier: u64 = all
            .iter()
            .filter(|tensor| tensor.name.starts_with("cls."))
            .map(|tensor| tensor.length)
            .sum();
        let every: u64 = all.iter().map(|tensor| tensor.length).sum();
        assert_eq!(sizes.iter().sum::<u64>(), every - classifier);
        // whole granules: 24 layers of 48 MiB, the word table's 500.25 MiB in 502, the positions' 32 and the small ones' 2
        assert_eq!(crate::engine::held::held_bytes(sizes, false), 1688 << 20);
        let without_a_bias: Vec<_> = all
            .into_iter()
            .filter(|tensor| tensor.name != "blk.3.ffn_up.bias")
            .collect();
        assert_eq!(weight_sizes(&without_a_bias), None);
    }

    /// **A pass's step buffers are a pass's rows of every plane**: the reranker's sequence of at most 8,192 rows, a pass
    /// of 16,384, so 64 MiB of residual stream at 16,384 rows of 1,024, the query, key and value three times that, the
    /// feed-forward's four times; a window past 16,384 is a pass's rows.
    #[test]
    fn the_step_buffers_are_a_passs_rows() {
        let shape = NvidiaPostNormShape::of(&reranker()).expect("the shape");
        assert_eq!((shape.window(), shape.pass_rows()), (8192, 16_384));
        // The shared rule (ADR-0043 amendment of 2026-12-01): at a short window a pass is sixteen windows, not 16,384
        // rows as this engine's own constant held it before; its step buffers and working-set word shrink with it.
        assert_eq!(
            NvidiaPostNormShape {
                positions: 512,
                ..shape
            }
            .pass_rows(),
            8192
        );
        assert_eq!(
            NvidiaPostNormShape {
                positions: 20_000,
                ..shape
            }
            .pass_rows(),
            20_000
        );
        assert_eq!(
            step_buffer_sizes(shape.hidden, shape.feed_forward, shape.pass_rows()),
            [64 << 20, 192 << 20, 64 << 20, 256 << 20, 64 << 10]
        );
        let narrow = NvidiaPostNormShape { heads: 3, ..shape };
        assert!(narrow.admit().is_err());
        // 65,536 positions of 24,576 hidden values pass a 32-bit element index in the query, key and value planes, and
        // of 65,536 feed-forward values in its rows
        let wide = |hidden: usize, feed_forward: usize| NvidiaPostNormShape {
            positions: 65_536,
            hidden,
            heads: hidden / 64,
            feed_forward,
            ..shape
        };
        assert!(wide(8192, 32_768).admit().is_ok());
        assert!(wide(24_576, 4096).admit().is_err());
        assert!(wide(1024, 65_536).admit().is_err());
    }
}
