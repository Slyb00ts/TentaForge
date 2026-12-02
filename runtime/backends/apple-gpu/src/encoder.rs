// =============================================================================
// File: encoder.rs
// Description: Whole-input Qwen3, Nemotron and Gemma encoders over verified resident planes on Metal.
// Example: let hidden = engine.encode(device, arena, seat, tokens, 3, &[])?;
// =============================================================================

use crate::device::{MetalBatch, MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::encoder_layout::{ENCODER_PACK_MAX_INPUTS, EncoderFamily, MAX_ENCODER_POSITIONS};
use crate::engine::{ArenaView, floats, format_of, kernel_block_bytes, narrow, uploaded};
use crate::error::MetalError;
use crate::kernels::{KernelSet, NormChain};
use crate::refusal::{AppleHandleKind, AppleRefusal, AppleResult};
use crate::shape::{
    ENCODER_TILE_ROWS, ENCODER_TILE_WORDS, ElementwiseShape, EncoderAttentionShape, GatherShape,
    GemmShape, GemvShape, KvPlane, RmsNormShape, RotaryPairing, RotaryShape,
};
use tenta_schedule::mixed::{MixedPlan, mixed_plan};
use tenta_schedule::plane::Plane;

const EMBEDDING: usize = 0;
const HIDDEN: usize = 1;
const NORMED: usize = 2;
const QUERY: usize = 3;
const KEY: usize = 4;
const VALUE: usize = 5;
const QUERY_NORMED: usize = 6;
const KEY_NORMED: usize = 7;
const VALUE_NORMED: usize = 8;
const ATTENDED: usize = 9;
const PROJECTED: usize = 10;
const FF_GATE: usize = 11;
const FF_UP: usize = 12;
const ACTIVATED: usize = 13;
const PLE_INPUT: usize = 14;
const PLE_NORMED: usize = 15;
const SPARE: usize = 16;
const RESULT: usize = 17;
const LOGITS: usize = 18;
const TOKENS: usize = 19;
const HALF: usize = 20;
const MAP: usize = 21;

/// Inputs shorter than this run each plane through the decode product (it reads the weights once
/// at full rate); longer ones through the prompt product. Measured on the M5 Max with a 1.2B
/// Q8 encoder: the decode product wins to about 200 tokens.
const ENCODER_DECODE_MAX_TOKENS: u32 = 192;
/// An affine (MLX) plane reads the decode tile below this many rows only: the tile dequantises its weights again for
/// every 16 tokens, and an affine code costs more to unpack than a Q8 value, so past two token tiles the prompt
/// product (one dequantisation for 64 or 128 tokens) is as fast or faster. Both give a row the same bits
/// (`the_affine_decode_tile_writes_the_bits_of_the_prompt_product`). Jina v5 MLX 4-bit on the M5 Max: one 20-token
/// input 12 -> 9 ms, 8 inputs of 20 tokens (160 rows) 15 ms either way, 4,100 tok/s against 6,500 with the tile
/// there (`evidence/TF-P02-079/affine-decode-tile-m5-20261106.md`).
const ENCODER_AFFINE_DECODE_MAX_TOKENS: u32 = 33;
/// Inputs of at most this many tokens may share a pass (`Encoder::packs`).
const ENCODER_PACK_MAX_TOKENS: usize = 1024;

/// The half copy of a pass's input that the matrix-unit products read.
struct HalfCopy {
    ready: std::cell::Cell<bool>,
}

impl HalfCopy {
    fn set(&self, ready: bool) {
        self.ready.set(ready);
    }
    fn get(&self) -> bool {
        self.ready.get()
    }
}

pub(crate) struct EncoderEngine {
    kernels: KernelSet,
    plan: MixedPlan,
    family: EncoderFamily,
    weights_base: usize,
    vectors: MetalBuffer,
    unit_norm: u64,
    buffers: Vec<MetalBuffer>,
    pool: crate::seats::SeatPool,
    embedding_group_shift: u32,
}

/// A test's pass rows in place of the engine's own (0: the engine's), so a test holds an input run as several
/// passes to the bits of the same input in one.
#[cfg(test)]
pub(crate) static PASS_ROWS_FOR_TEST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn malformed(reason: impl Into<String>) -> AppleRefusal {
    AppleRefusal::ModelManifest(reason.into())
}

fn vector_view(vectors: &MetalBuffer, at: u64, values: usize) -> Result<MetalView<'_>, MetalError> {
    let offset = usize::try_from(at)
        .ok()
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidShape {
            kernel: "encoder vector",
            reason: "vector offset overflow".to_owned(),
        })?;
    MetalView::new(vectors, offset, values * 4)
}

impl EncoderEngine {
    #[cfg(test)]
    pub(crate) fn report_host_backings(&self) {
        crate::host_backings::mixed_plan(
            "encoder-until-host-owner-and-final-binding-drop",
            &self.plan,
        );
    }

    pub(crate) fn new(
        device: &MetalDevice,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        constants: &[u8],
        weights_base: usize,
        seats: crate::placement::SeatPlan,
        streaming: Option<&tenta_pool_runtime::weights::WeightPlan>,
    ) -> AppleResult<Self> {
        if streaming.is_some_and(tenta_pool_runtime::weights::WeightPlan::streams) {
            return Err(AppleRefusal::StreamedEngine(
                crate::refusal::STREAMED_ENCODER,
            ));
        }
        let family = EncoderFamily::of(&crate::placement::shape_repr(&metadata.shape))
            .ok_or_else(|| malformed("no Metal encoder runs this shape"))?;
        let mut plan = mixed_plan(metadata, constants, kernel_block_bytes)
            .map_err(|e| malformed(e.to_string()))?;
        let embedding_group_shift = metadata
            .sources
            .get(metadata.embedding_source_index as usize)
            .ok_or_else(|| malformed("the embedding source is not in the manifest"))?
            .destination_group_shift;
        if !matches!(
            (plan.embedding_kind, embedding_group_shift),
            (tenta_schedule::plane::Kind::Q4, 0 | 5) | (_, 5)
        ) {
            return Err(malformed(
                "no Metal gather reads this embedding at its group shift",
            ));
        }
        GatherShape::new(
            format_of(plan.embedding_kind)?,
            plan.shape.vocabulary as u32,
            plan.shape.hidden as u32,
            1,
        )?;
        if plan.bidirectional == family.is_qwen3()
            || plan.shape.recurrence.is_some()
            || plan
                .layers
                .iter()
                .any(|l| l.gemma.is_some() != (family == EncoderFamily::Gemma))
            || plan.head.offset != plan.embedding_offset
        {
            return Err(malformed(
                "the encoder plan does not match its verified family",
            ));
        }
        let admit_plane = |plane: Option<Plane>, rows: usize, columns: usize| {
            let plane = plane.ok_or_else(|| malformed("the encoder lost a required plane"))?;
            if !matches!(
                plane.kind,
                tenta_schedule::plane::Kind::Q4
                    | tenta_schedule::plane::Kind::Q5
                    | tenta_schedule::plane::Kind::Q6
                    | tenta_schedule::plane::Kind::Q8
                    | tenta_schedule::plane::Kind::Affine(_)
                    | tenta_schedule::plane::Kind::Bf16
            ) || (!family.is_qwen3()
                && matches!(
                    plane.kind,
                    tenta_schedule::plane::Kind::Affine(_) | tenta_schedule::plane::Kind::Bf16
                ))
                || plane.rows != rows
                || plane.columns != columns
                || plane.groups != rows / 32
                || plane.group_shift != 5
            {
                return Err(malformed(
                    "an encoder plane has the wrong geometry or encoded storage",
                ));
            }
            Ok(())
        };
        for layer in &plan.layers {
            let (q, kv) = match &layer.gemma {
                Some(g) => {
                    if g.attention.query_heads != 4
                        || g.attention.rotary_dim != g.attention.head_dim
                        || g.attention.value_norm != 1
                        || f32::from_bits(g.attention.score_scale_bits) != 1.0
                        || !matches!(
                            (
                                g.attention.layer_kind,
                                g.attention.head_dim,
                                g.attention.kv_heads,
                                g.attention.window_radius
                            ),
                            (2, 512, 1, 0) | (3, 256, 2, 512)
                        )
                    {
                        return Err(malformed(
                            "an encoder layer has unsupported attention geometry",
                        ));
                    }
                    admit_plane(Some(g.input), 512, 512)?;
                    admit_plane(Some(g.gate), 512, 512)?;
                    admit_plane(Some(g.projection), 512, 512)?;
                    (
                        g.attention.query_heads as usize * g.attention.head_dim as usize,
                        512,
                    )
                }
                None => (family.query_elements(), family.kv_elements() as usize),
            };
            admit_plane(layer.query, q, plan.shape.hidden)?;
            admit_plane(layer.key, kv, plan.shape.hidden)?;
            admit_plane(layer.value, kv, plan.shape.hidden)?;
            admit_plane(layer.output, plan.shape.hidden, q)?;
            admit_plane(
                Some(layer.ffn_gate),
                plan.shape.feed_forward,
                plan.shape.hidden,
            )?;
            admit_plane(
                Some(layer.ffn_up),
                plan.shape.feed_forward,
                plan.shape.hidden,
            )?;
            admit_plane(
                Some(layer.ffn_down),
                plan.shape.hidden,
                plan.shape.feed_forward,
            )?;
        }
        if family == EncoderFamily::Nemotron && (plan.head_norms || plan.rope_table.is_none()) {
            return Err(malformed(
                "the Nemotron encoder needs its declared rotary rates and no head norms",
            ));
        }
        if family.is_qwen3() {
            if !plan.head_norms || plan.rope_table.is_some() {
                return Err(malformed(
                    "the Qwen3 encoder needs head norms and plain rotary rates",
                ));
            }
            let at = plan.vector_values.len() as u64;
            for pair in 0..plan.shape.rotary_dim / 2 {
                let rate = f64::from(plan.shape.rope_base)
                    .powf(-2.0 * pair as f64 / plan.shape.rotary_dim as f64)
                    / std::f64::consts::TAU;
                let high = rate as f32;
                plan.vector_values.push(high);
                plan.vector_values.push((rate - f64::from(high)) as f32);
            }
            plan.rope_table = Some(at);
        }
        let unit_norm = plan.vector_values.len() as u64;
        if family == EncoderFamily::Gemma {
            plan.vector_values.extend([1.0; 512]);
        }
        if plan.vector_values.len() != family.vector_elements() {
            return Err(malformed(
                "the encoder vector census differs from its placement sizing",
            ));
        }
        // the caches hold one input, not a window a seat (`encoder_layout::pass_pool_blocks`: one pass, or the
        // window where long inputs run as several), and never more than the plan's pool, which is what the host
        // charged: under one budget (`SeatPlan::budget`, where `pool_blocks` is an address range) the blocks its
        // bytes hold within the model's cap, by the pool's one rule (`SeatPool::cache_blocks_within` of
        // `first_cut_bytes`), and the pool is put under that budget (`SeatPool::hold_under`). A budget that holds no
        // block refuses the load by name. The longest input taken is what the pool holds (`Self::longest_input`).
        let page = crate::platform::page_bytes()
            .ok_or(AppleRefusal::PlacementUnanswered("no Metal page size"))?;
        let cache_buffers = 2 * plan.layers.len() as u64;
        let mut seats = crate::placement::SeatPlan {
            // an encoder's cache is half precision whatever a plan asked: its plan cannot ask more
            cache: crate::placement::CacheKind::Half,
            pool_blocks: usize::try_from(
                crate::encoder_layout::pass_pool_blocks(family, seats.window as u64)
                    .min(seats.pool_blocks.max(1) as u64),
            )
            .map_err(|_| AppleRefusal::OutOfRange)?,
            ..seats
        };
        let mut pool = crate::seats::SeatPool::new(device, family.kv_elements() as u32, 64, seats)?;
        if let Some(bytes) = seats.budget {
            let held = pool.cache_blocks_within(pool.first_cut_bytes(bytes), cache_buffers, page);
            // a pass's grid is whole tiles of 64 rows: a budget that holds no tile serves no input
            if held * (crate::placement::METAL_BLOCK_POSITIONS as usize)
                < ENCODER_TILE_ROWS as usize
            {
                return Err(AppleRefusal::PlacementUnanswered(
                    "the pool's budget holds no encoder pass tile",
                ));
            }
            if held < seats.pool_blocks {
                seats.pool_blocks = held;
                pool = crate::seats::SeatPool::new(device, family.kv_elements() as u32, 64, seats)?;
            }
            pool.hold_under(device.budget_ledger(), bytes, cache_buffers, page)?;
        }
        let pool_blocks = seats.pool_blocks as u64;
        let sizes = crate::encoder_layout::allocation_bytes(
            family,
            plan.layers.len() as u64,
            seats.seats as u64,
            seats.window as u64,
            pool_blocks,
        )
        .ok_or(AppleRefusal::OutOfRange)?;
        let needed = sizes
            .iter()
            .try_fold(0_u64, |total, bytes| {
                total.checked_add(crate::placement::charged(*bytes, page))
            })
            .ok_or(AppleRefusal::OutOfRange)?;
        let admit_budget = || {
            // the one figure every admission of the device is held to (the control tables' charge is a promise of
            // the device's ledger, so it is off this room already)
            let free = device.room_now();
            if needed > free {
                Err(device.named(AppleRefusal::OutOfDeviceMemory {
                    charged: needed,
                    free,
                }))
            } else {
                Ok(())
            }
        };
        admit_budget()?;
        let kernels = KernelSet::compile(device)?;
        admit_budget()?;
        let mut buffers = (0..2 * plan.layers.len())
            .map(|_| device.allocate_as(pool.holding(), pool.paging().key_cache_bytes()))
            .collect::<Result<Vec<_>, _>>()?;
        for bytes in family
            .pass_bytes(seats.window.min(MAX_ENCODER_POSITIONS))
            .ok_or(AppleRefusal::OutOfRange)?
        {
            buffers.push(
                device.allocate(usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)?)?,
            );
        }
        Ok(Self {
            kernels,
            vectors: uploaded(device, &floats(&plan.vector_values))?,
            plan,
            family,
            weights_base,
            unit_norm,
            buffers,
            pool,
            embedding_group_shift,
        })
    }

    pub(crate) const fn has_vocabulary_head(&self) -> bool {
        !matches!(self.family, EncoderFamily::Gemma)
    }
    pub(crate) fn hidden(&self) -> usize {
        self.plan.shape.hidden
    }
    pub(crate) fn vocabulary(&self) -> usize {
        self.plan.vocabulary
    }
    pub(crate) fn seat_pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }
    pub(crate) fn seat_pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }
    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        Ok(crate::placement::SeatFigures {
            held_positions: self.pool.held(seat) as u64,
            held_blocks: self.pool.held_blocks(seat) as u64,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.free_blocks() as u64,
            cache_bytes: self.buffers[..2 * self.plan.layers.len()]
                .iter()
                .map(|b| b.byte_len() as u64)
                .sum(),
            occupancy: self.pool.occupancy(seat),
            rewinds: true,
        })
    }

    /// **Whether this input is one the engine may run on this seat**: its form, bounds and the
    /// seat's state, without asking the pool for room (see [`Self::admit_encode`]).
    pub(crate) fn check_encode(
        &self,
        seat: usize,
        tokens: &[u32],
        output: u32,
        selected: &[u32],
    ) -> AppleResult<()> {
        if output == 2 && !self.has_vocabulary_head() {
            return Err(AppleRefusal::NoEngine(
                "this embedding schedule has no vocabulary head",
            ));
        }
        self.pool.admit(seat)?;
        if self.pool.held_blocks(seat) != 0 {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if tokens.is_empty()
            || tokens.len() > self.input_bound(output)
            || tokens.iter().any(|t| *t as usize >= self.vocabulary())
            || !matches!(output, 1..=3)
            || (output == 2 && selected.is_empty())
            || (output != 2 && !selected.is_empty())
            || selected.iter().any(|id| *id as usize >= self.vocabulary())
        {
            return Err(AppleRefusal::MalformedStepPayload(
                "encoder input or output",
            ));
        }
        Ok(())
    }

    /// [`Self::check_encode`] and the pool's room for the input. The room check tries the whole
    /// block table, so a pass of several inputs asks it once for all of them
    /// (`encode_packed`) and not once an input.
    pub(crate) fn admit_encode(
        &self,
        seat: usize,
        tokens: &[u32],
        output: u32,
        selected: &[u32],
    ) -> AppleResult<()> {
        self.check_encode(seat, tokens, output, selected)?;
        self.pool.admit_batch(&[(seat, tokens.len())])
    }

    pub(crate) fn encode(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        tokens: &[u32],
        output: u32,
        selected: &[u32],
    ) -> AppleResult<Vec<f32>> {
        self.admit_encode(seat, tokens, output, selected)?;
        self.pool.map_through(seat, tokens.len())?;
        // **An input longer than a pass runs as passes of the pass's rows, in order**, each over the keys the
        // passes before it wrote to the seat's cache; the last one answers. The grid is the engine's own (a whole
        // number of attention tiles from position 0), never the batch's, so a position's tile, its key steps and
        // so its bits are those of the input in one pass.
        let rows = self.pass_rows();
        let result = (|| {
            let mut origin = 0;
            loop {
                let end = tokens.len().min(origin + rows);
                let mut answers = self.forward(
                    device,
                    arena,
                    seat,
                    &tokens[origin..end],
                    &[end - origin],
                    origin,
                    output,
                    &[selected],
                )?;
                if end == tokens.len() {
                    return answers
                        .pop()
                        .ok_or_else(|| malformed("an encode pass answered nothing"));
                }
                origin = end;
            }
        })();
        let release = self.pool.release(seat);
        match result {
            Ok(answer) => {
                release?;
                Ok(answer)
            }
            Err(error) => {
                release?;
                Err(error)
            }
        }
    }

    /// **The longest input this engine takes**: its window where an input past a pass runs as several (an output
    /// of the last row, [`Self::passes`]), its pass elsewhere. The mean of a long input is still refused by
    /// [`Self::check_encode`].
    pub(crate) fn longest_input(&self) -> usize {
        self.input_bound(1)
    }

    /// The longest input for `output`: the positions the pool holds within the window and the model's context
    /// where an input past a pass runs as several, one pass within them elsewhere.
    fn input_bound(&self, output: u32) -> usize {
        let reach = self
            .pool
            .window()
            .min(self.held_positions())
            .min(self.plan.shape.context);
        if self.passes(output) {
            reach
        } else {
            reach.min(MAX_ENCODER_POSITIONS)
        }
    }

    /// Whether an input past one pass runs as several on this engine for this output
    /// ([`EncoderFamily::passes_long_inputs`]): causal attention, an answer of the last row, and every plane on the
    /// decode product, so a last pass of a single row is served as every other ([`Self::can_pack`]).
    fn passes(&self, output: u32) -> bool {
        self.family.passes_long_inputs()
            && !self.plan.bidirectional
            && output != 3
            && self.can_pack()
    }

    /// The rows of one pass: `MAX_ENCODER_POSITIONS`, or the window where it is shorter (an input past it runs
    /// as several passes only where [`Self::passes`] says so; elsewhere it is refused).
    pub(crate) fn pass_rows(&self) -> usize {
        #[cfg(test)]
        {
            let rows = PASS_ROWS_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed);
            if rows != 0 {
                return rows;
            }
        }
        self.pass_reach() / (ENCODER_TILE_ROWS as usize) * (ENCODER_TILE_ROWS as usize)
    }

    /// The positions the pool's caches hold (one budget may cut them under the window).
    fn held_positions(&self) -> usize {
        self.pool.pool_blocks() * self.pool.paging().block_positions() as usize
    }

    /// The most rows one pass reaches: the window, one pass and what the pool holds.
    fn pass_reach(&self) -> usize {
        self.pool
            .window()
            .min(MAX_ENCODER_POSITIONS)
            .min(self.held_positions())
    }

    /// Whether every product of this engine runs on the decode product for a short input, so a
    /// packed pass gives each input the bits of its own pass.
    pub(crate) fn can_pack(&self) -> bool {
        let planes = |layer: &tenta_schedule::mixed::Layer| {
            let mut list = vec![
                Some(layer.ffn_gate),
                Some(layer.ffn_up),
                Some(layer.ffn_down),
            ];
            list.extend([layer.query, layer.key, layer.value, layer.output]);
            if let Some(g) = &layer.gemma {
                list.extend([g.input, g.gate, g.projection].map(Some));
            }
            list
        };
        self.plan.layers.iter().all(|layer| {
            planes(layer).into_iter().all(|plane| {
                plane.is_none_or(|plane| {
                    format_of(plane.kind).is_ok_and(|format| {
                        u32::try_from(plane.columns)
                            .is_ok_and(|columns| self.kernels.nax_decode_serves(format, columns))
                    })
                })
            })
        })
    }

    /// Whether an input of `length` tokens may share a pass: longer than one token and short enough that sharing fills the matrix units better than
    /// the input alone does (a prompt product of a few hundred rows runs at half the rate of one
    /// of a few thousand). A row's answer is the same in a pass of any rows
    /// (`the_prompt_product_and_the_decode_tile_sum_in_one_order`) and the attention runs once per
    /// input.
    pub(crate) fn packs(&self, length: usize) -> bool {
        length > 1 && length < ENCODER_PACK_MAX_TOKENS
    }

    /// **Encodes several short inputs in one pass.** Each input's keys start at a whole cache
    /// block of the seat, one after another; every row-wise kernel runs over all the rows and the
    /// attention, rotary and cache append run once per input, so an input's answer does not
    /// depend on its neighbours.
    pub(crate) fn encode_packed(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        inputs: &[&[u32]],
        (output, selected): (u32, &[&[u32]]),
    ) -> AppleResult<Vec<Vec<f32>>> {
        let blocks = self.pool.paging().block_positions() as usize;
        if inputs.is_empty()
            || inputs.len() > ENCODER_PACK_MAX_INPUTS
            || inputs.len() != selected.len()
            || !self.can_pack()
        {
            return Err(AppleRefusal::MalformedStepPayload("packed encode inputs"));
        }
        let mut reach = 0_usize;
        for (input, chosen) in inputs.iter().zip(selected) {
            self.check_encode(seat, input, output, chosen)?;
            if !self.packs(input.len()) {
                return Err(AppleRefusal::MalformedStepPayload("packed encode input"));
            }
            reach = reach.saturating_add(input.len().div_ceil(blocks) * blocks);
        }
        let last = inputs.last().map_or(0, |input| input.len());
        let reach = reach
            - reach.min(
                inputs
                    .last()
                    .map_or(0, |input| input.len().div_ceil(blocks) * blocks),
            )
            + last;
        let rows: usize = inputs.iter().map(|input| input.len()).sum();
        if reach > self.pass_reach() || rows > self.pass_reach() {
            return Err(AppleRefusal::MalformedStepPayload("packed encode reach"));
        }
        self.pool.admit_batch(&[(seat, reach)])?;
        self.pool.map_through(seat, reach)?;
        let tokens: Vec<u32> = inputs
            .iter()
            .flat_map(|input| input.iter().copied())
            .collect();
        let lengths: Vec<usize> = inputs.iter().map(|input| input.len()).collect();
        let result = self.forward(device, arena, seat, &tokens, &lengths, 0, output, selected);
        let release = self.pool.release(seat);
        match result {
            Ok(answers) => {
                release?;
                Ok(answers)
            }
            Err(error) => {
                release?;
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn forward(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        tokens: &[u32],
        lengths: &[usize],
        origin: usize,
        output: u32,
        selected: &[&[u32]],
    ) -> AppleResult<Vec<Vec<f32>>> {
        // `origin`: the position of the pass's first row in its input, past 0 only for the passes after the first of
        // a long input (one input, whose earlier keys are in the seat's cache).
        if origin != 0
            && (lengths.len() != 1
                || !self.passes(output)
                || !origin.is_multiple_of(ENCODER_TILE_ROWS as usize))
        {
            return Err(malformed(
                "a pass that continues an input it cannot continue",
            ));
        }
        let base = 2 * self.plan.layers.len();
        let mut set = std::mem::take(&mut self.buffers);
        let result = (|| {
            let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            set[base + TOKENS].as_bytes_mut()[..token_bytes.len()].copy_from_slice(&token_bytes);
            let kernels = &self.kernels;
            let vectors = &self.vectors;
            let rows = narrow(tokens.len(), "encoder rows")?;
            let h = narrow(self.hidden(), "encoder hidden")?;
            let ff = narrow(self.plan.shape.feed_forward, "encoder feed-forward")?;
            let epsilon = self.plan.shape.epsilon;
            let paging = self.pool.paging();
            let half_ready = HalfCopy {
                ready: std::cell::Cell::new(false),
            };
            let block = self.pool.paging().block_positions() as usize;
            // Where each input's rows start, and the cache block its keys start at.
            let mut starts = Vec::with_capacity(lengths.len());
            let (mut at_row, mut at_block) = (0_usize, 0_usize);
            for length in lengths {
                starts.push((at_row, at_block));
                at_row += length;
                at_block += length.div_ceil(block);
            }
            // **The pass's row map**, in words: each row's position in its input, each row's
            // position in the seat's cache (its input's blocks start where the previous input's
            // end), then the attention tiles of every input, up to `ENCODER_TILE_ROWS` rows each.
            let map = base + MAP;
            let row_bytes = tokens.len() * 4;
            let mut words: Vec<u32> = Vec::new();
            for &length in lengths {
                words.extend(
                    (0..length)
                        .map(|position| narrow(origin + position, "encoder position"))
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            for (&(_, first_block), &length) in starts.iter().zip(lengths) {
                words.extend(
                    (0..length)
                        .map(|position| {
                            narrow(first_block * block + origin + position, "encoder cache row")
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            let mut tile_count = 0_u32;
            for (&(first_row, first_block), &length) in starts.iter().zip(lengths) {
                // the pass row of the input's position 0, below zero for a pass past the first (the kernel's
                // `row_base` is signed)
                let row_base = i32::try_from(first_row as i64 - origin as i64)
                    .map_err(|_| malformed("an encoder row past thirty-two bits"))?;
                for first in (0..length).step_by(ENCODER_TILE_ROWS as usize) {
                    words.extend([
                        row_base.cast_unsigned(),
                        narrow(origin + length, "encoder input length")?,
                        narrow(first_block, "encoder block")?,
                        narrow(origin + first, "encoder tile")?,
                        narrow(length - first, "encoder tile rows")?.min(ENCODER_TILE_ROWS),
                    ]);
                    tile_count += 1;
                }
            }
            let reach = narrow(
                starts
                    .iter()
                    .zip(lengths)
                    .map(|(&(_, first_block), &length)| first_block * block + origin + length)
                    .max()
                    .unwrap_or(0),
                "encoder reach",
            )?;
            let map_bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            set[map].as_bytes_mut()[..map_bytes.len()].copy_from_slice(&map_bytes);
            let mut hidden = base + HIDDEN;
            let mut spare = base + SPARE;
            let embedding = arena.view(
                self.weights_base
                    + usize::try_from(self.plan.embedding_offset)
                        .map_err(|_| AppleRefusal::OutOfRange)?,
                self.plan.head.bytes,
            )?;
            let vocabulary = self.plan.vocabulary;
            let embedding_format = format_of(self.plan.embedding_kind)?;
            let embedding_group_shift = self.embedding_group_shift;
            let scale = self.plan.layers[0]
                .gemma
                .as_ref()
                .map_or(1.0, |g| self.plan.vector_values[g.embedding_scale as usize]);
            // **One command buffer for the whole pass**: the gather, every layer and the output
            // are encoded one after another and committed once. A wait per layer cost about 0.3 ms
            // each on an M5 Max, which was most of the 8 ms a short input took; the serial encoder
            // orders what depends on what.
            let mut batch = device.batch_with(&mut set, true)?;
            {
                batch.encode(move |set| {
                    let ([tokens], [into]) = set.slots([base + TOKENS], [base + EMBEDDING])?;
                    kernels.gather_rows_f32(
                        GatherShape::new(embedding_format, narrow_kernel(vocabulary)?, h, rows)?
                            .with_group_shift(embedding_group_shift)?,
                        embedding,
                        tokens,
                        into,
                    )
                })?;
                element(
                    kernels,
                    &mut batch,
                    rows * h,
                    0,
                    scale,
                    base + EMBEDDING,
                    base + EMBEDDING,
                    hidden,
                )?;
            }
            // A group of dispatches that read and write nothing of one another: the first is
            // ordered after what came before it, the others may run beside it.
            macro_rules! group_dispatch {
                ($batch:expr, $first:expr, $build:expr) => {
                    if $first {
                        $batch.encode($build)?;
                    } else {
                        $batch.encode_unordered($build)?;
                    }
                };
            }
            // The per-layer inputs of a Gemma encoder read the raw embedding: its half copy is made
            // once, in the activation buffer a Gemma layer does not otherwise use (its gated GELU
            // writes the half copy straight to `HALF`).
            if self.plan.layers.iter().any(|layer| layer.gemma.is_some()) {
                if u64::from(ff) * 2 < u64::from(h) {
                    return Err(malformed(
                        "a feed-forward narrower than half the hidden width",
                    ));
                }
                batch.encode(move |set| {
                    let ([source], [copy]) = set.slots([base + EMBEDDING], [base + ACTIVATED])?;
                    kernels.convert_f16(rows * h, source, copy)
                })?;
            }
            for (ordinal, layer) in self.plan.layers.iter().enumerate() {
                let (qheads, kvheads, width, rotary, rates, pairing, radius, score) =
                    match &layer.gemma {
                        Some(g) => (
                            g.attention.query_heads,
                            g.attention.kv_heads,
                            g.attention.head_dim,
                            g.attention.rotary_dim,
                            g.rope_table,
                            RotaryPairing::Split,
                            (g.attention.layer_kind == 3).then_some(g.attention.window_radius),
                            f32::from_bits(g.attention.score_scale_bits),
                        ),
                        None => (
                            self.plan.shape.query_heads as u32,
                            self.plan.shape.kv_heads as u32,
                            self.plan.shape.head_dim as u32,
                            self.plan.shape.rotary_dim as u32,
                            self.plan
                                .rope_table
                                .ok_or_else(|| malformed("missing rotary table"))?,
                            if self.family.is_qwen3() {
                                RotaryPairing::Split
                            } else {
                                RotaryPairing::Adjacent
                            },
                            None,
                            1.0 / (self.plan.shape.head_dim as f32).sqrt(),
                        ),
                    };
                let query_width = qheads * width;
                let kv_width = kvheads * width;
                norm_half(
                    kernels,
                    vectors,
                    &mut batch,
                    rows,
                    h,
                    epsilon,
                    layer.attn_norm,
                    hidden,
                    base + NORMED,
                    base + HALF,
                )?;
                for (plane, count, into) in [
                    (layer.query, query_width, base + QUERY),
                    (layer.key, kv_width, base + KEY),
                    (layer.value, kv_width, base + VALUE),
                ] {
                    product_with(
                        base + HALF,
                        &half_ready,
                        (into == base + QUERY, true),
                        kernels,
                        &mut batch,
                        arena,
                        self.weights_base,
                        plane.ok_or_else(|| malformed("missing attention plane"))?,
                        rows,
                        count,
                        base + NORMED,
                        into,
                    )?;
                }
                let (query, key, value) = if self.plan.head_norms {
                    norm_in_group(
                        kernels,
                        vectors,
                        &mut batch,
                        true,
                        rows * qheads,
                        width,
                        epsilon,
                        layer.q_norm,
                        base + QUERY,
                        base + QUERY_NORMED,
                    )?;
                    norm_in_group(
                        kernels,
                        vectors,
                        &mut batch,
                        false,
                        rows * kvheads,
                        width,
                        epsilon,
                        layer.k_norm,
                        base + KEY,
                        base + KEY_NORMED,
                    )?;
                    let value = if layer.gemma.is_some() {
                        norm_in_group(
                            kernels,
                            vectors,
                            &mut batch,
                            false,
                            rows * kvheads,
                            width,
                            epsilon,
                            self.unit_norm,
                            base + VALUE,
                            base + VALUE_NORMED,
                        )?;
                        base + VALUE_NORMED
                    } else {
                        base + VALUE
                    };
                    (base + QUERY_NORMED, base + KEY_NORMED, value)
                } else {
                    (base + QUERY, base + KEY, base + VALUE)
                };
                // **One dispatch each for every input of the pass.** The row map says where each
                // row sits in its input and in the seat's cache, and the tiles say which rows of
                // which input a threadgroup owns; an input's rows read nothing of another's.
                let table = self.pool.row_from(seat, 0)?;
                for (index, (slot, heads)) in
                    [(query, qheads), (key, kvheads)].into_iter().enumerate()
                {
                    let turns = vector_view(vectors, rates, rotary as usize)?;
                    group_dispatch!(batch, index == 0, move |set| {
                        let ([positions], [values]) = set.slots([map], [slot])?;
                        kernels.encoder_rotary_f32(
                            RotaryShape::new(rows, heads, width, rotary, pairing)?,
                            MetalView::new(positions, 0, row_bytes)?,
                            values,
                            turns,
                        )
                    });
                }
                for (index, (source, cache, plane)) in [
                    (key, 2 * ordinal, KvPlane::Key),
                    (value, 2 * ordinal + 1, KvPlane::Value),
                ]
                .into_iter()
                .enumerate()
                {
                    group_dispatch!(batch, index == 0, move |set| {
                        let ([source, positions], [cache]) = set.slots([source, map], [cache])?;
                        kernels.kv_append_rows_f16(
                            paging,
                            rows,
                            reach,
                            plane,
                            source,
                            MetalView::new(positions, row_bytes, row_bytes)?,
                            table,
                            cache,
                        )
                    });
                }
                let shape = EncoderAttentionShape::new(
                    qheads, kvheads, width, rows, tile_count, reach, radius, score,
                )?
                .with_causal(!self.plan.bidirectional);
                batch.encode(move |set| {
                    let ([query, keys, values, tiles], [into]) = set.slots(
                        [query, 2 * ordinal, 2 * ordinal + 1, map],
                        [base + ATTENDED],
                    )?;
                    kernels.encoder_attention_paged_f16(
                        shape,
                        paging,
                        query,
                        MetalView::new(
                            tiles,
                            2 * row_bytes,
                            tile_count as usize * ENCODER_TILE_WORDS * 4,
                        )?,
                        table,
                        (keys, values),
                        into,
                    )
                })?;
                product(
                    base + HALF,
                    &half_ready,
                    true,
                    kernels,
                    &mut batch,
                    arena,
                    self.weights_base,
                    layer
                        .output
                        .ok_or_else(|| malformed("missing output plane"))?,
                    rows,
                    h,
                    base + ATTENDED,
                    base + PROJECTED,
                )?;
                // A Gemma layer's post-attention norm, the residual add and the norm of the
                // feed-forward input (with its half copy) are one pass.
                let ffn_given = if let Some(g) = &layer.gemma {
                    norm_add_norm(
                        kernels,
                        vectors,
                        &mut batch,
                        rows,
                        h,
                        epsilon,
                        (g.post_attention_norm, Some(layer.post_norm), 1.0, false),
                        (base + PROJECTED, hidden, spare),
                        (base + NORMED, base + HALF),
                    )?;
                    std::mem::swap(&mut hidden, &mut spare);
                    true
                } else {
                    add(
                        kernels,
                        &mut batch,
                        rows * h,
                        hidden,
                        base + PROJECTED,
                        spare,
                    )?;
                    std::mem::swap(&mut hidden, &mut spare);
                    norm(
                        kernels,
                        vectors,
                        &mut batch,
                        rows,
                        h,
                        epsilon,
                        layer.post_norm,
                        hidden,
                        base + NORMED,
                    )?;
                    false
                };
                product_with(
                    base + HALF,
                    &half_ready,
                    (true, ffn_given),
                    kernels,
                    &mut batch,
                    arena,
                    self.weights_base,
                    layer.ffn_gate,
                    rows,
                    ff,
                    base + NORMED,
                    base + FF_GATE,
                )?;
                product(
                    base + HALF,
                    &half_ready,
                    false,
                    kernels,
                    &mut batch,
                    arena,
                    self.weights_base,
                    layer.ffn_up,
                    rows,
                    ff,
                    base + NORMED,
                    base + FF_UP,
                )?;
                if layer.gemma.is_some() {
                    // The gated GELU makes the half copy the down product reads in its own pass.
                    batch.encode(move |set| {
                        let ([gate, up], [copy]) =
                            set.slots([base + FF_GATE, base + FF_UP], [base + HALF])?;
                        kernels.encoder_geglu_f16(ElementwiseShape::new(rows * ff)?, gate, up, copy)
                    })?;
                } else {
                    batch.encode(move |set| {
                        let ([gate, up], [into]) =
                            set.slots([base + FF_GATE, base + FF_UP], [base + ACTIVATED])?;
                        kernels.gated_silu_f32(ElementwiseShape::new(rows * ff)?, gate, up, into)
                    })?;
                }
                product_with(
                    base + HALF,
                    &half_ready,
                    (true, layer.gemma.is_some()),
                    kernels,
                    &mut batch,
                    arena,
                    self.weights_base,
                    layer.ffn_down,
                    rows,
                    h,
                    base + ACTIVATED,
                    base + PROJECTED,
                )?;
                if let Some(g) = &layer.gemma {
                    norm_add_norm(
                        kernels,
                        vectors,
                        &mut batch,
                        rows,
                        h,
                        epsilon,
                        (g.post_feed_norm, None, 1.0, true),
                        (base + PROJECTED, hidden, spare),
                        (base + NORMED, base + HALF),
                    )?;
                } else {
                    add(
                        kernels,
                        &mut batch,
                        rows * h,
                        hidden,
                        base + PROJECTED,
                        spare,
                    )?;
                }
                std::mem::swap(&mut hidden, &mut spare);
                if let Some(g) = &layer.gemma {
                    // The half copy of the embedding was made once before the layers.
                    product_with(
                        base + ACTIVATED,
                        &half_ready,
                        (true, true),
                        kernels,
                        &mut batch,
                        arena,
                        self.weights_base,
                        g.input,
                        rows,
                        h,
                        base + EMBEDDING,
                        base + PLE_INPUT,
                    )?;
                    norm(
                        kernels,
                        vectors,
                        &mut batch,
                        rows,
                        h,
                        epsilon,
                        g.input_norm,
                        base + PLE_INPUT,
                        base + PLE_NORMED,
                    )?;
                    product_with(
                        base + HALF,
                        &half_ready,
                        (true, true),
                        kernels,
                        &mut batch,
                        arena,
                        self.weights_base,
                        g.gate,
                        rows,
                        h,
                        hidden,
                        base + PLE_INPUT,
                    )?;
                    // The gated GELU makes the half copy the projection reads in its own pass.
                    batch.encode(move |set| {
                        let ([gate, up], [copy]) =
                            set.slots([base + PLE_INPUT, base + PLE_NORMED], [base + HALF])?;
                        kernels.encoder_geglu_f16(ElementwiseShape::new(rows * h)?, gate, up, copy)
                    })?;
                    product_with(
                        base + HALF,
                        &half_ready,
                        (true, true),
                        kernels,
                        &mut batch,
                        arena,
                        self.weights_base,
                        g.projection,
                        rows,
                        h,
                        base + NORMED,
                        base + PROJECTED,
                    )?;
                    let scalar = self.plan.vector_values[g.scalar as usize];
                    // The post-input norm, the residual add and the layer's scalar are one pass.
                    norm_add_norm(
                        kernels,
                        vectors,
                        &mut batch,
                        rows,
                        h,
                        epsilon,
                        (g.post_input_norm, None, scalar, false),
                        (base + PROJECTED, hidden, spare),
                        (base + NORMED, base + HALF),
                    )?;
                    std::mem::swap(&mut hidden, &mut spare);
                }
            }
            {
                norm(
                    kernels,
                    vectors,
                    &mut batch,
                    rows,
                    h,
                    epsilon,
                    self.plan.output_norm,
                    hidden,
                    base + NORMED,
                )?;
                let width_bytes = h as usize * 4;
                for (index, (&(first_row, _), &length)) in starts.iter().zip(lengths).enumerate() {
                    if output == 3 {
                        batch.encode(move |set| {
                            let ([input], [into]) = set.slots([base + NORMED], [base + RESULT])?;
                            kernels.encoder_mean_f32(
                                RmsNormShape::new(length as u32, h, epsilon)?,
                                MetalView::new(
                                    input,
                                    first_row * width_bytes,
                                    length * width_bytes,
                                )?,
                                MetalViewMut::new(into, index * width_bytes, width_bytes)?,
                            )
                        })?;
                    } else {
                        let last = (first_row + length - 1) * width_bytes;
                        batch.encode(move |set| {
                            let ([input], [into]) = set.slots([base + NORMED], [base + RESULT])?;
                            kernels.encoder_elementwise_f32(
                                ElementwiseShape::new(h)?,
                                0,
                                1.0,
                                MetalView::new(input, last, width_bytes)?,
                                MetalView::new(input, last, width_bytes)?,
                                MetalViewMut::new(into, index * width_bytes, width_bytes)?,
                            )
                        })?;
                    }
                }
                if output == 2 {
                    product(
                        base + HALF,
                        &half_ready,
                        true,
                        kernels,
                        &mut batch,
                        arena,
                        self.weights_base,
                        self.plan.head,
                        narrow(lengths.len(), "inputs")?,
                        narrow(self.vocabulary(), "vocabulary")?,
                        base + RESULT,
                        base + LOGITS,
                    )?;
                }
            }
            batch.finish()?;
            crate::device::profile_report(&format!("encoder pass of {rows} rows"));
            let values: Vec<f32> = set[base + if output == 2 { LOGITS } else { RESULT }]
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            if output == 2 {
                let vocabulary = self.vocabulary();
                Ok(selected
                    .iter()
                    .enumerate()
                    .map(|(index, ids)| {
                        ids.iter()
                            .map(|id| values[index * vocabulary + *id as usize])
                            .collect()
                    })
                    .collect())
            } else {
                Ok(values
                    .chunks(self.hidden())
                    .take(lengths.len())
                    .map(<[f32]>::to_vec)
                    .collect())
            }
        })();
        self.buffers = set;
        result
    }
}

fn narrow_kernel(n: usize) -> Result<u32, MetalError> {
    u32::try_from(n).map_err(|_| MetalError::InvalidShape {
        kernel: "encoder",
        reason: "dimension exceeds u32".to_owned(),
    })
}

#[allow(clippy::too_many_arguments)]
fn product<'a>(
    half: usize,
    half_ready: &HalfCopy,
    convert: bool,
    kernels: &'a KernelSet,
    batch: &mut MetalBatch<'a>,
    arena: &ArenaView<'a>,
    weights_base: usize,
    plane: Plane,
    tokens: u32,
    rows: u32,
    input: usize,
    output: usize,
) -> AppleResult<()> {
    product_with(
        half,
        half_ready,
        (convert, false),
        kernels,
        batch,
        arena,
        weights_base,
        plane,
        tokens,
        rows,
        input,
        output,
    )
}

/// [`product`] with `(convert, given)`: `given` says the half copy of the input was just written by
/// the dispatch before (a norm or an activation that makes it in its own pass), so no conversion
/// is encoded and the product is ordered after it.
#[allow(clippy::too_many_arguments)]
fn product_with<'a>(
    half: usize,
    half_ready: &HalfCopy,
    (convert, given): (bool, bool),
    kernels: &'a KernelSet,
    batch: &mut MetalBatch<'a>,
    arena: &ArenaView<'a>,
    weights_base: usize,
    plane: Plane,
    tokens: u32,
    rows: u32,
    input: usize,
    output: usize,
) -> AppleResult<()> {
    let weights = arena.view(
        weights_base + usize::try_from(plane.offset).map_err(|_| AppleRefusal::OutOfRange)?,
        plane.bytes,
    )?;
    let format = format_of(plane.kind)?;
    let columns = narrow(plane.columns, "plane columns")?;
    let shift = plane.group_shift;
    // A pass of more than one row reads a half copy of its input on the matrix units. The product
    // that starts a group sharing an input makes the copy and waits for it; the others read it
    // beside each other.
    if convert {
        half_ready.set(given);
    }
    // A pass of fewer rows than a prompt tile reads each plane once through the decode product, a
    // longer one (a long input, or several short ones packed past that many rows) through the
    // prompt product. Both sum in one order
    // (`the_prompt_product_and_the_decode_tile_sum_in_one_order`), so a row's answer does not
    // depend on which of them ran.
    let limit = if matches!(format, crate::shape::BlockFormat::Affine(_)) {
        ENCODER_AFFINE_DECODE_MAX_TOKENS
    } else {
        ENCODER_DECODE_MAX_TOKENS
    };
    let decode = tokens < limit && kernels.nax_decode_serves(format, columns);
    if decode || kernels.mpp_encoder_serves(format, tokens, columns) {
        let shape = GemmShape::new(format, tokens, rows, columns)?.with_group_shift(shift)?;
        let decode_shape = GemvShape::new(format, rows, columns)?.with_group_shift(shift)?;
        let mut ordered = convert;
        if !half_ready.get() {
            batch.encode(move |set| {
                let ([source], [copy]) = set.slots([input], [half])?;
                kernels.convert_f16(tokens * columns, source, copy)
            })?;
            half_ready.set(true);
            ordered = true;
        }
        macro_rules! run {
            () => {
                move |set| {
                    let ([copy], [output]) = set.slots([half], [output])?;
                    if decode {
                        kernels.gemv_nax_decode(decode_shape, tokens, weights, copy, output)
                    } else {
                        kernels.gemm_mpp_f16(shape, weights, copy, output)
                    }
                }
            };
        }
        if ordered {
            batch.encode(run!())?;
        } else {
            batch.encode_unordered(run!())?;
        }
        return Ok(());
    }
    Err(KernelSet::product_refusal(format, columns).into())
}

#[allow(clippy::too_many_arguments)]
fn norm<'a>(
    kernels: &'a KernelSet,
    vectors: &'a MetalBuffer,
    batch: &mut MetalBatch<'a>,
    rows: u32,
    width: u32,
    epsilon: f32,
    offset: u64,
    input: usize,
    output: usize,
) -> AppleResult<()> {
    norm_in_group(
        kernels, vectors, batch, true, rows, width, epsilon, offset, input, output,
    )
}

/// [`norm`] of one of a group of independent dispatches: the first of the group is `ordered` after
/// what came before it, the others run beside it.
#[allow(clippy::too_many_arguments)]
fn norm_in_group<'a>(
    kernels: &'a KernelSet,
    vectors: &'a MetalBuffer,
    batch: &mut MetalBatch<'a>,
    ordered: bool,
    rows: u32,
    width: u32,
    epsilon: f32,
    offset: u64,
    input: usize,
    output: usize,
) -> AppleResult<()> {
    let weights = vector_view(vectors, offset, width as usize)?;
    macro_rules! run {
        () => {
            move |set| {
                let ([input], [output]) = set.slots([input], [output])?;
                kernels.rms_norm_f32(
                    RmsNormShape::new(rows, width, epsilon)?,
                    input,
                    weights,
                    output,
                )
            }
        };
    }
    if ordered {
        batch.encode(run!())?;
    } else {
        batch.encode_unordered(run!())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn element<'a>(
    kernels: &'a KernelSet,
    batch: &mut MetalBatch<'a>,
    values: u32,
    mode: u32,
    scale: f32,
    left: usize,
    right: usize,
    output: usize,
) -> AppleResult<()> {
    batch.encode(move |set| {
        let ([left, right], [output]) = set.slots([left, right], [output])?;
        kernels.encoder_elementwise_f32(
            ElementwiseShape::new(values)?,
            mode,
            scale,
            left,
            right,
            output,
        )
    })?;
    Ok(())
}

fn add<'a>(
    kernels: &'a KernelSet,
    batch: &mut MetalBatch<'a>,
    values: u32,
    left: usize,
    right: usize,
    output: usize,
) -> AppleResult<()> {
    batch.encode(move |set| {
        let ([left, right], [output]) = set.slots([left, right], [output])?;
        kernels.residual_add_f32(ElementwiseShape::new(values)?, left, right, output)
    })?;
    Ok(())
}

/// [`norm`] that also makes the half copy a product reads (`half`), in the same pass.
#[allow(clippy::too_many_arguments)]
fn norm_half<'a>(
    kernels: &'a KernelSet,
    vectors: &'a MetalBuffer,
    batch: &mut MetalBatch<'a>,
    rows: u32,
    width: u32,
    epsilon: f32,
    offset: u64,
    input: usize,
    output: usize,
    half: usize,
) -> AppleResult<()> {
    let weights = vector_view(vectors, offset, width as usize)?;
    batch.encode(move |set| {
        let ([input], [output, copy]) = set.slots([input], [output, half])?;
        kernels.rms_norm_f16_f32(
            RmsNormShape::new(rows, width, epsilon)?,
            input,
            weights,
            output,
            copy,
        )
    })?;
    Ok(())
}

/// A sub-layer's norm, the residual add onto `hidden` (into `sum`) and, with `next` (the offset of
/// the norm that follows), that norm's result in `output` with its half copy in `half`: one pass
/// for what [`norm`], [`add`] and [`norm`] give in turn.
#[allow(clippy::too_many_arguments)]
fn norm_add_norm<'a>(
    kernels: &'a KernelSet,
    vectors: &'a MetalBuffer,
    batch: &mut MetalBatch<'a>,
    rows: u32,
    width: u32,
    epsilon: f32,
    (offset, next, scale, sum_half): (u64, Option<u64>, f32, bool),
    (input, hidden, sum): (usize, usize, usize),
    (output, half): (usize, usize),
) -> AppleResult<()> {
    let weights = vector_view(vectors, offset, width as usize)?;
    let next_weights = vector_view(vectors, next.unwrap_or(offset), width as usize)?;
    batch.encode(move |set| {
        let ([input, left], [sum, output, copy]) =
            set.slots([input, hidden], [sum, output, half])?;
        kernels.norm_add_norm_f32(
            RmsNormShape::new(rows, width, epsilon)?,
            input,
            weights,
            left,
            sum,
            next_weights,
            (
                if next.is_some() {
                    NormChain::Next
                } else if sum_half {
                    NormChain::SumHalf
                } else {
                    NormChain::Sum
                },
                scale,
            ),
            output,
            copy,
        )
    })?;
    Ok(())
}
