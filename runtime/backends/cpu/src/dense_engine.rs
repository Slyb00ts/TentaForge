// =============================================================================
// File: dense_engine.rs
// Description: The CPU's dense decoder: a Bielik-shaped model read from its verified resident arena, a persistent fp16 key and value cache a seat, and a step that prefills a chunk or decodes a token and answers the logits row of the last token.
// Example: let row = program.step(&weights, &mut seat, &tokens, first_position, true)?;
// =============================================================================

//! **What a step is.** For `n` tokens at positions `first .. first + n` of one seat: the embedding
//! rows, then for every layer the attention norm, the query, key and value products, the adjacent-pair
//! rotary over every head of the query and the key, the append of the key and the value to the seat's
//! cache as half-precision, causal grouped-query attention over the cache, the output product and the
//! residual, the feed-forward norm, the gate and up products, the gated SiLU, the down product and the
//! residual; then, for the last token only, the output norm and the head. The operations and their
//! order are the independent reference's (`tenta_reference::bielik`); the products are
//! [`crate::dense_kernels`]'s, whose reduction order does not depend on the number of tokens, so a
//! token's logits are the same bits in a single step, in a batch and in a verify pass.

use crate::dense_kernels::{
    Quant, dequantize_row, f16_bits, gated_silu, product, read_out, rms_norm, rotary_angles,
    rotary_frequencies, rotate, shared,
};
use crate::encoder_int::{Activations, Compute, IntFormat, Job, PlaneGeometry, product_group};
use crate::encoder_kernels::LeaseCapped;
use crate::hybrid_step::Attend;
use crate::kv_arena::{CpuKvArenas, KvRecord, KvView, Reading, Side, Writing};
use crate::kv_stream::{Group, PartSource, PartTask, PassStream};
use std::io;
use std::sync::atomic::{AtomicU32, Ordering};
use tenta_cpu_simd::{Isa, WorkerPool};
use tenta_execution_artifact::ResidentMetadata;
use tenta_schedule::dense::{DensePlan, dense_plan};
use tenta_schedule::plane::{Kind, Plane};

/// The tokens a step takes through its layers at once; a longer prompt chunk is cut.
pub(crate) const MAX_STEP_TOKENS: usize = 256;

/// Gemma 4's text decoder (profile kind 16): a program of this engine with its own wave (ADR-0016 amendment of
/// 2026-12-02, the CPU oracle).
#[path = "gemma4_engine.rs"]
pub(crate) mod gemma4;

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// A weight plane: where it is in the weights arena and how it is read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaneRef {
    quant: Quant,
    offset: usize,
    rows: usize,
    columns: usize,
    /// What the integer product reads of the plane.
    geometry: PlaneGeometry,
}

impl PlaneRef {
    /// The integer format of the plane (its activations are quantised for it).
    fn format(&self) -> IntFormat {
        match self.quant {
            Quant::Q4K => IntFormat::Q4,
            _ => IntFormat::Q6,
        }
    }
}

impl PlaneRef {
    fn of(plane: &Plane) -> io::Result<Self> {
        let quant = match plane.kind {
            Kind::Q4 => Quant::Q4K,
            Kind::Q6 => Quant::Q6K,
            other => {
                return Err(invalid(format!(
                    "the dense CPU engine has no {other:?} product"
                )));
            }
        };
        // a dense plane is row after row: the rows are not interleaved
        if plane.group_shift != 0
            || plane.bytes != plane.rows * quant.row_bytes(plane.columns)
            || plane.block_bytes != quant.block_bytes()
        {
            return Err(invalid("a dense plane is row-major blocks of its encoding"));
        }
        Ok(Self {
            quant,
            offset: usize::try_from(plane.offset).map_err(|_| invalid("a plane offset"))?,
            rows: plane.rows,
            columns: plane.columns,
            geometry: PlaneGeometry {
                encoding: match quant {
                    Quant::Q4K => 3,
                    _ => 4,
                },
                rows: plane.rows,
                padding: 0,
                columns: plane.columns,
                block_bytes: plane.block_bytes,
                length: plane.bytes as u64,
                offset: plane.offset,
            },
        })
    }

    fn bytes<'a>(&self, arena: &'a [u8]) -> io::Result<&'a [u8]> {
        let length = self.rows * self.quant.row_bytes(self.columns);
        arena
            .get(self.offset..self.offset + length)
            .ok_or_else(|| invalid("a plane lies outside the weights arena"))
    }
}

#[derive(Debug)]
struct Layer {
    query: PlaneRef,
    key: PlaneRef,
    value: PlaneRef,
    output: PlaneRef,
    gate: PlaneRef,
    up: PlaneRef,
    down: PlaneRef,
    attention_norm: Vec<f32>,
    feed_forward_norm: Vec<f32>,
}

/// A dense model's program: its planes, norms and constants, read from its manifest and constants.
#[derive(Debug)]
pub(crate) struct DenseProgram {
    layers: Vec<Layer>,
    /// The layers of the key/value pool: every layer of a Bielik-shaped model, the owning layers of a Gemma 4 one.
    kv_layers: usize,
    head: PlaneRef,
    output_norm: Vec<f32>,
    /// **The words no row answers** (ABI 85): set to negative infinity in every logits row a call writes.
    suppressed: Vec<u32>,
    embedding_offset: usize,
    embedding_row_bytes: usize,
    pub(crate) vocabulary: usize,
    pub(crate) hidden: usize,
    feed_forward: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_elements: usize,
    epsilon: f32,
    frequencies: Vec<f32>,
    isa: Isa,
    /// The product the planes are read by: the exact `f32` one or the integer one (activations quantised to Q8).
    pub(crate) compute: Compute,
    /// **The scores and sums of a row group attended part by part in memory** (`kv_stream::attend_parts` over
    /// [`crate::kv_stream::InPlaceParts`]): one buffer a load, a pass at a time, sized for the window and charged at
    /// the seal ([`Self::hold_parts`]); empty where no window of the load reaches the threshold.
    pub(crate) parts: std::sync::Mutex<Vec<f32>>,
    /// The key bytes of a row's context from which a seat's rows read it in parts
    /// ([`crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES`]; a test sets it to compare the two roads' bits).
    pub(crate) parts_from: usize,
    /// **A Gemma 4 program's layers and wave** ([`gemma4`]); `None` for a Bielik-shaped model.
    pub(crate) gemma4: Option<Box<gemma4::Gemma4Body>>,
    /// **The planes' weights each rounded once to half** for the oracle's declared half operands
    /// (`gemma4_oracle::model_logits` names them for a draw in that arithmetic): owned by the program, so they go with
    /// it; `None` everywhere else.
    #[cfg(feature = "drift-control")]
    pub(crate) halved: Option<HalvedPlanes>,
}

/// One seat's work in a call: `tokens` at positions `first ..` of `seat`, and the logits row of the last token when `logits` is named.
pub(crate) struct DenseRun<'a> {
    pub(crate) seat: &'a mut DenseSeat,
    pub(crate) tokens: &'a [u32],
    pub(crate) first: usize,
    pub(crate) logits: Option<&'a mut [f32]>,
}

/// **`out` as rows of `row_len`, cut into whole-row pieces on the pool** when there are enough rows to be worth it (a prompt wave; a decode step of a few rows runs on the caller):
/// `body(first_row, piece)` fills a piece. Every row is computed from its own inputs alone, so the bits are the serial loop's whatever the cut.
fn over_rows(out: &mut [f32], row_len: usize, body: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let rows = out.len() / row_len.max(1);
    if rows < 32 {
        body(0, out);
        return;
    }
    let per = rows
        .div_ceil(tenta_cpu_simd::pool::MAX_PARTICIPANTS * 2)
        .max(1);
    let elements = out.len();
    let pieces: Vec<std::sync::Mutex<&mut [f32]>> = out
        .chunks_mut(per * row_len)
        .map(std::sync::Mutex::new)
        .collect();
    let mut lease = WorkerPool::global()
        .lease_for(elements.saturating_mul(crate::encoder_kernels::ELEMENT_MACS));
    lease.run(pieces.len(), &|index| {
        let mut piece = pieces[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        body(index * per, &mut piece);
    });
}

/// The part of one run a wave carries: `len` of its tokens from its `start`.
struct Segment {
    run: usize,
    start: usize,
    len: usize,
}

/// A seat's persistent state: its record of the load's key/value pool (ADR-0069 B3: the
/// half-precision keys and values of every layer, in blocks of sixteen positions) and how many
/// positions they hold.
#[derive(Debug)]
pub(crate) struct DenseSeat {
    kv: KvRecord,
    capacity: usize,
    pub(crate) held: usize,
}

impl DenseSeat {
    /// **Every byte of the seat zeroed and no position held** (a spare record handed to another seat, ADR-0069 step 4):
    /// the blocks its row holds now; a row with a block on the disk tier is refused by name
    /// ([`crate::kv_arena::KvRecord::zero`]).
    ///
    /// # Errors
    /// As [`crate::kv_arena::KvRecord::zero`].
    pub(crate) fn zero(&mut self) -> io::Result<()> {
        self.held = 0;
        self.kv.zero()
    }

    /// The bytes of the seat's key and value caches: its record's blocks in every arena.
    pub(crate) fn cache_bytes(&self) -> u64 {
        self.kv.bytes()
    }

    /// The positions the seat holds.
    pub(crate) const fn positions(&self) -> usize {
        self.held
    }

    /// The seat's key/value record (its growth, `seat_lifecycle::grow_claimed`).
    pub(crate) const fn kv_mut(&mut self) -> &mut KvRecord {
        &mut self.kv
    }

    /// The seat's key/value record.
    pub(crate) const fn kv(&self) -> &KvRecord {
        &self.kv
    }

    /// Cuts the seat back to `positions` (a position the cache never held is a refusal).
    pub(crate) fn truncate(&mut self, positions: usize) -> io::Result<()> {
        if positions > self.held {
            return Err(invalid("a seat cannot be truncated beyond what it holds"));
        }
        self.held = positions;
        Ok(())
    }
}

/// **The suppressed words out of `row`** (ABI 85, `decisions/ADR-0013-amendment-2026-12-17-suppressed-tokens.md`): each
/// named element set to negative infinity, a NaN kept (so a row with no number still picks no token), an id past the row
/// ignored.
pub(crate) fn suppress_words(row: &mut [f32], ids: &[u32]) {
    for id in ids {
        if let Some(value) = row.get_mut(*id as usize)
            && !value.is_nan()
        {
            *value = f32::NEG_INFINITY;
        }
    }
}

impl DenseProgram {
    /// **The words no row of this program answers** (ABI 85), from the snapshot's shape.
    pub(crate) fn set_suppressed(&mut self, ids: &[u32]) {
        self.suppressed = ids.to_vec();
    }

    /// The program of a dense manifest.
    pub(crate) fn new(metadata: &ResidentMetadata, constants: &[u8]) -> io::Result<Self> {
        if metadata.gemma4.is_some() {
            return Self::gemma4(metadata, constants);
        }
        let plan: DensePlan = dense_plan(metadata, constants, |kind| match kind {
            Kind::Q4 => 144,
            Kind::Q6 => 210,
            _ => 0,
        })?;
        Self::from_plan(plan)
    }

    /// The program of a dense plan.
    pub(crate) fn from_plan(plan: DensePlan) -> io::Result<Self> {
        let hidden = plan.shape.hidden;
        let query_heads = plan.shape.query_heads;
        if query_heads == 0 || !hidden.is_multiple_of(query_heads) {
            return Err(invalid("the query heads do not divide the width"));
        }
        let head_dim = hidden / query_heads;
        let kv_elements = plan.shape.kv_elements;
        if !kv_elements.is_multiple_of(head_dim) || !head_dim.is_multiple_of(2) {
            return Err(invalid(
                "the key-value width is not a whole number of heads",
            ));
        }
        let mut layers = Vec::with_capacity(plan.layers.len());
        for layer in &plan.layers {
            let built = Layer {
                query: PlaneRef::of(&layer.query)?,
                key: PlaneRef::of(&layer.key)?,
                value: PlaneRef::of(&layer.value)?,
                output: PlaneRef::of(&layer.output)?,
                gate: PlaneRef::of(&layer.gate)?,
                up: PlaneRef::of(&layer.up)?,
                down: PlaneRef::of(&layer.down)?,
                attention_norm: layer.attention_norm.clone(),
                feed_forward_norm: layer.feed_forward_norm.clone(),
            };
            let shapes_agree = built.query.rows == hidden
                && built.query.columns == hidden
                && built.key.rows == kv_elements
                && built.value.rows == kv_elements
                && built.key.columns == hidden
                && built.value.columns == hidden
                && built.output.rows == hidden
                && built.output.columns == hidden
                && built.gate.rows == plan.feed_forward
                && built.up.rows == plan.feed_forward
                && built.gate.columns == hidden
                && built.up.columns == hidden
                && built.down.rows == hidden
                && built.down.columns == plan.feed_forward
                && built.attention_norm.len() == hidden
                && built.feed_forward_norm.len() == hidden;
            if !shapes_agree {
                return Err(invalid("a layer's planes disagree with the declared shape"));
            }
            layers.push(built);
        }
        let head = PlaneRef::of(&plan.head)?;
        if head.columns != hidden
            || head.rows != plan.vocabulary
            || plan.output_norm.len() != hidden
        {
            return Err(invalid("the head disagrees with the declared shape"));
        }
        Ok(Self {
            kv_layers: layers.len(),
            layers,
            head,
            output_norm: plan.output_norm,
            embedding_offset: usize::try_from(plan.embedding_offset)
                .map_err(|_| invalid("embedding offset"))?,
            embedding_row_bytes: plan.embedding_row_bytes,
            vocabulary: plan.vocabulary,
            hidden,
            feed_forward: plan.feed_forward,
            query_heads,
            kv_heads: kv_elements / head_dim,
            head_dim,
            kv_elements,
            epsilon: plan.rms_epsilon,
            frequencies: rotary_frequencies(head_dim, plan.rope_frequency_base),
            isa: Isa::detect(),
            // the program built here is exact (the contract's, what the engine tests read); the load's plan decides the mode a served decoder runs in, the integer one by default (`dense_resident::seal`)
            compute: Compute::Exact,
            parts: std::sync::Mutex::new(Vec::new()),
            suppressed: Vec::new(),
            parts_from: crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES,
            gemma4: None,
            #[cfg(feature = "drift-control")]
            halved: None,
        })
    }

    /// What the load's parts scratch is sized by ([`Self::parts`]).
    pub(crate) const fn parts_widths(&self) -> crate::hybrid_engine::PartsWidths {
        crate::hybrid_engine::PartsWidths {
            query_heads: self.query_heads,
            head_dim: self.head_dim,
            row_bytes: self.kv_elements * 2,
        }
    }

    /// **Makes the load's parts scratch** for a window of `positions` (the seal, once): allocated and touched whole,
    /// so no pass grows it. Nothing where the load reads no context in parts (`hybrid_engine::reads_in_parts`: its
    /// plan names the disk tier, `tiered`, or a row of the window reaches the in-memory threshold).
    ///
    /// # Errors
    /// A scratch the allocator refuses or a figure past a word.
    pub(crate) fn hold_parts(&self, positions: usize, tiered: bool) -> io::Result<()> {
        let widths = self.parts_widths();
        if !crate::hybrid_engine::reads_in_parts(widths, positions, tiered) {
            return Ok(());
        }
        let elements = crate::hybrid_engine::parts_elements(widths, positions)
            .ok_or_else(|| invalid("the parts scratch is past a word"))?;
        let mut held = Vec::new();
        held.try_reserve_exact(elements)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error.to_string()))?;
        held.resize(elements, 0.0_f32);
        *self
            .parts
            .lock()
            .map_err(|_| invalid("the parts scratch is poisoned"))? = held;
        Ok(())
    }

    /// Layers of the key/value pool: every layer of a Bielik-shaped model, the owning layers of a Gemma 4 one.
    pub(crate) fn layers(&self) -> usize {
        self.kv_layers
    }

    /// Key-and-value elements one position of one layer holds.
    pub(crate) const fn kv_elements(&self) -> usize {
        self.kv_elements
    }

    /// **Every plane and the embedding lie inside a weights arena of `weights_len` bytes** (checked at the seal, so a step never reads outside it).
    pub(crate) fn admit_arena(&self, weights_len: usize) -> io::Result<()> {
        // a Gemma 4 program reads its planes, its word table and its tied head through its body alone, each in the
        // encoding the file stores it (an MLX release's affine table is no `Q6_K` row), so the body answers for them
        if let Some(body) = &self.gemma4 {
            return body.admit_arena(weights_len);
        }
        let arena = |offset: usize, length: usize| {
            offset
                .checked_add(length)
                .is_some_and(|end| end <= weights_len)
        };
        let mut planes = vec![self.head];
        for layer in &self.layers {
            planes.extend([
                layer.query,
                layer.key,
                layer.value,
                layer.output,
                layer.gate,
                layer.up,
                layer.down,
            ]);
        }
        if planes.iter().any(|plane| {
            !arena(
                plane.offset,
                plane.rows * plane.quant.row_bytes(plane.columns),
            )
        }) || !arena(
            self.embedding_offset,
            self.vocabulary * self.embedding_row_bytes,
        ) {
            return Err(invalid("a plane lies outside the weights arena"));
        }
        Ok(())
    }

    /// The bytes the program holds beside the weights arena: the norm vectors and the rotary frequencies.
    pub(crate) fn copied_bytes(&self) -> u64 {
        let floats = self.output_norm.len()
            + self.frequencies.len()
            + self
                .layers
                .iter()
                .map(|layer| layer.attention_norm.len() + layer.feed_forward_norm.len())
                .sum::<usize>();
        (floats * 4) as u64 + self.gemma4.as_ref().map_or(0, |body| body.copied_bytes())
    }

    /// A seat with room for `capacity` positions, its key/value pool its own (one record).
    pub(crate) fn seat(&self, capacity: usize) -> io::Result<DenseSeat> {
        self.seat_in(&self.kv_pool(capacity, 1)?)
    }

    /// **The key/value pool of `ids` seats of `capacity` positions** over every layer (ADR-0069
    /// B3), nothing backed.
    pub(crate) fn kv_pool(
        &self,
        capacity: usize,
        ids: usize,
    ) -> io::Result<std::sync::Arc<CpuKvArenas>> {
        capacity
            .checked_mul(self.kv_elements)
            .ok_or_else(|| invalid("a seat's window overflows"))?;
        CpuKvArenas::new(self.kv_layers, self.kv_elements, capacity, ids)
    }

    /// A seat whose caches are a record of `pool` (its whole window of blocks).
    pub(crate) fn seat_in(&self, pool: &std::sync::Arc<CpuKvArenas>) -> io::Result<DenseSeat> {
        if pool.layers() != self.kv_layers || pool.row() != self.kv_elements {
            return Err(invalid("a key/value pool of another program"));
        }
        self.seat_of(pool.record()?)
    }

    /// **A seat over the key/value record `kv`** of a pool of this program, mapped through any of its window's
    /// positions (a seat grows block by block before the step that reaches past them, `seat_lifecycle::grow_claimed`).
    pub(crate) fn seat_of(&self, kv: KvRecord) -> io::Result<DenseSeat> {
        if kv.pool().layers() != self.kv_layers || kv.pool().row() != self.kv_elements {
            return Err(invalid(
                "a seat's record is a key/value pool of this program",
            ));
        }
        Ok(DenseSeat {
            capacity: kv.pool().capacity(),
            kv,
            held: 0,
        })
    }

    /// The `f32` row of one token of the embedding table.
    fn embed(&self, weights: &[u8], token: usize, out: &mut [f32]) -> io::Result<()> {
        if token >= self.vocabulary {
            return Err(invalid("a token outside the vocabulary"));
        }
        let start = self.embedding_offset + token * self.embedding_row_bytes;
        let row = weights
            .get(start..start + self.embedding_row_bytes)
            .ok_or_else(|| invalid("an embedding row outside the weights arena"))?;
        dequantize_row(Quant::Q4K, row, out);
        Ok(())
    }

    /// One product of `plane` with `tokens` activation rows into `out` (token-major).
    fn project(
        &self,
        weights: &[u8],
        plane: &PlaneRef,
        activations: &[f32],
        tokens: usize,
        out: &mut Vec<f32>,
        scratch: &[AtomicU32],
    ) -> io::Result<()> {
        // the oracle's declared arithmetic (`gemma4_oracle::model_logits_drawn`): every weight the half holds, the
        // dequantised value rounded once to half (a GPU folds `d·sc·q − dmin·m` into its half operand)
        #[cfg(feature = "drift-control")]
        if crate::gemma4_oracle::declared_half_operands() && plane.quant != Quant::F16 {
            let halves = self
                .halved
                .as_ref()
                .ok_or_else(|| {
                    invalid("the declared half operands read the program's halved planes")
                })?
                .plane(weights, plane)?;
            product(
                self.isa,
                Quant::F16,
                halves.as_slice(),
                plane.rows,
                plane.columns,
                activations,
                tokens,
                scratch,
            );
            out.resize(tokens * plane.rows, 0.0);
            read_out(&scratch[..tokens * plane.rows], out);
            return Ok(());
        }
        product(
            self.isa,
            plane.quant,
            plane.bytes(weights)?,
            plane.rows,
            plane.columns,
            activations,
            tokens,
            scratch,
        );
        out.resize(tokens * plane.rows, 0.0);
        read_out(&scratch[..tokens * plane.rows], out);
        Ok(())
    }

    /// **Every run of a call admitted before any moves**: a run starts where its seat's cache ends, fits the seat's window, names tokens inside the vocabulary and
    /// a logits row one vocabulary wide, and its seat can be read (each seat's row read again first where a spill or a fill
    /// changed it, one atomic load a seat where none did; a seat with blocks on the disk tier streams them through its
    /// pool's stream window, ADR-0069 B3 step 3, and is refused by name where its pool has none).
    pub(crate) fn admit_runs(&self, runs: &mut [DenseRun<'_>]) -> io::Result<()> {
        for run in runs.iter_mut() {
            run.seat.kv.refresh()?;
        }
        for run in runs.iter() {
            if !run.seat.kv.steps() {
                return Err(invalid(
                    "a seat with blocks on the key/value disk tier and no stream window steps once they are filled back",
                ));
            }
            if run.tokens.is_empty() {
                return Err(invalid("a step carries at least one token"));
            }
            if run.first != run.seat.held {
                return Err(invalid("a step starts where the seat's cache ends"));
            }
            if run.first + run.tokens.len() > run.seat.capacity {
                return Err(invalid("a step past the seat's reserved positions"));
            }
            // **a step reaches only what the seat's record maps** (its growth ran before the step): a reach past it is
            // the pool manager's fault, by name, never a shortage
            let reach = run.first + run.tokens.len();
            if reach > run.seat.kv.mapped() {
                return Err(invalid(format!(
                    "the pool manager's fault: a step reaches position {reach} and the seat's record maps {}",
                    run.seat.kv.mapped()
                )));
            }
            if run
                .tokens
                .iter()
                .any(|token| *token as usize >= self.vocabulary)
            {
                return Err(invalid("a token outside the vocabulary"));
            }
            if run
                .logits
                .as_ref()
                .is_some_and(|row| row.len() != self.vocabulary)
            {
                return Err(invalid("a logits row is one vocabulary wide"));
            }
        }
        Ok(())
    }

    /// **The runs of a call, all seats' tokens through the layers together**: the rows of every
    /// run (up to [`MAX_STEP_TOKENS`] at a time, in run order) go through each product as one
    /// matrix, so a plane is read once for all of them, while the rotary angles, the cache appends
    /// and attention stay each row's own (its seat, its position). A row's bits are those of the
    /// seat's own step whatever the other runs are: the products' reduction order does not depend
    /// on the number of rows, and attention is per seat and per head.
    pub(crate) fn step_runs(&self, weights: &[u8], runs: &mut [DenseRun<'_>]) -> io::Result<()> {
        let mut done = vec![0_usize; runs.len()];
        loop {
            let mut budget = MAX_STEP_TOKENS;
            let mut wave = Vec::new();
            for (index, run) in runs.iter().enumerate() {
                let left = run.tokens.len() - done[index];
                if left == 0 || budget == 0 {
                    continue;
                }
                let take = left.min(budget);
                wave.push(Segment {
                    run: index,
                    start: done[index],
                    len: take,
                });
                budget -= take;
            }
            if wave.is_empty() {
                // every row written, the suppressed words out of it (ABI 85)
                for run in runs.iter_mut() {
                    if let Some(row) = run.logits.as_deref_mut() {
                        suppress_words(row, &self.suppressed);
                    }
                }
                return Ok(());
            }
            self.wave(weights, runs, &wave)?;
            for segment in &wave {
                done[segment.run] += segment.len;
            }
        }
    }

    /// **Several planes against one input as one step**: `input` is `count` rows of the planes' common width; the answers go to `outs`, token-major. In the integer mode the input is
    /// quantised once for all of them and the products run as the tasks of one pool step.
    fn products(
        &self,
        weights: &[u8],
        planes: &[&PlaneRef],
        input: &[f32],
        count: usize,
        outs: &mut [&mut Vec<f32>],
        scratch: &[AtomicU32],
    ) -> io::Result<()> {
        if self.compute == Compute::Exact {
            // the oracle's declared arithmetic (`gemma4_oracle::model_logits_drawn`): every product's activations once
            // in half (and its weights, `Self::project`)
            #[cfg(feature = "drift-control")]
            let halved: Vec<f32>;
            #[cfg(feature = "drift-control")]
            let input = if crate::gemma4_oracle::declared_half_operands() {
                halved = input
                    .iter()
                    .map(|value| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*value)))
                    .collect();
                halved.as_slice()
            } else {
                input
            };
            for (plane, out) in planes.iter().zip(outs.iter_mut()) {
                self.project(weights, plane, input, count, out, scratch)?;
            }
            return Ok(());
        }
        let columns = planes[0].columns;
        // the rows are quantised once for each format class the planes of this step read (a step mixes `Q4_K` and `Q6_K` planes at most)
        let mut quantised: Vec<(IntFormat, Activations)> = Vec::with_capacity(2);
        for plane in planes {
            let format = plane.format();
            if !quantised
                .iter()
                .any(|(held, _)| held.layout() == format.layout())
            {
                quantised.push((
                    format,
                    Activations::quantise(input, count, columns, format)?,
                ));
            }
        }
        for (plane, out) in planes.iter().zip(outs.iter_mut()) {
            out.clear();
            out.resize(count * plane.rows, 0.0);
        }
        let mut jobs = Vec::with_capacity(planes.len());
        for (plane, out) in planes.iter().zip(outs.iter_mut()) {
            let activations = quantised
                .iter()
                .find(|(held, _)| held.layout() == plane.format().layout())
                .map(|(_, activations)| activations)
                .ok_or_else(|| invalid("a plane's activations were not quantised"))?;
            jobs.push(Job::over(
                &plane.geometry,
                weights,
                0,
                plane.rows,
                activations,
                out.as_mut_slice(),
                None,
            )?);
        }
        product_group(&jobs)
    }

    /// Runs `tokens` at positions `first_position ..` of `seat`, appending their keys and values to
    /// its cache. With `logits` the logits row of the last token is answered; without it the pass
    /// only extends the cache (a prompt chunk that is not the last).
    pub(crate) fn step(
        &self,
        weights: &[u8],
        seat: &mut DenseSeat,
        tokens: &[u32],
        first_position: usize,
        logits: Option<&mut [f32]>,
    ) -> io::Result<()> {
        let mut runs = [DenseRun {
            seat,
            tokens,
            first: first_position,
            logits,
        }];
        self.admit_runs(&mut runs)?;
        self.step_runs(weights, &mut runs)
    }

    /// One wave: the segments' rows (at most [`MAX_STEP_TOKENS`] in all) through every layer.
    #[allow(clippy::too_many_lines)]
    fn wave(&self, weights: &[u8], runs: &mut [DenseRun<'_>], wave: &[Segment]) -> io::Result<()> {
        if let Some(body) = &self.gemma4 {
            return body.wave(self, weights, runs, wave);
        }
        let hidden = self.hidden;
        let count: usize = wave.iter().map(|segment| segment.len).sum();
        // each row: its run, its absolute position
        let mut rows = Vec::with_capacity(count);
        for segment in wave {
            let first = runs[segment.run].first + segment.start;
            for offset in 0..segment.len {
                rows.push((segment.run, first + offset));
            }
        }
        let mut state = vec![0.0_f32; count * hidden];
        let mut at = 0;
        for segment in wave {
            let tokens = &runs[segment.run].tokens[segment.start..segment.start + segment.len];
            for token in tokens {
                self.embed(
                    weights,
                    *token as usize,
                    &mut state[at * hidden..(at + 1) * hidden],
                )?;
                at += 1;
            }
        }
        let widest = hidden.max(self.feed_forward).max(self.kv_elements);
        let scratch = shared(count * widest);
        let mut normed = vec![0.0_f32; count * hidden];
        let (mut query, mut key, mut value) = (Vec::new(), Vec::new(), Vec::new());
        let (mut projected, mut gate, mut up) = (Vec::new(), Vec::new(), Vec::new());
        let mut activated = vec![0.0_f32; count * self.feed_forward];
        // a seat with blocks on the disk tier streams them (ADR-0069 B3 step 3); a card-only wave builds nothing
        let stream = if runs.iter().any(|run| run.seat.kv.on_tier()) {
            let records: Vec<&KvRecord> = runs.iter().map(|run| &run.seat.kv).collect();
            PassStream::of(&records, &rows)?
        } else {
            None
        };
        let half = self.head_dim / 2;
        let mut cosines = vec![0.0_f32; count * half];
        let mut sines = vec![0.0_f32; count * half];
        for (row, (_, position)) in rows.iter().enumerate() {
            rotary_angles(
                &self.frequencies,
                *position as u32,
                &mut cosines[row * half..(row + 1) * half],
                &mut sines[row * half..(row + 1) * half],
            );
        }
        for (ordinal, layer) in self.layers.iter().enumerate() {
            over_rows(&mut normed, hidden, &|first, piece| {
                for (row, to) in piece.chunks_exact_mut(hidden).enumerate() {
                    let from = &state[(first + row) * hidden..(first + row + 1) * hidden];
                    rms_norm(from, &layer.attention_norm, self.epsilon, to);
                }
            });
            #[cfg(feature = "drift-control")]
            flip_drawn(&mut normed);
            self.products(
                weights,
                &[&layer.query, &layer.key, &layer.value],
                &normed,
                count,
                &mut [&mut query, &mut key, &mut value],
                &scratch,
            )?;
            for row in 0..count {
                let angles = row * half..(row + 1) * half;
                rotate(
                    &mut query[row * hidden..(row + 1) * hidden],
                    &cosines[angles.clone()],
                    &sines[angles.clone()],
                );
                rotate(
                    &mut key[row * self.kv_elements..(row + 1) * self.kv_elements],
                    &cosines[angles.clone()],
                    &sines[angles],
                );
            }
            // append the keys and values, rounded to half precision, at their positions: position
            // `p` of a seat in its block `p / 16`, row `p % 16`
            {
                // each run's positions this wave writes (a run has at most one segment a wave)
                let mut written: Vec<std::ops::Range<usize>> = vec![0..0; runs.len()];
                for segment in wave {
                    let first = runs[segment.run].first + segment.start;
                    written[segment.run] = first..first + segment.len;
                }
                let writes: Vec<(&KvRecord, std::ops::Range<usize>)> = runs
                    .iter()
                    .zip(written)
                    .map(|(run, positions)| (&run.seat.kv, positions))
                    .collect();
                let mut writing = Writing::of(&writes)?;
                let mut blocks = writing.blocks_mut(&writes, ordinal)?;
                let kv = self.kv_elements;
                for (row, (run, position)) in rows.iter().enumerate() {
                    let blocks = &mut blocks[*run];
                    for (side, from) in [(Side::Keys, &key), (Side::Values, &value)] {
                        let target = blocks
                            .position(side, *position, kv)
                            .ok_or_else(|| invalid("a row past the blocks its wave writes"))?;
                        for (target, from) in target.iter_mut().zip(&from[row * kv..(row + 1) * kv])
                        {
                            *target = f16_bits(*from);
                        }
                    }
                }
            }
            let seats: Vec<&DenseSeat> = runs.iter().map(|run| &*run.seat).collect();
            let attended = match &stream {
                None => self.attention(&query, &seats, &rows, ordinal)?,
                Some(stream) => self.attention_streamed(&query, &seats, &rows, ordinal, stream)?,
            };
            self.products(
                weights,
                &[&layer.output],
                &attended,
                count,
                &mut [&mut projected],
                &scratch,
            )?;
            for (to, from) in state.iter_mut().zip(&projected) {
                *to += *from;
            }
            over_rows(&mut normed, hidden, &|first, piece| {
                for (row, to) in piece.chunks_exact_mut(hidden).enumerate() {
                    let from = &state[(first + row) * hidden..(first + row + 1) * hidden];
                    rms_norm(from, &layer.feed_forward_norm, self.epsilon, to);
                }
            });
            #[cfg(feature = "drift-control")]
            flip_drawn(&mut normed);
            self.products(
                weights,
                &[&layer.gate, &layer.up],
                &normed,
                count,
                &mut [&mut gate, &mut up],
                &scratch,
            )?;
            over_rows(&mut activated, self.feed_forward, &|first, piece| {
                let at = first * self.feed_forward;
                gated_silu(
                    &gate[at..at + piece.len()],
                    &up[at..at + piece.len()],
                    piece,
                );
            });
            self.products(
                weights,
                &[&layer.down],
                &activated,
                count,
                &mut [&mut projected],
                &scratch,
            )?;
            for (to, from) in state.iter_mut().zip(&projected) {
                *to += *from;
            }
        }
        // the logits of every run whose last token is in this wave and which asks for them: their
        // last rows through the output norm and the head as one product
        let mut deciding = Vec::new();
        let mut end = 0;
        for segment in wave {
            end += segment.len;
            let run = &runs[segment.run];
            if segment.start + segment.len == run.tokens.len() && run.logits.is_some() {
                deciding.push((segment.run, end - 1));
            }
        }
        if !deciding.is_empty() {
            let mut finals = vec![0.0_f32; deciding.len() * hidden];
            for ((_, row), to) in deciding.iter().zip(finals.chunks_exact_mut(hidden)) {
                rms_norm(
                    &state[row * hidden..(row + 1) * hidden],
                    &self.output_norm,
                    self.epsilon,
                    to,
                );
            }
            #[cfg(feature = "drift-control")]
            flip_drawn(&mut finals);
            let head_scratch = shared(deciding.len() * self.head.rows);
            let mut all = Vec::new();
            self.products(
                weights,
                &[&self.head],
                &finals,
                deciding.len(),
                &mut [&mut all],
                &head_scratch,
            )?;
            for ((run, _), row) in deciding.iter().zip(all.chunks_exact(self.head.rows)) {
                if let Some(target) = runs[*run].logits.as_deref_mut() {
                    target.copy_from_slice(row);
                }
            }
        }
        for segment in wave {
            let run = &mut runs[segment.run];
            run.seat.held = run.first + segment.start + segment.len;
        }
        Ok(())
    }

    /// Grouped-query attention of every row of a wave over its own seat's cache, read through the
    /// seat's blocks.
    fn attention(
        &self,
        query: &[f32],
        seats: &[&DenseSeat],
        rows: &[(usize, usize)],
        ordinal: usize,
    ) -> io::Result<Vec<f32>> {
        let reading = Reading::of(seats.iter().map(|seat| &seat.kv))?;
        let blocks = seats
            .iter()
            .map(|seat| {
                Ok((
                    reading.runs(&seat.kv, ordinal, Side::Keys)?,
                    reading.runs(&seat.kv, ordinal, Side::Values)?,
                ))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let caches: Vec<(KvView<'_>, KvView<'_>)> = blocks
            .iter()
            .map(|(keys, values)| {
                (
                    KvView {
                        runs: keys,
                        row: self.kv_elements,
                    },
                    KvView {
                        runs: values,
                        row: self.kv_elements,
                    },
                )
            })
            .collect();
        self.attend_in_memory(query, &caches, rows)
    }

    /// **[`Self::attend`] of a wave whose caches are in memory, a long context read in parts**: a seat's run of
    /// [`crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS`] rows or more whose longest context holds
    /// [`Self::parts_from`] bytes of key rows shares one pass over that context, a part at a time and a group of
    /// [`crate::kv_tier::CPU_PART_ROWS`] rows at a time ([`crate::kv_stream::attend_parts`] over
    /// [`crate::kv_stream::InPlaceParts`]; the hybrid's rule and its measured threshold,
    /// `evidence/TF-P02-104/cpu-attention-in-parts-20261124.md`); every other row keeps the task a row head, the wave's
    /// together. A function of the row's own context and its own seat's rows, never of the batch; both roads answer
    /// the same bits.
    fn attend_in_memory(
        &self,
        query: &[f32],
        caches: &[(KvView<'_>, KvView<'_>)],
        rows: &[(usize, usize)],
    ) -> io::Result<Vec<f32>> {
        let hidden = self.hidden;
        let row_bytes = self.kv_elements * 2;
        // each seat's run of rows of the wave, and whether it reads in parts
        let mut runs: Vec<(std::ops::Range<usize>, bool)> = Vec::new();
        let mut start = 0;
        while start < rows.len() {
            let end = start
                + rows[start..]
                    .iter()
                    .take_while(|row| row.0 == rows[start].0)
                    .count();
            let longest = rows[start..end]
                .iter()
                .map(|row| row.1 + 1)
                .max()
                .unwrap_or(1);
            let parts = end - start >= crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS
                && longest.saturating_mul(row_bytes) >= self.parts_from;
            runs.push((start..end, parts));
            start = end;
        }
        if runs.iter().all(|(_, parts)| !parts) {
            return self.attend(query, caches, rows);
        }
        #[cfg(feature = "drift-control")]
        refuse_parts_under_declared_half()?;
        let mut out = vec![0.0_f32; rows.len() * hidden];
        // the rows that keep the task a row head, the wave's together
        let wide: Vec<usize> = runs
            .iter()
            .filter(|(_, parts)| !parts)
            .flat_map(|(run, _)| run.clone())
            .collect();
        if !wide.is_empty() {
            let mut gathered = Vec::with_capacity(wide.len() * hidden);
            for &row in &wide {
                gathered.extend_from_slice(&query[row * hidden..(row + 1) * hidden]);
            }
            let own: Vec<(usize, usize)> = wide.iter().map(|&row| rows[row]).collect();
            let attended = self.attend(&gathered, caches, &own)?;
            for (at, &row) in wide.iter().enumerate() {
                out[row * hidden..(row + 1) * hidden]
                    .copy_from_slice(&attended[at * hidden..(at + 1) * hidden]);
            }
        }
        let group = self.query_heads / self.kv_heads;
        let heads = self.query_heads;
        let scale = (self.head_dim as f32).sqrt().recip();
        let mut held = self
            .parts
            .lock()
            .map_err(|_| invalid("the parts scratch is poisoned"))?;
        for (run, _) in runs.iter().filter(|(_, parts)| *parts) {
            let cache = rows[run.start].0;
            for first in run.clone().step_by(crate::kv_tier::CPU_PART_ROWS as usize) {
                let end = (first + crate::kv_tier::CPU_PART_ROWS as usize).min(run.end);
                let tasks: Vec<PartTask<'_>> = (first..end)
                    .flat_map(|at| (0..heads).map(move |head| (at, head)))
                    .map(|(at, head)| {
                        let base = at * hidden + head * self.head_dim;
                        PartTask {
                            query: &query[base..base + self.head_dim],
                            gate: None,
                            offset: (head / group) * self.head_dim,
                            context: rows[at].1 + 1,
                        }
                    })
                    .collect();
                let context = tasks.iter().map(|task| task.context).max().unwrap_or(1);
                let mut lease = WorkerPool::global().lease_for_rows(
                    tasks
                        .len()
                        .saturating_mul(context)
                        .saturating_mul(self.head_dim)
                        .saturating_mul(2),
                    end - first,
                );
                crate::kv_stream::attend_parts(
                    &crate::kv_stream::InPlaceParts {
                        keys: caches[cache].0,
                        values: caches[cache].1,
                        positions: crate::hybrid_engine::IN_PLACE_PART_POSITIONS,
                        context,
                    },
                    self.isa,
                    scale,
                    context,
                    &tasks,
                    &mut held,
                    &mut |count, task| lease.run(count, task),
                    &mut |task, values| {
                        let (at, head) = (first + task / heads, task % heads);
                        let base = at * hidden + head * self.head_dim;
                        out[base..base + self.head_dim].copy_from_slice(values);
                    },
                )?;
            }
        }
        Ok(out)
    }

    /// **[`Self::attention`] of a wave whose seats stream blocks from the disk tier** (ADR-0069 B3 step 3): the shared
    /// plan's rounds in order, each round's tier blocks of the layer staged into the stream window and its rows attended
    /// over runs that read a card block in place and a tier block in the window; a seat past the window attended part
    /// by part ([`crate::kv_stream::attend_parts`]). Every row is the bits of the same row read in place.
    fn attention_streamed(
        &self,
        query: &[f32],
        seats: &[&DenseSeat],
        rows: &[(usize, usize)],
        ordinal: usize,
        stream: &PassStream,
    ) -> io::Result<Vec<f32>> {
        #[cfg(feature = "drift-control")]
        refuse_parts_under_declared_half()?;
        let records: Vec<&KvRecord> = seats.iter().map(|seat| &seat.kv).collect();
        let reading = Reading::of(records.iter().copied())?;
        let hidden = self.hidden;
        let mut out = vec![0.0_f32; rows.len() * hidden];
        let row = self.kv_elements;
        for group in stream.groups() {
            match group {
                Group::Whole(at) => {
                    let round = stream.round(*at)?;
                    stream.stage(round, ordinal, &[Side::Keys, Side::Values])?;
                    let window = stream.pool().window_read();
                    let members = stream.records_of(round);
                    let blocks = members
                        .iter()
                        .map(|&member| {
                            let runs = |side| {
                                stream.runs(
                                    &reading, &window, round, &records, member, rows, ordinal, side,
                                )
                            };
                            Ok((runs(Side::Keys)?, runs(Side::Values)?))
                        })
                        .collect::<io::Result<Vec<_>>>()?;
                    let caches: Vec<(KvView<'_>, KvView<'_>)> = blocks
                        .iter()
                        .map(|(keys, values)| {
                            (KvView { runs: keys, row }, KvView { runs: values, row })
                        })
                        .collect();
                    let (first, end) = (round.rows.0 as usize, round.rows.1 as usize);
                    let own = rows
                        .get(first..end)
                        .ok_or_else(|| invalid("a round past the wave's rows"))?
                        .iter()
                        .map(|(run, position)| {
                            members
                                .iter()
                                .position(|member| member == run)
                                .map(|at| (at, *position))
                                .ok_or_else(|| invalid("a round's row of a seat not in it"))
                        })
                        .collect::<io::Result<Vec<_>>>()?;
                    let attended =
                        self.attend(&query[first * hidden..end * hidden], &caches, &own)?;
                    out[first * hidden..end * hidden].copy_from_slice(&attended);
                }
                Group::Parts(parts) => {
                    let round = stream.round(parts.start)?;
                    let (first, end) = (round.rows.0 as usize, round.rows.1 as usize);
                    let record = rows
                        .get(first)
                        .map(|(run, _)| *run)
                        .ok_or_else(|| invalid("a round past the wave's rows"))?;
                    let group = self.query_heads / self.kv_heads;
                    let tasks: Vec<PartTask<'_>> = (first..end)
                        .flat_map(|at| (0..self.query_heads).map(move |head| (at, head)))
                        .map(|(at, head)| {
                            let base = at * hidden + head * self.head_dim;
                            PartTask {
                                query: &query[base..base + self.head_dim],
                                gate: None,
                                offset: (head / group) * self.head_dim,
                                context: rows[at].1 + 1,
                            }
                        })
                        .collect();
                    let longest = tasks.iter().map(|task| task.context).max().unwrap_or(1);
                    let mut lease = WorkerPool::global().lease_for_rows(
                        tasks
                            .len()
                            .saturating_mul(longest)
                            .saturating_mul(self.head_dim)
                            .saturating_mul(2),
                        end - first,
                    );
                    let capacity = seats.get(record).map_or(longest, |seat| seat.capacity);
                    let heads = self.query_heads;
                    crate::kv_stream::attend_parts(
                        &crate::kv_stream::WindowParts {
                            from: &PartSource {
                                stream,
                                reading: &reading,
                                records: &records,
                                record,
                                rows,
                                layer: ordinal,
                            },
                            parts: parts.clone(),
                            row,
                        },
                        self.isa,
                        (self.head_dim as f32).sqrt().recip(),
                        capacity,
                        &tasks,
                        // (the load's held scratch, priced and made at the seal: no pass allocates it)
                        &mut *self
                            .parts
                            .lock()
                            .map_err(|_| invalid("the parts scratch is poisoned"))?,
                        &mut |count, task| lease.run(count, task),
                        &mut |task, values| {
                            let (at, head) = (first + task / heads, task % heads);
                            let base = at * hidden + head * self.head_dim;
                            out[base..base + self.head_dim].copy_from_slice(values);
                        },
                    )?;
                }
            }
        }
        Ok(out)
    }

    /// **The attention of `rows`** (each its cache in `caches` and its position) over their caches' views: every row,
    /// every head, the scores through the sixteen lanes and the fixed tree, the values summed in ascending position.
    fn attend(
        &self,
        query: &[f32],
        caches: &[(KvView<'_>, KvView<'_>)],
        rows: &[(usize, usize)],
    ) -> io::Result<Vec<f32>> {
        let hidden = self.hidden;
        let out = shared(rows.len() * hidden);
        let group = self.query_heads / self.kv_heads;
        let scale = (self.head_dim as f32).sqrt().recip();
        // the multiply-adds of the scores and the weighted values: every row, every head, the longest context, twice the head's width
        let longest = rows.iter().map(|row| row.1 + 1).max().unwrap_or(1);
        // the oracle's declared arithmetic (`gemma4_oracle::model_logits_drawn`): the query once in half before its
        // scores, the weights once in half before they weigh the values (the parts roads refuse a drawn run,
        // `refuse_parts_under_declared_half`)
        #[cfg(feature = "drift-control")]
        let declared = crate::gemma4_oracle::declared_attention_in_half();
        #[cfg(not(feature = "drift-control"))]
        let declared = false;
        let halved_query: Vec<f32>;
        let query = if declared {
            halved_query = query
                .iter()
                .map(|value| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*value)))
                .collect();
            halved_query.as_slice()
        } else {
            query
        };
        let mut lease = WorkerPool::global().lease_for_rows(
            rows.len()
                .saturating_mul(self.query_heads)
                .saturating_mul(longest)
                .saturating_mul(self.head_dim)
                .saturating_mul(2),
            rows.len(),
        );
        // a task is one row, all its heads: the score and value buffers are made once for the row (a buffer a head made on the heap, from twelve threads, cost more than the
        // head's arithmetic)
        lease.run(rows.len() * self.query_heads, &|task| {
            let (row, head) = (task / self.query_heads, task % self.query_heads);
            let (run, position) = rows[row];
            let context = position + 1;
            let q = &query
                [row * hidden + head * self.head_dim..row * hidden + (head + 1) * self.head_dim];
            let mut scores = vec![0.0_f32; context];
            let mut result = vec![0.0_f32; self.head_dim];
            // the scores through the sixteen lanes and the fixed tree, the softmax's exponentials in the contract's `exp`, the values summed in ascending position
            // (the hybrid's attention, a head with no output gate)
            self.isa.dispatch(Attend {
                query: q,
                gate: None,
                keys: caches[run].0,
                values: caches[run].1,
                offset: (head / group) * self.head_dim,
                context,
                scale,
                infinite_score_is_nan: false,
                weights_in_half: declared,
                scores: &mut scores,
                accumulator: &mut result,
            });
            for (element, value) in result.iter().enumerate() {
                out[row * hidden + head * self.head_dim + element]
                    .store(value.to_bits(), Ordering::Relaxed);
            }
        });
        let mut plain = vec![0.0_f32; rows.len() * hidden];
        read_out(&out, &mut plain);
        Ok(plain)
    }
}

/// **The planes' dequantised weights each rounded once to half** (the oracle's declared half operands), as `f16` bytes
/// row-major: a plane computed once, at its first product, and kept while the program that owns this lives. One
/// program reads one arena, so a plane is named by where it lies in it and what it is.
#[cfg(feature = "drift-control")]
#[derive(Default)]
pub(crate) struct HalvedPlanes {
    planes: std::sync::Mutex<HalvedKeys>,
}

#[cfg(feature = "drift-control")]
impl std::fmt::Debug for HalvedPlanes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kept = self.planes.lock().map_or(0, |planes| planes.len());
        formatter
            .debug_struct("HalvedPlanes")
            .field("kept", &kept)
            .finish()
    }
}

/// A plane's offset, bytes, rows, columns and encoding (its discriminant), and its halves.
#[cfg(feature = "drift-control")]
type HalvedKeys =
    std::collections::HashMap<(usize, usize, usize, usize, u8), std::sync::Arc<Vec<u8>>>;

#[cfg(feature = "drift-control")]
impl HalvedPlanes {
    /// `plane`'s halves: computed under the lock at its first product (dequantised and rounded on the pool's rows), then
    /// the kept bytes.
    fn plane(&self, weights: &[u8], plane: &PlaneRef) -> io::Result<std::sync::Arc<Vec<u8>>> {
        let bytes = plane.bytes(weights)?;
        let key = (
            plane.offset,
            bytes.len(),
            plane.rows,
            plane.columns,
            plane.quant as u8,
        );
        let mut planes = self
            .planes
            .lock()
            .map_err(|_| invalid("the halved planes' lock"))?;
        if let Some(kept) = planes.get(&key) {
            return Ok(kept.clone());
        }
        let row_bytes = bytes.len() / plane.rows.max(1);
        let mut values = vec![0.0_f32; plane.rows * plane.columns];
        over_rows(&mut values, plane.columns, &|first, piece| {
            for (row, to) in piece.chunks_exact_mut(plane.columns).enumerate() {
                let at = (first + row) * row_bytes;
                dequantize_row(plane.quant, &bytes[at..at + row_bytes], to);
                // rounded on the pool's rows: the value the half holds, back in `f32` (exact in the conversion below)
                for value in to.iter_mut() {
                    *value = tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*value));
                }
            }
        });
        let mut halves = Vec::with_capacity(values.len() * 2);
        for value in &values {
            halves.extend_from_slice(&tenta_quant::f32_to_fp16(*value).to_le_bytes());
        }
        let halves = std::sync::Arc::new(halves);
        planes.insert(key, halves.clone());
        Ok(halves)
    }
}

/// **The parts roads draw no declared half attention**: they read the context part by part without rounding the query
/// and the weights, so a drawn run that would take one is refused rather than answered in the exact attention.
#[cfg(feature = "drift-control")]
fn refuse_parts_under_declared_half() -> io::Result<()> {
    if crate::gemma4_oracle::declared_attention_in_half() {
        return Err(invalid(
            "the declared half attention is drawn on the row-head road only, never in parts",
        ));
    }
    Ok(())
}

/// **The drift control's fault on a norm's answer** (`gemma4_oracle::NORM_LAST_BIT_FLIPPED`): the last bit of the values
/// the stepping thread's pattern picks, the dense body's attention, feed-forward and final norms as Gemma 4's.
#[cfg(feature = "drift-control")]
fn flip_drawn(values: &mut [f32]) {
    if let Some(pattern) = crate::gemma4_oracle::NORM_LAST_BIT_FLIPPED.get() {
        crate::gemma4_oracle::flip_last_bits(values, pattern);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The suppressed words leave no pick** (ABI 85, ADR-0013 amendment of 2026-12-17): a row whose only number is a
    /// suppressed word's picks nothing (no candidate, greedy or sampled), a row of nothing but NaN still names no token,
    /// an id past the row is ignored, and every other element keeps its bits.
    ///
    /// **Mutation.** Overwrite a NaN, or skip the mask: this fails.
    #[test]
    fn the_suppressed_words_leave_no_pick() {
        use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};
        let mut row = vec![f32::NEG_INFINITY; 16];
        row[5] = 3.5;
        suppress_words(&mut row, &[5, 40]);
        assert!(row.iter().all(|value| *value == f32::NEG_INFINITY));
        assert_eq!(GreedyPickRepr::of_row(&row).candidates, 0);
        let params = SamplingParamsRepr {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            soft_cap: 0.0,
            seed: 7,
            position: 0,
        };
        assert_eq!(SampledPickRepr::of_row(&row, &params).candidates, 0);
        let mut nan = vec![f32::NAN; 16];
        suppress_words(&mut nan, &[5]);
        assert!(nan.iter().all(|value| value.is_nan()));
        assert_eq!(
            GreedyPickRepr::of_row(&nan).token,
            GreedyPickRepr::NONE_TOKEN
        );
        let mut kept: Vec<f32> = (0..16).map(|index| index as f32 - 4.0).collect();
        let before = kept.clone();
        suppress_words(&mut kept, &[15, 3]);
        assert_eq!(GreedyPickRepr::of_row(&kept).token, 14);
        for (index, (after, was)) in kept.iter().zip(&before).enumerate() {
            if index != 15 && index != 3 {
                assert_eq!(after.to_bits(), was.to_bits());
            }
        }
    }
    use tenta_reference::bielik::{BielikShape, rank_logits, whole_model_logits};
    use tenta_reference::gguf::ReferenceGguf;

    /// The synthetic prompt of the frozen record: position `index` carries token `1 + index mod 4096`.
    fn prompt(count: usize) -> Vec<u32> {
        (0..count).map(|index| 1 + (index % 4_096) as u32).collect()
    }

    /// A dense plan over a Bielik GGUF's own tensors, laid out in an arena the way a manifest does
    /// for the dense profile (every plane row-major, back to back).
    fn plan_of(model: &ReferenceGguf, shape: &BielikShape) -> (DensePlan, Vec<u8>) {
        let mut arena: Vec<u8> = Vec::new();
        let mut place = |name: &str, kind: Kind| -> Plane {
            let tensor = model.tensor(name).expect("a tensor");
            let (rows, columns) = (
                tensor.rows().expect("rows"),
                tensor.columns().expect("columns"),
            );
            let bytes = model.read_rows(tensor, 0, rows).expect("rows of bytes");
            let offset = arena.len() as u64;
            arena.extend_from_slice(&bytes);
            Plane {
                offset,
                scales: 0,
                rows,
                groups: rows.div_ceil(32),
                columns,
                kind,
                bytes: bytes.len(),
                block_bytes: if kind == Kind::Q4 { 144 } else { 210 },
                group_shift: 0,
                tensor_scale: 1.0,
            }
        };
        let vector = |name: &str| -> Vec<f32> {
            let tensor = model.tensor(name).expect("a norm");
            let bytes = model.read_rows(tensor, 0, 1).expect("norm bytes");
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        // a layer's plane is Q4_K unless the file promotes it to Q6_K (`attn_v`, `ffn_down`)
        let kind_of = |name: &str| -> Kind {
            use tenta_reference::gguf::ReferenceQuantization as Q;
            match model.tensor(name).expect("a tensor").quantization {
                Q::Q4K => Kind::Q4,
                Q::Q6K => Kind::Q6,
                other => panic!("{name} is {other:?}"),
            }
        };
        let embedding = place("token_embd.weight", Kind::Q4);
        let mut layers = Vec::new();
        for layer in 0..shape.layers {
            let name = |role: &str| format!("blk.{layer}.{role}.weight");
            let mut plane = |role: &str| {
                let full = name(role);
                let kind = kind_of(&full);
                place(&full, kind)
            };
            layers.push(tenta_schedule::dense::LayerPlan {
                query: plane("attn_q"),
                key: plane("attn_k"),
                value: plane("attn_v"),
                output: plane("attn_output"),
                gate: plane("ffn_gate"),
                up: plane("ffn_up"),
                down: plane("ffn_down"),
                attention_norm: vector(&name("attn_norm")),
                feed_forward_norm: vector(&name("ffn_norm")),
            });
        }
        let head = place("output.weight", Kind::Q6);
        let plan = DensePlan {
            layers,
            head,
            output_norm: vector("output_norm.weight"),
            embedding_offset: embedding.offset,
            embedding_row_bytes: embedding.columns / 256 * 144,
            vocabulary: shape.vocabulary,
            layer_count: shape.layers,
            feed_forward: shape.feed_forward,
            arena_bytes: arena.len() as u64,
            shape: tenta_schedule::dense::ProgramShape {
                query_heads: shape.heads,
                hidden: shape.hidden,
                kv_elements: shape.kv_heads * shape.head_dim,
            },
            rms_epsilon: shape.epsilon,
            rope_frequency_base: shape.rope_base,
            arena_sources: Vec::new(),
        };
        (plan, arena)
    }

    fn argmax(row: &[f32]) -> usize {
        row.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (index, value)| {
                if *value > best.1 {
                    (index, *value)
                } else {
                    best
                }
            })
            .0
    }

    /// A small deterministic dense program with random finite planes: two layers, 256 wide, two
    /// query heads over one key-value head of 128, 512 in the feed-forward, 300 tokens.
    fn synthetic() -> (DenseProgram, Vec<u8>) {
        synthetic_sized(2, 256, 512, 2, 1, 300)
    }

    /// A program of `layer_count` layers, `hidden` wide, `feed_forward` in the feed-forward, `query_heads` query heads over `kv_groups` key-value heads of `hidden / query_heads`, and `vocabulary` tokens.
    fn synthetic_sized(
        layer_count: usize,
        hidden: usize,
        feed_forward: usize,
        query_heads: usize,
        kv_groups: usize,
        vocabulary: usize,
    ) -> (DenseProgram, Vec<u8>) {
        let state = std::cell::Cell::new(0x9e37_79b9_7f4a_7c15_u64);
        let next = || {
            let mut x = state.get();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state.set(x);
            x
        };
        let mut arena = Vec::new();
        let block = |quant: Quant, rows: usize, columns: usize, arena: &mut Vec<u8>| {
            let offset = arena.len();
            let blocks = rows * columns / 256;
            for _ in 0..blocks {
                let size = quant.block_bytes();
                let start = arena.len();
                arena.extend((0..size).map(|_| (next() >> 24) as u8));
                match quant {
                    Quant::Q4K => {
                        arena[start..start + 2].copy_from_slice(&f16_bits(0.02).to_le_bytes());
                        arena[start + 2..start + 4].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                    }
                    _ => arena[start + 208..start + 210]
                        .copy_from_slice(&f16_bits(0.02).to_le_bytes()),
                }
            }
            PlaneRef {
                quant,
                offset,
                rows,
                columns,
                geometry: PlaneGeometry {
                    encoding: if quant == Quant::Q4K { 3 } else { 4 },
                    rows,
                    padding: 0,
                    columns,
                    block_bytes: quant.block_bytes(),
                    length: (blocks * quant.block_bytes()) as u64,
                    offset: offset as u64,
                },
            }
        };
        let kv = kv_groups * (hidden / query_heads);
        let mut layers = Vec::new();
        for _ in 0..layer_count {
            let norm = |next: &dyn Fn() -> u64, n: usize| -> Vec<f32> {
                (0..n)
                    .map(|_| 0.5 + (next() % 1000) as f32 / 1000.0)
                    .collect()
            };
            layers.push(Layer {
                query: block(Quant::Q4K, hidden, hidden, &mut arena),
                key: block(Quant::Q4K, kv, hidden, &mut arena),
                value: block(Quant::Q4K, kv, hidden, &mut arena),
                output: block(Quant::Q4K, hidden, hidden, &mut arena),
                gate: block(Quant::Q4K, feed_forward, hidden, &mut arena),
                up: block(Quant::Q4K, feed_forward, hidden, &mut arena),
                down: block(Quant::Q4K, hidden, feed_forward, &mut arena),
                attention_norm: norm(&next, hidden),
                feed_forward_norm: norm(&next, hidden),
            });
        }
        let embedding_offset = arena.len();
        block(Quant::Q4K, vocabulary, hidden, &mut arena);
        let head = block(Quant::Q6K, vocabulary, hidden, &mut arena);
        let program = DenseProgram {
            kv_layers: layers.len(),
            layers,
            head,
            output_norm: vec![1.0; hidden],
            embedding_offset,
            embedding_row_bytes: Quant::Q4K.row_bytes(hidden),
            vocabulary,
            hidden,
            feed_forward,
            query_heads,
            kv_heads: kv_groups,
            head_dim: hidden / query_heads,
            kv_elements: kv,
            epsilon: 1.0e-5,
            frequencies: rotary_frequencies(hidden / query_heads, 1_000_000.0),
            isa: Isa::detect(),
            compute: Compute::Exact,
            parts: std::sync::Mutex::new(Vec::new()),
            suppressed: Vec::new(),
            parts_from: crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES,
            gemma4: None,
            #[cfg(feature = "drift-control")]
            halved: None,
        };
        program.admit_arena(arena.len()).expect("inside the arena");
        (program, arena)
    }

    fn bits(row: &[f32]) -> Vec<u32> {
        row.iter().map(|value| value.to_bits()).collect()
    }

    /// **A seat's rows are the same bits alone, inside a batch with other seats, and whatever its
    /// prompt's chunking** (the one-path rule, permanent): two seats of different lengths, each
    /// prefilled and decoded alone, then the same two through shared calls (prefill chunks of
    /// different widths together, decode rows together), and one of them with its prompt cut in
    /// two.
    ///
    /// **Mutation caught:** state shared between seats (a cache, a scratch row), a row whose value
    /// depends on the other rows of the call, a chunk boundary that changes the attention order.
    #[test]
    fn a_dense_seats_rows_are_the_same_bits_alone_in_a_batch_and_chunked() {
        for compute in [Compute::Exact, Compute::Int] {
            alone_in_a_batch_and_chunked(compute);
        }
    }

    fn alone_in_a_batch_and_chunked(compute: Compute) {
        let (mut program, arena) = synthetic();
        program.compute = compute;
        let prompts: [&[u32]; 2] = [&[3, 17, 5, 201, 9], &[250, 1, 1, 8, 63, 64, 65]];
        let decodes: [&[u32]; 2] = [&[44, 7, 120], &[2, 99, 280]];
        let width = program.vocabulary;
        // alone
        let mut alone = Vec::new();
        for (prompt, decode) in prompts.iter().zip(decodes) {
            let mut seat = program.seat(32).expect("a seat");
            let mut rows = vec![0.0_f32; width];
            program
                .step(&arena, &mut seat, prompt, 0, Some(&mut rows))
                .expect("prefill");
            let mut got = vec![bits(&rows)];
            for token in decode {
                let at = seat.positions();
                program
                    .step(&arena, &mut seat, &[*token], at, Some(&mut rows))
                    .expect("decode");
                got.push(bits(&rows));
            }
            alone.push(got);
        }
        // together: both prefills in one call, then the decode rows of both in one call each
        let mut seats = [
            program.seat(32).expect("a seat"),
            program.seat(32).expect("a seat"),
        ];
        let mut together = [Vec::new(), Vec::new()];
        let mut rows = [vec![0.0_f32; width], vec![0.0_f32; width]];
        {
            let [a, b] = &mut seats;
            let [ra, rb] = &mut rows;
            let mut runs = [
                DenseRun {
                    seat: a,
                    tokens: prompts[0],
                    first: 0,
                    logits: Some(ra),
                },
                DenseRun {
                    seat: b,
                    tokens: prompts[1],
                    first: 0,
                    logits: Some(rb),
                },
            ];
            program.admit_runs(&mut runs).expect("admitted");
            program.step_runs(&arena, &mut runs).expect("prefill");
        }
        together[0].push(bits(&rows[0]));
        together[1].push(bits(&rows[1]));
        for (first, second) in decodes[0].iter().zip(decodes[1]) {
            let [a, b] = &mut seats;
            let [ra, rb] = &mut rows;
            let (firsts, tokens) = ([a.positions(), b.positions()], [[*first], [*second]]);
            let mut runs = [
                DenseRun {
                    seat: a,
                    tokens: &tokens[0],
                    first: firsts[0],
                    logits: Some(ra),
                },
                DenseRun {
                    seat: b,
                    tokens: &tokens[1],
                    first: firsts[1],
                    logits: Some(rb),
                },
            ];
            program.step_runs(&arena, &mut runs).expect("decode");
            together[0].push(bits(&rows[0]));
            together[1].push(bits(&rows[1]));
        }
        assert_eq!(alone[0], together[0], "seat 0 alone against in a batch");
        assert_eq!(alone[1], together[1], "seat 1 alone against in a batch");
        // chunked: the second prompt cut after three tokens gives the same last row
        let mut seat = program.seat(32).expect("a seat");
        let mut row = vec![0.0_f32; width];
        program
            .step(&arena, &mut seat, &prompts[1][..3], 0, None)
            .expect("first chunk");
        program
            .step(&arena, &mut seat, &prompts[1][3..], 3, Some(&mut row))
            .expect("second chunk");
        assert_eq!(bits(&row), alone[1][0], "a prompt in two chunks");
    }

    /// **A dense seat's rows read in parts in memory answer the bits of the row-head road, at every ISA level and both
    /// products** (the CPU's long context in memory, 2026-11-25): a seat prefills 600 positions (three waves, past one
    /// part of [`crate::hybrid_engine::IN_PLACE_PART_POSITIONS`], so a row's context crosses parts), then steps a
    /// 40-token chunk (two row groups) beside a short seat's nine tokens in one call, and six decode tokens (a run of
    /// one row, below [`crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS`]: always a task a row head). With the threshold
    /// at zero (every run of eight rows or more in parts), between the two seats' contexts (the long seat in parts and
    /// the short one a task a row head, one wave on both roads) and past every context (no run in parts), every logits
    /// row is the same bits.
    ///
    /// **Mutation caught:** a group's task written to another row's cells, a query head scored over another key head's
    /// columns, a row-head row of a mixed wave gathered or scattered at another row, a later part's sums started again.
    #[test]
    fn a_dense_seats_rows_read_in_parts_in_memory_answer_the_row_head_roads_bits() {
        use tenta_cpu_simd::SimdLevel;
        let (mut program, arena) = synthetic_sized(2, 256, 512, 4, 2, 300);
        let window = 720;
        const { assert!(600 > crate::hybrid_engine::IN_PLACE_PART_POSITIONS) };
        const { assert!(9 >= crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS) };
        let tokens = |seed: usize, count: usize| -> Vec<u32> {
            (0..count)
                .map(|at| ((at * 37 + seed * 101) % 300) as u32)
                .collect()
        };
        let (prompt, chunk) = (tokens(1, 600), tokens(2, 40));
        let (other, other_chunk) = (tokens(3, 20), tokens(4, 9));
        let row_bytes = program.kv_elements * 2;
        let width = program.vocabulary;
        for compute in [Compute::Exact, Compute::Int] {
            program.compute = compute;
            for level in SimdLevel::ALL {
                let Some(isa) = Isa::detect().restricted_to(level) else {
                    continue;
                };
                program.isa = isa;
                let mut answers = Vec::new();
                for parts_from in [0, 100 * row_bytes, usize::MAX] {
                    program.parts_from = parts_from;
                    let mut seat = program.seat(window).expect("a seat");
                    let mut second = program.seat(window).expect("a seat");
                    program
                        .step(&arena, &mut seat, &prompt, 0, None)
                        .expect("a prompt");
                    program
                        .step(&arena, &mut second, &other, 0, None)
                        .expect("a prompt");
                    let (mut long_row, mut short_row) =
                        (vec![0.0_f32; width], vec![0.0_f32; width]);
                    {
                        let mut runs = [
                            DenseRun {
                                seat: &mut seat,
                                tokens: &chunk,
                                first: prompt.len(),
                                logits: Some(&mut long_row),
                            },
                            DenseRun {
                                seat: &mut second,
                                tokens: &other_chunk,
                                first: other.len(),
                                logits: Some(&mut short_row),
                            },
                        ];
                        program.admit_runs(&mut runs).expect("admitted");
                        program.step_runs(&arena, &mut runs).expect("the chunks");
                    }
                    let mut got = vec![bits(&long_row), bits(&short_row)];
                    for step in 0..6_usize {
                        let at = seat.positions();
                        let token = ((step * 31) % 300) as u32;
                        program
                            .step(&arena, &mut seat, &[token], at, Some(&mut long_row))
                            .expect("a decode token");
                        got.push(bits(&long_row));
                    }
                    answers.push(got);
                }
                assert_eq!(
                    answers[0], answers[2],
                    "{compute:?}, {level:?}: every long run in parts against a task a row head"
                );
                assert_eq!(
                    answers[1], answers[2],
                    "{compute:?}, {level:?}: the long seat in parts beside the short one"
                );
            }
        }
    }

    /// **A seat whose blocks interleave with another seat's in the arenas answers the bits of a seat whose blocks are
    /// consecutive** (ADR-0069 B3): two seats of one pool mapped a block at a time in turn (`[0, 2, 4, ..]` and
    /// `[1, 3, 5, ..]`, both through both extents) each prefill a prompt of 70 positions (four block edges), one after
    /// the other, then decode eight tokens together in one call (both seats' blocks in one wave), and every row is the
    /// bits of the same seat alone on a pool of its own, whose blocks are `0 ..` in order; at both products.
    ///
    /// **Mutation caught:** the attention reading the arena by position instead of through the seat's row, an append
    /// written at the position's place in the arena, a block of one seat handed to the other in a wave.
    #[test]
    fn a_seat_on_interleaved_blocks_answers_the_bits_of_one_on_consecutive_blocks() {
        for compute in [Compute::Exact, Compute::Int] {
            let (mut program, arena) = synthetic();
            program.compute = compute;
            let width = program.vocabulary;
            let window = 96;
            let prompt = |seat: usize| -> Vec<u32> {
                (0..70)
                    .map(|index| ((seat * 31 + index * 7) % 299) as u32 + 1)
                    .collect()
            };
            let decode = |seat: usize, step: usize| ((seat * 13 + step * 29) % 299) as u32 + 1;
            let solo: Vec<Vec<Vec<u32>>> = (0..2)
                .map(|index| {
                    let mut seat = program.seat(window).expect("a seat");
                    assert_eq!(seat.kv.blocks(), &[0, 1, 2, 3, 4, 5]);
                    let mut row = vec![0.0_f32; width];
                    program
                        .step(&arena, &mut seat, &prompt(index), 0, Some(&mut row))
                        .expect("a prompt");
                    let mut answers = vec![bits(&row)];
                    for step in 0..8 {
                        let at = seat.positions();
                        program
                            .step(
                                &arena,
                                &mut seat,
                                &[decode(index, step)],
                                at,
                                Some(&mut row),
                            )
                            .expect("a decode");
                        answers.push(bits(&row));
                    }
                    answers
                })
                .collect();
            let pool = program.kv_pool(window, 2).expect("a pool");
            let mut first = pool.record_through(16).expect("a record");
            let mut second = pool.record_through(16).expect("a record");
            for reach in (32..=window).step_by(16) {
                pool.grow(&mut first, reach).expect("grown");
                pool.grow(&mut second, reach).expect("grown");
            }
            // the table's run grain keeps each row in short runs, and the two still interleave: neither is one run, and
            // together they hold every block of the pool
            let one_run = |blocks: &[u32]| blocks.windows(2).all(|pair| pair[1] == pair[0] + 1);
            assert!(!one_run(first.blocks()) && !one_run(second.blocks()));
            let mut every: Vec<u32> = first
                .blocks()
                .iter()
                .chain(second.blocks())
                .copied()
                .collect();
            every.sort_unstable();
            assert_eq!(every, (0..12).collect::<Vec<u32>>());
            let mut seats = [
                program.seat_of(first).expect("a seat"),
                program.seat_of(second).expect("a seat"),
            ];
            let mut together: [Vec<Vec<u32>>; 2] = [Vec::new(), Vec::new()];
            for (index, seat) in seats.iter_mut().enumerate() {
                let mut row = vec![0.0_f32; width];
                program
                    .step(&arena, seat, &prompt(index), 0, Some(&mut row))
                    .expect("a prompt");
                together[index].push(bits(&row));
            }
            for step in 0..8 {
                let mut rows = vec![vec![0.0_f32; width], vec![0.0_f32; width]];
                let tokens = [[decode(0, step)], [decode(1, step)]];
                let [a, b] = &mut seats;
                let firsts = [a.positions(), b.positions()];
                let [ra, rb] = rows.as_mut_slice() else {
                    unreachable!("two rows")
                };
                let mut runs = [
                    DenseRun {
                        seat: a,
                        tokens: &tokens[0],
                        first: firsts[0],
                        logits: Some(ra),
                    },
                    DenseRun {
                        seat: b,
                        tokens: &tokens[1],
                        first: firsts[1],
                        logits: Some(rb),
                    },
                ];
                program
                    .step_runs(&arena, &mut runs)
                    .expect("a decode of both");
                together[0].push(bits(&rows[0]));
                together[1].push(bits(&rows[1]));
            }
            assert_eq!(
                seats[0].positions(),
                78,
                "the context crosses four block edges"
            );
            assert_eq!(
                together[0], solo[0],
                "{compute:?}: the seat on even blocks against alone"
            );
            assert_eq!(
                together[1], solo[1],
                "{compute:?}: the seat on odd blocks against alone"
            );
        }
    }

    /// **A row grown block by block before each step answers the bits of the row made whole, alone and beside seven
    /// other growing seats, at every SIMD level and at both products** (ADR-0069 step 4, condition (2) of the growth
    /// ruling of 2026-11-23: growth changes no kernel choice and no bit). Each seat's record starts at its first block
    /// and grows (`CpuKvArenas::grow`, the step's own road) to exactly what each step reaches: a prompt of 70 positions
    /// in chunks of 9, then eight decode steps, so a chunk crosses a block edge mid-way. Alone, the grown seat answers
    /// every row of the same seat made whole on a pool of its own; eight seats of one pool, grown in turn a step at a
    /// time (their rows interleaved in runs of one block, which the test checks), stepped as one call a round, answer
    /// every row of the seat alone. A step that reaches past what its record maps is refused by name as the pool
    /// manager's fault, nothing stepped.
    ///
    /// **Mutation caught:** a growth that maps the table's blocks without appending them to the record's row (the reach
    /// gate refuses the step); a stretch that merges blocks of one extent that are not consecutive (the interleaved rows'
    /// bits move); no reach gate (the step past the mapped blocks is not refused).
    #[test]
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)]
    fn a_row_grown_block_by_block_answers_the_bits_of_the_row_made_whole() {
        const SEATS: usize = 8;
        let window = 96;
        let prompt = |seat: usize| -> Vec<u32> {
            (0..70)
                .map(|index| ((seat * 31 + index * 7) % 299) as u32 + 1)
                .collect()
        };
        let decode = |seat: usize, step: usize| ((seat * 13 + step * 29) % 299) as u32 + 1;
        // every step of a seat: the prompt in chunks of nine, then eight single tokens
        let steps = |seat: usize| -> Vec<Vec<u32>> {
            let mut steps: Vec<Vec<u32>> = prompt(seat).chunks(9).map(<[u32]>::to_vec).collect();
            steps.extend((0..8).map(|step| vec![decode(seat, step)]));
            steps
        };
        for level in tenta_cpu_simd::SimdLevel::ALL {
            let Some(isa) = Isa::detect().restricted_to(level) else {
                continue;
            };
            for compute in [Compute::Exact, Compute::Int] {
                let (mut program, arena) = synthetic();
                program.isa = isa;
                program.compute = compute;
                let width = program.vocabulary;
                let mut row = vec![0.0_f32; width];
                // the seat made whole, alone
                let whole: Vec<Vec<Vec<u32>>> = (0..SEATS)
                    .map(|index| {
                        let mut seat = program.seat(window).expect("a seat");
                        steps(index)
                            .iter()
                            .map(|tokens| {
                                let at = seat.positions();
                                program
                                    .step(&arena, &mut seat, tokens, at, Some(&mut row))
                                    .expect("a step");
                                bits(&row)
                            })
                            .collect()
                    })
                    .collect();
                // the seat grown block by block, alone
                let pool = program.kv_pool(window, 1).expect("a pool");
                let mut seat = program
                    .seat_of(pool.record_through(16).expect("a record"))
                    .expect("a seat");
                let mut alone = Vec::new();
                for tokens in &steps(0) {
                    let at = seat.positions();
                    pool.grow(seat.kv_mut(), at + tokens.len()).expect("grown");
                    program
                        .step(&arena, &mut seat, tokens, at, Some(&mut row))
                        .expect("a step");
                    alone.push(bits(&row));
                }
                assert_eq!(alone, whole[0], "{level:?} {compute:?}: grown alone");
                // a step past what the record maps is the manager's fault, nothing stepped
                let pool = program.kv_pool(window, 1).expect("a pool");
                let mut short = program
                    .seat_of(pool.record_through(16).expect("a record"))
                    .expect("a seat");
                let refused = program
                    .step(&arena, &mut short, &prompt(0)[..20], 0, Some(&mut row))
                    .expect_err("past the mapped blocks");
                assert!(
                    refused
                        .to_string()
                        .starts_with("the pool manager's fault: "),
                    "{refused}"
                );
                assert_eq!(short.positions(), 0, "nothing stepped");
                // eight seats of one pool, grown in turn, one call a round
                let pool = program.kv_pool(window, SEATS).expect("a pool");
                let mut seats: Vec<DenseSeat> = (0..SEATS)
                    .map(|_| {
                        program
                            .seat_of(pool.record_through(16).expect("a record"))
                            .expect("a seat")
                    })
                    .collect();
                let plans: Vec<Vec<Vec<u32>>> = (0..SEATS).map(steps).collect();
                let mut together: Vec<Vec<Vec<u32>>> = vec![Vec::new(); SEATS];
                for round in 0..plans[0].len() {
                    for (index, seat) in seats.iter_mut().enumerate() {
                        let at = seat.positions();
                        pool.grow(seat.kv_mut(), at + plans[index][round].len())
                            .expect("grown");
                    }
                    let mut rows = vec![vec![0.0_f32; width]; SEATS];
                    let mut runs: Vec<DenseRun<'_>> = seats
                        .iter_mut()
                        .zip(rows.iter_mut())
                        .enumerate()
                        .map(|(index, (seat, row))| DenseRun {
                            first: seat.positions(),
                            seat,
                            tokens: &plans[index][round],
                            logits: Some(row.as_mut_slice()),
                        })
                        .collect();
                    program.admit_runs(&mut runs).expect("admitted");
                    program.step_runs(&arena, &mut runs).expect("a round");
                    for (index, row) in rows.iter().enumerate() {
                        together[index].push(bits(row));
                    }
                }
                // the rows interleave a block at a time: every row is runs of one block, across several blocks
                assert!(
                    seats.iter().all(|seat| {
                        let blocks = seat.kv().blocks();
                        blocks.len() > 4 && blocks.windows(2).all(|pair| pair[1] != pair[0] + 1)
                    }),
                    "runs of one block: {:?}",
                    seats
                        .iter()
                        .map(|seat| seat.kv().blocks().to_vec())
                        .collect::<Vec<_>>()
                );
                for (index, rows) in together.iter().enumerate() {
                    assert_eq!(
                        rows, &whole[index],
                        "{level:?} {compute:?}: seat {index} grown beside seven against made whole alone"
                    );
                }
            }
        }
    }

    /// **A seat streamed from the key/value disk tier answers the bits of the same seat on the card, whole and in parts,
    /// at every ISA level** (ADR-0069 B3 step 3): a seat of a two-seat pool prefills 70 positions, spills its first four
    /// blocks to disk slots, has the card blocks they left zeroed, and then, without a fill-back, steps a nine-token
    /// prompt chunk beside the other seat's chunk (one call, the card seat in a round of its own) and six decode tokens;
    /// every row of both seats is the bits of the same seat stepped alone on the card. A window of eight slots holds the
    /// seat's span whole; a window of two attends it in parts of two blocks, two rows a group, the keys of every part
    /// staged and scored before the values of every part. Every level the machine has, the scalar definition included.
    /// The model's own scores put nearly all their weight on the newest positions (on the card), so every layer's
    /// attention is also compared directly, with a query small enough that every position's weight counts.
    ///
    /// **Mutation caught:** a streamed block read from the card blocks the spill left (zeroed), a part's scores or sums
    /// started again instead of carried, a part's positions read twice or skipped, a round's slots read from another
    /// round's table, a level whose part kernel leaves the one loop's order.
    #[test]
    fn a_seat_streamed_from_the_disk_tier_answers_its_card_bits_whole_and_in_parts() {
        let prompt: Vec<u32> = (0..70)
            .map(|index| ((index * 7) % 299) as u32 + 1)
            .collect();
        let chunk: Vec<u32> = (0..9)
            .map(|index| ((index * 13) % 299) as u32 + 1)
            .collect();
        let other: Vec<u32> = (0..20)
            .map(|index| ((index * 11) % 299) as u32 + 1)
            .collect();
        let other_chunk: Vec<u32> = (0..5).map(|index| ((index * 5) % 299) as u32 + 1).collect();
        let decode = |step: usize| ((step * 29) % 299) as u32 + 1;
        let window = 96;
        for level in tenta_cpu_simd::SimdLevel::ALL {
            let Some(isa) = Isa::detect().restricted_to(level) else {
                continue;
            };
            for (slots, part_rows) in [(8_u32, 4_u32), (2, 2)] {
                let (mut program, arena) = synthetic();
                program.isa = isa;
                let width = program.vocabulary;
                // the call of both seats' chunks, then the streamed seat's decode, each row's bits
                let together = |seat: &mut DenseSeat, second: &mut DenseSeat| {
                    let (mut first_row, mut second_row) =
                        (vec![0.0_f32; width], vec![0.0_f32; width]);
                    let (at, other_at) = (seat.positions(), second.positions());
                    let mut runs = [
                        DenseRun {
                            seat,
                            tokens: &chunk,
                            first: at,
                            logits: Some(&mut first_row),
                        },
                        DenseRun {
                            seat: second,
                            tokens: &other_chunk,
                            first: other_at,
                            logits: Some(&mut second_row),
                        },
                    ];
                    program.admit_runs(&mut runs).expect("admitted");
                    program.step_runs(&arena, &mut runs).expect("both chunks");
                    let mut answers = vec![bits(&first_row), bits(&second_row)];
                    let mut row = vec![0.0_f32; width];
                    for step in 0..6 {
                        let at = seat.positions();
                        program
                            .step(&arena, seat, &[decode(step)], at, Some(&mut row))
                            .expect("a decode");
                        answers.push(bits(&row));
                    }
                    answers
                };
                let prefill = |seat: &mut DenseSeat, tokens: &[u32]| {
                    program
                        .step(&arena, seat, tokens, 0, None)
                        .expect("a prompt");
                };
                let (mut alone, mut beside) = (
                    program.seat(window).expect("a seat"),
                    program.seat(window).expect("a seat"),
                );
                prefill(&mut alone, &prompt);
                prefill(&mut beside, &other);
                let stayed = together(&mut alone, &mut beside);
                let pool = program.kv_pool(window, 2).expect("a pool");
                let backend = crate::executor::CpuBackend::new();
                let bytes = 8 * pool.block_bytes() * 2 * pool.layers() as u64;
                let mut tier = crate::kv_tier::CpuKvTier::create_with_window(
                    &pool,
                    &std::env::temp_dir(),
                    bytes,
                    (slots, part_rows),
                    false,
                )
                .expect("the tier");
                let mut seat = program.seat_in(&pool).expect("a seat");
                let mut second = program.seat_in(&pool).expect("a seat");
                prefill(&mut seat, &prompt);
                prefill(&mut second, &other);
                assert_eq!(
                    tier.spill(&backend, seat.kv.region(), 4, 4)
                        .expect("spilled"),
                    4
                );
                pool.zero_free_blocks();
                let streamed = together(&mut seat, &mut second);
                assert!(
                    seat.kv.on_tier(),
                    "the seat stepped with its blocks on the tier"
                );
                assert_eq!(
                    streamed, stayed,
                    "{level:?}, {slots} slots: streamed against stayed on the card"
                );
                // the attention itself, with a query small enough that every position's weight counts (the model's own
                // scores put nearly all of it on the newest positions, which are on the card)
                let hidden = program.hidden;
                let rows = [(0, 80), (0, 81), (0, 84), (1, 20), (1, 24)];
                let query: Vec<f32> = (0..rows.len() * hidden)
                    .map(|at| ((at * 37) % 101) as f32 * 1e-3 - 0.05)
                    .collect();
                let records = [&seat.kv, &second.kv];
                let stream = PassStream::of(&records, &rows)
                    .expect("a plan")
                    .expect("the seat streams");
                for layer in 0..program.layers() {
                    let card = program
                        .attention(&query, &[&alone, &beside], &rows, layer)
                        .expect("on the card");
                    let read = program
                        .attention_streamed(&query, &[&seat, &second], &rows, layer, &stream)
                        .expect("streamed");
                    assert_eq!(
                        bits(&read),
                        bits(&card),
                        "{level:?}, {slots} slots, layer {layer}: streamed attention against the card's"
                    );
                }
            }
        }
    }

    /// **A seat whose oldest blocks were spilled to the key/value disk tier and filled back answers
    /// the bits of a seat that never left the card** (ADR-0069 B3 step 2): a seat of a two-seat pool
    /// prefills 70 positions, spills its first four blocks to disk slots as one job of the tier's
    /// queue, is refused a park in place by name while they are there, has the card blocks they left zeroed,
    /// is filled back by one job and decodes eight tokens; every row is the bits of the same seat
    /// that stayed on the card; the store's figures count the slots and return to free.
    ///
    /// **Mutation caught:** a spill or a fill whose copies do not move the bytes (the zeroed card
    /// blocks would be read), a record that does not read its row again after a commit, a park that
    /// reads in place the card blocks a spill left.
    #[test]
    fn a_seat_spilled_to_the_disk_tier_and_filled_back_answers_its_bits() {
        for compute in [Compute::Exact, Compute::Int] {
            let (mut program, arena) = synthetic();
            program.compute = compute;
            let width = program.vocabulary;
            let window = 96;
            let prompt: Vec<u32> = (0..70)
                .map(|index| ((index * 7) % 299) as u32 + 1)
                .collect();
            let decode = |step: usize| ((step * 29) % 299) as u32 + 1;
            let answers = |seat: &mut DenseSeat, between: &mut dyn FnMut(&mut DenseSeat)| {
                let mut row = vec![0.0_f32; width];
                program
                    .step(&arena, seat, &prompt, 0, Some(&mut row))
                    .expect("a prompt");
                let mut answers = vec![bits(&row)];
                between(seat);
                for step in 0..8 {
                    let at = seat.positions();
                    program
                        .step(&arena, seat, &[decode(step)], at, Some(&mut row))
                        .expect("a decode");
                    answers.push(bits(&row));
                }
                answers
            };
            let mut alone = program.seat(window).expect("a seat");
            let stayed = answers(&mut alone, &mut |_| {});
            let pool = program.kv_pool(window, 2).expect("a pool");
            let backend = crate::executor::CpuBackend::new();
            let slots = 8;
            let bytes = slots * pool.block_bytes() * 2 * pool.layers() as u64;
            let mut tier = crate::kv_tier::CpuKvTier::create(&pool, &std::env::temp_dir(), bytes)
                .expect("the tier");
            assert_eq!(tier.figures(), (slots, slots, 0));
            let mut seat = program.seat_in(&pool).expect("a seat");
            // the second seat holds the other extent whole, so the card's only free blocks are the spill's
            let _other = program.seat_in(&pool).expect("a seat");
            let region = seat.kv.region();
            let moved = answers(&mut seat, &mut |seat| {
                let held: Vec<_> = (0..program.layers())
                    .flat_map(|layer| [(layer, Side::Keys), (layer, Side::Values)])
                    .map(|(layer, side)| {
                        let cells = seat.kv.copy_out(layer, side, 70).expect("a copy");
                        assert!(
                            cells[..64 * program.kv_elements]
                                .iter()
                                .any(|cell| *cell != 0)
                        );
                        (layer, side, cells)
                    })
                    .collect();
                assert_eq!(tier.spill(&backend, region, 4, 4).expect("spilled"), 4);
                assert_eq!(tier.figures(), (slots, slots - 4, 0));
                // a park reads the seat in place, so it is refused by name while blocks are on the tier
                seat.kv.refresh().expect("the row read again");
                assert!(seat.kv.on_tier());
                let refused = seat
                    .kv
                    .copy_out(0, Side::Keys, 70)
                    .expect_err("a park of a seat on the tier");
                assert!(
                    refused.to_string().contains("on the key/value disk tier"),
                    "{refused}"
                );
                pool.zero_free_blocks();
                assert_eq!(tier.fill_back(&backend, region).expect("filled"), 4);
                assert_eq!(tier.figures(), (slots, slots, 0));
                // the bytes came back from the disk, not from the card blocks the spill left
                seat.kv.refresh().expect("the row read again");
                for (layer, side, before) in &held {
                    assert_eq!(
                        &seat.kv.copy_out(*layer, *side, 70).expect("a copy"),
                        before
                    );
                }
            });
            assert_eq!(
                moved, stayed,
                "{compute:?}: spilled and filled back against stayed"
            );
        }
    }

    /// **A seat that rewinds into its blocks on the disk tier answers the bits of a seat that never left the card**
    /// (ADR-0069's amendment of 2026-11-25, decision 2, on the CPU: `seat_lifecycle::make_write_ready` over
    /// `CpuKvTier::write_ready`): a seat prefills 70 positions, its first blocks leave for the tier while it sits
    /// idle, it is truncated (inside a block of the tier, then at a block's edge) and decodes eight tokens from there. Before its step the blocks at or past
    /// its base are cut, the tier's slots given back, and the block the base lies inside comes back by one fill; the
    /// blocks below stay on the tier and are read through the stream window. Every row is the bits of the same seat
    /// truncated on the card.
    ///
    /// **Mutations caught:** the word's cut not made (the second ask answers `Cut` again: refused by name); a fill
    /// asked and never landed (the word answers in flight). A record that does not read its row again after the fill's
    /// commit is caught by `kv_tier`'s `a_fill_for_a_write_is_backed_a_block_where_the_card_has_no_free_one`.
    #[test]
    fn a_seat_cut_into_its_blocks_on_the_disk_tier_fills_one_back_and_answers_its_bits() {
        // (base, slots the seat keeps on the tier after its word, fills)
        let spilled = 4;
        for (base, kept, fills) in [(40, 2, 1), (32, 2, 0)] {
            for compute in [Compute::Exact, Compute::Int] {
                let (mut program, arena) = synthetic();
                program.compute = compute;
                let width = program.vocabulary;
                let window = 96;
                let prompt: Vec<u32> = (0..70)
                    .map(|index| ((index * 7) % 299) as u32 + 1)
                    .collect();
                let decode = |step: usize| ((step * 31) % 299) as u32 + 1;
                let answers = |seat: &mut DenseSeat, between: &mut dyn FnMut(&mut DenseSeat)| {
                    let mut row = vec![0.0_f32; width];
                    program
                        .step(&arena, seat, &prompt, 0, Some(&mut row))
                        .expect("a prompt");
                    seat.truncate(base).expect("a rewind");
                    between(seat);
                    let mut answers = Vec::new();
                    for step in 0..8 {
                        let at = seat.positions();
                        program
                            .step(&arena, seat, &[decode(step)], at, Some(&mut row))
                            .expect("a decode");
                        answers.push(bits(&row));
                    }
                    answers
                };
                let mut alone = program.seat(window).expect("a seat");
                let stayed = answers(&mut alone, &mut |_| {});
                let pool = program.kv_pool(window, 2).expect("a pool");
                let backend = crate::executor::CpuBackend::new();
                let slots = 8;
                let bytes = slots * pool.block_bytes() * 2 * pool.layers() as u64;
                let mut tier =
                    crate::kv_tier::CpuKvTier::create(&pool, &std::env::temp_dir(), bytes)
                        .expect("the tier");
                let mut seat = program.seat_in(&pool).expect("a seat");
                // the second seat holds the other extent whole
                let _other = program.seat_in(&pool).expect("a seat");
                let region = seat.kv.region();
                let filled = || pool.with_pool(|pool| pool.spill_jobs.filled).unwrap_or(0);
                let moved = answers(&mut seat, &mut |seat| {
                    assert_eq!(
                        tier.spill(&backend, region, spilled, spilled)
                            .expect("spilled"),
                        spilled
                    );
                    pool.zero_free_blocks();
                    let before = filled();
                    crate::seat_lifecycle::make_write_ready(&mut seat.kv, || {
                        tier.write_ready(&backend, region, base)
                    })
                    .expect("the write's word");
                    assert_eq!(filled() - before, fills, "base {base}: fills");
                    assert_eq!(seat.kv.mapped(), base.div_ceil(16) * 16);
                    assert_eq!(
                        tier.figures(),
                        (slots, slots - kept, 0),
                        "base {base}: the slots past the base went back"
                    );
                    // asked again, the word finds nothing to do and cuts nothing
                    crate::seat_lifecycle::make_write_ready(&mut seat.kv, || {
                        tier.write_ready(&backend, region, base)
                    })
                    .expect("the write's word again");
                    assert_eq!(filled() - before, fills);
                    assert!(
                        seat.kv.on_tier(),
                        "the blocks below the base stay on the tier"
                    );
                    // the growth a claim asks after the word (`seat_lifecycle::grow_claimed`)
                    pool.grow(&mut seat.kv, base + 8)
                        .expect("the step's blocks");
                });
                assert_eq!(
                    moved, stayed,
                    "{compute:?}, base {base}: cut into the tier against stayed"
                );
            }
        }
    }

    /// **Seventeen seats decoding together (more rows than the blocked tile's twelve, with a prompt
    /// wider than a wave) give each seat its solo bits**: the product kernel chosen by the number
    /// of rows of the call must give a row the same bits as the one chosen for a single row.
    ///
    /// **Mutation caught:** a kernel whose accumulation order depends on the tile it runs in, a wave
    /// cut that drops or repeats a row, a logits row copied to the wrong run.
    #[test]
    fn seventeen_dense_seats_decoding_together_give_each_its_solo_bits() {
        for compute in [Compute::Exact, Compute::Int] {
            seventeen_seats(compute);
        }
    }

    fn seventeen_seats(compute: Compute) {
        let (mut program, arena) = synthetic();
        program.compute = compute;
        let width = program.vocabulary;
        let seats_count = 17_usize;
        let prompt = |seat: usize| -> Vec<u32> {
            // lengths 3 .. 19 and one of 300 (a prompt wider than a wave of 256 rows)
            let length = if seat == 5 { 300 } else { 3 + seat };
            (0..length)
                .map(|index| ((seat * 31 + index * 7) % 299) as u32 + 1)
                .collect()
        };
        let decode = |seat: usize, step: usize| ((seat * 13 + step * 29) % 299) as u32 + 1;
        let mut alone = Vec::new();
        for seat_index in 0..seats_count {
            let mut seat = program.seat(320).expect("a seat");
            let mut row = vec![0.0_f32; width];
            program
                .step(&arena, &mut seat, &prompt(seat_index), 0, Some(&mut row))
                .expect("prefill");
            let mut got = vec![bits(&row)];
            for step in 0..2 {
                let at = seat.positions();
                program
                    .step(
                        &arena,
                        &mut seat,
                        &[decode(seat_index, step)],
                        at,
                        Some(&mut row),
                    )
                    .expect("decode");
                got.push(bits(&row));
            }
            alone.push(got);
        }
        let mut seats: Vec<DenseSeat> = (0..seats_count)
            .map(|_| program.seat(320).expect("a seat"))
            .collect();
        let prompts: Vec<Vec<u32>> = (0..seats_count).map(prompt).collect();
        let mut rows: Vec<Vec<f32>> = vec![vec![0.0_f32; width]; seats_count];
        let mut together = vec![Vec::new(); seats_count];
        {
            let mut runs: Vec<DenseRun<'_>> = seats
                .iter_mut()
                .zip(&prompts)
                .zip(rows.iter_mut())
                .map(|((seat, prompt), row)| DenseRun {
                    seat,
                    tokens: prompt,
                    first: 0,
                    logits: Some(row),
                })
                .collect();
            program.admit_runs(&mut runs).expect("admitted");
            program.step_runs(&arena, &mut runs).expect("prefill");
        }
        for (index, row) in rows.iter().enumerate() {
            together[index].push(bits(row));
        }
        for step in 0..2 {
            let tokens: Vec<[u32; 1]> = (0..seats_count).map(|seat| [decode(seat, step)]).collect();
            let firsts: Vec<usize> = seats.iter().map(DenseSeat::positions).collect();
            {
                let mut runs: Vec<DenseRun<'_>> = seats
                    .iter_mut()
                    .zip(&tokens)
                    .zip(&firsts)
                    .zip(rows.iter_mut())
                    .map(|(((seat, token), first), row)| DenseRun {
                        seat,
                        tokens: token,
                        first: *first,
                        logits: Some(row),
                    })
                    .collect();
                program.step_runs(&arena, &mut runs).expect("decode");
            }
            for (index, row) in rows.iter().enumerate() {
                together[index].push(bits(row));
            }
        }
        for index in 0..seats_count {
            for (step, (solo, batch)) in alone[index].iter().zip(&together[index]).enumerate() {
                let first = solo.iter().zip(batch).position(|(a, b)| a != b);
                assert!(
                    first.is_none(),
                    "{compute:?}: seat {index} step {step} differs first at logit {first:?} (solo {:?}, batch {:?}); prompt of {} tokens",
                    first.map(|at| f32::from_bits(solo[at])),
                    first.map(|at| f32::from_bits(batch[at])),
                    prompt(index).len()
                );
            }
        }
    }

    /// **The direct and the tiled integer bodies give a row the same bits** (permanent, the rule for a body chosen by a step's row count): random `Q4_K` and `Q6_K`
    /// row-major planes of 40 rows and 1,024 columns against 1 to 32 activation rows (both sides of every architecture's `DIRECT_AUTO_ROWS`: 6 and 7, 8 and 9, 12, 32), the tile cut at
    /// several widths, at every kernel set of the machine; every answer of the direct, the tiled and the automatic body is the configured set's tiled answer.
    ///
    /// **Mutation caught:** a nibble or bit order of the direct unpack, a scale or minimum read from the wrong sub-block, a float step in another order or fused, a row's activation
    /// sums read from the wrong place, one arm's half scales swapped (aarch64's plain arm alone included).
    #[test]
    fn the_direct_and_the_tiled_integer_bodies_give_a_row_the_same_bits() {
        use crate::encoder_int::TileBody;
        let mut state = 0x0bad_cafe_f00d_1234_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (rows, columns) = (40_usize, 1_024_usize);
        for quant in [Quant::Q4K, Quant::Q6K] {
            let mut arena = Vec::new();
            for _ in 0..rows * columns / 256 {
                let start = arena.len();
                arena.extend((0..quant.block_bytes()).map(|_| (next() >> 24) as u8));
                match quant {
                    Quant::Q4K => {
                        arena[start..start + 2].copy_from_slice(&f16_bits(0.02).to_le_bytes());
                        arena[start + 2..start + 4].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                    }
                    _ => arena[start + 208..start + 210]
                        .copy_from_slice(&f16_bits(0.02).to_le_bytes()),
                }
            }
            let geometry = PlaneGeometry {
                encoding: if quant == Quant::Q4K { 3 } else { 4 },
                rows,
                padding: 0,
                columns,
                block_bytes: quant.block_bytes(),
                length: arena.len() as u64,
                offset: 0,
            };
            for tokens in [1_usize, 2, 3, 5, 6, 7, 8, 9, 12, 13, 16, 31, 32] {
                let input: Vec<f32> = (0..tokens * columns)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                let format = if quant == Quant::Q4K {
                    IntFormat::Q4
                } else {
                    IntFormat::Q6
                };
                let activations =
                    Activations::quantise(&input, tokens, columns, format).expect("q8");
                let run = |route: TileBody, first: usize, width: usize| {
                    let mut out = vec![0.0_f32; tokens * width];
                    let job = Job::over(
                        &geometry,
                        &arena,
                        first,
                        width,
                        &activations,
                        &mut out,
                        None,
                    )
                    .expect("job")
                    .with_body(route);
                    product_group(&[job]).expect("product");
                    out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                };
                // every kernel set of the machine (aarch64: Advanced SIMD alone, with `SDOT`, with `SMMLA`; x86: AVX2 without
                // and with F16C/FMA, AVX-512, VNNI), each body against the tiled body of the configured set
                let tiled = |first, width| run(TileBody::Tiled, first, width);
                for set in tenta_cpu_simd::Isa::configured().kernel_sets() {
                    for (first, width) in [(0, rows), (3, 29), (17, 1)] {
                        let reference = tiled(first, width);
                        for body in [TileBody::Direct, TileBody::Tiled, TileBody::Auto] {
                            assert_eq!(
                                crate::encoder_kernels::at_kernel_set(set, || run(
                                    body, first, width
                                )),
                                reference,
                                "{quant:?} {tokens} rows from {first} wide {width}, {body:?} at {set:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// **Direct against tiled timing** (run by hand): a 4,096 x 4,096 `Q4_K` and `Q6_K` row-major plane against 1 to 32
    /// activation rows through each body, the best of ten products: where the direct body stops paying on this CPU.
    #[test]
    #[ignore = "timing, run by hand"]
    fn direct_and_tiled_timing() {
        use crate::encoder_int::TileBody;
        let mut state = 0x0bad_cafe_f00d_1234_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (rows, columns) = (4096_usize, 4096_usize);
        for quant in [Quant::Q4K, Quant::Q6K] {
            let mut arena = Vec::new();
            for _ in 0..rows * columns / 256 {
                let start = arena.len();
                arena.extend((0..quant.block_bytes()).map(|_| (next() >> 24) as u8));
                match quant {
                    Quant::Q4K => {
                        arena[start..start + 2].copy_from_slice(&f16_bits(0.02).to_le_bytes());
                        arena[start + 2..start + 4].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                    }
                    _ => arena[start + 208..start + 210]
                        .copy_from_slice(&f16_bits(0.02).to_le_bytes()),
                }
            }
            let geometry = PlaneGeometry {
                encoding: if quant == Quant::Q4K { 3 } else { 4 },
                rows,
                padding: 0,
                columns,
                block_bytes: quant.block_bytes(),
                length: arena.len() as u64,
                offset: 0,
            };
            let format = if quant == Quant::Q4K {
                IntFormat::Q4
            } else {
                IntFormat::Q6
            };
            for tokens in [1_usize, 2, 4, 5, 6, 7, 8, 12, 16, 24, 32] {
                let input: Vec<f32> = (0..tokens * columns)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                let activations =
                    Activations::quantise(&input, tokens, columns, format).expect("q8");
                let time = |route: TileBody| {
                    let mut out = vec![0.0_f32; tokens * rows];
                    (0..10)
                        .map(|_| {
                            let job =
                                Job::over(&geometry, &arena, 0, rows, &activations, &mut out, None)
                                    .expect("job")
                                    .with_body(route);
                            let start = std::time::Instant::now();
                            product_group(&[job]).expect("product");
                            start.elapsed().as_secs_f64() * 1e3
                        })
                        .fold(f64::INFINITY, f64::min)
                };
                let (direct, tiled) = (time(TileBody::Direct), time(TileBody::Tiled));
                eprintln!(
                    "DIRECT-TILED {quant:?} rows {tokens:2} direct {direct:7.3} ms tiled {tiled:7.3} ms ratio {:.3}",
                    direct / tiled
                );
            }
        }
    }

    /// **Attention timing** (run by hand): 256 rows of a prompt wave at contexts 256 to 511 over 32 query heads of 128 on 8 key-value heads, the shape of the Bielik 7B.
    #[test]
    #[ignore = "timing, run by hand"]
    fn attention_timing() {
        let (mut program, _) = synthetic();
        program.hidden = 4096;
        program.query_heads = 32;
        program.kv_heads = 8;
        program.head_dim = 128;
        program.kv_elements = 1024;
        let seat = program.seat(512).expect("a seat");
        let mut state = 0x5555_aaaa_1234_9876_u64;
        for layer in 0..program.layers() {
            for side in [Side::Keys, Side::Values] {
                let rows: Vec<u16> = (0..512 * program.kv_elements)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        f16_bits(((state >> 20) % 2000) as f32 / 1000.0 - 1.0)
                    })
                    .collect();
                seat.kv.copy_in(layer, side, &rows).expect("written");
            }
        }
        let rows: Vec<(usize, usize)> = (0..256).map(|row| (0, 256 + row)).collect();
        let query: Vec<f32> = (0..256 * 4096)
            .map(|index| ((index * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        for _ in 0..2 {
            let started = std::time::Instant::now();
            let out = program
                .attention(&query, &[&seat], &rows, 0)
                .expect("attention");
            println!(
                "attention of 256 rows: {:.1} ms (first value {})",
                started.elapsed().as_secs_f64() * 1e3,
                out[0]
            );
        }
    }

    /// **A product refuses activations quantised for another format class** on every architecture: the aarch64 row-pair layout is per class, and `Q4_K` activations read by a
    /// `Q6_K` plane were wrong there with nothing reported (the 17-seat solo/batch test on the GB10, 2026-11-05).
    ///
    /// **Mutation caught:** the layout check in `Job::over` dropped, or a dense step quantising once for planes of both classes.
    #[test]
    fn a_product_refuses_activations_of_another_format_class() {
        let columns = 256_usize;
        let mut arena = vec![0_u8; 144 + 210];
        arena[0..2].copy_from_slice(&f16_bits(0.02).to_le_bytes());
        arena[144 + 208..144 + 210].copy_from_slice(&f16_bits(0.02).to_le_bytes());
        let q6 = PlaneGeometry {
            encoding: 4,
            rows: 1,
            padding: 0,
            columns,
            block_bytes: 210,
            length: 210,
            offset: 144,
        };
        let input = vec![0.5_f32; columns];
        let wrong = Activations::quantise(&input, 1, columns, IntFormat::Q4).expect("q8");
        let mut out = vec![0.0_f32; 1];
        assert!(Job::over(&q6, &arena, 0, 1, &wrong, &mut out, None).is_err());
        let right = Activations::quantise(&input, 1, columns, IntFormat::Q6).expect("q8");
        assert!(Job::over(&q6, &arena, 0, 1, &right, &mut out, None).is_ok());
    }

    /// **Decode scaling** (run by hand): two layers of the Bielik 7B's widths (4096 wide, 14336 feed-forward, 32 query heads over 8 key-value heads, 32,128 tokens) with random weights,
    /// `n` seats of 24 tokens each decoding together; the time of one step and its tokens a second, extrapolated to the 40 layers by the layers' share. Exact and Q8.
    #[test]
    #[ignore = "timing, run by hand"]
    fn decode_scaling() {
        for compute in [Compute::Int, Compute::Exact] {
            let (mut program, arena) = synthetic_sized(2, 4096, 14_336, 32, 8, 32_128);
            program.compute = compute;
            for seats in [1_usize, 2, 4, 8, 16, 32] {
                let mut all: Vec<DenseSeat> = (0..seats)
                    .map(|_| program.seat(64).expect("a seat"))
                    .collect();
                let prompts: Vec<Vec<u32>> = (0..seats)
                    .map(|seat| {
                        (0..24)
                            .map(|i| ((seat * 31 + i * 7) % 30_000) as u32 + 1)
                            .collect()
                    })
                    .collect();
                {
                    let mut runs: Vec<DenseRun<'_>> = all
                        .iter_mut()
                        .zip(&prompts)
                        .map(|(seat, prompt)| DenseRun {
                            seat,
                            tokens: prompt,
                            first: 0,
                            logits: None,
                        })
                        .collect();
                    program.step_runs(&arena, &mut runs).expect("prefill");
                }
                let mut rows: Vec<Vec<f32>> = vec![vec![0.0_f32; program.vocabulary]; seats];
                let steps = 6;
                let started = std::time::Instant::now();
                for step in 0..steps {
                    let tokens: Vec<[u32; 1]> = (0..seats)
                        .map(|seat| [((seat * 13 + step * 29) % 30_000) as u32 + 1])
                        .collect();
                    let firsts: Vec<usize> = all.iter().map(DenseSeat::positions).collect();
                    let mut runs: Vec<DenseRun<'_>> = all
                        .iter_mut()
                        .zip(&tokens)
                        .zip(&firsts)
                        .zip(rows.iter_mut())
                        .map(|(((seat, token), first), row)| DenseRun {
                            seat,
                            tokens: token,
                            first: *first,
                            logits: Some(row),
                        })
                        .collect();
                    program.step_runs(&arena, &mut runs).expect("decode");
                }
                let each = started.elapsed().as_secs_f64() / steps as f64;
                // the head is read once a step: 32,128 x 4096 of the arena's last plane; the layers are two of forty
                println!(
                    "{compute:?} {seats:2} seats: {:.1} ms a step, {:.1} tok/s ({:.1} ms a layer-step)",
                    each * 1e3,
                    seats as f64 / each,
                    each * 1e3 / 2.0
                );
            }
        }
    }

    /// **Product timing** (run by hand): one 14336 x 4096 `Q4_K` plane (the 7B's feed-forward shape, 33 MB) against 1, 2, 4, 8, 16 and 64 rows, exact and integer, in effective
    /// weight bytes a second and rows a second.
    #[test]
    #[ignore = "timing, run by hand"]
    fn product_timing() {
        let (rows, columns) = (14_336_usize, 4_096_usize);
        let mut arena = Vec::new();
        let mut state = 0x1234_5678_9abc_def1_u64;
        let blocks = rows * columns / 256;
        for _ in 0..blocks {
            let start = arena.len();
            arena.extend((0..144).map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            }));
            arena[start..start + 2].copy_from_slice(&f16_bits(0.02).to_le_bytes());
            arena[start + 2..start + 4].copy_from_slice(&f16_bits(0.01).to_le_bytes());
        }
        let plane = PlaneRef {
            quant: Quant::Q4K,
            offset: 0,
            rows,
            columns,
            geometry: PlaneGeometry {
                encoding: 3,
                rows,
                padding: 0,
                columns,
                block_bytes: 144,
                length: arena.len() as u64,
                offset: 0,
            },
        };
        let isa = Isa::detect();
        for tokens in [1_usize, 2, 4, 8, 16, 24, 32, 48, 64] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|index| ((index * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let scratch = shared(tokens * rows);
            let repeats = 6;
            let started = std::time::Instant::now();
            for _ in 0..repeats {
                product(
                    isa,
                    plane.quant,
                    plane.bytes(&arena).expect("plane"),
                    rows,
                    columns,
                    &input,
                    tokens,
                    &scratch,
                );
            }
            let exact = started.elapsed().as_secs_f64() / f64::from(repeats);
            let started = std::time::Instant::now();
            for _ in 0..repeats {
                let activations =
                    Activations::quantise(&input, tokens, columns, IntFormat::Q4).expect("q8");
                let mut out = vec![0.0_f32; tokens * rows];
                let job = Job::over(
                    &plane.geometry,
                    &arena,
                    0,
                    rows,
                    &activations,
                    &mut out,
                    None,
                )
                .expect("job");
                product_group(&[job]).expect("int");
            }
            let int = started.elapsed().as_secs_f64() / f64::from(repeats);
            let gigabytes = arena.len() as f64 / 1e9;
            println!(
                "{tokens:3} rows: exact {:.1} ms = {:.1} GB/s of weights ({:.0} rows/s); int {:.1} ms = {:.1} GB/s ({:.0} rows/s)",
                exact * 1e3,
                gigabytes / exact,
                tokens as f64 / exact,
                int * 1e3,
                gigabytes / int,
                tokens as f64 / int,
            );
        }
    }

    /// **The CPU engine against the independent reference on the real Bielik 7B** (run by hand):
    /// the logits of a 16-token prompt, then the greedy continuation of the frozen record's
    /// synthetic 512-token prompt against `28708`.
    #[test]
    #[ignore = "reads the 4.5 GB Bielik 7B file and runs the reference (minutes)"]
    fn bielik_7b_agrees_with_the_reference_and_the_frozen_token() {
        let path = std::env::var("TF_BIELIK")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned());
        let model = ReferenceGguf::open(&path).expect("the model");
        let shape = BielikShape::read(&model).expect("the shape");
        let (plan, arena) = plan_of(&model, &shape);
        let program = DenseProgram::from_plan(plan).expect("the program");

        // the first token of the frozen record, through a 512-token prompt in two chunks
        let started = std::time::Instant::now();
        let mut seat = program.seat(1024).expect("a seat");
        let tokens = prompt(512);
        let mut row = vec![0.0_f32; program.vocabulary];
        program
            .step(&arena, &mut seat, &tokens, 0, Some(&mut row))
            .expect("prefill");
        let next = argmax(&row);
        println!(
            "prefill of 512 tokens: {:.2} s, next token {next} (frozen 28708)",
            started.elapsed().as_secs_f64()
        );
        assert_eq!(next, 28708, "the frozen first token");
        // and the four after it, one token a step
        let mut produced = vec![];
        let mut token = next as u32;
        let started = std::time::Instant::now();
        for _ in 0..4 {
            let at = seat.positions();
            program
                .step(&arena, &mut seat, &[token], at, Some(&mut row))
                .expect("decode");
            token = argmax(&row) as u32;
            produced.push(token);
        }
        println!(
            "four decode steps: {:.1} ms each, produced {produced:?}",
            started.elapsed().as_secs_f64() * 250.0
        );

        // the reference on a short prompt: the whole logits row
        let short = prompt(12);
        let mut seat = program.seat(64).expect("a seat");
        program
            .step(&arena, &mut seat, &short, 0, Some(&mut row))
            .expect("short prefill");
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let reference_of = |name: &str| {
            tenta_quant::RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("alias"))
                    .expect("storage"),
            )
            .expect("reference")
        };
        let (q4, q6) = (reference_of("gguf-q4-k"), reference_of("gguf-q6-k"));
        let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 40_000_000,
            input_bytes: 40_000_000 * 210,
            output_elements: 40_000_000 * 256,
        });
        let ids: Vec<usize> = short.iter().map(|id| *id as usize).collect();
        let reference = whole_model_logits(
            &model,
            &shape,
            &ids,
            &|_, _| {},
            (&registry, &q4, &q6),
            &mut budget,
        )
        .expect("the reference");
        let ranked = rank_logits(&reference).expect("ranked");
        let worst = reference
            .iter()
            .zip(&row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let top = reference.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!(
            "reference top token {} gap {}; engine top {}; worst absolute logit difference {worst} (top logit {top})",
            ranked.top_token,
            ranked.gap,
            argmax(&row)
        );
        assert_eq!(argmax(&row), argmax(&reference), "the same greedy token");
        assert!(
            worst < 0.05 * top.abs().max(1.0),
            "the logits agree to a few percent of the top"
        );
    }

    /// **Quality of the integer decode against the exact one on the real Bielik 7B** (run by hand, release; the owner's check of 2026-11-25, not a gate). The
    /// dense engine has one product for a whole program (`DenseProgram::compute`, prompt, decode and head): the integer product is its default and the exact one
    /// its opt-out, so this holds the two whole modes to each other. The pinned prompts of the hybrid's tests and prompts of 300 and 2,048 tokens cycled from them,
    /// each continued greedily for 64 tokens in both modes; per prompt the tokens agreeing to the first divergence, and along the exact continuation (teacher-forced)
    /// the drift of each chosen token's log-probability, mean and max.
    #[test]
    #[ignore = "reads the 4.5 GB Bielik 7B file (TF_BIELIK); diagnostic quality, release build"]
    fn bielik_7b_int_decode_quality() {
        use crate::hybrid_step_tests::real::{PROMPTS, encode};
        const GREEDY: usize = 64;
        let path = std::env::var("TF_BIELIK")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned());
        let mut body = tenta_serving::model::ModelAdmissionBody::prepare();
        assert!(
            tenta_serving::model::AdmittedModel::admit(&mut body, std::path::Path::new(&path)),
            "admitted"
        );
        let admitted = std::rc::Rc::clone(body.model().expect("the admitted model"));
        let mut prompts: Vec<Vec<u32>> =
            PROMPTS.iter().map(|text| encode(&admitted, text)).collect();
        for length in [300_usize, 2048] {
            let mut long = Vec::new();
            for text in PROMPTS.iter().cycle() {
                long.extend(encode(&admitted, text));
                if long.len() >= length {
                    break;
                }
            }
            long.truncate(length);
            prompts.push(long);
        }
        let model = ReferenceGguf::open(&path).expect("the model");
        let shape = BielikShape::read(&model).expect("the shape");
        let (plan, arena) = plan_of(&model, &shape);
        let mut program = DenseProgram::from_plan(plan).expect("the program");
        let log_probability = |row: &[f32], token: usize| {
            let peak = row.iter().fold(f32::MIN, |m, v| m.max(*v));
            let total: f64 = row
                .iter()
                .map(|v| (f64::from(*v) - f64::from(peak)).exp())
                .sum();
            f64::from(row[token]) - f64::from(peak) - total.ln()
        };
        // one mode's greedy path and chosen log-probabilities, or its log-probabilities along `forced`
        let run = |program: &DenseProgram, tokens: &[u32], forced: Option<&[u32]>| {
            let mut seat = program.seat(tokens.len() + GREEDY + 8).expect("a seat");
            let mut row = vec![0.0_f32; program.vocabulary];
            program
                .step(&arena, &mut seat, tokens, 0, Some(&mut row))
                .expect("prefill");
            let (mut path, mut lp) = (Vec::new(), Vec::new());
            for index in 0..GREEDY {
                let token = forced.map_or_else(|| argmax(&row) as u32, |forced| forced[index]);
                path.push(token);
                lp.push(log_probability(&row, token as usize));
                let at = seat.positions();
                program
                    .step(&arena, &mut seat, &[token], at, Some(&mut row))
                    .expect("decode");
            }
            (path, lp)
        };
        program.compute = Compute::Exact;
        let exact: Vec<_> = prompts
            .iter()
            .map(|tokens| run(&program, tokens, None))
            .collect();
        program.compute = Compute::Int;
        let (mut equal, mut agreed, mut sum, mut count, mut worst) = (0, 0, 0.0_f64, 0, 0.0_f64);
        for (tokens, (exact_path, exact_lp)) in prompts.iter().zip(&exact) {
            let (int_path, _) = run(&program, tokens, None);
            let (_, forced_lp) = run(&program, tokens, Some(exact_path));
            let common = exact_path
                .iter()
                .zip(&int_path)
                .take_while(|(a, b)| a == b)
                .count();
            let drifts: Vec<f64> = exact_lp
                .iter()
                .zip(&forced_lp)
                .map(|(a, b)| (a - b).abs())
                .collect();
            let max = drifts.iter().fold(0.0_f64, |m, v| m.max(*v));
            equal += usize::from(common == GREEDY);
            agreed += common;
            sum += drifts.iter().sum::<f64>();
            count += drifts.len();
            worst = worst.max(max);
            println!(
                "DECODE QUALITY {} tokens: agree to the first divergence {common}/{GREEDY}, chosen-token logprob drift mean {:.4} max {max:.4}",
                tokens.len(),
                drifts.iter().sum::<f64>() / drifts.len() as f64
            );
        }
        println!(
            "DECODE QUALITY bielik-7b: texts equal on {equal} of {} prompts, {agreed} of {} tokens agree to the first divergence, logprob drift mean {:.4} max {worst:.4}",
            prompts.len(),
            GREEDY * prompts.len(),
            sum / count as f64
        );
    }
}
