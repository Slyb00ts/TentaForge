// =============================================================================
// File: stream/step.rs
// Description: The pass of NVIDIA's `Stream` engine: a step's rows written (the word table's rows decoded on the host
//              into the stream's branches, each row's n-gram table rows read from the table's file), then per layer
//              the n-gram layer (at the table's layer), the gated residual's read, the mixer (GDN or dense QSA), its
//              write, the feed-forward read, the routed feed-forward and the shared expert, its write; then the final
//              mixer and the head on each seat's last row.
// Example: engine.pass(&rows, per_seat, RoutedStreamPass { prompt: false, head: true })?;
// =============================================================================

use crate::driver::{Arg, DeviceBuffer};
use crate::emitter::kernels::{
    attention_prep, bf16_gemm, greedy_pick, kquant_gemm, q8_gemm, recurrence, stream_ngram,
    stream_residual, stream_routed,
};
use crate::engine::pass_attention::PassAttention;
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, DeltaChunkInputs, EngineError, StepRow, f, fail, launch_delta_group,
};

use super::{Bf16, NvidiaStreamEngine, Q8, R, ROUTED_TILINGS, Residual, StreamMatrix, StreamMixer};

/// The refusal of a row past the dense attention's reach.
pub(crate) const INDEXER_NOT_WRITTEN: &str = "the indexer is not written yet";

/// The refusal of a step before an n-gram table is attached.
pub(crate) const NO_TABLE: &str = "the n-gram table's file is not attached to the stream engine (no ABI word hands \
                                   the plugin the model's file yet)";

/// The rows a chunk needs before the convolution runs its chunk form (the hybrid engine's threshold).
const CONV_CHUNK_ROWS: u32 = 16;

/// How a pass runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoutedStreamPass {
    /// The prompt delta rule (a prompt word, one row a seat included).
    pub(crate) prompt: bool,
    /// Whether the head runs (a headless prompt chunk computes no logits).
    pub(crate) head: bool,
}

/// A grid of `n` elements, 256 threads a block.
const fn elements(n: u32) -> [u32; 3] {
    [n.div_ceil(256), 1, 1]
}

/// A `Q8_0` product's weights, whole or a run of its rows.
struct Q8Rows<'a> {
    codes: Arg<'a>,
    scales: Arg<'a>,
    k: u32,
    n: u32,
}

impl Q8 {
    fn whole(&self) -> Q8Rows<'_> {
        Q8Rows {
            codes: Arg::Ptr(&self.codes),
            scales: Arg::Ptr(&self.scales),
            k: self.k,
            n: self.n,
        }
    }
}

impl NvidiaStreamEngine {
    /// **One pass over `rows`**, `per_seat` consecutive rows of one seat each: everything admitted before any effect
    /// (seats, positions, the dense attention's reach, the prompt rule's group origin, the table), then the rows
    /// written and the launches queued and waited for. The seats' n-gram histories advance with the pass.
    ///
    /// # Errors
    /// A refused pass (by name, with no effect), or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn pass(&mut self, rows: &[StepRow], per_seat: usize, how: RoutedStreamPass) -> R<()> {
        let m = rows.len();
        if m == 0 {
            return Err(EngineError("a pass of no row".into()));
        }
        if per_seat == 0 || !m.is_multiple_of(per_seat) {
            return Err(EngineError(format!(
                "{m} rows are not whole seats of {per_seat}"
            )));
        }
        if m > self.limits.max_rows {
            return Err(EngineError(format!(
                "{m} rows are past the engine's {}",
                self.limits.max_rows
            )));
        }
        let seats = m / per_seat;
        let reach = self.shape.dense_attention_positions();
        let positions = (self.limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize) as u32;
        for chunk in rows.chunks(per_seat) {
            if chunk
                .windows(2)
                .any(|w| w[1].slot != w[0].slot || w[1].position != w[0].position + 1)
            {
                return Err(EngineError(
                    "a chunk is not one seat's tokens at consecutive positions".into(),
                ));
            }
        }
        let mut seen = vec![false; self.limits.seats];
        for row in rows.iter().step_by(per_seat) {
            let slot = row.slot as usize;
            match seen.get_mut(slot) {
                None => return Err(EngineError(format!("seat {slot} is outside the engine's"))),
                Some(true) => {
                    return Err(EngineError(format!("seat {slot} has two runs in one pass")));
                }
                Some(held) => *held = true,
            }
        }
        for row in rows {
            if row.position >= reach {
                return Err(EngineError(format!(
                    "position {} is past the dense attention's {reach}: {INDEXER_NOT_WRITTEN}",
                    row.position
                )));
            }
            if row.position >= positions {
                return Err(EngineError(format!(
                    "position {} is past the engine's {positions}",
                    row.position
                )));
            }
            if row.token >= self.shape.engine.vocabulary {
                return Err(EngineError(format!(
                    "token {} is past the vocabulary",
                    row.token
                )));
            }
        }
        let prompt = how.prompt || per_seat > 1;
        if prompt {
            let group = tenta_schedule::DELTA_GROUP_TOKENS as u32;
            if let Some(first) = rows
                .iter()
                .step_by(per_seat)
                .map(|row| row.position)
                .find(|first| !first.is_multiple_of(group))
            {
                return Err(EngineError(format!(
                    "group-origin: a prompt run of a recurrent model starts at position {first}, not a multiple of \
                     {group}: the prompt delta rule's groups start where its launch starts"
                )));
            }
        }
        // every block a row reaches is the pool's
        let pool = self.limits.pool_blocks as u32;
        for row in rows {
            let table = &self.tables[row.slot as usize * self.limits.max_blocks..];
            let blocks = (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1;
            if let Some(block) = table[..blocks].iter().find(|block| **block >= pool) {
                return Err(EngineError(format!(
                    "seat {} names block {block} past the pool's {pool}",
                    row.slot
                )));
            }
        }
        if self.table.rows.is_none() {
            return Err(EngineError(NO_TABLE.into()));
        }
        let missing = self.pages_missing(
            &rows
                .iter()
                .step_by(per_seat)
                .map(|r| r.slot as usize)
                .collect::<Vec<_>>(),
        );
        if missing > self.free_pages() {
            return Err(EngineError(crate::engine::NO_STATE_PAGE.into()));
        }
        // the host's rows: the stream, the n-gram table rows, the ids and the seats' runs
        let (hidden, branches) = (
            self.shape.engine.hidden as usize,
            self.shape.branches as usize,
        );
        let stream_width = hidden * branches;
        let mut stream = vec![0_f32; m * stream_width];
        let mut row_values = vec![0_f32; hidden];
        for (row, values) in rows.iter().zip(stream.chunks_mut(stream_width)) {
            self.embedding_row(row.token, &mut row_values)?;
            for branch in values.chunks_mut(hidden) {
                branch.copy_from_slice(&row_values);
            }
        }
        let mut histories = self
            .histories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let table_bytes = self.gather_table_rows(rows, &mut histories)?;
        // the seats' pages, taken now (admitted above)
        let mut pages = Vec::with_capacity(seats);
        for row in rows.iter().step_by(per_seat) {
            pages.push(self.page_for(row.slot as usize)?);
        }
        let words = |values: &mut dyn Iterator<Item = u32>| -> Vec<u8> {
            values.flat_map(u32::to_le_bytes).collect()
        };
        let b = &self.buffers;
        let put = |buffer: &DeviceBuffer, bytes: &[u8]| -> R<()> {
            buffer
                .view(0, bytes.len())
                .and_then(|view| view.write(bytes))
                .map_err(fail)
        };
        put(
            &b.stream,
            &stream
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        // the table's rows after the embedding's, before layer 0's kernels (the seam the overlap is measured at)
        self.upload_table_rows(&table_bytes)?;
        put(&b.ids, &words(&mut rows.iter().map(|r| r.token)))?;
        put(&b.pos, &words(&mut rows.iter().map(|r| r.position)))?;
        put(&b.lens, &words(&mut rows.iter().map(|r| r.position + 1)))?;
        put(&b.pages, &words(&mut pages.iter().copied()))?;
        put(
            &b.starts,
            &words(&mut (0..seats).map(|s| (s * per_seat) as u32)),
        )?;
        put(&b.counts, &words(&mut (0..seats).map(|_| per_seat as u32)))?;
        let max_blocks = self.limits.max_blocks;
        put(
            &b.table,
            &words(&mut rows.iter().flat_map(|row| {
                let at = row.slot as usize * max_blocks;
                self.tables[at..at + max_blocks].iter().copied()
            })),
        )?;
        let firsts: Vec<u32> = rows.iter().step_by(per_seat).map(|r| r.position).collect();
        let shape = Shape {
            m: m as u32,
            seats: seats as u32,
            per: per_seat as u32,
            prompt,
        };
        for (index, layer) in self.layers.iter().enumerate() {
            if index == self.shape.table_layer {
                self.ngram(shape)?;
            }
            self.read(&layer.attn, shape.m, true)?;
            match &layer.mixer {
                StreamMixer::Gdn(gdn) => self.gdn(gdn, shape)?,
                StreamMixer::Qsa(qsa) => self.qsa(qsa, shape, &firsts)?,
            }
            self.write(shape.m)?;
            self.read(&layer.ffn, shape.m, true)?;
            self.routed(&layer.routed, shape.m)?;
            self.write(shape.m)?;
        }
        if how.head {
            self.head(shape)?;
        }
        self.stream.synchronize().map_err(fail)?;
        *self
            .histories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = histories;
        self.last_per_seat = if how.head { per_seat } else { 0 };
        self.last_seats = if how.head { seats } else { 0 };
        Ok(())
    }

    /// **The n-gram table's rows of a pass, gathered on the host** (`tenta_ngram`): each row's `heads` table rows by the
    /// hash of its seat's history (`histories`, advanced by the row's token), read from the table's file through the
    /// system's file cache (the table is never placed on the card), `heads x 72` bytes a row in row order. The one
    /// function that gathers: what overlaps the pass's work before the n-gram layer is measured around it.
    ///
    /// # Errors
    /// No table attached, a row past the table, or a failed read.
    pub(crate) fn gather_table_rows(
        &mut self,
        rows: &[StepRow],
        histories: &mut [super::SeatHistory],
    ) -> R<Vec<u8>> {
        let mut indices = Vec::with_capacity(rows.len() * self.shape.table_heads as usize);
        for row in rows {
            self.table.gather.rows_of(
                row.token,
                &mut histories[row.slot as usize].ngram,
                &mut indices,
            );
        }
        let table_rows = self.table.gather.hash().table_rows();
        if let Some(past) = indices.iter().find(|index| **index >= table_rows) {
            return Err(EngineError(format!("n-gram row {past} is past the table")));
        }
        let row_bytes = self.table.gather.row_bytes();
        let mut bytes = vec![0_u8; indices.len() * row_bytes];
        self.table
            .rows
            .as_mut()
            .ok_or(NO_TABLE)?
            .read_rows(&indices, row_bytes, &mut bytes)
            .map_err(|error| EngineError(format!("the n-gram table's read: {error}")))?;
        Ok(bytes)
    }

    /// **The gathered rows written into the step's staging** (`table_rows`, the few kilobytes a pass's rows take), which
    /// the n-gram layer's decode reads. The one function that uploads: today a plain write ordered before the pass's
    /// launches; an asynchronous copy on the step's stream (after the embedding's, before layer 0) is the overlap's seam.
    ///
    /// # Errors
    /// Rows past the staging, or a driver refusal.
    pub(crate) fn upload_table_rows(&self, bytes: &[u8]) -> R<()> {
        self.buffers
            .table_rows
            .view(0, bytes.len())
            .and_then(|view| view.write(bytes))
            .map_err(fail)
    }

    /// `out = w x` over `m` rows of `Q8_0` activations.
    fn q8(&self, w: &Q8Rows<'_>, x: [Arg<'_>; 2], out: Arg<'_>, m: u32) -> R<()> {
        let groups = q8_gemm::token_groups(m);
        let c = q8_gemm::gemm_launch_config(w.k, w.n, m, groups).ok_or("q8 product launch")?;
        let [codes, scale] = x;
        self.kernels.q8_gemm[groups as usize - 1].launch(
            c.grid,
            c.block,
            0,
            &[
                w.codes,
                w.scales,
                codes,
                scale,
                out,
                Arg::U32(w.k),
                Arg::U32(w.n),
                Arg::U32(m),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// The `Q8_0` activations of `m` rows of `k` values.
    fn quantise(
        &self,
        x: Arg<'_>,
        codes: &DeviceBuffer,
        scale: &DeviceBuffer,
        k: u32,
        m: u32,
    ) -> R<()> {
        let c = q8_gemm::quantize_launch_config(k, m).ok_or("q8 quantise launch")?;
        self.kernels.q8_quant.launch(
            c.grid,
            c.block,
            0,
            &[
                x,
                Arg::Ptr(codes),
                Arg::Ptr(scale),
                Arg::U32(k),
                Arg::U32(m),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// `out = w x` over `m` rows of `f32` activations (`BF16` weights), or a run of its rows.
    fn bf16(&self, w: Arg<'_>, (k, n): (u32, u32), x: Arg<'_>, out: Arg<'_>, m: u32) -> R<()> {
        let c = bf16_gemm::launch_config(k, n, m).map_err(|e| EngineError(format!("{e:?}")))?;
        self.kernels.bf16_gemm.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[w, x, out, Arg::U32(k), Arg::U32(n), Arg::U32(m)],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// A residual product of `n`'s normed stream or the low-rank values (`x` `f32`, `codes` its `Q8_0` form).
    fn product(
        &self,
        w: &StreamMatrix,
        x: &DeviceBuffer,
        codes: [&DeviceBuffer; 2],
        out: &DeviceBuffer,
        m: u32,
    ) -> R<()> {
        match w {
            StreamMatrix::Q8(w) => self.q8(
                &w.whole(),
                [Arg::Ptr(codes[0]), Arg::Ptr(codes[1])],
                Arg::Ptr(out),
                m,
            ),
            StreamMatrix::Bf16(Bf16 { w, k, n }) => {
                self.bf16(Arg::Ptr(w), (*k, *n), Arg::Ptr(x), Arg::Ptr(out), m)
            }
        }
    }

    /// **The gated residual's read** of `res` over `m` rows: the grouped norm, `[down | inject]`, the mix's
    /// activations and the write scalars (`injects`: the branches, none for the final mixer), `up`, and the block
    /// input `x` with its `Q8_0` activations.
    fn read(&self, res: &Residual, m: u32, injects: bool) -> R<()> {
        let b = &self.buffers;
        let (hidden, branches, rank) = (
            self.shape.engine.hidden,
            self.shape.branches,
            self.shape.rank,
        );
        let eps = self.shape.engine.eps;
        let q8 = res.down_inject.q8();
        let c =
            stream_residual::norm_launch_config(m, branches, hidden).ok_or("stream norm launch")?;
        let mut args = vec![Arg::Ptr(&b.stream), Arg::Ptr(&res.norm), Arg::Ptr(&b.n)];
        if q8 {
            args.extend([Arg::Ptr(&b.n_codes), Arg::Ptr(&b.n_scale)]);
        }
        args.extend([Arg::U32(hidden), f(eps)]);
        self.kernels.norm[usize::from(q8)].launch(c.grid, c.block, 0, &args, Some(&self.stream))?;
        self.product(&res.down_inject, &b.n, [&b.n_codes, &b.n_scale], &b.di, m)?;
        let up_q8 = res.up.q8();
        let c = stream_residual::row_launch_config(m, rank, if injects { branches } else { 0 })
            .ok_or("stream mix launch")?;
        let mut args = vec![Arg::Ptr(&b.di), Arg::Ptr(&b.low)];
        if up_q8 {
            args.extend([Arg::Ptr(&b.low_codes), Arg::Ptr(&b.low_scale)]);
        }
        args.extend([
            Arg::Ptr(&b.scalars),
            Arg::U32(rank),
            Arg::U32(if injects { branches } else { 0 }),
            Arg::U32(branches),
            Arg::U32(res.down_inject.n()),
        ]);
        self.kernels.mix_scalars[usize::from(up_q8)].launch(
            c.grid,
            c.block,
            0,
            &args,
            Some(&self.stream),
        )?;
        self.product(&res.up, &b.low, [&b.low_codes, &b.low_scale], &b.up, m)?;
        let c = stream_residual::element_launch_config(m, hidden, branches)
            .ok_or("stream read launch")?;
        self.kernels.mix_read.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.up),
                Arg::Ptr(&b.n),
                Arg::Ptr(&b.x),
                Arg::Ptr(&b.x_codes),
                Arg::Ptr(&b.x_scale),
                Arg::U32(hidden),
                Arg::U32(branches),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **The gated residual's write**: `R_b += y s_b`.
    fn write(&self, m: u32) -> R<()> {
        let b = &self.buffers;
        let (hidden, branches) = (self.shape.engine.hidden, self.shape.branches);
        let c = stream_residual::element_launch_config(m, hidden, branches)
            .ok_or("stream write launch")?;
        self.kernels.write.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.stream),
                Arg::Ptr(&b.y),
                Arg::Ptr(&b.scalars),
                Arg::U32(hidden),
                Arg::U32(branches),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **The n-gram layer**: the table rows decoded with their `Q8_0` form, `K` and `V`, the gate and its norm, and
    /// the convolution over each seat's history added to the stream.
    fn ngram(&self, s: Shape) -> R<()> {
        let b = &self.buffers;
        let g = &self.ngram;
        let (hidden, branches) = (self.shape.engine.hidden, self.shape.branches);
        let values = self.shape.table_values();
        let blocks = s.m * values / 32;
        let c = stream_ngram::decode_launch_config(blocks).ok_or("n-gram decode launch")?;
        self.kernels.ngram_decode.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.table_rows),
                Arg::Ptr(&b.e),
                Arg::Ptr(&b.e_codes),
                Arg::Ptr(&b.e_scale),
                Arg::U32(blocks),
            ],
            Some(&self.stream),
        )?;
        let e = [Arg::Ptr(&b.e_codes), Arg::Ptr(&b.e_scale)];
        self.q8(&g.key.whole(), e, Arg::Ptr(&b.keys), s.m)?;
        let e = [Arg::Ptr(&b.e_codes), Arg::Ptr(&b.e_scale)];
        self.q8(&g.value.whole(), e, Arg::Ptr(&b.value), s.m)?;
        let c =
            stream_ngram::gate_launch_config(s.m, branches, hidden).ok_or("n-gram gate launch")?;
        self.kernels.ngram_gate.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.keys),
                Arg::Ptr(&b.value),
                Arg::Ptr(&b.stream),
                Arg::Ptr(&g.norm_key),
                Arg::Ptr(&g.norm_query),
                Arg::Ptr(&g.norm_conv),
                Arg::Ptr(&b.gated),
                Arg::Ptr(&b.normed),
                Arg::U32(hidden),
                f(self.shape.engine.eps),
            ],
            Some(&self.stream),
        )?;
        let channels = self.shape.stream_width();
        let c = stream_ngram::conv_launch_config(s.seats, channels).ok_or("n-gram conv launch")?;
        self.kernels.ngram_conv.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.gated),
                Arg::Ptr(&b.normed),
                Arg::Ptr(&b.stream),
                Arg::Ptr(&g.history),
                Arg::Ptr(&g.history),
                Arg::Ptr(&b.pages),
                Arg::Ptr(&b.pages),
                Arg::Ptr(&b.starts),
                Arg::Ptr(&b.counts),
                Arg::Ptr(&g.conv),
                Arg::U32(channels),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **A GDN mixer**: `[q k v | z]` and `[beta | alpha]`, the causal convolution, the delta rule with its sigmoid
    /// output gate (the prompt rule over a prompt pass), and `ssm_out` into `y`.
    fn gdn(&self, gdn: &super::Gdn, s: Shape) -> R<()> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let channels = crate::engine::channels(e);
        let inner = e.value_heads * e.width;
        let hidden = e.hidden;
        let w = &gdn.qkv_gate;
        let (codes_row, scale_row) = (w.k as usize, w.k as usize / 32 * 4);
        let qkv_codes = view(&w.codes, 0, channels, codes_row)?;
        let qkv_scales = view(&w.scales, 0, channels, scale_row)?;
        let z_codes = view(&w.codes, channels, inner, codes_row)?;
        let z_scales = view(&w.scales, channels, inner, scale_row)?;
        let x = || [Arg::Ptr(&b.x_codes), Arg::Ptr(&b.x_scale)];
        self.q8(
            &Q8Rows {
                codes: Arg::View(&qkv_codes),
                scales: Arg::View(&qkv_scales),
                k: hidden,
                n: channels,
            },
            x(),
            Arg::Ptr(&b.mixed),
            s.m,
        )?;
        self.q8(
            &Q8Rows {
                codes: Arg::View(&z_codes),
                scales: Arg::View(&z_scales),
                k: hidden,
                n: inner,
            },
            x(),
            Arg::Ptr(&b.z),
            s.m,
        )?;
        let heads = e.value_heads;
        let beta_w = view(&gdn.beta_alpha.w, 0, heads, hidden as usize * 2)?;
        let alpha_w = view(&gdn.beta_alpha.w, heads, heads, hidden as usize * 2)?;
        self.bf16(
            Arg::View(&beta_w),
            (hidden, heads),
            Arg::Ptr(&b.x),
            Arg::Ptr(&b.beta),
            s.m,
        )?;
        self.bf16(
            Arg::View(&alpha_w),
            (hidden, heads),
            Arg::Ptr(&b.x),
            Arg::Ptr(&b.alpha),
            s.m,
        )?;
        let conv_args = [
            Arg::Ptr(&b.mixed),
            Arg::Ptr(&gdn.window),
            Arg::Ptr(&b.pages),
            Arg::Ptr(&gdn.conv),
            Arg::Ptr(&b.conv_out),
            Arg::U32(e.taps),
            Arg::U32(channels),
            Arg::U32(s.seats),
            Arg::U32(s.per),
        ];
        if s.per >= CONV_CHUNK_ROWS {
            let c = recurrence::conv_chunk_launch_config(s.seats, s.per, channels)
                .ok_or("conv launch")?;
            self.kernels
                .conv_chunk
                .launch(c.grid, c.block, 0, &conv_args, Some(&self.stream))?;
            let w = recurrence::conv_commit_launch_config(s.seats, e.taps, channels)
                .ok_or("conv launch")?;
            self.kernels.conv_commit.launch(
                w.grid,
                w.block,
                0,
                &[
                    Arg::Ptr(&b.mixed),
                    Arg::Ptr(&gdn.window),
                    Arg::Ptr(&b.pages),
                    Arg::U32(e.taps),
                    Arg::U32(channels),
                    Arg::U32(s.seats),
                    Arg::U32(s.per),
                ],
                Some(&self.stream),
            )?;
        } else {
            let c = recurrence::conv_launch_config(s.seats, channels).ok_or("conv launch")?;
            self.kernels
                .conv
                .launch(c.grid, c.block, 0, &conv_args, Some(&self.stream))?;
        }
        if s.prompt {
            launch_delta_group(
                &self.kernels.delta_group,
                e,
                &DeltaChunkInputs {
                    conv_out: Arg::Ptr(&b.conv_out),
                    z: Arg::Ptr(&b.z),
                    alpha: Arg::Ptr(&b.alpha),
                    beta: Arg::Ptr(&b.beta),
                    dt_bias: Arg::Ptr(&gdn.dt_bias),
                    a: Arg::Ptr(&gdn.a),
                    norm: Arg::Ptr(&gdn.norm),
                    state: Arg::Ptr(&gdn.state),
                    slots: Arg::Ptr(&b.pages),
                    attended: Arg::Ptr(&b.attended),
                    records: None,
                },
                s.seats,
                s.per,
                &self.stream,
            )?;
        } else {
            let d = recurrence::delta_launch_config(s.seats, e.value_heads, e.width)
                .ok_or("delta launch")?;
            self.kernels.delta.launch(
                d.grid,
                d.block,
                0,
                &[
                    Arg::Ptr(&b.conv_out),
                    Arg::Ptr(&b.z),
                    Arg::Ptr(&b.alpha),
                    Arg::Ptr(&b.beta),
                    Arg::Ptr(&gdn.dt_bias),
                    Arg::Ptr(&gdn.a),
                    Arg::Ptr(&gdn.norm),
                    Arg::Ptr(&gdn.state),
                    Arg::Ptr(&b.pages),
                    Arg::Ptr(&b.attended),
                    Arg::U32(e.value_heads),
                    Arg::U32(e.key_heads),
                    Arg::U32(s.seats),
                    Arg::U32(s.per),
                    Arg::U32(crate::engine::coefficient_rows(e)),
                    f(e.eps),
                    f(1.0 / (e.width as f32).sqrt()),
                ],
                Some(&self.stream),
            )?;
        }
        self.quantise(Arg::Ptr(&b.attended), &b.a_codes, &b.a_scale, inner, s.m)?;
        self.q8(
            &gdn.out.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.y),
            s.m,
        )
    }

    /// **A dense QSA mixer**: the query with its gate, the key and the value; the head norms and the partial rotary
    /// with the keys and values written to the pool; the paged attention with the sigmoid gate; `attn_output` into `y`.
    fn qsa(&self, qsa: &super::Qsa, s: Shape, firsts: &[u32]) -> R<()> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let x = || [Arg::Ptr(&b.x_codes), Arg::Ptr(&b.x_scale)];
        self.q8(&qsa.q.whole(), x(), Arg::Ptr(&b.qfull), s.m)?;
        self.q8(&qsa.k.whole(), x(), Arg::Ptr(&b.kproj), s.m)?;
        self.q8(&qsa.v.whole(), x(), Arg::Ptr(&b.vproj), s.m)?;
        let c = attention_prep::launch_config(s.m, e.q_heads, e.kv_heads)
            .ok_or("attention prep launch")?;
        let max_blocks = self.limits.max_blocks as u32;
        self.kernels.prep.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.qfull),
                Arg::Ptr(&b.qrow),
                Arg::Ptr(&b.qgate),
                Arg::Ptr(&b.kproj),
                Arg::Ptr(&b.vproj),
                Arg::Ptr(&qsa.q_norm),
                Arg::Ptr(&qsa.k_norm),
                Arg::Ptr(&b.cos),
                Arg::Ptr(&b.sin),
                Arg::Ptr(&b.pos),
                Arg::Ptr(&qsa.k_pool),
                Arg::Ptr(&qsa.v_pool),
                Arg::Ptr(&b.table),
                Arg::U32(e.q_heads),
                Arg::U32(e.kv_heads),
                Arg::U32((e.rotary_dim / 2) as u32),
                Arg::U32(CUDA_POOL_BLOCK_POSITIONS),
                Arg::U32(max_blocks),
                f(e.eps),
            ],
            Some(&self.stream),
        )?;
        PassAttention {
            stream: &self.stream,
            fd: &self.kernels.flash,
            target: self.target,
            q: &b.qrow,
            table: &b.table,
            table_blocks: max_blocks,
            lens: &b.lens,
            work: &b.flash_work,
            out: &b.attn_out,
            gate: Some((&b.attn_gated, &b.qgate)),
            q_heads: e.q_heads,
            kv_heads: e.kv_heads,
            head_dim: e.head_dim,
            m: s.m,
            tokens_per: s.per,
            pass_firsts: firsts,
            decode_grid: &self.decode_grid,
            launched_grid: &self.launched_grid,
            prompt_tiles: s.per > 1,
            quantized: None,
            scale: 1.0 / (e.head_dim as f32).sqrt(),
            place: None,
        }
        .pass(&qsa.k_pool, &qsa.v_pool, None)?;
        let qd = e.q_heads * e.head_dim;
        self.quantise(Arg::Ptr(&b.attn_gated), &b.a_codes, &b.a_scale, qd, s.m)?;
        self.q8(
            &qsa.out.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.y),
            s.m,
        )
    }

    /// **The routed feed-forward and the shared expert** over `m` rows, into `y`.
    #[allow(clippy::too_many_lines)]
    fn routed(&self, r: &super::Routed, m: u32) -> R<()> {
        let b = &self.buffers;
        let st = &self.stream;
        let hidden = self.shape.engine.hidden;
        let (experts, top_k, width) = (
            self.shape.experts,
            self.shape.top_k,
            self.shape.expert_width,
        );
        let refusal = |e: stream_routed::RoutedShapeRefusal| EngineError(format!("{e:?}"));
        let c = stream_routed::route_launch_config(m, hidden, experts, top_k).map_err(refusal)?;
        self.kernels.route.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.x),
                Arg::Ptr(&r.router),
                Arg::Ptr(&r.shared_gate),
                Arg::Ptr(&b.route_ids),
                Arg::Ptr(&b.route_weights),
                Arg::Ptr(&b.gate_logits),
                Arg::U32(hidden),
                Arg::U32(top_k),
            ],
            Some(st),
        )?;
        let slots = m * top_k;
        let (row_tiles, groups) = stream_routed::grouped_tiling(slots, experts);
        let tiling = ROUTED_TILINGS
            .iter()
            .position(|t| *t == (row_tiles, groups))
            .ok_or("a routed tiling the engine did not load")?;
        let tokens = 8 * groups as u32;
        let c = stream_routed::group_launch_config(m, experts, top_k, tokens).map_err(refusal)?;
        self.kernels.group.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.route_ids),
                Arg::Ptr(&b.order),
                Arg::Ptr(&b.slot_of),
                Arg::Ptr(&b.offsets),
                Arg::Ptr(&b.work),
                Arg::U32(m),
                Arg::U32(top_k),
                Arg::U32(experts),
                Arg::U32(tokens),
            ],
            Some(st),
        )?;
        let kq = |e: kquant_gemm::KQuantShapeRefusal| EngineError(format!("{e:?}"));
        let c = kquant_gemm::quantize_launch_config(hidden, m).map_err(kq)?;
        self.kernels.kq_quant.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.x),
                Arg::Ptr(&b.kq_codes),
                Arg::Ptr(&b.kq_scale),
                Arg::Ptr(&b.kq_sum),
                Arg::U32(hidden),
                Arg::U32(m),
            ],
            Some(st),
        )?;
        let c = stream_routed::grouped_launch_config(
            hidden,
            2 * width,
            slots,
            experts,
            row_tiles,
            groups,
        )
        .map_err(refusal)?;
        self.kernels.gate_up[tiling].launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&r.gate_up),
                Arg::Ptr(&b.kq_codes),
                Arg::Ptr(&b.kq_scale),
                Arg::Ptr(&b.kq_sum),
                Arg::Ptr(&b.gate),
                Arg::Ptr(&b.up_slots),
                Arg::Ptr(&b.gate_up_unused),
                Arg::Ptr(&b.work),
                Arg::Ptr(&b.order),
                Arg::U32(hidden),
                Arg::U32(2 * width),
                Arg::U32(slots),
                Arg::U32(width),
                Arg::U32(width),
                Arg::U32(top_k),
            ],
            Some(st),
        )?;
        let c = kquant_gemm::quantize_launch_config(width, slots).map_err(kq)?;
        self.kernels.kq_silu_quant.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.gate),
                Arg::Ptr(&b.up_slots),
                Arg::Ptr(&b.down_codes),
                Arg::Ptr(&b.down_scale),
                Arg::Ptr(&b.down_sum),
                Arg::U32(width),
                Arg::U32(slots),
            ],
            Some(st),
        )?;
        let c =
            stream_routed::grouped_launch_config(width, hidden, slots, experts, row_tiles, groups)
                .map_err(refusal)?;
        self.kernels.down[tiling].launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&r.down),
                Arg::Ptr(&b.down_codes),
                Arg::Ptr(&b.down_scale),
                Arg::Ptr(&b.down_sum),
                Arg::Ptr(&b.expert_out),
                Arg::Ptr(&b.work),
                Arg::U32(width),
                Arg::U32(hidden),
                Arg::U32(slots),
            ],
            Some(st),
        )?;
        // the shared expert on the row's own activations
        let shared = self.shape.shared_width;
        let [gate_w, up_w, down_w] = &r.shared;
        let x = || [Arg::Ptr(&b.x_codes), Arg::Ptr(&b.x_scale)];
        self.q8(&gate_w.whole(), x(), Arg::Ptr(&b.shared_gate_out), m)?;
        self.q8(&up_w.whole(), x(), Arg::Ptr(&b.shared_up_out), m)?;
        let n = m * shared;
        self.kernels.silu.launch(
            elements(n),
            [256, 1, 1],
            0,
            &[
                Arg::Ptr(&b.shared_gate_out),
                Arg::Ptr(&b.shared_up_out),
                Arg::Ptr(&b.shared_act),
                Arg::U32(n),
            ],
            Some(st),
        )?;
        self.quantise(Arg::Ptr(&b.shared_act), &b.a_codes, &b.a_scale, shared, m)?;
        self.q8(
            &down_w.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.shared_out),
            m,
        )?;
        let c = stream_routed::combine_launch_config(m, hidden, top_k).map_err(refusal)?;
        self.kernels.combine.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.expert_out),
                Arg::Ptr(&b.slot_of),
                Arg::Ptr(&b.route_weights),
                Arg::Ptr(&b.shared_out),
                Arg::Ptr(&b.gate_logits),
                Arg::Ptr(&b.y),
                Arg::U32(hidden),
                Arg::U32(top_k),
            ],
            Some(st),
        )?;
        Ok(())
    }

    /// **The final mixer and the head** on each seat's last row: the logits of seat `s` are row `s` of `logits`.
    fn head(&self, s: Shape) -> R<()> {
        let b = &self.buffers;
        let hidden = self.shape.engine.hidden;
        self.read(&self.final_mix, s.m, false)?;
        let last = if s.per > 1 {
            let n = s.seats * hidden;
            self.kernels.gather_last.launch(
                elements(n),
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&b.x),
                    Arg::Ptr(&b.x_last),
                    Arg::U32(s.per),
                    Arg::U32(hidden),
                    Arg::U32(n),
                ],
                Some(&self.stream),
            )?;
            &b.x_last
        } else {
            &b.x
        };
        self.quantise(
            Arg::Ptr(last),
            &b.last_codes,
            &b.last_scale,
            hidden,
            s.seats,
        )?;
        self.q8(
            &self.head.whole(),
            [Arg::Ptr(&b.last_codes), Arg::Ptr(&b.last_scale)],
            Arg::Ptr(&b.logits),
            s.seats,
        )
    }

    /// **The logits of row `row` of the last step**: a seat's last row (`row % per == per - 1`).
    ///
    /// # Errors
    /// A row with no logits, or a driver refusal.
    pub(crate) fn logits_of(&self, row: usize) -> R<Vec<f32>> {
        let per = self.last_per_seat;
        if per == 0 || row % per != per - 1 || row / per >= self.last_seats {
            return Err(EngineError(format!(
                "row {row} has no logits (the last step carried {} seats of {per} rows)",
                self.last_seats
            )));
        }
        let width = self.shape.engine.vocabulary as usize;
        let mut bytes = vec![0_u8; width * 4];
        self.buffers
            .logits
            .view(row / per * width * 4, width * 4)
            .and_then(|view| view.read(&mut bytes))
            .map_err(fail)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    /// **The greedy picks of the first `rows` logit rows of the last step**, chosen on the card (`greedy_pick_f32`).
    ///
    /// # Errors
    /// More rows than the last step's seats, or a driver refusal.
    pub(crate) fn greedy(&self, rows: usize) -> R<Vec<[u32; 4]>> {
        if rows > self.last_seats {
            return Err(EngineError(format!(
                "{rows} greedy rows past the last step's {} logit rows",
                self.last_seats
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let c = greedy_pick::launch_config(rows as u32).ok_or("greedy pick launch")?;
        self.kernels.greedy.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&self.buffers.logits),
                Arg::Ptr(&self.buffers.picked),
                Arg::U32(self.shape.engine.vocabulary),
            ],
            Some(&self.stream),
        )?;
        self.stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0_u8; 16 * rows];
        self.buffers
            .picked
            .view(0, bytes.len())
            .and_then(|view| view.read(&mut bytes))
            .map_err(fail)?;
        Ok(bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect())
    }

    /// **The sampled picks of the listed rows of the last step**, drawn on the card (`SampledPicker`); a row is numbered
    /// as [`Self::logits_of`] numbers it.
    ///
    /// # Errors
    /// A row with no logits, or a driver refusal.
    pub(crate) fn sampled(
        &self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> R<Vec<[u32; 4]>> {
        let per = self.last_per_seat;
        let mut held = Vec::with_capacity(picks.len());
        for (row, params) in picks {
            let row = *row as usize;
            if per == 0 || row % per != per - 1 || row / per >= self.last_seats {
                return Err(EngineError(format!("row {row} has no logits to draw from")));
            }
            held.push(((row / per) as u32, *params));
        }
        self.sampler.pick(
            &self.stream,
            &self.buffers.logits,
            self.shape.engine.vocabulary,
            &held,
        )
    }
}

/// Rows `[first, first + rows)` of `buffer`, `bytes_a_row` bytes a row.
fn view(
    buffer: &DeviceBuffer,
    first: u32,
    rows: u32,
    bytes_a_row: usize,
) -> R<crate::driver::DeviceView<'_>> {
    buffer
        .view(first as usize * bytes_a_row, rows as usize * bytes_a_row)
        .map_err(fail)
}

/// A pass's figures.
#[derive(Clone, Copy, Debug)]
struct Shape {
    m: u32,
    seats: u32,
    per: u32,
    prompt: bool,
}
