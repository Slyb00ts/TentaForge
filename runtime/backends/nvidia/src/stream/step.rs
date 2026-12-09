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
    stream_qsa, stream_residual, stream_routed,
};
use crate::engine::pass_attention::PassAttention;
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, DeltaChunkInputs, EngineError, StepRow, f, fail, launch_delta_group,
};

use super::{Bf16, NvidiaStreamEngine, Q8, R, ROUTED_TILINGS, Residual, StreamMatrix, StreamMixer};

/// The rows past which a pass's `BF16` products take the tiled product over rows rounded once (a prompt chunk); a
/// decode pass's take `bf16_gemm`, which rounds in the warp. Both answer the same bits (`bf16_gemm`'s card tests).
const TILED_BF16_FROM: u32 = 8;

/// The refusal of a step row the host staged no side rows for (ABI 78).
pub(crate) const NO_SIDE_ROWS: &str =
    "side-rows: a step row of the stream engine the host staged no n-gram rows for";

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
    /// written and the launches queued and waited for. The n-gram rows are the host's staged side rows (ABI 78).
    ///
    /// # Errors
    /// A refused pass (by name, with no effect), or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn pass(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        how: RoutedStreamPass,
    ) -> R<()> {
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
        // the host's n-gram rows of every row, in the pass's order (ABI 78): looked up now, nothing taken on a miss
        let table_bytes = self.side_rows_of(rows)?;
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
        // the stream's rows as the card reads them: each row's embedding in every branch
        let mut stream = Vec::with_capacity(m * stream_width * 4);
        let mut row_values = vec![0_f32; hidden];
        let mut row_bytes = Vec::with_capacity(hidden * 4);
        for row in rows {
            self.embedding_row(row.token, &mut row_values)?;
            row_bytes.clear();
            row_bytes.extend(row_values.iter().flat_map(|v| v.to_le_bytes()));
            for _ in 0..branches {
                stream.extend_from_slice(&row_bytes);
            }
        }
        // the seats' pages, taken now (admitted above)
        let mut pages = Vec::with_capacity(seats);
        for row in rows.iter().step_by(per_seat) {
            pages.push(self.page_for(row.slot as usize)?);
        }
        let words = |values: &mut dyn Iterator<Item = u32>| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(4 * values.size_hint().0);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes
        };
        let b = &self.buffers;
        let put = |buffer: &DeviceBuffer, bytes: &[u8]| -> R<()> {
            buffer
                .view(0, bytes.len())
                .and_then(|view| view.write(bytes))
                .map_err(fail)
        };
        put(&b.stream, &stream)?;
        // the table's rows after the embedding's, before layer 0's kernels (the seam an asynchronous copy would take)
        put(&b.table_rows, &table_bytes)?;
        put(&b.ids, &words(&mut rows.iter().map(|r| r.token)))?;
        put(&b.pos, &words(&mut rows.iter().map(|r| r.position)))?;
        put(&b.lens, &words(&mut rows.iter().map(|r| r.position + 1)))?;
        put(&b.pages, &words(&mut pages.iter().copied()))?;
        put(
            &b.starts,
            &words(&mut (0..seats).map(|s| (s * per_seat) as u32)),
        )?;
        put(&b.counts, &words(&mut (0..seats).map(|_| per_seat as u32)))?;
        // each row's seat table cut to the blocks the pass's furthest row reaches: what every kernel of the pass reads by
        // the stride it is given, a row reading no block past its own position
        let max_blocks = self.limits.max_blocks;
        let table_blocks = rows
            .iter()
            .map(|row| (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1)
            .max()
            .unwrap_or(1)
            .min(max_blocks);
        let mut table = Vec::with_capacity(m * table_blocks * 4);
        for row in rows {
            let at = row.slot as usize * max_blocks;
            for block in &self.tables[at..at + table_blocks] {
                table.extend_from_slice(&block.to_le_bytes());
            }
        }
        put(&b.table, &table)?;
        let firsts: Vec<u32> = rows.iter().step_by(per_seat).map(|r| r.position).collect();
        let shape = Shape {
            m: m as u32,
            seats: seats as u32,
            per: per_seat as u32,
            prompt,
            table_blocks: table_blocks as u32,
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
        self.last_per_seat = if how.head { per_seat } else { 0 };
        self.last_seats = if how.head { seats } else { 0 };
        Ok(())
    }

    /// **The staged side rows of a pass's rows** (ABI 78), `heads x row_bytes` bytes a row in the pass's order: a
    /// row the host staged none for is refused by name.
    ///
    /// # Errors
    /// [`NO_SIDE_ROWS`], naming the row.
    pub(crate) fn side_rows_of(&self, rows: &[StepRow]) -> R<Vec<u8>> {
        let staged = self
            .side_rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let keys = rows
            .iter()
            .map(|row| tenta_device::plugin::repr::SideRowKey {
                slot: row.slot,
                token: row.token,
                position: u64::from(row.position),
            });
        staged
            .as_ref()
            .ok_or_else(|| EngineError(NO_SIDE_ROWS.into()))?
            .rows_in_order(keys)
            .map_err(|key| {
                EngineError(format!(
                    "{NO_SIDE_ROWS} (seat {}, token {}, position {})",
                    key.slot, key.token, key.position
                ))
            })
    }

    /// `out = w x` over `m` rows of `Q8_0` activations.
    fn q8(&self, w: &Q8Rows<'_>, x: [Arg<'_>; 2], out: Arg<'_>, m: u32) -> R<()> {
        // more than one group of tokens: the tiled product, the same bits as the grouped one's (`q8_gemm`'s tests), as
        // the main engine takes it
        if let Some(c) = (m > 8)
            .then(|| q8_gemm::tiled_stages_launch_config(w.k, w.n, m, self.kernels.q8_tiled_stages))
            .flatten()
        {
            let [codes, scale] = x;
            self.kernels.q8_tiled.launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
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
            return Ok(());
        }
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

    /// **`x`'s rows rounded to `BF16` once for the tiled products that read them** (`round_rows_bf16` into `x_bf16`):
    /// a pass of more than [`TILED_BF16_FROM`] rows; `None` for a decode pass, whose products round in the warp.
    fn rounded(&self, x: &DeviceBuffer, k: u32, m: u32) -> R<Option<&DeviceBuffer>> {
        if m <= TILED_BF16_FROM {
            return Ok(None);
        }
        let pairs = k * m / 2;
        let c = bf16_gemm::round_rows_launch_config(pairs).ok_or("bf16 rounding launch")?;
        let out = &self.buffers.x_bf16;
        self.kernels.round_bf16.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(x), Arg::Ptr(out), Arg::U32(pairs)],
            Some(&self.stream),
        )?;
        Ok(Some(out))
    }

    /// `out = w x` over `m` rows of `f32` activations (`BF16` weights), or a run of its rows. `rounded`, `x`'s rows
    /// rounded by [`Self::rounded`], takes the tiled product (`bf16_gemm_tiled`, the block the weight's rows choose):
    /// the same bits as `bf16_gemm`'s at every row count (`bf16_gemm`'s card tests).
    fn bf16(
        &self,
        w: Arg<'_>,
        (k, n): (u32, u32),
        x: Arg<'_>,
        rounded: Option<&DeviceBuffer>,
        out: Arg<'_>,
        m: u32,
    ) -> R<()> {
        if let Some(rounded) = rounded {
            let block = bf16_gemm::TiledBlock::of_rows(n);
            let c = bf16_gemm::launch_config_tiled(k, n, m, block)
                .map_err(|e| EngineError(format!("{e:?}")))?;
            let at = bf16_gemm::TiledBlock::ALL
                .iter()
                .position(|b| *b == block)
                .ok_or("a tiled block the engine did not load")?;
            self.kernels.bf16_tiled[at].launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
                &[
                    w,
                    Arg::Ptr(rounded),
                    out,
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m),
                ],
                Some(&self.stream),
            )?;
            return Ok(());
        }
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
                let rounded = self.rounded(x, *k, m)?;
                self.bf16(
                    Arg::Ptr(w),
                    (*k, *n),
                    Arg::Ptr(x),
                    rounded,
                    Arg::Ptr(out),
                    m,
                )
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
        let rounded = self.rounded(&b.x, hidden, s.m)?;
        self.bf16(
            Arg::View(&beta_w),
            (hidden, heads),
            Arg::Ptr(&b.x),
            rounded,
            Arg::Ptr(&b.beta),
            s.m,
        )?;
        self.bf16(
            Arg::View(&alpha_w),
            (hidden, heads),
            Arg::Ptr(&b.x),
            rounded,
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
        let max_blocks = s.table_blocks;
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
        let select_words = self.index(qsa, s, firsts)?;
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
            select: Some((&b.select, select_words)),
        }
        .pass(&qsa.k_pool, &qsa.v_pool, None, None)?;
        let qd = e.q_heads * e.head_dim;
        self.quantise(Arg::Ptr(&b.attn_gated), &b.a_codes, &b.a_scale, qd, s.m)?;
        self.q8(
            &qsa.out.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.y),
            s.m,
        )
    }

    /// **The QSA indexer of a layer** (`stream_qsa`, ADR-0068 §9): its products of the layer's input, its rotated queries
    /// and the pooled keys of the blocks the pass closes, the seats' open blocks kept in their rings, every visible block's
    /// score and each row's selection in `select`, whose words a row it answers. At every length: below 2,051 positions
    /// every block is selected, so the attention is the dense one's, and a row's selection is its own alone or in a batch.
    fn index(&self, qsa: &super::Qsa, s: Shape, firsts: &[u32]) -> R<u32> {
        let b = &self.buffers;
        let st = Some(&self.stream);
        let shape = &self.shape;
        let rounded = self.rounded(&b.x, qsa.index_q.k, s.m)?;
        self.bf16(
            Arg::Ptr(&qsa.index_q.w),
            (qsa.index_q.k, qsa.index_q.n),
            Arg::Ptr(&b.x),
            rounded,
            Arg::Ptr(&b.index_q),
            s.m,
        )?;
        self.bf16(
            Arg::Ptr(&qsa.index_k.w),
            (qsa.index_k.k, qsa.index_k.n),
            Arg::Ptr(&b.x),
            rounded,
            Arg::Ptr(&b.index_k),
            s.m,
        )?;
        // the table's stride is the pass's; the scores' stride and the selection's words are the engine's
        let max_blocks = s.table_blocks;
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError("an indexer stride past 32 bits".into()))
        };
        let score_stride = narrow(shape.index_blocks(self.limits.max_blocks))?;
        let select_words = narrow(shape.select_words(self.limits.max_blocks))?;
        // the most indexer blocks a row of the pass sees: its furthest row's
        let most_blocks = firsts
            .iter()
            .map(|first| (first + s.per) / shape.index_block)
            .max()
            .unwrap_or(0);
        let c = stream_qsa::prep_launch_config(s.m).ok_or("indexer prep launch")?;
        self.kernels.index_prep.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.index_q),
                Arg::Ptr(&b.index_k),
                Arg::Ptr(&qsa.index_q_norm),
                Arg::Ptr(&qsa.index_k_norm),
                Arg::Ptr(&b.cos),
                Arg::Ptr(&b.sin),
                Arg::Ptr(&b.pos),
                Arg::Ptr(&b.table),
                Arg::Ptr(&b.pages),
                Arg::Ptr(&qsa.index_ring),
                Arg::Ptr(&b.index_q_rotated),
                Arg::Ptr(&qsa.index_keys),
                Arg::U32(s.per),
                Arg::U32(max_blocks),
                f(shape.engine.eps),
            ],
            st,
        )?;
        // the open blocks' raw keys, after the prep read the ring
        let c = stream_qsa::ring_launch_config(s.seats).ok_or("indexer ring launch")?;
        self.kernels.index_ring.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.index_k),
                Arg::Ptr(&b.pos),
                Arg::Ptr(&b.pages),
                Arg::Ptr(&qsa.index_ring),
                Arg::U32(s.per),
            ],
            st,
        )?;
        // a seat's tile of rows streams its keys once (a prompt chunk); a pass of one row a seat scores a row a block
        // (both answer the same bits, held by `stream_qsa`'s card tests)
        if s.per > 1 {
            let c = stream_qsa::scores_launch_config(s.seats, s.per, most_blocks)
                .ok_or("indexer scores launch")?;
            self.kernels.index_scores.launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&b.index_q_rotated),
                    Arg::Ptr(&qsa.index_keys),
                    Arg::Ptr(&b.pos),
                    Arg::Ptr(&b.table),
                    Arg::Ptr(&b.index_scores),
                    Arg::U32(s.per),
                    Arg::U32(max_blocks),
                    Arg::U32(score_stride),
                ],
                st,
            )?;
        } else {
            let c = stream_qsa::scores_row_launch_config(s.m, most_blocks)
                .ok_or("indexer row scores launch")?;
            self.kernels.index_scores_row.launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&b.index_q_rotated),
                    Arg::Ptr(&qsa.index_keys),
                    Arg::Ptr(&b.pos),
                    Arg::Ptr(&b.table),
                    Arg::Ptr(&b.index_scores),
                    Arg::U32(max_blocks),
                    Arg::U32(score_stride),
                ],
                st,
            )?;
        }
        let c = stream_qsa::select_launch_config(s.m).ok_or("indexer select launch")?;
        self.kernels.index_select.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.index_scores),
                Arg::Ptr(&b.pos),
                Arg::Ptr(&b.select),
                Arg::U32(score_stride),
                Arg::U32(select_words),
            ],
            st,
        )?;
        Ok(select_words)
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
        // the router's logits over a tile of rows, then each row's rule: one answer at every row count
        let c = stream_routed::route_logits_launch_config(m, hidden, experts).map_err(refusal)?;
        self.kernels.route_logits.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.x),
                Arg::Ptr(&r.router),
                Arg::Ptr(&r.shared_gate),
                Arg::Ptr(&b.route_logits),
                Arg::Ptr(&b.gate_logits),
                Arg::U32(hidden),
                Arg::U32(m),
            ],
            Some(st),
        )?;
        let c = stream_routed::route_rule_launch_config(m, experts, top_k).map_err(refusal)?;
        self.kernels.route_rule.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::Ptr(&b.route_logits),
                Arg::Ptr(&b.route_ids),
                Arg::Ptr(&b.route_weights),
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
    /// The pass's table stride: the blocks its furthest row reaches (`b.table` holds each row's seat table cut to it).
    table_blocks: u32,
}
