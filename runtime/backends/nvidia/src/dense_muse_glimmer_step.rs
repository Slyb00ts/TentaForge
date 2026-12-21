// =============================================================================
// File: dense_muse_glimmer_step.rs
// Description: Muse Glimmer's forward pass on the dense engine: the walk of `muse_glimmer_step_plan`'s launches over a
//              pass's rows (the entry, each layer's q|k|v product, head preparation, attention, gated output, sandwich,
//              SwiGLU and down, the head and its multiplier), each launch given its operands; and the engine of an image
//              held in host memory, a card test's.
// Example: engine.step(&rows, 1)?; // DenseEngine::launches reaches DenseEngine::muse_glimmer_launches
// =============================================================================

//! **The walk.** [`muse_glimmer_step_plan`] states which kernel runs and in which order; this file adds each launch's
//! operands and nothing else, so the plan and the pass cannot part. The layer a launch belongs to is counted by the
//! sandwiches walked (two a layer).
//!
//! **Every row is its own.** Every launch computes a row from that row alone (the products' integer sums, the fused
//! norms and quantisers a block a token, the head preparation a block a head, the attention a row's own splits), so a
//! row's bits are the same alone and in a batch of any size, and the tiling a pass's token count picks moves no bit.
//!
//! **The maximum words.** A gated epilogue raises a token's word by an atomic maximum, so the words start at zero: one
//! memset a pass covers every layer's two words (the sigmoid gate's and the SwiGLU's) of each row, laid
//! `[layer][kind][row]` at the pass's row count.

use super::*;
use crate::driver::Arg;
use crate::emitter::kernels::paged_flash_split;
use crate::emitter::kernels::q4k_token_gemm::{fused_launch_config, known_quantize_launch_config};
use crate::engine::f;
use crate::engine::pass_attention::{NO_TIER, PassAttention, SliceAttention, WindowedPlace};
use crate::weight_fill::Pulled;
use tenta_schedule::shared_kv::RowsRead;

use super::super::layered::{elementwise_config, launch, view, view_from};

impl MuseGlimmerKernels {
    /// The loaded tile `tile` ([`muse_tiles`]).
    fn tile(&self, tile: MuseTile) -> R<&Function> {
        self.tiles
            .iter()
            .find(|(loaded, _)| *loaded == tile)
            .map(|(_, function)| function)
            .ok_or_else(|| EngineError(format!("Muse Glimmer's program loaded no tile {tile:?}")))
    }
}

impl MuseGlimmerPart {
    /// **Fills every step buffer but lane 0's origins with `byte`** ([`DenseEngine::poison_unwritten`], a card test's).
    ///
    /// # Errors
    /// A driver refusal.
    pub(in crate::dense) fn poison_buffers(&self, byte: u8) -> R<()> {
        let b = &self.buffers;
        for buffer in [
            &b.x,
            &b.update,
            &b.planes,
            &b.query,
            &b.attention,
            &b.gate_up,
            &b.codes,
            &b.sums,
            &b.scales,
            &b.maxima,
            &b.angles,
            &b.work,
        ] {
            buffer.fill(byte).map_err(fail)?;
        }
        Ok(())
    }
}

impl DenseEngine {
    /// **Queues Muse Glimmer's forward pass** for `m` rows of `per_seat` a seat: [`muse_glimmer_step_plan`]'s launches,
    /// in order, each with its operands; the head's rows as the pass's reading asks (none for [`RowsRead::None`]).
    #[allow(clippy::too_many_lines)]
    pub(in crate::dense) fn muse_glimmer_launches(
        &self,
        muse: &MuseGlimmerPart,
        m: u32,
        per_seat: usize,
        prompt: bool,
    ) -> R<()> {
        let (k, b, io, stream) = (&muse.kernels, &muse.buffers, &self.buffers, &self.stream);
        let share = &muse.share;
        let (hidden, vocabulary) = (muse.shape.hidden, muse.shape.vocabulary);
        let head = share.head_width;
        let (q_heads, kv_heads) = (share.query_heads(), share.kv_heads());
        let projected = share.projected_heads() * head;
        let feed_forward = share.feed_forward_width();
        let (plane_rows, _, _, gate_row) = share.query_plane();
        let few = m <= ROWS_INPUT_TOKENS_MOST;
        // the q|k|v product's row: q, k and v alone where the gate is its own product, else the whole plane
        let plane_row = if few { gate_row } else { plane_rows };
        let per = u32::try_from(per_seat).map_err(fail)?;
        if per == 0 || !m.is_multiple_of(per) {
            return Err(EngineError(format!(
                "a pass of {m} rows is not whole seats of {per_seat}"
            )));
        }
        // A verify can have exactly a prompt's dimensions. Only an explicit
        // prompt can use the schedule agreed before the group dispatched.
        let owner = if prompt
            && per > 1
            && let Some(plan) = &muse.rows
        {
            if plan.rows != m || plan.width != hidden {
                return Err("Muse row plan disagrees with the dispatched pass".into());
            }
            let range = &plan.ranges[share.rank];
            let rank = self
                .group
                .as_ref()
                .ok_or("a Muse row owner outside its group")?;
            Some((rank, plan, range))
        } else {
            None
        };
        let layers = muse.layers.len();
        let lanes = muse.lanes.step_lanes(&io.table, &b.origins);
        let runs = (per_seat == 1).then_some(&io.runs);
        let (eps, post_eps) = (muse.epsilon, muse.post_epsilon);
        let scale = (head as f32).powf(-0.5);
        // a grid rank's slice records and its slice's two words (`paged_flash_split::slice_words`); none elsewhere
        let slice_words = muse
            .slices
            .as_ref()
            .map(|records| -> R<_> {
                let words = paged_flash_split::slice_words(records.rank.slice, records.rank.slices)
                    .ok_or("a slice of no power of two")?;
                Ok((records, words))
            })
            .transpose()?;
        // a layer's two maximum words a row: the sigmoid gate's (kind 0) and the SwiGLU's (kind 1)
        let words = |layer: usize, kind: usize| {
            view(
                &b.maxima,
                (2 * layer + kind) * m as usize * 4,
                m as usize * 4,
            )
        };
        let codes = [Arg::Ptr(&b.codes), Arg::Ptr(&b.sums), Arg::Ptr(&b.scales)];
        let fused = |w: u32, rows: u32| {
            fused_launch_config(w, rows)
                .map_err(|refusal| EngineError(format!("a fused quantiser of {w}: {refusal:?}")))
        };
        // the norm of `x` (after `x += rms(u) · post_gain` for a sandwich) by `gain`, quantised into the codes
        let norm = |function: &Function,
                    rows: u32,
                    (x, u): (&DeviceBuffer, &DeviceBuffer),
                    (post_gain, gain): (&DeviceBuffer, &DeviceBuffer)|
         -> R<()> {
            let mut args = vec![
                Arg::Ptr(x),
                Arg::Ptr(u),
                Arg::Ptr(post_gain),
                Arg::Ptr(gain),
            ];
            args.extend(codes);
            args.extend([Arg::U32(hidden), f(eps), f(post_eps)]);
            launch(function, fused(hidden, rows)?, &args, stream)
        };
        // the rows the head reads: every row of the pass, or each seat's last
        let mut head_rows = m;
        let mut sandwiches = 0_usize;
        for step in muse_glimmer_step_plan(k.target, m, layers) {
            let index = (sandwiches / 2).min(layers.saturating_sub(1));
            let layer = muse.layers.get(index).ok_or("a program of no layer")?;
            match step {
                MuseLaunch::ZeroMaxima => {
                    view(&b.maxima, 0, 2 * layers * m as usize * 4)?
                        .fill_async(0, stream)
                        .map_err(fail)?;
                }
                MuseLaunch::Entry => {
                    launch(
                        &k.word_gather,
                        kquant_gemm::gather_launch_config(m, hidden).map_err(|refusal| {
                            EngineError(format!("the word gather: {refusal:?}"))
                        })?,
                        &[
                            Arg::Ptr(&muse.word_table),
                            Arg::Ptr(&io.ids),
                            Arg::Ptr(&b.x),
                            Arg::U32(hidden),
                            Arg::U32(vocabulary),
                        ],
                        stream,
                    )?;
                    // the rows' angles, read by every rotating layer
                    let n = m * head;
                    launch(
                        &k.gather_rows,
                        elementwise_config(n),
                        &[
                            Arg::U64(muse.angles.address),
                            Arg::Ptr(&io.pos),
                            Arg::Ptr(&b.angles),
                            Arg::U32(head),
                            Arg::U32(n),
                        ],
                        stream,
                    )?;
                    norm(
                        &k.entry_norm,
                        m,
                        (&b.x, &b.x),
                        (&layer.attention_norm, &layer.attention_norm),
                    )?;
                }
                MuseLaunch::Product { plane, tile } => {
                    // the plane read, the columns from its first byte and the rows of its output
                    let (source, at, n, rows) = match plane {
                        MusePlane::QueryKeyValue => (&layer.query, 0, gate_row, m),
                        MusePlane::QueryKeyValueGate => (&layer.query, 0, layer.query.n, m),
                        MusePlane::Gate => (
                            &layer.query,
                            gate_row as usize * runs_row_bytes(layer.query.k) as usize,
                            projected,
                            m,
                        ),
                        MusePlane::Output => (&layer.output, 0, layer.output.n, m),
                        MusePlane::GateUp => (&layer.gate_up, 0, layer.gate_up.n, m),
                        MusePlane::Down => (&layer.down, 0, layer.down.n, m),
                        MusePlane::Head => (&muse.head, 0, muse.head.n, head_rows),
                    };
                    let (weights, k_in) = (view_from(&source.weights, at)?, source.k);
                    let out = match plane {
                        MusePlane::QueryKeyValue | MusePlane::QueryKeyValueGate => &b.planes,
                        // the gated attended rows over the prepared queries, which the attention has read
                        MusePlane::Gate => &b.query,
                        MusePlane::Output | MusePlane::Down => &b.update,
                        MusePlane::GateUp => &b.gate_up,
                        MusePlane::Head => &io.logits,
                    };
                    // a row-parallel product reading a gated epilogue's rows: those rows and their words
                    let read_rows = match plane {
                        MusePlane::Output => (&b.query, words(index, 0)?),
                        _ => (&b.gate_up, words(index, 1)?),
                    };
                    let mut args = vec![Arg::View(&weights)];
                    match tile.input {
                        TileInput::Codes => args.extend(codes),
                        TileInput::Rows => {
                            args.extend([Arg::Ptr(read_rows.0), Arg::View(&read_rows.1)]);
                        }
                    }
                    args.push(Arg::Ptr(out));
                    let gate_words = match tile.epilogue {
                        TileEpilogue::Plain => None,
                        TileEpilogue::Sigmoid => Some(words(index, 0)?),
                        TileEpilogue::Silu => Some(words(index, 1)?),
                    };
                    if let Some(gate_words) = &gate_words {
                        // the sigmoid gate's attended rows (the SwiGLU reads none)
                        args.extend([Arg::Ptr(&b.attention), Arg::View(gate_words)]);
                    }
                    args.extend([Arg::U32(k_in), Arg::U32(n), Arg::U32(rows)]);
                    let (row_tiles, groups) = tile.tiling;
                    let config = tile_launch_config(k_in, n, rows, row_tiles, groups, tile.input)
                        .map_err(|refusal| {
                        EngineError(format!(
                            "Muse Glimmer's {plane:?} product of {rows} rows: {refusal:?}"
                        ))
                    })?;
                    launch(k.tile(tile)?, config, &args, stream)?;
                }
                MuseLaunch::HeadPrep => {
                    let [k_pool, v_pool] = &self.pools[layer.slot];
                    let at = layer.offset as usize * muse.element_bytes();
                    let (keys, values) = (view_from(k_pool, at)?, view_from(v_pool, at)?);
                    let (first, shift) = slice_words.map_or((0, 0), |(_, words)| words);
                    let args = [
                        Arg::Ptr(&b.planes),
                        Arg::Ptr(&layer.query_gain),
                        Arg::Ptr(&layer.key_gain),
                        Arg::Ptr(&b.angles),
                        Arg::Ptr(&b.query),
                        Arg::View(&keys),
                        Arg::View(&values),
                        Arg::Ptr(lanes.table(layer.lane)?),
                        Arg::Ptr(&io.pos),
                        Arg::Ptr(lanes.origins(layer.lane)?),
                        Arg::U32(q_heads),
                        Arg::U32(kv_heads),
                        Arg::U32(plane_row),
                        Arg::U32(muse.pitch),
                        Arg::U32(head),
                        Arg::U32(muse.pitch),
                        Arg::U32(muse.lanes.table_blocks(layer.lane, &self.limits)?),
                        Arg::U32(u32::from(layer.rotates)),
                        Arg::U32(muse.rotary_pairs),
                        f(eps),
                        Arg::U32(first),
                        Arg::U32(shift),
                    ];
                    let count = if slice_words.is_some() {
                        args.len()
                    } else {
                        args.len() - 2
                    };
                    launch(
                        &k.head_prep,
                        muse_glimmer_kernels::head_prep_launch_config(m, q_heads, kv_heads)
                            .ok_or("the head preparation's launch")?,
                        &args[..count],
                        stream,
                    )?;
                }
                MuseLaunch::Attention => {
                    let (table, origins) = (lanes.table(layer.lane)?, lanes.origins(layer.lane)?);
                    let [k_pool, v_pool] = &self.pools[layer.slot];
                    PassAttention {
                        stream,
                        fd: &k.attention,
                        target: target_of(&self.card)?,
                        q: &b.query,
                        table,
                        table_blocks: muse.lanes.table_blocks(layer.lane, &self.limits)?,
                        lens: &io.lens,
                        work: &b.work,
                        out: &b.attention,
                        gate: None,
                        q_heads,
                        kv_heads,
                        head_dim: head,
                        m,
                        tokens_per: per,
                        pass_firsts: &self.pass_firsts,
                        decode_grid: &self.decode_grid,
                        launched_grid: &self.launched_grid,
                        prompt_tiles: per > 1,
                        quantized: None,
                        scale,
                        cache_scales: None,
                        place: Some(WindowedPlace {
                            offset: layer.offset,
                            element_bytes: muse.element_bytes() as u32,
                            pitch: muse.pitch,
                            window: if layer.sliding { muse.window } else { 0 },
                            origins: origins.address(),
                            store: self.kv.read_in_place(layer.slot).unwrap_or(NO_TIER),
                        }),
                        select: None,
                        store: None,
                        runs,
                        // a grid rank's every layer leaves its slice's records, folded before the gate product
                        slice: slice_words.map(|(records, words)| SliceAttention {
                            slice: (records.rank.slice, records.rank.slices),
                            words,
                            own_first: records.rank.own_first,
                            own_heads: records.rank.own_heads,
                            own: &records.own,
                            peer: &records.peer,
                        }),
                    }
                    .pass(k_pool, v_pool, None, None)?;
                }
                MuseLaunch::FoldSlices => {
                    if muse.slices.is_some() {
                        self.muse_glimmer_fold_slices(muse, m)?;
                    }
                }
                MuseLaunch::SigmoidGateQuantize => {
                    let gates = view_from(&b.planes, gate_row as usize * 4)?;
                    let mut args = vec![Arg::View(&gates), Arg::Ptr(&b.attention)];
                    args.extend(codes);
                    args.extend([
                        Arg::U32(projected),
                        Arg::U32(plane_row),
                        Arg::U32(projected),
                    ]);
                    launch(&k.sigmoid_gate, fused(projected, m)?, &args, stream)?;
                }
                MuseLaunch::KnownQuantize => {
                    let maxima = words(index, 1)?;
                    let mut args = vec![Arg::Ptr(&b.gate_up), Arg::View(&maxima)];
                    args.extend(codes);
                    args.extend([Arg::U32(feed_forward), Arg::U32(m)]);
                    launch(
                        &k.quantize_known,
                        known_quantize_launch_config(feed_forward, m).map_err(|refusal| {
                            EngineError(format!("the known-maximum quantiser: {refusal:?}"))
                        })?,
                        &args,
                        stream,
                    )?;
                }
                MuseLaunch::GroupSum => {
                    if let Some((rank, plan, _)) = owner {
                        rank.exchange.borrow_mut().reduce_scatter(
                            &b.update,
                            plan.units(),
                            hidden * MuseRows::UNIT,
                            Some(stream),
                        )?;
                    } else {
                        self.muse_glimmer_group_sum(&b.update, hidden * m)?;
                    }
                }
                MuseLaunch::Sandwich => {
                    let after_attention = sandwiches.is_multiple_of(2);
                    let (post_gain, gain) = if after_attention {
                        (&layer.post_attention_norm, &layer.feed_forward_norm)
                    } else {
                        (
                            &layer.post_feed_forward_norm,
                            muse.layers
                                .get(index + 1)
                                .map_or(&muse.output_norm, |next| &next.attention_norm),
                        )
                    };
                    if let Some((rank, plan, range)) = owner {
                        let (lo, hi) = (range.start, range.end);
                        let offset = u64::from(lo) * u64::from(hidden);
                        let args = [
                            Arg::U64(b.x.address() + offset * 4),
                            Arg::U64(b.update.address() + offset * 4),
                            Arg::Ptr(post_gain),
                            Arg::Ptr(gain),
                            Arg::U64(b.codes.address() + offset),
                            Arg::U64(b.sums.address() + offset / u64::from(RUN.0) * 4),
                            Arg::U64(b.scales.address() + u64::from(lo) * 4),
                            Arg::U32(hidden),
                            f(eps),
                            f(post_eps),
                        ];
                        launch(&k.sandwich, fused(hidden, hi - lo)?, &args, stream)?;
                        #[cfg(test)]
                        if muse.fail_before_codes.replace(false) {
                            return Err("injected failure before gathering Muse codes".into());
                        }
                        let mut exchange = rank.exchange.borrow_mut();
                        exchange.gather(
                            &[(&b.codes, hidden * MuseRows::UNIT)],
                            plan.units(),
                            Some(stream),
                        )?;
                        exchange.gather(
                            &[(&b.sums, hidden / RUN.0 * 16), (&b.scales, 16)],
                            plan.units(),
                            Some(stream),
                        )?;
                    } else {
                        norm(&k.sandwich, m, (&b.x, &b.update), (post_gain, gain))?;
                    }
                    sandwiches += 1;
                }
                MuseLaunch::Capture { layer } => {
                    if let Some((rank, plan, _)) = owner
                        && plan.restore[layer]
                    {
                        rank.exchange.borrow_mut().gather(
                            &[(&b.x, hidden * 16)],
                            plan.units(),
                            Some(stream),
                        )?;
                    }
                    #[cfg(test)]
                    if let Some(witness) = &muse.witness
                        && (layer + 1 == layers
                            || muse
                                .drafter
                                .as_deref()
                                .is_some_and(|d| d.captures_layer(layer)))
                    {
                        let mut raw = vec![0; hidden as usize * m as usize * 4];
                        stream.synchronize().map_err(fail)?;
                        b.x.view(0, raw.len())
                            .map_err(fail)?
                            .read(&mut raw)
                            .map_err(fail)?;
                        witness.borrow_mut().push((layer, owner.is_some(), raw));
                    }
                    self.muse_glimmer_capture(muse, layer, m)?;
                }
                MuseLaunch::HeadRows => match self.read {
                    RowsRead::None => return Ok(()),
                    RowsRead::Every => {}
                    RowsRead::Last if per == 1 => {}
                    RowsRead::Last => {
                        // each seat's last row of the state into the update's rows, normed by the output norm
                        let seats = m / per;
                        let n = seats * hidden;
                        launch(
                            &k.gather_last,
                            elementwise_config(n),
                            &[
                                Arg::Ptr(&b.x),
                                Arg::Ptr(&b.update),
                                Arg::U32(per),
                                Arg::U32(hidden),
                                Arg::U32(n),
                            ],
                            stream,
                        )?;
                        norm(
                            &k.norm,
                            seats,
                            (&b.update, &b.update),
                            (&muse.output_norm, &muse.output_norm),
                        )?;
                        head_rows = seats;
                    }
                },
                MuseLaunch::LogitScale => {
                    let n = head_rows * vocabulary;
                    launch(
                        &k.logit_scale,
                        muse_glimmer_kernels::logit_scale_launch(n)
                            .ok_or("the head's multiplier")?,
                        &[Arg::Ptr(&io.logits), Arg::U32(n), f(muse.logit_scale)],
                        stream,
                    )?;
                    // the model's suppressed tokens out of every row the head answered, before any pick reads one
                    if let Some(mask) = self.suppressed.as_ref() {
                        mask.apply(&io.logits, head_rows, stream)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// **The engine of a Muse Glimmer image held whole in host memory** (a card test's): `metadata`'s records read from
    /// `weights` (span 0) and `constants` (span 1) as they lie, the program cut under `limits` and filled from them.
    ///
    /// # Errors
    /// As [`Self::cut_muse_glimmer`], a record past its span, or a pull the image does not answer.
    pub fn from_muse_glimmer(
        card: &Arc<Card>,
        metadata: &ResidentMetadata,
        (weights, constants): (&[u8], &[u8]),
        limits: EngineLimits,
    ) -> R<Self> {
        Self::cut_muse_glimmer(card, metadata, limits, (false, None), None)?.filled_with(
            &mut |name, pull| {
                let source = metadata
                    .sources
                    .iter()
                    .find(|source| source.name == name)
                    .ok_or_else(|| {
                        EngineError(format!("the Muse Glimmer image has no `{name}`"))
                    })?;
                let span = if source.destination_span == WEIGHTS_SPAN_KIND {
                    weights
                } else {
                    constants
                };
                let at = usize::try_from(source.destination_offset).map_err(fail)?;
                let length = usize::try_from(source.destination_length).map_err(fail)?;
                let bytes = span
                    .get(at..at + length)
                    .ok_or_else(|| EngineError(format!("`{name}` lies past its span")))?;
                match pull {
                    Pull::Record | Pull::F32s => Ok(Pulled::Bytes(bytes.to_vec())),
                    other => Err(EngineError(format!(
                        "`{name}`: a Muse Glimmer image answers no {other:?} pull"
                    ))),
                }
            },
        )
    }
}
