// =============================================================================
// File: pass_attention.rs
// Description: The attention of one layer of a pass over a paged key/value pool, streamed or resident: every row's
//              one-row decode attention of its own length, a prompt pass's rows in tiles that share their keys and
//              values where the decode attention keeps its base split, and, where a seat's blocks past the card are
//              staged in a ring, the three spans of its splits (the resident span over the layer's own pool, the ring
//              span over the ring, the resident tail) and the parts of a span past the ring, combined once. Its
//              inputs are device types only.
// Example: PassAttention { stream, fd, .. }.pass(k_pool, v_pool, ring, staged)?;
// =============================================================================

use super::{EngineError, FlashDecode, R, f, kv_stream, rows_of, write_target};
use crate::driver::{Arg, DeviceBuffer, Function, Stream};
use crate::emitter::kernels::{
    attention, gemma4_kernels::ActivationBlocks, kv_e4m3, paged_flash, paged_flash_decode,
    paged_flash_split,
};
use crate::kernel::Target;
use std::cell::Cell;

/// **No tier below the pools** (`paged_flash_decode`'s `tier_k`, `tier_v`, `tier_from`): every table entry is read over
/// the launch's own pools.
pub(crate) const NO_TIER: (u64, u64, u32) = (0, 0, u32::MAX);

/// **What a layer's pass attention reads and writes**: the queries, the pool table and its width, the rows' lengths, the
/// split records' workspace and the output rows, the heads and widths, the pass's rows (`m`, `tokens_per` a seat, the
/// pass's first positions) and the decode grid. `gate` is the hybrid's gated combine (its gated output and its gate
/// rows), `prompt_tiles` whether a prompt pass's rows take the tile kernel (a pass of more than one row a seat that no
/// verify or runs plan writes), `quantized` the output product's quantised rows ([`QuantisedRows`]) that the combine of
/// an ungated pass with no ring writes in place of the output, where `fd` holds that combine (the K-quant rows only
/// where the pass takes no tiles). The cuts and the summation order follow the rows' own lengths, the pass's first
/// positions, the ring's spans and the engine's own constants: the card's `target` (its split rule), the decode plan in
/// `fd`, the workspace `work` and the decode grid. A caller fills those from the engine and the card, never from the
/// batch. `scale` multiplies the scores (`1 / sqrt(head_dim)`, or 1 for Gemma 4's unscaled scores); `place`, where
/// given, is a layer of a position-major pool whose `fd` holds the windowed builds ([`WindowedPlace`]), which read `q`
/// in `f16` (`f32` otherwise). `select`, where given, is each row's selection of its key blocks and its words a row
/// (Qwen4-35B-A3B's sparse attention, `u32` `[m][select_words]`, indexed by the pass's row as `lens` is), read by the
/// selected builds an `fd` of [`selected_flash_decode`] holds (an `fd` loaded without them takes `None`): a row attends
/// the positions its selection names and its tail ([`paged_flash_decode::paged_flash_decode_split_selected_f16`]), and a
/// row whose selection names every complete block has the bits it has without one. A selection reads the layer's own
/// pools whole: a streamed round or a windowed place is refused with it. `store`, where given, is the host store read in
/// place beside the pools of a selected pass (the `Stream` engine's): the layer's keys' and values' bases in the store's
/// one mapped chunk and its first id, a table entry at or past which names a store slot read over those bases by the
/// selected decode and tile builds (`tier_k`, `tier_v`, `tier_from`), the bits the pool's; refused without a selection,
/// with a streamed round and with a windowed place (whose store is [`WindowedPlace::store`]).
#[derive(Clone, Copy)]
pub(crate) struct PassAttention<'a> {
    pub(crate) stream: &'a Stream,
    pub(crate) fd: &'a FlashDecode,
    pub(crate) target: Target,
    pub(crate) q: &'a DeviceBuffer,
    pub(crate) table: &'a DeviceBuffer,
    pub(crate) table_blocks: u32,
    pub(crate) lens: &'a DeviceBuffer,
    pub(crate) work: &'a DeviceBuffer,
    pub(crate) out: &'a DeviceBuffer,
    pub(crate) gate: Option<(&'a DeviceBuffer, &'a DeviceBuffer)>,
    pub(crate) q_heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) m: u32,
    pub(crate) tokens_per: u32,
    pub(crate) pass_firsts: &'a [u32],
    pub(crate) decode_grid: &'a Cell<u32>,
    pub(crate) launched_grid: &'a Cell<u32>,
    pub(crate) prompt_tiles: bool,
    pub(crate) quantized: Option<QuantisedRows<'a>>,
    pub(crate) scale: f32,
    /// **The layer's static cache scales** (`k_scale`, `v_scale`) where its pool is E4M3 codes and its kernels the E4M3
    /// builds (the hybrid's and the dense engine's; ADR-0050 amendment of 2026-12-16), appended to every attention
    /// launch's arguments; `None` over a half pool or a windowed place (Gemma 4's codes keep their own scales).
    pub(crate) cache_scales: Option<(f32, f32)>,
    pub(crate) place: Option<WindowedPlace>,
    pub(crate) select: Option<(&'a DeviceBuffer, u32)>,
    /// **The rows' run words** (`DenseBuffers::runs`), where a one-row pass's rows may be runs of a seat: a launch over
    /// the pools takes [`FlashDecode::stacked`] with them where the engine loaded it, every row the bits of the
    /// one-row kernel alone; `None` the one-row kernel.
    pub(crate) runs: Option<&'a DeviceBuffer>,
    pub(crate) store: Option<(u64, u64, u32)>,
    /// **A card's attention of a layer cut in sequence slices** ([`SliceAttention`]): the slice forms in `fd`, each
    /// (row, head)'s splits combined into one record of the card's slice instead of a row; `None` every other layer.
    pub(crate) slice: Option<SliceAttention<'a>>,
}

/// **A card's attention of a layer cut in sequence slices** (ADR-0049 amendment of 2026-12-12): the card's slice and the
/// slices, the slice forms' two words ([`paged_flash_split::slice_words`]), and where the records combine
/// (`paged_flash_split::paged_flash_combine_records_f32`) leaves each head's record of the card's slice: the card's own
/// heads `own_first..own_first + own_heads` to `own` (`[row][own_heads][record]`), every other head to `peer`
/// (`[row][q_heads - own_heads][record]`), records of [`paged_flash_split::slice_record_floats`]. The layer then folds
/// every slice's record of its own heads in slice order (`paged_flash_split::paged_flash_fold_slices_f32`).
#[derive(Clone, Copy)]
pub(crate) struct SliceAttention<'a> {
    pub(crate) slice: (u32, u32),
    pub(crate) words: (u32, u32),
    pub(crate) own_first: u32,
    pub(crate) own_heads: u32,
    pub(crate) own: &'a DeviceBuffer,
    pub(crate) peer: &'a DeviceBuffer,
}

/// **The one-row tensor-core attention's kernels that read a selection** of each row's key blocks over an f16 pool of
/// heads of `head_dim` under `plan` ([`PassAttention::select`]): the selected decode split and prompt tile kernels (the
/// tile the architecture's row names, `FlashSplitRule::selected_prompt`), and the plain and gated combines (the
/// combines read the records as they read any). The set a Stream engine loads where its attention layers select their
/// blocks; launched with `select: None` its kernels would read no selection words.
///
/// # Errors
/// A kernel the emitter refuses for the width, or one the card does not load.
pub(crate) fn selected_flash_decode(
    card: &std::sync::Arc<crate::driver::Card>,
    (head_dim, codes): (u32, bool),
    plan: super::FlashDecodePlan,
    keep: &mut Vec<std::sync::Arc<crate::driver::LoadedModule>>,
) -> R<FlashDecode> {
    let (t, a) = (plan.target, plan.accumulate);
    let tile = paged_flash_decode::flash_split_rule(t).selected_prompt.tile;
    let mut load = |kernel| super::load_kernel(card, super::e(kernel)?, keep);
    Ok(FlashDecode {
        decode: load(if codes {
            paged_flash_decode::paged_flash_decode_split_selected_e4m3(t, head_dim, a)
        } else {
            paged_flash_decode::paged_flash_decode_split_selected_f16(t, head_dim, a)
        })?,
        combine: load(paged_flash_split::paged_flash_combine_f32(t, head_dim, a))?,
        combine_gated: Some(load(paged_flash_split::paged_flash_combine_gated_f32(
            t, head_dim, a,
        ))?),
        combine_quantized: None,
        prompt_tiles: Some(load(if codes {
            paged_flash_split::paged_flash_prompt_split_selected_e4m3(t, head_dim, a, tile)
        } else {
            paged_flash_split::paged_flash_prompt_split_selected_f16(t, head_dim, a, tile)
        })?),
        prompt_tiles_powers_in_halves: None,
        stacked: None,
        multiprocessors: card.info().multiprocessors,
        plan,
    })
}

/// **The scaled pool's prompt tile that keeps its planes' powers in the halves** for heads of `head_dim` under `plan`
/// ([`super::FlashDecode::prompt_tiles_powers_in_halves`]), where its build differs from the one whose powers ride the
/// scales ([`paged_flash_split::code_powers_ride_the_scales`]); `None` elsewhere.
///
/// # Errors
/// A kernel the emitter refuses for the width, or one the card does not load.
pub(crate) fn code_tiles_powers_in_halves(
    card: &std::sync::Arc<crate::driver::Card>,
    (head_dim, plan): (u32, super::FlashDecodePlan),
    keep: &mut Vec<std::sync::Arc<crate::driver::LoadedModule>>,
) -> R<Option<Function>> {
    let (t, a) = (plan.target, plan.accumulate);
    if !paged_flash_split::code_powers_ride_the_scales(t, head_dim, a) {
        return Ok(None);
    }
    let kernel = paged_flash_split::paged_flash_prompt_split_e4m3(
        t,
        head_dim,
        a,
        paged_flash_split::CodePowers::Halves,
    );
    Ok(Some(super::load_kernel(card, super::e(kernel)?, keep)?))
}

/// **The output product's quantised rows a combine writes** in place of the attention's `f32` rows, the kind
/// `FlashDecode::combine_quantized` was built for.
#[derive(Clone, Copy)]
pub(crate) enum QuantisedRows<'a> {
    /// The K-quant quantiser's codes, block scales and block sums (`paged_flash_combine_quantize_f32`, no window).
    Kquant([&'a DeviceBuffer; 3]),
    /// The output product's activations in `paged_flash_combine_blocks_windowed_f32`'s form: `x_codes` and `x_blocks`,
    /// a windowed place's only.
    Blocks(ActivationBlocks, [&'a DeviceBuffer; 2]),
}

/// The rows `[first, first + count)` of a combine's activations `buffers` in `kind`'s form, rows `width` values.
fn block_views<'b>(
    kind: ActivationBlocks,
    [codes, scales]: [&'b DeviceBuffer; 2],
    width: usize,
    first: usize,
    count: usize,
) -> R<[crate::driver::DeviceView<'b>; 2]> {
    let (code_bytes, scale_bytes) = kind.row_bytes(width);
    Ok([
        byte_rows(codes, code_bytes, first, count)?,
        byte_rows(scales, scale_bytes, first, count)?,
    ])
}

/// The rows `[first, first + count)` of `buffer`, `bytes` a row.
fn byte_rows(
    buffer: &DeviceBuffer,
    bytes: usize,
    first: usize,
    count: usize,
) -> R<crate::driver::DeviceView<'_>> {
    buffer
        .view(first * bytes, count * bytes)
        .map_err(super::fail)
}

/// **A layer's place in a position-major pool and the window its rows see** (`tenta_pool_runtime::KvRows`, Gemma 4's
/// sliding layers): the attention reads the pools from their bases at `offset` elements, `pitch` elements a position,
/// through the windowed builds (`paged_flash_decode_split_windowed_f16`, `paged_flash_prompt_split_windowed_f16` and
/// `paged_flash_combine_windowed_f32`), and a row of `len` positions sees `max(0, len - window) .. len`. A prompt pass's
/// tile run is launched from the split holding its rows' least first visible position and keeps the records of its
/// splits from there (`PromptAttentionRun::Tiles::first_split`), so a chunk far past the window launches its window's
/// splits alone; the one-row kernel keeps its fixed grid from split 0. No streamed pass reads one. `origins` is the card
/// address of one `u32` a pass row: the entry its lane's table row begins at (ADR-0069 amendment of 2026-12-05,
/// NVIDIA's form), a row reading position `p` at entry `(p >> 4) - origins[row]`. `store` is the host store the layer's
/// blocks past the card are read from in place (its keys' and values' bases at the layer's pool, and its first id;
/// [`NO_TIER`] for none): a table entry at or past the first id names a store slot, read at the same offset arithmetic.
/// The refusal of a pool of E4M3 codes whose offset or pitch is no whole 16 bytes: the prompt reader copies a key's
/// codes 16 at a time (`cp.async` of 16 bytes, which a 16-byte address alone admits).
pub(crate) const CODE_POOL_OFF_16_BYTES: &str = "e4m3-pool-off-16-bytes";

/// The refusal of an attention scale whose folded form is no normal `f32`: under `f32` scores the prompt reader takes a
/// key's 16 out of the scale (`scale * log2 e / 16`), which moves no bit only while that product is a normal number.
pub(crate) const CODE_POOL_SCALE_BELOW_THE_FOLD: &str = "e4m3-pool-scale-below-the-fold";

/// The scores' scale as the prompt reader of a pool of codes folds it under `f32` scores: `scale * log2 e`, then over
/// 16, each step rounded in `f32` as the kernel rounds it (`paged_flash_split`'s `scale2`).
fn folded_code_scale(scale: f32) -> f32 {
    scale * f32::from_bits(0x3FB8_AA3B) * f32::from_bits(0x3D80_0000)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowedPlace {
    pub(crate) offset: u32,
    /// A pool element's bytes: 2 (half precision) or 1 (Gemma 4's E4M3 codes).
    pub(crate) element_bytes: u32,
    pub(crate) pitch: u32,
    pub(crate) window: u32,
    pub(crate) origins: u64,
    pub(crate) store: (u64, u64, u32),
}

impl WindowedPlace {
    /// **What a pool of codes admits before any launch** (a place of one-byte elements; a half pool admits anything
    /// here): its offset and pitch in whole 16 bytes ([`CODE_POOL_OFF_16_BYTES`]), and under `f32` scores a scale whose
    /// folded form is a normal `f32` ([`CODE_POOL_SCALE_BELOW_THE_FOLD`]; half scores keep the 16 on the keys).
    pub(crate) fn admit_codes(
        &self,
        scale: f32,
        accumulate: paged_flash::AttentionAccumulate,
    ) -> R<()> {
        if self.element_bytes != 1 {
            return Ok(());
        }
        if !self.offset.is_multiple_of(16) || !self.pitch.is_multiple_of(16) {
            return Err(format!(
                "{CODE_POOL_OFF_16_BYTES}: a pool of codes at byte {} of a pitch of {} bytes",
                self.offset, self.pitch
            )
            .into());
        }
        if accumulate != paged_flash::AttentionAccumulate::F16
            && !folded_code_scale(scale).is_normal()
        {
            return Err(format!(
                "{CODE_POOL_SCALE_BELOW_THE_FOLD}: a scale of {scale:e} over a pool of codes folds to {:e}",
                folded_code_scale(scale)
            )
            .into());
        }
        Ok(())
    }
}

impl PassAttention<'_> {
    /// **A selection reads the layer's own pools whole, and the store beside them through its selected builds alone**:
    /// a selection refused with a streamed round (`ring`) or a windowed place, and a store ([`Self::store`]) without a
    /// selection, before any launch.
    fn selection_reach(&self, ring: Option<&kv_stream::LayerRing<'_>>) -> R<()> {
        if self.select.is_some() && (ring.is_some() || self.place.is_some()) {
            return Err(
                "a selection of key blocks reads no streamed round and no windowed place".into(),
            );
        }
        if self.store.is_some() && self.select.is_none() {
            return Err(
                "a store read beside the pools is read by the selected builds of a selected pass alone".into(),
            );
        }
        Ok(())
    }

    /// The store read beside the pools ([`Self::store`]) as the selected builds' `tier_k`, `tier_v`, `tier_from`;
    /// [`NO_TIER`] without one.
    fn pools_store(&self) -> (u64, u64, u32) {
        self.store.unwrap_or(NO_TIER)
    }

    /// The rows `[from, from + count)` of the selection, with its words a row, as a launch's arguments (none without
    /// one).
    fn selection_rows(
        &self,
        from: usize,
        count: usize,
    ) -> R<Option<(crate::driver::DeviceView<'_>, u32)>> {
        self.select
            .map(|(select, words)| Ok((byte_rows(select, 4 * words as usize, from, count)?, words)))
            .transpose()
    }

    /// **The pools' bases the kernels read**: the pools themselves, or (a windowed place) views from the layer's offset.
    /// Only the plain split kernels and the plain combine take a place's arguments, so a windowed place with a gate, a
    /// quantised combine or a streamed pass (whose part launches take the ring's spans) is refused before any launch.
    fn bases<'p>(
        &self,
        k_pool: &'p DeviceBuffer,
        v_pool: &'p DeviceBuffer,
        streamed: bool,
    ) -> R<Option<[crate::driver::DeviceView<'p>; 2]>> {
        let Some(place) = self.place else {
            return Ok(None);
        };
        if streamed {
            return Err("a streamed pass reads no windowed layer of a position-major pool".into());
        }
        if self.gate.is_some() || matches!(self.quantized, Some(QuantisedRows::Kquant(_))) {
            return Err(
                "a windowed layer of a position-major pool takes no gated or K-quant combine"
                    .into(),
            );
        }
        let at = place.offset as usize * place.element_bytes as usize;
        let view = |pool: &'p DeviceBuffer| {
            pool.view(at, pool.len().saturating_sub(at))
                .map_err(super::fail)
        };
        Ok(Some([view(k_pool)?, view(v_pool)?]))
    }

    /// Bytes of a query value: a windowed place's builds read the queries in `f16` (Gemma 4's head preparation rounds
    /// them as the plain builds round an `f32` query), the plain builds in `f32`.
    fn query_bytes(&self) -> usize {
        if self.place.is_some() { 2 } else { 4 }
    }

    /// The arguments a windowed place adds after an attention kernel's own (`window`, `pitch`, and the origins from
    /// the launch's first table row `from`); none without a place.
    fn attention_tail(&self, from: usize) -> Vec<Arg<'static>> {
        self.place.map_or_else(Vec::new, |place| {
            vec![
                Arg::U32(place.window),
                Arg::U32(place.pitch),
                Arg::U64(place.origins + 4 * from as u64),
            ]
        })
    }

    /// The arguments an E4M3 build takes last: the layer's static scales ([`Self::cache_scales`]); none over a half pool.
    fn cache_tail(&self) -> Vec<Arg<'static>> {
        self.cache_scales
            .map_or_else(Vec::new, |(keys, values)| vec![f(keys), f(values)])
    }

    /// **The store a windowed place reads in place**, its bases at the layer's offset (as [`Self::bases`] places the
    /// pools'); [`NO_TIER`] without a place or a store.
    fn place_store(&self) -> (u64, u64, u32) {
        match self.place {
            Some(place) if place.store.2 != u32::MAX => {
                let at = u64::from(place.offset) * u64::from(place.element_bytes);
                (place.store.0 + at, place.store.1 + at, place.store.2)
            }
            _ => NO_TIER,
        }
    }

    /// The arguments a windowed place adds after the prompt tiles' own: [`Self::attention_tail`] from the launch's first
    /// row, then the tier's bases, first id and pitch (`tier`: the store's, [`Self::place_store`] at the pool's pitch, or
    /// a staged part's window) and the first split the run's records hold (`records_from`); none without a place.
    fn prompt_tail(
        &self,
        tier: Option<(u64, u64, u32, u32)>,
        records_from: u32,
    ) -> Vec<Arg<'static>> {
        let mut tail = self.attention_tail(0);
        if let Some(place) = self.place {
            let (keys, values, from, pitch) = tier.unwrap_or_else(|| {
                let (keys, values, from) = self.place_store();
                (keys, values, from, place.pitch)
            });
            tail.extend([
                Arg::U64(keys),
                Arg::U64(values),
                Arg::U32(from),
                Arg::U32(pitch),
                Arg::U32(records_from),
            ]);
        }
        tail
    }

    /// The arguments a windowed place adds after a combine's own: `window` and `first_split`, the first split its
    /// records hold (0 for the one-row kernel's, a tile run's own for the tiles'); none without a place.
    fn combine_tail(&self, first_split: u32) -> Vec<Arg<'static>> {
        self.place.map_or_else(Vec::new, |place| {
            vec![Arg::U32(place.window), Arg::U32(first_split)]
        })
    }

    /// The slice forms' last two arguments ([`SliceAttention::words`]); none off a sliced layer.
    fn slice_tail(&self) -> Vec<Arg<'static>> {
        self.slice.map_or_else(Vec::new, |slice| {
            vec![Arg::U32(slice.words.0), Arg::U32(slice.words.1)]
        })
    }

    /// The records combine's arguments after the windowed combine's: the card's own heads, then the slice words.
    fn slice_combine_tail(&self) -> Vec<Arg<'static>> {
        self.slice.map_or_else(Vec::new, |slice| {
            vec![
                Arg::U32(slice.own_first),
                Arg::U32(slice.own_heads),
                Arg::U32(slice.words.0),
                Arg::U32(slice.words.1),
            ]
        })
    }

    /// The rows `[first, first + count)` of a sliced layer's two record arrays (the card's heads', the others');
    /// `None` off a sliced layer.
    fn slice_views(
        &self,
        first: usize,
        count: usize,
    ) -> R<Option<(crate::driver::DeviceView<'_>, crate::driver::DeviceView<'_>)>> {
        let Some(slice) = self.slice else {
            return Ok(None);
        };
        let words = paged_flash_split::slice_record_floats(self.head_dim) as usize;
        let own = rows_of(slice.own, slice.own_heads as usize * words, first, count)?;
        let peer = rows_of(
            slice.peer,
            (self.q_heads - slice.own_heads) as usize * words,
            first,
            count,
        )?;
        Ok(Some((own, peer)))
    }

    /// **What a sliced layer's attention refuses**: a ring, a staged layer, a selection, a gate or a quantised combine
    /// (its records are folded over the slices before any row exists).
    fn slice_admits(&self, ring: bool, staged: bool) -> R<()> {
        if self.slice.is_some()
            && (ring
                || staged
                || self.select.is_some()
                || self.gate.is_some()
                || self.quantized.is_some()
                || self.place.is_none())
        {
            return Err(
                "a layer cut in sequence slices attends its own pools at its place, ungated, its records combined to its \
                 slice"
                    .into(),
            );
        }
        Ok(())
    }
}

impl PassAttention<'_> {
    /// **The one-row tensor-core attention of rows `[rows_from, rows_to)`**: rows in launches of at most `plan.rows`, the
    /// workspace reused in stream order, over an f16 or an E4M3 pool; a streamed row's splits in the spans of `ring`.
    ///
    /// `fused`: the combine writes the quantised rows (`quantized`) in place of the output, an ungated pass's only.
    ///
    /// # Errors
    /// A launch the kernels refuse, or rows past the records a seat past the ring keeps.
    pub(crate) fn decode_rows(
        &self,
        k_pool: &DeviceBuffer,
        v_pool: &DeviceBuffer,
        (rows_from, rows_to): (u32, u32),
        ring: Option<&kv_stream::LayerRing<'_>>,
        fused: bool,
    ) -> R<()> {
        let PassAttention {
            stream,
            fd,
            q: qrow,
            table: table_d,
            table_blocks: max_blocks,
            lens: len_d,
            work: flash_work,
            out: attn_out,
            gate,
            q_heads,
            kv_heads,
            head_dim,
            decode_grid,
            launched_grid,
            ..
        } = *self;
        let gated = gate.is_some();
        // an ungated pass reads no gate rows and writes no gated output
        let (attn_gated, qgate) = gate.unwrap_or((attn_out, attn_out));
        self.selection_reach(ring)?;
        self.slice_admits(ring.is_some(), false)?;
        let bases = self.bases(k_pool, v_pool, ring.is_some())?;
        // the rows in launches of at most `plan.rows`, the workspace reused in stream order
        let (plan, mut first) = (fd.plan, rows_from);
        let width = (q_heads * head_dim) as usize;
        while first < rows_to {
            let count = (rows_to - first).min(plan.rows);
            let (first_row, rows) = (first as usize, count as usize);
            let v_len = rows_of(&len_d, 1, first_row, rows)?;
            let v_out = rows_of(
                if gated { &attn_gated } else { &attn_out },
                width,
                first_row,
                rows,
            )?;
            let v_gate = rows_of(&qgate, width, first_row, rows)?;
            let grid = match decode_grid.get() {
                0 => plan.splits,
                grid => grid,
            };
            // the engine's grid is the widest of its attentions' (Gemma 4's two, each at its own key heads); the graph
            // retarget compares that figure, and this layer launches no split past its own plan's
            launched_grid.set(grid);
            let grid = grid.min(plan.splits);
            let record_floats = plan.row_floats(q_heads, head_dim);
            // the records of rows `[from, from + count)`: the chunk's of the one workspace, or (a part of a
            // seat past the ring) the rows' own, kept from part to part
            let held = ring.filter(|ring| ring.part.is_some());
            let work_of = |from: usize, count: usize| match held {
                Some(ring) => {
                    let first = from - ring.rows.0 as usize;
                    if (first + count) * record_floats > ring.records_floats {
                        return Err(EngineError(format!(
                            "decode rows to {} of {record_floats} floats past the records a seat past \
                             the ring keeps ({} floats)",
                            first + count,
                            ring.records_floats
                        )));
                    }
                    rows_of(ring.records, record_floats, first, count)
                }
                None => rows_of(&flash_work, record_floats, from - first_row, count),
            };
            // one launch over the rows' splits, or (a streamed step) for each run of rows whose ring
            // spans start at the same split, two spans of them: the first splits over the layer's own
            // pool and the rest over the ring, each from its own first split, every record in its row's
            // slots of the one workspace
            let span = |(keys, values, (tier_k, tier_v, tier_from)): (
                Arg<'_>,
                Arg<'_>,
                (u64, u64, u32),
            ),
                        (table, table_blocks): (&DeviceBuffer, u32),
                        (from, count): (usize, usize),
                        first_split: u32,
                        splits: u32|
             -> R<()> {
                let fc = paged_flash_decode::paged_flash_decode_launch_config(
                    count as u32,
                    kv_heads,
                    grid,
                )
                .ok_or("flash decode launch")?;
                let mut grid = fc.grid;
                grid[2] = splits;
                let (rows_q, rows_table, rows_len, rows_work) = (
                    byte_rows(&qrow, width * self.query_bytes(), from, count)?,
                    rows_of(table, table_blocks as usize, from, count)?,
                    rows_of(&len_d, 1, from, count)?,
                    work_of(from, count)?,
                );
                let rows_select = self.selection_rows(from, count)?;
                // a stack of a run's rows a block where the engine loaded the stacked kernel and the pass names its runs
                // (a launch over the pools: a streamed row's spans start at their own splits)
                let stacked = fd
                    .stacked
                    .as_ref()
                    .zip(self.runs)
                    .filter(|_| ring.is_none() && rows_select.is_none());
                let rows_runs = match stacked {
                    Some((_, runs)) => Some(rows_of(runs, 1, from, count)?),
                    None => None,
                };
                let mut args = vec![
                    Arg::View(&rows_q),
                    keys,
                    values,
                    Arg::View(&rows_table),
                    Arg::View(&rows_len),
                    Arg::View(&rows_work),
                    Arg::U32(q_heads),
                    Arg::U32(kv_heads),
                    Arg::U32(table_blocks),
                    Arg::U32(1),
                    Arg::U32(plan.splits),
                    Arg::U32(plan.split),
                    Arg::U32(first_split),
                    f(self.scale),
                    Arg::U64(tier_k),
                    Arg::U64(tier_v),
                    Arg::U32(tier_from),
                ];
                if let Some((select, words)) = &rows_select {
                    args.extend([Arg::View(select), Arg::U32(*words)]);
                }
                args.extend(self.attention_tail(from));
                args.extend(self.slice_tail());
                args.extend(self.cache_tail());
                match (stacked, &rows_runs) {
                    (Some((kernel, _)), Some(runs)) => {
                        args.push(Arg::View(runs));
                        kernel.launch(grid, fc.block, 0, &args, Some(stream))?;
                    }
                    _ => fd.decode.launch(grid, fc.block, 0, &args, Some(stream))?,
                }
                Ok(())
            };
            match ring {
                Some(ring) => {
                    // the pools, with the tier's bases where the step reads in place: a launch over the pool table
                    // then reads a tier id over the mapping (`kv_stream::InPlaceSpan`)
                    let pools = || {
                        (
                            Arg::Ptr(k_pool),
                            Arg::Ptr(v_pool),
                            ring.in_place.map_or(NO_TIER, |reads| {
                                (reads.keys, reads.values, reads.tier_from)
                            }),
                        )
                    };
                    let firsts = &ring.decode_first_split[first_row..first_row + rows];
                    let splits_of = &ring.row_split[first_row..first_row + rows];
                    let tails = (first_row..first_row + rows)
                        .zip(splits_of)
                        .map(|(row, split)| ring.tail_first_split(row, *split, grid))
                        .collect::<R<Vec<u32>>>()?;
                    // a row's parts read in place, in splits (none for a row that reads nothing in place)
                    let in_place_splits = (first_row..first_row + rows)
                        .zip(splits_of)
                        .map(|(row, split)| {
                            let split = (*split).max(1);
                            ring.in_place
                                .and_then(|reads| reads.parts.get(row))
                                .map_or_else(Vec::new, |parts| {
                                    parts
                                        .iter()
                                        .map(|(from, end)| {
                                            ((from / split).min(grid), (end / split).min(grid))
                                        })
                                        .collect::<Vec<(u32, u32)>>()
                                })
                        })
                        .collect::<Vec<Vec<(u32, u32)>>>();
                    let mut at = 0;
                    while at < rows {
                        let (zr, split, tail) = (firsts[at], splits_of[at], tails[at]);
                        let in_place_parts = &in_place_splits[at];
                        let run = (at..rows)
                            .take_while(|r| {
                                firsts[*r] == zr
                                    && splits_of[*r] == split
                                    && tails[*r] == tail
                                    && in_place_splits[*r] == *in_place_parts
                            })
                            .count();
                        let resident = zr.min(grid);
                        let rows_run = (first_row + at, run);
                        // a part of a span past the ring attends its own splits, the first the resident
                        // span too, the last (or the one round of the whole span) the resident tail
                        let (resident, ring_splits, tail) = match ring.part {
                            None => (resident, resident..tail.max(resident), tail),
                            Some(part) => (
                                if part.is_first { resident } else { 0 },
                                (part.first / split).min(grid)..part.end.div_ceil(split).min(grid),
                                if part.is_last { tail } else { grid },
                            ),
                        };
                        if resident > 0 {
                            span(pools(), (&table_d, max_blocks), rows_run, 0, resident)?;
                        }
                        // **the parts read in place** (the one-depth tier's file mapped): the ring splits inside the
                        // rows' parts are attended through the pool table, a card block over the pool and a tier block
                        // over the mapping, the others over the ring through the ring table. The same splits in the
                        // same records, so the combine is the copy road's.
                        let mut next = ring_splits.start;
                        let ring_end = ring_splits.end.max(ring_splits.start);
                        let over_ring = |from: u32, splits: u32| {
                            span(
                                (Arg::Ptr(ring.keys), Arg::Ptr(ring.values), NO_TIER),
                                (ring.table, ring.table_blocks),
                                rows_run,
                                from,
                                splits,
                            )
                        };
                        for &(from, end) in in_place_parts {
                            let (from, end) =
                                (from.clamp(next, ring_end), end.clamp(next, ring_end));
                            if end <= from {
                                continue;
                            }
                            if from > next {
                                over_ring(next, from - next)?;
                            }
                            span(pools(), (&table_d, max_blocks), rows_run, from, end - from)?;
                            next = end;
                        }
                        if ring_end > next {
                            over_ring(next, ring_end - next)?;
                        }
                        if grid > tail {
                            span(pools(), (&table_d, max_blocks), rows_run, tail, grid - tail)?;
                        }
                        at += run;
                    }
                    // the rows' records of every part are combined once, by the last
                    if ring.part.is_some_and(|part| !part.is_last) {
                        first += count;
                        continue;
                    }
                }
                None => {
                    let pools = match &bases {
                        Some([keys, values]) => {
                            (Arg::View(keys), Arg::View(values), self.place_store())
                        }
                        None => (Arg::Ptr(k_pool), Arg::Ptr(v_pool), self.pools_store()),
                    };
                    span(pools, (&table_d, max_blocks), (first_row, rows), 0, grid)?;
                }
            }
            let cc = paged_flash_split::paged_flash_combine_launch_config(count, q_heads, head_dim)
                .ok_or("flash decode combine launch")?;
            let records = work_of(first_row, rows)?;
            if let (true, Some(combine), Some(QuantisedRows::Blocks(kind, buffers))) =
                (fused, &fd.combine_quantized, self.quantized)
            {
                let [codes, scales] = block_views(kind, buffers, width, first_row, rows)?;
                let mut args = vec![
                    Arg::View(&records),
                    Arg::View(&v_len),
                    Arg::View(&codes),
                    Arg::View(&scales),
                ];
                args.extend([
                    Arg::U32(q_heads),
                    Arg::U32(plan.splits),
                    Arg::U32(plan.split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(q_heads),
                ]);
                args.extend(self.combine_tail(0));
                combine.launch(cc.grid, cc.block, 0, &args, Some(stream))?;
            } else if let (true, Some(combine), Some(QuantisedRows::Kquant([xq, xd, xa]))) =
                (fused, &fd.combine_quantized, self.quantized)
            {
                // the rows' blocks of the quantised arrays: `width / 32` blocks and `width` bytes a row
                let blocks = width / 32;
                combine.launch(
                    cc.grid,
                    cc.block,
                    0,
                    &[
                        Arg::View(&records),
                        Arg::View(&v_len),
                        Arg::View(&rows_of(xq, width / 4, first_row, rows)?),
                        Arg::View(&rows_of(xd, blocks, first_row, rows)?),
                        Arg::View(&rows_of(xa, blocks, first_row, rows)?),
                        Arg::U32(q_heads),
                        Arg::U32(plan.splits),
                        Arg::U32(plan.split),
                        Arg::U32(0),
                        Arg::U32(0),
                        Arg::U32(q_heads),
                    ],
                    Some(stream),
                )?;
            } else if let (true, Some(combine_gated)) = (gated, &fd.combine_gated) {
                combine_gated.launch(
                    cc.grid,
                    cc.block,
                    0,
                    &[
                        Arg::View(&records),
                        Arg::View(&v_len),
                        Arg::View(&v_out),
                        Arg::View(&v_gate),
                        Arg::U32(q_heads),
                        Arg::U32(plan.splits),
                        Arg::U32(plan.split),
                        Arg::U32(0),
                        Arg::U32(0),
                        Arg::U32(q_heads),
                    ],
                    Some(stream),
                )?;
            } else {
                // a sliced layer's combine leaves each head's record of the slice in place of its row
                let sliced = self.slice_views(first_row, rows)?;
                let mut args = vec![Arg::View(&records), Arg::View(&v_len)];
                match &sliced {
                    Some((own, peer)) => args.extend([Arg::View(own), Arg::View(peer)]),
                    None => args.push(Arg::View(&v_out)),
                }
                args.extend([
                    Arg::U32(q_heads),
                    Arg::U32(plan.splits),
                    Arg::U32(plan.split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(q_heads),
                ]);
                args.extend(self.combine_tail(0));
                args.extend(self.slice_combine_tail());
                fd.combine
                    .launch(cc.grid, cc.block, 0, &args, Some(stream))?;
            }
            first += count;
        }
        Ok(())
    }

    /// **The attention of a pass over runs of any length** (`Engine::step_runs`): each prompt run of `prompts` (its first row
    /// and its rows, in row order) as the prompt pass of its own rows, in tiles that share their keys and values, and the
    /// decode rows beside them row by row. A row has the bits of the one-row attention of its own length on either road, so
    /// a run has the bits it has alone. Row by row, a prompt row reads its whole context for itself: beside a 30K context a
    /// pass of 136 rows took 300 ms on the GB10 where one beside short prompts took 125 (Qwen3.8 27B).
    ///
    /// A streamed step's rounds are of single rows (`ring`), so each of its rows takes the one-row road.
    ///
    /// # Errors
    /// As [`Self::pass`].
    pub(crate) fn pass_of_runs(
        &self,
        k_pool: &DeviceBuffer,
        v_pool: &DeviceBuffer,
        ring: Option<&kv_stream::LayerRing<'_>>,
        prompts: &[(u32, u32)],
    ) -> R<()> {
        if ring.is_some() || self.fd.prompt_tiles.is_none() {
            self.pass(k_pool, v_pool, ring, None)?;
            return Ok(());
        }
        let decode = |from: u32, to: u32| {
            if from < to {
                self.decode_rows(k_pool, v_pool, (from, to), None, false)
            } else {
                Ok(())
            }
        };
        let width = (self.q_heads * self.head_dim) as usize;
        let mut done = 0;
        for &(first, rows) in prompts.iter().filter(|(_, rows)| *rows > 1) {
            decode(done, first)?;
            done = first + rows;
            let alone = |buffer: &DeviceBuffer, row_bytes: usize| {
                buffer
                    .alias(first as usize * row_bytes, rows as usize * row_bytes)
                    .map_err(super::fail)
            };
            let (q, table, lens, out) = (
                alone(self.q, width * self.query_bytes())?,
                alone(self.table, self.table_blocks as usize * 4)?,
                alone(self.lens, 4)?,
                alone(self.out, width * 4)?,
            );
            let gate = self
                .gate
                .map(|(gated, rows)| R::Ok((alone(gated, width * 4)?, alone(rows, width * 4)?)))
                .transpose()?;
            PassAttention {
                q: &q,
                table: &table,
                lens: &lens,
                out: &out,
                gate: gate.as_ref().map(|(gated, rows)| (gated, rows)),
                m: rows,
                tokens_per: rows,
                pass_firsts: &self.pass_firsts[first as usize..=first as usize],
                prompt_tiles: true,
                quantized: None,
                ..*self
            }
            .pass(k_pool, v_pool, None, None)?;
        }
        decode(done, self.m)
    }

    /// **The attention of a pass in which every row has the bits of the one-row decode attention of its own length**: a
    /// prompt pass's rows in tiles of 64 that share their keys and values where the decode attention keeps its base
    /// split, the others row by row, over the rows `[lo, hi)` of the pass (a round of a streamed step, or every row).
    /// Answers whether the combines wrote the quantised rows (`quantized`) in place of the output: every combine of the
    /// pass or none. `staged` is a staged pass's layer (`staged_reads`): a tile run over the split its parts were cut for
    /// attends them out of the staging windows, the same splits' records as the run's one launch.
    ///
    /// # Errors
    /// As [`Self::decode_rows`]; a staged part's copy refused.
    pub(crate) fn pass(
        &self,
        k_pool: &DeviceBuffer,
        v_pool: &DeviceBuffer,
        ring: Option<&kv_stream::LayerRing<'_>>,
        staged: Option<&super::staged_reads::StagedLayer<'_>>,
    ) -> R<bool> {
        let PassAttention {
            stream,
            fd,
            target,
            q: qrow,
            table: table_d,
            table_blocks: max_blocks,
            lens: len_d,
            work: flash_work,
            out: attn_out,
            gate,
            q_heads,
            kv_heads,
            head_dim,
            m,
            tokens_per,
            pass_firsts,
            prompt_tiles,
            ..
        } = *self;
        let gated = gate.is_some();
        // an ungated pass reads no gate rows and writes no gated output
        let (attn_gated, qgate) = gate.unwrap_or((attn_out, attn_out));
        self.selection_reach(ring)?;
        self.slice_admits(ring.is_some(), staged.is_some())?;
        let (lo, hi) = ring.map_or((0, m), |ring| ring.rows);
        // the activation blocks' combine is the windowed build, so a windowed place's alone
        let quantized = match self.quantized {
            Some(QuantisedRows::Kquant(_)) => true,
            Some(QuantisedRows::Blocks(..)) => self.place.is_some(),
            None => false,
        };
        let fused_by = |quantized: bool| {
            ring.is_none() && gate.is_none() && quantized && fd.combine_quantized.is_some()
        };
        let Some(tiles) = fd.prompt_tiles.as_ref().filter(|_| prompt_tiles) else {
            let fused = fused_by(quantized);
            self.decode_rows(k_pool, v_pool, (lo, hi), ring, fused)?;
            return Ok(fused);
        };
        // a layer of codes whose scales the planes' powers cannot ride takes the tile that keeps them in the halves
        let tiles = match (self.cache_scales, fd.prompt_tiles_powers_in_halves.as_ref()) {
            (Some((k_scale, _)), Some(in_halves))
                if paged_flash_split::CodePowers::of_layer(self.scale, k_scale)
                    == paged_flash_split::CodePowers::Halves =>
            {
                in_halves
            }
            _ => tiles,
        };
        // a pass of tiles writes the activation blocks alone (the K-quant combine has no tile road)
        let blocks = match self.quantized {
            Some(QuantisedRows::Blocks(kind, buffers)) if fused_by(quantized) => {
                Some((kind, buffers))
            }
            _ => None,
        };
        let width = (q_heads * head_dim) as usize;
        if let Some(place) = self.place {
            place.admit_codes(self.scale, fd.plan.accumulate)?;
        }
        let bases = self.bases(k_pool, v_pool, ring.is_some())?;
        let pools = || match &bases {
            Some([keys, values]) => (Arg::View(keys), Arg::View(values)),
            None => (Arg::Ptr(k_pool), Arg::Ptr(v_pool)),
        };
        // a selecting pass's tiles and cut are the architecture's row; every other pass's tile is 64 rows of a head
        let selected = self
            .select
            .map(|_| paged_flash_decode::flash_split_rule(target).selected_prompt);
        let prompt_tile = selected.map_or(paged_flash_split::PromptTile::Rows, |rule| rule.tile);
        if prompt_tile == paged_flash_split::PromptTile::Folded
            && q_heads != kv_heads * paged_flash_split::FOLDED_HEADS
        {
            return Err(format!(
                "the folded prompt tile holds {} query heads a key head, not {q_heads} over {kv_heads}",
                paged_flash_split::FOLDED_HEADS
            )
            .into());
        }
        for run in paged_flash_split::prompt_runs(
            target,
            tokens_per,
            pass_firsts,
            kv_heads,
            (head_dim, fd.plan.accumulate),
            (
                self.place.map_or(0, |place| place.window),
                selected,
                self.slice.map(|slice| slice.slice),
            ),
            flash_work.len() / 4,
        ) {
            match run {
                paged_flash_split::PromptAttentionRun::Rows { first_row, rows } => {
                    let (from, to) = (first_row.max(lo), (first_row + rows).min(hi));
                    if from < to {
                        self.decode_rows(k_pool, v_pool, (from, to), ring, blocks.is_some())?;
                    }
                }
                paged_flash_split::PromptAttentionRun::Tiles {
                    first_tile,
                    tiles: count,
                    first_row,
                    rows,
                    splits,
                    split,
                    first_split,
                } => {
                    // the run's rows and tiles within `[lo, hi)` (a round holds whole seats, so whole tiles)
                    let (from, to) = (first_row.max(lo), (first_row + rows).min(hi));
                    if from >= to {
                        continue;
                    }
                    let tps = tokens_per.div_ceil(prompt_tile.rows());
                    let tile_row = |at: u32| at / tps * tokens_per + at % tps * prompt_tile.rows();
                    // the launch of the run's splits from `first` to `first + count`: block and walk (its grid is the
                    // spread's, over the tile's key heads or heads and the run's tiles)
                    let launch_of = |first: u32, count: u32, most: u32| {
                        paged_flash_split::paged_flash_split_launch_config(
                            m,
                            tokens_per,
                            q_heads,
                            head_dim,
                            paged_flash_split::PromptSplitSpan {
                                first,
                                count,
                                splits,
                                split,
                            },
                            most,
                        )
                        .map(|launch| {
                            launch.over_elements_selected(
                                head_dim,
                                // a pool of codes, windowed or under its layer's static scales, a byte an element
                                self.place.map_or(
                                    if self.cache_scales.is_some() { 1 } else { 2 },
                                    |place| place.element_bytes,
                                ),
                                self.select.is_some(),
                            )
                        })
                        .ok_or("paged flash split launch")
                    };
                    // a part of a seat past the ring: every head's records of the part's splits into the
                    // rows' own records (the first part the resident span's too), the last part the one
                    // combine of them all
                    if let Some((ring, part)) =
                        ring.and_then(|ring| ring.part.map(|part| (ring, part)))
                    {
                        let held = (q_heads
                            * splits
                            * paged_flash_split::split_record_floats(head_dim, fd.plan.accumulate))
                            as usize;
                        // a whole row group at the decode width (a row reaching a doubling: its decode
                        // rows and the tiles' share the round's records), else the run's own width
                        let held = if ring.records_floats
                            >= (ring.rows.1 - ring.rows.0) as usize * ring.row_records
                        {
                            ring.row_records
                        } else {
                            held
                        };
                        let first = (from - ring.rows.0) as usize;
                        if (first + (to - from) as usize) * held > ring.records_floats {
                            return Err(format!(
                                "a prompt run of {splits} splits to row {} past the records a seat past \
                                 the ring keeps ({} floats)",
                                first + (to - from) as usize,
                                ring.records_floats
                            )
                            .into());
                        }
                        let records = rows_of(ring.records, held, first, (to - from) as usize)?;
                        let tile_first = (first_tile..first_tile + count)
                            .find(|tile| tile_row(*tile) >= from)
                            .unwrap_or(first_tile);
                        let tiles_count = (first_tile..first_tile + count)
                            .filter(|tile| (from..to).contains(&tile_row(*tile)))
                            .count() as u32;
                        let zr = (ring.ring_from[from as usize] / split).min(splits);
                        let launch =
                            |keys: &DeviceBuffer,
                             values: &DeviceBuffer,
                             (table, table_blocks): (&DeviceBuffer, u32),
                             splits_from: u32,
                             splits_to: u32|
                             -> R<()> {
                                if splits_to <= splits_from {
                                    return Ok(());
                                }
                                // a block a split: no streamed road serves heads of 512, so no card test holds a walk here
                                let fc = launch_of(splits_from, splits_to - splits_from, 1)?
                                    .spread(q_heads, tiles_count, fd.multiprocessors);
                                let mut args = vec![
                                    Arg::Ptr(&qrow),
                                    Arg::Ptr(keys),
                                    Arg::Ptr(values),
                                    Arg::Ptr(table),
                                    Arg::Ptr(&len_d),
                                    Arg::View(&records),
                                    Arg::U32(q_heads),
                                    Arg::U32(kv_heads),
                                    Arg::U32(table_blocks),
                                    Arg::U32(tokens_per),
                                    Arg::U32(splits),
                                    Arg::U32(split),
                                    Arg::U32(0u32.wrapping_sub(from)),
                                    f(self.scale),
                                    Arg::U32(tile_first),
                                    Arg::U32(0),
                                    Arg::U32(q_heads),
                                    Arg::U32(splits_from),
                                    Arg::U32(fc.walk),
                                    Arg::U32(fc.walkers),
                                ];
                                args.extend(self.cache_tail());
                                tiles.launch(
                                    fc.config.grid,
                                    fc.config.block,
                                    fc.config.dynamic_shared_bytes,
                                    &args,
                                    Some(stream),
                                )?;
                                Ok(())
                            };
                        if part.is_first {
                            launch(k_pool, v_pool, (&table_d, max_blocks), 0, zr)?;
                        }
                        launch(
                            ring.keys,
                            ring.values,
                            (ring.table, ring.table_blocks),
                            (part.first / split).min(splits),
                            part.end.div_ceil(split).min(splits),
                        )?;
                        if part.is_last {
                            // the seat's resident tail, where a row of the run attends it
                            let tail = (from..to)
                                .map(|row| ring.tail_first_split(row as usize, split, splits))
                                .collect::<R<Vec<u32>>>()?
                                .into_iter()
                                .min()
                                .unwrap_or(splits);
                            launch(k_pool, v_pool, (&table_d, max_blocks), tail, splits)?;
                            let (first, count_rows) = (from as usize, (to - from) as usize);
                            let v_len = rows_of(&len_d, 1, first, count_rows)?;
                            let v_out = rows_of(
                                if gated { &attn_gated } else { &attn_out },
                                width,
                                first,
                                count_rows,
                            )?;
                            let v_gate = rows_of(&qgate, width, first, count_rows)?;
                            let cc = paged_flash_split::paged_flash_combine_launch_config(
                                to - from,
                                q_heads,
                                head_dim,
                            )
                            .ok_or("flash decode combine launch")?;
                            match (gated, &fd.combine_gated) {
                                (true, Some(combine_gated)) => combine_gated.launch(
                                    cc.grid,
                                    cc.block,
                                    0,
                                    &[
                                        Arg::View(&records),
                                        Arg::View(&v_len),
                                        Arg::View(&v_out),
                                        Arg::View(&v_gate),
                                        Arg::U32(q_heads),
                                        Arg::U32(splits),
                                        Arg::U32(split),
                                        Arg::U32(0),
                                        Arg::U32(0),
                                        Arg::U32(q_heads),
                                    ],
                                    Some(stream),
                                )?,
                                _ => fd.combine.launch(
                                    cc.grid,
                                    cc.block,
                                    0,
                                    &[
                                        Arg::View(&records),
                                        Arg::View(&v_len),
                                        Arg::View(&v_out),
                                        Arg::U32(q_heads),
                                        Arg::U32(splits),
                                        Arg::U32(split),
                                        Arg::U32(0),
                                        Arg::U32(0),
                                        Arg::U32(q_heads),
                                    ],
                                    Some(stream),
                                )?,
                            }
                        }
                        continue;
                    }
                    // a windowed run launches and keeps its splits from `first_split` (0 without a window, and so on
                    // every streamed step)
                    let held = splits - first_split;
                    // **a staged pass's run** (`staged_reads`, a lone prompt's run over the split its parts were cut for):
                    // every head attends the history part by part out of the windows, its records in the windows' own, so
                    // the store is read once a layer; a run of more rows than one tile's heads' records there fit reads
                    // in place
                    let staged_run = staged.filter(|layer| {
                        ring.is_none()
                            && first_split == 0
                            && layer.split() == (split, splits)
                            && layer.records().is_some_and(|records| {
                                records.len() / 4
                                    >= paged_flash_split::split_workspace_floats(
                                        rows as usize,
                                        prompt_tile.heads(),
                                        head_dim,
                                        held,
                                        fd.plan.accumulate,
                                    )
                            })
                    });
                    let staged_work = staged_run.and_then(|layer| layer.records());
                    let work: &DeviceBuffer = staged_work.as_ref().unwrap_or(flash_work);
                    let group = prompt_tile.head_group(paged_flash_split::prompt_head_group(
                        target,
                        rows,
                        held,
                        q_heads,
                        head_dim,
                        fd.plan.accumulate,
                        work.len() / 4,
                    ));
                    // the run's tiles, or (a streamed step) runs of tiles whose seats' ring spans start
                    // at the same split and whose resident tails start at the same split: (first tile,
                    // tiles, the first split of the ring span, the first of the tail)
                    let tile_runs: Vec<(u32, u32, u32, u32)> = match ring {
                        None => vec![(first_tile, count, splits, splits)],
                        Some(ring) => {
                            let mut runs: Vec<(u32, u32, u32, u32)> = Vec::new();
                            for tile in (first_tile..first_tile + count)
                                .filter(|tile| (from..to).contains(&tile_row(*tile)))
                            {
                                let first = tile_row(tile);
                                let from = ring.ring_from[(tile / tps * tokens_per) as usize];
                                let zr = if from == kv_stream::NOT_STREAMED {
                                    splits
                                } else {
                                    (from / split).min(splits)
                                };
                                // the tile's rows: at most a tile's, within its seat's
                                let seat_end = tile / tps * tokens_per + tokens_per;
                                let tail = (first
                                    ..(first + prompt_tile.rows()).min(seat_end).min(to))
                                    .map(|row| ring.tail_first_split(row as usize, split, splits))
                                    .collect::<R<Vec<u32>>>()?
                                    .into_iter()
                                    .min()
                                    .unwrap_or(splits);
                                match runs.last_mut() {
                                    Some(run) if run.2 == zr && run.3 == tail => {
                                        run.1 += 1;
                                    }
                                    _ => runs.push((tile, 1, zr, tail)),
                                }
                            }
                            runs
                        }
                    };
                    let first_split_of_run = first_split;
                    for head_first in (0..q_heads).step_by(group as usize) {
                        let heads = group.min(q_heads - head_first);
                        let span = |(keys, values): (Arg<'_>, Arg<'_>),
                                    (table, table_blocks): (&DeviceBuffer, u32),
                                    (tile_first, tiles_count): (u32, u32),
                                    (first_split, splits_count): (u32, u32),
                                    tier: Option<(u64, u64, u32, u32)>|
                         -> R<()> {
                            // the rule's walk where the launch admits it: a span that ends at the rows' last
                            // split, of whole key tiles (a span of a streamed step that ends before it walks
                            // one, so no block reaches past its span's pools)
                            // the blocks past a whole number of waves of walks take a split each
                            let fc = launch_of(
                                first_split,
                                splits_count,
                                paged_flash_split::prompt_walk(target, head_dim),
                            )?
                            .spread(
                                heads / prompt_tile.heads(),
                                tiles_count,
                                fd.multiprocessors,
                            );
                            let mut args = vec![
                                Arg::Ptr(&qrow),
                                keys,
                                values,
                                Arg::Ptr(table),
                                Arg::Ptr(&len_d),
                                Arg::Ptr(work),
                                Arg::U32(q_heads),
                                Arg::U32(kv_heads),
                                Arg::U32(table_blocks),
                                Arg::U32(tokens_per),
                                Arg::U32(splits),
                                Arg::U32(split),
                                Arg::U32(0u32.wrapping_sub(first_row)),
                                f(self.scale),
                                Arg::U32(tile_first),
                                Arg::U32(head_first),
                                Arg::U32(heads),
                                Arg::U32(first_split),
                                Arg::U32(fc.walk),
                                Arg::U32(fc.walkers),
                            ];
                            // the selection's rows are the pass's, as the lengths' are, then the store beside the pools
                            if let Some((select, words)) = self.select {
                                let (keys, values, from) = self.pools_store();
                                args.extend([
                                    Arg::Ptr(select),
                                    Arg::U32(words),
                                    Arg::U64(keys),
                                    Arg::U64(values),
                                    Arg::U32(from),
                                ]);
                            }
                            args.extend(self.prompt_tail(tier, first_split_of_run));
                            args.extend(self.slice_tail());
                            args.extend(self.cache_tail());
                            tiles.launch(
                                fc.config.grid,
                                fc.config.block,
                                fc.config.dynamic_shared_bytes,
                                &args,
                                Some(stream),
                            )?;
                            Ok(())
                        };
                        for &(tile_first, tiles_count, zr, tail) in &tile_runs {
                            let part = (tile_first, tiles_count);
                            if let Some(layer) = staged_run {
                                let parts = layer.parts();
                                for first in (0..parts.len())
                                    .step_by(super::staged_reads::STAGED_PARTS_A_LAUNCH)
                                {
                                    let end = (first + super::staged_reads::STAGED_PARTS_A_LAUNCH)
                                        .min(parts.len());
                                    for index in first..end {
                                        layer.stage(index, stream)?;
                                    }
                                    let (Some(head), Some(last)) =
                                        (parts.get(first), parts.get(end - 1))
                                    else {
                                        continue;
                                    };
                                    let (from_split, to_split) =
                                        (head.splits.start, last.splits.end);
                                    span(
                                        pools(),
                                        (layer.table(), max_blocks),
                                        part,
                                        (from_split, to_split - from_split),
                                        Some(layer.tier()),
                                    )?;
                                    for index in first..end {
                                        layer.release(index, stream)?;
                                    }
                                }
                                continue;
                            }
                            if zr > first_split {
                                span(
                                    pools(),
                                    (&table_d, max_blocks),
                                    part,
                                    (first_split, zr - first_split),
                                    None,
                                )?;
                            }
                            if let Some(ring) = ring.filter(|_| tail > zr) {
                                span(
                                    (Arg::Ptr(ring.keys), Arg::Ptr(ring.values)),
                                    (ring.table, ring.table_blocks),
                                    part,
                                    (zr, tail - zr),
                                    None,
                                )?;
                            }
                            if splits > tail {
                                span(
                                    pools(),
                                    (&table_d, max_blocks),
                                    part,
                                    (tail, splits - tail),
                                    None,
                                )?;
                            }
                        }
                        // the combine of the run's rows within `[lo, hi)`, their records from
                        // their rows of the run's workspace
                        let (first, count_rows) = (from as usize, (to - from) as usize);
                        let records = rows_of(
                            work,
                            (heads
                                * held
                                * paged_flash_split::split_record_floats(
                                    head_dim,
                                    fd.plan.accumulate,
                                )) as usize,
                            (from - first_row) as usize,
                            count_rows,
                        )?;
                        let v_len = rows_of(&len_d, 1, first, count_rows)?;
                        let v_out = rows_of(
                            if gated { &attn_gated } else { &attn_out },
                            width,
                            first,
                            count_rows,
                        )?;
                        let v_gate = rows_of(&qgate, width, first, count_rows)?;
                        let cc = paged_flash_split::paged_flash_combine_launch_config(
                            to - from,
                            heads,
                            head_dim,
                        )
                        .ok_or("flash decode combine launch")?;
                        if let (Some((kind, buffers)), Some(combine)) =
                            (blocks, &fd.combine_quantized)
                        {
                            let [codes, scales] =
                                block_views(kind, buffers, width, first, count_rows)?;
                            let mut args = vec![
                                Arg::View(&records),
                                Arg::View(&v_len),
                                Arg::View(&codes),
                                Arg::View(&scales),
                                Arg::U32(q_heads),
                                Arg::U32(splits),
                                Arg::U32(split),
                                Arg::U32(0),
                                Arg::U32(head_first),
                                Arg::U32(heads),
                            ];
                            args.extend(self.combine_tail(first_split));
                            combine.launch(cc.grid, cc.block, 0, &args, Some(stream))?;
                        } else if let (true, Some(combine_gated)) = (gated, &fd.combine_gated) {
                            combine_gated.launch(
                                cc.grid,
                                cc.block,
                                0,
                                &[
                                    Arg::View(&records),
                                    Arg::View(&v_len),
                                    Arg::View(&v_out),
                                    Arg::View(&v_gate),
                                    Arg::U32(q_heads),
                                    Arg::U32(splits),
                                    Arg::U32(split),
                                    Arg::U32(0),
                                    Arg::U32(head_first),
                                    Arg::U32(heads),
                                ],
                                Some(stream),
                            )?;
                        } else {
                            // a sliced layer's combine leaves each head's record of the slice in place of its row
                            let sliced = self.slice_views(first, count_rows)?;
                            let mut args = vec![Arg::View(&records), Arg::View(&v_len)];
                            match &sliced {
                                Some((own, peer)) => {
                                    args.extend([Arg::View(own), Arg::View(peer)]);
                                }
                                None => args.push(Arg::View(&v_out)),
                            }
                            args.extend([
                                Arg::U32(q_heads),
                                Arg::U32(splits),
                                Arg::U32(split),
                                Arg::U32(0),
                                Arg::U32(head_first),
                                Arg::U32(heads),
                            ]);
                            args.extend(self.combine_tail(first_split));
                            args.extend(self.slice_combine_tail());
                            fd.combine
                                .launch(cc.grid, cc.block, 0, &args, Some(stream))?;
                        }
                    }
                }
            }
        }
        Ok(blocks.is_some())
    }
}

/// **A layer's attention in rounds**: a streamed step's rows in rounds whose ring blocks fit the ring, each staged in
/// turn (`before_layer`, the round's writes and attention, `after_layer` over every attention layer's own pools);
/// every other step is one round of every row with no ring.
///
/// # Errors
/// A stage the ring refuses, or what `round` answers.
pub(crate) fn layer_rounds<'p>(
    kv: &kv_stream::KvStreamSide,
    (ordinal, stream): (usize, &Stream),
    pools: impl Fn() -> Vec<kv_stream::LayerPool<'p>>,
    mut round: impl FnMut(Option<&kv_stream::LayerRing<'_>>) -> R<()>,
) -> R<()> {
    let streaming = kv.streaming.as_ref();
    let rounds = streaming.map_or(1, kv_stream::Streaming::rounds);
    for at in 0..rounds {
        let ring_layer = streaming.and_then(|streaming| streaming.layer(ordinal, at));
        let ring = ring_layer.as_ref();
        if let Some(streaming) = streaming {
            streaming.before_layer(ordinal, at, stream)?;
        }
        round(ring)?;
        if let Some(streaming) = streaming {
            streaming.after_layer((ordinal, at), stream, &pools())?;
        }
    }
    Ok(())
}

/// **The round's rows whose keys and values go to the layer's own pool or (a streamed seat's) the ring**, in runs of
/// consecutive rows `(first, rows, to)`: one run of every row of the pass's `m` where nothing is streamed.
pub(crate) fn write_runs(
    ring: Option<&kv_stream::LayerRing<'_>>,
    m: u32,
) -> Vec<(u32, u32, kv_stream::WriteTo)> {
    match ring {
        None => vec![(0, m, kv_stream::WriteTo::Pool)],
        Some(ring) => {
            let mut runs: Vec<(u32, u32, kv_stream::WriteTo)> = Vec::new();
            for row in ring.rows.0..ring.rows.1 {
                let to = ring.write_to(row as usize);
                match runs.last_mut() {
                    Some(run) if run.2 == to => run.1 += 1,
                    _ => runs.push((row, 1, to)),
                }
            }
            runs
        }
    }
}

/// The rows a key append reads: the projected keys and values, the rows' positions, the heads and the pool's block.
#[derive(Clone, Copy)]
pub(crate) struct KeyRows<'a> {
    pub(crate) keys: &'a DeviceBuffer,
    pub(crate) values: &'a DeviceBuffer,
    pub(crate) positions: &'a DeviceBuffer,
    pub(crate) kv_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) block_positions: u32,
}

/// **The append that writes a round's keys and values**: into an f16 pool (the keys rotated before), or the quantising
/// E4M3 append that rotates the keys and writes codes and scales.
pub(crate) enum KeyAppend<'a> {
    F16 {
        append: &'a Function,
    },
    E4m3 {
        append: &'a Function,
        cos: &'a DeviceBuffer,
        sin: &'a DeviceBuffer,
        block_bytes: u32,
        /// The layer's static cache scales (`k_scale`, `v_scale`): a code is the element over its scale.
        scales: (f32, f32),
    },
}

impl KeyAppend<'_> {
    /// **Writes the runs' keys and values** into the layer's own pool `own` or the ring; a run to the spare slot writes
    /// nothing here.
    ///
    /// # Errors
    /// A launch the kernels refuse.
    pub(crate) fn write(
        &self,
        rows: KeyRows<'_>,
        runs: &[(u32, u32, kv_stream::WriteTo)],
        ring: Option<&kv_stream::LayerRing<'_>>,
        own: ([&DeviceBuffer; 3], u32),
        stream: &Stream,
    ) -> R<()> {
        let KeyRows {
            keys: kproj,
            values: vproj,
            positions: pos_d,
            kv_heads,
            head_dim,
            block_positions,
        } = rows;
        match *self {
            Self::E4m3 {
                append,
                cos: cos_d,
                sin: sin_d,
                block_bytes: cache_block_bytes,
                scales: (k_scale, v_scale),
            } => {
                // the keys are rotated; the append writes each element's code under its layer's scale
                let kv_width = (kv_heads * head_dim) as usize;
                for &(first, rows, to) in runs
                    .iter()
                    .filter(|run| run.2 != kv_stream::WriteTo::Scratch)
                {
                    let ([keys, values, table], table_blocks) = write_target(ring, to, own);
                    let (first, count) = (first as usize, rows as usize);
                    let ap =
                        kv_e4m3::append_launch_config(rows, kv_heads).ok_or("append launch")?;
                    append.launch(
                        ap.grid,
                        ap.block,
                        0,
                        &[
                            Arg::View(&rows_of(&kproj, kv_width, first, count)?),
                            Arg::View(&rows_of(&vproj, kv_width, first, count)?),
                            Arg::Ptr(&cos_d),
                            Arg::Ptr(&sin_d),
                            Arg::View(&rows_of(&pos_d, 1, first, count)?),
                            Arg::Ptr(keys),
                            Arg::Ptr(values),
                            Arg::View(&rows_of(table, table_blocks as usize, first, count)?),
                            Arg::U32(kv_heads),
                            Arg::U32(head_dim),
                            Arg::U32(block_positions),
                            Arg::U32(table_blocks),
                            Arg::U32(cache_block_bytes),
                            Arg::U32(rows),
                            f(k_scale),
                            f(v_scale),
                        ],
                        Some(stream),
                    )?;
                }
            }
            Self::F16 { append } => {
                let kv_width = (kv_heads * head_dim) as usize;
                for &(first, rows, to) in runs
                    .iter()
                    .filter(|run| run.2 != kv_stream::WriteTo::Scratch)
                {
                    let ([keys, values, table], table_blocks) = write_target(ring, to, own);
                    let (first, count) = (first as usize, rows as usize);
                    let ap = attention::append_launch_config(rows, kv_heads, head_dim)
                        .ok_or("append launch")?;
                    append.launch(
                        ap.grid,
                        ap.block,
                        0,
                        &[
                            Arg::View(&rows_of(&kproj, kv_width, first, count)?),
                            Arg::View(&rows_of(&vproj, kv_width, first, count)?),
                            Arg::Ptr(keys),
                            Arg::Ptr(values),
                            Arg::View(&rows_of(table, table_blocks as usize, first, count)?),
                            Arg::View(&rows_of(&pos_d, 1, first, count)?),
                            Arg::U32(kv_heads),
                            Arg::U32(head_dim),
                            Arg::U32(block_positions),
                            Arg::U32(table_blocks),
                            Arg::U32(rows),
                        ],
                        Some(stream),
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod admit_codes_tests {
    use super::{CODE_POOL_OFF_16_BYTES, CODE_POOL_SCALE_BELOW_THE_FOLD, NO_TIER, WindowedPlace};
    use crate::emitter::kernels::paged_flash::AttentionAccumulate;

    fn place(element_bytes: u32, offset: u32, pitch: u32) -> WindowedPlace {
        WindowedPlace {
            offset,
            element_bytes,
            pitch,
            window: 1024,
            origins: 0,
            store: NO_TIER,
        }
    }

    fn refusal(result: super::R<()>) -> String {
        result.expect_err("refused").0
    }

    #[test]
    fn a_pool_of_codes_off_16_bytes_is_refused_by_name() {
        let f32s = AttentionAccumulate::F32;
        // a pitch of 264 bytes (33 pieces of eight) puts every odd row's 16-byte copies off 16 bytes
        assert!(
            refusal(place(1, 0, 264).admit_codes(1.0, f32s)).starts_with(CODE_POOL_OFF_16_BYTES)
        );
        assert!(
            refusal(place(1, 8, 6144).admit_codes(1.0, f32s)).starts_with(CODE_POOL_OFF_16_BYTES)
        );
        assert!(place(1, 4096, 6144).admit_codes(1.0, f32s).is_ok());
        // a half pool's pieces of eight elements are 16 bytes already
        assert!(place(2, 8, 264).admit_codes(1.0, f32s).is_ok());
    }

    #[test]
    fn a_scale_whose_fold_is_subnormal_is_refused_by_name() {
        let codes = place(1, 0, 6144);
        let tiny = f32::from_bits(0x0080_0000); // 2^-126: its sixteenth times log2 e is subnormal
        assert!(
            refusal(codes.admit_codes(tiny, AttentionAccumulate::F32))
                .starts_with(CODE_POOL_SCALE_BELOW_THE_FOLD)
        );
        assert!(
            refusal(codes.admit_codes(0.0, AttentionAccumulate::F32))
                .starts_with(CODE_POOL_SCALE_BELOW_THE_FOLD)
        );
        // Gemma 4's unscaled scores and a head of 512's 1/sqrt(512) fold to normal numbers
        assert!(codes.admit_codes(1.0, AttentionAccumulate::F32).is_ok());
        assert!(
            codes
                .admit_codes(512f32.sqrt().recip(), AttentionAccumulate::F32)
                .is_ok()
        );
        // half scores keep the 16 on the keys: no fold, nothing to refuse
        assert!(codes.admit_codes(tiny, AttentionAccumulate::F16).is_ok());
    }
}
