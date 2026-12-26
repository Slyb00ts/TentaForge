// =============================================================================
// File: gemma4.rs
// Description: AMD's Gemma 4 text program on one card (ADR-0016 amendment of 2026-12-02, slice 5): the image's weights arena and constants on the card, and a step whose waves run the CPU oracle's order of operations through the gemma4 programs over the caller's key/value pool (laid out by tenta_pool_runtime::KvRows: an owning layer's keys and values at its place, a shared layer reading its producer's; blocks of 16 positions through the caller's block table), every row's position promised within what the caller mapped before any dispatch, the rows past the last owning layer cut to the rows read (decision 7).
// Example: let logits = engine.step(&pool_view, &[Gemma4Run { table, held, mapped, tokens: &prompt, first: 0, logits: RowsRead::Last }])?;
// =============================================================================

//! **What this is.** The device program of kind 16 on one whole card, the same model as `tenta_backend_cpu`'s
//! `dense_engine::gemma4` (the oracle): every product is the oracle's bits for the same activations, the norms, the
//! gate and the attention are the card's own reductions within stated tolerances, and every operation is a row's own,
//! so a row answers the same bits alone and in any batch, in one chunk or several, with or without the skip.
//!
//! **It owns no pool and no seat.** The seats, the blocks and their table, and every road below the card (one byte
//! budget, spill and swap, the host and disk stores, the prefix cache) are the dense machinery's and the shared
//! runtime's (`tenta_pool_runtime::SeatPool`); this program reads the pool where the caller says it lies
//! ([`Gemma4PoolView`]). Its road through the Plugin ABI is `NativePrefillEngine`'s, the next step of the slice.
//!
//! **The position promise.** The attention and the norms that write the keys and values into the pool trust the row
//! table (`emitter::gemma4_program`'s `TiledAttentionRecord` and `NormArguments::pooling`): a row's position past its seat's mapped blocks would read or write
//! past them. [`Gemma4Engine::step`] admits every run before any effect: its first position at most what its seat
//! holds and its last inside the positions the caller mapped for it, the pool laid out by the model's rows. A run that
//! cannot be promised is refused by name and nothing runs; mapping the blocks is the caller's (its room for the pass).
//!
//! **The wave** (at most [`GEMMA4_WAVE_ROWS`] rows, every run's rows in order): the word table gathered times the
//! embedding scale; the per-layer inputs (`F16` projection, `hidden^−½`, the norm of each layer's 256, the token
//! table times `√256`, `(normed + table)·2^−½`); then every layer as the oracle orders it, the keys and values of an
//! owning layer written in half precision before its attention reads them; at the first layer past the last owning
//! one only the rows read go on (a run's last row where it asks for logits); the final norm and the tied `Q6_K` head.
//! The soft-cap is the pick's, not the engine's: the engine answers the raw head, as the oracle does.

use super::chunk::TensorState;
use super::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP, dense_geometry_of};
use super::fences::{Access, Extents, Reach};
use super::group::frame::{GroupFrame, SegmentRoad};
use super::product::{Product, batch_width, matrix_product, narrow_to_live_rows, q6_tile_column};
use super::program::{Dispatch, Program};
use super::qwen::{half_arguments, sliced_workgroups};
use super::resident::{Kind, kernel_block_bytes};
use super::schedule::kv_stage::StagedReads;
use super::schedule::{CHAIN_ROWS, CHAIN_SOURCE_NONE, ChainRefused, chain_ids_dispatch};
use super::selection::{
    PICK_RECORDS, SELECTION_PAGE_BYTES, SELECTION_PAGES, ScannedRow, SelectionBuffer,
};
use super::whisper_runner::{CHAIN_LANES, GROUP_WAVE_DISPATCHES, WhisperRunner};
use crate::emitter::gemma4_program::{
    Addresses, GEMMA4_INTERLEAVE_GROUP_ROWS, GEMMA4_INTERLEAVE_STEP_BYTES,
    GEMMA4_INTERLEAVE_THREADS, GEMMA4_MEASURE_STEP_BYTES, GEMMA4_ROW_ENTRY_BYTES,
    GEMMA4_SEAT_RECORD_BYTES, GatherArguments, GeluArguments, Gemma4Kernel, InterleaveArguments,
    MuseGateArguments, NormArguments, PoolPlace, ScaleAddArguments, SoftCapArguments,
    TiledAttentionRecord, TiledShape, attention_for_wave, decode_region_bytes, gemma4_row_entry,
    gemma4_slice_row_entry, gemma4_spread_region_bytes, slice_attention_arguments, tiled_attention,
    tiled_attention_arguments, tiled_attention_workgroups, tiled_slot_tiles,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::ops::Range;
use tenta_core_types::ModelShape;
use tenta_core_types::encoding_code::{
    BF16_RESIDENT, MLX_AFFINE_RESIDENT, MXFP4_RESIDENT, Q4_0_SOURCE,
};
use tenta_device::plugin::repr::{
    DraftProposalRepr, GreedyPickRepr, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
};
use tenta_execution_artifact::{
    GEMMA4_BF16, GEMMA4_F16, GEMMA4_F32, GEMMA4_FULL_ATTENTION, GEMMA4_Q6_K, GEMMA4_TABLE_SOURCE,
    GEMMA4_VALUES_FROM_KEYS, Gemma4Layer, Gemma4Metadata, MUSE_GLIMMER_Q4_K, ResidentMetadata,
    ResidentMetadataSource, gemma4_weight_parts,
};
use tenta_pool_runtime::{KvLanes, KvRows, RowPlace};

/// Gemma 4 31B's DFlash drafter inside this program (ADR-0016 amendment of 2026-12-07).
pub(crate) mod dflash;
/// Muse Glimmer 1.5 30B read on this road (ADR-0016 amendment of 2026-12-19, kind 18).
pub(crate) mod muse;

/// **The seats holding a promise past which Gemma 4's DFlash drafter proposes nothing on AMD**, by the encoding of the
/// layers' matrices and the cards of its group: a measured row (2026-12-08,
/// `evidence/TF-P02-104/gemma4-31b-amd-drafter-cells-20261208.md`, R9700s, HTTP, speculation on against off, tokens a
/// second). On the pair both releases gain at 8 clients and lost at 32 while the round gate chose (`Q4_0` 325 against 337,
/// MXFP4 341 against 357); held plain past eight seats they stand at 336 and 361. One card draws the same line since
/// 2026-12-09, now that its pool seats all 32 clients at once: under the round gate the 32 clients stood at 594 to 602
/// against 625 off, the contexts it kept fed for the gate's probes costing every step (the 8 clients 216 either way, one
/// client 43 against 31; `evidence/TF-P02-104/adaptive-verification-amd-20261209.md`). Every other encoding draws none
/// until measured.
pub(crate) const fn gemma4_draft_seats_at_most(kind: Kind, _ranks: usize) -> Option<usize> {
    match kind {
        Kind::Q40 | Kind::Mxfp4 => Some(8),
        _ => None,
    }
}
use tenta_schedule::rotary::{
    PerLayerScales, divided_frequencies, half_frequencies, rotary_angles,
};
use tenta_schedule::shared_kv::{RowsRead, rows_read, skip_from};
use tenta_tensor_parallel::partition::{
    AttentionPlace, AttentionShare, feed_forward_shares, pair_runs_today,
};
use tenta_tensor_parallel::residency::{ShapeFacts, ShardEngine};

/// Rows one prompt wave carries, as the dense engine's `CHUNK_TOKENS` (a served chunk of 256 tokens is one wave); the
/// host's pass ceiling of 128 rows bounds a step's seats, not this.
pub(crate) const GEMMA4_WAVE_ROWS: usize = 256;

/// **The widening of a Gemma 4 release's `BF16` planes where its layers are `BF16`** (Google's 12B, 2026-12-15): `2^8`'s
/// single-precision bits ([`super::product::BF16_SCALE_ARGUMENT`]), every value under 256 exact down to a last
/// significant bit of `2^-32`. The 12B's matrices reach 4.125 (its word table, the tied head) and hold 69 values past
/// one in 13 planes, which the heads' `2^16` would narrow to 0.9995. An engine whose head alone is `BF16` keeps `2^16`
/// (the Quark release's word table reaches 0.96875); [`bf16_widening`] chooses from every plane's measured magnitude and
/// lowers the scale where a plane would leave half precision's range.
pub(crate) const GEMMA4_BF16_WIDEN: u32 = 0x4380_0000;

/// **Rows of a lone prompt's wide wave** (2026-12-08, `evidence/TF-P02-104/gemma4-31b-amd-wide-waves-20261208.md`): the
/// FP8 prompt products of two whole 256-row pieces of one seat's prompt in one dispatch each, which reads each weight
/// plane once for both (a 5,376-row plane's 42 workgroups left 22 of 64 units idle at 256). The attention and its
/// key/value write run a piece at a time ([`GEMMA4_WAVE_ROWS`]), and every other stage is a row's own, so a row's bits
/// are the same in a wide wave as in its own piece's (`a_wide_waves_rows_are_its_pieces_rows_bit_for_bit`).
pub(crate) const GEMMA4_WIDE_WAVE_ROWS: usize = 512;

/// **The passes a layer zero ran wider than [`GEMMA4_WAVE_ROWS`]** (the card tests' proof that a joined run took a wide
/// wave, not two words).
#[cfg(test)]
pub(crate) static WIDE_WAVES_RUN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// **Whether a Gemma 4 engine's lone prompt runs wide waves** ([`gemma4_wave_rows`]): on every road its products take,
/// the FP8 prompt products (2026-12-08) and the exact ones (a release's `BF16` layers narrowed to their half copy and
/// the `Q4_0` file's blocks, each at its 128-token tile four times over a wave; the series of 2026-12-16), so a wave
/// reads each weight plane once for two pieces. **Never on a group cut in sequence slices** (ADR-0049 amendment of
/// 2026-12-12): a sliced layer runs one piece of at most [`GEMMA4_WAVE_ROWS`] rows and refuses a wider wave, so the
/// engine, its placement and its seat lanes ask this one predicate (the FP8 prompt on such a group is refused at the
/// load).
pub(crate) fn gemma4_wide_prompt(shape: &ModelShape, ranks: usize) -> bool {
    tenta_tensor_parallel::residency::layered_slices(&gemma4_facts(shape), ranks) == 1
}

/// **The rows a Gemma 4 engine's widest wave holds**, which its scratch is cut and priced for: a lone prompt's wide wave
/// ([`GEMMA4_WIDE_WAVE_ROWS`]) on a whole card or a rank of a pair whose prompt runs wide (`wide_prompt`,
/// [`gemma4_wide_prompt`]: a group cut in no sequence slices; a pair's
/// exchange slots hold the wide wave, [`gemma4_exchange_slot_bytes`]; 2026-12-08,
/// `evidence/TF-P02-104/gemma4-31b-amd-pair-wide-waves-20261208.md`), [`GEMMA4_WAVE_ROWS`] otherwise (a rank of a group
/// past a pair, and a group cut in sequence slices).
#[must_use]
pub(crate) const fn gemma4_wave_rows(wide_prompt: bool, ranks: usize) -> usize {
    if wide_prompt && ranks <= 2 {
        GEMMA4_WIDE_WAVE_ROWS
    } else {
        GEMMA4_WAVE_ROWS
    }
}

/// **The rows the permanent scratch holds** (ADR-0050 amendment of 2026-12-08, the floor and the reservation): a whole
/// card holds its buffers at the floor word ([`GEMMA4_WAVE_ROWS`]), and a lone prompt's wide wave takes its rows as the
/// pass scratch record of `P` while it runs ([`Gemma4Engine::map_wide`]); a rank of a pair holds its widest wave
/// ([`gemma4_wave_rows`]) whole, its pool backed whole at the cut.
#[must_use]
pub(crate) const fn gemma4_scratch_rows(wide_prompt: bool, ranks: usize) -> usize {
    if ranks == 1 {
        GEMMA4_WAVE_ROWS
    } else {
        gemma4_wave_rows(wide_prompt, ranks)
    }
}

/// Permanent rows and the optional wider pass, determined from the whole model before a rank cuts its heads.
/// Muse keeps its activation buffers even on the exact road, before the product precision is selected.
#[derive(Clone, Copy)]
pub(crate) struct Gemma4Waves {
    permanent: usize,
    wide: Option<usize>,
    muse: bool,
}

impl Gemma4Waves {
    pub(crate) fn of(shape: &ModelShape, ranks: usize, muse: bool) -> Self {
        let prompt = gemma4_wide_prompt(shape, ranks);
        let permanent = gemma4_scratch_rows(prompt, ranks);
        Self {
            permanent,
            wide: Some(gemma4_wave_rows(prompt, ranks)).filter(|rows| *rows > permanent),
            muse,
        }
    }

    fn activations(self, figures: &Figures) -> Option<[usize; 3]> {
        self.muse.then(|| {
            let tokens = self
                .wide
                .unwrap_or_default()
                .max(self.permanent)
                .max(GEMMA4_HEAD_ROWS);
            super::q4k_int8::q4k_int8_activation_bytes(figures.widest_input, tokens)
        })
    }
}

/// Rows of logits one wave reads at most: the head's rows on the card and across the bus. A wave is cut where its
/// rows read would pass them ([`wave_ends`]), so the head is priced at what a step reads, never at a wave's rows.
pub(crate) const GEMMA4_HEAD_ROWS: usize = 128;

/// **Where each wave of a step's `rows` ends** (one past its last row): at most [`GEMMA4_WAVE_ROWS`] rows and at most
/// [`GEMMA4_HEAD_ROWS`] rows read (a run's every row where it asks for every row's logits, its last where it asks for
/// the last). A row's bits do not depend on the rows beside it, so where a wave is cut changes no answer. Where `wide`,
/// a wave that has [`GEMMA4_WIDE_WAVE_ROWS`] rows left takes them all (two whole pieces: the cuts lie on the pieces'
/// grid, so which rows run the FP8 prompt products, a wave past 128 rows, is the same as a piece at a time).
fn wave_ends(runs: &[Gemma4Run<'_>], rows: &[(usize, usize, u32)], wide: bool) -> Vec<usize> {
    let mut ends = Vec::new();
    let (mut start, mut read) = (0, 0);
    let widest = |start: usize| {
        if wide && rows.len() - start >= GEMMA4_WIDE_WAVE_ROWS {
            GEMMA4_WIDE_WAVE_ROWS
        } else {
            GEMMA4_WAVE_ROWS
        }
    };
    for (at, (run, position, _)) in rows.iter().enumerate() {
        let last = position + 1 == runs[*run].first + runs[*run].tokens.len();
        let reads = match runs[*run].logits {
            RowsRead::Every => 1,
            RowsRead::Last if last => 1,
            RowsRead::Last | RowsRead::None => 0,
        };
        if at - start == widest(start) || read + reads > GEMMA4_HEAD_ROWS {
            ends.push(at);
            (start, read) = (at, 0);
        }
        read += reads;
    }
    if start < rows.len() {
        ends.push(rows.len());
    }
    ends
}

/// **What a step's waves are planned from besides its rows**: the engine as it stands before the step.
#[derive(Clone, Copy, Debug)]
struct WaveTerms {
    /// The rows a wave's buffers hold now: a word's, or a wide wave's from a lone prompt on, until the pool wants them back.
    mapped_rows: usize,
    /// Whether the step is a prompt word.
    prompt_word: bool,
    /// The rows a cut keeps between its segments.
    kept_rows: usize,
    ranks: usize,
    /// Whether a drafter reads the waves' rows.
    drafter: bool,
    /// Whether a layer instrument reads them.
    instrument: bool,
}

impl WaveTerms {
    /// **The ends of a step's waves, and whether it may stop at a layer's end** (ABI 80): one prompt run, no row read but its
    /// last and none drawn, in one wave of no more rows than a cut keeps, read from no tier, on a whole card with no drafter
    /// and no instrument. **Which rows are mapped is no part of it**: a lone prompt leaves the wide wave's buffers mapped
    /// behind it, and a server that had once written one took no budget it was offered (113 of 113 on the 31B, 101 of 101
    /// on Muse Glimmer, 2026-12-25).
    fn waves_of(
        self,
        runs: &[Gemma4Run<'_>],
        rows: &[(usize, usize, u32)],
        staged: bool,
        drawn: bool,
    ) -> (Vec<usize>, bool) {
        let one_prompt = matches!(runs, [run] if !matches!(run.logits, RowsRead::Every));
        // **a lone prompt's wide waves** (two whole pieces a wave, [`GEMMA4_WIDE_WAVE_ROWS`]): one run of a prompt (no row but
        // its last read), on an engine whose scratch holds them, read from no tier (an attached drafter captures and appends
        // the wide wave's rows at once, `dflash::CAPTURE_ROWS`)
        let wide =
            self.mapped_rows >= GEMMA4_WIDE_WAVE_ROWS && self.prompt_word && !staged && one_prompt;
        let ends = wave_ends(runs, rows, wide);
        let may_stop = one_prompt
            && ends.len() == 1
            && rows.len() <= self.kept_rows
            && !staged
            && !drawn
            && self.ranks == 1
            && !self.drafter
            && !self.instrument;
        (ends, may_stop)
    }
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

fn refused(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason.into())
}

/// **A run the caller named wrong** (a run past what its seat holds, its served window, its promise or the
/// vocabulary): refused before any effect, the request's `INVALID` (`kernels::schedule::StepRefused`); a pool or a
/// table the engine itself laid out wrong stays [`refused`], a lost device (the review of the ring switch's fixes).
fn caller_refused(reason: &str) -> io::Error {
    crate::kernels::schedule::step_refused(refused(reason))
}

fn argument(error: crate::emitter::gemma4_program::Gemma4ArgumentError) -> io::Error {
    refused(error.0)
}

/// **A matrix of the weights arena**: its offset in the arena, read by the dense engine's products of its kind; a
/// `Q4_0` plane of whole groups of rows in the interleaved layout once the engine is made ([`Plane::interleaves`],
/// [`interleave_planes`]), any other row-major as the file stores it.
#[derive(Clone, Copy, Debug)]
struct Plane {
    offset: u64,
    rows: usize,
    columns: usize,
    kind: Kind,
    /// The tied `Q6_K` head, which the products and the gather read laid out interleaved (b3 of the one-client decode
    /// plan); the per-layer token table, another `Q6_K` plane, stays row-major.
    head: bool,
    /// **A plane the producer wrote in the dense engine's resident layout** (AMD's Quark MXFP4 release, ADR-0012
    /// amendment of 2026-12-07): an MXFP4 matrix (code 95) or the `BF16` word table (code 71), rows interleaved in
    /// groups of 32 as written, so the engine lays out nothing.
    resident: bool,
}

const _: () = assert!(GEMMA4_INTERLEAVE_GROUP_ROWS == super::resident::INTERLEAVE);
const _: () = assert!(GEMMA4_INTERLEAVE_STEP_BYTES == kernel_block_bytes(Kind::Q40));

impl Plane {
    /// **Whether this plane is a release's `BF16` matrix the engine narrows to its half copy at the load** (the half
    /// copy of 2026-12-16, [`narrow_planes`]): the `F16` products read it at the `BF16` widening's scale
    /// ([`Gemma4Engine::widen`]); before [`narrow_planes`] it holds its `BF16` steps. A file's own `F16` plane is never
    /// resident.
    fn narrowed(self) -> bool {
        self.resident && self.kind == Kind::F16
    }

    /// Whether this plane's bytes are `BF16` as the producer wrote them (the measure reads them so).
    fn holds_bf16(self) -> bool {
        self.kind == Kind::Bf16 || self.narrowed()
    }

    /// **Whether the engine lays this plane out in the interleaved layout** (b1 of the one-client decode plan,
    /// 2026-12-06): a `Q4_0` plane of whole groups of [`GEMMA4_INTERLEAVE_GROUP_ROWS`] rows, whose steps then lie together a
    /// group (the dense engine's resident layout, `resident::interleaved`). A row-major stride of a multiple of 1,024
    /// bytes (the 31B's full output, 9,216) read at 410 GB/s, and every `Q4_0` program reads a row in the same order
    /// in both layouts, so every bit is the row-major plane's (`an_interleaved_q4_0_plane_answers_the_row_major_planes_
    /// bits_in_every_program`).
    fn interleaves(self) -> bool {
        !self.resident
            && (matches!(self.kind, Kind::Q40 | Kind::Q4) || self.head)
            && self.rows.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS)
    }

    /// Bytes of one of the plane's rows, row-major.
    fn row_bytes(self) -> u64 {
        ((self.columns / self.kind.block_columns()) * kernel_block_bytes(self.kind)) as u64
    }

    /// **Rows `rows` of the plane, row-major as the file stores it**: one run of the arena.
    fn rows_of(self, rows: std::ops::Range<usize>) -> Self {
        Self {
            offset: self.offset + rows.start as u64 * self.row_bytes(),
            rows: rows.len(),
            ..self
        }
    }

    /// The plane as the product table reads it.
    fn dense(self) -> super::resident::Plane {
        let mut plane = super::resident::Plane::row_major(
            self.offset,
            self.rows,
            self.columns,
            self.kind,
            kernel_block_bytes(self.kind),
        );
        if self.interleaves() || self.resident {
            plane.group_shift = GEMMA4_INTERLEAVE_GROUP_ROWS.trailing_zeros();
        }
        plane
    }
}

/// **Lays the planes [`Plane::interleaves`] names (`Q4_0` and the tied `Q6_K` head) out in the interleaved layout, in
/// place on the card**, once,
/// as the engine is made over the weights the file wrote row-major: each run of whole groups copied into `scratch` in
/// the interleaved layout and back as it lies, by loads and stores alone (`gemma4-interleave`), as many groups a run as
/// `scratch` holds. The planes lie in the arena's one address range, on the card or in its host piece, where the card
/// lays them out over the bus (`GEMMA4_STREAMED_WEIGHTS_REFUSED` refuses a streamed arena, whose slots a road would write
/// after this, so no road writes these planes after this). Answers the planes and bytes laid out.
fn interleave_planes(
    runner: &mut WhisperRunner<Gemma4Kernel>,
    card: u64,
    planes: &[Plane],
    scratch: &MemoryBuffer,
) -> io::Result<(usize, u64)> {
    let (mut count, mut bytes) = (0, 0_u64);
    let mut laid = std::collections::HashSet::new();
    // a plane named twice is laid out once: a second pass would move rows already laid out
    for plane in planes
        .iter()
        .filter(|plane| plane.interleaves() && laid.insert(plane.offset))
    {
        let steps = plane.columns / 256;
        let step_bytes = kernel_block_bytes(plane.kind);
        let row_bytes = steps * step_bytes;
        let group_bytes = GEMMA4_INTERLEAVE_GROUP_ROWS * row_bytes;
        // whole groups a run, within the scratch and the program's 24-bit steps
        let groups = (scratch.size() / group_bytes)
            .min(((1 << 24) - 1) / (GEMMA4_INTERLEAVE_GROUP_ROWS * steps))
            .min(plane.rows / GEMMA4_INTERLEAVE_GROUP_ROWS);
        if groups == 0 {
            return Err(refused(
                "a Gemma 4 scratch that holds no group of a plane's rows to lay out",
            ));
        }
        let mut first = 0;
        while first < plane.rows {
            let rows = (groups * GEMMA4_INTERLEAVE_GROUP_ROWS).min(plane.rows - first);
            let at = card + plane.offset + (first * row_bytes) as u64;
            for (to, from, interleaved) in [(scratch.va(), at, true), (at, scratch.va(), false)] {
                let args = InterleaveArguments::new(
                    to,
                    from,
                    rows as u64,
                    steps as u64,
                    step_bytes as u64,
                    interleaved,
                )
                .map_err(argument)?;
                runner.push(Gemma4Kernel::Interleave, args.workgroups(), &args.kernarg())?;
            }
            first += rows;
        }
        count += 1;
        bytes += (plane.rows * row_bytes) as u64;
    }
    runner.flush()?;
    Ok((count, bytes))
}

/// **The largest magnitude of each `BF16` plane of `planes`** (the review of `2c1b4f012`, 2026-12-16): its bits with the
/// sign cleared, a magnitude's order (`0x7f80` and past an infinity or a NaN), and the first row of the plane's memory
/// (`steps` of 512 bytes; the row itself where the plane is row-major, a row of its group of 32 where it is resident)
/// that holds it, `None` for a plane of another kind. The
/// interleave program's measuring mode reads each plane on the card in runs of rows and stores every lane's packed
/// maximum into host pages, which the host folds; a plane named twice is measured once.
fn bf16_maxima(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    card: u64,
    planes: &[Plane],
) -> io::Result<Vec<Option<(u16, usize)>>> {
    /// Rows a run measures: its words fill 4 MiB of host pages.
    const RUN_ROWS: usize = 16_384;
    let mut maxima = vec![None; planes.len()];
    if !planes.iter().any(|plane| plane.holds_bf16()) {
        return Ok(maxima);
    }
    let words = MemoryBuffer::allocate(
        context,
        (RUN_ROWS * GEMMA4_INTERLEAVE_THREADS as usize * 4) as u64,
        MemoryKind::HostData,
    )?;
    let mut measured = std::collections::HashMap::new();
    for (at, plane) in planes.iter().enumerate() {
        if !plane.holds_bf16() {
            continue;
        }
        if let Some(largest) = measured.get(&plane.offset) {
            maxima[at] = Some(*largest);
            continue;
        }
        let steps = plane.columns / 256;
        let rows_a_run = RUN_ROWS.min(((1 << 24) - 1) / steps.max(1)).max(1);
        let mut largest = (0_u16, 0_usize);
        let mut first = 0;
        while first < plane.rows {
            let rows = rows_a_run.min(plane.rows - first);
            let args = InterleaveArguments::measure(
                words.va(),
                card + plane.offset + (first * steps * GEMMA4_MEASURE_STEP_BYTES) as u64,
                rows as u64,
                steps as u64,
            )
            .map_err(argument)?;
            runner.push(Gemma4Kernel::Interleave, args.workgroups(), &args.kernarg())?;
            runner.flush()?;
            let mut bytes = vec![0_u8; args.measured_words() * 4];
            words.read(0, &mut bytes)?;
            for (at, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let word = u32::from_le_bytes(*word);
                let most = ((word & 0xffff) as u16).max((word >> 16) as u16);
                if most > largest.0 {
                    largest = (most, first + at / GEMMA4_INTERLEAVE_THREADS as usize);
                }
            }
            first += rows;
        }
        measured.insert(plane.offset, largest);
        maxima[at] = Some(largest);
    }
    Ok(maxima)
}

/// **The scale a narrowed half copy is written at and read at** ([`narrow_planes`]): the engine's `BF16` widening,
/// `2^16`'s bits where that word is zero.
fn narrowing_scale(widen: u32) -> u32 {
    if widen == 0 { 0x4780_0000 } else { widen }
}

/// **Narrows every [`Plane::narrowed`] plane of `planes` to its half copy in place, on the card, once** (the prompt lever
/// of 2026-12-16): the interleave program's narrowing mode writes each `BF16` value `w` as `w · 2^k` (`scale`) narrowed
/// toward zero, the half value the `BF16` product forms in its tile, in the `F16` product's step order; the `F16`
/// products then read the copy at the same scale and answer the `BF16` products' bits
/// (`a_narrowed_bf16_plane_answers_the_bf16_products_bits`), without the widening in every tile of every pass. The copy
/// takes the plane's own bytes, so nothing more is held. Answers the planes and bytes narrowed.
fn narrow_planes(
    runner: &mut WhisperRunner<Gemma4Kernel>,
    card: u64,
    planes: &[Plane],
    scale: u32,
) -> io::Result<(usize, u64)> {
    let (mut count, mut bytes) = (0, 0_u64);
    let mut narrowed = std::collections::HashSet::new();
    for plane in planes
        .iter()
        .filter(|plane| plane.narrowed() && narrowed.insert(plane.offset))
    {
        let steps = plane.columns / 256;
        let rows_a_run = (((1 << 24) - 1) / steps.max(1)).min(plane.rows).max(1);
        let mut first = 0;
        while first < plane.rows {
            let rows = rows_a_run.min(plane.rows - first);
            let args = InterleaveArguments::narrow(
                card + plane.offset + (first * steps * GEMMA4_MEASURE_STEP_BYTES) as u64,
                rows as u64,
                steps as u64,
                scale,
            )
            .map_err(argument)?;
            runner.push(Gemma4Kernel::Interleave, args.workgroups(), &args.kernarg())?;
            first += rows;
        }
        count += 1;
        bytes += (plane.rows * steps * GEMMA4_MEASURE_STEP_BYTES) as u64;
    }
    runner.flush()?;
    Ok((count, bytes))
}

/// **The half value the `BF16` product forms in its tile from `bits` at `scale`** (`2^k`), as the host computes it: the
/// value widened by a shift, a single-precision denormal flushed to zero (the product's float mode), multiplied by the
/// scale and narrowed toward zero, a half denormal kept. The narrowing's and the products' tests hold the card to it.
#[cfg(test)]
pub(crate) fn bf16_narrowed_half(bits: u16, scale: f32) -> u16 {
    let wide = u32::from(bits) << 16;
    let sign = ((wide >> 16) & 0x8000) as u16;
    let value = if wide & 0x7f80_0000 == 0 {
        0.0
    } else {
        f32::from_bits(wide & 0x7fff_ffff) * scale
    };
    if value >= 65_504.0 {
        return sign | 0x7bff;
    }
    if value >= f32::from_bits(0x3880_0000) {
        // 2^-14 and past: the exponent rebiased, the mantissa's ten high bits
        let b = value.to_bits();
        let exponent = ((b >> 23) & 0xff) as i32 - 127 + 15;
        return sign | (((exponent as u32) << 10) | ((b >> 13) & 0x3ff)) as u16;
    }
    sign | (value * 16_777_216.0) as u16
}

/// **The source tensor that holds row `row` of a plane made of `parts`** (each a source's name and rows, in the plane's
/// order; the review of `1bff18cf7`): a layer's fused query, key and value name the one the row lies in. A resident
/// plane's measured row lies in its group of 32, and every part is whole groups, so its part is the row's own.
fn source_at(parts: &[(String, usize)], row: usize) -> &str {
    let mut end = 0_usize;
    for (name, rows) in parts {
        end = end.saturating_add(*rows);
        if row < end {
            return name;
        }
    }
    parts.last().map_or("a Gemma 4 plane", |(name, _)| name)
}

/// **The widening a Gemma 4 engine's `BF16` products take** (the review of `2c1b4f012`, 2026-12-16), as the scale word
/// ([`super::product::BF16_SCALE_ARGUMENT`]; zero `2^16`): `planes[0]` is the head (the word table), the rest every
/// other plane the engine reads (the per-layer table and projection, each layer's matrices and its per-layer input
/// gate and projection), `maxima` their [`bf16_maxima`]. The head's alone in `BF16` keeps `2^16` (AMD's Quark release,
/// whose word table reaches 0.96875); any other plane in `BF16` takes [`GEMMA4_BF16_WIDEN`]'s `2^8`. A plane whose
/// largest magnitude `m` leaves half precision's range at the scale (`m · 2^k ≥ 2^16`, where narrowing toward zero would
/// saturate) lowers `k` until every plane fits; a plane that fits at no `k`, or holds an infinity or a NaN, is refused
/// by `name`.
fn bf16_widening(
    planes: &[Plane],
    maxima: &[Option<(u16, usize)>],
    name: impl Fn(usize, usize) -> String,
) -> io::Result<u32> {
    let layers = planes.iter().skip(1).any(|plane| plane.holds_bf16());
    let mut k: i32 = if layers {
        (GEMMA4_BF16_WIDEN >> 23) as i32 - 127
    } else {
        16
    };
    for (at, largest) in maxima.iter().enumerate() {
        let Some((largest, row)) = *largest else {
            continue;
        };
        if largest >= 0x7f80 {
            return Err(refused(format!(
                "`{}` holds an infinity or a NaN, which no BF16 product reads",
                name(at, row)
            )));
        }
        let magnitude = f32::from_bits(u32::from(largest) << 16);
        while k >= 0 && magnitude * (k as f32).exp2() >= 65_536.0 {
            k -= 1;
        }
        if k < 0 {
            return Err(refused(format!(
                "`{}` reaches {magnitude}, past half precision's range at every BF16 widening",
                name(at, row)
            )));
        }
    }
    Ok(if k == 16 { 0 } else { ((127 + k) as u32) << 23 })
}

/// **Whether a served Gemma 4 pool's sliding layers are rings of their window** (ADR-0069 amendment of 2026-12-05):
/// off, the pool is one lane of every row ([`KvRows::one_lane`]), its arenas, table and pricing what they were before
/// the lanes; on, the model's lanes ([`KvRows::lanes`]). The one switch of the series' engine side.
pub(crate) const GEMMA4_RINGS: bool = true;

/// **The lanes a served Gemma 4 pool is laid out by** ([`GEMMA4_RINGS`]): the one definition the pool's cut, the
/// program, the table and the pricing read.
pub(crate) fn gemma4_lanes(rows: &KvRows) -> KvLanes {
    if GEMMA4_RINGS {
        rows.lanes()
    } else {
        rows.one_lane()
    }
}

/// One layer of the engine.
#[derive(Debug)]
struct Layer {
    sliding: bool,
    place: RowPlace,
    /// **The lane and the slot of the layer's row** ([`KvLanes::of_row`]): the layer reads the slot's arenas and the
    /// lane's table row.
    lane: usize,
    slot: usize,
    head: usize,
    /// **The query heads the card attends** (the model's on a whole card, its share's on a rank of a group).
    query_heads: usize,
    /// The layer's key/value heads (the 12B's eight on a sliding layer and one on a full one; a rank's its share's).
    kv_heads: usize,
    /// **Whether the layer's values are its keys' projection** (a full layer of the 12B and the 31B, which carries no
    /// `attn_v`): the value norm reads the key's rows as the product wrote them, before the key's norm and rotary.
    values_from_keys: bool,
    /// **The query's plane, and an owning layer's key and value rows after it**: the image lays a layer's `attn_q`,
    /// `attn_k` and `attn_v` back to back (`tenta_execution_artifact`'s constructor order), so an owning layer's three
    /// are one plane of their rows, one product a pass, its output rows the query's heads, then the key's, then the
    /// value's (no value's where the values are the keys').
    query: Plane,
    /// An owning layer's key norm's offset in the constants.
    key_value: Option<u64>,
    /// The tiled attention program of the layer's shape ([`tiled_attention`]), chosen at the load.
    attention: Gemma4Kernel,
    output: Plane,
    gate: Plane,
    up: Plane,
    down: Plane,
    /// **The per-layer input's input gate, projection and post norm**, `None` for a model with no per-layer input
    /// (the 12B and the 31B).
    per_layer_input: Option<(Plane, Plane, u64)>,
    feed_forward: usize,
    /// **The runs of 256 attended columns each card of a sliced group projects** (ADR-0049 amendment of 2026-12-12), in
    /// slice order: the records' runs this card sends each peer and merges its own; `None` for a layer that is not cut
    /// in sequence slices.
    slice_runs: Option<Vec<std::ops::Range<usize>>>,
    attention_norm: u64,
    query_norm: u64,
    post_attention_norm: u64,
    feed_forward_norm: u64,
    post_feed_forward_norm: u64,
    output_scale: u64,
}

/// **The model's per-layer input** (E2B and E4B): the token table's first byte (in the card's arena, or in the host's
/// part), the projection of the embedded row and its norm.
#[derive(Clone, Copy, Debug)]
struct PerLayerInput {
    table_at: u64,
    projection: Plane,
    projection_norm: u64,
}

/// **Where the weights arena lies** (ADR-0016 amendment of 2026-12-02, decision 5, the fit of
/// `tenta_placement_host::place_gather_part`): `card`, the address of the arena's first byte on the card and
/// `card_bytes` of it there (whole, or its head before the per-layer token table's part where the card could not hold
/// it), and `table`, that part's first byte in host memory mapped into the card's address space and its bytes
/// (registered user pages, or the host piece of the dense engine's split arena: the gather reads a token's row over
/// the bus), or `None` where the arena is whole on the card. The caller owns the memory (the dense engine's
/// `WeightArena`) and keeps it while the engine lives.
///
/// `on_card` is the bytes of the arena from `card` that lie in the card's own memory (the arena's bytes where it is
/// whole there): past them the split arena's host piece holds the rest in the same address range. `stage` is the card
/// slot a layer whose planes reach past `on_card` is copied into once a pass ([`tenta_execution_artifact::layered_copy_spans`]), its address and
/// bytes, or `None` where every layer is on the card or the layers past it are read over the bus in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4Weights {
    pub(crate) card: u64,
    pub(crate) card_bytes: u64,
    pub(crate) table: Option<(u64, u64)>,
    pub(crate) on_card: u64,
    pub(crate) stage: Option<(u64, u64)>,
}

// The metadata's destination spans are widened to the copy kernel's quads.
const _: () = assert!(COPY_QUAD_BYTES == 16);

/// **The rows past which a pass copies its staged layers to the slot** (slice 5's staging, measured on the 8-bit 31B
/// on one R9700 at `--weights-on-card 22GiB`, 2026-12-12): a pass of up to one product tile's sixteen rows reads each
/// plane once in place, so a copy only adds a read (one client's decode 1.71 against 1.95 tokens a second staged), while
/// a prompt pass's tiles read a host plane once each (2K's prompt 343 against 258 t/s staged). Only the address a
/// product reads changes, never a bit.
const GEMMA4_STAGE_ROWS: usize = 16;

/// **The most rows a pass splits the vocabulary head's product for** on a group whose head splits
/// ([`gemma4_head_shares`]): a decode step's or a verify's rows. A wider pass computes the whole head on every rank,
/// the same bits ([`HeadSplit`]), so the buffer of whole rows holds this many.
pub(crate) const GEMMA4_HEAD_SPLIT_ROWS: usize = 64;

/// **The row tile a group splits the head in** (the vocabulary head's split): the tied, interleaved `Q6_K` plane of the
/// GGUF releases in its product's 128-row tiles (the 12B pair's decode lever of 2026-12-12), Muse Glimmer's untied
/// `Q4_K` head in its eight-bit direct product's 32-row workgroups (the Muse pair's decode lever of 2026-12-20); `None`
/// for any other head (an MLX or MXFP4 release's, computed whole on every rank). `muse` names a Muse Glimmer model, whose
/// head is `output.weight`; `tied_q6` a Gemma 4 model whose `token_embd.weight` is the interleaved `Q6_K` plane.
#[must_use]
pub(crate) const fn gemma4_head_tile(muse: bool, tied_q6: bool) -> Option<usize> {
    if muse {
        Some(super::q4k_int8::DIRECT_ROWS)
    } else if tied_q6 {
        Some(super::qwen::GEMM_Q6_ROWS_PER_GROUP)
    } else {
        None
    }
}

/// **The head's tile as a manifest names it** ([`gemma4_head_tile`]): a Muse Glimmer model's by its shape, a Gemma 4
/// model's by its word table's encoding. The placement's rule, the same as the engine's over its planes.
#[must_use]
pub(crate) fn gemma4_manifest_head_tile(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    manifest: &tenta_execution_artifact::ExecutionManifest,
) -> Option<usize> {
    let muse = matches!(
        tenta_pool_runtime::layered_of(shape),
        Ok(Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { .. }))
    );
    let tied_q6 = !muse
        && manifest.tensors.iter().any(|tensor| {
            tensor.name == "token_embd.weight"
                && tensor.encoding == tenta_execution_artifact::GEMMA4_Q6_K
        });
    gemma4_head_tile(muse, tied_q6)
}

/// **The rows of the head each rank of a group of `ranks` computes**
/// (`tenta_tensor_parallel::residency::vocabulary_head_shares` over the head's tile, [`gemma4_head_tile`]); `None` for
/// one card, a head with no tile or a vocabulary that does not halve in whole tiles. The one rule the engine, the group
/// state and the placement's price read.
#[must_use]
pub(crate) fn gemma4_head_shares(
    vocabulary: usize,
    tile: Option<usize>,
    ranks: usize,
) -> Option<Vec<std::ops::Range<usize>>> {
    tenta_tensor_parallel::residency::vocabulary_head_shares(vocabulary, tile?, ranks)
}

/// **The card bytes of a rank's buffer of whole logits rows** where its group splits the head ([`gemma4_head_shares`]),
/// in whole allocation granules; zero where it does not.
#[must_use]
pub(crate) fn gemma4_head_rows_bytes(vocabulary: usize, tile: Option<usize>, ranks: usize) -> u64 {
    if gemma4_head_shares(vocabulary, tile, ranks).is_none() {
        return 0;
    }
    gemma4_head_buffer_bytes(vocabulary)
}

/// **The card bytes of one buffer of [`GEMMA4_HEAD_SPLIT_ROWS`] whole logits rows**, in whole allocation granules.
#[must_use]
pub(crate) fn gemma4_head_buffer_bytes(vocabulary: usize) -> u64 {
    let granule = super::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    super::qwen::allocation_bytes((GEMMA4_HEAD_SPLIT_ROWS * vocabulary * 4) as u64)
        .div_ceil(granule)
        * granule
}

/// **A rank's share of the split head** (the vocabulary head's split): its rows of the vocabulary, its buffer of whole
/// rows (the group state's, mapped into every other card of the process), every peer's buffer in rank order, and the
/// exchange the shares land behind. A pass of at most [`GEMMA4_HEAD_SPLIT_ROWS`] rows computes its rows of the head into
/// its own buffer at their place in a whole row, copies them into every peer's, and cuts the exchange; every rank's soft
/// cap and picks then read whole rows. A row of logits depends on its own weights alone, so each logit, and so each
/// pick, is the bits of the head computed whole. Muse Glimmer's head scale `m` is applied by every rank over the whole
/// rows after the cut, element by element: the bits of `m · (W h)` computed whole.
#[derive(Clone, Debug)]
pub(crate) struct HeadSplit {
    pub(crate) rows: std::ops::Range<usize>,
    pub(crate) own: u64,
    pub(crate) peers: Vec<u64>,
}

/// **The layers past the card copied through two card slots** (slice 5's staging; the double buffer of 2026-12-13): the
/// slots, one slot's bytes, the span of every layer whose planes reach past what the card holds, the shared order of
/// the slots (`tenta_spill::CardSlots`), the copy queue the next layer's copy runs on while the current one is read,
/// the slot and span the products of the layer being queued read, and the unit whose last reader is not yet marked.
struct Staging {
    slots: [u64; tenta_spill::CARD_SLOTS],
    bytes: u64,
    spans: Vec<Option<(u64, u64)>>,
    order: tenta_spill::CardSlots<(u64, u64)>,
    copies: super::slot_copies::SlotCopies,
    current: Option<(u64, u64, u64)>,
    open: Option<usize>,
}

/// **The caller's key/value pool, as the programs read it**: one key arena and one value arena a lane's slot
/// ([`gemma4_lanes`]: a block of a lane holds a position's row of `row_bytes` half-precision bytes in each slot); each
/// run names its seat's own table row of each lane ([`Gemma4Run::tables`]). The engine owns none of it: the seats, the blocks, their
/// mapping and every road below the card (spill, swap, the stores, the prefix cache) are the dense machinery's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4PoolView {
    pub(crate) keys: Vec<u64>,
    pub(crate) values: Vec<u64>,
    pub(crate) row_bytes: u64,
    /// **Each pool lane's tiles a table block** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): one, or a
    /// lane cut by key heads in a table of `16 · s` positions a block `s`, whose programs read a pool row of
    /// `row_bytes / s` a position through the tiled table. Empty: one a lane.
    pub(crate) tiles: Vec<u64>,
    /// **The pool is the FP8 cache** (ADR-0050 amendment of 2026-12-07): a byte an element, written by the norm's codes
    /// and read by the FP8 programs of the layers' attention ([`Gemma4Kernel::over_codes`]).
    pub(crate) codes: bool,
}

impl Gemma4PoolView {
    /// The keys and values of the layer at `place` of pool lane `lane`, its row in the arenas of slot `slot`.
    fn place(&self, slot: usize, lane: usize, place: RowPlace) -> io::Result<PoolPlace> {
        let tiles = self.tiles.get(lane).copied().unwrap_or(1).max(1);
        Ok(PoolPlace {
            keys: *self
                .keys
                .get(slot)
                .ok_or_else(|| refused("a Gemma 4 layer's slot past the pool's arenas"))?,
            values: *self
                .values
                .get(slot)
                .ok_or_else(|| refused("a Gemma 4 layer's slot past the pool's arenas"))?,
            row_bytes: self.row_bytes / tiles,
            // (a tiled lane's layer lies at `1/s` of its place in each tile's row, `gemma4_pool_shape`)
            offset: (place.offset / tiles as usize) as u64,
            codes: self.codes,
        })
    }
}

/// **The wave's buffers on the card**, each sized for [`GEMMA4_WAVE_ROWS`] rows.
struct Scratch {
    tokens: MemoryBuffer,
    /// The rows' (first table entry, position) pairs: the wave's, then the rows read's, one pair of halves a chained
    /// lane ([`CHAIN_LANES`]; an ordinary step takes lane zero's), each half one table a pool lane (the rows' table rows
    /// of that lane, [`Gemma4Engine::row_table_at`]).
    row_table: MemoryBuffer,
    state: MemoryBuffer,
    kept: MemoryBuffer,
    normed: MemoryBuffer,
    /// The products' half-precision activation tile, lane-major in groups of sixteen rows.
    tile: MemoryBuffer,
    /// A layer's query rows, and an owning layer's key and value rows after them, of one product.
    query: MemoryBuffer,
    query_normed: MemoryBuffer,
    key_normed: MemoryBuffer,
    value_normed: MemoryBuffer,
    attended: MemoryBuffer,
    projected: MemoryBuffer,
    gate: MemoryBuffer,
    up: MemoryBuffer,
    inputs: MemoryBuffer,
    kept_inputs: MemoryBuffer,
    first: MemoryBuffer,
    second: MemoryBuffer,
    small: MemoryBuffer,
    /// The head's rows read ([`GEMMA4_HEAD_ROWS`] at most), on the card.
    head: MemoryBuffer,
    logits: MemoryBuffer,
    /// **A chained pass's token ids and their sources** (ABI 44 group 41), one area a lane: [`CHAIN_ROWS`] ids, then
    /// as many sources (`ChainIds` writes a row's id from the previous pass's pick, [`chain_ids_dispatch`]).
    chain_ids: MemoryBuffer,
    /// **The tile the attention and the GELU gates write**, `tile`'s twin: the output and the down products read
    /// bytes no product read since the last acquire, so they acquire nothing ([`super::fences`]). The products read
    /// whichever tile was written last ([`Gemma4Engine::tile_at`]).
    second_tile: MemoryBuffer,
}

/// **The buffers of [`scratch_bytes`] that grow with a wave's rows**, by index: every one but the head's rows, the
/// logits and the chained ids, which a wave of any width reads the same.
const WAVE_ROW_BUFFERS: [usize; 20] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22,
];

impl Scratch {
    /// The buffers that grow with a wave's rows, in [`WAVE_ROW_BUFFERS`]' order.
    fn wave_rows_mut(&mut self) -> [&mut MemoryBuffer; 20] {
        [
            &mut self.tokens,
            &mut self.row_table,
            &mut self.state,
            &mut self.kept,
            &mut self.normed,
            &mut self.tile,
            &mut self.query,
            &mut self.query_normed,
            &mut self.key_normed,
            &mut self.value_normed,
            &mut self.attended,
            &mut self.projected,
            &mut self.gate,
            &mut self.up,
            &mut self.inputs,
            &mut self.kept_inputs,
            &mut self.first,
            &mut self.second,
            &mut self.small,
            &mut self.second_tile,
        ]
    }
}

/// **One set of a wave's rows the engine is not running on** (the pass scratch record, ADR-0067 amendment of
/// 2026-12-08): the buffers of [`WAVE_ROW_BUFFERS`] and the FP8 prompt products' tile, scales, maxima and split region
/// for `rows` rows. A whole card runs on its floor set; while a lone prompt's wide wave holds the record, the wide set
/// is swapped in and the floor set waits here, and the wide set goes back by the same swap.
pub(crate) struct WaveSet {
    rows: usize,
    buffers: Vec<MemoryBuffer>,
    /// `codes`, `scales`, `maxima` and the split region, where the engine runs the FP8 prompt products.
    fp8: Option<(
        MemoryBuffer,
        MemoryBuffer,
        MemoryBuffer,
        Option<MemoryBuffer>,
    )>,
}

impl WaveSet {
    /// Every buffer of the set, for its give-back.
    pub(crate) fn into_buffers(self) -> Vec<MemoryBuffer> {
        let mut buffers = self.buffers;
        if let Some((codes, scales, maxima, split)) = self.fp8 {
            buffers.extend([codes, scales, maxima]);
            buffers.extend(split);
        }
        buffers
    }
}

/// Bytes of one lane's area of [`Scratch::chain_ids`]: its ids, then its sources.
const CHAIN_IDS_LANE_BYTES: usize = 2 * CHAIN_ROWS * 4;

/// **A chained pass on the card** (ABI 44 group 41, its sampled rows ABI 70's): its lane (and selection page), each
/// row's draw (greedy or sampled under its own parameters), and when it was submitted.
#[derive(Debug)]
struct ChainedPass {
    lane: usize,
    draws: Vec<RowDraw>,
    started: std::time::Instant,
    /// **Each row's seat and position**, for the drafter's append at the collect (none without a drafter).
    rows: Vec<(usize, usize)>,
}

/// **How a row a step reads is answered** (ADR-0063, ABI 45/46 group 42): whole, its logits copied to the host, or
/// picked on the card, greedily, drawn under its own parameters or judging a draft's token under them, only the pick's
/// word and record crossing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RowDraw {
    Row,
    Greedy,
    Sampled(SamplingParamsRepr),
    /// `SpeculativePickRepr::of_row` of a row with a draft token after it.
    Judged(SamplingParamsRepr, super::qwen::JudgedProposal),
}

impl RowDraw {
    /// **A speculative row of a vocabulary of `rows`** (ABI 46): judging `proposal`'s token, or the plain draw where
    /// the definition judges none (a run's last row, or a proposal whose token has no weight).
    #[must_use]
    pub(crate) fn speculative(
        params: SamplingParamsRepr,
        proposal: Option<&DraftProposalRepr>,
        rows: usize,
    ) -> Self {
        proposal
            .and_then(|proposal| super::qwen::JudgedProposal::of(proposal, &params, rows))
            .map_or(Self::Sampled(params), |judge| Self::Judged(params, judge))
    }

    /// The parameters a row is drawn under, `None` for a greedy pick and a row answered whole.
    fn params(&self) -> Option<&SamplingParamsRepr> {
        match self {
            Self::Sampled(params) | Self::Judged(params, _) => Some(params),
            Self::Row | Self::Greedy => None,
        }
    }

    /// The soft-cap the row is read under before it is drawn (ABI 71), `None` where it has none.
    fn cap(&self) -> Option<f32> {
        self.params()
            .map(|params| params.soft_cap)
            .filter(|cap| cap.to_bits() != 0)
    }
}

/// **What a drawn step answers**: each run's rows answered whole (none where it asks for none or every one was picked),
/// and the picks made on the card in the rows' order.
pub(crate) type StepAnswers = (Vec<Option<Vec<f32>>>, Vec<Picked>);

/// **A pick a step made on the card**, as its program wrote it and the selection word confirmed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Picked {
    Greedy(GreedyPickRepr),
    Sampled(SampledPickRepr),
    Judged(SpeculativePickRepr),
}

/// **One run of a step**: `tokens` written at positions `first ..` of a seat whose blocks lie, one table row a pool
/// lane, at the addresses `tables` (`u32` block numbers from the seat's first block: the pool's row of the seat's lane
/// based its origin's entries before it, or a staged seat's stage row), which holds `held` positions and has `mapped`
/// positions' blocks mapped there; the logits `logits` asks for answered (its last token's, or every token's in
/// order). Two runs of one step never name overlapping table rows of a lane.
#[derive(Clone, Debug)]
pub(crate) struct Gemma4Run<'a> {
    /// One a pool lane ([`gemma4_lanes`]), in lane order.
    pub(crate) tables: Vec<u64>,
    pub(crate) held: usize,
    pub(crate) mapped: usize,
    pub(crate) tokens: &'a [u32],
    pub(crate) first: usize,
    /// **The logits the run asks for**: none, its last row's (a prompt's last chunk, a decode row), or every row's (a
    /// verify run, each row the bits it answers as a step of its own), the shared `RowsRead`.
    pub(crate) logits: RowsRead,
}

impl Gemma4Run<'_> {
    /// **The bytes of lane `lane`'s table row this run reads**: one `u32` block number a mapped block of `block`
    /// positions (at least one),
    /// from its table. Two runs whose ranges of one lane overlap would write one block twice, whether they name one
    /// address or not.
    fn table_entries(&self, lane: usize, block: usize) -> (u64, u64) {
        let blocks = self.mapped.div_ceil(block).max(1) as u64;
        let table = self.tables.get(lane).copied().unwrap_or(0);
        (table, table.saturating_add(blocks * 4))
    }
}

/// **The model's figures.**
#[derive(Clone, Debug)]
struct Figures {
    hidden: usize,
    vocabulary: usize,
    per_layer: usize,
    epsilon: f32,
    embedding_scale: f32,
    /// The widest query row, key/value row, feed-forward and product input of any layer.
    queries: usize,
    kv_width: usize,
    feed_forward: usize,
    widest_input: usize,
    /// **The widest row of a layer's query product**: its query, key and value heads, and beside them Muse Glimmer's
    /// output gate (one product, a row's heads in that order), so a pass's padded tokens stay in the buffer.
    query_row: usize,
    sliding_half: usize,
    full_half: usize,
}

impl Figures {
    /// **The figures a block determines**: its widths, and the widest query row, key/value row, feed-forward and product
    /// input of any of its layers. One definition for the engine's scratch and for its price.
    fn of(block: &Gemma4Metadata) -> Self {
        let count = |value: u32| value as usize;
        let (hidden, query_heads) = (count(block.hidden), count(block.query_heads));
        let per_layer = count(block.per_layer_input);
        let head_of = |full: bool| {
            block
                .layers
                .iter()
                .filter(|layer| (layer.attention == GEMMA4_FULL_ATTENTION) == full)
                .map(|layer| count(layer.head_width))
                .next_back()
        };
        // (Muse Glimmer's full layers rotate nothing: no full angle table)
        let (sliding_head, full_head) = (
            head_of(false),
            head_of(true).filter(|_| !muse::reads_as_muse(block)),
        );
        let queries = block
            .layers
            .iter()
            .map(|layer| query_heads * count(layer.head_width))
            .max()
            .unwrap_or(0);
        let kv_width = block
            .layers
            .iter()
            .map(|layer| count(layer.kv_heads) * count(layer.head_width))
            .max()
            .unwrap_or(0);
        let feed_forward = block
            .layers
            .iter()
            .map(|layer| count(layer.feed_forward))
            .max()
            .unwrap_or(0);
        Self {
            hidden,
            vocabulary: count(block.vocabulary),
            per_layer,
            epsilon: f32::from_bits(block.epsilon_bits),
            embedding_scale: f32::from_bits(block.embedding_scale_bits),
            queries,
            kv_width,
            feed_forward,
            widest_input: hidden.max(queries).max(feed_forward).max(per_layer),
            query_row: queries
                + 2 * kv_width
                + if muse::reads_as_muse(block) {
                    queries
                } else {
                    0
                },
            sliding_half: sliding_head.map_or(0, |head| head / 2),
            full_half: full_head.map_or(0, |head| head / 2),
        }
    }
}

/// **Where the logits lie among the scratch buffers** ([`scratch_bytes`]): the one buffer in host memory. The tied
/// head writes its rows across the bus and the host reads them as its own memory; read on the card behind the PCIe
/// aperture, a row of 262,144 logits took the host 10 ms (2026-12-03, `gemma4_phases_priced_by_the_device_stamps`:
/// 20 ms of a 43 ms decode step on one seat, 81 ms of 108 on eight), as the dense engine's `batch_logits` measured for
/// Bielik. The head writes its tile's rows on the card ([`Scratch::head`]) and only the rows read are copied across:
/// a tile of sixteen rows written across the bus took 12.3 ms a decode step (2026-12-03, the dense engine's products).
const LOGITS_AT: usize = 20;

/// **The bytes of each scratch buffer** (the fields of `Scratch`, in order) for `figures`, a per-layer input of
/// `width` and a pool of `lanes` lanes (the row table holds a table a lane): `rows` rows of each, the engine's widest
/// wave ([`gemma4_wave_rows`]).
fn scratch_bytes(figures: &Figures, width: usize, lanes: usize, rows: usize) -> [usize; 23] {
    let f32s = |count: usize| rows * count * 4;
    [
        rows * 4,
        CHAIN_LANES * 2 * lanes * rows * GEMMA4_ROW_ENTRY_BYTES,
        f32s(figures.hidden),
        f32s(figures.hidden),
        f32s(figures.hidden),
        rows * figures.widest_input * 2,
        // a layer's query, key and value rows of one product, and the query's heads normed
        f32s(figures.query_row),
        f32s(figures.queries),
        f32s(figures.kv_width),
        f32s(figures.kv_width),
        f32s(figures.queries),
        f32s(figures.hidden),
        f32s(figures.feed_forward),
        f32s(figures.feed_forward),
        f32s(width),
        f32s(width),
        f32s(width),
        f32s(width),
        f32s(figures.per_layer),
        GEMMA4_HEAD_ROWS * figures.vocabulary * 4,
        GEMMA4_HEAD_ROWS * figures.vocabulary * 4,
        CHAIN_LANES * CHAIN_IDS_LANE_BYTES,
        rows * figures.widest_input * 2,
    ]
}

/// **The positions of the resident angle tables** for a served window of `window` positions: the window in whole
/// blocks, as the pool's geometry holds it ([`dense_geometry_of`]).
///
/// # Errors
///
/// A window the geometry refuses.
pub(crate) fn angle_positions(window: usize) -> io::Result<usize> {
    Ok(dense_geometry_of(1, window, 1)?.positions())
}

/// The bytes of the resident angle tables of `positions` positions: a cosine and a sine of every pair of both kinds.
const fn angle_table_bytes(figures: &Figures, positions: usize) -> usize {
    positions * 2 * (figures.sliding_half + figures.full_half) * 4
}

/// Positions of the angle tables computed on the host and written to the card at once.
const ANGLE_POSITIONS_A_WRITE: usize = 1024;

/// **The resident angle tables** of `positions` positions on the card: every position's sliding row (a cosine and a
/// sine of each of `sliding`'s pairs, the shared `rotary_angles`), then every position's full row, written once.
fn angle_tables(
    context: &NativeContext,
    positions: usize,
    sliding: &[f64],
    full: &[f64],
) -> io::Result<MemoryBuffer> {
    let bytes = positions * 2 * (sliding.len() + full.len()) * 4;
    let mut table = device(context, bytes)?;
    let mut at = 0;
    for frequencies in [sliding, full] {
        let width = 2 * frequencies.len();
        let mut first = 0;
        while first < positions {
            let count = ANGLE_POSITIONS_A_WRITE.min(positions - first);
            let mut rows = vec![0.0_f32; count * width];
            for (offset, row) in rows.chunks_exact_mut(width.max(1)).enumerate() {
                rotary_angles(frequencies, first + offset, row);
            }
            table.write(at, &words(&rows, f32::to_le_bytes))?;
            at += rows.len() * 4;
            first += count;
        }
    }
    Ok(table)
}

/// **What a Gemma 4 program holds on the card beside its weights and its pool** (ABI 22 `plan_working_set_bytes`,
/// priced from the image's metadata as the engine cuts it): its runner's code and queue, the constants span, every
/// scratch buffer of a wave (the row table one table a pool lane) and the resident angle tables of the served window
/// of `window` positions, each in the pages its allocation takes; in host memory beside its logits, the pool's block
/// table of `seats` seats (one row a lane of a seat, `ceil(window / 16) + 1` entries a row: ADR-0069 amendment of
/// 2026-12-05, decision 8).
///
/// # Errors
///
/// Metadata with no Gemma 4 block, or a figure past sixty-four bits.
pub(crate) fn gemma4_working_set(
    metadata: &ResidentMetadata,
    seats: usize,
    window: usize,
    fp8_prompt: bool,
) -> io::Result<tenta_device::plugin::repr::WorkingSetRepr> {
    let block = metadata
        .gemma4
        .as_ref()
        .ok_or_else(|| invalid("a Gemma 4 image carries the Gemma 4 text block"))?;
    let constants = metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == 1)
        .map(|source| source.destination_offset + source.destination_length)
        .max()
        .unwrap_or(0);
    // (a release's `BF16` vectors widened past the span, as the engine holds them)
    let constants = widened_constants_len(metadata, constants);
    // **the FP8 prompt products' buffers** (`Fp8Prompt`), where the model's precision names them: a wave's E4M3 tile,
    // its scales and maxima, and one reference byte a row of every MXFP4 plane
    let fp8 = if fp8_prompt {
        let rows: u64 = metadata
            .sources
            .iter()
            .filter(|source| {
                source.destination_span == 0 && source.destination_encoding == MXFP4_RESIDENT
            })
            .map(|source| u64::from(source.destination_rows))
            .sum();
        let rows =
            usize::try_from(rows).map_err(|_| invalid("MXFP4 rows past this platform's word"))?;
        // the split region of the widest plane the eight-bit products split: `Q4_0`'s 256-column steps, an MLX
        // release's 4-bit affine planes' 128-column steps (`fp8_prompt_program`)
        let split = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 0)
            .filter_map(|source| {
                let step = match source.destination_encoding {
                    Q4_0_SOURCE => 256,
                    MLX_AFFINE_RESIDENT => {
                        let layout = tenta_schedule::dense::affine_of(
                            source,
                            tenta_execution_artifact::AffineScaleEncoding::F32,
                        )
                        .ok()?;
                        fp8_prompt_program(Kind::Affine(layout))?.1
                    }
                    _ => return None,
                };
                Some(q4_0_w4a8_split_bytes(
                    source.destination_rows as usize,
                    source.destination_columns as usize / step,
                    gemma4_scratch_rows(true, 1),
                ))
            })
            .max()
            .unwrap_or(0);
        fp8_prompt_bytes(
            &Figures::of(block),
            rows,
            split,
            gemma4_scratch_rows(true, 1),
        )
        .into_iter()
        .filter(|bytes| *bytes > 0)
        .collect()
    } else {
        Vec::new()
    };
    gemma4_working_set_of(
        block,
        &metadata.shape,
        constants,
        (seats, window),
        Gemma4Waves::of(
            &metadata.shape,
            1,
            muse::resident_block(metadata, block).is_some(),
        ),
        &fp8,
        (
            gemma4_rank_spread_bytes(block, &metadata.shape, 0, 1)?,
            gemma4_rank_table(&metadata.shape, 0, 1)?,
        ),
    )
}

/// **Rank `rank`'s block table as its load cuts it** in a group of `ranks` (one card: `0` of `1`): the positions of a
/// table block ([`gemma4_table_block`]) and the tiles of its tiled mirror (`TiledTable`), zero where no lane of its pool
/// is read through one ([`gemma4_tiled_lanes`]), so the working set prices both host buffers.
///
/// # Errors
///
/// What [`gemma4_pool_shape`] or [`gemma4_rank_places`] refuses.
pub(crate) fn gemma4_rank_table(
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<(usize, usize)> {
    let table_block = if ranks > 1 {
        gemma4_table_block(shape, ranks)
    } else {
        super::chunk::KV_BLOCK_POSITIONS
    };
    let tiles = table_block / super::chunk::KV_BLOCK_POSITIONS;
    if tiles < 2 {
        return Ok((table_block, 0));
    }
    let rows = KvRows::of(&gemma4_pool_shape(shape, rank, ranks)?)
        .ok_or_else(|| invalid("the Gemma 4 shape states no key/value rows"))?;
    let lanes = gemma4_lanes(&rows);
    let tiled = gemma4_tiled_lanes(&gemma4_rank_places(shape, rank, ranks)?, &rows, &lanes)?;
    Ok((table_block, if tiled.contains(&true) { tiles } else { 0 }))
}

/// **How the FP8 prompt products read a layer plane, for their pricing**: an MXFP4 plane by its rows' reference bytes,
/// a `Q4_0` or affine plane split in its own steps (`fp8_prompt_program`: 256 columns a `Q4_0` step, 128 an affine one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fp8Plane {
    Referenced,
    Split(usize),
}

/// **The FP8 prompt products' bytes rank `rank` of a group of `ranks` holds** (`Fp8Prompt::new` over the rank's planes,
/// [`layer_planes`]' cut): a wave's E4M3 tile, its scales and maxima (the whole model's figures, as the engine's), one
/// reference byte a row of each MXFP4 plane the rank reads and the split region of its widest split plane. Each layer
/// plane is priced by its own source's stored encoding (`plane`: [`Fp8Plane`] of the source of that name; a release may
/// keep some planes in `Q4_0`), as `Sources::matrix` reads it. The embedding, the per-layer
/// token table and its projection are `Q6_K`, `BF16` or `F16` planes, which `Fp8Prompt` neither references nor splits,
/// so they hold none of these bytes. One card is the group of one.
///
/// # Errors
///
/// A share the rule refuses, or a feed-forward the partition does not cut.
pub(crate) fn gemma4_rank_fp8_prompt_bytes(
    block: &Gemma4Metadata,
    shape: &ModelShape,
    (rank, ranks): (usize, usize),
    plane: &dyn Fn(&str) -> Fp8Plane,
) -> io::Result<Vec<usize>> {
    let heads = gemma4_rank_heads(shape, rank, ranks)?;
    let count = |value: u32| value as usize;
    let (hidden, per_layer) = (count(block.hidden), count(block.per_layer_input));
    let (mut rows, mut split) = (0_usize, 0_usize);
    for (index, layer) in block.layers.iter().enumerate() {
        let share = heads
            .get(index)
            .ok_or_else(|| invalid("a Gemma 4 layer past the rank's heads"))?;
        let head = count(layer.head_width);
        let owned = match (count(layer.producer) == index, layer.values) {
            (false, _) => 0,
            (true, GEMMA4_VALUES_FROM_KEYS) => 1,
            (true, _) => 2,
        };
        let queries = share.query.len() * head;
        let feed_forward = feed_forward_share(count(layer.feed_forward), rank, ranks)?.len();
        // (the query plane carries an owning layer's key and value rows, in its encoding)
        let mut planes = vec![
            (
                "attn_q.weight",
                queries + owned * share.key.len() * head,
                hidden,
            ),
            ("attn_output.weight", hidden, queries),
            ("ffn_gate.weight", feed_forward, hidden),
            ("ffn_up.weight", feed_forward, hidden),
            ("ffn_down.weight", hidden, feed_forward),
        ];
        if per_layer > 0 {
            planes.extend([
                ("inp_gate.weight", per_layer, hidden),
                ("proj.weight", hidden, per_layer),
            ]);
        }
        for (source, plane_rows, columns) in planes {
            match plane(&format!("blk.{index}.{source}")) {
                Fp8Plane::Referenced => rows += plane_rows,
                Fp8Plane::Split(step) => {
                    split = split.max(q4_0_w4a8_split_bytes(
                        plane_rows,
                        columns / step,
                        gemma4_scratch_rows(true, ranks),
                    ));
                }
            }
        }
    }
    Ok(fp8_prompt_bytes(
        &Figures::of(block),
        rows,
        split,
        gemma4_scratch_rows(true, ranks),
    )
    .into_iter()
    .filter(|bytes| *bytes > 0)
    .collect())
}

/// [`gemma4_working_set`] of a Gemma 4 `block` and its `shape` whose constants span holds `constants` bytes: what a
/// group's placement word prices a rank by (a rank's scratch, lanes and tables are the whole model's,
/// `Gemma4Engine::new`), read off the shape and the manifest where no metadata is at hand.
///
/// # Errors
///
/// What [`gemma4_working_set`] refuses.
///
/// `waves` describes permanent scratch and the widest pass, beside the spread region's
/// bytes, the rank's table block and its mirror's tiles ([`gemma4_rank_table`]).
pub(crate) fn gemma4_working_set_of(
    block: &Gemma4Metadata,
    shape: &ModelShape,
    constants: u64,
    (seats, window): (usize, usize),
    waves: Gemma4Waves,
    fp8_prompt: &[usize],
    (spread, (table_block, mirror_tiles)): (u64, (usize, usize)),
) -> io::Result<tenta_device::plugin::repr::WorkingSetRepr> {
    let figures = Figures::of(block);
    let width = block.layers.len() * figures.per_layer;
    let rows =
        KvRows::of(shape).ok_or_else(|| invalid("the Gemma 4 shape states no key/value rows"))?;
    let lanes = gemma4_lanes(&rows).lanes().len();
    let allocated = |bytes: u64| bytes.max(4).next_multiple_of(4096);
    let mut runner = WhisperRunner::<Gemma4Kernel>::card_bytes().to_vec();
    runner.push(crate::queue::EOP_BYTES);
    // **the dense engine's own runner** the program is a part of (its code, argument arena and queues, as the Bielik
    // program's road prices it): the pool's moves and the transfer images dispatch on it
    use crate::kernels::qwen::DispatchRunner;
    runner.extend(DispatchRunner::device_allocations(
        DispatchRunner::kernarg_kind(),
    ));
    let wave_rows = waves.permanent;
    let bytes = scratch_bytes(&figures, width, lanes, wave_rows);
    let mut scratch: Vec<u64> = bytes
        .iter()
        .enumerate()
        .filter(|(at, _)| *at != LOGITS_AT)
        .map(|(_, bytes)| allocated(*bytes as u64))
        .collect();
    if let Some(buffers) = waves.activations(&figures) {
        scratch.extend(buffers.map(|bytes| allocated(bytes as u64)));
    }
    scratch.push(allocated(constants));
    scratch.push(allocated(
        angle_table_bytes(&figures, angle_positions(window)?) as u64,
    ));
    scratch.push(allocated(records_bytes(block.layers.len())));
    scratch.push(allocated(spread));
    scratch.push(allocated(cut_rows_bytes(&figures, width, wave_rows) as u64));
    scratch.extend(fp8_prompt.iter().map(|bytes| allocated(*bytes as u64)));
    // the program's logits and the dense engine's transfer banks (a model whose seats rewind moves prefix and seat
    // images, ABI 28 group 30 and group 43) in host memory
    let host = allocated(bytes[LOGITS_AT] as u64)
        + allocated((SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64)
        + crate::kernels::transfer::TRANSFER_STAGING_BYTES;
    // the block table in the table's own blocks, and its tiled mirror (`s` entries an entry) where a lane reads one
    let table = tenta_pool_runtime::block_table_bytes(seats, lanes, window, table_block)?;
    let mirror = if mirror_tiles > 1 {
        allocated(table * mirror_tiles as u64)
    } else {
        0
    };
    let host = host + allocated(table) + mirror;
    super::whisper::runner_working_set(&runner, &scratch, host)
        .map_err(|past| invalid(past.to_string()))
}

/// **One of the dense engine's dispatches as an entry of Gemma's runner**: the entry and the argument block written as
/// the dense runner writes it (each word eight bytes in turn, a later one over an earlier where they overlap).
///
/// # Errors
///
/// A program Gemma's runner does not carry, or a word past the program's block.
pub(crate) fn dense_entry(dispatch: &Dispatch) -> io::Result<(Gemma4Kernel, Vec<u8>)> {
    let kernel = Gemma4Kernel::of_dense(dispatch.program).ok_or_else(|| {
        invalid(format!(
            "{:?} is not a program Gemma 4's runner carries",
            dispatch.program
        ))
    })?;
    let mut block = vec![0_u8; usize::from(kernel.kernarg_bytes())];
    for (offset, value) in &dispatch.arguments {
        let end = (offset + 8).min(block.len());
        if *offset >= end {
            return Err(invalid(format!(
                "{:?}'s argument at {offset} lies past its block",
                dispatch.program
            )));
        }
        block[*offset..end].copy_from_slice(&value.to_le_bytes()[..end - offset]);
    }
    Ok((kernel, block))
}

/// **Gemma 4's text engine on one card.**
pub(crate) struct Gemma4Engine {
    runner: WhisperRunner<Gemma4Kernel>,
    weights: Gemma4Weights,
    /// The staged layers' slot and spans, `None` where no layer is staged.
    staging: Option<Staging>,
    /// **This rank's share of the split head** ([`HeadSplit`]), set once the group connects; `None` on one card, a
    /// group that keeps its head whole, or a group with a remote rank.
    head_split: Option<HeadSplit>,
    /// **The words no pick answers** (ABI 85): masked out of the head's whole rows right behind it (a split head's
    /// behind its exchange's cut), `None` for a model that suppresses nothing.
    suppressed: Option<super::suppressed::SuppressedWords>,
    /// The per-layer input, `None` for a model that has none.
    per_layer_input: Option<PerLayerInput>,
    constants: MemoryBuffer,
    figures: Figures,
    layers: Vec<Layer>,
    embedding: Plane,
    output_norm: u64,
    /// **Muse Glimmer's own figures, its untied head and its eight-bit activations' buffers** (ADR-0016 amendment of
    /// 2026-12-19, kind 18), `None` for a Gemma 4 model.
    muse: Option<MuseRoad>,
    /// **The resident angle tables** ([`angle_tables`]): every position of the served window's sliding row, then every
    /// position's full row, written once at the load. A head norm's rotary reads the row of its row's position.
    angles: MemoryBuffer,
    /// The positions the angle tables hold ([`angle_positions`]).
    positions: usize,
    skip_from: Option<usize>,
    /// **The DFlash drafter this program captures for and drafts with** ([`dflash::Gemma4Drafter`]), where attached.
    dflash: Option<Box<dflash::Gemma4Drafter>>,
    rows: KvRows,
    /// **The lanes the pool is laid out by** ([`gemma4_lanes`]).
    lanes: KvLanes,
    scratch: Scratch,
    /// **The tiled attention's seat records** (the card's memory, which the host writes across the bus while the wave
    /// is queued): a slot of a wave's rows' records for each layer and each half of the row table, one set a chained
    /// lane. In uncached host memory, every attention workgroup read its record across the bus before it could start.
    records: MemoryBuffer,
    /// **The region the attention's walks spread over workgroups publish through** (the card's memory, written and
    /// read by the attention alone): each workgroup's sums at its wave rows, and a counter a tile, head and half.
    /// One region for both lanes of a chained step: their passes run one after the other on the card.
    spread: MemoryBuffer,
    /// **Where the key-head layers' part of [`Self::spread`] begins** (ADR-0049 amendment of 2026-12-12, each kind by its
    /// own rule, [`spread_parts`]): zero where every layer reads the region's start.
    spread_keys_at: u64,
    /// The current wave's segments of each half (the wave's rows, the rows read past the skip), one list a pool lane
    /// (each segment naming that lane's table row): consecutive rows of one seat at consecutive positions.
    segments: [Vec<Vec<TiledRows>>; 2],
    /// **The picks' selection page** (ADR-0063, ABI 45 group 42): a row drawn on the card writes its word and its
    /// sixteen-byte record here, and nothing else of the row crosses to the host.
    selection: SelectionBuffer,
    /// **Whether the next dispatch runs beside the one before it** ([`Self::beside`]): it reads nothing that one writes
    /// and writes nothing it reads, so its packet carries no barrier.
    next_beside: bool,
    /// **Whether the E4M3 codes hold the current tile** (the FP8 prompt): the last product took the eight-bit road, so
    /// a product beside it reads its codes; one that fell back to the exact product leaves none for the next.
    fp8_codes_current: bool,
    /// **Whether the tile's writer left it MXFP4-quantized** ([`Self::quantizes_tile`]): the norm or the gate wrote
    /// what `MxQuantizeHalf` leaves, so the next product runs none.
    tile_quantized: bool,
    /// **The tile the next product reads**: the one its writer wrote last (`Scratch::tile` for a norm and the tile's
    /// copy, `Scratch::second_tile` for the attention and the GELU gates).
    tile_at: u64,
    /// **Whether the E4M3 codes the next product reads are written** ([`Self::fused_feed_forward`]'s `HalfFp8`): the
    /// down product runs no quantization of the tile.
    fp8_codes_written: bool,
    /// **The lane the wave being queued writes its row table, its records and its picks in** (ABI 44 group 41): zero
    /// for an ordinary step, a chained pass's own lane while it is queued.
    lane: usize,
    /// **The chained greedy passes on the card**, oldest first (at most [`CHAIN_LANES`]).
    chained: std::collections::VecDeque<ChainedPass>,
    /// **Whether a wave carries only the rows read past the last owning layer** (decision 7). Always on; a test turns
    /// it off to hold the rows read to the bits of a wave that carries every row.
    pub(crate) skip: bool,
    /// **`--diagnostics gemma4-layers`** (`tenta_execution_artifact::gemma4_layers`): the card a wave's rows are read
    /// into, held only where the instrument was on at the load, and the wave being read (none otherwise: no buffer,
    /// no dispatch, no bit of any answer moves).
    layer_rows: Option<(NativeContext, Option<LayerRows>)>,
    /// **The cards of the group this engine is a rank of** (one for a whole card): a rank's every step is the group's.
    ranks: usize,
    /// **This card's sequence slice and its group's slices** (ADR-0049 amendment of 2026-12-12), `None` on a card that
    /// holds every position of its cache.
    slicing: Option<(usize, usize)>,
    /// **The pool lanes read through the tiled table** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): a
    /// lane cut by key heads beside sliced ones writes and reads every position of a block, `p / 16` its tiled entry.
    tiled_lanes: Vec<bool>,
    /// The first rank of this card's key-head group (its slices' cards, in slice order).
    slice_first: usize,
    /// **The group's exchange state, lent for a step** (ADR-0049 amendment of 2026-12-06): the dense engine's
    /// [`TensorState`] of this card, which its program hands the engine before a rank's step and takes back after it;
    /// each wave asks it for its frame ([`TensorState::frame`]).
    pub(crate) group: Option<TensorState>,
    /// **The wave's frame**, from its first dispatch to its last segment ([`GroupFrame::finish`]); taken out where a
    /// layer's all-reduce needs the engine as its road ([`Self::all_reduce`]).
    frame: Option<GroupFrame>,
    /// **A pair's exchanged sum the next norm adds** (the pair scaling series of 2026-12-12): the buffer the all-reduce
    /// would have written, this card's partial, the received one and their forms ([`Self::exchange_fold`]); the norm
    /// reading that buffer takes them instead ([`Self::norm_input`]).
    fold: Option<(u64, u64, u64, (bool, bool))>,
    /// **The FP8 prompt products' buffers** (ADR-0016 amendment of 2026-12-07), `None` where the model's precision
    /// names the exact prompt.
    fp8_prompt: Option<Fp8Prompt>,
    /// **The widening every `BF16` product of this engine writes** ([`GEMMA4_BF16_WIDEN`] where the layers are `BF16`),
    /// zero (`2^16`) otherwise.
    bf16_widen: u32,
    /// **The rows of the wave the scratch holds now** ([`gemma4_scratch_rows`], a wide wave's while its rows are mapped):
    /// a lone prompt's wide waves run only where it is [`GEMMA4_WIDE_WAVE_ROWS`].
    wave_rows: usize,
    /// **The rows of a lone prompt's wide wave where they are the pass scratch record of `P`** (a whole card's FP8
    /// prompt, ADR-0067 amendment of 2026-12-08), `None` where the scratch holds its widest wave whole.
    wide_rows: Option<usize>,
    /// **The set of a wave's rows the engine is not running on** ([`WaveSet`]): the floor set while the wide set is
    /// swapped in, `None` otherwise.
    idle_rows: Option<WaveSet>,
    /// The per-layer input's width a wave's rows hold ([`scratch_bytes`]' `width`).
    scratch_width: usize,
    /// **The largest magnitude a head-normed key can take** (`sqrt(head) · max |w|` over every owning layer's
    /// `attn_k_norm`): what the FP8 cache's fixed key scale is checked against at the cut ([`Self::key_bound`]).
    key_bound: f32,
    /// **Whether the step being queued is a prompt word** (set by the dense engine's prompt road around its step): only
    /// a prompt row reads the FP8 prompt products, so a token is a prompt token or a decode token, never both.
    pub(crate) prompt_word: bool,
    /// **The cut budget of the prompt step being run** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut
    /// by its layers): set by the program for a `prefill_rows` that carries one, `None` otherwise. A lone prompt wave
    /// then runs the layers that fit about that long and stops at a layer's end ([`PROMPT_PASS_CUT`]).
    pub(crate) prompt_cut: Option<std::time::Duration>,
    /// **The lone prompt wave a cut left**: its run and the layer it goes on from; given up by any other prompt wave.
    cut: Option<CutWave>,
    /// **The layers the next wave runs** (`from`, `to`), read once by [`Self::wave`]; `None` for every layer.
    segment: Option<(usize, usize)>,
    /// Whether the last wave stopped at its segment's end ([`Self::wave`]).
    segment_cut: bool,
    /// **What a layer of a prompt wave under a budget takes**, by the wave's rows: how many layers the next segment runs.
    layer_prices: tenta_schedule::layer_prices::LayerPrices,
    /// **The rows a cut wave keeps across the waves between its segments** (its residual rows, then its per-layer
    /// inputs), [`Self::cut_capacity`] rows of each, priced beside the scratch ([`cut_rows_bytes`]).
    cut_rows: MemoryBuffer,
    /// The rows [`Self::cut_rows`] holds.
    cut_capacity: usize,
    /// The test fault: the wave after this many more fails once its dispatches are queued.
    #[cfg(test)]
    pub(crate) fail_after_waves: Option<usize>,
}

/// **The name of a prompt pass cut at a layer's end** (ABI 80): the ordinary `BUSY` it answers is recorded
/// `a step is in flight: a-prompt-pass-cut` (`tenta_device::plugin::repr::PROMPT_PASS_CUT`).
pub(crate) const PROMPT_PASS_CUT: &str = "a-prompt-pass-cut";

/// **The refusal a cut prompt wave answers** (ABI 80): nothing committed, the same step goes on with it.
pub(crate) fn prompt_pass_cut() -> io::Error {
    io::Error::other(crate::plugin::AmdPluginRefusal::StepInFlight(
        PROMPT_PASS_CUT,
    ))
}

/// **Whether `error` is a cut prompt wave's** ([`prompt_pass_cut`]).
pub(crate) fn is_prompt_pass_cut(error: &io::Error) -> bool {
    error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<crate::plugin::AmdPluginRefusal>())
        .is_some_and(|refusal| {
            matches!(refusal, crate::plugin::AmdPluginRefusal::StepInFlight(name) if *name == PROMPT_PASS_CUT)
        })
}

/// **A lone prompt wave cut at a layer's end** (ABI 80): the run it computes and the layer it goes on from.
struct CutWave {
    first: usize,
    tokens: Vec<u32>,
    reads_last: bool,
    next: usize,
}

/// **The bytes a cut wave keeps across the waves between its segments** (ABI 80): `rows` rows of the residual and of
/// the per-layer inputs (`width`, zero for a model that has none).
fn cut_rows_bytes(figures: &Figures, width: usize, rows: usize) -> usize {
    (rows * (figures.hidden + width) * 4).max(4)
}

/// **The rows of a prompt wave that read the FP8 prompt products**: a wave whose products run the 256-token tile
/// ([`batch_width`] past 128 rows). A narrower wave of a prompt (the tail of a short word) keeps the exact products,
/// so which rows read E4M3 is a function of the prompt's own chunk grid, the same in a cold run and after a prefix
/// attached on that grid.
pub(crate) const GEMMA4_FP8_PROMPT_TOKENS: usize = 256;
/// Rows one workgroup of the `Q4_0` eight-bit product answers (kernel-forge's `q4_0_w4a8::GROUP_ROWS`).
pub(crate) const Q4_0_W4A8_ROWS: usize = 128;
/// The most parts the product splits a row's steps into (kernel-forge's `q4_0_w4a8::MOST_PARTS`).
const Q4_0_W4A8_MOST_PARTS: usize = 3;
/// Bytes of the split region's counters (kernel-forge's `q4_0_w4a8::SPLIT_COUNTER_BYTES`).
const Q4_0_W4A8_SPLIT_COUNTER_BYTES: usize = 65_536;
/// Bytes of one wave's sums of one part (its 128 accumulators over 32 lanes).
const Q4_0_W4A8_PARTIAL_BYTES: usize = 128 * 32 * 4;

/// **Compute units of the card the product's split is ruled for**, by target (gfx1201: the R9700's 64).
const fn gemma4_compute_units(target: crate::emitter::gemma4_program::Gemma4Target) -> usize {
    match target {
        crate::emitter::gemma4_program::Gemma4Target::Gfx1201 => 64,
    }
}

/// **The parts the `Q4_0` eight-bit product splits a row's `steps` (256 values each) into** for a plane of `rows` rows
/// (2026-12-07): a plane whose row groups fill the card's compute units keeps one part; a narrower one takes the parts,
/// up to [`Q4_0_W4A8_MOST_PARTS`], whose rounds of workgroups over the units take the least time a part (Gemma 4 31B's
/// 5,376-row planes: 42 groups, three parts in two rounds where one part left 22 of 64 units idle). Each part has a
/// step at least, and every part's first step fits a byte. A function of the plane's shape and the card, never of the
/// batch.
pub(crate) const fn q4_0_w4a8_parts(rows: usize, steps: usize) -> usize {
    let units = gemma4_compute_units(crate::emitter::gemma4_program::GEMMA4_TARGET);
    let groups = rows / Q4_0_W4A8_ROWS;
    if groups == 0 || groups >= units || steps > 255 {
        return 1;
    }
    let (mut best, mut best_rounds) = (1, groups.div_ceil(units));
    let mut parts = 2;
    while parts <= Q4_0_W4A8_MOST_PARTS && parts <= steps {
        let rounds = (groups * parts).div_ceil(units);
        // rounds / parts below best_rounds / best
        if rounds * best < best_rounds * parts {
            (best, best_rounds) = (parts, rounds);
        }
        parts += 1;
    }
    best
}

/// **Bytes of the split region a plane of `rows` rows and `steps` steps takes over `tokens` tokens** (whole 256-token
/// tiles): the counters, then each row group's token tile's eight waves' sums of each part; none where the plane keeps
/// one part.
pub(crate) const fn q4_0_w4a8_split_bytes(rows: usize, steps: usize, tokens: usize) -> usize {
    let parts = q4_0_w4a8_parts(rows, steps);
    if parts == 1 {
        return 0;
    }
    Q4_0_W4A8_SPLIT_COUNTER_BYTES
        + rows / Q4_0_W4A8_ROWS
            * (tokens / GEMMA4_FP8_PROMPT_TOKENS)
            * 8
            * parts
            * Q4_0_W4A8_PARTIAL_BYTES
}

/// **The split's word** (kernel-forge's `q4_0_w4a8::SPLIT_ARGUMENT`): the parts in byte 3, the first steps of parts 1
/// and 2 in bytes 0 and 1, part `p` starting at `steps · p / parts`.
const fn q4_0_w4a8_split_word(parts: usize, steps: usize) -> u64 {
    let mut word = (parts as u64) << 24;
    let mut part = 1;
    while part < parts {
        word |= ((steps * part / parts) as u64) << (8 * (part - 1));
        part += 1;
    }
    word
}

/// **Workgroup processors of the card the narrow planes' MXFP4 product is ruled for** (two compute units each: gfx1201's
/// 32). A processor runs the workgroups it holds side by side, so a grid's time is its fullest processor's share.
const fn gemma4_workgroup_processors(
    target: crate::emitter::gemma4_program::Gemma4Target,
) -> usize {
    gemma4_compute_units(target) / 2
}

/// **Whether the MXFP4 eight-bit prompt product of a plane of `rows` rows runs its 112-row workgroups**
/// ([`Gemma4Kernel::Mxfp4W4a8Rows`], 2026-12-08): where the rows are whole 112-row groups and a lone prompt's wide wave
/// (two 256-token tiles) of them leaves the fullest workgroup processor fewer rows than 128-row groups do (Gemma 4 31B's
/// 5,376-row down and output planes: 96 workgroups three to a processor, where 84 left twelve of the 32 a group
/// short). Both answer a row the same bits, so the choice moves none; a function of the plane's rows and the card.
pub(crate) const fn mxfp4_w4a8_takes_rows(rows: usize) -> bool {
    let processors = gemma4_workgroup_processors(crate::emitter::gemma4_program::GEMMA4_TARGET);
    let narrow = crate::emitter::gemma4_program::GEMMA4_W4A8_ROWS;
    if rows == 0
        || !rows.is_multiple_of(narrow)
        || !rows.is_multiple_of(super::qwen::GEMM_MXFP4_W4A8_ROWS_PER_GROUP)
    {
        return false;
    }
    let wide = super::qwen::GEMM_MXFP4_W4A8_ROWS_PER_GROUP;
    // the rows the fullest processor holds of a two-tile wave
    (rows / narrow * 2).div_ceil(processors) * narrow
        < (rows / wide * 2).div_ceil(processors) * wide
}

/// **The narrow planes' MXFP4 product in place of the 128-row W4A8 product `wide`** (its mode 0 with no accumulation,
/// mirror or compressed exchange, over a plane [`mxfp4_w4a8_takes_rows`] takes): the same argument block over
/// `rows / 112` workgroups a token tile. `None` for every other dispatch.
pub(crate) fn mxfp4_w4a8_rows(wide: &Dispatch) -> Option<u32> {
    let word = |offset: usize| {
        wide.arguments
            .iter()
            .rev()
            .find(|(at, _)| *at == offset)
            .map_or(0, |(_, value)| *value)
    };
    // mode, accumulation, the compressed exchange and the mirror (kernel-forge's `mxfp4_w4a8`)
    if wide.program != Program::Mxfp4W4a8T256
        || [0x48, 0x50, 0x58, 0x70].into_iter().any(|at| word(at) != 0)
    {
        return None;
    }
    let tiles = usize::try_from(word(36) & 0xffff_ffff).ok()? + 1;
    let groups = wide.workgroups as usize;
    if !tiles.is_power_of_two() || !groups.is_multiple_of(tiles) {
        return None;
    }
    let rows = groups / tiles * super::qwen::GEMM_MXFP4_W4A8_ROWS_PER_GROUP;
    mxfp4_w4a8_takes_rows(rows)
        .then(|| {
            u32::try_from(rows / crate::emitter::gemma4_program::GEMMA4_W4A8_ROWS * tiles).ok()
        })
        .flatten()
}

/// **The `Q4_0` eight-bit product's dispatch** of the plane `dense` (at `weights`) into `output` over the E4M3 tile of
/// `tokens` tokens (whole 256-token tiles, a power of two of them) and its token scales (`codes`, `scales`), split by
/// [`q4_0_w4a8_parts`] over `split` (the region the load cut for the widest split plane), each token tile split as one
/// alone; `None` where the plane's rows or columns are not whole tiles, the tokens are not, or a split plane finds no
/// region.
pub(crate) fn q4_0_w4a8_dispatch(
    dense: super::resident::Plane,
    weights: u64,
    output: u64,
    (codes, scales): (u64, u64),
    split: Option<&MemoryBuffer>,
    tokens: usize,
) -> Option<Dispatch> {
    let tiles = tokens / GEMMA4_FP8_PROMPT_TOKENS;
    let (program, step_columns) = fp8_prompt_program(dense.kind)?;
    if !dense.rows.is_multiple_of(Q4_0_W4A8_ROWS)
        || !dense.columns.is_multiple_of(256)
        || tiles == 0
        || !tokens.is_multiple_of(GEMMA4_FP8_PROMPT_TOKENS)
        || !tiles.is_power_of_two()
    {
        return None;
    }
    let steps = dense.columns / step_columns;
    let parts = q4_0_w4a8_parts(dense.rows, steps);
    let region = if parts > 1 {
        let region = split?;
        if region.size() < q4_0_w4a8_split_bytes(dense.rows, steps, tokens) {
            return None;
        }
        region.va()
    } else {
        0
    };
    // a split's workgroup numbers its part in its two lowest bits, above them its row group and its token tile
    let workgroups = dense.rows / Q4_0_W4A8_ROWS * tiles * if parts > 1 { 4 } else { 1 };
    let mut dispatch = Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).ok()?,
        arguments: vec![
            (0, output),
            (8, weights),
            (16, codes),
            (24, steps as u64 | ((dense.rows as u64) << 32)),
            // the 256-token tiles: a shift and a mask
            (
                32,
                u64::from(tiles.trailing_zeros()) | (((tiles - 1) as u64) << 32),
            ),
            (40, u64::from(dense.group_shift)),
            (48, scales),
            (56, region),
            (64, q4_0_w4a8_split_word(parts, steps)),
        ],
    };
    if program == Program::Q40W4a8T256 {
        // (no rows mirrored unless a pair's split says so: the arena is reused)
        dispatch
            .arguments
            .push((super::qwen::GEMM_MXFP4_SPLIT_ARGUMENT, 0));
    }
    Some(dispatch)
}

/// **The eight-bit prompt product of a plane of `kind` and the columns of one of its steps**: `Q4_0`'s 256-value steps,
/// and an MLX release's 4-bit, 64-group affine planes (`f32` pairs) their 128-column steps (an MLX release's FP8 prompt
/// mode, 2026-12-11: the codes `0..15` exact E4M3 integers, a group's bias over its activation sum). `None` for every
/// other plane, whose prompt stays exact.
pub(crate) fn fp8_prompt_program(kind: Kind) -> Option<(Program, usize)> {
    match kind {
        Kind::Q40 => Some((Program::Q40W4a8T256, 256)),
        Kind::Affine(layout)
            if layout.bits() == 4
                && layout.group() == 64
                && layout.header() == tenta_execution_artifact::AffineScaleEncoding::F32 =>
        {
            Some((Program::MlxAffineQ4W4a8T256, 128))
        }
        _ => None,
    }
}

/// **The FP8 prompt products' buffers** (the owner's word of 2026-12-07, "Yes, like Qwen"; ADR-0016 amendment of
/// 2026-12-07): a prompt wave's activation tile rounded to E4M3 under one `f32` scale a token (`max |x| / 448`), in the
/// eight-bit products' fragment order, the token scales and the quantization's partial maxima; and every MXFP4 plane's
/// rows' reference exponents (one byte a row, written once at the load by the W4A8 product's mode 1), by the plane's
/// address on the card.
struct Fp8Prompt {
    codes: MemoryBuffer,
    scales: MemoryBuffer,
    maxima: MemoryBuffer,
    /// The references of every MXFP4 plane, `None` for a model with none.
    references: Option<MemoryBuffer>,
    /// `(the plane's weights on the card, its references' offset in `references`)`, one an MXFP4 plane.
    planes: Vec<(u64, u64)>,
    /// **The `Q4_0` product's split region** ([`q4_0_w4a8_split_bytes`] of its widest split plane over the widest
    /// wave), its counters zero (each dispatch's last arrival sets its counter back); `None` where no plane splits.
    split: Option<MemoryBuffer>,
    /// **The `Q4_0` planes the product splits** (their rows and 256-column steps), which a wide wave's split region is
    /// sized over ([`Gemma4Engine::map_wide`]).
    split_planes: Vec<(usize, usize)>,
    /// **The rows of the wave the buffers hold now** ([`gemma4_scratch_rows`], a wide wave's while its rows are mapped).
    tokens: usize,
}

/// **The FP8 prompt products' bytes on the card** beside a wave's scratch, for `figures`, `mxfp4_rows` rows of MXFP4
/// planes (their references) and the engine's widest wave of `tokens` rows ([`gemma4_wave_rows`]): the E4M3 tile of
/// a wave's widest input, its token scales and partial maxima, then the gated product's maxima and a row of zeros that
/// clears them ([`gated_maxima_at`]).
fn fp8_prompt_bytes(
    figures: &Figures,
    mxfp4_rows: usize,
    split: usize,
    tokens: usize,
) -> [usize; 5] {
    [
        tokens * figures.widest_input,
        tokens * 4,
        gated_maxima_at(tokens) + 2 * tokens * 4,
        mxfp4_rows,
        split,
    ]
}

/// **Where the gated product's maxima lie in the maxima buffer** of an engine whose widest wave holds `tokens` rows
/// (past the quantization's partial maxima): a word a token of the wave, which the GELU-tanh form of the W4A8 product's
/// gated mode folds by an atomic maximum; a row of as many zeros follows them, never written, which clears them before
/// each feed-forward.
const fn gated_maxima_at(tokens: usize) -> usize {
    tokens * super::schedule::W4A8_QUANTIZE_PARTS * 4
}

/// **The E4M3 quantization of the `tokens`-token half-precision tile at `tile`** (`columns` a token): each token's
/// maximum over `W4A8_QUANTIZE_PARTS` parts into `maxima`, then its codes into `codes` and its scale into `scales`.
pub(crate) fn fp8_quantize(
    tile: u64,
    (maxima, codes, scales): (u64, u64, u64),
    columns: usize,
    tokens: usize,
) -> [Dispatch; 2] {
    let steps = (columns / 256) as u64;
    let parts = super::schedule::W4A8_QUANTIZE_PARTS;
    let workgroups = (tokens / 16 * parts) as u32;
    [
        Dispatch {
            program: Program::MxActivationFp8Maximum,
            barrier: true,
            workgroups,
            arguments: vec![(0, tile), (8, maxima), (24, steps), (28, parts as u64)],
        },
        Dispatch {
            program: Program::MxActivationFp8,
            barrier: true,
            workgroups,
            arguments: vec![
                (0, tile),
                (8, codes),
                (16, scales),
                (24, steps),
                (28, parts as u64),
                (32, maxima),
            ],
        },
    ]
}

/// **Gemma's feed-forward on the FP8 prompt products in two dispatches** (the GB10's fused GeGLU of 2026-12-07, ported):
/// the W4A8 product's gated mode multiplies 64 features of the gate (`gate`, references `gate_references`) and of the
/// up projection (`up`, `up_references`) a workgroup over the E4M3 operand (`codes`, `scales`), forms `gelu(g) · u` as
/// the GELU gate forms it and writes it rounded to half precision into the wide tile at `tile`, each token's largest
/// magnitude into `gated_maxima` (zeroed before); `HalfFp8` turns them into the down product's operand at `codes` and
/// `scales`. Bit for bit the two products, the GELU gate's tile and the tile's quantization apart
/// (`the_fused_feed_forward_answers_the_products_gate_and_quantization_apart`). `None` where the planes are not whole
/// 128-row groups of equal shape whose output rows are their own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_feed_forward(
    (gate, gate_weights, gate_references): (super::resident::Plane, u64, u64),
    (up, up_weights, up_references): (super::resident::Plane, u64, u64),
    tile: u64,
    (codes, scales): (u64, u64),
    gated_maxima: u64,
    tokens: usize,
) -> Option<[Dispatch; 2]> {
    let features = gate.rows;
    if gate.kind != Kind::Mxfp4
        || up.kind != Kind::Mxfp4
        || up.rows != features
        || up.columns != gate.columns
        || up.group_shift != gate.group_shift
        || !features.is_multiple_of(super::qwen::GEMM_MXFP4_W4A8_ROWS_PER_GROUP)
    {
        return None;
    }
    let half = matrix_product(Product {
        plane: gate,
        weights: gate_weights,
        scales: 0,
        output: tile,
        activation: tile,
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
    .ok()?;
    // (mode 2 lays its wide tile out by the output's row stride: the plane's rows)
    let stride = half
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == 28)
        .map_or(0, |(_, word)| *word);
    if stride != features as u64 {
        return None;
    }
    let mut glu = super::product::w4a8_product(&half, codes, scales, gate_references)?;
    glu.arguments.extend([
        (0x48, 2),
        (0x80, up_weights),
        (0x88, up_references),
        (0x90, gated_maxima),
        (0x9c, 1),
    ]);
    glu.workgroups =
        u32::try_from(features / super::qwen::GEMM_MXFP4_W4A8_GLU_FEATURES * tokens / 256).ok()?;
    let fp8 = Dispatch {
        program: Program::HalfFp8,
        barrier: true,
        workgroups: u32::try_from(tokens * features / 2048).ok()?,
        arguments: vec![
            (0, tile),
            (8, gated_maxima),
            (16, codes),
            (24, scales),
            (32, features as u64),
        ],
    };
    Some([glu, fp8])
}

impl Fp8Prompt {
    /// **The buffers, and every MXFP4 plane's references written** over `runner` (the W4A8 product's mode 1, once a
    /// plane; a plane named twice is written once).
    fn new(
        context: &NativeContext,
        runner: &mut WhisperRunner<Gemma4Kernel>,
        card: u64,
        (figures, tokens): (&Figures, usize),
        planes: &[Plane],
    ) -> io::Result<Self> {
        let mut mxfp4: Vec<Plane> = Vec::new();
        for plane in planes.iter().filter(|plane| plane.kind == Kind::Mxfp4) {
            if !mxfp4.iter().any(|held| held.offset == plane.offset) {
                mxfp4.push(*plane);
            }
        }
        let rows: usize = mxfp4.iter().map(|plane| plane.rows).sum();
        let split_planes: Vec<(usize, usize)> = planes
            .iter()
            .filter_map(|plane| {
                let dense = plane.dense();
                fp8_prompt_program(dense.kind).map(|(_, step)| (dense.rows, dense.columns / step))
            })
            .collect();
        let split = Self::split_bytes(&split_planes, tokens);
        let [codes, scales, maxima, references, split] =
            fp8_prompt_bytes(figures, rows, split, tokens);
        let split = (split > 0)
            .then(|| -> io::Result<MemoryBuffer> {
                let mut buffer = device(context, split)?;
                buffer.zero()?;
                Ok(buffer)
            })
            .transpose()?;
        let references = (references > 0)
            .then(|| device(context, references))
            .transpose()?;
        let mut held = Vec::with_capacity(mxfp4.len());
        if let Some(buffer) = &references {
            let mut at = 0;
            for plane in &mxfp4 {
                let weights = card + plane.offset;
                let half = Self::half(*plane, weights, 0, 0, GEMMA4_FP8_PROMPT_TOKENS)?;
                let write =
                    super::product::w4a8_references(&half, buffer.va() + at).ok_or_else(|| {
                        refused(
                            "an MXFP4 plane of Gemma 4 whose rows the W4A8 product does not tile",
                        )
                    })?;
                let (kernel, block) = dense_entry(&write)?;
                runner.push(kernel, write.workgroups, &block)?;
                held.push((weights, at));
                at += plane.rows as u64;
            }
            runner.flush()?;
        }
        Ok(Self {
            codes: device(context, codes)?,
            scales: device(context, scales)?,
            maxima: {
                // (the gated maxima and the row of zeros after them start zero)
                let mut buffer = device(context, maxima)?;
                buffer.zero()?;
                buffer
            },
            references,
            planes: held,
            split,
            split_planes,
            tokens,
        })
    }

    /// The split region's bytes over `planes` for a wave of `tokens` rows: its widest plane's.
    fn split_bytes(planes: &[(usize, usize)], tokens: usize) -> usize {
        planes
            .iter()
            .map(|&(rows, steps)| q4_0_w4a8_split_bytes(rows, steps, tokens))
            .max()
            .unwrap_or(0)
    }

    /// The `tokens`-token MXFP4 product of `plane` (at `weights`) into `output` over `activation`, which the W4A8
    /// product takes the place of.
    fn half(
        plane: Plane,
        weights: u64,
        output: u64,
        activation: u64,
        tokens: usize,
    ) -> io::Result<Dispatch> {
        matrix_product(Product {
            plane: plane.dense(),
            weights,
            scales: 0,
            output,
            activation,
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
    }

    /// **The `Q4_0` product on the eight-bit matrix instruction** of `plane` (at `weights`) into `output` (`f32`, token
    /// major, a row stride of the plane's rows) over the `tokens`-token E4M3 tile, `None` for a plane whose rows are not
    /// whole 128-row groups (it keeps the half-precision product, the same at every width).
    fn q4_0(
        plane: Plane,
        weights: u64,
        output: u64,
        fp8: &Self,
        tokens: usize,
    ) -> Option<Dispatch> {
        q4_0_w4a8_dispatch(
            plane.dense(),
            weights,
            output,
            (fp8.codes.va(), fp8.scales.va()),
            fp8.split.as_ref(),
            tokens,
        )
    }

    /// The references of the plane at `weights`.
    fn references_of(&self, weights: u64) -> Option<u64> {
        let buffer = self.references.as_ref()?;
        self.planes
            .iter()
            .find(|(held, _)| *held == weights)
            .map(|(_, at)| buffer.va() + at)
    }
}

/// **The refusal of a staged pass in a Gemma 4 group** (ADR-0049 amendment of 2026-12-06): a tier's reads publish their
/// own gates, which a group wave's marks would run past.
pub(crate) const GROUP_STAGED_REFUSED: &str = "a Gemma 4 group step with staged reads";

/// **The refusal of a rank's cut of a release's resident plane that is not whole groups** (AMD's Quark MXFP4 release,
/// ADR-0012 amendment of 2026-12-07): a resident plane's rows lie interleaved in groups of 32, so a rank holds whole
/// groups of its rows (a head's 256 or 512 rows, a feed-forward share's units of 256) and, of its columns, each group's
/// run of their steps (`ShardTensor::step_runs` of an interleaved tensor).
pub(crate) const RESIDENT_RANK_REFUSED: &str =
    "a Gemma 4 rank's cut of an MXFP4 or BF16 resident plane that is not whole groups of 32 rows";

/// The refusal of a rank's share of an affine plane whose rows are not whole 128-row groups (the affine products' tile).
pub(crate) const AFFINE_RANK_REFUSED: &str =
    "a Gemma 4 rank's share of an affine plane that is not whole groups of 128 rows";

/// The refusal of a rank's step outside its group: a rank's partial sums are its group's.
pub(crate) const RANK_ALONE_REFUSED: &str = "a Gemma 4 rank's step outside its group";

/// **One wave's rows read layer by layer** (`--diagnostics gemma4-layers`): host memory of `[layer][stage][run][hidden]`
/// rows, each a copy of a row the wave answers after one of a layer's stages, and the row of the state each run's row
/// stands at now (its place in the wave, then in the kept rows past the skip).
struct LayerRows {
    buffer: MemoryBuffer,
    rows: Vec<usize>,
}

/// Reads an image's sources by name, each held to its span, encoding and dimensions (the oracle's checks).
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    constants_len: usize,
    /// Where each `BF16` vector's `F32` widening lies in the constants the card holds ([`widened_constants`]).
    widened: &'a [(String, u64)],
}

impl Sources<'_> {
    fn source(&self, name: &str) -> io::Result<&ResidentMetadataSource> {
        self.metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| invalid(format!("the Gemma 4 image has no `{name}`")))
    }

    /// The matrix `name`: `rows` outputs of `columns` inputs in `encoding`, row-major in the weights span.
    ///
    /// AMD's Quark MXFP4 release (ADR-0012 amendment of 2026-12-07) stores a layer matrix the GGUF stores `Q4_0` as MXFP4
    /// and the word table the GGUF stores `Q6_K` as `BF16`, both in the dense engine's resident layout: such a source is
    /// read in its own encoding.
    fn matrix(&self, name: &str, encoding: u32, rows: usize, columns: usize) -> io::Result<Plane> {
        let source = self.source(name)?;
        let stored = source.destination_encoding;
        // **an MLX release's matrix or word table** (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11): the affine resident layout the
        // producer wrote (code 185: 128-column steps of its setting, rows interleaved in 32s, every code, scale and
        // bias as released), read by the dense engine's affine products and gather whatever `encoding` the block names
        if stored == MLX_AFFINE_RESIDENT {
            let plane = tenta_schedule::dense::plane_of(source, kernel_block_bytes)
                .map_err(|error| invalid(format!("`{name}`: {error}")))?;
            if source.destination_span != 0
                || plane.rows != rows
                || plane.columns != columns
                || source.destination_row_padding != 0
                || !rows.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS)
                || source.destination_length != plane.bytes as u64
            {
                return Err(invalid(format!(
                    "`{name}` is not {rows} rows of {columns} columns in the affine resident layout"
                )));
            }
            if !matches!(plane.kind, Kind::Affine(layout) if matches!(layout.bits(), 4 | 8)) {
                return Err(invalid(format!(
                    "`{name}` is an affine plane of a width this engine does not read (4 and 8 bits)"
                )));
            }
            // (the products run whole 128-row groups; the gather computes a row's byte offset in 32 bits, so the word
            // table is held to 4 GiB here, at the load, as `plan::mixed_plan` holds the mixed engine's)
            if !rows.is_multiple_of(super::affine::GEMM_AFFINE_ROWS_PER_GROUP) {
                return Err(invalid(format!(
                    "`{name}` is an affine plane of {rows} rows, not whole groups of 128"
                )));
            }
            // (the bound holds every token table an affine release stores, the word table and any per-layer one)
            if name.ends_with("token_embd.weight")
                && source.destination_length > super::affine::AFFINE_GATHER_MAX_TABLE_BYTES
            {
                return Err(invalid(format!(
                    "`{name}` is an affine word table of {} bytes, past the gather's {} bytes",
                    source.destination_length,
                    super::affine::AFFINE_GATHER_MAX_TABLE_BYTES
                )));
            }
            return Ok(Plane {
                offset: source.destination_offset,
                rows,
                columns,
                kind: plane.kind,
                head: false,
                resident: true,
            });
        }
        let (encoding, resident) = match (encoding, stored) {
            (Q4_0_SOURCE, MXFP4_RESIDENT) => (MXFP4_RESIDENT, true),
            (GEMMA4_Q6_K, BF16_RESIDENT) if name == "token_embd.weight" => (BF16_RESIDENT, true),
            // a release's `BF16` layer matrix as released (Google's 12B): the resident `BF16` layout the producer wrote
            (Q4_0_SOURCE | GEMMA4_F16 | GEMMA4_Q6_K, BF16_RESIDENT) => (BF16_RESIDENT, true),
            _ => (encoding, false),
        };
        let kind = match encoding {
            Q4_0_SOURCE => Kind::Q40,
            GEMMA4_Q6_K => Kind::Q6,
            GEMMA4_F16 => Kind::F16,
            MXFP4_RESIDENT => Kind::Mxfp4,
            BF16_RESIDENT => Kind::Bf16,
            // (Muse Glimmer's matrices, kept as stored: `Q4_K` of 144-byte steps)
            MUSE_GLIMMER_Q4_K => Kind::Q4,
            _ => {
                return Err(invalid(
                    "a Gemma 4 matrix encoding this engine does not read",
                ));
            }
        };
        if resident && !rows.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS) {
            return Err(invalid(format!(
                "`{name}` is a resident plane of {rows} rows, not whole groups of 32"
            )));
        }
        // **a release's `BF16` matrix a product reads is narrowed to its half copy at the load** (the prompt lever of
        // 2026-12-16): the same bytes, so nothing more is held, and the `F16` products answer the `BF16` products' bits
        // over it; the tables the gather reads (the word table, the per-layer token table) keep their `BF16` values
        let kind =
            if kind == Kind::Bf16 && name != "token_embd.weight" && name != GEMMA4_TABLE_SOURCE {
                Kind::F16
            } else {
                kind
            };
        let length = (rows * (columns / 256) * kernel_block_bytes(kind)) as u64;
        if source.destination_span != 0
            || source.destination_encoding != encoding
            || source.destination_rows as usize != rows
            || source.destination_columns as usize != columns
            || source.destination_row_padding != 0
            || !columns.is_multiple_of(256)
            || source.destination_length != length
        {
            return Err(invalid(format!(
                "`{name}` is not {rows} rows of {columns} columns in encoding {encoding}, row-major in whole steps"
            )));
        }
        Ok(Plane {
            offset: source.destination_offset,
            rows,
            columns,
            kind,
            head: false,
            resident,
        })
    }

    /// The offset in the constants span of the `F32` vector `name` of `count` values: a vector the image keeps `BF16`
    /// (a release's norms, as released) at its widening ([`widened_constants`]).
    fn vector(&self, name: &str, count: usize) -> io::Result<u64> {
        let source = self.source(name)?;
        if source.destination_span == 1
            && source.destination_encoding == GEMMA4_BF16
            && source.destination_length == (count * 2) as u64
        {
            return self
                .widened
                .iter()
                .find(|(widened, _)| widened == name)
                .map(|(_, at)| *at)
                .ok_or_else(|| invalid(format!("`{name}` has no F32 widening")));
        }
        if source.destination_span != 1
            || source.destination_encoding != GEMMA4_F32
            || source.destination_length != (count * 4) as u64
            || source.destination_offset + source.destination_length > self.constants_len as u64
        {
            return Err(invalid(format!(
                "`{name}` is not {count} F32 values in the constants span"
            )));
        }
        Ok(source.destination_offset)
    }
}

/// **The constants span's `BF16` vectors** (AMD's Quark release keeps its norms and layer scalars as released, ADR-0012
/// amendment of 2026-12-07), each with its first byte and value count, in the span's order.
fn bf16_vectors(metadata: &ResidentMetadata) -> Vec<(&str, u64, usize)> {
    metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == 1 && source.destination_encoding == GEMMA4_BF16)
        .map(|source| {
            (
                source.name.as_str(),
                source.destination_offset,
                (source.destination_length / 2) as usize,
            )
        })
        .collect()
}

/// Bytes the [`widened_constants`] of `metadata` whose constants span holds `constants` bytes come to.
fn widened_constants_len(metadata: &ResidentMetadata, constants: u64) -> u64 {
    bf16_vectors(metadata)
        .iter()
        .fold(constants.next_multiple_of(16), |at, (_, _, count)| {
            (at + *count as u64 * 4).next_multiple_of(16)
        })
}

/// The constants the card holds, and each widened vector's name and offset in them.
type WidenedConstants = (Vec<u8>, Vec<(String, u64)>);

/// **The constants the card holds**: the image's span, then each `BF16` vector of it widened to `F32` (exactly: a
/// `BF16` is an `F32`'s high half) at sixteen-byte alignment, which the programs read as they read every other vector;
/// with each widened vector's name and offset. A GGUF image has none, and its constants are its span.
///
/// # Errors
///
/// A `BF16` vector past the span.
fn widened_constants(
    metadata: &ResidentMetadata,
    constants: &[u8],
) -> io::Result<WidenedConstants> {
    let vectors = bf16_vectors(metadata);
    let mut held = constants.to_vec();
    let mut widened = Vec::with_capacity(vectors.len());
    for (name, at, count) in vectors {
        let bytes = usize::try_from(at)
            .ok()
            .and_then(|at| constants.get(at..at + count * 2))
            .ok_or_else(|| invalid(format!("the BF16 vector `{name}` lies past the constants")))?;
        held.resize(held.len().next_multiple_of(16), 0);
        widened.push((name.to_owned(), held.len() as u64));
        for half in bytes.as_chunks::<2>().0 {
            held.extend_from_slice(&[0, 0, half[0], half[1]]);
        }
    }
    held.resize(held.len().next_multiple_of(16), 0);
    Ok((held, widened))
}

/// A buffer of `bytes` on the card.
fn device(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    MemoryBuffer::allocate(
        context,
        (bytes as u64).max(4).next_multiple_of(4096),
        MemoryKind::DeviceData,
    )
}

/// The little-endian bytes of `values`.
fn words<T: Copy>(values: &[T], bytes: fn(T) -> [u8; 4]) -> Vec<u8> {
    values.iter().flat_map(|value| bytes(*value)).collect()
}

/// **The refusal of Gemma 4's FP8 cache for a shape no FP8 attention program is written for** (ADR-0050 amendment of
/// 2026-12-07): the 31B's sliding and full layers alone.
pub(crate) const GEMMA4_FP8_CACHE_SHAPE_REFUSED: &str = "a Gemma 4 FP8 cache over a layer no FP8 attention program is \
     written for: the 31B's thirty-two heads over sixteen sliding key heads and four full ones, a pool row of 4,096";

/// **Whether a Gemma 4 shape's pool may be the FP8 cache** (ADR-0050 amendment of 2026-12-07): every owning layer's
/// tiled attention, over its pool row as `KvRows` lays it, has a program of the FP8 cache
/// ([`Gemma4Kernel::over_codes`]: the 31B's). Asked by the plan before a pool is cut, so a model's own FP8 default of
/// another shape falls back to half precision.
pub(crate) fn gemma4_fp8_cache_runs(shape: &ModelShape) -> bool {
    let Some(rows) = KvRows::of(shape) else {
        return false;
    };
    let Ok(row_halves) = u32::try_from(rows.row_elements()) else {
        return false;
    };
    shape.kv_layout.is_some()
        && (0..shape.layers).all(|layer| {
            let Some(kv) = shape.layer_kv(layer) else {
                return true;
            };
            if !kv.owns(layer) {
                return true;
            }
            let (Ok(heads), Ok(key_heads), Ok(window)) = (
                u32::try_from(shape.query_heads),
                u32::try_from(kv.widths.kv_elements / kv.widths.head_dim.max(1)),
                kv.widths.window.map(u32::try_from).transpose(),
            ) else {
                return false;
            };
            tiled_attention(TiledShape {
                heads,
                key_heads,
                window,
                row_halves,
            })
            .and_then(Gemma4Kernel::over_codes)
            .is_some()
        })
}

/// **The spread region a model's programs walk through**: its heads' region, sized for E2B's and E4B's decode programs
/// only where a full layer of the model runs them.
fn spread_of_programs(query_heads: u32, programs: &[Gemma4Kernel]) -> u64 {
    let decode = programs
        .iter()
        .copied()
        .map(decode_region_bytes)
        .max()
        .unwrap_or(0);
    gemma4_spread_region_bytes(query_heads, decode)
}

/// **A layer's program and how it is cut**, as its load chooses them ([`layer_program`]): its query heads and whether
/// it runs a slice program (a sliced layer of a group cut in sequence slices).
#[derive(Clone, Copy)]
struct LayerProgram {
    program: Gemma4Kernel,
    query_heads: usize,
    sliced: bool,
}

/// **The spread region's two parts** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): the sliced layers'
/// programs' region first, then, where a group cuts one kind by key heads beside a sliced one, the key-head layers'
/// region at the bytes the first part takes rounded to a page. Two programs of different layouts never share counters:
/// a key-head program's sums written over a 16-tile slot (a wave past 128 rows) lay where the slice program's arrival
/// counters lie, and the slice program never finished (the 12B pair's card oracle, its 530-token case). Every other
/// load (one card, a group of one cut) has one part, its programs' region at the block's query heads, as before.
/// Answers the bytes and where the key-head part begins (zero: there is none, every layer reads the region's start).
fn spread_parts(query_heads: u32, layers: &[LayerProgram]) -> (u64, u64) {
    let programs = |sliced: bool| -> Vec<Gemma4Kernel> {
        layers
            .iter()
            .filter(|layer| layer.sliced == sliced)
            .map(|layer| layer.program)
            .collect()
    };
    let (sliced, keys) = (programs(true), programs(false));
    if sliced.is_empty() || keys.is_empty() {
        let all: Vec<Gemma4Kernel> = layers.iter().map(|layer| layer.program).collect();
        return (spread_of_programs(query_heads, &all), 0);
    }
    let key_heads = layers
        .iter()
        .filter(|layer| !layer.sliced)
        .map(|layer| layer.query_heads)
        .max()
        .unwrap_or(0);
    let first = spread_of_programs(query_heads, &sliced).next_multiple_of(4096);
    let second = spread_of_programs(u32::try_from(key_heads).unwrap_or(u32::MAX), &keys);
    (first + second, first)
}

/// **The pool rows a rank's layers read** (ADR-0049 amendment of 2026-12-12): its pool shape's rows and lanes
/// ([`gemma4_pool_shape`]) and the lanes read through the tiled table, `tiles` a table block.
struct LaneRows<'a> {
    rows: &'a KvRows,
    lanes: &'a tenta_pool_runtime::KvLanes,
    tiled: &'a [bool],
    tiles: usize,
}

/// **Layer `index`'s program** over `block` (a rank's, its layers' key heads its own), `query` heads a layer: the row it
/// reads is the pool's, a tiled lane's tile of it (`row / s`). One choice for the load and for the spread region's price
/// ([`gemma4_rank_spread_bytes`]).
fn layer_program(
    block: &Gemma4Metadata,
    index: usize,
    query: usize,
    lane_rows: &LaneRows<'_>,
) -> Option<Gemma4Kernel> {
    let layer = block.layers.get(index)?;
    let lane = lane_rows
        .rows
        .place(index)
        .and_then(|place| lane_rows.lanes.of_row(place.row))
        .map(|(lane, _)| lane);
    let row = if lane.is_some_and(|lane| lane_rows.tiled.get(lane).copied().unwrap_or(false)) {
        lane_rows.rows.row_elements() / lane_rows.tiles.max(1)
    } else {
        lane_rows.rows.row_elements()
    };
    layer_attention_of(block, layer, query, row)
}

/// **The spread walks' region rank `rank` of a group of `ranks` takes** (one card: `0` of `1`): over every layer's own
/// program as its load chooses it ([`layer_program`]), the decode region of the widest, at the block's query heads, in
/// its two parts where the group cuts its kinds differently ([`spread_parts`]).
///
/// # Errors
///
/// What [`gemma4_rank_places`] or the rank's block refuses.
pub(crate) fn gemma4_rank_spread_bytes(
    whole: &Gemma4Metadata,
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<u64> {
    let places = gemma4_rank_places(shape, rank, ranks)?;
    let rows = KvRows::of(&gemma4_pool_shape(shape, rank, ranks)?)
        .ok_or_else(|| invalid("the Gemma 4 shape states no key/value rows"))?;
    let lanes = gemma4_lanes(&rows);
    let tiled = gemma4_tiled_lanes(&places, &rows, &lanes)?;
    let tiles = gemma4_table_block(shape, ranks) / super::chunk::KV_BLOCK_POSITIONS;
    let lane_rows = LaneRows {
        rows: &rows,
        lanes: &lanes,
        tiled: &tiled,
        tiles,
    };
    let heads = gemma4_rank_heads(shape, rank, ranks)?;
    let block = rank_block(whole, &heads)?;
    // (the load's own choice, refused by name where no program is written for a layer: the placement never answers a cut
    // the load would refuse, `Gemma4Engine::new`)
    let programs = (0..block.layers.len())
        .map(|index| {
            let query = places
                .get(index)
                .map_or(block.query_heads as usize, |place| place.query.len());
            Ok(LayerProgram {
                program: layer_program(&block, index, query, &lane_rows)
                    .ok_or_else(|| refused(TILED_SHAPE_REFUSED))?,
                query_heads: query,
                sliced: places.get(index).is_some_and(AttentionPlace::sliced),
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    if unrun_grid(shape, ranks) {
        return Err(refused(GRID_UNRUN_REFUSED));
    }
    Ok(spread_parts(whole.query_heads, &programs).0)
}

/// **Whether a group of `ranks` cuts `shape` into several key-head groups of sliced ranks (a grid) that has not run**
/// (the coordinator's ruling of 2026-12-19 on `e8d89edff`): every grid the tiled programs answer, which since the grid's
/// pool rule are E4B's groups of four and eight, is refused by name until it has run in emulation; the run lifts it.
pub(crate) fn unrun_grid(shape: &ModelShape, ranks: usize) -> bool {
    let slices = tenta_tensor_parallel::residency::layered_slices(&gemma4_facts(shape), ranks);
    slices > 1 && slices < ranks
}

/// The refusal of a grid that has not run ([`unrun_grid`]).
pub(crate) const GRID_UNRUN_REFUSED: &str = "a Gemma 4 group of several key-head groups (a grid: E4B's groups of four and eight) has not run in emulation";

/// The refusal of a Gemma 4 layer the tiled attention's programs do not hold (kernel-forge's `GEMMA4_ATTENTION_PROGRAMS`:
/// E2B's, E4B's and the 12B's shapes).
pub(crate) const TILED_SHAPE_REFUSED: &str = "a Gemma 4 layer whose query heads, key heads, window and pool row no tiled attention program is written for";

/// **The tiled attention program of layer `layer` of `block`** over a pool row of `row_elements` halves: its query
/// heads, its own key heads, its kind's window and the row; `None` where no program is written for that shape. One
/// definition for the load and for the placement's block word, which refuses such a shape before any pool is cut.
pub(crate) fn layer_attention(
    block: &Gemma4Metadata,
    layer: &Gemma4Layer,
    row_elements: usize,
) -> Option<Gemma4Kernel> {
    layer_attention_of(block, layer, block.query_heads as usize, row_elements)
}

/// [`layer_attention`] for a layer that reads `query_heads` of the block's (a rank's kind cut by key heads beside a
/// sliced one, ADR-0049 amendment of 2026-12-12).
pub(crate) fn layer_attention_of(
    block: &Gemma4Metadata,
    layer: &Gemma4Layer,
    query_heads: usize,
    row_elements: usize,
) -> Option<Gemma4Kernel> {
    tiled_attention(TiledShape {
        heads: u32::try_from(query_heads).ok()?,
        key_heads: layer.kv_heads,
        window: (layer.attention != GEMMA4_FULL_ATTENTION).then_some(block.sliding_window),
        row_halves: u32::try_from(row_elements).ok()?,
    })
}

/// **A rank of a Gemma 4 tensor group** (ADR-0049 amendment of 2026-12-06, a layer's own cut): its place in the group
/// and the part of the model's weights arena its card holds, `tenta_tensor_parallel::residency`'s ranges packed in
/// arena order (`StageWindow`): every replicated plane whole, and of each layer its query heads' rows of `attn_q`, its
/// key heads' rows of `attn_k` and `attn_v` (a replicated key head on each card that reads it), its query heads'
/// columns of `attn_output`, its share of the feed-forward's rows of `ffn_gate` and `ffn_up` and of its columns of
/// `ffn_down`. Every plane is found by the model's offset and read where the window packs it
/// ([`crate::kernels::tiers::StageWindow::local`]).
#[derive(Clone, Debug)]
pub(crate) struct Gemma4Share {
    pub(crate) rank: usize,
    pub(crate) ranks: usize,
    pub(crate) window: crate::kernels::tiers::StageWindow,
    /// **Whether the group's partials travel as BF16** (TF-P02-104, the group default; `--exchange-precision f32` the
    /// exact rows): the model's plan for a group of `ranks` (`ModelPrecision::exchange_bf16_runs_on`).
    pub(crate) bf16: bool,
}

/// **The bytes one exchange slot of a Gemma 4 rank of a group of `ranks` holds**: its widest wave's rows of the hidden
/// width in `f32` (the partial, each receive slot and each intermediate sum of the rank tree are one), the wide wave's
/// on a pair whatever its prompt's precision ([`gemma4_wave_rows`] under the FP8 prompt), so a slot is one size a group.
#[must_use]
pub(crate) const fn gemma4_exchange_slot_bytes(hidden: usize, ranks: usize) -> u64 {
    (gemma4_wave_rows(true, ranks) * hidden * 4) as u64
}

/// **What a Gemma 4 rank's group state holds on its card** (`NativePrefillEngine::tensor_prepare_gemma4`): its partial,
/// two receive slots a peer, and past a pair the rank tree's `ranks - 2` intermediate sums, each a slot
/// ([`gemma4_exchange_slot_bytes`]) in whole allocation granules, what each takes of the card (the 31B's 11.0 MB slot
/// 12.6 MB: priced in pages, a pair's `vram_parts` gap held 4.7 MB of them, 2026-12-11). The signal bank lies in host
/// memory. A local rank also owns one DeviceSignals block shared by target and drafter frames. ABI 23 has no
/// locality bit, so the local price bounds a remote group too, where the link replaces the flag block.
#[must_use]
pub(crate) fn gemma4_group_state_bytes(hidden: usize, ranks: usize) -> u64 {
    let granule = super::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    let one = super::qwen::allocation_bytes(gemma4_exchange_slot_bytes(hidden, ranks))
        .div_ceil(granule)
        * granule;
    let slots = if ranks < 2 {
        0
    } else {
        1 + 2 * (ranks as u64 - 1) + (ranks as u64).saturating_sub(2)
    };
    let flags = (ranks >= 2).then_some(tenta_tensor_parallel::flags::BLOCK_BYTES as u64);
    one * slots + group_flag_charge(flags)
}

/// Read the owning buffer once, irrespective of how many frames hold its mapping.
pub(crate) fn group_flag_charge(bytes: Option<u64>) -> u64 {
    bytes.map_or(0, |bytes| super::chunk::CHARGE.charged(bytes))
}

/// **The residency rule's figures of a Gemma 4 shape**: the dense engine's (ADR-0049 amendment of 2026-12-06, the
/// engine of a shape of layer kinds), with the shape's layer kinds, so every layer is cut by its own kind.
#[must_use]
pub(crate) const fn gemma4_facts(shape: &ModelShape) -> ShapeFacts {
    ShapeFacts {
        engine: ShardEngine::Dense,
        layers: shape.layers,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        recurrence: None,
        layer_kinds: shape.kv_layout,
    }
}

/// The refusal of a Gemma 4 rank whose query heads split a key head's group and read more than one key head (the 31B's
/// full layers over three cards): the tiled attention's programs take whole groups or one key head until they are
/// written for any head count.
pub(crate) const RANK_UNALIGNED_REFUSED: &str =
    "a Gemma 4 rank whose query heads are not whole groups of the key heads they read";

/// **Rank `rank`'s heads of every layer of `shape` in a group of `ranks`**: each layer's own cut
/// (`residency::layer_attention_split` with no input keeping the attention whole, as `ShardModel::split_runs` cuts the
/// rank's runs), its query heads and the key heads they read (a shared layer its producer's kind's). One card is every
/// layer's every head.
///
/// # Errors
///
/// A shape of no layer kinds, a layer the rule keeps whole in a group or cuts in
/// sequence slices, a share that is not whole key-head groups and reads several key heads ([`RANK_UNALIGNED_REFUSED`]),
/// or a rank whose query heads differ between layers (its block states one count).
pub(crate) fn gemma4_rank_heads(
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<Vec<AttentionShare>> {
    rank_heads_of(&gemma4_facts(shape), rank, ranks)
}

/// [`gemma4_rank_heads`] over the residency's facts of a Gemma 4 shape (the facts the host's placement reads off the
/// wire, `ShapeFacts::of_abi`), so the placement refuses a share by the rule the engine cuts it by.
///
/// # Errors
///
/// What [`gemma4_rank_heads`] refuses.
pub(crate) fn rank_heads_of(
    facts: &ShapeFacts,
    rank: usize,
    ranks: usize,
) -> io::Result<Vec<AttentionShare>> {
    // the one rule both backends and the host's placement cut a rank by (`residency::layered_rank_heads`); a group cut
    // in sequence slices runs the slice programs, in a power of two of slices one merge folds (each layer's program is
    // asked at the load, `Gemma4Engine::new`)
    let slices = tenta_tensor_parallel::residency::layered_slices(facts, ranks);
    if slices > 1 && (!slices.is_power_of_two() || slices > GEMMA4_MOST_SLICES) {
        return Err(refused(
            tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED,
        ));
    }
    tenta_tensor_parallel::residency::layered_rank_heads(facts, rank, ranks).map_err(|error| {
        match error {
            tenta_tensor_parallel::residency::RankCutRefusal::PastGroup => invalid(error.reason()),
            _ => refused(error.reason()),
        }
    })
}

/// **Rank `rank`'s place in every layer of `shape` in a group of `ranks`** (`residency::layered_rank_places`, the rule
/// [`gemma4_rank_heads`] reads): its query and key heads, the query heads whose output columns it projects and its
/// sequence slice.
///
/// # Errors
///
/// What [`gemma4_rank_heads`] refuses.
pub(crate) fn gemma4_rank_places(
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<Vec<AttentionPlace>> {
    let facts = gemma4_facts(shape);
    rank_heads_of(&facts, rank, ranks)?;
    tenta_tensor_parallel::residency::layered_rank_places(&facts, rank, ranks)
        .map_err(|error| refused(error.reason()))
}

/// **The positions a block of a group's table holds** (ADR-0049 amendment of 2026-12-12, decision 6): sixteen, or
/// `16 · s` where the group cuts every layer in `s` sequence slices.
pub(crate) fn gemma4_table_block(shape: &ModelShape, ranks: usize) -> usize {
    tenta_tensor_parallel::residency::layered_block_positions(&gemma4_facts(shape), ranks)
}

/// **Rank `rank`'s place in a layer of the widest kind** of `shape` in a group of `ranks` (the kind whose key heads are
/// the shape's): the cut a placement answers for the rank, key heads or its grid (ADR-0049 amendment of 2026-12-12,
/// each kind by its own rule).
///
/// # Errors
///
/// What [`gemma4_rank_places`] refuses, or a shape with no layer of its own widest kind.
pub(crate) fn gemma4_widest_place(
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<AttentionPlace> {
    let facts = gemma4_facts(shape);
    let places = gemma4_rank_places(shape, rank, ranks)?;
    (0..facts.layers)
        .find(|layer| facts.of_layer(*layer).kv_heads == facts.kv_heads)
        .and_then(|layer| places.get(layer).cloned())
        .ok_or_else(|| invalid("a Gemma 4 shape with no layer of its widest kind"))
}

/// **The shape whose rows lay rank `rank`'s pool** in a group of `ranks` (ADR-0049 amendment of 2026-12-12, each kind
/// by its own rule, the shared `residency::layered_pool_shape`): where the group's table holds `16 · s` positions a
/// block, its key-head group's shape, every layer's key heads over the `N / s` groups (the model's own where that is one
/// group: a sliced group's pool is then the uniform cut's, its rows, lanes and slots), a lane cut by key heads reading
/// each of its layers at `1/s` of the place in `s` tiles of a row; the rank's own shape otherwise.
///
/// # Errors
///
/// What [`gemma4_rank_shape`] refuses.
pub(crate) fn gemma4_pool_shape(
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<ModelShape> {
    // (the shared rule the host counts a group's lanes by, `residency::layered_pool_shape`; a rank's own cut is asked
    // through this backend's refusals first)
    if gemma4_table_block(shape, ranks) <= super::chunk::KV_BLOCK_POSITIONS && ranks > 1 {
        gemma4_rank_heads(shape, rank, ranks)?;
    }
    tenta_tensor_parallel::residency::layered_pool_shape(shape, rank, ranks)
        .map_err(rank_cut_refused)
}

/// A rank cut's refusal as this backend answers it: a kind whose layers differ in their key heads is refused by name,
/// every other refusal is an invalid shape.
fn rank_cut_refused(refusal: tenta_tensor_parallel::residency::RankCutRefusal) -> io::Error {
    match refusal {
        tenta_tensor_parallel::residency::RankCutRefusal::KindKeyHeadsDiffer => {
            refused(refusal.reason())
        }
        _ => invalid(refusal.reason()),
    }
}

/// **Which pool lanes are read through the tiled table** (ADR-0049 amendment of 2026-12-12, each kind by its own rule):
/// the shared rule's ([`tenta_pool_runtime::tiled_lanes`]) over whether each of `places` is sliced.
///
/// # Errors
///
/// A lane whose layers are cut unlike one another.
pub(crate) fn gemma4_tiled_lanes(
    places: &[AttentionPlace],
    rows: &KvRows,
    lanes: &tenta_pool_runtime::KvLanes,
) -> io::Result<Vec<bool>> {
    let sliced: Vec<bool> = places.iter().map(AttentionPlace::sliced).collect();
    tenta_pool_runtime::tiled_lanes(&sliced, rows, lanes).map_err(invalid)
}

/// **The slices most a sliced group's programs run** (the merge's sources, the slice program's shift).
const GEMMA4_MOST_SLICES: usize = 8;

/// **A card's sequence slice and its group's slices** over its `places` (ADR-0049 amendment of 2026-12-12): `None`
/// where no layer is sliced.
///
/// # Errors
///
/// [`tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED`] for layers sliced unlike one another, sliced in no
/// power of two, or past [`GEMMA4_MOST_SLICES`].
fn gemma4_slicing(places: &[AttentionPlace]) -> io::Result<Option<(usize, usize)>> {
    // (each kind by its own rule, ADR-0049 amendment of 2026-12-12: a layer cut by key heads beside sliced ones holds
    // every position of the table's blocks; every sliced layer is one slice of one count)
    let Some(first) = places.iter().find(|place| place.sliced()) else {
        return Ok(None);
    };
    let (slice, slices) = (first.slice, first.slices);
    if !slices.is_power_of_two()
        || slices > GEMMA4_MOST_SLICES
        || places
            .iter()
            .filter(|place| place.sliced())
            .any(|place| (place.slice, place.slices) != (slice, slices))
    {
        return Err(refused(
            tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED,
        ));
    }
    Ok(Some((slice, slices)))
}

/// **The runs of 256 attended columns each card of layer `index`'s key-head group projects**, in slice order: its
/// output heads' columns over 256 (a head of 512 two runs).
///
/// # Errors
///
/// A group of other places than its first card's, or output columns that are not whole runs.
fn slice_runs_of(
    shape: &ModelShape,
    (index, ranks): (usize, usize),
    group: std::ops::Range<usize>,
    head: usize,
) -> io::Result<Vec<std::ops::Range<usize>>> {
    let facts = gemma4_facts(shape);
    let places: Vec<AttentionPlace> = group
        .map(|rank| {
            tenta_tensor_parallel::residency::layered_rank_places(&facts, rank, ranks)
                .map_err(|error| refused(error.reason()))
                .and_then(|places| {
                    places
                        .into_iter()
                        .nth(index)
                        .ok_or_else(|| invalid("a Gemma 4 layer past the rank's places"))
                })
        })
        .collect::<io::Result<_>>()?;
    if places.is_empty() || !head.is_multiple_of(256) {
        return Err(invalid(
            "a sliced Gemma 4 layer whose output columns are not whole runs",
        ));
    }
    Ok(places
        .iter()
        .map(|place| place.output.start * head / 256..place.output.end * head / 256)
        .collect())
}

/// **Rank `rank`'s shape in a group of `ranks`** ([`gemma4_rank_heads`]): its share's query heads and, each attention
/// kind, its share's key heads (a replicated key head counted on each holder), every other figure the model's. Its pool
/// rows are `KvRows::of` it: a rank's row is its widest owning layer's.
///
/// # Errors
///
/// What [`gemma4_rank_heads`] refuses, or a kind whose layers the rank holds different key heads of.
pub(crate) fn gemma4_rank_shape(
    shape: &ModelShape,
    rank: usize,
    ranks: usize,
) -> io::Result<ModelShape> {
    let heads = gemma4_rank_heads(shape, rank, ranks)?;
    tenta_tensor_parallel::residency::layered_rank_shape(shape, &heads).map_err(rank_cut_refused)
}

/// **The block a rank runs** ([`gemma4_rank_heads`]): the model's, its query heads and each layer's key heads its
/// share's, so the programs of a layer are chosen by the rank's own shape.
fn rank_block(whole: &Gemma4Metadata, heads: &[AttentionShare]) -> io::Result<Gemma4Metadata> {
    let word = |value: usize| {
        u32::try_from(value).map_err(|_| invalid("a Gemma 4 rank's head count past a word"))
    };
    let mut block = whole.clone();
    if heads.len() != block.layers.len() {
        return Err(invalid("a Gemma 4 rank's heads of another count of layers"));
    }
    // (its widest: a kind cut by key heads beside a sliced one reads fewer query heads a layer, `Layer::query_heads`)
    block.query_heads = word(
        heads
            .iter()
            .map(|share| share.query.len())
            .max()
            .unwrap_or(0),
    )?;
    for (layer, share) in block.layers.iter_mut().zip(heads) {
        layer.kv_heads = word(share.key.len())?;
    }
    Ok(block)
}

/// **The plane where its card holds it**: a whole card's at the model's offset, a rank's where its window packs it.
///
/// # Errors
///
/// A plane the rank's window does not hold whole.
fn held(plane: Plane, share: Option<&Gemma4Share>) -> io::Result<Plane> {
    let Some(share) = share else {
        return Ok(plane);
    };
    // (a resident plane's rows a rank holds are whole groups: `layer_planes` cuts them so, and a replicated one whole)
    if plane.resident && !plane.rows.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS) {
        return Err(refused(RESIDENT_RANK_REFUSED));
    }
    // (the affine products run whole 128-row groups: a rank's share of fewer is refused here, at the load, never at
    // its first dispatch, `affine_gemm_arguments`)
    if matches!(plane.kind, Kind::Affine(_))
        && !plane
            .rows
            .is_multiple_of(super::affine::GEMM_AFFINE_ROWS_PER_GROUP)
    {
        return Err(refused(AFFINE_RANK_REFUSED));
    }
    let bytes = plane.rows as u64 * plane.row_bytes();
    share
        .window
        .local(plane.offset, bytes)
        .map(|offset| Plane { offset, ..plane })
        .ok_or_else(|| invalid("a Gemma 4 rank's window does not hold a plane it reads"))
}

/// **Columns `columns` of every row of `plane`, where its card holds them**: the plane whole on a whole card; on a rank,
/// the run of each row's columns its window keeps, packed one after another (`ShardTensor::step_runs`'s runs), so they
/// are one row-major plane of those columns.
///
/// # Errors
///
/// Columns that are not whole steps, a whole card asked part of a plane, or runs the window does not pack as one plane.
fn held_columns(
    plane: Plane,
    columns: std::ops::Range<usize>,
    share: Option<&Gemma4Share>,
) -> io::Result<Plane> {
    if !columns.start.is_multiple_of(256)
        || !columns.end.is_multiple_of(256)
        || columns.end > plane.columns
    {
        return Err(invalid(
            "a Gemma 4 plane's columns that are not whole steps of it",
        ));
    }
    let Some(share) = share else {
        if columns != (0..plane.columns) {
            return Err(invalid(
                "a whole card's Gemma 4 plane asked part of its columns",
            ));
        }
        return Ok(plane);
    };
    // **a resident plane's unit is a group of 32 rows** whose steps lie step-major, so its columns are one run a group
    // (`ShardTensor::step_runs` of an interleaved tensor), and the runs packed are the interleaved plane of those
    // columns; a row-major plane's unit is a row
    let unit_rows = if plane.resident {
        if !plane.rows.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS) {
            return Err(refused(RESIDENT_RANK_REFUSED));
        }
        GEMMA4_INTERLEAVE_GROUP_ROWS
    } else {
        1
    };
    // (the bytes of a unit's 256 columns: one block of every encoding but an affine plane's, two of its 128-column steps)
    let step =
        (unit_rows * kernel_block_bytes(plane.kind) * (256 / plane.kind.block_columns())) as u64;
    let (skipped, kept) = (
        (columns.start / 256) as u64 * step,
        (columns.len() / 256) as u64 * step,
    );
    let unit_bytes = unit_rows as u64 * plane.row_bytes();
    let local = |unit: usize| {
        share
            .window
            .local(plane.offset + unit as u64 * unit_bytes + skipped, kept)
    };
    let first = local(0);
    let packed = first.is_some_and(|first| {
        (1..plane.rows / unit_rows).all(|unit| local(unit) == Some(first + unit as u64 * kept))
    });
    match (first, packed) {
        (Some(offset), true) => Ok(Plane {
            offset,
            columns: columns.len(),
            ..plane
        }),
        _ => Err(invalid(
            "a Gemma 4 rank's columns of a plane that its window does not pack as one plane",
        )),
    }
}

/// **Rank `rank`'s window of a Gemma 4 image's weights arena in a group of `ranks`**: the arena narrowed to
/// `ShardModel::rank_ranges` under each layer's own cut (`AttentionCut::Layered`), packed in arena order; the window a
/// rank's [`Gemma4Share`] reads its planes through. `model` is the one reading of the image the host's ledger prices a
/// rank by: the plugin's rank cut (`cut_gemma4_ranks`) reads it with `ShardModel::of_manifest` over the load's manifest
/// and [`gemma4_facts`], so the bytes a rank holds are the bytes the placement answers.
///
/// # Errors
///
/// What the residency rule or the window refuses.
pub(crate) fn gemma4_rank_window(
    model: &tenta_tensor_parallel::residency::ShardModel,
    rank: usize,
    ranks: usize,
) -> io::Result<crate::kernels::tiers::StageWindow> {
    let arena = model.arena_bytes;
    let ranges = model
        .rank_ranges(
            &[(0, arena)],
            rank,
            ranks,
            tenta_tensor_parallel::residency::AttentionCut::Layered,
        )
        .map_err(|error| refused(error.to_string()))?;
    crate::kernels::tiers::StageWindow::of(&[0, arena], 0..1, arena)?.narrowed(&ranges)
}

/// **The planes one layer's products read on this card** ([`layer_planes`]).
#[derive(Clone, Copy, Debug)]
struct LayerPlanes {
    /// The query's rows, then an owning layer's key's and value's: one plane of their rows, one product a pass.
    query: Plane,
    output: Plane,
    gate: Plane,
    up: Plane,
    down: Plane,
    /// The per-layer input's input gate and projection (replicated), `None` for a model with none.
    per_layer_input: Option<(Plane, Plane)>,
}

/// **Rank `rank`'s rows of a feed-forward of `width` rows in a group of `ranks`** (`ShardModel::feed_forward_rows`' rule
/// for the dense engine: units of `lcm(32, 256)` rows, a pair's two shares equal); a whole card's every row.
///
/// # Errors
///
/// A width the partition refuses, or a pair whose units do not divide between its cards.
fn feed_forward_share(
    width: usize,
    rank: usize,
    ranks: usize,
) -> io::Result<std::ops::Range<usize>> {
    if ranks < 2 {
        return Ok(0..width);
    }
    let shares = feed_forward_shares(width, tenta_execution_artifact::INTERLEAVE_ROWS, ranks)
        .map_err(|error| refused(error.to_string()))?;
    if !pair_runs_today(&shares) {
        return Err(refused(
            "a Gemma 4 feed-forward whose contraction blocks do not divide between the cards",
        ));
    }
    shares
        .get(rank)
        .cloned()
        .ok_or_else(|| invalid("a Gemma 4 rank past its group"))
}

/// **Layer `index`'s planes where this card reads them**: each found by name at the model's offset and held to the
/// block's dimensions, then cut to the rank's `heads` and feed-forward share (`share`; a whole card keeps every row and
/// column): the query's rows of its query heads with, on an owning layer, the key's and the value's rows of its key heads
/// back to back after them (held so on the rank's window, the rows it does not keep being holes between them); the
/// output's columns of its query heads; the gate's and the up's rows and the down's columns of its share; the per-layer
/// input's planes whole.
///
/// # Errors
///
/// A source the image lacks or of other dimensions, owning projections that do not lie back to back, or a plane the
/// rank's window does not hold packed.
fn layer_planes(
    sources: &Sources<'_>,
    whole: &Gemma4Metadata,
    index: usize,
    heads: &AttentionPlace,
    share: Option<&Gemma4Share>,
) -> io::Result<LayerPlanes> {
    // (Muse Glimmer's matrices are `Q4_K`, and its query, key, value and output gate one plane, [`muse_layer_query`])
    let muse = muse::reads_as_muse(whole);
    let encoding = if muse { MUSE_GLIMMER_Q4_K } else { Q4_0_SOURCE };
    let count = |value: u32| value as usize;
    let row = whole
        .layers
        .get(index)
        .ok_or_else(|| invalid("a Gemma 4 layer past the block"))?;
    let name = |suffix: &str| format!("blk.{index}.{suffix}");
    let (hidden, per_layer) = (count(whole.hidden), count(whole.per_layer_input));
    let head = count(row.head_width);
    let (queries, keys) = (count(whole.query_heads) * head, count(row.kv_heads) * head);
    let (rank, ranks) = share.map_or((0, 1), |share| (share.rank, share.ranks));
    let ffn_rows = feed_forward_share(count(row.feed_forward), rank, ranks)?;
    let (query_rows, key_rows) = (
        heads.query.start * head..heads.query.end * head,
        heads.key.start * head..heads.key.end * head,
    );
    let rows_of = |source: &str, rows: usize, kept: std::ops::Range<usize>| -> io::Result<Plane> {
        let plane = sources.matrix(&name(source), encoding, rows, hidden)?;
        // (a resident plane's rows of a rank start on a group: its groups are then the rows' run)
        if plane.resident && !kept.start.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS) {
            return Err(refused(RESIDENT_RANK_REFUSED));
        }
        held(plane.rows_of(kept), share)
    };
    let mut query = rows_of("attn_q.weight", queries, query_rows.clone())?;
    if count(row.producer) == index {
        let bytes = |plane: Plane| plane.dense().bytes as u64;
        let key = rows_of("attn_k.weight", keys, key_rows.clone())?;
        if key.offset != query.offset + bytes(query)
            || (key.kind, key.resident) != (query.kind, query.resident)
        {
            return Err(invalid(
                "a Gemma 4 owning layer's query and key do not lie back to back in one encoding",
            ));
        }
        query.rows += key.rows;
        if row.values != GEMMA4_VALUES_FROM_KEYS {
            let value = rows_of("attn_v.weight", keys, key_rows)?;
            if value.offset != key.offset + bytes(key)
                || (value.kind, value.resident) != (key.kind, key.resident)
            {
                return Err(invalid(
                    "a Gemma 4 owning layer's key and value do not lie back to back in one encoding",
                ));
            }
            query.rows += value.rows;
        }
        // **Muse Glimmer's output gate after its values** (the producer's constructor order): the gate's rows of the
        // query heads, so a row's product is its query, its keys, its values, then its gate
        if muse {
            let value_end = query.offset + bytes(query);
            let gate = rows_of("attn_gate.weight", queries, query_rows.clone())?;
            if gate.offset != value_end || gate.kind != query.kind {
                return Err(invalid(
                    "a Muse Glimmer layer's value and output gate do not lie back to back in one encoding",
                ));
            }
            query.rows += gate.rows;
        }
    }
    let per_layer_input = if per_layer == 0 {
        None
    } else {
        Some((
            held(
                sources.matrix(&name("inp_gate.weight"), Q4_0_SOURCE, per_layer, hidden)?,
                share,
            )?,
            held(
                sources.matrix(&name("proj.weight"), Q4_0_SOURCE, hidden, per_layer)?,
                share,
            )?,
        ))
    };
    let feed_forward = count(row.feed_forward);
    // (the up product runs beside the gate's over the tile the gate's quantization left: one encoding for both)
    let (gate, up) = (
        rows_of("ffn_gate.weight", feed_forward, ffn_rows.clone())?,
        rows_of("ffn_up.weight", feed_forward, ffn_rows.clone())?,
    );
    if (gate.kind, gate.resident) != (up.kind, up.resident) {
        return Err(invalid(
            "a Gemma 4 layer's gate and up are not in one encoding",
        ));
    }
    Ok(LayerPlanes {
        query,
        output: held_columns(
            sources.matrix(&name("attn_output.weight"), encoding, hidden, queries)?,
            heads.output.start * head..heads.output.end * head,
            share,
        )?,
        gate,
        up,
        down: held_columns(
            sources.matrix(&name("ffn_down.weight"), encoding, hidden, feed_forward)?,
            ffn_rows,
            share,
        )?,
        per_layer_input,
    })
}

/// **The model's replicated planes where this card reads them**: the tied `Q6_K` embedding, and the per-layer input's
/// token table and projection where the model has one.
///
/// # Errors
///
/// A source the image lacks or of other dimensions, or one the rank's window does not hold whole.
fn model_planes(
    sources: &Sources<'_>,
    whole: &Gemma4Metadata,
    share: Option<&Gemma4Share>,
) -> io::Result<(Plane, Option<(Plane, Plane)>)> {
    let count = |value: u32| value as usize;
    let (hidden, vocabulary) = (count(whole.hidden), count(whole.vocabulary));
    let width = whole.layers.len() * count(whole.per_layer_input);
    // (Muse Glimmer's word table is `Q4_K`, laid out in groups of 32 rows for `EmbedGatherQ4`; its head is its own
    // `output.weight`, [`muse_head_plane`])
    let embedding = if muse::reads_as_muse(whole) {
        held(
            sources.matrix("token_embd.weight", MUSE_GLIMMER_Q4_K, vocabulary, hidden)?,
            share,
        )?
    } else {
        Plane {
            head: true,
            ..held(
                sources.matrix("token_embd.weight", GEMMA4_Q6_K, vocabulary, hidden)?,
                share,
            )?
        }
    };
    let per_layer = if width == 0 {
        None
    } else {
        Some((
            {
                let table = sources.matrix(GEMMA4_TABLE_SOURCE, GEMMA4_Q6_K, vocabulary, width)?;
                if table.kind != Kind::Q6 {
                    return Err(refused(
                        "a Gemma 4 per-layer token table in another encoding than Q6_K (an MLX release's E2B or \
                         E4B) is not read on this backend yet",
                    ));
                }
                held(table, share)?
            },
            held(
                sources.matrix("per_layer_model_proj.weight", GEMMA4_F16, width, hidden)?,
                share,
            )?,
        ))
    };
    Ok((embedding, per_layer))
}

/// **What Muse Glimmer's road holds beside Gemma 4's**: its figures, its untied head and the buffers of a pass's
/// eight-bit activations (`q4k_int8`), sized for the engine's widest wave and widest product input.
#[derive(Debug)]
struct MuseRoad {
    layout: MuseLayout,
    figures: muse::MuseFigures,
    head: Plane,
    codes: MemoryBuffer,
    scales: MemoryBuffer,
    sums: MemoryBuffer,
}

/// Only a sealed compact layout may select compact readers. Taking the pending
/// planes before the first write makes an unsuccessful seal non-retryable.
#[derive(Debug)]
enum MuseLayout {
    Preparing,
    Pending(Vec<Plane>),
    Admitted { planes: Vec<Plane>, compact: bool },
    Original,
    Compact,
    Failed,
}

impl MuseLayout {
    fn admit(
        &mut self,
        roads: super::precision::TokenInt8,
        arena: u64,
        gate: usize,
        up: usize,
    ) -> io::Result<()> {
        let Self::Pending(planes) = std::mem::replace(self, Self::Failed) else {
            return Err(invalid("no pending Muse layout"));
        };
        let compact = roads.prompt && roads.decode;
        if compact {
            compact_preflight(&planes, arena, gate, up)?;
        }
        *self = Self::Admitted { planes, compact };
        Ok(())
    }

    fn finish(&mut self, convert: impl FnOnce(&[Plane], bool) -> io::Result<()>) -> io::Result<()> {
        let Self::Admitted { planes, compact } = std::mem::replace(self, Self::Failed) else {
            return Err(invalid(
                "Muse layout was not admitted or was already consumed",
            ));
        };
        convert(&planes, compact)?;
        *self = if compact {
            Self::Compact
        } else {
            Self::Original
        };
        Ok(())
    }
}

fn compact_extent(p: Plane, arena: u64) -> io::Result<std::ops::Range<u64>> {
    if p.rows == 0 || p.columns == 0 || !p.columns.is_multiple_of(256) {
        return Err(invalid("incomplete Muse weight plane"));
    }
    let end = p
        .rows
        .checked_mul(p.columns / 256)
        .and_then(|n| n.checked_mul(kernel_block_bytes(p.kind)))
        .and_then(|bytes| p.offset.checked_add(bytes as u64))
        .filter(|&end| end <= arena)
        .ok_or_else(|| invalid("Muse weight plane outside its rank arena"))?;
    Ok(p.offset..end)
}

/// The first two planes are the embedding and untied output. Every other
/// plane is a layer product, already translated to this rank's packed window.
fn compact_preflight(planes: &[Plane], arena: u64, gate: usize, up: usize) -> io::Result<()> {
    if planes.len() < 3 || !(planes.len() - 2).is_multiple_of(5) {
        return Err(invalid("incomplete Muse layer plane set"));
    }
    for (index, &p) in planes.iter().enumerate() {
        let span = compact_extent(p, arena)?;
        if p.interleaves() && p.row_bytes() > (gate / GEMMA4_INTERLEAVE_GROUP_ROWS) as u64 {
            return Err(refused("Muse interleave group exceeds gate scratch"));
        }
        for &earlier in &planes[..index] {
            let other = compact_extent(earlier, arena)?;
            if other.start < span.end && span.start < other.end {
                return Err(invalid("overlapping Muse weight planes"));
            }
        }
        if index < 2 {
            continue;
        }
        let blocks = p.rows * (p.columns / 256);
        if p.kind != Kind::Q4
            || p.head
            || !p.rows.is_multiple_of(super::q4k_int8::Q4K_INT8_ROWS)
            || p.columns > super::q4k_int8::Q4K_INT8_QUANTIZE_WIDEST
            || !p.offset.is_multiple_of(16)
            || span.end - span.start > u64::from(u32::MAX)
            || gate < 128
            || blocks > up / 8
        {
            return Err(refused(
                "Muse compact product exceeds its tile, offsets or charged scratch",
            ));
        }
    }
    Ok(())
}

/// Each push has the runner's barrier bit. One batch reads [144*i,144*(i+k))
/// into disjoint scratch before its copy writes [128*i,128*(i+k)). The write
/// ends before the next unread block. Factors wait until the last read.
pub(super) fn compact_batches(
    source: u64,
    blocks: usize,
    gate: (u64, usize),
    factors: u64,
    mut push: impl FnMut(Gemma4Kernel, u32, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let batch = gate.1 / 128;
    if batch == 0 || blocks == 0 || !blocks.is_multiple_of(2) {
        return Err(invalid("invalid compact batch"));
    }
    let copy = |dst: u64, src: u64, bytes: usize| {
        let quads = bytes / COPY_QUAD_BYTES;
        let mut args = [0; 24];
        args[..8].copy_from_slice(&dst.to_le_bytes());
        args[8..16].copy_from_slice(&src.to_le_bytes());
        args[16..].copy_from_slice(&(quads as u64).to_le_bytes());
        (quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32, args)
    };
    for first in (0..blocks).step_by(batch) {
        let count = batch.min(blocks - first);
        let mut args = [0; 32];
        for (word, value) in args.as_chunks_mut::<8>().0.iter_mut().zip([
            gate.0,
            source + (144 * first) as u64,
            factors + (8 * first) as u64,
            count as u64,
        ]) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        let kernel = Gemma4Kernel::Q4kInt8Repack;
        push(
            kernel,
            count.div_ceil(usize::from(kernel.threads())) as u32,
            &args,
        )?;
        let (groups, args) = copy(source + (128 * first) as u64, gate.0, 128 * count);
        push(Gemma4Kernel::CopyFlat, groups, &args)?;
    }
    let (groups, args) = copy(source + (128 * blocks) as u64, factors, 8 * blocks);
    push(Gemma4Kernel::CopyFlat, groups, &args)
}

impl MuseRoad {
    fn activations(&self) -> super::q4k_int8::Int8Activations {
        super::q4k_int8::Int8Activations {
            codes: self.codes.va(),
            scales: self.scales.va(),
            sums: self.sums.va(),
        }
    }
}

/// **Muse Glimmer's untied head** (`output.weight`, `Q4_K` of the vocabulary's rows), laid out as the products read it.
///
/// # Errors
///
/// A source the image lacks or of other dimensions, or one the rank's window does not hold whole.
fn muse_head_plane(
    sources: &Sources<'_>,
    whole: &Gemma4Metadata,
    share: Option<&Gemma4Share>,
) -> io::Result<Plane> {
    let (hidden, vocabulary) = (whole.hidden as usize, whole.vocabulary as usize);
    Ok(Plane {
        head: true,
        ..held(
            sources.matrix("output.weight", MUSE_GLIMMER_Q4_K, vocabulary, hidden)?,
            share,
        )?
    })
}

/// **Consecutive rows of one seat at consecutive positions** of a half of the row table: the tiled attention's seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TiledRows {
    /// The segment's first row in the half.
    pub(crate) row: usize,
    pub(crate) table: u64,
    pub(crate) first: usize,
    pub(crate) rows: usize,
}

/// **The pieces a wave's attention runs in** (`(first row, rows)`): the wave whole where it holds at most
/// [`GEMMA4_WAVE_ROWS`] rows, a wide wave's pieces of that many otherwise.
fn attention_pieces(rows: usize) -> Vec<(usize, usize)> {
    if rows <= GEMMA4_WAVE_ROWS {
        return vec![(0, rows)];
    }
    (0..rows)
        .step_by(GEMMA4_WAVE_ROWS)
        .map(|start| (start, GEMMA4_WAVE_ROWS.min(rows - start)))
        .collect()
}

/// **The part of a wave's `segments` that lies in its rows `start..start + rows`**: each segment cut to them, its
/// first row and position moved with its cut.
fn piece_segments(segments: &[TiledRows], start: usize, rows: usize) -> Vec<TiledRows> {
    let end = start + rows;
    segments
        .iter()
        .filter_map(|segment| {
            let from = segment.row.max(start);
            let to = (segment.row + segment.rows).min(end);
            (from < to).then(|| TiledRows {
                row: from,
                table: segment.table,
                first: segment.first + (from - segment.row),
                rows: to - from,
            })
        })
        .collect()
}

/// The segments of `places` (each row's seat table and position, in the half's order).
pub(crate) fn segments_of(places: &[(u64, usize)]) -> Vec<TiledRows> {
    let mut segments: Vec<TiledRows> = Vec::new();
    for (row, (table, position)) in places.iter().copied().enumerate() {
        match segments.last_mut() {
            Some(held) if held.table == table && held.first + held.rows == position => {
                held.rows += 1
            }
            _ => segments.push(TiledRows {
                row,
                table,
                first: position,
                rows: 1,
            }),
        }
    }
    segments
}

/// Bytes of one lane's tiled attention records for `layers` layers: a wave's rows' records a layer and a half.
const fn lane_records_bytes(layers: usize) -> usize {
    2 * layers * GEMMA4_WAVE_ROWS * GEMMA4_SEAT_RECORD_BYTES
}

/// Bytes of the tiled attention's records for `layers` layers: one lane's a chained lane ([`CHAIN_LANES`]).
fn records_bytes(layers: usize) -> u64 {
    (CHAIN_LANES * lane_records_bytes(layers)) as u64
}

impl Gemma4Engine {
    /// **The engine of a Gemma 4 text image** on `context`'s card: every source found by name and held to the block's
    /// dimensions and the file's encodings, the weights read in place where `weights` holds them (the arena on the card,
    /// or its head there and the per-layer token table in host memory), the constants copied to the card. The pool is the caller's ([`Gemma4PoolView`], laid out by [`Self::rows`]).
    ///
    /// **A rank of a tensor group** (`share`, ADR-0049 amendment of 2026-12-06) runs its own shape
    /// ([`gemma4_rank_shape`]): each layer's query heads and key heads its share's, its programs chosen by them, its pool
    /// laid out by its rows, every split plane cut to its share and read where its window packs it ([`Gemma4Share`]).
    /// Its per-layer token table lies on its card.
    ///
    /// # Errors
    ///
    /// Metadata that is not a Gemma 4 image this engine reads, a weights arena short of its planes, a rank's window
    /// that does not hold its share packed, or a device allocation refused.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(
        context: &NativeContext,
        metadata: &ResidentMetadata,
        weights: Gemma4Weights,
        constants: &[u8],
        window: usize,
        share: Option<&Gemma4Share>,
        fp8_prompt: bool,
    ) -> io::Result<Self> {
        let whole: &Gemma4Metadata = metadata
            .gemma4
            .as_ref()
            .ok_or_else(|| invalid("a Gemma 4 image carries the Gemma 4 text block"))?;
        whole
            .admit()
            .map_err(|error| invalid(format!("the Gemma 4 block: {error}")))?;
        let (rank, ranks) = share.map_or((0, 1), |share| (share.rank, share.ranks));
        // (the rank's heads of every layer, its block and its shape: a whole card's are the model's)
        let heads = gemma4_rank_heads(&metadata.shape, rank, ranks)?;
        let rank_shape = gemma4_rank_shape(&metadata.shape, rank, ranks)?;
        let rank_block = rank_block(whole, &heads)?;
        // **a group whose cards hold slices of every layer's positions** (ADR-0049 amendment of 2026-12-12): one slice of
        // one count a card in every layer (the uniform cut), the slice programs over halves alone
        let places = gemma4_rank_places(&metadata.shape, rank, ranks)?;
        let slicing = gemma4_slicing(&places)?;
        if slicing.is_some() && fp8_prompt {
            return Err(refused(format!(
                "{} (the FP8 prompt products)",
                tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED
            )));
        }
        let block = &rank_block;
        if share.is_some() && weights.table.is_some() {
            return Err(refused(
                "a Gemma 4 rank whose per-layer token table lies in host memory",
            ));
        }
        let count = |value: u32| value as usize;
        let (hidden, query_heads) = (count(block.hidden), count(block.query_heads));
        let (vocabulary, per_layer) = (count(block.vocabulary), count(block.per_layer_input));
        // a row of logits is whole copy quads, so the rows read cross the bus in one flat copy (its last workgroup's
        // lanes past the count idle: Muse Glimmer's 202,048 words are not whole workgroups)
        if !(vocabulary * 4).is_multiple_of(COPY_QUAD_BYTES) {
            return Err(invalid(
                "a Gemma 4 vocabulary whose logits rows are not whole copy quads",
            ));
        }
        let all = block.layers.len();
        // (the pool's rows: a sliced group's the model's own, `gemma4_pool_shape`)
        let rows = KvRows::of(&gemma4_pool_shape(&metadata.shape, rank, ranks)?)
            .ok_or_else(|| invalid("the Gemma 4 shape states no key/value rows"))?;
        let lanes = gemma4_lanes(&rows);
        // (each kind by its own rule: the lanes read through the tiled table and the pool row the programs address,
        // as the pool cuts them, `NativePrefillEngine::with_gemma4`)
        let tiles = slicing.map_or(1, |(_, slices)| slices);
        let tiled_lanes = gemma4_tiled_lanes(&places, &rows, &lanes)?;
        let lane_rows = LaneRows {
            rows: &rows,
            lanes: &lanes,
            tiled: &tiled_lanes,
            tiles,
        };
        let mut base_programs = Vec::with_capacity(all);
        // (a release's `BF16` vectors widened past the span, read as every other vector)
        let (held_constants, widened) = widened_constants(metadata, constants)?;
        // (Muse Glimmer's attention scale is its programs', applied to the score after the dot: the query's gain is the
        // file's `attn_q_norm` alone)
        let muse_block = muse::resident_block(metadata, whole);
        if muse_block.is_some() && fp8_prompt {
            return Err(refused(
                "Muse Glimmer's prompt products are its own (INT8 or exact `Q4_K`): no FP8 prompt mode",
            ));
        }
        let constants = held_constants.as_slice();
        let sources = Sources {
            metadata,
            constants_len: constants.len(),
            widened: &widened,
        };
        let mut layers = Vec::with_capacity(all);
        let (mut sliding_head, mut full_head) = (None, None);
        let mut key_bound = 0.0_f32;
        for (index, row) in block.layers.iter().enumerate() {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let head = count(row.head_width);
            // (every plane the layer's products read, cut to the rank's share where it is one)
            let planes = layer_planes(&sources, whole, index, &places[index], share)?;
            let feed_forward = planes.gate.rows;
            let sliding = row.attention != GEMMA4_FULL_ATTENTION;
            if sliding {
                sliding_head = Some(head);
            } else {
                full_head = Some(head);
            }
            let owns = count(row.producer) == index;
            let kv_heads = count(row.kv_heads);
            let values_from_keys = row.values == GEMMA4_VALUES_FROM_KEYS;
            let keys = kv_heads * head;
            let key_value = if owns {
                let at = sources.vector(&name("attn_k_norm.weight"), head)?;
                // (an RMS-normed head is at most `sqrt(head)` in any element, times its weight's largest)
                let weights = constants
                    .get(at as usize..at as usize + head * 4)
                    .ok_or_else(|| invalid("a Gemma 4 key norm past the constants span"))?;
                let widest = weights
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word).abs())
                    .fold(0.0_f32, |most, value| {
                        if value.is_nan() {
                            f32::INFINITY
                        } else {
                            most.max(value)
                        }
                    });
                #[allow(clippy::cast_precision_loss)]
                let bound = (head as f32).sqrt() * widest;
                key_bound = key_bound.max(bound);
                Some(at)
            } else {
                None
            };
            // **the layer's own query heads** (a kind cut by key heads beside a sliced one reads its share, the sliced
            // kind every head of its key-head group)
            let layer_query = places
                .get(index)
                .map_or(query_heads, |place| place.query.len());
            // the layer's program: its heads, its kind's window and the pool's row, known here rather than at a step
            let attention = layer_program(block, index, layer_query, &lane_rows)
                .ok_or_else(|| refused(TILED_SHAPE_REFUSED))?;
            base_programs.push(LayerProgram {
                program: attention,
                query_heads: layer_query,
                sliced: slicing.is_some() && places[index].sliced(),
            });
            // (a sliced layer runs its one-card program's slice program, and sends each card the runs it projects)
            let (attention, slice_runs) = match slicing.filter(|_| places[index].sliced()) {
                None => (attention, None),
                Some(_) => {
                    let sliced = attention.slice_program().ok_or_else(|| {
                        refused(tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED)
                    })?;
                    (
                        sliced,
                        Some(slice_runs_of(
                            &metadata.shape,
                            (index, ranks),
                            places[index].group.clone(),
                            head,
                        )?),
                    )
                }
            };
            let per_layer_input = match planes.per_layer_input {
                None => None,
                Some((input_gate, projection)) => Some((
                    input_gate,
                    projection,
                    sources.vector(&name("post_norm.weight"), hidden)?,
                )),
            };
            // (a layer cut by key heads in a sliced group's pool lies in `s` tiles of the model's place, `gemma4_pool_shape`:
            // its share fits the tile's width, `1/s` of the place's, where a narrower share (the 31B's eighth beside two
            // slices) leaves the tile's rest unread; an untiled layer's share is its place's width)
            let tiled = slicing.is_some() && !places[index].sliced();
            let place = rows
                .place(index)
                .filter(|place| {
                    if tiled {
                        place.width.is_multiple_of(tiles)
                            && place.offset.is_multiple_of(tiles)
                            && keys <= place.width / tiles
                    } else {
                        place.width == keys
                    }
                })
                .ok_or_else(|| {
                    invalid("a Gemma 4 layer has no place of its width in the pool's rows")
                })?;
            let (lane, slot) = lanes
                .of_row(place.row)
                .ok_or_else(|| invalid("a Gemma 4 layer's row has no lane"))?;
            layers.push(Layer {
                sliding,
                place,
                lane,
                slot,
                head,
                query_heads: layer_query,
                kv_heads,
                values_from_keys,
                query: planes.query,
                key_value,
                attention,
                output: planes.output,
                gate: planes.gate,
                up: planes.up,
                down: planes.down,
                per_layer_input,
                feed_forward,
                slice_runs,
                attention_norm: sources.vector(&name("attn_norm.weight"), hidden)?,
                query_norm: sources.vector(&name("attn_q_norm.weight"), head)?,
                post_attention_norm: sources.vector(&name("post_attention_norm.weight"), hidden)?,
                feed_forward_norm: sources.vector(&name("ffn_norm.weight"), hidden)?,
                post_feed_forward_norm: sources.vector(&name("post_ffw_norm.weight"), hidden)?,
                // (Muse Glimmer scales no layer's output)
                output_scale: if muse_block.is_some() {
                    0
                } else {
                    sources.vector(&name("layer_output_scale.weight"), 1)?
                },
            });
        }
        let (embedding, per_layer_matrices) = model_planes(&sources, whole, share)?;
        // (the per-layer input's table, projection and norm, where the model has one)
        let per_layer_planes = match per_layer_matrices {
            None => None,
            Some((table, projection)) => Some((
                table,
                projection,
                sources.vector("per_layer_proj_norm.weight", per_layer)?,
            )),
        };
        let output_norm = sources.vector("output_norm.weight", hidden)?;
        let sliding_frequencies = sliding_head.map_or_else(Vec::new, |head| {
            half_frequencies(head, f32::from_bits(block.sliding_rope_base_bits))
        });
        let full_frequencies = match full_head.filter(|_| muse_block.is_none()) {
            Some(head) => {
                let at = sources.vector("rope_freqs.weight", head / 2)? as usize;
                let factors: Vec<f32> = constants[at..at + head * 2]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect();
                divided_frequencies(head, f32::from_bits(block.full_rope_base_bits), &factors)
            }
            None => Vec::new(),
        };
        let mut planes = vec![embedding];
        // (each plane's sources in its rows' order, which a refusal of the widening names: a layer's fused query, key
        // and value by the row its largest magnitude lies in)
        let whole_plane = |name: &str| vec![(name.to_string(), usize::MAX)];
        let mut plane_sources = vec![whole_plane("token_embd.weight")];
        let muse_head = match muse_block {
            Some(_) => {
                let head = muse_head_plane(&sources, whole, share)?;
                planes.push(head);
                plane_sources.push(whole_plane("output.weight"));
                Some(head)
            }
            None => None,
        };
        if let Some((table, projection, _)) = per_layer_planes {
            planes.extend([table, projection]);
            plane_sources.extend([
                whole_plane(GEMMA4_TABLE_SOURCE),
                whole_plane("per_layer_model_proj.weight"),
            ]);
        }
        for (index, layer) in layers.iter().enumerate() {
            planes.extend([layer.query, layer.output, layer.gate, layer.up, layer.down]);
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let row = &block.layers[index];
            let head = count(row.head_width);
            let mut query = vec![(name("attn_q.weight"), places[index].query.len() * head)];
            if count(row.producer) == index {
                let keys = places[index].key.len() * head;
                query.push((name("attn_k.weight"), keys));
                if row.values != GEMMA4_VALUES_FROM_KEYS {
                    query.push((name("attn_v.weight"), keys));
                }
            }
            plane_sources.extend([
                query,
                whole_plane(&name("attn_output.weight")),
                whole_plane(&name("ffn_gate.weight")),
                whole_plane(&name("ffn_up.weight")),
                whole_plane(&name("ffn_down.weight")),
            ]);
            if let Some((input_gate, projection, _)) = layer.per_layer_input {
                planes.extend([input_gate, projection]);
                plane_sources.extend([
                    whole_plane(&name("inp_gate.weight")),
                    whole_plane(&name("proj.weight")),
                ]);
            }
        }
        if muse_block.is_some() {
            for &plane in &planes {
                compact_extent(plane, weights.card_bytes)?;
            }
        }
        let end = |plane: &Plane| plane.offset + plane.dense().bytes as u64;
        let [_, part] = gemma4_weight_parts(metadata)
            .map_err(|error| invalid(format!("the Gemma 4 weights parts: {error}")))?;
        let card_end = match weights.table {
            None => weights.card_bytes,
            Some(_) => part.offset.min(weights.card_bytes),
        };
        let per_layer_input = match (per_layer_planes, weights.table) {
            (None, None) => None,
            (None, Some(_)) => {
                return Err(invalid(
                    "a Gemma 4 model with no per-layer input was handed a host part of its table",
                ));
            }
            (Some((table, projection, projection_norm)), host) => Some(PerLayerInput {
                table_at: match host {
                    None => weights.card + table.offset,
                    Some((host, host_bytes)) => {
                        if table.offset < part.offset || end(&table) - part.offset > host_bytes {
                            return Err(invalid(
                                "the Gemma 4 per-layer token table lies outside its host part",
                            ));
                        }
                        host + (table.offset - part.offset)
                    }
                },
                projection,
                projection_norm,
            }),
        };
        let host_table = per_layer_planes
            .filter(|_| weights.table.is_some())
            .map(|(table, ..)| table.offset);
        if planes
            .iter()
            .filter(|plane| Some(plane.offset) != host_table)
            .any(|plane| end(plane) > card_end)
        {
            return Err(invalid("a Gemma 4 plane lies outside the weights arena"));
        }
        // (the scratch and the spread region are the whole model's, as `gemma4_working_set_of` prices them: a rank's
        // figures are no wider; its row table is one table a lane of its own pool, which a rank's shape may lay out in
        // other lanes than the model's: the 12B's, whose full layers' one key head is on both ranks)
        let figures = Figures::of(whole);
        let priced_lanes = lanes.lanes().len();
        if (figures.sliding_half, figures.full_half)
            != (sliding_frequencies.len(), full_frequencies.len())
        {
            return Err(invalid(
                "the Gemma 4 rotary frequencies are not a half head of each kind",
            ));
        }
        let mut on_card = device(context, constants.len())?;
        on_card.write(0, constants)?;
        // (a whole card's prompt on a group cut in no sequence slices runs a lone prompt's wide
        // waves on rows it maps as a record of `P`, its scratch holding the floor's; a pair's rank holds its wide wave
        // whole)
        let waves = Gemma4Waves::of(&metadata.shape, ranks, muse_block.is_some());
        let wave_rows = waves.permanent;
        let wide_rows = waves.wide;
        let scratch = Self::scratch(
            context,
            &figures,
            all * per_layer,
            (priced_lanes, wave_rows),
        )?;
        let cut_rows = device(
            context,
            cut_rows_bytes(&figures, all * per_layer, wave_rows),
        )?;
        // (the eight-bit activations of the widest wave over the widest product input, the feed-forward's)
        let muse = match (muse_block, muse_head, waves.activations(&figures)) {
            (Some(block), Some(head), Some([codes, scales, sums])) => Some(MuseRoad {
                layout: MuseLayout::Preparing,
                figures: muse::MuseFigures::of(block)?,
                head,
                codes: device(context, codes)?,
                scales: device(context, scales)?,
                sums: device(context, sums)?,
            }),
            _ => None,
        };
        // (a sliced layer's records of a wave lie in the gate's buffer: every run of its heads, a wave's rows each)
        if slicing.is_some()
            && layers
                .iter()
                .filter(|layer| layer.slice_runs.is_some())
                .any(|layer| {
                    layer.query_heads * layer.head / 256
                        * GEMMA4_WAVE_ROWS
                        * super::schedule::GRID_RECORD_BYTES
                        > scratch.gate.size()
                })
        {
            return Err(refused(format!(
                "{} (a layer's records past the gate's buffer)",
                tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED
            )));
        }
        let positions = angle_positions(window)?;
        let angles = angle_tables(context, positions, &sliding_frequencies, &full_frequencies)?;
        let mut records = MemoryBuffer::allocate(
            context,
            records_bytes(layers.len()).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )?;
        records.zero()?;
        // (a grid whose programs are written, refused by name until it has run: the placement refuses it alike)
        if unrun_grid(&metadata.shape, ranks) {
            return Err(refused(GRID_UNRUN_REFUSED));
        }
        // the spread walks' region, its counters zero (each dispatch's last arrival sets its counter back); a group that
        // cuts its kinds differently gives its key-head layers the second part (`spread_parts`)
        let (spread_bytes, spread_keys_at) = spread_parts(whole.query_heads, &base_programs);
        let mut spread = MemoryBuffer::allocate(
            context,
            spread_bytes.next_multiple_of(4096),
            MemoryKind::DeviceData,
        )?;
        spread.zero()?;
        let selection = SelectionBuffer::new({
            let mut word = MemoryBuffer::allocate(
                context,
                (SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64,
                MemoryKind::HostData,
            )?;
            word.zero()?;
            word
        })?;
        let mut runner = WhisperRunner::open(context)?;
        // A Muse load waits for every rank's admission before writing any weights.
        if muse.is_none() {
            let began = std::time::Instant::now();
            let (laid, laid_bytes) =
                interleave_planes(&mut runner, weights.card, &planes, &scratch.gate)?;
            eprintln!(
                "tenta-backend-amd gemma4_interleaved planes={laid} bytes={laid_bytes} seconds={:.3}",
                began.elapsed().as_secs_f64()
            );
        }
        // **the `BF16` products' widening** from every plane's measured magnitude: the head's alone keeps `2^16`, any
        // other plane in `BF16` takes `2^8`, and a plane past the scale's range lowers it, or is refused by name
        let began = std::time::Instant::now();
        let maxima = bf16_maxima(context, &mut runner, weights.card, &planes)?;
        let bf16_widen = bf16_widening(&planes, &maxima, |at, row| {
            plane_sources
                .get(at)
                .map_or("a Gemma 4 plane", |parts| source_at(parts, row))
                .to_string()
        })?;
        let (narrowed, narrowed_bytes) = narrow_planes(
            &mut runner,
            weights.card,
            &planes,
            narrowing_scale(bf16_widen),
        )?;
        if maxima.iter().any(Option::is_some) {
            eprintln!(
                "tenta-backend-amd gemma4_bf16_narrowed planes={narrowed} bytes={narrowed_bytes}"
            );
            eprintln!(
                "tenta-backend-amd gemma4_bf16_widening scale_bits={bf16_widen:#010x} largest_bits={:#06x} planes={} seconds={:.3}",
                maxima
                    .iter()
                    .flatten()
                    .map(|most| most.0)
                    .max()
                    .unwrap_or(0),
                maxima.iter().flatten().count(),
                began.elapsed().as_secs_f64()
            );
        }
        // **the FP8 prompt products** where the model's precision names them, on a whole card and on a rank of a group
        // (ADR-0016 amendment of 2026-12-07, the group's note): a rank quantizes its products' tile a token under the
        // largest value of the inputs it holds (its share of the attention's and the feed-forward's for the output and
        // down products), one scale a row, so a row's bits are the same alone and in any batch; its partials are the
        // group's sums
        let fp8_prompt = fp8_prompt
            .then(|| {
                Fp8Prompt::new(
                    context,
                    &mut runner,
                    weights.card,
                    (&figures, wave_rows),
                    &planes,
                )
            })
            .transpose()?;
        let mut muse = muse;
        if let Some(road) = &mut muse {
            road.layout = MuseLayout::Pending(planes);
        }
        let tile_at = scratch.tile.va();
        // **the layers past the card copied to its slot once a pass** (slice 5's staging): a layer whose planes reach past
        // the card's part, its span, held to the slot (the FP8 prompt keys its references by a plane's arena address, so
        // it reads such a layer in place, and is never given a slot)
        let staging = match weights.stage {
            Some((base, bytes)) => {
                let spans: Vec<Option<(u64, u64)>> =
                    tenta_execution_artifact::layered_copy_spans(metadata)
                        .map_err(|error| invalid(error.to_string()))?
                        .into_iter()
                        .map(|span| span.filter(|(_, hi)| *hi > weights.on_card))
                        .collect();
                if spans.len() != layers.len() {
                    return Err(invalid("layer count differs from the staging spans"));
                }
                if spans.iter().flatten().any(|(lo, hi)| hi - lo > bytes) {
                    return Err(invalid("a Gemma 4 layer wider than its staging slot"));
                }
                // (a span's quad-widened end read past the arena's placed pages would copy memory the arena does not hold)
                let arena = weights
                    .table
                    .map_or(weights.card_bytes, |(_, table)| weights.card_bytes + table)
                    .next_multiple_of(crate::memory::PAGE_BYTES);
                if spans.iter().flatten().any(|(_, hi)| *hi > arena) {
                    return Err(invalid(
                        "a Gemma 4 layer's staged span past its weights arena",
                    ));
                }
                let staged = spans.iter().flatten().count();
                eprintln!(
                    "tenta-backend-amd gemma4_staged layers={staged} slots={} slot_bytes={bytes} bytes_a_pass={}",
                    tenta_spill::CARD_SLOTS,
                    spans.iter().flatten().map(|(lo, hi)| hi - lo).sum::<u64>()
                );
                // (a pass stages each layer once: as many units as staged layers)
                let copies = super::slot_copies::SlotCopies::open(context, staged.max(1))?;
                Some(Staging {
                    slots: [base, base + bytes],
                    bytes,
                    spans,
                    order: tenta_spill::CardSlots::new(),
                    copies,
                    current: None,
                    open: None,
                })
            }
            None => None,
        };
        Ok(Self {
            runner,
            weights,
            staging,
            head_split: None,
            suppressed: None,
            per_layer_input,
            constants: on_card,
            figures,
            layers,
            embedding,
            output_norm,
            muse,
            angles,
            positions,
            skip_from: skip_from(&rank_shape),
            dflash: None,
            rows,
            scratch,
            records,
            spread,
            spread_keys_at,
            segments: [Vec::new(), Vec::new()],
            lanes,
            selection,
            next_beside: false,
            fp8_codes_current: false,
            tile_quantized: false,
            tile_at,
            fp8_codes_written: false,
            lane: 0,
            chained: std::collections::VecDeque::new(),
            skip: true,
            layer_rows: tenta_execution_artifact::gemma4_layers::on()
                .then(|| (context.clone(), None)),
            ranks,
            slicing,
            tiled_lanes,
            slice_first: rank - slicing.map_or(0, |(slice, _)| slice),
            group: None,
            frame: None,
            fold: None,
            fp8_prompt,
            bf16_widen,
            wave_rows,
            wide_rows,
            idle_rows: None,
            scratch_width: all * per_layer,
            key_bound,
            prompt_word: false,
            prompt_cut: None,
            cut: None,
            segment: None,
            segment_cut: false,
            layer_prices: tenta_schedule::layer_prices::LayerPrices::new(),
            cut_rows,
            cut_capacity: wave_rows,
            #[cfg(test)]
            fail_after_waves: None,
        })
    }

    /// **The largest magnitude a head-normed key of this model can take** (`sqrt(head) · max |w|`): the FP8 cache stores
    /// `GEMMA4_FP8_KEY_SCALE · k`, which holds inside E4M3's 448 only where this times the scale does.
    pub(crate) const fn key_bound(&self) -> f32 {
        self.key_bound
    }

    /// **Muse Glimmer's products over per-token eight-bit activations where the plan names them** (its `INT8` word on
    /// `prompt-activation` and `decode-activation`, each its pass's alone, ADR-0050 amendment of 2026-12-19), admitted only
    /// where every `Q4_K` plane the products read is one run a superblock (`tenta_quant::q4_k_one_run`, the trained grid),
    /// as the load's writes found them (`off_grid`, [`muse::GridWatch`]): a plane off it is named on stderr and the exact
    /// products serve every pass. Answers what the products read; a Gemma 4 model answers neither pass.
    pub(crate) fn admit_muse_int8(
        &mut self,
        asked: super::precision::TokenInt8,
        off_grid: Option<&str>,
    ) -> super::precision::TokenInt8 {
        let Some(muse) = &mut self.muse else {
            return super::precision::TokenInt8::NONE;
        };
        let runs = match off_grid {
            Some(name) if asked.any() => {
                eprintln!(
                    "tenta-backend-amd muse-glimmer int8 not admitted: {name} is not one run a superblock (the trained \
                     grid, ADR-0050 amendment of 2026-12-19); the exact products serve every pass"
                );
                super::precision::TokenInt8::NONE
            }
            _ => asked,
        };
        muse.figures.int8 = runs;
        runs
    }

    /// **The first Muse Glimmer plane the exact `Q4_K` step product cannot run on this card**, by name and columns: one
    /// whose columns are not whole pairs of 256-column blocks (`product::Q4K_STEP_PAIR_COLUMNS`), a pair rank's share of
    /// `ffn_down` (9,984 columns, 39 blocks). `None` on a Gemma 4 model or where every plane runs.
    pub(crate) fn muse_exact_unrun(&self) -> Option<(String, usize)> {
        self.muse.as_ref()?;
        let pair = super::product::Q4K_STEP_PAIR_COLUMNS;
        self.layers.iter().enumerate().find_map(|(index, layer)| {
            [
                ("attn_q", layer.query),
                ("attn_output", layer.output),
                ("ffn_gate", layer.gate),
                ("ffn_up", layer.up),
                ("ffn_down", layer.down),
            ]
            .into_iter()
            .find(|(_, plane)| !plane.columns.is_multiple_of(pair))
            .map(|(name, plane)| (format!("blk.{index}.{name}"), plane.columns))
        })
    }

    /// Whether this engine runs Muse Glimmer.
    pub(crate) const fn runs_muse(&self) -> bool {
        self.muse.is_some()
    }

    pub(crate) fn check_muse_layout(&mut self) -> io::Result<()> {
        if let Some(muse) = &mut self.muse {
            self.weights
                .card
                .checked_add(self.weights.card_bytes)
                .ok_or_else(|| invalid("Muse arena address overflow"))?;
            muse.layout.admit(
                muse.figures.int8,
                self.weights.card_bytes,
                self.scratch.gate.size(),
                self.scratch.up.size(),
            )?;
        }
        Ok(())
    }

    /// Seal consumes the load session. On a submission error the private engine
    /// is dropped. ADR-0032 blocks retirement of every parked allocation until
    /// the queue's successful wait or destruction, freezing on uncertain destroy.
    pub(crate) fn finish_muse_layout(&mut self) -> io::Result<()> {
        let Some(muse) = &mut self.muse else {
            return Ok(());
        };
        let mut layout = std::mem::replace(&mut muse.layout, MuseLayout::Failed);
        if self.next_beside {
            return Err(invalid("a Muse layout requires ordered dispatches"));
        }
        layout.finish(|planes, compact| {
            let gate = (self.scratch.gate.va(), self.scratch.gate.size());
            interleave_planes(
                &mut self.runner,
                self.weights.card,
                planes,
                &self.scratch.gate,
            )?;
            if compact {
                for plane in &planes[2..] {
                    compact_batches(
                        self.weights.card + plane.offset,
                        plane.rows * (plane.columns / 256),
                        gate,
                        self.scratch.up.va(),
                        |kernel, groups, args| self.push(kernel, groups, args),
                    )?;
                }
                self.flush(None)?;
            }
            Ok(())
        })?;
        self.muse
            .as_mut()
            .ok_or_else(|| invalid("missing Muse layout owner"))?
            .layout = layout;
        Ok(())
    }

    /// **Which passes' products read eight-bit activations** ([`Self::admit_muse_int8`]): neither on a Gemma 4 model.
    pub(crate) fn muse_int8_roads(&self) -> super::precision::TokenInt8 {
        self.muse
            .as_ref()
            .map_or(super::precision::TokenInt8::NONE, |muse| muse.figures.int8)
    }

    /// **Whether this wave's products read eight-bit activations**: a prompt word's the plan's prompt word, a decode or
    /// verify word's its decode word (false for any other model).
    fn muse_int8(&self) -> bool {
        self.muse.as_ref().is_some_and(|muse| {
            if self.prompt_word {
                muse.figures.int8.prompt
            } else {
                muse.figures.int8.decode
            }
        })
    }

    /// **Muse Glimmer's row norm** over `rows` rows of the hidden width: `out = norm(x) · w` with `epsilon` (added into
    /// `out` where `add`), and where `then` names the next norm's weight, `normed = norm(out) · w2` at the model's
    /// epsilon by the same dispatch. The products' half tile of what feeds a product (the second norm's, or a norm that
    /// adds nothing) is written by it where the exact road reads one.
    fn muse_norm(
        &mut self,
        (out, x, weight): (u64, u64, Option<u64>),
        rows: usize,
        (add, epsilon): (bool, f32),
        then: Option<u64>,
    ) -> io::Result<()> {
        let (hidden, model_epsilon) = (self.figures.hidden, self.figures.epsilon);
        let constants = self.constants.va();
        let (x, fold) = self.norm_input(x);
        let mut args = NormArguments::muse_row(
            out,
            x,
            weight.map(|offset| constants + offset),
            rows as u64,
            hidden as u64,
            epsilon,
        )
        .and_then(|args| folded(args, fold))
        .map_err(argument)?;
        if add {
            args = args.adding();
        }
        if let Some(next) = then {
            args = args
                .then_norm(Some(constants + next), self.scratch.normed.va())
                .and_then(|args| args.second_epsilon(model_epsilon))
                .map_err(argument)?;
        }
        let feeds = then.is_some() || !add;
        if feeds && !self.muse_int8() {
            let tile = self.scratch.tile.va();
            args = args.tiling(tile).map_err(argument)?;
            self.tile_at = tile;
        }
        self.state_next(&args.addresses(), false);
        self.push(args.kernel(), args.workgroups(), &args.kernarg())
    }

    /// **A Muse Glimmer product's activations from `input`** (`rows` rows of `columns` values, `f32`): its eight-bit codes,
    /// scales and superblock sums (`tenta_quant::token_int8`, the pass's tokens padded to sixteen), or on the exact road
    /// its half tile, unless a norm wrote that tile (`tiled`).
    fn muse_activations(
        &mut self,
        input: u64,
        (rows, columns): (usize, usize),
        tiled: bool,
    ) -> io::Result<()> {
        if self.muse.is_none() {
            return Err(invalid("a Muse Glimmer product on a Gemma 4 model"));
        }
        if !self.muse_int8() {
            return if tiled {
                Ok(())
            } else {
                self.tile(input, rows, columns)
            };
        }
        let Some(activations) = self.muse.as_ref().map(MuseRoad::activations) else {
            return Err(invalid("a Muse Glimmer product on a Gemma 4 model"));
        };
        let tokens = rows.next_multiple_of(super::q4k_int8::Q4K_INT8_TOKENS);
        let dispatch = super::q4k_int8::q4k_int8_quantize(input, activations, (columns, 0), tokens)
            .ok_or_else(|| invalid("a Muse Glimmer quantization the program does not take"))?;
        self.state_plain(
            &[input],
            &[activations.codes, activations.scales, activations.sums],
        );
        self.dense(&dispatch)
    }

    /// **`out = plane · activations` of `rows` rows** (Muse Glimmer's `Q4_K` planes): the eight-bit product over the
    /// codes [`Self::muse_activations`] wrote, or the exact step product over the half tile; the tokens padded to
    /// sixteen, the padding's rows written and never read. `head` runs the eight-bit product's direct tile a sixteen
    /// tokens at a time (the head's rows are whole groups of 32, not 128).
    fn muse_product(&mut self, plane: Plane, out: u64, rows: usize, head: bool) -> io::Result<()> {
        let weights = self.plane_address(plane.offset);
        let dense = plane.dense();
        let int8 = self.muse_int8();
        let tokens = rows.next_multiple_of(super::q4k_int8::Q4K_INT8_TOKENS);
        if !int8 {
            // (the step product's tiles: sixteen, thirty-two, or a power of two of 64-token tiles)
            let tokens = if tokens <= 32 {
                tokens
            } else {
                64 * tokens.div_ceil(64).next_power_of_two()
            };
            let tile = self.tile_at;
            let dispatch = super::product::q4k_step_product(dense, weights, out, tile, tokens)?;
            self.state_plain(&[weights, tile], &[out]);
            return self.dense(&dispatch);
        }
        let Some(muse) = self.muse.as_ref() else {
            return Err(invalid("a Muse Glimmer product on a Gemma 4 model"));
        };
        let activations = muse.activations();
        let reads = [
            weights,
            activations.codes,
            activations.scales,
            activations.sums,
        ];
        if !head {
            let dispatch = match muse.layout {
                MuseLayout::Compact => super::q4k_int8::compact_product(
                    dense,
                    weights,
                    out,
                    activations,
                    (tokens, rows),
                ),
                MuseLayout::Original => super::q4k_int8::q4k_int8_product(
                    dense,
                    weights,
                    out,
                    activations,
                    (tokens, rows),
                ),
                _ => return Err(invalid("unsealed Muse product")),
            }
            .ok_or_else(|| invalid("a Muse Glimmer eight-bit product the tiles do not take"))?;
            self.state_plain(&reads, &[out]);
            return self.dense(&dispatch);
        }
        self.muse_head_tiles(dense, weights, (out, dense.rows), rows)
    }

    /// **The head's direct tile over `rows` rows, sixteen tokens a dispatch** (a group's codes, sums and scales lie
    /// together, `q4k_int8_activation_bytes`): the rows of `plane` at `weights` into `out`, a token's outputs `stride`
    /// logits after the one before (the plane's rows, or the vocabulary where `plane` is a split head's share).
    fn muse_head_tiles(
        &mut self,
        plane: super::resident::Plane,
        weights: u64,
        (out, stride): (u64, usize),
        rows: usize,
    ) -> io::Result<()> {
        let Some(muse) = self.muse.as_ref() else {
            return Err(invalid("a Muse Glimmer product on a Gemma 4 model"));
        };
        let activations = muse.activations();
        let reads = [
            weights,
            activations.codes,
            activations.scales,
            activations.sums,
        ];
        let group = super::q4k_int8::Q4K_INT8_TOKENS;
        let columns = plane.columns;
        for first in (0..rows).step_by(group) {
            let at = |bytes: usize| (first / group * bytes) as u64;
            let shifted = super::q4k_int8::Int8Activations {
                codes: activations.codes + at(group * columns),
                scales: activations.scales + at(group * 4),
                sums: activations.sums + at(group * (columns / 256) * 4),
            };
            let dispatch = super::q4k_int8::q4k_int8_product_on(
                Program::Q4kInt8D16,
                plane,
                weights,
                out + at(group * stride * 4),
                shifted,
                (group, group.min(rows - first)),
            )
            .and_then(|dispatch| super::q4k_int8::q4k_int8_direct_with_stride(dispatch, stride))
            .ok_or_else(|| invalid("a Muse Glimmer head the direct tile does not take"))?;
            self.state_plain(&reads, &[out]);
            if first > 0 {
                self.beside();
            }
            self.dense(&dispatch)?;
        }
        Ok(())
    }

    /// **This rank's rows of Muse Glimmer's head** ([`HeadSplit`]): the direct tile over the head's rows `split.rows`
    /// (whole 32-row groups, so one contiguous run of the plane, interleaved or row-major), each of `rows` rows written
    /// at its place in a whole row of `split.own`. The rows' program and order are the whole head's, so each logit is its
    /// bits.
    fn muse_head_rows(
        &mut self,
        plane: Plane,
        split: &HeadSplit,
        rows: usize,
        vocabulary: usize,
    ) -> io::Result<()> {
        let dense = plane.dense();
        let run = if dense.group_shift != 0 {
            super::split::row_run
        } else {
            super::split::row_run_row_major
        };
        let (start, length) = run(
            dense.rows,
            dense.columns,
            dense.block_bytes,
            split.rows.start,
            split.rows.len(),
        )?;
        let share = super::resident::Plane {
            offset: dense.offset + start as u64,
            rows: split.rows.len(),
            groups: split.rows.len() / 32,
            bytes: length,
            ..dense
        };
        let weights = self.plane_address(plane.offset) + start as u64;
        let out = split.own + (split.rows.start * 4) as u64;
        self.muse_head_tiles(share, weights, (out, vocabulary), rows)
    }

    /// **The bytes a lone prompt's wide wave maps as the pass scratch record** (its [`WaveSet`], each buffer in the
    /// pages its allocation takes), `None` where the scratch holds the widest wave whole.
    pub(crate) fn wide_bytes(&self) -> Option<(usize, u64)> {
        let rows = self.wide_rows?;
        let allocated = |bytes: usize| (bytes as u64).max(4).next_multiple_of(4096);
        let bytes = scratch_bytes(
            &self.figures,
            self.scratch_width,
            self.lanes.lanes().len(),
            rows,
        );
        let mut total: u64 = WAVE_ROW_BUFFERS
            .iter()
            .map(|at| allocated(bytes[*at]))
            .sum();
        if let Some(fp8) = &self.fp8_prompt {
            let [codes, scales, maxima, _, split] = fp8_prompt_bytes(
                &self.figures,
                0,
                Fp8Prompt::split_bytes(&fp8.split_planes, rows),
                rows,
            );
            total += allocated(codes) + allocated(scales) + allocated(maxima);
            if split > 0 {
                total += allocated(split);
            }
        }
        Some((rows, total))
    }

    /// Whether the wide wave's rows are mapped and the engine runs on them.
    /// **The live seats past which the attached drafter proposes nothing** ([`gemma4_draft_seats_at_most`] of the
    /// layers' encoding); `None` where no drafter is attached or the row draws no line.
    pub(crate) fn draft_seats_at_most(&self) -> Option<usize> {
        self.dflash.as_ref()?;
        gemma4_draft_seats_at_most(self.layers.first()?.query.kind, self.ranks)
    }

    /// **Whether the drafter proposes nothing now**: more seats ran in one of the last steps than its line
    /// ([`Self::draft_seats_at_most`], `Self::live_seats`).
    pub(crate) fn past_draft_line(&self) -> bool {
        self.draft_seats_at_most()
            .is_some_and(|most| self.live_seats() > most)
    }

    pub(crate) fn wide_mapped(&self) -> bool {
        self.wide_rows == Some(self.wave_rows)
    }

    /// Whether the engine may swap its wave's rows now: no chained pass is in flight.
    pub(crate) fn rows_at_rest(&self) -> bool {
        self.chained.is_empty()
    }

    /// **Maps the wide wave's rows and runs on them** (the pass scratch record taken): a new [`WaveSet`] of the wide
    /// wave's rows, each buffer held as `holding` on the card's ledger where the record is a grant of `P`, swapped in for
    /// the floor's, which waits as the idle set. Nothing where they are mapped already.
    ///
    /// # Errors
    ///
    /// An engine with no wide rows or with a chained pass in flight, or the driver's refusal (nothing swapped).
    pub(crate) fn map_wide(
        &mut self,
        context: &NativeContext,
        holding: Option<crate::memory::ChargedAs>,
    ) -> io::Result<()> {
        let Some(rows) = self.wide_rows else {
            return Err(refused("a Gemma 4 engine that holds its widest wave whole"));
        };
        if self.wave_rows == rows {
            return Ok(());
        }
        if !self.rows_at_rest() {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "a chained pass reads the wave's rows",
            ));
        }
        let held = |mut buffer: MemoryBuffer| {
            if let Some(holding) = holding {
                buffer.hold_as(holding);
            }
            buffer
        };
        let bytes = scratch_bytes(
            &self.figures,
            self.scratch_width,
            self.lanes.lanes().len(),
            rows,
        );
        let mut buffers = Vec::with_capacity(WAVE_ROW_BUFFERS.len());
        for at in WAVE_ROW_BUFFERS {
            buffers.push(held(device(context, bytes[at])?));
        }
        let fp8 = match &self.fp8_prompt {
            Some(fp8) => {
                let [codes, scales, maxima, _, split] = fp8_prompt_bytes(
                    &self.figures,
                    0,
                    Fp8Prompt::split_bytes(&fp8.split_planes, rows),
                    rows,
                );
                // (the gated maxima, their row of zeros and the split's counters start zero, as the floor's did)
                let zeroed = |bytes: usize| -> io::Result<MemoryBuffer> {
                    let mut buffer = device(context, bytes)?;
                    buffer.zero()?;
                    Ok(held(buffer))
                };
                Some((
                    held(device(context, codes)?),
                    held(device(context, scales)?),
                    zeroed(maxima)?,
                    (split > 0).then(|| zeroed(split)).transpose()?,
                ))
            }
            None => None,
        };
        let floor = self.swap_rows(WaveSet { rows, buffers, fp8 });
        self.idle_rows = Some(floor);
        Ok(())
    }

    /// **The wide wave's rows go back** (the record unmapped): the floor's set swapped back in, the wide set answered
    /// for the caller to give back. `None` where they are not mapped, or a chained pass is in flight.
    pub(crate) fn unmap_wide(&mut self) -> Option<WaveSet> {
        if !self.wide_mapped() || !self.rows_at_rest() {
            return None;
        }
        let floor = self.idle_rows.take()?;
        Some(self.swap_rows(floor))
    }

    /// Swaps `set` in for the wave's rows the engine runs on, and answers those. The tile and its codes are written
    /// again by the next wave (nothing is read from the set swapped out).
    fn swap_rows(&mut self, mut set: WaveSet) -> WaveSet {
        for (held, other) in self
            .scratch
            .wave_rows_mut()
            .into_iter()
            .zip(set.buffers.iter_mut())
        {
            std::mem::swap(held, other);
        }
        if let (Some(fp8), Some((codes, scales, maxima, split))) =
            (self.fp8_prompt.as_mut(), set.fp8.as_mut())
        {
            std::mem::swap(&mut fp8.codes, codes);
            std::mem::swap(&mut fp8.scales, scales);
            std::mem::swap(&mut fp8.maxima, maxima);
            std::mem::swap(&mut fp8.split, split);
            fp8.tokens = set.rows;
        }
        std::mem::swap(&mut self.wave_rows, &mut set.rows);
        self.tile_at = self.scratch.tile.va();
        self.tile_quantized = false;
        self.fp8_codes_written = false;
        self.fp8_codes_current = false;
        set
    }

    /// The cards of the group this engine is a rank of, one for a whole card.
    pub(crate) const fn ranks(&self) -> usize {
        self.ranks
    }

    /// The layers the program runs.
    pub(crate) fn layers(&self) -> usize {
        self.layers.len()
    }

    /// **The layers of exchanges the group's bank holds for this program**: two a layer, and where its layers are cut in
    /// sequence slices one more each (the records' exchange `2L + l`) and the parity's pad (`3L`), as whole layers.
    /// **The rows of the head each rank of this engine's group computes** ([`gemma4_head_shares`]).
    pub(crate) fn head_shares(&self) -> Option<Vec<std::ops::Range<usize>>> {
        let muse = self
            .muse
            .as_ref()
            .is_some_and(|muse| muse.head.kind == Kind::Q4);
        gemma4_head_shares(
            self.figures.vocabulary,
            gemma4_head_tile(
                muse,
                self.embedding.kind == Kind::Q6 && self.embedding.interleaves(),
            ),
            self.ranks,
        )
    }

    /// **Hands the engine its share of the split head** once its group connects ([`HeadSplit`]): refused where the
    /// share is not one of the head's shares.
    pub(crate) fn set_head_split(&mut self, split: HeadSplit) -> io::Result<()> {
        if !self
            .head_shares()
            .is_some_and(|shares| shares.contains(&split.rows))
            || split.own == 0
            || split.peers.is_empty()
            || split.peers.contains(&0)
        {
            return Err(refused(
                "a Gemma 4 rank's head share that is not one of its group's",
            ));
        }
        self.head_split = Some(split);
        Ok(())
    }

    /// **The exchange a split head's shares land behind**: the bank's one past the layers' ([`Self::exchange_layers`]),
    /// which the group state adds where the head splits.
    fn head_exchange(&self) -> usize {
        2 * self.exchange_layers()
    }

    pub(crate) fn exchange_layers(&self) -> usize {
        let layers = self.layers.len();
        if self.slicing.is_some() {
            layers + (layers + 1).div_ceil(2)
        } else {
            layers
        }
    }

    fn scratch(
        context: &NativeContext,
        figures: &Figures,
        width: usize,
        (lanes, rows): (usize, usize),
    ) -> io::Result<Scratch> {
        let [
            tokens,
            row_table,
            state,
            kept,
            normed,
            tile,
            query,
            query_normed,
            key_normed,
            value_normed,
            attended,
            projected,
            gate,
            up,
            inputs,
            kept_inputs,
            first,
            second,
            small,
            head,
            logits,
            chain_ids,
            second_tile,
        ] = {
            let mut at = 0;
            scratch_bytes(figures, width, lanes, rows).map(|bytes| {
                at += 1;
                if at - 1 == LOGITS_AT {
                    MemoryBuffer::allocate(
                        context,
                        (bytes as u64).next_multiple_of(4096),
                        MemoryKind::HostData,
                    )
                } else {
                    device(context, bytes)
                }
            })
        };
        Ok(Scratch {
            tokens: tokens?,
            row_table: row_table?,
            state: state?,
            kept: kept?,
            normed: normed?,
            tile: tile?,
            query: query?,
            query_normed: query_normed?,
            key_normed: key_normed?,
            value_normed: value_normed?,
            attended: attended?,
            projected: projected?,
            gate: gate?,
            up: up?,
            inputs: inputs?,
            kept_inputs: kept_inputs?,
            first: first?,
            second: second?,
            small: small?,
            head: head?,
            logits: logits?,
            chain_ids: chain_ids?,
            second_tile: second_tile?,
        })
    }

    /// The dispatches the card ran for this engine.
    #[cfg(test)]
    pub(crate) const fn dispatched(&self) -> u64 {
        self.runner.dispatched()
    }

    /// **Prints the device stamps and the host's split of the flushes since the last report** (`--diagnostics
    /// gpu-stamps`), headed by `phase`: one phase's profile.
    pub(crate) fn report_profile(&mut self, phase: &str) {
        self.runner.report_stamps(phase);
    }

    /// **The rows of the pool this model reads**: the caller lays out one key and one value arena a lane's slot
    /// ([`Self::lanes`]).
    pub(crate) const fn rows(&self) -> &KvRows {
        &self.rows
    }

    /// **The lanes the caller lays the pool out by** ([`gemma4_lanes`]): an arena a lane's slot, a table a lane.
    pub(crate) const fn lanes(&self) -> &KvLanes {
        &self.lanes
    }

    /// **The position promise** (the module's doc), before any effect: the pool laid out by [`Self::rows`], and every
    /// run's tokens inside the vocabulary, its first position at most what its seat holds and its last inside what the
    /// caller mapped.
    fn admit(&self, pool: &Gemma4PoolView, runs: &[Gemma4Run<'_>]) -> io::Result<()> {
        if pool.keys.len() != self.lanes.width()
            || pool.values.len() != self.lanes.width()
            || pool.row_bytes != (self.rows.row_elements() * if pool.codes { 1 } else { 2 }) as u64
            || (self.tiled_lanes.iter().any(|tiled| *tiled)
                && pool.tiles.len() != self.tiled_lanes.len())
            || (pool.codes
                && self
                    .layers
                    .iter()
                    .any(|layer| layer.attention.over_codes().is_none()))
        {
            return Err(refused(
                "a Gemma 4 pool not laid out by the model's key/value rows",
            ));
        }
        let lanes = self.lanes.lanes().len();
        // (a table block holds sixteen positions a slice)
        let table_block =
            super::chunk::KV_BLOCK_POSITIONS * self.slicing.map_or(1, |(_, slices)| slices);
        for (index, run) in runs.iter().enumerate() {
            if run.tables.len() != lanes {
                return Err(refused(
                    "a Gemma 4 run that does not name one table row a pool lane",
                ));
            }
            if (0..lanes).any(|lane| {
                // (a tiled lane's entries are sixteen positions each)
                let table_block = if self.tiled_lanes.get(lane).copied().unwrap_or(false) {
                    super::chunk::KV_BLOCK_POSITIONS
                } else {
                    table_block
                };
                let (start, end) = run.table_entries(lane, table_block);
                runs[..index].iter().any(|earlier| {
                    let (earlier_start, earlier_end) = earlier.table_entries(lane, table_block);
                    earlier_start < end && start < earlier_end
                })
            }) {
                return Err(refused(
                    "a Gemma 4 step names one seat twice: two runs' table rows overlap",
                ));
            }
            if run.tokens.is_empty() || run.first > run.held {
                return Err(caller_refused(
                    "a Gemma 4 run of no token, or starting past what its seat holds",
                ));
            }
            if run.first + run.tokens.len() > self.positions {
                return Err(caller_refused(
                    "a Gemma 4 run past the served window its angle tables hold",
                ));
            }
            if run.first + run.tokens.len() > run.mapped {
                return Err(caller_refused(
                    "a Gemma 4 run past its seat's mapped blocks: the position promise is not held",
                ));
            }
            if run
                .tokens
                .iter()
                .any(|token| *token as usize >= self.figures.vocabulary)
            {
                return Err(caller_refused("a Gemma 4 token past the vocabulary"));
            }
        }
        Ok(())
    }

    /// **One step of `runs`**: every run admitted (the position promise) before any dispatch, then its rows in waves of
    /// at most [`GEMMA4_WAVE_ROWS`]; answers each run's logits rows where it asks for them (every row's,
    /// one after another, for a verify run).
    ///
    /// # Errors
    /// A run the promise refuses (nothing runs: one seat named twice among them), or a dispatch the card refuses (the
    /// wave's queued dispatches are discarded; what earlier waves wrote lies past what the seats hold, so the caller,
    /// which advances no seat on an error, steps on as if the step never ran).
    pub(crate) fn step(
        &mut self,
        pool: &Gemma4PoolView,
        runs: &[Gemma4Run<'_>],
        staged: Option<&mut StagedReads<'_>>,
    ) -> io::Result<Vec<Option<Vec<f32>>>> {
        self.step_drawn(pool, runs, staged, &[])
            .map(|(rows, _)| rows)
    }

    /// **[`Self::step`] with each row read answered as `draws` says** (one entry a row read, in the step's order; none
    /// answers every row whole): a row picked on the card answers no logits, its pick comes back in the rows' order.
    ///
    /// # Errors
    /// [`Self::step`]'s, or draws that are not one a row read.
    pub(crate) fn step_drawn(
        &mut self,
        pool: &Gemma4PoolView,
        runs: &[Gemma4Run<'_>],
        staged: Option<&mut StagedReads<'_>>,
        draws: &[RowDraw],
    ) -> io::Result<StepAnswers> {
        // the drafter's seats of this step, taken whatever it answers
        let seats = self.take_run_seats();
        let firsts: Vec<usize> = runs.iter().map(|run| run.first).collect();
        self.capture_for(&seats, &firsts);
        let read: usize = runs
            .iter()
            .map(|run| match run.logits {
                RowsRead::Every => run.tokens.len(),
                RowsRead::Last => 1,
                RowsRead::None => 0,
            })
            .sum();
        if !draws.is_empty() && draws.len() != read {
            return Err(refused("a Gemma 4 step's draws are not one a row it reads"));
        }
        if !self.chained.is_empty() {
            return Err(refused(
                "a Gemma 4 step while a chained pass is on the card: its collect comes first",
            ));
        }
        if self.ranks > 1 {
            if self.group.is_none() {
                return Err(refused(RANK_ALONE_REFUSED));
            }
            if staged.is_some() {
                return Err(refused(GROUP_STAGED_REFUSED));
            }
        }
        self.admit(pool, runs)?;
        self.runner.stage(staged.is_some());
        let answered = self.waves(pool, runs, staged, draws, &seats);
        self.runner.stage(false);
        if let Ok((_, picked)) = &answered {
            self.expect_drafts(runs, &seats, draws, picked);
            if let Some(drafter) = self.dflash.as_mut() {
                drafter.note_steps(&seats, false);
                if seats.len() == runs.len() {
                    let rows: Vec<(usize, usize)> = seats
                        .iter()
                        .zip(runs)
                        .map(|(seat, run)| (*seat, run.tokens.len()))
                        .collect();
                    drafter.note_pass(&rows);
                }
            }
        }
        answered
    }

    /// **Queues a decode pass behind the chained passes on the card, and returns without waiting** (ABI 44 group 41;
    /// its sampled rows ABI 70's): `runs` are one token each, every row read and picked on the card by its own draw
    /// (`draws[i]`, greedy or sampled under its parameters), as [`Self::step_drawn`] steps them, with `sources[i]` the
    /// row of the pass before it whose pick (of either kind: both write the row's selection word) is run `i`'s token
    /// (`ChainIds` writes it on the card) or [`CHAIN_SOURCE_NONE`] for a run's own token. The same admission, the same
    /// wave and the same programs as the unchained step, so its picks are its bits; they are read by
    /// [`Self::complete_chained`].
    ///
    /// # Errors
    /// [`ChainRefused::Refused`] before anything reached the card (a lane still on the card is an ordinary wait, the
    /// admission's refusal, a source past the pass before it, a pass past one wave or a lane's records, an instrument
    /// that reads the rows), or [`ChainRefused::Failed`] when the submission failed.
    pub(crate) fn chained_submit(
        &mut self,
        pool: &Gemma4PoolView,
        runs: &[Gemma4Run<'_>],
        sources: &[u32],
        draws: &[RowDraw],
    ) -> Result<(), ChainRefused> {
        // the drafter's seats of this pass, taken whatever it answers
        let seats = self.take_run_seats();
        let firsts: Vec<usize> = runs.iter().map(|run| run.first).collect();
        self.capture_for(&seats, &firsts);
        let refuse = |kind: io::ErrorKind, reason: &str| {
            ChainRefused::Refused(io::Error::new(kind, reason.to_owned()))
        };
        if self.chained.len() == CHAIN_LANES {
            return Err(refuse(
                io::ErrorKind::ResourceBusy,
                "every chained lane holds a pass on the card",
            ));
        }
        if crate::diagnostics::on(crate::diagnostics::Instrument::LogitMargin) {
            return Err(refuse(
                io::ErrorKind::ResourceBusy,
                "the margin instrument reads every row a pass picks",
            ));
        }
        // **a seat that drafts takes no chained step** (ADR-0016 amendment of 2026-12-07): the host's gate would find its
        // step prepared and draft nothing after it
        if let Some(drafter) = self.dflash.as_ref()
            && let Some(reason) = seats
                .iter()
                .zip(runs)
                .find_map(|(seat, run)| drafter.chain_refusal(*seat, run.first, self.chained.len()))
        {
            return Err(refuse(io::ErrorKind::ResourceBusy, reason));
        }
        // **a rank's chained pass is its group's** (ABI 44 group 41): met and gated on every card through its lane's
        // page of the bank, so no pass of one rank chains alone, nor a group that chains none
        if self.ranks > 1 {
            let refusal = match self.group.as_ref() {
                None => Some(RANK_ALONE_REFUSED),
                Some(group) => group.chain_refusal(),
            };
            if let Some(reason) = refusal {
                return Err(refuse(io::ErrorKind::ResourceBusy, reason));
            }
        }
        if runs.is_empty()
            || runs.len() > CHAIN_ROWS.min(PICK_RECORDS).min(GEMMA4_HEAD_ROWS)
            || sources.len() != runs.len()
            || draws.len() != runs.len()
            || draws
                .iter()
                .any(|draw| matches!(draw, RowDraw::Row | RowDraw::Judged(..)))
            || runs
                .iter()
                .any(|run| run.tokens.len() != 1 || run.logits != RowsRead::Last)
        {
            return Err(refuse(
                io::ErrorKind::InvalidInput,
                "a chained Gemma 4 pass of one token a run, every row picked with no draft's token to judge, at most a \
                 selection page's rows",
            ));
        }
        let previous = self.chained.back().map_or(0, |pass| pass.draws.len());
        if sources
            .iter()
            .any(|source| *source != CHAIN_SOURCE_NONE && *source as usize >= previous)
        {
            return Err(refuse(
                io::ErrorKind::InvalidInput,
                "a chained row reads a row the pass before it does not have",
            ));
        }
        self.admit(pool, runs).map_err(ChainRefused::Refused)?;
        // the lane after the newest pass on the card, lane zero behind none
        let lane = self
            .chained
            .back()
            .map_or(0, |pass| (pass.lane + 1) % CHAIN_LANES);
        self.runner.open_lane(lane).map_err(ChainRefused::Refused)?;
        self.lane = lane;
        let paged = self.selection.set_page(lane);
        let rows: Vec<(usize, usize, u32)> = runs
            .iter()
            .enumerate()
            .map(|(index, run)| (index, run.first, run.tokens[0]))
            .collect();
        let deciding: Vec<(usize, usize)> = (0..rows.len()).map(|row| (row, row)).collect();
        let mut picked = Vec::new();
        let queued = paged.and_then(|()| {
            self.wave(
                pool,
                runs,
                &rows,
                &deciding,
                draws,
                &mut picked,
                None,
                Some(sources),
            )
        });
        self.lane = 0;
        let _ = self.selection.set_page(0);
        if let Err(error) = queued {
            // what was queued and never published is dropped: nothing of the pass reached the card, and no frame is
            // left for the next step
            self.discard_queued();
            self.frame = None;
            return Err(ChainRefused::Refused(error));
        }
        // a submission that fails may have reached the card: the ticket's failure
        self.runner.submit_lane().map_err(|error| {
            self.discard_queued();
            ChainRefused::Failed(error)
        })?;
        // each row's seat, where the drafter's capture of the pass is appended at its collect
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.note_steps(&seats, true);
            let rows: Vec<(usize, usize)> = seats.iter().map(|seat| (*seat, 1)).collect();
            drafter.note_pass(&rows);
        }
        let rows = if self.dflash.is_some() && seats.len() == runs.len() {
            seats
                .iter()
                .zip(runs)
                .map(|(seat, run)| (*seat, run.first))
                .collect()
        } else {
            Vec::new()
        };
        self.chained.push_back(ChainedPass {
            lane,
            draws: draws.to_vec(),
            started: std::time::Instant::now(),
            rows,
        });
        Ok(())
    }

    /// **The chained passes on the card** (ABI 44 group 41).
    pub(crate) fn chained_in_flight(&self) -> usize {
        self.chained.len()
    }

    /// **Whether the chained pass at `at` (zero the oldest) has completed**, without waiting; `true` where there is
    /// none.
    ///
    /// # Errors
    /// A signal that cannot be read.
    pub(crate) fn chained_done(&self, at: usize) -> io::Result<bool> {
        match self.chained.get(at) {
            Some(pass) => self.runner.lane_done(pass.lane),
            None => Ok(true),
        }
    }

    /// **Waits for the oldest chained pass and reads its picks** (ABI 44 group 41): one record a row of its draw's kind,
    /// in its runs' order, each held to its selection word as the unchained step holds it; and the time from its
    /// submission.
    /// A pass that failed fails every pass behind it (each is waited for, its picks dropped).
    ///
    /// # Errors
    /// No pass on the card, a wait that fails, or a record that does not name its word.
    pub(crate) fn complete_chained(&mut self) -> io::Result<(Vec<Picked>, std::time::Duration)> {
        let pass = self
            .chained
            .pop_front()
            .ok_or_else(|| io::Error::other("no chained Gemma 4 pass is on the card"))?;
        if let Err(error) = self.runner.wait_lane(pass.lane) {
            while let Some(behind) = self.chained.pop_front() {
                let _ = self.runner.wait_lane(behind.lane);
            }
            return Err(error);
        }
        let read = self.read_chained(&pass);
        let _ = self.selection.set_page(0);
        // the drafter's context after the pass's rows, from the pass's own lane's capture
        // (a drafter that fails its append leaves those seats drafting nothing; the pass's picks are the target's)
        if read.is_ok()
            && let Err(error) = self.append_chained(&pass.rows, pass.lane)
        {
            eprintln!("tenta-backend-amd gemma4_drafter_append_failed {error}");
            if let Some(drafter) = self.dflash.as_mut() {
                for (seat, _) in &pass.rows {
                    drafter.release(*seat);
                }
            }
        }
        read.map(|records| (records, pass.started.elapsed()))
    }

    /// The records of a completed chained `pass`, read from its lane's page.
    fn read_chained(&mut self, pass: &ChainedPass) -> io::Result<Vec<Picked>> {
        self.selection.set_page(pass.lane)?;
        let vocabulary = self.figures.vocabulary;
        let vocabulary_word = u32::try_from(vocabulary)
            .map_err(|_| io::Error::other("a vocabulary past what a pick can name"))?;
        let mut records = Vec::with_capacity(pass.draws.len());
        for (row, draw) in pass.draws.iter().enumerate() {
            let scanned = ScannedRow::new(&self.scratch.logits, row * vocabulary * 4, vocabulary);
            let token = self.selection.token(row, scanned)?;
            let (record, admitted, named) = match draw {
                RowDraw::Sampled(_) => {
                    let record = self.selection.sampled(row)?;
                    (
                        Picked::Sampled(record),
                        record.admit(vocabulary_word).is_ok(),
                        record.token,
                    )
                }
                _ => {
                    let record = self.selection.pick(row)?;
                    (
                        Picked::Greedy(record),
                        record.admit(vocabulary_word).is_ok(),
                        record.token,
                    )
                }
            };
            if !admitted || named != token {
                return Err(super::chunk::SelectionUnconfirmed::error(format!(
                    "chained row {row}'s pick record {record:?} does not admit or does not name the selection \
                     {token}, so the pass that produced it is not usable"
                )));
            }
            records.push(record);
        }
        Ok(records)
    }

    /// [`Self::step`]'s waves, each published as a staged pass where `staged` names the tier's reads (every row of the
    /// pool a load: a wave's attention reads the staged seat's blocks on the tier through the stage window, row by
    /// row, by the one rule of `kv_stage::stage_marks`).
    fn waves(
        &mut self,
        pool: &Gemma4PoolView,
        runs: &[Gemma4Run<'_>],
        mut staged: Option<&mut StagedReads<'_>>,
        draws: &[RowDraw],
        seats: &[usize],
    ) -> io::Result<StepAnswers> {
        let mut answers: Vec<Option<Vec<f32>>> = vec![None; runs.len()];
        let mut picked = Vec::new();
        let mut drawn = 0;
        // every row of the step: (run, position, token), in run order
        let rows: Vec<(usize, usize, u32)> = runs
            .iter()
            .enumerate()
            .flat_map(|(index, run)| {
                run.tokens
                    .iter()
                    .enumerate()
                    .map(move |(offset, token)| (index, run.first + offset, *token))
            })
            .collect();
        let (ends, may_stop) =
            self.wave_terms()
                .waves_of(runs, &rows, staged.is_some(), !draws.is_empty());
        // **a lone prompt wave cut at a layer's end** (ABI 80): the layers from where its cut left it, as many as fit the
        // budget; any other wave gives a cut up
        let cut = self.cut_segment(runs, may_stop);
        let mut begin = 0;
        for end in ends {
            let wave = &rows[begin..end];
            begin = end;
            let segment_began = std::time::Instant::now();
            self.segment = cut;
            // the wave's segments: each run's rows in it, read where they end the run and it asks for logits
            let mut segments: Vec<(usize, usize)> = Vec::new();
            for (run, ..) in wave {
                match segments.last_mut() {
                    Some((held, count)) if *held == *run => *count += 1,
                    _ => segments.push((*run, 1)),
                }
            }
            let mut start = 0;
            let read: Vec<(usize, RowsRead)> = segments
                .iter()
                .map(|(run, count)| {
                    let last = wave[start + count - 1].1;
                    start += count;
                    let ends = last + 1 == runs[*run].first + runs[*run].tokens.len();
                    let read = match runs[*run].logits {
                        RowsRead::Every => RowsRead::Every,
                        RowsRead::Last if ends => RowsRead::Last,
                        RowsRead::Last | RowsRead::None => RowsRead::None,
                    };
                    (*count, read)
                })
                .collect();
            let deciding: Vec<(usize, usize)> = rows_read(&read)
                .into_iter()
                .map(|(segment, row)| (segments[segment].0, row))
                .collect();
            let wave_draws: Vec<RowDraw> = if draws.is_empty() {
                vec![RowDraw::Row; deciding.len()]
            } else {
                draws
                    .get(drawn..drawn + deciding.len())
                    .ok_or_else(|| refused("a Gemma 4 step's draws are not one a row it reads"))?
                    .to_vec()
            };
            drawn += deciding.len();
            let logits = match self.wave(
                pool,
                runs,
                wave,
                &deciding,
                &wave_draws,
                &mut picked,
                staged.as_deref_mut(),
                None,
            ) {
                Ok(logits) => logits,
                Err(error) => {
                    // a wave that failed part way leaves no queued dispatch for the next step's flush, nor a frame
                    self.discard_queued();
                    self.frame = None;
                    self.segment = None;
                    self.segment_cut = false;
                    return Err(error);
                }
            };
            let deepest = runs.iter().map(|run| run.first + run.tokens.len()).max();
            let call = (wave.len(), deepest.unwrap_or_default());
            // (a wave under a budget that ran whole is timed too, over the layers that ran every row)
            if cut.is_none() && may_stop && self.prompt_cut.is_some() {
                let ran = self.whole_row_layers(0);
                self.layer_prices.told(call, ran, segment_began.elapsed());
            }
            if let Some((from, to)) = cut
                && std::mem::take(&mut self.segment_cut)
            {
                self.layer_prices
                    .told(call, to - from, segment_began.elapsed());
                let run = &runs[0];
                self.cut = Some(CutWave {
                    first: run.first,
                    tokens: run.tokens.to_vec(),
                    reads_last: matches!(run.logits, RowsRead::Last),
                    next: to,
                });
                return Err(prompt_pass_cut());
            }
            // the drafter's context after the wave's rows, on its own queue behind the wave's completion
            self.append_wave(wave, seats, 0)?;
            // (a verify run's rows, wave after wave, in its positions' order)
            for ((run, _), row) in deciding.iter().zip(logits) {
                if let Some(row) = row {
                    answers[*run].get_or_insert_with(Vec::new).extend(row);
                }
            }
        }
        Ok((answers, picked))
    }

    /// What this engine's next step is planned from.
    fn wave_terms(&self) -> WaveTerms {
        WaveTerms {
            mapped_rows: self.wave_rows,
            prompt_word: self.prompt_word,
            kept_rows: self.cut_capacity,
            ranks: self.ranks,
            drafter: self.dflash.is_some(),
            instrument: self.layer_rows.is_some(),
        }
    }

    /// **The layers a lone prompt wave runs before its cut** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut
    /// by its layers): where the step carries a cut budget ([`Self::prompt_cut`]) and may stop ([`WaveTerms::waves_of`]),
    /// the layers from where a cut of the same run left it (else the first) that fit the budget by
    /// [`LayerPrices::stop`](tenta_schedule::layer_prices::LayerPrices::stop); past the skip's layer (or at
    /// the last) the wave runs to its end. `None` runs every layer, as before. Any wave but the cut one's continuation
    /// gives the cut up. A cut moves no bit: the segments run the same layers over the same rows in the same order, the
    /// residual rows (and per-layer inputs) kept exactly across the waves between ([`Self::wave`]).
    fn cut_segment(&mut self, runs: &[Gemma4Run<'_>], may_stop: bool) -> Option<(usize, usize)> {
        // (a step with no budget, another seat's decode between a cut's segments, keeps the cut)
        let budget = self.prompt_cut?;
        let held = self.cut.take();
        let [run] = runs else {
            return None;
        };
        if !may_stop {
            return None;
        }
        let layers = self.layers.len();
        let from = held
            .filter(|cut| {
                cut.first == run.first
                    && cut.tokens == run.tokens
                    && cut.reads_last == matches!(run.logits, RowsRead::Last)
            })
            .map_or(0, |cut| cut.next);
        let call = (run.tokens.len(), run.first + run.tokens.len());
        let to = self.layer_prices.stop((from, layers), call, budget);
        let to = if to >= self.whole_row_layers(from) {
            layers
        } else {
            to
        };
        (from > 0 || to < layers).then_some((from, to))
    }

    /// The layer behind which a wave that stands at layer `from` runs no longer all its rows: the skip's, or the last.
    fn whole_row_layers(&self, from: usize) -> usize {
        match self.skip_from {
            Some(skip) if self.skip && skip > from => skip,
            _ => self.layers.len(),
        }
    }

    /// **Gives up the cut wave this engine holds** (ABI 80): its seat's next prompt step runs from the first layer.
    pub(crate) fn drop_cut(&mut self) {
        self.cut = None;
    }

    /// Whether this engine holds a cut wave (ABI 80), for the card tests.
    #[cfg(test)]
    pub(crate) const fn holds_cut(&self) -> bool {
        self.cut.is_some()
    }

    /// The entries (the seat's table row of each pool lane, the position) of `rows` (each row's run and position),
    /// written at the `half`'th half of the row table, one table a pool lane; answers each pool lane's segments.
    fn write_rows(
        &mut self,
        runs: &[Gemma4Run<'_>],
        rows: &[(usize, usize)],
        half: usize,
    ) -> io::Result<Vec<Vec<TiledRows>>> {
        (0..self.lanes.lanes().len())
            .map(|lane| {
                // (a lane cut by key heads writes every row of its own at its tiled entry, a sliced one its slice's)
                let slicing = self
                    .slicing
                    .filter(|_| !self.tiled_lanes.get(lane).copied().unwrap_or(false));
                let places: Vec<(u64, usize)> = rows
                    .iter()
                    .map(|(run, position)| (runs[*run].tables[lane], *position))
                    .collect();
                if !places.is_empty() {
                    // (a sliced card writes only its own slice's rows into its pool, each at its row among them)
                    let entries: Vec<u8> = places
                        .iter()
                        .flat_map(|(table, position)| match slicing {
                            None => gemma4_row_entry(*table, *position as u32),
                            Some((slice, slices)) => gemma4_slice_row_entry(
                                *table,
                                *position as u32,
                                (slice as u32, slices as u32),
                            ),
                        })
                        .collect();
                    let at = self.row_table_at(half, lane);
                    self.scratch.row_table.write(at, &entries)?;
                }
                Ok(segments_of(&places))
            })
            .collect()
    }

    /// **The byte offset of the `half`'th half of the row table of pool lane `pool_lane`** of the chained lane being
    /// queued.
    fn row_table_at(&self, half: usize, pool_lane: usize) -> usize {
        ((self.lane * 2 + half) * self.lanes.lanes().len() + pool_lane)
            * self.wave_rows
            * GEMMA4_ROW_ENTRY_BYTES
    }

    /// The resident angle table of a sliding or a full layer.
    fn angles(&self, sliding: bool) -> u64 {
        if sliding {
            self.angles.va()
        } else {
            self.angles.va() + (self.positions * 2 * self.figures.sliding_half * 4) as u64
        }
    }

    /// **Ends a wave**: a rank's last segment through its frame ([`GroupFrame::finish`], which publishes the wave
    /// whole, waits for it and meets every card), a whole card's wave by [`Self::flush`].
    ///
    /// The pass's slot copies end with it ([`Self::settle_staged`]).
    fn end_wave(&mut self, staged: Option<&mut StagedReads<'_>>) -> io::Result<()> {
        if let Err(error) = self.close_staged_unit() {
            self.discard_queued();
            return Err(error);
        }
        let Some(mut frame) = self.frame.take() else {
            let flushed = self.flush(staged);
            return self.settle_staged(flushed);
        };
        if staged.is_some() {
            self.discard_queued();
            return Err(refused(GROUP_STAGED_REFUSED));
        }
        let finished = frame.finish(self, &[]);
        self.settle_staged(finished)
    }

    /// **A layer's all-reduce of the partial a rank's product wrote** (exchange `exchange`) into `output`, `rows` rows
    /// of the hidden width; nothing on a whole card, whose product wrote `output` itself. The frame is taken out of the
    /// engine for the call, the engine being its road, and put back.
    fn all_reduce(&mut self, exchange: usize, output: u64, rows: usize) -> io::Result<()> {
        let Some(mut frame) = self.frame.take() else {
            return Ok(());
        };
        let parity = frame.next_parity();
        let reduced = frame.all_reduce(self, &mut Vec::new(), (exchange, parity), output, rows);
        self.frame = Some(frame);
        reduced
    }

    /// **A layer's exchange whose sum the next norm adds** (the pair scaling series of 2026-12-12): on a pair, this
    /// card's partial into the peer's slot and the exchange cut, the sum left to the norm that reads `output`
    /// ([`GroupFrame::exchange_for_fold`], [`Self::norm_input`]); elsewhere [`Self::all_reduce`].
    fn reduce_into_norm(
        &mut self,
        exchange: usize,
        output: u64,
        rows: usize,
        norm_reads_the_sum: bool,
    ) -> io::Result<()> {
        if !tenta_tensor_parallel::exchange::split_end(false, false, norm_reads_the_sum)
            .summed_in_norm
        {
            return self.all_reduce(exchange, output, rows);
        }
        if self.fold.is_some() {
            return Err(refused(
                "a Gemma 4 pair's fold left unread before the next exchange",
            ));
        }
        let Some(mut frame) = self.frame.take() else {
            return Ok(());
        };
        let parity = frame.next_parity();
        let folded = frame.exchange_for_fold(self, &mut Vec::new(), (exchange, parity), rows);
        self.frame = Some(frame);
        match folded? {
            Some((own, (received, forms))) => {
                self.fold = Some((output, own, received, forms));
                Ok(())
            }
            None => self.all_reduce(exchange, output, rows),
        }
    }

    /// **A norm's input**: `x`, or where `x` is the buffer a pair's folded exchange would have summed into
    /// ([`Self::reduce_into_norm`]), this card's partial with the received one and its forms, which the norm adds.
    fn norm_input(&mut self, x: u64) -> (u64, Option<super::group::frame::ReceivedPartial>) {
        match self.fold {
            Some((output, own, received, forms)) if output == x => {
                self.fold = None;
                (own, Some((received, forms)))
            }
            _ => (x, None),
        }
    }

    /// **A sliced layer's merge** (ADR-0049 amendment of 2026-12-12): this card's `records` (`[run][row][260]`, `rows`
    /// rows a run) of each peer's runs copied into that peer's slot, exchange `exchange` cut, then every slice's records
    /// of this card's runs folded in slice order into `attended` (`[row][run][256]` over this card's runs), the dense
    /// engine's grid merge over the prompt program's natural maxima.
    fn merge_slices(
        &mut self,
        exchange: usize,
        (records, attended): (u64, u64),
        (slice, runs): (usize, &[std::ops::Range<usize>]),
        rows: usize,
    ) -> io::Result<()> {
        let Some(mut frame) = self.frame.take() else {
            return Err(refused(
                "a sliced Gemma 4 layer's merge outside a group's wave",
            ));
        };
        let first_rank = self.slice_first;
        let record_rows = (rows * super::schedule::GRID_RECORD_BYTES) as u64;
        let at = |run: &std::ops::Range<usize>| records + run.start as u64 * record_rows;
        let sends: Vec<(usize, u64, usize)> = runs
            .iter()
            .enumerate()
            .filter(|(peer, run)| *peer != slice && !run.is_empty())
            .map(|(peer, run)| {
                (
                    first_rank + peer,
                    at(run),
                    run.len() * rows * super::schedule::GRID_RECORD_BYTES,
                )
            })
            .collect();
        let own = &runs[slice];
        let merged = frame.merge_slices(self, exchange, &sends, |map, parity| {
            let mut arguments = vec![(0, attended)];
            for (peer, run) in runs.iter().enumerate() {
                let source = if peer == slice {
                    at(run)
                } else {
                    map.slot_from[first_rank + peer][parity]
                };
                arguments.push((8 + 8 * peer, source));
            }
            arguments.extend([
                (0x48, runs.len() as u64),
                (0x4c, rows as u64),
                (0x50, own.len() as u64),
                (0x54, u64::from(std::f32::consts::LOG2_E.to_bits())),
            ]);
            Dispatch {
                program: Program::AttentionGridMerge,
                barrier: true,
                workgroups: (rows * own.len()) as u32,
                arguments,
            }
        });
        self.frame = Some(frame);
        merged
    }

    /// **Where a split product writes**: a rank's partial, which [`Self::all_reduce`] sums into `output`; `output` on a
    /// whole card.
    fn partial_or(&self, output: u64) -> u64 {
        self.frame.as_ref().map_or(output, |frame| frame.partial)
    }

    /// **Publishes the wave queued so far and waits for it**: as a staged pass where `staged` names the tier's reads.
    fn flush(&mut self, staged: Option<&mut StagedReads<'_>>) -> io::Result<()> {
        match staged {
            Some(staged) => staged.run(&mut self.runner),
            None => self.runner.flush(),
        }
    }

    /// **The words no pick of this model answers** (ABI 85), their list on this engine's card.
    pub(crate) fn set_suppressed(&mut self, words: Option<super::suppressed::SuppressedWords>) {
        self.suppressed = words;
    }

    fn push(&mut self, kernel: Gemma4Kernel, workgroups: u32, kernarg: &[u8]) -> io::Result<()> {
        if std::mem::take(&mut self.next_beside) {
            self.runner.push_beside(kernel, workgroups, kernarg)
        } else {
            self.runner.push(kernel, workgroups, kernarg)
        }
    }

    /// **Runs the next dispatch beside the one before it**: the caller vouches that it reads nothing that one writes
    /// and writes nothing it reads (two products of one tile, two norms of other buffers). The next barrier orders
    /// every reader behind both; what each computes, and so every bit, is its own.
    fn beside(&mut self) {
        self.next_beside = true;
    }

    /// **The engine's own memory, a range a buffer**: the scratch buffers, the constants, the angle tables, the
    /// attention's records and spread region, the FP8 prompt's operand, the weights.
    fn extents(&self) -> Vec<Range<u64>> {
        let scratch = &self.scratch;
        let mut held: Vec<Range<u64>> = [
            &scratch.tokens,
            &scratch.row_table,
            &scratch.state,
            &scratch.kept,
            &scratch.normed,
            &scratch.tile,
            &scratch.query,
            &scratch.query_normed,
            &scratch.key_normed,
            &scratch.value_normed,
            &scratch.attended,
            &scratch.projected,
            &scratch.gate,
            &scratch.up,
            &scratch.inputs,
            &scratch.kept_inputs,
            &scratch.first,
            &scratch.second,
            &scratch.small,
            &scratch.head,
            &scratch.logits,
            &scratch.chain_ids,
            &scratch.second_tile,
            &self.constants,
            &self.angles,
            &self.records,
            &self.spread,
        ]
        .into_iter()
        .chain(self.fp8_prompt.iter().flat_map(|fp8| {
            [Some(&fp8.codes), Some(&fp8.scales), Some(&fp8.maxima)]
                .into_iter()
                .chain([fp8.references.as_ref(), fp8.split.as_ref()])
                .flatten()
        }))
        .chain(
            self.muse
                .iter()
                .flat_map(|muse| [&muse.codes, &muse.scales, &muse.sums]),
        )
        .map(|buffer| buffer.va()..buffer.va() + buffer.size() as u64)
        .collect();
        held.push(self.weights.card..self.weights.card + self.weights.card_bytes);
        if let Some((table, bytes)) = self.weights.table {
            held.push(table..table + bytes);
        }
        held
    }

    /// **The packets published that acquired nothing, and every packet published** (`WhisperRunner`'s counts).
    #[cfg(test)]
    pub(crate) const fn acquires_skipped(&self) -> (u64, u64) {
        (self.runner.skipped_acquires(), self.runner.dispatched())
    }

    /// **States what the next dispatch reads and writes** (`WhisperRunner::access_next`): the engine's memory holding
    /// each nonzero address of `addresses` (the pool, which the engine does not own, as [`GEMMA4_POOL_RANGE`]).
    /// Nothing is stated where an address lies outside the engine's memory: the dispatch then acquires.
    fn state_next(&mut self, addresses: &Addresses, reads_pool: bool) {
        let whole = |list: &[u64]| list.iter().map(|va| Reach::Buffer(*va)).collect::<Vec<_>>();
        let Some(Access {
            mut reads,
            mut writes,
        }) = Extents::new(self.extents())
            .access(&whole(&addresses.reads), &whole(&addresses.writes))
        else {
            return;
        };
        if reads_pool {
            reads.push(GEMMA4_POOL_RANGE);
        }
        if addresses.pool {
            writes.push(GEMMA4_POOL_RANGE);
        }
        self.runner.access_next(Access::new(reads, writes));
    }

    /// **States an E4M3 quantization's dispatch of `tile`** ([`fp8_quantize`]): the maximum pass reads the tile and
    /// writes the maxima, the codes' pass reads both and writes the codes and the scales. Answers whether `dispatch`
    /// is one of them.
    fn state_quantization(
        &mut self,
        dispatch: &Dispatch,
        tile: u64,
        (maxima, codes, scales): (u64, u64, u64),
    ) -> bool {
        match dispatch.program {
            Program::MxActivationFp8Maximum => self.state_plain(&[tile], &[maxima]),
            Program::MxActivationFp8 => self.state_plain(&[tile, maxima], &[codes, scales]),
            _ => return false,
        }
        true
    }

    /// [`Self::state_next`] of a dispatch reading `reads` and writing `writes`, the pool neither.
    fn state_plain(&mut self, reads: &[u64], writes: &[u64]) {
        self.state_next(
            &Addresses {
                reads: reads.to_vec(),
                writes: writes.to_vec(),
                pool: false,
            },
            false,
        );
    }

    /// **`values` (rows of `k`) into the products' half-precision tile**: the dense engine's `PrefillHalf` over the
    /// pass's width ([`batch_width`]). The tile's rows past `rows` hold what lies past the values here, and an earlier
    /// tile's halves where a norm or a gate wrote the tile ([`NormArguments::tiling`], [`GeluArguments::tiling`] write
    /// only their rows); a product's rows from them are rows no one reads.
    fn tile(&mut self, values: u64, rows: usize, k: usize) -> io::Result<()> {
        self.tile_quantized = false;
        // (a fresh tile: no norm's codes are its own, whatever a failed wave left set)
        self.fp8_codes_written = false;
        self.fp8_codes_current = false;
        let width = batch_width(rows);
        let tile = self.scratch.tile.va();
        self.tile_at = tile;
        self.state_plain(&[values], &[tile]);
        self.dense(&Dispatch {
            program: Program::PrefillHalf,
            workgroups: sliced_workgroups(k, width),
            barrier: true,
            arguments: half_arguments(tile, values, k),
        })
    }

    /// **`out = plane · tile` of `rows` rows**: the dense engine's product of the plane's kind over the tile the last
    /// [`Self::tile`] wrote, dispatched over the pass's width ([`batch_width`]): a row's bits are one column of the
    /// same matrix steps whatever the width, and no width takes another definition (a single row is a sixteen-row
    /// tile's column). A one-row pass over a `Q4_0` plane names one token, so the table hands it the tile's program
    /// over token zero (`Q40GemmF16T1c`, the same matrix steps), and a one-row pass over the `Q6_K` head runs
    /// [`q6_tile_column`] (`Q6GemmF16T1c`, the same); an `F16` plane's single row is the tile's.
    ///
    /// **An MXFP4 plane reads its activations quantized** (AMD's Quark MXFP4 release, W4A4: dynamic MX FP4 a block of
    /// 32 under an even E8M0 scale, ties to even): the dense engine's `MxQuantizeHalf` over the tile's `rows` rows, in
    /// place, before the product; a product beside the one before it reads the tile that one's quantization left (the
    /// quantization of a quantized tile is the tile).
    fn product(&mut self, plane: Plane, out: u64, rows: usize) -> io::Result<()> {
        let folded = std::mem::take(&mut self.tile_quantized);
        let written = std::mem::take(&mut self.fp8_codes_written);
        let dense = plane.dense();
        let weights = self.plane_address(plane.offset);
        if let Some(tokens) = self.fp8_tokens(rows)
            && let Some(dispatches) = self.fp8_product(plane, weights, out, written, tokens)?
        {
            self.fp8_codes_current = true;
            let fp8 = self.fp8_prompt.as_ref().map(|fp8| {
                (
                    (fp8.maxima.va(), fp8.codes.va(), fp8.scales.va()),
                    fp8.references.as_ref().map_or(0, MemoryBuffer::va),
                    fp8.split.as_ref().map_or(0, MemoryBuffer::va),
                )
            });
            for mut dispatch in dispatches {
                if dispatch.program == Program::Q40W4a8T256 {
                    self.mirror_partial(&mut dispatch, out, rows);
                }
                // (the quantization reads the tile and writes the operand; the product reads the operand, its plane,
                // its references and its split counters, and writes its output and the counters)
                if let Some((operand, references, split)) = fp8
                    && !self.state_quantization(&dispatch, self.tile_at, operand)
                {
                    self.state_plain(
                        &[weights, operand.1, operand.2, references, split],
                        &[out, split],
                    );
                }
                if let Some(workgroups) = mxfp4_w4a8_rows(&dispatch) {
                    // the narrow planes' 112-row workgroups over the 128-row product's argument block
                    self.runner.name_next(|| {
                        format!("{:?}W4a8R112:{}x{}", plane.kind, plane.rows, plane.columns)
                    });
                    let (_, block) = dense_entry(&dispatch)?;
                    self.push(Gemma4Kernel::Mxfp4W4a8Rows, workgroups, &block)?;
                    continue;
                }
                if matches!(
                    dispatch.program,
                    Program::Mxfp4W4a8T256 | Program::Q40W4a8T256 | Program::MlxAffineQ4W4a8T256
                ) {
                    self.runner.name_next(|| {
                        format!("{:?}W4a8:{}x{}", plane.kind, plane.rows, plane.columns)
                    });
                }
                self.dense(&dispatch)?;
            }
            return Ok(());
        }
        self.fp8_codes_current = false;
        if plane.kind == Kind::Mxfp4 && !self.next_beside && !folded {
            let blocks = rows * plane.columns / 32;
            let tile = self.tile_at;
            self.state_next(
                &Addresses {
                    reads: vec![tile],
                    writes: vec![tile],
                    pool: false,
                },
                false,
            );
            self.dense(&Dispatch {
                program: Program::MxQuantizeHalf,
                barrier: true,
                workgroups: blocks.div_ceil(super::qwen::MX_QUANTIZE_THREADS) as u32,
                arguments: vec![
                    (0, tile),
                    (8, blocks as u64),
                    (12, (plane.columns / 32) as u64),
                    // the tile's layout, whatever its rows (Gemma's products read the tile at every width)
                    (16, 1),
                    (20, (plane.columns / 256) as u64),
                ],
            })?;
        }
        let column = if rows == 1 {
            q6_tile_column(dense, weights, out, self.tile_at).or_else(|| {
                // (an affine plane's column form: the micro tile's token zero, its bits)
                let Kind::Affine(layout) = dense.kind else {
                    return None;
                };
                Some(Dispatch {
                    program: super::affine::affine_tile_column(layout)?,
                    workgroups: (dense.rows / super::qwen::RESIDENT_ROW_GROUP) as u32,
                    barrier: true,
                    arguments: super::affine::affine_gemm_arguments(
                        out,
                        weights,
                        self.tile_at,
                        dense.rows,
                        dense.columns,
                        1,
                        layout,
                    ),
                })
            })
        } else {
            None
        };
        // (a product reads its plane and the tile, and writes its output)
        let product = Addresses {
            reads: vec![weights, self.tile_at],
            writes: vec![out],
            pool: false,
        };
        if let Some(mut dispatch) = column {
            self.runner
                .name_next(|| format!("{:?}:{}x{}", plane.kind, plane.rows, plane.columns));
            self.state_next(&product, false);
            self.mirror_partial(&mut dispatch, out, rows);
            return self.dense(&dispatch);
        }
        // (a one-row pass over a `Q4_0` plane takes the tile's column program, and over an affine plane its column form
        // above: each the bits its sixteen-token tile answers, where the affine products' single-token form reduces in
        // another order, `gemma4_affine_tiles_answer_one_bits`)
        let tokens = if rows == 1 && dense.kind == Kind::Q40 {
            1
        } else {
            batch_width(rows)
        };
        let mut dispatch = matrix_product(Product {
            plane: dense,
            weights,
            scales: 0,
            output: out,
            activation: self.tile_at,
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })?;
        // (a pass of 33 to 48 rows computes no padding past the forty-eighth, every row the wide tile's bits)
        narrow_to_live_rows(&mut dispatch, rows);
        self.widen(&mut dispatch, plane);
        self.runner
            .name_next(|| format!("{:?}:{}x{}", plane.kind, plane.rows, plane.columns));
        self.state_next(&product, false);
        self.mirror_partial(&mut dispatch, out, rows);
        self.dense(&dispatch)
    }

    /// **A `BF16` product's widening** ([`Self::bf16_widen`]): its scale word where the engine writes one; a narrowed
    /// half copy's product ([`Plane::narrowed`]) takes the scale it was narrowed at, written whatever it is (a zero
    /// word reads a file's own half values unscaled).
    fn widen(&self, dispatch: &mut Dispatch, plane: Plane) {
        let word = if plane.narrowed() {
            narrowing_scale(self.bf16_widen)
        } else if plane.kind == Kind::Bf16 {
            self.bf16_widen
        } else {
            0
        };
        if word != 0 {
            dispatch
                .arguments
                .push((super::product::BF16_SCALE_ARGUMENT, u64::from(word)));
        }
    }

    /// **This rank's rows of the tied head** ([`HeadSplit`]): the product of the head's rows `split.rows` over the tile
    /// the last [`Self::tile`] wrote, each of `rows` rows written at its place in a whole row of `split.own` (the
    /// tiled product told the vocabulary as its output stride, `schedule::tensor::with_output_stride`; a lone row's
    /// column program writes one row). The rows' programs and their order are the whole head's, so each logit is its bits.
    fn product_rows(
        &mut self,
        plane: Plane,
        split: &HeadSplit,
        rows: usize,
        vocabulary: usize,
    ) -> io::Result<()> {
        self.tile_quantized = false;
        self.fp8_codes_written = false;
        self.fp8_codes_current = false;
        let dense = plane.dense();
        let (start, length) = super::split::row_run(
            dense.rows,
            dense.columns,
            dense.block_bytes,
            split.rows.start,
            split.rows.len(),
        )?;
        let share = super::resident::Plane {
            offset: dense.offset + start as u64,
            rows: split.rows.len(),
            groups: split.rows.len() / 32,
            bytes: length,
            ..dense
        };
        let weights = self.plane_address(plane.offset) + start as u64;
        let out = split.own + (split.rows.start * 4) as u64;
        let mut dispatch = match (rows == 1)
            .then(|| q6_tile_column(share, weights, out, self.tile_at))
            .flatten()
        {
            Some(column) => column,
            None => super::schedule::tensor::with_output_stride(
                matrix_product(Product {
                    plane: share,
                    weights,
                    scales: 0,
                    output: out,
                    activation: self.tile_at,
                    tokens: batch_width(rows),
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })?,
                vocabulary,
            ),
        };
        narrow_to_live_rows(&mut dispatch, rows);
        self.widen(&mut dispatch, plane);
        self.runner
            .name_next(|| format!("{:?}Share:{}x{}", plane.kind, share.rows, plane.columns));
        self.state_next(
            &Addresses {
                reads: vec![weights, self.tile_at],
                writes: vec![split.own],
                pool: false,
            },
            false,
        );
        self.dense(&dispatch)
    }

    /// **This rank's rows of each of `rows` rows of logits into every peer's buffer** at the same place, then the head's
    /// exchange cut ([`HeadSplit`]): the dispatches after it run behind every peer's shares.
    fn send_head_share(
        &mut self,
        split: &HeadSplit,
        rows: usize,
        vocabulary: usize,
    ) -> io::Result<()> {
        let bytes = split.rows.len() * 4;
        let quads = bytes / COPY_QUAD_BYTES;
        let mut first = true;
        for peer in &split.peers {
            for row in 0..rows {
                let at = (row * vocabulary * 4 + split.rows.start * 4) as u64;
                if first {
                    self.state_plain(&[split.own], &[*peer]);
                }
                self.dense(&Dispatch {
                    program: Program::CopyFlat,
                    barrier: first,
                    workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                    arguments: vec![(0, peer + at), (8, split.own + at), (16, quads as u64)],
                })?;
                first = false;
            }
        }
        let exchange = self.head_exchange();
        let Some(mut frame) = self.frame.take() else {
            return Err(refused("a Gemma 4 split head with no group frame"));
        };
        let cut = frame.cut_beside_slots(self, &mut Vec::new(), exchange);
        self.frame = Some(frame);
        cut
    }

    /// **A rank's partial written into the peer's slot by the product that writes it** (the pair scaling series of
    /// 2026-12-12, the mixed engine's road): where `out` is this card's partial of a pair and the product's program
    /// mirrors ([`super::schedule::tensor::mirrors`]), its `rows` rows go to the peer's slot of the next all-reduce as
    /// they go to `out`, `f32` or BF16 as the exchange travels, and the all-reduce copies nothing. The bits are the
    /// copy's: the same values, rounded by the same rule under BF16.
    fn mirror_partial(&mut self, dispatch: &mut Dispatch, out: u64, rows: usize) {
        let Some(frame) = self.frame.as_mut() else {
            return;
        };
        let Some((peer, bf16)) = frame.mirror_slot().filter(|_| out == frame.partial) else {
            return;
        };
        if super::schedule::tensor::mirror_partial(
            std::slice::from_mut(dispatch),
            out,
            peer,
            rows,
            None,
            bf16,
        )
        .is_some()
        {
            frame.note_mirrored();
        }
    }

    /// **Whether the product of `plane` over `rows` rows reads its tile MXFP4-quantized**: an MXFP4 plane off the FP8
    /// prompt products ([`Self::product`]'s `MxQuantizeHalf`). A tile's writer (the norm, the GELU gate) then folds the
    /// quantization in (`quantizing_tile`, the same instructions over the same halves, bit for bit), saving a
    /// dispatch a product: three of a layer's four of a one-row decode step (the attention writes the output
    /// product's tile).
    fn quantizes_tile(&self, plane: Plane, rows: usize) -> bool {
        plane.kind == Kind::Mxfp4 && self.fp8_tokens(rows).is_none()
    }

    /// **The tokens a prompt wave of `rows` rows runs the FP8 prompt products over**, `None` where it runs the exact
    /// ones: a piece past 128 rows over the 256-token tile ([`batch_width`]), a lone prompt's wide wave over its
    /// [`GEMMA4_WIDE_WAVE_ROWS`] (two whole pieces, [`wave_ends`]), on an engine whose prompt word runs them.
    fn fp8_tokens(&self, rows: usize) -> Option<usize> {
        if !self.prompt_word || self.fp8_prompt.is_none() {
            return None;
        }
        match batch_width(rows) {
            GEMMA4_FP8_PROMPT_TOKENS => Some(GEMMA4_FP8_PROMPT_TOKENS),
            GEMMA4_WIDE_WAVE_ROWS if rows == GEMMA4_WIDE_WAVE_ROWS && self.wave_rows >= rows => {
                Some(GEMMA4_WIDE_WAVE_ROWS)
            }
            _ => None,
        }
    }

    /// **A prompt wave's product of `plane` (at `weights`) into `out` on the FP8 prompt products** (ADR-0016 amendment of
    /// 2026-12-07), `None` where the model's precision names the exact prompt or the plane has no FP8 product: the
    /// tile's E4M3 quantization under a token's scale (its two halves; a product beside the one before it reads the codes
    /// that one's quantization wrote), then the eight-bit product. The tile stays in half precision: no MX rounding runs.
    fn fp8_product(
        &self,
        plane: Plane,
        weights: u64,
        out: u64,
        written: bool,
        tokens: usize,
    ) -> io::Result<Option<Vec<Dispatch>>> {
        let Some(fp8) = &self.fp8_prompt else {
            return Ok(None);
        };
        let product = match plane.kind {
            Kind::Mxfp4 => {
                let references = fp8.references_of(weights).ok_or_else(|| {
                    refused("an MXFP4 plane of Gemma 4 with no references written")
                })?;
                let half = Fp8Prompt::half(plane, weights, out, self.tile_at, tokens)?;
                super::product::w4a8_product(&half, fp8.codes.va(), fp8.scales.va(), references)
                    .ok_or_else(|| {
                        refused(
                            "an MXFP4 plane of Gemma 4 whose rows the W4A8 product does not tile",
                        )
                    })?
            }
            Kind::Q40 | Kind::Affine(_) => {
                match Fp8Prompt::q4_0(plane, weights, out, fp8, tokens) {
                    Some(dispatch) => dispatch,
                    None => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        let mut dispatches = Vec::with_capacity(3);
        if !(self.next_beside && self.fp8_codes_current) && !written {
            dispatches.extend(fp8_quantize(
                self.tile_at,
                (fp8.maxima.va(), fp8.codes.va(), fp8.scales.va()),
                plane.columns,
                tokens,
            ));
        }
        dispatches.push(product);
        Ok(Some(dispatches))
    }

    /// **A prompt wave's feed-forward up to the down product's operand on the FP8 prompt products in four dispatches**
    /// ([`fused_feed_forward`]), where its gate, up and down planes are MXFP4: the gated maxima cleared (beside the
    /// dispatch before, which neither reads nor writes them), the tile's E4M3 quantization, the gated product and
    /// `HalfFp8`; the down product then reads the codes as written. Answers whether it ran (the separate products and
    /// the GELU gate otherwise).
    fn fused_feed_forward(
        &mut self,
        (gate, up, down): (Plane, Plane, Plane),
        rows: usize,
    ) -> io::Result<bool> {
        let Some(fp8) = &self.fp8_prompt else {
            return Ok(false);
        };
        let Some(tokens) = self.fp8_tokens(rows) else {
            return Ok(false);
        };
        if down.kind != Kind::Mxfp4 || down.columns != gate.rows {
            return Ok(false);
        }
        let card = self.weights.card;
        let (gate_weights, up_weights) = (card + gate.offset, card + up.offset);
        let (Some(gate_references), Some(up_references)) = (
            fp8.references_of(gate_weights),
            fp8.references_of(up_weights),
        ) else {
            return Ok(false);
        };
        // (the gated maxima of the buffers' widest wave, a word a token, and the zeros past them)
        let gated = fp8.maxima.va() + gated_maxima_at(fp8.tokens) as u64;
        let zeros = gated + (fp8.tokens * 4) as u64;
        let tile = self.scratch.tile.va();
        let Some([glu, quantize]) = fused_feed_forward(
            (gate.dense(), gate_weights, gate_references),
            (up.dense(), up_weights, up_references),
            tile,
            (fp8.codes.va(), fp8.scales.va()),
            gated,
            tokens,
        ) else {
            return Ok(false);
        };
        // (the norm before wrote the operand where it quantized its tile: [`Self::norm_codes`])
        let operand = if self.fp8_codes_written {
            Vec::new()
        } else {
            fp8_quantize(
                tile,
                (fp8.maxima.va(), fp8.codes.va(), fp8.scales.va()),
                gate.columns,
                tokens,
            )
            .to_vec()
        };
        let clear =
            ScaleAddArguments::new(gated, zeros, None, tokens as u64, 1.0).map_err(argument)?;
        self.beside();
        self.push(Gemma4Kernel::ScaleAdd, clear.workgroups(), &clear.kernarg())?;
        for dispatch in &operand {
            self.dense(dispatch)?;
        }
        self.runner
            .name_next(|| format!("Mxfp4W4a8Geglu:{}x{}", gate.rows, gate.columns));
        self.dense(&glu)?;
        self.dense(&quantize)?;
        self.tile_quantized = false;
        self.fp8_codes_current = false;
        self.fp8_codes_written = true;
        Ok(true)
    }

    /// **What this engine's prompt pass computes** (the effective plan's prompt part): the FP8 prompt products where
    /// the load cut them, the exact path otherwise.
    pub(crate) fn prompt_outcome(&self) -> super::precision::Outcome {
        if self.fp8_prompt.is_some() {
            super::precision::Outcome::Fp8
        } else {
            super::precision::Outcome::Exact
        }
    }

    /// **Whether a prompt wave's full layers walk on the eight-bit products** (ADR-0016 amendment of 2026-12-10): the FP8
    /// prompt mode over the FP8 cache (`codes`, the pool's) and a layer whose program over it is the 31B's shared walk
    /// ([`attention_for_wave`]).
    pub(crate) fn eight_bit_attention(&self, codes: bool) -> bool {
        self.fp8_prompt.is_some()
            && codes
            && self.layers.iter().any(|layer| {
                matches!(
                    layer.attention.over_codes(),
                    Some(Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8)
                )
            })
    }

    /// One of the dense engine's dispatches on Gemma's runner ([`dense_entry`]).
    fn dense(&mut self, dispatch: &Dispatch) -> io::Result<()> {
        let (kernel, block) = dense_entry(dispatch)?;
        self.push(kernel, dispatch.workgroups, &block)
    }

    /// `out = norm(x) · w` (or added into `out`, then scaled) over `segments` of `width`.
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &mut self,
        out: u64,
        x: u64,
        weight: Option<u64>,
        segments: usize,
        width: usize,
        add: bool,
        scale: Option<u64>,
    ) -> io::Result<()> {
        let (x, fold) = self.norm_input(x);
        let mut args = NormArguments::new(
            out,
            x,
            weight.map(|offset| self.constants.va() + offset),
            segments as u64,
            width as u64,
            self.figures.epsilon,
        )
        .and_then(|args| folded(args, fold))
        .map_err(argument)?;
        if add {
            args = args.adding();
        }
        if let Some(offset) = scale {
            args = args.scaled_by(self.constants.va() + offset);
        }
        self.state_next(&args.addresses(), false);
        self.push(args.kernel(), args.workgroups(), &args.kernarg())
    }

    /// [`Self::norm`] over `rows` rows of the hidden width that also writes the products' tile of what it stores
    /// (the [`Self::tile`] of `out` in the same dispatch, bit for bit).
    #[allow(clippy::too_many_arguments)]
    fn norm_tiled(
        &mut self,
        out: u64,
        x: u64,
        weight: u64,
        rows: usize,
        add: bool,
        scale: Option<u64>,
        reader: Plane,
    ) -> io::Result<()> {
        let quantized = self.quantizes_tile(reader, rows);
        let (x, fold) = self.norm_input(x);
        let mut args = NormArguments::new(
            out,
            x,
            Some(self.constants.va() + weight),
            rows as u64,
            self.figures.hidden as u64,
            self.figures.epsilon,
        )
        .and_then(|args| folded(args, fold))
        .and_then(|args| args.tiling(self.scratch.tile.va()))
        .map_err(argument)?;
        self.tile_at = self.scratch.tile.va();
        if add {
            args = args.adding();
        }
        if let Some(offset) = scale {
            args = args.scaled_by(self.constants.va() + offset);
        }
        if quantized {
            args = args.quantizing_tile().map_err(argument)?;
        }
        let (args, codes) = self.norm_codes(args, reader, rows)?;
        self.state_next(&args.addresses(), false);
        self.push(args.kernel(), args.workgroups(), &args.kernarg())?;
        self.tile_quantized = quantized;
        self.fp8_codes_written = codes;
        Ok(())
    }

    /// **A tiling norm's arguments with the FP8 prompt products' operand written by the same dispatch** where the
    /// product of `reader` over `rows` rows takes the eight-bit road (the codes and token scales `fp8_quantize` would
    /// write from the tile next, bit for bit: `the_norm_writes_the_fp8_operand_the_quantization_writes`), and whether
    /// it does: the next product (or the fused feed-forward) then runs no quantization.
    fn norm_codes(
        &self,
        args: NormArguments,
        reader: Plane,
        rows: usize,
    ) -> io::Result<(NormArguments, bool)> {
        let Some(fp8) = &self.fp8_prompt else {
            return Ok((args, false));
        };
        if self.fp8_tokens(rows).is_none()
            || !(reader.kind == Kind::Mxfp4 || fp8_prompt_program(reader.kind).is_some())
        {
            return Ok((args, false));
        }
        let args = args
            .quantizing_codes(fp8.codes.va(), fp8.scales.va())
            .map_err(argument)?;
        Ok((args, true))
    }

    fn scale_add(
        &mut self,
        out: u64,
        x: u64,
        y: Option<u64>,
        count: usize,
        scale: f32,
    ) -> io::Result<()> {
        let args = ScaleAddArguments::new(out, x, y, count as u64, scale).map_err(argument)?;
        self.state_plain(&[x, y.unwrap_or(0)], &[out]);
        self.push(Gemma4Kernel::ScaleAdd, args.workgroups(), &args.kernarg())
    }

    /// Row `from` of rows of `width` at `source` copied to row `to` of `target` (a scaled sum by one: every bit kept).
    fn copy_row(
        &mut self,
        target: u64,
        to: usize,
        source: u64,
        from: usize,
        width: usize,
    ) -> io::Result<()> {
        let bytes = (width * 4) as u64;
        self.scale_add(
            target + to as u64 * bytes,
            source + from as u64 * bytes,
            None,
            width,
            1.0,
        )
    }

    /// **Hands the wave's layer rows to `gemma4_layers::record`** once the wave ran (`--diagnostics gemma4-layers`;
    /// nothing where the wave read none).
    fn record_layer_rows(&mut self, runs: usize) -> io::Result<()> {
        let Some((_, read)) = &mut self.layer_rows else {
            return Ok(());
        };
        let Some(read) = read.take() else {
            return Ok(());
        };
        let (layers, hidden) = (self.layers.len(), self.figures.hidden);
        let values = layers * tenta_execution_artifact::gemma4_layers::STAGES * runs * hidden;
        let rows = read.buffer.read_f32(0, values)?;
        tenta_execution_artifact::gemma4_layers::record("amd", (layers, runs, hidden), &rows);
        Ok(())
    }

    /// **Copies each answered run's row of `source` after `stage` of layer `ordinal`** into the wave's layer rows
    /// (`--diagnostics gemma4-layers`; nothing where the wave reads none): the same exact copy as the skip's.
    fn read_stage(&mut self, ordinal: usize, stage: usize, source: u64) -> io::Result<()> {
        let Some((_, Some(read))) = &self.layer_rows else {
            return Ok(());
        };
        let (target, rows) = (read.buffer.va(), read.rows.clone());
        let stages = tenta_execution_artifact::gemma4_layers::STAGES;
        for (run, row) in rows.iter().enumerate() {
            let to = (ordinal * stages + stage) * rows.len() + run;
            self.copy_row(target, to, source, *row, self.figures.hidden)?;
        }
        Ok(())
    }

    /// **One wave**: its rows through every layer, answering the rows `deciding` names (each its run and its index in
    /// the wave), in that order, each as `draws` says: its logits, or `None` where it was picked on the card (the pick
    /// pushed to `picked`).
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn wave(
        &mut self,
        pool: &Gemma4PoolView,
        runs: &[Gemma4Run<'_>],
        wave: &[(usize, usize, u32)],
        deciding: &[(usize, usize)],
        draws: &[RowDraw],
        picked: &mut Vec<Picked>,
        staged: Option<&mut StagedReads<'_>>,
        chain: Option<&[u32]>,
    ) -> io::Result<Vec<Option<Vec<f32>>>> {
        let count = wave.len();
        // **a rank's wave is its group's** (ADR-0049 amendment of 2026-12-06): its frame met before its first dispatch
        // and its wave opened, so no dispatch before the first mark runs ungated
        if self.ranks > 1 {
            let frame = self
                .group
                .as_mut()
                .ok_or_else(|| refused(RANK_ALONE_REFUSED))?
                .frame(count, chain.map(|_| self.lane))?;
            self.runner.open_group()?;
            self.frame = Some(frame);
            self.fold = None;
        }
        let figures = self.figures.clone();
        let (hidden, per_layer) = (figures.hidden, figures.per_layer);
        let width = self.layers.len() * per_layer;
        // **the layers this wave runs** (ABI 80): every one, or a cut wave's segment
        let (from, to) = self.segment.take().unwrap_or((0, self.layers.len()));
        let tokens: Vec<u32> = wave.iter().map(|(.., token)| *token).collect();
        // **a chained pass's ids are its lane's** (ABI 44 group 41): the host's given ids and every row's source,
        // and `ChainIds` in front of the pass writes the rows that read the pass before it, from that pass's page, and
        // arms this pass's page on the card (the host never arms a page a pass on the card may still read)
        let token_ids = match chain {
            Some(sources) => {
                let at = self.lane * CHAIN_IDS_LANE_BYTES;
                let mut area = words(&tokens, u32::to_le_bytes);
                area.resize(CHAIN_ROWS * 4, 0);
                area.extend(words(sources, u32::to_le_bytes));
                self.scratch.chain_ids.write(at, &area)?;
                let ids = self.scratch.chain_ids.va() + at as u64;
                let lanes = |lane: usize| self.selection.page_va(lane);
                let dispatch = chain_ids_dispatch(
                    ids,
                    ids + (CHAIN_ROWS * 4) as u64,
                    lanes((self.lane + 1) % CHAIN_LANES),
                    lanes(self.lane),
                    count,
                    count,
                    figures.vocabulary,
                );
                self.dense(&dispatch)?;
                ids
            }
            None => {
                self.scratch
                    .tokens
                    .write(0, &words(&tokens, u32::to_le_bytes))?;
                self.scratch.tokens.va()
            }
        };
        let places: Vec<(usize, usize)> = wave
            .iter()
            .map(|(run, position, _)| (*run, *position))
            .collect();
        let wave_segments = self.write_rows(runs, &places, 0)?;
        let kept_places: Vec<(usize, usize)> =
            deciding.iter().map(|(_, row)| places[*row]).collect();
        let kept_segments = self.write_rows(runs, &kept_places, 1)?;
        self.segments = [wave_segments, kept_segments];
        let s = |buffer: &MemoryBuffer| buffer.va();
        let (state, normed) = (s(&self.scratch.state), s(&self.scratch.normed));
        let inputs = s(&self.scratch.inputs);
        if from > 0 {
            // **a cut wave goes on** (ABI 80): its residual rows and per-layer inputs as its last segment kept them, the
            // tile written again by the layer's own norm (no layer before it chained into it)
            let kept = self.cut_rows.va();
            self.scale_add(state, kept, None, count * hidden, 1.0)?;
            if width > 0 {
                let at = kept + (self.cut_capacity * hidden * 4) as u64;
                self.scale_add(inputs, at, None, count * width, 1.0)?;
            }
            self.tile_at = self.scratch.tile.va();
            self.tile_quantized = false;
            self.fp8_codes_written = false;
            self.fp8_codes_current = false;
        }
        // the word table times the embedding scale: a `BF16` table (AMD's Quark release) widened by the dense engine's
        // gather, then scaled in place
        // **Muse Glimmer's word table** (`Q4_K`, the dense engine's row-major gather), then `h = rms(e)` with no gain and
        // the first layer's `x = rms(h) · w_attn` by one norm
        let muse_embedded = from == 0 && self.muse.is_some();
        if muse_embedded {
            if tokens
                .iter()
                .any(|token| *token as usize >= figures.vocabulary)
            {
                return Err(invalid("a Muse Glimmer token past its table"));
            }
            self.state_plain(&[self.weights.card, token_ids], &[state]);
            self.dense(&Dispatch {
                program: Program::EmbedGatherQ4,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: super::qwen::embed_arguments(
                    state,
                    self.weights.card + self.embedding.offset,
                    token_ids,
                    hidden,
                    self.embedding.row_bytes() as usize,
                ),
            })?;
            let first = self
                .layers
                .get(from)
                .map(|layer| layer.attention_norm)
                .ok_or_else(|| invalid("a Muse Glimmer model of no layer"))?;
            self.muse_norm(
                (state, state, None),
                count,
                (false, figures.epsilon),
                Some(first),
            )?;
        } else if from == 0 && self.embedding.kind == Kind::Bf16 {
            if tokens
                .iter()
                .any(|token| *token as usize >= figures.vocabulary)
            {
                return Err(invalid("a Gemma 4 token past its table"));
            }
            self.dense(&Dispatch {
                program: Program::EmbedGatherBf16,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: super::qwen::embed_arguments(
                    state,
                    self.weights.card + self.embedding.offset,
                    token_ids,
                    hidden,
                    self.embedding.row_bytes() as usize,
                ),
            })?;
            self.scale_add(
                state,
                state,
                None,
                tokens.len() * hidden,
                figures.embedding_scale,
            )?;
        } else if from == 0
            && let Kind::Affine(layout) = self.embedding.kind
        {
            // an MLX release's affine word table (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11): the dense engine's affine gather
            // (`fma(s, q, b)` in `f32`, the products' reading), then the embedding scale in place
            if tokens
                .iter()
                .any(|token| *token as usize >= figures.vocabulary)
            {
                return Err(invalid("a Gemma 4 token past its table"));
            }
            self.state_plain(&[self.weights.card, token_ids], &[state]);
            self.dense(&Dispatch {
                program: Program::MlxAffineGather,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: super::affine::affine_gather_arguments(
                    state,
                    self.weights.card + self.embedding.offset,
                    token_ids,
                    hidden,
                    layout,
                ),
            })?;
            self.scale_add(
                state,
                state,
                None,
                tokens.len() * hidden,
                figures.embedding_scale,
            )?;
        } else if from == 0 {
            let args = GatherArguments::new(
                state,
                self.weights.card + self.embedding.offset,
                token_ids,
                &tokens,
                figures.vocabulary as u64,
                hidden as u64,
                figures.embedding_scale,
            )
            .and_then(|args| {
                if self.embedding.interleaves() {
                    args.interleaved()
                } else {
                    Ok(args)
                }
            })
            .map_err(argument)?;
            self.state_plain(&[self.weights.card, token_ids], &[state]);
            self.push(Gemma4Kernel::Gather, args.workgroups(), &args.kernarg())?;
        }
        // the per-layer inputs, where the model has them (a cut wave's own, kept)
        if let Some(per_layer_input) = self.per_layer_input.filter(|_| from == 0) {
            let scales = PerLayerScales::of(hidden, per_layer);
            let (first, second) = (s(&self.scratch.first), s(&self.scratch.second));
            self.tile(state, count, hidden)?;
            self.product(per_layer_input.projection, first, count)?;
            self.scale_add(second, first, None, count * width, scales.projection)?;
            self.norm(
                first,
                second,
                Some(per_layer_input.projection_norm),
                count * self.layers.len(),
                per_layer,
                false,
                None,
            )?;
            let args = GatherArguments::new(
                second,
                per_layer_input.table_at,
                token_ids,
                &tokens,
                figures.vocabulary as u64,
                width as u64,
                scales.table,
            )
            .map_err(argument)?;
            self.state_plain(&[per_layer_input.table_at, token_ids], &[second]);
            self.push(Gemma4Kernel::Gather, args.workgroups(), &args.kernarg())?;
            self.scale_add(inputs, first, Some(second), count * width, scales.sum)?;
        }
        // `--diagnostics gemma4-layers`: a wave that answers logits (not a chained pass, a staged one or a verify run's)
        // reads its answered rows after each layer's stages into host memory
        let reading = chain.is_none()
            && staged.is_none()
            && !deciding.is_empty()
            && runs
                .iter()
                .all(|run| !matches!(run.logits, RowsRead::Every));
        if let Some((context, read)) = &mut self.layer_rows {
            *read = None;
            if reading {
                let bytes = self.layers.len()
                    * tenta_execution_artifact::gemma4_layers::STAGES
                    * deciding.len()
                    * hidden
                    * 4;
                *read = Some(LayerRows {
                    buffer: MemoryBuffer::allocate(
                        context,
                        (bytes as u64).next_multiple_of(4096),
                        MemoryKind::HostData,
                    )?,
                    rows: deciding.iter().map(|(_, row)| *row).collect(),
                });
            }
        }
        // the rows the wave holds: every row, until the skip keeps the rows read
        let (mut state, mut inputs, mut rows, mut half) = (state, inputs, count, 0_usize);
        let mut stopped = false;
        let mut cut = false;
        let mut chained_in = muse_embedded;
        for ordinal in from..to {
            if Some(ordinal) == self.skip_from && self.skip {
                if deciding.is_empty() {
                    stopped = true;
                    break;
                }
                let (kept, kept_inputs) = (s(&self.scratch.kept), s(&self.scratch.kept_inputs));
                for (to, (_, row)) in deciding.iter().enumerate() {
                    self.copy_row(kept, to, state, *row, hidden)?;
                    if width > 0 {
                        self.copy_row(kept_inputs, to, inputs, *row, width)?;
                    }
                }
                (state, inputs, rows, half, cut) = (kept, kept_inputs, deciding.len(), 1, true);
                if let Some((_, Some(read))) = &mut self.layer_rows {
                    read.rows = (0..deciding.len()).collect();
                }
            }
            // the next layer's attention norm chained into this layer's end, where the next layer runs on the
            // same rows (not across the skip's cut)
            let next = ordinal + 1;
            let chained = next < to && !(Some(next) == self.skip_from && self.skip);
            let chain =
                chained.then(|| (self.layers[next].attention_norm, self.layers[next].query));
            self.layer(pool, ordinal, state, inputs, rows, half, chained_in, chain)?;
            self.capture_layer(ordinal, state, rows)?;
            chained_in = chained;
        }
        // **a cut at this segment's end** (ABI 80): the residual rows and per-layer inputs kept for the next segment, the
        // segment published and waited for; nothing of the wave is answered
        if to < self.layers.len() && !stopped {
            let kept = self.cut_rows.va();
            self.scale_add(kept, state, None, count * hidden, 1.0)?;
            if width > 0 {
                let at = kept + (self.cut_capacity * hidden * 4) as u64;
                self.scale_add(at, inputs, None, count * width, 1.0)?;
            }
            self.end_wave(staged)?;
            self.segment_cut = true;
            return Ok(Vec::new());
        }
        #[cfg(test)]
        match self.fail_after_waves {
            Some(0) => {
                self.fail_after_waves = None;
                return Err(io::Error::other("the test fault, its wave queued"));
            }
            Some(more) => self.fail_after_waves = Some(more - 1),
            None => {}
        }
        if stopped || deciding.is_empty() {
            self.end_wave(staged)?;
            return Ok(Vec::new());
        }
        // **a chained rank's exchanges are made even here**, behind the last layer (a sliced layer's merge cuts one more, so
        // a pass may cut an odd count of them): one segment ends without an exchange's copies, at `3L`, the bank's last.
        // Not behind the picks: the pass's last segment would hold no dispatch
        if chain.is_some()
            && self.slicing.is_some()
            && let Some(mut frame) = self.frame.take()
        {
            let even = frame.even_cuts(self, 3 * self.layers.len());
            self.frame = Some(frame);
            even?;
        }
        if !cut {
            let kept = s(&self.scratch.kept);
            for (to, (_, row)) in deciding.iter().enumerate() {
                self.copy_row(kept, to, state, *row, hidden)?;
            }
            state = kept;
        }
        // the final norm and the tied head (Muse Glimmer's: its own, scaled)
        let read = deciding.len();
        let vocabulary = figures.vocabulary;
        let muse_head = self
            .muse
            .as_ref()
            .map(|muse| (muse.head, muse.figures.logit_scale));
        let head = if let Some((plane, logit_scale)) = muse_head {
            self.muse_norm(
                (normed, state, Some(self.output_norm)),
                read,
                (false, figures.epsilon),
                None,
            )?;
            self.muse_activations(normed, (read, hidden), true)?;
            // **a split head** ([`HeadSplit`]): this rank's rows of every row read into its buffer of whole rows and every
            // peer's, the exchange cut; the eight-bit direct product's only, a wider pass or the exact road whole
            let split = self.head_split.clone().filter(|_| {
                read <= GEMMA4_HEAD_SPLIT_ROWS && self.frame.is_some() && self.muse_int8()
            });
            let head = match &split {
                Some(split) => {
                    self.muse_head_rows(plane, split, read, vocabulary)?;
                    self.send_head_share(split, read, vocabulary)?;
                    split.own
                }
                None => {
                    let head = s(&self.scratch.head);
                    self.muse_product(plane, head, read, true)?;
                    head
                }
            };
            // m · (W h): the head's whole rows scaled in place
            self.scale_add(head, head, None, read * vocabulary, logit_scale)?;
            head
        } else {
            self.norm(
                normed,
                state,
                Some(self.output_norm),
                read,
                hidden,
                false,
                None,
            )?;
            self.tile(normed, read, hidden)?;
            let vocabulary = figures.vocabulary;
            // **a split head** ([`HeadSplit`]): this rank's rows of every row read into its buffer of whole rows and every
            // peer's, the exchange cut, then the picks over whole rows; a wider pass computes the whole head
            let split = self.head_split.clone().filter(|_| {
                read <= GEMMA4_HEAD_SPLIT_ROWS
                    && self.frame.is_some()
                    && self.fp8_tokens(read).is_none()
            });
            let embedding = self.embedding;
            match &split {
                Some(split) => {
                    self.product_rows(embedding, split, read, vocabulary)?;
                    self.send_head_share(split, read, vocabulary)?;
                    split.own
                }
                None => {
                    let head = s(&self.scratch.head);
                    self.product(embedding, head, read)?;
                    head
                }
            }
        };
        // the suppressed words out of every row (ABI 85), before any cap, pick or copy reads them
        if let Some(mask) = self
            .suppressed
            .as_ref()
            .map(|words| words.mask(head, read, vocabulary))
        {
            self.dense(&mask)?;
        }
        // the picks on the card, beside one another behind the head: a row's word and its record
        let picks = draws.iter().filter(|draw| **draw != RowDraw::Row).count();
        if picks > PICK_RECORDS {
            return Err(refused(
                "a Gemma 4 wave picks more rows than a selection page holds",
            ));
        }
        if picks > 0 && chain.is_none() {
            self.selection.arm_records(read)?;
        }
        let row_bytes = (vocabulary * 4) as u64;
        // **A sampled row under a soft-cap reads its capped row** (ABI 71, ADR-0016 amendment of 2026-12-02 decision
        // 8): `tenta_soft_cap` over the row in place, the caps beside one another behind the head, every pick behind
        // them all. A greedy row and a row answered whole keep the head's values. Adjacent rows under one cap lie end
        // to end in the head, so a run of them is one dispatch over its values (the cap is element by element: the
        // same bits; a dispatch a row cost a 32-seat step about 1 % of its decode).
        let mut capped = false;
        let mut row = 0;
        while row < draws.len() {
            let Some(cap) = draws[row].cap() else {
                row += 1;
                continue;
            };
            let run = draws[row..]
                .iter()
                .take_while(|draw| draw.cap().map(f32::to_bits) == Some(cap.to_bits()))
                .count();
            let args = SoftCapArguments::new(
                head + row as u64 * row_bytes,
                run as u64 * vocabulary as u64,
                cap,
            )
            .map_err(argument)?;
            if capped {
                self.runner.push_beside(
                    Gemma4Kernel::SoftCap,
                    args.workgroups(),
                    &args.kernarg(),
                )?;
            } else {
                self.push(Gemma4Kernel::SoftCap, args.workgroups(), &args.kernarg())?;
            }
            capped = true;
            row += run;
        }
        let mut first = true;
        for (row, draw) in draws.iter().enumerate() {
            if *draw == RowDraw::Row {
                continue;
            }
            if chain.is_none() {
                self.selection.arm(row)?;
            }
            let (word, source) = (
                self.selection.va() + (row * 4) as u64,
                head + row as u64 * row_bytes,
            );
            let record = self
                .selection
                .pick_va(row)
                .ok_or_else(|| refused("a Gemma 4 pick past the selection page's records"))?;
            let (kernel, arguments) = match draw {
                RowDraw::Sampled(params) => (
                    Gemma4Kernel::SampledPick,
                    super::qwen::sampled_pick_arguments(word, source, vocabulary, record, params),
                ),
                RowDraw::Judged(params, judge) => (
                    Gemma4Kernel::SpeculativePick,
                    super::qwen::speculative_pick_arguments(
                        word, source, vocabulary, record, params, judge,
                    ),
                ),
                _ => (
                    Gemma4Kernel::ArgmaxPick,
                    super::qwen::argmax_pick_arguments(word, source, vocabulary, record),
                ),
            };
            let (_, block) = dense_entry(&Dispatch {
                program: kernel
                    .dense()
                    .ok_or_else(|| refused("a pick of no dense program"))?,
                workgroups: 1,
                barrier: true,
                arguments,
            })?;
            if first {
                self.push(kernel, 1, &block)?;
            } else {
                self.runner.push_beside(kernel, 1, &block)?;
            }
            first = false;
        }
        // the rows answered whole (every row read, where any is, or where the margin instrument reads them), across
        // the bus
        let copied = picks < read
            || (picks > 0 && crate::diagnostics::on(crate::diagnostics::Instrument::LogitMargin));
        if chain.is_some() {
            // a chained pass is submitted by its caller, and its picks are read at its collect
            // ([`Self::complete_chained`]); a rank's last segment is marked in its lane, gated on the last exchange
            if let Some(mut frame) = self.frame.take() {
                frame.finish_chained(self, &[])?;
            }
            return Ok(Vec::new());
        }
        if copied {
            let bytes = read * vocabulary * 4;
            let quads = bytes / COPY_QUAD_BYTES;
            self.state_plain(&[head], &[s(&self.scratch.logits)]);
            self.dense(&Dispatch {
                program: Program::CopyFlat,
                workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                barrier: true,
                arguments: vec![(0, s(&self.scratch.logits)), (8, head), (16, quads as u64)],
            })?;
        }
        self.end_wave(staged)?;
        self.record_layer_rows(deciding.len())?;
        let vocabulary_word = u32::try_from(vocabulary)
            .map_err(|_| io::Error::other("a vocabulary past what a pick can name"))?;
        let mut answered = Vec::with_capacity(read);
        for (row, draw) in draws.iter().enumerate() {
            let scanned = ScannedRow::new(&self.scratch.logits, row * vocabulary * 4, vocabulary);
            match draw {
                RowDraw::Row => {
                    answered.push(Some(
                        self.scratch
                            .logits
                            .read_f32(row * vocabulary * 4, vocabulary)?,
                    ));
                }
                RowDraw::Greedy => {
                    let token = self.selection.token(row, scanned)?;
                    let record = self.selection.pick(row)?;
                    if record.admit(vocabulary_word).is_err() || record.token != token {
                        return Err(super::chunk::SelectionUnconfirmed::error(format!(
                            "row {row}'s pick record {record:?} does not admit or does not name the selection \
                             {token}, so the step that produced it is not usable"
                        )));
                    }
                    picked.push(Picked::Greedy(record));
                    answered.push(None);
                }
                RowDraw::Sampled(_) => {
                    let token = self.selection.token(row, scanned)?;
                    let record = self.selection.sampled(row)?;
                    if record.admit(vocabulary_word).is_err() || record.token != token {
                        return Err(super::chunk::SelectionUnconfirmed::error(format!(
                            "row {row}'s sampled pick record {record:?} does not admit or does not name the \
                             selection {token}, so the step that produced it is not usable"
                        )));
                    }
                    picked.push(Picked::Sampled(record));
                    answered.push(None);
                }
                RowDraw::Judged(_, judge) => {
                    let token = self.selection.token(row, scanned)?;
                    let record = self.selection.speculative(row)?;
                    let draft = judge.ids.get(judge.lane as usize).copied();
                    if record.admit(vocabulary_word, draft).is_err() || record.token != token {
                        return Err(super::chunk::SelectionUnconfirmed::error(format!(
                            "row {row}'s speculative pick record {record:?} does not admit or does not name the \
                             selection {token}, so the step that produced it is not usable"
                        )));
                    }
                    picked.push(Picked::Judged(record));
                    answered.push(None);
                }
            }
        }
        Ok(answered)
    }

    /// **Where a plane at arena offset `offset` is read**: in the staging slot while the layer that holds it is staged
    /// ([`Self::stage_layer`]), else at its arena address (on the card, or in the arena's host piece over the bus).
    fn plane_address(&self, offset: u64) -> u64 {
        match self.staging.as_ref().and_then(|staging| {
            staging
                .current
                .filter(|(_, lo, hi)| (*lo..*hi).contains(&offset))
                .map(|(slot, lo, _)| slot + (offset - lo))
        }) {
            Some(staged) => staged,
            None => self.weights.card + offset,
        }
    }

    /// **Drops what is queued and never published**, and the staging record with it: a wave that failed may have
    /// queued its layer's copy to the slot and never run it, so the slot is no longer known to hold the span it names,
    /// and the next pass copies its layer again.
    ///
    /// Its slot copies already published are let go ([`SlotCopies::abandon`](super::slot_copies::SlotCopies::abandon)),
    /// and no slot is known to hold a layer any more.
    fn discard_queued(&mut self) {
        self.runner.discard();
        self.fail_staged();
    }

    /// **A pass's slot copies after the pass failed** (`tenta_spill::CardSlots::fail`, the review of `38d95c853`): where
    /// no compute chain of the pass is left unconfirmed ([`WhisperRunner::unconfirmed`]), every reader is retired, so
    /// the pass's gates are opened and the copy queue drained; where one is, a reader may still be reading a slot, so
    /// nothing is opened and the slots are quarantined for the engine's life, the copy queue and its signals kept as
    /// a queue the card cannot prove quiescent is kept. A drain that fails quarantines them too.
    fn fail_staged(&mut self) {
        let retired = !self.runner.unconfirmed();
        let Some(staging) = self.staging.as_mut() else {
            return;
        };
        staging.current = None;
        staging.open = None;
        if staging.order.units() == 0 {
            return;
        }
        match staging.order.fail(retired) {
            tenta_spill::PassFailure::OpenGates => {
                if let Err(error) = staging.copies.abandon() {
                    staging.order.quarantine();
                    eprintln!("tenta-backend-amd gemma4_slots_quarantined drain_failed={error}");
                }
            }
            tenta_spill::PassFailure::KeepClosed => {
                staging.copies.hold_uncertain();
                eprintln!("tenta-backend-amd gemma4_slots_quarantined compute_unconfirmed=true");
            }
        }
    }

    /// **Marks the last reader of the staged unit being read** (its consumed signal lowered after the last dispatch
    /// queued), which the copy of the unit after it in its slot waits for.
    fn close_staged_unit(&mut self) -> io::Result<()> {
        let Some(staging) = self.staging.as_mut() else {
            return Ok(());
        };
        staging.current = None;
        if let Some(unit) = staging.open.take() {
            let consumed = staging.copies.consumed(unit);
            self.runner.hand_off_last(consumed)?;
        }
        Ok(())
    }

    /// **Ends the pass's slot copies once its wave was published** (`flushed`, the wave's answer): waited where the
    /// wave ran (its readers waited for every copy, so they have landed), let go where it failed.
    fn settle_staged(&mut self, flushed: io::Result<()>) -> io::Result<()> {
        if flushed.is_err() {
            self.fail_staged();
            return flushed;
        }
        let Some(staging) = self.staging.as_mut() else {
            return flushed;
        };
        staging.current = None;
        staging.open = None;
        if staging.order.units() == 0 {
            return flushed;
        }
        // (every reader ran, so every copy's fence was written; a wait that still fails leaves the copy queue
        // uncertain)
        let waited = staging.copies.wait();
        if waited.is_ok() {
            staging.order.end_pass();
        } else {
            staging.order.quarantine();
        }
        waited
    }

    /// **Stages layer `ordinal`'s span through the card slots** where it reaches past the card (the double buffer,
    /// `tenta_spill::CardSlots`' order): the layer before's last reader is marked, the layer's unit takes its slot, its
    /// copy is submitted on the card's SDMA engine behind the readers of the slot's unit before it (unless the slot already
    /// holds the span), and the layer's first dispatch is gated on the copy. The bytes are the arena's as written, so
    /// every product reads the bits it read in place. A layer on the card, a pass of one tile's rows and a chained
    /// lane's pass (published without the host waiting, its marks its own) read in place.
    fn stage_layer(&mut self, ordinal: usize, rows: usize) -> io::Result<()> {
        self.close_staged_unit()?;
        let in_lane = self.runner.in_lane();
        let Some(staging) = self.staging.as_mut() else {
            return Ok(());
        };
        // (a pass of one tile's rows reads its layers in place: [`GEMMA4_STAGE_ROWS`])
        if rows <= GEMMA4_STAGE_ROWS || in_lane {
            return Ok(());
        }
        let Some((lo, hi)) = staging.spans.get(ordinal).copied().flatten() else {
            return Ok(());
        };
        if staging.order.quarantined() {
            return Err(io::Error::other(
                "the Gemma 4 weights' card slots are quarantined: a pass that read them was never confirmed complete",
            ));
        }
        if hi - lo > staging.bytes {
            return Err(invalid("a Gemma 4 layer wider than its staging slot"));
        }
        let turn: tenta_spill::SlotTurn = staging.order.take((lo, hi));
        let into = staging.slots[turn.slot];
        staging.copies.arm(turn.unit)?;
        staging.open = Some(turn.unit);
        staging.current = Some((into, lo, hi));
        if !turn.copies {
            return Ok(());
        }
        let source = self.weights.card + lo;
        staging
            .copies
            .copy(turn.unit, turn.behind, into, source, hi - lo)?;
        let ready = staging.copies.ready(turn.unit);
        self.runner.gate_next(ready)
    }

    /// **One layer** over `rows` rows of `state` and their per-layer inputs, the row table of the `half`'th
    /// rows (the wave's, or the rows read past the skip). Where `normed_in`, the layer before already wrote this
    /// layer's attention norm and its tile; where `chain` names the next layer's attention norm weight, this layer's
    /// last norm writes that norm and its tile in the same dispatch (the same bits as a norm that read the state).
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn layer(
        &mut self,
        pool: &Gemma4PoolView,
        ordinal: usize,
        state: u64,
        inputs: u64,
        rows: usize,
        half: usize,
        normed_in: bool,
        chain: Option<(u64, Plane)>,
    ) -> io::Result<()> {
        self.stage_layer(ordinal, rows)?;
        let figures = self.figures.clone();
        // (Muse Glimmer: its post norms' epsilon and whether this layer rotates)
        let muse = self.muse.as_ref().map(|muse| {
            (
                muse.figures.post_epsilon,
                muse.figures.rotates.get(ordinal).copied().unwrap_or(false),
            )
        });
        let (hidden, per_layer) = (figures.hidden, figures.per_layer);
        let width = self.layers.len() * per_layer;
        let layer = &self.layers[ordinal];
        let (head, sliding, place, feed_forward) =
            (layer.head, layer.sliding, layer.place, layer.feed_forward);
        let (lane, slot) = (layer.lane, layer.slot);
        // **a staged pass loads only a full lane's slot** (`KvLanes::load_of_row`'s rule): a ring's layer reads its own
        // blocks on the card, never the stage window; one lane of every row loads every row
        let load = self
            .lanes
            .lanes()
            .get(lane)
            .is_some_and(|kind| kind.window.is_none())
            .then_some(slot);
        let (kv_heads, values_from_keys, attention) =
            (layer.kv_heads, layer.values_from_keys, layer.attention);
        // **a sliced layer's records** (ADR-0049 amendment of 2026-12-12): its slice's unnormalized accumulator, maximum
        // and total of every row and run, in the gate's buffer (free until the feed-forward the merge comes before);
        // one piece of at most a wave's rows, its records' rows
        let slice_runs = layer.slice_runs.clone();
        let slicing = self.slicing.filter(|_| slice_runs.is_some());
        if slicing.is_some() && rows > GEMMA4_WAVE_ROWS {
            return Err(refused(format!(
                "{} (a wave of {rows} rows past one piece)",
                tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED
            )));
        }
        #[cfg(test)]
        if ordinal == 0 && rows > GEMMA4_WAVE_ROWS {
            WIDE_WAVES_RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (query, key_value, output) = (layer.query, layer.key_value, layer.output);
        let (gate, up, down, per_layer_input) =
            (layer.gate, layer.up, layer.down, layer.per_layer_input);
        let norms = (
            layer.attention_norm,
            layer.query_norm,
            layer.post_attention_norm,
            layer.feed_forward_norm,
            layer.post_feed_forward_norm,
            layer.output_scale,
        );
        let s = |buffer: &MemoryBuffer| buffer.va();
        let scratch = &self.scratch;
        let (normed, q, qn, kn, vn) = (
            s(&scratch.normed),
            s(&scratch.query),
            s(&scratch.query_normed),
            s(&scratch.key_normed),
            s(&scratch.value_normed),
        );
        let (attended, projected, gate_out, up_out, small) = (
            s(&scratch.attended),
            s(&scratch.projected),
            s(&scratch.gate),
            s(&scratch.up),
            s(&scratch.small),
        );
        let row_table = s(&scratch.row_table) + self.row_table_at(half, lane) as u64;
        let angles = self.angles(sliding);
        let heads = layer.query_heads;
        // (the norms write the first tile; the attention and the GELU gates the second, which the output and the down
        // products then read: bytes no product read since the last acquire)
        let (tile, second_tile) = (s(&scratch.tile), s(&scratch.second_tile));
        // x = rms(h) · w_attn and its tile in one dispatch; q (and k, v) from one quantisation
        if muse.is_some() {
            // (Muse Glimmer: the query, keys, values and output gate of one product, a row's heads in that order)
            if !normed_in {
                self.muse_norm(
                    (normed, state, Some(norms.0)),
                    rows,
                    (false, figures.epsilon),
                    None,
                )?;
            }
            self.muse_activations(normed, (rows, hidden), true)?;
            self.muse_product(query, q, rows, false)?;
        } else {
            if !normed_in {
                self.norm_tiled(normed, state, norms.0, rows, false, None, query)?;
            }
            // (an owning layer's key and value rows by the same product: a row's heads the query's, the key's, the
            // value's)
            self.product(query, q, rows)?;
        }
        let heads_a_row = query.rows / head;
        // a row's key heads after its query heads, then its value heads; a layer whose values are its keys' reads the
        // key's rows as the product wrote them
        let k = q + (heads * head * 4) as u64;
        let v = if values_from_keys {
            k
        } else {
            k + (kv_heads * head * 4) as u64
        };
        let pool_place = pool.place(slot, lane, place)?;
        // (the FP8 cache's program of the layer's attention, ADR-0050 amendment of 2026-12-07; `admit` holds one written)
        let attention = if pool_place.codes {
            attention
                .over_codes()
                .ok_or_else(|| refused(GEMMA4_FP8_CACHE_SHAPE_REFUSED))?
        } else {
            attention
        };
        // **the attention a piece at a time** (at most [`GEMMA4_WAVE_ROWS`] rows: a wide wave's two): each piece's
        // key/value write before its own attention, so a ring holds what each piece reads, and every dispatch the one
        // a wave of that piece alone runs (a row's own blocks of the same programs: the same bits)
        let mut written_records = 0;
        for (start, count) in attention_pieces(rows) {
            let piece_table = row_table + (start * GEMMA4_ROW_ENTRY_BYTES) as u64;
            let input = (start * heads_a_row * head * 4) as u64;
            if let Some((_, rotates)) = muse {
                // **Muse Glimmer's heads in one dispatch of its head norm**: the key's norm (its gain) and rotary and the
                // value head as it is, both written into the pool; the query's norm (its gain) and
                // rotary; a full layer rotates nothing
                let constants = self.constants.va();
                let key_norm =
                    key_value.ok_or_else(|| invalid("a Muse Glimmer layer owns its keys"))?;
                let (key_heads, stored) = (kv_heads as u64, (start * kv_heads * head * 4) as u64);
                let place = |args: NormArguments, count: u64| {
                    if rotates {
                        args.rotating(angles, self.positions as u64, piece_table, count)
                    } else {
                        Ok(args)
                    }
                };
                let keys = NormArguments::muse_head(
                    kn + stored,
                    k + input,
                    Some(constants + key_norm),
                    count as u64 * key_heads,
                    figures.epsilon,
                )
                .and_then(|args| place(args, key_heads))
                .and_then(|args| args.pooling(pool_place, false, piece_table, key_heads))
                .and_then(|args| args.reading_rows(heads_a_row as u64))
                .map_err(argument)?;
                let values = NormArguments::muse_head(
                    vn + stored,
                    v + input,
                    None,
                    count as u64 * key_heads,
                    figures.epsilon,
                )
                .and_then(NormArguments::plain)
                .and_then(|args| args.pooling(pool_place, true, piece_table, key_heads))
                .and_then(|args| args.reading_rows(heads_a_row as u64))
                .map_err(argument)?;
                let queries = NormArguments::muse_head(
                    qn + (start * heads * head * 4) as u64,
                    q + input,
                    Some(constants + norms.1),
                    (count * heads) as u64,
                    figures.epsilon,
                )
                .and_then(|args| {
                    if rotates {
                        place(args, heads as u64)
                    } else {
                        args.heads_a_row(heads as u64)
                    }
                })
                .and_then(|args| args.reading_rows(heads_a_row as u64))
                .map_err(argument)?;
                let (kernel, (chain, workgroups)) = head_norms(&[keys, values, queries])?;
                self.state_next(&chained_addresses(&[keys, values, queries]), false);
                self.runner.push_loading(kernel, workgroups, &chain, load)?;
            }
            // the query's head norm and its rotary (Gemma 4's; Muse Glimmer's heads are written above)
            let queries = || {
                NormArguments::new(
                    qn + (start * heads * head * 4) as u64,
                    q + input,
                    Some(self.constants.va() + norms.1),
                    (count * heads) as u64,
                    head as u64,
                    figures.epsilon,
                )
                .and_then(|args| {
                    args.rotating(angles, self.positions as u64, piece_table, heads as u64)
                })
                .and_then(|args| args.reading_rows(heads_a_row as u64))
                .map_err(argument)
            };
            if muse.is_some() {
                // (written above)
            } else if let Some(key_norm) = key_value {
                let queries = queries()?;
                // **the key's head norm and its rotary, the value's norm and the query's in one dispatch** (the norm's
                // chain: each workgroup its own block's program, bit for bit): the key's and the value's written into
                // the pool by the same workgroups (the key/value write's rounding and place); a load of a staged pass
                // (the pool's row it names)
                let key_heads = kv_heads as u64;
                let stored = (start * kv_heads * head * 4) as u64;
                let keys = NormArguments::new(
                    kn + stored,
                    k + input,
                    Some(self.constants.va() + key_norm),
                    count as u64 * key_heads,
                    head as u64,
                    figures.epsilon,
                )
                .and_then(|args| {
                    args.rotating(angles, self.positions as u64, piece_table, key_heads)
                })
                .and_then(|args| args.pooling(pool_place, false, piece_table, key_heads))
                .and_then(|args| args.reading_rows(heads_a_row as u64))
                .map_err(argument)?;
                let values = NormArguments::new(
                    vn + stored,
                    v + input,
                    None,
                    count as u64 * key_heads,
                    head as u64,
                    figures.epsilon,
                )
                .and_then(|args| args.pooling(pool_place, true, piece_table, key_heads))
                .and_then(|args| args.reading_rows(heads_a_row as u64))
                .map_err(argument)?;
                let (kernel, (chain, workgroups)) = head_norms(&[keys, values, queries])?;
                self.state_next(&chained_addresses(&[keys, values, queries]), false);
                self.runner.push_loading(kernel, workgroups, &chain, load)?;
            } else {
                let queries = queries()?;
                let (kernel, (chain, workgroups)) = head_norms(&[queries])?;
                self.state_next(&queries.addresses(), false);
                self.push(kernel, workgroups, &chain)?;
            }
            // the tiled attention: one record a segment of the piece's rows (each a seat's consecutive rows)
            let row_bytes = (heads * head * 4) as u64;
            let segments = piece_segments(
                self.segments[half]
                    .get(lane)
                    .ok_or_else(|| refused("a Gemma 4 layer's lane past the wave's tables"))?,
                start,
                count,
            );
            if written_records + segments.len() > GEMMA4_WAVE_ROWS {
                return Err(refused("a Gemma 4 layer's segments past its records"));
            }
            let records_at = self.lane * lane_records_bytes(self.layers.len())
                + ((2 * ordinal + half) * GEMMA4_WAVE_ROWS + written_records)
                    * GEMMA4_SEAT_RECORD_BYTES;
            written_records += segments.len();
            let mut block = Vec::with_capacity(segments.len() * GEMMA4_SEAT_RECORD_BYTES);
            let piece_tile = second_tile + start as u64 * row_bytes / 2;
            for segment in &segments {
                let at = segment.row as u64 * row_bytes;
                let record = TiledAttentionRecord::new(
                    if slicing.is_some() {
                        gate_out
                    } else {
                        attended + at
                    },
                    qn + at,
                    pool_place,
                    segment.table,
                    segment.first,
                    segment.rows,
                )
                // (a piece's records count their tokens from its first row, the tile moved to it: the walks' spread
                // region holds one piece's 256 rows, and sixteen rows of the lane-major tile are one run of its width)
                .and_then(|record| record.tiling(piece_tile, segment.row - start))
                .map_err(argument)?;
                block.extend_from_slice(&record.bytes());
            }
            self.records.write(records_at, &block)?;
            let seats = segments.len() as u32;
            let last_rows = segments.last().map_or(0, |segment| segment.rows) as u32;
            // a seat's slot is the tiles of the piece's widest seat (one for a decode wave): no workgroup a slot holds
            // past them is dispatched only to end at once
            let widest = segments
                .iter()
                .map(|segment| segment.rows)
                .max()
                .unwrap_or(0);
            // (the 31B's full layers: a decode or verify wave runs a head-rows program, the shared walk's bits, the
            // spread one where few seats reach deep)
            let deepest = segments
                .iter()
                .map(|segment| segment.first + segment.rows)
                .max()
                .unwrap_or(0);
            // (a prompt wave of the FP8 prompt mode: the shared walk on the eight-bit products, as its products)
            // (a sliced group's wave: the one-card choice over the slice programs, a decode or verify word's full layers
            // the deep walk's head-rows forms over the slice's own tiles, each the same bits)
            let attention = match attention.slice_base() {
                Some(base) => attention_for_wave(
                    base,
                    widest,
                    (segments.len(), deepest),
                    (false, self.prompt_word),
                )
                .slice_program()
                .ok_or_else(|| {
                    io::Error::other(
                        "a sliced group's wave chose a program no slice program is written for",
                    )
                })?,
                None => attention_for_wave(
                    attention,
                    widest,
                    (segments.len(), deepest),
                    (self.fp8_tokens(rows).is_some(), self.prompt_word),
                ),
            };
            let slot_tiles = tiled_slot_tiles(attention, widest as u32);
            let records = self.records.va() + records_at as u64;
            // (a key-head layer of a sliced group walks its own part of the spread region, `spread_parts`)
            let spread_va = if slicing.is_none() {
                self.spread.va() + self.spread_keys_at
            } else {
                self.spread.va()
            };
            // (it reads its records, the normed queries (and the normed keys and values beside them), the row tables and
            // the pool through them, and the spread region; it writes the attended rows, their tile and the spread region)
            // (a slice program writes its records in the gate's buffer instead)
            self.state_next(
                &Addresses {
                    reads: vec![records, qn, kn, vn, piece_table, spread_va],
                    writes: if slicing.is_some() {
                        vec![gate_out, spread_va]
                    } else {
                        vec![attended, piece_tile, spread_va]
                    },
                    pool: false,
                },
                true,
            );
            // the layer's program, chosen at the load by its shape, over the tiles its seats' rows hold
            // (a slice program's three words past them: the card's slice, the group's slices and the wave's rows)
            let arguments = match slicing {
                None => {
                    tiled_attention_arguments(attention, records, spread_va, slot_tiles).to_vec()
                }
                Some((slice, slices)) => slice_attention_arguments(
                    attention,
                    (records, spread_va),
                    slot_tiles,
                    (slice as u32, slices as u32, count as u32),
                )
                .to_vec(),
            };
            self.runner.push_loading(
                attention,
                tiled_attention_workgroups(attention, seats, slot_tiles, last_rows),
                &arguments,
                load,
            )?;
        }
        if let Some((post_epsilon, _)) = muse {
            return self.muse_layer_end(
                ordinal,
                (state, q, rows),
                (heads, kv_heads, head, feed_forward),
                (output, gate, up, down),
                (norms.2, norms.3, norms.4),
                post_epsilon,
                chain.map(|(next, _)| next),
            );
        }
        // h += rms(O · a) · w_post_attn (the attention wrote a's tile); a rank's O · a is its heads' partial, summed
        // over the group (exchange 2l) before the norm reads it
        self.tile_at = second_tile;
        if let (Some((slice, _)), Some(runs)) = (slicing, slice_runs.as_ref()) {
            // **every slice's records of this card's runs merged in slice order** (the host's combine,
            // `partition::combine_slice_records`), after each card has sent every peer the runs it projects (exchange
            // `2L + l`); the merged rows are this card's attended columns, its output product's tile
            self.merge_slices(
                2 * self.layers.len() + ordinal,
                (gate_out, attended),
                (slice, runs),
                rows,
            )?;
            self.tile(attended, rows, runs[slice].len() * 256)?;
        }
        let partial = self.partial_or(projected);
        self.product(output, partial, rows)?;
        self.reduce_into_norm(2 * ordinal, projected, rows, true)?;
        // (x' = rms(h) · w_ffn and its tile by the same dispatch, from the h it stores)
        let (x, fold) = self.norm_input(projected);
        let args = NormArguments::new(
            state,
            x,
            Some(self.constants.va() + norms.2),
            rows as u64,
            hidden as u64,
            figures.epsilon,
        )
        .and_then(|args| folded(args, fold))
        .and_then(|args| {
            args.adding()
                .then_norm(Some(self.constants.va() + norms.3), normed)
        })
        .and_then(|args| args.tiling(tile))
        .and_then(|args| norm_quantizing(args, self.quantizes_tile(gate, rows)))
        .map_err(argument)?;
        let (args, codes) = self.norm_codes(args, gate, rows)?;
        self.state_next(&args.addresses(), false);
        self.push(args.kernel(), args.workgroups(), &args.kernarg())?;
        self.tile_at = tile;
        self.tile_quantized = self.quantizes_tile(gate, rows);
        self.fp8_codes_written = codes;
        self.read_stage(ordinal, 0, state)?;
        // h += rms(D · (gelu(G · x') ⊙ U · x')) · w_post_ffn
        if !self.fused_feed_forward((gate, up, down), rows)? {
            self.product(gate, gate_out, rows)?;
            // (the up product reads the gate's tile and writes its own buffer)
            self.beside();
            self.product(up, up_out, rows)?;
            // (the down product's tile written by the same dispatch)
            // (the products read the tile alone: the gate stores no binary32 row)
            let args = GeluArguments::new(0, gate_out, up_out, (rows * feed_forward) as u64)
                .and_then(|args| args.tiling(second_tile, feed_forward as u64))
                .and_then(|args| gate_quantizing(args, self.quantizes_tile(down, rows)))
                .map_err(argument)?;
            self.state_next(&args.addresses(), false);
            self.push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())?;
            self.tile_at = second_tile;
            self.tile_quantized = self.quantizes_tile(down, rows);
        }
        // (a rank's down product is its share's partial, summed over the group, exchange 2l + 1)
        let partial = self.partial_or(projected);
        self.product(down, partial, rows)?;
        // (the down product's sum read by a stage read of the layer stays summed into `projected`)
        let staged = self
            .layer_rows
            .as_ref()
            .is_some_and(|(_, read)| read.is_some());
        self.reduce_into_norm(2 * ordinal + 1, projected, rows, !staged)?;
        self.read_stage(ordinal, 1, projected)?;
        // a model with no per-layer input ends the layer on the feed-forward's sum:
        // h = (h + rms(D · …) · w_post_ffn) · layer_output_scale
        let Some((input_gate, projection, post_norm)) = per_layer_input else {
            self.layer_end(state, projected, (norms.4, norms.5), rows, chain)?;
            return self.read_stage(ordinal, 2, state);
        };
        // (the input gate's tile of h written by the same dispatch)
        self.norm_tiled(state, projected, norms.4, rows, true, None, input_gate)?;
        // h = (h + rms(Pr · (gelu(Gi · h) ⊙ P[l])) · w_post) · layer_output_scale
        self.product(input_gate, small, rows)?;
        let args = GeluArguments::new(
            0,
            small,
            inputs + (ordinal * per_layer * 4) as u64,
            (rows * per_layer) as u64,
        )
        .and_then(|args| args.with_other_rows(per_layer as u64, width as u64))
        .and_then(|args| args.tiling(second_tile, per_layer as u64))
        .and_then(|args| gate_quantizing(args, self.quantizes_tile(projection, rows)))
        .map_err(argument)?;
        self.state_next(&args.addresses(), false);
        self.push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())?;
        self.tile_at = second_tile;
        self.tile_quantized = self.quantizes_tile(projection, rows);
        self.product(projection, projected, rows)?;
        self.layer_end(state, projected, (post_norm, norms.5), rows, chain)?;
        self.read_stage(ordinal, 2, state)
    }

    /// **Muse Glimmer's layer after its attention** (ADR-0016 amendment of 2026-12-19): `a = a · σ(gate)` from the
    /// product's gate rows; `h += rms(O · a, ε_post) · w_post_attn` and `x' = rms(h) · w_ffn` in one norm;
    /// `h += rms(D · (silu(G · x') ⊙ U · x'), ε_post) · w_post_ffw`, and where `next` names the next layer's attention
    /// norm, its `x = rms(h) · w_attn` by the same dispatch. A rank's output and down products are partials summed over
    /// the group before the norm reads them, as Gemma 4's are.
    #[allow(clippy::too_many_arguments)]
    fn muse_layer_end(
        &mut self,
        ordinal: usize,
        (state, q, rows): (u64, u64, usize),
        (heads, kv_heads, head, feed_forward): (usize, usize, usize, usize),
        (output, gate, up, down): (Plane, Plane, Plane, Plane),
        (post_attention, feed_forward_norm, post_feed_forward): (u64, u64, u64),
        post_epsilon: f32,
        next: Option<u64>,
    ) -> io::Result<()> {
        let s = |buffer: &MemoryBuffer| buffer.va();
        let (attended, projected, normed) = (
            s(&self.scratch.attended),
            s(&self.scratch.projected),
            s(&self.scratch.normed),
        );
        let (gate_out, up_out) = (s(&self.scratch.gate), s(&self.scratch.up));
        let (hidden, width) = (self.figures.hidden, heads * head);
        // the output gate: the product's row is its query's, keys', values' and then its gate's heads
        let gate_rows = q + ((heads + 2 * kv_heads) * head * 4) as u64;
        let row = (heads + 2 * kv_heads) * head + width;
        let args = MuseGateArguments::new(
            attended,
            (gate_rows, attended),
            (rows as u64, width as u64),
            [row as u64, width as u64, width as u64],
            false,
        )
        .map_err(argument)?;
        self.state_next(&args.addresses(), false);
        self.push(Gemma4Kernel::MuseGate, args.workgroups(), &args.kernarg())?;
        self.muse_activations(attended, (rows, width), false)?;
        let partial = self.partial_or(projected);
        self.muse_product(output, partial, rows, false)?;
        self.reduce_into_norm(2 * ordinal, projected, rows, true)?;
        self.muse_norm(
            (state, projected, Some(post_attention)),
            rows,
            (true, post_epsilon),
            Some(feed_forward_norm),
        )?;
        self.read_stage(ordinal, 0, state)?;
        // the feed-forward: two products of one activation, the SwiGLU into the gate's rows, the down product
        self.muse_activations(normed, (rows, hidden), true)?;
        self.muse_product(gate, gate_out, rows, false)?;
        self.beside();
        self.muse_product(up, up_out, rows, false)?;
        let args = MuseGateArguments::new(
            gate_out,
            (gate_out, up_out),
            (rows as u64, feed_forward as u64),
            [feed_forward as u64; 3],
            true,
        )
        .map_err(argument)?;
        self.state_next(&args.addresses(), false);
        self.push(Gemma4Kernel::MuseGate, args.workgroups(), &args.kernarg())?;
        self.muse_activations(gate_out, (rows, feed_forward), false)?;
        let partial = self.partial_or(projected);
        self.muse_product(down, partial, rows, false)?;
        let staged = self
            .layer_rows
            .as_ref()
            .is_some_and(|(_, read)| read.is_some());
        self.reduce_into_norm(2 * ordinal + 1, projected, rows, !staged)?;
        self.read_stage(ordinal, 1, projected)?;
        self.muse_norm(
            (state, projected, Some(post_feed_forward)),
            rows,
            (true, post_epsilon),
            next,
        )?;
        self.read_stage(ordinal, 2, state)
    }

    /// **A layer's end**: `h = (h + rms(x) · w) · layer_output_scale` from the `x` at `projected` (the per-layer
    /// input's projection, or the feed-forward's down product where the model has none), `(w, scale)` their offsets
    /// in the constants; and where `chain` names the next layer's attention norm, its `x = rms(h) · w_attn` with its
    /// tile by the same dispatch, from the `h` it stores.
    fn layer_end(
        &mut self,
        state: u64,
        projected: u64,
        (post, scale): (u64, u64),
        rows: usize,
        chain: Option<(u64, Plane)>,
    ) -> io::Result<()> {
        let hidden = self.figures.hidden;
        let Some((next, reader)) = chain else {
            return self.norm(
                state,
                projected,
                Some(post),
                rows,
                hidden,
                true,
                Some(scale),
            );
        };
        let normed = self.scratch.normed.va();
        let tile = self.scratch.tile.va();
        let (x, fold) = self.norm_input(projected);
        let args = NormArguments::new(
            state,
            x,
            Some(self.constants.va() + post),
            rows as u64,
            hidden as u64,
            self.figures.epsilon,
        )
        .and_then(|args| folded(args, fold))
        .and_then(|args| {
            args.adding()
                .scaled_by(self.constants.va() + scale)
                .then_norm(Some(self.constants.va() + next), normed)
        })
        .and_then(|args| args.tiling(tile))
        .and_then(|args| norm_quantizing(args, self.quantizes_tile(reader, rows)))
        .map_err(argument)?;
        let (args, codes) = self.norm_codes(args, reader, rows)?;
        self.state_next(&args.addresses(), false);
        self.push(args.kernel(), args.workgroups(), &args.kernarg())?;
        self.tile_at = tile;
        self.tile_quantized = self.quantizes_tile(reader, rows);
        self.fp8_codes_written = codes;
        Ok(())
    }
}

/// `args` folding a pair's received partial where one is given ([`NormArguments::folding`]).
fn folded(
    args: NormArguments,
    fold: Option<(u64, (bool, bool))>,
) -> Result<NormArguments, crate::emitter::gemma4_program::Gemma4ArgumentError> {
    match fold {
        Some((received, forms)) => args.folding(received, forms),
        None => Ok(args),
    }
}

/// **A layer's head norms as one dispatch**: the head norm's, one wave a head ([`NormArguments::head_chained`], the
/// norm's bits), or the norm's chain where a head is not one the head norm takes.
/// **What a chain of norms reads and writes**: every block's addresses.
fn chained_addresses(norms: &[NormArguments]) -> Addresses {
    let mut all = Addresses {
        reads: Vec::new(),
        writes: Vec::new(),
        pool: false,
    };
    for norm in norms {
        let addresses = norm.addresses();
        all.reads.extend(addresses.reads);
        all.writes.extend(addresses.writes);
        all.pool |= addresses.pool;
    }
    all
}

/// **The key/value pool's range in a dispatch's stated access** (`WhisperRunner::access_next`): the pool's arenas
/// are the dense machinery's, so every dispatch that reaches them names this range, which no address of the card's
/// (below 2^48) overlaps.
const GEMMA4_POOL_RANGE: Range<u64> = u64::MAX - 1..u64::MAX;

fn head_norms(norms: &[NormArguments]) -> io::Result<(Gemma4Kernel, (Vec<u8>, u32))> {
    if let Some(chain) = NormArguments::head_chained(norms).map_err(argument)? {
        // (Muse Glimmer's heads run its own head norm, `head_chained` holds the chain to one form)
        let kernel = match norms.first().map(NormArguments::kernel) {
            Some(Gemma4Kernel::MuseHeadNorm) => Gemma4Kernel::MuseHeadNorm,
            _ => Gemma4Kernel::HeadNorm,
        };
        return Ok((kernel, chain));
    }
    Ok((
        Gemma4Kernel::Norm,
        NormArguments::chained(norms).map_err(argument)?,
    ))
}

/// A norm's arguments with its tile MXFP4-quantized where `quantize`.
fn norm_quantizing(
    args: NormArguments,
    quantize: bool,
) -> Result<NormArguments, crate::emitter::gemma4_program::Gemma4ArgumentError> {
    if quantize {
        args.quantizing_tile()
    } else {
        Ok(args)
    }
}

/// A GELU gate's arguments with its tile MXFP4-quantized where `quantize`.
fn gate_quantizing(
    args: GeluArguments,
    quantize: bool,
) -> Result<GeluArguments, crate::emitter::gemma4_program::Gemma4ArgumentError> {
    if quantize {
        args.quantizing_tile()
    } else {
        Ok(args)
    }
}

/// **Gemma 4's road for a tensor group's segments** (ADR-0049 amendment of 2026-12-06): a segment's exchange
/// dispatches (the copies of a partial, the pair's add, the rank tree's adds) are queued in the wave behind the
/// layer's own, a dispatch with no barrier beside the one before it; its gate and handoff are marked at their
/// positions in the runner's open wave ([`WhisperRunner::mark_segment`]), and the step's last segment publishes the
/// wave whole and waits for it. The sums an all-reduce leaves are queued at once ([`SegmentRoad::queue`]), ahead of
/// the engine's next dispatch, which reads them. A wave that has passed [`GEMMA4_GROUP_WAVE_CUT`] dispatches is
/// published at its segment's end and the next opened, so a step of any length stays inside the argument arena; a
/// segment past the arena is refused before it is queued. Any failure drops the wave and its marks
/// ([`WhisperRunner::discard`]): the frame's own errors through [`SegmentRoad::discard`], the runner's full arena
/// inside a wave by the runner itself.
///
/// **The group step's plan** (the review of `74aaf0dd8`, M2), for the engine side still to be written:
/// - the step opens its wave ([`WhisperRunner::open_group`]) before its first dispatch, so no dispatch before the
///   first mark is flushed ungated by a full arena or the test profile's per-dispatch flush (which would leave the
///   first segment empty);
/// - its last segment is published through `GroupFrame::finish`, never `wave()`'s ordinary `self.flush(staged)`,
///   which the runner refuses inside an open wave;
/// - a group step with staged reads (the tier's `StagedReads`) is refused by name before anything is queued;
/// - a wave cut mid-step ([`GEMMA4_GROUP_WAVE_CUT`]) stalls the host until that part has run; the stall is measured
///   at (c), two real cards.
impl SegmentRoad for Gemma4Engine {
    fn admit(
        &self,
        _block: usize,
        dispatches: usize,
        _ranks: usize,
        _width: usize,
    ) -> io::Result<()> {
        // (a chained pass's wave is its lane's, published whole: past its half of the arena it is an ordinary `BUSY`,
        // and the host runs the round unchained)
        if self.runner.queued() + dispatches > self.runner.wave_room() {
            return Err(self.past_a_cut(io::Error::new(
                if self.runner.in_lane() {
                    io::ErrorKind::ResourceBusy
                } else {
                    io::ErrorKind::InvalidInput
                },
                "a Gemma 4 group segment past the dispatches one wave's argument arena holds",
            )));
        }
        Ok(())
    }

    fn publish(
        &mut self,
        plan: &[Dispatch],
        _block: usize,
        gate: &[u64],
        handoff: &[u64],
        completion: bool,
    ) -> io::Result<u64> {
        let published = self
            .publish_segment(plan, gate, handoff, completion)
            .map_err(|error| self.past_a_cut(error));
        if published.is_err() {
            self.discard_queued();
        }
        published?;
        // the wave road waits in its own flush, so no packet is left for `wait` to name
        Ok(0)
    }

    fn wait(&mut self, _submitted: u64) -> io::Result<()> {
        // the wave's flush waited for it
        Ok(())
    }

    fn discard(&mut self) {
        self.discard_queued();
    }

    fn queue(&mut self, plan: &mut Vec<Dispatch>) -> io::Result<()> {
        let queued = self
            .queue_plan(plan)
            .map_err(|error| self.past_a_cut(error));
        plan.clear();
        if queued.is_err() {
            self.discard_queued();
        }
        queued
    }
}

/// **The dispatches past which a Gemma 4 group wave is published at its next segment's end** (three quarters of
/// [`GROUP_WAVE_DISPATCHES`]): the quarter left holds any one segment of a layer (tens of dispatches) and the step's
/// head, so a wave is never refused for its length.
const GEMMA4_GROUP_WAVE_CUT: usize = GROUP_WAVE_DISPATCHES / 4 * 3;

impl Gemma4Engine {
    /// The dense dispatches of `plan`, queued in the wave in order, each beside its predecessor where it carries no
    /// barrier.
    fn queue_plan(&mut self, plan: &[Dispatch]) -> io::Result<()> {
        for dispatch in plan {
            if !dispatch.barrier {
                self.beside();
            }
            self.dense(dispatch)?;
        }
        Ok(())
    }

    /// [`SegmentRoad::publish`]'s body: queue, mark, and publish the wave at the step's end or past its cut.
    fn publish_segment(
        &mut self,
        plan: &[Dispatch],
        gate: &[u64],
        handoff: &[u64],
        completion: bool,
    ) -> io::Result<()> {
        self.queue_plan(plan)?;
        self.runner.mark_segment(gate, handoff)?;
        // **a chained pass's wave is its lane's** (ABI 44 group 41): published whole by its submission, never cut
        if self.runner.in_lane() {
            return Ok(());
        }
        if completion {
            return self.runner.flush_group();
        }
        if self.runner.queued() >= GEMMA4_GROUP_WAVE_CUT {
            // the next segment's gate stands at the next wave's first dispatch
            self.runner.cut_group()?;
        }
        Ok(())
    }

    /// **A group step's error once part of its wave has run** (the review of `8cadc9756`, M2): the cut's handoffs
    /// raised on the peers and the host's count moved past them, so no refusal is one that moved nothing any more and
    /// the group fences (`Other`), whatever kind it had; before the cut it keeps its kind.
    fn past_a_cut(&self, error: io::Error) -> io::Error {
        if self.runner.cut_in_step() && tenta_device::plugin::refusal::refused_before_moving(&error)
        {
            io::Error::other(format!("after part of the group step ran: {error}"))
        } else {
            error
        }
    }
}

#[cfg(test)]
mod refusal_tests {
    /// **Only a run the caller named wrong is the request's `INVALID`** (the review of the ring switch's fixes, Low): a
    /// run past what its seat holds crosses as a refused step, a table the engine laid out wrong (two runs' rows
    /// overlapping) as a lost device.
    ///
    /// **Mutation caught:** both through one helper.
    #[test]
    fn only_the_callers_run_is_invalid() {
        use crate::plugin::error::{AmdPluginRefusal, device_refusal};
        assert!(matches!(
            device_refusal(&super::caller_refused(
                "a Gemma 4 run of no token, or starting past what its seat holds"
            )),
            AmdPluginRefusal::StepRefused(_)
        ));
        assert!(matches!(
            device_refusal(&super::refused(
                "a Gemma 4 step names one seat twice: two runs' table rows overlap"
            )),
            AmdPluginRefusal::Device(_)
        ));
    }
}

#[cfg(test)]
pub(crate) mod rank_tests {
    use super::{
        AttentionPlace, GEMMA4_BF16_WIDEN, Gemma4Share, Kind, LaneRows, Plane,
        RANK_UNALIGNED_REFUSED, Sources, bf16_widening, gemma4_facts, gemma4_lanes,
        gemma4_rank_heads, gemma4_rank_places, gemma4_rank_shape, gemma4_rank_window,
        gemma4_table_block, gemma4_tiled_lanes, held, held_columns, kernel_block_bytes,
        layer_attention, layer_planes, layer_program, model_planes, rank_block, source_at,
    };
    use crate::kernels::chunk::KV_BLOCK_POSITIONS;
    use crate::kernels::tiers::StageWindow;
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_execution_artifact::{
        Gemma4Metadata, Gemma4SourceSpan, ResidentMetadata, gemma4_destination,
        gemma4_resident_metadata, gemma4_source_names, gemma4_source_tensor,
    };
    use tenta_tensor_parallel::residency::{AttentionInputs, layer_cache_key_heads};

    #[test]
    fn one_local_flag_block_per_rank_is_shared_by_the_target_and_drafter() {
        let block = tenta_tensor_parallel::flags::BLOCK_BYTES as u64;
        let charge = crate::kernels::chunk::CHARGE;
        assert_eq!(super::group_flag_charge(None), 0);
        assert_eq!(super::group_flag_charge(Some(block)), charge.charged(block));
        assert_eq!(super::gemma4_group_state_bytes(6656, 1), 0);
        for (ranks, slots) in [(2, 3), (4, 9)] {
            let slot = super::gemma4_exchange_slot_bytes(6656, ranks);
            let local = super::gemma4_group_state_bytes(6656, ranks);
            assert_eq!(local - slots * charge.charged(slot), charge.charged(block));
        }
    }

    /// **A rank's heads are the residency rule's, layer by layer, and its shape is what its programs are chosen by**
    /// (ADR-0049 amendments of 2026-12-06 and 2026-12-12): over every closed Gemma 4 shape and groups of two and three,
    /// each owning layer's key heads on each rank are `layer_cache_key_heads`' (the pool the host prices), every rank's
    /// query heads one count over its layers (the pair's half), a pair's rank shape halves the query heads and holds
    /// `k / 2` key heads of each kind where it splits by key heads, every layer of a pair's rank block has a tiled
    /// attention program over its rows (and its slice form where the pair is cut in sequence slices, E2B's and the
    /// 12B's: the rank's shape the model's), and every three-card group is refused by name on every rank.
    ///
    /// **The host counts a group's lanes in the pool its backend lays** (ADR-0049 amendment of 2026-12-12, each kind by
    /// its own rule): on every closed shape and a group of two, four and eight, a rank's pool shape is the shared rule's
    /// (`residency::layered_pool_shape`, which `tenta_serving::slots::rank_lanes` counts by), and so are its rows and
    /// lanes; a sliced group of one key-head group lays the model's rows (the 12B pair, which cuts its sliding layers by
    /// key heads beside two slices, among them), a sliced group of several its key-head group's (E4B on four and eight,
    /// the 31B on eight: every layer's key heads over the groups).
    ///
    /// **Mutation caught:** a sliced group's pool laid by the rank's own shape on either side, a grid's by the model's
    /// rows, or the two rules drifting.
    #[test]
    fn a_groups_pool_shape_is_the_one_the_host_counts() {
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        for (shape, _) in &closed {
            for ranks in [2, 4, 8] {
                for rank in 0..ranks {
                    let shared =
                        tenta_tensor_parallel::residency::layered_pool_shape(shape, rank, ranks);
                    let Ok(pooled) = super::gemma4_pool_shape(shape, rank, ranks) else {
                        continue;
                    };
                    let shared = shared.expect("the host's pool shape where the backend's is cut");
                    assert_eq!(
                        pooled, shared,
                        "{} layers, rank {rank} of {ranks}",
                        shape.layers
                    );
                    let lanes = |shape: &tenta_core_types::ModelShape| {
                        tenta_pool_runtime::KvRows::of(shape)
                            .map(|rows| (rows.rows(), rows.lanes()))
                    };
                    assert_eq!(lanes(&pooled), lanes(&shared));
                    let slices = tenta_tensor_parallel::residency::layered_slices(
                        &gemma4_facts(shape),
                        ranks,
                    );
                    if slices == ranks {
                        assert_eq!(
                            pooled, *shape,
                            "{} layers, rank {rank} of {ranks}",
                            shape.layers
                        );
                    } else if slices > 1 {
                        let groups = ranks / slices;
                        assert_eq!(
                            (pooled.query_heads * groups, pooled.kv_heads * groups),
                            (shape.query_heads, shape.kv_heads),
                            "{} layers, rank {rank} of {ranks}",
                            shape.layers
                        );
                    }
                }
            }
        }
    }

    /// **A rank's pool lays each layer at the key heads the host prices it** (the coordinator, 2026-12-19, the shared
    /// `layered_pool_shape` past one key-head group): on every closed shape and a group of two, four and eight whose pool
    /// the backend cuts, each caching layer's place in the rank's rows, read in `s` tiles where its lane is tiled
    /// (`gemma4_tiled_lanes`), is the key heads the residency caches on the rank (`layer_cache_key_heads`), and the bytes
    /// it lays a table block are those `rank_block_bytes` charges the rank over the layer's slices: E4B's grids of four
    /// and eight and the 31B's of eight (several key-head groups), which laid the model's rows, among them; a narrowed
    /// row's tiled lanes are not cut by `s` again.
    ///
    /// **Mutation caught:** a grid's pool laid by the model's rows (twice and more what is priced), a narrowed row's
    /// tiled lane cut by `s` a second time, or a layer's slices left out of its price.
    #[test]
    fn a_ranks_pool_lays_each_layer_at_the_heads_it_is_priced() {
        use tenta_tensor_parallel::residency::{
            AttentionInputs, layer_cache_key_heads, layer_cache_slices, layered_slices,
            rank_block_bytes,
        };
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        let mut grids = Vec::new();
        for (shape, _) in &closed {
            let facts = gemma4_facts(shape);
            for ranks in [2, 4, 8] {
                for rank in 0..ranks {
                    let (Ok(places), Ok(pooled)) = (
                        gemma4_rank_places(shape, rank, ranks),
                        super::gemma4_pool_shape(shape, rank, ranks),
                    ) else {
                        continue;
                    };
                    let rows = tenta_pool_runtime::KvRows::of(&pooled).expect("the rows");
                    let lanes = gemma4_lanes(&rows);
                    let tiled = gemma4_tiled_lanes(&places, &rows, &lanes).expect("the lanes");
                    let tiles = gemma4_table_block(shape, ranks) / KV_BLOCK_POSITIONS;
                    for layer in 0..shape.layers {
                        let keys =
                            layer_cache_key_heads(&facts, layer, ranks, AttentionInputs::default())
                                [rank];
                        if keys == 0 {
                            continue;
                        }
                        let own = facts.of_layer(layer);
                        let place = rows.place(layer).expect("a caching layer's place");
                        let read_in_tiles = lanes
                            .of_row(place.row)
                            .is_some_and(|(lane, _)| tiled.get(lane).copied().unwrap_or(false));
                        let (width, positions) = if read_in_tiles {
                            (place.width / tiles, KV_BLOCK_POSITIONS * tiles)
                        } else {
                            (place.width, KV_BLOCK_POSITIONS)
                        };
                        let at = format!(
                            "{} layers, layer {layer}, rank {rank} of {ranks}",
                            shape.layers
                        );
                        assert_eq!(width, keys * own.head_dim, "{at}");
                        // a table block's keys and values in half, laid and priced
                        let whole =
                            (own.kv_heads * own.head_dim * KV_BLOCK_POSITIONS * tiles * 4) as u64;
                        let slices =
                            layer_cache_slices(&facts, layer, ranks, AttentionInputs::default())
                                [rank];
                        assert_eq!(
                            (width * positions * 4) as u64,
                            rank_block_bytes(whole, own.kv_heads, keys, slices),
                            "{at}"
                        );
                    }
                    let slices = layered_slices(&facts, ranks);
                    if slices > 1 && slices < ranks {
                        grids.push((shape.layers, ranks));
                    }
                }
            }
        }
        grids.dedup();
        assert_eq!(
            grids,
            vec![(42, 4), (42, 8), (60, 8)],
            "the grids of several key-head groups"
        );
    }

    /// **The placement answers no cut its load refuses** (ADR-0049 amendment of 2026-12-12): on every closed shape and a
    /// group of two, four and eight, a rank's spread region (the placement's price, `gemma4_rank_spread_bytes`) is
    /// answered exactly where every layer has the program its load chooses, and refused by `TILED_SHAPE_REFUSED`
    /// otherwise: the 12B's groups of four and eight, whose sliding shares no tiled program is written for, among them.
    ///
    /// **Mutation caught:** a layer with no program left out of the price (`filter_map`), so a cut the load refuses is
    /// placed.
    #[test]
    fn the_placement_refuses_a_cut_whose_programs_its_load_refuses() {
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        for (shape, block) in &closed {
            for ranks in [2, 4, 8] {
                for rank in 0..ranks {
                    let Ok(heads) = gemma4_rank_heads(shape, rank, ranks) else {
                        continue;
                    };
                    let places = gemma4_rank_places(shape, rank, ranks).expect("the places");
                    let pooled = super::gemma4_pool_shape(shape, rank, ranks).expect("pooled");
                    let rows = tenta_pool_runtime::KvRows::of(&pooled).expect("the rows");
                    let lanes = gemma4_lanes(&rows);
                    let tiled = gemma4_tiled_lanes(&places, &rows, &lanes).expect("the lanes");
                    let lane_rows = LaneRows {
                        rows: &rows,
                        lanes: &lanes,
                        tiled: &tiled,
                        tiles: gemma4_table_block(shape, ranks) / KV_BLOCK_POSITIONS,
                    };
                    let mine = rank_block(block, &heads).expect("the rank's block");
                    let written = places.iter().enumerate().all(|(index, place)| {
                        layer_program(&mine, index, place.query.len(), &lane_rows).is_some()
                    });
                    let spread = super::gemma4_rank_spread_bytes(block, shape, rank, ranks);
                    // (the 12B's sliding shares of a group of four and eight, Q4 KV2 and Q2 KV1 at a window of 1024)
                    if shape.layers == 48 && ranks > 2 {
                        assert!(!written, "the 12B's group of {ranks}");
                    }
                    match spread {
                        Ok(_) => {
                            assert!(written, "{} layers, rank {rank} of {ranks}", shape.layers);
                            assert!(!super::unrun_grid(shape, ranks), "an unrun grid answered");
                        }
                        // (a grid whose programs are written, refused by name until it has run)
                        Err(error) if written => {
                            assert!(
                                super::unrun_grid(shape, ranks),
                                "{} layers of {ranks}",
                                shape.layers
                            );
                            assert_eq!(error.to_string(), super::GRID_UNRUN_REFUSED);
                        }
                        Err(error) => {
                            assert_eq!(error.to_string(), super::TILED_SHAPE_REFUSED);
                        }
                    }
                }
            }
        }
    }

    /// **Mutation caught:** a rank's key heads cut by the model-wide rule, a shared layer cut as another kind, a rank
    /// block keeping the model's heads, or a sliced layer's key head replicated instead of refused.
    #[test]
    fn a_ranks_heads_are_the_residency_rules_and_its_programs_are_its_shapes() {
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        let (mut three, mut pairs) = (Vec::new(), Vec::new());
        for (shape, block) in &closed {
            let facts = gemma4_facts(shape);
            let layout = shape.kv_layout.expect("a layout");
            for ranks in [2, 3] {
                let mut counts = Vec::new();
                for rank in 0..ranks {
                    // (a group cut in sequence slices of no power of two is refused by name: every group of three; a
                    // share that splits a key head's group over several key heads waits for item 7's programs)
                    let heads = match gemma4_rank_heads(shape, rank, ranks) {
                        Ok(heads) => heads,
                        // (a pair or group whose ranks would cache a key head whole is refused by name: E2B, the 12B)
                        Err(error) => {
                            let sliced = (0..shape.layers).any(|layer| {
                                facts.caches(layer)
                                    && !facts.of_layer(layer).kv_heads.is_multiple_of(ranks)
                            });
                            let expected = if sliced {
                                tenta_tensor_parallel::residency::RankCutRefusal::SequenceSlices
                                    .reason()
                            } else {
                                RANK_UNALIGNED_REFUSED
                            };
                            assert_eq!(error.to_string(), expected, "{}", shape.layers);
                            counts.push(None);
                            continue;
                        }
                    };
                    for (layer, share) in heads.iter().enumerate() {
                        if facts.caches(layer) {
                            assert_eq!(
                                share.key.len(),
                                layer_cache_key_heads(
                                    &facts,
                                    layer,
                                    ranks,
                                    AttentionInputs::default()
                                )[rank],
                                "{} layers, layer {layer} rank {rank} of {ranks}",
                                shape.layers
                            );
                        }
                    }
                    // (the rank's widest query heads: a kind cut by key heads beside a sliced one reads fewer)
                    let widest_query = heads.iter().map(|share| share.query.len()).max();
                    counts.push(widest_query);
                    let rank_shape = gemma4_rank_shape(shape, rank, ranks).expect("the shape");
                    assert_eq!(Some(rank_shape.query_heads), widest_query);
                    // ABI 75's agreement: the widest kind's figures beside the rank's layout
                    let (kv_heads, head_dim) =
                        rank_shape.kv_layout.expect("the rank's layout").widest();
                    assert_eq!(
                        (
                            rank_shape.kv_heads,
                            rank_shape.head_dim,
                            rank_shape.kv_elements
                        ),
                        (kv_heads, head_dim, kv_heads * head_dim)
                    );
                    // **a pair cut in sequence slices** (each kind by its own rule, ADR-0049 amendment of 2026-12-12): a
                    // group whose every layer is sliced holds every head on each card, its rank's shape the model's; every
                    // layer's program, as the load chooses it (`layer_program`), is written, and a sliced layer's has its
                    // slice form
                    if tenta_tensor_parallel::residency::layered_slices(&facts, ranks) > 1 {
                        let places = gemma4_rank_places(shape, rank, ranks).expect("the places");
                        if places.iter().all(AttentionPlace::sliced) {
                            assert_eq!(rank_shape, *shape, "{} layers", shape.layers);
                        }
                        // (a sliced group's pool is laid by its key-head group's rows, `gemma4_pool_shape`)
                        let pooled =
                            super::gemma4_pool_shape(shape, rank, ranks).expect("the pool's shape");
                        let rows = tenta_pool_runtime::KvRows::of(&pooled).expect("the rows");
                        let lanes = gemma4_lanes(&rows);
                        let tiled = gemma4_tiled_lanes(&places, &rows, &lanes).expect("the lanes");
                        let tiles = gemma4_table_block(shape, ranks) / KV_BLOCK_POSITIONS;
                        let lane_rows = LaneRows {
                            rows: &rows,
                            lanes: &lanes,
                            tiled: &tiled,
                            tiles,
                        };
                        let mine = rank_block(block, &heads).expect("the rank's block");
                        for (index, place) in places.iter().enumerate() {
                            let program =
                                layer_program(&mine, index, place.query.len(), &lane_rows);
                            assert!(
                                program
                                    .is_some_and(|program| !place.sliced()
                                        || program.slice_program().is_some()),
                                "{} layers, layer {index} rank {rank}",
                                shape.layers
                            );
                        }
                    } else if ranks == 2 {
                        assert_eq!(rank_shape.query_heads, shape.query_heads / 2);
                        let own = rank_shape.kv_layout.expect("the rank's layout");
                        for (kind, mine) in [
                            (layout.windowed_kind(), own.windowed_kind()),
                            (layout.full_kind(), own.full_kind()),
                        ] {
                            let keys = (kind.kv_elements / kind.head_dim).div_ceil(2);
                            assert_eq!(mine.kv_elements, keys * kind.head_dim);
                            assert_eq!((mine.head_dim, mine.window), (kind.head_dim, kind.window));
                        }
                        let rows = tenta_pool_runtime::KvRows::of(&rank_shape).expect("the rows");
                        let mine = rank_block(block, &heads).expect("the rank's block");
                        for layer in &mine.layers {
                            assert!(
                                layer_attention(&mine, layer, rows.row_elements()).is_some(),
                                "{} layers, rank {rank}",
                                shape.layers
                            );
                        }
                        // the FP8 cache's cut reads the rank's shape as the host counts it: it runs exactly where every
                        // layer's program has its twin over the codes (the 31B's pair does)
                        let twins = mine.layers.iter().all(|layer| {
                            layer_attention(&mine, layer, rows.row_elements())
                                .is_some_and(|kernel| kernel.over_codes().is_some())
                        });
                        assert_eq!(
                            super::gemma4_fp8_cache_runs(&rank_shape),
                            twins,
                            "{} layers, rank {rank}",
                            shape.layers
                        );
                        if shape.layers == 60 {
                            assert!(twins, "the 31B's pair reads the FP8 cache");
                        }
                    }
                }
                if ranks == 3 {
                    three.push(counts);
                } else {
                    pairs.push(counts);
                }
            }
        }
        // three ranks: every size is cut in three sequence slices, no power of two, so every rank is refused by name; a
        // pair: E2B's one key head a kind and the 12B's one full key head cut both in two slices, every card all the
        // query heads, E4B and the 31B split every layer by key heads
        assert_eq!(three, vec![vec![None, None, None]; 4]);
        assert_eq!(
            pairs,
            [
                vec![Some(8), Some(8)],
                vec![Some(4), Some(4)],
                vec![Some(16), Some(16)],
                vec![Some(16), Some(16)]
            ]
        );
        // one card is the model whole, every size
        for (shape, _) in &closed {
            let whole = gemma4_rank_shape(shape, 0, 1).expect("one card");
            assert_eq!(whole, *shape);
        }
    }

    fn hash(name: &str, value: u8) -> ContentHash {
        ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
    }

    /// The image metadata of `block`, its sources one after another in name order (no weight bytes).
    pub(crate) fn metadata_of(block: &Gemma4Metadata) -> ResidentMetadata {
        let mut spans = Vec::new();
        let mut at = 0_u64;
        for name in gemma4_source_names(block) {
            let (dimensions, encoding) = gemma4_source_tensor(block, &name).expect("a name");
            let (.., length) = gemma4_destination(&name, &dimensions, encoding).expect("kept");
            spans.push(Gemma4SourceSpan {
                name,
                offset: at,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", 7),
            });
            at += length;
        }
        gemma4_resident_metadata(
            block.clone(),
            hash("tentaforge-model-snapshot", 1),
            &hash("tentaforge-model-source", 2),
            &spans,
        )
        .expect("the metadata")
    }

    /// **The residency's model of `metadata`, as the host's ledger reads it**: the image's manifest (one leaf digest a
    /// `TREE_CHUNK_BYTES` of each source, no weight bytes) read by `ShardModel::of_manifest` over the shape's facts, the
    /// one reading the placement prices a rank by and the rank's window is cut from.
    fn model_of(metadata: &ResidentMetadata) -> tenta_tensor_parallel::residency::ShardModel {
        tenta_tensor_parallel::residency::ShardModel::of_manifest(
            &manifest_of(metadata),
            &gemma4_facts(&metadata.shape),
        )
        .expect("the model")
    }

    /// **The image's manifest of `metadata`** (one leaf digest a `TREE_CHUNK_BYTES` of each source, no weight bytes).
    pub(crate) fn manifest_of(
        metadata: &ResidentMetadata,
    ) -> tenta_execution_artifact::ExecutionManifest {
        let profile = tenta_execution_artifact::resident_profiles()
            .expect("the registry")
            .iter()
            .find(|profile| profile.name == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME)
            .expect("the gemma4-text profile");
        let binding = tenta_execution_artifact::BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: hash("binding-schema", 7),
        };
        let leaves = metadata
            .sources
            .iter()
            .map(|source| {
                let count = source
                    .destination_length
                    .div_ceil(tenta_execution_artifact::TREE_CHUNK_BYTES);
                vec![[0_u8; 32]; count as usize]
            })
            .collect();
        tenta_execution_artifact::gemma4_manifest(metadata, &[], profile, &binding, leaves)
            .expect("the manifest")
    }

    /// **The whole model's byte at each byte of a rank's packed arena**: a synthetic arena whose every byte is its own
    /// position in the model's arena, packed as the window packs it, answered by range. `None` where the bytes
    /// `[local, local + length)` are not one run of the model's.
    struct Packed(Vec<(u64, u64, u64)>);

    impl Packed {
        fn of(window: &StageWindow) -> Self {
            let mut packed = 0;
            Self(
                window
                    .ranges()
                    .map(|(start, end)| {
                        let range = (packed, start, end);
                        packed += end - start;
                        range
                    })
                    .collect(),
            )
        }

        fn model_at(&self, local: u64, length: u64) -> Option<u64> {
            let at = self.0.partition_point(|(packed, ..)| *packed <= local);
            let (packed, start, end) = *self.0.get(at.checked_sub(1)?)?;
            let model = start + (local - packed);
            (model + length <= end).then_some(model)
        }
    }

    /// **Every plane the engine reads on a rank holds the whole model's slice it names, at the offset the rank's window
    /// gives** (the review of `03ee2ad02`, M1): over each closed shape's pair (E4B's and the 31B's split by key heads,
    /// E2B's and the 12B's in two sequence slices), the window cut by `ShardModel::rank_ranges` under the layered cut
    /// of the model the host's ledger reads (`ShardModel::of_manifest` over the image's manifest, the one reading the
    /// placement prices a rank by: the window's bytes are its `rank_weight_bytes`), and a synthetic arena whose bytes are their model positions,
    /// each row of the engine's fused query, key and value plane is its query or key head's row, each row of its output,
    /// gate, up and down its share's run of that row, and the embedding, the per-layer table and projection and each
    /// layer's per-layer planes the model's whole; the window holds the residency's bytes and no more.
    ///
    /// **Mutation caught:** the residency reading Gemma's row-major `Q4_0` as interleaved (the down's and the output's
    /// runs a 32-row group's), a rank's key rows cut from another key head, the output's columns at the model's stride,
    /// or a feed-forward share other than the residency's.
    #[test]
    fn every_plane_a_rank_reads_is_the_models_slice_at_its_window() {
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        let mut checked = Vec::new();
        for (index, (shape, block)) in closed.iter().enumerate() {
            let metadata = metadata_of(block);
            let model = model_of(&metadata);
            let sources = Sources {
                metadata: &metadata,
                constants_len: usize::MAX,
                widened: &[],
            };
            let source = |name: &str| {
                metadata
                    .sources
                    .iter()
                    .find(|source| source.name == name)
                    .expect("a source")
                    .destination_offset
            };
            for ranks in [2, 3] {
                for rank in 0..ranks {
                    // (a group cut in sequence slices of no power of two is refused by name: every three-card group;
                    // E2B's and the 12B's pairs are cut in two slices, each rank's output its share of the heads)
                    let Ok(heads) = super::gemma4_rank_places(shape, rank, ranks) else {
                        assert!(ranks == 3, "{index} rank {rank} of {ranks}");
                        continue;
                    };
                    checked.push((index, rank, ranks));
                    let window = gemma4_rank_window(&model, rank, ranks).expect("the window");
                    assert_eq!(
                        window.bytes(),
                        model
                            .rank_weight_bytes(
                                rank,
                                ranks,
                                tenta_tensor_parallel::residency::AttentionCut::Layered
                            )
                            .expect("the bytes")
                    );
                    let packed = Packed::of(&window);
                    let share = Gemma4Share {
                        rank,
                        ranks,
                        window,
                        bf16: false,
                    };
                    let whole_at = |plane: Plane, model_offset: u64, what: &str| {
                        let bytes = plane.rows as u64 * plane.row_bytes();
                        assert_eq!(
                            packed.model_at(plane.offset, bytes),
                            Some(model_offset),
                            "{what} on rank {rank} of {ranks}"
                        );
                    };
                    // rows `rows` of the model's plane at `at` (row bytes `row`), each at the local plane's next row
                    let rows_at = |local: u64,
                                   row: u64,
                                   at: u64,
                                   rows: std::ops::Range<usize>,
                                   what: &str| {
                        for (index, model_row) in rows.enumerate() {
                            assert_eq!(
                                packed.model_at(local + index as u64 * row, row),
                                Some(at + model_row as u64 * row),
                                "{what} row {model_row} on rank {rank} of {ranks}"
                            );
                        }
                    };
                    // every row's run of `columns` of the model's plane at `at`, packed at the local plane
                    let columns_at = |plane: Plane,
                                      at: u64,
                                      model_row: u64,
                                      columns: std::ops::Range<usize>,
                                      what: &str| {
                        let step = kernel_block_bytes(plane.kind) as u64;
                        let kept = (columns.len() / 256) as u64 * step;
                        let skipped = (columns.start / 256) as u64 * step;
                        assert_eq!(plane.row_bytes(), kept, "{what}");
                        for row in 0..plane.rows as u64 {
                            assert_eq!(
                                packed.model_at(plane.offset + row * kept, kept),
                                Some(at + row * model_row + skipped),
                                "{what} row {row} on rank {rank} of {ranks}"
                            );
                        }
                    };
                    let (embedding, per_layer) =
                        model_planes(&sources, block, Some(&share)).expect("the model's planes");
                    whole_at(embedding, source("token_embd.weight"), "the embedding");
                    if let Some((table, projection)) = per_layer {
                        whole_at(
                            table,
                            source(tenta_execution_artifact::GEMMA4_TABLE_SOURCE),
                            "the table",
                        );
                        whole_at(
                            projection,
                            source("per_layer_model_proj.weight"),
                            "the projection",
                        );
                    }
                    let hidden = block.hidden as usize;
                    let row_q4 = (hidden / 256 * kernel_block_bytes(Kind::Q40)) as u64;
                    for (layer, row) in block.layers.iter().enumerate() {
                        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
                        let planes =
                            layer_planes(&sources, block, layer, &heads[layer], Some(&share))
                                .expect("the layer's planes");
                        let head = row.head_width as usize;
                        let share_of = &heads[layer];
                        let (queries, keys) =
                            (share_of.query.len() * head, share_of.key.len() * head);
                        let key_rows = share_of.key.start * head..share_of.key.end * head;
                        rows_at(
                            planes.query.offset,
                            row_q4,
                            source(&name("attn_q.weight")),
                            share_of.query.start * head..share_of.query.end * head,
                            "the query",
                        );
                        let mut fused = queries;
                        if row.producer as usize == layer {
                            for projection in ["attn_k.weight", "attn_v.weight"] {
                                if projection == "attn_v.weight"
                                    && row.values
                                        == tenta_execution_artifact::GEMMA4_VALUES_FROM_KEYS
                                {
                                    continue;
                                }
                                rows_at(
                                    planes.query.offset + fused as u64 * row_q4,
                                    row_q4,
                                    source(&name(projection)),
                                    key_rows.clone(),
                                    projection,
                                );
                                fused += keys;
                            }
                        }
                        assert_eq!(planes.query.rows, fused, "layer {layer}");
                        let feed = model
                            .feed_forward_rows(&model.layers[layer], rank, ranks)
                            .expect("the residency's share");
                        rows_at(
                            planes.gate.offset,
                            row_q4,
                            source(&name("ffn_gate.weight")),
                            feed.clone(),
                            "the gate",
                        );
                        rows_at(
                            planes.up.offset,
                            row_q4,
                            source(&name("ffn_up.weight")),
                            feed.clone(),
                            "the up",
                        );
                        let model_row =
                            |columns: usize| (columns / 256 * kernel_block_bytes(Kind::Q40)) as u64;
                        columns_at(
                            planes.down,
                            source(&name("ffn_down.weight")),
                            model_row(row.feed_forward as usize),
                            feed,
                            "the down",
                        );
                        columns_at(
                            planes.output,
                            source(&name("attn_output.weight")),
                            model_row(block.query_heads as usize * head),
                            share_of.output.start * head..share_of.output.end * head,
                            "the output",
                        );
                        if let Some((input_gate, projection)) = planes.per_layer_input {
                            whole_at(
                                input_gate,
                                source(&name("inp_gate.weight")),
                                "the input gate",
                            );
                            whole_at(
                                projection,
                                source(&name("proj.weight")),
                                "the per-layer projection",
                            );
                        }
                    }
                }
            }
        }
        // the pairs that split every layer by key heads (E4B's and the 31B's); every other group has a layer cut in
        // sequence slices, refused by name until its programs run
        assert_eq!(
            checked,
            [
                (0, 0, 2),
                (0, 1, 2),
                (1, 0, 2),
                (1, 1, 2),
                (2, 0, 2),
                (2, 1, 2),
                (3, 0, 2),
                (3, 1, 2)
            ]
        );
    }

    /// A plane of `kind` for [`bf16_widening`]: only its kind is read.
    fn widened_plane(kind: Kind) -> Plane {
        Plane {
            offset: 0,
            rows: 32,
            columns: 256,
            kind,
            head: false,
            resident: kind == Kind::Bf16,
        }
    }

    /// **Every plane but the head chooses the `BF16` widening** (the review of `2c1b4f012`, 2026-12-16): a mixed file of
    /// `Q4_0` layers and `Q6_K` tables whose one `BF16` plane is a layer's per-layer input gate, holding 2.0, takes
    /// `2^8`; at the heads' `2^16` its 2.0 would narrow to 65,504 and read back as 0.9995.
    ///
    /// **Mutation caught:** the widening chosen from the query, output, gate, up and down planes alone (the reviewed
    /// rule) answers zero here.
    #[test]
    fn a_bf16_input_gate_alone_takes_the_layers_widening() {
        let planes = [
            widened_plane(Kind::Q6),
            widened_plane(Kind::Q40),
            widened_plane(Kind::Q40),
            widened_plane(Kind::Bf16),
        ];
        let maxima = [None, None, None, Some((0x4000, 0))];
        let widen = bf16_widening(&planes, &maxima, |at, _| format!("plane {at}")).expect("fits");
        assert_eq!(widen, GEMMA4_BF16_WIDEN);
        assert_eq!(f32::from_bits(widen), 256.0);
    }

    /// **The head alone keeps `2^16` where it fits, and a plane past a scale's range lowers it** (2026-12-16): the
    /// Quark head's 0.96875 keeps zero (`2^16`); a head of 2.0 alone takes `2^14`; a layer plane of 300 among `BF16`
    /// layers takes `2^7`; an infinity, or 70,000 (past half precision at every scale), is refused by its name.
    ///
    /// **Mutation caught:** a scale that is not lowered saturates the 300 (`2^8` answered); the refusal's name
    /// dropped.
    #[test]
    fn a_planes_magnitude_lowers_the_widening_or_refuses_it_by_name() {
        let head = [widened_plane(Kind::Bf16), widened_plane(Kind::Mxfp4)];
        let name = |at: usize, _| format!("plane {at}");
        assert_eq!(
            bf16_widening(&head, &[Some((0x3f78, 0)), None], name).expect("fits"),
            0
        );
        assert_eq!(
            f32::from_bits(bf16_widening(&head, &[Some((0x4000, 0)), None], name).expect("fits")),
            16_384.0
        );
        let layers = [widened_plane(Kind::Bf16), widened_plane(Kind::Bf16)];
        // 300 is 0x4396 in BF16
        assert_eq!(
            f32::from_bits(
                bf16_widening(&layers, &[Some((0x3f80, 0)), Some((0x4396, 0))], name)
                    .expect("fits")
            ),
            128.0
        );
        let infinity = bf16_widening(&layers, &[Some((0x3f80, 0)), Some((0x7f80, 0))], name)
            .expect_err("an infinity");
        assert!(
            infinity.to_string().contains("`plane 1` holds an infinity"),
            "{infinity}"
        );
        // 70,000 is about 0x4789 in BF16
        let past = bf16_widening(&layers, &[Some((0x4789, 0)), Some((0x3f80, 0))], name)
            .expect_err("past every scale");
        assert!(past.to_string().contains("`plane 0` reaches"), "{past}");
    }

    /// **A refusal names the source a row lies in** (the review of `1bff18cf7`): an owning layer's fused plane of 4,096
    /// query, 1,024 key and 1,024 value rows names its key at row 4,096 and its value at its last row; a whole plane names
    /// itself.
    ///
    /// **Mutation caught:** the plane named by its first source (the query) answers `attn_q` for the key's row.
    #[test]
    fn a_widenings_refusal_names_the_rows_own_source() {
        let fused = [
            ("blk.0.attn_q.weight".to_string(), 4_096),
            ("blk.0.attn_k.weight".to_string(), 1_024),
            ("blk.0.attn_v.weight".to_string(), 1_024),
        ];
        assert_eq!(source_at(&fused, 4_095), "blk.0.attn_q.weight");
        assert_eq!(source_at(&fused, 4_096), "blk.0.attn_k.weight");
        assert_eq!(source_at(&fused, 6_143), "blk.0.attn_v.weight");
        let whole = [("blk.0.ffn_down.weight".to_string(), usize::MAX)];
        assert_eq!(source_at(&whole, 3_000), "blk.0.ffn_down.weight");
        let layers = [widened_plane(Kind::Bf16), widened_plane(Kind::Bf16)];
        let parts = [whole.to_vec(), fused.to_vec()];
        let refused = bf16_widening(
            &layers,
            &[Some((0x3f80, 0)), Some((0x7fc0, 5_000))],
            |at, row| source_at(&parts[at], row).to_string(),
        )
        .expect_err("a NaN");
        assert!(
            refused.to_string().contains("`blk.0.attn_k.weight` holds"),
            "{refused}"
        );
    }

    /// **A rank's plane is read where its window packs it**: rows as one run, a share of columns as one plane of
    /// every row's run, and a window that does not pack them (the whole stage, the other rank's runs between) refused.
    ///
    /// **Mutation caught:** a column share read at the model's row stride, or its first row's run taken alone.
    #[test]
    fn a_ranks_planes_are_where_its_window_packs_them() {
        let step = kernel_block_bytes(Kind::Q40) as u64;
        // four rows of four steps, then a replicated plane of two rows
        let plane = Plane {
            offset: 0,
            rows: 4,
            columns: 1024,
            kind: Kind::Q40,
            head: false,
            resident: false,
        };
        let row = 4 * step;
        let arena = 4 * row + 2 * row;
        let stage = StageWindow::of(&[0, arena], 0..1, arena).expect("the stage");
        // rank 1 of a pair: steps 2..4 of every row, and the replicated plane
        let mut ranges: Vec<(u64, u64)> = (0..4)
            .map(|at| (at * row + 2 * step, at * row + 4 * step))
            .collect();
        ranges.push((4 * row, arena));
        let window = stage.narrowed(&ranges).expect("the window");
        let share = Gemma4Share {
            rank: 1,
            ranks: 2,
            window,
            bf16: false,
        };
        let columns = held_columns(plane, 512..1024, Some(&share)).expect("packed");
        assert_eq!((columns.offset, columns.columns, columns.rows), (0, 512, 4));
        let replicated = Plane {
            offset: 4 * row,
            rows: 2,
            ..plane
        };
        assert_eq!(
            held(replicated, Some(&share)).expect("held").offset,
            8 * step
        );
        assert_eq!(
            held(plane.rows_of(1..2), Some(&share))
                .ok()
                .map(|p| p.offset),
            None
        );
        assert!(held_columns(plane, 0..512, Some(&share)).is_err());
        let whole = Gemma4Share {
            window: stage,
            ..share
        };
        assert!(held_columns(plane, 512..1024, Some(&whole)).is_err());
        assert!(held_columns(plane, 512..1024, None).is_err());
        assert_eq!(held_columns(plane, 0..1024, None).expect("whole").offset, 0);
    }

    /// **A rank's columns of a resident plane are one run a group of 32 rows** (ADR-0012 amendment of 2026-12-07, the
    /// group's note): the release's MXFP4 rows lie interleaved in groups whose steps are step-major, so a share of the
    /// columns is each group's run of its steps, packed as the interleaved plane of those columns; rows that are not
    /// whole groups are refused by name.
    ///
    /// **Mutation caught:** a resident share's packing checked a row at a time (the row-major stride), which refuses
    /// every window the residency cuts, or a resident plane of a partial group admitted.
    #[test]
    fn a_ranks_resident_columns_are_one_run_a_group() {
        let step = kernel_block_bytes(Kind::Mxfp4) as u64;
        // two groups of 32 rows, four steps a row
        let plane = Plane {
            offset: 0,
            rows: 64,
            columns: 1024,
            kind: Kind::Mxfp4,
            head: false,
            resident: true,
        };
        let group = 32 * 4 * step;
        let arena = 2 * group;
        let stage = StageWindow::of(&[0, arena], 0..1, arena).expect("the stage");
        // rank 1 of a pair: steps 2..4 of each group, its 32 rows' blocks of a step adjacent
        let ranges: Vec<(u64, u64)> = (0..2)
            .map(|at| (at * group + 2 * 32 * step, at * group + 4 * 32 * step))
            .collect();
        let window = stage.narrowed(&ranges).expect("the window");
        let share = Gemma4Share {
            rank: 1,
            ranks: 2,
            window,
            bf16: false,
        };
        let columns = held_columns(plane, 512..1024, Some(&share)).expect("packed");
        assert_eq!(
            (columns.offset, columns.columns, columns.rows),
            (0, 512, 64)
        );
        assert!(held_columns(plane, 0..512, Some(&share)).is_err());
        let partial = Plane { rows: 48, ..plane };
        let refusal = held_columns(partial, 512..1024, Some(&share)).expect_err("a partial group");
        assert!(refusal.to_string().contains(super::RESIDENT_RANK_REFUSED));
        assert!(held(partial, Some(&share)).is_err());
    }

    /// **A rank's columns of an affine plane are one run a group too** (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11): an MLX
    /// release's plane stores a group's 128-column steps step-major, so 256 columns are two of its steps, and rank 1 of
    /// a pair keeps steps 4..8 of each group's eight, packed as the affine plane of those columns.
    ///
    /// **Mutation caught:** a 256-column run counted as one affine step.
    #[test]
    fn a_ranks_affine_columns_are_two_steps_a_column_block() {
        let layout = tenta_execution_artifact::AffineResident::new(4, 64).expect("a setting");
        let kind = Kind::Affine(layout);
        let step = kernel_block_bytes(kind) as u64;
        // two groups of 32 rows, eight 128-column steps a row
        let plane = Plane {
            offset: 0,
            rows: 64,
            columns: 1024,
            kind,
            head: false,
            resident: true,
        };
        let group = 32 * 8 * step;
        let arena = 2 * group;
        let stage = StageWindow::of(&[0, arena], 0..1, arena).expect("the stage");
        let ranges: Vec<(u64, u64)> = (0..2)
            .map(|at| (at * group + 4 * 32 * step, at * group + 8 * 32 * step))
            .collect();
        let window = stage.narrowed(&ranges).expect("the window");
        let share = Gemma4Share {
            rank: 1,
            ranks: 2,
            window,
            bf16: false,
        };
        assert_eq!(plane.row_bytes(), 8 * step);
        let columns = held_columns(plane, 512..1024, Some(&share)).expect("packed");
        assert_eq!(
            (columns.offset, columns.columns, columns.rows),
            (0, 512, 64)
        );
        assert!(held_columns(plane, 0..512, Some(&share)).is_err());
    }

    /// **A rank's FP8 prompt buffers are priced over its own planes** (ADR-0016 amendment of 2026-12-07, the group's
    /// note): over every closed shape a pair cuts, each rank's tile, scales and maxima are twice the whole card's (a
    /// rank holds its wide wave whole; a whole card holds the floor word's and maps the wide wave's as the pass scratch
    /// record, ADR-0067 amendment of 2026-12-08) and its MXFP4 reference bytes fewer than the whole card's (a rank's `Q4_0` split region is its own
    /// planes' widest, which may pass the whole card's: a share of fewer rows is cut into more parts).
    ///
    /// **Mutation caught:** a rank priced over the whole model's planes, or its share's rows dropped from the count.
    #[test]
    fn a_ranks_fp8_prompt_bytes_are_its_own_planes() {
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        let mut priced = 0;
        for (shape, block) in &closed {
            use super::Fp8Plane::{Referenced, Split};
            let (all, none) = (&|_: &str| Referenced, &|_: &str| Split(256));
            // (a release that keeps its attention in `Q4_0` beside MXFP4 feed-forwards)
            let feed_forwards = &|name: &str| {
                if name.contains(".ffn_") {
                    Referenced
                } else {
                    Split(256)
                }
            };
            let Ok(whole) = super::gemma4_rank_fp8_prompt_bytes(block, shape, (0, 1), all) else {
                continue;
            };
            let whole_q4 = super::gemma4_rank_fp8_prompt_bytes(block, shape, (0, 1), none)
                .expect("a whole card's Q4_0 buffers");
            for rank in 0..2 {
                let (Ok(mine), Ok(mine_q4), Ok(mixed)) = (
                    super::gemma4_rank_fp8_prompt_bytes(block, shape, (rank, 2), all),
                    super::gemma4_rank_fp8_prompt_bytes(block, shape, (rank, 2), none),
                    super::gemma4_rank_fp8_prompt_bytes(block, shape, (rank, 2), feed_forwards),
                ) else {
                    continue;
                };
                // (a pair's rank's tiles hold the wide wave, a whole card's the floor word)
                let doubled = |bytes: &[usize]| bytes.iter().map(|b| 2 * b).collect::<Vec<_>>();
                assert_eq!(mine.len(), whole.len(), "{} layers", shape.layers);
                assert_eq!(mine[..3], doubled(&whole[..3]), "{} layers", shape.layers);
                assert!(mine[3] < whole[3], "{} layers rank {rank}", shape.layers);
                assert_eq!(
                    mine_q4[..3],
                    doubled(&whole_q4[..3]),
                    "{} layers",
                    shape.layers
                );
                // **a mixed release prices both**: the feed-forwards' references and the attention's split region
                assert_eq!(mixed.len(), 5, "{} layers rank {rank}", shape.layers);
                assert!(
                    0 < mixed[3] && mixed[3] < mine[3],
                    "{} layers rank {rank}",
                    shape.layers
                );
                assert!(
                    0 < mixed[4] && mixed[4] <= mine_q4[3],
                    "{} layers rank {rank}",
                    shape.layers
                );
                priced += 1;
            }
        }
        assert!(
            priced >= 2,
            "a pair's ranks of some closed shape are priced"
        );
    }
}

#[cfg(test)]
mod wave_tests {
    use super::{
        GEMMA4_HEAD_ROWS, GEMMA4_RINGS, GEMMA4_WAVE_ROWS, GEMMA4_WIDE_WAVE_ROWS, Gemma4Run,
        WaveTerms, dense_geometry_of, gemma4_lanes, wave_ends,
    };
    use tenta_pool_runtime::KvRows;
    use tenta_schedule::shared_kv::RowsRead;

    #[test]
    fn muse_charges_three_permanent_buffers_for_the_widest_pass_even_on_the_exact_road() {
        let muse = tenta_execution_artifact::muse_glimmer_30b_block();
        let shape = muse.model_shape().expect("Muse shape");
        let block = super::muse::as_gemma4(&muse);
        let figures = super::Figures::of(&block);
        for ranks in [1, 2] {
            let waves = super::Gemma4Waves::of(&shape, ranks, true);
            assert_eq!(waves.permanent, if ranks == 1 { 256 } else { 512 });
            assert_eq!(
                waves.activations(&figures),
                Some([512 * 19_968, 512 * 4, 512 * 78 * 4])
            );
            let price = |waves| {
                super::gemma4_working_set_of(
                    &block,
                    &shape,
                    4096,
                    (1, 65536),
                    waves,
                    &[],
                    (4096, (16, 1)),
                )
                .expect("working set")
            };
            let without = price(super::Gemma4Waves {
                muse: false,
                ..waves
            });
            let with = price(waves);
            assert_eq!(with.allocations - without.allocations, 3);
            assert_eq!(with.bytes - without.bytes, 10_223_616 + 4096 + 159_744);
            assert_eq!(with.budgeted - without.budgeted, 7 * 2_097_152);
            assert_eq!(with.host_held_bytes, without.host_held_bytes);
        }
        for (shape, block) in tenta_execution_artifact::gemma4_text_shapes().expect("Gemma shapes")
        {
            assert!(!super::muse::reads_as_muse(&block));
            let waves = super::Gemma4Waves::of(&shape, 1, false);
            assert_eq!(waves.activations(&super::Figures::of(&block)), None);
        }
    }

    fn rows(runs: &[Gemma4Run<'_>]) -> Vec<(usize, usize, u32)> {
        runs.iter()
            .enumerate()
            .flat_map(|(index, run)| {
                run.tokens
                    .iter()
                    .enumerate()
                    .map(move |(offset, token)| (index, run.first + offset, *token))
            })
            .collect()
    }

    fn run(tokens: &[u32], first: usize, logits: RowsRead) -> Gemma4Run<'_> {
        Gemma4Run {
            tables: vec![0],
            held: first,
            mapped: first + tokens.len(),
            tokens,
            first,
            logits,
        }
    }

    /// **With the rings on a served Gemma 4 pool is laid out by its lanes** (ADR-0069 amendment of 2026-12-05, the
    /// switch): on every closed shape the model's lanes, a full lane and a ring lane at least, every row read from a
    /// slot of its lane within the lanes' width (an arena a slot, fewer arenas than rows), and the priced block table
    /// the bytes the cut's table writes for the seats' lane regions.
    ///
    /// **Mutation caught:** rings off, a row past the lanes' width, or a block table priced for the seats alone.
    #[test]
    fn with_the_rings_on_a_gemma4_pool_is_laid_out_by_its_lanes() {
        const { assert!(GEMMA4_RINGS) };
        for (shape, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let rows = KvRows::of(&shape).expect("rows");
            let lanes = gemma4_lanes(&rows);
            assert_eq!(lanes, rows.lanes());
            assert!(lanes.lanes().len() > 1);
            assert!(lanes.lanes().iter().any(|lane| lane.window.is_none()));
            assert!(lanes.lanes().iter().any(|lane| lane.window.is_some()));
            assert!(lanes.width() < rows.rows());
            for row in 0..rows.rows() {
                let (lane, slot) = lanes.of_row(row).expect("a lane");
                assert!(lane < lanes.lanes().len() && slot < lanes.width());
            }
            for (seats, window) in [(1, 4_096), (8, 32_768), (32, 131_072)] {
                let regions = seats * lanes.lanes().len();
                let geometry =
                    dense_geometry_of(regions, window, rows.row_elements()).expect("a geometry");
                let table = tenta_cache::BlockTable::pooled(geometry, 64).expect("a table");
                assert_eq!(
                    tenta_pool_runtime::block_table_bytes(
                        seats,
                        lanes.lanes().len(),
                        window,
                        crate::kernels::chunk::KV_BLOCK_POSITIONS
                    )
                    .expect("priced"),
                    table.to_le_bytes().len() as u64
                );
            }
        }
    }

    /// **A wave ends at its rows or at the head's rows read**: a served chunk of 256 is one wave, a prompt past it
    /// two; a verify run reading every row is cut at the head's rows, and a decode row beside it goes on in the wave
    /// whose reads leave it room.
    ///
    /// **Mutation caught:** the cut on rows read left out (a wave reading past the head's rows), or a wave cut one row
    /// late (`>` for `==` on the rows).
    #[test]
    fn a_wave_ends_at_its_rows_or_at_the_heads_rows_read() {
        let chunk = vec![7_u32; GEMMA4_WAVE_ROWS];
        let runs = [run(&chunk, 0, RowsRead::Last)];
        assert_eq!(
            wave_ends(&runs, &rows(&runs), false),
            vec![GEMMA4_WAVE_ROWS]
        );
        let prompt = vec![7_u32; GEMMA4_WAVE_ROWS + 3];
        let runs = [run(&prompt, 40, RowsRead::Last)];
        assert_eq!(
            wave_ends(&runs, &rows(&runs), false),
            vec![GEMMA4_WAVE_ROWS, GEMMA4_WAVE_ROWS + 3]
        );
        let verify = vec![7_u32; GEMMA4_HEAD_ROWS + 5];
        let one = [9_u32];
        let runs = [
            run(&verify, 10, RowsRead::Every),
            run(&one, 3, RowsRead::Last),
        ];
        assert_eq!(
            wave_ends(&runs, &rows(&runs), false),
            vec![GEMMA4_HEAD_ROWS, GEMMA4_HEAD_ROWS + 6]
        );
        let quiet = vec![7_u32; GEMMA4_HEAD_ROWS + 5];
        let runs = [run(&quiet, 0, RowsRead::None), run(&one, 3, RowsRead::Last)];
        assert_eq!(
            wave_ends(&runs, &rows(&runs), false),
            vec![GEMMA4_HEAD_ROWS + 6]
        );
        assert!(wave_ends(&[], &[], false).is_empty());
    }

    /// **An offered budget is taken whatever buffers are mapped** (ABI 80): a prompt call of a word or less may stop at a
    /// layer's end on a word's buffers and on the wide wave's, which every server holds that has written a prompt alone.
    /// Two words, two runs, a run that reads every row, a drawn or staged one, a rank, a drafter and an instrument may not.
    ///
    /// **Mutation caught:** the mapped rows asked (`wide` refused, as the engine did until 2026-12-25: behind the first
    /// prompt written alone no budget was taken, until the pool wanted the buffers back).
    #[test]
    fn a_budget_is_taken_whatever_buffers_are_mapped() {
        let terms = WaveTerms {
            mapped_rows: GEMMA4_WAVE_ROWS,
            prompt_word: true,
            kept_rows: GEMMA4_WAVE_ROWS,
            ranks: 1,
            drafter: false,
            instrument: false,
        };
        let tokens = vec![7_u32; 2 * GEMMA4_WAVE_ROWS];
        let of = |terms: WaveTerms, runs: &[Gemma4Run<'_>], staged: bool, drawn: bool| {
            terms.waves_of(runs, &rows(runs), staged, drawn).1
        };
        for mapped_rows in [GEMMA4_WAVE_ROWS, GEMMA4_WIDE_WAVE_ROWS] {
            let terms = WaveTerms {
                mapped_rows,
                ..terms
            };
            for count in [1, 40, GEMMA4_WAVE_ROWS] {
                for logits in [RowsRead::Last, RowsRead::None] {
                    let runs = [run(&tokens[..count], 512, logits)];
                    assert!(of(terms, &runs, false, false), "{mapped_rows} {count}");
                    assert!(!of(terms, &runs, true, false) && !of(terms, &runs, false, true));
                    let others = [
                        WaveTerms { ranks: 2, ..terms },
                        WaveTerms {
                            drafter: true,
                            ..terms
                        },
                        WaveTerms {
                            instrument: true,
                            ..terms
                        },
                    ];
                    assert!(others.iter().all(|own| !of(*own, &runs, false, false)));
                }
            }
            let word = || run(&tokens[..40], 0, RowsRead::Last);
            assert!(!of(terms, &[word(), word()], false, false));
            assert!(!of(terms, &[run(&tokens, 0, RowsRead::Last)], false, false));
            assert!(!of(
                terms,
                &[run(&tokens[..4], 0, RowsRead::Every)],
                false,
                false
            ));
        }
    }

    /// **A lone prompt's wide waves are cut on the word grid**: two whole words are one wave, a word and a part of one
    /// two waves cut where the word ends, three words a wide wave and a word; narrow, every case is cut a word a wave.
    ///
    /// **Mutation caught:** a wide wave taken with fewer than its rows left (a cut off the word grid, so a part's rows
    /// would run another product than their own word's pass), or `wide` ignored.
    #[test]
    fn a_wide_wave_takes_two_whole_words_and_is_cut_on_their_grid() {
        let word = GEMMA4_WAVE_ROWS;
        for (tokens, wide, ends) in [
            (2 * word, true, vec![2 * word]),
            (2 * word, false, vec![word, 2 * word]),
            (word + 40, true, vec![word, word + 40]),
            (3 * word, true, vec![2 * word, 3 * word]),
            (2 * word - 1, true, vec![word, 2 * word - 1]),
        ] {
            let prompt = vec![7_u32; tokens];
            let runs = [run(&prompt, 0, RowsRead::Last)];
            assert_eq!(
                wave_ends(&runs, &rows(&runs), wide),
                ends,
                "{tokens} {wide}"
            );
        }
    }
}

#[cfg(test)]
mod split_tests {
    use super::{
        mxfp4_w4a8_rows, mxfp4_w4a8_takes_rows, q4_0_w4a8_parts, q4_0_w4a8_split_bytes,
        q4_0_w4a8_split_word,
    };
    use crate::kernels::product::{Product, matrix_product, w4a8_product};
    use crate::kernels::resident::{Kind, row_major};

    /// **The 112-row workgroups take the planes that 128-row groups leave a processor short**: the 31B's 5,376 rows (a
    /// wide wave's 96 groups three to each of 32 processors, against 84) and a rank's half of them, and 21,504 (384
    /// against 336, twelve 112-row groups to a processor against eleven of 128); not the 16,384- and 18,432-row query
    /// planes nor the 8,192-row ones (no whole 112-row groups), nor 4,096 (64 groups of 128 fill the card evenly).
    /// The grid is the 128-row product's mode 0 alone, its workgroups `rows / 112` a token tile.
    ///
    /// **Mutation caught.** The fullest processor's rows read by its groups alone (not their rows) takes every plane
    /// with whole 112-row groups; accumulation not refused hands an adding product a program that stores.
    #[test]
    fn the_narrow_planes_take_112_row_workgroups() {
        assert!(mxfp4_w4a8_takes_rows(5376));
        assert!(mxfp4_w4a8_takes_rows(2688));
        assert!(mxfp4_w4a8_takes_rows(21_504));
        for rows in [16_384, 18_432, 8192, 4096, 0, 112] {
            assert!(!mxfp4_w4a8_takes_rows(rows), "{rows}");
        }
        let product = |rows: usize, tokens: usize, accumulate: bool| {
            let half = matrix_product(Product {
                plane: row_major(0, rows, 21_504, Kind::Mxfp4),
                weights: 1 << 20,
                scales: 0,
                output: 2 << 20,
                activation: 3 << 20,
                tokens,
                residual: 0,
                accumulate,
                narrow_long: false,
            })
            .expect("a tile");
            w4a8_product(&half, 4 << 20, 5 << 20, 6 << 20).expect("W4A8")
        };
        assert_eq!(mxfp4_w4a8_rows(&product(5376, 256, false)), Some(48));
        assert_eq!(mxfp4_w4a8_rows(&product(5376, 512, false)), Some(96));
        assert_eq!(mxfp4_w4a8_rows(&product(16_384, 512, false)), None);
        let mut adding = product(5376, 512, false);
        adding.arguments.push((0x50, 1));
        assert_eq!(mxfp4_w4a8_rows(&adding), None);
        let mut gated = product(5376, 512, false);
        gated.arguments.push((0x48, 2));
        assert_eq!(mxfp4_w4a8_rows(&gated), None);
    }

    /// **Gemma 4 31B's planes split by their rows on gfx1201's 64 units**: the 5,376-row planes (down, a sliding and
    /// a full layer's O; 42 row groups) in three parts, the wide planes (gate and up, the queries, keys and values) whole;
    /// a word's starts are `steps · p / 3`, and a plane that keeps one part takes no region.
    ///
    /// **Mutation caught.** A rule of two parts (84 groups in two rounds, no gain) or a split of the wide planes moves a
    /// count; a start off by a step moves the word.
    #[test]
    fn the_narrow_planes_split_in_three_and_the_wide_ones_stay_whole() {
        assert_eq!(q4_0_w4a8_parts(5376, 84), 3);
        assert_eq!(q4_0_w4a8_parts(5376, 64), 3);
        assert_eq!(q4_0_w4a8_parts(5376, 32), 3);
        assert_eq!(q4_0_w4a8_parts(21504, 21), 1);
        assert_eq!(q4_0_w4a8_parts(16384, 21), 1);
        assert_eq!(q4_0_w4a8_parts(8192, 21), 1);
        // a step a part at least
        assert_eq!(q4_0_w4a8_parts(256, 2), 2);
        assert_eq!(q4_0_w4a8_parts(256, 1), 1);
        assert_eq!(q4_0_w4a8_split_word(3, 84), 3 << 24 | 28 | 56 << 8);
        assert_eq!(q4_0_w4a8_split_word(3, 32), 3 << 24 | 10 | 21 << 8);
        assert_eq!(q4_0_w4a8_split_word(1, 84), 1 << 24);
        assert_eq!(q4_0_w4a8_split_bytes(21504, 21, 256), 0);
        assert_eq!(
            q4_0_w4a8_split_bytes(5376, 84, 256),
            65_536 + 42 * 8 * 3 * 16_384
        );
        // a wide wave's two token tiles take a slot each
        assert_eq!(
            q4_0_w4a8_split_bytes(5376, 84, 512),
            65_536 + 2 * 42 * 8 * 3 * 16_384
        );
    }
}

#[cfg(test)]
mod spread_parts_tests {
    use super::{LayerProgram, spread_of_programs, spread_parts};
    use crate::emitter::gemma4_program::Gemma4Kernel;

    /// **A group that cuts its kinds differently walks each kind's programs in its own part of the spread region**
    /// (ADR-0049 amendment of 2026-12-12, each kind by its own rule): the 12B pair's sliced full layers at the block's
    /// sixteen query heads from the region's start, its key-head sliding layers at their eight from the first part's
    /// page-rounded end; a load of one cut keeps one part at the block's heads, as before.
    ///
    /// **Mutation caught:** the key-head part at the region's start (the two programs' counters shared again: the 12B
    /// pair's 129-row wave never finished on the card), or a second part priced at the block's heads or not at all.
    #[test]
    fn a_mixed_cut_walks_each_kind_in_its_own_spread_part() {
        let sliced = LayerProgram {
            program: Gemma4Kernel::AttentionTiledFullQ16Kv1,
            query_heads: 16,
            sliced: true,
        };
        let keys = LayerProgram {
            program: Gemma4Kernel::AttentionTiledSlidingQ8Kv4,
            query_heads: 8,
            sliced: false,
        };
        assert_eq!(
            spread_parts(16, &[sliced, sliced]),
            (spread_of_programs(16, &[sliced.program]), 0)
        );
        assert_eq!(
            spread_parts(16, &[keys, keys]),
            (spread_of_programs(16, &[keys.program]), 0)
        );
        let (bytes, at) = spread_parts(16, &[keys, sliced, keys]);
        assert_eq!(
            at,
            spread_of_programs(16, &[sliced.program]).next_multiple_of(4096)
        );
        assert!(at > 0);
        assert_eq!(bytes, at + spread_of_programs(8, &[keys.program]));
    }
}

#[cfg(test)]
mod head_split_tests {
    use super::{
        gemma4_head_buffer_bytes, gemma4_head_rows_bytes, gemma4_head_shares, gemma4_head_tile,
    };
    use crate::kernels::program::Program;
    use crate::kernels::q4k_int8::{
        Int8Activations, q4k_int8_direct_with_stride, q4k_int8_product_on,
    };
    use crate::kernels::resident::{Kind, row_major};

    /// **Muse Glimmer's untied head splits over a pair in its direct product's 32-row workgroups**: 202,048 rows are
    /// 6,314 of them, 3,157 a rank, where the tied `Q6_K` head's 128-row tiles do not divide it (so the Q6 rule never
    /// split it); Gemma 4's tied head keeps its 128-row halves, one card and a head of no tile split nothing, and the
    /// buffer of whole rows is priced only where the head splits.
    ///
    /// **Mutation caught.** Muse's head cut in the Q6 tiles (no share), the Q6 rule taking a Muse model (its shares
    /// `None`), or the buffer priced for a head that stays whole.
    #[test]
    fn muse_glimmers_head_halves_in_whole_direct_workgroups() {
        assert_eq!(gemma4_head_tile(true, false), Some(32));
        assert_eq!(gemma4_head_tile(true, true), Some(32));
        assert_eq!(gemma4_head_tile(false, true), Some(128));
        assert_eq!(gemma4_head_tile(false, false), None);
        assert_eq!(
            gemma4_head_shares(202_048, gemma4_head_tile(true, false), 2),
            Some(vec![0..101_024, 101_024..202_048])
        );
        assert_eq!(gemma4_head_shares(202_048, Some(128), 2), None);
        assert_eq!(gemma4_head_shares(202_048, Some(32), 1), None);
        assert_eq!(gemma4_head_shares(202_048, None, 2), None);
        assert_eq!(
            gemma4_head_shares(262_144, gemma4_head_tile(false, true), 2),
            Some(vec![0..131_072, 131_072..262_144])
        );
        let buffer = gemma4_head_buffer_bytes(202_048);
        assert!(buffer >= 64 * 202_048 * 4, "{buffer}");
        assert_eq!(gemma4_head_rows_bytes(202_048, Some(32), 2), buffer);
        assert_eq!(gemma4_head_rows_bytes(202_048, None, 2), 0);
        assert_eq!(gemma4_head_rows_bytes(202_048, Some(32), 1), 0);
    }

    /// **A share of the head writes its rows at their place in whole rows**: the direct product over a rank's 101,024
    /// rows runs 3,157 workgroups a token tile and, told the vocabulary, carries it as its output stride beside its 26
    /// contraction steps; the tiled programs, which read that half as their rows, are refused it.
    ///
    /// **Mutation caught.** The stride written over the steps, or a tiled program handed a stride it would read as rows.
    #[test]
    fn a_heads_share_writes_whole_rows_apart() {
        let plane = row_major(0, 101_024, 6656, Kind::Q4);
        let activations = Int8Activations {
            codes: 1 << 20,
            scales: 2 << 20,
            sums: 3 << 20,
        };
        let direct = q4k_int8_product_on(
            Program::Q4kInt8D16,
            plane,
            4 << 20,
            5 << 20,
            activations,
            (16, 1),
        )
        .expect("the direct tile");
        assert_eq!(direct.workgroups, 3157);
        let word = |dispatch: &crate::kernels::program::Dispatch| {
            dispatch
                .arguments
                .iter()
                .find(|(at, _)| *at == 24)
                .map(|(_, word)| *word)
        };
        assert_eq!(word(&direct), Some(26 | (101_024 << 32)));
        let strided = q4k_int8_direct_with_stride(direct, 202_048).expect("the direct tile");
        assert_eq!(word(&strided), Some(26 | (202_048 << 32)));
        let tiled = q4k_int8_product_on(
            Program::Q4kInt8T32,
            row_major(0, 101_024 - 32, 6656, Kind::Q4),
            4 << 20,
            5 << 20,
            activations,
            (32, 1),
        )
        .expect("a tiled product");
        assert!(q4k_int8_direct_with_stride(tiled, 202_048).is_none());
    }
}

#[cfg(test)]
mod compact_tests {
    use super::*;
    use crate::kernels::precision::TokenInt8;

    const SIZE: usize = 128 * 144;
    fn planes() -> Vec<Plane> {
        (0..7)
            .map(|i| Plane {
                offset: (i * SIZE) as u64,
                rows: 128,
                columns: 256,
                kind: Kind::Q4,
                head: i == 1,
                resident: false,
            })
            .collect()
    }

    #[test]
    fn compact_rejects_bad_extents_protected_aliases_and_short_scratch() {
        let check = |p: &[Plane], gate, up| compact_preflight(p, (SIZE * 7) as u64, gate, up);
        assert!(check(&planes(), SIZE, 1024).is_ok());
        assert!(check(&planes(), 1, 1024).is_err());
        assert!(check(&planes(), SIZE, 1023).is_err());
        for offset in [
            0,
            SIZE as u64,
            2 * SIZE as u64,
            6 * SIZE as u64 + 16,
            u64::MAX,
        ] {
            let mut p = planes();
            p[6].offset = offset;
            assert!(check(&p, SIZE, 1024).is_err());
        }
        for (rows, columns) in [(0, 256), (32, 256), (128, 257), (usize::MAX, 512)] {
            let mut p = planes();
            p[2].rows = rows;
            p[2].columns = columns;
            assert!(check(&p, SIZE, 1024).is_err());
        }
    }

    #[test]
    fn compact_only_for_both_admitted_passes() {
        for prompt in [false, true] {
            for decode in [false, true] {
                let mut layout = MuseLayout::Pending(planes());
                layout
                    .admit(TokenInt8 { prompt, decode }, (SIZE * 7) as u64, SIZE, 1024)
                    .unwrap();
                layout
                    .finish(|_, compact| {
                        assert_eq!(compact, prompt && decode);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(matches!(layout, MuseLayout::Compact), prompt && decode);
                assert!(layout.finish(|_, _| panic!("second write")).is_err());
            }
        }
    }

    #[test]
    fn compact_failed_transform_copy_or_wait_is_terminal() {
        for fail in 0..=5 {
            let mut layout = MuseLayout::Pending(planes());
            layout
                .admit(
                    TokenInt8 {
                        prompt: true,
                        decode: true,
                    },
                    (SIZE * 7) as u64,
                    SIZE,
                    1024,
                )
                .unwrap();
            let mut calls = 0;
            let result = layout.finish(|_, _| {
                compact_batches(0, 128, (100000, 64 * 128), 200000, |kernel, _, _| {
                    assert_eq!(
                        kernel,
                        if calls == 0 || calls == 2 {
                            Gemma4Kernel::Q4kInt8Repack
                        } else {
                            Gemma4Kernel::CopyFlat
                        }
                    );
                    if calls == fail {
                        return Err(invalid("injected submission failure"));
                    }
                    calls += 1;
                    Ok(())
                })?;
                Err(invalid("injected wait failure"))
            });
            assert!(result.is_err());
            assert_eq!(calls, fail);
            assert!(matches!(layout, MuseLayout::Failed));
            assert!(
                layout
                    .finish(|_, _| panic!("retried failed layout"))
                    .is_err()
            );
        }
    }
}
