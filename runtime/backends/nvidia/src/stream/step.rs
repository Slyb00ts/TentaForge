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
    attention_prep, bf16_gemm, greedy_pick, k_slices, kquant_gemm, q8_gemm, recurrence,
    stream_ngram, stream_qsa, stream_residual, stream_routed,
};
use crate::engine::pass_attention::PassAttention;
use crate::engine::staged_reads::StagedLayer;
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, DeltaChunkInputs, EngineError, StepRow, f, fail, launch_delta_group,
};

use super::{
    Bf16, NvidiaStreamEngine, Q8, R, ROUTED_TILINGS, Residual, SLICED_DECODE_ROWS, SLICED_GROUPS,
    StreamMatrix, StreamMixer, WARP_PRODUCT_ROWS, warp_groups, warp_read_rows,
};

/// The passes that staged their seat's stored history (the store card tests' proof that the staged road was taken).
#[cfg(test)]
pub(crate) static STAGED_PASSES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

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
pub(super) struct Q8Rows<'a> {
    codes: Arg<'a>,
    scales: Arg<'a>,
    k: u32,
    n: u32,
}

impl Q8 {
    pub(super) fn whole(&self) -> Q8Rows<'_> {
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
    pub(crate) fn pass(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        how: RoutedStreamPass,
    ) -> R<()> {
        self.pass_in(rows, per_seat, None, how)
    }

    /// **A wide prompt pass** (one seat's chunk run, ABI 72 group 48): `rows` one seat's consecutive prompt rows, cut in
    /// `pieces` (each at most the floor's rows, together `rows`), **every piece's rows the bits of its own pass**. The
    /// products, norms, the router and the grouped experts run over the whole pass, each a row's own bits at every row
    /// count; the n-gram convolution, the GDN convolution and delta rule, and the QSA layers' key and value write, indexer
    /// and attention run a piece at a time in order, each piece the launch its own pass would make (its rows, its first
    /// position, its state carried from the piece before). The head, where it runs, reads the pass's last row. A pass
    /// wider than the pass scratch's mapped rows is refused before any effect.
    ///
    /// # Errors
    /// As [`Self::pass`], and pieces that do not cut the rows.
    pub(crate) fn wide_pass(&mut self, rows: &[StepRow], pieces: &[usize], head: bool) -> R<()> {
        self.pass_in(
            rows,
            rows.len(),
            Some(pieces),
            RoutedStreamPass { prompt: true, head },
        )
    }

    /// [`Self::pass`] and [`Self::wide_pass`]: `pieces` the wide pass's cut of one seat's rows, `None` for a pass of
    /// whole seats.
    pub(super) fn pass_in(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        pieces: Option<&[usize]>,
        how: RoutedStreamPass,
    ) -> R<()> {
        let shape = self.put_pass(rows, per_seat, pieces, how, true)?;
        self.run_put(rows, &shape, how.head)
    }

    /// **The launches of a pass [`Self::put_pass`] wrote**, waited for: a decode pass with its head replays its recorded
    /// graph (`stream::graph`), every other pass launches directly; the drafter appends the pass's rows behind it.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn run_put(&mut self, rows: &[StepRow], shape: &PassShape, head: bool) -> R<()> {
        // a decode pass is the one shape with an indexer reach of its own (`PassShape::decode`); a span's stage before the
        // last replays its own graph too (its layers, no head: `launches` keeps the head to the last stage)
        if shape.index_reach.is_some() && (head || !self.shape.last_stage()) {
            self.launch_decode(shape)?;
        } else {
            self.launches(shape, head)?;
        }
        self.stream.synchronize().map_err(fail)?;
        self.last_per_seat = if head { shape.per as usize } else { 0 };
        self.last_seats = if head { shape.seats as usize } else { 0 };
        // the drafter appends the pass's rows behind it, on the same stream (a prompt pass's launches at its next use)
        self.drafter_follow(rows, false)
    }

    /// **A pass admitted and its rows written** (the first half of [`Self::pass_in`]); `stage` where a lone prompt pass may
    /// stage its stored history ([`Self::plan_staged_pass`]; a cut's passes and a chained round's never do): everything admitted before any
    /// effect (seats, positions, the dense attention's reach, the prompt rule's group origin, the table, the staged side
    /// rows, the pages by count), then the seats' pages taken, the host's rows, the seat arrays and the table written, and
    /// the drafter's waiting appends queued. A prompt pass cut at a layer's end that walks one of the pass's seats is
    /// given up first (ABI 80, `stream::cut`).
    ///
    /// # Errors
    /// A refused pass (by name, with no effect), or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub(super) fn put_pass(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        pieces: Option<&[usize]>,
        how: RoutedStreamPass,
        stage: bool,
    ) -> R<PassShape> {
        let m = rows.len();
        if m == 0 {
            return Err(EngineError("a pass of no row".into()));
        }
        if per_seat == 0 || !m.is_multiple_of(per_seat) {
            return Err(EngineError(format!(
                "{m} rows are not whole seats of {per_seat}"
            )));
        }
        let floor = self.limits.max_rows;
        let widest = if pieces.is_some() {
            self.tails.mapped_rows()
        } else {
            floor
        };
        if m > widest {
            return Err(EngineError(format!(
                "{m} rows are past the engine's {widest}"
            )));
        }
        if let Some(pieces) = pieces
            && (pieces.is_empty()
                || pieces.iter().any(|&len| len == 0 || len > floor)
                || pieces.iter().sum::<usize>() != m)
        {
            return Err(EngineError(format!(
                "a wide pass of {m} rows cut in pieces of {pieces:?}: each one to {floor} rows, together the pass"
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
        // the pass's pieces: one of every seat for a pass of whole seats, one seat's consecutive pieces for a wide pass
        let firsts: Vec<u32> = rows.iter().step_by(per_seat).map(|r| r.position).collect();
        let cut: Vec<Piece> = match pieces {
            None => vec![Piece {
                at: 0,
                seats: seats as u32,
                per: per_seat as u32,
                entry: 0,
                firsts: firsts.clone(),
            }],
            Some(pieces) => {
                let mut at = 0;
                let mut cut = Vec::with_capacity(pieces.len());
                for (entry, &len) in pieces.iter().enumerate() {
                    cut.push(Piece {
                        at: at as u32,
                        seats: 1,
                        per: len as u32,
                        entry: entry as u32,
                        firsts: vec![rows[at].position],
                    });
                    at += len;
                }
                cut
            }
        };
        let prompt = how.prompt || per_seat > 1;
        if prompt {
            let group = tenta_schedule::DELTA_GROUP_TOKENS as u32;
            if let Some(first) = cut
                .iter()
                .flat_map(|piece| piece.firsts.iter().copied())
                .find(|first| !first.is_multiple_of(group))
            {
                return Err(EngineError(format!(
                    "group-origin: a prompt run of a recurrent model starts at position {first}, not a multiple of \
                     {group}: the prompt delta rule's groups start where its launch starts"
                )));
            }
        }
        self.admit_blocks(rows)?;
        // the host's n-gram rows of every row, in the pass's order (ABI 78): looked up now, nothing taken on a miss; a
        // chained round behind one in flight takes them at its stage (ABI 79, `stream::chain`)
        let table_bytes = if self.behind_rows.get() {
            Vec::new()
        } else {
            self.side_rows_of(rows)?
        };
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
        // a prompt pass cut at a layer's end that walks one of these seats is given up (ABI 80): this pass moves the seat
        self.drop_cut_naming(rows.iter().step_by(per_seat).map(|r| r.slot as usize));
        // the seats' pages, taken now (admitted above)
        let mut pages = Vec::with_capacity(seats);
        for row in rows.iter().step_by(per_seat) {
            pages.push(self.page_for(row.slot as usize)?);
        }
        // the host's rows: the stream, the n-gram table rows, the ids and the positions
        self.put_rows(rows, &table_bytes)?;
        let b = &self.buffers;
        let put = |buffer: &DeviceBuffer, bytes: &[u8]| self.put(buffer, bytes);
        // the seat arrays a piece's launches read from its entry: a pass of whole seats one entry a seat (a seat's rows from
        // `s per`), a wide pass one entry a piece (its seat's page, its rows from the piece's own first)
        match pieces {
            None => {
                put(&b.pages, &le_words(pages.iter().copied()))?;
                put(
                    &b.starts,
                    &le_words((0..seats).map(|s| (s * per_seat) as u32)),
                )?;
                put(&b.counts, &le_words((0..seats).map(|_| per_seat as u32)))?;
            }
            Some(pieces) => {
                put(&b.pages, &le_words(pieces.iter().map(|_| pages[0])))?;
                put(&b.starts, &le_words(pieces.iter().map(|_| 0)))?;
                put(&b.counts, &le_words(pieces.iter().map(|&len| len as u32)))?;
            }
        }
        // each row's seat table cut to the blocks the pass's furthest row reaches: what every kernel of the pass reads by
        // the stride it is given, a row reading no block past its own position. A wide pass's rows are one seat's, so its
        // table holds one piece's rows, every piece reading it from its first row.
        let max_blocks = self.limits.max_blocks;
        let reached = super::graph::reached_blocks(rows, max_blocks);
        // a decode pass reads the table at its reach (a power of two of the furthest row's blocks, at least one chunk of
        // the indexer's row scores), the figure its graph is recorded at, so a replay and a plain step launch the same
        // arguments and the graph is retargeted only where the reach moves (`stream::graph`)
        let decode = pieces.is_none() && !prompt;
        let table_blocks = if decode {
            super::graph::decode_reach(reached, max_blocks)
        } else {
            reached
        };
        let table_rows = cut
            .iter()
            .map(|piece| (piece.seats * piece.per) as usize)
            .max()
            .unwrap_or(m);
        let staged = self.plan_staged_pass(rows, seats, per_seat, stage)?;
        match &staged {
            Some(row) => self.put(&self.buffers.table, &row.repeat(table_rows))?,
            None => self.put_table(&rows[..table_rows], table_blocks)?,
        }
        let shape = PassShape {
            m: m as u32,
            seats: seats as u32,
            per: per_seat as u32,
            prompt,
            staged: staged.is_some().then(|| StagedFor::of(&rows[0])),
            table_blocks: table_blocks as u32,
            index_reach: decode
                .then(|| table_blocks as u32 * stream_qsa::INDEX_KEYS_PER_POOL_BLOCK),
            pieces: cut,
            verify: None,
        };
        // the drafter's taps: where the pass captures (a prompt pass into a prompt slot), its waiting appends queued ahead
        // of a pass that is not a prompt's
        self.drafter_before_pass(rows, prompt)?;
        Ok(shape)
    }

    /// **Admits the blocks a pass's `rows` reach**, before any effect: every block a row reads lies on the card or in the
    /// host store, and the block a row writes (its own position's: its key and value, and the indexer key it closes) on
    /// the card (the spill rule keeps a seat's newest blocks there). A lone prompt's pass stages its stored history
    /// ([`Self::plan_staged_pass`]); every other pass reads its stored blocks where they lie.
    ///
    /// # Errors
    /// The first row past them, by name.
    pub(super) fn admit_blocks<'r>(&self, rows: impl IntoIterator<Item = &'r StepRow>) -> R<()> {
        let pool = self.limits.pool_blocks as u32;
        let stored = pool.saturating_add(u32::try_from(self.kv.store_slots()).unwrap_or(u32::MAX));
        for row in rows {
            let table = &self.tables[row.slot as usize * self.limits.max_blocks..];
            let blocks = (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1;
            if let Some(block) = table[..blocks].iter().find(|block| **block >= stored) {
                return Err(EngineError(format!(
                    "seat {} names block {block} past the pool's {pool} and the store's {stored}",
                    row.slot
                )));
            }
            let written = table[blocks - 1];
            if written >= pool {
                return Err(EngineError(format!(
                    "seat {} writes block {written}, a slot of the host store from {pool}: a pass writes on the card alone",
                    row.slot
                )));
            }
        }
        Ok(())
    }

    /// **Whether a lone seat's prompt `rows` stage its stored history** ([`Self::plan_staged_pass`]'s rule before any
    /// plan): the staging windows are mapped and a block before the one the first row writes lies in the host store.
    pub(super) fn stages_history(&self, rows: &[StepRow]) -> bool {
        let Some(first) = rows.first().filter(|_| rows.len() > 1) else {
            return false;
        };
        let pool = self.limits.pool_blocks as u32;
        let at = first.slot as usize * self.limits.max_blocks;
        let written_from = (first.position / CUDA_POOL_BLOCK_POSITIONS) as usize;
        self.kv
            .staged_windows()
            .is_some_and(|windows| windows.mapped_bytes() > 0)
            && self
                .tables
                .get(at..at + written_from)
                .is_some_and(|history| history.iter().any(|block| *block >= pool))
    }

    /// **Plans a staged pass** (`engine::staged_reads`, `tenta_pool_runtime::staged_pass`): a lone seat's prompt pass of
    /// several rows whose history (the blocks before the one its first row writes) holds a block of the host store, where the staging
    /// windows are mapped, stages that history whole, one part in one window, so each QSA layer copies its stored blocks
    /// (keys, values and indexer lanes) once and every piece of the layer reads them there; its table names each staged
    /// block by its staging slot. Answers the staged table row (the pass's reach, every row of the pass the seat's), `None`
    /// for every other pass, which reads its stored blocks where they lie: a packed prompt pass of several seats (a
    /// window holds one seat's history), a pass of one row a seat (its one-row attention reads only the blocks its row
    /// selects, once), a lone prompt whose windows `P` could not back, and a pass written with `stage` off (a cut's). Every
    /// pass clears the plan before it, and the one it makes is keyed by its seat and first position
    /// ([`NvidiaStreamEngine::staged_for`]).
    ///
    /// # Errors
    /// A driver refusal.
    fn plan_staged_pass(
        &mut self,
        rows: &[StepRow],
        seats: usize,
        per_seat: usize,
        stage: bool,
    ) -> R<Option<Vec<u8>>> {
        let pool = self.limits.pool_blocks as u32;
        let max_blocks = self.limits.max_blocks;
        let store_from = self.kv.read_in_place(0).map(|(_, _, from)| from);
        self.staged_for = None;
        let Some(windows) = self.kv.staged_windows_mut() else {
            return Ok(None);
        };
        windows.clear();
        let (Some(store_from), Some(first), Some(last)) = (store_from, rows.first(), rows.last())
        else {
            return Ok(None);
        };
        if !stage || seats != 1 || per_seat < 2 {
            return Ok(None);
        }
        let at = first.slot as usize * max_blocks;
        let written_from = (first.position / CUDA_POOL_BLOCK_POSITIONS) as usize;
        let reached = ((last.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1).min(max_blocks);
        let Some(entries) = self.tables.get(at..at + reached) else {
            return Ok(None);
        };
        if !entries[..written_from.min(reached)]
            .iter()
            .any(|block| *block >= pool)
        {
            return Ok(None);
        }
        // the whole history is one split: every piece of the pass attends all of it
        let history = (written_from as u32) * CUDA_POOL_BLOCK_POSITIONS;
        if !windows.plan(
            0,
            (history, 1),
            entries,
            written_from,
            (store_from, CUDA_POOL_BLOCK_POSITIONS),
        ) {
            return Ok(None);
        }
        windows.begin(&self.stream)?;
        let upload = windows.table_upload().map(|(_, bytes)| bytes.to_vec());
        self.staged_for = Some(StagedFor::of(first));
        #[cfg(test)]
        STAGED_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(upload)
    }

    /// **A pass's host rows written**: each row's embedding in every branch of the stream, the n-gram table's rows
    /// (`table_bytes`, after the embedding's: the seam an asynchronous copy would take), the ids, the positions and the
    /// lengths.
    ///
    /// # Errors
    /// A token past the word table, or a driver refusal.
    pub(super) fn put_rows(&self, rows: &[StepRow], table_bytes: &[u8]) -> R<()> {
        let (hidden, branches) = (
            self.shape.engine.hidden as usize,
            self.shape.branches as usize,
        );
        // the stream's rows as the card reads them: each row's embedding in every branch
        let mut stream = Vec::with_capacity(rows.len() * hidden * branches * 4);
        let mut row_values = vec![0_f32; hidden];
        let mut row_bytes = Vec::with_capacity(hidden * 4);
        // a span's later stage reads its stream from the stage before (`stream::span`)
        let embeds = !self.behind_rows.get() && self.shape.first_stage();
        for row in rows.iter().filter(|_| embeds) {
            self.embedding_row(row.token, &mut row_values)?;
            row_bytes.clear();
            row_bytes.extend(row_values.iter().flat_map(|v| v.to_le_bytes()));
            for _ in 0..branches {
                stream.extend_from_slice(&row_bytes);
            }
        }
        let b = &self.buffers;
        if !self.behind_rows.get() {
            if embeds {
                self.put(&b.stream, &stream)?;
            }
            self.put(&b.table_rows, table_bytes)?;
            self.put(&b.ids, &le_words(rows.iter().map(|r| r.token)))?;
        }
        self.put(&b.pos, &le_words(rows.iter().map(|r| r.position)))?;
        self.put(&b.lens, &le_words(rows.iter().map(|r| r.position + 1)))
    }

    /// **A row word written into `buffer`**: through the chain's staging in the stream's order where a chained round is
    /// written ([`super::chain`]), synchronously otherwise.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn put(&self, buffer: &DeviceBuffer, bytes: &[u8]) -> R<()> {
        if !self.staged_puts.get() {
            return put_words(buffer, bytes);
        }
        let view = buffer.view(0, bytes.len()).map_err(fail)?;
        self.chain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .put(&view, bytes, &self.stream)
    }

    /// **Each row's seat table cut to `table_blocks` blocks** into `b.table` (a row a seat table: what every kernel of the
    /// pass reads by the stride it is given, a row reading no block past its own position).
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn put_table(&self, rows: &[StepRow], table_blocks: usize) -> R<()> {
        let max_blocks = self.limits.max_blocks;
        let mut table = Vec::with_capacity(rows.len() * table_blocks * 4);
        for row in rows {
            let at = row.slot as usize * max_blocks;
            for block in &self.tables[at..at + table_blocks] {
                table.extend_from_slice(&block.to_le_bytes());
            }
        }
        self.put(&self.buffers.table, &table)
    }

    /// **A pass's launches**: every layer (the n-gram layer at the table's), then the head where `head`. Every argument is
    /// a function of `s` and of buffers whose addresses the engine keeps for its life (the step buffers, the weights, the
    /// pool's and the pages' reservations), and nothing is read back from the card, so a decode pass's launches are
    /// recorded as its graph (`stream::graph`) and replayed while `s` is the same.
    ///
    /// **A block's write is its next read's first launch** (`stream_write_norm`: the write, then the norm of the written
    /// stream), the mixer's output read as its product's slice planes: the same bits as the write and the norm launched
    /// in turn. Only the write before the n-gram layer (whose gate reads the stream) runs on its own.
    pub(super) fn launches(&self, s: &PassShape, head: bool) -> R<()> {
        let written = self.launch_layers(s, 0..self.layers.len())?;
        // a span's stage before the last ends at its last layer's write: its stream is the next stage's input (and a
        // group's rank past zero, which runs no head)
        self.launch_end(s, head && self.shape.holds_head(), written)
    }

    /// **The launches of `layers`** (each layer's n-gram layer, where it is the table's, its reads, its mixer and its
    /// routed feed-forward), from a stream with no write pending: the last layer's output is answered, its write left to
    /// the next layer's read, to [`Self::launch_end`] or to a cut ([`Self::write_pending`], `stream::cut`).
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn launch_layers(
        &self,
        s: &PassShape,
        layers: std::ops::Range<usize>,
    ) -> R<Option<Planes<'_>>> {
        let mut written: Option<Planes<'_>> = None;
        // each mixer's ordinal among its kind: a verify pass's saved inputs are kept a GDN or a QSA layer
        let (mut gdn_at, mut qsa_at) =
            self.layers[..layers.start]
                .iter()
                .fold((0, 0), |(gdn, qsa), layer| match layer.mixer {
                    StreamMixer::Gdn(_) => (gdn + 1, qsa),
                    StreamMixer::Qsa(_) => (gdn, qsa + 1),
                });
        for index in layers {
            let layer = &self.layers[index];
            // (`index` counts this engine's layers: a span's stage begins at the model's `stage_start`)
            if index + self.shape.stage_start == self.shape.table_layer {
                if let Some(y) = written.take() {
                    self.write(y, s.m)?;
                }
                self.ngram(s)?;
            }
            self.read(&layer.attn, s.m, true, written.take())?;
            // the drafter's tap of the layer before: this layer's attention read (`stream::dflash`)
            self.drafter_capture(index, s.m)?;
            let y = match &layer.mixer {
                StreamMixer::Gdn(gdn) => {
                    gdn_at += 1;
                    self.gdn(gdn, s, gdn_at - 1)?
                }
                StreamMixer::Qsa(qsa) => {
                    qsa_at += 1;
                    self.qsa(qsa, s, qsa_at - 1)?
                }
            };
            // a group's rank: the mixer's partial output summed with the other ranks' (design A)
            let y = self.reduced(y, s.m)?;
            self.read(&layer.ffn, s.m, true, Some(y))?;
            let y = self.routed(&layer.routed, s.m)?;
            written = Some(self.reduced(y, s.m)?);
        }
        Ok(written)
    }

    /// **A pass's end after its last layer**: the head where `head` (the final mixer reading the last write), the last
    /// write alone otherwise.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn launch_end(
        &self,
        s: &PassShape,
        head: bool,
        written: Option<Planes<'_>>,
    ) -> R<()> {
        if head {
            self.head(s, written)?;
        } else {
            self.write_pending(s, written)?;
        }
        Ok(())
    }

    /// **The write a layer left pending, launched on its own** (the same bits as the next read's fused write and norm),
    /// so the stream holds every layer launched so far.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn write_pending(&self, s: &PassShape, written: Option<Planes<'_>>) -> R<()> {
        if let Some(y) = written {
            self.write(y, s.m)?;
        }
        Ok(())
    }

    /// **The staged side rows of a pass's rows** (ABI 78), `heads x row_bytes` bytes a row in the pass's order: a
    /// row the host staged none for is refused by name.
    ///
    /// # Errors
    /// [`NO_SIDE_ROWS`], naming the row.
    pub(crate) fn side_rows_of(&self, rows: &[StepRow]) -> R<Vec<u8>> {
        if !self.shape.holds_table() {
            return Ok(Vec::new());
        }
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

    /// `out = w x` over `m` rows of `Q8_0` activations, the contraction in the slices of [`k_slices::k_slices`] (the
    /// matrix's, never the pass's): a decode pass's rows one slice a block-plane, summed in order by [`Self::sum_slices`]
    /// (`q8_gemm_s8_g1` where the matrix takes one slice); a wider pass's the tiled product, which sums the same slices in
    /// the block. The same bits at every row count (`k_slices`' card tests).
    pub(super) fn q8(&self, w: &Q8Rows<'_>, x: [Arg<'_>; 2], out: Arg<'_>, m: u32) -> R<()> {
        let planes = self.q8_planes(w, x, out, 0, m)?;
        self.sum_slices(planes, out, w.n * m)
    }

    /// **[`Self::q8`] with its slices left in planes** for a consumer that sums them itself: a decode pass's sliced
    /// product writes the planes to slice region `region`, every other road `out` (one slice). Answers where the
    /// output lies.
    fn q8_planes<'a>(
        &'a self,
        w: &Q8Rows<'_>,
        x: [Arg<'_>; 2],
        out: Arg<'a>,
        region: usize,
        m: u32,
    ) -> R<Planes<'a>> {
        let slices = k_slices::k_slices(self.target, w.k, w.n);
        let whole = Planes::whole(out, w.n, m);
        let [codes, scale] = x;
        if m > WARP_PRODUCT_ROWS
            && let Some(c) =
                q8_gemm::tiled_stages_launch_config(w.k, w.n, m, self.kernels.q8_tiled_stages)
        {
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
                    Arg::U32(w.k / 64 / slices),
                ],
                Some(&self.stream),
            )?;
            return Ok(whole);
        }
        if slices > 1 || m > q8_gemm::DECODE_MOST_TOKENS {
            let planes = self.slice_parts(w.n, m, slices, region)?.unwrap_or(whole);
            self.q8_warp(w, [codes, scale], planes, m)?;
            return Ok(planes);
        }
        // one slice (`k_slices`: a wide product): the decode product, the sliced one's chain whole (a decode row 4.1
        // against 5.4 us at 256 x 8,192 on the GB10, `k_slices`' diagnostic)
        self.q8_decode(w, [codes, scale], [out, out], w.n, m)?;
        Ok(whole)
    }

    /// **A `Q8` product in the warp** (`q8_gemm_s8_sliced`), its slices written to `planes`: the weights read once for the
    /// rows of [`warp_groups`]' groups.
    fn q8_warp(
        &self,
        w: &Q8Rows<'_>,
        [codes, scale]: [Arg<'_>; 2],
        planes: Planes<'_>,
        m: u32,
    ) -> R<()> {
        let at = warp_groups(m);
        let c = q8_gemm::sliced_launch_config(w.k, w.n, m, SLICED_GROUPS[at], planes.slices)
            .ok_or("q8 warp launch")?;
        self.kernels.q8_sliced[at].launch(
            c.grid,
            c.block,
            0,
            &[
                w.codes,
                w.scales,
                codes,
                scale,
                planes.at,
                Arg::U32(w.k),
                Arg::U32(w.n),
                Arg::U32(m),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **A `Q8` product in the warp of a pass wider than the slice regions hold** ([`warp_read_rows`]), its slices left in
    /// `room`'s planes; `None` for any other pass or matrix, or where `room` does not hold them.
    fn wide_read<'a>(
        &self,
        w: &StreamMatrix,
        [codes, scale]: [&DeviceBuffer; 2],
        room: &'a DeviceBuffer,
        m: u32,
    ) -> R<Option<Planes<'a>>> {
        let StreamMatrix::Q8(w) = w else {
            return Ok(None);
        };
        let slices = k_slices::k_slices(self.target, w.k, w.n);
        let bytes = u64::from(slices) * u64::from(w.n) * u64::from(m) * 4;
        if m <= WARP_PRODUCT_ROWS || m > warp_read_rows(self.target) || bytes > room.len() as u64 {
            return Ok(None);
        }
        let planes = Planes {
            at: Arg::Ptr(room),
            slices,
            plane: w.n * m,
        };
        self.q8_warp(&w.whole(), [Arg::Ptr(codes), Arg::Ptr(scale)], planes, m)?;
        Ok(Some(planes))
    }

    /// **A decode pass's `Q8` product of one slice** (`q8_gemm_s8_decode`): rows below `split` to `outs[0]`, the rest to
    /// `outs[1]`, each output its own rows' width.
    fn q8_decode(
        &self,
        w: &Q8Rows<'_>,
        [codes, scale]: [Arg<'_>; 2],
        [out, out2]: [Arg<'_>; 2],
        split: u32,
        m: u32,
    ) -> R<()> {
        let c = q8_gemm::decode_launch_config(w.k, w.n, m, split).ok_or("q8 decode launch")?;
        self.kernels.q8_decode.launch(
            c.grid,
            c.block,
            0,
            &[
                w.codes,
                w.scales,
                codes,
                scale,
                out,
                out2,
                Arg::U32(w.k),
                Arg::U32(w.n),
                Arg::U32(m),
                Arg::U32(split),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **Where a decode product of `slices` slices writes**: the planes of slice region `region` for more than one slice
    /// (checked against the region), `None` (the output itself) for one.
    fn slice_parts(&self, n: u32, m: u32, slices: u32, region: usize) -> R<Option<Planes<'_>>> {
        if slices == 1 {
            return Ok(None);
        }
        let at = self
            .buffers
            .slice_regions
            .get(region)
            .ok_or("a slice region past the engine's")?;
        let bytes = u64::from(slices) * u64::from(n) * u64::from(m) * 4;
        if m > WARP_PRODUCT_ROWS || bytes > at.len() as u64 {
            return Err(EngineError(format!(
                "a product's {slices} slices of {m} rows of {n} pass the slices' buffer"
            )));
        }
        Ok(Some(Planes {
            at: Arg::Ptr(at),
            slices,
            plane: n * m,
        }))
    }

    /// **A decode product's slices summed** into `out` in ascending order (`sum_slices`), where it has more than one
    /// (`count` its outputs).
    fn sum_slices(&self, planes: Planes<'_>, out: Arg<'_>, count: u32) -> R<()> {
        if planes.slices == 1 {
            return Ok(());
        }
        let c = k_slices::sum_launch_config(count).ok_or("slices' sum launch")?;
        self.kernels.sum_slices.launch(
            c.grid,
            c.block,
            0,
            &[planes.at, out, Arg::U32(count), Arg::U32(planes.slices)],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **Several decode products' slices summed in one launch** (`sum_slice_sets`): each set `(planes, out, cols,
    /// stride)` of `m` rows, its planes' rows `stride` values apart; a set of one slice is the product's own output and
    /// is left out. No launch where none is left.
    fn sum_sets(&self, sets: &[(Planes<'_>, Arg<'_>, u32, u32)], m: u32) -> R<()> {
        let sliced: Vec<_> = sets.iter().filter(|(p, ..)| p.slices > 1).collect();
        if sliced.is_empty() {
            return Ok(());
        }
        if sliced.len() > k_slices::SLICE_SETS {
            return Err(EngineError(format!(
                "{} sets of slices past one launch's {}",
                sliced.len(),
                k_slices::SLICE_SETS
            )));
        }
        let mut args = vec![Arg::U32(m)];
        let mut outputs = 0;
        for at in 0..k_slices::SLICE_SETS {
            match sliced.get(at) {
                Some((planes, out, cols, stride)) => {
                    outputs += m * cols;
                    args.extend([
                        planes.at,
                        *out,
                        Arg::U32(*cols),
                        Arg::U32(*stride),
                        Arg::U32(planes.slices),
                        Arg::U32(planes.plane),
                    ]);
                }
                None => args.extend([
                    sliced[0].0.at,
                    sliced[0].1,
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(1),
                    Arg::U32(0),
                ]),
            }
        }
        let c = k_slices::sum_sets_launch_config(outputs).ok_or("slices' sets launch")?;
        self.kernels
            .sum_sets
            .launch(c.grid, c.block, 0, &args, Some(&self.stream))?;
        Ok(())
    }

    /// The `Q8_0` activations of `m` rows of `k` values.
    pub(super) fn quantise(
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
    /// a pass of more than [`WARP_PRODUCT_ROWS`] rows; `None` for a narrower one, whose products round in the warp.
    fn rounded(&self, x: &DeviceBuffer, k: u32, m: u32) -> R<Option<&DeviceBuffer>> {
        if m <= WARP_PRODUCT_ROWS {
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

    /// `out = w x` over `m` rows of `f32` activations (`BF16` weights), or a run of its rows, the contraction in the
    /// slices of [`k_slices::k_slices`]. `rounded`, `x`'s rows rounded by [`Self::rounded`], takes the tiled product
    /// (`bf16_gemm_tiled`, the block the weight's rows choose), which sums the slices in the block; a decode pass
    /// `bf16_gemm_sliced`, one slice a block-plane, summed in order by [`Self::sum_slices`]: the same bits at every row
    /// count (`k_slices`' card tests).
    fn bf16(
        &self,
        w: Arg<'_>,
        (k, n): (u32, u32),
        x: Arg<'_>,
        rounded: Option<&DeviceBuffer>,
        out: Arg<'_>,
        m: u32,
    ) -> R<()> {
        let planes = self.bf16_planes(w, (k, n), x, rounded, out, 0, m)?;
        self.sum_slices(planes, out, n * m)
    }

    /// **[`Self::bf16`] with its slices left in planes** (slice region `region`) for a consumer that sums them itself;
    /// as [`Self::q8_planes`].
    #[allow(clippy::too_many_arguments)]
    fn bf16_planes<'a>(
        &'a self,
        w: Arg<'_>,
        (k, n): (u32, u32),
        x: Arg<'_>,
        rounded: Option<&DeviceBuffer>,
        out: Arg<'a>,
        region: usize,
        m: u32,
    ) -> R<Planes<'a>> {
        let slices = k_slices::k_slices(self.target, k, n);
        let whole = Planes::whole(out, n, m);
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
                    Arg::U32(k / 64 / slices),
                ],
                Some(&self.stream),
            )?;
            return Ok(whole);
        }
        let c = bf16_gemm::launch_config_sliced(k, n, m, slices)
            .map_err(|e| EngineError(format!("{e:?}")))?;
        let planes = self.slice_parts(n, m, slices, region)?.unwrap_or(whole);
        self.kernels.bf16_sliced.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[w, x, planes.at, Arg::U32(k), Arg::U32(n), Arg::U32(m)],
            Some(&self.stream),
        )?;
        Ok(planes)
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
        let planes = self.product_planes(w, x, codes, out, m)?;
        self.sum_slices(planes, Arg::Ptr(out), w.n() * m)
    }

    /// [`Self::product`] with its slices left in slice region 0's planes for a consumer that sums them itself.
    fn product_planes<'a>(
        &'a self,
        w: &StreamMatrix,
        x: &DeviceBuffer,
        codes: [&DeviceBuffer; 2],
        out: &'a DeviceBuffer,
        m: u32,
    ) -> R<Planes<'a>> {
        match w {
            StreamMatrix::Q8(w) => self.q8_planes(
                &w.whole(),
                [Arg::Ptr(codes[0]), Arg::Ptr(codes[1])],
                Arg::Ptr(out),
                0,
                m,
            ),
            StreamMatrix::Bf16(Bf16 { w, k, n }) => {
                let rounded = self.rounded(x, *k, m)?;
                self.bf16_planes(
                    Arg::Ptr(w),
                    (*k, *n),
                    Arg::Ptr(x),
                    rounded,
                    Arg::Ptr(out),
                    0,
                    m,
                )
            }
        }
    }

    /// **The gated residual's read** of `res` over `m` rows: the grouped norm, `[down | inject]`, the mix's
    /// activations and the write scalars (`injects`: the branches, none for the final mixer), `up`, and the block
    /// input `x` with its `Q8_0` activations. `written`, the block before's output where its write is still to run: the
    /// write and the norm in one launch (`stream_write_norm`). `[down | inject]`'s slices are summed by the mix's own
    /// launch.
    fn read(&self, res: &Residual, m: u32, injects: bool, written: Option<Planes<'_>>) -> R<()> {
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
        let codes = [Arg::Ptr(&b.n_codes), Arg::Ptr(&b.n_scale)];
        let codes = if q8 { &codes[..] } else { &[] };
        match (written, &self.kernels.write_norm) {
            (Some(y), Some(write_norm)) => {
                let mut args = vec![
                    Arg::Ptr(&b.stream),
                    y.at,
                    Arg::Ptr(&b.scalars),
                    Arg::Ptr(&res.norm),
                    Arg::Ptr(&b.n),
                ];
                args.extend_from_slice(codes);
                args.extend([f(eps), Arg::U32(y.slices), Arg::U32(y.plane)]);
                write_norm[usize::from(q8)].launch(
                    c.grid,
                    c.block,
                    0,
                    &args,
                    Some(&self.stream),
                )?;
            }
            (written, _) => {
                if let Some(y) = written {
                    self.write(y, m)?;
                }
                let mut args = vec![Arg::Ptr(&b.stream), Arg::Ptr(&res.norm), Arg::Ptr(&b.n)];
                args.extend_from_slice(codes);
                args.extend([Arg::U32(hidden), f(eps)]);
                self.kernels.norm[usize::from(q8)].launch(
                    c.grid,
                    c.block,
                    0,
                    &args,
                    Some(&self.stream),
                )?;
            }
        }
        let codes = [&b.n_codes, &b.n_scale];
        let di = match self.wide_read(&res.down_inject, codes, &b.mixed, m)? {
            Some(di) => di,
            None => self.product_planes(&res.down_inject, &b.n, codes, &b.di, m)?,
        };
        let up_q8 = res.up.q8();
        let c = stream_residual::row_launch_config(m, rank, if injects { branches } else { 0 })
            .ok_or("stream mix launch")?;
        let mut args = vec![di.at, Arg::Ptr(&b.low)];
        if up_q8 {
            args.extend([Arg::Ptr(&b.low_codes), Arg::Ptr(&b.low_scale)]);
        }
        args.extend([
            Arg::Ptr(&b.scalars),
            Arg::U32(rank),
            Arg::U32(if injects { branches } else { 0 }),
            Arg::U32(branches),
            Arg::U32(res.down_inject.n()),
            Arg::U32(di.slices),
            Arg::U32(di.plane),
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

    /// **A block's output summed over a tensor group's ranks** (design A): the rank's partial (its own heads' output
    /// columns, its own experts and shared rows) summed into `y` and all-reduced in place with every other rank's, before
    /// the residual's write reads it; the output itself on one card.
    ///
    /// # Errors
    /// A driver refusal, or the exchange's.
    fn reduced<'a>(&'a self, y: Planes<'a>, m: u32) -> R<Planes<'a>> {
        let mut exchange = self.exchange.borrow_mut();
        let Some(exchange) = exchange.as_mut() else {
            return Ok(y);
        };
        let b = &self.buffers;
        let hidden = self.shape.engine.hidden;
        self.sum_slices(y, Arg::Ptr(&b.y), hidden * m)?;
        exchange.all_reduce(&b.y, hidden * m, Some(&self.stream))?;
        Ok(Planes::whole(Arg::Ptr(&b.y), hidden, m))
    }

    /// **The gated residual's write on its own**: `R_b += y s_b`, `y` the block's output (its slices summed into `y`
    /// first where it has several).
    fn write(&self, y: Planes<'_>, m: u32) -> R<()> {
        let b = &self.buffers;
        self.sum_slices(y, Arg::Ptr(&b.y), self.shape.engine.hidden * m)?;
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
    fn ngram(&self, s: &PassShape) -> R<()> {
        let b = &self.buffers;
        let g = self
            .ngram
            .as_ref()
            .ok_or("the n-gram layer is another stage's")?;
        // a verify pass's normed rows are its saved set's (the history a commit replays from)
        let normed_out = self.saved(s).map_or(&b.normed, |set| &set.normed);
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
                Arg::Ptr(normed_out),
                Arg::U32(hidden),
                f(self.shape.engine.eps),
            ],
            Some(&self.stream),
        )?;
        let channels = self.shape.stream_width();
        if let Some(v) = &s.verify {
            // a verify pass: every run in one launch, from its seat's history to its own (the seat's page for a run of
            // one row, its shadow otherwise)
            let arrays = self.verify_arrays()?;
            let c =
                stream_ngram::conv_launch_config(v.runs, channels).ok_or("n-gram conv launch")?;
            self.kernels.ngram_conv.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&b.gated),
                    Arg::Ptr(normed_out),
                    Arg::Ptr(&b.stream),
                    Arg::Ptr(&g.history),
                    Arg::Ptr(&g.history),
                    Arg::Ptr(&arrays.slots_in),
                    Arg::Ptr(&arrays.slots_out),
                    Arg::Ptr(&arrays.starts),
                    Arg::Ptr(&arrays.counts),
                    Arg::Ptr(&g.conv),
                    Arg::U32(channels),
                ],
                Some(&self.stream),
            )?;
            return Ok(());
        }
        // the convolution over each seat's history, a piece at a time (each piece's history the piece's before it)
        let wide = channels as usize * 4;
        for piece in &s.pieces {
            let rows = piece.rows();
            let (gated, normed, stream) = (
                view(&b.gated, piece.at, rows, wide)?,
                view(normed_out, piece.at, rows, wide)?,
                view(&b.stream, piece.at, rows, wide)?,
            );
            let (pages, starts, counts) = (
                view(&b.pages, piece.entry, piece.seats, 4)?,
                view(&b.starts, piece.entry, piece.seats, 4)?,
                view(&b.counts, piece.entry, piece.seats, 4)?,
            );
            let c = stream_ngram::conv_launch_config(piece.seats, channels)
                .ok_or("n-gram conv launch")?;
            self.kernels.ngram_conv.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::View(&gated),
                    Arg::View(&normed),
                    Arg::View(&stream),
                    Arg::Ptr(&g.history),
                    Arg::Ptr(&g.history),
                    Arg::View(&pages),
                    Arg::View(&pages),
                    Arg::View(&starts),
                    Arg::View(&counts),
                    Arg::Ptr(&g.conv),
                    Arg::U32(channels),
                ],
                Some(&self.stream),
            )?;
        }
        Ok(())
    }

    /// **A GDN mixer**: `[q k v | z]` and `[beta | alpha]`, the causal convolution, the delta rule with its sigmoid
    /// output gate (the prompt rule over a prompt pass), and `ssm_out`, whose output (its slices' planes on the decode
    /// road) the next read's write takes. A decode pass's `[q k v | z]` is one launch of the decode product over the
    /// whole matrix where the matrix and both parts take one slice, its two parts written to `mixed` and `z` (the
    /// kernels after it read them as before). A decode pass's `[beta | alpha]` is one sliced product of both halves where
    /// the halves' slices are the whole's (each output's chain is its own 16-row tile's, so a half's bits are its own
    /// product's), the two halves summed apart in one launch.
    fn gdn<'a>(&'a self, gdn: &super::Gdn, s: &PassShape, at: usize) -> R<Planes<'a>> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let io = self.gdn_rows(s, at)?;
        let channels = crate::engine::channels(e);
        let inner = e.value_heads * e.width;
        let hidden = e.hidden;
        let w = &gdn.qkv_gate;
        let x = || [Arg::Ptr(&b.x_codes), Arg::Ptr(&b.x_scale)];
        let one_slice = |n| k_slices::k_slices(self.target, hidden, n) == 1;
        if s.m <= SLICED_DECODE_ROWS
            && w.n == channels + inner
            && one_slice(w.n)
            && one_slice(channels)
            && one_slice(inner)
        {
            // a decode pass: `[q k v | z]` in one launch, each output's chain its own tile's whatever the matrix's rows,
            // so each part's bits are its own product's (`q8_gemm`'s decode test)
            self.q8_decode(
                &w.whole(),
                x(),
                [Arg::Ptr(io.mixed), Arg::Ptr(&b.z)],
                channels,
                s.m,
            )?;
        } else {
            self.qkv_gate_apart(w, s.m, io.mixed)?;
        }
        self.gdn_rest(gdn, s, io)
    }

    /// **Where a GDN layer's `mixed`, `beta` and `alpha` rows lie**: the step buffers, or a verify pass's saved set (GDN
    /// layer `at`'s), which a commit replays the kept rows from.
    fn gdn_rows(&self, s: &PassShape, at: usize) -> R<GdnRows<'_>> {
        let b = &self.buffers;
        match self.saved(s) {
            None => Ok(GdnRows {
                mixed: &b.mixed,
                beta: &b.beta,
                alpha: &b.alpha,
            }),
            Some(set) => Ok(GdnRows {
                mixed: set.mixed.get(at).ok_or("a GDN layer past the saved set")?,
                beta: set.beta.get(at).ok_or("a GDN layer past the saved set")?,
                alpha: set.alpha.get(at).ok_or("a GDN layer past the saved set")?,
            }),
        }
    }

    /// **`[q k v]` and `z` as two products** over the views of the merged matrix (a prompt pass, or a matrix that a
    /// decode pass's slices cut).
    fn qkv_gate_apart(&self, w: &super::Q8, m: u32, mixed: &DeviceBuffer) -> R<()> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let channels = crate::engine::channels(e);
        let inner = e.value_heads * e.width;
        let hidden = e.hidden;
        // a row's codes and its `f16` scales
        let (codes_row, scale_row) = (w.k as usize, w.k as usize / 32 * 2);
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
            Arg::Ptr(mixed),
            m,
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
            m,
        )
    }

    /// A GDN mixer past `[q k v | z]`: `[beta | alpha]`, the pieces' convolution and delta rule, and `ssm_out`.
    fn gdn_rest<'a>(&'a self, gdn: &super::Gdn, s: &PassShape, io: GdnRows<'_>) -> R<Planes<'a>> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let inner = e.value_heads * e.width;
        let hidden = e.hidden;
        let heads = e.value_heads;
        let halves = k_slices::k_slices(self.target, hidden, heads);
        if s.m <= WARP_PRODUCT_ROWS
            && halves > 1
            && halves == k_slices::k_slices(self.target, hidden, 2 * heads)
        {
            let both = self.bf16_planes(
                Arg::Ptr(&gdn.beta_alpha.w),
                (hidden, 2 * heads),
                Arg::Ptr(&b.x),
                None,
                Arg::Ptr(io.beta),
                0,
                s.m,
            )?;
            let region = &b.slice_regions[0];
            let alpha_parts = region
                .view(heads as usize * 4, region.len() - heads as usize * 4)
                .map_err(fail)?;
            let alpha = Planes {
                at: Arg::View(&alpha_parts),
                ..both
            };
            self.sum_sets(
                &[
                    (both, Arg::Ptr(io.beta), heads, 2 * heads),
                    (alpha, Arg::Ptr(io.alpha), heads, 2 * heads),
                ],
                s.m,
            )?;
        } else {
            // the matrix is tile-major (`bf16_tile_major_repack`): a half begins on a tile
            if !heads.is_multiple_of(16) {
                return Err(EngineError(format!(
                    "{heads} value heads do not end on a 16-row tile of the joined beta and alpha"
                )));
            }
            let beta_w = view(&gdn.beta_alpha.w, 0, heads, hidden as usize * 2)?;
            let alpha_w = view(&gdn.beta_alpha.w, heads, heads, hidden as usize * 2)?;
            let rounded = self.rounded(&b.x, hidden, s.m)?;
            self.bf16(
                Arg::View(&beta_w),
                (hidden, heads),
                Arg::Ptr(&b.x),
                rounded,
                Arg::Ptr(io.beta),
                s.m,
            )?;
            self.bf16(
                Arg::View(&alpha_w),
                (hidden, heads),
                Arg::Ptr(&b.x),
                rounded,
                Arg::Ptr(io.alpha),
                s.m,
            )?;
        }
        if let Some(v) = &s.verify {
            // a verify pass: every run in one launch of each, from its seat's state to its own
            self.gdn_runs(gdn, io, self.verify_arrays()?, v.runs)?;
        } else {
            // the convolution and the delta rule a piece at a time, each seat's state carried from the piece before
            for piece in &s.pieces {
                self.gdn_piece(gdn, piece, s.prompt, io)?;
            }
        }
        self.quantise(Arg::Ptr(&b.attended), &b.a_codes, &b.a_scale, inner, s.m)?;
        self.q8_planes(
            &gdn.out.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.y),
            0,
            s.m,
        )
    }

    /// **A GDN mixer's convolution and delta rule over a verify pass's runs** (`conv_silu_runs_f32`,
    /// `delta_rule_runs_f32`): each run reads its seat's window and state at `slots_in` and writes them at `slots_out` (the
    /// seat's page for a run of one row, its shadow otherwise), every later row of the run reading what the run wrote:
    /// with one page on both sides each row is the decode step's loop operation for operation, so a row's bits are its
    /// decode step's. Also a commit's replay of the kept rows onto the seat's page (`arrays` the replay's, `io` the saved
    /// set's).
    fn gdn_runs(
        &self,
        gdn: &super::Gdn,
        io: GdnRows<'_>,
        arrays: &super::verify::RunArrays,
        runs: u32,
    ) -> R<()> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let channels = crate::engine::channels(e);
        let c = recurrence::conv_launch_config(runs, channels).ok_or("conv launch")?;
        self.kernels.conv_runs.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(io.mixed),
                Arg::Ptr(&gdn.window),
                Arg::Ptr(&gdn.window),
                Arg::Ptr(&arrays.slots_in),
                Arg::Ptr(&arrays.slots_out),
                Arg::Ptr(&arrays.starts),
                Arg::Ptr(&arrays.counts),
                Arg::Ptr(&gdn.conv),
                Arg::Ptr(&b.conv_out),
                Arg::U32(e.taps),
                Arg::U32(channels),
                Arg::U32(runs),
            ],
            Some(&self.stream),
        )?;
        let d =
            recurrence::delta_launch_config(runs, e.value_heads, e.width).ok_or("delta launch")?;
        self.kernels.delta_runs.launch(
            d.grid,
            d.block,
            0,
            &[
                Arg::Ptr(&b.conv_out),
                Arg::Ptr(&b.z),
                Arg::Ptr(io.alpha),
                Arg::Ptr(io.beta),
                Arg::Ptr(&gdn.dt_bias),
                Arg::Ptr(&gdn.a),
                Arg::Ptr(&gdn.norm),
                Arg::Ptr(&gdn.state),
                Arg::Ptr(&gdn.state),
                Arg::Ptr(&arrays.slots_in),
                Arg::Ptr(&arrays.slots_out),
                Arg::Ptr(&arrays.starts),
                Arg::Ptr(&arrays.counts),
                Arg::Ptr(&b.attended),
                Arg::U32(e.value_heads),
                Arg::U32(e.key_heads),
                Arg::U32(runs),
                Arg::U32(crate::engine::coefficient_rows(e)),
                f(e.eps),
                f(1.0 / (e.width as f32).sqrt()),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **The replay of a commit over GDN layer `at`**: [`Self::gdn_runs`] over the saved set `set`'s rows with `arrays`.
    pub(super) fn gdn_replay(
        &self,
        gdn: &super::Gdn,
        set: &super::verify::SavedSet,
        at: usize,
        arrays: &super::verify::RunArrays,
        runs: u32,
    ) -> R<()> {
        let io = GdnRows {
            mixed: set.mixed.get(at).ok_or("a GDN layer past the saved set")?,
            beta: set.beta.get(at).ok_or("a GDN layer past the saved set")?,
            alpha: set.alpha.get(at).ok_or("a GDN layer past the saved set")?,
        };
        self.gdn_runs(gdn, io, arrays, runs)
    }

    /// **A GDN mixer's convolution and delta rule over one piece of a pass** (its seats of `per` rows from row `at`):
    /// the launches the piece's own pass makes, over the piece's rows of the pass's buffers.
    #[allow(clippy::too_many_lines)]
    fn gdn_piece(&self, gdn: &super::Gdn, piece: &Piece, prompt: bool, io: GdnRows<'_>) -> R<()> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let channels = crate::engine::channels(e);
        let inner = (e.value_heads * e.width) as usize * 4;
        let coefficients = crate::engine::coefficient_rows(e) as usize * 4;
        let (seats, per, rows) = (piece.seats, piece.per, piece.rows());
        let mixed = view(io.mixed, piece.at, rows, channels as usize * 4)?;
        let conv_out = view(&b.conv_out, piece.at, rows, channels as usize * 4)?;
        let (z, attended) = (
            view(&b.z, piece.at, rows, inner)?,
            view(&b.attended, piece.at, rows, inner)?,
        );
        let (alpha, beta) = (
            view(io.alpha, piece.at, rows, coefficients)?,
            view(io.beta, piece.at, rows, coefficients)?,
        );
        let pages = view(&b.pages, piece.entry, seats, 4)?;
        let conv_args = [
            Arg::View(&mixed),
            Arg::Ptr(&gdn.window),
            Arg::View(&pages),
            Arg::Ptr(&gdn.conv),
            Arg::View(&conv_out),
            Arg::U32(e.taps),
            Arg::U32(channels),
            Arg::U32(seats),
            Arg::U32(per),
        ];
        if per >= CONV_CHUNK_ROWS {
            let c =
                recurrence::conv_chunk_launch_config(seats, per, channels).ok_or("conv launch")?;
            self.kernels
                .conv_chunk
                .launch(c.grid, c.block, 0, &conv_args, Some(&self.stream))?;
            let w = recurrence::conv_commit_launch_config(seats, e.taps, channels)
                .ok_or("conv launch")?;
            self.kernels.conv_commit.launch(
                w.grid,
                w.block,
                0,
                &[
                    Arg::View(&mixed),
                    Arg::Ptr(&gdn.window),
                    Arg::View(&pages),
                    Arg::U32(e.taps),
                    Arg::U32(channels),
                    Arg::U32(seats),
                    Arg::U32(per),
                ],
                Some(&self.stream),
            )?;
        } else {
            let c = recurrence::conv_launch_config(seats, channels).ok_or("conv launch")?;
            self.kernels
                .conv
                .launch(c.grid, c.block, 0, &conv_args, Some(&self.stream))?;
        }
        if prompt {
            launch_delta_group(
                &self.kernels.delta_group,
                e,
                &DeltaChunkInputs {
                    conv_out: Arg::View(&conv_out),
                    z: Arg::View(&z),
                    alpha: Arg::View(&alpha),
                    beta: Arg::View(&beta),
                    dt_bias: Arg::Ptr(&gdn.dt_bias),
                    a: Arg::Ptr(&gdn.a),
                    norm: Arg::Ptr(&gdn.norm),
                    state: Arg::Ptr(&gdn.state),
                    slots: Arg::View(&pages),
                    attended: Arg::View(&attended),
                    records: None,
                },
                seats,
                per,
                &self.stream,
            )?;
        } else {
            let d = recurrence::delta_launch_config(seats, e.value_heads, e.width)
                .ok_or("delta launch")?;
            self.kernels.delta.launch(
                d.grid,
                d.block,
                0,
                &[
                    Arg::View(&conv_out),
                    Arg::View(&z),
                    Arg::View(&alpha),
                    Arg::View(&beta),
                    Arg::Ptr(&gdn.dt_bias),
                    Arg::Ptr(&gdn.a),
                    Arg::Ptr(&gdn.norm),
                    Arg::Ptr(&gdn.state),
                    Arg::View(&pages),
                    Arg::View(&attended),
                    Arg::U32(e.value_heads),
                    Arg::U32(e.key_heads),
                    Arg::U32(seats),
                    Arg::U32(per),
                    Arg::U32(crate::engine::coefficient_rows(e)),
                    f(e.eps),
                    f(1.0 / (e.width as f32).sqrt()),
                ],
                Some(&self.stream),
            )?;
        }
        Ok(())
    }

    /// **A dense QSA mixer**: the query with its gate, the key and the value; the head norms and the partial rotary
    /// with the keys and values written to the pool; the paged attention with the sigmoid gate; `attn_output` into `y`.
    /// The products run over the whole pass; the write, the indexer and the attention a piece at a time. On the decode
    /// road the key, the value and the indexer's two products leave their slices in four regions, summed in one launch;
    /// `attn_output`'s the next read's write takes.
    fn qsa<'a>(&'a self, qsa: &super::Qsa, s: &PassShape, at: usize) -> R<Planes<'a>> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        // a verify pass's raw indexer keys are its saved set's (the ring a commit replays from)
        let ik = match self.saved(s) {
            None => &b.index_k,
            Some(set) => set.ik.get(at).ok_or("a QSA layer past the saved set")?,
        };
        let x = || [Arg::Ptr(&b.x_codes), Arg::Ptr(&b.x_scale)];
        self.q8(&qsa.q.whole(), x(), Arg::Ptr(&b.qfull), s.m)?;
        let k = self.q8_planes(&qsa.k.whole(), x(), Arg::Ptr(&b.kproj), 0, s.m)?;
        let v = self.q8_planes(&qsa.v.whole(), x(), Arg::Ptr(&b.vproj), 1, s.m)?;
        // the indexer's query heads and its one raw key
        let rounded = self.rounded(&b.x, qsa.index_q.k, s.m)?;
        let index_q = self.bf16_planes(
            Arg::Ptr(&qsa.index_q.w),
            (qsa.index_q.k, qsa.index_q.n),
            Arg::Ptr(&b.x),
            rounded,
            Arg::Ptr(&b.index_q),
            2,
            s.m,
        )?;
        let index_k = self.bf16_planes(
            Arg::Ptr(&qsa.index_k.w),
            (qsa.index_k.k, qsa.index_k.n),
            Arg::Ptr(&b.x),
            rounded,
            Arg::Ptr(ik),
            3,
            s.m,
        )?;
        let (kn, vn) = (qsa.k.n, qsa.v.n);
        let (qn, ikn) = (qsa.index_q.n, qsa.index_k.n);
        self.sum_sets(
            &[
                (k, Arg::Ptr(&b.kproj), kn, kn),
                (v, Arg::Ptr(&b.vproj), vn, vn),
                (index_q, Arg::Ptr(&b.index_q), qn, qn),
                (index_k, Arg::Ptr(ik), ikn, ikn),
            ],
            s.m,
        )?;
        // a staged pass's history: copied into its window once for the layer (behind the window's release by the layer
        // before), read by every piece, released once the last piece's attention ran
        let width = (e.kv_heads * e.head_dim) as usize * 2;
        let staged = if let Some(planned) = s.staged {
            staged_plan_holds(planned, self.staged_for)?;
            let layer = self.kv.staged_layer((0, at), (width, width, 0, 2));
            if layer.is_none() {
                return Err(EngineError(format!(
                    "a staged pass's QSA layer {at} has no staged reads"
                )));
            }
            layer
        } else {
            None
        };
        if let Some(layer) = &staged {
            layer.stage(0, &self.stream)?;
        }
        for piece in &s.pieces {
            self.qsa_piece(qsa, s, piece, (ik, at), staged.as_ref())?;
        }
        if let Some(layer) = &staged {
            layer.release(0, &self.stream)?;
        }
        let qd = e.q_heads * e.head_dim;
        self.quantise(Arg::Ptr(&b.attn_gated), &b.a_codes, &b.a_scale, qd, s.m)?;
        self.q8_planes(
            &qsa.out.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.y),
            0,
            s.m,
        )
    }

    /// **A QSA mixer over one piece of a pass**: its rows' keys and values written to the pool, the indexer's
    /// selection of its rows and their attention, each the launch its own pass makes (the seat table's rows from the
    /// table's first, every row of a piece reading its own seat's). `at` is the layer's ordinal among the QSA layers:
    /// its blocks of the host store read in place (its keys', values' and lane's slots, `kv_stream::StoreLayout`) are
    /// read where they lie, through the bases [`KvStreamSide::read_in_place`] and [`KvStreamSide::lane_in_place`]
    /// answer, fixed for the store's life, so a recorded graph's arguments stay right; a staged pass's (`staged`) are
    /// read out of the layer's staging window, through its bases (only the base moves: the same bits).
    ///
    /// [`KvStreamSide::read_in_place`]: crate::engine::kv_stream::KvStreamSide::read_in_place
    /// [`KvStreamSide::lane_in_place`]: crate::engine::kv_stream::KvStreamSide::lane_in_place
    #[allow(clippy::too_many_lines)]
    fn qsa_piece(
        &self,
        qsa: &super::Qsa,
        s: &PassShape,
        piece: &Piece,
        (ik, at): (&DeviceBuffer, usize),
        staged: Option<&StagedLayer<'_>>,
    ) -> R<()> {
        let b = &self.buffers;
        let e = &self.shape.engine;
        let rows = piece.rows();
        let qd = (e.q_heads * e.head_dim) as usize * 4;
        let kv = (e.kv_heads * e.head_dim) as usize * 4;
        let alias = |buffer: &DeviceBuffer, row_bytes: usize| {
            buffer
                .alias(piece.at as usize * row_bytes, rows as usize * row_bytes)
                .map_err(fail)
        };
        let (qfull, kproj, vproj) = (
            view(&b.qfull, piece.at, rows, 2 * qd)?,
            view(&b.kproj, piece.at, rows, kv)?,
            view(&b.vproj, piece.at, rows, kv)?,
        );
        let (qrow, qgate, attn_out, attn_gated) = (
            alias(&b.qrow, qd)?,
            alias(&b.qgate, qd)?,
            alias(&b.attn_out, qd)?,
            alias(&b.attn_gated, qd)?,
        );
        let (pos, lens) = (view(&b.pos, piece.at, rows, 4)?, alias(&b.lens, 4)?);
        let c = attention_prep::launch_config(rows, e.q_heads, e.kv_heads)
            .ok_or("attention prep launch")?;
        // a pool of codes is written and read under the layers' static scales
        let cache_scales = self.shape.kv_e4m3.then_some(qsa.cache_scales);
        let max_blocks = s.table_blocks;
        self.kernels.prep.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::View(&qfull),
                Arg::Ptr(&qrow),
                Arg::Ptr(&qgate),
                Arg::View(&kproj),
                Arg::View(&vproj),
                Arg::Ptr(&qsa.q_norm),
                Arg::Ptr(&qsa.k_norm),
                Arg::U64(b.rotary.cos_at),
                Arg::U64(b.rotary.sin_at),
                Arg::View(&pos),
                Arg::Ptr(&qsa.k_pool),
                Arg::Ptr(&qsa.v_pool),
                Arg::Ptr(&b.table),
                Arg::U32(e.q_heads),
                Arg::U32(e.kv_heads),
                Arg::U32((e.rotary_dim / 2) as u32),
                Arg::U32(CUDA_POOL_BLOCK_POSITIONS),
                Arg::U32(max_blocks),
                f(e.eps),
            ]
            .into_iter()
            .chain(cache_scales.into_iter().flat_map(|(k, v)| [f(k), f(v)]))
            .collect::<Vec<_>>(),
            Some(&self.stream),
        )?;
        // the staged lanes' base, or the store's lane region read in place (none: every entry over the lane)
        let lanes = match staged {
            Some(layer) => layer
                .lanes()
                .map(|base| (base, layer.tier().2))
                .ok_or("a staged QSA layer without its lanes")?,
            None => self.kv.lane_in_place(at).unwrap_or((0, u32::MAX)),
        };
        // a store read in place keeps its lanes on the card below the reach word (`pool::LaneStore`); a staged pass reads
        // its window's lanes
        let reach = match (staged, &self.lane_store) {
            (None, Some(store)) if lanes.1 != u32::MAX => store.reach_word.address(),
            _ => 0,
        };
        let select_words = self.index(qsa, s, piece, ik, (lanes.0, lanes.1, reach))?;
        PassAttention {
            runs: None,
            stream: &self.stream,
            fd: &self.kernels.flash,
            target: self.target,
            q: &qrow,
            table: &b.table,
            table_blocks: max_blocks,
            lens: &lens,
            work: &b.flash_work,
            out: &attn_out,
            gate: Some((&attn_gated, &qgate)),
            q_heads: e.q_heads,
            kv_heads: e.kv_heads,
            head_dim: e.head_dim,
            m: rows,
            tokens_per: piece.per,
            pass_firsts: &piece.firsts,
            decode_grid: &self.decode_grid,
            launched_grid: &self.launched_grid,
            prompt_tiles: piece.per > 1,
            quantized: None,
            scale: 1.0 / (e.head_dim as f32).sqrt(),
            cache_scales,
            place: None,
            select: Some((&b.select, select_words)),
            store: match staged {
                Some(layer) => {
                    let (keys, values, from, _) = layer.tier();
                    Some((keys, values, from))
                }
                None => self.kv.read_in_place(at),
            },
            slice: None,
        }
        .pass(&qsa.k_pool, &qsa.v_pool, None, None)?;
        Ok(())
    }

    /// **The QSA indexer of a layer over one piece of a pass** (`stream_qsa`, ADR-0068 §9): its rotated queries and the
    /// pooled keys of the blocks the piece closes, the seats' open blocks kept in their rings, every visible block's score
    /// and each row's selection in `select`, whose words a row it answers. At every length: below 2,051 positions every
    /// block is selected, so the attention is the dense one's, and a row's selection is its own alone or in a batch.
    /// A block of the host store is scored from its slot's lane, read in place or staged (`(lanes_tier, tier_from)`: the
    /// lanes' base an entry at or past `tier_from` reads its slot over, `lane_reach` the word below which a stored entry
    /// reads its lane on the card at its own id, zero none), the pool's bits.
    #[allow(clippy::too_many_lines)]
    fn index(
        &self,
        qsa: &super::Qsa,
        s: &PassShape,
        piece: &Piece,
        ik: &DeviceBuffer,
        (lanes_tier, tier_from, lane_reach): (u64, u32, u64),
    ) -> R<u32> {
        let b = &self.buffers;
        let st = Some(&self.stream);
        let shape = &self.shape;
        let (seats, per, rows) = (piece.seats, piece.per, piece.rows());
        let heads = (shape.index_heads * shape.index_width) as usize * 4;
        let (index_q, index_k, rotated) = (
            view(&b.index_q, piece.at, rows, heads)?,
            view(ik, piece.at, rows, shape.index_width as usize * 4)?,
            view(&b.index_q_rotated, piece.at, rows, heads)?,
        );
        let (pos, pages) = (
            view(&b.pos, piece.at, rows, 4)?,
            view(&b.pages, piece.entry, seats, 4)?,
        );
        // the table's stride is the pass's; the selection's words are the engine's
        let max_blocks = s.table_blocks;
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| EngineError("an indexer stride past 32 bits".into()))
        };
        let engine_stride = narrow(shape.index_blocks(self.limits.max_blocks))?;
        let select_words = narrow(shape.select_words(self.limits.max_blocks))?;
        // the most indexer blocks a row of the piece sees: its furthest row's, or a decode pass's reach (the chunks of a
        // row's scores past its own blocks return at once, so the bits are the same)
        let most_blocks = s.index_reach.unwrap_or_else(|| {
            piece
                .firsts
                .iter()
                .map(|first| (first + per) / shape.index_block)
                .max()
                .unwrap_or(0)
        });
        // the scores' stride: the piece's most blocks in whole chunks of the scores kernel, at most the engine's (a row
        // writes and reads only its own blocks' scores, so the stride is no part of its bits)
        let chunk = stream_qsa::SCORE_BLOCK_SPAN;
        let score_stride = most_blocks
            .max(1)
            .div_ceil(chunk)
            .saturating_mul(chunk)
            .min(engine_stride);
        let slice_rows =
            u32::try_from(b.index_scores.len() / (score_stride as usize * 4)).unwrap_or(u32::MAX);
        match &s.verify {
            None => self.index_open(
                qsa,
                OpenRows {
                    index_q: &index_q,
                    index_k: &index_k,
                    rotated: &rotated,
                    pos: &pos,
                    table: Arg::Ptr(&b.table),
                    pages: (&pages, &pages),
                    per,
                    seats,
                },
                max_blocks,
            )?,
            // a verify pass: each group of consecutive runs of one length opens its blocks as its own prompt pass would
            // (its rows read their seat's ring and its earlier rows), reading the seat's ring and writing the run's own
            // page's (the seat's for a run of one row, its shadow otherwise)
            Some(v) => {
                let arrays = self.verify_arrays()?;
                let table_row = max_blocks as usize * 4;
                for group in &v.groups {
                    let rows = group.seats * group.per;
                    let (gq, gk, gr, gp) = (
                        view(&b.index_q, group.row, rows, heads)?,
                        view(ik, group.row, rows, shape.index_width as usize * 4)?,
                        view(&b.index_q_rotated, group.row, rows, heads)?,
                        view(&b.pos, group.row, rows, 4)?,
                    );
                    let table = view(&b.table, group.row, rows, table_row)?;
                    let (pages_in, pages_out) = (
                        view(&arrays.slots_in, group.run, group.seats, 4)?,
                        view(&arrays.slots_out, group.run, group.seats, 4)?,
                    );
                    self.index_open(
                        qsa,
                        OpenRows {
                            index_q: &gq,
                            index_k: &gk,
                            rotated: &gr,
                            pos: &gp,
                            table: Arg::View(&table),
                            pages: (&pages_in, &pages_out),
                            per: group.per,
                            seats: group.seats,
                        },
                        max_blocks,
                    )?;
                }
            }
        }
        // a seat's tile of rows streams its keys once (a prompt chunk); a pass of one row a seat scores a row a block
        // (both answer the same bits, held by `stream_qsa`'s card tests). The scores are taken a slice of rows at a time,
        // as many as the scores buffer holds at the piece's stride (whole seats or a seat's whole tiles): a row's scores
        // and its selection are its own, whatever rows a launch carries, so the slices answer the pass's bits.
        let table_row = max_blocks as usize * 4;
        let select_row = select_words as usize * 4;
        for (first, seats_here, per_here) in score_slices(seats, per, slice_rows) {
            let rows_here = seats_here * per_here;
            let (rotated, pos, table, select) = (
                view(&b.index_q_rotated, piece.at + first, rows_here, heads)?,
                view(&b.pos, piece.at + first, rows_here, 4)?,
                view(&b.table, first, rows_here, table_row)?,
                view(&b.select, first, rows_here, select_row)?,
            );
            if per > 1 {
                let c = stream_qsa::scores_launch_config(seats_here, per_here, most_blocks)
                    .ok_or("indexer scores launch")?;
                self.kernels.index_scores.launch(
                    c.grid,
                    c.block,
                    c.dynamic_shared_bytes,
                    &[
                        Arg::View(&rotated),
                        Arg::Ptr(&qsa.index_keys),
                        Arg::View(&pos),
                        Arg::View(&table),
                        Arg::Ptr(&b.index_scores),
                        Arg::U32(per_here),
                        Arg::U32(max_blocks),
                        Arg::U32(score_stride),
                        Arg::U64(lanes_tier),
                        Arg::U32(tier_from),
                        Arg::U64(lane_reach),
                    ],
                    st,
                )?;
            } else {
                let c = stream_qsa::scores_row_launch_config(rows_here, most_blocks)
                    .ok_or("indexer row scores launch")?;
                self.kernels.index_scores_row.launch(
                    c.grid,
                    c.block,
                    c.dynamic_shared_bytes,
                    &[
                        Arg::View(&rotated),
                        Arg::Ptr(&qsa.index_keys),
                        Arg::View(&pos),
                        Arg::View(&table),
                        Arg::Ptr(&b.index_scores),
                        Arg::U32(max_blocks),
                        Arg::U32(score_stride),
                        Arg::U64(lanes_tier),
                        Arg::U32(tier_from),
                        Arg::U64(lane_reach),
                    ],
                    st,
                )?;
            }
            let c = stream_qsa::select_launch_config(rows_here).ok_or("indexer select launch")?;
            self.kernels.index_select.launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&b.index_scores),
                    Arg::View(&pos),
                    Arg::View(&select),
                    Arg::U32(score_stride),
                    Arg::U32(select_words),
                ],
                st,
            )?;
        }
        Ok(select_words)
    }

    /// **The indexer's queries, the blocks its rows close and its seats' open blocks** (`qsa_index_prep`, then
    /// `qsa_index_ring` once the prep read the ring): `seats` seats of `per` consecutive rows, each seat's ring read at
    /// `pages.0` and written at `pages.1` (the same page for a committed step).
    fn index_open(&self, qsa: &super::Qsa, o: OpenRows<'_, '_>, max_blocks: u32) -> R<()> {
        let b = &self.buffers;
        let st = Some(&self.stream);
        let c = stream_qsa::prep_launch_config(o.seats * o.per).ok_or("indexer prep launch")?;
        self.kernels.index_prep.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::View(o.index_q),
                Arg::View(o.index_k),
                Arg::Ptr(&qsa.index_q_norm),
                Arg::Ptr(&qsa.index_k_norm),
                Arg::U64(b.rotary.cos_at),
                Arg::U64(b.rotary.sin_at),
                Arg::View(o.pos),
                o.table,
                Arg::View(o.pages.0),
                Arg::Ptr(&qsa.index_ring),
                Arg::View(o.rotated),
                Arg::Ptr(&qsa.index_keys),
                Arg::U32(o.per),
                Arg::U32(max_blocks),
                f(self.shape.engine.eps),
            ],
            st,
        )?;
        let c = stream_qsa::ring_launch_config(o.seats).ok_or("indexer ring launch")?;
        self.kernels.index_ring.launch(
            c.grid,
            c.block,
            c.dynamic_shared_bytes,
            &[
                Arg::View(o.index_k),
                Arg::View(o.pos),
                Arg::View(o.pages.1),
                Arg::Ptr(&qsa.index_ring),
                Arg::U32(o.per),
            ],
            st,
        )?;
        Ok(())
    }

    /// **The routed feed-forward and the shared expert** over `m` rows, into `y` (answered for the next read's write).
    /// The shared expert's gate and up leave their slices in two regions, summed by its activations' launch
    /// (`stream_shared_act_q8`: the sums, `silu_gate_f32` and `q8_quantize_f32` in one), and its down product's by the
    /// combine.
    #[allow(clippy::too_many_lines)]
    fn routed<'a>(&'a self, r: &super::Routed, m: u32) -> R<Planes<'a>> {
        let b = &self.buffers;
        let st = &self.stream;
        let hidden = self.shape.engine.hidden;
        let (experts, top_k, width) = (
            self.shape.experts,
            self.shape.top_k,
            self.shape.expert_width,
        );
        let refusal = |e: stream_routed::RoutedShapeRefusal| EngineError(format!("{e:?}"));
        // the experts this engine orders: every one on one card, a group's rank its own whole experts (design A)
        let (own_experts, first_expert) = self.shape.own_experts();
        // the router's logits over a tile of rows (a decode pass's over the narrow blocks, the same chains), then each
        // row's rule: one answer at every row count
        let (c, logits) = if m <= stream_routed::LOGIT_ROW_ROWS
            && hidden.is_multiple_of(stream_routed::LOGIT_ROW_CHUNK)
        {
            (
                stream_routed::route_logits_rows_launch_config(m, hidden, experts)
                    .map_err(refusal)?,
                &self.kernels.route_logits_rows,
            )
        } else {
            let wide = stream_routed::logit_wide(m);
            (
                stream_routed::route_logits_launch_config(m, hidden, experts, wide)
                    .map_err(refusal)?,
                &self.kernels.route_logits[usize::from(wide)],
            )
        };
        logits.launch(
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
        let (row_tiles, groups) = stream_routed::grouped_tiling(slots, own_experts);
        let tiling = ROUTED_TILINGS
            .iter()
            .position(|t| *t == (row_tiles, groups))
            .ok_or("a routed tiling the engine did not load")?;
        let tokens = 8 * groups as u32;
        let c =
            stream_routed::group_launch_config(m, own_experts, top_k, tokens).map_err(refusal)?;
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
                Arg::U32(own_experts),
                Arg::U32(tokens),
                Arg::U32(first_expert),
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
            own_experts,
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
        let c = stream_routed::grouped_launch_config(
            width,
            hidden,
            slots,
            own_experts,
            row_tiles,
            groups,
        )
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
        let mut gate = self.q8_planes(&gate_w.whole(), x(), Arg::Ptr(&b.shared_gate_out), 0, m)?;
        let mut up = self.q8_planes(&up_w.whole(), x(), Arg::Ptr(&b.shared_up_out), 1, m)?;
        if gate.slices != up.slices {
            // the two products of one shape cut alike but where one launch was refused: each summed on its own
            self.sum_slices(gate, Arg::Ptr(&b.shared_gate_out), m * shared)?;
            self.sum_slices(up, Arg::Ptr(&b.shared_up_out), m * shared)?;
            gate = Planes::whole(Arg::Ptr(&b.shared_gate_out), shared, m);
            up = Planes::whole(Arg::Ptr(&b.shared_up_out), shared, m);
        }
        let c = stream_routed::shared_act_launch_config(m, shared).map_err(refusal)?;
        self.kernels.shared_act.launch(
            c.grid,
            c.block,
            0,
            &[
                gate.at,
                up.at,
                Arg::Ptr(&b.a_codes),
                Arg::Ptr(&b.a_scale),
                Arg::U32(m * shared),
                Arg::U32(gate.slices),
                Arg::U32(gate.plane),
            ],
            Some(st),
        )?;
        let down = self.q8_planes(
            &down_w.whole(),
            [Arg::Ptr(&b.a_codes), Arg::Ptr(&b.a_scale)],
            Arg::Ptr(&b.shared_out),
            0,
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
                down.at,
                Arg::Ptr(&b.gate_logits),
                Arg::Ptr(&b.y),
                Arg::U32(hidden),
                Arg::U32(top_k),
                Arg::U32(down.slices),
                Arg::U32(down.plane),
            ],
            Some(st),
        )?;
        Ok(Planes::whole(Arg::Ptr(&b.y), hidden, m))
    }

    /// **The final mixer and the head** on each seat's last row: the logits of seat `s` are row `s` of `logits`.
    /// `written`, the last block's output, written by the final read's first launch.
    fn head(&self, s: &PassShape, written: Option<Planes<'_>>) -> R<()> {
        let b = &self.buffers;
        let hidden = self.shape.engine.hidden;
        let (Some(final_mix), Some(head)) = (&self.final_mix, &self.head) else {
            return Err(EngineError("the head is the span's last stage's".into()));
        };
        self.read(final_mix, s.m, false, written)?;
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
            &head.whole(),
            [Arg::Ptr(&b.last_codes), Arg::Ptr(&b.last_scale)],
            Arg::Ptr(&b.logits),
            s.seats,
        )?;
        // the model's suppressed tokens out of every row the head answered, before any pick reads one (ABI 85)
        if let Some(mask) = self.suppressed.as_ref() {
            mask.apply(&b.logits, s.seats, &self.stream)?;
        }
        Ok(())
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

/// **Where a product's output lies for the launch that reads it**: `slices` planes of `plane` values from `at` (a
/// decode product's slices, `[slices][m][n]`, summed in ascending order by their reader), one slice the output itself.
#[derive(Clone, Copy)]
pub(super) struct Planes<'a> {
    at: Arg<'a>,
    slices: u32,
    plane: u32,
}

impl<'a> Planes<'a> {
    /// A product's output itself, `m` rows of `n`.
    const fn whole(at: Arg<'a>, n: u32, m: u32) -> Self {
        Self {
            at,
            slices: 1,
            plane: n * m,
        }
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

/// **The slices a piece's indexer scores are taken in** (`seats` seats of `per` consecutive rows, the scores buffer
/// holding `fit` rows at the piece's stride): `(first row, seats, rows a seat)`, each at most `fit` rows cut to whole
/// [`super::SCORE_SLICE_ROWS`] (the scores kernel's tiles), never below one such slice (the buffer holds that many at
/// the engine's whole stride): whole seats where a seat's rows fit a slice, else each seat's rows in runs of the slice's.
pub(super) fn score_slices(seats: u32, per: u32, fit: u32) -> Vec<(u32, u32, u32)> {
    let tile = super::SCORE_SLICE_ROWS;
    let cap = (fit / tile * tile).max(tile);
    let mut slices = Vec::new();
    if per <= cap {
        let step = (cap / per.max(1)).max(1);
        let mut seat = 0;
        while seat < seats {
            let here = step.min(seats - seat);
            slices.push((seat * per, here, per));
            seat += here;
        }
    } else {
        for seat in 0..seats {
            let mut row = 0;
            while row < per {
                let here = cap.min(per - row);
                slices.push((seat * per + row, 1, here));
                row += here;
            }
        }
    }
    slices
}

/// A pass's figures.
#[derive(Clone, Debug)]
pub(super) struct PassShape {
    pub(super) m: u32,
    seats: u32,
    per: u32,
    prompt: bool,
    /// **The seat and first position whose stored history the pass stages** ([`NvidiaStreamEngine::plan_staged_pass`]),
    /// `None` where it reads its stored blocks in place: its table names the staged blocks by their staging slots, read
    /// through the windows' bases.
    staged: Option<StagedFor>,
    /// The pass's table stride: the blocks its furthest row reaches (`b.table` holds each row's seat table cut to it), a
    /// decode pass's reach ([`super::graph::decode_reach`]).
    pub(super) table_blocks: u32,
    /// **A decode pass's indexer blocks a row's scores launch over**: its reach's (`table_blocks` pool blocks of four
    /// indexer blocks each); `None` for every other pass, whose scores launch over its furthest row's.
    index_reach: Option<u32>,
    /// The pieces the per-seat stages run a launch each over: the whole pass for a pass of whole seats, a wide pass's
    /// cut otherwise.
    pieces: Vec<Piece>,
    /// **A verify pass's runs** (`stream::verify`): its rows are decode rows, each its own seat of one row to the
    /// products, the attention, the indexer's scores and the head; the n-gram and GDN recurrences walk its runs, and the
    /// indexer opens its blocks by its groups. `None` for every other pass.
    pub(super) verify: Option<VerifyPass>,
}

impl PassShape {
    /// **The rows of each entry of the seat arrays**: a seat's of a pass of whole seats, a piece's of a wide pass.
    pub(super) fn entry_rows(&self) -> Vec<u32> {
        self.pieces
            .iter()
            .flat_map(|piece| std::iter::repeat_n(piece.per, piece.seats as usize))
            .collect()
    }

    /// **The rows the pass's table holds**: its widest piece's (every piece reads the table from its first row).
    pub(super) fn table_rows(&self) -> u32 {
        self.pieces.iter().map(Piece::rows).max().unwrap_or(0)
    }

    /// **A decode pass of `m` seats of one row at reach `reach`**: what [`NvidiaStreamEngine::pass`] builds for such a
    /// pass, a function of `m` and the reach alone (the seats' first positions are read by no decode launch), so a graph
    /// is recorded of it ahead of any step.
    pub(super) fn decode(m: u32, reach: u32) -> Self {
        Self {
            m,
            seats: m,
            per: 1,
            prompt: false,
            staged: None,
            table_blocks: reach,
            index_reach: Some(reach * stream_qsa::INDEX_KEYS_PER_POOL_BLOCK),
            pieces: vec![Piece {
                at: 0,
                seats: m,
                per: 1,
                entry: 0,
                firsts: vec![0; m as usize],
            }],
            verify: None,
        }
    }

    /// **A verify pass of `positions.len()` rows** (each its own seat of one row, at its own position) at reach `reach`,
    /// over `verify`'s runs.
    pub(super) fn verify(positions: Vec<u32>, reach: u32, verify: VerifyPass) -> Self {
        let m = positions.len() as u32;
        Self {
            m,
            seats: m,
            per: 1,
            prompt: false,
            staged: None,
            table_blocks: reach,
            index_reach: Some(reach * stream_qsa::INDEX_KEYS_PER_POOL_BLOCK),
            pieces: vec![Piece {
                at: 0,
                seats: m,
                per: 1,
                entry: 0,
                firsts: positions,
            }],
            verify: Some(verify),
        }
    }
}

/// **One piece of a pass**: `seats` seats of `per` rows from row `at`, the seat arrays (`pages`, `starts`, `counts`)
/// read from entry `entry`, each seat's first position in `firsts`.
#[derive(Clone, Debug)]
struct Piece {
    at: u32,
    seats: u32,
    per: u32,
    entry: u32,
    firsts: Vec<u32>,
}

impl Piece {
    const fn rows(&self) -> u32 {
        self.seats * self.per
    }
}

/// **The pass a staged plan is for**: its seat and its first row's position (a seat's later pass stages a longer history).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagedFor {
    slot: u32,
    first: u32,
}

impl StagedFor {
    const fn of(row: &StepRow) -> Self {
        Self {
            slot: row.slot,
            first: row.position,
        }
    }
}

/// **Whether the staging windows' plan (`planned_now`) is the one a staged pass `planned`**: refused by name otherwise
/// (a plan cleared by another pass, or another seat's or another pass's history), before the layer reads a window.
///
/// # Errors
/// The mismatch, by name.
fn staged_plan_holds(planned: StagedFor, planned_now: Option<StagedFor>) -> R<()> {
    if planned_now == Some(planned) {
        return Ok(());
    }
    Err(EngineError(format!(
        "a staged pass of seat {} from position {} finds the staging windows planned for {planned_now:?}: a staged layer \
         reads only its own pass's history",
        planned.slot, planned.first
    )))
}

/// `values` as little-endian words.
pub(super) fn le_words(values: impl Iterator<Item = u32>) -> Vec<u8> {
    values.flat_map(u32::to_le_bytes).collect()
}

/// `bytes` written at the start of `buffer`.
pub(super) fn put_words(buffer: &DeviceBuffer, bytes: &[u8]) -> R<()> {
    buffer
        .view(0, bytes.len())
        .and_then(|view| view.write(bytes))
        .map_err(fail)
}

/// **What one opening of the indexer's blocks reads** ([`NvidiaStreamEngine::index_open`]): its rows' views, the seat
/// table's rows from its first, its seats' pages (the ring read, the ring written), its rows a seat and its seats.
struct OpenRows<'v, 'b> {
    index_q: &'v crate::driver::DeviceView<'b>,
    index_k: &'v crate::driver::DeviceView<'b>,
    rotated: &'v crate::driver::DeviceView<'b>,
    pos: &'v crate::driver::DeviceView<'b>,
    table: Arg<'v>,
    pages: (
        &'v crate::driver::DeviceView<'b>,
        &'v crate::driver::DeviceView<'b>,
    ),
    per: u32,
    seats: u32,
}

/// **Where a GDN layer's `mixed`, `beta` and `alpha` rows lie** for its products and its recurrence: the step buffers, or
/// a verify pass's saved set.
#[derive(Clone, Copy)]
struct GdnRows<'a> {
    mixed: &'a DeviceBuffer,
    beta: &'a DeviceBuffer,
    alpha: &'a DeviceBuffer,
}

/// **A verify pass's runs** (group 22): its saved set, its runs' count (the run arrays' entries) and the groups of
/// consecutive runs of one length the indexer opens its blocks by.
#[derive(Clone, Debug)]
pub(super) struct VerifyPass {
    pub(super) set: usize,
    pub(super) runs: u32,
    pub(super) groups: Vec<RunGroup>,
}

/// **Consecutive runs of one length**: from pass row `row` and run entry `run`, `seats` runs of `per` rows each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RunGroup {
    pub(super) row: u32,
    pub(super) run: u32,
    pub(super) seats: u32,
    pub(super) per: u32,
}

impl RunGroup {
    /// **The groups of runs of `lengths`** (in pass order): each maximal stretch of runs of one length.
    pub(super) fn of(lengths: &[u32]) -> Vec<Self> {
        let mut groups: Vec<Self> = Vec::new();
        let mut row = 0;
        for (run, &len) in lengths.iter().enumerate() {
            match groups.last_mut() {
                Some(group) if group.per == len => group.seats += 1,
                _ => groups.push(Self {
                    row,
                    run: run as u32,
                    seats: 1,
                    per: len,
                }),
            }
            row += len;
        }
        groups
    }
}

#[cfg(test)]
mod staged_plan_tests {
    use super::{StagedFor, StepRow, staged_plan_holds};

    fn of(slot: u32, position: u32) -> StagedFor {
        StagedFor::of(&StepRow {
            slot,
            token: 0,
            position,
        })
    }

    /// **A staged layer reads only its own pass's plan**: the plan its pass made holds; a plan cleared by a pass between
    /// (a decode word between a cut's segments), another seat's plan and the same seat's plan for another pass are
    /// refused by name before any window is read.
    /// **Mutation.** Key the plan by the seat alone, or let a staged pass read whatever plan stands: this fails.
    #[test]
    fn a_staged_layer_reads_only_the_plan_its_own_pass_made() {
        assert!(staged_plan_holds(of(3, 4096), Some(of(3, 4096))).is_ok());
        for now in [None, Some(of(5, 4096)), Some(of(3, 4352))] {
            let refused = staged_plan_holds(of(3, 4096), now).expect_err("a plan not its own");
            assert!(
                refused.0.contains("finds the staging windows planned for"),
                "{now:?}: {}",
                refused.0
            );
        }
    }
}
