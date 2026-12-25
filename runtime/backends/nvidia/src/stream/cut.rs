// =============================================================================
// File: stream/cut.rs
// Description: ABI 80 on NVIDIA's `Stream` engine: a lone prompt chunk's passes stopped at a layer's end within the
//              call's cut budget, its seat's record walked in a copy (a verify shadow's page of the same arenas) and a
//              pass's stream and table kept between segments, so decode rounds run between them; the last pass's copy
//              becomes the seat's page.
// Example: let cut = engine.prompt_pass_cut(&rows, 256, true, Duration::from_millis(24))?;
// =============================================================================

//! **A prompt chunk cut by its layers** (ADR-0013 amendment of 2026-12-10, decision 6's form on NVIDIA). The host's
//! chunk (256 rows for Qwen4-35B-A3B) runs as one wide pass where the pool lends its scratch ([`CUT_PASS_ROWS`]), else as
//! passes of the floor's rows (128), each bit for bit the uncut road's. The 30 GDN layers fold a recurrence each, so a segment cannot
//! leave the seat's own record half advanced: the first segment copies the seat's page (every part of
//! [`NvidiaStreamEngine::page_parts`], at its exact bytes) into a page of the same arenas taken as the seat's verify
//! shadow, and every pass's GDN states, windows, n-gram history and indexer rings read and write that copy (the pass's
//! `pages` word names it), so the chunk's second pass reads what its first wrote. After the chunk's last pass the copy
//! becomes the seat's page (the shadow adopted: no copy back, the page ids swap). A cut given up gives the shadow back,
//! and the seat's page is the one its last committed pass left, so the chunk runs again from its first pass's first
//! layer over the same bits.
//!
//! **Between segments** inside a pass the residual stream (every branch of every row) and the seat table the pass read
//! are copied into buffers of their own ([`CutKept`], allocated under the one budget only) at their exact
//! bytes, the pending write of the segment's last layer launched first (the next read's fused write and norm are the
//! same bits as the two launched in turn). The rows' ids, positions, lengths, the seat arrays and the staged n-gram rows
//! are the host's, written again at the next segment. A pass's end ends its segment; the next pass is written whole
//! (its rows embedded, its table and side rows) by the next segment. A decode round between two segments runs its own
//! launches over the step buffers.
//!
//! **The cut's key is the call, not a seat** (ABI 82 will cut a call of several seats' chunks): the call's rows, its
//! pass rows, its head, and each walked seat's table row at the chunk's reach as the first segment read it. Another pass
//! naming a walked seat, another cut, a release, a restore and a reset of a walked seat give the cut up; a call whose
//! rows or table rows differ from the key's gives it up and starts a new one. A call whose cut goes on is not prepared
//! again by the plugin, and a chunk from position zero over a seat that holds positions is never cut (its reset is an
//! effect a `BUSY` may not have).

use std::sync::PoisonError;
use std::time::{Duration, Instant};

use crate::engine::pages::PageTake;
use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineError, StepRow, fail};

use super::step::{PassShape, RoutedStreamPass, le_words, put_words};
use super::{NvidiaStreamEngine, R};

/// **The shadow pages a cut walks its seats' records in**, past the seats' pages and the verify lanes' shadows in every
/// arena: one under the one budget (a cut is one call's lone chunk; the page a record of `P`, mapped as it is taken and
/// priced by nothing else), none outside it, where every pass runs whole.
pub(crate) const fn cut_pages(one_budget: bool) -> usize {
    if one_budget { 1 } else { 0 }
}

/// **The rows of the widest pass a cut keeps between its segments**: the host's chunk, the narrowest wide word.
pub(crate) const CUT_PASS_ROWS: usize = super::WIDE_WORDS[0];

/// **The bytes of a cut pass's kept stream and table**, in [`CutKept::new`]'s order: every branch of [`CUT_PASS_ROWS`] rows
/// of the stream, and the table of one piece (the floor's rows, every block: a wide pass's pieces share its rows); none
/// outside the one budget, where no pass is cut.
pub(crate) fn cut_sizes(
    shape: &super::StreamEngineShape,
    limits: &crate::engine::EngineLimits,
    one_budget: bool,
) -> Vec<u64> {
    if !one_budget {
        return Vec::new();
    }
    let floor = limits.max_rows.min(super::STREAM_MAX_ROWS) as u64;
    vec![
        floor.max(CUT_PASS_ROWS as u64) * u64::from(shape.stream_width()) * 4,
        floor * limits.max_blocks as u64 * 4,
    ]
}

/// **A cut pass's stream and table kept between its segments** (ABI 80).
pub(crate) struct CutKept {
    stream: crate::driver::DeviceBuffer,
    table: crate::driver::DeviceBuffer,
}

impl CutKept {
    /// The two buffers of [`cut_sizes`], `None` outside the one budget.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(
        card: &std::sync::Arc<crate::driver::Card>,
        shape: &super::StreamEngineShape,
        limits: &crate::engine::EngineLimits,
        one_budget: bool,
    ) -> R<Option<Self>> {
        let sizes = cut_sizes(shape, limits, one_budget);
        let [stream, table] = sizes.as_slice() else {
            return Ok(None);
        };
        Ok(Some(Self {
            stream: crate::engine::zeros(card, *stream as usize)?,
            table: crate::engine::zeros(card, *table as usize)?,
        }))
    }
}

/// **A prompt chunk a cut left at a layer's end** (ABI 80).
pub(crate) struct ChunkCut {
    /// The call's rows: the key the same call offered again matches.
    rows: Vec<StepRow>,
    /// The rows of each of the chunk's passes (the last takes the rest).
    pass_rows: usize,
    /// Whether the chunk's last pass runs the head.
    head: bool,
    /// The pass the next segment runs (its index among the chunk's passes).
    pass: usize,
    /// That pass's figures as its first segment wrote them; `None` where the pass is still to be written.
    shape: Option<PassShape>,
    /// The layer the next segment starts at.
    next: usize,
    /// Each walked seat and the shadow page its record is walked in.
    walked: Vec<(usize, u32)>,
    /// The blocks the chunk's last row reaches.
    reach: usize,
    /// Each walked seat's table row at the chunk's reach, as the first segment read it: a word that moved a block gives
    /// the cut up.
    tables: Vec<u32>,
}

impl ChunkCut {
    /// The rows of pass `pass` of the chunk.
    fn rows_of(&self, pass: usize) -> &[StepRow] {
        let at = pass * self.pass_rows;
        &self.rows[at..(at + self.pass_rows).min(self.rows.len())]
    }

    /// The chunk's passes.
    fn passes(&self) -> usize {
        self.rows.len().div_ceil(self.pass_rows)
    }

    /// **The call the layer prices know pass `pass` by**: its rows and the position behind its last.
    fn priced(&self, pass: usize) -> (usize, usize) {
        let rows = self.rows_of(pass);
        let end = rows.last().map_or(0, |row| row.position as usize + 1);
        (rows.len(), end)
    }
}

/// **How a budgeted prompt chunk answered**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutStep {
    /// The chunk ran to its end (whole, or its last segment): its seat stands past its rows, the last pass's head (where
    /// asked) read as an uncut last pass leaves it.
    Ran,
    /// The chunk stopped at a layer's end: nothing is committed, the same call goes on from there.
    Cut,
}

impl NvidiaStreamEngine {
    /// **Whether this engine cuts a lone prompt chunk** (ABI 80): no drafter follows its passes (a drafter's taps are
    /// captured inside the pass, a slot a pass).
    pub(crate) fn cuts_prompt_passes(&self) -> bool {
        self.drafter.is_none() && self.cut_kept.is_some()
    }

    /// **The pieces of a prompt pass of `rows` rows of one seat**: the floor's rows each, the last the rest; `None` for a pass
    /// of one piece, which runs as a pass of whole seats.
    fn pieces_of(&self, rows: usize) -> Option<Vec<usize>> {
        let floor = self.limits.max_rows;
        (rows > floor).then(|| {
            (0..rows)
                .step_by(floor)
                .map(|at| floor.min(rows - at))
                .collect()
        })
    }

    /// **One budgeted prompt chunk of one seat's `rows`** in passes of `pass_rows` (the call's lone chunk; `head` where
    /// its last row is read), a pass past the floor's rows a wide one over the scratch mapped now: the call's cut goes on
    /// where it holds one of the same key, a new chunk starts otherwise.
    /// Each segment runs the layers that fit what is left of `budget` (at least one) by the price of a layer at the pass's
    /// rows and depth ([`tenta_schedule::layer_prices::LayerPrices`]),
    /// never past its pass's end; at a pass's end the call goes on into the next pass while a layer's time is left. A
    /// chunk whose last pass reaches its last layer ends as the uncut road does and answers
    /// [`CutStep::Ran`]. A chunk with no shadow page to walk in, or whose passes stage the seat's stored history
    /// ([`Self::stages_history`]), runs whole, its passes in order.
    ///
    /// # Errors
    /// A refused pass (by name, with no effect), or a driver refusal (the cut given up).
    pub(crate) fn prompt_pass_cut(
        &mut self,
        rows: &[StepRow],
        pass_rows: usize,
        head: bool,
        budget: Duration,
    ) -> R<CutStep> {
        if rows.is_empty() || pass_rows == 0 {
            return Err(EngineError("a cut prompt chunk of no row".into()));
        }
        // refused before the cut held is touched: a segment past the scratch mapped now would write past its buffers
        let widest = self.wide_pass_rows().min(CUT_PASS_ROWS);
        if pass_rows.min(rows.len()) > widest {
            return Err(EngineError(format!(
                "a cut prompt chunk in passes of {pass_rows} rows, past the {widest} a cut runs now"
            )));
        }
        let goes_on = self.held_cut().as_ref().is_some_and(|cut| {
            cut.rows == rows
                && cut.pass_rows == pass_rows
                && cut.head == head
                && self.tables_of(cut) == cut.tables
        });
        if !goes_on {
            // a cut of another key is given up, its shadow pages back, before this chunk takes one
            self.drop_cut();
            let seat = rows[0].slot as usize;
            // the seat's page (taken where it holds none) and the page its record is walked in; a chunk that stages its
            // stored history is never cut (its windows are held across a layer's pieces, and a decode round between two
            // segments would read the store under them), so it runs whole as a chunk with no shadow page does
            let page = self.page_for(seat)?;
            let shadow = if self.stages_history(rows) {
                None
            } else {
                self.cut_page(seat)?
            };
            let Some(shadow) = shadow else {
                for (pass, chunk) in rows.chunks(pass_rows).enumerate() {
                    let last = (pass + 1) * pass_rows >= rows.len();
                    let how = RoutedStreamPass {
                        prompt: true,
                        head: head && last,
                    };
                    self.pass_in(
                        chunk,
                        chunk.len(),
                        self.pieces_of(chunk.len()).as_deref(),
                        how,
                    )?;
                }
                return Ok(CutStep::Ran);
            };
            let reach = rows
                .iter()
                .map(|row| (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1)
                .max()
                .unwrap_or(1)
                .min(self.limits.max_blocks);
            let cut = ChunkCut {
                rows: rows.to_vec(),
                pass_rows,
                head,
                pass: 0,
                shape: None,
                next: 0,
                walked: vec![(seat, shadow)],
                reach,
                tables: Vec::new(),
            };
            let tables = self.tables_of(&cut);
            *self.held_cut() = Some(ChunkCut { tables, ..cut });
            if let Err(error) = self.walk_from(page, shadow) {
                self.drop_cut();
                return Err(error);
            }
        }
        // a pass's end within the budget goes on into the next pass while a layer's time is left, so a segment ends at a
        // pass's end only where the budget does
        let started = Instant::now();
        loop {
            let left = budget.saturating_sub(started.elapsed());
            match self.cut_segment(left) {
                Err(error) => {
                    self.drop_cut();
                    return Err(error);
                }
                Ok(CutStep::Ran) => return Ok(CutStep::Ran),
                Ok(CutStep::Cut) => {
                    let next = self
                        .held_cut()
                        .as_ref()
                        .filter(|cut| cut.shape.is_none())
                        .map(|cut| cut.priced(cut.pass));
                    let left = budget.saturating_sub(started.elapsed());
                    let fits = next
                        .and_then(|call| self.cut_prices.of(call))
                        .is_some_and(|layer| left >= layer);
                    if !fits {
                        return Ok(CutStep::Cut);
                    }
                }
            }
        }
    }

    /// **Gives up the cut that walks any of `seats`** (ABI 80): a word moved the seat.
    pub(crate) fn drop_cut_naming(&self, seats: impl IntoIterator<Item = usize>) {
        let walked: Vec<usize> = self
            .held_cut()
            .as_ref()
            .map(|cut| cut.walked.iter().map(|(seat, _)| *seat).collect())
            .unwrap_or_default();
        if seats.into_iter().any(|seat| walked.contains(&seat)) {
            self.drop_cut();
        }
    }

    /// **Whether the cut held walks `seat`**: its call offered again goes on from the layer it left, so the seat is not
    /// prepared again (a chunk from zero would reset the seat's own page under a cut that commits nothing).
    pub(crate) fn walks_a_cut(&self, seat: usize) -> bool {
        self.held_cut()
            .as_ref()
            .is_some_and(|cut| cut.walked.iter().any(|(walked, _)| *walked == seat))
    }

    /// **The rows of the widest pass a cut of `seat`'s chunk runs now**: [`CUT_PASS_ROWS`], and the floor's where the cut
    /// held walks the seat in the floor's passes: it ends in them. A chunk that lost the scratch of its wide pass so starts
    /// again at most once, however often the pool lends that scratch while its call goes on.
    pub(crate) fn cut_rows_of(&self, seat: usize) -> usize {
        let floor = self.limits.max_rows;
        match self.held_cut().as_ref() {
            Some(cut)
                if cut.pass_rows <= floor
                    && cut.walked.iter().any(|(walked, _)| *walked == seat) =>
            {
                floor
            }
            _ => CUT_PASS_ROWS,
        }
    }

    /// **Gives up the cut held**, its shadow pages back.
    pub(crate) fn drop_cut(&self) {
        let cut = self.held_cut().take();
        if let Some(cut) = cut {
            let mut pages = self
                .state_pages
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for (seat, _) in cut.walked {
                pages.give_back_shadow(seat);
            }
        }
    }

    /// Whether a cut is held (tests).
    #[cfg(test)]
    pub(crate) fn holds_a_cut(&self) -> bool {
        self.held_cut().is_some()
    }

    /// The cut held, locked.
    fn held_cut(&self) -> std::sync::MutexGuard<'_, Option<ChunkCut>> {
        self.pass_cut.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// **A page the cut walks `seat`'s record in**: the seat's verify shadow, taken now (`None` where no shadow page is
    /// free or the card cannot map one: the chunk then runs whole).
    fn cut_page(&self, seat: usize) -> R<Option<u32>> {
        let taken = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_shadow(seat, &mut super::pool::StreamPages(self))?;
        Ok(match taken {
            PageTake::Taken(page) => Some(page as u32),
            PageTake::NoPage | PageTake::NoRoom => None,
        })
    }

    /// **The walk's start**: page `from`'s every part copied into page `to` at its exact bytes.
    fn walk_from(&self, from: u32, to: u32) -> R<()> {
        for (buffer, bytes) in self.page_parts() {
            let source = buffer.view(from as usize * bytes, bytes).map_err(fail)?;
            let target = buffer.view(to as usize * bytes, bytes).map_err(fail)?;
            source.copy_to_async(&target, &self.stream).map_err(fail)?;
        }
        Ok(())
    }

    /// **Each walked seat's table row at the chunk's reach**, in walk order.
    fn tables_of(&self, cut: &ChunkCut) -> Vec<u32> {
        let width = self.limits.max_blocks;
        cut.walked
            .iter()
            .flat_map(|(seat, _)| &self.tables[seat * width..seat * width + cut.reach])
            .copied()
            .collect()
    }

    /// **The bytes the kept stream and table hold** of a pass: its rows' every branch, its widest piece's table rows.
    fn kept_bytes(&self, shape: &PassShape) -> (usize, usize) {
        (
            shape.m as usize * self.shape.stream_width() as usize * 4,
            shape.table_rows() as usize * shape.table_blocks as usize * 4,
        )
    }

    /// The kept stream and table (the one budget's; a cut is never started without them).
    fn kept(&self) -> R<&CutKept> {
        self.cut_kept
            .as_ref()
            .ok_or_else(|| EngineError("a prompt pass cut outside the one budget".into()))
    }

    /// **A device copy of `bytes` from the start of `from` to the start of `to`** on the engine's stream.
    fn copy_kept(
        &self,
        from: &crate::driver::DeviceBuffer,
        to: &crate::driver::DeviceBuffer,
        bytes: usize,
    ) -> R<()> {
        let source = from.view(0, bytes).map_err(fail)?;
        source
            .copy_to_async(&to.view(0, bytes).map_err(fail)?, &self.stream)
            .map_err(fail)
    }

    /// **The next segment's step buffers**: a pass still to be written written whole (its rows embedded, its seat
    /// arrays naming the walked pages, its table and staged n-gram rows), or a pass the cut left mid-way as it left it
    /// (the kept stream and table copied back, the host's words written again).
    fn resume_cut(&mut self, mut cut: ChunkCut) -> R<ChunkCut> {
        let rows = cut.rows_of(cut.pass).to_vec();
        // the walked page of the chunk's one seat, named by every piece of the pass
        let Some(&(_, page)) = cut.walked.first() else {
            return Err(EngineError("a prompt pass cut that walks no seat".into()));
        };
        let pages = |shape: &PassShape| le_words(shape.entry_rows().iter().map(|_| page));
        let Some(shape) = cut.shape.as_ref() else {
            let last = cut.pass + 1 == cut.passes();
            let how = RoutedStreamPass {
                prompt: true,
                head: cut.head && last,
            };
            // the cut is out of the engine's hands while its pass is written (a pass gives up a cut naming its seat); it
            // never stages, as its start decided (a chunk that stages runs whole): the windows' plan is the engine's, and
            // a decode word or another seat's staged pass between two segments replaces it, so every pass reads its
            // stored blocks in place, the same bits
            let pieces = self.pieces_of(rows.len());
            let shape = self.put_pass(&rows, rows.len(), pieces.as_deref(), how, false)?;
            put_words(&self.buffers.pages, &pages(&shape))?;
            cut.shape = Some(shape);
            return Ok(cut);
        };
        let b = &self.buffers;
        let (stream, table) = self.kept_bytes(shape);
        let table_bytes = self.side_rows_of(&rows)?;
        put_words(&b.table_rows, &table_bytes)?;
        put_words(&b.ids, &le_words(rows.iter().map(|r| r.token)))?;
        put_words(&b.pos, &le_words(rows.iter().map(|r| r.position)))?;
        put_words(&b.lens, &le_words(rows.iter().map(|r| r.position + 1)))?;
        put_words(&b.pages, &pages(shape))?;
        put_words(&b.starts, &le_words(shape.entry_rows().iter().map(|_| 0)))?;
        put_words(&b.counts, &le_words(shape.entry_rows().into_iter()))?;
        let kept = self.kept()?;
        self.copy_kept(&kept.stream, &b.stream, stream)?;
        self.copy_kept(&kept.table, &b.table, table)?;
        Ok(cut)
    }

    /// **One segment of the cut held**: its pass written or put back, the layers within `budget` up to the pass's end,
    /// then the chunk's end (the walked pages adopted), the pass's end (the next pass to be written), or the cut kept
    /// mid-pass (the pending write launched, the stream and table copied aside).
    fn cut_segment(&mut self, budget: Duration) -> R<CutStep> {
        let Some(cut) = self.held_cut().take() else {
            return Err(EngineError("no prompt pass cut to go on with".into()));
        };
        let walked = cut.walked.clone();
        let cut = match self.resume_cut(cut) {
            Ok(cut) => cut,
            Err(error) => {
                // the cut left the engine's hands: its shadow pages go back here
                let mut pages = self
                    .state_pages
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for (seat, _) in walked {
                    pages.give_back_shadow(seat);
                }
                return Err(error);
            }
        };
        let Some(shape) = cut.shape.clone() else {
            return Err(EngineError("a cut pass that was not written".into()));
        };
        let layers = self.layers.len();
        let call = cut.priced(cut.pass);
        let end = self.cut_prices.stop((cut.next, layers), call, budget);
        let last_pass = cut.pass + 1 == cut.passes();
        let head = cut.head && last_pass;
        let started = Instant::now();
        self.cut_segments += 1;
        let ran = (|| {
            let written = self.launch_layers(&shape, cut.next..end)?;
            if end == layers {
                self.launch_end(&shape, head, written)?;
            } else {
                // the pass stands mid-way: its stream and table aside until the next segment
                self.write_pending(&shape, written)?;
                let (stream, table) = self.kept_bytes(&shape);
                let b = &self.buffers;
                let kept = self.kept()?;
                self.copy_kept(&b.stream, &kept.stream, stream)?;
                self.copy_kept(&b.table, &kept.table, table)?;
            }
            self.stream.synchronize().map_err(fail)
        })();
        if let Err(error) = ran {
            *self.held_cut() = Some(cut);
            return Err(error);
        }
        // a later segment that ends its pass is not told: for its few layers it ran the head too
        if end < layers || cut.next == 0 {
            self.cut_prices
                .told(call, end - cut.next, started.elapsed());
        }
        if end < layers {
            *self.held_cut() = Some(ChunkCut { next: end, ..cut });
            return Ok(CutStep::Cut);
        }
        if !last_pass {
            *self.held_cut() = Some(ChunkCut {
                pass: cut.pass + 1,
                shape: None,
                next: 0,
                ..cut
            });
            return Ok(CutStep::Cut);
        }
        let mut pages = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (seat, _) in &cut.walked {
            pages.adopt_shadow(*seat);
        }
        drop(pages);
        self.last_per_seat = if head { shape.m as usize } else { 0 };
        self.last_seats = usize::from(head);
        Ok(CutStep::Ran)
    }
}
