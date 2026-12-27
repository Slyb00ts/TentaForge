// =============================================================================
// File: nano_unsure.rs
// Description: The GDP layers of a Nano stage over rows that may be taken back: their inputs wait in a room of the card, and the
//              states take those that are kept.
// Example: ops.unsure_from(0, &mut uploads)?; ops.queue_unsure(..)?; ops.keep_rows((0, 4), &[(record, [0, 2])], &mut uploads)?;
// =============================================================================

//! A recurrent state cannot give a row back. So a pass whose rows nobody has accepted yet leaves the states of its seats as they
//! are, and copies what the recurrence read of its rows, 67,968 bytes a row and layer. Once it is known which of them stay, the
//! programs of every other pass take those from there. The state behind them has the bits of a pass of the kept rows alone: the
//! rule has no other input than the state and the rows.
//!
//! **The kept rows go into the states beside the prediction head**, which reads none of them and drafts next: 72 small launches,
//! 0.65 ms of one GB10. Everything else of the stage waits for them ([`NanoOperators::join_kept`]).

use super::{
    Arg, DeviceBuffer, DeviceView, EngineError, LoadedKernel, MIXED, MOST_RUNS, ModuleMap,
    NanoOperators, RATES, RESULT, ROOM_AT, RUN, Recurrence, SideRoad, Uploads, error,
    nano_recurrence_rows_grid, nano_run, target_of,
};
use crate::emitter::kernels::nemochonk::block::{nano_recurrence_unsure, nano_unsure_room};
use std::sync::Arc;

/// The rows of all passes that wait for their answers at once.
pub(in crate::nano_arena) const UNSURE_ROWS: usize = 128;
/// Behind the inputs: the results of the kept rows, which nobody reads again, and the runs of the kept rows.
const BEHIND: usize = MOST_RUNS * RESULT + UNSURE_ROWS * RUN;

/// The bytes that a stage with so many GDP layers holds for such rows.
pub(in crate::nano_arena) const fn unsure_bytes(layers: usize) -> usize {
    UNSURE_ROWS * layers * nano_unsure_room(1) + BEHIND
}

pub(super) struct Unsure {
    /// The stream on which the kept rows go into the states, and whether the default one has yet to wait for it. It goes before
    /// the room does, and waits for its work.
    beside: SideRoad,
    open: bool,
    program: Arc<LoadedKernel>,
    room: DeviceBuffer,
    /// The GDP layers of the stage, in their order.
    layers: Vec<usize>,
    /// Whether the rows that are queued or recorded now may be taken back.
    on: bool,
}

impl Unsure {
    /// The bytes of the room before the inputs of row `at` of the room.
    fn before(&self, at: usize) -> usize {
        at * self.layers.len() * nano_unsure_room(1)
    }

    /// Where the inputs of a layer start in those of a pass of `rows` rows.
    fn part(&self, id: usize, rows: usize) -> Result<usize, EngineError> {
        let layer = self.layers.iter().position(|&layer| layer == id);
        let layer = layer.ok_or("a Nano layer without a recurrence")?;
        Ok(layer * nano_unsure_room(rows))
    }
}

impl Recurrence {
    /// The program of a pass whose rows may be taken back, in the place of the states and the histories. `false` for every
    /// other pass, with nothing queued. The views are the planes, the filters, the runs, the rates and the results.
    pub(super) fn queue_unsure(
        &self,
        id: usize,
        views: [&DeviceView<'_>; 5],
        [matrix, history]: [Arg<'_>; 2],
        rows: usize,
    ) -> Result<bool, EngineError> {
        let Some(unsure) = self.unsure.as_ref().filter(|unsure| unsure.on) else {
            return Ok(false);
        };
        let grid = nano_recurrence_rows_grid(rows, views.map(DeviceView::len));
        let grid = grid.ok_or("invalid Nano recurrence")?;
        let word = self.work.view(ROOM_AT, 8)?;
        let part = Arg::U64(unsure.part(id, rows)? as u64);
        let [planes, filters, runs, rates, results] = views.map(Arg::View);
        let count = Arg::U32(rows as u32);
        let args = [
            planes,
            filters,
            runs,
            rates,
            results,
            count,
            matrix,
            history,
            Arg::View(&word),
            part,
        ];
        unsure.program.launch(&grid, &args, None).map_err(error)?;
        Ok(true)
    }
}

impl NanoOperators {
    /// Make the room, once. The card must have [`unsure_bytes`] for it.
    pub(in super::super) fn open_unsure(&mut self) -> Result<(), EngineError> {
        if self.recurrence.unsure.is_some() {
            return Ok(());
        }
        let layers = self.recurrence.layers.iter().enumerate();
        let layers: Vec<_> = layers.filter_map(|(id, layer)| layer.map(|_| id)).collect();
        let card = self.weights.buffers[0].card();
        let kernel = nano_recurrence_unsure(target_of(card)?);
        let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
        let program = ModuleMap::new()
            .load(card, &kernel.descriptor, &kernel.image)
            .map_err(error)?;
        self.recurrence.unsure = Some(Unsure {
            program,
            room: card.alloc(unsure_bytes(layers.len()))?,
            layers,
            on: false,
            beside: SideRoad::apart(card)?,
            open: false,
        });
        Ok(())
    }

    /// Give the room back. No pass that uses it may be queued.
    pub(in super::super) fn close_unsure(&mut self) {
        self.recurrence.unsure = None;
    }

    /// Whether the rows that are queued or recorded from here on may be taken back.
    pub(in super::super) fn set_unsure(&mut self, on: bool) -> Result<(), EngineError> {
        match &mut self.recurrence.unsure {
            Some(unsure) => unsure.on = on,
            None if on => return Err("no room for Nano rows that may be taken back".into()),
            None => {}
        }
        Ok(())
    }

    /// Let the inputs of the next pass lie from row `at` of the room on.
    pub(in super::super) fn unsure_from(
        &mut self,
        at: usize,
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let unsure = self.recurrence.unsure.as_ref();
        let unsure = unsure.ok_or("no room for Nano rows that may be taken back")?;
        let from = unsure.room.view(unsure.before(at), nano_unsure_room(1))?;
        let word = self.recurrence.work.view(ROOM_AT, 8)?;
        Ok(uploads.put(&word, &from.address().to_le_bytes())?)
    }

    /// Let what the default stream has next wait for the states that [`Self::keep_rows`] goes on with beside it. Whoever reads or
    /// writes a state calls this first.
    pub(in super::super) fn join_kept(&mut self) -> Result<(), EngineError> {
        let Some(unsure) = &mut self.recurrence.unsure else {
            return Ok(());
        };
        if std::mem::take(&mut unsure.open) {
            unsure.beside.join()?;
        }
        Ok(())
    }

    /// Wait on the host for the states that [`Self::keep_rows`] goes on with, also behind a failed launch. A wait for the card
    /// leaves them out.
    pub(in super::super) fn settle_kept(&self) -> Result<(), EngineError> {
        let unsure = self.recurrence.unsure.as_ref();
        unsure.map_or(Ok(()), |unsure| unsure.beside.settle())
    }

    /// Take the kept rows of a pass of `rows` rows, whose inputs lie from row `at` of the room on, into the states. A run names
    /// the record of its seat, its first row in the pass and how many of its rows are kept, one at least. They run behind what is
    /// queued and beside what comes next, up to [`Self::join_kept`].
    pub(in super::super) fn keep_rows(
        &mut self,
        (at, rows): (usize, usize),
        runs: &[(u64, [usize; 2])],
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let r = &self.recurrence;
        let unsure = r.unsure.as_ref();
        let unsure = unsure.ok_or("no room for Nano rows that may be taken back")?;
        let inside = |&(_, [first, kept]): &(u64, [usize; 2])| kept > 0 && first + kept <= rows;
        if runs.is_empty() || at + rows > UNSURE_ROWS || !runs.iter().all(inside) {
            return Err("invalid Nano rows to keep".into());
        }
        let results = unsure.before(UNSURE_ROWS);
        let table = results + MOST_RUNS * RESULT + at * RUN;
        let results = unsure.room.view(results, rows * RESULT)?;
        let table = unsure.room.view(table, runs.len() * RUN)?;
        let entries = runs.iter();
        let entries: Vec<_> = entries
            .map(|&(record, run)| nano_run(record, run.map(|n| n as u32)))
            .collect();
        uploads.put(&table, entries.as_flattened())?;
        unsure.beside.fork()?;
        let beside = unsure.beside.stream()?;
        for &id in &unsure.layers {
            let layer = r.layers[id].ok_or("a Nano layer without a recurrence")?;
            let filters = self.weights.buffers[0].view(layer.filter, MIXED * 4)?;
            let part = unsure.before(at) + unsure.part(id, rows)?;
            let planes = unsure.room.view(part, rows * MIXED)?;
            let rates = unsure.room.view(part + rows * MIXED, rows * RATES)?;
            let places = r.places(id)?.map(Arg::U64);
            let [_, history] = places;
            r.queue_state(
                false,
                [&planes, &filters, &table, &rates, &results],
                places,
                rows,
                beside.as_deref(),
            )?;
            r.queue_history(false, [&planes, &table], history, rows, beside.as_deref())?;
        }
        drop(beside);
        unsure.beside.end()?;
        if let Some(unsure) = &mut self.recurrence.unsure {
            unsure.open = true;
        }
        Ok(())
    }
}
