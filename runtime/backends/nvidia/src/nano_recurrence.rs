// =============================================================================
// File: nano_recurrence.rs
// Description: The GDP layers of a Nano stage over the rows of any of its seats.
// Example: ops.seat_runs(0, &[(record, 1)], &mut uploads)?; let update = ops.queue_recurrent(layer)?;
// =============================================================================

use super::super::products::{MOST_SLICES, NanoTurn};
use super::super::side::SideRoad;
use super::super::{NanoArenas, error};
use super::branches;
use super::{Gains, MODEL, NanoOperators, Update, debit, residual};
use crate::driver::{
    Arg, CLASS_GRANULE, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap, Stream,
};
use crate::emitter::kernels::nemochonk::block::{
    MOST_RUNS, RUN, nano_gate_rows, nano_gate_rows_grid, nano_gate_single, nano_gate_single_grid,
    nano_history_halves, nano_history_halves_grid, nano_history_rows, nano_history_rows_grid,
    nano_rates_rows, nano_rates_rows_grid, nano_recurrence_halves, nano_recurrence_halves_grid,
    nano_recurrence_rows, nano_recurrence_rows_grid, nano_run,
};
use crate::emitter::kernels::nemochonk::{
    nano_gate, nano_gate_grid, nano_opening, nano_opening_grid, nano_rates, nano_rates_grid,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::nano_seats::{record_layout, record_places};
use crate::row_staging::Uploads;
use std::sync::Arc;
use tenta_execution_artifact::ManifestTensorDescriptor;
use tenta_tensor_parallel::nemochonk::NanoGdpLayout;

#[path = "nano_unsure.rs"]
mod unsure;
pub(in crate::nano_arena) use unsure::{UNSURE_ROWS, unsure_bytes};

const GDP_HEADS: usize = 24;
const GDP_LAYERS: usize = 32;
const MIXED: usize = GDP_HEADS * 704 * 4;
const RATES: usize = GDP_HEADS * 4 * 4;
const RESULT: usize = GDP_HEADS * 64 * 4;
// Alpha bias and decay gain per head, then the output norm gain.
const SCALES: usize = GDP_HEADS * 2 * 4;
const LAYER_GAINS: usize = SCALES + RESULT;
const TOKEN: usize = MIXED + RATES + RESULT;

/// One token's intermediates followed by the constants of every GDP layer.
const GDP: usize = TOKEN + GDP_LAYERS * LAYER_GAINS;
/// The runs of each slice of a pass, behind the residual streams.
const RUNS_AT: usize = GDP + residual::WORK;
const RUNS: usize = MOST_RUNS * RUN;
/// A slice's runs, and behind them the rows of those runs that follow a kept state.
const TABLES: usize = 2 * RUNS;
/// The address of the inputs of a pass whose rows may be taken back.
const ROOM_AT: usize = RUNS_AT + MOST_SLICES * TABLES;
/// The residual streams share the granule that the GDP work pays for.
pub(super) const WORK: usize = ROOM_AT + 8;
const _: () = assert!(GDP.is_multiple_of(16) && WORK as u64 <= CLASS_GRANULE);

#[derive(Clone, Copy)]
struct Layer {
    filter: usize,
    gains: usize,
}

/// The runs of a slice.
#[derive(Default)]
struct RunTable {
    /// Those that the tables on the card name: those of the slice, and what of them follows a kept state.
    runs: [Vec<[u8; RUN]>; 2],
    /// How many each table was last given, each of a seat.
    given: [usize; 2],
}

pub(super) struct Recurrence {
    layers: [Option<Layer>; MODEL.layers],
    /// How the record of a seat is laid out. The prediction head has none.
    records: Option<NanoGdpLayout>,
    /// What of a lone row's layer runs beside its large products and its recurrence.
    side: SideRoad,
    rates: Arc<LoadedKernel>,
    opening: Arc<LoadedKernel>,
    gate: Arc<LoadedKernel>,
    rates_rows: Arc<LoadedKernel>,
    state_rows: Arc<LoadedKernel>,
    history_rows: Arc<LoadedKernel>,
    gate_rows: Arc<LoadedKernel>,
    /// The gate of a prompt block in binary32, where the plan coded the prompt.
    gate_single: Option<Arc<LoadedKernel>>,
    /// The state and the history of a prompt block whose planes lie in FP16.
    halves: Option<[Arc<LoadedKernel>; 2]>,
    work: DeviceBuffer,
    /// The table of each slice, and the one whose rows the next launches take.
    tables: [RunTable; MOST_SLICES],
    on: usize,
    /// Where a drafter is attached, what its tokens need until they are accepted.
    unsure: Option<unsure::Unsure>,
}

impl Recurrence {
    /// The constants come from the decoded and checked host vectors, so the
    /// device copy accepts exactly the storage types that those accept.
    pub(super) fn bind(
        weights: &NanoArenas,
        m: &[ManifestTensorDescriptor],
        vectors: &Gains,
        left: &mut u64,
    ) -> Result<Self, EngineError> {
        let card = weights.buffers[0].card();
        let target = target_of(card)?;
        let mut layers = [None; MODEL.layers];
        let mut constants = Vec::with_capacity(GDP_LAYERS * LAYER_GAINS);
        for i in weights.layers() {
            if branches(i).ok_or("missing Nano layer")?.0 {
                continue;
            }
            let slot = layers.get_mut(i).ok_or("missing Nano layer")?;
            let key = format!("blk.{i}.ssm_conv1d.weight");
            let t = m
                .iter()
                .find(|t| t.name == key)
                .ok_or("missing Nano convolution")?;
            let g = t.nano_row_geometry().map_err(error)?;
            let (rank, start, len) = weights.resident(t.span, t.offset, g.rows)?;
            if rank != 0
                || len != t.length
                || g.columns != 4
                || g.ggml_type != 0
                || len != (MIXED * 4) as u64
            {
                return Err("invalid Nano convolution weights".into());
            }
            *slot = Some(Layer {
                filter: usize::try_from(start).map_err(error)?,
                gains: TOKEN + constants.len(),
            });
            for (key, count) in [
                ("ssm_dt.bias", GDP_HEADS),
                ("ssm_a.weight", GDP_HEADS),
                ("ssm_norm.weight", GDP_HEADS * 64),
            ] {
                let gain = vectors
                    .get(i)
                    .and_then(|v| v.get(key))
                    .filter(|v| v.len() == count)
                    .ok_or("missing Nano GDP gain")?;
                constants.extend(gain.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        // A stage of a span leaves the room of the other layers' constants unused.
        if TOKEN + constants.len() > GDP {
            return Err("unexpected Nano GDP layer count".into());
        }
        debit(left, WORK)?;
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)
        };
        let rates = load(nano_rates(target))?;
        let opening = load(nano_opening(target))?;
        let gate = load(nano_gate(target))?;
        let rates_rows = load(nano_rates_rows(target))?;
        let state_rows = load(nano_recurrence_rows(target))?;
        let history_rows = load(nano_history_rows(target))?;
        let gate_rows = load(nano_gate_rows(target))?;
        let coded = weights.prompt().codes.is_some();
        let gate_single = coded.then(|| load(nano_gate_single(target))).transpose()?;
        let halves = || -> Result<_, EngineError> {
            Ok([
                load(nano_recurrence_halves(target))?,
                load(nano_history_halves(target))?,
            ])
        };
        let halves = coded.then(halves).transpose()?;
        let work = card.alloc(WORK)?;
        let head = weights.part.is_head();
        if !head {
            work.view(TOKEN, constants.len())?.write(&constants)?;
        }
        let records = (!head).then(|| record_layout(&weights.layers()));
        Ok(Self {
            layers,
            records: records.transpose()?,
            side: SideRoad::beside_attention(card)?,
            rates,
            opening,
            gate,
            rates_rows,
            state_rows,
            history_rows,
            gate_rows,
            gate_single,
            halves,
            work,
            tables: Default::default(),
            on: 0,
            unsure: None,
        })
    }

    /// Where the matrix and the history of a layer lie in the record of a seat.
    fn places(&self, id: usize) -> Result<[u64; 2], EngineError> {
        let records = self.records.as_ref();
        record_places(records.ok_or("no Nano record of this part")?, id)
    }

    /// Take the rows of a pass into the states of their seats. Bind the planes of the queries, keys and values, the filters,
    /// the runs, the rates and the results. `halved` planes are in FP16.
    fn queue_state(
        &self,
        halved: bool,
        views: [&DeviceView<'_>; 5],
        [matrix, history]: [Arg<'_>; 2],
        rows: usize,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let invalid = || EngineError::from("invalid Nano recurrence");
        let bytes = views.map(DeviceView::len);
        let (program, grid) = if halved {
            let [program, _] = self.halves.as_ref().ok_or_else(invalid)?;
            (program, nano_recurrence_halves_grid(rows, bytes))
        } else {
            (&self.state_rows, nano_recurrence_rows_grid(rows, bytes))
        };
        let grid = grid.ok_or_else(invalid)?;
        let [planes, filters, runs, rates, results] = views.map(Arg::View);
        let count = Arg::U32(rows as u32);
        let args = [
            planes, filters, runs, rates, results, count, matrix, history,
        ];
        program.launch(&grid, &args, stream).map_err(error)
    }

    /// Take the planes and the runs of [`Self::queue_state`] into the histories behind it. The planes stay as they are until
    /// this has read them.
    fn queue_history(
        &self,
        halved: bool,
        [planes, runs]: [&DeviceView<'_>; 2],
        history: Arg<'_>,
        rows: usize,
        stream: Option<&Stream>,
    ) -> Result<(), EngineError> {
        let invalid = || EngineError::from("invalid Nano history");
        let bytes = [planes, runs].map(DeviceView::len);
        let (program, grid) = if halved {
            let [_, program] = self.halves.as_ref().ok_or_else(invalid)?;
            (program, nano_history_halves_grid(rows, bytes))
        } else {
            (&self.history_rows, nano_history_rows_grid(rows, bytes))
        };
        let grid = grid.ok_or_else(invalid)?;
        let count = Arg::U32(rows as u32);
        let args = [Arg::View(planes), Arg::View(runs), count, history];
        program.launch(&grid, &args, stream).map_err(error)
    }

    /// The room behind the GDP work. It must not outlive this value.
    pub(super) fn residual_room(&self) -> Result<DeviceBuffer, EngineError> {
        Ok(self.work.alias(GDP, residual::WORK)?)
    }
}

impl NanoOperators {
    /// Name where the records of the next pass's seats lie and the consecutive rows that each has in a slice of it. The state
    /// behind the first rows of a run in `cuts`, by its index and their number, is kept inside the pass. Call it for every
    /// slice before the pass queues anything.
    pub(super) fn seat_runs(
        &mut self,
        slice: usize,
        runs: &[(u64, usize)],
        cuts: &[(usize, usize)],
        uploads: &mut Uploads,
    ) -> Result<(), EngineError> {
        let cuts_a_run = |&(run, rows): &(usize, usize)| {
            let own = runs.get(run).map_or(0, |&(_, rows)| rows);
            (1..own).contains(&rows)
        };
        if !(1..=MOST_RUNS).contains(&runs.len())
            || slice >= MOST_SLICES
            || !cuts.is_sorted_by(|a, b| a.0 < b.0)
            || !cuts.iter().all(cuts_a_run)
        {
            return Err("invalid Nano runs".into());
        }
        let r = &mut self.recurrence;
        let mut first = 0;
        // A graph launches a block for every row that its pass may give a seat.
        let mut tables = [const { [[0; RUN]; MOST_RUNS] }; 2];
        let mut rests = 0;
        for (index, &(record, rows)) in runs.iter().enumerate() {
            let cut = cuts.iter().find(|(run, _)| *run == index);
            let before = cut.map_or(rows, |&(_, before)| before);
            tables[0][index] = nano_run(record, [first, before as u32]);
            if before < rows {
                let rest = [first + before as u32, (rows - before) as u32];
                tables[1][rests] = nano_run(record, rest);
                rests += 1;
            }
            first += rows as u32;
        }
        let own = &mut r.tables[slice];
        let first_table = RUNS_AT + slice * TABLES;
        let places = [first_table, first_table + RUNS];
        for ((table, known), at) in tables.iter().zip(&mut own.runs).zip(places) {
            // the passes that keep nothing leave the second one as it is
            if at != first_table && rests == 0 || table.as_slice() == known.as_slice() {
                continue;
            }
            uploads.put(&r.work.view(at, RUNS)?, table.as_flattened())?;
            table.as_slice().clone_into(known);
        }
        own.given = [runs.len(), rests];
        Ok(())
    }

    /// Let the next launches take the runs of a slice of the pass.
    pub(super) fn on_runs(&mut self, slice: usize) {
        self.recurrence.on = slice;
    }

    /// Queue one GDP layer of a decode row alone and leave its update unread. The input is the row at the scratch start. The
    /// rates and the openings of the gate run beside the large products, and the history moves on beside the gate and the
    /// output product. An error after the first submission leaves the operators failed.
    pub(super) fn queue_recurrent(&mut self, id: usize) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano recurrence");
        let r = &self.recurrence;
        let layer = r.layers.get(id).copied().flatten().ok_or_else(invalid)?;
        let places = r.places(id)?.map(Arg::U64);
        let w = self.weights.buffers[0].view(layer.filter, MIXED * 4)?;
        let runs = r.work.view(RUNS_AT, RUN)?;
        let rates = r.work.view(MIXED, RATES)?;
        let result = r.work.view(MIXED + RATES, RESULT)?;
        let scales = r.work.view(layer.gains, SCALES)?;
        let norm = r.work.view(layer.gains + SCALES, RESULT)?;
        self.failed = true;
        let row = self.products.stage_gdp(id, &r.side)?;
        let grid =
            nano_rates_grid([row.rates.len(), scales.len(), rates.len()]).ok_or_else(invalid)?;
        let args = [&row.rates, &scales, &rates].map(Arg::View);
        {
            let side = r.side.stream()?;
            let on = side.as_deref();
            r.rates.launch(&grid, &args, on).map_err(error)?;
            let views = [&row.gate, &row.opening];
            let grid = nano_opening_grid(views.map(DeviceView::len)).ok_or_else(invalid)?;
            let opened = r.opening.launch(&grid, &views.map(Arg::View), on);
            opened.map_err(error)?;
        }
        r.side.end()?;
        r.side.join()?;
        let [_, history] = places;
        r.queue_state(
            false,
            [&row.qkv, &w, &runs, &rates, &result],
            places,
            1,
            None,
        )?;
        r.side.fork()?;
        let on = r.side.stream()?;
        r.queue_history(false, [&row.qkv, &runs], history, 1, on.as_deref())?;
        drop(on);
        r.side.end()?;
        let views = [&result, &row.gate, &row.opening, &norm, &row.gated];
        let grid = nano_gate_grid(views.map(DeviceView::len)).ok_or_else(invalid)?;
        r.gate
            .launch(&grid, &views.map(Arg::View), None)
            .map_err(error)?;
        let at = self.products.finish_gdp(id)?;
        self.recurrence.side.join()?;
        Ok(Update { at, extra: None })
    }

    /// `queue_recurrent` for the rows of a pass, whose input lies at the start of its scratch and whose seats
    /// [`Self::seat_runs`] named. The updates and the planes of every seat have the bits of one call a row. `keep` queues the
    /// copies of the states that are kept inside the pass, where the seats stand on them.
    pub(super) fn queue_recurrent_rows(
        &mut self,
        id: usize,
        pass: NanoTurn,
        keep: impl FnOnce() -> Result<(), EngineError>,
    ) -> Result<Update, EngineError> {
        let tokens = pass.tokens();
        let invalid = || EngineError::from("invalid Nano recurrence block");
        let r = &self.recurrence;
        let layer = r.layers.get(id).copied().flatten().ok_or_else(invalid)?;
        let count = Arg::U32(tokens as u32);
        let places = r.places(id)?.map(Arg::U64);
        // A graph serves every pass of its rows, each of which may be another seat's. A prompt knows its runs.
        let runs = match pass {
            NanoTurn::Rows(_) => tokens,
            _ => r.tables[r.on].given[0],
        };
        let runs = r.work.view(RUNS_AT + r.on * TABLES, runs * RUN)?;
        let w = self.weights.buffers[0].view(layer.filter, MIXED * 4)?;
        let scales = r.work.view(layer.gains, SCALES)?;
        let norm = r.work.view(layer.gains + SCALES, RESULT)?;
        self.failed = true;
        // A prompt's launches are long, so nothing waits for memory beside them.
        let side = matches!(pass, NanoTurn::Rows(_)).then_some(&r.side);
        let b = self.products.stage_gdp_rows(id, pass, side)?;
        // The planes are read until the last result is written, so the results take the place of the consumed input.
        let result = b.mixed.part(0, b.result.len())?;
        let rate_grid =
            nano_rates_rows_grid(tokens, [b.projected.len(), scales.len(), b.rates.len()])
                .ok_or_else(invalid)?;
        let gate_bytes = [result.len(), b.gate.len(), norm.len(), b.gated.len()];
        // Only a prompt has a gate of its own.
        let single = r.gate_single.as_ref();
        let single = single.filter(|_| matches!(pass, NanoTurn::Block(_)));
        let (gate, gate_grid) = match single {
            Some(gate) => (gate, nano_gate_single_grid(tokens, gate_bytes)),
            None => (&r.gate_rows, nano_gate_rows_grid(tokens, gate_bytes)),
        };
        let gate_grid = gate_grid.ok_or_else(invalid)?;
        {
            let views = [&b.projected, &scales, &b.rates].map(Arg::View);
            let args = [views.as_slice(), &[count]].concat();
            let on = side.map(SideRoad::stream).transpose()?.flatten();
            let rates = r.rates_rows.launch(&rate_grid, &args, on.as_deref());
            rates.map_err(error)?;
        }
        if let Some(side) = side {
            side.end()?;
            side.join()?;
        }
        let [_, history] = places;
        let views = [&b.qkv, &w, &runs, &b.rates, &result];
        if !r.queue_unsure(id, views, places, tokens)? {
            r.queue_state(b.halved, views, places, tokens, None)?;
            if let Some(side) = side {
                side.fork()?;
            }
            let on = side.map(SideRoad::stream).transpose()?.flatten();
            r.queue_history(b.halved, [&b.qkv, &runs], history, tokens, on.as_deref())?;
            drop(on);
            if let Some(side) = side {
                side.end()?;
            }
        }
        if matches!(pass, NanoTurn::Block(_)) && r.tables[r.on].given[1] > 0 {
            // the rows behind the kept states go on from them, as those of another pass would
            keep()?;
            let at = RUNS_AT + r.on * TABLES + RUNS;
            let rests = r.work.view(at, r.tables[r.on].given[1] * RUN)?;
            r.queue_state(
                b.halved,
                [&b.qkv, &w, &rests, &b.rates, &result],
                places,
                tokens,
                None,
            )?;
            r.queue_history(b.halved, [&b.qkv, &rests], history, tokens, None)?;
        }
        let mut args = [&result, &b.gate, &norm, &b.gated].map(Arg::View).to_vec();
        args.extend(single.map(|_| count));
        gate.launch(&gate_grid, &args, None).map_err(error)?;
        let at = self.products.finish_gdp_rows(id, pass)?;
        if matches!(pass, NanoTurn::Rows(_)) {
            self.recurrence.side.join()?;
        }
        Ok(Update { at, extra: None })
    }

    /// Queue what the heads of a GDP layer need of a block's rows, for a pass whose heads are on several cards: the planes in
    /// FP16 and the rates, which `pack` takes away. The gate waits in a place of its own, so other blocks may run until
    /// [`Self::finish_heads`].
    pub(super) fn queue_heads(
        &mut self,
        id: usize,
        pass: NanoTurn,
        gate: &DeviceView<'_>,
        pack: impl FnOnce([&DeviceView<'_>; 2]) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let tokens = pass.tokens();
        let invalid = || EngineError::from("invalid Nano heads");
        let r = &self.recurrence;
        let layer = r.layers.get(id).copied().flatten().ok_or_else(invalid)?;
        let scales = r.work.view(layer.gains, SCALES)?;
        let b = self.products.stage_gdp_rows(id, pass, None)?;
        let bytes = [b.projected.len(), scales.len(), b.rates.len()];
        let grid = nano_rates_rows_grid(tokens, bytes).filter(|_| b.halved);
        let views = [&b.projected, &scales, &b.rates].map(Arg::View);
        let args = [views.as_slice(), &[Arg::U32(tokens as u32)]].concat();
        let queued = r.rates_rows.launch(&grid.ok_or_else(invalid)?, &args, None);
        queued.map_err(error)?;
        pack([&b.qkv, &b.rates])?;
        gate.copy_from(&b.gate)?;
        self.products.wait_for_heads();
        Ok(())
    }

    /// Queue the rest of [`Self::queue_heads`]: `unpack` brings the results of all heads, `[rows, 24, 64]`.
    pub(super) fn finish_heads(
        &mut self,
        id: usize,
        pass: NanoTurn,
        gate: &DeviceView<'_>,
        unpack: impl FnOnce(&DeviceView<'_>) -> Result<(), EngineError>,
    ) -> Result<Update, EngineError> {
        let invalid = || EngineError::from("invalid Nano gate");
        let r = &self.recurrence;
        let layer = r.layers.get(id).copied().flatten().ok_or_else(invalid)?;
        let norm = r.work.view(layer.gains + SCALES, RESULT)?;
        let [result, gated] = self.products.gdp_end(pass)?;
        unpack(&result)?;
        let views = [&result, gate, &norm, &gated];
        let grid = nano_gate_single_grid(pass.tokens(), views.map(DeviceView::len));
        let mut args = views.map(Arg::View).to_vec();
        args.push(Arg::U32(pass.tokens() as u32));
        let program = r.gate_single.as_ref().ok_or_else(invalid)?;
        let queued = program.launch(&grid.ok_or_else(invalid)?, &args, None);
        queued.map_err(error)?;
        let at = self.products.finish_gdp_rows(id, pass)?;
        Ok(Update { at, extra: None })
    }
}
