// =============================================================================
// File: sampled_picker.rs
// Description: The sampled pick kernel (`sampled_pick_f32`) with the parameter and record buffers it needs, held by an
//              engine beside its logits: the picks of chosen logits rows under their own sampling parameters, made on
//              the card and answered as the four words of `SampledPickRepr`.
// Example: let picks = picker.pick(&stream, &logits, vocabulary, &[(0, params)])?;
// =============================================================================

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, Function, LoadedModule, Stream};
use crate::emitter::kernels::sampled_pick::{
    PARAMS_BYTES, SAMPLED_RECORD_BYTES, launch_config, params_record, sampled_pick_f32,
    sampled_soft_cap_f32, soft_cap_launch_config,
};
use crate::emitter::kernels::speculative_pick::{
    PROPOSAL_BYTES, proposal_record, speculative_pick_f32,
};
use crate::engine::{EngineError, fail};
use crate::kernel::Target;
use tenta_device::plugin::repr::{
    DraftProposalRepr, SPECULATIVE_DRAWN, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
};

type R<T> = Result<T, EngineError>;

/// **A row to judge**: the row, its parameters and the drafted token after it (none after a run's last row).
pub(crate) type JudgedRow = (u32, SamplingParamsRepr, Option<DraftProposalRepr>);

/// The sampled pick kernel and the buffers of its launches.
pub(crate) struct SampledPicker {
    function: Function,
    _module: Arc<LoadedModule>,
    /// The soft-cap pass over capped records' rows (ABI 71), launched before the pick where a record carries a cap.
    soft_cap: Function,
    _soft_cap_module: Arc<LoadedModule>,
    params: DeviceBuffer,
    records: DeviceBuffer,
    capacity: usize,
    /// Rows lent from the host (a tensor group's whole rows), allocated on the first use.
    lent: Option<DeviceBuffer>,
    /// The pick that judges a drafted token, of a model whose drafter answers drawn proposals ([`Self::judging`]).
    judge: Option<Judge>,
}

/// `speculative_pick_f32` and the proposals it judges.
struct Judge {
    function: Function,
    _module: Arc<LoadedModule>,
    proposals: DeviceBuffer,
}

impl SampledPicker {
    /// A picker for launches of up to `capacity` rows.
    ///
    /// # Errors
    /// An emitter or driver refusal.
    pub(crate) fn new(card: &Arc<Card>, target: Target, capacity: usize) -> R<Self> {
        let kernel = sampled_pick_f32(target).map_err(fail)?;
        let module = card.load_ptx(kernel.image.text()).map_err(fail)?;
        let cap = sampled_soft_cap_f32(target).map_err(fail)?;
        let cap_module = card.load_ptx(cap.image.text()).map_err(fail)?;
        Ok(Self {
            function: module.function(&kernel.descriptor.name).map_err(fail)?,
            _module: module,
            soft_cap: cap_module.function(&cap.descriptor.name).map_err(fail)?,
            _soft_cap_module: cap_module,
            params: crate::engine::step_zeros(card, PARAMS_BYTES * capacity)?,
            records: crate::engine::step_zeros(card, SAMPLED_RECORD_BYTES * capacity)?,
            capacity,
            lent: None,
            judge: None,
        })
    }

    /// Whether the picker judges drafted tokens.
    pub(crate) const fn judges(&self) -> bool {
        self.judge.is_some()
    }

    /// The bytes [`Self::judging`] takes for `rows` rows.
    pub(crate) const fn judge_bytes(rows: usize) -> usize {
        PROPOSAL_BYTES * rows
    }

    /// **The picker judges drafted tokens too**: its kernel loaded and its proposals' room taken.
    ///
    /// # Errors
    /// An emitter or driver refusal.
    pub(crate) fn judging(&mut self, card: &Arc<Card>, target: Target) -> R<()> {
        let kernel = speculative_pick_f32(target).map_err(fail)?;
        let module = card.load_ptx(kernel.image.text()).map_err(fail)?;
        self.judge = Some(Judge {
            function: module.function(&kernel.descriptor.name).map_err(fail)?,
            _module: module,
            proposals: crate::engine::step_zeros(card, Self::judge_bytes(self.capacity))?,
        });
        Ok(())
    }

    /// **The speculative picks of the listed rows** (ABI 46), `(row, its parameters, the drafted token after it)` each, in order:
    /// `SpeculativePickRepr::of_row` of the row, bit for bit. A row with no token after it, or a proposal the definition judges as
    /// none, is the plain draw. Each row is named once.
    ///
    /// # Errors
    /// As [`Self::pick`], or a picker that judges nothing.
    pub(crate) fn pick_speculative(
        &self,
        stream: &Stream,
        logits: &DeviceBuffer,
        width: u32,
        rows: &[JudgedRow],
    ) -> R<Vec<SpeculativePickRepr>> {
        let judge = self.judge.as_ref().ok_or("a picker that judges no draft")?;
        let (mut plain, mut judged, mut proposals) = (Vec::new(), Vec::new(), Vec::new());
        for (at, (row, params, proposal)) in rows.iter().enumerate() {
            let record = proposal
                .as_ref()
                .and_then(|proposal| proposal_record(proposal, params, width as usize));
            if let Some(record) = record {
                judged.push((at, (*row, *params)));
                proposals.extend(record);
            } else {
                plain.push((at, (*row, *params)));
            }
        }
        let mut answers = vec![SpeculativePickRepr::default(); rows.len()];
        let picks: Vec<_> = plain.iter().map(|(_, pick)| *pick).collect();
        for ((at, _), [token, candidates, ..]) in
            plain.iter().zip(self.pick(stream, logits, width, &picks)?)
        {
            let none = token == SampledPickRepr::NONE_TOKEN;
            answers[*at] = SpeculativePickRepr {
                token,
                verdict: if none { u32::MAX } else { SPECULATIVE_DRAWN },
                candidates,
                reserved: 0,
            };
        }
        let picks: Vec<_> = judged.iter().map(|(_, pick)| *pick).collect();
        let draw = self.admitted(&picks)?;
        let Some(launch) = launch_config(picks.len() as u32) else {
            return Ok(answers);
        };
        self.params_of(&draw)?.write(&draw.params).map_err(fail)?;
        judge
            .proposals
            .view(0, proposals.len())
            .and_then(|room| room.write(&proposals))
            .map_err(fail)?;
        self.cap(stream, logits, width, &draw)?;
        judge.function.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(logits),
                Arg::Ptr(&self.params),
                Arg::Ptr(&judge.proposals),
                Arg::Ptr(&self.records),
                Arg::U32(width),
            ],
            Some(stream),
        )?;
        for ((at, _), [token, verdict, candidates, reserved]) in
            judged.iter().zip(self.waited(stream, picks.len())?)
        {
            answers[*at] = SpeculativePickRepr {
                token,
                verdict,
                candidates,
                reserved,
            };
        }
        Ok(answers)
    }

    /// The first `count` records, the stream waited for.
    fn waited(&self, stream: &Stream, count: usize) -> R<Vec<[u32; 4]>> {
        stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0u8; SAMPLED_RECORD_BYTES * count];
        self.records
            .view(0, bytes.len())
            .map_err(fail)?
            .read(&mut bytes)
            .map_err(fail)?;
        Ok(record_words(&bytes))
    }

    /// **The sampled picks of whole rows lent from the host**, `rows[j]` under `params[j]`: the rows are copied to the
    /// card, picked by the same kernel as rows the engine computed, so the records are the same bits. The room for
    /// the rows is allocated at the first call and grows only when a call is wider.
    ///
    /// # Errors
    /// Rows of different widths, more rows than the picker holds, or a driver refusal (an allocation too).
    pub(crate) fn pick_lent(
        &mut self,
        stream: &Stream,
        rows: &[&[f32]],
        params: &[SamplingParamsRepr],
    ) -> R<Vec<[u32; 4]>> {
        let width = rows.first().map_or(0, |row| row.len());
        if rows.len() != params.len() || rows.iter().any(|row| row.len() != width) {
            return Err(EngineError(
                "lent rows of different widths or without their parameters".into(),
            ));
        }
        let bytes = rows.len() * width * 4;
        if self.lent.as_ref().is_none_or(|room| room.len() < bytes) {
            self.lent = Some(self.params.card().alloc(bytes.max(16)).map_err(fail)?);
        }
        let room = self.lent.as_ref().ok_or("lent rows without room")?;
        for (at, row) in rows.iter().enumerate() {
            let words: Vec<u8> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
            room.view(at * width * 4, width * 4)
                .map_err(fail)?
                .write(&words)
                .map_err(fail)?;
        }
        let jobs: Vec<(u32, SamplingParamsRepr)> = params
            .iter()
            .enumerate()
            .map(|(at, entry)| (at as u32, *entry))
            .collect();
        self.pick(stream, room, width as u32, &jobs)
    }

    /// Whether the room for `rows` lent rows of `width` is held, allocating it if not; the error is the allocation's.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn reserve_lent(&mut self, rows: usize, width: usize) -> R<()> {
        let bytes = rows * width * 4;
        if self.lent.as_ref().is_none_or(|room| room.len() < bytes) {
            self.lent = Some(self.params.card().alloc(bytes.max(16)).map_err(fail)?);
        }
        Ok(())
    }

    /// **The sampled picks of the listed rows**, `(row of the logits, parameters of that row)` each, in order: one
    /// block a row on `stream` behind what is queued there, waited for, and the records read. Each record is
    /// `SampledPickRepr::of_row` of the row under its parameters, bit for bit. `width` is the row's width. A record
    /// that carries a soft-cap (ABI 71) caps its row in place, so the row holds the capped values afterwards.
    ///
    /// # Errors
    /// What [`Self::admitted`] refuses, or a driver refusal.
    pub(crate) fn pick(
        &self,
        stream: &Stream,
        logits: &DeviceBuffer,
        width: u32,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> R<Vec<[u32; 4]>> {
        let draw = self.admitted(picks)?;
        if draw.rows.is_empty() {
            return Ok(Vec::new());
        }
        self.params_of(&draw)?.write(&draw.params).map_err(fail)?;
        self.queue(stream, logits, width, &draw)?;
        self.waited(stream, draw.rows.len())
    }

    /// **The launch that draws `picks`**, admitted before anything is written: its parameter records, for a caller that
    /// writes them to [`Self::params_of`] itself, in its stream's order, before [`Self::queue`].
    ///
    /// # Errors
    /// More rows than the picker holds, or a row named twice in a launch where a record carries a soft-cap (the soft-cap
    /// pass caps each record's row in place).
    fn admitted(&self, picks: &[(u32, SamplingParamsRepr)]) -> R<DrawnRows> {
        if picks.len() > self.capacity {
            return Err(EngineError(format!(
                "{} sampled rows are outside the {} the picker holds",
                picks.len(),
                self.capacity
            )));
        }
        let capped = tenta_device::plugin::repr::any_soft_cap(
            &picks.iter().map(|(_, params)| *params).collect::<Vec<_>>(),
        );
        if capped {
            let mut rows: Vec<u32> = picks.iter().map(|(row, _)| *row).collect();
            rows.sort_unstable();
            if rows.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(EngineError(
                    "a capped launch names a row twice: the soft-cap pass caps each record's row in place"
                        .into(),
                ));
            }
        }
        Ok(DrawnRows {
            rows: picks.iter().map(|(row, _)| *row).collect(),
            params: picks
                .iter()
                .flat_map(|(row, params)| params_record(params, *row))
                .collect(),
            capped,
        })
    }

    /// **The drawn rows of a chained round of `rows` rows** (ABI 70), `None` for a greedy one: [`Self::admitted`]'s, held to
    /// the round.
    ///
    /// # Errors
    /// A draw of no row of the round, or what [`Self::admitted`] refuses.
    pub(crate) fn draw_of_round(
        &self,
        draws: &[(u32, SamplingParamsRepr)],
        rows: usize,
    ) -> R<Option<DrawnRows>> {
        if draws.iter().any(|(row, _)| *row as usize >= rows) {
            return Err(EngineError("a draw of no row of its round".into()));
        }
        let draw = self.admitted(draws)?;
        Ok((!draw.rows.is_empty()).then_some(draw))
    }

    /// Where `draw`'s parameter records lie on the card.
    ///
    /// # Errors
    /// Records past the picker's room.
    pub(crate) fn params_of(&self, draw: &DrawnRows) -> R<DeviceView<'_>> {
        self.params.view(0, draw.params.len()).map_err(fail)
    }

    /// **Queues `draw` behind a round's greedy picks** (ABI 70): its launch, then its records copied over the greedy ones of
    /// its rows in `picked` (a record a logits row, both kinds sixteen bytes with the token first), a copy a run of
    /// neighbouring rows. So a round's picks lie in one buffer whatever their kinds: the round behind reads its tokens there
    /// and the host collects it whole.
    ///
    /// # Errors
    /// A row past `picked`, or a driver refusal.
    pub(crate) fn queue_over(
        &self,
        stream: &Stream,
        (logits, width): (&DeviceBuffer, u32),
        draw: &DrawnRows,
        picked: &DeviceBuffer,
    ) -> R<()> {
        self.queue(stream, logits, width, draw)?;
        let mut first = 0;
        for run in draw.rows.chunk_by(|before, after| before + 1 == *after) {
            let bytes = SAMPLED_RECORD_BYTES * run.len();
            let place = picked
                .view(SAMPLED_RECORD_BYTES * run[0] as usize, bytes)
                .map_err(fail)?;
            self.records
                .view(SAMPLED_RECORD_BYTES * first, bytes)
                .and_then(|records| records.copy_to_async(&place, stream))
                .map_err(fail)?;
            first += run.len();
        }
        Ok(())
    }

    /// Queues the soft-cap pass over `draw`'s rows where a record carries a cap.
    fn cap(&self, stream: &Stream, logits: &DeviceBuffer, width: u32, draw: &DrawnRows) -> R<()> {
        if draw.capped {
            let launch =
                soft_cap_launch_config(draw.rows.len() as u32, width).ok_or("soft-cap launch")?;
            self.soft_cap.launch(
                launch.grid,
                launch.block,
                0,
                &[Arg::Ptr(logits), Arg::Ptr(&self.params), Arg::U32(width)],
                Some(stream),
            )?;
        }
        Ok(())
    }

    /// **Queues `draw` on `stream`** over `logits` (rows of `width`), its parameter records written before it in the
    /// stream's order: the soft-cap pass where a record carries a cap, then the pick. Nothing is waited for.
    ///
    /// # Errors
    /// A driver refusal.
    fn queue(&self, stream: &Stream, logits: &DeviceBuffer, width: u32, draw: &DrawnRows) -> R<()> {
        let rows = draw.rows.len() as u32;
        let Some(launch) = launch_config(rows) else {
            return Ok(());
        };
        self.cap(stream, logits, width, draw)?;
        self.function.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(logits),
                Arg::Ptr(&self.params),
                Arg::Ptr(&self.records),
                Arg::U32(width),
            ],
            Some(stream),
        )?;
        Ok(())
    }
}

/// **One launch of the sampled pick**, admitted ([`SampledPicker::admitted`]): the rows it draws, their parameter records
/// and whether one carries a soft-cap.
pub(crate) struct DrawnRows {
    rows: Vec<u32>,
    params: Vec<u8>,
    capped: bool,
}

impl DrawnRows {
    /// The parameter records' bytes, as [`SampledPicker::params_of`] takes them.
    pub(crate) fn params(&self) -> &[u8] {
        &self.params
    }
}

/// The bytes the parameter records of `rows` drawn rows take in a staging region.
#[must_use]
pub(crate) const fn draw_params_bytes(rows: usize) -> usize {
    PARAMS_BYTES * rows
}

/// The four words of each pick record of `bytes` (a greedy record is as wide as a sampled one).
pub(crate) fn record_words(bytes: &[u8]) -> Vec<[u32; 4]> {
    bytes
        .as_chunks::<SAMPLED_RECORD_BYTES>()
        .0
        .iter()
        .map(|record| {
            let word = |at: usize| {
                u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
            };
            [word(0), word(4), word(8), word(12)]
        })
        .collect()
}
