// =============================================================================
// File: seat_words.rs
// Description: ABI groups 15 and 16 on Metal (TF-P02-077, slice S2): a model's executable bound to
//              its workspace, the seats of the workspace reserved, truncated, released and read, a
//              batched decode over named seats, and the serving-support words.
// Example: backend.bind_model(executable, &seat)?; backend.reserve_seat(&seat, 1024)?;
// =============================================================================

//! **The AMD backend's rules, on this backend's seats** (`crate::seats`): a seat context is
//! admitted against its workspace — unreleased, holding the sealed model the context names, under
//! the same envelope — before any word acts; a bound executable steps only the pair it was bound to,
//! and only while that pair is live.
//!
//! **Every prefix word answers a miss** (the design's D5; AMD's mixed engine answers the same): no
//! prefix store is kept on Metal yet, so a park lands nothing, an unpark finds nothing and the
//! serving core prefills. A miss is an answer, not a refusal — a refusal broke a run with prefix
//! sharing on once, because the caller took the error rather than prefilling.

/// **One chunk of a batched prefill** (groups 31 and 33) as the plugin admitted it.
pub(crate) struct PlannedChunk {
    pub(crate) slot: u32,
    /// The chunk answers a row (`PREFILL_CHUNK_DECIDES`).
    pub(crate) decides: bool,
    /// The chunk is a decode step of its seat (ABI 65, `PREFILL_CHUNK_DECODE_ROW`): its passes are a decode road's; every
    /// other chunk's are a prompt chunk's (the engines' `prompt_rows`).
    pub(crate) decode_row: bool,
    pub(crate) first: u64,
    pub(crate) tokens: Vec<u32>,
    /// One past the prompt's last token (ABI 48).
    pub(crate) prompt_end: u64,
}

/// One entry's answer: its whole logits row, or (group 33) the greedy pick of that row.
pub(crate) enum SeatAnswer<'a> {
    Row(&'a mut [f32]),
    Pick(&'a mut tenta_device::plugin::repr::GreedyPickRepr),
    /// (ABI 45) the sampled pick of the row under these parameters (the generator counter already
    /// the row's own).
    Sampled(
        &'a mut tenta_device::plugin::repr::SampledPickRepr,
        tenta_device::plugin::repr::SamplingParamsRepr,
    ),
    /// (ABI 46) the judged pick of the row under these parameters, and the proposal it judges.
    Judged(
        &'a mut tenta_device::plugin::repr::SpeculativePickRepr,
        tenta_device::plugin::repr::SamplingParamsRepr,
        Option<tenta_device::plugin::repr::DraftProposalRepr>,
    ),
}

impl SeatAnswer<'_> {
    fn fits(&self, vocabulary: usize) -> bool {
        match self {
            Self::Row(row) => row.len() == vocabulary,
            Self::Pick(_) | Self::Sampled(..) | Self::Judged(..) => true,
        }
    }

    /// What the pass answers for this entry's row.
    fn pick(&self) -> crate::platform::Pick {
        match self {
            Self::Row(_) => crate::platform::Pick::Logits,
            Self::Pick(_) => crate::platform::Pick::Greedy,
            Self::Sampled(_, params) => crate::platform::Pick::Sampled(*params),
            Self::Judged(_, params, draft) => crate::platform::Pick::Judged(*params, *draft),
        }
    }
}

/// One pick an entry: how the pass answers each entry's row.
fn picked_entries(answers: &[SeatAnswer<'_>]) -> Vec<crate::platform::Pick> {
    answers.iter().map(SeatAnswer::pick).collect()
}

/// **Hands a pass's answers to their entries** in order: each row entry the next unflagged row's
/// logits, each pick entry the next flagged row's record, every one exactly once.
fn deliver(
    answers: &mut [SeatAnswer<'_>],
    pass: crate::platform::PassAnswers,
    vocabulary: usize,
) -> AppleResult<()> {
    deliver_to(
        &mut answers.iter_mut().collect::<Vec<_>>(),
        pass,
        vocabulary,
    )
}

/// [`deliver`] to entries wherever they stand (a packed prompt pass's deciding chunks, in call order).
fn deliver_to(
    answers: &mut [&mut SeatAnswer<'_>],
    pass: crate::platform::PassAnswers,
    vocabulary: usize,
) -> AppleResult<()> {
    let width = AppleRefusal::MalformedStepPayload("output row width");
    #[cfg(test)]
    crate::platform::note_read_bytes(pass.read_bytes);
    let (rows, picks, samples, judged) = pass.into_parts();
    let wanted_rows = answers
        .iter()
        .filter(|answer| matches!(answer, SeatAnswer::Row(_)))
        .count();
    if vocabulary == 0
        || rows.len() != wanted_rows * vocabulary
        || picks.len() + samples.len() + judged.len() + wanted_rows != answers.len()
    {
        return Err(width);
    }
    let mut rows = rows.chunks_exact(vocabulary);
    let mut picks = picks.into_iter();
    let mut samples = samples.into_iter();
    let mut judged = judged.into_iter();
    for answer in answers.iter_mut() {
        match &mut **answer {
            SeatAnswer::Row(row) => {
                row.copy_from_slice(rows.next().ok_or(AppleRefusal::OutOfRange)?)
            }
            SeatAnswer::Pick(pick) => **pick = picks.next().ok_or(AppleRefusal::OutOfRange)?,
            SeatAnswer::Sampled(pick, _) => {
                **pick = samples.next().ok_or(AppleRefusal::OutOfRange)?;
            }
            SeatAnswer::Judged(pick, ..) => {
                **pick = judged.next().ok_or(AppleRefusal::OutOfRange)?;
            }
        }
    }
    Ok(())
}

/// **Whether a chunk with the image plan `plan` runs alone.** An engine whose passes take image rows as any others
/// (`any_pass`) packs every chunk. Any other packs the chunks of a seat that has taken none, in this chunk or before it: a
/// projector loaded beside a model says nothing of a prompt without a picture.
fn alone_for_images(plan: Option<&CallPlan>, any_pass: bool) -> bool {
    !any_pass && plan.is_some_and(|plan| plan.after != ImageCursor::default())
}

/// **The packed groups of a batched prefill's chunks** (`executor`'s `prefill_answers`): every chunk not kept out for its
/// image rows (`imaged`, [`alone_for_images`]) and of the packing's lengths, grouped in call order into passes of at most
/// `packing.rows` rows and `packing.runs` runs; a group of one is no group (its chunk runs alone). A chunk marked a decode
/// row joins them where the engine's decode rows `ride` a prompt pass, and runs alone elsewhere.
pub(crate) fn packed_groups(
    chunks: &[PlannedChunk],
    imaged: &[bool],
    packing: crate::stream_program::PromptPacking,
    ride: bool,
) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    let mut open_rows = 0_usize;
    for (index, chunk) in chunks.iter().enumerate() {
        let length = chunk.tokens.len();
        if (chunk.decode_row && !ride)
            || imaged.get(index).is_none_or(|imaged| *imaged)
            || !packing.takes(length)
        {
            continue;
        }
        if open_rows + length > packing.rows || open.len() == packing.runs {
            groups.push(std::mem::take(&mut open));
            open_rows = 0;
        }
        open.push(index);
        open_rows += length;
    }
    groups.push(open);
    groups.retain(|group| group.len() > 1);
    groups
}

/// The answers of a plain rows word: every destination a row.
pub(crate) fn row_answers<'a>(rows: &'a mut [&mut [f32]]) -> Vec<SeatAnswer<'a>> {
    rows.iter_mut()
        .map(|row| SeatAnswer::Row(&mut row[..]))
        .collect()
}

/// **A greedy word's answers in entry order** (ADR-0063): flag `0` takes the next row, flag `1` the
/// next record; every row and every record exactly once.
pub(crate) fn greedy_answers<'a>(
    flags: &[u8],
    rows: &'a mut [&mut [f32]],
    picks: &'a mut [tenta_device::plugin::repr::GreedyPickRepr],
) -> AppleResult<Vec<SeatAnswer<'a>>> {
    let mismatch =
        AppleRefusal::MalformedStepPayload("a greedy word's flags, rows and picks do not agree");
    let picked = flags.iter().filter(|flag| **flag == 1).count();
    if flags.iter().any(|flag| *flag > 1)
        || picked != picks.len()
        || flags.len() - picked != rows.len()
    {
        return Err(mismatch);
    }
    let mut rows = rows.iter_mut();
    let mut picks = picks.iter_mut();
    let mut out = Vec::with_capacity(flags.len());
    for flag in flags {
        if *flag == 1 {
            out.push(SeatAnswer::Pick(
                picks.next().ok_or(AppleRefusal::OutOfRange)?,
            ));
        } else {
            out.push(SeatAnswer::Row(
                &mut rows.next().ok_or(AppleRefusal::OutOfRange)?[..],
            ));
        }
    }
    Ok(out)
}

/// **A sampled word's answers in row order** (ABI 45): `kinds` one per row (`0` takes the next row
/// destination, `1` the next greedy record, `2` the next sampled record under that row's
/// parameters); every destination and record exactly once.
pub(crate) fn sampled_answers<'a>(
    kinds: &[(u8, tenta_device::plugin::repr::SamplingParamsRepr)],
    rows: &'a mut [&mut [f32]],
    greedy: &'a mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &'a mut [tenta_device::plugin::repr::SampledPickRepr],
) -> AppleResult<Vec<SeatAnswer<'a>>> {
    let mismatch =
        AppleRefusal::MalformedStepPayload("a sampled word's kinds, rows and records do not agree");
    let count = |wanted: u8| kinds.iter().filter(|(kind, _)| *kind == wanted).count();
    if kinds.iter().any(|(kind, _)| *kind > 2)
        || count(0) != rows.len()
        || count(1) != greedy.len()
        || count(2) != sampled.len()
    {
        return Err(mismatch);
    }
    let mut rows = rows.iter_mut();
    let mut greedy = greedy.iter_mut();
    let mut sampled = sampled.iter_mut();
    let mut out = Vec::with_capacity(kinds.len());
    for (kind, params) in kinds {
        out.push(match kind {
            0 => SeatAnswer::Row(&mut rows.next().ok_or(AppleRefusal::OutOfRange)?[..]),
            1 => SeatAnswer::Pick(greedy.next().ok_or(AppleRefusal::OutOfRange)?),
            _ => SeatAnswer::Sampled(sampled.next().ok_or(AppleRefusal::OutOfRange)?, *params),
        });
    }
    Ok(out)
}

use super::{AppleBackend, AppleHandleKind, AppleIdentityDefect, AppleRefusal, AppleResult};
use crate::placement;

use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    BatchedStepRepr, ExecutableHandle, ExecutionBufferRepr, PlacementLedgerRepr,
    PlacementReportRepr, PrefixContextRepr, SeatAcquireRepr, SeatCapacityRepr, SeatContextRepr,
    SeatReservationRepr, SeatSupplyRepr, WorkspacePolicyRepr,
};
use tenta_schedule::image_rows::{CallPlan, ImageCursor};

/// A batch of decode steps after admission: see `AppleBackend::admit_steps`.
pub(crate) struct AdmittedSteps {
    model: u64,
    device: u64,
    output: Option<ExecutionBufferRepr>,
    vocabulary: usize,
    chunk: usize,
    named: Vec<(usize, usize)>,
}

impl AdmittedSteps {
    /// The width of one row.
    pub(crate) const fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The model's raw handle and the seats the steps name.
    pub(crate) fn seats(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        self.named.iter().map(|&(seat, _)| (self.model, seat))
    }
}

/// How a `prefill_rows` ended badly: a refusal before any seat moved (the code of its refusal), or a
/// failure after a chunk began, which leaves the named seats where nothing can say (`PARTIAL`).
#[derive(Debug)]
pub enum PrefillRowsFailure {
    Refused(AppleRefusal),
    Partial(AppleRefusal),
}

impl PrefillRowsFailure {
    /// The status this failure crosses the C boundary as.
    #[must_use]
    pub const fn status(&self) -> tenta_device::plugin::status::Status {
        match self {
            Self::Refused(refusal) => refusal.status(),
            Self::Partial(_) => tenta_device::plugin::status::Status::PARTIAL,
        }
    }

    /// [`Self::status`], the refusal behind it recorded as the device's last (group 39), so a `BUSY` here names
    /// room or another rule as every other word's does.
    #[must_use]
    pub fn refused(&self) -> tenta_device::plugin::status::Status {
        use crate::reason::Refused as _;
        let (Self::Refused(refusal) | Self::Partial(refusal)) = self;
        let _ = refusal.refused();
        self.status()
    }
}

impl AppleBackend {
    /// **Admits a seat context**: its shape, its handles' generations, its workspace unreleased and
    /// holding the model it names, under the workspace's envelope. Answers the model's raw handle.
    pub(super) fn admit_seat(
        &mut self,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        seat.admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("SeatContextRepr"))?;
        self.fence(seat.device_incarnation)?;
        self.fence(seat.workspace.generation())?;
        self.fence(seat.model.generation())?;
        let record = self
            .workspaces
            .get(&seat.workspace.0.raw)
            .filter(|record| !record.released)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        if record.security.security_context != seat.security.security_context {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        if record.security.tenant != seat.security.tenant {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::Tenant));
        }
        let raw = record.model.ok_or(AppleRefusal::NoEngine(
            "this workspace holds no sealed model",
        ))?;
        if raw != seat.model.0.raw {
            return Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model));
        }
        // the word is this model's device's (its refusal record, group 39)
        self.word_of_model(raw);
        if !self.models.contains_key(&raw) || !self.engines.contains_key(&raw) {
            return Err(AppleRefusal::NoEngine(
                "this workspace's model is no longer resident",
            ));
        }
        Ok(raw)
    }

    /// The same preamble for a prefix context, read as the seat it names.
    pub(super) fn admit_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        prefix
            .admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("PrefixContextRepr"))?;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: prefix.security,
            device_incarnation: prefix.device_incarnation,
            model: prefix.model,
            workspace: prefix.workspace,
            slot: prefix.slot,
            waiting: prefix.reserved,
        };
        let model = self.admit_seat(&seat, function)?;
        self.engine_of(model)?
            .seat_figures(slot(prefix.slot)?)
            .map(|_| model)
    }

    /// **A bound pair is still live**: its workspace unreleased and holding this model, the model
    /// resident on the executable's own device. `execute` and `decode_batched` both ask it.
    pub(super) fn admit_binding(&self, model: u64, workspace: u64, device: u64) -> AppleResult<()> {
        let live = self
            .workspaces
            .get(&workspace)
            .is_some_and(|record| !record.released && record.model == Some(model))
            && self.models.get(&model).map(|held| held.device) == Some(device);
        if live {
            Ok(())
        } else {
            Err(AppleRefusal::NoEngine(
                "this executable is not bound to a live model",
            ))
        }
    }

    pub(super) fn engine_of(&self, model: u64) -> AppleResult<&crate::platform::PlatformEngine> {
        self.engines
            .get(&model)
            .map(|record| &record.engine)
            .ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))
    }

    pub(super) fn engine_of_mut(
        &mut self,
        model: u64,
    ) -> AppleResult<&mut crate::platform::PlatformEngine> {
        self.engines
            .get_mut(&model)
            .map(|record| &mut record.engine)
            .ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))
    }

    /// **Associates an executable with the `(model, workspace)` pair a seat names.** A binding,
    /// not an authorization: the executable and the model must share a device.
    pub fn bind_model(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::BindModel)?;
        if self.model_host_released(model) {
            return Err(AppleRefusal::ModelAlreadyReleased);
        }
        let raw = self.executable_raw(executable)?;
        self.model_bindings.admit_new(raw)?;
        let device = self
            .executables
            .get(&raw)
            .filter(|record| !record.invalidated)
            .map(|record| record.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        if self.models.get(&model).map(|held| held.device) != Some(device) {
            return Err(AppleRefusal::NoEngine(
                "this executable's device does not hold the model the seat names",
            ));
        }
        if let Some((previous, _)) = self
            .model_bindings
            .insert(raw, (model, seat.workspace.0.raw))
        {
            self.finish_model_release(previous);
        }
        Ok(())
    }

    /// Promises a seat room for `positions`, or answers the shortfall.
    pub fn reserve_seat(
        &mut self,
        seat: &SeatContextRepr,
        positions: u64,
    ) -> AppleResult<SeatReservationRepr> {
        let model = self.admit_seat(seat, GroupFunction::ReserveSeat)?;
        let positions = usize::try_from(positions).map_err(|_| AppleRefusal::OutOfRange)?;
        let index = slot(seat.slot)?;
        self.admit_unmoved(model, index)?;
        let (device, engine) = self.device_and_engine(model)?;
        let shortfall = engine.reserve_seat(device, index, positions)?;
        let prompt_word =
            u32::try_from(engine.seat_prompt_word()).map_err(|_| AppleRefusal::OutOfRange)?;
        Ok(match shortfall {
            None => SeatReservationRepr {
                struct_size: std::mem::size_of::<SeatReservationRepr>(),
                granted: 1,
                prompt_word,
                blocks_wanted: 0,
                blocks_available: 0,
            },
            Some((wanted, available)) => SeatReservationRepr {
                struct_size: std::mem::size_of::<SeatReservationRepr>(),
                granted: 0,
                prompt_word: 0,
                blocks_wanted: wanted as u64,
                blocks_available: available as u64,
            },
        })
    }

    /// Gives back what a seat holds above `positions`, answering the blocks recovered.
    pub fn truncate_seat(&mut self, seat: &SeatContextRepr, positions: u64) -> AppleResult<u64> {
        let model = self.admit_seat(seat, GroupFunction::TruncateSeat)?;
        let positions = usize::try_from(positions).map_err(|_| AppleRefusal::OutOfRange)?;
        let index = slot(seat.slot)?;
        // a group 44 chain on the seat ends here (an import's blocks given back first, after the word's own holds)
        let blocks = self.ending_chain(
            model,
            seat.slot,
            |engine| not_verifying(model, engine, index),
            |engine, device| engine.truncate_seat(device, index, positions),
        )?;
        self.trim_released(model)?;
        Ok(blocks as u64)
    }

    /// **Gives a seat back whole**: every block it holds and every block it was promised.
    pub fn release_seat(&mut self, seat: &SeatContextRepr) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::ReleaseSeat)?;
        let index = slot(seat.slot)?;
        self.ending_chain(
            model,
            seat.slot,
            |_| Ok(()),
            |engine, device| engine.release_seat(device, index),
        )?;
        self.trim_released(model)?;
        Ok(())
    }

    /// **Cuts the model's caches down past its live blocks** once a word gave blocks back, where another workspace of the
    /// device can use the bytes (the memory plan's A12: a give-back the room broker asked for returns them). The blocks the
    /// cut moved below it are renamed in every prefix handle and every seat image being received. A cut the device refuses
    /// leaves the caches as they were and the word keeps its answer (its blocks were given back). **A cut that tore the
    /// pool** (its put-back refused, `crate::seats::SeatPool::commit_compacted`) is the word's answer, [`AppleRefusal::PoolTorn`]
    /// (`DEVICE_LOST`), so the host fences the device.
    pub(super) fn trim_released(&mut self, model: u64) -> AppleResult<()> {
        let Some(device) = self.models.get(&model).map(|held| held.device) else {
            return Ok(());
        };
        let (Some(device), Some(record)) =
            (self.devices.get(&device), self.engines.get_mut(&model))
        else {
            return Ok(());
        };
        let moves = match record.engine.trim_released(&device.device) {
            Ok(moves) => moves,
            Err(AppleRefusal::PoolTorn) => return Err(AppleRefusal::PoolTorn),
            Err(_) => return Ok(()),
        };
        if moves.is_empty() {
            return Ok(());
        }
        // the cut moved blocks below it: every handle and every seat image being received names the new ones
        let renamed: std::collections::HashMap<u32, u32> = moves.into_iter().collect();
        let rename = |blocks: &mut [u32]| {
            for block in blocks {
                if let Some(to) = renamed.get(block) {
                    *block = *to;
                }
            }
        };
        for share in record.shares.values_mut() {
            rename(&mut share.blocks);
        }
        for import in record.transfer.seat_imports.values_mut() {
            import.rename_blocks(rename);
        }
        record.transfer.rename_blocks(rename);
        record.moves.rename_blocks(rename);
        Ok(())
    }

    // ---- seat lifecycle (ABI 41 group 38, ADR-0067 step 3) -------------------------------------

    /// The workspace words of the group name no seat yet: their context's slot is zero.
    pub(super) fn admit_workspace_seat(
        &mut self,
        workspace: &SeatContextRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        if workspace.slot != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "this word names the workspace, slot zero",
            ));
        }
        self.admit_seat(workspace, function)
    }

    /// **The device and the engine of `model`**, for a seat word that may clear a state on the device.
    fn device_and_engine(
        &mut self,
        model: u64,
    ) -> AppleResult<(
        &crate::platform::PlatformDevice,
        &mut crate::platform::PlatformEngine,
    )> {
        let device = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let record = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the model resident on this device has no Metal engine",
        ))?;
        Ok((&device_record.device, &mut record.engine))
    }

    /// **`acquire_seat`**: the lowest seat id nobody took, with what a seat needs (a hybrid's
    /// recurrent buffers), or the pool that could not give with nothing taken.
    pub fn acquire_seat(&mut self, workspace: &SeatContextRepr) -> AppleResult<SeatAcquireRepr> {
        let model = self.admit_workspace_seat(workspace, GroupFunction::AcquireSeat)?;
        let device = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let record = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the model resident on this device has no Metal engine",
        ))?;
        Ok(match record.engine.acquire_seat(&device_record.device)? {
            Ok(seat) => SeatAcquireRepr {
                struct_size: std::mem::size_of::<SeatAcquireRepr>(),
                seat: u32::try_from(seat).map_err(|_| AppleRefusal::OutOfRange)?,
                exhausted: SeatAcquireRepr::EXHAUSTED_NONE,
            },
            Err(pool) => {
                // **An exhausted acquire writes its own record** (the contract in `tenta-device`'s doc of
                // `acquire_seat`, the sentences whole): a full id range is a wait no give cures; a seat's record
                // the budget or the device cannot back now (a hybrid seat's state, a Whisper or a vision seat's
                // buffers) is a shortage of that record's bytes. This backend has no pool of state pages cut by
                // count and takes no seat while a step is in flight, so it writes neither of those sentences.
                if pool == SeatAcquireRepr::EXHAUSTED_SEAT_IDS {
                    crate::reason::note(
                        tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                        "seat-ids: every id of the range is acquired",
                    );
                } else {
                    let bytes = record.engine.acquire_record_bytes().max(1);
                    crate::reason::note(
                        tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
                        &format!("records-short bytes={bytes} need=state"),
                    );
                }
                SeatAcquireRepr {
                    struct_size: std::mem::size_of::<SeatAcquireRepr>(),
                    seat: SeatAcquireRepr::NO_SEAT,
                    exhausted: pool,
                }
            }
        })
    }

    /// **`retire_seat`**: gives a taken seat and what it holds back.
    pub fn retire_seat(&mut self, seat: &SeatContextRepr) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::RetireSeat)?;
        let index = slot(seat.slot)?;
        self.ending_chain(
            model,
            seat.slot,
            |engine| not_verifying(model, engine, index),
            |engine, device| engine.retire_seat(device, index),
        )
    }

    /// **`get_seat_supply`** (advisory): the ids nobody took, the bound of the id range and the
    /// bytes one more seat takes, from the buffers a seat is made of. A hybrid's seats are also
    /// bounded by the memory the device has free.
    pub fn get_seat_supply(&mut self, workspace: &SeatContextRepr) -> AppleResult<SeatSupplyRepr> {
        let model = self.admit_workspace_seat(workspace, GroupFunction::GetSeatSupply)?;
        let engine = self.engine_of(model)?;
        let bound = engine.seat_count() as u64;
        if bound == 0 {
            return Err(AppleRefusal::NoEngine("a voice has no seat"));
        }
        let (free_ids, cost) = engine.seat_supply();
        let device = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let free = match cost {
            0 => free_ids,
            cost => {
                let record = self
                    .devices
                    .get(&device)
                    .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
                let room =
                    placement::report(&self.figures(record)).map_or(0, |report| report.device_free);
                free_ids.min(room / cost)
            }
        };
        Ok(SeatSupplyRepr {
            struct_size: std::mem::size_of::<SeatSupplyRepr>(),
            free_seats: free,
            id_bound: bound,
            seat_acquire_bytes: cost,
            reserved: 0,
        })
    }

    /// **The seat's figures and the workspace's placement report, off one pool read.**
    pub fn get_seat_capacity(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AppleResult<(SeatCapacityRepr, PlacementReportRepr)> {
        let model = self.admit_seat(seat, GroupFunction::GetSeatCapacity)?;
        // under one budget the free blocks are what the account reaches now (A12): another model's map or give-back shows
        self.engine_of_mut(model)?.refit_budget();
        let figures = self.engine_of(model)?.seat_figures(slot(seat.slot)?)?;
        // **A seat that rewinds keeps a prefix store of raw key/value blocks** (the warm-seat tiers
        // and ADR-0055's swap); one that cannot rewind is parked whole with its state, which is no
        // prefix a tier can hold, so its prefix figures are zero (as AMD's mixed engine's are).
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let (per_block, widest) = match (
            record.engine.folds_recurrence(),
            record.engine.transfer_shape(),
        ) {
            (false, Ok(shape)) if record.engine.shares_prefixes() => {
                let Some(per_block) = shape.block_pair_bytes() else {
                    return Err(AppleRefusal::OutOfRange);
                };
                let window_blocks = record
                    .window
                    .div_ceil(crate::placement::METAL_BLOCK_POSITIONS);
                (per_block, per_block * window_blocks)
            }
            _ => (0, 0),
        };
        let policy = self
            .workspaces
            .get(&seat.workspace.0.raw)
            .map(|record| record.policy)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        // **The device's free memory, read now, and the pool's mapped bytes** (S3: the host's warm-up
        // reads both before and after its widest passes, on a one-budget workspace only, so no other
        // kind pays the read)
        let card_free = (placement::pool_mode(&policy) == placement::PoolMode::OneBudget)
            .then(|| {
                self.models
                    .get(&model)
                    .and_then(|held| self.devices.get(&held.device))
                    .map(|device| device.device.can_give())
            })
            .flatten();
        let mapped = record.engine.budget_mapped();
        let capacity = SeatCapacityRepr {
            struct_size: std::mem::size_of::<SeatCapacityRepr>(),
            held_blocks: figures.held_blocks,
            pool_blocks: figures.pool_blocks,
            // The engine runs a pass of any length up to its prompt pass, so it asks for no
            // minimum: zero is "the backend does not say", and the host keeps its own chunk.
            minimum_prefill_chunk: 0,
            prefix_bytes_per_block: per_block,
            prefix_block_positions: if per_block == 0 {
                0
            } else {
                crate::placement::METAL_BLOCK_POSITIONS
            },
            parked_prefix_capacity: record
                .parked
                .budget()
                .saturating_sub(record.parked.used())
                .checked_div(widest)
                .unwrap_or(0),
            widest_parked_prefix_bytes: widest,
        };
        let mut report = placement_report(&policy, &figures, card_free, mapped);
        // the key/value disk store's slots, its free ones and the blocks leaving in spill jobs, from the block table
        (report.store_blocks, report.store_free, report.leaving) = record.engine.store_figures();
        Ok((capacity, report))
    }

    /// A graft writes nothing (D5).
    pub fn graft_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        _bytes: &[u8],
    ) -> AppleResult<u32> {
        self.admit_prefix(prefix, GroupFunction::GraftPrefixBytes)?;
        Ok(0)
    }

    /// **What a batch of decode steps is admitted as**: the model and device it runs on, the
    /// executable's writable output when the word writes there, and the steps as the engine takes
    /// them, `(seat, position, token)`.
    ///
    /// Everything is admitted before the first seat moves: the steps and the presence buffer, the
    /// executable's binding to this live pair, each step's seat named once, its position no
    /// further than its seat stands (a step before it rewinds a dense seat, as a `TFS2` step does;
    /// a recurrent seat starts again only at zero) and inside the window, and its token inside the
    /// vocabulary.
    fn admit_steps(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        presence: usize,
        function: GroupFunction,
        bound: bool,
    ) -> AppleResult<AdmittedSteps> {
        let model = self.admit_seat(seat, function)?;
        if steps.is_empty() || presence != steps.len() {
            return Err(AppleRefusal::MalformedStepPayload(
                "a presence buffer that is not one byte per step",
            ));
        }
        for step in steps {
            step.admit()
                .map_err(|_| AppleRefusal::MalformedStruct("BatchedStepRepr"))?;
        }
        let raw = self.executable_raw(executable)?;
        let (device, output) = {
            let record = self
                .executables
                .get(&raw)
                .filter(|record| !record.invalidated)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
            if self.model_bindings.get(&raw) != Some(&(model, seat.workspace.0.raw)) {
                return Err(AppleRefusal::NoEngine(
                    "this executable is not bound to the model the seat names",
                ));
            }
            // The rows of `step_rows` go to the caller's own storage: the writable buffer the
            // executable was bound over is not looked up, nor read.
            let output = if bound {
                Some(
                    record
                        .allocations
                        .iter()
                        .copied()
                        .find(|buffer: &ExecutionBufferRepr| buffer.is_writable())
                        .ok_or(AppleRefusal::ExecutableNotBound)?,
                )
            } else {
                None
            };
            (record.device, output)
        };
        self.admit_binding(model, seat.workspace.0.raw, device)?;
        self.engine_of(model)?.admit_generation()?;
        let (window, vocabulary, chunk) = self
            .engines
            .get(&model)
            .map(|record| (record.window, record.engine.vocabulary(), record.chunk))
            .ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))?;
        let mut named = Vec::with_capacity(steps.len());
        for step in steps {
            let engine = self.engine_of(model)?;
            let index = slot(step.slot)?;
            if named.iter().any(|&(seat, _)| seat == index) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a batch that names one seat twice",
                ));
            }
            // A step stands where its seat stands, or rewinds it: never past what was written, and
            // a recurrent seat only to zero (`crate::hybrid`).
            let figures = engine.seat_figures(index)?;
            if step.position > figures.held_positions {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a step past the positions its seat holds",
                ));
            }
            if !figures.rewinds && step.position != 0 && step.position != figures.held_positions {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a step that rewinds a recurrent seat",
                ));
            }
            if u64::from(step.token) >= vocabulary as u64 {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a token outside the vocabulary",
                ));
            }
            self.admit_image_step(model, index)?;
            self.admit_unmoved(model, index)?;
            if step.position.checked_add(1).is_none_or(|end| end > window) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "positions past the workspace's selected context",
                ));
            }
            named.push((
                index,
                usize::try_from(step.position + 1).map_err(|_| AppleRefusal::OutOfRange)?,
            ));
        }
        Ok(AdmittedSteps {
            model,
            device,
            output,
            vocabulary,
            chunk,
            named,
        })
    }

    /// **Runs an admitted batch**: one pass for every seat, the weights read once however many seats
    /// step. Answers the rows, one vocabulary wide each, in the order of `steps`.
    fn run_steps(
        &mut self,
        admitted: &AdmittedSteps,
        steps: &[BatchedStepRepr],
        picked: &[crate::platform::Pick],
    ) -> AppleResult<crate::platform::PassAnswers> {
        let model = admitted.model;
        // the caches are cut for every block the batch maps before its demand is admitted (ADR-0069 A2-3: the table
        // hands out only the blocks they hold); a backing short of room is the step's ordinary `BUSY`
        {
            let device_record = self
                .devices
                .get(&admitted.device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
            let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))?;
            // each step writes from its own position (a rewind's below what its seat holds)
            let writes = steps
                .iter()
                .map(|step| {
                    let first =
                        usize::try_from(step.position).map_err(|_| AppleRefusal::OutOfRange)?;
                    Ok((slot(step.slot)?, first, first + 1))
                })
                .collect::<AppleResult<Vec<(usize, usize, usize)>>>()?;
            engine.engine.back_batch(&device_record.device, &writes)?;
        }
        self.engine_of(model)?.admit_batch(&admitted.named)?;
        let mut planned: Vec<(usize, usize, u32)> = Vec::with_capacity(steps.len());
        for step in steps {
            planned.push((
                slot(step.slot)?,
                usize::try_from(step.position).map_err(|_| AppleRefusal::OutOfRange)?,
                step.token,
            ));
        }
        let device_record = self
            .devices
            .get(&admitted.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let arena = &self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .arena;
        let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        let answers = engine.engine.step_batch(
            &device_record.device,
            arena,
            &planned,
            admitted.chunk,
            picked,
        )?;
        if answers.answered() != steps.len() {
            return Err(AppleRefusal::MalformedStepPayload("output row width"));
        }
        Ok(answers)
    }

    /// **One decode step per named seat, each row into the bound output allocation** in submitted
    /// order (the design's D4: a loop of single-token passes, one command buffer per seat).
    ///
    /// The output window must have room for every row, checked before the first seat moves.
    pub fn decode_batched(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
    ) -> AppleResult<u64> {
        let admitted = self.admit_steps(
            executable,
            seat,
            steps,
            presence.len(),
            GroupFunction::DecodeBatched,
            true,
        )?;
        let output = admitted.output.ok_or(AppleRefusal::ExecutableNotBound)?;
        let row_bytes = admitted.vocabulary * 4;
        let (start, length) = self.admit_window(admitted.device, output)?;
        let needed = row_bytes
            .checked_mul(steps.len())
            .ok_or(AppleRefusal::OutOfRange)?;
        if needed > length {
            return Err(AppleRefusal::MalformedStepPayload(
                "a batch of rows wider than the bound output window",
            ));
        }
        let logits = self.run_steps(&admitted, steps, &[])?.into_rows();
        let output_buffer = self
            .allocations
            .get_mut(&output.allocation)
            .filter(|record| record.device == admitted.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Allocation))?;
        let into = output_buffer
            .buffer
            .bytes_mut()
            .get_mut(start..start + needed)
            .ok_or(AppleRefusal::OutOfRange)?;
        for (word, value) in into.as_chunks_mut::<4>().0.iter_mut().zip(logits) {
            *word = value.to_le_bytes();
        }
        presence.fill(1);
        Ok(steps.len() as u64)
    }

    /// **The admission of `step_rows` without destinations** (ABI 36 group 35): the steps checked
    /// as `step_rows` checks them, before the pass is left to the worker.
    pub(crate) fn admit_async_steps(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
    ) -> AppleResult<AdmittedSteps> {
        self.admit_steps(
            executable,
            seat,
            steps,
            steps.len(),
            GroupFunction::EnqueueStepRows,
            false,
        )
    }

    /// The pass of steps [`Self::admit_async_steps`] admitted: their rows, flat.
    pub(crate) fn run_async_steps(
        &mut self,
        admitted: &AdmittedSteps,
        steps: &[BatchedStepRepr],
    ) -> AppleResult<Vec<f32>> {
        Ok(self.run_steps(admitted, steps, &[])?.into_rows())
    }

    /// **One decode step per named seat, each row into its own destination (ADR-0038, group 17).**
    ///
    /// The admission `decode_batched` makes, and the same pass: what it does not do is look up an
    /// output allocation. Each destination must be exactly one vocabulary wide and there must be
    /// one per step, checked before the first seat moves; the call is complete on return.
    pub fn step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> AppleResult<u64> {
        self.step_answers(executable, seat, steps, &mut row_answers(rows), presence)
    }

    /// **`step_rows` with a flag a step** (group 33): the same pass, a flagged step answering the
    /// pick of its row, computed on the device (`pick_rows_f32` in the pass's command buffer), with
    /// no copy of the row to the host.
    #[allow(clippy::too_many_arguments)]
    pub fn step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        flags: &[u8],
        rows: &mut [&mut [f32]],
        picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
        presence: &mut [u8],
    ) -> AppleResult<u64> {
        let mut answers = greedy_answers(flags, rows, picks)?;
        self.step_answers(executable, seat, steps, &mut answers, presence)
    }

    /// **`step_greedy` with a kind a step** (ABI 45 group 42): kind `0` answers the step's row, `1`
    /// its greedy pick and `2` its sampled pick (`SampledPickRepr::of_row` under the step's
    /// parameters), the last two computed on the device in the pass's command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn step_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        kinds: &[u8],
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
        sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
        presence: &mut [u8],
    ) -> AppleResult<u64> {
        if kinds.len() != steps.len() || params.len() != steps.len() {
            return Err(AppleRefusal::MalformedStepPayload(
                "a sampled step with another number of kinds or parameters than steps",
            ));
        }
        let per_step: Vec<_> = kinds.iter().copied().zip(params.iter().copied()).collect();
        let mut answers = sampled_answers(&per_step, rows, greedy, sampled)?;
        self.step_answers(executable, seat, steps, &mut answers, presence)
    }

    /// **`verify_greedy` with a kind a run** (ABI 45 group 42): every row of a run of kind `2`
    /// answers its sampled pick under the run's parameters, the generator counter moved on by the
    /// row's index in the run.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[(u32, u64, Vec<u32>)],
        kinds: &[u8],
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
        sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
    ) -> AppleResult<u64> {
        if kinds.len() != runs.len() || params.len() != runs.len() {
            return Err(AppleRefusal::MalformedStepPayload(
                "a sampled verify with another number of kinds or parameters than runs",
            ));
        }
        let per_row: Vec<_> = runs
            .iter()
            .zip(kinds.iter().zip(params))
            .flat_map(|(run, (kind, own))| {
                (0..run.2.len() as u64).map(move |row| (*kind, own.at_row(row)))
            })
            .collect();
        let mut answers = sampled_answers(&per_row, rows, greedy, sampled)?;
        self.verify_answers(executable, seat, runs, &mut answers)
    }

    /// **`verify_sampled` with judged runs** (ABI 46 group 42): every row of a run of kind `3` answers the judged pick of
    /// the run's next proposal, its last row the plain draw, computed on the device in the pass's command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_speculative(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[(u32, u64, Vec<u32>)],
        kinds: &[u8],
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
        proposals: &[tenta_device::plugin::repr::DraftProposalRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
        sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
        speculative: &mut [tenta_device::plugin::repr::SpeculativePickRepr],
    ) -> AppleResult<u64> {
        let mismatch = || {
            AppleRefusal::MalformedStepPayload(
                "a judged verify's runs, kinds, proposals and records do not agree",
            )
        };
        if kinds.len() != runs.len() || params.len() != runs.len() {
            return Err(mismatch());
        }
        let (mut rows, mut greedy) = (rows.iter_mut(), greedy.iter_mut());
        let (mut sampled, mut speculative) = (sampled.iter_mut(), speculative.iter_mut());
        let mut proposals = proposals.iter();
        let mut answers = Vec::new();
        for ((run, kind), own) in runs.iter().zip(kinds).zip(params) {
            for row in 0..run.2.len() {
                let at = own.at_row(row as u64);
                answers.push(match kind {
                    0 => SeatAnswer::Row(&mut rows.next().ok_or_else(mismatch)?[..]),
                    1 => SeatAnswer::Pick(greedy.next().ok_or_else(mismatch)?),
                    2 => SeatAnswer::Sampled(sampled.next().ok_or_else(mismatch)?, at),
                    3 => {
                        let draft = if row + 1 == run.2.len() {
                            None
                        } else {
                            Some(*proposals.next().ok_or_else(mismatch)?)
                        };
                        SeatAnswer::Judged(speculative.next().ok_or_else(mismatch)?, at, draft)
                    }
                    _ => return Err(mismatch()),
                });
            }
        }
        if rows.next().is_some()
            || greedy.next().is_some()
            || sampled.next().is_some()
            || speculative.next().is_some()
            || proposals.next().is_some()
        {
            return Err(mismatch());
        }
        self.verify_answers(executable, seat, runs, &mut answers)
    }

    fn step_answers(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        answers: &mut [SeatAnswer<'_>],
        presence: &mut [u8],
    ) -> AppleResult<u64> {
        let admitted = self.admit_steps(
            executable,
            seat,
            steps,
            presence.len(),
            GroupFunction::StepRows,
            false,
        )?;
        if answers.len() != steps.len() || answers.iter().any(|a| !a.fits(admitted.vocabulary)) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a row destination that is not one vocabulary wide",
            ));
        }
        let picked = picked_entries(answers);
        let pass = self.run_steps(&admitted, steps, &picked)?;
        deliver(answers, pass, admitted.vocabulary)?;
        presence.fill(1);
        Ok(steps.len() as u64)
    }

    // ---- speculative verify (ABI 20 group 22) --------------------------------------------------

    /// **One verify pass over `runs`** (ABI 20 group 22): the admission `decode_batched` makes — the
    /// seat's workspace and the executable's binding to the live `(model, workspace)` pair — then,
    /// for each run, the model's own verify pass, every row into its destination, in run order,
    /// complete on return. Everything the passes can be refused for is decided before the first
    /// moves (a refusal has no effect): each seat named once, standing exactly at its first
    /// position and committed, its tokens inside the vocabulary and the window, and a destination
    /// of a vocabulary's width for every row.
    pub fn verify_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[(u32, u64, Vec<u32>)],
        rows: &mut [&mut [f32]],
    ) -> AppleResult<u64> {
        self.verify_answers(executable, seat, runs, &mut row_answers(rows))
    }

    /// **`verify_rows` with a flag a run** (group 33): `flags` one per run, `answers` one per row of
    /// the runs, in run order then token order; a flagged run's rows answer their picks.
    pub fn verify_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[(u32, u64, Vec<u32>)],
        flags: &[u8],
        rows: &mut [&mut [f32]],
        picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    ) -> AppleResult<u64> {
        let per_row: Vec<u8> = runs
            .iter()
            .zip(flags)
            .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.2.len()))
            .collect();
        if flags.len() != runs.len() {
            return Err(AppleRefusal::MalformedStepPayload(
                "a greedy verify with another number of flags than runs",
            ));
        }
        let mut answers = greedy_answers(&per_row, rows, picks)?;
        self.verify_answers(executable, seat, runs, &mut answers)
    }

    fn verify_answers(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[(u32, u64, Vec<u32>)],
        rows: &mut [SeatAnswer<'_>],
    ) -> AppleResult<u64> {
        let model = self.admit_seat(seat, GroupFunction::VerifyRows)?;
        let raw = self.executable_raw(executable)?;
        let device = {
            let record = self
                .executables
                .get(&raw)
                .filter(|record| !record.invalidated)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
            if self.model_bindings.get(&raw) != Some(&(model, seat.workspace.0.raw)) {
                return Err(AppleRefusal::NoEngine(
                    "this executable is not bound to the model the seat names",
                ));
            }
            record.device
        };
        self.admit_binding(model, seat.workspace.0.raw, device)?;
        self.engine_of(model)?.admit_generation()?;
        let (window, vocabulary) = self
            .engines
            .get(&model)
            .map(|record| (record.window, record.engine.vocabulary()))
            .ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))?;
        let total: usize = runs.iter().map(|run| run.2.len()).sum();
        if runs.is_empty() || rows.len() != total {
            return Err(AppleRefusal::MalformedStepPayload(
                "a verify with another number of destinations than rows",
            ));
        }
        if rows.iter().any(|row| !row.fits(vocabulary)) {
            return Err(AppleRefusal::MalformedStepPayload("verify row width"));
        }
        // the batch's round boundary: the landed spill jobs committed before its seats are read
        self.settle_spill_jobs(model)?;
        let engine = self.engine_of(model)?;
        let mut named: Vec<usize> = Vec::with_capacity(runs.len());
        for (run_slot, first, tokens) in runs {
            let index = slot(*run_slot)?;
            if named.contains(&index) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a verify that names one seat twice",
                ));
            }
            named.push(index);
            let figures = engine.seat_figures(index)?;
            if engine.verify_pending(index) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            if *first != figures.held_positions {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a verify from a position its seat does not stand at",
                ));
            }
            self.admit_image_step(model, index)?;
            self.admit_unmoved_settled(model, index)?;
            if tokens.is_empty()
                || first
                    .checked_add(tokens.len() as u64)
                    .is_none_or(|end| end > window)
            {
                return Err(AppleRefusal::MalformedStepPayload(
                    "positions past the workspace's selected context",
                ));
            }
            if tokens
                .iter()
                .any(|token| u64::from(*token) >= vocabulary as u64)
            {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a token outside the vocabulary",
                ));
            }
        }
        let mut planned: Vec<(usize, usize, &[u32])> = Vec::with_capacity(runs.len());
        for (run_slot, first, tokens) in runs {
            planned.push((
                slot(*run_slot)?,
                usize::try_from(*first).map_err(|_| AppleRefusal::OutOfRange)?,
                tokens.as_slice(),
            ));
        }
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let arena = &self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .arena;
        let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        // One pass for every run: the weights are read once however many seats verify; a flagged
        // run's rows are picked on the device.
        let picked = picked_entries(rows);
        let pass = engine
            .engine
            .verify_batch(&device_record.device, arena, &planned, &picked)?;
        deliver(rows, pass, vocabulary)?;
        Ok(total as u64)
    }

    // ---- batched prefill (ABI 30 group 31) -----------------------------------------------------

    /// **One prompt chunk on each of several seats** (ABI 30 group 31, ADR-0058): the chunks run one
    /// after another through the engine's own prompt passes; each deciding chunk's last row goes into
    /// the next destination. A chunk not marked a decode row is a prompt chunk: under the W8A8 plan its
    /// passes take the int8 product at any row count (the coordinator's decision of 2026-12-03), where
    /// an `execute` step, a decode step on an executor that offers this group, keeps the decode tile
    /// below the prompt product's floor; under every other plan a chunk is, bit for bit, the `execute`
    /// step of the same tokens at the same first position (the decode tile sums in the prompt
    /// product's order). Everything a chunk can be refused for is decided before the first seat
    /// moves, so a refusal has no effect and answers its own code; a device fault after a chunk
    /// began answers [`PrefillRowsFailure::Partial`], which the host reads as "abandon every seat".
    ///
    /// **The call's cut budget** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers; zero for
    /// none): a lone prompt chunk's pass, or a call of prompt chunks the Stream program packs into one pass (ABI 82, the
    /// amendment of 2026-12-11 on a packed call's cut), may stop at a layer's end after about `cut_ms` milliseconds (the
    /// Stream program's, `hybrid::stream`), answering the ordinary `BUSY` recorded
    /// [`tenta_device::plugin::repr::PROMPT_PASS_CUT`] with nothing committed; every other call and engine runs its
    /// passes whole.
    pub(crate) fn prefill_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[PlannedChunk],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> Result<u64, PrefillRowsFailure> {
        let cut = (cut_ms > 0 && chunks.iter().all(|chunk| !chunk.decode_row))
            .then(|| std::time::Duration::from_millis(u64::from(cut_ms)));
        self.prefill_answers(
            executable,
            seat,
            chunks,
            &mut row_answers(rows),
            (cut, false),
        )
    }

    /// **One seat's consecutive prompt chunks in one word** (ABI 72 group 48 `PromptChunkRun`, the ADR-0013 amendment
    /// of 2026-12-04): the run, admitted whole by the plugin's entry, answers the chunks written whole and, where it
    /// stopped short, the failure that stopped it.
    ///
    /// **Joined** where every chunk but the last is a whole number of the engine's prompt passes and no chunk carries
    /// image rows, or the engine takes those in any pass (NemoChonk Nano): the run is one `prefill_rows` chunk of all
    /// its tokens, so its passes are cut at exactly the chunks' own pass boundaries and run behind one another on the
    /// device where the engine pipelines them ([`crate::engine::DenseEngine::prompt_pipelines`]). Bit for bit the chunks
    /// one a word: the same passes in the same order
    /// (`a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`). A refusal before the seat moved answers zero
    /// chunks and its own code; a fault after a pass began answers `PARTIAL` (where the seat stands is the passes that
    /// completed, which the host does not read: it abandons the seat), the count zero.
    ///
    /// **Otherwise one chunk after another**, each a `prefill_rows` call of that chunk: the first that fails stops the
    /// run with its own failure, the chunks before it written whole and the seat at their end.
    pub(crate) fn prefill_chunk_run(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[PlannedChunk],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> (u64, Result<(), PrefillRowsFailure>) {
        let cut = (cut_ms > 0).then(|| std::time::Duration::from_millis(u64::from(cut_ms)));
        let joins = self.chunk_run_joins(seat, chunks);
        // an engine that keeps a run between two stretches takes it as one call or refuses it; the others run it whole
        let cut = match cut {
            Some(cut) => match self.run_stands(seat, chunks, joins) {
                Ok(stands) => stands.then_some(cut),
                Err(refusal) => return (0, Err(PrefillRowsFailure::Refused(refusal))),
            },
            None => None,
        };
        if joins {
            let (Some(head), Some(last)) = (chunks.first(), chunks.last()) else {
                return (
                    0,
                    Err(PrefillRowsFailure::Refused(
                        AppleRefusal::MalformedStepPayload("an empty prompt chunk run"),
                    )),
                );
            };
            let joined = PlannedChunk {
                slot: head.slot,
                decides: last.decides,
                decode_row: false,
                first: head.first,
                tokens: chunks
                    .iter()
                    .flat_map(|chunk| chunk.tokens.iter().copied())
                    .collect(),
                prompt_end: last.prompt_end,
            };
            return match self.prefill_answers(
                executable,
                seat,
                std::slice::from_ref(&joined),
                &mut row_answers(rows),
                (cut, true),
            ) {
                Ok(_) => (chunks.len() as u64, Ok(())),
                Err(failure) => (0, Err(failure)),
            };
        }
        let mut rows = rows.iter_mut();
        for (written, chunk) in chunks.iter().enumerate() {
            let one = std::slice::from_ref(chunk);
            let answer = if chunk.decides {
                let Some(row) = rows.next() else {
                    return (
                        written as u64,
                        Err(PrefillRowsFailure::Refused(AppleRefusal::OutOfRange)),
                    );
                };
                self.prefill_answers(
                    executable,
                    seat,
                    one,
                    &mut row_answers(std::slice::from_mut(row)),
                    (None, false),
                )
            } else {
                self.prefill_answers(executable, seat, one, &mut [], (None, false))
            };
            if let Err(failure) = answer {
                return (written as u64, Err(failure));
            }
        }
        (chunks.len() as u64, Ok(()))
    }

    /// Whether the engine keeps the chunks of a run as one call that may stop: `false` for one that knows no such run, and a
    /// refusal without any effect where it does not take these.
    fn run_stands(
        &mut self,
        seat: &SeatContextRepr,
        chunks: &[PlannedChunk],
        joins: bool,
    ) -> AppleResult<bool> {
        let model = self.admit_seat(seat, GroupFunction::PrefillChunkRun)?;
        let (Some(head), Some(last)) = (chunks.first(), chunks.last()) else {
            return Ok(false);
        };
        let position = |own| usize::try_from(own).map_err(|_| AppleRefusal::OutOfRange);
        let (at, first) = (slot(head.slot)?, position(head.first)?);
        // no rows for chunks that are not one call: no engine keeps a run of none
        let rows = chunks.iter().filter(|_| joins);
        let rows = rows.map(|chunk| chunk.tokens.len()).sum::<usize>();
        let engine = self.engine_of(model)?;
        engine.takes_joined(at, &(first..first + rows), position(last.prompt_end)?)
    }

    /// **Whether a prompt chunk run is joined into one chunk** ([`Self::prefill_chunk_run`]): every chunk but the last
    /// a whole number of the engine's prompt passes, and no chunk carrying image rows that the engine takes in passes of
    /// their own. Anything this cannot read answers `false`, and the run goes one chunk after another, which refuses it
    /// by its own rules.
    fn chunk_run_joins(&mut self, seat: &SeatContextRepr, chunks: &[PlannedChunk]) -> bool {
        let Ok(model) = self.admit_seat(seat, GroupFunction::PrefillChunkRun) else {
            return false;
        };
        let Some((pass, any_pass)) = self
            .engines
            .get(&model)
            .map(|record| (record.chunk, record.engine.images_ride_any_pass()))
        else {
            return false;
        };
        let Some((_, ahead)) = chunks.split_last() else {
            return false;
        };
        if pass == 0 || ahead.iter().any(|chunk| chunk.tokens.len() % pass != 0) {
            return false;
        }
        chunks.iter().all(|chunk| {
            let (Ok(index), Ok(first)) = (slot(chunk.slot), usize::try_from(chunk.first)) else {
                return false;
            };
            // the joined chunk's own plan reads its image rows, from where the seat stands
            any_pass
                || matches!(
                    self.image_call(model, index, &chunk.tokens, first),
                    Ok(None)
                )
        })
    }

    /// **`prefill_rows` with a flag a chunk** (group 33): a flagged deciding chunk answers the pick
    /// of its row.
    pub(crate) fn prefill_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[PlannedChunk],
        flags: &[u8],
        rows: &mut [&mut [f32]],
        picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    ) -> Result<u64, PrefillRowsFailure> {
        let deciding: Vec<u8> = chunks
            .iter()
            .zip(flags)
            .filter(|(chunk, _)| chunk.decides)
            .map(|(_, flag)| *flag)
            .collect();
        if flags.len() != chunks.len()
            || chunks
                .iter()
                .zip(flags)
                .any(|(chunk, flag)| !chunk.decides && *flag != 0)
        {
            return Err(PrefillRowsFailure::Refused(
                AppleRefusal::MalformedStepPayload(
                    "a greedy prefill flags a chunk that decides nothing",
                ),
            ));
        }
        let mut answers =
            greedy_answers(&deciding, rows, picks).map_err(PrefillRowsFailure::Refused)?;
        self.prefill_answers(executable, seat, chunks, &mut answers, (None, false))
    }

    /// **The chunks of a batched prefill run on the engine**, their answers delivered in call order. `cut` is a lone
    /// prompt chunk's ABI 80 budget; `joined` marks a lone prompt's joined chunk run ([`Self::prefill_chunk_run`]),
    /// which the Stream program runs in its wide passes where it runs them (`step_wide`).
    ///
    /// **Several seats' prompt chunks are packed into one pass** where the engine packs them (the Stream program's
    /// `prompt_packing`): every chunk not a decode row, of the packing's lengths, and of a seat that has taken no image row
    /// where the engine's packed pass takes none ([`alone_for_images`]), grouped in call order into passes of at most its
    /// rows and runs (a group of one runs alone); each row is the bits of its chunk's own pass. Every other chunk runs
    /// alone, as before.
    fn prefill_answers(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[PlannedChunk],
        rows: &mut [SeatAnswer<'_>],
        (cut, joined): (Option<std::time::Duration>, bool),
    ) -> Result<u64, PrefillRowsFailure> {
        let refused = PrefillRowsFailure::Refused;
        let model = self
            .admit_seat(seat, GroupFunction::PrefillRows)
            .map_err(refused)?;
        let raw = self.executable_raw(executable).map_err(refused)?;
        let device = {
            let record = self
                .executables
                .get(&raw)
                .filter(|record| !record.invalidated)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))
                .map_err(refused)?;
            if self.model_bindings.get(&raw) != Some(&(model, seat.workspace.0.raw)) {
                return Err(refused(AppleRefusal::NoEngine(
                    "this executable is not bound to the model the seat names",
                )));
            }
            record.device
        };
        self.admit_binding(model, seat.workspace.0.raw, device)
            .map_err(refused)?;
        self.engine_of(model)
            .and_then(|engine| engine.admit_generation())
            .map_err(refused)?;
        let (window, vocabulary, pass) = self
            .engines
            .get(&model)
            .map(|record| (record.window, record.engine.vocabulary(), record.chunk))
            .ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))
            .map_err(refused)?;
        let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
        if chunks.is_empty()
            || rows.len() != deciding
            || rows.iter().any(|row| !row.fits(vocabulary))
        {
            return Err(refused(AppleRefusal::MalformedStepPayload(
                "a batched prefill with another number or width of destinations than deciding chunks",
            )));
        }
        // the batch's round boundary: the landed spill jobs committed before its seats are read
        self.settle_spill_jobs(model).map_err(refused)?;
        let engine = self.engine_of(model).map_err(refused)?;
        let mut named: Vec<usize> = Vec::with_capacity(chunks.len());
        for PlannedChunk {
            slot: chunk_slot,
            first,
            tokens,
            ..
        } in chunks
        {
            let index = slot(*chunk_slot).map_err(refused)?;
            if named.contains(&index) {
                return Err(refused(AppleRefusal::MalformedStepPayload(
                    "a batched prefill that names one seat twice",
                )));
            }
            named.push(index);
            let figures = engine.seat_figures(index).map_err(refused)?;
            if engine.verify_pending(index) {
                return Err(refused(AppleRefusal::StillHeld(AppleHandleKind::Model)));
            }
            self.admit_unmoved_settled(model, index).map_err(refused)?;
            // a step at or before the positions the seat holds is a rewind; past them it would
            // attend over positions nothing wrote (the engine's own rule, decided here first)
            if *first > figures.held_positions {
                return Err(refused(AppleRefusal::MalformedStepPayload(
                    "a prefill from a position past what its seat holds",
                )));
            }
            if tokens.is_empty()
                || first
                    .checked_add(tokens.len() as u64)
                    .is_none_or(|end| end > window)
            {
                return Err(refused(AppleRefusal::MalformedStepPayload(
                    "positions past the workspace's selected context",
                )));
            }
            if tokens
                .iter()
                .any(|token| u64::from(*token) >= vocabulary as u64)
            {
                return Err(refused(AppleRefusal::MalformedStepPayload(
                    "a token outside the vocabulary",
                )));
            }
        }
        // The image plan of every chunk, decided before the first seat moves.
        let mut images = Vec::with_capacity(chunks.len());
        for PlannedChunk {
            slot: chunk_slot,
            first,
            tokens,
            ..
        } in chunks
        {
            let index = slot(*chunk_slot).map_err(refused)?;
            let first = usize::try_from(*first).map_err(|_| refused(AppleRefusal::OutOfRange))?;
            images.push(
                self.image_call(model, index, tokens, first)
                    .map_err(refused)?,
            );
        }
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))
            .map_err(refused)?;
        let arena = &self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
            .map_err(refused)?
            .arena;
        let engine = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine(
                "the engine was released inside this call",
            ))
            .map_err(refused)?;
        // each chunk's destination, in call order (a chunk that decides nothing has none)
        let mut given = rows.iter_mut();
        let mut destinations: Vec<Option<&mut SeatAnswer<'_>>> = chunks
            .iter()
            .map(|chunk| if chunk.decides { given.next() } else { None })
            .collect();
        // **the packed groups**, decided before any seat moves: a lone call (one chunk, a joined run) packs nothing
        let packing = engine
            .engine
            .prompt_packing()
            .filter(|_| !joined && chunks.len() > 1);
        let groups = packing.map_or_else(Vec::new, |packing| {
            let any_pass = engine.engine.images_ride_any_pass();
            let plans = images
                .iter()
                .map(|image| image.as_ref().map(|(plan, _)| plan));
            // (a decode row takes no image row, whatever its seat's prompt took)
            let imaged: Vec<bool> = plans
                .zip(chunks)
                .map(|(plan, chunk)| !chunk.decode_row && alone_for_images(plan, any_pass))
                .collect();
            packed_groups(chunks, &imaged, packing, engine.engine.decode_rows_ride())
        });
        // **the cut budget** (ABI 80, ABI 82): a lone chunk's, or a packed call's whose chunks are all one packed pass;
        // any other call of several chunks runs every pass whole
        let cut = cut.filter(|_| {
            chunks.len() == 1 || matches!(groups.as_slice(), [group] if group.len() == chunks.len())
        });
        let mut group_of: Vec<Option<usize>> = vec![None; chunks.len()];
        for (at, group) in groups.iter().enumerate() {
            for index in group {
                group_of[*index] = Some(at);
            }
        }
        // **a first chunk refused for room moved nothing** (an engine's ordinary `BUSY`: a claim the block table could
        // not give, a budget short): the word is that `BUSY`, the host's pool wait, not a partial batch
        let mut moved = false;
        let failed = |moved: bool, refusal: AppleRefusal| {
            if !moved
                && refusal.refusal_class() == tenta_device::plugin::refusal::RefusalClass::Busy
            {
                PrefillRowsFailure::Refused(refusal)
            } else {
                PrefillRowsFailure::Partial(refusal)
            }
        };
        for (
            at,
            (
                PlannedChunk {
                    slot: chunk_slot,
                    decides,
                    decode_row,
                    first,
                    tokens,
                    prompt_end,
                },
                image,
            ),
        ) in chunks.iter().zip(&images).enumerate()
        {
            // **a packed group runs at its first chunk**, one pass of its chunks marked a prompt's where one is (the decode
            // rows riding it are the same bits either way), its deciding chunks answered in call order
            if let Some(group) = group_of[at] {
                let members = &groups[group];
                if members.first() != Some(&at) {
                    continue;
                }
                let pictures: Vec<Option<crate::platform::ImageCall<'_>>> = members
                    .iter()
                    .map(|member| images[*member].as_ref())
                    .map(|image| {
                        image.map(|(plan, rows)| crate::platform::ImageCall { plan, rows })
                    })
                    .collect();
                let mut runs: Vec<crate::platform::PackedPrompt<'_>> =
                    Vec::with_capacity(members.len());
                let mut noted: Vec<usize> = Vec::with_capacity(members.len());
                for (member, picture) in members.iter().zip(&pictures) {
                    let chunk = &chunks[*member];
                    let pick = match destinations[*member].as_deref() {
                        Some(SeatAnswer::Pick(_)) => crate::platform::Pick::Greedy,
                        Some(_) => crate::platform::Pick::Logits,
                        None => crate::platform::Pick::Nothing,
                    };
                    // ABI 48: each run's prompt end, so the drafter's follows skip the rows its window will not hold
                    // (cleared once the call answers)
                    let member_slot = match slot(chunk.slot) {
                        Ok(member_slot) => member_slot,
                        Err(refusal) => {
                            for seat in noted {
                                engine.engine.note_prompt_end(seat, None);
                            }
                            return Err(PrefillRowsFailure::Partial(refusal));
                        }
                    };
                    engine
                        .engine
                        .note_prompt_end(member_slot, usize::try_from(chunk.prompt_end).ok());
                    noted.push(member_slot);
                    runs.push(crate::platform::PackedPrompt {
                        seat: member_slot,
                        first: usize::try_from(chunk.first)
                            .map_err(|_| PrefillRowsFailure::Partial(AppleRefusal::OutOfRange))?,
                        tokens: &chunk.tokens,
                        images: picture.as_ref(),
                        pick,
                        kind: if chunk.decode_row {
                            tenta_pool_runtime::RunKind::Decode
                        } else {
                            tenta_pool_runtime::RunKind::Prompt
                        },
                    });
                }
                engine
                    .engine
                    .set_prompt_rows(members.iter().any(|member| !chunks[*member].decode_row));
                // (ABI 82) a packed call's cut budget, for its one pass alone
                engine.engine.set_prompt_cut(cut);
                let answers = engine
                    .engine
                    .step_prompts(&device_record.device, arena, &runs);
                engine.engine.set_prompt_rows(false);
                engine.engine.set_prompt_cut(None);
                for seat in noted {
                    engine.engine.note_prompt_end(seat, None);
                }
                let answers = answers.map_err(|refusal| failed(moved, refusal))?;
                moved = true;
                let mut targets: Vec<&mut SeatAnswer<'_>> = members
                    .iter()
                    .filter_map(|member| destinations[*member].take())
                    .collect();
                deliver_to(&mut targets, answers, vocabulary)
                    .map_err(PrefillRowsFailure::Partial)?;
                continue;
            }
            let first = usize::try_from(*first)
                .map_err(|_| PrefillRowsFailure::Refused(AppleRefusal::OutOfRange))?;
            let index = slot(*chunk_slot).map_err(PrefillRowsFailure::Partial)?;
            let destination = if *decides {
                Some(
                    destinations[at]
                        .take()
                        .ok_or(PrefillRowsFailure::Partial(AppleRefusal::OutOfRange))?,
                )
            } else {
                None
            };
            // A deciding chunk whose entry is a pick answers its row's device pick; a chunk that decides nothing answers
            // nothing, so its passes run no head (ABI 65)
            let pick = match destination.as_ref() {
                Some(SeatAnswer::Pick(_)) => crate::platform::Pick::Greedy,
                Some(_) => crate::platform::Pick::Logits,
                None => crate::platform::Pick::Nothing,
            };
            // ABI 48: where the prompt ends, so a drafter may pass over the passes its window will
            // not hold by then.
            engine
                .engine
                .note_prompt_end(index, usize::try_from(*prompt_end).ok());
            // **a chunk not marked a decode row is a prompt chunk** (the coordinator's decision of 2026-12-03): its passes
            // take the prompt product at any row count where a plan makes the two differ (W8A8); the mark is set for this
            // chunk's passes alone and cleared whatever they answer
            engine.engine.set_prompt_rows(!*decode_row);
            // (ABI 80, ABI 93) a lone prompt chunk's cut budget or its run's, for its passes alone
            engine.engine.set_prompt_cut(cut);
            engine.engine.set_prompt_run(joined);
            let answers = match image {
                Some((plan, image_rows)) => engine.engine.step_from_images(
                    &device_record.device,
                    arena,
                    index,
                    first,
                    tokens,
                    pass,
                    &crate::platform::ImageCall {
                        plan,
                        rows: image_rows,
                    },
                    pick,
                ),
                // **a lone prompt's joined chunk run in the Stream program's wide passes**, where it runs them
                None if joined
                    && !*decode_row
                    && engine
                        .engine
                        .wide_pass_rows()
                        .is_some_and(|wide| wide > pass) =>
                {
                    engine.engine.step_wide(
                        &device_record.device,
                        arena,
                        index,
                        first,
                        tokens,
                        pass,
                        pick,
                    )
                }
                None => engine.engine.step_from(
                    &device_record.device,
                    arena,
                    index,
                    first,
                    tokens,
                    pass,
                    pick,
                ),
            };
            engine.engine.set_prompt_rows(false);
            engine.engine.set_prompt_cut(None);
            engine.engine.set_prompt_run(false);
            // the note of where the prompt ends is this call's alone, whatever it answered
            engine.engine.note_prompt_end(index, None);
            let answers = answers.map_err(|refusal| failed(moved, refusal))?;
            moved = true;
            if let Some(destination) = destination {
                deliver(std::slice::from_mut(destination), answers, vocabulary)
                    .map_err(PrefillRowsFailure::Partial)?;
            }
        }
        Ok(deciding as u64)
    }

    /// **Admits the drafter context of `attach_drafter`**: its generations, its workspace unreleased
    /// and holding the drafter model it names, under the target's envelope. Answers the drafter's
    /// raw model handle.
    fn admit_drafter_context(
        &self,
        drafter: &SeatContextRepr,
        target: &SeatContextRepr,
    ) -> AppleResult<u64> {
        drafter
            .admit(GroupFunction::AttachDrafter)
            .map_err(|_| AppleRefusal::MalformedStruct("SeatContextRepr"))?;
        self.fence(drafter.device_incarnation)?;
        self.fence(drafter.workspace.generation())?;
        self.fence(drafter.model.generation())?;
        let record = self
            .workspaces
            .get(&drafter.workspace.0.raw)
            .filter(|record| !record.released && record.model == Some(drafter.model.0.raw))
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        if record.security.security_context != drafter.security.security_context
            || drafter.security.security_context != target.security.security_context
        {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        if record.security.tenant != drafter.security.tenant
            || drafter.security.tenant != target.security.tenant
        {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::Tenant));
        }
        if !self.drafters.contains_key(&drafter.model.0.raw) {
            return Err(AppleRefusal::NoEngine(
                "the drafter context names no drafter",
            ));
        }
        Ok(drafter.model.0.raw)
    }

    /// **Lends a drafter model to a target** (ABI 20 group 22): the target the first context names
    /// drafts with the head the second's model carries; a second context whose model is null
    /// detaches. Everything is checked before anything moves: the target's seats all hold nothing,
    /// and the image was cut for this target's shape.
    pub fn attach_drafter(
        &mut self,
        target: &SeatContextRepr,
        drafter: &SeatContextRepr,
    ) -> AppleResult<()> {
        if target.slot != 0 || drafter.slot != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "attach_drafter names slot zero of both workspaces",
            ));
        }
        let model = self.admit_seat(target, GroupFunction::AttachDrafter)?;
        let device = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        if drafter.model.0.raw == 0 {
            let device_record = self
                .devices
                .get(&device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
            if let Some(record) = self.engines.get_mut(&model) {
                record.engine.detach_drafter(&device_record.device)?;
            }
            if let Some(lent) = self.drafter_links.remove(&model) {
                self.finish_model_release(lent);
            }
            return Ok(());
        }
        let drafter_model = self.admit_drafter_context(drafter, target)?;
        if self.drafter_links.get(&model) == Some(&drafter_model) {
            return Ok(());
        }
        if self
            .drafter_links
            .values()
            .any(|lent| *lent == drafter_model)
        {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        {
            let engine = self.engine_of(model)?;
            for index in 0..engine.seat_count() {
                if engine.seat_figures(index)?.held_positions != 0 {
                    return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
                }
            }
        }
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let sealed = self
            .drafters
            .get(&drafter_model)
            .ok_or(AppleRefusal::NoEngine(
                "the drafter context names no drafter",
            ))?;
        // The host opens a device handle per model row, so the drafter's handle is not the
        // target's though both name this one GPU; its image is copied onto the target's device.
        if sealed.security.security_context != target.security.security_context
            || sealed.security.tenant != target.security.tenant
        {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        let declared = sealed.shape.clone();
        let (offset, length) = sealed.image;
        let arena = std::sync::Arc::clone(&sealed.arena);
        let image = (
            usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?,
            usize::try_from(length).map_err(|_| AppleRefusal::OutOfRange)?,
        );
        let resident = self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        if let crate::model_load::DrafterShape::NanoMixer(shape) = &declared {
            let metadata = resident
                .metadata
                .nemochonk
                .as_ref()
                .ok_or(AppleRefusal::NoEngine(
                    "the Nano mixer draft needs the admitted Nano target",
                ))?;
            shape
                .check_target(metadata)
                .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
            let required = match metadata {
                tenta_execution_artifact::NemoChonkMetadata::Release(_) => {
                    crate::nano_price::UnitRows::Half
                }
                tenta_execution_artifact::NemoChonkMetadata::Gguf(_) => {
                    crate::nano_price::UnitRows::Q8
                }
            };
            if resident.precision.prompt_units != Some(required) {
                return Err(AppleRefusal::NoEngine(
                    "the Nano mixer needs the default prompt products for its target",
                ));
            }
        }
        if let crate::model_load::DrafterShape::NanoMtp(head) = &declared {
            let metadata = resident
                .metadata
                .nemochonk
                .as_ref()
                .ok_or(AppleRefusal::NoEngine(
                    "a Nano prediction head requires its Nano target",
                ))?;
            head.check_target(metadata)
                .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
            if head.release_source().is_some()
                && resident.precision.prompt_units != Some(crate::nano_price::UnitRows::Half)
            {
                return Err(AppleRefusal::NoEngine(
                    "the embedded Nano prediction head requires FP16 prompt products",
                ));
            }
        }
        let target_arena = &resident.arena;
        let record = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        record.engine.detach_drafter(&device_record.device)?;
        record.engine.attach_drafter_shared(
            &device_record.device,
            target_arena,
            &arena,
            image,
            &declared,
        )?;
        self.drafter_links.insert(model, drafter_model);
        Ok(())
    }

    /// **Proposes tokens after `last_token`** (ABI 20 group 22): up to `out.len()` of them, the
    /// head's own depth permitting, on a seat that holds `p` positions with `last_token` the
    /// committed token at position `p`. The seat does not change.
    pub fn draft(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        out: &mut [u32],
    ) -> AppleResult<u64> {
        let most = out.len();
        let word = GroupFunction::Draft;
        let (_, drafted) = self.drafted(executable, seat, last_token, (word, most, None))?;
        for (destination, token) in out.iter_mut().zip(&drafted) {
            *destination = *token;
        }
        Ok(drafted.len().min(most) as u64)
    }

    /// **`draft_sampled`** (ABI 46, group 42): [`Self::draft`] under a draw, `params` its first proposal's; each proposal
    /// answered with what it was drawn from, one of a drafter that draws none as the point mass on its token.
    pub fn draft_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        params: &tenta_device::plugin::repr::SamplingParamsRepr,
        out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
    ) -> AppleResult<u64> {
        let asked = (GroupFunction::DraftSampled, out.len(), Some(*params));
        let (model, drafted) = self.drafted(executable, seat, last_token, asked)?;
        let written =
            self.engine_of(model)?
                .drawn_drafts(slot(seat.slot)?, last_token, &drafted, out);
        Ok(written as u64)
    }

    /// Up to `most` proposals for a seat after its last token, under the draw of the first, and the model that made them.
    fn drafted(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        (word, most, draw): (
            GroupFunction,
            usize,
            Option<tenta_device::plugin::repr::SamplingParamsRepr>,
        ),
    ) -> AppleResult<(u64, Vec<u32>)> {
        let model = self.admit_seat(seat, word)?;
        let raw = self.executable_raw(executable)?;
        let device = {
            let record = self
                .executables
                .get(&raw)
                .filter(|record| !record.invalidated)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
            if self.model_bindings.get(&raw) != Some(&(model, seat.workspace.0.raw)) {
                return Err(AppleRefusal::NoEngine(
                    "this executable is not bound to the model the seat names",
                ));
            }
            record.device
        };
        self.admit_binding(model, seat.workspace.0.raw, device)?;
        if !self.drafter_links.contains_key(&model) {
            return Err(AppleRefusal::NoEngine("no drafter is attached"));
        }
        let index = slot(seat.slot)?;
        self.admit_unmoved(model, index)?;
        {
            let engine = self.engine_of(model)?;
            if engine.verify_pending(index) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            // a seat the gate let go answers no proposal, its context gone or not (ABI 86, the review of `8bdb5ba7b`):
            // never a refusal, which reads as a drafter that lost the seat
            if engine.drafting_let_go(index) {
                return Ok((model, Vec::new()));
            }
            if !engine.can_draft(index) {
                // by design, and said so: the other sentence is a drafter that lost a seat it should have kept
                if engine.drafter_went_idle(index) {
                    return Err(AppleRefusal::NoEngine(
                        "the drafter let this seat go by its idle rule, after the passes it waits without a draft",
                    ));
                }
                return Err(AppleRefusal::NoEngine(
                    "the drafter does not know this seat's history",
                ));
            }
        }
        if u64::from(last_token)
            >= self
                .engines
                .get(&model)
                .map_or(0, |record| record.engine.vocabulary() as u64)
        {
            return Err(AppleRefusal::MalformedStepPayload(
                "a token outside the vocabulary",
            ));
        }
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let arena = &self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .arena;
        let record = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        record.engine.draft_under(index, draw);
        let drafted = record.engine.draft_tokens(
            &device_record.device,
            arena,
            index,
            last_token,
            most.min(record.engine.draft_limit()),
        )?;
        Ok((model, drafted))
    }

    /// **ABI 84's `verify_call_rows`**: the workspace and its model admitted as every group 22 word's (the context's
    /// structure, its security and its workspace's ownership), then zero, the default rows one verify call takes.
    pub fn verify_call_rows(&mut self, seat: &SeatContextRepr) -> AppleResult<u64> {
        self.admit_seat(seat, GroupFunction::VerifyCallRows)?;
        Ok(0)
    }

    /// **ABI 86's `let_go_drafting`**: the seat admitted as every group 22 word's, then its model's drafter lets it go
    /// (`PlatformEngine::let_go_drafting`: a DFlash drafter, or the hybrid's DSpine or MTP head, feeds and drafts it
    /// nothing from this call on, its context gone at the next pass that carries it, and a draft asked of it answers
    /// no proposal); `OK` with no effect where no drafter is attached.
    pub fn let_go_drafting(&mut self, seat: &SeatContextRepr) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::LetGoDrafting)?;
        let index = slot(seat.slot)?;
        self.engine_of_mut(model)?.let_go_drafting(index)
    }

    /// **ABI 92's `hold_drafting`**: zero, no record moves. This backend does not give a live seat's verify records back yet, so
    /// the host reads that holding the seat makes no room and leaves it drafting.
    pub fn hold_drafting(&mut self, seat: &SeatContextRepr) -> AppleResult<u64> {
        self.admit_seat(seat, GroupFunction::HoldDrafting)?;
        Ok(0)
    }

    /// **Ends each named seat's verify keeping a prefix of its rows** (ABI 20 group 22).
    pub fn commit_verified(
        &mut self,
        seat: &SeatContextRepr,
        commits: &[(u32, u64)],
    ) -> AppleResult<u64> {
        let model = self.admit_seat(seat, GroupFunction::CommitVerified)?;
        // the runs one commit names are the model's verify-call rows (ABI 84): the default, which this backend answers
        if commits.len() as u64 > tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
            return Err(AppleRefusal::MalformedStepPayload(
                "a commit of more runs than the model's verify_call_rows",
            ));
        }
        let device = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let mut named: Vec<usize> = Vec::with_capacity(commits.len());
        {
            let engine = self.engine_of(model)?;
            for (commit_slot, kept) in commits {
                let index = slot(*commit_slot)?;
                if named.contains(&index) {
                    return Err(AppleRefusal::MalformedStepPayload(
                        "a commit that names one seat twice",
                    ));
                }
                named.push(index);
                let rows = engine
                    .pending_rows(index)
                    .ok_or(AppleRefusal::MalformedStepPayload(
                        "a commit of a seat with no verify pending",
                    ))?;
                if *kept > rows as u64 || (rows == 1 && *kept != 1) {
                    return Err(AppleRefusal::MalformedStepPayload(
                        "a commit of more rows than the verify ran",
                    ));
                }
            }
        }
        for (commit_slot, kept) in commits {
            let device_record = self
                .devices
                .get(&device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
            let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
                "the engine was released inside this call",
            ))?;
            engine.engine.commit_verified(
                &device_record.device,
                slot(*commit_slot)?,
                usize::try_from(*kept).map_err(|_| AppleRefusal::OutOfRange)?,
            )?;
        }
        Ok(commits.len() as u64)
    }

    // ---- serving support (group 16) ------------------------------------------------------------

    /// **The host bytes this model's prefix store may hold** (group 16, ADR-0055): what a swap-out
    /// and a warm seat's park are copied into. Zero, the state before the host sets one, makes every
    /// park a miss. A smaller budget than the store holds keeps what is held and takes nothing new.
    pub fn set_prefix_store_budget(
        &mut self,
        seat: &SeatContextRepr,
        bytes: u64,
    ) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::SetPrefixStoreBudget)?;
        // A workspace word: which of its seats is named is not read (the ABI's rule).
        self.engine_of(model)?.seat_figures(0)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        // The ABI's rule (group 16): `BUSY` while any prefix is parked. The serving core owns the
        // records of those handles, and a store that dropped their bytes under it would answer a
        // record with nothing.
        if record.parked.holds_any() {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        record.parked.set_budget(bytes);
        Ok(())
    }

    /// **The device time of the seat's last step**, in nanoseconds, or `u64::MAX` before its first
    /// and after a release.
    pub fn last_step_occupancy(&mut self, seat: &SeatContextRepr) -> AppleResult<u64> {
        let model = self.admit_seat(seat, GroupFunction::LastStepOccupancy)?;
        Ok(self
            .engine_of(model)?
            .seat_figures(slot(seat.slot)?)?
            .occupancy)
    }

    /// **The figures of the operator's placement line**, from this backend's one memory: the arena,
    /// the pool's caches, everything this backend holds on the device, and the device's free figure
    /// when it was opened and now.
    pub fn get_placement_ledger(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AppleResult<PlacementLedgerRepr> {
        let model = self.admit_seat(seat, GroupFunction::GetPlacementLedger)?;
        // A workspace word: which of its seats is named is not read (the ABI's rule).
        let figures = self.engine_of(model)?.seat_figures(0)?;
        // **Under one budget the cache is the pool's mapped bytes**, as the placement report's
        // `cache_bytes` (the host holds the two equal at start)
        let one_budget = self
            .workspaces
            .get(&seat.workspace.0.raw)
            .is_some_and(|record| {
                placement::pool_mode(&record.policy) == placement::PoolMode::OneBudget
            });
        let cache = match self.engine_of(model)?.budget_mapped() {
            Some(mapped) if one_budget => mapped,
            _ => figures.cache_bytes,
        };
        let sealed = self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let weights_on_disk = sealed.arena.weights_on_disk();
        let resident_parameters = sealed
            .arena
            .resident()
            .allocated_bytes()
            .checked_add(
                sealed
                    .arena
                    .stream()
                    .map_or(0, |stream| stream.tail.allocated_bytes()),
            )
            .ok_or(AppleRefusal::OutOfRange)?;
        let weights = resident_parameters
            .checked_add(weights_on_disk)
            .ok_or(AppleRefusal::OutOfRange)?;
        if weights < sealed.arena.arena_bytes() {
            return Err(AppleRefusal::ModelManifest(
                "the actual arena backing omits declared arena bytes".to_owned(),
            ));
        }
        let record = self
            .devices
            .get(&sealed.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let card_before = record.opened_with;
        let device_figures = self.figures(record);
        let card_now = placement::report(&device_figures)
            .map(|report| report.device_free)
            .unwrap_or(0);
        let on_card_total = record
            .device
            .owned_allocated_bytes()
            .saturating_add(self.control_charge(device_figures.page.unwrap_or(1)));
        Ok(placement::ledger(
            card_before,
            card_now,
            (weights, weights_on_disk),
            cache,
            on_card_total,
        ))
    }
}

/// A slot as a seat index.
/// **A seat a verify or an enqueued step still holds is `BUSY`** (the hold a word that ends a group 44 import chain
/// answers before it gives the chain's blocks back, so a refused word changes nothing).
fn not_verifying(
    model: u64,
    engine: &crate::platform::PlatformEngine,
    seat: usize,
) -> AppleResult<()> {
    if engine.verify_pending(seat) || super::async_words::seat_in_flight(model, seat) {
        return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
    }
    Ok(())
}

pub(super) fn slot(slot: u32) -> AppleResult<usize> {
    usize::try_from(slot).map_err(|_| AppleRefusal::OutOfRange)
}

/// **The workspace's placement report**: the pool's blocks and its caches, and what the policy
/// asked for. A fitted pool's device figure is not carried: this backend reads one memory and its
/// report says so through group 18.
///
/// `card_free` is what the device can still give, read at this call (`card_free_present`; the
/// caller reads it for a one-budget workspace); under `POOL_ONE_BUDGET` `cache_bytes` is the bytes the pool has
/// mapped now (`mapped`: the caches as cut and every record, spares included), every other kind
/// keeping its meaning. S3's warm-up reads both before and after its widest passes
/// (`evidence/TF-P02-104/measured-pool-warmup-design-20261114.md`).
fn placement_report(
    policy: &WorkspacePolicyRepr,
    figures: &placement::SeatFigures,
    card_free: Option<u64>,
    mapped: Option<u64>,
) -> PlacementReportRepr {
    let asked_value = match policy.pool_kind {
        WorkspacePolicyRepr::POOL_POSITIONS
        | WorkspacePolicyRepr::POOL_FIT_BUDGET
        | WorkspacePolicyRepr::POOL_ONE_BUDGET => policy.pool_value,
        _ => 0,
    };
    PlacementReportRepr {
        struct_size: std::mem::size_of::<PlacementReportRepr>(),
        blocks: figures.pool_blocks,
        free: figures.free_blocks,
        cache_bytes: match mapped {
            Some(mapped) if policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET => mapped,
            _ => figures.cache_bytes,
        },
        asked_kind: policy.pool_kind,
        asked_reserved: 0,
        asked_value,
        fitted_present: 0,
        card_free_present: u32::from(card_free.is_some()),
        kfd_available: 0,
        card_free: card_free.unwrap_or(0),
        fitted_to_present: 0,
        reserved: 0,
        fitted_to: 0,
        store_blocks: 0,
        store_free: 0,
        leaving: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::repr::{ModelHandle, SecurityEnvelope, WorkspaceHandle};

    /// **A one-budget workspace's report names what it asked** (ABI 50): `POOL_ONE_BUDGET` and its
    /// `P`, as a positions or budget pool's report names its value; a whole pool's names none. S3's
    /// readings: the device's free memory is present when read, and under one budget `cache_bytes` is
    /// the pool's mapped bytes, every other kind keeping the caches' figure.
    ///
    /// **Mutation.** Leave the new kind's value out of the report, drop `card_free`, or answer the
    /// mapped bytes under another kind: this fails.
    #[test]
    fn a_one_budget_workspaces_report_names_its_budget() {
        let figures = placement::SeatFigures {
            held_positions: 0,
            held_blocks: 0,
            pool_blocks: 65_536,
            free_blocks: 65_536,
            cache_bytes: 0,
            occupancy: u64::MAX,
            rewinds: true,
        };
        let asked = |kind: u32| {
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind: kind,
                pool_reserved: 0,
                pool_value: 3 << 30,
                weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats: 1024,
                seats_reserved: 0,
                selected_context: 1024,
                prefill_chunk_tokens: 512,
            };
            let report = placement_report(&policy, &figures, None, None);
            report.admit().expect("a report the host admits");
            (report.asked_kind, report.asked_value)
        };
        // **S3's readings**: the device's free memory present when read, and under one budget the
        // pool's mapped bytes as its cache bytes; every other kind keeps the caches' figure
        let read = |kind: u32| {
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind: kind,
                pool_reserved: 0,
                pool_value: 3 << 30,
                weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats: 1024,
                seats_reserved: 0,
                selected_context: 1024,
                prefill_chunk_tokens: 512,
            };
            let report = placement_report(
                &policy,
                &placement::SeatFigures {
                    cache_bytes: 7_000,
                    ..figures
                },
                Some(5 << 30),
                Some(11_000),
            );
            report.admit().expect("a report the host admits");
            (
                report.card_free_present,
                report.card_free,
                report.cache_bytes,
            )
        };
        assert_eq!(
            read(WorkspacePolicyRepr::POOL_ONE_BUDGET),
            (1, 5 << 30, 11_000)
        );
        assert_eq!(
            read(WorkspacePolicyRepr::POOL_FIT_BUDGET),
            (1, 5 << 30, 7_000)
        );
        assert_eq!(
            asked(WorkspacePolicyRepr::POOL_ONE_BUDGET),
            (WorkspacePolicyRepr::POOL_ONE_BUDGET, 3 << 30)
        );
        assert_eq!(
            asked(WorkspacePolicyRepr::POOL_FIT_BUDGET),
            (WorkspacePolicyRepr::POOL_FIT_BUDGET, 3 << 30)
        );
        assert_eq!(
            asked(WorkspacePolicyRepr::POOL_WHOLE),
            (WorkspacePolicyRepr::POOL_WHOLE, 0)
        );
    }

    #[test]
    fn stale_seat_and_prefix_incarnations_are_refused_before_handle_lookup() {
        let mut backend = AppleBackend::new();
        backend.generation = 7;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 1,
            },
            device_incarnation: 6,
            model: ModelHandle::new(10, 7),
            workspace: WorkspaceHandle::new(11, 7),
            slot: 0,
            waiting: 0,
        };
        assert!(matches!(
            backend.reserve_seat(&seat, 16),
            Err(AppleRefusal::StaleGeneration {
                expected: 7,
                observed: 6
            })
        ));
        let prefix = PrefixContextRepr {
            struct_size: std::mem::size_of::<PrefixContextRepr>(),
            security: seat.security,
            device_incarnation: seat.device_incarnation,
            model: seat.model,
            workspace: seat.workspace,
            slot: seat.slot,
            reserved: 0,
            handle: 1,
            positions: 16,
            was_at: 0,
            at: 0,
        };
        assert!(matches!(
            backend.park_prefix(&prefix),
            Err(AppleRefusal::StaleGeneration {
                expected: 7,
                observed: 6
            })
        ));
    }

    /// **A batched prefill's chunks pack in call order** (`packed_groups`): a decode row that does not ride, a chunk with
    /// image rows and a chunk outside the packing's lengths run alone; the rest fill groups of at most the packing's rows
    /// and runs, and a group of one is no group.
    ///
    /// **Mutation.** Pack a decode row where none rides, or let a group pass the packing's rows: this fails.
    #[test]
    fn a_batched_prefills_prompt_chunks_pack_in_call_order() {
        let chunk = |tokens: usize, decode_row: bool| PlannedChunk {
            slot: 0,
            decides: true,
            decode_row,
            first: 0,
            tokens: vec![1; tokens],
            prompt_end: 0,
        };
        let packing = crate::stream_program::PromptPacking {
            rows: 1_400,
            runs: 3,
            least: 32,
            most: 512,
        };
        let chunks = [
            chunk(512, false), // 0
            chunk(1, true),    // 1: a decode row
            chunk(300, false), // 2
            chunk(20, false),  // 3: under the floor
            chunk(512, false), // 4
            chunk(512, false), // 5: past 1,400 rows beside 0, 2 and 4: a new group
            chunk(600, false), // 6: past the pass
            chunk(512, false), // 7
            chunk(512, false), // 8: past 1,400 rows beside 5 and 7: a new group
            chunk(64, false),  // 9: image rows
            chunk(512, false), // 10
            chunk(64, false),  // 11
            chunk(64, false),  // 12: a fourth run beside 8, 10 and 11: a group of one
        ];
        let mut imaged = vec![false; chunks.len()];
        imaged[9] = true;
        assert_eq!(
            packed_groups(&chunks, &imaged, packing, false),
            [vec![0, 2, 4], vec![5, 7], vec![8, 10, 11]]
        );
        // a lone prompt chunk packs nothing
        assert!(packed_groups(&chunks[..1], &imaged[..1], packing, true).is_empty());
        // decode rows that ride join the chunks before them, and make passes of their own where no chunk has room
        let mixed = crate::stream_program::PromptPacking {
            rows: 64,
            runs: 128,
            least: 1,
            most: 512,
        };
        let riders = |count: usize| std::iter::repeat_with(|| chunk(1, true)).take(count);
        let beside: Vec<PlannedChunk> = std::iter::once(chunk(32, false))
            .chain(riders(31))
            .collect();
        assert_eq!(
            packed_groups(&beside, &[false; 32], mixed, true),
            [(0..32).collect::<Vec<_>>()]
        );
        let full: Vec<PlannedChunk> = std::iter::once(chunk(64, false)).chain(riders(3)).collect();
        assert_eq!(
            packed_groups(&full, &[false; 4], mixed, true),
            [vec![1, 2, 3]]
        );
    }

    /// **A tower attached to a model keeps no prompt of text out of a packed pass**: every chunk has an image plan then, and
    /// only one that takes image rows, or of a seat that took some before, runs alone, and that only where the engine's
    /// packed pass takes no image row.
    ///
    /// **Mutation.** Keep every chunk with a plan out: a prompt of text beside a projector packs nothing. Look at the chunk's
    /// own rows alone: the text behind a picture packs on an engine that would lose the seat's image cursor.
    #[test]
    fn a_tower_keeps_only_pictured_seats_out_of_a_packed_pass() {
        use tenta_schedule::image_rows::{WindowGrid, plan_call};
        const PAD: u32 = 10;
        let nothing = ImageCursor::default();
        let taken = ImageCursor {
            consumed: 2,
            after_pad: false,
        };
        let windows = [WindowGrid { nx: 2, ny: 1 }];
        let plan = |tokens: &[u32], first, held, windows: &[WindowGrid]| {
            plan_call(tokens, PAD, first, held, windows).expect("a plan")
        };
        let text = plan(&[1, 2, 3], 0, nothing, &[]);
        let ahead = plan(&[1, 2, 3], 0, nothing, &windows);
        let picture = plan(&[1, PAD, PAD, 3], 3, nothing, &windows);
        let behind = plan(&[1, 2, 3], 7, taken, &windows);
        let alone = |any_pass| {
            [
                None,
                Some(&text),
                Some(&ahead),
                Some(&picture),
                Some(&behind),
            ]
            .map(|plan| alone_for_images(plan, any_pass))
        };
        assert_eq!(alone(false), [false, false, false, true, true]);
        assert_eq!(alone(true), [false; 5]);
    }
}
