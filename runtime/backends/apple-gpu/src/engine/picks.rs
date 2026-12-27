// =============================================================================
// File: engine/picks.rs
// Description: The device greedy pick of a pass's flagged rows (ABI group 33) for the dense and
//              the hybrid engine: the persistent pick buffers, the encode of `pick_rows_f32` after
//              the head product, and what a pass answers (unflagged rows' logits, flagged rows'
//              16-byte records).
// Example: let answers = read_answers(&set[logits], &set[records], vocabulary, rows, &picked)?;
// =============================================================================

//! **A flagged row's logits never reach the host.** The head writes every answered row into the
//! pass's logits buffer; when the caller flagged at least one row, one `pick_rows_f32` dispatch in
//! the same command buffer picks every flagged row (`GreedyPickRepr::of_row`, one threadgroup a
//! row whatever the number of rows) into the engine's persistent records buffer, and the host then
//! copies the unflagged rows' logits and the flagged rows' records only. A pass with no flagged row
//! dispatches no pick and reads back exactly what it read before.

use tenta_device::plugin::repr::{
    DraftProposalRepr, GreedyPickRepr, SPECULATIVE_DRAWN, SampledPickRepr, SamplingParamsRepr,
    SpeculativePickRepr,
};

use super::narrow;
use crate::device::{BatchSet, MetalBatch, MetalBuffer, MetalDevice, MetalDispatch};
use crate::error::MetalError;
use crate::kernels::PickKernels;
use crate::platform::{PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::{
    JUDGED_DRAFT_BYTES, PICK_RECORD_BYTES, PickRecord, PickShape, SAMPLE_PARAMS_BYTES, SampleShape,
};

/// **The rows these picks name, as one list the pass stages**: the greedy rows (answered-row
/// indices, ascending), then the sampled ones with their parameters, then the judged ones with their drafts.
pub(crate) fn stage_picks(picked: &[Pick]) -> AppleResult<StagedPicks> {
    let mut greedy = Vec::new();
    let mut sampled = Vec::new();
    let mut judged = Vec::new();
    for (row, pick) in picked.iter().enumerate() {
        match pick {
            Pick::Logits | Pick::Nothing => {}
            Pick::Greedy => greedy.push(narrow(row, "picked row")?),
            Pick::Sampled(params) => sampled.push((narrow(row, "picked row")?, *params)),
            Pick::Judged(params, draft) => match JudgedDraft::of(params, draft.as_ref()) {
                Some(draft) => judged.push((narrow(row, "picked row")?, *params, draft)),
                None => sampled.push((narrow(row, "picked row")?, *params)),
            },
        }
    }
    Ok(StagedPicks {
        greedy,
        sampled,
        judged,
    })
}

/// **A draft as `judge_rows_f32` reads it**: the candidates, their weights `V` inside the drafter's nucleus, the weights'
/// sum `M_d` and the lane of the proposed token.
pub(crate) struct JudgedDraft {
    ids: [u32; 16],
    weights: [u32; 16],
    sum: u64,
    lane: u32,
    count: u32,
}

impl JudgedDraft {
    /// The draft of `proposal` under `params`; `None` where `SpeculativePickRepr::of_row` judges it as no proposal (none
    /// given, a token that is no candidate, scores it refuses, a token of no weight), so the row answers the plain draw. A
    /// token past the row is refused where the word is admitted.
    pub(crate) fn of(
        params: &SamplingParamsRepr,
        proposal: Option<&DraftProposalRepr>,
    ) -> Option<Self> {
        let proposal = proposal?;
        let count = (proposal.count as usize).min(proposal.ids.len());
        let lane = proposal
            .ids
            .iter()
            .take(count)
            .position(|id| *id == proposal.token)?;
        let (own, sum) = proposal.weights(params)?;
        if own.get(lane).is_none_or(|weight| *weight == 0) {
            return None;
        }
        let mut weights = [0; 16];
        for (into, weight) in weights.iter_mut().zip(own) {
            *into = weight;
        }
        Some(Self {
            ids: proposal.ids,
            weights,
            sum,
            lane: lane as u32,
            count: count as u32,
        })
    }

    /// The bytes of the kernel's record.
    pub(crate) fn write(&self, record: &mut [u8; JUDGED_DRAFT_BYTES]) {
        let sum = [self.sum as u32, (self.sum >> 32) as u32];
        let words = self.ids.iter().chain(&self.weights).chain(&sum);
        let words = words.chain([&self.lane, &self.count]);
        for (into, word) in record.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *into = word.to_le_bytes();
        }
    }
}

/// The rows a pass picks: the greedy ones, then the sampled ones with their parameters, then the judged ones with theirs
/// and their drafts.
pub(crate) struct StagedPicks {
    pub(crate) greedy: Vec<u32>,
    pub(crate) sampled: Vec<(u32, SamplingParamsRepr)>,
    pub(crate) judged: Vec<(u32, SamplingParamsRepr, JudgedDraft)>,
}

impl StagedPicks {
    /// How many rows are picked.
    pub(crate) fn len(&self) -> usize {
        self.greedy.len() + self.sampled.len() + self.judged.len()
    }

    /// The parameters of the drawn rows: the sampled ones', then the judged ones'.
    fn params(&self) -> impl Iterator<Item = &SamplingParamsRepr> {
        let judged = self.judged.iter().map(|(_, params, _)| params);
        self.sampled.iter().map(|(_, params)| params).chain(judged)
    }
}

/// The byte the sampled rows' parameters start at in the list buffer of `capacity` picks.
pub(crate) const fn params_offset(capacity: usize) -> usize {
    (capacity * 4).next_multiple_of(8)
}

/// The bytes of the list buffer of `capacity` picks: their indices, then their parameters and drafts.
pub(crate) const fn list_bytes(capacity: usize) -> usize {
    params_offset(capacity) + capacity * (SAMPLE_PARAMS_BYTES + JUDGED_DRAFT_BYTES)
}

/// **The engine's persistent pick buffers**, allocated at the cut and charged by the placement
/// list (`placement::pick_buffers`): the list of the rows a pass picks and their records. A pass
/// moves them into its set and gives them back.
pub(crate) struct PickBuffers {
    /// The list: a word a picked row (the greedy rows, then the sampled ones), then, from
    /// [`params_offset`], one `SampleParams` record a sampled row.
    indices: MetalBuffer,
    records: MetalBuffer,
    capacity: usize,
}

impl PickBuffers {
    /// The buffers of an engine cut for `seats` seats.
    pub(crate) fn new(device: &MetalDevice, seats: usize) -> AppleResult<Self> {
        let capacity = usize::try_from(crate::placement::pick_rows_capacity(seats as u64))
            .map_err(|_| AppleRefusal::OutOfRange)?;
        Self::with_capacity(device, capacity)
    }

    fn with_capacity(device: &MetalDevice, capacity: usize) -> AppleResult<Self> {
        Ok(Self {
            indices: device.allocate(list_bytes(capacity))?,
            records: device.allocate(capacity * PICK_RECORD_BYTES)?,
            capacity,
        })
    }

    /// **The buffers for a pass that picks `rows`**, the list written (the greedy rows' indices,
    /// then the sampled rows' indices, then the sampled rows' parameters): these buffers, or larger
    /// ones where a pass names more rows than the cut provided for (never on a served pass:
    /// `pick_rows_capacity` covers a batch of every seat and a verify call).
    pub(crate) fn staged(
        held: Option<Self>,
        device: &MetalDevice,
        seats: usize,
        rows: &StagedPicks,
    ) -> AppleResult<Self> {
        let picks = rows.len();
        if let Some(buffers) = &held {
            debug_assert!(
                buffers.capacity >= picks,
                "a pass picks {picks} rows, past the {} the cut charged: the capacity is \
                 max(seats, 64) and a verify call holds at most 64 rows, so no served pass \
                 exceeds it",
                buffers.capacity
            );
        }
        let mut buffers = match held {
            Some(buffers) if buffers.capacity >= picks => buffers,
            Some(buffers) => {
                drop(buffers);
                Self::with_capacity(device, picks)?
            }
            None => Self::new(device, seats.max(picks))?,
        };
        let offset = params_offset(buffers.capacity);
        let bytes = buffers.indices.as_bytes_mut();
        let list = bytes.get_mut(..picks * 4).ok_or(AppleRefusal::OutOfRange)?;
        let indices = rows
            .greedy
            .iter()
            .copied()
            .chain(rows.sampled.iter().map(|(row, _)| *row))
            .chain(rows.judged.iter().map(|(row, _, _)| *row));
        for (word, row) in list.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
            *word = row.to_le_bytes();
        }
        let drafts_at = (rows.sampled.len() + rows.judged.len()) * SAMPLE_PARAMS_BYTES;
        let (params, drafts) = bytes
            .get_mut(offset..)
            .and_then(|own| own.split_at_mut_checked(drafts_at))
            .ok_or(AppleRefusal::OutOfRange)?;
        let drafts = drafts.as_chunks_mut::<JUDGED_DRAFT_BYTES>().0;
        for (record, (_, _, draft)) in drafts.iter_mut().zip(&rows.judged) {
            draft.write(record);
        }
        for (record, wanted) in params
            .as_chunks_mut::<SAMPLE_PARAMS_BYTES>()
            .0
            .iter_mut()
            .zip(rows.params())
        {
            record[0..4].copy_from_slice(&wanted.scale().to_le_bytes());
            record[4..8].copy_from_slice(&wanted.mass().to_le_bytes());
            record[8..12].copy_from_slice(&wanted.top_k.to_le_bytes());
            // the model's soft-cap (ABI 71; zero none), which `soft_cap_rows_f32` applies to the row before the draw
            record[12..16].copy_from_slice(&wanted.soft_cap.to_bits().to_le_bytes());
            record[16..24].copy_from_slice(&wanted.seed.to_le_bytes());
            record[24..32].copy_from_slice(&wanted.position.to_le_bytes());
        }
        Ok(buffers)
    }

    /// The records the pass's picks were written to (a chained round's, read by the round behind it on the device).
    pub(crate) const fn records(&self) -> &MetalBuffer {
        &self.records
    }

    /// The byte the sampled rows' parameters start at in these buffers' list.
    pub(crate) const fn params_offset(&self) -> usize {
        params_offset(self.capacity)
    }

    /// Moves the two buffers to the end of a pass's set: the list, then the records.
    pub(crate) fn lend(self, set: &mut Vec<MetalBuffer>) -> usize {
        set.push(self.indices);
        set.push(self.records);
        self.capacity
    }

    /// Takes the two buffers back from the end of `set`, where [`Self::lend`] put them.
    pub(crate) fn take_back(set: &mut Vec<MetalBuffer>, capacity: usize) -> Option<Self> {
        let records = set.pop()?;
        let indices = set.pop()?;
        Some(Self {
            indices,
            records,
            capacity,
        })
    }
}

/// **Encodes the picks of a pass's rows of `logits`** (rows `vocabulary` wide) after the head
/// product: the greedy rows' `pick_rows_f32`, the sampled rows' `sample_rows_f32` and the judged rows' `judge_rows_f32`,
/// each one dispatch ordered behind the product (their records in that order). Where a sampled
/// record carries a soft-cap (ABI 71, `sampled-soft-cap`), `soft_cap_rows_f32` caps the sampled rows
/// in place between the two: a greedy row keeps the head's values, and a sampled row's values are
/// read by its draw alone. Nothing is encoded for a pass with no picked row. `params_offset` is
/// where the list buffer's parameters start ([`PickBuffers::params_offset`]).
/// **The tokens no pick of a model's rows answers, on the device** (ABI 85): the list the never-proposed mask kernel
/// reads, made once when the engine is cut ([`SuppressedList::of`]).
pub(crate) struct SuppressedList {
    words: MetalBuffer,
    count: u32,
}

impl SuppressedList {
    /// **The list of `ids`** in a buffer of its own, `None` for a model that names none.
    pub(crate) fn of(device: &MetalDevice, ids: &[u32]) -> AppleResult<Option<Self>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let mut words = device.allocate(ids.len() * 4)?;
        for (at, id) in words
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ids)
        {
            *at = id.to_le_bytes();
        }
        Ok(Some(Self {
            words,
            count: narrow(ids.len(), "suppressed tokens")?,
        }))
    }
}

/// One dispatch of the picks, built as it is encoded.
pub(crate) type PickStep<'s> =
    Box<dyn for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's>;

/// **The steps that pick the greatest of `greedy` rows**, one behind another: the suppressed tokens leave every one of the `rows` rows the
/// head answered, and the rows the list names are picked. The first runs for sampled rows too.
pub(crate) fn greedy_steps<'s>(
    kernels: &'s PickKernels,
    greedy: usize,
    vocabulary: usize,
    (logits, indices, records): (usize, usize, usize),
    (rows, suppressed): (usize, Option<&'s SuppressedList>),
) -> AppleResult<Vec<PickStep<'s>>> {
    let mut steps = Vec::<PickStep<'s>>::new();
    // **the model's suppressed tokens leave every row the head answered first** (ABI 85, ADR-0013 amendment of
    // 2026-12-17): each listed logit becomes negative infinity (a NaN stays), so every pick below and every row the host
    // reads sees them as llama.cpp's sampler does
    if rows > 0
        && let Some(list) = suppressed
    {
        let launch = (
            narrow(rows, "masked rows")?,
            narrow(vocabulary, "vocabulary")?,
            list.count,
        );
        steps.push(Box::new(move |set| {
            let ([], [logits]) = set.slots([], [logits])?;
            kernels.dflash_mask_words_f32(launch, &list.words, logits)
        }));
    }
    if greedy > 0 {
        let shape = PickShape::new(
            narrow(greedy, "picks")?,
            narrow(vocabulary, "vocabulary")?,
            PickRecord::Whole,
        )?;
        steps.push(Box::new(move |set| {
            let ([logits, indices], [records]) = set.slots([logits, indices], [records])?;
            kernels.pick_rows_f32(shape, logits, indices, records)
        }));
    }
    Ok(steps)
}

pub(crate) fn encode_picks<'s>(
    batch: &mut MetalBatch<'s>,
    kernels: &'s PickKernels,
    picks: &StagedPicks,
    vocabulary: usize,
    params_offset: usize,
    (logits, indices, records): (usize, usize, usize),
    (rows, suppressed): (usize, Option<&'s SuppressedList>),
) -> AppleResult<()> {
    let (greedy, sampled, judged) = (picks.greedy.len(), picks.sampled.len(), picks.judged.len());
    let capped = picks.params().any(|params| params.soft_cap.to_bits() != 0);
    let slots = (logits, indices, records);
    for step in greedy_steps(kernels, greedy, vocabulary, slots, (rows, suppressed))? {
        batch.encode(step)?;
    }
    // the launch of `count` drawn rows, `before` drawn ones listed ahead of them
    let shape_of = |count: usize, before: usize| -> AppleResult<SampleShape> {
        Ok(SampleShape::new(
            narrow(count, "drawn picks")?,
            narrow(vocabulary, "vocabulary")?,
            narrow(greedy + before, "records")?,
            narrow(greedy + before, "indices")?,
            narrow(params_offset + before * SAMPLE_PARAMS_BYTES, "parameters")?,
        )?)
    };
    if capped {
        let shape = shape_of(sampled + judged, 0)?;
        batch.encode(move |set| {
            let ([indices], [logits]) = set.slots([indices], [logits])?;
            kernels.soft_cap_rows_f32(shape, logits, indices)
        })?;
    }
    if sampled > 0 {
        let shape = shape_of(sampled, 0)?;
        batch.encode(move |set| {
            let ([logits, indices], [records]) = set.slots([logits, indices], [records])?;
            kernels.sample_rows_f32(shape, logits, indices, records)
        })?;
    }
    if judged > 0 {
        let shape = shape_of(judged, sampled)?;
        batch.encode(move |set| {
            let ([logits, indices], [records]) = set.slots([logits, indices], [records])?;
            kernels.judge_rows_f32(shape, logits, indices, records)
        })?;
    }
    Ok(())
}

/// **Reads a pass's answers**: the logits of every row answered as logits of the first `answered`
/// rows of `logits` (`vocabulary` wide), the record of every greedy-picked one and then of every
/// sampled one from `records`; a picked row's logits are not read.
pub(crate) fn read_answers(
    logits: &MetalBuffer,
    records: &MetalBuffer,
    vocabulary: usize,
    answered: usize,
    picked: &[Pick],
) -> AppleResult<PassAnswers> {
    let kind = |row: usize| picked.get(row).copied().unwrap_or_default();
    let places = record_places((0..answered).map(kind));
    let listed = places.iter().flatten().count();
    let row_bytes = vocabulary * 4;
    let logits = logits
        .as_bytes()
        .get(..answered * row_bytes)
        .ok_or(AppleRefusal::OutOfRange)?;
    let mut rows = Vec::with_capacity((answered - listed) * vocabulary);
    for (row, bytes) in logits.chunks_exact(row_bytes).enumerate() {
        if kind(row).answers_logits() {
            rows.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
        }
    }
    let records = records.as_bytes().as_chunks::<PICK_RECORD_BYTES>().0;
    let mut answers = PassAnswers {
        picked: picked
            .get(..answered.min(picked.len()))
            .unwrap_or(&[])
            .to_vec(),
        read_bytes: rows.len() * 4 + listed * PICK_RECORD_BYTES,
        rows,
        vocabulary,
        ..PassAnswers::default()
    };
    for (row, place) in places.iter().enumerate() {
        if let Some(place) = place {
            let record = records.get(*place).ok_or(AppleRefusal::OutOfRange)?;
            take_record(&mut answers, kind(row), record);
        }
    }
    Ok(answers)
}

/// **Where each row's record lies among a pass's records**, `None` for a row the device does not pick: the greedy rows',
/// then the sampled ones', then the judged ones', each in row order, as [`stage_picks`] lists them.
pub(crate) fn record_places(kinds: impl Iterator<Item = Pick>) -> Vec<Option<usize>> {
    let group = |pick: Pick| match pick {
        Pick::Logits | Pick::Nothing => None,
        Pick::Greedy => Some(0),
        Pick::Sampled(_) => Some(1),
        Pick::Judged(params, draft) => {
            Some(1 + usize::from(JudgedDraft::of(&params, draft.as_ref()).is_some()))
        }
    };
    let groups: Vec<Option<usize>> = kinds.map(group).collect();
    let size = |wanted: usize| groups.iter().filter(|own| **own == Some(wanted)).count();
    let mut next = [0, size(0), size(0) + size(1)];
    let places = groups.iter().map(|own| {
        let next = next.get_mut((*own)?)?;
        *next += 1;
        Some(*next - 1)
    });
    places.collect()
}

/// Adds the pick of a row answered as `pick`, whose `record` the device wrote, to `answers`. A judged row with no draft to
/// judge was drawn by `sample_rows_f32`: its record is the plain draw's, answered as the definition answers it.
pub(crate) fn take_record(answers: &mut PassAnswers, pick: Pick, record: &[u8; PICK_RECORD_BYTES]) {
    let (words, _) = record.as_chunks::<4>();
    let word = |at: usize| words.get(at).map_or(0, |word| u32::from_le_bytes(*word));
    let [token, second, third, reserved] = [word(0), word(1), word(2), word(3)];
    match pick {
        Pick::Logits | Pick::Nothing => {}
        Pick::Greedy => answers.picks.push(GreedyPickRepr {
            token,
            candidates: second,
            value: third,
            reserved,
        }),
        Pick::Sampled(_) => answers.samples.push(SampledPickRepr {
            token,
            candidates: second,
            draws: third,
            reserved,
        }),
        Pick::Judged(params, draft) => {
            let drawn = JudgedDraft::of(&params, draft.as_ref()).is_none();
            let (verdict, candidates) = match (drawn, token == SampledPickRepr::NONE_TOKEN) {
                (false, _) => (second, third),
                (true, false) => (SPECULATIVE_DRAWN, second),
                (true, true) => (u32::MAX, 0),
            };
            answers.judged.push(SpeculativePickRepr {
                token,
                verdict,
                candidates,
                reserved,
            });
        }
    }
}
