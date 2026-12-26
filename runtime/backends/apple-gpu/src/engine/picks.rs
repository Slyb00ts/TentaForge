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

use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};

use super::narrow;
use crate::device::{BatchSet, MetalBatch, MetalBuffer, MetalDevice, MetalDispatch};
use crate::error::MetalError;
use crate::kernels::PickKernels;
use crate::platform::{PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::{PICK_RECORD_BYTES, PickRecord, PickShape, SAMPLE_PARAMS_BYTES, SampleShape};

/// **The rows these picks name, as one list the pass stages**: the greedy rows (answered-row
/// indices, ascending), then the sampled ones with their parameters.
pub(crate) fn stage_picks(picked: &[Pick]) -> AppleResult<StagedPicks> {
    let mut greedy = Vec::new();
    let mut sampled = Vec::new();
    for (row, pick) in picked.iter().enumerate() {
        match pick {
            Pick::Logits | Pick::Nothing => {}
            Pick::Greedy => greedy.push(narrow(row, "picked row")?),
            Pick::Sampled(params) => sampled.push((narrow(row, "picked row")?, *params)),
        }
    }
    Ok(StagedPicks { greedy, sampled })
}

/// The rows a pass picks: the greedy ones, then the sampled ones with their parameters.
pub(crate) struct StagedPicks {
    pub(crate) greedy: Vec<u32>,
    pub(crate) sampled: Vec<(u32, SamplingParamsRepr)>,
}

impl StagedPicks {
    /// How many rows are picked.
    pub(crate) fn len(&self) -> usize {
        self.greedy.len() + self.sampled.len()
    }
}

/// The byte the sampled rows' parameters start at in the list buffer of `capacity` picks.
pub(crate) const fn params_offset(capacity: usize) -> usize {
    (capacity * 4).next_multiple_of(8)
}

/// The bytes of the list buffer of `capacity` picks: their indices, then their parameters.
pub(crate) const fn list_bytes(capacity: usize) -> usize {
    params_offset(capacity) + capacity * SAMPLE_PARAMS_BYTES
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
            .chain(rows.sampled.iter().map(|(row, _)| *row));
        for (word, row) in list.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
            *word = row.to_le_bytes();
        }
        let params = bytes
            .get_mut(offset..offset + rows.sampled.len() * SAMPLE_PARAMS_BYTES)
            .ok_or(AppleRefusal::OutOfRange)?;
        for (record, (_, wanted)) in params
            .as_chunks_mut::<SAMPLE_PARAMS_BYTES>()
            .0
            .iter_mut()
            .zip(&rows.sampled)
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
/// product: the greedy rows' `pick_rows_f32` and the sampled rows' `sample_rows_f32`, each one
/// dispatch ordered behind the product (the sampled records after the greedy ones). Where a sampled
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
    let (greedy, sampled) = (picks.greedy.len(), picks.sampled.len());
    let capped = picks
        .sampled
        .iter()
        .any(|(_, params)| params.soft_cap.to_bits() != 0);
    let slots = (logits, indices, records);
    for step in greedy_steps(kernels, greedy, vocabulary, slots, (rows, suppressed))? {
        batch.encode(step)?;
    }
    if sampled > 0 {
        let shape = SampleShape::new(
            narrow(sampled, "sampled picks")?,
            narrow(vocabulary, "vocabulary")?,
            narrow(greedy, "records")?,
            narrow(greedy, "indices")?,
            narrow(params_offset, "parameters")?,
        )?;
        if capped {
            batch.encode(move |set| {
                let ([indices], [logits]) = set.slots([indices], [logits])?;
                kernels.soft_cap_rows_f32(shape, logits, indices)
            })?;
        }
        batch.encode(move |set| {
            let ([logits, indices], [records]) = set.slots([logits, indices], [records])?;
            kernels.sample_rows_f32(shape, logits, indices, records)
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
    let greedy = (0..answered).filter(|row| kind(*row).is_greedy()).count();
    let sampled = (0..answered)
        .filter(|row| matches!(kind(*row), Pick::Sampled(_)))
        .count();
    let row_bytes = vocabulary * 4;
    let logits = logits
        .as_bytes()
        .get(..answered * row_bytes)
        .ok_or(AppleRefusal::OutOfRange)?;
    let mut rows = Vec::with_capacity((answered - greedy - sampled) * vocabulary);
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
    let records = records
        .as_bytes()
        .get(..(greedy + sampled) * PICK_RECORD_BYTES)
        .ok_or(AppleRefusal::OutOfRange)?;
    let words = |record: &[u8; PICK_RECORD_BYTES]| {
        let (words, _) = record.as_chunks::<4>();
        let word = |at: usize| words.get(at).map_or(0, |word| u32::from_le_bytes(*word));
        [word(0), word(1), word(2), word(3)]
    };
    let (greedy_records, sampled_records) =
        records.as_chunks::<PICK_RECORD_BYTES>().0.split_at(greedy);
    let answers: Vec<GreedyPickRepr> = greedy_records
        .iter()
        .map(|record| {
            let [token, candidates, value, reserved] = words(record);
            GreedyPickRepr {
                token,
                candidates,
                value,
                reserved,
            }
        })
        .collect();
    let samples: Vec<SampledPickRepr> = sampled_records
        .iter()
        .map(|record| {
            let [token, candidates, draws, reserved] = words(record);
            SampledPickRepr {
                token,
                candidates,
                draws,
                reserved,
            }
        })
        .collect();
    let read_bytes = rows.len() * 4 + (answers.len() + samples.len()) * PICK_RECORD_BYTES;
    Ok(PassAnswers {
        picked: picked
            .get(..answered.min(picked.len()))
            .unwrap_or(&[])
            .iter()
            .map(|pick| pick.is_greedy())
            .collect(),
        rows,
        picks: answers,
        samples,
        vocabulary,
        read_bytes,
    })
}
