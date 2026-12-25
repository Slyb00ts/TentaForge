// =============================================================================
// File: selection.rs
// Description: The one boundary at which a device-side selection scan becomes a token index, and the margin it measures on the way.
// Example: SelectionBuffer::new(word).token(0, ScannedRow::new(&logits, 0, vocabulary))
// =============================================================================

use crate::memory::MemoryBuffer;
use std::io;

/// The row a selection dispatch scanned: the buffer it was pointed at, the byte offset it was
/// given, and the number of tokens it covered.
///
/// The three travel together because they were once recomputed at the point of use — as
/// `stream * rows * 4`, which is zero on the chunked-prefill path where the selection reads the
/// last row of the chunk — and the instrument then reported the margin of a different step from
/// the one whose token was printed beside it. A caller now hands over the same expression it
/// handed the kernel, and there is nowhere left to recompute it.
#[derive(Clone, Copy)]
pub struct ScannedRow<'a> {
    logits: &'a MemoryBuffer,
    offset: usize,
    rows: usize,
}

impl<'a> ScannedRow<'a> {
    /// `offset` is the **same byte offset into the logits buffer the selection kernel was given**,
    /// and `rows` the same row count.
    #[must_use]
    pub fn new(logits: &'a MemoryBuffer, offset: usize, rows: usize) -> Self {
        Self {
            logits,
            offset,
            rows,
        }
    }
}

/// The word a selection dispatch writes its answer into, and the only way to read it back.
///
/// **This type exists because the margin was a second implementation waiting to be forgotten, and
/// was forgotten.** The instrument lived as a private method of the Bielik chunk engine and was
/// called from that engine's four readbacks; the Qwen engine in the `tenta` binary has a selection
/// of its own, calls the shared row guard, and never called the instrument — so `--diagnostics logit-margin`
/// was a silent no-op there. A run of the frozen Qwen contract printed no margin at all, which
/// reads exactly like "there was no near-tie" and means "nothing was measured". Measured on
/// `0000:07:00.0` on 2026-08-25: two frozen Bielik models printed five margin lines each and the
/// third model printed none.
///
/// The fix is not a second copy of the instrument. A selection word is wrapped here and this type
/// does not expose a raw read, so the only expression that turns a device scan into a token index
/// is [`Self::token`] — and that measures the margin first. A path that forgets the margin now has
/// to have gone out of its way to hold its selection word as a bare [`MemoryBuffer`].
#[derive(Debug)]
pub struct SelectionBuffer {
    /// Deliberately **not** named `selection`: the source rule that keeps a fourth engine from
    /// reading a selection word by hand looks for that name next to a raw volatile read, and the
    /// one place allowed to perform that read should not have to be spelled as an exception.
    word: MemoryBuffer,
    /// **The page every address, arm and read below names** ([`SELECTION_PAGES`] of them, ABI 44
    /// group 41): a chained greedy pass scans into the page its chain parity names while the pass
    /// before it may still be read from the other; every other pass, and every engine that chains
    /// nothing, stays on page zero, so nothing changes for it.
    page: usize,
}

/// **The pages one selection buffer holds**: two, one a chained greedy pass in flight (ABI 44
/// group 41). A page lives from its pass's scan until both its collect and the next pass's
/// `ChainIds` have read it; the device arms the next page itself, so two suffice.
pub const SELECTION_PAGES: usize = 2;

/// Bytes of one selection page: 512 selection words, then [`PICK_RECORDS`] records of sixteen.
pub const SELECTION_PAGE_BYTES: usize = 4_096;

impl SelectionBuffer {
    /// Takes ownership of the buffer a selection dispatch will write into, which holds
    /// [`SELECTION_PAGES`] pages of [`SELECTION_PAGE_BYTES`] each.
    pub fn new(word: MemoryBuffer) -> io::Result<Self> {
        if word.size() < SELECTION_PAGES * SELECTION_PAGE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a selection buffer smaller than its pages",
            ));
        }
        Ok(Self { word, page: 0 })
    }

    /// **Names the page what follows plans, arms and reads** (ABI 44 group 41).
    pub fn set_page(&mut self, page: usize) -> io::Result<()> {
        if page >= SELECTION_PAGES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a selection page past the buffer's pages",
            ));
        }
        self.page = page;
        Ok(())
    }

    /// The page named now.
    #[must_use]
    pub const fn page(&self) -> usize {
        self.page
    }

    /// Where page `page` starts in the card's address space: what `ChainIds` reads the previous
    /// pass's words from and arms the next pass's page at.
    #[must_use]
    pub fn page_va(&self, page: usize) -> u64 {
        self.word.va() + (page * SELECTION_PAGE_BYTES) as u64
    }

    /// The byte offset of the named page in the buffer.
    const fn base(&self) -> usize {
        self.page * SELECTION_PAGE_BYTES
    }

    /// The address a dispatch is pointed at. A stream's own word is `stream * 4` past it.
    #[must_use]
    pub fn va(&self) -> u64 {
        self.page_va(self.page)
    }

    /// Arms one stream's word with `u32::MAX` before its dispatch is published.
    ///
    /// `u32::MAX` is outside every vocabulary, so a dispatch that never ran and a row of NaNs —
    /// where every comparison is false and the running maximum never leaves negative infinity —
    /// both read back as a value the range check refuses, instead of as token zero.
    pub fn arm(&mut self, stream: usize) -> io::Result<()> {
        self.word
            .write_u32_volatile(self.base() + stream * 4, u32::MAX)
    }

    /// The index this stream's scan named, with the margin of the row it scanned measured first.
    ///
    /// The margin is taken here rather than at any caller because this is the one expression that
    /// produces a token, and an instrument that a caller has to remember to call is an instrument
    /// that a fourth caller will not call.
    pub fn token(&self, stream: usize, row: ScannedRow<'_>) -> io::Result<u32> {
        report_margin(row)?;
        self.word.read_u32_volatile(self.base() + stream * 4)
    }

    /// **Arms the record of each of the first `streams` streams** (ADR-0063) before its pass is
    /// published, with a reserved word no pick program writes, so a record a dispatch never wrote
    /// is refused by its admission rather than read as the previous step's. Every scan writes its
    /// stream's record (`ScheduleEngine::scan`), so every scanned stream's record is armed.
    pub fn arm_records(&mut self, streams: usize) -> io::Result<()> {
        for stream in 0..streams.min(PICK_RECORDS) {
            self.word.write_u32_volatile(
                self.base() + PICK_RECORDS_OFFSET + stream * 16 + 12,
                u32::MAX,
            )?;
        }
        Ok(())
    }

    /// **Stream `stream`'s sampled pick record** (ABI 45 group 42) as the sampled pick program
    /// wrote it, in the same sixteen bytes a greedy record takes: the token, the candidates, the
    /// draws and the reserved word, read as they lie. The caller holds it to its own selection word
    /// and to the record's admission.
    pub fn sampled(
        &self,
        stream: usize,
    ) -> io::Result<tenta_device::plugin::repr::SampledPickRepr> {
        if stream >= PICK_RECORDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a pick record past the selection page's records",
            ));
        }
        let at = self.base() + PICK_RECORDS_OFFSET + stream * 16;
        Ok(tenta_device::plugin::repr::SampledPickRepr {
            token: self.word.read_u32_volatile(at)?,
            candidates: self.word.read_u32_volatile(at + 4)?,
            draws: self.word.read_u32_volatile(at + 8)?,
            reserved: self.word.read_u32_volatile(at + 12)?,
        })
    }

    /// **Stream `stream`'s speculative pick record** (ABI 46 group 42) as the speculative pick
    /// program wrote it, in the same sixteen bytes: the token, the verdict, the candidates and the
    /// reserved word, read as they lie. The caller holds it to its own selection word and to the
    /// record's admission.
    pub fn speculative(
        &self,
        stream: usize,
    ) -> io::Result<tenta_device::plugin::repr::SpeculativePickRepr> {
        if stream >= PICK_RECORDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a pick record past the selection page's records",
            ));
        }
        let at = self.base() + PICK_RECORDS_OFFSET + stream * 16;
        Ok(tenta_device::plugin::repr::SpeculativePickRepr {
            token: self.word.read_u32_volatile(at)?,
            verdict: self.word.read_u32_volatile(at + 4)?,
            candidates: self.word.read_u32_volatile(at + 8)?,
            reserved: self.word.read_u32_volatile(at + 12)?,
        })
    }

    /// **Chained stream `stream`'s record of its pick's kind** (ABI 44 group 41, ABI 70), greedy or drawn
    /// (`sampled`), held to its own admission and to `token`, the word the pass selected.
    pub fn chained_pick(
        &self,
        stream: usize,
        sampled: bool,
        vocabulary: u32,
        token: usize,
    ) -> io::Result<tenta_pool_runtime::ChainedPick> {
        use tenta_pool_runtime::ChainedPick;
        let (record, admitted, named) = if sampled {
            let record = self.sampled(stream)?;
            (
                ChainedPick::Sampled(record),
                record.admit(vocabulary).is_ok(),
                record.token,
            )
        } else {
            let record = self.pick(stream)?;
            (
                ChainedPick::Greedy(record),
                record.admit(vocabulary).is_ok(),
                record.token,
            )
        };
        if !admitted || named as usize != token {
            return Err(super::chunk::SelectionUnconfirmed::error(format!(
                "chained stream {stream}'s pick record {record:?} does not admit or does not name the selection {token}"
            )));
        }
        Ok(record)
    }

    /// **Where stream `stream`'s greedy pick record goes** (ADR-0063): the `F32ArgmaxPick`
    /// program's fourth argument, sixteen bytes a stream after the selection words, in the same
    /// host page. `None` past [`PICK_RECORDS`] streams.
    #[must_use]
    pub fn pick_va(&self, stream: usize) -> Option<u64> {
        (stream < PICK_RECORDS).then(|| self.va() + (PICK_RECORDS_OFFSET + stream * 16) as u64)
    }

    /// **Stream `stream`'s greedy pick record** as the pick program wrote it: the token, the count
    /// of elements above negative infinity, the value's bits and the reserved word, read as they
    /// lie. The caller holds it to its own selection word and to the record's admission.
    pub fn pick(&self, stream: usize) -> io::Result<tenta_device::plugin::repr::GreedyPickRepr> {
        if stream >= PICK_RECORDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a pick record past the selection page's records",
            ));
        }
        let at = self.base() + PICK_RECORDS_OFFSET + stream * 16;
        Ok(tenta_device::plugin::repr::GreedyPickRepr {
            token: self.word.read_u32_volatile(at)?,
            candidates: self.word.read_u32_volatile(at + 4)?,
            value: self.word.read_u32_volatile(at + 8)?,
            reserved: self.word.read_u32_volatile(at + 12)?,
        })
    }
}

/// **What vouches that a selection word outside the vocabulary is the pick kernel's all-`NaN`
/// marker and not a corrupt word** (ADR-0063, ABI 32): the scan names the lowest index holding the
/// largest value and `GreedyPickRepr::NONE_TOKEN` (`u32::MAX`) for a row with no number in it, and
/// that is also the word a selection dispatch is armed with, so the word alone does not say which
/// happened.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NoTokenEvidence {
    /// The stream's pick record, written by the same dispatch as the word: it admits as the no-token
    /// record (a zero reserved word, no candidate, negative infinity) only if the pick program ran
    /// and found no number; a record still armed, or one that names a token, vouches for nothing.
    Record(tenta_device::plugin::repr::GreedyPickRepr),
    /// A sampled stream's record (ABI 45 group 42): it admits as the no-token record only if the
    /// sampled pick program ran and found a `NaN`, positive infinity or no number in the row.
    Sampled(tenta_device::plugin::repr::SampledPickRepr),
    /// A speculative stream's record (ABI 46 group 42): it admits as the no-token record only if
    /// the speculative pick program ran and found a `NaN`, positive infinity or no number in the row.
    Speculative(tenta_device::plugin::repr::SpeculativePickRepr),
    /// The stream's row, read from the card's logits (a card that answers no rows and so no record):
    /// whether it holds no number at all, which is exactly the row the scan marks.
    Row { holds_no_number: bool },
    /// Nothing vouches for the word: a row the caller reads is held to its own selection.
    Nothing,
}

/// **Whether a selection word the vocabulary refuses is the no-token marker** of a row with no
/// number, vouched for by `evidence`. Any other word outside the vocabulary, and the marker with
/// nothing to vouch for it, stay refusals.
#[must_use]
pub(crate) fn marks_no_token(token: usize, vocabulary: usize, evidence: &NoTokenEvidence) -> bool {
    use tenta_device::plugin::repr::GreedyPickRepr;
    if token != GreedyPickRepr::NONE_TOKEN as usize {
        return false;
    }
    match evidence {
        NoTokenEvidence::Record(record) => {
            u32::try_from(vocabulary).is_ok_and(|width| record.admit(width).is_ok())
                && record.token == GreedyPickRepr::NONE_TOKEN
        }
        NoTokenEvidence::Sampled(record) => {
            u32::try_from(vocabulary).is_ok_and(|width| record.admit(width).is_ok())
                && record.token == tenta_device::plugin::repr::SampledPickRepr::NONE_TOKEN
        }
        NoTokenEvidence::Speculative(record) => {
            u32::try_from(vocabulary).is_ok_and(|width| record.admit(width, None).is_ok())
                && record.token == tenta_device::plugin::repr::SampledPickRepr::NONE_TOKEN
        }
        NoTokenEvidence::Row { holds_no_number } => *holds_no_number,
        NoTokenEvidence::Nothing => false,
    }
}

/// **How a pass's selection is read back** ([`read_selected_words`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectionRead {
    /// The vocabulary a token must be inside.
    pub vocabulary: usize,
    /// The row count the selection kernel scanned (the same figure it was dispatched with).
    pub argmax_rows: usize,
    /// Whether this card answers no rows (the follower of a tensor group): past the records, its
    /// row vouches for a no-token word.
    pub leaves_rows: bool,
    /// **The streams whose scan was the sampled pick** (ABI 45 group 42), a bit a stream: their
    /// records are `SampledPickRepr`s, which vouch for a no-token word by their own admission.
    pub sampled: u128,
    /// **The streams whose scan was the speculative pick** (ABI 46 group 42), a bit a stream (each
    /// also in `sampled`): their records are `SpeculativePickRepr`s.
    pub speculative: u128,
}

/// **The tokens `streams` selection words name**, each held to the vocabulary (ADR-0063).
///
/// A word outside the vocabulary is refused, except the scan's marker for a row of nothing but
/// `NaN`: `u32::MAX`, kept as it is (`GreedyPickRepr::NONE_TOKEN`) for that stream alone, when its
/// own record (every scan writes one, for each stream the page holds) or, past the records, its own
/// row (a card that answers no rows) shows the
/// row held no number. A corrupt word, an armed word of a dispatch that never ran, and a marker the
/// record or the row does not bear out all refuse, as before.
pub(crate) fn read_selected_words(
    selection: &SelectionBuffer,
    logits: &MemoryBuffer,
    read: &SelectionRead,
    streams: usize,
) -> io::Result<Vec<usize>> {
    let mut chosen = Vec::with_capacity(streams);
    for stream in 0..streams {
        let token = selection.token(
            stream,
            ScannedRow::new(logits, stream * read.vocabulary * 4, read.argmax_rows),
        )? as usize;
        if token >= read.vocabulary {
            // every scan writes its stream's record (`ScheduleEngine::scan`)
            let picked = stream < PICK_RECORDS;
            let evidence = if token
                != tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN as usize
            {
                NoTokenEvidence::Nothing
            } else if picked && read.speculative & (1 << stream) != 0 {
                NoTokenEvidence::Speculative(selection.speculative(stream)?)
            } else if picked && read.sampled & (1 << stream) != 0 {
                NoTokenEvidence::Sampled(selection.sampled(stream)?)
            } else if picked {
                NoTokenEvidence::Record(selection.pick(stream)?)
            } else if read.leaves_rows {
                let mut row = vec![0.0_f32; read.argmax_rows];
                logits.read_f32_into(stream * read.vocabulary * 4, &mut row)?;
                NoTokenEvidence::Row {
                    holds_no_number: tenta_device::plugin::repr::GreedyPickRepr::of_row(&row).token
                        == tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN,
                }
            } else {
                NoTokenEvidence::Nothing
            };
            if !marks_no_token(token, read.vocabulary, &evidence) {
                return Err(io::Error::other("the selection is outside the vocabulary"));
            }
        }
        chosen.push(token);
    }
    Ok(chosen)
}

/// **How many streams of a pass can answer a pick record** (ADR-0063): the records sit after the
/// selection words in the selection's one host page of 4,096 bytes, from [`PICK_RECORDS_OFFSET`],
/// sixteen bytes each — the widest pass a batched step or a verify runs.
pub const PICK_RECORDS: usize = 128;

/// Where the records begin in the selection page: after 512 selection words.
pub const PICK_RECORDS_OFFSET: usize = 2_048;

/// Prints the two largest logits of a step and the gap between them (`--diagnostics
/// logit-margin`).
///
/// This is the only measurement that separates a near-tie from a defect when two paths that
/// compute the same thing in a different order select different tokens: a gap of the order of the
/// accumulated rounding is a coin flip, and a wide gap is a disagreement about the answer.
///
/// The scan is a word at a time over the vocabulary, which is a diagnostic's price and is what the
/// numbers already on record were taken with; a bulk copy would be cheaper and would also change
/// the instrument that the frozen margins were measured by, so it stays.
fn report_margin(row: ScannedRow<'_>) -> io::Result<()> {
    if !crate::diagnostics::on(crate::diagnostics::Instrument::LogitMargin) {
        return Ok(());
    }
    let mut values = Vec::with_capacity(row.rows);
    for index in 0..row.rows {
        values.push(f32::from_bits(
            row.logits.read_u32_volatile(row.offset + index * 4)?,
        ));
    }
    println!("{}", margin_line(&values));
    Ok(())
}

/// The line the instrument prints for one row, as a pure function of the row.
///
/// Separated from the device read so the format and the arithmetic can be checked without a card;
/// the two-pass search itself is what the whole instrument is, and it was never testable while it
/// was a method that read a buffer.
///
/// `relative` divides by `max(1.0)` rather than by the peak so that a row whose peak is near zero
/// reports a small relative gap instead of a large one.
#[must_use]
fn margin_line(row: &[f32]) -> String {
    let (mut best, mut best_index) = (f32::NEG_INFINITY, 0usize);
    let (mut second, mut second_index) = (f32::NEG_INFINITY, 0usize);
    for (index, value) in row.iter().copied().enumerate() {
        if value > best {
            second = best;
            second_index = best_index;
            best = value;
            best_index = index;
        } else if value > second {
            second = value;
            second_index = index;
        }
    }
    format!(
        "tenta margin top={best_index} logit={best:.6} runner_up={second_index} logit={second:.6} gap={:.6} relative={:.3e}",
        best - second,
        (best - second) / best.abs().max(1.0)
    )
}

#[cfg(test)]
mod tests {
    use super::{NoTokenEvidence, margin_line, marks_no_token};
    use tenta_device::plugin::repr::GreedyPickRepr;

    const VOCABULARY: usize = 248_320;
    const NONE: usize = GreedyPickRepr::NONE_TOKEN as usize;

    /// **A row of nothing but `NaN` answers the no-token record, and the marker is accepted for it
    /// alone** (ADR-0063): the pick program's record for such a row is `of_row`'s, which admits, and
    /// a card that answers no rows vouches with the row it holds. Neither is an error.
    ///
    /// **Mutation.** Drop the record's admission, the token test or the row evidence from
    /// `marks_no_token`: the assertion that names it fails.
    #[test]
    fn the_marker_of_a_row_with_no_number_is_the_no_token_pick() {
        let record = GreedyPickRepr::of_row(&[f32::NAN; 64]);
        assert_eq!(record.token, GreedyPickRepr::NONE_TOKEN);
        assert_eq!(record.candidates, 0);
        assert_eq!(f32::from_bits(record.value), f32::NEG_INFINITY);
        assert!(record.admit(VOCABULARY as u32).is_ok());
        assert!(marks_no_token(
            NONE,
            VOCABULARY,
            &NoTokenEvidence::Record(record)
        ));
        assert!(marks_no_token(
            NONE,
            VOCABULARY,
            &NoTokenEvidence::Row {
                holds_no_number: GreedyPickRepr::of_row(&[f32::NAN; 8]).token
                    == GreedyPickRepr::NONE_TOKEN
            }
        ));
        // a row of negative infinity has a number: its token is index zero, not the marker
        assert_eq!(GreedyPickRepr::of_row(&[f32::NEG_INFINITY; 8]).token, 0);
    }

    /// **A corrupt word still refuses**: a token past the vocabulary that is not the marker, the
    /// marker of a dispatch that never ran (a record still armed), a record that names a token or
    /// holds a number, a row that has numbers, and the marker with nothing to vouch for it.
    #[test]
    fn a_word_nothing_vouches_for_is_still_refused() {
        let ran = GreedyPickRepr::of_row(&[f32::NAN; 64]);
        let armed = GreedyPickRepr {
            reserved: u32::MAX,
            ..ran
        };
        let names_a_token = GreedyPickRepr { token: 5, ..ran };
        let holds_a_number = GreedyPickRepr {
            candidates: 3,
            ..ran
        };
        // another word outside the vocabulary, whatever vouches
        for word in [VOCABULARY, VOCABULARY + 7, NONE - 1] {
            for evidence in [
                NoTokenEvidence::Record(ran),
                NoTokenEvidence::Row {
                    holds_no_number: true,
                },
            ] {
                assert!(!marks_no_token(word, VOCABULARY, &evidence), "{word}");
            }
        }
        for (evidence, why) in [
            (NoTokenEvidence::Record(armed), "a record never written"),
            (
                NoTokenEvidence::Record(names_a_token),
                "a record naming a token",
            ),
            (
                NoTokenEvidence::Record(holds_a_number),
                "a record with a candidate",
            ),
            (
                NoTokenEvidence::Row {
                    holds_no_number: false,
                },
                "a row that holds a number",
            ),
            (NoTokenEvidence::Nothing, "nothing"),
        ] {
            assert!(!marks_no_token(NONE, VOCABULARY, &evidence), "{why}");
        }
        // a record that does not admit against this vocabulary vouches for nothing either
        let past = GreedyPickRepr {
            candidates: u32::MAX,
            ..ran
        };
        assert!(!marks_no_token(
            NONE,
            VOCABULARY,
            &NoTokenEvidence::Record(past)
        ));
    }

    /// **The readback is the one place the marker is accepted, and the engine reads through it.**
    ///
    /// **Mutation.** Read the word in `read_selection` again by hand, or drop `read_selected_words`'s
    /// refusal of an unvouched word: this fails.
    #[test]
    fn the_engine_reads_its_selection_through_the_vouching_readback() {
        let source = include_str!("schedule.rs");
        let body = source
            .split_once("    fn read_selection(")
            .expect("read_selection")
            .1;
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(body.contains("read_selected_words("));
        assert!(!body.contains("selection.token("));
        let selection = include_str!("selection.rs");
        let reader = selection
            .split_once("pub(crate) fn read_selected_words(")
            .expect("the readback")
            .1;
        assert!(reader.contains("the selection is outside the vocabulary"));
        assert!(reader.contains("marks_no_token("));
    }

    /// The instrument's arithmetic and its wording, on a row whose peak is not its first element.
    ///
    /// The numbers are the first token of the frozen Bielik 7B run of 2026-08-25, which is the
    /// narrowest margin on record in this tree, placed at indices that are not zero and one so a
    /// search that returns positions instead of ranks is visible.
    #[test]
    fn the_margin_line_names_the_two_largest_logits_and_the_gap_between_them() {
        let mut row = vec![-3.5f32; 6];
        row[4] = 17.337_626;
        row[1] = 17.259_254;
        assert_eq!(
            margin_line(&row),
            "tenta margin top=4 logit=17.337626 runner_up=1 logit=17.259254 gap=0.078371 relative=4.520e-3"
        );
    }

    /// A row whose peak is below one reports the gap against one, not against the peak.
    #[test]
    fn a_row_with_a_small_peak_is_not_reported_as_a_large_relative_gap() {
        let line = margin_line(&[0.25f32, 0.5, 0.125]);
        assert!(
            line.contains("gap=0.250000 relative=2.500e-1"),
            "the relative gap divided by the peak instead of by one: {line}"
        );
    }

    /// The runner-up is the second largest value, not the value the search happened to pass last.
    ///
    /// A descending row makes the two clauses of the search disagree: every element after the
    /// first is smaller than the running maximum, so a search that only tracks the maximum leaves
    /// the runner-up at negative infinity and reports an infinite gap.
    #[test]
    fn the_runner_up_is_the_second_largest_value_of_a_descending_row() {
        assert!(
            margin_line(&[9.0f32, 8.0, 7.0]).contains("runner_up=1 logit=8.000000 gap=1.000000"),
            "a descending row lost its runner-up"
        );
    }

    /// The one readback measures the margin before it reads the word.
    ///
    /// A text assertion over this file, and it says so. [`super::SelectionBuffer::token`] cannot be
    /// called without a device, so the only way to state "the margin is not optional here" is to
    /// read the expression that makes it so. The mutation this exists for — deleting the
    /// `report_margin` call from the gate — compiles, runs, answers correctly, and turns
    /// `logit-margin` back into the silent no-op this type was written to end.
    #[test]
    fn the_one_selection_readback_measures_the_margin_before_it_reads_the_word() {
        let source = include_str!("selection.rs")
            .split_once("\n#[cfg(test)]\nmod tests {")
            .expect("this file ends in a test module")
            .0;
        let body = source
            .split_once("pub fn token(")
            .expect("the gate is in this file")
            .1;
        let body = body
            .split_once("\n    }")
            .expect("the gate's body ends with the impl's indentation")
            .0;
        let margin = body
            .find("report_margin(row)?")
            .expect("the one selection readback does not measure the margin it exists to measure");
        let read = body
            .find("read_u32_volatile")
            .expect("the one selection readback does not read the selection word");
        assert!(
            margin < read,
            "the margin is measured after the word is read, so a readback that fails hides it"
        );
    }
}
