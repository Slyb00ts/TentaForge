// =============================================================================
// File: row_staging.rs
// Description: Two pinned staging regions a step's row uploads go through, so the uploads are stream-ordered copies
//              that return at once while the step before still runs; a region is not written again while a copy it
//              feeds is queued. A pass's block-table rows go up by runs of rows that read one table row
//              (`TableRuns`): the host writes a run's first rows, the card copies them into the rest of its run.
// Example: staging.begin(&stream)?; staging.put(&buffer, &bytes, &stream)?; staging.seal(&stream)?;
// =============================================================================

//! **The uploads of a step's rows, stream-ordered.** A synchronous `cuMemcpyHtoD` runs on the legacy stream, which a
//! blocking stream waits for, so called while a step runs it blocks the host until that step ends. Here every upload
//! is copied into a page-locked region and queued as `cuMemcpyHtoDAsync` on the engine's stream: it runs after the
//! work already queued there and before the launches queued after it, exactly the order the synchronous copy gave.
//!
//! There are two regions, used by alternate uploads (an *epoch* is the uploads of one step). An epoch ends with a
//! fence event recorded behind its copies; the epoch two later waits for that fence before it writes the region, so a
//! copy still queued never reads bytes that are being replaced. An upload that does not fit the region is made
//! synchronously, as before.
//!
//! **A pass's block-table rows** go up by runs of rows that read the same table ([`TableRuns`]): a prompt pass of
//! 1,024 rows of one seat uploads that seat's table row as many times as carry 64 KiB (once for a row of 64 KiB or
//! more) and the card copies them into the run's other rows, doubling the filled rows a copy, before the launches. The
//! table the launches read is the same bytes, row for row.

use std::sync::{Arc, Mutex, PoisonError};

use crate::driver::{
    Card, DeviceBuffer, DeviceView, DriverError, Event, PinnedBuffer, Stream, StreamKind,
};
use crate::engine::StepRow;

/// Bytes a staged upload is aligned to inside a region.
const ALIGN: usize = 16;

/// The staged uploads of an engine whose launches run on the default stream, on a stream of their own. It is a blocking
/// one, so a copy runs behind what the default stream was given before it and ahead of what it is given after.
pub(crate) struct Uploads {
    staging: RowStaging,
    /// The lock keeps the owners `Sync`: only an owner that nobody shares queues an upload.
    stream: Mutex<Stream>,
}

impl Uploads {
    /// Two regions of `region_bytes` each.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(card: &Arc<Card>, region_bytes: usize) -> Result<Self, DriverError> {
        Ok(Self {
            staging: RowStaging::new(card, region_bytes)?,
            stream: Mutex::new(card.create_stream(StreamKind::blocking())?),
        })
    }

    /// Start the uploads of the next pass. It waits for the copies of the pass before the last alone.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn begin(&mut self) -> Result<(), DriverError> {
        let stream = self
            .stream
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        self.staging.begin(stream)
    }

    /// Queue `bytes` into `view`, of their length.
    ///
    /// # Errors
    /// A driver refusal, or `bytes` of another length than the view.
    pub(crate) fn put(&mut self, view: &DeviceView<'_>, bytes: &[u8]) -> Result<(), DriverError> {
        let stream = self
            .stream
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        self.staging.put(view, bytes, stream)
    }

    /// Queue zeros into `view`, in order with the uploads.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn clear(&mut self, view: &DeviceView<'_>) -> Result<(), DriverError> {
        let stream = self
            .stream
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        view.fill_async(0, stream)
    }
}

/// Two pinned regions, each with the event that ends its last use.
pub(crate) struct RowStaging {
    regions: [PinnedBuffer; 2],
    fences: [Event; 2],
    epoch: usize,
    used: usize,
    queued: bool,
}

impl RowStaging {
    /// Two regions of `region_bytes` each.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(card: &Arc<Card>, region_bytes: usize) -> Result<Self, DriverError> {
        Ok(Self {
            regions: [
                card.alloc_pinned(region_bytes)?,
                card.alloc_pinned(region_bytes)?,
            ],
            fences: [card.create_event()?, card.create_event()?],
            epoch: 0,
            used: 0,
            queued: false,
        })
    }

    /// Starts the uploads of the next step in the other region, waiting for the copies the region fed two steps ago.
    /// Copies of the step before that were never sealed (an upload refused half way) are fenced first.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn begin(&mut self, stream: &Stream) -> Result<(), DriverError> {
        self.seal(stream)?;
        self.epoch = self.epoch.wrapping_add(1);
        self.used = 0;
        self.fences[self.epoch & 1].synchronize()
    }

    /// Uploads `bytes` into `view` (of their length) behind what is queued on `stream`: through the current region
    /// where they fit, else synchronously.
    ///
    /// # Errors
    /// A driver refusal, or `bytes` of another length than the view.
    pub(crate) fn put(
        &mut self,
        view: &DeviceView<'_>,
        bytes: &[u8],
        stream: &Stream,
    ) -> Result<(), DriverError> {
        let at = self.used.next_multiple_of(ALIGN);
        let region = &mut self.regions[self.epoch & 1];
        if at
            .checked_add(bytes.len())
            .is_none_or(|end| end > region.len())
        {
            return view.write(bytes);
        }
        region.copy_in(at, bytes)?;
        self.queued = true;
        view.write_async(region, at, stream)?;
        self.used = at + bytes.len();
        Ok(())
    }

    /// **Uploads `bytes`, rows of `width` bytes packed, into the rows of `buffer` that lie `pitch` bytes apart from byte
    /// `at`** behind what is queued on `stream`, each row's bytes past `width` left as they were: through the current
    /// region where they fit (one pitched copy), else synchronously a row at a time. Rows as wide as their pitch are one
    /// span of the buffer, uploaded as [`Self::put`] uploads it.
    ///
    /// # Errors
    /// A driver refusal, a zero width, `bytes` not whole rows, or rows that leave the buffer.
    pub(crate) fn put_rows(
        &mut self,
        buffer: &DeviceBuffer,
        at: usize,
        bytes: &[u8],
        (width, pitch): (usize, usize),
        stream: &Stream,
    ) -> Result<(), DriverError> {
        if width == 0 || width > pitch || !bytes.len().is_multiple_of(width) {
            return Err(DriverError {
                call: "put_rows",
                code: -1,
                name: "the bytes are not whole rows of a width no wider than their pitch".into(),
                log: String::new(),
            });
        }
        let rows = bytes.len() / width;
        if rows == 0 {
            return Ok(());
        }
        let view = buffer.view(at, (rows - 1) * pitch + width)?;
        if width == pitch {
            return self.put(&view, bytes, stream);
        }
        let from = self.used.next_multiple_of(ALIGN);
        let region = &mut self.regions[self.epoch & 1];
        if from
            .checked_add(bytes.len())
            .is_none_or(|end| end > region.len())
        {
            for (row, bytes) in bytes.chunks_exact(width).enumerate() {
                buffer.view(at + row * pitch, width)?.write(bytes)?;
            }
            return Ok(());
        }
        region.copy_in(from, bytes)?;
        self.queued = true;
        view.write_rows_async(region, from, (width, rows, width, pitch), stream)?;
        self.used = from + bytes.len();
        Ok(())
    }

    /// Whether `bytes` more fit the current region after what this epoch put.
    pub(crate) fn fits(&self, bytes: usize) -> bool {
        self.used
            .next_multiple_of(ALIGN)
            .checked_add(bytes)
            .is_some_and(|end| end <= self.regions[self.epoch & 1].len())
    }

    /// Ends the uploads made so far: records the fence behind their copies on `stream`.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn seal(&mut self, stream: &Stream) -> Result<(), DriverError> {
        if self.queued {
            self.queued = false;
            self.fences[self.epoch & 1].record(Some(stream))?;
        }
        Ok(())
    }
}

/// **The bytes of one pinned region**: room for the row arrays of a decode step of the most rows one call carries
/// (tokens, positions, lengths, slots, and a block-table row each) and the same again for its padding rows, at
/// most [`REGION_CAP`]; a larger upload goes synchronously. A pool of `lanes` lanes (Gemma 4's ring lanes, ADR-0069
/// amendment of 2026-12-05) uploads a table row a lane and, past one lane, an origin a lane for each row, each lane's
/// arrays its own uploads; one lane is the region it was.
pub(crate) fn region_bytes(max_rows: usize, max_blocks: usize, lanes: usize) -> usize {
    let rows = max_rows.min(crate::engine::PASS_LOGIT_ROWS);
    let lanes = lanes.max(1);
    let origins = if lanes > 1 { 4 * lanes } else { 0 };
    let per_row = (4 * max_blocks)
        .saturating_mul(lanes)
        .saturating_add(16 + origins);
    rows.saturating_mul(2)
        .saturating_mul(per_row)
        .saturating_add((ALIGN * 16).saturating_mul(lanes))
        .min(REGION_CAP)
}

/// The most bytes one pinned region holds.
const REGION_CAP: usize = 16 << 20;

/// **A run's rows are written by the host until they carry these bytes, and the card copies them into the run's other
/// rows**; a run no longer than that is the host's whole, as every row was before: a few rows of a short table cost the
/// host less than the card copies' calls, and a run's first 64 KiB of rows go up in one copy where each card copy is a
/// call of its own. A row of 64 KiB or more is written once.
const CARD_FILL_BYTES: usize = 64 << 10;

/// **A pass's rows cut into runs that read one block-table row**: consecutive rows of one seat whose table bytes are the
/// same (`(first row, rows)` each, in row order, covering every row), each table row's first `width` bytes written of
/// the `pitch` bytes a table row takes on the card (a whole row where the two are equal). The host builds a run's
/// table row once ([`Self::build`]); [`Self::upload`] writes it at the run's first rows and the card copies them into
/// the run's other rows, each row's bytes past `width` left as they were.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TableRuns {
    runs: Vec<(usize, usize)>,
    width: usize,
    pitch: usize,
}

/// One copy of a table upload ([`TableRuns::copies`]), counted in table rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableCopy {
    /// `rows` rows of the host's bytes from row `host` into the table from row `at`.
    Put { host: usize, at: usize, rows: usize },
    /// `rows` rows of the table from row `from` to row `to`, on the card.
    Fill { from: usize, to: usize, rows: usize },
}

impl TableRuns {
    /// The runs of `rows`, each table row `width` bytes written of `pitch`: a row joins the run before it where it is of
    /// the same seat and `key` of its index equals the key of the row before it. `key` must name everything a row's
    /// table bytes depend on besides its seat.
    pub(crate) fn of<K: PartialEq>(
        rows: &[StepRow],
        (width, pitch): (usize, usize),
        key: impl Fn(usize) -> K,
    ) -> Self {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut last: Option<(u32, K)> = None;
        for (index, row) in rows.iter().enumerate() {
            let here = (row.slot, key(index));
            match runs.last_mut() {
                Some((_, count)) if last.as_ref() == Some(&here) => *count += 1,
                _ => runs.push((index, 1)),
            }
            last = Some(here);
        }
        Self { runs, width, pitch }
    }

    /// **The same runs, each table row `width` bytes written of `pitch`** (a ring lane's rows, narrower than the host's
    /// and pitched at the lane's own stride on the card).
    pub(crate) fn of_row_bytes(&self, (width, pitch): (usize, usize)) -> Self {
        Self {
            runs: self.runs.clone(),
            width,
            pitch,
        }
    }

    /// The runs, `(first row, rows)` each.
    #[cfg(test)]
    pub(crate) fn runs(&self) -> &[(usize, usize)] {
        &self.runs
    }

    /// **The rows of a run the host writes** ([`CARD_FILL_BYTES`]): a run of `rows` rows is the host's whole up to them,
    /// and past them the card copies the rest.
    const fn written(&self, rows: usize) -> usize {
        let lead = CARD_FILL_BYTES.div_ceil(if self.width == 0 { 1 } else { self.width });
        if rows < lead { rows } else { lead }
    }

    /// **Builds the host's bytes of the upload into `into`** (cleared first): each run's table row, which `row_of(first
    /// row, bytes)` writes, `width` bytes, once for each of the run's rows the host writes.
    pub(crate) fn build(&self, into: &mut Vec<u8>, mut row_of: impl FnMut(usize, &mut [u8])) {
        into.clear();
        for &(first, rows) in &self.runs {
            let at = into.len();
            into.resize(at + self.width, 0);
            row_of(first, &mut into[at..]);
            for _ in 1..self.written(rows) {
                into.extend_from_within(at..at + self.width);
            }
        }
    }

    /// **The copies of the upload, in order**: the host's rows into the table, rows at consecutive table rows in one
    /// copy, then each run the card fills, from its first rows, every copy doubling the rows filled (rows `[b, b + n)`
    /// into `[b + n, b + n + c)`, `c` the lesser of `n` and the rows left): ten for 1,024 rows of 64 KiB or more, three
    /// for 1,024 rows of 516 bytes (128 from the host).
    pub(crate) fn copies(&self) -> Vec<TableCopy> {
        let mut copies = Vec::new();
        let mut fills = Vec::new();
        let mut host = 0;
        for &(first, rows) in &self.runs {
            let written = self.written(rows);
            match copies.last_mut() {
                Some(TableCopy::Put { at, rows: put, .. }) if *at + *put == first => {
                    *put += written
                }
                _ => copies.push(TableCopy::Put {
                    host,
                    at: first,
                    rows: written,
                }),
            }
            host += written;
            let mut filled = written;
            while filled < rows {
                let count = filled.min(rows - filled);
                fills.push(TableCopy::Fill {
                    from: first,
                    to: first + filled,
                    rows: count,
                });
                filled += count;
            }
        }
        copies.extend(fills);
        copies
    }

    /// **Uploads the table** whose host bytes [`Self::build`] made (`host`) into `table` behind what is queued on
    /// `stream`: the host's rows through `staging`, then the card's copies on `stream`, all before the launches queued
    /// after them. Whole rows are copied as one span a copy, narrower rows as pitched copies of their `width` bytes.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn upload(
        &self,
        host: &[u8],
        table: &DeviceBuffer,
        staging: &mut RowStaging,
        stream: &Stream,
    ) -> Result<(), DriverError> {
        let (width, pitch) = (self.width, self.pitch);
        // the bytes from a row's start to the end of the `rows`th row's written bytes
        let span = |rows: usize| (rows - 1) * pitch + width;
        for copy in self.copies() {
            match copy {
                TableCopy::Put {
                    host: from,
                    at,
                    rows,
                } => staging.put_rows(
                    table,
                    at * pitch,
                    &host[from * width..(from + rows) * width],
                    (width, pitch),
                    stream,
                )?,
                TableCopy::Fill { from, to, rows } => {
                    let source = table.view(from * pitch, span(rows))?;
                    let destination = table.view(to * pitch, span(rows))?;
                    if width == pitch {
                        source.copy_to_async(&destination, stream)?;
                    } else {
                        source.copy_rows_to_async(&destination, (width, rows, pitch), stream)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// **The table [`TableRuns::upload`] leaves on the card**, its copies made over host memory, every byte no copy writes
/// `0xA5`: what the host tests compare with a table built row by row.
#[cfg(test)]
pub(crate) fn table_on_the_card(runs: &TableRuns, host: &[u8], rows: usize) -> Vec<u8> {
    let (width, pitch) = (runs.width, runs.pitch);
    let mut table = vec![0xA5_u8; rows * pitch];
    for copy in runs.copies() {
        match copy {
            TableCopy::Put {
                host: from,
                at,
                rows,
            } => {
                for row in 0..rows {
                    let source = (from + row) * width;
                    table[(at + row) * pitch..][..width]
                        .copy_from_slice(&host[source..source + width]);
                }
            }
            TableCopy::Fill { from, to, rows } => {
                for row in 0..rows {
                    table.copy_within(
                        (from + row) * pitch..(from + row) * pitch + width,
                        (to + row) * pitch,
                    );
                }
            }
        }
    }
    table
}

/// **The table as the engines built it before runs**: every row its own copy of its table row, `row_of(row, bytes)`
/// over its first `width` bytes of `pitch`, every byte past them `0xA5`.
#[cfg(test)]
pub(crate) fn table_row_by_row(
    rows: usize,
    (width, pitch): (usize, usize),
    mut row_of: impl FnMut(usize, &mut [u8]),
) -> Vec<u8> {
    let mut table = vec![0xA5_u8; rows * pitch];
    for (row, bytes) in table.chunks_mut(pitch).enumerate() {
        row_of(row, &mut bytes[..width]);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A region holds a table row a lane and, past one lane, an origin a lane**, for every pass row and its padding row:
    /// one lane is the region it was (16 bytes of row arrays and a table row a pass row), three lanes add two table rows
    /// and three origins a row and a slack a lane, and a region past [`REGION_CAP`] is the cap. **Mutation.** Price one
    /// table row for several lanes, an origin for one lane, or no cap: this fails.
    #[test]
    fn a_region_holds_a_table_row_and_an_origin_a_lane() {
        let (rows, blocks) = (64, 129);
        assert_eq!(
            region_bytes(rows, blocks, 1),
            2 * rows * (16 + 4 * blocks) + ALIGN * 16
        );
        assert_eq!(
            region_bytes(rows, blocks, 3),
            2 * rows * (16 + 3 * 4 * blocks + 3 * 4) + 3 * ALIGN * 16
        );
        assert_eq!(region_bytes(512, 2049, 21), REGION_CAP);
    }

    /// Rows of `(seat, rows)` runs at consecutive positions from 100 a seat.
    fn seats(runs: &[(u32, usize)]) -> Vec<StepRow> {
        runs.iter()
            .flat_map(|&(slot, count)| {
                (0..count as u32).map(move |at| StepRow {
                    slot,
                    token: 7,
                    position: 100 + at,
                })
            })
            .collect()
    }

    /// **The table a pass's runs leave on the card is the row-by-row table, byte for byte**, for a prompt pass of one
    /// seat (1,024 rows), several seats' prompt runs, a decode pass (one row a seat: one upload, no card copy), a mixed
    /// pass, a seat whose rows a key cuts into two runs, whole table rows on both sides of [`CARD_FILL_BYTES`], and rows
    /// narrower than their pitch (a ring lane's 129 and 9 entries of a row of 16,401 and 8,193, and 100 entries of a row
    /// pitched at the 12B's ring stride of 129), every byte past a narrow row's width untouched. A row's bytes are its seat's and its key's (`row_of`), as an engine's are.
    ///
    /// **Mutations.** Join rows of two seats or two keys into one run, fill a run from a row past what is filled, put a
    /// later run's host row at the wrong offset, or build a run's host rows one more or one fewer than it puts: the tables
    /// differ.
    #[test]
    fn a_passs_table_runs_leave_the_row_by_row_table_on_the_card() {
        let passes: Vec<(&str, Vec<StepRow>)> = vec![
            ("one seat's prompt", seats(&[(3, 1024)])),
            (
                "four seats' prompts",
                seats(&[(0, 256), (5, 256), (2, 256), (9, 256)]),
            ),
            (
                "a decode pass",
                seats(&(0..128).map(|seat| (seat, 1)).collect::<Vec<_>>()),
            ),
            (
                "a mixed pass",
                seats(&[(4, 1), (1, 7), (6, 1), (2, 300), (0, 1)]),
            ),
            ("one row", seats(&[(11, 1)])),
        ];
        let shapes = [
            (4, 4),
            (4 * 2_177, 4 * 2_177),
            (4 * 8_193, 4 * 8_193),
            (4 * 32_769, 4 * 32_769),
            (4 * 129, 4 * 16_401),
            (4 * 9, 4 * 8_193),
            (4 * 100, 4 * 129),
        ];
        for (width, pitch) in shapes {
            for (name, rows) in &passes {
                // a key that cuts a seat's run at its 100th row: what a row's own cut would do
                let key = |row: usize| rows[row].position >= 200;
                let row_of = |row: usize, bytes: &mut [u8]| {
                    let (seat, cut) = (rows[row].slot as u8, u8::from(key(row)));
                    for (at, byte) in bytes.iter_mut().enumerate() {
                        *byte = seat.wrapping_mul(31) ^ cut.wrapping_mul(97) ^ (at as u8);
                    }
                };
                let runs = TableRuns::of(rows, (width, pitch), key);
                let mut host = Vec::new();
                runs.build(&mut host, row_of);
                assert!(
                    table_on_the_card(&runs, &host, rows.len())
                        == table_row_by_row(rows.len(), (width, pitch), row_of),
                    "{name} at {width} bytes a row of {pitch}"
                );
                // a row of 64 KiB or more is the host's once a run
                if width >= CARD_FILL_BYTES {
                    let host_rows = runs.runs().len();
                    assert_eq!(host.len(), host_rows * width, "{name}: one host row a run");
                }
            }
        }
    }

    /// **What the runs upload**: a 1,024-row prompt pass at 262,144 positions (16,401 entries a row) is one row from the
    /// host and ten card copies (1, 2, 4, ... 512 rows); a decode pass of 128 seats is one upload of 128 rows and no card
    /// copy; a run of 300 rows is cut by its key where it changes; a short table's rows are the host's (no card copy); at
    /// 131,072 positions (8,193 entries) the host writes a run's first two rows. **Mutation.** Copy a run's rows one at
    /// a time: 1,023 copies.
    #[test]
    fn a_prompt_pass_uploads_one_row_and_doubles_it_on_the_card() {
        let row_bytes = 4 * 16_401;
        let prompt = TableRuns::of(&seats(&[(3, 1024)]), (row_bytes, row_bytes), |_| ());
        let copies = prompt.copies();
        assert_eq!(
            copies[0],
            TableCopy::Put {
                host: 0,
                at: 0,
                rows: 1
            }
        );
        let fills: Vec<(usize, usize)> = copies[1..]
            .iter()
            .map(|copy| match copy {
                TableCopy::Fill { to, rows, .. } => (*to, *rows),
                TableCopy::Put { .. } => panic!("one put"),
            })
            .collect();
        assert_eq!(
            fills,
            (0..10).map(|k| (1 << k, 1 << k)).collect::<Vec<_>>(),
            "ten doubling copies"
        );
        let decode = TableRuns::of(
            &seats(&(0..128).map(|seat| (seat, 1)).collect::<Vec<_>>()),
            (row_bytes, row_bytes),
            |_| (),
        );
        assert_eq!(
            decode.copies(),
            [TableCopy::Put {
                host: 0,
                at: 0,
                rows: 128
            }],
            "a decode pass is today's one upload"
        );
        let two = seats(&[(1, 1), (2, 300), (3, 1)]);
        let cut = TableRuns::of(&two, (row_bytes, row_bytes), |row| two[row].position >= 200);
        assert_eq!(cut.runs(), [(0, 1), (1, 100), (101, 200), (301, 1)]);
        assert_eq!(
            cut.copies()[..3],
            [
                TableCopy::Put {
                    host: 0,
                    at: 0,
                    rows: 2
                },
                TableCopy::Put {
                    host: 2,
                    at: 101,
                    rows: 1
                },
                TableCopy::Put {
                    host: 3,
                    at: 301,
                    rows: 1
                },
            ],
            "a run the card fills breaks the host's rows into a second upload"
        );
        let short = TableRuns::of(&seats(&[(0, 16)]), (4 * 64, 4 * 64), |_| ());
        assert_eq!(
            short.copies(),
            [TableCopy::Put {
                host: 0,
                at: 0,
                rows: 16
            }],
            "15 rows of 256 bytes are the host's"
        );
        let half = 4 * 8_193;
        assert_eq!(
            TableRuns::of(&seats(&[(3, 1024)]), (half, half), |_| ()).copies()[0],
            TableCopy::Put {
                host: 0,
                at: 0,
                rows: 2
            },
            "two rows of 32,772 bytes carry 64 KiB"
        );
    }

    /// **A ring lane's narrow rows go up as a run's first 64 KiB of rows and the card's doubling copies**: a 1,024-row
    /// prompt pass of 129 entries a row (516 bytes of a 65,604-byte row) is 128 rows from the host and three card copies
    /// (128, 256 and 512 rows), where a row packed for each pass row was 1,024 rows from the host; a decode pass of 128
    /// seats is one upload of 128 rows; a 133-row prompt of 9 entries is the host's whole. **Mutation.** Take a run's
    /// host rows by the pitch instead of the width: one row and ten copies.
    #[test]
    fn a_ring_lanes_narrow_rows_go_up_as_a_lead_and_card_copies() {
        let (width, pitch) = (4 * 129, 4 * 16_401);
        let prompt = TableRuns::of(&seats(&[(3, 1024)]), (width, pitch), |_| ());
        assert_eq!(
            prompt.copies(),
            [
                TableCopy::Put {
                    host: 0,
                    at: 0,
                    rows: 128
                },
                TableCopy::Fill {
                    from: 0,
                    to: 128,
                    rows: 128
                },
                TableCopy::Fill {
                    from: 0,
                    to: 256,
                    rows: 256
                },
                TableCopy::Fill {
                    from: 0,
                    to: 512,
                    rows: 512
                },
            ]
        );
        let decode = TableRuns::of(
            &seats(&(0..128).map(|seat| (seat, 1)).collect::<Vec<_>>()),
            (width, pitch),
            |_| (),
        );
        assert_eq!(
            decode.copies(),
            [TableCopy::Put {
                host: 0,
                at: 0,
                rows: 128
            }]
        );
        let short = TableRuns::of(&seats(&[(5, 133)]), (4 * 9, 4 * 8_193), |_| ());
        assert_eq!(
            short.copies(),
            [TableCopy::Put {
                host: 0,
                at: 0,
                rows: 133
            }]
        );
        assert_eq!(
            prompt.of_row_bytes((4 * 16_401, 4 * 16_401)).copies().len(),
            11,
            "the same runs at a whole row's width: one row and ten copies"
        );
        assert_eq!(
            prompt.of_row_bytes((4 * 100, 4 * 129)),
            TableRuns::of(&seats(&[(3, 1024)]), (4 * 100, 4 * 129), |_| ()),
            "the same runs at a ring lane's own stride"
        );
    }

    /// **Uploads through the regions land in order, a region is reused only after its fence, and an upload past the
    /// region is made synchronously**: 64 epochs of two arrays each write different bytes; at every seventh the
    /// device holds that epoch's bytes.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn staged_uploads_land_in_order_and_a_region_is_not_rewritten_in_flight() {
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let mut staging = RowStaging::new(&card, 256).expect("staging");
        let small = card.alloc(64).expect("a buffer");
        let big = card.alloc(512).expect("a buffer");
        for epoch in 0..64_u8 {
            staging.begin(&stream).expect("a region");
            let a = vec![epoch; 64];
            let b = vec![epoch.wrapping_add(100); 512];
            staging
                .put(&small.view(0, 64).expect("a view"), &a, &stream)
                .expect("a staged upload");
            staging
                .put(&big.view(0, 512).expect("a view"), &b, &stream)
                .expect("a synchronous upload");
            staging.seal(&stream).expect("a fence");
            if epoch % 7 == 0 {
                stream.synchronize().expect("the stream");
                let mut back = vec![0_u8; 64];
                small.read(&mut back).expect("a read");
                assert_eq!(back, a, "epoch {epoch}");
                let mut back = vec![0_u8; 512];
                big.read(&mut back).expect("a read");
                assert_eq!(back, b, "epoch {epoch}");
            }
        }
    }

    /// **Packed rows land at their pitch and leave the rest of each row as it was**, through the region (one pitched copy)
    /// and past it (a row at a time): five rows of 12 bytes into rows 40 bytes apart over a buffer filled with `0xEE`.
    /// **Mutation run:** the copy made at the source's pitch (`dst_pitch: width`) puts the rows end to end and this fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn packed_rows_land_at_their_pitch_and_leave_the_rest_of_each_row() {
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let (width, pitch, rows) = (12, 40, 5);
        for region in [256, 32] {
            let mut staging = RowStaging::new(&card, region).expect("staging");
            let table = card.alloc(pitch * rows).expect("a buffer");
            table.write(&vec![0xEE; pitch * rows]).expect("the fill");
            let packed: Vec<u8> = (0..width * rows).map(|byte| byte as u8).collect();
            staging.begin(&stream).expect("a region");
            staging
                .put_rows(&table, 0, &packed, (width, pitch), &stream)
                .expect("the rows");
            staging.seal(&stream).expect("a fence");
            stream.synchronize().expect("the stream");
            let mut back = vec![0_u8; pitch * rows];
            table.read(&mut back).expect("a read");
            for (row, landed) in back.chunks_exact(pitch).enumerate() {
                assert_eq!(
                    &landed[..width],
                    &packed[row * width..(row + 1) * width],
                    "region {region}, row {row}"
                );
                assert!(
                    landed[width..].iter().all(|&byte| byte == 0xEE),
                    "region {region}, row {row}: the bytes past the width moved"
                );
            }
        }
    }

    /// **A pass's runs uploaded to the card leave the table [`table_on_the_card`] models**, byte for byte, every byte past
    /// a narrow row's width as it was: rows of 516 bytes at a pitch of 600 (a run's lead of 128 rows and pitched card
    /// copies), whole rows of 65,604 bytes (one row and whole-span copies) and rows of 36 bytes at a pitch of 65,604 (the
    /// host's whole), each through a region that holds the upload and one of 256 bytes (the synchronous road), over a
    /// table whose rows are filled each with a byte of its own, for one seat's 1,024-row prompt and a mixed pass of five
    /// seats: each row's first `width` bytes are the model's and the rest the row's own fill.
    /// **Mutation run:** the card copies made at a whole row (`copy_to_async` of the span) for narrow rows overwrite the
    /// bytes past the width and this fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn packed_rows_runs_land_as_the_host_models_them() {
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let passes = [
            seats(&[(3, 1024)]),
            seats(&[(4, 1), (1, 7), (6, 1), (2, 300), (0, 1)]),
        ];
        for (width, pitch) in [(516, 600), (65_604, 65_604), (36, 65_604)] {
            for region in [16 << 20, 256] {
                for rows in &passes {
                    let key = |row: usize| rows[row].position >= 200;
                    let row_of = |row: usize, bytes: &mut [u8]| {
                        let (seat, cut) = (rows[row].slot as u8, u8::from(key(row)));
                        for (at, byte) in bytes.iter_mut().enumerate() {
                            *byte = seat.wrapping_mul(31) ^ cut.wrapping_mul(97) ^ (at as u8);
                        }
                    };
                    let runs = TableRuns::of(rows, (width, pitch), key);
                    let mut host = Vec::new();
                    runs.build(&mut host, row_of);
                    let table = card.alloc(rows.len() * pitch).expect("a table");
                    let fill: Vec<u8> = (0..rows.len() * pitch)
                        .map(|at| (at / pitch) as u8 ^ 0x5A)
                        .collect();
                    table.write(&fill).expect("the fill");
                    let mut staging = RowStaging::new(&card, region).expect("staging");
                    staging.begin(&stream).expect("a region");
                    runs.upload(&host, &table, &mut staging, &stream)
                        .expect("the upload");
                    staging.seal(&stream).expect("a fence");
                    stream.synchronize().expect("the stream");
                    let mut back = vec![0_u8; rows.len() * pitch];
                    table.read(&mut back).expect("a read");
                    let model = table_on_the_card(&runs, &host, rows.len());
                    let mut expected = fill;
                    for (row, bytes) in expected.chunks_mut(pitch).enumerate() {
                        bytes[..width].copy_from_slice(&model[row * pitch..][..width]);
                    }
                    assert!(
                        back == expected,
                        "{} rows at {width} bytes of {pitch}, region {region}",
                        rows.len()
                    );
                }
            }
        }
    }
}
