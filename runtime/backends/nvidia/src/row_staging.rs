// =============================================================================
// File: row_staging.rs
// Description: Two pinned staging regions a step's row uploads go through, so the uploads are stream-ordered copies
//              that return at once while the step before still runs; a region is not written again while a copy it
//              feeds is queued. A pass's block-table rows go up one a run of rows that read one table row
//              (`TableRuns`), the card copying each into the rest of its run.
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
//! **A pass's block-table rows** go up one a run of rows that read the same table ([`TableRuns`]): a prompt pass of
//! 1,024 rows of one seat uploads that seat's table row once and the card copies it into the other 1,023 rows, doubling
//! the filled rows a copy, before the launches. The table the launches read is the same bytes, row for row.

use std::sync::Arc;

use crate::driver::{Card, DeviceBuffer, DeviceView, DriverError, Event, PinnedBuffer, Stream};
use crate::engine::StepRow;

/// Bytes a staged upload is aligned to inside a region.
const ALIGN: usize = 16;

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
/// most [`REGION_CAP`]; a larger upload goes synchronously.
pub(crate) fn region_bytes(max_rows: usize, max_blocks: usize) -> usize {
    let rows = max_rows.min(crate::engine::PASS_LOGIT_ROWS);
    let per_row = 16 + 4 * max_blocks;
    rows.saturating_mul(2)
        .saturating_mul(per_row)
        .saturating_add(ALIGN * 16)
        .min(REGION_CAP)
}

/// The most bytes one pinned region holds.
const REGION_CAP: usize = 16 << 20;

/// **The rows past a run's first are copied on the card where they carry at least these bytes**; below it the host
/// writes them, as it wrote every row before: a few rows of a short table cost the host less than the card copies' calls.
const CARD_FILL_BYTES: usize = 64 << 10;

/// **A pass's rows cut into runs that read one block-table row**: consecutive rows of one seat whose table bytes are the
/// same (`(first row, rows)` each, in row order, covering every row), each table row `row_bytes` long. The host builds a
/// run's table row once ([`Self::build`]); [`Self::upload`] writes it at the run's first row and the card copies it into
/// the run's other rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TableRuns {
    runs: Vec<(usize, usize)>,
    row_bytes: usize,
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
    /// The runs of `rows`: a row joins the run before it where it is of the same seat and `key` of its index equals the
    /// key of the row before it. `key` must name everything a row's table bytes depend on besides its seat.
    pub(crate) fn of<K: PartialEq>(
        rows: &[StepRow],
        row_bytes: usize,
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
        Self { runs, row_bytes }
    }

    /// The runs, `(first row, rows)` each.
    #[cfg(test)]
    pub(crate) fn runs(&self) -> &[(usize, usize)] {
        &self.runs
    }

    /// Whether the card copies a run of `rows` rows past its first ([`CARD_FILL_BYTES`]).
    const fn card_fills(&self, rows: usize) -> bool {
        rows > 1 && (rows - 1) * self.row_bytes >= CARD_FILL_BYTES
    }

    /// **Builds the host's bytes of the upload into `into`** (cleared first): each run's table row, which `row_of(first
    /// row, bytes)` writes whole, once where the card fills the run's other rows and once a row where the host does.
    pub(crate) fn build(&self, into: &mut Vec<u8>, mut row_of: impl FnMut(usize, &mut [u8])) {
        into.clear();
        for &(first, rows) in &self.runs {
            let at = into.len();
            into.resize(at + self.row_bytes, 0);
            row_of(first, &mut into[at..]);
            if !self.card_fills(rows) {
                for _ in 1..rows {
                    into.extend_from_within(at..at + self.row_bytes);
                }
            }
        }
    }

    /// **The copies of the upload, in order**: the host's rows into the table, rows at consecutive table rows in one
    /// copy, then each run the card fills, from its first row, every copy doubling the rows filled (rows `[b, b + n)`
    /// into `[b + n, b + n + c)`, `c` the lesser of `n` and the rows left), about ten for 1,024 rows.
    pub(crate) fn copies(&self) -> Vec<TableCopy> {
        let mut copies = Vec::new();
        let mut fills = Vec::new();
        let mut host = 0;
        for &(first, rows) in &self.runs {
            let written = if self.card_fills(rows) { 1 } else { rows };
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
    /// after them.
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
        let bytes = |rows: usize| rows * self.row_bytes;
        for copy in self.copies() {
            match copy {
                TableCopy::Put {
                    host: from,
                    at,
                    rows,
                } => staging.put(
                    &table.view(bytes(at), bytes(rows))?,
                    &host[bytes(from)..bytes(from + rows)],
                    stream,
                )?,
                TableCopy::Fill { from, to, rows } => table
                    .view(bytes(from), bytes(rows))?
                    .copy_to_async(&table.view(bytes(to), bytes(rows))?, stream)?,
            }
        }
        Ok(())
    }
}

/// **The table [`TableRuns::upload`] leaves on the card**, its copies made over host memory: what the host tests compare
/// with a table built row by row.
#[cfg(test)]
pub(crate) fn table_on_the_card(runs: &TableRuns, host: &[u8], rows: usize) -> Vec<u8> {
    let bytes = |count: usize| count * runs.row_bytes;
    let mut table = vec![0xA5_u8; bytes(rows)];
    for copy in runs.copies() {
        match copy {
            TableCopy::Put {
                host: from,
                at,
                rows,
            } => table[bytes(at)..bytes(at + rows)]
                .copy_from_slice(&host[bytes(from)..bytes(from + rows)]),
            TableCopy::Fill { from, to, rows } => {
                table.copy_within(bytes(from)..bytes(from + rows), bytes(to));
            }
        }
    }
    table
}

/// **The table as the engines built it before runs**: every row its own copy of its table row, `row_of(row, bytes)`.
#[cfg(test)]
pub(crate) fn table_row_by_row(
    rows: usize,
    row_bytes: usize,
    mut row_of: impl FnMut(usize, &mut [u8]),
) -> Vec<u8> {
    let mut table = vec![0_u8; rows * row_bytes];
    for (row, bytes) in table.chunks_mut(row_bytes).enumerate() {
        row_of(row, bytes);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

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
    /// pass, a seat whose rows a key cuts into two runs, and table rows on both sides of [`CARD_FILL_BYTES`]. A row's
    /// bytes are its seat's and its key's (`row_of`), as an engine's are.
    ///
    /// **Mutations.** Join rows of two seats or two keys into one run, fill a run from a row past what is filled, or put
    /// a later run's host row at the wrong offset: the tables differ.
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
        for row_bytes in [4, 4 * 2_177, 4 * 8_193, 4 * 32_769] {
            for (name, rows) in &passes {
                // a key that cuts a seat's run at its 100th row: what a row's own cut would do
                let key = |row: usize| rows[row].position >= 200;
                let row_of = |row: usize, bytes: &mut [u8]| {
                    let (seat, cut) = (rows[row].slot as u8, u8::from(key(row)));
                    for (at, byte) in bytes.iter_mut().enumerate() {
                        *byte = seat.wrapping_mul(31) ^ cut.wrapping_mul(97) ^ (at as u8);
                    }
                };
                let runs = TableRuns::of(rows, row_bytes, key);
                let mut host = Vec::new();
                runs.build(&mut host, row_of);
                assert_eq!(
                    table_on_the_card(&runs, &host, rows.len()),
                    table_row_by_row(rows.len(), row_bytes, row_of),
                    "{name} at {row_bytes} bytes a row"
                );
                // at 131,072 positions every run of these passes past one row is the card's
                if row_bytes >= 4 * 8_193 {
                    let host_rows = runs.runs().len();
                    assert_eq!(
                        host.len(),
                        host_rows * row_bytes,
                        "{name}: one host row a run"
                    );
                }
            }
        }
    }

    /// **What the runs upload**: a 1,024-row prompt pass at 131,072 positions (8,193 entries a row) is one row from the
    /// host and ten card copies (1, 2, 4, ... 512 rows); a decode pass of 128 seats is one upload of 128 rows and no card
    /// copy; a run of 300 rows is cut by its key where it changes; a short table's rows are the host's (no card copy).
    /// **Mutation.** Copy a run's rows one at a time: 1,023 copies.
    #[test]
    fn a_prompt_pass_uploads_one_row_and_doubles_it_on_the_card() {
        let row_bytes = 4 * 8_193;
        let prompt = TableRuns::of(&seats(&[(3, 1024)]), row_bytes, |_| ());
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
            row_bytes,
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
        let cut = TableRuns::of(&two, row_bytes, |row| two[row].position >= 200);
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
        let short = TableRuns::of(&seats(&[(0, 16)]), 4 * 64, |_| ());
        assert_eq!(
            short.copies(),
            [TableCopy::Put {
                host: 0,
                at: 0,
                rows: 16
            }],
            "15 rows of 256 bytes are the host's"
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
}
