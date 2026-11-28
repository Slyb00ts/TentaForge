// =============================================================================
// File: imrope.rs
// Description: The interleaved multi-section rotary positions (IMROPE) of a seat that holds image
//              rows (ADR-0065 §4, Amendment A, slice S4a-1): where each image run stands, the three
//              position ids `[t, row, col]` of its rows, and the shift every text row after a run
//              turns by, so the engines' one-position rotary roads keep serving text rows.
// Example: let ids = imrope_position_ids(&[ImageRun { first: 10, nx: 4, ny: 3 }], 23)?;
// =============================================================================

//! **What llama.cpp computes for the Qwen 3.8 language model** (evidence
//! `TF-P02-104/mmproj-qwen38-metadata.txt`, the IMROPE section): row `i` of an image run whose grid
//! is `nx` columns by `ny` rows, starting at rotary position `p0`, carries `t = p0`,
//! `row = p0 + i / nx`, `col = p0 + i % nx`; the whole run occupies `max(nx, ny)` rotary positions,
//! so the text after it continues from `p0 + max(nx, ny)`. A text row carries one value in all
//! three ids, which is why a text row turns exactly as the ordinary rotary turns it: at its
//! sequence index plus the **shift** of the runs before it, `Σ (max(nx, ny) − nx·ny)`, never
//! positive.
//!
//! **Two positions, kept apart.** A row's *sequence index* is where it stands in the seat: the cache
//! append, the attention's reach and the recurrent fold all keep it. Only the rotary reads the
//! shifted *rotary position*. With no image run every shift is zero and every value an engine
//! computes is the one it computed before this module existed.
//!
//! **A prompt pass that writes an image row** (slice S4a-2) turns every row through the IMROPE
//! rotary instead, each row at its three ids ([`pass_position_ids`]); its text rows carry one value
//! three times and turn as the one-position rotary turns them, so nothing about them changes.
//!
//! **Rules, not ownership**, as the rest of this crate: an engine keeps a [`SeatRope`] beside each
//! seat's folded positions and asks these functions; nothing here names a device.

use std::fmt;
use std::ops::Range;

use crate::pass::Pass;

/// **One image's rows in a seat's sequence**: the sequence index of its first row and its merged
/// token grid, `nx` columns by `ny` rows, written row-major (`rows = nx * ny`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRun {
    /// Sequence index of the run's first row.
    pub first: usize,
    /// Columns of the merged grid.
    pub nx: u32,
    /// Rows of the merged grid.
    pub ny: u32,
}

impl ImageRun {
    /// The rows the run holds in the sequence, `nx * ny` (a `u32` product always fits `u64`).
    #[must_use]
    pub const fn rows(&self) -> u64 {
        self.nx as u64 * self.ny as u64
    }

    /// The rotary positions the run occupies, `max(nx, ny)`.
    #[must_use]
    pub const fn span(&self) -> u64 {
        if self.nx > self.ny {
            self.nx as u64
        } else {
            self.ny as u64
        }
    }

    /// One past the run's last sequence index, or `None` where it overflows.
    #[must_use]
    pub fn end(&self) -> Option<usize> {
        usize::try_from(self.rows())
            .ok()
            .and_then(|rows| self.first.checked_add(rows))
    }

    /// The shift the run adds for every row after it: `max(nx, ny) − nx·ny`, never positive.
    #[must_use]
    pub const fn shift(&self) -> i64 {
        // span <= rows <= u32::MAX², both well inside i64
        self.span() as i64 - self.rows() as i64
    }

    /// Whether sequence index `index` is one of the run's rows. A run whose end overflows was
    /// refused at admission and is never held.
    fn holds(&self, index: usize) -> bool {
        index >= self.first && self.end().is_some_and(|end| index < end)
    }
}

/// **Why a seat's image runs, or a pass over them, are refused** — before anything is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageRunRefusal {
    /// A run of `index` in the list has a zero-wide or zero-high grid.
    EmptyGrid { index: usize },
    /// A run's rows or one of its position ids do not fit a 32-bit position id.
    OutOfRange { index: usize },
    /// A run starts before the end of the run before it (the runs are ascending and disjoint).
    Overlap { index: usize },
    /// A run starts below the positions the seat has already folded: those rows are written.
    BeforeFolded { index: usize, folded: usize },
    /// A truncation to `positions` would cut through a run, leaving part of an image.
    CutsRun { positions: usize },
    /// **A pass holds rows of an image run** and is not a prompt pass, whose rows the IMROPE rotary
    /// turns ([`pass_position_ids`], ADR-0065 slice S4a-2): a batched step writes generated tokens,
    /// never an image row. Refused by this name so nothing silently mis-rotates.
    ImropeKernelMissing { seat: usize, first: usize },
    /// One pass carries the same seat at two different rotary shifts.
    MixedShifts { seat: usize },
}

impl ImageRunRefusal {
    /// The refusal's stable name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::EmptyGrid { .. } => "image-run-empty-grid",
            Self::OutOfRange { .. } => "image-run-out-of-range",
            Self::Overlap { .. } => "image-run-overlap",
            Self::BeforeFolded { .. } => "image-run-before-folded",
            Self::CutsRun { .. } => "image-run-cut",
            Self::ImropeKernelMissing { .. } => "imrope-kernel-missing",
            Self::MixedShifts { .. } => "image-run-mixed-shifts",
        }
    }
}

impl fmt::Display for ImageRunRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.name();
        match self {
            Self::EmptyGrid { index } => write!(f, "{name}: image run {index} has an empty grid"),
            Self::OutOfRange { index } => write!(
                f,
                "{name}: image run {index} reaches past a 32-bit position id"
            ),
            Self::Overlap { index } => write!(
                f,
                "{name}: image run {index} starts before the run before it ends"
            ),
            Self::BeforeFolded { index, folded } => write!(
                f,
                "{name}: image run {index} starts below the {folded} positions the seat has folded"
            ),
            Self::CutsRun { positions } => write!(
                f,
                "{name}: a truncation to {positions} positions cuts through an image run"
            ),
            Self::ImropeKernelMissing { seat, first } => write!(
                f,
                "{name}: the pass holds rows of seat {seat}'s image run at {first}, which only a \
                 prompt pass turns through the IMROPE rotary"
            ),
            Self::MixedShifts { seat } => write!(
                f,
                "{name}: one pass carries seat {seat} at two rotary shifts"
            ),
        }
    }
}

impl std::error::Error for ImageRunRefusal {}

/// **The Qwen 3.8 language model's rotary sections** (`qwen35.rope.dimension_sections`, the fourth,
/// zero, dropped; evidence `TF-P02-104/mmproj-qwen38-metadata.txt`): eleven pairs of `t`, eleven of
/// `row` and ten of `column`, interleaved, which cover every one of the thirty-two pairs of a rotated
/// width of 64.
pub const IMROPE_SECTIONS: [u32; 3] = [11, 11, 10];

/// **The stream rotary pair `pair` turns at** under [`IMROPE_SECTIONS`]: 0 `t`, 1 `row`, 2 `col`
/// (llama.cpp's IMROPE sector rule): pair `j` takes stream `j % 3` while `j < 3 · sections[j % 3]`,
/// and `t` past it.
#[must_use]
pub const fn imrope_stream(pair: usize) -> usize {
    let [t, row, col] = IMROPE_SECTIONS;
    let (section, pairs) = match pair % 3 {
        0 => (0, t),
        1 => (1, row),
        _ => (2, col),
    };
    if pair < 3 * pairs as usize {
        section
    } else {
        0
    }
}

/// **The three position ids `[t, row, col]` of the row at sequence index `index`** of a seat whose
/// image runs are `runs` (ascending and disjoint, as [`SeatRope::extended`] admits them): its run's
/// `[p0, p0 + i / nx, p0 + i % nx]` for an image row, its rotary position three times for a text
/// row; `None` where an id would leave the `i32` range.
#[must_use]
pub fn row_position_ids(runs: &[ImageRun], index: usize) -> Option<[i32; 3]> {
    ids_at(runs, index)
}

/// The largest position id: an id is an `i32` in the batch layout llama.cpp and the kernel read.
const MAX_ID: usize = i32::MAX as usize;

/// **Admits `runs` after `before` (the end of the runs already held, or the folded positions,
/// whichever is later) and answers their summed shift.**
fn admit_runs(runs: &[ImageRun], folded: usize, after: usize) -> Result<i64, ImageRunRefusal> {
    let mut floor = after;
    let mut shift = 0_i64;
    for (index, run) in runs.iter().enumerate() {
        if run.nx == 0 || run.ny == 0 {
            return Err(ImageRunRefusal::EmptyGrid { index });
        }
        if run.first < folded {
            return Err(ImageRunRefusal::BeforeFolded { index, folded });
        }
        if run.first < floor {
            return Err(ImageRunRefusal::Overlap { index });
        }
        // every id of the run and of the text up to its end is at most its end, so an end inside
        // the id range keeps every id inside it, the shift included (|shift| <= end)
        let end = run
            .end()
            .filter(|end| *end <= MAX_ID)
            .ok_or(ImageRunRefusal::OutOfRange { index })?;
        floor = end;
        shift += run.shift();
    }
    Ok(shift)
}

/// **The shift of the runs wholly before sequence index `index`.**
fn shift_before(runs: &[ImageRun], index: usize) -> i64 {
    runs.iter()
        .filter(|run| run.end().is_some_and(|end| end <= index))
        .map(ImageRun::shift)
        .sum()
}

/// **`position + shift`**, the rotary position of a text row standing at `position`; `None` where
/// it would leave the `usize` range (never for runs this module admitted).
#[must_use]
pub fn shifted(position: usize, shift: i32) -> Option<usize> {
    isize::try_from(shift)
        .ok()
        .and_then(|shift| position.checked_add_signed(shift))
}

/// **The three position ids `[t, row, col]` of every row of a sequence of `seq_len` rows**, image
/// rows as the runs place them and text rows with one value in all three. The fourth id of the
/// model's layout (`z`) is zero for every row and read by no pair of the Qwen 3.8 sections, so it
/// is not answered.
///
/// # Errors
///
/// The refusal of the first run that is empty, overlaps, or reaches past a 32-bit id, and
/// [`ImageRunRefusal::OutOfRange`] (index `runs.len()`) for a sequence whose last index is not one.
pub fn imrope_position_ids(
    runs: &[ImageRun],
    seq_len: usize,
) -> Result<Vec<[i32; 3]>, ImageRunRefusal> {
    admit_runs(runs, 0, 0)?;
    if seq_len > MAX_ID {
        return Err(ImageRunRefusal::OutOfRange { index: runs.len() });
    }
    // admitted above: every id lies in 0..=end of its run or 0..seq_len, both inside i32
    (0..seq_len)
        .map(|index| ids_at(runs, index).ok_or(ImageRunRefusal::OutOfRange { index: runs.len() }))
        .collect()
}

/// **The three position ids of the row at sequence index `index`**: its run's `[p0, p0 + i / nx,
/// p0 + i % nx]` for an image row, its rotary position three times for a text row; `None` where
/// an id would leave the `i32` range. The runs are assumed admitted.
fn ids_at(runs: &[ImageRun], index: usize) -> Option<[i32; 3]> {
    let index = i64::try_from(index).ok()?;
    let id = match runs.iter().find(|run| run.holds(index as usize)) {
        Some(run) => {
            let p0 = run.first as i64 + shift_before(runs, run.first);
            let i = index - run.first as i64;
            let nx = i64::from(run.nx);
            [p0, p0 + i / nx, p0 + i % nx]
        }
        None => [index + shift_before(runs, index as usize); 3],
    };
    let [t, row, col] = id;
    Some([
        i32::try_from(t).ok()?,
        i32::try_from(row).ok()?,
        i32::try_from(col).ok()?,
    ])
}

/// **The three position ids of every row of a prompt pass that writes an image row** (ADR-0065
/// slice S4a-2): one `[t, row, col]` a row of the pass's `count` rows, its padding included, each
/// row at its own seat's sequence index ([`Pass::position`]) through that seat's runs — an image
/// row as its run places it, a text row before, between or after runs its rotary position three
/// times, which the IMROPE rotary turns exactly as the ordinary rotary turns that position.
///
/// `None` when no row the pass writes (its `real` rows, a packed pass's runs' real rows) is an image
/// row — then the pass keeps the one-position rotary through [`pass_rotary_shifts`] and every value
/// it computes is what it was before image runs existed — and for a batched step, whose rows are
/// generated tokens and never image rows ([`pass_rotary_shifts`] refuses one by name).
///
/// # Errors
///
/// [`ImageRunRefusal::OutOfRange`] for a row whose ids leave the `i32` range (none of admitted runs
/// within a 32-bit sequence).
pub fn pass_position_ids(
    pass: Pass<'_>,
    count: usize,
    real: usize,
    ropes: &[SeatRope],
) -> Result<Option<Vec<[i32; 3]>>, ImageRunRefusal> {
    if pass.steps().is_some() || ropes.iter().all(SeatRope::is_plain) {
        return Ok(None);
    }
    let writes_image = pass_spans(pass, real).into_iter().any(|(seat, rows)| {
        ropes.get(seat).is_some_and(|rope| {
            rope.runs
                .iter()
                .any(|run| run.first < rows.end && run.end().is_none_or(|end| end > rows.start))
        })
    });
    if !writes_image {
        return Ok(None);
    }
    (0..count)
        .map(|row| {
            let runs = ropes.get(pass.seat(row)).map_or(&[][..], SeatRope::runs);
            ids_at(runs, pass.position(row)).ok_or(ImageRunRefusal::OutOfRange { index: row })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// **The rotary position of the text row at sequence index `index`**: `index` plus the shift of
/// every run wholly before it. `None` for an index inside a run (an image row has three ids, see
/// [`imrope_position_ids`]) or past a 32-bit id. The runs are assumed admitted.
#[must_use]
pub fn rotary_position(runs: &[ImageRun], index: usize) -> Option<i32> {
    if runs.iter().any(|run| run.holds(index)) {
        return None;
    }
    let position = i64::try_from(index).ok()? + shift_before(runs, index);
    i32::try_from(position).ok()
}

/// **A seat's image runs and the shift they add up to**: what an engine keeps beside a seat's
/// folded positions. The default holds no run, and is what a seat cut to zero holds again.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeatRope {
    runs: Vec<ImageRun>,
    delta: i32,
}

impl SeatRope {
    /// The runs, ascending and disjoint.
    #[must_use]
    pub fn runs(&self) -> &[ImageRun] {
        &self.runs
    }

    /// The shift of every run held: what a text row after the last one turns by.
    #[must_use]
    pub const fn delta(&self) -> i32 {
        self.delta
    }

    /// Whether the seat holds no image run — every row a text row at its own sequence index.
    #[must_use]
    pub fn is_plain(&self) -> bool {
        self.runs.is_empty()
    }

    /// **This rope with `runs` appended**, each starting at or after `folded` (the positions the
    /// seat has already folded, which are written) and after every run held; the delta is derived
    /// here, never taken from the caller. `self` is unchanged either way.
    ///
    /// # Errors
    ///
    /// The refusal of the first run that is empty, overlaps, starts below `folded` or reaches
    /// past a 32-bit id.
    pub fn extended(&self, runs: &[ImageRun], folded: usize) -> Result<Self, ImageRunRefusal> {
        let after = self.runs.last().and_then(ImageRun::end).unwrap_or(0);
        let added = admit_runs(runs, folded, after)?;
        let delta = i32::try_from(i64::from(self.delta) + added).map_err(|_| {
            ImageRunRefusal::OutOfRange {
                index: runs.len().saturating_sub(1),
            }
        })?;
        let mut held = self.runs.clone();
        held.extend_from_slice(runs);
        Ok(Self { runs: held, delta })
    }

    /// **This rope cut to `positions`**: nothing for zero; otherwise the runs that end at or before
    /// it, the runs that start at or after it forgotten with the positions.
    ///
    /// # Errors
    ///
    /// [`ImageRunRefusal::CutsRun`] when a run starts below `positions` and ends past it: the rows
    /// before the cut keep their ids, and the text after them would turn from a run that is gone.
    pub fn truncated(&self, positions: usize) -> Result<Self, ImageRunRefusal> {
        if positions == 0 {
            return Ok(Self::default());
        }
        if self
            .runs
            .iter()
            .any(|run| run.first < positions && run.end().is_none_or(|end| end > positions))
        {
            return Err(ImageRunRefusal::CutsRun { positions });
        }
        let runs: Vec<ImageRun> = self
            .runs
            .iter()
            .copied()
            .filter(|run| run.first < positions)
            .collect();
        let delta = i32::try_from(runs.iter().map(ImageRun::shift).sum::<i64>())
            .map_err(|_| ImageRunRefusal::CutsRun { positions })?;
        Ok(Self { runs, delta })
    }

    /// **The rotary shift of the text rows `rows` of this seat**: the shift of the runs before
    /// them.
    ///
    /// # Errors
    ///
    /// [`ImageRunRefusal::ImropeKernelMissing`] (for `seat`) when any of the rows is an image row.
    pub fn rotary_shift(&self, seat: usize, rows: Range<usize>) -> Result<i32, ImageRunRefusal> {
        if let Some(run) = self
            .runs
            .iter()
            .find(|run| run.first < rows.end && run.end().is_none_or(|end| end > rows.start))
        {
            return Err(ImageRunRefusal::ImropeKernelMissing {
                seat,
                first: run.first,
            });
        }
        i32::try_from(shift_before(&self.runs, rows.start))
            .map_err(|_| ImageRunRefusal::OutOfRange { index: 0 })
    }
}

/// **The rows of each seat a pass writes**: a packed pass's runs over their real rows, a batched
/// step's rows one each, a sequence over its `real` rows — the rows [`crate::pass::pass_folds`]
/// folds, as ranges.
fn pass_spans(pass: Pass<'_>, real: usize) -> Vec<(usize, Range<usize>)> {
    if let Some(runs) = pass.runs() {
        return runs
            .iter()
            .map(|run| (run.seat, run.first..run.first + run.real))
            .collect();
    }
    match pass.steps() {
        Some(rows) => (0..rows)
            .map(|row| (pass.seat(row), pass.position(row)..pass.position(row) + 1))
            .collect(),
        None => vec![(pass.seat(0), pass.position(0)..pass.position(0) + real)],
    }
}

/// **The rotary shift of every seat a pass carries**, one entry a seat of `ropes`, or `None` when
/// every shift is zero — then the pass turns every row at its sequence index, exactly as before
/// image runs existed, and the engine computes nothing new.
///
/// # Errors
///
/// [`ImageRunRefusal::ImropeKernelMissing`] when the pass writes an image row (a prompt pass that
/// does takes [`pass_position_ids`] instead), [`ImageRunRefusal::MixedShifts`] when one seat appears at two shifts, and
/// [`ImageRunRefusal::OutOfRange`] for a row whose shifted position would fall below zero (none of
/// admitted runs). Every row's shifted position is therefore at least zero.
pub fn pass_rotary_shifts(
    pass: Pass<'_>,
    real: usize,
    ropes: &[SeatRope],
) -> Result<Option<Vec<i32>>, ImageRunRefusal> {
    if ropes.iter().all(SeatRope::is_plain) {
        return Ok(None);
    }
    let mut shifts: Vec<Option<i32>> = vec![None; ropes.len()];
    for (seat, rows) in pass_spans(pass, real) {
        let (Some(rope), Some(slot)) = (ropes.get(seat), shifts.get_mut(seat)) else {
            continue;
        };
        let start = rows.start;
        let shift = rope.rotary_shift(seat, rows)?;
        // never for admitted runs (a text row after a run stands at least its span past the run's
        // `p0`); checked so an engine may take every row's shifted position as given
        if shifted(start, shift).is_none() {
            return Err(ImageRunRefusal::OutOfRange { index: 0 });
        }
        match slot {
            Some(held) if *held != shift => return Err(ImageRunRefusal::MixedShifts { seat }),
            _ => *slot = Some(shift),
        }
    }
    if shifts.iter().all(|shift| shift.unwrap_or(0) == 0) {
        return Ok(None);
    }
    Ok(Some(
        shifts.into_iter().map(|shift| shift.unwrap_or(0)).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::PromptRun;

    const RUN: ImageRun = ImageRun {
        first: 10,
        nx: 4,
        ny: 3,
    };

    /// **The hand-checked example of the design**: a 4x3 run at sequence index 10 (rows 10..21).
    /// The literals are written out, not recomputed by the formula.
    #[test]
    fn a_run_places_its_rows_as_llama_cpp_does() {
        let ids = imrope_position_ids(&[RUN], 23).expect("one run");
        assert_eq!(ids[9], [9, 9, 9], "text before the run is plain");
        assert_eq!(ids[10], [10, 10, 10], "i = 0");
        assert_eq!(ids[11], [10, 10, 11], "i = 1: the next column");
        assert_eq!(ids[13], [10, 10, 13], "i = 3: the last column of row 0");
        assert_eq!(ids[14], [10, 11, 10], "i = 4: row 1, column 0");
        assert_eq!(ids[21], [10, 12, 13], "i = 11: the last row and column");
        assert_eq!(ids[22], [14, 14, 14], "text after: p0 + max(nx, ny)");
        assert_eq!(rotary_position(&[RUN], 22), Some(14));
        let rope = SeatRope::default().extended(&[RUN], 0).expect("admitted");
        assert_eq!(rope.delta(), -8);
    }

    /// **A second run turns from where the first left the text**: its `p0` is its sequence index
    /// plus the first run's shift, and the text after it carries both shifts.
    #[test]
    fn a_second_run_starts_after_the_first_ones_shift() {
        // text 22..29 (rotary 14..21), then a 2x5 run at 30 (rotary p0 = 22), 10 rows 30..39
        let second = ImageRun {
            first: 30,
            nx: 2,
            ny: 5,
        };
        let ids = imrope_position_ids(&[RUN, second], 41).expect("two runs");
        assert_eq!(ids[29], [21, 21, 21]);
        assert_eq!(ids[30], [22, 22, 22]);
        assert_eq!(ids[31], [22, 22, 23]);
        assert_eq!(ids[32], [22, 23, 22]);
        assert_eq!(ids[39], [22, 26, 23]);
        // span 5, rows 10: shift -5, after -8: -13
        assert_eq!(ids[40], [27, 27, 27]);
        let rope = SeatRope::default()
            .extended(&[RUN], 0)
            .and_then(|rope| rope.extended(&[second], 22))
            .expect("appended after the first");
        assert_eq!(rope.delta(), -13);
        assert_eq!(rope.runs(), &[RUN, second]);
    }

    /// **Rows of chunks around a run**: text rows before it turn at their own index, any range
    /// that touches the run is refused by name, and text rows after it — in the run's last chunk or
    /// in a later one — turn by its shift.
    #[test]
    fn chunks_around_a_run_take_its_shift_or_are_refused() {
        let rope = SeatRope::default().extended(&[RUN], 0).expect("admitted");
        assert_eq!(
            rope.rotary_shift(3, 0..10),
            Ok(0),
            "a chunk ending at the run"
        );
        for rows in [0..11, 9..12, 21..22, 12..30, 10..22] {
            assert_eq!(
                rope.rotary_shift(3, rows.clone()),
                Err(ImageRunRefusal::ImropeKernelMissing { seat: 3, first: 10 }),
                "{rows:?} holds image rows"
            );
        }
        assert_eq!(
            rope.rotary_shift(3, 22..64),
            Ok(-8),
            "a chunk after the run"
        );
        assert_eq!(rotary_position(&[RUN], 9), Some(9));
        assert_eq!(
            rotary_position(&[RUN], 15),
            None,
            "an image row has three ids"
        );
        assert_eq!(rotary_position(&[RUN], 100), Some(92));
        assert_eq!(shifted(100, -8), Some(92));
        assert_eq!(shifted(3, -8), None);
        assert_eq!(
            ImageRunRefusal::ImropeKernelMissing { seat: 3, first: 10 }.name(),
            "imrope-kernel-missing"
        );
    }

    /// **Runs that are not ascending, disjoint, non-empty, after the folded positions and inside a
    /// 32-bit id are refused, and nothing changes.**
    #[test]
    fn invalid_runs_are_refused_by_name() {
        let plain = SeatRope::default();
        let run = |first, nx, ny| ImageRun { first, nx, ny };
        assert_eq!(
            plain.extended(&[run(0, 0, 3)], 0),
            Err(ImageRunRefusal::EmptyGrid { index: 0 })
        );
        assert_eq!(
            plain.extended(&[run(0, 2, 2), run(3, 1, 1)], 0),
            Err(ImageRunRefusal::Overlap { index: 1 })
        );
        assert_eq!(
            plain.extended(&[run(5, 1, 1), run(2, 1, 1)], 0),
            Err(ImageRunRefusal::Overlap { index: 1 })
        );
        assert_eq!(
            plain.extended(&[run(5, 2, 2)], 6),
            Err(ImageRunRefusal::BeforeFolded {
                index: 0,
                folded: 6
            })
        );
        assert_eq!(
            plain.extended(&[run(MAX_ID - 3, 2, 2)], 0),
            Err(ImageRunRefusal::OutOfRange { index: 0 })
        );
        assert!(plain.extended(&[run(MAX_ID - 4, 2, 2)], 0).is_ok());
        assert_eq!(
            plain.extended(&[run(usize::MAX, u32::MAX, u32::MAX)], 0),
            Err(ImageRunRefusal::OutOfRange { index: 0 })
        );
        let held = plain.extended(&[RUN], 0).expect("admitted");
        assert_eq!(
            held.extended(&[run(20, 1, 1)], 0),
            Err(ImageRunRefusal::Overlap { index: 0 }),
            "a new run overlapping a held one"
        );
        assert_eq!(
            imrope_position_ids(&[run(2, 2, 2), run(4, 1, 1)], 8),
            Err(ImageRunRefusal::Overlap { index: 1 })
        );
        assert!(plain.is_plain());
    }

    /// **A truncation keeps the runs before it, forgets the runs after it and refuses to cut one.**
    #[test]
    fn a_truncation_keeps_whole_runs_only() {
        let later = ImageRun {
            first: 40,
            nx: 3,
            ny: 3,
        };
        let rope = SeatRope::default()
            .extended(&[RUN, later], 0)
            .expect("two runs");
        assert_eq!(rope.truncated(0), Ok(SeatRope::default()));
        let cut = rope.truncated(30).expect("between the runs");
        assert_eq!((cut.runs(), cut.delta()), (&[RUN][..], -8));
        assert_eq!(
            rope.truncated(40).expect("at the second run").runs(),
            &[RUN]
        );
        assert_eq!(rope.truncated(22).expect("at the first's end").delta(), -8);
        assert_eq!(
            rope.truncated(10).expect("at the first's start"),
            SeatRope::default()
        );
        assert_eq!(
            rope.truncated(15),
            Err(ImageRunRefusal::CutsRun { positions: 15 })
        );
        assert_eq!(rope.truncated(100), Ok(rope.clone()));
    }

    /// **The shifts of a pass**: none at all while every seat is plain or every shift is zero,
    /// each carried seat's shift otherwise, and a pass writing an image row refused.
    #[test]
    fn a_pass_answers_each_seats_shift() {
        let image = SeatRope::default().extended(&[RUN], 0).expect("admitted");
        let ropes = vec![SeatRope::default(), image.clone(), SeatRope::default()];
        let plain = vec![SeatRope::default(); 3];
        let steps = Pass::Steps {
            positions: &[40, 30],
            seats: &[0, 1],
        };
        assert_eq!(pass_rotary_shifts(steps, 2, &plain), Ok(None));
        assert_eq!(
            pass_rotary_shifts(steps, 2, &ropes),
            Ok(Some(vec![0, -8, 0]))
        );
        // a square-ish run of no shift (1x1) changes no value
        let square = vec![
            SeatRope::default()
                .extended(
                    &[ImageRun {
                        first: 4,
                        nx: 1,
                        ny: 1,
                    }],
                    0,
                )
                .expect("admitted"),
        ];
        assert_eq!(
            pass_rotary_shifts(Pass::Sequence { first: 8, seat: 0 }, 4, &square),
            Ok(None)
        );
        let refused = Pass::Steps {
            positions: &[40, 15],
            seats: &[0, 1],
        };
        assert_eq!(
            pass_rotary_shifts(refused, 2, &ropes),
            Err(ImageRunRefusal::ImropeKernelMissing { seat: 1, first: 10 })
        );
        // a sequence's real rows only: padding past them is not a written row
        assert_eq!(
            pass_rotary_shifts(Pass::Sequence { first: 0, seat: 1 }, 10, &ropes),
            Ok(None)
        );
        assert!(pass_rotary_shifts(Pass::Sequence { first: 0, seat: 1 }, 11, &ropes).is_err());
        assert_eq!(
            pass_rotary_shifts(Pass::Sequence { first: 22, seat: 1 }, 64, &ropes),
            Ok(Some(vec![0, -8, 0]))
        );
        let runs = [
            PromptRun {
                seat: 1,
                first: 22,
                start: 0,
                width: 16,
                real: 16,
            },
            PromptRun {
                seat: 2,
                first: 0,
                start: 16,
                width: 16,
                real: 5,
            },
        ];
        assert_eq!(
            pass_rotary_shifts(Pass::Prompts { runs: &runs }, 32, &ropes),
            Ok(Some(vec![0, -8, 0]))
        );
        // one seat at two shifts in one pass (rows on both sides of a 2x2 run, none inside it)
        let two = vec![
            SeatRope::default()
                .extended(
                    &[ImageRun {
                        first: 2,
                        nx: 2,
                        ny: 2,
                    }],
                    0,
                )
                .expect("admitted"),
        ];
        assert_eq!(
            pass_rotary_shifts(
                Pass::Steps {
                    positions: &[1, 6],
                    seats: &[0, 0],
                },
                2,
                &two,
            ),
            Err(ImageRunRefusal::MixedShifts { seat: 0 })
        );
    }

    /// **A prompt pass writing image rows answers every row's three ids**: text before the run,
    /// the run as llama.cpp places it, text after it at the run's shift, padding continuing — and
    /// every other pass answers none, so it keeps the one-position rotary. The literals are the
    /// hand-checked example's, not recomputed by the formula.
    #[test]
    fn a_prompt_pass_over_an_image_answers_every_rows_ids() {
        let image = SeatRope::default().extended(&[RUN], 0).expect("admitted");
        let ropes = vec![SeatRope::default(), image];
        // rows 8..24 of seat 1: 8, 9 text, 10..21 the run, 22, 23 text; two padding rows after
        let ids = pass_position_ids(Pass::Sequence { first: 8, seat: 1 }, 18, 16, &ropes)
            .expect("in range")
            .expect("the pass writes image rows");
        assert_eq!(
            ids.len(),
            18,
            "a row of ids for every row, padding included"
        );
        assert_eq!(ids[0], [8, 8, 8]);
        assert_eq!(ids[1], [9, 9, 9]);
        assert_eq!(ids[2], [10, 10, 10], "the run's first row");
        assert_eq!(ids[3], [10, 10, 11]);
        assert_eq!(ids[6], [10, 11, 10]);
        assert_eq!(ids[13], [10, 12, 13], "the run's last row");
        assert_eq!(ids[14], [14, 14, 14], "text after the run, at its shift");
        assert_eq!(ids[15], [15, 15, 15]);
        assert_eq!(ids[17], [17, 17, 17], "padding continues as text");
        // a pass whose written rows hold no image row keeps the shifts' road
        assert_eq!(
            pass_position_ids(Pass::Sequence { first: 0, seat: 1 }, 16, 10, &ropes),
            Ok(None),
            "the run's rows are padding here"
        );
        assert_eq!(
            pass_position_ids(Pass::Sequence { first: 22, seat: 1 }, 16, 16, &ropes),
            Ok(None),
            "text after the run turns by its shift"
        );
        assert_eq!(
            pass_position_ids(Pass::Sequence { first: 0, seat: 0 }, 32, 32, &ropes),
            Ok(None),
            "a plain seat"
        );
        // a batched step never takes the table: the shifts refuse its image row by name
        let steps = Pass::Steps {
            positions: &[15],
            seats: &[1],
        };
        assert_eq!(pass_position_ids(steps, 1, 1, &ropes), Ok(None));
        assert_eq!(
            pass_rotary_shifts(steps, 1, &ropes),
            Err(ImageRunRefusal::ImropeKernelMissing { seat: 1, first: 10 })
        );
        // a packed pass: a plain seat's run beside the image seat's, each at its own positions
        let runs = [
            PromptRun {
                seat: 0,
                first: 100,
                start: 0,
                width: 4,
                real: 3,
            },
            PromptRun {
                seat: 1,
                first: 20,
                start: 4,
                width: 4,
                real: 4,
            },
        ];
        let packed = pass_position_ids(Pass::Prompts { runs: &runs }, 8, 7, &ropes)
            .expect("in range")
            .expect("the second run writes image rows");
        assert_eq!(
            packed,
            vec![
                [100, 100, 100],
                [101, 101, 101],
                [102, 102, 102],
                [103, 103, 103],
                [10, 12, 12],
                [10, 12, 13],
                [14, 14, 14],
                [15, 15, 15],
            ]
        );
    }
}
