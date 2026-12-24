// =============================================================================
// File: image_runs.rs
// Description: The host-layer rules of image input on a text model (ADR-0065 §4, ADR-0013 attach_tower amendment): which
//              prompt rows are image pads and which tower row each takes, the consumed count, the position ids of every
//              row, and the refusals. A pass is planned from a seat's state without touching it; the state is committed
//              once the pass has run.
// Example: let plan = plan_pass(&links, &state, &rows, hidden, false)?; engine.set_pass_images(plan.pass)?;
// =============================================================================

//! **Runs.** A prompt's pads form one run a window, in window order. Row `g` of the tower seat's region (all windows laid
//! end to end) is taken by the `g`-th pad of the seat, so the consumed count `c` is also the next row to take. A run
//! opens at its first pad with the window's merged grid `(nx, ny)` and holds `nx * ny` pads, which may arrive over
//! several prefill calls; a token that is not a pad inside an open run, a pad with no window left, and a run that
//! would start while another is open are `rows-mismatch`. A decode word on a seat whose windows are not all consumed is
//! `rows-unconsumed`. A seat that holds an image run turns its rotary at the ids [`ids_at`] gives; a seat that holds
//! none is untouched, and a pass of such seats hands the engine nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::engine::{PassImages, StepRow};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use tenta_schedule::imrope::{ImageRun, SeatRope};

/// Where a tower's rows are read from: the windows a seat's region holds (merged grid `(columns, rows)` each, in call
/// order; one line of all its rows where the tower writes break rows) and a range of its rows, as half-precision bits or as
/// the card's address of each.
pub(crate) trait RowSource: Send + Sync {
    fn windows(&self, slot: usize) -> NvidiaResult<Vec<(u32, u32)>>;
    fn rows(&self, slot: usize, first: usize, count: usize) -> NvidiaResult<Vec<u16>>;
    fn places(&self, slot: usize, first: usize, count: usize) -> NvidiaResult<Vec<u64>>;
    /// The ordinal of the card whose memory the rows lie in. It stands for as long as the source does.
    fn card(&self) -> Option<u32>;
}

/// An image row of a prompt call that the text model reads where the tower left it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlacedRow {
    pub(crate) slot: u32,
    pub(crate) position: u32,
    /// The card's address of its values.
    pub(crate) at: u64,
}

/// The tower attached to a text model: its rows, the pad token, and the rows each seat has consumed (shared with the
/// tower, which takes no window after the first row is consumed).
#[derive(Clone)]
pub(crate) struct ImageLink {
    pub(crate) source: Arc<dyn RowSource>,
    pub(crate) pad: u32,
    pub(crate) consumed: Arc<Vec<AtomicUsize>>,
    /// Whether the text model reads the rows where they lie ([`PlacedRow`]). Every row stands at its own position then, an
    /// image's among them.
    pub(crate) placed: bool,
}

/// What a seat has taken of its tower seat.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SeatImages {
    pub(crate) rope: SeatRope,
    /// Rows consumed: the next tower row a pad takes.
    pub(crate) consumed: usize,
    /// Pads still to come in the open run; zero when no run is open.
    pub(crate) open: usize,
}

/// A seat of the pass being planned: its number, its state as the plan moves it, and its tower seat's windows.
type PlannedSeat = (usize, SeatImages, Vec<(u32, u32)>);

fn mismatch(why: &'static str) -> NvidiaRefusal {
    NvidiaRefusal::InvalidCall(why)
}

/// The three position ids of the row at sequence index `index`: `[p0, p0 + i / nx, p0 + i % nx]` inside a run, else its
/// rotary position (`index` plus the shift of every run wholly before it) three times.
pub(crate) fn ids_at(runs: &[ImageRun], index: usize) -> Option<[u32; 3]> {
    let before = |limit: usize| -> i64 {
        runs.iter()
            .filter(|run| run.end().is_some_and(|end| end <= limit))
            .map(ImageRun::shift)
            .sum()
    };
    let (ids, row_in_run) = match runs
        .iter()
        .find(|run| index >= run.first && run.end().is_some_and(|end| index < end))
    {
        Some(run) => {
            let p0 = run.first as i64 + before(run.first);
            let i = (index - run.first) as i64;
            let nx = i64::from(run.nx);
            ([p0, p0 + i / nx, p0 + i % nx], true)
        }
        None => ([index as i64 + before(index); 3], false),
    };
    let _ = row_in_run;
    let narrow = |v: i64| u32::try_from(v).ok();
    Some([narrow(ids[0])?, narrow(ids[1])?, narrow(ids[2])?])
}

/// What a planned pass changes once it has run.
pub(crate) struct PassPlan {
    /// What the engine is handed; `None` when no seat of the pass holds a run or a pad.
    pub(crate) pass: Option<PassImages>,
    /// What it is handed instead where it reads the rows in place, in the order of the pass's rows.
    pub(crate) placed: Vec<PlacedRow>,
    /// The state each named seat holds after the pass.
    pub(crate) after: Vec<(usize, SeatImages)>,
}

/// **Plans a pass** of `rows` (grouped by seat, consecutive positions a seat): the position ids of every row, the pads
/// and the tower row each takes, and each seat's state afterwards. `decode` is a decode word (a pad is a plain token, and a
/// seat that has not consumed its windows takes no step); `hidden` is the width of a row.
///
/// # Errors
/// `rows-mismatch` for a pad with no window left, a token inside an open run that is not a pad, a pad in a chunk of one token; `rows-unconsumed` for a decode on a seat with windows left.
pub(crate) fn plan_pass(
    link: &ImageLink,
    held: &[SeatImages],
    rows: &[StepRow],
    hidden: usize,
    decode: bool,
    fetch: bool,
) -> NvidiaResult<PassPlan> {
    let mut seats: Vec<usize> = Vec::new();
    for row in rows {
        let seat = row.slot as usize;
        if !seats.contains(&seat) {
            seats.push(seat);
        }
    }
    let mut state: Vec<PlannedSeat> = Vec::with_capacity(seats.len());
    for &seat in &seats {
        let current = held.get(seat).cloned().unwrap_or_default();
        state.push((seat, current, link.source.windows(seat)?));
    }
    // a pad in a decode word is a drafted token (prompt lookup copies pads out of the prompt): it takes the pad's own
    // embedding like any text token, and a verify pass discards every row from the first draft the model would not pick
    let substitutes = |row: &StepRow| row.token == link.pad && !decode;
    let any_pad = rows.iter().any(substitutes);
    if any_pad && rows.len() == 1 {
        return Err(mismatch(
            "rows-mismatch: an image pad in a chunk of one token",
        ));
    }
    let mut rope = Vec::with_capacity(rows.len());
    let mut map = vec![u32::MAX; rows.len()];
    let mut taken: Vec<(usize, usize, usize, usize)> = Vec::new(); // seat, first row, count, offset in `image`
    let mut wanted = 0usize;
    for (at, row) in rows.iter().enumerate() {
        let seat = row.slot as usize;
        let Some((_, mine, windows)) = state.iter_mut().find(|(s, ..)| *s == seat) else {
            return Err(mismatch("rows-mismatch: a row of an unplanned seat"));
        };
        if substitutes(row) {
            if mine.open == 0 {
                let k = mine.rope.runs().len();
                let Some(&(nx, ny)) = windows.get(k) else {
                    return Err(mismatch("rows-mismatch: an image pad with no window left"));
                };
                let run = ImageRun {
                    first: row.position as usize,
                    nx,
                    ny,
                };
                mine.rope = mine
                    .rope
                    .extended(&[run], row.position as usize)
                    .map_err(|_| mismatch("rows-mismatch: an image run the seat cannot hold"))?;
                mine.open = run.rows() as usize;
            }
            let first_of_seat = taken.iter().rposition(|t| t.0 == seat);
            match first_of_seat {
                Some(t) if taken[t].1 + taken[t].2 == mine.consumed => taken[t].2 += 1,
                _ => taken.push((seat, mine.consumed, 1, wanted)),
            }
            map[at] = u32::try_from(wanted).map_err(|_| NvidiaRefusal::TooLarge)?;
            wanted += 1;
            mine.consumed += 1;
            mine.open -= 1;
        } else if mine.open > 0 {
            return Err(mismatch(
                "rows-mismatch: a token inside the rows of an image run",
            ));
        }
        let ids = ids_at(mine.rope.runs(), row.position as usize)
            .ok_or_else(|| mismatch("rows-mismatch: a position past the ids a run can hold"))?;
        rope.push(ids);
    }
    if decode {
        for (seat, mine, windows) in &state {
            let total: usize = windows.iter().map(|(x, y)| (*x * *y) as usize).sum();
            // windows the tower has given back (the host drops them once the last pad is read) leave nothing to consume
            let unconsumed = !windows.is_empty()
                && (mine.rope.runs().len() != windows.len() || mine.consumed != total);
            if mine.open > 0 || unconsumed {
                let _ = seat;
                return Err(mismatch(
                    "rows-unconsumed: the seat has image rows its prompt did not consume",
                ));
            }
        }
    }
    let after: Vec<(usize, SeatImages)> = state.into_iter().map(|(s, st, _)| (s, st)).collect();
    let touched = any_pad || after.iter().any(|(_, st)| !st.rope.is_plain());
    if !touched || !fetch {
        return Ok(PassPlan {
            pass: None,
            placed: Vec::new(),
            after,
        });
    }
    if link.placed {
        let mut places = Vec::with_capacity(wanted);
        for (seat, first, count, _) in &taken {
            places.extend(link.source.places(*seat, *first, *count)?);
        }
        if places.len() != wanted {
            return Err(mismatch("rows-mismatch: the tower seat holds fewer rows"));
        }
        let pads = rows.iter().filter(|row| substitutes(row));
        let placed = pads.zip(places).map(|(row, at)| PlacedRow {
            slot: row.slot,
            position: row.position,
            at,
        });
        return Ok(PassPlan {
            pass: None,
            placed: placed.collect(),
            after,
        });
    }
    let mut image = vec![0u16; 0];
    image.reserve(wanted * hidden);
    for (seat, first, count, _) in &taken {
        let fetched = link.source.rows(*seat, *first, *count)?;
        if fetched.len() != count * hidden {
            return Err(mismatch("rows-mismatch: the tower seat holds fewer rows"));
        }
        image.extend_from_slice(&fetched);
    }
    Ok(PassPlan {
        pass: Some(PassImages {
            rope,
            rows: image,
            map,
        }),
        placed: Vec::new(),
        after,
    })
}

/// Publishes a seat's consumed count where the tower reads it.
pub(crate) fn publish_consumed(link: &ImageLink, seat: usize, consumed: usize) {
    if let Some(count) = link.consumed.get(seat) {
        count.store(consumed, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_schedule::imrope::imrope_position_ids;

    struct Rows {
        windows: Vec<(u32, u32)>,
        hidden: usize,
    }

    impl RowSource for Rows {
        fn windows(&self, _slot: usize) -> NvidiaResult<Vec<(u32, u32)>> {
            Ok(self.windows.clone())
        }

        fn rows(&self, _slot: usize, first: usize, count: usize) -> NvidiaResult<Vec<u16>> {
            // row g is all g + 1 as a marker
            Ok((first..first + count)
                .flat_map(|g| std::iter::repeat_n(g as u16 + 1, self.hidden))
                .collect())
        }

        fn places(&self, _slot: usize, first: usize, count: usize) -> NvidiaResult<Vec<u64>> {
            Ok((first..first + count)
                .map(|g| 0x1000 + 4 * g as u64)
                .collect())
        }

        fn card(&self) -> Option<u32> {
            None
        }
    }

    const PAD: u32 = 7;

    fn link(windows: &[(u32, u32)]) -> ImageLink {
        ImageLink {
            source: Arc::new(Rows {
                windows: windows.to_vec(),
                hidden: 2,
            }),
            pad: PAD,
            consumed: Arc::new(vec![AtomicUsize::new(0)]),
            placed: false,
        }
    }

    fn rows_of(tokens: &[u32], first: u32) -> Vec<StepRow> {
        tokens
            .iter()
            .zip(first..)
            .map(|(token, position)| StepRow {
                slot: 0,
                token: *token,
                position,
            })
            .collect()
    }

    /// **The ids of a prompt are the shared rules' ids**: text before, a 3 x 2 run, text between, a 2 x 2 run and text after.
    #[test]
    fn the_ids_are_the_shared_rules() {
        let runs = [
            ImageRun {
                first: 2,
                nx: 3,
                ny: 2,
            },
            ImageRun {
                first: 10,
                nx: 2,
                ny: 2,
            },
        ];
        let expected = imrope_position_ids(&runs, 16).expect("ids");
        for (index, want) in expected.iter().enumerate() {
            let got = ids_at(&runs, index).expect("ids");
            assert_eq!(got.map(|v| v as i32), *want, "row {index}");
        }
    }

    /// **A prompt with an image plans its rows, ids and consumption**, across two prefill calls.
    #[test]
    fn a_run_may_cross_calls_and_text_after_it_is_shifted() {
        let link = link(&[(3, 2)]);
        let mut held = vec![SeatImages::default()];
        // text, text, six pads (cut after three), the rest, an end marker and a text token
        let first = rows_of(&[1, 2, PAD, PAD, PAD], 0);
        let plan = plan_pass(&link, &held, &first, 2, false, true).expect("planned");
        let pass = plan.pass.expect("images");
        assert_eq!(pass.map, vec![u32::MAX, u32::MAX, 0, 1, 2]);
        assert_eq!(pass.rows, vec![1, 1, 2, 2, 3, 3]);
        assert_eq!(pass.rope[2], [2, 2, 2]);
        assert_eq!(pass.rope[3], [2, 2, 3]);
        assert_eq!(pass.rope[4], [2, 2, 4]);
        held[0] = plan.after.into_iter().next().expect("seat").1;
        assert_eq!((held[0].consumed, held[0].open), (3, 3));
        let second = rows_of(&[PAD, PAD, PAD, 8, 9], 5);
        let plan = plan_pass(&link, &held, &second, 2, false, true).expect("planned");
        let pass = plan.pass.expect("images");
        assert_eq!(pass.rows, vec![4, 4, 5, 5, 6, 6]);
        assert_eq!(pass.rope[0], [2, 3, 2]);
        assert_eq!(pass.rope[2], [2, 3, 4]);
        // the text after the run continues from 2 + max(3, 2) = 5 while its sequence index is 8
        assert_eq!(pass.rope[3], [5, 5, 5]);
        assert_eq!(pass.rope[4], [6, 6, 6]);
        held[0] = plan.after.into_iter().next().expect("seat").1;
        assert_eq!((held[0].consumed, held[0].open), (6, 0));
        // a decode step now turns at the shifted position
        let step = rows_of(&[4], 10);
        let plan = plan_pass(&link, &held, &step, 2, true, true).expect("planned");
        assert_eq!(plan.pass.expect("shifted").rope, vec![[7, 7, 7]]);
    }

    /// **A row that is read in place is named by its seat, its position and where it lies**, over calls of several seats and a
    /// run that crosses two of them, and a decode row behind it names nothing: it stands at its own position.
    #[test]
    fn a_row_read_in_place_is_named_where_it_lies() {
        let link = ImageLink {
            placed: true,
            ..link(&[(5, 1), (2, 1)])
        };
        let held = vec![SeatImages::default(); 2];
        let of = |slot: u32, tokens: &[u32], first: u32| {
            let mut rows = rows_of(tokens, first);
            rows.iter_mut().for_each(|row| row.slot = slot);
            rows
        };
        let mut call = of(0, &[1, PAD, PAD, PAD], 0);
        call.extend(of(1, &[1, 2, PAD, PAD, PAD, PAD, PAD, 3, PAD, PAD, 4], 0));
        let plan = plan_pass(&link, &held, &call, 2, false, true).expect("planned");
        assert!(plan.pass.is_none());
        let named: Vec<_> = plan
            .placed
            .iter()
            .map(|row| (row.slot, row.position, (row.at - 0x1000) / 4))
            .collect();
        let second = [(2, 0), (3, 1), (4, 2), (5, 3), (6, 4), (8, 5), (9, 6)];
        let mut expected = vec![(0, 1, 0), (0, 2, 1), (0, 3, 2)];
        expected.extend(second.map(|(position, row)| (1, position, row)));
        assert_eq!(named, expected);
        // the first seat's run goes on in the next call
        let mut held = held;
        for (seat, state) in plan.after {
            held[seat] = state;
        }
        assert_eq!((held[0].open, held[1].open), (2, 0));
        let on = plan_pass(&link, &held, &of(0, &[PAD, PAD, 9], 4), 2, false, true).expect("on");
        let named: Vec<_> = on.placed.iter().map(|row| (row.position, row.at)).collect();
        assert_eq!(named, [(4, 0x100c), (5, 0x1010)]);
        let step = plan_pass(&link, &held, &of(1, &[7], 11), 2, true, true).expect("a decode row");
        assert!(step.pass.is_none() && step.placed.is_empty());
    }

    /// **The region may be given back once the last pad is read**: the seat goes on decoding at its shifted positions with
    /// the tower holding no window (the host drops the region right after the prefill), while a seat whose run is still open
    /// is refused.
    #[test]
    fn a_region_given_back_after_the_last_pad_leaves_the_seat_decoding() {
        let held = vec![SeatImages::default()];
        let with = link(&[(2, 2)]);
        let prompt = rows_of(&[1, PAD, PAD, PAD, PAD, 9], 0);
        let plan = plan_pass(&with, &held, &prompt, 2, false, true).expect("planned");
        let held = vec![plan.after.into_iter().next().expect("seat").1];
        let given_back = link(&[]);
        let plan = plan_pass(&given_back, &held, &rows_of(&[4], 6), 2, true, true)
            .expect("a decode with the tower's windows given back");
        // 1 + 2 positions of the run, then the text: sequence index 6 turns at 6 + (2 - 4)
        assert_eq!(plan.pass.expect("shifted").rope, vec![[4, 4, 4]]);
        // a drafted pad (prompt lookup copies them out of the prompt) is a plain token of the verify run, not a substitution
        let drafted = plan_pass(
            &given_back,
            &held,
            &rows_of(&[4, PAD, PAD], 6),
            2,
            true,
            true,
        )
        .expect("a verify run that drafts pads")
        .pass
        .expect("shifted");
        assert!(drafted.rows.is_empty() && drafted.map.iter().all(|m| *m == u32::MAX));
        assert_eq!(drafted.rope, vec![[4, 4, 4], [5, 5, 5], [6, 6, 6]]);
        // a drafted pad inside an open run, or beside windows not yet consumed, is still refused by name
        let mut inside = held.clone();
        inside[0].open = 1;
        let refused = plan_pass(&given_back, &inside, &rows_of(&[PAD], 6), 2, true, true)
            .err()
            .expect("refused");
        assert!(format!("{refused:?}").contains("inside the rows"));
        let two_windows = link(&[(2, 2), (2, 2)]);
        let refused = plan_pass(&two_windows, &held, &rows_of(&[PAD], 6), 2, true, true)
            .err()
            .expect("refused");
        assert!(format!("{refused:?}").contains("rows-unconsumed"));
        // a seat with no windows plans nothing
        let none = link(&[]);
        let plain = vec![SeatImages::default()];
        assert!(
            plan_pass(&none, &plain, &rows_of(&[PAD, PAD], 0), 2, true, true)
                .expect("plain")
                .pass
                .is_none()
        );
        // the same seat cut inside its run is refused
        let mut open = held;
        open[0].open = 1;
        assert!(plan_pass(&given_back, &open, &rows_of(&[4], 6), 2, true, true).is_err());
    }

    /// **The refusals**: a pad with no window, text inside a run, a pad in a chunk of one, a decode with windows left.
    #[test]
    fn the_refusals_are_named() {
        let held = vec![SeatImages::default()];
        let none = link(&[]);
        assert!(plan_pass(&none, &held, &rows_of(&[1, PAD], 0), 2, false, true).is_err());
        let one = link(&[(2, 1)]);
        assert!(plan_pass(&one, &held, &rows_of(&[PAD, 1, PAD], 0), 2, false, true).is_err());
        assert!(plan_pass(&one, &held, &rows_of(&[PAD], 0), 2, false, true).is_err());
        assert!(plan_pass(&one, &held, &rows_of(&[PAD], 0), 2, true, true).is_err());
        let unconsumed = plan_pass(&one, &held, &rows_of(&[1], 0), 2, true, true)
            .err()
            .expect("refused");
        assert!(format!("{unconsumed:?}").contains("rows-unconsumed"));
        // a seat with no windows takes ordinary steps and plans nothing
        assert!(
            plan_pass(&none, &held, &rows_of(&[1], 0), 2, true, true)
                .expect("plain")
                .pass
                .is_none()
        );
    }
}
