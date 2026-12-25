// =============================================================================
// File: image_rows.rs
// Description: The substitution rule of a text model's image rows (ABI 38 `attach_tower`, ADR-0065
//              §4, the embedding-rows amendment §3), shared by every backend: which of a prompt
//              call's tokens take which rows of the paired tower seat's region, the image runs a
//              call opens, the consumed count a text seat keeps between calls, and every refusal —
//              decided before any work, so a refused call has no effect. Moved out of the AMD
//              plugin (TF-P02-104 slice 4) so the CPU backend reads the same rule.
// Example: let plan = plan_call(&tokens, QWEN35_IMAGE_PAD_TOKEN, first, held, &windows)?;
// =============================================================================

//! **One run per window, in window order.** The tower seat appends windows end to end; window `k`
//! leaves `nx · ny` rows. A text seat's prompt meets each window as one run of consecutive
//! `image_embedding_token` pads, run `k` exactly window `k`'s rows long, the runs separated by other
//! tokens. A run may cross prefill calls: the text seat keeps its **consumed count** `c` and whether
//! the last token it took was a pad ([`ImageCursor`]), and each call is admitted whole against them:
//!
//! 1. the pads of a call form consecutive runs separated by other tokens, each the rest of its
//!    window's rows;
//! 2. a call that starts while a run is open (`c` strictly inside a window) starts with a pad;
//! 3. a call holds no more pads than rows are left;
//! 4. once every row is consumed, a pad is refused;
//! 5. a call may end inside a run only on a pad (anything else breaks the run, rule 1).
//!
//! A refusal is `speech-rows-mismatch` (`INVALID` by name) and leaves `c` as it was. The `r`-th pad
//! met takes row `c + r`; its run's sequence index is the position of the run's first pad, and the
//! run's grid `(nx, ny)` is its window's, which is what the text engine's IMROPE rotary turns the
//! run's rows by. A step word (decode, batched, verify) on a seat whose `c` is not the rows held,
//! while the tower seat holds rows, is refused `speech-rows-unconsumed`: a decode over a prompt that
//! lacks its image would answer about an image it never saw.
//!
//! **Rules, not ownership.** Nothing here reads a card or a region; a backend reads the rows a plan
//! names and its engine copies them.

use crate::imrope::ImageRun;

/// **`<|image_pad|>`, the image placeholder of the Qwen 3.5 family (architecture `qwen35`: Qwen 3.5,
/// 3.6 and 3.8)**: the token a prompt writes once per image row (`rows` pads between
/// `<|vision_start|>` 248053 and `<|vision_end|>` 248054). Read from the vocabularies of
/// `qwen38-27b-Q4_K_M.gguf`, `qwen38-27b-mxfp4-w4a4.gguf`, `qwen36-27b-Q4_K_M.gguf` and
/// `Qwen3.5-4B-Q4_K_M.gguf` (248,320 entries each; not 151655, which is the Qwen 2.5/3-VL
/// vocabulary's id). **The host must cross-check it against its own tokenizer** before it writes a
/// prompt with image runs: this is the backend's profile constant, not the tokenizer's answer.
pub const QWEN35_IMAGE_PAD_TOKEN: u32 = 248_056;

/// **`[IMG]`, the image placeholder of NemoChonk Nano** (tekken's id 10): a prompt writes it once a
/// row its tower leaves, the break rows among them, and `[IMG_END]` (13) after the last. As above,
/// the host checks both against its own tokenizer.
pub const NEMOCHONK_IMAGE_PAD_TOKEN: u32 = 10;

/// **One window's merged grid as the tower seat appended it**: `nx` columns by `ny` rows, half the
/// patch grid's sides (the 2 x 2 spatial merge); one line of all its rows where the tower writes
/// break rows ([`Self::with_breaks`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowGrid {
    pub nx: u32,
    pub ny: u32,
}

impl WindowGrid {
    /// The merged grid of a window of `grid_width x grid_height` patches.
    #[must_use]
    pub const fn of_patches(grid_width: u16, grid_height: u16) -> Self {
        Self {
            nx: grid_width as u32 / 2,
            ny: grid_height as u32 / 2,
        }
    }

    /// **The window of a tower that writes a break row between its merged rows** (NemoChonk Nano's):
    /// `nx · ny + ny − 1` rows, as one line. Its text model gives every row the next position and has
    /// no image rotary, so no reader asks where in the grid a row stood.
    #[must_use]
    pub const fn with_breaks(grid_width: u16, grid_height: u16) -> Self {
        let Self { nx, ny } = Self::of_patches(grid_width, grid_height);
        Self {
            nx: (nx * ny + ny).saturating_sub(1),
            ny: 1,
        }
    }

    /// The rows the window leaves, `nx · ny`.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.nx as usize * self.ny as usize
    }
}

/// **What a tower takes of a window and lets one seat hold**, the same rule on every backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowBounds {
    /// The most patches of one window.
    pub patches: usize,
    /// The most patches along a side, where the model's own metadata names one. A tower without one takes a picture as long as
    /// its patches allow.
    pub side: Option<usize>,
    /// The most rows a seat holds over all its windows, **never fewer than the pool that every seat draws from**: the host
    /// promises a request the rows of all its pictures out of that pool before the first is read, so a smaller bound would
    /// refuse what was promised.
    pub seat_rows: usize,
    /// Whether the tower writes a break row between its merged rows ([`WindowGrid::with_breaks`]).
    pub breaks: bool,
}

/// Why a tower does not take a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageWindowRefusal {
    /// A side that is zero or odd: the merge takes 2 x 2 patches.
    Uneven { across: u16, down: u16 },
    /// More patches than a window holds, or a side past the model's.
    PastTheWindow {
        across: u16,
        down: u16,
        bounds: WindowBounds,
    },
    /// More rows than a seat holds, with those it has.
    PastTheSeat {
        held: usize,
        added: usize,
        seat_rows: usize,
    },
}

impl std::fmt::Display for ImageWindowRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uneven { across, down } => {
                write!(f, "a {across} x {down} grid: both sides are even")
            }
            Self::PastTheWindow {
                across,
                down,
                bounds: WindowBounds { patches, side, .. },
            } => {
                write!(
                    f,
                    "image-window-past-the-working-set: a {across} x {down} grid; a window holds at most {patches} patches"
                )?;
                side.map_or(Ok(()), |side| write!(f, ", {side} along a side"))
            }
            Self::PastTheSeat {
                held,
                added,
                seat_rows,
            } => write!(
                f,
                "image-rows-past-the-region: {held} rows held and {added} more exceed the {seat_rows} a seat holds"
            ),
        }
    }
}

impl WindowBounds {
    /// The merged grid that a window of `across x down` patches leaves.
    #[must_use]
    pub const fn grid(&self, (across, down): (u16, u16)) -> WindowGrid {
        if self.breaks {
            WindowGrid::with_breaks(across, down)
        } else {
            WindowGrid::of_patches(across, down)
        }
    }

    /// **The rows a window of `across x down` patches adds to a seat that holds `held` rows.** Asked before any work.
    ///
    /// # Errors
    /// The bound the window passes.
    pub fn admit(
        &self,
        (across, down): (u16, u16),
        held: usize,
    ) -> Result<usize, ImageWindowRefusal> {
        let even = |side: u16| side > 0 && side.is_multiple_of(2);
        if !even(across) || !even(down) {
            return Err(ImageWindowRefusal::Uneven { across, down });
        }
        let longest = usize::from(across.max(down));
        if usize::from(across) * usize::from(down) > self.patches
            || self.side.is_some_and(|side| longest > side)
        {
            return Err(ImageWindowRefusal::PastTheWindow {
                across,
                down,
                bounds: *self,
            });
        }
        let added = self.grid((across, down)).rows();
        if held + added > self.seat_rows {
            return Err(ImageWindowRefusal::PastTheSeat {
                held,
                added,
                seat_rows: self.seat_rows,
            });
        }
        Ok(added)
    }
}

/// **The rows a request's pictures leave and the rows of the whole pool, where they are more than it holds**: the shortfall
/// `reserve_seat` answers for pictures that never fit. A seat's table promises no more than its own window, so it is asked before
/// the table: the window past the end of the table would be refused in the middle of the request.
#[must_use]
pub const fn past_the_pool(rows: usize, pool: usize) -> Option<(usize, usize)> {
    if rows > pool {
        Some((rows, pool))
    } else {
        None
    }
}

/// **The rows of a tower that makes room for a seat as its pictures come**, promised out of the pool that the host planned.
#[derive(Clone, Debug)]
pub struct PromisedRows {
    rows: usize,
    promised: Vec<usize>,
}

impl PromisedRows {
    /// A pool of `rows` rows that `seats` seats draw from.
    #[must_use]
    pub fn of(rows: usize, seats: usize) -> Self {
        Self {
            rows,
            promised: vec![0; seats],
        }
    }

    /// **Promises `seat` the `rows` rows of all its pictures**, in place of what it was promised before, zero giving that back.
    /// Answers the rows wanted and the rows there are, with nothing changed, where the other seats' promises leave fewer.
    pub fn promise(&mut self, seat: usize, rows: usize) -> Option<(usize, usize)> {
        let others = (self.promised.iter().enumerate())
            .filter(|(other, _)| *other != seat)
            .map(|(_, promised)| promised)
            .sum();
        let short = past_the_pool(rows, self.rows)
            .or_else(|| past_the_pool(rows, self.rows.saturating_sub(others)));
        if short.is_none()
            && let Some(promised) = self.promised.get_mut(seat)
        {
            *promised = rows;
        }
        short
    }

    /// The rows `seat` is promised.
    #[must_use]
    pub fn promised(&self, seat: usize) -> usize {
        self.promised.get(seat).copied().unwrap_or(0)
    }
}

/// **What a text seat has taken of its paired tower seat's rows**: the consumed count and whether
/// the last prompt token it took was a pad (two runs never touch: a run that ended exactly at a
/// call's end is not continued by the next call's first pad). The default is a seat that took none,
/// which is what a truncation to zero or a release leaves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageCursor {
    pub consumed: usize,
    pub after_pad: bool,
}

/// **One stretch of a call's consecutive pads**: the call offset of its first pad, the region row it
/// takes and the rows it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowSegment {
    pub offset: usize,
    pub row: usize,
    pub count: usize,
}

/// **What one admitted prompt call does with image rows**: the stretches of pads and the rows they
/// take, the runs whose first pad is in this call (to be appended to the seat's runs before the
/// pass is built), and the seat's state after the call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallPlan {
    pub segments: Vec<RowSegment>,
    pub runs: Vec<ImageRun>,
    pub after: ImageCursor,
}

impl CallPlan {
    /// The rows the call substitutes.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.segments.iter().map(|segment| segment.count).sum()
    }
}

/// **Why a call or a step was refused**, by name, before any work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowsRefusal {
    /// `speech-rows-mismatch`: the call's pads do not form the runs the tower seat's windows expect.
    Mismatch(String),
    /// `speech-rows-unconsumed`: a step on a seat whose prompt has not consumed every row.
    Unconsumed { consumed: usize, rows: usize },
}

impl RowsRefusal {
    /// The refusal's stable name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Mismatch(_) => "speech-rows-mismatch",
            Self::Unconsumed { .. } => "speech-rows-unconsumed",
        }
    }
}

impl std::fmt::Display for RowsRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mismatch(why) => write!(f, "{}: {why}", self.name()),
            Self::Unconsumed { consumed, rows } => write!(
                f,
                "{}: the seat's prompt consumed {consumed} of the {rows} image rows its tower seat \
                 holds",
                self.name()
            ),
        }
    }
}

fn mismatch(why: String) -> RowsRefusal {
    RowsRefusal::Mismatch(why)
}

/// The window row `row` lies in, as `(index, first row, end, grid)`; `None` at or past the last
/// row.
fn window_of(windows: &[WindowGrid], row: usize) -> Option<(usize, usize, usize, WindowGrid)> {
    let mut start = 0_usize;
    for (index, window) in windows.iter().enumerate() {
        let end = start + window.rows();
        if row < end {
            return Some((index, start, end, *window));
        }
        start = end;
    }
    None
}

/// Whether consumed count `c` stands strictly inside a window: a run is open.
fn inside_a_run(windows: &[WindowGrid], c: usize) -> Option<(usize, usize, usize)> {
    window_of(windows, c)
        .filter(|(_, start, _, _)| *start < c)
        .map(|(index, start, end, _)| (index, start, end))
}

/// **Admits one prompt call of `tokens`, its first at sequence index `first`, on a seat that holds
/// `held` of a tower seat whose windows are `windows`**, and answers what it does (the five rules
/// of the module doc). A call with no pad on a seat with no open run is the empty plan with `held`
/// unchanged but for `after_pad`.
///
/// # Errors
/// [`RowsRefusal::Mismatch`] naming the first rule broken; nothing is changed by a refusal.
pub fn plan_call(
    tokens: &[u32],
    pad: u32,
    first: usize,
    held: ImageCursor,
    windows: &[WindowGrid],
) -> Result<CallPlan, RowsRefusal> {
    let total: usize = windows.iter().map(WindowGrid::rows).sum();
    let mut c = held.consumed;
    let mut after_pad = held.after_pad;
    // rule 2: a call that starts inside an open run starts with a pad
    if let Some((index, start, end)) = inside_a_run(windows, c)
        && tokens.first() != Some(&pad)
    {
        return Err(mismatch(format!(
            "image run {index} stands at row {} of its {}: the call starts with another token",
            c - start,
            end - start
        )));
    }
    let mut plan = CallPlan::default();
    for (offset, token) in tokens.iter().enumerate() {
        if *token == pad {
            // rules 3 and 4: no pad past the rows held (none held: every pad is refused)
            let Some((index, start, _, grid)) = window_of(windows, c) else {
                return Err(mismatch(format!(
                    "a pad at call offset {offset} with no image row left: the seat consumed \
                     {c} of {total}"
                )));
            };
            if c == start {
                // a run opens here: never right after the run before it
                if after_pad {
                    return Err(mismatch(format!(
                        "image run {index} begins at call offset {offset} with no token after \
                         the run before it: the run before it would be longer than its window"
                    )));
                }
                plan.runs.push(ImageRun {
                    first: first + offset,
                    nx: grid.nx,
                    ny: grid.ny,
                });
            }
            match plan.segments.last_mut() {
                Some(segment) if segment.offset + segment.count == offset => segment.count += 1,
                _ => plan.segments.push(RowSegment {
                    offset,
                    row: c,
                    count: 1,
                }),
            }
            c += 1;
            after_pad = true;
        } else {
            // rules 1 and 5: another token inside an open run breaks it
            if let Some((index, start, end)) = inside_a_run(windows, c) {
                return Err(mismatch(format!(
                    "image run {index} is broken at call offset {offset} after {} of its {} rows",
                    c - start,
                    end - start
                )));
            }
            after_pad = false;
        }
    }
    plan.after = ImageCursor {
        consumed: c,
        after_pad,
    };
    Ok(plan)
}

/// **Admits a step word on a seat that holds `held` of a tower seat whose windows hold `rows`**:
/// refused while the tower seat holds rows the seat's prompt has not consumed.
///
/// # Errors
/// [`RowsRefusal::Unconsumed`].
pub fn admit_step(held: ImageCursor, rows: usize) -> Result<(), RowsRefusal> {
    if rows > 0 && held.consumed != rows {
        return Err(RowsRefusal::Unconsumed {
            consumed: held.consumed,
            rows,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: u32 = 7;

    fn grid(nx: u32, ny: u32) -> WindowGrid {
        WindowGrid { nx, ny }
    }

    fn pads(count: usize) -> Vec<u32> {
        vec![PAD; count]
    }

    fn joined(parts: &[&[u32]]) -> Vec<u32> {
        parts.concat()
    }

    fn mismatched(result: Result<CallPlan, RowsRefusal>) -> bool {
        matches!(result, Err(RowsRefusal::Mismatch(_)))
    }

    /// **A window is bounded by its patches and a seat by the pool**: a picture of 146 x 110 patches is taken either way
    /// round, two of them in one request, and the third is refused with the rows there are. NemoChonk Nano's tower keeps the side
    /// its metadata names and five of its largest pictures a seat.
    ///
    /// **Mutation.** Bound a side by 128, or a seat by one largest picture (4,096 rows): the first assertions fail.
    #[test]
    fn a_window_is_bounded_by_its_patches_and_a_seat_by_the_pool() {
        let qwen = WindowBounds {
            patches: 16_384,
            side: None,
            seat_rows: 8192,
            breaks: false,
        };
        for grid in [(146, 110), (110, 146), (8192, 2), (2, 8192)] {
            let rows = usize::from(grid.0) * usize::from(grid.1) / 4;
            assert_eq!(qwen.admit(grid, 0), Ok(rows), "{grid:?}");
        }
        assert_eq!(qwen.admit((146, 110), 4015), Ok(4015));
        let third = qwen.admit((146, 110), 8030);
        assert_eq!(
            third.map_err(|refused| refused.to_string()),
            Err(
                "image-rows-past-the-region: 8030 rows held and 4015 more exceed the 8192 a seat holds"
                    .to_owned()
            )
        );
        for uneven in [(0, 2), (2, 0), (7, 6), (6, 7)] {
            assert!(matches!(
                qwen.admit(uneven, 0),
                Err(ImageWindowRefusal::Uneven { .. })
            ));
        }
        assert!(matches!(
            qwen.admit((130, 128), 0),
            Err(ImageWindowRefusal::PastTheWindow { .. })
        ));

        let nano = WindowBounds {
            patches: 12_100,
            side: Some(110),
            seat_rows: 5 * 3079,
            breaks: true,
        };
        assert_eq!(nano.admit((110, 110), 4 * 3079), Ok(3079));
        assert!(matches!(
            nano.admit((110, 110), 4 * 3079 + 1),
            Err(ImageWindowRefusal::PastTheSeat { .. })
        ));
        assert_eq!(
            nano.admit((112, 2), 0).map_err(|refused| refused.to_string()),
            Err(
                "image-window-past-the-working-set: a 112 x 2 grid; a window holds at most 12100 patches, 110 along a side"
                    .to_owned()
            )
        );
    }

    /// **Pictures past the whole pool are answered with both figures**, whoever holds rows; pictures that only wait are answered with
    /// the rows left, and a promise given back is room again.
    ///
    /// **Mutation.** Ask the rows left first: the request that never fits reads as one that waits.
    #[test]
    fn a_pool_of_rows_promises_a_seat_all_its_pictures_or_nothing() {
        assert_eq!(past_the_pool(8192, 8192), None);
        assert_eq!(past_the_pool(12_045, 8192), Some((12_045, 8192)));
        let mut pool = PromisedRows::of(8192, 3);
        assert_eq!(pool.promise(0, 8030), None);
        assert_eq!(pool.promise(1, 4015), Some((4015, 162)));
        assert_eq!(pool.promise(1, 12_045), Some((12_045, 8192)));
        assert_eq!((pool.promised(0), pool.promised(1)), (8030, 0));
        assert_eq!(pool.promise(0, 4015), None, "its own promise is no other's");
        assert_eq!(pool.promise(1, 4015), None);
        assert_eq!(pool.promise(0, 0), None);
        assert_eq!(pool.promise(2, 4177), None);
    }

    /// **A window with break rows is one run of all its rows**: 4 x 3 merged cells leave 12 rows and
    /// two breaks, two such images part at the token between them, and a prompt that leaves the
    /// breaks out is refused.
    #[test]
    fn a_window_with_break_rows_is_one_run_as_long_as_the_tower_answers() {
        assert_eq!(WindowGrid::with_breaks(2, 2).rows(), 1);
        assert_eq!(WindowGrid::with_breaks(110, 110).rows(), 3_079);
        let windows = [WindowGrid::with_breaks(8, 6); 2];
        assert_eq!(windows[0].rows(), 14);
        let tokens = joined(&[&[1], &pads(14), &[13], &pads(14), &[13]]);
        let plan = plan_call(&tokens, PAD, 0, ImageCursor::default(), &windows).expect("two runs");
        assert_eq!(plan.rows(), 28);
        assert_eq!(plan.segments.len(), 2);
        assert_eq!(plan.after.consumed, 28);
        let short = joined(&[&[1], &pads(12), &[13]]);
        assert!(mismatched(plan_call(
            &short,
            PAD,
            0,
            ImageCursor::default(),
            &windows
        )));
    }

    /// **One window in one call**: the 128 x 96 reference image's 4 x 3 grid, `<start> 12 x pad
    /// <end> question` at position 10. The pads take rows 0..12 in one segment, the run opens at the
    /// first pad's index with the window's grid, and the seat ends having consumed all twelve.
    #[test]
    fn one_window_in_one_call_takes_every_row_and_opens_its_run() {
        let tokens = joined(&[&[1], &pads(12), &[2, 3, 4]]);
        let plan =
            plan_call(&tokens, PAD, 10, ImageCursor::default(), &[grid(4, 3)]).expect("one run");
        assert_eq!(
            plan.segments,
            vec![RowSegment {
                offset: 1,
                row: 0,
                count: 12
            }]
        );
        assert_eq!(
            plan.runs,
            vec![ImageRun {
                first: 11,
                nx: 4,
                ny: 3
            }]
        );
        assert_eq!(
            plan.after,
            ImageCursor {
                consumed: 12,
                after_pad: false
            }
        );
        assert_eq!(plan.rows(), 12);
    }

    /// **A run spanning two calls** (rule 2 and rule 5): the first call ends on a pad after five
    /// rows, the second starts with the remaining seven pads; the run opens once, in the first call,
    /// and the second call's segment takes rows 5..12.
    #[test]
    fn a_run_crosses_two_calls() {
        let windows = [grid(4, 3)];
        let first = joined(&[&[1, 2], &pads(5)]);
        let one =
            plan_call(&first, PAD, 0, ImageCursor::default(), &windows).expect("ends on a pad");
        assert_eq!(one.runs.len(), 1);
        assert_eq!(
            one.after,
            ImageCursor {
                consumed: 5,
                after_pad: true
            }
        );
        let second = joined(&[&pads(7), &[3, 4]]);
        let two = plan_call(&second, PAD, 7, one.after, &windows).expect("continues the run");
        assert!(two.runs.is_empty(), "the run opened in the first call");
        assert_eq!(
            two.segments,
            vec![RowSegment {
                offset: 0,
                row: 5,
                count: 7
            }]
        );
        assert_eq!(two.after.consumed, 12);
        // the same second call starting with another token breaks the open run (rule 2)
        let broken = joined(&[&[3], &pads(7)]);
        assert!(mismatched(plan_call(&broken, PAD, 7, one.after, &windows)));
        // a call wholly inside the run, ending on a pad, is admitted (rule 5)
        let middle = plan_call(&pads(3), PAD, 7, one.after, &windows).expect("still inside");
        assert_eq!(
            middle.after,
            ImageCursor {
                consumed: 8,
                after_pad: true
            }
        );
    }

    /// **Two windows, two runs separated by text**, each its own window's length and grid, in one
    /// call; and the same across calls with the separator at the start of the second call.
    #[test]
    fn two_windows_are_two_runs_in_window_order() {
        let windows = [grid(4, 3), grid(3, 3)];
        let tokens = joined(&[&pads(12), &[9, 9], &pads(9), &[5]]);
        let plan =
            plan_call(&tokens, PAD, 100, ImageCursor::default(), &windows).expect("two runs");
        assert_eq!(
            plan.runs,
            vec![
                ImageRun {
                    first: 100,
                    nx: 4,
                    ny: 3
                },
                ImageRun {
                    first: 114,
                    nx: 3,
                    ny: 3
                }
            ]
        );
        assert_eq!(
            plan.segments,
            vec![
                RowSegment {
                    offset: 0,
                    row: 0,
                    count: 12
                },
                RowSegment {
                    offset: 14,
                    row: 12,
                    count: 9
                }
            ]
        );
        assert_eq!(plan.after.consumed, 21);
        // a call ending exactly at the first window's end, then text and the second run
        let one = plan_call(&pads(12), PAD, 0, ImageCursor::default(), &windows).expect("run 0");
        assert_eq!(
            one.after,
            ImageCursor {
                consumed: 12,
                after_pad: true
            }
        );
        let two = plan_call(&joined(&[&[9], &pads(9)]), PAD, 12, one.after, &windows)
            .expect("text, then run 1");
        assert_eq!(two.runs[0].first, 13);
        // the second run straight after the first, across the call boundary, is refused
        assert!(mismatched(plan_call(
            &pads(9),
            PAD,
            12,
            one.after,
            &windows
        )));
        // and within one call
        assert!(mismatched(plan_call(
            &pads(21),
            PAD,
            0,
            ImageCursor::default(),
            &windows
        )));
    }

    /// **Every refusal of the rule, by name, with nothing changed**: a run shorter than its window
    /// broken by text (rule 1), more pads than rows (rule 3), a pad once every row is consumed
    /// (rule 4), a pad on a seat whose tower seat holds no row, and a call starting with text inside
    /// an open run (rule 2).
    #[test]
    fn every_broken_rule_is_refused_by_name() {
        let windows = [grid(4, 3)];
        let held = ImageCursor::default();
        let short = joined(&[&pads(11), &[1]]);
        let refused = plan_call(&short, PAD, 0, held, &windows).unwrap_err();
        assert_eq!(refused.name(), "speech-rows-mismatch");
        assert!(refused.to_string().contains("broken"), "{refused}");
        assert!(mismatched(plan_call(&pads(13), PAD, 0, held, &windows)));
        let all = ImageCursor {
            consumed: 12,
            after_pad: false,
        };
        assert!(mismatched(plan_call(&[1, PAD], PAD, 20, all, &windows)));
        assert!(mismatched(plan_call(&[1, PAD, 2], PAD, 0, held, &[])));
        let open = ImageCursor {
            consumed: 4,
            after_pad: true,
        };
        assert!(mismatched(plan_call(&[1, 2], PAD, 4, open, &windows)));
        // a seat that consumed more than the tower seat holds now (its region dropped) takes no pad
        assert!(mismatched(plan_call(&[PAD, PAD], PAD, 30, all, &[])));
    }

    /// **A call with no pad changes nothing on a seat with no open run** — the text before an image
    /// and the text after it — and a seat with no tower rows embeds text as before.
    #[test]
    fn text_calls_take_no_row() {
        let windows = [grid(4, 3)];
        for held in [
            ImageCursor::default(),
            ImageCursor {
                consumed: 12,
                after_pad: true,
            },
        ] {
            let plan = plan_call(&[1, 2, 3], PAD, 40, held, &windows).expect("text");
            assert!(plan.segments.is_empty() && plan.runs.is_empty());
            assert_eq!(plan.after.consumed, held.consumed);
            assert!(!plan.after.after_pad);
        }
        let plan = plan_call(&[1, 2], PAD, 0, ImageCursor::default(), &[]).expect("no tower rows");
        assert_eq!(plan, CallPlan::default());
    }

    /// **A step is refused while rows stand unconsumed**, and admitted once all are, or when the
    /// tower seat holds none.
    #[test]
    fn a_step_waits_for_every_row() {
        let partial = ImageCursor {
            consumed: 5,
            after_pad: true,
        };
        let refused = admit_step(partial, 12).unwrap_err();
        assert_eq!(refused.name(), "speech-rows-unconsumed");
        assert!(admit_step(ImageCursor::default(), 12).is_err());
        assert!(
            admit_step(
                ImageCursor {
                    consumed: 12,
                    after_pad: false
                },
                12
            )
            .is_ok()
        );
        assert!(admit_step(ImageCursor::default(), 0).is_ok());
        assert!(
            admit_step(partial, 0).is_ok(),
            "a dropped region asks nothing"
        );
    }
}
