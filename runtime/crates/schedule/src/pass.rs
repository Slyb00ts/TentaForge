// =============================================================================
// File: pass.rs
// Description: What the rows of one pass are — a sequence in one seat, or one step each for
//              several seats — and the row plans a dispatch maps, which only a `Pass` can produce.
// Example: let plan = pass_base(Pass::Sequence { first: 0, seat: 1 }, 64);
// =============================================================================

//! Moved out of the AMD mixed engine's `schedule.rs` unchanged in meaning (TF-P02-077, B1 slice S2).
//! The type-level guarantee it carried there holds here more strongly: [`RowPlan`]'s fields are
//! private to this module and no constructor leaves it, so a seat in a row plan can only have come
//! from a [`Pass`]. Which passes an engine builds is the engine's to count.

/// **What the rows of one pass are.**
///
/// A pass over `real` rows is one of two things, and almost every stage that is not a matrix product
/// asks which. A prompt chunk is consecutive positions of one sequence in one seat: the attention is
/// causal across the rows, the recurrence walks them in order through one state, and the rotary
/// turns row `i` by `first + i`. A batched step is the other thing entirely — `real` rows that are
/// `real` different requests, each one token long, each at its own position with its own state — and
/// there the rows have nothing to do with each other.
///
/// The distinction used to be spelled `real > 1` and `count == 1`, which asks "is this a prompt?"
/// by measuring how many rows there are. That reading is exactly wrong for a batched step, which has
/// several rows and is not a sequence.
#[derive(Clone, Copy, Debug)]
pub enum Pass<'a> {
    /// Consecutive positions of one sequence, in one seat.
    Sequence { first: usize, seat: usize },
    /// One step each, for several requests at several positions in several seats.
    Steps {
        positions: &'a [usize],
        seats: &'a [usize],
    },
    /// **Several prompt chunks packed one after another** (TF-P02-100, ADR-0058): each run is a
    /// sequence of its own seat — its rows causal among themselves, its recurrence walked through
    /// its own state, its row `i` turned by `first + i` — exactly as the [`Pass::Sequence`] of that
    /// chunk alone would be, and the runs have nothing to do with each other. Runs stand at whole
    /// tiles, in order, and none overlaps another.
    Prompts { runs: &'a [PromptRun] },
}

/// **One prompt chunk of a packed pass** ([`Pass::Prompts`]): its seat, the position its first
/// row stands at, the row of the pass it starts at, the rows it is cut at (its own chunk's width,
/// padding included) and how many of them are its prompt's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptRun {
    pub seat: usize,
    pub first: usize,
    pub start: usize,
    pub width: usize,
    pub real: usize,
}

impl PromptRun {
    /// **The run row `row` of the pass falls in**, the last run for a row past every run (a row of
    /// the pass's own padding, which nothing of a run reads).
    fn of(runs: &[Self], row: usize) -> Option<&Self> {
        runs.iter()
            .find(|run| run.start <= row && row < run.start + run.width)
            .or_else(|| runs.last())
    }

    /// **Where a run's rows end in the pass**: the first row after its width.
    #[must_use]
    pub const fn end(&self) -> usize {
        self.start + self.width
    }
}

/// **Whether runs form a packed pass of `count` rows**: at least one, each of at least one real
/// row and no more real rows than its width, each starting where the one before it ended, the
/// first at row zero, seats distinct, and the last ending at or before `count`.
#[must_use]
pub fn admit_prompt_runs(runs: &[PromptRun], count: usize) -> bool {
    let mut at = 0usize;
    for (index, run) in runs.iter().enumerate() {
        if run.start != at
            || run.real == 0
            || run.real > run.width
            || runs
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|other| other.seat == run.seat))
        {
            return false;
        }
        at = run.end();
    }
    !runs.is_empty() && at <= count
}

impl Pass<'_> {
    /// Where row `row` stands. A row past a batched pass's rows is a caller defect and panics, as it
    /// did in the engine this moved from.
    #[expect(
        clippy::indexing_slicing,
        clippy::expect_used,
        reason = "a row past the pass is a defect of the caller's loop, not a value to answer"
    )]
    pub fn position(&self, row: usize) -> usize {
        match self {
            Self::Sequence { first, .. } => first + row,
            Self::Steps { positions, .. } => positions[row],
            Self::Prompts { runs } => {
                let run = PromptRun::of(runs, row).expect("a packed pass holds a run");
                run.first + row.saturating_sub(run.start)
            }
        }
    }

    /// Whose cache row `row` reads and writes. Panics past a batched pass's rows, as `position`.
    #[expect(
        clippy::indexing_slicing,
        clippy::expect_used,
        reason = "a row past the pass is a defect of the caller's loop, not a value to answer"
    )]
    pub fn seat(&self, row: usize) -> usize {
        match self {
            Self::Sequence { seat, .. } => *seat,
            Self::Steps { seats, .. } => seats[row],
            Self::Prompts { runs } => {
                PromptRun::of(runs, row)
                    .expect("a packed pass holds a run")
                    .seat
            }
        }
    }

    /// Whether the rows are one sequence, which is what lets a stage walk them in order.
    pub const fn is_sequence(&self) -> bool {
        matches!(self, Self::Sequence { .. })
    }

    /// Whether the rows are prompt rows: one sequence, or several packed one after another, each
    /// of which a stage walks in order on its own.
    pub const fn is_prompt(&self) -> bool {
        matches!(self, Self::Sequence { .. } | Self::Prompts { .. })
    }

    /// The runs of a packed prompt pass, `None` for any other pass.
    pub const fn runs(&self) -> Option<&[PromptRun]> {
        match self {
            Self::Prompts { runs } => Some(runs),
            _ => None,
        }
    }

    /// Rows this pass carries, for a batched step; a sequence or packed prompts answer `None`
    /// because their row counts are the caller's.
    pub const fn steps(&self) -> Option<usize> {
        match self {
            Self::Sequence { .. } | Self::Prompts { .. } => None,
            Self::Steps { positions, .. } => Some(positions.len()),
        }
    }
}

// **Every value a row's dispatch needs that a caller could otherwise invent.**
//
// A critic reached the founding corruption five rounds running by supplying a constant seat where
// a projection's answer belonged. The answer here is not another guard: the values live behind a
// type whose fields are private to this module and whose constructor never leaves it, so a seat
// can only come from a `Pass`. What that does **not** close is which plan a row is handed, or what
// `Pass` the projection is fed — both are counted by the census instead, and the census is text.

/// **A row the engine may map, and a value a caller cannot spell.**
///
/// Four rounds of this card died the same way: the projection was right, a test drove it, and
/// the **caller** supplied a constant anyway — `block_row_va(0, reach)`, then `let base_seat =
/// 0;` one line above the call, then `pass_rows(pass).map(|(p, _)| (p, 0))`. Each lived in
/// `run_chunk` or `write_fold`, which no test in this crate executes; each passed the whole
/// suite; each was answered by guarding the previous spelling. A guard on a spelling cannot win
/// that argument. `RowPlan`'s fields are private to this module and no constructor leaves it,
/// so a seat can only come from a `Pass` — the device `chunk.rs` already uses for `Seat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlan {
    seat: usize,
    position: usize,
    reach: usize,
}

impl RowPlan {
    /// The seat this row reads and writes. Only a `Pass` can have said so.
    pub const fn seat(self) -> usize {
        self.seat
    }

    /// Where this row stands.
    pub const fn position(self) -> usize {
        self.position
    }

    /// How far this row's mapping must reach.
    pub const fn reach(self) -> usize {
        self.reach
    }
}

/// **Where each row of a pass stands and which seat it holds**, as the plans the fold walks.
pub fn pass_rows(pass: Pass<'_>) -> Vec<RowPlan> {
    // **The count comes from the pass, and there is nowhere else it could honestly come from.**
    //
    // It used to be a second argument, and `pass_rows(pass, 1)` at the call site — one token — left
    // every row above zero unwritten, so the fold table stayed zero there and each row of a batched
    // step took row zero's pointer. That mutation survived the whole suite twice: nothing in the
    // tests executes `write_fold`, so a defect living at that call site is unreachable by any test.
    // The only caller derives `rows` from `pass.steps()` anyway, so the argument was never
    // independent — only forgeable. Here it is inside a pure function the tests do drive.
    let rows = pass.steps().unwrap_or(1);
    (0..rows)
        .map(|row| RowPlan {
            seat: pass.seat(row),
            position: pass.position(row),
            reach: pass.position(row) + 1,
        })
        .collect()
}

/// **How far a pass reaches**: one past its last position for a batched step, its whole chunk
/// for a sequence. A constant here is invisible under an identity table and fatal under a pool —
/// a critic mutated it to `1` and every test passed.
pub fn pass_reach(pass: Pass<'_>, count: usize) -> usize {
    pass.position(0) + if pass.steps().is_some() { 1 } else { count }
}

/// **The row a chunk's hoisted mapping is made for**: row zero's seat, reaching as far as the
/// pass does.
///
/// This used to answer `(usize, usize)` and its doc claimed "the substitution has to happen
/// inside a function the tests drive". False, and a critic showed it in two lines: compute the
/// projection, discard its answer, `let base_seat = 0;` — the whole gate green. A caller can
/// always ignore an answer. It cannot conjure a `RowPlan`.
/// **The row a packed encode pass's mapping is made for**: row zero's seat, reaching as far
/// as its inputs' keys stand — each input from a whole block, so past the pass's own rows
/// (TF-P02-079 step 5). The seat still comes from the `Pass`.
pub fn packed_base(pass: Pass<'_>, extent: usize) -> RowPlan {
    RowPlan {
        seat: pass.seat(0),
        position: pass.position(0),
        reach: pass.position(0) + extent,
    }
}

/// **The row a packed pass's run maps for its seat**: its seat, its first position, reaching its
/// whole width — what [`pass_base`] answers for the [`Pass::Sequence`] of that chunk alone.
pub fn run_base(run: PromptRun) -> RowPlan {
    RowPlan {
        seat: run.seat,
        position: run.first,
        reach: run.first + run.width,
    }
}

pub fn pass_base(pass: Pass<'_>, count: usize) -> RowPlan {
    RowPlan {
        seat: pass.seat(0),
        position: pass.position(0),
        reach: pass_reach(pass, count),
    }
}

/// What each seat a pass carries will have folded once it has run: one `(seat, position + 1)` a
/// row. Read through the pass's own rows rather than matched on its arms, so this is not another
/// place a pass is spelled.
pub fn pass_folds(pass: Pass<'_>, real: usize) -> Vec<(usize, usize)> {
    // a packed pass folds each run's own real rows, through its own seat
    if let Some(runs) = pass.runs() {
        return runs
            .iter()
            .map(|run| (run.seat, run.first + run.real))
            .collect();
    }
    (0..pass.steps().unwrap_or(real))
        .map(|row| (pass.seat(row), pass.position(row) + 1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs() -> [PromptRun; 3] {
        [
            PromptRun {
                seat: 4,
                first: 512,
                start: 0,
                width: 128,
                real: 100,
            },
            PromptRun {
                seat: 1,
                first: 0,
                start: 128,
                width: 64,
                real: 64,
            },
            PromptRun {
                seat: 7,
                first: 256,
                start: 192,
                width: 32,
                real: 17,
            },
        ]
    }

    /// **A packed pass answers each row's seat and position from its own run** (TF-P02-100): the
    /// run's first position plus the row's place in the run, and a row past every run as the last
    /// run's padding. **Mutation caught:** answering run zero's seat or position for every row.
    #[test]
    fn a_packed_pass_places_each_row_in_its_own_run() {
        let runs = runs();
        let pass = Pass::Prompts { runs: &runs };
        assert_eq!((pass.seat(0), pass.position(0)), (4, 512));
        assert_eq!((pass.seat(127), pass.position(127)), (4, 639));
        assert_eq!((pass.seat(128), pass.position(128)), (1, 0));
        assert_eq!((pass.seat(191), pass.position(191)), (1, 63));
        assert_eq!((pass.seat(200), pass.position(200)), (7, 264));
        assert_eq!(pass.seat(240), 7);
        assert!(pass.is_prompt() && !pass.is_sequence());
        assert_eq!(pass.steps(), None);
        assert_eq!(pass.runs(), Some(&runs[..]));
    }

    /// **Each run folds its own real rows through its own seat**, and maps its own seat's row of
    /// the block table reaching its whole width. **Mutation caught:** folding the pass's `real`
    /// rows through run zero's seat.
    #[test]
    fn a_packed_pass_folds_and_maps_each_run() {
        let runs = runs();
        let pass = Pass::Prompts { runs: &runs };
        assert_eq!(pass_folds(pass, 999), vec![(4, 612), (1, 64), (7, 273)]);
        let base = run_base(runs[2]);
        assert_eq!((base.seat(), base.position(), base.reach()), (7, 256, 288));
    }

    /// **The runs of a packed pass stand one after another from row zero**, each of its own seat,
    /// with real rows inside its width. **Mutation caught:** admitting a gap, an overlap, a seat
    /// twice or a run past the pass.
    #[test]
    fn packed_runs_are_admitted_only_whole_and_in_order() {
        let runs = runs();
        assert!(admit_prompt_runs(&runs, 256));
        assert!(admit_prompt_runs(&runs, 224));
        assert!(!admit_prompt_runs(&runs, 223));
        assert!(!admit_prompt_runs(&[], 256));
        let mut gap = runs;
        gap[1].start = 129;
        assert!(!admit_prompt_runs(&gap, 256));
        let mut twice = runs;
        twice[2].seat = 4;
        assert!(!admit_prompt_runs(&twice, 256));
        let mut over = runs;
        over[0].real = 129;
        assert!(!admit_prompt_runs(&over, 256));
        let mut empty = runs;
        empty[1].real = 0;
        assert!(!admit_prompt_runs(&empty, 256));
    }
}
