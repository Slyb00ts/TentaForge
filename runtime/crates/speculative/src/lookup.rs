// =============================================================================
// File: lookup.rs
// Description: The serving path's prompt-lookup drafter (no weights, bounded work and memory) and
//              the greedy acceptance walk a verifier runs over the target's rows.
// Example: let draft = LookupDrafter::DEFAULT.draft(&prompt, &generated, 8);
// =============================================================================

//! **Two small pieces the serving path needs, kept free of the registry machinery.**
//!
//! [`LookupDrafter`] is n-gram / prompt-lookup drafting: take the last `n` tokens of the request's
//! history (prompt followed by everything generated), find their most recent earlier occurrence,
//! and propose what followed it. Longer patterns are tried first, because a longer match predicts
//! the continuation better; the shortest pattern tried is two tokens, because a one-token match
//! fires on nearly every common token and proposes noise. It holds no state and allocates only the
//! draft it returns: the history is read in place, and the search reads at most
//! [`LookupDrafter::scan_window`] positions back, so a long context cannot make a step slow.
//!
//! [`GreedyWalk`] is the acceptance rule for a greedy verifier fed one row at a time: draft token
//! `i` is accepted if and only if it is the target row's argmax at that offset, the walk stops at
//! the first disagreement, and the target's own argmax there is the correction. When every draft
//! token is accepted the row after the last one supplies a bonus token. It is the realisation
//! equality of `ADR-0006` specialised to greedy selection; the flow's step 19 re-selects every
//! position through the request's own transforms anyway, so the walk decides only how much device
//! work is worth doing, never which token is committed.

/// Prompt-lookup drafting over a request's own history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookupDrafter {
    /// The longest suffix pattern tried, in tokens.
    pub max_pattern: usize,
    /// The shortest suffix pattern tried, in tokens. At least one.
    pub min_pattern: usize,
    /// How many positions back from the end of the history the search reads at most.
    pub scan_window: usize,
}

impl LookupDrafter {
    /// Patterns of four down to two tokens, over the last 16 384 positions.
    pub const DEFAULT: Self = Self {
        max_pattern: 4,
        min_pattern: 2,
        scan_window: 16_384,
    };

    /// Up to `limit` tokens that followed the most recent earlier occurrence of the history's
    /// longest matching suffix, or nothing.
    ///
    /// The history is `prompt` followed by `generated`, read in place. A draft never reaches past
    /// the end of the history it was copied from, so it is at most `limit` long and may be shorter.
    #[must_use]
    pub fn draft(&self, prompt: &[u32], generated: &[u32], limit: usize) -> Vec<u32> {
        let history = History { prompt, generated };
        let length = history.len();
        if limit == 0 || self.min_pattern == 0 || self.max_pattern < self.min_pattern {
            return Vec::new();
        }
        let floor = length.saturating_sub(self.scan_window);
        let Some(last) = length.checked_sub(1).and_then(|end| history.at(end)) else {
            return Vec::new();
        };
        // **One backward pass for every pattern length.** An earlier occurrence of the last `p`
        // tokens that ends at `end` is a match of length `m(end) >= p`, where `m` counts the tokens
        // equal backward from `end` and from the history's end; the most recent occurrence of the
        // longest pattern wins, so the pass keeps the first (most recent) end found for each length
        // and stops at once for the longest. Most positions fail on their last token alone.
        let mut found: [Option<usize>; 64] = [None; 64];
        let longest = self.max_pattern.min(found.len() - 1);
        let mut end = length - 1;
        while end > floor {
            end -= 1;
            if history.at(end) != Some(last) {
                continue;
            }
            let room = end + 1 - floor;
            let mut matched = 1;
            while matched < longest.min(room)
                && history.at(end - matched) == history.at(length - 1 - matched)
            {
                matched += 1;
            }
            for slot in found.iter_mut().take(matched + 1).skip(self.min_pattern) {
                slot.get_or_insert(end);
            }
            if matched >= longest {
                break;
            }
        }
        let best = found
            .iter()
            .enumerate()
            .take(longest + 1)
            .skip(self.min_pattern)
            .rev()
            .find_map(|(_, end)| *end);
        best.map_or_else(Vec::new, |end| {
            let from = end + 1;
            let to = from.saturating_add(limit).min(length);
            (from..to).filter_map(|index| history.at(index)).collect()
        })
    }
}

/// A prompt and a generation read as one sequence, without copying either.
struct History<'a> {
    prompt: &'a [u32],
    generated: &'a [u32],
}

impl History<'_> {
    const fn len(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }

    fn at(&self, index: usize) -> Option<u32> {
        match index.checked_sub(self.prompt.len()) {
            None => self.prompt.get(index).copied(),
            Some(generated) => self.generated.get(generated).copied(),
        }
    }
}

/// The index of a row's greatest value — the first one when several are equal — ignoring `NaN` and
/// negative infinity (a suppressed token), or `None` when nothing is left.
///
/// **Written as lanes** (TF-P02-021, eight clients): the greedy walk runs this over every verified
/// row, and a scalar loop carrying its best through a branch cost `0.6 ms` over a 248,320-word row,
/// twelve milliseconds a round at eight seats. Sixteen running maxima the compiler keeps in
/// registers find the largest eligible value; a second short pass finds its first position. A
/// `NaN` or a negative infinity is never greater than a running maximum that starts at negative
/// infinity, so neither can win, exactly as the scalar rule skipped them; `-0.0` and `0.0` compare
/// equal in both passes, so the first of them wins, as before.
#[must_use]
pub fn argmax(row: &[f32]) -> Option<u32> {
    const LANES: usize = 16;
    let mut lanes = [f32::NEG_INFINITY; LANES];
    let (chunks, remainder) = row.as_chunks::<LANES>();
    for chunk in chunks {
        for (held, value) in lanes.iter_mut().zip(chunk) {
            *held = if *value > *held { *value } else { *held };
        }
    }
    let mut largest = f32::NEG_INFINITY;
    for value in lanes.iter().chain(remainder) {
        largest = if *value > largest { *value } else { largest };
    }
    if largest == f32::NEG_INFINITY {
        return None;
    }
    let mut base = 0_usize;
    for chunk in chunks {
        if chunk
            .iter()
            .fold(false, |held, value| held | (*value == largest))
        {
            break;
        }
        base += LANES;
    }
    let offset = row
        .get(base..)?
        .iter()
        .position(|value| *value == largest)?;
    u32::try_from(base + offset).ok()
}

/// The scalar rule [`argmax`] is held to.
#[cfg(test)]
pub(crate) fn argmax_scalar(row: &[f32]) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (index, value) in row.iter().copied().enumerate() {
        if !value.is_finite() && value != f32::INFINITY {
            continue;
        }
        if best.is_none_or(|(_, held)| value > held) {
            best = Some((index, value));
        }
    }
    best.and_then(|(index, _)| u32::try_from(index).ok())
}

/// What a greedy walk asks for next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalkStep {
    /// Run the target on this token at the next position and hand the row's argmax to
    /// [`GreedyWalk::observe`].
    Feed(u32),
    /// The walk is over: the accepted prefix of the draft and the target's own token after it.
    Done {
        accepted: Vec<u32>,
        correction: Option<u32>,
    },
}

/// Greedy acceptance of a draft, one target row at a time.
///
/// The caller runs the target on the token before the draft and observes that row's argmax, then
/// feeds what [`WalkStep::Feed`] names and observes again, until [`WalkStep::Done`]. At most
/// `draft.len() + 1` rows are observed, and a rejected draft token is never fed: the walk stops at
/// the row that disagreed with it, so the target's state never holds a token the walk rejected.
#[derive(Clone, Debug)]
pub struct GreedyWalk {
    draft: Vec<u32>,
    accepted: usize,
    done: bool,
}

impl GreedyWalk {
    #[must_use]
    pub const fn over(draft: Vec<u32>) -> Self {
        Self {
            draft,
            accepted: 0,
            done: false,
        }
    }

    /// The draft being walked.
    #[must_use]
    pub fn draft(&self) -> &[u32] {
        &self.draft
    }

    /// Takes the argmax of the row at the next offset — `None` for a row [`argmax`] found nothing
    /// in, which accepts nothing further and corrects nothing.
    pub fn observe(&mut self, best: Option<u32>) -> WalkStep {
        if self.done {
            return self.finished(None);
        }
        let Some(best) = best else {
            self.done = true;
            return self.finished(None);
        };
        match self.draft.get(self.accepted) {
            Some(token) if *token == best => {
                self.accepted += 1;
                WalkStep::Feed(best)
            }
            // A disagreement, or the bonus row after a fully accepted draft: either way the target's
            // own token is the correction and the walk ends.
            _ => {
                self.done = true;
                self.finished(Some(best))
            }
        }
    }

    /// The draft tokens accepted so far.
    #[must_use]
    pub fn taken(&self) -> &[u32] {
        self.draft.get(..self.accepted).unwrap_or_default()
    }

    fn finished(&self, correction: Option<u32>) -> WalkStep {
        WalkStep::Done {
            accepted: self.taken().to_vec(),
            correction,
        }
    }
}

#[cfg(test)]
mod lookup_tests {
    use super::*;

    /// The drafter as it was written before the single pass: one scan a pattern length.
    fn reference_draft(
        drafter: &LookupDrafter,
        prompt: &[u32],
        generated: &[u32],
        limit: usize,
    ) -> Vec<u32> {
        let history = History { prompt, generated };
        let length = history.len();
        if limit == 0 || drafter.min_pattern == 0 || drafter.max_pattern < drafter.min_pattern {
            return Vec::new();
        }
        let floor = length.saturating_sub(drafter.scan_window);
        for pattern in (drafter.min_pattern..=drafter.max_pattern).rev() {
            let Some(last_start) = length.checked_sub(pattern + 1) else {
                continue;
            };
            let suffix = length - pattern;
            let mut start = last_start + 1;
            while start > floor {
                start -= 1;
                if (0..pattern)
                    .all(|offset| history.at(start + offset) == history.at(suffix + offset))
                {
                    let from = start + pattern;
                    let to = from.saturating_add(limit).min(length);
                    return (from..to).filter_map(|index| history.at(index)).collect();
                }
            }
        }
        Vec::new()
    }

    /// **The single pass answers exactly what the scan a pattern did**, over small alphabets
    /// (many repeats, every pattern length and window edge) and both halves of the history.
    #[test]
    fn the_single_pass_is_the_scan_per_pattern() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |most: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % most
        };
        for round in 0..4_000 {
            let alphabet = 2 + next(5);
            let total = usize::try_from(next(40)).unwrap_or(0);
            let history: Vec<u32> = (0..total)
                .map(|_| u32::try_from(next(alphabet)).unwrap_or(0))
                .collect();
            let cut = usize::try_from(next(total as u64 + 1)).unwrap_or(0);
            let drafter = LookupDrafter {
                max_pattern: 1 + usize::try_from(next(5)).unwrap_or(0),
                min_pattern: usize::try_from(next(4)).unwrap_or(0),
                scan_window: 1 + usize::try_from(next(48)).unwrap_or(0),
            };
            let limit = usize::try_from(next(6)).unwrap_or(0);
            let (prompt, generated) = history.split_at(cut);
            assert_eq!(
                drafter.draft(prompt, generated, limit),
                reference_draft(&drafter, prompt, generated, limit),
                "round {round}: {history:?} cut {cut} {drafter:?} limit {limit}"
            );
        }
    }

    #[test]
    fn drafts_what_followed_the_most_recent_longest_match() {
        let drafter = LookupDrafter::DEFAULT;
        // "7 8 9" occurs twice; the most recent earlier occurrence is followed by 4 5.
        let prompt = [1, 7, 8, 9, 2, 3, 7, 8, 9, 4, 5, 6];
        let generated = [7, 8, 9];
        assert_eq!(drafter.draft(&prompt, &generated, 2), vec![4, 5]);
        assert_eq!(
            drafter.draft(&prompt, &generated, 8),
            vec![4, 5, 6, 7, 8, 9]
        );
    }

    #[test]
    fn a_longer_pattern_wins_over_a_more_recent_shorter_one() {
        let drafter = LookupDrafter::DEFAULT;
        // The suffix is "1 2 3". "2 3" alone occurs most recently (followed by 9), but "1 2 3"
        // occurs earlier (followed by 4), and the longer match is the better predictor.
        let history = [1, 2, 3, 4, 0, 2, 3, 9, 1, 2, 3];
        assert_eq!(drafter.draft(&history, &[], 1), vec![4]);
    }

    #[test]
    fn nothing_is_drafted_without_a_match_or_a_budget() {
        let drafter = LookupDrafter::DEFAULT;
        assert!(drafter.draft(&[1, 2, 3, 4, 5], &[6], 4).is_empty());
        assert!(drafter.draft(&[1, 2, 1, 2], &[], 0).is_empty());
        assert!(drafter.draft(&[], &[], 4).is_empty());
        // A single repeated token is not a two-token pattern match until it repeats twice.
        assert!(drafter.draft(&[5], &[5], 4).is_empty());
        assert_eq!(drafter.draft(&[5, 5], &[5], 4), vec![5]);
    }

    #[test]
    fn the_search_reads_no_further_back_than_its_window() {
        let narrow = LookupDrafter {
            scan_window: 4,
            ..LookupDrafter::DEFAULT
        };
        let mut history = vec![1, 2, 42];
        history.extend(std::iter::repeat_n(0, 10));
        history.extend([1, 2]);
        assert_eq!(LookupDrafter::DEFAULT.draft(&history, &[], 1), vec![42]);
        assert!(narrow.draft(&history, &[], 1).is_empty());
    }

    #[test]
    fn argmax_takes_the_first_greatest_finite_value() {
        assert_eq!(argmax(&[0.5, 2.0, 2.0, -1.0]), Some(1));
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NAN, -3.0]), Some(2));
        assert_eq!(argmax(&[f32::NAN]), None);
        assert_eq!(argmax(&[]), None);
    }

    /// **The lane scan answers what the scalar rule answers**, on rows built to hit every edge:
    /// the maximum in the remainder, in a chunk's last lane, repeated, beside `NaN`, `±inf`, `±0`,
    /// rows with nothing eligible, and pseudo-random rows of every length around the lane width.
    ///
    /// **Mutation caught:** a `>=` in the first pass (a later equal value moves nothing, but a
    /// `NaN`-only lane would), dropping the negative-infinity refusal, or searching from the
    /// wrong chunk.
    #[test]
    fn the_lane_scan_is_the_scalar_rule() {
        let edges: [&[f32]; 9] = [
            &[f32::NEG_INFINITY; 40],
            &[f32::NAN; 33],
            &[-0.0, 0.0, -0.0],
            &[0.0, -0.0],
            &[f32::INFINITY, f32::NAN, f32::INFINITY],
            &[f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY, -1.0e30],
            &[1.0; 17],
            &[f32::MAX, f32::INFINITY, f32::MAX],
            &[f32::NAN, f32::NEG_INFINITY, -0.0],
        ];
        for row in edges {
            assert_eq!(argmax(row), argmax_scalar(row), "{row:?}");
        }
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for length in 1..80 {
            for trial in 0..60 {
                let row: Vec<f32> = (0..length)
                    .map(|_| match next() % 23 {
                        0 => f32::NAN,
                        1 => f32::NEG_INFINITY,
                        2 if trial % 7 == 0 => f32::INFINITY,
                        3 => -0.0,
                        value => (value % 5) as f32 - 2.0,
                    })
                    .collect();
                assert_eq!(argmax(&row), argmax_scalar(&row), "{row:?}");
            }
        }
    }

    #[test]
    fn a_fully_accepted_draft_ends_with_the_bonus_token() {
        let mut walk = GreedyWalk::over(vec![10, 11]);
        assert_eq!(walk.observe(Some(10)), WalkStep::Feed(10));
        assert_eq!(walk.observe(Some(11)), WalkStep::Feed(11));
        assert_eq!(
            walk.observe(Some(12)),
            WalkStep::Done {
                accepted: vec![10, 11],
                correction: Some(12)
            }
        );
    }

    #[test]
    fn the_walk_stops_at_the_first_disagreement_and_never_feeds_it() {
        let mut walk = GreedyWalk::over(vec![10, 11, 12]);
        assert_eq!(walk.observe(Some(10)), WalkStep::Feed(10));
        // The target wants 20 where the draft said 11: 11 is not fed, 20 is the correction.
        assert_eq!(
            walk.observe(Some(20)),
            WalkStep::Done {
                accepted: vec![10],
                correction: Some(20)
            }
        );
        // Asked again, it stays done and corrects nothing further.
        assert_eq!(
            walk.observe(Some(12)),
            WalkStep::Done {
                accepted: vec![10],
                correction: None
            }
        );
    }

    #[test]
    fn a_rejected_first_token_accepts_nothing() {
        let mut walk = GreedyWalk::over(vec![10]);
        assert_eq!(
            walk.observe(Some(3)),
            WalkStep::Done {
                accepted: vec![],
                correction: Some(3)
            }
        );
        let mut empty_row = GreedyWalk::over(vec![10]);
        assert_eq!(
            empty_row.observe(None),
            WalkStep::Done {
                accepted: vec![],
                correction: None
            }
        );
    }
}
