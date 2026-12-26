// =============================================================================
// File: copy.rs
// Description: What a request's own text proposes for its next tokens: an index of the text read so
//              far, the longest place that ends as the text ends now, and how often such places held.
// Example: let copy = index.copy(&prompt, &generated, 31); record.offered(at, copy.as_ref());
// =============================================================================

//! **A request's text as a source of drafts of its own**, asked before any drafter and at every position.
//!
//! [`TextIndex`] finds where the last tokens of the text stood before, whatever the length of the text, at the cost of a few
//! comparisons a token. [`CopyRecord`] says how far such a place is worth following. It learns from every place it was shown,
//! verified or not: the tokens the text goes on with say whether the place held. So a request that steps plain learns as
//! much as one that verifies, no round is spent on a trial, and the rule is the same at any temperature.
//!
//! That a match is trusted by its length, that short ones count too once they prove themselves, and that what a source of
//! drafts proposed is scored against the text whoever proposed the round, are ideas of Radiance's `lookup.h`, `suffix.h` and
//! `scheduler.cpp`. The index, the record and their figures are this project's.

use std::collections::HashMap;

/// The fewest tokens that have to agree before a place is a match.
pub const COPY_LEAST_MATCH: usize = 2;

/// **The tokens that have to agree before a match is trusted untried.** With six, one client on NemoChonk Nano gained 1.8 to
/// 2.7 % in the mean over 54 counted answers and no kind of text lost more than 0.3 % (calculated from the round prices of four
/// machines, `evidence/TF-P02-142/nano-copy-beside-the-head-20261225.md`). A shorter one is followed once matches of its kind
/// held in this text.
pub const COPY_LONG_MATCH: usize = 6;

/// The tokens compared at most: a longer match says nothing more.
const COPY_MOST_MATCH: usize = 32;

/// The earlier places looked at for one position, the newest first.
const COPY_MOST_PLACES: usize = 64;

/// What one trial leaves of the ones before it: half after seven.
const COPY_RECORD_DECAY: f64 = 0.9;

/// No earlier place.
const NOWHERE: u32 = u32::MAX;

/// **What the text proposes at a position**: the tokens behind the place where it stood as it stands now, and how many tokens
/// agreed there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copy {
    pub tokens: Vec<u32>,
    pub agreed: usize,
}

/// **Where every pair of neighbouring tokens stood**, as chains from the newest place back. It only names places to look at:
/// each is compared with the text itself, so a text cut back and written differently is read right.
#[derive(Clone, Debug, Default)]
pub struct TextIndex {
    newest: HashMap<(u32, u32), u32>,
    /// For the pair that ends at each position, the place before it.
    before: Vec<u32>,
}

impl TextIndex {
    /// **The place that agrees with the end of `prompt` and `generated` over most tokens**, the newest of equals, and up to
    /// `limit` tokens behind it, always fewer than agreed: a copy grows while it holds, and a chance match stays cheap. A
    /// place that runs into the end of the text goes round, as a text that repeats itself does.
    pub fn copy(&mut self, prompt: &[u32], generated: &[u32], limit: usize) -> Option<Copy> {
        let length = prompt.len() + generated.len();
        let at = |index: usize| match index.checked_sub(prompt.len()) {
            None => prompt.get(index).copied(),
            Some(behind) => generated.get(behind).copied(),
        };
        let last = length.checked_sub(1)?;
        self.read_to(last, at);
        let pair = (at(last.checked_sub(1)?)?, at(last)?);
        let mut place = self.newest.get(&pair).copied().unwrap_or(NOWHERE);
        let mut best: Option<(usize, usize)> = None;
        for _ in 0..COPY_MOST_PLACES {
            if place == NOWHERE {
                break;
            }
            let end = place as usize;
            let agreed = (0..COPY_MOST_MATCH.min(end + 1))
                .take_while(|back| at(end - back) == at(last - back))
                .count();
            if best.is_none_or(|(most, _)| agreed > most) {
                best = Some((agreed, end));
            }
            if agreed == COPY_MOST_MATCH {
                break;
            }
            place = self.before.get(end).copied().unwrap_or(NOWHERE);
        }
        let (agreed, end) = best.filter(|(agreed, _)| *agreed >= COPY_LEAST_MATCH)?;
        let round = last - end;
        let tokens: Vec<u32> = (0..limit.min(agreed - 1))
            .map_while(|step| at(end + 1 + step % round))
            .collect();
        (!tokens.is_empty()).then_some(Copy { tokens, agreed })
    }

    /// Takes in the pairs that end before `last`, which names none before itself.
    fn read_to(&mut self, last: usize, at: impl Fn(usize) -> Option<u32>) {
        if self.before.len() > last {
            // (the text was cut back: a recovered request)
            self.newest.clear();
            self.before.clear();
        }
        while self.before.len() < last {
            let end = self.before.len();
            let pair = end
                .checked_sub(1)
                .and_then(|first| Some((at(first)?, at(end)?)));
            let earlier = match (pair, u32::try_from(end)) {
                (Some(pair), Ok(place)) => self.newest.insert(pair, place),
                _ => None,
            };
            self.before.push(earlier.unwrap_or(NOWHERE));
        }
    }
}

/// How often the first token of a match held, and each one behind a token that held: decayed successes and failures.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Held {
    first: (f64, f64),
    then: (f64, f64),
}

impl Held {
    fn record(&mut self, held: usize, proposed: usize) {
        let after = |counts: (f64, f64), held: f64, failed: bool| {
            (
                counts.0 * COPY_RECORD_DECAY + held,
                counts.1 * COPY_RECORD_DECAY + f64::from(u8::from(failed)),
            )
        };
        self.first = after(self.first, f64::from(u8::from(held > 0)), held == 0);
        if held > 0 && proposed > 1 {
            self.then = after(self.then, (held - 1) as f64, held < proposed);
        }
    }
}

/// **How far this request's matches held**, the long ones ([`COPY_LONG_MATCH`]) apart from the short ones.
#[derive(Clone, Debug, PartialEq)]
pub struct CopyRecord {
    long: Held,
    short: Held,
    /// The match whose tokens the text has not reached yet: the generated tokens before it, its tokens, whether it is long.
    open: Option<(usize, Vec<u32>, bool)>,
    /// Whether a long match held here before.
    proven: bool,
}

impl Default for CopyRecord {
    /// A long match is taken to hold until it fails, a short one to fail until it holds.
    fn default() -> Self {
        Self {
            long: Held {
                first: (1.8, 0.2),
                then: (3.6, 0.4),
            },
            short: Held {
                first: (0.0, 2.0),
                then: (1.2, 0.8),
            },
            open: None,
            proven: false,
        }
    }
}

impl CopyRecord {
    /// **Reads what became of the match shown last**, once `generated` has gone past it or differs from it.
    pub fn read(&mut self, generated: &[u32]) {
        let Some((from, tokens, long)) = self.open.take() else {
            return;
        };
        let Some(written) = generated.get(from..) else {
            return;
        };
        let held = tokens
            .iter()
            .zip(written)
            .take_while(|(proposed, wrote)| proposed == wrote)
            .count();
        if held == written.len() && held < tokens.len() {
            self.open = Some((from, tokens, long));
            return;
        }
        let kind = if long {
            &mut self.long
        } else {
            &mut self.short
        };
        kind.record(held, tokens.len());
        self.proven |= long && held > 0;
    }

    /// **Whether nothing but its length speaks for `copy`**: a long match in a text where none held yet. A seat alone follows it,
    /// where a miss costs its own round; beside others every seat pays, and a few plain steps tell as much.
    #[must_use]
    pub fn untried(&self, copy: &Copy) -> bool {
        !self.proven && copy.agreed >= COPY_LONG_MATCH
    }

    /// **A match was found behind `generated` tokens**: it is the next trial, unless one is still open. One at a time, so a
    /// run of tokens counts once.
    pub fn offered(&mut self, generated: usize, copy: &Copy) {
        if self.open.is_none() {
            let long = copy.agreed >= COPY_LONG_MATCH;
            self.open = Some((generated, copy.tokens.clone(), long));
        }
    }

    /// **How likely each token of `copy` is to be kept**: the first `n` of them all held.
    #[must_use]
    pub fn holds(&self, copy: &Copy) -> Vec<f64> {
        let kind = if copy.agreed >= COPY_LONG_MATCH {
            &self.long
        } else {
            &self.short
        };
        let share = |(held, failed): (f64, f64)| {
            if held + failed > 0.0 {
                held / (held + failed)
            } else {
                0.0
            }
        };
        let then = share(kind.then);
        std::iter::successors(Some(share(kind.first)), |held| Some(held * then))
            .take(copy.tokens.len())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{COPY_MOST_MATCH, Copy, CopyRecord, TextIndex};

    fn copy(prompt: &[u32], generated: &[u32], limit: usize) -> Vec<u32> {
        TextIndex::default()
            .copy(prompt, generated, limit)
            .map_or_else(Vec::new, |copy| copy.tokens)
    }

    /// **A copy has fewer tokens than agreed before it**, and one token agreeing is no match.
    ///
    /// **Mutation.** Leave the bound out: the match of six gives all it is allowed.
    #[test]
    fn a_copy_is_shorter_than_what_agreed_before_it() {
        let prompt: Vec<u32> = (100..180).collect();
        let behind =
            |agreed: u32, limit| copy(&prompt, &(100..100 + agreed).collect::<Vec<_>>(), limit);
        assert_eq!(behind(1, 31), []);
        assert_eq!(behind(2, 31), [102]);
        assert_eq!(behind(6, 31), [106, 107, 108, 109, 110]);
        assert_eq!(behind(16, 31).len(), 15);
        assert_eq!(behind(40, 64).len(), COPY_MOST_MATCH - 1);
        assert_eq!(behind(16, 7).len(), 7);
        assert_eq!(behind(16, 0), []);
        assert_eq!(copy(&[], &[], 4), []);
        assert_eq!(copy(&[7], &[], 4), []);
    }

    /// **The place that agrees over most tokens is copied, the newest of equals**, however far back it stands.
    ///
    /// **Mutation.** Take the newest place whatever agrees there: 9 is copied for 3.
    #[test]
    fn the_place_that_agrees_most_is_copied() {
        let mut prompt = vec![1, 2, 5, 6, 3, 4];
        prompt.extend(1_000..21_000);
        prompt.extend([8, 5, 6, 9]);
        assert_eq!(copy(&prompt, &[1, 2, 5, 6], 1), [3]);
        assert_eq!(copy(&[5, 6, 1, 5, 6, 2], &[5, 6], 4), [2]);
    }

    /// **A text that repeats itself is copied past its own end.**
    ///
    /// **Mutation.** Stop at the end of the text: two tokens come back.
    #[test]
    fn a_round_text_is_copied_round() {
        let text: Vec<u32> = (0..24).map(|step| 10 + step % 2).collect();
        assert_eq!(copy(&[], &text, 5), [10, 11, 10, 11, 10]);
    }

    /// **The index read token by token answers as one read at once, and so after the text was cut back.**
    ///
    /// **Mutation.** Keep the index of the longer text: the place it names is past the end.
    #[test]
    fn the_index_follows_the_text() {
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8];
        let text = [1, 2, 3, 4, 9, 1, 2, 3, 4, 5, 6, 7];
        let mut index = TextIndex::default();
        for end in (0..=text.len()).chain([3, 7, 12]) {
            let whole = TextIndex::default().copy(&prompt, &text[..end], 31);
            assert_eq!(index.copy(&prompt, &text[..end], 31), whole, "{end}");
        }
    }

    fn matched(agreed: usize, tokens: &[u32]) -> Copy {
        Copy {
            tokens: tokens.to_vec(),
            agreed,
        }
    }

    /// **A long match is trusted until it fails and a short one from when it held**, each on its own record, whoever wrote the
    /// tokens.
    ///
    /// **Mutations.** One record for both; a trial counted before the text reached its end; a second trial opened inside one.
    #[test]
    fn a_match_is_worth_what_its_kind_held_before() {
        let mut record = CopyRecord::default();
        let (long, short) = (matched(6, &[1, 2, 3]), matched(3, &[1, 2]));
        let first = |record: &CopyRecord, copy: &Copy| record.holds(copy)[0];
        assert!(first(&record, &long) > 0.85);
        assert!(record.untried(&long) && !record.untried(&short));
        assert_eq!(record.holds(&long).len(), 3);
        assert_eq!(first(&record, &short), 0.0);
        // open while the text has not reached its end, and nothing else is tried meanwhile
        record.offered(10, &long);
        let mut text = vec![0; 10];
        text.extend([1, 2]);
        let before = record.clone();
        record.read(&text);
        record.offered(12, &short);
        assert_eq!(record, before);
        // it failed at its third token
        text.push(9);
        record.read(&text);
        assert!(record.holds(&long)[2] < before.holds(&long)[2]);
        assert!(first(&record, &long) > first(&before, &long));
        assert!(!record.untried(&long), "its first tokens held");
        assert_eq!(first(&record, &short), 0.0);
        // three long ones that fail at once are followed no more, and the short ones prove themselves meanwhile
        for _ in 0..3 {
            record.offered(text.len(), &long);
            text.push(8);
            record.read(&text);
            record.offered(text.len(), &short);
            text.extend([1, 2]);
            record.read(&text);
        }
        assert!(first(&record, &long) < 0.5, "{record:?}");
        assert!(first(&record, &short) > 0.6, "{record:?}");
    }

    /// **A text cut back behind an open match says nothing of it.**
    #[test]
    fn a_match_the_text_was_cut_back_from_is_no_trial() {
        let mut record = CopyRecord::default();
        record.offered(5, &matched(6, &[1, 2]));
        record.read(&[0, 0]);
        assert_eq!(record, CopyRecord::default());
    }
}
