// =============================================================================
// File: draft_vocabulary.rs
// Description: The part of the target's vocabulary a drafter's head reads while a seat's text stays in it: the table of the vocabularies that have one, a seat's count of tokens inside it, and the ranges of head rows a draft pass runs.
// Example: let part = DraftVocabulary::of(248_320); inside = part.map_or(0, |part| part.inside_after(inside, tokens));
// =============================================================================

//! A draft is only ever checked by the target, so a drafter that proposes from fewer words moves no answer: it reads fewer
//! rows of the head and loses the words outside them. (The idea is Splash's: its Qwen drafts read the rows of the English,
//! Chinese and chat tokens while a step's text stays in them.)

/// The tokens in a row that lie in a vocabulary's part before a draft reads that part alone.
pub const TEXT_WINDOW: usize = 64;

/// **The words a drafter proposes from while its seat's text holds no other**: the vocabulary's first `leading` and those
/// from `trailing` to its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftVocabulary {
    /// The words of the whole vocabulary.
    pub vocabulary: u32,
    /// The first words the part holds.
    pub leading: u32,
    /// The word from which it holds every one again.
    pub trailing: u32,
}

/// **The vocabularies with a part**, keyed by their number of words. Qwen's 248,320: its words of English and of code
/// stand first, by frequency, the Chinese ones from 95,726 on (1 of its 55,328 words with a Han character lies below), then
/// the other scripts; its control tokens are the last 276. Both ends are whole groups of 128 rows, or of 32 behind.
const PARTS: [DraftVocabulary; 1] = [DraftVocabulary {
    vocabulary: 248_320,
    leading: 95_744,
    trailing: 248_000,
}];

impl DraftVocabulary {
    /// The part of a vocabulary of `words`, where the table names one.
    #[must_use]
    pub fn of(words: usize) -> Option<Self> {
        PARTS
            .into_iter()
            .find(|part| part.vocabulary as usize == words)
    }

    /// Whether the part holds `token`.
    #[must_use]
    pub const fn holds(&self, token: u32) -> bool {
        token < self.leading || token >= self.trailing
    }

    /// **How many of a seat's last tokens lie in the part in a row**, `inside` before `tokens` came.
    #[must_use]
    pub fn inside_after(&self, inside: usize, tokens: &[u32]) -> usize {
        match tokens.iter().rposition(|token| !self.holds(*token)) {
            Some(last) => tokens.len() - last - 1,
            None => inside.saturating_add(tokens.len()),
        }
    }

    /// Whether a seat proposes from the part alone: its last [`TEXT_WINDOW`] tokens and its anchor lie there.
    #[must_use]
    pub const fn serves(&self, inside: usize, anchor: u32) -> bool {
        inside >= TEXT_WINDOW && self.holds(anchor)
    }
}

/// **The rows of the head one draft pass reads**, `(first, count)` each, and whether a seat that proposes from the part
/// alone reads the range.
type HeadRange = ((u32, u32), bool);

/// **The ranges of a pass over a vocabulary of `words`**: the part's two where every seat proposes from it (`whole` not),
/// those two and the words between them where any seat does not, and the one whole head where the vocabulary has no part. A
/// seat's words come from its own ranges whatever the other seats read, so its draft is the one it makes alone.
#[must_use]
pub fn head_ranges(words: u32, part: Option<DraftVocabulary>, whole: bool) -> Vec<HeadRange> {
    let Some(part) = part else {
        return vec![((0, words), true)];
    };
    let mut ranges = vec![
        ((0, part.leading), true),
        ((part.trailing, words - part.trailing), true),
    ];
    if whole {
        ranges.push(((part.leading, part.trailing - part.leading), false));
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The ranges of a pass hold each word once**, the part's words in the ranges a seat inside it reads and no others.
    #[test]
    fn the_ranges_hold_every_word_once() {
        for part in PARTS {
            assert_eq!(DraftVocabulary::of(part.vocabulary as usize), Some(part));
            assert!(part.leading < part.trailing && part.trailing < part.vocabulary);
            assert!(part.leading.is_multiple_of(32) && part.trailing.is_multiple_of(32));
            let ranges = head_ranges(part.vocabulary, Some(part), true);
            let mut held = vec![0_u8; part.vocabulary as usize];
            for ((first, count), narrow) in &ranges {
                for word in *first..first + count {
                    held[word as usize] += 1;
                    assert_eq!(part.holds(word), *narrow, "word {word}");
                }
            }
            assert!(held.iter().all(|times| *times == 1));
            assert_eq!(
                head_ranges(part.vocabulary, Some(part), false),
                ranges[..2].to_vec()
            );
        }
        assert_eq!(DraftVocabulary::of(262_144), None);
        assert_eq!(head_ranges(7, None, false), vec![((0, 7), true)]);
    }

    /// **A seat leaves the part at its first token outside it and is back after a window of tokens inside.**
    #[test]
    fn a_seat_is_back_after_a_window_inside() {
        let part = PARTS[0];
        let mut inside = part.inside_after(0, &[5; TEXT_WINDOW - 1]);
        assert!(!part.serves(inside, 7));
        inside = part.inside_after(inside, &[part.trailing]);
        assert!(part.serves(inside, 7) && !part.serves(inside, part.leading));
        inside = part.inside_after(inside, &[1, part.leading, 2, 3]);
        assert_eq!(inside, 2);
        inside = part.inside_after(inside, &[]);
        assert_eq!(inside, 2);
        assert!(!part.serves(inside, 7));
        inside = part.inside_after(inside, &[9; TEXT_WINDOW - 2]);
        assert!(part.serves(inside, 7));
    }
}
