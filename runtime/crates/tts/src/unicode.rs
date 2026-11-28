// =============================================================================
// File: unicode.rs
// Description: Unicode compatibility decomposition (NFKD), from a table of this crate's own data: a voice whose indexer holds letters and their marks apart reads a precomposed letter through it.
// Example: assert_eq!(tenta_tts::unicode::nfkd("ą"), "a\u{328}");
// =============================================================================

//! **Why this is here.** A Supertonic voice's indexer holds a letter and its marks as separate ids
//! (`a` and the ogonek, never `ą`), as the release's own pipeline decomposes a text before it looks
//! a character up. A text read without it loses every precomposed letter: of "Dzień dobry", the
//! `ń`.
//!
//! The table is `data/unicode/nfkd.txt`, written from the Unicode Character Database by
//! `evidence/TF-P02-082/scripts/unicode_nfkd_table.py`: every code point whose full compatibility
//! decomposition is not itself, and the canonical combining classes. Hangul syllables are
//! arithmetic and are not in it. The planes past the first are in it too: an indexer holds none of
//! their code points, but some decompose into letters it holds (the mathematical alphabets).

use std::sync::OnceLock;

const TABLE: &str = include_str!("../data/unicode/nfkd.txt");

/// Hangul syllables decompose by arithmetic (Unicode, section 3.12).
const HANGUL_BASE: u32 = 0xAC00;
const HANGUL_LEAD: u32 = 0x1100;
const HANGUL_VOWEL: u32 = 0x1161;
const HANGUL_TRAIL: u32 = 0x11A7;
const HANGUL_VOWELS: u32 = 21;
const HANGUL_TRAILS: u32 = 28;
const HANGUL_SYLLABLES: u32 = 19 * HANGUL_VOWELS * HANGUL_TRAILS;

struct Tables {
    /// A code point and its full decomposition, ascending by code point.
    decompositions: Vec<(u32, Vec<char>)>,
    /// Runs of one non-zero canonical combining class: first, last, class; ascending.
    classes: Vec<(u32, u32, u8)>,
}

fn point(word: &str) -> Option<u32> {
    u32::from_str_radix(word, 16).ok()
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut decompositions = Vec::new();
        let mut classes = Vec::new();
        for line in TABLE.lines() {
            let mut words = line.split(' ');
            match words.next() {
                Some("D") => {
                    let Some(from) = words.next().and_then(point) else {
                        continue;
                    };
                    let to: Vec<char> = words
                        .filter_map(|word| point(word).and_then(char::from_u32))
                        .collect();
                    if !to.is_empty() {
                        decompositions.push((from, to));
                    }
                }
                Some("C") => {
                    let first = words.next().and_then(point);
                    let last = words.next().and_then(point);
                    let class = words.next().and_then(|word| word.parse::<u8>().ok());
                    if let (Some(first), Some(last), Some(class)) = (first, last, class) {
                        classes.push((first, last, class));
                    }
                }
                _ => {}
            }
        }
        Tables {
            decompositions,
            classes,
        }
    })
}

/// The canonical combining class of a character: zero for a starter.
fn class_of(tables: &Tables, c: char) -> u8 {
    let at = u32::from(c);
    let after = tables.classes.partition_point(|run| run.1 < at);
    tables
        .classes
        .get(after)
        .filter(|run| run.0 <= at)
        .map_or(0, |run| run.2)
}

/// **The compatibility decomposition of a text (NFKD)**: every character replaced by its full
/// decomposition, and every run of combining marks put in canonical order.
#[must_use]
pub fn nfkd(text: &str) -> String {
    let tables = tables();
    let mut out: Vec<char> = Vec::with_capacity(text.len());
    for c in text.chars() {
        let at = u32::from(c);
        if (HANGUL_BASE..HANGUL_BASE + HANGUL_SYLLABLES).contains(&at) {
            let index = at - HANGUL_BASE;
            let parts = [
                HANGUL_LEAD + index / (HANGUL_VOWELS * HANGUL_TRAILS),
                HANGUL_VOWEL + index % (HANGUL_VOWELS * HANGUL_TRAILS) / HANGUL_TRAILS,
                HANGUL_TRAIL + index % HANGUL_TRAILS,
            ];
            out.extend(
                parts
                    .into_iter()
                    .filter(|part| *part != HANGUL_TRAIL)
                    .filter_map(char::from_u32),
            );
            continue;
        }
        match tables
            .decompositions
            .binary_search_by_key(&at, |entry| entry.0)
            .ok()
            .and_then(|found| tables.decompositions.get(found))
        {
            Some(entry) => out.extend(entry.1.iter().copied()),
            None => out.push(c),
        }
    }
    // canonical order: a run of marks is sorted by class, marks of one class keeping their order
    let mut start = 0;
    while start < out.len() {
        let run = out.get(start..).map_or(0, |rest| {
            rest.iter()
                .take_while(|c| class_of(tables, **c) != 0)
                .count()
        });
        if run > 1
            && let Some(marks) = out.get_mut(start..start + run)
        {
            marks.sort_by_key(|c| class_of(tables, *c));
        }
        start += run.max(1);
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_of(points: &str) -> String {
        points
            .split(' ')
            .filter(|word| !word.is_empty())
            .map(|word| char::from_u32(point(word).expect("a code point")).expect("a character"))
            .collect()
    }

    /// **The table is whole and the decomposition is the database's.**
    ///
    /// The vectors (`data/unicode/nfkd-vectors.txt`) are texts in the voice's languages and the
    /// decomposition Python's `unicodedata` gives each, written by the same script as the table:
    /// Polish, German, Vietnamese (stacked marks), Korean (arithmetic), Japanese (voiced kana and
    /// half-width forms), Greek, Cyrillic, ligatures and fractions, marks typed out of order,
    /// Arabic, Devanagari, Czech and Slovak, Turkish and Romanian, plain ASCII, and code points past
    /// the first plane (mathematical bold, squared letters, a compatibility ideograph, a musical
    /// symbol that decomposes into marks, an emoji that does not).
    ///
    /// **Mutations (run):** the marks left in the order they were written (the sort removed): the
    /// vector of marks typed out of order fails. A Hangul syllable's trailing consonant kept where
    /// it is the filler: the Korean vector fails.
    #[test]
    fn the_decomposition_is_the_databases() {
        let tables = tables();
        assert_eq!(tables.decompositions.len(), 5_913);
        assert_eq!(tables.classes.len(), 393);
        assert!(tables.decompositions.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(tables.classes.windows(2).all(|w| w[0].1 < w[1].0));
        let mut checked = 0;
        for line in include_str!("../data/unicode/nfkd-vectors.txt").lines() {
            let (text, expected) = line.split_once(" = ").expect("a vector");
            let (text, expected) = (text_of(text), text_of(expected));
            assert_eq!(nfkd(&text), expected, "{text}");
            // a decomposed text is its own decomposition
            assert_eq!(nfkd(&expected), expected, "{text}");
            checked += 1;
        }
        assert_eq!(checked, 16);
    }

    #[test]
    fn a_letter_and_its_mark_come_apart() {
        assert_eq!(nfkd("ą"), "a\u{328}");
        assert_eq!(nfkd("Dzień"), "Dzien\u{301}");
        assert_eq!(nfkd("ł"), "ł");
        assert_eq!(nfkd("한"), "\u{1112}\u{1161}\u{11AB}");
        assert_eq!(nfkd("가"), "\u{1100}\u{1161}");
        assert_eq!(nfkd("ﬁ…"), "fi...");
        assert_eq!(nfkd("😀 ok"), "😀 ok");
        assert_eq!(nfkd("\u{1D407}\u{1D422}"), "Hi");
        assert_eq!(nfkd(""), "");
    }
}
