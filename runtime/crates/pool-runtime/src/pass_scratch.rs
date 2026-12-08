// =============================================================================
// File: pass_scratch.rs
// Description: The wide prompt word's pass scratch as a record of P (the coordinator's design of 2026-12-08, ADR-0067 note
//              of 2026-12-08): the bytes a device states for each word past its floor, the bytes a seating at a word must
//              find beside its promise, and the rows the region mapped now lets one pass carry. The region itself is a
//              pool-scoped record of PoolRecords (RecordKind::PassScratch); which seats lean on it is SeatLanes'.
// Example: let beside = words.beside_a_seating(1024, records.pass_scratch().map_or(0, |(_, b, _)| b.reserve));
// =============================================================================

//! **What the record is.** A prompt pass of `W` rows needs step buffers of `W` rows. The working set keeps them for the
//! floor word alone (the permanent scratch); the rows past the floor are mapped from `P` while a seat seated at a wider
//! word writes its prompt, and go back when none does (kept as the one spare until a room road asks for it). A pass is
//! never wider than the rows mapped: a device whose region is not mapped runs a wider chunk as passes of the floor's
//! rows, the same bits a row (a row's bits do not depend on the pass that carries it).
//!
//! **What stays the device's**: the map itself (NVIDIA's growable step-buffer tails), its zeroing and its wait for the
//! work that reads the rows before an unmap. This module states the rule and the arithmetic, backend-neutral.

use crate::records::{RecordPart, RecordPlace};

/// **The bytes the pass scratch takes for each prompt word past the floor**, as the device states them (its step
/// buffers at the word's rows less at the floor's, in whole granules).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassScratchWords {
    floor: usize,
    /// `(word, bytes)` past the floor, by word ascending, each with bytes.
    words: Vec<(usize, u64)>,
}

impl PassScratchWords {
    /// **The words a device states past `floor`**: each `(word, bytes)` wider than the floor with bytes is kept, by word
    /// ascending (a word named twice keeps its larger bytes).
    #[must_use]
    pub fn new(floor: usize, words: impl IntoIterator<Item = (usize, u64)>) -> Self {
        let mut kept: Vec<(usize, u64)> = words
            .into_iter()
            .filter(|&(word, bytes)| word > floor && bytes > 0)
            .collect();
        kept.sort_unstable();
        kept.dedup_by(|later, earlier| {
            if later.0 == earlier.0 {
                earlier.1 = earlier.1.max(later.1);
                true
            } else {
                false
            }
        });
        Self { floor, words: kept }
    }

    /// The floor word: the rows the permanent scratch holds.
    #[must_use]
    pub const fn floor(&self) -> usize {
        self.floor
    }

    /// Whether any word past the floor takes a record (none: every pass fits the permanent scratch).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The words past the floor and their bytes, by word ascending.
    #[must_use]
    pub fn words(&self) -> &[(usize, u64)] {
        &self.words
    }

    /// **The bytes a pass of `word` rows takes past the permanent scratch**: zero at or below the floor, the narrowest
    /// stated word that holds it otherwise (the widest's past every stated word).
    #[must_use]
    pub fn bytes_at(&self, word: usize) -> u64 {
        if word <= self.floor {
            return 0;
        }
        self.words
            .iter()
            .find(|(stated, _)| *stated >= word)
            .or_else(|| self.words.last())
            .map_or(0, |(_, bytes)| *bytes)
    }

    /// **The bytes a seating at `word` must find beside its promise** while a region of `mapped` bytes stands (held or
    /// spare): what the region lacks of the word's, zero where it holds the word already.
    #[must_use]
    pub fn beside_a_seating(&self, word: usize, mapped: u64) -> u64 {
        self.bytes_at(word).saturating_sub(mapped)
    }

    /// **The rows one pass may carry with a region of `mapped` bytes**: the widest stated word whose bytes it holds, the
    /// floor with none.
    #[must_use]
    pub fn pass_rows(&self, mapped: u64) -> usize {
        self.words
            .iter()
            .rev()
            .find(|(_, bytes)| *bytes <= mapped)
            .map_or(self.floor, |(word, _)| *word)
    }

    /// **The record's one part for `word`**: a card part of [`Self::bytes_at`] bytes on the pool's first card.
    #[must_use]
    pub fn parts(&self, word: usize) -> [RecordPart; 1] {
        [RecordPart {
            place: RecordPlace::Card(0),
            bytes: self.bytes_at(word),
        }]
    }

    /// **The start line's words**: `floor=<rows> <word>=<bytes> ...`, the bytes a seating at each offered word past the
    /// floor takes from `P`.
    #[must_use]
    pub fn line(&self) -> String {
        let mut line = format!("floor={}", self.floor);
        for (word, bytes) in &self.words {
            line.push_str(&format!(" {word}={bytes}"));
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words() -> PassScratchWords {
        PassScratchWords::new(256, [(1024, 1_200), (512, 400), (256, 9), (2048, 0)])
    }

    #[test]
    fn only_the_words_past_the_floor_with_bytes_are_kept_in_order() {
        assert_eq!(words().words(), &[(512, 400), (1024, 1_200)]);
        assert_eq!(
            PassScratchWords::new(256, [(512, 1), (512, 3)]).words(),
            &[(512, 3)]
        );
        assert!(PassScratchWords::new(1024, [(512, 400)]).is_empty());
    }

    #[test]
    fn a_word_takes_the_narrowest_stated_word_that_holds_it() {
        let words = words();
        assert_eq!(words.bytes_at(256), 0);
        assert_eq!(words.bytes_at(100), 0);
        assert_eq!(words.bytes_at(300), 400);
        assert_eq!(words.bytes_at(512), 400);
        assert_eq!(words.bytes_at(1024), 1_200);
        assert_eq!(words.bytes_at(4096), 1_200);
    }

    #[test]
    fn a_seating_finds_only_what_the_standing_region_lacks() {
        let words = words();
        assert_eq!(words.beside_a_seating(1024, 0), 1_200);
        assert_eq!(words.beside_a_seating(1024, 400), 800);
        assert_eq!(words.beside_a_seating(512, 1_200), 0);
        assert_eq!(words.beside_a_seating(256, 0), 0);
    }

    #[test]
    fn a_pass_is_no_wider_than_the_rows_mapped() {
        let words = words();
        assert_eq!(words.pass_rows(0), 256);
        assert_eq!(words.pass_rows(399), 256);
        assert_eq!(words.pass_rows(400), 512);
        assert_eq!(words.pass_rows(1_199), 512);
        assert_eq!(words.pass_rows(1_200), 1024);
        assert_eq!(words.line(), "floor=256 512=400 1024=1200");
    }
}
