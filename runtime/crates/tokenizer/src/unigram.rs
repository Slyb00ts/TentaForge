// =============================================================================
// File: unigram.rs
// Description: The Unigram encoder: NFKC, Metaspace words, the best-scoring segmentation of each word.
// Example: Unigram::new(pieces, unk)?.encode("Ala ma kota", &mut ids)
// =============================================================================

//! A Unigram model (`sdadas/polish-reranker-roberta-v3`'s `tokenizer.json`) turns the text between two
//! markers into ids in three steps, as the model's own `tokenizers` pipeline does:
//!
//! 1. its normalizer rewrites the text to Unicode NFKC;
//! 2. its `Metaspace` pre-tokenizer writes every space as U+2581 and splits the text before each
//!    one (`MergedWithNext`, prepending nothing), so a word begins with U+2581 but the first;
//! 3. each word is segmented by the Viterbi search of `tokenizers`' `Unigram::encode_optimized`: at
//!    each character boundary from the left, every piece that begins there (shortest first) offers
//!    the score of the best path that ends where it begins plus its own score to the boundary where
//!    it ends, which takes it only when no path ended there yet or the offer is strictly greater; a
//!    character no piece of its own length covers offers the unknown piece at the lowest score less
//!    ten. The path is read back from the end, and a run of unknown pieces is one unknown id.
//!
//! Two spaces in a row are two words, `▁` and `▁…`: `tokenizers`' `MergedWithNext` split takes each U+2581 as a
//! match of its own and joins only the last of a run to the text after it. The NFKC tables are those of
//! `unicode-normalization` 0.1.25, newer than the fork `tokenizers` links: a character Unicode assigned after that
//! fork's tables (Unicode 9; U+1FBF0..U+1FBF9, segmented digits) normalizes here where the model's own tokenizer
//! leaves it unknown. The owner kept the current tables on 2026-12-01; the differential corpus names the one such row.
//!
//! The scores are `f64`, as the model's file and `tokenizers` keep them: an `f32` score can turn a
//! strict comparison into a tie and change a segmentation.

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

/// `tokenizers`' `K_UNK_PENALTY`: what the unknown piece scores below the lowest piece.
const UNKNOWN_PENALTY: f64 = 10.0;

/// The space `Metaspace` writes.
const METASPACE: char = '\u{2581}';

/// A Unigram vocabulary ready to segment text.
#[derive(Clone, Debug)]
pub(crate) struct Unigram {
    ids: HashMap<String, (u32, f64)>,
    longest: usize,
    unknown: u32,
    unknown_score: f64,
}

/// Why a Unigram vocabulary was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum UnigramRefusal {
    /// The vocabulary holds no piece.
    Empty,
    /// The unknown id names no piece.
    UnknownOutside,
    /// A score is not a finite number.
    Score(u32),
    /// Two ids spell the same piece.
    Duplicate(u32),
}

impl Unigram {
    /// `pieces` are `(spelling, score, admitted)` in id order; `unknown` is the id a character no piece covers
    /// becomes. Every score counts toward the unknown piece's (the lowest less ten, as `tokenizers` takes it
    /// over its whole vocabulary); only an admitted piece is offered in a word.
    pub(crate) fn new(
        pieces: &[(String, f64, bool)],
        unknown: u32,
    ) -> Result<Self, UnigramRefusal> {
        if pieces.is_empty() {
            return Err(UnigramRefusal::Empty);
        }
        if unknown as usize >= pieces.len() {
            return Err(UnigramRefusal::UnknownOutside);
        }
        let mut ids = HashMap::with_capacity(pieces.len());
        let mut longest = 0;
        let mut lowest = f64::INFINITY;
        for (id, (spelling, score, admitted)) in (0_u32..).zip(pieces) {
            if !score.is_finite() {
                return Err(UnigramRefusal::Score(id));
            }
            lowest = lowest.min(*score);
            if !admitted {
                continue;
            }
            if ids.insert(spelling.clone(), (id, *score)).is_some() {
                return Err(UnigramRefusal::Duplicate(id));
            }
            longest = longest.max(spelling.len());
        }
        Ok(Self {
            ids,
            longest,
            unknown,
            unknown_score: lowest - UNKNOWN_PENALTY,
        })
    }

    /// Encodes one text fragment (the text between two markers), appending its ids.
    pub(crate) fn encode(&self, fragment: &str, output: &mut Vec<u32>) {
        let normalized: String = fragment
            .nfkc()
            .map(|c| if c == ' ' { METASPACE } else { c })
            .collect();
        let mut start = 0;
        for (at, c) in normalized.char_indices() {
            if c == METASPACE && at > start {
                self.segment(&normalized[start..at], output);
                start = at;
            }
        }
        if start < normalized.len() {
            self.segment(&normalized[start..], output);
        }
    }

    /// The best-scoring segmentation of one word ([`Self::encode`]'s step 3).
    fn segment(&self, word: &str, output: &mut Vec<u32>) {
        // best[end] = (score, where the piece ending at `end` begins, its id); `None` where no path ends
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; word.len() + 1];
        let mut start = 0;
        while start < word.len() {
            let before = if start == 0 {
                0.0
            } else {
                // a boundary every earlier step reached: a character always offers at least the unknown piece
                best[start].map_or(0.0, |(score, _, _)| score)
            };
            let width = word[start..].chars().next().map_or(1, char::len_utf8);
            let mut single = false;
            let mut end = start;
            for c in word[start..].chars() {
                end += c.len_utf8();
                if end - start > self.longest {
                    break;
                }
                if let Some(&(id, score)) = self.ids.get(&word[start..end]) {
                    let offer = before + score;
                    if best[end].is_none_or(|(held, _, _)| offer > held) {
                        best[end] = Some((offer, start, id));
                    }
                    single |= end - start == width;
                }
            }
            if !single {
                let offer = before + self.unknown_score;
                let end = start + width;
                if best[end].is_none_or(|(held, _, _)| offer > held) {
                    best[end] = Some((offer, start, self.unknown));
                }
            }
            start += width;
        }
        let mut reversed = Vec::new();
        let mut end = word.len();
        let mut in_unknown = false;
        while end > 0 {
            let Some((_, start, id)) = best[end] else {
                break;
            };
            // a run of unknown pieces is one unknown id (`fuse_unk`)
            if id == self.unknown {
                if !in_unknown {
                    reversed.push(id);
                }
                in_unknown = true;
            } else {
                reversed.push(id);
                in_unknown = false;
            }
            end = start;
        }
        output.extend(reversed.into_iter().rev());
    }
}

#[cfg(test)]
mod tests {
    use super::{Unigram, UnigramRefusal};

    fn vocabulary(pieces: &[(&str, f64)]) -> Vec<(String, f64, bool)> {
        pieces
            .iter()
            .map(|(text, score)| ((*text).to_owned(), *score, true))
            .collect()
    }

    /// **The best path wins, a tie keeps the first offer, and unknown runs fuse**: a hand vocabulary
    /// where the two-piece path outscores the whole word, two paths that tie, and two characters no
    /// piece covers.
    ///
    /// **Mutation.** Take an offer on a tie (`>=`), drop the unknown fusion, or prepend U+2581 to the
    /// first word: a row below fails.
    #[test]
    fn the_best_segmentation_with_ties_and_unknowns() {
        let pieces = vocabulary(&[
            ("<unk>", 0.0),
            ("\u{2581}ab", -5.0),
            ("\u{2581}a", -1.0),
            ("b", -1.0),
            ("ab", -2.0),
            ("a", -1.0),
            ("c", -3.0),
            ("\u{2581}", -4.0),
        ]);
        let unigram = Unigram::new(&pieces, 0).expect("vocabulary");
        let mut ids = Vec::new();
        // "▁ab": ▁a + b (-2) beats ▁ab (-5)
        unigram.encode(" ab", &mut ids);
        assert_eq!(ids, [2, 3]);
        // "ab" (no prefix): ab (-2) is offered to the end from 0, a + b (-2) ties it from 1: the first offer stays
        ids.clear();
        unigram.encode("ab", &mut ids);
        assert_eq!(ids, [4]);
        // two unknown characters fuse into one unknown id between known pieces
        ids.clear();
        unigram.encode("cxyc", &mut ids);
        assert_eq!(ids, [6, 0, 6]);
        // NFKC: a full-width 'a' is 'a'
        ids.clear();
        unigram.encode("\u{ff41}", &mut ids);
        assert_eq!(ids, [5]);
        assert_eq!(
            Unigram::new(&pieces, 9).err(),
            Some(UnigramRefusal::UnknownOutside)
        );
    }
}

#[cfg(test)]
mod polish_reranker {
    use super::Unigram;

    /// `sdadas/polish-reranker-roberta-v3`'s `tokenizer.json` at revision `8943df3d…`, pinned by its SHA-256.
    fn tokenizer_file() -> &'static str {
        tenta_test_models::path("polish-reranker-roberta-v3/tokenizer.json")
    }
    const TOKENIZER_SHA256: &str =
        "5220e6ece9473a6e3ccd333b33e75d81a9487c90d6da13bfb4b23b076cd4b239";
    const PAIRS: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/polish-reranker-pairs-v1.tsv"
    );

    /// The file's pieces, every one offered: the reference texts hold no special spelling.
    fn admitted(pieces: &[(String, f64)]) -> Vec<(String, f64, bool)> {
        pieces
            .iter()
            .map(|(text, score)| (text.clone(), *score, true))
            .collect()
    }

    fn unescape(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('t') => out.push('\t'),
                    Some('n') => out.push('\n'),
                    Some(other) => out.push(other),
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    /// **The Polish reranker's pairs tokenize to the model's own ids**: each pair of the frozen
    /// reference, framed `<s>query</s></s>document</s>` as `RobertaProcessing` frames it, encodes
    /// query and document as two fragments to the ids `transformers` gave. Skipped where the file is absent.
    ///
    /// **Mutation.** Prepend U+2581 to a fragment, skip NFKC, or take an offer on a tie: a pair differs.
    #[test]
    fn the_reference_pairs_encode_to_the_models_ids() {
        use sha2::{Digest, Sha256};
        let Ok(bytes) = std::fs::read(tokenizer_file()) else {
            eprintln!(
                "skipped: the Polish reranker's tokenizer.json is not present at {}",
                tokenizer_file()
            );
            return;
        };
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(digest, TOKENIZER_SHA256, "the pinned tokenizer.json");
        let file =
            tenta_model_formats::read_hf_unigram_tokenizer(&bytes).expect("the Unigram tokenizer");
        let unigram = Unigram::new(&admitted(&file.pieces), file.unk_id).expect("the vocabulary");
        let (bos, eos) = (0_u32, 2_u32);
        let mut rows = 0;
        for line in std::fs::read_to_string(PAIRS).expect("the pairs").lines() {
            if line.starts_with('#') {
                continue;
            }
            let mut fields = line.split('\t');
            let (Some(query), Some(document), Some(want)) =
                (fields.next(), fields.next(), fields.next())
            else {
                panic!("a row of three fields: {line}");
            };
            let want: Vec<u32> = want
                .split(',')
                .map(|id| id.parse().expect("an id"))
                .collect();
            let mut ids = vec![bos];
            unigram.encode(&unescape(query), &mut ids);
            ids.extend([eos, eos]);
            unigram.encode(&unescape(document), &mut ids);
            ids.push(eos);
            assert_eq!(ids, want, "{query} / {document}");
            rows += 1;
        }
        assert_eq!(rows, 13);
    }

    /// The converted GGUF (`convert-safetensors --profile polish-reranker-roberta-v3`), its tokenizer read back
    /// through the frozen contract, as serving admits it.
    fn converted_tokenizer() -> Option<crate::Tokenizer> {
        use crate::{
            Tokenizer, TokenizerConstruction, TokenizerConstructionOutcome,
            TokenizerConstructionPurpose, TokenizerOpenInput, VocabularyLimits,
        };
        let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: the converted Polish reranker is not present at {path}");
            return None;
        }
        let mut body = TokenizerConstruction::prepare(
            TokenizerOpenInput::prepare(path.into(), tenta_model_formats::GgufLimits::default()),
            tenta_model_formats::FrozenModelProfile::PolishRerankerRobertaV3F32,
            TokenizerConstructionPurpose::Tokenizer {
                vocabulary_limits: VocabularyLimits::default(),
            },
        );
        assert!(
            Tokenizer::open_frozen(&mut body),
            "the converted tokenizer: {:?}",
            body.refusal()
        );
        let TokenizerConstructionOutcome::TokenizerReady(ready) = body.into_ready() else {
            panic!("the converted tokenizer did not become ready");
        };
        Some(ready.tokenizer().expect("the ready tokenizer").clone())
    }

    /// **The converted file's tokenizer frames a pair as the model's own does**: `query</s></s>document`, its two
    /// markers parsed as markup, framed `<s> … </s>` by the file's own declarations, is the reference's ids for every
    /// pair.
    #[test]
    fn the_converted_files_tokenizer_frames_the_reference_pairs() {
        let Some(tokenizer) = converted_tokenizer() else {
            return;
        };
        let mut rows = 0;
        for line in std::fs::read_to_string(PAIRS).expect("the pairs").lines() {
            if line.starts_with('#') {
                continue;
            }
            let mut fields = line.split('\t');
            let (Some(query), Some(document), Some(want)) =
                (fields.next(), fields.next(), fields.next())
            else {
                panic!("a row of three fields: {line}");
            };
            let want: Vec<u32> = want
                .split(',')
                .map(|id| id.parse().expect("an id"))
                .collect();
            let text = format!("{}</s></s>{}", unescape(query), unescape(document));
            let ids = tokenizer
                .encode(text.as_bytes(), crate::EncodeOptions::as_model_declares())
                .expect("the pair encodes");
            assert_eq!(ids, want, "{query} / {document}");
            rows += 1;
        }
        assert_eq!(rows, 13);
    }

    const CORPUS: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/polish-reranker-unigram-corpus-v1.tsv"
    );

    /// Two segmented digits (Unicode 13): NFKC writes them `12` here, `tokenizers`' Unicode 9 tables leave them unknown.
    const KNOWN_NEWER_UNICODE: &str = "\u{1FBF1}\u{1FBF2}";

    /// The rows of the differential corpus whose ids differ, under the file's scores or under them rounded to `f32`.
    fn corpus_misses(round_to_f32: bool) -> Option<Vec<String>> {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(tokenizer_file()).ok()?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(digest, TOKENIZER_SHA256, "the pinned tokenizer.json");
        let mut file =
            tenta_model_formats::read_hf_unigram_tokenizer(&bytes).expect("the Unigram tokenizer");
        if round_to_f32 {
            for (_, score) in &mut file.pieces {
                *score = f64::from(*score as f32);
            }
        }
        let unigram = Unigram::new(&admitted(&file.pieces), file.unk_id).expect("the vocabulary");
        let mut misses = Vec::new();
        let mut rows = 0;
        for line in std::fs::read_to_string(CORPUS).expect("the corpus").lines() {
            if line.starts_with('#') {
                continue;
            }
            let (text, want) = line.rsplit_once('\t').expect("two fields");
            let want: Vec<u32> = want
                .split(',')
                .filter(|id| !id.is_empty())
                .map(|id| id.parse().expect("an id"))
                .collect();
            rows += 1;
            let mut ids = Vec::new();
            unigram.encode(&unescape(text), &mut ids);
            // the owner's decision of 2026-12-01: NFKC follows current Unicode, not `tokenizers`' Unicode 9 tables
            if text == KNOWN_NEWER_UNICODE {
                assert_eq!(
                    (ids.as_slice(), want.as_slice()),
                    ([6103_u32].as_slice(), [3_u32].as_slice())
                );
                continue;
            }
            if ids != want {
                misses.push(format!("{text}: {ids:?} != {want:?}"));
            }
        }
        assert_eq!(rows, 442, "the corpus's rows");
        Some(misses)
    }

    /// **The differential corpus** (`tokenizers` 0.22.2 on the model's file, 442 texts: the reference pairs' words
    /// shuffled, doubled spaces, upper case, and edge texts) encodes to the model's own ids but for one row of characters
    /// newer than its Unicode 9 tables, under the file's `f64`
    /// scores and under the same scores rounded to `f32`.
    #[test]
    fn the_differential_corpus_encodes_to_the_models_ids() {
        for round_to_f32 in [false, true] {
            let Some(misses) = corpus_misses(round_to_f32) else {
                eprintln!("skipped: the Polish reranker's tokenizer.json is not present");
                return;
            };
            assert!(misses.is_empty(), "f32 scores {round_to_f32}: {misses:#?}");
        }
    }
}
