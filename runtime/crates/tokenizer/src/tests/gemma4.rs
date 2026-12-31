// =============================================================================
// File: gemma4.rs
// Description: The gemma4 tokenizer (TF-P02-089): hand-built vocabularies, the differential corpus and Gemma 4 E2B's chat and newline corpora.
// Example: cargo test -p tenta-tokenizer gemma4
// =============================================================================

//! Two halves. The hand-built vocabularies below are small enough that every expected id is worked
//! out on paper, and each one carries the mutation it was seen to catch. The last two tests read
//! EmbeddingGemma 2's own GGUF and check every string of the committed differential corpus against
//! both oracles' ids — the model's `tokenizer.json` through `tokenizers`, and llama.cpp's reading of
//! the same GGUF — and are skipped, with a note, on a machine that does not hold the file. The last
//! two read Gemma 4 E2B's chat GGUF through its frozen profile and hold the same corpus and a chat
//! corpus rendered by the file's own template to llama.cpp's ids on that file, skipped the same way.
//! The newline corpus holds the same file to both oracles' ids around runs of newlines and over a
//! long document of repository files.

use super::{Builder, CONTROL, USER_DEFINED};
use crate::contract::{ContractConstruction, ContractRule, TokenizerContract};
use crate::decode::DecodeOptions;
use crate::error::TokenizerError;
use crate::source::{RawVocabularyConstruction, VocabularyLimits, read_vocabulary};
use crate::tokenizer::{
    AddedTokens, EncodeOptions, PromptText, SpecialTokenParsing, Tokenizer, TokenizerAlgorithm,
    TokenizerConstruction, TokenizerConstructionPurpose,
};
use crate::vocabulary::TokenKind;
use sha2::{Digest, Sha256};
use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome, ReleasePin,
    releases,
};

const PAD: u32 = 0;
const EOS: u32 = 1;
const BOS: u32 = 2;
const TURN: u32 = 3;
/// The first of the 256 `<0xNN>` byte tokens; byte `b` is `BYTES + b`.
const BYTES: u32 = 4;
const SPACE: u32 = 260;
const A: u32 = 261;
const B: u32 = 262;
const C: u32 = 263;
const AB: u32 = 264;
const BC: u32 = 265;
const SPACE_A: u32 = 266;
const TWO_SPACES: u32 = 267;
const NEWLINE: u32 = 268;
const TWO_NEWLINES: u32 = 269;

/// A `gemma4` vocabulary laid out like EmbeddingGemma 2's, small enough to reason about.
///
/// Markers first, then the 256 byte tokens, then the text pieces. Every score is −1000, as every
/// score in the real file is, so nothing here can be reached by merging on score. The merges are
/// ranked so that rank order and position order disagree on `abc`: `b c` (rank 0) merges before
/// `a b` (rank 1), although `ab` is to the left.
fn vocabulary() -> Builder {
    Builder::gemma4()
        .token(b"<pad>", CONTROL, -1000.0)
        .token(b"<eos>", CONTROL, -1000.0)
        .token(b"<bos>", CONTROL, -1000.0)
        .token(b"<|turn>", USER_DEFINED, -1000.0)
        .byte_fallback()
        .text("\u{2581}", -1000.0)
        .text("a", -1000.0)
        .text("b", -1000.0)
        .text("c", -1000.0)
        .text("ab", -1000.0)
        .text("bc", -1000.0)
        .text("\u{2581}a", -1000.0)
        .text("\u{2581}\u{2581}", -1000.0)
        .text("\n", -1000.0)
        .text("\n\n", -1000.0)
        .merge("b", "c")
        .merge("a", "b")
        .merge("\u{2581}", "a")
        .merge("\u{2581}", "\u{2581}")
        .merge("\n", "\n")
        .special_ids(BOS, EOS)
}

/// A marker is held where one control token or one the file adds spells it: a text piece that spells the same bytes is text,
/// and so is a marker of several tokens.
#[test]
fn a_marker_is_held_only_as_a_token_that_spells_no_text() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    let vocabulary = tokenizer.vocabulary();
    assert!(vocabulary.holds_marker("<eos>"), "a control token");
    assert!(vocabulary.holds_marker("<|turn>"), "one the file adds");
    assert!(!vocabulary.holds_marker("ab"), "a text piece");
    assert!(!vocabulary.holds_marker("abc"), "two text pieces");
    assert!(!vocabulary.holds_marker("<think>"), "no token at all");
}

fn ids(tokenizer: &Tokenizer, text: &[u8]) -> Vec<u32> {
    tokenizer
        .encode(text, EncodeOptions::without_framing())
        .expect("an encode")
}

/// **Mutation caught (`gemma4.rs`): `merge_by_rank` replaced with `spm::encode` over the same
/// escaped bytes**, the SentencePiece merge by score. Every score is −1000, so the score merge
/// breaks the tie by position and takes `ab` first: `abc` became `[ab, c]` and the first assertion
/// failed. The real file's scores are all −1000 too, which is why `gemma4` cannot be run as the
/// `llama`/`default` algorithm: the corpus test failed on 322 strings, the Polish eval query
/// among them.
#[test]
fn gemma4_merges_by_rank_and_not_by_score_or_position() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(tokenizer.algorithm(), TokenizerAlgorithm::Gemma4);
    assert_eq!(ids(tokenizer, b"abc"), vec![A, BC], "b c ranks before a b");
    assert_eq!(ids(tokenizer, b"ab"), vec![AB]);
    assert_eq!(ids(tokenizer, b"cab"), vec![C, AB]);
    // Equal ranks go to the leftmost pair.
    assert_eq!(ids(tokenizer, b"\n\n\n"), vec![TWO_NEWLINES, NEWLINE]);
}

/// **Mutation caught (`gemma4.rs`): a space prepended to every fragment before the escape**, the
/// `add_space_prefix` behaviour of the `llama`/`default` path. `ab` became `[▁, ab]` and the first
/// assertion failed; the corpus test failed on 2,802 of its 2,851 strings.
#[test]
fn gemma4_writes_spaces_as_u2581_and_adds_no_prefix_space() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(ids(tokenizer, b"ab"), vec![AB], "no prefix space");
    assert_eq!(ids(tokenizer, b" a"), vec![SPACE_A], "the space is U+2581");
    assert_eq!(ids(tokenizer, b"a b"), vec![A, SPACE, B]);
    // No split at the escaped space: the merge `▁ a` crosses what would be a word boundary, and
    // ranks before `▁ ▁`, so two spaces before `a` are `▁` + `▁a`, not `▁▁` + `a`.
    assert_eq!(ids(tokenizer, b"  a"), vec![SPACE, SPACE_A]);
    // Trailing spaces are kept, and merge like any other pair.
    assert_eq!(ids(tokenizer, b"a  "), vec![A, TWO_SPACES]);
}

/// **llama.cpp's cut at newline runs** (`gemma4.rs` step 2), on a vocabulary where the cut changes
/// the ids, as Gemma 4's own does not: `a\n` is a token and `a \n` a rule, but `a` and `\n` stand in
/// two runs; `\n\n\n` is a token no rule reaches, and a run the vocabulary holds whole is that token.
///
/// **Mutations caught (`gemma4.rs`): the cut removed**, the fragment merged as one word: `a\nb`
/// became `[a\n, b]` and the first assertion failed. **The whole-run token check deleted**: `\n\n\n`
/// became `[\n\n, \n]` and the second assertion failed. Neither changes an id of the E2B corpora.
#[test]
fn gemma4_cuts_at_newline_runs_and_takes_a_whole_run_token_as_llama_cpp_does() {
    const A: u32 = 259;
    const B: u32 = 260;
    const NEWLINE: u32 = 261;
    const TWO_NEWLINES: u32 = 262;
    const THREE_NEWLINES: u32 = 263;
    let original = Builder::gemma4()
        .token(b"<pad>", CONTROL, -1000.0)
        .token(b"<eos>", CONTROL, -1000.0)
        .token(b"<bos>", CONTROL, -1000.0)
        .byte_fallback()
        .text("a", -1000.0)
        .text("b", -1000.0)
        .text("\n", -1000.0)
        .text("\n\n", -1000.0)
        .text("\n\n\n", -1000.0)
        .text("a\n", -1000.0)
        .merge("\n", "\n")
        .merge("a", "\n")
        .special_ids(2, 1)
        .build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(ids(tokenizer, b"a\nb"), vec![A, NEWLINE, B]);
    assert_eq!(ids(tokenizer, b"\n\n\n"), vec![THREE_NEWLINES]);
    assert_eq!(ids(tokenizer, b"a\n\n\nb"), vec![A, THREE_NEWLINES, B]);
    // A run no token holds whole is merged on its own: equal ranks go to the leftmost pair.
    assert_eq!(
        ids(tokenizer, b"\n\n\n\n"),
        vec![TWO_NEWLINES, TWO_NEWLINES]
    );
    assert_eq!(
        ids(tokenizer, b"\n\n\n\n\n"),
        vec![TWO_NEWLINES, TWO_NEWLINES, NEWLINE]
    );
}

/// **Mutation caught (`gemma4.rs`): the byte-fallback loop deleted**, so a piece with no token
/// produced nothing. `aé` became `[a]` and the first assertion failed; the corpus test failed on
/// 1,894 strings. **Mutation caught (`vocabulary.rs`): the byte table chosen by `merge_count`
/// rather than by the spelling kind**, which gives a `gemma4` contract the byte-level alphabet
/// table: encoding `aé` was refused with `ByteWithoutFallback(0xC3)`, the refusal below, and the
/// first assertion's encode panicked.
#[test]
fn gemma4_spells_a_character_no_piece_covers_with_its_byte_tokens() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(
        ids(tokenizer, "aé".as_bytes()),
        vec![A, BYTES + 0xC3, BYTES + 0xA9]
    );
    assert_eq!(
        ids(tokenizer, "😀".as_bytes()),
        vec![BYTES + 0xF0, BYTES + 0x9F, BYTES + 0x98, BYTES + 0x80]
    );

    // Without the byte tokens a character with no piece is refused, not dropped.
    let holed = Builder::gemma4()
        .token(b"<eos>", CONTROL, -1000.0)
        .token(b"<bos>", CONTROL, -1000.0)
        .text("a", -1000.0)
        .special_ids(1, 0)
        .build();
    let holed = holed.tokenizer().expect("a vocabulary without byte tokens");
    assert_eq!(
        holed.encode("aé".as_bytes(), EncodeOptions::without_framing()),
        Err(TokenizerError::ByteWithoutFallback(0xC3))
    );
}

/// **Mutation caught (`tokenizer.rs`): the end-of-sequence push removed from `encode`.** The first
/// assertion failed. **Mutation caught (`tokenizer.rs`): `add_eos` taken as `Declared(false)` for
/// `gemma4`.** The first assertion failed, and so did every one of the 2,851 corpus strings below,
/// whose oracle ids all end in `1`.
#[test]
fn gemma4_frames_with_the_bos_and_eos_the_file_declares() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    let framed = tokenizer
        .encode(b"ab", EncodeOptions::as_model_declares())
        .expect("a framed encode");
    assert_eq!(framed, vec![BOS, AB, EOS]);
    let empty = tokenizer
        .encode(b"", EncodeOptions::as_model_declares())
        .expect("a framed empty encode");
    assert_eq!(empty, vec![BOS, EOS]);

    let bos_only = vocabulary().framing(Some(true), Some(false)).build();
    let bos_only = bos_only.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(
        bos_only.encode(b"ab", EncodeOptions::as_model_declares()),
        Ok(vec![BOS, AB])
    );
    // A caller's resolution never overrides what the file declares.
    assert_eq!(
        bos_only.encode(
            b"ab",
            EncodeOptions {
                special_tokens: SpecialTokenParsing::AsMarkers,
                added: AddedTokens::ResolvingUndeclared {
                    beginning: false,
                    end: true,
                },
            }
        ),
        Ok(vec![BOS, AB])
    );
}

/// Markers are split out before the escape and kept whole; the spaces around them stay spaces.
#[test]
fn gemma4_splits_markers_out_of_the_text_and_escapes_the_spaces_around_them() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(
        tokenizer.encode(b"<bos>ab<eos>", EncodeOptions::as_model_declares()),
        Ok(vec![BOS, BOS, AB, EOS, EOS])
    );
    assert_eq!(
        ids(tokenizer, b" <|turn> a"),
        vec![SPACE, TURN, SPACE_A],
        "no space is stripped on either side of a marker"
    );
    // As text, a control marker is ordinary characters; the user-defined one is still split,
    // which is what the model's own tokenizer does.
    let as_text = EncodeOptions {
        special_tokens: SpecialTokenParsing::AsText,
        added: AddedTokens::None,
    };
    assert_eq!(
        tokenizer.encode(b"<pad>", as_text),
        Ok(b"<pad>"
            .iter()
            .map(|byte| match byte {
                b'a' => A,
                other => BYTES + u32::from(*other),
            })
            .collect::<Vec<_>>())
    );
    assert_eq!(tokenizer.encode(b"<|turn>", as_text), Ok(vec![TURN]));
    assert_eq!(ids(tokenizer, b"<pad>"), vec![PAD]);
}

/// The model's tokenizer takes text, so bytes that are not UTF-8 have no tokenization to agree with.
#[test]
fn gemma4_refuses_bytes_that_are_not_utf8_at_their_offset() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    assert_eq!(
        tokenizer.encode(b"ab\xff", EncodeOptions::without_framing()),
        Err(TokenizerError::InvalidUtf8 { offset: 2 })
    );
    assert_eq!(
        tokenizer.encode(b"<bos>a\xc3", EncodeOptions::without_framing()),
        Err(TokenizerError::InvalidUtf8 { offset: 6 })
    );
}

/// **`gemma4` decodes each text piece on its own, as llama.cpp and `transformers` do**: a normal token's `▁` reads as a
/// space, a byte token's byte is copied raw, so a U+2581 spelled by three byte tokens reads back as `▁` (llama.cpp's
/// `token_to_piece` for an SPM-style BPE vocabulary; `transformers`' `Replace` before `ByteFallback`). The whole decode
/// and the stream answer the same bytes.
///
/// **Mutation caught (`tokenizer.rs`): `spaces_per_piece` answering `false` for `gemma4`** (the run's unescape turns
/// the byte-spelled `▁` into a space).
#[test]
fn gemma4_decodes_each_piece_as_llama_cpp_does() {
    let original = vocabulary().build();
    let tokenizer = original.tokenizer().expect("a gemma4 vocabulary");
    let tokens = [
        SPACE_A,
        B,
        BYTES + 0xe2,
        BYTES + 0x96,
        BYTES + 0x81,
        C,
        TWO_SPACES,
        A,
    ];
    let expected = " ab\u{2581}c  a".as_bytes();
    assert_eq!(
        tokenizer.decode(&tokens, DecodeOptions::verbatim()),
        Ok(expected.to_vec())
    );
    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    let mut streamed = String::new();
    for token in tokens {
        streamed.push_str(&stream.push(token).expect("a piece"));
    }
    assert!(stream.finish().is_empty());
    assert_eq!(streamed.as_bytes(), expected);
    assert_eq!(tokenizer.token_bytes(BOS), Ok(b"<bos>".to_vec()));
}

/// The algorithm, the file's own keys and the profile's rule have to agree.
///
/// **Mutation caught (`tokenizer.rs`): the merges dropped from the algorithm-profile agreement.**
/// The first file was still refused, one step later and for a less exact reason
/// (`InvalidCardinality("merges")` from `Vocabulary::build`), and the first assertion failed. With
/// that case removed, the second file **loaded**: a SentencePiece score merge over a file whose
/// profile reads merges — the refusal was `None` and the assertion failed.
#[test]
fn gemma4_disagreements_with_the_profile_or_the_file_are_refused() {
    // `gemma4` named under a profile that read scores and no merges.
    let scores_only = vocabulary().merges_declared(false).build();
    assert_eq!(
        scores_only.refusal(),
        Some(&TokenizerError::AlgorithmDisagreesWithProfile {
            from_metadata: "gemma4",
            from_profile: "SentencePiece",
        })
    );
    // `llama`/`default` named under a rule that read merges as well as scores.
    let llama_with_merges = vocabulary().model("llama", "default").build();
    assert_eq!(
        llama_with_merges.refusal(),
        Some(&TokenizerError::AlgorithmDisagreesWithProfile {
            from_metadata: "llama/default",
            from_profile: "SentencePiece with merges",
        })
    );
    // A `gemma4` file that names a pre-tokenizer names something nobody compared.
    let named = vocabulary().model("gemma4", "gemma4").build();
    assert_eq!(
        named.refusal(),
        Some(&TokenizerError::UnsupportedAlgorithm {
            model: "gemma4".to_owned(),
            pre_tokenizer: "gemma4".to_owned(),
        })
    );
    // A declared prefix space is VoxCPM2's `Prepend` (ADR-0071): one U+2581 before the text.
    let prefixed = vocabulary().space_prefix(Some(true)).build();
    let tokenizer = prefixed.tokenizer().expect("a prefixed gemma4 vocabulary");
    assert_eq!(
        ids(tokenizer, b"a"),
        vec![SPACE_A],
        "the prefix merges with the text"
    );
    assert_eq!(ids(tokenizer, b"ab"), vec![SPACE, AB]);
    // An absent prefix key is the pipeline's own answer, not a refusal.
    let unsaid = vocabulary().space_prefix(None).build();
    assert!(unsaid.tokenizer().is_some());
}

/// `ggml-org`'s BF16 file, pinned by length and SHA-256 (TF-P02-089 inventory).
fn gguf_file() -> &'static str {
    tenta_test_models::path("bench/ggml-org__embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf")
}
const GGUF_BYTES: u64 = 557_950_176;
const GGUF_SHA256: &str = "68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216";
// ADR-0035, gguf-artifact/2. Computed independently from the pinned file's tensor ranges.
const GGUF_ARTIFACT_V2: &str = "af1d72edceb227cfd26a7ec00c26b4610f73c91109025d32cfebf4c49217720c";
const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/gemma4-corpus-v1.tsv"
);

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The tokenizer EmbeddingGemma 2's own GGUF declares, through the contract's `gemma4` rule.
///
/// Verify the release by its whole-file SHA-256. The tokenizer contract uses the document's
/// tree digest, which covers these same bytes under the GGUF artifact schema.
fn embeddinggemma2() -> Option<Tokenizer> {
    let path = std::path::Path::new(gguf_file());
    let Ok(metadata) = std::fs::metadata(path) else {
        eprintln!(
            "skipped: EmbeddingGemma 2's GGUF is not present at {gguf_file}",
            gguf_file = gguf_file()
        );
        return None;
    };
    assert_eq!(
        metadata.len(),
        GGUF_BYTES,
        "the pinned length of {gguf_file}",
        gguf_file = gguf_file()
    );
    assert_eq!(
        hex(&plain_sha256(gguf_file())),
        GGUF_SHA256,
        "the pinned SHA-256"
    );
    let mut source = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut source, None).expect("the EmbeddingGemma 2 document");
    let GgufReadOutcome::Ready(document) = source.into_ready() else {
        panic!("the EmbeddingGemma 2 document must be complete");
    };
    let document = document.document();
    assert_eq!(
        hex(&document.digest()),
        GGUF_ARTIFACT_V2,
        "the GGUF artifact tree"
    );

    let mut contract = ContractConstruction::prepare();
    assert!(
        TokenizerContract::from_declared(
            &mut contract,
            document.metadata_entries(),
            document.digest(),
            Some(ContractRule::Gemma4),
            false,
        ),
        "the gemma4 contract: {:?}",
        contract.refusal
    );
    let mut raw = RawVocabularyConstruction::prepare();
    assert!(
        read_vocabulary(&mut raw, document, VocabularyLimits::default()),
        "the gemma4 arrays: {:?}",
        raw.refusal
    );
    // The profile is never read on this path: the contract above was already completed.
    let mut original = TokenizerConstruction::prepare(
        (),
        TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    original.contract.completed = contract.completed.take();
    original.vocabulary.raw = raw.raw.take();
    assert!(
        Tokenizer::assemble(&mut original),
        "the gemma4 tokenizer: {:?}",
        original.refusal()
    );
    let tokenizer = original.tokenizer().expect("the gemma4 tokenizer").clone();
    let contract = tokenizer.contract();
    assert_eq!(contract.source_model_digest, document.digest());
    assert_eq!(tokenizer.algorithm(), TokenizerAlgorithm::Gemma4);
    assert_eq!(
        (contract.model.as_str(), contract.pre_tokenizer.as_str()),
        ("gemma4", "")
    );
    assert_eq!(
        (
            contract.vocabulary_size,
            contract.score_count,
            contract.merge_count
        ),
        (262_144, Some(262_144), Some(514_906))
    );
    assert_eq!(
        (contract.special_tokens.bos, contract.special_tokens.eos),
        (Some(2), 1)
    );
    assert!(contract.add_bos && contract.add_eos);
    Some(tokenizer)
}

/// One line of the differential corpus.
struct Case {
    name: String,
    text: Vec<u8>,
    tokenizers: Vec<u32>,
    llama_cpp: Vec<u32>,
}

fn unescape(column: &str) -> Vec<u8> {
    let bytes = column.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'\\' {
            out.push(bytes[index]);
            index += 1;
            continue;
        }
        match bytes[index + 1] {
            b'\\' => out.push(b'\\'),
            b't' => out.push(b'\t'),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b'x' => {
                let digits = std::str::from_utf8(&bytes[index + 2..index + 4]).expect("hex");
                out.push(u8::from_str_radix(digits, 16).expect("a hex escape"));
                index += 2;
            }
            other => panic!("unknown escape \\{}", other as char),
        }
        index += 2;
    }
    out
}

fn id_list(column: &str) -> Vec<u32> {
    column
        .split(',')
        .map(|id| id.parse().expect("a token id"))
        .collect()
}

fn corpus() -> Vec<Case> {
    let body = std::fs::read(CORPUS).expect("the committed gemma4 corpus");
    println!(
        "gemma4 corpus {CORPUS} sha256 {}",
        hex(&Sha256::digest(&body))
    );
    let body = String::from_utf8(body).expect("a UTF-8 corpus");
    body.split('\n')
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let columns: Vec<&str> = line.split('\t').collect();
            assert_eq!(columns.len(), 4, "four columns: {line}");
            let tokenizers = id_list(columns[2]);
            let llama_cpp = if columns[3] == "=" {
                tokenizers.clone()
            } else {
                id_list(columns[3])
            };
            Case {
                name: columns[0].to_owned(),
                text: unescape(columns[1]),
                tokenizers,
                llama_cpp,
            }
        })
        .collect()
}

/// **The differential proof**: every corpus string, encoded as the model declares (BOS, text,
/// EOS), against both oracles' ids. Zero tolerance; the agreement counts are printed.
///
/// **Mutation caught (`contract.rs`): `tokenizer.ggml.pre` required for `gemma4` too.** The
/// contract refused `MissingKey("tokenizer.ggml.pre")` and `embeddinggemma2` panicked before a
/// single string was encoded. The other mutations of this file failed this test as well: merging
/// by score on 322 strings, a prefix space on 2,802, no byte fallback on 1,894, no EOS (pushed or
/// declared) on all 2,851, and the byte-level byte table at the first string that needed a byte
/// token.
#[test]
fn gemma4_reproduces_both_oracles_on_the_differential_corpus() {
    let Some(tokenizer) = embeddinggemma2() else {
        return;
    };
    let cases = corpus();
    assert!(cases.len() >= 2_000, "{} cases", cases.len());
    assert_eq!(
        cases
            .iter()
            .filter(|case| case.name.starts_with("eval/"))
            .count(),
        22,
        "the 22 inputs of eval-set-v1.json and tokens-v1.txt"
    );
    let mut agree_tokenizers = 0usize;
    let mut agree_llama_cpp = 0usize;
    let mut oracles_disagree = 0usize;
    let mut failures = Vec::new();
    for case in &cases {
        let encoded = tokenizer
            .encode(&case.text, EncodeOptions::as_model_declares())
            .unwrap_or_else(|refusal| panic!("{}: {refusal}", case.name));
        agree_tokenizers += usize::from(encoded == case.tokenizers);
        agree_llama_cpp += usize::from(encoded == case.llama_cpp);
        oracles_disagree += usize::from(case.tokenizers != case.llama_cpp);
        if encoded != case.tokenizers || encoded != case.llama_cpp {
            failures.push(case.name.as_str());
        }
    }
    println!(
        "gemma4 corpus: {} strings; tokenizers {agree_tokenizers}/{0}; llama.cpp \
         {agree_llama_cpp}/{0}; oracles disagree on {oracles_disagree}",
        cases.len()
    );
    assert!(
        failures.is_empty(),
        "{} strings differ, first {:?}",
        failures.len(),
        &failures[..failures.len().min(10)]
    );
}

/// The same file, with the framing turned off: the ids between BOS and EOS, and nothing else.
#[test]
fn gemma4_without_framing_is_the_framed_sequence_minus_bos_and_eos() {
    let Some(tokenizer) = embeddinggemma2() else {
        return;
    };
    for case in corpus()
        .iter()
        .filter(|case| case.name.starts_with("eval/"))
    {
        let bare = tokenizer
            .encode(&case.text, EncodeOptions::without_framing())
            .expect("an unframed encode");
        assert_eq!(
            bare,
            case.tokenizers[1..case.tokenizers.len() - 1],
            "{}",
            case.name
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Gemma 4 E2B's own file (ADR-0016 amendment of 2026-12-02, slice 1)
// ---------------------------------------------------------------------------------------------

/// Google's QAT `Q4_0` GGUF of Gemma 4 E2B, pinned by its frozen profile.
/// The two Gemma 4 text files and their profiles: E2B and E4B (slice 9), one vocabulary, one tokenizer.
fn gemma4_files() -> [(ReleasePin, &'static str); 2] {
    [
        (
            releases::GEMMA4_E2B_QAT_Q4_0,
            tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf"),
        ),
        (
            releases::GEMMA4_E4B_QAT_Q4_0,
            tenta_test_models::path("bench/gemma-4-E4B_q4_0-it.gguf"),
        ),
    ]
}
const CHAT_CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/gemma4-e2b-chat-corpus-v1.tsv"
);

/// The tokenizer Gemma 4 E2B's file declares, read through its frozen profile as serving admits it.
fn gemma4_e2b() -> Option<Tokenizer> {
    let [(profile, path), _] = gemma4_files();
    gemma4_tokenizer(profile, path)
}

/// The plain SHA-256 of a whole file: what a release's pin names, and nothing admission computes.
fn plain_sha256(path: &str) -> [u8; 32] {
    let mut whole = Sha256::new();
    let mut file = std::fs::File::open(path).expect("the file opens");
    let mut piece = vec![0; 1 << 20];
    loop {
        let read = std::io::Read::read(&mut file, &mut piece).expect("the file reads");
        if read == 0 {
            return whole.finalize().into();
        }
        whole.update(&piece[..read]);
    }
}

/// The tokenizer a Gemma 4 text file declares, read through its frozen profile as serving admits it.
fn gemma4_tokenizer(profile: ReleasePin, path: &str) -> Option<Tokenizer> {
    use crate::tokenizer::{TokenizerConstructionOutcome, TokenizerOpenInput};
    if !std::path::Path::new(path).exists() {
        eprintln!("skipped: {profile:?}'s GGUF is not present at {path}");
        return None;
    }
    assert_eq!(
        std::fs::metadata(path).expect("the file's length").len(),
        profile.file_len(),
        "the pinned length of {path}"
    );
    let mut body = TokenizerConstruction::prepare(
        TokenizerOpenInput::prepare(path.into(), GgufLimits::default()),
        TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    assert!(
        Tokenizer::open_frozen(&mut body),
        "the {profile:?} tokenizer: {:?}",
        body.refusal()
    );
    let TokenizerConstructionOutcome::TokenizerReady(ready) = body.into_ready() else {
        panic!("the {profile:?} tokenizer did not become ready");
    };
    let tokenizer = ready.tokenizer().expect("the ready tokenizer").clone();
    let contract = tokenizer.contract();
    assert_eq!(tokenizer.algorithm(), TokenizerAlgorithm::Gemma4);
    assert_eq!(plain_sha256(path), profile.sha256());
    assert_eq!(
        (contract.model.as_str(), contract.pre_tokenizer.as_str()),
        ("gemma4", "")
    );
    assert_eq!(
        (
            contract.vocabulary_size,
            contract.score_count,
            contract.merge_count
        ),
        (262_144, Some(262_144), Some(514_906))
    );
    assert_eq!(
        (contract.special_tokens.bos, contract.special_tokens.eos),
        (Some(2), 1)
    );
    // The chat file states `add_bos_token` and no `add_eos_token`: a beginning and no end.
    assert!(contract.add_bos && !contract.add_eos);
    // The stops: the family's three end tokens, the end-of-sequence token among them, found by spelling at the ids this
    // release gives them and kinded as the file has them (`<|tool_response>` is a piece the model's tooling
    // added, the other two are markers).
    let vocabulary = tokenizer.vocabulary();
    let family = profile.family();
    let spellings = family.turn_stop_spellings().iter().copied();
    assert_eq!(family.turn_stop_spellings().len(), 3);
    for (spelling, id) in spellings.zip([EOS, 106, 50]) {
        assert_eq!(
            vocabulary.token_for(spelling.as_bytes()),
            Some(id),
            "{spelling}"
        );
        assert_eq!(
            vocabulary.token_spelling(id),
            Ok(spelling.as_bytes()),
            "stop {id}"
        );
    }
    assert_eq!(vocabulary.kind(EOS), Ok(TokenKind::Control));
    assert_eq!(vocabulary.kind(106), Ok(TokenKind::Control));
    assert_eq!(vocabulary.kind(50), Ok(TokenKind::UserDefined));
    Some(tokenizer)
}

/// One prompt of the chat corpus: the template's text with each client's run marked.
struct ChatCase {
    name: String,
    prompt: PromptText,
    llama_cpp: Vec<u32>,
    tokenizers: Vec<u32>,
}

/// Reads a prompt column: the v1 escapes, and `\[` … `\]` around each run a client wrote.
fn prompt_text(column: &str) -> PromptText {
    let mut prompt = PromptText::new();
    let mut part = Vec::new();
    let mut client = false;
    let flush = |part: &mut Vec<u8>, client: bool, prompt: &mut PromptText| {
        let text = String::from_utf8(std::mem::take(part)).expect("a UTF-8 part");
        if client {
            prompt.push_content(&text);
        } else {
            prompt.push_markup(&text);
        }
    };
    let bytes = column.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'\\' && matches!(bytes.get(index + 1), Some(b'[' | b']')) {
            flush(&mut part, client, &mut prompt);
            client = bytes[index + 1] == b'[';
            index += 2;
            continue;
        }
        if bytes[index] != b'\\' {
            part.push(bytes[index]);
            index += 1;
            continue;
        }
        let end = index + if bytes[index + 1] == b'x' { 4 } else { 2 };
        part.extend(unescape(&column[index..end]));
        index = end;
    }
    assert!(!client, "an unclosed client run: {column}");
    flush(&mut part, client, &mut prompt);
    prompt
}

/// The chat corpus's rows and its recorded digest of llama.cpp's ids for the v1 corpus on this file.
fn chat_corpus() -> (Vec<ChatCase>, String) {
    let body = std::fs::read_to_string(CHAT_CORPUS).expect("the committed chat corpus");
    let mut digest = None;
    let mut cases = Vec::new();
    for line in body.split('\n').filter(|line| !line.is_empty()) {
        if let Some(value) = line.strip_prefix("#! v1-llama-cpp-sha256 ") {
            digest = Some(value.to_owned());
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let columns: Vec<&str> = line.split('\t').collect();
        assert_eq!(columns.len(), 4, "four columns: {line}");
        let llama_cpp = id_list(columns[2]);
        let tokenizers = if columns[3] == "=" {
            llama_cpp.clone()
        } else {
            id_list(columns[3])
        };
        cases.push(ChatCase {
            name: columns[0].to_owned(),
            prompt: prompt_text(columns[1]),
            llama_cpp,
            tokenizers,
        });
    }
    (cases, digest.expect("the v1 digest line"))
}

/// **The chat corpus on Gemma 4 E2B's file**: every prompt the file's own template renders (system, user
/// and model turns, thinking off and on, Polish and English, code, emoji, tool declarations and calls, and
/// client text that spells the markers), encoded as serving encodes a prompt — the template's markers as
/// markup, the client's text never parsed for them (ADR-0051), no framing added (the template writes
/// `<bos>`) — against llama.cpp's ids for the same file, and where a client's text spells a user-defined marker
/// against the release's `tokenizers`, which reads it as text as serving does (row 8). Zero tolerance.
///
/// The stops are checked where the template writes them: a closed model turn ends `<turn|>` (106) and its
/// newline, and a pending tool call ends `<tool_call|>` then `<|tool_response>` (50).
///
/// **Mutation caught (`gemma4-e2b-chat-corpus-v1.tsv`): one recorded id of `chat/en-user-only` changed
/// (`3689`, `What`, to `3690`).** The assertion below failed on that one row.
#[test]
fn gemma4_e2b_and_e4b_reproduce_llama_cpp_on_the_chat_corpus() {
    /// The rows whose client text spells user-defined markers: held to the release's `tokenizers`, which reads them
    /// as text as serving does (ADR-0016 amendment of 2026-12-02, row 8), where llama.cpp makes them markers.
    const CLIENT_USER_DEFINED_ROWS: &[&str] = &["marker-text/user-user-defined"];
    let (cases, _) = chat_corpus();
    assert!(cases.len() >= 25, "{} cases", cases.len());
    for (profile, path) in gemma4_files() {
        let Some(tokenizer) = gemma4_tokenizer(profile, path) else {
            continue;
        };
        chat_corpus_answers_llama_cpp(profile, &tokenizer, &cases, CLIENT_USER_DEFINED_ROWS);
    }
}

/// One Gemma 4 file's tokenizer against the chat corpus's recorded ids (E2B's recording: E4B's vocabulary, merges and
/// template are E2B's).
fn chat_corpus_answers_llama_cpp(
    profile: ReleasePin,
    tokenizer: &Tokenizer,
    cases: &[ChatCase],
    client_user_defined_rows: &[&str],
) {
    let mut agree_tokenizers = 0usize;
    let mut failures = Vec::new();
    for case in cases {
        let encoded = tokenizer
            .encode_prompt(&case.prompt, AddedTokens::None)
            .unwrap_or_else(|refusal| panic!("{}: {refusal}", case.name));
        agree_tokenizers += usize::from(encoded == case.tokenizers);
        // a client's user-defined spelling is text (row 8): there the release's `tokenizers` is the oracle, since
        // llama.cpp splits the user-defined markers out of a client's text too
        let oracle = if client_user_defined_rows.contains(&case.name.as_str()) {
            &case.tokenizers
        } else {
            &case.llama_cpp
        };
        if encoded != *oracle {
            failures.push(case.name.as_str());
        }
    }
    println!(
        "gemma4 chat corpus ({profile:?}): {} prompts; llama.cpp {}/{0}; tokenizers {agree_tokenizers}/{0}",
        cases.len(),
        cases.len() - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} prompts differ: {failures:?}",
        failures.len()
    );

    let ids = |name: &str| {
        &cases
            .iter()
            .find(|case| case.name == name)
            .unwrap_or_else(|| panic!("the case {name}"))
            .llama_cpp
    };
    for name in ["chat/en-closed-assistant", "chat/pl-closed-assistant"] {
        assert!(ids(name).ends_with(&[106, 107]), "{name} closes on <turn|>");
    }
    assert!(ids("tool/pending-call").ends_with(&[49, 50]));
    // Thinking on writes `<|think|>` (98) into the system turn; off writes none.
    assert!(ids("think/en-on-system").contains(&98));
    assert!(!ids("think/en-off-explicit").contains(&98));
    // A client's marker spelling is text: no turn opens inside the client's run.
    let opens = |name: &str| ids(name).iter().filter(|&&id| id == 105).count();
    assert_eq!(
        opens("marker-text/user-turns"),
        2,
        "the user and model turns only"
    );
}

/// **The committed differential corpus on Gemma 4 E2B's file.** The vocabulary is EmbeddingGemma 2's (tokens,
/// scores, types and merges equal); the chat file declares `add_bos_token` and no `add_eos_token`, and an
/// undeclared end is the caller's to resolve: resolved to none, as llama.cpp and the release's `tokenizer.json`
/// read it, every string is the v1 llama.cpp ids without their final `<eos>`. llama.cpp's own answers on this
/// file are pinned by the chat corpus's `v1-llama-cpp-sha256` line.
#[test]
fn gemma4_e2b_reproduces_llama_cpp_on_the_differential_corpus() {
    let Some(tokenizer) = gemma4_e2b() else {
        return;
    };
    let (_, recorded) = chat_corpus();
    let cases = corpus();
    // The file's own beginning; its undeclared end resolved to none.
    let framed = EncodeOptions {
        special_tokens: SpecialTokenParsing::AsMarkers,
        added: AddedTokens::ResolvingUndeclared {
            beginning: true,
            end: false,
        },
    };
    assert_eq!(
        tokenizer.encode(b"", EncodeOptions::as_model_declares()),
        Err(TokenizerError::UndeclaredAddedToken { which: "EOS" }),
        "an undeclared end is never taken as false by the tokenizer itself"
    );
    let mut digest = Sha256::new();
    let mut failures = Vec::new();
    for case in &cases {
        let encoded = tokenizer
            .encode(&case.text, framed)
            .unwrap_or_else(|refusal| panic!("{}: {refusal}", case.name));
        let ids: Vec<String> = encoded.iter().map(u32::to_string).collect();
        digest.update(format!("{}\t{}\n", case.name, ids.join(",")).as_bytes());
        let (last, framed) = case.llama_cpp.split_last().expect("framed ids");
        assert_eq!(*last, EOS, "{}: v1 ends on <eos>", case.name);
        if encoded != framed {
            failures.push(case.name.as_str());
        }
    }
    println!(
        "gemma4 E2B on the v1 corpus: {} strings; equal {}",
        cases.len(),
        cases.len() - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} strings differ, first {:?}",
        failures.len(),
        &failures[..failures.len().min(10)]
    );
    assert_eq!(
        hex(&digest.finalize()),
        recorded,
        "llama.cpp's recorded ids"
    );
}

// ---------------------------------------------------------------------------------------------
// Gemma 4 E2B's newline corpus: llama.cpp's cut at newline runs
// ---------------------------------------------------------------------------------------------

const NEWLINE_CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/gemma4-e2b-newline-corpus-v1.tsv"
);

/// A count of ids and the SHA-256 of their decimal spellings joined by commas, as the fixture records them.
#[derive(Debug, PartialEq, Eq)]
struct IdsDigest {
    count: usize,
    sha256: String,
}

impl IdsDigest {
    fn of(ids: &[u32]) -> Self {
        let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
        Self {
            count: ids.len(),
            sha256: hex(&Sha256::digest(joined.join(",").as_bytes())),
        }
    }

    fn parse(value: &str) -> Self {
        let (count, sha256) = value.split_once(' ').expect("a count and a digest");
        Self {
            count: count.parse().expect("an id count"),
            sha256: sha256.to_owned(),
        }
    }
}

/// The long document of the newline corpus: repository files at a commit, joined in order.
struct LongDocument {
    commit: String,
    files: Vec<String>,
    /// The joined text's length and SHA-256.
    text: (usize, String),
    llama_cpp: IdsDigest,
    tokenizers: IdsDigest,
}

impl LongDocument {
    /// The joined text, read from the repository's history at the recorded commit, or `None` with a note where
    /// this checkout does not hold that commit (the public tree holds no history). Where it holds the commit,
    /// every listed file must be read.
    fn read(&self) -> Option<Vec<u8>> {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
        let git = |arguments: &[&str]| {
            std::process::Command::new("git")
                .arg("-C")
                .arg(root)
                .args(arguments)
                .output()
        };
        let held = git(&["cat-file", "-e", &format!("{}^{{commit}}", self.commit)]);
        if !held.is_ok_and(|reply| reply.status.success()) {
            eprintln!(
                "skipped: the long document's commit {} is not in this checkout",
                self.commit
            );
            return None;
        }
        let mut text = Vec::new();
        for file in &self.files {
            let reply = git(&["show", &format!("{}:{file}", self.commit)])
                .unwrap_or_else(|cause| panic!("git show {file}: {cause}"));
            assert!(
                reply.status.success(),
                "git show {}:{file}: {}",
                self.commit,
                String::from_utf8_lossy(&reply.stderr)
            );
            text.extend_from_slice(&reply.stdout);
        }
        assert_eq!(
            (text.len(), hex(&Sha256::digest(&text))),
            self.text,
            "the recorded document"
        );
        Some(text)
    }
}

/// The newline corpus's rows (columns: name, text, llama.cpp ids, `tokenizers` ids or `=`) and its long document.
fn newline_corpus() -> (Vec<Case>, LongDocument) {
    let body = std::fs::read_to_string(NEWLINE_CORPUS).expect("the committed newline corpus");
    let mut commit = None;
    let mut files = Vec::new();
    let mut text = None;
    let mut llama_cpp = None;
    let mut tokenizers = None;
    let mut cases = Vec::new();
    for line in body.split('\n').filter(|line| !line.is_empty()) {
        if let Some(record) = line.strip_prefix("#! ") {
            let (key, value) = record.split_once(' ').expect("a keyed record");
            match key {
                "document-commit" => commit = Some(value.to_owned()),
                "document-file" => files.push(value.to_owned()),
                "document-text" => {
                    let digest = IdsDigest::parse(value);
                    text = Some((digest.count, digest.sha256));
                }
                "document-llama-cpp" => llama_cpp = Some(IdsDigest::parse(value)),
                "document-tokenizers" => tokenizers = Some(IdsDigest::parse(value)),
                other => panic!("an unknown record {other}"),
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let columns: Vec<&str> = line.split('\t').collect();
        assert_eq!(columns.len(), 4, "four columns: {line}");
        let llama_cpp = id_list(columns[2]);
        let tokenizers = if columns[3] == "=" {
            llama_cpp.clone()
        } else {
            id_list(columns[3])
        };
        cases.push(Case {
            name: columns[0].to_owned(),
            text: unescape(columns[1]),
            tokenizers,
            llama_cpp,
        });
    }
    let document = LongDocument {
        commit: commit.expect("the document's commit"),
        files,
        text: text.expect("the document's text digest"),
        llama_cpp: llama_cpp.expect("llama.cpp's document ids"),
        tokenizers: tokenizers.expect("tokenizers' document ids"),
    };
    assert!(!document.files.is_empty(), "the document's files");
    (cases, document)
}

/// **The newline corpus on Gemma 4 E2B's file**: text around runs of newlines (`\n` runs of every length past the
/// longest newline token, `\r\n` and `\r` runs, spaces and tabs on either side, letters, punctuation, `▁` and other
/// scripts beside them, indented code with spaces and tabs, empty lines at the start and the end) and a long
/// document of about 131K tokens, each encoded as text alone with no framing, against llama.cpp's ids (which cut
/// the text at newline runs) and the release's `tokenizers` (which merges it as one word). Zero tolerance.
#[test]
fn gemma4_e2b_reproduces_both_oracles_on_the_newline_corpus() {
    let Some(tokenizer) = gemma4_e2b() else {
        return;
    };
    let (cases, document) = newline_corpus();
    assert!(cases.len() >= 1_800, "{} cases", cases.len());
    let mut failures = Vec::new();
    for case in &cases {
        let encoded = tokenizer
            .encode(&case.text, EncodeOptions::without_framing())
            .unwrap_or_else(|refusal| panic!("{}: {refusal}", case.name));
        if encoded != case.llama_cpp || encoded != case.tokenizers {
            failures.push(case.name.as_str());
        }
    }
    println!(
        "gemma4 E2B newline corpus: {} strings; equal to both oracles {}",
        cases.len(),
        cases.len() - failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} strings differ, first {:?}",
        failures.len(),
        &failures[..failures.len().min(10)]
    );

    let Some(text) = document.read() else {
        return;
    };
    let encoded = tokenizer
        .encode(&text, EncodeOptions::without_framing())
        .expect("the long document");
    let digest = IdsDigest::of(&encoded);
    println!(
        "gemma4 E2B long document: {} bytes, {} ids",
        text.len(),
        digest.count
    );
    assert_eq!(digest, document.llama_cpp, "llama.cpp's document ids");
    assert_eq!(digest, document.tokenizers, "tokenizers' document ids");
}

/// Gemma 4 E2B's merge rules as its file lists them, read beside the tokenizer the profile admits.
fn gemma4_e2b_merge_rules() -> Option<Vec<Box<[u8]>>> {
    let [(profile, path), _] = gemma4_files();
    if !std::path::Path::new(path).exists() {
        eprintln!("skipped: {profile:?}'s GGUF is not present at {path}");
        return None;
    }
    let mut source = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path { path: path.into() },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut source, None).expect("the Gemma 4 E2B document");
    let GgufReadOutcome::Ready(document) = source.into_ready() else {
        panic!("the Gemma 4 E2B document must be complete");
    };
    let document = document.document();
    assert_eq!(plain_sha256(path), profile.sha256(), "the pinned SHA-256");
    let mut raw = RawVocabularyConstruction::prepare();
    assert!(
        read_vocabulary(&mut raw, document, VocabularyLimits::default()),
        "the gemma4 arrays: {:?}",
        raw.refusal
    );
    Some(raw.raw.take().expect("the raw vocabulary").merges)
}

/// **The proof that llama.cpp's cut at newline runs gives the one-word reading's ids on every input**
/// (`gemma4.rs`, step 2), over Gemma 4 E2B's whole vocabulary rather than a sample of texts:
///
/// 1. no token, and no merge rule's side or result, mixes `\n` with another character. A merge joins two
///    symbols into its result, so none can join a symbol of a newline run with one beside it: merging the
///    whole text as one word never crosses a run's edge, and each run merges as it would alone (the order of
///    merges inside a run is the same, rank first and the leftmost pair on a tie);
/// 2. every token that is all newlines is what the rank merge makes of that run alone, so taking such a run
///    whole as its token, as llama.cpp does, answers what merging it answers.
#[test]
fn gemma4_e2b_merges_never_cross_a_newline_run_and_make_every_newline_token() {
    let Some(tokenizer) = gemma4_e2b() else {
        return;
    };
    let Some(rules) = gemma4_e2b_merge_rules() else {
        return;
    };
    let mixes = |text: &[u8]| text.contains(&b'\n') && text.iter().any(|byte| *byte != b'\n');
    let vocabulary = tokenizer.vocabulary();

    let mut newline_tokens = Vec::new();
    for id in 0..vocabulary.token_count() {
        let spelling = vocabulary.token_spelling(id).expect("a token");
        assert!(!mixes(spelling), "token {id} mixes a newline: {spelling:?}");
        if spelling.iter().all(|byte| *byte == b'\n') {
            newline_tokens.push((id, spelling.len()));
        }
    }
    let mut newline_rules = 0usize;
    for (rank, rule) in rules.iter().enumerate() {
        // The file's split: the first space after the first byte.
        let separator = 1 + rule[1..]
            .iter()
            .position(|byte| *byte == b' ')
            .expect("a two-sided rule");
        let (left, right) = (&rule[..separator], &rule[separator + 1..]);
        let result = [left, right].concat();
        assert!(
            !mixes(left) && !mixes(right) && !mixes(&result),
            "rule {rank} mixes a newline: {rule:?}"
        );
        newline_rules += usize::from(result.contains(&b'\n'));
    }

    let mut merge = crate::bpe::RankMerge::new();
    for (id, length) in &newline_tokens {
        let run = "\n".repeat(*length);
        merge.merge(vocabulary, &run);
        assert_eq!(
            merge.pieces().collect::<Vec<_>>(),
            vec![(0..*length, Some(*id))],
            "the run of {length} newlines merges to its token {id}"
        );
    }
    println!(
        "gemma4 E2B: {} tokens and {} rules, none mixing a newline; {} newline tokens (runs of {:?}), each \
         the merge of its run; {newline_rules} rules join newlines",
        vocabulary.token_count(),
        rules.len(),
        newline_tokens.len(),
        newline_tokens
            .iter()
            .map(|(_, length)| *length)
            .collect::<Vec<_>>()
    );
    assert_eq!(rules.len(), 514_906, "every rule of the file");
    assert!(!newline_tokens.is_empty(), "the file's newline tokens");
}

/// **Diagnostic, not a gate**: the host time of encoding the newline corpus's long document whole (about 131K
/// tokens) and its first 120,000 bytes cut at a newline (about 32K tokens), the best and the median of seven runs.
/// Run it in a release build: `cargo test --release -p tenta-tokenizer -- --ignored --nocapture
/// gemma4_e2b_long_document_encode_time`.
#[test]
#[ignore]
fn gemma4_e2b_long_document_encode_time() {
    let Some(tokenizer) = gemma4_e2b() else {
        return;
    };
    let (_, document) = newline_corpus();
    let Some(text) = document.read() else {
        return;
    };
    let cut = text[..120_000]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .expect("a newline in the first 120,000 bytes")
        + 1;
    for (label, prompt) in [("prefix", &text[..cut]), ("whole", &text[..])] {
        let mut times = Vec::new();
        let mut count = 0;
        for _ in 0..7 {
            let start = std::time::Instant::now();
            let encoded = tokenizer
                .encode(prompt, EncodeOptions::without_framing())
                .expect("the long document");
            times.push(start.elapsed());
            count = encoded.len();
        }
        times.sort();
        println!(
            "gemma4 E2B encode {label}: {} bytes, {count} ids, best {:.2} ms, median {:.2} ms",
            prompt.len(),
            times[0].as_secs_f64() * 1e3,
            times[3].as_secs_f64() * 1e3
        );
    }
}
