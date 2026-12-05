// =============================================================================
// File: fail_closed.rs
// Description: Every path where this crate must refuse rather than produce a plausible answer.
// Example: cargo test -p tenta-tokenizer fail_closed
// =============================================================================

//! A tokenizer's failure mode is silence. A wrong id sequence looks exactly like a right one, runs
//! to completion, and produces text that is merely worse. So each of these asks for something the
//! model did not declare and checks that the answer is a refusal naming what was missing — not a
//! default, not a replacement character, and not the nearest implemented algorithm.

use super::{BYTE, Builder, CONTROL, NORMAL};
use crate::contract::TokenizerKind;
use crate::decode::DecodeOptions;
use crate::error::TokenizerError;
use crate::tokenizer::{AddedTokens, EncodeOptions, MAX_ENCODE_BYTES, SpecialTokenParsing};
use crate::vocabulary::{Merge, pair_key};

#[test]
fn an_algorithm_the_metadata_names_but_this_crate_does_not_implement_is_refused() {
    let refusal_original = Builder::sentence_piece()
        .model("bert", "whitespace")
        .text("a", 0.0)
        .build();
    let refusal = refusal_original
        .refusal()
        .expect("an unimplemented algorithm must not load");
    assert_eq!(
        *refusal,
        TokenizerError::UnsupportedAlgorithm {
            model: "bert".to_owned(),
            pre_tokenizer: "whitespace".to_owned(),
        }
    );

    // The pre-tokenizer alone is enough to make it a different algorithm: `gpt2`/`llama3` splits
    // runs of up to three digits where both Qwen pre-tokenizers split every digit on its own.
    // (`gpt2`/`qwen2` is implemented since TF-P02-079.)
    let refusal_original = Builder::byte_level()
        .model("gpt2", "llama3")
        .text("a", 0.0)
        .build();
    let refusal = refusal_original
        .refusal()
        .expect("a different pre-tokenizer must not load as this one");
    assert_eq!(
        *refusal,
        TokenizerError::UnsupportedAlgorithm {
            model: "gpt2".to_owned(),
            pre_tokenizer: "llama3".to_owned(),
        }
    );
}

#[test]
fn metadata_and_frozen_profile_disagreeing_about_the_algorithm_is_refused() {
    let refusal_original = Builder::sentence_piece()
        .kind(TokenizerKind::BytePairEncoding)
        .text("a", 0.0)
        .build();
    let refusal = refusal_original
        .refusal()
        .expect("two readings of one file must not be allowed to disagree");
    assert_eq!(
        *refusal,
        TokenizerError::AlgorithmDisagreesWithProfile {
            from_metadata: "llama/default",
            from_profile: "BytePairEncoding",
        }
    );
}

#[test]
fn a_token_kind_outside_the_gguf_enumeration_is_refused() {
    for undefined in [0, 7, -1, 99] {
        let refusal_original = Builder::sentence_piece()
            .token(b"a", undefined, 0.0)
            .build();
        let refusal = refusal_original
            .refusal()
            .expect("an unclassifiable token must not load");
        assert_eq!(*refusal, TokenizerError::UnknownTokenKind(undefined));
    }
}

#[test]
fn a_sentence_piece_model_that_does_not_declare_its_space_prefix_is_refused() {
    let refusal_original = Builder::sentence_piece()
        .space_prefix(None)
        .text("a", 0.0)
        .build();
    let refusal = refusal_original
        .refusal()
        .expect("the space prefix changes the first token of every prompt");
    assert_eq!(
        *refusal,
        TokenizerError::MissingKey("tokenizer.ggml.add_space_prefix")
    );
}

#[test]
fn a_byte_with_no_token_and_no_declared_fallback_is_refused() {
    // A vocabulary that spells `a` and nothing else. `b` has no piece and no `<0x62>`.
    let tokenizer_original = Builder::sentence_piece().text("a", 0.0).build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a one-token vocabulary");
    let refusal = tokenizer
        .encode(b"b", EncodeOptions::without_framing())
        .expect_err("a byte with nowhere to go must not become something else");
    assert_eq!(refusal, TokenizerError::ByteWithoutFallback(b'b'));

    // The same byte with the fallback declared is a token, not a refusal.
    let tokenizer_original = Builder::sentence_piece()
        .text("a", 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with byte fallback");
    assert_eq!(
        tokenizer
            .encode(b"b", EncodeOptions::without_framing())
            .expect("byte fallback"),
        vec![1 + u32::from(b'b')]
    );
}

#[test]
fn framing_the_model_does_not_declare_is_refused_and_only_the_caller_may_resolve_it() {
    let tokenizer_original = Builder::byte_level()
        .framing(Some(true), None)
        .byte_alphabet()
        .special_ids(3, 4)
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a model that declares BOS and not EOS");

    let refusal = tokenizer
        .encode(b"a", EncodeOptions::as_model_declares())
        .expect_err("an undeclared framing token must not default to absent");
    assert_eq!(
        refusal,
        TokenizerError::UndeclaredAddedToken { which: "EOS" }
    );

    // The resolution answers only what the model left open. The declared BOS still wins, so the
    // caller cannot quietly contradict the file.
    let resolved = tokenizer
        .encode(
            b"a",
            EncodeOptions {
                special_tokens: SpecialTokenParsing::AsMarkers,
                added: AddedTokens::ResolvingUndeclared {
                    beginning: false,
                    end: true,
                },
            },
        )
        .expect("a resolved framing");
    assert_eq!(
        resolved.first(),
        Some(&3),
        "the declared BOS is still added"
    );
    assert_eq!(resolved.last(), Some(&4), "the resolved EOS is added");
}

/// **A file that declares a BOS and asks for it gets exactly one, at the front, in every framed
/// mode — and none without framing** (TF-P02-077 second review, LOW 5). None of the eight frozen
/// files asks for a BOS (the Bielik files declare `add_bos_token = false`), so the real-file pin in
/// `tenta-serving` cannot see a BOS dropped; this fixture declares id 1 with `add_bos_token = true`
/// and `add_eos_token = false`, and pins the three framings: as the model declares, the undeclared
/// resolved to nothing, and none.
///
/// **Mutation.** Drop the BOS a declaring file adds, add it twice, or add it without framing: a row
/// fails.
#[test]
fn a_file_that_asks_for_its_bos_gets_exactly_one_where_framing_asks() {
    let tokenizer_original = Builder::byte_level()
        .framing(Some(true), Some(false))
        .byte_alphabet()
        .special_ids(1, 2)
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a model that declares and asks for a BOS");
    let plain = tokenizer
        .encode(b"ab", EncodeOptions::without_framing())
        .expect("no framing");
    assert!(!plain.is_empty() && plain[0] != 1, "{plain:?}");
    for (mode, options) in [
        ("as the model declares", EncodeOptions::as_model_declares()),
        (
            "the undeclared resolved to nothing",
            EncodeOptions {
                special_tokens: SpecialTokenParsing::AsMarkers,
                added: AddedTokens::ResolvingUndeclared {
                    beginning: false,
                    end: false,
                },
            },
        ),
    ] {
        let framed = tokenizer.encode(b"ab", options).expect(mode);
        assert_eq!(framed.first(), Some(&1), "{mode}: the BOS leads");
        assert_eq!(
            &framed[1..],
            plain.as_slice(),
            "{mode}: one BOS, then the text"
        );
    }
}

/// **A file that declares no BOS gets none, and a caller that asks for one is refused** (the
/// ADR-0012 amendment of 2026-10-07): with the flag undeclared, resolving it to "add nothing" encodes
/// with no BOS, and resolving it to "add" is refused naming the missing key — never a stand-in token.
///
/// **Mutation.** Push the end token, or any id, when the file declares no BOS: the refusal is
/// answered.
#[test]
fn a_bos_asked_of_a_model_that_declares_none_is_refused() {
    let tokenizer_original = Builder::byte_level()
        .framing(None, Some(false))
        .byte_alphabet()
        .special_ids(3, 4)
        .no_bos()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a model that declares no BOS");
    let resolve = |beginning| EncodeOptions {
        special_tokens: SpecialTokenParsing::AsMarkers,
        added: AddedTokens::ResolvingUndeclared {
            beginning,
            end: false,
        },
    };
    let plain = tokenizer
        .encode(b"a", resolve(false))
        .expect("no BOS asked for");
    assert_eq!(
        plain,
        tokenizer
            .encode(b"a", EncodeOptions::without_framing())
            .expect("no framing"),
        "nothing is added"
    );
    assert_eq!(
        tokenizer.encode(b"a", resolve(true)),
        Err(TokenizerError::MissingKey("tokenizer.ggml.bos_token_id"))
    );
}

#[test]
fn bytes_that_are_not_utf8_are_refused_by_the_byte_level_encoder() {
    let tokenizer_original = Builder::byte_level().byte_alphabet().build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a byte-level vocabulary");
    let refusal = tokenizer
        .encode(b"ok \xff\xfe", EncodeOptions::without_framing())
        .expect_err("byte-level splitting needs codepoints");
    assert_eq!(refusal, TokenizerError::InvalidUtf8 { offset: 3 });
}

#[test]
fn a_vocabulary_that_spells_one_text_twice_or_nothing_at_all_is_refused() {
    let refusal_original = Builder::sentence_piece()
        .text("a", 0.0)
        .text("a", 1.0)
        .build();
    let refusal = refusal_original.refusal().expect("one text, one id");
    assert_eq!(
        *refusal,
        TokenizerError::DuplicateToken {
            text: "a".to_owned(),
            first: 0,
            second: 1,
        }
    );

    let refusal_original = Builder::sentence_piece().token(b"", NORMAL, 0.0).build();
    let refusal = refusal_original
        .refusal()
        .expect("a token that spells nothing never advances anything");
    assert_eq!(*refusal, TokenizerError::EmptyToken(0));
}

#[test]
fn a_merge_rule_that_is_not_a_pair_is_refused() {
    for malformed in ["nospace", " leading", "three way merge"] {
        let mut builder = Builder::byte_level().byte_alphabet();
        builder = builder.merge_raw(malformed.as_bytes());
        let refusal_original = builder.build();
        let refusal = refusal_original
            .refusal()
            .expect("a merge rule must name exactly two sides");
        assert_eq!(*refusal, TokenizerError::MalformedMerge(0));
    }
}

#[test]
fn text_past_the_allowance_is_refused_rather_than_truncated() {
    let tokenizer_original = Builder::sentence_piece()
        .text("a", 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original.tokenizer().expect("a vocabulary");
    let too_long = vec![b'a'; MAX_ENCODE_BYTES + 1];
    assert_eq!(
        tokenizer
            .encode(&too_long, EncodeOptions::without_framing())
            .expect_err("a truncated prompt is a different prompt"),
        TokenizerError::TextTooLong {
            bytes: MAX_ENCODE_BYTES + 1,
            limit: MAX_ENCODE_BYTES,
        }
    );
}

#[test]
fn a_token_id_past_the_end_of_the_vocabulary_is_refused_on_decode() {
    let tokenizer_original = Builder::sentence_piece()
        .text("a", 0.0)
        .token(b"<|end|>", CONTROL, 0.0)
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a two-token vocabulary");
    assert_eq!(
        tokenizer
            .decode(&[2], DecodeOptions::verbatim())
            .expect_err("there is no token 2"),
        TokenizerError::TokenOutsideVocabulary {
            token: 2,
            vocabulary: 2,
        }
    );
}

#[test]
fn a_byte_token_that_is_not_spelled_as_a_byte_is_refused() {
    let tokenizer_original = Builder::sentence_piece()
        .token(b"<0xZZ>", BYTE, 0.0)
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with a broken byte token");
    assert_eq!(
        tokenizer
            .decode(&[0], DecodeOptions::verbatim())
            .expect_err("a byte token must spell a byte"),
        TokenizerError::MalformedByteToken(0)
    );
}

/// The byte-level half of the "a byte with nowhere to go" refusal.
///
/// `a_byte_with_no_token_and_no_declared_fallback_is_refused` above builds a **SentencePiece**
/// vocabulary and exercises `spm::resegment`. Every byte-level test in this suite calls
/// `Builder::byte_alphabet()`, which installs all 256 alphabet tokens, so the byte-level refusal at
/// `bpe.rs` had no test at all: the hole it guards is a byte-level vocabulary missing one of the
/// 256 alphabet characters, which is a hole in the model's own vocabulary.
#[test]
fn a_byte_level_vocabulary_missing_an_alphabet_character_is_refused_not_dropped() {
    // Every alphabet character except the one that spells `b`, so `b` has no piece anywhere.
    let missing = crate::bpe::byte_to_alphabet(b'b');
    let mut builder = Builder::byte_level();
    for byte in 0u16..256 {
        let character = crate::bpe::byte_to_alphabet(byte as u8);
        if character != missing {
            builder = builder.text(&character.to_string(), 0.0);
        }
    }
    let tokenizer_original = builder.build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with one hole in it");
    // Only the character for `b` was left out, and it sorts after `a`, so `a` keeps index 97.
    assert_eq!(
        tokenizer
            .encode(b"a", EncodeOptions::without_framing())
            .expect("a byte the alphabet still spells"),
        vec![u32::from(b'a')],
        "the vocabulary answers for every byte it does spell"
    );
    let refusal = tokenizer
        .encode(b"b", EncodeOptions::without_framing())
        .expect_err("a hole in the model's own vocabulary must not be papered over");
    assert_eq!(refusal, TokenizerError::ByteWithoutFallback(b'b'));
}

/// A byte-level piece whose spelling is outside the 256-character alphabet cannot be turned back
/// into bytes, and saying so is the only answer that neither drops it nor invents one.
#[test]
fn a_byte_level_piece_outside_the_alphabet_is_refused_on_decode() {
    // U+0144 is not one of the 256 alphabet characters; `the_byte_level_alphabet_is_a_bijection…`
    // asserts that directly.
    let tokenizer_original = Builder::byte_level().text("\u{0144}", 0.0).build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a byte-level vocabulary with an off-alphabet piece");
    let refusal = tokenizer
        .decode(&[0], DecodeOptions::verbatim())
        .expect_err("a character with no byte has no bytes to hand back");
    assert_eq!(
        refusal,
        TokenizerError::UndecodableToken {
            token: 0,
            character: '\u{0144}'
        }
    );
}

/// The one refusal that is not about the vocabulary: the file could not be read at all.
///
/// `Tokenizer::open_frozen` is the only public constructor that touches the filesystem, and its
/// reader's words are carried through rather than replaced by a generic message.
#[test]
fn a_model_file_that_cannot_be_read_is_refused_in_the_readers_own_words() {
    let missing = std::path::Path::new("/nonexistent/tenta-tokenizer/no-such-model.gguf");
    let mut original = crate::tokenizer::TokenizerConstruction::prepare(
        crate::tokenizer::TokenizerOpenInput::prepare(
            missing.to_path_buf(),
            tenta_model_formats::GgufLimits::default(),
        ),
        crate::tokenizer::TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: crate::source::VocabularyLimits::default(),
        },
    );
    assert!(!crate::tokenizer::Tokenizer::open_frozen(&mut original));
    let cause = original
        .source_refusal()
        .expect("the actual raw GGUF read refusal");
    assert!(
        !cause.to_string().is_empty(),
        "the original reader cause reaches the caller"
    );
    let tenta_model_formats::GgufRefusalView::Io(cause) = cause else {
        panic!("the missing file retains its actual IO refusal");
    };
    let first = cause as *const _;
    assert!(!crate::tokenizer::Tokenizer::open_frozen(&mut original));
    let tenta_model_formats::GgufRefusalView::Io(cause) =
        original.source_refusal().expect("same raw cause")
    else {
        panic!("the original IO refusal remains selected");
    };
    assert_eq!(cause as *const _, first);
    let crate::tokenizer::TokenizerConstructionOutcome::Interrupted(original) =
        original.into_ready()
    else {
        panic!("a missing file cannot become either ready branch");
    };
    assert!(
        !original
            .source_refusal()
            .expect("retained raw cause")
            .to_string()
            .is_empty()
    );
}

#[test]
fn duplicate_token_refusal_retains_original_map_key_and_raw_input() {
    let mut original = Builder::sentence_piece()
        .text("a", 0.0)
        .text("a", 1.0)
        .build();
    let first = original.refusal().expect("the raw duplicate refusal") as *const _;
    let raw = original
        .vocabulary
        .raw
        .as_ref()
        .expect("the original raw input");
    let tokens = raw.tokens.as_ptr();
    assert_eq!(raw.tokens.len(), 2);
    assert_eq!(
        original
            .vocabulary
            .by_text
            .as_ref()
            .expect("the original map")
            .len(),
        1
    );
    assert_eq!(original.vocabulary.pending_key.as_deref(), Some(&b"a"[..]));
    assert!(!crate::tokenizer::Tokenizer::assemble(&mut original));
    assert_eq!(
        original.refusal().expect("same raw duplicate") as *const _,
        first
    );
    assert_eq!(
        original
            .vocabulary
            .raw
            .as_ref()
            .expect("same raw input")
            .tokens
            .as_ptr(),
        tokens
    );
    assert!(original.vocabulary.merges.is_none());
    assert!(original.tokenizer().is_none());
}

#[test]
fn later_malformed_merge_retains_prior_maps_and_raw_input_through_reentry() {
    let mut original = Builder::byte_level()
        .byte_alphabet()
        .merge_raw(b"a b")
        .merge_raw(b"malformed")
        .build();
    assert_eq!(original.refusal(), Some(&TokenizerError::MalformedMerge(1)));
    let first = original.refusal().expect("the original merge refusal") as *const _;
    let raw = original
        .vocabulary
        .raw
        .as_ref()
        .expect("original raw input");
    let tokens = raw.tokens.as_ptr();
    let merges = raw.merges.as_ptr();
    assert_eq!(raw.merges.len(), 2);
    let token_map = original
        .vocabulary
        .by_text
        .as_ref()
        .expect("original token map");
    assert_eq!(token_map.len(), raw.tokens.len());
    let token_key = token_map
        .get_key_value(&b"a"[..])
        .expect("original token key")
        .0
        .as_ptr();
    // The rule `a b` by the pair of its sides' spellings; `ab` is no token, so it is numbered
    // first past the tokens.
    let a_b = pair_key(token_map[&b"a"[..]], token_map[&b"b"[..]]);
    let ab = raw.tokens.len() as u32;
    let merge_map = original
        .vocabulary
        .merges
        .as_ref()
        .expect("original merge map");
    assert_eq!(merge_map.len(), 1);
    let (merge_key, merge) = merge_map
        .get_key_value(&a_b)
        .expect("preceding valid merge");
    let merge_key: *const u64 = merge_key;
    assert_eq!(
        *merge,
        Merge {
            rank: 0,
            merged: ab
        }
    );
    assert!(original.vocabulary.pending_key.is_none());
    assert!(original.vocabulary.byte_fallback.is_none());
    assert!(original.tokenizer().is_none());
    assert!(!crate::tokenizer::Tokenizer::assemble(&mut original));
    assert_eq!(
        original.refusal().expect("same first refusal") as *const _,
        first
    );
    let crate::tokenizer::TokenizerConstructionOutcome::Interrupted(original) =
        original.into_ready()
    else {
        panic!("the malformed merge cannot become either ready branch");
    };
    assert_eq!(original.refusal(), Some(&TokenizerError::MalformedMerge(1)));
    let raw = original
        .vocabulary
        .raw
        .as_ref()
        .expect("retained raw input");
    assert_eq!(raw.tokens.as_ptr(), tokens);
    assert_eq!(raw.merges.as_ptr(), merges);
    assert_eq!(
        original
            .vocabulary
            .by_text
            .as_ref()
            .expect("retained token map")
            .get_key_value(&b"a"[..])
            .expect("retained token key")
            .0
            .as_ptr(),
        token_key
    );
    let (retained_key, retained_merge) = original
        .vocabulary
        .merges
        .as_ref()
        .expect("retained merge map")
        .get_key_value(&a_b)
        .expect("retained prior rank");
    assert_eq!(retained_key as *const u64, merge_key);
    assert_eq!(
        *retained_merge,
        Merge {
            rank: 0,
            merged: ab
        }
    );
    assert!(original.vocabulary.pending_key.is_none());
    assert!(original.vocabulary.byte_fallback.is_none());
    assert!(original.tokenizer().is_none());
}
