// =============================================================================
// File: synthetic.rs
// Description: Hand-built vocabularies small enough that the right answer is worked out on paper.
// Example: cargo test -p tenta-tokenizer synthetic
// =============================================================================

//! Everything here is checked against an expectation derived by hand, not against a recorded run.
//! A test whose expectation came out of the implementation proves the implementation has not
//! changed, which is a different and much weaker claim than the one these make.

use super::{Builder, CONTROL, USER_DEFINED};
use crate::bpe::{alphabet_to_byte, byte_to_alphabet};
use crate::decode::DecodeOptions;
use crate::tokenizer::{AddedTokens, EncodeOptions, PromptText, SpecialTokenParsing};
use crate::unicode_class::{UnicodeClass, class_of, is_pre_tokenizer_whitespace};
use std::collections::HashSet;

#[test]
fn sentence_piece_merges_by_score_and_not_by_length() {
    // `ab` and `bc` both exist. Greedy-longest-first from the left would take `ab` and leave `c`;
    // SentencePiece takes the higher-scoring pair, which here is `bc`.
    let tokenizer_original = Builder::sentence_piece()
        .text("a", -9.0)
        .text("b", -9.0)
        .text("c", -9.0)
        .text("ab", -5.0)
        .text("bc", -1.0)
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a five-token vocabulary");
    assert_eq!(
        tokenizer
            .encode(b"abc", EncodeOptions::without_framing())
            .expect("an encode"),
        vec![0, 4],
        "a + bc, because bc scores higher than ab"
    );

    // Flip the two scores and the split flips with them. Nothing else changes, which is what makes
    // this a test of the score and not of the vocabulary's order.
    let flipped_original = Builder::sentence_piece()
        .text("a", -9.0)
        .text("b", -9.0)
        .text("c", -9.0)
        .text("ab", -1.0)
        .text("bc", -5.0)
        .build();
    let flipped = flipped_original
        .tokenizer()
        .expect("a five-token vocabulary");
    assert_eq!(
        flipped
            .encode(b"abc", EncodeOptions::without_framing())
            .expect("an encode"),
        vec![3, 2],
        "ab + c, because now ab scores higher"
    );
}

#[test]
fn sentence_piece_falls_back_to_bytes_only_for_what_it_cannot_spell() {
    let tokenizer_original = Builder::sentence_piece()
        .text("ok", -1.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original.tokenizer().expect("a vocabulary");
    let tokens = tokenizer
        .encode("ok\u{1F600}".as_bytes(), EncodeOptions::without_framing())
        .expect("an encode");
    let emoji: Vec<u32> = "\u{1F600}"
        .bytes()
        .map(|byte| 1 + u32::from(byte))
        .collect();
    let mut expected = vec![0];
    expected.extend(emoji);
    assert_eq!(tokens, expected, "the piece it knows, then four raw bytes");
}

#[test]
fn the_byte_level_alphabet_is_a_bijection_over_all_256_bytes() {
    let mut seen = HashSet::new();
    for byte in 0u16..256 {
        let byte = byte as u8;
        let character = byte_to_alphabet(byte);
        assert!(
            seen.insert(character),
            "{character:?} spells two different bytes"
        );
        assert_eq!(
            alphabet_to_byte(character),
            Some(byte),
            "{character:?} does not read back as {byte:#04x}"
        );
        assert!(
            !character.is_whitespace() && !character.is_control(),
            "{character:?} must not be whitespace or a control character"
        );
    }
    assert_eq!(seen.len(), 256);
    // Characters outside the alphabet stand for no byte at all.
    for outside in ['\u{0144}', '\u{4E00}', '\u{1F600}', ' ', '\u{0000}'] {
        assert_eq!(alphabet_to_byte(outside), None, "{outside:?}");
    }
}

#[test]
fn the_qwen_pre_tokenizer_splits_digits_one_at_a_time_and_keeps_letter_runs_whole() {
    let tokenizer_original = Builder::byte_level().byte_alphabet().build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a byte-level vocabulary with no merges");
    // With no merge rules at all, every piece stays one alphabet character, so the token count is
    // the byte count and the split itself is what the next test measures.
    let tokens = tokenizer
        .encode(b"a1", EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(tokens.len(), 2);

    // One merge rule that would join two digits. The pre-tokenizer splits every digit into its own
    // piece first, so the rule can never apply — the behaviour both Qwen pre-tokenizers share, and
    // that a Llama 3 pre-tokenizer would get wrong by merging up to three digits.
    let with_merge_original = Builder::byte_level()
        .byte_alphabet()
        .merge("1", "2")
        .merge("a", "b")
        .build();
    let with_merge = with_merge_original
        .tokenizer()
        .expect("a byte-level vocabulary with two merges");
    let digits = with_merge
        .encode(b"12", EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(digits.len(), 2, "digits never merge across the split");
    let letters = with_merge
        .encode(b"ab", EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(
        letters.len(),
        2,
        "and `ab` is one piece, but its merged text has no token so it falls to two"
    );
}

#[test]
fn the_qwen_pre_tokenizer_keeps_a_letter_run_and_its_combining_marks_together() {
    let tokenizer_original = Builder::byte_level().byte_alphabet().build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a byte-level vocabulary");
    // `e` + U+0301 is a letter followed by a mark, and this pre-tokenizer keeps them in one piece;
    // the earlier Qwen 2 pattern would have cut between them.
    let text = "e\u{0301}";
    let tokens = tokenizer
        .encode(text.as_bytes(), EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(tokens.len(), text.len(), "one alphabet character per byte");
    let back = tokenizer
        .decode(&tokens, DecodeOptions::verbatim())
        .expect("a decode");
    assert_eq!(back, text.as_bytes(), "and the bytes survive the trip");
}

#[test]
fn markers_are_split_longest_first_so_a_shorter_one_inside_a_longer_one_never_wins() {
    let tokenizer_original = Builder::sentence_piece()
        .text("x", -1.0)
        .token(b"<|im|>", CONTROL, 0.0)
        .token(b"<|im_start|>", CONTROL, 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with two nested markers");
    assert_eq!(
        tokenizer
            .encode(b"<|im_start|>", EncodeOptions::without_framing())
            .expect("an encode"),
        vec![2],
        "the twelve-character marker wins over the six-character one inside it"
    );
    assert_eq!(
        tokenizer
            .encode(b"<|im|>", EncodeOptions::without_framing())
            .expect("an encode"),
        vec![1]
    );
}

#[test]
fn treating_markers_as_text_still_splits_the_ones_the_model_defined_itself() {
    let tokenizer_original = Builder::sentence_piece()
        .text("\u{2581}", -9.0)
        .token(b"<|im_end|>", CONTROL, 0.0)
        .token(b"<tool_call>", USER_DEFINED, 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with one control and one user-defined marker");
    let as_text = EncodeOptions {
        special_tokens: SpecialTokenParsing::AsText,
        added: AddedTokens::None,
    };

    let control = tokenizer.encode(b"<|im_end|>", as_text).expect("an encode");
    assert!(
        control.len() > 1 && !control.contains(&1),
        "a control marker asked for as text must be spelled out, got {control:?}"
    );

    let user_defined = tokenizer
        .encode(b"<tool_call>", as_text)
        .expect("an encode");
    assert_eq!(
        user_defined,
        vec![2],
        "a marker the model's own tooling defined is split out whatever the caller asks"
    );
}

/// **A control marker spelled in a client's part of a prompt is text; one in the deployment's part
/// is the marker** (the special-token injection fix), and so is a user-defined one (Gemma 4's row 8).
/// Worked by hand: the vocabulary has `a`, the control marker `<|im_end|>` (id 2), the user-defined
/// `<tool_call>` (id 3) and byte fallback (`<0xNN>` at 4 + byte). Markup `a<|im_end|>` then content
/// `<|im_end|>a<tool_call>`; then markup `a<tool_call>`.
///
/// Mutation caught: parsing gated markers everywhere (`MarkerGate::Everywhere` for a prompt), so
/// the content's `<|im_end|>` becomes id 2; parsing them nowhere, so the markup's does not;
/// treating a spelling that only *starts* in markup as markup; splitting the user-defined marker
/// out of content, or not out of markup.
#[test]
fn a_control_marker_is_parsed_only_in_the_deployments_part_of_a_prompt() {
    let tokenizer_original = Builder::sentence_piece()
        .text("\u{2581}", -9.0)
        .text("a", -9.0)
        .token(b"<|im_end|>", CONTROL, 0.0)
        .token(b"<tool_call>", USER_DEFINED, 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original.tokenizer().expect("a vocabulary");
    let spelled =
        |text: &str| -> Vec<u32> { text.bytes().map(|byte| 4 + u32::from(byte)).collect() };

    let mut prompt = PromptText::markup("a<|im_end|>");
    prompt.push_content("<|im_end|>a<tool_call>");
    let tokens = tokenizer
        .encode_prompt(&prompt, AddedTokens::None)
        .expect("an encode");
    let mut expected = vec![1, 2];
    expected.extend(spelled("<|im_end|>"));
    expected.push(1);
    // its `a` is the vocabulary's `a`, every other byte its fallback
    expected.extend(
        "<tool_call>"
            .bytes()
            .map(|byte| if byte == b'a' { 1 } else { 4 + u32::from(byte) }),
    );
    assert_eq!(tokens, expected);
    // the user-defined marker in markup is the marker
    let markup = tokenizer
        .encode_prompt(&PromptText::markup("a<tool_call>"), AddedTokens::None)
        .expect("an encode");
    assert_eq!(markup, vec![1, 3]);

    // A spelling that straddles the boundary touches a client's byte, so it is text.
    let mut straddling = PromptText::markup("<|im_");
    straddling.push_content("end|>");
    let tokens = tokenizer
        .encode_prompt(&straddling, AddedTokens::None)
        .expect("an encode");
    assert_eq!(tokens, spelled("<|im_end|>"));
    assert!(!tokens.contains(&2));

    // Whole markup is `AsMarkers`, id for id; whole content is `AsText` where it spells no user-defined marker, and
    // where it does it holds no marker at all.
    let content = tokenizer
        .encode_prompt(
            &PromptText::content("<|im_end|><tool_call>a<|im_end|>"),
            AddedTokens::None,
        )
        .expect("an encode");
    assert!(
        !content.contains(&2) && !content.contains(&3),
        "{content:?}"
    );
    for text in ["a<|im_end|>a", "<|im_end|><tool_call>a<|im_end|>"] {
        assert_eq!(
            tokenizer
                .encode_prompt(&PromptText::markup(text), AddedTokens::None)
                .expect("an encode"),
            tokenizer
                .encode(text.as_bytes(), EncodeOptions::without_framing())
                .expect("an encode"),
        );
        if text.contains("<tool_call>") {
            continue;
        }
        assert_eq!(
            tokenizer
                .encode_prompt(&PromptText::content(text), AddedTokens::None)
                .expect("an encode"),
            tokenizer
                .encode(
                    text.as_bytes(),
                    EncodeOptions {
                        special_tokens: SpecialTokenParsing::AsText,
                        added: AddedTokens::None,
                    },
                )
                .expect("an encode"),
        );
    }
}

/// **The boundary between markup and content is not a token boundary.** A SentencePiece vocabulary
/// that merges `ab` reads markup `a` then content `b` as the one token `ab`, exactly as the concatenation
/// — so a conversation with no marker in its content tokenizes as it did before the split.
///
/// Mutation caught: encoding each part on its own (the answer becomes `a`, `b`).
/// **Many parts, many markers: each spelling is judged by its own part.** Three hundred
/// alternating parts — markup `a<|im_end|>`, content `<|im_end|>a` — and a straddling spelling at
/// every markup-to-content edge's neighbour: every markup marker is id 2, no content one is, and
/// the ids are exactly the parts' worked-out ids. This drives the binary search over a long range
/// list at every position.
///
/// Mutation caught: an off-by-one in `MarkerGate::admits` (`<` for `<=` in the search, or `>` for
/// `>=` in the overlap), which admits the content marker that starts where a markup part ends or
/// refuses the markup marker that ends where a content part starts.
#[test]
fn many_markers_over_many_parts_are_each_judged_by_their_own_part() {
    let tokenizer_original = Builder::sentence_piece()
        .text("\u{2581}", -9.0)
        .text("a", -9.0)
        .token(b"<|im_end|>", CONTROL, 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original.tokenizer().expect("a vocabulary");
    let spelled: Vec<u32> = "<|im_end|>"
        .bytes()
        .map(|byte| 3 + u32::from(byte))
        .collect();
    let mut prompt = PromptText::new();
    let mut expected = Vec::new();
    for _ in 0..150 {
        prompt.push_markup("a<|im_end|>");
        expected.extend([1, 2]);
        prompt.push_content("<|im_end|>a");
        expected.extend(&spelled);
        expected.push(1);
    }
    // One spelling split across a markup and a content part, at the end.
    prompt.push_markup("<|im_");
    prompt.push_content("end|>");
    expected.extend(&spelled);
    assert_eq!(prompt.content_ranges().len(), 151);
    assert_eq!(
        tokenizer
            .encode_prompt(&prompt, AddedTokens::None)
            .expect("an encode"),
        expected
    );
}

#[test]
fn a_prompt_is_tokenized_in_one_pass_across_its_parts() {
    let tokenizer_original = Builder::sentence_piece()
        .text("a", -9.0)
        .text("b", -9.0)
        .text("ab", -1.0)
        .build();
    let tokenizer = tokenizer_original.tokenizer().expect("a vocabulary");
    let mut prompt = PromptText::markup("a");
    prompt.push_content("b");
    assert_eq!(
        tokenizer
            .encode_prompt(&prompt, AddedTokens::None)
            .expect("an encode"),
        vec![2]
    );
}

#[test]
fn the_space_prefix_is_added_after_a_marker_and_not_in_the_middle_of_text() {
    let tokenizer_original = Builder::sentence_piece()
        .text("\u{2581}", -9.0)
        .text("a", -9.0)
        .token(b"<|im_end|>", CONTROL, 0.0)
        .space_prefix(Some(true))
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original.tokenizer().expect("a vocabulary");
    assert_eq!(
        tokenizer
            .encode(b"a<|im_end|>a", EncodeOptions::without_framing())
            .expect("an encode"),
        vec![0, 1, 2, 0, 1],
        "a space before the first piece and before the piece after the marker, and nowhere else"
    );
}

#[test]
fn the_unicode_classes_are_the_categories_they_claim_to_be() {
    for (letter, class) in [
        ('a', UnicodeClass::LowerLetter),
        ('Z', UnicodeClass::UpperLetter),
        ('ż', UnicodeClass::LowerLetter),
        ('Ω', UnicodeClass::UpperLetter),
        ('д', UnicodeClass::LowerLetter),
        ('ǅ', UnicodeClass::UpperLetter),
        ('中', UnicodeClass::OtherLetter),
        ('ᄀ', UnicodeClass::OtherLetter),
        ('\u{20000}', UnicodeClass::OtherLetter),
        ('ʰ', UnicodeClass::OtherLetter),
        ('ﬁ', UnicodeClass::LowerLetter),
    ] {
        assert_eq!(class_of(letter), Some(class), "{letter:?}");
        assert!(class.is_letter());
    }
    for number in ['0', '9', '٣', '½', '\u{2160}', '\u{3007}', '\u{1D7CE}'] {
        assert_eq!(class_of(number), Some(UnicodeClass::Number), "{number:?}");
    }
    for mark in [
        '\u{0301}',
        '\u{0327}',
        '\u{064B}',
        '\u{093C}',
        '\u{20D0}',
        '\u{E0100}',
    ] {
        assert_eq!(class_of(mark), Some(UnicodeClass::Mark), "{mark:?}");
    }
    for neither in [
        ' ',
        '\n',
        '.',
        '$',
        '\u{1F600}',
        '\u{3000}',
        '\u{00A0}',
        '\u{0000}',
    ] {
        assert_eq!(class_of(neither), None, "{neither:?}");
    }
}

#[test]
fn pre_tokenizer_whitespace_is_the_unicode_white_space_property_and_nothing_else() {
    let expected: Vec<char> = "\u{0009}\u{000A}\u{000B}\u{000C}\u{000D}\u{0020}\u{0085}\u{00A0}\
        \u{1680}\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\
        \u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}"
        .chars()
        .collect();
    for codepoint in &expected {
        assert!(
            is_pre_tokenizer_whitespace(*codepoint),
            "{:?} is White_Space",
            *codepoint as u32
        );
    }
    // U+200B ZERO WIDTH SPACE and U+180E MONGOLIAN VOWEL SEPARATOR look like whitespace and are
    // not; treating them as whitespace would move a split boundary.
    for not_whitespace in ['\u{200B}', '\u{180E}', '\u{FEFF}', 'a', '\u{0000}'] {
        assert!(!is_pre_tokenizer_whitespace(not_whitespace));
    }
    let counted = (0u32..0x11000)
        .filter_map(char::from_u32)
        .filter(|codepoint| is_pre_tokenizer_whitespace(*codepoint))
        .count();
    assert_eq!(counted, expected.len(), "no extra codepoint sneaks in");
}

#[test]
fn a_byte_level_round_trip_carries_every_byte_a_utf8_text_is_made_of() {
    let tokenizer_original = Builder::byte_level().byte_alphabet().build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a byte-level vocabulary");
    for text in [
        "Zażółć gęślą jaźń",
        "Съешь же ещё",
        "今日はいい天気",
        "\u{1F600}\u{1F1F5}\u{1F1F1}",
        "e\u{0301}a\u{0300}\u{0327}",
        "  \t\n\r\n   ",
        "1234567890",
        "It's a test.",
    ] {
        let tokens = tokenizer
            .encode(text.as_bytes(), EncodeOptions::without_framing())
            .expect("an encode");
        let back = tokenizer
            .decode(&tokens, DecodeOptions::verbatim())
            .expect("a decode");
        assert_eq!(back, text.as_bytes(), "{text:?} lost a byte");
    }
}

/// **A merge rule whose result is no token still merges on**, as the rule's text reads: `a b` makes
/// `ab`, which no token spells, and `ab c` joins it with `c` into the token `abc`. A piece left
/// holding `ab` is spelled out one alphabet character at a time.
///
/// **Mutation caught (`vocabulary.rs`): a rule whose side or result is no token dropped** at the
/// build of the merge table, so `abc` stayed three characters and the first assertion failed.
#[test]
fn a_merge_whose_result_is_no_token_is_merged_on_by_a_later_rule() {
    let original = Builder::byte_level()
        .byte_alphabet()
        .text("abc", 0.0)
        .merge("a", "b")
        .merge("ab", "c")
        .build();
    let tokenizer = original.tokenizer().expect("a byte-level vocabulary");
    let ids = |text: &[u8]| {
        tokenizer
            .encode(text, EncodeOptions::without_framing())
            .expect("an encode")
    };
    assert_eq!(ids(b"abc"), vec![256]);
    assert_eq!(ids(b"ab"), vec![u32::from(b'a'), u32::from(b'b')]);
    assert_eq!(
        ids(b"abd"),
        vec![u32::from(b'a'), u32::from(b'b'), u32::from(b'd')]
    );
}

/// **The earliest of two rules naming one pair wins**, as llama.cpp's rank table keeps the first
/// it is given (`bpe_ranks.emplace`): `a b` at rank 0 and again at rank 2 ranks before `b c` at
/// rank 1, so `abc` is `ab` + `c`.
///
/// **Mutation caught (`vocabulary.rs`): the later rule written over the earlier** (`insert` for
/// `entry().or_insert`), which moves `a b` behind `b c`: `abc` became `a` + `bc`.
#[test]
fn the_earliest_of_two_rules_for_one_pair_wins() {
    let original = Builder::byte_level()
        .byte_alphabet()
        .text("ab", 0.0)
        .text("bc", 0.0)
        .merge("a", "b")
        .merge("b", "c")
        .merge("a", "b")
        .build();
    let tokenizer = original.tokenizer().expect("a byte-level vocabulary");
    assert_eq!(
        tokenizer
            .encode(b"abc", EncodeOptions::without_framing())
            .expect("an encode"),
        vec![256, u32::from(b'c')]
    );
}

/// **`qwen4` takes a word the vocabulary holds whole before it joins**, as tiktoken does (`encode_ordinary` looks a
/// piece up whole first): `abc` is a token, so `qwen35`, which merges by its list (`a b` gives `ab`, and no rule joins
/// `ab` and `c`), spells `ab` + `c` and `qwen4` the one token; a word that is no token (`abd`) joins `ab` and stops;
/// ` abc` is no token, and under tiktoken's join `ab` then `abc` are tokens, so it is the space and `abc`. The split
/// itself is Qwen 3.5's under both.
///
/// **Mutation caught.** `qwen4` read as `qwen35` (no whole-word lookup, the list's merge): `abc` became two tokens; the
/// lookup applied to every algorithm: `qwen35`'s `abc` became one; `qwen4` merging by the list: ` abc` became three.
#[test]
fn qwen4_takes_a_whole_word_token_before_it_joins() {
    let build = |pre_tokenizer: &str| {
        let mut builder = Builder::byte_level()
            .byte_alphabet()
            .text("ab", 0.0)
            .text("abc", 0.0)
            .merge("a", "b");
        builder.pre_tokenizer = pre_tokenizer.to_owned();
        builder.build()
    };
    let (qwen35, qwen4) = (build("qwen35"), build("qwen4"));
    let qwen35 = qwen35.tokenizer().expect("a qwen35 vocabulary");
    let qwen4 = qwen4.tokenizer().expect("a qwen4 vocabulary");
    assert_eq!(
        qwen4.algorithm(),
        crate::tokenizer::TokenizerAlgorithm::Qwen4ByteLevel
    );
    let ids = |tokenizer: &crate::tokenizer::Tokenizer, text: &[u8]| {
        tokenizer
            .encode(text, EncodeOptions::without_framing())
            .expect("an encode")
    };
    assert_eq!(ids(qwen35, b"abc"), vec![256, u32::from(b'c')]);
    assert_eq!(ids(qwen4, b"abc"), vec![257]);
    assert_eq!(ids(qwen4, b"abd"), vec![256, u32::from(b'd')]);
    assert_eq!(ids(qwen4, b"abc abc"), vec![257, u32::from(b' '), 257]);
}

/// **`qwen4` joins by the joined spelling's rank, never by the merge list** (tiktoken's `byte_pair_merge`): the
/// list holds one rule nothing here uses, yet `xyzw` joins `yz` (id 256, the lowest) before `xy` (257), then `yzw`
/// (258), and is `x` + `yzw`; `xyz` stops at `x` + `yz`. A special token's spelling is no rank: the control token `zw`
/// is never joined out of text, so `zw` is two bytes.
///
/// **Mutation caught.** Joined leftmost first instead of lowest rank: `xyzw` became `xy` + `z` + `w`; a control
/// spelling joined: `zw` became one token.
#[test]
fn qwen4_joins_by_the_lowest_ranked_joined_spelling() {
    let mut builder = Builder::byte_level()
        .byte_alphabet()
        .text("yz", 0.0)
        .text("xy", 0.0)
        .text("yzw", 0.0)
        .token(b"zw", CONTROL, 0.0)
        .merge("q", "q");
    builder.pre_tokenizer = "qwen4".to_owned();
    let original = builder.build();
    let tokenizer = original.tokenizer().expect("a qwen4 vocabulary");
    let ids = |text: &[u8]| {
        tokenizer
            .encode(
                text,
                EncodeOptions {
                    special_tokens: SpecialTokenParsing::AsText,
                    added: AddedTokens::None,
                },
            )
            .expect("an encode")
    };
    assert_eq!(ids(b"xyzw"), vec![u32::from(b'x'), 258]);
    assert_eq!(ids(b"xyz"), vec![u32::from(b'x'), 256]);
    assert_eq!(ids(b"zw"), vec![u32::from(b'z'), u32::from(b'w')]);
}

/// **A prompt's cut ends a piece** ([`PromptText::push_cut`]): `ab` written as one piece is the token `ab`, cut
/// between `a` and `b` it is two bytes; a marker spelled across a cut is not the marker; a prompt with no cut is the
/// one-pass encoding.
#[test]
fn a_prompts_cut_ends_a_piece() {
    let mut builder = Builder::byte_level()
        .byte_alphabet()
        .text("ab", 0.0)
        .token(b"<m>", CONTROL, 0.0)
        .merge("a", "b");
    builder.pre_tokenizer = "qwen4".to_owned();
    let original = builder.build();
    let tokenizer = original.tokenizer().expect("a qwen4 vocabulary");
    let encode = |prompt: &PromptText| {
        tokenizer
            .encode_prompt(prompt, AddedTokens::None)
            .expect("an encode")
    };
    let whole = PromptText::markup("ab<m>");
    assert_eq!(encode(&whole), vec![256, 257]);
    let mut cut = PromptText::new();
    cut.push_markup("a");
    cut.push_cut();
    cut.push_markup("b<");
    cut.push_cut();
    cut.push_markup("m>");
    assert_eq!(cut.cuts(), &[1, 3]);
    assert_eq!(
        encode(&cut),
        vec![
            u32::from(b'a'),
            u32::from(b'b'),
            u32::from(b'<'),
            u32::from(b'm'),
            u32::from(b'>')
        ]
    );
    let mut trailing = PromptText::markup("ab");
    trailing.push_cut();
    trailing.push_cut();
    assert_eq!(encode(&trailing), vec![256]);
}

#[test]
fn tekken_groups_numbers_from_the_right_and_separates_contractions() {
    let source = Builder::byte_level()
        .model("gpt2", "tekken-num3")
        .byte_alphabet()
        .text("123", 0.)
        .text("234", 0.)
        .text("567", 0.)
        .text("I'm", 0.)
        .text("'m", 0.)
        .merge("a", "b")
        .build();
    let t = source.tokenizer().unwrap();
    let ids = |s: &str| {
        t.encode(s.as_bytes(), EncodeOptions::without_framing())
            .unwrap()
    };
    assert_eq!(ids("1234567"), [49, 257, 258]);
    assert_eq!(ids("123"), [256]);
    assert_eq!(ids("I'm"), [73, 260]);
    assert_eq!(ids(&"123".repeat(4096)), vec![256; 4096]);
}
