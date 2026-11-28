// =============================================================================
// File: streaming.rs
// Description: The decoder's byte arithmetic: nothing lost, nothing invented, nothing replaced.
// Example: cargo test -p tenta-tokenizer streaming
// =============================================================================

//! These tests look at **bytes**. A streaming decoder that produced U+FFFD for every half-arrived
//! character would pass any test phrased as "a `String` came out", and would corrupt every emoji in
//! every answer the server streams. So the assertions here are byte equalities and explicit checks
//! that the replacement character never appears.

use super::Builder;
use crate::decode::{DecodeOptions, LeadingSpace, SpecialTokenRendering};
use crate::error::TokenizerError;
use crate::tests::CONTROL;
use crate::tokenizer::{EncodeOptions, TokenizerConstruction};

/// A SentencePiece vocabulary whose only way to spell anything non-ASCII is one byte at a time.
fn byte_at_a_time() -> TokenizerConstruction<()> {
    let original = Builder::sentence_piece()
        .text("\u{2581}", -1.0)
        .token(b"<|end|>", CONTROL, 0.0)
        .byte_fallback()
        .build();
    original.tokenizer().expect("a byte-fallback vocabulary");
    original
}

/// The id of the `<0xNN>` token for one byte in [`byte_at_a_time`].
fn byte_token(byte: u8) -> u32 {
    2 + u32::from(byte)
}

#[test]
fn a_token_carrying_half_a_character_yields_no_text_and_no_replacement_character() {
    let tokenizer_original = byte_at_a_time();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    // U+1F600 is four bytes. Each arrives as its own token.
    let bytes = "\u{1F600}".as_bytes().to_vec();
    assert_eq!(bytes.len(), 4);

    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    let mut produced = String::new();
    for (index, byte) in bytes.iter().enumerate() {
        let chunk = stream.push(byte_token(*byte)).expect("a partial character");
        if index < 3 {
            assert_eq!(
                chunk, "",
                "byte {index} completed a character it cannot have"
            );
            assert_eq!(
                stream.pending(),
                &bytes[..=index],
                "the bytes seen so far must be held, not dropped"
            );
        }
        produced.push_str(&chunk);
    }
    assert_eq!(produced, "\u{1F600}");
    assert_eq!(stream.pending(), b"", "nothing may be left over");
    assert!(
        !produced.contains('\u{FFFD}'),
        "a replacement character is a byte the model never emitted"
    );
    assert!(
        stream.finish().is_empty(),
        "a stream standing on a character boundary hands nothing back"
    );
}

#[test]
fn the_stream_emits_exactly_the_bytes_the_tokens_spell() {
    let tokenizer_original = byte_at_a_time();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let text = "Zażółć gęślą 🙂 jaźń";
    let tokens: Vec<u32> = text.bytes().map(byte_token).collect();

    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    let mut streamed = Vec::new();
    for token in &tokens {
        streamed.extend_from_slice(stream.push(*token).expect("a chunk").as_bytes());
    }
    assert!(
        stream.finish().is_empty(),
        "a stream that spelled whole text holds nothing at the end"
    );

    let whole = tokenizer
        .decode(&tokens, DecodeOptions::verbatim())
        .expect("a whole-sequence decode");
    assert_eq!(streamed, text.as_bytes(), "the stream lost or added a byte");
    assert_eq!(
        whole, streamed,
        "the streaming and whole-sequence decoders disagree"
    );
}

/// The end of a stream, and the half of `TF-P02-033`'s `Outcome` that reads *a stream ended in the
/// middle of a character hands them back*.
///
/// Until 2026-08-22 `finish` was a refusal carrying the bytes, while
/// `tenta_request_runtime::StreamingDetokenizer::finish` released what it held and the served answer handed the
/// pending bytes to the client (the served road ends them as U+FFFD since the owner's decision of 2026-11-20). Two
/// decoders in one workspace answering the end of a stream two different ways is exactly the shape
/// this tree has paid for before, so the mechanism now answers the same thing on both sides: the
/// bytes come back. Nothing was relaxed by the change — the assertion is still on the exact bytes,
/// and it is now also an assertion that they are not made into a replacement character. Whether
/// holding bytes at the end is an *error* is the caller's, and the whole-sequence round trip that
/// requires a complete stream states it for itself.
#[test]
fn a_stream_that_ends_mid_character_hands_the_bytes_back_rather_than_replacing_them() {
    let tokenizer_original = byte_at_a_time();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    for byte in &"\u{1F600}".as_bytes()[..2] {
        assert_eq!(stream.push(byte_token(*byte)).expect("held back"), "");
    }
    assert_eq!(stream.pending(), &[0xF0, 0x9F]);
    let unfinished = stream.finish();
    assert_eq!(unfinished, vec![0xF0, 0x9F]);
    assert!(
        String::from_utf8(unfinished).is_err(),
        "the bytes come back as bytes; nothing turned them into a character"
    );
}

#[test]
fn bytes_that_can_never_be_a_character_are_refused_not_replaced() {
    let tokenizer_original = byte_at_a_time();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    // 0xC3 starts a two-byte sequence; 0x28 cannot continue one. That is not an incomplete
    // character waiting for more, it is a byte string that is no character at all.
    assert_eq!(stream.push(byte_token(0xC3)).expect("held back"), "");
    let refusal = stream
        .push(byte_token(0x28))
        .expect_err("this can never become text");
    // The refusal carries every byte still held, not only the offending one, so a caller that
    // wants the raw bytes can still have all of them — and the token whose bytes made the sequence
    // impossible, so an operator can get back to the vocabulary entry that produced it.
    assert_eq!(
        refusal,
        TokenizerError::UndecodableStream {
            token: byte_token(0x28),
            pending: vec![0xC3, 0x28],
        }
    );
}

/// The half of `TF-P02-033`'s `Outcome` that was **false of this crate on the day it was written**:
/// *bytes that will never be text end in a refusal carrying everything that was held*.
///
/// It was true of `tenta_request_runtime::StreamingDetokenizer` and false here. This decoder refused
/// with `self.pending[valid_up_to..]` — the bytes from the failure point onwards — and silently
/// dropped the whole characters in front of them, which are text it had decoded and not yet
/// released. Reproduced on the tree of 2026-08-22 before anything was changed: the refusal carried
/// `[ff]` where the sentence requires `[e2 80 94 ff]`, so the em dash `—` went missing from it.
///
/// The case is reachable on a real model and not only in a fixture: a byte-level BPE token spells an
/// arbitrary run of bytes, so one token can both finish a character and open a byte string that is
/// no character at all. 816 of `qwen38-27b`'s tokens spell a partial character.
#[test]
fn a_refusal_carries_the_text_in_front_of_the_impossible_bytes_as_well() {
    let piece = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .map(|byte| crate::bpe::byte_to_alphabet(*byte))
            .collect()
    };
    // Token 0 spells `e2 80`, the first two bytes of an em dash. Token 1 spells `94 ff`: `94`
    // finishes the em dash and `ff` appears in no UTF-8 sequence at all.
    let tokenizer_original = Builder::byte_level()
        .text(&piece(&[0xE2, 0x80]), 0.0)
        .text(&piece(&[0x94, 0xFF]), 0.0)
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a byte-level vocabulary");

    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    assert_eq!(
        stream.push(0).expect("a partial character"),
        "",
        "two bytes of an em dash are not text yet"
    );
    let refusal = stream.push(1).expect_err("ff can never be text");
    assert_eq!(
        refusal,
        TokenizerError::UndecodableStream {
            token: 1,
            pending: vec![0xE2, 0x80, 0x94, 0xFF],
        },
        "the refusal must carry the em dash in front of the impossible byte, not only the byte"
    );
}

#[test]
fn control_tokens_are_rendered_or_suppressed_as_the_caller_asks_and_never_half_way() {
    let tokenizer_original = byte_at_a_time();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let tokens = [byte_token(b'a'), 1, byte_token(b'b')];

    let rendered = tokenizer
        .decode(&tokens, DecodeOptions::verbatim())
        .expect("a verbatim decode");
    assert_eq!(rendered, b"a<|end|>b");

    let suppressed = tokenizer
        .decode(
            &tokens,
            DecodeOptions {
                special_tokens: SpecialTokenRendering::Suppressed,
                leading_space: LeadingSpace::Kept,
            },
        )
        .expect("a reader-facing decode");
    assert_eq!(suppressed, b"ab");
}

#[test]
fn the_leading_space_comes_off_only_when_asked_and_only_once() {
    // A SentencePiece vocabulary only reaches a long piece through the shorter ones, because a
    // pair is only ever merged when the merged text is itself a token. So the intermediates are
    // here too, which is what a real vocabulary looks like.
    let tokenizer_original = Builder::sentence_piece()
        .text("\u{2581}", -10.0)
        .text("A", -10.0)
        .text("l", -10.0)
        .text("a", -10.0)
        .text("m", -10.0)
        .text("\u{2581}A", -5.0)
        .text("\u{2581}Al", -4.0)
        .text("\u{2581}Ala", -3.0)
        .text("\u{2581}m", -5.0)
        .text("\u{2581}ma", -2.0)
        .space_prefix(Some(true))
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with a space prefix");
    let tokens = tokenizer
        .encode(b"Ala ma", EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(
        tokens,
        vec![7, 9],
        "the longest pieces, reached through the shorter ones"
    );

    assert_eq!(
        tokenizer
            .decode(&tokens, DecodeOptions::verbatim())
            .expect("verbatim"),
        b" Ala ma",
        "the model's own prefix is a byte and verbatim decoding keeps it"
    );
    assert_eq!(
        tokenizer
            .decode(&tokens, DecodeOptions::as_reader_text(true))
            .expect("reader text"),
        b"Ala ma",
        "only the first space comes off"
    );
}

/// A SentencePiece vocabulary that can spell `a` and `b` and **cannot** spell the escaped space,
/// so a space in the input has to come back through three byte-fallback tokens.
///
/// This is not a contrived hole. `spm::resegment` spells out any symbol the vocabulary has no piece
/// for, and on `bielik-11b` that happens on real input: corpus case `14-invalid-utf8` decoded to 77
/// bytes where its input was 70, the six extra bytes being three escaped spaces that came back as
/// `e2 96 81` each.
fn space_only_through_byte_fallback() -> TokenizerConstruction<()> {
    Builder::sentence_piece()
        .text("a", -1.0)
        .text("b", -1.0)
        .byte_fallback()
        .build()
}

/// The id of the `<0xNN>` token in [`space_only_through_byte_fallback`], whose first two ids are
/// `a` and `b`.
fn fallback_token(byte: u8) -> u32 {
    2 + u32::from(byte)
}

/// `escape_spaces` runs over every byte of the input and `unescape_spaces` used to run over one
/// piece at a time, so the two were not inverses wherever an escaped space reached byte fallback.
///
/// Reproduced before the fix, on this vocabulary and with this exact input: `b"a b"` encoded to
/// `[0, 228, 152, 131, 1]` and decoded back to `[97, 226, 150, 129, 98]` — five bytes for three,
/// with the space replaced by the three bytes of U+2581 that the caller never wrote. The decoder
/// whose contract is that it invents no byte invented two.
#[test]
fn an_escaped_space_spelled_by_byte_fallback_tokens_decodes_back_to_a_space() {
    let tokenizer_original = space_only_through_byte_fallback();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let tokens = tokenizer
        .encode(b"a b", EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(
        tokens,
        vec![
            0,
            fallback_token(0xE2),
            fallback_token(0x96),
            fallback_token(0x81),
            1
        ],
        "the escaped space has no piece, so it is spelled one byte at a time"
    );
    let back = tokenizer
        .decode(&tokens, DecodeOptions::verbatim())
        .expect("a decode");
    assert_eq!(
        back, b"a b",
        "decoding must hand back the bytes that went in, not the escaped form of them"
    );
}

/// The same three tokens through the stream, where they arrive one at a time.
#[test]
fn the_stream_undoes_the_escape_across_the_three_tokens_that_spell_it() {
    let tokenizer_original = space_only_through_byte_fallback();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let tokens = tokenizer
        .encode(b"a b", EncodeOptions::without_framing())
        .expect("an encode");

    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    let mut streamed = String::new();
    for token in &tokens {
        streamed.push_str(&stream.push(*token).expect("a chunk"));
    }
    assert!(
        stream.finish().is_empty(),
        "the run ended on a character boundary"
    );
    assert_eq!(
        streamed.as_bytes(),
        b"a b",
        "the stream must undo the escape it spans, not emit the escape character"
    );
    assert!(
        !streamed.contains('\u{2581}'),
        "U+2581 is the model's spelling of a space, not a character the caller wrote"
    );
}

/// The model's own leading space also reaches the output through byte fallback, and comes off there
/// exactly once.
#[test]
fn the_models_space_prefix_comes_off_even_when_byte_tokens_spell_it() {
    let tokenizer_original = Builder::sentence_piece()
        .text("a", -1.0)
        .text("b", -1.0)
        .space_prefix(Some(true))
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with a space prefix and no piece for the escaped space");
    let tokens = tokenizer
        .encode(b"ab", EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(
        tokens,
        vec![
            fallback_token(0xE2),
            fallback_token(0x96),
            fallback_token(0x81),
            0,
            1
        ],
        "the prefix the model asks for, spelled one byte at a time"
    );
    assert_eq!(
        tokenizer
            .decode(&tokens, DecodeOptions::verbatim())
            .expect("verbatim"),
        b" ab",
        "verbatim decoding keeps the model's own prefix, as one space"
    );
    assert_eq!(
        tokenizer
            .decode(&tokens, DecodeOptions::as_reader_text(true))
            .expect("reader text"),
        b"ab",
        "and the reader-facing decode takes that one space off"
    );
}

/// A marker is not text and was never escaped, so it is not unescaped either.
///
/// `Tokenizer::encode` splits markers out of the input and hands their spellings through untouched;
/// only text fragments go through `escape_spaces`. The inverse has to draw the same line, or a
/// marker that happens to contain U+2581 — `llama.cpp` writes infill markers like `\u{2581}<PRE>`
/// that way — would read back with a space in it.
#[test]
fn a_marker_spelling_the_escape_character_is_not_unescaped_on_the_way_out() {
    let tokenizer_original = Builder::sentence_piece()
        .text("a", -1.0)
        .token("\u{2581}<PRE>".as_bytes(), CONTROL, 0.0)
        .byte_fallback()
        .build();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("a vocabulary with a marker that contains the escape character");
    let tokens = vec![fallback_token_after_marker(0xE2), 1, 0];

    let whole = tokenizer
        .decode(&tokens, DecodeOptions::verbatim())
        .expect("a verbatim decode");
    assert_eq!(
        whole,
        [&[0xE2u8][..], "\u{2581}<PRE>".as_bytes(), b"a"].concat(),
        "the marker keeps the bytes the vocabulary spells it with"
    );

    let mut stream = tokenizer.stream(DecodeOptions::verbatim());
    let mut streamed = Vec::new();
    // The first token opens a character the marker does not finish, so the stream refuses rather
    // than inventing one - and the refusal carries the marker's own bytes, unescaped by nothing.
    let refusal = stream
        .push(tokens[0])
        .err()
        .or_else(|| stream.push(tokens[1]).err());
    match refusal {
        Some(TokenizerError::UndecodableStream { pending, .. }) => {
            streamed.extend_from_slice(&pending);
        }
        other => panic!("expected a refusal carrying the held bytes, got {other:?}"),
    }
    assert_eq!(
        streamed,
        [&[0xE2u8][..], "\u{2581}<PRE>".as_bytes()].concat(),
        "the marker's escape character survives the refusal payload too"
    );
}

/// The id of the `<0xNN>` token in the marker vocabulary above, whose first two ids are `a` and the
/// marker.
fn fallback_token_after_marker(byte: u8) -> u32 {
    2 + u32::from(byte)
}

/// What the escape costs on the way *in*, stated rather than hidden.
///
/// `escape_spaces` maps a space onto U+2581 and leaves a U+2581 the caller actually wrote alone, so
/// both inputs produce the same tokens and both decode to a space. That is SentencePiece's own
/// scheme and it is what the external reference does; the encoder is not injective here and this
/// test is where that is written down. The decoder is still exact: it is the inverse of what the
/// tokens say, and both inputs really are the same token sequence.
#[test]
fn a_literal_escape_character_and_a_space_are_one_token_sequence_by_construction() {
    let tokenizer_original = space_only_through_byte_fallback();
    let tokenizer = tokenizer_original
        .tokenizer()
        .expect("the actual fieldwise tokenizer");
    let from_space = tokenizer
        .encode(b"a b", EncodeOptions::without_framing())
        .expect("an encode");
    let from_escape = tokenizer
        .encode("a\u{2581}b".as_bytes(), EncodeOptions::without_framing())
        .expect("an encode");
    assert_eq!(
        from_space, from_escape,
        "the escape has no escape: the two inputs are one token sequence"
    );
    assert_eq!(
        tokenizer
            .decode(&from_escape, DecodeOptions::verbatim())
            .expect("a decode"),
        b"a b",
        "and the sequence spells a space, which is the only thing it can spell"
    );
}
