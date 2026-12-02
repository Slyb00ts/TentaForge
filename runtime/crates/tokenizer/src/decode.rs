// =============================================================================
// File: decode.rs
// Description: Token to bytes, and a stream that never splits a character or invents one.
// Example: let mut stream = tokenizer.stream(DecodeOptions::rendering_special_tokens());
// =============================================================================

//! Decoding is two questions that get confused with each other. *What bytes does this token spell*
//! is the model's business and is answered here once. *When have enough bytes arrived to be text*
//! is the stream's business, and is the reason a token that carries the first two bytes of a
//! four-byte emoji must produce nothing at all — not an error, and not U+FFFD.
//!
//! A replacement character is a byte the model never emitted. Emitting one loses the real bytes and
//! adds three that were not there, and it does it silently, which is why the tests here compare
//! byte strings and never `String`s.

use crate::bpe::alphabet_to_byte;
use crate::contract::TokenizerKind;
use crate::error::TokenizerError;
use crate::spm;
use crate::vocabulary::{TokenKind, Vocabulary};
use tenta_core_types::{Utf8Boundary, utf8_boundary};

/// Whether a control or unknown token appears in the decoded text or is passed over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialTokenRendering {
    /// `<|im_end|>` decodes to those eleven characters.
    AsWrittenInTheVocabulary,
    /// `<|im_end|>` decodes to nothing, which is what a reader of the answer should see.
    Suppressed,
}

/// Whether the leading space a SentencePiece model adds on the way in comes off on the way out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeadingSpace {
    /// Drop one leading space from the first piece, undoing the model's own prefix.
    Stripped,
    /// Keep every byte, which is what a byte-exact round trip needs.
    Kept,
}

/// How a token sequence turns back into bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    /// What to do with control and unknown tokens.
    pub special_tokens: SpecialTokenRendering,
    /// What to do with the model's own leading space.
    pub leading_space: LeadingSpace,
}

impl DecodeOptions {
    /// Every byte the tokens spell, including the markers and the leading space.
    ///
    /// This is the setting a byte-exactness proof uses, because it is the only one under which
    /// "the decoder lost a byte" is a statement about the decoder rather than about the options.
    #[must_use]
    pub const fn verbatim() -> Self {
        Self {
            special_tokens: SpecialTokenRendering::AsWrittenInTheVocabulary,
            leading_space: LeadingSpace::Kept,
        }
    }

    /// What a reader of a generated answer should see.
    #[must_use]
    pub const fn as_reader_text(strip_leading_space: bool) -> Self {
        Self {
            special_tokens: SpecialTokenRendering::Suppressed,
            leading_space: if strip_leading_space {
                LeadingSpace::Stripped
            } else {
                LeadingSpace::Kept
            },
        }
    }
}

/// Whether a piece belongs to the escaped text run or stands outside it as a marker.
///
/// The distinction is the encoder's, not a convenience: `Tokenizer::encode` escapes **text
/// fragments** and hands marker spellings to the output untouched, so the inverse must unescape the
/// text run and leave marker spellings alone. Writing the two over different domains is what let an
/// escaped space that came back as three byte-fallback tokens read as `\u{2581}` instead of a
/// space; see [`unescape_run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PieceRole {
    /// Part of the run of text the SentencePiece escape applies to.
    Text,
    /// A marker the encoder split out of the text and never escaped.
    Marker,
}

/// The bytes one token spells **before** the sequence-level unescape, and which run they belong to.
///
/// A byte-fallback token spells one raw byte here, which is why this cannot be the place the
/// SentencePiece escape is undone: `\u{2581}` is three bytes and can arrive as three tokens.
pub(crate) fn token_piece(
    vocabulary: &Vocabulary,
    kind: TokenizerKind,
    token: u32,
    rendering: SpecialTokenRendering,
) -> Result<(Vec<u8>, PieceRole), TokenizerError> {
    let token_kind = vocabulary.kind(token)?;
    let spelling = vocabulary.token_spelling(token)?;
    match token_kind {
        TokenKind::Control | TokenKind::Unknown => match rendering {
            SpecialTokenRendering::AsWrittenInTheVocabulary => {
                Ok((spelling.to_vec(), PieceRole::Marker))
            }
            SpecialTokenRendering::Suppressed => Ok((Vec::new(), PieceRole::Marker)),
        },
        TokenKind::UserDefined | TokenKind::Unused => Ok((spelling.to_vec(), PieceRole::Marker)),
        TokenKind::Byte => Ok((decode_byte_token(token, spelling)?, PieceRole::Text)),
        TokenKind::Normal => match kind {
            TokenizerKind::SentencePiece => Ok((spelling.to_vec(), PieceRole::Text)),
            TokenizerKind::BytePairEncoding => {
                Ok((decode_byte_level(token, spelling)?, PieceRole::Text))
            }
        },
    }
}

/// Undoes the SentencePiece space escape over a whole run of text bytes.
///
/// **This is a sequence-level transform and has to be, because its inverse is one.**
/// `Tokenizer::encode` escapes a whole text fragment: every space becomes the three bytes of
/// U+2581. Those three bytes are then tokenized like any others, and `spm::resegment` can spell
/// them with three separate byte-fallback tokens. Undoing the escape one token at a time therefore
/// cannot see the escape at all, and the space the caller wrote comes back as `\u{2581}` — three
/// bytes the input never contained, in the decoder whose contract is that it invents none.
pub(crate) fn unescape_run(kind: TokenizerKind, run: &[u8]) -> Vec<u8> {
    match kind {
        TokenizerKind::SentencePiece => spm::unescape_spaces(run),
        TokenizerKind::BytePairEncoding => run.to_vec(),
    }
}

/// **A text piece read on its own** (`gemma4`'s rule): a normal token's spelling with its escaped spaces undone, a byte
/// token's one byte as it is. A U+2581 spelled by three byte tokens therefore reads back as `▁`, as llama.cpp and
/// `transformers` read it.
pub(crate) fn piece_text(
    vocabulary: &Vocabulary,
    kind: TokenizerKind,
    token: u32,
    piece: Vec<u8>,
) -> Result<Vec<u8>, TokenizerError> {
    Ok(if vocabulary.kind(token)? == TokenKind::Byte {
        piece
    } else {
        unescape_run(kind, &piece)
    })
}

/// The bytes one token spells on its own, as a caller asking about a single id sees them.
///
/// This is the **per-token** view and it is not the sequence view: a byte-fallback token that
/// carries one third of an escaped space answers with its one raw byte, because on its own that is
/// all it is. [`unescape_run`] is what a decoded *run* goes through, and the two agree everywhere
/// except across a byte-fallback spelling of U+2581.
pub(crate) fn token_bytes(
    vocabulary: &Vocabulary,
    kind: TokenizerKind,
    token: u32,
    rendering: SpecialTokenRendering,
) -> Result<Vec<u8>, TokenizerError> {
    let (piece, role) = token_piece(vocabulary, kind, token, rendering)?;
    Ok(match role {
        PieceRole::Marker => piece,
        PieceRole::Text => unescape_run(kind, &piece),
    })
}

fn decode_byte_token(token: u32, spelling: &[u8]) -> Result<Vec<u8>, TokenizerError> {
    let malformed = TokenizerError::MalformedByteToken(token);
    if spelling.len() != 6 || &spelling[..3] != b"<0x" || spelling[5] != b'>' {
        return Err(malformed);
    }
    let high = (spelling[3] as char)
        .to_digit(16)
        .ok_or(malformed.clone())?;
    let low = (spelling[4] as char).to_digit(16).ok_or(malformed)?;
    Ok(vec![(high * 16 + low) as u8])
}

fn decode_byte_level(token: u32, spelling: &[u8]) -> Result<Vec<u8>, TokenizerError> {
    let text = std::str::from_utf8(spelling).map_err(|error| TokenizerError::InvalidUtf8 {
        offset: error.valid_up_to(),
    })?;
    let mut bytes = Vec::with_capacity(text.len());
    for character in text.chars() {
        let byte = alphabet_to_byte(character)
            .ok_or(TokenizerError::UndecodableToken { token, character })?;
        bytes.push(byte);
    }
    Ok(bytes)
}

/// Turns a run of tokens into text as it arrives, holding back an unfinished character.
///
/// The buffer never holds more than the three bytes a UTF-8 sequence can still be waiting on, so
/// there is nothing for a caller to bound: an incomplete sequence either completes on the next
/// token or the stream ends holding it, and [`Self::finish`] hands those bytes back rather than
/// substituting a replacement character that hides them.
///
/// **Not on the served text road, and so not under the owner's decision of 2026-11-20**: a served request's text is
/// `tenta_request_runtime::StreamingDetokenizer`'s, which replaces bytes that can never be text by U+FFFD
/// (evidence/TF-P02-024/streaming-detokenization-amendment-2026-11-20.md); this stream keeps its refusal for the
/// callers that decode outside a request (the examples and the tokenizer's own tests).
///
/// **The boundary rule this type applies is not written here.** It is
/// [`tenta_core_types::utf8_boundary`], which `tenta_request_runtime::StreamingDetokenizer` reads
/// too. Until 2026-08-22 each of them carried its own copy and the two **disagreed** about what a
/// refusal carries and about what the end of a stream does. What is left in this type is what
/// belongs to this layer and to no other: the vocabulary lookup, the byte-level alphabet,
/// SentencePiece unescaping, special-token rendering and the model's leading space.
#[derive(Debug)]
pub struct DecodeStream<'a> {
    vocabulary: &'a Vocabulary,
    kind: TokenizerKind,
    options: DecodeOptions,
    /// The bytes not yet released, exactly as the tokens spelled them: for SentencePiece that is
    /// the *escaped* form, because [`unescape_run`] runs over a whole released run and not over a
    /// piece.
    pending: Vec<u8>,
    /// Where the marker bytes in `pending` begin, when a marker arrived on top of an unfinished
    /// character. Bytes from here on are copied out verbatim: the encoder never escaped a marker
    /// spelling, so the decoder must not unescape one.
    verbatim_from: Option<usize>,
    at_start: bool,
    /// The model whose decoding is refused, for an algorithm that encodes but does not decode.
    refused: Option<&'static str>,
    /// Whether each text piece is unescaped on its own and a byte token copied raw (`gemma4`'s rule,
    /// `TokenizerAlgorithm::spaces_per_piece`); `pending` then holds text, not the escaped form.
    per_piece: bool,
}

impl<'a> DecodeStream<'a> {
    pub(crate) const fn new(
        vocabulary: &'a Vocabulary,
        kind: TokenizerKind,
        options: DecodeOptions,
    ) -> Self {
        Self {
            vocabulary,
            kind,
            options,
            pending: Vec::new(),
            verbatim_from: None,
            at_start: true,
            refused: None,
            per_piece: false,
        }
    }

    /// A stream that undoes the space escape in each text piece and copies a byte token's byte raw (see
    /// [`piece_text`]).
    pub(crate) const fn spaces_per_piece(mut self) -> Self {
        self.per_piece = true;
        self
    }

    /// A stream that refuses every token, by the model's name: see
    /// [`TokenizerError::UnsupportedDecode`].
    pub(crate) const fn refusing(mut self, model: &'static str) -> Self {
        self.refused = Some(model);
        self
    }

    /// Appends one token and returns whatever became complete text.
    ///
    /// An empty string means the token's bytes are still waiting on the rest of a character, not
    /// that the token spelled nothing.
    pub fn push(&mut self, token: u32) -> Result<String, TokenizerError> {
        if let Some(model) = self.refused {
            return Err(TokenizerError::UnsupportedDecode { model });
        }
        let (mut piece, role) = token_piece(
            self.vocabulary,
            self.kind,
            token,
            self.options.special_tokens,
        )?;
        if self.per_piece && role == PieceRole::Text {
            piece = piece_text(self.vocabulary, self.kind, token, piece)?;
        }
        match role {
            // A marker was never escaped on the way in. Everything from here on in the buffer is
            // copied out as the vocabulary spells it. The buffer is empty at this point unless the
            // token before it ended in the middle of a character, in which case the barrier that is
            // already recorded is the earlier one and stays.
            PieceRole::Marker if !piece.is_empty() => {
                self.verbatim_from = Some(self.verbatim_from.unwrap_or(self.pending.len()));
            }
            PieceRole::Text if self.pending.is_empty() => self.verbatim_from = None,
            _ => {}
        }
        self.pending.extend_from_slice(&piece);
        let mut text = self.take_complete(token)?;
        // The model's own leading space is the first byte of the decoded run, and it is a space
        // only after the escape has been undone: a prefix spelled by byte-fallback tokens arrives
        // as three bytes and becomes one space here, not in the piece.
        if self.at_start && !text.is_empty() {
            if self.options.leading_space == LeadingSpace::Stripped && text.starts_with(' ') {
                text.remove(0);
            }
            self.at_start = false;
        }
        Ok(text)
    }

    /// Moves whole characters out of the buffer and holds back an unfinished one.
    ///
    /// The three-way answer comes from [`utf8_boundary`]; what this method decides is only what
    /// this crate does with each case. Bytes that can never become a character are refused — the
    /// only answer that neither loses them nor invents one in their place — and the refusal carries
    /// **every byte the buffer held**, including the whole characters in front of the failure that
    /// had been decoded and not yet released. It used to carry only the bytes from the failure
    /// point onwards, which dropped that text; see [`TokenizerError::UndecodableStream`].
    fn take_complete(&mut self, token: u32) -> Result<String, TokenizerError> {
        // Exhaustive over the closed answer, with no `_` arm: a fourth case would have to be
        // written here rather than falling into whichever of the three was written last.
        let complete = match utf8_boundary(&self.pending) {
            Utf8Boundary::Complete => self.pending.len(),
            // The tail begins a character a later token can still finish. Hold it.
            Utf8Boundary::Partial { complete } => complete,
            Utf8Boundary::Impossible { .. } => {
                self.verbatim_from = None;
                return Err(TokenizerError::UndecodableStream {
                    token,
                    pending: std::mem::take(&mut self.pending),
                });
            }
        };
        // The escape is undone over the released run, never over one piece; anything past the
        // marker barrier is copied out as the vocabulary spells it.
        let barrier = self.verbatim_from.unwrap_or(complete).min(complete);
        let mut released = if self.per_piece {
            self.pending[..barrier].to_vec()
        } else {
            unescape_run(self.kind, &self.pending[..barrier])
        };
        released.extend_from_slice(&self.pending[barrier..complete]);
        let text = String::from_utf8(released).map_err(|error| TokenizerError::InvalidUtf8 {
            offset: error.utf8_error().valid_up_to(),
        })?;
        self.pending.drain(..complete);
        self.verbatim_from = match self.verbatim_from {
            Some(_) if self.pending.is_empty() => None,
            Some(from) => Some(from.saturating_sub(complete)),
            None => None,
        };
        Ok(text)
    }

    /// The bytes still waiting on the rest of a character, as the tokens spelled them.
    ///
    /// For SentencePiece these are the model's own bytes and therefore the *escaped* ones: the
    /// space escape is undone over a released run, so a buffer holding the first two bytes of
    /// U+2581 answers with those two bytes and not with half a space.
    #[must_use]
    pub fn pending(&self) -> &[u8] {
        &self.pending
    }

    /// Ends the stream and hands back the bytes it is still holding.
    ///
    /// Empty is the ordinary answer and means the stream stopped on a character boundary. A
    /// non-empty answer is the beginning of a character whose remaining bytes never arrived; they
    /// are returned rather than dropped and rather than replaced, because a replacement character
    /// is a byte the model never produced.
    ///
    /// **This used to be a refusal, and it was changed on 2026-08-22 rather than left to
    /// disagree.** `tenta_request_runtime::StreamingDetokenizer::finish` releases what it holds and
    /// the served answer then handed the pending bytes to the client (the served road ends them as U+FFFD since the owner's decision of 2026-11-20; this stream is off that road),
    /// because a generation cut in the middle of an emoji by its token budget is an ordinary
    /// generation and not a failed one. Two decoders in one workspace answering the end of a stream
    /// two different ways is the shape this tree has paid for repeatedly, so the mechanism now
    /// answers the same thing on both sides: **the bytes come back**. Whether holding bytes at the
    /// end is an error belongs to the layer that knows what the run was — a whole-sequence decode
    /// of a known token list, or a generation stopped by a budget — and it is stated there.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        self.pending
    }
}
