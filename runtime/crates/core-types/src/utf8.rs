// =============================================================================
// File: utf8.rs
// Description: One answer to "how many of these bytes are whole text, and what is the rest".
// Example: match utf8_boundary(held) { Utf8Boundary::Partial { complete } => …, … }
// =============================================================================

//! A decoder that emits text as tokens arrive has to answer one question on every token: *how many
//! of the bytes I am holding are a whole character, and is what remains still arriving or already
//! impossible?* Two decoders in this workspace ask it — `tenta_tokenizer::DecodeStream`, which
//! decodes a known token sequence, and `tenta_request_runtime::StreamingDetokenizer`, which decodes
//! a generation as it is produced — and until 2026-08-22 each of them wrote the answer out for
//! itself.
//!
//! The two copies **disagreed**, which is worse than two copies that agree: the tokenizer's refusal
//! carried only the bytes from the failure point onwards, so a valid prefix that had not yet been
//! released was dropped from it, while the flow's refusal carried every byte it held. The rule is
//! written once here so that the two callers can differ only where they legitimately differ — in
//! the refusal type each of them speaks, and in what their layer does at the end of a stream.
//!
//! This is the predicate alone. It reads bytes and returns offsets; it holds no buffer, allocates
//! nothing, and decides nothing about what a caller should do with the answer.

/// How much of a byte buffer is whole text, and what the bytes after it are.
///
/// There is no "unknown" and no default. Every byte string is exactly one of these three, and the
/// distinction between the last two is the whole point: bytes that are still arriving must be held,
/// and bytes that can never become a character must be refused — never replaced with U+FFFD, which
/// is a character the producer did not emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Utf8Boundary {
    /// Every byte in the buffer is whole text.
    Complete,
    /// The first `complete` bytes are whole text; the rest begin a character whose remaining bytes
    /// have not arrived. A later byte can still finish it, so they are held rather than refused.
    Partial {
        /// How many leading bytes are whole text. May be zero.
        complete: usize,
    },
    /// The first `complete` bytes are whole text; the byte at that offset can neither begin nor
    /// continue a character, however many bytes follow it.
    Impossible {
        /// How many leading bytes are whole text. May be zero.
        complete: usize,
    },
}

impl Utf8Boundary {
    /// The number of leading bytes that are whole text, given the length of the buffer that was
    /// examined.
    ///
    /// [`Self::Complete`] carries no offset because the answer is the whole buffer, and storing the
    /// length in the variant would be a second place holding the same number.
    #[must_use]
    pub const fn complete_len(self, examined: usize) -> usize {
        match self {
            Self::Complete => examined,
            Self::Partial { complete } | Self::Impossible { complete } => complete,
        }
    }

    /// Whether the bytes after the whole text can never become a character.
    #[must_use]
    pub const fn is_impossible(self) -> bool {
        matches!(self, Self::Impossible { .. })
    }
}

/// Reads a byte buffer and says how much of it is whole text.
///
/// `complete` is `error.valid_up_to()` from the standard library's own UTF-8 validation, so this
/// function adds no second definition of what UTF-8 is — it names the three cases that the standard
/// library reports as one error type plus a success, and gives each of them a name a caller can
/// match on without reading `error_len()` correctly for itself. Reading `error_len()` incorrectly is
/// the specific mistake that turns "these bytes are still arriving" into "these bytes are broken".
#[must_use]
pub fn utf8_boundary(bytes: &[u8]) -> Utf8Boundary {
    match std::str::from_utf8(bytes) {
        Ok(_) => Utf8Boundary::Complete,
        Err(error) => {
            let complete = error.valid_up_to();
            match error.error_len() {
                // `None` means the buffer ends in a valid prefix of a character. Nothing is wrong
                // yet; the rest has not arrived.
                None => Utf8Boundary::Partial { complete },
                // `Some(_)` names how many bytes are invalid, which is a count this predicate does
                // not pass on: a caller that refuses hands back every byte it held, so the length
                // of the offending run is not a number it has to act on.
                Some(_) => Utf8Boundary::Impossible { complete },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_text_is_complete_and_an_empty_buffer_is_too() {
        assert_eq!(utf8_boundary(b""), Utf8Boundary::Complete);
        assert_eq!(utf8_boundary(b"Ala"), Utf8Boundary::Complete);
        assert_eq!(
            utf8_boundary("Zażółć \u{1F642}".as_bytes()),
            Utf8Boundary::Complete
        );
        assert_eq!(utf8_boundary(b"Ala").complete_len(3), 3);
    }

    #[test]
    fn a_character_that_is_still_arriving_is_partial_at_every_length() {
        // U+1F642 is four bytes. Each proper prefix of it is a sequence that a later byte can still
        // finish, and none of them may be refused or replaced.
        let whole = "\u{1F642}".as_bytes();
        for cut in 1..whole.len() {
            let held = &whole[..cut];
            assert_eq!(
                utf8_boundary(held),
                Utf8Boundary::Partial { complete: 0 },
                "{cut} bytes of an emoji are still arriving"
            );
            assert_eq!(utf8_boundary(held).complete_len(cut), 0);
        }
        assert_eq!(utf8_boundary(whole), Utf8Boundary::Complete);
    }

    #[test]
    fn text_in_front_of_an_unfinished_character_is_counted_and_not_lost() {
        // The case both callers get wrong if they read `error_len()` themselves: whole text, then
        // the beginning of a character. The whole text is releasable; the rest waits.
        let mut bytes = b"Ala ".to_vec();
        bytes.extend_from_slice(&"\u{1F642}".as_bytes()[..2]);
        assert_eq!(utf8_boundary(&bytes), Utf8Boundary::Partial { complete: 4 });
        assert_eq!(utf8_boundary(&bytes).complete_len(bytes.len()), 4);
        assert!(!utf8_boundary(&bytes).is_impossible());
    }

    #[test]
    fn bytes_that_can_never_be_text_are_impossible_and_carry_the_text_in_front_of_them() {
        // `ff` appears in no UTF-8 sequence, and `c3 28` is a lead byte followed by a byte that
        // cannot continue one. Both are impossible however many bytes follow, and in both cases the
        // whole text in front is reported so that a refusing caller can hand back all of it.
        assert_eq!(
            utf8_boundary(b"\xff"),
            Utf8Boundary::Impossible { complete: 0 }
        );
        assert_eq!(
            utf8_boundary(b"\xc3\x28"),
            Utf8Boundary::Impossible { complete: 0 }
        );
        let with_prefix = b"Ala \xe2\x80\x94\xff";
        assert_eq!(
            utf8_boundary(with_prefix),
            Utf8Boundary::Impossible { complete: 7 }
        );
        assert!(utf8_boundary(with_prefix).is_impossible());
        assert_eq!(
            utf8_boundary(with_prefix).complete_len(with_prefix.len()),
            7
        );
    }

    #[test]
    fn the_three_answers_are_exhaustive_over_every_two_byte_string() {
        // Not a sample: all 65 536 two-byte strings. Each is exactly one of the three answers, and
        // the offset a `Partial` or an `Impossible` reports is never past the buffer.
        let mut complete = 0_u32;
        let mut partial = 0_u32;
        let mut impossible = 0_u32;
        for first in 0..=u8::MAX {
            for second in 0..=u8::MAX {
                let bytes = [first, second];
                let boundary = utf8_boundary(&bytes);
                assert!(boundary.complete_len(2) <= 2);
                match boundary {
                    Utf8Boundary::Complete => complete += 1,
                    Utf8Boundary::Partial { .. } => partial += 1,
                    Utf8Boundary::Impossible { .. } => impossible += 1,
                }
                // The answer is exactly what the standard library says, read the other way round.
                assert_eq!(
                    std::str::from_utf8(&bytes).is_ok(),
                    boundary == Utf8Boundary::Complete
                );
            }
        }
        assert_eq!(complete + partial + impossible, 65_536);
        assert!(complete > 0 && partial > 0 && impossible > 0);
    }
}
