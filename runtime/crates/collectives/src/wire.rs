// =============================================================================
// File: wire.rs
// Description: One rank's contribution as bytes somebody else chose. Every field is checked
//              against the operation before a single element is reserved.
// Example: let buffer = decode_contribution(&bytes, ElementKind::F32, 128)?;
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::ops::{CollectiveBuffer, ElementKind};
use crate::rank::RankId;

/// The envelope version this build writes and the only one it reads.
///
/// A different version is a refusal, not a best-effort read. `TF-P02-025` made the same choice for
/// the frame protocol, and for the same reason: a later version's meaning must not pass silently
/// through an earlier reader.
///
/// It holds the value `1`, as do `tenta_transport`'s `LOCAL_PROTOCOL_VERSION`,
/// `MIN_ACCEPTED_PROTOCOL_VERSION` and `LOCAL_STATE_SCHEMA_VERSION`. That is four genuinely
/// different version numbers agreeing on their first release, not one number written four times:
/// this one versions the *operand* of a collective, and it will move when a contribution's layout
/// changes without the frame's doing so.
pub const CONTRIBUTION_VERSION: u16 = 1;

/// Generates the field enum, the wire-order table and each field's width from **one** list.
///
/// There is nowhere in this file to keep a second list, which is the whole point. The critic panel
/// of 2026-08-22 found the old hand-written pair: a variant added to the enum and left out of
/// `CONTRIBUTION_FIELDS` reached `ContributionField::offset`'s refusal at run time while the test
/// that claimed to forbid it stayed green. That edit is no longer expressible — the enum's variants
/// and the table's entries are the same tokens, expanded twice — and the per-variant `const` items
/// this macro emits make the compiler evaluate `offset()` for every variant the list names, so a
/// table that fell behind would stop the build instead of waiting for a caller.
macro_rules! contribution_fields {
    ($($variant:ident => $width:literal),+ $(,)?) => {
        /// One field of the contribution envelope.
        ///
        /// The widths live in the `contribution_fields!` list and nowhere else, and
        /// [`ContributionField::offset`] is the only place an offset comes from. The encoder and
        /// the decoder both go through it, so the pair this tree has been punished for cannot
        /// drift.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ContributionField {
            $($variant,)+
        }

        /// The envelope's fields, in wire order.
        ///
        /// Expanded from the same list as the enum, so it can neither omit a variant nor keep a
        /// length that fell behind one.
        pub const CONTRIBUTION_FIELDS: [ContributionField; { [$(stringify!($variant)),+].len() }] =
            [$(ContributionField::$variant),+];

        impl ContributionField {
            /// How many bytes the field occupies.
            #[must_use]
            pub const fn width(self) -> usize {
                match self {
                    $(Self::$variant => $width,)+
                }
            }
        }

        // One item per variant, and the reason they exist is the compiler, not the reader:
        // `offset()` is a `const fn`, so each of these forces it to be evaluated at compile time
        // for that variant. A variant the table did not receive would walk the table, find
        // nothing, and hit the `panic!` **during compilation** — `error[E0080]`, not a run-time
        // surprise. This is the check the old test's comment claimed and did not make.
        $(
            const _: usize = ContributionField::$variant.offset();
        )+
    };
}

contribution_fields! {
    Version => 2,
    ElementKind => 2,
    Rank => 4,
    ElementCount => 8,
}

impl ContributionField {
    /// Where the field starts, summed from the table. No offset literal exists in this file.
    #[must_use]
    #[allow(
        clippy::indexing_slicing,
        reason = "the index is bounded by the loop condition and there is no `get` in const context"
    )]
    #[allow(
        clippy::panic,
        reason = "the state is unreachable by construction and the alternative is worse: the enum \
                  and CONTRIBUTION_FIELDS are expanded from one `contribution_fields!` list, so a \
                  variant outside the table cannot be written, and the macro's per-variant `const` \
                  items make the compiler evaluate this function for every variant the list names; \
                  returning some offset instead would silently overlay one field on another"
    )]
    pub const fn offset(self) -> usize {
        let mut index = 0;
        let mut total = 0;
        while index < CONTRIBUTION_FIELDS.len() {
            let field = CONTRIBUTION_FIELDS[index];
            if field as usize == self as usize {
                return total;
            }
            total += field.width();
            index += 1;
        }
        // Unreachable by construction, and checked by the compiler rather than by a test: the
        // enum and `CONTRIBUTION_FIELDS` come out of one `contribution_fields!` list, and that
        // macro emits `const _: usize = ContributionField::<variant>.offset()` for every variant
        // it names — so reaching this line is a const-evaluation failure at build time. A wrong
        // offset would be worse than a stop.
        panic!("CONTRIBUTION_FIELDS does not list every ContributionField variant")
    }
}

/// The envelope header's width, summed from the same table. Not a literal.
#[allow(
    clippy::indexing_slicing,
    reason = "same const-context bound as `ContributionField::offset`"
)]
pub const CONTRIBUTION_HEADER_BYTES: usize = {
    let mut index = 0;
    let mut total = 0;
    while index < CONTRIBUTION_FIELDS.len() {
        total += CONTRIBUTION_FIELDS[index].width();
        index += 1;
    }
    total
};

/// Compile-time proof that the table tiles the header exactly: every field starts where the sum of
/// the widths before it says it does, with no gap and no overlap, and the last one ends at
/// [`CONTRIBUTION_HEADER_BYTES`].
///
/// This used to be a run-time test and still is one, because a reader looking for it expects a
/// test. It is here as well because a `const` block is the only form of it a build cannot skip.
#[allow(
    clippy::indexing_slicing,
    reason = "same const-context bound as `ContributionField::offset`"
)]
const _: () = {
    let mut index = 0;
    let mut cursor = 0;
    while index < CONTRIBUTION_FIELDS.len() {
        let field = CONTRIBUTION_FIELDS[index];
        assert!(
            field.offset() == cursor,
            "a contribution field does not start where the widths before it put it"
        );
        cursor += field.width();
        index += 1;
    }
    assert!(
        cursor == CONTRIBUTION_HEADER_BYTES,
        "the contribution table does not tile CONTRIBUTION_HEADER_BYTES"
    );
};

/// Compile-time binding between the width the table declares for a field and the width of the
/// value [`encode_contribution`] writes into it.
///
/// Added 2026-08-24. The encoder used to write four positional literals with no reference to the
/// table at all, so the doc on `contribution_fields!` — *"the encoder and the decoder both go
/// through it, so the pair this tree has been punished for cannot drift"* — was false about the
/// code: the write order was this file's line order and the read order was the table. Now the
/// encoder walks `CONTRIBUTION_FIELDS`, and this block stops the build if a declared width and the
/// value written under it ever disagree.
const _: () = {
    assert!(ContributionField::Version.width() == size_of::<u16>());
    assert!(ContributionField::ElementKind.width() == size_of::<u16>());
    assert!(ContributionField::Rank.width() == size_of::<u32>());
    assert!(ContributionField::ElementCount.width() == size_of::<u64>());
};

/// Encodes one rank's contribution.
///
/// The header is emitted by **walking [`CONTRIBUTION_FIELDS`]**, so the wire order is the table's
/// order in the encoder exactly as it already was in the decoder. Reordering the
/// `contribution_fields!` list therefore reorders the bytes this function produces, which is what
/// `a_contribution_envelope_is_laid_out_by_the_field_table` pins to a literal.
///
/// There is no checksum here on purpose: this envelope travels as the payload of a
/// `tenta_transport` data frame, which already seals its header and checksums every block. A second
/// checksum would be a second thing to keep in step with the first.
pub fn encode_contribution(rank: RankId, buffer: &CollectiveBuffer) -> CollectiveResult<Vec<u8>> {
    let kind = buffer.kind();
    let count = buffer.len() as u64;
    let body_bytes = (buffer.len())
        .checked_mul(kind.element_bytes())
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    let total = CONTRIBUTION_HEADER_BYTES
        .checked_add(body_bytes)
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    let mut bytes = Vec::with_capacity(total);
    for field in CONTRIBUTION_FIELDS {
        // The cursor after each iteration is the sum of the widths before the next field, which
        // the `const _: () = { .. }` tiling block above proves equals that field's `offset()`.
        // That is why this loop needs no run-time offset check: encoder and decoder are bound
        // through the compiler rather than through a comment.
        match field {
            ContributionField::Version => {
                bytes.extend_from_slice(&CONTRIBUTION_VERSION.to_be_bytes());
            }
            ContributionField::ElementKind => bytes.extend_from_slice(&kind.code().to_be_bytes()),
            ContributionField::Rank => bytes.extend_from_slice(&rank.get().to_be_bytes()),
            ContributionField::ElementCount => bytes.extend_from_slice(&count.to_be_bytes()),
        }
    }
    match buffer {
        CollectiveBuffer::F32(values) => {
            for value in values {
                bytes.extend_from_slice(&value.to_be_bytes());
            }
        }
        CollectiveBuffer::F64(values) => {
            for value in values {
                bytes.extend_from_slice(&value.to_be_bytes());
            }
        }
    }
    Ok(bytes)
}

/// What a decoded envelope says about itself, before its body is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContributionHeader {
    pub rank: RankId,
    pub element_kind: ElementKind,
    pub element_count: u64,
}

/// Reads the header and refuses everything that can be refused without touching the body.
///
/// **The order is the security property.** The buffer's own length, then the version, then the
/// element kind, then the declared element count against the operation's — and only a caller that
/// got past all four ever reaches [`decode_contribution`]'s allocation. A hostile
/// `element_count = u64::MAX` costs a comparison, not sixteen exabytes.
pub fn decode_contribution_header(
    bytes: &[u8],
    expected_kind: ElementKind,
    expected_elements: u64,
) -> CollectiveResult<ContributionHeader> {
    if bytes.len() < CONTRIBUTION_HEADER_BYTES {
        return Err(CollectiveError::new(
            CollectiveErrorKind::TruncatedContribution {
                expected: CONTRIBUTION_HEADER_BYTES,
                available: bytes.len(),
            },
        ));
    }
    let version = u16::from_be_bytes(read_2(bytes, ContributionField::Version)?);
    if version != CONTRIBUTION_VERSION {
        return Err(CollectiveError::new(
            CollectiveErrorKind::UnknownContributionVersion { version },
        ));
    }
    let element_kind = ElementKind::from_code(u16::from_be_bytes(read_2(
        bytes,
        ContributionField::ElementKind,
    )?))?;
    if element_kind != expected_kind {
        return Err(CollectiveError::new(
            CollectiveErrorKind::BufferKindMismatch {
                expected: expected_kind.as_str(),
                found: element_kind.as_str(),
            },
        ));
    }
    let rank = RankId::new(u32::from_be_bytes(read_4(bytes, ContributionField::Rank)?));
    let element_count = u64::from_be_bytes(read_8(bytes, ContributionField::ElementCount)?);
    // The comparison that makes a hostile length cheap. It happens here, before any caller has a
    // reason to reserve anything, and it compares against what the operation declared rather than
    // against a limit of this file's own — the operation is the only thing that knows how many
    // elements this collective has.
    if element_count != expected_elements {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ContributionCountMismatch {
                declared: element_count,
                expected: expected_elements,
            },
        ));
    }
    Ok(ContributionHeader {
        rank,
        element_kind,
        element_count,
    })
}

/// Reads a whole contribution, header first.
///
/// The body length is checked exactly — not "at least" — so trailing bytes are a refusal rather
/// than something a later version might mean.
pub fn decode_contribution(
    bytes: &[u8],
    expected_kind: ElementKind,
    expected_elements: u64,
) -> CollectiveResult<(RankId, CollectiveBuffer)> {
    let header = decode_contribution_header(bytes, expected_kind, expected_elements)?;
    let count = usize::try_from(header.element_count)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    let body_bytes = count
        .checked_mul(header.element_kind.element_bytes())
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    let expected_total = CONTRIBUTION_HEADER_BYTES
        .checked_add(body_bytes)
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    if bytes.len() != expected_total {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ContributionBodyLengthMismatch {
                expected: expected_total,
                available: bytes.len(),
            },
        ));
    }
    let body = bytes.get(CONTRIBUTION_HEADER_BYTES..).ok_or_else(|| {
        CollectiveError::new(CollectiveErrorKind::TruncatedContribution {
            expected: CONTRIBUTION_HEADER_BYTES,
            available: bytes.len(),
        })
    })?;
    let buffer = match header.element_kind {
        ElementKind::F32 => {
            let mut values = Vec::with_capacity(count);
            for chunk in body.as_chunks::<4>().0 {
                let mut word = [0_u8; 4];
                word.copy_from_slice(chunk);
                values.push(f32::from_be_bytes(word));
            }
            CollectiveBuffer::F32(values)
        }
        ElementKind::F64 => {
            let mut values = Vec::with_capacity(count);
            for chunk in body.as_chunks::<8>().0 {
                let mut word = [0_u8; 8];
                word.copy_from_slice(chunk);
                values.push(f64::from_be_bytes(word));
            }
            CollectiveBuffer::F64(values)
        }
    };
    if buffer.len() != count {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ContributionBodyLengthMismatch {
                expected: expected_total,
                available: bytes.len(),
            },
        ));
    }
    Ok((header.rank, buffer))
}

fn field_slice(bytes: &[u8], field: ContributionField) -> CollectiveResult<&[u8]> {
    let start = field.offset();
    let stop = start
        .checked_add(field.width())
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    bytes.get(start..stop).ok_or_else(|| {
        CollectiveError::new(CollectiveErrorKind::TruncatedContribution {
            expected: stop,
            available: bytes.len(),
        })
    })
}

macro_rules! field_reader {
    ($name:ident, $width:literal) => {
        fn $name(bytes: &[u8], field: ContributionField) -> CollectiveResult<[u8; $width]> {
            let slice = field_slice(bytes, field)?;
            let mut word = [0_u8; $width];
            if slice.len() != $width {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::TruncatedContribution {
                        expected: $width,
                        available: slice.len(),
                    },
                ));
            }
            word.copy_from_slice(slice);
            Ok(word)
        }
    };
}

field_reader!(read_2, 2);
field_reader!(read_4, 4);
field_reader!(read_8, 8);
