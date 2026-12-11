// =============================================================================
// File: seat.rs
// Description: The header of a seat image (ABI 49 group 43, moved by group 44 too; TFSIAM01): 192 bytes naming the range's end and every card's key/value and state bytes (ADR-0069 step 3, slice 3a-1, moved from AMD's plugin/seat_images.rs byte for byte).
// Example: let header = seat_image_header(end, &[(kv_bytes, state_bytes)]); assert_eq!(seat_image_end(&header), Some(end));
// =============================================================================

//! **Layout** (little-endian, 192 bytes): `TFSIAM01`, eight zero bytes, the range's end `u64`, the
//! cards `u64`, then per card its key/value bytes `u64` and its state bytes `u64`, the rest zero.
//! At most [`SEAT_IMAGE_MOST_CARDS`] cards fit; then each card's part in rank order.

/// Bytes of the header a seat image starts with.
pub const SEAT_IMAGE_HEADER_BYTES: usize = 192;
/// The magic of a seat image.
pub const SEAT_IMAGE_MAGIC: [u8; 8] = *b"TFSIAM01";
/// The most cards a header names.
pub const SEAT_IMAGE_MOST_CARDS: usize = 10;
/// Positions a key/value block holds on every backend: the grid a ranged seat image starts on.
pub const SEAT_IMAGE_BLOCK_POSITIONS: u64 = 16;

/// **Why a seat does not take an image's range** (the miss named `seat-image-range`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeatImageRange {
    /// A seat that cannot rewind is imported only whole, from zero.
    NotWhole {
        /// The range's start.
        start: u64,
    },
    /// A seat that rewinds takes a range that starts on a block boundary.
    OffGrid {
        /// The range's start.
        start: u64,
    },
    /// The header's end is not the range's (`start + len`).
    End {
        /// The range's start.
        start: u64,
        /// The range's length.
        len: u64,
        /// The end the header states.
        end: u64,
    },
}

impl std::fmt::Display for SeatImageRange {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NotWhole { start } => write!(
                formatter,
                "seat-image-range: a seat that cannot rewind is imported only whole, not from {start}"
            ),
            Self::OffGrid { start } => write!(
                formatter,
                "seat-image-range: a range starts on a block boundary, not at {start}"
            ),
            Self::End { start, len, end } => write!(
                formatter,
                "seat-image-range: the image's header ends at {end}, not at the end of [{start}, {start} + {len})"
            ),
        }
    }
}

/// **Whether a seat takes the image whose header states `end` for the range `[start, start + len)`**
/// (the coordinator's ruling of 2026-11-22, every backend's import of groups 43 and 44): a seat that
/// cannot rewind only whole from zero, a seat that rewinds only from a block boundary, and on both
/// the header's end is the range's. Checked before any card takes anything, so a refusal has no
/// effect.
///
/// # Errors
/// The range's miss.
pub fn admit_seat_image_range(
    end: u64,
    (start, len): (u64, u64),
    rewinds: bool,
) -> Result<(), SeatImageRange> {
    if !rewinds && start != 0 {
        return Err(SeatImageRange::NotWhole { start });
    }
    if !start.is_multiple_of(SEAT_IMAGE_BLOCK_POSITIONS) {
        return Err(SeatImageRange::OffGrid { start });
    }
    if start.checked_add(len) != Some(end) {
        return Err(SeatImageRange::End { start, len, end });
    }
    Ok(())
}

/// **The header of an image of the cards' parts** `(key/value bytes, state bytes)` for `[0, end)`.
/// A caller refuses more parts than [`SEAT_IMAGE_MOST_CARDS`] (AMD's export and import both do); a card past it
/// is not written.
#[must_use]
pub fn seat_image_header(end: u64, parts: &[(u64, u64)]) -> [u8; SEAT_IMAGE_HEADER_BYTES] {
    let mut header = [0_u8; SEAT_IMAGE_HEADER_BYTES];
    let mut put = |at: usize, bytes: &[u8]| {
        if let Some(to) = header.get_mut(at..at + bytes.len()) {
            to.copy_from_slice(bytes);
        }
    };
    put(0, &SEAT_IMAGE_MAGIC);
    put(16, &end.to_le_bytes());
    put(24, &(parts.len() as u64).to_le_bytes());
    for (card, (kv_bytes, state_bytes)) in parts.iter().take(SEAT_IMAGE_MOST_CARDS).enumerate() {
        let at = 32 + 16 * card;
        put(at, &kv_bytes.to_le_bytes());
        put(at + 8, &state_bytes.to_le_bytes());
    }
    header
}

/// **The image's length**: the header and every card's part.
#[must_use]
pub fn seat_image_bytes(parts: &[(u64, u64)]) -> u64 {
    SEAT_IMAGE_HEADER_BYTES as u64
        + parts
            .iter()
            .map(|(kv_bytes, state_bytes)| kv_bytes + state_bytes)
            .sum::<u64>()
}

/// **Every card's `(key/value bytes, state bytes)` the header at the start of `first` names**, in rank order, or `None` for
/// bytes shorter than a header, without the magic, or naming no card or more than [`SEAT_IMAGE_MOST_CARDS`]: what an
/// import reads before any card takes, a card's state part longer than its own page carrying a drafter's part.
#[must_use]
pub fn seat_image_parts(first: &[u8]) -> Option<Vec<(u64, u64)>> {
    seat_image_end(first)?;
    let long = |at: usize| Some(u64::from_le_bytes(first.get(at..at + 8)?.try_into().ok()?));
    let cards = usize::try_from(long(24)?).ok()?;
    if cards == 0 || cards > SEAT_IMAGE_MOST_CARDS {
        return None;
    }
    (0..cards)
        .map(|card| Some((long(32 + 16 * card)?, long(40 + 16 * card)?)))
        .collect()
}

/// **The range's end the header at the start of `first` states**, or `None` for bytes shorter than
/// a header or without the magic.
#[must_use]
pub fn seat_image_end(first: &[u8]) -> Option<u64> {
    let header = first.get(..SEAT_IMAGE_HEADER_BYTES)?;
    if header.get(..8)? != SEAT_IMAGE_MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(header.get(16..24)?.try_into().ok()?))
}
