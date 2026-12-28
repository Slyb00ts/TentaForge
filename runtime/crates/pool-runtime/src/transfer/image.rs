// =============================================================================
// File: image.rs
// Description: The header of a prefix handle's transfer image (ABI 28 group 30, ADR-0054; TFPXFER1 version 2): the engine, the positions and every card's layout, written and parsed (ADR-0069 step 3, slice 3a-1, moved from AMD's plugin/transfer_image.rs byte for byte).
// Example: let layout = ImageLayout::parse_header(&first).filter(|parsed| parsed.same_shape(&expected));
// =============================================================================

//! **What the header is for.** The host keeps images it cannot interpret, and an image of another
//! model, another cache encoding or another card count must never be written into a seat: the
//! import compares the whole header with the one this model would write for the same positions,
//! and anything else is a miss with nothing moved. The bytes after it are the backend's.
//!
//! **Layout** (little-endian): `TFPXFER1`, version `u32`, engine `u32` (1 dense, 2 mixed, 3 one
//! engine over N cards), positions `u64`, cards `u32`, zero `u32`; then per card its key/value bytes `u64`, its state bytes `u64`,
//! one block's key bytes `u32`, one block's value bytes `u32`, its attention layers `u32` and the
//! drafter positions its state part carries `u32`; then per card, in rank order, its key/value
//! bytes and its state bytes. For one card the header is 64 bytes.
//!
//! **A pool of ring lanes** (ADR-0013 amendment of 2026-12-05, ring images; ADR-0069 amendment of 2026-12-05): the
//! word after the card count, zero for a pool of one lane, is the count of the pool's lanes, and after the cards come
//! that many lane records of 16 bytes: the lane's window (zero for full attention), its first layer row, its rows, and
//! the block its part of the image begins at (zero for a full lane, the tile of the end less the window for a ring).
//! A card's key/value bytes hold every lane's blocks from its head, lane by lane. An image of one lane is byte for byte
//! what it was, and a reader of one lane refuses a header that names lanes (and the reverse), so images of the two
//! layouts refuse each other.
//!
//! **Version 2** (ADR-0053 amendment of 2026-10-25): a mixed engine's state part ends with the
//! card's DFlash drafter section, when the card holds a drafter, and the card's last word names
//! how many of its positions are carried (version 1 wrote zero there, and no drafter section).
//! Every word but that one is the model's own for the positions; that one is the image's, and a
//! card bounds it by its section at admission. No version-1 image is read.
//!
//! **A dense card's state part is its drafter's context** (ADR-0054 amendment of 2026-12-11): where a handle holds its
//! drafter's context from zero, the card's state bytes are that context's image and its drafter-positions word the
//! handle's positions; a card that holds none writes zero in both. A reader admits either
//! ([`ImageLayout::admits`]), adopting the part where it is its own drafter's and passing over it otherwise.

/// The first bytes of every transfer image.
pub const MAGIC: &[u8; 8] = b"TFPXFER1";
/// This layout's version.
pub const IMAGE_VERSION: u32 = 2;
/// The dense engine's image: key/value bytes alone.
pub const ENGINE_DENSE: u32 = 1;
/// The hybrid engine's image: key/value bytes and the recurrent state and window.
pub const ENGINE_MIXED: u32 = 2;
/// The image of an engine over N cards whose parts [`crate::transfer::ranks`] lays out: a rank's blocks and its state page.
pub const ENGINE_GDP: u32 = 3;

/// **The image formats the one form replaced**, each by the name a restore or an import that drops
/// one says: NVIDIA's prefix image (`TFPXNV01`) and seat image (`TFSINV01`), which take this crate's
/// `TFPXFER1` and `TFSIAM01` when NVIDIA adopts the codec (ADR-0069 step 3; the coordinator's rule of
/// 2026-11-22: a stored image under an old header is a clean miss, dropped by name and counted, never
/// misread), and `TFPXFER1` version 1, which no build reads since version 2.
const SUPERSEDED: [(&[u8; 8], Option<u32>, &str); 3] = [
    (b"TFPXNV01", None, "TFPXNV01"),
    (b"TFSINV01", None, "TFSINV01"),
    (MAGIC, Some(1), "TFPXFER1-v1"),
];

/// **The name of the superseded image format `first` begins with** (see `SUPERSEDED`), or `None`
/// for anything else (this form, or bytes of no known format). A reader that finds one drops the
/// image as a miss and names it; [`ImageLayout::parse_header`] and
/// [`crate::transfer::seat_image_end`] already answer `None` for every one of them, so nothing reads
/// one as an image of this form.
#[must_use]
pub fn superseded_header(first: &[u8]) -> Option<&'static str> {
    SUPERSEDED.iter().find_map(|(magic, version, name)| {
        let magic_matches = first.get(..magic.len())? == magic.as_slice();
        let version_matches = version.is_none_or(|version| word(first, 8) == Some(version));
        (magic_matches && version_matches).then_some(*name)
    })
}

const HEADER_BYTES: usize = 32;
const CARD_BYTES: usize = 32;
const LANE_BYTES: usize = 16;
/// The most cards a header names (a span's most).
const MOST_CARDS: usize = 32;
/// The most lanes a header names (a lane a layer row at most).
const MOST_LANES: usize = 256;

/// **One lane of a pool of ring lanes, as an image names it** (ADR-0013 amendment of 2026-12-05).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneLayout {
    /// The lane's window; zero for full attention.
    pub window: u32,
    /// The lane's first layer row.
    pub first_row: u32,
    /// The layer rows the lane holds.
    pub rows: u32,
    /// The block the lane's part of the image begins at.
    pub head: u32,
}

/// **One card's part of an image.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardLayout {
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub key_block: u32,
    pub value_block: u32,
    pub layers: u32,
    /// The drafter positions the card's state part carries: the image's own, not the model's.
    pub ring: u32,
}

impl CardLayout {
    /// The card's bytes in the image. The sum holds for every layout [`ImageLayout::image_bytes`] answers, as each one a header
    /// was read into does.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.kv_bytes + self.state_bytes
    }
}

/// **What an image of one model's prefix of `positions` positions is.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    pub engine: u32,
    pub positions: u64,
    pub cards: Vec<CardLayout>,
    /// **The pool's lanes, where it has several** (ADR-0013 amendment of 2026-12-05); empty for a pool of one lane,
    /// whose header is what it was.
    pub lanes: Vec<LaneLayout>,
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn long(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

impl ImageLayout {
    /// **Whether `self` is `expected`'s layout in every word but the drafter positions** each card
    /// carries, which the image states and not the model.
    #[must_use]
    pub fn same_shape(&self, expected: &Self) -> bool {
        self.engine == expected.engine
            && self.positions == expected.positions
            && self.cards.len() == expected.cards.len()
            && self.lanes == expected.lanes
            && self.cards.iter().zip(&expected.cards).all(|(card, model)| {
                CardLayout {
                    ring: model.ring,
                    ..*card
                } == *model
            })
    }

    /// **Whether an image of `self`'s layout is admitted where the model writes `expected`**: [`Self::same_shape`], or the
    /// same in every word but a card's state part and drafter positions, where the image carries a drafter's part past the
    /// state the model writes (ADR-0054 amendment of 2026-12-11):
    /// - a dense card's state part is the drafter's context of its `ring` positions, beside a model that writes none;
    /// - a mixed card's state part is the model's own page, then a shared drafter's context of the image's positions (its
    ///   `ring` the image's positions), beside a model whose page carries no drafter section.
    ///
    /// The card adopts the part where it is its own drafter's and passes over it otherwise, so the target's part is
    /// imported alone. A mixed card's page itself stays exact.
    #[must_use]
    pub fn admits(&self, expected: &Self) -> bool {
        if self.same_shape(expected) {
            return true;
        }
        let dense = self.engine == ENGINE_DENSE;
        self.engine == expected.engine
            && (dense || self.engine == ENGINE_MIXED)
            && self.positions == expected.positions
            && self.cards.len() == expected.cards.len()
            && self.lanes == expected.lanes
            && self.cards.iter().zip(&expected.cards).all(|(card, model)| {
                let part = card.state_bytes.checked_sub(model.state_bytes);
                (!dense || model.state_bytes == 0)
                    && model.ring == 0
                    && part.is_some()
                    && (card.ring == 0 || u64::from(card.ring) == self.positions)
                    && (dense || (card.ring == 0) == (part == Some(0)))
                    && CardLayout {
                        state_bytes: model.state_bytes,
                        ring: 0,
                        ..*card
                    } == *model
            })
    }

    /// The header's bytes.
    #[must_use]
    pub fn header_bytes(&self) -> usize {
        HEADER_BYTES + CARD_BYTES * self.cards.len() + LANE_BYTES * self.lanes.len()
    }

    /// **The whole image's bytes**, or `None` past what a `u64` holds.
    #[must_use]
    pub fn image_bytes(&self) -> Option<u64> {
        self.cards
            .iter()
            .try_fold(self.header_bytes() as u64, |total, card| {
                total
                    .checked_add(card.kv_bytes)?
                    .checked_add(card.state_bytes)
            })
    }

    /// **The header**, as the image begins.
    #[must_use]
    pub fn header(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.header_bytes());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&IMAGE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.engine.to_le_bytes());
        out.extend_from_slice(&self.positions.to_le_bytes());
        out.extend_from_slice(&(self.cards.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.lanes.len() as u32).to_le_bytes());
        for card in &self.cards {
            out.extend_from_slice(&card.kv_bytes.to_le_bytes());
            out.extend_from_slice(&card.state_bytes.to_le_bytes());
            out.extend_from_slice(&card.key_block.to_le_bytes());
            out.extend_from_slice(&card.value_block.to_le_bytes());
            out.extend_from_slice(&card.layers.to_le_bytes());
            out.extend_from_slice(&card.ring.to_le_bytes());
        }
        for lane in &self.lanes {
            out.extend_from_slice(&lane.window.to_le_bytes());
            out.extend_from_slice(&lane.first_row.to_le_bytes());
            out.extend_from_slice(&lane.rows.to_le_bytes());
            out.extend_from_slice(&lane.head.to_le_bytes());
        }
        out
    }

    /// **The layout a whole image's header states**, or `None` for bytes that are not one: as
    /// [`Self::parse_header`], and a length that is not the one the header states.
    #[must_use]
    pub fn parse(image: &[u8]) -> Option<Self> {
        let layout = Self::parse_header(image)?;
        (layout.image_bytes()? == image.len() as u64).then_some(layout)
    }

    /// **The layout the header at the start of `prefix` states** (the first window of an image,
    /// read before the rest arrives), or `None` for bytes that do not begin with one: the wrong
    /// magic or version, no cards, more than a span holds, a lane count of one or past the most a
    /// header names, a drafter count on a card with no state part, or a length past a `u64`.
    #[must_use]
    pub fn parse_header(prefix: &[u8]) -> Option<Self> {
        if prefix.get(..MAGIC.len())? != MAGIC || word(prefix, 8)? != IMAGE_VERSION {
            return None;
        }
        let cards = usize::try_from(word(prefix, 24)?).ok()?;
        let lanes = usize::try_from(word(prefix, 28)?).ok()?;
        if cards == 0 || cards > MOST_CARDS || lanes == 1 || lanes > MOST_LANES {
            return None;
        }
        let mut layout = Self {
            engine: word(prefix, 12)?,
            positions: long(prefix, 16)?,
            cards: Vec::with_capacity(cards),
            lanes: Vec::with_capacity(lanes),
        };
        for card in 0..cards {
            let at = HEADER_BYTES + card * CARD_BYTES;
            let part = CardLayout {
                kv_bytes: long(prefix, at)?,
                state_bytes: long(prefix, at + 8)?,
                key_block: word(prefix, at + 16)?,
                value_block: word(prefix, at + 20)?,
                layers: word(prefix, at + 24)?,
                ring: word(prefix, at + 28)?,
            };
            if part.ring > 0 && part.state_bytes == 0 {
                return None;
            }
            layout.cards.push(part);
        }
        for lane in 0..lanes {
            let at = HEADER_BYTES + cards * CARD_BYTES + lane * LANE_BYTES;
            layout.lanes.push(LaneLayout {
                window: word(prefix, at)?,
                first_row: word(prefix, at + 4)?,
                rows: word(prefix, at + 8)?,
                head: word(prefix, at + 12)?,
            });
        }
        layout.image_bytes()?;
        Some(layout)
    }

    /// **Every card's key/value bytes and state bytes in `image`**, which must be this layout's.
    #[must_use]
    pub fn sections<'a>(&self, image: &'a [u8]) -> Option<Vec<(&'a [u8], &'a [u8])>> {
        if self.image_bytes()? != image.len() as u64 {
            return None;
        }
        let mut at = self.header_bytes();
        let mut out = Vec::with_capacity(self.cards.len());
        for card in &self.cards {
            let kv = usize::try_from(card.kv_bytes).ok()?;
            let state = usize::try_from(card.state_bytes).ok()?;
            let kv_part = image.get(at..at + kv)?;
            let state_part = image.get(at + kv..at + kv + state)?;
            out.push((kv_part, state_part));
            at += kv + state;
        }
        Some(out)
    }
}
