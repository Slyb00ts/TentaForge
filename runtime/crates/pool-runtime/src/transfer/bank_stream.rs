// =============================================================================
// File: bank_stream.rs
// Description: The one bank stream of the synchronous image words (ABI 28 group 30 and ABI 49 group 43; ADR-0069 item A5): a card's part of an image
//              moved through two staging banks, each bank's copy a job of the card's job table, an export's next fill in flight while the host reads.
// Example: let mut stream = BankStream::begin(&mut banks, (CopyDirection::Out, StreamOf::Seat), pieces, bytes)?; stream.read(&mut banks, at, &mut window)?;
// =============================================================================

//! **One stream, every backend with host memory apart from its card.** A synchronous window word
//! answers when its bytes are in the caller's buffer, so a card's part of an image crosses a
//! staging memory the card's copy engine reaches: [`STREAM_BANKS`] banks of the device's size. The
//! part is cut in slots of one bank; slot `k` lies in bank `k % 2`.
//!
//! - **An export** fills slots 0 and 1 at its start. A read waits its slot's fill, copies out of
//!   the bank, and once the slot is read to its end starts the fill of the slot two on into the
//!   same bank: the copy engine fills one bank while the host reads the other.
//! - **An import** writes a slot's bank in order; a slot written to its end is drained into the
//!   card, and its bank is waited free of that drain before the slot two on is written.
//!
//! **What the device supplies** ([`StreamBanks`]): the banks' bytes, and a bank's copy as **one job
//! of its job table** ([`crate::Jobs`]), so a move of blocks is ordered against it as against any
//! job ([`crate::Jobs::order_before`]) and it stalls by the table's one rule. The stream holds no
//! address: a slot's pieces are the part's pieces cut to the slot ([`clip_pieces`]), which the
//! device lays against its bank and resolves when the job's copies are submitted.
//!
//! **A stream may end with a copy in flight** (an export read in part or replaced by a move
//! straight to a region, an import refused): the next stream begins by settling the banks
//! ([`StreamBanks::settle`]), so no bank is written or read under a copy an earlier stream left,
//! and a caller that needs the copies stopped at once ends the stream ([`BankStream::end`]).
//!
//! **A stream that answers an error is over, and it settles the banks before it answers**: a drain
//! left in flight would still write the seat's blocks after the caller gave the seat back (a
//! block's reuse is no move the job table orders). The caller drops it.
//!
//! **A window that is a registered region's needs no bank** ([`land_export`]): where the caller's
//! buffer lies in a region the card maps (the host's sink lent the image's own span, and the image
//! lies in the move pool's chunks), the card's copy engine writes the window straight into it, as
//! one job of the same table, waited by the word. No bank is filled and the host copies nothing:
//! through the banks an export paid card to bank and bank to image, and the second copy was the
//! larger part of a seat image's export once the first ran in a window of batches (the RTX 3090's
//! pair of 2026-11-25: 26.6 against 50.6 ms a seat). It begins no stream and ends none. A part
//! whose bytes lie in a registered region is written back into the card the same way
//! ([`land_import`]: a parked seat's copy in its device's reserved store).
//!
//! **What moved here**: AMD's `kernels::transfer` stream (`Stream`, `Bank`, `move_slot`, `read`,
//! `write`, `finish`), its `io::Error` texts unchanged.

use std::io;

use super::codec::{
    CopyDirection, HostSpan, ImagePiece, clip_pieces, pieces_cover, pieces_ordered,
};

/// The banks a stream moves a part through.
pub const STREAM_BANKS: usize = 2;

/// **The stream key of a window landed straight in a region** ([`StreamBanks::land`]): the one
/// past the banks' (`JobKey::Stream` of a bank is its index), the same on every card so a
/// device's settle abandons the banks' jobs and the landing's by one range. At most one is in
/// flight, since the word that enqueues it waits it.
pub const LANDING_STREAM: u64 = STREAM_BANKS as u64;

/// **The bytes of one bank on a card that has no reason of its own for another size**: two of the
/// host's 32 MiB windows, so a window always lies in at most two slots and a bank's copy runs
/// while the host handles the other bank's two windows. A device answers its own figure in
/// [`StreamBanks::bank_bytes`]; AMD's is this one.
pub const STREAM_BANK_BYTES: usize = 64 << 20;

/// **Whose word began a card's stream through the banks**: a prefix image's (ABI 28 group 30) or
/// a seat image's (ABI 49 group 43). The two go through the same banks, and a window of one never
/// reads or writes the other's stream ([`BankStream::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamOf {
    /// A prefix image's word (group 30).
    Prefix,
    /// A seat image's word (group 43).
    Seat,
}

/// **A card's staging banks and its copy engine, as the stream asks them.**
pub trait StreamBanks {
    /// The bytes of one bank (the same for every bank, not zero).
    fn bank_bytes(&self) -> usize;

    /// **Ends whatever a stream left on the banks**: every bank's job still in flight is waited
    /// (fed no further) and forgotten, so no copy reads or writes a bank after this. Nothing
    /// where no job is left.
    ///
    /// # Errors
    /// A wait that failed: the device has given its queue up, and the banks with it.
    fn settle(&mut self) -> io::Result<()>;

    /// **Enqueues the copy of `pieces` between the card and bank `bank`** as one job of the card's
    /// job table: the pieces lie in the bank's first `bytes` bytes in order (an export's cover them
    /// whole), each at `image` bytes into the bank. No job of the bank is in flight (the stream
    /// waited the last one, and began by settling what an earlier stream left).
    ///
    /// # Errors
    /// The device's refusal; nothing of this job is in flight.
    fn enqueue(
        &mut self,
        bank: usize,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        bytes: usize,
    ) -> io::Result<()>;

    /// **Waits the job last enqueued for `bank`**, advancing the table: done, or an error by the
    /// table's stall rule (never a wait without a bound).
    ///
    /// # Errors
    /// A job that failed or stalled.
    fn wait(&mut self, bank: usize) -> io::Result<()>;

    /// Copies `into.len()` bytes of `bank` from `at` (no job of the bank is in flight).
    ///
    /// # Errors
    /// The device's refusal.
    fn read(&mut self, bank: usize, at: usize, into: &mut [u8]) -> io::Result<()>;

    /// Writes `from` into `bank` at `at` (no job of the bank is in flight).
    ///
    /// # Errors
    /// The device's refusal.
    fn write(&mut self, bank: usize, at: usize, from: &[u8]) -> io::Result<()>;

    /// **Copies `pieces` of the card straight into `span`, or `span` straight into them**
    /// (`direction` [`CopyDirection::Out`] or [`CopyDirection::In`]; [`land_export`],
    /// [`land_import`]): one job of the card's job table, a move straight between the card and a
    /// host region, waited here by the table's stall rule. The pieces cover the span's bytes whole
    /// and in order, each at `image` bytes into the span. No bank is read or written, and a stream
    /// on the banks is left as it is.
    ///
    /// # Errors
    /// A region this card does not map or a range past it (nothing enqueued), the device's
    /// refusal, or a job that failed or stalled. **Nothing of the job is in flight when this
    /// answers**: the device waited what it had submitted (a queue it gave up for that is its own
    /// loss, which it has recorded, and the caller holds the region as it holds one a lost move
    /// named).
    fn land(
        &mut self,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        span: HostSpan,
    ) -> io::Result<()>;
}

/// **The bytes `[at, at + span.bytes)` of an export's part, copied by the card straight into
/// `span`** (the module's doc): `pieces` are the part's, covering its `bytes` whole, and the range
/// is cut out of them and laid from the span's first byte ([`clip_pieces`]) for
/// [`StreamBanks::land`]. The caller has finished every plan that writes the pieces, as before a
/// stream's begin.
///
/// # Errors
/// A span of no byte or past the part, pieces that leave a gap, or [`StreamBanks::land`]'s.
pub fn land_export<B: StreamBanks + ?Sized>(
    banks: &mut B,
    pieces: &[ImagePiece],
    bytes: usize,
    at: usize,
    span: HostSpan,
) -> io::Result<()> {
    land_part(
        banks,
        (CopyDirection::Out, "a read past the export in progress"),
        pieces,
        (bytes, at),
        span,
    )
}

/// **The bytes of `span` written by the card straight into an import's part `[at, at +
/// span.bytes)`** ([`land_export`]'s other way, a registered region's bytes back into the card's
/// blocks with no bank between): `pieces` are the part's, covering its `bytes` whole. The caller
/// has finished every plan that reads the pieces, and the card orders the copy behind the work it
/// has queued.
///
/// # Errors
/// A span of no byte or past the part, pieces that leave a gap, or [`StreamBanks::land`]'s.
pub fn land_import<B: StreamBanks + ?Sized>(
    banks: &mut B,
    pieces: &[ImagePiece],
    bytes: usize,
    at: usize,
    span: HostSpan,
) -> io::Result<()> {
    land_part(
        banks,
        (CopyDirection::In, "a write past the import's part"),
        pieces,
        (bytes, at),
        span,
    )
}

/// The one cut of [`land_export`] and [`land_import`], `past` the refusal of a span of no byte or
/// past the part in the way's own words.
fn land_part<B: StreamBanks + ?Sized>(
    banks: &mut B,
    (direction, past): (CopyDirection, &'static str),
    pieces: &[ImagePiece],
    (bytes, at): (usize, usize),
    span: HostSpan,
) -> io::Result<()> {
    let end = at.checked_add(span.bytes).filter(|end| *end <= bytes);
    let Some(end) = end.filter(|_| span.bytes != 0) else {
        return Err(io::Error::other(past));
    };
    if !pieces_cover(pieces, bytes) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a transfer's pieces do not lie in its part",
        ));
    }
    let clipped = clip_pieces(pieces, (at, end)).map_err(io::Error::other)?;
    banks.land(direction, &clipped, span)
}

/// What a bank holds: the slot staged in it, whether its copy is in flight, and how much of the
/// slot an import has written.
#[derive(Clone, Copy, Debug, Default)]
struct Bank {
    slot: Option<usize>,
    in_flight: bool,
    written: usize,
}

/// **A card's part of an image on its way through the banks** (the module's doc).
#[derive(Debug)]
pub struct BankStream {
    direction: CopyDirection,
    of: StreamOf,
    pieces: Vec<ImagePiece>,
    bytes: usize,
    bank_bytes: usize,
    banks: [Bank; STREAM_BANKS],
    /// The bytes an import has handed to drains.
    moved: usize,
}

impl BankStream {
    /// Whether this stream moves exactly `pieces` in `direction`: what a word of several windows
    /// asks before it goes on with a stream it did not begin in this call (another word's stream
    /// on the same banks is another part's pieces).
    #[must_use]
    pub fn carries(&self, direction: CopyDirection, pieces: &[ImagePiece]) -> bool {
        self.direction == direction && self.pieces == pieces
    }

    /// Whose word began this stream.
    #[must_use]
    pub const fn of(&self) -> StreamOf {
        self.of
    }

    /// **Begins a stream over `pieces`**, which lie in a part of `bytes` in image order (an
    /// export's cover it whole: every byte read is a piece's): the banks are settled of whatever
    /// an earlier stream left, and an export starts filling its first two slots.
    ///
    /// # Errors
    /// Pieces out of order or past the part, an export whose pieces leave a gap, a part or a
    /// bank of no byte, a settle that failed, or a fill the device refuses.
    pub fn begin<B: StreamBanks + ?Sized>(
        banks: &mut B,
        (direction, of): (CopyDirection, StreamOf),
        pieces: Vec<ImagePiece>,
        bytes: usize,
    ) -> io::Result<Self> {
        // (first, whatever it then answers: the stream before this one is over either way)
        banks.settle()?;
        let bank_bytes = banks.bank_bytes();
        let lie = match direction {
            CopyDirection::Out => pieces_cover(&pieces, bytes),
            CopyDirection::In => pieces_ordered(&pieces, bytes),
        };
        if bytes == 0 || bank_bytes == 0 || !lie {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a transfer's pieces do not lie in its part",
            ));
        }
        let mut stream = Self {
            direction,
            of,
            pieces,
            bytes,
            bank_bytes,
            banks: [Bank::default(); STREAM_BANKS],
            moved: 0,
        };
        if direction == CopyDirection::Out {
            for slot in 0..STREAM_BANKS {
                if slot * bank_bytes < bytes {
                    let moved = stream.move_slot(banks, slot);
                    stream.over(banks, moved)?;
                }
            }
        }
        Ok(stream)
    }

    /// The stream's direction.
    #[must_use]
    pub const fn direction(&self) -> CopyDirection {
        self.direction
    }

    /// The part's bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Slot `slot`'s range of the part.
    fn slot_range(&self, slot: usize) -> (usize, usize) {
        let start = slot * self.bank_bytes;
        (start, (start + self.bank_bytes).min(self.bytes))
    }

    /// What bank `bank` holds.
    fn bank(&mut self, bank: usize) -> io::Result<&mut Bank> {
        self.banks
            .get_mut(bank)
            .ok_or_else(|| io::Error::other("a transfer bank that is not there"))
    }

    /// Waits the copy of `bank` in flight, if one is; a copy that failed leaves the bank holding
    /// no slot (its bytes are nobody's).
    fn wait_bank<B: StreamBanks + ?Sized>(&mut self, banks: &mut B, bank: usize) -> io::Result<()> {
        if std::mem::take(&mut self.bank(bank)?.in_flight)
            && let Err(error) = banks.wait(bank)
        {
            self.bank(bank)?.slot = None;
            return Err(error);
        }
        Ok(())
    }

    /// **Starts the copy of `slot` between its bank and the card**: an export's fill (the bank's
    /// copy before it waited first, since the host has read it) or an import's drain. A slot no
    /// piece reaches (an import's padding) starts no job.
    fn move_slot<B: StreamBanks + ?Sized>(&mut self, banks: &mut B, slot: usize) -> io::Result<()> {
        let bank = slot % STREAM_BANKS;
        if self.direction == CopyDirection::Out {
            self.wait_bank(banks, bank)?;
        }
        let (start, end) = self.slot_range(slot);
        let pieces = clip_pieces(&self.pieces, (start, end)).map_err(io::Error::other)?;
        if !pieces.is_empty() {
            banks.enqueue(bank, self.direction, &pieces, end - start)?;
            self.bank(bank)?.in_flight = true;
        }
        self.bank(bank)?.slot = Some(slot);
        if self.direction == CopyDirection::In {
            self.moved += end - start;
        }
        Ok(())
    }

    /// **The part's bytes `[at, at + into.len())` of an export**: each slot's fill waited, copied
    /// out of its bank, the next fill of a bank started once its slot is read to its end.
    ///
    /// # Errors
    /// An import, a range past the part, or a copy that failed (the stream is over).
    pub fn read<B: StreamBanks + ?Sized>(
        &mut self,
        banks: &mut B,
        at: usize,
        into: &mut [u8],
    ) -> io::Result<()> {
        let read = self.read_on(banks, at, into);
        self.over(banks, read)
    }

    /// [`Self::read`]'s body, its error as it came.
    fn read_on<B: StreamBanks + ?Sized>(
        &mut self,
        banks: &mut B,
        at: usize,
        into: &mut [u8],
    ) -> io::Result<()> {
        if self.direction != CopyDirection::Out
            || at
                .checked_add(into.len())
                .is_none_or(|end| end > self.bytes)
        {
            return Err(io::Error::other("a read past the export in progress"));
        }
        let mut done = 0;
        while done < into.len() {
            let position = at + done;
            let slot = position / self.bank_bytes;
            let (start, end) = self.slot_range(slot);
            let bank = slot % STREAM_BANKS;
            if self.bank(bank)?.slot != Some(slot) {
                self.move_slot(banks, slot)?;
            }
            self.wait_bank(banks, bank)?;
            let length = (into.len() - done).min(end - position);
            let window = into
                .get_mut(done..done + length)
                .ok_or_else(|| io::Error::other("a read past the export in progress"))?;
            banks.read(bank, position - start, window)?;
            done += length;
            // a slot read to its end: its bank fills the slot two on
            let next = slot + STREAM_BANKS;
            if position + length == end && next * self.bank_bytes < self.bytes {
                self.move_slot(banks, next)?;
            }
        }
        Ok(())
    }

    /// **Writes `from` at `at` of an import**, in order: each slot's bank is waited free of its
    /// previous drain before the host writes it, and a slot written to its end is drained into
    /// its pieces.
    ///
    /// # Errors
    /// An export, a write out of order or past the part, or a copy that failed (the stream is
    /// over).
    pub fn write<B: StreamBanks + ?Sized>(
        &mut self,
        banks: &mut B,
        at: usize,
        from: &[u8],
    ) -> io::Result<()> {
        let written = self.write_on(banks, at, from);
        self.over(banks, written)
    }

    /// [`Self::write`]'s body, its error as it came.
    fn write_on<B: StreamBanks + ?Sized>(
        &mut self,
        banks: &mut B,
        at: usize,
        from: &[u8],
    ) -> io::Result<()> {
        if self.direction != CopyDirection::In
            || at
                .checked_add(from.len())
                .is_none_or(|end| end > self.bytes)
        {
            return Err(io::Error::other("a write past the import in progress"));
        }
        let mut done = 0;
        while done < from.len() {
            let position = at + done;
            let slot = position / self.bank_bytes;
            let (start, end) = self.slot_range(slot);
            let bank = slot % STREAM_BANKS;
            if self.bank(bank)?.slot != Some(slot) {
                self.wait_bank(banks, bank)?;
                *self.bank(bank)? = Bank {
                    slot: Some(slot),
                    in_flight: false,
                    written: 0,
                };
            }
            if position != start + self.bank(bank)?.written {
                return Err(io::Error::other("an import's bytes written out of order"));
            }
            let length = (from.len() - done).min(end - position);
            let window = from
                .get(done..done + length)
                .ok_or_else(|| io::Error::other("a write past the import in progress"))?;
            banks.write(bank, position - start, window)?;
            self.bank(bank)?.written += length;
            done += length;
            if start + self.bank(bank)?.written == end {
                self.move_slot(banks, slot)?;
            }
        }
        Ok(())
    }

    /// **Completes an import**: every byte of the part was written and handed to a drain, and
    /// every drain in flight is waited. The stream ends either way, the banks settled where it
    /// is refused.
    ///
    /// # Errors
    /// An export, a part not wholly written, or a drain that failed.
    pub fn finish<B: StreamBanks + ?Sized>(mut self, banks: &mut B) -> io::Result<()> {
        if self.direction != CopyDirection::In || self.moved != self.bytes {
            return self.over(
                banks,
                Err(io::Error::other(
                    "an import whose part was not wholly written",
                )),
            );
        }
        for bank in 0..STREAM_BANKS {
            let waited = self.wait_bank(banks, bank);
            self.over(banks, waited)?;
        }
        Ok(())
    }

    /// **`answer`, the stream over where it is an error** (the module's doc): the banks are
    /// settled and hold no slot of this stream; the error is the answer, and a settle that
    /// fails is the device's own loss, which it has recorded.
    fn over<B: StreamBanks + ?Sized, T>(
        &mut self,
        banks: &mut B,
        answer: io::Result<T>,
    ) -> io::Result<T> {
        if answer.is_err() {
            let _ = banks.settle();
            self.banks = [Bank::default(); STREAM_BANKS];
        }
        answer
    }

    /// **Ends the stream now**, its copies in flight waited ([`StreamBanks::settle`]): what a
    /// caller does where the blocks or the banks must be free of them at once.
    ///
    /// # Errors
    /// The settle's failure.
    pub fn end<B: StreamBanks + ?Sized>(self, banks: &mut B) -> io::Result<()> {
        banks.settle()
    }
}
