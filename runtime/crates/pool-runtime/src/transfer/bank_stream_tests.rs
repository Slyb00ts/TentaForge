// =============================================================================
// File: bank_stream_tests.rs
// Description: Host tests of the shared bank stream (ADR-0069 item A5): an export read and an import written through two scripted banks whose copies
//              land only when their job is waited, so every wait the stream owes is pinned by the bytes.
// Example: cargo test -p tenta-pool-runtime transfer::bank_stream_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use std::io;

use super::bank_stream::*;
use super::codec::{CopyDirection, HostSpan, ImagePiece};
use crate::place::{ArenaId, HostRegionId, Loc};

/// What the scripted banks saw, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Enqueued(usize, usize),
    Waited(usize),
    Read(usize),
    Wrote(usize),
    Settled,
    /// A window landed straight in the region: its offset there and its bytes.
    Landed(u64, usize),
}

/// The one region the scripted card maps, and its bytes.
const REGION: HostRegionId = HostRegionId(7);
const REGION_BYTES: usize = 16;

/// **A card of bytes and two banks whose jobs land when they are waited** (a fill copies the card
/// into the bank then; a drain copies the bank as it stands then into the card), so a bank read
/// before its fill is waited holds its old bytes and a bank rewritten before its drain is waited
/// drains the wrong ones.
struct Scripted {
    card: Vec<u8>,
    bank_bytes: usize,
    banks: [Vec<u8>; STREAM_BANKS],
    jobs: [Option<(CopyDirection, Vec<ImagePiece>)>; STREAM_BANKS],
    /// The registered region a window lands straight in.
    region: Vec<u8>,
    refuse_landing: bool,
    seen: Vec<Seen>,
    refuse_enqueue_at: Option<usize>,
    fail_wait_at: Option<usize>,
    enqueues: usize,
    waits: usize,
}

impl Scripted {
    fn new(card: Vec<u8>, bank_bytes: usize) -> Self {
        Self {
            card,
            bank_bytes,
            banks: [vec![0xEE; bank_bytes], vec![0xEE; bank_bytes]],
            jobs: [None, None],
            region: vec![0xEE; REGION_BYTES],
            refuse_landing: false,
            seen: Vec::new(),
            refuse_enqueue_at: None,
            fail_wait_at: None,
            enqueues: 0,
            waits: 0,
        }
    }
}

/// The card byte a piece's place names (a record's offset is the card's).
fn card_at(place: Loc) -> usize {
    match place {
        Loc::Record { offset, .. } => offset as usize,
        other => panic!("a scripted piece is a record's: {other:?}"),
    }
}

impl Scripted {
    /// A job's copies land: a fill copies the card into the bank, a drain the bank into the card.
    fn land(&mut self, bank: usize, direction: CopyDirection, pieces: &[ImagePiece]) {
        for piece in pieces.iter().copied() {
            let card = card_at(piece.place);
            let (bank_range, card_range) = (
                piece.image..piece.image + piece.bytes,
                card..card + piece.bytes,
            );
            match direction {
                CopyDirection::Out => {
                    self.banks[bank][bank_range].copy_from_slice(&self.card[card_range]);
                }
                CopyDirection::In => {
                    self.card[card_range].copy_from_slice(&self.banks[bank][bank_range]);
                }
            }
        }
    }
}

impl StreamBanks for Scripted {
    fn bank_bytes(&self) -> usize {
        self.bank_bytes
    }

    fn settle(&mut self) -> io::Result<()> {
        // a job left in flight lands (its copies were submitted) and is forgotten
        for bank in 0..STREAM_BANKS {
            if let Some((direction, pieces)) = self.jobs[bank].take() {
                self.land(bank, direction, &pieces);
            }
        }
        self.seen.push(Seen::Settled);
        Ok(())
    }

    fn enqueue(
        &mut self,
        bank: usize,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        bytes: usize,
    ) -> io::Result<()> {
        let call = self.enqueues;
        self.enqueues += 1;
        if self.refuse_enqueue_at == Some(call) {
            return Err(io::Error::other("the scripted queue refused"));
        }
        assert!(
            self.jobs[bank].is_none(),
            "a bank's job enqueued over one in flight"
        );
        assert!(bytes <= self.bank_bytes && !pieces.is_empty());
        assert!(
            pieces
                .iter()
                .all(|piece| piece.image + piece.bytes <= bytes)
        );
        self.jobs[bank] = Some((direction, pieces.to_vec()));
        self.seen.push(Seen::Enqueued(bank, bytes));
        Ok(())
    }

    fn wait(&mut self, bank: usize) -> io::Result<()> {
        let call = self.waits;
        self.waits += 1;
        let (direction, pieces) = self.jobs[bank].take().expect("a wait on a bank with a job");
        if self.fail_wait_at == Some(call) {
            return Err(io::Error::other("the scripted job stalled"));
        }
        self.land(bank, direction, &pieces);
        self.seen.push(Seen::Waited(bank));
        Ok(())
    }

    fn read(&mut self, bank: usize, at: usize, into: &mut [u8]) -> io::Result<()> {
        assert!(self.jobs[bank].is_none(), "a bank read under its job");
        into.copy_from_slice(&self.banks[bank][at..at + into.len()]);
        self.seen.push(Seen::Read(bank));
        Ok(())
    }

    fn write(&mut self, bank: usize, at: usize, from: &[u8]) -> io::Result<()> {
        self.banks[bank][at..at + from.len()].copy_from_slice(from);
        self.seen.push(Seen::Wrote(bank));
        Ok(())
    }

    fn land(
        &mut self,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        span: HostSpan,
    ) -> io::Result<()> {
        if span.region != REGION || span.offset as usize + span.bytes > REGION_BYTES {
            return Err(io::Error::other("a region the scripted card does not map"));
        }
        if self.refuse_landing {
            return Err(io::Error::other("the scripted job stalled"));
        }
        assert!(
            super::codec::pieces_cover(pieces, span.bytes),
            "a landing's pieces cover its span whole, laid from its first byte: {pieces:?}"
        );
        for piece in pieces.iter().copied() {
            let (card, at) = (card_at(piece.place), span.offset as usize + piece.image);
            let (card, region) = (card..card + piece.bytes, at..at + piece.bytes);
            match direction {
                CopyDirection::Out => self.region[region].copy_from_slice(&self.card[card]),
                CopyDirection::In => self.card[card].copy_from_slice(&self.region[region]),
            }
        }
        self.seen.push(Seen::Landed(span.offset, span.bytes));
        Ok(())
    }
}

/// `bytes` of the part at `image` are the card's from `card` on.
fn piece(image: usize, card: usize, bytes: usize) -> ImagePiece {
    ImagePiece {
        image,
        place: Loc::Record {
            arena: ArenaId(0),
            slot: 0,
            offset: card as u64,
        },
        bytes,
    }
}

/// A part of ten bytes over a card of twelve: the part's `[0, 6)` are the card's `[6, 12)`, its
/// `[6, 10)` the card's `[1, 5)`.
fn ten_of_twelve() -> (Vec<u8>, Vec<ImagePiece>, Vec<u8>) {
    let card: Vec<u8> = (100..112).collect();
    let pieces = vec![piece(0, 6, 6), piece(6, 1, 4)];
    let image = vec![106, 107, 108, 109, 110, 111, 101, 102, 103, 104];
    (card, pieces, image)
}

/// **An export is read byte for byte through two banks of four bytes, the next fill of a bank
/// started the moment its slot is read to its end**: slots `[0, 4)`, `[4, 8)` and `[8, 10)`;
/// the first two fills start at the beginning, the third when slot 0 is read through; every read
/// of a bank comes after the wait of its fill.
///
/// **Mutation.** Read a bank before its fill is waited (the bank's old `0xEE`), fill the slot two
/// on into the other bank or not at all (the order seen, and the third slot's bytes), clip a slot's
/// pieces at another range (the bytes), or start a bank's fill over its fill in flight (the scripted
/// queue's assertion): each fails.
#[test]
fn an_export_is_read_through_the_banks_with_the_next_fill_ahead() {
    let (card, pieces, image) = ten_of_twelve();
    let mut banks = Scripted::new(card, 4);
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces,
        10,
    )
    .unwrap();
    assert_eq!(
        (stream.direction(), stream.bytes()),
        (CopyDirection::Out, 10)
    );
    assert_eq!(
        banks.seen,
        [Seen::Settled, Seen::Enqueued(0, 4), Seen::Enqueued(1, 4)]
    );
    let mut read = Vec::new();
    for (at, length) in [(0, 3), (3, 3), (6, 3), (9, 1)] {
        let mut window = vec![0_u8; length];
        stream.read(&mut banks, at, &mut window).unwrap();
        read.extend(window);
    }
    assert_eq!(read, image);
    assert_eq!(
        banks.seen,
        [
            Seen::Settled,
            Seen::Enqueued(0, 4),
            Seen::Enqueued(1, 4),
            // [0, 3)
            Seen::Waited(0),
            Seen::Read(0),
            // [3, 6): slot 0 read through, its bank fills slot 2 while the host reads bank 1
            Seen::Read(0),
            Seen::Enqueued(0, 2),
            Seen::Waited(1),
            Seen::Read(1),
            // [6, 9): slot 1 read through (no slot 3), then slot 2
            Seen::Read(1),
            Seen::Waited(0),
            Seen::Read(0),
            // [9, 10)
            Seen::Read(0),
        ]
    );
    // a window read again from an earlier slot fills its bank again
    let mut again = [0_u8; 2];
    stream.read(&mut banks, 1, &mut again).unwrap();
    assert_eq!(again, [107, 108]);
    // and where that bank's fill of another slot is still in flight, the fill is waited first
    // (the scripted queue takes no job of a bank over one in flight)
    let mut whole = [0_u8; 4];
    stream.read(&mut banks, 0, &mut whole).unwrap();
    assert_eq!(
        banks.seen.last(),
        Some(&Seen::Enqueued(0, 2)),
        "slot 2 on its way"
    );
    stream.read(&mut banks, 2, &mut again).unwrap();
    assert_eq!(again, [108, 109]);
    // refusals of the caller's: past the part, and a write on an export
    let mut past = [0_u8; 2];
    assert!(stream.read(&mut banks, 9, &mut past).is_err());
    assert!(stream.write(&mut banks, 0, &[1]).is_err());
    // one read across all three slots, on a stream of its own
    let (card, pieces, image) = ten_of_twelve();
    let mut banks = Scripted::new(card.clone(), 4);
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces,
        10,
    )
    .unwrap();
    let mut all = [0_u8; 10];
    stream.read(&mut banks, 0, &mut all).unwrap();
    assert_eq!(all.as_slice(), image);
    // a part smaller than one bank, and one of exactly a bank: one fill each
    for bytes in [3, 4] {
        let mut banks = Scripted::new(card.clone(), 4);
        let only = vec![piece(0, 6, bytes)];
        let mut stream = BankStream::begin(
            &mut banks,
            (CopyDirection::Out, StreamOf::Prefix),
            only,
            bytes,
        )
        .unwrap();
        let mut small = vec![0_u8; bytes];
        stream.read(&mut banks, 0, &mut small).unwrap();
        assert_eq!(small, &image[..bytes]);
        let fills = banks
            .seen
            .iter()
            .filter(|seen| matches!(seen, Seen::Enqueued(..)));
        assert_eq!(fills.count(), 1);
    }
}

/// **An import is written in order through the banks and lands byte for byte**: a slot written
/// to its end is drained, its bank is waited free of that drain before the slot two on is
/// written, and `finish` waits the last drains; a slot no piece reaches (padding) starts no job.
/// The part is twelve bytes, its `[8, 12)` padding.
///
/// **Mutation.** Write a bank again before its drain is waited (the drain lands the later
/// slot's bytes), skip `finish`'s waits (the last slots never land), count the padding slot as
/// not moved (`finish` refuses), or accept a write out of order: each fails.
#[test]
fn an_import_is_written_through_the_banks_and_lands_at_finish() {
    let (_, pieces, image) = ten_of_twelve();
    let pieces = vec![pieces[0], piece(6, 1, 2), piece(10, 3, 2)];
    let mut part = image.clone();
    part.extend([0, 0]);
    part[8] = 0xAA;
    part[9] = 0xBB;
    part[10] = 55;
    part[11] = 56;
    let mut banks = Scripted::new(vec![0; 12], 4);
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::In, StreamOf::Prefix),
        pieces,
        12,
    )
    .unwrap();
    assert_eq!(banks.seen, [Seen::Settled], "an import starts no copy");
    // out of order: the second byte first
    {
        let mut other = Scripted::new(vec![0; 12], 4);
        let mut refused = BankStream::begin(
            &mut other,
            (CopyDirection::In, StreamOf::Prefix),
            vec![piece(0, 0, 4)],
            4,
        )
        .unwrap();
        assert!(refused.write(&mut other, 1, &[9]).is_err());
        assert!(refused.read(&mut other, 0, &mut [0]).is_err());
    }
    stream.write(&mut banks, 0, &part[0..5]).unwrap();
    stream.write(&mut banks, 5, &part[5..12]).unwrap();
    // slot 2 was written into bank 0 after slot 0's drain was waited; slots 1 and 2 still fly
    assert_eq!(
        banks.seen,
        [
            Seen::Settled,
            Seen::Wrote(0),
            Seen::Enqueued(0, 4),
            Seen::Wrote(1),
            Seen::Wrote(1),
            Seen::Enqueued(1, 4),
            Seen::Waited(0),
            Seen::Wrote(0),
            Seen::Enqueued(0, 4),
        ]
    );
    assert_eq!(&banks.card[6..10], &image[0..4], "slot 0 landed");
    assert_eq!(banks.card[10], 0, "slot 1 has not");
    stream.finish(&mut banks).unwrap();
    // the part's [0, 6) at the card's [6, 12), its [6, 8) at [1, 3), its [10, 12) at [3, 5)
    assert_eq!(
        banks.card,
        [0, 101, 102, 55, 56, 0, 106, 107, 108, 109, 110, 111]
    );

    // a part whose middle slot is all padding: no job for it, and the import still completes
    let mut banks = Scripted::new(vec![0; 12], 4);
    let pieces = vec![piece(0, 0, 4), piece(8, 4, 4)];
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::In, StreamOf::Prefix),
        pieces,
        12,
    )
    .unwrap();
    stream
        .write(&mut banks, 0, &[1, 2, 3, 4, 9, 9, 9, 9, 5, 6, 7, 8])
        .unwrap();
    assert_eq!(
        banks
            .seen
            .iter()
            .filter(|seen| matches!(seen, Seen::Enqueued(..)))
            .count(),
        2
    );
    stream.finish(&mut banks).unwrap();
    assert_eq!(&banks.card[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);

    // an import not wholly written is refused at its finish, its drain in flight settled
    let mut banks = Scripted::new(vec![0; 12], 4);
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::In, StreamOf::Prefix),
        vec![piece(0, 0, 8)],
        8,
    )
    .unwrap();
    stream.write(&mut banks, 0, &[1, 2, 3, 4, 5]).unwrap();
    assert!(stream.finish(&mut banks).is_err());
    assert_eq!(banks.seen.last(), Some(&Seen::Settled));
    assert!(banks.jobs.iter().all(Option::is_none));

    // a short last slot, and a padding slot before a slot of the same bank: four slots of four
    // over a part of fourteen, slot 1 all padding (bank 1), slot 3 two bytes (bank 1 again)
    let mut banks = Scripted::new(vec![0; 12], 4);
    let pieces = vec![piece(0, 0, 4), piece(8, 4, 4), piece(12, 8, 2)];
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::In, StreamOf::Prefix),
        pieces,
        14,
    )
    .unwrap();
    let part: Vec<u8> = (1..=14).collect();
    stream.write(&mut banks, 0, &part).unwrap();
    stream.finish(&mut banks).unwrap();
    assert_eq!(banks.card, [1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 0, 0]);
}

/// **A stream that ended with a copy in flight never reaches the next stream's bytes**: an
/// export dropped after its first fills (a move straight to a region replaced it) leaves two
/// fills in flight; the import that follows settles the banks before it writes one, and lands
/// its own bytes. [`BankStream::end`] settles at once.
///
/// **Mutation.** Refuse a stream's pieces before the banks are settled: the refused stream leaves
/// the fills before it in flight. Or begin without settling the banks: the import's first drain is enqueued over the
/// export's fill in flight (the scripted queue's assertion; on a card, the fill's bytes land in
/// the bank the host has just written and the drain copies them into the seat).
#[test]
fn the_next_stream_settles_what_the_last_left_in_flight() {
    let (card, pieces, _) = ten_of_twelve();
    let mut banks = Scripted::new(card, 4);
    let export = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces.clone(),
        10,
    )
    .unwrap();
    // a stream is its direction and its pieces: what a word of several windows asks before it
    // goes on with the stream of the banks
    assert!(export.carries(CopyDirection::Out, &pieces));
    assert!(!export.carries(CopyDirection::In, &pieces));
    assert!(!export.carries(CopyDirection::Out, pieces.get(1..).unwrap()));
    // and whose word began it: a seat image's window never goes on with a prefix image's stream
    assert_eq!(export.of(), StreamOf::Prefix);
    drop(export);
    assert!(
        banks.jobs.iter().all(Option::is_some),
        "two fills in flight"
    );
    let only = vec![piece(0, 0, 4)];
    let mut import =
        BankStream::begin(&mut banks, (CopyDirection::In, StreamOf::Seat), only, 4).unwrap();
    assert_eq!(import.of(), StreamOf::Seat);
    assert!(banks.jobs.iter().all(Option::is_none));
    import.write(&mut banks, 0, &[1, 2, 3, 4]).unwrap();
    import.finish(&mut banks).unwrap();
    assert_eq!(&banks.card[0..4], &[1, 2, 3, 4]);

    let export = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces.clone(),
        10,
    )
    .unwrap();
    export.end(&mut banks).unwrap();
    assert_eq!(banks.seen.last(), Some(&Seen::Settled));
    assert!(banks.jobs.iter().all(Option::is_none));

    // a stream that is refused at its start has settled the one before it all the same
    let export = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces.clone(),
        10,
    )
    .unwrap();
    drop(export);
    assert!(
        BankStream::begin(
            &mut banks,
            (CopyDirection::Out, StreamOf::Prefix),
            pieces,
            9
        )
        .is_err()
    );
    assert!(banks.jobs.iter().all(Option::is_none));
}

/// **A stream that answers an error leaves no copy in flight**: an import whose first slot is
/// draining is then written out of order; an export's second fill is refused with its first in
/// flight; an export's fill fails under a read with the other bank's fill in flight. Each answers
/// its error with the banks settled, so the seat's blocks are written by nothing once the caller
/// gives them back.
///
/// **Mutation.** Answer a `write`'s, a `read`'s or a `begin`'s error without settling: a job is
/// left in flight.
#[test]
fn a_stream_that_answers_an_error_leaves_no_copy_in_flight() {
    let (card, pieces, _) = ten_of_twelve();
    let mut banks = Scripted::new(vec![0; 12], 4);
    let only = vec![piece(0, 0, 8)];
    let mut import =
        BankStream::begin(&mut banks, (CopyDirection::In, StreamOf::Prefix), only, 8).unwrap();
    import.write(&mut banks, 0, &[1, 2, 3, 4]).unwrap();
    assert!(banks.jobs[0].is_some(), "slot 0 drains");
    assert!(import.write(&mut banks, 5, &[9]).is_err(), "out of order");
    assert!(banks.jobs.iter().all(Option::is_none));
    assert_eq!(banks.seen.last(), Some(&Seen::Settled));

    let mut banks = Scripted::new(card.clone(), 4);
    banks.refuse_enqueue_at = Some(1);
    assert!(
        BankStream::begin(
            &mut banks,
            (CopyDirection::Out, StreamOf::Prefix),
            pieces.clone(),
            10
        )
        .is_err()
    );
    assert!(
        banks.jobs.iter().all(Option::is_none),
        "the first fill settled"
    );

    let mut banks = Scripted::new(card, 4);
    banks.fail_wait_at = Some(0);
    let mut export = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces,
        10,
    )
    .unwrap();
    assert!(export.read(&mut banks, 0, &mut [0, 0]).is_err());
    assert!(
        banks.jobs.iter().all(Option::is_none),
        "the other bank's fill settled"
    );
}

/// **A stream refuses what does not lie in its part, and a device's refusal is the stream's**:
/// a part or a bank of no byte, pieces out of order or past the part; a fill the queue refuses
/// at the start, a fill that stalls under a read, a drain that fails at the finish.
///
/// **Mutation.** Swallow the device's error at an enqueue or a wait, or keep a bank's slot after
/// its fill failed: the stream answers bytes that were never copied.
#[test]
fn a_stream_refuses_what_is_outside_its_part_and_carries_the_devices_refusal() {
    let (card, pieces, _) = ten_of_twelve();
    let begin = |bank_bytes: usize, pieces: Vec<ImagePiece>, bytes: usize| {
        let mut banks = Scripted::new(card.clone(), bank_bytes.max(1));
        banks.bank_bytes = bank_bytes;
        BankStream::begin(
            &mut banks,
            (CopyDirection::Out, StreamOf::Prefix),
            pieces,
            bytes,
        )
        .map(|_| ())
    };
    assert!(begin(4, pieces.clone(), 0).is_err(), "a part of no byte");
    assert!(begin(0, pieces.clone(), 10).is_err(), "a bank of no byte");
    assert!(
        begin(4, pieces.clone(), 9).is_err(),
        "a piece past the part"
    );
    assert!(
        begin(4, vec![pieces[1], pieces[0]], 10).is_err(),
        "pieces out of order"
    );
    assert!(
        begin(4, vec![pieces[0]], 10).is_err(),
        "an export whose pieces leave a gap"
    );
    assert!(begin(4, pieces.clone(), 10).is_ok());

    let mut banks = Scripted::new(card.clone(), 4);
    banks.refuse_enqueue_at = Some(1);
    assert!(
        BankStream::begin(
            &mut banks,
            (CopyDirection::Out, StreamOf::Prefix),
            pieces.clone(),
            10
        )
        .is_err()
    );

    let mut banks = Scripted::new(card.clone(), 4);
    banks.fail_wait_at = Some(0);
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::Out, StreamOf::Prefix),
        pieces,
        10,
    )
    .unwrap();
    let mut window = [0_u8; 2];
    assert!(stream.read(&mut banks, 0, &mut window).is_err());
    assert_eq!(
        window,
        [0, 0],
        "nothing copied from a bank whose fill failed"
    );
    // (off the documented path) a read after it fills the bank again, never the failed fill's bytes
    stream.read(&mut banks, 0, &mut window).unwrap();
    assert_eq!(window, [106, 107]);

    let mut banks = Scripted::new(vec![0; 12], 4);
    banks.fail_wait_at = Some(0);
    let mut stream = BankStream::begin(
        &mut banks,
        (CopyDirection::In, StreamOf::Prefix),
        vec![piece(0, 0, 4)],
        4,
    )
    .unwrap();
    stream.write(&mut banks, 0, &[1, 2, 3, 4]).unwrap();
    assert!(stream.finish(&mut banks).is_err());
}

/// **A window that lies in a registered region is copied by the card straight into it**: the
/// part's range cut out of its pieces and laid from the span's first byte, one landing, and no
/// bank enqueued, waited, read or settled; windows in any order and across a piece's end answer
/// the image's bytes. A span past the part, a span of no byte and pieces that leave a gap are
/// refused before the device is asked; the device's refusal (a region it does not map, a job that
/// stalled) is the answer.
///
/// **Mutations (run).** Hand the device the part's pieces uncut, or cut `[0, span.bytes)` whatever
/// `at`: the scripted card's cover check or the bytes fail. Drop the range check: the window past
/// the part reaches the device.
#[test]
fn an_export_window_in_a_region_lands_straight_with_no_bank() {
    let (card, pieces, image) = ten_of_twelve();
    let mut banks = Scripted::new(card, 4);
    let span = |offset: u64, bytes: usize| HostSpan {
        region: REGION,
        offset,
        bytes,
    };
    // the part's [2, 9) crosses the first piece's end; it lands at byte 3 of the region
    land_export(&mut banks, &pieces, 10, 2, span(3, 7)).unwrap();
    assert_eq!(banks.region.get(3..10), image.get(2..9));
    assert_eq!(
        banks.region.get(..3),
        Some(&[0xEE; 3][..]),
        "nothing before the span"
    );
    assert_eq!(
        banks.region.get(10..),
        Some(&[0xEE; 6][..]),
        "nothing past it"
    );
    // an earlier window after a later one, and the part's last bytes
    land_export(&mut banks, &pieces, 10, 0, span(12, 2)).unwrap();
    assert_eq!(banks.region.get(12..14), image.get(..2));
    land_export(&mut banks, &pieces, 10, 9, span(0, 1)).unwrap();
    assert_eq!(banks.region.first(), image.get(9));
    assert_eq!(
        banks.seen,
        [Seen::Landed(3, 7), Seen::Landed(12, 2), Seen::Landed(0, 1)],
        "one landing a window, and no bank touched"
    );
    // refused before the device is asked
    banks.seen.clear();
    for (at, bytes) in [(5, 6), (10, 1), (3, 0), (usize::MAX, 2)] {
        land_export(&mut banks, &pieces, 10, at, span(0, bytes)).unwrap_err();
    }
    let gap = [piece(0, 6, 6), piece(7, 1, 3)];
    let refused = land_export(&mut banks, &gap, 10, 0, span(0, 4)).unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
    assert!(banks.seen.is_empty(), "the device was asked nothing");
    // the device's refusal is the answer
    let unmapped = HostSpan {
        region: HostRegionId(8),
        offset: 0,
        bytes: 4,
    };
    let refused = land_export(&mut banks, &pieces, 10, 0, unmapped).unwrap_err();
    assert!(refused.to_string().contains("does not map"), "{refused}");
    banks.refuse_landing = true;
    let refused = land_export(&mut banks, &pieces, 10, 0, span(0, 4)).unwrap_err();
    assert!(refused.to_string().contains("stalled"), "{refused}");
}

/// **A part whose bytes lie in a registered region is written back into the card straight from
/// it** (`land_import`, a parked seat's copy in its device's store): the part exported into the
/// region whole, the card's bytes overwritten, then the region's bytes imported back in two spans
/// out of order, the second across a piece's end, leave the card as it was, one landing a span and
/// no bank touched. A span past the part, of no byte, and pieces that leave a gap are refused
/// before the device is asked.
///
/// **Mutations (run).** Land an import in the export's direction: the card keeps the overwritten
/// bytes. Hand the device the part's pieces uncut: the scripted card's cover check fails.
#[test]
fn an_import_part_in_a_region_lands_straight_with_no_bank() {
    let (card, pieces, image) = ten_of_twelve();
    let mut banks = Scripted::new(card.clone(), 4);
    let span = |offset: u64, bytes: usize| HostSpan {
        region: REGION,
        offset,
        bytes,
    };
    land_export(&mut banks, &pieces, 10, 0, span(4, 10)).unwrap();
    assert_eq!(banks.region.get(4..14), Some(image.as_slice()));
    banks.card.fill(0);
    // the part's [6, 10) from the region's byte 10, then its [0, 6) from byte 4
    land_import(&mut banks, &pieces, 10, 6, span(10, 4)).unwrap();
    land_import(&mut banks, &pieces, 10, 0, span(4, 6)).unwrap();
    // the card's byte 0 and 5 lie in no piece and stay as the fill left them
    let mut expected = card;
    expected[0] = 0;
    expected[5] = 0;
    assert_eq!(
        banks.card, expected,
        "every piece's bytes back where they lie"
    );
    assert_eq!(
        banks.seen,
        [Seen::Landed(4, 10), Seen::Landed(10, 4), Seen::Landed(4, 6)],
        "one landing a span, and no bank touched"
    );
    banks.seen.clear();
    for (at, bytes) in [(5, 6), (10, 1), (3, 0), (usize::MAX, 2)] {
        let refused = land_import(&mut banks, &pieces, 10, at, span(0, bytes)).unwrap_err();
        assert_eq!(refused.to_string(), "a write past the import's part");
    }
    let gap = [piece(0, 6, 6), piece(7, 1, 3)];
    let refused = land_import(&mut banks, &gap, 10, 0, span(0, 4)).unwrap_err();
    assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
    assert!(banks.seen.is_empty(), "the device was asked nothing");
}
