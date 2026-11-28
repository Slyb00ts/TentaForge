// =============================================================================
// File: seat_words_tests.rs
// Description: Scripted tests of the transfer engine's seat words (ADR-0069 step 3, slice 3a-6) over the progress tests' scripted model: a seat export whole and as a chain of windows (the chain opened, held and moved on), its refusals in order, a header that fails after the cards' jobs giving them up, a seat import whole or chained (the cards' chains opened before the first window, a refused open giving the take back, a short pool and a header the spans cannot hold), and the end of a seat's chains by a release, retire or truncate.
// Example: cargo test -p tenta-pool-runtime transfer::seat_words_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::book::{ImportChain, MoveKind, SeatChain};
use super::progress_tests::Model;
use super::seat::{SEAT_IMAGE_HEADER_BYTES, SeatImageRange, seat_image_header};
use super::seat_words::*;
use super::words::CardPart;
use tenta_device::plugin::repr::{
    ModelHandle, SeatContextRepr, SeatImageRepr, SecurityEnvelope, TransferSegmentRepr,
    WorkspaceHandle,
};

/// What the scripted model's seat calls answer, and what they were asked.
#[derive(Default)]
pub(super) struct Script {
    pub(super) acquired: Vec<u32>,
    /// Every card's `(positions, key/value bytes, state bytes)`, `None` for a seat of no image.
    pub(super) parts: Option<Vec<(usize, u64, u64)>>,
    /// What a take answers: `None` the parts, `Some(Ok)` a short pool, `Some(Err)` a miss.
    pub(super) take: Option<Result<String, String>>,
    pub(super) open_fails: bool,
    /// Whether the model's seats rewind.
    pub(super) rewinds: bool,
    pub(super) asked: Vec<String>,
}

impl SeatWords for Model {
    type Part = (usize, u64, u64);

    fn part_figures(part: &(usize, u64, u64)) -> (usize, u64, u64) {
        *part
    }

    fn seat_acquired(&self, slot: u32) -> bool {
        self.words.seat.acquired.contains(&slot)
    }

    fn seat_parts(
        &mut self,
        _slot: u32,
        _flags: u32,
    ) -> Result<Option<Vec<(usize, u64, u64)>>, String> {
        Ok(self.words.seat.parts.clone())
    }

    fn export_seat_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[(usize, u64, u64)],
        spans: &[CardPart],
    ) -> (usize, Option<String>) {
        self.words.seat.asked.push(format!(
            "export ticket={ticket} slot={slot} parts={} reaches={}",
            parts.len(),
            spans.iter().filter(|part| part.is_some()).count()
        ));
        if let Some(card) = self.words.fails_at {
            return (card, Some(format!("card {card} refused")));
        }
        (parts.len(), None)
    }

    fn take_seat_parts(
        &mut self,
        slot: u32,
        _image: &SeatImageRepr,
        first: &[u8],
    ) -> Result<SeatTaken<(usize, u64, u64), String, String>, String> {
        self.words
            .seat
            .asked
            .push(format!("take slot={slot} header={}", first.len()));
        Ok(match self.words.seat.take.clone() {
            None => SeatTaken::Parts(self.words.seat.parts.clone().unwrap_or_default()),
            Some(Ok(short)) => SeatTaken::Short(short),
            Some(Err(miss)) => SeatTaken::Missed(miss),
        })
    }

    fn miss_seat_header(len: u64) -> String {
        format!("seat-header {len}")
    }

    fn seats_rewind(&self) -> bool {
        self.words.seat.rewinds
    }

    fn miss_seat_range(range: SeatImageRange) -> String {
        range.to_string()
    }

    fn open_seat_cards(&mut self, slot: u32, parts: &[(usize, u64, u64)]) -> Result<(), String> {
        self.words
            .seat
            .asked
            .push(format!("open slot={slot} parts={}", parts.len()));
        if self.words.seat.open_fails {
            Err("card 1 could not open the chain".to_owned())
        } else {
            Ok(())
        }
    }
}

/// Two cards, each 8,192 key/value bytes and 4,096 state bytes at 96 positions.
const PARTS: [(usize, u64, u64); 2] = [(96, 8192, 4096), (96, 8192, 4096)];
const IMAGE: u64 = SEAT_IMAGE_HEADER_BYTES as u64 + 2 * 12_288;

fn model() -> Model {
    let mut model = Model::new();
    model.book.add_region(0x7000_0000, 1 << 20);
    model.words.seat.acquired = vec![3];
    model.words.seat.parts = Some(PARTS.to_vec());
    model.words.import.seats = 8;
    model.words.import.windowed = true;
    model
}

fn image(slot: u32, offset: u64) -> SeatImageRepr {
    SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                security_context: 22,
                tenant: 11,
            },
            device_incarnation: 1,
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot,
            reserved: 0,
        },
        start: 0,
        len: 96,
        offset,
        image_bytes: IMAGE,
        flags: 0,
        reserved: 0,
    }
}

fn segments(offset: u64, length: u64) -> [TransferSegmentRepr; 1] {
    [TransferSegmentRepr {
        region: 1,
        offset,
        length,
    }]
}

fn header() -> Vec<u8> {
    seat_image_header(96, &[(8192, 4096), (8192, 4096)]).to_vec()
}

/// **A whole seat export gives every card its job and writes the header last**, opening no chain;
/// the header is the seat image's of every card's part.
#[test]
fn a_whole_seat_export_writes_the_header_after_every_cards_job() {
    let mut model = model();
    enqueue_export_seat(&mut model, &image(3, 0), &segments(0, IMAGE), 7).unwrap();
    assert_eq!(
        model.words.seat.asked,
        vec!["export ticket=7 slot=3 parts=2 reaches=2"]
    );
    assert_eq!(model.words.headers[0].1, header());
    let each = &model.book.moves[0];
    assert_eq!(
        (each.kind, each.jobs, each.header),
        (MoveKind::ExportSeat { slot: 3 }, 2, 192)
    );
    assert!(!model.book.chains_seat(3) && model.log.is_empty());
}

/// **A first window short of the whole opens the seat's export chain and holds the seat; the next
/// window moves it on**; a window that does not follow is refused with the book's sentence, and a
/// seat with a window in flight takes no other (`BUSY`).
///
/// **Mutation.** Leave the seat unheld, or the chain's next where it was: this fails.
#[test]
fn a_seat_export_chain_opens_holds_and_moves_on() {
    let mut model = model();
    enqueue_export_seat(&mut model, &image(3, 0), &segments(0, 4096), 7).unwrap();
    assert_eq!(
        model.book.chains[&3],
        SeatChain {
            image_bytes: IMAGE,
            start: 0,
            len: 96,
            next: 4096
        }
    );
    assert_eq!(model.log, vec!["hold 3 true"]);
    assert_eq!(
        enqueue_export_seat(&mut model, &image(3, 4096), &segments(0, 4096), 8).unwrap_err(),
        "Busy(\"seat 3 has a transfer in flight; collect it first\")"
    );
    model.book.moves.clear();
    assert_eq!(
        enqueue_export_seat(&mut model, &image(3, 8192), &segments(0, 4096), 8).unwrap_err(),
        "Invalid(\"a seat window that does not start where its chain's last ended\")"
    );
    enqueue_export_seat(
        &mut model,
        &image(3, 4096),
        &segments(4096, IMAGE - 4096),
        8,
    )
    .unwrap();
    assert_eq!(model.book.chains[&3].next, IMAGE);
}

/// **The seat export's refusals come in AMD's order and move nothing**: a seat nobody acquired, the
/// fence, a seat of no image now, an image of another range or length; none asks a card.
#[test]
fn the_seat_exports_refusals_come_in_order_and_move_nothing() {
    let refused = |model: &mut Model, image: SeatImageRepr| {
        let answer = enqueue_export_seat(model, &image, &segments(0, IMAGE), 7).unwrap_err();
        assert!(
            model.words.seat.asked.is_empty() && model.book.moves.is_empty(),
            "{answer}"
        );
        answer
    };
    let mut m = model();
    assert_eq!(
        refused(&mut m, image(4, 0)),
        "Invalid(\"a seat image names a seat nobody acquired\")"
    );
    m.fenced = Some("lost".to_owned());
    assert_eq!(refused(&mut m, image(3, 0)), "fenced: lost");
    m.fenced = None;
    m.words.seat.parts = None;
    assert_eq!(
        refused(&mut m, image(3, 0)),
        "Invalid(\"a seat that moves as no image now\")"
    );
    m.words.seat.parts = Some(PARTS.to_vec());
    let mut other = image(3, 0);
    other.len = 95;
    assert_eq!(
        refused(&mut m, other),
        "Invalid(\"a seat image of another range or length\")"
    );
    m.words.import.pending = Some(3);
    assert_eq!(refused(&mut m, image(3, 0)), "pending 3");
}

/// **A seat export's header that fails after the cards' jobs began gives every job up and records
/// nothing** (the shape the review of 3a-4 found on the prefix export, closed here).
///
/// **Mutation.** Answer the header's refusal with `?`: this fails.
#[test]
fn a_seat_header_refused_after_the_jobs_gives_them_up() {
    let mut model = model();
    model.words.header_refused = true;
    assert_eq!(
        enqueue_export_seat(&mut model, &image(3, 0), &segments(0, IMAGE), 7).unwrap_err(),
        "busy: the region's slice"
    );
    assert_eq!(model.cards[0].abandoned, vec![7]);
    assert_eq!(model.cards[1].abandoned, vec![7]);
    assert!(model.book.moves.is_empty() && !model.book.chains_seat(3));
}

/// Region 1 holding the seat image's header.
fn with_header(model: &mut Model) {
    model.words.import.image = header();
    model.words.import.image.resize(IMAGE as usize, 0);
}

/// **A seat import's first window takes the parts, opens every card's chain, then the book's chain
/// with its first window**: the move is chained at the range's end; a later window continues it.
#[test]
fn a_seat_import_opens_every_cards_chain_then_its_own() {
    let mut model = model();
    with_header(&mut model);
    enqueue_import_seat(&mut model, &image(3, 0), &segments(0, 4096), 7).unwrap();
    assert_eq!(
        model.words.seat.asked,
        vec![
            "take slot=3 header=192".to_owned(),
            "open slot=3 parts=2".to_owned()
        ]
    );
    assert_eq!(
        model.words.import.asked,
        vec!["window ticket=7 slot=3 reaches=1"]
    );
    let chain = &model.book.imports[&3];
    assert_eq!(
        (
            chain.seat_image,
            chain.next,
            chain.positions,
            chain.windows.clone()
        ),
        (true, 4096, 96, vec![7])
    );
    assert_eq!(chain.ranges, vec![(192, 12_480), (12_480, 24_768)]);
    let each = &model.book.moves[0];
    assert_eq!(
        (each.kind, each.positions, each.chained, each.missed),
        (MoveKind::ImportSeat { slot: 3 }, 96, true, false)
    );
    enqueue_import_seat(
        &mut model,
        &image(3, 4096),
        &segments(4096, IMAGE - 4096),
        8,
    )
    .unwrap();
    assert_eq!(model.book.imports[&3].windows, vec![7, 8]);
    assert_eq!(model.book.moves[1].kind, MoveKind::ImportSeat { slot: 3 });
}

/// **A seat import that cannot be taken or opened takes nothing**: a short pool refuses the word
/// with no move; a miss is a missed move answering its record; a header the spans cannot hold is
/// the seat header's miss; a card that cannot open its chain gives the take back (the chain ended,
/// the seat given back empty) and refuses.
#[test]
fn a_seat_import_that_cannot_be_taken_takes_nothing() {
    let mut m = model();
    with_header(&mut m);
    m.words.seat.take = Some(Ok("pools short".to_owned()));
    assert_eq!(
        enqueue_import_seat(&mut m, &image(3, 0), &segments(0, IMAGE), 7).unwrap_err(),
        "pools short"
    );
    assert!(m.book.moves.is_empty());
    m.words.seat.take = Some(Err("seat-image-range".to_owned()));
    enqueue_import_seat(&mut m, &image(3, 0), &segments(0, IMAGE), 7).unwrap();
    let each = m.book.moves.pop().unwrap();
    assert!(each.missed && !each.chained && each.jobs == 0);
    assert_eq!(each.miss.as_deref(), Some("seat-image-range"));
    let mut m = model();
    m.words.import.image = vec![0; 10];
    enqueue_import_seat(&mut m, &image(3, 0), &segments(0, IMAGE), 7).unwrap();
    assert_eq!(m.book.moves[0].miss.as_deref(), Some("seat-header 96"));
    assert!(m.words.seat.asked.is_empty(), "no take");
    let mut m = model();
    with_header(&mut m);
    m.words.seat.open_fails = true;
    assert_eq!(
        enqueue_import_seat(&mut m, &image(3, 0), &segments(0, IMAGE), 7).unwrap_err(),
        "card 1 could not open the chain"
    );
    assert!(m.book.moves.is_empty() && !m.book.import_chain_holds(3));
    assert!(m.log.contains(&"give-back 3".to_owned()), "{:?}", m.log);
}

/// **A seat image whose range the seat does not take is the `seat-image-range` miss, before any
/// take** (the ruling of 2026-11-22): an image of `[16, 40)` offered at 24 (off the block grid) or
/// into `[0, 24)` (the header's end is not the range's) is a missed move with no card asked; offered
/// as `[16, 40)` it is taken by a seat that rewinds and missed by one that cannot.
///
/// **Mutation.** Drop the grid check, the end check or the whole-seat check: this fails.
#[test]
fn a_seat_image_of_another_range_is_missed_before_any_take() {
    let offered = |rewinds: bool, start: u64| {
        let mut m = model();
        m.words.seat.rewinds = rewinds;
        m.words.import.image = seat_image_header(40, &[(8192, 4096), (8192, 4096)]).to_vec();
        m.words.import.image.resize(IMAGE as usize, 0);
        let image = SeatImageRepr {
            start,
            len: 24,
            ..image(3, 0)
        };
        enqueue_import_seat(&mut m, &image, &segments(0, IMAGE), 7).unwrap();
        let each = m.book.moves.pop().unwrap();
        (each.miss, m.words.seat.asked.len())
    };
    assert_eq!(
        offered(true, 24),
        (
            Some("seat-image-range: a range starts on a block boundary, not at 24".to_owned()),
            0
        )
    );
    assert_eq!(
        offered(true, 0),
        (
            Some(
                "seat-image-range: the image's header ends at 40, not at the end of [0, 0 + 24)"
                    .to_owned()
            ),
            0
        )
    );
    assert_eq!(
        offered(false, 16),
        (
            Some(
                "seat-image-range: a seat that cannot rewind is imported only whole, not from 16"
                    .to_owned()
            ),
            0
        )
    );
    let (miss, asked) = offered(true, 16);
    assert!(miss.is_none() && asked == 2, "taken and opened");
}

/// **A release, retire or truncate ends the seat's chains between windows**: `BUSY` while a window
/// moves; an export chain lets the word through past its hold and ends only once the word
/// succeeded (a refused word keeps it); an import chain is ended only after the word's own
/// admission, the seat given back empty, then the word runs.
///
/// **Mutation.** End the export chain before the word, or skip the word's admission before ending
/// the import chain: this fails.
#[test]
fn a_word_ends_the_seats_chains_only_once_it_succeeds() {
    let mut model = model();
    model.book.chains.insert(
        3,
        SeatChain {
            image_bytes: IMAGE,
            start: 0,
            len: 96,
            next: 4096,
        },
    );
    let refused: Result<(), String> = ending_export_chain(
        &mut model,
        3,
        |_| Ok(()),
        |m: &mut Model| {
            assert_eq!(m.book.ending, Some(3), "the word passes the chain's hold");
            assert!(m.book.admit_not_moving(3).is_ok());
            Err("the word's refusal".to_owned())
        },
    );
    assert_eq!(refused.unwrap_err(), "the word's refusal");
    assert!(
        model.book.chains_seat(3) && model.book.ending.is_none(),
        "a refused word keeps it"
    );
    ending_export_chain(&mut model, 3, |_| Ok(()), |_: &mut Model| Ok(())).unwrap();
    assert!(!model.book.chains_seat(3));
    assert_eq!(model.log, vec!["hold 3 false"]);
    // an import chain between windows
    model.log.clear();
    model.book.imports.insert(
        3,
        ImportChain {
            seat_image: true,
            image_bytes: IMAGE,
            range: (0, 96),
            next: 4096,
            positions: 96,
            ranges: Vec::new(),
            windows: Vec::new(),
        },
    );
    let admit_refused: Result<(), String> = ending_export_chain(
        &mut model,
        3,
        |_| Err("not admitted".to_owned()),
        |_: &mut Model| Ok(()),
    );
    assert_eq!(admit_refused.unwrap_err(), "not admitted");
    assert!(model.book.import_chain_holds(3), "the chain stands");
    ending_export_chain(&mut model, 3, |_| Ok(()), |_: &mut Model| Ok(())).unwrap();
    assert!(!model.book.import_chain_holds(3));
    assert!(model.log.contains(&"give-back 3".to_owned()));
    // a window in flight
    model.book.moves.push(super::book::Move::new(
        9,
        MoveKind::ExportSeat { slot: 3 },
        (1, 0, 1),
        (1, 0),
        vec![],
        0,
    ));
    let busy: Result<(), String> =
        ending_export_chain(&mut model, 3, |_| Ok(()), |_: &mut Model| Ok(()));
    assert_eq!(
        busy.unwrap_err(),
        "Busy(\"seat 3 is named by a transfer in flight; collect it first\")"
    );
}
