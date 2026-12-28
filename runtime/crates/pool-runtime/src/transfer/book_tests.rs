// =============================================================================
// File: book_tests.rs
// Description: The transfer book's host tests (ADR-0069 step 3, slices 3a-2 and 3a-3): the tests moved from AMD's plugin/transfer_async.rs with the book (a move's record once, tickets bounded, segments inside their regions, both chains' rules, half the moves to the others, window alignment, in-order collect), and the new ones the step 3 note asks (every BUSY site of the book, the uncertain retirement's held regions, the progress fold over scripted cards, the header through HostRegions).
// Example: cargo test -p tenta-pool-runtime transfer::book_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::book::*;
use crate::device::{DeviceErrors, HostRegions};
use crate::jobs::{JobProgress, JobState};
use crate::place::{DeviceAddr, HostRegionId};
use crate::refusal::PoolRefusal;
use crate::transfer::codec::HostSpan;
use tenta_device::plugin::Status;
use tenta_device::plugin::repr::{
    TRANSFER_DONE, TRANSFER_FAILED, TRANSFER_PENDING, TransferSegmentRepr, TransferStateRepr,
};

/// AMD's figures (`plugin/transfer_async.rs`): eight moves, four windows a seat, pages.
const LIMITS: BookLimits = BookLimits {
    in_flight: 8,
    windows_a_seat: 4,
    alignment: 4096,
    segment_bytes: !(4096 - 1),
};

const ALIGN: u64 = 4096;

fn book() -> Book<String> {
    Book::new(LIMITS)
}

fn move_of(ticket: u64, kind: MoveKind) -> Move<String> {
    Move::new(ticket, kind, (4096, 0, 4096), (0, 0), vec![1], 0)
}

fn busy(refusal: &BookRefusal) -> bool {
    matches!(refusal, BookRefusal::Busy(_))
}

fn invalid(refusal: &BookRefusal) -> bool {
    matches!(refusal, BookRefusal::Invalid(_))
}

/// **An import move hands its device one record, the true one, at the first word that answers it
/// `FAILED`**: a miss decided at the enqueue keeps its reason, copies that failed on a card name
/// themselves, and a cancel (the host's own), a window whose chain ended earlier, an export, a move
/// still moving or done hand none; the second word that reads the same failure hands none either.
///
/// **Mutation.** Drop `noted` (a record at the poll and again at the collect), forget the miss's
/// reason (every miss read as failed copies), or note a cancel: a row fails.
#[test]
fn an_import_move_hands_its_true_record_once() {
    let of = |kind, miss: Option<String>, ended| {
        let mut each = Move::new(19, kind, (4096, 0, 4096), (1, 2048), vec![1], 0);
        each.missed = miss.is_some();
        each.miss = miss;
        each.ended = ended;
        each
    };
    let failed = |code: Status| TransferStateRepr::of(TRANSFER_FAILED, code.0, 0);
    let copies = |ticket: u64| format!("copies-failed: ticket={ticket}");
    let import = MoveKind::ImportPrefix { slot: 3 };
    let header = "import-header".to_owned();
    let mut each = of(import, Some(header.clone()), false);
    assert_eq!(
        move_record(&mut each, &failed(Status::INVALID), copies),
        Some(header)
    );
    assert_eq!(
        move_record(&mut each, &failed(Status::INVALID), copies),
        None
    );
    let mut each = of(MoveKind::ImportSeat { slot: 3 }, None, false);
    assert_eq!(
        move_record(&mut each, &failed(Status::DEVICE_LOST), copies),
        Some(copies(19))
    );
    for (mut each, state) in [
        (of(import, None, false), failed(Status::CANCELLED)),
        (of(import, None, true), failed(Status::CANCELLED)),
        (
            of(MoveKind::ExportPrefix { handle: 9 }, None, false),
            failed(Status::DEVICE_LOST),
        ),
        (
            of(import, None, false),
            TransferStateRepr::of(TRANSFER_PENDING, 0, 0),
        ),
        (
            of(import, None, false),
            TransferStateRepr::of(TRANSFER_DONE, 0, 4096),
        ),
    ] {
        assert_eq!(
            move_record(&mut each, &state, copies),
            None,
            "{:?}",
            each.kind
        );
    }
}

/// **The regions may hold what they hold and a card's share of what may still register**, in
/// whole pages, never less than a page, and no bound where none is stated.
///
/// **Mutation.** Leave out the regions registered now, or charge a region once over two cards:
/// this fails.
#[test]
fn the_regions_may_hold_their_bytes_and_a_cards_share_of_the_bound() {
    let most = |registrable, registered, cards| {
        registered_bytes_most(LIMITS, registrable, registered, cards)
    };
    assert_eq!(most(None, 1 << 30, 2), LIMITS.segment_bytes);
    assert_eq!(most(Some(8 << 30), 1 << 30, 2), 5 << 30);
    assert_eq!(most(Some(8 << 30), 0, 1), 8 << 30);
    assert_eq!(most(Some(8191), 0, 1), 4096);
    assert_eq!(most(Some(0), 0, 2), ALIGN);
    assert_eq!(most(Some(8 << 30), 0, 0), 8 << 30, "no card counts as one");
}

/// **The limits word folds the device's figures**: eight moves, the page, the segments a move names,
/// the regions' bytes as above, and the windows a seat only where imports come in windows.
#[test]
fn the_limits_word_folds_the_figures_and_the_regions() {
    let mut book = book();
    book.add_region(0x7000_0000, 1 << 30);
    let word = book.limits_word(Some(8 << 30), 2, true);
    assert_eq!(word.max_in_flight, 8);
    assert_eq!(word.alignment, ALIGN);
    assert_eq!(word.max_registered_bytes, 5 << 30);
    assert_eq!(word.max_segment_bytes, 5 << 30);
    assert_eq!(word.max_import_windows_per_seat, 4);
    assert!(word.admit().is_ok(), "the word is one the host admits");
    assert_eq!(
        book.limits_word(None, 2, false).max_import_windows_per_seat,
        0
    );
}

/// **A model's moves keep their tickets apart and bound how many are in flight**: a ticket in
/// flight is refused again, the ninth move waits `BUSY`, and a seat or a handle a move names is
/// found by the rules every word asks.
///
/// **Mutation.** Admit a ticket already in flight, or answer an export's seat import-pending:
/// this fails.
#[test]
fn tickets_are_unique_and_the_moves_in_flight_bounded() {
    let mut transfers = book();
    transfers
        .moves
        .push(move_of(1, MoveKind::ExportPrefix { handle: 9 }));
    transfers
        .moves
        .push(move_of(2, MoveKind::ImportPrefix { slot: 3 }));
    transfers
        .moves
        .push(move_of(3, MoveKind::ExportSeat { slot: 4 }));
    assert_eq!(
        transfers.admit_ticket(2),
        Err(BookRefusal::Invalid(
            "a transfer ticket already in flight on this model"
        ))
    );
    assert!(transfers.admit_ticket(4).is_ok());
    transfers
        .moves
        .push(move_of(4, MoveKind::ImportSeat { slot: 5 }));
    for ticket in 5..=LIMITS.in_flight as u64 {
        transfers.admit_ticket(ticket).unwrap();
        transfers.moves.push(move_of(
            ticket,
            MoveKind::ExportPrefix {
                handle: 100 + ticket,
            },
        ));
    }
    assert_eq!(
        transfers.admit_ticket(99),
        Err(BookRefusal::Busy(
            "8 transfers are in flight on this model; collect one first".to_owned()
        ))
    );
    assert!(transfers.exports_handle(9) && !transfers.exports_handle(8));
    assert!(transfers.imports_into(3) && transfers.imports_into(5));
    assert!(
        !transfers.imports_into(4),
        "a seat export is not import-pending"
    );
    assert!(transfers.exports_seat(4) && !transfers.exports_seat(3));
    assert_eq!(transfers.move_at(3), Some(2));
    assert_eq!(transfers.move_at(77), None);
}

fn segment(region: u64, offset: u64, length: u64) -> TransferSegmentRepr {
    TransferSegmentRepr {
        region,
        offset,
        length,
    }
}

/// **Segments resolve to their regions and must be the image's bytes**: by region on the host's
/// side, at the card's mapping on a card's (its own address a region, never the host's); a segment
/// of no region, one past its region, an empty one, segments short of the image, and a region the
/// card does not map are refused, each with AMD's sentence.
#[test]
fn segments_resolve_inside_their_regions() {
    let mut transfers = book();
    let id = transfers.add_region(0x7000_0000, 8192);
    assert_eq!(id, 1);
    let (spans, regions) = transfers
        .host_spans(&[segment(1, 4096, 4096), segment(1, 0, 100)], 4196)
        .unwrap();
    assert_eq!(
        spans,
        vec![
            HostSpan {
                region: HostRegionId(1),
                offset: 4096,
                bytes: 4096
            },
            HostSpan {
                region: HostRegionId(1),
                offset: 0,
                bytes: 100
            }
        ]
    );
    assert_eq!(regions, vec![1]);
    let refused = |segments: &[TransferSegmentRepr], bytes| {
        transfers.host_spans(segments, bytes).unwrap_err()
    };
    assert_eq!(
        refused(&[segment(1, 0, 4096)], 4196),
        BookRefusal::Invalid("transfer segments that are not the image's bytes")
    );
    assert_eq!(
        refused(&[segment(2, 0, 4196)], 4196),
        BookRefusal::Invalid("a transfer segment of a region this model never registered")
    );
    assert_eq!(
        refused(&[segment(1, 4096, 8192)], 8192),
        BookRefusal::Invalid("a transfer segment past its region")
    );
    assert_eq!(
        refused(&[segment(1, 0, 0), segment(1, 0, 4196)], 4196),
        BookRefusal::Invalid("a transfer segment past its region")
    );
    assert_eq!(
        refused(&[], 0),
        BookRefusal::Invalid("a transfer of no segment or more than a move names")
    );
}

/// **A seat's export chain** (ABI 55): a whole image opens none; a first window at offset zero
/// short of the whole opens it; the next window must start where the last ended over the same
/// image and range, and anything else is refused; a window past offset zero with no chain is
/// refused.
///
/// **Mutation.** Take a later window that does not start at the chain's end, or one over another
/// image: this fails.
#[test]
fn a_seat_chain_takes_only_the_window_that_follows() {
    let image = (10 * 4096, 0, 64);
    let step = |chain, image, window| chain_step(chain, image, window, ALIGN);
    assert_eq!(
        step(None, image, (0, 10 * 4096)),
        Ok(ExportChainStep::Whole)
    );
    assert_eq!(step(None, image, (0, 4096)), Ok(ExportChainStep::Open));
    assert!(step(None, image, (4096, 4096)).is_err(), "no chain open");
    assert!(
        step(None, image, (0, 4097)).is_err(),
        "a window ending off the alignment short of the image"
    );
    let chain = SeatChain {
        image_bytes: 10 * 4096,
        start: 0,
        len: 64,
        next: 4096,
    };
    assert_eq!(
        step(Some(&chain), image, (4096, 9 * 4096)),
        Ok(ExportChainStep::Continue)
    );
    assert!(
        step(Some(&chain), image, (8192, 4096)).is_err(),
        "out of order"
    );
    assert!(
        step(Some(&chain), image, (0, 4096)).is_err(),
        "a second first window"
    );
    assert!(
        step(Some(&chain), (10 * 4096, 0, 63), (4096, 4096)).is_err(),
        "another range"
    );
    assert!(
        step(Some(&chain), (11 * 4096, 0, 64), (4096, 4096)).is_err(),
        "another image"
    );
    // the book's own question names the seat's chain
    let mut book = book();
    book.chains.insert(3, chain);
    assert_eq!(
        book.chain_step(3, image, (8192, 4096)),
        Err(BookRefusal::Invalid(
            "a seat window that does not start where its chain's last ended"
        ))
    );
    assert_eq!(
        book.chain_step(3, image, (4096, 4096)),
        Ok(ExportChainStep::Continue)
    );
}

fn chain(windows: Vec<u64>) -> ImportChain {
    ImportChain {
        seat_image: false,
        image_bytes: 10 * 4096 + 100,
        range: (40_960, 7),
        next: 4096,
        positions: 40_960,
        ranges: vec![(64, 10 * 4096 + 100)],
        windows,
    }
}

/// **An import chain takes only the window that follows** (ABI 60): with no chain only offset
/// zero opens one (a whole image too); with one, only the window starting where its last ended
/// over the same word, image and range, while the seat has fewer than four windows in flight (a
/// fifth is `BUSY`, retryable); a gap, a reorder, a second first window, another image, range or
/// word, and a window ending short of its image off the alignment are refused `INVALID`.
///
/// **Mutation.** Take a window that does not start at the chain's end, one over another image or
/// word, or a fifth window in flight: this fails.
#[test]
fn an_import_chain_takes_only_the_window_that_follows() {
    let bytes = 10 * 4096 + 100;
    let named = (false, bytes, (40_960, 7));
    fn step(
        chain: Option<&ImportChain>,
        named: (bool, u64, (u64, u64)),
        window: (u64, u64),
    ) -> Result<ImportChainStep, BookRefusal> {
        import_step(chain, named, window, LIMITS)
    }
    let refused = |step: Result<ImportChainStep, BookRefusal>| step.is_err_and(|r| invalid(&r));
    assert_eq!(step(None, named, (0, bytes)), Ok(ImportChainStep::Open));
    assert_eq!(step(None, named, (0, 4096)), Ok(ImportChainStep::Open));
    assert!(refused(step(None, named, (4096, 4096))), "no chain");
    assert!(
        refused(step(None, named, (0, 4097))),
        "an end short of the image off the alignment"
    );
    let one = chain(vec![1]);
    assert_eq!(
        step(Some(&one), named, (4096, 4096)),
        Ok(ImportChainStep::Continue)
    );
    assert_eq!(
        step(Some(&one), named, (4096, bytes - 4096)),
        Ok(ImportChainStep::Continue),
        "the last window ends at the image's end, off the alignment"
    );
    assert!(refused(step(Some(&one), named, (8192, 4096))), "a gap");
    assert!(
        refused(step(Some(&one), named, (0, 4096))),
        "a second first window"
    );
    assert!(
        refused(step(
            Some(&one),
            (false, bytes + 4096, (40_960, 7)),
            (4096, 4096)
        )),
        "another image"
    );
    assert!(
        refused(step(Some(&one), (false, bytes, (40_960, 8)), (4096, 4096))),
        "another handle"
    );
    assert!(
        refused(step(Some(&one), (true, bytes, (40_960, 7)), (4096, 4096))),
        "another word"
    );
    assert!(
        refused(step(Some(&one), named, (4096, 4097))),
        "a later window ending off the alignment"
    );
    assert_eq!(
        step(Some(&chain(vec![1, 2, 3])), named, (4096, 4096)),
        Ok(ImportChainStep::Continue),
        "a fourth window in flight"
    );
    assert_eq!(
        step(Some(&chain(vec![1, 2, 3, 4])), named, (4096, 4096)),
        Err(BookRefusal::Busy(
            "the seat has 4 import windows in flight; collect one first".to_owned()
        )),
        "a fifth window in flight"
    );
}

/// **A chain between two of its windows holds its seat and the image's layout though nothing moves**: an import chain takes the
/// end of a promise from its seat and a new drafter from the model, a seat's export chain the drafter alone.
///
/// **Mutation (run).** Ask the moves in flight alone, in either: the chain between its windows is passed by.
#[test]
fn a_chain_between_its_windows_holds_its_seat_and_the_layout() {
    let mut book = Book::<String>::new(LIMITS);
    assert!(!book.carries() && book.admit_not_importing(3).is_ok());
    book.imports.insert(3, chain(Vec::new()));
    assert!(!book.any() && book.carries());
    assert!(matches!(
        book.admit_not_importing(3),
        Err(BookRefusal::Busy(_))
    ));
    assert_eq!(book.admit_not_importing(4), Ok(()));
    book.imports.clear();
    let exporting = SeatChain {
        image_bytes: 10 * 4096,
        start: 0,
        len: 64,
        next: 4096,
    };
    book.chains.insert(3, exporting);
    assert!(!book.any() && book.carries());
    assert_eq!(book.admit_not_importing(3), Ok(()));
}

/// **One seat's chain leaves the other moves half the model's slots** (ABI 60): a seat holds at most
/// four windows of its chain in flight beside the model's eight moves, so four moves of other seats
/// and words are admitted beside a full chain, and a ninth move is `BUSY`.
///
/// **Mutation.** Let a seat take every slot, or keep the model at four moves: this fails.
#[test]
fn a_seats_chain_leaves_half_the_models_moves_to_the_others() {
    let named = (false, 10 * 4096 + 100, (40_960, 7));
    let full = chain((1..=LIMITS.windows_a_seat).collect());
    assert!(
        import_step(Some(&full), named, (4096, 4096), LIMITS).is_err_and(|r| busy(&r)),
        "a seat's fifth window"
    );
    let mut transfers = book();
    let of = |ticket, kind, chained| {
        let mut each = Move::new(ticket, kind, (8 * 4096, 0, 4096), (1, 0), vec![ticket], 0);
        each.chained = chained;
        each
    };
    for ticket in 1..=LIMITS.windows_a_seat {
        transfers.admit_ticket(ticket).unwrap();
        transfers
            .moves
            .push(of(ticket, MoveKind::ImportPrefix { slot: 3 }, true));
    }
    for (ticket, kind) in [
        (11, MoveKind::ExportPrefix { handle: 9 }),
        (12, MoveKind::ImportSeat { slot: 4 }),
        (13, MoveKind::ExportSeat { slot: 5 }),
        (14, MoveKind::ImportPrefix { slot: 6 }),
    ] {
        transfers.admit_ticket(ticket).unwrap();
        transfers.moves.push(of(ticket, kind, false));
    }
    assert!(
        transfers.admit_ticket(15).is_err_and(|r| busy(&r)),
        "a ninth move"
    );
}

/// **An import window is an aligned offset below the image, one byte to the rest, ending at the
/// alignment unless at the image's end** (ABI 60, the limits' `admits_import_window`).
///
/// **Mutation.** Take a window ending short of its image off the alignment: this fails.
#[test]
fn an_import_window_is_aligned_and_ends_at_a_page_or_the_image() {
    let book = book();
    let window =
        |length, offset, image| book.import_window(&[segment(1, 0, length)], offset, image);
    assert_eq!(window(8292, 0, 8292), Ok(8292));
    assert_eq!(window(4096, 0, 8292), Ok(4096));
    assert_eq!(window(100, 8192, 8292), Ok(100));
    assert_eq!(
        window(4097, 0, 8292),
        Err(BookRefusal::Invalid(
            "an import window that ends short of its image off the alignment"
        )),
        "off the page"
    );
    assert!(window(100, 100, 8292).is_err(), "off the alignment");
    assert!(window(4097, 4096, 8192).is_err(), "past the image");
}

/// **An export window is an aligned offset below the image and one byte to the rest.**
#[test]
fn an_export_window_is_aligned_and_cuts_the_parts_it_reaches() {
    let book = book();
    let window =
        |length, offset, image| book.export_window(&[segment(1, 0, length)], offset, image);
    assert_eq!(window(100, 4096, 8192), Ok(100));
    assert_eq!(window(4096, 4096, 8192), Ok(4096));
    let past = Err(BookRefusal::Invalid(
        "an export window off the alignment or past its image",
    ));
    assert_eq!(window(4097, 4096, 8192), past, "past the image");
    assert_eq!(window(10, 100, 8192), past, "off the alignment");
    assert_eq!(window(10, 8192, 8192), past, "at the image's end");
}

/// **A chain's windows are collected in order, and a window whose chain ended imports nothing
/// more**: only the oldest window in flight collects (a later one is named out of order with the
/// first's ticket and offset); a move of an ended chain does not hold its seat import-pending,
/// while a standing chain holds it between windows.
///
/// **Mutation.** Collect any window of the chain, or count an ended window as an import in flight:
/// this fails.
#[test]
fn a_chains_windows_collect_in_order_and_an_ended_one_holds_nothing() {
    let standing = chain(vec![5, 6]);
    assert!(standing.collects(5) && !standing.collects(6) && !standing.collects(7));
    assert!(!chain(Vec::new()).collects(5));
    let mut transfers = book();
    let mut window = Move::new(
        5,
        MoveKind::ImportPrefix { slot: 3 },
        (8192, 4096, 4096),
        (1, 0),
        vec![1],
        0,
    );
    window.chained = true;
    window.ended = true;
    transfers.moves.push(window);
    assert!(
        !transfers.imports_into(3),
        "an ended window moves nothing into its seat"
    );
    transfers.moves[0].ended = false;
    assert!(transfers.imports_into(3));
    assert!(!transfers.import_chain_holds(3));
    transfers.imports.insert(3, chain(Vec::new()));
    assert!(
        transfers.import_chain_holds(3),
        "between windows the seat is held"
    );
    // out of order: a chain whose first window is ticket 4 (missing) and then 5
    transfers.imports.insert(3, chain(vec![4, 5]));
    assert_eq!(transfers.out_of_order(0), Some((3, 4096, Some((4, None)))));
    transfers.imports.insert(3, chain(vec![5]));
    assert_eq!(transfers.out_of_order(0), None, "the window to collect now");
    transfers.imports.insert(3, chain(Vec::new()));
    assert_eq!(transfers.out_of_order(0), Some((3, 4096, None)));
}

/// **Every `BUSY` the book answers, by its site** (the step 3 note's "which words answer BUSY"):
/// a ticket past the in-flight bound, a seat a move or a chain holds (`admit_not_moving`, and the
/// ending word's own `admit_ending`), a seat window beside one in flight, a region named or held at
/// its unregister, a collect while pending, a seat's windows past its bound. Each is `Busy` with
/// AMD's sentence, and the cases beside each that are not `BUSY` stay `INVALID` or pass.
///
/// **Mutation.** Answer any site `Invalid`, or let the ending seat pass `admit_not_moving` while a
/// window of it moves: this fails.
#[test]
fn every_busy_site_of_the_book_answers_busy() {
    let mut book = book();
    let region = book.add_region(0x7000_0000, 8192);
    // the in-flight bound
    for ticket in 1..=8 {
        book.moves.push(move_of(
            ticket,
            MoveKind::ExportPrefix {
                handle: 100 + ticket,
            },
        ));
    }
    assert!(book.admit_ticket(9).is_err_and(|r| busy(&r)));
    book.moves.clear();
    // a region named, then held, then free
    book.moves
        .push(move_of(1, MoveKind::ExportPrefix { handle: 9 }));
    assert_eq!(
        book.admit_unregister(region),
        Err(BookRefusal::Busy(format!(
            "region {region} is named by a transfer in flight"
        )))
    );
    book.moves.clear();
    book.hold(&[region]);
    assert!(book.admit_unregister(region).is_err_and(|r| busy(&r)));
    book.held.clear();
    assert_eq!(book.admit_unregister(region), Ok(()));
    assert_eq!(
        book.admit_unregister(99),
        Err(BookRefusal::Invalid("a region this model never registered"))
    );
    // seats a move or a chain holds
    let seat_busy = |slot: u32| {
        BookRefusal::Busy(format!(
            "seat {slot} is named by a transfer in flight; collect it first"
        ))
    };
    book.moves
        .push(move_of(2, MoveKind::ImportSeat { slot: 3 }));
    book.moves
        .push(move_of(3, MoveKind::ExportSeat { slot: 4 }));
    book.imports.insert(5, chain(Vec::new()));
    book.chains.insert(
        6,
        SeatChain {
            image_bytes: 8192,
            start: 0,
            len: 16,
            next: 4096,
        },
    );
    for slot in [3, 4, 5, 6] {
        assert_eq!(
            book.admit_not_moving(slot),
            Err(seat_busy(slot)),
            "seat {slot}"
        );
    }
    assert_eq!(book.admit_not_moving(7), Ok(()));
    // the seat whose chain the word itself ends passes, unless a window of it moves
    book.ending = Some(6);
    assert_eq!(book.admit_not_moving(6), Ok(()));
    book.ending = None;
    assert_eq!(book.admit_ending(3), Err(seat_busy(3)));
    assert_eq!(book.admit_ending(4), Err(seat_busy(4)));
    assert_eq!(book.admit_ending(6), Ok(()), "a chain between windows ends");
    assert_eq!(
        book.admit_seat_window(4),
        Err(BookRefusal::Busy(
            "seat 4 has a transfer in flight; collect it first".to_owned()
        ))
    );
    assert_eq!(book.admit_seat_window(6), Ok(()));
    // a collect while pending
    assert_eq!(
        Book::<String>::admit_collect(7, &TransferStateRepr::of(TRANSFER_PENDING, 0, 0)),
        Err(BookRefusal::Busy(
            "transfer 7 is still moving; poll it until it is done".to_owned()
        ))
    );
    assert_eq!(
        Book::<String>::admit_collect(7, &TransferStateRepr::of(TRANSFER_DONE, 0, 4096)),
        Ok(())
    );
    // a seat's windows past its bound
    book.imports.insert(5, chain(vec![10, 11, 12, 13]));
    assert!(
        book.import_step(5, (false, 10 * 4096 + 100, (40_960, 7)), (4096, 4096))
            .is_err_and(|r| busy(&r))
    );
}

fn job(state: JobState, bytes_moved: u64) -> Option<JobProgress> {
    Some(JobProgress { state, bytes_moved })
}

/// **The fold of every card's progress into a move's state** (3a-3's `move_state`): pending while
/// any card's copies move (a card that failed or was cancelled beside it asks the others to stop),
/// then `FAILED` with `DEVICE_LOST` for a failed or lost card job, `CANCELLED` for a cancel, `DONE`
/// with the window; a miss answers `INVALID` and an ended window `CANCELLED` with nothing moved; the
/// bytes moved count the header and never pass the window; a card the window does not reach holds
/// no job and a window of the header alone is done at once.
///
/// **Mutation.** Count a missing card job as done, drop the header from the bytes moved, or let a
/// failed card stop nothing while another feeds: a row fails.
#[test]
fn the_cards_progress_folds_into_one_state() {
    let of = |jobs, header| {
        Move::<String>::new(
            7,
            MoveKind::ImportPrefix { slot: 1 },
            (9000, 0, 9000),
            (jobs, 0),
            vec![1],
            header,
        )
    };
    let state = |each: &Move<String>, cards: &[Option<JobProgress>]| fold_state(each, cards);
    // pending, then done
    let (s, stop) = state(
        &of(2, 64),
        &[job(JobState::Pending, 100), job(JobState::Done, 200)],
    );
    assert_eq!(
        (s.state, s.bytes_moved, stop),
        (TRANSFER_PENDING, 364, false)
    );
    let (s, _) = state(
        &of(2, 64),
        &[job(JobState::Done, 4000), job(JobState::Done, 5000)],
    );
    assert_eq!((s.state, s.code, s.bytes_moved), (TRANSFER_DONE, 0, 9000));
    // the bytes moved never pass the window
    let (s, _) = state(&of(1, 64), &[job(JobState::Pending, 9_999)]);
    assert_eq!(s.bytes_moved, 9000);
    // a failed card beside a pending one stops the others; once drained the move failed
    let (s, stop) = state(
        &of(2, 0),
        &[job(JobState::Pending, 0), job(JobState::Failed, 0)],
    );
    assert_eq!((s.state, stop), (TRANSFER_PENDING, true));
    let (s, _) = state(
        &of(2, 0),
        &[job(JobState::Done, 0), job(JobState::Failed, 0)],
    );
    assert_eq!((s.state, s.code), (TRANSFER_FAILED, Status::DEVICE_LOST.0));
    // a card's job lost (fewer jobs than the move gave)
    let (s, _) = state(&of(2, 0), &[job(JobState::Done, 0), None]);
    assert_eq!((s.state, s.code), (TRANSFER_FAILED, Status::DEVICE_LOST.0));
    let (_, stop) = state(&of(2, 0), &[job(JobState::Pending, 0), None]);
    assert!(stop, "a lost card's job stops the others");
    // a cancel
    let (s, stop) = state(
        &of(2, 0),
        &[job(JobState::Pending, 0), job(JobState::Cancelled, 0)],
    );
    assert_eq!((s.state, stop), (TRANSFER_PENDING, true));
    let (s, _) = state(
        &of(2, 0),
        &[job(JobState::Cancelled, 0), job(JobState::Cancelled, 0)],
    );
    assert_eq!((s.state, s.code), (TRANSFER_FAILED, Status::CANCELLED.0));
    // a window of the header alone: no job, done
    let (s, _) = state(&of(0, 64), &[None, None]);
    assert_eq!((s.state, s.bytes_moved), (TRANSFER_DONE, 9000));
    // a miss and an ended window
    let mut missed = of(1, 0);
    missed.missed = true;
    assert_eq!(
        state(&missed, &[job(JobState::Pending, 0)]).0,
        TransferStateRepr::of(TRANSFER_FAILED, Status::INVALID.0, 0)
    );
    let mut ended = of(1, 0);
    ended.ended = true;
    assert_eq!(
        state(&ended, &[job(JobState::Pending, 0)]).0,
        TransferStateRepr::of(TRANSFER_FAILED, Status::CANCELLED.0, 0)
    );
}

/// **A queue lost without a certain retirement holds what its moves named** (the step 3 note's
/// uncertain-retirement test, the book's half): the regions the abandoned or collected move named
/// are held for good, so their unregister answers `BUSY` and the host slice of them is the device's
/// to refuse; nothing rolls back in the book (the chain's windows stay where they stood until the
/// device gives the seat back). The device half, a scripted queue lost uncertainly answering
/// `uncertain`, is AMD's `transfer_uncertain` over its card queues.
///
/// **Mutation.** Hold nothing, or forget a region when its move leaves: this fails.
#[test]
fn an_uncertain_loss_holds_the_regions_its_moves_named() {
    let mut book = book();
    let (one, two) = (
        book.add_region(0x7000_0000, 8192),
        book.add_region(0x7100_0000, 8192),
    );
    let mut each = move_of(1, MoveKind::ImportPrefix { slot: 2 });
    each.regions = vec![one, two];
    book.moves.push(each);
    // the collect of a move whose queue was lost uncertainly: its regions held, the move gone
    let at = book.move_at(1).unwrap();
    let each = book.moves.remove(at);
    book.hold(&each.regions);
    for region in [one, two] {
        assert!(
            book.admit_unregister(region).is_err_and(|r| busy(&r)),
            "region {region} stays registered for good"
        );
    }
    assert!(!book.any(), "the move itself is collected");
}

/// **A chain ended in the book marks its windows ended and answers their regions** (the cancel and
/// failed-window road): every window's ticket with what it names, the chain gone, the seat no
/// longer import-pending; a cancel of a chained window stops every window of its chain, of any other
/// move itself, of a miss or an ended window none.
#[test]
fn an_ended_chain_ends_its_windows_and_a_cancel_stops_the_chain() {
    let mut book = book();
    for ticket in [5, 6] {
        let mut each = Move::new(
            ticket,
            MoveKind::ImportPrefix { slot: 3 },
            (8192, 0, 4096),
            (1, 0),
            vec![ticket * 10],
            0,
        );
        each.chained = true;
        book.moves.push(each);
    }
    book.moves
        .push(move_of(7, MoveKind::ExportPrefix { handle: 1 }));
    book.imports.insert(3, chain(vec![5, 6]));
    assert_eq!(book.cancel_tickets(1), vec![5, 6]);
    assert_eq!(book.cancel_tickets(2), vec![7]);
    let (ended, windows) = book.end_import_chain(3).unwrap();
    assert_eq!(ended.windows, vec![5, 6]);
    assert_eq!(windows, vec![(5, vec![50]), (6, vec![60])]);
    for (ticket, _) in &windows {
        book.mark_ended(*ticket);
    }
    assert!(!book.imports_into(3) && !book.import_chain_holds(3));
    assert!(book.cancel_tickets(0).is_empty(), "an ended window");
    assert!(book.end_import_chain(3).is_none());
}

/// A host region's bytes, scripted.
struct Pages {
    bytes: Vec<u8>,
    refuse: bool,
}

impl DeviceErrors for Pages {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        error
    }
}

impl HostRegions for Pages {
    type Grant = ();

    fn registrable(&self) -> Option<u64> {
        None
    }

    fn register(&mut self, (): ()) -> Result<HostRegionId, String> {
        Ok(HostRegionId(1))
    }

    fn device_addr(&self, _: usize, _: HostRegionId, _: u64) -> Option<DeviceAddr> {
        None
    }

    fn host_slice(
        &mut self,
        region: HostRegionId,
        range: std::ops::Range<u64>,
    ) -> Result<&mut [u8], String> {
        if self.refuse {
            return Err("busy: held".to_owned());
        }
        // region 1 is the first 8 KiB, region 2 the next
        let base = (region.0 as usize - 1) * 8192;
        self.bytes
            .get_mut(base + range.start as usize..base + range.end as usize)
            .ok_or_else(|| "a range past the region".to_owned())
    }

    fn unregister(&mut self, _: HostRegionId) -> Result<(), String> {
        Ok(())
    }
}

/// **The header goes through the device's host slices**: written across segments of two regions
/// (its part of a window only, at the window's own offset), read back the same, a write past the
/// spans refused, a window past the header writing nothing, and a slice the device refuses ending a
/// read short and failing a write.
///
/// **Mutation.** Write the window's part at the image's offset instead of the window's, or count a
/// refused slice as read: this fails.
#[test]
fn the_header_is_written_and_read_through_the_devices_slices() {
    let mut pages = Pages {
        bytes: vec![0; 16384],
        refuse: false,
    };
    let header: Vec<u8> = (0..64).collect();
    // segments: 40 bytes of region 1 at 100, then 24 of region 2 at 0
    let spans = [
        HostSpan {
            region: HostRegionId(1),
            offset: 100,
            bytes: 40,
        },
        HostSpan {
            region: HostRegionId(2),
            offset: 0,
            bytes: 24,
        },
    ];
    assert_eq!(
        write_header_window(&mut pages, &spans, &header, (0, 64)),
        Ok(64)
    );
    assert_eq!(&pages.bytes[100..140], &header[..40]);
    assert_eq!(&pages.bytes[8192..8216], &header[40..]);
    let mut back = [0_u8; 64];
    assert_eq!(read_regions(&mut pages, &spans, 0, &mut back), 64);
    assert_eq!(&back[..], &header[..]);
    // a window from offset 32: its spans begin at the image's 32, the header's 32.. lands at their start
    let mut fresh = Pages {
        bytes: vec![0; 16384],
        refuse: false,
    };
    let window = [HostSpan {
        region: HostRegionId(1),
        offset: 0,
        bytes: 4096,
    }];
    assert_eq!(
        write_header_window(&mut fresh, &window, &header, (32, 4096)),
        Ok(32)
    );
    assert_eq!(&fresh.bytes[..32], &header[32..]);
    assert_eq!(
        write_header_window(&mut fresh, &window, &header, (4096, 4096)),
        Ok(0)
    );
    // past the spans
    assert_eq!(
        write_regions(&mut fresh, &spans[..1], 0, &header),
        Err(HeaderIo::PastSpans)
    );
    // a refused slice
    pages.refuse = true;
    assert_eq!(read_regions(&mut pages, &spans, 0, &mut back), 0);
    assert_eq!(
        write_regions(&mut pages, &spans, 0, &header),
        Err(HeaderIo::Device("busy: held".to_owned()))
    );
    assert_eq!(
        crate::transfer::codec::part_spans(&spans, 30, 50),
        vec![
            HostSpan {
                region: HostRegionId(1),
                offset: 130,
                bytes: 10
            },
            HostSpan {
                region: HostRegionId(2),
                offset: 0,
                bytes: 10
            },
        ]
    );
}

/// **A host buffer is a stretch of a registered region only where it lies whole in one the card
/// may write**: its region and its offset there; a buffer that crosses a region's end, lies before
/// one, lies in none, holds no byte, or lies in a region a lost queue may still write is none.
///
/// **Mutations (run).** Compare the buffer's start alone (drop the end check), or answer a held
/// region: this fails.
#[test]
fn a_host_buffer_is_a_span_of_the_region_it_lies_whole_in() {
    let mut book = book();
    book.regions.insert(
        3,
        BookRegion {
            address: 0x10_0000,
            bytes: 0x4000,
        },
    );
    book.regions.insert(
        4,
        BookRegion {
            address: 0x20_0000,
            bytes: 0x1000,
        },
    );
    let span = |region, offset, bytes| {
        Some(HostSpan {
            region: HostRegionId(region),
            offset,
            bytes,
        })
    };
    assert_eq!(book.span_of(0x10_0000, 0x4000), span(3, 0, 0x4000));
    assert_eq!(book.span_of(0x10_1000, 0x2000), span(3, 0x1000, 0x2000));
    assert_eq!(book.span_of(0x20_0800, 0x800), span(4, 0x800, 0x800));
    assert_eq!(
        book.span_of(0x10_3000, 0x2000),
        None,
        "past the region's end"
    );
    assert_eq!(
        book.span_of(0x0F_F000, 0x2000),
        None,
        "from before the region"
    );
    assert_eq!(book.span_of(0x30_0000, 0x1000), None, "in no region");
    assert_eq!(book.span_of(0x10_0000, 0), None, "no byte");
    assert_eq!(
        book.span_of(u64::MAX - 8, 0x1000),
        None,
        "past the address space"
    );
    book.hold(&[3]);
    assert_eq!(
        book.span_of(0x10_1000, 0x2000),
        None,
        "a lost queue may still write it"
    );
    assert_eq!(book.span_of(0x20_0000, 0x1000), span(4, 0, 0x1000));
}
