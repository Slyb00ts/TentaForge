// =============================================================================
// File: progress_tests.rs
// Description: Scripted tests of the transfer engine's progress words (ADR-0069 step 3, slice 3a-3's card half): poll, cancel and collect over a scripted model and scripted cards, every move kind's landing and roll-back, an import chain's windows in order and its end, a seat export chain's end, the uncertain retirement's held regions and fence, and the records handed once.
// Example: cargo test -p tenta-pool-runtime transfer::progress_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::book::{Book, BookLimits, BookRefusal, ImportChain, Move, MoveKind, SeatChain};
use super::progress::*;
use crate::jobs::{JobProgress, JobState};
use std::collections::BTreeMap;
use tenta_device::plugin::Status;
use tenta_device::plugin::repr::{
    TRANSFER_DONE, TRANSFER_FAILED, TRANSFER_PENDING, TransferStateRepr,
};

const LIMITS: BookLimits = BookLimits {
    in_flight: 8,
    windows_a_seat: 4,
    alignment: 4096,
    segment_bytes: !(4096 - 1),
};

/// One scripted card: its jobs and what was asked of it.
#[derive(Default)]
pub(super) struct Card {
    pub(super) jobs: BTreeMap<u64, JobProgress>,
    /// What a retire answers, where it differs from the job (a state that did not land).
    pub(super) retired: BTreeMap<u64, JobProgress>,
    pub(super) advanced: usize,
    pub(super) cancelled: Vec<u64>,
    pub(super) abandoned: Vec<u64>,
    pub(super) lost: bool,
}

impl TransferCards for Card {
    fn advance(&mut self) {
        self.advanced += 1;
    }

    fn progress(&mut self, ticket: u64) -> Option<JobProgress> {
        self.jobs.get(&ticket).copied()
    }

    fn cancel(&mut self, ticket: u64) {
        self.cancelled.push(ticket);
    }

    fn retire(&mut self, ticket: u64) -> Option<JobProgress> {
        let job = self.jobs.remove(&ticket);
        self.retired.remove(&ticket).or(job)
    }

    fn abandon(&mut self, ticket: u64) {
        self.abandoned.push(ticket);
    }

    fn uncertain(&mut self) -> bool {
        self.lost
    }
}

/// A scripted model: its book, two cards, and every seat effect logged in order.
pub(super) struct Model {
    pub(super) book: Book<String>,
    pub(super) cards: Vec<Card>,
    pub(super) log: Vec<String>,
    pub(super) fenced: Option<String>,
    /// What the seat calls answer.
    pub(super) written: bool,
    pub(super) lands: bool,
    pub(super) empties: bool,
    /// The enqueue words' script ([`super::words_tests`]).
    pub(super) words: super::words_tests::Script,
}

impl Model {
    pub(super) fn new() -> Self {
        Self {
            book: Book::new(LIMITS),
            cards: vec![Card::default(), Card::default()],
            log: Vec::new(),
            fenced: None,
            written: true,
            lands: true,
            empties: true,
            words: super::words_tests::Script::default(),
        }
    }

    pub(super) fn job(&mut self, ticket: u64, state: JobState, bytes_moved: u64) {
        for card in &mut self.cards {
            card.jobs.insert(ticket, JobProgress { state, bytes_moved });
        }
    }

    fn push(&mut self, each: Move<String>) {
        self.book.moves.push(each);
    }
}

impl TransferModel for Model {
    type Miss = String;
    type Error = String;
    type Card = Card;

    fn book(&mut self) -> &mut Book<String> {
        &mut self.book
    }

    fn book_ref(&self) -> &Book<String> {
        &self.book
    }

    fn cards(&mut self) -> Vec<&mut Card> {
        self.cards.iter_mut().collect()
    }

    fn unknown_ticket(ticket: u64) -> String {
        format!("unknown-ticket {ticket}")
    }

    fn window_out_of_order(
        ticket: u64,
        slot: u32,
        offset: u64,
        first: Option<(u64, Option<u64>)>,
    ) -> String {
        format!("out-of-order {ticket} {slot} {offset} {first:?}")
    }

    fn copies_failed(ticket: u64) -> String {
        format!("copies-failed {ticket}")
    }

    fn not_landed(ticket: u64) -> String {
        format!("not-landed {ticket}")
    }

    fn fence(&mut self, cause: String) -> String {
        self.fenced = Some(cause.clone());
        format!("fenced: {cause}")
    }

    fn admit_unfenced(&self) -> Result<(), String> {
        self.fenced
            .as_ref()
            .map_or(Ok(()), |cause| Err(format!("fenced: {cause}")))
    }

    fn note_undone(&mut self, ticket: u64, _: MoveKind, missed: bool, state: &TransferStateRepr) {
        self.log.push(format!(
            "undone {ticket} missed={missed} code={}",
            state.code
        ));
    }

    fn note_chain_ended(&mut self, slot: u32, chain: &ImportChain) {
        self.log
            .push(format!("chain-ended {slot} windows={:?}", chain.windows));
    }

    fn mark_written(&mut self, slot: u32, positions: Option<u64>) {
        self.log.push(format!("written {slot} {positions:?}"));
    }

    fn give_import_seat_back(&mut self, slot: u32) {
        self.log.push(format!("give-back {slot}"));
    }

    fn note_imported(&mut self, slot: u32, positions: u64) {
        self.log.push(format!("imported {slot} {positions}"));
    }

    fn empty_seat(&mut self, slot: u32) -> bool {
        self.log.push(format!("empty {slot}"));
        self.empties
    }

    fn seat_image_written(&mut self, slot: u32, positions: u64) -> bool {
        self.log.push(format!("seat-written {slot} {positions}"));
        self.written
    }

    fn land_import_chain(&mut self, slot: u32, seat_image: bool, positions: u64) -> bool {
        self.log
            .push(format!("land {slot} seat_image={seat_image} {positions}"));
        self.lands
    }

    fn drop_import_chain(&mut self, slot: u32) {
        self.log.push(format!("drop-chain {slot}"));
    }

    fn hold_seat_for_export(&mut self, slot: u32, held: bool) {
        self.log.push(format!("hold {slot} {held}"));
    }
}

impl From<BookRefusal> for String {
    fn from(refusal: BookRefusal) -> Self {
        format!("{refusal:?}")
    }
}

fn of(
    ticket: u64,
    kind: MoveKind,
    (image, offset, window): (u64, u64, u64),
    positions: u64,
) -> Move<String> {
    Move::new(
        ticket,
        kind,
        (image, offset, window),
        (2, positions),
        vec![ticket * 10],
        0,
    )
}

fn chain(windows: Vec<u64>, seat_image: bool) -> ImportChain {
    ImportChain {
        seat_image,
        image_bytes: 8192,
        range: (64, 7),
        next: 8192,
        positions: 64,
        ranges: Vec::new(),
        windows,
    }
}

/// **A poll advances every card, folds their jobs and hands an import's record once**; an
/// unknown ticket is the backend's refusal; a card that failed beside a pending one cancels the
/// move on every card; nothing advances where no move is in flight.
///
/// **Mutation.** Skip the advance, hand the record at every poll, or leave the others feeding
/// beside a failed card: this fails.
#[test]
fn a_poll_advances_folds_and_hands_the_record_once() {
    let mut model = Model::new();
    advance(&mut model);
    assert_eq!(
        model.cards[0].advanced, 0,
        "nothing in flight advances nothing"
    );
    model.push(of(
        5,
        MoveKind::ImportPrefix { slot: 3 },
        (8192, 0, 8192),
        64,
    ));
    model.job(5, JobState::Pending, 100);
    let (state, record) = poll(&mut model, 5).unwrap();
    assert_eq!(
        (state.state, state.bytes_moved, record),
        (TRANSFER_PENDING, 200, None)
    );
    assert_eq!((model.cards[0].advanced, model.cards[1].advanced), (1, 1));
    // card 1 fails while card 0 still feeds: both are told to stop
    model.cards[1].jobs.insert(
        5,
        JobProgress {
            state: JobState::Failed,
            bytes_moved: 0,
        },
    );
    let (state, _) = poll(&mut model, 5).unwrap();
    assert_eq!(state.state, TRANSFER_PENDING);
    assert_eq!(
        (
            model.cards[0].cancelled.clone(),
            model.cards[1].cancelled.clone()
        ),
        (vec![5], vec![5])
    );
    model.cards[0].jobs.insert(
        5,
        JobProgress {
            state: JobState::Cancelled,
            bytes_moved: 100,
        },
    );
    let (state, record) = poll(&mut model, 5).unwrap();
    assert_eq!(
        (state.state, state.code),
        (TRANSFER_FAILED, Status::DEVICE_LOST.0)
    );
    assert_eq!(record.as_deref(), Some("copies-failed 5"));
    let (_, record) = poll(&mut model, 5).unwrap();
    assert_eq!(record, None, "once");
    assert_eq!(poll(&mut model, 99).unwrap_err(), "unknown-ticket 99");
}

/// **A collect answers each kind and retires every card's job**: a pending move is `BUSY` with
/// the book's sentence and nothing retired; a done export lands; a done prefix import stands the
/// seat at its positions; an import whose state did not land on a card (retire answers it not
/// done) gives the seat back and names it not landed... failed copies instead where it was undone;
/// the move leaves the book.
///
/// **Mutation.** Ignore a card's retire, or skip the give-back of a failed import: this fails.
#[test]
fn a_collect_retires_every_card_and_answers_each_kind() {
    let mut model = Model::new();
    model.push(of(
        1,
        MoveKind::ExportPrefix { handle: 9 },
        (8192, 0, 8192),
        0,
    ));
    model.job(1, JobState::Pending, 0);
    assert_eq!(
        collect(&mut model, 1).unwrap_err(),
        "Busy(\"transfer 1 is still moving; poll it until it is done\")"
    );
    model.job(1, JobState::Done, 4096);
    let (answer, record) = collect(&mut model, 1).unwrap();
    assert_eq!((answer.landed, answer.length, record), (1, 8192, None));
    assert!(model.book.moves.is_empty() && model.cards[0].jobs.is_empty());
    // a done prefix import
    model.push(of(
        2,
        MoveKind::ImportPrefix { slot: 3 },
        (8192, 0, 8192),
        64,
    ));
    model.job(2, JobState::Done, 4096);
    let (answer, _) = collect(&mut model, 2).unwrap();
    assert_eq!((answer.landed, answer.positions), (1, 64));
    assert_eq!(model.log, vec!["written 3 Some(64)"]);
    // done, but card 1's state did not land at its retire: given back, named not landed
    model.log.clear();
    model.push(of(
        3,
        MoveKind::ImportPrefix { slot: 4 },
        (8192, 0, 8192),
        64,
    ));
    model.job(3, JobState::Done, 4096);
    model.cards[1].retired.insert(
        3,
        JobProgress {
            state: JobState::Failed,
            bytes_moved: 4096,
        },
    );
    let (answer, record) = collect(&mut model, 3).unwrap();
    assert_eq!(
        (answer.landed, record.as_deref()),
        (0, Some("not-landed 3"))
    );
    assert_eq!(model.log, vec!["give-back 4"]);
    // undone: named, given back, the failed copies recorded
    model.log.clear();
    model.push(of(
        4,
        MoveKind::ImportPrefix { slot: 5 },
        (8192, 0, 8192),
        64,
    ));
    model.job(4, JobState::Failed, 0);
    let (answer, record) = collect(&mut model, 4).unwrap();
    assert_eq!(
        (answer.landed, record.as_deref()),
        (0, Some("copies-failed 4"))
    );
    assert_eq!(
        model.log,
        vec![
            format!("undone 4 missed=false code={}", Status::DEVICE_LOST.0),
            "give-back 5".to_owned()
        ]
    );
}

/// **A seat image lands only where every card stands at it**: written answers the positions;
/// not written empties the seat; a seat that cannot be emptied fences the model by name.
#[test]
fn a_seat_image_lands_where_written_and_fences_where_it_cannot_go_back() {
    let mut model = Model::new();
    model.push(of(1, MoveKind::ImportSeat { slot: 2 }, (8192, 0, 8192), 96));
    model.job(1, JobState::Done, 8192);
    let (answer, _) = collect(&mut model, 1).unwrap();
    assert_eq!((answer.landed, answer.positions), (1, 96));
    assert_eq!(model.log, vec!["seat-written 2 96", "imported 2 96"]);
    model.log.clear();
    model.written = false;
    model.push(of(2, MoveKind::ImportSeat { slot: 2 }, (8192, 0, 8192), 96));
    model.job(2, JobState::Done, 8192);
    let (answer, record) = collect(&mut model, 2).unwrap();
    assert_eq!(
        (answer.landed, record.as_deref()),
        (0, Some("not-landed 2"))
    );
    assert_eq!(model.log, vec!["seat-written 2 96", "empty 2"]);
    model.empties = false;
    model.push(of(3, MoveKind::ImportSeat { slot: 2 }, (8192, 0, 8192), 96));
    model.job(3, JobState::Done, 8192);
    assert_eq!(
        collect(&mut model, 3).unwrap_err(),
        "fenced: a seat image's seat 2 could not be given back"
    );
    assert!(model.fenced.is_some());
    // an undone seat import never asks whether it was written
    model.log.clear();
    model.fenced = None;
    model.empties = true;
    model.push(of(4, MoveKind::ImportSeat { slot: 6 }, (8192, 0, 8192), 96));
    model.job(4, JobState::Cancelled, 0);
    collect(&mut model, 4).unwrap();
    assert!(
        !model
            .log
            .iter()
            .any(|line| line.starts_with("seat-written"))
    );
}

/// **A queue lost uncertainly fences at the collect and holds what the move named** (the step 3
/// note's uncertain-retirement test over scripted cards): the regions held for good, no job retired,
/// the model fenced by name; a miss is collected as a miss.
///
/// **Mutation.** Retire the jobs first, or hold nothing: this fails.
#[test]
fn an_uncertain_queue_fences_the_collect_and_holds_the_regions() {
    let mut model = Model::new();
    let region = model.book.add_region(0x7000_0000, 8192);
    let mut each = of(1, MoveKind::ImportPrefix { slot: 3 }, (8192, 0, 8192), 64);
    each.regions = vec![region];
    model.push(each);
    model.job(1, JobState::Failed, 0);
    model.cards[1].lost = true;
    let refusal = collect(&mut model, 1).unwrap_err();
    assert!(
        refusal.starts_with("fenced: transfer 1's copy queue was lost"),
        "{refusal}"
    );
    assert!(model.book.held.contains(&region));
    assert!(model.cards[0].jobs.contains_key(&1), "nothing retired");
    assert!(model.book.admit_unregister(region).is_err());
    // abandon over a lost queue holds the regions too
    model.fenced = None;
    abandon_and_hold(&mut model, 7, 1, &[77]);
    assert_eq!(
        (
            model.cards[0].abandoned.clone(),
            model.cards[1].abandoned.clone()
        ),
        (vec![7], vec![])
    );
    assert!(model.book.held.contains(&77));
}

/// **An import chain collects its windows in order and lands at the last**: an out-of-order
/// collect is the backend's refusal with the first window's ticket and offset; a middle window
/// answers landed with no positions; the last lands the chain on every card; a window that did not
/// land ends the chain (its other windows abandoned on every card and ended, the chain dropped and
/// named, the seat given back empty); a chain that cannot land gives the seat back.
///
/// **Mutation.** Collect any window, land at a middle window, or end the chain without abandoning
/// its windows: this fails.
#[test]
fn an_import_chain_collects_in_order_lands_at_the_last_and_ends_whole() {
    let mut model = Model::new();
    let window = |ticket, offset| {
        let mut each = of(
            ticket,
            MoveKind::ImportPrefix { slot: 3 },
            (8192, offset, 4096),
            64,
        );
        each.chained = true;
        each
    };
    model.push(window(1, 0));
    model.push(window(2, 4096));
    model.book.imports.insert(3, chain(vec![1, 2], false));
    model.job(1, JobState::Done, 4096);
    model.job(2, JobState::Done, 4096);
    assert_eq!(
        collect(&mut model, 2).unwrap_err(),
        "out-of-order 2 3 4096 Some((1, Some(0)))"
    );
    let (answer, _) = collect(&mut model, 1).unwrap();
    assert_eq!((answer.landed, answer.positions), (1, 0));
    assert!(model.log.is_empty());
    let (answer, _) = collect(&mut model, 2).unwrap();
    assert_eq!((answer.landed, answer.positions), (1, 64));
    assert_eq!(
        model.log,
        vec!["land 3 seat_image=false 64", "written 3 Some(64)"]
    );
    assert!(!model.book.import_chain_holds(3));
    // a failed first window ends the chain: the second abandoned on every card and ended
    model.log.clear();
    model.push(window(5, 0));
    model.push(window(6, 4096));
    model.book.imports.insert(3, chain(vec![5, 6], false));
    model.job(5, JobState::Failed, 0);
    model.job(6, JobState::Pending, 0);
    let (answer, record) = collect(&mut model, 5).unwrap();
    assert_eq!(
        (answer.landed, record.as_deref()),
        (0, Some("copies-failed 5"))
    );
    assert_eq!(
        (
            model.cards[0].abandoned.clone(),
            model.cards[1].abandoned.clone()
        ),
        (vec![6], vec![6])
    );
    assert!(model.book.moves[0].ended && !model.book.import_chain_holds(3));
    assert_eq!(
        &model.log[1..],
        [
            "drop-chain 3",
            "chain-ended 3 windows=[6]",
            "give-back 3",
            "written 3 Some(0)"
        ]
    );
    // the ended window answers cancelled and rolls nothing back
    model.log.clear();
    let (answer, record) = collect(&mut model, 6).unwrap();
    assert_eq!((answer.landed, record), (0, None));
    assert!(model.log.iter().all(|line| line.starts_with("undone")));
    // a seat image chain that cannot land gives the seat back
    model.log.clear();
    model.lands = false;
    let mut last = of(8, MoveKind::ImportSeat { slot: 4 }, (8192, 0, 8192), 64);
    last.chained = true;
    model.push(last);
    model.book.imports.insert(4, chain(vec![8], true));
    model.job(8, JobState::Done, 8192);
    let (answer, _) = collect(&mut model, 8).unwrap();
    assert_eq!(answer.landed, 0);
    assert_eq!(
        model.log,
        vec![
            "land 4 seat_image=true 64",
            "give-back 4",
            "written 4 Some(0)"
        ]
    );
}

/// **A cancel of a chained window stops every window of its chain on every card**; any other move
/// itself; a miss nothing.
#[test]
fn a_cancel_stops_the_whole_chain_on_every_card() {
    let mut model = Model::new();
    for (ticket, offset) in [(1, 0), (2, 4096)] {
        let mut each = of(
            ticket,
            MoveKind::ImportPrefix { slot: 3 },
            (8192, offset, 4096),
            64,
        );
        each.chained = true;
        model.push(each);
    }
    model.book.imports.insert(3, chain(vec![1, 2], false));
    cancel(&mut model, 2).unwrap();
    assert_eq!(model.cards[1].cancelled, vec![1, 2]);
    let mut missed = of(3, MoveKind::ImportPrefix { slot: 5 }, (8192, 0, 8192), 64);
    missed.missed = true;
    model.push(missed);
    cancel(&mut model, 3).unwrap();
    assert_eq!(
        model.cards[0].cancelled,
        vec![1, 2],
        "a miss cancels nothing"
    );
    assert_eq!(cancel(&mut model, 9).unwrap_err(), "unknown-ticket 9");
}

/// **A seat export chain ends at its last window's collect, or a failed one's**, letting every
/// card's hold go; a middle window keeps it.
#[test]
fn a_seat_export_chain_ends_at_its_last_or_failed_window() {
    let mut model = Model::new();
    model.book.chains.insert(
        2,
        SeatChain {
            image_bytes: 8192,
            start: 0,
            len: 64,
            next: 4096,
        },
    );
    model.push(of(1, MoveKind::ExportSeat { slot: 2 }, (8192, 0, 4096), 0));
    model.job(1, JobState::Done, 4096);
    collect(&mut model, 1).unwrap();
    assert!(
        model.book.chains_seat(2) && model.log.is_empty(),
        "a middle window keeps it"
    );
    model.push(of(
        2,
        MoveKind::ExportSeat { slot: 2 },
        (8192, 4096, 4096),
        0,
    ));
    model.job(2, JobState::Done, 4096);
    let (answer, _) = collect(&mut model, 2).unwrap();
    assert_eq!(answer.landed, 1);
    assert!(!model.book.chains_seat(2));
    assert_eq!(model.log, vec!["hold 2 false"]);
    // a missed import's state: INVALID with nothing read
    let mut missed = of(3, MoveKind::ImportPrefix { slot: 1 }, (8192, 0, 8192), 64);
    missed.missed = true;
    missed.miss = Some("header".to_owned());
    model.push(missed);
    let at = model.book.move_at(3).unwrap();
    assert_eq!(
        move_state(&mut model, at),
        TransferStateRepr::of(TRANSFER_FAILED, Status::INVALID.0, 0)
    );
    let (_, record) = collect(&mut model, 3).unwrap();
    assert_eq!(record.as_deref(), Some("header"));
    let _ = TRANSFER_DONE;
}
