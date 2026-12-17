// =============================================================================
// File: tickets_tests.rs
// Description: Host tests of the shared ticket book (ADR-0069 step 5), moved with it from AMD's `plugin::async_step`: the book's admission of plain and chained tickets, a step in flight polled and collected once, a settled and a failed step answering as the synchronous word, an abandoned ticket completing its pass, and the chained rounds' admission by seat, their collect in order, a no-token source's row, a failed round failing the one behind and a settled round chained behind by its staged picks; and the accessors NVIDIA's adoption reads (an unloaded executable's tickets retired, a pass the device's until it is staged, the live rounds counted).
// Example: cargo test -p tenta-pool-runtime tickets
// =============================================================================

use crate::tickets::*;
use std::io;
use std::time::Duration;
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr};
use tenta_device::plugin::status::Status;

/// AMD's limits: one plain step, two chained rounds.
const LIMITS: TicketLimits = TicketLimits {
    plain: 1,
    chained: 2,
};

/// **A backend's refusals, as a test speaks them**: the book's own, a device fault and an argument refusal.
#[derive(Debug)]
enum Refused {
    Book(TicketRefusal),
    Device(String),
    Window,
}

/// The test's backend.
#[derive(Debug)]
struct Test;

impl TicketErrors for Test {
    type Refusal = Refused;

    fn refusal(refusal: TicketRefusal) -> Refused {
        match refusal {
            TicketRefusal::BehindAFailedRound => Refused::Device(refusal.to_string()),
            other => Refused::Book(other),
        }
    }

    fn status(refusal: &Refused) -> Status {
        match refusal {
            Refused::Book(TicketRefusal::InFlight(_)) => Status::BUSY,
            Refused::Book(TicketRefusal::Malformed(_)) | Refused::Window => Status::INVALID,
            Refused::Book(TicketRefusal::RecordCount) => Status::INVALID,
            Refused::Book(TicketRefusal::BehindAFailedRound) | Refused::Device(_) => {
                Status::DEVICE_LOST
            }
        }
    }
}

/// A pass on a fake card: whether it has completed, and the rows it answers.
#[derive(Debug)]
struct FakePass {
    done: bool,
    fails: bool,
    value: f32,
}

fn complete(pass: FakePass, rows: &mut [&mut [f32]]) -> io::Result<Duration> {
    if pass.fails {
        return Err(io::Error::other("a queue fault"));
    }
    for (index, row) in rows.iter_mut().enumerate() {
        row.fill(pass.value + index as f32);
    }
    Ok(Duration::from_millis(3))
}

fn device(error: &io::Error) -> Refused {
    Refused::Device(error.to_string())
}

fn slot_with(pass: FakePass) -> FlightSlot<FakePass, Test> {
    let mut slot = FlightSlot::default();
    slot.start(
        (5, 1),
        vec![(0, 11, 4), (1, 12, 9)],
        vec![0, 1],
        3,
        Ok(pass),
    );
    slot
}

/// **The book**: a number live on its executable is `INVALID`, a second ticket of one
/// executable past [`MAX_IN_FLIGHT`] is `BUSY` and another executable's is not, an unknown or
/// retired ticket polls `INVALID`, and a ticket whose model is gone polls failed.
///
/// **Mutation caught:** counting tickets across executables, or answering a released model's
/// ticket pending.
#[test]
fn the_book_admits_one_ticket_an_executable_and_refuses_reuse() {
    let mut book = TicketBook::<Test, Vec<f32>>::new(LIMITS);
    book.admit((5, 1)).expect("a fresh ticket");
    book.insert((5, 1), TicketAnswer::OnModel(40));
    assert_eq!(book.admit((5, 1)), Err(Status::INVALID), "a live number");
    assert_eq!(book.admit((5, 2)), Err(Status::BUSY), "past max_in_flight");
    book.admit((6, 1)).expect("another executable's ticket");
    assert_eq!(book.poll((5, 9), |_| None), Err(Status::INVALID), "unknown");
    assert_eq!(
        book.poll((5, 1), |raw| (raw == 40).then_some(StepPoll::Pending)),
        Ok(StepPoll::Pending)
    );
    assert_eq!(
        book.poll((5, 1), |_| None),
        Ok(StepPoll::Failed(RELEASED_MODEL)),
        "a ticket live when its model was released fails, never hangs"
    );
    assert!(book.remove((5, 1)).is_some());
    assert_eq!(
        book.poll((5, 1), |_| None),
        Err(Status::INVALID),
        "collected"
    );
    book.admit((5, 2)).expect("room again after the collect");
    book.insert(
        (7, 3),
        TicketAnswer::Failed(Refused::Device("a card fault".to_owned())),
    );
    assert_eq!(
        book.poll((7, 3), |_| None),
        Ok(StepPoll::Failed(Status::DEVICE_LOST))
    );
    book.insert((8, 3), TicketAnswer::Staged(vec![0.0; 3]));
    assert_eq!(book.poll((8, 3), |_| None), Ok(StepPoll::Done));
}

/// **The slot**: a second ticket is `BUSY`; a pass still running polls pending and done once
/// the card says so; a collect with the wrong destinations is refused and the ticket stays live;
/// the right one answers every row and presence byte and retires it; a key the slot does not
/// hold is refused.
///
/// **Mutation caught:** retiring the ticket before the destinations are admitted, or leaving
/// the slot live after a collect.
#[test]
fn a_step_in_flight_is_polled_then_collected_once() {
    let mut slot = slot_with(FakePass {
        done: false,
        fails: false,
        value: 2.0,
    });
    let Err(Refused::Book(second)) = slot.admit() else {
        panic!("a second ticket is refused by the book");
    };
    assert!(matches!(second, TicketRefusal::InFlight(_)));
    // the wait is named as the refusal contract names it, for the backend's record
    assert_eq!(second.waits_on(), Some(crate::tickets::STEP_IN_FLIGHT));
    assert_eq!(TicketRefusal::InFlight("settling").waits_on(), None);
    assert_eq!(TicketRefusal::Malformed("").waits_on(), None);
    assert_eq!(
        Test::status(&Refused::Book(TicketRefusal::InFlight(""))),
        Status::BUSY,
        "a second enqueue is retryable"
    );
    assert_eq!(
        slot.poll((5, 1), |pass| Ok(pass.done), device),
        Some(StepPoll::Pending)
    );
    assert_eq!(
        slot.poll((5, 1), |_| Ok(true), device),
        Some(StepPoll::Done)
    );
    assert_eq!(slot.poll((5, 2), |_| Ok(true), device), None, "another key");
    let mut short = vec![0.0_f32; 2];
    let mut few: Vec<&mut [f32]> = vec![short.as_mut_slice()];
    assert!(
        slot.collect((5, 1), &mut few, &mut [0], complete, device)
            .is_err()
    );
    assert!(slot.is_live(), "a refused collect leaves the ticket live");
    assert!(
        slot.collect((5, 2), &mut [], &mut [], complete, device)
            .is_err(),
        "a key this model does not hold"
    );
    let mut rows = vec![vec![0.0_f32; 3]; 2];
    let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    let mut presence = [0_u8; 2];
    let collected = slot
        .collect((5, 1), &mut views, &mut presence, complete, device)
        .expect("collected");
    assert_eq!(collected.seats, vec![0, 1]);
    assert_eq!(collected.steps, vec![(0, 11, 4), (1, 12, 9)]);
    assert_eq!(rows, vec![vec![2.0; 3], vec![3.0; 3]]);
    assert_eq!(presence, [1, 1]);
    assert!(!slot.is_live());
    slot.admit().expect("a new ticket after the collect");
}

/// **A step completed early** (another word needed the engine) answers the same rows from the
/// staging; a pass that fails on the card polls failed with the device's status and collects as
/// that refusal, retiring the ticket; a pass refused at its submission does too.
///
/// **Mutation caught:** staging rows in another order, or a failed collect leaving the slot live.
#[test]
fn a_settled_step_and_a_failed_one_answer_as_the_synchronous_word() {
    let mut slot = slot_with(FakePass {
        done: false,
        fails: false,
        value: 7.0,
    });
    slot.settle(complete, device);
    assert_eq!(
        slot.poll((5, 1), |_| Ok(false), device),
        Some(StepPoll::Done),
        "staged rows are done whatever the card says"
    );
    let mut rows = vec![vec![0.0_f32; 3]; 2];
    let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    let mut presence = [0_u8; 2];
    slot.collect(
        (5, 1),
        &mut views,
        &mut presence,
        |_, _| unreachable!(),
        device,
    )
    .expect("the staged rows");
    assert_eq!(rows, vec![vec![7.0; 3], vec![8.0; 3]]);

    let mut slot = slot_with(FakePass {
        done: true,
        fails: true,
        value: 0.0,
    });
    slot.settle(complete, device);
    assert_eq!(
        slot.poll((5, 1), |_| Ok(true), device),
        Some(StepPoll::Failed(Status::DEVICE_LOST))
    );
    let mut rows = vec![vec![0.0_f32; 3]; 2];
    let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    let refused = slot
        .collect((5, 1), &mut views, &mut [0, 0], complete, device)
        .expect_err("the device's refusal");
    assert_eq!(Test::status(&refused), Status::DEVICE_LOST);
    assert!(!slot.is_live(), "a failed ticket is retired by its collect");

    let mut slot: FlightSlot<FakePass, Test> = FlightSlot::default();
    slot.start((5, 4), vec![(0, 1, 0)], vec![0], 3, Err(Refused::Window));
    assert_eq!(
        slot.poll((5, 4), |_| Ok(true), device),
        Some(StepPoll::Failed(Status::INVALID))
    );
    let mut row = vec![0.0_f32; 3];
    assert!(
        slot.collect(
            (5, 4),
            &mut [row.as_mut_slice()],
            &mut [0],
            complete,
            device
        )
        .is_err()
    );
    assert!(!slot.is_live());
}

/// **A ticket abandoned with its pass on the card** (a close, or a collect refused before the
/// model was reached) waits for the pass first and then frees the slot; another key leaves it.
///
/// **Mutation caught:** freeing the slot without completing the pass.
#[test]
fn an_abandoned_ticket_completes_its_pass_then_goes() {
    let mut slot = slot_with(FakePass {
        done: false,
        fails: false,
        value: 1.0,
    });
    let mut waited = false;
    slot.abandon((5, 9), |_, _| {
        waited = true;
        Ok(Duration::ZERO)
    });
    assert!(slot.is_live() && !waited, "another key leaves it");
    slot.abandon((5, 1), |_, _| {
        waited = true;
        Ok(Duration::ZERO)
    });
    assert!(waited, "the pass on the card is waited for");
    assert!(!slot.is_live());
}

// ---- ABI 44 group 41: the chained greedy book (T7) ------------------------------------------

/// A record of a pick of `token`.
fn pick(token: u32) -> GreedyPickRepr {
    GreedyPickRepr {
        token,
        candidates: 1,
        value: 1.0_f32.to_bits(),
        reserved: 0,
    }
}

fn given(slot: u32, token: u32, position: u64) -> ChainedAsk {
    ChainedAsk {
        slot,
        token,
        position,
        previous: false,
        sampled: false,
    }
}

fn previous(slot: u32, position: u64) -> ChainedAsk {
    ChainedAsk {
        slot,
        token: 0,
        position,
        previous: true,
        sampled: false,
    }
}

fn seat(slot: u32) -> Result<usize, Refused> {
    if slot < 8 {
        Ok(slot as usize)
    } else {
        Err(Refused::Book(TicketRefusal::Malformed(
            "a slot outside the seats",
        )))
    }
}

/// A pass on a fake card: the records it answers, or a fault.
#[derive(Debug)]
struct FakeRound {
    records: Vec<ChainedPick>,
    fails: bool,
}

fn round(tokens: &[u32]) -> FakeRound {
    FakeRound {
        records: tokens
            .iter()
            .map(|&token| ChainedPick::Greedy(pick(token)))
            .collect(),
        fails: false,
    }
}

fn finish(pass: FakeRound) -> io::Result<(Vec<ChainedPick>, Duration)> {
    if pass.fails {
        return Err(io::Error::other("a queue fault"));
    }
    Ok((pass.records, Duration::from_millis(2)))
}

/// A book holding a first round on seats 0 and 1 at positions 4 and 9.
fn first_round(tokens: &[u32]) -> ChainedRounds<FakeRound, Test> {
    let mut book = ChainedRounds::new(LIMITS.chained);
    let steps = book
        .plan(&[given(0, 11, 4), given(1, 12, 9)], seat)
        .expect("a first round");
    book.start((5, 1), ChainedWord::Greedy, steps, Ok(round(tokens)));
    book
}

/// **The ticket book's chained admission**: a live number is `INVALID`, a ticket beside a live
/// ticket of another word is `BUSY`, a third chained ticket is `BUSY`, another executable's is not;
/// group 35's admission is `BUSY` beside a chained ticket and the poll reaches its model.
///
/// **Mutation caught:** counting the chained tickets as plain ones, or admitting a third.
#[test]
fn the_book_admits_two_chained_tickets_and_nothing_beside_them() {
    let mut book = TicketBook::<Test, Vec<f32>>::new(LIMITS);
    book.admit_chained((5, 1)).expect("a first chained ticket");
    book.insert((5, 1), TicketAnswer::Chained(40));
    assert_eq!(
        book.admit_chained((5, 1)),
        Err(Status::INVALID),
        "a live number"
    );
    book.admit_chained((5, 2)).expect("a second chained ticket");
    book.insert((5, 2), TicketAnswer::Chained(40));
    assert_eq!(book.admit_chained((5, 3)), Err(Status::BUSY), "a third");
    assert_eq!(
        book.admit((5, 4)),
        Err(Status::BUSY),
        "a plain ticket beside them"
    );
    book.admit_chained((6, 1)).expect("another executable's");
    assert_eq!(
        book.poll((5, 2), |raw| (raw == 40).then_some(StepPoll::Pending)),
        Ok(StepPoll::Pending)
    );
    let mut plain = TicketBook::<Test, Vec<f32>>::new(LIMITS);
    plain.insert((5, 1), TicketAnswer::OnModel(40));
    assert_eq!(
        plain.admit_chained((5, 2)),
        Err(Status::BUSY),
        "a chained ticket beside a plain one"
    );
}

/// **The round's admission** (ADR-0013 amendment of 2026-11-06): `PREVIOUS_PICK` with no live
/// round of its seat is `INVALID` (`chained-no-previous`), at another position than its seat's
/// reach or with a token is `INVALID`, a `GIVEN` step on a seat a live round holds is `BUSY`, a
/// seat named twice is `INVALID`, a third round is `BUSY`; a second round resolves its sources by
/// seat whatever the order of its rows, and drops rows.
///
/// **Mutation caught:** resolving a source by the row's place in the call rather than by seat,
/// or checking a chained position against the step's own position.
#[test]
fn a_chained_round_is_admitted_by_seat_against_the_round_before_it() {
    let empty: ChainedRounds<FakeRound, Test> = ChainedRounds::new(LIMITS.chained);
    let refused = empty
        .plan(&[previous(0, 4)], seat)
        .expect_err("no round live");
    assert_eq!(Test::status(&refused), Status::INVALID);
    assert!(format!("{refused:?}").contains("chained-no-previous"));
    let twice = empty
        .plan(&[given(0, 1, 4), given(0, 2, 5)], seat)
        .expect_err("one seat twice");
    assert_eq!(Test::status(&twice), Status::INVALID);
    let mut book = first_round(&[21, 22]);
    // the reverse order, one row dropped: the sources follow the seats
    let steps = book
        .plan(&[previous(1, 10), previous(0, 5)], seat)
        .expect("a second round");
    assert_eq!(
        steps[0].source,
        Some(1),
        "seat 1 reads row 1 of the round before"
    );
    assert_eq!(steps[1].source, Some(0), "seat 0 reads row 0");
    assert_eq!((steps[0].reach, steps[1].reach), (11, 6));
    let only = book.plan(&[previous(1, 10)], seat).expect("a row dropped");
    assert_eq!(only[0].source, Some(1));
    for (asks, why, status) in [
        (
            vec![previous(0, 4)],
            "not at the seat's reach",
            Status::INVALID,
        ),
        (
            vec![ChainedAsk {
                token: 3,
                ..previous(0, 5)
            }],
            "a token beside a previous pick",
            Status::INVALID,
        ),
        (
            vec![previous(2, 0)],
            "a seat no round holds",
            Status::INVALID,
        ),
        (
            vec![given(0, 7, 5)],
            "a given token on a held seat",
            Status::BUSY,
        ),
    ] {
        let refusal = book.plan(&asks, seat).expect_err(why);
        assert_eq!(Test::status(&refusal), status, "{why}");
        // every `BUSY` of a chained plan is a wait on a chained round, by the contract's name
        if let (Status::BUSY, Refused::Book(refusal)) = (status, &refusal) {
            assert_eq!(
                refusal.waits_on(),
                Some(crate::tickets::CHAINED_ROUND_IN_FLIGHT),
                "{why}"
            );
        }
    }
    book.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[31, 32])));
    let third = book
        .plan(&[given(3, 1, 0)], seat)
        .expect_err("a third round");
    assert_eq!(Test::status(&third), Status::BUSY);
    assert!(matches!(
        third,
        Refused::Book(refusal) if refusal.waits_on() == Some(crate::tickets::CHAINED_ROUND_IN_FLIGHT)
    ));
}

/// **The collect**: only the oldest round, one record a step (a refusal of either leaves it
/// live), the records in step order, then the round behind it; a row behind a pick that was no
/// token answers the no-token record and every other row its own pick.
///
/// **Mutation caught:** rewriting every row of a round with a no-token source, or rewriting a
/// `GIVEN` row of a seat whose previous pick was no token.
#[test]
fn a_no_token_source_answers_its_row_alone_and_the_rounds_collect_in_order() {
    let mut book = first_round(&[GreedyPickRepr::NONE_TOKEN, 22]);
    let steps = book
        .plan(&[previous(0, 5), previous(1, 10)], seat)
        .expect("a second round");
    book.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[41, 42])));
    let mut two = [GreedyPickRepr::default(); 2];
    let not_oldest = book
        .collect(
            (5, 2),
            ChainedWord::Greedy,
            &mut two,
            &mut [],
            finish,
            |error| Refused::Device(error.to_string()),
        )
        .expect_err("the oldest first");
    assert_eq!(Test::status(&not_oldest), Status::INVALID);
    let mut one = [GreedyPickRepr::default(); 1];
    assert!(
        book.collect(
            (5, 1),
            ChainedWord::Greedy,
            &mut one,
            &mut [],
            finish,
            |error| { Refused::Device(error.to_string()) }
        )
        .is_err(),
        "one record a step"
    );
    assert!(
        book.holds((5, 1)),
        "a refused collect leaves the round live"
    );
    let first = book
        .collect(
            (5, 1),
            ChainedWord::Greedy,
            &mut two,
            &mut [],
            finish,
            |error| Refused::Device(error.to_string()),
        )
        .expect("the first round");
    assert_eq!(first.steps.len(), 2);
    assert_eq!(
        two[0].token,
        GreedyPickRepr::NONE_TOKEN,
        "the first round's own pick"
    );
    assert_eq!(two[1].token, 22);
    let second = book
        .collect(
            (5, 2),
            ChainedWord::Greedy,
            &mut two,
            &mut [],
            finish,
            |error| Refused::Device(error.to_string()),
        )
        .expect("the second round answers OK");
    assert_eq!(second.steps.len(), 2);
    assert_eq!(
        ChainedPick::Greedy(two[0]),
        no_token_record(false),
        "the row behind the no-token pick"
    );
    assert_eq!(two[0].candidates, 0);
    assert_eq!(f32::from_bits(two[0].value), f32::NEG_INFINITY);
    assert_eq!(two[1], pick(42), "the other row keeps its own pick");
    assert!(!book.is_live());
    // a GIVEN row of a seat whose last pick was no token is its own
    let mut book = first_round(&[GreedyPickRepr::NONE_TOKEN, 22]);
    let mut answered = [GreedyPickRepr::default(); 2];
    book.collect(
        (5, 1),
        ChainedWord::Greedy,
        &mut answered,
        &mut [],
        finish,
        |error| Refused::Device(error.to_string()),
    )
    .expect("collected");
    let steps = book.plan(&[given(0, 9, 5)], seat).expect("a given round");
    book.start((5, 3), ChainedWord::Greedy, steps, Ok(round(&[51])));
    let mut lone = [GreedyPickRepr::default(); 1];
    book.collect(
        (5, 3),
        ChainedWord::Greedy,
        &mut lone,
        &mut [],
        finish,
        |error| Refused::Device(error.to_string()),
    )
    .expect("collected");
    assert_eq!(lone[0], pick(51));
}

/// **A failed first round fails the second with it**, a staged round answers the same records,
/// the poll answers a round by its place in the flight, and an abandoned round waits for every
/// pass on the card before it goes.
///
/// **Mutation caught:** answering the round behind a failed one from its own pass, or freeing an
/// abandoned round without completing the passes.
#[test]
fn a_failed_round_fails_the_one_behind_and_a_settled_one_answers_its_records() {
    let device = |error: &io::Error| Refused::Device(error.to_string());
    let mut book: ChainedRounds<FakeRound, Test> = ChainedRounds::new(LIMITS.chained);
    let steps = book.plan(&[given(0, 1, 4)], seat).expect("a round");
    book.start(
        (5, 1),
        ChainedWord::Greedy,
        steps,
        Ok(FakeRound {
            records: Vec::new(),
            fails: true,
        }),
    );
    let steps = book.plan(&[previous(0, 5)], seat).expect("behind it");
    book.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[7])));
    assert_eq!(
        book.poll((5, 2), |at| Ok(at == 1), device),
        Some(StepPoll::Done),
        "the poll names the round's place"
    );
    let mut one = [GreedyPickRepr::default(); 1];
    let failed = book
        .collect(
            (5, 1),
            ChainedWord::Greedy,
            &mut one,
            &mut [],
            finish,
            device,
        )
        .expect_err("the device's refusal");
    assert_eq!(Test::status(&failed), Status::DEVICE_LOST);
    assert_eq!(book.on_device(), 0, "the round behind is answered failed");
    let behind = book
        .collect(
            (5, 2),
            ChainedWord::Greedy,
            &mut one,
            &mut [],
            finish,
            device,
        )
        .expect_err("fails with the first");
    assert_eq!(Test::status(&behind), Status::DEVICE_LOST);
    assert!(
        matches!(&behind, Refused::Device(text) if text == "the chained round ahead of this one failed"),
        "AMD's text: {behind:?}"
    );
    // settled early: the staged records answer
    let mut book = first_round(&[3, 4]);
    book.settle(finish, device);
    assert!(!book.all_on_device());
    assert_eq!(
        book.poll((5, 1), |_| Ok(false), device),
        Some(StepPoll::Done)
    );
    let mut two = [GreedyPickRepr::default(); 2];
    book.collect(
        (5, 1),
        ChainedWord::Greedy,
        &mut two,
        &mut [],
        |_| unreachable!(),
        device,
    )
    .expect("staged");
    assert_eq!(two, [pick(3), pick(4)]);
    // abandoned: every pass on the card completes first
    let mut book = first_round(&[3, 4]);
    let mut completed = 0;
    let seats = book.abandon((5, 9), |pass| {
        completed += 1;
        finish(pass)
    });
    assert!(seats.is_empty() && completed == 0, "another key leaves it");
    let seats = book.abandon((5, 1), |pass| {
        completed += 1;
        finish(pass)
    });
    assert_eq!((seats, completed), (vec![0, 1], 1));
    assert!(!book.is_live());
}

/// **A round another word completed into staging is chained behind by its staged picks** (the
/// first card run's `BUSY`: a test that stepped the model unchained between two chained
/// enqueues): once any word settles the book, its rounds are staged, not on the card, so a round
/// behind them reads their picks from the staging as its given tokens (`staged_pick`, bit for
/// bit the `GIVEN` step of that pick), and a staged pick that is no token is still answered as
/// no token for the row behind it.
///
/// **Mutation caught:** `staged_pick` answering a round still on the card (whose pick the card
/// has not written), or a pick of another row.
#[test]
fn a_round_settled_by_another_word_is_chained_behind_by_its_staged_picks() {
    let device = |error: &io::Error| Refused::Device(error.to_string());
    let mut book = first_round(&[3, GreedyPickRepr::NONE_TOKEN]);
    assert!(book.all_on_device(), "a round just enqueued is on the card");
    assert_eq!(book.staged_pick(0), None, "its picks are on the card");
    book.settle(finish, device);
    assert!(!book.all_on_device(), "another word staged it");
    assert_eq!(book.staged_pick(0), Some(3));
    assert_eq!(book.staged_pick(1), Some(GreedyPickRepr::NONE_TOKEN));
    assert_eq!(book.staged_pick(2), None, "no such row");
    let steps = book
        .plan(&[previous(1, 10), previous(0, 5)], seat)
        .expect("a round behind the staged one");
    book.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[61, 62])));
    let mut two = [GreedyPickRepr::default(); 2];
    book.collect(
        (5, 1),
        ChainedWord::Greedy,
        &mut two,
        &mut [],
        |_| unreachable!(),
        device,
    )
    .expect("the staged round collects");
    book.collect(
        (5, 2),
        ChainedWord::Greedy,
        &mut two,
        &mut [],
        finish,
        device,
    )
    .expect("the round behind it");
    assert_eq!(
        ChainedPick::Greedy(two[0]),
        no_token_record(false),
        "behind the staged no-token pick"
    );
    assert_eq!(two[1], pick(62));
}

/// **The accessors NVIDIA's adoption reads** (ADR-0069 step 5 on NVIDIA): an unloaded executable retires its own tickets
/// alone, in ticket order; a step's pass is the device's until it is staged or failed, and its seats are named while it is
/// live; the chained rounds count their live tickets and answer a round's pass while it is on the device.
///
/// **Mutation caught:** retiring another executable's ticket, answering a staged step's or round's pass, or counting the
/// rounds on the device for the live ones.
#[test]
fn an_unloaded_executable_retires_its_tickets_and_a_pass_is_the_devices_until_it_is_staged() {
    let mut book = TicketBook::<Test, Vec<f32>>::new(LIMITS);
    book.insert((5, 2), TicketAnswer::Chained(40));
    book.insert((5, 1), TicketAnswer::Chained(40));
    book.insert((6, 1), TicketAnswer::OnModel(41));
    let retired = book.retire_executable(5);
    assert_eq!(
        retired.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
        vec![(5, 1), (5, 2)]
    );
    assert!(book.get((5, 1)).is_none() && book.get((5, 2)).is_none());
    assert!(
        book.get((6, 1)).is_some(),
        "another executable's ticket stays"
    );
    assert!(book.retire_executable(5).is_empty());

    let mut slot = slot_with(FakePass {
        done: false,
        fails: false,
        value: 1.0,
    });
    assert!(slot.device_pass().is_some_and(|pass| pass.value == 1.0));
    assert!(slot.holds_seat(1) && !slot.holds_seat(2));
    slot.settle(complete, device);
    assert!(slot.device_pass().is_none(), "staged");
    assert!(slot.holds_seat(0), "a staged step still names its seats");
    let empty: FlightSlot<FakePass, Test> = FlightSlot::default();
    assert!(empty.device_pass().is_none() && !empty.holds_seat(0));

    let mut rounds = first_round(&[3, 4]);
    let steps = rounds.plan(&[previous(0, 5)], seat).expect("behind it");
    rounds.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[7])));
    assert_eq!(rounds.live(), 2);
    assert!(
        rounds
            .device_pass((5, 2))
            .is_some_and(|pass| pass.records == vec![ChainedPick::Greedy(pick(7))])
    );
    assert!(rounds.device_pass((5, 9)).is_none(), "not live here");
    rounds.settle(finish, |error| Refused::Device(error.to_string()));
    assert!(rounds.device_pass((5, 1)).is_none(), "staged");
    assert_eq!((rounds.live(), rounds.on_device()), (2, 0));
}

fn sampled_pick(token: u32) -> SampledPickRepr {
    SampledPickRepr {
        token,
        candidates: 3,
        draws: 1,
        reserved: 0,
    }
}

/// **A round of greedy and sampled steps** (ABI 70, chained sampled picks): the collect takes one destination of each kind
/// of the step's count, writes each record into its kind's destination in step order, reads a sampled seat's previous
/// pick as its token like a greedy one's, answers a sampled row behind a no-token pick the sampled no-token record, and
/// refuses a pass that answers a record of another kind than its step (failing the round).
///
/// **Mutation caught:** writing the records into one destination by row, answering a sampled row behind no token the
/// greedy no-token record, or taking a record of the wrong kind.
#[test]
fn a_round_of_both_kinds_collects_each_kind_in_step_order() {
    let device = |error: &io::Error| Refused::Device(error.to_string());
    let sampled = |ask: ChainedAsk| ChainedAsk {
        sampled: true,
        ..ask
    };
    let mut book: ChainedRounds<FakeRound, Test> = ChainedRounds::new(LIMITS.chained);
    let steps = book
        .plan(
            &[
                sampled(given(0, 1, 4)),
                given(1, 2, 9),
                sampled(given(2, 3, 7)),
            ],
            seat,
        )
        .expect("a mixed round");
    assert_eq!(
        steps.iter().map(|step| step.sampled).collect::<Vec<_>>(),
        vec![true, false, true]
    );
    book.start(
        (5, 1),
        ChainedWord::Picks,
        steps,
        Ok(FakeRound {
            records: vec![
                ChainedPick::Sampled(sampled_pick(GreedyPickRepr::NONE_TOKEN)),
                ChainedPick::Greedy(pick(12)),
                ChainedPick::Sampled(sampled_pick(13)),
            ],
            fails: false,
        }),
    );
    let steps = book
        .plan(
            &[
                sampled(previous(2, 8)),
                previous(1, 10),
                sampled(previous(0, 5)),
            ],
            seat,
        )
        .expect("a mixed round behind it");
    book.start(
        (5, 2),
        ChainedWord::Picks,
        steps,
        Ok(FakeRound {
            records: vec![
                ChainedPick::Sampled(sampled_pick(23)),
                ChainedPick::Greedy(pick(22)),
                ChainedPick::Sampled(sampled_pick(21)),
            ],
            fails: false,
        }),
    );
    let (mut greedy, mut drawn) = (
        [GreedyPickRepr::default(); 2],
        [SampledPickRepr::default(); 2],
    );
    assert!(
        book.collect(
            (5, 1),
            ChainedWord::Picks,
            &mut greedy,
            &mut drawn,
            finish,
            device
        )
        .is_err(),
        "two greedy destinations for one greedy step"
    );
    let mut one = [GreedyPickRepr::default(); 1];
    book.collect(
        (5, 1),
        ChainedWord::Picks,
        &mut one,
        &mut drawn,
        finish,
        device,
    )
    .expect("the first round");
    assert_eq!(one, [pick(12)]);
    assert_eq!(
        drawn,
        [sampled_pick(GreedyPickRepr::NONE_TOKEN), sampled_pick(13)]
    );
    book.collect(
        (5, 2),
        ChainedWord::Picks,
        &mut one,
        &mut drawn,
        finish,
        device,
    )
    .expect("the second round");
    assert_eq!(one, [pick(22)]);
    assert_eq!(
        ChainedPick::Sampled(drawn[1]),
        no_token_record(true),
        "seat 0's row behind its no-token pick"
    );
    assert_eq!(drawn[0], sampled_pick(23), "seat 2 keeps its own pick");
    assert_eq!(drawn[1].candidates, 0);
    // a record of another kind than its step fails the round
    let mut book: ChainedRounds<FakeRound, Test> = ChainedRounds::new(LIMITS.chained);
    let steps = book
        .plan(&[sampled(given(0, 1, 4))], seat)
        .expect("a sampled round");
    book.start((5, 1), ChainedWord::Picks, steps, Ok(round(&[5])));
    let mut lone = [SampledPickRepr::default(); 1];
    let wrong = book
        .collect(
            (5, 1),
            ChainedWord::Picks,
            &mut [],
            &mut lone,
            finish,
            device,
        )
        .expect_err("a greedy record for a sampled step");
    assert!(matches!(wrong, Refused::Book(TicketRefusal::RecordCount)));
}

/// **A round is collected only by the word that matches the one that enqueued it** (ABI 70): `collect_step_picks` on
/// an `enqueue_step_greedy` round and `collect_step_greedy` on an `enqueue_step_picks` round (even one of greedy steps
/// alone) are refused `INVALID` and leave the ticket live for its own word.
#[test]
fn each_collect_word_takes_only_the_rounds_its_own_enqueue_word_queued() {
    let malformed = |refused: Refused| {
        assert!(
            matches!(refused, Refused::Book(TicketRefusal::Malformed(_))),
            "{refused:?}"
        );
        assert_eq!(
            Test::status(&refused),
            Status::INVALID,
            "a crossing is refused INVALID"
        );
    };
    for (enqueued, crossed) in [
        (ChainedWord::Greedy, ChainedWord::Picks),
        (ChainedWord::Picks, ChainedWord::Greedy),
    ] {
        let mut book: ChainedRounds<FakeRound, Test> = ChainedRounds::new(LIMITS.chained);
        let steps = book
            .plan(&[given(0, 11, 4)], seat)
            .expect("a round of one greedy step");
        book.start((5, 1), enqueued, steps, Ok(round(&[7])));
        let mut one = [GreedyPickRepr::default(); 1];
        malformed(
            book.collect((5, 1), crossed, &mut one, &mut [], finish, device)
                .expect_err("the other word's collect"),
        );
        assert_eq!(book.live(), 1, "the crossing leaves the ticket live");
        book.collect((5, 1), enqueued, &mut one, &mut [], finish, device)
            .expect("its own word's collect");
        assert_eq!(one, [pick(7)]);
        assert!(!book.is_live());
    }
}

/// **The keys of side rows staged behind a chained call** (ABI 79): only the oldest live call, still on the device and
/// not staged before, after the call its steps read was collected; a previous-pick step keyed by the pick collected for
/// its seat at its own position, a no-token pick keyed by nothing, a given step by its own token; marked once.
///
/// A call that waits for its rows is left on the device by a settle until they are staged.
///
/// **Mutation caught:** keying a previous-pick step by the step's zero token, admitting the newest call while the
/// call before it is still live, or a settle that completes a call still waiting for its rows.
#[test]
fn side_rows_behind_a_call_are_keyed_by_the_picks_collected_for_its_seats() {
    use tenta_device::plugin::repr::SideRowKey;
    let mut book = first_round(&[GreedyPickRepr::NONE_TOKEN, 22]);
    let steps = book
        .plan(&[previous(0, 5), previous(1, 10), given(2, 33, 7)], seat)
        .expect("a round behind");
    book.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[41, 42, 43])));
    assert!(
        book.side_rows_behind(2).is_err(),
        "the call before it is still live"
    );
    book.await_side_rows((5, 2));
    let mut two = [GreedyPickRepr::default(); 2];
    book.collect(
        (5, 1),
        ChainedWord::Greedy,
        &mut two,
        &mut [],
        finish,
        |error| Refused::Device(error.to_string()),
    )
    .expect("the first round");
    assert!(book.side_rows_behind(1).is_err(), "a ticket no longer live");
    let key = |slot: u32, token: u32, position: u64| {
        Some(SideRowKey {
            slot,
            token,
            position,
        })
    };
    assert_eq!(
        book.side_rows_behind(2).expect("the keys"),
        vec![None, key(1, 22, 10), key(2, 33, 7)]
    );
    let mut completed = 0;
    book.settle(
        |pass| {
            completed += 1;
            finish(pass)
        },
        |error| Refused::Device(error.to_string()),
    );
    assert_eq!(
        completed, 0,
        "a call waiting for its rows stays on the device"
    );
    assert!(
        book.side_rows_behind(2).is_ok(),
        "still waiting after a settle"
    );
    book.mark_staged_behind(2);
    assert!(book.side_rows_behind(2).is_err(), "staged once");
    book.settle(
        |pass| {
            completed += 1;
            finish(pass)
        },
        |error| Refused::Device(error.to_string()),
    );
    assert_eq!(completed, 1, "a staged call settles");
}

/// **A call behind whose every step read a pick that is no token takes no row** (ABI 79, the review of `9edf74d9b`): it
/// is named so ([`ChainedRounds::behind_takes_no_row`]) once the round before is collected, the backend marks it staged
/// with nothing to cross, and its collect answers every step the no-token record. A call one of whose steps still takes
/// a row is not, nor a call before the round it reads is collected, nor one staged already.
///
/// **Mutation caught:** answering `true` for a call with one keyed step (its rows would never be staged and the pass would
/// run on zeros where a token was owed), or for a call whose source round is still live.
#[test]
fn a_call_behind_picks_of_no_token_takes_no_row_and_answers_no_token() {
    for (first, takes_none) in [
        (
            &[GreedyPickRepr::NONE_TOKEN, GreedyPickRepr::NONE_TOKEN][..],
            true,
        ),
        (&[GreedyPickRepr::NONE_TOKEN, 22][..], false),
    ] {
        let mut book = first_round(first);
        let steps = book
            .plan(&[previous(0, 5), previous(1, 10)], seat)
            .expect("a round behind");
        book.start((5, 2), ChainedWord::Greedy, steps, Ok(round(&[41, 42])));
        book.await_side_rows((5, 2));
        assert!(
            !book.behind_takes_no_row((5, 2)),
            "the call before it is still live"
        );
        let mut two = [GreedyPickRepr::default(); 2];
        book.collect(
            (5, 1),
            ChainedWord::Greedy,
            &mut two,
            &mut [],
            finish,
            |error| Refused::Device(error.to_string()),
        )
        .expect("the first round");
        assert_eq!(book.behind_takes_no_row((5, 2)), takes_none, "{first:?}");
        assert!(!book.behind_takes_no_row((5, 1)), "a ticket no longer live");
        if !takes_none {
            continue;
        }
        book.mark_staged_behind(2);
        assert!(!book.behind_takes_no_row((5, 2)), "staged once");
        book.collect(
            (5, 2),
            ChainedWord::Greedy,
            &mut two,
            &mut [],
            finish,
            |error| Refused::Device(error.to_string()),
        )
        .expect("the call taking no row");
        assert!(
            two.iter().all(|pick| pick.chosen().is_none()),
            "every step answers no token: {two:?}"
        );
    }
}
