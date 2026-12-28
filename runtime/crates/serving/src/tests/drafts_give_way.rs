//! **The drafts of live requests give way to one that waits for room** (ADR-0013 amendment of 2026-12-26, ABI 92), over the
//! whole runtime: `crate::room_hold` holds the rule's own tests.

use super::speculation_policy::speculating_world;
use super::*;

/// The positions a seat's verify record takes.
const RECORD: usize = 100;

/// A script of `length` tokens that repeats nothing for long, then the end and what a run reads past it.
fn text(seed: u32, length: u32) -> Vec<u32> {
    let mut state = seed;
    let mut tokens: Vec<u32> = (0..length)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) % SCRIPT_END_OF_SEQUENCE
        })
        .collect();
    tokens.push(SCRIPT_END_OF_SEQUENCE);
    // (a run of drafts reaches past the end)
    tokens.extend([0; 40]);
    tokens
}

/// What a world of three requests over a pool of `budget` positions did.
#[derive(Debug)]
struct Seen {
    texts: Vec<Vec<u32>>,
    /// The rounds the third request waited, refused.
    waited: usize,
    /// Every `hold_drafting`, and how many positions were promised at most.
    told: Vec<(u32, bool, u64)>,
    promise: usize,
    /// Every copy said: its seat and the position.
    copies: Vec<(u32, u64)>,
}

/// Two long requests, then a short third; `speculating` or not.
fn three(budget: Option<usize>, speculating: bool) -> Seen {
    let scripts = vec![text(3, 300), text(5, 300), text(1, 20)];
    three_of(scripts, budget, speculating)
}

/// [`three`] with these texts.
fn three_of(scripts: Vec<Vec<u32>>, budget: Option<usize>, speculating: bool) -> Seen {
    three_over(scripts, budget, speculating, false)
}

/// [`three_of`] over a backend that keeps its records, or gives them.
fn three_over(
    scripts: Vec<Vec<u32>>,
    budget: Option<usize>,
    speculating: bool,
    keeps_records: bool,
) -> Seen {
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .verifying()
        .drafting_per_seat(vec![4; 3])
        .pricing_rows(0.01)
        .pricing_rounds(0.2)
        .holding_lanes(8);
    steps.budget = budget;
    steps.verify_record = if speculating { RECORD } else { 0 };
    steps.keeps_records = keeps_records;
    let mut world = speculating_world(steps, 3, 400, speculating);
    let request =
        || ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    for _ in 0..2 {
        world.seat(&request()).expect("the pool holds two");
    }
    let (mut waited, mut seated, mut texts) = (0, false, Vec::new());
    for _ in 0..4_000 {
        if !seated {
            match world.seat(&request()) {
                Ok(_) => seated = true,
                Err(ServingRefusal::KvPoolExhausted { .. }) => waited += 1,
                Err(refusal) => panic!("the third request was refused: {refusal}"),
            }
        }
        world.advance().expect("a round");
        for answer in world.serving.take_answers() {
            texts.push((answer.slot().get(), answer.committed_tokens().to_vec()));
        }
        if seated && world.serving.in_flight() == 0 {
            break;
        }
    }
    let failures = world.serving.take_failures();
    assert!(failures.is_empty(), "{failures:?}");
    texts.sort();
    let steps = world.steps.borrow();
    Seen {
        texts: texts.into_iter().map(|(_, text)| text).collect(),
        waited,
        told: steps.hold_told.clone(),
        promise: steps
            .reservations
            .iter()
            .map(|(_, positions)| *positions)
            .max()
            .unwrap_or(0),
        copies: steps
            .copies_said
            .iter()
            .map(|said| (said.0, said.1))
            .collect(),
    }
}

/// **A request that lacks one seat's record waits a round, not for an answer to end**: one seat gives its record at the next
/// boundary, the request is seated, and once its room is back the seat drafts again. Every text is that of speculation off.
/// A pool that holds all three asks nobody; one whose records together do not close the gap keeps both seats drafting.
///
/// **Mutations.** Leave `note_short` out: the request waits for an answer to end. Give every record at once: two seats hold.
/// Hold where the gap stays open: the last case is told a hold.
#[test]
fn a_request_that_lacks_one_seats_record_waits_a_round() {
    let plain = three(None, false);
    assert_eq!((plain.texts.len(), plain.waited), (3, 0));
    let (promise, whole) = (plain.promise, 3 * (plain.promise + RECORD));

    let free = three(Some(whole), true);
    assert_eq!(free.texts, plain.texts);
    assert_eq!((free.waited, free.told.len()), (0, 0), "{:?}", free.told);

    let short = three(Some(whole - RECORD), true);
    assert_eq!(short.texts, plain.texts);
    assert!((1..=4).contains(&short.waited), "{}", short.waited);
    let moved: Vec<bool> = short
        .told
        .iter()
        .filter(|(_, _, bytes)| *bytes > 0)
        .map(|(_, held, _)| *held)
        .collect();
    assert_eq!(moved, [true, false], "{:?}", short.told);

    // two promises and their records, and less than a record beside the two: nothing the drafts give seats a third
    let tight = 2 * (promise + RECORD) + RECORD / 2;
    assert!(promise > 3 * RECORD, "{promise}");
    let kept = three(Some(tight), true);
    assert_eq!(kept.texts, plain.texts);
    assert!(kept.waited > 32, "{}", kept.waited);
    let still: i64 = kept
        .told
        .iter()
        .filter(|(_, _, bytes)| *bytes > 0)
        .map(|(_, held, _)| if *held { 1 } else { -1 })
        .sum();
    assert_eq!(still, 0, "{:?}", kept.told);
}

/// **A backend that gives no records is never asked for them** (two R9700s, 2026-12-28: 96 and 186 lines in one cell of 32
/// requests, nothing given): a request that lacks one seat's record is refused round after round until an answer ends, no seat
/// is asked, and the texts are those of speculation off.
///
/// **Mutation caught.** The backend's row not read: both seats are asked at every retry.
#[test]
fn a_backend_that_gives_no_records_is_not_asked() {
    let scripts = || vec![text(3, 300), text(5, 300), text(1, 20)];
    let plain = three(None, false);
    let short = Some(3 * (plain.promise + RECORD) - RECORD);
    let kept = three_over(scripts(), short, true, true);
    assert_eq!(kept.texts, plain.texts);
    assert!(kept.waited > 32, "{}", kept.waited);
    assert!(kept.told.is_empty(), "{:?}", kept.told);
}

/// **A seat whose drafts gave way copies off the chain** (Qwen4-35B-A3B on one RTX 3090, 2026-12-26: one of eight answers ended in a
/// 400): the executor is told that it drafts again before a copy of it is verified, or the chain runs the step the copy begins with.
/// Every scripted world holds that (`ScriptedSteps::verifies_copy`); this one has a held seat that copies. The texts are those of
/// speculation off.
///
/// **Mutation.** Leave the held seats out of the holds `plan_copies` reads: the copy is said of a seat told to draft no more.
#[test]
fn a_held_seat_copies_off_the_chain() {
    let texts = || {
        let mut long = text(3, 40).repeat(8);
        long.retain(|token| *token != SCRIPT_END_OF_SEQUENCE);
        long.push(SCRIPT_END_OF_SEQUENCE);
        long.extend([0; 40]);
        vec![long.clone(), long, text(1, 20)]
    };
    let plain = three_of(texts(), None, false);
    let whole = 3 * (plain.promise + RECORD);
    let short = three_of(texts(), Some(whole - RECORD), true);
    assert_eq!(short.texts, plain.texts);
    let held = short.told.iter().find(|told| told.1 && told.2 > 0);
    let held = held.expect("a seat gave way").0;
    assert!(
        short.copies.iter().any(|copy| copy.0 == held),
        "{:?}",
        short.copies
    );
}

/// **A seat whose drafts give way a second time while it still copies copies off the chain again**: two requests quote their own text
/// for long, and a short third is asked for twice, each time where the pool lacks one seat's record. A seat that copies in every round,
/// through the hold, the release and the next hold, was down as put back already. Every scripted world holds that a copy is said of no
/// seat last told to draft no more. The texts are those of speculation off.
///
/// **Mutation.** Tell the executor of a held seat's copy only where the seat was not down as copying.
#[test]
fn a_seat_held_again_while_it_copies_is_put_back_again() {
    let run = |speculating: bool| {
        let mut long = text(3, 40).repeat(30);
        long.retain(|token| *token != SCRIPT_END_OF_SEQUENCE);
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![long.clone(), long, text(1, 20)])
            .verifying()
            .drafting_per_seat(vec![4; 3])
            .pricing_rows(0.01)
            .pricing_rounds(0.2)
            .holding_lanes(8);
        steps.budget = Some(1 << 20);
        steps.verify_record = if speculating { RECORD } else { 0 };
        let mut world = speculating_world(steps, 3, 2_000, speculating);
        let request = || {
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")])
        };
        for _ in 0..2 {
            world.seat(&request()).expect("the pool holds two");
        }
        let first = world.steps.borrow().reservations.first().copied();
        let promise = first.expect("the first promise").1;
        let (mut asked, mut seated, mut texts) = (0, false, Vec::new());
        for round in 0..8_000 {
            let back = {
                let steps = world.steps.borrow();
                let moved = steps.hold_told.iter().rfind(|told| told.2 > 0);
                moved.is_none_or(|told| !told.1)
            };
            if seated && asked < 2 && world.serving.in_flight() == 2 && back {
                seated = false;
            }
            if !seated && round > 8 {
                {
                    // (the free seat reads its script from the start; the pool lacks one record beside the two and it)
                    let mut steps = world.steps.borrow_mut();
                    steps.answered[2] = 0;
                    let promised: usize = steps.promised.iter().sum();
                    steps.budget = Some(promised + promise + 2 * steps.verify_record);
                }
                match world.seat(&request()) {
                    Ok(_) => (seated, asked) = (true, asked + 1),
                    Err(ServingRefusal::KvPoolExhausted { .. }) => {}
                    Err(refusal) => panic!("the third request was refused: {refusal}"),
                }
            }
            if seated {
                world.steps.borrow_mut().budget = Some(1 << 20);
            }
            world.advance().expect("a round");
            for answer in world.serving.take_answers() {
                texts.push((answer.slot().get(), answer.committed_tokens().to_vec()));
            }
            if world.serving.in_flight() == 0 {
                break;
            }
        }
        let failures = world.serving.take_failures();
        assert!(failures.is_empty(), "{failures:?}");
        texts.sort();
        let steps = world.steps.borrow();
        let copies: Vec<u32> = steps.copies_said.iter().map(|said| said.0).collect();
        (texts, steps.hold_told.clone(), copies)
    };
    let (plain, ..) = run(false);
    let (texts, told, copies) = run(true);
    assert_eq!((plain.len(), texts.len()), (4, 4), "{told:?}");
    assert_eq!(texts, plain);
    let holds = |slot: u32| {
        let held = |told: &&(u32, bool, u64)| told.0 == slot && told.1 && told.2 > 0;
        told.iter().filter(held).count()
    };
    let held = (0..2).find(|slot| holds(*slot) > 1);
    let held = held.unwrap_or_else(|| panic!("no seat was held twice: {told:?}"));
    let said = copies.iter().filter(|slot| **slot == held).count();
    assert!(said > 32, "{said} copies of seat {held}");
}

/// **A seat swapped out while its drafts are held comes back drafting, and one let go for good comes back let go**: its return
/// promises its record with its blocks, so a hold that stood on would keep the record for a seat that steps plain.
///
/// **Mutation.** Leave the hold as it was at the return: the seat is told no `resume_drafting` and drafts nothing more.
#[test]
fn a_held_seat_comes_back_from_a_swap_drafting() {
    let plain = three(None, false);
    for let_go in [false, true] {
        let scripts = vec![text(3, 300), text(5, 300), text(1, 20)];
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(scripts)
            .verifying()
            .drafting_per_seat(vec![4; 3])
            .pricing_rows(0.01)
            .pricing_rounds(0.2)
            .holding_lanes(8)
            .parking()
            .strictly();
        steps.budget = Some(3 * (plain.promise + RECORD) - RECORD);
        steps.verify_record = RECORD;
        let mut world = speculating_world(steps, 3, 400, true);
        let request = || {
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")])
        };
        for _ in 0..2 {
            world.seat(&request()).expect("the pool holds two");
        }
        let (mut seated, mut texts, mut swapped) = (false, Vec::new(), None);
        for _ in 0..4_000 {
            seated = seated || world.seat(&request()).is_ok();
            world.advance().expect("a round");
            for answer in world.serving.take_answers() {
                texts.push((answer.slot().get(), answer.committed_tokens().to_vec()));
            }
            let held = world.steps.borrow().gave_way.first().copied();
            // (the driver swaps at a boundary, where no seat waits for a commit)
            let boundary = world
                .steps
                .borrow()
                .verify_start
                .iter()
                .all(Option::is_none);
            if let (Some(seat), 1, None, true) = (held, texts.len(), swapped, boundary) {
                let slot = tenta_executor::slot::RequestSlotId::new(seat);
                let stands = world.steps.borrow().content[seat as usize].len() as u64;
                if let_go {
                    world.runtime.let_go_for_test(slot);
                }
                assert!(
                    world
                        .runtime
                        .swap_out(slot, stands, true)
                        .expect("a swap out")
                );
                let back = world.runtime.swap_in(slot, 0).expect("a swap in");
                assert_eq!(back, crate::ports::SwapIn::Restored);
                let steps = world.steps.borrow();
                assert!(steps.recorded.contains(&seat), "promised with its record");
                assert_eq!(steps.let_go_told.contains(&seat), let_go);
                assert_eq!(steps.drafting_told.last() == Some(&(seat, true)), !let_go);
                swapped = Some((seat, steps.hold_told.len()));
            }
            if seated && world.serving.in_flight() == 0 {
                break;
            }
        }
        let (_, told) = swapped.expect("a held seat was swapped");
        assert!(world.serving.take_failures().is_empty());
        texts.sort();
        let texts: Vec<Vec<u32>> = texts.into_iter().map(|(_, text)| text).collect();
        assert_eq!(texts, plain.texts);
        // (nobody asks the device to release a hold it no longer knows)
        assert_eq!(world.steps.borrow().hold_told.len(), told);
    }
}
