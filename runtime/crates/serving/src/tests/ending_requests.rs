// =============================================================================
// File: tests/ending_requests.rs
// Description: Requests that end in one decode round and the clients beside them: every token of the
//              round goes out before a seat is closed.
// =============================================================================

use super::{ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, credential};
use crate::concurrent::Turn;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::cell::RefCell;
use std::rc::Rc;
use tenta_request_runtime::dispatch::{Delivery, DeliveryOutcome, OutputTransport};

/// What a client and the driver saw, in one order: a text of seat `.0`, or the end of its request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Text(u32),
    End(u32),
}

struct Watching {
    seat: u32,
    log: Rc<RefCell<Vec<Seen>>>,
}

impl OutputTransport for Watching {
    fn send(&mut self, _delivery: &Delivery) -> DeliveryOutcome {
        self.log.borrow_mut().push(Seen::Text(self.seat));
        DeliveryOutcome::Delivered
    }
}

/// Four requests in one batch: three end after `short` tokens, the fourth after `long`.
fn three_end_beside_one(short: usize, long: usize) -> Vec<Seen> {
    let script = |tokens: usize| {
        let mut script: Vec<u32> = (0..tokens).map(|at| (at % 4) as u32).collect();
        script.push(SCRIPT_END_OF_SEQUENCE);
        script
    };
    let scripts = vec![script(short), script(short), script(long), script(short)];
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds();
    let mut world = ConcurrentWorld::wide(steps, true, 4).expect("a batching world");
    let log = Rc::new(RefCell::new(Vec::new()));
    for seat in 0..4 {
        let request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
        let log = Rc::clone(&log);
        world
            .seat_over(&request, Box::new(Watching { seat, log }))
            .expect("a seat");
    }
    for _ in 0..1_000 {
        match world.advance().expect("a turn") {
            Turn::Finished { slot, .. } => log.borrow_mut().push(Seen::End(slot.get())),
            Turn::Failed { slot, .. } => panic!("seat {} failed", slot.get()),
            _ => {}
        }
        if world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(world.serving.take_answers().len(), 4, "every request ends");
    log.take()
}

/// Requests that end in one round keep no other client's token of that round back, and each stream still ends behind its
/// own last text.
///
/// **Mutation caught:** a seat closed in the turn that ended it.
#[test]
fn requests_that_end_together_hold_no_token_back() {
    let seen = three_end_beside_one(3, 6);
    let ends: Vec<usize> = (0..seen.len())
        .filter(|&at| matches!(seen[at], Seen::End(_)))
        .collect();
    let [first, second, third, last] = ends[..] else {
        panic!("four requests end once each: {seen:?}");
    };
    assert_eq!(
        (second, third),
        (first + 1, first + 2),
        "a token came between the ends of one round: {seen:?}"
    );
    // the tokens of every seat before the first end: the round in which the three ended is whole
    let before = |seat| {
        seen[..first]
            .iter()
            .filter(|&&one| one == Seen::Text(seat))
            .count()
    };
    assert!(
        before(2) >= before(0).max(before(1)).max(before(3)),
        "the seat that goes on had no token of the round before the others ended: {seen:?}"
    );
    assert_eq!(last, seen.len() - 1, "{seen:?}");
    for (at, one) in seen.iter().enumerate() {
        if let Seen::End(seat) = one {
            assert!(
                !seen[at..].contains(&Seen::Text(*seat)),
                "a text of seat {seat} behind its end: {seen:?}"
            );
        }
    }
}
