// =============================================================================
// File: tests/growing_rounds.rs
// Description: The longest wait of clients that decode while several prompts end at once beside them, so that the next
//              round has many more rows than the last one. Virtual time, no card.
// Example: cargo test -p tenta-serving --features fixture growing_rounds
// =============================================================================

use super::speculation_policy::speculating_world;
use super::{ConcurrentWorld, ScriptedSteps, credential};
use crate::concurrent::{BackendRules, Turn};
use crate::config::ConfigKey;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use tenta_request_runtime::dispatch::{Delivery, DeliveryOutcome, OutputTransport};

/// The decode gap of the driver.
const GAP: Duration = Duration::from_millis(125);

/// What a turn of the driver costs the host.
const TURN: Duration = Duration::from_micros(500);

/// When the texts of a seat went out, on the virtual clock.
struct Stamping {
    seat: usize,
    steps: Rc<RefCell<ScriptedSteps>>,
    log: Rc<RefCell<Vec<Vec<Duration>>>>,
}

impl OutputTransport for Stamping {
    fn send(&mut self, _delivery: &Delivery) -> DeliveryOutcome {
        let now = self.steps.borrow().virtual_elapsed();
        self.log.borrow_mut()[self.seat].push(now);
        DeliveryOutcome::Delivered
    }
}

/// When every text went out of `decoders` clients that decode, and of two bursts of `burst` prompts seated together beside
/// them. The backend writes one burst a call and cuts it where its budget ends. A decode pass takes 17 ms and 3 ms a row.
fn texts_beside_bursts(
    decoders: usize,
    burst: usize,
    leaves_room_for_rows: bool,
) -> Vec<Vec<Duration>> {
    let rules = BackendRules {
        leaves_room_for_rows,
        ..BackendRules::UNBATCHED
    };
    texts_over(|steps| steps, |_| 1, decoders, burst, rules)
}

/// [`texts_beside_bursts`] over the device `made` makes of the scripted one, each decoder's prompt `words` long.
fn texts_over(
    made: impl FnOnce(ScriptedSteps) -> ScriptedSteps,
    words: impl Fn(usize) -> usize,
    decoders: usize,
    burst: usize,
    rules: BackendRules,
) -> Vec<Vec<Duration>> {
    let seats = decoders + 2 * burst;
    let scripts = (0..seats).map(|_| vec![0; 400]).collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds()
        .timing_rounds(Duration::from_millis(17), Duration::from_millis(3))
        .pausing_prefill_per_token(Duration::from_micros(300))
        .packing_prefill()
        .cutting_by_budget()
        .on_virtual_time();
    let steps = made(steps);
    let mut world = ConcurrentWorld::wide(steps, true, seats as u32).expect("a batching world");
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(GAP),
        prefill_call_rows: 128 * burst,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: burst,
            least: 32,
            seats: burst,
            burst_lead: 0,
            led_whole: 0,
        }),
        ..rules
    });
    let log = Rc::new(RefCell::new(vec![Vec::new(); seats]));
    let seat = |world: &mut ConcurrentWorld, seat: usize, words: usize, tokens: u64| {
        let content = "Witaj ".repeat(words);
        let request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
                .overriding(ConfigKey::MaxTokens, tokens);
        let (steps, log) = (Rc::clone(&world.steps), Rc::clone(&log));
        world
            .seat_over(&request, Box::new(Stamping { seat, steps, log }))
            .expect("a seat");
    };
    for decoder in 0..decoders {
        seat(&mut world, decoder, words(decoder), 32);
    }
    // the driver learns what a round of the decoders alone costs
    for _ in 0..4 * decoders {
        world.advance().expect("a round of the decoders");
    }
    for prompt in decoders..seats {
        seat(&mut world, prompt, 15, 8);
    }
    for _ in 0..100_000 {
        world.steps.borrow().spend(TURN);
        match world.advance().expect("a turn") {
            Turn::Failed { slot, .. } => panic!("seat {} failed", slot.get()),
            Turn::Idle => break,
            _ if world.serving.in_flight() == 0 => break,
            _ => {}
        }
    }
    let texts = log.take();
    assert!(texts.iter().all(|own| own.len() >= 8), "{texts:?}");
    texts
}

/// The longest time between two texts of one of the first `decoders` seats.
fn longest(texts: &[Vec<Duration>], decoders: usize) -> Duration {
    let waits = texts[..decoders]
        .iter()
        .flat_map(|own| own.windows(2).map(|pair| pair[1] - pair[0]));
    waits.max().expect("a decoder with two texts")
}

/// **A client that decodes waits no longer than the gap where the prompts beside it end** (TF-P02-142), and one turn for each
/// first token that goes out before its own text: the round behind the prompts has a row for each of them and takes longer
/// than the one before, so they leave it that time. A client that decodes alone steps ahead of the first tokens where their
/// round would end too late.
///
/// **Mutation caught.** Without the room each shape of six and eight prompts waits 142 to 149 ms, and without the step ahead
/// the one client beside four prompts 141.
#[test]
fn clients_that_decode_wait_no_longer_than_the_gap_where_a_burst_of_prompts_ends() {
    for (decoders, burst) in [(1, 4), (1, 6), (2, 6), (3, 6), (4, 8)] {
        let texts = texts_beside_bursts(decoders, burst, true);
        let wait = longest(&texts, decoders);
        assert!(
            wait <= GAP + TURN * (2 + burst as u32),
            "{decoders} beside {burst}: {wait:?} in {texts:?}"
        );
    }
}

/// **New clients read their second token before the next prompt call**, whether the one client that decodes beside them steps
/// ahead of their first tokens or not: a model whose first token is a hidden mark shows its first word with the second.
///
/// **Mutation caught.** Closing the gap with the step ahead lets a call of the next burst run before their round.
#[test]
fn new_clients_have_their_second_token_before_the_next_prompt_call() {
    for burst in [4, 6] {
        let texts = texts_beside_bursts(1, burst, true);
        // a round of one row and one of all of them
        let rounds = Duration::from_millis(17 + 3 + 17 + 3 * (1 + burst as u64));
        for own in &texts[1..=burst] {
            let second = own[1] - own[0];
            assert!(
                second <= rounds + TURN * (2 + 2 * burst as u32),
                "{burst}: {second:?} in {texts:?}"
            );
        }
    }
}

/// **A new client's first token waits for no round, and its own steps begin with the first round behind its prompt**: that token
/// asks the device for nothing. Without the backend's row ([`BackendRules::first_texts_lead`]) it goes out at the end of the round of
/// the others, and its own steps begin behind that one: both come a round of the others later.
///
/// **Mutation caught.** First tokens claimed inside the round of the others, or before it without the row.
#[test]
fn a_new_client_steps_in_the_first_round_behind_its_prompt() {
    for decoders in [2, 4, 8] {
        let [led, inside] = [true, false].map(|first_texts_lead| {
            let rules = BackendRules {
                leaves_room_for_rows: true,
                first_texts_lead,
                ..BackendRules::UNBATCHED
            };
            texts_over(|steps| steps, |_| 1, decoders, 1, rules)
        });
        let others = Duration::from_millis(17 + 3 * decoders as u64);
        let turns = TURN * (4 + decoders as u32);
        for (led, inside) in led[decoders..].iter().zip(&inside[decoders..]) {
            for token in [0, 1] {
                assert!(
                    led[token] + others <= inside[token] + turns,
                    "{decoders}: token {token} at {:?} and {:?}",
                    led[token],
                    inside[token]
                );
            }
        }
        for texts in [&led, &inside] {
            assert!(longest(texts, decoders) <= GAP + turns, "{texts:?}");
        }
    }
}

/// **A backend that does not ask for the room gives its prompts the whole gap**: a client that decodes beside them waits past
/// it. The room costs these prompts nothing, their last first token comes at the same time.
#[test]
fn a_backend_that_leaves_no_room_for_rows_keeps_its_prompts_whole_gap() {
    let (with, without) = (
        texts_beside_bursts(3, 6, true),
        texts_beside_bursts(3, 6, false),
    );
    let last = |texts: &[Vec<Duration>]| texts[3..].iter().map(|own| own[0]).max();
    assert_eq!(last(&without), last(&with));
    assert!(longest(&without, 3) > GAP + TURN * 8);
}

/// **A client left out of a round for want of a block steps before the prompts go on** (TF-P02-142): the device refuses
/// every batch with a row that begins a block, and a lone step finds its block. Clients of different prompts begin their
/// blocks one at a time, so one is left out of a round and steps in the round behind it; clients of equal ones begin them
/// together, so no batch is left and each steps alone. No client waits a second gap for it.
///
/// **Mutation caught.** A driver whose round of everybody waits for the next gap makes a client of different prompts wait
/// 230 ms. One whose round is one client's step where no batch is left makes three equal ones wait 630 ms.
#[test]
fn a_client_left_out_for_want_of_a_block_waits_no_second_gap() {
    // (the clients that decode, the prompts of a burst, the words between two clients' prompts)
    for (decoders, burst, apart) in [(3, 4, 0), (4, 6, 0), (3, 4, 3)] {
        let words = |decoder: usize| 1 + apart * decoder;
        let short = ScriptedSteps::without_a_new_block;
        let rules = BackendRules {
            leaves_room_for_rows: true,
            ..BackendRules::UNBATCHED
        };
        let texts = texts_over(short, words, decoders, burst, rules);
        let wait = longest(&texts, decoders);
        // two rounds of the clients that decode, and the lone step of the one that begins a block
        let rounds = Duration::from_millis(2 * (17 + 3 * decoders as u64) + 20);
        assert!(
            wait <= GAP + rounds + TURN * (4 + burst as u32),
            "{decoders} beside {burst}, prompts {apart} words apart: {wait:?} in {texts:?}"
        );
    }
}

/// **A new answer does not step alone while the others stand**: all three seats draft, a verify is offered in every round, the
/// device takes nothing of it and says nothing, and no seat commits twice before each has committed once, however many tokens
/// it is behind.
///
/// **Mutation caught.** A round of one step where the offer was not taken: the new seat steps until it has caught up.
#[test]
fn a_new_answer_never_steps_alone_until_it_has_caught_up() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![(0..900).map(|at| at * at % 6).collect(); 3])
        .verifying()
        .drafting(4);
    let mut world = speculating_world(steps, 3, 800, true);
    let request =
        || ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    for _ in 0..2 {
        world.seat(&request()).expect("a seat");
    }
    for _ in 0..20 {
        world.advance().expect("a turn");
    }
    world.steps.borrow_mut().silent_verify = true;
    world.seat(&request()).expect("the new seat");
    let new = world.serving.in_flight_slots()[2].1;
    let mut stepped = Vec::new();
    for _ in 0..60 {
        if let Turn::Stepped { slot, .. } = world.advance().expect("a turn") {
            stepped.push(slot);
        }
    }
    let first = stepped.iter().position(|slot| *slot == new);
    let behind = &stepped[first.expect("the new seat's first token") + 1..];
    // whole rounds, wherever the first token fell in one
    let whole = behind
        .iter()
        .position(|slot| *slot == new)
        .expect("its second")
        + 1;
    let rounds = behind[whole..].as_chunks::<3>().0;
    assert!(rounds.len() >= 8, "{stepped:?}");
    for round in rounds {
        let seats: std::collections::BTreeSet<u32> = round.iter().map(|slot| slot.get()).collect();
        assert_eq!(
            seats.len(),
            3,
            "a seat stepped twice before another did: {stepped:?}"
        );
    }
}
