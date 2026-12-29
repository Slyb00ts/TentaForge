// =============================================================================
// File: tests/requests_behind.rs
// Description: A promise leaves the requests behind it the idle memory their seats need where
//              cached prefixes make its room, and takes it as before where they do not (ABI 95).
// Example: cargo test -p tenta-serving requests_behind
// =============================================================================

use super::{
    MODEL, PromptTurn, ServingRequest, credential, first_turns_beside_a_live_request, generation,
    open_ended_world, run_both, run_one, share_words,
};

/// The request whose prompt [`first_turns_beside_a_live_request`] published as its `prompt`th prefix, asked again.
fn asked_again(prompt: usize) -> ServingRequest {
    let content = format!("Ulica{prompt} ").repeat(80);
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// Seats a request of `words` words beside `cached` prefixes of 80 nobody came back for, with `behind` requests behind it on a
/// device that leaves each ten positions, its pool holding the promise and `spare` positions more. The prompts of the prefixes
/// `awaited` are queued behind it. Answers the counts the promise was asked with and the prefixes it dropped, by their number.
fn seated_beside(
    (words, cached): (usize, usize),
    behind: usize,
    spare: usize,
    came_back: bool,
    awaited: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let turns = vec![PromptTurn::of("user", &"Hej! ".repeat(words))];
    let asking = ServingRequest::generation(credential(), MODEL, turns);
    let (mut roomy, _) = first_turns_beside_a_live_request(cached);
    roomy.steps.borrow_mut().promises_asked.clear();
    roomy.seat(&asking).expect("seated with room to spare");
    let (_, slot, promise) = roomy.steps.borrow().promises_asked[0];

    let (mut world, published) = first_turns_beside_a_live_request(cached);
    assert_eq!(published.len(), cached);
    if came_back {
        world.runtime.treat_prefixes_as_come_back_for_test(true);
    }
    {
        let mut steps = world.steps.borrow_mut();
        steps.kept_for_each_waiting = 10;
        let taken = steps.pool_used() + steps.promised_beside(slot as usize);
        steps.budget = Some(taken + promise + spare);
        // (the card holds the whole pool: no prefix goes to keep a promise off the store)
        steps.card_blocks = None;
        steps.promises_asked.clear();
    }
    let queued = awaited.iter().map(|prompt| asked_again(*prompt));
    let queued = queued.map(|request| world.waiting_prompt(&request));
    let queued = queued.collect();
    world.runtime.note_requests_behind(behind, queued);
    world.seat(&asking).expect("the request is seated");
    let steps = world.steps.borrow();
    let asked = steps.promises_asked.iter();
    let asked = asked.filter(|(.., positions)| *positions == promise);
    let counts = asked.map(|(waiting, ..)| *waiting).collect();
    drop(steps);
    let dropped = share_words(&world, "drop").into_iter();
    let dropped = dropped.map(|(handle, ..)| {
        published
            .iter()
            .position(|cached| *cached == handle)
            .expect("one of the cached prefixes")
    });
    (counts, dropped.collect())
}

/// **A promise that would take what the requests behind it need is made room for from the cache**, and only by as many
/// prefixes as that takes; with nobody behind, or with room for them all, it is asked once and drops nothing.
///
/// **Mutation.** Ask with nobody waiting always: the first row drops nothing. Drop every prefix there is: it drops four. Ask
/// again with the count after the give: the asks are not two.
#[test]
fn a_promise_leaves_the_requests_behind_it_their_room() {
    let seated = |behind, spare| seated_beside((30, 4), behind, spare, false, &[]);
    assert_eq!(seated(2, 0), (vec![2, 0], vec![0]));
    assert_eq!(seated(0, 0), (vec![0], vec![]));
    assert_eq!(seated(2, 20), (vec![2], vec![]));
}

/// **Nothing is dropped in vain**: prefixes that cannot close the gap stay, and so do those somebody came back for; the promise
/// is asked again with nobody waiting and takes the idle memory as it always did.
///
/// **Mutation.** Drop what the cache has whatever it closes: the first row drops the one there is. Count a prefix somebody came back for:
/// the second drops one.
#[test]
fn a_prefix_is_dropped_for_the_requests_behind_only_where_it_closes_the_gap() {
    let one = seated_beside((200, 1), 1_000, 0, false, &[]);
    assert_eq!(one, (vec![1_000, 0], vec![]));
    let come_back = seated_beside((30, 4), 2, 0, true, &[]);
    assert_eq!(come_back, (vec![2, 0], vec![]));
}

/// **No prefix goes that a queued request would attach**: the oldest one, awaited by two of them, stays and the next closes the
/// gap alone; where all are awaited none goes, and the promise takes the idle memory as it did.
///
/// **Mutations.** Leave the queued prompts out of the choice: the first row drops the oldest. Leave the awaited out only once
/// the choice is weighed: the first row drops nothing.
#[test]
fn a_prefix_a_queued_request_would_attach_stays() {
    let seated = |cached, awaited: &[usize]| seated_beside((30, cached), 2, 0, false, awaited);
    assert_eq!(seated(4, &[0, 0]), (vec![2, 0], vec![1]));
    assert_eq!(seated(4, &[0, 1, 3]), (vec![2, 0], vec![2]));
    assert_eq!(seated(1, &[0]), (vec![2, 0], vec![]));
}

/// **A request's own room comes from the prefixes a queued one would attach last**: the oldest, awaited, goes behind the others, and it
/// still goes where the others do not close the gap or where there is no other.
///
/// **Mutations.** Leave the order by age: the first look names the oldest. Leave the awaited out: the second look names one prefix less.
#[test]
fn a_requests_room_takes_an_awaited_prefix_last() {
    let (world, published) = first_turns_beside_a_live_request(3);
    world.steps.borrow_mut().card_blocks = None;
    let looked = |gap| {
        let room = world.runtime.cached_room_for_test(gap);
        room.into_iter()
            .map(|(handle, _)| handle)
            .collect::<Vec<_>>()
    };
    assert_eq!(looked(1), published[..1]);
    let awaiting = |prompts: &[usize]| {
        let queued = prompts.iter().map(|prompt| asked_again(*prompt));
        let queued = queued.map(|request| world.waiting_prompt(&request));
        let queued: Vec<_> = queued.collect();
        world.runtime.note_requests_behind(queued.len(), queued);
    };
    awaiting(&[0]);
    assert_eq!(looked(1), published[1..2]);
    assert_eq!(
        looked(usize::MAX),
        [published[1], published[2], published[0]]
    );
    awaiting(&[0, 1, 2]);
    assert_eq!(looked(usize::MAX), published);
}

/// **A queued prompt is looked up once until the tree changes**: asked again it costs no lookup, a prompt that joins the queue costs its
/// own, one told again its first; a prefix dropped is awaited no longer, and every prompt is looked up again then.
///
/// **Mutations.** Look up at every ask: the second ask counts four. Leave a drop out of the tree's changes: the dropped prefix is
/// still awaited. Look only for new prompts: the same.
#[test]
fn a_queued_prompt_is_looked_up_again_only_once_the_tree_changed() {
    let (world, published) = first_turns_beside_a_live_request(3);
    let prompts = [0, 1, 2].map(|prompt| world.waiting_prompt(&asked_again(prompt)));
    let queue = |queued: &[usize]| {
        let queued: Vec<_> = queued
            .iter()
            .map(|prompt| prompts[*prompt].clone())
            .collect();
        world.runtime.note_requests_behind(queued.len(), queued);
    };
    let awaited = || world.runtime.prefixes_awaited_for_test();
    queue(&[0, 1]);
    assert_eq!(awaited(), (published[..2].to_vec(), 2));
    assert_eq!(awaited(), (published[..2].to_vec(), 2));
    queue(&[0, 1, 2]);
    assert_eq!(awaited(), (published.clone(), 3));
    queue(&[2]);
    assert_eq!(awaited(), (published[2..].to_vec(), 3));
    queue(&[0, 1, 2]);
    assert_eq!(awaited(), (published.clone(), 5));
    world.runtime.drop_prefix_for_test(published[1]);
    assert_eq!(awaited(), (vec![published[0], published[2]], 8));
}

/// **What is awaited is read when room is looked for**, not when the queue was told: a prompt queued before its beginning was
/// cached keeps the prefix published since, though the runtime was told of it once.
///
/// **Mutation.** Look the prompts up as they are told: the second look gives the prefix.
#[test]
fn what_a_queued_request_attaches_is_read_at_each_look() {
    let (mut world, published) = first_turns_beside_a_live_request(2);
    {
        let mut steps = world.steps.borrow_mut();
        steps.moves_async = false;
        // (the card holds the whole pool: no prefix goes for the prompt answered below)
        steps.card_blocks = None;
    }
    let looked = |world: &super::ConcurrentWorld| {
        let room = world.runtime.room_beside_the_waiting_for_test(usize::MAX);
        room.into_iter()
            .map(|(handle, _)| handle)
            .collect::<Vec<_>>()
    };
    let queued = vec![world.waiting_prompt(&asked_again(2))];
    world.runtime.note_requests_behind(1, queued);
    assert_eq!(looked(&world), published);
    run_one(&mut world, &asked_again(2)).expect("the prompt is answered");
    // (no seat maps the prefixes any more, so each frees its blocks)
    for slot in [0, 1] {
        let slot = tenta_executor::slot::RequestSlotId::new(slot);
        crate::execute::ModelStepExecutor::truncate_seat(&mut *world.steps.borrow_mut(), slot, 0)
            .expect("an idle seat is cut");
    }
    let now = share_words(&world, "publish");
    assert_eq!(now.len(), 3, "its prompt was published");
    assert_eq!(looked(&world), published);
    // (it left the queue, and the next word before a turn says so: nothing is kept for it)
    world.runtime.note_requests_behind(0, Vec::new());
    assert_eq!(looked(&world).len(), 3);
}

/// **A growing request is never refused for those who wait**: beside 32 requests a device leaves more than its whole pool each,
/// two requests write to their own end; every ask short beside them is asked again beside nobody, once.
///
/// **Mutation.** Take a short answer to the count for the promise's: both end `length` with the pool named as the reason.
#[test]
fn a_growing_request_is_never_refused_for_those_who_wait() {
    let mut world = open_ended_world(Some(100_000));
    world.steps.borrow_mut().kept_for_each_waiting = 1 << 20;
    world.runtime.note_requests_behind(32, Vec::new());
    world.seat(&generation()).expect("the first request");
    world.seat(&generation()).expect("the second request");
    let seated = world.steps.borrow().promises_asked.len();
    let answers = run_both(&mut world);
    assert_eq!(answers.len(), 2);
    for answer in &answers {
        assert!(answer.capacity_stop().is_none());
        assert_eq!(answer.generated_tokens(), 24);
    }
    let asked = &world.steps.borrow().promises_asked;
    assert!(asked.len() > seated, "no request grew");
    for pair in asked.chunks(2) {
        let [(32, slot, positions), (0, again, same)] = pair else {
            panic!("{pair:?}");
        };
        assert_eq!((slot, positions), (again, same));
    }
}

/// The watermark asks for all handles and then a shorter prefix. A
/// stable tree takes a single walk even across many rounds. Only chain
/// weights may be reused, never the counts reported by the backend.
#[test]
fn the_watermark_reads_the_card_but_walks_the_same_chain_once() {
    let (world, published) = first_turns_beside_a_live_request(3);
    let room = |gap| world.runtime.cached_room_for_test(gap);
    let full = room(usize::MAX);
    assert_eq!(full.iter().map(|&(h, _)| h).collect::<Vec<_>>(), published);
    let walks = world.runtime.chain_walks_for_test();
    assert!(walks > 0);
    let asks = world.steps.borrow().holding_asks.get();
    for _ in 0..5 {
        assert_eq!(room(1), &full[..1]);
        assert_eq!(room(usize::MAX), full);
    }
    assert_eq!(world.runtime.chain_walks_for_test(), walks);
    assert!(world.steps.borrow().holding_asks.get() >= asks + 20);
    world.runtime.drop_prefix_for_test(published[0]);
    assert_eq!(room(usize::MAX), &full[1..]);
    assert!(world.runtime.chain_walks_for_test() > walks);
}
