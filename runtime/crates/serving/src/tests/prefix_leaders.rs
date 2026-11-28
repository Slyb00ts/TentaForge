// =============================================================================
// File: tests/prefix_leaders.rs
// Description: A request whose prompt shares a long beginning with one still prefilling waits for
//              that leader's publication and attaches it (TF-P02-120): identical prompts at once,
//              a shorter shared part, a cancelled leader, chains of leaders, the cache off, a
//              model whose seats cannot rewind, and requests that share nothing.
// Example: cargo test -p tenta-serving prefix_leaders
// =============================================================================

//! These tests drive [`super::ConcurrentWorld`] the way `tenta serve`'s seating loop does: every
//! queued request is offered a seat at each pass, one put off for a leader
//! ([`ServingRefusal::PrefixLeaderPrefilling`]) stays queued in its order, and the driver takes a
//! turn between passes. What they read is the scripted executor's record of the group 28 words and
//! the prefill chunks, and each answer's own reused-prefix count.

use super::{
    ConcurrentWorld, LeavesAfter, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, credential,
    long_generation, rebuilt_runtime, share_words, unrelated_generation,
};
use crate::entry::ServingAnswer;
use crate::error::ServingRefusal;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;

/// One seat's script: a few tokens and the end of the sequence.
fn script() -> Vec<u32> {
    vec![1, 2, 3, 4, 5, 1, 2, 3, SCRIPT_END_OF_SEQUENCE]
}

/// A world of `seats` seats over a backend that shares blocks (ADR-0052).
fn sharing_world(seats: usize) -> ConcurrentWorld {
    ConcurrentWorld::over(
        ScriptedSteps::new(Vec::new())
            .holding(vec![script(); seats])
            .sharing_blocks(),
    )
    .expect("a sharing world")
}

/// The same world over a model whose seats cannot rewind, with a snapshot store (ADR-0053).
fn snapshot_world(seats: usize) -> ConcurrentWorld {
    ConcurrentWorld::over(
        ScriptedSteps::new(Vec::new())
            .holding(vec![script(); seats])
            .not_rewinding()
            .snapshotting(8),
    )
    .expect("a snapshot world")
}

/// A prompt of `parts`, each `(word, times)`, concatenated.
fn prompt(parts: &[(&str, usize)]) -> ServingRequest {
    let content: String = parts
        .iter()
        .map(|(word, times)| word.repeat(*times))
        .collect();
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// **What serving a queue came to**: each request's answer in queue order, and how many seatings
/// were put off for a leader.
struct Served {
    answers: Vec<ServingAnswer>,
    put_off: usize,
}

/// **Serves `queue` as the server's seating loop does**: at each pass every queued request is
/// offered a seat in order, a put-off one stays queued in its order, and the driver takes a turn.
/// A put-off request with nothing in flight is a deadlock, and fails the test.
fn serve(world: &mut ConcurrentWorld, queue: &[ServingRequest]) -> Served {
    let mut pending: Vec<usize> = (0..queue.len()).collect();
    let mut identifiers = vec![None; queue.len()];
    let mut answers = Vec::new();
    let mut put_off = 0;
    for _ in 0..4_000 {
        let mut still = Vec::new();
        for index in pending {
            match world.seat(&queue[index]) {
                Ok(identifier) => identifiers[index] = Some(identifier),
                Err(ServingRefusal::PrefixLeaderPrefilling { .. }) => {
                    put_off += 1;
                    still.push(index);
                }
                Err(refusal) => panic!("request {index} refused: {refusal}"),
            }
        }
        pending = still;
        if world.serving.in_flight() == 0 {
            assert!(
                pending.is_empty(),
                "requests {pending:?} wait with nobody in flight: a deadlock"
            );
            break;
        }
        world.advance().expect("a turn");
        answers.extend(world.serving.take_answers());
    }
    assert!(pending.is_empty(), "requests {pending:?} were never seated");
    let mut ordered = Vec::new();
    for identifier in identifiers {
        let identifier = identifier.expect("every request was seated");
        let at = answers
            .iter()
            .position(|answer| answer.request() == identifier)
            .expect("every seated request was answered");
        ordered.push(answers.swap_remove(at));
    }
    Served {
        answers: ordered,
        put_off,
    }
}

/// The same world, its runtime holding no newcomer for a leader.
fn not_holding(mut world: ConcurrentWorld) -> ConcurrentWorld {
    rebuilt_runtime(&mut world, |runtime| {
        runtime.waiting_for_prefix_leaders(false)
    });
    world
}

/// **Two identical prompts at once: the second waits for the first's publication, attaches it on
/// the chunk grid and answers what it answers without the wait.**
///
/// The leader is seated and registered; the follower, offered a seat while the leader's prompt is
/// still unwritten, is put off having touched nothing. Once the leader's last chunk lands and its
/// prompt is published the follower is seated, attaches the leader's prefix (the prompt's last
/// grid point one token short of the prompt), and its first prefill chunk starts there. Without the
/// hold both prefill from zero and nothing is reused; the committed tokens are the same.
///
/// **Mutation.** Answer `None` from `ExecutorFlowRuntime::held_for_leader` (or skip `lead` in
/// `open_with_prefix`): the follower is seated at once, reuses nothing, and this fails.
#[test]
fn an_identical_prompt_waits_for_the_one_prefilling_and_attaches_its_prefix() {
    let mut world = sharing_world(2);
    let served = serve(&mut world, &[long_generation(), long_generation()]);
    let prompt = served.answers[0].prompt_tokens();
    let expected = (prompt - 1) - (prompt - 1) % super::PREFILL_CHUNK;
    assert!(served.put_off >= 1, "the follower was not put off");
    assert_eq!(served.answers[0].reused_prefix_tokens(), 0, "the leader");
    assert_eq!(
        served.answers[1].reused_prefix_tokens(),
        expected,
        "the follower attached the leader's prefix on the grid"
    );
    let published = share_words(&world, "publish");
    assert_eq!(published.len(), 1, "only the leader published");
    assert_eq!(
        share_words(&world, "attach"),
        vec![(published[0].0, 1, expected)],
        "the follower's seat attached the leader's handle"
    );
    let starts: Vec<u64> = world
        .steps
        .borrow()
        .prefilled
        .iter()
        .map(|chunk| chunk.0)
        .collect();
    assert!(
        starts.contains(&(expected as u64)),
        "no prefill chunk started at the attached position: {starts:?}"
    );
    let counts = world.runtime.prefix_cache_counts().expect("a live cache");
    assert_eq!((counts.hits, counts.reused_tokens), (1, expected as u64));
    assert!(counts.leader_waits >= 1, "{counts:?}");

    let mut cold = not_holding(sharing_world(2));
    let unheld = serve(&mut cold, &[long_generation(), long_generation()]);
    assert_eq!(unheld.put_off, 0);
    assert_eq!(unheld.answers[1].reused_prefix_tokens(), 0);
    for (held, cold) in served.answers.iter().zip(&unheld.answers) {
        assert_eq!(
            held.committed_tokens(),
            cold.committed_tokens(),
            "a hit after the wait answers what a miss answered"
        );
    }
}

/// **A follower whose leader is cancelled before it published does not wait for it**: the
/// leader's publisher goes with its flow, the follower is seated at the next pass and prefills from
/// zero, publishing the prompt itself.
///
/// **Mutation.** Drop `PromptPublisher`'s `Drop` (the leader stays registered): the follower is put
/// off with nobody in flight, which [`serve`] fails as a deadlock.
#[test]
fn a_follower_proceeds_when_its_leader_is_cancelled() {
    let mut world = sharing_world(2);
    world
        .seat_over(
            &long_generation(),
            Box::new(LeavesAfter { after: 0, sent: 0 }),
        )
        .expect("the leader is seated");
    assert!(matches!(
        world.seat(&long_generation()),
        Err(ServingRefusal::PrefixLeaderPrefilling { .. })
    ));
    // The leader's client has gone: the next turn cancels it before any of its prompt is written.
    let _turn = world.advance().expect("a turn");
    let failures = world.serving.take_failures();
    assert_eq!(failures.len(), 1, "the leader was cancelled");
    let served = serve(&mut world, &[long_generation()]);
    assert_eq!(served.put_off, 0, "nobody is left to wait on");
    assert_eq!(served.answers[0].reused_prefix_tokens(), 0);
    assert_eq!(
        share_words(&world, "publish").len(),
        1,
        "the follower published"
    );
}

/// **A follower sharing only a beginning waits for it and attaches that part**, on the grid, and
/// prefills the rest of its own prompt; a request sharing less than the gain floor with every
/// leader does not wait.
///
/// **Mutation.** Weigh the leader's whole publication instead of the shared part
/// (`owed` for `owed.min(common)` in `SharedPrefixes::awaited`): the request sharing a small share
/// of its prompt is put off and the second half fails.
#[test]
fn a_shorter_shared_beginning_is_waited_for_and_attached_alone() {
    let leader = prompt(&[("Witaj ", 50), ("Ubrze! ", 10)]);
    let follower = prompt(&[("Witaj ", 50), ("Hej! ", 60)]);
    let mut world = sharing_world(2);
    let served = serve(&mut world, &[leader, follower]);
    let reused = served.answers[1].reused_prefix_tokens();
    let own = served.answers[1].prompt_tokens();
    assert!(served.put_off >= 1, "the follower was not put off");
    assert!(
        reused > 0
            && reused.is_multiple_of(super::PREFILL_CHUNK)
            && own > reused + super::PREFILL_CHUNK,
        "reused {reused} of its {own}"
    );

    // A small share of its prompt shared: the second request is seated at once.
    let mut world = sharing_world(2);
    let leader = prompt(&[("Wit", 40), ("Ubrze! ", 60)]);
    let other = prompt(&[("Wit", 40), ("Hej! ", 80)]);
    let served = serve(&mut world, &[leader, other]);
    assert_eq!(served.put_off, 0);
    assert_eq!(served.answers[1].reused_prefix_tokens(), 0);
}

/// **Requests that share nothing, and every request of a composition with the cache off, are
/// seated at once**: the hold is a no-op for them.
///
/// **Mutation.** Weigh a leader's whole publication (`owed` for `owed.min(common)` in
/// `SharedPrefixes::awaited`): the unrelated prompt is put off and the first half fails. With the
/// cache off nobody leads (a leader is registered only by a publisher), so the second half holds
/// by construction and guards against a hold added outside the cache's own road.
#[test]
fn distinct_prompts_and_a_cache_switched_off_are_never_held() {
    let mut world = sharing_world(2);
    let served = serve(&mut world, &[long_generation(), unrelated_generation()]);
    assert_eq!(served.put_off, 0);
    let counts = world.runtime.prefix_cache_counts().expect("a live cache");
    assert_eq!(counts.leader_waits, 0);

    let mut off = sharing_world(2);
    rebuilt_runtime(&mut off, |runtime| runtime.caching_prefixes(false));
    let served = serve(&mut off, &[long_generation(), long_generation()]);
    assert_eq!(served.put_off, 0);
    assert!(
        off.steps.borrow().share_calls.is_empty(),
        "the cache is off"
    );
}

/// **A waived hold seats the request at once**: the server waives it for a request that has
/// waited [`crate::prefix_cache::PREFIX_LEADER_PATIENCE`], and the waiver is taken by that one
/// open only.
///
/// **Mutation.** Ignore `leader_hold_waived` in `ExecutorFlowRuntime::open`: the second seating is
/// put off and this fails.
#[test]
fn a_waived_hold_seats_the_request_at_once_and_only_that_one() {
    let mut world = sharing_world(3);
    world.seat(&long_generation()).expect("the leader");
    world.runtime.waive_next_leader_hold();
    world
        .seat(&long_generation())
        .expect("the waived request is seated without waiting");
    assert!(matches!(
        world.seat(&long_generation()),
        Err(ServingRefusal::PrefixLeaderPrefilling { .. })
    ));
}

/// **A chain of shared beginnings never deadlocks, and each request attaches the most it can**:
/// A, B and C share `P1`, B and C also `P2`. A is the leader; B and C wait for it (they share `P1`
/// with it). Once A publishes, B is seated first (arrival order), attaches `P1` and becomes the
/// leader of `P1 + P2`, for which C waits again and then attaches. A put-off request is never a
/// leader, so the waits form no cycle.
///
/// **Mutation.** Register no leader for a request that attached a hit (no `lead` in
/// `open_with_prefix` when `reusable > 0`): C is seated beside B, attaches only `P1`, and this
/// fails.
#[test]
fn a_chain_of_shared_beginnings_never_deadlocks_and_each_attaches_the_most_it_can() {
    let a = prompt(&[("Witaj ", 100), ("Ubrze! ", 10)]);
    let b = prompt(&[("Witaj ", 100), ("ze! ", 75), ("Ubrze! ", 10)]);
    let c = prompt(&[("Witaj ", 100), ("ze! ", 75), ("Hej! ", 60)]);
    let mut world = sharing_world(3);
    let served = serve(&mut world, &[a, b, c]);
    let reused: Vec<usize> = served
        .answers
        .iter()
        .map(ServingAnswer::reused_prefix_tokens)
        .collect();
    assert_eq!(reused[0], 0, "{reused:?}");
    assert!(reused[1] > 0, "B attached A's prefix: {reused:?}");
    assert!(
        reused[2] >= reused[1] + 2 * super::PREFILL_CHUNK,
        "C attached B's longer prefix: {reused:?}"
    );
    assert!(served.put_off >= 3, "B once, C twice: {}", served.put_off);
}

/// **Over a model whose seats cannot rewind the hold applies only at a snapshot point**
/// (ADR-0053): an identical prompt waits for the leader's snapshot at its last grid point and
/// attaches exactly there; a prompt sharing only a beginning cannot reach that snapshot (a
/// snapshot hits only at its own end) and is not held.
///
/// **Mutation.** Answer the block rule in `SharedPrefixes::awaited` for a tree of snapshots too:
/// the second request is put off and this fails.
#[test]
fn over_snapshots_only_a_reachable_snapshot_point_is_waited_for() {
    let mut world = snapshot_world(2);
    let served = serve(&mut world, &[long_generation(), long_generation()]);
    let prompt_tokens = served.answers[0].prompt_tokens();
    let point = prompt_tokens - prompt_tokens % super::PREFILL_CHUNK;
    assert!(served.put_off >= 1);
    assert_eq!(served.answers[1].reused_prefix_tokens(), point);
    assert_eq!(
        served.answers[1].committed_tokens(),
        served.answers[0].committed_tokens()
    );

    // A follower sharing only the leader's beginning waits for the grid point inside it: the
    // leader may publish any of its grid points, and publishes the one a newcomer was put off for
    // (TF-P02-133), which is where the follower attaches.
    let mut world = snapshot_world(2);
    let leader = prompt(&[("Witaj ", 50), ("Ubrze! ", 20)]);
    let follower = prompt(&[("Witaj ", 50), ("Hej! ", 60)]);
    let served = serve(&mut world, &[leader, follower]);
    assert!(served.put_off >= 1);
    let reused = served.answers[1].reused_prefix_tokens();
    assert!(reused >= super::PREFILL_CHUNK, "{reused}");
    let follower_tokens = served.answers[1].prompt_tokens();
    let published: Vec<usize> = share_words(&world, "publish")
        .iter()
        .map(|(_, _, positions)| *positions)
        .collect();
    // The leader publishes the point it was waited for first, then its own end (alone on the
    // model while the follower waits); the follower, sharing a chunk with it, its own end.
    assert_eq!(published.first(), Some(&reused), "{published:?}");
    assert_eq!(
        published.last(),
        Some(&(follower_tokens - follower_tokens % super::PREFILL_CHUNK)),
        "{published:?}"
    );
}

/// **A short prompt sharing a beginning with a long one still prefilling does not wait for all
/// of it** (critic H2): a dense leader publishes only when its whole prompt is written, and the
/// leader has far more left to write than the follower would save, so the follower is seated at
/// once (and, shortest first, written first).
///
/// **Mutation.** Drop the left-to-write clause of `worth_waiting`: the follower is put off and
/// this fails.
#[test]
fn a_short_prompt_does_not_wait_for_a_long_leader_to_be_written() {
    let leader = prompt(&[("Witaj ", 50), ("Ubrze! ", 170)]);
    let follower = prompt(&[("Witaj ", 50), ("Hej! ", 20)]);
    let mut world = sharing_world(2);
    let served = serve(&mut world, &[leader, follower]);
    assert_eq!(served.put_off, 0);
}

/// **A model whose publications miss holds nobody once one missed** (critic H1): a backend that
/// declares sharing but shares nothing on this model (a member, a pipeline span) answers every
/// publication a miss, and a follower would only wait to prefill from zero.
///
/// **Mutation.** Drop the missed-publication test from `SharedPrefixes::awaited`: the second
/// burst's follower is put off and this fails.
#[test]
fn a_model_whose_publications_miss_holds_nobody() {
    let mut world = ConcurrentWorld::over(
        ScriptedSteps::new(Vec::new())
            .holding(vec![script(); 2])
            .missing_publications(),
    )
    .expect("a world");
    // The first burst may wait once: nothing has been published yet.
    let first = serve(&mut world, &[long_generation(), long_generation()]);
    assert_eq!(first.answers[1].reused_prefix_tokens(), 0);
    // Another prompt, so no warm seat offers it anything.
    let second = serve(
        &mut world,
        &[unrelated_generation(), unrelated_generation()],
    );
    assert_eq!(
        second.put_off, 0,
        "a follower waited for a publication that misses"
    );
    assert!(share_words(&world, "attach").is_empty());
}

/// **Equal short prompts wait too** (TF-P02-120b): two copies of a prompt whose hit is one grid
/// unit, half of it; the second waits for the first and attaches that unit, since prefilling it
/// beside the leader writes the same positions twice in the slice both share.
///
/// **Mutation.** Ask two grid units of saving again (`gain >= 2 * grid` in `worth_waiting`): the
/// second copy is seated at once and reuses nothing.
#[test]
fn equal_short_prompts_wait_for_one_grid_unit() {
    let short = || prompt(&[("Witaj ", 32)]);
    let mut world = sharing_world(2);
    let served = serve(&mut world, &[short(), short()]);
    assert!(served.put_off >= 1, "the second copy was not put off");
    assert_eq!(
        served.answers[1].reused_prefix_tokens(),
        super::PREFILL_CHUNK
    );
}

/// **Two prompts each sent twice, all at once, over a tree of snapshots: every copy waits for its
/// first and attaches it** (TF-P02-133: the seen-prompt rule keeps TF-P02-120's pairs cell; the
/// fixture's tenant holds four requests at once).
///
/// **Mutation.** Drop `want_from_leaders` from the hold: a leader may skip the point its copy waits
/// for and a copy misses.
#[test]
fn pairs_at_once_over_snapshots_all_hit() {
    let mut world = snapshot_world(4);
    let words = ["Alfa ", "Bravo "];
    let once: Vec<ServingRequest> = words
        .iter()
        .enumerate()
        .map(|(index, word)| prompt(&[(word, 60 + 9 * index)]))
        .collect();
    // A warm-up of two distinct prompts first, as the card cells do: the pairs land on its seats.
    let warm = [prompt(&[("Zulu ", 70)]), prompt(&[("Yankee ", 80)])];
    let _warmed = serve(&mut world, &warm);
    let queue: Vec<ServingRequest> = once.iter().chain(once.iter()).cloned().collect();
    let served = serve(&mut world, &queue);
    let hits = served.answers[2..]
        .iter()
        .filter(|answer| answer.reused_prefix_tokens() > 0)
        .count();
    assert_eq!(hits, 2, "every copy attaches its first");
}
