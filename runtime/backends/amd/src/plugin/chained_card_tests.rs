// =============================================================================
// File: chained_card_tests.rs
// Description: ABI 44 group 41 (chained greedy rounds) and ABI 70 (chained sampled picks) on one card and on a group: over a schedule where seats join, leave and are reused, every pick of a chained round equals the unchained step_greedy or step_sampled pick of a twin seat holding the same tokens, alone and in batches; a row behind a pick that was no token answers the no-token record and leaves the other rows bit-equal; a collect while the next round runs answers the same picks; every BUSY case has no effect.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::chained_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting**, through the adapter's own admission of every word. Each test loads its
//! model through the words (the existing loaders' default paths), seats twin pairs that hold the same
//! prompt, steps one side with `step_greedy` (every row a pick, the unchained road) and the other with
//! `enqueue_step_greedy` / `collect_step_greedy`, and holds every pick of the second to the first's.
//! Every test opens `/dev/kfd` and is `#[ignore]`d: a card runs one GPU process at a time.

use super::async_card_tests::{load_qwen_file, step, try_load_qwen_spanning};
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use std::time::Duration;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    BatchedStepRepr, CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr,
    GreedyPickRepr, SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED, SampledPickRepr, SamplingParamsRepr,
    VerifyRunInput,
};
use tenta_device::plugin::status::Status;

/// The 27B hybrid file every one-card test of the mixed engine loads.
fn qwen38() -> std::path::PathBuf {
    path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
    )
}

/// The small hybrid file.
fn qwen_small() -> std::path::PathBuf {
    path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    )
}

/// A deterministic draw.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn chained(slot: u32, token: u32, position: u64, previous: bool) -> ChainedStepRepr {
    ChainedStepRepr {
        struct_size: std::mem::size_of::<ChainedStepRepr>(),
        slot,
        token: if previous { 0 } else { token },
        position,
        token_source: if previous {
            CHAINED_TOKEN_PREVIOUS_PICK
        } else {
            CHAINED_TOKEN_GIVEN
        },
        reserved: 0,
    }
}

/// `step_greedy` of `steps`, every row a pick: the unchained road's records.
fn unchained(host: &mut Host, text: &Resident, steps: &[BatchedStepRepr]) -> Vec<GreedyPickRepr> {
    let seat = host.seat(text, 0);
    let flags = vec![1_u8; steps.len()];
    let mut picks = vec![GreedyPickRepr::default(); steps.len()];
    let mut marks = vec![0_u8; steps.len()];
    let mut rows: Vec<&mut [f32]> = Vec::new();
    let answered = host
        .adapter
        .step_greedy(
            text.executable,
            &seat,
            steps,
            &flags,
            &mut rows,
            &mut picks,
            &mut marks,
        )
        .expect("step_greedy");
    assert_eq!(answered, steps.len() as u64);
    picks
}

/// Enqueues `ticket`; a refused round panics naming the device's recorded reason (ABI 42), the rule
/// and the card that refused it.
fn enqueue(host: &mut Host, text: &Resident, steps: &[ChainedStepRepr], ticket: u64) {
    let seat = host.seat(text, 0);
    if let Err(refusal) = host
        .adapter
        .enqueue_step_greedy(text.executable, &seat, steps, ticket)
    {
        let reason = host
            .adapter
            .refusal_reason(host.device)
            .ok()
            .and_then(|record| record.text().map(str::to_owned))
            .unwrap_or_default();
        panic!("ticket {ticket} enqueued: {refusal:?}: reason: {reason}");
    }
}

fn collect(host: &mut Host, text: &Resident, ticket: u64, steps: usize) -> Vec<GreedyPickRepr> {
    let mut picks = vec![GreedyPickRepr::default(); steps];
    let written = host
        .adapter
        .collect_step_greedy(text.executable, ticket, &mut picks)
        .unwrap_or_else(|refusal| panic!("ticket {ticket} collected: {refusal:?}"));
    assert_eq!(written, steps as u64);
    picks
}

/// `side` twin pairs holding the same prompt: pair `p` is reference seat `p` and chained seat
/// `p + side`. Answers each pair's next token and position, the twins' prompts held equal.
fn twins(
    host: &mut Host,
    text: &Resident,
    prompts: &[Vec<u32>],
    side: u32,
    room: u64,
    vocabulary: usize,
) -> (Vec<u32>, Vec<u64>) {
    let mut next = Vec::new();
    let mut at = Vec::new();
    for pair in 0..side {
        let prompt = &prompts[pair as usize % prompts.len()];
        for slot in [pair, pair + side] {
            host.fresh_seat(text, slot, prompt.len() as u64 + room);
        }
        let first = host
            .prompt(text, pair, prompt, 64, vocabulary)
            .expect("the reference seat's prompt");
        let twin = host
            .prompt(text, pair + side, prompt, 64, vocabulary)
            .expect("the chained seat's prompt");
        assert_eq!(
            argmax(&first),
            argmax(&twin),
            "pair {pair}: the twins agree"
        );
        next.push(argmax(&first));
        at.push(prompt.len() as u64);
    }
    (next, at)
}

/// **The schedule both roads run** (the NVIDIA test's shape): round `r` steps the pairs a draw
/// chooses, of a size cycling through `sizes`, in an order reversed every other draw, so seats join,
/// leave and come back, and a round's rows stand in another order than the round before.
fn schedule(side: u32, sizes: &[usize], rounds: usize) -> Vec<Vec<u32>> {
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
    (0..rounds)
        .map(|round| {
            let size = sizes[round % sizes.len()].min(side as usize).max(1);
            let mut pairs: Vec<u32> = (0..side).collect();
            for index in (1..pairs.len()).rev() {
                let other = (draw.next() % (index as u64 + 1)) as usize;
                pairs.swap(index, other);
            }
            pairs.truncate(size);
            if draw.next().is_multiple_of(2) {
                pairs.reverse();
            }
            pairs
        })
        .collect()
}

/// **Both roads over `schedule`**, the unchained one first: every round of the reference seats is
/// stepped with `step_greedy` before any chained round is enqueued, because any other word on the
/// model completes the chained rounds in flight into staging (ADR-0064 §2, group 41), after which a
/// round can no longer read the one before it on the card and is answered `BUSY`. Then the chained
/// road runs a round behind on the card: round `r`'s ticket is enqueued, then round `r - 1`'s
/// collected, with no other word between. A pair the round before carried reads its pick on the card
/// (`PREVIOUS_PICK`); any other is given the token its last collect answered. Every chained pick is
/// held to the unchained pick of the same round and pair; after the last round a third, unchained,
/// step of every pair is held equal too (the state the chained rounds left). With `pause`, every
/// other collect waits first, so the next round is sometimes still queued and sometimes already
/// running while the round before is read (T5).
fn chained_matches_unchained(
    host: &mut Host,
    text: &Resident,
    side: u32,
    plan: &[Vec<u32>],
    next: Vec<u32>,
    at: Vec<u64>,
    pause: Option<Duration>,
) {
    chained_matches_unchained_draining(host, text, side, plan, (next, at), pause, false);
}

/// [`chained_matches_unchained`] where a round the engine answers an ordinary `BUSY` behind the round on the card (a
/// seat with a ring drains its chain once a block, Gemma 4's) is taken as the host takes it, when `drains`: the round on
/// the card collected first (its picks held as every other), then the round enqueued again with every token given; and a
/// round refused with none on the card (a rank whose lanes take a new block) is an ordinary step.
fn chained_matches_unchained_draining(
    host: &mut Host,
    text: &Resident,
    side: u32,
    plan: &[Vec<u32>],
    (mut next, mut at): (Vec<u32>, Vec<u64>),
    pause: Option<Duration>,
    drains: bool,
) {
    let mut ch_next = next.clone();
    let mut ch_at = at.clone();
    // the unchained road, every round, before any chained word
    let mut expected: Vec<Vec<GreedyPickRepr>> = Vec::with_capacity(plan.len());
    for pairs in plan {
        let reference: Vec<BatchedStepRepr> = pairs
            .iter()
            .map(|&pair| step(pair, next[pair as usize], at[pair as usize]))
            .collect();
        let picks = unchained(host, text, &reference);
        for (pair, pick) in pairs.iter().zip(&picks) {
            next[*pair as usize] = pick.token;
            at[*pair as usize] += 1;
        }
        expected.push(picks);
    }
    // the chained road: enqueue, then collect the round before, nothing else between
    let mut live: Option<(u64, usize)> = None;
    let mut compared = 0_usize;
    let (mut drained, mut plain) = (0_usize, 0_usize);
    for (round, pairs) in plan.iter().enumerate() {
        let steps_of = |behind: Option<&Vec<u32>>, ch_next: &[u32]| -> Vec<ChainedStepRepr> {
            pairs
                .iter()
                .map(|&pair| {
                    let previous = behind.is_some_and(|carried| carried.contains(&pair));
                    chained(
                        pair + side,
                        ch_next[pair as usize],
                        ch_at[pair as usize],
                        previous,
                    )
                })
                .collect()
        };
        let behind = live.map(|(_, before)| plan[before].clone());
        let steps = steps_of(behind.as_ref(), &ch_next);
        let ticket = 1_000 + round as u64;
        if drains {
            let seat = host.seat(text, 0);
            let refused = |host: &mut Host, steps: &[ChainedStepRepr]| {
                host.adapter
                    .enqueue_step_greedy(text.executable, &seat, steps, ticket)
                    .is_err()
            };
            if refused(host, &steps) {
                if let Some((before, index)) = live.take() {
                    let carried = &plan[index];
                    let picks = collect(host, text, before, carried.len());
                    for ((pair, pick), want) in carried.iter().zip(&picks).zip(&expected[index]) {
                        assert_eq!(pick, want, "round {index} pair {pair}: the chained pick");
                        ch_next[*pair as usize] = pick.token;
                        compared += 1;
                    }
                    drained += 1;
                }
                if refused(host, &steps_of(None, &ch_next)) {
                    let steps: Vec<BatchedStepRepr> = pairs
                        .iter()
                        .map(|&pair| {
                            step(pair + side, ch_next[pair as usize], ch_at[pair as usize])
                        })
                        .collect();
                    let picks = unchained(host, text, &steps);
                    assert_eq!(picks, expected[round], "round {round}, an ordinary step");
                    for (pair, pick) in pairs.iter().zip(&picks) {
                        ch_next[*pair as usize] = pick.token;
                        ch_at[*pair as usize] += 1;
                    }
                    plain += 1;
                    continue;
                }
            }
        } else {
            enqueue(host, text, &steps, ticket);
        }
        for &pair in pairs {
            ch_at[pair as usize] += 1;
        }
        if let Some((before, index)) = live.take() {
            if let Some(pause) = pause.filter(|_| round % 2 == 1) {
                std::thread::sleep(pause);
            }
            let carried = &plan[index];
            let picks = collect(host, text, before, carried.len());
            for ((pair, pick), want) in carried.iter().zip(&picks).zip(&expected[index]) {
                assert_eq!(pick, want, "round {index} pair {pair}: the chained pick");
                ch_next[*pair as usize] = pick.token;
                compared += 1;
            }
        }
        live = Some((ticket, round));
    }
    if let Some((before, index)) = live.take() {
        let carried = &plan[index];
        let picks = collect(host, text, before, carried.len());
        for ((pair, pick), want) in carried.iter().zip(&picks).zip(&expected[index]) {
            assert_eq!(pick, want, "the last round, pair {pair}");
            ch_next[*pair as usize] = pick.token;
            compared += 1;
        }
    }
    assert_eq!(ch_at, at, "both roads stand at the same positions");
    assert_eq!(ch_next, next, "and hold the same next tokens");
    // the state check: one more unchained step on both sides
    let all: Vec<u32> = (0..side).collect();
    let reference: Vec<BatchedStepRepr> = all
        .iter()
        .map(|&pair| step(pair, next[pair as usize], at[pair as usize]))
        .collect();
    let mirrored: Vec<BatchedStepRepr> = all
        .iter()
        .map(|&pair| step(pair + side, ch_next[pair as usize], ch_at[pair as usize]))
        .collect();
    assert_eq!(
        unchained(host, text, &reference),
        unchained(host, text, &mirrored),
        "the step after the chained rounds"
    );
    println!(
        "chained-picks rounds={} picks_compared={compared} side={side} drained={drained} plain={plain}",
        plan.len()
    );
    assert!(
        plain * 4 <= plan.len(),
        "{plain} rounds of {} were chained nowhere",
        plan.len()
    );
}

/// The kind and the parameters of `pair`'s step at `position` in a round of drawing and greedy seats: every pair but each
/// third draws, under its own temperature, nucleus and seed.
fn drawn(pair: u32, position: u64, soft_cap: f32) -> (u8, SamplingParamsRepr) {
    if pair % 3 == 2 {
        return (SAMPLED_KIND_GREEDY, SamplingParamsRepr::default());
    }
    let params = SamplingParamsRepr {
        temperature: 0.7 + pair as f32 * 0.1,
        top_p: if pair.is_multiple_of(2) { 0.95 } else { 1.0 },
        top_k: if pair == 4 { 40 } else { 0 },
        soft_cap,
        seed: 0x5eed + u64::from(pair),
        position,
    };
    (SAMPLED_KIND_SAMPLED, params)
}

/// A round's records of either kind, back in the order of its steps: each step's token and its record's other words.
fn in_step_order(
    kinds: &[u8],
    greedy: &[GreedyPickRepr],
    sampled: &[SampledPickRepr],
) -> Vec<(u32, u32, u32, u8)> {
    let (mut greedy, mut sampled) = (greedy.iter(), sampled.iter());
    kinds
        .iter()
        .map(|kind| {
            if *kind == SAMPLED_KIND_SAMPLED {
                let pick = sampled.next().expect("a sampled record a sampled step");
                (pick.token, pick.candidates, pick.draws, *kind)
            } else {
                let pick = greedy.next().expect("a greedy record a greedy step");
                (pick.token, pick.candidates, pick.value, *kind)
            }
        })
        .collect()
}

/// **A chained round of drawing and greedy seats answers `step_sampled`'s records** (ABI 70), over `plan`: the
/// unchained road first, then the chained one a round behind on the card, a drawing seat's token read on the card by the
/// round after. A round the engine answers an ordinary `BUSY` is taken as the host takes it: the one before collected,
/// then the round given its tokens (`drained`), or, refused with none on the card, an ordinary step (`plain`); at least
/// half of the rounds must ride behind another.
fn drawn_matches_unchained(
    host: &mut Host,
    text: &Resident,
    side: u32,
    plan: &[Vec<u32>],
    (mut next, mut at): (Vec<u32>, Vec<u64>),
    soft_cap: f32,
) {
    let (mut ch_next, mut ch_at) = (next.clone(), at.clone());
    let split = |pairs: &[u32], at: &[u64]| -> (Vec<u8>, Vec<SamplingParamsRepr>) {
        pairs
            .iter()
            .map(|&pair| drawn(pair, at[pair as usize], soft_cap))
            .unzip()
    };
    let count = |kinds: &[u8], kind: u8| kinds.iter().filter(|held| **held == kind).count();
    // the ordinary step of `pairs`, `shift` seats on: its records in the steps' order
    let ordinary = |host: &mut Host, pairs: &[u32], shift: u32, held: &[u32], at: &[u64]| {
        let steps: Vec<BatchedStepRepr> = pairs
            .iter()
            .map(|&pair| step(pair + shift, held[pair as usize], at[pair as usize]))
            .collect();
        let (kinds, params) = split(pairs, at);
        let mut greedy = vec![GreedyPickRepr::default(); count(&kinds, SAMPLED_KIND_GREEDY)];
        let mut sampled = vec![SampledPickRepr::default(); count(&kinds, SAMPLED_KIND_SAMPLED)];
        let mut marks = vec![0_u8; steps.len()];
        let seat = host.seat(text, 0);
        let mut rows: Vec<&mut [f32]> = Vec::new();
        let answered = host
            .adapter
            .step_sampled(
                text.executable,
                &seat,
                &steps,
                &kinds,
                &params,
                &mut rows,
                &mut greedy,
                &mut sampled,
                &mut marks,
            )
            .expect("step_sampled");
        assert_eq!(answered, steps.len() as u64);
        in_step_order(&kinds, &greedy, &sampled)
    };
    let mut expected = Vec::with_capacity(plan.len());
    for pairs in plan {
        let picks = ordinary(host, pairs, 0, &next, &at);
        for (pair, pick) in pairs.iter().zip(&picks) {
            next[*pair as usize] = pick.0;
            at[*pair as usize] += 1;
        }
        expected.push(picks);
    }
    let enqueue =
        |host: &mut Host, steps: &[ChainedStepRepr], pairs: &[u32], at: &[u64], ticket| {
            let (kinds, params) = split(pairs, at);
            let seat = host.seat(text, 0);
            host.adapter
                .enqueue_step_picks(text.executable, &seat, steps, &kinds, &params, ticket)
        };
    let collect = |host: &mut Host, ticket: u64, round: usize, held: &mut [u32]| {
        let pairs = &plan[round];
        let (kinds, _) = split(pairs, &vec![0; side as usize]);
        let mut greedy = vec![GreedyPickRepr::default(); count(&kinds, SAMPLED_KIND_GREEDY)];
        let mut sampled = vec![SampledPickRepr::default(); count(&kinds, SAMPLED_KIND_SAMPLED)];
        let written = host
            .adapter
            .collect_step_picks(text.executable, ticket, &mut greedy, &mut sampled)
            .unwrap_or_else(|refusal| panic!("ticket {ticket} collected: {refusal:?}"));
        assert_eq!(written, pairs.len() as u64);
        let picks = in_step_order(&kinds, &greedy, &sampled);
        assert_eq!(picks, expected[round], "round {round} of pairs {pairs:?}");
        for (pair, pick) in pairs.iter().zip(&picks) {
            held[*pair as usize] = pick.0;
        }
    };
    let mut live: Option<(u64, usize)> = None;
    let (mut behind, mut drained, mut plain) = (0_usize, 0_usize, 0_usize);
    for (round, pairs) in plan.iter().enumerate() {
        let steps_of = |carried: &[u32], held: &[u32]| -> Vec<ChainedStepRepr> {
            pairs
                .iter()
                .map(|&pair| {
                    let (token, position) = (held[pair as usize], ch_at[pair as usize]);
                    chained(pair + side, token, position, carried.contains(&pair))
                })
                .collect()
        };
        let ticket = 5_000 + round as u64;
        let carried = live.map_or(&[][..], |(_, before)| plan[before].as_slice());
        let steps = steps_of(carried, &ch_next);
        if enqueue(host, &steps, pairs, &ch_at, ticket).is_err() {
            if let Some((before, index)) = live.take() {
                collect(host, before, index, &mut ch_next);
                drained += 1;
            }
            let steps = steps_of(&[], &ch_next);
            if let Err(refusal) = enqueue(host, &steps, pairs, &ch_at, ticket) {
                let reason = host.adapter.refusal_reason(host.device);
                let picks = ordinary(host, pairs, side, &ch_next, &ch_at);
                assert_eq!(
                    picks, expected[round],
                    "round {round}, an ordinary step after {refusal:?}: {reason:?}"
                );
                for (pair, pick) in pairs.iter().zip(&picks) {
                    ch_next[*pair as usize] = pick.0;
                    ch_at[*pair as usize] += 1;
                }
                plain += 1;
                continue;
            }
        }
        for &pair in pairs {
            ch_at[pair as usize] += 1;
        }
        if let Some((before, index)) = live.take() {
            collect(host, before, index, &mut ch_next);
            behind += 1;
        }
        live = Some((ticket, round));
    }
    if let Some((before, index)) = live.take() {
        collect(host, before, index, &mut ch_next);
    }
    assert_eq!((&ch_at, &ch_next), (&at, &next), "both roads stand alike");
    assert!(
        behind * 2 >= plan.len(),
        "{behind} rounds rode behind another"
    );
    // the state the chained rounds left: one more unchained step on both sides
    let all = |shift: u32| -> Vec<BatchedStepRepr> {
        (0..side)
            .map(|pair| step(pair + shift, next[pair as usize], at[pair as usize]))
            .collect()
    };
    assert_eq!(
        unchained(host, text, &all(0)),
        unchained(host, text, &all(side)),
        "the step after the chained rounds"
    );
    println!(
        "drawn-in-the-chain rounds={} behind={behind} drained={drained} plain={plain} side={side}",
        plan.len()
    );
}

/// [`drawn_matches_unchained`] on a file of the mixed engine: one card (`ranks` one) or the pair.
fn drawn_run(qwen: &std::path::Path, ranks: usize, sizes: &[usize], rounds: usize) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let side = 8;
    let context = (rounds as u64 + 128).next_multiple_of(256);
    let room = rounds as u64 + 16;
    let (mut host, text, vocabulary, prompts) = open_model(qwen, 2 * side, context, ranks);
    let stood = twins(&mut host, &text, &prompts, side, room, vocabulary);
    let plan = schedule(side, sizes, rounds);
    drawn_matches_unchained(&mut host, &text, side, &plan, stood, 0.0);
}

/// **Drawn picks in the chain of the mixed engine**: Qwen3.5 0.8B and the 27B, 100 rounds over 8 pairs, two of three
/// drawing, batches of 1, 2, 3 and 8.
///
/// **Mutation caught.** The chained pass planned with no draw (`sampled_streams` left empty): the records are greedy ones.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf and the 19 GB Qwen 3.8 Q4_K_M file"]
fn chained_drawn_picks_are_the_unchained_picks_on_one_card() {
    drawn_run(&qwen_small(), 1, &[1, 2, 3, 8], 100);
    drawn_run(&qwen38(), 1, &[1, 2, 3, 8], 100);
}

/// **Drawn picks in the chain of the pair**: every rank draws from its own copy of the row and reads its own word.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 19 GB Qwen 3.8 Q4_K_M file"]
fn chained_drawn_picks_are_the_unchained_picks_on_the_tensor_pair() {
    drawn_run(&qwen38(), 2, &[1, 2, 3, 8], 100);
}

/// **Drawn picks in the chain of the dense Llama-family program** (Bielik 7B on card 1): the unchained road draws them on
/// the host from the row, the chain on the card.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf"]
fn chained_drawn_picks_are_the_unchained_picks_of_the_dense_program_on_card_1() {
    let bielik = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let (side, rounds) = (8, 100);
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let (text, vocabulary, prompts) = load_qwen_file(&mut host, &bielik, 2 * side, 256);
    let stood = twins(
        &mut host,
        &text,
        &prompts,
        side,
        rounds as u64 + 16,
        vocabulary,
    );
    let plan = schedule(side, &[1, 2, 3, 8], rounds);
    drawn_matches_unchained(&mut host, &text, side, &plan, stood, 0.0);
}

/// **Drawn picks in the chain of a Gemma 4 pair**, each rank capping the row and drawing on its own card (E2B).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs gemma-4-E2B_q4_0-it.gguf"]
fn chained_drawn_picks_are_the_unchained_picks_of_a_gemma4_e2b_pair() {
    let file = std::path::PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf"));
    let _lock = executor::plugin_lock();
    executor::reset();
    let (side, rounds) = (8, 100);
    let mut host = Host::open_pair();
    // (the host hands a soft cap only to a device it has heard declare it)
    let _ = host
        .adapter
        .capabilities(host.device)
        .expect("its capabilities");
    let (text, vocabulary, prompts) = super::exchange_bf16_card_tests::try_load_gemma4_spanning(
        &mut host,
        &file,
        2 * side,
        512,
        true,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let stood = twins(
        &mut host,
        &text,
        &prompts,
        side,
        rounds as u64 + 16,
        vocabulary,
    );
    let plan = schedule(side, &[1, 2, 3, 8], rounds);
    drawn_matches_unchained(&mut host, &text, side, &plan, stood, 30.0);
}

/// `qwen` loaded over `seats` seats of `context` positions, on one card or as the in-process
/// tensor pair over the host's two cards.
fn open_model(
    qwen: &std::path::Path,
    seats: u32,
    context: u64,
    ranks: usize,
) -> (Host, Resident, usize, Vec<Vec<u32>>) {
    // **OLMoE, the routed engine** (ADR-0066): its routed manifest on one card or over the group
    if super::exchange_bf16_card_tests::is_olmoe(qwen) {
        let mut host = match ranks {
            1 => Host::open(),
            2 => Host::open_pair(),
            _ => {
                crate::diagnostics::tp_emulate(ranks).expect("an emulated group");
                Host::open()
            }
        };
        let (text, vocabulary, prompts) = super::routed_card_tests::try_load_olmoe_spanning(
            &mut host,
            qwen,
            seats,
            context,
            ranks == 2,
        )
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
        return (host, text, vocabulary, prompts);
    }
    match ranks {
        1 => {
            let mut host = Host::open();
            let (text, vocabulary, prompts) = load_qwen_file(&mut host, qwen, seats, context);
            (host, text, vocabulary, prompts)
        }
        // **the real pair, or a group of `ranks` rank engines emulated on one card** (`tp-emulate`,
        // process-wide: such a test runs alone in its process)
        _ => {
            let mut host = if ranks == 2 {
                Host::open_pair()
            } else {
                crate::diagnostics::tp_emulate(ranks).expect("an emulated group");
                Host::open()
            };
            let (text, vocabulary, prompts) = try_load_qwen_spanning(
                &mut host,
                qwen,
                seats,
                context,
                ranks == 2,
                crate::kernels::working::CHUNK_TOKENS as u64,
            )
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
            (host, text, vocabulary, prompts)
        }
    }
}

/// The test of a file on one card (`ranks` one), on the pair (two) or on a group of `ranks` rank
/// engines emulated on one card: `side` pairs, batches of `sizes`, `rounds` rounds, every other
/// collect waiting `pause` first.
fn chained_run(
    qwen: &std::path::Path,
    ranks: usize,
    side: u32,
    sizes: &[usize],
    rounds: usize,
    pause: Option<Duration>,
) {
    let _lock = executor::plugin_lock();
    executor::reset();
    // a prompt and the rounds a seat, inside the pool a pair of the 27B holds at 26 seats
    let context = (rounds as u64 + 128).next_multiple_of(256);
    let (mut host, text, vocabulary, prompts) = open_model(qwen, 2 * side, context, ranks);
    let (next, at) = twins(
        &mut host,
        &text,
        &prompts,
        side,
        rounds as u64 + 16,
        vocabulary,
    );
    let plan = schedule(side, sizes, rounds);
    chained_matches_unchained(&mut host, &text, side, &plan, next, at, pause);
}

/// The one-card test of a file: `side` pairs, batches of `sizes`, `rounds` rounds.
fn one_card(qwen: &std::path::Path, side: u32, sizes: &[usize], rounds: usize) {
    chained_run(qwen, 1, side, sizes, rounds, None);
}

/// **T1 on the routed engine** (OLMoE, ADR-0066): 200 rounds over 8 pairs, batches of 1, 2, 3 and
/// 8, each chained pass reading its own lane's decode records; then the same with every other collect
/// waiting first, so a round is read while the next is queued or already running.
#[test]
#[ignore = "opens /dev/kfd and needs olmoe-1b-7b-0924-instruct-q4_k_m.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_of_the_routed_engine_on_one_card() {
    let olmoe = super::exchange_bf16_card_tests::olmoe();
    chained_run(&olmoe, 1, 8, &[1, 2, 3, 8], 200, None);
    chained_run(
        &olmoe,
        1,
        8,
        &[1, 2, 3, 8],
        200,
        Some(Duration::from_millis(7)),
    );
}

/// **T2 on the routed engine's pair** (OLMoE, ADR-0049 amendment of 2026-12-07): every expert split
/// by its width over the two cards, the combine's partial all-reduced; 200 rounds over 8 pairs, with
/// and without a collect behind the next round.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs olmoe-1b-7b-0924-instruct-q4_k_m.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_of_the_routed_engine_on_the_tensor_pair() {
    let olmoe = super::exchange_bf16_card_tests::olmoe();
    chained_run(&olmoe, 2, 8, &[1, 2, 3, 8], 200, None);
    chained_run(
        &olmoe,
        2,
        8,
        &[1, 2, 3, 8],
        200,
        Some(Duration::from_millis(7)),
    );
}

/// **T2, the 27B Q4_K_M on the pair**: 200 rounds over 13 pairs, batches of 1, 2, 3, 8 and 13, the
/// row order reversed against the round before (sources resolved by seat).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 19 GB Qwen 3.8 27B Q4_K_M file"]
fn chained_greedy_picks_are_the_unchained_picks_on_the_tensor_pair() {
    chained_run(&qwen38(), 2, 13, &[1, 2, 3, 8, 13], 200, None);
}

/// **T2, the 27B MXFP4 W4A4 on the pair** (the served configuration of the 2 x R9700 cells).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_on_the_tensor_pair_mxfp4() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    chained_run(&qwen, 2, 13, &[1, 2, 8, 13], 200, None);
}

/// **T2, the 0.8B on the pair at 32 seats**.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_on_the_tensor_pair_in_32_seats() {
    chained_run(&qwen_small(), 2, 32, &[1, 8, 32], 200, None);
}

/// **T2 on a group of three rank engines** (the 0.8B, one card, `tp-emulate=3`, run alone): the
/// chained rounds of a group past a pair, its bank's second page past the two-shot gathers', every
/// rank's `ChainIds` reading its own selection page.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn chained_greedy_picks_are_the_unchained_picks_on_a_group_of_three() {
    chained_run(&qwen_small(), 3, 8, &[1, 2, 3, 8], 200, None);
}

/// **T2 on a group of four rank engines** (`tp-emulate=4`, run alone).
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn chained_greedy_picks_are_the_unchained_picks_on_a_group_of_four() {
    chained_run(&qwen_small(), 4, 8, &[1, 2, 3, 8], 200, None);
}

/// **T5 on a group of four**: a collect while the next round runs (`tp-emulate=4`, run alone).
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn a_collect_while_the_next_round_runs_answers_the_unchained_picks_on_a_group_of_four() {
    chained_run(
        &qwen_small(),
        4,
        3,
        &[1, 2, 3],
        300,
        Some(Duration::from_millis(7)),
    );
}

/// **T5 on the pair**: 500 rounds of pairs, every other collect waiting first, so a card's round
/// is read while the next is still queued on both cards and while it already runs on one.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_collect_while_the_next_round_runs_answers_the_unchained_picks_on_the_tensor_pair() {
    chained_run(
        &qwen_small(),
        2,
        3,
        &[1, 2, 3],
        500,
        Some(Duration::from_millis(7)),
    );
}

/// **T3 on the pair, among two seats.**
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_no_token_row_among_two_seats_leaves_the_other_bit_equal_on_the_tensor_pair() {
    a_no_token_row_leaves_the_other_rows_bit_equal(2, true);
}

/// **T3 on the pair, among five seats.**
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_no_token_row_among_five_seats_leaves_the_others_bit_equal_on_the_tensor_pair() {
    a_no_token_row_leaves_the_other_rows_bit_equal(5, true);
}

/// **T1, the 27B**: 200 rounds over 8 pairs, batches of 1, 2, 3 and 8.
#[test]
#[ignore = "opens /dev/kfd and needs the 19 GB Qwen 3.8 Q4_K_M file"]
fn chained_greedy_picks_are_the_unchained_picks_on_one_card() {
    one_card(&qwen38(), 8, &[1, 2, 3, 8], 200);
}

/// **T1 on the dense engine's Llama-family program, on card 1** (Bielik 7B): 200 rounds over 8 pairs, batches of 1,
/// 2, 3 and 8, a pass's rows reading the picks of the pass before it on the card, every pick the unchained road's (the
/// host's scan of the row, `with_rows_for_picks`); then the same with every other collect waiting first, so the round
/// behind is read while the next is queued or already running.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_of_the_dense_program_on_card_1() {
    let bielik = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    if !bielik.exists() {
        eprintln!("SKIPPED: {} is absent", bielik.display());
        return;
    }
    let _lock = executor::plugin_lock();
    let (side, rounds) = (8, 200);
    for pause in [None, Some(Duration::from_millis(7))] {
        executor::reset();
        let mut host = Host::open_card(crate::discovery::Device::Second);
        let context = (rounds as u64 + 128).next_multiple_of(256);
        let (text, vocabulary, prompts) = load_qwen_file(&mut host, &bielik, 2 * side, context);
        let (next, at) = twins(
            &mut host,
            &text,
            &prompts,
            side,
            rounds as u64 + 16,
            vocabulary,
        );
        let plan = schedule(side, &[1, 2, 3, 8], rounds);
        chained_matches_unchained(&mut host, &text, side, &plan, next, at, pause);
        drop(host);
    }
    executor::reset();
}

/// **A Gemma 4 group's chained rounds on the real pair** (ABI 44 group 41): each rank's pass queued on its own card behind
/// the one it holds, met and gated through its lane's page of the bank, every row picked on each card and read by the next
/// pass's `ChainIds` there; every pick is the unchained group step's, alone and in batches, and with every other collect
/// waiting first (the round behind read while the next is queued or already running). Not `pair`: the same on one card.
fn gemma4_pair_chains(name: &str, side: u32, sizes: &[usize], rounds: usize) {
    gemma4_chains(name, (side, true), sizes, rounds);
}

fn gemma4_chains(name: &str, (side, pair): (u32, bool), sizes: &[usize], rounds: usize) {
    let file = std::path::PathBuf::from(tenta_test_models::path(name));
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let _lock = executor::plugin_lock();
    for pause in [None, Some(Duration::from_millis(7))] {
        executor::reset();
        let mut host = if pair {
            Host::open_pair()
        } else {
            Host::open()
        };
        let context = (rounds as u64 + 160).next_multiple_of(256);
        let (text, vocabulary, prompts) =
            super::exchange_bf16_card_tests::try_load_gemma4_spanning(
                &mut host,
                &file,
                2 * side,
                context,
                pair,
            )
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
        let (next, at) = twins(
            &mut host,
            &text,
            &prompts,
            side,
            rounds as u64 + 16,
            vocabulary,
        );
        let plan = schedule(side, sizes, rounds);
        chained_matches_unchained_draining(&mut host, &text, side, &plan, (next, at), pause, true);
        drop(host);
    }
    executor::reset();
}

/// **Gemma 4 E2B as the real pair**: 200 rounds over 8 pairs, batches of 1, 2, 3 and 8.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs gemma-4-E2B_q4_0-it.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_of_a_gemma4_e2b_pair() {
    gemma4_pair_chains("bench/gemma-4-E2B_q4_0-it.gguf", 8, &[1, 2, 3, 8], 200);
}

/// **Gemma 4 E2B on one card**: 200 rounds over 8 pairs, batches of 1, 2, 3 and 8.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock"]
fn chained_greedy_picks_are_the_unchained_picks_of_gemma4_e2b_on_one_card() {
    gemma4_chains(
        "bench/gemma-4-E2B_q4_0-it.gguf",
        (8, false),
        &[1, 2, 3, 8],
        200,
    );
}

/// **Gemma 4 31B as the real pair**: 64 rounds over 8 pairs, batches of 1, 2, 3 and 8.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs gemma-4-31B_q4_0-it.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_of_a_gemma4_31b_pair() {
    gemma4_pair_chains("bench/gemma-4-31B_q4_0-it.gguf", 8, &[1, 2, 3, 8], 64);
}

/// **T1, the 0.8B**: the same over 8 pairs.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn chained_greedy_picks_are_the_unchained_picks_on_one_card_small() {
    one_card(&qwen_small(), 8, &[1, 2, 3, 8], 200);
}

/// **A chained step is the first word after a prompt, and it is queued** (the served road of a request
/// that does not draft): a seat's clearing is enqueued behind the queue when its sequence starts and no
/// word waits for it, and it stood as "a replay behind the queue" after the card had run it, so every
/// chained step of the request was answered `BUSY` and ran unchained (Qwen3.5 4B decoded at 132.7 tokens
/// a second where the chain decodes at 146). Two seats hold one prompt; the second's first word after it
/// is a chained step, then a second one behind it reading the first's pick, and both answer the picks the
/// unchained road answers on the first seat. Then the same with a third seat's sequence started between a
/// prompt and its step (a chunk that decides nothing: its clearing is left behind and no row is read).
///
/// **Mutation caught:** the settle taken out of `decode_chained_submit` (the first `enqueue` panics
/// naming "a replay behind the queue has not finished").
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_chained_step_is_queued_as_the_first_word_after_a_prompt() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let (mut host, text, vocabulary, prompts) = open_model(&qwen_small(), 4, 512, 1);
    let prompt = &prompts[0];
    let at = prompt.len() as u64;
    for slot in [0, 1] {
        host.fresh_seat(&text, slot, at + 16);
    }
    let reference = host
        .prompt(&text, 0, prompt, 64, vocabulary)
        .expect("the reference seat's prompt");
    let row = host
        .prompt(&text, 1, prompt, 64, vocabulary)
        .expect("the chained seat's prompt");
    let first = argmax(&reference);
    assert_eq!(first, argmax(&row), "the twins agree");
    // the chained seat's first word after its prompt, and the round behind it
    enqueue(&mut host, &text, &[chained(1, first, at, false)], 1);
    enqueue(&mut host, &text, &[chained(1, 0, at + 1, true)], 2);
    let one = collect(&mut host, &text, 1, 1);
    let two = collect(&mut host, &text, 2, 1);
    let step = |slot: u32, token: u32, position: u64| BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    };
    let plain_one = unchained(&mut host, &text, &[step(0, first, at)]);
    let plain_two = unchained(&mut host, &text, &[step(0, plain_one[0].token, at + 1)]);
    assert_eq!(
        (one[0].token, one[0].value),
        (plain_one[0].token, plain_one[0].value),
        "the first chained pick"
    );
    assert_eq!(
        (two[0].token, two[0].value),
        (plain_two[0].token, plain_two[0].value),
        "the pick behind it"
    );
    // a third seat starts its sequence with a chunk that decides nothing: its clearing is left behind
    // the queue, no row is read, and the next word is a chained step of another seat
    host.fresh_seat(&text, 2, at + 16);
    let opening = &prompt[..prompt.len().min(8)];
    assert!(
        host.prefill(&text, 2, 0, opening, false, vocabulary)
            .expect("the third seat's first chunk")
            .is_none()
    );
    enqueue(
        &mut host,
        &text,
        &[chained(1, two[0].token, at + 2, false)],
        3,
    );
    let three = collect(&mut host, &text, 3, 1);
    let plain_three = unchained(&mut host, &text, &[step(0, plain_two[0].token, at + 2)]);
    assert_eq!(
        (three[0].token, three[0].value),
        (plain_three[0].token, plain_three[0].value),
        "the chained pick behind another seat's clearing"
    );
}

/// **T5, the slot lifetime**: 500 rounds of pairs on the 0.8B, every other collect waiting first,
/// so the round behind is read while the next one is still queued and while it already runs.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_collect_while_the_next_round_runs_answers_the_unchained_picks() {
    chained_run(
        &qwen_small(),
        1,
        3,
        &[1, 2, 3],
        500,
        Some(Duration::from_millis(7)),
    );
}

/// **T3: a row behind a pick that was no token** among `side` pairs on one card: the middle chained
/// seat's state is poisoned with `NaN`, so its first round answers the no-token pick; the second
/// round, every row `PREVIOUS_PICK`, answers `OK`, that row the no-token record and every other row
/// the unchained pick; a third unchained step on the other seats is bit-equal, nothing is fenced,
/// and the poisoned seat, cut to nothing and given its prompt again, answers its twin's cold bits.
fn a_no_token_row_leaves_the_other_rows_bit_equal(side: u32, pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let (mut host, text, vocabulary, prompts) =
        open_model(&qwen_small(), 2 * side, 1_024, if pair { 2 } else { 1 });
    let (mut next, mut at) = twins(&mut host, &text, &prompts, side, 64, vocabulary);
    let poisoned = side / 2;
    executor::poison_seat_state_for_a_test(text.model.0.raw, (poisoned + side) as usize)
        .expect("the seat's state poisoned");
    let pairs: Vec<u32> = (0..side).collect();
    let first: Vec<ChainedStepRepr> = pairs
        .iter()
        .map(|&pair| chained(pair + side, next[pair as usize], at[pair as usize], false))
        .collect();
    enqueue(&mut host, &text, &first, 1);
    let second: Vec<ChainedStepRepr> = pairs
        .iter()
        .map(|&pair| chained(pair + side, 0, at[pair as usize] + 1, true))
        .collect();
    enqueue(&mut host, &text, &second, 2);
    let one = collect(&mut host, &text, 1, pairs.len());
    let two = collect(&mut host, &text, 2, pairs.len());
    assert_eq!(
        one[poisoned as usize].token,
        GreedyPickRepr::NONE_TOKEN,
        "the poisoned seat's own pick is no token"
    );
    assert_eq!(
        two[poisoned as usize],
        GreedyPickRepr::of_row(&[f32::NAN]),
        "the row behind it answers the no-token record"
    );
    // the reference: two unchained steps of the other pairs
    let others: Vec<u32> = pairs.iter().copied().filter(|&p| p != poisoned).collect();
    let reference_one = unchained(
        &mut host,
        &text,
        &others
            .iter()
            .map(|&pair| step(pair, next[pair as usize], at[pair as usize]))
            .collect::<Vec<_>>(),
    );
    let reference_two = unchained(
        &mut host,
        &text,
        &others
            .iter()
            .zip(&reference_one)
            .map(|(&pair, pick)| step(pair, pick.token, at[pair as usize] + 1))
            .collect::<Vec<_>>(),
    );
    for (index, &pair) in others.iter().enumerate() {
        assert_eq!(
            one[pair as usize], reference_one[index],
            "pair {pair}, round one"
        );
        assert_eq!(
            two[pair as usize], reference_two[index],
            "pair {pair}, round two"
        );
        next[pair as usize] = reference_two[index].token;
        at[pair as usize] += 2;
    }
    let third_reference = unchained(
        &mut host,
        &text,
        &others
            .iter()
            .map(|&pair| step(pair, next[pair as usize], at[pair as usize]))
            .collect::<Vec<_>>(),
    );
    let third_chained = unchained(
        &mut host,
        &text,
        &others
            .iter()
            .map(|&pair| step(pair + side, next[pair as usize], at[pair as usize]))
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        third_reference, third_chained,
        "the third step of the other seats"
    );
    // the poisoned seat is reused: cut to nothing, its prompt again, the cold bits of its twin
    let prompt = &prompts[poisoned as usize % prompts.len()];
    host.fresh_seat(&text, poisoned + side, prompt.len() as u64 + 8);
    host.fresh_seat(&text, poisoned, prompt.len() as u64 + 8);
    let cold = host
        .prompt(&text, poisoned + side, prompt, 64, vocabulary)
        .expect("the reused seat's prompt");
    let twin = host
        .prompt(&text, poisoned, prompt, 64, vocabulary)
        .expect("the twin's prompt");
    assert_eq!(
        cold.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        twin.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        "the reused seat answers the cold bits"
    );
    let token = argmax(&cold);
    let position = prompt.len() as u64;
    assert_eq!(
        unchained(&mut host, &text, &[step(poisoned + side, token, position)]),
        unchained(&mut host, &text, &[step(poisoned, token, position)]),
        "and its first step"
    );
    println!("chained-no-token side={side} poisoned={poisoned} other_rows_equal=1");
}

/// **T3 among two seats.**
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_no_token_row_among_two_seats_leaves_the_other_bit_equal() {
    a_no_token_row_leaves_the_other_rows_bit_equal(2, false);
}

/// **T3 among five seats.**
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_no_token_row_among_five_seats_leaves_the_others_bit_equal() {
    a_no_token_row_leaves_the_other_rows_bit_equal(5, false);
}

/// **T6: the refusals have no effect.** On one pair: a `PREVIOUS_PICK` with no round live is
/// `INVALID`; a third round is `BUSY`; a `GIVEN` step on a seat a round holds is `BUSY`, and so is
/// a plain step of it; group 35's `collect_step` of a chained ticket is `INVALID`; a seat with a
/// verify waiting for its commit is `BUSY`; a step past the workspace's window is `BUSY`. After each,
/// the chained seat's next unchained step answers its twin's pick, so nothing of it moved.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn the_busy_and_invalid_rounds_have_no_effect() {
    const WINDOW: u64 = 256;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let side = 2;
    let (text, vocabulary, prompts) = load_qwen_file(&mut host, &qwen_small(), 2 * side, WINDOW);
    let room = WINDOW - prompts[0].len() as u64;
    let (mut next, mut at) = twins(&mut host, &text, &prompts, 1, room, vocabulary);
    let seat = host.seat(&text, 0);
    let refused = |answer: Result<(), tenta_device::plugin::PluginRefusal>| {
        answer.expect_err("refused").status()
    };
    let in_step = |host: &mut Host, next: &mut Vec<u32>, at: &mut Vec<u64>, why: &str| {
        let reference = unchained(host, &text, &[step(0, next[0], at[0])]);
        let mirrored = unchained(host, &text, &[step(1, next[0], at[0])]);
        assert_eq!(reference, mirrored, "{why}: the next step after it");
        next[0] = reference[0].token;
        at[0] += 1;
    };
    // PREVIOUS_PICK with no round live
    assert_eq!(
        refused(host.adapter.enqueue_step_greedy(
            text.executable,
            &seat,
            &[chained(1, 0, at[0], true)],
            1
        )),
        Status::INVALID
    );
    in_step(&mut host, &mut next, &mut at, "no previous");
    // two rounds live: a third, a given step on the held seat, a plain step on it
    enqueue(&mut host, &text, &[chained(1, next[0], at[0], false)], 2);
    enqueue(&mut host, &text, &[chained(1, 0, at[0] + 1, true)], 3);
    assert_eq!(
        refused(host.adapter.enqueue_step_greedy(
            text.executable,
            &seat,
            &[chained(1, 0, at[0] + 2, true)],
            4
        )),
        Status::BUSY,
        "a third round"
    );
    let mut rows: [&mut [f32]; 0] = [];
    assert_eq!(
        host.adapter
            .collect_step(text.executable, 2, &mut rows, &mut [])
            .expect_err("group 35's collect of a chained ticket")
            .status(),
        Status::INVALID
    );
    let one = collect(&mut host, &text, 2, 1);
    assert_eq!(
        refused(host.adapter.enqueue_step_greedy(
            text.executable,
            &seat,
            &[chained(1, one[0].token, at[0] + 1, false)],
            5
        )),
        Status::BUSY,
        "a given token on a held seat"
    );
    let mut scratch = vec![0.0_f32; vocabulary];
    assert_eq!(
        host.adapter
            .step_rows(
                text.executable,
                &seat,
                &[step(1, one[0].token, at[0] + 1)],
                &mut [scratch.as_mut_slice()],
                &mut [0],
            )
            .expect_err("a plain step of a held seat")
            .status(),
        Status::BUSY
    );
    let two = collect(&mut host, &text, 3, 1);
    let reference = unchained(&mut host, &text, &[step(0, next[0], at[0])]);
    let reference_two = unchained(&mut host, &text, &[step(0, reference[0].token, at[0] + 1)]);
    assert_eq!(
        (one[0], two[0]),
        (reference[0], reference_two[0]),
        "the two rounds"
    );
    next[0] = reference_two[0].token;
    at[0] += 2;
    in_step(&mut host, &mut next, &mut at, "after the two rounds");
    // a seat with a verify waiting for its commit
    let tokens = [next[0], 1, 2];
    let mut verify_rows = vec![vec![0.0_f32; vocabulary]; tokens.len()];
    {
        let mut views: Vec<&mut [f32]> = verify_rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(
                text.executable,
                &seat,
                &[VerifyRunInput {
                    slot: 1,
                    first_position: at[0],
                    tokens: &tokens,
                }],
                &mut views,
            )
            .expect("a verify on the chained seat");
    }
    assert_eq!(
        refused(host.adapter.enqueue_step_greedy(
            text.executable,
            &seat,
            &[chained(1, next[0], at[0], false)],
            6
        )),
        Status::BUSY,
        "a verify waiting"
    );
    host.adapter
        .commit_verified(
            &seat,
            &[tenta_device::plugin::repr::CommitVerifiedRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::CommitVerifiedRepr>(),
                slot: 1,
                reserved: 0,
                kept: 0,
            }],
        )
        .expect("nothing kept");
    in_step(&mut host, &mut next, &mut at, "after the verify");
    // the window's edge: both seats walked to its last position, then a round past it
    while at[0] + 1 < WINDOW {
        in_step(&mut host, &mut next, &mut at, "towards the edge");
    }
    enqueue(&mut host, &text, &[chained(1, next[0], at[0], false)], 7);
    assert_eq!(
        refused(host.adapter.enqueue_step_greedy(
            text.executable,
            &seat,
            &[chained(1, 0, at[0] + 1, true)],
            8
        )),
        Status::BUSY,
        "a round past the window"
    );
    let last = collect(&mut host, &text, 7, 1);
    assert_eq!(
        last,
        unchained(&mut host, &text, &[step(0, next[0], at[0])]),
        "the last position's pick"
    );
    println!("chained-busy refusals=7 every_one_without_effect=1");
}
