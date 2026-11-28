// =============================================================================
// File: dspine_serve.rs
// Description: The DSpine drafter served beside the stock Qwen 3.8 27B Q4_K_M target on the Apple GPU (TF-P02-104, Apple port slice A4): the texts a speculating loop commits (each round a draft word per seat, one verify of every seat's run, picks answered, a commit of the agreeing prefix) equal, token for token, the target's own greedy texts at one client and at four, a seat's proposals the same alone and beside the others, and the tokens a round and the draft and verify time a round printed.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib dspine_serves -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The loop is the serving driver's round**, through the words it calls: the draft word's own
//! road (`PlatformEngine::draft_tokens`, the DSpine drafter's `dspine_draft_one`: one draft pass a
//! round for every seat whose next anchor the last verify chose, a draft made ahead answering its
//! seat), `verify_greedy` over every seat's run (the anchor and its proposals), and
//! `commit_verified` of each run's agreeing prefix and the target's own next token. The widths are
//! the Apple table's (`crate::dspine::dspine_verify_rows`: 12 rows at one client, 8 from two).
//!
//! **The prompts** are slice A1's (`apple-dspine-a1-acceptance-20261109.md`: four chat requests of
//! 6,370 to 8,466 tokens built from repository text), read from its dumps' `tokens.u32`; the target's
//! texts speculation off are made here by greedy decode steps of the same engine, and beside them
//! the dumps' own answers (the server's, speculation off) are compared for information.

use super::dspine_draft::{PROMPTS, dumps};
use super::*;
use crate::hybrid::DflashImage;

/// Tokens each request answers past its prompt's own first token.
const ANSWER: usize = 256;
/// Positions one prompt chunk carries.
const CHUNK: usize = 256;
/// The seats of the four-client run, and the ring pool's rings.
const SEATS: u32 = 4;

/// A prompt of slice A1's dumps: its tokens and the server's answer (speculation off).
struct Prompt {
    name: &'static str,
    tokens: Vec<u32>,
    answered: Vec<u32>,
}

fn read_prompts(directory: &std::path::Path) -> Vec<Prompt> {
    PROMPTS
        .iter()
        .map(|name| {
            let at = directory.join(name);
            let meta = std::fs::read_to_string(at.join("meta.txt")).expect("the dump's meta");
            let prompt: usize = meta
                .lines()
                .find_map(|line| line.strip_prefix("prompt_tokens="))
                .and_then(|value| value.parse().ok())
                .expect("prompt_tokens");
            let tokens: Vec<u32> = std::fs::read(at.join("tokens.u32"))
                .expect("the dump's tokens")
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            Prompt {
                name,
                answered: tokens[prompt..].to_vec(),
                tokens: tokens[..prompt].to_vec(),
            }
        })
        .collect()
}

/// **`slot`'s prompt in chunks of `chunk`**, from position zero: the target's pick after it.
fn prefill(
    stepping: &mut Stepping,
    slot: u32,
    prompt: &[u32],
    intent: &mut u64,
    chunk: usize,
) -> u32 {
    let mut token = 0;
    for (index, piece) in prompt.chunks(chunk).enumerate() {
        *intent += 1;
        let (event, answered, _) = stepping
            .seat_row(slot, (index * chunk) as u64, piece, *intent)
            .unwrap_or_else(|error| panic!("seat {slot}'s prompt chunk {index}: {error:?}"));
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        token = answered;
    }
    token
}

/// What one speculating request did.
#[derive(Default)]
struct Served {
    tokens: Vec<u32>,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    refused: usize,
}

/// What one speculating run of several requests cost, a round.
#[derive(Default)]
struct Costs {
    rounds: usize,
    draft_seconds: f64,
    verify_seconds: f64,
}

/// **The speculating loop over `slots`** (module documentation), each seat prefilled with its
/// prompt in chunks of [`CHUNK`]; answers each request's committed tokens (the prompt's pick first)
/// and the costs.
fn speculate(
    stepping: &mut Stepping,
    slots: &[(u32, &[u32])],
    intent: &mut u64,
) -> (Vec<Served>, Costs) {
    speculate_in(stepping, slots, intent, CHUNK, ANSWER)
}

/// [`speculate`] with prompts in chunks of `chunk` and `answer` tokens a request past its first.
fn speculate_in(
    stepping: &mut Stepping,
    slots: &[(u32, &[u32])],
    intent: &mut u64,
    chunk: usize,
    answer: usize,
) -> (Vec<Served>, Costs) {
    let model = stepping.seat(0).model.0.raw;
    let verify_rows = crate::dspine::dspine_verify_rows();
    let share = verify_rows[slots.len().clamp(1, verify_rows.len()) - 1] - 1;
    let mut served: Vec<Served> = Vec::with_capacity(slots.len());
    let mut positions = Vec::with_capacity(slots.len());
    for &(slot, prompt) in slots {
        let first = prefill(stepping, slot, prompt, intent, chunk);
        served.push(Served {
            tokens: vec![first],
            ..Served::default()
        });
        positions.push(prompt.len() as u64);
    }
    let mut costs = Costs::default();
    while served.iter().any(|request| request.tokens.len() <= answer) {
        costs.rounds += 1;
        let begun = std::time::Instant::now();
        let mut runs: Vec<(u32, u64, Vec<u32>)> = Vec::new();
        let mut live: Vec<usize> = Vec::new();
        for (index, &(slot, _)) in slots.iter().enumerate() {
            if served[index].tokens.len() > answer {
                continue;
            }
            let last = *served[index].tokens.last().expect("a token");
            let drafted = executor::backend()
                .with_engine(model, |engine, device, target| {
                    engine.draft_tokens(device, target, slot as usize, last, share)
                })
                .expect("an engine");
            let proposals = drafted.unwrap_or_else(|_| {
                served[index].refused += 1;
                Vec::new()
            });
            let mut run = vec![last];
            run.extend(&proposals);
            runs.push((slot, positions[index], run));
            live.push(index);
        }
        costs.draft_seconds += begun.elapsed().as_secs_f64();
        let begun = std::time::Instant::now();
        let flags = vec![1_u8; runs.len()];
        let (_, picks) = stepping
            .verify_greedy_of(&runs, &flags)
            .expect("a verify of every seat's run");
        costs.verify_seconds += begun.elapsed().as_secs_f64();
        let mut at = 0;
        let mut commits = Vec::with_capacity(runs.len());
        for ((slot, _, run), &index) in runs.iter().zip(&live) {
            let picked: Vec<u32> = picks[at..at + run.len()]
                .iter()
                .map(|pick| pick.token)
                .collect();
            at += run.len();
            // the proposals the target agrees with, then its own next token
            let agreed = run[1..]
                .iter()
                .zip(&picked)
                .take_while(|(proposed, chosen)| proposed == chosen)
                .count();
            let request = &mut served[index];
            request.rounds += 1;
            request.drafted += run.len() - 1;
            request.accepted += agreed;
            request.tokens.extend(&picked[..=agreed]);
            positions[index] += agreed as u64 + 1;
            commits.push((*slot, agreed as u64 + 1));
        }
        stepping.commit(&commits).expect("the commits");
    }
    (served, costs)
}

/// **The target's own greedy texts** of `slots`, every seat a decode step a call.
fn plain(stepping: &mut Stepping, slots: &[(u32, &[u32])], intent: &mut u64) -> Vec<Vec<u32>> {
    plain_in(stepping, slots, intent, CHUNK, ANSWER)
}

/// [`plain`] with prompts in chunks of `chunk` and `answer` decode steps.
fn plain_in(
    stepping: &mut Stepping,
    slots: &[(u32, &[u32])],
    intent: &mut u64,
    chunk: usize,
    answer: usize,
) -> Vec<Vec<u32>> {
    let mut texts: Vec<Vec<u32>> = slots
        .iter()
        .map(|&(slot, prompt)| vec![prefill(stepping, slot, prompt, intent, chunk)])
        .collect();
    for step in 0..answer {
        let steps: Vec<(u32, u32, u64)> = slots
            .iter()
            .zip(&texts)
            .map(|(&(slot, prompt), text)| {
                (
                    slot,
                    *text.last().expect("a token"),
                    (prompt.len() + step) as u64,
                )
            })
            .collect();
        let (_, picks) = stepping
            .greedy_of(&steps, &vec![1_u8; steps.len()])
            .expect("a step of every seat");
        for (text, pick) in texts.iter_mut().zip(&picks) {
            text.push(pick.token);
        }
    }
    texts
}

fn empty_seats(stepping: &mut Stepping) {
    for slot in 0..SEATS {
        let seat = stepping.seat(slot);
        stepping.adapter.truncate_seat(&seat, 0).expect("truncated");
    }
}

/// **The DSpine drafter serves the target's own texts** (TF-P02-104 Apple port slice A4, the one-path
/// rule: verify rows are single steps' rows, so whatever is drafted the committed texts are speculation
/// off's):
///
/// 1. The target's greedy texts of slice A1's four prompts, [`ANSWER`] tokens each, by decode steps
///    with no drafter attached; beside them the server's own answers in the dumps, for information.
/// 2. **One client**: each prompt alone on a seat, the speculating loop (module documentation): the
///    same texts, token for token.
/// 3. **Four clients**: the four prompts at once: the same texts; and before the loop each seat's
///    proposals drafted alone equal its proposals drafted beside the three others.
///
/// Prints each request's tokens a round (committed tokens over verify rounds) and the loop's draft
/// and verify time a round. SKIPPED (passes, says so) where the target, the drafter or slice A1's
/// dumps are not on this machine.
///
/// **Mutation.** Let the walk read another seat's rows, commit a proposal the verify's pick does not
/// agree with, or let a draft made ahead answer another position: this fails.
#[test]
#[ignore = "reads the 16.8 GB stock Qwen 3.8 27B Q4_K_M file, the 4 GB DSpine drafter and slice A1's prompts; run with --ignored"]
fn qwen38_27b_stock_dspine_serves_the_texts_speculation_off_serves() {
    use std::sync::Arc;
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home directory"));
    let target = home.join("models/bench/qwen38-27b-Q4_K_M.gguf");
    let drafter = home.join("models/drafters/tencent-qwen3.8-27b-dspine-b16");
    let Some(directory) = dumps() else {
        eprintln!("\n!!!!!! SKIPPED, NOT PASSED: slice A1's dumps are not on this machine\n");
        return;
    };
    if !target.is_file() || !drafter.join("model.safetensors").is_file() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the test needs {} and {}\n",
            target.display(),
            drafter.display()
        );
        return;
    }
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let prompts = read_prompts(&directory);
    let longest = prompts
        .iter()
        .map(|prompt| prompt.tokens.len())
        .max()
        .unwrap_or(0);
    let window = (longest + ANSWER + 64).next_multiple_of(256) as u64;
    let mut stepping = Stepping::open_seated(
        &target,
        Seating::Windowed {
            seats: SEATS,
            pool_positions: window * u64::from(SEATS),
            window,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    let mut intent = 70_000_u64;
    let mut failures: Vec<String> = Vec::new();

    // 1. speculation off
    let begun = std::time::Instant::now();
    let slots: Vec<(u32, &[u32])> = prompts
        .iter()
        .enumerate()
        .map(|(slot, prompt)| (slot as u32, prompt.tokens.as_slice()))
        .collect();
    let off = plain(&mut stepping, &slots, &mut intent);
    println!(
        "dspine-serve off: {} prompts, {ANSWER} tokens each, {:.1} s",
        prompts.len(),
        begun.elapsed().as_secs_f64()
    );
    for (prompt, text) in prompts.iter().zip(&off) {
        let agree = text
            .iter()
            .zip(&prompt.answered)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "dspine-serve off prompt={} prompt_tokens={} agrees_with_the_dumped_server_answer_for={agree}",
            prompt.name,
            prompt.tokens.len()
        );
    }
    empty_seats(&mut stepping);

    // the drafter, converted as the server converts it, read in place from its arena
    let config = std::fs::read(drafter.join("config.json")).expect("the configuration");
    let weights = std::fs::read(drafter.join("model.safetensors")).expect("the weights");
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_serving::dspine::DSPINE_SERVED_MLP,
        std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
    )
    .expect("the published drafter converts");
    drop(weights);
    let shape = image.shape.clone();
    let length = image.bytes.len();
    executor::backend()
        .with_engine(model, |engine, device, target| {
            let prefix = 64_usize;
            let mut buffer = device
                .allocate_as(crate::platform::HeldAs::Weights, prefix + length)
                .expect("an arena");
            buffer.bytes_mut()[prefix..prefix + length].copy_from_slice(&image.bytes);
            let arena = Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer));
            engine.detach_drafter();
            engine.with_hybrid(device, target, |hybrid, metal, view| {
                hybrid.attach_dspine_image(
                    metal,
                    view,
                    DflashImage::Shared(&arena, (prefix, length)),
                    &shape,
                )
            })
        })
        .expect("an engine")
        .expect("the DSpine drafter attaches beside the stock target");
    drop(image);

    // 2. one client at a time
    let mut one = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        empty_seats(&mut stepping);
        let (mut served, costs) = speculate(&mut stepping, &[(0, &prompt.tokens)], &mut intent);
        let served = served.remove(0);
        report(prompt.name, 1, &served, &costs);
        if served.tokens[..=ANSWER] != off[index][..=ANSWER] {
            failures.push(format!("one client, {}: the text moved", prompt.name));
        }
        one.push(served);
    }

    // 3. four clients: proposals alone and beside the others, then the loop
    empty_seats(&mut stepping);
    let mut anchors = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        anchors.push((
            slot,
            prefill(
                &mut stepping,
                slot as u32,
                &prompt.tokens,
                &mut intent,
                CHUNK,
            ),
        ));
    }
    let batch = |requests: &[(usize, u32)]| -> Vec<Vec<u32>> {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.dspine_batch(device, target, requests, 15)
            })
            .expect("an engine")
            .expect("a DSpine draft")
    };
    let together = batch(&anchors);
    for (index, request) in anchors.iter().enumerate() {
        let alone = batch(std::slice::from_ref(request)).remove(0);
        println!(
            "dspine-serve proposals prompt={} alone={alone:?} beside_three_equal={}",
            prompts[index].name,
            alone == together[index]
        );
        if alone != together[index] {
            failures.push(format!(
                "{}: proposals moved beside others",
                prompts[index].name
            ));
        }
    }
    empty_seats(&mut stepping);
    let (served, costs) = speculate(&mut stepping, &slots, &mut intent);
    for ((prompt, served), text) in prompts.iter().zip(&served).zip(&off) {
        report(prompt.name, SEATS as usize, served, &costs);
        if served.tokens[..=ANSWER] != text[..=ANSWER] {
            failures.push(format!("four clients, {}: the text moved", prompt.name));
        }
    }
    let (committed, rounds): (usize, usize) = one
        .iter()
        .fold((0, 0), |(c, r), s| (c + s.tokens.len() - 1, r + s.rounds));
    println!(
        "dspine-serve one-client all: {committed} tokens in {rounds} rounds, {:.3} tokens a round",
        committed as f64 / rounds as f64
    );
    drop(stepping);
    executor::reset();
    assert!(failures.is_empty(), "{failures:#?}");
}

/// **DSpine's rings are records under `OneBudget(P)`** (the memory plan's S4b): the stock 27B with
/// the DSpine drafter, once under a budget and once without. Under the budget one ring is cut at
/// attach and a second seat's prompt cuts a second; without it the pool's four are cut at attach. The
/// draft pass's work buffers are cut for the pool's width either way, and both seats' draft rows on
/// the grown pool are the fixed pool's, bit for bit (the first seat's ring copied into the re-cut
/// buffers after a draft had written it, the second's new).
///
/// The charges are exact, as DFlash's (`qwen35_one_budget_charges_checkpoints_and_rings`): the ring
/// cut at attach is charged what the device allocated for it, the grown pool exactly two rings and the
/// second seat's state, and the detach gives the rings back and keeps the state. What the attach
/// allocates past the image and that ring is the host's plan for the drafter under the budget (`dspine_fixed_bytes`
/// less the image) less what the attach does not make, to the byte: the walk tables (host memory), the stash and the
/// append's rows (measured 2026-11-16: 0 B apart; with the 640 MiB work allowance the list replaced, 2026-11-15,
/// 137,838,592 B made against 1,477,967,872 B planned).
///
/// **Mutation.** Re-cut the rings without copying them: the first seat's rows differ and this fails.
/// Leave a ring's growth uncharged, or keep the rings past the detach: a figure moves and this fails.
#[test]
#[ignore = "reads the 16.8 GB stock Qwen 3.8 27B Q4_K_M file and the 4 GB DSpine drafter; run with --ignored"]
fn qwen38_27b_dspine_rings_are_records_under_one_budget() {
    use std::sync::Arc;
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home directory"));
    let target = home.join("models/bench/qwen38-27b-Q4_K_M.gguf");
    let drafter = home.join("models/drafters/tencent-qwen3.8-27b-dspine-b16");
    assert!(
        target.is_file() && drafter.join("model.safetensors").is_file(),
        "the test needs {} and {}",
        target.display(),
        drafter.display()
    );
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 2048,
    };
    let mut budgeted = Stepping::open_seated(&target, seating());
    let mut plain = Stepping::open_seated(&target, seating());
    let models = [budgeted.seat(0).model.0.raw, plain.seat(0).model.0.raw];
    executor::backend()
        .with_engine(models[0], |engine, device, _| {
            engine.hold_under_budget(device, 24 << 30)
        })
        .expect("an engine")
        .expect("an empty engine goes under a budget");
    let config = std::fs::read(drafter.join("config.json")).expect("the configuration");
    let weights = std::fs::read(drafter.join("model.safetensors")).expect("the weights");
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_serving::dspine::DSPINE_SERVED_MLP,
        std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
    )
    .expect("the published drafter converts");
    drop(weights);
    let shape = image.shape.clone();
    let length = image.bytes.len();
    // what the device allocated across each attach (the image's arena is allocated before)
    let mut attached = Vec::new();
    for model in models {
        let made = executor::backend()
            .with_engine(model, |engine, device, target| {
                let prefix = 64_usize;
                let mut buffer = device
                    .allocate_as(crate::platform::HeldAs::Weights, prefix + length)
                    .expect("an arena");
                buffer.bytes_mut()[prefix..prefix + length].copy_from_slice(&image.bytes);
                let arena = Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer));
                engine.detach_drafter();
                let before = device.metal().device_allocated_bytes() as u64;
                engine
                    .with_hybrid(device, target, |hybrid, metal, view| {
                        hybrid.attach_dspine_image(
                            metal,
                            view,
                            DflashImage::Shared(&arena, (prefix, length)),
                            &shape,
                        )
                    })
                    .map(|()| {
                        (device.metal().device_allocated_bytes() as u64).saturating_sub(before)
                    })
            })
            .expect("an engine")
            .expect("the DSpine drafter attaches");
        attached.push(made);
    }
    drop(image);
    let rings_cut = |model: u64| {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, _, _| Ok(hybrid.dspine_rings_cut()))
            })
            .expect("an engine")
            .expect("a hybrid engine")
    };
    assert_eq!(
        (rings_cut(models[0]), rings_cut(models[1])),
        (1, 4),
        "one ring cut under the budget, the pool's four without"
    );
    // the rings' and states' charges, read from what the device allocated for them
    let rings_held = |model: u64| {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, _, _| {
                    Ok(hybrid.dspine_ring_allocated_bytes())
                })
            })
            .expect("an engine")
            .expect("a hybrid engine")
    };
    let records = || {
        executor::backend()
            .with_engine(models[0], |engine, _, _| engine.budget_figures())
            .expect("an engine")
            .expect("a budget")
            .records
    };
    // a seat's state, and the resident set the engine cut with its caches: a record of `P` from the cut (C2.2)
    let state = executor::backend()
        .with_engine(models[0], |engine, device, target| {
            engine.with_hybrid(device, target, |hybrid, _, _| {
                Ok(hybrid.state_record_charge())
            })
        })
        .expect("an engine")
        .expect("a hybrid engine");
    let one_ring = records() - state;
    assert!(one_ring > 0, "the ring cut at attach is charged");
    // **a buffer the pool's account holds is no class's** (ADR-0069 step 2a): the ring cut under the budget is the
    // device's only pooled buffer here, its bytes exactly its record (the caches and the resident set were cut before
    // this test put the engine under its budget, so on this road they are the engine's fixed holding)
    let figures = executor::backend()
        .with_engine(models[0], |engine, _, _| engine.budget_figures())
        .expect("an engine")
        .expect("a budget");
    let pooled = crate::device::MetalDevice::open_default()
        .expect("the device")
        .ledger()
        .pooled_bytes as u64;
    println!(
        "dspine-pooled pooled={pooled} caches={} records={} ring={one_ring}",
        figures.caches, figures.records
    );
    assert_eq!(pooled, one_ring);
    assert_eq!(
        one_ring,
        rings_held(models[0]),
        "the ring's record is its bytes, exactly"
    );
    // **The host's plan holds what the attach makes** (`crate::dspine::dspine_fixed_bytes` beside the test's four seats, all the host
    // charges under the budget): past the image and the ring the budget holds, the attach allocates no more
    // than the fixed part less the image
    let layout = tenta_execution_artifact::DSpineLayout::of(&shape).expect("a layout");
    let planned = crate::dspine::dspine_fixed_bytes(&shape, 4, 512).expect("a plan")
        - layout.total_bytes() as u64;
    println!(
        "dspine-attach allocated={} ring_record={one_ring} fixed_past_the_image={planned}",
        attached[0]
    );
    assert!(
        attached[0].saturating_sub(one_ring) <= planned,
        "the attach made {} B past its ring against {planned} B planned",
        attached[0] - one_ring
    );
    // **and no more than that is planned**: past what the attach makes, the plan holds only the walk tables (host memory,
    // the card's on a Mac), the stash (cut at the first short pass) and the append's own rows (cut at the first append, at
    // most a whole prompt pass; the rows it borrows from the target's pass scratch are the target's, C4), within a page a
    // buffer (the 640 MiB allowance this list replaced over-counted 367 MB)
    let later = crate::dspine::dspine_walk_table_bytes(&shape)
        + crate::dspine::dspine_stash_bytes(&shape)
        + crate::dspine::dspine_append_buffer_bytes(
            &shape,
            crate::placement::METAL_PROMPT_PASS as usize,
        )
        .iter()
        .zip(crate::dspine::DSPINE_APPEND_LENT)
        .filter(|(_, lent)| !lent)
        .map(|(bytes, _)| (*bytes).max(4).next_multiple_of(16 << 10) as u64)
        .sum::<u64>();
    let unmade = (planned - later)
        .checked_sub(attached[0] - one_ring)
        .unwrap_or_else(|| {
            panic!("the attach made more than the plan holds past what it makes later")
        });
    println!("dspine-attach planned_past_what_is_made={unmade}");
    assert!(
        unmade <= 1 << 20,
        "the plan holds {unmade} B the attach never makes"
    );
    let draft_rows = |model: u64, requests: &[(usize, u32)]| -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, metal, view| {
                    hybrid.dspine_draft_rows(metal, view, requests, 0)?;
                    Ok(hybrid
                        .dspine_rows(requests.len())?
                        .normed
                        .iter()
                        .map(|value| value.to_bits())
                        .collect())
                })
            })
            .expect("an engine")
            .expect("a draft")
    };
    let prompt =
        |offset: u32| -> Vec<u32> { (0..64).map(|index| 100 + offset + index * 13).collect() };
    let mut intent = 9600_u64;
    let mut prompt_token = |stepping: &mut Stepping, slot: u32, tokens: &[u32]| {
        intent += 1;
        let (event, token, _) = stepping
            .seat_row(slot, 0, tokens, intent)
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        token
    };
    let first: Vec<u32> = [&mut budgeted, &mut plain]
        .into_iter()
        .map(|stepping| prompt_token(stepping, 0, &prompt(0)))
        .collect();
    assert_eq!(first[0], first[1]);
    // a draft writes the first seat's planned context into its ring before the pool grows
    assert!(draft_rows(models[0], &[(0, first[0])]) == draft_rows(models[1], &[(0, first[1])]));
    let second: Vec<u32> = [&mut budgeted, &mut plain]
        .into_iter()
        .map(|stepping| prompt_token(stepping, 1, &prompt(7)))
        .collect();
    assert_eq!(second[0], second[1]);
    assert_eq!(
        rings_cut(models[0]),
        2,
        "a second seat's prompt cuts a second ring"
    );
    // the growth is charged (the second ring beside the first, the second seat's state), and the
    // device's bytes stay within the charge
    let (figures, held) = executor::backend()
        .with_engine(models[0], |engine, _, _| {
            (engine.budget_figures(), engine.allocated_request_bytes())
        })
        .expect("an engine");
    let figures = figures.expect("a budget");
    assert!(
        held <= figures.mapped && figures.mapped <= figures.p,
        "{figures:?}"
    );
    assert_eq!(rings_held(models[0]), 2 * one_ring, "two rings cut");
    assert_eq!(
        figures.records,
        2 * one_ring + 2 * state,
        "exactly the two rings, the resident set and the second seat's state, as DFlash's: {figures:?}"
    );
    let both = [(0, first[0]), (1, second[0])];
    assert!(
        draft_rows(models[0], &both) == draft_rows(models[1], &both),
        "both seats' draft rows on the grown pool are the fixed pool's"
    );
    // the rings go back at detach, the state stays
    executor::backend()
        .with_engine(models[0], |engine, _, _| engine.detach_drafter())
        .expect("an engine");
    assert_eq!(records(), 2 * state, "the rings given back at detach");
}

/// **At a narrow prompt pass the lent roles are priced at the larger of the target's need and the drafter's** (the memory
/// contract's C4, AMD's ask of 2026-11-17). The 27B is opened with a 128-row pass and the DSpine drafter attached:
/// - four seats prefill in passes of 128 rows and speculate (drafts, verifies, commits);
/// - then, prefilled again, they decode step by step without drafting, so the drafter's planned appends gather past 192 rows
///   in its stash and flush as one append wider than the pass.
///
/// Some role DSpine borrows then holds more than placement prices it at a 128-row pass, and what the lent roles hold past
/// that price is never more than the drafter is charged for growing them (`crate::dspine::dspine_lent_growth_bytes`).
/// Every speculated text equals the plain decode's.
///
/// **Mutation.** Drop the growth from the drafter's charge, or lend a role wider than its price covers: this fails.
#[test]
#[ignore = "reads the 16.8 GB stock Qwen 3.8 27B Q4_K_M file and the 4 GB DSpine drafter; run with --ignored"]
fn qwen38_27b_dspine_at_a_128_row_pass_holds_the_target_scratch_to_its_price() {
    use std::sync::Arc;
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home directory"));
    let target = home.join("models/bench/qwen38-27b-Q4_K_M.gguf");
    let drafter = home.join("models/drafters/tencent-qwen3.8-27b-dspine-b16");
    if !target.is_file() || !drafter.join("model.safetensors").is_file() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the test needs {} and {}\n",
            target.display(),
            drafter.display()
        );
        return;
    }
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    const PASS: usize = 128;
    const STEPS: usize = 64;
    let _pass = NarrowPass::to(PASS as u64);
    let window = 2048_u64;
    let mut stepping = Stepping::open_seated(
        &target,
        Seating::Windowed {
            seats: SEATS,
            pool_positions: window * u64::from(SEATS),
            window,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    let config = std::fs::read(drafter.join("config.json")).expect("the configuration");
    let weights = std::fs::read(drafter.join("model.safetensors")).expect("the weights");
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_serving::dspine::DSPINE_SERVED_MLP,
        std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
    )
    .expect("the published drafter converts");
    drop(weights);
    let shape = image.shape.clone();
    let length = image.bytes.len();
    executor::backend()
        .with_engine(model, |engine, device, target| {
            let prefix = 64_usize;
            let mut buffer = device
                .allocate_as(crate::platform::HeldAs::Weights, prefix + length)
                .expect("an arena");
            buffer.bytes_mut()[prefix..prefix + length].copy_from_slice(&image.bytes);
            let arena = Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer));
            engine.detach_drafter();
            engine.with_hybrid(device, target, |hybrid, metal, view| {
                hybrid.attach_dspine_image(
                    metal,
                    view,
                    DflashImage::Shared(&arena, (prefix, length)),
                    &shape,
                )
            })
        })
        .expect("an engine")
        .expect("the DSpine drafter attaches");
    drop(image);
    let text = |length: usize, salt: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 100 + ((index * 37 + salt) % 30_000) as u32)
            .collect()
    };
    let prompts: Vec<Vec<u32>> = [600, 300, 900, 200]
        .iter()
        .enumerate()
        .map(|(salt, length)| text(*length, salt))
        .collect();
    let mut intent = 90_000_u64;
    let slots: Vec<(u32, &[u32])> = prompts
        .iter()
        .enumerate()
        .map(|(slot, prompt)| (slot as u32, prompt.as_slice()))
        .collect();
    let (served, _) = speculate_in(&mut stepping, &slots, &mut intent, PASS, STEPS);
    empty_seats(&mut stepping);
    // decode steps the drafter follows and never drafts from: its stash flushes one append wider than the pass
    let off = plain_in(&mut stepping, &slots, &mut intent, PASS, STEPS);
    let roles = executor::backend()
        .with_engine(model, |engine, device, target| {
            engine.with_hybrid(device, target, |hybrid, _, _| {
                Ok(hybrid.dspine_lent_scratch(PASS as u64))
            })
        })
        .expect("an engine")
        .expect("a hybrid engine");
    let growth =
        crate::dspine::dspine_lent_growth_bytes(&shape, crate::dspine::DSPINE_POOL_RINGS, PASS);
    // what each lent role holds past the target's own price
    let past: u64 = roles
        .iter()
        .map(|(kept, priced)| kept.saturating_sub(*priced))
        .sum();
    println!(
        "dspine-narrow-pass lent_roles={roles:?} past_the_target_price={past} growth={growth}"
    );
    assert!(
        past > 0,
        "the stash's wide append grew a lent role past the target's own price"
    );
    assert!(
        past <= growth,
        "the lent roles hold {past} B past the target's price, more than the drafter's growth {growth} B"
    );
    for (index, request) in served.iter().enumerate() {
        assert_eq!(
            request.tokens[..=STEPS],
            off[index][..=STEPS],
            "prompt {index}"
        );
    }
}

fn report(name: &str, clients: usize, served: &Served, costs: &Costs) {
    let committed = served.tokens.len() - 1;
    println!(
        "dspine-serve clients={clients} prompt={name} rounds={} tokens={committed} tokens_a_round={:.3} \
         drafted={} accepted={} refused={} loop_rounds={} draft_ms_a_round={:.2} verify_ms_a_round={:.2}",
        served.rounds,
        committed as f64 / served.rounds.max(1) as f64,
        served.drafted,
        served.accepted,
        served.refused,
        costs.rounds,
        costs.draft_seconds * 1e3 / costs.rounds.max(1) as f64,
        costs.verify_seconds * 1e3 / costs.rounds.max(1) as f64,
    );
}

/// **The DSpine drafter beside the 27B with its top layers streamed drafts what it drafts beside the
/// model held whole** (TF-P02-104, the design's step 2, `apple-drafters-beside-streamed-hybrid-design-20261121.md`):
/// the stock 27B Q4_K_M with the published DSpine drafter, once whole and once under
/// `--weights-on-card 12 GiB`, where the streamed run starts below the drafter's last captured
/// layer (asserted). The same words on both: prompts of 600 and 300 tokens on two seats, a draft
/// pass of both and of each alone (`dspine_batch`, the draft pass the draft made ahead runs; its
/// `prefetched` bookkeeping is the draft word's, not run here), a step and a
/// draft, a verify of four rows with a commit of two (the recurrent state replayed) and a draft, a
/// batched step and a draft of both. Every draft and every row is the same.
///
/// **Mutation.** Capture a layer's rows before the command buffer that wrote them, or run the
/// drafter's pass in a target buffer a cut closed: a draft differs.
#[test]
#[ignore = "reads the 16.8 GB stock Qwen 3.8 27B Q4_K_M file twice and the 4 GB DSpine drafter; run with --ignored"]
fn qwen38_27b_dspine_beside_the_streamed_model_drafts_as_beside_the_whole() {
    use std::sync::Arc;
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home directory"));
    let target = home.join("models/fp4/qwen38-27b-Q4_K_M.gguf");
    let drafter = home.join("models/drafters/tencent-qwen3.8-27b-dspine-b16");
    if !target.is_file() || !drafter.join("model.safetensors").is_file() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: the test needs {} and {}\n",
            target.display(),
            drafter.display()
        );
        return;
    }
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let config = std::fs::read(drafter.join("config.json")).expect("the configuration");
    let weights = std::fs::read(drafter.join("model.safetensors")).expect("the weights");
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_serving::dspine::DSPINE_SERVED_MLP,
        std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
    )
    .expect("the published drafter converts");
    drop(weights);
    let seating = Seating::Bound {
        seats: 2,
        pool_positions: 2048,
    };
    let sequence = |stepping: &mut Stepping| -> (Vec<Vec<u32>>, Vec<Vec<u8>>) {
        let model = stepping.seat(0).model.0.raw;
        let (shape, length) = (image.shape.clone(), image.bytes.len());
        executor::backend()
            .with_engine(model, |engine, device, target| {
                let prefix = 64_usize;
                let mut buffer = device
                    .allocate_as(crate::platform::HeldAs::Weights, prefix + length)
                    .expect("an arena");
                buffer.bytes_mut()[prefix..prefix + length].copy_from_slice(&image.bytes);
                let arena = Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer));
                engine.detach_drafter();
                engine.with_hybrid(device, target, |hybrid, metal, view| {
                    hybrid.attach_dspine_image(
                        metal,
                        view,
                        DflashImage::Shared(&arena, (prefix, length)),
                        &shape,
                    )
                })
            })
            .expect("an engine")
            .expect("the DSpine drafter attaches");
        let draft = |requests: &[(usize, u32)]| -> Vec<Vec<u32>> {
            executor::backend()
                .with_engine(model, |engine, device, target| {
                    engine.dspine_batch(device, target, requests, 15)
                })
                .expect("an engine")
                .expect("a DSpine draft")
        };
        let prompts: [Vec<u32>; 2] = [
            (0..600)
                .map(|index| 1000 + (index * 37 % 9000) as u32)
                .collect(),
            (0..300)
                .map(|index| 2000 + (index * 53 % 7000) as u32)
                .collect(),
        ];
        let mut intent = 90_000_u64;
        let mut anchors = Vec::new();
        for (slot, prompt) in prompts.iter().enumerate() {
            anchors.push((
                slot,
                prefill(stepping, slot as u32, prompt, &mut intent, CHUNK),
            ));
        }
        let mut drafts = draft(&anchors);
        drafts.extend(draft(&anchors[..1]));
        drafts.extend(draft(&anchors[1..]));
        let at = prompts[0].len() as u64;
        intent += 1;
        let (event, next, _) = stepping
            .seat_row(0, at, &[anchors[0].1], intent)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        drafts.extend(draft(&[(0, next)]));
        let mut rows = stepping
            .verify(&[(0, at + 1, vec![next, 9, 11, 13])])
            .expect("a verify");
        stepping.commit(&[(0, 2)]).expect("a commit");
        drafts.extend(draft(&[(0, 5)]));
        rows.extend(
            stepping
                .rows_of(&[(0, 9, at + 3), (1, anchors[1].1, prompts[1].len() as u64)])
                .expect("a batched step"),
        );
        drafts.extend(draft(&[(0, 17), (1, 23)]));
        (drafts, rows)
    };
    executor::reset();
    let mut whole = Stepping::open_seated(&target, seating);
    let (drafts_whole, rows_whole) = sequence(&mut whole);
    drop(whole);
    executor::reset();
    let mut streamed = Stepping::open_placed(
        &target,
        Placing::Host {
            ceiling: Some(12 << 30),
            free: None,
        },
        seating,
    );
    let first = executor::backend()
        .first_streamed_layer_of_the_one_model()
        .expect("a streamed run");
    let captured = image.shape.target_layers.iter().copied().max().unwrap_or(0) as usize;
    assert!(
        first <= captured,
        "the first streamed layer is {first}, past the last captured layer {captured}"
    );
    let (drafts, rows) = sequence(&mut streamed);
    assert!(
        drafts.iter().all(|draft| !draft.is_empty()),
        "every request drafted"
    );
    assert_eq!(drafts, drafts_whole, "the drafts beside the streamed model");
    assert_eq!(rows.len(), rows_whole.len());
    for (index, (row, reference)) in rows.iter().zip(&rows_whole).enumerate() {
        assert!(row == reference, "row {index} differs beside the drafter");
    }
    println!(
        "real_model qwen38-27b streamed from layer {first} (captured up to {captured}) beside DSpine: \
         weights_on_disk={} {} drafts and {} rows, each the whole model's",
        executor::backend().weights_on_disk_of_the_one_model(),
        drafts.len(),
        rows.len()
    );
    drop(streamed);
    executor::reset();
}
