// =============================================================================
// File: decode_device_tests.rs
// Description: One-token steps of a loaded NemoChonk target on real cards, against its prompt blocks and the retained greedy texts.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::decode_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::NANO;
use super::device_tests::{ANSWERS, SEAT, digest, loaded, loaded_over, story};
use super::target::NemochonkTarget;
use sha2::{Digest, Sha256};
use std::time::Instant;

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";

/// Tokens of a greedy text: one pick from the prompt's last row, then one from each step's.
const TEXT: usize = 256;

/// The greedy texts of the story prompt on two R9700s by prompt length, retained since the attention reads a list of
/// positions (TF-P02-142): the digest of the 256 tokens as 32-bit words, and that of the last step's row in binary64.
const TEXTS: [(usize, &str, &str); 3] = [
    (
        39,
        "f80d9fd289ea77fa9c0eb7b18fd1e5c656766104c397ee302a04480c40cec875",
        "cb66bf04e1778798b07406e31c19e39c17b198a56427a636d8c776a0c2099d31",
    ),
    (
        1024,
        "b06ef59a4879e8b2d068c948e1c0103d2286b2eabee5179cc75d601af87ff839",
        "383737569fec091819195a53127d31f10138d067f660d5d49370397891e1fb38",
    ),
    (
        1792,
        "35eb2607c944ba321a6e8e2a80e776019125005c615f8190c7a554e75df6daae",
        "fa049885719686c4a321c9a92aabfbb602b4d919a329429cbbefe749ec9b8e5a",
    ),
];

/// The first of the greatest scores.
fn greedy(row: &[f32]) -> u32 {
    let most = row.iter().copied().max_by(f32::total_cmp).unwrap();
    let place = row.iter().position(|v| v.to_bits() == most.to_bits());
    place.unwrap() as u32
}

fn hashed(bytes: impl Iterator<Item = u8>) -> String {
    let hash = Sha256::digest(bytes.collect::<Vec<_>>());
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The retained texts, each from an empty seat. The rates are diagnostic, not a benchmark.
fn texts(target: &mut NemochonkTarget) {
    let (mut given, mut known) = (Vec::new(), Vec::new());
    for (length, tokens, scores) in TEXTS {
        target.reset().unwrap();
        let row = target.prompt_block(&story(length), true).unwrap().unwrap();
        let (_, answer) = ANSWERS.iter().find(|(of, _)| *of == length).unwrap();
        known.push([*answer, tokens, scores].map(String::from));
        let answer = digest(&row);
        let mut text = vec![greedy(&row)];
        let mut last = Vec::new();
        let clock = Instant::now();
        while text.len() < TEXT {
            last = target.decode(text[text.len() - 1]).unwrap();
            text.push(greedy(&last));
        }
        let ms = clock.elapsed().as_secs_f64() * 1e3 / (TEXT - 1) as f64;
        eprintln!("diagnostic: {length} tokens, then {ms:.3} ms a step");
        assert_eq!(target.position(), length + TEXT - 1);
        let text = text.iter().flat_map(|token| token.to_le_bytes());
        let last = last.iter().flat_map(|&v| f64::from(v).to_le_bytes());
        given.push([answer, hashed(text), hashed(last)]);
    }
    assert_eq!(
        given, known,
        "the prompts' scores, the texts and their last scores"
    );
    // A prompt behind the steps starts from an empty seat and finds the cards at rest.
    target.reset().unwrap();
    let row = target.prompt_block(&story(39), true).unwrap().unwrap();
    assert_eq!(digest(&row), ANSWERS[0].1);
}

/// Greedy steps behind three prompts give the retained texts and scores.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn greedy_steps_give_the_retained_texts() {
    texts(&mut loaded(FILE));
}

/// The same with all recurrent heads on the first card, as where the others have no room.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn steps_with_the_heads_on_one_card_give_the_retained_texts() {
    let (mut target, _) = loaded_over(FILE, 1, false, SEAT);
    assert_eq!(target.stepping(), 1);
    texts(&mut target);
}

/// A step is a prompt block of one row: the same scores and the same seat, wherever steps and blocks follow each other,
/// from an empty seat to a full one.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn steps_and_prompt_blocks_share_one_seat() {
    let mut target = loaded(FILE);
    let prompt = |target: &mut NemochonkTarget, ids: &[u32]| {
        target.prompt_block(ids, true).unwrap().unwrap()
    };
    // Every token by a step, from an empty seat.
    let ids = story(39);
    target.reset().unwrap();
    let mut row = Vec::new();
    for &id in &ids {
        row = target.decode(id).unwrap();
    }
    assert_eq!((target.position(), row.len()), (39, NANO.vocabulary));
    assert_eq!(digest(&row), ANSWERS[0].1);
    // Prompt, steps, prompt.
    target.reset().unwrap();
    prompt(&mut target, &ids[..20]);
    for &id in &ids[20..25] {
        target.decode(id).unwrap();
    }
    let row = prompt(&mut target, &ids[25..]);
    assert_eq!(digest(&row), ANSWERS[0].1);
    // Steps against blocks of one row at the cuts of the cards' positions, and to the end of the seat. The keys and
    // values of the round before stay stored, so both rounds overwrite the same ones.
    let full = story(SEAT);
    for (start, count) in [(14, 4), (30, 4), (255, 3), (SEAT - 9, 9)] {
        let steps = &full[start..start + count];
        target.reset().unwrap();
        prompt(&mut target, &full[..start]);
        let blocks = steps
            .iter()
            .map(|&id| digest(&prompt(&mut target, &[id])))
            .collect::<Vec<_>>();
        let state = target.state_digests().unwrap();
        target.reset().unwrap();
        prompt(&mut target, &full[..start]);
        for (i, (&id, scores)) in steps.iter().zip(&blocks).enumerate() {
            let row = target.decode(id).unwrap();
            assert_eq!(target.position(), start + i + 1);
            assert_eq!(digest(&row), *scores, "position {}", start + i);
        }
        assert_eq!(target.state_digests().unwrap(), state, "behind {start}");
    }
    // A full seat refuses the next step and keeps what it holds.
    let state = target.state_digests().unwrap();
    assert_eq!(target.position(), SEAT);
    assert!(target.decode(1).is_err());
    assert_eq!(target.position(), SEAT);
    assert_eq!(target.state_digests().unwrap(), state);
    // So does a token outside the vocabulary, and the seat goes on.
    target.reset().unwrap();
    prompt(&mut target, &ids[..38]);
    assert!(target.decode(NANO.vocabulary as u32).is_err());
    assert_eq!(target.position(), 38);
    let row = target.decode(ids[38]).unwrap();
    assert_eq!(digest(&row), ANSWERS[0].1);
}

/// The same where the index chooses the positions, from the last row that sees all of them on.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn steps_and_prompt_blocks_choose_the_same_positions() {
    let (mut target, _) = loaded_over(FILE, usize::MAX, false, 5000);
    let full = story(5000);
    let prompt = |target: &mut NemochonkTarget, ids: &[u32]| {
        target.prompt_block(ids, true).unwrap().unwrap()
    };
    for (start, count) in [(2046, 4), (4093, 5)] {
        target.reset().unwrap();
        prompt(&mut target, &full[..start]);
        let steps = full[start..start + count].iter();
        let steps = steps.map(|&id| digest(&target.decode(id).unwrap()));
        let steps = steps.collect::<Vec<_>>();
        let state = target.state_digests().unwrap();
        // blocks of one row, then one block of all of them
        target.reset().unwrap();
        prompt(&mut target, &full[..start]);
        for (i, scores) in steps.iter().enumerate() {
            let row = prompt(&mut target, &full[start + i..][..1]);
            assert_eq!(digest(&row), *scores, "position {}", start + i);
        }
        assert_eq!(target.state_digests().unwrap(), state, "behind {start}");
        for (cut, most) in [(start - 100, 256), (1000, 77)] {
            target.reset().unwrap();
            prompt(&mut target, &full[..cut]);
            let row = target.prompt_blocks_of(&full[cut..start + count], true, most);
            let row = digest(&row.unwrap().unwrap());
            assert_eq!(
                Some(&row),
                steps.last(),
                "{cut} positions, then {most} rows a block"
            );
            assert_eq!(target.state_digests().unwrap(), state, "behind {cut}");
        }
    }
}

#[test]
#[ignore = "opens the two R9700s for a retained Nano Q3 prompt and decode diagnostic"]
fn alternating_prompt_decode() {
    let mut target = loaded(FILE);
    for turn in 0..11 {
        let mut cases = TEXTS;
        if turn % 2 == 0 {
            cases.reverse();
        }

        for (length, tokens, scores) in cases {
            target.reset().unwrap();
            let ids = story(length);
            let begin = Instant::now();
            let row = target.prompt_block(&ids, true).unwrap().unwrap();
            let prefill = begin.elapsed().as_nanos();
            let known = ANSWERS.iter().find(|(of, _)| *of == length).unwrap();
            assert_eq!(digest(&row), known.1, "{length} tokens");
            let mut text = vec![greedy(&row)];
            let mut last = Vec::new();
            let clock = Instant::now();
            while text.len() < TEXT {
                last = target.decode(text[text.len() - 1]).unwrap();
                text.push(greedy(&last));
            }
            let decode = clock.elapsed().as_nanos();

            assert_eq!(target.position(), length + TEXT - 1);
            let text = text.iter().flat_map(|token| token.to_le_bytes());
            assert_eq!(hashed(text), tokens, "the text behind {length} tokens");
            let last = last.iter().flat_map(|&v| f64::from(v).to_le_bytes());
            assert_eq!(hashed(last), scores, "the scores behind {length} tokens");

            eprintln!(
                "trial={turn} prompt={length} prefill={prefill} decode={decode} tokens={tokens} scores={scores}"
            );
        }
    }
}
