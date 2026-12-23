// =============================================================================
// File: decode_device_tests.rs
// Description: One-token steps of a loaded NemoChonk target on real cards, against its prompt blocks and the retained greedy texts.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::decode_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::device_tests::{ANSWERS, digest, loaded, loaded_over, story};
use super::target::NemochonkTarget;
use super::{NANO, SEAT_POSITIONS};
use sha2::{Digest, Sha256};
use std::time::Instant;

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";

/// Tokens of a greedy text: one pick from the prompt's last row, then one from each step's.
const TEXT: usize = 256;

/// The greedy texts of the story prompt on two R9700s by prompt length, as the one-row diagnostic gave them before this
/// engine (TF-P02-142): the digest of the 256 tokens as 32-bit words, and that of the last step's row in binary64.
const TEXTS: [(usize, &str, &str); 3] = [
    (
        39,
        "f80d9fd289ea77fa9c0eb7b18fd1e5c656766104c397ee302a04480c40cec875",
        "04ae6dacc462f359f7c032b8e4e3a34b0b4584ea64d2c3be7b39c4efcf5c8f3f",
    ),
    (
        1024,
        "f5408cfd4cd2e30575eabbfa77722a602c5dc9b71e58f2252f3eae0e77887aaf",
        "430d9ec5b29d683ba1d9ef61fae21d0db433092ffeba5c4d2a22fb9195fff0be",
    ),
    (
        1792,
        "f7f6f1f3e6521e66098a22d3db5efa314d87a86c2935a86014b96ad63b5bdae0",
        "b1e421ec45a375595ebd7242615cf7d393d26322c6c7525539f1c8a7c7ea55f9",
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
    for (length, tokens, scores) in TEXTS {
        target.reset().unwrap();
        let row = target.prompt_block(&story(length), true).unwrap().unwrap();
        let known = ANSWERS.iter().find(|(of, _)| *of == length).unwrap();
        assert_eq!(digest(&row), known.1, "{length} tokens");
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
        assert_eq!(hashed(text), tokens, "the text behind {length} tokens");
        let last = last.iter().flat_map(|&v| f64::from(v).to_le_bytes());
        assert_eq!(hashed(last), scores, "the scores behind {length} tokens");
    }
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
    let (mut target, _) = loaded_over(FILE, 1, false);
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
    let full = story(SEAT_POSITIONS);
    for (start, count) in [(14, 4), (30, 4), (255, 3), (SEAT_POSITIONS - 9, 9)] {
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
    assert_eq!(target.position(), SEAT_POSITIONS);
    assert!(target.decode(1).is_err());
    assert_eq!(target.position(), SEAT_POSITIONS);
    assert_eq!(target.state_digests().unwrap(), state);
    // So does a token outside the vocabulary, and the seat goes on.
    target.reset().unwrap();
    prompt(&mut target, &ids[..38]);
    assert!(target.decode(NANO.vocabulary as u32).is_err());
    assert_eq!(target.position(), 38);
    let row = target.decode(ids[38]).unwrap();
    assert_eq!(digest(&row), ANSWERS[0].1);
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
