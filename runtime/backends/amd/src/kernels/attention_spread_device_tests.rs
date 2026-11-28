// =============================================================================
// File: attention_spread_device_tests.rs
// Description: Card test of the decode attention's spread: a row's slices walked by fewer workgroups answer the bits one workgroup a slice answers, on every dense fused program and both caches, and the multi-row program's fold of up to eight slices answers the fused program's.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib attention_spread_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What is held here.** A decoding row's head is cut into slices by a rule of the row's own reach
//! and the heads its program answers (`chunk::attention_slices`, `chunk::attention_decode_split`):
//! the slices are the order the row's partial sums meet in, so they are the row's numerics. How
//! many workgroups walk those slices follows the pass (`chunk::attention_spread`), which the rule
//! of this tree allows only where a permanent test holds every choice to the same bits. This is
//! that test.

use super::catalogue::CacheStreams;
use super::chunk::{DenseHeads, attention_decode_split};
use super::dense_shares::dense_spread_answers;
use super::program::Program;
use super::qwen::DispatchRunner;

/// **Every spread of a row's slices answers one workgroup a slice, bit for bit**, and the
/// multi-row program answers the fused program: over half precision and the FP8 cache, the whole
/// model's heads and every share of them, a plain step and a verify pass of three rows, at a reach
/// cut into two slices, at one cut into four and at one cut into the most a program's heads take
/// (four for the whole model, eight for a share).
///
/// **Mutations (each run on the card, 2026-11-28, and each fails here).** The dispatch left the
/// walk word zero while it sent the spread's workgroups (`ATTENTION_DECODE_WALK_WORD`'s argument in
/// `chunk::decode_attention_plan` written as `0`): the slices nobody walked are never announced
/// and no answer is written. The merging waves went on without the query elements the merge took
/// (the restores at `.Lheld` in `attention_decode::merge_and_publish` made moves of a register
/// onto itself, the fused programs re-emitted): every cell of a walked row differs. The multi-row
/// program's slices folded in the reverse order (`attention_decode_rows`'s fold loop reversed,
/// the rows programs re-emitted): the verify rows differ from the fused program's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_spread_of_a_rows_slices_answers_the_same_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut compared = 0;
    for streams in [CacheStreams::HALF, CacheStreams::FP8] {
        let mut programs: Vec<(Program, u32)> = Vec::new();
        // 700 positions are two slices of any head, 4,100 four, 8,300 the most a program's heads
        // take; none is a whole number of turns, so the tail of a walked slice is read too
        for depth in [700_usize, 4_100, 8_300] {
            let answers =
                dense_spread_answers(&mut runner, depth, streams).expect("the decodes run");
            for answer in answers {
                assert_eq!(answer.answered.len(), answer.whole.len(), "{}", answer.name);
                assert!(
                    answer.answered.iter().all(|value| value.is_finite())
                        && answer.answered.iter().any(|value| *value != 0.0),
                    "{}: an attended row is finite and not all zero",
                    answer.name
                );
                let wrong = answer
                    .answered
                    .iter()
                    .zip(&answer.whole)
                    .filter(|(own, held_to)| own.to_bits() != held_to.to_bits())
                    .count();
                assert_eq!(
                    wrong, 0,
                    "{}: {wrong} cells differ from one workgroup a slice",
                    answer.name
                );
                let slices = answer
                    .name
                    .rsplit("slices=")
                    .next()
                    .and_then(|count| count.parse::<u32>().ok())
                    .expect("a comparison names its slices");
                if !programs.contains(&(answer.program, slices)) {
                    programs.push((answer.program, slices));
                }
                compared += 1;
            }
        }
        // every program was walked at every slice count its heads take, not only at two
        let mut every = vec![DenseHeads::WHOLE];
        every.extend((1..=4).map(|key_heads| DenseHeads {
            first_key: 0,
            key_heads,
        }));
        for heads in every {
            let own = heads.programs_over(streams).expect("the heads' programs");
            let most = attention_decode_split(heads.query_heads());
            for program in [own.fused, own.rows] {
                for slices in [2, 4, 8].into_iter().filter(|slices| *slices <= most) {
                    assert!(
                        programs.contains(&(program, slices)),
                        "{program:?} was not compared at {slices} slices"
                    );
                }
            }
        }
    }
    println!("attention_spread compared={compared}");
}
