// =============================================================================
// File: instructions.rs
// Description: The instructions the wave interpreter learnt for the vision tower, each held to what an R9700 answered.
// Example: cargo test -p kernel-forge nano_tower::instructions
// =============================================================================

//! `backends/amd/fixtures/nano_tower_instructions.txt` holds the operands of 128 lanes and the card's answers, recorded by
//! `the_card_answers_the_words_the_interpreter_is_held_to` of the AMD backend, which holds a card to the same words. The
//! operands take in halves and FP32 words that are no normal numbers, ties, the ends of both ranges, infinities and NaN of
//! either kind. A NaN is held to be one and not to its payload, which no program of the tower reads.

use super::{PROBE_ANSWER, PROBE_GIVEN, source};
use crate::kernels::lane::f16_to_f32;
use crate::kernels::wave::{Grid, selected};

const RECORDED: &str =
    include_str!("../../../../../backends/amd/fixtures/nano_tower_instructions.txt");
const LANES: usize = 32;

/// A lane's operands, the card's words and the interpreter's.
struct Lane {
    given: Vec<u32>,
    card: Vec<u32>,
    own: Vec<u32>,
}

fn lanes() -> Vec<Lane> {
    let word = |text: &str| u32::from_str_radix(text, 16).unwrap();
    let recorded: Vec<Vec<u32>> = RECORDED
        .lines()
        .map(|line| line.split_whitespace().map(word).collect())
        .collect();
    let (from, to) = (256, 256 + recorded.len() * PROBE_GIVEN * 4);
    let mut memory = vec![0; to + recorded.len() * PROBE_ANSWER * 4];
    memory[..8].copy_from_slice(&(from as u64).to_le_bytes());
    memory[8..16].copy_from_slice(&(to as u64).to_le_bytes());
    let given = recorded.iter().flat_map(|line| &line[..PROBE_GIVEN]);
    for (into, word) in memory[from..to]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(given)
    {
        *into = word.to_le_bytes();
    }
    let mut grid = Grid::new(memory);
    let groups = (recorded.len() / LANES) as u32;
    grid.dispatch(&source("nano-tower-probe").unwrap().0, LANES, groups, 0);
    let own = grid.memory[to..].as_chunks::<4>().0.chunks(PROBE_ANSWER);
    let lanes = recorded.iter().zip(own).map(|(line, own)| {
        assert_eq!(line.len(), PROBE_GIVEN + PROBE_ANSWER);
        Lane {
            given: line[..PROBE_GIVEN].to_vec(),
            card: line[PROBE_GIVEN..].to_vec(),
            own: own.iter().map(|word| u32::from_le_bytes(*word)).collect(),
        }
    });
    lanes.collect()
}

/// The word, and one word for every NaN.
fn plain(word: u32) -> u32 {
    if f32::from_bits(word).is_nan() {
        0x7fc0_0000
    } else {
        word
    }
}

/// The two halves of a word, and one half for every NaN.
fn plain_halves(word: u32) -> [u16; 2] {
    [word as u16, (word >> 16) as u16].map(|half| {
        if f16_to_f32(half).is_nan() {
            0x7e00
        } else {
            half
        }
    })
}

/// The flags of a selection are read as the interpreter read the third one before the mixed operations came, over every
/// setting of a list of one to four.
#[test]
fn a_selection_reads_its_third_flag_as_before() {
    for length in 1..=4 {
        for setting in 0..1_u32 << length {
            let flag = |at: u32| if setting >> at & 1 == 1 { "1" } else { "0" };
            let list = format!("{}]", (0..length).map(flag).collect::<Vec<_>>().join(","));
            let before = list.trim_end_matches(']').split(',').nth(2) == Some("1");
            let own = selected(&list);
            assert_eq!(own[2], before, "{list}");
            assert_eq!(own, [0, 1, 2].map(|at| setting >> at & 1 == 1), "{list}");
        }
    }
}

/// **The matrix product**: which half of which lane is which element, and the sum. The first group's sums are exact in every
/// order and are the card's bit for bit; the others round, and lie within the card's own cut of what it adds. A NaN and an
/// infinity stay in their row and column, and every end of a sum that is none of a number is the card's.
#[test]
fn the_matrix_product_is_the_cards_within_its_cut() {
    for (group, wave) in lanes().chunks(LANES).enumerate() {
        let half = |lane: usize, at: usize| {
            f16_to_f32((wave[lane].given[at / 2] >> (16 * (at % 2))) as u16)
        };
        for (lane, held) in wave.iter().enumerate() {
            for r in 0..8 {
                let (row, column) = (8 * (lane / 16) + r, lane % 16);
                let product = |k: usize| {
                    let far = 16 * (k / 8);
                    f64::from(half(row + far, k % 8)) * f64::from(half(column + far, 8 + k % 8))
                };
                let start = f64::from(f32::from_bits(held.given[8 + r]));
                let size = start.abs() + (0..16).map(|k| product(k).abs()).sum::<f64>();
                let [card, own] = [held.card[r], held.own[r]];
                if group == 0 || !size.is_finite() {
                    assert_eq!(
                        plain(own),
                        plain(card),
                        "group {group}, row {row}, column {column}"
                    );
                } else {
                    let [card, own] = [card, own].map(|word| f64::from(f32::from_bits(word)));
                    let most = size * 2_f64.powi(-22);
                    assert!(
                        (card - own).abs() <= most,
                        "group {group}, row {row}, column {column}: {card} {own}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_transposing_load_is_the_cards() {
    for (at, lane) in lanes().iter().enumerate() {
        assert_eq!(lane.own[8..12], lane.card[8..12], "lane {at}");
    }
}

/// **The mixed operations**: a half read from either end and added to a word, and a word rounded once to a half that leaves
/// the other half of its register.
#[test]
fn the_mixed_operations_are_the_cards() {
    for (at, lane) in lanes().iter().enumerate() {
        for word in 12..15 {
            assert_eq!(
                plain(lane.own[word]),
                plain(lane.card[word]),
                "lane {at}, word {word}"
            );
        }
        for word in 15..17 {
            assert_eq!(
                plain_halves(lane.own[word]),
                plain_halves(lane.card[word]),
                "lane {at}, word {word}"
            );
        }
        // what was in the other half before
        let before = lane.given[18];
        assert_eq!(lane.card[15] >> 16, before >> 16, "lane {at}");
        assert_eq!(lane.card[16] & 0xffff, before & 0xffff, "lane {at}");
    }
}

/// The largest of three words, of magnitudes and with a sign, a NaN in any place answered.
#[test]
fn the_maximum_of_three_is_the_cards() {
    for (at, lane) in lanes().iter().enumerate() {
        assert_eq!(lane.own[17..19], lane.card[17..19], "lane {at}");
    }
}

/// **The reciprocal of a root** is the nearest number or its neighbour; of what is below the normal numbers it is an infinity
/// of its sign, and of what is below zero a NaN.
#[test]
fn the_reciprocal_root_is_the_cards_within_one_place() {
    for (at, lane) in lanes().iter().enumerate() {
        for word in 19..21 {
            let [card, own] = [lane.card[word], lane.own[word]].map(plain);
            let whole = f32::from_bits(card).is_finite() && f32::from_bits(own).is_finite();
            let apart = if whole { 1 } else { 0 };
            assert!(
                card.abs_diff(own) <= apart,
                "lane {at}, word {word}: {card:08x} {own:08x}"
            );
        }
    }
}

/// The class of a NaN of either kind and of plus infinity, and of nothing else.
#[test]
fn the_class_of_what_is_no_number_is_the_cards() {
    let lanes = lanes();
    for (at, lane) in lanes.iter().enumerate() {
        assert_eq!(lane.own[21..23], lane.card[21..23], "lane {at}");
    }
    assert!(
        lanes.iter().any(|lane| lane.card[21] == 1) && lanes.iter().any(|lane| lane.card[21] == 0)
    );
}

/// The branch where no lane holds: one group of the four has none.
#[test]
fn the_branch_on_no_lane_is_the_cards() {
    let lanes = lanes();
    let waves: Vec<u32> = lanes.chunks(LANES).map(|wave| wave[0].card[23]).collect();
    assert_eq!(waves, [2, 2, 2, 1]);
    for (at, lane) in lanes.iter().enumerate() {
        assert_eq!(lane.own[23], lane.card[23], "lane {at}");
    }
}
