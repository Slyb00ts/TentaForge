// =============================================================================
// File: tests.rs
// Description: The products of the release's BF16 matrices as text, and on a card against their definition in binary64.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::bf16
// =============================================================================

use super::*;
use crate::emitter::kernels::k_slices::k_slices;

/// The BF16 matrices that a prompt pass multiplies, rows before columns.
const SHAPES: [[u32; 2]; 11] = [
    [3072, 3072],
    [9216, 3072],
    [4608, 3072],
    [1536, 3072],
    [3072, 1536],
    [12_288, 3072],
    [3072, 12_288],
    [4096, 3072],
    [3072, 4096],
    [768, 3072],
    [3072, 768],
];

fn matrix([rows, columns]: [u32; 2]) -> MatrixShare {
    MatrixShare { rows, columns }
}

#[test]
fn a_launch_covers_its_tokens_and_refuses_other_shapes() {
    for target in Target::ALL {
        for shape in SHAPES {
            let matrix = matrix(shape);
            let [rows, columns] = shape.map(|n| n as usize);
            for tokens in [1, 127, 128, 129, 2047, 2048, 2049] {
                for stored in [Stored::Sums, Stored::Activated] {
                    let out = tokens * rows * stored.bytes();
                    let views = [2 * rows * columns, 2 * tokens * columns, out];
                    let grid = nano_bf16_grid(matrix, tokens, views, stored).unwrap();
                    let [stripe, lines, stripes] = grid.grid;
                    assert_eq!(lines * ROWS_A_BLOCK, matrix.rows);
                    assert!(stripe * TOKENS_A_BLOCK * 2 * matrix.columns <= STRIPE);
                    let held = stripe * stripes * TOKENS_A_BLOCK;
                    assert!(held as usize >= tokens, "{shape:?} {tokens}");
                    assert!(
                        (held - stripe * TOKENS_A_BLOCK) < tokens as u32,
                        "an idle stripe"
                    );
                    for i in 0..3 {
                        let mut short = views;
                        short[i] -= 1;
                        assert!(nano_bf16_grid(matrix, tokens, short, stored).is_none());
                    }
                }
            }
            let words = nano_bf16_words(matrix, 5).unwrap();
            let parts = matrix.columns / words[3];
            assert_eq!(words, [shape[0], shape[1], 5, matrix.columns / parts]);
            assert!(parts >= PARTS && words[3].is_power_of_two());
            // if an instruction loses at most the last place of its largest magnitude for each term and for its result, the sums keep
            // the bound that they had as chains of the older slices
            let slices = k_slices(target, shape[1], shape[0]);
            let units = f64::from(34 * (words[3] / 16) + parts);
            let units = units / (1. - units * 2f64.powi(-24));
            assert!(units <= f64::from(2 * shape[1] / 16 + slices));
        }
    }
    let good = MatrixShare {
        rows: 64,
        columns: 768,
    };
    let most = [usize::MAX; 3];
    assert!(nano_bf16_grid(good, 1, most, Stored::Sums).is_some());
    assert!(nano_bf16_grid(good, 0, most, Stored::Sums).is_none());
    for bad in [
        MatrixShare { rows: 0, ..good },
        MatrixShare { rows: 72, ..good },
        MatrixShare { columns: 0, ..good },
        MatrixShare {
            columns: 832,
            ..good
        },
        MatrixShare {
            columns: 12_544,
            ..good
        },
    ] {
        assert!(
            nano_bf16_grid(bad, 1, most, Stored::Sums).is_none(),
            "{bad:?}"
        );
        assert!(nano_bf16_words(bad, 1).is_none());
    }
    for columns in [
        1,
        64,
        128,
        640,
        767,
        1 << 25,
        1 << 31,
        (1 << 31) + 768,
        u32::MAX,
    ] {
        let bad = MatrixShare { columns, ..good };
        assert!(nano_bf16_words(bad, 1).is_none(), "{bad:?}");
        assert!(nano_bf16_grid(bad, 1, most, Stored::Sums).is_none());
    }
    for (columns, part) in [
        (768, 32),
        (1536, 64),
        (3072, 128),
        (4096, 128),
        (12_288, 128),
    ] {
        let words = nano_bf16_words(MatrixShare { columns, ..good }, 1);
        assert_eq!(words, Some([64, columns, 1, part]));
    }
    let last = i32::MAX as u32;
    assert_eq!(nano_bf16_words(good, last), Some([64, 768, last, 32]));
    for tokens in [0, last + 1, u32::MAX] {
        assert!(nano_bf16_words(good, tokens).is_none(), "{tokens} tokens");
        assert!(nano_bf16_grid(good, tokens as usize, most, Stored::Sums).is_none());
    }
    assert!(nano_bf16_rows_grid(3, 768, [3 * 3072, 3 * 1536, 12]).is_some());
    assert!(nano_bf16_rows_grid(3, 768, [3 * 3072, 3 * 1536, 11]).is_none());
    assert!(nano_bf16_rows_grid(0, 768, most).is_none());
    assert!(nano_bf16_rows_grid(1, 770, most).is_none());
}

#[test]
fn a_stage_is_multiplied_while_the_next_one_fills() {
    for target in Target::ALL {
        for (stored, lift) in [
            (Stored::Sums, Lift::None),
            (Stored::Activated, Lift::None),
            (Stored::Sums, Lift::Exponents),
            (Stored::Activated, Lift::Exponents),
        ] {
            let kernel = nano_bf16_product(target, stored, lift).unwrap();
            let bounds = &kernel.descriptor.bounds;
            assert_eq!(bounds.exact_block, Some([32, 4, 1]));
            assert_eq!(
                (bounds.static_shared_bytes, bounds.max_local_bytes),
                (49_152, 0)
            );
            let (start, turns) = kernel.image.text().split_once("next_turn:").unwrap();
            let (turn, end) = turns.split_once("bra next_turn;").unwrap();
            let count = |op: &str| [start, turn, end].map(|part| part.matches(op).count());
            assert_eq!(
                count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
                [0, 128, 0]
            );
            assert_eq!(count("cp.async.cg.shared.global"), [12, 24, 0]);
            // all sums at the four places where a part may end
            assert_eq!(count("add.rn.f32")[1], 4 * 64);
            // every word of both operands, and none where the unit takes them as they are
            let lifted = if lift == Lift::None { 0 } else { 2 * 4 * 24 };
            assert_eq!(count("fma.rn.bf16x2"), [0, lifted, 0]);
            let stores = if stored == Stored::Sums {
                [64, 0]
            } else {
                [0, 64]
            };
            assert_eq!(
                [count("st.global.f32")[2], count("st.global.b16")[2]],
                stores
            );
        }
    }
}

/// The bounds of the decisions if a unit adds the places of an instruction in two steps of eight, as an `sm_86` was found to. Each step
/// then cuts its eight terms and its result by at most the last place of the largest magnitude, two units each. That is 36 an instruction for
/// the 34 of a unit that takes sixteen at once. Every width that a launch takes holds with one slice, which is the least a bound has.
#[test]
fn two_steps_of_eight_keep_every_bound() {
    const STEPS: u32 = 2 * 2 * (8 + 1);
    let needs = |units: u32| f64::from(units) / (1. - f64::from(units) * 2f64.powi(-24));
    let mut closest = (0, f64::INFINITY);
    for columns in (NARROWEST..=WIDEST).step_by(2 * STAGE as usize) {
        let [.., part] = nano_bf16_words(matrix([64, columns]), 1).unwrap();
        let own = needs(STEPS * part / 16 + columns / part);
        let room = f64::from(2 * columns / 16 + 1) / own;
        assert!(room >= 1., "{columns} columns need {own}");
        if room < closest.1 {
            closest = (columns, room);
        }
    }
    assert_eq!(closest.0, 768);
    assert!((needs(96) - 96.000_55).abs() < 1e-5);
    for (columns, whole, quarters) in [(1536, 168, 153), (4096, 320, 299), (12_288, 384, 315)] {
        let [.., part] = nano_bf16_words(matrix([64, columns]), 1).unwrap();
        assert_eq!(STEPS * part / 16 + columns / part, whole);
        assert_eq!(STEPS * part / 16 + columns / 4 / part + 3, quarters);
    }
    // two instructions of a block and one rounding behind each block
    for (columns, units) in [(768, 96), (4096, 200)] {
        assert_eq!(2 * STEPS + columns / 32, units);
        assert!(needs(units) <= f64::from(2 * columns / 16 + 1));
    }
}

/// Several lanes and blocks may find a bad value of the same row at once: the word is set by an atomic alone.
#[test]
fn a_bad_value_is_told_by_an_atomic_alone() {
    for target in Target::ALL {
        let kernel = nano_bf16_rows(target).unwrap();
        let text = kernel.image.text();
        assert_eq!(text.matches("red.global.or.b32").count(), 1);
        let stores = text.lines().filter(|line| line.contains("st.global"));
        let others = stores.filter(|line| !line.contains("st.global.v2.b32"));
        assert_eq!(others.count(), 0);
        assert_eq!(text.matches("st.global.v2.b32").count(), 1);
    }
}

#[test]
fn a_weight_of_the_domain_is_below_its_limit() {
    let bytes = |values: &[f32]| -> Vec<u8> {
        let words = values.iter().map(|v| (v.to_bits() >> 16) as u16);
        words.flat_map(u16::to_le_bytes).collect()
    };
    let small = f32::from_bits(0x0001_0000);
    assert!(bf16_weights_fit(&bytes(&[
        0.0, -0.0, small, -small, 63.75, -63.75
    ])));
    for bad in [64.0, -64.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(!bf16_weights_fit(&bytes(&[1.0, bad])), "{bad}");
    }
    assert!(!bf16_weights_fit(&[0]));
}

mod columns;
mod experts;
mod tiles;

/// Hardware runs. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card;
