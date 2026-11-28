// =============================================================================
// File: rotary_imrope_device_tests.rs
// Description: The interleaved multi-section rotary (IMROPE) on the card: rows of three equal ids against RotaryPartial bit for bit, image rows against each stream's RotaryPartial and an f64 definition, and row isolation.
// Example: cargo test -p tenta-backend-amd --features amd --lib rotary_imrope -- --ignored --nocapture
// =============================================================================

//! **What `RotaryImrope` promises** (ADR-0065 slice S4a-2): it is `RotaryPartial` with each pair's
//! position read from its row's ids by the pair's section, so a row whose three ids are one
//! position `p` is `RotaryPartial`'s row at `p` bit for bit, and an image row's pair `j` is
//! `RotaryPartial`'s pair `j` at the id of `j`'s stream. The head layout is the Qwen 3.8
//! full-attention layer's ([`super::schedule`]'s `Gated256`): twenty-four query heads and four key
//! heads of 256, the leading 64 of each turned by the base `1e7`. Nothing here is a model.

use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, rotary_arguments, rotary_imrope_arguments};
use crate::memory::MemoryBuffer;
use tenta_schedule::imrope::{ImageRun, imrope_position_ids};

const HEAD: usize = 256;
const ROTATED: usize = 64;
const QUERY_HEADS: usize = 24;
const KEY_HEADS: usize = 4;
const BASE: f32 = 10_000_000.0;
const SECTIONS: [u32; 3] = [11, 11, 10];

/// A small deterministic generator.
struct Stir(u32);

impl Stir {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    }
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn table_of(ids: &[[u32; 3]]) -> Vec<u8> {
    ids.iter()
        .flat_map(|row| row.iter().copied().chain([0]))
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The stream pair `j` reads: 0 `t`, 1 `row`, 2 `column` (llama.cpp's IMROPE sector rule, every
/// pair of a rotated 64 covered by the sections 11, 11, 10).
fn stream(pair: usize) -> usize {
    let section = pair % 3;
    if pair < 3 * SECTIONS[section] as usize {
        section
    } else {
        0
    }
}

/// A device buffer holding `bytes`.
fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len() as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// `rows` rows of `heads` heads turned by `RotaryImrope` from `ids`, in place on a copy of
/// `values`.
fn imrope(runner: &mut DispatchRunner, values: &[f32], heads: usize, ids: &[[u32; 3]]) -> Vec<f32> {
    let turned = upload(runner, &bytes_of(values));
    let table = upload(runner, &table_of(ids));
    runner
        .submit(&[Dispatch {
            program: Program::RotaryImrope,
            barrier: true,
            workgroups: (ids.len() * heads) as u32,
            arguments: rotary_imrope_arguments(
                turned.va(),
                HEAD,
                ROTATED,
                heads,
                BASE,
                table.va(),
                SECTIONS,
            ),
        }])
        .expect("the program runs");
    turned.read_f32(0, values.len()).expect("read")
}

/// The same rows turned by `RotaryPartial`, row `r` at `first + r`.
fn partial(runner: &mut DispatchRunner, values: &[f32], heads: usize, first: usize) -> Vec<f32> {
    let rows = values.len() / (heads * HEAD);
    let turned = upload(runner, &bytes_of(values));
    runner
        .submit(&[Dispatch {
            program: Program::RotaryPartial,
            barrier: true,
            workgroups: (rows * heads) as u32,
            arguments: rotary_arguments(turned.va(), HEAD, ROTATED, heads, first, BASE),
        }])
        .expect("the program runs");
    turned.read_f32(0, values.len()).expect("read")
}

fn rows_of(stir: &mut Stir, rows: usize, heads: usize) -> Vec<f32> {
    (0..rows * heads * HEAD).map(|_| stir.unit()).collect()
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// **A row of three equal ids is `RotaryPartial`'s row, bit for bit**: forty rows of the query
/// heads and of the key heads, from positions 0 and 4,060 (past the ids the image test reaches).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_row_of_equal_ids_is_the_partial_rotarys_row() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(3);
    for heads in [QUERY_HEADS, KEY_HEADS] {
        for first in [0_usize, 4_060] {
            let rows = 40;
            let values = rows_of(&mut stir, rows, heads);
            let ids: Vec<[u32; 3]> = (0..rows).map(|row| [(first + row) as u32; 3]).collect();
            let image = imrope(&mut runner, &values, heads, &ids);
            let plain = partial(&mut runner, &values, heads, first);
            let wrong = differing(&image, &plain);
            println!(
                "rotary-imrope equal-ids heads={heads} first={first} differing={wrong}/{}",
                values.len()
            );
            assert_eq!(wrong, 0, "heads {heads} from {first}");
            assert!(differing(&image, &values) > 0, "the rows were turned");
        }
    }
}

/// The ids of a sequence of 4,000 text rows, a 5-wide, 3-high image run and six text rows after
/// it — the last 33 rows, from sequence index 3,988 — and that first index.
fn image_sequence() -> (Vec<[u32; 3]>, usize) {
    let run = ImageRun {
        first: 4_000,
        nx: 5,
        ny: 3,
    };
    let all = imrope_position_ids(&[run], 4_021).expect("an admitted run");
    let first = 3_988;
    let ids = all[first..]
        .iter()
        .map(|row| row.map(|id| u32::try_from(id).expect("non-negative")))
        .collect();
    (ids, first)
}

/// **Image rows turn each pair at its stream's id**: a run of fifteen rows at rotary position
/// 4,000 (`t` 4,000, `row` 4,000..=4,002, `column` 4,000..=4,004) between text rows, the text after
/// it at 4,005. Each row's pair `j` is held to `RotaryPartial`'s pair `j` of that row turned at the
/// id of `j`'s stream, bit for bit, and to the f64 definition within the bound below.
///
/// **The tolerance.** The program's angle is `p · base^(−2j/64)` in `f32`, then times `1/2π` into
/// turns and cut to the turn's fraction. The frequency's exponent is `(2j/64) · log2(1e7)`, at
/// most about 22.5, so a relative error of `2^-23` in the hardware's `log2` and in the product is
/// under `3e-6` absolute in the exponent and about `2e-6` relative in the frequency; the
/// frequency's `exp2`, the product with `p` and the product with `1/2π` add a few `1e-7` more. So
/// the angle — and the fraction of a turn, whose absolute error is the whole angle's — is within
/// `3e-6 · angle`, which `8e-6 · angle` bounds with room (`0.032` at `p = 4,005`, `j = 0`, where
/// the turns' rounding alone is `5e-4`). The hardware's sine and cosine add under `2e-5`. An output
/// is `x0·cos ∓ x1·sin`, so its error is under `(|x0| + |x1|) · (8e-6 · angle + 2e-5)` plus its own
/// rounding, `2e-7`. The definition holds the angle's arithmetic; the stream a pair reads is held
/// by the bit-exact comparison against `RotaryPartial` at that stream's id, because the ids of a
/// run differ by a few positions and a high pair's frequency (`1.6e-7` at `j = 31`) turns that into
/// less than any tolerance could see.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn image_rows_turn_each_pair_at_its_streams_id() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(17);
    let (ids, first) = image_sequence();
    assert_eq!(ids[11], [3_999; 3], "the text row before the run");
    assert_eq!(ids[12], [4_000, 4_000, 4_000], "the run's first row");
    assert_eq!(ids[18], [4_000, 4_001, 4_001], "row 1, column 1");
    assert_eq!(ids[26], [4_000, 4_002, 4_004], "the run's last row");
    assert_eq!(ids[27], [4_005; 3], "text after: p0 + max(5, 3)");
    let rows = ids.len();
    let mut worst = 0.0_f64;
    for heads in [QUERY_HEADS, KEY_HEADS] {
        let values = rows_of(&mut stir, rows, heads);
        let image = imrope(&mut runner, &values, heads, &ids);
        let row_values = heads * HEAD;
        let mut exact = 0;
        for (row, row_ids) in ids.iter().enumerate() {
            let alone = &values[row * row_values..(row + 1) * row_values];
            for (k, id) in row_ids.iter().enumerate() {
                let turned = partial(&mut runner, alone, heads, *id as usize);
                for head in 0..heads {
                    for pair in (0..ROTATED / 2).filter(|pair| stream(*pair) == k) {
                        for element in [pair, pair + ROTATED / 2] {
                            let at = head * HEAD + element;
                            assert_eq!(
                                image[row * row_values + at].to_bits(),
                                turned[at].to_bits(),
                                "heads {heads} row {row} (sequence {}) head {head} pair {pair}",
                                first + row
                            );
                            exact += 1;
                        }
                    }
                }
            }
            // the f64 definition, and everything past the rotated width untouched
            for head in 0..heads {
                let at = row * row_values + head * HEAD;
                for pair in 0..ROTATED / 2 {
                    let position = f64::from(row_ids[stream(pair)]);
                    let frequency = f64::from(BASE).powf(-2.0 * pair as f64 / ROTATED as f64);
                    let angle = position * frequency;
                    let (x0, x1) = (
                        f64::from(values[at + pair]),
                        f64::from(values[at + pair + ROTATED / 2]),
                    );
                    let want = [
                        x0 * angle.cos() - x1 * angle.sin(),
                        x0 * angle.sin() + x1 * angle.cos(),
                    ];
                    let bound = (x0.abs() + x1.abs()) * (8e-6 * angle + 2e-5) + 2e-7;
                    for (index, want) in want.into_iter().enumerate() {
                        let got = f64::from(image[at + pair + index * ROTATED / 2]);
                        let error = (got - want).abs();
                        worst = worst.max(error / bound);
                        assert!(
                            error <= bound,
                            "heads {heads} row {row} head {head} pair {pair}: {got} against {want} \
                             (error {error:e}, bound {bound:e})"
                        );
                    }
                }
                for element in ROTATED..HEAD {
                    assert_eq!(
                        image[at + element].to_bits(),
                        values[at + element].to_bits(),
                        "element {element} is past the rotated width"
                    );
                }
            }
        }
        assert_eq!(exact, rows * heads * ROTATED);
        println!("rotary-imrope image heads={heads} rows={rows} exact_pairs={exact}");
    }
    println!("rotary-imrope image worst_error_over_bound={worst:.4}");
}

/// **A row reads its own ids and nothing else**: each image-sequence row turned alone (its values
/// and its table entry as the dispatch's row zero) is the row of the whole dispatch bit for bit,
/// and changing every other row's ids changes none of its values.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_row_reads_its_own_ids_alone() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(29);
    let (ids, _) = image_sequence();
    let rows = ids.len();
    let heads = KEY_HEADS;
    let row_values = heads * HEAD;
    let values = rows_of(&mut stir, rows, heads);
    let whole = imrope(&mut runner, &values, heads, &ids);
    for row in 0..rows {
        let alone = imrope(
            &mut runner,
            &values[row * row_values..(row + 1) * row_values],
            heads,
            &ids[row..=row],
        );
        assert_eq!(
            differing(&alone, &whole[row * row_values..(row + 1) * row_values]),
            0,
            "row {row} alone"
        );
    }
    // every other row's ids moved: the run shifted by 300 positions and the text by 7
    let target = 20;
    let moved: Vec<[u32; 3]> = ids
        .iter()
        .enumerate()
        .map(|(row, id)| {
            if row == target {
                *id
            } else {
                id.map(|value| value + if row % 2 == 0 { 300 } else { 7 })
            }
        })
        .collect();
    let shifted = imrope(&mut runner, &values, heads, &moved);
    let span = target * row_values..(target + 1) * row_values;
    assert_eq!(
        differing(&shifted[span.clone()], &whole[span]),
        0,
        "row {target} read another row's ids"
    );
    assert!(
        differing(&shifted, &whole) > 0,
        "the other rows did move with their ids"
    );
    println!("rotary-imrope isolation rows={rows} heads={heads} ok");
}
