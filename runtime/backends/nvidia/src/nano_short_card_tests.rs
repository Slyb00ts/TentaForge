// =============================================================================
// File: nano_short_card_tests.rs
// Description: Compare four-word greedy records with complete Q8_0 scores on one GB10.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia exact_screen -- --ignored
// =============================================================================

use super::super::picks::{CardPicks, RECORD};
use super::*;
use crate::driver::Driver;
use crate::emitter::kernels::nano_product::coordinator_product;

fn set_row(matrix: &DeviceBuffer, id: usize, scale: u16, code: i8) {
    let mut row = vec![code.cast_unsigned(); STRIDE];
    for block in row.as_chunks_mut::<34>().0 {
        block[..2].copy_from_slice(&scale.to_le_bytes());
    }
    matrix
        .view(id * STRIDE, STRIDE)
        .unwrap()
        .write(&row)
        .unwrap();
}

/// Three rows in different reduction groups collide at the short score.
/// The leader must lose, even with one of the true winners suppressed.
/// A nonfinite scale and nonfinite readouts exercise the exact counts.
#[test]
#[ignore = "opens card 0, a GB10, and allocates a complete synthetic output matrix"]
fn exact_screen_matches_the_native_record_even_when_the_leader_loses() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(&card).unwrap();
    assert_eq!(target, Target::Sm121a);
    let matrix = card.alloc(ROWS * STRIDE).unwrap();
    matrix.fill(0).unwrap();
    set_row(&matrix, 1, 0x3c00, 16);
    set_row(&matrix, THREADS * 3, 0x3c00, 31);
    set_row(&matrix, ROWS - 1, 0x3c00, 31);
    set_row(&matrix, ROWS / 2, 0xbc00, 31);
    let (ptx, grid) = coordinator_product(
        target,
        8,
        WIDTH as u32,
        ROWS as u32,
        matrix.len() as u64,
        false,
    )
    .unwrap();
    let native = ModuleMap::new()
        .load(&card, &ptx.descriptor, &ptx.image)
        .unwrap();
    let hidden = card.alloc(MOST * WIDTH * 4).unwrap();
    for invalid in [false, true] {
        if invalid {
            set_row(&matrix, 8, 0x7e00, 1);
        }
        let screen = ShortPicks::bind((matrix.alias(0, matrix.len()).unwrap(), 8)).unwrap();
        let data = card.alloc(ROWS * 4 * MOST).unwrap();
        let mut picks = CardPicks::bind(card.alloc(ROWS * 4).unwrap(), data, Some(screen)).unwrap();
        for mask in [&[][..], &[0, 8, (THREADS * 3) as u32], &[]] {
            picks.suppress(mask).unwrap();
            for n in 1..=MOST {
                let readouts = hidden.view(0, n * WIDTH * 4).unwrap();
                let [records, scores] = picks.answers(true, n).unwrap();
                for special in [false, true] {
                    let mut values = Vec::with_capacity(n * WIDTH * 4);
                    for i in 0..n {
                        let x = if special {
                            [
                                f32::NAN,
                                f32::INFINITY,
                                f32::NEG_INFINITY,
                                f32::MAX,
                                f32::MIN_POSITIVE,
                                -0.,
                            ][i]
                        } else {
                            [1., 0., -1., 1e-14, -1e-10, 0.125][i]
                        };
                        values.extend_from_slice(&x.to_le_bytes().repeat(WIDTH));
                    }
                    readouts.write(&values).unwrap();
                    for i in 0..n {
                        let x = hidden.view(i * WIDTH * 4, WIDTH * 4).unwrap();
                        let y = scores.view(i * ROWS * 4, ROWS * 4).unwrap();
                        let args = [
                            Arg::Ptr(&matrix),
                            Arg::View(&x),
                            Arg::View(&y),
                            Arg::U32(WIDTH as u32),
                        ];
                        native.launch(&grid, &args, None).unwrap();
                    }
                    picks.queue(true, n).unwrap();
                    card.synchronize().unwrap();
                    let mut reference = vec![0; RECORD * n];
                    records.read(&mut reference).unwrap();
                    records.view(0, RECORD * n).unwrap().fill(0xa5).unwrap();
                    picks.queue_records(&readouts, n).unwrap();
                    card.synchronize().unwrap();
                    let mut result = vec![0; RECORD * n];
                    records.read(&mut result).unwrap();
                    assert_eq!(
                        result, reference,
                        "n={n} mask={mask:?} invalid={invalid} special={special}"
                    );
                    if !special {
                        let winner = if mask.is_empty() {
                            THREADS * 3
                        } else {
                            ROWS - 1
                        };
                        assert_eq!(result[..4], (winner as u32).to_le_bytes());
                    }
                }
            }
        }
    }
}
