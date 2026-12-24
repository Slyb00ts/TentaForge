// =============================================================================
// File: tests.rs
// Description: How a window of Nano's tower lies in its one buffer and is cut into slices.
// Example: cargo test -p tenta-backend-nvidia nano_vision
// =============================================================================

use super::*;

/// Nano's tower: 30 blocks of 16 heads over 2,048 channels, a branch of 6,144, 110 patches a side.
const NANO: NanoVisionShape = NanoVisionShape(NanoTowerShape {
    hidden: HIDDEN,
    heads: 16,
    wide: 6144,
    blocks: 30,
    patch: 588,
    padded: 768,
    side: 110,
    output: 3072,
    epsilon: 1e-5,
    theta: 10_000.0,
});

/// The most rows of a slice of a window of `patches`: between two attentions, and beside an `f32` matrix.
fn most(patches: usize) -> [usize; 2] {
    let room = NANO.window_bytes() - NanoVisionShape::kept(patches);
    [NANO.between(), NANO.beside()].map(|each| most_rows(room, each))
}

/// **What the host is told of the tower's region**: the most rows of one picture, which the interface bounds, and beside
/// them the room of a seat, which holds several.
///
/// **Mutation.** Answer the seat's room as a picture's rows: 16,384 pass the bound, and the server refused every start.
#[test]
fn one_pictures_rows_are_answered_and_a_seat_holds_several() {
    let frame = NANO.frame();
    assert_eq!(frame.most_rows, frame.rows_of([frame.max_side; 2]));
    assert_eq!(frame.most_rows, 3079);
    let most = tenta_device::plugin::repr::CROSS_REGION_IMAGE_MAX_POSITIONS;
    assert!(frame.most_rows <= most as usize);
    assert!(frame.seat_rows >= 5 * frame.most_rows);
    assert_eq!(IMAGE_BLOCKS, frame.most_rows.div_ceil(REGION_BLOCK_ROWS));
}

/// The slices hold every row once and in order, none past the room, and none is a remainder of a few rows.
///
/// **Mutation.** Cut a window at the room itself: 4,164 patches leave a slice of 68 rows.
#[test]
fn slices_hold_every_row_and_leave_no_remainder() {
    for patches in (4..=12_100).step_by(4) {
        for most in most(patches).into_iter().chain([SLICE]) {
            let own = slices([patches, most]);
            let mut next = 0;
            for &(first, count) in &own {
                assert!(first == next && first.is_multiple_of(WHOLE), "{patches}");
                assert!((1..=most).contains(&count), "{patches}");
                next += count;
            }
            assert_eq!(next, patches);
            let least = own.iter().map(|slice| slice.1).min();
            assert!(
                own.len() == 1 || least >= Some(SLICE / 4),
                "{patches}: {own:?}"
            );
        }
    }
}

/// The largest window's slices are what the buffer is sized for, and every other window's no smaller.
#[test]
fn a_windows_buffer_holds_its_slices() {
    let largest = most(12_100);
    assert!(largest[0] == SLICE && largest[1] >= 12_100 / CELL);
    for patches in (4..=12_100).step_by(4) {
        let own = most(patches);
        assert!(own[0] >= largest[0] && own[1] >= largest[1]);
    }
    assert_eq!(NANO.step_sizes()[0], NANO.window_bytes() as u64);
}
