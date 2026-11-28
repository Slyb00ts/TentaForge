// =============================================================================
// File: hybrid_images.rs
// Description: The image side of the CPU's Qwen3.5 hybrid (TF-P02-104 slice 4, ADR-0065, ABI 38): the IMROPE position ids of every row as the engine reads them, and the order in which `attach_tower` is refused; the substitution rule of a call's pads (one run a window, a run crossing calls by the consumed count) is the shared `tenta_schedule::image_rows`, the one the AMD plugin reads.
// Example: let ids = position_ids(seat.rope.runs(), index);
// =============================================================================

//! **The rules are shared.** A prompt call's pads are admitted against the seat's image cursor and
//! its tower seat's windows by [`tenta_schedule::image_rows::plan_call`] (the five rules, refused
//! `speech-rows-mismatch` by name) and a decode by [`tenta_schedule::image_rows::admit_step`]
//! (`speech-rows-unconsumed`); the IMROPE ids and the pair-to-section rule are
//! [`tenta_schedule::imrope`]'s. This module answers the ids in the engine's position type and the
//! pairing's admission.
//!
//! **IMROPE** (llama.cpp's interleaved M-RoPE of the `qwen35` language model, sections
//! `[11, 11, 10, 0]` over a rotary of 64): row `i` of a run whose grid is `nx × ny`, opening at
//! sequence index `s`, carries `t = p0`, `row = p0 + i / nx`, `col = p0 + i % nx`, with `p0 = s` plus
//! the shift of the runs before it; a text row carries its rotary position (its index plus the
//! shift of every run before it, `Σ (max(nx, ny) − nx·ny)`) in all three. A text row's three ids
//! are equal, so it turns exactly as the plain rotary turns its rotary position.

use tenta_schedule::imrope::{ImageRun, row_position_ids};

/// **The three position ids `[t, row, col]` of the row at sequence index `index`** of a seat
/// whose image runs are `runs` (admitted by `SeatRope::extended`, so every id is a non-negative
/// `i32`): [`row_position_ids`] in the engine's position type.
#[must_use]
pub(crate) fn position_ids(runs: &[ImageRun], index: usize) -> [usize; 3] {
    row_position_ids(runs, index).map_or([index; 3], |ids| {
        ids.map(|id| usize::try_from(id).unwrap_or(0))
    })
}

/// **What `attach_tower` reads of the two models** (ABI 38).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttachFacts {
    /// The second model is a vision tower.
    pub is_tower: bool,
    /// The first model is a qwen35 hybrid with an image placeholder in its vocabulary.
    pub text_takes_images: bool,
    /// The tower's row width and the text model's hidden width.
    pub row_width: usize,
    pub hidden: usize,
    /// Seats of the tower and of the text model.
    pub tower_seats: usize,
    pub text_seats: usize,
    /// The text model already reads this very tower.
    pub attached_to_this_tower: bool,
    /// A text seat holds positions or is out stepping, a tower seat holds rows or is out encoding,
    /// or the tower is attached to another text model.
    pub busy: bool,
}

/// **Admits a pairing** in the amendment's order (ADR-0013 amendment of 2026-11-01 §3):
/// `tower-not-a-tower`, `text-without-images`, `tower-mismatch`, `tower-seats`, then `attach-busy`
/// (only on empty seats, a pairing that already stands included, as the conformance check holds
/// it); on empty seats the same pairing is answered again. Answers whether the pairing is new.
///
/// # Errors
/// The first refusal that holds, by name.
pub(crate) fn admit_attachment(facts: &AttachFacts) -> Result<bool, String> {
    if !facts.is_tower {
        return Err("tower-not-a-tower: the second model is not a vision tower".to_owned());
    }
    if !facts.text_takes_images {
        return Err(
            "text-without-images: the first model is not a qwen35-hybrid whose vocabulary holds \
             the image placeholder"
                .to_owned(),
        );
    }
    if facts.row_width != facts.hidden {
        return Err(format!(
            "tower-mismatch: the tower's rows are {} f32 values wide and the text model's hidden \
             width is {}",
            facts.row_width, facts.hidden
        ));
    }
    if facts.tower_seats < facts.text_seats {
        return Err(format!(
            "tower-seats: the tower holds {} seats and the text model {}",
            facts.tower_seats, facts.text_seats
        ));
    }
    if facts.busy {
        return Err(
            "attach-busy: a text seat holds positions, a tower seat holds a region, a seat is in \
             use, or the tower is attached to another text model"
                .to_owned(),
        );
    }
    Ok(!facts.attached_to_this_tower)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_schedule::imrope::{IMROPE_SECTIONS, SeatRope, imrope_position_ids, imrope_stream};

    /// **The position ids are the shared schedule crate's, row for row**, on runs of every shape:
    /// wide, tall, square, single-row and single-column grids, back to back with one token between
    /// them and far apart, and the text before, between and after.
    ///
    /// **Mutation caught:** `row` and `col` swapped, a run's `p0` taken without the shift of the
    /// runs before it, a text row after a run turning at its sequence index.
    #[test]
    fn position_ids_are_the_schedules_row_for_row() {
        let runs = [
            ImageRun {
                first: 3,
                nx: 4,
                ny: 3,
            },
            ImageRun {
                first: 16,
                nx: 2,
                ny: 5,
            },
            ImageRun {
                first: 27,
                nx: 1,
                ny: 6,
            },
            ImageRun {
                first: 40,
                nx: 7,
                ny: 1,
            },
            ImageRun {
                first: 48,
                nx: 3,
                ny: 3,
            },
        ];
        let rope = SeatRope::default().extended(&runs, 0).expect("admitted");
        let shared = imrope_position_ids(rope.runs(), 80).expect("in range");
        for (index, want) in shared.iter().enumerate() {
            let want = want.map(|id| usize::try_from(id).expect("non-negative"));
            assert_eq!(position_ids(rope.runs(), index), want, "row {index}");
        }
        // hand-checked: the 4 x 3 run at 3 (shift -8) and the text right after it
        assert_eq!(position_ids(rope.runs(), 3), [3, 3, 3]);
        assert_eq!(position_ids(rope.runs(), 9), [3, 4, 5]);
        assert_eq!(position_ids(rope.runs(), 15), [7, 7, 7]);
        assert_eq!(position_ids(&[], 9), [9; 3], "a plain seat");
        assert_eq!(
            position_ids(rope.runs(), 100)[0] as i64,
            100 + i64::from(rope.delta())
        );
    }

    /// **The pair-to-stream rule covers a rotary of 64 with the sections 11, 11, 10**: pairs
    /// `0, 3, 6, …` turn at `t`, `1, 4, …` at `row`, `2, 5, …, 29` at `col`, and the rest at `t`.
    #[test]
    fn the_sections_place_every_pair_of_a_64_rotary() {
        assert_eq!(IMROPE_SECTIONS, [11, 11, 10]);
        let streams: Vec<usize> = (0..32).map(imrope_stream).collect();
        assert_eq!(streams.iter().filter(|s| **s == 0).count(), 11);
        assert_eq!(streams.iter().filter(|s| **s == 1).count(), 11);
        assert_eq!(streams.iter().filter(|s| **s == 2).count(), 10);
        assert_eq!(&streams[..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(streams[29], 2);
        assert_eq!(streams[30], 0);
        assert_eq!(streams[31], 1);
        assert_eq!(imrope_stream(32), 0, "past the col section: t");
    }

    /// **Every attach refusal by name, in order**; a standing pairing is answered again on empty
    /// seats and refused while busy.
    #[test]
    fn every_attach_refusal_is_named_in_order() {
        let good = AttachFacts {
            is_tower: true,
            text_takes_images: true,
            row_width: 256,
            hidden: 256,
            tower_seats: 3,
            text_seats: 3,
            attached_to_this_tower: false,
            busy: false,
        };
        assert_eq!(admit_attachment(&good), Ok(true));
        let named = |facts: AttachFacts| -> String {
            admit_attachment(&facts)
                .expect_err("refused")
                .split(':')
                .next()
                .unwrap_or_default()
                .to_owned()
        };
        assert_eq!(
            named(AttachFacts {
                is_tower: false,
                text_takes_images: false,
                ..good
            }),
            "tower-not-a-tower"
        );
        assert_eq!(
            named(AttachFacts {
                text_takes_images: false,
                row_width: 1,
                ..good
            }),
            "text-without-images"
        );
        assert_eq!(
            named(AttachFacts {
                row_width: 1,
                tower_seats: 1,
                ..good
            }),
            "tower-mismatch"
        );
        assert_eq!(
            named(AttachFacts {
                tower_seats: 1,
                busy: true,
                ..good
            }),
            "tower-seats"
        );
        assert_eq!(named(AttachFacts { busy: true, ..good }), "attach-busy");
        assert_eq!(
            admit_attachment(&AttachFacts {
                attached_to_this_tower: true,
                ..good
            }),
            Ok(false)
        );
        assert_eq!(
            named(AttachFacts {
                busy: true,
                attached_to_this_tower: true,
                ..good
            }),
            "attach-busy"
        );
    }
}
