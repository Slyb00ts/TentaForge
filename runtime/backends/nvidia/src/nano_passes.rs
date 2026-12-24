// =============================================================================
// File: nano_passes.rs
// Description: The passes that the prompt chunks of one or several Nano seats run in, each a block of rows side by side.
// Example: for pass in packed(&[0..700, 2000..2100], 2048) { for piece in &pass { rows_of(piece.chunk, &piece.rows); } }
// =============================================================================

//! A row's bits depend on its seat, its position and its token, never on the rows beside it. So a pass takes rows of as
//! many seats as it has room for, and a chunk goes on in the next pass where this one is full.

use crate::nano_attention::PICKS;
use std::ops::Range;

/// The most runs of a pass, the entries of the card's table of them.
const MOST_RUNS: usize = 32;

/// Consecutive rows of one chunk of a call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) chunk: usize,
    /// Which of the chunk's rows.
    pub(super) rows: Range<usize>,
}

/// The passes of at most `most` rows over the chunks of a call, each chunk the next positions of another seat. A chunk's
/// rows run in their order, one piece a pass, because a piece goes on where the one before it left the seat's state. The
/// rows of a pass select their keys or none does, because a block projects the index of all its rows. So the rows below the
/// selection run first.
pub(super) fn packed(chunks: &[Range<usize>], most: usize) -> Vec<Vec<Piece>> {
    let mut passes = Vec::new();
    for selects in [false, true] {
        let mut pass = Vec::new();
        let mut room = most.max(1);
        for (chunk, positions) in chunks.iter().enumerate() {
            let edge = PICKS.clamp(positions.start, positions.end);
            let side = if selects {
                edge..positions.end
            } else {
                positions.start..edge
            };
            let mut next = side.start;
            while next < side.end {
                let end = side.end.min(next + room);
                pass.push(Piece {
                    chunk,
                    rows: next - positions.start..end - positions.start,
                });
                (room, next) = (room - (end - next), end);
                if room == 0 || pass.len() == MOST_RUNS {
                    passes.push(std::mem::take(&mut pass));
                    room = most.max(1);
                }
            }
        }
        if !pass.is_empty() {
            passes.push(pass);
        }
    }
    passes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row of the call runs once, in the order of its chunk, and no pass passes a bound of the card: the block's rows,
    /// the table's runs, one run a seat, and no rows on both sides of the start of the selection.
    #[test]
    fn the_passes_of_several_seats_hold_every_row_once() {
        let calls: [&[(usize, usize)]; 7] = [
            &[(0, 39)],
            &[(0, 8192)],
            &[(1000, 3000), (0, 1), (2047, 2049)],
            &[(2048, 2100), (0, 39), (5000, 5100), (7, 9)],
            &[(0, 100); 32],
            &std::array::from_fn::<_, 40, _>(|seat| (seat, seat + 3)),
            &[(1024, 2048); 32],
        ];
        for call in calls {
            let chunks: Vec<_> = call.iter().map(|&(start, end)| start..end).collect();
            for most in [1, 64, 1024, 2048] {
                let passes = packed(&chunks, most);
                let mut next = vec![0; chunks.len()];
                for pass in &passes {
                    let rows: usize = pass.iter().map(|piece| piece.rows.len()).sum();
                    assert!((1..=most).contains(&rows) && pass.len() <= MOST_RUNS);
                    assert!(pass.is_sorted_by(|a, b| a.chunk < b.chunk));
                    let selects = |piece: &Piece| {
                        let first = chunks[piece.chunk].start;
                        let [start, end] =
                            [piece.rows.start, piece.rows.end - 1].map(|at| first + at >= PICKS);
                        assert_eq!(start, end);
                        start
                    };
                    assert!(pass.iter().all(|piece| selects(piece) == selects(&pass[0])));
                    for piece in pass {
                        assert_eq!(piece.rows.start, next[piece.chunk]);
                        next[piece.chunk] = piece.rows.end;
                    }
                }
                let whole: Vec<_> = chunks.iter().map(Range::len).collect();
                assert_eq!(next, whole, "{chunks:?} in passes of {most}");
            }
        }
    }

    /// Short prompts that arrive together share a pass, up to its rows. Chunks that select do not part those that do not.
    #[test]
    fn short_prompts_share_a_pass() {
        let of = |rows: usize| packed(&vec![0..rows; 32], 2048).len();
        assert_eq!([30, 64, 100, 1024].map(of), [1, 1, 2, 16]);
        let turns: Vec<_> = (0..32)
            .map(|seat| 4000 * (seat % 2)..4000 * (seat % 2) + 39)
            .collect();
        assert_eq!(packed(&turns, 2048).len(), 2);
    }
}
