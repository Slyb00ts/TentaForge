// =============================================================================
// File: nano/ring.rs
// Description: What rows that are not a seat's yet lie over in the full ring of NemoChonk Nano's prediction head, and its return.
// Example: covered.goes_on(ring.as_bytes_mut(), taken, rows);
// =============================================================================

//! The head sees the last [`LIMIT`] rows of its seat, and its ring holds no more. So the row a draft lays for a token it proposed
//! lies over one that who asks next still sees, unless the target keeps the token. **Who asks sees the rows of the text alone**:
//! what such a row lies over is kept here, and goes back before the head reads on.

use crate::nano_price::{LIMIT, RECORD};

/// The records of a ring that rows not known to be the seat's lie over: of the `first` of them and those behind it.
#[derive(Default)]
pub(super) struct Covered {
    first: usize,
    records: Vec<u8>,
}

impl Covered {
    /// **The head goes on in `ring` behind the `taken` rows that are the seat's**, and writes at most `rows` more. Gives back what
    /// the rows from there on lay over, and keeps what the next will.
    pub(super) fn goes_on(&mut self, ring: &mut [u8], taken: usize, rows: usize) {
        let place = |row: usize| row % LIMIT * RECORD;
        let kept = self
            .records
            .as_chunks::<RECORD>()
            .0
            .iter()
            .zip(self.first..);
        for (own, row) in kept.filter(|own| own.1 >= taken) {
            ring[place(row)..][..RECORD].copy_from_slice(own);
        }
        // before the ring is full its next places hold no row
        self.first = taken.max(LIMIT);
        self.records.clear();
        for row in self.first..taken + rows {
            self.records
                .extend_from_slice(&ring[place(row)..][..RECORD]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rounds of a seat past the end of its ring: each lays the rows the target kept and asks behind them, and then lays rows of a
    /// draft; now and then the host keeps fewer rows than were laid.
    ///
    /// **Mutation:** give nothing back, or only what a draft's own rows lay over: a row that asks sees one that is not the text's.
    #[test]
    fn who_asks_sees_the_rows_of_the_text_alone() {
        let mut ring = vec![0; LIMIT * RECORD];
        let mut covered = Covered::default();
        let word = |row: usize, own: bool| (2 * row as u32 + u32::from(own)).to_le_bytes();
        let place = |row: usize| row % LIMIT * RECORD;
        let mut taken = 0;
        for round in 0..1_400 {
            let (rows, wants) = (1 + round % 4, 1 + round % 5);
            covered.goes_on(&mut ring, taken, rows + wants - 1);
            for row in taken..taken + rows {
                ring[place(row)..][..4].copy_from_slice(&word(row, true));
            }
            let asks = taken + rows;
            for row in asks.saturating_sub(LIMIT)..asks {
                assert_eq!(ring[place(row)..][..4], word(row, true), "{round}: {row}");
            }
            for row in asks..asks + wants - 1 {
                ring[place(row)..][..4].copy_from_slice(&word(row, false));
            }
            taken = asks - usize::from(round % 7 == 3).min(rows - 1);
        }
        assert!(taken > LIMIT + LIMIT / 2);
    }
}
