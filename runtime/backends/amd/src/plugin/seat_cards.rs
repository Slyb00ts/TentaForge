// =============================================================================
// File: seat_cards.rs
// Description: The order a whole-seat park and restore run in across every card of a model whose
//              seats cannot rewind (ADR-0055): every card asked and staged before any card copies,
//              a park that reads only and so is a miss wherever it fails, and a restore whose
//              failure after the first card moved fences the model.
//              Also the image runs a seat holds (ADR-0065 slice S4a-1): asked of every card before
//              any card stores them, so the cards of one model never turn a row differently; and a
//              prompt call's image rows (ABI 38), staged the same on every rank or on none.
// Example: match park_across(&mut cards, seat, 1_337, handle) { Across::Done(()) => .. }
// =============================================================================

//! **Why this is not [`super::snapshot_cards`].** A snapshot is shared and on a chunk grid; a
//! parked seat is one request's whole region at any position, held while it waits for blocks. The
//! two orders differ where it matters: capturing a seat moves nothing on the card, so a park that
//! fails on any card is a miss with every staged buffer given back, while a restore maps blocks and
//! writes state, so a later card failing — or giving the seat other blocks than the first — leaves
//! the cards no longer one state, and fences.

use std::io;

use tenta_schedule::imrope::{ImageRun, SeatRope};

use crate::kernels::chunk::Seat;
use crate::kernels::schedule::ScheduleEngine;

use super::snapshot_cards::Across;

/// **What one card answers to the whole-seat park words.**
pub(crate) trait SeatCard {
    fn admit_parked_seat(&self, seat: Seat, positions: usize, handle: u64) -> io::Result<bool>;
    fn stage_parked_seat(&mut self, positions: usize) -> io::Result<()>;
    fn unstage_parked_seat(&mut self);
    fn capture_seat(&mut self, seat: Seat, positions: usize, handle: u64) -> io::Result<()>;
    fn admit_restore_seat(&self, seat: Seat, handle: u64) -> io::Result<Option<usize>>;
    fn restore_seat(&mut self, seat: Seat, handle: u64) -> io::Result<(usize, Vec<u32>)>;
    fn truncate_sequence(&mut self, seat: Seat, positions: usize) -> io::Result<usize>;
    fn drop_parked_seat(&mut self, handle: u64) -> bool;
}

impl SeatCard for ScheduleEngine {
    fn admit_parked_seat(&self, seat: Seat, positions: usize, handle: u64) -> io::Result<bool> {
        Self::admit_parked_seat(self, seat, positions, handle)
    }
    fn stage_parked_seat(&mut self, positions: usize) -> io::Result<()> {
        Self::stage_parked_seat(self, positions)
    }
    fn unstage_parked_seat(&mut self) {
        Self::unstage_parked_seat(self);
    }
    fn capture_seat(&mut self, seat: Seat, positions: usize, handle: u64) -> io::Result<()> {
        Self::capture_seat(self, seat, positions, handle)
    }
    fn admit_restore_seat(&self, seat: Seat, handle: u64) -> io::Result<Option<usize>> {
        Self::admit_restore_seat(self, seat, handle)
    }
    fn restore_seat(&mut self, seat: Seat, handle: u64) -> io::Result<(usize, Vec<u32>)> {
        Self::restore_seat(self, seat, handle)
    }
    fn truncate_sequence(&mut self, seat: Seat, positions: usize) -> io::Result<usize> {
        Self::truncate_sequence(self, seat, positions)
    }
    fn drop_parked_seat(&mut self, handle: u64) -> bool {
        Self::drop_parked_seat(self, handle)
    }
}

/// **Parks `seat` at `positions` under `handle` on every card**: every card admits it and stages
/// its host memory before any card copies, then each card copies its own share. A capture reads
/// the seat and moves nothing, so a failure anywhere is a miss: every card's copy and staged memory
/// is given back.
pub(crate) fn park_across(
    cards: &mut [&mut dyn SeatCard],
    seat: Seat,
    positions: usize,
    handle: u64,
) -> Across<()> {
    if cards.is_empty()
        || !cards.iter().all(|card| {
            card.admit_parked_seat(seat, positions, handle)
                .is_ok_and(|ok| ok)
        })
    {
        return Across::Miss;
    }
    if cards
        .iter_mut()
        .any(|card| card.stage_parked_seat(positions).is_err())
    {
        for card in cards.iter_mut() {
            card.unstage_parked_seat();
        }
        return Across::Miss;
    }
    for index in 0..cards.len() {
        let captured = cards
            .get_mut(index)
            .map_or(Ok(()), |card| card.capture_seat(seat, positions, handle));
        if captured.is_err() {
            for card in cards.iter_mut() {
                card.drop_parked_seat(handle);
                card.unstage_parked_seat();
            }
            return Across::Miss;
        }
    }
    Across::Done(())
}

/// **Restores `handle`'s parked seat into the empty `seat` on every card**: every card holds the
/// copy at one position and an empty seat before any card moves; then each card maps the seat's
/// blocks and copies its share in. A first card that fails gives the seat back to nothing; a later
/// one — or one handed other blocks than the first — fences.
pub(crate) fn unpark_across(
    cards: &mut [&mut dyn SeatCard],
    seat: Seat,
    handle: u64,
) -> Across<usize> {
    let mut positions: Option<usize> = None;
    for card in cards.iter() {
        match card.admit_restore_seat(seat, handle) {
            Ok(Some(at)) if positions.is_none_or(|first| first == at) => positions = Some(at),
            Ok(_) => return Across::Miss,
            Err(_) => return Across::SeatHeld,
        }
    }
    let Some(positions) = positions else {
        return Across::Miss;
    };
    let mut first: Option<Vec<u32>> = None;
    for (index, card) in cards.iter_mut().enumerate() {
        match (index, card.restore_seat(seat, handle)) {
            (0, Ok((_, blocks))) => first = Some(blocks),
            (_, Ok((_, blocks))) if first.as_ref() == Some(&blocks) => {}
            (_, Ok(_)) => {
                return Across::Fenced(format!("card {index} restored other blocks than card 0"));
            }
            (0, Err(error)) => {
                let _cut = card.truncate_sequence(seat, 0);
                return Across::Refused(error);
            }
            (_, Err(error)) => return Across::Fenced(format!("card {index}: {error}")),
        }
    }
    Across::Done(positions)
}

/// **What one card answers about a seat's image runs** (ADR-0065 slice S4a-1).
pub(crate) trait ImageRunCard {
    /// The seat's runs as they would stand with `runs` appended; nothing moves.
    fn admit_image_runs(&self, seat: Seat, runs: &[ImageRun]) -> io::Result<SeatRope>;
    /// Stores a rope this card admitted.
    fn install_seat_rope(&mut self, seat: Seat, rope: SeatRope);
    /// The seat's runs and their shift.
    fn seat_rope(&self, seat: Seat) -> SeatRope;
}

impl ImageRunCard for ScheduleEngine {
    fn admit_image_runs(&self, seat: Seat, runs: &[ImageRun]) -> io::Result<SeatRope> {
        Self::admit_image_runs(self, seat, runs)
    }
    fn install_seat_rope(&mut self, seat: Seat, rope: SeatRope) {
        Self::install_seat_rope(self, seat, rope);
    }
    fn seat_rope(&self, seat: Seat) -> SeatRope {
        Self::seat_rope(self, seat)
    }
}

/// **Appends `runs` to `seat`'s image runs on every card**: every card admits them before any
/// stores, and every card stores the rope it admitted — one rope, since the cards of one model
/// hold one folded figure per seat. A refusal on any card has no effect on any.
pub(crate) fn set_image_runs_across(
    cards: &mut [&mut dyn ImageRunCard],
    seat: Seat,
    runs: &[ImageRun],
) -> io::Result<()> {
    let mut ropes = Vec::with_capacity(cards.len());
    for card in cards.iter() {
        ropes.push(card.admit_image_runs(seat, runs)?);
    }
    if ropes.windows(2).any(|pair| pair.first() != pair.last()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the cards of one model admitted different image runs for one seat",
        ));
    }
    for (card, rope) in cards.iter_mut().zip(ropes) {
        card.install_seat_rope(seat, rope);
    }
    Ok(())
}

/// **Whether any card's `seat` holds an image run or a shift**: such a seat's prefix is never
/// published (its key names the image's placeholder tokens, not the image).
pub(crate) fn holds_image_runs(cards: &[&dyn ImageRunCard], seat: Seat) -> bool {
    cards.iter().any(|card| {
        let rope = card.seat_rope(seat);
        !rope.is_plain() || rope.delta() != 0
    })
}

/// **One stretch of a prompt call's image rows**: the seat, the sequence index of its first row and
/// the half rows (row-major, the model's hidden width each) its pads take.
pub(crate) type ImageStretch<'a> = (Seat, usize, &'a [u16]);

/// **A seat's image runs and fold before a prompt call moved them**: what a failed call puts back.
pub(crate) type SavedRope = (Seat, SeatRope, usize);

/// **What one card answers about a prompt call's image rows** (ABI 38 `attach_tower`): its staging
/// of the call's rows, the staging's end, and the fold a failed call is judged by.
pub(crate) trait ImageRowCard: ImageRunCard {
    /// Stages the call's rows on this card; a refusal stages nothing.
    fn stage_image_rows(&mut self, stretches: &[ImageStretch<'_>]) -> io::Result<()>;
    /// Ends the call's rows on this card.
    fn clear_image_rows(&mut self);
    /// The positions `seat`'s state has folded on this card.
    fn folded_positions(&self, seat: Seat) -> usize;
}

impl ImageRowCard for ScheduleEngine {
    fn stage_image_rows(&mut self, stretches: &[ImageStretch<'_>]) -> io::Result<()> {
        Self::stage_image_rows(self, stretches)
    }
    fn clear_image_rows(&mut self) {
        Self::clear_image_rows(self);
    }
    fn folded_positions(&self, seat: Seat) -> usize {
        Self::folded_positions(self, seat)
    }
}

/// **Stages one prompt call's image rows on every card of a model** (ABI 38): the same stretches
/// on each — one card's, or every rank of an in-process tensor group, each of which embeds the whole
/// pass into its own replicated residual and so must copy the same rows over its own lookup. A
/// refusal on any card clears every card, so a refused call stages nothing anywhere.
pub(crate) fn stage_image_rows_across(
    cards: &mut [&mut dyn ImageRowCard],
    stretches: &[ImageStretch<'_>],
) -> io::Result<()> {
    for index in 0..cards.len() {
        let staged = cards
            .get_mut(index)
            .map_or(Ok(()), |card| card.stage_image_rows(stretches));
        if let Err(error) = staged {
            for card in cards.iter_mut() {
                card.clear_image_rows();
            }
            return Err(error);
        }
    }
    Ok(())
}

/// **Ends one prompt call's image rows on every card**; after a failure (`failed`) every card whose
/// fold of a seat in `saved` did not move gets that seat's runs back, so a refused call leaves every
/// rank's runs as they were (the cards of one model hold one rope a seat).
pub(crate) fn unstage_image_rows_across(
    cards: &mut [&mut dyn ImageRowCard],
    saved: &[SavedRope],
    failed: bool,
) {
    for card in cards.iter_mut() {
        card.clear_image_rows();
        if failed {
            for (seat, rope, folded) in saved {
                if card.folded_positions(*seat) == *folded {
                    card.install_seat_rope(*seat, rope.clone());
                }
            }
        }
    }
}

/// **Forgets `handle`'s parked seat on every card**; `true` when any card held it.
pub(crate) fn drop_parked_across(cards: &mut [&mut dyn SeatCard], handle: u64) -> bool {
    cards
        .iter_mut()
        .map(|card| card.drop_parked_seat(handle))
        .fold(false, |held, dropped| held | dropped)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// A card that logs what moved and fails where it is told to.
    #[derive(Debug, Default)]
    struct Scripted {
        moved: Vec<&'static str>,
        refuse_admit: bool,
        refuse_stage: bool,
        fail_capture: bool,
        held_seat: bool,
        parked: Option<usize>,
        staged: bool,
        fail_restore: bool,
        blocks: Vec<u32>,
    }

    impl SeatCard for Scripted {
        fn admit_parked_seat(&self, _: Seat, _: usize, _: u64) -> io::Result<bool> {
            Ok(!self.refuse_admit)
        }
        fn stage_parked_seat(&mut self, _: usize) -> io::Result<()> {
            if self.refuse_stage {
                return Err(io::Error::from(io::ErrorKind::OutOfMemory));
            }
            self.staged = true;
            Ok(())
        }
        fn unstage_parked_seat(&mut self) {
            self.staged = false;
        }
        fn capture_seat(&mut self, _: Seat, positions: usize, _: u64) -> io::Result<()> {
            if self.fail_capture || !self.staged {
                return Err(io::Error::other("capture"));
            }
            self.staged = false;
            self.parked = Some(positions);
            self.moved.push("capture");
            Ok(())
        }
        fn admit_restore_seat(&self, _: Seat, _: u64) -> io::Result<Option<usize>> {
            if self.held_seat {
                return Err(io::Error::other("held"));
            }
            Ok(self.parked)
        }
        fn restore_seat(&mut self, _: Seat, _: u64) -> io::Result<(usize, Vec<u32>)> {
            if self.fail_restore {
                return Err(io::Error::other("restore"));
            }
            self.moved.push("restore");
            Ok((self.parked.unwrap(), self.blocks.clone()))
        }
        fn truncate_sequence(&mut self, _: Seat, _: usize) -> io::Result<usize> {
            self.moved.push("truncate");
            Ok(0)
        }
        fn drop_parked_seat(&mut self, _: u64) -> bool {
            self.parked.take().is_some()
        }
    }

    fn seat() -> Seat {
        Seat::admitted(1)
    }

    /// A card's image runs: a plain rope, or the refusal it is told to answer.
    #[derive(Debug, Default)]
    struct Roped {
        rope: SeatRope,
        folded: usize,
        refuse: bool,
    }

    impl ImageRunCard for Roped {
        fn admit_image_runs(&self, _: Seat, runs: &[ImageRun]) -> io::Result<SeatRope> {
            if self.refuse {
                return Err(io::Error::other("refused"));
            }
            self.rope
                .extended(runs, self.folded)
                .map_err(|refusal| io::Error::new(io::ErrorKind::InvalidInput, refusal))
        }
        fn install_seat_rope(&mut self, _: Seat, rope: SeatRope) {
            self.rope = rope;
        }
        fn seat_rope(&self, _: Seat) -> SeatRope {
            self.rope.clone()
        }
    }

    const IMAGE: ImageRun = ImageRun {
        first: 10,
        nx: 4,
        ny: 3,
    };

    /// **Image runs are asked of every card before any stores them**, so a refusal on a later card
    /// leaves the first as it was; once stored, the seat holds runs and its prefix is a miss.
    ///
    /// **Mutation.** Store inside the admission loop, or answer `holds_image_runs` from the first
    /// card alone: a card turns differently from another, or a seat with runs publishes.
    #[test]
    fn image_runs_are_admitted_on_every_card_before_any_stores_them() {
        let (mut a, mut b) = (Roped::default(), Roped::default());
        b.refuse = true;
        assert!(set_image_runs_across(&mut [&mut a, &mut b], seat(), &[IMAGE]).is_err());
        assert!(
            a.rope.is_plain(),
            "the first card stored runs another refused"
        );
        assert!(!holds_image_runs(&[&a, &b], seat()));
        let (mut a, mut b) = (Roped::default(), Roped::default());
        b.folded = 11;
        assert!(
            set_image_runs_across(&mut [&mut a, &mut b], seat(), &[IMAGE]).is_err(),
            "a run below what a card folded"
        );
        assert!(a.rope.is_plain());
        let (mut a, mut b) = (Roped::default(), Roped::default());
        set_image_runs_across(&mut [&mut a, &mut b], seat(), &[IMAGE]).unwrap();
        assert_eq!((a.rope.delta(), b.rope.delta()), (-8, -8));
        assert!(holds_image_runs(&[&a, &b], seat()));
        // one card holding a run is enough for a miss
        let plain = Roped::default();
        assert!(holds_image_runs(&[&plain, &b], seat()));
        // and a run of no shift still holds the image's rows
        let mut square = Roped::default();
        let mut cards: [&mut dyn ImageRunCard; 1] = [&mut square];
        set_image_runs_across(
            &mut cards,
            seat(),
            &[ImageRun {
                first: 0,
                nx: 1,
                ny: 1,
            }],
        )
        .unwrap();
        assert_eq!(square.rope.delta(), 0);
        assert!(holds_image_runs(&[&square], seat()));
    }

    /// A card's staged image rows: the stretches it holds, as `(seat, first, rows)` owned.
    #[derive(Debug, Default)]
    struct Fed {
        roped: Roped,
        staged: Vec<(usize, usize, Vec<u16>)>,
        refuse_stage: bool,
    }

    impl ImageRunCard for Fed {
        fn admit_image_runs(&self, seat: Seat, runs: &[ImageRun]) -> io::Result<SeatRope> {
            self.roped.admit_image_runs(seat, runs)
        }
        fn install_seat_rope(&mut self, seat: Seat, rope: SeatRope) {
            self.roped.install_seat_rope(seat, rope);
        }
        fn seat_rope(&self, seat: Seat) -> SeatRope {
            self.roped.seat_rope(seat)
        }
    }

    impl ImageRowCard for Fed {
        fn stage_image_rows(&mut self, stretches: &[ImageStretch<'_>]) -> io::Result<()> {
            self.staged.clear();
            if self.refuse_stage {
                return Err(io::Error::from(io::ErrorKind::OutOfMemory));
            }
            self.staged = stretches
                .iter()
                .map(|(seat, first, rows)| (seat.index(), *first, rows.to_vec()))
                .collect();
            Ok(())
        }
        fn clear_image_rows(&mut self) {
            self.staged.clear();
        }
        fn folded_positions(&self, _: Seat) -> usize {
            self.roped.folded
        }
    }

    /// **Every rank of a group stages the same image rows, or none does** (ABI 38 on a tensor
    /// group): the call's stretches reach every card unchanged (each rank embeds the whole pass, so
    /// each copies the same rows over its own lookup); a refusal on the last rank clears the ranks
    /// before it; the end of a call clears every rank, and a failed call gives every rank whose fold
    /// did not move its runs back, a rank whose fold moved keeping them.
    ///
    /// **Mutation.** Stage rank zero alone, leave the earlier ranks staged after a refusal, or put
    /// the runs back on rank zero alone: this fails.
    #[test]
    fn every_rank_stages_the_same_image_rows_or_none_does() {
        let rows: Vec<u16> = (0..8).collect();
        let other: Vec<u16> = (100..104).collect();
        let stretches: [ImageStretch<'_>; 2] =
            [(seat(), 10, &rows[..]), (Seat::admitted(2), 40, &other[..])];
        let want = vec![(1, 10, rows.clone()), (2, 40, other.clone())];
        let mut ranks: Vec<Fed> = (0..3).map(|_| Fed::default()).collect();
        {
            let mut cards: Vec<&mut dyn ImageRowCard> = ranks
                .iter_mut()
                .map(|card| card as &mut dyn ImageRowCard)
                .collect();
            stage_image_rows_across(&mut cards, &stretches).unwrap();
        }
        for (rank, card) in ranks.iter().enumerate() {
            assert_eq!(card.staged, want, "rank {rank} stages the call's rows");
        }
        // a refusal on the last rank: nothing stays staged anywhere
        ranks[2].refuse_stage = true;
        {
            let mut cards: Vec<&mut dyn ImageRowCard> = ranks
                .iter_mut()
                .map(|card| card as &mut dyn ImageRowCard)
                .collect();
            assert!(stage_image_rows_across(&mut cards, &stretches).is_err());
        }
        assert!(ranks.iter().all(|card| card.staged.is_empty()));
        ranks[2].refuse_stage = false;

        // a call's runs set on every rank, then the call fails: every rank whose fold did not move
        // gets the plain rope back; a rank whose fold moved keeps the runs it ran with
        {
            let mut cards: Vec<&mut dyn ImageRunCard> = ranks
                .iter_mut()
                .map(|card| card as &mut dyn ImageRunCard)
                .collect();
            set_image_runs_across(&mut cards, seat(), &[IMAGE]).unwrap();
        }
        assert!(ranks.iter().all(|card| !card.roped.rope.is_plain()));
        ranks[1].roped.folded = 30;
        let saved: [SavedRope; 1] = [(seat(), SeatRope::default(), 0)];
        {
            let mut cards: Vec<&mut dyn ImageRowCard> = ranks
                .iter_mut()
                .map(|card| card as &mut dyn ImageRowCard)
                .collect();
            stage_image_rows_across(&mut cards, &stretches).unwrap();
            unstage_image_rows_across(&mut cards, &saved, true);
        }
        assert!(ranks.iter().all(|card| card.staged.is_empty()));
        assert!(ranks[0].roped.rope.is_plain() && ranks[2].roped.rope.is_plain());
        assert!(
            !ranks[1].roped.rope.is_plain(),
            "a rank that folded keeps its runs"
        );
        // a call that succeeded keeps every rank's runs
        let mut ranks: Vec<Fed> = (0..3).map(|_| Fed::default()).collect();
        {
            let mut cards: Vec<&mut dyn ImageRunCard> = ranks
                .iter_mut()
                .map(|card| card as &mut dyn ImageRunCard)
                .collect();
            set_image_runs_across(&mut cards, seat(), &[IMAGE]).unwrap();
        }
        {
            let mut cards: Vec<&mut dyn ImageRowCard> = ranks
                .iter_mut()
                .map(|card| card as &mut dyn ImageRowCard)
                .collect();
            unstage_image_rows_across(&mut cards, &saved, false);
        }
        assert!(ranks.iter().all(|card| !card.roped.rope.is_plain()));
    }

    /// **A park asks and stages every card before any copies, and a failure anywhere is a miss
    /// with nothing kept**: a refused admission, a refused allocation on the second card, a failed
    /// copy on the second card.
    ///
    /// **Mutation.** Stage inside the copy loop, or keep the first card's copy when a later one
    /// fails: a card copies or keeps a seat and this fails.
    #[test]
    fn a_park_that_fails_anywhere_keeps_nothing() {
        let (mut a, mut b) = (Scripted::default(), Scripted::default());
        b.refuse_admit = true;
        assert!(matches!(
            park_across(&mut [&mut a, &mut b], seat(), 100, 7),
            Across::Miss
        ));
        assert!(a.moved.is_empty() && !a.staged);
        let (mut a, mut b) = (Scripted::default(), Scripted::default());
        b.refuse_stage = true;
        assert!(matches!(
            park_across(&mut [&mut a, &mut b], seat(), 100, 7),
            Across::Miss
        ));
        assert!(a.moved.is_empty(), "a card copied before every card staged");
        assert!(!a.staged, "the first card's staged memory was kept");
        let (mut a, mut b) = (Scripted::default(), Scripted::default());
        b.fail_capture = true;
        assert!(matches!(
            park_across(&mut [&mut a, &mut b], seat(), 100, 7),
            Across::Miss
        ));
        assert_eq!(a.parked, None, "the first card kept its copy");
        let (mut a, mut b) = (Scripted::default(), Scripted::default());
        assert!(matches!(
            park_across(&mut [&mut a, &mut b], seat(), 100, 7),
            Across::Done(())
        ));
        assert_eq!((a.parked, b.parked), (Some(100), Some(100)));
    }

    /// **A restore asks every card first; a first card's failure is a refusal that gives the seat
    /// back, and a later card's failure or other blocks fence.**
    ///
    /// **Mutation.** Drop the block comparison, or answer a later failure as a refusal: the cards
    /// diverge silently and this fails.
    #[test]
    fn a_restore_checks_every_card_first_and_fences_after_the_first_moved() {
        let parked = |blocks: Vec<u32>| Scripted {
            parked: Some(100),
            blocks,
            ..Scripted::default()
        };
        let (mut a, mut b) = (parked(vec![1, 2]), parked(vec![1, 2]));
        b.held_seat = true;
        assert!(matches!(
            unpark_across(&mut [&mut a, &mut b], seat(), 7),
            Across::SeatHeld
        ));
        assert!(a.moved.is_empty());
        let (mut a, mut b) = (parked(vec![1, 2]), Scripted::default());
        assert!(matches!(
            unpark_across(&mut [&mut a, &mut b], seat(), 7),
            Across::Miss
        ));
        assert!(
            a.moved.is_empty(),
            "a card moved for a copy another did not hold"
        );
        let (mut a, mut b) = (parked(vec![1, 2]), parked(vec![1, 2]));
        a.fail_restore = true;
        assert!(matches!(
            unpark_across(&mut [&mut a, &mut b], seat(), 7),
            Across::Refused(_)
        ));
        assert_eq!(a.moved, vec!["truncate"]);
        assert!(b.moved.is_empty());
        let (mut a, mut b) = (parked(vec![1, 2]), parked(vec![1, 3]));
        assert!(matches!(
            unpark_across(&mut [&mut a, &mut b], seat(), 7),
            Across::Fenced(_)
        ));
        let (mut a, mut b) = (parked(vec![1, 2]), parked(vec![1, 2]));
        b.fail_restore = true;
        assert!(matches!(
            unpark_across(&mut [&mut a, &mut b], seat(), 7),
            Across::Fenced(_)
        ));
        let (mut a, mut b) = (parked(vec![1, 2]), parked(vec![1, 2]));
        assert!(matches!(
            unpark_across(&mut [&mut a, &mut b], seat(), 7),
            Across::Done(100)
        ));
        assert!(drop_parked_across(&mut [&mut a, &mut b], 7));
        assert!(!drop_parked_across(&mut [&mut a, &mut b], 7));
    }
}
