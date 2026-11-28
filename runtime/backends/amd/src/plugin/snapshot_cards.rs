// =============================================================================
// File: snapshot_cards.rs
// Description: The order a recurrent-snapshot prefix word runs in across every card of a model
//              (ADR-0053 decision 3): every card asked before any card moves, then each card in
//              turn, a failure after the first card moved fencing the model.
// Example: match publish_across(&mut cards, seat, 2048, handle) { Across::Done(blocks) => .. }
// =============================================================================

//! **Why a trait and free functions.** The rules here — what is asked of every card first, what a
//! failure on the first card leaves, when a later card's failure fences — are the whole of what
//! makes a group's publish, attach and drop atomic, and they are reached by a test only if they do
//! not need a card. [`SnapshotCard`] is what a card answers; the mixed engine implements it, and
//! the tests implement it with a scripted card.

use std::io;

use crate::kernels::chunk::Seat;
use crate::kernels::schedule::ScheduleEngine;

/// **What one card of a model whose seats cannot rewind answers to the prefix words.**
pub(crate) trait SnapshotCard {
    fn admit_snapshot(&self, seat: Seat, positions: usize, handle: u64) -> io::Result<()>;
    fn stage_snapshot_page(&mut self) -> io::Result<()>;
    fn share_prefix(&mut self, seat: Seat, positions: usize) -> io::Result<Vec<u32>>;
    fn take_snapshot(&mut self, seat: Seat, positions: usize, handle: u64) -> io::Result<()>;
    fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize>;
    fn held_blocks(&self, seat: Seat) -> usize;
    fn admit_restore(&self, seat: Seat, handle: u64, positions: usize) -> io::Result<()>;
    fn adopt_prefix(&mut self, seat: Seat, blocks: &[u32]) -> io::Result<()>;
    fn restore_snapshot(&mut self, seat: Seat, handle: u64, positions: usize) -> io::Result<usize>;
    fn truncate_sequence(&mut self, seat: Seat, positions: usize) -> io::Result<usize>;
    fn release_snapshot(&mut self, handle: u64) -> bool;
}

impl SnapshotCard for ScheduleEngine {
    fn admit_snapshot(&self, seat: Seat, positions: usize, handle: u64) -> io::Result<()> {
        Self::admit_snapshot(self, seat, positions, handle)
    }
    fn stage_snapshot_page(&mut self) -> io::Result<()> {
        Self::stage_snapshot_page(self)
    }
    fn share_prefix(&mut self, seat: Seat, positions: usize) -> io::Result<Vec<u32>> {
        Self::share_prefix(self, seat, positions)
    }
    fn take_snapshot(&mut self, seat: Seat, positions: usize, handle: u64) -> io::Result<()> {
        Self::take_snapshot(self, seat, positions, handle)
    }
    fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        Self::unshare_prefix(self, blocks)
    }
    fn held_blocks(&self, seat: Seat) -> usize {
        Self::held_blocks(self, seat)
    }
    fn admit_restore(&self, seat: Seat, handle: u64, positions: usize) -> io::Result<()> {
        Self::admit_restore(self, seat, handle, positions)
    }
    fn adopt_prefix(&mut self, seat: Seat, blocks: &[u32]) -> io::Result<()> {
        Self::adopt_prefix(self, seat, blocks)
    }
    fn restore_snapshot(&mut self, seat: Seat, handle: u64, positions: usize) -> io::Result<usize> {
        Self::restore_snapshot(self, seat, handle, positions)
    }
    fn truncate_sequence(&mut self, seat: Seat, positions: usize) -> io::Result<usize> {
        Self::truncate_sequence(self, seat, positions)
    }
    fn release_snapshot(&mut self, handle: u64) -> bool {
        Self::release_snapshot(self, handle)
    }
}

/// **What a word across every card came to.**
#[derive(Debug)]
pub(crate) enum Across<T> {
    /// Every card did it.
    Done(T),
    /// Nothing moved on any card: the word's miss.
    Miss,
    /// The seat named holds positions on some card (an attach into a held seat); nothing moved.
    SeatHeld,
    /// The first card failed after being asked and gave back what it took: nothing is held.
    Refused(io::Error),
    /// A card after the first failed or answered differently: the cards no longer hold one state.
    Fenced(String),
}

/// **Publishes `seat`'s first `positions` positions with a snapshot on every card**: every card
/// admits the snapshot and stages a page before any card moves (a refusal or a failed allocation
/// anywhere is a miss, critic M1), then each card shares its blocks and copies its state in turn.
pub(crate) fn publish_across(
    cards: &mut [&mut dyn SnapshotCard],
    seat: Seat,
    positions: usize,
    handle: u64,
) -> Across<Vec<u32>> {
    if cards.is_empty()
        || cards
            .iter()
            .any(|card| card.admit_snapshot(seat, positions, handle).is_err())
    {
        return Across::Miss;
    }
    if cards
        .iter_mut()
        .any(|card| card.stage_snapshot_page().is_err())
    {
        return Across::Miss;
    }
    let mut first: Option<Vec<u32>> = None;
    for (index, card) in cards.iter_mut().enumerate() {
        let taken = card.share_prefix(seat, positions).and_then(|blocks| {
            match card.take_snapshot(seat, positions, handle) {
                Ok(()) => Ok(blocks),
                Err(error) => {
                    // The card's own blocks go back, so a first card that failed holds nothing.
                    let _returned = card.unshare_prefix(&blocks);
                    Err(error)
                }
            }
        });
        match (index, taken) {
            (0, Ok(blocks)) => first = Some(blocks),
            (0, Err(error)) => return Across::Refused(error),
            (_, Ok(blocks)) if first.as_ref() == Some(&blocks) => {}
            (_, Ok(_)) => {
                return Across::Fenced(format!("card {index} shared other blocks than card 0"));
            }
            (_, Err(error)) => return Across::Fenced(format!("card {index}: {error}")),
        }
    }
    first.map_or(Across::Miss, Across::Done)
}

/// **Attaches `handle`'s `blocks` and snapshot into the empty `seat` on every card**: the seat is
/// empty and the page is held at exactly `positions` on every card before any card moves; then
/// each card maps the blocks and restores the page in turn.
pub(crate) fn attach_across(
    cards: &mut [&mut dyn SnapshotCard],
    seat: Seat,
    handle: u64,
    positions: usize,
    blocks: &[u32],
) -> Across<()> {
    if cards.iter().any(|card| card.held_blocks(seat) != 0) {
        return Across::SeatHeld;
    }
    if cards.is_empty()
        || cards
            .iter()
            .any(|card| card.admit_restore(seat, handle, positions).is_err())
    {
        return Across::Miss;
    }
    for (index, card) in cards.iter_mut().enumerate() {
        let landed = card
            .adopt_prefix(seat, blocks)
            .and_then(|()| card.restore_snapshot(seat, handle, positions));
        if let Err(error) = landed {
            // The seat goes back to nothing on this card: its blocks returned, its state cleared.
            let _cut = card.truncate_sequence(seat, 0);
            return if index == 0 {
                Across::Refused(error)
            } else {
                Across::Fenced(format!("card {index}: {error}"))
            };
        }
    }
    Across::Done(())
}

/// **Gives `handle`'s blocks and pages back on every card**: a first card that fails holds the
/// handle still (the host may drop it again); a later one fences.
pub(crate) fn drop_across(
    cards: &mut [&mut dyn SnapshotCard],
    handle: u64,
    blocks: &[u32],
) -> Across<()> {
    for (index, card) in cards.iter_mut().enumerate() {
        match card.unshare_prefix(blocks) {
            Ok(_) => {
                card.release_snapshot(handle);
            }
            Err(error) if index == 0 => return Across::Refused(error),
            Err(error) => return Across::Fenced(format!("card {index}: {error}")),
        }
    }
    Across::Done(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// A card that keeps a log of what moved and fails where it is told to.
    #[derive(Debug, Default)]
    struct Scripted {
        moved: Vec<&'static str>,
        held: usize,
        page: Option<usize>,
        refuse_admit: bool,
        refuse_stage: bool,
        fail_take: bool,
        fail_restore: bool,
        fail_unshare: bool,
        blocks: Vec<u32>,
    }

    impl SnapshotCard for Scripted {
        fn admit_snapshot(&self, _: Seat, _: usize, _: u64) -> io::Result<()> {
            if self.refuse_admit {
                Err(io::Error::other("no"))
            } else {
                Ok(())
            }
        }
        fn stage_snapshot_page(&mut self) -> io::Result<()> {
            if self.refuse_stage {
                return Err(io::Error::from(io::ErrorKind::OutOfMemory));
            }
            self.moved.push("stage");
            Ok(())
        }
        fn share_prefix(&mut self, _: Seat, _: usize) -> io::Result<Vec<u32>> {
            self.moved.push("share");
            Ok(self.blocks.clone())
        }
        fn take_snapshot(&mut self, _: Seat, positions: usize, _: u64) -> io::Result<()> {
            if self.fail_take {
                return Err(io::Error::other("copy failed"));
            }
            self.moved.push("take");
            self.page = Some(positions);
            Ok(())
        }
        fn unshare_prefix(&mut self, _: &[u32]) -> io::Result<usize> {
            if self.fail_unshare {
                return Err(io::Error::other("unshare failed"));
            }
            self.moved.push("unshare");
            Ok(0)
        }
        fn held_blocks(&self, _: Seat) -> usize {
            self.held
        }
        fn admit_restore(&self, _: Seat, _: u64, positions: usize) -> io::Result<()> {
            if self.held == 0 && self.page == Some(positions) {
                Ok(())
            } else {
                Err(io::Error::other("no"))
            }
        }
        fn adopt_prefix(&mut self, _: Seat, blocks: &[u32]) -> io::Result<()> {
            self.moved.push("adopt");
            self.held = blocks.len();
            Ok(())
        }
        fn restore_snapshot(&mut self, _: Seat, _: u64, positions: usize) -> io::Result<usize> {
            if self.fail_restore {
                return Err(io::Error::other("restore failed"));
            }
            self.moved.push("restore");
            Ok(positions)
        }
        fn truncate_sequence(&mut self, _: Seat, _: usize) -> io::Result<usize> {
            self.moved.push("truncate");
            self.held = 0;
            Ok(0)
        }
        fn release_snapshot(&mut self, _: u64) -> bool {
            self.moved.push("release");
            self.page.take().is_some()
        }
    }

    fn pair() -> (Scripted, Scripted) {
        let card = || Scripted {
            blocks: vec![3, 4],
            ..Scripted::default()
        };
        (card(), card())
    }

    const SEAT: Seat = Seat::admitted(0);

    /// **A failed page allocation on the second card is a miss with nothing moved on the first**
    /// (critic M1): every card stages before any card shares or copies.
    ///
    /// **Mutation.** Stage inside the per-card loop (after card 0's share): card 0 moves.
    #[test]
    fn a_failed_allocation_on_a_later_card_is_a_miss_with_nothing_moved() {
        let (mut first, mut second) = pair();
        second.refuse_stage = true;
        let answer = publish_across(&mut [&mut first, &mut second], SEAT, 2048, 7);
        assert!(matches!(answer, Across::Miss), "{answer:?}");
        assert!(
            !first.moved.contains(&"share") && !first.moved.contains(&"take"),
            "{:?}",
            first.moved
        );
        assert!(second.moved.is_empty());
    }

    /// **A refused admission anywhere is a miss with nothing staged.**
    #[test]
    fn a_refused_admission_on_any_card_is_a_miss() {
        let (mut first, mut second) = pair();
        second.refuse_admit = true;
        assert!(matches!(
            publish_across(&mut [&mut first, &mut second], SEAT, 2048, 7),
            Across::Miss
        ));
        assert!(first.moved.is_empty());
    }

    /// **Publish moves every card in turn; a later card's copy failing fences, the first card's
    /// failing gives its blocks back and refuses.**
    ///
    /// **Mutation.** Answer `Refused` for a later card: the fence row fails.
    #[test]
    fn publish_moves_every_card_and_a_later_failure_fences() {
        let (mut first, mut second) = pair();
        let done = publish_across(&mut [&mut first, &mut second], SEAT, 2048, 7);
        assert!(matches!(done, Across::Done(ref blocks) if *blocks == vec![3, 4]));
        assert_eq!(first.moved, vec!["stage", "share", "take"]);
        assert_eq!(second.moved, vec!["stage", "share", "take"]);

        let (mut first, mut second) = pair();
        second.fail_take = true;
        assert!(matches!(
            publish_across(&mut [&mut first, &mut second], SEAT, 2048, 7),
            Across::Fenced(_)
        ));

        let (mut first, mut second) = pair();
        first.fail_take = true;
        assert!(matches!(
            publish_across(&mut [&mut first, &mut second], SEAT, 2048, 7),
            Across::Refused(_)
        ));
        assert!(
            first.moved.contains(&"unshare"),
            "card 0 gave its blocks back"
        );
        assert!(!second.moved.contains(&"share"));

        let (mut first, mut second) = pair();
        second.blocks = vec![9, 9];
        assert!(matches!(
            publish_across(&mut [&mut first, &mut second], SEAT, 2048, 7),
            Across::Fenced(_)
        ));
    }

    /// **An attach checks the empty seat and the page on every card before any card adopts**, and
    /// then adopts and restores on each.
    ///
    /// **Mutation.** Drop the `held_blocks` check: the held-seat row maps blocks into it.
    #[test]
    fn an_attach_checks_every_card_before_any_card_adopts() {
        let (mut first, mut second) = pair();
        first.page = Some(2048);
        second.page = Some(2048);
        second.held = 4;
        assert!(matches!(
            attach_across(&mut [&mut first, &mut second], SEAT, 7, 2048, &[3, 4]),
            Across::SeatHeld
        ));
        assert!(first.moved.is_empty(), "{:?}", first.moved);
        second.held = 0;
        // A page at other positions on one card: a miss, nothing moved.
        second.page = Some(1024);
        assert!(matches!(
            attach_across(&mut [&mut first, &mut second], SEAT, 7, 2048, &[3, 4]),
            Across::Miss
        ));
        assert!(first.moved.is_empty());
        second.page = Some(2048);
        assert!(matches!(
            attach_across(&mut [&mut first, &mut second], SEAT, 7, 2048, &[3, 4]),
            Across::Done(())
        ));
        assert_eq!(first.moved, vec!["adopt", "restore"]);
        assert_eq!(second.moved, vec!["adopt", "restore"]);
    }

    /// **A restore failing after the adopt cuts the seat back; on a later card it fences.**
    #[test]
    fn a_failed_restore_cuts_the_seat_back_and_fences_on_a_later_card() {
        let (mut first, mut second) = pair();
        first.page = Some(2048);
        second.page = Some(2048);
        second.fail_restore = true;
        assert!(matches!(
            attach_across(&mut [&mut first, &mut second], SEAT, 7, 2048, &[3, 4]),
            Across::Fenced(_)
        ));
        assert_eq!(second.moved, vec!["adopt", "truncate"]);
        let (mut first, mut second) = pair();
        first.page = Some(2048);
        second.page = Some(2048);
        first.fail_restore = true;
        assert!(matches!(
            attach_across(&mut [&mut first, &mut second], SEAT, 7, 2048, &[3, 4]),
            Across::Refused(_)
        ));
        assert!(second.moved.is_empty());
    }

    /// **A drop releases every card's page; the first card failing keeps the handle for another
    /// drop, a later one fences.**
    #[test]
    fn a_drop_releases_every_card_and_a_later_failure_fences() {
        let (mut first, mut second) = pair();
        first.page = Some(2048);
        second.page = Some(2048);
        assert!(matches!(
            drop_across(&mut [&mut first, &mut second], 7, &[3, 4]),
            Across::Done(())
        ));
        assert_eq!(second.moved, vec!["unshare", "release"]);
        let (mut first, mut second) = pair();
        first.fail_unshare = true;
        assert!(matches!(
            drop_across(&mut [&mut first, &mut second], 7, &[3, 4]),
            Across::Refused(_)
        ));
        assert!(second.moved.is_empty());
        let (mut first, mut second) = pair();
        second.fail_unshare = true;
        assert!(matches!(
            drop_across(&mut [&mut first, &mut second], 7, &[3, 4]),
            Across::Fenced(_)
        ));
    }
}
