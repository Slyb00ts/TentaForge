// =============================================================================
// File: group.rs
// Description: A group's placement report from its cards' figures (ADR-0069, the group form of the pool manager): the free card blocks and the free store slots as the least over the cards, the card blocks as the least, the blocks leaving in spill jobs as the most, the store's slots the same on every card or refused by name.
// Example: let figures = group_report(cards.iter().map(card_figures))?;
// =============================================================================

//! **One rule for every backend's group** (a tensor group's ranks, a span's stages, a member's
//! cards): a group serves a block only where every card has it, so its report never names room a
//! card lacks. Each card runs its room road on its own (AMD's `card_room_for` card by card) and a
//! drafter's card holds a smaller `P`, so the cards' free figures differ, and the first card's would
//! overstate the room of a fuller one.
//!
//! **Where it lives.** This is the report half of slice 2b-6b's group form (one logical table over
//! the group's cards, `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md` §6): it lands first
//! because the ABI 61 store figures need it now, and 2b-6b lifts it into the group manager's report
//! unchanged.

use std::fmt;

/// **One card's figures of the placement report** (ABI 61 `PlacementReportRepr`): its own blocks
/// and the blocks no row holds, the host store's slots and the slots no block holds, and (ABI 62)
/// its card blocks leaving in spill jobs not yet committed, failed or voided.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardFigures {
    pub blocks: u64,
    pub free: u64,
    pub store_blocks: u64,
    pub store_free: u64,
    pub leaving: u64,
}

/// **Why a group's cards answer no one report.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupReportRefusal {
    /// The group has no card.
    NoCard,
    /// Card `card` holds a store of `store_blocks` slots where the first card holds `first`: a
    /// group's ranks hold one store (cut to the least at load), so this is a load that went wrong,
    /// never a figure to pick from.
    StoreDiffers {
        card: usize,
        store_blocks: u64,
        first: u64,
    },
}

impl fmt::Display for GroupReportRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCard => formatter.write_str("a group of no card answers no placement report"),
            Self::StoreDiffers {
                card,
                store_blocks,
                first,
            } => write!(
                formatter,
                "group_store_differs: card {card} holds a host store of {store_blocks} slots and \
                 the first card {first}"
            ),
        }
    }
}

impl std::error::Error for GroupReportRefusal {}

/// **The group's report from its cards' figures**: the card blocks, the free card blocks and the
/// free store slots each the least over the cards (the blocks are the same on every card of a group
/// cut from one pool, and the least where they are not), the store's slots the first card's, which
/// every card must hold too. **The blocks leaving are the most over the cards** (ABI 62): the host
/// counts a spill as room on its way while any is leaving, and a group's room has landed only once
/// it landed on every card, so the card still copying answers for the group. The free blocks never
/// pass the blocks, nor the free slots the slots, nor the leaving blocks the blocks.
///
/// # Errors
/// No card, or a card whose store's slots are not the first card's.
pub fn group_report(
    cards: impl IntoIterator<Item = CardFigures>,
) -> Result<CardFigures, GroupReportRefusal> {
    let mut cards = cards.into_iter();
    let mut group = cards.next().ok_or(GroupReportRefusal::NoCard)?;
    for (index, card) in cards.enumerate() {
        if card.store_blocks != group.store_blocks {
            return Err(GroupReportRefusal::StoreDiffers {
                card: index + 1,
                store_blocks: card.store_blocks,
                first: group.store_blocks,
            });
        }
        group.blocks = group.blocks.min(card.blocks);
        group.free = group.free.min(card.free);
        group.store_free = group.store_free.min(card.store_free);
        group.leaving = group.leaving.max(card.leaving);
    }
    group.free = group.free.min(group.blocks);
    group.leaving = group.leaving.min(group.blocks);
    group.store_free = group.store_free.min(group.store_blocks);
    Ok(group)
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn card(blocks: u64, free: u64, store_blocks: u64, store_free: u64) -> CardFigures {
        CardFigures {
            blocks,
            free,
            store_blocks,
            store_free,
            leaving: 0,
        }
    }

    const fn leaving(figures: CardFigures, leaving: u64) -> CardFigures {
        CardFigures { leaving, ..figures }
    }

    /// **A group answers its fullest card's room**: the first card holding more free blocks or free
    /// store slots than a later one answers the later one's; a single card answers itself.
    ///
    /// **Mutation caught:** the first card's figures answered (the ABI 61 slice's road), the greatest
    /// taken for the least, the store's free slots taken from another card than the fullest, or the
    /// blocks taken from the first card where a later one holds fewer.
    #[test]
    fn a_group_answers_its_fullest_cards_room() {
        assert_eq!(
            group_report([card(100, 60, 50, 40), card(100, 20, 50, 30)]),
            Ok(card(100, 20, 50, 30))
        );
        assert_eq!(
            group_report([
                card(100, 10, 50, 5),
                card(100, 60, 50, 45),
                card(100, 30, 50, 25)
            ]),
            Ok(card(100, 10, 50, 5))
        );
        assert_eq!(
            group_report([card(100, 90, 0, 0), card(80, 70, 0, 0)]),
            Ok(card(80, 70, 0, 0))
        );
        assert_eq!(group_report([card(7, 3, 2, 1)]), Ok(card(7, 3, 2, 1)));
        // a free figure past its total is held to it
        assert_eq!(group_report([card(10, 12, 4, 6)]), Ok(card(10, 10, 4, 4)));
    }

    /// **A group's blocks leaving are its most leaving card's** (ABI 62): one card still copying
    /// holds the group's room on its way whichever card it is; none leaving on any card is none; a
    /// figure past the group's blocks is held to them.
    ///
    /// **Mutation caught:** the least taken (the first group answers zero), the first card's taken
    /// (the second group answers zero), the sum taken (the third answers 9), or no bound by the blocks.
    #[test]
    fn a_groups_blocks_leaving_are_its_most_leaving_cards() {
        let plain = card(100, 20, 50, 30);
        assert_eq!(
            group_report([plain, leaving(plain, 7)]).map(|group| group.leaving),
            Ok(7)
        );
        assert_eq!(
            group_report([leaving(plain, 3), plain, leaving(plain, 2)]).map(|group| group.leaving),
            Ok(3)
        );
        assert_eq!(
            group_report([leaving(plain, 4), leaving(plain, 5)]).map(|group| group.leaving),
            Ok(5)
        );
        assert_eq!(
            group_report([plain, plain]).map(|group| group.leaving),
            Ok(0)
        );
        assert_eq!(
            group_report([leaving(card(10, 2, 4, 1), 12)]).map(|group| group.leaving),
            Ok(10)
        );
    }

    /// **A group whose cards hold different stores, or no card, answers no report**, by name.
    #[test]
    fn a_group_of_unequal_stores_is_refused_by_name() {
        let refused = group_report([card(100, 60, 50, 40), card(100, 60, 49, 40)]);
        assert_eq!(
            refused,
            Err(GroupReportRefusal::StoreDiffers {
                card: 1,
                store_blocks: 49,
                first: 50
            })
        );
        assert!(
            refused
                .unwrap_err()
                .to_string()
                .starts_with("group_store_differs: card 1")
        );
        assert_eq!(
            group_report(std::iter::empty()),
            Err(GroupReportRefusal::NoCard)
        );
    }
}
