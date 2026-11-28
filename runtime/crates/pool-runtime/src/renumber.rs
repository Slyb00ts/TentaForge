// =============================================================================
// File: renumber.rs
// Description: The device-stated relocation rule of the shared pool's cut (ADR-0069 A2-4): AMD's single-holder
//              relocation, or the Apple GPU's renumbering of every held block past a boundary, whose moves the cut
//              answers so the words that name blocks are renamed.
// Example: let cut = pool.relocate_and_cut_moving(&mut device, &mut order, Some(target), Give::RoomPast(target), &none, (0, true))?;
// =============================================================================

//! **Why a rule at all.** A device that unmaps extents in place gives back the top extents no block is held in, so
//! moving the single-holder blocks below the boundary is enough, and a shared or frozen block keeps its extent
//! (AMD's `relocate`). A device that frees memory only by a whole re-cut (the Apple GPU: a buffer is cut whole, and
//! every byte past the cut goes with it) must move every held block past the boundary, a prefix handle's shared and
//! frozen blocks too, or one cached prefix above freed blocks keeps them all (`BlockTable::renumber_below`); the words
//! that name those blocks (prefix handles, seat images being received) are renamed from the answered moves.

use crate::device::BlockMove;
use crate::refusal::PoolRefusal;
use crate::relocate::{Relocation, RelocationRefused, compose_moves};
use crate::seat_pool::SeatPool;
use std::collections::BTreeSet;

/// **How a device's table relocates blocks before a cut** ([`crate::PoolCut::relocation_rule`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RelocationRule {
    /// Every single-holder block at or past the boundary onto the lowest free block below it, a shared, frozen or
    /// planned block staying ([`SeatPool::relocate_from`]): a device that unmaps extents in place (AMD).
    #[default]
    LowestFreeBelow,
    /// Every block held at or past the boundary, whoever holds it, onto the lowest free blocks below it, in order, all
    /// or none (`BlockTable::renumber_below`): a device that frees memory only by a whole re-cut (the Apple GPU).
    RenumberBelow,
}

/// **What a cut with its relocation did** ([`SeatPool::relocate_and_cut_moving`]): the blocks relocated, the extents
/// given back, and the moves the device made (`from` to `to`, disjoint), which the words naming blocks are renamed by.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CutMoves {
    pub relocated: usize,
    pub given: usize,
    pub moves: Vec<BlockMove>,
}

impl SeatPool {
    /// **The table's relocation past `boundary` by `rule`**: [`Self::relocate_from`], or [`Self::renumber_from`].
    ///
    /// # Errors
    /// As the rule's road.
    pub fn relocate_by(
        &mut self,
        rule: RelocationRule,
        boundary: usize,
        chain_blocks: &BTreeSet<u32>,
    ) -> Result<Relocation, RelocationRefused> {
        match rule {
            RelocationRule::LowestFreeBelow => self.relocate_from(boundary, chain_blocks),
            RelocationRule::RenumberBelow => self.renumber_from(boundary, chain_blocks),
        }
    }

    /// **Every block held at or past `boundary` renumbered below it, in the block table alone, all or none**
    /// ([`RelocationRule::RenumberBelow`], `BlockTable::renumber_below`): nothing where the free blocks below it are
    /// fewer than those held past it, a planned spill or fill holds one of them, or a block an import chain holds lies
    /// past it (ABI 60: a later window's copies write the blocks the chain names). Answers the moves (disjoint: every
    /// source past the boundary, every target below it), each changed region's whole row to send, and the blocks moved
    /// as the relocations. Nothing is copied or sent here.
    ///
    /// # Errors
    /// The table's refusal, with nothing relocated (the renumbering is all or none).
    pub fn renumber_from(
        &mut self,
        boundary: usize,
        chain_blocks: &BTreeSet<u32>,
    ) -> Result<Relocation, RelocationRefused> {
        let mut relocation = Relocation::default();
        if self.extents.is_none() || chain_blocks.iter().any(|&block| block as usize >= boundary) {
            return Ok(relocation);
        }
        let refused = |refusal: PoolRefusal| RelocationRefused {
            refusal,
            relocated: 0,
        };
        let Some((moves, regions)) = self
            .table
            .renumber_below(boundary)
            .map_err(|refusal| refused(PoolRefusal::Table(refusal)))?
        else {
            return Ok(relocation);
        };
        for region in regions {
            if let Some(row) =
                self.table
                    .row_to_send(region)
                    .map_err(|refusal| RelocationRefused {
                        refusal: PoolRefusal::Table(refusal),
                        relocated: moves.len(),
                    })?
            {
                relocation.rows.push(row);
            }
        }
        relocation.relocated = moves.len();
        relocation.moves = compose_moves(&moves).map_err(|refusal| RelocationRefused {
            refusal,
            relocated: moves.len(),
        })?;
        Ok(relocation)
    }
}
