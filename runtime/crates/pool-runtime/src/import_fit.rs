// =============================================================================
// File: import_fit.rs
// Description: Whether an import's image can ever be placed on one card of a model (the rule of 2026-11-20, every backend's import roads): the figures it is judged on, the rule, the record's sentence, and the one function that says how many blocks a budget backs past what the model cannot give.
// Example: let fit = pool.import_fit(blocks, account, fixed, Some(keep)); if fit.never() { .. }
// =============================================================================

//! **The rule, for any backend.** An image of `image_blocks` key/value blocks never fits when it is
//! more than the model could hold on the card with **every other holding of its account gone**:
//!
//! - `budget` is the most the model's account may ever hold: `P` of the device, or the model's own
//!   cap (`@budget`, plan role 18's `parameters[1]`) where that is smaller; `None` for a pool whose
//!   blocks are fixed at its cut (a pool cut at its size, or one granted whole);
//! - `fixed` is what of that budget the model cannot give for the image: what it maps there that no
//!   seat's release gives back (AMD: the KV ring's banks; a backend that draws a fixed part or a step
//!   scratch from `P` adds it) and the importing seat's own recurrent state record (the seat cannot
//!   stand at the image without one). Weights, a step scratch and a drafter's fixed part that live
//!   beside `P`, not in it, are not counted, nor anything another seat or a cached prefix holds;
//! - `card_blocks` is the blocks the card could ever hand out of `budget - fixed`: the whole extents
//!   the budget backs blocks in, never past the pool's range, less the slack a kernel reads past the
//!   last block ([`blocks_paid`]); for a pool fixed at its cut, its whole pool;
//! - `store_blocks` is every slot of the model's host key/value store where the road places an
//!   image's leading blocks there, zero otherwise; `keep_blocks` the tail the card must still hold
//!   beside that store (at most the image), zero without one.
//!
//! It **never fits** iff `image_blocks > can_hold`, where `can_hold` is `card_blocks + store_blocks`
//! when `card_blocks >= keep_blocks`, and `card_blocks` when it is not (the store takes only a lead
//! whose tail the card holds). A model on several cards never fits when any card says so. Waiting,
//! spilling or exporting other seats cannot change any of these figures, so such an import is a miss
//! whose record is not a memory reason a host waits on.

use tenta_cache::kv_extents::KvExtents;

/// **One card's figures of the rule** (the module's), in blocks and in bytes of the card's budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportFit {
    pub image_blocks: usize,
    pub card_blocks: usize,
    pub store_blocks: usize,
    pub keep_blocks: usize,
    pub budget: Option<u64>,
    pub fixed: u64,
    /// The budget's bytes a block takes over every arena (a figure for the record, at least one).
    pub block_bytes: u64,
}

impl ImportFit {
    /// The most blocks of an image the model could ever hold on this card and in its store.
    #[must_use]
    pub const fn can_hold(&self) -> usize {
        if self.card_blocks >= self.keep_blocks {
            self.card_blocks.saturating_add(self.store_blocks)
        } else {
            self.card_blocks
        }
    }

    /// Whether the image never fits (the module's rule).
    #[must_use]
    pub const fn never(&self) -> bool {
        self.image_blocks > self.can_hold()
    }

    /// The record's figures (a backend writes `import-never-fits: ` before them).
    #[must_use]
    pub fn detail(&self) -> String {
        let budget = self
            .budget
            .map_or_else(|| "none".to_owned(), |budget| budget.to_string());
        format!(
            "image_blocks={} can_hold={} budget={budget} fixed={} store={} card={} keep={} \
             block_bytes={} over_bytes={}",
            self.image_blocks,
            self.can_hold(),
            self.fixed,
            self.store_blocks,
            self.card_blocks,
            self.keep_blocks,
            self.block_bytes,
            (self.image_blocks.saturating_sub(self.can_hold()) as u64)
                .saturating_mul(self.block_bytes),
        )
    }
}

/// **The blocks a budget of `reach` bytes backs past `fixed`**: the whole extents of every arena
/// `reach - fixed` pays at `extent_charge` bytes an extent, never past the pool's range
/// (`extents.extents`), less the slack a kernel reads past the last block ([`KvExtents::limit`]). The
/// one reach of the pool: [`crate::SeatPool::reach_blocks`] (`P_effective`, nothing fixed) and
/// [`crate::SeatPool::import_fit`] (`P`, the model's fixed part) both read it.
#[must_use]
pub fn blocks_paid(extents: &KvExtents, reach: u64, fixed: u64, extent_charge: u64) -> usize {
    let paid =
        usize::try_from(reach.saturating_sub(fixed) / extent_charge.max(1)).unwrap_or(usize::MAX);
    extents.limit(paid.min(extents.extents))
}
