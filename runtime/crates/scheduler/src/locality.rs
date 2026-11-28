// =============================================================================
// File: locality.rs
// Description: Cache locality as an objective merit, counted in the blocks the cache geometry is
//              laid out in.
// Example: CacheLocality::of(geometry, 512)?.blocks()
// =============================================================================

//! Cache locality is one of chapter 23's ten dimensions, and the question is what it is counted in.
//!
//! It is counted in **blocks**, and the block size is [`CacheGeometry::block_positions`] — the one
//! `TF-P02-015` derives everything from. That card exists because the number of positions a cache
//! holds lived in two places, drifted, and let a long prompt write past the end of every layer's
//! cache. A scheduler that carried its own idea of how big a block is would be the same shape.
//!
//! Positions that the cache cannot hold are refused rather than clamped: a reuse longer than the
//! cache is a request that was mis-measured, and scoring it as "the whole cache" would make it the
//! most local candidate there is.

use crate::error::{SchedulerRefusal, SchedulerResult};
use tenta_cache::CacheGeometry;
use tenta_plan::CostUnits;

/// How much of a candidate's prefix is already in the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheLocality {
    positions: usize,
    blocks: usize,
}

impl CacheLocality {
    /// Nothing is reusable. Spelled out at the call site rather than a `Default`, so a candidate
    /// with no locality is one somebody measured.
    pub const NONE: Self = Self {
        positions: 0,
        blocks: 0,
    };

    /// Measures the locality of a reusable prefix against one geometry.
    ///
    /// The last reusable position is validated by the geometry itself, so a prefix the cache cannot
    /// hold is the geometry's refusal rather than a number this module invented.
    pub fn of(geometry: CacheGeometry, reusable_positions: usize) -> SchedulerResult<Self> {
        if reusable_positions == 0 {
            return Ok(Self::NONE);
        }
        let last = geometry
            .position(reusable_positions - 1)
            .map_err(SchedulerRefusal::from)?;
        // The block the last reusable position falls in, plus one, is how many whole blocks the
        // prefix touches. It is asked of the geometry rather than divided here, because the block
        // arithmetic has one home.
        let blocks = geometry
            .block_of(last)
            .map_err(SchedulerRefusal::from)?
            .saturating_add(1);
        Ok(Self {
            positions: reusable_positions,
            blocks,
        })
    }

    #[must_use]
    pub const fn positions(self) -> usize {
        self.positions
    }

    /// How many cache blocks the reusable prefix covers.
    #[must_use]
    pub const fn blocks(self) -> usize {
        self.blocks
    }

    /// The merit the objective's cache-locality dimension takes, in blocks.
    ///
    /// Blocks and not positions: a candidate that reuses half a block reuses no block, and scoring
    /// it in positions would rank a prefix that saves nothing above one that saves a block.
    #[must_use]
    pub fn merit(self) -> CostUnits {
        CostUnits::new(self.blocks as u64)
    }
}
