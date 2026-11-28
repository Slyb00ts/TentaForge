// =============================================================================
// File: geometry.rs
// Description: How wide each pass of a prompt is, the positions a prompt's passes write padding
//              included, the positions one seat's cache holds, and the bytes one layer's half of a
//              pooled cache needs — the arithmetic, with the engine's widths as a value.
// Example: let widths = PassWidths::new(256, 16, 16, 1); widths.prefill_width(100)
// =============================================================================

//! Moved out of the AMD mixed engine's `schedule.rs` (TF-P02-077, B1 slice S3). The widths stay
//! the engine's constants — `kernel-forge --check` and the provenance tests read them where they
//! are declared — and reach this arithmetic as one [`PassWidths`] value the engine builds from
//! them, so a second backend computes the same ladder from its own widths.

use std::io;
use tenta_cache::{BlockTable, CacheGeometry, CapacityRefusal, CapacityResult};

/// **The widths one engine's passes are cut to.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassWidths {
    /// The whole prefill chunk.
    chunk: usize,
    /// The narrowest token tile the engine's products have: a pass is at least this wide.
    tile: usize,
    /// The positions in one cache block.
    block_positions: usize,
    /// The positions a continuation reads past what it folds.
    step: usize,
}

impl PassWidths {
    /// The engine's widths, as its constants declare them.
    #[must_use]
    pub const fn new(chunk: usize, tile: usize, block_positions: usize, step: usize) -> Self {
        Self {
            chunk,
            tile,
            block_positions,
            step,
        }
    }

    /// **How wide a pass carrying `rows` separate requests has to be**: a power of two, because
    /// the products index their token tiles by shift, and at least the narrowest tile.
    #[must_use]
    pub fn batch_width(self, rows: usize) -> usize {
        batch_width(rows, self.tile)
    }

    /// **How wide the pass that carries the rest of a prompt is**: a whole chunk while there is a
    /// whole chunk left, and past that the narrowest tile for what remains — the same ladder a
    /// batched step is cut to.
    #[must_use]
    pub fn prefill_width(self, remaining: usize) -> usize {
        if remaining >= self.chunk {
            self.chunk
        } else {
            self.batch_width(remaining)
        }
    }

    /// The positions a prompt's passes write, padding included: what [`admit_prefill`] proves fit.
    #[must_use]
    pub fn prefill_extent(self, tokens: usize) -> Option<usize> {
        let mut dispatched = 0usize;
        while dispatched < tokens {
            dispatched = dispatched.checked_add(self.prefill_width(tokens - dispatched))?;
        }
        Some(dispatched)
    }

    /// **The positions one seat's cache holds for a declared context**: the context rounded up to
    /// the chunk, a step of room past it, and a whole number of blocks — a region ending part-way
    /// through a block would share its last block with the next seat.
    #[must_use]
    pub fn cache_positions(self, context: usize) -> usize {
        (context.next_multiple_of(self.chunk) + self.step).next_multiple_of(self.block_positions)
    }
}

/// **How wide a pass carrying `rows` separate requests has to be, for products whose narrowest
/// token tile is `tile`.** The one definition of the rule; [`PassWidths::batch_width`] reads it.
#[must_use]
pub fn batch_width(rows: usize, tile: usize) -> usize {
    rows.next_power_of_two().max(tile)
}

/// **A prompt of `tokens` at `base` fits only if its padded passes do.** The last pass is padded
/// to its width, and a padded row lands in the cache exactly like a real token, so the admitted
/// span runs from `base` to the end of the last pass.
///
/// # Errors
///
/// The geometry's refusal, or `OffsetOverflow` for a prompt whose passes overflow.
pub fn admit_prefill(
    widths: PassWidths,
    geometry: CacheGeometry,
    base: usize,
    tokens: usize,
) -> CapacityResult<()> {
    let dispatched = widths
        .prefill_extent(tokens)
        .ok_or(CapacityRefusal::OffsetOverflow { at: tokens })?;
    geometry.span(base, dispatched)?;
    Ok(())
}

/// **The bytes one layer's half of the cache needs for the pool a table holds**: the table's own
/// element count with `slack_rows` of headroom, in the engine's row encoding (`bytes_of`).
///
/// # Errors
///
/// The table's refusal, or a count that does not fit sixty-four bits.
pub fn cache_half_bytes(
    bytes_of: impl Fn(usize) -> usize,
    map: &BlockTable,
    slack_rows: usize,
) -> io::Result<u64> {
    let elements = map
        .cache_elements_with_slack(slack_rows)
        .map_err(io::Error::other)?;
    u64::try_from(bytes_of(elements))
        .map_err(|_| io::Error::other("this cache does not fit in sixty-four bits"))
}

#[cfg(test)]
mod tests {
    use super::{PassWidths, batch_width};

    /// **The ladder is the widths' own**: a whole chunk while one is left, then the narrowest
    /// power-of-two tile; another engine's widths give another ladder from the same rule.
    ///
    /// **Mutation.** Ignore the tile floor, or round a remainder past the chunk: this fails.
    #[test]
    fn the_ladder_follows_the_engines_widths() {
        let mixed = PassWidths::new(256, 16, 16, 1);
        assert_eq!(
            [1, 16, 17, 100, 255, 256, 10_000].map(|rows| mixed.prefill_width(rows)),
            [16, 16, 32, 128, 256, 256, 256]
        );
        assert_eq!(mixed.prefill_extent(257), Some(272));
        assert_eq!(mixed.cache_positions(4096), 4112);
        let other = PassWidths::new(64, 8, 32, 1);
        assert_eq!(
            [1, 9, 63, 64, 65].map(|rows| other.prefill_width(rows)),
            [8, 16, 64, 64, 64]
        );
        assert_eq!(other.prefill_extent(65), Some(72));
        assert_eq!(other.cache_positions(100), 160);
        assert_eq!(batch_width(5, 16), 16);
        assert_eq!(batch_width(17, 16), 32);
    }
}
