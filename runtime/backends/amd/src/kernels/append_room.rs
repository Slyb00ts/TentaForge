// =============================================================================
// File: append_room.rs
// Description: Where a drafter's context append keeps the rows of a target's prompt pass (owner decision of 2026-11-13): in the target's feed-forward rows, which the pass has finished with whenever the append reads or writes them, on one whole card; in buffers of the drafter's own beside any other target.
// Example: room.house_lent(&TargetRows::feed_forward(feed_a, feed_b, pass))?;
// =============================================================================

//! **What the append writes, and when** (`kernels::dflash`, `kernels::dspine`). A target pass that
//! feeds a drafter leaves each captured layer's residual rows; the drafter turns them into a
//! half-precision tile and projects them into an accumulated context row (the capture), and after
//! the pass's head normalizes that row and projects it into every drafter layer's key and value (the
//! append). Of the buffers this needs, only the accumulated row lives from one captured layer to the
//! next; the tile, the projection's part, and the key and value rows are written and read inside one
//! capture or inside the append, both of which run between two of the target's layers or after its
//! head, where the target's two feed-forward rows hold nothing any later dispatch reads (every
//! product writes them before it reads them: the gated activation's two products and the cut sums'
//! levels, `schedule::cut_levels`).
//!
//! **So on one whole card those four are the target's feed-forward rows** ([`TargetRows`]), lent at
//! attach and given back at detach, and the stash a pass's captured layers wait in is
//! [`STASH_ROWS`] rows: a narrower pass (a decode step, a verify run) stashes as before and is
//! projected after the head; a wider one (a prompt) projects each layer as it is captured, the same
//! dispatches over the same rows (`DFlashDrafter::capture_plan`), so the context is the same bits.
//! A tensor group, a pipeline stage and a member keep every row of their own
//! ([`AppendRoom::house_own`]): the pair's drafter card projects its captures beside the next delta
//! rule (`early_capture_plan`), which overlaps the target's layer, and a stage's seam rows arrive
//! before its layers run.

use std::io;

use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

/// **The rows a lent append's stash holds**: every pass up to the widest batched step or verify run
/// (128 rows: the slot ceiling, two of the 64-row verify calls) stashes its captures and projects them
/// after the head, as every pass did before; a wider pass projects each capture in place. Wider than
/// `dflash::FOLDED_APPEND_ROWS`, so an append whose last addition folds into its normalization is
/// always a stashed one.
pub const STASH_ROWS: usize = 128;

/// Where a lent buffer starts inside its region: whole pages, as an allocation's start is.
const LENT_ALIGNMENT: u64 = 4096;

/// **The bytes of a drafter's append buffers**, each as its own allocation would ask for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AppendSizes {
    /// Rows the append's buffers hold.
    pub(crate) rows: usize,
    /// The half-precision tile of `rows` rows.
    pub(crate) tile: u64,
    /// The projection's part, `f32 [rows, model_dim]`.
    pub(crate) part: u64,
    /// The key and the value rows, `f32 [rows, cache_row]` each.
    pub(crate) key: u64,
    pub(crate) value: u64,
    /// One stash row: every captured layer's residual, `f32 [target_layers, model_dim]`.
    pub(crate) stash_row: u64,
}

impl AppendSizes {
    /// The stash of `rows` rows.
    #[must_use]
    pub(crate) const fn stash(&self, rows: usize) -> u64 {
        self.stash_row * rows as u64
    }

    /// **The rows of the stash a drafter allocates at its load**: [`STASH_ROWS`], or its own rows
    /// where they are fewer.
    #[must_use]
    pub(crate) const fn load_stash_rows(&self) -> usize {
        if self.rows < STASH_ROWS {
            self.rows
        } else {
            STASH_ROWS
        }
    }

    /// **The device bytes a drafter allocates at attach beside a target that lends it no rows**
    /// ([`AppendRoom::house_own`]): the tile, the part, the key and value rows and a stash of every
    /// row, each in whole allocation granules as the card takes it.
    #[must_use]
    pub(crate) fn own_bytes(&self) -> u64 {
        let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
        let rounded =
            |bytes: u64| crate::kernels::qwen::allocation_bytes(bytes).div_ceil(granule) * granule;
        rounded(self.tile)
            + rounded(self.part)
            + rounded(self.key)
            + rounded(self.value)
            + rounded(self.stash(self.rows))
    }

    /// The bytes a lent layout needs of each region: the tile, key and value rows in the first, the
    /// part in the second.
    const fn lent_needs(&self) -> (u64, u64) {
        (
            self.tile.next_multiple_of(LENT_ALIGNMENT)
                + self.key.next_multiple_of(LENT_ALIGNMENT)
                + self.value,
            self.part,
        )
    }
}

/// **The target's rows an append may be housed in**: two regions on the drafter's card that hold
/// nothing a later dispatch reads whenever a capture or an append runs (the two feed-forward rows),
/// and the rows of the target's pass: a capture in place reads up to the append's rows of it, so a
/// pass narrower than those lends nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetRows {
    pub(crate) first: (u64, u64),
    pub(crate) second: (u64, u64),
    pub(crate) target_rows: usize,
}

/// The four addresses an append writes besides its accumulated row and its stash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AppendRows {
    pub(crate) tile: u64,
    pub(crate) part: u64,
    pub(crate) key: u64,
    pub(crate) value: u64,
}

/// The buffers of an append housed apart from any target.
struct OwnRows {
    tile: MemoryBuffer,
    part: MemoryBuffer,
    key: MemoryBuffer,
    value: MemoryBuffer,
    stash: MemoryBuffer,
}

enum Housed {
    Lent(AppendRows),
    Own(Box<OwnRows>),
}

/// **A drafter's append rows and stash, wherever they are housed.**
pub(crate) struct AppendRoom {
    sizes: AppendSizes,
    /// The stash a drafter holds from its load: [`AppendSizes::load_stash_rows`] rows.
    stash: MemoryBuffer,
    housed: Option<Housed>,
}

fn zeroed(context: &NativeContext, bytes: u64) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes),
        MemoryKind::DeviceData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

fn unhoused() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "the drafter's append rows are housed nowhere: attach it to a target first",
    )
}

impl AppendRoom {
    /// **The room a drafter holds from its load**: its `stash`, a zeroed buffer of
    /// [`AppendSizes::load_stash_rows`] rows the drafter allocated with its other buffers, alone; the
    /// rest is housed at attach.
    pub(crate) fn new(stash: MemoryBuffer, sizes: AppendSizes) -> io::Result<Self> {
        if (stash.size() as u64) < sizes.stash(sizes.load_stash_rows()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a drafter's load stash shorter than its rows",
            ));
        }
        Ok(Self {
            sizes,
            stash,
            housed: None,
        })
    }

    /// **Houses the rows in the target's `lent` regions**, `false` (nothing changed) where they do
    /// not hold them.
    pub(crate) fn house_lent(&mut self, lent: &TargetRows) -> bool {
        let (first, second) = self.sizes.lent_needs();
        if lent.first.1 < first || lent.second.1 < second || lent.target_rows < self.sizes.rows {
            return false;
        }
        let tile = lent.first.0;
        let key = tile + self.sizes.tile.next_multiple_of(LENT_ALIGNMENT);
        let value = key + self.sizes.key.next_multiple_of(LENT_ALIGNMENT);
        self.housed = Some(Housed::Lent(AppendRows {
            tile,
            part: lent.second.0,
            key,
            value,
        }));
        true
    }

    /// **Houses the rows in buffers of the drafter's own**, a stash of every row among them
    /// ([`AppendSizes::own_bytes`]); nothing changes when one is refused.
    pub(crate) fn house_own(&mut self, context: &NativeContext) -> io::Result<()> {
        if matches!(self.housed, Some(Housed::Own(_))) {
            return Ok(());
        }
        let sizes = self.sizes;
        let own = OwnRows {
            tile: zeroed(context, sizes.tile)?,
            part: zeroed(context, sizes.part)?,
            key: zeroed(context, sizes.key)?,
            value: zeroed(context, sizes.value)?,
            stash: zeroed(context, sizes.stash(sizes.rows))?,
        };
        self.housed = Some(Housed::Own(Box::new(own)));
        Ok(())
    }

    /// **Gives the rows back**: a lending target's are its own again, and buffers of the drafter's own
    /// are freed.
    pub(crate) fn unhouse(&mut self) {
        self.housed = None;
    }

    /// **The device bytes the drafter allocated for its rows at attach**: [`AppendSizes::own_bytes`]
    /// where they are its own, nothing where a target lends them or they are housed nowhere.
    #[must_use]
    pub(crate) fn own_bytes(&self) -> u64 {
        match self.housed {
            Some(Housed::Own(_)) => self.sizes.own_bytes(),
            _ => 0,
        }
    }

    /// Whether the rows are housed in a target's.
    #[must_use]
    pub(crate) const fn lent(&self) -> bool {
        matches!(self.housed, Some(Housed::Lent(_)))
    }

    /// **The four addresses the append writes**, refused while the rows are housed nowhere.
    pub(crate) fn at(&self) -> io::Result<AppendRows> {
        match &self.housed {
            Some(Housed::Lent(rows)) => Ok(*rows),
            Some(Housed::Own(own)) => Ok(AppendRows {
                tile: own.tile.va(),
                part: own.part.va(),
                key: own.key.va(),
                value: own.value.va(),
            }),
            None => Err(unhoused()),
        }
    }

    /// **The stash and the rows it holds**: every row where the drafter houses its own, else the
    /// stash of its load.
    #[must_use]
    pub(crate) fn stash(&self) -> (u64, usize) {
        match &self.housed {
            Some(Housed::Own(own)) => (own.stash.va(), self.sizes.rows),
            _ => (self.stash.va(), self.sizes.load_stash_rows()),
        }
    }

    /// **Whether a pass of `count` rows stashes its captures** (and projects them after the head)
    /// rather than projecting each in place.
    #[must_use]
    pub(crate) fn stashes(&self, count: usize) -> bool {
        count <= self.stash().1
    }

    /// The host-visible stash for a card test's road ([`crate::kernels::dspine::DSpineDrafter::write_features`]).
    pub(crate) fn stash_buffer(&mut self) -> &mut MemoryBuffer {
        match &mut self.housed {
            Some(Housed::Own(own)) => &mut own.stash,
            _ => &mut self.stash,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: AppendSizes = AppendSizes {
        rows: 2048,
        tile: 2048 * 5120 * 2,
        part: 2048 * 5120 * 4,
        key: 2048 * 1024 * 4,
        value: 2048 * 1024 * 4,
        stash_row: 5 * 5120 * 4,
    };

    /// **What a lent append costs its drafter and what it asks of its target** (the 27B's DFlash 2 at
    /// a 2,048-row pass): the drafter holds a stash of [`STASH_ROWS`] rows from its load, and the four
    /// buffers it no longer allocates fit the target's feed-forward rows (2,048 x 17,408 `f32` each).
    ///
    /// **Mutation caught:** a load stash of every row, or a lent layout that puts the part beside the
    /// tile in the first region.
    #[test]
    fn a_lent_append_holds_a_small_stash_and_fits_the_feed_forward_rows() {
        assert_eq!(SIZES.load_stash_rows(), STASH_ROWS);
        assert_eq!(SIZES.stash(SIZES.load_stash_rows()), 128 * 5 * 5120 * 4);
        assert_eq!(
            SIZES.own_bytes(),
            SIZES.tile + SIZES.part + SIZES.key + SIZES.value + SIZES.stash(2048)
        );
        let feed = 2048 * 17_408 * 4;
        let (first, second) = SIZES.lent_needs();
        assert!(first <= feed && second <= feed);
        assert_eq!(second, SIZES.part);
        // the drafter's own rows at a 2,048-row pass: what one card no longer charges it
        assert_eq!(SIZES.own_bytes() - SIZES.stash(STASH_ROWS), 276_299_776);
    }

    /// A narrower drafter's load stash is all of its rows, so every pass stashes.
    #[test]
    fn a_drafter_narrower_than_the_stash_stashes_every_pass() {
        let narrow = AppendSizes { rows: 64, ..SIZES };
        assert_eq!(narrow.load_stash_rows(), 64);
    }
}
