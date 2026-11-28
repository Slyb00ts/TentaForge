// =============================================================================
// File: homes.rs
// Description: The host homes of one rank (ADR-0068 §4.2-§4.3): the expert units the rank owns and homes in host memory, in one block of registered user pages its card can read in place and its miss workers read as ordinary memory, with the (layer, expert) index the mailbox's requests are looked up in.
// Example: let mut homes = HostHomes::allocate(&context, layout, &units)?; homes.write_unit(slot, &bytes)?;
// =============================================================================

//! **One copy of a unit.** A host-homed unit has no card copy (homes are exclusive, ADR-0068 §4.2),
//! so these pages are where the CPU computes it and, from F5, where the card reads it over the bus.
//! They are written once, at load, from the re-laid resident bytes (`mxfp4-unit-r16`), each unit
//! admitted by `tenta-w4a8` as it is written (an E8M0 byte 255 is refused by name), and never written
//! again while the model serves.
//!
//! **Ownership** is ADR-0068 §3's: rank `r` of `N` owns expert `e` of every layer when `e mod N = r`,
//! and holds a home only for an expert it owns. A request for any other expert is refused, never
//! computed.

use crate::memory::{MemoryBuffer, MemoryKind, UserPagesLock};
use crate::submit::NativeContext;
use std::io;
use tenta_w4a8::{Expert, ExpertShape, unit_bytes};

/// What a rank's homes are cut for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomesLayout {
    /// Routed layers whose experts are units (the drafter's layer counted as the last).
    pub layers: usize,
    /// Experts a layer.
    pub experts: usize,
    /// The expert's widths.
    pub shape: ExpertShape,
    /// This rank and the group's size: the rank owns `e` when `e mod ranks == rank`.
    pub rank: usize,
    pub ranks: usize,
}

impl HomesLayout {
    /// Bytes of one unit (the planes padded to whole 4 KiB pages).
    ///
    /// # Errors
    ///
    /// A shape `tenta-w4a8` refuses.
    pub fn unit_bytes(&self) -> io::Result<usize> {
        unit_bytes(self.shape.hidden, self.shape.intermediate)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))
    }

    /// Whether this rank owns expert `expert`.
    #[must_use]
    pub const fn owns(&self, expert: usize) -> bool {
        expert % self.ranks == self.rank
    }
}

/// **A rank's host-homed units** in registered user pages ([`MemoryKind::UserPages`]).
#[derive(Debug)]
pub struct HostHomes {
    pages: MemoryBuffer,
    layout: HomesLayout,
    unit_bytes: usize,
    /// `layer * experts + expert` to its slot plus one; zero for a unit with no host home here.
    index: Vec<u32>,
    /// Slots written and admitted.
    written: Vec<bool>,
    locked: UserPagesLock,
}

// SAFETY: the buffer's pages are an anonymous mapping of this process, readable from any thread;
// the host writes them only through `&mut self` (at load) and the workers only read them through
// `&self`, and dropping the buffer parks its record with the card's retention owner, which takes its
// own lock.
unsafe impl Send for HostHomes {}
unsafe impl Sync for HostHomes {}

impl HostHomes {
    /// Cuts the homes of `units` (each `(layer, expert)`, owned by this rank, at most once) on
    /// `context`'s card: one slot a unit in the order given, registered and mapped into the card.
    ///
    /// # Errors
    ///
    /// No unit, a unit outside the layout or not owned by this rank, a unit named twice, a refused
    /// shape, or the pages' allocation or registration.
    pub fn allocate(
        context: &NativeContext,
        layout: HomesLayout,
        units: &[(usize, usize)],
    ) -> io::Result<Self> {
        let (index, unit_bytes) = Self::index_of(layout, units)?;
        let total = units
            .len()
            .checked_mul(unit_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "host homes overflow"))?;
        let (pages, locked) =
            MemoryBuffer::allocate_user_pages(context, total as u64, MemoryKind::UserPages)?;
        Ok(Self {
            pages,
            layout,
            unit_bytes,
            index,
            written: vec![false; units.len()],
            locked,
        })
    }

    /// The slot index of `units` under `layout`, and a unit's bytes.
    fn index_of(layout: HomesLayout, units: &[(usize, usize)]) -> io::Result<(Vec<u32>, usize)> {
        let refuse = |what: &str| io::Error::new(io::ErrorKind::InvalidInput, what.to_owned());
        if units.is_empty() || layout.ranks == 0 || layout.rank >= layout.ranks {
            return Err(refuse("host homes need a unit and a rank inside the group"));
        }
        let unit_bytes = layout.unit_bytes()?;
        let cells = layout
            .layers
            .checked_mul(layout.experts)
            .filter(|cells| *cells <= u32::MAX as usize)
            .ok_or_else(|| refuse("host homes over more units than an index holds"))?;
        let mut index = vec![0u32; cells];
        for (slot, &(layer, expert)) in units.iter().enumerate() {
            if layer >= layout.layers || expert >= layout.experts || !layout.owns(expert) {
                return Err(refuse(
                    "a host home for a unit outside the model or not owned by this rank",
                ));
            }
            let cell = &mut index[layer * layout.experts + expert];
            if *cell != 0 {
                return Err(refuse("a unit homed twice"));
            }
            *cell = u32::try_from(slot + 1).map_err(|_| refuse("too many host homes"))?;
        }
        Ok((index, unit_bytes))
    }

    /// Writes slot `slot`'s unit, admitting its planes first (`tenta-w4a8`: the lengths and no E8M0
    /// byte 255).
    ///
    /// # Errors
    ///
    /// A slot past the homes, bytes that are not one unit, or a plane the product refuses.
    pub fn write_unit(&mut self, slot: usize, bytes: &[u8]) -> io::Result<()> {
        if slot >= self.written.len() || bytes.len() != self.unit_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a host home written outside its slots or with bytes that are not one unit",
            ));
        }
        Expert::from_unit(bytes, self.layout.shape)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        self.pages.write(slot * self.unit_bytes, bytes)?;
        self.written[slot] = true;
        Ok(())
    }

    /// The bytes of the host home of expert `expert` of layer `layer`, when this rank holds a written
    /// one.
    #[must_use]
    pub fn unit(&self, layer: usize, expert: usize) -> Option<&[u8]> {
        if layer >= self.layout.layers || expert >= self.layout.experts {
            return None;
        }
        let slot =
            (*self.index.get(layer * self.layout.experts + expert)?).checked_sub(1)? as usize;
        if !*self.written.get(slot)? {
            return None;
        }
        self.pages
            .host_slice()
            .ok()?
            .get(slot * self.unit_bytes..(slot + 1) * self.unit_bytes)
    }

    /// The card's address of slot `slot`'s unit (the link road of F5 reads it there).
    #[must_use]
    pub fn unit_va(&self, slot: usize) -> Option<u64> {
        (slot < self.written.len()).then(|| self.pages.va() + (slot * self.unit_bytes) as u64)
    }

    /// The layout.
    #[must_use]
    pub const fn layout(&self) -> HomesLayout {
        self.layout
    }

    /// Slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.written.len()
    }

    /// Bytes registered (what the host tier is charged).
    #[must_use]
    pub fn registered_bytes(&self) -> usize {
        self.pages.size()
    }

    /// Whether the pages were locked.
    #[must_use]
    pub const fn locked(&self) -> UserPagesLock {
        self.locked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(rank: usize) -> HomesLayout {
        HomesLayout {
            layers: 3,
            experts: 8,
            shape: ExpertShape::FLASH_NEXT,
            rank,
            ranks: 2,
        }
    }

    /// **The index names each owned unit's slot once**, and refuses a unit of the other rank, one
    /// outside the model and one named twice.
    ///
    /// **Mutation.** Drop the ownership check, or the duplicate check: a row fails.
    #[test]
    fn the_index_holds_each_owned_unit_once() {
        let (index, bytes) =
            HostHomes::index_of(layout(1), &[(0, 1), (2, 7), (1, 3)]).expect("an index");
        assert_eq!(bytes, 2_613_248);
        assert_eq!(index.len(), 24);
        assert_eq!(index[1], 1);
        assert_eq!(index[2 * 8 + 7], 2);
        assert_eq!(index[8 + 3], 3);
        assert_eq!(index.iter().filter(|cell| **cell != 0).count(), 3);
        assert!(
            HostHomes::index_of(layout(1), &[(0, 2)]).is_err(),
            "rank 0's"
        );
        assert!(
            HostHomes::index_of(layout(0), &[(3, 0)]).is_err(),
            "no layer 3"
        );
        assert!(
            HostHomes::index_of(layout(0), &[(0, 8)]).is_err(),
            "no expert 8"
        );
        assert!(
            HostHomes::index_of(layout(0), &[(0, 2), (0, 2)]).is_err(),
            "twice"
        );
        assert!(HostHomes::index_of(layout(0), &[]).is_err(), "nothing");
        assert!(
            HostHomes::index_of(
                HomesLayout {
                    rank: 2,
                    ..layout(0)
                },
                &[(0, 0)]
            )
            .is_err(),
            "a rank outside the group"
        );
    }
}
