// =============================================================================
// File: ring_copy.rs
// Description: The copy side of the streamed KV ring (memory plan of 2026-11-14, section 3.6b): the
//              copy plans that stage a layer's host-resident blocks into ring slots and write the
//              newest blocks back, and the ready and consumed protocol that orders the copy queue
//              and the attention queue (Adaptive KV Streaming V2's fences). Host logic; the runner
//              wiring is the engine slice.
// Example: let fetch = ring.fetch(layer, &blocks)?; /* enqueue on the copy queue */ ring.fetched(layer)?;
// =============================================================================

//! **The protocol, from the design this copies** (`llama-kv-stream-prefetch.h:122-132`,
//! `can_submit` and `make_ready`; README.md:480): a layer's blocks are reserved in the ring when
//! its copy is queued, the layer's attention may start only once its copy has landed (**ready**),
//! and its slots are free only once its attention has finished reading (**consumed**). Here the two
//! queues are two [`crate::kernels::qwen::DispatchRunner`]s on one card and the two fences are the
//! signals the runner already knows: the copy runner's submission raises a handoff signal when its
//! last copy retires, and the attention runner's next submission is gated on it
//! (`DispatchRunner::gate_next`); the attention runner's own handoff after the layer's last
//! attention dispatch gates the copy runner's next fetch that reuses those slots.
//!
//! **What is not here**: opening the second runner, creating the signals and arming the gates (the
//! engine slice wires them); this file fixes what each side may do when, so the engine cannot read
//! a slot before its copy or overwrite one before its reader is done, and a test holds it to that.

use std::collections::HashMap;
use std::io;

use crate::kernels::kv_ring::{CopyRun, KvRing, RingRefusal, Staged, copy_runs};
use crate::kernels::program::Dispatch;
use crate::kernels::stage::copy_exact;

/// The device addresses one layer's copies read and write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerAddresses {
    /// The layer's arena base for keys and for values (host-registered pages and the card's own
    /// piece share the one address range, so a block's address is `base + id x block bytes`).
    pub keys: u64,
    pub values: u64,
}

/// **The copies that stage `runs` of one layer into the ring**: for each run, one exact copy of its
/// keys and one of its values, from the layer's arena (host pages) to the ring's slots. None waits
/// for another (they read and write disjoint ranges); the first of the layer carries no barrier
/// either, the copy runner's fence is the signal after the last.
///
/// # Errors
///
/// A block of no byte or a run larger than a size holds.
pub fn fetch_plan(
    runs: &[CopyRun],
    layer: LayerAddresses,
    ring: LayerAddresses,
    block_bytes: usize,
) -> io::Result<Vec<Dispatch>> {
    let mut plan = Vec::with_capacity(runs.len() * 2);
    for run in runs {
        let bytes = usize::try_from(run.blocks)
            .ok()
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| {
                io::Error::other("a ring copy of no byte, or larger than a size holds")
            })?;
        for (arena, ring_base) in [(layer.keys, ring.keys), (layer.values, ring.values)] {
            let source = arena + u64::from(run.first_block) * block_bytes as u64;
            let destination = ring_base + u64::from(run.first_slot) * block_bytes as u64;
            let mut copy = copy_exact(destination, source, bytes);
            copy.barrier = false;
            plan.push(copy);
        }
    }
    Ok(plan)
}

/// **The copies that write blocks back** to the host pages of a layer's arena: the newest blocks,
/// written on the card, that the resident window has moved past (unchanged history is never
/// copied back, README.md:458). `runs` are runs of consecutive pool blocks `(first, count)`.
///
/// # Errors
///
/// A run of no block.
pub fn write_back_plan(
    runs: &[(u32, usize)],
    card: LayerAddresses,
    host: LayerAddresses,
    block_bytes: usize,
) -> io::Result<Vec<Dispatch>> {
    let mut plan = Vec::with_capacity(runs.len() * 2);
    for &(first, count) in runs {
        let bytes = count
            .checked_mul(block_bytes)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| io::Error::other("a write-back of no byte"))?;
        for (from, to) in [(card.keys, host.keys), (card.values, host.values)] {
            let at = u64::from(first) * block_bytes as u64;
            let mut copy = copy_exact(to + at, from + at, bytes);
            copy.barrier = false;
            plan.push(copy);
        }
    }
    Ok(plan)
}

/// Where a layer stands between the two queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerPhase {
    /// Its copy is enqueued on the copy queue and has not retired.
    Fetching,
    /// Its copy has retired (the ready signal rose): its attention may be enqueued.
    Ready,
    /// Its attention is enqueued and has not retired.
    Reading,
}

/// Why a step of the protocol was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Misstep {
    /// The ring has no room (see [`RingRefusal`]).
    Ring(RingRefusal),
    /// The layer is not in the phase the step needs (a read before its copy, a consume of a
    /// layer not being read, a second fetch of a layer in flight).
    Phase {
        layer: u32,
        found: Option<LayerPhase>,
    },
}

/// **The ring and the phase of every layer in flight.** The only way to stage, read and release a
/// layer, so a slot is never read before its copy has retired and never reused before its reader
/// has.
#[derive(Debug)]
pub struct RingPipeline {
    ring: KvRing,
    phases: HashMap<u32, LayerPhase>,
}

impl RingPipeline {
    /// A pipeline over `ring`.
    #[must_use]
    pub fn new(ring: KvRing) -> Self {
        Self {
            ring,
            phases: HashMap::new(),
        }
    }

    /// The ring.
    #[must_use]
    pub const fn ring(&self) -> &KvRing {
        &self.ring
    }

    /// The phase of `layer`, if it is in flight.
    #[must_use]
    pub fn phase(&self, layer: u32) -> Option<LayerPhase> {
        self.phases.get(&layer).copied()
    }

    /// **Reserves the ring for `layer`'s host-resident `blocks` and queues its copy**: answers the
    /// staging (one entry per block, shared blocks copied once) and the copy runs to enqueue.
    ///
    /// # Errors
    ///
    /// [`Misstep::Ring`] when the ring has no room (nothing is reserved; the caller waits for a
    /// consumed layer or reads the host pages in place).
    pub fn fetch(
        &mut self,
        layer: u32,
        blocks: &[u32],
    ) -> Result<(Vec<Staged>, Vec<CopyRun>), Misstep> {
        let staged = self
            .ring
            .stage_layer(layer, blocks)
            .map_err(Misstep::Ring)?;
        self.phases.insert(layer, LayerPhase::Fetching);
        let runs = copy_runs(&staged);
        Ok((staged, runs))
    }

    /// The copy queue's ready signal rose: `layer`'s copy has retired.
    ///
    /// # Errors
    ///
    /// A layer not being fetched.
    pub fn fetched(&mut self, layer: u32) -> Result<(), Misstep> {
        self.advance(layer, LayerPhase::Fetching, LayerPhase::Ready)
    }

    /// `layer`'s attention is enqueued: only a ready layer may be.
    ///
    /// # Errors
    ///
    /// A layer whose copy has not retired.
    pub fn read(&mut self, layer: u32) -> Result<(), Misstep> {
        self.advance(layer, LayerPhase::Ready, LayerPhase::Reading)
    }

    /// The attention queue's consumed signal rose: `layer`'s last reader has retired and its slots
    /// are free.
    ///
    /// # Errors
    ///
    /// A layer not being read.
    pub fn consumed(&mut self, layer: u32) -> Result<(), Misstep> {
        self.advance(layer, LayerPhase::Reading, LayerPhase::Reading)?;
        self.phases.remove(&layer);
        self.ring.consume_layer(layer);
        Ok(())
    }

    fn advance(&mut self, layer: u32, from: LayerPhase, to: LayerPhase) -> Result<(), Misstep> {
        match self.phases.get_mut(&layer) {
            Some(phase) if *phase == from => {
                *phase = to;
                Ok(())
            }
            found => Err(Misstep::Phase {
                layer,
                found: found.map(|phase| *phase),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::program::Program;

    const BLOCK: usize = 16_640;
    const ARENA: LayerAddresses = LayerAddresses {
        keys: 0x1_0000_0000,
        values: 0x2_0000_0000,
    };
    const RING: LayerAddresses = LayerAddresses {
        keys: 0x7_0000_0000,
        values: 0x8_0000_0000,
    };

    /// A fetch copies each run's keys and values from the layer's arena at the block's address to
    /// the ring at the slot's, exactly, with no barrier; a write-back goes the other way.
    #[test]
    fn fetch_and_write_back_address_the_blocks() {
        let runs = [CopyRun {
            first_block: 100,
            first_slot: 3,
            blocks: 4,
        }];
        let plan = fetch_plan(&runs, ARENA, RING, BLOCK).unwrap();
        assert_eq!(plan.len(), 2);
        let word = |dispatch: &Dispatch, at: usize| {
            dispatch
                .arguments
                .iter()
                .find(|(offset, _)| *offset == at)
                .map(|(_, value)| *value)
                .unwrap()
        };
        assert!(
            plan.iter()
                .all(|d| d.program == Program::CopyFlat && !d.barrier)
        );
        assert_eq!(word(&plan[0], 0), RING.keys + 3 * BLOCK as u64);
        assert_eq!(word(&plan[0], 8), ARENA.keys + 100 * BLOCK as u64);
        assert_eq!(word(&plan[0], 16), (4 * BLOCK / 16) as u64);
        assert_eq!(word(&plan[1], 0), RING.values + 3 * BLOCK as u64);
        assert_eq!(word(&plan[1], 8), ARENA.values + 100 * BLOCK as u64);
        let back = write_back_plan(&[(7, 2)], RING, ARENA, BLOCK).unwrap();
        assert_eq!(word(&back[0], 0), ARENA.keys + 7 * BLOCK as u64);
        assert_eq!(word(&back[0], 8), RING.keys + 7 * BLOCK as u64);
        assert!(fetch_plan(&[], ARENA, RING, BLOCK).unwrap().is_empty());
        assert!(write_back_plan(&[(0, 0)], RING, ARENA, BLOCK).is_err());
    }

    /// A layer is read only after its copy retired and its slots return only after its reader did:
    /// the order the two fences enforce.
    #[test]
    fn a_slot_is_read_after_its_copy_and_reused_after_its_reader() {
        let mut pipeline = RingPipeline::new(KvRing::new(4).unwrap());
        let (_, runs) = pipeline.fetch(0, &[10, 11, 12]).unwrap();
        assert_eq!(runs.len(), 1);
        // the attention may not be enqueued before the copy has retired
        assert_eq!(
            pipeline.read(0),
            Err(Misstep::Phase {
                layer: 0,
                found: Some(LayerPhase::Fetching)
            })
        );
        // the ring holds three of four slots: the next layer's three do not fit until a consume
        assert!(matches!(
            pipeline.fetch(1, &[20, 21, 22]),
            Err(Misstep::Ring(RingRefusal::Full { .. }))
        ));
        assert!(pipeline.phase(1).is_none());
        pipeline.fetched(0).unwrap();
        pipeline.read(0).unwrap();
        // still being read: not consumed, slots still held
        assert!(pipeline.fetch(1, &[20, 21, 22]).is_err());
        pipeline.consumed(0).unwrap();
        assert!(pipeline.fetch(1, &[20, 21, 22]).is_ok());
        assert_eq!(pipeline.phase(0), None);
        assert_eq!(pipeline.phase(1), Some(LayerPhase::Fetching));
        // a consume of a layer not being read, and a double fetch, are refused
        assert!(pipeline.consumed(1).is_err());
        assert!(matches!(
            pipeline.fetch(1, &[30]),
            Err(Misstep::Ring(RingRefusal::Staged))
        ));
    }
}
