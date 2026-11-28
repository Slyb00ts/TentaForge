// =============================================================================
// File: ring_cache.rs
// Description: The memory behind a drafter's rings (DFlash and DSpine): a buffer a layer's keys and one its values backed at the drafter's load under every pool kind on the wire today, or, under the one byte budget (OneBudget(P), the memory plan's S4b), one reserved range of ring records mapped one at a time when a seat's drafting needs its ring and kept mapped after it is given back until their bytes are wanted.
// Example: let rings = RingCache::records(native, rings, layers, layer_bytes, tail_bytes)?; rings.back(ring)?;
// =============================================================================

//! **Two housings, one addressing.** Every kernel reads a ring through the drafter's block table, a
//! layer's keys at [`RingCache::key_va`] plus the block's offset, and a seat's region `r` starts
//! `r * `[`RingCache::stride`] from there; nothing else differs between the housings.
//!
//! - [`RingMode::Buffers`] (every pool kind on the wire today): a buffer a layer's keys and one its
//!   values, each `rings` regions of `layer_bytes` and one block past the last, backed and zeroed at
//!   the drafter's load. Byte for byte the drafter before the one byte budget.
//! - [`RingMode::Records`] (the one byte budget, the memory plan's sections 3.1 and 3.7): a ring is one
//!   **record**, `[layer 0 keys | layer 0 values | layer 1 keys | ... | a tail block]`, rounded up to
//!   the card's allocation granule, and record `r` starts at `base + r * stride`. A record is mapped
//!   from the device's one byte budget when a seat's drafting takes its ring ([`RingCache::back`]) and
//!   zeroed by the card behind the queue's work right after the take ([`RingCache::zero_plan`]), so a fresh
//!   ring holds what a ring backed at the load held; a ring given back stays
//!   mapped and is reused by the next take (hysteresis) until its bytes are wanted elsewhere
//!   ([`RingCache::give_back`]). A ring the budget cannot give is answered `false` with nothing taken:
//!   the seat drafts nothing (`draft_skipped=no-room`), never a fence. A tail block lies past the last
//!   layer's values inside the record, so the attention's read one tile past a seat's last block lands
//!   in the record's own bytes, never in a neighbour that may hold no memory.

use std::io;

use crate::memory::{MemoryBuffer, PoolLedger, SlotArena};
use crate::submit::NativeContext;

/// How a drafter's rings are housed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingMode {
    /// Every ring backed at the drafter's load (every pool kind on the wire today).
    Buffers,
    /// A ring is a record of the device's one byte budget, mapped when a seat's drafting takes it.
    Records,
}

impl RingMode {
    /// The housing of a load accounted under `pool`.
    #[must_use]
    pub const fn of(pool: tenta_cache::one_budget::PoolMode) -> Self {
        match pool {
            tenta_cache::one_budget::PoolMode::OneBudget => Self::Records,
            tenta_cache::one_budget::PoolMode::Seats => Self::Buffers,
        }
    }
}

/// **The bytes from one ring record to the next**: every layer's keys and values of one ring and a
/// tail of `tail_bytes`, in whole allocation granules.
#[must_use]
pub const fn record_stride(layers: usize, layer_bytes: u64, tail_bytes: u64) -> u64 {
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    (2 * layers as u64 * layer_bytes + tail_bytes).div_ceil(granule) * granule
}

/// **What a pool of ring records holds on the card beside its records** ([`RingCache::records`]): the
/// zero seed its records are cleared from, one allocation of
/// [`crate::kernels::schedule::ZERO_SEED_BYTES`], in whole allocation granules as the card takes it.
/// A drafter's price counts it wherever its rings are records (2026-11-21: one card's and every pair
/// card's `tenta serve vram_parts` line read a granule past the parts for it).
#[must_use]
pub(crate) const fn records_device_bytes() -> u64 {
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    crate::kernels::qwen::allocation_bytes(crate::kernels::schedule::ZERO_SEED_BYTES as u64)
        .div_ceil(granule)
        * granule
}

enum Held {
    Buffers {
        keys: Vec<MemoryBuffer>,
        values: Vec<MemoryBuffer>,
    },
    Records {
        arena: Box<SlotArena>,
        context: Box<NativeContext>,
    },
}

/// **The memory behind a drafter's rings.** See the module note.
pub struct RingCache {
    layers: usize,
    /// One layer's keys (or values) of one ring.
    layer_bytes: u64,
    /// From one ring's region to the next in a layer's keys or values.
    stride: u64,
    held: Held,
    /// Ring takes the one byte budget could not back (`draft_skipped=no-room`).
    no_room: u64,
    /// **Rings mapped by a take and not zeroed yet** ([`Self::zero_plan`]): the card zeroes them
    /// behind its queue's work right after the take, so no byte crosses the host mapping of card
    /// memory; a ring stays here until its zeroing is enqueued ([`Self::confirm_zeroed`]).
    unzeroed: Vec<usize>,
    /// The zeros a ring's clearing is seeded from (`state_records::zero_fill`), for rings of the
    /// one byte budget.
    seed: Option<MemoryBuffer>,
    /// **The budget's bytes a ring's take leaves free** ([`Self::keep_free`]): what the target's
    /// seats still need before any ring (their recurrent states, verify shadows and the key/value
    /// blocks of their keep tails under a host store); zero for none.
    keep: u64,
}

impl RingCache {
    /// **Rings backed at the load**: `keys` and `values` a buffer a layer, regions `layer_bytes` apart.
    #[must_use]
    pub fn buffers(keys: Vec<MemoryBuffer>, values: Vec<MemoryBuffer>, layer_bytes: u64) -> Self {
        Self {
            layers: keys.len(),
            layer_bytes,
            stride: layer_bytes,
            held: Held::Buffers { keys, values },
            no_room: 0,
            unzeroed: Vec::new(),
            seed: None,
            keep: 0,
        }
    }

    /// **`rings` ring records reserved and none mapped**: each `layers` layers' keys and values of
    /// `layer_bytes` and a tail of `tail_bytes` ([`record_stride`]). Its rings are mapped without a
    /// budget until [`Self::draw_on`] names the device's.
    ///
    /// # Errors
    ///
    /// No ring or layer, or the reservation's refusal.
    pub fn records(
        native: &NativeContext,
        rings: usize,
        layers: usize,
        layer_bytes: u64,
        tail_bytes: u64,
    ) -> io::Result<Self> {
        if layers == 0 || layer_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a ring record of no layer",
            ));
        }
        let stride = record_stride(layers, layer_bytes, tail_bytes);
        let arena = SlotArena::reserve(native, rings.max(1), stride)?;
        // zeroed once here, at the drafter's load (priced by [`records_device_bytes`])
        let mut seed = MemoryBuffer::allocate(
            native,
            crate::kernels::schedule::ZERO_SEED_BYTES as u64,
            crate::memory::MemoryKind::DeviceData,
        )?;
        seed.zero()?;
        Ok(Self {
            layers,
            layer_bytes,
            stride,
            held: Held::Records {
                arena: Box::new(arena),
                context: Box::new(native.clone()),
            },
            no_room: 0,
            unzeroed: Vec::new(),
            seed: Some(seed),
            keep: 0,
        })
    }

    /// How the rings are housed.
    #[must_use]
    pub const fn mode(&self) -> RingMode {
        match self.held {
            Held::Buffers { .. } => RingMode::Buffers,
            Held::Records { .. } => RingMode::Records,
        }
    }

    /// Whether a ring is mapped only when a seat takes it.
    #[must_use]
    pub const fn on_demand(&self) -> bool {
        matches!(self.held, Held::Records { .. })
    }

    /// The address layer `layer`'s keys of region zero start at.
    #[must_use]
    pub fn key_va(&self, layer: usize) -> u64 {
        match &self.held {
            Held::Buffers { keys, .. } => keys[layer].va(),
            Held::Records { arena, .. } => arena.va() + 2 * layer as u64 * self.layer_bytes,
        }
    }

    /// The address layer `layer`'s values of region zero start at.
    #[must_use]
    pub fn value_va(&self, layer: usize) -> u64 {
        match &self.held {
            Held::Buffers { values, .. } => values[layer].va(),
            Held::Records { arena, .. } => arena.va() + (2 * layer as u64 + 1) * self.layer_bytes,
        }
    }

    /// **The buffers the rings lie in, as records arenas** `(base, stride, regions)`: a ring is the
    /// record of its region in each (every layer's keys, then every layer's values, on rings backed
    /// at the load; the one arena of every layer on rings of the one byte budget). What a transfer's
    /// resolve names a ring by.
    #[must_use]
    pub fn record_arenas(&self) -> Vec<(u64, u64, u64)> {
        match &self.held {
            Held::Buffers { keys, values } => keys
                .iter()
                .chain(values)
                .map(|buffer| {
                    (
                        buffer.va(),
                        self.stride,
                        (buffer.size() as u64).checked_div(self.stride).unwrap_or(0),
                    )
                })
                .collect(),
            Held::Records { arena, .. } => vec![(arena.va(), self.stride, arena.slots() as u64)],
        }
    }

    /// Every layer's `(keys, values)` addresses of region zero, in layer order.
    #[must_use]
    pub fn caches(&self) -> Vec<(u64, u64)> {
        (0..self.layers)
            .map(|layer| (self.key_va(layer), self.value_va(layer)))
            .collect()
    }

    /// The bytes from one ring's region to the next in a layer's keys or values.
    #[must_use]
    pub const fn stride(&self) -> u64 {
        self.stride
    }

    /// **The bytes one ring takes from the one byte budget when mapped** (its stride in whole
    /// granules of the ledger it draws on); nothing for rings backed at the load.
    #[must_use]
    pub fn record_charge(&self) -> u64 {
        match &self.held {
            Held::Buffers { .. } => 0,
            Held::Records { arena, .. } => arena.slot_charge(),
        }
    }

    /// Whether ring `ring` has memory behind it now.
    #[must_use]
    pub fn is_backed(&self, ring: usize) -> bool {
        match &self.held {
            Held::Buffers { .. } => true,
            Held::Records { arena, .. } => arena.is_mapped(ring),
        }
    }

    /// Rings with memory behind them now (every ring of [`RingMode::Buffers`]).
    #[must_use]
    pub fn backed(&self, rings: usize) -> usize {
        (0..rings).filter(|&ring| self.is_backed(ring)).count()
    }

    /// Ring takes the one byte budget could not back.
    #[must_use]
    pub const fn no_room(&self) -> u64 {
        self.no_room
    }

    /// **Puts bytes behind ring `ring`**: a mapped ring is used as it is; otherwise one record is
    /// mapped (from the budget [`Self::draw_on`] named) and zeroed. `Ok(false)` is a ring the budget
    /// or the card cannot back now, with nothing taken and the refusal counted
    /// (`draft_skipped=no-room`, printed at every power of two).
    ///
    /// # Errors
    ///
    /// A ring past the range, or a zeroing refused.
    pub fn back(&mut self, ring: usize) -> io::Result<bool> {
        let Held::Records { arena, context } = &mut self.held else {
            return Ok(true);
        };
        if arena.is_mapped(ring) {
            return Ok(true);
        }
        // a ring is optional: it never takes the bytes the target's seats still need
        let kept = arena
            .budget_free_past_a_slot()
            .is_none_or(|free| free >= self.keep);
        match if kept {
            arena.map(context, ring)
        } else {
            Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "the budget's free bytes are the target's seats' own",
            ))
        } {
            Ok(_) => {
                // the card zeroes it behind the queue's work (`zero_plan`, enqueued by the target
                // engine right after the take); a ring with no seed to zero it from is zeroed here,
                // and one that could not be is not handed out, nor kept as a spare
                if self.seed.is_some() {
                    self.unzeroed.push(ring);
                } else if let Err(error) = arena.zero(ring) {
                    let _ = arena.unmap(context, ring);
                    return Err(error);
                }
                Ok(true)
            }
            Err(error) if error.kind() == io::ErrorKind::InvalidInput => Err(error),
            // the budget's shortfall, a slot whose earlier memory is not retired yet, or the
            // driver's refusal (which shrank the budget): the seat drafts nothing
            Err(_) => {
                self.no_room += 1;
                if self.no_room.is_power_of_two() {
                    eprintln!(
                        "tenta-backend-amd draft_skipped=no-room rings={}",
                        self.no_room
                    );
                }
                Ok(false)
            }
        }
    }

    /// **Sets the budget's bytes a ring's take leaves free** (the target engine's, before each
    /// append that may take a ring): a take that would leave less is refused as the budget's
    /// shortfall (`draft_skipped=no-room`).
    pub fn keep_free(&mut self, bytes: u64) {
        self.keep = bytes;
    }

    /// **Gives back every mapped ring of `spare`** (rings no seat holds, kept mapped after their
    /// holders were done): their bytes return to the budget once the card retires them, so the caller
    /// has waited every queue that could read them. Answers the rings unmapped.
    ///
    /// # Errors
    ///
    /// A ring past the range.
    pub fn give_back(&mut self, spare: &[usize]) -> io::Result<usize> {
        let Held::Records { arena, context } = &mut self.held else {
            return Ok(0);
        };
        let mut given = 0;
        for &ring in spare {
            if arena.unmap(context, ring)? {
                given += 1;
                self.unzeroed.retain(|unzeroed| *unzeroed != ring);
            }
        }
        Ok(given)
    }

    /// **The card's zeroing of every ring a take mapped and nobody zeroed yet**
    /// (`state_records::zero_fill`), and the rings it zeroes: each ring's whole record from the
    /// seed, every byte once, the same zeros the host zeroing wrote. The rings stay flagged until
    /// [`Self::confirm_zeroed`] says the plan was enqueued, so a plan built and never run zeroes
    /// them again in the next one (a ring never written takes zeros twice, the same bits). A ring
    /// whose record is not whole copy quads is zeroed on the host here; a ring given back unmapped
    /// is dropped from the flags.
    ///
    /// # Errors
    ///
    /// A host zeroing refused.
    pub fn zero_plan(
        &mut self,
    ) -> io::Result<(Vec<crate::kernels::program::Dispatch>, Vec<usize>)> {
        let (Held::Records { arena, .. }, Some(seed)) = (&mut self.held, self.seed.as_ref()) else {
            return Ok((Vec::new(), Vec::new()));
        };
        let length = usize::try_from(self.stride).unwrap_or(usize::MAX);
        let mut plan = Vec::new();
        let mut rings = Vec::new();
        let mut on_the_host = Vec::new();
        self.unzeroed.retain(|&ring| arena.is_mapped(ring));
        for &ring in &self.unzeroed {
            match crate::kernels::schedule::zero_fill(seed.va(), arena.slot_va(ring), length) {
                Some(fill) => {
                    plan.extend(fill);
                    rings.push(ring);
                }
                None => on_the_host.push(ring),
            }
        }
        for ring in on_the_host {
            arena.zero(ring)?;
            self.unzeroed.retain(|unzeroed| *unzeroed != ring);
        }
        Ok((plan, rings))
    }

    /// **The zeroing [`Self::zero_plan`] answered for `rings` is enqueued**: they leave the flags.
    pub fn confirm_zeroed(&mut self, rings: &[usize]) {
        self.unzeroed.retain(|ring| !rings.contains(ring));
    }

    /// **Maps the rings from `ledger` from now on** (the one byte budget of the card the drafter's
    /// target pool draws on), or, for a target with none, **backs every one of `rings` now** from the
    /// card alone, as a drafter backed at its load. Every mapped ring is given back first (a drafter
    /// attaches with no seat holding a ring), so the caller has waited the card's queues.
    ///
    /// # Errors
    ///
    /// A ring the card refuses where every ring is backed now, or a ring whose earlier memory a drain
    /// has not retired yet.
    pub(crate) fn draw_on(&mut self, ledger: Option<PoolLedger>, rings: usize) -> io::Result<()> {
        let Held::Records { arena, context } = &mut self.held else {
            return Ok(());
        };
        for ring in 0..arena.slots() {
            arena.unmap(context, ring)?;
        }
        if arena.trim(context) > 0 {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "a drafter ring's earlier memory is not given back yet",
            ));
        }
        match ledger {
            Some(ledger) => arena.draw_on(ledger),
            None => {
                // all or nothing: a ring the card refuses gives back every ring this call mapped, so
                // a refused attach leaves the card as it was
                for ring in 0..rings.min(arena.slots()) {
                    if let Err(error) = arena.map(context, ring).and_then(|_| arena.zero(ring)) {
                        for mapped in 0..=ring {
                            let _ = arena.unmap(context, mapped);
                        }
                        return Err(error);
                    }
                }
            }
        }
        Ok(())
    }

    /// **Gives every ring back and draws on no ledger** (the drafter's detach, the memory plan's A12):
    /// the rings are unmapped and drained, a ring the card has not retired yet is credited to the
    /// target's account once it is ([`SlotArena::undraw`]), and the arena keeps no hold on the
    /// target's account, so the account goes with its workspace. Rings backed at the load are left.
    ///
    /// # Errors
    ///
    /// A ring that cannot be unmapped.
    pub(crate) fn undraw(&mut self) -> io::Result<()> {
        let Held::Records { arena, context } = &mut self.held else {
            return Ok(());
        };
        let mut unmapped = Ok(());
        for ring in 0..arena.slots() {
            if let Err(error) = arena.unmap(context, ring) {
                unmapped = Err(error);
            }
        }
        let _ = arena.trim(context);
        arena.undraw();
        unmapped
    }

    /// **Ring `ring`'s bytes read back**: every layer's keys of its region, then every layer's
    /// values (`layer_bytes` each), so both housings read alike (a card test's comparison).
    ///
    /// # Errors
    ///
    /// A ring with no memory behind it, or a read refused.
    #[cfg(test)]
    pub(crate) fn read_ring(&self, ring: usize) -> io::Result<Vec<u8>> {
        let bytes = usize::try_from(self.layer_bytes).map_err(io::Error::other)?;
        let mut out = vec![0_u8; 2 * self.layers * bytes];
        for part in 0..2 {
            for layer in 0..self.layers {
                let at = (part * self.layers + layer) * bytes;
                let into = &mut out[at..at + bytes];
                match &self.held {
                    Held::Buffers { keys, values } => {
                        let buffer = if part == 0 {
                            &keys[layer]
                        } else {
                            &values[layer]
                        };
                        buffer.read(ring * self.stride as usize, into)?;
                    }
                    Held::Records { arena, .. } => {
                        let offset = (2 * layer + part) as u64 * self.layer_bytes;
                        arena.read(ring, offset as usize, into)?;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Every buffer of [`RingMode::Buffers`], keys then values (a card test reads them whole).
    #[cfg(test)]
    pub(crate) fn buffers_of(&self) -> Vec<&MemoryBuffer> {
        match &self.held {
            Held::Buffers { keys, values } => keys.iter().chain(values).collect(),
            Held::Records { .. } => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RingMode, record_stride};

    /// **A ring record is every layer's keys and values and a tail, in whole granules**, and the
    /// housing follows the pool's accounting. **Mutation caught:** a record without its tail, or one
    /// rounded to pages.
    #[test]
    fn a_ring_record_holds_its_layers_and_a_tail_in_whole_granules() {
        const MIB: u64 = 1 << 20;
        // a DFlash ring of 4,096 positions of 2,048 B over five layers: 80 MiB and a tail
        assert_eq!(record_stride(5, 8 * MIB, 32 * 1024), 82 * MIB);
        // 4,608 positions: 9 MiB a layer's half
        assert_eq!(record_stride(5, 9 * MIB, 32 * 1024), 92 * MIB);
        assert_eq!(record_stride(1, MIB, 0), 2 * MIB);
        assert_eq!(
            RingMode::of(tenta_cache::one_budget::PoolMode::OneBudget),
            RingMode::Records
        );
        assert_eq!(
            RingMode::of(tenta_cache::one_budget::PoolMode::Seats),
            RingMode::Buffers
        );
    }
}
