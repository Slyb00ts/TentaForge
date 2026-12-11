//! **A pass's working buffers, kept from pass to pass** (the memory contract's C1.3: one scratch, not a set allocated every
//! pass). One buffer a role, cut with the engine at what its working set prices ([`PassScratch::cut`]), so the device holds
//! the priced scratch before the first pass and a pass allocates only where it asks a role wider (a drafter's lent growth).
//! The dense and the hybrid engines keep one each.

use crate::device::{MetalBuffer, MetalDevice};
use crate::refusal::{AppleRefusal, AppleResult};

pub(crate) struct PassScratch {
    kept: Vec<Option<MetalBuffer>>,
    /// **What the scratch lets go of while a chained round is on the device** (ABI 44 group 41): a round's command
    /// buffers hold no reference to the buffers they name, so a buffer the scratch would drop (a narrower role cut wider,
    /// a pass's own buffer past a bound) is held here until every round has completed ([`Self::hold_dropped`]).
    held: Option<Vec<MetalBuffer>>,
    /// Tests: fill every kept buffer with `0xFF` (a NaN in every float) before a pass takes it, so a kernel that read what
    /// an earlier pass left would answer another row.
    #[cfg(test)]
    poison: bool,
}

impl PassScratch {
    /// A scratch of `roles` roles, none cut yet.
    pub(crate) fn new(roles: usize) -> Self {
        Self {
            kept: (0..roles).map(|_| None).collect(),
            held: None,
            #[cfg(test)]
            poison: false,
        }
    }

    /// **Cuts each `(role, bytes)` now**, at the widest the engine's working set prices it (the memory contract's C1.3: the
    /// scratch is cut once, for the widest pass, so what the device holds before the first pass is what the plan priced and
    /// no pass allocates it). A role already kept as wide is left.
    pub(crate) fn cut(
        &mut self,
        device: &MetalDevice,
        roles: impl IntoIterator<Item = (usize, u64)>,
    ) -> AppleResult<()> {
        for (role, bytes) in roles {
            let bytes = usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)?;
            let buffer = self.take(device, role, bytes)?;
            self.keep(role, buffer);
        }
        Ok(())
    }

    /// **A working buffer of `bytes` for `role`**: the kept one where it is wide enough, else a new one (which the pass
    /// keeps after it, [`Self::keep`]).
    pub(crate) fn take(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: usize,
    ) -> AppleResult<MetalBuffer> {
        let bytes = bytes.max(4);
        if let Some(kept) = self.kept.get_mut(role).and_then(Option::take) {
            if kept.byte_len() >= bytes {
                #[cfg(test)]
                let kept = self.poisoned(kept);
                return Ok(kept);
            }
            // a narrower one goes before the wider is cut, so the two are never held together (unless a round on the
            // device may still read it)
            self.retire(kept);
        }
        Ok(device.allocate(bytes)?)
    }

    /// **A working buffer of `bytes` for a role kept only up to `bound` bytes**: the kept one where the pass asks no more
    /// than the bound, else a buffer for this pass alone, the kept one staying where it is ([`Self::keep_within`] drops
    /// the pass's own after it). A role whose need grows with something other than the pass (the split attention's
    /// partials with the rows' context, a capture with the drafter's layers) is kept at a bound the working set prices,
    /// so the steps that are short enough to feel an allocation make none.
    pub(crate) fn take_within(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: usize,
        bound: u64,
    ) -> AppleResult<MetalBuffer> {
        if bytes.max(4) as u64 <= bound {
            self.take(device, role, bytes)
        } else {
            Ok(device.allocate(bytes.max(4))?)
        }
    }

    /// Keeps `buffer` as `role`'s where it is within `bound` bytes ([`Self::take_within`]); a wider one was the pass's
    /// alone and is dropped.
    pub(crate) fn keep_within(&mut self, role: usize, buffer: MetalBuffer, bound: u64) {
        if buffer.byte_len() as u64 <= bound {
            self.keep(role, buffer);
        } else {
            self.retire(buffer);
        }
    }

    /// **[`Self::take`] holding `bytes` at its start**, for the roles a pass writes from the host (its tokens, its rotary
    /// table, its image rows).
    pub(crate) fn upload(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: &[u8],
    ) -> AppleResult<MetalBuffer> {
        let mut buffer = self.take(device, role, bytes.len())?;
        buffer
            .as_bytes_mut()
            .get_mut(..bytes.len())
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(bytes);
        Ok(buffer)
    }

    /// **Cuts `role` back to `bytes`**: the kept buffer, however wide, is let go of ([`Self::hold_dropped`] honoured) and one
    /// of `bytes` kept in its place (a drafter detached: what its verifies and its capture grew is given back).
    pub(crate) fn narrow(
        &mut self,
        device: &MetalDevice,
        role: usize,
        bytes: usize,
    ) -> AppleResult<()> {
        if let Some(kept) = self.kept.get_mut(role).and_then(Option::take) {
            self.retire(kept);
        }
        let buffer = device.allocate(bytes.max(4))?;
        self.keep(role, buffer);
        Ok(())
    }

    /// The bytes of the buffer kept as `role`'s, where one is.
    pub(crate) fn role_bytes(&self, role: usize) -> Option<usize> {
        self.kept
            .get(role)
            .and_then(Option::as_ref)
            .map(MetalBuffer::byte_len)
    }

    /// **Takes the buffer kept as `role`'s**, leaving none: a buffer another holder swaps in (the DFlash drafter's two
    /// captures beside a Stream program, `hybrid::stream`), never dropped or allocated here.
    pub(crate) fn take_kept(&mut self, role: usize) -> Option<MetalBuffer> {
        self.kept.get_mut(role).and_then(Option::take)
    }

    /// Keeps `buffer` as `role`'s working buffer, the wider of it and the one kept.
    /// Tests: the buffer kept as `role`'s, where one is.
    #[cfg(test)]
    pub(crate) fn kept(&self, role: usize) -> Option<&MetalBuffer> {
        self.kept.get(role).and_then(Option::as_ref)
    }

    pub(crate) fn keep(&mut self, role: usize, buffer: MetalBuffer) {
        let Some(slot) = self.kept.get_mut(role) else {
            self.retire(buffer);
            return;
        };
        let narrower = match slot {
            Some(kept) if kept.byte_len() >= buffer.byte_len() => Some(buffer),
            _ => slot.replace(buffer),
        };
        if let Some(narrower) = narrower {
            self.retire(narrower);
        }
    }

    /// **Holds every buffer the scratch lets go of** (`hold`), until it is told the rounds on the device have
    /// completed (`!hold`, when what it held is dropped): a chained round's command buffers name the scratch's buffers
    /// without holding them.
    pub(crate) fn hold_dropped(&mut self, hold: bool) {
        if hold {
            self.held.get_or_insert_with(Vec::new);
        } else {
            self.held = None;
        }
    }

    /// Whether the scratch holds what it lets go of ([`Self::hold_dropped`]).
    pub(crate) fn holds_dropped(&self) -> bool {
        self.held.is_some()
    }

    /// Drops `buffer`, or holds it while a chained round may read it.
    fn retire(&mut self, buffer: MetalBuffer) {
        match self.held.as_mut() {
            Some(held) => held.push(buffer),
            None => drop(buffer),
        }
    }

    /// Tests: the bytes the kept buffers hold, as the device allocated them (whole pages).
    #[cfg(test)]
    pub(crate) fn kept_bytes(&self) -> usize {
        self.kept
            .iter()
            .flatten()
            .map(MetalBuffer::allocated_bytes)
            .sum()
    }

    /// Tests: the bytes `role`'s kept buffer holds, as the device allocated it.
    #[cfg(test)]
    pub(crate) fn kept_role_bytes(&self, role: usize) -> usize {
        self.kept
            .get(role)
            .and_then(Option::as_ref)
            .map_or(0, MetalBuffer::allocated_bytes)
    }

    /// Tests: poison every kept buffer before a pass takes it.
    #[cfg(test)]
    pub(crate) fn set_poison(&mut self, poison: bool) {
        self.poison = poison;
    }

    #[cfg(test)]
    fn poisoned(&self, mut kept: MetalBuffer) -> MetalBuffer {
        // never while a chained round is on the device: it may still read what the buffer holds
        if self.poison && self.held.is_none() {
            kept.as_bytes_mut().fill(0xFF);
        }
        kept
    }
}
