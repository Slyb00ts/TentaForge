// =============================================================================
// File: nano_state.rs
// Description: One rank's compact GDP matrices and convolution histories.
// Example: let [matrix, history] = seat.layer(original_layer)?;
// =============================================================================

use crate::driver::{Card, DeviceBuffer, DeviceView};
use crate::engine::EngineError;
use std::sync::Arc;
use tenta_tensor_parallel::nemochonk::NanoGdpLayout;

struct Image {
    matrix: DeviceBuffer,
    history: DeviceBuffer,
}

impl Image {
    fn new(card: &Arc<Card>, layout: &NanoGdpLayout) -> Result<Self, EngineError> {
        let [matrix, history] = layout.lengths();
        Ok(Self {
            matrix: card.alloc(matrix)?,
            history: card.alloc(history)?,
        })
    }

    fn clear(&self) -> Result<(), EngineError> {
        self.matrix.fill(0)?;
        self.history.fill(0)?;
        self.matrix.card().synchronize()?;
        Ok(())
    }

    fn copy_from(&self, source: &Self) -> Result<(), EngineError> {
        self.matrix.copy_from(&source.matrix, self.matrix.len())?;
        self.history
            .copy_from(&source.history, self.history.len())?;
        self.matrix.card().synchronize()?;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Ready,
    Verifying(usize),
    Failed,
}

/// One synchronous seat. The caller must fence the entire group after a
/// stateful failure. The sparse planes, draft and position ledger are owned
/// by that caller. All work on these images uses the default stream.
pub struct NanoState {
    layout: NanoGdpLayout,
    live: Image,
    checkpoint: Option<Image>,
    phase: Phase,
}

impl NanoState {
    pub(crate) fn invalidate(&mut self) {
        self.phase = Phase::Failed;
    }

    pub(crate) fn belongs_to(&self, card: &Arc<Card>) -> bool {
        Arc::ptr_eq(self.live.matrix.card(), card)
    }

    /// Reserve the checkpoint with the live image. The allowance is for GDP
    /// alone and uses the allocator's granule. Return the unused allowance.
    pub fn allocate(
        card: &Arc<Card>,
        layout: NanoGdpLayout,
        verify: bool,
        free: u64,
    ) -> Result<(Self, u64), EngineError> {
        let left = layout
            .debit(free, crate::driver::CLASS_GRANULE, 1, u64::from(verify))
            .map_err(|e| EngineError(e.to_string()))?;
        let live = Image::new(card, &layout)?;
        let checkpoint = verify.then(|| Image::new(card, &layout)).transpose()?;
        live.clear()?;
        Ok((
            Self {
                layout,
                live,
                checkpoint,
                phase: Phase::Ready,
            },
            left,
        ))
    }

    /// The original layer selects both planes. No sparse layer aliases a GDP layer.
    pub fn layer(&self, layer: usize) -> Result<[DeviceView<'_>; 2], EngineError> {
        if self.phase == Phase::Failed {
            return Err("failed Nano GDP seat".into());
        }
        let [m, h] = self
            .layout
            .ranges(layer)
            .map_err(|e| EngineError(e.to_string()))?;
        Ok([
            self.live.matrix.view(m.start, m.len())?,
            self.live.history.view(h.start, h.len())?,
        ])
    }

    /// Start verification at the caller's committed position.
    pub fn save(&mut self, position: usize) -> Result<(), EngineError> {
        if self.phase != Phase::Ready {
            return Err("Nano GDP checkpoint unavailable".into());
        }
        let saved = self
            .checkpoint
            .as_ref()
            .ok_or("unfunded Nano GDP checkpoint")?;
        self.phase = Phase::Failed;
        saved.copy_from(&self.live)?;
        self.phase = Phase::Verifying(position);
        Ok(())
    }

    /// Restore the exact boundary before replaying accepted rows and the correction.
    pub fn restore(&mut self, position: usize) -> Result<(), EngineError> {
        if self.phase != Phase::Verifying(position) {
            return Err("wrong Nano GDP boundary".into());
        }
        self.phase = Phase::Failed;
        self.live.copy_from(
            self.checkpoint
                .as_ref()
                .ok_or("missing Nano GDP checkpoint")?,
        )?;
        self.phase = Phase::Ready;
        Ok(())
    }

    /// Keep all evaluated rows only after the group accepts the entire run.
    pub fn accept_all(&mut self, position: usize) -> Result<(), EngineError> {
        if self.phase != Phase::Verifying(position) {
            return Err("wrong Nano GDP boundary".into());
        }
        self.phase = Phase::Failed;
        self.live.matrix.card().synchronize()?;
        self.phase = Phase::Ready;
        Ok(())
    }

    /// Prepare a retired seat for an independent prefix.
    pub fn reset(&mut self) -> Result<(), EngineError> {
        if self.phase != Phase::Ready {
            return Err("cannot clear active or failed Nano GDP seat".into());
        }
        self.phase = Phase::Failed;
        self.live.clear()?;
        self.phase = Phase::Ready;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{CLASS_GRANULE, Driver};

    #[test]
    #[ignore = "opens card 0"]
    fn checkpoint_restores_both_planes_and_retirement_clears_the_seat() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let layout = NanoGdpLayout::for_ranks(1).unwrap().remove(0);
        let budget = 32 * CLASS_GRANULE;
        assert!(NanoState::allocate(&card, layout.clone(), true, budget - 1).is_err());
        let (mut plain, left) = NanoState::allocate(&card, layout.clone(), false, budget).unwrap();
        assert_eq!(left, budget / 2);
        assert!(plain.save(0).is_err());
        plain.reset().unwrap();
        drop(plain);
        let (mut seat, left) = NanoState::allocate(&card, layout, true, budget).unwrap();
        assert_eq!(left, 0);
        let stamp = |state: &NanoState, seed: u8, write: bool| {
            for layer in 0..40 {
                if matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36) {
                    assert!(state.layer(layer).is_err());
                    continue;
                }
                for (plane, view) in state.layer(layer).unwrap().iter().enumerate() {
                    let byte = if seed == 0 {
                        0
                    } else {
                        seed + (2 * layer + plane) as u8
                    };
                    let mut data = vec![byte; view.len()];
                    if write {
                        view.write(&data).unwrap();
                    } else {
                        data.fill(!byte);
                        view.read(&mut data).unwrap();
                        assert!(data.iter().all(|&b| b == byte));
                    }
                }
            }
        };
        stamp(&seat, 0, false);
        stamp(&seat, 1, true);
        seat.save(17).unwrap();
        stamp(&seat, 100, true);
        assert!(seat.save(18).is_err());
        assert!(seat.accept_all(18).is_err());
        assert!(seat.restore(18).is_err());
        assert!(seat.reset().is_err());
        stamp(&seat, 100, false);
        seat.restore(17).unwrap();
        stamp(&seat, 1, false);
        seat.save(17).unwrap();
        stamp(&seat, 100, true);
        seat.accept_all(17).unwrap();
        assert!(seat.restore(17).is_err());
        stamp(&seat, 100, false);
        seat.reset().unwrap();
        stamp(&seat, 0, false);
    }
}
