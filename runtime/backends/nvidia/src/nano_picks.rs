// =============================================================================
// File: nano_picks.rs
// Description: The scores of a Nano pass on the coordinator: the model's suppressed tokens masked, then picked there or read by the host.
// Example: let record = picks.greedy()?;
// =============================================================================

use super::{MODEL, error};
use crate::driver::{Arg, DeviceBuffer, Function, LoadedModule, Stream, StreamKind};
use crate::emitter::kernels::greedy_pick::{greedy_pick_f32, launch_config};
use crate::engine::{EngineError, e, load_kernel, target_of};
use crate::sampled_picker::SampledPicker;
use crate::suppressed::SuppressedMask;
use std::sync::{Arc, Mutex, PoisonError};
use tenta_device::plugin::repr::SamplingParamsRepr;

/// The records, the parameters and the token list. Each is far below a page and the driver keeps them in one granule.
pub(super) const WORK: usize = 4096;
/// The bytes of a greedy record: `GreedyPickRepr`.
const RECORD: usize = 16;
const COLUMNS: u32 = MODEL.vocabulary as u32;

/// The picks over one row of scores, which lies in the projections' scratch and stands until the next pass.
pub(super) struct CardPicks {
    scores: DeviceBuffer,
    greedy: Function,
    record: DeviceBuffer,
    sampler: SampledPicker,
    mask: Option<SuppressedMask>,
    /// It takes its turn after the default stream, which every projection runs on. The lock keeps the picks `Sync`.
    stream: Mutex<Stream>,
    _modules: Vec<Arc<LoadedModule>>,
}

impl CardPicks {
    /// `scores` is an alias of the projections' scratch, whose owner outlives the picks.
    pub(super) fn bind(scores: DeviceBuffer) -> Result<Self, EngineError> {
        if scores.len() != 4 * MODEL.vocabulary {
            return Err("invalid Nano score row".into());
        }
        let card = scores.card();
        let target = target_of(card)?;
        let mut modules = Vec::new();
        Ok(Self {
            greedy: load_kernel(card, e(greedy_pick_f32(target))?, &mut modules)?,
            record: card.alloc(RECORD)?,
            sampler: SampledPicker::new(card, target, 1)?,
            mask: None,
            stream: Mutex::new(card.create_stream(StreamKind::blocking())?),
            _modules: modules,
            scores,
        })
    }

    /// The tokens that no later pick answers.
    pub(super) fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.mask = SuppressedMask::load(self.scores.card(), tokens, (0, COLUMNS))?;
        Ok(())
    }

    /// Mask the scores that a pass queued.
    pub(super) fn mask(&self) -> Result<(), EngineError> {
        match &self.mask {
            Some(mask) => {
                let stream = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
                mask.apply(&self.scores, 1, &stream)
            }
            None => Ok(()),
        }
    }

    /// Wait for the greedy pick, as the words of `GreedyPickRepr`.
    pub(super) fn greedy(&self) -> Result<[u32; 4], EngineError> {
        let launch = launch_config(1).ok_or("Nano greedy launch")?;
        let args = [
            Arg::Ptr(&self.scores),
            Arg::Ptr(&self.record),
            Arg::U32(COLUMNS),
        ];
        self.greedy
            .launch(launch.grid, launch.block, 0, &args, None)
            .map_err(error)?;
        let mut bytes = [0; RECORD];
        self.record.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        Ok(std::array::from_fn(|i| u32::from_le_bytes(words[i])))
    }

    /// Wait for the draw under `params`, as the words of `SampledPickRepr`.
    pub(super) fn sampled(&self, params: SamplingParamsRepr) -> Result<[u32; 4], EngineError> {
        let stream = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
        let picks = self
            .sampler
            .pick(&stream, &self.scores, COLUMNS, &[(0, params)])?;
        picks
            .first()
            .copied()
            .ok_or_else(|| "missing Nano draw".into())
    }

    /// Wait for the whole row.
    pub(super) fn read(&self) -> Result<Vec<f32>, EngineError> {
        let mut bytes = vec![0; self.scores.len()];
        self.scores.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        Ok(words.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
}
