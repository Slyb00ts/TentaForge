// =============================================================================
// File: images.rs
// Description: Image input on the text engine (ADR-0065): the rotary positions and image rows of the next pass. A pass
//              whose seats stand after an image run turns its attention layers' rotary at shifted positions (and an
//              image row at its three ids), and a pass that writes image pads takes the image rows in place of the pads'
//              embeddings. A pass with none of it is untouched: no buffer is allocated and no launch changes.
// Example: engine.set_pass_images(Some(PassImages { rope, rows, map }))?; engine.step_prompt(&rows, n, false)?;
// =============================================================================

//! **What the host layer hands over.** `rope[r]` is row `r`'s three position ids `[t, row, col]` (a text row carries its
//! rotary position three times), `rows` the image rows the pass takes (half precision, `hidden` values each) and `map[r]`
//! the image row that replaces pass row `r`'s embedding, or `u32::MAX`. The pass that follows consumes it once.
//!
//! **Modes.** With every row's three ids equal and no substitution the pass is [`RopeMode::Text`]: the ordinary rotary
//! kernel reads the shifted positions from its own buffer. Otherwise it is [`RopeMode::Image`]: the IMROPE rotary reads
//! the ids. Either way the pass is queued directly, never as a recorded decode graph (its kernels read other buffers than
//! the graphs recorded), and never as two halves.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use super::{DeviceBuffer, Engine, EngineError, Function, LoadedModule, R, e, fail, load_kernel};
use crate::emitter::kernels::imrope;

/// The sections of the Qwen 3.8 language model's IMROPE (`rope.dimension_sections` 11, 11, 10, 0).
pub const IMROPE_PAIR_SECTIONS: [u32; 3] = [11, 11, 10];

/// The rotary positions and image rows of one pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassImages {
    /// Three position ids a row.
    pub rope: Vec<[u32; 3]>,
    /// Image rows, half precision, `hidden` values each.
    pub rows: Vec<u16>,
    /// The image row a pass row takes, or `u32::MAX`.
    pub map: Vec<u32>,
}

/// How the pass in flight turns its rotary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RopeMode {
    /// The sequence positions: nothing was handed over.
    Plain,
    /// One shifted position a row.
    Text,
    /// Three ids a row and the image rows substituted.
    Image,
}

struct ImageKernels {
    rotary: Function,
    substitute: Function,
    _modules: Vec<Arc<LoadedModule>>,
}

pub(super) struct ImageBuffers {
    /// One shifted position a row (`Text`).
    pub(super) rope: DeviceBuffer,
    /// Three ids a row (`Image`).
    pub(super) ids: DeviceBuffer,
    pub(super) rows: DeviceBuffer,
    pub(super) map: DeviceBuffer,
}

/// What an engine keeps for image input; empty until the first pass that uses it.
pub(super) struct ImageSupport {
    kernels: Option<ImageKernels>,
    pub(super) buffers: Option<ImageBuffers>,
    pending: Mutex<Option<PassImages>>,
    mode: AtomicU8,
    /// The recorded decode graphs of steps whose rotary turns at shifted positions; swapped in for the plain set while such
    /// a step runs, and empty (recording nothing) until one does.
    pub(super) shifted_graphs: super::graphs::DecodeGraphSet,
}

impl ImageSupport {
    pub(super) fn new() -> Self {
        Self {
            kernels: None,
            buffers: None,
            pending: Mutex::new(None),
            mode: AtomicU8::new(0),
            shifted_graphs: super::graphs::DecodeGraphSet::new(usize::MAX),
        }
    }

    pub(super) fn mode(&self) -> RopeMode {
        match self.mode.load(Ordering::Acquire) {
            1 => RopeMode::Text,
            2 => RopeMode::Image,
            _ => RopeMode::Plain,
        }
    }

    pub(super) fn rotary(&self) -> Option<&Function> {
        self.kernels.as_ref().map(|k| &k.rotary)
    }

    pub(super) fn substitute(&self) -> Option<&Function> {
        self.kernels.as_ref().map(|k| &k.substitute)
    }
}

impl Engine {
    /// Whether the engine's rotary is the one the IMROPE sections cover: 32 pairs.
    pub fn imrope_rotary(&self) -> bool {
        self.shape.rotary_dim == 2 * IMROPE_PAIR_SECTIONS.iter().sum::<u32>() as usize
    }

    /// **Loads the image kernels and allocates the image buffers** (once), so a model that takes images charges them at the
    /// attachment and never allocates while a pass runs.
    ///
    /// # Errors
    /// A driver refusal, or an engine whose rotary is not the IMROPE's.
    pub fn prepare_images(&mut self) -> R<()> {
        if !self.imrope_rotary() {
            return Err(EngineError(
                "the rotary is not the 64 channels the IMROPE sections cover".into(),
            ));
        }
        let hidden = self.shape.hidden as usize;
        let max_rows = self.limits.max_rows;
        if self.images.kernels.is_none() {
            let target = super::target_of(&self.card)?;
            let mut keep = Vec::new();
            let rotary = load_kernel(&self.card, e(imrope::rotary_imrope_f32(target))?, &mut keep)?;
            let substitute = load_kernel(
                &self.card,
                e(imrope::substitute_rows_f32(target))?,
                &mut keep,
            )?;
            self.images.kernels = Some(ImageKernels {
                rotary,
                substitute,
                _modules: keep,
            });
        }
        if self.images.buffers.is_none() {
            let zeros = |bytes: usize| super::zeros(&self.card, bytes);
            self.images.buffers = Some(ImageBuffers {
                rope: zeros(4 * max_rows)?,
                ids: zeros(12 * max_rows)?,
                rows: zeros(2 * hidden * max_rows)?,
                map: zeros(4 * max_rows)?,
            });
        }
        Ok(())
    }

    /// **Hands the next pass its rotary positions and image rows** (`None` takes back what was handed over). The pass that
    /// follows consumes them; a pass after it is plain again.
    ///
    /// # Errors
    /// More rows than a pass, an image row that is not `hidden` values, a map entry past the rows, an image row on an
    /// engine whose pool holds E4M3 rows, or a driver refusal.
    pub fn set_pass_images(&mut self, pass: Option<PassImages>) -> R<()> {
        let Some(pass) = pass else {
            *self
                .images
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            return Ok(());
        };
        let hidden = self.shape.hidden as usize;
        let max_rows = self.limits.max_rows;
        if pass.rope.is_empty()
            || pass.rope.len() > max_rows
            || pass.map.len() != pass.rope.len()
            || !pass.rows.len().is_multiple_of(hidden)
            || pass.rows.len() / hidden > max_rows
            || pass
                .map
                .iter()
                .any(|m| *m != u32::MAX && *m as usize >= pass.rows.len() / hidden)
            || pass.rope.iter().flatten().any(|id| *id >= 1 << 31)
        {
            return Err(EngineError(
                "image rows or rotary positions that do not fit a pass of this engine".into(),
            ));
        }
        if self.kv_e4m3 && pass.map.iter().any(|m| *m != u32::MAX) {
            return Err(EngineError(
                "image rows with the E4M3 key/value cache are not built".into(),
            ));
        }
        if self.images.kernels.is_none() || self.images.buffers.is_none() {
            self.prepare_images()?;
        }
        *self
            .images
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pass);
        Ok(())
    }

    /// The mode of the pass in flight.
    pub(super) fn rope_mode(&self) -> RopeMode {
        self.images.mode()
    }

    /// **Writes the handed-over positions and rows for a pass of `rows` rows** and fixes its mode; a pass that was handed
    /// nothing is plain. Called by every word that writes a pass's rows.
    pub(super) fn write_pass_images(&self, rows: usize) -> R<()> {
        let pending = self
            .images
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let Some(pass) = pending else {
            self.images.mode.store(0, Ordering::Release);
            return Ok(());
        };
        let Some(buffers) = self.images.buffers.as_ref() else {
            return Err(EngineError("image buffers were not allocated".into()));
        };
        if pass.rope.len() != rows {
            self.images.mode.store(0, Ordering::Release);
            return Err(EngineError(format!(
                "{} rotary positions handed over for a pass of {rows} rows",
                pass.rope.len()
            )));
        }
        let words = |values: &mut dyn Iterator<Item = u32>| -> Vec<u8> {
            values.flat_map(u32::to_le_bytes).collect()
        };
        let image = pass.map.iter().any(|m| *m != u32::MAX)
            || pass
                .rope
                .iter()
                .any(|ids| ids[0] != ids[1] || ids[0] != ids[2]);
        buffers
            .rope
            .view(0, 4 * rows)
            .and_then(|v| v.write(&words(&mut pass.rope.iter().map(|ids| ids[0]))))
            .map_err(fail)?;
        if image {
            buffers
                .ids
                .view(0, 12 * rows)
                .and_then(|v| v.write(&words(&mut pass.rope.iter().flatten().copied())))
                .map_err(fail)?;
            buffers
                .map
                .view(0, 4 * rows)
                .and_then(|v| v.write(&words(&mut pass.map.iter().copied())))
                .map_err(fail)?;
            if !pass.rows.is_empty() {
                let bytes: Vec<u8> = pass.rows.iter().flat_map(|h| h.to_le_bytes()).collect();
                buffers
                    .rows
                    .view(0, bytes.len())
                    .and_then(|v| v.write(&bytes))
                    .map_err(fail)?;
            }
        }
        self.images
            .mode
            .store(if image { 2 } else { 1 }, Ordering::Release);
        Ok(())
    }
}
