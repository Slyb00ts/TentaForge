// =============================================================================
// File: suppressed.rs
// Description: A model's suppressed tokens on the card (ABI 85): the never-proposed mask kernel over the target head's
//              rows, so every pick of a target row and every row the host reads sees each listed logit as negative
//              infinity, as llama.cpp's sampler biases a file's `tokenizer.ggml.suppress_tokens`.
// Example: let mask = SuppressedMask::load(&card, &ids, (0, vocabulary))?; mask.apply(&logits, rows, &stream)?;
// =============================================================================

//! **One kernel, the drafter's** (ADR-0013 amendment of 2026-12-17): `dflash_mask_words_f32` writes negative infinity at
//! each listed word of a window of every row, `rows` rows of `window` logits in a row; the target's head is that window
//! over its own rows (the whole vocabulary on one card, a rank's columns of a hybrid tensor group from the rank's first
//! column). An engine whose model names no suppressed token holds no mask and launches nothing.

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::dflash as dk;
use crate::engine::{EngineError, e, fail, load_kernel, target_of, upload};

type R<T> = Result<T, EngineError>;

/// **The suppressed tokens of a model on one card**: the kernel, the uploaded list and the window it masks.
pub(crate) struct SuppressedMask {
    kernel: Function,
    list: DeviceBuffer,
    count: u32,
    /// The first vocabulary column the head's rows hold, and the columns a row holds.
    window: (u32, u32),
    _modules: Vec<Arc<LoadedModule>>,
}

impl SuppressedMask {
    /// **The mask of `ids` over rows of `window`** (`(first column, columns)`), `None` for a model that names none.
    ///
    /// # Errors
    /// The kernel's load or the list's upload.
    pub(crate) fn load(card: &Arc<Card>, ids: &[u32], window: (u32, u32)) -> R<Option<Self>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let mut keep = Vec::new();
        let kernel = load_kernel(
            card,
            e(dk::dflash_mask_words_f32(target_of(card)?))?,
            &mut keep,
        )?;
        let words: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        Ok(Some(Self {
            kernel,
            list: upload(card, &words)?,
            count: u32::try_from(ids.len()).map_err(|_| "suppressed tokens")?,
            window,
            _modules: keep,
        }))
    }

    /// **Masks `rows` rows of `logits`** on `stream`, queued behind the head's product.
    ///
    /// # Errors
    /// The launch.
    pub(crate) fn apply(&self, logits: &DeviceBuffer, rows: u32, stream: &Stream) -> R<()> {
        if rows == 0 {
            return Ok(());
        }
        let (from, window) = self.window;
        self.kernel
            .launch(
                [rows, 1, 1],
                [32, 1, 1],
                0,
                &[
                    Arg::Ptr(logits),
                    Arg::Ptr(&self.list),
                    Arg::U32(self.count),
                    Arg::U32(from),
                    Arg::U32(window),
                ],
                Some(stream),
            )
            .map_err(fail)
    }
}
