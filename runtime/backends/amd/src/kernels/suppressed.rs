// =============================================================================
// File: suppressed.rs
// Description: The words no pick of a target ever answers: their list on the card and the mask over a head's rows.
// =============================================================================

//! **The words no pick of a target ever answers** (ABI 85, `decisions/ADR-0013-amendment-2026-12-17-suppressed-tokens.md`).
//!
//! A model whose file names `tokenizer.ggml.suppress_tokens` (or a release whose generation config names
//! `suppress_tokens`) carries the ids in its shape's `suppressed` block. Each target head writes those elements of
//! every row it computes to negative infinity right behind the product, before any pick, soft-cap or copy to the
//! host: so the greedy, chained, sampled and speculative picks on the card and every host pick over a copied row read
//! the same masked row, as llama.cpp's logit bias does ahead of every sampler. The mask is the drafter's
//! `F32MaskWords` (ADR-0016 amendment of 2026-12-16), no twin of it.
//!
//! Example: `let words = SuppressedWords::allocate(context, &[258_882, 258_883])?;`
//! `plan.push(words.mask(logits, rows, vocabulary));`

use super::program::{Dispatch, Program};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;

/// **A target's suppressed words on its card**: the list the mask reads, and its length.
pub(crate) struct SuppressedWords {
    list: MemoryBuffer,
    count: u32,
}

impl SuppressedWords {
    /// The list on `context`'s card, or `None` for a model that suppresses nothing.
    pub(crate) fn allocate(context: &NativeContext, ids: &[u32]) -> io::Result<Option<Self>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let count = u32::try_from(ids.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a model names more suppressed words than a count holds",
            )
        })?;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let mut list = MemoryBuffer::allocate(
            context,
            (bytes.len() as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )?;
        list.write(0, &bytes)?;
        Ok(Some(Self { list, count }))
    }

    /// **The mask over `rows` consecutive rows of `vocabulary` words at `logits`**: one workgroup a row, waiting for
    /// whatever wrote them.
    pub(crate) fn mask(&self, logits: u64, rows: usize, vocabulary: usize) -> Dispatch {
        Dispatch {
            program: Program::F32MaskWords,
            workgroups: rows as u32,
            barrier: true,
            arguments: vec![
                (0, logits),
                (8, self.list.va()),
                (16, u64::from(self.count) | ((vocabulary as u64) << 32)),
            ],
        }
    }
}
