// =============================================================================
// File: stream/embed.rs
// Description: The first rows of the residual stream: the host decodes a token's row of the word table once, and the card
//              copies it into the stream's other branches.
// Example: engine.put_embedded(rows)?;
// =============================================================================

use super::{NvidiaStreamEngine, R, StreamEngineShape, wide_rows};
use crate::driver::{Card, Event, PinnedBuffer};
use crate::engine::{EngineLimits, StepRow, fail};
use std::sync::{Arc, Mutex, PoisonError};

/// The page that the rows of a pass leave the host from, as long as the widest pass, and the end of its last upload.
pub(crate) struct EmbeddedRows(Mutex<(PinnedBuffer, Event)>);

/// The bytes of an engine's page, one branch of the widest pass; `None` on a span's later stage.
pub(super) fn page_bytes(shape: &StreamEngineShape, limits: &EngineLimits) -> Option<usize> {
    let rows = wide_rows(limits).1;
    shape
        .first_stage()
        .then(|| rows * shape.engine.hidden as usize * 4)
}

impl EmbeddedRows {
    /// The page of an engine that embeds: a span's later stage reads its stream from the stage before (`stream::span`).
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn new(
        card: &Arc<Card>,
        shape: &StreamEngineShape,
        limits: &EngineLimits,
    ) -> R<Option<Self>> {
        let Some(bytes) = page_bytes(shape, limits) else {
            return Ok(None);
        };
        let page = card.alloc_pinned(bytes).map_err(fail)?;
        let sent = card.create_event().map_err(fail)?;
        Ok(Some(Self(Mutex::new((page, sent)))))
    }
}

impl NvidiaStreamEngine {
    /// **Each row's embedding, put into every branch of the stream** ahead of what the engine's stream is given next. It
    /// waits for the upload of the pass before alone.
    ///
    /// # Errors
    /// A token past the word table, before any effect, or a driver refusal.
    pub(super) fn put_embedded(&self, rows: &[StepRow]) -> R<()> {
        let Some(EmbeddedRows(held)) = &self.embedded else {
            return Ok(());
        };
        let (page, sent) = &mut *held.lock().unwrap_or_else(PoisonError::into_inner);
        sent.synchronize().map_err(fail)?;
        let width = self.shape.engine.hidden as usize * 4;
        let branches = self.shape.branches as usize;
        let mut values = vec![0_f32; width / 4];
        let mut bytes = vec![0; width];
        for (at, row) in rows.iter().enumerate() {
            self.embedding_row(row.token, &mut values)?;
            for (value, bytes) in values.iter().zip(bytes.as_chunks_mut::<4>().0) {
                *bytes = value.to_le_bytes();
            }
            page.copy_in(at * width, &bytes).map_err(fail)?;
        }
        let pitch = width * branches;
        let to = |branch: usize| {
            let from = branch * width;
            let stream = &self.buffers.stream;
            stream.view(from, rows.len() * pitch - from).map_err(fail)
        };
        let first = to(0)?;
        first
            .write_rows_async(page, 0, (width, rows.len(), width, pitch), &self.stream)
            .map_err(fail)?;
        sent.record(Some(&self.stream)).map_err(fail)?;
        // the branches that are there go into as many others at once
        let mut filled = 1;
        while filled < branches {
            let more = filled.min(branches - filled);
            first
                .copy_rows_to_async(
                    &to(filled)?,
                    (more * width, rows.len(), pitch),
                    &self.stream,
                )
                .map_err(fail)?;
            filled += more;
        }
        Ok(())
    }
}
