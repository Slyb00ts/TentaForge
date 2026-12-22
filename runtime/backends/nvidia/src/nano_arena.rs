// =============================================================================
// File: nano_arena.rs
// Description: Authenticated Nano target writes into private CUDA rank arenas.
// Example: let weights = upload.finish()?;
// =============================================================================

use crate::driver::{CLASS_GRANULE, Card, DeviceBuffer, DeviceView};
use crate::engine::EngineError;
use std::sync::Arc;
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_METADATA, MAX_CHUNK_BYTES, ResidentMetadataContext, chunk_hash,
};
use tenta_tensor_parallel::nemochonk::{NanoRankLayout, NanoUpload};

type Writer = fn(&mut Vec<DeviceBuffer>, usize, u64, &[u8]) -> Result<(), String>;
type Receiver = NanoUpload<'static, Vec<DeviceBuffer>, Writer>;

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

fn debit(bytes: &[u64], limits: &[u64]) -> Result<Vec<u64>, EngineError> {
    if bytes.len() != limits.len() {
        return Err("wrong Nano arena count".into());
    }
    bytes
        .iter()
        .zip(limits)
        .map(|(&length, &limit)| {
            length
                .checked_next_multiple_of(CLASS_GRANULE)
                .and_then(|price| limit.checked_sub(price))
                .ok_or_else(|| EngineError("Nano arena exceeds its rank allowance".into()))
        })
        .collect()
}

/// Only covers target arenas. The caller has already reserved modules, scratch,
/// recurrence and cache independently. Metadata and its load pins are borrowed
/// for the opening call only.
pub struct NanoArenaUpload {
    receiver: Receiver,
    address: ContentHash,
}

impl NanoArenaUpload {
    pub fn open(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        limits: &[u64],
    ) -> Result<(Self, Vec<u64>), EngineError> {
        if cards.len() != limits.len()
            || cards.iter().enumerate().any(|(i, c)| {
                cards[..i]
                    .iter()
                    .any(|other| other.info().ordinal == c.info().ordinal)
            })
        {
            return Err("invalid Nano arena card set".into());
        }
        let mut remaining = None;
        let writer: Writer = |destinations, rank, offset, bytes| {
            let at = usize::try_from(offset).map_err(|e| e.to_string())?;
            destinations
                .get(rank)
                .ok_or("missing Nano rank")?
                .view(at, bytes.len())
                .and_then(|view| view.write(bytes))
                .map_err(|e| e.to_string())
        };
        let mut receiver = NanoUpload::open(context, address, metadata, limits, writer, |layout| {
            let sizes = layout.arena_bytes();
            remaining = Some(debit(sizes, limits).map_err(|e| e.to_string())?);
            cards
                .iter()
                .zip(sizes)
                .map(|(card, &length)| {
                    let size = usize::try_from(length).map_err(|e| e.to_string())?;
                    let buffer = card.alloc(size).map_err(|e| e.to_string())?;
                    buffer.fill(0).map_err(|e| e.to_string())?;
                    card.synchronize().map_err(|e| e.to_string())?;
                    Ok(buffer)
                })
                .collect()
        })
        .map_err(error)?;
        for (i, piece) in metadata.chunks(MAX_CHUNK_BYTES).enumerate() {
            receiver
                .put(
                    COMPONENT_METADATA,
                    (i * MAX_CHUNK_BYTES) as u64,
                    piece,
                    &chunk_hash(piece).map_err(error)?,
                )
                .map_err(error)?;
        }
        Ok((
            Self {
                address: address.clone(),
                receiver: receiver.into_payload().map_err(error)?,
            },
            remaining.ok_or("missing Nano arena price")?,
        ))
    }

    pub fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> Result<(), EngineError> {
        self.receiver
            .put(component, offset, bytes, hash)
            .map_err(error)
    }

    pub fn finish(self) -> Result<NanoArenas, EngineError> {
        let (layout, buffers) = self.receiver.finish().map_err(error)?;
        for buffer in &buffers {
            buffer.card().synchronize()?;
        }
        Ok(NanoArenas {
            layout,
            buffers,
            address: self.address,
        })
    }
}

/// Only a complete, authenticated load can expose a rank-local view.
pub struct NanoArenas {
    layout: NanoRankLayout,
    address: ContentHash,
    buffers: Vec<DeviceBuffer>,
}

impl NanoArenas {
    pub fn layout(&self) -> &NanoRankLayout {
        &self.layout
    }

    /// Copy an authenticated interval without granting write access to weights.
    pub fn read(&self, span: u32, offset: u64, output: &mut [u8]) -> Result<usize, EngineError> {
        let (rank, view) = self.view(span, offset, output.len())?;
        view.read(output)?;
        Ok(rank)
    }

    fn view(
        &self,
        span: u32,
        offset: u64,
        length: usize,
    ) -> Result<(usize, DeviceView<'_>), EngineError> {
        let (rank, local, available) = self.layout.locate(span, offset).map_err(error)?;
        if length == 0 || length as u64 > available {
            return Err("Nano view crosses a rank cut".into());
        }
        Ok((
            rank,
            self.buffers[rank].view(usize::try_from(local).map_err(error)?, length)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn charge_each_rank_before_allocating_any_arena() {
        let g = CLASS_GRANULE;
        let sizes = [g + 1, 2 * g, 1];
        assert_eq!(debit(&sizes, &[2 * g, 2 * g + 1, g]).unwrap(), [0, 1, 0]);
        for rank in 0..3 {
            let mut limits = [2 * g, 2 * g, g];
            limits[rank] -= 1;
            assert!(debit(&sizes, &limits).is_err());
        }
        assert!(debit(&[u64::MAX], &[u64::MAX]).is_err());
        assert!(debit(&sizes, &[3 * g]).is_err());
    }
}

#[path = "nano_products.rs"]
mod products;
pub use products::{NanoFeedForward, Projection};

#[path = "nano_experts.rs"]
mod routed;
pub use routed::NanoExperts;

#[path = "nano_operators.rs"]
mod operators;
pub use operators::{NanoOperators, NanoSession};
