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

/// Internal receiver constructed only after pricing the target and seat.
struct NanoArenaUpload {
    receiver: Receiver,
    address: ContentHash,
}

impl NanoArenaUpload {
    fn open_checked<T>(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        limits: &[u64],
        check: impl FnOnce(Vec<u64>) -> Result<T, EngineError>,
    ) -> Result<(Self, T), EngineError> {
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
            let left = debit(sizes, limits).map_err(|e| e.to_string())?;
            remaining = Some(check(left).map_err(|e| e.to_string())?);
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

    fn put(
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

    fn finish(self) -> Result<NanoArenas, EngineError> {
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
    #[ignore = "reads the retained Nano Q3 target"]
    fn manifest_reservation_checks_every_rank_and_host_before_upload() {
        use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};
        use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, WeightBridges};
        let path = std::path::Path::new(tenta_test_models::path(
            "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
        ));
        let schema = ManifestProducer::decoder_binding_schema().unwrap();
        let mut original = OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::NVIDIA_REALIZATION_ID,
                WeightBridges::NONE,
            ),
        );
        assert!(ManifestProducer::admit_and_produce(
            &mut original,
            path,
            &schema
        ));
        let manifest = original.produced().unwrap().manifest();
        let modes = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
            PrecisionRoleRepr::request(
                role,
                PrecisionRoleRepr::REQUIRED,
                tenta_core_types::encoding_code::PLAN_FP8_E4M3,
                [0; 4],
            )
        });
        let mut plan = NanoSeatPlan {
            requested: modes.to_vec(),
            effective: modes.to_vec(),
            capacity: 128,
            verification: true,
        };
        for ranks in [1, 2, 4] {
            let (limits, host) = plan
                .required_bytes(manifest, &vec![u64::MAX; ranks], u64::MAX)
                .unwrap();
            assert_eq!(limits.len(), ranks);
            assert_eq!(
                plan.required_bytes(manifest, &limits, host).unwrap(),
                (limits.clone(), host)
            );
            assert!(plan.required_bytes(manifest, &limits, host - 1).is_err());
            for rank in 0..ranks {
                let mut short = limits.clone();
                short[rank] -= 1;
                assert!(plan.required_bytes(manifest, &short, host).is_err());
            }
            plan.verification = false;
            let (plain, plain_host) = plan.required_bytes(manifest, &limits, host).unwrap();
            assert!(plain[0] < limits[0]);
            assert_eq!(plain[1..], limits[1..]);
            assert_eq!(plain_host, host);
            plan.verification = true;
        }
    }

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

use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_execution_artifact::ExecutionManifest;

/// One serialized target seat. The caller budgets code and staging separately.
pub struct NanoSeatPlan {
    pub capacity: usize,
    pub verification: bool,
    pub requested: Vec<PrecisionRoleRepr>,
    pub effective: Vec<PrecisionRoleRepr>,
}

impl NanoSeatPlan {
    /// Estimate per-rank device bytes and host vector bytes for this target and seat.
    /// Refuse if any allowance is too small. The estimate excludes modules, driver
    /// overhead and transfer buffers. It allocates no device memory and does not
    /// authenticate the artifact. Upload repeats the checks with verified metadata.
    pub fn required_bytes(
        &self,
        manifest: &ExecutionManifest,
        limits: &[u64],
        host: u64,
    ) -> Result<(Vec<u64>, u64), EngineError> {
        let layout = NanoRankLayout::new(manifest, limits).map_err(error)?;
        let after_weights = debit(layout.arena_bytes(), limits)?;
        let (after, free) = NanoSession::workspace(
            manifest,
            &after_weights,
            host,
            self.capacity,
            self.verification,
            (&self.requested, &self.effective),
        )?;
        let charges = limits
            .iter()
            .zip(after)
            .map(|(&limit, left)| {
                limit
                    .checked_sub(left)
                    .ok_or("Nano reservation exceeds limit")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((
            charges,
            host.checked_sub(free)
                .ok_or("Nano host reservation exceeds limit")?,
        ))
    }
}

/// One authenticated transfer and its immutable reservation. No borrowed
/// model metadata or host pointers survive the opening call.
pub struct NanoTargetUpload {
    upload: NanoArenaUpload,
    plan: NanoSeatPlan,
    workspace: Vec<u64>,
    host: u64,
    remaining: (Vec<u64>, u64),
}

impl NanoTargetUpload {
    pub fn open(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        cards: &[Arc<Card>],
        limits: &[u64],
        host: u64,
        plan: NanoSeatPlan,
    ) -> Result<Self, EngineError> {
        let manifest = context.manifest.ok_or("missing Nano target manifest")?;
        let (upload, (workspace, remaining)) =
            NanoArenaUpload::open_checked(context, address, metadata, cards, limits, |left| {
                let remaining = NanoSession::workspace(
                    manifest,
                    &left,
                    host,
                    plan.capacity,
                    plan.verification,
                    (&plan.requested, &plan.effective),
                )?;
                Ok((left, remaining))
            })?;
        Ok(Self {
            upload,
            plan,
            workspace,
            host,
            remaining,
        })
    }

    pub fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> Result<(), EngineError> {
        self.upload.put(component, offset, bytes, hash)
    }

    pub fn finish(
        self,
        manifest: &ExecutionManifest,
    ) -> Result<(NanoSession, Vec<u64>, u64), EngineError> {
        if manifest.content_address().map_err(error)? != self.upload.address {
            return Err("wrong Nano target seal address".into());
        }
        let weights = Arc::new(self.upload.finish()?);
        let (session, left, host) = NanoSession::bind(
            weights,
            manifest,
            &self.workspace,
            self.host,
            self.plan.capacity,
            self.plan.verification,
            (&self.plan.requested, &self.plan.effective),
        )?;
        if (left.as_slice(), host) != (self.remaining.0.as_slice(), self.remaining.1) {
            return Err("Nano target reservation changed at seal".into());
        }
        Ok((session, left, host))
    }
}
