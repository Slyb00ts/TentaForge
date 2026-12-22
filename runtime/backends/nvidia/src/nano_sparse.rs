// =============================================================================
// File: nano_sparse.rs
// Description: Rank-local FP8 target cache for Nano sparse attention.
// Example: cache.store(layer, position, &row)?;
// =============================================================================

use crate::driver::{CLASS_GRANULE, Card, DeviceBuffer, DeviceView};
use crate::engine::EngineError;
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_tensor_parallel::nemochonk::{seat_state, sparse_backing, target_sparse_row};
use tenta_tensor_parallel::partition::{GRID_BLOCK_POSITIONS, slice_positions};

/// One rank of a single seat. The caller owns the visible prefix and must
/// invalidate the group on a failed transfer before publishing any row.
pub struct NanoSparse {
    rank: usize,
    ranks: usize,
    capacity: usize,
    stride: usize,
    planes: Option<[DeviceBuffer; 3]>,
}

impl NanoSparse {
    pub fn allocate(
        card: &Arc<Card>,
        rank: usize,
        ranks: usize,
        capacity: usize,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        free: u64,
    ) -> Result<(Self, u64), EngineError> {
        let invalid = || EngineError("invalid Nano sparse rank".into());
        let seats = seat_state(capacity, ranks).map_err(|e| EngineError(e.to_string()))?;
        let stride = seats
            .get(rank)
            .ok_or_else(invalid)?
            .positions
            .next_multiple_of(GRID_BLOCK_POSITIONS);
        let prices = sparse_backing(capacity, 0, &vec![CLASS_GRANULE; ranks], precision, None)
            .map_err(|e| EngineError(e.to_string()))?;
        let price = prices[rank].0;
        let left = price.debit(free).map_err(|e| EngineError(e.to_string()))?;
        let planes = if stride == 0 {
            None
        } else {
            Some([
                card.alloc(price.keys as usize)?,
                card.alloc(price.values as usize)?,
                card.alloc(price.index as usize)?,
            ])
        };
        Ok((
            Self {
                rank,
                ranks,
                capacity,
                stride,
                planes,
            },
            left,
        ))
    }

    fn buffers(&self) -> Result<&[DeviceBuffer; 3], EngineError> {
        self.planes
            .as_ref()
            .ok_or_else(|| EngineError("empty Nano sparse rank".into()))
    }

    pub fn store(&self, layer: usize, position: usize, row: &[u8; 640]) -> Result<(), EngineError> {
        if row.iter().any(|byte| byte & 0x7f == 0x7f) {
            return Err(EngineError("nonfinite Nano FP8 cache row".into()));
        }
        let (owner, local) = target_sparse_row(layer, position, self.capacity, self.ranks)
            .map_err(|e| EngineError(e.to_string()))?;
        if owner != self.rank {
            return Err(EngineError("wrong Nano sparse write owner".into()));
        }
        let [k, v, index] = self.buffers()?;
        k.view(local * 256, 256)?.write(&row[..256])?;
        v.view(local * 256, 256)?.write(&row[256..512])?;
        index.view(local * 128, 128)?.write(&row[512..])?;
        Ok(())
    }

    /// Return only the visible local prefix, excluding allocator padding and
    /// rejected speculative rows. Empty slices do not participate in reads.
    pub fn visible(
        &self,
        layer: usize,
        length: usize,
    ) -> Result<Option<[DeviceView<'_>; 3]>, EngineError> {
        target_sparse_row(
            layer,
            length
                .checked_sub(1)
                .ok_or_else(|| EngineError("empty Nano prefix".into()))?,
            self.capacity,
            self.ranks,
        )
        .map_err(|e| EngineError(e.to_string()))?;
        let count = slice_positions(length, self.rank, self.ranks);
        if count == 0 {
            return Ok(None);
        }
        let (_, base) = target_sparse_row(
            layer,
            self.rank * GRID_BLOCK_POSITIONS,
            self.capacity,
            self.ranks,
        )
        .map_err(|e| EngineError(e.to_string()))?;
        if count > self.stride {
            return Err(EngineError("Nano prefix exceeds slice".into()));
        }
        let [k, v, index] = self.buffers()?;
        Ok(Some([
            k.view(base * 256, count * 256)?,
            v.view(base * 256, count * 256)?,
            index.view(base * 128, count * 128)?,
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
    use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};

    #[test]
    #[ignore = "opens card 0"]
    fn sparse_prefix_excludes_rejected_rows_and_empty_slices() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
        });
        let make = |rank, free| NanoSparse::allocate(&card, rank, 4, 33, (&plan, &plan), free);
        let price = 3 * CLASS_GRANULE;
        assert!(make(0, price - 1).is_err());
        assert!(make(4, price).is_err());
        let (empty, left) = make(3, 0).unwrap();
        assert_eq!(left, 0);
        assert!(empty.visible(3, 33).unwrap().is_none());
        assert!(empty.store(3, 32, &[0; 640]).is_err());
        let (first, left) = make(0, price).unwrap();
        assert_eq!(left, 0);
        assert!(first.store(3, 16, &[0; 640]).is_err());
        assert!(first.store(4, 0, &[0; 640]).is_err());
        assert!(first.visible(3, 0).is_err());
        assert!(first.visible(3, 34).is_err());
        let (tail, _) = make(2, price).unwrap();
        assert!(tail.visible(36, 32).unwrap().is_none());
        assert!(tail.store(36, 33, &[0; 640]).is_err());
        let check = |seat: &NanoSparse, layer, n, size: usize, stamp: u8| {
            let views = seat.visible(layer, n).unwrap().unwrap();
            for (i, (view, width)) in views.iter().zip([256usize, 256, 128]).enumerate() {
                assert_eq!(view.len(), size * width);
                let mut bytes = vec![0; view.len()];
                view.read(&mut bytes).unwrap();
                assert!(bytes.iter().all(|&b| b == stamp + i as u8));
            }
        };
        let row = |stamp: u8| std::array::from_fn(|i| stamp + (i / 256) as u8);
        for p in 0..16 {
            first.store(3, p, &row(1)).unwrap();
            first.store(36, p, &row(5)).unwrap();
        }
        for offset in [0, 255, 256, 511, 512, 639] {
            for invalid in [0x7f, 0xff] {
                let mut bad = row(9);
                bad[offset] = invalid;
                assert!(first.store(3, 0, &bad).is_err());
                check(&first, 3, 16, 16, 1);
            }
        }
        check(&first, 3, 15, 15, 1);
        check(&first, 36, 33, 16, 5);
        tail.store(36, 32, &row(9)).unwrap();
        check(&tail, 36, 33, 1, 9);
        assert!(tail.visible(36, 32).unwrap().is_none());
        tail.store(36, 32, &row(12)).unwrap();
        check(&tail, 36, 33, 1, 12);
    }
}
