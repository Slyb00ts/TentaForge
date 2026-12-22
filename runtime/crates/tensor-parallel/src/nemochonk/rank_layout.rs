// =============================================================================
// File: rank_layout.rs
// Description: Translate authenticated Nano target intervals to rank-local arenas.
// Example: let layout = NanoRankLayout::new(target.manifest(), &[limit; 4])?;
// =============================================================================
use super::{expert_ranges, refuse};
use crate::TensorParallelResult;
use crate::partition::MAX_TENSOR_RANKS;
use std::collections::BTreeMap;
use tenta_execution_artifact::{ExecutionManifest, NEMOCHONK_PROFILE_NAME, NanoRowGeometry};

#[derive(Debug)]
struct Cut {
    end: u64,
    rank: usize,
    local: u64,
}

/// Physical destinations of a prepared Nano manifest. This maps bytes only.
/// The caller authenticates each logical leaf before splitting it for writes.
#[derive(Debug)]
pub struct NanoRankLayout {
    tensors: BTreeMap<(u32, u64), NanoRowGeometry>,
    cuts: BTreeMap<(u32, u64), Cut>,
    totals: Vec<u64>,
}

impl NanoRankLayout {
    #[cfg(test)]
    pub(super) fn upload_fixture() -> Self {
        let mut layout = Self {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![0; 2],
        };
        for (span, start, length, rank) in [(0, 0, 3, 0), (0, 3, 5, 1), (1, 0, 3, 0), (1, 64, 6, 0)]
        {
            layout.add(span, start, length, rank).unwrap();
        }
        layout
    }

    /// Each limit covers just this target arena, after reserving other work.
    pub fn new(manifest: &ExecutionManifest, limits: &[u64]) -> TensorParallelResult<Self> {
        if !(1..=MAX_TENSOR_RANKS).contains(&limits.len())
            || manifest.profile.name != NEMOCHONK_PROFILE_NAME
            || manifest.schedule_class != 7
            || manifest.tensors.len() != 1048
        {
            return Err(refuse("invalid Nano rank layout"));
        }
        let [metadata] = manifest.sections.as_slice() else {
            return Err(refuse("expected one Nano metadata section"));
        };
        manifest.encode().map_err(|e| refuse(&e.to_string()))?;
        let mut layout = Self {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![0; limits.len()],
        };
        let mut banks = 0;
        for tensor in &manifest.tensors {
            let geometry = tensor
                .nano_row_geometry()
                .map_err(|e| refuse(&e.to_string()))?;
            if layout
                .tensors
                .insert((tensor.span, tensor.offset), geometry)
                .is_some()
            {
                return Err(refuse("duplicate Nano tensor address"));
            }
            if tensor.name.ends_with("_exps.weight") {
                let rows = match tensor.dimensions.as_slice() {
                    [4096, 768, 512] | [4096, 768, 512, 1] => 768,
                    [768, 4096, 512] | [768, 4096, 512, 1] => 4096,
                    _ => return Err(refuse("invalid Nano expert bank")),
                };
                let ranges = expert_ranges(rows, geometry.stride, tensor.length, limits.len())?;
                for (rank, part) in ranges.into_iter().enumerate() {
                    let start = tensor
                        .offset
                        .checked_add(part.start)
                        .ok_or_else(|| refuse("Nano rank source overflow"))?;
                    layout.add(tensor.span, start, part.end - part.start, rank)?;
                }
                banks += 1;
            } else {
                layout.add(tensor.span, tensor.offset, tensor.length, 0)?;
            }
        }
        if banks != 56 {
            return Err(refuse("incomplete Nano expert schedule"));
        }
        layout.add(metadata.span, metadata.offset, metadata.length, 0)?;
        if layout
            .totals
            .iter()
            .zip(limits)
            .any(|(need, available)| need > available)
        {
            return Err(refuse("Nano rank exceeds arena allowance"));
        }
        Ok(layout)
    }

    fn add(&mut self, span: u32, start: u64, length: u64, rank: usize) -> TensorParallelResult<()> {
        let end = start
            .checked_add(length)
            .filter(|&v| v > start)
            .ok_or_else(|| refuse("invalid Nano source interval"))?;
        if self
            .cuts
            .range((span, 0)..(span, end))
            .next_back()
            .is_some_and(|(_, prev)| prev.end > start)
        {
            return Err(refuse("overlapping Nano source intervals"));
        }
        let cursor = self
            .totals
            .get_mut(rank)
            .ok_or_else(|| refuse("invalid Nano rank"))?;
        let local = cursor
            .checked_next_multiple_of(256)
            .ok_or_else(|| refuse("Nano alignment overflow"))?;
        *cursor = local
            .checked_add(length)
            .ok_or_else(|| refuse("Nano arena overflow"))?;
        self.cuts.insert((span, start), Cut { end, rank, local });
        Ok(())
    }

    #[must_use]
    pub fn arena_bytes(&self) -> &[u64] {
        &self.totals
    }

    /// Deliver an already authenticated logical range to rank-local destinations.
    /// Check the entire range before the first write. A destination failure
    /// stops the transfer immediately. The caller must discard the partial load.
    pub fn write_verified(
        &self,
        span: u32,
        offset: u64,
        data: &[u8],
        mut put: impl FnMut(usize, u64, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if data.is_empty() {
            return Err("empty Nano transfer".into());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or("Nano transfer offset overflow")?;
        let mut cursor = offset;
        while cursor < end {
            let (_, _, remaining) = self.locate(span, cursor).map_err(|e| e.to_string())?;
            cursor += remaining.min(end - cursor);
        }
        let mut cursor = offset;
        let mut rest = data;
        while !rest.is_empty() {
            let (rank, local, remaining) = self.locate(span, cursor).map_err(|e| e.to_string())?;
            let n = rest
                .len()
                .min(usize::try_from(remaining).unwrap_or(usize::MAX));
            let (part, tail) = rest.split_at(n);
            put(rank, local, part)?;
            cursor += n as u64;
            rest = tail;
        }
        Ok(())
    }

    /// Bind an exact tensor start, never a metadata address or an interior byte.
    pub fn geometry(&self, span: u32, start: u64) -> TensorParallelResult<NanoRowGeometry> {
        self.tensors
            .get(&(span, start))
            .copied()
            .ok_or_else(|| refuse("unknown Nano tensor address"))
    }

    /// Return the rank, local byte offset and byte count of complete rows for
    /// one device launch. An expert range spanning owners must be split first.
    pub fn locate_rows(
        &self,
        span: u32,
        start: u64,
        first: u64,
        count: u64,
    ) -> TensorParallelResult<(usize, u64, u64)> {
        let geometry = self.geometry(span, start)?;
        if count == 0 || first >= geometry.rows || count > geometry.rows - first {
            return Err(refuse("invalid Nano row range"));
        }
        // Construction validated rows * stride and the end of each tensor.
        let (rank, local, remaining) = self.locate(span, start + first * geometry.stride)?;
        let bytes = count * geometry.stride;
        if bytes > remaining {
            return Err(refuse("Nano rows cross a rank boundary"));
        }
        Ok((rank, local, bytes))
    }

    /// Rank, local offset and contiguous bytes left in this interval.
    pub fn locate(&self, span: u32, offset: u64) -> TensorParallelResult<(usize, u64, u64)> {
        let (&(_, start), cut) = self
            .cuts
            .range((span, 0)..=(span, offset))
            .next_back()
            .filter(|(_, c)| offset < c.end)
            .ok_or_else(|| refuse("unmapped Nano byte"))?;
        Ok((cut.rank, cut.local + (offset - start), cut.end - offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_requests_stay_inside_one_tensor_and_one_owner() {
        let mut layout = NanoRankLayout {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![0; 2],
        };
        let row = NanoRowGeometry {
            ggml_type: 14,
            columns: 256,
            rows: 5,
            stride: 210,
        };
        layout.tensors.insert((1, 256), row);
        layout.add(1, 256, 420, 0).unwrap();
        layout.add(1, 676, 630, 1).unwrap();
        layout.add(1, 1306, 32, 1).unwrap();
        assert_eq!(layout.geometry(1, 256).unwrap(), row);
        assert_eq!(layout.locate_rows(1, 256, 0, 2).unwrap(), (0, 0, 420));
        assert_eq!(layout.locate_rows(1, 256, 2, 3).unwrap(), (1, 0, 630));
        assert_eq!(layout.locate_rows(1, 256, 4, 1).unwrap(), (1, 420, 210));
        for (first, count) in [(0, 0), (1, 2), (4, 2), (5, 1), (u64::MAX, 1), (1, u64::MAX)] {
            assert!(layout.locate_rows(1, 256, first, count).is_err());
        }
        for (span, start) in [(0, 256), (1, 257), (1, 676), (1, 1306)] {
            assert!(layout.locate_rows(span, start, 0, 1).is_err());
        }
    }

    #[test]
    fn exact_edges_padding_and_foreign_spans_are_distinct() {
        let mut layout = NanoRankLayout {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![0; 2],
        };
        layout.add(0, 100, 19, 0).unwrap();
        layout.add(0, 119, 41, 1).unwrap();
        layout.add(1, 100, 31, 0).unwrap();
        assert_eq!(layout.arena_bytes(), [287, 41]);
        assert_eq!(layout.locate(0, 118).unwrap(), (0, 18, 1));
        assert_eq!(layout.locate(0, 119).unwrap(), (1, 0, 41));
        assert_eq!(layout.locate(1, 119).unwrap(), (0, 275, 12));
        for (span, offset) in [(0, 99), (0, 160), (1, 99), (1, 131), (2, 120)] {
            assert!(layout.locate(span, offset).is_err());
        }
        for (start, bytes) in [
            (99, 2),
            (100, 19),
            (119, 1),
            (149, 99),
            (99, 62),
            (0, 0),
            (u64::MAX, 1),
        ] {
            assert!(layout.add(0, start, bytes, 1).is_err());
        }
        assert_eq!(layout.arena_bytes(), [287, 41]);
    }

    #[test]
    fn verified_ranges_check_gaps_before_writing_and_stop_at_the_first_sink_error() {
        let mut layout = NanoRankLayout {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![0; 3],
        };
        layout.add(0, 10, 4, 0).unwrap();
        layout.add(0, 14, 3, 1).unwrap();
        layout.add(0, 17, 1, 2).unwrap();
        layout.add(0, 19, 3, 0).unwrap();
        let data = [1, 2, 3, 4, 5, 6];
        for (off, count) in [(12, 0), (13, 6), (18, 1), (u64::MAX, 1)] {
            assert!(
                layout
                    .write_verified(0, off, &data[..count], |_, _, _| panic!("unexpected write"))
                    .is_err()
            );
        }
        let mut writes = Vec::new();
        let mut transfer = |fail| {
            writes.clear();
            layout.write_verified(0, 12, &data, |rank, local, part| {
                writes.push((rank, local, part.to_vec()));
                if fail && rank == 1 {
                    return Err("destination refused".into());
                }
                Ok(())
            })?;
            Ok::<_, String>(writes.clone())
        };
        assert_eq!(
            transfer(false).unwrap(),
            [(0, 2, vec![1, 2]), (1, 0, vec![3, 4, 5]), (2, 0, vec![6])]
        );
        assert_eq!(transfer(true).unwrap_err(), "destination refused");
        assert_eq!(writes.len(), 2);
    }

    #[test]
    fn an_alignment_or_length_overflow_cannot_advance_a_rank() {
        let mut layout = NanoRankLayout {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![u64::MAX, u64::MAX - 255],
        };
        assert!(layout.add(0, 0, 1, 0).is_err());
        assert!(layout.add(0, 0, 256, 1).is_err());
        assert!(layout.add(0, 0, 1, 2).is_err());
        assert!(layout.cuts.is_empty());
        assert_eq!(layout.arena_bytes(), [u64::MAX, u64::MAX - 255]);
    }
}
