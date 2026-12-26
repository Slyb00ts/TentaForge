// =============================================================================
// File: rank_layout.rs
// Description: Translate authenticated Nano target intervals to rank-local arenas.
// Example: let layout = NanoRankLayout::new(target.manifest(), &[limit; 4])?;
// =============================================================================
use super::{ExpertShares, refuse};
use crate::TensorParallelResult;
use crate::partition::MAX_TENSOR_RANKS;
use std::collections::BTreeMap;
use tenta_execution_artifact::{
    ExecutionManifest, NEMOCHONK_PROFILE_NAME, NanoMtpHead, NanoRowGeometry,
};

/// The token embeddings.
const TOKEN_ROWS: &str = "token_embd.weight";

#[derive(Debug)]
struct Cut {
    end: u64,
    /// The rank and the offset in its arena, or `None` for bytes that no rank holds.
    place: Option<(usize, u64)>,
}

/// Who holds a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Holder {
    One(usize),
    /// Every rank its share of the experts.
    Shares,
    /// The first two ranks half of the rows each, the first half on the first.
    Halves,
    Nobody,
}

/// Physical destinations of a prepared Nano manifest. This maps bytes only.
/// The caller authenticates each logical leaf before splitting it for writes.
#[derive(Debug)]
pub struct NanoRankLayout {
    tensors: BTreeMap<(u32, u64), NanoRowGeometry>,
    cuts: BTreeMap<(u32, u64), Cut>,
    totals: Vec<u64>,
    /// The bytes of the arena beside the ranks', where a layout has one.
    aside: Option<u64>,
}

impl NanoRankLayout {
    fn empty(ranks: usize) -> Self {
        Self {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![0; ranks],
            aside: None,
        }
    }

    #[cfg(test)]
    pub(super) fn upload_fixture() -> Self {
        let mut layout = Self::empty(2);
        for (span, start, length, rank) in [(0, 0, 3, 0), (0, 3, 5, 1), (1, 0, 3, 0), (1, 64, 6, 0)]
        {
            layout.add(span, start, length, Some(rank)).unwrap();
        }
        layout
    }

    /// Each limit covers just this target arena, after reserving other work.
    pub fn new(manifest: &ExecutionManifest, limits: &[u64]) -> TensorParallelResult<Self> {
        let shares = ExpertShares::equal(limits.len())?;
        Self::place(manifest, limits, &shares, None, |name| {
            Ok(if name.ends_with("_exps.weight") {
                Holder::Shares
            } else {
                Holder::One(0)
            })
        })
    }

    /// [`Self::new`] with the experts in `shares` and the token embeddings in an arena beside the ranks', for a backend that keeps
    /// them in host memory: a step reads one row of theirs a token. That arena goes by the number behind the last rank's
    /// and has [`Self::aside_bytes`].
    ///
    /// # Errors
    /// Shares of other ranks, or as [`Self::new`].
    pub fn with_shares(
        manifest: &ExecutionManifest,
        limits: &[u64],
        shares: &ExpertShares,
    ) -> TensorParallelResult<Self> {
        Self::place(manifest, limits, shares, Some(0), |name| {
            Ok(match name {
                TOKEN_ROWS => Holder::One(limits.len()),
                name if name.ends_with("_exps.weight") => Holder::Shares,
                _ => Holder::One(0),
            })
        })
    }

    /// [`Self::with_shares`] with the rows of the output matrix in halves on the first two ranks, each of which picks among its own.
    ///
    /// # Errors
    /// One rank, or as [`Self::with_shares`].
    pub fn with_shared_readout(
        manifest: &ExecutionManifest,
        limits: &[u64],
        shares: &ExpertShares,
    ) -> TensorParallelResult<Self> {
        Self::place(manifest, limits, shares, Some(0), |name| {
            Ok(match name {
                TOKEN_ROWS => Holder::One(limits.len()),
                "output.weight" => Holder::Halves,
                name if name.ends_with("_exps.weight") => Holder::Shares,
                _ => Holder::One(0),
            })
        })
    }

    /// The layout of a span by layers: rank `i` holds the layers from the end before it to `ends[i]` whole, experts
    /// included. The first rank also holds the embedding and the metadata, the last the norm and the head behind the
    /// model's last layer. Ends that stop short of that layer place the layers before them alone, and no rank holds the
    /// rest.
    ///
    /// # Errors
    /// Ends that are not one strictly increasing layer a limit inside the model, or as [`Self::new`].
    pub fn of_stages(
        manifest: &ExecutionManifest,
        ends: &[usize],
        limits: &[u64],
    ) -> TensorParallelResult<Self> {
        let layers = tenta_core_types::ModelShape::nemochonk_nano().layers;
        let rising = ends.first().is_some_and(|&end| end > 0) && ends.is_sorted_by(|a, b| a < b);
        if ends.len() != limits.len() || !rising || ends.last().is_none_or(|&end| end > layers) {
            return Err(refuse("invalid Nano stage ends"));
        }
        let shares = ExpertShares::equal(limits.len())?;
        Self::place(manifest, limits, &shares, None, |name| {
            stage_of(name, ends, layers)
        })
    }

    /// The layout of the model's prediction head on the one card that has it: every tensor of its image at its own place in the
    /// image, as span 0.
    ///
    /// # Errors
    /// None for a head that an image can hold.
    pub fn of_head(head: &NanoMtpHead) -> TensorParallelResult<Self> {
        let mut layout = Self::empty(1);
        for (_, offset, geometry) in head.tensors() {
            layout.tensors.insert((0, offset), geometry);
            layout.add(0, offset, geometry.bytes(), Some(0))?;
            if layout.locate(0, offset)?.1 != offset {
                return Err(refuse("a Nano head's tensor has moved"));
            }
        }
        Ok(layout)
    }

    fn place(
        manifest: &ExecutionManifest,
        limits: &[u64],
        shares: &ExpertShares,
        aside: Option<u64>,
        holder: impl Fn(&str) -> TensorParallelResult<Holder>,
    ) -> TensorParallelResult<Self> {
        if !(1..=MAX_TENSOR_RANKS).contains(&limits.len())
            || shares.ranks() != limits.len()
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
            aside,
            ..Self::empty(limits.len())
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
            let experts = tensor.name.ends_with("_exps.weight");
            banks += usize::from(experts);
            let holder = holder(&tensor.name)?;
            if holder == Holder::Shares {
                let rows = match tensor.dimensions.as_slice() {
                    [4096, 768, 512] | [4096, 768, 512, 1] => 768,
                    [768, 4096, 512] | [768, 4096, 512, 1] => 4096,
                    _ => return Err(refuse("invalid Nano expert bank")),
                };
                let ranges = shares.bytes(rows, geometry.stride, tensor.length)?;
                for (rank, part) in ranges.into_iter().enumerate() {
                    let start = tensor
                        .offset
                        .checked_add(part.start)
                        .ok_or_else(|| refuse("Nano rank source overflow"))?;
                    layout.add(tensor.span, start, part.end - part.start, Some(rank))?;
                }
            } else {
                let mut start = tensor.offset;
                for (length, rank) in runs(holder, &geometry) {
                    layout.add(tensor.span, start, length, rank)?;
                    start += length;
                }
            }
        }
        if banks != 56 {
            return Err(refuse("incomplete Nano expert schedule"));
        }
        layout.add(metadata.span, metadata.offset, metadata.length, Some(0))?;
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

    fn add(
        &mut self,
        span: u32,
        start: u64,
        length: u64,
        rank: Option<usize>,
    ) -> TensorParallelResult<()> {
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
        let place = match rank {
            Some(rank) => {
                let beside = rank == self.totals.len();
                let cursor = self
                    .totals
                    .get_mut(rank)
                    .or(self.aside.as_mut().filter(|_| beside))
                    .ok_or_else(|| refuse("invalid Nano rank"))?;
                let local = cursor
                    .checked_next_multiple_of(256)
                    .ok_or_else(|| refuse("Nano alignment overflow"))?;
                *cursor = local
                    .checked_add(length)
                    .ok_or_else(|| refuse("Nano arena overflow"))?;
                Some((rank, local))
            }
            None => None,
        };
        self.cuts.insert((span, start), Cut { end, place });
        Ok(())
    }

    #[must_use]
    pub fn arena_bytes(&self) -> &[u64] {
        &self.totals
    }

    /// The bytes of the arena beside the ranks'.
    #[must_use]
    pub fn aside_bytes(&self) -> u64 {
        self.aside.unwrap_or(0)
    }

    /// Deliver an already authenticated logical range to rank-local destinations.
    /// Check the entire range before the first write. Bytes that no rank holds
    /// go nowhere. A destination failure stops the transfer immediately. The
    /// caller must discard the partial load.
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
            let (_, remaining) = self.find(span, cursor).map_err(|e| e.to_string())?;
            cursor += remaining.min(end - cursor);
        }
        let mut cursor = offset;
        let mut rest = data;
        while !rest.is_empty() {
            let (place, remaining) = self.find(span, cursor).map_err(|e| e.to_string())?;
            let n = rest
                .len()
                .min(usize::try_from(remaining).unwrap_or(usize::MAX));
            let (part, tail) = rest.split_at(n);
            if let Some((rank, local)) = place {
                put(rank, local, part)?;
            }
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

    /// Rank, local offset and contiguous bytes left in this interval, which a rank has to hold.
    pub fn locate(&self, span: u32, offset: u64) -> TensorParallelResult<(usize, u64, u64)> {
        let (place, remaining) = self.find(span, offset)?;
        let (rank, local) = place.ok_or_else(|| refuse("no rank holds this Nano byte"))?;
        Ok((rank, local, remaining))
    }

    /// Rank and local offset of a byte, where a rank holds it, and the contiguous bytes left in its interval.
    fn find(&self, span: u32, offset: u64) -> TensorParallelResult<(Option<(usize, u64)>, u64)> {
        let (&(_, start), cut) = self
            .cuts
            .range((span, 0)..=(span, offset))
            .next_back()
            .filter(|(_, c)| offset < c.end)
            .ok_or_else(|| refuse("unmapped Nano byte"))?;
        let place = cut
            .place
            .map(|(rank, local)| (rank, local + (offset - start)));
        Ok((place, cut.end - offset))
    }
}

/// The bytes of a tensor that lie together, in their order, and the rank that holds them. The experts are divided elsewhere.
fn runs(holder: Holder, tensor: &NanoRowGeometry) -> Vec<(u64, Option<usize>)> {
    let half = tensor.rows / 2 * tensor.stride;
    match holder {
        Holder::Halves => vec![(half, Some(0)), (tensor.bytes() - half, Some(1))],
        Holder::One(rank) => vec![(tensor.bytes(), Some(rank))],
        Holder::Shares | Holder::Nobody => vec![(tensor.bytes(), None)],
    }
}

/// The rank of a span whose stages end at `ends` that holds the tensor `name` of a model of `layers` layers.
fn stage_of(name: &str, ends: &[usize], layers: usize) -> TensorParallelResult<Holder> {
    let place = |stage: Option<usize>| stage.map_or(Holder::Nobody, Holder::One);
    if name == TOKEN_ROWS {
        return Ok(Holder::One(0));
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        let whole = ends.last() == Some(&layers);
        return Ok(place(whole.then(|| ends.len() - 1)));
    };
    let layer = rest
        .split_once('.')
        .and_then(|(n, _)| n.parse::<usize>().ok());
    let layer = layer
        .filter(|&layer| layer < layers)
        .ok_or_else(|| refuse("invalid Nano layer name"))?;
    Ok(place(ends.iter().position(|&end| layer < end)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_requests_stay_inside_one_tensor_and_one_owner() {
        let mut layout = NanoRankLayout::empty(2);
        let row = NanoRowGeometry {
            ggml_type: 14,
            columns: 256,
            rows: 5,
            stride: 210,
        };
        layout.tensors.insert((1, 256), row);
        layout.add(1, 256, 420, Some(0)).unwrap();
        layout.add(1, 676, 630, Some(1)).unwrap();
        layout.add(1, 1306, 32, Some(1)).unwrap();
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
    fn halves_are_whole_rows_and_cover_the_tensor() {
        let tensor = |rows| NanoRowGeometry {
            ggml_type: 14,
            columns: 256,
            rows,
            stride: 210,
        };
        assert_eq!(
            runs(Holder::Halves, &tensor(5)),
            [(420, Some(0)), (630, Some(1))]
        );
        assert_eq!(runs(Holder::One(1), &tensor(5)), [(1050, Some(1))]);
        assert_eq!(runs(Holder::Nobody, &tensor(5)), [(1050, None)]);
    }

    #[test]
    fn exact_edges_padding_and_foreign_spans_are_distinct() {
        let mut layout = NanoRankLayout::empty(2);
        layout.add(0, 100, 19, Some(0)).unwrap();
        layout.add(0, 119, 41, Some(1)).unwrap();
        layout.add(1, 100, 31, Some(0)).unwrap();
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
            assert!(layout.add(0, start, bytes, Some(1)).is_err());
        }
        assert_eq!(layout.arena_bytes(), [287, 41]);
    }

    #[test]
    fn verified_ranges_check_gaps_before_writing_and_stop_at_the_first_sink_error() {
        let mut layout = NanoRankLayout::empty(3);
        layout.add(0, 10, 4, Some(0)).unwrap();
        layout.add(0, 14, 3, Some(1)).unwrap();
        layout.add(0, 17, 1, Some(2)).unwrap();
        layout.add(0, 19, 3, Some(0)).unwrap();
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
    fn bytes_that_no_rank_holds_are_checked_and_go_nowhere() {
        let mut layout = NanoRankLayout::empty(1);
        layout.add(0, 0, 2, Some(0)).unwrap();
        layout.add(0, 2, 3, None).unwrap();
        layout.add(0, 5, 1, Some(0)).unwrap();
        assert_eq!(layout.arena_bytes(), [257]);
        assert!(layout.add(0, 3, 1, Some(0)).is_err());
        assert!(layout.locate(0, 2).is_err());
        assert_eq!(layout.locate(0, 5).unwrap(), (0, 256, 1));
        let mut writes = Vec::new();
        layout
            .write_verified(0, 1, &[1, 2, 3, 4, 5], |rank, at, part| {
                writes.push((rank, at, part.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(writes, [(0, 1, vec![1]), (0, 256, vec![5])]);
    }

    #[test]
    fn a_stage_holds_its_layers_and_the_ends_of_the_model() {
        let of = |name, ends: &[usize]| stage_of(name, ends, 40).unwrap();
        let ends = [9, 20, 31, 40];
        for (name, stage) in [
            ("token_embd.weight", 0),
            ("blk.0.attn_q.weight", 0),
            ("blk.8.ffn_up_exps.weight", 0),
            ("blk.9.ffn_up_exps.weight", 1),
            ("blk.30.attn_q.weight", 2),
            ("blk.39.attn_q.weight", 3),
            ("output_norm.weight", 3),
            ("output.weight", 3),
            ("hc_head_read.weight", 3),
        ] {
            assert_eq!(of(name, &ends), Holder::One(stage), "{name}");
        }
        // A span that stops short holds no head.
        assert_eq!(of("blk.7.attn_q.weight", &[4, 8]), Holder::One(1));
        for name in ["blk.8.attn_q.weight", "output.weight"] {
            assert_eq!(of(name, &[4, 8]), Holder::Nobody, "{name}");
        }
        for name in ["blk.40.attn_q.weight", "blk.x.attn_q.weight", "blk.3"] {
            assert!(stage_of(name, &ends, 40).is_err(), "{name}");
        }
    }

    #[test]
    fn an_arena_beside_the_ranks_goes_by_the_next_number_and_counts_for_no_rank() {
        let mut layout = NanoRankLayout {
            aside: Some(0),
            ..NanoRankLayout::empty(2)
        };
        layout.add(0, 0, 300, Some(2)).unwrap();
        layout.add(0, 300, 5, Some(0)).unwrap();
        layout.add(0, 305, 7, Some(2)).unwrap();
        assert_eq!(
            (layout.arena_bytes(), layout.aside_bytes()),
            (&[5, 0][..], 519)
        );
        assert_eq!(layout.locate(0, 306).unwrap(), (2, 513, 6));
        assert!(layout.add(0, 400, 1, Some(3)).is_err());
        // A layout without one knows no such number.
        assert!(NanoRankLayout::empty(2).add(0, 0, 1, Some(2)).is_err());
    }

    #[test]
    fn an_alignment_or_length_overflow_cannot_advance_a_rank() {
        let mut layout = NanoRankLayout {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            totals: vec![u64::MAX, u64::MAX - 255],
            aside: None,
        };
        assert!(layout.add(0, 0, 1, Some(0)).is_err());
        assert!(layout.add(0, 0, 256, Some(1)).is_err());
        assert!(layout.add(0, 0, 1, Some(2)).is_err());
        assert!(layout.cuts.is_empty());
        assert_eq!(layout.arena_bytes(), [u64::MAX, u64::MAX - 255]);
    }
}
