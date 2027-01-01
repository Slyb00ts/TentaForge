// =============================================================================
// File: rank_layout.rs
// Description: Translate authenticated Nano target intervals to rank-local arenas.
// Example: let layout = NanoRankLayout::new(target.manifest(), &[limit; 4])?;
// =============================================================================
use super::group::{
    NanoSplit, group_parts, nano_head_inputs, nano_head_planes, nano_head_split, nano_shared_whole,
    nano_split, part_columns,
};
use super::pass::{NanoPassShare, NanoPassShares, PASS_HEADS, PASS_UNITS, UNIT_SPAN};
use super::{ExpertShares, refuse};
use crate::TensorParallelResult;
use crate::partition::{MAX_TENSOR_RANKS, floor_partition};
use std::collections::BTreeMap;
use std::ops::Range;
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
    /// What the ranks of a group hold of a divided tensor instead.
    slices: Vec<Slice>,
    /// The bytes that the slices repeat in.
    period: u64,
}

/// The bytes that a rank holds of every period of a tensor. They lie together in its arena.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Slice {
    rank: usize,
    of: Range<u64>,
    at: u64,
}

impl Slice {
    /// All that it has of `bytes`, which lie `from` bytes into the tensor, and where that goes. The bytes are brought together
    /// in `room` where other ranks' lie between them.
    fn gather<'a>(
        &self,
        period: u64,
        from: u64,
        bytes: &'a [u8],
        room: &'a mut Vec<u8>,
    ) -> Result<Option<(u64, &'a [u8])>, String> {
        let own = self.of.end - self.of.start;
        if own == period {
            return Ok(Some((self.at + from, bytes)));
        }
        room.clear();
        let end = from + bytes.len() as u64;
        let mut first = None;
        for turn in from / period..end.div_ceil(period) {
            let start = turn * period + self.of.start;
            let (a, b) = (start.max(from), (start + own).min(end));
            if a < b {
                first.get_or_insert(self.at + turn * own + (a - start));
                let range = usize::try_from(a - from)
                    .ok()
                    .zip(usize::try_from(b - from).ok());
                let part = range.and_then(|(a, b)| bytes.get(a..b));
                room.extend_from_slice(part.ok_or("a Nano slice outside its write")?);
            }
        }
        Ok(first.map(|at| (at, room.as_slice())))
    }
}

/// What a rank of a group holds of a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoShare {
    /// Where its first block lies in the rank's arena.
    pub at: u64,
    /// The rows of one block, as the rank stores them.
    pub shape: NanoRowGeometry,
    /// How many of them lie behind one another: the parts of the rank where the columns are divided, else one.
    pub blocks: usize,
}

/// Who holds a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Holder {
    One(usize),
    /// Every rank its share of the experts.
    Shares,
    /// The first two ranks half of the rows each, the first half on the first.
    Halves,
    /// The first `ranks` ranks the rows of their heads of the recurrence, in every band of the planes.
    Heads {
        planes: &'static [(u64, u64)],
        ranks: usize,
    },
    Nobody,
    /// Every rank of a group its share by [`nano_split`].
    Group,
    /// Every rank its run of the experts' hidden units or its heads of the recurrence, which [`NanoRankLayout::of_units`] gives.
    Units,
    /// The load where the split of a group says so ([`NanoSplit::Load`]), else nobody.
    Numbers,
}

/// Physical destinations of a prepared Nano manifest. This maps bytes only.
/// The caller authenticates each logical leaf before splitting it for writes.
#[derive(Debug)]
pub struct NanoRankLayout {
    tensors: BTreeMap<(u32, u64), NanoRowGeometry>,
    cuts: BTreeMap<(u32, u64), Cut>,
    /// What each rank of a group holds of a matrix, by the tensor's address.
    shares: BTreeMap<(u32, u64), Vec<NanoShare>>,
    totals: Vec<u64>,
    /// The bytes of the arena beside the ranks', where a layout has one.
    aside: Option<u64>,
    /// The bytes of the arena that a load reads and lets go, where a layout has one.
    loading: Option<u64>,
}

impl NanoRankLayout {
    fn empty(ranks: usize) -> Self {
        Self {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            shares: BTreeMap::new(),
            totals: vec![0; ranks],
            aside: None,
            loading: None,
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

    /// [`Self::new`] with the experts in `shares`, the heads of the recurrence on the first `stepping` ranks, and the token
    /// embeddings in an arena beside the ranks', for a backend that keeps them in host memory: a step reads one row of
    /// theirs a token. That arena goes by the number behind the last rank's and has [`Self::aside_bytes`].
    ///
    /// A rank has the rows of q, k, v, the gate and the convolution that its heads read ([`super::seat_state`] says which heads), and no rank
    /// those of another's. With `halves` the rows of the output matrix lie in halves on the first two ranks, each of which picks
    /// among its own.
    ///
    /// # Errors
    /// Shares of other ranks, heads on no rank or on more than there are, halves on one rank, or as [`Self::new`].
    pub fn with_shares(
        manifest: &ExecutionManifest,
        limits: &[u64],
        shares: &ExpertShares,
        stepping: usize,
        halves: bool,
    ) -> TensorParallelResult<Self> {
        shared_by(limits.len(), stepping, halves)?;
        Self::place(manifest, limits, shares, Some(0), |name| {
            Ok(match (name, nano_head_planes(name)?) {
                (TOKEN_ROWS, _) => Holder::One(limits.len()),
                ("output.weight", _) if halves => Holder::Halves,
                (_, Some(planes)) => Holder::Heads {
                    planes,
                    ranks: stepping,
                },
                _ if name.ends_with("_exps.weight") => Holder::Shares,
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

    /// The layout of a tensor group: every rank runs every layer over its share of the matrices ([`nano_split`]). The token
    /// embeddings lie in the arena beside the ranks', as [`Self::with_shares`] has them. What the load makes constants of
    /// ([`NanoSplit::Load`]) lies on no rank: it goes into an arena of [`Self::loading_bytes`] by the number behind that one. Nor does
    /// this layout have what every rank holds whole beside it ([`Self::of_rows`], [`nano_shared_whole`]).
    ///
    /// # Errors
    /// A number of ranks that [`group_parts`] refuses, or as [`Self::new`].
    pub fn of_group(manifest: &ExecutionManifest, limits: &[u64]) -> TensorParallelResult<Self> {
        Self::group(manifest, limits, true)
    }

    /// [`Self::of_group`] for a group whose passes are all divided: no rank has a matrix whole for rows of its own, so each has
    /// its share of those matrices as well.
    ///
    /// # Errors
    /// As [`Self::of_group`].
    pub fn of_divided_group(
        manifest: &ExecutionManifest,
        limits: &[u64],
    ) -> TensorParallelResult<Self> {
        Self::group(manifest, limits, false)
    }

    fn group(
        manifest: &ExecutionManifest,
        limits: &[u64],
        beside: bool,
    ) -> TensorParallelResult<Self> {
        group_parts(limits.len())?;
        let shares = ExpertShares::equal(limits.len())?;
        Self::place(manifest, limits, &shares, Some(0), |name| {
            group_holder(name, limits.len(), beside)
        })
    }

    /// The layout of what every rank of a group holds whole for the rows of a prompt that are its own ([`super::pass`]): all but
    /// the experts, the recurrence's queries, keys and values, the token embeddings and the output matrix, which the rank's share
    /// by [`Self::of_group`] serves.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn of_rows(manifest: &ExecutionManifest, limit: u64) -> TensorParallelResult<Self> {
        Self::place(manifest, &[limit], &ExpertShares::equal(1)?, None, |name| {
            let elsewhere = [TOKEN_ROWS, "output.weight"].contains(&name);
            Ok(
                if elsewhere || name.ends_with("_exps.weight") || nano_head_inputs(name)? {
                    Holder::Nobody
                } else {
                    Holder::One(0)
                },
            )
        })
    }

    /// The layout of the experts and of the recurrence's queries, keys and values alone, whose hidden units and heads the ranks
    /// have by `shares`, which need not be equal. The token embeddings lie in the arena beside the ranks', and what a load makes
    /// constants of as [`Self::of_group`] has it.
    ///
    /// # Errors
    /// Shares of other ranks, or as [`Self::new`].
    pub fn of_units(
        manifest: &ExecutionManifest,
        limits: &[u64],
        shares: &NanoPassShares,
    ) -> TensorParallelResult<Self> {
        let experts = ExpertShares::equal(limits.len())?;
        let mut layout = Self::place(manifest, limits, &experts, Some(0), |name| {
            Ok(match name {
                TOKEN_ROWS => Holder::One(limits.len()),
                _ if name.ends_with("_exps.weight") || nano_head_inputs(name)? => Holder::Units,
                _ => Holder::Numbers,
            })
        })?;
        for tensor in &manifest.tensors {
            let (name, address) = (&tensor.name, (tensor.span, tensor.offset));
            let shape = || {
                let shape = tensor.nano_row_geometry();
                shape.map_err(|e| refuse(&e.to_string()))
            };
            if name.ends_with("_exps.weight") {
                let columns = name.ends_with("ffn_down_exps.weight");
                layout.divide_units(address, shape()?, columns, shares)?;
            } else if nano_head_inputs(name)?
                && let Some(&[(bands, width)]) = nano_head_planes(name)?
            {
                layout.divide_heads(address, shape()?, [bands, width], shares)?;
            }
        }
        let mut arenas = layout.totals.iter().zip(limits);
        if arenas.any(|(need, available)| need > available) {
            return Err(refuse("Nano rank exceeds arena allowance"));
        }
        Ok(layout)
    }

    #[cfg(test)]
    pub(super) fn group_fixture(ranks: usize) -> Self {
        Self::empty(ranks)
    }

    /// Give every rank of the group its share of the tensor at `address`.
    pub(super) fn divide(
        &mut self,
        address: (u32, u64),
        shape: NanoRowGeometry,
        split: NanoSplit,
    ) -> TensorParallelResult<()> {
        let ranks = self.totals.len();
        if split == NanoSplit::Load {
            // however many ranks there are: none has a part of it
            self.loading.get_or_insert(0);
            return self.add(address.0, address.1, shape.bytes(), Some(ranks + 1));
        }
        let parts = group_parts(ranks)?;
        let invalid = || refuse("a Nano tensor that its group cannot divide");
        let bytes = shape.bytes();
        let (period, runs) = match split {
            NanoSplit::Load => return Err(invalid()),
            NanoSplit::Every => (bytes, vec![vec![0..bytes]; ranks]),
            NanoSplit::Rows { of } => {
                let count = ranks as u64;
                if of == 0 || !shape.rows.is_multiple_of(of) || !of.is_multiple_of(count) {
                    return Err(invalid());
                }
                let own = of / count * shape.stride;
                let run = |rank: u64| std::iter::once(rank * own..(rank + 1) * own).collect();
                (of * shape.stride, (0..count).map(run).collect())
            }
            NanoSplit::Columns => {
                let columns = usize::try_from(shape.columns).map_err(|_| invalid())?;
                let cuts = part_columns(columns)?;
                // a stride has whole blocks of the encoding, and so has a column step
                let at = |column: usize| {
                    let bytes = column as u64 * shape.stride;
                    let whole = bytes.is_multiple_of(shape.columns);
                    whole.then_some(bytes / shape.columns).ok_or_else(invalid)
                };
                let run = |part: usize| {
                    let stored = &cuts.get(part).ok_or_else(invalid)?.stored;
                    Ok(at(stored.start)?..at(stored.end)?)
                };
                let own = |parts: Range<usize>| parts.map(run).collect::<TensorParallelResult<_>>();
                let runs = parts.into_iter().map(own);
                (
                    shape.stride,
                    runs.collect::<TensorParallelResult<Vec<_>>>()?,
                )
            }
        };
        let columns = split == NanoSplit::Columns;
        self.lay(address, shape, (period, columns), runs)
    }

    /// Give the ranks of `shares` their hidden units of the experts' tensor at `address`: rows of every expert, or `columns` of
    /// every row, one of a rank's runs behind another.
    fn divide_units(
        &mut self,
        address: (u32, u64),
        shape: NanoRowGeometry,
        columns: bool,
        shares: &NanoPassShares,
    ) -> TensorParallelResult<()> {
        let all = PASS_UNITS as u64;
        let (bytes, whole) = if columns {
            (shape.stride, shape.columns == all)
        } else {
            (all * shape.stride, shape.rows.is_multiple_of(all))
        };
        // a span of units has whole blocks of the encoding
        let unit = bytes * UNIT_SPAN as u64 / all;
        if !whole
            || shares.ranks().len() != self.totals.len()
            || unit * all != bytes * UNIT_SPAN as u64
        {
            return Err(refuse("a Nano tensor that its group cannot divide"));
        }
        let at = |units: usize| (units / UNIT_SPAN) as u64 * unit;
        let own = |share: &NanoPassShare| {
            let runs = share.units.iter();
            runs.map(|run| at(run.start)..at(run.end)).collect()
        };
        let runs = shares.ranks().iter().map(own).collect();
        self.lay(address, shape, (bytes, columns), runs)
    }

    /// Give the ranks of `shares` the rows of their heads of the recurrence in every of the `bands` of the tensor at `address`, which
    /// has `width` rows for a head in each: a rank's band behind another.
    fn divide_heads(
        &mut self,
        address: (u32, u64),
        shape: NanoRowGeometry,
        [bands, width]: [u64; 2],
        shares: &NanoPassShares,
    ) -> TensorParallelResult<()> {
        let all = PASS_HEADS as u64;
        if shape.rows != bands * width * all || shares.ranks().len() != self.totals.len() {
            return Err(refuse("a Nano tensor that its group cannot divide"));
        }
        let head = width * shape.stride;
        let own = |share: &NanoPassShare| {
            let [start, end] = [share.heads.start, share.heads.end].map(|n| n as u64 * head);
            std::iter::once(start..end).collect()
        };
        let runs = shares.ranks().iter().map(own).collect();
        self.lay(address, shape, (all * head, false), runs)
    }

    /// Give every rank its `runs` of each `period` bytes of a tensor. The runs of a rank are equally long.
    fn lay(
        &mut self,
        address: (u32, u64),
        shape: NanoRowGeometry,
        (period, columns): (u64, bool),
        runs: Vec<Vec<Range<u64>>>,
    ) -> TensorParallelResult<()> {
        let bytes = shape.bytes();
        let turns = bytes / period;
        let mut slices = Vec::new();
        let mut shares = Vec::with_capacity(runs.len());
        for (rank, runs) in runs.into_iter().enumerate() {
            let block = runs.first().map_or(0, |of| of.end - of.start);
            if block == 0 || runs.iter().any(|of| of.end - of.start != block) {
                return Err(refuse("a Nano rank with runs of different lengths"));
            }
            let blocks = runs.len();
            let length = turns
                .checked_mul(block)
                .and_then(|n| n.checked_mul(blocks as u64))
                .ok_or_else(|| refuse("Nano arena overflow"))?;
            let at = self.reserve(rank, length)?;
            let shape = if columns {
                NanoRowGeometry {
                    columns: shape.columns * block / shape.stride,
                    stride: block,
                    ..shape
                }
            } else {
                NanoRowGeometry {
                    rows: turns * block / shape.stride,
                    ..shape
                }
            };
            shares.push(NanoShare { at, shape, blocks });
            slices.extend(runs.into_iter().enumerate().map(|(index, of)| Slice {
                rank,
                of,
                at: at + index as u64 * turns * block,
            }));
        }
        let (span, start) = address;
        self.insert(span, start, bytes, |end| Cut {
            end,
            place: None,
            slices,
            period,
        })?;
        self.shares.insert(address, shares);
        Ok(())
    }

    /// What `rank` of a group holds of the tensor that starts at `start`.
    ///
    /// # Errors
    /// An address that starts no divided tensor, or a rank outside the group.
    pub fn share(&self, rank: usize, span: u32, start: u64) -> TensorParallelResult<NanoShare> {
        let own = self.shares.get(&(span, start)).and_then(|s| s.get(rank));
        own.copied()
            .ok_or_else(|| refuse("no share of this Nano tensor"))
    }

    /// Where in its arena `rank` holds the whole of the tensor that starts at `start`, divided or not.
    ///
    /// # Errors
    /// An address that starts no tensor, or a rank that has a part of it or nothing.
    pub fn whole(&self, rank: usize, span: u32, start: u64) -> TensorParallelResult<u64> {
        let geometry = self.geometry(span, start)?;
        if self.shares.contains_key(&(span, start)) {
            let own = self.share(rank, span, start)?;
            return (own.shape == geometry && own.blocks == 1)
                .then_some(own.at)
                .ok_or_else(|| refuse("a part of a Nano tensor"));
        }
        let (holder, at, bytes) = self.locate(span, start)?;
        (holder == rank && bytes >= geometry.bytes())
            .then_some(at)
            .ok_or_else(|| refuse("no whole Nano tensor on this rank"))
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

    /// The layout of the prediction head over a tensor group, whose ranks hold their shares of it as they do of a layer: its image
    /// as span 0.
    ///
    /// # Errors
    /// A number of ranks that [`group_parts`] refuses.
    pub fn of_head_group(head: &NanoMtpHead, ranks: usize) -> TensorParallelResult<Self> {
        group_parts(ranks)?;
        let mut layout = Self::empty(ranks);
        for (name, offset, geometry) in head.tensors() {
            layout.tensors.insert((0, offset), geometry);
            layout.divide((0, offset), geometry, nano_head_split(name, &geometry))?;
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
            // only a group's layouts ask how a tensor is split
            let split = match holder {
                Holder::Group => Some(nano_split(&tensor.name, &geometry)?),
                Holder::Numbers => Some(nano_split(&tensor.name, &geometry)?)
                    .filter(|split| *split == NanoSplit::Load),
                _ => None,
            };
            if let Some(split) = split {
                layout.divide((tensor.span, tensor.offset), geometry, split)?;
            } else if holder == Holder::Units {
                // given behind the check of all of them
            } else if holder == Holder::Shares {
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
                for (length, rank) in runs(holder, &geometry)? {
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
        // A refused interval must not advance its rank.
        self.check(span, start, length)?;
        let place = match rank {
            Some(rank) => Some((rank, self.reserve(rank, length)?)),
            None => None,
        };
        self.insert(span, start, length, |end| Cut {
            end,
            place,
            slices: Vec::new(),
            period: 0,
        })
    }

    /// The end of a source interval that is new to the layout.
    fn check(&self, span: u32, start: u64, length: u64) -> TensorParallelResult<u64> {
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
        Ok(end)
    }

    fn insert(
        &mut self,
        span: u32,
        start: u64,
        length: u64,
        cut: impl FnOnce(u64) -> Cut,
    ) -> TensorParallelResult<()> {
        let end = self.check(span, start, length)?;
        self.cuts.insert((span, start), cut(end));
        Ok(())
    }

    /// The next `length` bytes of a rank's arena.
    fn reserve(&mut self, rank: usize, length: u64) -> TensorParallelResult<u64> {
        let ranks = self.totals.len();
        let cursor = match rank.checked_sub(ranks) {
            None => self.totals.get_mut(rank),
            Some(0) => self.aside.as_mut(),
            Some(1) => self.loading.as_mut(),
            Some(_) => None,
        };
        let cursor = cursor.ok_or_else(|| refuse("invalid Nano rank"))?;
        let local = cursor
            .checked_next_multiple_of(256)
            .ok_or_else(|| refuse("Nano alignment overflow"))?;
        *cursor = local
            .checked_add(length)
            .ok_or_else(|| refuse("Nano arena overflow"))?;
        Ok(local)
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

    /// The bytes of the arena that a load reads and lets go.
    #[must_use]
    pub fn loading_bytes(&self) -> u64 {
        self.loading.unwrap_or(0)
    }

    /// Where the tensor that starts at `start` lies in the arena that a load reads and lets go.
    ///
    /// # Errors
    /// An address that starts no tensor of that arena.
    pub fn loading(&self, span: u32, start: u64) -> TensorParallelResult<u64> {
        self.geometry(span, start)?;
        match self.find(span, start)?.0 {
            Some((rank, at)) if rank == self.totals.len() + 1 => Ok(at),
            _ => Err(refuse("no Nano tensor of the load alone")),
        }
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
            let (_, cut) = self.cut(span, cursor).map_err(|e| e.to_string())?;
            cursor = cut.end.min(end);
        }
        let mut cursor = offset;
        let mut rest = data;
        let mut room = Vec::new();
        while !rest.is_empty() {
            let (start, cut) = self.cut(span, cursor).map_err(|e| e.to_string())?;
            let n = rest
                .len()
                .min(usize::try_from(cut.end - cursor).unwrap_or(usize::MAX));
            let (part, tail) = rest.split_at(n);
            if let Some((rank, local)) = cut.place {
                put(rank, local + (cursor - start), part)?;
            }
            for slice in &cut.slices {
                if let Some((local, own)) =
                    slice.gather(cut.period, cursor - start, part, &mut room)?
                {
                    put(slice.rank, local, own)?;
                }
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
        if rank > self.totals.len() {
            return Err(refuse("a Nano byte that the load alone reads"));
        }
        Ok((rank, local, remaining))
    }

    /// Rank and local offset of a byte, where one rank holds it, and the contiguous bytes left in its interval.
    fn find(&self, span: u32, offset: u64) -> TensorParallelResult<(Option<(usize, u64)>, u64)> {
        let (start, cut) = self.cut(span, offset)?;
        let place = cut
            .place
            .map(|(rank, local)| (rank, local + (offset - start)));
        Ok((place, cut.end - offset))
    }

    /// The interval of a byte and where it starts.
    fn cut(&self, span: u32, offset: u64) -> TensorParallelResult<(u64, &Cut)> {
        self.cuts
            .range((span, 0)..=(span, offset))
            .next_back()
            .filter(|(_, cut)| offset < cut.end)
            .map(|(&(_, start), cut)| (start, cut))
            .ok_or_else(|| refuse("unmapped Nano byte"))
    }
}

/// The bytes of a tensor that lie together, in their order, and the rank that holds them. The experts are divided elsewhere.
fn runs(
    holder: Holder,
    tensor: &NanoRowGeometry,
) -> TensorParallelResult<Vec<(u64, Option<usize>)>> {
    let half = tensor.rows / 2 * tensor.stride;
    Ok(match holder {
        Holder::Heads { planes, ranks } => {
            let rows = planes.iter().map(|(bands, width)| bands * width);
            if tensor.rows != rows.sum::<u64>() * PASS_HEADS as u64 {
                return Err(refuse("a Nano tensor without a row of every head"));
            }
            let heads = floor_partition(PASS_HEADS, ranks)?;
            // all of a tensor lies in one run where one rank has every head
            if ranks == 1 {
                return Ok(vec![(tensor.bytes(), Some(0))]);
            }
            let bands = planes.iter();
            let bands = bands.flat_map(|&(bands, width)| (0..bands).map(move |_| width));
            let own = |width: u64| {
                let ranks = heads.iter().enumerate();
                ranks.map(move |(rank, heads)| {
                    (heads.len() as u64 * width * tensor.stride, Some(rank))
                })
            };
            bands.flat_map(own).collect()
        }
        Holder::Halves => vec![(half, Some(0)), (tensor.bytes() - half, Some(1))],
        Holder::One(rank) => vec![(tensor.bytes(), Some(rank))],
        Holder::Shares | Holder::Group | Holder::Units | Holder::Numbers | Holder::Nobody => {
            vec![(tensor.bytes(), None)]
        }
    })
}

/// Who holds the tensor `name` in a group of `ranks` ranks, which have some matrices whole `beside` this layout or none.
fn group_holder(name: &str, ranks: usize, beside: bool) -> TensorParallelResult<Holder> {
    Ok(match name {
        TOKEN_ROWS => Holder::One(ranks),
        _ if beside && nano_shared_whole(name)? => Holder::Nobody,
        _ => Holder::Group,
    })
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

/// Refuses heads of the recurrence on no rank or on more than there are, and halves of the output matrix on one rank: the second
/// half would lie in the arena beside the ranks'.
fn shared_by(ranks: usize, stepping: usize, halves: bool) -> TensorParallelResult<()> {
    if !(1..=ranks).contains(&stepping) {
        return Err(refuse("Nano heads on no or too many ranks"));
    }
    if halves && ranks < 2 {
        return Err(refuse("halves of the Nano output matrix on one rank"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ranks with unequal heads have every row of a matrix of three bands once, each rank's heads side by side in every band.
    #[test]
    fn unequal_ranks_divide_the_heads_of_the_recurrence() {
        let shape = |rows: u64| NanoRowGeometry {
            ggml_type: 0,
            columns: 2,
            rows,
            stride: 8,
        };
        for heads in [&[6, 6, 6, 6][..], &[7, 7, 7, 3], &[8, 8, 8], &[24]] {
            let ranks = heads.len();
            let units = [128, 128, 128].iter().copied().take(ranks - 1);
            let mut units: Vec<_> = units.collect();
            units.push(4096 - units.iter().sum::<usize>());
            let shares = NanoPassShares::of(heads, &units).unwrap();
            for (bands, width) in [(1, 128), (3, 64)] {
                let rows = bands * width * PASS_HEADS;
                let source: Vec<_> = (0..rows as u64).flat_map(u64::to_le_bytes).collect();
                let mut layout = NanoRankLayout::empty(ranks);
                let of = [bands as u64, width as u64];
                layout
                    .divide_heads((0, 0), shape(rows as u64), of, &shares)
                    .unwrap();
                let other = shape(rows as u64 - 1);
                assert!(layout.divide_heads((1, 0), other, of, &shares).is_err());
                let arenas = layout.arena_bytes().iter();
                let mut cards: Vec<_> = arenas.map(|&n| vec![0_u8; n as usize]).collect();
                let put = |rank: usize, at: u64, part: &[u8]| {
                    cards[rank][at as usize..][..part.len()].copy_from_slice(part);
                    Ok(())
                };
                layout.write_verified(0, 0, &source, put).unwrap();
                let mut first = 0;
                for (rank, &own) in heads.iter().enumerate() {
                    let share = layout.share(rank, 0, 0).unwrap();
                    assert_eq!(
                        (share.shape.rows, share.blocks),
                        ((bands * own * width) as u64, 1)
                    );
                    let held = cards[rank].as_chunks().0.iter().copied();
                    let held: Vec<_> = held.map(u64::from_le_bytes).collect();
                    let band = |band: usize| {
                        let start = (band * PASS_HEADS + first) * width;
                        (start..start + own * width).map(|row| row as u64)
                    };
                    assert_eq!(held, (0..bands).flat_map(band).collect::<Vec<_>>());
                    first += own;
                }
            }
        }
    }

    /// Ranks with unequal runs of the hidden units have every byte of a pair of banks once, each rank's units side by side.
    #[test]
    fn unequal_ranks_divide_the_hidden_units() {
        // rows of 32 bytes for 512 columns, and 512 columns that a row of 256 bytes has a sixteenth of a byte for
        let bank = |columns: u64, rows: u64| NanoRowGeometry {
            ggml_type: 0,
            columns,
            rows,
            stride: columns / 16,
        };
        let (up, down) = (bank(512, 2 * 4096), bank(4096, 2 * 768));
        let bytes = |seed: usize, count: u64| -> Vec<u8> {
            (0..count as usize)
                .map(|at| (at * seed + at / 251) as u8)
                .collect()
        };
        let source = [bytes(7, up.bytes()), bytes(13, down.bytes())];
        for (heads, units) in [
            (&[8, 8, 8][..], &[1408, 1408, 1280][..]),
            (&[7, 7, 7, 3], &[1152, 1152, 1152, 640]),
        ] {
            let shares = NanoPassShares::of(heads, units).unwrap();
            let mut layout = NanoRankLayout::empty(units.len());
            layout.divide_units((0, 0), up, false, &shares).unwrap();
            layout.divide_units((1, 0), down, true, &shares).unwrap();
            let arenas = layout.arena_bytes().iter();
            let mut cards: Vec<_> = arenas.map(|&n| vec![0_u8; n as usize]).collect();
            for (span, source) in source.iter().enumerate() {
                for (index, chunk) in source.chunks(9_973).enumerate() {
                    let put = |rank: usize, at: u64, part: &[u8]| {
                        cards[rank][at as usize..][..part.len()].copy_from_slice(part);
                        Ok(())
                    };
                    let at = (index * 9_973) as u64;
                    layout.write_verified(span as u32, at, chunk, put).unwrap();
                }
            }
            let mut first = 0;
            for (rank, &own) in units.iter().enumerate() {
                let share = layout.share(rank, 0, 0).unwrap();
                assert_eq!((share.shape.rows, share.blocks), (2 * own as u64, 1));
                for expert in 0..2 {
                    let from = (expert * 4096 + first) * 32;
                    let at = share.at as usize + expert * own * 32;
                    assert_eq!(cards[rank][at..][..own * 32], source[0][from..][..own * 32]);
                }
                let share = layout.share(rank, 1, 0).unwrap();
                assert_eq!((share.shape.columns, share.blocks), (own as u64, 1));
                for row in [0, 1, 767, 768, 1535] {
                    let from = row * 256 + first / 16;
                    let at = share.at as usize + row * own / 16;
                    assert_eq!(cards[rank][at..][..own / 16], source[1][from..][..own / 16]);
                }
                first += own;
            }
        }
    }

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
        let runs = |holder, rows| runs(holder, &tensor(rows)).unwrap();
        assert_eq!(runs(Holder::Halves, 5), [(420, Some(0)), (630, Some(1))]);
        assert_eq!(runs(Holder::One(1), 5), [(1050, Some(1))]);
        assert_eq!(runs(Holder::Nobody, 5), [(1050, None)]);
        // the second half needs a rank of its own, and the heads ranks that exist
        for (ranks, stepping, halves) in [(1, 1, false), (2, 1, true), (2, 2, true), (4, 4, true)] {
            shared_by(ranks, stepping, halves).unwrap();
        }
        for (ranks, stepping, halves) in [(1, 1, true), (2, 0, false), (2, 3, false)] {
            assert!(shared_by(ranks, stepping, halves).is_err());
        }
    }

    /// Over one to five ranks every row of a tensor of the heads lies once, on the rank whose head reads it in the seat's
    /// layout, and that rank has it in every band, one of its bands behind another where rows are whole times 256 bytes. Rows
    /// that two ranks have between them are no launch's.
    #[test]
    fn a_heads_rows_lie_on_its_rank_alone() {
        let kinds: [(&str, u64, &[u64]); 5] = [
            ("attn_q", 68, &[128]),
            ("attn_k", 68, &[128; 3]),
            ("attn_v", 68, &[64; 3]),
            ("attn_gate", 68, &[64]),
            ("ssm_conv1d", 16, &[128, 128, 128, 128, 64, 64, 64]),
        ];
        for (matrix, stride, widths) in kinds {
            let name = format!("blk.0.{matrix}.weight");
            let planes = nano_head_planes(&name).unwrap().unwrap();
            let tensor = NanoRowGeometry {
                ggml_type: 0,
                columns: stride / 4,
                rows: widths.iter().sum::<u64>() * 24,
                stride,
            };
            for ranks in 1..=5 {
                let mut layout = NanoRankLayout::empty(ranks);
                layout.tensors.insert((0, 0), tensor);
                let mut start = 0;
                for (length, rank) in runs(Holder::Heads { planes, ranks }, &tensor).unwrap() {
                    layout.add(0, start, length, rank).unwrap();
                    start += length;
                }
                assert_eq!(start, tensor.bytes());
                let seats = super::super::seat_state(1, ranks).unwrap();
                for (rank, seat) in seats.iter().enumerate() {
                    let (mut band, mut behind) = (0, None);
                    for width in widths {
                        let [first, end] = [seat.heads.start, seat.heads.end]
                            .map(|head| band + head as u64 * width);
                        let rows = end - first;
                        let (owner, at, bytes) = layout.locate_rows(0, 0, first, rows).unwrap();
                        assert_eq!((owner, bytes), (rank, rows * stride), "{name} over {ranks}");
                        if ranks > 1 && end < tensor.rows {
                            assert!(layout.locate_rows(0, 0, first, rows + 1).is_err());
                        }
                        if ranks > 1 && stride == 16 {
                            assert_eq!(at, behind.unwrap_or(at), "{name} over {ranks}");
                        }
                        behind = Some(at + bytes);
                        band += 24 * width;
                    }
                }
                let held = layout.arena_bytes().iter().sum::<u64>();
                assert!(held < tensor.bytes() + 256 * (widths.len() * ranks) as u64);
            }
            let bad = NanoRowGeometry {
                rows: tensor.rows - 1,
                ..tensor
            };
            assert!(runs(Holder::Heads { planes, ranks: 2 }, &bad).is_err());
        }
        // the strengths are read for all heads on every rank, and a sparse layer has no heads of the recurrence
        for name in [
            "blk.0.ssm_beta.weight",
            "blk.3.attn_q.weight",
            "output.weight",
        ] {
            assert_eq!(nano_head_planes(name).unwrap(), None);
        }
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

    /// Where the ranks have every byte of a model whose passes are all divided: once where its rows are divided, once on every rank
    /// where every rank multiplies all of it, and twice only where two parts of a sum store one column step. A matrix that the
    /// layout with whole ones beside it leaves out is there as well, and an arena has no byte that is not of a tensor.
    #[test]
    fn a_divided_group_has_every_byte_where_a_sum_reads_it() {
        const BF16: u32 = 30;
        const MXFP4: u32 = 39;
        let rows = |ggml_type, columns: u64, rows| NanoRowGeometry {
            ggml_type,
            columns,
            rows,
            stride: match ggml_type {
                MXFP4 => columns / 32 * 17,
                _ => columns * 2,
            },
        };
        // a recurrent dense layer and a sparse routed one, whose matrices are as wide as their splits need and no wider
        let tensors = [
            ("token_embd.weight", rows(BF16, 32, 64)),
            ("blk.0.attn_norm.weight", rows(BF16, 64, 1)),
            ("blk.0.attn_q.weight", rows(BF16, 32, 3072)),
            ("blk.0.attn_k.weight", rows(BF16, 32, 9216)),
            ("blk.0.attn_v.weight", rows(BF16, 32, 4608)),
            ("blk.0.attn_gate.weight", rows(BF16, 32, 1536)),
            ("blk.0.attn_output.weight", rows(BF16, 1536, 5)),
            ("blk.0.ffn_up.weight", rows(BF16, 32, 12_288)),
            ("blk.0.ffn_down.weight", rows(BF16, 12_288, 3)),
            ("blk.3.attn_q.weight", rows(BF16, 32, 64)),
            ("blk.3.attn_k.weight", rows(BF16, 32, 16)),
            ("blk.3.attn_v.weight", rows(BF16, 32, 16)),
            ("blk.3.attn_output.weight", rows(BF16, 4096, 5)),
            ("blk.3.indexer.attn_q_b.weight", rows(BF16, 32, 8)),
            ("blk.3.ffn_gate_inp.weight", rows(BF16, 64, 8)),
            ("blk.3.ffn_latent_down.weight", rows(BF16, 64, 8)),
            ("blk.3.ffn_latent_up.weight", rows(BF16, 64, 8)),
            ("blk.3.ffn_up_shexp.weight", rows(BF16, 32, 4096)),
            ("blk.3.ffn_down_shexp.weight", rows(BF16, 4096, 3)),
            ("blk.3.ffn_up_exps.weight", rows(MXFP4, 32, 2 * 4096)),
            ("blk.3.ffn_down_exps.weight", rows(MXFP4, 4096, 6)),
            ("output.weight", rows(BF16, 32, 256)),
        ];
        for ranks in [1, 2, 4] {
            let laid = |beside| {
                let mut layout = NanoRankLayout::empty(ranks);
                layout.aside = Some(0);
                let mut start = 0;
                for (name, shape) in &tensors {
                    layout.tensors.insert((0, start), *shape);
                    match group_holder(name, ranks, beside).unwrap() {
                        Holder::Group => {
                            let split = nano_split(name, shape).unwrap();
                            layout.divide((0, start), *shape, split).unwrap();
                        }
                        holder => {
                            for (length, rank) in runs(holder, shape).unwrap() {
                                layout.add(0, start, length, rank).unwrap();
                            }
                        }
                    }
                    start += shape.bytes();
                }
                (layout, start as usize)
            };
            let (layout, all) = laid(false);
            let sizes = [layout.aside_bytes(), layout.loading_bytes()];
            let sizes: Vec<_> = { layout.arena_bytes().iter().chain(&sizes) }
                .map(|&bytes| bytes as usize)
                .collect();
            // three digits of a byte's own number go where the byte goes, so an arena tells what it has at each place
            let mut from: Vec<_> = sizes.iter().map(|&bytes| vec![0_usize; bytes]).collect();
            let mut writes: Vec<_> = sizes.iter().map(|&bytes| vec![0_u8; bytes]).collect();
            assert!(all < 1 << 24);
            for digit in 0..3 {
                let source: Vec<_> = (0..all).map(|at| (at >> (8 * digit)) as u8).collect();
                for (index, chunk) in source.chunks(65_521).enumerate() {
                    let put = |arena: usize, at: u64, part: &[u8]| {
                        for (at, &byte) in (at as usize..).zip(part) {
                            from[arena][at] |= usize::from(byte) << (8 * digit);
                            writes[arena][at] += 1;
                        }
                        Ok(())
                    };
                    layout
                        .write_verified(0, (index * 65_521) as u64, chunk, put)
                        .unwrap();
                }
            }
            let mut copies = vec![vec![0_u8; all]; sizes.len()];
            let mut bare = 0;
            for (arena, writes) in writes.iter().enumerate() {
                for (at, &count) in writes.iter().enumerate() {
                    match count {
                        3 => copies[arena][from[arena][at]] += 1,
                        0 => bare += 1,
                        _ => panic!("arena {arena} has two bytes at {at}"),
                    }
                }
            }
            // what no tensor has is less than a step of 256 bytes before each of them
            assert!(bare < 256 * tensors.len() * sizes.len());
            let (beside, _) = laid(true);
            let mut start = 0;
            for (name, shape) in &tensors {
                let end = start + shape.bytes() as usize;
                let split = nano_split(name, shape).unwrap();
                let parts = (split == NanoSplit::Columns)
                    .then(|| part_columns(shape.columns as usize).unwrap());
                for byte in start..end {
                    let own: Vec<_> = copies.iter().map(|copies| copies[byte]).collect();
                    let (cards, [aside, load]) = own.split_last_chunk().unwrap();
                    let sum: u8 = cards.iter().sum();
                    match (split, &parts) {
                        _ if *name == TOKEN_ROWS => assert_eq!((sum, aside, load), (0, &1, &0)),
                        (NanoSplit::Load, _) => assert_eq!((sum, aside, load), (0, &0, &1)),
                        (NanoSplit::Every, _) => assert!(cards.iter().all(|&own| own == 1)),
                        (NanoSplit::Rows { .. }, _) => assert_eq!((sum, load), (1, &0), "{name}"),
                        (NanoSplit::Columns, parts) => {
                            let at = (byte - start) as u64 % shape.stride;
                            let column = (at * shape.columns / shape.stride) as usize;
                            let parts = parts.as_ref().unwrap();
                            let own = parts.iter().filter(|part| part.own.contains(&column));
                            assert_eq!(own.count(), 1, "{name}");
                            let kept = parts.iter().filter(|part| part.stored.contains(&column));
                            assert_eq!((usize::from(sum), load), (kept.count(), &0), "{name}");
                        }
                    }
                }
                // the layout beside whole matrices leaves out just those, and no rank of the divided one lacks its share
                let left = nano_shared_whole(name).unwrap();
                let find =
                    |layout: &NanoRankLayout, rank| layout.share(rank, 0, start as u64).is_ok();
                let divided = *name != TOKEN_ROWS && split != NanoSplit::Load;
                for rank in 0..ranks {
                    assert_eq!(find(&layout, rank), divided, "{name}");
                    assert_eq!(find(&beside, rank), divided && !left, "{name}");
                }
                start = end;
            }
        }
    }

    /// What only the load reads comes to it whole, whatever chunks it is cut into, and no rank has a place of it.
    #[test]
    fn what_only_a_load_reads_reaches_it_whole_and_no_rank() {
        let row = NanoRowGeometry {
            ggml_type: 0,
            columns: 64,
            rows: 8,
            stride: 256,
        };
        // three cards run the prompts' passes, whose experts have shares of their own
        let mut three = NanoRankLayout::empty(3);
        three.aside = Some(0);
        three.tensors.insert((0, 0), row);
        three.divide((0, 0), row, NanoSplit::Load).unwrap();
        assert_eq!(
            (three.loading_bytes(), three.loading(0, 0).unwrap()),
            (2048, 0)
        );
        assert_eq!(three.arena_bytes(), [0; 3]);
        assert!(three.divide((0, 2048), row, NanoSplit::Every).is_err());
        for ranks in [1, 2, 4] {
            let mut layout = NanoRankLayout::empty(ranks);
            layout.aside = Some(0);
            for (start, split) in [
                (0, NanoSplit::Load),
                (2048, NanoSplit::Every),
                (4096, NanoSplit::Load),
            ] {
                layout.tensors.insert((0, start), row);
                layout.divide((0, start), row, split).unwrap();
            }
            assert_eq!(layout.arena_bytes(), vec![2048; ranks]);
            assert_eq!((layout.aside_bytes(), layout.loading_bytes()), (0, 4096));
            assert_eq!(layout.loading(0, 0).unwrap(), 0);
            assert_eq!(layout.loading(0, 4096).unwrap(), 2048);
            assert!(layout.loading(0, 2048).is_err() && layout.loading(0, 4100).is_err());
            for start in [0, 4096] {
                assert!(layout.locate(0, start).is_err());
                assert!((0..ranks + 2).all(|rank| layout.whole(rank, 0, start).is_err()));
                assert!((0..ranks + 2).all(|rank| layout.share(rank, 0, start).is_err()));
            }
            let source: Vec<_> = (0..6144_usize)
                .map(|at| (at * 7 + at / 251) as u8)
                .collect();
            let mut arenas = vec![vec![0_u8; 4096]; ranks + 2];
            for (index, chunk) in source.chunks(997).enumerate() {
                let put = |rank: usize, at: u64, part: &[u8]| {
                    arenas[rank][at as usize..][..part.len()].copy_from_slice(part);
                    Ok(())
                };
                let at = (index * 997) as u64;
                layout.write_verified(0, at, chunk, put).unwrap();
            }
            assert_eq!(arenas[ranks + 1][..2048], source[..2048]);
            assert_eq!(arenas[ranks + 1][2048..], source[4096..]);
            assert!(
                arenas[..ranks]
                    .iter()
                    .all(|own| own[..2048] == source[2048..4096])
            );
        }
    }

    #[test]
    fn an_alignment_or_length_overflow_cannot_advance_a_rank() {
        let mut layout = NanoRankLayout {
            tensors: BTreeMap::new(),
            cuts: BTreeMap::new(),
            shares: BTreeMap::new(),
            totals: vec![u64::MAX, u64::MAX - 255],
            aside: None,
            loading: None,
        };
        assert!(layout.add(0, 0, 1, Some(0)).is_err());
        assert!(layout.add(0, 0, 256, Some(1)).is_err());
        assert!(layout.add(0, 0, 1, Some(2)).is_err());
        assert!(layout.cuts.is_empty());
        assert_eq!(layout.arena_bytes(), [u64::MAX, u64::MAX - 255]);
    }
}
