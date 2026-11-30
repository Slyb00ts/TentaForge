// =============================================================================
// File: jpeg/fused.rs
// Description: The fused JPEG decode -> `resize-q8` (TF-P02-080 slice D): only the stored rows the resize reads are upsampled and converted, each straight through the horizontal pass's column taps (or, for an orientation that transposes, gathered at the columns the resize reads) into a compact set of rows, on one thread or a lease's participants; the EXIF orientation is a mapping of indices, never a rotated copy; the profile's tensor is then written from those rows. Bit-identical to decoding the upright image and preparing it.
// Example: let image = FusedImage::decode(&bytes, &header, &YUNET, isa, None)?; let prepared = image.finish(None)?;
// =============================================================================

//! **The resize reads few rows and columns.** `resize-q8` v1 makes destination pixel `(d, e)` from
//! the horizontal passes of upright rows `left(e)` and `right(e)`, each the blend of upright
//! columns `left(d)` and `right(d)` (processors.md §3.3). Of a large photograph it so reads at most
//! `2 · nh` rows and `2 · nw` columns. The decoder still decodes every block (the entropy-coded
//! data is serial, and the inverse DCT works on whole blocks), but a row the resize does not read
//! is neither upsampled nor converted, no full `rgb8` image is held, and a row it reads is reduced
//! to its `3 · nw` horizontal-pass bytes as soon as it is converted (`RowSink::accept`).
//!
//! **The orientation is a mapping.** The EXIF orientation (TIFF tag 274) shows stored pixel
//! `(sx, sy)` at upright `(x, y)`; [`Mapping`] states which upright axis each stored axis is and
//! whether it runs backwards. Orientations 1–4 keep the axes: upright row `y` is stored row `y` or
//! `h − 1 − y`, and a column tap names the stored columns of upright columns `left(d)` and
//! `right(d)`, mirrored or not — the same two pixels, so the same blend. Orientations 5–8 swap them:
//! upright rows are stored columns. The horizontal pass then runs along stored columns, so the
//! decoder gathers, of each stored row the resize reads (an upright column), the stored columns it
//! reads (the upright rows), in ascending order; [`FusedImage::finish`] then blends gathered rows
//! pairwise (the first pass along the upright `x`, which is stored `y`) and, along each result, the
//! gathered columns (the second pass along the upright `y`), in the contract's pass order, and
//! reads the content transposed into the tensor. Every byte is the same blend of the same two
//! bytes as `resize_q8` on the oriented image computes.
//!
//! **Memory.** No `rgb8` image and no orientation copy: the decoder's own buffers, the plan, the
//! compact rows (at most `2 · nh` rows of `3 · nw` bytes; transposed, `2 · nw` rows of at most
//! `3 · 2 · nh`), then the tensor and each participant's row ([`FusedShape`] computes every byte
//! from the header and the profile before anything is allocated).

use std::sync::atomic::{AtomicUsize, Ordering};

use tenta_cpu_simd::pool::MAX_PARTICIPANTS;
use tenta_cpu_simd::{Isa, Lease, WorkerPool};

use super::output::{RowSink, RowTarget};
use super::parallel::{Participants, eligible};
use super::{Decoder, JpegError, wanted_participants};
use crate::fit::{Geometry, geometry};
use crate::frame::FrameFormat;
use crate::image::{ImageHeader, ImageRefusal, InputRefusal, Orientation};
use crate::normalise::{ChannelOrder, InputElement, NormaliseSpec, NormaliseTables};
use crate::prepare::{
    BandScratch, CanvasPlacement, Content, RowTaps, band_scratch_bytes, produce_rows,
    row_taps_bytes, write_tensor,
};
use crate::profile::{Prepared, Profile};
use crate::refusal::TensorProcessorRefusal;
use crate::resize::{BlendRows, ColumnTaps, HorizontalTaps, axis_taps, column_taps_bytes};

/// **Which upright axis each stored axis is** (TIFF 6.0, tag 274): the displayed image shows stored
/// pixel `(sx, sy)` at `(x, y)` with, for orientation 2, `sx = w − 1 − x`; 3, both reversed; 4,
/// `sy = h − 1 − y`; 5, `(sx, sy) = (y, x)`; 6, `(y, h − 1 − x)`; 7, `(w − 1 − y, h − 1 − x)`; 8,
/// `(w − 1 − y, x)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mapping {
    /// Stored rows are upright columns (5–8).
    pub(crate) transposes: bool,
    /// The stored row index runs against its upright axis.
    pub(crate) reverse_rows: bool,
    /// The stored column index runs against its upright axis.
    pub(crate) reverse_columns: bool,
}

impl Mapping {
    pub(crate) const fn of(orientation: Orientation) -> Mapping {
        let (transposes, reverse_rows, reverse_columns) = match orientation.value() {
            2 => (false, false, true),
            3 => (false, true, true),
            4 => (false, true, false),
            5 => (true, false, false),
            6 => (true, true, false),
            7 => (true, true, true),
            8 => (true, false, true),
            _ => (false, false, false),
        };
        Mapping {
            transposes,
            reverse_rows,
            reverse_columns,
        }
    }
}

/// `index` along an axis of `length`, reversed or not.
#[inline]
const fn along(index: usize, length: usize, reverse: bool) -> usize {
    if reverse {
        length.saturating_sub(1).saturating_sub(index)
    } else {
        index
    }
}

/// How many distinct source indices `src → dst`'s plan reads (each destination index its left and
/// right). The left index never decreases and the right is the left or the next, so an index is
/// new exactly when it exceeds every one read before.
fn distinct_reads(src: usize, dst: usize) -> usize {
    let mut count = 0;
    let mut highest: Option<usize> = None;
    for (left, right, _) in axis_taps(src, dst) {
        for index in [left, right] {
            if highest.is_none_or(|h| index > h) {
                highest = Some(index);
                count += 1;
            }
        }
    }
    count
}

/// What a compact row holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Orientations 1–4, the content narrower than the columns read: a wanted row's horizontal
    /// pass (`3 · nw` bytes), made as the row is converted.
    Passed,
    /// Orientations 1–4, fewer columns read than the content is wide (an upscaled width): the
    /// wanted row's pixels at the columns read, in ascending order; the horizontal pass is made by
    /// the finish (so a compact row is never wider than the decoded one).
    Gathered,
    /// Orientations 5–8: a wanted stored row (an upright column) at the stored columns read (the
    /// upright rows), in ascending order.
    Transposed,
}

/// **The sizes of a fused decode of a file for a profile**, from the header and the profile alone:
/// what [`FusedImage::decode`] allocates and what [`FusedImage::finish`] allocates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FusedShape {
    width: usize,
    height: usize,
    mapping: Mapping,
    placement: CanvasPlacement,
    mode: Mode,
    /// Stored rows the resize reads.
    rows: usize,
    /// Pixels of a compact row: `nw` (passed), or the stored columns the resize reads.
    columns: usize,
}

impl FusedShape {
    /// The shape of `header`'s file prepared by `profile`, and the fit's geometry.
    pub(crate) fn of(
        header: &ImageHeader,
        profile: &Profile,
    ) -> Result<(FusedShape, Geometry), TensorProcessorRefusal> {
        if !profile.accepts.first().copied().unwrap_or(false) {
            return Err(TensorProcessorRefusal::FrameFormat);
        }
        crate::frame::frame_length(FrameFormat::Rgb8, profile.fit.side, profile.fit.side)?;
        let (upright_w, upright_h) = header.upright();
        let geometry = geometry(upright_w, upright_h, &profile.fit)?;
        let placement = CanvasPlacement::of(&geometry, &profile.fit);
        let (width, height) = header.stored();
        let (width, height) = (width as usize, height as usize);
        let mapping = Mapping::of(header.orientation());
        let (mode, rows, columns) = if mapping.transposes {
            // Upright columns are stored rows, upright rows stored columns.
            (
                Mode::Transposed,
                distinct_reads(height, placement.nw),
                distinct_reads(width, placement.nh),
            )
        } else {
            let read = distinct_reads(width, placement.nw);
            let rows = distinct_reads(height, placement.nh);
            if read < placement.nw {
                (Mode::Gathered, rows, read)
            } else {
                (Mode::Passed, rows, placement.nw)
            }
        };
        Ok((
            FusedShape {
                width,
                height,
                mapping,
                placement,
                mode,
                rows,
                columns,
            },
            geometry,
        ))
    }

    /// A compact row's bytes.
    fn row_bytes(&self) -> usize {
        3 * self.columns
    }

    /// The plan's bytes ([`FusedPlan`]): each stored row's rank (and, gathering, each stored
    /// column's while the plan is made), the taps over a decoded row, the row pairs and, gathering,
    /// the second pass's column taps.
    pub(crate) fn plan_bytes(&self) -> u64 {
        let CanvasPlacement { nw, nh, .. } = self.placement;
        let (nw, nh) = (nw as u64, nh as u64);
        let (w, h) = (self.width as u64, self.height as u64);
        let ranks = 4 * (h + 1);
        let row_taps = column_taps_bytes(self.columns as u64);
        match self.mode {
            Mode::Passed => ranks + row_taps + row_taps_bytes(nh),
            Mode::Gathered => {
                ranks + 4 * (w + 1) + row_taps + row_taps_bytes(nh) + column_taps_bytes(nw)
            }
            Mode::Transposed => {
                ranks + 4 * (w + 1) + row_taps + row_taps_bytes(nw) + column_taps_bytes(nh)
            }
        }
    }

    /// The compact rows' bytes.
    pub(crate) fn rows_bytes(&self) -> u64 {
        self.rows as u64 * self.row_bytes() as u64
    }

    /// What [`FusedImage::finish`] allocates beside the compact rows: the tensor and each
    /// participant's content row (gathering, also its two horizontal-pass rows); transposed, also
    /// the content stored by columns (`nw` columns of `3 · nh`) and each participant's first-pass
    /// row.
    pub(crate) fn finish_bytes(&self) -> u64 {
        let CanvasPlacement { nw, nh, .. } = self.placement;
        let (nw, nh) = (nw as u64, nh as u64);
        let participants = MAX_PARTICIPANTS as u64;
        let rows = participants * band_scratch_bytes(nw, self.mode == Mode::Gathered);
        let transposed = if self.mode == Mode::Transposed {
            nw * 3 * nh + participants * self.row_bytes() as u64
        } else {
            0
        };
        self.placement.tensor_bytes() + rows + transposed
    }
}

/// The ranks of the indices `0..length` a plan reads: `below[i]` is how many read indices are
/// below `i` (`length + 1` entries), so `i` is read when `below[i + 1] > below[i]`, and its rank is
/// `below[i]`.
struct Ranks {
    below: Vec<u32>,
}

impl Ranks {
    /// The ranks of the indices `src → dst`'s plan reads, each mapped by `map` into `0..length`.
    fn new(length: usize, src: usize, dst: usize, map: impl Fn(usize) -> usize) -> Option<Ranks> {
        let mut below = Vec::new();
        below.try_reserve_exact(length + 1).ok()?;
        below.resize(length + 1, 0);
        for (left, right, _) in axis_taps(src, dst) {
            for index in [left, right] {
                if let Some(slot) = below.get_mut(map(index)) {
                    *slot = 1;
                }
            }
        }
        // The marks become an exclusive prefix count in place.
        let mut count = 0_u32;
        for slot in &mut below {
            let marked = *slot != 0;
            *slot = count;
            count += u32::from(marked);
        }
        Some(Ranks { below })
    }

    #[inline]
    fn rank(&self, index: usize) -> Option<usize> {
        let at = *self.below.get(index)?;
        (*self.below.get(index + 1)? > at).then_some(at as usize)
    }

    /// How many read indices are below `index` (clamped to the length).
    #[inline]
    fn count_below(&self, index: usize) -> usize {
        let last = self.below.len().saturating_sub(1);
        self.below.get(index.min(last)).copied().unwrap_or(0) as usize
    }

    fn count(&self) -> usize {
        self.below.last().copied().unwrap_or(0) as usize
    }

    /// The gather of the read indices over a row of pixels, in ascending order (`blend(x, x, 0) =
    /// x`).
    fn gather(&self, length: usize) -> Option<ColumnTaps> {
        let mut read = (0..length).filter(|x| self.rank(*x).is_some());
        ColumnTaps::new(self.count(), |_| read.next().map(|x| (x, x, 0)))
    }
}

/// **What the decoder and the finish read**: which stored rows are wanted and their ranks, the
/// column taps a decoded row goes through, and the taps the finish blends the compact rows with.
struct FusedPlan {
    shape: FusedShape,
    rows: Ranks,
    /// Over a decoded stored row: the horizontal pass's taps (passed), or the gather of the stored
    /// columns read.
    columns: ColumnTaps,
    /// Passed and gathered: per content row, its two compact rows. Transposed: per content column,
    /// its two compact rows (the first pass, along the upright `x`).
    pairs: RowTaps,
    /// Gathered: over a compact row, the horizontal pass per content column. Transposed: over a
    /// first-pass row (one pixel per gathered column), the second pass per content row.
    second: ColumnTaps,
}

impl FusedPlan {
    fn new(shape: FusedShape) -> Option<FusedPlan> {
        let FusedShape {
            width,
            height,
            mapping,
            placement,
            mode,
            ..
        } = shape;
        let (nw, nh) = (placement.nw, placement.nh);
        let row = |u: usize| along(u, height, mapping.reverse_rows);
        let column = |v: usize| along(v, width, mapping.reverse_columns);
        // The axis the stored rows are: upright y (1–4), upright x (5–8).
        let (row_dst, column_dst) = if mapping.transposes {
            (nw, nh)
        } else {
            (nh, nw)
        };
        let rows = Ranks::new(height, height, row_dst, row)?;
        let mut row_taps = axis_taps(height, row_dst);
        let pairs = RowTaps::new(row_dst, |_| {
            let (left, right, weight) = row_taps.next()?;
            Some((rows.rank(row(left))?, rows.rank(row(right))?, weight))
        })?;
        let (columns, second) = match mode {
            Mode::Passed => {
                let mut taps = axis_taps(width, nw);
                let columns = ColumnTaps::new(nw, |_| {
                    let (left, right, weight) = taps.next()?;
                    Some((column(left), column(right), weight))
                })?;
                (columns, ColumnTaps::default())
            }
            Mode::Gathered | Mode::Transposed => {
                let read = Ranks::new(width, width, column_dst, column)?;
                let columns = read.gather(width)?;
                let mut taps = axis_taps(width, column_dst);
                let second = ColumnTaps::new(column_dst, |_| {
                    let (left, right, weight) = taps.next()?;
                    Some((read.rank(column(left))?, read.rank(column(right))?, weight))
                })?;
                (columns, second)
            }
        };
        Some(FusedPlan {
            shape,
            rows,
            columns,
            pairs,
            second,
        })
    }
}

/// One participant's (or the one thread's) part of the compact rows: ranks `first..` of them.
struct FusedChunk<'t> {
    plan: &'t FusedPlan,
    isa: Isa,
    rows: &'t mut [u8],
    first: usize,
    accepted: &'t AtomicUsize,
}

impl RowSink for FusedChunk<'_> {
    #[inline]
    fn wants(&self, y: usize) -> bool {
        self.plan.rows.rank(y).is_some()
    }

    #[inline]
    fn row(&mut self, _y: usize) -> Option<&mut [u8]> {
        None
    }

    fn accept(&mut self, y: usize, rgb: &[u8]) {
        let Some(rank) = self.plan.rows.rank(y) else {
            return;
        };
        let bytes = self.plan.shape.row_bytes();
        let start = rank.saturating_sub(self.first) * bytes;
        let Some(out) = self.rows.get_mut(start..start + bytes) else {
            return;
        };
        self.isa.dispatch(HorizontalTaps {
            source: rgb,
            taps: &self.plan.columns,
            out,
        });
        self.accepted.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn own_row(&self) -> bool {
        true
    }
}

/// The whole of the compact rows: the one-thread sink, and the target the chunks are cut from.
struct FusedTarget<'t> {
    whole: FusedChunk<'t>,
}

impl RowSink for FusedTarget<'_> {
    #[inline]
    fn wants(&self, y: usize) -> bool {
        self.whole.wants(y)
    }

    #[inline]
    fn row(&mut self, _y: usize) -> Option<&mut [u8]> {
        None
    }

    fn accept(&mut self, y: usize, rgb: &[u8]) {
        self.whole.accept(y, rgb);
    }

    #[inline]
    fn own_row(&self) -> bool {
        true
    }
}

impl RowTarget for FusedTarget<'_> {
    type Chunk<'c>
        = FusedChunk<'c>
    where
        Self: 'c;

    fn begin_chunks(&mut self) -> Result<(), JpegError> {
        Ok(())
    }

    fn split<'c>(&'c mut self, ranges: &[(usize, usize)], chunks: &mut [Option<FusedChunk<'c>>]) {
        let (plan, isa, accepted) = (self.whole.plan, self.whole.isa, self.whole.accepted);
        let bytes = plan.shape.row_bytes();
        let mut rest: &mut [u8] = &mut *self.whole.rows;
        for ((first, end), slot) in ranges.iter().zip(chunks.iter_mut()) {
            // The wanted rows among stored rows `first..end` are ranks `low..high`, in order.
            let (low, high) = (plan.rows.count_below(*first), plan.rows.count_below(*end));
            let (mine, after) =
                rest.split_at_mut((high.saturating_sub(low) * bytes).min(rest.len()));
            *slot = Some(FusedChunk {
                plan,
                isa,
                rows: mine,
                first: low,
                accepted,
            });
            rest = after;
        }
    }
}

/// **A JPEG decoded for one profile** (slice D): the plan and the compact rows the resize reads,
/// before the profile's tensor is written.
pub(crate) struct FusedImage {
    plan: FusedPlan,
    rows: Vec<u8>,
    geometry: Geometry,
    normalise: NormaliseSpec,
    isa: Isa,
}

impl std::fmt::Debug for FusedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedImage")
            .field("geometry", &self.geometry)
            .field("rows", &self.plan.shape.rows)
            .field("columns", &self.plan.shape.columns)
            .finish_non_exhaustive()
    }
}

impl FusedImage {
    /// **Decodes `data`, whose header walk read `header`, into the rows `profile`'s resize
    /// reads**, with the kernels at `isa`'s level, on `participants` (none: the calling thread).
    /// Allocates only what [`FusedShape`] counts: the plan, the compact rows (zero pages the
    /// participants fault in), the decoder's buffers and its participants' scratch.
    ///
    /// # Errors
    /// The decoder's refusals, as `image-decode` v1 names them (the same as decoding the image
    /// whole); `Malformed` when `header` is not of `data`; the profile's refusals of its input
    /// (a format it does not take, a canvas outside the frame limits).
    pub(crate) fn decode(
        data: &[u8],
        header: &ImageHeader,
        profile: &Profile,
        isa: Isa,
        participants: Option<Participants<'_, '_>>,
    ) -> Result<FusedImage, InputRefusal> {
        if !header.is_jpeg_of(data) {
            return Err(InputRefusal::Image(ImageRefusal::Malformed(
                "not the JPEG this header was read from",
            )));
        }
        let (shape, geometry) = FusedShape::of(header, profile).map_err(InputRefusal::Processor)?;
        let refused = |bytes: u64| InputRefusal::Image(ImageRefusal::Allocation { bytes });
        let plan = FusedPlan::new(shape).ok_or(refused(shape.plan_bytes()))?;
        let length =
            usize::try_from(shape.rows_bytes()).map_err(|_| refused(shape.rows_bytes()))?;
        let mut rows =
            tenta_cpu_simd::memory::try_zeroed_bytes(length).ok_or(refused(shape.rows_bytes()))?;
        let (width, height) = header.stored();
        let accepted = AtomicUsize::new(0);
        {
            let mut target = FusedTarget {
                whole: FusedChunk {
                    plan: &plan,
                    isa,
                    rows: &mut rows,
                    first: 0,
                    accepted: &accepted,
                },
            };
            let decode = || -> Result<(), JpegError> {
                let mut decoder = Decoder::read(data, width, height, isa)?;
                match participants {
                    Some(participants) if eligible(height, participants.most()) => {
                        decoder.parallel(&mut target, participants, &mut ())
                    }
                    _ => decoder.decode(&mut target, &mut ()),
                }
            };
            decode().map_err(|e| InputRefusal::Image(ImageRefusal::from(e)))?;
        }
        if accepted.into_inner() != plan.rows.count() {
            return Err(InputRefusal::Image(ImageRefusal::Malformed(
                "the JPEG decoder wrote too few rows",
            )));
        }
        Ok(FusedImage {
            plan,
            rows,
            geometry,
            normalise: profile.normalise,
            isa,
        })
    }

    /// [`FusedImage::decode`] on `lease`'s participants as it is (tests and measurements choose the
    /// lease): every participant count decodes the same rows.
    ///
    /// # Errors
    /// As [`FusedImage::decode`].
    pub(crate) fn decode_leased(
        data: &[u8],
        header: &ImageHeader,
        profile: &Profile,
        isa: Isa,
        lease: &mut Lease<'_>,
    ) -> Result<FusedImage, InputRefusal> {
        FusedImage::decode(
            data,
            header,
            profile,
            isa,
            Some(Participants::Leased(lease)),
        )
    }

    /// The upright frame's width and height (answers are in its pixels).
    #[must_use]
    pub(crate) fn upright(&self) -> (u32, u32) {
        self.geometry.frame()
    }

    /// **The profile's tensor from the compact rows** (the fit's placement, `normalise`), on
    /// `lease`'s participants (none: the calling thread), every participant count giving the same
    /// bits. Allocates only what [`FusedShape::finish_bytes`] counts.
    ///
    /// # Errors
    /// `FrameExtent` when an allocation is refused; `FrameLength` when the rows do not hold what
    /// the plan reads (a defect, never a file's).
    pub(crate) fn finish(
        self,
        element: InputElement,
        mut lease: Option<&mut Lease<'_>>,
    ) -> Result<Prepared, TensorProcessorRefusal> {
        let FusedImage {
            plan,
            rows,
            geometry,
            normalise,
            isa,
        } = self;
        let shape = plan.shape;
        let placement = shape.placement;
        let refused = TensorProcessorRefusal::FrameExtent;
        let tables = NormaliseTables::new(&normalise, ChannelOrder::Rgb, element);
        let participants = lease
            .as_ref()
            .map_or(1, |l| l.participants())
            .clamp(1, MAX_PARTICIPANTS);
        let mut scratch: [BandScratch; MAX_PARTICIPANTS] = Default::default();
        for slot in scratch.iter_mut().take(participants) {
            *slot = BandScratch::new(placement.nw, shape.mode == Mode::Gathered).ok_or(refused)?;
        }
        let side = placement.side as u64;
        let finished = |tensor| Prepared {
            tensor,
            element,
            dims: [1, 3, side, side],
            geometry,
        };
        let row_bytes = shape.row_bytes();
        let tensor = match shape.mode {
            Mode::Passed => write_tensor(
                &Content::Rows {
                    rows: &rows,
                    row_bytes,
                    taps: &plan.pairs,
                },
                &placement,
                &tables,
                isa,
                lease,
                scratch.get_mut(..participants).unwrap_or_default(),
            )?,
            Mode::Gathered => write_tensor(
                &Content::Frame {
                    data: &rows,
                    row_bytes,
                    columns: &plan.second,
                    rows: &plan.pairs,
                },
                &placement,
                &tables,
                isa,
                lease,
                scratch.get_mut(..participants).unwrap_or_default(),
            )?,
            Mode::Transposed => {
                // Content column `d` (`nh` pixels) is the second pass along the first pass of the
                // two gathered rows `pairs` names for it; each participant blends into its own row.
                let column_bytes = 3 * placement.nh;
                let mut columns = vec![0_u8; placement.nw * column_bytes];
                let mut first_pass: [Vec<u8>; MAX_PARTICIPANTS] = Default::default();
                for slot in first_pass.iter_mut().take(participants) {
                    let mut row = Vec::new();
                    row.try_reserve_exact(row_bytes).map_err(|_| refused)?;
                    row.resize(row_bytes, 0);
                    *slot = row;
                }
                produce_rows(
                    &mut columns,
                    column_bytes,
                    lease.as_deref_mut(),
                    first_pass.get_mut(..participants).unwrap_or_default(),
                    &|d0, out, first| {
                        for (d, out) in (d0..).zip(out.chunks_exact_mut(column_bytes)) {
                            let Some((upper, lower, weight)) = plan.pairs.tap(d) else {
                                continue;
                            };
                            let (Some(upper), Some(lower)) = (
                                rows.get(upper * row_bytes..(upper + 1) * row_bytes),
                                rows.get(lower * row_bytes..(lower + 1) * row_bytes),
                            ) else {
                                continue;
                            };
                            isa.dispatch(BlendRows {
                                upper,
                                lower,
                                weight,
                                out: &mut *first,
                            });
                            isa.dispatch(HorizontalTaps {
                                source: first,
                                taps: &plan.second,
                                out,
                            });
                        }
                    },
                );
                drop(first_pass);
                drop(rows);
                write_tensor(
                    &Content::Columns {
                        columns: &columns,
                        column_bytes,
                    },
                    &placement,
                    &tables,
                    isa,
                    lease,
                    scratch.get_mut(..participants).unwrap_or_default(),
                )?
            }
        };
        Ok(finished(tensor))
    }
}

/// `FusedImage::decode` then `FusedImage::finish` on the calling thread, kernels at `isa`'s
/// level: the profile's tensor of a JPEG, bit-identical to `profile.prepare` of its upright
/// decode.
///
/// # Errors
/// As `FusedImage::decode` and `FusedImage::finish`.
pub fn decode_prepare_at(
    data: &[u8],
    header: &ImageHeader,
    profile: &Profile,
    isa: Isa,
) -> Result<Prepared, InputRefusal> {
    FusedImage::decode(data, header, profile, isa, None)?
        .finish(InputElement::F32, None)
        .map_err(InputRefusal::Processor)
}

/// [`decode_prepare_at`] on `lease`'s participants (tests and measurements choose the lease):
/// every participant count gives the same bits.
///
/// # Errors
/// As [`decode_prepare_at`].
pub fn decode_prepare_leased(
    data: &[u8],
    header: &ImageHeader,
    profile: &Profile,
    isa: Isa,
    lease: &mut Lease<'_>,
) -> Result<Prepared, InputRefusal> {
    FusedImage::decode(
        data,
        header,
        profile,
        isa,
        Some(Participants::Leased(lease)),
    )?
    .finish(InputElement::F32, Some(lease))
    .map_err(InputRefusal::Processor)
}

/// **The fused decode on `pool`, as the serving path runs it**: a lease in flight with no helper
/// from the start, widened for the decode's parallel phase as the whole decode widens it, and
/// again for the finish's bands; the pool grants fewer under load, down to the caller alone.
///
/// # Errors
/// As [`decode_prepare_at`].
pub fn decode_prepare_pooled(
    data: &[u8],
    header: &ImageHeader,
    profile: &Profile,
    isa: Isa,
    pool: &WorkerPool,
) -> Result<Prepared, InputRefusal> {
    let mut lease = pool.lease(1);
    let image = decode_pooled(data, header, profile, isa, &mut lease)?;
    finish_pooled(image, profile, InputElement::F32, &mut lease).map_err(InputRefusal::Processor)
}

/// The fused decode's first half on a lease in flight (`lease(1)`), widened only for the decode's
/// parallel phase when the image asks for several participants.
pub(crate) fn decode_pooled(
    data: &[u8],
    header: &ImageHeader,
    profile: &Profile,
    isa: Isa,
    lease: &mut Lease<'_>,
) -> Result<FusedImage, InputRefusal> {
    let (width, height) = header.stored();
    let wanted = wanted_participants(width, height);
    let participants = (wanted > 1).then_some(Participants::Widened { lease, wanted });
    FusedImage::decode(data, header, profile, isa, participants)
}

/// The fused decode's second half on a lease in flight, widened for the bands and returned after.
pub(crate) fn finish_pooled(
    image: FusedImage,
    profile: &Profile,
    element: InputElement,
    lease: &mut Lease<'_>,
) -> Result<Prepared, TensorProcessorRefusal> {
    lease.widen(crate::prepare::wanted_participants(
        profile.fit.side as usize,
    ));
    let prepared = image.finish(element, Some(lease));
    lease.return_helpers();
    prepared
}
