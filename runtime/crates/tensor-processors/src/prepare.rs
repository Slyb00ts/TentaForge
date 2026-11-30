// =============================================================================
// File: prepare.rs
// Description: The preparation engine (TF-P02-080 prepare SIMD and banding, slice D): `resize-q8` to the fit's content size, the fit's placement and `normalise` written straight into the tensor's three planes, band by band of canvas rows on a lease of the shared CPU pool, from an upright frame, from horizontal-pass rows a fused JPEG decode produced, or from a content image.
// Example: let tensor = write_tensor(&Content::Frame { .. }, &placement, &tables, isa, Some(&mut lease))?;
// =============================================================================

//! **What it computes.** Exactly what `fit` v1 followed by `normalise` v1 compute (processors.md
//! §3.3–§3.5): the content is the `resize-q8` of the frame to the fit's content size, placed at
//! the fit's offset on a canvas of the pad byte, and every canvas byte becomes its channel's
//! binary32 value. The engine never builds the canvas: each canvas row is normalised as it is
//! made, the pad parts from the pad byte's value, the content part from the content row. Every
//! content byte is the same [`crate::resize::blend`] of the same two horizontal-pass bytes as
//! `resize_q8` computes, and every tensor value the same table entry `normalise` reads, so the
//! tensor is bit-identical to `normalise(fit(frame))`.
//!
//! **Bands.** The canvas rows are cut into bands (a [`PlaneSplit`] of the tensor's three planes by
//! rows), and a lease's participants take bands from a shared counter; one participant runs them
//! in order. A band that starts mid-content recomputes the one or two horizontal-pass rows its
//! first content row reads, so no band depends on another. Each participant's rows
//! ([`BandScratch`]) are allocated by the calling thread before the step; the pool's workers
//! allocate nothing.

use std::sync::Mutex;

use tenta_cpu_simd::bands::{Grid, PlaneSplit};
use tenta_cpu_simd::pool::MAX_PARTICIPANTS;
use tenta_cpu_simd::{Isa, Lease};

use crate::fit::{FitSpec, Geometry};
use crate::normalise::{InputElement, NormaliseRow, NormaliseTables, planar_bytes};
use crate::refusal::TensorProcessorRefusal;
use crate::resize::{BlendRows, ColumnTaps, HorizontalTaps};

/// Canvas rows per participant a preparation asks the pool for: one per 64 rows, so a 640-row
/// canvas asks for eight. Below that a step's cost (tens of microseconds) is not repaid.
pub(crate) const ROWS_PER_PARTICIPANT: usize = 64;

/// Bands per participant: more than one, so that a participant that finishes early takes another.
const BANDS_PER_PARTICIPANT: usize = 4;

/// Participants a canvas of `side` rows asks for: one per [`ROWS_PER_PARTICIPANT`] rows, at least
/// one, at most the pool's per-request ceiling.
#[must_use]
pub(crate) fn wanted_participants(side: usize) -> usize {
    (side / ROWS_PER_PARTICIPANT).clamp(1, MAX_PARTICIPANTS)
}

/// Where the content sits on the canvas (§3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CanvasPlacement {
    pub(crate) side: usize,
    pub(crate) nw: usize,
    pub(crate) nh: usize,
    pub(crate) px: usize,
    pub(crate) py: usize,
    pub(crate) pad: u8,
}

impl CanvasPlacement {
    /// The placement a fit's geometry gives (a stretch covers the whole canvas).
    pub(crate) fn of(geometry: &Geometry, spec: &FitSpec) -> CanvasPlacement {
        let side = spec.side as usize;
        let (nw, nh, px, py) = match *geometry {
            Geometry::Stretch { .. } => (side, side, 0, 0),
            Geometry::LetterboxCentred { nw, nh, px, py, .. } => {
                (nw as usize, nh as usize, px as usize, py as usize)
            }
            Geometry::LetterboxTopLeft { nw, nh, .. } => (nw as usize, nh as usize, 0, 0),
        };
        CanvasPlacement {
            side,
            nw,
            nh,
            px,
            py,
            pad: spec.pad,
        }
    }

    /// The most bytes a tensor takes: three planes of `side²` binary32 values (a tensor of bytes is a quarter).
    pub(crate) fn tensor_bytes(&self) -> u64 {
        12 * self.side as u64 * self.side as u64
    }
}

/// The vertical pass's taps over a set of horizontal-pass rows: for content row `e`, the indices of
/// its upper and lower rows in the set and its right weight.
#[derive(Clone, Debug, Default)]
pub(crate) struct RowTaps {
    pub(crate) upper: Vec<u32>,
    pub(crate) lower: Vec<u32>,
    pub(crate) weight: Vec<u16>,
}

/// The bytes [`RowTaps`] of `rows` content rows hold.
#[must_use]
pub(crate) const fn row_taps_bytes(rows: u64) -> u64 {
    10 * rows
}

impl RowTaps {
    /// Taps of `count` content rows, `tap(e)` giving each one's upper and lower row index and its
    /// right weight; `None` when an allocation is refused, a tap is missing or an index does not
    /// fit 32 bits.
    pub(crate) fn new(
        count: usize,
        mut tap: impl FnMut(usize) -> Option<(usize, usize, u16)>,
    ) -> Option<RowTaps> {
        let mut taps = RowTaps::default();
        taps.upper.try_reserve_exact(count).ok()?;
        taps.lower.try_reserve_exact(count).ok()?;
        taps.weight.try_reserve_exact(count).ok()?;
        for e in 0..count {
            let (upper, lower, weight) = tap(e)?;
            taps.upper.push(u32::try_from(upper).ok()?);
            taps.lower.push(u32::try_from(lower).ok()?);
            taps.weight.push(weight);
        }
        Some(taps)
    }

    /// Content row `e`'s upper and lower row and its right weight.
    #[inline]
    pub(crate) fn tap(&self, e: usize) -> Option<(usize, usize, u32)> {
        Some((
            *self.upper.get(e)? as usize,
            *self.lower.get(e)? as usize,
            u32::from(*self.weight.get(e)?),
        ))
    }
}

/// Where the content's rows come from.
pub(crate) enum Content<'a> {
    /// Source rows (`row_bytes` each: an upright frame's, or the rows a fused decode gathered):
    /// each content row blends the horizontal passes of the two source rows `rows` names, computed
    /// through `columns`.
    Frame {
        data: &'a [u8],
        row_bytes: usize,
        columns: &'a ColumnTaps,
        rows: &'a RowTaps,
    },
    /// Horizontal-pass rows already made (`row_bytes = 3 · nw` each, a fused decode's): each content
    /// row blends the two `taps` names.
    Rows {
        rows: &'a [u8],
        row_bytes: usize,
        taps: &'a RowTaps,
    },
    /// The content stored by columns (a transposing orientation's): `nw` columns of
    /// `column_bytes = 3 · nh` bytes, content row `e` being pixel `e` of every column.
    Columns {
        columns: &'a [u8],
        column_bytes: usize,
    },
}

/// One participant's rows: two horizontal-pass rows (a frame's), with the source rows they hold,
/// and the content row.
#[derive(Debug, Default)]
pub(crate) struct BandScratch {
    upper: Vec<u8>,
    lower: Vec<u8>,
    upper_at: Option<usize>,
    lower_at: Option<usize>,
    row: Vec<u8>,
}

/// The bytes one participant's [`BandScratch`] holds for content `nw` pixels wide (two
/// horizontal-pass rows only for a frame).
#[must_use]
pub(crate) const fn band_scratch_bytes(nw: u64, frame: bool) -> u64 {
    if frame { 9 * nw } else { 3 * nw }
}

impl BandScratch {
    /// The rows for content `nw` pixels wide; `None` when an allocation is refused.
    pub(crate) fn new(nw: usize, frame: bool) -> Option<BandScratch> {
        let line = nw.checked_mul(3)?;
        let zeroed = |len: usize| -> Option<Vec<u8>> {
            let mut v = Vec::new();
            v.try_reserve_exact(len).ok()?;
            v.resize(len, 0);
            Some(v)
        };
        Some(BandScratch {
            upper: if frame { zeroed(line)? } else { Vec::new() },
            lower: if frame { zeroed(line)? } else { Vec::new() },
            upper_at: None,
            lower_at: None,
            row: zeroed(line)?,
        })
    }
}

/// Content row `e`, made in `scratch` unless the content is an image.
fn content_row<'s>(
    content: &'s Content<'_>,
    e: usize,
    scratch: &'s mut BandScratch,
    isa: Isa,
) -> Option<&'s [u8]> {
    match *content {
        Content::Columns {
            columns,
            column_bytes,
        } => {
            let at = 3 * e;
            for (pixel, column) in scratch
                .row
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(columns.chunks_exact(column_bytes.max(1)))
            {
                let source = column.get(at..at + 3)?;
                pixel.copy_from_slice(source);
            }
            Some(&scratch.row)
        }
        Content::Rows {
            rows,
            row_bytes,
            taps,
        } => {
            let (upper, lower, weight) = taps.tap(e)?;
            let upper = rows.get(upper * row_bytes..(upper + 1) * row_bytes)?;
            let lower = rows.get(lower * row_bytes..(lower + 1) * row_bytes)?;
            isa.dispatch(BlendRows {
                upper,
                lower,
                weight,
                out: &mut scratch.row,
            });
            Some(&scratch.row)
        }
        Content::Frame {
            data,
            row_bytes,
            columns,
            rows,
        } => {
            let (top, bottom, weight) = rows.tap(e)?;
            let weight = weight as u16;
            let pass = |row: usize, out: &mut [u8]| {
                isa.dispatch(HorizontalTaps {
                    source: data.get(row * row_bytes..).unwrap_or_default(),
                    taps: columns,
                    out,
                });
            };
            // The two-row walk of `resize_q8`: `left` never decreases within a band.
            let s = &mut *scratch;
            if s.upper_at != Some(top) {
                if s.lower_at == Some(top) {
                    core::mem::swap(&mut s.upper, &mut s.lower);
                    s.lower_at = None;
                } else {
                    pass(top, &mut s.upper);
                }
                s.upper_at = Some(top);
            }
            if s.lower_at != Some(bottom) {
                if bottom == top {
                    s.lower.copy_from_slice(&s.upper);
                } else {
                    pass(bottom, &mut s.lower);
                }
                s.lower_at = Some(bottom);
            }
            isa.dispatch(BlendRows {
                upper: &s.upper,
                lower: &s.lower,
                weight: u32::from(weight),
                out: &mut s.row,
            });
            Some(&s.row)
        }
    }
}

/// One element repeated over `out`: `value` whole (binary32), or its first byte.
#[inline]
fn fill(out: &mut [u8], value: [u8; 4], element: InputElement) {
    match element {
        InputElement::F32 => out.as_chunks_mut::<4>().0.fill(value),
        InputElement::Byte => out.fill(value[0]),
    }
}

/// Canvas rows `r0..` into the band's three plane slices (`width · side` bytes per row each, `width` the
/// element's).
fn write_band(
    content: &Content<'_>,
    placement: &CanvasPlacement,
    tables: &NormaliseTables,
    isa: Isa,
    r0: usize,
    planes: [&mut [u8]; 3],
    scratch: &mut BandScratch,
) -> Result<(), TensorProcessorRefusal> {
    let CanvasPlacement {
        side,
        nw,
        nh,
        px,
        py,
        pad,
    } = *placement;
    let element = tables.element;
    let width = element.width();
    let stride = width * side;
    let pads = [0, 1, 2].map(|c| tables.element_bytes(c, pad));
    let [p0, p1, p2] = planes;
    let rows = p0
        .chunks_exact_mut(stride)
        .zip(p1.chunks_exact_mut(stride))
        .zip(p2.chunks_exact_mut(stride));
    // A band starts its two-row walk afresh: it never depends on another band's rows.
    scratch.upper_at = None;
    scratch.lower_at = None;
    for (r, ((o0, o1), o2)) in (r0..).zip(rows) {
        let mut planes = [o0, o1, o2];
        let Some(e) = r.checked_sub(py).filter(|e| *e < nh) else {
            for (plane, value) in planes.iter_mut().zip(pads) {
                fill(plane, value, element);
            }
            continue;
        };
        let row =
            content_row(content, e, scratch, isa).ok_or(TensorProcessorRefusal::FrameLength)?;
        let mut parts: [&mut [u8]; 3] = [&mut [], &mut [], &mut []];
        for ((plane, value), part) in planes.iter_mut().zip(pads).zip(parts.iter_mut()) {
            let (left, rest) = plane.split_at_mut((width * px).min(plane.len()));
            fill(left, value, element);
            let (middle, right) = rest.split_at_mut((width * nw).min(rest.len()));
            fill(right, value, element);
            *part = middle;
        }
        match element {
            InputElement::F32 => isa.dispatch(NormaliseRow {
                pixels: row,
                tables,
                planes: parts,
            }),
            InputElement::Byte => planar_bytes(row, tables, parts),
        }
    }
    Ok(())
}

/// **The tensor of `content` placed by `placement`**, normalised by `tables`: `12 · side²` bytes, or
/// `3 · side²` where the tables' element is the byte, on `lease`'s participants (none: the calling thread alone), each with its `scratch` (one per
/// participant the step uses; fewer narrows it).
///
/// # Errors
/// `FrameLength` when the content does not hold a row the placement reads (a caller's bug, never
/// a frame's); `FrameExtent` when the tensor's grid cannot be made.
pub(crate) fn write_tensor(
    content: &Content<'_>,
    placement: &CanvasPlacement,
    tables: &NormaliseTables,
    isa: Isa,
    lease: Option<&mut Lease<'_>>,
    scratch: &mut [BandScratch],
) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let side = placement.side;
    let width = tables.element.width();
    let plane_bytes = side
        .checked_mul(side)
        .and_then(|n| n.checked_mul(width))
        .ok_or(TensorProcessorRefusal::FrameExtent)?;
    let mut tensor = vec![0_u8; 3 * plane_bytes];
    let participants = lease
        .as_ref()
        .map_or(1, |lease| lease.participants())
        .min(scratch.len())
        .max(1);
    let bands = if participants == 1 {
        1
    } else {
        (participants * BANDS_PER_PARTICIPANT).min(side.max(1))
    };
    let grid = Grid::new(3, plane_bytes, 3, width * side.max(1), bands)
        .map_err(|_| TensorProcessorRefusal::FrameExtent)?;
    let split =
        PlaneSplit::new(&mut tensor, grid).map_err(|_| TensorProcessorRefusal::FrameExtent)?;
    let failure: Mutex<Option<TensorProcessorRefusal>> = Mutex::new(None);
    let task = |band: usize, scratch: &mut BandScratch| {
        let Some(mut cell) = split.claim(band) else {
            return;
        };
        let r0 = cell.span().start / (width * side.max(1));
        let Some(planes) = cell.planes_mut::<3>(0, 3) else {
            return;
        };
        if let Err(refusal) = write_band(content, placement, tables, isa, r0, planes, scratch) {
            let mut slot = failure
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.get_or_insert(refusal);
        }
    };
    match lease {
        Some(lease) if participants > 1 => {
            let scratch = scratch.get_mut(..participants).unwrap_or_default();
            lease
                .run_with_scratch(bands, scratch, &task)
                .map_err(|_| TensorProcessorRefusal::FrameExtent)?;
        }
        _ => {
            let Some(scratch) = scratch.first_mut() else {
                return Err(TensorProcessorRefusal::FrameExtent);
            };
            for band in 0..bands {
                task(band, scratch);
            }
        }
    }
    if let Some(refusal) = failure
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return Err(refusal);
    }
    Ok(tensor)
}

/// Rows of `out` (`row_bytes` each) produced band by band on `lease`'s participants (none: the
/// calling thread alone), each participant with its own `scratch` (fewer slots narrow the step):
/// `produce(first_row, rows, scratch)` fills the band's rows. The step holds at most
/// [`MAX_BANDS`] fixed slots on the caller's stack and allocates nothing.
pub(crate) fn produce_rows(
    out: &mut [u8],
    row_bytes: usize,
    lease: Option<&mut Lease<'_>>,
    scratch: &mut [Vec<u8>],
    produce: &ProduceRows<'_>,
) {
    let rows = out.len() / row_bytes.max(1);
    let participants = lease
        .as_ref()
        .map_or(1, |lease| lease.participants())
        .min(scratch.len());
    let lease = lease.filter(|_| participants > 1 && rows > 1);
    let Some(lease) = lease else {
        if let Some(first) = scratch.first_mut() {
            produce(0, out, first);
        }
        return;
    };
    let bands = (participants * BANDS_PER_PARTICIPANT)
        .min(rows)
        .min(MAX_BANDS);
    let slots: [BandSlot<'_>; MAX_BANDS] = std::array::from_fn(|_| Mutex::new(None));
    let mut rest = out;
    for (b, slot) in slots.iter().enumerate().take(bands) {
        let (r0, r1) = (b * rows / bands, (b + 1) * rows / bands);
        let (mine, after) = rest.split_at_mut(((r1 - r0) * row_bytes).min(rest.len()));
        *slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((r0, mine));
        rest = after;
    }
    let scratch = scratch.get_mut(..participants).unwrap_or_default();
    let task = |b: usize, scratch: &mut Vec<u8>| {
        let taken = slots.get(b).and_then(|slot| {
            slot.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        });
        if let Some((r0, rows)) = taken {
            produce(r0, rows, scratch);
        }
    };
    // `scratch` is not empty here (`participants > 1`).
    let _ = lease.run_with_scratch(bands, scratch, &task);
}

/// `produce(first_row, rows, scratch)` of [`produce_rows`].
pub(crate) type ProduceRows<'f> = dyn Fn(usize, &mut [u8], &mut [u8]) + Sync + 'f;

/// One band of [`produce_rows`]: its first row and its rows, taken once by its task.
type BandSlot<'a> = Mutex<Option<(usize, &'a mut [u8])>>;

/// The most bands [`produce_rows`] cuts.
pub(crate) const MAX_BANDS: usize = 4 * MAX_PARTICIPANTS;
