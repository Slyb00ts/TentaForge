// =============================================================================
// File: jpeg/output.rs
// Description: The band output stage: each component's samples of one MCU row, with one row of context above and below, upsampled to the luma grid (annex §E) and converted to rgb8 (annex §F), row by row into a sink.
// Example: let mut out = Output::new(&geometry, ColourModel::YCbCr)?; out.emit_band(band, &views, &mut sink)?;
// =============================================================================

use tenta_cpu_simd::Isa;

use super::error::{JpegError, zeroed};
use super::geometry::{Geometry, Upsampling};
use super::kernels::{Colour, Horizontal, Vertical};

/// Where decoded rows go: the whole image, or a fused consumer (slice D: a resize that reads only
/// some rows, each through its column taps).
pub(crate) trait RowSink {
    /// Whether row `y` is wanted at all: a row no one wants is neither upsampled nor converted.
    #[inline]
    fn wants(&self, _y: usize) -> bool {
        true
    }

    /// The `3 · width` bytes row `y` is written into, or `None`: the row is then converted into
    /// the output stage's own row (when it has one, [`RowSink::own_row`]) and handed to
    /// [`RowSink::accept`], or skipped.
    fn row(&mut self, y: usize) -> Option<&mut [u8]>;

    /// Row `y`, converted into the output stage's own row (`3 · width` bytes).
    #[inline]
    fn accept(&mut self, _y: usize, _rgb: &[u8]) {}

    /// Whether the output stage keeps a row of its own for this sink to [`RowSink::accept`].
    #[inline]
    fn own_row(&self) -> bool {
        false
    }
}

/// **A frame-wide sink that several participants can write** (slice C's chunks, slice D's fused
/// rows): cut into one sink per chunk of consecutive luma rows, each written by one participant.
pub(crate) trait RowTarget: RowSink {
    /// One chunk's sink.
    type Chunk<'t>: RowSink + Send
    where
        Self: 't;

    /// Readies the target for chunks written by several participants (the image sink exchanges
    /// its reservation for zero pages the participants fault in).
    fn begin_chunks(&mut self) -> Result<(), JpegError>;

    /// One sink per range of luma rows `first..end` (consecutive, in order), into `chunks`.
    fn split<'t>(&'t mut self, ranges: &[(usize, usize)], chunks: &mut [Option<Self::Chunk<'t>>]);
}

/// The packed `rgb8` image, rows top to bottom, grown one row at a time into its reserved
/// capacity (each row is zeroed just before it is written, while it is in cache, rather than the
/// whole image up front).
pub(crate) struct ImageSink {
    pub(crate) rgb: Vec<u8>,
    pub(crate) row_bytes: usize,
    /// The image's bytes, `row_bytes · height`.
    pub(crate) length: usize,
}

impl RowSink for ImageSink {
    #[inline]
    fn row(&mut self, y: usize) -> Option<&mut [u8]> {
        let start = y.checked_mul(self.row_bytes)?;
        if start != self.rgb.len() || self.rgb.capacity() - start < self.row_bytes {
            return None;
        }
        self.rgb.resize(start + self.row_bytes, 0);
        self.rgb.get_mut(start..)
    }
}

impl RowTarget for ImageSink {
    type Chunk<'t> = ChunkSink<'t>;

    fn begin_chunks(&mut self) -> Result<(), JpegError> {
        // The reservation goes first, so that only one image buffer is held at a time.
        self.rgb = Vec::new();
        self.rgb = tenta_cpu_simd::memory::try_zeroed_bytes(self.length)
            .ok_or(JpegError::Allocation(self.length as u64))?;
        Ok(())
    }

    fn split<'t>(&'t mut self, ranges: &[(usize, usize)], chunks: &mut [Option<ChunkSink<'t>>]) {
        let row_bytes = self.row_bytes;
        let mut rest = self.rgb.as_mut_slice();
        for ((first, end), slot) in ranges.iter().zip(chunks.iter_mut()) {
            let rows = end.saturating_sub(*first);
            let (mine, after) = rest.split_at_mut((rows * row_bytes).min(rest.len()));
            *slot = Some(ChunkSink {
                rows: mine,
                first: *first,
                row_bytes,
            });
            rest = after;
        }
    }
}

/// One chunk's rows of the packed `rgb8` image (slice C): rows `first..` of it, written by the
/// chunk's participant alone.
pub(crate) struct ChunkSink<'a> {
    pub(crate) rows: &'a mut [u8],
    pub(crate) first: usize,
    pub(crate) row_bytes: usize,
}

impl RowSink for ChunkSink<'_> {
    #[inline]
    fn row(&mut self, y: usize) -> Option<&mut [u8]> {
        let start = y.checked_sub(self.first)?.checked_mul(self.row_bytes)?;
        self.rows.get_mut(start..start.checked_add(self.row_bytes)?)
    }
}

/// How the components are turned into RGB (annex §F).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColourModel {
    /// Three components Y, Cb, Cr (JFIF, T.871 full range).
    YCbCr,
    /// Three components R, G, B, copied.
    Rgb,
    /// One component, replicated.
    Grey,
}

/// One component's samples of a band: `rows` of `width` samples, and the rows just above and
/// below the band (`None` at the top and bottom of the image: the edge row is repeated).
#[derive(Clone, Copy)]
pub(crate) struct BandView<'a> {
    pub(crate) samples: &'a [u8],
    pub(crate) width: usize,
    pub(crate) above: Option<&'a [u8]>,
    pub(crate) below: Option<&'a [u8]>,
}

impl<'a> BandView<'a> {
    fn rows(&self) -> usize {
        self.samples.len() / self.width.max(1)
    }

    /// Row `r` of the band, `-1` and `rows` meaning the context rows.
    #[inline]
    fn row(&self, r: isize) -> &'a [u8] {
        let rows = self.rows() as isize;
        let at = |i: isize| {
            let start = i.max(0) as usize * self.width;
            self.samples
                .get(start..start + self.width)
                .unwrap_or_default()
        };
        if r < 0 {
            self.above.unwrap_or_else(|| at(0))
        } else if r >= rows {
            self.below.unwrap_or_else(|| at(rows - 1))
        } else {
            at(r)
        }
    }
}

/// The triangle filter's vertical half: the row nearer the output weighs three, the farther one.
#[inline]
pub(crate) fn vertical(near: &[u8], far: &[u8], out: &mut [u8]) {
    for ((o, n), f) in out.iter_mut().zip(near).zip(far) {
        *o = ((3 * u16::from(*n) + u16::from(*f) + 2) >> 2) as u8;
    }
}

/// The triangle filter's horizontal half: `out` is twice `input`'s width, the edge samples
/// repeated past both ends.
#[inline]
pub(crate) fn horizontal(input: &[u8], out: &mut [u8]) {
    let tap = |near: u8, far: u8| ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8;
    // Interior samples (each has both neighbours), eight at a time: the window holds the eight
    // samples and one more on each side.
    let mut i = 1;
    for (window, pairs) in input.windows(10).step_by(8).zip(
        out.get_mut(2..)
            .unwrap_or_default()
            .as_chunks_mut::<16>()
            .0
            .iter_mut(),
    ) {
        let (Some(left), Some(near), Some(right)) =
            (window.get(..8), window.get(1..9), window.get(2..10))
        else {
            break;
        };
        let mut even = [0_u8; 8];
        let mut odd = [0_u8; 8];
        for ((((e, o), n), l), r) in even
            .iter_mut()
            .zip(odd.iter_mut())
            .zip(near)
            .zip(left)
            .zip(right)
        {
            *e = tap(*n, *l);
            *o = tap(*n, *r);
        }
        for (pair, (e, o)) in pairs
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(even.iter().zip(&odd))
        {
            let [a, b] = pair;
            *a = *e;
            *b = *o;
        }
        i += 8;
    }
    horizontal_finish(input, out, i);
}

/// The triangle filter's horizontal half from interior sample `i` on (the samples before it are
/// written), one at a time, and the two ends.
#[inline]
pub(crate) fn horizontal_finish(input: &[u8], out: &mut [u8], mut i: usize) {
    let n = input.len();
    let (Some(&first), Some(&last)) = (input.first(), input.last()) else {
        return;
    };
    let tap = |near: u8, far: u8| ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8;
    i = i.max(1);
    // The remaining interior samples, one at a time.
    while i + 1 < n {
        let (Some(l), Some(c), Some(r)) = (input.get(i - 1), input.get(i), input.get(i + 1)) else {
            break;
        };
        if let Some([a, b]) = out.get_mut(2 * i..2 * i + 2) {
            *a = tap(*c, *l);
            *b = tap(*c, *r);
        }
        i += 1;
    }
    // The two ends.
    if let Some([a, b]) = out.get_mut(..2) {
        *a = first;
        *b = tap(first, input.get(1).copied().unwrap_or(first));
    }
    if n >= 2
        && let Some([a, b]) = out.get_mut(2 * n - 2..2 * n)
    {
        *a = tap(last, input.get(n - 2).copied().unwrap_or(last));
        *b = last;
    }
}

/// Each sample repeated `factor` times.
#[inline]
fn replicate(input: &[u8], factor: usize, out: &mut [u8]) {
    for (chunk, v) in out.chunks_exact_mut(factor.max(1)).zip(input) {
        chunk.fill(*v);
    }
}

/// The output stage's per-component row scratch.
pub(crate) struct Output {
    model: ColourModel,
    width: usize,
    height: usize,
    luma_rows: usize,
    padded_width: usize,
    upsampling: [Upsampling; 3],
    components: usize,
    /// Per component: the upsampled row and the vertical half's row.
    scratch: [Vec<u8>; 3],
    half: Vec<u8>,
    /// The converted row a sink that takes rows by [`RowSink::accept`] reads (`3 · width`
    /// bytes), empty for the others.
    row: Vec<u8>,
    /// The instruction set the kernels run at.
    isa: Isa,
}

impl Output {
    /// The output stage of `geometry`, with a converted row of its own when `own_row`.
    pub(crate) fn new(
        geometry: &Geometry,
        model: ColourModel,
        isa: Isa,
        own_row: bool,
    ) -> Result<Self, JpegError> {
        let padded_width = geometry.padded_width();
        let mut scratch: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut half_width = 0;
        for (slot, component) in scratch.iter_mut().zip(geometry.components()) {
            if component.upsampling != Upsampling::None {
                *slot = zeroed(padded_width)?;
            }
            if component.upsampling == Upsampling::Both {
                half_width = half_width.max(component.width);
            }
        }
        let mut upsampling = [Upsampling::None; 3];
        for (slot, component) in upsampling.iter_mut().zip(geometry.components()) {
            *slot = component.upsampling;
        }
        Ok(Self {
            model,
            width: geometry.width,
            height: geometry.height,
            luma_rows: geometry.band_rows(),
            padded_width,
            upsampling,
            components: geometry.components().len(),
            scratch,
            half: zeroed(half_width)?,
            row: if own_row {
                zeroed(3 * geometry.width)?
            } else {
                Vec::new()
            },
            isa,
        })
    }

    /// The bytes this stage's rows hold.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.scratch
            .iter()
            .map(|s| s.capacity() as u64)
            .sum::<u64>()
            + self.half.capacity() as u64
            + self.row.capacity() as u64
    }

    /// Converts band `band` (the MCU row of that index) into the sink's rows.
    pub(crate) fn emit_band<S: RowSink + ?Sized>(
        &mut self,
        band: usize,
        views: &[BandView<'_>],
        sink: &mut S,
    ) {
        let first = band * self.luma_rows;
        let last = (first + self.luma_rows).min(self.height);
        let isa = self.isa;
        for y in first..last {
            // A row no one wants is neither upsampled nor converted (slice D).
            if !sink.wants(y) {
                continue;
            }
            let local = y - first;
            let mut rows: [&[u8]; 3] = [&[], &[], &[]];
            for (index, ((view, upsampling), scratch)) in views
                .iter()
                .zip(self.upsampling)
                .zip(&mut self.scratch)
                .enumerate()
                .take(self.components)
            {
                let row: &[u8] = match upsampling {
                    Upsampling::None => view.row(local as isize),
                    Upsampling::Horizontal => {
                        isa.dispatch(Horizontal {
                            input: view.row(local as isize),
                            out: scratch,
                        });
                        scratch
                    }
                    Upsampling::Vertical => {
                        let (near, far) = vertical_pair(view, local);
                        isa.dispatch(Vertical {
                            near,
                            far,
                            out: scratch,
                        });
                        scratch
                    }
                    Upsampling::Both => {
                        let (near, far) = vertical_pair(view, local);
                        let half = self.half.get_mut(..view.width).unwrap_or_default();
                        isa.dispatch(Vertical {
                            near,
                            far,
                            out: half,
                        });
                        isa.dispatch(Horizontal {
                            input: half,
                            out: scratch,
                        });
                        scratch
                    }
                    Upsampling::Replicate { h, v } => {
                        replicate(view.row((local / v) as isize), h, scratch);
                        scratch
                    }
                };
                if let Some(slot) = rows.get_mut(index) {
                    *slot = row;
                }
            }
            let n = self.width.min(self.padded_width);
            if let Some(out) = sink.row(y) {
                isa.dispatch(Colour {
                    model: self.model,
                    planes: rows,
                    n,
                    out,
                });
            } else if !self.row.is_empty() {
                isa.dispatch(Colour {
                    model: self.model,
                    planes: rows,
                    n,
                    out: &mut self.row,
                });
                sink.accept(y, &self.row);
            }
        }
    }
}

/// The vertical filter's rows for luma-grid row `local` of a band: the source row and its
/// neighbour on the output row's side.
#[inline]
fn vertical_pair<'a>(view: &BandView<'a>, local: usize) -> (&'a [u8], &'a [u8]) {
    let r = (local / 2) as isize;
    let near = view.row(r);
    let far = if local.is_multiple_of(2) {
        view.row(r - 1)
    } else {
        view.row(r + 1)
    };
    (near, far)
}

pub(crate) const Y_SCALE: i32 = 16384;
pub(crate) const CR_R: i32 = 22970;
pub(crate) const CB_B: i32 = 29032;
pub(crate) const CR_G: i32 = -11700;
pub(crate) const CB_G: i32 = -5638;
pub(crate) const ROUND: i32 = (1 << 13) - 1;

#[inline(always)]
const fn clamp(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

/// YCbCr to RGB (annex §F.1).
#[inline]
pub(crate) fn ycbcr(y: &[u8], cb: &[u8], cr: &[u8], n: usize, out: &mut [u8]) {
    for (((pixel, y), cb), cr) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(y)
        .zip(cb)
        .zip(cr)
        .take(n)
    {
        let y0 = i32::from(*y) * Y_SCALE + ROUND;
        let cb = i32::from(*cb) - 128;
        let cr = i32::from(*cr) - 128;
        let [r, g, b] = pixel;
        *r = clamp((y0 + cr * CR_R) >> 14);
        *g = clamp((y0 + cr * CR_G + cb * CB_G) >> 14);
        *b = clamp((y0 + cb * CB_B) >> 14);
    }
}

/// Grey to RGB (annex §F.1): the sample replicated.
#[inline]
pub(crate) fn grey(y: &[u8], n: usize, out: &mut [u8]) {
    for (pixel, y) in out.as_chunks_mut::<3>().0.iter_mut().zip(y).take(n) {
        pixel.fill(*y);
    }
}

/// RGB components copied into packed triples.
#[inline]
pub(crate) fn copy3(c0: &[u8], c1: &[u8], c2: &[u8], n: usize, out: &mut [u8]) {
    for (((pixel, a), b), c) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(c0)
        .zip(c1)
        .zip(c2)
        .take(n)
    {
        let [r, g, bl] = pixel;
        *r = *a;
        *g = *b;
        *bl = *c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_horizontal_filter_repeats_its_edges() {
        let mut out = [0_u8; 6];
        horizontal(&[0, 100, 200], &mut out);
        assert_eq!(out, [0, 25, 75, 125, 175, 200]);
    }

    #[test]
    fn the_blocked_horizontal_filter_equals_its_definition_at_every_width() {
        for n in 1..80_usize {
            let input: Vec<u8> = (0..n).map(|i| (i * 97 % 251) as u8).collect();
            let mut out = vec![0_u8; 2 * n];
            horizontal(&input, &mut out);
            let at = |i: isize| u16::from(input[i.clamp(0, n as isize - 1) as usize]);
            for i in 0..n as isize {
                let near = 3 * at(i) + 2;
                assert_eq!(
                    out[2 * i as usize],
                    ((near + at(i - 1)) >> 2) as u8,
                    "{n} {i}"
                );
                assert_eq!(
                    out[2 * i as usize + 1],
                    ((near + at(i + 1)) >> 2) as u8,
                    "{n} {i}"
                );
            }
        }
    }

    #[test]
    fn colour_matches_the_annex_constants() {
        let mut out = [0_u8; 3];
        ycbcr(&[128], &[128], &[128], 1, &mut out);
        assert_eq!(out, [128, 128, 128]);
        ycbcr(&[76], &[85], &[255], 1, &mut out);
        // R = (76·16384 + 8191 + 127·22970) >> 14 = 254, …
        assert_eq!(
            out,
            [
                clamp((76 * 16384 + 8191 + 127 * 22970) >> 14),
                clamp((76 * 16384 + 8191 - 127 * 11700 + 43 * 5638) >> 14),
                clamp((76 * 16384 + 8191 - 43 * 29032) >> 14)
            ]
        );
    }
}
