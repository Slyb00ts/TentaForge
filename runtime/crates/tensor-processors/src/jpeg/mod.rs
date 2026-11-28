// =============================================================================
// File: jpeg/mod.rs
// Description: The project-owned `image-decode` v1 JPEG decoder (TF-P02-080 slices B1, B2, C, D): Huffman baseline, extended sequential and progressive, 8-bit, one or three components, decoded in MCU-row bands — entropy, inverse DCT, upsampling and colour as separate stages — into a row sink (the whole image, or a profile's fused resize rows), on one thread or on a lease of the shared CPU pool, bit-identical to the arithmetic annex.
// Example: let rgb = jpeg::decode_rgb(&bytes, width, height)?;
// =============================================================================

//! **The contract** is `image-decode` v1 and its arithmetic annex,
//! `evidence/TF-P02-080/jpeg-b1-20261012/image-decode-v1-annex.md`, which states every integer
//! formula, kernel choice, edge rule and refusal this module implements. The annex was written
//! from T.81, T.871 and differential measurement against the pinned `zune-jpeg` 0.5.15, whose
//! output defined v1; that decoder and libjpeg-turbo are forensic oracles only, and no code of
//! theirs is here.
//!
//! **Stages.** A scan is decoded one MCU row (a *band*) at a time where the file allows it
//! (a sequential file whose first scan holds every component): entropy decoding into a band of
//! dequantised coefficients, the inverse DCT into a band of samples per component, then
//! upsampling and colour conversion of the band into the sink's rows, one band behind, so that
//! the vertical filters see the next band's first row. A progressive file is entropy-decoded into
//! whole-image coefficient planes first, and a sequential file of several scans into whole-image
//! sample planes; their bands then run the same later stages. Every buffer is allocated once,
//! from the frame header, before the first scan, and is within
//! [`crate::image::ImageHeader::decode_demand`].
//!
//! **Kernels** (slice B2). The inverse DCT of a row of blocks, the upsampling filters and the
//! colour conversion are `kernels` dispatched through `tenta-cpu-simd` at the CPU's best level
//! (AVX-512 or AVX2 on x86_64, scalar elsewhere); every level computes the same bits, the scalar
//! bodies being the code of `idct` and `output`. Entropy decoding stays scalar and serial.
//!
//! **Several participants** (slice C, the `parallel` module). A decode given a lease of the shared CPU pool
//! (`tenta-cpu-simd`) splits the image's bands into chunks, each produced and emitted by one
//! participant into its own rows: restart-interval files entropy-decode their chunks in parallel,
//! files without restarts are entropy-decoded once more serially for each chunk's starting state,
//! and progressive and multi-scan files run their (serial) scans first and their transform and
//! output by chunk. Every participant count decodes the same bits and refuses with the same
//! refusal as one. `decode_rgb` asks the process-wide pool for up to eight participants by the
//! image's size on a lease taken with no worker when the decode starts, widened when its parallel
//! phase begins (after the frame header, and after the serial scans of a progressive or
//! multi-scan file) and narrowed again when the phase ends; the pool grants fewer, down to the
//! caller alone, under load, and a grant of one is the one-thread decode.
//!
//! **Fused with the resize** (slice D, the `fused` module). A profile's input is decoded straight
//! into the rows its `resize-q8` reads: the sink says which rows it wants (the others are neither
//! upsampled nor converted), takes each wanted row from the output stage's own converted row
//! through the horizontal pass's column taps, and is cut into one part per chunk when the decode
//! runs on several participants (`RowTarget`). No `rgb8` image and no orientation copy are made;
//! the tensor is bit-identical to preparing the upright decode.

mod bits;
mod entropy;
mod error;
mod fused;
mod geometry;
mod huffman;
mod idct;
mod kernels;
mod markers;
mod output;
mod parallel;

pub(crate) use fused::{FusedImage, FusedShape, decode_pooled, finish_pooled};
pub use fused::{decode_prepare_at, decode_prepare_leased, decode_prepare_pooled};
use parallel::Participants;
pub(crate) use parallel::{own_rows_bound, scratch_bound};

use bits::{Bits, marker_code, next_marker_from};
use entropy::{Progressive, decode_sequential};
pub(crate) use error::JpegError;
use error::zeroed;
use geometry::{ComponentGeometry, Geometry};
use huffman::HuffmanTable;
use kernels::SequentialRow;
use markers::{
    Header, ScanHeader, Segment, Tables, Transform, adobe, known_after_data, read_quantisation,
    segment_at,
};
pub(crate) use output::RowSink;
use output::{BandView, ColourModel, ImageSink, Output};
pub use tenta_cpu_simd::Isa;
use tenta_cpu_simd::{Lease, WorkerPool};

/// A decoding stage, for the diagnostic stage clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeStage {
    /// Marker segments and tables.
    Header,
    /// Huffman decoding into coefficients.
    Entropy,
    /// Dequantisation (progressive) and the inverse DCT.
    Idct,
    /// Upsampling and colour conversion into the sink.
    Output,
}

/// Receives the end of each stage interval (`lap`): the time since the previous lap belongs to
/// `stage`. The unit clock `()` records nothing and costs nothing.
pub trait StageClock {
    /// The interval that ends now was spent in `stage`.
    fn lap(&mut self, stage: DecodeStage);
}

impl StageClock for () {
    #[inline(always)]
    fn lap(&mut self, _: DecodeStage) {}
}

/// The pixels below which a decode does not ask the shared pool for workers: a lease and a
/// parallel step cost tens of microseconds, which a decode this small does not repay.
pub(crate) const PARALLEL_MIN_PIXELS: u64 = 1 << 18;

/// Participants a decode of `width` × `height` asks for: one per 512 Ki pixels, up to the pool's
/// per-request ceiling (owner decision 2026-10-12: up to eight per request), none below
/// [`PARALLEL_MIN_PIXELS`] or for a frame too short to split (which would hold its helpers idle).
pub(crate) fn wanted_participants(width: u32, height: u32) -> usize {
    let pixels = u64::from(width) * u64::from(height);
    if pixels < PARALLEL_MIN_PIXELS || !parallel::eligible(height, 2) {
        return 1;
    }
    usize::try_from(pixels.div_ceil(1 << 19))
        .unwrap_or(usize::MAX)
        .clamp(1, tenta_cpu_simd::pool::MAX_PARTICIPANTS)
}

/// Decodes a JPEG whose header walk read `width` × `height` into packed `rgb8`, stored
/// orientation, with the kernels at the CPU's best instruction set (at most the configured cap),
/// on a lease of the shared CPU pool when the image is large enough. The lease is in flight from
/// the start with no worker and is widened only for the decode's parallel phase — after the
/// frame header and, for a progressive or multi-scan file, after its serial scans — whose
/// helpers go back when that phase ends; the calling thread is its first participant, and a busy
/// pool grants it alone, which is then the one-thread decode.
pub(crate) fn decode_rgb(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, JpegError> {
    pooled(
        data,
        width,
        height,
        Isa::configured(),
        WorkerPool::global(),
        &mut (),
    )
}

/// The decode on `pool`: a lease in flight with no helper from the start when the image asks for
/// several participants, widened for the parallel phase.
fn pooled<C: StageClock>(
    data: &[u8],
    width: u32,
    height: u32,
    isa: Isa,
    pool: &WorkerPool,
    clock: &mut C,
) -> Result<Vec<u8>, JpegError> {
    let wanted = wanted_participants(width, height);
    if wanted > 1 {
        let mut lease = pool.lease(1);
        decode_clocked(
            data,
            width,
            height,
            isa,
            Some(Participants::Widened {
                lease: &mut lease,
                wanted,
            }),
            clock,
        )
    } else {
        decode_clocked(data, width, height, isa, None, clock)
    }
}

/// [`decode_rgb_at`] on `pool`, as the serving path decodes on the shared pool (tests and
/// measurements pass their own): the participants [`decode_rgb`] asks for by the image's size,
/// on a lease widened only for the parallel phase.
///
/// # Errors
/// As [`decode_rgb_clocked`].
pub fn decode_rgb_pooled<C: StageClock>(
    data: &[u8],
    header: &crate::image::ImageHeader,
    isa: Isa,
    pool: &WorkerPool,
    clock: &mut C,
) -> Result<Vec<u8>, crate::image::ImageRefusal> {
    if !header.is_jpeg_of(data) {
        return Err(crate::image::ImageRefusal::Malformed(
            "not the JPEG this header was read from",
        ));
    }
    let (width, height) = header.stored();
    pooled(data, width, height, isa, pool, clock).map_err(crate::image::ImageRefusal::from)
}

/// [`decode_rgb`] with a stage clock (diagnostic: the stage bench), behind the header walk: the
/// stored-orientation `rgb8` of the JPEG `header` was read from. The decoder re-checks only the
/// format, the byte length and the frame's dimensions against `header`; the walk's other bounds
/// (scan count and work, segment counts) hold only when the caller read `header` from `data`.
///
/// # Errors
/// The decoder's refusals, as `image-decode` v1 names them; `Malformed` when `header` is not of
/// `data` or not of a JPEG.
pub fn decode_rgb_clocked<C: StageClock>(
    data: &[u8],
    header: &crate::image::ImageHeader,
    clock: &mut C,
) -> Result<Vec<u8>, crate::image::ImageRefusal> {
    decode_rgb_at(data, header, Isa::configured(), clock)
}

/// [`decode_rgb_clocked`] with its kernels at `isa`'s level (tests and measurements force each
/// level with [`Isa::restricted_to`]); every level decodes the same bits.
///
/// # Errors
/// As [`decode_rgb_clocked`].
pub fn decode_rgb_at<C: StageClock>(
    data: &[u8],
    header: &crate::image::ImageHeader,
    isa: Isa,
    clock: &mut C,
) -> Result<Vec<u8>, crate::image::ImageRefusal> {
    if !header.is_jpeg_of(data) {
        return Err(crate::image::ImageRefusal::Malformed(
            "not the JPEG this header was read from",
        ));
    }
    let (width, height) = header.stored();
    decode_clocked(data, width, height, isa, None, clock).map_err(crate::image::ImageRefusal::from)
}

/// [`decode_rgb_at`] on `lease`'s participants (slice C; tests and measurements choose the
/// lease's pool and size): every participant count decodes the same bits as one. A lease of one
/// participant, or an image of one MCU row, is the one-thread decode.
///
/// # Errors
/// As [`decode_rgb_clocked`].
pub fn decode_rgb_leased<C: StageClock>(
    data: &[u8],
    header: &crate::image::ImageHeader,
    isa: Isa,
    lease: &mut Lease<'_>,
    clock: &mut C,
) -> Result<Vec<u8>, crate::image::ImageRefusal> {
    if !header.is_jpeg_of(data) {
        return Err(crate::image::ImageRefusal::Malformed(
            "not the JPEG this header was read from",
        ));
    }
    let (width, height) = header.stored();
    decode_clocked(
        data,
        width,
        height,
        isa,
        Some(Participants::Leased(lease)),
        clock,
    )
    .map_err(crate::image::ImageRefusal::from)
}

fn decode_clocked<C: StageClock>(
    data: &[u8],
    width: u32,
    height: u32,
    isa: Isa,
    participants: Option<Participants<'_, '_>>,
    clock: &mut C,
) -> Result<Vec<u8>, JpegError> {
    let row_bytes = 3 * width as usize;
    let length = row_bytes * height as usize;
    let refused = JpegError::Allocation(length as u64);
    // The image's bytes are reserved before the header is read, whoever decodes; a parallel phase
    // that is granted helpers exchanges them for zero pages its participants fault in as they
    // write (`Decoder::parallel`).
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(length).map_err(|_| refused)?;
    let mut sink = ImageSink {
        rgb,
        row_bytes,
        length,
    };
    let mut decoder = Decoder::read(data, width, height, isa)?;
    clock.lap(DecodeStage::Header);
    match participants {
        Some(participants) if parallel::eligible(height, participants.most()) => {
            decoder.parallel(&mut sink, participants, clock)?;
        }
        _ => decoder.decode(&mut sink, clock)?,
    }
    if sink.rgb.len() != length {
        return Err(JpegError::Malformed("the JPEG decoder wrote too few rows"));
    }
    Ok(sink.rgb)
}

/// One file's decoding state.
struct Decoder<'a> {
    data: &'a [u8],
    geometry: Geometry,
    model: ColourModel,
    progressive: bool,
    transform: Transform,
    tables: Tables,
    /// Each component's quantisation table, latched at the first scan (annex §B.3).
    quant: [[i32; 64]; 3],
    first_scan: ScanHeader,
    data_at: usize,
    ids: [u8; 3],
    /// The instruction set the kernels run at (every level computes the same bits).
    isa: Isa,
}

/// A component's sample band and the row above it.
struct BandBuffers {
    current: [Vec<u8>; 3],
    next: [Vec<u8>; 3],
    above: [Vec<u8>; 3],
}

impl<'a> Decoder<'a> {
    /// The decoder of `data`, whose header walk read `width` × `height`.
    fn read(data: &'a [u8], width: u32, height: u32, isa: Isa) -> Result<Self, JpegError> {
        let header = Header::read(data)?;
        if (header.width, header.height) != (width as usize, height as usize) {
            return Err(JpegError::Malformed("the JPEG's frame header"));
        }
        let model = header.colour_model()?;
        let frame = header.frame.get(..header.components).unwrap_or_default();
        let geometry = Geometry::new(header.width, header.height, frame)?;
        Decoder::new(data, header, geometry, model, isa)
    }

    /// The one-thread decode into `sink`.
    fn decode<S: RowSink + ?Sized, C: StageClock>(
        &mut self,
        sink: &mut S,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        if self.progressive {
            self.progressive(sink, clock)
        } else if self.first_scan.count == self.geometry.components().len() {
            self.sequential(sink, clock)
        } else {
            self.multi_scan(sink, clock)
        }
    }

    fn new(
        data: &'a [u8],
        header: Header,
        geometry: Geometry,
        model: ColourModel,
        isa: Isa,
    ) -> Result<Self, JpegError> {
        let mut tables = header.tables;
        if tables.mjpeg {
            tables.fill_mjpeg_defaults()?;
        }
        let mut quant = [[0_i32; 64]; 3];
        for (slot, component) in quant.iter_mut().zip(geometry.components()) {
            *slot = tables
                .quant
                .get(usize::from(component.tq))
                .copied()
                .flatten()
                .ok_or(JpegError::Malformed(
                    "a JPEG component without its quantisation table",
                ))?;
        }
        let mut ids = [0_u8; 3];
        for (slot, component) in ids.iter_mut().zip(geometry.components()) {
            *slot = component.id;
        }
        Ok(Self {
            data,
            geometry,
            model,
            progressive: header.progressive,
            transform: header.transform,
            tables,
            quant,
            first_scan: header.first_scan,
            data_at: header.data_at,
            ids,
            isa,
        })
    }

    fn ids(&self) -> &[u8] {
        self.ids
            .get(..self.geometry.components().len())
            .unwrap_or_default()
    }

    fn component(&self, index: usize) -> Result<ComponentGeometry, JpegError> {
        self.geometry
            .components()
            .get(index)
            .copied()
            .ok_or(JpegError::Malformed(
                "a JPEG scan names a component its frame lacks",
            ))
    }

    fn dc_table(&self, slot: usize) -> Result<&HuffmanTable, JpegError> {
        self.tables
            .dc
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(JpegError::Malformed(
                "a JPEG scan's DC table is not defined",
            ))
    }

    fn ac_table(&self, slot: usize) -> Result<&HuffmanTable, JpegError> {
        self.tables
            .ac
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(JpegError::Malformed(
                "a JPEG scan's AC table is not defined",
            ))
    }

    fn band_buffers(&self) -> Result<BandBuffers, JpegError> {
        let mut buffers = BandBuffers {
            current: [Vec::new(), Vec::new(), Vec::new()],
            next: [Vec::new(), Vec::new(), Vec::new()],
            above: [Vec::new(), Vec::new(), Vec::new()],
        };
        for (i, c) in self.geometry.components().iter().enumerate() {
            let band = c.width * 8 * c.v;
            if let Some(slot) = buffers.current.get_mut(i) {
                *slot = zeroed(band)?;
            }
            if let Some(slot) = buffers.next.get_mut(i) {
                *slot = zeroed(band)?;
            }
            if let Some(slot) = buffers.above.get_mut(i) {
                *slot = zeroed(c.width)?;
            }
        }
        Ok(buffers)
    }

    /// Runs the band pipeline: `produce(b, bands)` fills every component's band `b`; each band is
    /// emitted once the next one is produced (or it is the last).
    fn run_bands<S: RowSink + ?Sized, C: StageClock>(
        &self,
        sink: &mut S,
        clock: &mut C,
        mut produce: impl FnMut(usize, &mut [Vec<u8>; 3], &mut C) -> Result<(), JpegError>,
    ) -> Result<(), JpegError> {
        let mut output = Output::new(&self.geometry, self.model, self.isa, sink.own_row())?;
        let mut buffers = self.band_buffers()?;
        let bands = self.geometry.mcu_y;
        let components = self.geometry.components();
        if bands == 0 {
            return Ok(());
        }
        produce(0, &mut buffers.current, clock)?;
        for b in 0..bands {
            let last = b + 1 == bands;
            if !last {
                produce(b + 1, &mut buffers.next, clock)?;
            }
            let mut views = [BandView {
                samples: &[],
                width: 1,
                above: None,
                below: None,
            }; 3];
            for (i, (view, c)) in views.iter_mut().zip(components).enumerate() {
                let current = buffers
                    .current
                    .get(i)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let next = buffers.next.get(i).map(Vec::as_slice).unwrap_or_default();
                *view = BandView {
                    samples: current,
                    width: c.width,
                    above: (b > 0)
                        .then(|| buffers.above.get(i).map(Vec::as_slice))
                        .flatten(),
                    below: (!last).then(|| next.get(..c.width)).flatten(),
                };
            }
            output.emit_band(b, views.get(..components.len()).unwrap_or_default(), sink);
            for (i, c) in components.iter().enumerate() {
                let current = buffers
                    .current
                    .get(i)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let start = current.len().saturating_sub(c.width);
                if let (Some(above), Some(row)) = (buffers.above.get_mut(i), current.get(start..)) {
                    above.copy_from_slice(row);
                }
            }
            core::mem::swap(&mut buffers.current, &mut buffers.next);
            clock.lap(DecodeStage::Output);
        }
        Ok(())
    }

    /// A sequential file whose first scan holds every component: one band per MCU row, decoded,
    /// transformed and emitted in turn.
    fn sequential<S: RowSink + ?Sized, C: StageClock>(
        &mut self,
        sink: &mut S,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        let geometry = self.geometry;
        let members = self.members()?;
        let mut coefficients: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut counts: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for ((coefficients, counts), c) in coefficients
            .iter_mut()
            .zip(counts.iter_mut())
            .zip(geometry.components())
        {
            *coefficients = zeroed(c.blocks_wide * c.v * 64)?;
            *counts = zeroed(c.blocks_wide * c.v)?;
        }
        let interval = self.tables.restart;
        let total = geometry.mcu_x * geometry.mcu_y;
        let mut bits = Bits::new(self.data, self.data_at);
        let mut preds = [0_i32; 3];
        let mut done = 0_usize;
        let isa = self.isa;
        self.run_bands(sink, clock, |_, out, clock| {
            for _ in 0..geometry.mcu_x {
                let mcu = done % geometry.mcu_x;
                for member in members.iter().flatten() {
                    let (Some(coefficients), Some(counts), Some(pred)) = (
                        coefficients.get_mut(member.index),
                        counts.get_mut(member.index),
                        preds.get_mut(member.index),
                    ) else {
                        continue;
                    };
                    for by in 0..member.v {
                        for bx in 0..member.h {
                            let block = by * member.blocks_wide + mcu * member.h + bx;
                            let start = block * 64;
                            let Some(coefficients) = coefficients
                                .get_mut(start..start + 64)
                                .and_then(|s| <&mut [i32; 64]>::try_from(s).ok())
                            else {
                                return Err(JpegError::Malformed("a JPEG block outside its plane"));
                            };
                            let n = decode_sequential(
                                &mut bits,
                                member.dc,
                                member.ac,
                                &member.quant,
                                pred,
                                coefficients,
                            )?;
                            if let Some(slot) = counts.get_mut(block) {
                                *slot = n;
                            }
                        }
                    }
                }
                done += 1;
                if interval > 0
                    && done.is_multiple_of(interval)
                    && done < total
                    && bits.restart()?
                {
                    preds = [0; 3];
                }
            }
            clock.lap(DecodeStage::Entropy);
            // The inverse DCT, row of blocks by row, each block cleared after it for the next
            // band's decoding.
            for (((c, coefficients), counts), samples) in geometry
                .components()
                .iter()
                .zip(coefficients.iter_mut())
                .zip(&counts)
                .zip(out.iter_mut())
            {
                let wide = c.blocks_wide.max(1);
                for (by, (blocks, counts)) in coefficients
                    .as_chunks_mut::<64>()
                    .0
                    .chunks_mut(wide)
                    .zip(counts.chunks(wide))
                    .enumerate()
                {
                    isa.dispatch(SequentialRow {
                        blocks,
                        counts,
                        out: samples,
                        at: by * 8 * c.width,
                        stride: c.width,
                    });
                }
            }
            clock.lap(DecodeStage::Idct);
            Ok(())
        })?;
        // The segments after the scan (annex §H.4).
        let after = bits.next_marker();
        self.after_single_scan(after)
    }

    /// The first scan's components in scan order, with their tables.
    fn members(&self) -> Result<[Option<Member<'_>>; 3], JpegError> {
        let scan = self.first_scan;
        let interleaved = scan.count > 1;
        let mut members: [Option<Member<'_>>; 3] = [None, None, None];
        for (slot, (index, td, ta)) in members.iter_mut().zip(scan.components()) {
            let c = self.component(*index)?;
            *slot = Some(Member {
                index: *index,
                h: if interleaved { c.h } else { 1 },
                v: if interleaved { c.v } else { 1 },
                blocks_wide: c.blocks_wide,
                dc: self.dc_table(*td)?,
                ac: self.ac_table(*ta)?,
                quant: self.quant.get(*index).copied().unwrap_or([0; 64]),
            });
        }
        Ok(members)
    }

    /// After the one scan of a sequential file: the marker that ends its data must be one
    /// `image-decode` v1 knows; table and metadata segments after it are read as the decoder
    /// reads them, to the end of the image or another scan.
    fn after_single_scan(&mut self, after: Option<usize>) -> Result<(), JpegError> {
        let Some(at) = after else {
            return Err(JpegError::Malformed("the JPEG ends inside its scan"));
        };
        let (code, _) = marker_code(self.data, at);
        if !known_after_data(code) {
            return Err(JpegError::Malformed("an unknown marker ends a JPEG scan"));
        }
        match code {
            0xD9 | 0xDA | 0xD0..=0xD7 => return Ok(()),
            0xC4 | 0xDB | 0xDD | 0xFE | 0xE0 | 0xE1 | 0xE2 | 0xED | 0xEE => {}
            _ => return Err(JpegError::Malformed("a JPEG marker where its scan ends")),
        }
        let mut at = at;
        for _ in 0..=64 {
            let segment = segment_at(self.data, at)?;
            match segment.code {
                0xD9 | 0xDA => return Ok(()),
                0xC4 | 0xDB | 0xDD | 0xFE | 0xE0 | 0xE1 | 0xE2 | 0xED | 0xEE => {
                    self.table_segment(&segment, false)?;
                }
                _ => {
                    return Err(JpegError::Malformed(
                        "a JPEG marker where tables or a scan belong",
                    ));
                }
            }
            at = next_marker_from(self.data, segment.next).ok_or(JpegError::Malformed(
                "the JPEG ends before its end-of-image marker",
            ))?;
        }
        Err(JpegError::Malformed("too many JPEG segments between scans"))
    }

    /// A table or metadata segment between scans: Huffman tables and restart intervals take effect;
    /// a quantisation table is checked but the components keep their latched tables; an Adobe
    /// segment that would change the colour conversion is refused (annex §F.2).
    fn table_segment(&mut self, segment: &Segment<'_>, applies: bool) -> Result<(), JpegError> {
        match segment.code {
            0xC4 => self.tables.huffman(segment.body),
            0xDB => {
                let mut scratch = [None; 4];
                read_quantisation(segment.body, &mut scratch)
            }
            0xDD => self.tables.restart_interval(segment.body),
            0xEE => {
                let length = segment.body.len() + 2;
                if let Some(t) = adobe(self.data, segment, length)?
                    && applies
                {
                    let same = self.model == ColourModel::YCbCr
                        && matches!(t, Transform::YCbCr | Transform::Ycck);
                    if !same {
                        return Err(JpegError::Unsupported(
                            "a JPEG Adobe segment that changes its colour model after its first scan",
                        ));
                    }
                    self.transform = t;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// A sequential file whose components come in several scans: every block is decoded and
    /// transformed into whole-image sample planes, then the bands are emitted from them.
    fn multi_scan<S: RowSink + ?Sized, C: StageClock>(
        &mut self,
        sink: &mut S,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        let planes = self.multi_scan_planes(clock)?;
        self.emit_planes(&planes, sink, clock)
    }

    /// Every scan of a sequential file of several scans, into whole-image sample planes.
    fn multi_scan_planes<C: StageClock>(
        &mut self,
        clock: &mut C,
    ) -> Result<[Vec<u8>; 3], JpegError> {
        let geometry = self.geometry;
        if geometry.h_max != 1 || geometry.v_max != 1 {
            return Err(JpegError::Unsupported(
                "a sequential JPEG whose subsampled components come in separate scans",
            ));
        }
        // The decoder checked, before its first scan, that the tables every component would use
        // exist: those its first scan names, and slot 0 for the others.
        for (index, _) in geometry.components().iter().enumerate() {
            let (td, ta) = self
                .first_scan
                .components()
                .iter()
                .find(|(i, ..)| *i == index)
                .map_or((0, 0), |(_, td, ta)| (*td, *ta));
            self.dc_table(td)?;
            self.ac_table(ta)?;
        }
        let mut planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (slot, c) in planes.iter_mut().zip(geometry.components()) {
            *slot = zeroed(c.width * c.blocks_high * 8)?;
        }
        let mut scan = self.first_scan;
        let mut at = self.data_at;
        let mut block = [0_i32; 64];
        // The restart counter runs on across scans; it is set by each restart-interval segment.
        let mut counter = self.tables.restart;
        let mut segments_seen = self.tables.restart_segments;
        loop {
            if self.tables.restart_segments != segments_seen {
                segments_seen = self.tables.restart_segments;
                counter = self.tables.restart;
            }
            let interval = self.tables.restart;
            if interval > 0 && counter != interval {
                return Err(JpegError::Unsupported(
                    "a sequential JPEG whose restart intervals straddle its scans",
                ));
            }
            let components = scan.components();
            let mut preds = [0_i32; 3];
            let mut bits = Bits::new(self.data, at);
            // One block per component per MCU: every component's factors are 1.
            let (wide, high) = if components.len() == 1 {
                let c = self.component(components.first().map_or(0, |c| c.0))?;
                (c.coded_wide, c.coded_high)
            } else {
                (geometry.mcu_x, geometry.mcu_y)
            };
            let total = wide * high;
            let mut done = 0;
            for by in 0..high {
                for bx in 0..wide {
                    for (index, td, ta) in components {
                        let (dc, ac) = (self.dc_table(*td)?, self.ac_table(*ta)?);
                        let c = self.component(*index)?;
                        let (Some(q), Some(pred), Some(plane)) = (
                            self.quant.get(*index),
                            preds.get_mut(*index),
                            planes.get_mut(*index),
                        ) else {
                            continue;
                        };
                        block = [0; 64];
                        let n = decode_sequential(&mut bits, dc, ac, q, pred, &mut block)?;
                        self.isa.dispatch(SequentialRow {
                            blocks: core::slice::from_mut(&mut block),
                            counts: &[n],
                            out: plane,
                            at: by * 8 * c.width + bx * 8,
                            stride: c.width,
                        });
                    }
                    done += 1;
                    if interval > 0 {
                        counter -= 1;
                        if counter == 0 {
                            counter = interval;
                            if done < total && bits.restart()? {
                                preds = [0; 3];
                            }
                        }
                    }
                }
            }
            clock.lap(DecodeStage::Entropy);
            let _ = block;
            // Between scans (annex §H.4).
            let Some(marker) = bits.next_marker() else {
                return Err(JpegError::Malformed("the JPEG ends inside its scan"));
            };
            let (code, _) = marker_code(self.data, marker);
            if !known_after_data(code) {
                return Err(JpegError::Malformed("an unknown marker ends a JPEG scan"));
            }
            let mut position = marker;
            let mut next_scan = None;
            for step in 0..=64 {
                if step == 64 {
                    return Err(JpegError::Malformed("too many JPEG segments between scans"));
                }
                let segment = segment_at(self.data, position)?;
                match segment.code {
                    0xD9 => break,
                    0xD0..=0xD7 if step == 0 => {}
                    0xDA => {
                        next_scan =
                            Some((ScanHeader::read(segment.body, self.ids())?, segment.next));
                        break;
                    }
                    0xC4 | 0xDB | 0xDD | 0xFE | 0xE0 | 0xE1 | 0xE2 | 0xED | 0xEE => {
                        self.table_segment(&segment, true)?;
                    }
                    _ => {
                        return Err(JpegError::Malformed(
                            "a JPEG marker where tables or a scan belong",
                        ));
                    }
                }
                position = next_marker_from(self.data, segment.next).ok_or(
                    JpegError::Malformed("the JPEG ends before its end-of-image marker"),
                )?;
            }
            clock.lap(DecodeStage::Header);
            match next_scan {
                Some((header, data_at)) => {
                    scan = header;
                    at = data_at;
                }
                None => break,
            }
        }
        Ok(planes)
    }

    /// Emits whole-image sample planes band by band.
    fn emit_planes<S: RowSink + ?Sized, C: StageClock>(
        &self,
        planes: &[Vec<u8>],
        sink: &mut S,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        let mut output = Output::new(&self.geometry, self.model, self.isa, sink.own_row())?;
        for b in 0..self.geometry.mcu_y {
            self.emit_plane_band(b, planes, &mut output, sink);
        }
        clock.lap(DecodeStage::Output);
        Ok(())
    }

    /// Emits band `b` of whole-image sample planes, with the rows above and below it.
    fn emit_plane_band<S: RowSink + ?Sized>(
        &self,
        b: usize,
        planes: &[Vec<u8>],
        output: &mut Output,
        sink: &mut S,
    ) {
        let components = self.geometry.components();
        let mut views = [BandView {
            samples: &[],
            width: 1,
            above: None,
            below: None,
        }; 3];
        for ((view, c), plane) in views.iter_mut().zip(components).zip(planes) {
            let rows = 8 * c.v;
            let start = b * rows * c.width;
            let end = start + rows * c.width;
            *view = BandView {
                samples: plane.get(start..end).unwrap_or_default(),
                width: c.width,
                above: start.checked_sub(c.width).and_then(|s| plane.get(s..start)),
                below: plane.get(end..end + c.width),
            };
        }
        output.emit_band(b, views.get(..components.len()).unwrap_or_default(), sink);
    }

    /// A progressive file: every scan into whole-image coefficient planes, then the bands are
    /// dequantised, transformed and emitted.
    fn progressive<S: RowSink + ?Sized, C: StageClock>(
        &mut self,
        sink: &mut S,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        let planes = self.progressive_planes(clock)?;
        self.emit_progressive(&planes, sink, clock)
    }

    /// Dequantises, transforms and emits a progressive file's coefficient planes band by band.
    fn emit_progressive<S: RowSink + ?Sized, C: StageClock>(
        &self,
        planes: &[Vec<i16>],
        sink: &mut S,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        self.run_bands(sink, clock, |band, out, clock| {
            self.progressive_band(band, planes, out);
            clock.lap(DecodeStage::Idct);
            Ok(())
        })
    }

    /// Every scan of a progressive file, into whole-image coefficient planes.
    fn progressive_planes<C: StageClock>(
        &mut self,
        clock: &mut C,
    ) -> Result<[Vec<i16>; 3], JpegError> {
        let geometry = self.geometry;
        let mut planes: [Vec<i16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (slot, c) in planes.iter_mut().zip(geometry.components()) {
            *slot = zeroed(c.blocks_wide * c.blocks_high * 64)?;
        }
        let mut scan = self.first_scan;
        let mut at = self.data_at;
        loop {
            let end = self.progressive_scan(&scan, at, &mut planes)?;
            clock.lap(DecodeStage::Entropy);
            // Between scans (annex §H.4): the first marker after the data must be known; then
            // every segment to the next scan or the end of the image.
            let Some(marker) = end else {
                return Err(JpegError::Malformed("the JPEG ends inside its scan"));
            };
            let (code, _) = marker_code(self.data, marker);
            if !known_after_data(code) {
                return Err(JpegError::Malformed("an unknown marker ends a JPEG scan"));
            }
            let mut position = marker;
            let mut next_scan = None;
            loop {
                let segment = segment_at(self.data, position)?;
                match segment.code {
                    0xD9 => break,
                    0xDA => {
                        next_scan =
                            Some((ScanHeader::read(segment.body, self.ids())?, segment.next));
                        break;
                    }
                    0xC0..=0xC2 => {
                        return Err(JpegError::Malformed("a second JPEG frame header"));
                    }
                    0xCC | 0xDC => {
                        return Err(JpegError::Unsupported(
                            "a JPEG arithmetic-conditioning or number-of-lines segment",
                        ));
                    }
                    0xD0..=0xD7 | 0xD8 | 0x01 => {}
                    _ => self.table_segment(&segment, true)?,
                }
                position = next_marker_from(self.data, segment.next).ok_or(
                    JpegError::Malformed("the JPEG ends before its end-of-image marker"),
                )?;
            }
            clock.lap(DecodeStage::Header);
            match next_scan {
                Some((header, data_at)) => {
                    scan = header;
                    at = data_at;
                }
                None => break,
            }
        }
        Ok(planes)
    }

    /// One progressive scan into the planes; returns the offset of the marker after its data.
    fn progressive_scan(
        &self,
        scan: &ScanHeader,
        at: usize,
        planes: &mut [Vec<i16>; 3],
    ) -> Result<Option<usize>, JpegError> {
        let geometry = self.geometry;
        let components = scan.components();
        let (ss, se) = (usize::from(scan.ss), usize::from(scan.se));
        if components.len() == 1 {
            if ss == 0 && se != 0 {
                return Err(JpegError::Malformed(
                    "a JPEG progressive scan mixes DC and AC",
                ));
            }
        } else if se != 0 {
            return Err(JpegError::Malformed(
                "a JPEG progressive scan mixes DC and AC",
            ));
        }
        let mut state = Progressive {
            ss,
            se,
            bit: 1_i16 << scan.al,
            eob_run: 0,
        };
        let refine = scan.ah != 0;
        let interval = self.tables.restart;
        let mut bits = Bits::new(self.data, at);
        let mut preds = [0_i32; 3];
        let mut done = 0_usize;
        if let [(index, td, ta)] = *components {
            let c = self.component(index)?;
            let total = c.coded_wide * c.coded_high;
            let Some(plane) = planes.get_mut(index) else {
                return Err(JpegError::Malformed(
                    "a JPEG scan names a component its frame lacks",
                ));
            };
            let dc = if ss == 0 {
                Some(self.dc_table(td)?)
            } else {
                None
            };
            let ac = if ss != 0 {
                Some(self.ac_table(ta)?)
            } else {
                None
            };
            for by in 0..c.coded_high {
                for bx in 0..c.coded_wide {
                    if ss != 0 && !refine && state.eob_run > 0 {
                        state.eob_run -= 1;
                    } else {
                        let start = (by * c.blocks_wide + bx) * 64;
                        let Some(block) = plane
                            .get_mut(start..start + 64)
                            .and_then(|s| <&mut [i16; 64]>::try_from(s).ok())
                        else {
                            return Err(JpegError::Malformed("a JPEG block outside its plane"));
                        };
                        match (dc, ac) {
                            (Some(dc), _) if !refine => {
                                if let Some(pred) = preds.get_mut(index) {
                                    state.dc_first(&mut bits, dc, pred, block)?;
                                }
                            }
                            (Some(_), _) => state.dc_refine(&mut bits, block),
                            (None, Some(ac)) if !refine => state.ac_first(&mut bits, ac, block)?,
                            (None, Some(ac)) => state.ac_refine(&mut bits, ac, block)?,
                            (None, None) => {}
                        }
                    }
                    done += 1;
                    if interval > 0
                        && done.is_multiple_of(interval)
                        && done < total
                        && bits.restart()?
                    {
                        preds = [0; 3];
                        state.eob_run = 0;
                    }
                }
            }
        } else {
            let mut dcs = [None; 4];
            for (slot, (_, td, _)) in dcs.iter_mut().zip(components) {
                *slot = Some(self.dc_table(*td)?);
            }
            let total = geometry.mcu_x * geometry.mcu_y;
            for my in 0..geometry.mcu_y {
                for mx in 0..geometry.mcu_x {
                    for ((index, ..), dc) in components.iter().zip(dcs) {
                        let c = self.component(*index)?;
                        let (Some(plane), Some(pred)) =
                            (planes.get_mut(*index), preds.get_mut(*index))
                        else {
                            continue;
                        };
                        for v in 0..c.v {
                            for h in 0..c.h {
                                let (bx, by) = (mx * c.h + h, my * c.v + v);
                                let start = (by * c.blocks_wide + bx) * 64;
                                let Some(block) = plane
                                    .get_mut(start..start + 64)
                                    .and_then(|s| <&mut [i16; 64]>::try_from(s).ok())
                                else {
                                    return Err(JpegError::Malformed(
                                        "a JPEG block outside its plane",
                                    ));
                                };
                                match dc {
                                    Some(dc) if !refine => {
                                        state.dc_first(&mut bits, dc, pred, block)?
                                    }
                                    _ => state.dc_refine(&mut bits, block),
                                }
                            }
                        }
                    }
                    done += 1;
                    if interval > 0
                        && done.is_multiple_of(interval)
                        && done < total
                        && bits.restart()?
                    {
                        preds = [0; 3];
                        state.eob_run = 0;
                    }
                }
            }
        }
        Ok(bits.next_marker())
    }
}

/// One component of a sequential scan, as the MCU loop needs it.
struct Member<'t> {
    index: usize,
    /// Blocks per MCU across and down (1, 1 in a non-interleaved scan).
    h: usize,
    v: usize,
    blocks_wide: usize,
    dc: &'t HuffmanTable,
    ac: &'t HuffmanTable,
    quant: [i32; 64],
}
