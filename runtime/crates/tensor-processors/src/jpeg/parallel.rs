// =============================================================================
// File: jpeg/parallel.rs
// Description: The decoder's bounded multi-core schedule (TF-P02-080 slice C): an image's MCU rows split into chunks decoded by a lease of the shared CPU pool — restart-interval chunks entropy-decoded in parallel, files without restarts entropy-decoded once serially for row checkpoints and then re-decoded by chunk, progressive and multi-scan files transformed and emitted by chunk — each chunk writing its own rows, bit-identical to the one-thread decode.
// Example: decoder.parallel(&mut rgb, &mut lease, &mut clock)?;
// =============================================================================

//! **Chunks.** The image's bands (MCU rows) are split into at most [`MAX_CHUNKS`] contiguous
//! chunks. A chunk's worker produces its bands' samples into its own band buffers, upsamples and
//! converts them into the chunk's own rows of the `rgb8` image, so no two participants write the
//! same byte. A vertical upsampling filter reads the last sample row of the band above and the
//! first of the band below: when a component is filtered vertically, a chunk also produces the
//! band above its first and the band below its last (a *halo*), and uses only their edge rows.
//! Every band is therefore emitted from exactly the rows the one-thread decoder gives it.
//!
//! **Sequential files.** A chunk's entropy decoding starts from a *checkpoint*: the bit reader,
//! the DC predictors and the MCU count at the start of its first band, which is exactly the
//! one-thread decoder's state there. Task 0 of the step produces the checkpoints in order while
//! the other participants decode the chunks whose checkpoint is out:
//!
//! - in a file with a restart interval that divides the MCU row (every band starts an interval),
//!   by walking the restart markers alone: after an `RSTn` the reader starts afresh and the
//!   predictors are zero, so the state after the marker ending band `r - 1` is the state of band
//!   `r`. The marker ending an interval is the first marker after the interval's start whatever
//!   its data (the reader never reads past a marker), so the walk finds the markers the one-thread
//!   decoder meets. Any marker that is not an `RSTn` (or none) ends the walk;
//! - otherwise (and from where the walk ended) by decoding the entropy-coded data into a
//!   throwaway block, with the one-thread decoder's own loop.
//!
//! **Waiting for a checkpoint.** A chunk whose checkpoint is not out yet spins for at most
//! [`CHECKPOINT_SPIN`] and then sleeps on a condition variable the checkpoint task notifies when it
//! publishes (only when a chunk sleeps), so a participant waiting behind the serial scan of a file
//! without restarts holds no CPU.
//!
//! **The lease.** A request's lease is taken when it starts with no helper (it is in flight, so it
//! narrows the other requests' fair share while it runs) and widened only when the parallel phase
//! begins (after the frame header, and after the serial scans of a progressive or multi-scan
//! file); its helpers go back when the phase ends, so no worker is held while the caller alone
//! works. A grant of one participant decodes on the one-thread path into the same image (a
//! sequential file is then entropy-decoded once, not twice).
//!
//! **Refusals.** Each chunk stops at its first refusal; the one reported is the one met at the
//! earliest band (by any chunk or by the checkpoint scan), which is the one-thread decoder's first
//! refusal: every decoder of a band starts from that band's exact state, and a band's decoding is
//! a function of that state. A chunk that starts after a band already refused is skipped.
//!
//! **Memory.** The caller allocates one [`Scratch`] per participant before the step: the band
//! buffers, the output stage's rows and, for sequential files, the coefficients of
//! [`SEGMENT_MCUS`] MCUs (a band is entropy-decoded and transformed a segment at a time, so no
//! band of coefficients is held). [`scratch_bound`] is what
//! [`crate::image::ImageHeader::decode_demand`] funds for [`MAX_PARTICIPANTS`] of them. The step
//! itself allocates nothing: its control blocks, checkpoints and output slices are fixed arrays
//! on the caller's stack.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use tenta_cpu_simd::pool::MAX_PARTICIPANTS;
use tenta_cpu_simd::{Isa, Lease};

use super::bits::{Bits, marker_code, next_marker_from};
use super::entropy::decode_sequential;
use super::error::{JpegError, zeroed};
use super::geometry::{Geometry, Upsampling};
use super::kernels::{ProgressiveRow, SequentialRow};
use super::output::{BandView, ColourModel, Output, RowSink, RowTarget};
use super::{DecodeStage, Decoder, Member, StageClock};

/// The most chunks one image is split into.
pub(crate) const MAX_CHUNKS: usize = 64;

/// Chunks per participant: more than one, so a participant that finishes early takes another
/// (photographs are not uniformly expensive along their height).
const CHUNKS_PER_PARTICIPANT: usize = 4;

/// How long a chunk spins for its checkpoint before it sleeps until the checkpoint task publishes.
const CHECKPOINT_SPIN: Duration = Duration::from_micros(20);

/// MCUs a sequential chunk entropy-decodes before it transforms them.
pub(crate) const SEGMENT_MCUS: usize = 16;

/// The bands a chunk holds at least: one without a halo, four with (a halo band is produced
/// twice).
const MIN_BANDS: usize = 1;
const MIN_BANDS_WITH_HALO: usize = 4;

/// One participant's buffers.
pub(super) struct Scratch {
    /// Per component: [`SEGMENT_MCUS`] MCUs of dequantised coefficients (sequential files).
    coefficients: [Vec<i32>; 3],
    counts: [Vec<u8>; 3],
    /// Per component: the band being emitted, the band below it, and the row above it.
    current: [Vec<u8>; 3],
    next: [Vec<u8>; 3],
    above: [Vec<u8>; 3],
    output: Output,
}

/// What the participants produce bands from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BandSource {
    /// The first scan's entropy-coded data (a sequential file of one scan).
    Sequential,
    /// Whole-image coefficient planes (a progressive file).
    Progressive,
    /// Whole-image sample planes (a sequential file of several scans).
    Samples,
}

/// The segment length for a frame: [`SEGMENT_MCUS`], at most the MCU row.
fn segment(geometry: &Geometry) -> usize {
    SEGMENT_MCUS.min(geometry.mcu_x).max(1)
}

impl Scratch {
    fn new(
        geometry: &Geometry,
        model: ColourModel,
        isa: Isa,
        source: BandSource,
        own_row: bool,
    ) -> Result<Self, JpegError> {
        let mut scratch = Scratch {
            coefficients: [Vec::new(), Vec::new(), Vec::new()],
            counts: [Vec::new(), Vec::new(), Vec::new()],
            current: [Vec::new(), Vec::new(), Vec::new()],
            next: [Vec::new(), Vec::new(), Vec::new()],
            above: [Vec::new(), Vec::new(), Vec::new()],
            output: Output::new(geometry, model, isa, own_row)?,
        };
        let s = segment(geometry);
        for (i, c) in geometry.components().iter().enumerate() {
            if source == BandSource::Sequential {
                let blocks = s * c.h * c.v;
                if let Some(slot) = scratch.coefficients.get_mut(i) {
                    *slot = zeroed(blocks * 64)?;
                }
                if let Some(slot) = scratch.counts.get_mut(i) {
                    *slot = zeroed(blocks)?;
                }
            }
            if source != BandSource::Samples {
                let band = c.width * 8 * c.v;
                if let Some(slot) = scratch.current.get_mut(i) {
                    *slot = zeroed(band)?;
                }
                if let Some(slot) = scratch.next.get_mut(i) {
                    *slot = zeroed(band)?;
                }
                if let Some(slot) = scratch.above.get_mut(i) {
                    *slot = zeroed(c.width)?;
                }
            }
        }
        Ok(scratch)
    }

    /// The bytes this scratch holds (its buffers' capacities).
    #[cfg(test)]
    fn bytes(&self) -> u64 {
        let u8s = |v: &[Vec<u8>; 3]| v.iter().map(|b| b.capacity() as u64).sum::<u64>();
        let i32s = self
            .coefficients
            .iter()
            .map(|b| 4 * b.capacity() as u64)
            .sum::<u64>();
        i32s + u8s(&self.counts)
            + u8s(&self.current)
            + u8s(&self.next)
            + u8s(&self.above)
            + self.output.bytes()
    }
}

/// **The most bytes [`MAX_PARTICIPANTS`] participants' [`Scratch`] can hold** for a frame of
/// `components` components whose largest sampling factors are `h_max` × `v_max` and whose
/// MCU-aligned width is `aligned_width` (what [`crate::image::ImageHeader::decode_demand`] funds).
/// Per participant and component: a segment of [`SEGMENT_MCUS`] MCUs (at most the MCU row) of
/// `i32` coefficients and their counts, two bands of samples and a row; per participant, the
/// output stage's rows for the upsampled components. Exact for frames whose components are all
/// sampled alike (the first component's factors are the largest, so the others are bounded by
/// them).
pub(crate) fn scratch_bound(components: u64, h_max: u64, v_max: u64, aligned_width: u64) -> u64 {
    let (n, h, v, w) = (components, h_max.max(1), v_max.max(1), aligned_width);
    let mcu_x = w / (8 * h);
    let s = (SEGMENT_MCUS as u64).min(mcu_x).max(1);
    let per_component = s * h * v * (4 * 64 + 1) + 2 * 8 * v * w + w;
    MAX_PARTICIPANTS as u64 * (n * per_component + output_bound(n, h, v, w))
}

/// **The converted rows [`MAX_PARTICIPANTS`] participants' output stages hold for a sink that takes
/// rows by `accept`** (slice D's fused resize): `3 · width` bytes each, `width` the frame's (at most
/// its MCU-aligned width).
pub(crate) fn own_rows_bound(aligned_width: u64) -> u64 {
    MAX_PARTICIPANTS as u64 * 3 * aligned_width
}

/// The output stage's rows ([`Output`]) for such a frame: a component sampled less than the first
/// is upsampled into a padded row, and one filtered both ways also needs a row of half the width
/// for its vertical half. Exact for a frame whose other components are all filtered both ways.
fn output_bound(components: u64, h_max: u64, v_max: u64, aligned_width: u64) -> u64 {
    if h_max * v_max > 1 {
        components.saturating_sub(1) * aligned_width + aligned_width / 2
    } else {
        0
    }
}

/// How the bands are split.
#[derive(Clone, Copy, Debug)]
struct Chunks {
    bands: usize,
    count: usize,
    /// A component is filtered vertically: chunks produce halo bands.
    halo: bool,
}

impl Chunks {
    fn new(bands: usize, participants: usize, halo: bool) -> Self {
        let min = if halo { MIN_BANDS_WITH_HALO } else { MIN_BANDS };
        let most = participants
            .saturating_mul(CHUNKS_PER_PARTICIPANT)
            .clamp(1, MAX_CHUNKS);
        let count = (bands / min).clamp(1, most);
        Chunks { bands, count, halo }
    }

    /// Chunk `i`'s bands `r0..r1`.
    fn range(&self, i: usize) -> (usize, usize) {
        (
            i * self.bands / self.count,
            (i + 1) * self.bands / self.count,
        )
    }

    /// The first band chunk `i` produces: its first, or the halo band above it.
    fn first_produced(&self, i: usize) -> usize {
        let (r0, _) = self.range(i);
        if self.halo { r0.saturating_sub(1) } else { r0 }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The entropy decoder's state at the start of a band.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    bits: Bits<'a>,
    preds: [i32; 3],
    /// MCUs decoded before the band.
    done: usize,
}

/// Where a sequential decode writes a block: `(component, block row in the MCU, block column in
/// the segment)`.
trait Blocks {
    fn block(
        &mut self,
        component: usize,
        by: usize,
        column: usize,
    ) -> Option<(&mut [i32; 64], &mut u8)>;
}

/// The checkpoint scan's sink: one block, overwritten.
struct Throwaway {
    block: [i32; 64],
    count: u8,
}

impl Blocks for Throwaway {
    #[inline(always)]
    fn block(&mut self, _: usize, _: usize, _: usize) -> Option<(&mut [i32; 64], &mut u8)> {
        Some((&mut self.block, &mut self.count))
    }
}

/// A chunk's segment buffers: component `c`'s block `(by, column)` is at
/// `by · segment · h + column`.
struct Segment<'s> {
    coefficients: &'s mut [Vec<i32>; 3],
    counts: &'s mut [Vec<u8>; 3],
    /// Blocks per block row of each component's segment.
    wide: [usize; 3],
}

impl Blocks for Segment<'_> {
    #[inline(always)]
    fn block(
        &mut self,
        component: usize,
        by: usize,
        column: usize,
    ) -> Option<(&mut [i32; 64], &mut u8)> {
        let index = by * self.wide.get(component).copied()? + column;
        let block = self
            .coefficients
            .get_mut(component)?
            .as_chunks_mut::<64>()
            .0
            .get_mut(index)?;
        let count = self.counts.get_mut(component)?.get_mut(index)?;
        Some((block, count))
    }
}

/// What every decoder of a sequential band shares.
struct Entropy<'t> {
    members: [Option<Member<'t>>; 3],
    interval: usize,
    total: usize,
}

impl Entropy<'_> {
    /// Decodes `count` MCUs from `cursor` into `blocks`, MCU `j`'s blocks at columns
    /// `j · h + bx`, with the one-thread decoder's restart rule (annex §A.3).
    #[inline(always)]
    fn decode<B: Blocks>(
        &self,
        cursor: &mut Cursor<'_>,
        count: usize,
        blocks: &mut B,
    ) -> Result<(), JpegError> {
        for j in 0..count {
            for member in self.members.iter().flatten() {
                let Some(pred) = cursor.preds.get_mut(member.index) else {
                    continue;
                };
                for by in 0..member.v {
                    for bx in 0..member.h {
                        let Some((block, n)) = blocks.block(member.index, by, j * member.h + bx)
                        else {
                            return Err(JpegError::Malformed("a JPEG block outside its plane"));
                        };
                        *n = decode_sequential(
                            &mut cursor.bits,
                            member.dc,
                            member.ac,
                            &member.quant,
                            pred,
                            block,
                        )?;
                    }
                }
            }
            cursor.done += 1;
            if self.interval > 0
                && cursor.done.is_multiple_of(self.interval)
                && cursor.done < self.total
                && cursor.bits.restart()?
            {
                cursor.preds = [0; 3];
            }
        }
        Ok(())
    }
}

/// The step's shared state.
struct Shared<'a, K> {
    chunks: Chunks,
    /// Each chunk's sink (its rows of the image, or of a fused target), taken once by its task.
    rows: [Mutex<Option<K>>; MAX_CHUNKS],
    /// Each chunk's starting state (sequential files).
    checkpoints: [OnceLock<Cursor<'a>>; MAX_CHUNKS],
    /// The checkpoint task has ended (every checkpoint it will publish is out).
    checkpoints_done: AtomicBool,
    /// Chunks asleep on `published`, and the lock and condition variable they sleep on.
    sleepers: AtomicUsize,
    published_lock: Mutex<()>,
    published: Condvar,
    /// The earliest band a refusal was met at, and the refusal.
    refused_at: AtomicUsize,
    refusal: Mutex<Option<(usize, JpegError)>>,
    /// The marker after the scan's data, from the decoder of the last band.
    after: OnceLock<Option<usize>>,
}

impl<'a, K> Shared<'a, K> {
    fn new(chunks: Chunks) -> Self {
        Shared {
            chunks,
            rows: std::array::from_fn(|_| Mutex::new(None)),
            checkpoints: std::array::from_fn(|_| OnceLock::new()),
            checkpoints_done: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            published_lock: Mutex::new(()),
            published: Condvar::new(),
            refused_at: AtomicUsize::new(usize::MAX),
            refusal: Mutex::new(None),
            after: OnceLock::new(),
        }
    }

    /// Publishes chunk `index`'s checkpoint and wakes the chunks asleep for one: publishing and
    /// waking are one step, so no publication leaves a sleeper behind.
    fn publish(&self, index: usize, cursor: Cursor<'a>) {
        if let Some(slot) = self.checkpoints.get(index) {
            let _ = slot.set(cursor);
        }
        self.wake_sleepers();
    }

    /// Wakes the chunks asleep for a checkpoint, after one was published or the checkpoint task
    /// ended. A chunk announces its sleep (`sleepers`, then a fence) before it checks the
    /// checkpoint a last time, and the publisher publishes, fences, then reads `sleepers`: so
    /// either the chunk sees the checkpoint or the publisher sees the sleeper, and notifies under
    /// the lock the chunk holds until it sleeps.
    fn wake_sleepers(&self) {
        fence(Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = lock(&self.published_lock);
            self.published.notify_all();
        }
    }

    fn refuse(&self, band: usize, error: JpegError) {
        let mut slot = lock(&self.refusal);
        if slot.is_none_or(|(at, _)| band < at) {
            *slot = Some((band, error));
        }
        self.refused_at.fetch_min(band, Ordering::AcqRel);
    }

    /// A refusal was met before `band`: nothing at or after it matters.
    fn refused_before(&self, band: usize) -> bool {
        self.refused_at.load(Ordering::Acquire) < band
    }
}

/// Sets `checkpoints_done` however the checkpoint task ends (an unwind included), so no chunk
/// waits for a checkpoint that will never come.
struct CheckpointsDone<'s, 'a, K>(&'s Shared<'a, K>);

impl<K> Drop for CheckpointsDone<'_, '_, K> {
    fn drop(&mut self) {
        self.0.checkpoints_done.store(true, Ordering::Release);
        self.0.wake_sleepers();
    }
}

/// Whether a frame `height` rows high is decoded on `participants` participants: more than one,
/// and more than 32 rows, so that it has at least two bands whatever its sampling (a band is at
/// most 32 rows). Decided before the frame header is read, so the image buffer is allocated once,
/// as the decode needs it.
pub(super) fn eligible(height: u32, participants: usize) -> bool {
    participants > 1 && height > 32
}

/// Who a parallel decode's participants are.
pub(crate) enum Participants<'l, 'p> {
    /// A lease the caller holds, used as it is for the whole decode (tests and measurements).
    Leased(&'l mut Lease<'p>),
    /// A lease in flight with no helper (`lease(1)`, taken when the request started), widened to
    /// `wanted` participants only for the parallel phase.
    Widened {
        lease: &'l mut Lease<'p>,
        wanted: usize,
    },
}

impl<'l, 'p> Participants<'l, 'p> {
    /// The most participants the decode can have.
    pub(super) fn most(&self) -> usize {
        match self {
            Participants::Leased(lease) => lease.participants(),
            Participants::Widened { wanted, .. } => *wanted,
        }
    }

    /// Begins the parallel phase: the lease, widened when it is a request's in-flight lease. The
    /// phase's end ([`Phase`]'s drop, on every way out) returns the helpers it widened to.
    fn begin(&mut self) -> Phase<'_, 'l, 'p> {
        if let Participants::Widened { lease, wanted } = self {
            lease.widen(*wanted);
        }
        Phase(self)
    }
}

/// The parallel phase of a decode: its lease, whose widened helpers go back when it ends.
struct Phase<'a, 'l, 'p>(&'a mut Participants<'l, 'p>);

impl<'p> Phase<'_, '_, 'p> {
    fn lease(&mut self) -> &mut Lease<'p> {
        match &mut *self.0 {
            Participants::Leased(lease) | Participants::Widened { lease, .. } => lease,
        }
    }
}

impl Drop for Phase<'_, '_, '_> {
    fn drop(&mut self) {
        if let Participants::Widened { lease, .. } = &mut *self.0 {
            lease.return_helpers();
        }
    }
}

impl<'a> Decoder<'a> {
    /// Decodes the image into `target` on `participants`, after the serial scans of a progressive
    /// or multi-scan file. A request's in-flight lease is widened only here, once the serial work
    /// is done, and its helpers are returned when the parallel phase ends. Granted one
    /// participant, the one-thread decode writes into `target` as a sink; granted more, the target
    /// is readied for chunks ([`RowTarget::begin_chunks`]: the image sink exchanges its
    /// reservation for zero pages the participants fault in as they write their rows) and cut into
    /// one sink per chunk.
    pub(super) fn parallel<T: RowTarget, C: StageClock>(
        &mut self,
        target: &mut T,
        mut participants: Participants<'_, '_>,
        clock: &mut C,
    ) -> Result<(), JpegError> {
        if self.progressive {
            let planes = self.progressive_planes(clock)?;
            let mut phase = participants.begin();
            if phase.lease().participants() == 1 {
                drop(phase);
                self.emit_progressive(&planes, target, clock)?;
            } else {
                target.begin_chunks()?;
                self.parallel_bands(target, phase.lease(), BandSource::Progressive, &planes, &[])?;
            }
        } else if self.first_scan.count == self.geometry.components().len() {
            let mut phase = participants.begin();
            if phase.lease().participants() == 1 {
                drop(phase);
                self.sequential(target, clock)?;
            } else {
                target.begin_chunks()?;
                let after =
                    self.parallel_bands(target, phase.lease(), BandSource::Sequential, &[], &[])?;
                drop(phase);
                self.after_single_scan(after)?;
            }
        } else {
            let planes = self.multi_scan_planes(clock)?;
            let mut phase = participants.begin();
            if phase.lease().participants() == 1 {
                drop(phase);
                self.emit_planes(&planes, target, clock)?;
            } else {
                target.begin_chunks()?;
                self.parallel_bands(target, phase.lease(), BandSource::Samples, &[], &planes)?;
            }
        }
        clock.lap(DecodeStage::Output);
        Ok(())
    }

    /// The bands on the lease's participants. For a sequential file, the marker after the scan's
    /// data (from the decoder of the last band); `None` otherwise.
    fn parallel_bands<T: RowTarget>(
        &self,
        target: &mut T,
        lease: &mut Lease<'_>,
        source: BandSource,
        coefficient_planes: &[Vec<i16>],
        sample_planes: &[Vec<u8>],
    ) -> Result<Option<usize>, JpegError> {
        let participants = lease.participants();
        let mut scratch: [Option<Scratch>; MAX_PARTICIPANTS] = Default::default();
        let own_row = target.own_row();
        for slot in scratch.iter_mut().take(participants) {
            *slot = Some(Scratch::new(
                &self.geometry,
                self.model,
                self.isa,
                source,
                own_row,
            )?);
        }
        let scratch = scratch.get_mut(..participants).unwrap_or_default();
        let geometry = self.geometry;
        let halo = source != BandSource::Samples
            && geometry
                .components()
                .iter()
                .any(|c| matches!(c.upsampling, Upsampling::Vertical | Upsampling::Both));
        let chunks = Chunks::new(geometry.mcu_y, participants, halo);
        let shared = Shared::new(chunks);
        // Each chunk's rows: bands `r0..r1` are luma rows `r0 · L..min(r1 · L, height)`.
        let luma = geometry.band_rows();
        let mut ranges = [(0_usize, 0_usize); MAX_CHUNKS];
        for (i, range) in ranges.iter_mut().enumerate().take(chunks.count) {
            let (r0, r1) = chunks.range(i);
            *range = (
                (r0 * luma).min(geometry.height),
                (r1 * luma).min(geometry.height),
            );
        }
        let mut sinks: [Option<T::Chunk<'_>>; MAX_CHUNKS] = std::array::from_fn(|_| None);
        target.split(
            ranges.get(..chunks.count).unwrap_or_default(),
            sinks.get_mut(..chunks.count).unwrap_or_default(),
        );
        for (slot, sink) in shared.rows.iter().zip(sinks) {
            *lock(slot) = sink;
        }
        let entropy = if source == BandSource::Sequential {
            Some(Entropy {
                members: self.members()?,
                interval: self.tables.restart,
                total: geometry.mcu_x * geometry.mcu_y,
            })
        } else {
            None
        };
        let entropy = entropy.as_ref();
        // Task 0 produces the checkpoints (sequential files); the others are the chunks.
        let first = usize::from(source == BandSource::Sequential);
        let task = |task: usize, scratch: &mut Option<Scratch>| {
            let Some(scratch) = scratch.as_mut() else {
                return;
            };
            match (task.checked_sub(first), entropy) {
                (None, Some(entropy)) => self.checkpoints(entropy, &shared),
                (Some(chunk), entropy) => self.chunk(
                    chunk,
                    &shared,
                    scratch,
                    entropy,
                    coefficient_planes,
                    sample_planes,
                ),
                (None, None) => {}
            }
        };
        lease
            .run_with_scratch(first + chunks.count, scratch, &task)
            .map_err(|_| JpegError::Malformed("the JPEG decoder's scratch"))?;
        if let Some((_, error)) = lock(&shared.refusal).take() {
            return Err(error);
        }
        if source == BandSource::Sequential {
            return shared
                .after
                .get()
                .copied()
                .ok_or(JpegError::Malformed("the JPEG decoder wrote too few rows"));
        }
        Ok(None)
    }

    /// The checkpoint task: publishes each chunk's starting state in order, by the restart
    /// markers while every band starts an interval and they are all `RSTn`, else by decoding.
    fn checkpoints<K>(&self, entropy: &Entropy<'_>, shared: &Shared<'a, K>) {
        let _done = CheckpointsDone(shared);
        let geometry = self.geometry;
        let chunks = shared.chunks;
        let interval = entropy.interval;
        let mcu_x = geometry.mcu_x;
        // Restart markers per band, when every band starts an interval.
        let mut markers =
            (interval > 0 && mcu_x.is_multiple_of(interval)).then(|| mcu_x / interval);
        let mut position = self.data_at;
        let mut cursor = Cursor {
            bits: Bits::new(self.data, self.data_at),
            preds: [0; 3],
            done: 0,
        };
        let mut throwaway = Throwaway {
            block: [0; 64],
            count: 0,
        };
        let mut next = 0;
        for band in 0..geometry.mcu_y {
            while next < chunks.count && chunks.first_produced(next) == band {
                shared.publish(next, cursor);
                next += 1;
            }
            if next == chunks.count || shared.refused_before(band) {
                return;
            }
            if let Some(count) = markers {
                match restart_markers(self.data, position, count) {
                    Some(after) => {
                        position = after;
                        cursor = Cursor {
                            bits: Bits::new(self.data, after),
                            preds: [0; 3],
                            done: cursor.done + mcu_x,
                        };
                        continue;
                    }
                    // Not every interval of this band ends at an RSTn: decode from here.
                    None => markers = None,
                }
            }
            if let Err(error) = entropy.decode(&mut cursor, mcu_x, &mut throwaway) {
                shared.refuse(band, error);
                return;
            }
        }
    }

    /// Chunk `index`: its bands produced (with halos), emitted into its rows.
    fn chunk<K: RowSink>(
        &self,
        index: usize,
        shared: &Shared<'a, K>,
        scratch: &mut Scratch,
        entropy: Option<&Entropy<'_>>,
        coefficient_planes: &[Vec<i16>],
        sample_planes: &[Vec<u8>],
    ) {
        let chunks = shared.chunks;
        let (r0, r1) = chunks.range(index);
        let first = chunks.first_produced(index);
        if shared.refused_before(first) {
            return;
        }
        #[cfg(test)]
        if index == 1 && self.data.len() == tests::PANIC_IN_CHUNK_1.load(Ordering::Relaxed) {
            panic!("a panic injected into chunk 1");
        }
        let Some(mut sink) = shared.rows.get(index).and_then(|slot| lock(slot).take()) else {
            return;
        };
        if !sample_planes.is_empty() {
            for band in r0..r1 {
                self.emit_plane_band(band, sample_planes, &mut scratch.output, &mut sink);
            }
            return;
        }
        let outcome = match entropy {
            Some(entropy) => {
                let Some(mut cursor) = wait_for(shared, index) else {
                    return;
                };
                // A refusal leaves blocks of the segment half decoded; no later band of this
                // scratch can reach the image, which a refusal discards whole.
                self.chunk_bands(r0, r1, chunks.halo, scratch, &mut sink, |band, s, out| {
                    if shared.refused_before(band) {
                        return Err(None);
                    }
                    self.sequential_band(entropy, &mut cursor, s, out)
                        .map_err(|error| Some((band, error)))?;
                    if band + 1 == self.geometry.mcu_y {
                        let _ = shared.after.set(cursor.bits.next_marker());
                    }
                    Ok(())
                })
            }
            None => self.chunk_bands(r0, r1, chunks.halo, scratch, &mut sink, |band, _, out| {
                self.progressive_band(band, coefficient_planes, out);
                Ok(())
            }),
        };
        if let Err(Some((band, error))) = outcome {
            shared.refuse(band, error);
        }
    }

    /// Bands `r0..r1` produced and emitted, with the halo bands above and below when `halo`.
    /// `produce(band, segment, out)` fills every component's samples of `band`; it is called for
    /// consecutive bands only.
    #[allow(clippy::type_complexity)]
    fn chunk_bands<K: RowSink>(
        &self,
        r0: usize,
        r1: usize,
        halo: bool,
        scratch: &mut Scratch,
        sink: &mut K,
        mut produce: impl FnMut(
            usize,
            (&mut [Vec<i32>; 3], &mut [Vec<u8>; 3]),
            &mut [Vec<u8>; 3],
        ) -> Result<(), Option<(usize, JpegError)>>,
    ) -> Result<(), Option<(usize, JpegError)>> {
        let bands = self.geometry.mcu_y;
        let components = self.geometry.components();
        let Scratch {
            coefficients,
            counts,
            current,
            next,
            above,
            output,
        } = scratch;
        let halo_above = halo && r0 > 0;
        if halo_above {
            produce(r0 - 1, (&mut *coefficients, &mut *counts), current)?;
            keep_last_rows(current, above, components);
        }
        produce(r0, (&mut *coefficients, &mut *counts), current)?;
        for b in r0..r1 {
            let below = b + 1 < bands && (b + 1 < r1 || halo);
            if below {
                produce(b + 1, (&mut *coefficients, &mut *counts), next)?;
            }
            let mut views = [BandView {
                samples: &[],
                width: 1,
                above: None,
                below: None,
            }; 3];
            for (i, (view, c)) in views.iter_mut().zip(components).enumerate() {
                let samples = current.get(i).map(Vec::as_slice).unwrap_or_default();
                *view = BandView {
                    samples,
                    width: c.width,
                    above: (b > r0 || halo_above)
                        .then(|| above.get(i).map(Vec::as_slice))
                        .flatten(),
                    below: below
                        .then(|| next.get(i).and_then(|n| n.get(..c.width)))
                        .flatten(),
                };
            }
            output.emit_band(b, views.get(..components.len()).unwrap_or_default(), sink);
            keep_last_rows(current, above, components);
            core::mem::swap(current, next);
        }
        Ok(())
    }

    /// One sequential band from `cursor`: a segment of MCUs entropy-decoded, then transformed into
    /// `out`, to the end of the band.
    fn sequential_band(
        &self,
        entropy: &Entropy<'_>,
        cursor: &mut Cursor<'_>,
        (coefficients, counts): (&mut [Vec<i32>; 3], &mut [Vec<u8>; 3]),
        out: &mut [Vec<u8>; 3],
    ) -> Result<(), JpegError> {
        let geometry = self.geometry;
        let s = segment(&geometry);
        let components = geometry.components();
        let mut wide = [0_usize; 3];
        for (w, c) in wide.iter_mut().zip(components) {
            *w = s * c.h;
        }
        let mut m = 0;
        while m < geometry.mcu_x {
            let count = s.min(geometry.mcu_x - m);
            let mut blocks = Segment {
                coefficients: &mut *coefficients,
                counts: &mut *counts,
                wide,
            };
            entropy.decode(cursor, count, &mut blocks)?;
            for (((c, coefficients), counts), samples) in components
                .iter()
                .zip(blocks.coefficients.iter_mut())
                .zip(blocks.counts.iter())
                .zip(out.iter_mut())
            {
                let row = s * c.h;
                let used = count * c.h;
                for (by, (blocks, counts)) in coefficients
                    .as_chunks_mut::<64>()
                    .0
                    .chunks_mut(row)
                    .zip(counts.chunks(row))
                    .enumerate()
                    .take(c.v)
                {
                    let (Some(blocks), Some(counts)) = (blocks.get_mut(..used), counts.get(..used))
                    else {
                        continue;
                    };
                    self.isa.dispatch(SequentialRow {
                        blocks,
                        counts,
                        out: samples,
                        at: by * 8 * c.width + m * c.h * 8,
                        stride: c.width,
                    });
                }
            }
            m += count;
        }
        Ok(())
    }

    /// One progressive band's samples from the coefficient planes.
    pub(super) fn progressive_band(
        &self,
        band: usize,
        planes: &[Vec<i16>],
        out: &mut [Vec<u8>; 3],
    ) {
        for (i, c) in self.geometry.components().iter().enumerate() {
            let (Some(plane), Some(q), Some(samples)) =
                (planes.get(i), self.quant.get(i), out.get_mut(i))
            else {
                continue;
            };
            let blocks = plane.as_chunks::<64>().0;
            for by in 0..c.v {
                let row = band * c.v + by;
                let start = row * c.blocks_wide;
                let Some(blocks) = blocks.get(start..start + c.blocks_wide) else {
                    continue;
                };
                self.isa.dispatch(ProgressiveRow {
                    blocks,
                    quant: q,
                    out: samples,
                    at: by * 8 * c.width,
                    stride: c.width,
                });
            }
        }
    }
}

/// Copies each component's last sample row of `current` into `above`.
fn keep_last_rows(
    current: &[Vec<u8>; 3],
    above: &mut [Vec<u8>; 3],
    components: &[super::geometry::ComponentGeometry],
) {
    for ((current, above), c) in current.iter().zip(above.iter_mut()).zip(components) {
        let start = current.len().saturating_sub(c.width);
        if let Some(row) = current.get(start..) {
            above.copy_from_slice(row);
        }
    }
}

/// Waits for chunk `index`'s checkpoint; `None` when the checkpoint task ended without it (it met
/// a refusal first). Spins for [`CHECKPOINT_SPIN`], then sleeps until the checkpoint task
/// publishes (see [`Shared::wake_sleepers`]).
fn wait_for<'a, K>(shared: &Shared<'a, K>, index: usize) -> Option<Cursor<'a>> {
    let slot = shared.checkpoints.get(index)?;
    let ready = || slot.get().is_some() || shared.checkpoints_done.load(Ordering::Acquire);
    let started = Instant::now();
    let mut spins = 0_u32;
    while !ready() {
        spins = spins.wrapping_add(1);
        if spins.is_multiple_of(64) && started.elapsed() >= CHECKPOINT_SPIN {
            let mut guard = lock(&shared.published_lock);
            shared.sleepers.fetch_add(1, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            while !ready() {
                guard = shared
                    .published
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            shared.sleepers.fetch_sub(1, Ordering::SeqCst);
            break;
        }
        std::hint::spin_loop();
    }
    slot.get().copied()
}

/// The position after `count` consecutive `RSTn` markers from `at` (each the first marker after
/// the previous), or `None` when a marker is missing or is not an `RSTn`.
fn restart_markers(data: &[u8], mut at: usize, count: usize) -> Option<usize> {
    for _ in 0..count {
        let marker = next_marker_from(data, at)?;
        let (code, after) = marker_code(data, marker);
        if !(0xD0..=0xD7).contains(&code) {
            return None;
        }
        at = after;
    }
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{IMAGE_LIMITS, ImageHeader};
    use crate::jpeg::geometry::FrameComponent;
    use std::sync::Arc;
    use tenta_cpu_simd::WorkerPool;
    use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};

    /// Chunk 1 of a decode of a file of this many bytes panics (the fault injection of
    /// `a_panic_in_a_chunk_reaches_the_caller`; no other test file has its length).
    pub(super) static PANIC_IN_CHUNK_1: AtomicUsize = AtomicUsize::new(usize::MAX);

    /// **A participant's panic reaches the decode's caller**, after every participant stopped,
    /// and the lease still decodes afterwards: the serving entry answers such a panic as the
    /// decoder's fault (`catch_unwind` around `decode_rgb`), as it does for the one-thread decode.
    /// **A truncated file** on four participants decodes (zero bits past its end) or is refused as
    /// the one-thread decode does.
    #[test]
    fn a_panic_in_a_chunk_reaches_the_caller() {
        let bytes: &[u8] = include_bytes!("../../tests/fixtures/images/tolstoy.jpg");
        let header = ImageHeader::read(bytes, &IMAGE_LIMITS).expect("header");
        let reference =
            crate::jpeg::decode_rgb_at(bytes, &header, Isa::detect(), &mut ()).expect("decoded");
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(3),
            load: LoadSignal::Ignore,
            pin_to_domains: false,
            ..PoolConfig::default()
        });
        let mut lease = pool.lease(4);
        assert!(lease.participants() > 1);
        PANIC_IN_CHUNK_1.store(bytes.len(), Ordering::Relaxed);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::jpeg::decode_rgb_leased(bytes, &header, Isa::detect(), &mut lease, &mut ())
        }));
        PANIC_IN_CHUNK_1.store(usize::MAX, Ordering::Relaxed);
        let payload = caught.expect_err("the injected panic");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"a panic injected into chunk 1")
        );
        let again =
            crate::jpeg::decode_rgb_leased(bytes, &header, Isa::detect(), &mut lease, &mut ());
        assert_eq!(again.as_ref().ok(), Some(&reference));
        // A truncated file: the walk admits a file cut inside its scan only if it still ends with
        // EOI, so cut the data and keep the marker.
        let mut cut = bytes[..bytes.len() * 2 / 3].to_vec();
        cut.extend_from_slice(&[0xFF, 0xD9]);
        let header = ImageHeader::read(&cut, &IMAGE_LIMITS).expect("the walk admits it");
        let one = crate::jpeg::decode_rgb_at(&cut, &header, Isa::detect(), &mut ());
        let many =
            crate::jpeg::decode_rgb_leased(&cut, &header, Isa::detect(), &mut lease, &mut ());
        assert_eq!(one, many);
        println!("the truncated file: {:?}", many.as_ref().map(Vec::len));
    }

    fn geometry(width: usize, height: usize, frame: &[FrameComponent]) -> Option<Geometry> {
        Geometry::new(width, height, frame).ok()
    }

    /// **The scratch bound is the participants' real buffers**: equal to [`MAX_PARTICIPANTS`]
    /// scratches of a sequential file wherever every component is sampled 1 × 1, and at least
    /// them for every sampling of the v1 family, at sizes from one MCU to wider than a segment;
    /// its output-row term equal to the output stage's rows of a 4:2:0 frame.
    ///
    /// **Mutations.** Drop a term of [`scratch_bound`] (the coefficient segment, a band, the row
    /// above) or of [`output_bound`], or count one participant fewer: an equality fails.
    #[test]
    fn the_scratch_bound_is_the_real_scratch() {
        let mut checked = 0;
        for (w, h) in [
            (1, 1),
            (17, 9),
            (130, 70),
            (333, 47),
            (1031, 64),
            (4256, 16),
        ] {
            for factors in [
                vec![(1_u8, 1_u8)],
                vec![(1, 1), (1, 1), (1, 1)],
                vec![(2, 2), (2, 2), (2, 2)],
                vec![(2, 2), (1, 1), (1, 1)],
                vec![(2, 1), (1, 1), (1, 1)],
                vec![(1, 2), (1, 1), (1, 1)],
                vec![(4, 2), (1, 1), (2, 1)],
                vec![(4, 4), (2, 2), (1, 1)],
            ] {
                let frame: Vec<FrameComponent> = factors
                    .iter()
                    .enumerate()
                    .map(|(i, (h, v))| (i as u8, *h, *v, 0))
                    .collect();
                let Some(g) = geometry(w, h, &frame) else {
                    continue;
                };
                let scratch =
                    |source| Scratch::new(&g, ColourModel::YCbCr, Isa::detect(), source, false);
                let real = scratch(BandSource::Sequential).expect("allocated").bytes()
                    * MAX_PARTICIPANTS as u64;
                let n = frame.len() as u64;
                let h_max = u64::from(factors.iter().map(|f| f.0).max().unwrap_or(1));
                let v_max = u64::from(factors.iter().map(|f| f.1).max().unwrap_or(1));
                let (h_max, v_max) = if n == 1 { (1, 1) } else { (h_max, v_max) };
                let aligned = (w as u64).div_ceil(8 * h_max) * 8 * h_max;
                let bound = scratch_bound(n, h_max, v_max, aligned);
                // Every component sampled 1 × 1: the bound is the scratch itself.
                let full = factors.iter().all(|f| *f == (1, 1)) || n == 1;
                if full {
                    assert_eq!(bound, real, "{w}x{h} {factors:?}");
                } else {
                    assert!(bound >= real, "{w}x{h} {factors:?}: {bound} < {real}");
                }
                // The output rows: exact when the others are filtered both ways (4:2:0).
                let output = Output::new(&g, ColourModel::YCbCr, Isa::detect(), false)
                    .expect("allocated")
                    .bytes();
                let output_bound = output_bound(n, h_max, v_max, aligned);
                if factors == [(2, 2), (1, 1), (1, 1)] {
                    assert_eq!(output_bound, output, "{w}x{h}");
                } else {
                    assert!(output_bound >= output, "{w}x{h} {factors:?}");
                }
                for source in [BandSource::Progressive, BandSource::Samples] {
                    let other = scratch(source).expect("allocated").bytes();
                    assert!(other * MAX_PARTICIPANTS as u64 <= real);
                }
                checked += 1;
            }
        }
        assert!(checked > 30, "{checked}");
    }

    /// **The refusal kept is the earliest band's, whatever order they arrive in**, and only the
    /// bands after it are skipped.
    ///
    /// **Mutations.** Keep the latest refusal, or skip every band once any refusal is in: an
    /// assertion fails. (Which chunk refuses first in time depends on scheduling, so the ordering
    /// rule is held here rather than by a decode.)
    #[test]
    fn the_earliest_bands_refusal_is_kept_and_only_later_bands_are_skipped() {
        let shared: Shared<'_, ()> = Shared::new(Chunks::new(40, 8, false));
        assert!(!shared.refused_before(39));
        shared.refuse(20, JpegError::Malformed("later"));
        assert!(!shared.refused_before(20) && shared.refused_before(21));
        shared.refuse(2, JpegError::Malformed("earlier"));
        shared.refuse(30, JpegError::Malformed("latest"));
        assert!(!shared.refused_before(2) && shared.refused_before(3));
        assert_eq!(
            *lock(&shared.refusal),
            Some((2, JpegError::Malformed("earlier")))
        );
    }

    /// Runs `wait_for(shared, 1)` on a thread of its own and returns a receiver of its answer
    /// (the cursor's MCU count), so a wait that never ends fails the test instead of hanging it.
    fn waiting(shared: &Arc<Shared<'static, ()>>) -> std::sync::mpsc::Receiver<Option<usize>> {
        let (send, receive) = std::sync::mpsc::channel();
        let shared = Arc::clone(shared);
        std::thread::spawn(move || {
            let _ = send.send(wait_for(&shared, 1).map(|cursor| cursor.done));
        });
        receive
    }

    /// Waits until a chunk sleeps on `shared` (it spun out its window), within five seconds.
    fn asleep<K>(shared: &Shared<'_, K>) -> bool {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while shared.sleepers.load(Ordering::SeqCst) == 0 {
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// **A chunk sleeps for its checkpoint and wakes when it is published**, and a chunk whose
    /// checkpoint never comes wakes, empty-handed, when the checkpoint task ends.
    ///
    /// **Mutations.** Publish without waking the sleepers, or end the checkpoint task without
    /// waking them: a waiter never answers. Spin without sleeping: no sleeper is seen.
    #[test]
    fn a_chunk_sleeps_until_its_checkpoint_is_published_or_the_task_ends() {
        static DATA: [u8; 16] = [0; 16];
        let shared = Arc::new(Shared::new(Chunks::new(8, 2, false)));
        let answer = waiting(&shared);
        assert!(asleep(&shared), "the chunk sleeps once it has spun");
        shared.publish(
            1,
            Cursor {
                bits: Bits::new(&DATA, 0),
                preds: [0; 3],
                done: 5,
            },
        );
        assert_eq!(answer.recv_timeout(Duration::from_secs(5)), Ok(Some(5)));
        assert_eq!(shared.sleepers.load(Ordering::SeqCst), 0);

        let shared = Arc::new(Shared::new(Chunks::new(8, 2, false)));
        let answer = waiting(&shared);
        assert!(asleep(&shared));
        drop(CheckpointsDone(&shared));
        assert_eq!(answer.recv_timeout(Duration::from_secs(5)), Ok(None));
    }

    #[test]
    fn chunks_cover_every_band_once_and_respect_their_minimum() {
        for bands in 1..200 {
            for participants in 1..=8 {
                for halo in [false, true] {
                    let chunks = Chunks::new(bands, participants, halo);
                    assert!(chunks.count >= 1 && chunks.count <= MAX_CHUNKS);
                    let mut next = 0;
                    for i in 0..chunks.count {
                        let (r0, r1) = chunks.range(i);
                        assert_eq!(r0, next);
                        assert!(r1 > r0, "{bands} {participants} {halo}");
                        next = r1;
                    }
                    assert_eq!(next, bands);
                }
            }
        }
    }
}
