// =============================================================================
// File: whisper_runner.rs
// Description: The Whisper engine's dispatch road on one card (TF-P02-129): its own code buffer of one program list (the Whisper programs, or the tensor-graph programs the post-norm encoder chains), its own queue and completion signal, an argument arena in the card's memory, and the typed argument blocks of every Whisper program with the geometry each is dispatched with.
// Example: let mut runner = WhisperRunner::open(&context)?; runner.push(WhisperKernel::LayerNorm, rows, &args.bytes())?; runner.flush()?;
// =============================================================================

//! **One chain a word.** The engine pushes the dispatches of one word (an encoder window, a decoder
//! step) and flushes them as one submission: every packet carries the barrier bit (each reads what
//! the one before it wrote), the first acquires and the last releases at system scope, and only the
//! last signals. A chain longer than the argument arena is flushed in parts, each waited for.
//!
//! **An acquire only where a cache can hold a stale line** ([`super::fences`]): every other packet acquires at agent
//! scope, except one whose dispatch states its ranges ([`WhisperRunner::access_next`]) and reads no byte read and
//! then written since the last acquire. A staged pass and a tensor group's wave state nothing: what lands behind
//! their gates is not a dispatch of the chain.
//!
//! **One road, two program lists** ([`RunnerProgram`]): the Whisper engine and the vision tower run
//! the Whisper programs; the post-norm encoder (ADR-0043 amendment of 2026-12-01) runs the
//! tensor-graph programs, the same packets over a code buffer of that list.
//!
//! **Bounds.** Every program forms its byte offsets in 32 bits from a 64-bit base. The product's
//! builder refuses an extent whose last byte is at or past 2³² before anything is dispatched; the row
//! programs' builders bound the row width, and the engine bounds their rows, seats, tokens and
//! positions (a token, a position and a seat are device data the programs read unchecked).

use std::io;
use std::time::Duration;

use super::fences::{Access, Extents, Fences, Reach};
use crate::aql::{BarrierAndPacket, FenceScope, KernelDispatchPacket};
use crate::emitter::gemma4_program::Gemma4Kernel;
use crate::emitter::graph_program::{GRAPH_CODE_BYTES, GRAPH_MODULE_BYTES, GraphKernel};
use crate::emitter::post_norm_program::PostNormKernel;
use crate::emitter::whisper_program::WHISPER_CODE_BYTES;
use crate::emitter::whisper_program::{
    WHISPER_FLASH_D80_HEAD_WIDTH, WHISPER_FLASH_QUERY_TILES, WHISPER_GEMM_DECODE_STEPS,
    WHISPER_GEMM_GELU, WHISPER_GEMM_GELU_TANH, WHISPER_GEMM_HALF, WHISPER_GEMM_HALF_TRANSPOSED,
    WHISPER_MODULE_BYTES, WHISPER_ROTARY_HEAD_WIDTH, WHISPER_ROTARY_KERNARG_BYTES,
    WHISPER_ROTARY_PAIRS, WHISPER_ROW_CHUNKS, WhisperKernel,
};
use crate::emitter::{Emitter, EmitterError, NativeModule};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;

use super::program::Program;

/// Dispatches the arena holds before a chain is flushed in parts.
const KERNARG_SLOTS: usize = 4096;

/// **The dispatches one wave of a tensor group may queue** ([`WhisperRunner::open_group`]): the argument arena whole,
/// since a group's wave is published whole or refused, never flushed in parts past its marks.
pub(crate) const GROUP_WAVE_DISPATCHES: usize = KERNARG_SLOTS;

/// **A tensor group's wave as its segments are cut** (ADR-0049 amendment of 2026-12-06): whether one is open, a gate
/// on each signal of a segment's gate before the segment's first dispatch, and a handoff of each signal of its
/// handoff after its last. Only [`WhisperRunner::flush_group`] publishes it; every other flush is refused while it is
/// open ([`Self::refuse`]), and a discard forgets it ([`Self::clear`]), so no mark outlives the dispatches it names.
#[derive(Debug, Default)]
pub(crate) struct GroupWave {
    open: bool,
    gates: Vec<(usize, u64)>,
    handoffs: Vec<(usize, u64)>,
    /// The wave's first dispatch the next segment holds.
    start: usize,
}

impl GroupWave {
    /// **Ends a segment at `queued` dispatches of the wave**: its gate before its first, its handoff after its last.
    /// Opens the wave where none is.
    ///
    /// # Errors
    ///
    /// A segment of no dispatch, which no gate or handoff could stand at.
    pub(crate) fn mark(&mut self, queued: usize, gate: &[u64], handoff: &[u64]) -> io::Result<()> {
        if queued <= self.start {
            return Err(invalid("a tensor group's segment of no dispatch"));
        }
        self.open = true;
        self.gates
            .extend(gate.iter().map(|signal| (self.start, *signal)));
        self.handoffs
            .extend(handoff.iter().map(|signal| (queued - 1, *signal)));
        self.start = queued;
        Ok(())
    }

    /// Whether a wave is open: its dispatches are published by [`WhisperRunner::flush_group`] alone.
    pub(crate) const fn is_open(&self) -> bool {
        self.open
    }

    /// **Refuses `what` while a wave is open**, by name.
    ///
    /// # Errors
    ///
    /// An open wave.
    pub(crate) fn refuse(&self, what: &str) -> io::Result<()> {
        if self.open {
            return Err(invalid(&format!(
                "{what} inside a tensor group's wave, whose gates and handoffs only its group flush runs"
            )));
        }
        Ok(())
    }

    /// Forgets the wave: closed, no mark.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}

/// **A group wave's mark**: the queue position of the dispatch it stands at, and its signal.
type Mark = (usize, u64);

/// **The chained lanes** (ABI 44 group 41, [`WhisperRunner::open_lane`]): a pass queued behind the one on the card,
/// each its own half of the argument arena and its own completion signal, so the host builds and publishes the next
/// pass while the card runs the one before it.
pub(crate) const CHAIN_LANES: usize = 2;

/// The argument slots of one chained lane: its half of the arena. A lane's pass is published whole or refused.
const LANE_SLOTS: usize = KERNARG_SLOTS / CHAIN_LANES;
/// How long one submission may run before it is reported lost.
const DEADLINE: Duration = Duration::from_secs(120);
/// The exclusive bound of every byte offset a program forms.
const OFFSET_LIMIT: u64 = 1 << 32;

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.to_owned())
}

/// **A program list a runner emits into its code buffer and dispatches**: each program's slot, its
/// workgroup, its argument block and its local memory, read from the list's own declarations.
pub(crate) trait RunnerProgram: Copy + Ord + std::fmt::Debug + 'static {
    /// The bytes the list's code buffer is given: one module slot a program.
    const CODE_BYTES: u64;
    /// The bytes one program's slot is given.
    const MODULE_BYTES: u64;
    /// The bytes one dispatch's argument block is given in the arena: at least the widest block of
    /// the list (held by `every_argument_block_fits_its_slot`).
    const KERNARG_SLOT: usize;
    /// Every program of the list, each once.
    fn all() -> &'static [Self];
    fn index(self) -> usize;
    fn threads(self) -> u16;
    fn kernarg_bytes(self) -> u16;
    fn group_segment(self) -> u32;
    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal.
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError>;
    /// **Whether this program is a tensor group's in-kernel handoff** (`crate::kernels::group::handoff_fences`).
    fn handoff(self) -> bool {
        false
    }
}

impl RunnerProgram for WhisperKernel {
    const CODE_BYTES: u64 = WHISPER_CODE_BYTES;
    const MODULE_BYTES: u64 = WHISPER_MODULE_BYTES;
    const KERNARG_SLOT: usize = 128;
    fn all() -> &'static [Self] {
        &Self::ALL
    }
    fn index(self) -> usize {
        Self::index(self)
    }
    fn threads(self) -> u16 {
        Self::threads(self)
    }
    fn kernarg_bytes(self) -> u16 {
        Self::kernarg_bytes(self)
    }
    fn group_segment(self) -> u32 {
        Self::group_segment(self)
    }
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        Self::build(self, emitter)
    }
}

impl RunnerProgram for GraphKernel {
    const CODE_BYTES: u64 = GRAPH_CODE_BYTES;
    const MODULE_BYTES: u64 = GRAPH_MODULE_BYTES;
    // the Conv's 176 bytes, rounded to the arena's 64-byte alignment
    const KERNARG_SLOT: usize = 192;
    fn all() -> &'static [Self] {
        &Self::ALL
    }
    fn index(self) -> usize {
        Self::index(self)
    }
    fn threads(self) -> u16 {
        Self::threads(self)
    }
    fn kernarg_bytes(self) -> u16 {
        Self::kernarg_bytes(self)
    }
    fn group_segment(self) -> u32 {
        Self::group_segment(self)
    }
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        Self::build(self, emitter)
    }
}

impl RunnerProgram for PostNormKernel {
    const CODE_BYTES: u64 = GRAPH_MODULE_BYTES * PostNormKernel::ALL.len() as u64;
    const MODULE_BYTES: u64 = GRAPH_MODULE_BYTES;
    // the borrowed Conv-free graph blocks and the encoder's own 64 bytes fit the graph list's slot
    const KERNARG_SLOT: usize = 192;
    fn all() -> &'static [Self] {
        &Self::ALL
    }
    fn index(self) -> usize {
        Self::index(self)
    }
    fn threads(self) -> u16 {
        Self::threads(self)
    }
    fn kernarg_bytes(self) -> u16 {
        Self::kernarg_bytes(self)
    }
    fn group_segment(self) -> u32 {
        Self::group_segment(self)
    }
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        Self::build(self, emitter)
    }
}

impl RunnerProgram for Gemma4Kernel {
    const CODE_BYTES: u64 = GRAPH_MODULE_BYTES * Gemma4Kernel::ALL.len() as u64;
    const MODULE_BYTES: u64 = GRAPH_MODULE_BYTES;
    // the norm's chain of three blocks of 128 bytes (a layer's key, value and query head norms in one dispatch)
    const KERNARG_SLOT: usize = 384;
    fn all() -> &'static [Self] {
        &Self::ALL
    }
    fn index(self) -> usize {
        Self::index(self)
    }
    fn threads(self) -> u16 {
        Self::threads(self)
    }
    fn kernarg_bytes(self) -> u16 {
        Self::kernarg_bytes(self)
    }
    fn group_segment(self) -> u32 {
        Self::group_segment(self)
    }
    fn handoff(self) -> bool {
        self == Self::ExchangeFlags
    }
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        Self::build(self, emitter)
    }
}

/// **One queued dispatch**: its program, its workgroups, its argument slot, whether it waits for every dispatch
/// before it (the barrier bit), the load of a staged pass it reads and the ranges it states.
type Pending<K> = (K, u32, usize, bool, Option<usize>, Option<Access>);

/// **The dispatch road**: code, queue, signal and the argument arena of one engine on one card,
/// over the program list `K` (the Whisper programs unless named).
pub(crate) struct WhisperRunner<K: RunnerProgram = WhisperKernel> {
    queue: NativeQueue,
    signal: CompletionSignal,
    _code: MemoryBuffer,
    descriptors: Vec<u64>,
    kernargs: MemoryBuffer,
    /// The dispatches pushed since the last flush: the program, its workgroups, its slot,
    /// whether it waits for every dispatch before it (the barrier bit), the load of a staged
    /// pass it reads ([`Self::push_reading`]) and the ranges it states ([`Self::access_next`]).
    pending: Vec<Pending<K>>,
    /// **The ranges the next dispatch queued reads and writes** ([`Self::access_next`]).
    next_access: Option<Access>,
    /// The packets published that acquired nothing ([`super::fences`]).
    skipped_acquires: u64,
    /// **Whether the queued pass is a staged one** ([`Self::stage`]): a full argument arena then
    /// refuses the next dispatch instead of flushing part of the pass ungated.
    staging: bool,
    /// **The tensor group's wave the dispatches queued are** ([`Self::open_group`], [`Self::mark_segment`]): its gates
    /// and handoffs are marked by queue position, so only [`Self::flush_group`] publishes it; an ordinary flush, a
    /// staged one, the test profile's and a full arena's are refused rather than run it ungated.
    wave: GroupWave,
    /// **Whether the open group step has published part of its wave** ([`Self::cut_group`]): its handoffs have raised
    /// on the peers, so the host's count already runs ahead of anything the step may still refuse.
    cut_in_step: bool,
    /// Dispatches submitted since the runner opened, for the timing lines.
    dispatched: u64,
    /// Diagnostic (`--diagnostics gpu-stamps`): the device's stamps of every chain and the host's split of each
    /// flush.
    stamps: Option<RunnerStamps>,
    /// **The checks' per-dispatch profile**: when set, every push is flushed alone and its wall
    /// time added to its program's and workgroups' entry. Test builds only.
    #[cfg(test)]
    pub(crate) profile: Option<std::collections::BTreeMap<(K, u32), (u32, f64)>>,
    /// The checks' split of a flush: seconds publishing the packets, seconds waiting for the card.
    #[cfg(test)]
    pub(crate) split: (f64, f64),
    /// **The chained lanes** ([`CHAIN_LANES`], opened at their first use): each one's completion signal and the
    /// submission on the card, if any, with its dispatches.
    lanes: Vec<Lane>,
    /// **The lane the queued dispatches are for** ([`Self::open_lane`]), or none for an ordinary flush.
    lane: Option<usize>,
    /// **The weights' card slots' marks** ([`Self::gate_next`], [`Self::hand_off_last`]): a gate on a staged unit's
    /// ready signal before its first reader and a lowering of its consumed signal after its last, by queue position,
    /// published by whichever flush runs those dispatches (an ordinary one, a group's, a staged pass's).
    slot_marks: (Vec<Mark>, Vec<Mark>),
    /// **A chain was committed to the card and its completion never confirmed** ([`Self::unconfirmed`]): set as a
    /// flush commits, cleared once its wait answers; a wait that fails leaves it.
    unconfirmed: bool,
}

/// **One chained lane**: its completion signal, and its pass on the card (the queue's index and the dispatches).
struct Lane {
    signal: CompletionSignal,
    submitted: Option<(u64, u64)>,
}

/// **A runner's diagnostic profile** (`--diagnostics gpu-stamps`): the stamp program's own code, the device's stamps,
/// the names of the dispatches queued since the last flush, and the host's split of its flushes.
struct RunnerStamps {
    _code: MemoryBuffer,
    descriptor: u64,
    stamps: super::stamp::Stamps,
    /// Each queued dispatch's name and workgroups, in the queue's order.
    labels: Vec<(String, u32)>,
    /// The name [`WhisperRunner::name_next`] gave the next dispatch.
    named: Option<String>,
    clock: FlushClock,
    /// When the last flush ended: the host's build of the next chain is timed from it.
    since: Option<std::time::Instant>,
}

/// Seconds the host spent between two flushes (building the next chain), publishing a chain and waiting for it.
#[derive(Default)]
struct FlushClock {
    build: f64,
    publish: f64,
    wait: f64,
    flushes: u64,
    dispatches: u64,
}

impl RunnerStamps {
    fn open(context: &NativeContext) -> io::Result<Self> {
        let module = Program::Stamp
            .build(Emitter::gfx1201())
            .map_err(|error| io::Error::other(format!("the stamp program: {error:?}")))?;
        let mut code = MemoryBuffer::allocate(
            context,
            (module.image.len() as u64).next_multiple_of(4096),
            MemoryKind::DeviceCode,
        )?;
        code.zero()?;
        code.write(0, &module.image)?;
        Ok(Self {
            descriptor: code.va() + module.descriptor_offset,
            _code: code,
            stamps: super::stamp::Stamps::open(context)?,
            labels: Vec::new(),
            named: None,
            clock: FlushClock::default(),
            since: None,
        })
    }
}

impl<K: RunnerProgram> WhisperRunner<K> {
    /// Emits the list's programs into a code buffer of their own on `context`'s card and opens a
    /// queue.
    ///
    /// # Errors
    /// An emitter refusal or a device allocation or queue refusal.
    pub(crate) fn open(context: &NativeContext) -> io::Result<Self> {
        let mut code = MemoryBuffer::allocate(context, K::CODE_BYTES, MemoryKind::DeviceCode)?;
        code.zero()?;
        let mut descriptors = vec![0_u64; K::all().len()];
        for &kernel in K::all() {
            let module = kernel
                .build(Emitter::gfx1201())
                .map_err(|error| io::Error::other(format!("{kernel:?}: {error:?}")))?;
            let base = K::MODULE_BYTES * kernel.index() as u64;
            code.write(
                usize::try_from(base).map_err(io::Error::other)?,
                &module.image,
            )?;
            descriptors[kernel.index()] = code.va() + base + module.descriptor_offset;
        }
        let mut kernargs = MemoryBuffer::allocate(
            context,
            (K::KERNARG_SLOT * KERNARG_SLOTS) as u64,
            // the card's own memory, as the dense runner's (`Self::card_bytes`)
            MemoryKind::DeviceData,
        )?;
        kernargs.zero()?;
        let queue = NativeQueue::create(context)?;
        let signal = queue.create_signal()?;
        Ok(Self {
            queue,
            signal,
            _code: code,
            descriptors,
            kernargs,
            pending: Vec::new(),
            next_access: None,
            skipped_acquires: 0,
            staging: false,
            wave: GroupWave::default(),
            cut_in_step: false,
            dispatched: 0,
            stamps: if super::stamp::requested() {
                Some(RunnerStamps::open(context)?)
            } else {
                None
            },
            #[cfg(test)]
            profile: None,
            #[cfg(test)]
            split: (0.0, 0.0),
            lanes: Vec::new(),
            lane: None,
            slot_marks: (Vec::new(), Vec::new()),
            unconfirmed: false,
        })
    }

    /// **Gates the next dispatch queued on `signal`** (a staged weights unit's ready signal, lowered by the copy queue
    /// once its copy landed): a barrier-AND before it, acquired at system scope, published by the flush that runs it.
    ///
    /// # Errors
    /// Inside a chained lane, whose pass carries no such mark.
    pub(crate) fn gate_next(&mut self, signal: u64) -> io::Result<()> {
        if self.lane.is_some() {
            return Err(invalid("a weights slot's gate inside a chained lane"));
        }
        self.slot_marks.0.push((self.pending.len(), signal));
        Ok(())
    }

    /// **Whether an ordinary, group or staged chain was committed and its completion never confirmed** (its wait failed
    /// or never answered): its dispatches may still run on the card. A failure before the commit leaves it as the
    /// chain before left it, so `false` there means nothing of the failed chain reached the card.
    pub(crate) const fn unconfirmed(&self) -> bool {
        self.unconfirmed
    }

    /// **Lowers `signal` once the last dispatch queued has retired** (a staged weights unit's consumed signal, which
    /// the copy of the unit after it in its slot waits for): a barrier-AND after it, released at system scope.
    ///
    /// # Errors
    /// Nothing queued, or inside a chained lane.
    pub(crate) fn hand_off_last(&mut self, signal: u64) -> io::Result<()> {
        let Some(at) = self.pending.len().checked_sub(1) else {
            return Err(invalid("a weights slot's handoff behind no dispatch"));
        };
        if self.lane.is_some() {
            return Err(invalid("a weights slot's handoff inside a chained lane"));
        }
        self.slot_marks.1.push((at, signal));
        Ok(())
    }

    /// **The bytes this runner holds on the card**: its code, then its argument arena. Both lie in the card's own
    /// memory: an arena in uncached host memory had the packet processor and every workgroup read its arguments
    /// across the bus before it could start (2026-12-03, Gemma 4 E2B's one-seat decode step 4 % slower).
    pub(crate) const fn card_bytes() -> [u64; 2] {
        [K::CODE_BYTES, (K::KERNARG_SLOT * KERNARG_SLOTS) as u64]
    }

    /// Queues one dispatch of `workgroups` workgroups reading `args`.
    ///
    /// # Errors
    /// An argument block of another length than the program reads, no workgroup, or a refusal of
    /// the flush a full arena makes.
    pub(crate) fn push(&mut self, kernel: K, workgroups: u32, args: &[u8]) -> io::Result<()> {
        self.queue_dispatch(kernel, workgroups, args, true, None)
    }

    /// [`Self::push`] for a dispatch that reads load `load` of a staged pass (a row of the pool's
    /// arenas, `kv_stage::stage_marks`), where it reads one: its gate and handoff are placed by it.
    pub(crate) fn push_loading(
        &mut self,
        kernel: K,
        workgroups: u32,
        args: &[u8],
        load: Option<usize>,
    ) -> io::Result<()> {
        self.queue_dispatch(kernel, workgroups, args, true, load)
    }

    /// **Says whether the dispatches queued from now are a staged pass's**: a full argument arena
    /// then refuses a dispatch rather than flush part of the pass ungated.
    pub(crate) fn stage(&mut self, staging: bool) {
        self.staging = staging;
    }

    /// **Says the dispatches queued from now are a tensor group's wave** (ADR-0049 amendment of 2026-12-06), until
    /// [`Self::flush_group`] publishes it or [`Self::discard`] drops it: a full argument arena then refuses a
    /// dispatch, and every flush but [`Self::flush_group`] is refused, so no gate or handoff marked by its position is
    /// ever run past or dropped.
    ///
    /// **Inside a chained lane** (ABI 44 group 41, a Gemma 4 group's chained pass) the wave is the lane's pass: its
    /// marks are published by [`Self::submit_lane`] with the lane's dispatches, and never by a flush.
    ///
    /// # Errors
    /// None today; kept fallible for the road's callers.
    pub(crate) fn open_group(&mut self) -> io::Result<()> {
        self.wave.open = true;
        self.cut_in_step = false;
        Ok(())
    }

    /// **Publishes the open wave part way through a group step and opens the next** (a wave past its cut): the step's
    /// handoffs so far have raised on the peers once this returns, which [`Self::cut_in_step`] answers until the step
    /// opens again.
    ///
    /// # Errors
    /// As [`Self::flush_group`].
    pub(crate) fn cut_group(&mut self) -> io::Result<()> {
        self.cut_in_step = true;
        self.flush_group()?;
        self.wave.open = true;
        Ok(())
    }

    /// **Whether the open group step has published part of its wave** ([`Self::cut_group`]): a refusal past it is no
    /// longer one that moved nothing.
    pub(crate) const fn cut_in_step(&self) -> bool {
        self.cut_in_step
    }

    /// **The dispatches the open wave may queue in all**: a chained lane's half of the argument arena inside a lane,
    /// the arena whole ([`GROUP_WAVE_DISPATCHES`]) outside one.
    pub(crate) const fn wave_room(&self) -> usize {
        if self.lane.is_some() {
            LANE_SLOTS
        } else {
            GROUP_WAVE_DISPATCHES
        }
    }

    /// **Whether a chained lane is open**: its dispatches are published by [`Self::submit_lane`] alone.
    pub(crate) const fn in_lane(&self) -> bool {
        self.lane.is_some()
    }

    /// **Ends a segment of the open group wave** (opening it where none is) at the dispatches queued so far: a gate
    /// on each `gate` signal before its first dispatch and a lowering of each `handoff` signal after its last.
    ///
    /// Inside a chained lane the positions are the lane's own dispatches', which [`Self::submit_lane`] publishes.
    ///
    /// # Errors
    /// A segment of no dispatch; the wave is dropped.
    pub(crate) fn mark_segment(&mut self, gate: &[u64], handoff: &[u64]) -> io::Result<()> {
        let marked = self.wave.mark(self.pending.len(), gate, handoff);
        if marked.is_err() {
            self.discard();
        }
        marked
    }

    /// **Refuses an ordinary flush of an open group wave**, dropping the wave: its marks would be run past.
    fn refuse_grouped(&mut self, what: &str) -> io::Result<()> {
        let refused = self.wave.refuse(what);
        if refused.is_err() {
            self.discard();
        }
        refused
    }

    /// [`Self::push`] for a dispatch that reads nothing the dispatch before it writes and writes
    /// nothing it reads (the key and value products beside the query's): its packet carries no
    /// barrier, so the packet processor may run it beside that one. The next barrier orders every
    /// consumer behind both.
    pub(crate) fn push_beside(
        &mut self,
        kernel: K,
        workgroups: u32,
        args: &[u8],
    ) -> io::Result<()> {
        self.queue_dispatch(kernel, workgroups, args, false, None)
    }

    /// **States what the next dispatch queued reads and writes** ([`super::fences`]): it acquires nothing where it
    /// reads no byte read and then written since the last acquire. A dispatch queued without one acquires, and so does
    /// the next. Kept for the next dispatch only, whatever its push answers.
    pub(crate) fn access_next(&mut self, access: Access) {
        self.next_access = Some(access);
    }

    /// **States what the next dispatch queued reads and writes, by the engine's buffers** ([`Extents::access`]):
    /// nothing is stated where an argument lies outside them, so that dispatch acquires.
    pub(crate) fn state_next(&mut self, extents: &Extents, reads: &[Reach], writes: &[Reach]) {
        self.next_access = extents.access(reads, writes);
    }

    /// The packets published so far that acquired nothing.
    #[cfg(test)]
    pub(crate) const fn skipped_acquires(&self) -> u64 {
        self.skipped_acquires
    }

    fn queue_dispatch(
        &mut self,
        kernel: K,
        workgroups: u32,
        args: &[u8],
        barrier: bool,
        load: Option<usize>,
    ) -> io::Result<()> {
        // (a staged pass's and a group wave's dispatches state nothing: their gates order what is not a dispatch)
        let access = self
            .next_access
            .take()
            .filter(|_| !self.staging && !self.wave.is_open());
        if args.len() != usize::from(kernel.kernarg_bytes()) || workgroups == 0 {
            return Err(invalid(&format!(
                "a Whisper dispatch of another argument block ({kernel:?}: {} bytes where it takes {}, {workgroups} \
                 workgroups)",
                args.len(),
                kernel.kernarg_bytes()
            )));
        }
        // (a diagnostic's ablation: a dispatch of a named program is not queued; test builds only)
        #[cfg(test)]
        if ABLATED.with(|ablated| {
            let name = format!("{kernel:?}");
            ablated.borrow().contains(&name)
        }) {
            return Ok(());
        }
        if workgroups
            .checked_mul(u32::from(kernel.threads()))
            .is_none()
        {
            return Err(invalid("a Whisper dispatch past the grid's width"));
        }
        // A full arena flushes first, which also orders a dispatch beside its predecessor; a
        // staged pass and a lane's pass are published whole or not at all
        if let Some(lane) = self.lane {
            if self.pending.len() == LANE_SLOTS {
                return Err(invalid(
                    "a chained pass past the dispatches one lane's arguments hold",
                ));
            }
            let slot = lane * LANE_SLOTS + self.pending.len();
            self.kernargs.write(slot * K::KERNARG_SLOT, args)?;
            self.pending
                .push((kernel, workgroups, slot, barrier, load, access));
            return Ok(());
        }
        if self.pending.len() == KERNARG_SLOTS {
            if self.staging {
                return Err(invalid(
                    "a staged pass past the dispatches one argument arena holds",
                ));
            }
            if self.wave.is_open() {
                // the wave is dropped with its marks: a group step's failure leaves nothing for the next
                self.discard();
                return Err(invalid(
                    "a tensor group's wave past the dispatches one argument arena holds",
                ));
            }
            self.flush()?;
        }
        let slot = self.pending.len();
        self.kernargs.write(slot * K::KERNARG_SLOT, args)?;
        self.pending
            .push((kernel, workgroups, slot, barrier, load, access));
        if let Some(stamps) = self.stamps.as_mut() {
            let name = stamps.named.take().unwrap_or_else(|| format!("{kernel:?}"));
            stamps.labels.push((name, workgroups));
        }
        // (a group wave is published whole: the profile times its dispatches only outside one)
        #[cfg(test)]
        if self.profile.is_some() && !self.wave.is_open() {
            let began = std::time::Instant::now();
            self.flush()?;
            let seconds = began.elapsed().as_secs_f64();
            if let Some(entry) = self.profile.as_mut() {
                let cell = entry.entry((kernel, workgroups)).or_insert((0, 0.0));
                cell.0 += 1;
                cell.1 += seconds;
            }
        }
        Ok(())
    }

    /// The dispatches every flush so far ran.
    #[cfg(test)]
    pub(crate) const fn dispatched(&self) -> u64 {
        self.dispatched
    }

    /// **Forgets every queued dispatch**: a word that failed part way through its chain leaves
    /// nothing for the next word's flush to run.
    pub(crate) fn discard(&mut self) {
        self.pending.clear();
        self.next_access = None;
        self.lane = None;
        self.wave.clear();
        self.slot_marks = (Vec::new(), Vec::new());
        if let Some(stamps) = self.stamps.as_mut() {
            stamps.labels.clear();
            stamps.named = None;
        }
    }

    /// **Names the next dispatch in the device stamps** (`--diagnostics gpu-stamps`): a product's encoding and shape
    /// where the program alone does not say which matrix it ran. Nothing where the stamps were not asked.
    pub(crate) fn name_next(&mut self, name: impl FnOnce() -> String) {
        if let Some(stamps) = self.stamps.as_mut() {
            stamps.named = Some(name());
        }
    }

    /// **Prints the device stamps' totals and the host's split of the flushes since the last report, and starts both
    /// again** (`--diagnostics gpu-stamps`): a profile of one phase. Nothing where the stamps were not asked.
    pub(crate) fn report_stamps(&mut self, phase: &str) {
        if let Some(stamps) = self.stamps.as_mut() {
            eprintln!("tenta gpu_stamps phase={phase}");
            stamps.stamps.report_and_clear();
            let clock = std::mem::take(&mut stamps.clock);
            eprintln!(
                "tenta host_split phase={phase} flushes={} dispatches={} build_ms={:.2} publish_ms={:.2} wait_ms={:.2}",
                clock.flushes,
                clock.dispatches,
                clock.build * 1e3,
                clock.publish * 1e3,
                clock.wait * 1e3
            );
            stamps.since = None;
        }
    }

    /// Submits every queued dispatch as one chain and waits for it.
    ///
    /// # Errors
    /// A packet the queue refuses, or a chain that faults or outlives [`DEADLINE`].
    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.refuse_grouped("an ordinary flush")?;
        self.flush_marked(&[], &[], DEADLINE)
    }

    /// The dispatches queued for the next flush.
    pub(crate) fn queued(&self) -> usize {
        self.pending.len()
    }

    /// **[`Self::flush`] of a tensor group's wave** (ADR-0049 amendment of 2026-12-06) as [`Self::mark_segment`]
    /// marked it: a barrier-AND on each gate signal before the dispatch it names (a segment's first, behind every
    /// peer's handoff of the exchange before it) and one lowering each handoff signal after the dispatch it names (a
    /// segment's last).
    ///
    /// The wave is closed whether it ran or not: a failed one is dropped ([`Self::discard`]).
    ///
    /// # Errors
    /// As [`Self::flush`].
    pub(crate) fn flush_group(&mut self) -> io::Result<()> {
        let wave = std::mem::take(&mut self.wave);
        let flushed = self.flush_marked(&wave.gates, &wave.handoffs, DEADLINE);
        if flushed.is_err() {
            self.discard();
        }
        flushed
    }

    /// [`Self::flush`] with a barrier-AND waiting on each `gates` signal before the dispatch it
    /// names and one lowering each `handoffs` signal after the dispatch it names (a staged pass,
    /// [`kv_stage::StagedPublish`](crate::kernels::schedule::kv_stage::StagedPublish)), waited
    /// for up to `wait`.
    fn flush_marked(
        &mut self,
        gates: &[(usize, u64)],
        handoffs: &[(usize, u64)],
        wait: Duration,
    ) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        // an ordinary flush reuses the arena from its first slot and the runner's own signal: nothing chained may
        // still be on the card, nor a lane's pass queued
        if self.lane.is_some() || self.lanes_in_flight() > 0 {
            self.discard();
            return Err(invalid(
                "an ordinary pass while a chained lane is open or on the card",
            ));
        }
        let pending = std::mem::take(&mut self.pending);
        // **the weights' slot marks** of the dispatches this chain runs join the caller's; a gate standing before a
        // dispatch not yet queued waits for the next chain, at its first position
        let (mut gates, mut handoffs) = (gates.to_vec(), handoffs.to_vec());
        let ran = pending.len();
        let (slot_gates, slot_handoffs) = std::mem::take(&mut self.slot_marks);
        for (at, signal) in slot_gates {
            if at < ran {
                gates.push((at, signal));
            } else {
                self.slot_marks.0.push((at - ran, signal));
            }
        }
        handoffs.extend(slot_handoffs);
        let (gates, handoffs) = (gates.as_slice(), handoffs.as_slice());
        let began = std::time::Instant::now();
        // diagnostic: a stamp before every dispatch and one behind the last, which then signals the chain's end
        let stamping = self
            .stamps
            .as_ref()
            .is_some_and(|stamps| stamps.stamps.room() > pending.len() + 1);
        let labels = self
            .stamps
            .as_mut()
            .map(|stamps| std::mem::take(&mut stamps.labels))
            .unwrap_or_default();
        self.signal.arm()?;
        let last = pending.len() - 1;
        let mut submitted = None;
        let mut fences = Fences::default();
        for (position, (kernel, workgroups, slot, barrier, _, access)) in pending.iter().enumerate()
        {
            let (kernel, workgroups, slot, barrier) = (*kernel, *workgroups, *slot, *barrier);
            let gated = gates.iter().any(|(at, _)| *at == position);
            for (_, signal) in gates.iter().filter(|(at, _)| *at == position) {
                let gate =
                    BarrierAndPacket::new(&[*signal], 0, FenceScope::System, FenceScope::None)
                        .map_err(|error| io::Error::other(format!("a staged gate: {error:?}")))?;
                self.queue.publish_barrier_deferred(gate)?;
            }
            if stamping {
                self.publish_stamp(0)?;
                if let (Some(stamps), Some((name, groups))) =
                    (self.stamps.as_mut(), labels.get(position))
                {
                    stamps.stamps.note(name.clone(), *groups);
                }
            }
            let ends = position == last && !stamping;
            let threads = kernel.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [workgroups * u32::from(threads), 1, 1],
                self.descriptors[kernel.index()],
                self.kernargs.va() + (slot * K::KERNARG_SLOT) as u64,
                if ends { self.signal.va() } else { 0 },
            )
            .map_err(|error| io::Error::other(format!("a Whisper packet: {error:?}")))?;
            // (what the tier read behind a gate is fresh to the dispatch after it)
            let handoff = |at: Option<usize>| {
                at.and_then(|at| pending.get(at))
                    .is_some_and(|entry| entry.0.handoff())
            };
            let around = (
                handoff(position.checked_sub(1)),
                handoff(Some(position)),
                handoff(Some(position + 1)),
            );
            let waits = barrier || gated || ends || around.0 || around.1;
            let acquire = fences.decide(position == 0 || gated || around.0, waits, access.as_ref());
            let release = if ends {
                FenceScope::System
            } else {
                FenceScope::Agent
            };
            let (acquire, release, _) =
                crate::kernels::group::handoff_fences(around, (acquire, release, waits));
            let mut packet = packet.with_fence_scopes(acquire, release);
            // the last packet signals the chain's end, so it always waits for every one before it;
            // a dispatch behind a gate waits for the gate
            if !waits {
                packet = packet.without_barrier();
            }
            packet.group_segment_size = kernel.group_segment();
            submitted = Some(self.queue.publish_deferred(packet)?);
            for (_, signal) in handoffs.iter().filter(|(at, _)| *at == position) {
                let handoff =
                    BarrierAndPacket::new(&[], *signal, FenceScope::None, FenceScope::System)
                        .map_err(|error| {
                            io::Error::other(format!("a staged handoff: {error:?}"))
                        })?;
                submitted = Some(self.queue.publish_barrier_deferred(handoff)?);
            }
        }
        if stamping {
            submitted = Some(self.publish_stamp(self.signal.va())?);
        }
        let Some(submitted) = submitted else {
            return Ok(());
        };
        self.skipped_acquires += fences.skipped();
        self.unconfirmed = true;
        self.queue.commit_deferred(submitted)?;
        let committed = std::time::Instant::now();
        self.queue.wait_completion(&self.signal, submitted, wait)?;
        self.unconfirmed = false;
        #[cfg(test)]
        {
            self.split.0 += (committed - began).as_secs_f64();
            self.split.1 += committed.elapsed().as_secs_f64();
        }
        self.dispatched += pending.len() as u64;
        if let Some(stamps) = self.stamps.as_mut() {
            let ended = std::time::Instant::now();
            if let Some(since) = stamps.since {
                stamps.clock.build += (began - since).as_secs_f64();
            }
            stamps.clock.publish += (committed - began).as_secs_f64();
            stamps.clock.wait += (ended - committed).as_secs_f64();
            stamps.clock.flushes += 1;
            stamps.clock.dispatches += pending.len() as u64;
            if stamping {
                stamps.stamps.harvest()?;
            }
            stamps.since = Some(std::time::Instant::now());
        }
        Ok(())
    }

    /// **Opens chained lane `lane` for the dispatches queued from now** (ABI 44 group 41): they take that lane's
    /// half of the argument arena and are published by [`Self::submit_lane`] behind whatever is on the card, whose
    /// signal the host need not have waited. Refused with dispatches queued, with the lane's pass still on the card,
    /// or under the device stamps (a diagnostic that waits every chain).
    ///
    /// # Errors
    /// A lane past [`CHAIN_LANES`], dispatches already queued, the lane on the card, the stamps, or a signal the
    /// queue cannot create.
    pub(crate) fn open_lane(&mut self, lane: usize) -> io::Result<()> {
        if lane >= CHAIN_LANES
            || !self.pending.is_empty()
            || self.lane.is_some()
            || self.wave.is_open()
            || !self.slot_marks.0.is_empty()
        {
            return Err(invalid(
                "a chained lane past the runner's, or opened over queued dispatches",
            ));
        }
        if self.stamps.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "the device stamps wait every chain",
            ));
        }
        while self.lanes.len() < CHAIN_LANES {
            self.lanes.push(Lane {
                signal: self.queue.create_signal()?,
                submitted: None,
            });
        }
        if self.lanes[lane].submitted.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "a chained lane whose pass is still on the card",
            ));
        }
        self.lane = Some(lane);
        Ok(())
    }

    /// **Publishes the open lane's dispatches behind what is on the card, and returns without waiting**: every
    /// packet as [`Self::flush`] publishes it (the first acquires at system scope and keeps its barrier, so it starts
    /// when the pass before it ended), the last signalling the lane's own signal. A tensor group's wave marked in the
    /// lane ([`Self::mark_segment`]) is published with it, its gates and handoffs where [`Self::flush_group`] places
    /// them, and closed.
    ///
    /// # Errors
    /// No lane open, nothing queued, or a packet the queue refuses (the queued dispatches are dropped).
    pub(crate) fn submit_lane(&mut self) -> io::Result<()> {
        let Some(lane) = self.lane.take() else {
            return Err(invalid("a chained submission with no lane open"));
        };
        let wave = std::mem::take(&mut self.wave);
        if self.pending.is_empty() {
            return Err(invalid("a chained submission of no dispatch"));
        }
        let pending = std::mem::take(&mut self.pending);
        let published = self.publish(&pending, lane, (&wave.gates, &wave.handoffs));
        let submitted = published?;
        self.lanes[lane].submitted = Some((submitted, pending.len() as u64));
        Ok(())
    }

    /// **Publishes `pending` on lane `lane`'s signal**: [`Self::flush_marked`]'s packets with its gates and handoffs
    /// (`marks`, a group wave's) and no stamps, committed and not waited; the queue's index of the last packet.
    fn publish(
        &mut self,
        pending: &[Pending<K>],
        lane: usize,
        (gates, handoffs): (&[Mark], &[Mark]),
    ) -> io::Result<u64> {
        self.lanes[lane].signal.arm()?;
        let signal = self.lanes[lane].signal.va();
        let last = pending.len() - 1;
        let mut submitted = 0;
        let mut fences = Fences::default();
        for (position, (kernel, workgroups, slot, barrier, _, access)) in pending.iter().enumerate()
        {
            let (kernel, workgroups, slot, barrier) = (*kernel, *workgroups, *slot, *barrier);
            let gated = gates.iter().any(|(at, _)| *at == position);
            for (_, gate) in gates.iter().filter(|(at, _)| *at == position) {
                let gate = BarrierAndPacket::new(&[*gate], 0, FenceScope::System, FenceScope::None)
                    .map_err(|error| io::Error::other(format!("a lane's gate: {error:?}")))?;
                self.queue.publish_barrier_deferred(gate)?;
            }
            let ends = position == last;
            let threads = kernel.threads();
            let packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [workgroups * u32::from(threads), 1, 1],
                self.descriptors[kernel.index()],
                self.kernargs.va() + (slot * K::KERNARG_SLOT) as u64,
                if ends { signal } else { 0 },
            )
            .map_err(|error| io::Error::other(format!("a chained packet: {error:?}")))?;
            // (what a peer wrote behind a gate or an in-kernel handoff is fresh to the dispatch after it)
            let handoff = |at: Option<usize>| {
                at.and_then(|at| pending.get(at))
                    .is_some_and(|entry| entry.0.handoff())
            };
            let around = (
                handoff(position.checked_sub(1)),
                handoff(Some(position)),
                handoff(Some(position + 1)),
            );
            let waits = barrier || position == 0 || ends || gated || around.0 || around.1;
            let acquire = fences.decide(position == 0 || gated || around.0, waits, access.as_ref());
            let release = if ends {
                FenceScope::System
            } else {
                FenceScope::Agent
            };
            let (acquire, release, _) =
                crate::kernels::group::handoff_fences(around, (acquire, release, waits));
            let mut packet = packet.with_fence_scopes(acquire, release);
            // the first packet waits for the pass before it, the last for every one before it, a gated one for its
            // gate, a handoff and the dispatch after it for what is before them
            if !waits {
                packet = packet.without_barrier();
            }
            packet.group_segment_size = kernel.group_segment();
            submitted = self.queue.publish_deferred(packet)?;
            for (_, handoff) in handoffs.iter().filter(|(at, _)| *at == position) {
                let handoff =
                    BarrierAndPacket::new(&[], *handoff, FenceScope::None, FenceScope::System)
                        .map_err(|error| {
                            io::Error::other(format!("a lane's handoff: {error:?}"))
                        })?;
                submitted = self.queue.publish_barrier_deferred(handoff)?;
            }
        }
        self.skipped_acquires += fences.skipped();
        self.queue.commit_deferred(submitted)?;
        Ok(submitted)
    }

    /// **Whether lane `lane`'s pass has completed**, without waiting; `true` with none on the card.
    ///
    /// # Errors
    /// A signal that cannot be read.
    pub(crate) fn lane_done(&self, lane: usize) -> io::Result<bool> {
        match self.lanes.get(lane) {
            Some(Lane {
                signal,
                submitted: Some(_),
            }) => Ok(signal.value()? == 0),
            _ => Ok(true),
        }
    }

    /// **Waits for lane `lane`'s pass** (the lanes are waited in the order they were submitted).
    ///
    /// # Errors
    /// No pass on the lane, or a pass that faults or outlives the deadline (the lane is free again either way).
    pub(crate) fn wait_lane(&mut self, lane: usize) -> io::Result<()> {
        let Some((submitted, dispatches)) = self
            .lanes
            .get_mut(lane)
            .and_then(|lane| lane.submitted.take())
        else {
            return Err(invalid("a wait on a chained lane with no pass on the card"));
        };
        self.queue
            .wait_completion(&self.lanes[lane].signal, submitted, DEADLINE)?;
        self.dispatched += dispatches;
        Ok(())
    }

    /// **The chained lanes whose pass is on the card.**
    pub(crate) fn lanes_in_flight(&self) -> usize {
        self.lanes
            .iter()
            .filter(|lane| lane.submitted.is_some())
            .count()
    }

    /// Publishes one stamp (`--diagnostics gpu-stamps`), signalling `completion` when not zero.
    fn publish_stamp(&mut self, completion: u64) -> io::Result<u64> {
        let Some(stamps) = self.stamps.as_mut() else {
            return Err(invalid("a stamp without the stamps"));
        };
        let at = stamps
            .stamps
            .take()
            .ok_or_else(|| invalid("a stamp past the stamps' room"))?;
        let threads = Program::Stamp.threads();
        let packet = KernelDispatchPacket::new(
            [threads, 1, 1],
            [u32::from(threads), 1, 1],
            stamps.descriptor,
            at,
            completion,
        )
        .map_err(|error| io::Error::other(format!("a stamp packet: {error:?}")))?
        .with_fence_scopes(
            FenceScope::Agent,
            if completion == 0 {
                FenceScope::Agent
            } else {
                FenceScope::System
            },
        );
        self.queue.publish_deferred(packet)
    }
}

impl<K: RunnerProgram> crate::kernels::schedule::kv_stage::StagedPublish for WhisperRunner<K> {
    fn staged_loads(&self) -> Vec<Option<usize>> {
        self.pending
            .iter()
            .map(|(_, _, _, _, load, _)| *load)
            .collect()
    }

    fn publish_staged(
        &mut self,
        marks: &crate::kernels::schedule::kv_stage::StageMarks,
        ready_at: &[u64],
        consumed_at: &[Option<u64>],
        wait: Duration,
    ) -> io::Result<()> {
        let gates: Vec<(usize, u64)> = marks
            .first
            .iter()
            .copied()
            .zip(ready_at.iter().copied())
            .collect();
        let handoffs: Vec<(usize, u64)> = marks
            .last
            .iter()
            .zip(consumed_at)
            .filter_map(|(at, signal)| signal.map(|signal| (*at, signal)))
            .collect();
        self.refuse_grouped("a staged pass")?;
        self.flush_marked(&gates, &handoffs, wait)
    }

    fn discard_staged(&mut self) {
        self.discard();
    }
}

/// The last byte offset `rows` rows of `stride` elements of `width` bytes reach, refused at or past
/// [`OFFSET_LIMIT`].
fn admit_extent(rows: u64, stride: u64, columns: u64, width: u64) -> io::Result<()> {
    let last = rows
        .checked_sub(1)
        .and_then(|r| r.checked_mul(stride))
        .and_then(|e| e.checked_add(columns))
        .and_then(|e| e.checked_mul(width))
        .ok_or_else(|| invalid("a Whisper extent overflows"))?;
    if last >= OFFSET_LIMIT {
        return Err(invalid("a Whisper extent past 32-bit offsets"));
    }
    Ok(())
}

/// How a product stores its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GemmStore {
    /// `f32`, row-major `C[m][n]`; with a residual, `C = R + value`.
    Single,
    /// Half precision, row-major.
    Half,
    /// Half precision, transposed: `C[n][m]` at `n · ldc + m`.
    HalfTransposed,
}

/// Which GELU a product's epilogue applies when it applies one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum GeluForm {
    /// `0.5 x (1 + erf(x / √2))` by Abramowitz and Stegun 7.1.28 (Whisper's).
    #[default]
    Erf,
    /// `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`, as `x / (1 + e^{−2u})` (the vision tower's,
    /// ADR-0065).
    Tanh,
}

/// **One product's arguments**: `C[m][n] = Σₖ W[n][k] · X[m][k]` (+ bias[n], GELU, + R[m][n]),
/// `batches` times at the given element strides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GemmArgs {
    pub w: u64,
    pub x: u64,
    pub c: u64,
    pub bias: u64,
    pub residual: u64,
    pub n: u32,
    pub m: u32,
    pub k: u32,
    pub ldw: u32,
    pub ldx: u32,
    pub ldc: u32,
    pub gelu: bool,
    /// The GELU `gelu` applies; the erf form unless set.
    pub gelu_form: GeluForm,
    pub store: GemmStore,
    pub batches: u32,
    pub batch_w: u32,
    pub batch_x: u32,
    pub batch_c: u32,
}

impl GemmArgs {
    /// **What the product reads and writes** ([`WhisperRunner::state_next`]): its weights, activations, bias and
    /// residual whole; its output whole.
    pub(crate) const fn reaches(&self) -> ([Reach; 4], [Reach; 1]) {
        (
            [
                Reach::Buffer(self.w),
                Reach::Buffer(self.x),
                Reach::Buffer(self.bias),
                Reach::Buffer(self.residual),
            ],
            [Reach::Buffer(self.c)],
        )
    }

    /// A single product of `n` weight rows by `m` activation rows over `k`, packed rows.
    pub(crate) const fn plain(w: u64, x: u64, c: u64, n: u32, m: u32, k: u32) -> Self {
        Self {
            w,
            x,
            c,
            bias: 0,
            residual: 0,
            n,
            m,
            k,
            ldw: k,
            ldx: k,
            ldc: n.next_multiple_of(8),
            gelu: false,
            gelu_form: GeluForm::Erf,
            store: GemmStore::Single,
            batches: 1,
            batch_w: 0,
            batch_x: 0,
            batch_c: 0,
        }
    }

    /// The weight and activation tiles a wave of `kernel` covers.
    const fn tiles(kernel: WhisperKernel) -> (u32, u32) {
        match kernel {
            WhisperKernel::Gemm4x1 => (4, 1),
            WhisperKernel::Gemm1x1s8 => (1, 1),
            _ => (4, 4),
        }
    }

    /// The argument block and the workgroups of `kernel` (one of the two products).
    ///
    /// # Errors
    /// A shape the program cannot take: a zero extent, `k` not a multiple of 16, a row stride
    /// below its row, an extent past 32-bit offsets, or another program.
    pub(crate) fn encode(&self, kernel: WhisperKernel) -> io::Result<(Vec<u8>, u32)> {
        if !matches!(
            kernel,
            WhisperKernel::Gemm4x4 | WhisperKernel::Gemm4x1 | WhisperKernel::Gemm1x1s8
        ) {
            return Err(invalid("a product's arguments for another program"));
        }
        if self.residual != 0 && self.store != GemmStore::Single {
            return Err(invalid("a Whisper product's residual on a half store"));
        }
        if self.n == 0
            || self.m == 0
            || self.k == 0
            || self.batches == 0
            || !self.k.is_multiple_of(16)
            || (kernel == WhisperKernel::Gemm1x1s8
                && !self.k.is_multiple_of(16 * WHISPER_GEMM_DECODE_STEPS))
            || self.ldw < self.k
        {
            return Err(invalid("a Whisper product of another shape"));
        }
        let (tw, tx) = Self::tiles(kernel);
        let tiles_n = self.n.div_ceil(16 * tw);
        let tiles_m = self.m.div_ceil(16 * tx);
        let tiles = tiles_n
            .checked_mul(tiles_m)
            .ok_or_else(|| invalid("a Whisper product of too many tiles"))?;
        let workgroups = tiles
            .checked_mul(self.batches)
            .ok_or_else(|| invalid("a Whisper product of too many tiles"))?;
        let b = u64::from(self.batches);
        let last_w = u64::from(self.batch_w) * (b - 1);
        let last_x = u64::from(self.batch_x) * (b - 1);
        let last_c = u64::from(self.batch_c) * (b - 1);
        admit_extent(1, 0, last_w + u64::from(self.n) * u64::from(self.ldw), 2)?;
        admit_extent(1, 0, last_x + u64::from(self.m) * u64::from(self.ldx), 2)?;
        let (c_rows, c_columns) = match self.store {
            GemmStore::HalfTransposed => (self.n.next_multiple_of(8), self.m),
            _ => (self.m, self.n.next_multiple_of(8)),
        };
        // An activation row may overlap the next (a convolution reads three input rows as one span
        // of `k`), so `ldx` is any stride; the extent check below bounds the last row it reaches.
        if self.ldc < c_columns {
            return Err(invalid("a Whisper product's output stride below its row"));
        }
        let c_width = if self.store == GemmStore::Single {
            4
        } else {
            2
        };
        admit_extent(
            1,
            0,
            last_c + u64::from(c_rows) * u64::from(self.ldc),
            c_width,
        )?;
        let gelu = match self.gelu_form {
            GeluForm::Erf => WHISPER_GEMM_GELU,
            GeluForm::Tanh => WHISPER_GEMM_GELU | WHISPER_GEMM_GELU_TANH,
        };
        let flags = (u32::from(self.gelu) * gelu)
            | match self.store {
                GemmStore::Single => 0,
                GemmStore::Half => WHISPER_GEMM_HALF,
                GemmStore::HalfTransposed => WHISPER_GEMM_HALF_TRANSPOSED,
            };
        let mut bytes = Vec::with_capacity(usize::from(kernel.kernarg_bytes()));
        for word in [self.w, self.x, self.c, self.bias, self.residual] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for word in [
            self.n,
            self.m,
            self.k,
            self.ldw,
            self.ldx,
            self.ldc,
            flags,
            tiles_n,
            tiles,
            self.batch_w,
            self.batch_x,
            self.batch_c,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.resize(usize::from(kernel.kernarg_bytes()), 0);
        Ok((bytes, workgroups))
    }
}

/// Refuses a row width the row programs do not hold: a multiple of 128 up to `128 · ROW_CHUNKS`.
fn admit_row(width: u32) -> io::Result<()> {
    if width == 0 || !width.is_multiple_of(128) || width > 128 * WHISPER_ROW_CHUNKS {
        return Err(invalid("a Whisper row of another width"));
    }
    Ok(())
}

/// **LayerNorm's arguments**: `rows` rows of `width` (`f32` in, half out).
pub(crate) fn layer_norm_args(
    x: u64,
    gain: u64,
    bias: u64,
    y: u64,
    width: u32,
    epsilon: f32,
) -> io::Result<Vec<u8>> {
    admit_row(width)?;
    let mut bytes = Vec::with_capacity(48);
    for word in [x, gain, bias, y] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&(1.0 / width as f32).to_le_bytes());
    bytes.extend_from_slice(&epsilon.to_le_bytes());
    bytes.resize(48, 0);
    Ok(bytes)
}

/// `log₂ e`, which the softmax and the attention fold into their scale.
const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// **The decoder attention's arguments.** `rows` and `heads` give `rows · heads` workgroups.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionArgs {
    pub q: u64,
    pub keys: u64,
    pub values: u64,
    pub seats: u64,
    pub lengths: u64,
    pub out: u64,
    pub heads: u32,
    pub d: u32,
    pub seat_stride: u32,
    pub scale: f32,
}

impl AttentionArgs {
    pub(crate) fn encode(&self) -> io::Result<Vec<u8>> {
        if self.heads == 0 || self.d != 64 * self.heads {
            return Err(invalid("a Whisper attention of another head width"));
        }
        let mut bytes = Vec::with_capacity(64);
        for word in [
            self.q,
            self.keys,
            self.values,
            self.seats,
            self.lengths,
            self.out,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for word in [self.heads, self.d, self.seat_stride] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&(self.scale * LOG2_E).to_le_bytes());
        Ok(bytes)
    }
}

/// **The encoder's flash attention's arguments** (S4): every head of `positions` queries over
/// `positions` keys. `q` and `k` hold `positions` rounded up to 32 rows, the padding finite; `vt`
/// is `d` rows of `padded` keys, zeros past the positions. Answers the block and the workgroups.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_args(
    q: u64,
    k: u64,
    vt: u64,
    out: u64,
    positions: u32,
    d: u32,
    padded: u32,
    heads: u32,
    scale: f32,
) -> io::Result<(Vec<u8>, u32)> {
    flash_block(64, q, k, vt, out, positions, d, padded, heads, scale)
}

/// **The vision tower's flash attention's arguments** (ADR-0065, [`WhisperKernel::FlashD80`]):
/// [`flash_args`] over heads padded to 80, `d` being `80 · heads`. The padded channels of `q` and
/// `k` hold zeros, so a score is the 72-wide head's; `scale` is the caller's (`1 / √72`). Any key
/// count the 32-bit offsets admit: the program holds no keys.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn flash_d80_args(
    q: u64,
    k: u64,
    vt: u64,
    out: u64,
    positions: u32,
    d: u32,
    padded: u32,
    heads: u32,
    scale: f32,
) -> io::Result<(Vec<u8>, u32)> {
    flash_block(
        WHISPER_FLASH_D80_HEAD_WIDTH,
        q,
        k,
        vt,
        out,
        positions,
        d,
        padded,
        heads,
        scale,
    )
}

/// The flash attention's block over heads of `head_width`.
#[allow(clippy::too_many_arguments)]
fn flash_block(
    head_width: u32,
    q: u64,
    k: u64,
    vt: u64,
    out: u64,
    positions: u32,
    d: u32,
    padded: u32,
    heads: u32,
    scale: f32,
) -> io::Result<(Vec<u8>, u32)> {
    if positions == 0
        || heads == 0
        || heads.checked_mul(head_width) != Some(d)
        || !padded.is_multiple_of(16)
        || padded < positions.next_multiple_of(16)
    {
        return Err(invalid("a Whisper flash attention of another shape"));
    }
    let groups = positions.div_ceil(16 * WHISPER_FLASH_QUERY_TILES);
    admit_extent(
        1,
        0,
        u64::from(groups * 16 * WHISPER_FLASH_QUERY_TILES) * u64::from(d),
        2,
    )?;
    admit_extent(1, 0, u64::from(d) * u64::from(padded), 2)?;
    let mut bytes = Vec::with_capacity(64);
    for word in [q, k, vt, out] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for word in [positions, d, padded, heads] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(&(scale * LOG2_E).to_le_bytes());
    bytes.extend_from_slice(&groups.to_le_bytes());
    bytes.resize(64, 0);
    let workgroups = groups
        .checked_mul(heads)
        .ok_or_else(|| invalid("a Whisper flash attention of too many heads"))?;
    Ok((bytes, workgroups))
}

/// **The vision tower's rotary's arguments** (ADR-0065, [`WhisperKernel::RotaryTable`]): `rows`
/// rows of `stride` half elements, `heads` heads of 80 at the start of each row, rotated in place by
/// `table`, a row of 36 `f32` cosines then 36 sines a row. Answers the block and the workgroups
/// (`rows · heads`).
///
/// # Errors
/// No row or head, heads past the row, an odd stride (a pair is one aligned dword) or an extent
/// past 32-bit offsets.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn rotary_table_args(
    x: u64,
    table: u64,
    rows: u32,
    heads: u32,
    stride: u32,
) -> io::Result<(Vec<u8>, u32)> {
    if rows == 0
        || heads == 0
        || !stride.is_multiple_of(2)
        || u64::from(heads) * u64::from(WHISPER_ROTARY_HEAD_WIDTH) > u64::from(stride)
    {
        return Err(invalid("a Whisper rotary of another shape"));
    }
    admit_extent(u64::from(rows), u64::from(stride), u64::from(stride), 2)?;
    admit_extent(
        u64::from(rows),
        u64::from(2 * WHISPER_ROTARY_PAIRS),
        u64::from(2 * WHISPER_ROTARY_PAIRS),
        4,
    )?;
    let workgroups = rows
        .checked_mul(heads)
        .ok_or_else(|| invalid("a Whisper rotary of too many heads"))?;
    let mut bytes = Vec::with_capacity(usize::from(WHISPER_ROTARY_KERNARG_BYTES));
    for word in [x, table] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for word in [rows, heads, stride] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.resize(usize::from(WHISPER_ROTARY_KERNARG_BYTES), 0);
    Ok((bytes, workgroups))
}

/// **The token gather's arguments.**
pub(crate) fn embed_args(
    embedding: u64,
    positions_table: u64,
    tokens: u64,
    positions: u64,
    x: u64,
    d: u32,
) -> io::Result<Vec<u8>> {
    admit_row(d)?;
    let mut bytes = Vec::with_capacity(48);
    for word in [embedding, positions_table, tokens, positions, x] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(&d.to_le_bytes());
    bytes.resize(48, 0);
    Ok(bytes)
}

/// **The key and value store's arguments.**
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_store_args(
    keys: u64,
    values: u64,
    cache_keys: u64,
    cache_values: u64,
    seats: u64,
    positions: u64,
    d: u32,
    seat_stride: u32,
) -> io::Result<Vec<u8>> {
    admit_row(d)?;
    let mut bytes = Vec::with_capacity(64);
    for word in [keys, values, cache_keys, cache_values, seats, positions] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.extend_from_slice(&d.to_le_bytes());
    bytes.extend_from_slice(&seat_stride.to_le_bytes());
    bytes.resize(64, 0);
    Ok(bytes)
}

/// `f32` to half precision bits, rounded to nearest even (the programs' `v_cvt_f16_f32`).
#[must_use]
pub(crate) fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half_exponent = (unbiased + 15) as u32;
        let mut half = (half_exponent << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | 0x0080_0000;
    let shift = (-14 - unbiased + 13) as u32;
    let mut half = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let middle = 1 << (shift - 1);
    if rest > middle || (rest == middle && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// Half precision bits to `f32`, exactly (the checks' reading of a half output, and the vision
/// tower's test that a weight is exact in half).
#[must_use]
pub(crate) fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2.0_f32.powi(-24),
        31 => {
            if mantissa == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

#[cfg(test)]
thread_local! {
    /// **The programs a diagnostic leaves out of every pass** (`gemma4_engine_device_tests`' ablation): a dispatch of a
    /// program named here, by its `Debug` name, is not queued. Its consumers read stale memory, so a run under it times
    /// the rest of the step and answers nothing.
    pub(crate) static ABLATED: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
mod group_wave_tests {
    use super::GroupWave;

    /// **A group wave's gates stand before each segment's first dispatch and its handoffs after its last**: three
    /// segments of 4, 2 and 3 dispatches, the first ungated, the last with no handoff, and a segment of no dispatch
    /// refused.
    ///
    /// **Mutation caught:** a gate at the segment's end or a handoff at its start (the peer's partial read before it
    /// lands, or a handoff raised before the copy ran), or a start not moved past the segment.
    #[test]
    fn a_group_waves_gates_open_each_segment_and_its_handoffs_close_it() {
        let mut wave = GroupWave::default();
        wave.mark(4, &[], &[0xa0]).expect("the first segment");
        wave.mark(6, &[0xb0, 0xb1], &[0xa1]).expect("the second");
        wave.mark(9, &[0xb2], &[]).expect("the last");
        assert_eq!(wave.gates, vec![(4, 0xb0), (4, 0xb1), (6, 0xb2)]);
        assert_eq!(wave.handoffs, vec![(3, 0xa0), (5, 0xa1)]);
        assert!(wave.mark(9, &[0xb3], &[0xa2]).is_err());
    }

    /// **An open wave refuses every other flush by name, and a discard forgets its marks** (the review of
    /// `c8ec1eddb`, High and Medium): a wave marked once refuses an ordinary flush; cleared, it refuses nothing and its
    /// next segment starts at the queue's first dispatch with no gate or handoff of the dropped wave.
    ///
    /// **Mutation caught:** `refuse` answering `Ok` with marks pending (the wave flushed ungated), or `clear` keeping
    /// the start or a mark (a stale gate placed in the next wave).
    #[test]
    fn an_open_wave_refuses_an_ordinary_flush_and_a_discard_clears_its_marks() {
        let mut wave = GroupWave::default();
        assert!(wave.refuse("an ordinary flush").is_ok());
        wave.mark(5, &[0xb0], &[0xa0]).expect("a segment");
        let error = wave.refuse("an ordinary flush").unwrap_err().to_string();
        assert!(error.contains("tensor group's wave"), "{error}");
        wave.clear();
        assert!(!wave.is_open());
        assert!(wave.refuse("an ordinary flush").is_ok());
        wave.mark(2, &[0xb1], &[])
            .expect("the next wave's first segment");
        assert_eq!(wave.gates, vec![(0, 0xb1)]);
        assert!(wave.handoffs.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block wider than its slot would run into the next dispatch's block in the arena.
    #[test]
    fn every_argument_block_fits_its_slot() {
        fn fits<K: RunnerProgram>() {
            for &kernel in K::all() {
                assert!(
                    usize::from(kernel.kernarg_bytes()) <= K::KERNARG_SLOT,
                    "{kernel:?}"
                );
            }
            assert_eq!(K::KERNARG_SLOT % 64, 0);
        }
        fits::<WhisperKernel>();
        fits::<GraphKernel>();
        fits::<PostNormKernel>();
        fits::<Gemma4Kernel>();
    }

    #[test]
    fn half_rounding_is_nearest_even_and_exact_back() {
        for value in [
            0.0_f32,
            1.0,
            -2.5,
            65504.0,
            1e-5,
            6.0e-8,
            0.333_333,
            1.0 + 1.0 / 2048.0,
        ] {
            let bits = half_bits(value);
            let back = half_value(bits);
            assert!(
                (back - value).abs() <= value.abs() * 1e-3 + 6e-8,
                "{value} {back}"
            );
        }
        // a tie rounds to even: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
        assert_eq!(half_bits(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(half_bits(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(half_bits(70000.0), 0x7c00);
    }

    #[test]
    fn a_product_refuses_what_its_program_cannot_take() {
        let plain = GemmArgs::plain(0x1000, 0x2000, 0x3000, 64, 16, 48);
        assert!(plain.encode(WhisperKernel::Gemm4x4).is_ok());
        let mut odd = plain;
        odd.k = 40;
        assert!(odd.encode(WhisperKernel::Gemm4x4).is_err());
        assert!(plain.encode(WhisperKernel::LayerNorm).is_err());
        let (bytes, groups) = GemmArgs::plain(1, 1, 1, 130, 33, 16)
            .encode(WhisperKernel::Gemm4x4)
            .expect("encodes");
        assert_eq!(bytes.len(), 96);
        // 130 columns are three tiles of 64, 33 rows one tile of 64
        assert_eq!(groups, 3);
        let (_, groups) = GemmArgs::plain(1, 1, 1, 130, 33, 16)
            .encode(WhisperKernel::Gemm4x1)
            .expect("encodes");
        assert_eq!(groups, 9);
    }

    /// The epilogue's flags word (offset `0x40`): the erf GELU alone by default, the tanh form beside
    /// it when asked, nothing without `gelu`.
    #[test]
    fn the_gelu_form_is_a_flag_beside_the_gelu() {
        let flags = |args: GemmArgs| {
            let (bytes, _) = args.encode(WhisperKernel::Gemm4x4).expect("encodes");
            u32::from_le_bytes(bytes[0x40..0x44].try_into().expect("four bytes"))
        };
        let mut args = GemmArgs::plain(1, 1, 1, 64, 16, 32);
        assert_eq!(args.gelu_form, GeluForm::Erf);
        assert_eq!(flags(args), 0);
        args.gelu_form = GeluForm::Tanh;
        assert_eq!(flags(args), 0);
        args.gelu = true;
        assert_eq!(flags(args), WHISPER_GEMM_GELU | WHISPER_GEMM_GELU_TANH);
        args.gelu_form = GeluForm::Erf;
        assert_eq!(flags(args), WHISPER_GEMM_GELU);
        args.store = GemmStore::Half;
        args.gelu_form = GeluForm::Tanh;
        assert_eq!(
            flags(args),
            WHISPER_GEMM_GELU | WHISPER_GEMM_GELU_TANH | WHISPER_GEMM_HALF
        );
    }

    /// **The flash attention over heads of 80** takes the vision tower's 16,384 positions of 16
    /// heads, and refuses a row that is not whole heads of 80 or an extent past 32-bit offsets.
    #[test]
    fn the_d80_flash_attention_admits_its_shapes() {
        let (bytes, groups) =
            flash_d80_args(1, 2, 3, 4, 16_384, 1280, 16_384, 16, 0.1).expect("encodes");
        assert_eq!(
            bytes.len(),
            usize::from(WhisperKernel::FlashD80.kernarg_bytes())
        );
        assert_eq!(groups, 16_384 / 32 * 16);
        assert_eq!(
            u32::from_le_bytes(bytes[0x24..0x28].try_into().expect("d")),
            1280
        );
        let (_, groups) = flash_d80_args(1, 2, 3, 4, 17, 1280, 32, 16, 0.1).expect("encodes");
        assert_eq!(groups, 16);
        // whole heads of 80, not of 64 or 72
        assert!(flash_d80_args(1, 2, 3, 4, 17, 1024, 32, 16, 0.1).is_err());
        assert!(flash_d80_args(1, 2, 3, 4, 17, 1152, 32, 16, 0.1).is_err());
        assert!(flash_args(1, 2, 3, 4, 17, 1280, 32, 16, 0.1).is_err());
        // padded keys short of the positions, and a plane past 32-bit offsets
        assert!(flash_d80_args(1, 2, 3, 4, 17, 1280, 16, 16, 0.1).is_err());
        assert!(flash_d80_args(1, 2, 3, 4, 2_000_000, 1280, 2_000_000, 16, 0.1).is_err());
    }

    /// **The rotary's block**: the pointers, then rows, heads and stride; `rows · heads`
    /// workgroups; refused without rows or heads, with heads past the row or an odd stride.
    #[test]
    fn the_rotary_admits_whole_heads_inside_an_even_row() {
        let (bytes, groups) = rotary_table_args(0x1000, 0x2000, 100, 16, 1280).expect("encodes");
        assert_eq!(
            bytes.len(),
            usize::from(WhisperKernel::RotaryTable.kernarg_bytes())
        );
        assert_eq!(groups, 1600);
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
        assert_eq!((word(0x10), word(0x14), word(0x18)), (100, 16, 1280));
        assert_eq!(
            u64::from_le_bytes(bytes[0x08..0x10].try_into().expect("table")),
            0x2000
        );
        assert!(rotary_table_args(1, 1, 3, 2, 250).is_ok());
        assert!(rotary_table_args(1, 1, 0, 16, 1280).is_err());
        assert!(rotary_table_args(1, 1, 100, 0, 1280).is_err());
        assert!(rotary_table_args(1, 1, 100, 17, 1280).is_err());
        assert!(rotary_table_args(1, 1, 100, 16, 1281).is_err());
        assert!(rotary_table_args(1, 1, 2_000_000, 16, 1280).is_err());
    }
}
