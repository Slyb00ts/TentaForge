// =============================================================================
// File: workers.rs
// Description: A rank's miss workers (ADR-0068 §6.2, gap G8): a leader thread pinned to the rank's first miss core and a pool of helpers pinned to the rest, which answer each armed turn of the rank's mailbox — admit the card's header and requests, compute each request's expert with tenta-w4a8 split over the group, write the result rows, the status, then lower the done signal — synchronously, while the card waits.
// Example: let workers = MissWorkers::start(mailbox, homes, cores.group(rank))?; workers.begin_step(48)?; ...; workers.finish_step(timeout)?
// =============================================================================

//! **The step's life.** The host arms the step's turns ([`MissWorkers::begin_step`]: every posted and
//! done signal raised, the leader woken) **before** it commits the card's submission, then commits,
//! then waits for the card. The leader walks the turns in order: it spins (`pause`) on the turn's
//! posted signal, answers the turn (below) and lowers its done signal, then takes the next. When the
//! last armed turn is answered it reports ([`MissWorkers::finish_step`]) and parks until the next
//! step; between steps nothing spins. A step the card did not finish (a fault, a refused word) is
//! ended by [`MissWorkers::cancel_step`], which lowers every done signal so no queue waits.
//!
//! **Answering a turn**, every check before any computation: the header names this turn and at most
//! the mailbox's requests; every request is admitted (`mailbox::admit_requests`: rows inside the
//! mailbox, results disjoint), names a layer and expert of the model, an expert this rank owns, and a
//! unit this rank homes in host memory. Each request is then computed: its activation rows copied
//! out of the mailbox into the worker's own `Q8B32` rows (the card's codes and scales as they are,
//! W4A8 §4), the gate-and-up product split by row groups over the group, the gated SiLU and the
//! intermediate `Q8B32` on the leader, the down product split the same way, each task writing its
//! own columns of the result rows. The split changes no bit: every row group of a product is the
//! definition's function of that group's weights and the row alone (`tenta-w4a8`). Then the status
//! (turn, code) with release ordering, then the done signal with release ordering: the result rows
//! are visible before the card can pass its barrier.
//!
//! **No allocation on the hot path**: every buffer a turn touches is cut when the workers start,
//! for the mailbox's capacity.

use super::homes::HomesLayout;
use super::mailbox::{
    MailboxGeometry, MissRequest, REQUEST_BYTES, STATUS_ABANDONED, STATUS_BAD_HEADER,
    STATUS_BAD_REQUEST, STATUS_COMPUTE, STATUS_NOT_HOMED, STATUS_OK, abandon_turns, admit_requests,
    arm_turns,
};
use crate::memory::SharedPages;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tenta_cpu_simd::Isa;
use tenta_cpu_simd::pool::{LoadSignal, PoolConfig, WorkerPool};
use tenta_cpu_simd::topology::{CacheDomain, CpuTopology};
use tenta_w4a8::layout::ROW_GROUP;
use tenta_w4a8::{Expert, QuantizedRows, gated_silu, product_groups};

/// Pins the calling thread to logical CPU `cpu`; whether the kernel accepted it (the card tests'
/// busy threads).
#[cfg(test)]
pub(crate) fn pin_to_cpu(cpu: usize) -> bool {
    pin_current_thread(cpu)
}

/// How long the leader waits for one turn's posted signal before it abandons the step: the card's
/// own completion wait (`DispatchRunner::submit`) gives a submission two minutes.
pub const TURN_DEADLINE: Duration = Duration::from_secs(120);

/// **What the workers read a mailbox through**: its geometry and a shared view of its pages.
pub trait MailboxPages: Send + Sync + 'static {
    fn geometry(&self) -> MailboxGeometry;
    fn view(&self) -> io::Result<SharedPages<'_>>;
}

/// **What the workers read units from**: the homes' layout and a homed unit's bytes.
pub trait UnitHomes: Send + Sync + 'static {
    fn layout(&self) -> HomesLayout;
    fn unit(&self, layer: usize, expert: usize) -> Option<&[u8]>;
}

impl MailboxPages for super::mailbox::MissMailbox {
    fn geometry(&self) -> MailboxGeometry {
        Self::geometry(self)
    }
    fn view(&self) -> io::Result<SharedPages<'_>> {
        self.shared()
    }
}

// SAFETY: the mailbox's pages are an anonymous mapping of this process; host threads reach them only
// through `SharedPages` (bounded copies and atomic words), and dropping the buffer parks its record
// with the card's retention owner under its own lock.
unsafe impl Send for super::mailbox::MissMailbox {}
unsafe impl Sync for super::mailbox::MissMailbox {}

impl UnitHomes for super::homes::HostHomes {
    fn layout(&self) -> HomesLayout {
        Self::layout(self)
    }
    fn unit(&self, layer: usize, expert: usize) -> Option<&[u8]> {
        Self::unit(self, layer, expert)
    }
}

/// **What one step's turns came to**, reported when the leader answered the last armed turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepReport {
    /// Turns answered (equal to the armed turns unless the step was abandoned).
    pub turns: u32,
    /// Requests computed and rows computed.
    pub requests: u32,
    pub rows: u32,
    /// The first turn whose status was not [`STATUS_OK`], and that status; `(u32::MAX, STATUS_OK)`
    /// when every turn was answered in full.
    pub failed_turn: u32,
    pub status: u32,
    /// Nanoseconds from seeing a turn's posted signal to lowering its done signal, summed over the
    /// turns, and the largest.
    pub answer_ns: u64,
    pub answer_ns_max: u64,
}

impl StepReport {
    /// Whether every armed turn was answered in full.
    #[must_use]
    pub const fn ok(&self) -> bool {
        self.status == STATUS_OK
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Idle,
    Step { turns: usize },
    Stop,
}

struct Control {
    command: Mutex<Command>,
    wake: Condvar,
    report: Mutex<Option<StepReport>>,
    reported: Condvar,
    cancel: AtomicBool,
    in_step: AtomicBool,
}

/// **One rank's miss workers.**
pub struct MissWorkers {
    control: Arc<Control>,
    mailbox: Arc<dyn MailboxPages>,
    leader: Option<std::thread::JoinHandle<()>>,
    cores: Vec<usize>,
    pinned: bool,
}

impl std::fmt::Debug for MissWorkers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MissWorkers")
            .field("cores", &self.cores)
            .field("pinned", &self.pinned)
            .finish_non_exhaustive()
    }
}

impl MissWorkers {
    /// Starts the workers of one rank on `cores` (the leader on the first, a helper on each other;
    /// empty: one unpinned leader and no helper), cutting every buffer a turn needs.
    ///
    /// # Errors
    ///
    /// Homes whose shape `tenta-w4a8` refuses, a mailbox whose width is not the homes' hidden width,
    /// or a leader thread that cannot be spawned.
    pub fn start(
        mailbox: Arc<dyn MailboxPages>,
        homes: Arc<dyn UnitHomes>,
        cores: &[usize],
    ) -> io::Result<Self> {
        let geometry = mailbox.geometry();
        geometry.admit()?;
        let layout = homes.layout();
        if layout.shape.hidden != geometry.hidden {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a mailbox whose rows are not the homes' expert width",
            ));
        }
        let participants = cores.len().clamp(1, super::cores::MAX_GROUP_CORES);
        let scratch = TurnScratch::new(geometry, layout, participants)?;
        let pool = (participants > 1).then(|| {
            let helpers: Vec<usize> = cores[1..participants].to_vec();
            WorkerPool::new(PoolConfig {
                workers: Some(helpers.len()),
                max_participants: participants,
                spin: Duration::from_micros(400),
                leased_spin: Duration::from_millis(2),
                pin_to_domains: true,
                load: LoadSignal::Ignore,
                topology: Some(CpuTopology::from_domains(
                    vec![CacheDomain {
                        physical_cores: helpers.len(),
                        cpus: helpers,
                    }],
                    true,
                )),
                ..PoolConfig::default()
            })
        });
        let control = Arc::new(Control {
            command: Mutex::new(Command::Idle),
            wake: Condvar::new(),
            report: Mutex::new(None),
            reported: Condvar::new(),
            cancel: AtomicBool::new(false),
            in_step: AtomicBool::new(false),
        });
        let leader_core = cores.first().copied();
        let pinned = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(AtomicBool::new(false));
        let thread = {
            let (control, mailbox, homes, pinned, ready) = (
                Arc::clone(&control),
                Arc::clone(&mailbox),
                Arc::clone(&homes),
                Arc::clone(&pinned),
                Arc::clone(&ready),
            );
            std::thread::Builder::new()
                .name("tenta-miss-leader".to_owned())
                .spawn(move || {
                    if let Some(core) = leader_core {
                        pinned.store(pin_current_thread(core), Ordering::Relaxed);
                    }
                    lead(
                        &control,
                        &*mailbox,
                        &*homes,
                        pool.as_ref(),
                        participants,
                        scratch,
                        &ready,
                    );
                })?
        };
        // **The workers are started once the leader pinned itself and admitted every homed unit**, so
        // the first step's first turn never waits for the admission (a fraction of a second for
        // thousands of units, at load only).
        while !ready.load(Ordering::Acquire) && !thread.is_finished() {
            std::thread::sleep(Duration::from_micros(200));
        }
        Ok(Self {
            control,
            mailbox,
            leader: Some(thread),
            cores: cores[..participants.min(cores.len())].to_vec(),
            pinned: pinned.load(Ordering::Relaxed),
        })
    }

    /// The cores the group runs on, the leader's first.
    #[must_use]
    pub fn cores(&self) -> &[usize] {
        &self.cores
    }

    /// Whether the leader's pin was accepted.
    #[must_use]
    pub const fn pinned(&self) -> bool {
        self.pinned
    }

    /// **Arms turns `0..turns` and wakes the leader**: called before the step's submission is
    /// committed.
    ///
    /// # Errors
    ///
    /// A step still in flight, or more turns than the mailbox holds.
    pub fn begin_step(&self, turns: usize) -> io::Result<()> {
        let mut command = self
            .control
            .command
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *command != Command::Idle || self.control.in_step.load(Ordering::Acquire) {
            return Err(io::Error::other("a miss step is already in flight"));
        }
        arm_turns(&self.mailbox.view()?, self.mailbox.geometry(), turns)?;
        *self
            .control
            .report
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.control.cancel.store(false, Ordering::Release);
        self.control.in_step.store(true, Ordering::Release);
        *command = Command::Step { turns };
        self.control.wake.notify_one();
        Ok(())
    }

    /// **Waits for the step's report**, at most `timeout`.
    ///
    /// # Errors
    ///
    /// No report within `timeout` (the step is left in flight; [`Self::cancel_step`] ends it).
    pub fn finish_step(&self, timeout: Duration) -> io::Result<StepReport> {
        let deadline = Instant::now() + timeout;
        let mut report = self
            .control
            .report
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(answer) = report.take() {
                return Ok(answer);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the miss workers did not answer the step's turns in time",
                ));
            }
            report = self
                .control
                .reported
                .wait_timeout(report, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// **Ends a step the card will not finish**: the leader stops waiting and lowers every done
    /// signal with [`STATUS_ABANDONED`], so no queue waits on a turn nobody answers; then the report.
    ///
    /// # Errors
    ///
    /// As [`Self::finish_step`].
    pub fn cancel_step(&self, timeout: Duration) -> io::Result<StepReport> {
        self.control.cancel.store(true, Ordering::Release);
        let _ = abandon_turns(&self.mailbox.view()?, self.mailbox.geometry());
        self.finish_step(timeout)
    }
}

impl Drop for MissWorkers {
    fn drop(&mut self) {
        self.control.cancel.store(true, Ordering::Release);
        if let Ok(view) = self.mailbox.view() {
            let _ = abandon_turns(&view, self.mailbox.geometry());
        }
        *self
            .control
            .command
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Command::Stop;
        self.control.wake.notify_one();
        if let Some(leader) = self.leader.take() {
            let _ = leader.join();
        }
    }
}

/// Pins the calling thread to logical CPU `cpu`; whether the kernel accepted it.
fn pin_current_thread(cpu: usize) -> bool {
    let mut mask = [0u64; 16];
    let Some(word) = mask.get_mut(cpu / 64) else {
        return false;
    };
    *word |= 1 << (cpu % 64);
    // pid 0 is the calling thread; the kernel only reads `size_of_val(&mask)` bytes of the mask.
    unsafe {
        crate::os_compat::libc_words::sched_setaffinity(
            0,
            std::mem::size_of_val(&mask),
            mask.as_ptr(),
        ) == 0
    }
}

/// **The buffers one rank's turns use**, cut once for the mailbox's capacity.
struct TurnScratch {
    isa: Isa,
    layout: HomesLayout,
    geometry: MailboxGeometry,
    requests: Vec<MissRequest>,
    codes: Vec<i8>,
    scales: Vec<f32>,
    x: QuantizedRows,
    gate_up: Vec<f32>,
    gated: Vec<f32>,
    a: QuantizedRows,
    /// Per task of a split: its gate-and-up columns and its down columns, every row.
    gate_up_parts: Vec<Mutex<Vec<f32>>>,
    down_parts: Vec<Mutex<Vec<f32>>>,
    tasks: usize,
}

impl TurnScratch {
    fn new(geometry: MailboxGeometry, layout: HomesLayout, tasks: usize) -> io::Result<Self> {
        let shape = layout.shape;
        let refuse = |error: tenta_w4a8::W4a8Error| {
            io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
        };
        let rows = geometry.rows;
        let inter = shape.intermediate;
        let gate_up_groups = (2 * inter).div_ceil(ROW_GROUP);
        let down_groups = shape.hidden.div_ceil(ROW_GROUP);
        let tasks = tasks.min(gate_up_groups).min(down_groups).max(1);
        let part = |groups: usize| vec![0.0f32; rows * groups.div_ceil(tasks) * ROW_GROUP];
        Ok(Self {
            isa: Isa::detect(),
            layout,
            geometry,
            requests: vec![MissRequest::default(); geometry.requests],
            codes: vec![0; shape.hidden],
            scales: vec![0.0; shape.hidden / 32],
            x: QuantizedRows::new(rows, shape.hidden).map_err(refuse)?,
            gate_up: vec![0.0; rows * 2 * inter],
            gated: vec![0.0; inter],
            a: QuantizedRows::new(rows, inter).map_err(refuse)?,
            gate_up_parts: (0..tasks)
                .map(|_| Mutex::new(part(gate_up_groups)))
                .collect(),
            down_parts: (0..tasks).map(|_| Mutex::new(part(down_groups))).collect(),
            tasks,
        })
    }
}

/// The leader's loop: park until a step, walk its turns, report, park again; stop when told.
fn lead(
    control: &Control,
    mailbox: &dyn MailboxPages,
    homes: &dyn UnitHomes,
    pool: Option<&WorkerPool>,
    participants: usize,
    mut scratch: TurnScratch,
    ready: &AtomicBool,
) {
    // **Every homed unit admitted once, here** (its planes' lengths and no E8M0 byte 255): a cold
    // unit's admission reads one line of every 272-byte tile, measured at about 49 us on one core —
    // as long as the product itself — so a turn never admits; it reads the admitted planes.
    let homed = AdmittedHomes::of(homes);
    let homes = &homed;
    ready.store(true, Ordering::Release);
    loop {
        let turns = {
            let mut command = control
                .command
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            loop {
                match *command {
                    Command::Stop => return,
                    Command::Step { turns } => {
                        *command = Command::Idle;
                        break turns;
                    }
                    Command::Idle => {
                        command = control
                            .wake
                            .wait(command)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                }
            }
        };
        let report = match (mailbox.view(), pool) {
            (Ok(view), Some(pool)) => {
                let mut lease = pool.lease(participants);
                run_step(
                    control,
                    &view,
                    homes,
                    &mut scratch,
                    turns,
                    &mut |tasks, body| {
                        lease.run(tasks, body);
                    },
                )
            }
            (Ok(view), None) => run_step(
                control,
                &view,
                homes,
                &mut scratch,
                turns,
                &mut |tasks, body| {
                    (0..tasks).for_each(body);
                },
            ),
            (Err(_), _) => StepReport {
                failed_turn: 0,
                status: STATUS_ABANDONED,
                ..StepReport::default()
            },
        };
        control.in_step.store(false, Ordering::Release);
        *control
            .report
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(report);
        control.reported.notify_all();
    }
}

/// **The homes' units, each admitted once** by `tenta-w4a8` (`Expert::from_unit`) when the workers
/// start: `layer * experts + expert` to its planes, `None` for a unit with no host home here or one
/// the product refused (its requests answer [`STATUS_NOT_HOMED`]).
struct AdmittedHomes<'a> {
    experts: Vec<Option<Expert<'a>>>,
    stride: usize,
}

impl<'a> AdmittedHomes<'a> {
    fn of(homes: &'a dyn UnitHomes) -> Self {
        let layout = homes.layout();
        let experts = (0..layout.layers * layout.experts)
            .map(|cell| {
                homes
                    .unit(cell / layout.experts, cell % layout.experts)
                    .and_then(|bytes| Expert::from_unit(bytes, layout.shape).ok())
            })
            .collect();
        Self {
            experts,
            stride: layout.experts,
        }
    }

    fn expert(&self, layer: usize, expert: usize) -> Option<Expert<'a>> {
        if expert >= self.stride {
            return None;
        }
        self.experts
            .get(layer * self.stride + expert)
            .copied()
            .flatten()
    }
}

/// How a split runs its tasks: the group's lease, or the leader alone.
type Splitter<'s> = dyn FnMut(usize, &(dyn Fn(usize) + Sync)) + 's;

/// Walks one step's turns.
fn run_step(
    control: &Control,
    view: &SharedPages<'_>,
    homes: &AdmittedHomes<'_>,
    scratch: &mut TurnScratch,
    turns: usize,
    split: &mut Splitter<'_>,
) -> StepReport {
    let geometry = scratch.geometry;
    let mut report = StepReport {
        failed_turn: u32::MAX,
        status: STATUS_OK,
        ..StepReport::default()
    };
    for turn in 0..turns {
        if !wait_posted(control, view, geometry.posted(turn) + 8) {
            let _ = abandon_turns(view, geometry);
            report.failed_turn = report.failed_turn.min(turn as u32);
            report.status = STATUS_ABANDONED;
            return report;
        }
        let seen = Instant::now();
        let (status, requests, rows) = answer_turn(view, homes, scratch, turn, split);
        // The rows, then the status, then the done signal, each released after the one before.
        let _ = view.store_u32(geometry.status(), turn as u32, Ordering::Relaxed);
        let _ = view.store_u32(geometry.status() + 4, status, Ordering::Release);
        let _ = view.store_u64(geometry.done(turn) + 8, 0, Ordering::Release);
        let took = u64::try_from(seen.elapsed().as_nanos()).unwrap_or(u64::MAX);
        report.turns += 1;
        report.requests += requests;
        report.rows += rows;
        report.answer_ns = report.answer_ns.saturating_add(took);
        report.answer_ns_max = report.answer_ns_max.max(took);
        if status != STATUS_OK && report.status == STATUS_OK {
            report.failed_turn = turn as u32;
            report.status = status;
        }
    }
    report
}

/// Spins on a posted signal's value until it falls to zero (acquired), the step is cancelled, or
/// the turn's deadline passes; whether it fell.
fn wait_posted(control: &Control, view: &SharedPages<'_>, value: usize) -> bool {
    let started = Instant::now();
    let mut spins = 0u32;
    loop {
        match view.load_u64(value, Ordering::Acquire) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
        if control.cancel.load(Ordering::Acquire) {
            return false;
        }
        spins = spins.wrapping_add(1);
        if spins.is_multiple_of(4096) && started.elapsed() > TURN_DEADLINE {
            return false;
        }
        std::hint::spin_loop();
    }
}

/// **Answers one turn**: admits it whole, then computes each request. The status, the requests and
/// the rows computed.
fn answer_turn(
    view: &SharedPages<'_>,
    homes: &AdmittedHomes<'_>,
    scratch: &mut TurnScratch,
    turn: usize,
    split: &mut Splitter<'_>,
) -> (u32, u32, u32) {
    let geometry = scratch.geometry;
    let layout = scratch.layout;
    let (Ok(named), Ok(count)) = (
        view.load_u32(geometry.header(), Ordering::Acquire),
        view.load_u32(geometry.header() + 4, Ordering::Acquire),
    ) else {
        return (STATUS_BAD_HEADER, 0, 0);
    };
    let count = count as usize;
    if named as usize != turn || count > geometry.requests {
        return (STATUS_BAD_HEADER, 0, 0);
    }
    let mut record = [0u8; REQUEST_BYTES];
    for (index, slot) in scratch.requests.iter_mut().enumerate().take(count) {
        if view
            .read(geometry.requests_at() + index * REQUEST_BYTES, &mut record)
            .is_err()
        {
            return (STATUS_BAD_REQUEST, 0, 0);
        }
        match MissRequest::decode(&record) {
            Some(request) => *slot = request,
            None => return (STATUS_BAD_REQUEST, 0, 0),
        }
    }
    if admit_requests(&scratch.requests[..count], geometry.rows).is_err() {
        return (STATUS_BAD_REQUEST, 0, 0);
    }
    for request in &scratch.requests[..count] {
        let (layer, expert) = (request.layer as usize, request.expert as usize);
        if layer >= layout.layers || expert >= layout.experts || !layout.owns(expert) {
            return (STATUS_BAD_REQUEST, 0, 0);
        }
        if homes.expert(layer, expert).is_none() {
            return (STATUS_NOT_HOMED, 0, 0);
        }
    }
    let mut rows = 0u32;
    for index in 0..count {
        let request = scratch.requests[index];
        if compute_request(view, homes, scratch, request, split).is_err() {
            return (STATUS_COMPUTE, index as u32, rows);
        }
        rows += request.rows;
    }
    (STATUS_OK, count as u32, rows)
}

/// **One request**: `y_e` of its rows into its result rows, the products split by row groups.
fn compute_request(
    view: &SharedPages<'_>,
    homes: &AdmittedHomes<'_>,
    scratch: &mut TurnScratch,
    request: MissRequest,
    split: &mut Splitter<'_>,
) -> io::Result<()> {
    let compute = |error: tenta_w4a8::W4a8Error| io::Error::other(error.to_string());
    let geometry = scratch.geometry;
    let shape = scratch.layout.shape;
    let rows = request.rows as usize;
    let expert = homes
        .expert(request.layer as usize, request.expert as usize)
        .ok_or_else(|| io::Error::other("a unit with no host home"))?;
    // The card's codes and scales, as they are, into the worker's own rows.
    for row in 0..rows {
        let at = geometry.activation_row(request.activation_row as usize + row);
        view.read_i8s(at, &mut scratch.codes)?;
        view.read_f32s(at + shape.hidden, &mut scratch.scales)?;
        scratch
            .x
            .set_codes(row, &scratch.codes, &scratch.scales)
            .map_err(compute)?;
    }
    let x = scratch.x.rows(0..rows).map_err(compute)?;
    let isa = scratch.isa;
    let tasks = scratch.tasks;
    let inter = shape.intermediate;
    let gate_up_groups = expert.gate_up().groups();
    let cut = |groups: usize, task: usize| groups * task / tasks..groups * (task + 1) / tasks;
    let failed = AtomicBool::new(false);
    {
        let parts = &scratch.gate_up_parts;
        let failed = &failed;
        split(tasks, &|task| {
            let groups = cut(gate_up_groups, task);
            let width = (groups.end * ROW_GROUP).min(2 * inter) - groups.start * ROW_GROUP;
            let mut out = parts[task].lock().unwrap_or_else(PoisonError::into_inner);
            if product_groups(isa, expert.gate_up(), &x, groups, &mut out[..rows * width]).is_err()
            {
                failed.store(true, Ordering::Relaxed);
            }
        });
    }
    if failed.load(Ordering::Relaxed) {
        return Err(io::Error::other(
            "the gate-and-up product refused its operands",
        ));
    }
    for (task, part) in scratch.gate_up_parts.iter().enumerate() {
        let groups = cut(gate_up_groups, task);
        let start = groups.start * ROW_GROUP;
        let width = (groups.end * ROW_GROUP).min(2 * inter) - start;
        let part = part.lock().unwrap_or_else(PoisonError::into_inner);
        for row in 0..rows {
            scratch.gate_up[row * 2 * inter + start..][..width]
                .copy_from_slice(&part[row * width..(row + 1) * width]);
        }
    }
    for row in 0..rows {
        let (g, u) = scratch.gate_up[row * 2 * inter..(row + 1) * 2 * inter].split_at(inter);
        gated_silu(isa, g, u, &mut scratch.gated).map_err(compute)?;
        scratch.a.quantize(row, &scratch.gated).map_err(compute)?;
    }
    let a = scratch.a.rows(0..rows).map_err(compute)?;
    let down_groups = expert.down().groups();
    let hidden = shape.hidden;
    let result = request.result_row as usize;
    {
        let parts = &scratch.down_parts;
        let failed = &failed;
        split(tasks, &|task| {
            let groups = cut(down_groups, task);
            let start = groups.start * ROW_GROUP;
            let width = (groups.end * ROW_GROUP).min(hidden) - start;
            let mut out = parts[task].lock().unwrap_or_else(PoisonError::into_inner);
            let out = &mut out[..rows * width];
            if product_groups(isa, expert.down(), &a, groups, out).is_err() {
                failed.store(true, Ordering::Relaxed);
                return;
            }
            for row in 0..rows {
                let at = geometry.result_row(result + row) + start * 4;
                if view
                    .write_f32s(at, &out[row * width..(row + 1) * width])
                    .is_err()
                {
                    failed.store(true, Ordering::Relaxed);
                }
            }
        });
    }
    if failed.load(Ordering::Relaxed) {
        return Err(io::Error::other("the down product refused its operands"));
    }
    Ok(())
}
