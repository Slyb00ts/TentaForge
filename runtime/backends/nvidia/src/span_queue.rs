// =============================================================================
// File: span_queue.rs
// Description: The host side of a span whose stages take their work from queues: a thread a stage that lives as long as
//              the span (none for a lone stage), a stage's walk over the prompt passes of its list, and the groups that a
//              decode round is cut into.
// Example: let queued = queues.push(0, move |stage| stage.run(&rows))?; queues.wait(queued)?;
// =============================================================================

//! **The order.** A stage runs its jobs in the order they were pushed, and a job waits only for jobs that were pushed
//! before it. So no order of pushes can stop the stages for good, and a pass meets every seat as the pass before left it.
//! A stage that has no job may do a step of its own at a time, and the next job goes in front of the step after it.
//! This module knows no card: what a job does is the engine's.
//!
//! **A lone stage has no thread.** Nobody runs beside it, so its jobs run where they are pushed. On the GB10 a thread that
//! waits 25 ms for its next round takes 0.4 ms to wake, and the card has nothing to do until then.

use crate::engine::EngineError;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Job<S> = Box<dyn FnOnce(&mut S) -> Result<(), EngineError> + Send>;

/// What a stage did while it had no job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Idle {
    /// A step. There may be another.
    Moved,
    /// Its next step waits for another stage.
    Waits,
    /// It has nothing to do before its next job.
    Rests,
}

/// How long a stage whose next step waits for another stage listens for a job before it looks again.
const LOOK_AGAIN: Duration = Duration::from_micros(200);

/// A job of a stage's queue, to wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Queued {
    stage: usize,
    number: u64,
}

struct State {
    /// The jobs that each stage has ended.
    ended: Vec<u64>,
    /// The first failure of any stage. It ends every wait, and no job runs behind it.
    fault: Option<EngineError>,
}

/// What the stages' threads tell the span.
struct Progress {
    state: Mutex<State>,
    moved: Condvar,
    /// Ends the waits that a job may stand in on another stage.
    on_fault: Box<dyn Fn() + Send + Sync>,
}

impl Progress {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn fault(&self) -> Option<EngineError> {
        self.lock().fault.clone()
    }

    fn fail(&self, error: EngineError) {
        self.lock().fault.get_or_insert(error);
        (self.on_fault)();
        self.moved.notify_all();
    }

    fn end(&self, stage: usize) {
        self.lock().ended[stage] += 1;
        self.moved.notify_all();
    }
}

/// Fails the span when a job unwinds.
struct Unwinding<'a>(&'a Progress);

impl Drop for Unwinding<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail("a span stage's thread panicked".into());
        }
    }
}

/// Where the jobs of a stage run.
enum Runs<S> {
    /// On the stage's thread, which listens here.
    There(mpsc::Sender<Job<S>>),
    /// On the thread that pushes them.
    Here(S),
}

struct Queue<S> {
    /// Where the jobs go, and how many went there.
    jobs: Mutex<Option<(Runs<S>, u64)>>,
    thread: Option<JoinHandle<()>>,
}

impl<S> Queue<S> {
    fn jobs(&self) -> MutexGuard<'_, Option<(Runs<S>, u64)>> {
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Run a job of stage `index`, unless the span has failed.
fn run<S>(job: Job<S>, stage: &mut S, index: usize, progress: &Progress) {
    if progress.fault().is_none()
        && let Err(error) = job(stage)
    {
        progress.fail(error);
    }
    progress.end(index);
}

/// The next job of a stage, which does what `idle` finds until one comes. `None` once the span closed the queue.
fn next_job<S>(
    queue: &mpsc::Receiver<Job<S>>,
    stage: &mut S,
    idle: &impl Fn(&mut S) -> Result<Idle, EngineError>,
    progress: &Progress,
) -> Option<Job<S>> {
    use mpsc::{RecvTimeoutError, TryRecvError};
    loop {
        match queue.try_recv() {
            Ok(job) => return Some(job),
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) if progress.fault().is_some() => return queue.recv().ok(),
            Err(TryRecvError::Empty) => {}
        }
        match idle(stage) {
            Ok(Idle::Moved) => {}
            Ok(Idle::Waits) => match queue.recv_timeout(LOOK_AGAIN) {
                Ok(job) => return Some(job),
                Err(RecvTimeoutError::Disconnected) => return None,
                Err(RecvTimeoutError::Timeout) => {}
            },
            Ok(Idle::Rests) => return queue.recv().ok(),
            Err(error) => progress.fail(error),
        }
    }
}

/// The stages of a span, each on a thread of its own behind a queue. A lone stage runs its jobs on the thread that pushes
/// them.
pub(crate) struct StageQueues<S> {
    queues: Vec<Queue<S>>,
    progress: Arc<Progress>,
}

impl<S: Send + 'static> StageQueues<S> {
    /// Start a thread for each of `stages`, unless there is one alone. A stage without a job does what `idle` finds, a step at
    /// a time; a lone stage has no such turn. `on_fault` runs once a job or a step failed, on the thread that ran it.
    ///
    /// # Errors
    /// A thread that the system does not start.
    pub(crate) fn new(
        stages: Vec<S>,
        idle: impl Fn(&mut S) -> Result<Idle, EngineError> + Clone + Send + 'static,
        on_fault: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self, EngineError> {
        let progress = Arc::new(Progress {
            state: Mutex::new(State {
                ended: vec![0; stages.len()],
                fault: None,
            }),
            moved: Condvar::new(),
            on_fault: Box::new(on_fault),
        });
        let mut own = Self {
            queues: Vec::new(),
            progress,
        };
        let alone = stages.len() == 1;
        for (index, mut stage) in stages.into_iter().enumerate() {
            if alone {
                own.queues.push(Queue {
                    jobs: Mutex::new(Some((Runs::Here(stage), 0))),
                    thread: None,
                });
                break;
            }
            let (jobs, queue) = mpsc::channel::<Job<S>>();
            let (progress, idle) = (Arc::clone(&own.progress), idle.clone());
            let thread = std::thread::Builder::new()
                .name(format!("span-stage-{index}"))
                .spawn(move || {
                    let _unwinding = Unwinding(&progress);
                    while let Some(job) = next_job(&queue, &mut stage, &idle, &progress) {
                        run(job, &mut stage, index, &progress);
                    }
                })
                .map_err(|e| EngineError(format!("a span stage's thread did not start: {e}")))?;
            own.queues.push(Queue {
                jobs: Mutex::new(Some((Runs::There(jobs), 0))),
                thread: Some(thread),
            });
        }
        Ok(own)
    }

    pub(crate) fn len(&self) -> usize {
        self.queues.len()
    }

    /// Queue a job of one stage. That of a lone stage has run when this returns, and its failure is the span's, as any job's.
    ///
    /// # Errors
    /// The failure of an earlier job, or a stage that is not there.
    pub(crate) fn push(
        &self,
        stage: usize,
        job: impl FnOnce(&mut S) -> Result<(), EngineError> + Send + 'static,
    ) -> Result<Queued, EngineError> {
        self.standing()?;
        let queue = self.queues.get(stage).ok_or("no such span stage")?;
        let mut jobs = queue.jobs();
        let (runs, pushed) = jobs.as_mut().ok_or("a closed span stage")?;
        match runs {
            Runs::There(jobs) => {
                let gone = |_| EngineError::from("a span stage's thread is gone");
                jobs.send(Box::new(job)).map_err(gone)?;
            }
            Runs::Here(own) => {
                let _unwinding = Unwinding(&self.progress);
                run(Box::new(job), own, stage, &self.progress);
            }
        }
        *pushed += 1;
        let number = *pushed;
        Ok(Queued { stage, number })
    }

    /// Queue the same job on every stage, first to last.
    ///
    /// # Errors
    /// As [`Self::push`].
    pub(crate) fn push_all<J>(&self, job: J) -> Result<Vec<Queued>, EngineError>
    where
        J: Fn(&mut S) -> Result<(), EngineError> + Clone + Send + 'static,
    {
        let stages = 0..self.len();
        stages.map(|stage| self.push(stage, job.clone())).collect()
    }

    /// What every stage answers behind the jobs that it has, first to last.
    ///
    /// # Errors
    /// As [`Self::push`], or the failure of a stage.
    pub(crate) fn ask<T, J>(&self, job: J) -> Result<Vec<T>, EngineError>
    where
        T: Send + 'static,
        J: Fn(&mut S) -> Result<T, EngineError> + Clone + Send + 'static,
    {
        let mut answers = Vec::with_capacity(self.len());
        for stage in 0..self.len() {
            let (tell, answer) = mpsc::channel();
            let job = job.clone();
            self.push(stage, move |stage| {
                // nobody listens where another stage failed
                let _ = tell.send(job(stage)?);
                Ok(())
            })?;
            answers.push(answer);
        }
        let heard = |answer: mpsc::Receiver<T>| {
            answer.recv().map_err(|_| {
                let gone = || EngineError::from("a span stage's thread is gone");
                self.progress.fault().unwrap_or_else(gone)
            })
        };
        answers.into_iter().map(heard).collect()
    }

    /// The failure that ended the span, if any.
    ///
    /// # Errors
    /// That failure.
    pub(crate) fn standing(&self) -> Result<(), EngineError> {
        self.progress.fault().map_or(Ok(()), Err)
    }

    /// End the span as a job that fails does.
    #[cfg(test)]
    pub(crate) fn fail(&self, error: EngineError) {
        self.progress.fail(error);
    }

    /// Whether every one of `jobs` has ended.
    ///
    /// # Errors
    /// The first failure of any stage.
    pub(crate) fn ended(&self, jobs: &[Queued]) -> Result<bool, EngineError> {
        self.standing()?;
        let state = self.progress.lock();
        Ok(jobs.iter().all(|job| state.ended[job.stage] >= job.number))
    }

    /// Wait until every one of `jobs` has ended.
    ///
    /// # Errors
    /// The first failure of any stage.
    pub(crate) fn wait(&self, jobs: &[Queued]) -> Result<(), EngineError> {
        let mut state = self.progress.lock();
        loop {
            if let Some(fault) = &state.fault {
                return Err(fault.clone());
            }
            if jobs.iter().all(|job| state.ended[job.stage] >= job.number) {
                return Ok(());
            }
            let moved = &self.progress.moved;
            state = moved.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl<S> Drop for StageQueues<S> {
    /// The jobs that were pushed run to their end, unless one failed.
    fn drop(&mut self) {
        for queue in &mut self.queues {
            *queue.jobs() = None;
        }
        for queue in &mut self.queues {
            if let Some(thread) = queue.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

/// What a stage does with a prompt pass.
pub(crate) trait PassRoad<P> {
    /// Whether pass `number` may begin: the stage before has handed it on, and the next stage has room for it. It waits for
    /// both where `waits`.
    fn ready(&mut self, number: usize, waits: bool) -> Result<bool, EngineError>;
    /// Whether a pass that begins now has a step behind it before `until`.
    fn fits(&mut self, pass: &P, until: Instant) -> bool;
    fn begin(&mut self, number: usize, pass: &P) -> Result<(), EngineError>;
    /// Go on in the pass that began last. `false` where it stopped at `until` before its end.
    fn go_on(&mut self, pass: &P, until: Option<Instant>) -> Result<bool, EngineError>;
    fn end(&mut self, number: usize, pass: &P) -> Result<(), EngineError>;
    /// Leave a pass out that was given up. The other stages count it as theirs.
    fn skip(&mut self, number: usize);
}

/// **The prompt passes that a stage has still to end.** Every stage has the same passes in the same order, and each walks
/// them at its own pace: a walk may stop inside a pass, and the next one goes on there. Between two walks the stage runs
/// what else its queue holds. The passes are numbered over the life of the span.
pub(crate) struct Passes<P> {
    /// The number of the first pass that has not ended.
    first: usize,
    /// `None` for a pass that was given up.
    waiting: VecDeque<Option<P>>,
    begun: bool,
}

impl<P> Default for Passes<P> {
    fn default() -> Self {
        Self {
            first: 0,
            waiting: VecDeque::new(),
            begun: false,
        }
    }
}

impl<P> Passes<P> {
    pub(crate) fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    pub(crate) fn add(&mut self, passes: impl IntoIterator<Item = P>) {
        self.waiting.extend(passes.into_iter().map(Some));
    }

    /// Whether the stage has begun pass `number`.
    pub(crate) fn began(&self, number: usize) -> bool {
        self.first > number || (self.first == number && self.begun)
    }

    /// Pass `number`, unless it has ended.
    pub(crate) fn pass(&mut self, number: usize) -> Option<&mut P> {
        let index = number.checked_sub(self.first)?;
        self.waiting.get_mut(index)?.as_mut()
    }

    /// Take those of `passes` that have not ended out of the list, and whether the first of them had begun. Their numbers are
    /// left out as those of passes that were given up.
    pub(crate) fn take(&mut self, passes: &Range<usize>) -> (Vec<P>, bool) {
        let begun = self.begun && passes.contains(&self.first);
        let first = self.first;
        let own = self.waiting.iter_mut().enumerate();
        let own = own.filter(|(index, _)| passes.contains(&(first + index)));
        let taken = own.filter_map(|(_, pass)| pass.take()).collect();
        self.begun &= !begun;
        (taken, begun)
    }

    /// Give up those of `passes` that have not ended.
    pub(crate) fn give_up(&mut self, passes: &Range<usize>) {
        for (index, pass) in self.waiting.iter_mut().enumerate() {
            if passes.contains(&(self.first + index)) {
                *pass = None;
                self.begun &= index > 0;
            }
        }
    }

    /// Run the passes in their order, up to `until` where it is given and else to the last. A walk takes one step at least
    /// where a pass is ready, however late it is, and answers whether it did. It begins no further pass that has no time for
    /// a step. One with an end does not wait for another stage.
    pub(crate) fn walk(
        &mut self,
        road: &mut impl PassRoad<P>,
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let mut moved = false;
        while let Some(pass) = self.waiting.front() {
            let number = self.first;
            match pass {
                None => road.skip(number),
                Some(pass) => {
                    if !self.begun {
                        let late = until.is_some_and(|until| !road.fits(pass, until));
                        if (moved && late) || !road.ready(number, until.is_none())? {
                            return Ok(moved);
                        }
                        road.begin(number, pass)?;
                        self.begun = true;
                    }
                    moved = true;
                    if !road.go_on(pass, until)? {
                        return Ok(moved);
                    }
                    road.end(number, pass)?;
                }
            }
            self.begun = false;
            self.waiting.pop_front();
            self.first += 1;
        }
        Ok(moved)
    }
}

/// The rounds that a cut is judged by. The middle one counts, so a round that waited for the host does not.
const JUDGED: usize = 5;
/// The rounds that a cut on trial may run in. It is given up when fewer than [`JUDGED`] of them could be timed: those beside
/// a prompt are not.
const TRIED: usize = 30;
/// The rounds of its rows from one turn of trials to the next: the first of these behind a turn that changed the cut, twice
/// as many behind each that did not, up to the second.
const RESTS: (usize, usize) = (512, 2_048);
/// The rounds of which more than half must take [`SLOW`] times what they took beside the last trial before the cut in place
/// is tried against the others out of turn. A disturbance is mostly shorter.
const WATCHED: usize = 129;
const SLOW: f32 = 1.05;
/// The part of the other's time that a cut must stay under to take its place.
const BETTER: f32 = 0.99;

/// What a round takes beside its passes, in milliseconds: for each pass of its slowest stage, and for each stage that a group
/// crosses. With them the load's times put the 17 cuts seen on three RTX 3090s, of 3 to 32 rows, in the order that they were
/// seen in; without them 7, 15, 16, 31 and 32 rows started in a cut that took 3 to 12 % longer
/// (`evidence/TF-P02-142/nvidia-round-cuts-20261224.md`).
const BETWEEN: f32 = 0.85;
const CROSSING: f32 = 0.4;

/// A cut that runs for a few rounds, to be compared with the one in place.
struct Trial {
    count: usize,
    /// The middle round of the cut in place right before the trial.
    before: f32,
    /// Its own middle round, once it has run. The cut in place runs again then.
    took: Option<f32>,
    /// The rounds that it may still run in.
    left: usize,
}

/// The cuts of one row count.
struct Cuts {
    /// The groups of the cut in place.
    count: usize,
    trial: Option<Trial>,
    /// The cuts still to be tried in this turn, the most promising last.
    others: Vec<usize>,
    /// The last rounds of the cut that runs.
    took: VecDeque<f32>,
    /// What the cut in place took beside the last trial, `None` before the first.
    level: Option<f32>,
    /// The rounds of these rows since the last turn of trials, and how many there must be before the next.
    rested: usize,
    rest: usize,
}

impl Cuts {
    /// `count` groups are in place.
    fn new(count: usize) -> Self {
        Self {
            count,
            trial: None,
            others: Vec::new(),
            took: VecDeque::new(),
            level: None,
            rested: 0,
            rest: RESTS.1,
        }
    }

    /// The middle one of the last rounds, once there are enough.
    fn middle(&self) -> Option<f32> {
        let enough = self.took.len().checked_sub(JUDGED)?;
        let mut last: Vec<_> = self.took.range(enough..).copied().collect();
        last.sort_unstable_by(f32::total_cmp);
        last.get(JUDGED / 2).copied()
    }

    /// Whether a turn of trials is due: the first at once, the next when the rows have rested, or when the cut in place takes
    /// longer than beside the last trial.
    fn is_due(&self) -> bool {
        self.rested >= self.rest
            || self.level.is_none_or(|level| {
                let slow = self.took.iter().filter(|&&took| took > level * SLOW);
                slow.count() > WATCHED / 2
            })
    }

    /// The groups of the next round. `promising` answers the cuts whose passes alone take less than a time, the best last.
    fn choose(&mut self, promising: impl Fn(f32) -> Vec<usize>) -> usize {
        if let Some(trial) = &mut self.trial {
            if trial.took.is_some() {
                return self.count;
            }
            if trial.left > 0 {
                trial.left -= 1;
                return trial.count;
            }
            self.trial = None;
            self.took.clear();
            self.others.clear();
            (self.rested, self.rest) = (0, RESTS.0);
        }
        let Some(before) = self.middle() else {
            return self.count;
        };
        if self.others.is_empty() && self.is_due() {
            self.others = promising(before);
            self.others.retain(|&count| count != self.count);
            if self.others.is_empty() {
                self.keep(before);
            }
        }
        let Some(count) = self.others.pop() else {
            return self.count;
        };
        self.took.clear();
        self.trial = Some(Trial {
            count,
            before,
            took: None,
            left: TRIED - 1,
        });
        count
    }

    /// The cut in place stays there. It took `level` beside the one that was tried.
    fn keep(&mut self, level: f32) {
        self.trial = None;
        self.level = Some(level);
        if self.others.is_empty() {
            self.rested = 0;
            self.rest = (self.rest * 2).min(RESTS.1);
        }
    }

    /// A round in `count` groups took `took` milliseconds.
    fn told(&mut self, count: usize, took: f32) {
        self.rested += 1;
        let tried = self.trial.as_ref().filter(|trial| trial.took.is_none());
        if count != tried.map_or(self.count, |trial| trial.count) {
            return;
        }
        if self.took.len() == WATCHED {
            self.took.pop_front();
        }
        self.took.push_back(took);
        let middle = self.middle();
        let Some(trial) = &mut self.trial else {
            return;
        };
        match (trial.took, middle) {
            (None, _) => {
                let before = trial.before;
                let late = self.took.iter().filter(|&&took| took >= before * BETTER);
                if late.count() > JUDGED / 2 {
                    self.took.clear();
                    self.keep(before);
                } else if middle.is_some() {
                    trial.took = middle;
                    self.took.clear();
                }
            }
            (Some(tried), Some(after)) if tried < after * BETTER => {
                *self = Self {
                    level: Some(tried),
                    rest: RESTS.0,
                    ..Self::new(trial.count)
                };
            }
            (Some(_), Some(after)) => self.keep(after),
            (Some(_), None) => {}
        }
    }
}

/// **What rounds took while the span served**, each queued behind another of as many rows in as many groups, by the clock of
/// the last card, and the cut that each row count runs in. The pass times of the load say nothing of what lies between two
/// passes, so they choose no more than the first cut. From then on **a cut loses its place only to one that was faster beside
/// it**: the other runs for a few rounds, then the one in place again, and the other must have been faster than the rounds
/// before it and those behind it. So no time from before a disturbance, and none from shorter texts, is compared with one of
/// now. A turn of trials comes with the first rounds of a row count, then every 2,048 rounds and when the cut in place has
/// become slow: 0.1 % of the time of eight rows, 0.2 % of that of 32
/// (`evidence/TF-P02-142/nvidia-round-cut-trials-20261225.md`).
#[derive(Default)]
pub(crate) struct RoundTimes {
    /// By the rows of the round.
    cuts: BTreeMap<usize, Cuts>,
}

impl RoundTimes {
    /// A round of `rows` rows in `count` groups ended `took` milliseconds behind one like it.
    pub(crate) fn told(&mut self, rows: usize, count: usize, took: f32) {
        if let Some(cuts) = self.cuts.get_mut(&rows) {
            cuts.told(count, took);
        }
    }
}

/// **What a decode pass of each row count takes on each stage**, in milliseconds, timed when the span was loaded. No row's
/// bits depend on the cut of a round, so the cut follows the times, and [`RoundTimes`] after the first round.
#[derive(Default)]
pub(crate) struct PassTimes {
    /// For each stage, by the rows less one. Empty where nothing was timed.
    stages: Vec<Vec<f32>>,
}

impl PassTimes {
    /// From the times of the row counts `rows` on each stage, in ascending order from one row on. What lies between two of
    /// them is taken for a straight line.
    pub(crate) fn of(rows: &[usize], stages: &[Vec<f32>]) -> Self {
        let line = |times: &Vec<f32>| {
            let mut line = times.first().copied().into_iter().collect::<Vec<_>>();
            for (rows, times) in rows.windows(2).zip(times.windows(2)) {
                let step = (times[1] - times[0]) / (rows[1] - rows[0]) as f32;
                line.extend((1..=rows[1] - rows[0]).map(|row| times[0] + step * row as f32));
            }
            line
        };
        Self {
            stages: stages.iter().map(line).collect(),
        }
    }

    /// How long a group of `rows` rows takes to cross the stages before `stage`. Nothing, where nothing was timed.
    pub(crate) fn ahead(&self, stage: usize, rows: usize) -> Duration {
        let before = self.stages.iter().take(stage);
        let times = before.filter_map(|times| times.get(rows.checked_sub(1)?));
        Duration::from_secs_f32(times.sum::<f32>() / 1e3)
    }

    /// How long a round of `rows` rows in `count` groups takes. One that stands alone has crossed every stage with its last
    /// group. With the next round queued behind it, it takes as long as its slowest stage works, or as a group needs to
    /// come round, whichever is longer. `gaps` adds what lies between the passes to that.
    fn round(&self, rows: usize, count: usize, chained: bool, gaps: bool) -> Option<f32> {
        let (size, larger) = (rows / count, rows % count);
        let widest = size + usize::from(larger > 0);
        let (mut across, mut slowest, mut behind) = (0.0, 0.0_f32, 0.0_f32);
        for times in &self.stages {
            let of = |rows: usize| {
                rows.checked_sub(1)
                    .map_or(Some(0.0), |at| times.get(at).copied())
            };
            let (few, wide) = (of(size)?, of(widest)?);
            let work = few * (count - larger) as f32 + wide * larger as f32;
            across += wide;
            slowest = slowest.max(work);
            behind = behind.max(work - wide);
        }
        Some(if chained {
            let gaps = if gaps { 1.0 } else { 0.0 };
            let between = gaps * BETWEEN * count as f32;
            let crossing = gaps * CROSSING * self.stages.len() as f32;
            (slowest + between).max(across + crossing)
        } else {
            across + behind
        })
    }

    /// The groups of a round of `rows` rows over `stages` stages: from as few as a pass of `widest` rows allows to `most`.
    /// One stage runs its groups one after another, so it takes the fewest. Where nothing was timed, a round with another
    /// behind it keeps every stage at work, and one that stands alone takes the fewest. A round with another behind it is
    /// given what such rounds took, which choose its cut once they know its rows, `None` one that stands alone.
    pub(crate) fn groups(
        &self,
        (rows, widest): (usize, usize),
        (stages, most): (usize, usize),
        chained: Option<&mut RoundTimes>,
    ) -> usize {
        let fewest = rows.div_ceil(widest).max(1);
        if stages == 1 {
            return fewest;
        }
        // the cuts with what they take, the shortest first
        let timed = |chained: bool, gaps: bool| {
            let counts = fewest..=most.min(rows).max(fewest);
            let counts = counts.filter(|_| !self.stages.is_empty());
            let timed =
                counts.filter_map(|count| Some((count, self.round(rows, count, chained, gaps)?)));
            let mut timed: Vec<_> = timed.collect();
            timed.sort_by(|a, b| a.1.total_cmp(&b.1));
            timed
        };
        let best = |chained| timed(chained, true).first().map(|&(count, _)| count);
        let Some(rounds) = chained else {
            return best(false).unwrap_or(fewest);
        };
        let cuts = rounds.cuts.entry(rows).or_insert_with(|| {
            let untimed = stages.min(rows).max(fewest);
            Cuts::new(best(true).unwrap_or(untimed))
        });
        // a cut is tried where its passes alone would be faster, whatever lies between them
        cuts.choose(|than| {
            let faster = timed(true, false).into_iter().rev();
            let faster = faster.filter(|&(_, took)| took < than);
            faster.map(|(count, _)| count).collect()
        })
    }
}

/// Deal a round's rows into `count` groups whose sizes differ by one at most. A row whose seat ran in a group of the round
/// before stays in it where the sizes allow, so it does not wait for another group's pick.
pub(crate) fn deal(before: &[Option<usize>], count: usize) -> Vec<Vec<usize>> {
    let (size, mut larger) = (before.len() / count, before.len() % count);
    let mut groups = vec![Vec::new(); count];
    let mut left = Vec::new();
    for (row, group) in before.iter().enumerate() {
        match group.and_then(|group| groups.get_mut(group)) {
            Some(group) if group.len() < size => group.push(row),
            Some(group) if group.len() == size && larger > 0 => {
                group.push(row);
                larger -= 1;
            }
            _ => left.push(row),
        }
    }
    for row in left {
        if let Some(group) = groups.iter_mut().min_by_key(|group| group.len()) {
            group.push(row);
        }
    }
    for group in &mut groups {
        group.sort_unstable();
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn queues(stages: usize) -> StageQueues<Vec<u32>> {
        StageQueues::new(vec![Vec::new(); stages], |_| Ok(Idle::Rests), || {}).unwrap()
    }

    /// A stage runs its jobs in the order they were pushed, whatever the other stages do.
    #[test]
    fn a_stage_runs_its_jobs_in_order() {
        let queues = queues(3);
        for job in 0..100 {
            for stage in 0..3 {
                queues
                    .push(stage, move |ran| {
                        if (job + stage as u32).is_multiple_of(17) {
                            std::thread::sleep(Duration::from_micros(200));
                        }
                        ran.push(job);
                        Ok(())
                    })
                    .unwrap();
            }
        }
        let ran = queues.ask(|ran| Ok(ran.clone())).unwrap();
        assert_eq!(ran, vec![(0..100).collect::<Vec<_>>(); 3]);
    }

    /// A lone stage has run a job when the push returns, on the thread that pushed it. A job that fails or panics ends the
    /// span there too.
    #[test]
    fn a_lone_stage_runs_its_jobs_where_they_are_pushed() {
        let queues = queues(1);
        let here = std::thread::current().id();
        for job in 0..3 {
            let pushed = queues.push(0, move |ran| {
                assert_eq!(std::thread::current().id(), here);
                ran.push(job);
                Ok(())
            });
            assert!(queues.ended(&[pushed.unwrap()]).unwrap());
        }
        assert_eq!(queues.ask(|ran| Ok(ran.clone())).unwrap(), [[0, 1, 2]]);
        let failed = queues.push(0, |_| Err("a launch was refused".into()));
        let why = queues.wait(&[failed.unwrap()]).unwrap_err().0;
        assert!(why.contains("refused"), "{why}");
        assert!(queues.push(0, |_| Ok(())).is_err());

        let queues = self::queues(1);
        let push = std::panic::AssertUnwindSafe(|| {
            let _ = queues.push(0, |_| panic!("a launch panicked"));
        });
        assert!(std::panic::catch_unwind(push).is_err());
        assert!(queues.standing().unwrap_err().0.contains("panicked"));
    }

    /// A job that fails or panics ends every wait with its words, and nothing runs behind it on any stage.
    #[test]
    fn a_failed_job_ends_the_span() {
        for panics in [false, true] {
            let told = Arc::new(Mutex::new(0));
            let heard = Arc::clone(&told);
            let ran = Arc::new(Mutex::new(0));
            let stages = vec![Arc::clone(&ran); 2];
            let rests = |_: &mut Arc<Mutex<u32>>| Ok(Idle::Rests);
            let queues =
                StageQueues::new(stages, rests, move || *heard.lock().unwrap() += 1).unwrap();
            let (go, stopped) = mpsc::channel::<()>();
            let held = queues.push(1, move |_| {
                let _ = stopped.recv();
                Ok(())
            });
            let behind = queues.push(1, |ran| {
                *ran.lock().unwrap() += 1;
                Ok(())
            });
            queues
                .push(0, move |_| {
                    assert!(!panics, "a launch panicked");
                    Err("a launch was refused".into())
                })
                .unwrap();
            let why = queues.wait(&[behind.unwrap()]).unwrap_err().0;
            assert_eq!(why.contains("panicked"), panics, "{why}");
            assert_eq!(queues.ended(&[held.unwrap()]).unwrap_err().0, why);
            assert_eq!(queues.ask(|_| Ok(())).unwrap_err().0, why);
            // a stage that had not begun the held job when the span ended leaves it out
            let _ = go.send(());
            drop(queues);
            assert_eq!((*ran.lock().unwrap(), *told.lock().unwrap()), (0, 1));
        }
    }

    /// A stage takes its own steps while it has no job, and the next job goes in front of the rest of them. A step that fails
    /// ends the span.
    #[test]
    fn a_stage_without_a_job_takes_steps() {
        let step = |left: &mut i32| {
            *left -= 1;
            std::thread::sleep(Duration::from_micros(100));
            match *left {
                ..0 => Ok(Idle::Rests),
                1000 => Err("a step was refused".into()),
                left if left % 2 == 0 => Ok(Idle::Waits),
                _ => Ok(Idle::Moved),
            }
        };
        let queues = StageQueues::new(vec![0; 2], step, || {}).unwrap();
        let set = |to| {
            queues
                .ask(move |left| Ok(std::mem::replace(left, to)))
                .unwrap()
        };
        // a busy host runs a stage late, so each state is waited for, and both stages answer long before one is refused
        let until = |done: &dyn Fn() -> bool| {
            for _ in 0..10_000 {
                if done() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            panic!("the stages took no steps in ten seconds");
        };
        let all = |holds: fn(i32) -> bool| {
            let left = queues.ask(|left| Ok(*left)).unwrap();
            left.into_iter().all(holds)
        };
        set(900);
        until(&|| all(|left| left < 900));
        set(3);
        until(&|| all(|left| left < 0));
        set(20_000);
        until(&|| all(|left| left < 20_000));
        let _ = queues.ask(|left| {
            *left = 1003;
            Ok(())
        });
        until(&|| queues.standing().is_err());
        assert!(queues.standing().unwrap_err().0.contains("refused"));
    }

    /// The marks of three stages with one hand-off slot between two, and what each stage did.
    #[derive(Default)]
    struct Marks {
        handed: [usize; 3],
        taken: [usize; 3],
        ran: Vec<(usize, &'static str)>,
    }

    struct Road {
        stage: usize,
        marks: Arc<Mutex<Marks>>,
        /// The steps of a pass that are left, and how many the next walk may take.
        left: usize,
        steps: usize,
    }

    impl PassRoad<&'static str> for Road {
        fn ready(&mut self, number: usize, _: bool) -> Result<bool, EngineError> {
            let marks = self.marks.lock().unwrap();
            let handed = self.stage == 0 || marks.handed[self.stage - 1] > number;
            let free = self.stage == 2 || marks.taken[self.stage + 1] >= number;
            Ok(handed && free)
        }

        fn fits(&mut self, _: &&'static str, _: Instant) -> bool {
            self.steps > 0
        }

        fn begin(&mut self, number: usize, _: &&'static str) -> Result<(), EngineError> {
            self.marks.lock().unwrap().taken[self.stage] = number + 1;
            self.left = 2;
            Ok(())
        }

        fn go_on(&mut self, _: &&'static str, _: Option<Instant>) -> Result<bool, EngineError> {
            let steps = self.steps.min(self.left);
            self.left -= steps;
            self.steps -= steps;
            Ok(self.left == 0)
        }

        fn end(&mut self, number: usize, pass: &&'static str) -> Result<(), EngineError> {
            let mut marks = self.marks.lock().unwrap();
            marks.handed[self.stage] = number + 1;
            marks.ran.push((self.stage, pass));
            Ok(())
        }

        fn skip(&mut self, number: usize) {
            let mut marks = self.marks.lock().unwrap();
            marks.handed[self.stage] = number + 1;
            marks.taken[self.stage] = number + 1;
        }
    }

    /// Walks that stop inside a pass take every stage through every pass once and in order, and a pass that is given up
    /// while the stages stand at different places leaves the numbers of the others alone.
    #[test]
    fn stages_walk_at_their_own_pace() {
        for lost in [0..0, 1..2, 2..3, 1..3] {
            let marks = Arc::new(Mutex::new(Marks::default()));
            let mut stages: Vec<_> = (0..3)
                .map(|stage| {
                    let marks = Arc::clone(&marks);
                    let (left, steps) = (0, 0);
                    let road = Road {
                        stage,
                        marks,
                        left,
                        steps,
                    };
                    let mut passes = Passes::default();
                    passes.add(["a", "b", "c"]);
                    (road, passes)
                })
                .collect();
            let mut late = false;
            for round in 0..20 {
                for (road, passes) in &mut stages {
                    // a step less than a pass takes, or a pass and a half
                    road.steps = [1, 3][(round + road.stage) % 2];
                    let until = (round % 3 > 0).then(Instant::now);
                    passes.walk(road, until).unwrap();
                }
                if !late && stages[0].1.began(1) {
                    late = true;
                    assert!(!stages[2].1.began(1));
                    for (_, passes) in &mut stages {
                        passes.give_up(&lost);
                        passes.add(["d"]);
                    }
                }
            }
            let marks = marks.lock().unwrap();
            assert_eq!([marks.handed, marks.taken], [[4; 3]; 2]);
            let ran = |stage| marks.ran.iter().filter(move |ran| ran.0 == stage);
            let kept = |pass: &&str| !["a", "b", "c", "d"][lost.clone()].contains(pass);
            for (stage, (_, passes)) in stages.iter_mut().enumerate() {
                let ran = ran(stage).map(|ran| ran.1).filter(kept);
                assert!(ran.eq(["a", "b", "c", "d"].into_iter().filter(kept)));
                assert!(passes.began(3) && !passes.began(4) && passes.pass(3).is_none());
            }
        }
    }

    /// A walk that has moved leaves a pass alone that it has no time for, or a round would wait for the first step of it. The
    /// next walk takes that step, however late it is.
    #[test]
    fn only_a_walks_first_step_may_be_late() {
        let mut road = Road {
            stage: 0,
            marks: Arc::default(),
            left: 0,
            steps: 2,
        };
        road.marks.lock().unwrap().taken[1] = 1;
        let mut passes = Passes::default();
        passes.add(["a", "b"]);
        let until = Some(Instant::now());
        assert!(passes.walk(&mut road, until).unwrap());
        assert!(passes.began(0) && !passes.began(1));
        assert!(passes.walk(&mut road, until).unwrap());
        assert!(passes.began(1) && !passes.is_empty());
    }

    /// Every row is dealt once, the groups differ by one row at most, and rows stay where they were when nothing changed.
    #[test]
    fn groups_are_even_and_keep_their_rows() {
        for rows in 1..=32 {
            for count in 1..=4.min(rows) {
                let of = |groups: &[Vec<usize>]| {
                    let mut group = vec![None; rows];
                    for (index, rows) in groups.iter().enumerate() {
                        rows.iter().for_each(|&row| group[row] = Some(index));
                    }
                    group
                };
                let fresh = deal(&vec![None; rows], count);
                let skewed: Vec<_> = (0..rows).map(|row| Some(row / 9)).collect();
                for groups in [
                    &fresh,
                    &deal(&skewed, count),
                    &deal(&vec![Some(0); rows], count),
                ] {
                    let mut all: Vec<_> = groups.concat();
                    all.sort_unstable();
                    assert!(all.into_iter().eq(0..rows));
                    let sizes = groups.iter().map(Vec::len);
                    assert!(sizes.clone().max().unwrap() - sizes.min().unwrap() <= 1);
                }
                assert_eq!(deal(&of(&fresh), count), fresh);
            }
        }
    }

    /// The stages of three RTX 3090s by the rows of a pass, in milliseconds. The last one also has the head.
    fn measured() -> PassTimes {
        let rows = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 32];
        let stages = [
            [
                3.1, 4.5, 6.0, 6.2, 8.0, 8.5, 9.1, 10.8, 12.0, 12.7, 13.2, 37.0,
            ],
            [
                2.7, 3.8, 5.0, 5.3, 6.5, 6.9, 7.4, 9.0, 9.8, 10.3, 10.7, 30.0,
            ],
            [
                4.9, 5.9, 8.3, 7.7, 10.7, 11.2, 11.6, 13.6, 14.9, 15.7, 16.2, 41.0,
            ],
        ];
        PassTimes::of(&rows, &stages.map(Vec::from))
    }

    #[test]
    fn a_round_is_cut_by_what_the_cards_take() {
        let times = measured();
        let groups = |rows, chained: bool| {
            let nothing = &mut RoundTimes::default();
            times.groups((rows, 32), (3, 4), chained.then_some(nothing))
        };
        // two groups of four come round sooner than the last stage runs three and three and two
        assert_eq!(
            [1, 2, 4, 8, 16, 32].map(|n| groups(n, true)),
            [1, 2, 2, 2, 4, 3]
        );
        assert_eq!([1, 2, 4].map(|n| groups(n, false)), [1; 3]);
        for chained in [false, true] {
            assert!((33..=128).all(|rows| groups(rows, chained) >= rows.div_ceil(32)));
            // one card has nothing to win
            let alone = |rows| {
                let nothing = &mut RoundTimes::default();
                times.groups((rows, 32), (1, 4), chained.then_some(nothing))
            };
            assert_eq!([1, 32, 33, 128].map(alone), [1, 1, 2, 4]);
        }
    }

    /// **The first round of a row count already runs the cut that its rounds were fastest in.** The pass times are those of one
    /// start on three RTX 3090s; each row count's best cut is the one that its served rounds took least in, of the cuts seen.
    ///
    /// **Mutation caught.** Without what lies between the passes (`BETWEEN` and `CROSSING` zero), 7, 15, 16, 31 and 32 rows
    /// start in three groups.
    #[test]
    fn the_first_cut_counts_what_lies_between_the_passes() {
        let rows = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 26, 32];
        let stages = [
            [
                3.7, 3.8, 4.2, 4.8, 5.3, 5.5, 6.0, 6.4, 7.0, 7.3, 7.7, 7.9, 8.6, 10.2, 11.5, 12.8,
            ],
            [
                3.3, 3.3, 3.8, 4.4, 4.6, 5.0, 5.3, 5.5, 6.1, 6.3, 6.5, 6.9, 7.0, 8.4, 9.3, 10.2,
            ],
            [
                4.5, 4.7, 5.2, 5.6, 5.9, 6.3, 6.6, 6.8, 7.6, 7.8, 7.9, 8.4, 8.9, 10.7, 11.8, 13.3,
            ],
        ];
        let times = PassTimes::of(&rows, &stages.map(Vec::from));
        let mut nothing = RoundTimes::default();
        let cuts =
            [7, 8, 15, 16, 31, 32].map(|n| times.groups((n, 32), (3, 4), Some(&mut nothing)));
        assert_eq!(cuts, [2; 6]);
    }

    /// **A start whose pass times are wrong runs the best cut within a few rounds.** One start of 13 on three RTX 3090s ran 8
    /// clients at 354 tokens a second where the others ran 457: its rounds took 22.5 ms and not 17.6 (TF-P02-142). Here a pass
    /// of three or four rows was timed a third too long, so four groups of two look best.
    ///
    /// **Mutation caught.** Judging a cut by the pass times alone (`Cuts::choose` that tries nothing) keeps the four groups.
    #[test]
    fn a_cut_is_judged_by_what_its_rounds_took() {
        let rows = [1, 2, 3, 4, 5, 6, 7, 8];
        let right = [
            vec![3.5, 3.6, 5.1, 5.2, 6.7, 7.1, 7.5, 7.8],
            vec![3.1, 3.2, 4.5, 4.6, 5.7, 6.2, 6.5, 6.6],
            vec![4.8, 4.6, 6.6, 6.2, 8.4, 8.9, 9.2, 9.1],
        ];
        // what a round of eight rows takes in one to four groups
        let took = |count: usize| [25.0, 17.6, 19.5, 22.5][count - 1];
        let run = |stages: &[Vec<f32>]| {
            let times = PassTimes::of(&rows, stages);
            let mut rounds = RoundTimes::default();
            let mut before = 0;
            let cuts = (0..60).map(|round| {
                let count = times.groups((8, 32), (3, 4), Some(&mut rounds));
                // a round behind one of another cut tells nothing, and every seventh waits for the host
                if count == before {
                    let late = if round % 7 == 0 { 30.0 } else { 0.0 };
                    rounds.told(8, count, took(count) + late);
                }
                before = count;
                count
            });
            cuts.collect::<Vec<_>>()
        };
        // a cut whose passes alone promise more is tried once, for no more than its rounds
        let cuts = run(&right);
        assert!(
            cuts.iter().filter(|&&count| count != 2).count() < 12,
            "{cuts:?}"
        );
        let wrong = right.map(|mut stage| {
            stage[2] *= 1.33;
            stage[3] *= 1.33;
            stage
        });
        let cuts = run(&wrong);
        assert_eq!(cuts[0], 4);
        assert_eq!(cuts[40..], [2; 20], "{cuts:?}");
    }

    /// The part of the rounds, in percent, that ran in a cut slower than the best one. `takes(count, round)` is what a round
    /// of `rows(round)` rows takes; the noise is that of 10,701 served rounds of eight rows on three RTX 3090s: 2.3 % about
    /// the middle, one in 25 a tenth longer, and once in `every` rounds a disturbance of 3 to 60 rounds, 3 ms each. A round is
    /// chosen two rounds before its time is told.
    fn worse(rows: fn(usize) -> usize, every: f32, takes: fn(usize, usize) -> f32) -> f32 {
        const ROUNDS: usize = 20_000;
        const STARTS: u64 = 4;
        let shares = (1..=STARTS).map(|start| slow_rounds(start, ROUNDS, rows, every, takes));
        100.0 * shares.sum::<usize>() as f32 / (ROUNDS * STARTS as usize) as f32
    }

    /// The rounds of one start of [`worse`], whose noise follows from `start`.
    fn slow_rounds(
        start: u64,
        last: usize,
        rows: fn(usize) -> usize,
        every: f32,
        takes: fn(usize, usize) -> f32,
    ) -> usize {
        let stages = [
            [3.2, 3.2, 3.6, 4.1, 4.5, 4.8, 5.1, 5.4],
            [2.8, 2.8, 3.2, 3.7, 3.9, 4.3, 4.5, 4.7],
            [3.8, 4.0, 4.4, 4.8, 5.0, 5.4, 5.6, 5.8],
        ];
        let times = PassTimes::of(&[1, 2, 3, 4, 5, 6, 7, 8], &stages.map(Vec::from));
        let mut state = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(start);
        let mut unit = || {
            for (left, by) in [(true, 13), (false, 7), (true, 17)] {
                state ^= if left { state << by } else { state >> by };
            }
            (state >> 40) as f32 / (1_u64 << 24) as f32
        };
        let (mut rounds, mut open) = (RoundTimes::default(), VecDeque::new());
        let (mut before, mut disturbed, mut worse) = ((0, 0), 0, 0);
        for round in 0..last {
            let rows = rows(round);
            let count = times.groups((rows, 32), (3, 4), Some(&mut rounds));
            let took = |count| takes(count, round) * rows as f32 / 8.0;
            worse += usize::from((1..=4).any(|other| took(other) < took(count) * 0.999));
            let noise = (0..12).map(|_| unit()).sum::<f32>() - 6.0;
            let mut late = |of: f32| -of * (1.0 - unit()).ln();
            let mut ms = took(count) * (1.0 + 0.023 * noise) + late(0.4);
            if disturbed > 0 {
                ms += late(3.0);
                disturbed -= 1;
            } else if unit() * every < 1.0 {
                disturbed = 3 + (unit() * 58.0) as usize;
            }
            open.push_back((before == (rows, count)).then_some((rows, count, ms)));
            before = (rows, count);
            if open.len() > 2
                && let Some(Some((rows, count, ms))) = open.pop_front()
            {
                rounds.told(rows, count, ms);
            }
        }
        worse
    }

    /// **Rounds run in the best cut, whatever disturbs them.** Eight clients on three RTX 3090s fell by a tenth for 14 seconds:
    /// a disturbance had made the best cut look slow, and the time that was kept of it from then barred it for the next 1,000
    /// rounds (TF-P02-142). A rule that compared a cut with the kept time of another ran 14 to 35 % of all disturbed rounds
    /// here in the worse cut.
    ///
    /// **Mutation caught.** A trial that ends without the rounds behind it (`trial.took` taken for the end) leaves 10 % of the
    /// often disturbed rounds in the worse cut, one that may run in no more rounds than it needs (`TRIED` of 5) 38 % of all, and
    /// a cut in place that is never tried out of turn 1.9 % where it becomes slower for good.
    #[test]
    fn a_cut_loses_its_place_only_to_a_faster_one() {
        const HALF: usize = 10_000;
        let served = |count: usize, _: usize| [18.0, 14.0, 15.7, 17.5][count - 1];
        let eight = |_: usize| 8;
        assert!(worse(eight, f32::INFINITY, served) < 2.0);
        assert!(worse(eight, 2_000.0, served) < 2.0);
        assert!(worse(eight, 100.0, served) < 3.0);
        // the cut in place becomes slower for good, or both do
        let own = |count: usize, round: usize| {
            let took = [18.0, 14.0, 15.7, 17.5][count - 1];
            took * if count == 2 && round > HALF { 1.2 } else { 1.0 }
        };
        let both = |count: usize, round: usize| {
            let took = [18.0, 14.0, 15.7, 17.5][count - 1];
            took * if round > HALF { 1.2 } else { 1.0 }
        };
        assert!(worse(eight, 2_000.0, own) < 1.5);
        assert!(worse(eight, 2_000.0, both) < 3.0);
        // another is 3 % faster from the first round on, or later
        let faster = |count: usize, _: usize| [18.0, 14.0, 13.58, 17.5][count - 1];
        let later = |count: usize, round: usize| {
            let took = [18.0, 14.0, 15.7, 17.5][count - 1];
            if count == 3 && round > HALF {
                13.58
            } else {
                took
            }
        };
        assert!(worse(eight, 2_000.0, faster) < 15.0);
        assert!(worse(eight, 2_000.0, later) < 10.0);
        // a crowd whose requests end at any time, so that no row count stays for more than five rounds
        let mixed = |round: usize| [8, 7, 8, 6, 7][round / 5 % 5];
        assert!(worse(mixed, 2_000.0, served) < 2.0);
        // a crowd that shrinks and grows, and one whose cut in place is slower in every other thousand rounds of four
        let crowd = |round: usize| match round % 700 {
            0..560 => 8,
            left => [7, 6, 5, 7, 6, 5, 7][(left - 560) / 20],
        };
        assert!(worse(crowd, 2_000.0, served) < 2.0);
        let turns = |count: usize, round: usize| {
            let took = [18.0, 14.0, 15.7, 17.5][count - 1];
            took * if count == 2 && (round / 4_000) % 2 == 1 {
                1.2
            } else {
                1.0
            }
        };
        assert!(worse(eight, 2_000.0, turns) < 25.0);
    }

    /// Two cuts that take the same do not take turns, and a trial whose rounds cannot be timed is given up.
    #[test]
    fn a_trial_ends_soon() {
        let times = PassTimes::of(&[1, 2, 3, 4], &vec![vec![1.0, 1.9, 2.9, 3.7]; 3]);
        let mut rounds = RoundTimes::default();
        let groups = |rounds: &mut RoundTimes| times.groups((4, 32), (3, 2), Some(rounds));
        // told at once: five rounds of the first cut, three of the other, and the first until the rows have rested
        let run = |rounds: &mut RoundTimes, took: [f32; 2], times: usize| {
            let ran = (0..times).map(|_| {
                let count = groups(rounds);
                rounds.told(4, count, took[count - 1]);
                count
            });
            ran.collect::<Vec<_>>()
        };
        let first = run(&mut rounds, [12.0, 12.0], JUDGED)[0];
        let other = 3 - first;
        assert_eq!(run(&mut rounds, [12.0, 12.0], 3), [other; 3]);
        assert_eq!(run(&mut rounds, [12.0, 12.0], RESTS.1), [first; RESTS.1]);
        // the next trial is told four short rounds and then nothing: they decide neither it nor the one after it
        let mut short = [12.0; 2];
        short[other - 1] = 1.0;
        assert_eq!(run(&mut rounds, short, 4), [other; 4]);
        let silent: Vec<_> = (0..TRIED).map(|_| groups(&mut rounds)).collect();
        assert_eq!(silent[..TRIED - 4], [other; TRIED - 4]);
        assert_eq!(silent[TRIED - 4..], [first; 4]);
        assert_eq!(run(&mut rounds, [12.0, 12.0], RESTS.0), [first; RESTS.0]);
        let last = run(&mut rounds, [12.0, 12.0], 4);
        assert_eq!(last, [other, other, other, first]);
    }

    #[test]
    fn the_times_between_two_timed_row_counts_lie_on_a_line() {
        let times = PassTimes::of(&[1, 2, 6], &[vec![3.0, 4.0, 6.0]]);
        assert_eq!(times.stages, [[3.0, 4.0, 4.5, 5.0, 5.5, 6.0]]);
        // a group crosses the stages before its own first
        let times = PassTimes::of(&[1, 2], &[vec![3.0, 4.0], vec![2.0, 2.5], vec![5.0, 6.0]]);
        let ahead = [(0, 2), (1, 2), (2, 2), (2, 9)].map(|(stage, rows)| times.ahead(stage, rows));
        assert_eq!(ahead, [0, 4_000, 6_500, 0].map(Duration::from_micros));
        let nothing = PassTimes::default();
        assert_eq!(
            [1, 2, 8].map(|n| nothing.groups((n, 32), (3, 4), Some(&mut RoundTimes::default()))),
            [1, 2, 3]
        );
        assert_eq!(
            [1, 8, 40].map(|n| nothing.groups((n, 32), (3, 4), None)),
            [1, 1, 2]
        );
    }
}
