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
use std::collections::VecDeque;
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
    /// where a pass is ready, however late it is, and answers whether it did. One with an end does not wait for another
    /// stage.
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
                        let late = until.is_some_and(|until| Instant::now() >= until);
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

/// What a decode pass costs beside its rows, in rows that take as long: on RTX 3090s a pass of one row takes some 10 ms and
/// one of 32 rows some 41 (`evidence/TF-P02-142/nvidia-layouts-20261223.md`).
const DECODE_PASS_ROWS: usize = 9;

/// The groups of a round of `rows` rows over `stages` stages, none wider than `widest`. When the next round is queued behind
/// this one, as many groups as stages keep every card at work. A round that stands alone also waits for its last group, so it
/// may take fewer.
pub(crate) fn group_count((rows, widest): (usize, usize), stages: usize, chained: bool) -> usize {
    let fewest = rows.div_ceil(widest).max(1);
    let most = stages.min(rows).max(fewest);
    if chained {
        return most;
    }
    let time = |groups: &usize| (groups + stages - 1) * (DECODE_PASS_ROWS + rows.div_ceil(*groups));
    (fewest..=most).min_by_key(time).unwrap_or(fewest)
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
        set(900);
        std::thread::sleep(Duration::from_millis(5));
        assert!(set(3).iter().all(|left| (1..900).contains(left)));
        std::thread::sleep(Duration::from_millis(20));
        assert!(set(1003).iter().all(|left| *left < 0));
        std::thread::sleep(Duration::from_millis(20));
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

    /// A chained round always fills the stages. One that stands alone takes fewer groups when it has few rows.
    #[test]
    fn a_round_that_stands_alone_takes_fewer_groups() {
        let count = |rows, stages, chained| group_count((rows, 32), stages, chained);
        assert_eq!([1, 3, 32].map(|rows| count(rows, 4, true)), [1, 3, 4]);
        assert_eq!([1, 2, 4].map(|rows| count(rows, 4, false)), [1; 3]);
        assert!(count(32, 4, false) >= 3);
        // a pass holds no more than its widest, whatever the stages
        assert_eq!(
            [32, 33, 64, 65, 128].map(|rows| count(rows, 1, false)),
            [1, 2, 2, 3, 4]
        );
        assert_eq!([33, 128].map(|rows| count(rows, 1, true)), [2, 4]);
    }
}
