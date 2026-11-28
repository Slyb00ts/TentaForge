// =============================================================================
// File: sandbox.rs
// Description: The only place an untrusted template or processor runs: a metered session with a
//              step, output, memory and wall-clock budget, and no host access at all.
// Example: let output = Sandbox::new(budget)?.run(|session| evaluator.step(session))?;
// =============================================================================

//! The card: *"Run untrusted processors and Jinja template evaluation in a sandbox with
//! restricted privileges and resources; an unsandboxed path must not exist in the API."*
//!
//! ## What the sandbox is, exactly
//!
//! It is an **in-process metered interpreter session**, and the isolation is structural rather than
//! operating-system level:
//!
//! - the evaluator that consumes a template is a pure function of a value environment and a
//!   [`SandboxSession`]; it has no file, network, clock, environment or process primitive, because
//!   none is reachable from the types it is given;
//! - every loop and every expansion in it spends from [`SandboxSession::step`], so an evaluation
//!   stops after a number of steps declared before the template was read;
//! - every byte it appends goes through [`SandboxSession::emit`], so the output cannot grow past a
//!   declared size;
//! - every value it keeps alive is charged to [`SandboxSession::hold`], so the memory it holds
//!   cannot grow past a declared size;
//! - the wall clock is checked on a declared step interval, so a step that is individually slow
//!   still stops inside the declared time.
//!
//! ## What it is not
//!
//! It is **not** a separate operating-system process with `rlimit`s and a seccomp profile. That is
//! what chapter 19 requires of the PyTorch checkpoint converter, which is a different thing — it
//! deserializes an artefact that can name arbitrary code. Nothing in this tree loads native
//! processor code today, so there is no native processor to isolate at the process boundary. When
//! one exists, it is a different card and a different mechanism, and `evidence/TF-P02-022/` says
//! so plainly rather than letting this module's name imply it.
//!
//! ## Why there is no unsandboxed path
//!
//! [`SandboxSession`] cannot be constructed outside this module: its fields are private and its
//! only constructor is private to the crate, reached through [`Sandbox::run`]. Any evaluator that
//! wants to do work has to be handed one. The `compile_fail` doctest in the crate root is the proof
//! that the type cannot be forged.

use crate::error::{ProcessorRefusal, ProcessorResult};
use std::time::{Duration, Instant};

/// What one sandboxed evaluation may spend.
///
/// Named constructors only. A `Default` budget is a budget somebody gets by not thinking about it,
/// and this one decides whether an untrusted template can hold a scheduler thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxBudget {
    steps: u64,
    output_bytes: u64,
    memory_bytes: u64,
    wall_clock_micros: u64,
    /// How many steps pass between two readings of the clock. Reading it every step is measurable
    /// overhead on a host path that runs per request; never reading it lets one slow step run for
    /// ever.
    clock_interval: u64,
}

impl SandboxBudget {
    /// The budget a template evaluation gets when the request does not name one.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            steps: 1_000_000,
            output_bytes: 1 << 20,
            memory_bytes: 8 << 20,
            wall_clock_micros: 250_000,
            clock_interval: 4_096,
        }
    }

    /// **[`Self::strict`] for a render of `content_bytes` of the client's own content** (the 3090's 2026-11-16 finding: a
    /// 1,000,000-character message a 262,144-position window holds was refused because the template's 8 MiB held and 1 MiB of
    /// output are fixed): the output may be the content twice over and a megabyte, the memory held the content eight times
    /// over and eight megabytes, so the work a template does stays a constant multiple of what the client sent (which the
    /// receive path and the window already bound); steps and the wall clock are [`Self::strict`]'s.
    #[must_use]
    pub const fn for_content(content_bytes: u64) -> Self {
        let strict = Self::strict();
        Self {
            output_bytes: strict
                .output_bytes
                .saturating_add(content_bytes.saturating_mul(2)),
            memory_bytes: strict
                .memory_bytes
                .saturating_add(content_bytes.saturating_mul(8)),
            ..strict
        }
    }

    /// A budget with every field named, refusing zero in any of them.
    pub fn new(
        steps: u64,
        output_bytes: u64,
        memory_bytes: u64,
        wall_clock: Duration,
        clock_interval: u64,
    ) -> ProcessorResult<Self> {
        let wall_clock_micros = u64::try_from(wall_clock.as_micros()).map_err(|_| {
            ProcessorRefusal::BudgetOverflow {
                subject: "the sandbox wall-clock budget",
            }
        })?;
        for (value, subject) in [
            (steps, "steps"),
            (output_bytes, "output bytes"),
            (memory_bytes, "memory bytes"),
            (wall_clock_micros, "wall-clock time"),
            (clock_interval, "the clock interval"),
        ] {
            if value == 0 {
                return Err(ProcessorRefusal::SandboxBudgetRefused { subject });
            }
        }
        Ok(Self {
            steps,
            output_bytes,
            memory_bytes,
            wall_clock_micros,
            clock_interval,
        })
    }

    /// The same budget with the step allowance lowered, for a test that has to reach the limit
    /// cheaply. Lowering only — a caller cannot raise a bound past [`Self::strict`].
    pub fn with_steps(mut self, steps: u64) -> ProcessorResult<Self> {
        if steps == 0 || steps > Self::strict().steps {
            return Err(ProcessorRefusal::SandboxBudgetRefused { subject: "steps" });
        }
        self.steps = steps;
        Ok(self)
    }

    /// The same budget with the output allowance lowered.
    pub fn with_output_bytes(mut self, bytes: u64) -> ProcessorResult<Self> {
        if bytes == 0 || bytes > Self::strict().output_bytes {
            return Err(ProcessorRefusal::SandboxBudgetRefused {
                subject: "output bytes",
            });
        }
        self.output_bytes = bytes;
        Ok(self)
    }

    /// The same budget with the memory allowance lowered.
    pub fn with_memory_bytes(mut self, bytes: u64) -> ProcessorResult<Self> {
        if bytes == 0 || bytes > Self::strict().memory_bytes {
            return Err(ProcessorRefusal::SandboxBudgetRefused {
                subject: "memory bytes",
            });
        }
        self.memory_bytes = bytes;
        Ok(self)
    }

    /// The same budget with the wall-clock allowance lowered, and the clock read every step so a
    /// deadline test does not depend on how fast the machine is between two readings.
    pub fn with_wall_clock(mut self, wall_clock: Duration) -> ProcessorResult<Self> {
        let micros = u64::try_from(wall_clock.as_micros()).map_err(|_| {
            ProcessorRefusal::BudgetOverflow {
                subject: "the sandbox wall-clock budget",
            }
        })?;
        if micros == 0 || micros > Self::strict().wall_clock_micros {
            return Err(ProcessorRefusal::SandboxBudgetRefused {
                subject: "wall-clock time",
            });
        }
        self.wall_clock_micros = micros;
        self.clock_interval = 1;
        Ok(self)
    }

    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    #[must_use]
    pub const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    #[must_use]
    pub const fn wall_clock_micros(&self) -> u64 {
        self.wall_clock_micros
    }
}

/// What one sandboxed evaluation actually spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxUsage {
    pub steps: u64,
    pub output_bytes: u64,
    pub peak_memory_bytes: u64,
    pub elapsed_micros: u64,
}

/// The metered session an evaluation is handed.
///
/// It cannot be constructed outside this crate: the fields are private and the constructor is
/// `pub(crate)`, so the only way to hold one is to be inside [`Sandbox::run`]. That is what makes
/// the unsandboxed path unrepresentable rather than merely discouraged.
#[derive(Debug)]
pub struct SandboxSession {
    budget: SandboxBudget,
    started: Instant,
    steps: u64,
    output: String,
    held: u64,
    peak_held: u64,
    /// Steps since the clock was last read.
    since_clock: u64,
}

impl SandboxSession {
    pub(crate) fn new(budget: SandboxBudget) -> Self {
        Self {
            budget,
            started: Instant::now(),
            steps: 0,
            output: String::new(),
            held: 0,
            peak_held: 0,
            since_clock: 0,
        }
    }

    /// Spends one step, checking the step budget and — on the declared interval — the clock.
    ///
    /// Every loop of every evaluator calls it. An evaluator that looped without calling it would be
    /// an evaluator that can run for ever, which is why the evaluator in `tenta-templates` has no
    /// loop that does not.
    pub fn step(&mut self) -> ProcessorResult<()> {
        self.steps = self
            .steps
            .checked_add(1)
            .ok_or(ProcessorRefusal::BudgetOverflow {
                subject: "the sandbox step counter",
            })?;
        if self.steps > self.budget.steps {
            return Err(ProcessorRefusal::SandboxStepsExhausted {
                spent: self.steps,
                budget: self.budget.steps,
            });
        }
        self.since_clock = self.since_clock.saturating_add(1);
        if self.since_clock >= self.budget.clock_interval {
            self.since_clock = 0;
            self.check_deadline()?;
        }
        Ok(())
    }

    /// Appends output, checking the output budget before the bytes are kept.
    pub fn emit(&mut self, text: &str) -> ProcessorResult<()> {
        let produced = (self.output.len() as u64)
            .checked_add(text.len() as u64)
            .ok_or(ProcessorRefusal::BudgetOverflow {
                subject: "the sandbox output counter",
            })?;
        if produced > self.budget.output_bytes {
            return Err(ProcessorRefusal::SandboxOutputExhausted {
                produced,
                budget: self.budget.output_bytes,
            });
        }
        self.output.push_str(text);
        Ok(())
    }

    /// Charges bytes an evaluation is about to keep alive, before it keeps them.
    pub fn hold(&mut self, bytes: u64) -> ProcessorResult<()> {
        let held = self
            .held
            .checked_add(bytes)
            .ok_or(ProcessorRefusal::BudgetOverflow {
                subject: "the sandbox memory counter",
            })?;
        if held > self.budget.memory_bytes {
            return Err(ProcessorRefusal::SandboxMemoryExhausted {
                held,
                budget: self.budget.memory_bytes,
            });
        }
        self.held = held;
        self.peak_held = self.peak_held.max(held);
        Ok(())
    }

    /// Releases bytes an evaluation stopped keeping alive. Saturating: a release larger than what
    /// was held is a bug in the evaluator, not a licence to hold more later.
    pub fn release(&mut self, bytes: u64) {
        self.held = self.held.saturating_sub(bytes);
    }

    /// Checks the wall clock now, whatever the interval says.
    pub fn check_deadline(&self) -> ProcessorResult<()> {
        let elapsed = u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX);
        if elapsed > self.budget.wall_clock_micros {
            return Err(ProcessorRefusal::SandboxDeadlineExceeded {
                elapsed_micros: elapsed,
                budget_micros: self.budget.wall_clock_micros,
            });
        }
        Ok(())
    }

    /// What the evaluation has emitted so far.
    #[must_use]
    pub fn output(&self) -> &str {
        &self.output
    }

    /// What the evaluation has spent so far.
    #[must_use]
    pub fn usage(&self) -> SandboxUsage {
        SandboxUsage {
            steps: self.steps,
            output_bytes: self.output.len() as u64,
            peak_memory_bytes: self.peak_held,
            elapsed_micros: u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX),
        }
    }

    #[must_use]
    pub const fn budget(&self) -> SandboxBudget {
        self.budget
    }
}

/// What a finished sandboxed evaluation produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxOutcome<T> {
    pub value: T,
    pub output: String,
    pub usage: SandboxUsage,
}

/// The door.
#[derive(Clone, Copy, Debug)]
pub struct Sandbox {
    budget: SandboxBudget,
}

impl Sandbox {
    #[must_use]
    pub const fn new(budget: SandboxBudget) -> Self {
        Self { budget }
    }

    #[must_use]
    pub const fn budget(&self) -> SandboxBudget {
        self.budget
    }

    /// Runs one evaluation under this budget.
    ///
    /// The closure is the only thing that ever sees a [`SandboxSession`], and it sees one that was
    /// created here. A caller cannot keep it: the borrow ends with the call.
    pub fn run<T, F>(&self, evaluation: F) -> ProcessorResult<SandboxOutcome<T>>
    where
        F: FnOnce(&mut SandboxSession) -> ProcessorResult<T>,
    {
        let mut session = SandboxSession::new(self.budget);
        let value = evaluation(&mut session)?;
        session.check_deadline()?;
        let usage = session.usage();
        Ok(SandboxOutcome {
            value,
            output: session.output,
            usage,
        })
    }
}
