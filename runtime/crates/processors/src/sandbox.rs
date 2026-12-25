// =============================================================================
// File: sandbox.rs
// Description: The only place an untrusted template or processor runs: a metered session with a
//              step, output and memory budget, and no host access at all.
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
//! - every loop and every expansion in it spends from [`SandboxSession::step`], and every text it copies or
//!   goes through from [`SandboxSession::copy`] and [`SandboxSession::read`], so an evaluation stops after an
//!   amount of work declared before the template was read;
//! - every byte it appends goes through [`SandboxSession::emit`], so the output cannot grow past a
//!   declared size;
//! - every value it keeps alive is charged to [`SandboxSession::hold`], so the memory it holds
//!   cannot grow past a declared size.
//!
//! ## Why no clock bounds it
//!
//! A clock counts what the rest of the host does. Under a quarter of a second of wall clock a server beside a
//! compiler refused its own model's template at the start (840 ms for work of a few), and a request there would have
//! been refused the same way. The steps are the bound on time: a step is one node evaluated, one loop turn,
//! [`BYTES_READ_A_STEP`] bytes of a text gone through or [`BYTES_COPIED_A_STEP`] copied, some tens of nanoseconds each,
//! so the same conversation spends the same steps on every machine, idle or loaded, and a template that never ends
//! still ends.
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

/// The bytes of a text an evaluation copies whole for one step.
pub const BYTES_COPIED_A_STEP: u64 = 1_024;

/// The bytes of a text an evaluation goes through a character at a time (a search, a change of case, an escape) for
/// one step.
pub const BYTES_READ_A_STEP: u64 = 64;

/// What one sandboxed evaluation may spend.
///
/// Named constructors only. A `Default` budget is a budget somebody gets by not thinking about it,
/// and this one decides whether an untrusted template can hold a scheduler thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxBudget {
    steps: u64,
    output_bytes: u64,
    memory_bytes: u64,
}

impl SandboxBudget {
    /// The budget a template evaluation gets when the request does not name one.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            steps: 8_000_000,
            output_bytes: 1 << 20,
            memory_bytes: 8 << 20,
        }
    }

    /// **[`Self::strict`] for a render of `content_bytes` of the client's own content** (the 3090's 2026-11-16 finding: a
    /// 1,000,000-character message a 262,144-position window holds was refused because the template's 8 MiB held and 1 MiB of
    /// output are fixed): the output may be the content twice over and a megabyte, the memory held the content eight times
    /// over and eight megabytes, the steps one more a byte ([`BYTES_READ_A_STEP`] readings of the whole content), so the work a
    /// template does stays a constant multiple of what the client sent (which the receive path and the window already
    /// bound).
    #[must_use]
    pub const fn for_content(content_bytes: u64) -> Self {
        let strict = Self::strict();
        Self {
            steps: strict.steps.saturating_add(content_bytes),
            output_bytes: strict
                .output_bytes
                .saturating_add(content_bytes.saturating_mul(2)),
            memory_bytes: strict
                .memory_bytes
                .saturating_add(content_bytes.saturating_mul(8)),
        }
    }

    /// A budget with every field named, refusing zero in any of them.
    pub fn new(steps: u64, output_bytes: u64, memory_bytes: u64) -> ProcessorResult<Self> {
        for (value, subject) in [
            (steps, "steps"),
            (output_bytes, "output bytes"),
            (memory_bytes, "memory bytes"),
        ] {
            if value == 0 {
                return Err(ProcessorRefusal::SandboxBudgetRefused { subject });
            }
        }
        Ok(Self {
            steps,
            output_bytes,
            memory_bytes,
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
}

/// What one sandboxed evaluation actually spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandboxUsage {
    pub steps: u64,
    pub output_bytes: u64,
    pub peak_memory_bytes: u64,
}

/// The metered session an evaluation is handed.
///
/// It cannot be constructed outside this crate: the fields are private and the constructor is
/// `pub(crate)`, so the only way to hold one is to be inside [`Sandbox::run`]. That is what makes
/// the unsandboxed path unrepresentable rather than merely discouraged.
#[derive(Debug)]
pub struct SandboxSession {
    budget: SandboxBudget,
    steps: u64,
    output: String,
    held: u64,
    peak_held: u64,
}

impl SandboxSession {
    pub(crate) fn new(budget: SandboxBudget) -> Self {
        Self {
            budget,
            steps: 0,
            output: String::new(),
            held: 0,
            peak_held: 0,
        }
    }

    /// Spends one step.
    ///
    /// Every loop of every evaluator calls it. An evaluator that looped without calling it would be
    /// an evaluator that can run for ever, which is why the evaluator in `tenta-templates` has no
    /// loop that does not.
    pub fn step(&mut self) -> ProcessorResult<()> {
        self.spend(1)
    }

    /// Spends the steps of an operation whose work is known before it runs: a value's parts walked, a list sorted.
    pub fn spend(&mut self, steps: u64) -> ProcessorResult<()> {
        self.steps = self
            .steps
            .checked_add(steps)
            .ok_or(ProcessorRefusal::BudgetOverflow {
                subject: "the sandbox step counter",
            })?;
        if self.steps > self.budget.steps {
            return Err(ProcessorRefusal::SandboxStepsExhausted {
                spent: self.steps,
                budget: self.budget.steps,
            });
        }
        Ok(())
    }

    /// The steps the budget still holds.
    #[must_use]
    pub const fn steps_left(&self) -> u64 {
        self.budget.steps.saturating_sub(self.steps)
    }

    /// Spends the steps of `bytes` copied, one for every whole [`BYTES_COPIED_A_STEP`]: a shorter copy is part of the
    /// step that makes it.
    pub fn copy(&mut self, bytes: u64) -> ProcessorResult<()> {
        self.spend(bytes / BYTES_COPIED_A_STEP)
    }

    /// Spends the steps of `bytes` gone through a character at a time, one for every whole [`BYTES_READ_A_STEP`].
    pub fn read(&mut self, bytes: u64) -> ProcessorResult<()> {
        self.spend(bytes / BYTES_READ_A_STEP)
    }

    /// Appends output, checking the output budget before the bytes are kept.
    pub fn emit(&mut self, text: &str) -> ProcessorResult<()> {
        self.copy(text.len() as u64)?;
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

    /// Charges bytes an evaluation is about to keep alive, before it keeps them, and the copy that makes them.
    pub fn hold(&mut self, bytes: u64) -> ProcessorResult<()> {
        self.copy(bytes)?;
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
        let usage = session.usage();
        Ok(SandboxOutcome {
            value,
            output: session.output,
            usage,
        })
    }
}
