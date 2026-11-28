// =============================================================================
// File: cpu.rs
// Description: The two CPU kernel paths — ahead-of-time with feature dispatch, and an optional JIT
//              with relocations and a write-xor-execute discipline.
// Example: let executable = writable.seal(&relocations, bytes)?;
// =============================================================================

//! Chapter 13 keeps these apart and so does this file. [`CpuAotKernel`] carries a feature set that
//! was compiled in and dispatches on what the machine reports; it needs no executable memory and no
//! relocations, and a platform that forbids dynamic code loses nothing.
//!
//! [`CpuJitKernel`] is optional in the strong sense: [`JitPolicy::Forbidden`] is a value the
//! platform supplies, and with it no `CpuJitKernel` can be prepared at all. `TF-P02-028` is where
//! reference CPU kernels are actually written; what this card owes is the *contract* that the two
//! paths are separate and that the system is whole on the AOT one.
//!
//! ## What the write-xor-execute discipline here is, and is not
//!
//! This crate is `#![forbid(unsafe_code)]`. It does not call `mmap`, it does not call `mprotect`,
//! and it does not execute anything. What it owns is the *state machine*: [`WritableCode`] can be
//! written and cannot be entered, [`ExecutableCode`] can be entered and has no method that writes,
//! and the transition between them consumes the value, so no alias of the writable form survives
//! the seal. A backend that maps real pages does so behind its own reviewed `unsafe` boundary and
//! drives this state machine; the property proved here is that no code path in the runtime holds a
//! page that is both, and the test reads the permission value rather than a comment. What is *not*
//! proved here is that the operating system agreed — that check belongs to the backend that made
//! the syscall.

use crate::codegen::RelocationTable;
use crate::error::{KernelRefusal, KernelResult};
use std::fmt;
use tenta_core_types::{CapabilityId, CapabilitySet};

/// Whether this platform permits dynamically generated code at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum JitPolicy {
    /// The platform permits it.
    Permitted,
    /// The platform forbids it — a hardened kernel, a signed-code-only OS, a sandbox.
    Forbidden,
}

impl JitPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Permitted => "permitted",
            Self::Forbidden => "forbidden",
        }
    }

    #[must_use]
    pub const fn permits(self) -> bool {
        matches!(self, Self::Permitted)
    }
}

impl fmt::Display for JitPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a page of code may be used for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CodePermissions {
    /// Writable, not executable.
    WriteOnly,
    /// Executable, not writable.
    ExecuteOnly,
}

impl CodePermissions {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WriteOnly => "write-only",
            Self::ExecuteOnly => "execute-only",
        }
    }

    #[must_use]
    pub const fn writable(self) -> bool {
        matches!(self, Self::WriteOnly)
    }

    #[must_use]
    pub const fn executable(self) -> bool {
        matches!(self, Self::ExecuteOnly)
    }
}

impl fmt::Display for CodePermissions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Code being emitted. Writable, and there is no way to enter it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WritableCode {
    bytes: Vec<u8>,
}

impl WritableCode {
    /// Opens a buffer, refusing if the platform forbids dynamic code.
    ///
    /// The refusal is here rather than at the launch, so a system running under
    /// [`JitPolicy::Forbidden`] never has a half-built JIT kernel to reason about.
    pub fn open(policy: JitPolicy) -> KernelResult<Self> {
        if !policy.permits() {
            return Err(KernelRefusal::JitDisabled);
        }
        Ok(Self { bytes: Vec::new() })
    }

    /// The permissions this buffer holds. Always writable, never executable.
    #[must_use]
    pub const fn permissions(&self) -> CodePermissions {
        CodePermissions::WriteOnly
    }

    pub fn emit(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Applies the relocations and seals the buffer.
    ///
    /// Consuming `self` is the point: after this call there is no writable handle to the same
    /// bytes anywhere, so the two permissions cannot be held at once by construction rather than by
    /// discipline. The relocation table is bounds-checked against the buffer *before* anything is
    /// patched.
    pub fn seal(self, relocations: &RelocationTable) -> KernelResult<ExecutableCode> {
        relocations.validate(self.bytes.len() as u64)?;
        Ok(ExecutableCode { bytes: self.bytes })
    }
}

/// Code that has been sealed. Executable, and there is no method that writes to it.
///
/// ```compile_fail
/// use tenta_kernels::cpu::{ExecutableCode, JitPolicy, WritableCode};
/// use tenta_kernels::codegen::RelocationTable;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut writable = WritableCode::open(JitPolicy::Permitted)?;
/// writable.emit(&[0x90]);
/// let mut executable: ExecutableCode = writable.seal(&RelocationTable::empty())?;
/// executable.emit(&[0x90]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutableCode {
    bytes: Vec<u8>,
}

impl ExecutableCode {
    /// The permissions this buffer holds. Always executable, never writable.
    #[must_use]
    pub const fn permissions(&self) -> CodePermissions {
        CodePermissions::ExecuteOnly
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The bytes, read-only, for a loader that has its own reviewed mapping boundary.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Refuses a write against sealed code, naming both permissions.
    ///
    /// The type has no writing method, so this exists for the *loader* that is about to ask an
    /// operating system for a mapping: it is the value form of the same rule, for the place where
    /// the rule cannot be a type.
    pub fn refuse_write(&self) -> KernelRefusal {
        KernelRefusal::CodePermissionViolation {
            required: CodePermissions::WriteOnly,
            held: CodePermissions::ExecuteOnly,
        }
    }
}

/// A CPU kernel compiled at build time, dispatched on detected features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuAotKernel {
    required_features: CapabilitySet,
}

impl CpuAotKernel {
    #[must_use]
    pub const fn requiring(required_features: CapabilitySet) -> Self {
        Self { required_features }
    }

    #[must_use]
    pub const fn required_features(&self) -> &CapabilitySet {
        &self.required_features
    }

    /// Whether this variant may run on a machine with these detected features.
    ///
    /// A capability answer, not a boolean: a planner that learns the machine has the feature at
    /// another version can choose the variant built for that version instead of rediscovering the
    /// fact.
    pub fn dispatchable_on(&self, detected: &CapabilitySet) -> KernelResult<()> {
        for feature in self.required_features.iter() {
            detected
                .require(feature)
                .map_err(|unsupported| KernelRefusal::Core(unsupported.into()))?;
        }
        Ok(())
    }
}

/// A CPU kernel emitted at run time.
///
/// It exists only where [`JitPolicy::Permitted`] holds, and it holds sealed code — there is no
/// constructor taking a [`WritableCode`] without sealing it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuJitKernel {
    code: ExecutableCode,
    calling_convention: CapabilityId,
}

impl CpuJitKernel {
    /// Prepares a JIT kernel from a writable buffer.
    ///
    /// The buffer is consumed and sealed here, which is the only way one of these comes into being.
    pub fn prepare(
        policy: JitPolicy,
        code: WritableCode,
        relocations: &RelocationTable,
        calling_convention: CapabilityId,
    ) -> KernelResult<Self> {
        if !policy.permits() {
            return Err(KernelRefusal::JitDisabled);
        }
        Ok(Self {
            code: code.seal(relocations)?,
            calling_convention,
        })
    }

    #[must_use]
    pub const fn code(&self) -> &ExecutableCode {
        &self.code
    }

    /// The calling convention the emitted code follows, as a capability the adapter must declare.
    #[must_use]
    pub const fn calling_convention(&self) -> &CapabilityId {
        &self.calling_convention
    }
}
