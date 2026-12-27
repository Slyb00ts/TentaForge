// =============================================================================
// File: builder.rs
// Description: Typed PTX kernel builder. Registers are allocated by class and declared once at the
//              top; kernel parameters define the kernarg layout the descriptor carries, so the text
//              and the descriptor cannot disagree.
// Example: let mut k = KernelBuilder::new(Target::Sm121a, "add_f32"); k.param("n", ArgKind::U32)?;
// =============================================================================

use std::fmt::{self, Write as _};

use super::validate::{RoundingViolation, check_rounding};
use crate::kernel::{ArgKind, KernArg, KernelBounds, ModuleImage, PtxKernelDescriptor, Target};

/// A PTX register class and its textual prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegClass {
    Pred,
    B16,
    B32,
    B64,
    F32,
    F64,
}

impl RegClass {
    const ALL: [Self; 6] = [
        Self::Pred,
        Self::B16,
        Self::B32,
        Self::B64,
        Self::F32,
        Self::F64,
    ];

    const fn slot(self) -> usize {
        match self {
            Self::Pred => 0,
            Self::B16 => 1,
            Self::B32 => 2,
            Self::B64 => 3,
            Self::F32 => 4,
            Self::F64 => 5,
        }
    }

    const fn prefix(self) -> &'static str {
        match self {
            Self::Pred => "%p",
            Self::B16 => "%h",
            Self::B32 => "%r",
            Self::B64 => "%rd",
            Self::F32 => "%f",
            Self::F64 => "%fd",
        }
    }

    const fn decl(self) -> &'static str {
        match self {
            Self::Pred => ".pred",
            Self::B16 => ".b16",
            Self::B32 => ".b32",
            Self::B64 => ".b64",
            Self::F32 => ".f32",
            Self::F64 => ".f64",
        }
    }
}

/// One allocated register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reg {
    class: RegClass,
    index: u32,
}

impl Reg {
    #[must_use]
    pub const fn class(self) -> RegClass {
        self.class
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.class.prefix(), self.index)
    }
}

/// Why a kernel could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmitError {
    /// A kernel, parameter or label name that is not a PTX identifier.
    BadName(String),
    DuplicateParam(String),
    DuplicateLabel(String),
    /// A body line with a NUL, a carriage return or a non-ASCII byte: it would be cut or altered on
    /// its way to the driver while the fingerprint still covers all of it.
    BadText(usize),
    UnknownParam(String),
    /// `max_threads` of zero or above the 1,024 a block may hold.
    BadMaxThreads(u32),
    /// A float arithmetic instruction without a rounding modifier (ADR-0059, decision 6).
    MissingRounding(RoundingViolation),
    /// An instruction form the builder's target does not have (ADR-0059, decision 5).
    UnsupportedOnTarget {
        target: Target,
        what: &'static str,
    },
    /// An operand register of the wrong class for the instruction.
    BadOperand(&'static str),
    /// More shared memory a block than the target's cards give ([`Target::most_shared`]): the driver would refuse the module.
    TooMuchShared {
        target: Target,
        bytes: u32,
    },
}

/// A finished kernel: the module image and the descriptor that goes with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxKernel {
    pub image: ModuleImage,
    pub descriptor: PtxKernelDescriptor,
}

/// **Text a kernel runs ahead of its own work, with parameters of its own**: a pair's all-reduce run by the norm that
/// reads its sums (`crate::tp::exchange`). Its text is one scope with registers of its own (they shadow the kernel's
/// within it), reads its parameters by name and the kernel's own where it names them, and may branch to the kernel's
/// `quit` label, which [`KernelBuilder::finish`] places at the kernel's end, to leave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelPrelude {
    /// The prelude's own parameters, declared after the kernel's.
    pub params: Vec<(String, ArgKind)>,
    /// The scope's PTX text.
    pub text: String,
}

/// Builds the PTX text of one `.entry`.
#[derive(Debug)]
pub struct KernelBuilder {
    target: Target,
    name: String,
    params: Vec<KernArg>,
    counts: [u32; 6],
    body: Vec<String>,
    max_threads: u32,
    min_ctas: u32,
    static_shared_bytes: u32,
    max_dynamic_shared_bytes: u32,
    shared_align: u32,
    max_local_bytes: u32,
    max_registers: Option<u32>,
    exact_block: Option<[u32; 3]>,
    labels: Vec<String>,
    /// Whether a prelude may branch to the `quit` label at the kernel's end ([`Self::prelude`]).
    quits: bool,
}

fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl KernelBuilder {
    /// A kernel named `name` for `target`, written for blocks of up to 1,024 threads.
    ///
    /// # Errors
    /// [`EmitError::BadName`] when `name` is not a PTX identifier.
    pub fn new(target: Target, name: &str) -> Result<Self, EmitError> {
        if !is_identifier(name) {
            return Err(EmitError::BadName(name.to_string()));
        }
        Ok(Self {
            target,
            name: name.to_string(),
            params: Vec::new(),
            counts: [0; 6],
            body: Vec::new(),
            max_threads: 1024,
            min_ctas: 0,
            static_shared_bytes: 0,
            max_dynamic_shared_bytes: 0,
            shared_align: 16,
            max_local_bytes: 0,
            max_registers: None,
            exact_block: None,
            labels: Vec::new(),
            quits: false,
        })
    }

    #[must_use]
    pub const fn target(&self) -> Target {
        self.target
    }

    /// Declares `.minnctapersm`: blocks a multiprocessor should hold at once, which bounds the registers a thread may use.
    pub fn min_ctas(&mut self, blocks: u32) -> &mut Self {
        self.min_ctas = blocks;
        self
    }

    /// Declares `.maxntid` (threads per block the kernel is written for).
    ///
    /// # Errors
    /// [`EmitError::BadMaxThreads`] for zero or more than 1,024.
    pub fn max_threads(&mut self, threads: u32) -> Result<&mut Self, EmitError> {
        if threads == 0 || threads > 1024 {
            return Err(EmitError::BadMaxThreads(threads));
        }
        self.max_threads = threads;
        Ok(self)
    }

    /// Declares a static shared array `smem` of `bytes` (16-byte aligned) and the dynamic maximum. With no static array
    /// and a dynamic maximum, `smem` is the launch's dynamic shared memory (`.extern .shared`), which may exceed 48 KB.
    pub fn shared(&mut self, static_bytes: u32, max_dynamic_bytes: u32) -> &mut Self {
        self.static_shared_bytes = static_bytes;
        self.max_dynamic_shared_bytes = max_dynamic_bytes;
        self
    }

    /// Aligns the shared memory to more than the 16 bytes of a piece: a swizzled box of a tensor map asks for 128.
    pub fn shared_align(&mut self, bytes: u32) -> &mut Self {
        self.shared_align = bytes;
        self
    }

    /// Declares that the kernel is written for exactly this block shape: `.maxntid` becomes its volume and
    /// the descriptor refuses any other shape at launch.
    ///
    /// # Errors
    /// [`EmitError::BadMaxThreads`] when the shape is empty or larger than a block may be.
    pub fn exact_block(&mut self, block: [u32; 3]) -> Result<&mut Self, EmitError> {
        let volume = block.iter().map(|&v| u64::from(v)).product::<u64>();
        if volume == 0 || volume > 1024 || block[2] > 64 {
            return Err(EmitError::BadMaxThreads(
                u32::try_from(volume.min(u64::from(u32::MAX))).unwrap_or(u32::MAX),
            ));
        }
        self.max_threads = u32::try_from(volume).unwrap_or(1024);
        self.exact_block = Some(block);
        Ok(self)
    }

    /// Bounds the per-thread local memory (spill) a load may report; the default is zero.
    pub fn max_local_bytes(&mut self, bytes: u32) -> &mut Self {
        self.max_local_bytes = bytes;
        self
    }

    /// Bounds the registers per thread a load may report. A bound for the driver to check, not a
    /// `.maxnreg` directive: the kernel is compiled as written and fails at load if it outgrows it.
    pub fn max_registers(&mut self, registers: u32) -> &mut Self {
        self.max_registers = Some(registers);
        self
    }

    /// Appends a kernel parameter.
    ///
    /// # Errors
    /// A bad or duplicate name.
    pub fn param(&mut self, name: &str, kind: ArgKind) -> Result<&mut Self, EmitError> {
        if !is_identifier(name) {
            return Err(EmitError::BadName(name.to_string()));
        }
        if self.params.iter().any(|p| p.name == name) {
            return Err(EmitError::DuplicateParam(name.to_string()));
        }
        self.params.push(KernArg {
            name: name.to_string(),
            kind,
        });
        Ok(self)
    }

    /// Allocates a fresh register of `class`.
    pub fn reg(&mut self, class: RegClass) -> Reg {
        let index = self.counts[class.slot()];
        self.counts[class.slot()] += 1;
        Reg { class, index }
    }

    /// Loads parameter `name` into a new register (`B32` for 32-bit kinds, `B64` otherwise), or of a map its address.
    ///
    /// # Errors
    /// [`EmitError::UnknownParam`].
    pub fn ld_param(&mut self, name: &str) -> Result<Reg, EmitError> {
        let kind = self
            .params
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.kind)
            .ok_or_else(|| EmitError::UnknownParam(name.to_string()))?;
        let (class, ty) = match kind {
            ArgKind::U32 => (RegClass::B32, "u32"),
            ArgKind::F32 => (RegClass::F32, "f32"),
            ArgKind::U64 | ArgKind::Ptr => (RegClass::B64, "u64"),
            ArgKind::Map => {
                let r = self.reg(RegClass::B64);
                self.line(format!("cvta.param.u64 {r}, {name};"));
                return Ok(r);
            }
        };
        let r = self.reg(class);
        self.line(format!("ld.param.{ty} {r}, [{name}];"));
        Ok(r)
    }

    /// Appends one instruction or directive line.
    pub fn line(&mut self, text: impl Into<String>) -> &mut Self {
        self.body.push(text.into());
        self
    }

    /// **Runs `prelude` here** ([`KernelPrelude`]): its parameters declared after the kernel's own, its text appended,
    /// and the `quit` label it may branch to placed at the kernel's end.
    ///
    /// # Errors
    /// A parameter name the kernel already has, or one that is not a PTX identifier.
    pub fn prelude(&mut self, prelude: &KernelPrelude) -> Result<&mut Self, EmitError> {
        for (name, kind) in &prelude.params {
            self.param(name, *kind)?;
        }
        if self.labels.iter().any(|l| l == "quit") {
            return Err(EmitError::DuplicateLabel("quit".into()));
        }
        self.labels.push("quit".into());
        self.body.push(prelude.text.clone());
        self.quits = true;
        Ok(self)
    }

    /// Appends a label.
    ///
    /// # Errors
    /// [`EmitError::BadName`].
    pub fn label(&mut self, name: &str) -> Result<&mut Self, EmitError> {
        if !is_identifier(name) {
            return Err(EmitError::BadName(name.to_string()));
        }
        if self.labels.iter().any(|l| l == name) {
            return Err(EmitError::DuplicateLabel(name.to_string()));
        }
        self.labels.push(name.to_string());
        self.body.push(format!("{name}:"));
        Ok(self)
    }

    /// Writes the text, checks it and returns the kernel with its descriptor.
    ///
    /// # Errors
    /// [`EmitError::MissingRounding`] for the first float instruction without a rounding modifier,
    /// [`EmitError::UnsupportedOnTarget`] for a `vote` or `shfl` without `.sync`, and
    /// [`EmitError::TooMuchShared`] for a block that the target's cards do not hold.
    pub fn finish(mut self) -> Result<PtxKernel, EmitError> {
        let target = self.target;
        let asked = [self.static_shared_bytes, self.max_dynamic_shared_bytes];
        for (bytes, most) in asked.into_iter().zip(target.most_shared()) {
            if bytes > most {
                return Err(EmitError::TooMuchShared { target, bytes });
            }
        }
        if self.quits {
            self.body.push("quit:".into());
            self.body.push("ret;".into());
        }
        // An Ada card shares the Ampere profile's text, except in a kernel that holds an FP8 instruction
        // (`mma.sync ... e4m3`, `cvt ... e4m3x2`): those need `.target sm_89` and PTX 8.4, so only such a kernel
        // moves, and every other sm_89 kernel keeps its bytes (and its pinned hash).
        let fp8 = self.target == Target::Sm89
            && self.body.iter().any(|l| {
                l.contains("e4m3")
                    && (l.trim_start().starts_with("mma.sync") || l.trim_start().starts_with("cvt"))
            });
        let (major, minor) = if fp8 {
            (8, 4)
        } else {
            self.target.ptx_version()
        };
        let target_name = if fp8 { "sm_89" } else { self.target.name() };
        let mut t = String::new();
        let _ = writeln!(t, "// generated by tenta-backend-nvidia (ADR-0059)");
        let _ = writeln!(t, ".version {major}.{minor}");
        let _ = writeln!(t, ".target {target_name}");
        let _ = writeln!(t, ".address_size 64\n");
        if self.static_shared_bytes == 0 && self.max_dynamic_shared_bytes > 0 {
            // dynamic shared memory (past the 48 KB a static array may take): the launch names its size
            let align = self.shared_align;
            let _ = writeln!(t, ".extern .shared .align {align} .b8 smem[];\n");
        }
        let _ = write!(t, ".visible .entry {}(", self.name);
        for (i, p) in self.params.iter().enumerate() {
            let sep = if i == 0 { "" } else { "," };
            let _ = write!(t, "{sep}\n    .param {} {}", p.kind.ptx_type(), p.name);
            if p.kind == ArgKind::Map {
                let _ = write!(t, "[{}]", p.kind.size());
            }
        }
        let _ = writeln!(t, "\n)");
        let _ = writeln!(t, ".maxntid {}, 1, 1", self.max_threads);
        if self.min_ctas > 0 {
            let _ = writeln!(t, ".minnctapersm {}", self.min_ctas);
        }
        let _ = writeln!(t, "{{");
        for class in RegClass::ALL {
            let n = self.counts[class.slot()];
            if n > 0 {
                let _ = writeln!(t, "    .reg {} {}<{n}>;", class.decl(), class.prefix());
            }
        }
        if self.static_shared_bytes > 0 {
            let _ = writeln!(
                t,
                "    .shared .align {} .b8 smem[{}];",
                self.shared_align, self.static_shared_bytes
            );
        }
        for l in &self.body {
            if l.ends_with(':') {
                let _ = writeln!(t, "{l}");
            } else {
                let _ = writeln!(t, "    {l}");
            }
        }
        let _ = writeln!(t, "}}");
        if let Some(i) = self
            .body
            .iter()
            .position(|l| !l.is_ascii() || l.contains(['\0', '\r']))
        {
            return Err(EmitError::BadText(i));
        }
        check_rounding(&t).map_err(EmitError::MissingRounding)?;
        // the forms without `.sync` went with sm_70, and only the driver says so
        let unmasked = |op: &str| {
            let form = op.strip_prefix("vote.").or(op.strip_prefix("shfl."));
            form.is_some_and(|form| !form.is_empty() && !form.starts_with("sync."))
        };
        if t.split_whitespace().any(unmasked) {
            return Err(EmitError::UnsupportedOnTarget {
                target,
                what: "a vote or shfl without .sync",
            });
        }
        let image = ModuleImage::new(t);
        let descriptor = PtxKernelDescriptor::new(
            self.name,
            self.target,
            self.params,
            KernelBounds {
                max_threads: self.max_threads,
                static_shared_bytes: self.static_shared_bytes,
                max_dynamic_shared_bytes: self.max_dynamic_shared_bytes,
                max_local_bytes: self.max_local_bytes,
                max_registers: self.max_registers,
                exact_block: self.exact_block,
            },
            &image,
        );
        Ok(PtxKernel { image, descriptor })
    }
}
