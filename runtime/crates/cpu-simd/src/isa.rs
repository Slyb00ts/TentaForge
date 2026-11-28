// =============================================================================
// File: isa.rs
// Description: One-time CPU feature detection, the dispatch levels, the zero-sized tokens that prove a level was detected, and the kernel trait with its `#[target_feature]` entries.
// Example: let isa = Isa::detect(); let out = isa.dispatch(kernel); let forced = isa.restricted_to(SimdLevel::Scalar);
// =============================================================================

use std::sync::OnceLock;

/// The vector instruction sets a kernel can be written for, lowest first on each architecture.
///
/// On x86_64 the ladder is `Scalar < Avx2 < Avx512`; on aarch64 it is `Scalar < Neon`. A level of
/// the other architecture is never available.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdLevel {
    /// Plain Rust. Always available; every kernel has it and it is the executable definition the
    /// vector bodies are tested against.
    Scalar,
    /// x86_64 AVX2 (256-bit). FMA is not enabled by this level.
    Avx2,
    /// x86_64 AVX-512 F, BW, DQ and VL (512-bit), which implies AVX2.
    Avx512,
    /// aarch64 Advanced SIMD (128-bit).
    Neon,
}

impl SimdLevel {
    /// Every level, in the order [`Isa::available_levels`] reports them.
    pub const ALL: [SimdLevel; 4] = [
        SimdLevel::Scalar,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
        SimdLevel::Neon,
    ];

    /// The level's rank on its own architecture's ladder.
    const fn rank(self) -> u8 {
        match self {
            SimdLevel::Scalar => 0,
            SimdLevel::Avx2 | SimdLevel::Neon => 1,
            SimdLevel::Avx512 => 2,
        }
    }

    /// The level a short stable name ([`SimdLevel::name`]) names, compared without regard to ASCII
    /// case and surrounding whitespace.
    #[must_use]
    pub fn from_name(name: &str) -> Option<SimdLevel> {
        SimdLevel::ALL
            .into_iter()
            .find(|level| level.name().eq_ignore_ascii_case(name.trim()))
    }

    /// A short stable name for logs and evidence.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 => "avx512",
            SimdLevel::Neon => "neon",
        }
    }
}

/// The CPU features this crate looks at, as the running CPU and operating system report them.
///
/// The standard library's detection checks both the CPU (CPUID) and the operating system's saving
/// of the wider register state (XCR0 for AVX and AVX-512), so a `true` here means the instructions
/// can execute in this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct CpuFeatures {
    /// x86_64 AVX2.
    pub avx2: bool,
    /// x86_64 FMA3. No [`SimdLevel`] enables it and no [`SimdKernel`] body sees it, because the
    /// bit-exact kernels must round the product and the sum separately; only a [`FusedKernel`]
    /// (a kernel whose contract is a tolerance, not bits) gets it, through [`Isa::dispatch_fused`].
    pub fma: bool,
    /// x86_64 F16C (`VCVTPS2PH`: eight `f32` to IEEE halves with an explicit rounding mode). Its own bit:
    /// a CPU can have AVX2 without it, and the AVX2 body that converts to halves needs it.
    pub f16c: bool,
    /// x86_64 AVX-512 Foundation.
    pub avx512f: bool,
    /// x86_64 AVX-512 Byte and Word.
    pub avx512bw: bool,
    /// x86_64 AVX-512 Doubleword and Quadword.
    pub avx512dq: bool,
    /// x86_64 AVX-512 Vector Length extensions.
    pub avx512vl: bool,
    /// x86_64 AVX-512 Vector Neural Network Instructions (`VPDPBUSD`: unsigned by signed byte products summed into 32-bit lanes).
    pub avx512vnni: bool,
    /// aarch64 Advanced SIMD.
    pub neon: bool,
    /// aarch64 signed/unsigned byte dot product (`SDOT`/`UDOT`, the `asimddp` flag).
    pub dotprod: bool,
    /// aarch64 signed 8-bit integer matrix multiply (`SMMLA`, the `i8mm` flag).
    pub i8mm: bool,
}

impl CpuFeatures {
    /// Reads the running CPU's features. Called once by [`Isa::detect`].
    fn probe() -> CpuFeatures {
        #[cfg(target_arch = "x86_64")]
        {
            CpuFeatures {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512dq: std::arch::is_x86_feature_detected!("avx512dq"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                neon: false,
                dotprod: false,
                i8mm: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            CpuFeatures {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm")
                    && std::arch::is_aarch64_feature_detected!("dotprod"),
                ..CpuFeatures::default()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            CpuFeatures::default()
        }
    }

    /// Whether these features carry `level`. Pure, so it is tested on every machine.
    #[must_use]
    pub const fn supports(&self, level: SimdLevel) -> bool {
        match level {
            SimdLevel::Scalar => true,
            SimdLevel::Avx2 => cfg!(target_arch = "x86_64") && self.avx2,
            SimdLevel::Avx512 => {
                cfg!(target_arch = "x86_64")
                    && self.avx2
                    && self.avx512f
                    && self.avx512bw
                    && self.avx512dq
                    && self.avx512vl
            }
            SimdLevel::Neon => cfg!(target_arch = "aarch64") && self.neon,
        }
    }

    /// The highest level these features carry.
    #[must_use]
    pub const fn best_level(&self) -> SimdLevel {
        if self.supports(SimdLevel::Avx512) {
            SimdLevel::Avx512
        } else if self.supports(SimdLevel::Avx2) {
            SimdLevel::Avx2
        } else if self.supports(SimdLevel::Neon) {
            SimdLevel::Neon
        } else {
            SimdLevel::Scalar
        }
    }
}

/// The flag [`cap_level`] takes its value from: `scalar`, `avx2`, `avx512` or `neon`.
pub const LEVEL_CAP_FLAG: &str = "--cpu-simd-level";

/// The level the operator capped dispatch at ([`cap_level`]), read by [`Isa::configured`].
static LEVEL_CAP: OnceLock<String> = OnceLock::new();

/// Whether [`Isa::configured`] has fixed the level of this process.
static CONFIGURED: OnceLock<Isa> = OnceLock::new();

/// **Caps the SIMD level of this process** (`tenta --cpu-simd-level <level>`), before anything
/// dispatches: `scalar`, `avx2`, `avx512` or `neon`, in any ASCII case. It can only lower the level;
/// a level this CPU lacks or that is above the detected one is said once on standard error by
/// [`Isa::configured`] and the detected level stays.
///
/// # Errors
///
/// A name that is not a level, a second cap, or a cap written after the level was first read.
pub fn cap_level(written: &str) -> Result<(), String> {
    if SimdLevel::from_name(written).is_none() {
        return Err(format!(
            "{LEVEL_CAP_FLAG} {written:?} is not a known level (scalar, avx2, avx512, neon)"
        ));
    }
    if CONFIGURED.get().is_some() {
        return Err(format!(
            "{LEVEL_CAP_FLAG} is set before anything dispatches; the level is already fixed"
        ));
    }
    LEVEL_CAP
        .set(written.to_owned())
        .map_err(|_| format!("{LEVEL_CAP_FLAG} is named once"))
}

/// The detected CPU, and the level dispatch uses on it.
///
/// It has private fields and three constructors: [`Isa::detect`], which reads the CPU,
/// [`Isa::restricted_to`], which can only lower the level, and [`Isa::kernel_sets`], which can only
/// lower the level and drop optional features detection found. So the level and features an `Isa`
/// carries are always ones the CPU has, and the tokens it hands out are always backed by detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Isa {
    features: CpuFeatures,
    level: SimdLevel,
}

impl Isa {
    /// The running CPU, detected once per process.
    #[must_use]
    pub fn detect() -> Isa {
        static DETECTED: OnceLock<Isa> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            let features = CpuFeatures::probe();
            Isa {
                features,
                level: features.best_level(),
            }
        })
    }

    /// The same CPU, dispatching at `level` instead: for tests that run every kernel at every
    /// level the machine has, for A/B measurements, and for an operator cap.
    ///
    /// `None` when the CPU does not have `level`, or when `level` is above this `Isa`'s own level
    /// (a restriction never raises).
    #[must_use]
    pub fn restricted_to(self, level: SimdLevel) -> Option<Isa> {
        // `supports` already confines a level to its own architecture, so the ranks compare
        // levels of one ladder.
        (self.features.supports(level) && level.rank() <= self.level.rank()).then_some(Isa {
            features: self.features,
            level,
        })
    }

    /// The running CPU, capped by the operator's [`cap_level`] when it names a level this CPU has
    /// (fixed at the first call): the A/B switch for measurements and an operator's cap. It can
    /// only lower the level; no cap, or a higher one, leaves the detected level ([`Isa::capped_by`]).
    #[must_use]
    pub fn configured() -> Isa {
        *CONFIGURED.get_or_init(|| {
            let cap = LEVEL_CAP.get().map(String::as_str);
            let (isa, warning) = Isa::detect().cap_outcome(cap);
            if let Some(warning) = warning {
                // Once per process: this runs inside the `OnceLock` initializer.
                eprintln!("warning: {warning}");
            }
            isa
        })
    }

    /// This `Isa` restricted to the level `name` names, when it is one this `Isa` can be
    /// restricted to; otherwise unchanged. Pure, so [`Isa::configured`]'s rule is tested.
    #[must_use]
    pub fn capped_by(self, name: Option<&str>) -> Isa {
        self.cap_outcome(name).0
    }

    /// [`Isa::capped_by`] together with the warning [`Isa::configured`] prints when the value is
    /// set but is not applied: an unrecognised name, or a level this CPU lacks or that is not
    /// below the level in effect. Names are accepted in any ASCII case. The `Isa` is unchanged
    /// in every warned case; an unset value or one equal to the level in effect has no warning.
    #[must_use]
    pub fn cap_outcome(self, name: Option<&str>) -> (Isa, Option<String>) {
        let Some(name) = name else {
            return (self, None);
        };
        let Some(level) = SimdLevel::from_name(name) else {
            return (
                self,
                Some(format!(
                    "{LEVEL_CAP_FLAG} {name:?} is not a known level (scalar, avx2, avx512, neon); \
                     ignored, running at {}",
                    self.level.name()
                )),
            );
        };
        match self.restricted_to(level) {
            Some(isa) => (isa, None),
            None => (
                self,
                Some(format!(
                    "{LEVEL_CAP_FLAG} {name:?} names a level this CPU does not have or that is \
                     above the level in effect; ignored, running at {}",
                    self.level.name()
                )),
            ),
        }
    }

    /// The level [`Isa::dispatch`] runs at.
    #[must_use]
    pub const fn level(&self) -> SimdLevel {
        self.level
    }

    /// The detected features (diagnostics; a level restriction does not change them, a kernel set of
    /// [`Isa::kernel_sets`] drops the optional ones it does not dispatch with).
    #[must_use]
    pub const fn features(&self) -> CpuFeatures {
        self.features
    }

    /// Every level this `Isa` can be restricted to, lowest first. Tests iterate it to run each
    /// kernel at every level the machine has.
    pub fn available_levels(self) -> impl Iterator<Item = SimdLevel> {
        SimdLevel::ALL
            .into_iter()
            .filter(move |level| self.restricted_to(*level).is_some())
    }

    /// **Every kernel set this `Isa` can dispatch to**, lowest first: each level it can be restricted to and, at that level,
    /// each step of the optional instructions a body is written for that the CPU has: on aarch64 `scalar`, `neon`, `neon-dot`
    /// (`SDOT`) and `neon-i8mm` (`SDOT` and `SMMLA`); on x86_64 `scalar`, `avx2` (neither F16C nor FMA3), `avx2-fma` (with the
    /// F16C and FMA3 the CPU has), `avx512` (no VNNI) and `avx512-vnni`. The last is this `Isa` itself. A set only ever drops
    /// features detection found, so every token it hands out is still backed by detection. Tests run a kernel at each set to
    /// hold every body to one answer; [`Isa::kernel_set`] names a set.
    pub fn kernel_sets(self) -> impl Iterator<Item = Isa> {
        let features = self.features;
        let mut sets: Vec<Isa> = Vec::new();
        for level in self.available_levels() {
            let steps: Vec<CpuFeatures> = match level {
                SimdLevel::Scalar => vec![features],
                SimdLevel::Neon => {
                    let neon = CpuFeatures {
                        dotprod: false,
                        i8mm: false,
                        ..features
                    };
                    let dot = CpuFeatures {
                        i8mm: false,
                        ..features
                    };
                    vec![neon, dot, features]
                }
                SimdLevel::Avx2 => {
                    let plain = CpuFeatures {
                        f16c: false,
                        fma: false,
                        ..features
                    };
                    vec![plain, features]
                }
                SimdLevel::Avx512 => {
                    let plain = CpuFeatures {
                        avx512vnni: false,
                        ..features
                    };
                    vec![plain, features]
                }
            };
            for features in steps {
                let set = Isa { features, level };
                // a step the CPU does not have names the same set as the one below it
                if !sets
                    .iter()
                    .any(|seen| seen.kernel_set() == set.kernel_set())
                {
                    sets.push(set);
                }
            }
        }
        sets.into_iter()
    }

    /// The name of the kernel set this `Isa` dispatches to (see [`Isa::kernel_sets`]): `scalar`, `neon`, `neon-dot`,
    /// `neon-i8mm`, `avx2`, `avx2-fma`, `avx512` or `avx512-vnni`.
    #[must_use]
    pub const fn kernel_set(&self) -> &'static str {
        let f = self.features;
        match self.level {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Neon if f.i8mm && f.dotprod => "neon-i8mm",
            SimdLevel::Neon if f.dotprod => "neon-dot",
            SimdLevel::Neon => "neon",
            SimdLevel::Avx2 if f.fma || f.f16c => "avx2-fma",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 if f.avx512vnni => "avx512-vnni",
            SimdLevel::Avx512 => "avx512",
        }
    }

    /// The AVX2 token, when this `Isa` dispatches at AVX2 or above.
    #[must_use]
    pub fn avx2(self) -> Option<Avx2> {
        matches!(self.level, SimdLevel::Avx2 | SimdLevel::Avx512).then_some(Avx2 { _proof: () })
    }

    /// The AVX-512 token, when this `Isa` dispatches at AVX-512.
    #[must_use]
    pub fn avx512(self) -> Option<Avx512> {
        (self.level == SimdLevel::Avx512).then_some(Avx512 { _proof: () })
    }

    /// The AVX-512 token with the vector neural network instructions, when this `Isa` dispatches at AVX-512 and the CPU has `AVX512_VNNI`.
    #[must_use]
    pub fn avx512_vnni(self) -> Option<Avx512Vnni> {
        (self.level == SimdLevel::Avx512 && self.features.avx512vnni)
            .then_some(Avx512Vnni { _proof: () })
    }

    /// The AVX2-with-F16C token, when this `Isa` dispatches at AVX2 exactly (an AVX-512 level runs its
    /// own body) and the CPU has F16C.
    #[must_use]
    pub fn avx2_f16c(self) -> Option<Avx2F16c> {
        (self.level == SimdLevel::Avx2 && self.features.f16c).then_some(Avx2F16c { _proof: () })
    }

    /// The AVX2-with-FMA3 token, when this `Isa` dispatches at AVX2 or above and the CPU has FMA3:
    /// the token a [`FusedKernel`]'s AVX2 body gets.
    #[must_use]
    pub fn avx2_fma(self) -> Option<Avx2Fma> {
        (matches!(self.level, SimdLevel::Avx2 | SimdLevel::Avx512) && self.features.fma)
            .then_some(Avx2Fma { _proof: () })
    }

    /// The NEON token, when this `Isa` dispatches at NEON.
    #[must_use]
    pub fn neon(self) -> Option<Neon> {
        (self.level == SimdLevel::Neon).then_some(Neon { _proof: () })
    }

    /// The NEON-with-dot-product token, when this `Isa` dispatches at NEON and the CPU has `SDOT`.
    #[must_use]
    pub fn neon_dot(self) -> Option<NeonDot> {
        (self.level == SimdLevel::Neon && self.features.dotprod).then_some(NeonDot { _proof: () })
    }

    /// The NEON-with-matrix-multiply token, when this `Isa` dispatches at NEON and the CPU has `SMMLA` (and `SDOT`).
    #[must_use]
    pub fn neon_mm(self) -> Option<NeonMm> {
        (self.level == SimdLevel::Neon && self.features.i8mm && self.features.dotprod)
            .then_some(NeonMm { _proof: () })
    }

    /// Runs `kernel` at this `Isa`'s level and returns its output.
    ///
    /// The body for the level runs inside a `#[target_feature]` function of this crate, so an
    /// `#[inline(always)]` body is compiled with the level's instructions available.
    pub fn dispatch<K: SimdKernel>(self, kernel: K) -> K::Output {
        match self.level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 if self.features.avx512vnni => {
                let token = Avx512Vnni { _proof: () };
                // SAFETY: `enter_avx512_vnni`'s preconditions are AVX-512 F/BW/DQ/VL, AVX2 and the vector neural network instructions;
                // `self.level` is `Avx512` only when detection found the first five and `features.avx512vnni` is the detection of the last.
                unsafe { enter_avx512_vnni(kernel, token) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                let token = Avx512 { _proof: () };
                // SAFETY: `enter_avx512`'s only precondition is that the CPU executes AVX-512
                // F/BW/DQ/VL and AVX2. `self.level` is `Avx512` only when `CpuFeatures::supports`
                // found all five at detection (`Isa::detect`), and `restricted_to` never raises a
                // level.
                unsafe { enter_avx512(kernel, token) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 if self.features.f16c => {
                let token = Avx2F16c { _proof: () };
                // SAFETY: `enter_avx2_f16c`'s preconditions are AVX2 and F16C; `self.level` is `Avx2` only when
                // detection found AVX2 and `features.f16c` is the detection of the other.
                unsafe { enter_avx2_f16c(kernel, token) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => {
                let token = Avx2 { _proof: () };
                // SAFETY: `enter_avx2`'s only precondition is that the CPU executes AVX2.
                // `self.level` is `Avx2` only when detection found AVX2.
                unsafe { enter_avx2(kernel, token) }
            }
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon if self.features.i8mm && self.features.dotprod => {
                let token = NeonMm { _proof: () };
                // SAFETY: `enter_neon_mm`'s preconditions are Advanced SIMD, the byte dot product and the
                // integer matrix multiply; `self.level` is `Neon` only when detection found the first and
                // `features.i8mm` (set only with `dotprod`) is the detection of the others.
                unsafe { enter_neon_mm(kernel, token) }
            }
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon if self.features.dotprod => {
                let token = NeonDot { _proof: () };
                // SAFETY: `enter_neon_dot`'s preconditions are Advanced SIMD and the byte dot
                // product; `self.level` is `Neon` only when detection found the first and
                // `features.dotprod` is the detection of the second.
                unsafe { enter_neon_dot(kernel, token) }
            }
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => {
                let token = Neon { _proof: () };
                // SAFETY: `enter_neon`'s only precondition is that the CPU executes Advanced SIMD.
                // `self.level` is `Neon` only when detection found it.
                unsafe { enter_neon(kernel, token) }
            }
            _ => kernel.scalar(),
        }
    }
}

impl Isa {
    /// Runs a [`FusedKernel`] at this `Isa`'s level: the AVX-512 body at [`SimdLevel::Avx512`]
    /// (AVX-512F carries the fused multiply-add of its own registers), the AVX2 body at
    /// [`SimdLevel::Avx2`] when the CPU also has FMA3, the NEON body at [`SimdLevel::Neon`], and the
    /// scalar body otherwise (AVX2 without FMA3 included).
    pub fn dispatch_fused<K: FusedKernel>(self, kernel: K) -> K::Output {
        match self.level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                let token = Avx512 { _proof: () };
                // SAFETY: `enter_fused_avx512`'s only precondition is that the CPU executes AVX-512
                // F/BW/DQ/VL and AVX2; `self.level` is `Avx512` only when detection found all five.
                unsafe { enter_fused_avx512(kernel, token) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 if self.features.fma => {
                let token = Avx2Fma { _proof: () };
                // SAFETY: `enter_avx2_fma`'s only precondition is that the CPU executes AVX2 and
                // FMA3: `self.level` is `Avx2` only when detection found AVX2, and the guard reads
                // detection's FMA3.
                unsafe { enter_avx2_fma(kernel, token) }
            }
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => {
                let token = Neon { _proof: () };
                // SAFETY: `enter_fused_neon`'s only precondition is that the CPU executes Advanced
                // SIMD; `self.level` is `Neon` only when detection found it.
                unsafe { enter_fused_neon(kernel, token) }
            }
            _ => kernel.scalar(),
        }
    }
}

/// Proof that the CPU executes AVX2 and FMA3. Constructible only by this crate after detection
/// ([`Isa::avx2_fma`] and [`Isa::dispatch_fused`]).
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::Avx2Fma { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Avx2Fma {
    _proof: (),
}

impl Avx2Fma {
    /// The AVX2 token this one implies, for the loads and stores of [`crate::x86::F32x8`].
    #[must_use]
    pub const fn avx2(self) -> Avx2 {
        Avx2 { _proof: () }
    }
}

/// **A computation whose contract is a tolerance, not bits**, which may fuse a multiply and an add
/// into one rounding ([`crate::x86::F32x16::fused_mul_add`], [`Avx2Fma::f32x8_fused_mul_add`]).
///
/// Its output depends on the level it runs at (a fused body rounds once where the scalar body
/// rounds twice), so a kernel that must answer the same bits on every machine is a [`SimdKernel`],
/// never this. Within one level the bodies are as deterministic as the kernel writes them. Write
/// every body `#[inline(always)]`, as for [`SimdKernel`].
pub trait FusedKernel: Sized {
    /// What the kernel returns.
    type Output;

    /// The scalar body: the fallback where no fused level runs.
    fn scalar(self) -> Self::Output;

    /// The AVX2 body, compiled with AVX2 and FMA3.
    #[inline(always)]
    fn avx2_fma(self, token: Avx2Fma) -> Self::Output {
        let _ = token;
        self.scalar()
    }

    /// The AVX-512 body.
    #[inline(always)]
    fn avx512(self, token: Avx512) -> Self::Output {
        let _ = token;
        self.scalar()
    }

    /// The NEON body.
    #[inline(always)]
    fn neon(self, token: Neon) -> Self::Output {
        let _ = token;
        self.scalar()
    }
}

/// The fused AVX2 entry: the kernel's AVX2 body compiled with AVX2 and FMA3 enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn enter_avx2_fma<K: FusedKernel>(kernel: K, token: Avx2Fma) -> K::Output {
    kernel.avx2_fma(token)
}

/// The fused AVX-512 entry: the kernel's AVX-512 body compiled with AVX-512 F/BW/DQ/VL and AVX2
/// (AVX-512F carries the fused multiply-add of its own registers, `VFMADD*PS zmm`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn enter_fused_avx512<K: FusedKernel>(kernel: K, token: Avx512) -> K::Output {
    kernel.avx512(token)
}

/// The fused NEON entry.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn enter_fused_neon<K: FusedKernel>(kernel: K, token: Neon) -> K::Output {
    kernel.neon(token)
}

/// Proof that the CPU executes AVX2. Zero-sized, `Copy`, and constructible only by this crate after
/// detection ([`Isa::avx2`], [`Avx512::avx2`] and the dispatcher).
///
/// Code outside the crate cannot make one:
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::Avx2 { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Avx2 {
    _proof: (),
}

/// Proof that the CPU executes AVX-512 F/BW/DQ/VL and AVX2. Constructible only by this crate after
/// detection.
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::Avx512 { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Avx512 {
    _proof: (),
}

/// Proof that the CPU executes AVX-512 F/BW/DQ/VL, AVX2 and `AVX512_VNNI`. Constructible only by this crate after detection.
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::Avx512Vnni { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Avx512Vnni {
    _proof: (),
}

impl Avx512Vnni {
    /// The AVX-512 token this one implies.
    #[must_use]
    pub const fn avx512(self) -> Avx512 {
        Avx512 { _proof: () }
    }

    /// The AVX2 token this one implies.
    #[must_use]
    pub const fn avx2(self) -> Avx2 {
        Avx2 { _proof: () }
    }
}

/// Proof that the CPU executes AVX2 and F16C. Constructible only by this crate after detection.
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::Avx2F16c { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Avx2F16c {
    _proof: (),
}

impl Avx2F16c {
    /// The AVX2 token this one implies.
    #[must_use]
    pub const fn avx2(self) -> Avx2 {
        Avx2 { _proof: () }
    }
}

impl Avx512 {
    /// The AVX2 token this one implies (detection requires AVX2 for the AVX-512 level), for an
    /// AVX-512 body that falls back to its AVX2 body.
    #[must_use]
    pub const fn avx2(self) -> Avx2 {
        Avx2 { _proof: () }
    }
}

/// Proof that the CPU executes aarch64 Advanced SIMD. Constructible only by this crate after
/// detection.
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::Neon { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Neon {
    _proof: (),
}

/// Proof that the CPU executes aarch64 Advanced SIMD and the byte dot product (`SDOT`). Constructible only by this crate after detection.
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::NeonDot { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct NeonDot {
    _proof: (),
}

/// Proof that the CPU executes aarch64 Advanced SIMD, the byte dot product and the signed 8-bit integer matrix multiply (`SMMLA`). Constructible only by this crate after detection.
///
/// ```compile_fail,E0451
/// let forged = tenta_cpu_simd::NeonMm { _proof: () };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct NeonMm {
    _proof: (),
}

impl NeonMm {
    /// The byte-dot-product token this one implies.
    #[must_use]
    pub const fn dot(self) -> NeonDot {
        NeonDot { _proof: () }
    }
}

impl NeonDot {
    /// The plain NEON token this one implies.
    #[must_use]
    pub const fn neon(self) -> Neon {
        Neon { _proof: () }
    }
}

/// A computation with a mandatory scalar body and optional vector bodies.
///
/// `self` is the kernel's arguments (borrowed slices, sizes, the caller's scratch), consumed by
/// the body that runs. The default AVX-512 body is the AVX2 body, and the default AVX2 and NEON
/// bodies are the scalar one, so a kernel overrides only the levels it has written.
///
/// **Write every body `#[inline(always)]`.** The dispatcher calls it from a `#[target_feature]`
/// function; inlined there, the body and the lane methods it calls are compiled with the level's
/// instructions. A body that is not inlined is still correct (a token proves the instructions are
/// available wherever it is used), only slower.
///
/// **Bit-exact kernels** must compute every element in the same order and with the same operations
/// at every level; the lane operators are a separate `mul` and `add` and never fuse, so the same
/// expression rounds the same way in every body.
pub trait SimdKernel: Sized {
    /// What the kernel returns.
    type Output;

    /// The scalar body: always present, the executable definition the others are tested against.
    fn scalar(self) -> Self::Output;

    /// The AVX2 body.
    #[inline(always)]
    fn avx2(self, token: Avx2) -> Self::Output {
        let _ = token;
        self.scalar()
    }

    /// The AVX2 body on a CPU with F16C (the dispatcher runs it at the AVX2 level only): the plain AVX2 body by default.
    #[inline(always)]
    fn avx2_f16c(self, token: Avx2F16c) -> Self::Output {
        self.avx2(token.avx2())
    }

    /// The AVX-512 body.
    #[inline(always)]
    fn avx512(self, token: Avx512) -> Self::Output {
        self.avx2(token.avx2())
    }

    /// The AVX-512 body on a CPU with the vector neural network instructions: the plain AVX-512 body by default.
    #[inline(always)]
    fn avx512_vnni(self, token: Avx512Vnni) -> Self::Output {
        self.avx512(token.avx512())
    }

    /// The NEON body.
    #[inline(always)]
    fn neon(self, token: Neon) -> Self::Output {
        let _ = token;
        self.scalar()
    }

    /// The NEON body on a CPU with the byte dot product: the plain NEON body by default.
    #[inline(always)]
    fn neon_dot(self, token: NeonDot) -> Self::Output {
        self.neon(token.neon())
    }

    /// The NEON body on a CPU with the integer matrix multiply: the byte-dot-product body by default.
    #[inline(always)]
    fn neon_mm(self, token: NeonMm) -> Self::Output {
        self.neon_dot(token.dot())
    }
}

/// The AVX2 entry: the kernel's AVX2 body compiled with AVX2 enabled (and FMA not enabled).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn enter_avx2<K: SimdKernel>(kernel: K, token: Avx2) -> K::Output {
    kernel.avx2(token)
}

/// The AVX2 entry with F16C enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
fn enter_avx2_f16c<K: SimdKernel>(kernel: K, token: Avx2F16c) -> K::Output {
    kernel.avx2_f16c(token)
}

/// The AVX-512 entry: the kernel's AVX-512 body compiled with AVX-512 F/BW/DQ/VL and AVX2 enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
fn enter_avx512<K: SimdKernel>(kernel: K, token: Avx512) -> K::Output {
    kernel.avx512(token)
}

/// The AVX-512 entry with the vector neural network instructions enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
fn enter_avx512_vnni<K: SimdKernel>(kernel: K, token: Avx512Vnni) -> K::Output {
    kernel.avx512_vnni(token)
}

/// The NEON entry with the byte dot product and the integer matrix multiply enabled.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod,i8mm")]
fn enter_neon_mm<K: SimdKernel>(kernel: K, token: NeonMm) -> K::Output {
    kernel.neon_mm(token)
}

/// The NEON entry with the byte dot product enabled.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn enter_neon_dot<K: SimdKernel>(kernel: K, token: NeonDot) -> K::Output {
    kernel.neon_dot(token)
}

/// The NEON entry.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn enter_neon<K: SimdKernel>(kernel: K, token: Neon) -> K::Output {
    kernel.neon(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_names_are_case_insensitive_and_never_raise() {
        let isa = Isa::detect();
        let (capped, warning) = isa.cap_outcome(Some("SCALAR"));
        assert_eq!(capped.level(), SimdLevel::Scalar);
        assert!(warning.is_none());
        let (capped, warning) = isa.cap_outcome(Some(" Scalar "));
        assert_eq!(capped.level(), SimdLevel::Scalar);
        assert!(warning.is_none());
        // The level in effect is a legal cap and needs no warning.
        let (same, warning) = isa.cap_outcome(Some(isa.level().name()));
        assert_eq!(same, isa);
        assert!(warning.is_none());
        assert_eq!(isa.cap_outcome(None), (isa, None));
    }

    #[test]
    fn unrecognised_or_unavailable_cap_warns_and_keeps_the_level() {
        let isa = Isa::detect();
        let scalar = isa.restricted_to(SimdLevel::Scalar).unwrap();
        let (kept, warning) = isa.cap_outcome(Some("avx-512"));
        assert_eq!(kept, isa);
        let warning = warning.expect("typo warns");
        assert!(warning.contains("avx-512") && warning.contains(isa.level().name()));
        // A level above the one in effect cannot raise it.
        for level in SimdLevel::ALL {
            let (kept, warning) = scalar.cap_outcome(Some(level.name()));
            assert_eq!(kept.level(), SimdLevel::Scalar);
            assert_eq!(warning.is_some(), level != SimdLevel::Scalar);
        }
        // `capped_by` keeps its behaviour.
        assert_eq!(isa.capped_by(Some("bogus")), isa);
    }

    /// `a × b + c` at a level: one rounding on the fused vector levels, two on the scalar one.
    struct MulAdd {
        a: f32,
        b: f32,
        c: f32,
    }

    impl FusedKernel for MulAdd {
        type Output = f32;

        fn scalar(self) -> f32 {
            self.a * self.b + self.c
        }

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        fn avx2_fma(self, token: Avx2Fma) -> f32 {
            let splat = |value| token.avx2().f32x8_splat(value);
            token
                .f32x8_fused_mul_add(splat(self.a), splat(self.b), splat(self.c))
                .to_array()[0]
        }

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        fn avx512(self, token: Avx512) -> f32 {
            token
                .f32x16_splat(self.a)
                .fused_mul_add(token.f32x16_splat(self.b), token.f32x16_splat(self.c))
                .to_array()[0]
        }
    }

    /// **A fused kernel rounds once on AVX-512 and on AVX2 with FMA3, twice on the scalar body**:
    /// `(1 + 2^-12)^2 - (1 + 2^-11)` is `2^-24` fused and a multiple of `2^-23` unfused.
    #[test]
    fn a_fused_kernel_fuses_only_where_the_cpu_has_it() {
        let a = 1.0 + f32::EPSILON * 2048.0;
        let kernel = || MulAdd {
            a,
            b: a,
            c: -(1.0 + f32::EPSILON * 4096.0),
        };
        let fused = a.mul_add(a, -(1.0 + f32::EPSILON * 4096.0));
        assert_eq!(fused, f32::EPSILON / 2.0);
        let isa = Isa::detect();
        for level in isa.available_levels() {
            let at = isa.restricted_to(level).expect("an available level");
            let got = at.dispatch_fused(kernel());
            let fuses = match level {
                SimdLevel::Avx512 => true,
                SimdLevel::Avx2 => at.avx2_fma().is_some(),
                _ => false,
            };
            if fuses {
                assert_eq!(got.to_bits(), fused.to_bits(), "{}", level.name());
            } else {
                assert_eq!(
                    got.to_bits(),
                    kernel().scalar().to_bits(),
                    "{}",
                    level.name()
                );
                assert_ne!(got.to_bits(), fused.to_bits(), "{}", level.name());
            }
        }
        // the token follows the level and the CPU's FMA3
        let scalar = isa.restricted_to(SimdLevel::Scalar).expect("scalar");
        assert!(scalar.avx2_fma().is_none());
    }

    #[test]
    fn scalar_is_always_available_and_first() {
        let isa = Isa::detect();
        assert_eq!(isa.available_levels().next(), Some(SimdLevel::Scalar));
        let scalar = isa.restricted_to(SimdLevel::Scalar).unwrap();
        assert_eq!(scalar.level(), SimdLevel::Scalar);
        assert!(scalar.avx2().is_none() && scalar.avx512().is_none() && scalar.neon().is_none());
    }

    #[test]
    fn an_unknown_level_is_refused_when_written() {
        let refused = cap_level("avx-512").expect_err("not a level");
        assert!(refused.contains(LEVEL_CAP_FLAG), "{refused}");
    }

    #[test]
    fn detection_is_stable_and_best_level_is_the_default() {
        let isa = Isa::detect();
        assert_eq!(isa, Isa::detect());
        assert_eq!(isa.level(), isa.features().best_level());
        assert_eq!(isa.available_levels().last(), Some(isa.level()));
    }

    #[test]
    fn a_restriction_never_raises_the_level() {
        let isa = Isa::detect();
        let scalar = isa.restricted_to(SimdLevel::Scalar).unwrap();
        for level in SimdLevel::ALL {
            if level != SimdLevel::Scalar {
                assert!(scalar.restricted_to(level).is_none(), "{level:?}");
            }
        }
        if let Some(avx2) = isa.restricted_to(SimdLevel::Avx2) {
            assert!(avx2.restricted_to(SimdLevel::Avx512).is_none());
            assert!(avx2.avx2().is_some() && avx2.avx512().is_none());
        }
    }

    #[test]
    fn the_ladder_follows_the_features() {
        let none = CpuFeatures::default();
        assert_eq!(none.best_level(), SimdLevel::Scalar);
        let partial_avx512 = CpuFeatures {
            avx2: true,
            avx512f: true,
            avx512bw: true,
            avx512dq: true,
            ..CpuFeatures::default()
        };
        // Without VL the AVX-512 level is refused; AVX2 remains (on x86_64).
        assert!(!partial_avx512.supports(SimdLevel::Avx512));
        let full = CpuFeatures {
            avx512vl: true,
            ..partial_avx512
        };
        if cfg!(target_arch = "x86_64") {
            assert_eq!(partial_avx512.best_level(), SimdLevel::Avx2);
            assert_eq!(full.best_level(), SimdLevel::Avx512);
            assert!(!CpuFeatures { neon: true, ..none }.supports(SimdLevel::Neon));
        } else {
            assert_eq!(full.best_level(), SimdLevel::Scalar);
        }
        // AVX-512 without AVX2 is not a level this crate dispatches to.
        let no_avx2 = CpuFeatures {
            avx2: false,
            ..full
        };
        assert!(!no_avx2.supports(SimdLevel::Avx512));
    }

    #[test]
    fn a_configured_cap_only_lowers_the_level() {
        let isa = Isa::detect();
        assert_eq!(isa.capped_by(None), isa);
        assert_eq!(isa.capped_by(Some("bogus")), isa);
        assert_eq!(isa.capped_by(Some("scalar")).level(), SimdLevel::Scalar);
        let scalar = isa.restricted_to(SimdLevel::Scalar).unwrap();
        for level in SimdLevel::ALL {
            assert_eq!(SimdLevel::from_name(level.name()), Some(level));
            // A cap above the current level never raises it.
            assert_eq!(scalar.capped_by(Some(level.name())), scalar);
            let capped = isa.capped_by(Some(level.name()));
            assert_eq!(
                capped == isa,
                isa.restricted_to(level).is_none() || level == isa.level()
            );
        }
        assert_eq!(Isa::configured().features(), isa.features());
    }

    struct Which;
    impl SimdKernel for Which {
        type Output = SimdLevel;
        fn scalar(self) -> SimdLevel {
            SimdLevel::Scalar
        }
        #[inline(always)]
        fn avx2(self, _: Avx2) -> SimdLevel {
            SimdLevel::Avx2
        }
        #[inline(always)]
        fn avx512(self, _: Avx512) -> SimdLevel {
            SimdLevel::Avx512
        }
        #[inline(always)]
        fn neon(self, _: Neon) -> SimdLevel {
            SimdLevel::Neon
        }
    }

    #[test]
    fn dispatch_runs_the_body_of_the_level() {
        for level in Isa::detect().available_levels() {
            let isa = Isa::detect().restricted_to(level).unwrap();
            assert_eq!(isa.dispatch(Which), level);
        }
    }

    /// Which body a [`SimdKernel`] runs, down to the optional instructions.
    struct WhichSet;
    impl SimdKernel for WhichSet {
        type Output = &'static str;
        fn scalar(self) -> &'static str {
            "scalar"
        }
        #[inline(always)]
        fn avx2(self, _: Avx2) -> &'static str {
            "avx2"
        }
        #[inline(always)]
        fn avx2_f16c(self, _: Avx2F16c) -> &'static str {
            "avx2-fma"
        }
        #[inline(always)]
        fn avx512(self, _: Avx512) -> &'static str {
            "avx512"
        }
        #[inline(always)]
        fn avx512_vnni(self, _: Avx512Vnni) -> &'static str {
            "avx512-vnni"
        }
        #[inline(always)]
        fn neon(self, _: Neon) -> &'static str {
            "neon"
        }
        #[inline(always)]
        fn neon_dot(self, _: NeonDot) -> &'static str {
            "neon-dot"
        }
        #[inline(always)]
        fn neon_mm(self, _: NeonMm) -> &'static str {
            "neon-i8mm"
        }
    }

    /// **Every kernel set runs its own body**: the sets start at the scalar body, end at the detected one, carry distinct
    /// names, and each dispatches to the body its name says (the AVX2 set with F16C is the one named `avx2-fma`).
    #[test]
    fn every_kernel_set_runs_its_own_body() {
        let isa = Isa::detect();
        let sets: Vec<Isa> = isa.kernel_sets().collect();
        assert_eq!(sets.first().map(Isa::kernel_set), Some("scalar"));
        assert_eq!(sets.last().map(Isa::kernel_set), Some(isa.kernel_set()));
        for (n, set) in sets.iter().enumerate() {
            assert!(
                sets[..n]
                    .iter()
                    .all(|seen| seen.kernel_set() != set.kernel_set()),
                "{} twice",
                set.kernel_set()
            );
            let ran = set.dispatch(WhichSet);
            // an AVX2 CPU without F16C runs the plain AVX2 body in its `avx2-fma` set
            let expected = if set.kernel_set() == "avx2-fma" && !set.features().f16c {
                "avx2"
            } else {
                set.kernel_set()
            };
            assert_eq!(ran, expected);
        }
        if cfg!(target_arch = "aarch64") && isa.features().i8mm {
            assert_eq!(sets.len(), 4, "scalar, neon, neon-dot, neon-i8mm");
        }
    }

    struct OnlyScalar;
    impl SimdKernel for OnlyScalar {
        type Output = u8;
        fn scalar(self) -> u8 {
            7
        }
    }

    #[test]
    fn missing_bodies_fall_back_to_scalar() {
        for level in Isa::detect().available_levels() {
            assert_eq!(
                Isa::detect()
                    .restricted_to(level)
                    .unwrap()
                    .dispatch(OnlyScalar),
                7
            );
        }
    }
}
