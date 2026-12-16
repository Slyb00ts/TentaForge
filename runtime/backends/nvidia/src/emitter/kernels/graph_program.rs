// =============================================================================
// File: graph_program.rs
// Description: The tensor-graph kernels of the NVIDIA backend (TF-P02-080 NV-1, ADR-0045): the onnx-graph v1
//              operators Conv, MaxPool, Relu, Sigmoid, Add and the index-table gather that serves Resize, Transpose,
//              Reshape and Identity, on binary32, with the host tables the gathers read.
// Example: graph_program::conv_f32(Target::Sm86)?
// =============================================================================

//! **Bit for bit with the CPU backend's `graph_kernels`**, the oracle of the other backends (the AMD graph programs
//! are held to the same), but for a pointwise Conv whose sum the target's table splits into parts
//! ([`pointwise_split`]): its parts change the order of the sum, within the Conv's `dot-bound` class. Every kernel gives
//! one thread one output element.
//!
//! - **Conv** accumulates `acc = f32(acc + f32(x · w))` from `+0.0`, over the channels of the output's group, the
//!   kernel rows, the kernel columns (that order), then `acc + bias`; a padding position is the product `+0.0 · w`
//!   (so an infinite or NaN weight at a border still gives NaN). Never a fused multiply-add: the products and sums
//!   carry `.rn` and are separate instructions. Denormals are kept (no `.ftz`).
//! - **MaxPool** scans the window row-major, skips padding, a NaN makes the result the canonical NaN, the first of
//!   equal values wins.
//! - **Relu** is `x` if `x > 0` or NaN, else `+0.0`.
//! - **Sigmoid** is `1 / (1 + exp(-x))` through a split `exp` (`n·ln2` removed in two parts, a degree-7 polynomial, the
//!   power of two applied in two exact factors) and a correctly rounded division: within a few ulps of the reference's
//!   binary64 sequence, not its bits (class `ulp4-or-flush`, ADR-0045 / the S6 packet).
//! - **Gather** reads `src[T0[c0] + T1[c1] + T2[c2] + T3[c3]]` for the output coordinate `(c0..c3)` through four
//!   host-built index tables (an index already multiplied by its input stride); Resize, Transpose, Reshape and
//!   Identity are tables, Add reads two gathers.
//!
//! Every extent, offset and element count is below 2³⁰ ([`ELEMENT_LIMIT`]), so the 32-bit index arithmetic cannot wrap;
//! a split's parts are `parts` copies of the output, so its launch keeps `parts * total` below 2³² (the plugin refuses
//! one past it).

use super::graph_conv_mma::{ConvTail, TailInput};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Threads of every graph kernel's block.
pub const GRAPH_KERNEL_BLOCK: u32 = 256;

/// The largest element count, extent or element offset of a graph kernel, exclusive: 2³⁰.
pub const ELEMENT_LIMIT: u64 = 1 << 30;

/// The launch of a kernel over `total` outputs.
///
/// # Errors
/// A zero count or one at or past [`ELEMENT_LIMIT`].
pub fn launch_config(total: u64) -> Result<LaunchConfig, GraphKernelError> {
    if total == 0 || total >= ELEMENT_LIMIT {
        return Err(GraphKernelError::Extent);
    }
    Ok(LaunchConfig {
        grid: [
            u32::try_from(total.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)))
                .map_err(|_| GraphKernelError::Extent)?,
            1,
            1,
        ],
        block: [GRAPH_KERNEL_BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Why a shape cannot be given to a graph kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphKernelError {
    /// An extent or count that is zero, or at or past [`ELEMENT_LIMIT`].
    Extent,
    /// A rank past four, or a permutation, broadcast or scale list that does not fit the shapes.
    Shape,
}

impl std::fmt::Display for GraphKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Extent => "a graph kernel extent or count is zero or at or past 2^30",
            Self::Shape => "shapes a graph kernel does not take",
        })
    }
}

impl std::error::Error for GraphKernelError {}

fn r32(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B32)
}

fn rd(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B64)
}

fn f32r(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F32)
}

fn pred(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::Pred)
}

fn setup(
    name: &str,
    target: Target,
    pointers: &[&str],
    words: &[&str],
) -> Result<KernelBuilder, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([GRAPH_KERNEL_BLOCK, 1, 1])?;
    for p in pointers {
        k.param(p, ArgKind::Ptr)?;
    }
    for w in words {
        k.param(w, ArgKind::U32)?;
    }
    Ok(k)
}

/// A Conv kernel's builder: named `plain`, or as its `tail` says, with the suffix of `widths` ([`conv_operands`]); pointers `x w bias out`,
/// then `tin{k}` for each tail input that is not the Conv's result; words [`CONV_WORDS`].
fn conv_setup(
    plain: &str,
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<KernelBuilder, EmitError> {
    let mut pointers = vec![
        "x".to_owned(),
        "w".to_owned(),
        "bias".to_owned(),
        "out".to_owned(),
    ];
    if let Some(tail) = tail {
        for (which, class) in tail.inputs.iter().enumerate() {
            if *class != TailInput::Conv {
                pointers.push(format!("tin{which}"));
            }
        }
    }
    let pointer_refs: Vec<&str> = pointers.iter().map(String::as_str).collect();
    setup(
        &stored_name(
            tail.map_or(plain, |tail| tail.name.as_str()),
            widths,
            conv_operands(tail),
        )?,
        target,
        &pointer_refs,
        &CONV_WORDS,
    )
}

/// **The activation operands of a Conv kernel with `tail`, in the order its widths are given**: `x`, `out`, then the tail's inputs that are
/// not the Conv's result (`tin{k}`, ascending `k`). Weights and bias are no activation.
#[must_use]
pub fn conv_operands(tail: Option<&ConvTail>) -> usize {
    2 + tail.map_or(0, |tail| {
        tail.inputs
            .iter()
            .filter(|class| **class != TailInput::Conv)
            .count()
    })
}

/// **The activation operands of a MatMul kernel with `tail`, in the order its widths are given**: the two operands, `out`, then the tail's
/// inputs that are not the product (`tin{k}`, ascending `k`).
#[must_use]
pub fn matmul_operands(tail: Option<&ConvTail>) -> usize {
    1 + conv_operands(tail)
}

/// The widths of a kernel's tail inputs: `widths` past its first `first` operands.
pub(crate) fn tail_inputs(widths: &[Stored], first: usize) -> &[Stored] {
    widths.get(first..).unwrap_or(&[])
}

/// The width of tail input `which` of a kernel whose tail inputs' widths start at `first` of `widths`.
pub(crate) fn tail_width(tail: &ConvTail, which: usize, widths: &[Stored], first: usize) -> Stored {
    let before = tail.inputs[..which.min(tail.inputs.len())]
        .iter()
        .filter(|class| **class != TailInput::Conv)
        .count();
    width_of(widths, first + before)
}

/// The global output index of a thread; `ret` past `total`.
fn thread_index(k: &mut KernelBuilder, total: Reg) -> Reg {
    let (tid, idx, past) = (r32(k), r32(k), pred(k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {idx}, {GRAPH_KERNEL_BLOCK}, {tid};"
    ));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    idx
}

/// `addr = base + 4 · index`.
fn element_address(k: &mut KernelBuilder, base: Reg, index: Reg) -> Reg {
    stored_address(k, base, index, Stored::F32)
}

/// **The width a graph activation is stored in** (the ADR-0045 amendment of 2026-12-02, stored width): a tensor the arena holds
/// between two steps is `binary32` or `binary16`. Every sum stays `f32`: a kernel widens what it loads (exactly, `cvt.f32.f16`),
/// computes as it does on `binary32` in its fixed order, and rounds once where it stores (the value clamped to `±65504` first, a NaN
/// kept, as the one-term matrix-unit road's operands, then `cvt.rn.f16.f32`). A kernel whose every activation is [`Stored::F32`] is
/// the `binary32` kernel, text for text and under its own name.
///
/// Every emitter takes the widths of its **activation** operands (a graph value read or written per element: never a weight, a bias,
/// an index table, a byte or an integer tensor) as a slice in an order its documentation states; a width the slice leaves out is
/// [`Stored::F32`], so `&[]` is the `binary32` kernel. A kernel with any [`Stored::F16`] operand is named with the suffix
/// [`stored_suffix`] gives, one letter an operand, so two variants never share an entry name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Stored {
    /// `binary32`, four bytes an element.
    #[default]
    F32,
    /// `binary16`, two bytes an element.
    F16,
}

impl Stored {
    /// The bytes an element takes.
    #[must_use]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// The letter of the width in a kernel's name: `f` or `h`.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::F32 => 'f',
            Self::F16 => 'h',
        }
    }
}

/// The width of activation operand `at` of `widths` ([`Stored::F32`] past the slice's end).
pub(crate) fn width_of(widths: &[Stored], at: usize) -> Stored {
    widths.get(at).copied().unwrap_or_default()
}

/// **The suffix of a kernel of `operands` activation operands stored at `widths`**: empty where every width is [`Stored::F32`] (the
/// `binary32` kernel keeps its name), else `_s` and one letter an operand ([`Stored::letter`]) in the kernel's order.
///
/// # Errors
/// [`EmitError::BadOperand`] for more widths than the kernel has activation operands.
pub fn stored_suffix(widths: &[Stored], operands: usize) -> Result<String, EmitError> {
    if widths.len() > operands {
        return Err(EmitError::BadOperand(
            "more stored widths than the kernel's activation operands",
        ));
    }
    if widths.iter().all(|w| *w == Stored::F32) {
        return Ok(String::new());
    }
    Ok(std::iter::once("_s".to_owned())
        .chain((0..operands).map(|at| width_of(widths, at).letter().to_string()))
        .collect())
}

/// `name` with the suffix of [`stored_suffix`].
pub(crate) fn stored_name(
    name: &str,
    widths: &[Stored],
    operands: usize,
) -> Result<String, EmitError> {
    Ok(format!("{name}{}", stored_suffix(widths, operands)?))
}

/// `addr = base + bytes · index` for an element stored at `width`.
fn stored_address(k: &mut KernelBuilder, base: Reg, index: Reg, width: Stored) -> Reg {
    let addr = k.reg(RegClass::B64);
    emit_stored_address(k, addr, base, index, width);
    addr
}

/// `addr = base + bytes · index` into an existing register.
pub(crate) fn emit_stored_address(
    k: &mut KernelBuilder,
    addr: Reg,
    base: Reg,
    index: Reg,
    width: Stored,
) {
    k.line(format!(
        "mad.wide.u32 {addr}, {index}, {}, {base};",
        width.bytes()
    ));
}

/// Loads the element at `at` (an address expression: `%rd3` or `%rd3+8`) stored at `width` into the `f32` register `value`: one
/// `ld.global.f32`, or a `binary16` load widened exactly. `guard` (`""`, `"@%p1 "`, `"@!%p1 "`) predicates every line, so a skipped
/// load leaves `value` as it was.
pub(crate) fn emit_load(k: &mut KernelBuilder, guard: &str, value: Reg, at: &str, width: Stored) {
    match width {
        Stored::F32 => {
            k.line(format!("{guard}ld.global.f32 {value}, [{at}];"));
        }
        Stored::F16 => {
            let half = k.reg(RegClass::B16);
            k.line(format!("{guard}ld.global.b16 {half}, [{at}];"));
            k.line(format!("{guard}cvt.f32.f16 {value}, {half};"));
        }
    }
}

/// **A load issued a stage ahead of its use** (the staging loops of the tiled Convs and MatMuls): where it lands, and where it is widened.
/// At [`Stored::F32`] the element lands in its `f32` register `value` itself; at [`Stored::F16`] it lands in a 16-bit register `raw` of its
/// own and is widened exactly into `value` by [`Ahead::widen`] where the stage stages it, so no instruction waits for the load while the
/// products of the stage before it run (a `cvt.f32.f16` written beside its `ld.global.b16` is a wait on memory). A load skipped by its
/// guard holds `+0.0` at both widths.
#[derive(Clone, Copy)]
pub(crate) struct Ahead {
    /// The `f32` register the staged value is read from.
    pub value: Reg,
    /// The register the load lands in: `value` itself at `binary32`, a 16-bit register at `binary16`.
    pub raw: Reg,
    /// The operand's stored width.
    pub width: Stored,
}

impl Ahead {
    /// A load ahead of `value`, stored at `width`.
    pub(crate) fn new(k: &mut KernelBuilder, value: Reg, width: Stored) -> Self {
        let raw = match width {
            Stored::F32 => value,
            Stored::F16 => k.reg(RegClass::B16),
        };
        Self { value, raw, width }
    }

    /// The register's `+0.0` before a guarded load: `mov.f32` at `binary32` (the line the kernels have always written), `mov.b16` at
    /// `binary16`.
    pub(crate) fn zero(&self, k: &mut KernelBuilder) {
        let line = match self.width {
            Stored::F32 => format!("mov.f32 {}, 0f00000000;", self.value),
            Stored::F16 => format!("mov.b16 {}, 0;", self.raw),
        };
        k.line(line);
    }

    /// The load from `at` (an address expression), every line under `guard`: `ld.global.f32` into `value`, or `ld.global.b16` into `raw`.
    pub(crate) fn load(&self, k: &mut KernelBuilder, guard: &str, at: &str) {
        let line = match self.width {
            Stored::F32 => format!("{guard}ld.global.f32 {}, [{at}];", self.value),
            Stored::F16 => format!("{guard}ld.global.b16 {}, [{at}];", self.raw),
        };
        k.line(line);
    }

    /// Widens a `binary16` load into `value` (`cvt.f32.f16`, exact); nothing at `binary32`.
    pub(crate) fn widen(&self, k: &mut KernelBuilder) {
        if self.width == Stored::F16 {
            k.line(format!("cvt.f32.f16 {}, {};", self.value, self.raw));
        }
    }
}

/// Stores the `f32` register `value` at `at` (an address expression) at `width`: one `st.global.f32`, or the value clamped to
/// `±65504` (a NaN kept: `min.NaN`, `max.NaN`), rounded once to nearest even and stored as `binary16`. `guard` predicates every line.
pub(crate) fn emit_store(k: &mut KernelBuilder, guard: &str, at: &str, value: Reg, width: Stored) {
    match width {
        Stored::F32 => {
            k.line(format!("{guard}st.global.f32 [{at}], {value};"));
        }
        Stored::F16 => {
            let (clamped, half) = (k.reg(RegClass::F32), k.reg(RegClass::B16));
            k.line(format!(
                "{guard}min.NaN.f32 {clamped}, {value}, 0f477fe000;"
            ));
            k.line(format!(
                "{guard}max.NaN.f32 {clamped}, {clamped}, 0fc77fe000;"
            ));
            k.line(format!("{guard}cvt.rn.f16.f32 {half}, {clamped};"));
            k.line(format!("{guard}st.global.b16 [{at}], {half};"));
        }
    }
}

/// The kernel parameters of [`conv_f32`], in order: pointers `x w bias out`, then words.
pub const CONV_WORDS: [&str; 18] = [
    "channels",
    "height",
    "width",
    "filters",
    "per_channels",
    "per_group",
    "kernel_h",
    "kernel_w",
    "out_h",
    "out_w",
    "pad_top",
    "pad_left",
    "stride_h",
    "stride_w",
    "has_bias",
    "total",
    "dilation_h",
    "dilation_w",
];

/// Builds `graph_conv_f32` (NCHW, weights `[M][C/group][kh][kw]`, bias `[M]` read when `has_bias` is nonzero):
/// pointers `x w bias out`, words [`CONV_WORDS`] (`per_channels` the weights' second extent `C/group`, `per_group`
/// the output channels of a group `M/group`); launch [`launch_config`] over `N · M · out_h · out_w`. With a `tail` the kernel also runs that
/// chain on the result before the store (see [`ConvTail`]); its pointers `tin{k}` follow `out`. `widths` are the stored widths of `x`, `out`
/// and the tail's inputs ([`conv_operands`], [`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn conv_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    conv_general(target, tail, widths, false)
}

/// Builds `graph_conv_edge_f32`: [`conv_f32`]'s parameters and launch, for a Conv whose padding repeats the border (a Pad by `edge` folded into
/// it, the ADR-0045 amendment of 2026-11-30): a tap outside the plane reads the nearest element inside (its row clamped to `[0, height - 1]`,
/// its column to `[0, width - 1]`), which is the element the Pad wrote there. The taps, their order and every rounding are [`conv_f32`]'s, so
/// an output is the bits the Pad and a Conv with no padding of its own gave. The padding and the extents are read as signed 32-bit words.
///
/// # Errors
/// As [`conv_f32`].
pub fn conv_edge_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    conv_general(target, tail, widths, true)
}

/// [`conv_f32`] (`edge` false: a tap outside the plane reads `+0.0`) or [`conv_edge_f32`] (`edge`: it reads the nearest element inside).
#[allow(clippy::too_many_lines)]
fn conv_general(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
    edge: bool,
) -> Result<PtxKernel, EmitError> {
    let plain = if edge {
        "graph_conv_edge_f32"
    } else {
        "graph_conv_f32"
    };
    let mut k = conv_setup(plain, target, tail, widths)?;
    let (x, w, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let mut word = |name: &str| k.ld_param(name);
    let (channels, height, width, filters, cg, per_group) = (
        word("channels")?,
        word("height")?,
        word("width")?,
        word("filters")?,
        word("per_channels")?,
        word("per_group")?,
    );
    let (kh, kw, ho, wo, pt, pl, sh, sw, has_bias, total) = (
        word("kernel_h")?,
        word("kernel_w")?,
        word("out_h")?,
        word("out_w")?,
        word("pad_top")?,
        word("pad_left")?,
        word("stride_h")?,
        word("stride_w")?,
        word("has_bias")?,
        word("total")?,
    );
    let (dh, dw) = (word("dilation_h")?, word("dilation_w")?);
    let idx = thread_index(&mut k, total);
    let (ow, oh, m, n, t) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("rem.u32 {ow}, {idx}, {wo};"));
    k.line(format!("div.u32 {t}, {idx}, {wo};"));
    k.line(format!("rem.u32 {oh}, {t}, {ho};"));
    k.line(format!("div.u32 {t}, {t}, {ho};"));
    k.line(format!("rem.u32 {m}, {t}, {filters};"));
    k.line(format!("div.u32 {n}, {t}, {filters};"));
    let (g, cbase, plane, wrow, ksize) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("div.u32 {g}, {m}, {per_group};"));
    k.line(format!("mul.lo.u32 {g}, {g}, {cg};"));
    k.line(format!("mad.lo.u32 {cbase}, {n}, {channels}, {g};"));
    k.line(format!("mul.lo.u32 {plane}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {wrow}, {m}, {cg};"));
    k.line(format!("mul.lo.u32 {ksize}, {kh}, {kw};"));
    let acc = f32r(&mut k);
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    let (ci, xbase, wbase, i, j) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (rr, ry, wrow_i, xrow, cc, cx, wi, xi) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (done, rok, rok2, cok, cok2) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (wv, xv, prod) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let tap = r32(&mut k);
    // the edge kernel's last row and column (registers the zero kernel never declares, so its text is unchanged)
    let (last_row, last_column) = if edge {
        let (last_row, last_column) = (r32(&mut k), r32(&mut k));
        k.line(format!("sub.u32 {last_row}, {height}, 1;"));
        k.line(format!("sub.u32 {last_column}, {width}, 1;"));
        (Some(last_row), Some(last_column))
    } else {
        (None, None)
    };
    let (last_row, last_column) = (
        last_row.map(|r| r.to_string()).unwrap_or_default(),
        last_column.map(|r| r.to_string()).unwrap_or_default(),
    );
    k.line(format!("mov.u32 {ci}, 0;"));
    k.label("LC")?;
    k.line(format!("setp.ge.u32 {done}, {ci}, {cg};"));
    k.line(format!("@{done} bra LCEND;"));
    k.line(format!("add.u32 {xbase}, {cbase}, {ci};"));
    k.line(format!("mul.lo.u32 {xbase}, {xbase}, {plane};"));
    k.line(format!("add.u32 {wbase}, {wrow}, {ci};"));
    k.line(format!("mul.lo.u32 {wbase}, {wbase}, {ksize};"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LI")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {kh};"));
    k.line(format!("@{done} bra LIEND;"));
    k.line(format!("mul.lo.u32 {tap}, {i}, {dh};"));
    k.line(format!("mad.lo.u32 {rr}, {oh}, {sh}, {tap};"));
    if edge {
        // the nearest row inside: max(0, min(rr - pad_top, height - 1)), signed
        k.line(format!("sub.s32 {ry}, {rr}, {pt};"));
        k.line(format!("max.s32 {ry}, {ry}, 0;"));
        k.line(format!("min.s32 {ry}, {ry}, {last_row};"));
    } else {
        k.line(format!("sub.u32 {ry}, {rr}, {pt};"));
        k.line(format!("setp.ge.u32 {rok}, {rr}, {pt};"));
        k.line(format!("setp.lt.u32 {rok2}, {ry}, {height};"));
        k.line(format!("and.pred {rok}, {rok}, {rok2};"));
    }
    k.line(format!("mad.lo.u32 {wrow_i}, {i}, {kw}, {wbase};"));
    k.line(format!("mad.lo.u32 {xrow}, {ry}, {width}, {xbase};"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("LJ")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {kw};"));
    k.line(format!("@{done} bra LJEND;"));
    k.line(format!("mul.lo.u32 {tap}, {j}, {dw};"));
    k.line(format!("mad.lo.u32 {cc}, {ow}, {sw}, {tap};"));
    if edge {
        // the nearest column inside, as the row
        k.line(format!("sub.s32 {cx}, {cc}, {pl};"));
        k.line(format!("max.s32 {cx}, {cx}, 0;"));
        k.line(format!("min.s32 {cx}, {cx}, {last_column};"));
    } else {
        k.line(format!("sub.u32 {cx}, {cc}, {pl};"));
        k.line(format!("setp.ge.u32 {cok}, {cc}, {pl};"));
        k.line(format!("setp.lt.u32 {cok2}, {cx}, {width};"));
        k.line(format!("and.pred {cok}, {cok}, {cok2};"));
        k.line(format!("and.pred {cok}, {cok}, {rok};"));
    }
    k.line(format!("add.u32 {wi}, {wrow_i}, {j};"));
    let wp = element_address(&mut k, w, wi);
    k.line(format!("ld.global.f32 {wv}, [{wp}];"));
    if !edge {
        k.line(format!("mov.f32 {xv}, 0f00000000;"));
    }
    k.line(format!("add.u32 {xi}, {xrow}, {cx};"));
    let xp = stored_address(&mut k, x, xi, width_of(widths, 0));
    // every tap of the edge kernel reads inside the plane
    let guard = if edge {
        String::new()
    } else {
        format!("@{cok} ")
    };
    emit_load(&mut k, &guard, xv, &xp.to_string(), width_of(widths, 0));
    k.line(format!("mul.rn.f32 {prod}, {xv}, {wv};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {prod};"));
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line("bra LJ;");
    k.label("LJEND")?;
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LI;");
    k.label("LIEND")?;
    k.line(format!("add.u32 {ci}, {ci}, 1;"));
    k.line("bra LC;");
    k.label("LCEND")?;
    let (no_bias, b) = (pred(&mut k), f32r(&mut k));
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    k.line(format!("@{no_bias} bra STORE;"));
    let bp = element_address(&mut k, bias, m);
    k.line(format!("ld.global.f32 {b}, [{bp}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {b};"));
    k.label("STORE")?;
    let result = match tail {
        Some(tail) => emit_thread_tail(
            &mut k,
            tail,
            (acc, idx, m),
            ("t", None),
            tail_inputs(widths, 2),
        )?,
        None => acc,
    };
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), result, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Which Conv kernel a node runs. The three keep the reference's arithmetic exactly (each output sums its products one
/// after another in the channel, kernel-row, kernel-column order, then the bias): they differ in how many outputs a thread
/// owns and in how much index arithmetic a tap costs, never in the order or rounding of any sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvVariant {
    /// [`conv_f32`]: any group, kernel, padding and stride.
    General,
    /// [`conv_pointwise_f32`]: a 1x1 kernel, no padding, stride 1, one group.
    Pointwise,
    /// [`conv_depthwise_f32`]: one filter a channel (`group == channels == filters`), any kernel, padding, stride and dilation whose
    /// windows fit ([`depthwise_fits`]).
    Depthwise,
    /// [`conv_dense_f32`]: one group, any kernel, padding and stride (a pixel and eight filters a thread).
    Dense,
    /// [`conv_direct3_f32`]: a 3x3 kernel of one group (a thread an output, nine taps' loads issued together).
    Direct3,
}

/// Output channels one [`conv_pointwise_f32`] thread owns.
pub const POINTWISE_TILE: u64 = 8;

/// The most taps (`channels * kernel_h * kernel_w`) one filter sums for which [`conv_dense_f32`] runs: its eight weight loads a
/// tap are the cost the input reuse must repay, which it does for a short chain (the YuNet stem, 27 taps) and not for a long
/// one (measured on the 4090: YOLOX-tiny's 3x3 convolutions of 96 to 384 channels run slower than the general kernel; the 3x3 ones take
/// [`conv_direct3_f32`] instead).
pub const DENSE_MAX_TAPS: u64 = 128;

/// The variant a Conv with these parameters runs.
#[must_use]
pub fn conv_variant(
    group: u64,
    kernel: [u64; 2],
    pads: [u64; 4],
    strides: [u64; 2],
    channels: u64,
    filters: u64,
) -> ConvVariant {
    if group == 1 && kernel == [1, 1] && pads == [0; 4] && strides == [1, 1] {
        ConvVariant::Pointwise
    } else if group == channels && group == filters && depthwise_fits(kernel, strides, [1, 1]) {
        ConvVariant::Depthwise
    } else if group == 1 && channels * kernel[0] * kernel[1] <= DENSE_MAX_TAPS {
        ConvVariant::Dense
    } else if kernel == [3, 3] {
        ConvVariant::Direct3
    } else {
        ConvVariant::General
    }
}

/// The variant a Conv with these parameters and dilations runs: a dilated one runs the depthwise kernel where it is depthwise and fits, else
/// the general kernel, whose taps read `i * dilation` (the others read the kernel's own extent).
#[must_use]
pub fn conv_variant_dilated(
    group: u64,
    kernel: [u64; 2],
    pads: [u64; 4],
    strides: [u64; 2],
    dilations: [u64; 2],
    channels: u64,
    filters: u64,
) -> ConvVariant {
    if dilations == [1, 1] {
        conv_variant(group, kernel, pads, strides, channels, filters)
    } else if group == channels && group == filters && depthwise_fits(kernel, strides, dilations) {
        ConvVariant::Depthwise
    } else {
        ConvVariant::General
    }
}

/// The threads a launch of `variant` needs for a Conv with `total` outputs and `filters` output channels.
#[must_use]
pub fn conv_threads(variant: ConvVariant, total: u64, filters: u64) -> u64 {
    match variant {
        ConvVariant::Pointwise => pointwise_threads(total, filters),
        ConvVariant::Dense => (total / filters.max(1)) * filters.div_ceil(POINTWISE_TILE),
        ConvVariant::General | ConvVariant::Depthwise | ConvVariant::Direct3 => total,
    }
}

/// Builds `graph_conv_dense_f32`: the parameters of [`conv_f32`], for a Conv of one group and any kernel, padding and stride.
/// A thread owns one output pixel and [`POINTWISE_TILE`] consecutive filters, so each input element it loads serves eight
/// sums; every filter's sum is still `acc + f32(x * w)` over the channels, kernel rows and kernel columns in that order,
/// from `+0.0`, with a padding tap the product `+0.0 * w` and the bias last: the reference's bits. Launch
/// [`launch_config`] over [`conv_threads`]. With a `tail` the kernel also runs that chain on each result before its store (see [`ConvTail`]);
/// its pointers `tin{k}` follow `out`. `widths` as [`conv_f32`]'s.
///
/// # Errors
/// A builder error, or more widths than activation operands.
#[allow(clippy::too_many_lines)]
pub fn conv_dense_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let tile = POINTWISE_TILE as usize;
    let mut k = conv_setup("graph_conv_dense_f32", target, tail, widths)?;
    let (x, w, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let mut word = |name: &str| k.ld_param(name);
    let (channels, height, width, filters, kh, kw, ho, wo, pt, pl, sh, sw, has_bias, total) = (
        word("channels")?,
        word("height")?,
        word("width")?,
        word("filters")?,
        word("kernel_h")?,
        word("kernel_w")?,
        word("out_h")?,
        word("out_w")?,
        word("pad_top")?,
        word("pad_left")?,
        word("stride_h")?,
        word("stride_w")?,
        word("has_bias")?,
        word("total")?,
    );
    let (tid, idx) = (r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {idx}, {GRAPH_KERNEL_BLOCK}, {tid};"
    ));
    let (oplane, pixels, tiles, threads, past) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
    );
    k.line(format!("mul.lo.u32 {oplane}, {ho}, {wo};"));
    k.line(format!("div.u32 {pixels}, {total}, {filters};"));
    k.line(format!(
        "add.u32 {tiles}, {filters}, {};",
        POINTWISE_TILE - 1
    ));
    k.line(format!("div.u32 {tiles}, {tiles}, {POINTWISE_TILE};"));
    k.line(format!("mul.lo.u32 {threads}, {pixels}, {tiles};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {threads};"));
    k.line(format!("@{past} ret;"));
    let (pixg, mt, n, pix, oh, ow, m0) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("rem.u32 {pixg}, {idx}, {pixels};"));
    k.line(format!("div.u32 {mt}, {idx}, {pixels};"));
    k.line(format!("div.u32 {n}, {pixg}, {oplane};"));
    k.line(format!("rem.u32 {pix}, {pixg}, {oplane};"));
    k.line(format!("div.u32 {oh}, {pix}, {wo};"));
    k.line(format!("rem.u32 {ow}, {pix}, {wo};"));
    k.line(format!("mul.lo.u32 {m0}, {mt}, {POINTWISE_TILE};"));
    let (plane, ksize, wlen, xnc) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {plane}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {ksize}, {kh}, {kw};"));
    k.line(format!("mul.lo.u32 {wlen}, {channels}, {ksize};"));
    k.line(format!("mul.lo.u32 {xnc}, {n}, {channels};"));
    // per tile filter: validity, running weight address, accumulator
    let mut valid = Vec::new();
    let mut wptr = Vec::new();
    let mut acc = Vec::new();
    let mut wv = Vec::new();
    let (mm, wrow) = (r32(&mut k), r32(&mut k));
    for t in 0..tile {
        let p = pred(&mut k);
        k.line(format!("add.u32 {mm}, {m0}, {t};"));
        k.line(format!("setp.lt.u32 {p}, {mm}, {filters};"));
        k.line(format!("mul.lo.u32 {wrow}, {mm}, {wlen};"));
        let a = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {a}, {wrow}, 4, {w};"));
        let (c0, v) = (f32r(&mut k), f32r(&mut k));
        k.line(format!("mov.f32 {c0}, 0f00000000;"));
        k.line(format!("mov.f32 {v}, 0f00000000;"));
        valid.push(p);
        wptr.push(a);
        acc.push(c0);
        wv.push(v);
    }
    let (ci, xbase, i, j, rr, ry, cc, cx, xi) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (done, rok, rok2, cok, cok2) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (xv, prod) = (f32r(&mut k), f32r(&mut k));
    let xp = k.reg(RegClass::B64);
    k.line(format!("mov.u32 {ci}, 0;"));
    k.label("LC")?;
    k.line(format!("setp.ge.u32 {done}, {ci}, {channels};"));
    k.line(format!("@{done} bra LCEND;"));
    k.line(format!("add.u32 {xbase}, {xnc}, {ci};"));
    k.line(format!("mul.lo.u32 {xbase}, {xbase}, {plane};"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LI")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {kh};"));
    k.line(format!("@{done} bra LIEND;"));
    k.line(format!("mad.lo.u32 {rr}, {oh}, {sh}, {i};"));
    k.line(format!("sub.u32 {ry}, {rr}, {pt};"));
    k.line(format!("setp.ge.u32 {rok}, {rr}, {pt};"));
    k.line(format!("setp.lt.u32 {rok2}, {ry}, {height};"));
    k.line(format!("and.pred {rok}, {rok}, {rok2};"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("LJ")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {kw};"));
    k.line(format!("@{done} bra LJEND;"));
    k.line(format!("mad.lo.u32 {cc}, {ow}, {sw}, {j};"));
    k.line(format!("sub.u32 {cx}, {cc}, {pl};"));
    k.line(format!("setp.ge.u32 {cok}, {cc}, {pl};"));
    k.line(format!("setp.lt.u32 {cok2}, {cx}, {width};"));
    k.line(format!("and.pred {cok}, {cok}, {cok2};"));
    k.line(format!("and.pred {cok}, {cok}, {rok};"));
    k.line(format!("mov.f32 {xv}, 0f00000000;"));
    k.line(format!("mad.lo.u32 {xi}, {ry}, {width}, {xbase};"));
    k.line(format!("add.u32 {xi}, {xi}, {cx};"));
    emit_stored_address(&mut k, xp, x, xi, width_of(widths, 0));
    emit_load(
        &mut k,
        &format!("@{cok} "),
        xv,
        &xp.to_string(),
        width_of(widths, 0),
    );
    for t in 0..tile {
        k.line(format!(
            "@{} ld.global.f32 {}, [{}];",
            valid[t], wv[t], wptr[t]
        ));
        k.line(format!("mul.rn.f32 {prod}, {xv}, {};", wv[t]));
        k.line(format!("add.rn.f32 {0}, {0}, {prod};", acc[t]));
        k.line(format!("add.u64 {0}, {0}, 4;", wptr[t]));
    }
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line("bra LJ;");
    k.label("LJEND")?;
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LI;");
    k.label("LIEND")?;
    k.line(format!("add.u32 {ci}, {ci}, 1;"));
    k.line("bra LC;");
    k.label("LCEND")?;
    let (no_bias, b, oi) = (pred(&mut k), f32r(&mut k), r32(&mut k));
    let (bp, op) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    for t in 0..tile {
        let skip = format!("NB{t}");
        k.line(format!("@{no_bias} bra {skip};"));
        k.line(format!("add.u32 {mm}, {m0}, {t};"));
        k.line(format!("mad.wide.u32 {bp}, {mm}, 4, {bias};"));
        k.line(format!("@{} ld.global.f32 {b}, [{bp}];", valid[t]));
        k.line(format!(
            "@{} add.rn.f32 {}, {}, {b};",
            valid[t], acc[t], acc[t]
        ));
        k.label(&skip)?;
        k.line(format!("add.u32 {mm}, {m0}, {t};"));
        k.line(format!("mad.lo.u32 {oi}, {n}, {filters}, {mm};"));
        k.line(format!("mad.lo.u32 {oi}, {oi}, {oplane}, {pix};"));
        emit_stored_address(&mut k, op, out, oi, width_of(widths, 1));
        if let Some(tail) = tail {
            // a filter past the last one has no element: its tail loads nothing and stores nothing
            let past = format!("NT{t}");
            k.line(format!("@!{} bra {past};", valid[t]));
            let result = emit_thread_tail(
                &mut k,
                tail,
                (acc[t], oi, mm),
                (&format!("t{t}_"), None),
                tail_inputs(widths, 2),
            )?;
            emit_store(&mut k, "", &op.to_string(), result, width_of(widths, 1));
            k.label(&past)?;
        } else {
            emit_store(
                &mut k,
                &format!("@{} ", valid[t]),
                &op.to_string(),
                acc[t],
                width_of(widths, 1),
            );
        }
    }
    k.line("ret;");
    k.finish()
}

/// Builds `graph_conv_direct3_f32`: the parameters of [`conv_f32`], for a 3x3 kernel of any group (the graph runs it where
/// [`conv_tile3`] has no row: several groups, a stride past 2 or two unlike strides). A thread owns one output
/// (as the general kernel's); the row and column bounds of its nine taps are evaluated once, and each channel loads its nine
/// weights and nine inputs together before the nine products are summed in the reference's order (row, then column), from
/// `+0.0`, a padding tap the product `+0.0 * w`, the bias last. The long serial chain of a many-channel 3x3 convolution is
/// latency-bound, so eighteen loads in flight a channel is what the unrolling buys. Launch [`launch_config`] over the outputs. With a `tail` the kernel also runs that
/// chain on each result before its store (see [`ConvTail`]); its pointers `tin{k}` follow `out`. `widths` as [`conv_f32`]'s.
///
/// # Errors
/// A builder error, or more widths than activation operands.
#[allow(clippy::too_many_lines)]
pub fn conv_direct3_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = conv_setup("graph_conv_direct3_f32", target, tail, widths)?;
    let (x, w, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let mut word = |name: &str| k.ld_param(name);
    let (channels, height, width, filters, cg, per_group, ho, wo, pt, pl, sh, sw, has_bias, total) = (
        word("channels")?,
        word("height")?,
        word("width")?,
        word("filters")?,
        word("per_channels")?,
        word("per_group")?,
        word("out_h")?,
        word("out_w")?,
        word("pad_top")?,
        word("pad_left")?,
        word("stride_h")?,
        word("stride_w")?,
        word("has_bias")?,
        word("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (ow, oh, m, n, t) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("rem.u32 {ow}, {idx}, {wo};"));
    k.line(format!("div.u32 {t}, {idx}, {wo};"));
    k.line(format!("rem.u32 {oh}, {t}, {ho};"));
    k.line(format!("div.u32 {t}, {t}, {ho};"));
    k.line(format!("rem.u32 {m}, {t}, {filters};"));
    k.line(format!("div.u32 {n}, {t}, {filters};"));
    let (g, cbase, plane, wrow) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("div.u32 {g}, {m}, {per_group};"));
    k.line(format!("mul.lo.u32 {g}, {g}, {cg};"));
    k.line(format!("mad.lo.u32 {cbase}, {n}, {channels}, {g};"));
    k.line(format!("mul.lo.u32 {plane}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {wrow}, {m}, {cg};"));
    // the nine taps: validity and the element offset in a channel plane
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    for i in 0..3_u32 {
        let (rr, ry, ok, ok2) = (r32(&mut k), r32(&mut k), pred(&mut k), pred(&mut k));
        k.line(format!("mad.lo.u32 {rr}, {oh}, {sh}, {i};"));
        k.line(format!("sub.u32 {ry}, {rr}, {pt};"));
        k.line(format!("setp.ge.u32 {ok}, {rr}, {pt};"));
        k.line(format!("setp.lt.u32 {ok2}, {ry}, {height};"));
        k.line(format!("and.pred {ok}, {ok}, {ok2};"));
        let base = r32(&mut k);
        k.line(format!("mul.lo.u32 {base}, {ry}, {width};"));
        rows.push((ok, base));
    }
    for j in 0..3_u32 {
        let (cc, cx, ok, ok2) = (r32(&mut k), r32(&mut k), pred(&mut k), pred(&mut k));
        k.line(format!("mad.lo.u32 {cc}, {ow}, {sw}, {j};"));
        k.line(format!("sub.u32 {cx}, {cc}, {pl};"));
        k.line(format!("setp.ge.u32 {ok}, {cc}, {pl};"));
        k.line(format!("setp.lt.u32 {ok2}, {cx}, {width};"));
        k.line(format!("and.pred {ok}, {ok}, {ok2};"));
        cols.push((ok, cx));
    }
    let mut valid = Vec::new();
    let mut offset = Vec::new();
    for (row_ok, row_base) in &rows {
        for (col_ok, cx) in &cols {
            let (v, o) = (pred(&mut k), r32(&mut k));
            k.line(format!("and.pred {v}, {row_ok}, {col_ok};"));
            k.line(format!("add.u32 {o}, {row_base}, {cx};"));
            valid.push(v);
            offset.push(o);
        }
    }
    let acc = f32r(&mut k);
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    let (ci, xplane, wbase, done, prod) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
        f32r(&mut k),
    );
    let (idxw, idxx) = (r32(&mut k), r32(&mut k));
    let xs: Vec<Reg> = (0..9).map(|_| f32r(&mut k)).collect();
    let ws: Vec<Reg> = (0..9).map(|_| f32r(&mut k)).collect();
    k.line(format!("mov.u32 {ci}, 0;"));
    k.label("LC")?;
    k.line(format!("setp.ge.u32 {done}, {ci}, {cg};"));
    k.line(format!("@{done} bra LCEND;"));
    k.line(format!("add.u32 {xplane}, {cbase}, {ci};"));
    k.line(format!("mul.lo.u32 {xplane}, {xplane}, {plane};"));
    k.line(format!("add.u32 {wbase}, {wrow}, {ci};"));
    k.line(format!("mul.lo.u32 {wbase}, {wbase}, 9;"));
    for tap in 0..9_usize {
        k.line(format!("add.u32 {idxw}, {wbase}, {tap};"));
        let wp = element_address(&mut k, w, idxw);
        k.line(format!("ld.global.f32 {}, [{wp}];", ws[tap]));
        k.line(format!("mov.f32 {}, 0f00000000;", xs[tap]));
        k.line(format!("add.u32 {idxx}, {xplane}, {};", offset[tap]));
        let xp = stored_address(&mut k, x, idxx, width_of(widths, 0));
        emit_load(
            &mut k,
            &format!("@{} ", valid[tap]),
            xs[tap],
            &xp.to_string(),
            width_of(widths, 0),
        );
    }
    for tap in 0..9_usize {
        k.line(format!("mul.rn.f32 {prod}, {}, {};", xs[tap], ws[tap]));
        k.line(format!("add.rn.f32 {acc}, {acc}, {prod};"));
    }
    k.line(format!("add.u32 {ci}, {ci}, 1;"));
    k.line("bra LC;");
    k.label("LCEND")?;
    let (no_bias, bv) = (pred(&mut k), f32r(&mut k));
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    k.line(format!("@{no_bias} bra STORE;"));
    let bp = element_address(&mut k, bias, m);
    k.line(format!("ld.global.f32 {bv}, [{bp}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {bv};"));
    k.label("STORE")?;
    let result = match tail {
        Some(tail) => emit_thread_tail(
            &mut k,
            tail,
            (acc, idx, m),
            ("t", None),
            tail_inputs(widths, 2),
        )?,
        None => acc,
    };
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), result, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// How [`conv_tile3_f32`] cuts a 3x3 Conv of one group: the stride of both axes (1 or 2), the filters a thread owns (1 or 2) and the rows
/// and columns of the patch of outputs it owns (one of [`TILE3_PATCHES`]). A row of [`conv_tile3`]; the sums do not depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile3 {
    pub stride: u32,
    pub filters: u32,
    pub patch: [u32; 2],
}

/// The patches a thread of [`conv_tile3_f32`] may own, rows by columns: a block's sixteen threads of one filter group lie as a 4 x 4 grid of
/// them, so its tile is four patches high and four wide.
pub const TILE3_PATCHES: [[u32; 2]; 3] = [[1, 2], [2, 2], [2, 4]];
/// Input channels one stage of [`conv_tile3_f32`] holds in shared memory.
const TILE3_CHUNK: u32 = 8;
/// The most outputs of one image of a small map on the 3090 and the 4090: few blocks fill it, and their patch and filters follow it.
pub const TILE3_NARROW_MAX_PIXELS: u64 = 400;
/// The most input channels of a short sum on the 3090 and the 4090: it is over before a wider patch pays for its staging, so a thread there
/// owns one filter on a 2 x 2 patch.
pub const TILE3_NARROW_MAX_CHANNELS: u64 = 16;
/// The fewest outputs of one image for which a stride-1 Conv on the GB10 gives a thread a 2 x 4 patch, past
/// [`TILE3_WIDE_PATCH_NARROW_CHANNELS`] channels (64 channels at 80 x 80 to 64 filters: 70.0 us against 73.7 on 2 x 2; YOLOv8n-pose's shapes,
/// `--example tile3_rows`, the median of five alternated rounds).
pub const TILE3_WIDE_PATCH_MIN_PIXELS: u64 = 6400;
/// The most input channels for which a stride-1 Conv on the GB10 keeps a 2 x 2 patch on a map of [`TILE3_WIDE_PATCH_MIN_PIXELS`] outputs or more
/// (32 channels at 80 x 80 to 32 filters: 25.1 us against 27.0 on 2 x 4).
pub const TILE3_WIDE_PATCH_NARROW_CHANNELS: u64 = 32;
/// The most filters for which a stride-1 Conv of at most [`TILE3_NARROW_MAX_PIXELS`] outputs runs one-row patches on the 3090 and the 4090:
/// past it the filter blocks alone fill the card (128 channels at 20 x 20 to 128 filters: 24.1 us on 2 x 2 patches against 32.5 on 1 x 2).
pub const TILE3_SMALL_MAP_MAX_FILTERS: u64 = 64;
/// The most filters for which a stride-2 Conv of at most [`TILE3_NARROW_MAX_PIXELS`] outputs gives a thread one filter on the 3090 and the
/// 4090 at one image (128 channels at 40 x 40 to 128 filters: 33.6 us against 42.2 for two; to 256 filters, 61.6 against 44.8).
pub const TILE3_STRIDE2_ONE_FILTER_MAX_FILTERS: u64 = 128;
/// The most outputs of one image of a middle map on the 3090 and the 4090: a batch below [`TILE3_MOST_IMAGES`] takes one filter on a 2 x 2
/// patch there, past it a larger map's rows.
pub const TILE3_MIDDLE_MAX_PIXELS: u64 = 1600;
/// The fewest outputs of one image for which a batch of [`TILE3_MANY_IMAGES`] at stride 2 takes a 2 x 4 patch on the 3090 and the 4090.
pub const TILE3_STRIDE2_WIDE_MIN_PIXELS: u64 = 6400;
/// The fewest outputs of one image for which a pair of images at stride 2 already takes a 2 x 4 patch on the 3090 and the 4090.
pub const TILE3_STRIDE2_PAIR_WIDE_MIN_PIXELS: u64 = 25_600;
/// The most input channels for which a batch of fewer than [`TILE3_MOST_IMAGES`] at stride 1 on a large map keeps two filters on a 2 x 2
/// patch, and a pair one filter on a 2 x 2, on the 3090 and the 4090.
pub const TILE3_BATCH_NARROW_MAX_CHANNELS: u64 = 32;
/// The images of a launch from which the 3090's and the 4090's rows give a thread two filters on most maps.
pub const TILE3_MANY_IMAGES: u64 = 4;
/// The images of a launch from which the 3090's and the 4090's rows give a thread two filters on every map past a short sum.
pub const TILE3_MOST_IMAGES: u64 = 8;

/// **The tile of a Conv [`conv_tile3_f32`] runs, or none**: a 3x3 kernel of one group with no dilation and one stride of 1 or 2 on both axes. A
/// constant table keyed by the target, the Conv's own shape (the stride, the input channels, the outputs of one image, the filters) and the
/// images of the launch, never by the seats or the caller. **Every row computes the same sums**: `tests/graph_conv_tile3.rs` holds every row
/// to the direct kernel bit for bit, and every row this table names at 1 to 16 images on its shapes, so a row chosen by the images is legal
/// (the rule that a kernel may follow a step's rows only where a permanent test holds every choice to the same bits).
///
/// The 3090's rows (the 4090 takes them until it is measured; `--example tile3_rows <images>`, YOLOv8n-pose's shapes, the mean of two
/// passes of the median of five alternated rounds of 100 launches; one request's tiled launches 1,284 / 2,105 / 3,790 / 7,472 / 14,922 us at
/// 1 / 2 / 4 / 8 / 16 images, 2.0 % and then 0.1 to 0.3 % above the fastest row of every shape, where the rows of one image read 1,284 /
/// 2,259 / 4,060 / 8,340 / 16,719 us):
/// - **One image.** At stride 1 a map of at most [`TILE3_NARROW_MAX_PIXELS`] outputs takes one filter on a 1 x 2 patch up to
///   [`TILE3_SMALL_MAP_MAX_FILTERS`] filters (256 channels at 20 x 20 to 64 filters: 34.2 us against 44.5 on 2 x 2) and on a 2 x 2 patch
///   past them; a larger map one filter on a 2 x 4 patch (64 channels at 40 x 40 to 64 filters: 20.8 us against 23.1 on 2 x 2 and 21.8
///   for two filters), but on a 2 x 2 patch up to [`TILE3_NARROW_MAX_CHANNELS`] channels (16 at 160 x 160: 18.1 against 20.6). A 2 x 2
///   patch past 40 x 40 is faster alone (32 channels at 80 x 80 to 32 filters: 18.6 us against 20.5) and slower served, where the seats'
///   one-image launches overlap (pose at 8 / 32 clients 391 / 445 requests a second against 415 / 456). At stride 2 a thread owns two filters on a 2 x 2
///   patch, one on a map of at most [`TILE3_NARROW_MAX_PIXELS`] outputs to [`TILE3_STRIDE2_ONE_FILTER_MAX_FILTERS`] filters.
/// - **Several images.** A batch fills the card with blocks, so the rows move to two filters and wider patches as the images grow: at
///   stride 1 a short sum keeps one filter on a 2 x 2 patch; a small map takes two filters on a 2 x 2 patch from [`TILE3_MANY_IMAGES`]
///   images (or past [`TILE3_SMALL_MAP_MAX_FILTERS`] filters) and one before; a middle map two filters on a 2 x 2 patch from
///   [`TILE3_MOST_IMAGES`] and one before; a larger map one filter (2 x 2 patch up to [`TILE3_BATCH_NARROW_MAX_CHANNELS`] channels, 2 x 4
///   past them) below [`TILE3_MANY_IMAGES`] images, two filters on a 2 x 2 patch up to those channels below [`TILE3_MOST_IMAGES`], and two
///   on a 2 x 4 patch otherwise (64 channels at 80 x 80 to 64 filters at 8 images: 364.3 us against 399.6 for one filter on a 2 x 4). At stride 2 a
///   thread owns two filters, on a 2 x 4 patch from [`TILE3_STRIDE2_WIDE_MIN_PIXELS`] outputs at [`TILE3_MANY_IMAGES`] images (from
///   [`TILE3_STRIDE2_PAIR_WIDE_MIN_PIXELS`] at fewer), on a 1 x 2 patch on a small map from [`TILE3_MANY_IMAGES`] images up to
///   [`TILE3_STRIDE2_ONE_FILTER_MAX_FILTERS`] filters (128 channels at 40 x 40 to 128 filters at 8 images: 186.6 us against 261.1 on the
///   one image's row), and on a 2 x 2 patch elsewhere.
///
/// The GB10's rows (`--example tile3_rows` on the GB10, the same rounds and shapes; one pose request's tiled launches 1,621.0 us against
/// 1,729.8 on its rows before and 1,598.3 for the fastest row of every shape): at stride 1 a thread owns one filter, on a 2 x 4 patch where the
/// map has at least [`TILE3_WIDE_PATCH_MIN_PIXELS`] outputs over more than [`TILE3_WIDE_PATCH_NARROW_CHANNELS`] channels and on a 2 x 2 patch
/// elsewhere (64 channels at 40 x 40 to 64 filters: 26.6 us against 30.9 for two filters); at stride 2 two filters on a 2 x 2 patch (128
/// channels at 40 x 40 to 128 filters: 34.8 us against 45.0 for one).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn conv_tile3(
    target: Target,
    group: u64,
    kernel: [u64; 2],
    strides: [u64; 2],
    channels: u64,
    pixels: u64,
    filters: u64,
    images: u64,
) -> Option<Tile3> {
    let stride = match strides {
        [1, 1] => 1,
        [2, 2] => 2,
        _ => return None,
    };
    if group != 1 || kernel != [3, 3] {
        return None;
    }
    let (filters_a_thread, patch) = match target {
        Target::Sm86 | Target::Sm89 => ampere_tile3(stride, channels, pixels, filters, images),
        Target::Sm121a => match stride {
            1 if pixels >= TILE3_WIDE_PATCH_MIN_PIXELS
                && channels > TILE3_WIDE_PATCH_NARROW_CHANNELS =>
            {
                (1, [2, 4])
            }
            1 => (1, [2, 2]),
            _ => (2, [2, 2]),
        },
    };
    Some(Tile3 {
        stride,
        filters: filters_a_thread,
        patch,
    })
}

/// The 3090's and the 4090's rows of [`conv_tile3`]: `(filters a thread, patch)` for a Conv of `stride`, `channels` input channels, `pixels`
/// outputs of one image and `filters` filters, at `images` images a launch.
fn ampere_tile3(
    stride: u32,
    channels: u64,
    pixels: u64,
    filters: u64,
    images: u64,
) -> (u32, [u32; 2]) {
    let small = pixels <= TILE3_NARROW_MAX_PIXELS;
    let middle = pixels <= TILE3_MIDDLE_MAX_PIXELS;
    let short = channels <= TILE3_NARROW_MAX_CHANNELS;
    if images <= 1 {
        return match stride {
            1 if small && filters <= TILE3_SMALL_MAP_MAX_FILTERS => (1, [1, 2]),
            1 if small || short => (1, [2, 2]),
            1 => (1, [2, 4]),
            _ if small && filters <= TILE3_STRIDE2_ONE_FILTER_MAX_FILTERS => (1, [2, 2]),
            _ => (2, [2, 2]),
        };
    }
    let many = images >= TILE3_MANY_IMAGES;
    let most = images >= TILE3_MOST_IMAGES;
    let batch_narrow = channels <= TILE3_BATCH_NARROW_MAX_CHANNELS;
    match stride {
        1 if short => (1, [2, 2]),
        1 if small => {
            if many || filters > TILE3_SMALL_MAP_MAX_FILTERS {
                (2, [2, 2])
            } else {
                (1, [2, 2])
            }
        }
        1 if middle => {
            if most {
                (2, [2, 2])
            } else {
                (1, [2, 2])
            }
        }
        1 if !many => {
            if batch_narrow {
                (1, [2, 2])
            } else {
                (1, [2, 4])
            }
        }
        1 if batch_narrow && !most => (2, [2, 2]),
        1 => (2, [2, 4]),
        _ if pixels >= TILE3_STRIDE2_PAIR_WIDE_MIN_PIXELS
            || (many && pixels >= TILE3_STRIDE2_WIDE_MIN_PIXELS) =>
        {
            (2, [2, 4])
        }
        _ if small && many && filters <= TILE3_STRIDE2_ONE_FILTER_MAX_FILTERS => (2, [1, 2]),
        _ => (2, [2, 2]),
    }
}

/// Every row [`conv_tile3`] names for `target`, in one order: the kernels a load builds.
#[must_use]
pub fn conv_tile3_rows(target: Target) -> Vec<Tile3> {
    let rows: &[(u32, u32, [u32; 2])] = match target {
        Target::Sm86 | Target::Sm89 => &[
            (1, 1, [1, 2]),
            (1, 1, [2, 2]),
            (1, 1, [2, 4]),
            (1, 2, [2, 2]),
            (1, 2, [2, 4]),
            (2, 1, [2, 2]),
            (2, 2, [1, 2]),
            (2, 2, [2, 2]),
            (2, 2, [2, 4]),
        ],
        Target::Sm121a => &[(1, 1, [2, 2]), (1, 1, [2, 4]), (2, 2, [2, 2])],
    };
    rows.iter()
        .map(|&(stride, filters, patch)| Tile3 {
            stride,
            filters,
            patch,
        })
        .collect()
}

/// The threads a launch of [`conv_tile3_f32`] needs for `images` images of `filters` filters by `ho * wo` outputs: a block of
/// [`GRAPH_KERNEL_BLOCK`] for each tile (four patches high and four wide) of sixteen threads' filters of one image.
#[must_use]
pub fn conv_tile3_threads(tile: Tile3, images: u64, filters: u64, ho: u64, wo: u64) -> u64 {
    images
        * filters.div_ceil(16 * u64::from(tile.filters))
        * ho.div_ceil(4 * u64::from(tile.patch[0]))
        * wo.div_ceil(4 * u64::from(tile.patch[1]))
        * u64::from(GRAPH_KERNEL_BLOCK)
}

/// Builds the tiled 3x3 Conv of one group (`graph_conv_tile3_s{stride}f{filters}p{rows}{columns}_f32`): the parameters of [`conv_f32`], for
/// a 3x3 kernel, one group, no dilation and the tile's stride on both axes, any padding. **Each output is the sum [`conv_direct3_f32`]
/// computes, bit for bit**: `acc + f32(x * w)` from `+0.0` over the channels, kernel rows and kernel columns in that order, one rounded
/// product and one rounded sum a term, a padding tap the product `+0.0 * w`, the bias last. **A block of 256 threads computes sixteen
/// groups of the tile's filters by a tile of outputs of one image four patches high and four wide**: a stage of [`TILE3_CHUNK`] input
/// channels (the block's weights, twelve floats a filter, and the input window the tile reads, an even count of floats a row, a position
/// outside the image a staged `+0.0`) is held in shared memory, a thread owns its filters by its patch of outputs and reads its window by
/// pairs and its weights by quads from there (a warp is eight filter groups by one row of four patches, so its weight quads take one pass
/// of the banks), a whole stage runs as one straight body so a channel's reads and products overlap the sums before them, and the next
/// stage's loads are in flight while this stage's products run. A thread's sums are its own chains, so the tile changes no bit. Launch
/// [`conv_tile3_threads`] threads. With a `tail` the kernel also runs that chain on each result before its store (see [`ConvTail`]); its
/// pointers `tin{k}` follow `out`. `widths` as [`conv_f32`]'s: the window is staged in shared memory as `binary32` whatever `x`'s width.
///
/// # Errors
/// A tile outside the rows a table may name, more widths than activation operands, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn conv_tile3_f32(
    target: Target,
    tile: Tile3,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    if !matches!(tile.stride, 1 | 2)
        || !matches!(tile.filters, 1 | 2)
        || !TILE3_PATCHES.contains(&tile.patch)
    {
        return Err(EmitError::BadName("a tile of the 3x3 Conv".to_owned()));
    }
    let (s, ft, [patch_h, patch_w]) = (tile.stride, tile.filters, tile.patch);
    let name = format!("graph_conv_tile3_s{s}f{ft}p{patch_h}{patch_w}_f32");
    let mut k = conv_setup(&name, target, tail, widths)?;
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let (side_h, side_w) = (4 * patch_h, 4 * patch_w);
    let chunk = TILE3_CHUNK;
    // the block's filters, the sides of the window the block reads and of the window a thread reads
    let bf = 16 * ft;
    let (wsb_h, wsb_w) = ((side_h - 1) * s + 3, (side_w - 1) * s + 3);
    // a staged window row is an even count of floats and a staged filter twelve, so a thread (its first column even: every patch is an even
    // count of columns wide) reads pairs of its window and quads of its weights
    let pitch = wsb_w + (wsb_w & 1);
    // a filter group's staged weights: twelve floats a filter, and four more past a pair so the quads of a quarter warp meet no bank twice
    let gs = ft * 12 + 4 * (ft - 1);
    let (ws_h, ws_w) = ((patch_h - 1) * s + 3, (patch_w - 1) * s + 3);
    let w_floats = chunk * bf * 9;
    let x_floats = chunk * wsb_h * pitch;
    let x_base = chunk * 16 * gs * 4;
    k.shared(x_base + x_floats * 4, 0);
    let w_loads = w_floats.div_ceil(GRAPH_KERNEL_BLOCK);
    let x_loads = x_floats.div_ceil(GRAPH_KERNEL_BLOCK);
    let (x, w, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let mut word = |name: &str| k.ld_param(name);
    let (channels, height, width, filters, ho, wo, pt, pl, has_bias) = (
        word("channels")?,
        word("height")?,
        word("width")?,
        word("filters")?,
        word("out_h")?,
        word("out_w")?,
        word("pad_top")?,
        word("pad_left")?,
        word("has_bias")?,
    );
    let u = |k: &mut KernelBuilder| r32(k);
    // the block's tile: columns fastest, then rows, then filter blocks, then images
    let (tid, blk, tw, th, nfb, tx, ty, fb, n, t) = (
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    k.line(format!("add.u32 {tw}, {wo}, {};", side_w - 1));
    k.line(format!("div.u32 {tw}, {tw}, {side_w};"));
    k.line(format!("add.u32 {th}, {ho}, {};", side_h - 1));
    k.line(format!("div.u32 {th}, {th}, {side_h};"));
    k.line(format!("add.u32 {nfb}, {filters}, {};", bf - 1));
    k.line(format!("div.u32 {nfb}, {nfb}, {bf};"));
    k.line(format!("rem.u32 {tx}, {blk}, {tw};"));
    k.line(format!("div.u32 {t}, {blk}, {tw};"));
    k.line(format!("rem.u32 {ty}, {t}, {th};"));
    k.line(format!("div.u32 {t}, {t}, {th};"));
    k.line(format!("rem.u32 {fb}, {t}, {nfb};"));
    k.line(format!("div.u32 {n}, {t}, {nfb};"));
    // the thread: its filter group and its patch of the 4 x 4 grid
    let (fgi, ppy, ppx, by0, bx0, plane, m_first) = (
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
    );
    // a warp is eight filter groups by one row of four patches, so its four quarter warps read the same eight weight quads and a warp reads
    // its weights in one pass of the banks: thread bits 0-2 the group's low bits, 3-4 the patch column, 5 the group's high bit, 6-7 the
    // patch row
    k.line(format!("and.b32 {fgi}, {tid}, 7;"));
    k.line(format!("shr.u32 {t}, {tid}, 2;"));
    k.line(format!("and.b32 {t}, {t}, 8;"));
    k.line(format!("or.b32 {fgi}, {fgi}, {t};"));
    k.line(format!("shr.u32 {ppx}, {tid}, 3;"));
    k.line(format!("and.b32 {ppx}, {ppx}, 3;"));
    k.line(format!("shr.u32 {ppy}, {tid}, 6;"));
    // the window's first row and column in the image, wrapped below zero: a position is inside when it is below the extent unsigned
    k.line(format!("mul.lo.u32 {by0}, {ty}, {};", side_h * s));
    k.line(format!("sub.u32 {by0}, {by0}, {pt};"));
    k.line(format!("mul.lo.u32 {bx0}, {tx}, {};", side_w * s));
    k.line(format!("sub.u32 {bx0}, {bx0}, {pl};"));
    k.line(format!("mul.lo.u32 {plane}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {m_first}, {fb}, {bf};"));
    let sm = rd(&mut k);
    k.line(format!("mov.u64 {sm}, smem;"));
    let (a, b, ok2) = (u(&mut k), u(&mut k), pred(&mut k));
    // the stage's loads a thread makes: element `tid + 256 q` of the weights `[channel][filter][tap]` and of the window `[channel][row][column]`
    struct Load {
        ok: Reg,
        channel: Reg,
        global: Reg,
        shared: Reg,
        stored: Reg,
        ahead: Ahead,
    }
    let in_group = u(&mut k);
    let mut w_load = Vec::new();
    for q in 0..w_loads {
        let (ok, channel, global, shared, stored) = (
            pred(&mut k),
            u(&mut k),
            rd(&mut k),
            rd(&mut k),
            pred(&mut k),
        );
        let value = f32r(&mut k);
        let load = Load {
            ok,
            channel,
            global,
            shared,
            stored,
            ahead: Ahead::new(&mut k, value, Stored::F32),
        };
        let i = u(&mut k);
        k.line(format!("add.u32 {i}, {tid}, {};", q * GRAPH_KERNEL_BLOCK));
        k.line(format!("setp.lt.u32 {}, {i}, {w_floats};", load.stored));
        k.line(format!("rem.u32 {a}, {i}, 9;"));
        k.line(format!("div.u32 {t}, {i}, 9;"));
        k.line(format!("rem.u32 {b}, {t}, {bf};"));
        k.line(format!("div.u32 {}, {t}, {bf};", load.channel));
        // the staged place: `(channel * 16 + group) * gs + (filter % ft) * 12 + tap`
        k.line(format!("div.u32 {t}, {b}, {ft};"));
        k.line(format!("mad.lo.u32 {t}, {}, 16, {t};", load.channel));
        k.line(format!("mul.lo.u32 {t}, {t}, {gs};"));
        k.line(format!("add.u32 {t}, {t}, {a};"));
        k.line(format!("rem.u32 {in_group}, {b}, {ft};"));
        k.line(format!("mad.lo.u32 {t}, {in_group}, 12, {t};"));
        k.line(format!("add.u32 {b}, {b}, {m_first};"));
        k.line(format!("setp.lt.u32 {}, {b}, {filters};", load.ok));
        k.line(format!("and.pred {0}, {0}, {1};", load.ok, load.stored));
        // w[(filter * channels + channel) * 9 + tap]
        k.line(format!(
            "mad.lo.u32 {b}, {b}, {channels}, {};",
            load.channel
        ));
        k.line(format!("mad.lo.u32 {b}, {b}, 9, {a};"));
        k.line(format!("mad.wide.u32 {}, {b}, 4, {w};", load.global));
        k.line(format!("mad.wide.u32 {}, {t}, 4, {sm};", load.shared));
        w_load.push(load);
    }
    let mut x_load = Vec::new();
    for q in 0..x_loads {
        let (ok, channel, global, shared, stored) = (
            pred(&mut k),
            u(&mut k),
            rd(&mut k),
            rd(&mut k),
            pred(&mut k),
        );
        let value = f32r(&mut k);
        let load = Load {
            ok,
            channel,
            global,
            shared,
            stored,
            ahead: Ahead::new(&mut k, value, x_width),
        };
        let i = u(&mut k);
        k.line(format!("add.u32 {i}, {tid}, {};", q * GRAPH_KERNEL_BLOCK));
        k.line(format!("setp.lt.u32 {}, {i}, {x_floats};", load.stored));
        k.line(format!("rem.u32 {a}, {i}, {pitch};"));
        k.line(format!("div.u32 {t}, {i}, {pitch};"));
        k.line(format!("rem.u32 {b}, {t}, {wsb_h};"));
        k.line(format!("div.u32 {}, {t}, {wsb_h};", load.channel));
        // the position in the image: row `by0 + b`, column `bx0 + a`
        k.line(format!("add.u32 {b}, {b}, {by0};"));
        k.line(format!("add.u32 {a}, {a}, {bx0};"));
        k.line(format!("setp.lt.u32 {}, {b}, {height};", load.ok));
        k.line(format!("setp.lt.u32 {ok2}, {a}, {width};"));
        k.line(format!("and.pred {0}, {0}, {ok2};", load.ok));
        k.line(format!("and.pred {0}, {0}, {1};", load.ok, load.stored));
        // x[((image * channels + channel) * height + row) * width + column]
        k.line(format!("mad.lo.u32 {b}, {b}, {width}, {a};"));
        k.line(format!(
            "mad.lo.u32 {a}, {n}, {channels}, {};",
            load.channel
        ));
        k.line(format!("mad.lo.u32 {b}, {a}, {plane}, {b};"));
        emit_stored_address(&mut k, load.global, x, b, x_width);
        k.line(format!("mad.wide.u32 {}, {i}, 4, {sm};", load.shared));
        k.line(format!("add.u64 {0}, {0}, {x_base};", load.shared));
        x_load.push(load);
    }
    // the loads of the stage that starts at channel `base`: a channel past the last one, a filter past the last one and a position outside the
    // image load nothing and hold `+0.0`
    let (step_w, step_x, at, live) = (rd(&mut k), rd(&mut k), rd(&mut k), pred(&mut k));
    let emit_loads = |k: &mut KernelBuilder, base: Reg| {
        k.line(format!("mul.wide.u32 {step_w}, {base}, 36;"));
        k.line(format!("mul.wide.u32 {step_x}, {base}, {plane};"));
        k.line(format!(
            "shl.b64 {step_x}, {step_x}, {};",
            x_width.bytes().trailing_zeros()
        ));
        for (loads, step) in [(&w_load, step_w), (&x_load, step_x)] {
            for load in loads {
                k.line(format!("add.u32 {t}, {base}, {};", load.channel));
                k.line(format!("setp.lt.u32 {live}, {t}, {channels};"));
                k.line(format!("and.pred {live}, {live}, {};", load.ok));
                load.ahead.zero(k);
                k.line(format!("add.u64 {at}, {}, {step};", load.global));
                load.ahead.load(k, &format!("@{live} "), &at.to_string());
            }
        }
    };
    // a thread's reads: its window starts at row `rows s ppy`, column `columns s ppx` of the block's; its filters at group `fgi`
    let (read_x, read_w, px, pw) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mul.lo.u32 {a}, {ppy}, {};", patch_h * s * pitch));
    k.line(format!("mad.lo.u32 {a}, {ppx}, {}, {a};", patch_w * s));
    k.line(format!("mad.wide.u32 {read_x}, {a}, 4, {sm};"));
    k.line(format!("add.u64 {read_x}, {read_x}, {x_base};"));
    k.line(format!("mul.lo.u32 {a}, {fgi}, {};", gs * 4));
    k.line(format!("mad.wide.u32 {read_w}, {a}, 1, {sm};"));
    // the sums: `acc[f][p]` for filter `f` of the thread and output `p` of its patch (row, then column)
    let patch = patch_h * patch_w;
    let acc: Vec<Reg> = (0..ft * patch).map(|_| f32r(&mut k)).collect();
    for sum in &acc {
        k.line(format!("mov.f32 {sum}, 0f00000000;"));
    }
    let xv: Vec<Reg> = (0..ws_h * ws_w).map(|_| f32r(&mut k)).collect();
    let wv: Vec<Reg> = (0..ft * 12).map(|_| f32r(&mut k)).collect();
    let spare = f32r(&mut k);
    let prods: Vec<Reg> = (0..patch).map(|_| f32r(&mut k)).collect();
    let (c0, cnext, cn, kk, done) = (u(&mut k), u(&mut k), u(&mut k), u(&mut k), pred(&mut k));
    k.line(format!("mov.u32 {c0}, 0;"));
    emit_loads(&mut k, c0);
    k.label("LSTAGE")?;
    k.line(format!("setp.ge.u32 {done}, {c0}, {channels};"));
    k.line(format!("@{done} bra LEPI;"));
    for load in w_load.iter().chain(&x_load) {
        load.ahead.widen(&mut k);
        k.line(format!(
            "@{} st.shared.f32 [{}], {};",
            load.stored, load.shared, load.ahead.value
        ));
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {cnext}, {c0}, {chunk};"));
    emit_loads(&mut k, cnext);
    // the channels of this stage, in order
    k.line(format!("sub.u32 {cn}, {channels}, {c0};"));
    k.line(format!("min.u32 {cn}, {cn}, {chunk};"));
    k.line(format!("mov.u32 {kk}, 0;"));
    k.line(format!("mov.u64 {px}, {read_x};"));
    k.line(format!("mov.u64 {pw}, {read_w};"));
    // one channel's terms, its window and weights `x_at` and `w_at` bytes past the thread's reads
    let channel = |k: &mut KernelBuilder, x_at: u32, w_at: u32| {
        for i in 0..ws_h {
            for j in (0..ws_w).step_by(2) {
                let first = xv[(i * ws_w + j) as usize];
                // an odd window's last pair reads one float past it into a register no product reads
                let second = if j + 1 < ws_w {
                    xv[(i * ws_w + j + 1) as usize]
                } else {
                    spare
                };
                k.line(format!(
                    "ld.shared.v2.f32 {{{first}, {second}}}, [{px}+{}];",
                    x_at + (i * pitch + j) * 4
                ));
            }
        }
        for (q, r) in wv.chunks(4).enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{pw}+{}];",
                r[0],
                r[1],
                r[2],
                r[3],
                w_at as usize + q * 16
            ));
        }
        // each tap's products over the patch first, then its sums: a sum's terms stay in the reference's order (kernel row, then column)
        for f in 0..ft {
            for i in 0..3 {
                for j in 0..3 {
                    let weight = wv[(f * 12 + i * 3 + j) as usize];
                    for p in 0..patch {
                        let (py, pxo) = (p / patch_w, p % patch_w);
                        let value = xv[((i + py * s) * ws_w + j + pxo * s) as usize];
                        k.line(format!(
                            "mul.rn.f32 {}, {value}, {weight};",
                            prods[p as usize]
                        ));
                    }
                    for p in 0..patch as usize {
                        let sum = acc[(f * patch) as usize + p];
                        k.line(format!("add.rn.f32 {sum}, {sum}, {};", prods[p]));
                    }
                }
            }
        }
    };
    let (x_step, w_step) = (wsb_h * pitch * 4, 16 * gs * 4);
    // a whole stage runs its channels as one straight body, so a channel's reads and products overlap the sums before them; a stage short
    // of channels (the last) runs them one at a time
    k.line(format!("setp.lt.u32 {done}, {cn}, {chunk};"));
    k.line(format!("@{done} bra LCH;"));
    for c in 0..chunk {
        channel(&mut k, c * x_step, c * w_step);
    }
    k.line("bra LCHEND;");
    k.label("LCH")?;
    k.line(format!("setp.ge.u32 {done}, {kk}, {cn};"));
    k.line(format!("@{done} bra LCHEND;"));
    channel(&mut k, 0, 0);
    k.line(format!("add.u64 {px}, {px}, {x_step};"));
    k.line(format!("add.u64 {pw}, {pw}, {w_step};"));
    k.line(format!("add.u32 {kk}, {kk}, 1;"));
    k.line("bra LCH;");
    k.label("LCHEND")?;
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {c0}, {cnext};"));
    k.line("bra LSTAGE;");
    k.label("LEPI")?;
    // the bias last, then the store of the sums that are inside the tensor
    let (no_bias, bsum, m, oy, ox, oi) = (
        pred(&mut k),
        f32r(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
        u(&mut k),
    );
    let (valid_m, valid, bp, op) = (pred(&mut k), pred(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    for f in 0..ft {
        k.line(format!("mad.lo.u32 {m}, {fgi}, {ft}, {m_first};"));
        k.line(format!("add.u32 {m}, {m}, {f};"));
        k.line(format!("setp.lt.u32 {valid_m}, {m}, {filters};"));
        k.line(format!("mad.wide.u32 {bp}, {m}, 4, {bias};"));
        k.line(format!("mov.f32 {bsum}, 0f00000000;"));
        k.line(format!("@{valid_m} ld.global.f32 {bsum}, [{bp}];"));
        for p in 0..patch {
            let sum = acc[(f * patch + p) as usize];
            let skip = format!("NB{f}{p}");
            k.line(format!("@{no_bias} bra {skip};"));
            k.line(format!("add.rn.f32 {sum}, {sum}, {bsum};"));
            k.label(&skip)?;
            k.line(format!("mad.lo.u32 {oy}, {ty}, {side_h}, {};", p / patch_w));
            k.line(format!("mad.lo.u32 {oy}, {ppy}, {patch_h}, {oy};"));
            k.line(format!("mad.lo.u32 {ox}, {tx}, {side_w}, {};", p % patch_w));
            k.line(format!("mad.lo.u32 {ox}, {ppx}, {patch_w}, {ox};"));
            k.line(format!("setp.lt.u32 {valid}, {oy}, {ho};"));
            k.line(format!("and.pred {valid}, {valid}, {valid_m};"));
            k.line(format!("setp.lt.u32 {ok2}, {ox}, {wo};"));
            k.line(format!("and.pred {valid}, {valid}, {ok2};"));
            // out[((image * filters + filter) * out_h + row) * out_w + column]
            k.line(format!("mad.lo.u32 {oi}, {n}, {filters}, {m};"));
            k.line(format!("mad.lo.u32 {oi}, {oi}, {ho}, {oy};"));
            k.line(format!("mad.lo.u32 {oi}, {oi}, {wo}, {ox};"));
            emit_stored_address(&mut k, op, out, oi, out_width);
            if let Some(tail) = tail {
                // a sum past the last filter, row or column has no element: its tail loads nothing and stores nothing
                let past = format!("NT{f}{p}");
                k.line(format!("@!{valid} bra {past};"));
                let result = emit_thread_tail(
                    &mut k,
                    tail,
                    (sum, oi, m),
                    (&format!("t{f}_{p}_"), None),
                    tail_inputs(widths, 2),
                )?;
                emit_store(&mut k, "", &op.to_string(), result, out_width);
                k.label(&past)?;
            } else {
                emit_store(
                    &mut k,
                    &format!("@{valid} "),
                    &op.to_string(),
                    sum,
                    out_width,
                );
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// Filters (output channels) one block of [`PointwiseTile::Wide`] and of [`conv_row_f32`] computes.
pub const POINTWISE_BLOCK_FILTERS: u64 = 64;
/// Pixels one block of [`PointwiseTile::Wide`] and of [`conv_row_f32`] computes.
pub const POINTWISE_BLOCK_PIXELS: u64 = 32;
/// Channels one chunk of [`conv_pointwise_f32`] stages in shared memory.
const POINTWISE_CHUNK: u32 = 16;

/// The threads a launch of the wide tile ([`PointwiseTile::Wide`]) or of [`conv_row_f32`] needs for a Conv with `total` outputs and `filters`
/// output channels: a block of [`GRAPH_KERNEL_BLOCK`] threads for each tile of [`POINTWISE_BLOCK_FILTERS`] filters by [`POINTWISE_BLOCK_PIXELS`] pixels, so the grid is the tile count.
#[must_use]
pub fn pointwise_threads(total: u64, filters: u64) -> u64 {
    let pixels = total / filters.max(1);
    pixels.div_ceil(POINTWISE_BLOCK_PIXELS)
        * filters.div_ceil(POINTWISE_BLOCK_FILTERS)
        * u64::from(GRAPH_KERNEL_BLOCK)
}

/// Builds `graph_conv_pointwise_{tile}_f32` ([`PointwiseTile::label`]): the parameters of [`conv_f32`] (the same pointers and [`CONV_WORDS`]), for
/// a 1x1 kernel with no padding and stride 1. **A block computes the tile's filters by its pixels** ([`PointwiseTile::shape`]: a thread four or
/// eight filters by one, two or four pixels), staging 16 channels of the weights and of the input in shared memory at a time. Every output is
/// still `acc + f32(x * w)` over the channels in order, from `+0.0`, the bias last, each product and sum rounded on its own: the bits of the
/// reference whatever the tile, with the loads of the weights and the input shared by the threads of the block instead of repeated by each.
/// Launch [`PointwiseTile::threads`] threads in blocks of [`PointwiseTile::block`] (the grid is the tile count). With a `tail` the kernel also
/// runs that chain on each result before its store (see [`ConvTail`]); its pointers `tin{k}` follow `out`. `widths` as [`conv_f32`]'s.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn conv_pointwise_f32(
    target: Target,
    tile: PointwiseTile,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let (per_thread, shape, _) = tile.shape(target);
    let name = format!("graph_conv_pointwise_{}_f32", tile.label());
    conv_pointwise_shaped(
        target,
        &stored_name(
            tail.map_or(name.as_str(), |tail| tail.name.as_str()),
            widths,
            conv_operands(tail),
        )?,
        per_thread,
        PointwiseRoad::Conv,
        shape,
        tail,
        PointwiseWidths {
            x: width_of(widths, 0),
            w: Stored::F32,
            out: width_of(widths, 1),
            tins: tail_inputs(widths, 2),
        },
    )
}

/// **A block of the pointwise Conv** ([`conv_pointwise_f32`], and of its split sum, [`conv_pointwise_split_f32`]). Every tile computes the same
/// ordered sums, so a tile moves only the time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PointwiseTile {
    /// 64 filters by 32 pixels, a thread 4 by 2 (256 threads).
    Wide,
    /// The target's row of [`pointwise_small_shape`], a thread 4 by 2.
    Half,
    /// 64 filters by 16 pixels, a thread 4 by 1 (256 threads).
    Narrow,
    /// 32 filters by 64 pixels, a thread 4 by 4 (128 threads): sixteen sums a thread, for a launch of many tiles.
    Deep,
    /// 16 filters by 32 pixels, a thread 4 by 2 (64 threads).
    Quarter,
    /// 16 filters by 16 pixels, a thread 4 by 1 (64 threads): for a launch of few tiles.
    Slim,
}

impl PointwiseTile {
    /// Every tile, in a fixed order.
    pub const ALL: [Self; 6] = [
        Self::Wide,
        Self::Half,
        Self::Narrow,
        Self::Deep,
        Self::Quarter,
        Self::Slim,
    ];

    /// `((filters, pixels) a thread, (groups of filters, groups of pixels), threads a block)` on `target`.
    #[must_use]
    pub const fn shape(self, target: Target) -> ((u32, u32), (u32, u32), u32) {
        let (per_thread, (groups, pairs)) = match self {
            Self::Wide => ((4, 2), (16, 16)),
            Self::Narrow => ((4, 1), (16, 16)),
            Self::Half => ((4, 2), pointwise_small_shape(target).0),
            Self::Deep => ((4, 4), (8, 16)),
            Self::Quarter => ((4, 2), (4, 16)),
            Self::Slim => ((4, 1), (4, 16)),
        };
        (per_thread, (groups, pairs), groups * pairs)
    }

    /// Threads of one block of this tile on `target`.
    #[must_use]
    pub const fn block(self, target: Target) -> u32 {
        self.shape(target).2
    }

    /// The threads one launch (or one part of a split launch) of this tile needs for a Conv with `total` outputs and `filters` output channels
    /// (a block a tile).
    #[must_use]
    pub fn threads(self, target: Target, total: u64, filters: u64) -> u64 {
        let (per_thread, shape, _) = self.shape(target);
        pointwise_tile_threads(total, filters, per_thread, shape)
    }

    /// The tile's name in its kernels' names.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wide => "wide",
            Self::Half => "half",
            Self::Narrow => "narrow",
            Self::Deep => "deep",
            Self::Quarter => "quarter",
            Self::Slim => "slim",
        }
    }
}

/// Whether [`conv_pointwise_tile_f32`] builds a tile of `per_thread` (filters, pixels) a thread over `(groups, pixel groups)` threads: four or
/// eight filters and one, two or four pixels a thread, power-of-two groups and blocks, at least as many threads as the block's pixels, and loads
/// the threads divide.
#[must_use]
pub fn pointwise_tile_builds((filters, pixels): (u32, u32), (groups, pairs): (u32, u32)) -> bool {
    let threads = groups * pairs;
    let block_pixels = pairs * pixels;
    // the weights `[16][filters + 4]` and the input `[16][pixels]` of a chunk, within the static shared memory of a block
    let shared_bytes = 16 * (filters * groups + 4) * 4 + 16 * block_pixels * 4;
    matches!(filters, 4 | 8)
        && matches!(pixels, 1 | 2 | 4)
        && shared_bytes <= 48 * 1024
        && groups.is_power_of_two()
        && pairs.is_power_of_two()
        && threads % 16 == 0
        && threads >= block_pixels
        && threads <= 1024
        && (filters * groups) % (threads / 16) == 0
        && (16 * block_pixels) % threads == 0
}

/// The threads a launch of [`conv_pointwise_tile_f32`] needs for a Conv of `total` outputs and `filters` output channels: a block a tile.
#[must_use]
pub fn pointwise_tile_threads(
    total: u64,
    filters: u64,
    (per_filters, per_pixels): (u32, u32),
    (groups, pairs): (u32, u32),
) -> u64 {
    let pixels = total / filters.max(1);
    pixels.div_ceil(u64::from(pairs * per_pixels))
        * filters.div_ceil(u64::from(per_filters * groups))
        * u64::from(groups * pairs)
}

/// Builds `graph_conv_pointwise_{f}x{p}_{g}x{q}_f32`: [`conv_pointwise_f32`] with a thread `f` filters by `p` pixels and a block `g` groups of
/// filters by `q` groups of pixels ([`pointwise_tile_builds`]): the same ordered sum of every output as the other pointwise kernels, by
/// construction; the shapes of [`PointwiseTile`] are the ones tests hold to the bits. Launch [`pointwise_tile_threads`] threads in blocks of
/// `g * q`. The diagnostic of tile shapes (`--example pointwise_rows -- tiles`), which times them and never reads their outputs. `widths`
/// are the stored widths of `x` and `out`.
///
/// # Errors
/// A tile [`pointwise_tile_builds`] refuses, more widths than activation operands, or a builder error.
pub fn conv_pointwise_tile_f32(
    target: Target,
    per_thread: (u32, u32),
    shape: (u32, u32),
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    if !pointwise_tile_builds(per_thread, shape) {
        return Err(EmitError::BadName(format!(
            "a pointwise tile of {per_thread:?} a thread over {shape:?} threads"
        )));
    }
    conv_pointwise_shaped(
        target,
        &stored_name(
            &format!(
                "graph_conv_pointwise_{}x{}_{}x{}_f32",
                per_thread.0, per_thread.1, shape.0, shape.1
            ),
            widths,
            2,
        )?,
        per_thread,
        PointwiseRoad::Conv,
        shape,
        None,
        PointwiseWidths {
            x: width_of(widths, 0),
            w: Stored::F32,
            out: width_of(widths, 1),
            tins: &[],
        },
    )
}

/// The channels a part of a split sum of `channels` over `parts` parts takes: an equal share rounded up to whole chunks of the kernel's staging
/// (16), so every part but the last sums whole chunks; the last takes what is left, and a share past the sum leaves later parts empty (an
/// empty part writes `+0.0`).
#[must_use]
pub fn pointwise_split_span(channels: u64, parts: u64) -> u64 {
    channels
        .div_ceil(parts.max(1))
        .div_ceil(u64::from(POINTWISE_CHUNK))
        * u64::from(POINTWISE_CHUNK)
}

/// Builds `graph_conv_pointwise_split_{tile}_f32` ([`PointwiseTile::label`]): one part of a **split sum** of the pointwise Conv. The pointers `x w out` (no bias)
/// and [`CONV_WORDS`], then `kspan`. The grid is `parts` times the tile's ([`PointwiseTile::threads`]); block `b` is tile `b % tiles` of part
/// `p = b / tiles`, which sums channels `[p kspan, min((p + 1) kspan, channels))` in order, each `acc + f32(x * w)` from `+0.0` as the unsplit
/// kernels do, and stores the sum at `out[p total + element]`. [`conv_split_combine_f32`] adds the parts. The parts' count is a function of the
/// shape of one image only, so an output's bits do not depend on the images of the launch or on the seats. The part's index `p total + element`
/// is 32-bit: a launch keeps `parts * total` below 2³². `widths` is the stored width of `x` alone: the parts are sums and stay `binary32`.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn conv_pointwise_split_f32(
    target: Target,
    tile: PointwiseTile,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let (per_thread, shape, _) = tile.shape(target);
    conv_pointwise_shaped(
        target,
        &stored_name(
            &format!("graph_conv_pointwise_split_{}_f32", tile.label()),
            widths,
            1,
        )?,
        per_thread,
        PointwiseRoad::Split,
        shape,
        None,
        PointwiseWidths {
            x: width_of(widths, 0),
            w: Stored::F32,
            out: Stored::F32,
            tins: &[],
        },
    )
}

/// The shortest sum the 3090's rows split ([`pointwise_split`]).
const AMPERE_SPLIT_MIN_CHANNELS: u64 = 512;
/// The most [`PointwiseTile::Half`] tiles one image may have for the 3090's rows to split it: past it the unsplit grid fills the card.
const AMPERE_SPLIT_MAX_TILES: u64 = 96;
/// The half tiles a split launch of one image aims at on the 3090's rows: parts are `this / tiles`, so a split's partial sums of one image are
/// at most `this` half tiles (32 filters by 16 pixels) of the output.
const AMPERE_SPLIT_TILES: u64 = 288;
/// The fewest channels a part of the 3090's rows sums.
const AMPERE_SPLIT_MIN_SPAN: u64 = 128;
/// The most parts of the 3090's rows.
const AMPERE_SPLIT_MAX_PARTS: u64 = 8;
/// The fewest filters the 3090's rows split with the deep tile; fewer take the half tile.
const AMPERE_SPLIT_DEEP_MIN_FILTERS: u64 = 512;

/// **The split of a pointwise Conv's sum on `target`**: `Some((tile, parts))` where a Conv of `channels` input channels to `filters` filters
/// over `pixels` positions **of one image** runs [`conv_pointwise_split_f32`] over `parts` parts and [`conv_split_combine_f32`], `None` where it
/// runs one of the unsplit kernels. A constant table of the target and the shape of one image: never of the images of the launch, the seats or
/// the card's multiprocessors, so an output's bits are one function of its own row on every card of an architecture (the parts change the
/// order of the sum, a split is not the unsplit kernels' bits; `tests/graph_conv_split.rs` holds every row to the definition, alone and among
/// other images).
///
/// | target | rows |
/// | --- | --- |
/// | `Sm86` | a sum of at least 512 channels whose one image is at most 96 half tiles: parts `min(288 / tiles, channels / 128, 8)`, from 2; the deep tile from 512 filters, else the half tile (a part's tile moves no bit: the deep tile replaced the wide one, 60.0 to 55.0 us at two images and 129.8 to 99.1 at four, `sm86-pointwise-split-tiles-20261201.md`). Measured on a 3090 when the rows were drawn, on the wide tile (`--example pointwise_rows -- split`, 2026-12-01, an earlier sweep than the deep tile's): Supertonic-3's 2048 to 512 at 96 positions two images a launch 97.6 to 63.9 us (3 parts, the combine included), 1024 to 256 at 90 45.3 to 14.8 us (half, 6), 512 to 144 at 96 24.3 to 11.2 us (half, 4); no vision graph's Conv splits (their gains at one image turn to losses at four). |
/// | `Sm89` | none until a 4090 measures its rows (a split changes the bits of a Conv) |
/// | `Sm121a` | none yet: the GB10's session times its rows |
#[must_use]
pub fn pointwise_split(
    target: Target,
    channels: u64,
    filters: u64,
    pixels: u64,
) -> Option<(PointwiseTile, u64)> {
    match target {
        Target::Sm86 => {
            let tiles = pixels.div_ceil(16) * filters.div_ceil(32);
            if channels < AMPERE_SPLIT_MIN_CHANNELS || tiles == 0 || tiles > AMPERE_SPLIT_MAX_TILES
            {
                return None;
            }
            let parts = (AMPERE_SPLIT_TILES / tiles)
                .min(channels / AMPERE_SPLIT_MIN_SPAN)
                .min(AMPERE_SPLIT_MAX_PARTS);
            let tile = if filters >= AMPERE_SPLIT_DEEP_MIN_FILTERS {
                PointwiseTile::Deep
            } else {
                PointwiseTile::Half
            };
            (parts >= 2).then_some((tile, parts))
        }
        Target::Sm89 | Target::Sm121a => None,
    }
}

/// The tiles [`pointwise_split`] names on `target`: the split kernels a load of that target builds.
#[must_use]
pub const fn pointwise_split_tiles(target: Target) -> &'static [PointwiseTile] {
    match target {
        Target::Sm86 => &[PointwiseTile::Deep, PointwiseTile::Half],
        Target::Sm89 | Target::Sm121a => &[],
    }
}

/// **The most elements a split's parts hold for one image** of a pointwise Conv whose sum is `channels` long, of `filters` filters, at most
/// `pixels` positions an image: the bound of `parts * filters * pixels` over every image size up to `pixels` that [`pointwise_split`] splits
/// (zero where none does), so a load sizes the parts' region once, before any binding.
#[must_use]
pub fn pointwise_split_elements(target: Target, channels: u64, filters: u64, pixels: u64) -> u64 {
    let tile = 16 * 32;
    match target {
        Target::Sm86 if channels >= AMPERE_SPLIT_MIN_CHANNELS => {
            // parts times tiles is at most the aim, and a tile holds at most 512 elements; the parts never pass the cap
            (AMPERE_SPLIT_TILES * tile).min(
                AMPERE_SPLIT_MAX_PARTS
                    .saturating_mul(filters)
                    .saturating_mul(pixels),
            )
        }
        _ => 0,
    }
}

/// The words of [`conv_split_combine_f32`] after [`CONV_WORDS`].
pub const SPLIT_COMBINE_WORDS: [&str; 1] = ["parts"];

/// Builds `graph_conv_split_combine_f32`: the sum of a split pointwise Conv's parts. The pointers `part bias out` (`part` the
/// [`conv_pointwise_split_f32`] launch's output, `parts` copies of the output), then a tail's own inputs `tin{k}`, then [`CONV_WORDS`] and
/// `parts`. A thread an output: `part[0] + part[1] + ... + part[parts - 1]`, each add rounded, the parts in ascending order, then the bias
/// (where `has_bias`), then the `tail` chain (see [`ConvTail`]), and the store. Launch `total` threads in blocks of [`GRAPH_KERNEL_BLOCK`], with
/// `parts * total` below 2³² (a part's index is 32-bit). `widths` are the stored widths of `out` and the tail's inputs (`part` holds the
/// parts' sums and is always `binary32`): [`conv_operands`] less one.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn conv_split_combine_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(
        target,
        &stored_name(
            tail.map_or("graph_conv_split_combine_f32", |tail| tail.name.as_str()),
            widths,
            conv_operands(tail) - 1,
        )?,
    )?;
    k.exact_block([GRAPH_KERNEL_BLOCK, 1, 1])?;
    for pointer in ["part", "bias", "out"] {
        k.param(pointer, ArgKind::Ptr)?;
    }
    for (which, class) in tail.iter().flat_map(|tail| tail.inputs.iter().enumerate()) {
        if *class != TailInput::Conv {
            k.param(&format!("tin{which}"), ArgKind::Ptr)?;
        }
    }
    for word in CONV_WORDS.iter().chain(&SPLIT_COMBINE_WORDS) {
        k.param(word, ArgKind::U32)?;
    }
    let (part, bias, out) = (k.ld_param("part")?, k.ld_param("bias")?, k.ld_param("out")?);
    let (filters, out_h, out_w, has_bias, total, parts) = (
        k.ld_param("filters")?,
        k.ld_param("out_h")?,
        k.ld_param("out_w")?,
        k.ld_param("has_bias")?,
        k.ld_param("total")?,
        k.ld_param("parts")?,
    );
    let idx = thread_index(&mut k, total);
    // the output's filter: the element is (image, filter, pixel)
    let (plane, m) = (r32(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {plane}, {out_h}, {out_w};"));
    k.line(format!("div.u32 {m}, {idx}, {plane};"));
    k.line(format!("rem.u32 {m}, {m}, {filters};"));
    let (acc, value, p, at, done) = (
        f32r(&mut k),
        f32r(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
    );
    let first = element_address(&mut k, part, idx);
    k.line(format!("ld.global.f32 {acc}, [{first}];"));
    k.line(format!("mov.u32 {p}, 1;"));
    k.line(format!("mov.u32 {at}, {idx};"));
    k.label("LPART")?;
    k.line(format!("setp.ge.u32 {done}, {p}, {parts};"));
    k.line(format!("@{done} bra LPARTEND;"));
    k.line(format!("add.u32 {at}, {at}, {total};"));
    let next = element_address(&mut k, part, at);
    k.line(format!("ld.global.f32 {value}, [{next}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {value};"));
    k.line(format!("add.u32 {p}, {p}, 1;"));
    k.line("bra LPART;");
    k.label("LPARTEND")?;
    let (no_bias, b) = (pred(&mut k), f32r(&mut k));
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    k.line(format!("@{no_bias} bra STORE;"));
    let bp = element_address(&mut k, bias, m);
    k.line(format!("ld.global.f32 {b}, [{bp}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {b};"));
    k.label("STORE")?;
    let result = match tail {
        Some(tail) => emit_thread_tail(
            &mut k,
            tail,
            (acc, idx, m),
            ("t", None),
            tail_inputs(widths, 1),
        )?,
        None => acc,
    };
    let op = stored_address(&mut k, out, idx, width_of(widths, 0));
    emit_store(&mut k, "", &op.to_string(), result, width_of(widths, 0));
    k.line("ret;");
    k.finish()
}

/// The shape `(groups of four filters, groups of two pixels)` of [`matmul_tiled_f32`]'s block: 8 x 8 is 64 threads over 32 rows by 16 columns.
const MATMUL_TILED_SHAPE: (u32, u32) = (8, 8);

/// Threads of one block of [`matmul_tiled_f32`].
#[must_use]
pub fn matmul_tiled_block() -> u32 {
    let (groups, pairs) = MATMUL_TILED_SHAPE;
    groups * pairs
}

/// **The shape `(groups of four filters, groups of two pixels)` of [`PointwiseTile::Half`]'s block on `target`**, and whether every
/// pointwise Conv of that target takes it: a row a target (a target with a [`pointwise_ladder`] row chooses by the ladder instead). Every shape computes the same ordered sums, so the row moves only the time.
/// Measured by `--example pointwise_rows` (the launches of one Supertonic-3 request and of four vision graphs' pointwise Convs at one and four
/// images, the median of five alternated rounds):
///
/// | Target | Shape | Always | Why |
/// |---|---|---|---|
/// | `Sm121a` | 8 x 16: 128 threads over 32 filters by 32 pixels | yes, but a long sum (see [`pointwise_wide_long_sum`]) | the GB10, 2026-12-01: against the rule of the three tiles, 5.5 to 29.6 % less time a set (Supertonic 9.0 %, YOLOv8n-pose 29.3 % at one image and 14.6 % at four) |
/// | `Sm86`, `Sm89` | 8 x 8: 64 threads over 32 filters by 16 pixels | no | the 4090's rule of the three tiles: the narrow tile under half a wave of wide blocks (or a wave and a quarter over a short sum), this one under a wave, the wide one past it; on the 3090 the split's half tile |
#[must_use]
pub const fn pointwise_small_shape(target: Target) -> ((u32, u32), bool) {
    match target {
        Target::Sm121a => ((8, 16), true),
        Target::Sm86 | Target::Sm89 => ((8, 8), false),
    }
}

/// **Where a target whose [`pointwise_small_shape`] row takes the small block always gives the wide tile back**: `(channels, waves)`, a sum of
/// at least that many channels whose wide tile fills at least that many waves of the card. The GB10, 2026-12-01: Supertonic-3's paired flow
/// step (four images, 2048 channels to 512 filters, two waves of wide blocks) runs 102.8 us on the wide tile against 106.5 on the small block;
/// no vision graph's pointwise Conv sums 1,024 channels. `None` on a target whose rule already chooses the tile by waves.
#[must_use]
pub const fn pointwise_wide_long_sum(target: Target) -> Option<(u64, u64)> {
    match target {
        Target::Sm121a => Some((1024, 2)),
        Target::Sm86 | Target::Sm89 => None,
    }
}

/// **The ladder of a target's unsplit pointwise tiles**: `Some((tiles, quarter waves))` where a pointwise Conv runs the first tile of `tiles`
/// whose launch has at least `quarter waves / 4` blocks a multiprocessor of the card, or the last tile, `None` on a target that chooses among
/// [`PointwiseTile::Wide`], [`PointwiseTile::Half`] and [`PointwiseTile::Narrow`] by its own rule. Every tile computes the same ordered sums,
/// so the ladder moves only the time and may read the launch and the card.
///
/// | target | ladder |
/// | --- | --- |
/// | `Sm86` | deep (32 filters by 64 pixels, a thread 4 by 4), quarter (16 by 32), slim (16 by 16), from a wave and a quarter. Measured on a 3090 (`--example pointwise_rows -- tiles`, 2026-12-01, every tile of 4 or 8 filters by 1, 2 or 4 pixels a thread over blocks of 64 to 256 threads): the launches of one Supertonic-3 request and of four vision graphs at one and four images 55.6 ms under the rule of the three tiles, 44.2 ms under this ladder, 43.6 ms under the fastest tile of every shape; Supertonic-3's 512 to 2048 at 96 positions two images a launch 69.5 to 50.8 us, at 576 positions 177.3 to 134.0 us (deep; `evidence/TF-P02-104/sm86-pointwise-tile-ladder-20261201.md`) |
/// | `Sm89`, `Sm121a` | none: the 4090 has not measured the tiles, the GB10 runs its own row of [`pointwise_small_shape`] |
#[must_use]
pub const fn pointwise_ladder(target: Target) -> Option<(&'static [PointwiseTile], u64)> {
    match target {
        Target::Sm86 => Some((
            &[
                PointwiseTile::Deep,
                PointwiseTile::Quarter,
                PointwiseTile::Slim,
            ],
            5,
        )),
        Target::Sm89 | Target::Sm121a => None,
    }
}

/// **The tile of an unsplit pointwise Conv** of `channels` channels to `filters` filters, `total` outputs a launch, on a card of `target` with
/// `sms` multiprocessors: the target's [`pointwise_ladder`], or else its rule of three tiles (the narrow tile under half a wave of wide blocks, or
/// under a wave and a quarter over a sum of at most 512 channels; the half block under a wave; the wide tile past it; a target whose
/// [`pointwise_small_shape`] row says always takes the half block but where [`pointwise_wide_long_sum`] gives the wide tile back). Every tile
/// answers the same bits, so the choice may read the launch and the card.
#[must_use]
pub fn pointwise_tile(
    target: Target,
    channels: u64,
    filters: u64,
    total: u64,
    sms: u64,
) -> PointwiseTile {
    if let Some((tiles, quarter_waves)) = pointwise_ladder(target) {
        let last = tiles[tiles.len() - 1];
        return tiles
            .iter()
            .copied()
            .find(|tile| {
                4 * tile.threads(target, total, filters) / u64::from(tile.block(target))
                    >= quarter_waves * sms
            })
            .unwrap_or(last);
    }
    let wide_blocks = PointwiseTile::Wide.threads(target, total, filters) / 256;
    let long_sum = pointwise_wide_long_sum(target)
        .is_some_and(|(least, waves)| channels >= least && wide_blocks >= waves * sms);
    if pointwise_small_shape(target).1 {
        return if long_sum {
            PointwiseTile::Wide
        } else {
            PointwiseTile::Half
        };
    }
    if wide_blocks < sms / 2
        || (wide_blocks < sms * 5 / 4 && channels <= POINTWISE_NARROW_MAX_CHANNELS)
    {
        PointwiseTile::Narrow
    } else if wide_blocks < sms {
        PointwiseTile::Half
    } else {
        PointwiseTile::Wide
    }
}

/// The longest sum the rule of three tiles ([`pointwise_tile`]) gives the narrow tile under a wave and a quarter of wide blocks.
const POINTWISE_NARROW_MAX_CHANNELS: u64 = 512;

/// The tiles [`pointwise_tile`] chooses among on `target`: the unsplit pointwise kernels a load of that target builds.
#[must_use]
pub const fn pointwise_tiles(target: Target) -> &'static [PointwiseTile] {
    match pointwise_ladder(target) {
        Some((tiles, _)) => tiles,
        None => &[
            PointwiseTile::Wide,
            PointwiseTile::Half,
            PointwiseTile::Narrow,
        ],
    }
}

/// Builds `graph_matmul_tiled_f32`: the arguments of `graph_matmul_f32` (pointers here `x` the right operand, `w` the left, `out`; the same words), the sum
/// tiled as the pointwise Conv is: the left operand is the weight tile and the right the input tile, a block 32 rows by 16 columns of one batch, each output the
/// ordered `acc + f32(a * b)` over `k` from `+0.0`. Launch blocks of [`matmul_tiled_block`] threads, one a tile ([`matmul_tiled_blocks`]).
/// `widths` are the stored widths of `x`, `w` and `out` (both operands of a MatMul are graph values), then of the tail's inputs. With a
/// `tail` the kernel runs that chain on each product before the store (its pointers `tin{k}` follow `out`; a row is a filter, a column a
/// pixel of one image).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn matmul_tiled_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    conv_pointwise_shaped(
        target,
        &stored_name(
            tail.map_or("graph_matmul_tiled_f32", |tail| tail.name.as_str()),
            widths,
            matmul_operands(tail),
        )?,
        (4, 2),
        PointwiseRoad::MatMul,
        MATMUL_TILED_SHAPE,
        tail,
        PointwiseWidths {
            x: width_of(widths, 0),
            w: width_of(widths, 1),
            out: width_of(widths, 2),
            tins: tail_inputs(widths, 3),
        },
    )
}

/// The blocks (tiles over all batches) of [`matmul_tiled_f32`] for a matmul of `m` rows, `n` columns and `batches` batches.
#[must_use]
pub fn matmul_tiled_blocks(m: u64, n: u64, batches: u64) -> u64 {
    let (groups, pairs) = MATMUL_TILED_SHAPE;
    batches * m.div_ceil(u64::from(4 * groups)) * n.div_ceil(u64::from(2 * pairs))
}

/// Builds `graph_conv_row_f32`: [`conv_pointwise_f32`] for a Conv of one group over a one-row input with a one-row kernel of `kernel_w` columns (any dilation,
/// no padding, stride 1): the sum runs over `channel * kernel_w + column` in the reference's order, each step's input element at
/// `channel * row + column * dilation`. Pointers and words are [`conv_f32`]'s; launch [`pointwise_threads`] threads. `widths` are the stored
/// widths of `x` and `out`.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn conv_row_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    conv_pointwise_shaped(
        target,
        &stored_name("graph_conv_row_f32", widths, 2)?,
        (4, 2),
        PointwiseRoad::Row,
        (16, 16),
        None,
        PointwiseWidths {
            x: width_of(widths, 0),
            w: Stored::F32,
            out: width_of(widths, 1),
            tins: &[],
        },
    )
}

/// What [`conv_pointwise_shaped`] computes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PointwiseRoad {
    /// A pointwise Conv.
    Conv,
    /// A Conv of a one-row kernel ([`conv_row_f32`]).
    Row,
    /// A MatMul ([`matmul_tiled_f32`]).
    MatMul,
    /// One part of a split pointwise Conv ([`conv_pointwise_split_f32`]).
    Split,
}

/// The stored widths of [`conv_pointwise_shaped`]'s operands: the input, the weight tile (a MatMul's left operand), the output and a
/// tail's inputs.
#[derive(Clone, Copy)]
struct PointwiseWidths<'a> {
    x: Stored,
    w: Stored,
    out: Stored,
    tins: &'a [Stored],
}

#[allow(clippy::too_many_lines)]
fn conv_pointwise_shaped(
    target: Target,
    name: &str,
    (per_thread_filters, per_thread_pixels): (u32, u32),
    road: PointwiseRoad,
    (groups, pairs): (u32, u32),
    tail: Option<&ConvTail>,
    widths: PointwiseWidths<'_>,
) -> Result<PtxKernel, EmitError> {
    let (rowconv, matmul, split) = (
        road == PointwiseRoad::Row,
        road == PointwiseRoad::MatMul,
        road == PointwiseRoad::Split,
    );
    let (fp, tp) = (per_thread_filters, per_thread_pixels);
    // a block is `groups` groups of `fp` filters by `pairs` groups of `tp` pixels, a thread one of each: the wide tile 64 filters by 32 pixels with
    // 16 x 16 threads (256), the deep tile 32 by 64 with 8 x 16 (128), the slim tile 16 by 16 with 4 x 16 (64)
    let threads = groups * pairs;
    let block_pixels = u64::from(pairs * tp);
    let block_filters = fp * groups;
    // the weight tile is `block_filters` rows of 16 channels: `a_rows` rows a pass, `a_loads` passes a thread
    let a_rows = threads / 16;
    let a_loads = block_filters / a_rows;
    // the rows of the input tile a thread loads: the tile is 16 channels of `block_pixels`; each thread loads `b_loads` of its elements
    let b_rows = threads / u32::try_from(block_pixels).unwrap_or(32);
    let b_loads = 16 * u32::try_from(block_pixels).unwrap_or(32) / threads;
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([threads, 1, 1])?;
    // a matmul takes the arguments of `graph_matmul_f32` (the left operand is the weight tile, the right one the input tile, no bias)
    let pointers: &[&str] = if matmul || split {
        &["x", "w", "out"]
    } else {
        &["x", "w", "bias", "out"]
    };
    for pointer in pointers {
        k.param(pointer, ArgKind::Ptr)?;
    }
    // the inputs of a tail other than the Conv's result follow `out`
    for (which, class) in tail.iter().flat_map(|tail| tail.inputs.iter().enumerate()) {
        if *class != TailInput::Conv {
            k.param(&format!("tin{which}"), ArgKind::Ptr)?;
        }
    }
    let words: &[&str] = if matmul {
        &["m", "n", "k", "batch0", "a1", "a0", "b1", "b0", "total"]
    } else {
        &CONV_WORDS
    };
    for word in words {
        k.param(word, ArgKind::U32)?;
    }
    // a split's channels a part: a multiple of the chunk, so every part but the last sums whole chunks
    if split {
        k.param("kspan", ArgKind::U32)?;
    }
    assert!(
        !split || (!matmul && !rowconv && tail.is_none()),
        "a split is a pointwise Conv's, with no tail"
    );
    assert!(
        groups.is_power_of_two()
            && u64::from(threads) >= block_pixels
            && matches!(fp, 4 | 8)
            && matches!(tp, 1 | 2 | 4)
            && block_pixels.is_power_of_two()
            && threads % 16 == 0
            && block_filters % a_rows == 0
            && (16 * block_pixels) % u64::from(threads) == 0,
        "a pointwise tile shape the loads divide"
    );
    // the weights as [chunk][filter + 4 pad] (a vector load of four filters), the input as [chunk][pixel]
    let a_stride = block_filters + 4;
    let b_base = POINTWISE_CHUNK * a_stride * 4;
    let b_stride = u32::try_from(block_pixels).unwrap_or(32);
    k.shared(b_base + POINTWISE_CHUNK * b_stride * 4, 0);
    let (x, w, out) = (k.ld_param("x")?, k.ld_param("w")?, k.ld_param("out")?);
    let bias = if matmul || split {
        out
    } else {
        k.ld_param("bias")?
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    // the sizes: a Conv's, or a matmul's read as a Conv of `k` channels, `m` filters and a one-row input of `n` pixels (and zero stand-ins for the rest)
    let (kernel_w, dilation_w, out_h, out_w, channels, filters, height, width, has_bias, total);
    if matmul {
        let mut word = |name: &str| k.ld_param(name);
        (channels, filters, width, total) = (word("k")?, word("m")?, word("n")?, word("total")?);
        (kernel_w, dilation_w, out_h, out_w, height, has_bias) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        );
        for stand_in in [kernel_w, dilation_w, out_h, out_w, has_bias] {
            k.line(format!("mov.u32 {stand_in}, 0;"));
        }
        k.line(format!("mov.u32 {height}, 1;"));
    } else {
        let mut word = |name: &str| k.ld_param(name);
        (kernel_w, dilation_w, out_h, out_w) = (
            word("kernel_w")?,
            word("dilation_w")?,
            word("out_h")?,
            word("out_w")?,
        );
        (channels, filters, height, width, has_bias, total) = (
            word("channels")?,
            word("filters")?,
            word("height")?,
            word("width")?,
            word("has_bias")?,
            word("total")?,
        );
    }
    let (tid, blk, plane, npix, nbx, by, bx, bm0, bp0, tm, tn) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    // the pixels of the output (a row Conv has a one-row input and output: the plane the pixels are cut by is the output's)
    let in_plane = r(&mut k);
    k.line(format!("mul.lo.u32 {in_plane}, {height}, {width};"));
    if rowconv {
        k.line(format!("mul.lo.u32 {plane}, {out_h}, {out_w};"));
    } else {
        k.line(format!("mov.u32 {plane}, {in_plane};"));
    }
    // the sum's length: the channels, or (a row Conv) the channels times the kernel's columns
    let ktot = if rowconv { r(&mut k) } else { channels };
    if rowconv {
        k.line(format!("mul.lo.u32 {ktot}, {channels}, {kernel_w};"));
    }
    // a matmul's batch (two axes: `batch0` the inner extent, strides `a1 a0 b1 b0`) is the block's: its tile index and its operand offsets
    let (bi, a_off, b_off) = (r(&mut k), r(&mut k), r(&mut k));
    if matmul {
        let (tiles, nby, t) = (r(&mut k), r(&mut k), r(&mut k));
        let mut word = |name: &str| k.ld_param(name);
        let (batch0, a1, a0, b1, b0) = (
            word("batch0")?,
            word("a1")?,
            word("a0")?,
            word("b1")?,
            word("b0")?,
        );
        k.line(format!("mov.u32 {npix}, {width};"));
        k.line(format!("add.u32 {nbx}, {npix}, {};", block_pixels - 1));
        k.line(format!("div.u32 {nbx}, {nbx}, {block_pixels};"));
        k.line(format!("add.u32 {nby}, {filters}, {};", block_filters - 1));
        k.line(format!("div.u32 {nby}, {nby}, {block_filters};"));
        k.line(format!("mul.lo.u32 {tiles}, {nbx}, {nby};"));
        k.line(format!("div.u32 {bi}, {blk}, {tiles};"));
        k.line(format!("rem.u32 {blk}, {blk}, {tiles};"));
        // the batch indices bb0 = bi % batch0, bb1 = bi / batch0
        k.line(format!("rem.u32 {t}, {bi}, {batch0};"));
        k.line(format!("mul.lo.u32 {a_off}, {t}, {a0};"));
        k.line(format!("mul.lo.u32 {b_off}, {t}, {b0};"));
        k.line(format!("div.u32 {t}, {bi}, {batch0};"));
        k.line(format!("mad.lo.u32 {a_off}, {t}, {a1}, {a_off};"));
        k.line(format!("mad.lo.u32 {b_off}, {t}, {b1}, {b_off};"));
    } else {
        k.line(format!("div.u32 {npix}, {total}, {filters};"));
        k.line(format!("add.u32 {nbx}, {npix}, {};", block_pixels - 1));
        k.line(format!("div.u32 {nbx}, {nbx}, {block_pixels};"));
    }
    // a split's block is a tile of one part: the part is the block's index over the tiles, its channels `[part kspan, part kspan + kspan)`
    // cut at the sum's end, and its sums are written to the part's own copy of the output
    let (kbeg, kend, part_at) = if split {
        let (tiles, nby, part, kspan) = (r(&mut k), r(&mut k), r(&mut k), k.ld_param("kspan")?);
        let (kbeg, kend, part_at) = (r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {nby}, {filters}, {};", block_filters - 1));
        k.line(format!("div.u32 {nby}, {nby}, {block_filters};"));
        k.line(format!("mul.lo.u32 {tiles}, {nbx}, {nby};"));
        k.line(format!("div.u32 {part}, {blk}, {tiles};"));
        k.line(format!("rem.u32 {blk}, {blk}, {tiles};"));
        k.line(format!("mul.lo.u32 {kbeg}, {part}, {kspan};"));
        k.line(format!("add.u32 {kend}, {kbeg}, {kspan};"));
        k.line(format!("min.u32 {kend}, {kend}, {ktot};"));
        k.line(format!("mul.lo.u32 {part_at}, {part}, {total};"));
        (Some(kbeg), kend, Some(part_at))
    } else {
        (None, ktot, None)
    };
    k.line(format!("div.u32 {by}, {blk}, {nbx};"));
    k.line(format!("rem.u32 {bx}, {blk}, {nbx};"));
    k.line(format!("mul.lo.u32 {bm0}, {by}, {block_filters};"));
    k.line(format!("mul.lo.u32 {bp0}, {bx}, {block_pixels};"));
    k.line(format!("and.b32 {tm}, {tid}, {};", groups - 1));
    k.line(format!("shr.u32 {tn}, {tid}, {};", groups.trailing_zeros()));
    // the weight loads: thread t loads, for q in 0..a_loads, filter row (t / 16) + a_rows q of the tile at channel (t % 16) of the chunk
    let (kc, row) = (r(&mut k), r(&mut k));
    k.line(format!("and.b32 {kc}, {tid}, 15;"));
    k.line(format!("shr.u32 {row}, {tid}, 4;"));
    let sm = rd(&mut k);
    k.line(format!("mov.u64 {sm}, smem;"));
    let mut a_ok = Vec::new();
    let mut a_global = Vec::new();
    let mut a_shared = Vec::new();
    let (tmp, tmp64) = (r(&mut k), rd(&mut k));
    for q in 0..a_loads {
        let ok = pred(&mut k);
        let g = rd(&mut k);
        let s = rd(&mut k);
        // filter = bm0 + row + groups q
        k.line(format!("add.u32 {tmp}, {bm0}, {row};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {};", a_rows * q));
        k.line(format!("setp.lt.u32 {ok}, {tmp}, {filters};"));
        // global byte address of w[filter][kc]
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {ktot};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {kc};"));
        if matmul {
            k.line(format!("add.u32 {tmp}, {tmp}, {a_off};"));
        }
        emit_stored_address(&mut k, g, w, tmp, widths.w);
        // shared address of As[kc][row + groups q]
        k.line(format!("mul.lo.u32 {tmp}, {kc}, {a_stride};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {row};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {};", a_rows * q));
        k.line(format!("mad.wide.u32 {s}, {tmp}, 4, {sm};"));
        a_ok.push(ok);
        a_global.push(g);
        a_shared.push(s);
    }
    // the input loads: thread t loads, for q in 0..b_loads, pixel (t % block_pixels) of the tile at channel (t / block_pixels) + b_rows q of
    // the chunk
    let (pn, pixel, nimg, pix, bki) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let b_ok = pred(&mut k);
    let b_global = rd(&mut k);
    k.line(format!("and.b32 {pn}, {tid}, {};", block_pixels - 1));
    k.line(format!(
        "shr.u32 {bki}, {tid}, {};",
        block_pixels.trailing_zeros()
    ));
    k.line(format!("add.u32 {pixel}, {bp0}, {pn};"));
    k.line(format!("setp.lt.u32 {b_ok}, {pixel}, {npix};"));
    k.line(format!("div.u32 {nimg}, {pixel}, {plane};"));
    k.line(format!("rem.u32 {pix}, {pixel}, {plane};"));
    k.line(format!("mul.lo.u32 {tmp}, {nimg}, {channels};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {in_plane}, {pix};"));
    if matmul {
        k.line(format!("add.u32 {tmp}, {tmp}, {b_off};"));
    }
    emit_stored_address(&mut k, b_global, x, tmp, widths.x);
    let b_shared: Vec<Reg> = (0..b_loads)
        .map(|q| {
            let s = rd(&mut k);
            // shared address of Bs[bki + b_rows q][pn]
            k.line(format!("add.u32 {tmp}, {bki}, {};", b_rows * q));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {b_stride};"));
            k.line(format!("add.u32 {tmp}, {tmp}, {pn};"));
            k.line(format!("mad.wide.u32 {s}, {tmp}, 4, {sm};"));
            k.line(format!("add.u64 {s}, {s}, {b_base};"));
            s
        })
        .collect();
    // the compute reads: the `fp` filters of the thread's group, the `tp` pixels of its pixel group
    let (read_a, read_b) = (rd(&mut k), rd(&mut k));
    k.line(format!("shl.b32 {tmp}, {tm}, {};", fp.trailing_zeros()));
    k.line(format!("mad.wide.u32 {read_a}, {tmp}, 4, {sm};"));
    k.line(format!("mul.lo.u32 {tmp}, {tn}, {tp};"));
    k.line(format!("mad.wide.u32 {read_b}, {tmp}, 4, {sm};"));
    k.line(format!("add.u64 {read_b}, {read_b}, {b_base};"));
    // the sums: acc[i][j] for filter i of `fp`, pixel j of `tp`
    let acc: Vec<Reg> = (0..fp * tp).map(|_| f32r(&mut k)).collect();
    for a in &acc {
        k.line(format!("mov.f32 {a}, 0f00000000;"));
    }
    let (k0, kmax, kk, prod) = (r(&mut k), r(&mut k), r(&mut k), f32r(&mut k));
    let prods: Vec<Reg> = (0..fp * tp).map(|_| f32r(&mut k)).collect();
    let (past, more, ok_load) = (pred(&mut k), pred(&mut k), pred(&mut k));
    let (kg, plane_bytes, ra, rb, knext) =
        (r(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), r(&mut k));
    let av: Vec<Reg> = (0..fp).map(|_| f32r(&mut k)).collect();
    let bv: Vec<Reg> = (0..tp).map(|_| f32r(&mut k)).collect();
    k.line(format!("mul.wide.u32 {plane_bytes}, {plane}, 4;"));
    match kbeg {
        Some(kbeg) => k.line(format!("mov.u32 {k0}, {kbeg};")),
        None => k.line(format!("mov.u32 {k0}, 0;")),
    };
    // the next chunk's values are loaded into registers while this chunk computes (the loads of a chunk past the channels are all predicated off)
    let (tap_c, tap_x) = (r(&mut k), r(&mut k));
    let pre_a: Vec<Ahead> = (0..a_loads)
        .map(|_| {
            let value = f32r(&mut k);
            Ahead::new(&mut k, value, widths.w)
        })
        .collect();
    let pre_b: Vec<Ahead> = (0..b_loads)
        .map(|_| {
            let value = f32r(&mut k);
            Ahead::new(&mut k, value, widths.x)
        })
        .collect();
    let emit_loads = |k: &mut KernelBuilder, base: Reg| {
        for q in 0..a_loads as usize {
            k.line(format!("add.u32 {kg}, {kc}, {base};"));
            k.line(format!("setp.lt.u32 {ok_load}, {kg}, {kend};"));
            k.line(format!("and.pred {ok_load}, {ok_load}, {};", a_ok[q]));
            pre_a[q].zero(k);
            emit_stored_address(k, tmp64, a_global[q], base, widths.w);
            pre_a[q].load(k, &format!("@{ok_load} "), &tmp64.to_string());
        }
        for q in 0..b_loads {
            k.line(format!("add.u32 {kg}, {bki}, {};", b_rows * q));
            k.line(format!("add.u32 {kg}, {kg}, {base};"));
            k.line(format!("setp.lt.u32 {ok_load}, {kg}, {kend};"));
            k.line(format!("and.pred {ok_load}, {ok_load}, {b_ok};"));
            pre_b[q as usize].zero(k);
            if rowconv {
                // the sum's step kg is channel kg / kw, column kg % kw: the element sits at channel * row + column * dilation
                k.line(format!("div.u32 {tap_c}, {kg}, {kernel_w};"));
                k.line(format!("rem.u32 {tap_x}, {kg}, {kernel_w};"));
                k.line(format!("mul.lo.u32 {tap_x}, {tap_x}, {dilation_w};"));
                k.line(format!("mad.lo.u32 {tap_c}, {tap_c}, {in_plane}, {tap_x};"));
                k.line(format!("mul.wide.u32 {tmp64}, {tap_c}, 1;"));
            } else {
                k.line(format!("mad.wide.u32 {tmp64}, {kg}, {plane}, 0;"));
            }
            k.line(format!(
                "shl.b64 {tmp64}, {tmp64}, {};",
                widths.x.bytes().trailing_zeros()
            ));
            k.line(format!("add.u64 {tmp64}, {tmp64}, {b_global};"));
            pre_b[q as usize].load(k, &format!("@{ok_load} "), &tmp64.to_string());
        }
    };
    emit_loads(&mut k, k0);
    k.label("LCHUNK")?;
    k.line(format!("setp.ge.u32 {past}, {k0}, {kend};"));
    k.line(format!("@{past} bra LEPI;"));
    // stage the weights and the input
    for q in 0..a_loads as usize {
        pre_a[q].widen(&mut k);
        k.line(format!(
            "st.shared.f32 [{}], {};",
            a_shared[q], pre_a[q].value
        ));
    }
    for q in 0..b_loads as usize {
        pre_b[q].widen(&mut k);
        k.line(format!(
            "st.shared.f32 [{}], {};",
            b_shared[q], pre_b[q].value
        ));
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {knext}, {k0}, {POINTWISE_CHUNK};"));
    emit_loads(&mut k, knext);
    // the channels of this chunk, in order
    k.line(format!("sub.u32 {kmax}, {kend}, {k0};"));
    k.line(format!("min.u32 {kmax}, {kmax}, {POINTWISE_CHUNK};"));
    k.line(format!("mov.u32 {kk}, 0;"));
    k.line(format!("mov.u64 {ra}, {read_a};"));
    k.line(format!("mov.u64 {rb}, {read_b};"));
    // a full chunk of sixteen channels is unrolled (the same sixteen steps in the same order, no loop overhead); the last, partial chunk loops
    k.line(format!("setp.lt.u32 {more}, {kmax}, {POINTWISE_CHUNK};"));
    k.line(format!("@{more} bra LK;"));
    for step in 0..POINTWISE_CHUNK {
        for (v, four) in av.chunks(4).enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{ra}+{}];",
                four[0],
                four[1],
                four[2],
                four[3],
                step * a_stride * 4 + 16 * v as u32
            ));
        }
        if tp == 4 {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{rb}+{}];",
                bv[0],
                bv[1],
                bv[2],
                bv[3],
                step * b_stride * 4
            ));
        } else if tp == 2 {
            k.line(format!(
                "ld.shared.v2.f32 {{{}, {}}}, [{rb}+{}];",
                bv[0],
                bv[1],
                step * b_stride * 4
            ));
        } else {
            k.line(format!(
                "ld.shared.f32 {}, [{rb}+{}];",
                bv[0],
                step * b_stride * 4
            ));
        }
        // every product of the step first (each in a register of its own), then the sums: the multiplies do not wait for the adds before them
        for i in 0..fp as usize {
            for j in 0..tp as usize {
                k.line(format!(
                    "mul.rn.f32 {}, {}, {};",
                    prods[i * tp as usize + j],
                    av[i],
                    bv[j]
                ));
            }
        }
        for n in 0..(fp * tp) as usize {
            k.line(format!("add.rn.f32 {0}, {0}, {1};", acc[n], prods[n]));
        }
    }
    k.line("bra LKEND;");
    k.label("LK")?;
    k.line(format!("setp.ge.u32 {more}, {kk}, {kmax};"));
    k.line(format!("@{more} bra LKEND;"));
    for (v, four) in av.chunks(4).enumerate() {
        let at = if v == 0 {
            String::new()
        } else {
            format!("+{}", 16 * v)
        };
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{ra}{at}];",
            four[0], four[1], four[2], four[3]
        ));
    }
    if tp == 4 {
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{rb}];",
            bv[0], bv[1], bv[2], bv[3]
        ));
    } else if tp == 2 {
        k.line(format!(
            "ld.shared.v2.f32 {{{}, {}}}, [{rb}];",
            bv[0], bv[1]
        ));
    } else {
        k.line(format!("ld.shared.f32 {}, [{rb}];", bv[0]));
    }
    for i in 0..fp as usize {
        for j in 0..tp as usize {
            k.line(format!("mul.rn.f32 {prod}, {}, {};", av[i], bv[j]));
            k.line(format!(
                "add.rn.f32 {0}, {0}, {prod};",
                acc[i * tp as usize + j]
            ));
        }
    }
    k.line(format!("add.u64 {ra}, {ra}, {};", a_stride * 4));
    k.line(format!("add.u64 {rb}, {rb}, {};", b_stride * 4));
    k.line(format!("add.u32 {kk}, {kk}, 1;"));
    k.line("bra LK;");
    k.label("LKEND")?;
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {k0}, {knext};"));
    k.line("bra LCHUNK;");
    k.label("LEPI")?;
    // the bias last, then the store of the thread's `fp * tp` sums that are inside the tensor
    let (no_bias, bsum, oi, m, p2, n2, pix2) = (
        pred(&mut k),
        f32r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (valid_m, valid_p, valid, bp, op) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        rd(&mut k),
        rd(&mut k),
    );
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    for i in 0..fp {
        k.line(format!("shl.b32 {m}, {tm}, {};", fp.trailing_zeros()));
        k.line(format!("add.u32 {m}, {m}, {bm0};"));
        k.line(format!("add.u32 {m}, {m}, {i};"));
        k.line(format!("setp.lt.u32 {valid_m}, {m}, {filters};"));
        if !matmul && !split {
            k.line(format!("mad.wide.u32 {bp}, {m}, 4, {bias};"));
            k.line(format!("mov.f32 {bsum}, 0f00000000;"));
            k.line(format!("@{valid_m} ld.global.f32 {bsum}, [{bp}];"));
        }
        for j in 0..tp {
            let a = &acc[(i * tp + j) as usize];
            let skip = format!("NB{i}{j}");
            if !matmul && !split {
                k.line(format!("@{no_bias} bra {skip};"));
                k.line(format!("add.rn.f32 {a}, {a}, {bsum};"));
                k.label(&skip)?;
            }
            k.line(format!("mul.lo.u32 {p2}, {tn}, {tp};"));
            k.line(format!("add.u32 {p2}, {p2}, {bp0};"));
            k.line(format!("add.u32 {p2}, {p2}, {j};"));
            k.line(format!("setp.lt.u32 {valid_p}, {p2}, {npix};"));
            k.line(format!("and.pred {valid}, {valid_m}, {valid_p};"));
            if matmul {
                k.line(format!("mov.u32 {n2}, {bi};"));
                k.line(format!("mov.u32 {pix2}, {p2};"));
            } else {
                k.line(format!("div.u32 {n2}, {p2}, {plane};"));
                k.line(format!("rem.u32 {pix2}, {p2}, {plane};"));
            }
            k.line(format!("mad.lo.u32 {oi}, {n2}, {filters}, {m};"));
            k.line(format!("mad.lo.u32 {oi}, {oi}, {plane}, {pix2};"));
            if let Some(part_at) = part_at {
                k.line(format!("add.u32 {oi}, {oi}, {part_at};"));
            }
            emit_stored_address(&mut k, op, out, oi, widths.out);
            if let Some(tail) = tail {
                // a sum past the last filter or pixel has no element: its tail loads nothing and stores nothing
                let past = format!("NT{i}{j}");
                k.line(format!("@!{valid} bra {past};"));
                let result = emit_thread_tail(
                    &mut k,
                    tail,
                    (*a, oi, m),
                    (&format!("t{i}_{j}_"), matmul.then_some((filters, plane))),
                    widths.tins,
                )?;
                emit_store(&mut k, "", &op.to_string(), result, widths.out);
                k.label(&past)?;
            } else {
                emit_store(
                    &mut k,
                    &format!("@{valid} "),
                    &op.to_string(),
                    *a,
                    widths.out,
                );
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// Output rows of the tile one block of [`conv_depthwise_f32`] computes of one plane.
pub const DEPTHWISE_TILE_H: u64 = 8;
/// Output columns of the tile one block of [`conv_depthwise_f32`] computes of one plane.
pub const DEPTHWISE_TILE_W: u64 = 32;

/// The input positions a tile's window holds for a depthwise Conv of `kernel` taps, `strides` and `dilations`:
/// `((tile - 1) * stride + (kernel - 1) * dilation + 1)` along each axis.
#[must_use]
pub const fn depthwise_window(kernel: [u64; 2], strides: [u64; 2], dilations: [u64; 2]) -> u64 {
    let rows = (DEPTHWISE_TILE_H - 1) * strides[0] + (kernel[0] - 1) * dilations[0] + 1;
    let cols = (DEPTHWISE_TILE_W - 1) * strides[1] + (kernel[1] - 1) * dilations[1] + 1;
    rows.saturating_mul(cols)
}

/// The input positions (`f32`) of the shared window every block of [`conv_depthwise_f32`] reserves: a depthwise Conv runs it where its window
/// fits ([`depthwise_fits`]). 16 KiB, six blocks of 256 threads an SM on every target.
pub const DEPTHWISE_WINDOW: u64 = 4096;

/// The most taps (`kernel_h * kernel_w`) of a filter [`conv_depthwise_f32`] runs: a thread holds its filter's weights in registers.
pub const DEPTHWISE_MAX_TAPS: u64 = 49;

/// Whether a depthwise Conv of `kernel`, `strides` and `dilations` can run [`conv_depthwise_f32`]: at most [`DEPTHWISE_MAX_TAPS`] taps, and its
/// window fits [`DEPTHWISE_WINDOW`]. Whether it does is [`depthwise_runs`]'s too.
#[must_use]
pub const fn depthwise_fits(kernel: [u64; 2], strides: [u64; 2], dilations: [u64; 2]) -> bool {
    kernel[0] >= 1
        && kernel[1] >= 1
        && kernel[0] * kernel[1] <= DEPTHWISE_MAX_TAPS
        && strides[0] >= 1
        && strides[1] >= 1
        && dilations[0] >= 1
        && dilations[1] >= 1
        && depthwise_window(kernel, strides, dilations) <= DEPTHWISE_WINDOW
}

/// **Whether a depthwise Conv whose output has `ho` rows runs [`conv_depthwise_f32`]** (else the general kernel, the same bits): a plane of one
/// row (the voice's one-dimensional Convs) leaves seven of the tile's eight rows idle, and there the general kernel's thread an output ran 4.1
/// against 10.2 us on a 1 x 96 row and 10.2 against 47.5 on 1 x 576 on the GB10 (`examples/graph_conv_depthwise_rows`,
/// `evidence/TF-P02-104/gb10-depthwise-any-kernel-20261202.md`). A function of one image's shape, never of the batch.
#[must_use]
pub const fn depthwise_runs(ho: u64) -> bool {
    ho > 1
}

/// The threads a launch of [`conv_depthwise_f32`] needs for `planes` planes (`N * C`) of `ho * wo` outputs: a block of [`GRAPH_KERNEL_BLOCK`] a tile.
#[must_use]
pub fn conv_depthwise_threads(planes: u64, ho: u64, wo: u64) -> u64 {
    planes
        * ho.div_ceil(DEPTHWISE_TILE_H)
        * wo.div_ceil(DEPTHWISE_TILE_W)
        * u64::from(GRAPH_KERNEL_BLOCK)
}

/// Emits the elementwise tail of a Conv or MatMul kernel for one output: the chain `tail` over the result `acc`. `element` is the output's
/// index, `channel` its filter (a MatMul's row); a [`TailInput::Scalar`] reads index zero, a [`TailInput::Pixel`] `element % plane` and a
/// [`TailInput::Position`] `n * plane + pixel` of the element `(n, filter, pixel)`. `matmul` gives a MatMul kernel's `(m, n)` as the filters and
/// the plane; a Conv kernel's are read from its words `filters`, `out_h` and `out_w`. `tag` makes the labels of this output's steps unique where
/// a thread holds several outputs (an erf's branches). `tins` are the widths of the tail's inputs `tin{k}` ([`tail_inputs`]).
fn emit_thread_tail(
    k: &mut KernelBuilder,
    tail: &ConvTail,
    (acc, element, channel): (Reg, Reg, Reg),
    (tag, matmul): (&str, Option<(Reg, Reg)>),
    tins: &[Stored],
) -> Result<Reg, EmitError> {
    let zero = r32(k);
    k.line(format!("mov.u32 {zero}, 0;"));
    let (positions, pixels) = (
        tail.inputs.contains(&TailInput::Position),
        tail.inputs.contains(&TailInput::Pixel),
    );
    let geometry = if positions || pixels {
        Some(if let Some(given) = matmul {
            given
        } else {
            let (filters, out_h, out_w) = (
                k.ld_param("filters")?,
                k.ld_param("out_h")?,
                k.ld_param("out_w")?,
            );
            let plane = r32(k);
            k.line(format!("mul.lo.u32 {plane}, {out_h}, {out_w};"));
            (filters, plane)
        })
    } else {
        None
    };
    // `element % plane`, the element's pixel
    let pixel = if let Some((_, plane)) = geometry.filter(|_| pixels) {
        let at = r32(k);
        k.line(format!("rem.u32 {at}, {element}, {plane};"));
        at
    } else {
        zero
    };
    // `(element / (filters * plane)) * plane + element % plane`, the element's image and pixel
    let position = if let Some((filters, plane)) = geometry.filter(|_| positions) {
        let (image, at) = (r32(k), r32(k));
        k.line(format!("mul.lo.u32 {image}, {plane}, {filters};"));
        k.line(format!("div.u32 {image}, {element}, {image};"));
        k.line(format!("rem.u32 {at}, {element}, {plane};"));
        k.line(format!("mad.lo.u32 {at}, {image}, {plane}, {at};"));
        at
    } else {
        zero
    };
    emit_chain_steps(k, tail.inputs.len(), &tail.steps, tag, &mut |k, which| {
        let class = *tail
            .inputs
            .get(which)
            .ok_or(EmitError::BadName("a tail input out of range".to_owned()))?;
        let index = match class {
            TailInput::Conv => return Ok(acc),
            TailInput::Element => element,
            TailInput::Channel => channel,
            TailInput::Scalar => zero,
            TailInput::Position => position,
            TailInput::Pixel => pixel,
        };
        let base = k.ld_param(&format!("tin{which}"))?;
        let value = f32r(k);
        let width = tail_width(tail, which, tins, 0);
        let at = stored_address(k, base, index, width);
        emit_load(k, "", value, &at.to_string(), width);
        Ok(value)
    })
}

/// Builds `graph_conv_depthwise_f32_{kh}x{kw}`: the parameters of [`conv_f32`], for a Conv of one filter a channel (`group == channels == filters`)
/// of the kernel `kernel` (the words' `kernel_h` and `kernel_w` must name it), any padding, stride and dilation whose window fits ([`depthwise_fits`]).
/// **A block of 256 threads computes a tile of [`DEPTHWISE_TILE_H`] rows by [`DEPTHWISE_TILE_W`] columns of one plane**: the input window the tile reads (a
/// padding position is a staged `+0.0`) is staged once in shared memory while each thread loads its filter's taps into registers, and each thread sums
/// its taps, unrolled, in the reference's order (kernel row, then column, a tap at `i * dilation`), each `acc + f32(x * w)` from `+0.0` with a padding
/// tap still adding the product `+0.0 * w`, then the bias: the bits of [`conv_f32`]. Launch [`conv_depthwise_threads`] threads. With a `tail` the kernel
/// also runs that chain on the result before the store (see [`ConvTail`]); its pointers `tin{k}` follow `out`. `widths` as [`conv_f32`]'s:
/// the window is staged in shared memory as `binary32` whatever `x`'s width.
///
/// # Errors
/// A builder error, or more widths than activation operands.
#[allow(clippy::too_many_lines)]
pub fn conv_depthwise_f32(
    target: Target,
    kernel: [u32; 2],
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let [taps_h, taps_w] = kernel;
    if taps_h == 0 || taps_w == 0 || u64::from(taps_h) * u64::from(taps_w) > DEPTHWISE_MAX_TAPS {
        return Err(EmitError::BadName(format!(
            "a depthwise kernel of {taps_h}x{taps_w} taps"
        )));
    }
    let plain = format!("graph_conv_depthwise_f32_{taps_h}x{taps_w}");
    let name = stored_name(
        tail.map_or(plain.as_str(), |tail| tail.name.as_str()),
        widths,
        conv_operands(tail),
    )?;
    let mut pointers = vec![
        "x".to_owned(),
        "w".to_owned(),
        "bias".to_owned(),
        "out".to_owned(),
    ];
    if let Some(tail) = tail {
        for (which, class) in tail.inputs.iter().enumerate() {
            if *class != TailInput::Conv {
                pointers.push(format!("tin{which}"));
            }
        }
    }
    let pointer_refs: Vec<&str> = pointers.iter().map(String::as_str).collect();
    let mut k = setup(&name, target, &pointer_refs, &CONV_WORDS)?;
    k.shared(u32::try_from(DEPTHWISE_WINDOW * 4).unwrap_or(u32::MAX), 0);
    let (tile_h, tile_w) = (DEPTHWISE_TILE_H, DEPTHWISE_TILE_W);
    let lanes = tile_w.trailing_zeros();
    let (x, w, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let mut word = |name: &str| k.ld_param(name);
    let (height, width, filters, ho, wo, pt, pl) = (
        word("height")?,
        word("width")?,
        word("filters")?,
        word("out_h")?,
        word("out_w")?,
        word("pad_top")?,
        word("pad_left")?,
    );
    let (sh, sw, has_bias, dh, dw) = (
        word("stride_h")?,
        word("stride_w")?,
        word("has_bias")?,
        word("dilation_h")?,
        word("dilation_w")?,
    );
    let (tid, blk) = (r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    // the block's tile: columns fastest, then rows, then planes
    let (tiles_x, tiles_y, tx, ty, plane_index, c) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("add.u32 {tiles_x}, {wo}, {};", tile_w - 1));
    k.line(format!("div.u32 {tiles_x}, {tiles_x}, {tile_w};"));
    k.line(format!("add.u32 {tiles_y}, {ho}, {};", tile_h - 1));
    k.line(format!("div.u32 {tiles_y}, {tiles_y}, {tile_h};"));
    k.line(format!("rem.u32 {tx}, {blk}, {tiles_x};"));
    k.line(format!("div.u32 {ty}, {blk}, {tiles_x};"));
    k.line(format!("div.u32 {plane_index}, {ty}, {tiles_y};"));
    k.line(format!("rem.u32 {ty}, {ty}, {tiles_y};"));
    k.line(format!("rem.u32 {c}, {plane_index}, {filters};"));
    let (plane, xbase) = (r32(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {plane}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {xbase}, {plane_index}, {plane};"));
    // the window of input the tile reads: `rows` by `cols` positions from (row_base, col_base), which a padded tile puts before the image
    let (row_base, col_base, rows, cols, count, reach) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mul.lo.u32 {row_base}, {ty}, {tile_h};"));
    k.line(format!("mul.lo.u32 {row_base}, {row_base}, {sh};"));
    k.line(format!("sub.s32 {row_base}, {row_base}, {pt};"));
    k.line(format!("mul.lo.u32 {col_base}, {tx}, {tile_w};"));
    k.line(format!("mul.lo.u32 {col_base}, {col_base}, {sw};"));
    k.line(format!("sub.s32 {col_base}, {col_base}, {pl};"));
    k.line(format!("mul.lo.u32 {reach}, {dh}, {};", taps_h - 1));
    k.line(format!("mad.lo.u32 {rows}, {sh}, {}, {reach};", tile_h - 1));
    k.line(format!("add.u32 {rows}, {rows}, 1;"));
    k.line(format!("mul.lo.u32 {reach}, {dw}, {};", taps_w - 1));
    k.line(format!("mad.lo.u32 {cols}, {sw}, {}, {reach};", tile_w - 1));
    k.line(format!("add.u32 {cols}, {cols}, 1;"));
    k.line(format!("mul.lo.u32 {count}, {rows}, {cols};"));
    // a window past the shared memory (words the host's `depthwise_fits` did not admit) writes nothing, every thread of the block alike
    let past = pred(&mut k);
    k.line(format!("setp.gt.u32 {past}, {count}, {DEPTHWISE_WINDOW};"));
    k.line(format!("@{past} ret;"));
    // the filter's taps, in registers while the window stages
    let taps = taps_h * taps_w;
    let wbase = r32(&mut k);
    k.line(format!("mul.lo.u32 {wbase}, {c}, {taps};"));
    let wfirst = element_address(&mut k, w, wbase);
    let weights: Vec<Reg> = (0..taps)
        .map(|tap| {
            let value = f32r(&mut k);
            k.line(format!("ld.global.f32 {value}, [{wfirst}+{}];", tap * 4));
            value
        })
        .collect();
    let sm = rd(&mut k);
    k.line(format!("mov.u64 {sm}, smem;"));
    let (at, r, col, srow, scol, idx, done, ok, ok2) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (v, addr, saddr) = (f32r(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {at}, {tid};"));
    k.label("LS")?;
    k.line(format!("setp.ge.u32 {done}, {at}, {count};"));
    k.line(format!("@{done} bra LSEND;"));
    k.line(format!("div.u32 {r}, {at}, {cols};"));
    k.line(format!("mul.lo.u32 {col}, {r}, {cols};"));
    k.line(format!("sub.u32 {col}, {at}, {col};"));
    k.line(format!("add.s32 {srow}, {row_base}, {r};"));
    k.line(format!("add.s32 {scol}, {col_base}, {col};"));
    k.line(format!("setp.lt.u32 {ok}, {srow}, {height};"));
    k.line(format!("setp.lt.u32 {ok2}, {scol}, {width};"));
    k.line(format!("and.pred {ok}, {ok}, {ok2};"));
    k.line(format!("mad.lo.u32 {idx}, {srow}, {width}, {scol};"));
    k.line(format!("add.u32 {idx}, {idx}, {xbase};"));
    emit_stored_address(&mut k, addr, x, idx, width_of(widths, 0));
    k.line(format!("mov.f32 {v}, 0f00000000;"));
    emit_load(
        &mut k,
        &format!("@{ok} "),
        v,
        &addr.to_string(),
        width_of(widths, 0),
    );
    k.line(format!("mad.wide.u32 {saddr}, {at}, 4, {sm};"));
    k.line(format!("st.shared.f32 [{saddr}], {v};"));
    k.line(format!("add.u32 {at}, {at}, {GRAPH_KERNEL_BLOCK};"));
    k.line("bra LS;");
    k.label("LSEND")?;
    k.line("bar.sync 0;");
    // this thread's output
    let (lx, ly, oh, ow, valid) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
    );
    k.line(format!("and.b32 {lx}, {tid}, {};", tile_w - 1));
    k.line(format!("shr.u32 {ly}, {tid}, {lanes};"));
    k.line(format!("mad.lo.u32 {oh}, {ty}, {tile_h}, {ly};"));
    k.line(format!("mad.lo.u32 {ow}, {tx}, {tile_w}, {lx};"));
    k.line(format!("setp.lt.u32 {valid}, {oh}, {ho};"));
    k.line(format!("setp.lt.u32 {ok}, {ow}, {wo};"));
    k.line(format!("and.pred {valid}, {valid}, {ok};"));
    k.line(format!("@!{valid} ret;"));
    // the window address of tap (0, 0) and of each kernel row's first tap, then the taps unrolled
    let (first, row_step) = (r32(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {first}, {ly}, {sh};"));
    k.line(format!("mul.lo.u32 {first}, {first}, {cols};"));
    k.line(format!("mad.lo.u32 {first}, {lx}, {sw}, {first};"));
    k.line(format!("mul.lo.u32 {row_step}, {dh}, {cols};"));
    k.line(format!("mul.lo.u32 {row_step}, {row_step}, 4;"));
    let column_step = r32(&mut k);
    k.line(format!("mul.lo.u32 {column_step}, {dw}, 4;"));
    let (row_at, at_tap) = (rd(&mut k), rd(&mut k));
    let step_wide = rd(&mut k);
    let column_wide = rd(&mut k);
    k.line(format!("cvt.u64.u32 {step_wide}, {row_step};"));
    k.line(format!("cvt.u64.u32 {column_wide}, {column_step};"));
    k.line(format!("mad.wide.u32 {row_at}, {first}, 4, {sm};"));
    let (acc, xv, prod) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    for i in 0..taps_h {
        if i > 0 {
            k.line(format!("add.u64 {row_at}, {row_at}, {step_wide};"));
        }
        k.line(format!("mov.u64 {at_tap}, {row_at};"));
        for j in 0..taps_w {
            if j > 0 {
                k.line(format!("add.u64 {at_tap}, {at_tap}, {column_wide};"));
            }
            k.line(format!("ld.shared.f32 {xv}, [{at_tap}];"));
            let wv = weights[(i * taps_w + j) as usize];
            k.line(format!("mul.rn.f32 {prod}, {xv}, {wv};"));
            k.line(format!("add.rn.f32 {acc}, {acc}, {prod};"));
        }
    }
    let (no_bias, b) = (pred(&mut k), f32r(&mut k));
    k.line(format!("setp.eq.u32 {no_bias}, {has_bias}, 0;"));
    k.line(format!("@{no_bias} bra STORE;"));
    let bp = element_address(&mut k, bias, c);
    k.line(format!("ld.global.f32 {b}, [{bp}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {b};"));
    k.label("STORE")?;
    let out_index = r32(&mut k);
    k.line(format!(
        "mad.lo.u32 {out_index}, {plane_index}, {ho}, {oh};"
    ));
    k.line(format!("mad.lo.u32 {out_index}, {out_index}, {wo}, {ow};"));
    let result = if let Some(tail) = tail {
        emit_thread_tail(
            &mut k,
            tail,
            (acc, out_index, c),
            ("t", None),
            tail_inputs(widths, 2),
        )?
    } else {
        acc
    };
    let op = stored_address(&mut k, out, out_index, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), result, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// The words of [`maxpool_f32`].
pub const POOL_WORDS: [&str; 11] = [
    "height", "width", "out_h", "out_w", "kernel_h", "kernel_w", "pad_top", "pad_left", "stride_h",
    "stride_w", "total",
];

/// Builds `graph_maxpool_f32` (NCHW): pointers `x out`, words [`POOL_WORDS`]; launch over `N · C · out_h · out_w`.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn maxpool_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_maxpool_f32", widths, 2)?,
        target,
        &["x", "out"],
        &POOL_WORDS,
    )?;
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let mut word = |name: &str| k.ld_param(name);
    let (height, width, ho, wo, kh, kw, pt, pl, sh, sw, total) = (
        word("height")?,
        word("width")?,
        word("out_h")?,
        word("out_w")?,
        word("kernel_h")?,
        word("kernel_w")?,
        word("pad_top")?,
        word("pad_left")?,
        word("stride_h")?,
        word("stride_w")?,
        word("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (ow, oh, plane, t, xbase) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("rem.u32 {ow}, {idx}, {wo};"));
    k.line(format!("div.u32 {t}, {idx}, {wo};"));
    k.line(format!("rem.u32 {oh}, {t}, {ho};"));
    k.line(format!("div.u32 {plane}, {t}, {ho};"));
    k.line(format!("mul.lo.u32 {xbase}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {xbase}, {xbase}, {plane};"));
    let (best, v) = (f32r(&mut k), f32r(&mut k));
    let (nan, done, rok, rok2, cok, cok2, isnan, greater) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    k.line(format!("mov.f32 {best}, 0fFF800000;"));
    k.line(format!("setp.ne.u32 {nan}, {t}, {t};"));
    let (i, j, rr, ry, cc, cx, xi, xrow) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LI")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {kh};"));
    k.line(format!("@{done} bra LIEND;"));
    k.line(format!("mad.lo.u32 {rr}, {oh}, {sh}, {i};"));
    k.line(format!("sub.u32 {ry}, {rr}, {pt};"));
    k.line(format!("setp.ge.u32 {rok}, {rr}, {pt};"));
    k.line(format!("setp.lt.u32 {rok2}, {ry}, {height};"));
    k.line(format!("and.pred {rok}, {rok}, {rok2};"));
    k.line(format!("@!{rok} bra LINEXT;"));
    k.line(format!("mad.lo.u32 {xrow}, {ry}, {width}, {xbase};"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("LJ")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {kw};"));
    k.line(format!("@{done} bra LINEXT;"));
    k.line(format!("mad.lo.u32 {cc}, {ow}, {sw}, {j};"));
    k.line(format!("sub.u32 {cx}, {cc}, {pl};"));
    k.line(format!("setp.ge.u32 {cok}, {cc}, {pl};"));
    k.line(format!("setp.lt.u32 {cok2}, {cx}, {width};"));
    k.line(format!("and.pred {cok}, {cok}, {cok2};"));
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line(format!("@!{cok} bra LJ;"));
    k.line(format!("add.u32 {xi}, {xrow}, {cx};"));
    let xp = stored_address(&mut k, x, xi, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("setp.nan.f32 {isnan}, {v}, {v};"));
    k.line(format!("or.pred {nan}, {nan}, {isnan};"));
    k.line(format!("setp.gt.f32 {greater}, {v}, {best};"));
    k.line(format!("@{greater} mov.f32 {best}, {v};"));
    k.line("bra LJ;");
    k.label("LINEXT")?;
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LI;");
    k.label("LIEND")?;
    k.line(format!("@{nan} mov.f32 {best}, 0f7FC00000;"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), best, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_relu_f32`: pointers `x out`, word `total`.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn relu_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_relu_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["total"],
    )?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (v, y) = (f32r(&mut k), f32r(&mut k));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    emit_relu_f32(&mut k, v, y);
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Emits `y = max(0, v)` as [`relu_f32`] computes it; the kernel and a chain's [`ChainOp::Relu`] step both emit this, so
/// the two cannot differ in a bit.
fn emit_relu_f32(k: &mut KernelBuilder, v: Reg, y: Reg) {
    let keep = pred(k);
    // `gtu`: greater than or unordered, so a NaN passes and `-0.0` becomes `+0.0`
    k.line(format!("setp.gtu.f32 {keep}, {v}, 0f00000000;"));
    k.line(format!("selp.f32 {y}, {v}, 0f00000000, {keep};"));
}

/// `ln 2` in two parts: the high part has trailing zero bits, so `n · LN2_HI` is exact for `|n| < 2¹¹`.
const LN2_HI: &str = "0f3F317200";
const LN2_LO: &str = "0f35BFBE8E";
const LOG2_E: &str = "0f3FB8AA3B";

/// Builds `graph_sigmoid_f32`: pointers `x out`, word `total`; `1 / (1 + exp(-x))` within a few ulps of the reference.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn sigmoid_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_sigmoid_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["total"],
    )?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (v, y) = (f32r(&mut k), f32r(&mut k));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    emit_sigmoid_f32(&mut k, v, y);
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Emits `y = 1 / (1 + exp(-v))` as [`sigmoid_f32`] computes it; the kernel and a chain's [`ChainOp::Sigmoid`] step both
/// emit this, so the two cannot differ in a bit.
fn emit_sigmoid_f32(k: &mut KernelBuilder, v: Reg, y: Reg) {
    let (s, t, nf, r, p, e, d) = (
        f32r(k),
        f32r(k),
        f32r(k),
        f32r(k),
        f32r(k),
        f32r(k),
        f32r(k),
    );
    let (ni, half, rest, bits1, bits2) = (r32(k), r32(k), r32(k), r32(k), r32(k));
    let (f1, f2) = (f32r(k), f32r(k));
    let is_nan = pred(k);
    // s = -x held to [-104, 89]: sigmoid is exactly 1 or 0 in binary32 past it (a NaN is handled at the end)
    k.line(format!("neg.f32 {s}, {v};"));
    k.line(format!("min.f32 {s}, {s}, 0f42B20000;"));
    k.line(format!("max.f32 {s}, {s}, 0fC2D00000;"));
    // n = round(s / ln 2); r = s - n ln 2 in two exact parts, |r| <= 0.3466
    k.line(format!("mul.rn.f32 {t}, {s}, {LOG2_E};"));
    k.line(format!("cvt.rni.f32.f32 {nf}, {t};"));
    k.line(format!("cvt.rni.s32.f32 {ni}, {t};"));
    k.line(format!("neg.f32 {t}, {nf};"));
    k.line(format!("fma.rn.f32 {r}, {t}, {LN2_HI}, {s};"));
    k.line(format!("fma.rn.f32 {r}, {t}, {LN2_LO}, {r};"));
    // e^r by Horner on the Taylor terms 1/k!, k = 7 down to 0
    k.line(format!("mov.f32 {p}, 0f39500D01;"));
    for c in [
        "0f3AB60B61",
        "0f3C088889",
        "0f3D2AAAAB",
        "0f3E2AAAAB",
        "0f3F000000",
        "0f3F800000",
        "0f3F800000",
    ] {
        k.line(format!("fma.rn.f32 {p}, {p}, {r}, {c};"));
    }
    // e = p · 2^n as two factors 2^half and 2^(n - half), each a normal power of two
    k.line(format!("shr.s32 {half}, {ni}, 1;"));
    k.line(format!("sub.s32 {rest}, {ni}, {half};"));
    k.line(format!("add.s32 {bits1}, {half}, 127;"));
    k.line(format!("shl.b32 {bits1}, {bits1}, 23;"));
    k.line(format!("add.s32 {bits2}, {rest}, 127;"));
    k.line(format!("shl.b32 {bits2}, {bits2}, 23;"));
    k.line(format!("mov.b32 {f1}, {bits1};"));
    k.line(format!("mov.b32 {f2}, {bits2};"));
    k.line(format!("mul.rn.f32 {e}, {p}, {f1};"));
    k.line(format!("mul.rn.f32 {e}, {e}, {f2};"));
    k.line(format!("add.rn.f32 {d}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {y}, 0f3F800000, {d};"));
    k.line(format!("setp.nan.f32 {is_nan}, {v}, {v};"));
    k.line(format!("selp.f32 {y}, {v}, {y}, {is_nan};"));
}

const TABLES: [&str; 4] = ["t0", "t1", "t2", "t3"];
const GATHER_DIMS: [&str; 3] = ["d1", "d2", "d3"];

/// Emits the source element index of the output coordinate of `idx` through four tables (`tables` the registers of
/// their base addresses), given the output's last three extents.
fn gather_index(k: &mut KernelBuilder, idx: Reg, dims: [Reg; 3], tables: [Reg; 4]) -> Reg {
    let (c0, c1, c2, c3, t) = (r32(k), r32(k), r32(k), r32(k), r32(k));
    k.line(format!("rem.u32 {c3}, {idx}, {};", dims[2]));
    k.line(format!("div.u32 {t}, {idx}, {};", dims[2]));
    k.line(format!("rem.u32 {c2}, {t}, {};", dims[1]));
    k.line(format!("div.u32 {t}, {t}, {};", dims[1]));
    k.line(format!("rem.u32 {c1}, {t}, {};", dims[0]));
    k.line(format!("div.u32 {c0}, {t}, {};", dims[0]));
    let (sum, term) = (r32(k), r32(k));
    k.line(format!("mov.u32 {sum}, 0;"));
    for (table, c) in tables.iter().zip([c0, c1, c2, c3]) {
        let a = element_address(k, *table, c);
        k.line(format!("ld.global.u32 {term}, [{a}];"));
        k.line(format!("add.u32 {sum}, {sum}, {term};"));
    }
    sum
}

/// Builds `graph_pad_f32` (Pad-19, `constant`): pointers `src out o0 o1 o2 o3 m0 m1 m2 m3`, words `d1 d2 d3 total value`. The source offset is the
/// sum of the four offset tables and the element is stored from the source where every mask is one, and `value` (f32 bits) elsewhere. A copy and
/// a select: exact.
/// `widths` are the stored widths of `src` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn pad_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_pad_f32", widths, 2)?,
        target,
        &["src", "out", "o0", "o1", "o2", "o3", "m0", "m1", "m2", "m3"],
        &["d1", "d2", "d3", "total", "value"],
    )?;
    let (src, out) = (k.ld_param("src")?, k.ld_param("out")?);
    let mut offsets = [src; 4];
    for (slot, name) in offsets.iter_mut().zip(["o0", "o1", "o2", "o3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut masks = [src; 4];
    for (slot, name) in masks.iter_mut().zip(["m0", "m1", "m2", "m3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut dims = [src; 3];
    for (slot, name) in dims.iter_mut().zip(GATHER_DIMS) {
        *slot = k.ld_param(name)?;
    }
    let (total, value) = (k.ld_param("total")?, k.ld_param("value")?);
    let idx = thread_index(&mut k, total);
    // the output coordinates, then the source offset and the window mask through the tables
    let (c0, c1, c2, c3, t) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("rem.u32 {c3}, {idx}, {};", dims[2]));
    k.line(format!("div.u32 {t}, {idx}, {};", dims[2]));
    k.line(format!("rem.u32 {c2}, {t}, {};", dims[1]));
    k.line(format!("div.u32 {t}, {t}, {};", dims[1]));
    k.line(format!("rem.u32 {c1}, {t}, {};", dims[0]));
    k.line(format!("div.u32 {c0}, {t}, {};", dims[0]));
    let (sum, mask, term) = (r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {sum}, 0;"));
    k.line(format!("mov.u32 {mask}, 1;"));
    for ((offset, window), c) in offsets.iter().zip(&masks).zip([c0, c1, c2, c3]) {
        let a = element_address(&mut k, *offset, c);
        k.line(format!("ld.global.u32 {term}, [{a}];"));
        k.line(format!("add.u32 {sum}, {sum}, {term};"));
        let b = element_address(&mut k, *window, c);
        k.line(format!("ld.global.u32 {term}, [{b}];"));
        k.line(format!("and.b32 {mask}, {mask}, {term};"));
    }
    let (v, fill, outside) = (f32r(&mut k), f32r(&mut k), pred(&mut k));
    let sp = stored_address(&mut k, src, sum, width_of(widths, 0));
    emit_load(&mut k, "", v, &sp.to_string(), width_of(widths, 0));
    k.line(format!("mov.b32 {fill}, {value};"));
    k.line(format!("setp.eq.u32 {outside}, {mask}, 0;"));
    k.line(format!("@{outside} mov.f32 {v}, {fill};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_fill_f32` (ConstantOfShape-9, float): pointer `out`, words `value` (f32 bits) and `total`; every element is `value`.
/// `widths` is the stored width of `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn fill_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_fill_f32", widths, 1)?,
        target,
        &["out"],
        &["value", "total"],
    )?;
    let out = k.ld_param("out")?;
    let (value, total) = (k.ld_param("value")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let v = f32r(&mut k);
    k.line(format!("mov.b32 {v}, {value};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 0));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 0));
    k.line("ret;");
    k.finish()
}

/// The two words of [`binary_periodic_f32`] for one operand: `[inner, period]` when the operand, broadcast to `out`, is read at flat index
/// `(i / inner) % period` for the result element `i`, else `None`. That is every operand whose axes that are not one in `out` form one run of axes that
/// the operand fills exactly (the whole operand, a trailing bias, a leading scalar, a `[1, C, 1]` channel vector); the gathers' tables are for the others.
#[must_use]
pub fn periodic_words(operand: &[u64], out: &[u64]) -> Option<[u32; 2]> {
    let lead = out.len().checked_sub(operand.len())?;
    let padded: Vec<u64> = std::iter::repeat_n(1, lead)
        .chain(operand.iter().copied())
        .collect();
    // the axes the operand varies along: its extent is not one
    let varying: Vec<usize> = (0..out.len()).filter(|k| padded[*k] != 1).collect();
    let (Some(first), Some(last)) = (varying.first().copied(), varying.last().copied()) else {
        return Some([1, 1]);
    };
    // one run: inside it the operand has the result's extent on every axis
    if (first..=last).any(|k| padded[k] != out[k]) {
        return None;
    }
    let inner: u64 = out[last + 1..].iter().product();
    let period: u64 = out[first..=last].iter().product();
    Some([u32::try_from(inner).ok()?, u32::try_from(period).ok()?])
}

/// The three words of a **chain operand**: `[inner, period, outer]` when the operand, broadcast to `out`, is read at flat index
/// `(i / outer) * period + (i / inner) % period` for the result element `i`. A [`periodic_words`] operand has `outer = u32::MAX` (the first term is zero);
/// an operand that fills the leading and the trailing runs of live axes of `out` and is one along the axes between (a `[A, 1, C]` mask against `[A, B, C]`)
/// has `inner = 1`, `period = C`, `outer = B * C`. Anything else is `None` (the gathers' tables are for it).
#[must_use]
pub fn chain_operand_words(operand: &[u64], out: &[u64]) -> Option<[u32; 3]> {
    if let Some([inner, period]) = periodic_words(operand, out) {
        return Some([inner, period, u32::MAX]);
    }
    let lead = out.len().checked_sub(operand.len())?;
    let padded: Vec<u64> = std::iter::repeat_n(1, lead)
        .chain(operand.iter().copied())
        .collect();
    // the axes of the result that are not one: the operand has the result's extent or one along each
    let live: Vec<usize> = (0..out.len()).filter(|k| out[*k] != 1).collect();
    if live
        .iter()
        .any(|k| padded[*k] != out[*k] && padded[*k] != 1)
    {
        return None;
    }
    // the live axes read as a run of full axes, a run of broadcast axes, a run of full axes
    let full: Vec<bool> = live.iter().map(|k| padded[*k] == out[*k]).collect();
    let lead_run = full.iter().take_while(|f| **f).count();
    let gap_run = full[lead_run..].iter().take_while(|f| !**f).count();
    let tail = &full[lead_run + gap_run..];
    if gap_run == 0 || tail.is_empty() || lead_run == 0 || !tail.iter().all(|f| *f) {
        return None;
    }
    let product = |range: &[usize]| range.iter().map(|k| out[*k]).product::<u64>();
    let c = product(&live[lead_run + gap_run..]);
    let m = product(&live[lead_run..lead_run + gap_run]);
    Some([
        1,
        u32::try_from(c).ok()?,
        u32::try_from(m.checked_mul(c)?).ok()?,
    ])
}

/// One operation of a fused chain ([`chain_f32`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChainOp {
    Add,
    Sub,
    Mul,
    Div,
    Erf,
    /// `max(0, x)` ([`emit_relu_f32`]).
    Relu,
    /// `1 / (1 + exp(-x))` ([`emit_sigmoid_f32`]).
    Sigmoid,
    /// `max(0, min(1, alpha * x + beta))` ([`emit_hardsigmoid_f32`]); the two constants are the bits of the `f32` attributes.
    HardSigmoid {
        alpha: u32,
        beta: u32,
    },
    /// `sqrt(x + addend)`, the two operations rounded one after the other (`add.rn`, then `sqrt.rn`): the denominator of
    /// [`batchnorm_f32`] with `addend` the bits of its `epsilon`, so a batch normalization is five steps of a chain with
    /// the kernel's bits (`x - mean`, this step on `var`, the division, the product by `scale`, the sum with `bias`).
    SqrtPlus {
        addend: u32,
    },
}

/// Where a chain step reads an operand: the previous step's result, the result of the earlier step `j` (a value two steps read), or chain input `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChainSrc {
    Acc,
    Step(usize),
    In(usize),
}

/// One step of a fused chain: `acc = op(lhs, rhs)` (`Erf`, `Relu`, `Sigmoid`, `HardSigmoid` and `SqrtPlus` read `lhs` alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChainStep {
    pub op: ChainOp,
    pub lhs: ChainSrc,
    pub rhs: ChainSrc,
}

/// Emits the steps of a chain for one element and returns the register holding the last result. `input(k, which)` emits the load of chain input
/// `which` for the current element (it is called once an input, when a step first reads it); `tag` makes the labels of a step unique when the steps are
/// emitted more than once in a kernel. Each step is exactly the operation of the kernel it replaces.
///
/// # Errors
/// A builder error, an empty chain, or an input out of range.
pub(crate) fn emit_chain_steps(
    k: &mut KernelBuilder,
    inputs: usize,
    steps: &[ChainStep],
    tag: &str,
    input: &mut dyn FnMut(&mut KernelBuilder, usize) -> Result<Reg, EmitError>,
) -> Result<Reg, EmitError> {
    let mut loaded: Vec<Option<Reg>> = vec![None; inputs];
    let mut results: Vec<Reg> = Vec::with_capacity(steps.len());
    for (n, step) in steps.iter().enumerate() {
        let mut operands = Vec::with_capacity(2);
        let sources: &[ChainSrc] = if matches!(
            step.op,
            ChainOp::Erf
                | ChainOp::Relu
                | ChainOp::Sigmoid
                | ChainOp::HardSigmoid { .. }
                | ChainOp::SqrtPlus { .. }
        ) {
            &[step.lhs]
        } else {
            &[step.lhs, step.rhs]
        };
        for src in sources {
            let reg = match *src {
                ChainSrc::Acc => results.last().copied().ok_or(EmitError::BadName(
                    "a chain step reads a result before there is one".to_owned(),
                ))?,
                ChainSrc::Step(at) => {
                    if at >= n {
                        return Err(EmitError::BadName(
                            "a chain step reads a result that is not computed yet".to_owned(),
                        ));
                    }
                    results[at]
                }
                ChainSrc::In(which) => {
                    if let Some(reg) = loaded.get(which).copied().flatten() {
                        reg
                    } else {
                        let value = input(k, which)?;
                        *loaded
                            .get_mut(which)
                            .ok_or(EmitError::BadName("a chain input out of range".to_owned()))? =
                            Some(value);
                        value
                    }
                }
            };
            operands.push(reg);
        }
        let result = f32r(k);
        if step.op == ChainOp::Erf {
            emit_erf_f32(k, operands[0], result, &format!("{tag}{n}"))?;
        } else if step.op == ChainOp::Relu {
            emit_relu_f32(k, operands[0], result);
        } else if step.op == ChainOp::Sigmoid {
            emit_sigmoid_f32(k, operands[0], result);
        } else if let ChainOp::HardSigmoid { alpha, beta } = step.op {
            let (a, b) = (f32r(k), f32r(k));
            k.line(format!("mov.b32 {a}, 0x{alpha:08X};"));
            k.line(format!("mov.b32 {b}, 0x{beta:08X};"));
            k.line(format!("mov.f32 {result}, {};", operands[0]));
            emit_hardsigmoid_f32(k, result, a, b);
        } else if let ChainOp::SqrtPlus { addend } = step.op {
            let e = f32r(k);
            k.line(format!("mov.b32 {e}, 0x{addend:08X};"));
            k.line(format!("add.rn.f32 {result}, {}, {e};", operands[0]));
            k.line(format!("sqrt.rn.f32 {result}, {result};"));
        } else {
            let instruction = match step.op {
                ChainOp::Add => "add.rn.f32",
                ChainOp::Sub => "sub.rn.f32",
                ChainOp::Mul => "mul.rn.f32",
                _ => "div.rn.f32",
            };
            k.line(format!(
                "{instruction} {result}, {}, {};",
                operands[0], operands[1]
            ));
        }
        results.push(result);
    }
    results
        .last()
        .copied()
        .ok_or(EmitError::BadName("an empty chain".to_owned()))
}

/// Builds a **fused elementwise chain**: the steps run in order for each result element, each exactly the operation of the kernel it replaces
/// (`add.rn`, `sub.rn`, `mul.rn`, `div.rn`, [`emit_erf_f32`], `add.rn` then `sqrt.rn` for [`ChainOp::SqrtPlus`]), the intermediate held in a register instead of a round trip through memory. Pointers
/// `in0 .. in{inputs-1} out`, then the four tables `t{k}_0 .. t{k}_3` of each tabled input `k`; words `[inner, period, outer]` for each input
/// ([`chain_operand_words`]) then `total`. An input is read at `(i / outer) * period + (i / inner) % period` for the result element `i`; a
/// **tabled** input (`tabled[k]`, the ADR-0045 amendment of 2026-12-04, a copy read through) is the operand of a [`gather_f32`] the chain reads
/// through, its words that gather's `d1 d2 d3` and its element `T0[c0] + T1[c1] + T2[c2] + T3[c3]` as the gather reads it, so the chain sees
/// the bits the gather would have stored. `tabled` may be shorter than `inputs` (empty: none). Launch: the graph kernels' launch configuration
/// over `total`. `widths` are the stored widths of `in0 .. in{inputs-1}` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn chain_f32(
    target: Target,
    name: &str,
    inputs: usize,
    tabled: &[bool],
    steps: &[ChainStep],
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let is_tabled = |k: usize| tabled.get(k) == Some(&true);
    let mut pointers: Vec<String> = (0..inputs).map(|k| format!("in{k}")).collect();
    pointers.push("out".to_owned());
    for k in (0..inputs).filter(|k| is_tabled(*k)) {
        for t in 0..4 {
            pointers.push(format!("t{k}_{t}"));
        }
    }
    let mut words: Vec<String> = Vec::new();
    for k in 0..inputs {
        for w in ["inner", "period", "outer"] {
            words.push(format!("{w}{k}"));
        }
    }
    words.push("total".to_owned());
    let pointer_refs: Vec<&str> = pointers.iter().map(String::as_str).collect();
    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let mut k = setup(
        &stored_name(name, widths, inputs + 1)?,
        target,
        &pointer_refs,
        &word_refs,
    )?;
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let last = emit_chain_steps(&mut k, inputs, steps, "", &mut |k, which| {
        let base = k.ld_param(&format!("in{which}"))?;
        let inner = k.ld_param(&format!("inner{which}"))?;
        let period = k.ld_param(&format!("period{which}"))?;
        let outer = k.ld_param(&format!("outer{which}"))?;
        let at = if is_tabled(which) {
            let mut tables = [base; 4];
            for (t, slot) in tables.iter_mut().enumerate() {
                *slot = k.ld_param(&format!("t{which}_{t}"))?;
            }
            gather_index(k, idx, [inner, period, outer], tables)
        } else {
            let (q, r, hi, at) = (r32(k), r32(k), r32(k), r32(k));
            k.line(format!("div.u32 {q}, {idx}, {inner};"));
            k.line(format!("rem.u32 {r}, {q}, {period};"));
            k.line(format!("div.u32 {hi}, {idx}, {outer};"));
            k.line(format!("mad.lo.u32 {at}, {hi}, {period}, {r};"));
            at
        };
        let value = f32r(k);
        let address = stored_address(k, base, at, width_of(widths, which));
        emit_load(k, "", value, &address.to_string(), width_of(widths, which));
        Ok(value)
    })?;
    let out = k.ld_param("out")?;
    let op = stored_address(&mut k, out, idx, width_of(widths, inputs));
    emit_store(&mut k, "", &op.to_string(), last, width_of(widths, inputs));
    k.line("ret;");
    k.finish()
}

/// Builds the binary elementwise kernels of [`periodic_words`] operands: pointers `a b out`, words `a_inner`, `a_period`, `b_inner`, `b_period`, `total`;
/// `out[i] = a[(i / a_inner) % a_period] OP b[(i / b_inner) % b_period]` with `instruction` (one rounded IEEE operation, as the gather kernels' and the
/// oracle's). No index tables: a handful of integer operations a element in place of eight table reads.
fn binary_periodic_f32(
    target: Target,
    name: &str,
    instruction: &str,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 3)?,
        target,
        &["a", "b", "out"],
        &["a_inner", "a_period", "b_inner", "b_period", "total"],
    )?;
    let (a, b, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let (a_inner, a_period) = (k.ld_param("a_inner")?, k.ld_param("a_period")?);
    let (b_inner, b_period) = (k.ld_param("b_inner")?, k.ld_param("b_period")?);
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let (ai, bi) = (r32(&mut k), r32(&mut k));
    k.line(format!("div.u32 {ai}, {idx}, {a_inner};"));
    k.line(format!("rem.u32 {ai}, {ai}, {a_period};"));
    k.line(format!("div.u32 {bi}, {idx}, {b_inner};"));
    k.line(format!("rem.u32 {bi}, {bi}, {b_period};"));
    let (va, vb, result) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let ap = stored_address(&mut k, a, ai, width_of(widths, 0));
    emit_load(&mut k, "", va, &ap.to_string(), width_of(widths, 0));
    let bp = stored_address(&mut k, b, bi, width_of(widths, 1));
    emit_load(&mut k, "", vb, &bp.to_string(), width_of(widths, 1));
    k.line(format!("{instruction} {result}, {va}, {vb};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 2));
    emit_store(&mut k, "", &op.to_string(), result, width_of(widths, 2));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_add_periodic_f32` (see [`binary_periodic_f32`]).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn add_periodic_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_periodic_f32(target, "graph_add_periodic_f32", "add.rn.f32", widths)
}

/// Builds `graph_mul_periodic_f32` (see [`binary_periodic_f32`]).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn mul_periodic_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_periodic_f32(target, "graph_mul_periodic_f32", "mul.rn.f32", widths)
}

/// Builds `graph_sub_periodic_f32` (see [`binary_periodic_f32`]).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn sub_periodic_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_periodic_f32(target, "graph_sub_periodic_f32", "sub.rn.f32", widths)
}

/// Builds `graph_div_periodic_f32` (see [`binary_periodic_f32`]).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn div_periodic_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_periodic_f32(target, "graph_div_periodic_f32", "div.rn.f32", widths)
}

/// **The longest row [`softmax_thread_f32`] runs on `target`**: past it a row's own block ([`softmax_rows_f32`]) is the shorter launch.
/// Every kernel answers the same bits (`tests/graph_softmax.rs`), so the row moves only the time. Measured by that test's timed launches
/// over 537,600 elements, a thread a row against a block a row:
///
/// | Target | Longest row | Why |
/// |---|---|---|
/// | `Sm121a` | 16 | the GB10, 2026-12-01: rows of 16 (YOLOv8n-pose's distribution) 70 against 148 us; rows of 32, 102 against 94 |
/// | `Sm86` | 32 | a 3090 with the binary32 road on, 2026-12-01: rows of 32, 58 against 72 us; rows of 64, 69 against 54 |
/// | `Sm89` | 16 | not measured on a 4090; the bound before the table |
#[must_use]
pub const fn softmax_thread_max_n(target: Target) -> u64 {
    match target {
        Target::Sm86 => 32,
        Target::Sm89 | Target::Sm121a => 16,
    }
}

/// Builds `graph_softmax_thread_f32`: [`softmax_rows_f32`] operation for operation with **a thread a row**, for rows short enough that a block
/// each is mostly threads with nothing to do. A thread folds its row's maximum in ascending order (the first element, then each strictly
/// greater one, so a leading NaN stays as it was), takes the exponentials (`e_i = exp(x_i - m)`, the difference rounded to f32, `tenta-exp`
/// v1 rounded once to f32, [`emit_exp_f32`]), sums them in ascending order from `+0.0` as it stores them, and writes `e_i / s` (`div.rn`). Pointers
/// `x out`, words `n`, `rows`; launch: block 256, a thread a row ([`softmax_thread_threads`]), `n` at most [`softmax_thread_max_n`]. The bits
/// of the row kernels and the oracle.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]). Where `out` is `binary16` the quotients take each exponential again from `x` (the same bits) instead of reading it back.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn softmax_thread_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_softmax_thread_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["n", "rows"],
    )?;
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let (n, rows) = (k.ld_param("n")?, k.ld_param("rows")?);
    let (row, i) = (r32(&mut k), r32(&mut k));
    let (done, greater) = (pred(&mut k), pred(&mut k));
    let (xrow, orow, a) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (m, v, d, e32, sum) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {i}, %tid.x;"));
    k.line(format!(
        "mad.lo.u32 {row}, {row}, {GRAPH_KERNEL_BLOCK}, {i};"
    ));
    k.line(format!("setp.ge.u32 {done}, {row}, {rows};"));
    k.line(format!("@{done} ret;"));
    emit_row_bases(
        &mut k,
        (xrow, orow),
        (row, n),
        (x, out),
        (x_width, out_width),
    );
    // the maximum, ascending
    emit_load(&mut k, "", m, &xrow.to_string(), x_width);
    k.line(format!("mov.u32 {i}, 1;"));
    k.label("TM")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra TMEND;"));
    emit_stored_address(&mut k, a, xrow, i, x_width);
    emit_load(&mut k, "", v, &a.to_string(), x_width);
    k.line(format!("setp.gt.f32 {greater}, {v}, {m};"));
    k.line(format!("@{greater} mov.f32 {m}, {v};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra TM;");
    k.label("TMEND")?;
    // the exponentials into the output and their sum, ascending from +0.0
    k.line(format!("mov.f32 {sum}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("TE")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra TEEND;"));
    emit_stored_address(&mut k, a, xrow, i, x_width);
    emit_load(&mut k, "", v, &a.to_string(), x_width);
    k.line(format!("sub.rn.f32 {d}, {v}, {m};"));
    emit_exp_f32(&mut k, d, e32, "S")?;
    if out_width == Stored::F32 {
        k.line(format!("mad.wide.u32 {a}, {i}, 4, {orow};"));
        k.line(format!("st.global.f32 [{a}], {e32};"));
    }
    k.line(format!("add.rn.f32 {sum}, {sum}, {e32};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra TE;");
    k.label("TEEND")?;
    // the quotients
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("TQ")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra TQEND;"));
    if out_width == Stored::F32 {
        k.line(format!("mad.wide.u32 {a}, {i}, 4, {orow};"));
        k.line(format!("ld.global.f32 {e32}, [{a}];"));
    } else {
        // the exponential again from its element: a function of the element alone, so the same bits as the sum's
        emit_stored_address(&mut k, a, xrow, i, x_width);
        emit_load(&mut k, "", v, &a.to_string(), x_width);
        k.line(format!("sub.rn.f32 {d}, {v}, {m};"));
        emit_exp_f32(&mut k, d, e32, "Q")?;
        emit_stored_address(&mut k, a, orow, i, out_width);
    }
    k.line(format!("div.rn.f32 {e32}, {e32}, {sum};"));
    emit_store(&mut k, "", &a.to_string(), e32, out_width);
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra TQ;");
    k.label("TQEND")?;
    k.line("ret;");
    k.finish()
}

/// Emits the addresses of row `row` of `n` elements in `x` and in `out`: `xrow = x + row n` and `orow = out + row n` in the bytes of each
/// one's stored width (one shift for both where the widths agree).
#[allow(clippy::too_many_arguments)]
fn emit_row_bases(
    k: &mut KernelBuilder,
    (xrow, orow): (Reg, Reg),
    (row, n): (Reg, Reg),
    (x, out): (Reg, Reg),
    (x_width, out_width): (Stored, Stored),
) {
    k.line(format!("mul.wide.u32 {xrow}, {row}, {n};"));
    if x_width == out_width {
        k.line(format!(
            "shl.b64 {xrow}, {xrow}, {};",
            x_width.bytes().trailing_zeros()
        ));
        k.line(format!("add.u64 {orow}, {xrow}, {out};"));
    } else {
        k.line(format!(
            "shl.b64 {orow}, {xrow}, {};",
            out_width.bytes().trailing_zeros()
        ));
        k.line(format!("add.u64 {orow}, {orow}, {out};"));
        k.line(format!(
            "shl.b64 {xrow}, {xrow}, {};",
            x_width.bytes().trailing_zeros()
        ));
    }
    k.line(format!("add.u64 {xrow}, {xrow}, {x};"));
}

/// The threads a launch of [`softmax_thread_f32`] over `rows` rows needs: a thread a row, in whole blocks.
#[must_use]
pub const fn softmax_thread_threads(rows: u64) -> u64 {
    rows.div_ceil(GRAPH_KERNEL_BLOCK as u64) * GRAPH_KERNEL_BLOCK as u64
}

/// Builds `graph_softmax_rows_f32` (version 3 and later): [`softmax_f32`] operation for operation, with **a block a row** instead of a thread a row. The block
/// loads its row into shared memory; one thread folds the maximum in ascending order (the first element, then each greater one, so a leading NaN stays as it
/// was); every thread takes the exponentials of its elements (`e_i = exp(x_i - m)`, the difference rounded to f32, `tenta-exp` v1 rounded once to f32 by [`emit_exp_f32`]: each
/// `e_i` is a function of its element alone); one thread sums them in ascending order from `+0.0`; every thread writes `e_i / s` (`div.rn`). Pointers `x out`,
/// words `n`, `rows`; launch: block 256, grid `rows`, dynamic shared [`layernorm_rows_shared_bytes`]`(n)`, `n` at most [`LAYERNORM_ROWS_MAX_N`]. The bits
/// of the per-thread kernel and the oracle.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn softmax_rows_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_softmax_rows_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["n", "rows"],
    )?;
    k.shared(
        0,
        u32::try_from(layernorm_rows_shared_bytes(LAYERNORM_ROWS_MAX_N)).unwrap_or(0),
    );
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let (n, rows) = (k.ld_param("n")?, k.ld_param("rows")?);
    let (row, tid, i) = (r32(&mut k), r32(&mut k), r32(&mut k));
    let (done, leader, greater) = (pred(&mut k), pred(&mut k), pred(&mut k));
    let (xrow, orow, sa, a) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (m, v, d, e32, sum) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("setp.ge.u32 {done}, {row}, {rows};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    emit_row_bases(
        &mut k,
        (xrow, orow),
        (row, n),
        (x, out),
        (x_width, out_width),
    );
    // the row into shared memory, coalesced
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SL")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SLEND;"));
    emit_stored_address(&mut k, a, xrow, i, x_width);
    emit_load(&mut k, "", v, &a.to_string(), x_width);
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {v};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra SL;");
    k.label("SLEND")?;
    k.line("bar.sync 0;");
    // the maximum, one thread, ascending
    k.line(format!("setp.ne.u32 {leader}, {tid}, 0;"));
    k.line(format!("@{leader} bra SMAXEND;"));
    k.line(format!("ld.shared.f32 {m}, [{sa}];"));
    k.line(format!("mov.u32 {i}, 1;"));
    k.label("SM")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SMSTORE;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v}, [{a}];"));
    k.line(format!("setp.gt.f32 {greater}, {v}, {m};"));
    k.line(format!("@{greater} mov.f32 {m}, {v};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra SM;");
    k.label("SMSTORE")?;
    k.line(format!("mad.wide.u32 {a}, {n}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {m};"));
    k.label("SMAXEND")?;
    k.line("bar.sync 0;");
    k.line(format!("mad.wide.u32 {a}, {n}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {m}, [{a}];"));
    // the exponentials, every thread its own elements
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SE")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SEEND;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v}, [{a}];"));
    k.line(format!("sub.rn.f32 {d}, {v}, {m};"));
    emit_exp_f32(&mut k, d, e32, "S")?;
    k.line(format!("st.shared.f32 [{a}], {e32};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra SE;");
    k.label("SEEND")?;
    k.line("bar.sync 0;");
    // the sum, one thread, ascending from +0.0
    k.line(format!("@{leader} bra SSUMEND;"));
    k.line(format!("mov.f32 {sum}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("SS")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SSSTORE;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v}, [{a}];"));
    k.line(format!("add.rn.f32 {sum}, {sum}, {v};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra SS;");
    k.label("SSSTORE")?;
    k.line(format!("mad.wide.u32 {a}, {n}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{a}+4], {sum};"));
    k.label("SSUMEND")?;
    k.line("bar.sync 0;");
    k.line(format!("mad.wide.u32 {a}, {n}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {sum}, [{a}+4];"));
    // the quotients
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SQ")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SQEND;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {e32}, [{a}];"));
    k.line(format!("div.rn.f32 {e32}, {e32}, {sum};"));
    emit_stored_address(&mut k, a, orow, i, out_width);
    emit_store(&mut k, "", &a.to_string(), e32, out_width);
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra SQ;");
    k.label("SQEND")?;
    k.line("ret;");
    k.finish()
}

/// The batch, rows and columns of a Transpose that swaps the last two axes and keeps the others (`[.., a, b]` to `[.., b, a]`), else `None`.
#[must_use]
pub fn swap_last_two(x: &[u64], perm: &[usize]) -> Option<[u64; 3]> {
    let rank = x.len();
    if rank < 2 || perm.len() != rank {
        return None;
    }
    let leading = perm.get(..rank - 2)?;
    if !leading.iter().copied().eq(0..rank - 2)
        || perm.get(rank - 2) != Some(&(rank - 1))
        || perm.get(rank - 1) != Some(&(rank - 2))
    {
        return None;
    }
    let n: u64 = x.get(..rank - 2)?.iter().product();
    Some([n, *x.get(rank - 2)?, *x.get(rank - 1)?])
}

/// The threads a launch of [`transpose_swap_f32`] needs for `n` matrices of `a` rows and `b` columns: a block of [`GRAPH_KERNEL_BLOCK`] threads for each 32 x 32 tile.
#[must_use]
pub fn transpose_swap_threads(n: u64, a: u64, b: u64) -> u64 {
    n * a.div_ceil(32) * b.div_ceil(32) * u64::from(GRAPH_KERNEL_BLOCK)
}

/// Builds `graph_transpose_swap_f32` (version 4 and later): the Transpose that swaps the last two axes, `[n, a, b]` to `[n, b, a]`, as a copy through a
/// 32 x 33 tile in shared memory, so that both the reads and the writes are coalesced (the gather kernel reads four index tables an element and writes
/// strided). A copy: exact. Pointers `x out`, words `a`, `b`, `blocks_b` (tiles along `b`), `blocks_a` (tiles along `a`); launch [`transpose_swap_threads`] threads.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn transpose_swap_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_transpose_swap_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["a", "b", "blocks_b", "blocks_a"],
    )?;
    k.shared(32 * 33 * 4, 0);
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (a, b, blocks_b, blocks_a) = (
        k.ld_param("a")?,
        k.ld_param("b")?,
        k.ld_param("blocks_b")?,
        k.ld_param("blocks_a")?,
    );
    let (blk, tid, bx, by, nn, a0, b0, lx, ly, base, row, col, at) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (ok_row, ok_col, ok) = (pred(&mut k), pred(&mut k), pred(&mut k));
    let (sm, addr) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let v = f32r(&mut k);
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("rem.u32 {bx}, {blk}, {blocks_b};"));
    k.line(format!("div.u32 {nn}, {blk}, {blocks_b};"));
    k.line(format!("rem.u32 {by}, {nn}, {blocks_a};"));
    k.line(format!("div.u32 {nn}, {nn}, {blocks_a};"));
    k.line(format!("shl.b32 {a0}, {by}, 5;"));
    k.line(format!("shl.b32 {b0}, {bx}, 5;"));
    k.line(format!("and.b32 {lx}, {tid}, 31;"));
    k.line(format!("shr.u32 {ly}, {tid}, 5;"));
    k.line(format!("mul.lo.u32 {base}, {nn}, {a};"));
    k.line(format!("mul.lo.u32 {base}, {base}, {b};"));
    k.line(format!("mov.u64 {sm}, smem;"));
    // the tile in: rows of the input (axis a), columns along b
    for j in 0..4_u32 {
        k.line(format!("add.u32 {row}, {a0}, {ly};"));
        k.line(format!("add.u32 {row}, {row}, {};", 8 * j));
        k.line(format!("add.u32 {col}, {b0}, {lx};"));
        k.line(format!("setp.lt.u32 {ok_row}, {row}, {a};"));
        k.line(format!("setp.lt.u32 {ok_col}, {col}, {b};"));
        k.line(format!("and.pred {ok}, {ok_row}, {ok_col};"));
        k.line(format!("mad.lo.u32 {at}, {row}, {b}, {col};"));
        k.line(format!("add.u32 {at}, {at}, {base};"));
        emit_stored_address(&mut k, addr, x, at, width_of(widths, 0));
        k.line(format!("mov.f32 {v}, 0f00000000;"));
        emit_load(
            &mut k,
            &format!("@{ok} "),
            v,
            &addr.to_string(),
            width_of(widths, 0),
        );
        k.line(format!("add.u32 {at}, {ly}, {};", 8 * j));
        k.line(format!("mad.lo.u32 {at}, {at}, 33, {lx};"));
        k.line(format!("mad.wide.u32 {addr}, {at}, 4, {sm};"));
        k.line(format!("st.shared.f32 [{addr}], {v};"));
    }
    k.line("bar.sync 0;");
    // the tile out: rows of the output (axis b), columns along a
    for j in 0..4_u32 {
        k.line(format!("add.u32 {row}, {b0}, {ly};"));
        k.line(format!("add.u32 {row}, {row}, {};", 8 * j));
        k.line(format!("add.u32 {col}, {a0}, {lx};"));
        k.line(format!("setp.lt.u32 {ok_row}, {row}, {b};"));
        k.line(format!("setp.lt.u32 {ok_col}, {col}, {a};"));
        k.line(format!("and.pred {ok}, {ok_row}, {ok_col};"));
        k.line(format!("mad.lo.u32 {at}, {lx}, 33, {ly};"));
        k.line(format!("add.u32 {at}, {at}, {};", 8 * j));
        k.line(format!("mad.wide.u32 {addr}, {at}, 4, {sm};"));
        k.line(format!("ld.shared.f32 {v}, [{addr}];"));
        k.line(format!("mad.lo.u32 {at}, {row}, {a}, {col};"));
        k.line(format!("add.u32 {at}, {at}, {base};"));
        emit_stored_address(&mut k, addr, out, at, width_of(widths, 1));
        emit_store(
            &mut k,
            &format!("@{ok} "),
            &addr.to_string(),
            v,
            width_of(widths, 1),
        );
    }
    k.line("ret;");
    k.finish()
}

/// The widest row [`layernorm_rows_f32`] holds in shared memory (a row, its mean and its root: 4 bytes each).
pub const LAYERNORM_ROWS_MAX_N: u64 = 8192;
/// The dynamic shared bytes a launch of [`layernorm_rows_f32`] over rows of `n` elements asks for.
#[must_use]
pub const fn layernorm_rows_shared_bytes(n: u64) -> u64 {
    (n + 2) * 4 / 16 * 16 + 16
}

/// Builds `graph_layernorm_rows_f32` (version 7): [`layernorm_f32`] operation for operation, with **a block a row** instead of a thread a row: the block
/// loads its row into shared memory coalesced, one thread folds the mean and the sum of squares in ascending order out of shared memory (four loads
/// ahead of their additions, the same additions in the same order), and the block writes the row. Pointers `x scale bias out`, words `n`, `rows`, `epsilon`,
/// `has_bias`; launch: block 256, grid `rows`, dynamic shared [`layernorm_rows_shared_bytes`]`(n)`, `n` at most [`LAYERNORM_ROWS_MAX_N`]. Bit for bit the
/// per-thread kernel and the oracle, at a fraction of the latency: there a row sums were one thread alone with its loads uncoalesced and unhidden.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn layernorm_rows_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_layernorm_rows_f32", widths, 2)?,
        target,
        &["x", "scale", "bias", "out"],
        &["n", "rows", "epsilon", "has_bias"],
    )?;
    k.shared(
        0,
        u32::try_from(layernorm_rows_shared_bytes(LAYERNORM_ROWS_MAX_N)).unwrap_or(0),
    );
    let (x, scale, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("scale")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let (n, rows, epsilon, has_bias) = (
        k.ld_param("n")?,
        k.ld_param("rows")?,
        k.ld_param("epsilon")?,
        k.ld_param("has_bias")?,
    );
    let (row, tid, i, n4) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    let (done, leader, bias_on) = (pred(&mut k), pred(&mut k), pred(&mut k));
    let (xrow, orow, sa, a, sb) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (acc, v0, v1, v2, v3, divisor, mean, root, eps, d, q, s, y, b) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("setp.ge.u32 {done}, {row}, {rows};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    emit_row_bases(
        &mut k,
        (xrow, orow),
        (row, n),
        (x, out),
        (x_width, out_width),
    );
    // the row into shared memory, coalesced
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("LL")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LLEND;"));
    emit_stored_address(&mut k, a, xrow, i, x_width);
    emit_load(&mut k, "", v0, &a.to_string(), x_width);
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {v0};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra LL;");
    k.label("LLEND")?;
    k.line("bar.sync 0;");
    k.line(format!("setp.ne.u32 {leader}, {tid}, 0;"));
    k.line(format!("@{leader} bra LWAIT;"));
    k.line(format!("cvt.rn.f32.u32 {divisor}, {n};"));
    k.line(format!("and.b32 {n4}, {n}, 0xfffffffc;"));
    // pass one: the sum, ascending from +0.0
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LS4")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n4};"));
    k.line(format!("@{done} bra LS1;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v0}, [{a}];"));
    k.line(format!("ld.shared.f32 {v1}, [{a}+4];"));
    k.line(format!("ld.shared.f32 {v2}, [{a}+8];"));
    k.line(format!("ld.shared.f32 {v3}, [{a}+12];"));
    for v in [&v0, &v1, &v2, &v3] {
        k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    }
    k.line(format!("add.u32 {i}, {i}, 4;"));
    k.line("bra LS4;");
    k.label("LS1")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LSEND;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v0}, [{a}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v0};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LS1;");
    k.label("LSEND")?;
    k.line(format!("div.rn.f32 {mean}, {acc}, {divisor};"));
    // pass two: the sum of squares of the deviations, ascending
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LQ4")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n4};"));
    k.line(format!("@{done} bra LQ1;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v0}, [{a}];"));
    k.line(format!("ld.shared.f32 {v1}, [{a}+4];"));
    k.line(format!("ld.shared.f32 {v2}, [{a}+8];"));
    k.line(format!("ld.shared.f32 {v3}, [{a}+12];"));
    for v in [&v0, &v1, &v2, &v3] {
        k.line(format!("sub.rn.f32 {d}, {v}, {mean};"));
        k.line(format!("mul.rn.f32 {d}, {d}, {d};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {d};"));
    }
    k.line(format!("add.u32 {i}, {i}, 4;"));
    k.line("bra LQ4;");
    k.label("LQ1")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LQEND;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v0}, [{a}];"));
    k.line(format!("sub.rn.f32 {d}, {v0}, {mean};"));
    k.line(format!("mul.rn.f32 {d}, {d}, {d};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {d};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LQ1;");
    k.label("LQEND")?;
    k.line(format!("div.rn.f32 {root}, {acc}, {divisor};"));
    k.line(format!("mov.b32 {eps}, {epsilon};"));
    k.line(format!("add.rn.f32 {root}, {root}, {eps};"));
    k.line(format!("sqrt.rn.f32 {root}, {root};"));
    k.line(format!("mad.wide.u32 {a}, {n}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {mean};"));
    k.line(format!("st.shared.f32 [{a}+4], {root};"));
    k.label("LWAIT")?;
    k.line("bar.sync 0;");
    k.line(format!("mad.wide.u32 {a}, {n}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {mean}, [{a}];"));
    k.line(format!("ld.shared.f32 {root}, [{a}+4];"));
    k.line(format!("setp.ne.u32 {bias_on}, {has_bias}, 0;"));
    // the row out, every thread an element at a time
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("LO")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LDONE;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {sa};"));
    k.line(format!("ld.shared.f32 {v0}, [{a}];"));
    k.line(format!("sub.rn.f32 {d}, {v0}, {mean};"));
    k.line(format!("div.rn.f32 {q}, {d}, {root};"));
    k.line(format!("mad.wide.u32 {sb}, {i}, 4, {scale};"));
    k.line(format!("ld.global.f32 {s}, [{sb}];"));
    k.line(format!("mul.rn.f32 {y}, {q}, {s};"));
    k.line(format!("mad.wide.u32 {sb}, {i}, 4, {bias};"));
    k.line(format!("@{bias_on} ld.global.f32 {b}, [{sb}];"));
    k.line(format!("@{bias_on} add.rn.f32 {y}, {y}, {b};"));
    emit_stored_address(&mut k, a, orow, i, out_width);
    emit_store(&mut k, "", &a.to_string(), y, out_width);
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra LO;");
    k.label("LDONE")?;
    k.line("ret;");
    k.finish()
}

/// The most channels [`layernorm_columns_f32`] takes: its tile, `C x cols` elements and two statistics a column, is at most 64 KiB and
/// 256 bytes at 512 channels and 32 columns, inside the dynamic shared memory every target's block may opt into.
pub const LAYERNORM_COLUMNS_MAX_C: u64 = 512;

/// **The shortest row [`layernorm_columns_f32`] is chosen for** (the shape's alone, never `N`'s): below it the two swaps and the rows norm
/// it replaces run as fast. On the GB10 at `C = 512` (`the_columns_layernorm_times_against_the_swaps_and_the_rows_norm`, a diagnostic) the
/// kernel took 6.94 us at `N = 1`, `W = 96` against 7.20 us for the swaps and the rows norm, a tie, and Supertonic-3 served at `W = 96`
/// measured 0.994 of the tip; from `W = 160` it is ahead, 7.49 against 8.00 us at `N = 1`, `W = 160`, and 8.09 against 10.01 at `N = 1`,
/// `W = 256`.
pub const LAYERNORM_COLUMNS_MIN_W: u64 = 160;

/// The columns a block of [`layernorm_columns_f32`] may take, one kernel each: a power of two that divides the block.
pub const LAYERNORM_COLUMNS_COLS: [u32; 6] = [1, 2, 4, 8, 16, 32];

/// **The columns a block of [`layernorm_columns_f32`] takes for `[N, C, W]`**: a function of the row's `w` alone, never of `N`, the seats or
/// the call (every count answers the same bits; `c` is taken for a later row of the table). Four columns below 256 (24 blocks a row at
/// `W = 96`), eight from 256: the GB10's card timing at `C = 512` (`the_columns_layernorm_times_against_the_swaps_and_the_rows_norm`),
/// where 32 columns a block cost 19 us against the swaps' and the rows norm's 7.2 at `W = 96`, a column's chain being one thread's.
#[must_use]
pub const fn layernorm_columns_cols(c: u64, w: u64) -> u32 {
    let _ = c;
    if w < 256 { 4 } else { 8 }
}

/// The dynamic shared bytes a launch of [`layernorm_columns_f32`] of `cols` columns a block over `c` channels asks for: the tile and each
/// column's mean and root.
#[must_use]
pub const fn layernorm_columns_shared_bytes(c: u64, cols: u32) -> u64 {
    (c + 2) * cols as u64 * 4
}

/// The registers one pass of [`layernorm_columns_f32`] walks a column with: `group` the four elements loaded ahead of their use.
struct ColumnPass {
    cols: u32,
    c: Reg,
    c4: Reg,
    lane: Reg,
    ch: Reg,
    at: Reg,
    sm: Reg,
    a: Reg,
    done: Reg,
    group: [Reg; 4],
}

/// **One pass of a column of [`layernorm_columns_f32`]**: `body` on each of the column's `c` elements in ascending channel order, out of
/// shared memory (`ch · cols + lane`), with the rows kernel's loop: whole groups of four loaded ahead of their four bodies, then the last
/// `c mod 4` one at a time. Labels start with `name`. (Loads two groups ahead, rotated through registers, measured slower on the GB10: the
/// pass is one thread's instructions.)
fn emit_column_pass(
    k: &mut KernelBuilder,
    pass: &ColumnPass,
    name: &str,
    body: impl Fn(&mut KernelBuilder, Reg),
) -> Result<(), EmitError> {
    let ColumnPass {
        cols,
        c,
        c4,
        lane,
        ch,
        at,
        sm,
        a,
        done,
        group,
    } = pass;
    let stride = cols * 4;
    k.line(format!("mov.u32 {ch}, 0;"));
    k.label(&format!("{name}4"))?;
    k.line(format!("setp.ge.u32 {done}, {ch}, {c4};"));
    k.line(format!("@{done} bra {name}1;"));
    k.line(format!("mad.lo.u32 {at}, {ch}, {cols}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {at}, 4, {sm};"));
    for (step, value) in group.iter().enumerate() {
        let offset = step as u32 * stride;
        if offset == 0 {
            k.line(format!("ld.shared.f32 {value}, [{a}];"));
        } else {
            k.line(format!("ld.shared.f32 {value}, [{a}+{offset}];"));
        }
    }
    for value in group {
        body(k, *value);
    }
    k.line(format!("add.u32 {ch}, {ch}, 4;"));
    k.line(format!("bra {name}4;"));
    k.label(&format!("{name}1"))?;
    k.line(format!("setp.ge.u32 {done}, {ch}, {c};"));
    k.line(format!("@{done} bra {name}END;"));
    k.line(format!("mad.lo.u32 {at}, {ch}, {cols}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {at}, 4, {sm};"));
    k.line(format!("ld.shared.f32 {}, [{a}];", group[0]));
    body(k, group[0]);
    k.line(format!("add.u32 {ch}, {ch}, 1;"));
    k.line(format!("bra {name}1;"));
    k.label(&format!("{name}END"))?;
    Ok(())
}

/// Builds `graph_layernorm_columns{cols}_f32` (version 7, the shared planner's `fold_channel_norms`): **the layer norm over axis 1 of
/// `[N, C, W]`**, each column `(n, ., w)` normalized over its `C` channels, written as `[N, C, W]`: what `Transpose(perm = [0, 2, 1])`, the
/// layer norm of the last axis and `Transpose(perm = [0, 2, 1])` back wrote, in one launch. A block takes `cols` columns of one row
/// ([`LAYERNORM_COLUMNS_COLS`]): its 256 threads load the `C x cols` tile into shared memory (`256 / cols` channels at a time, a thread a
/// column of one), then the block's first `cols` threads each fold one column's mean and sum of squares in ascending channel order out of
/// shared memory, with [`layernorm_rows_f32`]'s operations in its order (four loads ahead of their additions, the same `add.rn`, `sub.rn`,
/// `mul.rn`, `div.rn` by `cvt.rn` of `C`, `+ epsilon`, `sqrt.rn`), and every thread writes its elements of the tile, `(x - mean) / root *
/// scale + bias` as the rows kernel's output step. A column's statistics are one thread's chain whatever `cols` is, so each column's bits are
/// the bits the rows kernel wrote for that row of the transposed tensor at every `cols`; a column past `W` is computed over zeros and never
/// stored. Pointers `x scale bias out`, words `c`, `w`, `blocks_w` (tiles of `cols` along `w`), `epsilon`, `has_bias`; launch: block 256,
/// grid `N · blocks_w`, dynamic shared [`layernorm_columns_shared_bytes`]`(c, cols)`, `c` at most [`LAYERNORM_COLUMNS_MAX_C`]. `widths` are
/// the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// [`EmitError::BadOperand`] for `cols` outside [`LAYERNORM_COLUMNS_COLS`]; a builder error, or more widths than activation operands.
pub fn layernorm_columns_f32(
    target: Target,
    cols: u32,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    if !LAYERNORM_COLUMNS_COLS.contains(&cols) {
        return Err(EmitError::BadOperand(
            "a column count the columns kernel has no form for",
        ));
    }
    let (shift, step, stride) = (cols.trailing_zeros(), GRAPH_KERNEL_BLOCK / cols, cols * 4);
    let mut k = setup(
        &stored_name(&format!("graph_layernorm_columns{cols}_f32"), widths, 2)?,
        target,
        &["x", "scale", "bias", "out"],
        &["c", "w", "blocks_w", "epsilon", "has_bias"],
    )?;
    k.shared(
        0,
        u32::try_from(layernorm_columns_shared_bytes(
            LAYERNORM_COLUMNS_MAX_C,
            cols,
        ))
        .unwrap_or(0),
    );
    let (x, scale, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("scale")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let (c, w, blocks_w, epsilon, has_bias) = (
        k.ld_param("c")?,
        k.ld_param("w")?,
        k.ld_param("blocks_w")?,
        k.ld_param("epsilon")?,
        k.ld_param("has_bias")?,
    );
    let (blk, tid, lane, first, row, column, base, ch, at, c4, stats) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (inside, done, leader, bias_on) = (pred(&mut k), pred(&mut k), pred(&mut k), pred(&mut k));
    let (sm, a, sb) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (acc, v0, divisor, mean, root, eps, d, q, s, y, b) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    let pass = ColumnPass {
        cols,
        c,
        c4,
        lane,
        ch,
        at,
        sm,
        a,
        done,
        group: [0; 4].map(|_| f32r(&mut k)),
    };
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    // this thread's column of the tile and the first channel it stages and writes
    k.line(format!("and.b32 {lane}, {tid}, {};", cols - 1));
    k.line(format!("shr.u32 {first}, {tid}, {shift};"));
    // the block's row and its first column; this thread's column and whether it lies inside the row
    k.line(format!("div.u32 {row}, {blk}, {blocks_w};"));
    k.line(format!("rem.u32 {column}, {blk}, {blocks_w};"));
    k.line(format!("shl.b32 {column}, {column}, {shift};"));
    k.line(format!("add.u32 {column}, {column}, {lane};"));
    k.line(format!("setp.lt.u32 {inside}, {column}, {w};"));
    // the element index of this column's first element, `row · c · w + column`
    k.line(format!("mul.lo.u32 {base}, {row}, {c};"));
    k.line(format!("mul.lo.u32 {base}, {base}, {w};"));
    k.line(format!("add.u32 {base}, {base}, {column};"));
    k.line(format!("mov.u64 {sm}, smem;"));
    // the tile into shared memory: channel `ch` of this thread's column at `ch · cols + lane` (zero past the row's end)
    k.line(format!("mov.u32 {ch}, {first};"));
    k.label("CL")?;
    k.line(format!("setp.ge.u32 {done}, {ch}, {c};"));
    k.line(format!("@{done} bra CLEND;"));
    k.line(format!("mov.f32 {v0}, 0f00000000;"));
    k.line(format!("mad.lo.u32 {at}, {ch}, {w}, {base};"));
    emit_stored_address(&mut k, a, x, at, x_width);
    emit_load(&mut k, &format!("@{inside} "), v0, &a.to_string(), x_width);
    k.line(format!("mad.lo.u32 {at}, {ch}, {cols}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {at}, 4, {sm};"));
    k.line(format!("st.shared.f32 [{a}], {v0};"));
    k.line(format!("add.u32 {ch}, {ch}, {step};"));
    k.line("bra CL;");
    k.label("CLEND")?;
    k.line("bar.sync 0;");
    // the statistics of each column, the first `cols` threads a column each: the rows kernel's two passes over the column's channels
    k.line(format!("setp.ge.u32 {leader}, {tid}, {cols};"));
    k.line(format!("@{leader} bra CWAIT;"));
    k.line(format!("cvt.rn.f32.u32 {divisor}, {c};"));
    k.line(format!("and.b32 {c4}, {c}, 0xfffffffc;"));
    // pass one: the sum, ascending from +0.0
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    emit_column_pass(&mut k, &pass, "CS", |k, v| {
        k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    })?;
    k.line(format!("div.rn.f32 {mean}, {acc}, {divisor};"));
    // pass two: the sum of squares of the deviations, ascending
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    emit_column_pass(&mut k, &pass, "CQ", |k, v| {
        k.line(format!("sub.rn.f32 {d}, {v}, {mean};"));
        k.line(format!("mul.rn.f32 {d}, {d}, {d};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {d};"));
    })?;
    k.line(format!("div.rn.f32 {root}, {acc}, {divisor};"));
    k.line(format!("mov.b32 {eps}, {epsilon};"));
    k.line(format!("add.rn.f32 {root}, {root}, {eps};"));
    k.line(format!("sqrt.rn.f32 {root}, {root};"));
    // the column's mean and root after the tile: `c · cols + lane` and `(c + 1) · cols + lane`
    k.line(format!("mad.lo.u32 {stats}, {c}, {cols}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {stats}, 4, {sm};"));
    k.line(format!("st.shared.f32 [{a}], {mean};"));
    k.line(format!("st.shared.f32 [{a}+{stride}], {root};"));
    k.label("CWAIT")?;
    k.line("bar.sync 0;");
    k.line(format!("mad.lo.u32 {stats}, {c}, {cols}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {stats}, 4, {sm};"));
    k.line(format!("ld.shared.f32 {mean}, [{a}];"));
    k.line(format!("ld.shared.f32 {root}, [{a}+{stride}];"));
    k.line(format!("setp.ne.u32 {bias_on}, {has_bias}, 0;"));
    // the tile out: `256 / cols` channels at a time, a thread a column inside the row
    k.line(format!("@!{inside} bra CDONE;"));
    k.line(format!("mov.u32 {ch}, {first};"));
    k.label("CO")?;
    k.line(format!("setp.ge.u32 {done}, {ch}, {c};"));
    k.line(format!("@{done} bra CDONE;"));
    k.line(format!("mad.lo.u32 {at}, {ch}, {cols}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {at}, 4, {sm};"));
    k.line(format!("ld.shared.f32 {v0}, [{a}];"));
    k.line(format!("sub.rn.f32 {d}, {v0}, {mean};"));
    k.line(format!("div.rn.f32 {q}, {d}, {root};"));
    k.line(format!("mad.wide.u32 {sb}, {ch}, 4, {scale};"));
    k.line(format!("ld.global.f32 {s}, [{sb}];"));
    k.line(format!("mul.rn.f32 {y}, {q}, {s};"));
    k.line(format!("mad.wide.u32 {sb}, {ch}, 4, {bias};"));
    k.line(format!("@{bias_on} ld.global.f32 {b}, [{sb}];"));
    k.line(format!("@{bias_on} add.rn.f32 {y}, {y}, {b};"));
    k.line(format!("mad.lo.u32 {at}, {ch}, {w}, {base};"));
    emit_stored_address(&mut k, a, out, at, out_width);
    emit_store(&mut k, "", &a.to_string(), y, out_width);
    k.line(format!("add.u32 {ch}, {ch}, {step};"));
    k.line("bra CO;");
    k.label("CDONE")?;
    k.line("ret;");
    k.finish()
}

/// Builds `graph_embedding_f32` (version 7, Gather-11 on axis 0): pointers `table ids out`, words `row`, `rows`, `total` (`ids` count times `row`). One thread an
/// output element: the row is the little-endian `int64` index it falls in (a negative one counts once from the end), the column what is left; an index outside
/// `[-rows, rows)` stores `+0.0`. A copy: exact.
/// `widths` is the stored width of `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn embedding_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_embedding_f32", widths, 1)?,
        target,
        &["table", "ids", "out"],
        &["row", "rows", "total"],
    )?;
    let (table, ids, out) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("out")?);
    let (row, rows, total) = (
        k.ld_param("row")?,
        k.ld_param("rows")?,
        k.ld_param("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (at, column, id32, offset) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    let (id_address, id, rows64, table_address) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (negative, valid) = (pred(&mut k), pred(&mut k));
    let v = f32r(&mut k);
    k.line(format!("div.u32 {at}, {idx}, {row};"));
    k.line(format!("rem.u32 {column}, {idx}, {row};"));
    k.line(format!("mad.wide.u32 {id_address}, {at}, 8, {ids};"));
    k.line(format!("ld.global.b64 {id}, [{id_address}];"));
    k.line(format!("cvt.u64.u32 {rows64}, {rows};"));
    k.line(format!("setp.lt.s64 {negative}, {id}, 0;"));
    k.line(format!("@{negative} add.s64 {id}, {id}, {rows64};"));
    // unsigned: an index still negative is far above the rows
    k.line(format!("setp.lt.u64 {valid}, {id}, {rows64};"));
    k.line(format!("cvt.u32.u64 {id32}, {id};"));
    k.line(format!("mad.lo.u32 {offset}, {id32}, {row}, {column};"));
    k.line(format!(
        "mad.wide.u32 {table_address}, {offset}, 4, {table};"
    ));
    k.line(format!("mov.f32 {v}, 0f00000000;"));
    k.line(format!("@{valid} ld.global.f32 {v}, [{table_address}];"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 0));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 0));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_constlist_f32` (version 7, the list node): pointers `out table`, word `total`; `out[i] = table[i]`, bit for bit.
/// `widths` is the stored width of `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn constlist_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_constlist_f32", widths, 1)?,
        target,
        &["out", "table"],
        &["total"],
    )?;
    let (out, table) = (k.ld_param("out")?, k.ld_param("table")?);
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let v = f32r(&mut k);
    let tp = element_address(&mut k, table, idx);
    k.line(format!("ld.global.f32 {v}, [{tp}];"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 0));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 0));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_gather_f32`: pointers `src out t0 t1 t2 t3`, words `d1 d2 d3 total` (the output is
/// `[d0, d1, d2, d3]`, `total = d0·d1·d2·d3`); `out[i] = src[T0[c0] + T1[c1] + T2[c2] + T3[c3]]`.
/// `widths` are the stored widths of `src` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn gather_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_gather_f32", widths, 2)?,
        target,
        &["src", "out", "t0", "t1", "t2", "t3"],
        &["d1", "d2", "d3", "total"],
    )?;
    let (src, out) = (k.ld_param("src")?, k.ld_param("out")?);
    let mut tables = [src; 4];
    for (slot, name) in tables.iter_mut().zip(TABLES) {
        *slot = k.ld_param(name)?;
    }
    let mut dims = [src; 3];
    for (slot, name) in dims.iter_mut().zip(GATHER_DIMS) {
        *slot = k.ld_param(name)?;
    }
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let at = gather_index(&mut k, idx, dims, tables);
    let v = f32r(&mut k);
    let sp = stored_address(&mut k, src, at, width_of(widths, 0));
    emit_load(&mut k, "", v, &sp.to_string(), width_of(widths, 0));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_add_f32`: pointers `a b out a0 a1 a2 a3 b0 b1 b2 b3`, words `d1 d2 d3 total`;
/// `out[i] = f32(a[A(i)] + b[B(i)])`, each operand gathered through its four tables (a broadcast axis has a table of
/// zeros).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn add_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_f32(target, "graph_add_f32", "add.rn.f32", widths)
}

fn binary_f32(
    target: Target,
    name: &str,
    instruction: &str,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 3)?,
        target,
        &[
            "a", "b", "out", "a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3",
        ],
        &["d1", "d2", "d3", "total"],
    )?;
    let (a, b, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let mut a_tables = [a; 4];
    for (slot, name) in a_tables.iter_mut().zip(["a0", "a1", "a2", "a3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut b_tables = [a; 4];
    for (slot, name) in b_tables.iter_mut().zip(["b0", "b1", "b2", "b3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut dims = [a; 3];
    for (slot, name) in dims.iter_mut().zip(GATHER_DIMS) {
        *slot = k.ld_param(name)?;
    }
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let (ai, bi) = (
        gather_index(&mut k, idx, dims, a_tables),
        gather_index(&mut k, idx, dims, b_tables),
    );
    let (va, vb, sum) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let ap = stored_address(&mut k, a, ai, width_of(widths, 0));
    emit_load(&mut k, "", va, &ap.to_string(), width_of(widths, 0));
    let bp = stored_address(&mut k, b, bi, width_of(widths, 1));
    emit_load(&mut k, "", vb, &bp.to_string(), width_of(widths, 1));
    k.line(format!("{instruction} {sum}, {va}, {vb};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 2));
    emit_store(&mut k, "", &op.to_string(), sum, width_of(widths, 2));
    k.line("ret;");
    k.finish()
}

/// Four-axis shape: `dims` padded with leading ones.
fn pad4(dims: &[u64]) -> Result<[u64; 4], GraphKernelError> {
    if dims.len() > 4 || dims.iter().any(|&d| d == 0 || d >= ELEMENT_LIMIT) {
        return Err(GraphKernelError::Shape);
    }
    let mut out = [1_u64; 4];
    out[4 - dims.len()..].copy_from_slice(dims);
    Ok(out)
}

fn strides4(dims: &[u64; 4]) -> [u64; 4] {
    let mut strides = [1_u64; 4];
    for axis in (0..3).rev() {
        strides[axis] = strides[axis + 1] * dims[axis + 1];
    }
    strides
}

fn checked_table(entries: impl Iterator<Item = u64>) -> Result<Vec<u32>, GraphKernelError> {
    entries
        .map(|v| {
            if v >= ELEMENT_LIMIT {
                Err(GraphKernelError::Extent)
            } else {
                u32::try_from(v).map_err(|_| GraphKernelError::Extent)
            }
        })
        .collect()
}

/// The output extents as the kernel's `d1 d2 d3` and `total`, for a shape of at most four axes.
///
/// # Errors
/// A rank past four, a zero extent, or a count at or past [`ELEMENT_LIMIT`].
pub fn gather_words(out_dims: &[u64]) -> Result<([u32; 3], u32), GraphKernelError> {
    let d = pad4(out_dims)?;
    let total = d
        .iter()
        .try_fold(1_u64, |a, &x| a.checked_mul(x))
        .filter(|t| *t < ELEMENT_LIMIT);
    let total = total.ok_or(GraphKernelError::Extent)?;
    Ok((
        [d[1] as u32, d[2] as u32, d[3] as u32],
        u32::try_from(total).map_err(|_| GraphKernelError::Extent)?,
    ))
}

/// The four tables of a Resize-11 (nearest, asymmetric, floor): per axis `i → clamp(⌊i / scale⌋, 0, d − 1)` with the
/// division in binary64 (the CPU kernel's), times the input stride. `scales` are the f32 bit patterns, one per axis of
/// `in_dims`.
///
/// # Errors
/// A rank past four or a scale list that is not one per axis.
pub fn resize_tables(
    in_dims: &[u64],
    scales: &[u32],
    out_dims: &[u64],
) -> Result<[Vec<u32>; 4], GraphKernelError> {
    if scales.len() != in_dims.len() || out_dims.len() != in_dims.len() {
        return Err(GraphKernelError::Shape);
    }
    let (i4, o4) = (pad4(in_dims)?, pad4(out_dims)?);
    let strides = strides4(&i4);
    let lead = 4 - in_dims.len();
    let mut tables: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        tables[axis] = if axis < lead {
            vec![0]
        } else {
            let scale = f64::from(f32::from_bits(scales[axis - lead]));
            let limit = i4[axis] - 1;
            checked_table((0..o4[axis]).map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let position = (i as f64 / scale).floor();
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let index = if position <= 0.0 {
                    0
                } else if position >= limit as f64 {
                    limit
                } else {
                    position as u64
                };
                index * strides[axis]
            }))?
        };
    }
    Ok(tables)
}

/// **The tap table of a linear Resize** (profile version 8; ADR-0045 amendment of 2026-12-01): the shared plan's four entries
/// (`tenta_schedule::graph::RESIZE_LINEAR_ENTRIES`) a result row, then four a result column, each the first tap's element offset, the
/// second's, and the two weights' bits. A row's offsets are in elements of the input plane (`tap · width`), a column's in elements of a
/// row: the layout of AMD's block, so the two backends read one table. The taps are the host's
/// (`tenta_schedule::graph::resize_linear_axis`).
///
/// # Errors
/// An offset at or past [`ELEMENT_LIMIT`].
pub fn resize_linear_table(
    width: u64,
    rows: &[tenta_schedule::graph::LinearTap],
    columns: &[tenta_schedule::graph::LinearTap],
) -> Result<Vec<u32>, GraphKernelError> {
    let mut table = Vec::with_capacity((rows.len() + columns.len()) * 4);
    for (taps, stride) in [(rows, width), (columns, 1)] {
        for tap in taps {
            for element in [tap.first, tap.second] {
                let offset = element
                    .checked_mul(stride)
                    .filter(|offset| *offset < ELEMENT_LIMIT)
                    .ok_or(GraphKernelError::Extent)?;
                table.push(u32::try_from(offset).map_err(|_| GraphKernelError::Extent)?);
            }
            table.push(tap.first_weight.to_bits());
            table.push(tap.second_weight.to_bits());
        }
    }
    Ok(table)
}

/// Builds `graph_resize_linear_f32`, **the linear Resize over the planes of `[N, C, H, W]`** (profile version 8; ADR-0045 amendment
/// of 2026-12-01): pointers `src out taps`, words `rows columns in_plane total` (the result plane's extents, the input plane's element
/// count, the result's). A thread an element: plane `p`, row `r`, column `c`; with the row's entry `(y0, y1, wy0, wy1)` and the
/// column's `(x0, x1, wx0, wx1)` of [`resize_linear_table`] and `a = src + p · in_plane`,
/// `out = (a[y0 + x0] · wx0 + a[y0 + x1] · wx1) · wy0 + (a[y1 + x0] · wx0 + a[y1 + x1] · wx1) · wy1`: every product and every sum
/// rounded to binary32 on its own (`mul.rn`, `add.rn`, no fused multiply-add), the first tap's term the left operand of every sum,
/// the rows first. The bits of `tenta_schedule::graph::resize_linear_plane` for every number; a NaN answers a NaN, its payload the
/// device's (PTX arithmetic answers the canonical NaN; the ADR-0045 amendment of 2026-12-01, NVIDIA's kernel).
/// `widths` are the stored widths of `src` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn resize_linear_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_resize_linear_f32", widths, 2)?,
        target,
        &["src", "out", "taps"],
        &["rows", "columns", "in_plane", "total"],
    )?;
    let (src, out, taps) = (k.ld_param("src")?, k.ld_param("out")?, k.ld_param("taps")?);
    let (rows, columns, in_plane) = (
        k.ld_param("rows")?,
        k.ld_param("columns")?,
        k.ld_param("in_plane")?,
    );
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let (plane, p, rest, r, c, base, column_entry) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mul.lo.u32 {plane}, {rows}, {columns};"));
    k.line(format!("div.u32 {p}, {idx}, {plane};"));
    k.line(format!("mul.lo.u32 {rest}, {p}, {plane};"));
    k.line(format!("sub.u32 {rest}, {idx}, {rest};"));
    k.line(format!("div.u32 {r}, {rest}, {columns};"));
    k.line(format!("mul.lo.u32 {c}, {r}, {columns};"));
    k.line(format!("sub.u32 {c}, {rest}, {c};"));
    k.line(format!("mul.lo.u32 {base}, {p}, {in_plane};"));
    k.line(format!("add.u32 {column_entry}, {rows}, {c};"));
    // the row's entry and the column's: four words each, sixteen bytes
    let entry = |k: &mut KernelBuilder, at: Reg| -> [Reg; 4] {
        let address = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {address}, {at}, 16, {taps};"));
        let words = [r32(k), r32(k), r32(k), r32(k)];
        k.line(format!(
            "ld.global.v4.u32 {{{}, {}, {}, {}}}, [{address}];",
            words[0], words[1], words[2], words[3]
        ));
        words
    };
    let [y0, y1, wy0, wy1] = entry(&mut k, r);
    let [x0, x1, wx0, wx1] = entry(&mut k, column_entry);
    let weight = |k: &mut KernelBuilder, bits: Reg| -> Reg {
        let w = f32r(k);
        k.line(format!("mov.b32 {w}, {bits};"));
        w
    };
    let (wy0, wy1, wx0, wx1) = (
        weight(&mut k, wy0),
        weight(&mut k, wy1),
        weight(&mut k, wx0),
        weight(&mut k, wx1),
    );
    let read = |k: &mut KernelBuilder, row: Reg, column: Reg| -> Reg {
        let (at, v) = (r32(k), f32r(k));
        k.line(format!("add.u32 {at}, {base}, {row};"));
        k.line(format!("add.u32 {at}, {at}, {column};"));
        let address = stored_address(k, src, at, width_of(widths, 0));
        emit_load(k, "", v, &address.to_string(), width_of(widths, 0));
        v
    };
    let (a00, a01, a10, a11) = (
        read(&mut k, y0, x0),
        read(&mut k, y0, x1),
        read(&mut k, y1, x0),
        read(&mut k, y1, x1),
    );
    // a row of the plane: the first tap's product the left operand of the sum
    let pair = |k: &mut KernelBuilder, a: Reg, wa: Reg, b: Reg, wb: Reg| -> Reg {
        let (pa, pb, sum) = (f32r(k), f32r(k), f32r(k));
        k.line(format!("mul.rn.f32 {pa}, {a}, {wa};"));
        k.line(format!("mul.rn.f32 {pb}, {b}, {wb};"));
        k.line(format!("add.rn.f32 {sum}, {pa}, {pb};"));
        sum
    };
    let upper = pair(&mut k, a00, wx0, a01, wx1);
    let lower = pair(&mut k, a10, wx0, a11, wx1);
    let y = pair(&mut k, upper, wy0, lower, wy1);
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// The words of [`resize_linear_f32`] over `x` (`[N, C, H, W]`) into a result of `rows` by `columns` planes: `rows columns in_plane
/// total`.
///
/// # Errors
/// A rank other than four, a zero extent, or a count of the input or of the result at or past [`ELEMENT_LIMIT`].
pub fn resize_linear_words(
    x: &[u64],
    rows: u64,
    columns: u64,
) -> Result<[u32; 4], GraphKernelError> {
    let &[n, c, h, w] = x else {
        return Err(GraphKernelError::Shape);
    };
    let count = |extents: &[u64]| -> Result<u32, GraphKernelError> {
        extents
            .iter()
            .try_fold(1_u64, |a, &e| a.checked_mul(e))
            .filter(|t| *t != 0 && *t < ELEMENT_LIMIT)
            .and_then(|t| u32::try_from(t).ok())
            .ok_or(GraphKernelError::Extent)
    };
    // the input's whole count bounds every offset the kernel forms (a plane's base and its taps)
    count(&[n, c, h, w])?;
    Ok([
        count(&[rows])?,
        count(&[columns])?,
        count(&[h, w])?,
        count(&[n, c, rows, columns])?,
    ])
}

/// The four tables of a Transpose-1: output axis `a` runs input axis `perm[a]`.
///
/// # Errors
/// A rank past four or a `perm` that is not a permutation of the axes.
pub fn transpose_tables(
    in_dims: &[u64],
    perm: &[usize],
) -> Result<([Vec<u32>; 4], Vec<u64>), GraphKernelError> {
    let rank = in_dims.len();
    let mut seen = [false; 4];
    if perm.len() != rank
        || perm
            .iter()
            .any(|&p| p >= rank || std::mem::replace(&mut seen[p], true))
    {
        return Err(GraphKernelError::Shape);
    }
    let i4 = pad4(in_dims)?;
    let strides = strides4(&i4);
    let lead = 4 - rank;
    let out_dims: Vec<u64> = perm.iter().map(|&p| in_dims[p]).collect();
    let mut tables: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        tables[axis] = if axis < lead {
            vec![0]
        } else {
            let source = lead + perm[axis - lead];
            checked_table((0..out_dims[axis - lead]).map(|i| i * strides[source]))?
        };
    }
    Ok((tables, out_dims))
}

/// The four tables of one Add operand of shape `in_dims` broadcast to `out_dims` (multidirectional: right-aligned, an
/// extent of one repeats).
///
/// # Errors
/// A rank past four, or shapes that do not broadcast.
pub fn broadcast_tables(
    in_dims: &[u64],
    out_dims: &[u64],
) -> Result<[Vec<u32>; 4], GraphKernelError> {
    if in_dims.len() > out_dims.len() {
        return Err(GraphKernelError::Shape);
    }
    let (o4, i4) = (pad4(out_dims)?, pad4(in_dims)?);
    let strides = strides4(&i4);
    let mut tables: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        let real = axis >= 4 - in_dims.len();
        tables[axis] = if i4[axis] == o4[axis] && real {
            checked_table((0..o4[axis]).map(|i| i * strides[axis]))?
        } else if i4[axis] == 1 {
            vec![0; usize::try_from(o4[axis]).map_err(|_| GraphKernelError::Extent)?]
        } else {
            return Err(GraphKernelError::Shape);
        };
    }
    Ok(tables)
}

/// The four tables of a Tile-13: output axis `a` reads input element `i mod in_dims[a]`. Both shapes have the same rank.
///
/// # Errors
/// A rank past four, or shapes of different ranks.
pub fn tile_tables(in_dims: &[u64], out_dims: &[u64]) -> Result<[Vec<u32>; 4], GraphKernelError> {
    if in_dims.len() != out_dims.len() {
        return Err(GraphKernelError::Shape);
    }
    let (i4, o4) = (pad4(in_dims)?, pad4(out_dims)?);
    let strides = strides4(&i4);
    let mut tables: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        tables[axis] = checked_table((0..o4[axis]).map(|i| (i % i4[axis]) * strides[axis]))?;
    }
    Ok(tables)
}

/// The four tables of a Pad-19 in `edge` mode: output axis `a` reads input element `clamp(i - before[a], 0, in_dims[a] - 1)`.
///
/// # Errors
/// A rank past four, or `before` that is not one per axis.
pub fn pad_edge_tables(
    in_dims: &[u64],
    before: &[u64],
    out_dims: &[u64],
) -> Result<[Vec<u32>; 4], GraphKernelError> {
    if in_dims.len() != out_dims.len() || before.len() != in_dims.len() {
        return Err(GraphKernelError::Shape);
    }
    let (i4, o4) = (pad4(in_dims)?, pad4(out_dims)?);
    let strides = strides4(&i4);
    let lead = 4 - in_dims.len();
    let mut tables: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        let shift = if axis < lead { 0 } else { before[axis - lead] };
        let limit = i4[axis] - 1;
        tables[axis] = checked_table((0..o4[axis]).map(|i| {
            let relative = i.saturating_sub(shift).min(limit);
            relative * strides[axis]
        }))?;
    }
    Ok(tables)
}

/// The offset tables and the mask tables of a constant Pad.
pub type PadTables = ([Vec<u32>; 4], [Vec<u32>; 4]);

/// The eight tables of a Pad-19 in `constant` mode: the four of [`pad_edge_tables`]-shaped source offsets (an output position outside the
/// window reads offset zero) and the four masks (one inside the window, zero outside). The kernel stores the constant where any mask is zero.
///
/// # Errors
/// As [`pad_edge_tables`].
pub fn pad_constant_tables(
    in_dims: &[u64],
    before: &[u64],
    out_dims: &[u64],
) -> Result<PadTables, GraphKernelError> {
    if in_dims.len() != out_dims.len() || before.len() != in_dims.len() {
        return Err(GraphKernelError::Shape);
    }
    let (i4, o4) = (pad4(in_dims)?, pad4(out_dims)?);
    let strides = strides4(&i4);
    let lead = 4 - in_dims.len();
    let mut offsets: [Vec<u32>; 4] = Default::default();
    let mut masks: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        let shift = if axis < lead { 0 } else { before[axis - lead] };
        let inside = |i: u64| i >= shift && i - shift < i4[axis];
        offsets[axis] = checked_table((0..o4[axis]).map(|i| {
            if inside(i) {
                (i - shift) * strides[axis]
            } else {
                0
            }
        }))?;
        masks[axis] = (0..o4[axis]).map(|i| u32::from(inside(i))).collect();
    }
    Ok((offsets, masks))
}

/// The contiguous tables of a Reshape or Identity of `dims`: the gather reads the source in order.
///
/// # Errors
/// A rank past four.
pub fn identity_tables(dims: &[u64]) -> Result<[Vec<u32>; 4], GraphKernelError> {
    broadcast_tables(dims, dims)
}

// ---- the entries of `onnx-graph` version 2 (ADR-0045 amendment of 2026-11-01), not yet registered -------------------

/// Builds `graph_mul_f32`: [`add_f32`]'s parameters and gathers, `out[i] = f32(a[A(i)] * b[B(i)])`, one IEEE binary32
/// product rounded once (no fused add, no `.ftz`: denormals are kept).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn mul_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_f32(target, "graph_mul_f32", "mul.rn.f32", widths)
}

/// The hard sigmoid of the value in `v`, in place, with `alpha` and `beta` in registers: the oracle's `max(0, min(1, (alpha * x) + beta))`, the
/// product rounded, then the sum rounded (never fused), then the two clamps. **The one definition**, shared by [`hardsigmoid_f32`] and a fused
/// chain's [`ChainOp::HardSigmoid`] step, so the two cannot differ in a bit.
fn emit_hardsigmoid_f32(k: &mut KernelBuilder, v: Reg, a: Reg, b: Reg) {
    k.line(format!("mul.rn.f32 {v}, {a}, {v};"));
    k.line(format!("add.rn.f32 {v}, {v}, {b};"));
    // the oracle's `if v > 1 || NaN { 1 } else { v }`, then `if t > 0 { t } else { +0 }`: written with `gtu` and `gt` so a
    // NaN and a signed zero take the same road on both
    let (above, positive, unordered) = (pred(k), pred(k), pred(k));
    k.line(format!("testp.notanumber.f32 {unordered}, {v};"));
    k.line(format!("selp.f32 {v}, 0f3F800000, {v}, {unordered};"));
    k.line(format!("setp.gt.f32 {above}, {v}, 0f3F800000;"));
    k.line(format!("selp.f32 {v}, 0f3F800000, {v}, {above};"));
    k.line(format!("setp.gt.f32 {positive}, {v}, 0f00000000;"));
    k.line(format!("selp.f32 {v}, {v}, 0f00000000, {positive};"));
}

/// Builds `graph_hardsigmoid_f32` (version 3): pointers `x out`, words `alpha`, `beta` (f32 bits) and `total`. The oracle's
/// `max(0, min(1, (alpha * x) + beta))`: the product rounded, then the sum rounded (never fused), then the two clamps (`testp`/`gt`, a `NaN`
/// reads as above one).
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn hardsigmoid_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_hardsigmoid_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["alpha", "beta", "total"],
    )?;
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (alpha, beta, total) = (
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (a, b, v) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.b32 {a}, {alpha};"));
    k.line(format!("mov.b32 {b}, {beta};"));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    emit_hardsigmoid_f32(&mut k, v, a, b);
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_batchnorm_f32` (version 3, the inference form): pointers `x scale bias mean var out`, words `plane` (the
/// elements after the channel axis), `channels`, `epsilon` (f32 bits) and `total`. Per element of channel `c`, each operation
/// rounded as the oracle's: `d = x - mean[c]`, `t = sqrt(var[c] + epsilon)`, `q = d / t`, `y = q * scale[c] + bias[c]`
/// (`sqrt.rn` and `div.rn` are the IEEE operations).
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn batchnorm_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_batchnorm_f32", widths, 2)?,
        target,
        &["x", "scale", "bias", "mean", "var", "out"],
        &["plane", "channels", "epsilon", "total"],
    )?;
    let (x, scale, bias, mean, var, out) = (
        k.ld_param("x")?,
        k.ld_param("scale")?,
        k.ld_param("bias")?,
        k.ld_param("mean")?,
        k.ld_param("var")?,
        k.ld_param("out")?,
    );
    let (plane, channels, epsilon, total) = (
        k.ld_param("plane")?,
        k.ld_param("channels")?,
        k.ld_param("epsilon")?,
        k.ld_param("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (c, t) = (r32(&mut k), r32(&mut k));
    k.line(format!("div.u32 {t}, {idx}, {plane};"));
    k.line(format!("rem.u32 {c}, {t}, {channels};"));
    let (v, d, q, e, s, b) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mov.b32 {e}, {epsilon};"));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    let mp = element_address(&mut k, mean, c);
    k.line(format!("ld.global.f32 {d}, [{mp}];"));
    k.line(format!("sub.rn.f32 {d}, {v}, {d};"));
    let vp = element_address(&mut k, var, c);
    k.line(format!("ld.global.f32 {q}, [{vp}];"));
    k.line(format!("add.rn.f32 {q}, {q}, {e};"));
    k.line(format!("sqrt.rn.f32 {q}, {q};"));
    k.line(format!("div.rn.f32 {q}, {d}, {q};"));
    let sp = element_address(&mut k, scale, c);
    k.line(format!("ld.global.f32 {s}, [{sp}];"));
    k.line(format!("mul.rn.f32 {q}, {q}, {s};"));
    let bp = element_address(&mut k, bias, c);
    k.line(format!("ld.global.f32 {b}, [{bp}];"));
    k.line(format!("add.rn.f32 {q}, {q}, {b};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), q, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Threads of the block that owns one plane of [`globalavgpool_f32`]: a constant of the kernel on every target, never a function of the plane count, batch or seats.
pub const GLOBALAVGPOOL_THREADS: u32 = 256;

/// Builds `graph_globalavgpool_f32` (version 4): pointers `x out`, words `plane` (`H * W`) and `total` (`N * C`). **A block of
/// [`GLOBALAVGPOOL_THREADS`] threads owns one `(n, c)` plane** and the sum has one fixed order that depends on `plane` alone: thread `t`
/// adds the elements `t`, `t + 256`, `t + 512`, ... in ascending order from `+0.0`, each addition rounded; each warp then folds its 32 partials
/// with the butterfly `p[l] = p[l] + p[l ^ d]` for `d` = 16, 8, 4, 2, 1 and takes lane 0's value; thread 0 adds the eight warp sums in
/// ascending warp order, then one `div.rn` by `plane` as f32. Pointer `out` gets one value a plane. Launch `256 * total` threads, grid `total`,
/// 32 bytes of static shared memory (the eight warp sums).
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn globalavgpool_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_globalavgpool_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["plane", "total"],
    )?;
    k.shared(4 * GLOBALAVGPOOL_THREADS / 32, 0);
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let plane = k.ld_param("plane")?;
    let (owner, tid, i, lane, warp) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (acc, v, divisor) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let (row, a, sa) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (done, leader) = (pred(&mut k), pred(&mut k));
    k.line(format!("mov.u32 {owner}, %ctaid.x;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mul.wide.u32 {row}, {owner}, {plane};"));
    k.line(format!(
        "shl.b64 {row}, {row}, {};",
        width_of(widths, 0).bytes().trailing_zeros()
    ));
    k.line(format!("add.u64 {row}, {row}, {x};"));
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("GPL")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {plane};"));
    k.line(format!("@{done} bra GPLEND;"));
    emit_stored_address(&mut k, a, row, i, width_of(widths, 0));
    emit_load(&mut k, "", v, &a.to_string(), width_of(widths, 0));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u32 {i}, {i}, {GLOBALAVGPOOL_THREADS};"));
    k.line("bra GPL;");
    k.label("GPLEND")?;
    for d in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {v}, {acc}, {d}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    }
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.line(format!("setp.ne.u32 {leader}, {lane}, 0;"));
    k.line(format!("@{leader} bra GPSKIP;"));
    k.line(format!("mad.wide.u32 {a}, {warp}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {acc};"));
    k.label("GPSKIP")?;
    k.line("bar.sync 0;");
    k.line(format!("setp.ne.u32 {leader}, {tid}, 0;"));
    k.line(format!("@{leader} ret;"));
    k.line(format!("ld.shared.f32 {acc}, [{sa}];"));
    for w in 1..GLOBALAVGPOOL_THREADS / 32 {
        k.line(format!("ld.shared.f32 {v}, [{sa}+{}];", 4 * w));
        k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    }
    k.line(format!("cvt.rn.f32.u32 {divisor}, {plane};"));
    k.line(format!("div.rn.f32 {acc}, {acc}, {divisor};"));
    let op = stored_address(&mut k, out, owner, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), acc, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// The words of [`convtranspose_f32`], in order.
pub const CONVTRANSPOSE_WORDS: [&str; 10] = [
    "channels", "height", "width", "filters", "kernel_h", "kernel_w", "out_h", "out_w", "has_bias",
    "total",
];

/// The channels one turn of [`convtranspose_f32`]'s loop loads before it sums them.
const CONVTRANSPOSE_UNROLL: u32 = 4;

/// Output taps one thread of [`convtranspose_f32`] owns.
pub const CONVTRANSPOSE_TAPS: u32 = 4;

/// The filters a thread of [`convtranspose_f32`] owns in a layer of at least as many filters.
const CONVTRANSPOSE_SET: u32 = 3;

/// The counts of filters a thread [`convtranspose_f32`] is built for; a load builds each ([`convtranspose_per_thread`] names one).
pub const CONVTRANSPOSE_PER_THREAD: [u32; 2] = [1, CONVTRANSPOSE_SET];

/// The filters a thread of [`convtranspose_f32`] owns in a layer of `filters` filters: three from three filters, else one. **The count moves no
/// bit** (every output sums its channels in order from `+0.0` whichever thread owns it), so it may follow anything. Measured on a 3090
/// (`--example convtranspose_rows`, diagnostic, 2026-12-01): PP-OCR v5 detection's 24 to 24 filters from 240 to 480 a side 118 us under the
/// kernel of one filter a thread it replaces, 91 us at one filter, 71 at two, 65 at three, 71 at four, 86 at six; its 24 to 1 filter from 480 to
/// 960 a side 36 us under every count of one to three (`sm86-convtranspose-filter-sets-20261201.md`).
#[must_use]
pub fn convtranspose_per_thread(filters: u64) -> u32 {
    if filters >= u64::from(CONVTRANSPOSE_SET) {
        CONVTRANSPOSE_SET
    } else {
        1
    }
}

/// The threads a launch of [`convtranspose_f32`] built for `per_thread` filters a thread needs for a ConvTranspose of `total` outputs of `filters`
/// filters with a `kernel_h * kernel_w` window: a thread for each input position and image, each `per_thread` filters and each
/// [`CONVTRANSPOSE_TAPS`] taps of the window.
#[must_use]
pub fn convtranspose_threads(total: u64, filters: u64, taps: u64, per_thread: u32) -> u64 {
    let positions =
        (total / (taps.max(1) * filters.max(1))) * taps.div_ceil(u64::from(CONVTRANSPOSE_TAPS));
    positions.next_multiple_of(u64::from(GRAPH_KERNEL_BLOCK))
        * filters.div_ceil(u64::from(per_thread.max(1)))
}

/// The registers [`convtranspose_f32`] sums one channel with: each tap of each filter of a thread's set gains `x * w` of the channel.
struct ConvTransposeChannel<'a> {
    w: Reg,
    taps: Reg,
    aligned: Reg,
    acc: &'a [Reg],
    loads: &'a [Reg],
    present: &'a [(Reg, Reg)],
    quad_w: &'a [Reg],
    wv: Reg,
    wtap: Reg,
}

impl ConvTransposeChannel<'_> {
    /// One channel of input `xv` whose first weight is at `wi`: four taps in one load where the window and the weights allow it, else a load a
    /// tap. Either way each accumulator gains `acc + f32(x * w)`. `tag` makes the labels unique.
    fn emit(&self, k: &mut KernelBuilder, xv: Reg, wi: Reg, tag: &str) -> Result<(), EmitError> {
        let (w, taps, wv, wtap) = (self.w, self.taps, self.wv, self.wtap);
        k.line(format!("@{} bra LQ{tag};", self.aligned));
        for (slot, a) in self.acc.iter().enumerate() {
            // the filters of the set lie `taps` apart in w, their taps one apart
            let (f, j) = (
                slot as u32 / CONVTRANSPOSE_TAPS,
                slot as u32 % CONVTRANSPOSE_TAPS,
            );
            k.line(format!("mad.lo.u32 {wtap}, {taps}, {f}, {wi};"));
            k.line(format!("add.u32 {wtap}, {wtap}, {j};"));
            let wp = element_address(k, w, wtap);
            k.line(format!("mov.f32 {wv}, 0f00000000;"));
            k.line(format!("@{} ld.global.f32 {wv}, [{wp}];", self.loads[slot]));
            k.line(format!("mul.rn.f32 {wv}, {xv}, {wv};"));
            k.line(format!("add.rn.f32 {a}, {a}, {wv};"));
        }
        k.line(format!("bra LQEND{tag};"));
        k.label(&format!("LQ{tag}"))?;
        let q = self.quad_w;
        // a window of four taps: the filters of the set lie 16 bytes apart; a filter past the layer loads nothing and its sums are never stored
        let wp = element_address(k, w, wi);
        for (f, (_, has)) in self.present.iter().enumerate() {
            k.line(format!(
                "@{has} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{wp}+{}];",
                q[0],
                q[1],
                q[2],
                q[3],
                f * 16
            ));
            for (j, v) in q.iter().enumerate() {
                let a = self.acc[f * CONVTRANSPOSE_TAPS as usize + j];
                k.line(format!("mul.rn.f32 {wv}, {xv}, {v};"));
                k.line(format!("add.rn.f32 {a}, {a}, {wv};"));
            }
        }
        k.label(&format!("LQEND{tag}"))?;
        Ok(())
    }
}

/// Builds `graph_convtranspose_{per_thread}_f32` (version 4, kernel equal to stride, one group, no padding): pointers `x w bias out`, words
/// [`CONVTRANSPOSE_WORDS`]. **A thread owns one input position `(n, ih, iw)`, `per_thread` filters from `m` and up to [`CONVTRANSPOSE_TAPS`] taps
/// of the window**: each of its outputs `(n, m, ih * kh + th, iw * kw + tw)` is the sum over the input channels ascending of
/// `x[n, c, ih, iw] * w[c, m, th, tw]` as `acc + f32(x * w)` from `+0.0`, then the bias, the bits of the thread-per-output kernel it replaces,
/// whatever `per_thread`. The input value is loaded once for all its filters and taps, [`CONVTRANSPOSE_UNROLL`] channels' inputs at a time.
/// **The sets of filters of one block of positions are neighbouring blocks**, so the input they share is read from memory once. A window of
/// four taps over weights on 16 bytes loads a filter's taps of a channel in one load; a window two wide whose taps come four at a time over an
/// output on 8 bytes stores each window row's pair in one store (a weight or an output off that alignment, as a port of a graph may be, takes
/// a load or a store a tap). Launch [`convtranspose_threads`] threads. With a `tail` the kernel also runs that chain on each result before the store (see [`ConvTail`]); its
/// pointers `tin{k}` follow `out`. `widths` as [`conv_f32`]'s; a `binary16` output stores a tap at a time (no paired store).
///
/// # Errors
/// A builder error, or more widths than activation operands.
#[allow(clippy::too_many_lines)]
pub fn convtranspose_f32(
    target: Target,
    per_thread: u32,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let per_thread = per_thread.max(1);
    let plain = format!("graph_convtranspose_{per_thread}_f32");
    let name = stored_name(
        tail.map_or(plain.as_str(), |tail| tail.name.as_str()),
        widths,
        conv_operands(tail),
    )?;
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let mut pointers = vec![
        "x".to_owned(),
        "w".to_owned(),
        "bias".to_owned(),
        "out".to_owned(),
    ];
    if let Some(tail) = tail {
        for (which, class) in tail.inputs.iter().enumerate() {
            if *class != TailInput::Conv {
                pointers.push(format!("tin{which}"));
            }
        }
    }
    let pointer_refs: Vec<&str> = pointers.iter().map(String::as_str).collect();
    let mut k = setup(&name, target, &pointer_refs, &CONVTRANSPOSE_WORDS)?;
    let (x, w, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let mut word = |name: &str| k.ld_param(name);
    let (channels, height, width, filters, kh, kw, ho, wo, has_bias) = (
        word("channels")?,
        word("height")?,
        word("width")?,
        word("filters")?,
        word("kernel_h")?,
        word("kernel_w")?,
        word("out_h")?,
        word("out_w")?,
        word("has_bias")?,
    );
    let total = word("total")?;
    let (taps, groups, sets, limit) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {taps}, {kh}, {kw};"));
    k.line(format!(
        "add.u32 {groups}, {taps}, {};",
        CONVTRANSPOSE_TAPS - 1
    ));
    k.line(format!("div.u32 {groups}, {groups}, {CONVTRANSPOSE_TAPS};"));
    k.line(format!("add.u32 {sets}, {filters}, {};", per_thread - 1));
    k.line(format!("div.u32 {sets}, {sets}, {per_thread};"));
    // the positions (image, tap group, input row and column), a block's worth after a block's worth: the sets of filters of one block of positions
    // are neighbouring blocks, so the input they share is read from memory once
    let positions = r32(&mut k);
    k.line(format!("div.u32 {positions}, {total}, {taps};"));
    k.line(format!("div.u32 {positions}, {positions}, {filters};"));
    k.line(format!("mul.lo.u32 {positions}, {positions}, {groups};"));
    k.line(format!(
        "add.u32 {limit}, {positions}, {};",
        GRAPH_KERNEL_BLOCK - 1
    ));
    k.line(format!("div.u32 {limit}, {limit}, {GRAPH_KERNEL_BLOCK};"));
    k.line(format!(
        "mul.lo.u32 {limit}, {limit}, {GRAPH_KERNEL_BLOCK};"
    ));
    k.line(format!("mul.lo.u32 {limit}, {limit}, {sets};"));
    let slot = thread_index(&mut k, limit);
    let (iw, ih, g, m, n, t) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (idx, blocks, past) = (r32(&mut k), r32(&mut k), pred(&mut k));
    k.line(format!("div.u32 {blocks}, {slot}, {GRAPH_KERNEL_BLOCK};"));
    k.line(format!("rem.u32 {m}, {blocks}, {sets};"));
    k.line(format!("mul.lo.u32 {m}, {m}, {per_thread};"));
    k.line(format!("div.u32 {blocks}, {blocks}, {sets};"));
    k.line(format!("rem.u32 {idx}, {slot}, {GRAPH_KERNEL_BLOCK};"));
    k.line(format!(
        "mad.lo.u32 {idx}, {blocks}, {GRAPH_KERNEL_BLOCK}, {idx};"
    ));
    k.line(format!("setp.ge.u32 {past}, {idx}, {positions};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("rem.u32 {iw}, {idx}, {width};"));
    k.line(format!("div.u32 {t}, {idx}, {width};"));
    k.line(format!("rem.u32 {ih}, {t}, {height};"));
    k.line(format!("div.u32 {t}, {t}, {height};"));
    k.line(format!("rem.u32 {g}, {t}, {groups};"));
    k.line(format!("div.u32 {n}, {t}, {groups};"));
    // x index of channel 0: (n * C * H + ih) * W + iw, stepping by H * W per channel; w index of the first tap: (m * taps + 4 g), stepping by M * taps
    let (xi, xstep, wi, wstep, c, done, tap0) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
        r32(&mut k),
    );
    k.line(format!("mul.lo.u32 {xstep}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {xi}, {n}, {channels};"));
    k.line(format!("mul.lo.u32 {xi}, {xi}, {xstep};"));
    k.line(format!("mad.lo.u32 {xi}, {ih}, {width}, {xi};"));
    k.line(format!("add.u32 {xi}, {xi}, {iw};"));
    k.line(format!("mul.lo.u32 {wstep}, {filters}, {taps};"));
    k.line(format!("mul.lo.u32 {tap0}, {g}, {CONVTRANSPOSE_TAPS};"));
    k.line(format!("mad.lo.u32 {wi}, {m}, {taps}, {tap0};"));
    // each tap's window position and whether the window has it
    let mut valid = Vec::new();
    let mut tap_h = Vec::new();
    let mut tap_w = Vec::new();
    for j in 0..CONVTRANSPOSE_TAPS {
        let (tap, ok, th, tw) = (r32(&mut k), pred(&mut k), r32(&mut k), r32(&mut k));
        k.line(format!("add.u32 {tap}, {tap0}, {j};"));
        k.line(format!("setp.lt.u32 {ok}, {tap}, {taps};"));
        k.line(format!("div.u32 {th}, {tap}, {kw};"));
        k.line(format!("mul.lo.u32 {tw}, {th}, {kw};"));
        k.line(format!("sub.u32 {tw}, {tap}, {tw};"));
        valid.push(ok);
        tap_h.push(th);
        tap_w.push(tw);
    }
    // each filter of the set and whether the layer has it
    let mut present = Vec::new();
    for f in 0..per_thread {
        let (mf, ok) = (r32(&mut k), pred(&mut k));
        k.line(format!("add.u32 {mf}, {m}, {f};"));
        k.line(format!("setp.lt.u32 {ok}, {mf}, {filters};"));
        present.push((mf, ok));
    }
    // a load of each tap of each filter of the set: the tap is in the window and the filter in the layer
    let mut loads = Vec::new();
    for (_, has) in &present {
        for ok in &valid {
            let both = pred(&mut k);
            k.line(format!("and.pred {both}, {ok}, {has};"));
            loads.push(both);
        }
    }
    let acc: Vec<Reg> = (0..per_thread * CONVTRANSPOSE_TAPS)
        .map(|_| f32r(&mut k))
        .collect();
    let (xv, wv) = (f32r(&mut k), f32r(&mut k));
    for a in &acc {
        k.line(format!("mov.f32 {a}, 0f00000000;"));
    }
    // a window of four taps over weights on 16 bytes reads a filter's four taps of a channel in one load (the same products, summed in the same
    // order); a window of a multiple of four taps fills every tap of its groups
    let (quad, low, aligned, four) = (pred(&mut k), r32(&mut k), pred(&mut k), pred(&mut k));
    let low64 = k.reg(RegClass::B64);
    k.line(format!("and.b32 {low}, {taps}, 3;"));
    k.line(format!("setp.eq.u32 {quad}, {low}, 0;"));
    k.line(format!("setp.eq.u32 {four}, {taps}, 4;"));
    k.line(format!("and.b64 {low64}, {w}, 15;"));
    k.line(format!("setp.eq.u64 {aligned}, {low64}, 0;"));
    k.line(format!("and.pred {aligned}, {aligned}, {four};"));
    let quad_w: Vec<Reg> = (0..CONVTRANSPOSE_TAPS).map(|_| f32r(&mut k)).collect();
    let wtap = r32(&mut k);
    let channel = ConvTransposeChannel {
        w,
        taps,
        aligned,
        acc: &acc,
        loads: &loads,
        present: &present,
        quad_w: &quad_w,
        wv,
        wtap,
    };
    // [`CONVTRANSPOSE_UNROLL`] channels a turn: their inputs are loaded first, then summed in the channels' order; the channels past the last
    // whole turn one at a time
    let mut xs = vec![xv];
    let mut wis = vec![wi];
    for _ in 1..CONVTRANSPOSE_UNROLL {
        xs.push(f32r(&mut k));
        wis.push(r32(&mut k));
    }
    let xa = r32(&mut k);
    let (turn_end, wstep_turn, xstep_turn) = (r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!(
        "mul.lo.u32 {wstep_turn}, {wstep}, {CONVTRANSPOSE_UNROLL};"
    ));
    k.line(format!(
        "mul.lo.u32 {xstep_turn}, {xstep}, {CONVTRANSPOSE_UNROLL};"
    ));
    k.line(format!("mov.u32 {c}, 0;"));
    k.label("LCT")?;
    k.line(format!("add.u32 {turn_end}, {c}, {CONVTRANSPOSE_UNROLL};"));
    k.line(format!("setp.gt.u32 {done}, {turn_end}, {channels};"));
    k.line(format!("@{done} bra LC;"));
    k.line(format!("mov.u32 {xa}, {xi};"));
    for (u, xu) in xs.iter().enumerate() {
        if u > 0 {
            k.line(format!("add.u32 {xa}, {xa}, {xstep};"));
            k.line(format!("add.u32 {}, {}, {wstep};", wis[u], wis[u - 1]));
        }
        let xp = stored_address(&mut k, x, xa, x_width);
        emit_load(&mut k, "", *xu, &xp.to_string(), x_width);
    }
    for (u, (xu, wu)) in xs.iter().zip(&wis).enumerate() {
        channel.emit(&mut k, *xu, *wu, &format!("U{u}"))?;
    }
    k.line(format!("add.u32 {xi}, {xi}, {xstep_turn};"));
    k.line(format!("add.u32 {wi}, {wi}, {wstep_turn};"));
    k.line(format!("mov.u32 {c}, {turn_end};"));
    k.line("bra LCT;");
    k.label("LC")?;
    k.line(format!("setp.ge.u32 {done}, {c}, {channels};"));
    k.line(format!("@{done} bra LCEND;"));
    let xp = stored_address(&mut k, x, xi, x_width);
    emit_load(&mut k, "", xv, &xp.to_string(), x_width);
    channel.emit(&mut k, xv, wi, "U")?;
    k.line(format!("add.u32 {xi}, {xi}, {xstep};"));
    k.line(format!("add.u32 {wi}, {wi}, {wstep};"));
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line("bra LC;");
    k.label("LCEND")?;
    let (has_bias_p, bv) = (pred(&mut k), f32r(&mut k));
    k.line(format!("setp.ne.u32 {has_bias_p}, {has_bias}, 0;"));
    // a window two wide whose taps come four at a time stores each row's two outputs, side by side, in one store where the output lies on 8 bytes
    let (pair, two) = (pred(&mut k), pred(&mut k));
    k.line(format!("setp.eq.u32 {two}, {kw}, 2;"));
    k.line(format!("and.b64 {low64}, {out}, 7;"));
    k.line(format!("setp.eq.u64 {pair}, {low64}, 0;"));
    k.line(format!("and.pred {pair}, {pair}, {two};"));
    k.line(format!("and.pred {pair}, {pair}, {quad};"));
    let (oh, ow) = (r32(&mut k), r32(&mut k));
    let at: Vec<Reg> = (0..CONVTRANSPOSE_TAPS).map(|_| r32(&mut k)).collect();
    let plane_base = r32(&mut k);
    for (f, (mf, has)) in present.iter().enumerate() {
        let skip_filter = format!("NF{f}");
        k.line(format!("@!{has} bra {skip_filter};"));
        k.line(format!("mov.f32 {bv}, 0f00000000;"));
        let bp = element_address(&mut k, bias, *mf);
        k.line(format!("@{has_bias_p} ld.global.f32 {bv}, [{bp}];"));
        k.line(format!("mad.lo.u32 {plane_base}, {n}, {filters}, {mf};"));
        let mut results = Vec::new();
        for j in 0..CONVTRANSPOSE_TAPS as usize {
            let a = acc[f * CONVTRANSPOSE_TAPS as usize + j];
            let oi = at[j];
            let skip = format!("NT{f}_{j}");
            k.line(format!("@!{} bra {skip};", valid[j]));
            k.line(format!("@{has_bias_p} add.rn.f32 {a}, {a}, {bv};"));
            k.line(format!("mad.lo.u32 {oh}, {ih}, {kh}, {};", tap_h[j]));
            k.line(format!("mad.lo.u32 {ow}, {iw}, {kw}, {};", tap_w[j]));
            k.line(format!("mad.lo.u32 {oi}, {plane_base}, {ho}, {oh};"));
            k.line(format!("mad.lo.u32 {oi}, {oi}, {wo}, {ow};"));
            let result = if let Some(tail) = tail {
                emit_thread_tail(
                    &mut k,
                    tail,
                    (a, oi, *mf),
                    (&format!("t{f}_{j}_"), None),
                    tail_inputs(widths, 2),
                )?
            } else {
                a
            };
            k.label(&skip)?;
            results.push(result);
        }
        let paired = format!("NP{f}");
        if out_width == Stored::F32 {
            k.line(format!("@{pair} bra {paired};"));
        }
        for j in 0..CONVTRANSPOSE_TAPS as usize {
            let op = stored_address(&mut k, out, at[j], out_width);
            emit_store(
                &mut k,
                &format!("@{} ", valid[j]),
                &op.to_string(),
                results[j],
                out_width,
            );
        }
        if out_width == Stored::F32 {
            k.line(format!("bra {skip_filter};"));
            k.label(&paired)?;
            for j in [0, 2] {
                let op = element_address(&mut k, out, at[j]);
                k.line(format!(
                    "st.global.v2.f32 [{op}], {{{}, {}}};",
                    results[j],
                    results[j + 1]
                ));
            }
        }
        k.label(&skip_filter)?;
    }
    k.line("ret;");
    k.finish()
}

fn f64r(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F64)
}

/// Builds `graph_sub_f32` (version 4): [`add_f32`]'s parameters with the rounded difference.
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn sub_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_f32(target, "graph_sub_f32", "sub.rn.f32", widths)
}

/// Builds `graph_div_f32` (version 4): [`add_f32`]'s parameters with the IEEE quotient (`div.rn`).
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn div_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_f32(target, "graph_div_f32", "div.rn.f32", widths)
}

/// Builds `graph_unary_f32` kernels of version 4: pointers `x out`, word `total`; `body` writes `y` from `v`.
fn unary_f32(
    target: Target,
    name: &str,
    body: impl Fn(&mut KernelBuilder, Reg, Reg),
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 2)?,
        target,
        &["x", "out"],
        &["total"],
    )?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (v, y) = (f32r(&mut k), f32r(&mut k));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    body(&mut k, v, y);
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_sqrt_f32` (version 4): `sqrt.rn`.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn sqrt_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32(
        target,
        "graph_sqrt_f32",
        |k, v, y| {
            k.line(format!("sqrt.rn.f32 {y}, {v};"));
        },
        widths,
    )
}

/// Builds `graph_square_f32` (version 4): Pow with the admitted exponent 2.0 is `x * x`, rounded.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn square_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32(
        target,
        "graph_square_f32",
        |k, v, y| {
            k.line(format!("mul.rn.f32 {y}, {v}, {v};"));
        },
        widths,
    )
}

/// Builds `graph_reducemean_f32` (version 4): pointers `x out`, words `n` (the last extent) and `total` (rows). A thread
/// owns a row: the elements added in ascending order from `+0.0`, then one `div.rn` by `n` as f32.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn reducemean_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    reduce_last_f32(target, "graph_reducemean_f32", true, widths)
}

/// Builds `graph_reducesum_f32` (version 7): [`reducemean_f32`] without its division, the row summed in ascending order from `+0.0`.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn reducesum_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    reduce_last_f32(target, "graph_reducesum_f32", false, widths)
}

fn reduce_last_f32(
    target: Target,
    name: &str,
    divide: bool,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 2)?,
        target,
        &["x", "out"],
        &["n", "total"],
    )?;
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (n, total) = (k.ld_param("n")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (i, at, done) = (r32(&mut k), r32(&mut k), pred(&mut k));
    let (acc, v, divisor) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mul.lo.u32 {at}, {idx}, {n};"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LR")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LREND;"));
    let xp = stored_address(&mut k, x, at, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u32 {at}, {at}, 1;"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LR;");
    k.label("LREND")?;
    if divide {
        k.line(format!("cvt.rn.f32.u32 {divisor}, {n};"));
        k.line(format!("div.rn.f32 {acc}, {acc}, {divisor};"));
    }
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), acc, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_layernorm_f32` (version 7): pointers `x scale bias out`, words `n`, `total` (rows), `epsilon` (f32 bits) and `has_bias`. One thread a
/// row: `mean = sum / n`, `d = x - mean`, `var = (sum of d * d) / n`, `root = sqrt(var + epsilon)`, `y = ((x - mean) / root) * scale (+ bias)`, each sum
/// ascending from `+0.0` and every operation `.rn` and separate (never fused), as the oracle's.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn layernorm_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_layernorm_f32", widths, 2)?,
        target,
        &["x", "scale", "bias", "out"],
        &["n", "total", "epsilon", "has_bias"],
    )?;
    let (x, scale, bias, out) = (
        k.ld_param("x")?,
        k.ld_param("scale")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let (n, total, epsilon, has_bias) = (
        k.ld_param("n")?,
        k.ld_param("total")?,
        k.ld_param("epsilon")?,
        k.ld_param("has_bias")?,
    );
    let idx = thread_index(&mut k, total);
    let (i, row, at, done, bias_on) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (acc, v, divisor, mean, d, squares, root, eps, q, s, y, b) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mul.lo.u32 {row}, {idx}, {n};"));
    k.line(format!("cvt.rn.f32.u32 {divisor}, {n};"));
    // the sum and the mean
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LN1")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LN1END;"));
    k.line(format!("add.u32 {at}, {row}, {i};"));
    let xp = stored_address(&mut k, x, at, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LN1;");
    k.label("LN1END")?;
    k.line(format!("div.rn.f32 {mean}, {acc}, {divisor};"));
    // the sum of squares
    k.line(format!("mov.f32 {squares}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LN2")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LN2END;"));
    k.line(format!("add.u32 {at}, {row}, {i};"));
    let xp = stored_address(&mut k, x, at, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("sub.rn.f32 {d}, {v}, {mean};"));
    k.line(format!("mul.rn.f32 {d}, {d}, {d};"));
    k.line(format!("add.rn.f32 {squares}, {squares}, {d};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LN2;");
    k.label("LN2END")?;
    k.line(format!("div.rn.f32 {root}, {squares}, {divisor};"));
    k.line(format!("mov.b32 {eps}, {epsilon};"));
    k.line(format!("add.rn.f32 {root}, {root}, {eps};"));
    k.line(format!("sqrt.rn.f32 {root}, {root};"));
    // the result
    k.line(format!("setp.ne.u32 {bias_on}, {has_bias}, 0;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LN3")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra LN3END;"));
    k.line(format!("add.u32 {at}, {row}, {i};"));
    let xp = stored_address(&mut k, x, at, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("sub.rn.f32 {d}, {v}, {mean};"));
    k.line(format!("div.rn.f32 {q}, {d}, {root};"));
    let sp = element_address(&mut k, scale, i);
    k.line(format!("ld.global.f32 {s}, [{sp}];"));
    k.line(format!("mul.rn.f32 {y}, {q}, {s};"));
    let bp = element_address(&mut k, bias, i);
    k.line(format!("@{bias_on} ld.global.f32 {b}, [{bp}];"));
    k.line(format!("@{bias_on} add.rn.f32 {y}, {y}, {b};"));
    let op = stored_address(&mut k, out, at, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 1));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LN3;");
    k.label("LN3END")?;
    k.line("ret;");
    k.finish()
}

/// `tenta-exp` v1's constants as PTX `f64` literals.
const EXP_INV_LN2: &str = "0d3FF71547652B82FE";
const EXP_LN2_HI: &str = "0d3FE62E42FEE00000";
const EXP_LN2_LO: &str = "0d3DEA39EF35793C76";
const EXP_OVERFLOW: &str = "0d40862E42FEFA39EF";
const EXP_UNDERFLOW: &str = "0dC0874910D52D3052";
const EXP_COEFFICIENTS: [&str; 14] = [
    "0d3FF0000000000000",
    "0d3FF0000000000000",
    "0d3FE0000000000000",
    "0d3FC5555555555555",
    "0d3FA5555555555555",
    "0d3F81111111111111",
    "0d3F56C16C16C16C17",
    "0d3F2A01A01A01A01A",
    "0d3EFA01A01A01A01A",
    "0d3EC71DE3A556C734",
    "0d3E927E4FB7789F5C",
    "0d3E5AE64567F544E4",
    "0d3E21EED8EFF8D898",
    "0d3DE6124613A86D09",
];

/// Emits `tenta-exp` v1 (`tenta_numerics::tenta_exp`): `e = exp(x)` in binary64, every operation a separate IEEE operation
/// (`mul.rn.f64`, `add.rn.f64`, `sub.rn.f64`), the powers of two built from their bits, the same bits as the host's.
/// `x` and `e` are `f64` registers; `label` makes the branch labels unique.
fn emit_tenta_exp(k: &mut KernelBuilder, x: Reg, e: Reg, label: &str) -> Result<(), EmitError> {
    let (y, kf, t, r, p) = (f64r(k), f64r(k), f64r(k), f64r(k), f64r(k));
    let (pw, pw2) = (f64r(k), f64r(k));
    let (ki, bits, kk) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (is_nan, over, under, big, small) = (pred(k), pred(k), pred(k), pred(k), pred(k));
    let done = format!("EXPDONE{label}");
    // NaN returns the input, past the bounds +inf and +0
    k.line(format!("testp.notanumber.f64 {is_nan}, {x};"));
    k.line(format!("mov.f64 {e}, {x};"));
    k.line(format!("@{is_nan} bra {done};"));
    k.line(format!("setp.gt.f64 {over}, {x}, {EXP_OVERFLOW};"));
    k.line(format!("mov.b64 {bits}, 0x7FF0000000000000;"));
    k.line(format!("@{over} mov.b64 {e}, {bits};"));
    k.line(format!("@{over} bra {done};"));
    k.line(format!("setp.lt.f64 {under}, {x}, {EXP_UNDERFLOW};"));
    k.line(format!("mov.f64 {e}, 0d0000000000000000;"));
    k.line(format!("@{under} bra {done};"));
    // k = floor(x * INV_LN2 + 0.5); r = (x - k * LN2_HI) - k * LN2_LO
    k.line(format!("mul.rn.f64 {y}, {x}, {EXP_INV_LN2};"));
    k.line(format!("add.rn.f64 {y}, {y}, 0d3FE0000000000000;"));
    k.line(format!("cvt.rmi.s64.f64 {ki}, {y};"));
    k.line(format!("cvt.rn.f64.s64 {kf}, {ki};"));
    k.line(format!("mul.rn.f64 {t}, {kf}, {EXP_LN2_HI};"));
    k.line(format!("sub.rn.f64 {r}, {x}, {t};"));
    k.line(format!("mul.rn.f64 {t}, {kf}, {EXP_LN2_LO};"));
    k.line(format!("sub.rn.f64 {r}, {r}, {t};"));
    // Horner from c13 down: p = 0; p = p * r + c
    k.line(format!("mov.f64 {p}, 0d0000000000000000;"));
    for c in EXP_COEFFICIENTS.iter().rev() {
        k.line(format!("mul.rn.f64 {p}, {p}, {r};"));
        k.line(format!("add.rn.f64 {p}, {p}, {c};"));
    }
    // the scaling: at most one multiplication rounds
    k.line(format!("setp.gt.s64 {big}, {ki}, 1023;"));
    k.line(format!("setp.lt.s64 {small}, {ki}, -1021;"));
    // pw = 2^(k - 1023) or 2^(k + 1000) or 2^k; the first factor 2^1023, 2^(-1000) or 1
    k.line(format!("@{big} sub.s64 {kk}, {ki}, 1023;"));
    k.line(format!("@{small} add.s64 {kk}, {ki}, 1000;"));
    k.line(format!("mov.s64 {bits}, {ki};"));
    k.line(format!("@{big} mov.s64 {bits}, {kk};"));
    k.line(format!("@{small} mov.s64 {bits}, {kk};"));
    k.line(format!("add.s64 {bits}, {bits}, 1023;"));
    k.line(format!("shl.b64 {bits}, {bits}, 52;"));
    k.line(format!("mov.b64 {pw}, {bits};"));
    k.line(format!("mov.f64 {pw2}, 0d3FF0000000000000;"));
    k.line(format!("@{big} mov.f64 {pw2}, 0d7FE0000000000000;"));
    k.line(format!("@{small} mov.f64 {pw2}, 0d0170000000000000;"));
    // big: (p * 2^1023) * 2^(k-1023); small: (p * 2^(k+1000)) * 2^-1000; else p * 2^k * 1
    k.line(format!("@{big} mul.rn.f64 {p}, {p}, {pw2};"));
    k.line(format!("@{small} mul.rn.f64 {p}, {p}, {pw};"));
    k.line(format!("@{small} mov.f64 {pw}, {pw2};"));
    k.line(format!("mul.rn.f64 {e}, {p}, {pw};"));
    k.label(&done)?;
    Ok(())
}

/// The reciprocals of the factorials `1/j!` for `j` from 0 to 12 as binary32 pairs (the nearest value, then what it leaves), the coefficients
/// of [`emit_exp_f32`]'s polynomial.
const EXP_F32_COEFFICIENTS: [(&str, &str); 13] = [
    ("0f3F800000", "0f00000000"),
    ("0f3F800000", "0f00000000"),
    ("0f3F000000", "0f00000000"),
    ("0f3E2AAAAB", "0fB1AAAAAB"),
    ("0f3D2AAAAB", "0fB0AAAAAB"),
    ("0f3C088889", "0fAFEEEEEF"),
    ("0f3AB60B61", "0fAE13E93F"),
    ("0f39500D01", "0fAC3FCBFD"),
    ("0f37D00D01", "0fAABFCBFD"),
    ("0f3638EF1D", "0f292AD8E6"),
    ("0f3493F27E", "0fA808760A"),
    ("0f32D7322B", "0f25FEA89C"),
    ("0f310F76C7", "0f24FF8D89"),
];

/// Emits `e = f32(tenta_exp(f64(d)))`: **`tenta-exp` v1 of a binary32 value, rounded once to binary32, the definition's bits for every
/// input**, by a binary32 road where that road is certain and by the definition itself ([`emit_tenta_exp`], in binary64) everywhere else.
/// `d` and `e` are `f32` registers; `tag` makes the labels unique.
///
/// A binary64 operation costs a card of the graph engine many binary32 ones (the GB10: about sixty), and the definition is some 35 of them
/// an element. The binary32 road computes `exp(d)` for `-86 <= d <= 0` to about `2^-39` of its value in pairs of binary32 values (a value
/// and what its rounding left, the low part of a product taken exactly by `fma`): `k = rint(d / ln 2)`, `r = d - k ln 2` with `ln 2` in three
/// parts (the first of 15 bits, so `k` times it is exact), `exp(r)` as the sum to `r^12 / 12!` (in pairs to `r^6`, plain above), and the
/// result `(h, l)` with `h` the binary32 value nearest `h + l`. Where `l` is farther than `2^-11` of a half unit in the last place of `h`
/// from that half unit, the true exponential and the definition's binary64 value (within `2^-50` of it) both round to `h`, and the answer
/// is `h` times the exact `2^k`. Where `l` is nearer (about one input in two thousand), where `d` lies outside the range (a subnormal
/// result, a positive argument) and for a NaN, the thread runs the definition.
///
/// The argument has 32 bits: `tests/graph_exp_f32.rs` runs every one of them through the kernel on the card against the host's
/// `tenta_numerics::tenta_exp`, so the road's certainty is a tested fact and not this comment's arithmetic. A target takes the road only
/// where that test has passed on its card ([`binary32_exp_road`]); elsewhere every element runs the definition.
pub(crate) fn emit_exp_f32(
    k: &mut KernelBuilder,
    d: Reg,
    e: Reg,
    tag: &str,
) -> Result<(), EmitError> {
    let road = binary32_exp_road(k.target());
    emit_exp_f32_probed(k, d, e, tag, road, None)
}

/// **Whether `target` takes the binary32 road of [`emit_exp_f32`]**: a row a target, on only where `tests/graph_exp_f32.rs` has answered
/// the definition's bits for every input on that architecture's card. Off, every element runs the definition in binary64 (the bits are
/// the same; only the time differs).
///
/// | Target | Road | Why |
/// |---|---|---|
/// | `Sm121a` | binary32 | all 2^32 inputs on the GB10, 2026-12-01 |
/// | `Sm86` | binary32 | all 2^32 inputs on a 3090, 2026-12-01 |
/// | `Sm89` | binary64 | the exhaustive test has not run on a 4090 yet |
#[must_use]
pub const fn binary32_exp_road(target: Target) -> bool {
    match target {
        Target::Sm121a | Target::Sm86 => true,
        Target::Sm89 => false,
    }
}

/// [`emit_exp_f32`] with the road stated (`road`: the binary32 road where it is certain; off, the definition for every element), and a
/// `u32` register that is set to one where the element takes the definition's road (`probe`, for the kernel that counts them).
fn emit_exp_f32_probed(
    k: &mut KernelBuilder,
    d: Reg,
    e: Reg,
    tag: &str,
    road: bool,
    probe: Option<Reg>,
) -> Result<(), EmitError> {
    if !road {
        let (d64, e64) = (k.reg(RegClass::F64), k.reg(RegClass::F64));
        if let Some(probe) = probe {
            k.line(format!("mov.u32 {probe}, 1;"));
        }
        k.line(format!("cvt.f64.f32 {d64}, {d};"));
        emit_tenta_exp(k, d64, e64, &format!("{tag}X"))?;
        k.line(format!("cvt.rn.f32.f64 {e}, {e64};"));
        return Ok(());
    }
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (in_range, upper, unsafe_low, below_one) = (pred(k), pred(k), pred(k), pred(k));
    let (t, kf, p, pe, s, bb, x0, x1) = (f(k), f(k), f(k), f(k), f(k), f(k), f(k), f(k));
    let (rh, rl, uh, ul, sh, se, q, half, mag, pw) =
        (f(k), f(k), f(k), f(k), f(k), f(k), f(k), f(k), f(k), f(k));
    let (ki, bits) = (r32(k), r32(k));
    let (d64, e64) = (k.reg(RegClass::F64), k.reg(RegClass::F64));
    let slow = format!("{tag}XSLOW");
    let done = format!("{tag}XDONE");
    // the range of the binary32 road: a normal result of a non-positive argument (false for a NaN)
    k.line(format!("setp.ge.f32 {in_range}, {d}, 0fC2AC0000;"));
    k.line(format!("setp.le.f32 {upper}, {d}, 0f00000000;"));
    k.line(format!("and.pred {in_range}, {in_range}, {upper};"));
    k.line(format!("@!{in_range} bra {slow};"));
    // k = rint(d / ln 2); r = d - k ln 2 as the pair (rh, rl)
    k.line(format!("mul.rn.f32 {t}, {d}, 0f3FB8AA3B;"));
    k.line(format!("cvt.rni.f32.f32 {kf}, {t};"));
    k.line(format!("cvt.rzi.s32.f32 {ki}, {kf};"));
    // d - k L1, the sum taken exactly: (s, x0)
    k.line(format!("mul.rn.f32 {p}, {kf}, 0fBF317200;"));
    k.line(format!("add.rn.f32 {s}, {d}, {p};"));
    k.line(format!("sub.rn.f32 {bb}, {s}, {d};"));
    k.line(format!("sub.rn.f32 {x0}, {s}, {bb};"));
    k.line(format!("sub.rn.f32 {x0}, {d}, {x0};"));
    k.line(format!("sub.rn.f32 {x1}, {p}, {bb};"));
    k.line(format!("add.rn.f32 {x0}, {x0}, {x1};"));
    // - k L2, the product and the sum taken exactly: (rh, x1) and the product's low part pe
    k.line(format!("mul.rn.f32 {p}, {kf}, 0fB5BFBE8E;"));
    k.line(format!("neg.f32 {x1}, {p};"));
    k.line(format!("fma.rn.f32 {pe}, {kf}, 0fB5BFBE8E, {x1};"));
    k.line(format!("add.rn.f32 {rh}, {s}, {p};"));
    k.line(format!("sub.rn.f32 {bb}, {rh}, {s};"));
    k.line(format!("sub.rn.f32 {x1}, {rh}, {bb};"));
    k.line(format!("sub.rn.f32 {x1}, {s}, {x1};"));
    k.line(format!("sub.rn.f32 {bb}, {p}, {bb};"));
    k.line(format!("add.rn.f32 {x1}, {x1}, {bb};"));
    // the low parts and - k L3
    k.line(format!("add.rn.f32 {rl}, {x0}, {x1};"));
    k.line(format!("add.rn.f32 {rl}, {rl}, {pe};"));
    k.line(format!("fma.rn.f32 {rl}, {kf}, 0fA9779ABD, {rl};"));
    k.line(format!("add.rn.f32 {s}, {rh}, {rl};"));
    k.line(format!("sub.rn.f32 {bb}, {s}, {rh};"));
    k.line(format!("sub.rn.f32 {rl}, {rl}, {bb};"));
    k.line(format!("mov.f32 {rh}, {s};"));
    // the plain part of the polynomial: q = 1/7! + r (1/8! + ... + r / 12!)
    k.line(format!("mov.f32 {q}, {};", EXP_F32_COEFFICIENTS[12].0));
    for (high, _) in EXP_F32_COEFFICIENTS[7..12].iter().rev() {
        k.line(format!("fma.rn.f32 {q}, {q}, {rh}, {high};"));
    }
    // the pairs: u = c_j + r u, from j = 6 down to 0
    k.line(format!("mov.f32 {uh}, {q};"));
    k.line(format!("mov.f32 {ul}, 0f00000000;"));
    for (high, low) in EXP_F32_COEFFICIENTS[..7].iter().rev() {
        // r u: the product of the high parts exactly (p, pe), the cross terms plain
        k.line(format!("mul.rn.f32 {p}, {rh}, {uh};"));
        k.line(format!("neg.f32 {x0}, {p};"));
        k.line(format!("fma.rn.f32 {pe}, {rh}, {uh}, {x0};"));
        k.line(format!("fma.rn.f32 {pe}, {rh}, {ul}, {pe};"));
        k.line(format!("fma.rn.f32 {pe}, {rl}, {uh}, {pe};"));
        // c_j + p, exact since c_j is the larger: (sh, se)
        k.line(format!("add.rn.f32 {sh}, {p}, {high};"));
        k.line(format!("mov.f32 {x1}, {high};"));
        k.line(format!("sub.rn.f32 {se}, {x1}, {sh};"));
        k.line(format!("add.rn.f32 {se}, {se}, {p};"));
        k.line(format!("add.rn.f32 {se}, {se}, {pe};"));
        k.line(format!("add.rn.f32 {se}, {se}, {low};"));
        // the pair again as a value and what it leaves
        k.line(format!("add.rn.f32 {uh}, {sh}, {se};"));
        k.line(format!("sub.rn.f32 {x0}, {uh}, {sh};"));
        k.line(format!("sub.rn.f32 {ul}, {se}, {x0};"));
    }
    // (uh, ul) is exp(r), uh the binary32 value nearest uh + ul: certain where ul is clear of the half unit in the last place of uh
    k.line(format!("setp.gt.f32 {below_one}, {uh}, 0f3F800000;"));
    k.line(format!("mov.f32 {half}, 0f32FFE000;"));
    k.line(format!("@{below_one} mov.f32 {half}, 0f337FE000;"));
    k.line(format!("abs.f32 {mag}, {ul};"));
    k.line(format!("setp.gt.f32 {unsafe_low}, {mag}, {half};"));
    k.line(format!("@{unsafe_low} bra {slow};"));
    // times the exact 2^k
    k.line(format!("add.s32 {bits}, {ki}, 127;"));
    k.line(format!("shl.b32 {bits}, {bits}, 23;"));
    k.line(format!("mov.b32 {pw}, {bits};"));
    k.line(format!("mul.rn.f32 {e}, {uh}, {pw};"));
    k.line(format!("bra {done};"));
    k.label(&slow)?;
    if let Some(probe) = probe {
        k.line(format!("mov.u32 {probe}, 1;"));
    }
    k.line(format!("cvt.f64.f32 {d64}, {d};"));
    emit_tenta_exp(k, d64, e64, &format!("{tag}X"))?;
    k.line(format!("cvt.rn.f32.f64 {e}, {e64};"));
    k.label(&done)?;
    Ok(())
}

/// Elements a lane of `graph_softmax_f32`'s summing warp loads together: the warp sums `32 *` this many elements a round.
const ORDERED_SUM_LANE_LOADS: u32 = 16;

/// The largest exponential that cannot move a running sum of one or more: `2^-24`, half the unit in the last place of 1.0.
const ORDERED_SUM_TINY: &str = "0f33800000";

/// Emits, for [`softmax_f32`], the ordered sum of the row at `base` (`n` exponentials, none negative) into `acc` by the first warp of the
/// block (`lane` its lane index, the whole warp executes it). Each round every lane loads [`ORDERED_SUM_LANE_LOADS`] elements (coalesced, a
/// position past the row as `+0.0`), then the warp walks the loaded elements in ascending index order, broadcasting each from its lane and
/// adding it to `acc`: the additions happen in the row's order, one element at a time, as a single thread's loop.
///
/// Two things keep that sum's bits and shorten the walk. **A position past the row adds `+0.0`**, which leaves `acc` as it is (`acc` starts
/// at `+0.0` and is never `-0.0`: no term is), so the last round needs no bound an element. **A round that cannot move the sum is not
/// walked**: once `acc` is at least 1.0 its unit in the last place is at least `2^-23`, a term below `2^-24` is less than half of it and
/// `acc + term` rounds to `acc`; the terms are not negative, so `acc` never falls back under 1.0. A round whose every loaded element is
/// below `2^-24` (the lanes vote; a NaN is not below anything) is skipped where `acc >= 1.0` (false for a NaN). Every addition that is
/// skipped is one that returns its left operand, so the sum is the walk's, bit for bit; only the time depends on the row.
fn warp_ordered_sum(
    k: &mut KernelBuilder,
    tag: &str,
    (base, n, lane, acc): (Reg, Reg, Reg, Reg),
    again: Option<(Stored, Reg)>,
) -> Result<(), EmitError> {
    let (i, at, idx) = (r32(k), r32(k), r32(k));
    let (p, done, small, tiny, still) = (pred(k), pred(k), pred(k), pred(k), pred(k));
    let (a, v) = (k.reg(RegClass::B64), f32r(k));
    let loaded: Vec<Reg> = (0..ORDERED_SUM_LANE_LOADS).map(|_| f32r(k)).collect();
    k.line(format!("mov.u32 {i}, 0;"));
    k.label(&format!("{tag}ROUND"))?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra {tag}END;"));
    k.line(format!("add.u32 {at}, {i}, {lane};"));
    let width = again.map_or(Stored::F32, |(width, _)| width);
    emit_stored_address(k, a, base, at, width);
    k.line(format!("setp.eq.u32 {small}, {i}, {i};"));
    for (b, r) in loaded.iter().enumerate() {
        k.line(format!("add.u32 {idx}, {at}, {};", 32 * b));
        k.line(format!("setp.lt.u32 {p}, {idx}, {n};"));
        k.line(format!("mov.f32 {r}, 0f00000000;"));
        match again {
            None => {
                k.line(format!("@{p} ld.global.f32 {r}, [{a}+{}];", 128 * b));
            }
            Some((width, m)) => {
                // the exponential again from its element (a function of the element alone); a position past the row adds `+0.0`
                emit_load(
                    k,
                    &format!("@{p} "),
                    *r,
                    &format!("{a}+{}", 32 * b as u32 * width.bytes()),
                    width,
                );
                let d = f32r(k);
                k.line(format!("sub.rn.f32 {d}, {r}, {m};"));
                emit_exp_f32(k, d, *r, &format!("{tag}E{b}"))?;
                k.line(format!("@!{p} mov.f32 {r}, 0f00000000;"));
            }
        }
        k.line(format!("setp.lt.f32 {tiny}, {r}, {ORDERED_SUM_TINY};"));
        k.line(format!("and.pred {small}, {small}, {tiny};"));
    }
    // a round of terms that are all below half a unit in the last place of a sum of one or more adds nothing
    k.line(format!("vote.sync.all.pred {small}, {small}, 0xffffffff;"));
    k.line(format!("setp.ge.f32 {still}, {acc}, 0f3F800000;"));
    k.line(format!("and.pred {small}, {small}, {still};"));
    k.line(format!("@{small} bra {tag}NEXT;"));
    for r in &loaded {
        for j in 0..32_usize {
            k.line(format!(
                "shfl.sync.idx.b32 {v}, {r}, {j}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
        }
    }
    k.label(&format!("{tag}NEXT"))?;
    k.line(format!(
        "add.u32 {i}, {i}, {};",
        32 * ORDERED_SUM_LANE_LOADS
    ));
    k.line(format!("bra {tag}ROUND;"));
    k.label(&format!("{tag}END"))?;
    Ok(())
}

/// Builds `graph_softmax_f32` (version 4): [`softmax_rows_f32`] for a row that does not fit shared memory, with **a block a row** and the row kept in global
/// memory. **The maximum is the row's by every thread at once**: the serial rule (the first element, then each strictly greater one, so a leading NaN stays as
/// it was) answers the first element where that is a NaN, and otherwise the earliest element that holds the largest number (a NaN after the first is never
/// greater, and of equal values, `-0.0` and `0.0` among them, the earlier stays). Each thread keeps `(value, index)` of its own elements, the lanes of a warp
/// and then the warps combine by the pick's rule ([`pick_combine`]: the larger value, the lower index among equal values, a number before none), which is
/// exact in any order, and the first thread puts the first element back where it is a NaN. Every thread takes the exponentials of its elements into the output
/// (`e_i = exp(x_i - m)`, the difference rounded to f32, `tenta-exp` v1 rounded once to f32 by [`emit_exp_f32`]: each `e_i` is a function of its element alone); the
/// first warp sums them in ascending order from `+0.0` ([`warp_ordered_sum`]); every thread writes `e_i / s` (`div.rn`) over its own elements. Pointers
/// `x out`, words `n` (the last extent) and `rows`; launch: block 256, grid `rows`, no dynamic shared memory. The host's bits.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]). Where `out` is `binary16` the sum and the quotients take each exponential again from `x` (the same bits) instead of reading it back.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn softmax_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_softmax_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["n", "rows"],
    )?;
    // a pair a warp for the maximum, then the maximum and the sum
    k.shared(80, 0);
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (x_width, out_width) = (width_of(widths, 0), width_of(widths, 1));
    let (n, rows) = (k.ld_param("n")?, k.ld_param("rows")?);
    let (row, tid, i, idx, oi, warp, lane) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (done, outside, first, ok, greater, none, take) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (xrow, orow, sa, a) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (m, om, v, d, e32, sum) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("setp.ge.u32 {done}, {row}, {rows};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    emit_row_bases(
        &mut k,
        (xrow, orow),
        (row, n),
        (x, out),
        (x_width, out_width),
    );
    k.line(format!("setp.ne.u32 {first}, {tid}, 0;"));
    k.line(format!("setp.ge.u32 {outside}, {tid}, 32;"));
    // the maximum: every thread the best of its own elements, ascending (a strictly greater number replaces, the first number is taken)
    k.line(format!("mov.f32 {m}, 0fff800000;"));
    k.line(format!("mov.u32 {idx}, 0xffffffff;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SM")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SMEND;"));
    emit_stored_address(&mut k, a, xrow, i, x_width);
    emit_load(&mut k, "", v, &a.to_string(), x_width);
    k.line(format!("setp.eq.f32 {ok}, {v}, {v};"));
    k.line(format!("setp.gt.f32 {greater}, {v}, {m};"));
    k.line(format!("setp.eq.u32 {none}, {idx}, 0xffffffff;"));
    k.line(format!("or.pred {take}, {greater}, {none};"));
    k.line(format!("and.pred {take}, {take}, {ok};"));
    k.line(format!("@{take} mov.f32 {m}, {v};"));
    k.line(format!("@{take} mov.u32 {idx}, {i};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra SM;");
    k.label("SMEND")?;
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.down.b32 {om}, {m}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.down.b32 {oi}, {idx}, {offset}, 0x1f, 0xffffffff;"
        ));
        pick_combine(&mut k, (m, idx), (om, oi));
    }
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("setp.ne.u32 {take}, {lane}, 0;"));
    k.line(format!("@{take} bra SMWARP;"));
    k.line(format!("mad.wide.u32 {a}, {warp}, 8, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {m};"));
    k.line(format!("st.shared.u32 [{a}+4], {idx};"));
    k.label("SMWARP")?;
    k.line("bar.sync 0;");
    k.line(format!("@{first} bra SMAXEND;"));
    k.line(format!("ld.shared.f32 {m}, [{sa}];"));
    k.line(format!("ld.shared.u32 {idx}, [{sa}+4];"));
    for w in 1..GRAPH_KERNEL_BLOCK / 32 {
        k.line(format!("ld.shared.f32 {om}, [{sa}+{}];", 8 * w));
        k.line(format!("ld.shared.u32 {oi}, [{sa}+{}];", 8 * w + 4));
        pick_combine(&mut k, (m, idx), (om, oi));
    }
    // a first element that is a NaN is the maximum as it is: nothing is greater than it
    emit_load(&mut k, "", v, &xrow.to_string(), x_width);
    k.line(format!("setp.neu.f32 {ok}, {v}, {v};"));
    k.line(format!("@{ok} mov.f32 {m}, {v};"));
    k.line(format!("st.shared.f32 [{sa}+64], {m};"));
    k.label("SMAXEND")?;
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {m}, [{sa}+64];"));
    // the exponentials, every thread its own elements, into the output (a `binary16` output takes them again where it sums and divides)
    if out_width == Stored::F32 {
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label("SE")?;
        k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
        k.line(format!("@{done} bra SEEND;"));
        emit_stored_address(&mut k, a, xrow, i, x_width);
        emit_load(&mut k, "", v, &a.to_string(), x_width);
        k.line(format!("sub.rn.f32 {d}, {v}, {m};"));
        emit_exp_f32(&mut k, d, e32, "S")?;
        k.line(format!("mad.wide.u32 {a}, {i}, 4, {orow};"));
        k.line(format!("st.global.f32 [{a}], {e32};"));
        k.line(format!("add.u32 {i}, {i}, 256;"));
        k.line("bra SE;");
        k.label("SEEND")?;
    }
    k.line("bar.sync 0;");
    // the sum, the first warp, ascending from +0.0
    k.line(format!("@{outside} bra SSUMEND;"));
    k.line(format!("mov.f32 {sum}, 0f00000000;"));
    if out_width == Stored::F32 {
        warp_ordered_sum(&mut k, "SS", (orow, n, tid, sum), None)?;
    } else {
        warp_ordered_sum(&mut k, "SS", (xrow, n, tid, sum), Some((x_width, m)))?;
    }
    k.line(format!("@{first} bra SSUMEND;"));
    k.line(format!("st.shared.f32 [{sa}+68], {sum};"));
    k.label("SSUMEND")?;
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {sum}, [{sa}+68];"));
    // the quotients, over the elements each thread wrote
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SQ")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra SQEND;"));
    if out_width == Stored::F32 {
        k.line(format!("mad.wide.u32 {a}, {i}, 4, {orow};"));
        k.line(format!("ld.global.f32 {e32}, [{a}];"));
    } else {
        // the exponential again from its element: the same bits as the sum's
        emit_stored_address(&mut k, a, xrow, i, x_width);
        emit_load(&mut k, "", v, &a.to_string(), x_width);
        k.line(format!("sub.rn.f32 {d}, {v}, {m};"));
        emit_exp_f32(&mut k, d, e32, "Q")?;
        emit_stored_address(&mut k, a, orow, i, out_width);
    }
    k.line(format!("div.rn.f32 {e32}, {e32}, {sum};"));
    emit_store(&mut k, "", &a.to_string(), e32, out_width);
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra SQ;");
    k.label("SQEND")?;
    k.line("ret;");
    k.finish()
}

/// One step of the pick's combine: `(m, idx)` becomes the better of itself and `(other_m, other_idx)`, where `idx == u32::MAX` means no number was
/// seen. The better pair holds the larger value, the lower index among equal values (`-0.0` equals `0.0`), and a pair that saw a number beats one that
/// did not; the choice is a total selection, so the order of the combines does not change it.
fn pick_combine(k: &mut KernelBuilder, (m, idx): (Reg, Reg), (om, oi): (Reg, Reg)) {
    let (has, none, greater, equal, lower, take) =
        (pred(k), pred(k), pred(k), pred(k), pred(k), pred(k));
    k.line(format!("setp.ne.u32 {has}, {oi}, 0xffffffff;"));
    k.line(format!("setp.eq.u32 {none}, {idx}, 0xffffffff;"));
    k.line(format!("setp.gt.f32 {greater}, {om}, {m};"));
    k.line(format!("setp.eq.f32 {equal}, {om}, {m};"));
    k.line(format!("setp.lt.u32 {lower}, {oi}, {idx};"));
    k.line(format!("and.pred {equal}, {equal}, {lower};"));
    k.line(format!("or.pred {take}, {greater}, {equal};"));
    k.line(format!("or.pred {take}, {take}, {none};"));
    k.line(format!("and.pred {take}, {take}, {has};"));
    k.line(format!("@{take} mov.f32 {m}, {om};"));
    k.line(format!("@{take} mov.u32 {idx}, {oi};"));
}

/// Builds `graph_argmax_f32` (`index`) and `graph_reducemax_f32` (not): ONNX ArgMax-11 and ReduceMax-11 over the last axis with **a block a row**, the
/// pick rule of `GreedyPickRepr::of_row`: a NaN never wins, the lowest index holds a tie, `-0.0` equals `0.0`, a row of nothing but NaN gives index
/// `4294967295` and value negative infinity. Each thread keeps `(value, index)` of its own elements (strictly larger replaces, the first number is
/// taken whatever it is), the lanes of a warp combine by shuffle, the warps by the first thread; max and lowest-index-among-equal are exact in any
/// order, so the bits are the rule's. The result is the row's index as an `int64` (`index`) or its value as an `f32`. Pointers `x out`, words `n` (the last
/// extent) and `rows`; launch: block 256, grid `rows`, no dynamic shared memory.
fn pick_rows_f32(
    target: Target,
    name: &str,
    index: bool,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, if index { 1 } else { 2 })?,
        target,
        &["x", "out"],
        &["n", "rows"],
    )?;
    let x_width = width_of(widths, 0);
    k.shared(64, 0);
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (n, rows) = (k.ld_param("n")?, k.ld_param("rows")?);
    let (row, tid, i, idx, oi, warp, lane) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (done, ok, greater, none, take, off_lane) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (xrow, sa, a, wide) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (m, v, om) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("setp.ge.u32 {done}, {row}, {rows};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.line(format!("mul.wide.u32 {xrow}, {row}, {n};"));
    k.line(format!(
        "shl.b64 {xrow}, {xrow}, {};",
        x_width.bytes().trailing_zeros()
    ));
    k.line(format!("add.u64 {xrow}, {xrow}, {x};"));
    k.line(format!("mov.f32 {m}, 0fff800000;"));
    k.line(format!("mov.u32 {idx}, 0xffffffff;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("PL")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {n};"));
    k.line(format!("@{done} bra PLEND;"));
    emit_stored_address(&mut k, a, xrow, i, x_width);
    emit_load(&mut k, "", v, &a.to_string(), x_width);
    k.line(format!("setp.eq.f32 {ok}, {v}, {v};"));
    k.line(format!("setp.gt.f32 {greater}, {v}, {m};"));
    k.line(format!("setp.eq.u32 {none}, {idx}, 0xffffffff;"));
    k.line(format!("or.pred {take}, {greater}, {none};"));
    k.line(format!("and.pred {take}, {take}, {ok};"));
    k.line(format!("@{take} mov.f32 {m}, {v};"));
    k.line(format!("@{take} mov.u32 {idx}, {i};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra PL;");
    k.label("PLEND")?;
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.down.b32 {om}, {m}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.down.b32 {oi}, {idx}, {offset}, 0x1f, 0xffffffff;"
        ));
        pick_combine(&mut k, (m, idx), (om, oi));
    }
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("setp.ne.u32 {off_lane}, {lane}, 0;"));
    k.line(format!("@{off_lane} bra PWEND;"));
    k.line(format!("mad.wide.u32 {a}, {warp}, 8, {sa};"));
    k.line(format!("st.shared.f32 [{a}], {m};"));
    k.line(format!("st.shared.u32 [{a}+4], {idx};"));
    k.label("PWEND")?;
    k.line("bar.sync 0;");
    k.line(format!("setp.ne.u32 {off_lane}, {tid}, 0;"));
    k.line(format!("@{off_lane} ret;"));
    k.line(format!("ld.shared.f32 {m}, [{sa}];"));
    k.line(format!("ld.shared.u32 {idx}, [{sa}+4];"));
    for w in 1..GRAPH_KERNEL_BLOCK / 32 {
        k.line(format!("ld.shared.f32 {om}, [{sa}+{}];", 8 * w));
        k.line(format!("ld.shared.u32 {oi}, [{sa}+{}];", 8 * w + 4));
        pick_combine(&mut k, (m, idx), (om, oi));
    }
    if index {
        k.line(format!("cvt.u64.u32 {wide}, {idx};"));
        k.line(format!("mad.wide.u32 {a}, {row}, 8, {out};"));
        k.line(format!("st.global.u64 [{a}], {wide};"));
    } else {
        emit_stored_address(&mut k, a, out, row, width_of(widths, 1));
        emit_store(&mut k, "", &a.to_string(), m, width_of(widths, 1));
    }
    k.line("ret;");
    k.finish()
}

/// Builds `graph_argmax_f32`: see [`pick_rows_f32`].
/// `widths` is the stored width of `x` ([`Stored`]); the index is an `int64`.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn argmax_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    pick_rows_f32(target, "graph_argmax_f32", true, widths)
}

/// Builds `graph_reducemax_f32`: see [`pick_rows_f32`].
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn reducemax_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    pick_rows_f32(target, "graph_reducemax_f32", false, widths)
}

/// Steps of the sum `graph_matmul_f32` loads together before it adds them in order.
const MATMUL_UNROLL: u32 = 32;

/// Builds `graph_matmul_f32` (version 4): pointers `a b out`, words `m`, `n`, `k`, `batch0` (the output's last batch extent),
/// the element strides of the batch axes `a1 a0 b1 b0` (zero for a broadcast axis) and `total`. A thread owns an output:
/// `sum_k a * b` as `acc + f32(a * b)` from `+0.0`, `k` ascending.
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]), then of the tail's inputs. With a `tail` the kernel runs that chain
/// on the product before the store (its pointers `tin{k}` follow `out`; a row is a filter, a column a pixel of one image).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn matmul_f32(
    target: Target,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut pointers = vec!["a".to_owned(), "b".to_owned(), "out".to_owned()];
    if let Some(tail) = tail {
        for (which, class) in tail.inputs.iter().enumerate() {
            if *class != TailInput::Conv {
                pointers.push(format!("tin{which}"));
            }
        }
    }
    let pointer_refs: Vec<&str> = pointers.iter().map(String::as_str).collect();
    let mut k = setup(
        &stored_name(
            tail.map_or("graph_matmul_f32", |tail| tail.name.as_str()),
            widths,
            matmul_operands(tail),
        )?,
        target,
        &pointer_refs,
        &["m", "n", "k", "batch0", "a1", "a0", "b1", "b0", "total"],
    )?;
    let (a, b, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let mut word = |name: &str| k.ld_param(name);
    let (m, n, kk, batch0, a1, a0, b1, b0, total) = (
        word("m")?,
        word("n")?,
        word("k")?,
        word("batch0")?,
        word("a1")?,
        word("a0")?,
        word("b1")?,
        word("b0")?,
        word("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (ni, mi, bi, t, bb1, bb0) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("rem.u32 {ni}, {idx}, {n};"));
    k.line(format!("div.u32 {t}, {idx}, {n};"));
    k.line(format!("rem.u32 {mi}, {t}, {m};"));
    k.line(format!("div.u32 {bi}, {t}, {m};"));
    k.line(format!("rem.u32 {bb0}, {bi}, {batch0};"));
    k.line(format!("div.u32 {bb1}, {bi}, {batch0};"));
    let (aidx, bidx, c, done) = (r32(&mut k), r32(&mut k), r32(&mut k), pred(&mut k));
    // a index: b1 * a1 + b0 * a0 + mi * k; b index: b1 * bs1 + b0 * bs0 + ni
    k.line(format!("mul.lo.u32 {aidx}, {bb1}, {a1};"));
    k.line(format!("mad.lo.u32 {aidx}, {bb0}, {a0}, {aidx};"));
    k.line(format!("mad.lo.u32 {aidx}, {mi}, {kk}, {aidx};"));
    k.line(format!("mul.lo.u32 {bidx}, {bb1}, {b1};"));
    k.line(format!("mad.lo.u32 {bidx}, {bb0}, {b0}, {bidx};"));
    k.line(format!("add.u32 {bidx}, {bidx}, {ni};"));
    let (acc, av, bv) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {c}, 0;"));
    // `u` steps at a time: their loads are issued together (they do not depend on the sums), then the sums run in order, each product and
    // sum rounded on its own: the same ordered sum as the loop below, which finishes the last `k % u`
    let u = MATMUL_UNROLL;
    let (a8, b8): (Vec<Reg>, Vec<Reg>) = (
        (0..u).map(|_| f32r(&mut k)).collect(),
        (0..u).map(|_| f32r(&mut k)).collect(),
    );
    let (more8, rest) = (pred(&mut k), r32(&mut k));
    k.label("LK8")?;
    k.line(format!("sub.u32 {rest}, {kk}, {c};"));
    k.line(format!("setp.lt.u32 {more8}, {rest}, {u};"));
    k.line(format!("@{more8} bra LK;"));
    let (ap8, bp8) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (a_width, b_width, out_width) = (
        width_of(widths, 0),
        width_of(widths, 1),
        width_of(widths, 2),
    );
    emit_stored_address(&mut k, ap8, a, aidx, a_width);
    emit_stored_address(&mut k, bp8, b, bidx, b_width);
    let (nb, nb_bytes) = (r32(&mut k), k.reg(RegClass::B64));
    k.line(format!("mul.lo.u32 {nb}, {n}, {};", b_width.bytes()));
    k.line(format!("cvt.u64.u32 {nb_bytes}, {nb};"));
    for step in 0..u as usize {
        emit_load(
            &mut k,
            "",
            a8[step],
            &format!("{ap8}+{}", a_width.bytes() as usize * step),
            a_width,
        );
        emit_load(&mut k, "", b8[step], &bp8.to_string(), b_width);
        if step + 1 < u as usize {
            k.line(format!("add.u64 {bp8}, {bp8}, {nb_bytes};"));
        }
    }
    for step in 0..u as usize {
        k.line(format!(
            "mul.rn.f32 {}, {}, {};",
            a8[step], a8[step], b8[step]
        ));
        k.line(format!("add.rn.f32 {acc}, {acc}, {};", a8[step]));
    }
    k.line(format!("add.u32 {aidx}, {aidx}, {u};"));
    k.line(format!("mad.lo.u32 {bidx}, {n}, {u}, {bidx};"));
    k.line(format!("add.u32 {c}, {c}, {u};"));
    k.line("bra LK8;");
    k.label("LK")?;
    k.line(format!("setp.ge.u32 {done}, {c}, {kk};"));
    k.line(format!("@{done} bra LKEND;"));
    let ap = stored_address(&mut k, a, aidx, a_width);
    emit_load(&mut k, "", av, &ap.to_string(), a_width);
    let bp = stored_address(&mut k, b, bidx, b_width);
    emit_load(&mut k, "", bv, &bp.to_string(), b_width);
    k.line(format!("mul.rn.f32 {av}, {av}, {bv};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {av};"));
    k.line(format!("add.u32 {aidx}, {aidx}, 1;"));
    k.line(format!("add.u32 {bidx}, {bidx}, {n};"));
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line("bra LK;");
    k.label("LKEND")?;
    let result = match tail {
        Some(tail) => emit_thread_tail(
            &mut k,
            tail,
            (acc, idx, mi),
            ("t", Some((m, n))),
            tail_inputs(widths, 3),
        )?,
        None => acc,
    };
    let op = stored_address(&mut k, out, idx, out_width);
    emit_store(&mut k, "", &op.to_string(), result, out_width);
    k.line("ret;");
    k.finish()
}

/// Builds `graph_averagepool_f32` (version 4, no padding): pointers `x out`, words `h w ho wo kh kw sh sw total`. A thread owns an
/// output: the window summed in row-major order from `+0.0`, then `div.rn` by `kh * kw` as f32.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn averagepool_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_averagepool_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["h", "w", "ho", "wo", "kh", "kw", "sh", "sw", "total"],
    )?;
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let mut word = |name: &str| k.ld_param(name);
    let (h, w, ho, wo, kh, kw, sh, sw, total) = (
        word("h")?,
        word("w")?,
        word("ho")?,
        word("wo")?,
        word("kh")?,
        word("kw")?,
        word("sh")?,
        word("sw")?,
        word("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (ow, oh, plane, t) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("rem.u32 {ow}, {idx}, {wo};"));
    k.line(format!("div.u32 {t}, {idx}, {wo};"));
    k.line(format!("rem.u32 {oh}, {t}, {ho};"));
    k.line(format!("div.u32 {plane}, {t}, {ho};"));
    let (base, i, j, at, row, done) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
    );
    let (hw, col0) = (r32(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {hw}, {h}, {w};"));
    k.line(format!("mul.lo.u32 {base}, {plane}, {hw};"));
    k.line(format!("mul.lo.u32 {col0}, {ow}, {sw};"));
    let (acc, v, divisor) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.f32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("LI")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {kh};"));
    k.line(format!("@{done} bra LIEND;"));
    k.line(format!("mad.lo.u32 {row}, {oh}, {sh}, {i};"));
    k.line(format!("mad.lo.u32 {row}, {row}, {w}, {col0};"));
    k.line(format!("add.u32 {row}, {row}, {base};"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("LJ")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {kw};"));
    k.line(format!("@{done} bra LJEND;"));
    k.line(format!("add.u32 {at}, {row}, {j};"));
    let xp = stored_address(&mut k, x, at, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line("bra LJ;");
    k.label("LJEND")?;
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line("bra LI;");
    k.label("LIEND")?;
    k.line(format!("mul.lo.u32 {at}, {kh}, {kw};"));
    k.line(format!("cvt.rn.f32.u32 {divisor}, {at};"));
    k.line(format!("div.rn.f32 {acc}, {acc}, {divisor};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), acc, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_concat_copy_f32`: copies one Concat operand into the output. Parameters `src out`, words `inner`
/// (the operand's elements for one outer index: its extent on the axis times the extents after it), `row` (the same
/// for the output), `offset` (the elements before the operand in an output row: the extents of the earlier operands
/// on the axis times the extents after it) and `total` (the operand's elements). Element `i` goes to
/// `out[(i / inner) * row + offset + i % inner]`. Launch [`launch_config`] over `total`, once an operand.
/// `widths` are the stored widths of `src` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn concat_copy_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_concat_copy_f32", widths, 2)?,
        target,
        &["src", "out"],
        &["inner", "row", "offset", "total"],
    )?;
    let (src, out) = (k.ld_param("src")?, k.ld_param("out")?);
    let (inner, row, offset, total) = (
        k.ld_param("inner")?,
        k.ld_param("row")?,
        k.ld_param("offset")?,
        k.ld_param("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (o, r, at, v) = (r32(&mut k), r32(&mut k), r32(&mut k), f32r(&mut k));
    k.line(format!("div.u32 {o}, {idx}, {inner};"));
    k.line(format!("rem.u32 {r}, {idx}, {inner};"));
    k.line(format!("mad.lo.u32 {at}, {o}, {row}, {offset};"));
    k.line(format!("add.u32 {at}, {at}, {r};"));
    let sp = stored_address(&mut k, src, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &sp.to_string(), width_of(widths, 0));
    let op = stored_address(&mut k, out, at, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// The words of one Concat operand copy: `(inner, row, offset, total)` for an operand of `dims` joined along `axis` into
/// an output of `out_dims`, after operands that took `before` elements of the axis.
///
/// # Errors
/// A rank past four, an axis past the rank, or a count at or past [`ELEMENT_LIMIT`].
pub fn concat_words(
    dims: &[u64],
    out_dims: &[u64],
    axis: usize,
    before: u64,
) -> Result<[u32; 4], GraphKernelError> {
    if dims.len() > 4 || dims.len() != out_dims.len() || axis >= dims.len() {
        return Err(GraphKernelError::Shape);
    }
    let after: u64 = dims[axis + 1..].iter().product();
    let total: u64 = dims.iter().product();
    let words = [
        dims[axis] * after,
        out_dims[axis] * after,
        before * after,
        total,
    ];
    let mut checked = [0_u32; 4];
    for (slot, v) in checked.iter_mut().zip(words) {
        if v >= ELEMENT_LIMIT {
            return Err(GraphKernelError::Extent);
        }
        *slot = u32::try_from(v).map_err(|_| GraphKernelError::Extent)?;
    }
    if checked[0] == 0 || checked[3] == 0 {
        return Err(GraphKernelError::Extent);
    }
    Ok(checked)
}

/// The four tables of a Slice-13 with constant `selection` (`(axis, start, end, step)`, each axis non-negative and below
/// the rank): table `a` holds `(first + i * step) * stride` of the input for output coordinate `i`, so [`gather_f32`]
/// reads the selected element. Also answers the output extents.
///
/// # Errors
/// A rank past four, a repeated or out-of-range axis, a zero step, or an empty result.
pub fn slice_tables(
    in_dims: &[u64],
    selection: &[(usize, i64, i64, i64)],
) -> Result<([Vec<u32>; 4], Vec<u64>), GraphKernelError> {
    let rank = in_dims.len();
    let i4 = pad4(in_dims)?;
    let strides = strides4(&i4);
    let lead = 4 - rank;
    let mut first = vec![0_i64; rank];
    let mut step = vec![1_i64; rank];
    let mut out_dims = in_dims.to_vec();
    let mut seen = vec![false; rank];
    for &(axis, start, end, by) in selection {
        if axis >= rank || by == 0 || std::mem::replace(&mut seen[axis], true) {
            return Err(GraphKernelError::Shape);
        }
        let dim = i64::try_from(in_dims[axis]).map_err(|_| GraphKernelError::Extent)?;
        let wrap = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
        let (start, end) = (wrap(start), wrap(end));
        let (s, e) = if by > 0 {
            (start.clamp(0, dim), end.clamp(0, dim))
        } else {
            (start.clamp(0, dim - 1), end.clamp(-1, dim - 1))
        };
        let len = if by > 0 {
            if e > s { (e - s + by - 1) / by } else { 0 }
        } else if s > e {
            (s - e + (-by) - 1) / (-by)
        } else {
            0
        };
        if len == 0 {
            return Err(GraphKernelError::Extent);
        }
        first[axis] = s;
        step[axis] = by;
        out_dims[axis] = u64::try_from(len).map_err(|_| GraphKernelError::Extent)?;
    }
    let mut tables: [Vec<u32>; 4] = Default::default();
    for axis in 0..4 {
        tables[axis] = if axis < lead {
            vec![0]
        } else {
            let a = axis - lead;
            checked_table((0..out_dims[a]).map(|i| {
                let at = first[a] + i64::try_from(i).unwrap_or(0) * step[a];
                u64::try_from(at).unwrap_or(u64::MAX) * strides[axis]
            }))?
        };
    }
    Ok((tables, out_dims))
}

// ---- version 6 (ADR-0045 amendments of 2026-11-01, Supertonic-3) ------------------------------------------------------------
//
// The transcendental kernels transcribe `tenta-numerics` (`tenta-erf`, `tenta-tanh`, `tenta-sin`, `tenta-cos`, `tenta-softplus`,
// `tenta-exp`) step for step: binary64 registers, every operation a separate `.rn` instruction (never a fused multiply-add), the
// coefficients embedded from the crate's constants, one `cvt.rn.f32.f64` at the end. They are the same bits as the CPU oracle's.

/// A binary64 constant as a PTX literal.
fn d64(value: f64) -> String {
    format!("0d{:016X}", value.to_bits())
}

/// The Horner polynomial of `coefficients` (highest first, from 0) in `q`: `p = p * q + c`, each a separate operation.
fn emit_horner(k: &mut KernelBuilder, p: Reg, q: Reg, coefficients: &[f64]) {
    k.line(format!("mov.f64 {p}, 0d0000000000000000;"));
    for c in coefficients.iter().rev() {
        k.line(format!("mul.rn.f64 {p}, {p}, {q};"));
        k.line(format!("add.rn.f64 {p}, {p}, {};", d64(*c)));
    }
}

/// A unary kernel in binary64: loads the f32, widens it, lets `body` write `y` from `x`, rounds once to f32.
fn unary_f64(
    target: Target,
    name: &str,
    body: impl Fn(&mut KernelBuilder, Reg, Reg) -> Result<(), EmitError>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 2)?,
        target,
        &["x", "out"],
        &["total"],
    )?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (v, y32) = (f32r(&mut k), f32r(&mut k));
    let (x64, y64) = (f64r(&mut k), f64r(&mut k));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("cvt.f64.f32 {x64}, {v};"));
    body(&mut k, x64, y64)?;
    k.line(format!("cvt.rn.f32.f64 {y32}, {y64};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y32, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_exp_f32` (version 6): `tenta-exp` v1, rounded once.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn exp_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32_labelled(
        target,
        "graph_exp_f32",
        |k, v, y| emit_exp_f32(k, v, y, "A"),
        widths,
    )
}

/// Builds `graph_exp_binary32_f32`, [`exp_f32`] with the binary32 road whatever the row of [`binary32_exp_road`] for `target` says: the kernel the
/// card test holds to the definition on an architecture before its row is turned on. No graph runs it.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn exp_binary32_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32_labelled(
        target,
        "graph_exp_binary32_f32",
        |k, v, y| emit_exp_f32_probed(k, v, y, "B", true, None),
        widths,
    )
}

/// Builds `graph_exp_road_f32`, the instrument of [`emit_exp_f32`]'s card test: pointers `x out`, word `total`; `out[i]` is `1.0` where
/// element `i` takes the definition's binary64 road and `0.0` where the binary32 road answers, the road taken whatever the row of [`binary32_exp_road`] for `target`
/// says. No graph runs it.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn exp_road_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32_labelled(
        target,
        "graph_exp_road_f32",
        |k, v, y| {
            let (taken, slow, scratch) = (r32(k), pred(k), f32r(k));
            k.line(format!("mov.u32 {taken}, 0;"));
            emit_exp_f32_probed(k, v, scratch, "R", true, Some(taken))?;
            k.line(format!("setp.ne.u32 {slow}, {taken}, 0;"));
            k.line(format!("mov.f32 {y}, 0f00000000;"));
            k.line(format!("@{slow} mov.f32 {y}, 0f3F800000;"));
            Ok(())
        },
        widths,
    )
}

/// [`unary_f32`] for a body that places labels (and so can fail to build): pointers `x out`, word `total`; `body` writes `y` from `v`.
fn unary_f32_labelled(
    target: Target,
    name: &str,
    body: impl Fn(&mut KernelBuilder, Reg, Reg) -> Result<(), EmitError>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 2)?,
        target,
        &["x", "out"],
        &["total"],
    )?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (v, y) = (f32r(&mut k), f32r(&mut k));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    body(&mut k, v, y)?;
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// The binary32 immediate of PTX (`0f` and eight hexadecimal digits) for the bits of a constant.
pub(crate) fn f32_literal(bits: u32) -> String {
    format!("0f{bits:08X}")
}

/// Emits `acc = horner(coefficients, t)` in binary32: the highest coefficient, then `acc = acc * t` and `acc = acc + c` for each lower one, every operation
/// `.rn` and separate (never fused), as `tenta-numerics`' `horner_f32`.
pub(crate) fn emit_horner_f32(k: &mut KernelBuilder, acc: Reg, t: Reg, coefficients: &[u32]) {
    let mut rest = coefficients.iter().rev();
    if let Some(top) = rest.next() {
        k.line(format!("mov.f32 {acc}, {};", f32_literal(*top)));
    }
    for bits in rest {
        k.line(format!("mul.rn.f32 {acc}, {acc}, {t};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {};", f32_literal(*bits)));
    }
}

/// Builds `graph_erf_f32` (version 6, `tenta-erf` v2): binary32 throughout, the steps of `tenta_numerics::tenta_erf_f32`. NaN returns its input; `a = |x|`;
/// `a >= 3.92` gives 1; `a < 1` gives `a * horner(near, 2 a a - 1)`; otherwise `min(horner(far, a * scale - shift), 1)`; the sign of `x` is put back.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn erf_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32_labelled(
        target,
        "graph_erf_f32",
        |k, v, y| emit_erf_f32(k, v, y, ""),
        widths,
    )
}

/// The steps of [`erf_f32`] from register `v` to register `y`; `tag` makes the labels unique when a kernel holds several (a fused chain).
fn emit_erf_f32(k: &mut KernelBuilder, v: Reg, y: Reg, tag: &str) -> Result<(), EmitError> {
    let (a, z, t, acc) = (f32r(k), f32r(k), f32r(k), f32r(k));
    let (nan, big, near) = (pred(k), pred(k), pred(k));
    k.line(format!("mov.f32 {y}, {v};"));
    k.line(format!("testp.notanumber.f32 {nan}, {v};"));
    k.line(format!("@{nan} bra ERFDONE{tag};"));
    k.line(format!("abs.f32 {a}, {v};"));
    k.line(format!(
        "setp.ge.f32 {big}, {a}, {};",
        f32_literal(tenta_numerics::ERF_SATURATION_BITS)
    ));
    k.line(format!("mov.f32 {y}, 0f3F800000;"));
    k.line(format!("@{big} bra ERFSIGN{tag};"));
    k.line(format!("setp.lt.f32 {near}, {a}, 0f3F800000;"));
    k.line(format!("@!{near} bra ERFFAR{tag};"));
    // |x| < 1: a * horner(near, a * a * 2 - 1)
    k.line(format!("mul.rn.f32 {z}, {a}, {a};"));
    k.line(format!("mul.rn.f32 {t}, {z}, 0f40000000;"));
    k.line(format!("sub.rn.f32 {t}, {t}, 0f3F800000;"));
    emit_horner_f32(k, acc, t, &tenta_numerics::ERF_NEAR_BITS);
    k.line(format!("mul.rn.f32 {y}, {a}, {acc};"));
    k.line(format!("bra ERFSIGN{tag};"));
    k.label(&format!("ERFFAR{tag}"))?;
    // 1 <= |x| < 3.92: min(horner(far, a * scale - shift), 1)
    k.line(format!(
        "mul.rn.f32 {t}, {a}, {};",
        f32_literal(tenta_numerics::ERF_FAR_SCALE_BITS)
    ));
    k.line(format!(
        "sub.rn.f32 {t}, {t}, {};",
        f32_literal(tenta_numerics::ERF_FAR_SHIFT_BITS)
    ));
    emit_horner_f32(k, acc, t, &tenta_numerics::ERF_FAR_BITS);
    k.line(format!("min.f32 {y}, {acc}, 0f3F800000;"));
    k.label(&format!("ERFSIGN{tag}"))?;
    k.line(format!("copysign.f32 {y}, {v}, {y};"));
    k.label(&format!("ERFDONE{tag}"))?;
    Ok(())
}

/// Builds `graph_tanh_f32` (version 6): `tenta-tanh` v1.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn tanh_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f64(
        target,
        "graph_tanh_f32",
        |k, x, y| {
            let (a, q, p, e, d) = (f64r(k), f64r(k), f64r(k), f64r(k), f64r(k));
            let (nan, big, small, neg) = (pred(k), pred(k), pred(k), pred(k));
            k.line(format!("mov.f64 {y}, {x};"));
            k.line(format!("testp.notanumber.f64 {nan}, {x};"));
            k.line(format!("@{nan} bra TANHDONE;"));
            k.line(format!("abs.f64 {a}, {x};"));
            k.line(format!("setp.lt.f64 {neg}, {x}, 0d0000000000000000;"));
            k.line(format!(
                "setp.ge.f64 {big}, {a}, {};",
                d64(tenta_numerics::TANH_SATURATION)
            ));
            k.line(format!("mov.f64 {y}, 0d3FF0000000000000;"));
            k.line(format!("@{big} bra TANHSIGN;"));
            k.line(format!(
                "setp.lt.f64 {small}, {a}, {};",
                d64(tenta_numerics::TANH_SERIES_BOUND)
            ));
            k.line(format!("@!{small} bra TANHEXP;"));
            // the odd series: y = x * P(x * x)
            k.line(format!("mul.rn.f64 {q}, {x}, {x};"));
            emit_horner(k, p, q, &tenta_numerics::TENTA_TANH_COEFFICIENTS);
            k.line(format!("mul.rn.f64 {y}, {x}, {p};"));
            k.line("bra TANHDONE;");
            k.label("TANHEXP")?;
            // y = 1 - 2 / (exp(2 a) + 1)
            k.line(format!("mul.rn.f64 {q}, 0d4000000000000000, {a};"));
            emit_tenta_exp(k, q, e, "T")?;
            k.line(format!("add.rn.f64 {d}, {e}, 0d3FF0000000000000;"));
            k.line(format!("div.rn.f64 {p}, 0d4000000000000000, {d};"));
            k.line(format!("sub.rn.f64 {y}, 0d3FF0000000000000, {p};"));
            k.label("TANHSIGN")?;
            k.line(format!("@{neg} neg.f64 {y}, {y};"));
            k.label("TANHDONE")?;
            Ok(())
        },
        widths,
    )
}

/// Emits the shared reduction of `tenta-sin` and `tenta-cos`: `quadrant = floor(x * 2/pi + 0.5)` (an `s64`) and the reduced argument
/// `r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3`.
fn emit_trig_reduction(k: &mut KernelBuilder, x: Reg, quadrant: Reg, r: Reg) {
    let (y, kf, t) = (f64r(k), f64r(k), f64r(k));
    k.line(format!(
        "mul.rn.f64 {y}, {x}, {};",
        d64(tenta_numerics::TWO_OVER_PI)
    ));
    k.line(format!("add.rn.f64 {y}, {y}, 0d3FE0000000000000;"));
    k.line(format!("cvt.rmi.s64.f64 {quadrant}, {y};"));
    k.line(format!("cvt.rn.f64.s64 {kf}, {quadrant};"));
    k.line(format!(
        "mul.rn.f64 {t}, {kf}, {};",
        d64(tenta_numerics::PIO2_1)
    ));
    k.line(format!("sub.rn.f64 {r}, {x}, {t};"));
    k.line(format!(
        "mul.rn.f64 {t}, {kf}, {};",
        d64(tenta_numerics::PIO2_2)
    ));
    k.line(format!("sub.rn.f64 {r}, {r}, {t};"));
    k.line(format!(
        "mul.rn.f64 {t}, {kf}, {};",
        d64(tenta_numerics::PIO2_3)
    ));
    k.line(format!("sub.rn.f64 {r}, {r}, {t};"));
}

/// Builds `graph_sin_f32` / `graph_cos_f32` (version 6): `tenta-sin` v1 and `tenta-cos` v1. NaN, infinities and `|x| >= 2^40` give NaN.
fn trig_f32(
    target: Target,
    name: &str,
    cosine: bool,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    unary_f64(
        target,
        name,
        |k, x, y| {
            let (r, q, s, c, a) = (f64r(k), f64r(k), f64r(k), f64r(k), f64r(k));
            let (quadrant, low) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
            let (bad, inf, zero, q0, q1, q2) =
                (pred(k), pred(k), pred(k), pred(k), pred(k), pred(k));
            let (ns, nc) = (f64r(k), f64r(k));
            k.line(format!("mov.f64 {y}, 0dFFF8000000000000;"));
            k.line(format!("mov.b64 {low}, 0x7FF8000000000000;"));
            k.line(format!("mov.b64 {y}, {low};"));
            k.line(format!("testp.notanumber.f64 {bad}, {x};"));
            k.line(format!("testp.infinite.f64 {inf}, {x};"));
            k.line(format!("or.pred {bad}, {bad}, {inf};"));
            k.line(format!("abs.f64 {a}, {x};"));
            k.line(format!(
                "setp.ge.f64 {inf}, {a}, {};",
                d64(tenta_numerics::TRIG_LIMIT)
            ));
            k.line(format!("or.pred {bad}, {bad}, {inf};"));
            k.line(format!("@{bad} bra TRIGDONE;"));
            if !cosine {
                k.line(format!("mov.f64 {y}, {x};"));
                k.line(format!("setp.eq.f64 {zero}, {x}, 0d0000000000000000;"));
                k.line(format!("@{zero} bra TRIGDONE;"));
            }
            emit_trig_reduction(k, x, quadrant, r);
            k.line(format!("mul.rn.f64 {q}, {r}, {r};"));
            // sin(r) = r * P(r * r)
            emit_horner(k, s, q, &tenta_numerics::TENTA_SIN_COEFFICIENTS);
            k.line(format!("mul.rn.f64 {s}, {r}, {s};"));
            // cos(r) = P(r * r)
            emit_horner(k, c, q, &tenta_numerics::TENTA_COS_COEFFICIENTS);
            k.line(format!("neg.f64 {ns}, {s};"));
            k.line(format!("neg.f64 {nc}, {c};"));
            k.line(format!("and.b64 {low}, {quadrant}, 3;"));
            k.line(format!("setp.eq.s64 {q0}, {low}, 0;"));
            k.line(format!("setp.eq.s64 {q1}, {low}, 1;"));
            k.line(format!("setp.eq.s64 {q2}, {low}, 2;"));
            // sin: 0 s, 1 c, 2 -s, 3 -c; cos: 0 c, 1 -s, 2 -c, 3 s
            let (v0, v1, v2, v3) = if cosine {
                (c, ns, nc, s)
            } else {
                (s, c, ns, nc)
            };
            k.line(format!("mov.f64 {y}, {v3};"));
            k.line(format!("@{q2} mov.f64 {y}, {v2};"));
            k.line(format!("@{q1} mov.f64 {y}, {v1};"));
            k.line(format!("@{q0} mov.f64 {y}, {v0};"));
            k.label("TRIGDONE")?;
            Ok(())
        },
        widths,
    )
}

/// Builds `graph_sin_f32` (version 6).
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn sin_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    trig_f32(target, "graph_sin_f32", false, widths)
}

/// Builds `graph_cos_f32` (version 6).
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn cos_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    trig_f32(target, "graph_cos_f32", true, widths)
}

/// Builds `graph_softplus_f32` (version 6): `tenta-softplus` v1.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn softplus_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f64(
        target,
        "graph_softplus_f32",
        |k, x, y| {
            let (e, p, u, m, s, qq, lnm, ef, t) = (
                f64r(k),
                f64r(k),
                f64r(k),
                f64r(k),
                f64r(k),
                f64r(k),
                f64r(k),
                f64r(k),
                f64r(k),
            );
            let (bits, exponent, tmp) = (
                k.reg(RegClass::B64),
                k.reg(RegClass::B64),
                k.reg(RegClass::B64),
            );
            let (nan, linear, tiny, series, high) = (pred(k), pred(k), pred(k), pred(k), pred(k));
            k.line(format!("mov.f64 {y}, {x};"));
            k.line(format!("testp.notanumber.f64 {nan}, {x};"));
            k.line(format!("@{nan} bra SPDONE;"));
            k.line(format!(
                "setp.ge.f64 {linear}, {x}, {};",
                d64(tenta_numerics::SOFTPLUS_LINEAR)
            ));
            k.line(format!("@{linear} bra SPDONE;"));
            emit_tenta_exp(k, x, e, "S")?;
            k.line(format!("mov.f64 {y}, {e};"));
            k.line(format!(
                "setp.le.f64 {tiny}, {x}, {};",
                d64(tenta_numerics::SOFTPLUS_TINY)
            ));
            k.line(format!("@{tiny} bra SPDONE;"));
            k.line(format!(
                "setp.lt.f64 {series}, {e}, {};",
                d64(tenta_numerics::LN1P_SERIES_BOUND)
            ));
            k.line(format!("@!{series} bra SPLN;"));
            emit_horner(k, p, e, &tenta_numerics::TENTA_LN1P_COEFFICIENTS);
            k.line(format!("mul.rn.f64 {y}, {e}, {p};"));
            k.line("bra SPDONE;");
            k.label("SPLN")?;
            // u = 1 + y; u = m * 2^exponent with m in [sqrt(2)/2, sqrt(2))
            k.line(format!("add.rn.f64 {u}, {e}, 0d3FF0000000000000;"));
            k.line(format!("mov.b64 {bits}, {u};"));
            k.line(format!("shr.u64 {exponent}, {bits}, 52;"));
            k.line(format!("and.b64 {exponent}, {exponent}, 0x7FF;"));
            k.line(format!("sub.s64 {exponent}, {exponent}, 1023;"));
            k.line(format!("and.b64 {tmp}, {bits}, 0x000FFFFFFFFFFFFF;"));
            k.line(format!("or.b64 {tmp}, {tmp}, 0x3FF0000000000000;"));
            k.line(format!("mov.b64 {m}, {tmp};"));
            k.line(format!(
                "setp.gt.f64 {high}, {m}, {};",
                d64(tenta_numerics::SQRT_2)
            ));
            k.line(format!("@{high} mul.rn.f64 {m}, {m}, 0d3FE0000000000000;"));
            k.line(format!("@{high} add.s64 {exponent}, {exponent}, 1;"));
            // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
            k.line(format!("sub.rn.f64 {t}, {m}, 0d3FF0000000000000;"));
            k.line(format!("add.rn.f64 {u}, {m}, 0d3FF0000000000000;"));
            k.line(format!("div.rn.f64 {s}, {t}, {u};"));
            k.line(format!("mul.rn.f64 {qq}, {s}, {s};"));
            emit_horner(k, p, qq, &tenta_numerics::TENTA_LN_COEFFICIENTS);
            k.line(format!("mul.rn.f64 {t}, 0d4000000000000000, {s};"));
            k.line(format!("mul.rn.f64 {lnm}, {t}, {p};"));
            // e * LN2_HI + (e * LN2_LO + ln m)
            k.line(format!("cvt.rn.f64.s64 {ef}, {exponent};"));
            k.line(format!(
                "mul.rn.f64 {t}, {ef}, {};",
                d64(tenta_numerics::LN2_HI_PART)
            ));
            k.line(format!(
                "mul.rn.f64 {u}, {ef}, {};",
                d64(tenta_numerics::LN2_LO_PART)
            ));
            k.line(format!("add.rn.f64 {u}, {u}, {lnm};"));
            k.line(format!("add.rn.f64 {y}, {t}, {u};"));
            k.label("SPDONE")?;
            Ok(())
        },
        widths,
    )
}

/// Builds `graph_reciprocal_f32` (version 6): `div.rn.f32 1, x`.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn reciprocal_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    unary_f32(
        target,
        "graph_reciprocal_f32",
        |k, v, y| {
            k.line(format!("div.rn.f32 {y}, 0f3F800000, {v};"));
        },
        widths,
    )
}

/// Builds `graph_clip_f32` (version 6): pointers `x out`, words `lo hi has_lo has_hi total` (the bounds as f32 bits): `min(max(x, lo), hi)`
/// with an absent bound skipped; a comparison with NaN is false, so a NaN is kept.
/// `widths` are the stored widths of `x` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn clip_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_clip_f32", widths, 2)?,
        target,
        &["x", "out"],
        &["lo", "hi", "has_lo", "has_hi", "total"],
    )?;
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (lo_bits, hi_bits, has_lo, has_hi, total) = (
        k.ld_param("lo")?,
        k.ld_param("hi")?,
        k.ld_param("has_lo")?,
        k.ld_param("has_hi")?,
        k.ld_param("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (v, lo, hi) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let (below, above, use_lo, use_hi) = (pred(&mut k), pred(&mut k), pred(&mut k), pred(&mut k));
    let xp = stored_address(&mut k, x, idx, width_of(widths, 0));
    emit_load(&mut k, "", v, &xp.to_string(), width_of(widths, 0));
    k.line(format!("mov.b32 {lo}, {lo_bits};"));
    k.line(format!("mov.b32 {hi}, {hi_bits};"));
    k.line(format!("setp.ne.u32 {use_lo}, {has_lo}, 0;"));
    k.line(format!("setp.ne.u32 {use_hi}, {has_hi}, 0;"));
    k.line(format!("setp.lt.f32 {below}, {v}, {lo};"));
    k.line(format!("and.pred {below}, {below}, {use_lo};"));
    k.line(format!("@{below} mov.f32 {v}, {lo};"));
    k.line(format!("setp.gt.f32 {above}, {v}, {hi};"));
    k.line(format!("and.pred {above}, {above}, {use_hi};"));
    k.line(format!("@{above} mov.f32 {v}, {hi};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 1));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 1));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_prelu_f32` (version 6): [`add_f32`]'s parameters (the slope broadcast like the second operand); `x < 0 ? slope * x : x`.
/// `widths` are the stored widths of `a`, `b` and `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn prelu_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    binary_with(
        target,
        "graph_prelu_f32",
        |k, va, vb, y| {
            let (neg, scaled) = (pred(k), f32r(k));
            k.line(format!("setp.lt.f32 {neg}, {va}, 0f00000000;"));
            k.line(format!("mul.rn.f32 {scaled}, {vb}, {va};"));
            k.line(format!("selp.f32 {y}, {scaled}, {va}, {neg};"));
        },
        widths,
    )
}

/// [`binary_f32`] with a body: `body(k, a, b, y)` writes the f32 result `y` from the loaded operands.
fn binary_with(
    target: Target,
    name: &str,
    body: impl Fn(&mut KernelBuilder, Reg, Reg, Reg),
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name(name, widths, 3)?,
        target,
        &[
            "a", "b", "out", "a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3",
        ],
        &["d1", "d2", "d3", "total"],
    )?;
    let (a, b, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let mut a_tables = [a; 4];
    for (slot, name) in a_tables.iter_mut().zip(["a0", "a1", "a2", "a3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut b_tables = [a; 4];
    for (slot, name) in b_tables.iter_mut().zip(["b0", "b1", "b2", "b3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut dims = [a; 3];
    for (slot, name) in dims.iter_mut().zip(GATHER_DIMS) {
        *slot = k.ld_param(name)?;
    }
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let (ai, bi) = (
        gather_index(&mut k, idx, dims, a_tables),
        gather_index(&mut k, idx, dims, b_tables),
    );
    let (va, vb, y) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let ap = stored_address(&mut k, a, ai, width_of(widths, 0));
    emit_load(&mut k, "", va, &ap.to_string(), width_of(widths, 0));
    let bp = stored_address(&mut k, b, bi, width_of(widths, 1));
    emit_load(&mut k, "", vb, &bp.to_string(), width_of(widths, 1));
    body(&mut k, va, vb, y);
    let op = stored_address(&mut k, out, idx, width_of(widths, 2));
    emit_store(&mut k, "", &op.to_string(), y, width_of(widths, 2));
    k.line("ret;");
    k.finish()
}

/// The address of byte `index` of `base`.
fn byte_address(k: &mut KernelBuilder, base: Reg, index: Reg) -> Reg {
    let addr = k.reg(RegClass::B64);
    k.line(format!("cvt.u64.u32 {addr}, {index};"));
    k.line(format!("add.u64 {addr}, {addr}, {base};"));
    addr
}

/// Builds `graph_equal_f32` (version 6): [`add_f32`]'s parameters; the result is the bool byte, `a == b` (`+0 == -0`, a NaN equals nothing).
/// `widths` are the stored widths of `a` and `b` ([`Stored`]); the result is a byte.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn equal_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_equal_f32", widths, 2)?,
        target,
        &[
            "a", "b", "out", "a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3",
        ],
        &["d1", "d2", "d3", "total"],
    )?;
    let (a, b, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let mut a_tables = [a; 4];
    for (slot, name) in a_tables.iter_mut().zip(["a0", "a1", "a2", "a3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut b_tables = [a; 4];
    for (slot, name) in b_tables.iter_mut().zip(["b0", "b1", "b2", "b3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut dims = [a; 3];
    for (slot, name) in dims.iter_mut().zip(GATHER_DIMS) {
        *slot = k.ld_param(name)?;
    }
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let (ai, bi) = (
        gather_index(&mut k, idx, dims, a_tables),
        gather_index(&mut k, idx, dims, b_tables),
    );
    let (va, vb) = (f32r(&mut k), f32r(&mut k));
    let (same, byte) = (pred(&mut k), r32(&mut k));
    let ap = stored_address(&mut k, a, ai, width_of(widths, 0));
    emit_load(&mut k, "", va, &ap.to_string(), width_of(widths, 0));
    let bp = stored_address(&mut k, b, bi, width_of(widths, 1));
    emit_load(&mut k, "", vb, &bp.to_string(), width_of(widths, 1));
    k.line(format!("setp.eq.f32 {same}, {va}, {vb};"));
    k.line(format!("selp.u32 {byte}, 1, 0, {same};"));
    let op = byte_address(&mut k, out, idx);
    k.line(format!("st.global.u8 [{op}], {byte};"));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_where_f32` (version 6): pointers `c x y out` and four tables each for the three operands, words `d1 d2 d3 total`;
/// `condition != 0 ? x : y`, the condition a bool byte.
/// `widths` are the stored widths of `x`, `y` and `out` ([`Stored`]); the condition is a byte.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn where_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_where_f32", widths, 3)?,
        target,
        &[
            "c", "x", "y", "out", "c0", "c1", "c2", "c3", "x0", "x1", "x2", "x3", "y0", "y1", "y2",
            "y3",
        ],
        &["d1", "d2", "d3", "total"],
    )?;
    let (c, x, y, out) = (
        k.ld_param("c")?,
        k.ld_param("x")?,
        k.ld_param("y")?,
        k.ld_param("out")?,
    );
    let mut c_tables = [c; 4];
    for (slot, name) in c_tables.iter_mut().zip(["c0", "c1", "c2", "c3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut x_tables = [c; 4];
    for (slot, name) in x_tables.iter_mut().zip(["x0", "x1", "x2", "x3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut y_tables = [c; 4];
    for (slot, name) in y_tables.iter_mut().zip(["y0", "y1", "y2", "y3"]) {
        *slot = k.ld_param(name)?;
    }
    let mut dims = [c; 3];
    for (slot, name) in dims.iter_mut().zip(GATHER_DIMS) {
        *slot = k.ld_param(name)?;
    }
    let total = k.ld_param("total")?;
    let idx = thread_index(&mut k, total);
    let (ci, xi, yi) = (
        gather_index(&mut k, idx, dims, c_tables),
        gather_index(&mut k, idx, dims, x_tables),
        gather_index(&mut k, idx, dims, y_tables),
    );
    let (byte, on) = (r32(&mut k), pred(&mut k));
    let (vx, vy, v) = (f32r(&mut k), f32r(&mut k), f32r(&mut k));
    let cp = byte_address(&mut k, c, ci);
    k.line(format!("ld.global.u8 {byte}, [{cp}];"));
    k.line(format!("setp.ne.u32 {on}, {byte}, 0;"));
    let xp = stored_address(&mut k, x, xi, width_of(widths, 0));
    emit_load(&mut k, "", vx, &xp.to_string(), width_of(widths, 0));
    let yp = stored_address(&mut k, y, yi, width_of(widths, 1));
    emit_load(&mut k, "", vy, &yp.to_string(), width_of(widths, 1));
    k.line(format!("selp.f32 {v}, {vx}, {vy}, {on};"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 2));
    emit_store(&mut k, "", &op.to_string(), v, width_of(widths, 2));
    k.line("ret;");
    k.finish()
}

/// Builds `graph_cast_f32_u8_f32` style kernels (version 6): pointers `x out`, word `total`; `from`/`to` are the ADR codes 66 (f32) and 100 (the byte; a bool is
/// the byte 0 or 1). A byte cast to `f32` is the byte's value (ADR-0045 amendment of 2026-11-30, the byte input, decision 5): 0.0 or 1.0 for a bool.
/// `widths` are the stored widths of its float operands: `x` where `from` is 66, then `out` where `to` is 66 ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn cast_f32(
    target: Target,
    from: u32,
    to: u32,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let floats = usize::from(from == 66) + usize::from(to == 66);
    let name = stored_name(&format!("graph_cast_{from}_{to}"), widths, floats)?;
    // the width of `x` where it is a float, then of `out`
    let (x_width, out_width) = (
        width_of(widths, 0),
        width_of(widths, usize::from(from == 66)),
    );
    let mut k = setup(&name, target, &["x", "out"], &["total"])?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let idx = thread_index(&mut k, total);
    let (v, o) = (f32r(&mut k), f32r(&mut k));
    let (byte, on) = (r32(&mut k), pred(&mut k));
    match (from, to) {
        (66, 100) => {
            let xp = stored_address(&mut k, x, idx, x_width);
            emit_load(&mut k, "", v, &xp.to_string(), x_width);
            // a NaN is true: `!= 0` is an unordered comparison
            k.line(format!("setp.neu.f32 {on}, {v}, 0f00000000;"));
            k.line(format!("selp.u32 {byte}, 1, 0, {on};"));
            let op = byte_address(&mut k, out, idx);
            k.line(format!("st.global.u8 [{op}], {byte};"));
        }
        (100, 66) => {
            let xp = byte_address(&mut k, x, idx);
            k.line(format!("ld.global.u8 {byte}, [{xp}];"));
            k.line(format!("cvt.rn.f32.u32 {o}, {byte};"));
            let op = stored_address(&mut k, out, idx, out_width);
            emit_store(&mut k, "", &op.to_string(), o, out_width);
        }
        (66, 66) => {
            let xp = stored_address(&mut k, x, idx, x_width);
            emit_load(&mut k, "", v, &xp.to_string(), x_width);
            let op = stored_address(&mut k, out, idx, out_width);
            emit_store(&mut k, "", &op.to_string(), v, out_width);
        }
        _ => {
            let xp = byte_address(&mut k, x, idx);
            k.line(format!("ld.global.u8 {byte}, [{xp}];"));
            k.line(format!("setp.ne.u32 {on}, {byte}, 0;"));
            k.line(format!("selp.u32 {byte}, 1, 0, {on};"));
            let op = byte_address(&mut k, out, idx);
            k.line(format!("st.global.u8 [{op}], {byte};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// Builds `graph_byte_table_f32` (ADR-0045 amendment of 2026-11-30, the byte input, decision 7): pointers `x out table`, words `plane channels total`.
/// `x` holds `total` bytes, an image's planes back to back (`plane` bytes a channel, `channels` channels an image); `table` holds 256 `f32` a
/// channel, the planner's ([`tenta_schedule::byte_input::byte_table`]). Element `i` is `table[((i / plane) % channels) * 256 + x[i]]`: a load and
/// a store, no arithmetic on the value.
/// `widths` is the stored width of `out` ([`Stored`]).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn byte_table_f32(target: Target, widths: &[Stored]) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        &stored_name("graph_byte_table_f32", widths, 1)?,
        target,
        &["x", "out", "table"],
        &["plane", "channels", "total"],
    )?;
    let (x, table, out) = (k.ld_param("x")?, k.ld_param("table")?, k.ld_param("out")?);
    let (plane, channels, total) = (
        k.ld_param("plane")?,
        k.ld_param("channels")?,
        k.ld_param("total")?,
    );
    let idx = thread_index(&mut k, total);
    let (byte, at, value) = (r32(&mut k), r32(&mut k), f32r(&mut k));
    let xp = byte_address(&mut k, x, idx);
    k.line(format!("ld.global.u8 {byte}, [{xp}];"));
    k.line(format!("div.u32 {at}, {idx}, {plane};"));
    k.line(format!("rem.u32 {at}, {at}, {channels};"));
    k.line(format!("mad.lo.u32 {at}, {at}, 256, {byte};"));
    let tp = element_address(&mut k, table, at);
    k.line(format!("ld.global.f32 {value}, [{tp}];"));
    let op = stored_address(&mut k, out, idx, width_of(widths, 0));
    emit_store(&mut k, "", &op.to_string(), value, width_of(widths, 0));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A tail that reads a mask over the frames builds on every Conv kernel that runs one** (`TailInput::Position`): the thread's kernels
    /// index it from the words `filters`, `out_h` and `out_w` (`rem.u32` of the element by the plane), the matrix unit's from its row, and the
    /// split's combine as the thread kernels; a tail without it reads none of them.
    #[test]
    fn a_position_tail_builds_on_every_conv_kernel() {
        let tail = ConvTail {
            name: "graph_conv_position_probe".to_owned(),
            inputs: vec![TailInput::Conv, TailInput::Position],
            steps: vec![ChainStep {
                op: ChainOp::Mul,
                lhs: ChainSrc::In(0),
                rhs: ChainSrc::In(1),
            }],
        };
        for target in [Target::Sm86, Target::Sm121a] {
            for kernel in [
                conv_f32(target, Some(&tail), &[]).unwrap(),
                conv_edge_f32(target, Some(&tail), &[]).unwrap(),
                conv_split_combine_f32(target, Some(&tail), &[]).unwrap(),
            ] {
                let text = kernel.image.text();
                assert_eq!(kernel.descriptor.name, "graph_conv_position_probe");
                assert!(
                    text.contains("tin1") && text.contains("rem.u32"),
                    "{target:?}"
                );
                assert!(
                    !text.contains("fma"),
                    "a product is never fused into its sum"
                );
            }
            for operands in [
                super::super::graph_conv_mma::ConvMmaOperands::Half,
                super::super::graph_conv_mma::ConvMmaOperands::HalfPair,
            ] {
                let kernel = super::super::graph_conv_mma::conv_mma(
                    target,
                    operands,
                    super::super::graph_conv_mma::ConvMmaTile::Wide,
                    Some(&tail),
                    &[],
                )
                .unwrap();
                assert!(kernel.image.text().contains("tin1"), "{target:?}");
            }
        }
    }

    /// **A tail builds on every MatMul kernel** (a MatMul heads a group of the shared planner): the plain and the tiled kernels and the
    /// matrix unit's in every mode take the tail's name and its pointers after `out`, the thread kernels read a value a pixel at the element
    /// over the plane `n` (`rem.u32`); the matrix unit refuses a value an image's pixel, which its row cannot index across the batches.
    ///
    /// **Mutation.** Drop the tail's pointers or its name from a MatMul kernel, or let the matrix unit's MatMul take a `Position`: an
    /// assertion fails.
    #[test]
    fn a_tail_builds_on_every_matmul_kernel() {
        use super::super::graph_conv_mma::{ConvMmaOperands, matmul_mma};
        let tail = ConvTail {
            name: "graph_matmul_tail_probe".to_owned(),
            inputs: vec![TailInput::Conv, TailInput::Pixel, TailInput::Scalar],
            steps: vec![
                ChainStep {
                    op: ChainOp::Add,
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::In(1),
                },
                ChainStep {
                    op: ChainOp::Div,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::In(2),
                },
            ],
        };
        for target in [Target::Sm86, Target::Sm121a] {
            let mut kernels = vec![
                matmul_f32(target, Some(&tail), &[]).unwrap(),
                matmul_tiled_f32(target, Some(&tail), &[]).unwrap(),
            ];
            for operands in [
                ConvMmaOperands::Half,
                ConvMmaOperands::HalfPair,
                ConvMmaOperands::WeightPair,
                ConvMmaOperands::Brain,
            ] {
                kernels.push(matmul_mma(target, operands, Some(&tail), &[]).unwrap());
            }
            for (at, kernel) in kernels.iter().enumerate() {
                let text = kernel.image.text();
                assert_eq!(kernel.descriptor.name, "graph_matmul_tail_probe");
                assert!(
                    text.contains("tin1") && text.contains("tin2"),
                    "{target:?} {at}"
                );
                assert!(
                    !text.contains("fma"),
                    "a product is never fused into its sum"
                );
                if at < 2 {
                    assert!(text.contains("rem.u32"), "{target:?} {at}");
                }
            }
            let mask = ConvTail {
                inputs: vec![TailInput::Conv, TailInput::Position],
                ..tail.clone()
            };
            assert!(matmul_mma(target, ConvMmaOperands::Half, Some(&mask), &[]).is_err());
        }
    }

    /// **The edge Conv builds for both targets, clamps every tap into the plane and reads it unguarded** (the ADR-0045 amendment of
    /// 2026-11-30, a Pad by its border is its Conv's padding): `graph_conv_edge_f32` takes [`conv_f32`]'s parameters, rounds the product
    /// before the sum as it does, clamps the row and the column by `max.s32`/`min.s32` and loads `x` with no predicate; with a tail and at a
    /// stored width it takes the tail's name and the width's suffix as [`conv_f32`] does.
    ///
    /// **Mutation.** Keep the bounds guard on the load, drop a clamp, fuse the product into the sum, or name it as the zero kernel: an
    /// assertion fails.
    #[test]
    fn the_edge_conv_builds_and_clamps_its_taps() {
        let tail = ConvTail {
            name: "graph_conv_edge_f32_tail_0".to_owned(),
            inputs: vec![TailInput::Conv, TailInput::Element],
            steps: vec![ChainStep {
                op: ChainOp::Add,
                lhs: ChainSrc::In(0),
                rhs: ChainSrc::In(1),
            }],
        };
        for target in [Target::Sm86, Target::Sm121a] {
            let kernel = conv_edge_f32(target, None, &[]).unwrap();
            assert_eq!(kernel.descriptor.name, "graph_conv_edge_f32");
            assert_eq!(kernel.descriptor.args.len(), 4 + CONV_WORDS.len());
            let text = kernel.image.text();
            assert_eq!(text.matches("max.s32").count(), 2, "{target:?}");
            assert_eq!(text.matches("min.s32").count(), 2, "{target:?}");
            assert!(text.contains("mul.rn.f32") && text.contains("add.rn.f32"));
            assert!(!text.contains("fma") && !text.contains(".ftz"));
            assert!(
                !text
                    .lines()
                    .any(|line| line.trim_start().starts_with('@') && line.contains("ld.global")),
                "{target:?}: a guarded load"
            );
            let zero = conv_f32(target, None, &[]).unwrap();
            assert!(
                zero.image
                    .text()
                    .lines()
                    .any(|line| line.trim_start().starts_with('@') && line.contains("ld.global"))
            );
            let tailed = conv_edge_f32(target, Some(&tail), &[]).unwrap();
            assert_eq!(tailed.descriptor.name, "graph_conv_edge_f32_tail_0");
            assert_eq!(tailed.descriptor.args.len(), 5 + CONV_WORDS.len());
            let half = conv_edge_f32(target, None, &[Stored::F16, Stored::F16]).unwrap();
            assert!(half.descriptor.name.starts_with("graph_conv_edge_f32_s"));
            assert!(half.image.text().contains("ld.global.b16"));
        }
    }

    /// **The columns layer norm builds for both targets and runs the rows kernel's arithmetic in its order** (`fold_channel_norms`): the
    /// floating-point instructions of `graph_layernorm_columns{cols}_f32`, at every count of columns a block, in the order its text writes them, are `graph_layernorm_rows_f32`'s,
    /// opcode for opcode (each rounded, none fused, none flushed), at `f32` and at stored widths; its tile at the most channels it takes fits
    /// the dynamic shared memory a block of every target may opt into (99 KiB), and a stored width names it and loads `binary16`.
    ///
    /// **Mutation.** Fold a column's sum in another order of operations (the square before the deviation, the epsilon after the root), fuse
    /// a multiply-add, or raise the channels past the shared memory: an assertion fails.
    #[test]
    fn the_columns_layernorm_runs_the_rows_kernels_arithmetic() {
        let arithmetic = |kernel: &PtxKernel| -> Vec<String> {
            kernel
                .image
                .text()
                .lines()
                .filter_map(|line| {
                    // the opcode, past a predicate
                    let line = line.trim_start();
                    let line = if line.starts_with('@') {
                        line.split_once(' ')?.1
                    } else {
                        line
                    };
                    let opcode = line.split_whitespace().next()?;
                    let float = ["add.", "sub.", "mul.", "div.", "sqrt.", "fma.", "mad.rn"]
                        .iter()
                        .any(|op| opcode.starts_with(op))
                        && opcode.ends_with(".f32");
                    (float || opcode.starts_with("cvt.rn.f32")).then(|| opcode.to_owned())
                })
                .collect()
        };
        for target in [Target::Sm86, Target::Sm121a] {
            for cols in LAYERNORM_COLUMNS_COLS {
                assert!(layernorm_columns_shared_bytes(LAYERNORM_COLUMNS_MAX_C, cols) <= 99 * 1024);
                for widths in [&[][..], &[Stored::F16, Stored::F16][..], &[Stored::F16][..]] {
                    let rows = layernorm_rows_f32(target, widths).unwrap();
                    let columns = layernorm_columns_f32(target, cols, widths).unwrap();
                    assert_eq!(
                        columns.descriptor.name,
                        format!(
                            "graph_layernorm_columns{cols}_f32{}",
                            stored_suffix(widths, 2).unwrap()
                        )
                    );
                    assert_eq!(columns.descriptor.args.len(), 4 + 5);
                    let (want, got) = (arithmetic(&rows), arithmetic(&columns));
                    assert!(want.len() > 20, "{want:?}");
                    assert_eq!(got, want, "{target:?} {cols} {widths:?}");
                    let text = columns.image.text();
                    assert!(!text.contains("fma") && !text.contains(".ftz"));
                    assert_eq!(
                        text.contains("ld.global.b16"),
                        widths.first() == Some(&Stored::F16)
                    );
                }
            }
            assert!(layernorm_columns_f32(target, 3, &[]).is_err());
        }
        // the table names a built count at every shape the kernel takes
        for c in [1, 37, 512] {
            for w in [1, 70, 96, 100, 160, 256, 4096] {
                assert!(LAYERNORM_COLUMNS_COLS.contains(&layernorm_columns_cols(c, w)));
            }
        }
    }

    /// **The split rows of the pointwise Conv are a table of the target and one image's shape**: on the 3090's rows Supertonic-3's
    /// 2048 to 512 at 96 positions splits deep in 3 parts, its 1024 to 256 at 90 half in 6 and its 512 to 144 at 96 half in 4; a short sum
    /// or an image of many tiles does not split; the 4090 and the GB10 have no row yet. Every row names a tile the target builds, its parts leave no part
    /// past the sum but the last, and its parts' elements of one image stay inside [`pointwise_split_elements`] at every image size up to
    /// the largest.
    ///
    /// **Mutation.** Change a row's tile or parts, let the bound fall under a row's parts, or name a tile the target does not build: an
    /// assertion fails.
    /// **The ConvTranspose's rule names only a count of filters a thread the load builds**, at every filter count, and a launch of that count
    /// covers every input position of every filter set in whole blocks.
    ///
    /// **Mutation.** Let the rule name a count `CONVTRANSPOSE_PER_THREAD` does not list, or drop the rounding of the positions to whole blocks:
    /// an assertion fails.
    #[test]
    fn the_convtranspose_rule_names_a_built_count() {
        for filters in 1..=4096_u64 {
            let per_thread = convtranspose_per_thread(filters);
            assert!(
                CONVTRANSPOSE_PER_THREAD.contains(&per_thread),
                "{filters} filters: {per_thread} a thread is not built"
            );
            for (positions, taps) in [(57_600_u64, 4_u64), (1, 1), (300, 9), (7, 16)] {
                let total = positions * filters * taps;
                let threads = convtranspose_threads(total, filters, taps, per_thread);
                let sets = filters.div_ceil(u64::from(per_thread));
                assert_eq!(threads % u64::from(GRAPH_KERNEL_BLOCK), 0);
                assert!(threads / sets >= positions * taps.div_ceil(4));
                assert!(
                    threads / sets < positions * taps.div_ceil(4) + u64::from(GRAPH_KERNEL_BLOCK)
                );
            }
        }
    }

    #[test]
    fn the_pointwise_split_is_a_table_of_the_target_and_one_image() {
        assert_eq!(
            pointwise_split(Target::Sm86, 2048, 512, 96),
            Some((PointwiseTile::Deep, 3))
        );
        assert_eq!(
            pointwise_split(Target::Sm86, 1024, 256, 90),
            Some((PointwiseTile::Half, 6))
        );
        assert_eq!(
            pointwise_split(Target::Sm86, 512, 144, 96),
            Some((PointwiseTile::Half, 4))
        );
        assert_eq!(pointwise_split(Target::Sm89, 2048, 512, 96), None);
        assert!(pointwise_split_tiles(Target::Sm89).is_empty());
        for (c, m, p) in [
            (511, 64, 16),
            (512, 2048, 96),
            (2048, 512, 576),
            (768, 384, 169),
            (512, 256, 400),
        ] {
            assert_eq!(
                pointwise_split(Target::Sm86, c, m, p),
                None,
                "{c} -> {m} at {p}"
            );
        }
        assert_eq!(pointwise_split(Target::Sm121a, 2048, 512, 96), None);
        assert!(pointwise_split_tiles(Target::Sm121a).is_empty());
        for c in [512_u64, 513, 600, 1024, 2048, 4096] {
            for m in [1_u64, 5, 33, 144, 256, 512, 2048] {
                for largest in [1_u64, 16, 90, 96, 300, 576] {
                    let bound = pointwise_split_elements(Target::Sm86, c, m, largest);
                    for p in 1..=largest {
                        let Some((tile, parts)) = pointwise_split(Target::Sm86, c, m, p) else {
                            continue;
                        };
                        assert!(pointwise_split_tiles(Target::Sm86).contains(&tile));
                        assert!(
                            pointwise_split_span(c, parts) * (parts - 1) < c,
                            "{c} in {parts}: a part past the sum"
                        );
                        assert!(
                            parts * m * p <= bound,
                            "{c} -> {m} at {p} of {largest}: {parts} parts past the bound {bound}"
                        );
                    }
                }
            }
        }
    }

    /// **The pointwise Conv's small block is a row of its target**: 8 x 16 (128 threads, 32 filters by 32 pixels) for every pointwise Conv on the
    /// GB10 but a sum of 1,024 channels over two waves of wide blocks, 8 x 8 (64 threads, 32 filters by 16 pixels) under the rule of the three
    /// tiles on the 3090 and the 4090; the launch covers every
    /// filter and pixel; the tiled matmul keeps its own 8 x 8 block on every target.
    ///
    /// **Mutation caught.** A row moved for any target, the launch counted by another target's shape, or the matmul's block taken from the
    /// Conv's row.
    #[test]
    fn the_pointwise_small_block_follows_the_targets_row() {
        assert_eq!(pointwise_small_shape(Target::Sm121a), ((8, 16), true));
        assert_eq!(pointwise_small_shape(Target::Sm86), ((8, 8), false));
        assert_eq!(pointwise_small_shape(Target::Sm89), ((8, 8), false));
        assert_eq!(pointwise_wide_long_sum(Target::Sm121a), Some((1024, 2)));
        assert_eq!(pointwise_wide_long_sum(Target::Sm86), None);
        assert_eq!(pointwise_wide_long_sum(Target::Sm89), None);
        assert_eq!(PointwiseTile::Half.block(Target::Sm121a), 128);
        assert_eq!(PointwiseTile::Half.block(Target::Sm86), 64);
        // 512 filters of 192 pixels: 16 x 6 tiles of 32 by 32 on the GB10, 16 x 12 of 32 by 16 elsewhere
        assert_eq!(
            PointwiseTile::Half.threads(Target::Sm121a, 512 * 192, 512),
            16 * 6 * 128
        );
        assert_eq!(
            PointwiseTile::Half.threads(Target::Sm86, 512 * 192, 512),
            16 * 12 * 64
        );
        // a partial tile of filters and of pixels still has its block
        assert_eq!(
            PointwiseTile::Half.threads(Target::Sm121a, 33 * 33, 33),
            2 * 2 * 128
        );
        assert_eq!(matmul_tiled_block(), 64);
        assert_eq!(matmul_tiled_blocks(32, 16, 1), 1);
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for tile in PointwiseTile::ALL {
                let (per_thread, shape, threads) = tile.shape(target);
                assert!(pointwise_tile_builds(per_thread, shape), "{tile:?}");
                assert_eq!(threads, shape.0 * shape.1);
                assert!(
                    conv_pointwise_f32(target, tile, None, &[]).is_ok(),
                    "{target:?} {tile:?}"
                );
            }
        }
    }

    /// **A pointwise Conv's tile is its target's ladder, else the rule of three tiles.** The 3090 takes the deep tile from a wave and a quarter of
    /// its blocks, then the quarter tile, then the slim tile; the 4090 keeps the rule of three tiles by waves of wide blocks; the GB10 its half
    /// block but a long sum over two waves. The tiles a load builds are the ones the rule can name.
    ///
    /// **Mutation caught.** A ladder rung moved or its waves changed, the ladder's blocks counted by another tile, a target given another's rule.
    #[test]
    fn a_pointwise_tile_follows_the_targets_ladder() {
        let sms = 82;
        // Supertonic-3's 512 to 2048 at 96 positions, two images: 3 x 32 deep tiles of 64 pixels by 32 filters = 192 blocks, past 102.5
        assert_eq!(
            pointwise_tile(Target::Sm86, 512, 2048, 2048 * 192, sms),
            PointwiseTile::Deep
        );
        // 512 to 144 at 96, two images: 3 x 5 = 15 deep blocks; 6 x 9 = 54 quarter blocks; 12 x 9 = 108 slim blocks
        assert_eq!(
            pointwise_tile(Target::Sm86, 512, 144, 144 * 192, sms),
            PointwiseTile::Slim
        );
        // 256 to 1024 at 90: 2 x 32 = 64 deep blocks, 3 x 64 = 192 quarter blocks
        assert_eq!(
            pointwise_tile(Target::Sm86, 256, 1024, 1024 * 90, sms),
            PointwiseTile::Quarter
        );
        // the edge: 103 deep blocks take the deep tile, 102 do not (4 x 102 < 5 x 82 <= 4 x 103)
        assert_eq!(
            pointwise_tile(Target::Sm86, 64, 32, 32 * 64 * 103, sms),
            PointwiseTile::Deep
        );
        assert_eq!(
            pointwise_tile(Target::Sm86, 64, 32, 32 * 64 * 102, sms),
            PointwiseTile::Quarter
        );
        // the 4090 (128 multiprocessors) by waves of wide blocks: 3 x 32 = 96 wide blocks of 1024 to 2048 at 96 pixels is under a wave (the
        // narrow tile takes it only over a sum of at most 512 channels)
        assert_eq!(
            pointwise_tile(Target::Sm89, 1024, 2048, 2048 * 96, 128),
            PointwiseTile::Half
        );
        assert_eq!(
            pointwise_tile(Target::Sm89, 512, 2048, 2048 * 192, 128),
            PointwiseTile::Wide
        );
        assert_eq!(
            pointwise_tile(Target::Sm89, 512, 144, 144 * 192, 128),
            PointwiseTile::Narrow
        );
        // the GB10 (48 multiprocessors): the half block, the wide tile for a sum of 1024 over two waves of wide blocks
        assert_eq!(
            pointwise_tile(Target::Sm121a, 512, 2048, 2048 * 192, 48),
            PointwiseTile::Half
        );
        assert_eq!(
            pointwise_tile(Target::Sm121a, 2048, 512, 512 * 384, 48),
            PointwiseTile::Wide
        );
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for (channels, filters, total, sms) in [
                (512, 2048, 2048 * 576, 82),
                (16, 1, 33600, 48),
                (384, 96, 96 * 169, 128),
            ] {
                let tile = pointwise_tile(target, channels, filters, total, sms);
                assert!(
                    pointwise_tiles(target).contains(&tile),
                    "{target:?} {tile:?}"
                );
            }
        }
    }

    /// **The longest softmax row a thread runs is its target's row**: 32 on the 3090, 16 on the GB10 and the 4090, and every row inside the
    /// block-a-row kernel's reach, so a length past a target's row still has a kernel that holds its row in shared memory.
    ///
    /// **Mutation caught.** A row moved for any target, or one past [`LAYERNORM_ROWS_MAX_N`].
    #[test]
    fn the_softmax_thread_bound_follows_the_targets_row() {
        assert_eq!(softmax_thread_max_n(Target::Sm86), 32);
        assert_eq!(softmax_thread_max_n(Target::Sm89), 16);
        assert_eq!(softmax_thread_max_n(Target::Sm121a), 16);
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            assert!(
                softmax_thread_max_n(target) < LAYERNORM_ROWS_MAX_N,
                "{target:?}"
            );
        }
    }

    /// **A target takes the exponential's binary32 road only where its row says so**: the GB10's and the 3090's Exp and softmax kernels
    /// carry the road's doubt margin, the 4090's carry none and run the definition, and the test kernel carries the road on every target.
    ///
    /// **Mutation caught.** A row turned on for `Sm89` or off for `Sm86`, the road emitted whatever the row, or the test kernel built by the
    /// row.
    #[test]
    fn the_exponential_road_follows_the_targets_row() {
        let margin = "0f32FFE000";
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            let on = binary32_exp_road(target);
            assert_eq!(on, target != Target::Sm89, "{target:?}");
            for kernel in [
                exp_f32(target, &[]).unwrap(),
                softmax_f32(target, &[]).unwrap(),
                softmax_rows_f32(target, &[]).unwrap(),
                softmax_thread_f32(target, &[]).unwrap(),
            ] {
                assert_eq!(
                    kernel.image.text().contains(margin),
                    on,
                    "{target:?} {}",
                    kernel.descriptor.name
                );
            }
            assert!(
                exp_binary32_f32(target, &[])
                    .unwrap()
                    .image
                    .text()
                    .contains(margin)
            );
        }
    }

    /// **A chain operand is read where the broadcast would read it.** A periodic operand keeps `outer = u32::MAX`; a `[A, 1, C]` mask against `[A, B, C]` reads
    /// `(i / (B C)) C + i % C`; a shape that is neither (an outer product, a transposed broadcast) has no words.
    ///
    /// **Mutation caught.** A mask read as a trailing vector (the batch ignored), or a gap axis counted into the period.
    #[test]
    fn chain_operands_read_where_the_broadcast_reads() {
        assert_eq!(
            chain_operand_words(&[1, 512, 1], &[2, 512, 160]),
            Some([160, 512, u32::MAX])
        );
        assert_eq!(
            chain_operand_words(&[2, 1, 160], &[2, 512, 160]),
            Some([1, 160, 512 * 160])
        );
        assert_eq!(
            chain_operand_words(&[2, 512, 160], &[2, 512, 160]),
            Some([1, 2 * 512 * 160, u32::MAX])
        );
        // an outer product of a column and a row
        assert_eq!(
            chain_operand_words(&[512, 1], &[512, 160]),
            Some([160, 512, u32::MAX])
        );
        assert_eq!(
            chain_operand_words(&[2, 512, 1, 3], &[2, 512, 160, 3]),
            Some([1, 3, 480])
        );
        assert_eq!(chain_operand_words(&[2, 1, 4, 1], &[2, 3, 4, 5]), None);
        for (n, mask) in [(0usize, true), (3, false)] {
            let i = 2 * 512 * 160 - 1 - n;
            let [inner, period, outer] = chain_operand_words(&[2, 1, 160], &[2, 512, 160]).unwrap();
            let at = (i as u32 / outer) * period + (i as u32 / inner) % period;
            let (batch, pixel) = (i / (512 * 160), i % 160);
            assert!(at as usize == batch * 160 + pixel, "{mask}");
        }
    }

    /// **A chain with a hard sigmoid step builds on both targets, with the rounded operations of the standalone kernel and no fused multiply-add**:
    /// the constants are immediates (the bits of the attributes), the two clamps are there.
    #[test]
    fn a_chain_with_a_hard_sigmoid_step_builds_with_the_standalone_operations() {
        for target in [Target::Sm86, Target::Sm121a] {
            let steps = [
                ChainStep {
                    op: ChainOp::HardSigmoid {
                        alpha: 0x3E2A_AAAB,
                        beta: 0x3F00_0000,
                    },
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::In(0),
                },
                ChainStep {
                    op: ChainOp::Mul,
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::Acc,
                },
            ];
            let kernel = chain_f32(target, "graph_chain_hs_test", 1, &[], &steps, &[]).unwrap();
            let text = kernel.image.text();
            assert!(text.contains("0x3E2AAAAB") && text.contains("0x3F000000"));
            assert_eq!(text.matches("setp.gt.f32").count(), 2);
            assert!(text.contains("mul.rn.f32") && text.contains("add.rn.f32"));
            assert!(!text.contains("fma"));
        }
    }

    /// **A batch normalization as five chain steps builds on both targets with the standalone kernel's operations in its
    /// order**: `sub.rn`, `add.rn` of the epsilon's bits, `sqrt.rn`, `div.rn`, `mul.rn`, `add.rn`, and no fused multiply-add.
    ///
    /// **Mutation.** Emit the square root before the sum, or contract the product and the sum: an assertion fails.
    #[test]
    fn a_batch_normalization_of_five_chain_steps_builds_with_the_kernels_operations() {
        let epsilon = 1e-5_f32.to_bits();
        let steps = [
            ChainStep {
                op: ChainOp::Sub,
                lhs: ChainSrc::In(0),
                rhs: ChainSrc::In(1),
            },
            ChainStep {
                op: ChainOp::SqrtPlus { addend: epsilon },
                lhs: ChainSrc::In(2),
                rhs: ChainSrc::In(2),
            },
            ChainStep {
                op: ChainOp::Div,
                lhs: ChainSrc::Step(0),
                rhs: ChainSrc::Acc,
            },
            ChainStep {
                op: ChainOp::Mul,
                lhs: ChainSrc::Acc,
                rhs: ChainSrc::In(3),
            },
            ChainStep {
                op: ChainOp::Add,
                lhs: ChainSrc::Acc,
                rhs: ChainSrc::In(4),
            },
        ];
        for target in [Target::Sm86, Target::Sm121a] {
            let kernel = chain_f32(target, "graph_chain_bn_test", 5, &[], &steps, &[]).unwrap();
            let text = kernel.image.text();
            let order: Vec<usize> = [
                "sub.rn.f32".to_owned(),
                format!("0x{epsilon:08X}"),
                "add.rn.f32".to_owned(),
                "sqrt.rn.f32".to_owned(),
                "div.rn.f32".to_owned(),
                "mul.rn.f32".to_owned(),
            ]
            .iter()
            .map(|needle| text.find(needle.as_str()).expect(needle))
            .collect();
            assert!(
                order.windows(2).all(|w| w[0] < w[1]),
                "{target:?}: {order:?}"
            );
            assert_eq!(text.matches("add.rn.f32").count(), 2, "{target:?}");
            assert!(!text.contains("fma") && !text.contains("sqrt.approx"));
        }
    }

    /// **A chain kernel builds and names its parameters**: the pointers `in0 .. out`, three words an input and `total`, one `erf` among two inputs.
    #[test]
    fn a_chain_kernel_builds() {
        for target in [Target::Sm86, Target::Sm121a] {
            let steps = [
                ChainStep {
                    op: ChainOp::Div,
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::In(1),
                },
                ChainStep {
                    op: ChainOp::Erf,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::Acc,
                },
                ChainStep {
                    op: ChainOp::Add,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::In(2),
                },
                ChainStep {
                    op: ChainOp::Erf,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::Acc,
                },
                ChainStep {
                    op: ChainOp::Mul,
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::Acc,
                },
            ];
            let kernel = chain_f32(target, "graph_chain_test", 3, &[], &steps, &[]).unwrap();
            assert_eq!(kernel.descriptor.args.len(), 3 + 1 + 3 * 3 + 1);
            let text = kernel.image.text();
            assert!(
                text.contains("div.rn.f32")
                    && text.contains("ERFDONE1")
                    && text.contains("ERFDONE3")
            );
            assert!(!text.contains("fma"));
        }
    }

    /// **Every kernel is built, carries its rounding modifiers and names its parameters.**
    #[test]
    fn every_kernel_builds_for_both_targets() {
        for target in [Target::Sm86, Target::Sm121a] {
            let kernels = [
                (conv_f32(target, None, &[]).unwrap(), 4 + CONV_WORDS.len()),
                (maxpool_f32(target, &[]).unwrap(), 2 + POOL_WORDS.len()),
                (relu_f32(target, &[]).unwrap(), 3),
                (sigmoid_f32(target, &[]).unwrap(), 3),
                (gather_f32(target, &[]).unwrap(), 10),
                (add_f32(target, &[]).unwrap(), 15),
            ];
            for (kernel, parameters) in kernels {
                assert_eq!(
                    kernel.descriptor.args.len(),
                    parameters,
                    "{}",
                    kernel.descriptor.name
                );
                assert!(
                    !kernel.image.text().contains("fma.rn.f32")
                        || kernel.descriptor.name.contains("sigmoid")
                );
            }
        }
    }

    /// **Conv never fuses its product and sum**: the oracle rounds the product first.
    /// **Mutation caught:** an `fma` in the conv loop.
    #[test]
    fn conv_rounds_the_product_before_the_sum() {
        let text = conv_f32(Target::Sm86, None, &[])
            .unwrap()
            .image
            .text()
            .to_string();
        assert!(text.contains("mul.rn.f32") && text.contains("add.rn.f32"));
        assert!(!text.contains("fma"));
        assert!(!text.contains(".ftz"));
    }

    /// **The launch covers the outputs and refuses an empty or too large one.**
    #[test]
    fn the_launch_covers_the_outputs() {
        assert_eq!(launch_config(1).unwrap().grid, [1, 1, 1]);
        assert_eq!(launch_config(257).unwrap().grid, [2, 1, 1]);
        assert_eq!(launch_config(0), Err(GraphKernelError::Extent));
        assert_eq!(launch_config(ELEMENT_LIMIT), Err(GraphKernelError::Extent));
    }

    /// **Resize tables follow the CPU kernel's floor and clamp**: scale 2 on an extent of 3 gives `0 0 1 1 2 2`, scale
    /// 0.7 on 20 gives 14 outputs reading `⌊i / 0.7⌋` clamped to 19.
    #[test]
    fn resize_tables_floor_and_clamp() {
        let two = 2.0_f32.to_bits();
        let tables = resize_tables(&[1, 3], &[1.0_f32.to_bits(), two], &[1, 6]).unwrap();
        assert_eq!(tables[3], vec![0, 0, 1, 1, 2, 2]);
        let seven = 0.7_f32.to_bits();
        let tables = resize_tables(&[20], &[seven], &[14]).unwrap();
        let expected: Vec<u32> = (0..14)
            .map(|i| ((f64::from(i) / f64::from(0.7_f32)).floor() as u32).min(19))
            .collect();
        assert_eq!(tables[3], expected);
        assert_eq!(
            resize_tables(&[2, 2], &[two], &[4, 4]),
            Err(GraphKernelError::Shape)
        );
    }

    /// **A transpose reads the input stride of the axis it runs**, and a non-permutation is refused.
    #[test]
    fn transpose_tables_run_the_permuted_strides() {
        let (tables, out) = transpose_tables(&[2, 3], &[1, 0]).unwrap();
        assert_eq!(out, vec![3, 2]);
        assert_eq!(tables[2], vec![0, 1, 2]);
        assert_eq!(tables[3], vec![0, 3]);
        assert!(transpose_tables(&[2, 3], &[0, 0]).is_err());
        assert!(transpose_tables(&[2, 3], &[0]).is_err());
    }

    /// **A broadcast axis reads one element for every coordinate**, and shapes that do not broadcast are refused.
    #[test]
    fn broadcast_tables_repeat_an_extent_of_one() {
        let tables = broadcast_tables(&[3, 1], &[2, 3, 4]).unwrap();
        assert_eq!(tables[1], vec![0, 0]);
        assert_eq!(tables[2], vec![0, 1, 2]);
        assert_eq!(tables[3], vec![0, 0, 0, 0]);
        assert!(broadcast_tables(&[3], &[4]).is_err());
        assert_eq!(gather_words(&[2, 3, 4]).unwrap(), ([2, 3, 4], 24));
        assert!(gather_words(&[1, 2, 3, 4, 5]).is_err());
    }

    /// **The version 2 kernels build for both targets with their parameters named.**
    #[test]
    fn the_version_two_kernels_build() {
        for target in [Target::Sm86, Target::Sm121a] {
            assert_eq!(mul_f32(target, &[]).unwrap().descriptor.args.len(), 15);
            assert_eq!(
                concat_copy_f32(target, &[]).unwrap().descriptor.args.len(),
                6
            );
        }
        let mul = mul_f32(Target::Sm86, &[]).unwrap().image.text().to_string();
        assert!(mul.contains("mul.rn.f32") && !mul.contains(".ftz") && !mul.contains("fma"));
    }

    /// **A Concat operand writes its rows at the offset of the operands before it.**
    #[test]
    fn concat_words_place_an_operand() {
        // [2,3,4] and [2,2,4] joined on axis 1 into [2,5,4]: the second operand starts 3*4 elements into each row
        assert_eq!(
            concat_words(&[2, 2, 4], &[2, 5, 4], 1, 3).unwrap(),
            [8, 20, 12, 16]
        );
        assert_eq!(
            concat_words(&[3, 4], &[3, 4], 0, 0).unwrap(),
            [12, 12, 0, 12]
        );
        assert!(
            concat_words(&[2, 0, 4], &[2, 5, 4], 1, 3).is_err(),
            "an empty operand never reaches a kernel"
        );
        assert!(concat_words(&[2, 2], &[2, 2], 2, 0).is_err());
    }

    /// **Slice tables hold the first element and the step of each axis, times the input stride**, and an empty
    /// selection or a repeated axis is refused.
    /// **Mutation caught:** the negative-step end clamped to 0.
    #[test]
    fn slice_tables_follow_the_specification() {
        let (tables, out) = slice_tables(&[3, 10], &[(1, -1, i64::MIN, -2)]).unwrap();
        assert_eq!(out, vec![3, 5]);
        assert_eq!(tables[3], vec![9, 7, 5, 3, 1]);
        assert_eq!(tables[2], vec![0, 10, 20]);
        let (tables, out) = slice_tables(&[4, 10], &[(1, -3, i64::MAX, 1)]).unwrap();
        assert_eq!((out, tables[3].clone()), (vec![4, 3], vec![7, 8, 9]));
        assert!(
            slice_tables(&[4, 10], &[(1, 8, 2, 1)]).is_err(),
            "an empty result is refused at load"
        );
        assert!(slice_tables(&[4, 10], &[(1, 0, 5, 1), (1, 0, 5, 1)]).is_err());
        assert!(slice_tables(&[4, 10], &[(1, 0, 5, 0)]).is_err());
    }

    /// **The conv variant follows the shape**: a 1x1 stride-1 conv is pointwise, a depthwise conv of any kernel, stride and dilation whose window
    /// fits depthwise, a short dense chain (YuNet's 3-channel stem) dense, a long one (96 channels of 3x3) direct3, any other long one the general
    /// kernel; a depthwise conv of more than [`DEPTHWISE_MAX_TAPS`] taps or whose window passes [`DEPTHWISE_WINDOW`] runs the general kernel, and
    /// so does a depthwise output of one row. **Mutation caught:** the dense threshold removed (YOLOX-tiny's long chains run slower), the window
    /// sized without the dilation, or a one-row output given the tile.
    #[test]
    fn the_conv_variant_follows_the_shape() {
        use ConvVariant::{Dense, Depthwise, Direct3, General, Pointwise};
        assert_eq!(conv_variant(1, [1, 1], [0; 4], [1, 1], 16, 64), Pointwise);
        assert_eq!(conv_variant(64, [3, 3], [1; 4], [1, 1], 64, 64), Depthwise);
        assert_eq!(conv_variant(1, [3, 3], [1; 4], [2, 2], 3, 16), Dense);
        assert_eq!(conv_variant(1, [3, 3], [1; 4], [1, 1], 96, 96), Direct3);
        assert_eq!(conv_variant(1, [5, 5], [2; 4], [1, 1], 96, 96), General);
        assert_eq!(conv_variant(64, [3, 3], [1; 4], [2, 2], 64, 64), Depthwise);
        assert_eq!(conv_variant(64, [3, 3], [1; 4], [3, 3], 64, 64), Depthwise);
        assert_eq!(
            conv_variant(192, [5, 5], [2; 4], [2, 2], 192, 192),
            Depthwise
        );
        assert_eq!(conv_variant(2, [3, 3], [1; 4], [1, 1], 8, 8), Direct3);
        assert_eq!(conv_variant(2, [2, 3], [0, 1, 2, 0], [1, 2], 4, 6), General);
        // 7x7 is the most taps; 8x8 runs the general kernel
        assert_eq!(conv_variant(8, [7, 7], [3; 4], [2, 2], 8, 8), Depthwise);
        assert_eq!(conv_variant(8, [8, 8], [4; 4], [1, 1], 8, 8), General);
        // the window: 3x3 at a dilation of 32 is (7 + 64 + 1) x (31 + 64 + 1) = 6,912 positions
        assert_eq!(depthwise_window([3, 3], [1, 1], [32, 32]), 6912);
        assert_eq!(
            conv_variant_dilated(8, [3, 3], [1; 4], [1, 1], [32, 32], 8, 8),
            General
        );
        assert_eq!(
            conv_variant_dilated(8, [3, 3], [1; 4], [1, 1], [8, 8], 8, 8),
            Depthwise
        );
        // the voice's one-row Convs fit, but a one-row output runs the general kernel
        assert_eq!(
            conv_variant_dilated(512, [1, 5], [0; 4], [1, 1], [1, 8], 512, 512),
            Depthwise
        );
        assert!(!depthwise_runs(1));
        assert!(depthwise_runs(2));
        assert_eq!(conv_depthwise_threads(2, 9, 33), 2 * 2 * 2 * 256);
        assert_eq!(conv_threads(Dense, 1_638_400, 16), 1_638_400 / 16 * 2);
        assert!(conv_dense_f32(Target::Sm86, None, &[]).is_ok());
    }

    /// **The tile of a 3x3 Conv is a row of its target, its own shape and the images of its launch**: one group, a stride of 1 or 2 on both
    /// axes; on the 3090 at one image one-row patches on a small map of few filters, two-row patches on a small map of many or a short
    /// sum, 2 x 4 patches otherwise, two filters a thread at stride 2 past a small map of few filters; with more images two filters and wider patches;
    /// on the GB10 (whatever the images) one filter a thread at stride 1, on a 2 x 4 patch on a large map of a long sum and a 2 x 2 patch
    /// elsewhere, and two filters on a 2 x 2 patch at stride 2. Every row a table names at 1 to 16 images is one of its target's rows, every
    /// row builds, plain and with a tail, and a launch covers every filter group and tile of every image.
    ///
    /// **Mutation.** Take a grouped or a 5x5 Conv, a stride of 3 or two unlike strides, key the row by anything but the target, the shape
    /// and the images, name a row the target's list lacks, or count a launch's blocks without the last partial tile or by the wrong side of
    /// the patch: an assertion fails.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn the_tile_of_a_3x3_conv_follows_its_target_and_shape() {
        let tile = |stride, filters, patch| {
            Some(Tile3 {
                stride,
                filters,
                patch,
            })
        };
        let ampere_at = |images, strides, channels, pixels, filters| {
            conv_tile3(
                Target::Sm86,
                1,
                [3, 3],
                strides,
                channels,
                pixels,
                filters,
                images,
            )
        };
        let ampere =
            |strides, channels, pixels, filters| ampere_at(1, strides, channels, pixels, filters);
        assert_eq!(ampere([1, 1], 256, 400, 64), tile(1, 1, [1, 2]));
        assert_eq!(ampere([1, 1], 128, 400, 65), tile(1, 1, [2, 2]));
        assert_eq!(ampere([1, 1], 64, 401, 64), tile(1, 1, [2, 4]));
        assert_eq!(ampere([1, 1], 64, 1600, 64), tile(1, 1, [2, 4]));
        assert_eq!(ampere([1, 1], 64, 1601, 64), tile(1, 1, [2, 4]));
        assert_eq!(ampere([1, 1], 17, 25_600, 16), tile(1, 1, [2, 4]));
        assert_eq!(ampere([1, 1], 16, 1600, 16), tile(1, 1, [2, 2]));
        assert_eq!(ampere([2, 2], 128, 400, 128), tile(2, 1, [2, 2]));
        assert_eq!(ampere([2, 2], 128, 400, 129), tile(2, 2, [2, 2]));
        assert_eq!(ampere([2, 2], 16, 25_600, 32), tile(2, 2, [2, 2]));
        // the images of the launch: a pair, a few, many
        assert_eq!(ampere_at(2, [1, 1], 16, 25_600, 16), tile(1, 1, [2, 2]));
        assert_eq!(ampere_at(2, [1, 1], 256, 400, 64), tile(1, 1, [2, 2]));
        assert_eq!(ampere_at(2, [1, 1], 128, 400, 65), tile(1, 2, [2, 2]));
        assert_eq!(ampere_at(4, [1, 1], 256, 400, 64), tile(1, 2, [2, 2]));
        assert_eq!(ampere_at(4, [1, 1], 64, 1600, 64), tile(1, 1, [2, 2]));
        assert_eq!(ampere_at(8, [1, 1], 64, 1600, 64), tile(1, 2, [2, 2]));
        assert_eq!(ampere_at(3, [1, 1], 32, 6400, 32), tile(1, 1, [2, 2]));
        assert_eq!(ampere_at(3, [1, 1], 33, 6400, 64), tile(1, 1, [2, 4]));
        assert_eq!(ampere_at(4, [1, 1], 32, 6400, 32), tile(1, 2, [2, 2]));
        assert_eq!(ampere_at(4, [1, 1], 33, 6400, 64), tile(1, 2, [2, 4]));
        assert_eq!(ampere_at(8, [1, 1], 32, 6400, 32), tile(1, 2, [2, 4]));
        assert_eq!(ampere_at(2, [2, 2], 16, 25_600, 32), tile(2, 2, [2, 4]));
        assert_eq!(ampere_at(3, [2, 2], 32, 6400, 64), tile(2, 2, [2, 2]));
        assert_eq!(ampere_at(4, [2, 2], 32, 6400, 64), tile(2, 2, [2, 4]));
        assert_eq!(ampere_at(4, [2, 2], 128, 400, 128), tile(2, 2, [1, 2]));
        assert_eq!(ampere_at(4, [2, 2], 128, 400, 129), tile(2, 2, [2, 2]));
        assert_eq!(ampere_at(2, [2, 2], 128, 400, 128), tile(2, 2, [2, 2]));
        assert_eq!(
            conv_tile3(Target::Sm89, 1, [3, 3], [1, 1], 64, 6400, 64, 8),
            ampere_at(8, [1, 1], 64, 6400, 64)
        );
        let gb10 = |strides, channels, pixels| {
            conv_tile3(Target::Sm121a, 1, [3, 3], strides, channels, pixels, 64, 1)
        };
        assert_eq!(gb10([1, 1], 33, 6400), tile(1, 1, [2, 4]));
        assert_eq!(gb10([1, 1], 32, 6400), tile(1, 1, [2, 2]));
        assert_eq!(gb10([1, 1], 64, 6399), tile(1, 1, [2, 2]));
        assert_eq!(gb10([1, 1], 256, 25_600), tile(1, 1, [2, 4]));
        assert_eq!(gb10([1, 1], 128, 400), tile(1, 1, [2, 2]));
        assert_eq!(gb10([2, 2], 64, 1600), tile(2, 2, [2, 2]));
        assert_eq!(gb10([2, 2], 128, 400), tile(2, 2, [2, 2]));
        assert_eq!(gb10([2, 2], 16, 25_600), tile(2, 2, [2, 2]));
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            let none = |group, kernel, strides| {
                conv_tile3(target, group, kernel, strides, 64, 6400, 64, 1)
            };
            assert_eq!(none(2, [3, 3], [1, 1]), None);
            assert_eq!(none(1, [5, 5], [1, 1]), None);
            assert_eq!(none(1, [3, 3], [3, 3]), None);
            assert_eq!(none(1, [3, 3], [1, 2]), None);
            let rows = conv_tile3_rows(target);
            for strides in [[1, 1], [2, 2]] {
                for channels in [1, 16, 17, 32, 33, 64, 256] {
                    for pixels in [1, 400, 401, 1600, 1601, 6399, 6400, 25_599, 25_600] {
                        for filters in [1, 64, 65, 128, 129, 256] {
                            for images in 1..=16 {
                                let row = conv_tile3(
                                    target,
                                    1,
                                    [3, 3],
                                    strides,
                                    channels,
                                    pixels,
                                    filters,
                                    images,
                                )
                                .unwrap();
                                assert!(rows.contains(&row), "{target:?} names {row:?}");
                            }
                        }
                    }
                }
            }
        }
        let probe = ConvTail {
            name: "graph_conv_tile3_probe".to_owned(),
            inputs: vec![TailInput::Conv, TailInput::Channel],
            steps: vec![ChainStep {
                op: ChainOp::Add,
                lhs: ChainSrc::In(0),
                rhs: ChainSrc::In(1),
            }],
        };
        for target in [Target::Sm86, Target::Sm121a] {
            for stride in [1, 2] {
                for filters in [1, 2] {
                    for patch in TILE3_PATCHES {
                        let row = Tile3 {
                            stride,
                            filters,
                            patch,
                        };
                        let plain = conv_tile3_f32(target, row, None, &[]).unwrap();
                        assert_eq!(
                            plain.descriptor.name,
                            format!(
                                "graph_conv_tile3_s{stride}f{filters}p{}{}_f32",
                                patch[0], patch[1]
                            )
                        );
                        let text = plain.image.text();
                        assert!(text.contains("mul.rn.f32") && text.contains("add.rn.f32"));
                        assert!(text.contains("ld.shared.v4.f32"));
                        assert!(
                            !text.contains("fma"),
                            "a product is never fused into its sum"
                        );
                        let fused = conv_tile3_f32(target, row, Some(&probe), &[]).unwrap();
                        assert_eq!(fused.descriptor.name, "graph_conv_tile3_probe");
                        assert!(fused.image.text().contains("tin1"));
                    }
                }
            }
            for (stride, filters, patch) in [
                (3, 1, [2, 2]),
                (1, 4, [2, 2]),
                (1, 1, [4, 4]),
                (1, 1, [1, 1]),
            ] {
                let row = Tile3 {
                    stride,
                    filters,
                    patch,
                };
                assert!(conv_tile3_f32(target, row, None, &[]).is_err());
            }
        }
        // 2 images of 33 filters by 21 x 23 outputs: 2 filter blocks of 32 (two filters a thread) or 3 of 16; tiles of 8 x 8 (3 x 3 of
        // them), of 8 x 16 (3 x 2) or of 4 x 8 (6 x 3)
        let threads = |filters, patch| {
            conv_tile3_threads(
                Tile3 {
                    stride: 1,
                    filters,
                    patch,
                },
                2,
                33,
                21,
                23,
            )
        };
        assert_eq!(threads(2, [2, 2]), 2 * 2 * 3 * 3 * 256);
        assert_eq!(threads(1, [2, 2]), 2 * 3 * 3 * 3 * 256);
        assert_eq!(threads(1, [2, 4]), 2 * 3 * 3 * 2 * 256);
        assert_eq!(threads(1, [1, 2]), 2 * 3 * 6 * 3 * 256);
    }

    /// **Every `f32` Conv kernel builds with a tail under the tail's name, takes the tail's inputs after `out`, and runs a Relu and a Sigmoid step
    /// with the instructions of the plain kernels.**
    ///
    /// **Mutation.** Drop a tail input's pointer, keep the plain name, or emit a chain's Relu with `setp.gt` for `setp.gtu`: an assertion fails.
    #[test]
    fn the_f32_conv_kernels_take_a_tail() {
        let tail = ConvTail {
            name: "graph_conv_tail_probe".to_owned(),
            inputs: vec![TailInput::Conv, TailInput::Channel, TailInput::Scalar],
            steps: vec![
                ChainStep {
                    op: ChainOp::Sigmoid,
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::In(0),
                },
                ChainStep {
                    op: ChainOp::Mul,
                    lhs: ChainSrc::In(0),
                    rhs: ChainSrc::Acc,
                },
                ChainStep {
                    op: ChainOp::Add,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::In(1),
                },
                ChainStep {
                    op: ChainOp::Relu,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::Acc,
                },
                ChainStep {
                    op: ChainOp::Mul,
                    lhs: ChainSrc::Acc,
                    rhs: ChainSrc::In(2),
                },
            ],
        };
        type Build = fn(Target, Option<&ConvTail>, &[Stored]) -> Result<PtxKernel, EmitError>;
        let builders: [Build; 3] = [conv_f32, conv_dense_f32, conv_direct3_f32];
        for target in [Target::Sm86, Target::Sm121a] {
            let pointwise = PointwiseTile::ALL.map(|tile| {
                (
                    conv_pointwise_f32(target, tile, None, &[]).unwrap(),
                    conv_pointwise_f32(target, tile, Some(&tail), &[]).unwrap(),
                )
            });
            let built = builders
                .iter()
                .map(|build| {
                    (
                        build(target, None, &[]).unwrap(),
                        build(target, Some(&tail), &[]).unwrap(),
                    )
                })
                .chain(pointwise);
            for (plain, fused) in built {
                assert_eq!(fused.descriptor.name, "graph_conv_tail_probe");
                assert_ne!(plain.descriptor.name, fused.descriptor.name);
                let (plain_text, text) = (plain.image.text(), fused.image.text());
                assert!(!plain_text.contains("tin1") && !plain_text.contains("setp.gtu.f32"));
                assert!(!text.contains("tin0"), "the Conv's result is no pointer");
                assert!(text.contains("tin1") && text.contains("tin2"));
                assert!(text.contains("setp.gtu.f32"), "the Relu of relu_f32");
                assert!(text.contains(LN2_HI), "the Sigmoid of sigmoid_f32");
            }
        }
    }

    /// The source operands of a PTX line (every operand after the first, braces and the address's brackets stripped).
    fn sources(line: &str) -> Vec<&str> {
        let body = line.trim().trim_end_matches(';');
        let operands = body
            .split_once(char::is_whitespace)
            .map_or("", |(_, rest)| rest);
        let operands = if body.starts_with('@') {
            operands
                .split_once(char::is_whitespace)
                .map_or("", |(_, rest)| rest)
        } else {
            operands
        };
        operands
            .split(',')
            .skip(1)
            .map(|operand| {
                operand
                    .trim()
                    .trim_matches(|c| matches!(c, '{' | '}' | '[' | ']'))
            })
            .collect()
    }

    /// The destination of a PTX line (its first operand, a guard skipped).
    fn destination(line: &str) -> &str {
        let body = line.trim();
        let body = if body.starts_with('@') {
            body.split_once(char::is_whitespace)
                .map_or("", |(_, rest)| rest)
        } else {
            body
        };
        body.split_once(char::is_whitespace)
            .map_or("", |(_, rest)| rest)
            .split(',')
            .next()
            .unwrap_or("")
            .trim()
    }

    /// **Every `binary16` load of `text` is read as a value**: the register each `ld.global.b16` lands in is the source of a
    /// `cvt.f32.f16` (widened exactly), or of a `mov.b32` pair whose register a `min.NaN.f16x2` reads (a matrix unit's operand split
    /// into its terms in its own type). The register of a load that is neither is the error.
    fn every_half_load_is_read(text: &str) -> Result<(), String> {
        let lines: Vec<&str> = text.lines().collect();
        let read_by = |register: &str, op: &str| {
            lines
                .iter()
                .filter(|line| line.contains(op))
                .any(|line| sources(line).contains(&register))
        };
        for load in lines.iter().filter(|line| line.contains("ld.global.b16")) {
            let register = destination(load);
            let split = lines
                .iter()
                .filter(|line| line.contains("mov.b32") && sources(line).contains(&register))
                .any(|pair| read_by(destination(pair), "min.NaN.f16x2"));
            if !read_by(register, "cvt.f32.f16") && !split {
                return Err(register.to_owned());
            }
        }
        Ok(())
    }

    /// **The check of the `binary16` loads finds a load left unread**: a load whose register no `cvt.f32.f16` widens and no split reads
    /// is named; a widened one, a split one and a guarded one pass.
    #[test]
    fn the_half_load_check_names_a_load_left_unread() {
        let widened = "@%p1 ld.global.b16 %rs1, [%rd2];\n\tcvt.f32.f16 %f3, %rs1;";
        assert_eq!(every_half_load_is_read(widened), Ok(()));
        let split = "ld.global.b16 %rs1, [%rd2];\nld.global.b16 %rs2, [%rd3];\nmov.b32 %r4, {%rs1, %rs2};\n\
                     min.NaN.f16x2 %r5, %r4, %r6;";
        assert_eq!(every_half_load_is_read(split), Ok(()));
        let unread = "ld.global.b16 %rs1, [%rd2];\ncvt.f32.f16 %f3, %rs2;";
        assert_eq!(every_half_load_is_read(unread), Err("%rs1".to_owned()));
        let unsplit =
            "ld.global.b16 %rs1, [%rd2];\nmov.b32 %r4, {%rs1, %rs2};\nst.shared.b32 [%rd5], %r4;";
        assert_eq!(every_half_load_is_read(unsplit), Err("%rs1".to_owned()));
    }

    /// **A stored width changes only what it names** (ADR-0045 amendment of 2026-12-02, stored width): every kernel's text at no width,
    /// and at every width `binary32`, is the one text under the old name with no `binary16` global access; at `binary16` the name gains `_s` and
    /// a letter an operand, every `ld.global.b16` lands in a register a `cvt.f32.f16` widens (or a matrix unit's operand split into its terms as `binary16`), the stores clamp to ±65504 keeping a NaN
    /// (`min.NaN.f32`/`max.NaN.f32`) and round by `cvt.rn.f16.f32` before `st.global.b16`; a width past the kernel's activation operands
    /// is refused.
    ///
    /// **Mutation.** Name a `binary16` kernel as its `binary32` one, drop the clamp or its NaN keeping, load a `binary16` operand as
    /// `ld.global.f32`, or let an all-`binary32` slice change the text: an assertion fails.
    #[test]
    fn a_stored_width_changes_only_what_it_names() {
        use super::super::graph_conv_mma::{ConvMmaOperands, ConvMmaTile, conv_mma, matmul_mma};
        type Build<'a> = Box<dyn Fn(&[Stored]) -> Result<PtxKernel, EmitError> + 'a>;
        let tail = ConvTail {
            name: "graph_conv_tail_probe".to_owned(),
            inputs: vec![TailInput::Conv, TailInput::Element],
            steps: vec![ChainStep {
                op: ChainOp::Add,
                lhs: ChainSrc::In(0),
                rhs: ChainSrc::In(1),
            }],
        };
        let target = Target::Sm86;
        let tile3 = conv_tile3_rows(target)[0];
        // a kernel, its activation operands and whether it loads one of them
        let kernels: Vec<(Build<'_>, usize, bool)> = vec![
            (Box::new(|w| conv_f32(target, None, w)), 2, true),
            (Box::new(|w| conv_f32(target, Some(&tail), w)), 3, true),
            (
                Box::new(move |w| conv_tile3_f32(target, tile3, None, w)),
                2,
                true,
            ),
            (
                Box::new(|w| conv_pointwise_f32(target, PointwiseTile::ALL[0], Some(&tail), w)),
                3,
                true,
            ),
            (
                Box::new(|w| conv_split_combine_f32(target, Some(&tail), w)),
                2,
                true,
            ),
            (
                Box::new(|w| conv_depthwise_f32(target, [3, 3], None, w)),
                2,
                true,
            ),
            (Box::new(|w| convtranspose_f32(target, 1, None, w)), 2, true),
            (
                Box::new(|w| {
                    conv_mma(
                        target,
                        ConvMmaOperands::HalfPair,
                        ConvMmaTile::Wide,
                        Some(&tail),
                        w,
                    )
                }),
                3,
                true,
            ),
            (
                Box::new(|w| matmul_mma(target, ConvMmaOperands::Half, None, w)),
                3,
                true,
            ),
            (Box::new(|w| matmul_tiled_f32(target, None, w)), 3, true),
            (Box::new(|w| matmul_f32(target, None, w)), 3, true),
            (
                Box::new(|w| chain_f32(target, "graph_chain_probe", 2, &[], &tail.steps, w)),
                3,
                true,
            ),
            (Box::new(|w| add_f32(target, w)), 3, true),
            (Box::new(|w| gather_f32(target, w)), 2, true),
            (Box::new(|w| concat_copy_f32(target, w)), 2, true),
            (Box::new(|w| sigmoid_f32(target, w)), 2, true),
            (Box::new(|w| globalavgpool_f32(target, w)), 2, true),
            (Box::new(|w| resize_linear_f32(target, w)), 2, true),
            (Box::new(|w| maxpool_f32(target, w)), 2, true),
            (Box::new(|w| softmax_rows_f32(target, w)), 2, true),
            (Box::new(|w| softmax_thread_f32(target, w)), 2, true),
            (Box::new(|w| softmax_f32(target, w)), 2, true),
            (Box::new(|w| layernorm_rows_f32(target, w)), 2, true),
            (Box::new(|w| fill_f32(target, w)), 1, false),
        ];
        // the matrix-unit kernels convert to and from `binary16` in registers at every width: only a global access is a stored width
        let half_access = ["ld.global.b16", "st.global.b16"];
        for (build, operands, loads) in &kernels {
            let plain = build(&[]).unwrap();
            let text = plain.image.text();
            assert!(
                !plain
                    .descriptor
                    .name
                    .rsplit_once("_s")
                    .is_some_and(|(_, letters)| letters.chars().all(|c| c == 'f' || c == 'h')),
                "{}",
                plain.descriptor.name
            );
            for access in half_access {
                assert!(
                    !text.contains(access),
                    "{}: {access}",
                    plain.descriptor.name
                );
            }
            let explicit = build(&vec![Stored::F32; *operands]).unwrap();
            assert_eq!(explicit.descriptor.name, plain.descriptor.name);
            assert_eq!(explicit.image.text(), text, "{}", plain.descriptor.name);
            let half = build(&vec![Stored::F16; *operands]).unwrap();
            let name = &half.descriptor.name;
            assert_eq!(
                *name,
                format!("{}_s{}", plain.descriptor.name, "h".repeat(*operands))
            );
            let text = half.image.text();
            for line in [
                "min.NaN.f32",
                "max.NaN.f32",
                "0f477fe000",
                "0fc77fe000",
                "cvt.rn.f16.f32",
                "st.global.b16",
            ] {
                assert!(text.contains(line), "{name}: {line}");
            }
            if *loads {
                assert!(text.contains("ld.global.b16"), "{name}");
                if let Err(register) = every_half_load_is_read(text) {
                    panic!("{name}: the binary16 load into {register} is never widened or split");
                }
            }
            assert!(matches!(
                build(&vec![Stored::F16; operands + 1]),
                Err(EmitError::BadOperand(_))
            ));
        }
        // a mixed slice names each operand's width in order, a short one every operand (the missing ones `binary32`)
        let mixed = add_f32(target, &[Stored::F16, Stored::F32, Stored::F16]).unwrap();
        assert_eq!(mixed.descriptor.name, "graph_add_f32_shfh");
        let first = sigmoid_f32(target, &[Stored::F16]).unwrap();
        assert_eq!(first.descriptor.name, "graph_sigmoid_f32_shf");
        assert!(
            first.image.text().contains("ld.global.b16")
                && !first.image.text().contains("st.global.b16")
        );
    }
}
