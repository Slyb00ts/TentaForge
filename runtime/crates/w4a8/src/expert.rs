// =============================================================================
// File: expert.rs
// Description: One routed expert (§7 of the definition), `y = Down(Q8B32(silu(Gate·x) ⊙ Up·x))`, for a run of rows sharing the expert, the unit's planes read once for all of them; its shape, its checked planes and the scratch a caller allocates once.
// Example: let unit = Expert::from_unit(&bytes, shape)?; expert(isa, &unit, &x.rows(0..n)?, &mut scratch, &mut y)?;
// =============================================================================

//! **The unit.** An expert unit (ADR-0068 §4.1) is the gate-and-up plane, `2I × H` with the `I`
//! gate rows first (the export's `gate_up` pair), then the down plane, `H × I`, both in the
//! `mxfp4-unit-r16` layout, the whole padded to 4 KiB pages ([`crate::unit_bytes`]). The chain for
//! `n` rows: one product over the gate-and-up plane for all `n` (the plane read once), the gated SiLU
//! of each row's `I` pairs, `Q8B32` of each row's `a` (`I/32` blocks), one product over the down
//! plane for all `n`. Each row's `y` is the definition's function of that row alone.

use tenta_cpu_simd::Isa;

use crate::activation::{ActivationRows, QuantizedRows};
use crate::layout::{Mxfp4Plane, plane_bytes};
use crate::product::{KernelPath, product_on};
use crate::silu::gated_silu;
use crate::{W4a8Error, blocks_of};

/// An expert's widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    /// The residual width `H` (the input and output length): 2,560 for Qwen3.8-Flash-Next.
    pub hidden: usize,
    /// The intermediate width `I`: 640 for Qwen3.8-Flash-Next's routed and shared experts.
    pub intermediate: usize,
}

impl ExpertShape {
    /// Qwen3.8-Flash-Next's routed (and shared) expert.
    pub const FLASH_NEXT: ExpertShape = ExpertShape {
        hidden: 2560,
        intermediate: 640,
    };
}

/// **An expert's two checked planes.**
#[derive(Clone, Copy, Debug)]
pub struct Expert<'a> {
    gate_up: Mxfp4Plane<'a>,
    down: Mxfp4Plane<'a>,
    shape: ExpertShape,
}

impl<'a> Expert<'a> {
    /// The expert of two admitted planes.
    ///
    /// # Errors
    ///
    /// Planes whose shapes are not `2I × H` and `H × I`.
    pub fn new(gate_up: Mxfp4Plane<'a>, down: Mxfp4Plane<'a>) -> Result<Expert<'a>, W4a8Error> {
        let shape = ExpertShape {
            hidden: gate_up.columns(),
            intermediate: down.columns(),
        };
        if gate_up.rows() != 2 * shape.intermediate || down.rows() != shape.hidden {
            return Err(W4a8Error::Shape {
                what: "an expert's planes are not 2I × H and H × I",
            });
        }
        Ok(Expert {
            gate_up,
            down,
            shape,
        })
    }

    /// The expert of a unit's bytes (the gate-and-up plane, then the down plane, then the pad).
    ///
    /// # Errors
    ///
    /// A refused shape, bytes shorter than the two planes, or a plane refused by [`Mxfp4Plane::new`].
    pub fn from_unit(bytes: &'a [u8], shape: ExpertShape) -> Result<Expert<'a>, W4a8Error> {
        blocks_of(shape.hidden)?;
        blocks_of(shape.intermediate)?;
        let gate_up_bytes = plane_bytes(2 * shape.intermediate, shape.hidden)?;
        let down_bytes = plane_bytes(shape.hidden, shape.intermediate)?;
        let gate_up = bytes.get(..gate_up_bytes).ok_or(W4a8Error::Length {
            what: "the unit",
            got: bytes.len(),
            needed: gate_up_bytes + down_bytes,
        })?;
        let down =
            bytes
                .get(gate_up_bytes..gate_up_bytes + down_bytes)
                .ok_or(W4a8Error::Length {
                    what: "the unit",
                    got: bytes.len(),
                    needed: gate_up_bytes + down_bytes,
                })?;
        Expert::new(
            Mxfp4Plane::new(gate_up, 2 * shape.intermediate, shape.hidden)?,
            Mxfp4Plane::new(down, shape.hidden, shape.intermediate)?,
        )
    }

    /// The widths.
    #[must_use]
    pub const fn shape(&self) -> ExpertShape {
        self.shape
    }

    /// The gate-and-up plane.
    #[must_use]
    pub const fn gate_up(&self) -> &Mxfp4Plane<'a> {
        &self.gate_up
    }

    /// The down plane.
    #[must_use]
    pub const fn down(&self) -> &Mxfp4Plane<'a> {
        &self.down
    }
}

/// **What one expert call needs besides its operands**, allocated once for up to `rows` rows.
#[derive(Clone, Debug)]
pub struct ExpertScratch {
    gate_up: Vec<f32>,
    gated: Vec<f32>,
    a: QuantizedRows,
    rows: usize,
    shape: ExpertShape,
}

impl ExpertScratch {
    /// Room for `rows` rows of an expert of `shape`.
    ///
    /// # Errors
    ///
    /// No row, a refused shape, or a size past `usize`.
    pub fn new(shape: ExpertShape, rows: usize) -> Result<ExpertScratch, W4a8Error> {
        blocks_of(shape.hidden)?;
        let a = QuantizedRows::new(rows, shape.intermediate)?;
        let gate_up = rows
            .checked_mul(2 * shape.intermediate)
            .ok_or(W4a8Error::Overflow)?;
        Ok(ExpertScratch {
            gate_up: vec![0.0; gate_up],
            gated: vec![0.0; shape.intermediate],
            a,
            rows,
            shape,
        })
    }
}

/// **`y = X_e(q_x, d_x)` for every row of `x`** into `y` (`x.rows() × H`, row-major), on the CPU's
/// best kernels.
///
/// # Errors
///
/// An input whose width is not `H`, more rows than the scratch holds, a scratch of another shape,
/// or an output of the wrong length.
pub fn expert(
    isa: Isa,
    unit: &Expert<'_>,
    x: &ActivationRows<'_>,
    scratch: &mut ExpertScratch,
    y: &mut [f32],
) -> Result<(), W4a8Error> {
    expert_on(isa, KernelPath::Auto, unit, x, scratch, y)
}

/// [`expert`] with its products on a named kernel (the equality tests and the benchmark; the SiLU
/// runs on the best fused level, which every level answers the same).
///
/// # Errors
///
/// As [`expert`], and a path this CPU does not run.
pub fn expert_on(
    isa: Isa,
    path: KernelPath,
    unit: &Expert<'_>,
    x: &ActivationRows<'_>,
    scratch: &mut ExpertScratch,
    y: &mut [f32],
) -> Result<(), W4a8Error> {
    crate::check_float_mode()?;
    let shape = unit.shape;
    let rows = x.rows();
    if scratch.shape != shape {
        return Err(W4a8Error::Shape {
            what: "a scratch cut for another expert shape",
        });
    }
    if rows > scratch.rows {
        return Err(W4a8Error::Shape {
            what: "more rows than the expert scratch holds",
        });
    }
    let needed = rows * shape.hidden;
    if y.len() != needed {
        return Err(W4a8Error::Length {
            what: "the expert's output",
            got: y.len(),
            needed,
        });
    }
    let inter = shape.intermediate;
    let gate_up = scratch
        .gate_up
        .get_mut(..rows * 2 * inter)
        .ok_or(W4a8Error::Overflow)?;
    product_on(
        isa,
        path,
        &unit.gate_up,
        x,
        0..unit.gate_up.groups(),
        gate_up,
    )?;
    for (r, pair) in gate_up.chunks_exact(2 * inter).enumerate() {
        let (g, u) = pair.split_at(inter);
        gated_silu(isa, g, u, &mut scratch.gated)?;
        scratch.a.quantize(r, &scratch.gated)?;
    }
    let a = scratch.a.rows(0..rows)?;
    product_on(isa, path, &unit.down, &a, 0..unit.down.groups(), y)
}
