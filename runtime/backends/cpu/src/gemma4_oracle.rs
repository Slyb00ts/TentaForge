// =============================================================================
// File: gemma4_oracle.rs
// Description: The Gemma 4 oracle's integer product opened to the other backends' tests: the activation quantiser to Q8 blocks of 32 and the Q4_0 product, the very functions the CPU Gemma 4 engine computes with (ADR-0016 amendment of 2026-12-02, decision 9).
// Example: let answers = tenta_backend_cpu::gemma4_oracle::q4_0_product(&plane, rows, columns, &inputs, count)?;
// =============================================================================

//! A GPU backend's `Q4_0` product is held to these bits on its card. Nothing here is a second definition: each function
//! calls the engine's own quantiser ([`crate::encoder_int::Activations::quantise`]) and its own product
//! ([`crate::encoder_int::product_group`]) over a plane of the file's blocks.

use crate::encoder_int::{
    Activations, IntFormat, Job, PlaneGeometry, Q4_0_STEP_BYTES, product_group,
};
use std::io;
use tenta_core_types::encoding_code::Q4_0_SOURCE;

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// **The activation blocks a `Q4_0` product reads**: `rows` rows of `columns` values (a multiple of 32) quantised in
/// blocks of 32, the codes row-major and one scale a block (the largest magnitude over 127; a code is the value times
/// 127 over that magnitude, rounded to nearest even).
///
/// # Errors
/// A geometry that is not whole blocks, or a block whose largest magnitude is not finite.
pub fn q8_blocks(inputs: &[f32], rows: usize, columns: usize) -> io::Result<(Vec<i8>, Vec<f32>)> {
    let activations = Activations::quantise(inputs, rows, columns, IntFormat::Q8)?;
    Ok((activations.q, activations.scale))
}

/// **The `Q4_0` product of the Gemma 4 engine**: `plane` is `rows` rows of `columns` columns (a multiple of 256) in the
/// file's 18-byte blocks, row-major; the answers are token-major, `count` rows of `rows` values.
///
/// # Errors
/// A plane or input of another size, a block scale that is not finite, or an activation block that is not finite.
pub fn q4_0_product(
    plane: &[u8],
    rows: usize,
    columns: usize,
    inputs: &[f32],
    count: usize,
) -> io::Result<Vec<f32>> {
    if columns == 0
        || !columns.is_multiple_of(256)
        || plane.len() != rows * columns / 256 * Q4_0_STEP_BYTES
    {
        return Err(invalid(
            "a Q4_0 plane is whole 256-column steps of its rows",
        ));
    }
    let geometry = PlaneGeometry {
        encoding: Q4_0_SOURCE,
        rows,
        padding: 0,
        columns,
        block_bytes: Q4_0_STEP_BYTES,
        length: plane.len() as u64,
        offset: 0,
    };
    let activations = Activations::quantise(inputs, count, columns, IntFormat::Q8)?;
    let mut out = vec![0.0_f32; count * rows];
    let job = Job::over(&geometry, plane, 0, rows, &activations, &mut out, None)?;
    product_group(&[job])?;
    Ok(out)
}
