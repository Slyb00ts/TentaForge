// =============================================================================
// File: selftest.rs
// Description: The open-time known-answer tests of the matrix-unit kernels and of the greedy pick.
// Example: selftest::run(device, &kernels)?  // Err names the device and the case that answered wrong
// =============================================================================
//! The matrix-unit products read and write the cooperative tensors' registers through a
//! lane-to-element map. A device whose map is not the one the kernels were written for compiles
//! them and answers wrong. This runs the three kinds of kernel once on inputs whose answers are
//! exact (small multiples of 1/16 against 4-bit weights), compares them with an f64 sum on the
//! host, and refuses the device **by name** when one is off, instead of serving wrong tokens.
//!
//! **The MXFP4 prompt stage** ([`mxfp4_stage`]) decodes codes with a half multiply whose inputs and results include
//! subnormal halves; it is run once under every admitted scale, and a device that stages another weight is refused the
//! same way.
//!
//! **The greedy pick** (`pick_rows_f32`, ABI group 33) runs one fixed threadgroup of
//! `PICK_THREADS` threads a row on every device; [`picks`] refuses a device whose pipeline is
//! narrower, and one whose pick of a few known rows is not `GreedyPickRepr::of_row`, when the
//! kernels are compiled, so no pass refuses for it while serving.

use std::sync::Once;

use crate::device::MetalDevice;
use crate::error::MetalError;
use crate::kernels::{KernelSet, PICK_THREADS, PickKernels};
use crate::shape::{
    AttentionShape, BlockFormat, GemmShape, GemvShape, KvPaging, PICK_RECORD_BYTES, PickRecord,
    PickShape,
};

/// The tile the matrix-unit products use, printed once at open.
const TILE: &str = "16x32x32";

fn half_bits(value: f32) -> u16 {
    // The test values are zero or normal halves (multiples of 1/16 below 64): exact.
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = ((bits >> 13) & 0x3ff) as u16;
    sign | ((exponent as u16) << 10) | mantissa
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn uploaded(device: &MetalDevice, bytes: &[u8]) -> Result<crate::device::MetalBuffer, MetalError> {
    let mut buffer = device.allocate(bytes.len())?;
    buffer.write(bytes)?;
    Ok(buffer)
}

/// Row-major `Q4_K` weights with `d = 1`, `dmin = 0`, every scale 1 and no minimum, so a weight is
/// its 4-bit code: `(3 * row + 7 * column) % 16`. Returns the bytes and the weights.
fn q4_k_matrix(rows: usize, columns: usize) -> (Vec<u8>, Vec<Vec<f32>>) {
    let mut bytes = Vec::new();
    let mut weights = vec![vec![0.0_f32; columns]; rows];
    for (row, weights_row) in weights.iter_mut().enumerate() {
        for block in 0..columns / 256 {
            bytes.extend(0x3c00_u16.to_le_bytes()); // d = 1
            bytes.extend(0_u16.to_le_bytes()); // dmin = 0
            bytes.extend([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]); // scales 1, minimums 0
            let mut qs = [0_u8; 128];
            for element in 0..256 {
                let column = block * 256 + element;
                let code = ((3 * row + 7 * column) % 16) as u8;
                weights_row[column] = f32::from(code);
                // Chunks of 64: the first 32 are the low nibbles of 32 bytes, the next 32 the high.
                let (chunk, within) = (element / 64, element % 64);
                let byte = chunk * 32 + within % 32;
                if within < 32 {
                    qs[byte] |= code;
                } else {
                    qs[byte] |= code << 4;
                }
            }
            bytes.extend(qs);
        }
    }
    (bytes, weights)
}

fn refused(device: &MetalDevice, case: &str, detail: String) -> MetalError {
    MetalError::MatrixUnitSelfTest {
        device: device.identity().name.clone(),
        case: case.to_owned(),
        detail,
    }
}

fn product(
    device: &MetalDevice,
    kernels: &KernelSet,
    case: &str,
    tokens: usize,
    rows: usize,
    columns: usize,
    prompt: bool,
) -> Result<(), MetalError> {
    let (bytes, weights) = q4_k_matrix(rows, columns);
    let input: Vec<f32> = (0..tokens * columns)
        .map(|at| ((at * 5 + at / columns * 3) % 33) as f32 / 16.0 - 1.0)
        .collect();
    let weights_buffer = uploaded(device, &bytes)?;
    let source = uploaded(device, &floats(&input))?;
    let mut half = device.allocate(tokens * columns * 2)?;
    device.run(&[kernels.convert_f16(
        u32::try_from(tokens * columns).map_err(|_| refused(device, case, "too large".into()))?,
        &source,
        &mut half,
    )?])?;
    let mut output = uploaded(device, &floats(&vec![f32::NAN; tokens * rows]))?;
    let (t, r, c) = (tokens as u32, rows as u32, columns as u32);
    if prompt {
        let shape = GemmShape::new(BlockFormat::Q4K, t, r, c)?.with_group_shift(0)?;
        device.run(&[kernels.gemm_mpp_f16(shape, &weights_buffer, &half, &mut output)?])?;
    } else {
        let shape = GemvShape::new(BlockFormat::Q4K, r, c)?.with_group_shift(0)?;
        device.run(&[kernels.gemv_nax_decode(shape, t, &weights_buffer, &half, &mut output)?])?;
    }
    let got = read(output.as_bytes());
    for token in 0..tokens {
        for row in 0..rows {
            let mut want = 0.0_f64;
            let mut magnitude = 0.0_f64;
            for column in 0..columns {
                let term =
                    f64::from(weights[row][column]) * f64::from(input[token * columns + column]);
                want += term;
                magnitude += term.abs();
            }
            let value = got[token * rows + row];
            if !value.is_finite() || (f64::from(value) - want).abs() > 1e-4 * magnitude + 1e-4 {
                return Err(refused(
                    device,
                    case,
                    format!("token {token} row {row} is {value}, the sum is {want}"),
                ));
            }
        }
    }
    Ok(())
}

/// **The MXFP4 prompt stage under every scale the transcoder admits** (`MXFP4_EXACT_SCALES`, 104..=128): the stage
/// decodes four codes at once with one half multiply of a code's half, a subnormal half for the codes of magnitude 0.5,
/// by the scale as a normal half, and the weights of the smallest scales are subnormal halves. A device that flushed or
/// rounded a subnormal half would stage another weight and serve it, so it is refused here by name. One row a scale
/// (25 rows), every code at every 16 columns of 256, read by one-hot token rows: token `t`'s output is the staged
/// weight of column `t`, which must be the code's value times `2^(scale - 127)` exactly.
fn mxfp4_stage(device: &MetalDevice, kernels: &KernelSet) -> Result<(), MetalError> {
    const STEP_BYTES: usize = 136;
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let case = "prompt product MXFP4 every code under scales 104..=128";
    let (rows, columns) = (25_usize, 256_usize);
    let tokens = columns;
    if !kernels.mpp_gemm_serves(BlockFormat::Mxfp4, tokens as u32, columns as u32) {
        return Ok(());
    }
    let mut bytes = vec![0_u8; rows * STEP_BYTES];
    let mut want = vec![0.0_f32; rows * columns];
    for row in 0..rows {
        let scale = 104 + row as u8;
        let at = row * STEP_BYTES;
        bytes[at..at + 8].fill(scale);
        for element in 0..columns {
            let code = ((element + element / 16) % 16) as u8;
            // element 16 g + 8 h + 4 q + j: nibble q of byte j of the code word at 8 + 64 h + 4 g
            let (g, e) = (element / 16, element % 16);
            let (h, q, j) = (e / 8, e % 8 / 4, e % 4);
            bytes[at + 8 + 64 * h + 4 * g + j] |= code << (4 * q);
            let magnitude =
                MAGNITUDES[usize::from(code & 7)] * 2.0_f32.powi(i32::from(scale) - 127);
            want[row * columns + element] = if code & 8 == 0 { magnitude } else { -magnitude };
        }
    }
    let one_hot: Vec<f32> = (0..tokens * columns)
        .map(|at| {
            if at / columns == at % columns {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let weights = uploaded(device, &bytes)?;
    let source = uploaded(device, &floats(&one_hot))?;
    let mut half = device.allocate(tokens * columns * 2)?;
    device.run(&[kernels.convert_f16((tokens * columns) as u32, &source, &mut half)?])?;
    let mut output = uploaded(device, &floats(&vec![f32::NAN; tokens * rows]))?;
    let shape = GemmShape::new(
        BlockFormat::Mxfp4,
        tokens as u32,
        rows as u32,
        columns as u32,
    )?
    .with_group_shift(0)?;
    device.run(&[kernels.gemm_mpp_f16(shape, &weights, &half, &mut output)?])?;
    let got = read(output.as_bytes());
    for token in 0..tokens {
        for row in 0..rows {
            let (value, expected) = (got[token * rows + row], want[row * columns + token]);
            // `==`: a code of minus zero reads as zero after the sum with the other columns' zeros
            if value != expected {
                return Err(refused(
                    device,
                    case,
                    format!(
                        "scale {} column {token} is {value:e}, the weight is {expected:e}",
                        104 + row
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Attention over a paged half cache: 4 query heads over 2 KV heads of width 64, 20 rows after 40
/// positions, against the f64 softmax of the same values. The kernel rounds the probabilities to
/// half before the value product, so the bound is the half operand's.
fn attention(device: &MetalDevice, kernels: &KernelSet) -> Result<(), MetalError> {
    let case = "attention 4/2x64, 20 rows after 40";
    let (query_heads, kv_heads, width, tokens, history, block) =
        (4_u32, 2_u32, 64_u32, 20_u32, 40_u32, 16_u32);
    let scale = 0.125_f32;
    let positions = history + tokens;
    let row_elements = kv_heads * width;
    let blocks = positions.div_ceil(block);
    let paging = KvPaging::new(row_elements, block, blocks)?;
    let shape = AttentionShape::new(query_heads, kv_heads, width, tokens, history, scale)?;
    let value = |salt: usize, at: usize| ((at * salt + at / 7) % 17) as f32 / 8.0 - 1.0;
    let query: Vec<f32> = (0..(tokens * query_heads * width) as usize)
        .map(|at| value(5, at))
        .collect();
    let keys: Vec<f32> = (0..(positions * row_elements) as usize)
        .map(|at| value(3, at))
        .collect();
    let values: Vec<f32> = (0..(positions * row_elements) as usize)
        .map(|at| value(11, at))
        .collect();
    let table: Vec<u32> = (0..paging.table_entries(positions)).collect();
    let cache = |rows: &[f32]| -> Vec<u8> {
        let mut bytes: Vec<u8> = rows
            .iter()
            .flat_map(|value| half_bits(*value).to_le_bytes())
            .collect();
        bytes.resize(paging.key_cache_bytes().max(paging.value_cache_bytes()), 0);
        bytes
    };
    let table_buffer = uploaded(
        device,
        &table
            .iter()
            .flat_map(|e| e.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    let (key_buffer, value_buffer) = (
        uploaded(device, &cache(&keys))?,
        uploaded(device, &cache(&values))?,
    );
    let query_buffer = uploaded(device, &floats(&query))?;
    let mut output = uploaded(device, &floats(&vec![f32::NAN; query.len()]))?;
    device.run(&[kernels.attention_paged(
        shape,
        paging,
        &query_buffer,
        &table_buffer,
        (&key_buffer, &value_buffer),
        &mut output,
    )?])?;
    let got = read(output.as_bytes());
    let group = (query_heads / kv_heads) as usize;
    for row in 0..tokens as usize {
        for head in 0..query_heads as usize {
            let kv = head / group;
            let attended = history as usize + row + 1;
            let q =
                &query[(row * query_heads as usize + head) * width as usize..][..width as usize];
            let scores: Vec<f64> = (0..attended)
                .map(|position| {
                    let k = &keys[position * row_elements as usize + kv * width as usize..]
                        [..width as usize];
                    f64::from(scale)
                        * q.iter()
                            .zip(k)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                })
                .collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            for element in 0..width as usize {
                let want: f64 = (0..attended)
                    .map(|position| {
                        weights[position]
                            * f64::from(
                                values[position * row_elements as usize
                                    + kv * width as usize
                                    + element],
                            )
                    })
                    .sum::<f64>()
                    / total;
                let at = (row * query_heads as usize + head) * width as usize + element;
                if !got[at].is_finite() || (f64::from(got[at]) - want).abs() > 5e-3 {
                    return Err(refused(
                        device,
                        case,
                        format!(
                            "row {row} head {head} element {element} is {}, the softmax gives {want}",
                            got[at]
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The kernel the pick checks name.
const PICK_KERNEL: &str = "pick_rows_f32";

/// **Whether a pick pipeline of `maximum` threads a threadgroup runs on the device `device`**: the
/// kernel's one threadgroup width, or the refusal that names the device and why.
fn pick_width_admitted(device: &str, maximum: usize) -> Result<(), MetalError> {
    if maximum >= PICK_THREADS {
        return Ok(());
    }
    Err(MetalError::KernelSelfTest {
        device: device.to_owned(),
        kernel: PICK_KERNEL,
        detail: format!(
            "needs threadgroups of {PICK_THREADS} threads and the pipeline allows {maximum}"
        ),
    })
}

/// **The pick's open-time check**: the pipeline holds the kernel's threadgroup, and five known
/// rows in one dispatch (a tie, both zeros with the first the pick, a NaN that never wins, a row of
/// nothing but NaN, and a row of 3,000 whose maximum sits past the first thread stride) answer
/// `GreedyPickRepr::of_row` in all 16 bytes. A device that fails either is refused by name, on
/// stderr and as the typed error.
pub(crate) fn picks(device: &MetalDevice, kernels: &PickKernels) -> Result<(), MetalError> {
    let name = device.identity().name.clone();
    let refuse = |error: MetalError| {
        eprintln!("tenta metal refuses this device: {error}");
        error
    };
    pick_width_admitted(&name, kernels.pick_rows_threads()).map_err(refuse)?;
    const WIDTH: usize = 3_000;
    let mut rows = vec![f32::NEG_INFINITY; 5 * WIDTH];
    let mut set = |row: usize, at: usize, value: f32| rows[row * WIDTH + at] = value;
    set(0, 7, 5.0);
    set(0, 2_048, 5.0);
    set(1, 1_030, -0.0);
    set(1, 2_100, 0.0);
    set(2, 3, f32::NAN);
    set(2, 1_500, 2.0);
    for at in 0..WIDTH {
        set(3, at, f32::NAN);
    }
    set(4, 2_999, 1.0);
    let values = uploaded(device, &floats(&rows))?;
    let order: [u32; 5] = [3, 0, 4, 1, 2];
    let indices = uploaded(
        device,
        &order
            .iter()
            .flat_map(|row| row.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let shape = PickShape::new(5, WIDTH as u32, PickRecord::Whole)?;
    let mut records = device.allocate(shape.output_bytes())?;
    device.run(&[kernels.pick_rows_f32(shape, &values, &indices, &mut records)?])?;
    for (record, &row) in records
        .as_bytes()
        .as_chunks::<PICK_RECORD_BYTES>()
        .0
        .iter()
        .zip(&order)
    {
        let at = row as usize * WIDTH;
        let want = tenta_device::plugin::repr::GreedyPickRepr::of_row(&rows[at..at + WIDTH]);
        let want: Vec<u8> = [want.token, want.candidates, want.value, want.reserved]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        if record.as_slice() != want.as_slice() {
            return Err(refuse(MetalError::KernelSelfTest {
                device: name,
                kernel: PICK_KERNEL,
                detail: format!(
                    "answers row {row} of the known rows with {record:?}, the rule gives {want:?}"
                ),
            }));
        }
    }
    Ok(())
}

/// Runs the known-answer cases and, the first time in the process, says which path is active.
pub(crate) fn run(device: &MetalDevice, kernels: &KernelSet) -> Result<(), MetalError> {
    // Every case runs, so the operator is told all that answer wrong, not the first.
    let results = [
        product(
            device,
            kernels,
            "prompt product Q4_K 33 tokens x 70 rows x 512",
            33,
            70,
            512,
            true,
        ),
        product(
            device,
            kernels,
            "decode product Q4_K 5 tokens x 40 rows x 256",
            5,
            40,
            256,
            false,
        ),
        attention(device, kernels),
        mxfp4_stage(device, kernels),
    ];
    let mut wrong = Vec::new();
    for result in results {
        match result {
            Ok(()) => {}
            Err(MetalError::MatrixUnitSelfTest { case, detail, .. }) => {
                wrong.push((case, detail));
            }
            Err(other) => return Err(other),
        }
    }
    if !wrong.is_empty() {
        let error = MetalError::MatrixUnitSelfTest {
            device: device.identity().name.clone(),
            case: wrong
                .iter()
                .map(|(case, _)| case.as_str())
                .collect::<Vec<_>>()
                .join("; "),
            detail: wrong
                .iter()
                .map(|(_, detail)| detail.as_str())
                .collect::<Vec<_>>()
                .join("; "),
        };
        // The refusal travels as a typed error, and the operator reads it here too: the layers
        // above report a sealed model as invalid without the device's text.
        eprintln!("tenta metal refuses this device: {error}");
        return Err(error);
    }
    if tenta_device::startup_output::compact() {
        return Ok(());
    }
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        eprintln!(
            "tenta metal matrix-unit path active, tile={TILE}, operand layout={}, device={}, self-test ok",
            if kernels.hand_layout() { "hand-mapped runs" } else { "the device's own maps" },
            device.identity().name
        );
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::error::MetalError;

    /// **A pick pipeline narrower than the kernel's threadgroup refuses the device by name, with
    /// the reason**, and one as wide passes; no device is needed.
    ///
    /// **Mutation.** Shrink the threadgroup to the pipeline's width instead of refusing, or drop the
    /// device's name or the widths from the text: this fails.
    #[test]
    fn a_pick_pipeline_narrower_than_its_threadgroup_refuses_the_device_by_name() {
        assert!(super::pick_width_admitted("Apple M5 Max", super::PICK_THREADS).is_ok());
        let refusal = super::pick_width_admitted("Apple M9 Test", 512).expect_err("refused");
        assert!(matches!(
            refusal,
            MetalError::KernelSelfTest {
                kernel: "pick_rows_f32",
                ..
            }
        ));
        let text = refusal.to_string();
        for part in [
            "Apple M9 Test",
            "is refused",
            "pick_rows_f32",
            "1024",
            "512",
        ] {
            assert!(text.contains(part), "{part:?} is in {text:?}");
        }
    }

    /// **The refusal's text names the device, every case, the detail and the family served**; the
    /// plugin path collapses the typed error into INVALID, so `run` also writes this text to the
    /// operator's stderr before returning it.
    #[test]
    fn the_refusal_names_the_device_every_case_and_what_is_served() {
        let text = MetalError::MatrixUnitSelfTest {
            device: "Apple M4".to_owned(),
            case: "prompt product; decode product".to_owned(),
            detail: "token 0 row 0 is 40.875, the sum is -18; row 3 is 0, the sum is 5".to_owned(),
        }
        .to_string();
        for part in [
            "Apple M4",
            "prompt product; decode product",
            "token 0 row 0 is 40.875",
            "M5-class (NAX) GPUs only",
        ] {
            assert!(text.contains(part), "{part:?} is in {text:?}");
        }
    }
}
