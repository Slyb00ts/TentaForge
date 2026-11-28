// =============================================================================
// File: matrix-accumulation-probe.rs
// Description: Diagnostic: how this device's matrix unit accumulates one K tile — crafted
//              cases and a fixed pseudo-random stream, printed as bits and as one hash.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example matrix-accumulation-probe
// =============================================================================
//! **Diagnostic, not a gate result.** Run it on every Apple GPU family and compare the lines: the
//! engine's own order over K is the same on all of them (a test holds that), so a line that differs
//! between devices is the hardware tile's accumulation, not ours. Each crafted row is a product of
//! 256 columns (one resident BF16 step) with all weights 1.0 and the half inputs below; every
//! partial sum is exact in float except where the unit rounds, so the answer's bits name the
//! unit's behaviour:
//!
//! * `big-first`: 2048 then 255 × 2⁻¹³ (each a tie against 2048's float ulp 2⁻¹²): a sequential
//!   float sum stays at 2048, a tree or a wider accumulator gains the smalls.
//! * `big-last`: the same inputs, the 2048 in the last column.
//! * `big-mid`: the 2048 in column 128.
//! * `cancel`: +2048, 255 × 2⁻¹³, then −2048 in the last column: what survives the cancellation.
//! * `pairs`: 2¹¹ + 2⁻¹² repeated (every pair exact): the sum has no rounding if the unit keeps
//!   the low bit.

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::MetalDevice;
use tenta_backend_apple_gpu::error::MetalError;
use tenta_backend_apple_gpu::kernels::KernelSet;
use tenta_backend_apple_gpu::shape::{BlockFormat, GemvShape};

const COLUMNS: usize = 256;
const ROWS: usize = 32;
const ONE_BF16: u16 = 0x3f80;
const HALF_2048: u16 = 0x6800;
const HALF_NEG_2048: u16 = 0xe800;
const HALF_2_NEG_13: u16 = 0x0800;
const HALF_2_NEG_12: u16 = 0x0c00;

fn main() -> ExitCode {
    match probe() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("matrix-accumulation-probe: {error}");
            ExitCode::FAILURE
        }
    }
}

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
}

fn probe() -> Result<(), MetalError> {
    let device = MetalDevice::open_default()?;
    println!("device name=\"{}\"", device.identity().name);
    let kernels = KernelSet::compile(&device)?;
    let shape = GemvShape::new(BlockFormat::Bf16, ROWS as u32, COLUMNS as u32)?;

    // Crafted rows: (name, half input columns). Every weight is 1.0.
    let mut cases: Vec<(&str, Vec<u16>)> = Vec::new();
    let smalls = |at: usize, big: u16| {
        let mut row = vec![HALF_2_NEG_13; COLUMNS];
        row[at] = big;
        row
    };
    cases.push(("big-first", smalls(0, HALF_2048)));
    cases.push(("big-mid", smalls(COLUMNS / 2, HALF_2048)));
    cases.push(("big-last", smalls(COLUMNS - 1, HALF_2048)));
    let mut cancel = smalls(0, HALF_2048);
    cancel[COLUMNS - 1] = HALF_NEG_2048;
    cases.push(("cancel", cancel));
    let mut pairs = vec![HALF_2_NEG_12; COLUMNS];
    for column in (0..COLUMNS).step_by(2) {
        pairs[column] = HALF_2048;
    }
    cases.push(("pairs", pairs));

    // One matrix, one input per product: row r of the crafted weights is all ones and the input
    // is the case's, so each case is its own one-token product against ones.
    let mut weights = device.allocate(shape.weight_bytes())?;
    for pair in weights.as_bytes_mut().as_chunks_mut::<2>().0 {
        pair.copy_from_slice(&ONE_BF16.to_le_bytes());
    }
    let mut results: Vec<(String, f32)> = Vec::new();
    for (name, columns) in &cases {
        results.push((
            name.to_string(),
            product(&device, &kernels, shape, &weights, columns)?[0],
        ));
    }

    // A fixed pseudo-random stream: random BF16 weights, random half inputs of similar scale.
    let mut generator = Lcg(0x5eed_acc0);
    let mut stream = device.allocate(shape.weight_bytes())?;
    for pair in stream.as_bytes_mut().as_chunks_mut::<2>().0 {
        let sign = (generator.next() & 1) as u16;
        let exponent = 0x76 + (generator.next() % 12) as u16;
        let mantissa = (generator.next() & 0x7f) as u16;
        pair.copy_from_slice(&((sign << 15) | (exponent << 7) | mantissa).to_le_bytes());
    }
    let input: Vec<u16> = (0..COLUMNS)
        .map(|_| {
            let sign = (generator.next() & 1) as u16;
            let exponent = 10 + (generator.next() % 10) as u16;
            let mantissa = (generator.next() & 0x3ff) as u16;
            (sign << 15) | (exponent << 10) | mantissa
        })
        .collect();
    let answers = product(&device, &kernels, shape, &stream, &input)?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for answer in &answers {
        for byte in answer.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    for (name, value) in &results {
        println!("ACCUM {name} {:#010x} ({value})", value.to_bits());
    }
    println!("ACCUM random-stream-hash {hash:#018x}");
    Ok(())
}

/// The 32 rows' answers of one token whose half input is `input`.
fn product(
    device: &MetalDevice,
    kernels: &KernelSet,
    shape: GemvShape,
    weights: &tenta_backend_apple_gpu::device::MetalBuffer,
    input: &[u16],
) -> Result<Vec<f32>, MetalError> {
    let mut half = device.allocate(COLUMNS * 2)?;
    for (pair, bits) in half
        .as_bytes_mut()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(input)
    {
        pair.copy_from_slice(&bits.to_le_bytes());
    }
    let mut output = device.allocate(ROWS * 4)?;
    device.run(&[kernels.gemv_nax_decode(shape, 1, weights, &half, &mut output)?])?;
    Ok(output
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}
