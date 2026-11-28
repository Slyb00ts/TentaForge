// =============================================================================
// File: gemm.rs
// Description: Q4_K by Q8_1 matrix product on INT8 WMMA, the prefill counterpart of the decode vector path.
// Example: NativeQ4GemmRunner::new()?.run(&weights, &activations, rows, columns, tokens)
// =============================================================================

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::Emitter;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::time::{Duration, Instant};

/// Rows one workgroup covers: two row groups of four waves, each wave holding two 16-row tiles.
///
/// A workgroup reads every weight row and every token of its tile once, so the bytes it moves are
/// `rows * 144 + tokens * 48` for one 256-element step. That is smallest per multiply-accumulate
/// when the tile holds three times as many tokens as rows, which is why the eight waves are
/// arranged two along rows and four along tokens rather than eight along rows.
pub const GEMM_ROWS_PER_WORKGROUP: usize = 64;
/// Tokens one workgroup covers. Each wave owns a square 32-row by 32-token block.
pub const GEMM_TOKENS_PER_TILE: usize = 128;
/// Bytes of the prefill activation record for one 32-element block.
///
/// Layout: scale, the exact integer sum of the first sixteen quantized values, the sum of the
/// second sixteen, four bytes of padding, then the thirty-two quantized bytes. Two half sums
/// rather than one because Q6_K carries a scale every sixteen elements while Q4_K carries one
/// every thirty-two, and a Q4_K consumer recovers its sum with a single add. The padding puts
/// the quantized bytes on a sixteen-byte boundary.
pub const PREFILL_BLOCK_BYTES: usize = 48;
/// Workgroup LDS holding the decoded scale and minimum planes of eight waves.
const GEMM_GROUP_SEGMENT_BYTES: u32 = 16_384;
/// Bytes of one Q4_K super-block row step: eight scales, eight minima and 128 packed nibbles.
pub const Q8_0_BLOCK_BYTES: usize = 34;
const Q4_BLOCK_BYTES: usize = 144;
/// Bytes of one Q6_K super-block row step: 128 low nibbles, 64 upper-bit bytes, 16 scales, one scale.
pub const Q6_BLOCK_BYTES: usize = 210;

/// Which quantized weight format the resident matrix kernel decodes, and in which arithmetic.
///
/// The two integer variants consume the packed prefill record; the half-precision variant folds
/// the scale into the matrix operand and consumes plain half-precision activations instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixWeightFormat {
    Q4K,
    Q6K,
    Q4KHalf,
    Q6KHalf,
    /// `Q8_0` supplied as separate logical planes, packed into the resident stream expected by the
    /// kernel rather than the unaligned thirty-four-byte stored blocks.
    Q8_0Half,
    /// The `Q4_K` half-precision product at a **thirty-two**-token tile, which is what a batched
    /// decode step of a few requests runs on. Same program shape, half the width.
    Q4KHalfT32,
    /// The same at **sixteen**. It answered wrongly until `TF-P02-052` found the load barrier
    /// counted from the row tile rather than from the token tile, and repaired it.
    Q4KHalfT16,
    /// The `Q6_K` half-precision product at **thirty-two** and at **sixteen** tokens. A layer's
    /// projections are a mix of the two quantisations, so a batch narrows on both or on neither.
    Q6KHalfT32,
    Q6KHalfT16,
    /// The `Q5_K` half-precision product at the wide, thirty-two and sixteen-token tiles
    /// (TF-P02-079): the `Q4_K` program body with the fifth bit placed beside each nibble.
    Q5KHalf,
    Q5KHalfT32,
    Q5KHalfT16,
}

impl MatrixWeightFormat {
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K | Self::Q4KHalf | Self::Q4KHalfT32 | Self::Q4KHalfT16 => Q4_BLOCK_BYTES,
            Self::Q6K | Self::Q6KHalf | Self::Q6KHalfT32 | Self::Q6KHalfT16 => Q6_BLOCK_BYTES,
            Self::Q8_0Half => Q8_0_BLOCK_BYTES,
            Self::Q5KHalf | Self::Q5KHalfT32 | Self::Q5KHalfT16 => super::qwen::GEMM_Q5_BLOCK_BYTES,
        }
    }

    /// **Rows one workgroup covers, read from the one place the program's own is declared.**
    ///
    /// These were literals, and for the half-precision products they were the numbers those kernels
    /// had *before* their row and token tiling was swept. `examples/q4-gemm-f16.rs` — whose whole job
    /// is to check this product against the exact CPU reference — has therefore been dispatching the
    /// current program with the previous program's grid, and failing: `cosine 0.418` when it was run
    /// on 2026-08-29. It is not in `cargo test`, so nothing said so.
    ///
    /// The repair is not a corrected literal. It is reading the same constant `gemm_stage` reads, so
    /// the pair cannot part company again — which is exactly what `kernel-forge --check`'s geometry
    /// binding does for the program side and what nothing was doing for this one.
    pub const fn rows_per_workgroup(self) -> usize {
        match self {
            Self::Q4K | Self::Q6K => 64,
            Self::Q4KHalf => super::qwen::GEMM_Q4_ROWS_PER_GROUP,
            Self::Q4KHalfT32 | Self::Q4KHalfT16 => super::qwen::GEMM_Q4_NARROW_ROWS_PER_GROUP,
            Self::Q6KHalf => super::qwen::GEMM_Q6_ROWS_PER_GROUP,
            Self::Q6KHalfT32 | Self::Q6KHalfT16 => super::qwen::GEMM_Q6_NARROW_ROWS_PER_GROUP,
            Self::Q8_0Half => super::qwen::GEMM_Q8_WIDE_ROWS_PER_GROUP,
            Self::Q5KHalf => super::qwen::GEMM_Q5_ROWS_PER_GROUP,
            Self::Q5KHalfT32 | Self::Q5KHalfT16 => super::qwen::GEMM_NARROW_ROWS_PER_GROUP,
        }
    }

    /// Tokens one workgroup covers, from the same place. See [`Self::rows_per_workgroup`].
    pub const fn tokens_per_tile(self) -> usize {
        match self {
            Self::Q4K | Self::Q6K => 128,
            Self::Q4KHalf => super::qwen::GEMM_Q4_TOKENS_PER_TILE,
            Self::Q4KHalfT32 => super::qwen::GEMM_NARROW_TOKENS_PER_TILE,
            Self::Q4KHalfT16 => super::qwen::GEMM_MICRO_TOKENS_PER_TILE,
            Self::Q6KHalf => super::qwen::GEMM_Q6_TOKENS_PER_TILE,
            Self::Q6KHalfT32 => super::qwen::GEMM_NARROW_TOKENS_PER_TILE,
            Self::Q6KHalfT16 => super::qwen::GEMM_MICRO_TOKENS_PER_TILE,
            Self::Q8_0Half => super::qwen::GEMM_Q8_TOKENS_PER_TILE,
            Self::Q5KHalf => super::qwen::GEMM_Q5_TOKENS_PER_TILE,
            Self::Q5KHalfT32 => super::qwen::GEMM_NARROW_TOKENS_PER_TILE,
            Self::Q5KHalfT16 => super::qwen::GEMM_MICRO_TOKENS_PER_TILE,
        }
    }

    /// Threads one workgroup of this kernel runs.
    pub const fn workgroup_threads(self) -> u16 {
        match self {
            Self::Q4KHalf => super::qwen::GEMM_Q4_WIDE_WORKGROUP_THREADS,
            Self::Q8_0Half => super::qwen::GEMM_Q8_WIDE_WORKGROUP_THREADS,
            Self::Q4KHalfT32 | Self::Q4KHalfT16 => super::qwen::GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q6KHalfT32 | Self::Q6KHalfT16 => super::qwen::GEMM_Q6_NARROW_WORKGROUP_THREADS,
            Self::Q4K
            | Self::Q6K
            | Self::Q6KHalf
            | Self::Q5KHalf
            | Self::Q5KHalfT32
            | Self::Q5KHalfT16 => 256,
        }
    }

    /// Activation bytes one token occupies for a row of `columns` values.
    pub const fn activation_bytes(self, columns: usize) -> usize {
        match self {
            Self::Q4K | Self::Q6K => columns / 32 * PREFILL_BLOCK_BYTES,
            Self::Q4KHalf
            | Self::Q6KHalf
            | Self::Q8_0Half
            | Self::Q4KHalfT32
            | Self::Q4KHalfT16
            | Self::Q6KHalfT32
            | Self::Q6KHalfT16
            | Self::Q5KHalf
            | Self::Q5KHalfT32
            | Self::Q5KHalfT16 => columns * 2,
        }
    }
}

const MAX_WEIGHT_BYTES: u64 = 64 << 20;
const MAX_ACTIVATION_BYTES: u64 = 48 << 20;
const MAX_OUTPUT_BYTES: u64 = 64 << 20;
const Q8_WEIGHT_BYTES_PER_STEP: usize =
    (super::resident::Q8_BLOCK - 2) * super::resident::Q8_BLOCKS_PER_STEP;
const Q8_SCALE_BYTES_PER_STEP: usize = super::resident::Q8_STEP_BYTES - Q8_WEIGHT_BYTES_PER_STEP;

fn packed_q8_weight_len(byte_len: usize, scale_len: usize) -> io::Result<usize> {
    if byte_len == 0 || !byte_len.is_multiple_of(Q8_WEIGHT_BYTES_PER_STEP) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the byte and scale planes do not describe aligned Q8_0 rows",
        ));
    }
    let steps = byte_len / Q8_WEIGHT_BYTES_PER_STEP;
    if steps.checked_mul(Q8_SCALE_BYTES_PER_STEP) != Some(scale_len) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the byte and scale planes do not describe aligned Q8_0 rows",
        ));
    }
    let packed_len = steps
        .checked_mul(super::resident::Q8_STEP_BYTES)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Q8_0 weight size overflow"))?;
    let maximum = usize::try_from(MAX_WEIGHT_BYTES)
        .map_err(|_| io::Error::other("Q8_0 weight limit does not fit this platform"))?;
    if packed_len > maximum {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "packed Q8_0 weights exceed the resident buffer",
        ));
    }
    Ok(packed_len)
}

fn pack_q8_weight_planes(bytes: &[u8], scales: &[u8]) -> io::Result<Vec<u8>> {
    let packed_len = packed_q8_weight_len(bytes.len(), scales.len())?;
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(packed_len)
        .map_err(io::Error::other)?;
    for (weight_step, scale_step) in bytes
        .as_chunks::<Q8_WEIGHT_BYTES_PER_STEP>()
        .0
        .iter()
        .zip(scales.as_chunks::<Q8_SCALE_BYTES_PER_STEP>().0.iter())
    {
        packed.extend_from_slice(scale_step);
        packed.extend_from_slice(weight_step);
    }
    Ok(packed)
}

/// Quantizes one row of activations into the prefill Q8_1 record, which carries the exact
/// integer block sum alongside the scale so the Q4_K minimum correction costs one fused
/// multiply-add in the matrix kernel instead of a separate reduction.
pub fn reference_quantize_prefill_activation(input: &[f32]) -> io::Result<Vec<u8>> {
    if input.is_empty()
        || !input.len().is_multiple_of(32)
        || input.iter().any(|value| !value.is_finite())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "prefill activation must be a finite non-empty multiple of 32 values",
        ));
    }
    let mut encoded = Vec::with_capacity(input.len() / 32 * PREFILL_BLOCK_BYTES);
    for block in input.as_chunks::<32>().0 {
        let maximum = block
            .iter()
            .fold(0.0f32, |best, value| best.max(value.abs()));
        let scale = maximum / 127.0;
        let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        let quantized: Vec<i8> = block
            .iter()
            .map(|value| (value * inverse).round_ties_even() as i8)
            .collect();
        let low: i32 = quantized[..16].iter().map(|value| i32::from(*value)).sum();
        let high: i32 = quantized[16..].iter().map(|value| i32::from(*value)).sum();
        encoded.extend_from_slice(&scale.to_le_bytes());
        encoded.extend_from_slice(&(low as f32).to_le_bytes());
        encoded.extend_from_slice(&(high as f32).to_le_bytes());
        encoded.extend_from_slice(&0u32.to_le_bytes());
        encoded.extend(quantized.iter().map(|value| *value as u8));
    }
    Ok(encoded)
}

/// Within a lane the eight contraction values are stored as `0, 2, 1, 3, 4, 6, 5, 7`. That is the
/// order a single mask over a packed-nibble word produces, and matching it here removes a byte
/// shuffle from every weight word of both half-precision matrix kernels.
pub const HALF_LANE_ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

/// Round to nearest even, the rule the device conversion follows.
pub fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    if exponent < -24 {
        return sign;
    }
    if exponent > 15 {
        return sign | 0x7c00;
    }
    let mantissa = bits & 0x007f_ffff;
    let (shift, biased) = if exponent < -14 {
        (13 + (-14 - exponent) as u32, 0u16)
    } else {
        (13u32, (exponent + 15) as u16)
    };
    let implicit = if exponent < -14 { 0x0080_0000 } else { 0 };
    let payload = mantissa | implicit;
    let truncated = payload >> shift;
    let remainder = payload & ((1 << shift) - 1);
    let halfway = 1u32 << (shift - 1);
    let rounded = if remainder > halfway || (remainder == halfway && truncated & 1 == 1) {
        truncated + 1
    } else {
        truncated
    };
    // **The mantissa is added to the exponent field, not merged into it.** Rounding to nearest can
    // carry out of the ten mantissa bits, and `rounded` is then `0x400`, which belongs in the
    // exponent's lowest bit. `|` sets that bit if it is clear and does nothing if it is already set,
    // so a value that rounds up across a binade came back in the wrong binade — `half_bits` answered
    // `-0.25` for `-0.49990356`, half the correct magnitude, where the device conversion and IEEE
    // both answer `-0.5`. Adding propagates the carry, and an exponent carried past the top lands on
    // `0x7c00`, which is the infinity this function already returns for an out-of-range input.
    //
    // It stayed invisible because every earlier use had this same function on both sides of the
    // comparison: the expected value was wrong in exactly the way the written value was, so the two
    // agreed. It surfaced against a program whose whole job is the conversion.
    sign | ((biased << 10) + rounded as u16)
}

/// Value of a half-precision bit pattern.
pub fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x3ff) as f32;
    if exponent == 0 {
        sign * mantissa * 2.0f32.powi(-24)
    } else if exponent == 31 {
        // **The saturated exponent is not a number, and this used to decode it as one.** With no
        // case here, `0x7c00` came back as `65536.0` and a NaN pattern came back as a large finite
        // value — which is exactly the failure the comparison rule in this tree is written against:
        // a difference that is not a number has to fail a test, and it cannot if the decoder quietly
        // turns it into one. `half_bits` produces this pattern for any input above the range.
        if mantissa == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + mantissa / 1024.0) * 2.0f32.powi(exponent - 15)
    }
}

/// Packs activations into the lane-major tile the half-precision kernels read. One 512-byte tile
/// holds the sixteen tokens of a group for one 16-element contraction step, ordered so that lane
/// `l` finds its sixteen bytes at `16 * l`.
pub fn reference_half_activation_tile(tokens: &[Vec<f32>], columns: usize) -> io::Result<Vec<u8>> {
    if !columns.is_multiple_of(256) || tokens.is_empty() || !tokens.len().is_multiple_of(16) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "half activation tile needs a 256-column, 16-token grid",
        ));
    }
    let superblocks = columns / 256;
    let mut bytes = vec![0u8; tokens.len() * columns * 2];
    for (token, values) in tokens.iter().enumerate() {
        if values.len() != columns {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "half activation tile rows must all hold the declared column count",
            ));
        }
        let group = token / 16;
        let within = token % 16;
        for superblock in 0..superblocks {
            for sub in 0..8 {
                for step in 0..2 {
                    let tile = ((group * superblocks + superblock) * 8 + sub) * 2 + step;
                    for slot in 0..16 {
                        let lane = slot / 8 * 16 + within;
                        let column = superblock * 256 + sub * 32 + step * 16 + slot;
                        let offset = tile * 512 + lane * 16 + HALF_LANE_ORDER[slot % 8] * 2;
                        bytes[offset..offset + 2]
                            .copy_from_slice(&half_bits(values[column]).to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(bytes)
}

#[derive(Debug)]
pub struct NativeQ4GemmRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    weights: MemoryBuffer,
    activations: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
    format: MatrixWeightFormat,
}

impl NativeQ4GemmRunner {
    pub fn new() -> io::Result<Self> {
        Self::for_format(MatrixWeightFormat::Q4K)
    }

    pub fn for_format(format: MatrixWeightFormat) -> io::Result<Self> {
        let emitter = Emitter::gfx1201();
        let module = match format {
            MatrixWeightFormat::Q4K => emitter.emit_q4_gemm_wmma(),
            MatrixWeightFormat::Q6K => emitter.emit_q6_gemm_wmma(),
            MatrixWeightFormat::Q4KHalf => emitter.emit_q4_gemm_f16(),
            MatrixWeightFormat::Q6KHalf => emitter.emit_q6_gemm_f16(),
            MatrixWeightFormat::Q8_0Half => emitter.emit_q8_gemm_f16(),
            MatrixWeightFormat::Q4KHalfT32 => emitter.emit_q4_gemm_f16_t32(),
            MatrixWeightFormat::Q4KHalfT16 => emitter.emit_q4_gemm_f16_t16(),
            MatrixWeightFormat::Q6KHalfT32 => emitter.emit_q6_gemm_f16_t32(),
            MatrixWeightFormat::Q6KHalfT16 => emitter.emit_q6_gemm_f16_t16(),
            MatrixWeightFormat::Q5KHalf => emitter.emit_q5_gemm_f16(),
            MatrixWeightFormat::Q5KHalfT32 => emitter.emit_q5_gemm_f16_t32(),
            MatrixWeightFormat::Q5KHalfT16 => emitter.emit_q5_gemm_f16_t16(),
        }
        .map_err(|error| io::Error::other(format!("{format:?} WMMA emission failed: {error:?}")))?;
        module.validate().map_err(|error| {
            io::Error::other(format!("{format:?} WMMA validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        // Weights, activations and results all stay in device memory; a host-visible
        // allocation here is system RAM over the bus and destroys the matrix rate.
        let mut output =
            MemoryBuffer::allocate(&context, MAX_OUTPUT_BYTES, MemoryKind::DeviceData)?;
        let mut weights =
            MemoryBuffer::allocate(&context, MAX_WEIGHT_BYTES, MemoryKind::DeviceData)?;
        let mut activations =
            MemoryBuffer::allocate(&context, MAX_ACTIVATION_BYTES, MemoryKind::DeviceData)?;
        output.zero()?;
        weights.zero()?;
        activations.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &weights.va().to_le_bytes())?;
        kernargs.write(16, &activations.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            weights,
            activations,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
            format,
        })
    }

    pub fn load_weights(&mut self, weights: &[u8]) -> io::Result<()> {
        if weights.is_empty() || weights.len() as u64 > MAX_WEIGHT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Q4_K matrix weights do not fit the resident probe buffer",
            ));
        }
        self.weights.write(0, weights)
    }

    /// Packs the logical row-major Q8_0 byte and scale planes into the resident stream: sixteen
    /// scale bytes followed by 256 biased weight bytes for each contraction step.
    pub fn load_weight_planes(&mut self, bytes: &[u8], scales: &[u8]) -> io::Result<()> {
        let packed = pack_q8_weight_planes(bytes, scales)?;
        self.weights.write(0, &packed)
    }

    /// `activations` holds `tokens` rows of prefill Q8_1 records for `columns` elements each.
    pub fn run(
        &mut self,
        activations: &[u8],
        rows: usize,
        columns: usize,
        tokens: usize,
    ) -> io::Result<Vec<f32>> {
        let elapsed = self.dispatch(activations, rows, columns, tokens, 1)?;
        let _ = elapsed;
        let mut values = vec![0.0f32; tokens * rows];
        for (index, value) in values.iter_mut().enumerate() {
            *value = f32::from_bits(self.output.read_u32_volatile(index * 4)?);
        }
        Ok(values)
    }

    /// Chains `dispatches` identical launches and returns the wall time, for rate measurement.
    pub fn benchmark(
        &mut self,
        activations: &[u8],
        rows: usize,
        columns: usize,
        tokens: usize,
        dispatches: u32,
    ) -> io::Result<Duration> {
        self.dispatch(activations, rows, columns, tokens, dispatches)
    }

    fn dispatch(
        &mut self,
        activations: &[u8],
        rows: usize,
        columns: usize,
        tokens: usize,
        dispatches: u32,
    ) -> io::Result<Duration> {
        let superblocks = columns / 256;
        let rows_per_workgroup = self.format.rows_per_workgroup();
        let tokens_per_tile = self.format.tokens_per_tile();
        let token_tiles = tokens / tokens_per_tile;
        if !columns.is_multiple_of(256)
            || !rows.is_multiple_of(rows_per_workgroup)
            || !tokens.is_multiple_of(tokens_per_tile)
            || !token_tiles.is_power_of_two()
            || dispatches == 0
            || activations.len() != tokens * self.format.activation_bytes(columns)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "matrix shape must be a 256-column, 64-row, power-of-two token-tile grid",
            ));
        }
        self.activations.write(0, activations)?;
        self.kernargs
            .write(24, &(superblocks as u32).to_le_bytes())?;
        self.kernargs.write(28, &(rows as u32).to_le_bytes())?;
        self.kernargs
            .write(32, &(token_tiles.trailing_zeros()).to_le_bytes())?;
        self.kernargs
            .write(36, &((token_tiles - 1) as u32).to_le_bytes())?;
        let workgroups = u32::try_from(rows / rows_per_workgroup * token_tiles)
            .map_err(|_| io::Error::other("Q4_K matrix workgroup count exceeds u32"))?;
        self.signal.arm()?;
        let started = Instant::now();
        let mut submitted_index = 0;
        for dispatch in 0..dispatches {
            let last = dispatch + 1 == dispatches;
            let threads = self.format.workgroup_threads();
            let mut packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [workgroups * u32::from(threads), 1, 1],
                self.code_va + self.descriptor_offset,
                self.kernargs.va(),
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| io::Error::other(format!("invalid Q4_K matrix packet: {error:?}")))?
            .with_fence_scopes(
                if dispatch == 0 {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
                if last {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
            );
            packet.group_segment_size = GEMM_GROUP_SEGMENT_BYTES;
            submitted_index = self.queue.publish_deferred(packet)?;
        }
        self.queue.commit_deferred(submitted_index)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }
}

#[cfg(test)]
mod tests {
    use super::{half_bits, half_value, pack_q8_weight_planes, packed_q8_weight_len};

    #[test]
    fn q8_planes_pack_each_step_scale_header_before_its_weight_bytes() {
        let rows = 2;
        let columns = 512;
        let steps_per_row = columns / 256;
        let bytes: Vec<u8> = (0..rows * columns)
            .map(|index| (index % 251) as u8)
            .collect();
        let scales: Vec<u8> = (0..rows * steps_per_row * 16)
            .map(|index| (0x80 + index) as u8)
            .collect();
        let packed = pack_q8_weight_planes(&bytes, &scales).expect("valid Q8_0 planes");
        let mut expected = Vec::with_capacity(rows * (columns + steps_per_row * 16));
        for row in 0..rows {
            for step in 0..steps_per_row {
                let scale_start = (row * steps_per_row + step) * 16;
                let weight_start = row * columns + step * 256;
                expected.extend_from_slice(&scales[scale_start..scale_start + 16]);
                expected.extend_from_slice(&bytes[weight_start..weight_start + 256]);
            }
        }
        assert_eq!(packed, expected);
    }

    #[test]
    fn q8_plane_packing_rejects_empty_misaligned_and_mismatched_inputs() {
        assert!(pack_q8_weight_planes(&[], &[]).is_err());
        assert!(pack_q8_weight_planes(&[0; 255], &[0; 15]).is_err());
        assert!(pack_q8_weight_planes(&[0; 256], &[0; 15]).is_err());
        assert!(pack_q8_weight_planes(&[0; 256], &[0; 17]).is_err());
        assert!(packed_q8_weight_len(usize::MAX, usize::MAX).is_err());
    }

    #[test]
    fn q8_plane_packing_checks_the_packed_resident_capacity() {
        let accepted_bytes = 60 * 1024 * 1024;
        assert_eq!(
            packed_q8_weight_len(accepted_bytes, accepted_bytes / 16)
                .expect("packed plane fits the resident capacity"),
            accepted_bytes + accepted_bytes / 16
        );
        let rejected_bytes = 61 * 1024 * 1024;
        assert!(packed_q8_weight_len(rejected_bytes, rejected_bytes / 16).is_err());
    }

    /// The rounding carry, pinned by the value that found it. `-0.49990356` rounds up out of the ten
    /// mantissa bits, and merging the carry with `|` instead of adding it left the result in the
    /// wrong binade — `-0.25` for a value the device converts to `-0.5`.
    #[test]
    fn a_rounding_carry_moves_the_exponent_rather_than_merging_into_it() {
        assert_eq!(half_value(half_bits(-0.499_903_56)), -0.5);
        assert_eq!(half_value(half_bits(0.499_903_56)), 0.5);
    }

    /// The carry is not a special case of one value: every binade has inputs just under its top that
    /// round up into the next one, and the exponents whose lowest bit is already set are the ones
    /// `|` could not carry into.
    #[test]
    fn every_binade_carries_into_the_next_one() {
        for exponent in -8i32..8 {
            let top = (2.0f32).powi(exponent + 1);
            let just_under = top * (1.0 - 2.0f32.powi(-12));
            assert_eq!(
                half_value(half_bits(just_under)),
                top,
                "a value just under 2^{} did not round up into it",
                exponent + 1
            );
        }
    }

    /// Rounding up out of the largest representable binade is an overflow, and this function already
    /// answers infinity for an input above the range.
    #[test]
    fn a_carry_out_of_the_top_binade_becomes_infinity() {
        assert!(half_value(half_bits(65_535.0)).is_infinite());
        assert!(half_value(half_bits(-65_535.0)).is_infinite());
        assert!(half_value(half_bits(-65_535.0)).is_sign_negative());
    }

    /// The saturated exponent is not a number and must not decode as one, or a comparison written to
    /// fail on a difference that is not a number quietly passes.
    #[test]
    fn the_saturated_exponent_does_not_decode_as_a_number() {
        assert!(half_value(0x7c00).is_infinite());
        assert!(half_value(0xfc00).is_infinite());
        assert!(half_value(0x7c01).is_nan());
        assert!(half_value(0x7e00).is_nan());
    }

    /// Round to nearest even, unchanged by the carry fix: a tie goes to the even mantissa.
    #[test]
    fn ties_still_round_to_even() {
        // 1 + 3/2048 sits exactly halfway between 1 + 1/1024 and 1 + 2/1024.
        assert_eq!(half_bits(1.0 + 3.0 / 2048.0) & 0x3ff, 2);
        // 1 + 1/2048 sits exactly halfway between 1 and 1 + 1/1024.
        assert_eq!(half_bits(1.0 + 1.0 / 2048.0) & 0x3ff, 0);
    }
}
