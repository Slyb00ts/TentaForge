// =============================================================================
// File: prefill.rs
// Description: Batched prefill stages: the activation quantizer that feeds both matrix kernels.
// Example: NativePrefillQuantizeRunner::new()?.run(&values)
// =============================================================================

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::Emitter;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::time::{Duration, Instant};

use super::gemm::PREFILL_BLOCK_BYTES;

/// Threads one workgroup runs; eight waves, each covering one 32-element block.
const QUANTIZE_WORKGROUP: u16 = 256;
const MAX_VALUES: u64 = 32 << 20;
const MAX_RECORDS: u64 = 48 << 20;

/// Quantizes whole activation matrices into the prefill record on the device, so a prefill step
/// never returns to the host between a projection and the matrix product that consumes it.
#[derive(Debug)]
pub struct NativePrefillQuantizeRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativePrefillQuantizeRunner {
    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201()
            .emit_prefill_quantize()
            .map_err(|error| {
                io::Error::other(format!("prefill quantize emission failed: {error:?}"))
            })?;
        module.validate().map_err(|error| {
            io::Error::other(format!("prefill quantize validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, MAX_RECORDS, MemoryKind::DeviceData)?;
        let mut input = MemoryBuffer::allocate(&context, MAX_VALUES, MemoryKind::DeviceData)?;
        output.zero()?;
        input.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    /// Quantizes `values`, whose length must be a multiple of the 256-thread workgroup so every
    /// wave covers exactly one whole block, and returns the packed records.
    pub fn run(&mut self, values: &[f32]) -> io::Result<Vec<u8>> {
        self.dispatch(values, 1)?;
        let records = values.len() / 32 * PREFILL_BLOCK_BYTES;
        let mut bytes = vec![0u8; records];
        for (index, word) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&self.output.read_u32_volatile(index * 4)?.to_le_bytes());
        }
        Ok(bytes)
    }

    pub fn benchmark(&mut self, values: &[f32], dispatches: u32) -> io::Result<Duration> {
        self.dispatch(values, dispatches)
    }

    fn dispatch(&mut self, values: &[f32], dispatches: u32) -> io::Result<Duration> {
        let elements = values.len();
        if elements == 0
            || !elements.is_multiple_of(QUANTIZE_WORKGROUP as usize)
            || dispatches == 0
            || (elements * 4) as u64 > MAX_VALUES
            || (elements / 32 * PREFILL_BLOCK_BYTES) as u64 > MAX_RECORDS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefill quantize input must be a non-empty multiple of 256 values that fits the resident buffers",
            ));
        }
        let mut raw = Vec::with_capacity(elements * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.input.write(0, &raw)?;
        let workgroups = u32::try_from(elements / QUANTIZE_WORKGROUP as usize)
            .map_err(|_| io::Error::other("prefill quantize workgroup count exceeds u32"))?;
        self.signal.arm()?;
        let started = Instant::now();
        let mut submitted_index = 0;
        for dispatch in 0..dispatches {
            let last = dispatch + 1 == dispatches;
            let packet = KernelDispatchPacket::new(
                [QUANTIZE_WORKGROUP, 1, 1],
                [workgroups * u32::from(QUANTIZE_WORKGROUP), 1, 1],
                self.code_va + self.descriptor_offset,
                self.kernargs.va(),
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| {
                io::Error::other(format!("invalid prefill quantize packet: {error:?}"))
            })?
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
            submitted_index = self.queue.publish_deferred(packet)?;
        }
        self.queue.commit_deferred(submitted_index)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }
}

/// Threads one workgroup runs for the batched normalization: sixteen waves over one 4,096-wide
/// hidden state, so one workgroup is exactly one token.
const RMS_WORKGROUP: u16 = 512;
/// Hidden width the batched normalization is compiled for.
pub const RMS_COLUMNS: usize = 4_096;
const RMS_GROUP_SEGMENT_BYTES: u32 = 64;

/// Normalizes a whole chunk of tokens in one dispatch. The normalization weight is shared, so
/// only the value and result addresses carry the token stride.
#[derive(Debug)]
pub struct NativeBatchedRmsRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    /// Held for its residency: the dispatch addresses it by virtual address, so dropping this
    /// would free the memory the program reads.
    #[allow(dead_code)]
    weight: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativeBatchedRmsRunner {
    pub fn new(weight: &[f32], epsilon: f32) -> io::Result<Self> {
        if weight.len() != RMS_COLUMNS || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "batched normalization needs a 4096-wide finite weight and a positive epsilon",
            ));
        }
        let module = Emitter::gfx1201()
            .emit_rms_batched()
            .map_err(|error| io::Error::other(format!("batched RMS emission failed: {error:?}")))?;
        module.validate().map_err(|error| {
            io::Error::other(format!("batched RMS validation failed: {error:?}"))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, MAX_VALUES, MemoryKind::DeviceData)?;
        let mut input = MemoryBuffer::allocate(&context, MAX_VALUES, MemoryKind::DeviceData)?;
        let mut weight_buffer =
            MemoryBuffer::allocate(&context, (RMS_COLUMNS * 4) as u64, MemoryKind::DeviceData)?;
        output.zero()?;
        input.zero()?;
        weight_buffer.zero()?;
        let mut raw = Vec::with_capacity(RMS_COLUMNS * 4);
        for value in weight {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        weight_buffer.write(0, &raw)?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        kernargs.write(16, &weight_buffer.va().to_le_bytes())?;
        kernargs.write(32, &(1.0f32 / RMS_COLUMNS as f32).to_bits().to_le_bytes())?;
        kernargs.write(36, &epsilon.to_bits().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            weight: weight_buffer,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    pub fn run(&mut self, values: &[f32]) -> io::Result<Vec<f32>> {
        self.dispatch(values, 1)?;
        let mut result = vec![0.0f32; values.len()];
        for (index, slot) in result.iter_mut().enumerate() {
            *slot = f32::from_bits(self.output.read_u32_volatile(index * 4)?);
        }
        Ok(result)
    }

    pub fn benchmark(&mut self, values: &[f32], dispatches: u32) -> io::Result<Duration> {
        self.dispatch(values, dispatches)
    }

    fn dispatch(&mut self, values: &[f32], dispatches: u32) -> io::Result<Duration> {
        if values.is_empty()
            || !values.len().is_multiple_of(RMS_COLUMNS)
            || dispatches == 0
            || (values.len() * 4) as u64 > MAX_VALUES
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "batched normalization input must be a non-empty multiple of 4096 values",
            ));
        }
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.input.write(0, &raw)?;
        let tokens = u32::try_from(values.len() / RMS_COLUMNS)
            .map_err(|_| io::Error::other("batched normalization token count exceeds u32"))?;
        self.signal.arm()?;
        let started = Instant::now();
        let mut submitted_index = 0;
        for dispatch in 0..dispatches {
            let last = dispatch + 1 == dispatches;
            let mut packet = KernelDispatchPacket::new(
                [RMS_WORKGROUP, 1, 1],
                [tokens * u32::from(RMS_WORKGROUP), 1, 1],
                self.code_va + self.descriptor_offset,
                self.kernargs.va(),
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| io::Error::other(format!("invalid batched RMS packet: {error:?}")))?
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
            packet.group_segment_size = RMS_GROUP_SEGMENT_BYTES;
            submitted_index = self.queue.publish_deferred(packet)?;
        }
        self.queue.commit_deferred(submitted_index)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }
}

/// Threads one workgroup runs for the half-precision conversion: one group of sixteen tokens.
const HALF_WORKGROUP: u16 = 256;
/// Tokens one workgroup of the half-precision conversion covers.
pub const HALF_TOKEN_GROUP: usize = 16;

/// Converts a whole activation matrix into the lane-major half-precision tile both matrix kernels
/// read, on the device, so a prefill step never returns to the host between stages.
#[derive(Debug)]
pub struct NativePrefillHalfRunner {
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    output: MemoryBuffer,
    input: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptor_offset: u64,
    code_va: u64,
}

impl NativePrefillHalfRunner {
    pub fn new() -> io::Result<Self> {
        let module = Emitter::gfx1201().emit_prefill_half().map_err(|error| {
            io::Error::other(format!(
                "prefill half conversion emission failed: {error:?}"
            ))
        })?;
        module.validate().map_err(|error| {
            io::Error::other(format!(
                "prefill half conversion validation failed: {error:?}"
            ))
        })?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 65_536, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, &module.image)?;
        let mut output = MemoryBuffer::allocate(&context, MAX_RECORDS, MemoryKind::DeviceData)?;
        let mut input = MemoryBuffer::allocate(&context, MAX_VALUES, MemoryKind::DeviceData)?;
        output.zero()?;
        input.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &input.va().to_le_bytes())?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let code_va = code.va();
        Ok(Self {
            queue,
            signal,
            code,
            output,
            input,
            kernargs,
            descriptor_offset: module.descriptor_offset,
            code_va,
        })
    }

    pub fn run(&mut self, values: &[f32], columns: usize) -> io::Result<Vec<u8>> {
        self.dispatch(values, columns, 1)?;
        let mut bytes = vec![0u8; values.len() * 2];
        for (index, word) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&self.output.read_u32_volatile(index * 4)?.to_le_bytes());
        }
        Ok(bytes)
    }

    pub fn benchmark(
        &mut self,
        values: &[f32],
        columns: usize,
        dispatches: u32,
    ) -> io::Result<Duration> {
        self.dispatch(values, columns, dispatches)
    }

    fn dispatch(
        &mut self,
        values: &[f32],
        columns: usize,
        dispatches: u32,
    ) -> io::Result<Duration> {
        let tokens = if columns == 0 {
            0
        } else {
            values.len().checked_div(columns).unwrap_or(0)
        };
        if !columns.is_multiple_of(256)
            || tokens == 0
            || tokens % HALF_TOKEN_GROUP != 0
            || tokens * columns != values.len()
            || dispatches == 0
            || (values.len() * 4) as u64 > MAX_VALUES
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "half conversion needs a 256-column, 16-token grid that fits the resident buffers",
            ));
        }
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        self.input.write(0, &raw)?;
        self.kernargs.write(16, &(columns as u32).to_le_bytes())?;
        self.kernargs
            .write(20, &((columns / 128) as u32).to_le_bytes())?;
        self.kernargs
            .write(24, &((columns / 256 * 8192) as u32).to_le_bytes())?;
        let groups = u32::try_from(tokens / HALF_TOKEN_GROUP)
            .map_err(|_| io::Error::other("half conversion group count exceeds u32"))?;
        self.signal.arm()?;
        let started = Instant::now();
        let mut submitted_index = 0;
        for dispatch in 0..dispatches {
            let last = dispatch + 1 == dispatches;
            let packet = KernelDispatchPacket::new(
                [HALF_WORKGROUP, 1, 1],
                [groups * u32::from(HALF_WORKGROUP), 1, 1],
                self.code_va + self.descriptor_offset,
                self.kernargs.va(),
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| {
                io::Error::other(format!("invalid half conversion packet: {error:?}"))
            })?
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
            submitted_index = self.queue.publish_deferred(packet)?;
        }
        self.queue.commit_deferred(submitted_index)?;
        self.queue
            .wait_completion(&self.signal, submitted_index, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }
}
