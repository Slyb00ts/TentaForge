// =============================================================================
// File: proof.rs
// Description: Reusable native runner for the bounded gfx1201 fill_u32 proof kernel.
// Example: NativeProofRunner::new(&artifact)?.run_fill(256, 7)
// =============================================================================

use crate::aql::KernelDispatchPacket;
use crate::emitter::Emitter;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::NativeQueue;
use crate::submit::NativeContext;
use std::io;
use std::time::Duration;

pub const MAX_FILL_ELEMENTS: usize = 1024;

#[derive(Debug)]
pub struct NativeFillResult {
    pub values: Vec<u32>,
    pub completion_signal: u64,
    pub submitted_index: u64,
    pub read_index: u64,
    pub output_va: u64,
    pub kernargs_va: u64,
    pub signal_va: u64,
}

#[derive(Debug)]
pub struct NativeProofRunner {
    context: NativeContext,
    code: MemoryBuffer,
    queue: NativeQueue,
    descriptor_offset: u64,
    artifact_bytes: usize,
}

impl NativeProofRunner {
    pub fn new(artifact: &[u8]) -> io::Result<Self> {
        let expected_module = Emitter::gfx1201().emit_proof().map_err(|error| {
            io::Error::other(format!("emitter rejected its own artifact: {error:?}"))
        })?;
        if artifact != expected_module.image {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "artifact is not the exact P012 emitter output",
            ));
        }
        expected_module
            .validate()
            .map_err(|error| io::Error::other(format!("artifact validation failed: {error:?}")))?;
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(&context, 4096, MemoryKind::DeviceCode)?;
        code.zero()?;
        code.write(0, artifact)?;
        let queue = NativeQueue::create(&context)?;
        Ok(Self {
            context,
            code,
            queue,
            descriptor_offset: expected_module.descriptor_offset,
            artifact_bytes: artifact.len(),
        })
    }

    pub fn run_fill(&mut self, elements: usize, value: u32) -> io::Result<NativeFillResult> {
        if elements == 0 || elements > MAX_FILL_ELEMENTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("fill element count must be in 1..={MAX_FILL_ELEMENTS}"),
            ));
        }
        let mut output = MemoryBuffer::allocate(&self.context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&self.context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &value.to_le_bytes())?;
        let signal = self.queue.create_signal()?;
        let workgroup = u16::try_from(elements.min(256))
            .map_err(|_| io::Error::other("workgroup size exceeds u16"))?;
        let packet = KernelDispatchPacket::new(
            [workgroup, 1, 1],
            [elements as u32, 1, 1],
            self.descriptor_va(),
            kernargs.va(),
            signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid AQL packet: {error:?}")))?;
        let submitted_index = self.queue.publish(packet)?;
        self.queue
            .wait_completion(&signal, submitted_index, Duration::from_secs(5))?;
        let mut values = Vec::with_capacity(elements);
        for index in 0..elements {
            values.push(output.read_u32_volatile(index * 4)?);
        }
        Ok(NativeFillResult {
            values,
            completion_signal: signal.value()?,
            submitted_index,
            read_index: self.queue.read_index()?,
            output_va: output.va(),
            kernargs_va: kernargs.va(),
            signal_va: signal.va(),
        })
    }

    pub fn verify_safe_unpublished_paths(&mut self, value: u32) -> io::Result<()> {
        let mut output = MemoryBuffer::allocate(&self.context, 4096, MemoryKind::HostData)?;
        output.zero()?;
        let mut kernargs = MemoryBuffer::allocate(&self.context, 4096, MemoryKind::HostData)?;
        kernargs.zero()?;
        kernargs.write(0, &output.va().to_le_bytes())?;
        kernargs.write(8, &value.to_le_bytes())?;
        let signal = self.queue.create_signal()?;
        let timeout = self
            .queue
            .wait_unsubmitted_timeout(&signal, Duration::from_millis(10));
        if timeout.as_ref().err().map(io::Error::kind) != Some(io::ErrorKind::TimedOut) {
            return Err(io::Error::other(
                "idle-timeout scenario did not return a timeout",
            ));
        }
        let packet = KernelDispatchPacket::new(
            [1, 1, 1],
            [1, 1, 1],
            self.descriptor_va(),
            kernargs.va(),
            signal.va(),
        )
        .map_err(|error| io::Error::other(format!("invalid AQL packet: {error:?}")))?;
        self.queue.stage_unpublished(packet)
    }

    pub fn trace_addresses(&self) -> (u64, u64) {
        self.queue.trace_addresses()
    }

    pub fn code_va(&self) -> u64 {
        self.code.va()
    }

    pub fn descriptor_va(&self) -> u64 {
        self.code.va() + self.descriptor_offset
    }

    pub const fn artifact_bytes(&self) -> usize {
        self.artifact_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_bounds_match_one_host_visible_page() {
        assert_eq!(MAX_FILL_ELEMENTS * size_of::<u32>(), 4096);
    }
}
