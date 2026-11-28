// =============================================================================
// File: allocation-trace.rs
// Description: Produces the allocation traces the card asks for as evidence: the block pool under
//              a thousand cycles, the arena bounded to a region, the weight segments, and the
//              moment admission control refuses.
// Example: cargo run -p tenta-memory --example allocation-trace
// =============================================================================

//! Deterministic and dependency-free. The generator is an xorshift with a stated seed, and both it
//! and the seed live in `tenta_memory::workload` so that this trace and the unit test that cites it
//! cannot be edited apart; the digest printed at the end is FNV-1a over
//! the canonical request log, and it is FNV-1a rather than SHA-256 because this crate takes no
//! dependency it was not asked for. The trace file itself is hashed with `sha256sum` in the
//! evidence.

use std::error::Error;
use std::num::NonZeroU64;
use tenta_core_types::MemorySpaceId;
use tenta_device::state::{AlignmentRequirement, StateTierKind};
use tenta_memory::{
    ActivationArena, AdmissionControl, AllocationRequest, BlockAllocator, CrossTierReplicaPolicy,
    DurabilityClass, ExecutionRegionId, HostPageablePool, KernelAccess, LogicalSequenceId,
    MemoryManager, MemoryRefusal, MemorySpaceDescriptor, MemorySpaceRegistry, MinimumHotResidency,
    ReservationRequest, ResourceClass, RuntimeMemoryManager, SpacePools, StateEvictionPolicy,
    StatePrefetchPolicy, StateTierCapability, StateTierPolicy, StateWritebackPolicy, TierRegistry,
};
use tenta_tensor::AccessMode;

// Seed, block geometry, cycle count, ceiling and generator all come from the library module the
// unit test reads too. This file used to declare its own copies, so the trace below and the test
// that cites it could drift apart one edit at a time.
use tenta_memory::workload::{
    STATE_CEILING_PER_MILLE, TRACE_BLOCK_BYTES as BLOCK_BYTES, TRACE_CYCLES as CYCLES, TRACE_SEED,
    TRACE_TOTAL_BLOCKS as TOTAL_BLOCKS, TRACE_WORST_INTERNAL_PER_MILLE, TraceGenerator,
};

/// FNV-1a over the canonical request log, so two runs can be compared by one number.
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn absorb(&mut self, value: u64) {
        for byte in value.to_be_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn bytes(raw: u64) -> Result<NonZeroU64, Box<dyn Error>> {
    NonZeroU64::new(raw).ok_or_else(|| "a size of zero is not a size".into())
}

fn space(raw: u64) -> Result<MemorySpaceId, Box<dyn Error>> {
    Ok(MemorySpaceId::new(raw)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("# TF-P02-006 allocation traces");
    println!();
    println!("generator: xorshift64, seed 0x{TRACE_SEED:016x}");
    println!("block size: {BLOCK_BYTES} bytes, pool: {TOTAL_BLOCKS} blocks, cycles: {CYCLES}");
    println!();

    block_trace()?;
    short_length_trace()?;
    arena_trace()?;
    weight_trace()?;
    admission_trace()?;
    Ok(())
}

/// Trace 1: the fixed-size block pool for long-lived variable-length state.
fn block_trace() -> Result<(), Box<dyn Error>> {
    println!("## 1. Block pool — resource class `state`, lengths uniform over 1..8 blocks");
    println!();
    println!(
        "declared internal-padding ceiling for the class: {STATE_CEILING_PER_MILLE} per mille"
    );
    println!();
    println!(
        "| cycle | requested bytes | blocks | used/total | live sequences | internal ‰ | within ceiling |"
    );
    println!("|---|---|---|---|---|---|---|");

    let mut pool = BlockAllocator::new(
        ResourceClass::State,
        space(1)?,
        bytes(BLOCK_BYTES)?,
        TOTAL_BLOCKS,
        STATE_CEILING_PER_MILLE,
    )?;
    let mut random = TraceGenerator::seeded();
    let mut digest = Fnv::new();
    let mut live: Vec<LogicalSequenceId> = Vec::new();
    let mut worst_internal = 0_u32;
    let mut refusals = 0_u32;
    let mut probes_attempted = 0_u32;
    let mut probes_served = 0_u32;
    let mut breaches = 0_u32;

    for cycle in 0..CYCLES {
        let length = 1 + (random.next_u64() % (BLOCK_BYTES * 8));
        digest.absorb(length);
        let id = LogicalSequenceId::new(u64::from(cycle) + 1)?;
        let requested_blocks = pool.blocks_for(length)?;
        match pool.allocate(id, length) {
            Ok(_) => live.push(id),
            Err(MemoryRefusal::Exhausted { .. }) => {
                refusals += 1;
                if !live.is_empty() {
                    let victim = live.remove(0);
                    pool.release(victim)?;
                }
            }
            Err(other) => return Err(other.into()),
        }
        if random.next_u64().is_multiple_of(3) && !live.is_empty() {
            let index = usize::try_from(random.next_u64() % (live.len() as u64))?;
            let victim = live.remove(index);
            pool.release(victim)?;
        }
        let report = pool.fragmentation()?;
        worst_internal = worst_internal.max(report.internal_per_mille);
        if !report.within_declared_ceiling() {
            breaches += 1;
        }

        // The anti-fragmentation claim, probed every cycle and *counted*: an allocation of exactly
        // the remaining free blocks either succeeds or it does not, and both are tallied so the
        // ratio below can express a failure.
        let free = pool.free_blocks();
        if free > 0 {
            probes_attempted += 1;
            let probe = LogicalSequenceId::new(u64::MAX - u64::from(cycle))?;
            if pool.allocate(probe, u64::from(free) * BLOCK_BYTES).is_ok() {
                probes_served += 1;
                pool.release(probe)?;
            }
        }

        if cycle % 100 == 0 || cycle == CYCLES - 1 {
            println!(
                "| {cycle} | {length} | {requested_blocks} | {}/{} | {} | {} | {} |",
                report.used_blocks,
                report.total_blocks,
                report.live_sequences,
                report.internal_per_mille,
                report.within_declared_ceiling(),
            );
        }
    }

    // The trace and the unit test run the same workload out of `tenta_memory::workload`, and this
    // is where that is checked rather than assumed: a trace that does not reproduce the measured
    // figure the ceiling was set from is not emitted at all.
    if worst_internal != TRACE_WORST_INTERNAL_PER_MILLE {
        return Err(format!(
            "the traced workload reached {worst_internal} per mille, not the \
             {TRACE_WORST_INTERNAL_PER_MILLE} per mille the declared ceiling was set from"
        )
        .into());
    }

    println!();
    println!("- worst internal fragmentation over the run: **{worst_internal} ‰**");
    println!(
        "- cycles above the declared ceiling of {STATE_CEILING_PER_MILLE} ‰: **{breaches}** of {CYCLES}"
    );
    println!(
        "- whole-free-capacity probes: **{probes_served} served of {probes_attempted} attempted**"
    );
    println!(
        "- there is no external-fragmentation figure here: the field was deleted because it was a \
         literal `0`, and the probe line above is what carries the claim instead"
    );
    println!("- cycles the pool was full and refused before allocating: {refusals}");
    println!("- FNV-1a of the request sequence: `{:016x}`", digest.0);
    println!();
    Ok(())
}

/// Trace 1b: the same pool and the same declared ceiling under a different length distribution,
/// which is what makes the ceiling a statement about a workload rather than about the allocator.
fn short_length_trace() -> Result<(), Box<dyn Error>> {
    println!("## 1b. The same pool, lengths uniform over 1..1 block");
    println!();
    let mut pool = BlockAllocator::new(
        ResourceClass::State,
        space(1)?,
        bytes(BLOCK_BYTES)?,
        TOTAL_BLOCKS,
        STATE_CEILING_PER_MILLE,
    )?;
    let mut random = TraceGenerator::seeded();
    let mut worst = 0_u32;
    let mut breaches = 0_u32;
    let mut cycles = 0_u32;
    for cycle in 0..200_u64 {
        let length = 1 + (random.next_u64() % BLOCK_BYTES);
        if pool
            .allocate(LogicalSequenceId::new(cycle + 1)?, length)
            .is_err()
        {
            break;
        }
        cycles += 1;
        let report = pool.fragmentation()?;
        worst = worst.max(report.internal_per_mille);
        if !report.within_declared_ceiling() {
            breaches += 1;
        }
    }
    println!("- cycles run: {cycles}");
    println!("- worst internal fragmentation: **{worst} ‰**");
    println!(
        "- cycles above the same declared ceiling of {STATE_CEILING_PER_MILLE} ‰: **{breaches}**"
    );
    println!();
    println!(
        "The ceiling is a property of the block size and the length distribution, not of the \
         allocator. Quoting {STATE_CEILING_PER_MILLE} ‰ for another resource class would be \
         quoting a measurement nobody took for it."
    );
    println!();
    Ok(())
}

/// Trace 2: the activation arena, bounded to one execution region.
fn arena_trace() -> Result<(), Box<dyn Error>> {
    println!("## 2. Activation arena — bounded to an execution region");
    println!();
    let region = ExecutionRegionId::new(1)?;
    let mut arena = ActivationArena::new(space(1)?, 8192, region);
    println!("| step | action | result |");
    println!("|---|---|---|");
    println!(
        "| 0 | allocate before opening | {:?} |",
        arena.allocate(bytes(64)?).err()
    );
    arena.open_region()?;
    let mut handle = None;
    for step in 1..=3_u64 {
        let size = 1024 * step;
        let taken = arena.allocate(bytes(size)?)?;
        println!(
            "| {step} | allocate {size} | offset {} , used {} of {} |",
            taken.offset(),
            arena.used_bytes(),
            arena.capacity_bytes()
        );
        handle = Some(taken);
    }
    let overflow = arena.allocate(bytes(4096)?);
    println!("| 5 | allocate 4096 past the end | {:?} |", overflow.err());
    let held = handle.ok_or("the arena issued at least one handle")?;
    arena.close_region()?;
    println!(
        "| 6 | resolve after close | {:?} |",
        arena.resolve(held).err()
    );
    arena.open_region()?;
    println!(
        "| 7 | resolve after reopen | {:?} |",
        arena.resolve(held).err()
    );
    println!();
    Ok(())
}

/// Trace 3: the weight segments, carved out of the space and kept off the dynamic pool.
fn weight_trace() -> Result<(), Box<dyn Error>> {
    println!("## 3. Weight segments — separate from the dynamic pool");
    println!();
    let block_pool = BlockAllocator::new(
        ResourceClass::State,
        space(1)?,
        bytes(BLOCK_BYTES)?,
        16,
        STATE_CEILING_PER_MILLE,
    )?;
    // The capacity is read off the space, not handed to the carving, and the carving is charged
    // against the same admission control an allocation goes through.
    let capacity = BLOCK_BYTES * 16 + 8192 + 65_536;
    let descriptor = MemorySpaceDescriptor::new(space(1)?, bytes(capacity)?);
    let mut spaces = MemorySpaceRegistry::new();
    spaces.register(descriptor.clone())?;
    let mut admission = AdmissionControl::over(&spaces)?;
    let mut pools = SpacePools::carve(
        &descriptor,
        &mut admission,
        vec![block_pool],
        8192,
        65_536,
        ExecutionRegionId::new(1)?,
    )?;
    println!("| step | action | dynamic free blocks | arena used | weight available |");
    println!("|---|---|---|---|---|");
    let report = |pools: &SpacePools, step: &str, action: &str| -> Result<(), Box<dyn Error>> {
        println!(
            "| {step} | {action} | {} | {} | {} |",
            pools.block_pool(ResourceClass::State)?.free_blocks(),
            pools.arena_ref().used_bytes(),
            pools.weights_ref().available_bytes()
        );
        Ok(())
    };
    report(&pools, "0", "carved")?;
    let segment = pools.weights().allocate(bytes(65_536)?)?;
    report(&pools, "1", "weight pool filled")?;
    let refusal = pools.weights().allocate(bytes(1)?);
    println!("| 2 | one more weight byte | {:?} | | |", refusal.err());
    pools
        .blocks(ResourceClass::State)?
        .allocate(LogicalSequenceId::new(1)?, BLOCK_BYTES * 16)?;
    report(&pools, "3", "whole dynamic pool taken")?;
    pools.weights().release(segment)?;
    report(&pools, "4", "weight segment released")?;
    println!();
    println!(
        "- the three budgets total {capacity} bytes and the space capacity is {capacity}; carving \
         one byte more is refused with `PoolBudgetsExceedCapacity`"
    );
    println!(
        "- the carving is charged against admission control, so the space has {} unreserved bytes \
         left for anything else",
        admission.unreserved_available(space(1)?)?
    );
    println!();
    Ok(())
}

/// Trace 4: the moment admission control refuses, before anything is allocated.
fn admission_trace() -> Result<(), Box<dyn Error>> {
    println!("## 4. Admission control — the moment of refusal");
    println!();
    let mut spaces = MemorySpaceRegistry::new();
    spaces.register(
        MemorySpaceDescriptor::new(space(1)?, bytes(65_536)?)
            .with_durability(DurabilityClass::Volatile)
            .with_kernel_access(KernelAccess {
                access: AccessMode::ReadWrite,
                alignment: AlignmentRequirement(256),
            }),
    )?;
    let mut tiers = TierRegistry::new();
    tiers.register(StateTierCapability::declare(
        StateTierKind::DeviceLocal,
        vec![space(1)?],
        DurabilityClass::Volatile,
        AlignmentRequirement(256),
        None,
        &spaces,
    )?)?;
    let policy = StateTierPolicy::declare(
        vec![StateTierKind::DeviceLocal],
        vec![StateTierKind::DeviceLocal],
        MinimumHotResidency { blocks: 1 },
        StatePrefetchPolicy::OnDemand,
        StateEvictionPolicy::LeastRecentlyUsed,
        StateWritebackPolicy::OnEviction,
        CrossTierReplicaPolicy::Single,
        DurabilityClass::Volatile,
        &tiers,
    )?;
    let manager = RuntimeMemoryManager::new(spaces, tiers, policy)?;
    manager.install_pool(Box::new(HostPageablePool::new(space(1)?, 65_536)?))?;

    println!("| step | action | unreserved available | result |");
    println!("|---|---|---|---|");
    println!(
        "| 0 | opened | {} | — |",
        manager.unreserved_available(space(1)?)?
    );
    let held = manager.reserve(ReservationRequest {
        space: space(1)?,
        bytes: bytes(49_152)?,
        class: ResourceClass::State,
    })?;
    println!(
        "| 1 | reserve 49152 for state | {} | reservation {} |",
        manager.unreserved_available(space(1)?)?,
        held.id()
    );
    let request = |size: u64, reservation| -> Result<AllocationRequest, Box<dyn Error>> {
        Ok(AllocationRequest {
            space: space(1)?,
            class: ResourceClass::Weights,
            bytes: bytes(size)?,
            alignment: AlignmentRequirement(256),
            reservation,
            access: AccessMode::ReadWrite,
            protecting_events: Vec::new(),
        })
    };
    let refused = manager.allocate(request(32_768, None)?);
    println!(
        "| 2 | allocate 32768 with no reservation | {} | {:?} |",
        manager.unreserved_available(space(1)?)?,
        refused.err()
    );
    manager.allocate(request(16_384, None)?)?;
    println!(
        "| 3 | allocate 16384 with no reservation | {} | allocated |",
        manager.unreserved_available(space(1)?)?
    );
    let overdrawn = manager.allocate(request(49_153, Some(held.id()))?);
    println!(
        "| 4 | allocate 49153 under the reservation | {} | {:?} |",
        manager.unreserved_available(space(1)?)?,
        overdrawn.err()
    );
    println!();
    println!(
        "Step 2 is the moment that matters: the space still holds 65536 bytes and 16384 of them \
         are genuinely free, so a run without admission control would have allocated 32768 and \
         found out during the step that the reservation could no longer be honoured."
    );
    Ok(())
}
