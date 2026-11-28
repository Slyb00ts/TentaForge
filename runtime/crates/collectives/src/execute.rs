// =============================================================================
// File: execute.rs
// Description: Running a schedule exactly as written. A member that brought nothing is refused;
//              a value that is not a number is refused; the fold order is the step list's, always.
// Example: let outputs = execute_schedule(&comm, &gate, &limits, &schedule, &operation)?;
// =============================================================================

use crate::communicator::Communicator;
use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::limits::CollectiveLimits;
use crate::ops::{
    CollectiveBuffer, CollectiveKind, CollectiveOp, ContributionSet, ElementKind, ReductionOperator,
};
use crate::rank::RankId;
use crate::schedule::{ElementRange, ReductionSchedule, ReductionStep};
use std::collections::BTreeMap;
use tenta_transport::plane::ControlGate;

/// Runs one collective, in the schedule's order, over the operand the operation carries.
///
/// The refusals happen in this order and the order is the contract:
///
/// 0. the declared element count is within the runtime's bound, before anything is staged;
/// 1. the communicator is active, at this epoch, and not fenced by the control plane;
/// 2. the schedule is bound to *this* communicator and still hashes to its own body;
/// 3. the operand is exactly the membership — no member missing, no stranger present;
/// 4. every buffer has the operation's element type and the operation's length;
/// 5. every value is a number.
///
/// Only then does a single element move. A collective that skipped any of them could still return
/// a number, and a number is what makes a wrong collective invisible.
///
/// **The gate and the limits are arguments, added 2026-08-24.** This function is `pub use`d at the
/// crate root and `ReferenceCollectiveRuntime::schedule_for` exists precisely to invite a caller to
/// build its own schedule and run it here — yet refusal 1 named fencing while the body never called
/// `check_not_fenced`, and refusal 0 did not exist at all: both lived only in the runtime's own
/// `execute`. The crate's stale-writer guard was therefore unchecked on its public path. It is not
/// possible to call this function without a gate any more.
pub fn execute_schedule(
    communicator: &Communicator,
    gate: &ControlGate,
    limits: &CollectiveLimits,
    schedule: &ReductionSchedule,
    operation: &CollectiveOp,
) -> CollectiveResult<BTreeMap<RankId, CollectiveBuffer>> {
    check_admission(communicator, gate, limits, operation)?;
    schedule.check_bound_to(communicator)?;
    // The schedule describes one operation. A schedule for an all-reduce cannot be handed to a
    // broadcast and left to do whatever its steps happen to say.
    if schedule.kind() != operation.kind()
        || schedule.reduction() != operation.reduction()
        || schedule.root() != operation.root()
        || schedule.shape() != operation.shape()
    {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ScheduleOperationMismatch,
        ));
    }
    let shape = operation.shape();
    check_operand(communicator, operation.contributions(), shape.elements())?;

    match shape.element_kind() {
        ElementKind::F32 => {
            let staged = stage_f32(communicator, operation)?;
            let outputs = run_f32(communicator, schedule, operation, staged)?;
            Ok(outputs
                .into_iter()
                .map(|(rank, values)| (rank, CollectiveBuffer::F32(values)))
                .collect())
        }
        ElementKind::F64 => {
            let staged = stage_f64(communicator, operation)?;
            let outputs = run_f64(communicator, schedule, operation, staged)?;
            Ok(outputs
                .into_iter()
                .map(|(rank, values)| (rank, CollectiveBuffer::F64(values)))
                .collect())
        }
    }
}

/// Steps 0 and 1 of [`execute_schedule`]'s refusal order, in one place because two callers need
/// them: the public entry point, and `ReferenceCollectiveRuntime::execute`, which has to take them
/// before it builds a schedule for a communicator that may already be fenced or retired.
///
/// Idempotent and side-effect free, so the runtime calling it and then calling `execute_schedule`
/// costs a second pass over four comparisons and never a second answer.
pub fn check_admission(
    communicator: &Communicator,
    gate: &ControlGate,
    limits: &CollectiveLimits,
    operation: &CollectiveOp,
) -> CollectiveResult<()> {
    let elements = operation.shape().elements();
    if elements > limits.max_elements() {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ElementCountTooLarge {
                declared: elements,
                limit: limits.max_elements(),
            },
        ));
    }
    communicator.check_active()?;
    communicator.check_epoch(operation.epoch())?;
    // Fencing is the transport's decision, taken through the transport's gate. It is refusal one
    // in this function's own documented order and it was missing from the public path until
    // 2026-08-24.
    communicator.check_not_fenced(gate)?;
    communicator.check_identity(operation.identity())?;
    if let Some(root) = operation.root() {
        communicator.members().check_rank(root)?;
    }
    Ok(())
}

/// Refuses an operand that is not exactly the membership, with exactly the right shapes.
///
/// This is the function the card's silent-wrong-answer risk lives in. An all-reduce that quietly
/// dropped rank two's buffer would return a smaller sum and no error, so "rank two brought nothing"
/// is a named refusal with the rank in it.
fn check_operand(
    communicator: &Communicator,
    contributions: &ContributionSet,
    expected: u64,
) -> CollectiveResult<()> {
    let members = communicator.members();
    for rank in members.ranks() {
        let Some(buffer) = contributions.get(rank) else {
            return Err(CollectiveError::new(
                CollectiveErrorKind::MissingContribution { rank: rank.get() },
            ));
        };
        let found = buffer.len() as u64;
        if found != expected {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ContributionLengthMismatch {
                    rank: rank.get(),
                    expected,
                    found,
                },
            ));
        }
    }
    for rank in contributions.buffers().keys() {
        members.check_rank(*rank).map_err(|_| {
            CollectiveError::new(CollectiveErrorKind::UnexpectedContribution { rank: rank.get() })
        })?;
    }
    Ok(())
}

/// The macro writes the reduction twice — once per element type — from one text.
///
/// The alternative was a generic bound over a numeric trait, which would have meant either a trait
/// of this crate's own over `f32` and `f64` or a dependency on one. This keeps the two bodies
/// provably identical: they are the same tokens, expanded twice, so an `f64` path cannot drift from
/// the `f32` path that `ADR-0002`'s reference comparison actually checks.
macro_rules! reduction_engine {
    ($stage:ident, $run:ident, $ty:ty, $as_slice:ident, $kind:expr) => {
        /// Copies every rank's contribution into a working buffer, refusing a wrong element type
        /// and refusing a value that is not a number.
        fn $stage(
            communicator: &Communicator,
            operation: &CollectiveOp,
        ) -> CollectiveResult<BTreeMap<RankId, Vec<$ty>>> {
            let mut staged = BTreeMap::new();
            for rank in communicator.members().ranks() {
                let Some(buffer) = operation.contributions().get(rank) else {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::MissingContribution { rank: rank.get() },
                    ));
                };
                if buffer.kind() != $kind {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::ContributionKindMismatch { rank: rank.get() },
                    ));
                }
                let values = buffer.$as_slice()?;
                for (index, value) in values.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(CollectiveError::new(
                            CollectiveErrorKind::NonFiniteContribution {
                                rank: rank.get(),
                                index,
                            },
                        ));
                    }
                }
                staged.insert(rank, values.to_vec());
            }
            Ok(staged)
        }

        /// Walks the step list in order and returns each rank's output.
        fn $run(
            communicator: &Communicator,
            schedule: &ReductionSchedule,
            operation: &CollectiveOp,
            staged: BTreeMap<RankId, Vec<$ty>>,
        ) -> CollectiveResult<BTreeMap<RankId, Vec<$ty>>> {
            let members = communicator.members();
            let elements = usize::try_from(operation.shape().elements()).map_err(|_| {
                CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
            })?;
            let member_count = members.len() as usize;
            // Accumulators start as each rank's own contribution: a fold begins somewhere, and
            // beginning at the rank's own value is what makes `Combine { target, source }` mean
            // "add source into target" without a separate identity element.
            let mut accumulators = staged.clone();
            let output_width = match operation.kind() {
                CollectiveKind::AllGather => {
                    elements.checked_mul(member_count).ok_or_else(|| {
                        CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
                    })?
                }
                CollectiveKind::AllReduce
                | CollectiveKind::ReduceScatter
                | CollectiveKind::AllToAll
                | CollectiveKind::ExpertDispatch
                | CollectiveKind::ExpertCombine
                | CollectiveKind::Broadcast => elements,
            };
            let mut outputs: BTreeMap<RankId, Vec<$ty>> = members
                .ranks()
                .map(|rank| (rank, vec![0 as $ty; output_width]))
                .collect();

            for step in schedule.steps() {
                match step {
                    ReductionStep::Combine { target, source } => {
                        let reduction = operation.require_reduction()?;
                        let addend = accumulators
                            .get(source)
                            .ok_or_else(|| {
                                CollectiveError::new(CollectiveErrorKind::MissingContribution {
                                    rank: source.get(),
                                })
                            })?
                            .clone();
                        let into = accumulators.get_mut(target).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::MissingContribution {
                                rank: target.get(),
                            })
                        })?;
                        if into.len() != addend.len() {
                            return Err(CollectiveError::new(
                                CollectiveErrorKind::ContributionLengthMismatch {
                                    rank: source.get(),
                                    expected: into.len() as u64,
                                    found: addend.len() as u64,
                                },
                            ));
                        }
                        for (slot, value) in into.iter_mut().zip(addend.iter()) {
                            *slot = combine(reduction, *slot, *value);
                        }
                    }
                    ReductionStep::Publish {
                        target,
                        source,
                        range,
                    } => {
                        let (start, stop) = range.bounds(output_width as u64)?;
                        let from = accumulators.get(source).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::MissingContribution {
                                rank: source.get(),
                            })
                        })?;
                        let slice = from.get(start..stop).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::StepRangeOutOfBounds {
                                offset: range.offset(),
                                length: range.length(),
                                elements: from.len() as u64,
                            })
                        })?;
                        let values = slice.to_vec();
                        let into = outputs.get_mut(target).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::RankOutOfRange {
                                rank: target.get(),
                                members: members.len(),
                            })
                        })?;
                        let destination = into.get_mut(start..stop).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::StepRangeOutOfBounds {
                                offset: range.offset(),
                                length: range.length(),
                                elements: output_width as u64,
                            })
                        })?;
                        destination.copy_from_slice(&values);
                    }
                    ReductionStep::Place {
                        target,
                        source,
                        slot,
                    } => {
                        let values = accumulators
                            .get(source)
                            .ok_or_else(|| {
                                CollectiveError::new(CollectiveErrorKind::MissingContribution {
                                    rank: source.get(),
                                })
                            })?
                            .clone();
                        let range = block_range(*slot, elements)?;
                        let (start, stop) = range.bounds(output_width as u64)?;
                        let into = outputs.get_mut(target).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::RankOutOfRange {
                                rank: target.get(),
                                members: members.len(),
                            })
                        })?;
                        let destination = into.get_mut(start..stop).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::StepRangeOutOfBounds {
                                offset: range.offset(),
                                length: range.length(),
                                elements: output_width as u64,
                            })
                        })?;
                        if destination.len() != values.len() {
                            return Err(CollectiveError::new(
                                CollectiveErrorKind::ContributionLengthMismatch {
                                    rank: source.get(),
                                    expected: destination.len() as u64,
                                    found: values.len() as u64,
                                },
                            ));
                        }
                        destination.copy_from_slice(&values);
                    }
                    ReductionStep::Exchange {
                        target,
                        source,
                        block,
                    } => {
                        let block_width = elements
                            .checked_div(member_count)
                            .filter(|width| *width > 0)
                            .ok_or_else(|| {
                                CollectiveError::new(
                                    CollectiveErrorKind::ElementCountNotDivisible {
                                        elements: elements as u64,
                                        members: member_count as u64,
                                    },
                                )
                            })?;
                        let read = block_range(*block, block_width)?;
                        let (read_start, read_stop) = read.bounds(elements as u64)?;
                        let from = accumulators.get(source).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::MissingContribution {
                                rank: source.get(),
                            })
                        })?;
                        let values = from
                            .get(read_start..read_stop)
                            .ok_or_else(|| {
                                CollectiveError::new(CollectiveErrorKind::StepRangeOutOfBounds {
                                    offset: read.offset(),
                                    length: read.length(),
                                    elements: from.len() as u64,
                                })
                            })?
                            .to_vec();
                        let write = block_range(source.get(), block_width)?;
                        let (write_start, write_stop) = write.bounds(output_width as u64)?;
                        let into = outputs.get_mut(target).ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::RankOutOfRange {
                                rank: target.get(),
                                members: members.len(),
                            })
                        })?;
                        let destination =
                            into.get_mut(write_start..write_stop).ok_or_else(|| {
                                CollectiveError::new(CollectiveErrorKind::StepRangeOutOfBounds {
                                    offset: write.offset(),
                                    length: write.length(),
                                    elements: output_width as u64,
                                })
                            })?;
                        destination.copy_from_slice(&values);
                    }
                }
            }
            Ok(outputs)
        }
    };
}

/// Combines two values under a reduction. One function, so the two element types cannot disagree
/// about what `Max` does to a pair.
fn combine<T: PartialOrd + std::ops::Add<Output = T> + Copy>(
    reduction: ReductionOperator,
    left: T,
    right: T,
) -> T {
    match reduction {
        ReductionOperator::Sum => left + right,
        // Written as a comparison rather than `f32::max`, because `f32::max` answers for a `NaN`
        // and this crate has already refused every `NaN` before a step runs. A comparison that
        // could see one would be a second, quieter policy.
        ReductionOperator::Max => {
            if right > left {
                right
            } else {
                left
            }
        }
        ReductionOperator::Min => {
            if right < left {
                right
            } else {
                left
            }
        }
    }
}

/// The range of block `index` in a buffer of `width`-element blocks.
fn block_range(index: u32, width: usize) -> CollectiveResult<ElementRange> {
    let offset = u64::from(index)
        .checked_mul(width as u64)
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    ElementRange::new(offset, width as u64)
}

reduction_engine!(stage_f32, run_f32, f32, as_f32, ElementKind::F32);
reduction_engine!(stage_f64, run_f64, f64, as_f64, ElementKind::F64);
