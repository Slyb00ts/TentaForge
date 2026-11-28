// =============================================================================
// File: calibration.rs
// Description: Chapter 24's feedback loop: bounded, versioned updates that one anomaly cannot move.
// Example: model.update(CostAxis::Compute, &observations, &policy)?
// =============================================================================

//! Chapter 24: *telemetry updates the model. Updates are bounded, versioned and resistant to single
//! anomalies.*
//!
//! Three words, three mechanisms.
//!
//! **Versioned.** Every observation carries the schema it was produced under, and an update whose
//! observations were produced under another schema is refused. A cost model recalibrated from
//! numbers that mean something else is worse than one nobody calibrated.
//!
//! **Resistant to a single anomaly.** The target is the *median* of the batch, not its mean, and
//! the policy sets a minimum sample count so that a median exists to be robust. One outlier of any
//! size moves the median by at most one position, which is the property a mean does not have —
//! `a_single_anomaly_does_not_move_the_model` compares a batch against the same batch with one
//! reading multiplied by a hundred.
//!
//! **Bounded.** The coefficient moves toward the target by at most the declared step, so a model
//! calibrated against a pathological window walks rather than jumps, and a later window can walk it
//! back.

use crate::cost::{Confidence, CostAxis, CostEstimate, CostPoint};
use crate::error::{OverflowSite, SchedulerRefusal, SchedulerResult};
use std::collections::BTreeMap;
use std::fmt;
use tenta_plan::CostUnits;

/// The schema a cost model and its observations are written under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CostModelSchema(u32);

impl CostModelSchema {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for CostModelSchema {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "cost-model schema {}", self.0)
    }
}

/// How far one update may move a coefficient, and how many readings it needs first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibrationPolicy {
    minimum_samples: usize,
    maximum_step_per_mille: u32,
}

impl CalibrationPolicy {
    /// The smallest batch a median can be robust over.
    ///
    /// Two readings have no median that is a reading, and the "median" of two is their mean — which
    /// one anomaly moves by half its size. Three is the first count at which the middle reading is
    /// a reading.
    pub const MINIMUM_ROBUST_SAMPLES: usize = 3;

    /// Declares the policy, refusing a batch size no median is robust over and a step of nothing or
    /// of everything.
    pub fn declared(minimum_samples: usize, maximum_step_per_mille: u32) -> SchedulerResult<Self> {
        if minimum_samples < Self::MINIMUM_ROBUST_SAMPLES {
            return Err(SchedulerRefusal::CalibrationSampleTooSmall {
                observed: minimum_samples,
                required: Self::MINIMUM_ROBUST_SAMPLES,
            });
        }
        if maximum_step_per_mille == 0 || maximum_step_per_mille > 1_000 {
            return Err(SchedulerRefusal::ShareOutOfRange {
                per_mille: maximum_step_per_mille,
            });
        }
        Ok(Self {
            minimum_samples,
            maximum_step_per_mille,
        })
    }

    #[must_use]
    pub const fn minimum_samples(self) -> usize {
        self.minimum_samples
    }

    #[must_use]
    pub const fn maximum_step_per_mille(self) -> u32 {
        self.maximum_step_per_mille
    }
}

/// One reading, with the axis it is of and the schema it was produced under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CostObservation {
    schema: CostModelSchema,
    axis: CostAxis,
    observed: CostUnits,
}

impl CostObservation {
    #[must_use]
    pub const fn recorded(schema: CostModelSchema, axis: CostAxis, observed: CostUnits) -> Self {
        Self {
            schema,
            axis,
            observed,
        }
    }

    #[must_use]
    pub const fn schema(self) -> CostModelSchema {
        self.schema
    }

    #[must_use]
    pub const fn axis(self) -> CostAxis {
        self.axis
    }

    #[must_use]
    pub const fn observed(self) -> CostUnits {
        self.observed
    }
}

/// What an estimate is worth under one revision of one cost model.
///
/// The number never travels alone. The point it was taken at decides whether two numbers are
/// comparable at all, the confidence says how much either is believed, and the schema and revision
/// say which model produced them — two candidates scored under different revisions are two
/// candidates nobody has compared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedCost {
    value: CostUnits,
    point: CostPoint,
    confidence: Confidence,
    schema: CostModelSchema,
    revision: u64,
}

impl WeightedCost {
    #[must_use]
    pub const fn value(self) -> CostUnits {
        self.value
    }

    #[must_use]
    pub const fn point(self) -> CostPoint {
        self.point
    }

    #[must_use]
    pub const fn confidence(self) -> Confidence {
        self.confidence
    }

    #[must_use]
    pub const fn schema(self) -> CostModelSchema {
        self.schema
    }

    #[must_use]
    pub const fn revision(self) -> u64 {
        self.revision
    }

    /// Whether two costs may be compared: the same model, the same revision and the same point.
    ///
    /// It refuses rather than answering `false`, because "not comparable" and "larger" are two
    /// different answers and a caller that got `false` would read the second.
    pub fn comparable_with(self, other: Self) -> SchedulerResult<()> {
        if self.schema != other.schema {
            return Err(SchedulerRefusal::CostModelSchemaMismatch {
                expected: self.schema.get(),
                found: other.schema.get(),
            });
        }
        if self.revision != other.revision {
            return Err(SchedulerRefusal::CostModelRevisionsDiffer {
                expected: self.revision,
                found: other.revision,
            });
        }
        if self.point != other.point {
            return Err(SchedulerRefusal::CostPointsDiffer {
                expected: self.point,
                found: other.point,
            });
        }
        Ok(())
    }
}

/// The calibrated coefficients, one per axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostModel {
    schema: CostModelSchema,
    revision: u64,
    coefficients: BTreeMap<CostAxis, CostUnits>,
}

impl CostModel {
    /// Declares the model, refusing the first axis that is absent or given twice.
    ///
    /// There is no `Default`. A coefficient nobody declared would be zero by omission, and a cost
    /// axis that silently costs nothing is a candidate that looks free.
    pub fn declared(
        schema: CostModelSchema,
        coefficients: &[(CostAxis, CostUnits)],
    ) -> SchedulerResult<Self> {
        let mut map = BTreeMap::new();
        for (axis, coefficient) in coefficients {
            if map.insert(*axis, *coefficient).is_some() {
                return Err(SchedulerRefusal::CalibrationAxisRepeated { axis: *axis });
            }
        }
        for axis in CostAxis::ALL {
            if !map.contains_key(axis) {
                return Err(SchedulerRefusal::CalibrationAxisAbsent { axis: *axis });
            }
        }
        Ok(Self {
            schema,
            revision: 1,
            coefficients: map,
        })
    }

    #[must_use]
    pub const fn schema(&self) -> CostModelSchema {
        self.schema
    }

    /// How many updates this model has taken. It moves on every accepted update, so two decisions
    /// taken under different revisions are distinguishable after the fact.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    pub fn coefficient_of(&self, axis: CostAxis) -> SchedulerResult<CostUnits> {
        self.coefficients
            .get(&axis)
            .copied()
            .ok_or(SchedulerRefusal::CalibrationAxisAbsent { axis })
    }

    /// What one candidate's estimate is worth under this model, at one point of it.
    ///
    /// This is the only consumer of a whole [`CostEstimate`] in the crate, and it is what makes the
    /// estimate more than a schema: every axis contributes its number at the point asked for, times
    /// the coefficient telemetry calibrated. The answer carries the estimate's own confidence and
    /// the point it stands on, because a number that has been separated from either is a number
    /// nobody can compare with another.
    pub fn evaluate(
        &self,
        estimate: &CostEstimate,
        point: CostPoint,
    ) -> SchedulerResult<WeightedCost> {
        let mut total = 0_u64;
        for axis in CostAxis::ALL {
            let value = estimate.axis(*axis).at(point);
            let coefficient = self.coefficient_of(*axis)?;
            let weighted =
                value
                    .get()
                    .checked_mul(coefficient.get())
                    .ok_or(SchedulerRefusal::Overflow {
                        site: OverflowSite::CostTotal,
                    })?;
            total = total
                .checked_add(weighted)
                .ok_or(SchedulerRefusal::Overflow {
                    site: OverflowSite::CostTotal,
                })?;
        }
        Ok(WeightedCost {
            value: CostUnits::new(total),
            point,
            confidence: estimate.confidence(),
            schema: self.schema,
            revision: self.revision,
        })
    }

    /// Calibrates one axis from a batch of readings.
    ///
    /// Every reading is checked before anything moves: a batch with one observation of the wrong
    /// schema or the wrong axis is refused whole, because a partly applied calibration is a model
    /// nobody can reproduce.
    pub fn update(
        &mut self,
        axis: CostAxis,
        observations: &[CostObservation],
        policy: &CalibrationPolicy,
    ) -> SchedulerResult<CostUnits> {
        for observation in observations {
            if observation.schema() != self.schema {
                return Err(SchedulerRefusal::CostModelSchemaMismatch {
                    expected: self.schema.get(),
                    found: observation.schema().get(),
                });
            }
            if observation.axis() != axis {
                return Err(SchedulerRefusal::CalibrationAxisMismatch {
                    expected: axis,
                    found: observation.axis(),
                });
            }
        }
        if observations.len() < policy.minimum_samples() {
            return Err(SchedulerRefusal::CalibrationSampleTooSmall {
                observed: observations.len(),
                required: policy.minimum_samples(),
            });
        }
        let target = Self::median(observations)?;
        let current = self.coefficient_of(axis)?;
        let next = Self::bounded_step(current, target, policy)?;
        self.coefficients.insert(axis, next);
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or(SchedulerRefusal::Overflow {
                site: OverflowSite::CalibrationStep,
            })?;
        Ok(next)
    }

    /// The middle reading of the batch.
    ///
    /// For an even count it is the lower of the two middle readings rather than their mean: a mean
    /// of two readings is moved by half of any anomaly that lands in the middle pair, and a reading
    /// is not.
    fn median(observations: &[CostObservation]) -> SchedulerResult<CostUnits> {
        let mut values: Vec<u64> = observations
            .iter()
            .map(|observation| observation.observed().get())
            .collect();
        values.sort_unstable();
        let middle = values.len() / 2;
        let middle = if values.len().is_multiple_of(2) {
            middle.saturating_sub(1)
        } else {
            middle
        };
        values.get(middle).copied().map(CostUnits::new).ok_or(
            SchedulerRefusal::CalibrationSampleTooSmall {
                observed: values.len(),
                required: CalibrationPolicy::MINIMUM_ROBUST_SAMPLES,
            },
        )
    }

    /// Moves `current` toward `target` by at most the declared step.
    ///
    /// The step is a fraction of the current value, with a floor of one unit so that a coefficient
    /// that is currently zero is not frozen there for ever by its own multiplication.
    fn bounded_step(
        current: CostUnits,
        target: CostUnits,
        policy: &CalibrationPolicy,
    ) -> SchedulerResult<CostUnits> {
        let step = current
            .get()
            .checked_mul(u64::from(policy.maximum_step_per_mille()))
            .ok_or(SchedulerRefusal::Overflow {
                site: OverflowSite::CalibrationStep,
            })?
            / 1_000;
        let step = step.max(1);
        if target.get() > current.get() {
            let ceiling = current
                .get()
                .checked_add(step)
                .ok_or(SchedulerRefusal::Overflow {
                    site: OverflowSite::CalibrationStep,
                })?;
            return Ok(CostUnits::new(target.get().min(ceiling)));
        }
        let floor = current.get().saturating_sub(step);
        Ok(CostUnits::new(target.get().max(floor)))
    }
}
