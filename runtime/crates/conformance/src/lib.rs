// =============================================================================
// File: lib.rs
// Description: Correctness-first differential observations and exact per-source comparison reports.
// Example: DifferentialReport::evaluate(identity, observations)
// =============================================================================
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

pub mod backend_matrix;
pub mod numeric;

pub use backend_matrix::{
    BackendConformanceMatrix, ConformanceArea, MatrixRow, RowOutcome, RowReach,
};
pub use numeric::{ADR0002_RELATIVE_CEILING, FloatAgreement, RelativeTolerance};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ObservationSource {
    CpuReference,
    AmdNative,
    VulkanRadvOracle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    FillU32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaseIdentity {
    pub operation: Operation,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub fill_value: u32,
    pub seed: u64,
    pub input_sha256: [u8; 32],
}

impl CaseIdentity {
    pub fn validate(&self) -> Result<usize, ConformanceError> {
        if self.shape.is_empty() || self.shape.contains(&0) || self.input_sha256 == [0; 32] {
            return Err(ConformanceError::InvalidIdentity);
        }
        self.shape.iter().try_fold(1usize, |elements, dimension| {
            elements
                .checked_mul(*dimension)
                .ok_or(ConformanceError::InvalidIdentity)
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    pub identity: CaseIdentity,
    pub source: ObservationSource,
    pub values: Vec<u32>,
    pub elapsed_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstMismatch {
    pub index: usize,
    pub expected: u32,
    pub actual: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceComparison {
    pub source: ObservationSource,
    pub exact: bool,
    pub mismatch_count: usize,
    pub first_mismatch: Option<FirstMismatch>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DifferentialReport {
    pub identity: CaseIdentity,
    pub comparisons: Vec<SourceComparison>,
    pub timings_ns: BTreeMap<ObservationSource, u64>,
}

impl DifferentialReport {
    pub fn evaluate(
        identity: CaseIdentity,
        observations: Vec<Observation>,
    ) -> Result<Self, ConformanceError> {
        let elements = identity.validate()?;
        let mut by_source = BTreeMap::new();
        let mut timings_ns = BTreeMap::new();
        for observation in observations {
            if observation.identity != identity {
                return Err(ConformanceError::IdentityMismatch(observation.source));
            }
            if observation.values.len() != elements {
                return Err(ConformanceError::LengthMismatch {
                    source: observation.source,
                    expected: elements,
                    actual: observation.values.len(),
                });
            }
            let source = observation.source;
            if let Some(elapsed_ns) = observation.elapsed_ns {
                timings_ns.insert(source, elapsed_ns);
            }
            if by_source.insert(source, observation.values).is_some() {
                return Err(ConformanceError::DuplicateSource(source));
            }
        }
        let cpu = by_source.get(&ObservationSource::CpuReference).ok_or(
            ConformanceError::MissingSource(ObservationSource::CpuReference),
        )?;
        if !by_source.contains_key(&ObservationSource::AmdNative) {
            return Err(ConformanceError::MissingSource(
                ObservationSource::AmdNative,
            ));
        }
        let comparisons = by_source
            .iter()
            .filter(|(source, _)| **source != ObservationSource::CpuReference)
            .map(|(source, values)| compare_exact(*source, cpu, values))
            .collect();
        Ok(Self {
            identity,
            comparisons,
            timings_ns,
        })
    }

    pub fn mandatory_sources_are_exact(&self) -> bool {
        self.comparisons
            .iter()
            .find(|comparison| comparison.source == ObservationSource::AmdNative)
            .is_some_and(|comparison| comparison.exact)
    }

    pub fn comparison(&self, source: ObservationSource) -> Option<&SourceComparison> {
        self.comparisons
            .iter()
            .find(|comparison| comparison.source == source)
    }
}

fn compare_exact(source: ObservationSource, expected: &[u32], actual: &[u32]) -> SourceComparison {
    let mut mismatch_count = 0;
    let mut first_mismatch = None;
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        if expected != actual {
            mismatch_count += 1;
            first_mismatch.get_or_insert(FirstMismatch {
                index,
                expected: *expected,
                actual: *actual,
            });
        }
    }
    SourceComparison {
        source,
        exact: mismatch_count == 0,
        mismatch_count,
        first_mismatch,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConformanceError {
    InvalidIdentity,
    IdentityMismatch(ObservationSource),
    LengthMismatch {
        source: ObservationSource,
        expected: usize,
        actual: usize,
    },
    DuplicateSource(ObservationSource),
    MissingSource(ObservationSource),
    /// A relative tolerance that is not a positive number. A comparison needs one that was written
    /// down, and zero is not one.
    ToleranceNotDeclared,
    /// A relative tolerance wider than `ADR-0002` allows against the exact CPU reference.
    ToleranceAboveProfileCeiling,
    /// Two sides of a float comparison with different lengths.
    ComparisonLengthMismatch {
        expected: usize,
        actual: usize,
    },
    /// A float comparison with nothing in it.
    EmptyComparison,
    /// A float comparison where one side holds a value that is not a number. Chapter 36 requires
    /// this to fail always, so it is refused before any difference is taken.
    NonFiniteComparison,
}

impl fmt::Display for ConformanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ConformanceError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> CaseIdentity {
        CaseIdentity {
            operation: Operation::FillU32,
            shape: vec![4],
            dtype: DType::U32,
            fill_value: 7,
            seed: 7,
            input_sha256: [1; 32],
        }
    }

    fn observation(source: ObservationSource, values: Vec<u32>) -> Observation {
        Observation {
            identity: identity(),
            source,
            values,
            elapsed_ns: None,
        }
    }

    #[test]
    fn cpu_and_native_exact_match_passes() {
        let report = DifferentialReport::evaluate(
            identity(),
            vec![
                observation(ObservationSource::CpuReference, vec![7; 4]),
                observation(ObservationSource::AmdNative, vec![7; 4]),
            ],
        )
        .expect("valid observations");
        assert!(report.mandatory_sources_are_exact());
    }

    #[test]
    fn oracle_disagreement_remains_independent() {
        let report = DifferentialReport::evaluate(
            identity(),
            vec![
                observation(ObservationSource::CpuReference, vec![7; 4]),
                observation(ObservationSource::AmdNative, vec![7; 4]),
                observation(ObservationSource::VulkanRadvOracle, vec![7, 7, 8, 7]),
            ],
        )
        .expect("valid observations");
        assert!(report.mandatory_sources_are_exact());
        assert_eq!(
            report
                .comparison(ObservationSource::VulkanRadvOracle)
                .expect("oracle comparison")
                .mismatch_count,
            1
        );
    }

    #[test]
    fn timing_does_not_change_correctness() {
        let mut native = observation(ObservationSource::AmdNative, vec![7; 4]);
        native.elapsed_ns = Some(u64::MAX);
        let report = DifferentialReport::evaluate(
            identity(),
            vec![
                observation(ObservationSource::CpuReference, vec![7; 4]),
                native,
            ],
        )
        .expect("valid observations");
        assert!(report.mandatory_sources_are_exact());
        assert_eq!(
            report.timings_ns.get(&ObservationSource::AmdNative),
            Some(&u64::MAX)
        );
    }

    #[test]
    fn invalid_identity_is_rejected() {
        let mut invalid = identity();
        invalid.input_sha256 = [0; 32];
        assert_eq!(
            DifferentialReport::evaluate(invalid, Vec::new()),
            Err(ConformanceError::InvalidIdentity)
        );
    }

    #[test]
    fn mismatched_fingerprint_is_rejected() {
        let mut native = observation(ObservationSource::AmdNative, vec![7; 4]);
        native.identity.input_sha256 = [2; 32];
        assert_eq!(
            DifferentialReport::evaluate(
                identity(),
                vec![
                    observation(ObservationSource::CpuReference, vec![7; 4]),
                    native
                ],
            ),
            Err(ConformanceError::IdentityMismatch(
                ObservationSource::AmdNative
            ))
        );
    }

    #[test]
    fn wrong_length_is_rejected() {
        assert_eq!(
            DifferentialReport::evaluate(
                identity(),
                vec![
                    observation(ObservationSource::CpuReference, vec![7; 4]),
                    observation(ObservationSource::AmdNative, vec![7; 3]),
                ],
            ),
            Err(ConformanceError::LengthMismatch {
                source: ObservationSource::AmdNative,
                expected: 4,
                actual: 3,
            })
        );
    }

    #[test]
    fn duplicate_source_is_rejected() {
        assert_eq!(
            DifferentialReport::evaluate(
                identity(),
                vec![
                    observation(ObservationSource::CpuReference, vec![7; 4]),
                    observation(ObservationSource::AmdNative, vec![7; 4]),
                    observation(ObservationSource::AmdNative, vec![7; 4]),
                ],
            ),
            Err(ConformanceError::DuplicateSource(
                ObservationSource::AmdNative
            ))
        );
    }

    #[test]
    fn missing_required_source_is_rejected() {
        assert_eq!(
            DifferentialReport::evaluate(
                identity(),
                vec![observation(ObservationSource::CpuReference, vec![7; 4])],
            ),
            Err(ConformanceError::MissingSource(
                ObservationSource::AmdNative
            ))
        );
    }

    #[test]
    fn wrong_value_reports_the_first_mismatch() {
        let report = DifferentialReport::evaluate(
            identity(),
            vec![
                observation(ObservationSource::CpuReference, vec![7; 4]),
                observation(ObservationSource::AmdNative, vec![7, 8, 7, 9]),
            ],
        )
        .expect("valid observations");
        assert_eq!(
            report
                .comparison(ObservationSource::AmdNative)
                .expect("native comparison")
                .first_mismatch,
            Some(FirstMismatch {
                index: 1,
                expected: 7,
                actual: 8,
            })
        );
    }
}
