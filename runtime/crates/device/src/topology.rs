// =============================================================================
// File: topology.rs
// Description: The shared-resource half of a device profile: bandwidth domains, contention
//              domains, and the refusal to add nominal numbers that share one wire.
// Example: domain.aggregate_bandwidth()?  // Err until a contention model and a measurement exist
// =============================================================================

use crate::error::{AggregationRequirement, DeviceError, DeviceResult};
use std::fmt;
use std::num::NonZeroU64;

/// A node of the resource topology: a device, a NUMA domain, a memory, a switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TopologyNodeId(NonZeroU64);

/// A domain of shared physical bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandwidthDomainId(NonZeroU64);

/// A domain in which concurrent compute and copy interfere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentionDomainId(NonZeroU64);

macro_rules! topology_id {
    ($name:ident, $prefix:literal) => {
        impl $name {
            /// Builds the identity, refusing zero.
            pub fn new(raw: u64) -> DeviceResult<Self> {
                NonZeroU64::new(raw).map(Self).ok_or(DeviceError::Core(
                    tenta_core_types::CoreError::ZeroIdentity {
                        kind: tenta_core_types::IdentityKind::Device,
                    },
                ))
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}:{}", $prefix, self.0.get())
            }
        }
    };
}

topology_id!(TopologyNodeId, "topology-node");
topology_id!(BandwidthDomainId, "bandwidth-domain");
topology_id!(ContentionDomainId, "contention-domain");

/// A bandwidth figure and where it came from.
///
/// The provenance is part of the value because a nominal figure off a datasheet and a measured one
/// are not the same kind of claim, and the difference is exactly what decides whether arithmetic on
/// them is defensible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bandwidth {
    pub bytes_per_second: u64,
    pub provenance: BandwidthProvenance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BandwidthProvenance {
    /// Off a datasheet, a driver report or a profile file. Never additive across a shared domain.
    Nominal,
    /// Measured on this machine, under a stated concurrency.
    Measured,
}

/// How concurrent users of one physical resource interfere.
///
/// There is no "no contention" variant that means "ignore this": a domain whose model nobody has
/// established refuses to produce an aggregate at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentionModel {
    /// The measured aggregate under concurrent load, as a fraction of the summed nominal figures,
    /// in parts per thousand. Below one thousand means the members interfere.
    MeasuredSharedCeiling { efficiency_per_mille: u32 },
    /// The members provably do not share the resource, established by measurement rather than
    /// assumed from topology.
    MeasuredIndependent,
}

/// A set of nodes drawing on one physical bandwidth resource.
///
/// The whole point of the type is the refusal in [`BandwidthDomain::aggregate_bandwidth`]. On an
/// SoC, CPU, GPU and NPU each declare a figure, and adding them describes a machine that does not
/// exist.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BandwidthDomain {
    id: BandwidthDomainId,
    members: Vec<TopologyNodeId>,
    member_nominal: Vec<Bandwidth>,
    physical_resource: PhysicalBandwidthResource,
    contention: Option<ContentionModel>,
    measured_aggregate: Option<Bandwidth>,
}

/// What the members actually share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PhysicalBandwidthResource {
    HostDram,
    DeviceDram,
    Interconnect,
    Fabric,
}

impl BandwidthDomain {
    /// A domain as first discovered: members and their nominal figures, nothing measured yet.
    #[must_use]
    pub fn declared(
        id: BandwidthDomainId,
        physical_resource: PhysicalBandwidthResource,
        members: Vec<(TopologyNodeId, Bandwidth)>,
    ) -> Self {
        let (nodes, nominal) = members.into_iter().unzip();
        Self {
            id,
            members: nodes,
            member_nominal: nominal,
            physical_resource,
            contention: None,
            measured_aggregate: None,
        }
    }

    /// Attaches the contention model and the measurement that make an aggregate meaningful.
    #[must_use]
    pub fn with_measurement(mut self, contention: ContentionModel, aggregate: Bandwidth) -> Self {
        self.contention = Some(contention);
        self.measured_aggregate = Some(aggregate);
        self
    }

    #[must_use]
    pub const fn id(&self) -> BandwidthDomainId {
        self.id
    }

    #[must_use]
    pub fn members(&self) -> &[TopologyNodeId] {
        &self.members
    }

    #[must_use]
    pub const fn physical_resource(&self) -> PhysicalBandwidthResource {
        self.physical_resource
    }

    #[must_use]
    pub const fn contention_model(&self) -> Option<ContentionModel> {
        self.contention
    }

    /// The bandwidth the members have together, or the reason there is no such number yet.
    ///
    /// The nominal figures are deliberately not reachable as a sum through any method on this type.
    /// Summing them is the forbidden pattern named in the architecture, and the only reason it
    /// keeps happening is that the sum is easy to write and the refusal has to be built.
    pub fn aggregate_bandwidth(&self) -> DeviceResult<Bandwidth> {
        let Some(contention) = self.contention else {
            return Err(DeviceError::BandwidthAggregation {
                domain: self.id,
                missing: AggregationRequirement::ContentionModel,
            });
        };
        let Some(measured) = self.measured_aggregate else {
            return Err(DeviceError::BandwidthAggregation {
                domain: self.id,
                missing: AggregationRequirement::Measurement,
            });
        };
        // A measurement taken as nominal is not a measurement; and a model established without one
        // is the guess this refusal exists to stop.
        if measured.provenance != BandwidthProvenance::Measured {
            return Err(DeviceError::BandwidthAggregation {
                domain: self.id,
                missing: AggregationRequirement::Measurement,
            });
        }
        // The model and the number check each other. Without this, labelling the sum of the
        // members `Measured` walks straight past the refusal: the method whose only purpose is to
        // stop the naive sum would return the naive sum.
        if measured.bytes_per_second > self.ceiling(contention) {
            return Err(DeviceError::BandwidthAggregation {
                domain: self.id,
                missing: AggregationRequirement::ModelAgreement,
            });
        }
        Ok(measured)
    }

    /// The most the model admits, which is what an aggregate is checked against.
    ///
    /// Under a shared ceiling it is a fraction of the summed nominal figures; under measured
    /// independence it is the sum. Neither is ever *returned* as the aggregate: the answer is
    /// always the measurement, and this is only the bound the measurement has to fit inside.
    fn ceiling(&self, contention: ContentionModel) -> u64 {
        let nominal_sum = self.member_nominal.iter().fold(0_u64, |total, bandwidth| {
            total.saturating_add(bandwidth.bytes_per_second)
        });
        match contention {
            ContentionModel::MeasuredIndependent => nominal_sum,
            ContentionModel::MeasuredSharedCeiling {
                efficiency_per_mille,
            } => nominal_sum
                .saturating_mul(u64::from(efficiency_per_mille))
                .saturating_div(1_000),
        }
    }

    /// What the members claim on their own, for diagnostics that want to show the gap.
    #[must_use]
    pub fn member_nominal(&self) -> &[Bandwidth] {
        &self.member_nominal
    }
}

/// What the members of a contention domain compete for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContendedResource {
    ComputeUnits,
    CopyEngines,
    Encoders,
    LastLevelCache,
}

impl fmt::Display for ContendedResource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ComputeUnits => "compute units",
            Self::CopyEngines => "copy engines",
            Self::Encoders => "encoders",
            Self::LastLevelCache => "the last-level cache",
        })
    }
}

/// A set of nodes whose concurrent work interferes on one resource.
///
/// The sibling half of [`BandwidthDomain`]. Chapter 11.2 models what a partition shares with its
/// siblings through these two domains rather than by aggregating into the parent, and a partition
/// that shares its parent's compute units has to be able to say so — which needs members, not only
/// an identity number.
///
/// The refusal is the same shape as the bandwidth one: without a measured interference model there
/// is no efficiency figure to be had, and the absence is an error rather than "assume one".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentionDomain {
    id: ContentionDomainId,
    members: Vec<TopologyNodeId>,
    resource: ContendedResource,
    interference: Option<ContentionModel>,
}

impl ContentionDomain {
    #[must_use]
    pub fn declared(
        id: ContentionDomainId,
        resource: ContendedResource,
        members: Vec<TopologyNodeId>,
    ) -> Self {
        Self {
            id,
            members,
            resource,
            interference: None,
        }
    }

    /// Attaches the measured interference model.
    #[must_use]
    pub const fn with_interference(mut self, interference: ContentionModel) -> Self {
        self.interference = Some(interference);
        self
    }

    #[must_use]
    pub const fn id(&self) -> ContentionDomainId {
        self.id
    }

    #[must_use]
    pub fn members(&self) -> &[TopologyNodeId] {
        &self.members
    }

    #[must_use]
    pub const fn resource(&self) -> ContendedResource {
        self.resource
    }

    #[must_use]
    pub const fn interference_model(&self) -> Option<ContentionModel> {
        self.interference
    }

    /// Whether two nodes compete in this domain. Two nodes that are not both members do not
    /// contend *here*; this answers about this domain and never about the machine as a whole.
    #[must_use]
    pub fn contends(&self, one: TopologyNodeId, other: TopologyNodeId) -> bool {
        one != other && self.members.contains(&one) && self.members.contains(&other)
    }

    /// The fraction of nominal throughput the members keep when they run together, in parts per
    /// thousand, or the reason there is no such number.
    ///
    /// A domain with one member has nothing to contend with and keeps everything; more than one
    /// member and no measured model is a refusal, because "probably no interference" is exactly the
    /// assumption that puts a plan on bandwidth and compute that are not there.
    pub fn concurrent_efficiency_per_mille(&self) -> DeviceResult<u32> {
        if self.members.len() < 2 {
            return Ok(1_000);
        }
        let Some(model) = self.interference else {
            return Err(DeviceError::ContentionAggregation {
                domain: self.id,
                missing: AggregationRequirement::ContentionModel,
            });
        };
        Ok(match model {
            ContentionModel::MeasuredIndependent => 1_000,
            ContentionModel::MeasuredSharedCeiling {
                efficiency_per_mille,
            } => efficiency_per_mille,
        })
    }
}

/// What an opaque execution point costs, before telemetry has narrowed it.
///
/// A managed-graph accelerator has no memory spaces of its own to account, so this envelope is the
/// only thing a planner can budget against, and it is mandatory for that class of adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceFootprintEnvelope {
    pub bandwidth_domains: Vec<BandwidthDomainId>,
    pub contention_domains: Vec<ContentionDomainId>,
    pub max_memory_bytes: u64,
    pub max_concurrent_invocations: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(raw: u64) -> TopologyNodeId {
        TopologyNodeId::new(raw).expect("nonzero")
    }

    fn nominal(bytes_per_second: u64) -> Bandwidth {
        Bandwidth {
            bytes_per_second,
            provenance: BandwidthProvenance::Nominal,
        }
    }

    fn soc_domain() -> BandwidthDomain {
        BandwidthDomain::declared(
            BandwidthDomainId::new(1).expect("nonzero"),
            PhysicalBandwidthResource::HostDram,
            vec![
                (node(1), nominal(120_000_000_000)),
                (node(2), nominal(120_000_000_000)),
                (node(3), nominal(60_000_000_000)),
            ],
        )
    }

    #[test]
    fn bandwidth_domain_forbids_naive_sum() {
        let domain = soc_domain();
        let naive_sum: u64 = domain
            .member_nominal()
            .iter()
            .map(|bandwidth| bandwidth.bytes_per_second)
            .sum();
        assert_eq!(naive_sum, 300_000_000_000);

        // Three members of one DRAM domain, and no number to be had.
        assert_eq!(
            domain.aggregate_bandwidth(),
            Err(DeviceError::BandwidthAggregation {
                domain: domain.id(),
                missing: AggregationRequirement::ContentionModel,
            })
        );

        // A contention model without a measurement is still a guess.
        let modelled = soc_domain().with_measurement(
            ContentionModel::MeasuredSharedCeiling {
                efficiency_per_mille: 430,
            },
            nominal(300_000_000_000),
        );
        assert_eq!(
            modelled.aggregate_bandwidth(),
            Err(DeviceError::BandwidthAggregation {
                domain: modelled.id(),
                missing: AggregationRequirement::Measurement,
            })
        );

        // Labelling the naive sum as a measurement does not get it past the refusal either: the
        // model says the members interfere, and 300 GB/s is not a number that model admits.
        let mislabelled = soc_domain().with_measurement(
            ContentionModel::MeasuredSharedCeiling {
                efficiency_per_mille: 430,
            },
            Bandwidth {
                bytes_per_second: naive_sum,
                provenance: BandwidthProvenance::Measured,
            },
        );
        assert_eq!(
            mislabelled.aggregate_bandwidth(),
            Err(DeviceError::BandwidthAggregation {
                domain: mislabelled.id(),
                missing: AggregationRequirement::ModelAgreement,
            })
        );

        // With both, the answer is the measurement, and it is nowhere near the sum.
        let measured = soc_domain().with_measurement(
            ContentionModel::MeasuredSharedCeiling {
                efficiency_per_mille: 430,
            },
            Bandwidth {
                bytes_per_second: 129_000_000_000,
                provenance: BandwidthProvenance::Measured,
            },
        );
        let aggregate = measured.aggregate_bandwidth().expect("measured");
        assert_eq!(aggregate.bytes_per_second, 129_000_000_000);
        assert!(aggregate.bytes_per_second < naive_sum);
        assert_eq!(aggregate.provenance, BandwidthProvenance::Measured);
    }

    #[test]
    fn a_contention_domain_names_its_members_and_refuses_a_guess() {
        let domain = ContentionDomain::declared(
            ContentionDomainId::new(1).expect("nonzero"),
            ContendedResource::ComputeUnits,
            vec![node(1), node(2)],
        );
        // A partition and its parent are members of one domain, and the domain can say so. Before
        // this type existed there was only an identity number, so "what contends with what" had no
        // answer at all.
        assert!(domain.contends(node(1), node(2)));
        assert!(!domain.contends(node(1), node(3)));
        assert!(!domain.contends(node(1), node(1)));
        assert_eq!(domain.resource(), ContendedResource::ComputeUnits);

        // Two members and no measured model: no efficiency figure, the same refusal shape as the
        // bandwidth domain's.
        assert_eq!(
            domain.concurrent_efficiency_per_mille(),
            Err(DeviceError::ContentionAggregation {
                domain: domain.id(),
                missing: AggregationRequirement::ContentionModel,
            })
        );
        assert_eq!(
            domain
                .clone()
                .with_interference(ContentionModel::MeasuredSharedCeiling {
                    efficiency_per_mille: 620,
                })
                .concurrent_efficiency_per_mille(),
            Ok(620)
        );

        // One member contends with nobody, which is a fact rather than an assumption.
        let alone = ContentionDomain::declared(
            ContentionDomainId::new(2).expect("nonzero"),
            ContendedResource::CopyEngines,
            vec![node(4)],
        );
        assert_eq!(alone.concurrent_efficiency_per_mille(), Ok(1_000));
    }

    #[test]
    fn topology_identities_refuse_zero() {
        assert!(TopologyNodeId::new(0).is_err());
        assert!(BandwidthDomainId::new(0).is_err());
        assert!(ContentionDomainId::new(0).is_err());
        assert_eq!(node(7).to_string(), "topology-node:7");
    }
}
