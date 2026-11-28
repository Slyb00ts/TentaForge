// =============================================================================
// File: parallelism.rs
// Description: DP, TP, PP, EP, CP and SP, assigned per region and validated as a combination —
//              because chapter 27's example is six different strategies in one model.
// Example: ParallelismStrategy::new(&[(Tensor, 8)], RegionShape::Dense, &DeviceSet::range(0, 7)?)?
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::ops::CollectiveKind;
use std::collections::BTreeMap;

/// The six kinds chapter 27 names, and no seventh.
///
/// **Closed, and without a `Default`.** A kind nobody has handled must break a build rather than
/// fall into a wildcard arm, and a region whose parallelism was never declared must be refused
/// rather than quietly replicated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParallelismKind {
    /// DP — whole replicas, different data.
    Data,
    /// TP — one operator's tensors split across devices.
    Tensor,
    /// PP — different layers on different devices.
    Pipeline,
    /// EP — different experts on different devices.
    Expert,
    /// CP — the context split across devices for attention.
    Context,
    /// SP — activations split along the sequence axis inside a layer.
    Sequence,
}

impl ParallelismKind {
    /// Every kind, in the order the canonical encoding writes them.
    pub const ALL: [Self; 6] = [
        Self::Data,
        Self::Tensor,
        Self::Pipeline,
        Self::Expert,
        Self::Context,
        Self::Sequence,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Data => "data",
            Self::Tensor => "tensor",
            Self::Pipeline => "pipeline",
            Self::Expert => "expert",
            Self::Context => "context",
            Self::Sequence => "sequence",
        }
    }

    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::Data => 1,
            Self::Tensor => 2,
            Self::Pipeline => 3,
            Self::Expert => 4,
            Self::Context => 5,
            Self::Sequence => 6,
        }
    }

    /// Reads a kind from the canonical spelling, refusing anything else.
    ///
    /// There is no `"dp" | "data-parallel" | _ => Data` here. An unknown spelling is a refusal:
    /// a configuration that says `tensro=8` must stop, not run replicated and be fast enough that
    /// nobody looks.
    pub fn parse(text: &str) -> CollectiveResult<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str() == text)
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::UnknownParallelismKind))
    }

    /// Reads a kind from its wire code, refusing anything else.
    pub fn from_code(code: u16) -> CollectiveResult<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.code() == code)
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::UnknownParallelismKind))
    }

    /// Which collectives a region running this kind at a degree above one has to be able to do.
    ///
    /// Data as a list rather than a comment: `ShardDescriptor` declares its required collectives
    /// and a region's declaration is checked against this, so "TP needs an all-reduce" is a value
    /// something can disagree with.
    #[must_use]
    pub fn required_collectives(self) -> Vec<CollectiveKind> {
        match self {
            // Gradient and activation reduction across replicas.
            Self::Data => vec![CollectiveKind::AllReduce],
            // A split operator's partial sums are summed, and a sequence-parallel neighbour needs
            // the scattered form as well.
            Self::Tensor => vec![
                CollectiveKind::AllReduce,
                CollectiveKind::ReduceScatter,
                CollectiveKind::AllGather,
            ],
            // Stage to stage is point-to-point, not a collective. The empty list is the finding,
            // not an omission: pipeline parallelism needs the transport, which is `TF-P02-025`.
            Self::Pipeline => Vec::new(),
            // Tokens to their experts and the results back.
            Self::Expert => vec![
                CollectiveKind::AllToAll,
                CollectiveKind::ExpertDispatch,
                CollectiveKind::ExpertCombine,
            ],
            // Attention over a split context reduces across the split.
            Self::Context => vec![CollectiveKind::AllReduce, CollectiveKind::AllGather],
            // Sequence-parallel activations are gathered before a full-width operator and
            // scattered after it.
            Self::Sequence => vec![CollectiveKind::AllGather, CollectiveKind::ReduceScatter],
        }
    }
}

/// One device a region is placed on.
///
/// A named index rather than a position in a count. Chapter 27's example places a vision encoder on
/// `GPU0..1` and a language stack on `GPU2..7`; a count cannot tell those two placements apart from
/// two regions on the same two devices, which is what made half that example inexpressible here
/// until 2026-08-24.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceIndex(u32);

impl DeviceIndex {
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The devices one region is placed on: a non-empty, ordered set with no repeats.
///
/// Ordered and deduplicated at admission, so two callers that named the same devices in different
/// orders build the same value and a device named twice is a refusal rather than a device counted
/// twice.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceSet {
    devices: Vec<DeviceIndex>,
}

impl DeviceSet {
    /// Builds a device set, refusing an empty placement and a repeated device.
    pub fn new(devices: &[u32]) -> CollectiveResult<Self> {
        if devices.is_empty() {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyDeviceSet));
        }
        let mut ordered: Vec<DeviceIndex> = devices.iter().copied().map(DeviceIndex::new).collect();
        ordered.sort_unstable();
        for pair in ordered.windows(2) {
            if let [left, right] = pair
                && left == right
            {
                return Err(CollectiveError::new(CollectiveErrorKind::DuplicateDevice {
                    device: left.get(),
                }));
            }
        }
        Ok(Self { devices: ordered })
    }

    /// The inclusive range `first..=last`, which is how chapter 27 writes a placement.
    pub fn range(first: u32, last: u32) -> CollectiveResult<Self> {
        if last < first {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyDeviceSet));
        }
        let devices: Vec<u32> = (first..=last).collect();
        Self::new(&devices)
    }

    #[must_use]
    pub fn len(&self) -> u64 {
        self.devices.len() as u64
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        // Unbuildable, and said out loud rather than left to a reader to infer from the
        // constructor: `DeviceSet::new` refuses an empty slice.
        self.devices.is_empty()
    }

    #[must_use]
    pub fn devices(&self) -> &[DeviceIndex] {
        &self.devices
    }

    #[must_use]
    pub fn contains(&self, device: DeviceIndex) -> bool {
        self.devices.binary_search(&device).is_ok()
    }

    /// Whether these two placements share no device.
    ///
    /// This is the question chapter 27's last two rows ask — a vision encoder on `GPU0..1` and a
    /// language stack on `GPU2..7` are disjoint — and it cannot be asked of a device count.
    #[must_use]
    pub fn is_disjoint(&self, other: &Self) -> bool {
        !self.devices.iter().any(|device| other.contains(*device))
    }
}

/// What a region is, for the purpose of deciding which parallelism kinds are legal on it.
///
/// Closed and without a `Default`: "the caller did not say" must not decode as "dense".
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionShape {
    /// A dense region: embedding, attention, an output head.
    Dense,
    /// A mixture-of-experts region, carrying a routing spec.
    MixtureOfExperts { experts: u32 },
}

/// One region's parallelism, as a validated combination.
///
/// Chapter 27's example is the reason this is per region and not global: embedding replicated,
/// attention `TP=8`, MoE `TP=2, EP=4`, output head `TP=4`. A single global degree cannot express
/// that, and a combination outside the legal set is **refused**, never normalized into the nearest
/// legal one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParallelismStrategy {
    degrees: BTreeMap<ParallelismKind, u32>,
    shape: RegionShape,
    width: u64,
    /// Which devices, not how many. Added 2026-08-24: the last two rows of chapter 27's example —
    /// `Vision encoder: GPU0..1`, `Language: GPU2..7` — and this card's Scope sentence about
    /// disjoint device sets were not expressible while this type carried only a count.
    devices: DeviceSet,
}

impl ParallelismStrategy {
    /// Builds and validates a region's strategy.
    ///
    /// `devices` is **which** devices the region is placed on. The rules, each of them a refusal
    /// somebody can trip:
    ///
    /// 1. an empty declaration is refused — replication is `Data` at degree one, said out loud;
    /// 2. a kind declared twice is refused, rather than the second silently winning;
    /// 3. a degree of zero is refused;
    /// 4. `Expert` on a region with no routing spec is refused — there is nothing to be
    ///    expert-parallel over;
    /// 5. an expert degree above the expert count is refused;
    /// 6. the degrees have to multiply to exactly the size of the device set. A product that is
    ///    short leaves devices holding nothing; a product that is long asks for devices the region
    ///    does not have. Neither is rounded.
    pub fn new(
        declared: &[(ParallelismKind, u32)],
        shape: RegionShape,
        devices: &DeviceSet,
    ) -> CollectiveResult<Self> {
        if declared.is_empty() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::EmptyParallelismStrategy,
            ));
        }
        let mut degrees = BTreeMap::new();
        let mut width: u64 = 1;
        for (kind, degree) in declared {
            if *degree == 0 {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::ZeroParallelismDegree {
                        kind: kind.as_str(),
                    },
                ));
            }
            if degrees.insert(*kind, *degree).is_some() {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::DuplicateParallelismKind {
                        kind: kind.as_str(),
                    },
                ));
            }
            width = width.checked_mul(u64::from(*degree)).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::ParallelismArithmeticOverflow)
            })?;
        }
        if let Some(expert_degree) = degrees.get(&ParallelismKind::Expert) {
            match shape {
                RegionShape::Dense => {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::ExpertParallelismWithoutRouting,
                    ));
                }
                RegionShape::MixtureOfExperts { experts } => {
                    if *expert_degree > experts {
                        return Err(CollectiveError::new(
                            CollectiveErrorKind::ExpertDegreeExceedsExperts {
                                degree: *expert_degree,
                                experts,
                            },
                        ));
                    }
                }
            }
        }
        if width != devices.len() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ParallelismWidthMismatch {
                    product: width,
                    devices: devices.len(),
                },
            ));
        }
        Ok(Self {
            degrees,
            shape,
            width,
            devices: devices.clone(),
        })
    }

    /// The devices this region is placed on.
    #[must_use]
    pub const fn devices(&self) -> &DeviceSet {
        &self.devices
    }

    #[must_use]
    pub const fn degrees(&self) -> &BTreeMap<ParallelismKind, u32> {
        &self.degrees
    }

    #[must_use]
    pub const fn shape(&self) -> RegionShape {
        self.shape
    }

    /// How many devices the combination spans.
    #[must_use]
    pub const fn width(&self) -> u64 {
        self.width
    }

    #[must_use]
    pub fn degree_of(&self, kind: ParallelismKind) -> Option<u32> {
        self.degrees.get(&kind).copied()
    }

    /// Every collective this region needs, from the kinds whose degree is above one.
    ///
    /// Degree one is the identity: a `TP=1` region does not reduce across anything, so listing an
    /// all-reduce for it would make the requirement set meaningless.
    #[must_use]
    pub fn required_collectives(&self) -> Vec<CollectiveKind> {
        let mut required: Vec<CollectiveKind> = self
            .degrees
            .iter()
            .filter(|(_, degree)| **degree > 1)
            .flat_map(|(kind, _)| kind.required_collectives())
            .collect();
        required.sort_unstable();
        required.dedup();
        required
    }
}

/// One model's regions, each with its own strategy.
///
/// A map rather than a single strategy, because chapter 27's whole point is that a vision encoder
/// on `GPU0..1` and a language stack on `GPU2..7` are one model with two placements.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionParallelismMap {
    regions: BTreeMap<RegionName, ParallelismStrategy>,
}

/// The name of a region a strategy is assigned to.
///
/// Text rather than a graph-local `RegionId`: a plan's regions outlive the module that produced
/// them, and `tenta_ir::RegionId` means something inside one module and nothing outside it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionName(String);

impl RegionName {
    /// Builds a region name, refusing anything outside the canonical charset the rest of the tree
    /// spells reproducible names in.
    pub fn new(text: &str) -> CollectiveResult<Self> {
        let legal = !text.is_empty()
            && text
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if legal {
            Ok(Self(text.to_owned()))
        } else {
            Err(CollectiveError::new(
                CollectiveErrorKind::MalformedRegionName,
            ))
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl RegionParallelismMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Assigns a strategy to a region, refusing a second assignment to the same region.
    ///
    /// **The check happens before the mutation, and that ordering is the contract.** Until
    /// 2026-08-24 this was `self.regions.insert(..).is_some()`, which installs the new value before
    /// it returns the old one, so the second strategy *did* silently win — the exact thing
    /// [`CollectiveErrorKind::DuplicateRegionAssignment`]'s own doc says it does not — and
    /// [`Self::strategy_of`] is public, so the corrupted map was observable after the refusal.
    pub fn assign(
        &mut self,
        region: RegionName,
        strategy: ParallelismStrategy,
    ) -> CollectiveResult<()> {
        if self.regions.contains_key(&region) {
            return Err(CollectiveError::new(
                CollectiveErrorKind::DuplicateRegionAssignment,
            ));
        }
        self.regions.insert(region, strategy);
        Ok(())
    }

    #[must_use]
    pub fn strategy_of(&self, region: &RegionName) -> Option<&ParallelismStrategy> {
        self.regions.get(region)
    }

    #[must_use]
    pub const fn regions(&self) -> &BTreeMap<RegionName, ParallelismStrategy> {
        &self.regions
    }
}
