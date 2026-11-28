// =============================================================================
// File: residency.rs
// Description: Chapter 19.1: a residency budget per device and tenant, eviction as a policy
//              decision, cold start measured in three parts, and admission that requires a
//              reservation for a model that is not resident.
// Example: let reservation = ledger.reserve(key, device, tenant, bytes)?;
// =============================================================================

//! > eviction or swap of a whole model under memory pressure is a policy operation
//! > (LRU/priority/pinning), **never a side effect of allocation**
//!
//! That sentence is the whole shape of this module. [`ResidencyLedger::reserve`] refuses when the
//! budget cannot hold the model; it does not look for something to throw out.
//! [`ResidencyLedger::evict`] is the only function that removes a resident, it takes a policy by
//! value, and it refuses when the policy has no candidate it may take. There is no path from an
//! allocation to an eviction, and `model_eviction_is_policy_not_allocation` proves it by comparing
//! the resident set before and after a refused reservation.
//!
//! > admission control reserves budgets both per request and per model; admitting a request to
//! > a non-resident model requires a prior reservation of resources for its materialization
//!
//! [`ResidencyLedger::admit_request`] is that: resident, or holding a reservation, or refused.

use crate::error::{ModelArithmeticSite, ModelRuntimeRefusal, ModelRuntimeResult};
use crate::manifest::ModelBundleVersion;
use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;
use tenta_core_types::{DeviceId, TenantId};
use tenta_plan::ModelBundleId;

/// Which model, at which version, is resident.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResidentModelKey {
    bundle: ModelBundleId,
    version: ModelBundleVersion,
}

impl ResidentModelKey {
    #[must_use]
    pub const fn new(bundle: ModelBundleId, version: ModelBundleVersion) -> Self {
        Self { bundle, version }
    }

    #[must_use]
    pub const fn bundle(&self) -> &ModelBundleId {
        &self.bundle
    }

    #[must_use]
    pub const fn version(&self) -> ModelBundleVersion {
        self.version
    }
}

impl fmt::Display for ResidentModelKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.bundle.as_str(), self.version)
    }
}

/// One phase of a cold start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ColdStartPhase {
    /// Getting the weights into the device's memory.
    WeightLoad,
    /// Compiling the plans the model will execute.
    PlanCompilation,
    /// The first executions, before the model is warm.
    Warmup,
}

impl ColdStartPhase {
    /// All three. Chapter 19.1 names exactly these, and a report is checked against this list
    /// rather than against three remembered field names.
    pub const ALL: &'static [Self] = &[Self::WeightLoad, Self::PlanCompilation, Self::Warmup];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WeightLoad => "weight load",
            Self::PlanCompilation => "plan compilation",
            Self::Warmup => "warmup",
        }
    }
}

impl fmt::Display for ColdStartPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a cold start cost, per phase.
///
/// Three numbers, not one. Chapter 19.1 asks for them separately because they are paid to different
/// things and a router that wants to send the first requests to a warm replica needs to know which
/// of the three it would be avoiding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdStartReport {
    weight_load: Duration,
    plan_compilation: Duration,
    warmup: Duration,
}

impl ColdStartReport {
    #[must_use]
    pub const fn phase(&self, phase: ColdStartPhase) -> Duration {
        match phase {
            ColdStartPhase::WeightLoad => self.weight_load,
            ColdStartPhase::PlanCompilation => self.plan_compilation,
            ColdStartPhase::Warmup => self.warmup,
        }
    }

    /// The sum, refusing one that would not fit.
    pub fn total(&self) -> ModelRuntimeResult<Duration> {
        let mut total = Duration::ZERO;
        for phase in ColdStartPhase::ALL {
            total = total.checked_add(self.phase(*phase)).ok_or(
                ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::ColdStartTotal,
                },
            )?;
        }
        Ok(total)
    }
}

/// Records the three phases, refusing a report with one missing.
///
/// A cold start with an unrecorded phase would read as a fast cold start, which is the failure mode
/// worth designing against: the number that is missing is the one somebody forgot to measure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdStartTimer {
    weight_load: Option<Duration>,
    plan_compilation: Option<Duration>,
    warmup: Option<Duration>,
}

impl ColdStartTimer {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            weight_load: None,
            plan_compilation: None,
            warmup: None,
        }
    }

    /// Records one phase. A second recording of the same phase replaces the first and is the
    /// caller's business; a phase never recorded is not.
    pub fn record(&mut self, phase: ColdStartPhase, elapsed: Duration) {
        match phase {
            ColdStartPhase::WeightLoad => self.weight_load = Some(elapsed),
            ColdStartPhase::PlanCompilation => self.plan_compilation = Some(elapsed),
            ColdStartPhase::Warmup => self.warmup = Some(elapsed),
        }
    }

    /// The report, refusing when a phase was never recorded.
    pub fn finish(self) -> ModelRuntimeResult<ColdStartReport> {
        for phase in ColdStartPhase::ALL {
            let recorded = match phase {
                ColdStartPhase::WeightLoad => self.weight_load,
                ColdStartPhase::PlanCompilation => self.plan_compilation,
                ColdStartPhase::Warmup => self.warmup,
            };
            if recorded.is_none() {
                return Err(ModelRuntimeRefusal::ColdStartPhaseMissing {
                    phase: phase.as_str(),
                });
            }
        }
        Ok(ColdStartReport {
            weight_load: self.weight_load.unwrap_or_default(),
            plan_compilation: self.plan_compilation.unwrap_or_default(),
            warmup: self.warmup.unwrap_or_default(),
        })
    }
}

/// How a policy chooses what to evict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelEvictionPolicy {
    /// The model nothing has touched for longest.
    LeastRecentlyUsed,
    /// The model with the lowest declared priority, ties broken by least recently used.
    LowestPriority,
}

impl ModelEvictionPolicy {
    pub const ALL: &'static [Self] = &[Self::LeastRecentlyUsed, Self::LowestPriority];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LeastRecentlyUsed => "least-recently-used",
            Self::LowestPriority => "lowest-priority",
        }
    }
}

impl fmt::Display for ModelEvictionPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A budget granted before a model is materialised.
///
/// It is not `Copy` and the ledger consumes it by value when the model becomes resident, so one
/// reservation cannot cover two materialisations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelReservation {
    key: ResidentModelKey,
    device: DeviceId,
    tenant: TenantId,
    bytes: u64,
}

impl ModelReservation {
    #[must_use]
    pub const fn key(&self) -> &ResidentModelKey {
        &self.key
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }
}

/// One resident model and what it costs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentModel {
    key: ResidentModelKey,
    device: DeviceId,
    tenant: TenantId,
    bytes: u64,
    priority: u32,
    pinned: bool,
    last_used: u64,
    cold_start: ColdStartReport,
}

impl ResidentModel {
    #[must_use]
    pub const fn key(&self) -> &ResidentModelKey {
        &self.key
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn priority(&self) -> u32 {
        self.priority
    }

    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        self.pinned
    }

    #[must_use]
    pub const fn cold_start(&self) -> ColdStartReport {
        self.cold_start
    }

    #[must_use]
    pub const fn last_used(&self) -> u64 {
        self.last_used
    }
}

/// Who is resident where, and what is left.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidencyLedger {
    budgets: BTreeMap<(DeviceId, TenantId), u64>,
    residents: BTreeMap<ResidentModelKey, ResidentModel>,
    reserved: BTreeMap<ResidentModelKey, ModelReservation>,
    clock: u64,
}

impl ResidencyLedger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares the budget one tenant has on one device.
    ///
    /// Redeclaring replaces it, which is what a configuration reload does. What it does not do is
    /// evict: a budget cut below what is resident makes the next reservation refuse, and eviction
    /// still has to be asked for.
    pub fn declare_budget(&mut self, device: DeviceId, tenant: TenantId, bytes: u64) {
        self.budgets.insert((device, tenant), bytes);
    }

    /// What this tenant has left on this device.
    pub fn available(&self, device: DeviceId, tenant: TenantId) -> ModelRuntimeResult<u64> {
        let budget = self.budgets.get(&(device, tenant)).copied().unwrap_or(0);
        let mut used: u64 = 0;
        for resident in self.residents.values() {
            if resident.device == device && resident.tenant == tenant {
                used = used.checked_add(resident.bytes).ok_or(
                    ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::ResidencyTotal,
                    },
                )?;
            }
        }
        for reservation in self.reserved.values() {
            if reservation.device == device && reservation.tenant == tenant {
                used = used.checked_add(reservation.bytes).ok_or(
                    ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::ResidencyTotal,
                    },
                )?;
            }
        }
        Ok(budget.saturating_sub(used))
    }

    /// Reserves the budget a materialisation will need.
    ///
    /// Refuses when the budget cannot hold it. **It does not evict.** A caller that wants room made
    /// asks for room to be made, through [`Self::evict`], and lives with the policy's answer.
    pub fn reserve(
        &mut self,
        key: ResidentModelKey,
        device: DeviceId,
        tenant: TenantId,
        bytes: u64,
    ) -> ModelRuntimeResult<ModelReservation> {
        if self.reserved.contains_key(&key) {
            return Err(ModelRuntimeRefusal::ResidencyReservationAlreadyHeld {
                model: key.to_string(),
            });
        }
        let available = self.available(device, tenant)?;
        if bytes > available {
            return Err(ModelRuntimeRefusal::ResidencyBudgetExhausted {
                model: key.to_string(),
                requested: bytes,
                available,
            });
        }
        let reservation = ModelReservation {
            key: key.clone(),
            device,
            tenant,
            bytes,
        };
        self.reserved.insert(key, reservation.clone());
        Ok(reservation)
    }

    /// Turns a reservation into a resident model.
    ///
    /// Takes the reservation by value, so the budget it held cannot be spent twice, and takes a
    /// complete [`ColdStartReport`], so a model cannot become resident without its three phases
    /// having been measured.
    pub fn materialize(
        &mut self,
        reservation: ModelReservation,
        priority: u32,
        pinned: bool,
        cold_start: ColdStartReport,
    ) -> ModelRuntimeResult<()> {
        let key = reservation.key.clone();
        let Some(retained) = self.reserved.get(&key).cloned() else {
            return Err(ModelRuntimeRefusal::ResidencyReservationMissing {
                model: key.to_string(),
            });
        };
        if retained != reservation {
            return Err(ModelRuntimeRefusal::ResidencyReservationMismatch {
                model: key.to_string(),
            });
        }
        if self.residents.contains_key(&key) {
            return Err(ModelRuntimeRefusal::DuplicateModelVersion {
                model: key.bundle().as_str().to_owned(),
                version: key.version().get(),
            });
        }
        let Some(retained) = self.reserved.remove(&key) else {
            return Err(ModelRuntimeRefusal::ResidencyReservationMissing {
                model: key.to_string(),
            });
        };
        self.clock = self.clock.saturating_add(1);
        self.residents.insert(
            key.clone(),
            ResidentModel {
                key,
                device: retained.device,
                tenant: retained.tenant,
                bytes: retained.bytes,
                priority,
                pinned,
                last_used: self.clock,
                cold_start,
            },
        );
        Ok(())
    }

    /// Admits a request for a model.
    ///
    /// Resident, or holding a reservation for its materialisation, or refused. There is no third
    /// answer and no path that admits the request and materialises the model afterwards.
    pub fn admit_request(&mut self, key: &ResidentModelKey) -> ModelRuntimeResult<()> {
        if let Some(resident) = self.residents.get_mut(key) {
            self.clock = self.clock.saturating_add(1);
            resident.last_used = self.clock;
            return Ok(());
        }
        if self.reserved.contains_key(key) {
            return Ok(());
        }
        Err(ModelRuntimeRefusal::ResidencyReservationMissing {
            model: key.to_string(),
        })
    }

    /// Evicts one model, by policy.
    ///
    /// The only function that removes a resident. A pinned model is never a candidate, and a policy
    /// with no candidate refuses rather than taking the least-bad pinned one.
    pub fn evict(
        &mut self,
        policy: ModelEvictionPolicy,
        device: DeviceId,
        tenant: TenantId,
    ) -> ModelRuntimeResult<ResidentModelKey> {
        let mut candidates: Vec<&ResidentModel> = self
            .residents
            .values()
            .filter(|resident| {
                resident.device == device && resident.tenant == tenant && !resident.pinned
            })
            .collect();
        if candidates.is_empty() {
            let pinned = self
                .residents
                .values()
                .filter(|resident| {
                    resident.device == device && resident.tenant == tenant && resident.pinned
                })
                .count();
            return Err(ModelRuntimeRefusal::NoEvictionCandidate {
                pinned,
                resident: self.residents.len(),
            });
        }
        match policy {
            ModelEvictionPolicy::LeastRecentlyUsed => {
                candidates.sort_by_key(|resident| (resident.last_used, resident.key.clone()));
            }
            ModelEvictionPolicy::LowestPriority => {
                candidates.sort_by_key(|resident| {
                    (resident.priority, resident.last_used, resident.key.clone())
                });
            }
        }
        let chosen = candidates
            .first()
            .map(|resident| resident.key.clone())
            .ok_or(ModelRuntimeRefusal::NoEvictionCandidate {
                pinned: 0,
                resident: self.residents.len(),
            })?;
        self.residents.remove(&chosen);
        Ok(chosen)
    }

    /// Every resident model, in identity order.
    pub fn residents(&self) -> impl Iterator<Item = &ResidentModel> {
        self.residents.values()
    }

    #[must_use]
    pub fn is_resident(&self, key: &ResidentModelKey) -> bool {
        self.residents.contains_key(key)
    }

    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.residents.len()
    }
}
