// =============================================================================
// File: lifecycle.rs
// Description: Draining is the only way out. A backend stops taking work, waits for what it holds,
//              releases its devices, and only then may be detached.
// Example: lifecycle.begin_draining()?; lifecycle.detach()?
// =============================================================================

use crate::plugin::error::{ActiveResource, PluginRefusal, PluginResult, VariantSubject};
use crate::plugin::groups::{DrainingAdmission, GroupFunction};
use std::fmt;
use std::sync::{Arc, Mutex};

/// Where a backend is in its life.
///
/// Ordered as a sequence and transitioned one step at a time. There is no `Default`: a backend that
/// defaulted into `Active` would be one that never registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum LifecyclePhase {
    /// Registered, taking work.
    Active = 0,
    /// Marked draining. New work is refused; what is outstanding is still finishing.
    Draining = 1,
    /// Nothing is outstanding. Devices are still open.
    Quiesced = 2,
    /// Devices released. Nothing of this backend is open.
    Released = 3,
    /// Detached. The library may be unloaded.
    Detached = 4,
}

impl LifecyclePhase {
    /// The phase this number names, or nothing.
    ///
    /// The ABI carries a phase as a `u32`, because an enum's layout is not a C contract. A number
    /// this build does not define is `None` and the boundary answers `INVALID` — never a default
    /// phase, which would move a backend somewhere its caller did not ask for.
    #[must_use]
    pub const fn from_repr(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Active),
            1 => Some(Self::Draining),
            2 => Some(Self::Quiesced),
            3 => Some(Self::Released),
            4 => Some(Self::Detached),
            _ => None,
        }
    }

    /// The number this phase crosses C as.
    #[must_use]
    pub const fn as_repr(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Draining => "draining",
            Self::Quiesced => "quiesced",
            Self::Released => "released",
            Self::Detached => "detached",
        }
    }

    pub fn parse(text: &str) -> PluginResult<Self> {
        match text {
            "active" => Ok(Self::Active),
            "draining" => Ok(Self::Draining),
            "quiesced" => Ok(Self::Quiesced),
            "released" => Ok(Self::Released),
            "detached" => Ok(Self::Detached),
            _ => Err(PluginRefusal::UnknownVariant {
                subject: VariantSubject::LifecyclePhase,
            }),
        }
    }

    /// The phase that follows this one. The order is the contract.
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Active => Some(Self::Draining),
            Self::Draining => Some(Self::Quiesced),
            Self::Quiesced => Some(Self::Released),
            Self::Released => Some(Self::Detached),
            Self::Detached => None,
        }
    }

    /// Whether work may be admitted in this phase. Only one phase says yes.
    #[must_use]
    pub const fn accepts_work(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Whether a call of this kind may be served in this phase.
    ///
    /// The other half of the gate: [`GroupFunction::draining_admission`] says what a call is, and
    /// this says which phases serve it. Both matches are exhaustive, so neither a new phase nor a
    /// new function can acquire an answer by default.
    #[must_use]
    pub const fn admits(self, admission: DrainingAdmission) -> bool {
        match admission {
            // "Stops accepting work" — from the moment the mark goes on, and not one phase
            // later.
            DrainingAdmission::NewWork => self.accepts_work(),
            // "Waits for leases to finish" is only a wait a backend can come out of if the
            // calls that end them are still served while it waits. Past `Draining` there is
            // nothing outstanding left to end: `quiesce` refuses while anything is held.
            DrainingAdmission::Drain => matches!(self, Self::Active | Self::Draining),
            DrainingAdmission::Observation => true,
        }
    }
}

impl fmt::Display for LifecyclePhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a backend is still holding.
///
/// Three counters rather than one, because "unload refused, something is live" is not actionable
/// and "unload refused, two leases are live" is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActiveResources {
    requests: usize,
    leases: usize,
    callbacks: usize,
}

impl ActiveResources {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            requests: 0,
            leases: 0,
            callbacks: 0,
        }
    }

    #[must_use]
    pub const fn count(&self, kind: ActiveResource) -> usize {
        match kind {
            ActiveResource::Request => self.requests,
            ActiveResource::Lease => self.leases,
            ActiveResource::Callback => self.callbacks,
        }
    }

    /// The first kind that is still held, in the order a caller should clear them.
    #[must_use]
    pub const fn first_held(&self) -> Option<(ActiveResource, usize)> {
        if self.requests > 0 {
            return Some((ActiveResource::Request, self.requests));
        }
        if self.leases > 0 {
            return Some((ActiveResource::Lease, self.leases));
        }
        if self.callbacks > 0 {
            return Some((ActiveResource::Callback, self.callbacks));
        }
        None
    }

    #[must_use]
    pub const fn is_clear(&self) -> bool {
        self.first_held().is_none()
    }
}

/// The lifecycle of one registered backend.
///
/// It owns the phase and the counters together, because every rule here is about the pair: work is
/// admitted in one phase and only while the counters can still grow, and a phase advances only when
/// the counters allow it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendLifecycle {
    phase: LifecyclePhase,
    held: ActiveResources,
    probe_owners: usize,
}

impl BackendLifecycle {
    /// A backend that has just registered.
    #[must_use]
    pub const fn active() -> Self {
        Self {
            phase: LifecyclePhase::Active,
            held: ActiveResources::none(),
            probe_owners: 0,
        }
    }

    #[must_use]
    pub const fn phase(&self) -> LifecyclePhase {
        self.phase
    }

    #[must_use]
    pub const fn held(&self) -> ActiveResources {
        self.held
    }

    fn admit_probe_owner(&mut self) -> PluginResult<()> {
        if !self.phase.admits(DrainingAdmission::Drain) {
            return Err(PluginRefusal::NotAcceptingWork { phase: self.phase });
        }
        self.probe_owners =
            self.probe_owners
                .checked_add(1)
                .ok_or(PluginRefusal::UnloadWithActiveResources {
                    held: ActiveResource::Callback,
                    count: self.probe_owners,
                })?;
        Ok(())
    }

    fn retire_probe_owner(&mut self) -> PluginResult<()> {
        self.probe_owners =
            self.probe_owners
                .checked_sub(1)
                .ok_or(PluginRefusal::UnloadWithActiveResources {
                    held: ActiveResource::Callback,
                    count: 0,
                })?;
        Ok(())
    }

    /// Takes one unit of work. Refused in every phase but `Active`.
    pub fn admit(&mut self, kind: ActiveResource) -> PluginResult<()> {
        if !self.phase.accepts_work() {
            return Err(PluginRefusal::NotAcceptingWork { phase: self.phase });
        }
        match kind {
            ActiveResource::Request => self.held.requests += 1,
            ActiveResource::Lease => self.held.leases += 1,
            ActiveResource::Callback => self.held.callbacks += 1,
        }
        Ok(())
    }

    /// Gives one unit back. Legal while draining — that is what draining is for.
    pub fn retire(&mut self, kind: ActiveResource) -> PluginResult<()> {
        let counter = match kind {
            ActiveResource::Request => &mut self.held.requests,
            ActiveResource::Lease => &mut self.held.leases,
            ActiveResource::Callback => &mut self.held.callbacks,
        };
        match counter.checked_sub(1) {
            Some(next) => {
                *counter = next;
                Ok(())
            }
            // Retiring what was never admitted would make the counters agree with a caller's
            // belief rather than with what is outstanding, and the unload rule reads the counters.
            None => Err(PluginRefusal::UnloadWithActiveResources {
                held: kind,
                count: 0,
            }),
        }
    }

    /// Marks the backend draining. From here nothing new is admitted.
    pub fn begin_draining(&mut self) -> PluginResult<()> {
        self.advance(LifecyclePhase::Draining)
    }

    /// Declares the backend quiesced, which is only true when nothing is outstanding.
    pub fn quiesce(&mut self) -> PluginResult<()> {
        if self.probe_owners != 0 {
            return Err(PluginRefusal::UnloadWithActiveResources {
                held: ActiveResource::Callback,
                count: self.probe_owners,
            });
        }
        if let Some((held, count)) = self.held.first_held() {
            return Err(PluginRefusal::UnloadWithActiveResources { held, count });
        }
        self.advance(LifecyclePhase::Quiesced)
    }

    /// Releases the devices.
    pub fn release_devices(&mut self) -> PluginResult<()> {
        if self.probe_owners != 0 {
            return Err(PluginRefusal::UnloadWithActiveResources {
                held: ActiveResource::Callback,
                count: self.probe_owners,
            });
        }
        self.advance(LifecyclePhase::Released)
    }

    /// Detaches. The library may be unloaded after this and not before.
    pub fn detach(&mut self) -> PluginResult<()> {
        if self.probe_owners != 0 {
            return Err(PluginRefusal::UnloadWithActiveResources {
                held: ActiveResource::Callback,
                count: self.probe_owners,
            });
        }
        if let Some((held, count)) = self.held.first_held() {
            return Err(PluginRefusal::UnloadWithActiveResources { held, count });
        }
        self.advance(LifecyclePhase::Detached)
    }

    /// Whether the library may be unloaded now.
    #[must_use]
    pub const fn may_unload(&self) -> bool {
        matches!(self.phase, LifecyclePhase::Detached)
            && self.held.is_clear()
            && self.probe_owners == 0
    }

    fn advance(&mut self, to: LifecyclePhase) -> PluginResult<()> {
        match self.phase.next() {
            Some(next) if next == to => {
                self.phase = to;
                Ok(())
            }
            _ => Err(PluginRefusal::LifecycleOutOfOrder {
                from: self.phase,
                to,
            }),
        }
    }
}

/// A lifecycle shared between the registration that owns it and the adapter that answers for it.
///
/// The lifecycle used to be a free-standing state machine: `unload_blocked_by_active_resources` and
/// `draining_lifecycle_order` proved the type, and nothing consulted it, so a backend marked
/// `Draining` still accepted work. A handle is what lets the registration and the adapter be the
/// same backend's two halves without either owning the other.
#[derive(Clone, Debug)]
pub struct LifecycleHandle {
    inner: Arc<Mutex<BackendLifecycle>>,
}

impl LifecycleHandle {
    /// A handle over a backend that has just registered.
    #[must_use]
    pub fn active() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BackendLifecycle::active())),
        }
    }

    fn with<T>(&self, act: impl FnOnce(&mut BackendLifecycle) -> T) -> PluginResult<T> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PluginRefusal::StatePoisoned)?;
        Ok(act(&mut guard))
    }

    /// The phase this backend is in.
    pub fn phase(&self) -> PluginResult<LifecyclePhase> {
        self.with(|lifecycle| lifecycle.phase())
    }

    /// What this backend still holds.
    pub fn held(&self) -> PluginResult<ActiveResources> {
        self.with(|lifecycle| lifecycle.held())
    }

    /// Refuses a call this phase does not serve. This is what every adapter call asks.
    ///
    /// The answer comes from the function's own declared admission rather than from the call site,
    /// so an adapter method cannot be reachable while draining by having been written without a
    /// guard. Four of them were: `compile_region`, `prefetch_blocks`, `open_store` and
    /// `durability_proof` went straight to the dispatch table, and only the last of those four was
    /// meant to.
    pub fn admit_function(&self, function: GroupFunction) -> PluginResult<()> {
        self.admit_draining(function.draining_admission())
    }

    /// [`Self::admit_function`] for a caller that has already classified the function.
    ///
    /// The classification is [`GroupFunction::draining_admission`], an exhaustive match a hosted
    /// call used to run twice — once for the post-callback fence and once here. It is a pure
    /// function of the function, so asking it once and passing the answer is the same answer.
    pub fn admit_draining(&self, admission: DrainingAdmission) -> PluginResult<()> {
        let phase = self.phase()?;
        if phase.admits(admission) {
            return Ok(());
        }
        Err(PluginRefusal::NotAcceptingWork { phase })
    }

    pub fn admit(&self, kind: ActiveResource) -> PluginResult<()> {
        self.with(|lifecycle| lifecycle.admit(kind))?
    }

    pub(crate) fn admit_probe_owner(&self) -> PluginResult<ProbeOwnerPermit> {
        self.with(|lifecycle| lifecycle.admit_probe_owner())??;
        Ok(ProbeOwnerPermit {
            lifecycle: self.clone(),
        })
    }

    pub fn retire(&self, kind: ActiveResource) -> PluginResult<()> {
        self.with(|lifecycle| lifecycle.retire(kind))?
    }

    pub fn begin_draining(&self) -> PluginResult<()> {
        self.with(|lifecycle| lifecycle.begin_draining())?
    }

    pub fn quiesce(&self) -> PluginResult<()> {
        self.with(|lifecycle| lifecycle.quiesce())?
    }

    pub fn release_devices(&self) -> PluginResult<()> {
        self.with(|lifecycle| lifecycle.release_devices())?
    }

    pub fn detach(&self) -> PluginResult<()> {
        self.with(|lifecycle| lifecycle.detach())?
    }

    pub fn may_unload(&self) -> PluginResult<bool> {
        self.with(|lifecycle| lifecycle.may_unload())
    }
}

/// One reserved probe owner on the shared lifecycle.
///
/// It has no `Drop`: dropping a permit, including one whose settlement failed, keeps the count. The
/// only release is [`ProbeOwnerPermit::settle_clear`], which consumes the permit, so a settled owner
/// cannot be settled twice. There is no pre-callback cancellation: every fallible reservation
/// happens before [`LifecycleHandle::admit_probe_owner`], so an admitted probe always enters.
pub(crate) struct ProbeOwnerPermit {
    lifecycle: LifecycleHandle,
}

impl ProbeOwnerPermit {
    /// Releases the count after a definite `OK` from the exact free. A lock failure keeps it.
    pub(crate) fn settle_clear(self) -> PluginResult<()> {
        self.lifecycle
            .with(|lifecycle| lifecycle.retire_probe_owner())?
    }
}

#[cfg(test)]
mod tests {
    use super::{ActiveResources, BackendLifecycle, LifecycleHandle, LifecyclePhase};
    use crate::plugin::error::{ActiveResource, PluginRefusal};
    use std::sync::{Arc, Mutex};

    fn callback_held(count: usize) -> PluginRefusal {
        PluginRefusal::UnloadWithActiveResources {
            held: ActiveResource::Callback,
            count,
        }
    }

    /// A lifecycle already past `Draining` that still holds one probe owner.
    ///
    /// No handle operation reaches this state: probe admission is a drain call and `quiesce`
    /// refuses while an owner is held. The owner checks in `release_devices`, `detach` and
    /// `may_unload` defend that invariant rather than the phase order, so they are witnessed on a
    /// lifecycle built directly in the state they guard against.
    fn held_by_probe_owner(phase: LifecyclePhase) -> LifecycleHandle {
        LifecycleHandle {
            inner: Arc::new(Mutex::new(BackendLifecycle {
                phase,
                held: ActiveResources::none(),
                probe_owners: 1,
            })),
        }
    }

    #[test]
    fn probe_owner_blocks_lifecycle_aliases_until_settled() {
        let lifecycle = LifecycleHandle::active();
        let alias = lifecycle.clone();
        let permit = lifecycle.admit_probe_owner().expect("probe owner admitted");

        alias.begin_draining().expect("draining is allowed");
        assert_eq!(alias.quiesce(), Err(callback_held(1)));
        assert_eq!(alias.phase(), Ok(LifecyclePhase::Draining));
        assert!(!alias.may_unload().expect("lifecycle is readable"));

        drop(permit);
        assert_eq!(lifecycle.quiesce(), Err(callback_held(1)));
        assert_eq!(
            lifecycle.held().expect("lifecycle is readable"),
            ActiveResources::none()
        );
    }

    #[test]
    fn probe_owner_blocks_release_detach_and_unload_past_draining() {
        let quiesced = held_by_probe_owner(LifecyclePhase::Quiesced);
        let alias = quiesced.clone();
        assert_eq!(alias.release_devices(), Err(callback_held(1)));
        assert_eq!(quiesced.phase(), Ok(LifecyclePhase::Quiesced));

        let released = held_by_probe_owner(LifecyclePhase::Released);
        let alias = released.clone();
        assert_eq!(alias.detach(), Err(callback_held(1)));
        assert_eq!(released.phase(), Ok(LifecyclePhase::Released));

        let detached = held_by_probe_owner(LifecyclePhase::Detached);
        assert!(!detached.may_unload().expect("lifecycle is readable"));
    }

    #[test]
    fn settled_probe_owner_allows_terminal_lifecycle_steps() {
        let lifecycle = LifecycleHandle::active();
        let permit = lifecycle.admit_probe_owner().expect("probe owner admitted");
        lifecycle.begin_draining().expect("draining is allowed");
        permit.settle_clear().expect("owner settled");
        lifecycle.quiesce().expect("nothing remains held");
        lifecycle.release_devices().expect("devices released");
        lifecycle.detach().expect("backend detached");
        assert!(lifecycle.may_unload().expect("lifecycle is readable"));
    }
}
