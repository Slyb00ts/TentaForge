// =============================================================================
// File: quota.rs
// Description: Rate limiting and quota per tenant, spent before admission and refunded only by a
//              request that finished.
// Example: let held = governor.admit(tenant, 128, now)?;
// =============================================================================

//! Chapter 33 lists "rate limiting and quota enforcement" among its requirements and
//! `tenta-security` says plainly that it is not there. This is where it is.
//!
//! **Before admission, not after.** [`TenantGovernor::admit`] is called before the flow is opened,
//! so a tenant over its limit never reaches step 8 and never takes a reservation at step 9. The
//! test that proves it does not look for an error string: it looks at the trace and finds that
//! `FlowStep::Admit` was never entered.
//!
//! **A grant is a value that has to be given back.** [`AdmissionHold`] is not `Clone` and not
//! `Copy`, and dropping one without settling it releases the concurrency slot and keeps the spend.
//! The alternative — a counter incremented on the way in and decremented on the way out — is the
//! shape where an early return leaks a slot forever, and this tree has paid for that shape.
//!
//! **The grant says how long it is good for.** [`AdmissionHold`] carries the tenant policy's
//! `authorization_horizon_seconds`, which is step 8's decision about how long this request's
//! operations stay authorised. It is here rather than in chapter 40's model, hardware and state
//! hierarchies because it is none of those three: it is the tenant's policy, which is what chapter
//! 33 makes the source of a live authorization decision. A tenant with no quota record is refused
//! outright, so there is no request that reaches the flow without a horizon somebody decided.
//!
//! **The window is a value, not a background task.** Every call carries the secure time it happens
//! at, so a window rolls when a request arrives rather than when a timer fires. A serving entry with
//! no traffic has no work to do, and a test can move time without sleeping.

use crate::error::{ServingRefusal, ServingResult};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tenta_core_types::{SecureTimestamp, TenantId};

/// What one tenant may spend.
///
/// Every field is a bound rather than a default, and there is no `Default` impl: a tenant whose
/// quota nobody configured is a tenant nobody decided about, and answering "unlimited" for it is
/// the shape chapter 33 forbids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenantQuota {
    /// How many requests may start inside one window.
    pub requests_per_window: u32,
    /// How long the window is, in seconds of secure time.
    pub window_seconds: u64,
    /// How many requests this tenant may have in flight at once.
    pub concurrent_requests: u32,
    /// How many generated tokens the tenant may buy inside one window.
    pub tokens_per_window: u64,
    /// How long, in seconds from admission, this tenant's admission grant authorises a request's
    /// operations for.
    ///
    /// It is here, in the tenant's policy record, and not in chapter 40's three hierarchies,
    /// because it is not a model, hardware or state value: it is how long a grant made to *this
    /// tenant* is good for, which is the tenant policy and SLA that chapter 33 makes the source of
    /// live authorization. `FlowSetup::authorization_horizon_seconds` is where it lands, and every
    /// token a request mints expires at admission plus this or when the credential behind the
    /// `SecurityContext` expires, whichever is sooner.
    ///
    /// Being a field of [`TenantQuota`] is what makes an unset value a refusal rather than a
    /// default. A tenant with no quota record cannot be admitted at all — [`TenantGovernor::admit`]
    /// refuses one — so there is no road on which a request reaches step 8 without a horizon
    /// somebody decided, and zero is refused by [`TenantQuota::of`] like every other bound.
    pub authorization_horizon_seconds: u64,
}

impl TenantQuota {
    /// Builds a quota, refusing one that permits nothing.
    ///
    /// A zero anywhere would be a tenant that can never be served, which is a configuration error
    /// rather than a very strict policy — and finding it here is better than finding it as a
    /// refusal on every request.
    pub fn of(
        requests_per_window: u32,
        window_seconds: u64,
        concurrent_requests: u32,
        tokens_per_window: u64,
        authorization_horizon_seconds: u64,
    ) -> ServingResult<Self> {
        if requests_per_window == 0 || window_seconds == 0 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "requests-per-window",
            });
        }
        if concurrent_requests == 0 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "concurrent-requests",
            });
        }
        if tokens_per_window == 0 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "tokens-per-window",
            });
        }
        // A horizon of zero is a grant that authorises nothing, and `RequestFlow::open` refuses one
        // outright. Refusing it here means the operator hears about it when the policy is written
        // rather than on every request the policy is applied to.
        if authorization_horizon_seconds == 0 {
            return Err(ServingRefusal::ConfigurationValueMissing {
                key: "authorization-horizon-seconds",
            });
        }
        Ok(Self {
            requests_per_window,
            window_seconds,
            concurrent_requests,
            tokens_per_window,
            authorization_horizon_seconds,
        })
    }
}

/// What one tenant has spent inside the window it is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WindowSpend {
    /// The second the window opened at.
    opened_at: u64,
    requests: u32,
    tokens: u64,
}

/// A granted admission. **It gives the concurrency back when it is dropped.**
///
/// No `Clone`, no `Copy`: one grant is one request. The type is what makes "released twice" and
/// "released for a different tenant" unsayable rather than merely wrong.
///
/// **The release is a `Drop` and that is the repair of 2026-08-28.** This doc used to read *"give
/// it back, or the concurrency it holds stays held"* — a warning, with nothing enforcing it, and
/// three paths in this tree walked past it: a request refused between `prepare` and
/// `admit_generation`, a seat refused by the isolation gate or the slot pool, and a step that
/// refused mid-flight. Each of them dropped a hold without settling, and each one **permanently**
/// consumed one of the tenant's concurrent slots. Measured on the card: a server with one seat
/// answered `400` to a malformed request and then `429 tenant 1 already holds its 1 concurrent
/// requests` to **every request after it**, for the life of the process.
///
/// Settling is still what refunds the *tokens* a request did not spend. What a drop covers is the
/// concurrency, because that is the half that could be leaked by a `?`.
#[derive(Debug)]
pub struct AdmissionHold {
    tenant: TenantId,
    /// The tokens this request was permitted to buy. Settling with fewer refunds the difference.
    reserved_tokens: u64,
    /// How long this grant authorises the request's operations for, from admission.
    ///
    /// Carried on the grant rather than read from the quota again at step 8, so the horizon a
    /// request runs under is the one its own admission decided — a policy edited between admission
    /// and the flow opening cannot silently lengthen a grant that was already made.
    authorization_horizon_seconds: u64,
    /// The tenant's in-flight counter, shared with the governor.
    ///
    /// Here rather than in the window record because it is the one number that must **not** be
    /// reset when the rate window rolls: a request in flight across a window boundary is still in
    /// flight. It is also what makes the drop above possible at all — a hold that had to reach the
    /// governor to release itself could only be released by somebody remembering to.
    in_flight: Arc<AtomicU32>,
    /// The second the rate window this request was counted in opened. A refund credits only that
    /// window: a request admitted before a roll is not refunded into the next one.
    window_opened_at: u64,
}

impl Drop for AdmissionHold {
    fn drop(&mut self) {
        // `fetch_update` rather than `fetch_sub`, so a counter that is somehow already zero stays
        // zero instead of wrapping to four billion and refusing every request forever.
        let _previous = self
            .in_flight
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |held| {
                Some(held.saturating_sub(1))
            });
    }
}

impl AdmissionHold {
    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn reserved_tokens(&self) -> u64 {
        self.reserved_tokens
    }

    /// How long this admission authorises the request's operations for, in seconds from admission.
    #[must_use]
    pub const fn authorization_horizon_seconds(&self) -> u64 {
        self.authorization_horizon_seconds
    }
}

/// Rate limiting and quota, per tenant, enforced before admission.
#[derive(Debug, Default)]
pub struct TenantGovernor {
    quotas: BTreeMap<u64, TenantQuota>,
    spent: BTreeMap<u64, WindowSpend>,
    /// How many requests each tenant has in flight, shared with every hold it granted.
    ///
    /// Separate from [`WindowSpend`] because the rate window rolls and this must not: a request
    /// that started before a boundary is still in flight after it.
    in_flight: BTreeMap<u64, Arc<AtomicU32>>,
}

impl TenantGovernor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Gives one tenant a quota. A tenant with none cannot be admitted at all.
    #[must_use]
    pub fn with(mut self, tenant: TenantId, quota: TenantQuota) -> Self {
        self.quotas.insert(tenant.get(), quota);
        self
    }

    /// Spends one request and `tokens` of the tenant's window, or refuses.
    ///
    /// The three checks are in the order a refusal is most useful in: concurrency first, because it
    /// is the one that clears by itself; then the request rate; then the token quota, which is what
    /// the caller can make smaller by asking for less.
    /// The tenants this deployment has a policy record for.
    ///
    /// Read by [`crate::concurrent::ConcurrentServing`] to declare the scheduler's fairness policy,
    /// because `FairnessPolicy::declared` refuses an empty one and a share policy has to be about
    /// somebody. This is the right source: `admit` already refuses a tenant with no record — "an
    /// unconfigured tenant is not an unlimited one" — so the set of tenants that can hold a seat
    /// and the set that can hold a share are the same set, named once.
    #[must_use]
    pub fn tenants(&self) -> Vec<TenantId> {
        self.quotas
            .keys()
            .filter_map(|raw| TenantId::new(*raw).ok())
            .collect()
    }

    pub fn admit(
        &mut self,
        tenant: TenantId,
        tokens: u64,
        now: SecureTimestamp,
    ) -> ServingResult<AdmissionHold> {
        let Some(quota) = self.quotas.get(&tenant.get()).copied() else {
            // An unconfigured tenant is not an unlimited one.
            return Err(ServingRefusal::QuotaExhausted {
                tenant: tenant.get(),
                kind: "quota (none is configured for this tenant)",
                requested: tokens,
                remaining: 0,
            });
        };
        let spend = self.rolled(tenant, quota, now);
        let in_flight = Arc::clone(
            self.in_flight
                .entry(tenant.get())
                .or_insert_with(|| Arc::new(AtomicU32::new(0))),
        );

        if in_flight.load(Ordering::SeqCst) >= quota.concurrent_requests {
            return Err(ServingRefusal::ConcurrencyExceeded {
                tenant: tenant.get(),
                permitted: quota.concurrent_requests,
            });
        }
        if spend.requests >= quota.requests_per_window {
            return Err(ServingRefusal::RateLimitExceeded {
                tenant: tenant.get(),
                permitted_in_window: quota.requests_per_window,
                window_seconds: quota.window_seconds,
            });
        }
        let remaining = quota.tokens_per_window.saturating_sub(spend.tokens);
        if tokens > remaining {
            return Err(ServingRefusal::QuotaExhausted {
                tenant: tenant.get(),
                kind: "generated tokens",
                requested: tokens,
                remaining,
            });
        }

        let updated = WindowSpend {
            opened_at: spend.opened_at,
            requests: spend.requests.saturating_add(1),
            tokens: spend.tokens.saturating_add(tokens),
        };
        self.spent.insert(tenant.get(), updated);
        in_flight.fetch_add(1, Ordering::SeqCst);
        Ok(AdmissionHold {
            tenant,
            reserved_tokens: tokens,
            authorization_horizon_seconds: quota.authorization_horizon_seconds,
            in_flight,
            window_opened_at: updated.opened_at,
        })
    }

    /// Gives a grant back, refunding the tokens the request did not use.
    ///
    /// It takes the hold by value, so the same grant cannot be settled twice, and it takes the
    /// tokens actually generated, so a request that stopped early does not spend a budget it never
    /// used.
    ///
    /// **The concurrency is not released here**, and that is deliberate since 2026-08-28: it is
    /// released by [`AdmissionHold`]'s `Drop`, which runs when this function's argument goes out of
    /// scope at the end of this body and equally when a `?` drops a hold nobody settled. Settling
    /// is about the *tokens*; a hold that never reaches this function has still spent none.
    pub fn settle(&mut self, hold: AdmissionHold, generated_tokens: u64) {
        let Some(spend) = self.spent.get_mut(&hold.tenant.get()) else {
            return;
        };
        let unused = hold.reserved_tokens.saturating_sub(generated_tokens);
        spend.tokens = spend.tokens.saturating_sub(unused);
    }

    /// **Gives a grant back as if the request had not been admitted** (ADR-0047 S4c2c D6): the
    /// one request and every reserved token return to the window it was counted in, and the
    /// concurrency is released by the hold's drop. Used only where the work was refused with an
    /// ordinary, retryable `BUSY` before it took effect. A window that has rolled since admission
    /// is not credited.
    pub fn refund(&mut self, hold: AdmissionHold) {
        let Some(spend) = self.spent.get_mut(&hold.tenant.get()) else {
            return;
        };
        if spend.opened_at != hold.window_opened_at {
            return;
        }
        spend.requests = spend.requests.saturating_sub(1);
        spend.tokens = spend.tokens.saturating_sub(hold.reserved_tokens);
    }

    /// What a tenant has spent in the window it is in right now. For a report, and for a test.
    #[must_use]
    pub fn in_flight(&self, tenant: TenantId) -> u32 {
        self.in_flight
            .get(&tenant.get())
            .map_or(0, |held| held.load(Ordering::SeqCst))
    }

    #[must_use]
    pub fn requests_in_window(&self, tenant: TenantId) -> u32 {
        self.spent
            .get(&tenant.get())
            .map_or(0, |spend| spend.requests)
    }

    #[must_use]
    pub fn tokens_in_window(&self, tenant: TenantId) -> u64 {
        self.spent
            .get(&tenant.get())
            .map_or(0, |spend| spend.tokens)
    }

    /// The tenant's spend, with the window rolled forward if `now` is past it.
    ///
    /// In-flight requests survive a roll: a request that started in the previous window is still
    /// running, and zeroing the count would let a tenant exceed its concurrency by waiting.
    fn rolled(
        &mut self,
        tenant: TenantId,
        quota: TenantQuota,
        now: SecureTimestamp,
    ) -> WindowSpend {
        let seconds = now.seconds();
        let entry = self.spent.entry(tenant.get()).or_insert(WindowSpend {
            opened_at: seconds,
            requests: 0,
            tokens: 0,
        });
        if seconds.saturating_sub(entry.opened_at) >= quota.window_seconds {
            entry.opened_at = seconds;
            entry.requests = 0;
            entry.tokens = 0;
        }
        *entry
    }
}

#[cfg(test)]
mod tests {
    use super::{TenantGovernor, TenantQuota};
    use tenta_core_types::{SecureTimestamp, TenantId};

    /// **A refund credits only the window its request was counted in**: a hold admitted before the
    /// window rolled is refunded after a second admission in the new window, and the new window
    /// still counts its own one request.
    ///
    /// **Mutation.** Delete the `opened_at != window_opened_at` guard: the new window counts zero.
    #[test]
    fn a_refund_after_the_window_rolled_does_not_credit_the_new_window() {
        let tenant = TenantId::new(7).expect("a tenant");
        let quota = TenantQuota::of(16, 60, 4, 4_096, 3_600).expect("a quota");
        let mut governor = TenantGovernor::new().with(tenant, quota);
        let first = governor
            .admit(tenant, 5, SecureTimestamp::from_seconds(1_000))
            .expect("the first admission");
        assert_eq!(governor.requests_in_window(tenant), 1);
        let second = governor
            .admit(tenant, 3, SecureTimestamp::from_seconds(1_100))
            .expect("the second admission, in a new window");
        assert_eq!(governor.requests_in_window(tenant), 1);
        assert_eq!(governor.tokens_in_window(tenant), 3);
        governor.refund(first);
        assert_eq!(
            governor.requests_in_window(tenant),
            1,
            "the new window keeps its request"
        );
        assert_eq!(governor.tokens_in_window(tenant), 3, "and its tokens");
        assert_eq!(
            governor.in_flight(tenant),
            1,
            "the refunded hold released its slot"
        );
        governor.refund(second);
        assert_eq!(governor.requests_in_window(tenant), 0);
        assert_eq!(governor.tokens_in_window(tenant), 0);
        assert_eq!(governor.in_flight(tenant), 0);
    }
}
