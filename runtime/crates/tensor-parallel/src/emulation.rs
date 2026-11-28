// =============================================================================
// File: emulation.rs
// Description: An in-process exchange transport: N ranks of one tensor group as N threads of one
//              process, with rank-addressed mailboxes, a give-up deadline and a meeting any rank
//              can break. For bug finding on the CPU only (ADR-0049 decision 1): it proves the
//              group's logic for N > 2, and nothing about any device's speed.
// Example: let fabric = EmulatedFabric::new(4, Duration::from_secs(60))?; let link = fabric.link();
// =============================================================================

//! **What it models.** A device group's receive slots are addressed by `(sender, exchange,
//! phase)` on the receiving rank, a waiter waits on its peers' signals, and a failing rank lowers
//! every signal anyone waits on. Here a slot is a mailbox entry under one mutex, a signal is the
//! condition variable, and lowering every signal is [`ExchangeTransport::break_up`]: every rank
//! waiting now or later is answered `GroupBroken`. A rank that waits past the give-up deadline
//! breaks the meeting itself, as the cards' tensor meeting gives up after 60 s, so a lost rank
//! never leaves the others hanging.
//!
//! **What it does not model.** Link latency and bandwidth, the slowest-peer wait, queue scheduling,
//! peer mappings refused by a device, and device memory: no figure it produces is a measurement.

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::group::{ExchangeMessage, ExchangePhase, ExchangeTransport};
use crate::partition::MAX_TENSOR_RANKS;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tenta_collectives::RankId;

/// A mailbox slot: receiver, sender, exchange, phase.
type Slot = (u32, u32, u64, ExchangePhase);

/// Messages in flight a rank may have addressed to it, per sender: a rank runs at most one
/// exchange ahead of a peer that has not yet taken its last message, with at most two legs each.
const IN_FLIGHT_PER_SENDER: usize = 4;

#[derive(Debug, Default)]
struct FabricState {
    mailbox: BTreeMap<Slot, ExchangeMessage>,
    /// The rank that broke the meeting and why; the first break is kept.
    broken: Option<(u32, String)>,
}

#[derive(Debug)]
struct Fabric {
    ranks: usize,
    give_up: Duration,
    state: Mutex<FabricState>,
    /// One condition a receiving rank waits on, so a post wakes its receiver alone and a break
    /// wakes every rank.
    arrived: Vec<Condvar>,
}

impl Fabric {
    /// The state, taken back from a poisoned lock: a panic in another rank's thread says nothing
    /// about the mailbox, and the meeting it should have broken is broken by its owner's give-up.
    fn lock(&self) -> MutexGuard<'_, FabricState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wake_every_rank(&self) {
        for receiver in &self.arrived {
            receiver.notify_all();
        }
    }
}

fn broken(by: u32, cause: &str) -> TensorParallelError {
    TensorParallelError::GroupBroken {
        by: by as usize,
        cause: cause.to_string(),
    }
}

/// **One emulated fast-link island**: the mailboxes and the meeting of `ranks` ranks.
#[derive(Clone, Debug)]
pub struct EmulatedFabric {
    inner: Arc<Fabric>,
}

impl EmulatedFabric {
    /// A fabric of `ranks` ranks whose waiters give up after `give_up`.
    ///
    /// # Errors
    ///
    /// Refused for a group outside `1..=MAX_TENSOR_RANKS` or a zero give-up (a wait that can never
    /// succeed is not a wait).
    pub fn new(ranks: usize, give_up: Duration) -> TensorParallelResult<Self> {
        if !(1..=MAX_TENSOR_RANKS).contains(&ranks) {
            return Err(TensorParallelError::GroupSize {
                ranks,
                limit: MAX_TENSOR_RANKS,
            });
        }
        if give_up.is_zero() {
            return Err(TensorParallelError::Empty {
                what: "a give-up deadline",
            });
        }
        Ok(Self {
            inner: Arc::new(Fabric {
                ranks,
                give_up,
                state: Mutex::new(FabricState::default()),
                arrived: (0..ranks).map(|_| Condvar::new()).collect(),
            }),
        })
    }

    /// A rank's link to this fabric. Every rank's link is the same fabric; which rank a link
    /// speaks for is the message's `from` and the `at` it takes for.
    #[must_use]
    pub fn link(&self) -> EmulatedLink {
        EmulatedLink {
            fabric: Arc::clone(&self.inner),
        }
    }

    /// The rank that broke the meeting and its cause, if it is broken.
    #[must_use]
    pub fn broken(&self) -> Option<(usize, String)> {
        self.inner
            .lock()
            .broken
            .as_ref()
            .map(|(by, cause)| (*by as usize, cause.clone()))
    }

    /// Messages posted and not yet taken: zero after every rank completed every exchange.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.inner.lock().mailbox.len()
    }
}

/// **One rank's link into an [`EmulatedFabric`].**
#[derive(Clone, Debug)]
pub struct EmulatedLink {
    fabric: Arc<Fabric>,
}

impl EmulatedLink {
    fn check_rank(&self, rank: RankId) -> TensorParallelResult<()> {
        if rank.as_usize() < self.fabric.ranks {
            Ok(())
        } else {
            Err(TensorParallelError::RankOutsideGroup {
                rank: rank.as_usize(),
                ranks: self.fabric.ranks,
            })
        }
    }
}

impl ExchangeTransport for EmulatedLink {
    fn post(&self, message: ExchangeMessage) -> TensorParallelResult<()> {
        self.check_rank(message.from)?;
        self.check_rank(message.to)?;
        let mut state = self.fabric.lock();
        if let Some((by, cause)) = &state.broken {
            return Err(broken(*by, cause));
        }
        let slot = (
            message.to.get(),
            message.from.get(),
            message.exchange,
            message.phase,
        );
        if state.mailbox.contains_key(&slot) {
            return Err(TensorParallelError::ForeignMessage {
                reason: format!(
                    "a second message from rank {} to rank {} for exchange {} {:?}",
                    slot.1, slot.0, slot.2, slot.3
                ),
            });
        }
        let pending = state
            .mailbox
            .range(
                (slot.0, slot.1, 0, ExchangePhase::Partial)
                    ..=(slot.0, slot.1, u64::MAX, ExchangePhase::Gathered),
            )
            .count();
        if pending >= IN_FLIGHT_PER_SENDER {
            return Err(TensorParallelError::ForeignMessage {
                reason: format!(
                    "rank {} has {pending} messages untaken by rank {}",
                    slot.1, slot.0
                ),
            });
        }
        state.mailbox.insert(slot, message);
        drop(state);
        if let Some(receiver) = self.fabric.arrived.get(slot.0 as usize) {
            receiver.notify_all();
        }
        Ok(())
    }

    fn take(
        &self,
        at: RankId,
        from: RankId,
        exchange: u64,
        phase: ExchangePhase,
    ) -> TensorParallelResult<ExchangeMessage> {
        self.check_rank(at)?;
        self.check_rank(from)?;
        let slot = (at.get(), from.get(), exchange, phase);
        let deadline = Instant::now() + self.fabric.give_up;
        let mut state = self.fabric.lock();
        loop {
            if let Some((by, cause)) = &state.broken {
                return Err(broken(*by, cause));
            }
            if let Some(message) = state.mailbox.remove(&slot) {
                return Ok(message);
            }
            let now = Instant::now();
            if now >= deadline {
                let cause = format!(
                    "rank {} gave up after {:?} waiting for rank {} exchange {exchange} {phase:?}",
                    at.get(),
                    self.fabric.give_up,
                    from.get()
                );
                state.broken = Some((at.get(), cause.clone()));
                drop(state);
                self.fabric.wake_every_rank();
                return Err(broken(at.get(), &cause));
            }
            let Some(receiver) = self.fabric.arrived.get(at.as_usize()) else {
                return Err(TensorParallelError::RankOutsideGroup {
                    rank: at.as_usize(),
                    ranks: self.fabric.ranks,
                });
            };
            state = receiver
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn break_up(&self, by: RankId, cause: &str) {
        let mut state = self.fabric.lock();
        if state.broken.is_none() {
            state.broken = Some((by.get(), cause.to_string()));
        }
        drop(state);
        self.fabric.wake_every_rank();
    }
}
