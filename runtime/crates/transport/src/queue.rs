// =============================================================================
// File: queue.rs
// Description: Bounded queues and completion queues. An unbounded queue is not a load-control
//              mechanism, so there isn't one here.
// Example: queue.push(item)?; let fill = queue.fill();
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use std::collections::VecDeque;

/// How full a bounded queue is, as a value the caller gets back on every push.
///
/// Chapter 32: backpressure propagates from the transport to the scheduler, the router and the API
/// entry. It can only propagate if it is *returned*, so it is returned even when the push succeeds
/// — a caller that only learns about pressure when the queue is already full learns too late.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueFill {
    pub occupancy: usize,
    pub capacity: usize,
}

impl QueueFill {
    /// Occupancy as a percentage, rounded down. Integer arithmetic: no float creeps into a
    /// scheduling decision from here.
    #[must_use]
    pub const fn percent(self) -> u32 {
        if self.capacity == 0 {
            return 100;
        }
        ((self.occupancy as u64 * 100) / self.capacity as u64) as u32
    }

    /// Whether the caller should slow down. The threshold is the caller's, not this type's.
    #[must_use]
    pub const fn at_or_above(self, percent: u32) -> bool {
        self.percent() >= percent
    }
}

/// A queue with a capacity fixed at construction.
///
/// There is no `push_unbounded`, no `grow`, and no `reserve`. The capacity is the whole contract.
#[derive(Debug)]
pub struct BoundedQueue<T> {
    items: VecDeque<T>,
    capacity: usize,
}

impl<T> BoundedQueue<T> {
    /// Builds the queue. A capacity of zero is refused: a queue that can never hold anything is a
    /// configuration mistake, and silently accepting it would turn every push into a refusal that
    /// looks like backpressure.
    pub fn new(capacity: usize) -> TransportResult<Self> {
        if capacity == 0 {
            return Err(TransportError::new(TransportErrorKind::QueueFull {
                capacity: 0,
                occupancy: 0,
            }));
        }
        Ok(Self {
            items: VecDeque::with_capacity(capacity),
            capacity,
        })
    }

    #[must_use]
    pub fn fill(&self) -> QueueFill {
        QueueFill {
            occupancy: self.items.len(),
            capacity: self.capacity,
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Pushes, or refuses and hands the item back.
    ///
    /// The item comes back in the error's place — as the `Ok`/`Err` pair's second half — because a
    /// full queue that swallowed the item would be a silent drop, which is worse than the pressure.
    pub fn push(&mut self, item: T) -> Result<QueueFill, (T, TransportError)> {
        if self.items.len() >= self.capacity {
            return Err((
                item,
                TransportError::new(TransportErrorKind::QueueFull {
                    capacity: self.capacity,
                    occupancy: self.items.len(),
                }),
            ));
        }
        self.items.push_back(item);
        Ok(self.fill())
    }

    pub fn pop(&mut self) -> Option<T> {
        self.items.pop_front()
    }
}

/// One completion: a transfer finished, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub transfer: u64,
    pub bytes: u64,
    pub outcome: CompletionOutcome,
}

/// Whether the transfer that completed did what it was asked to.
///
/// A completion queue that only carried successes would force the caller to infer failure from
/// silence, and silence is indistinguishable from a lost completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionOutcome {
    Delivered,
    /// The transfer was refused; the kind says why. Carried as the kind rather than the whole
    /// error because a completion queue entry is `Copy` and a cause chain is not.
    Refused(TransportErrorKind),
}

/// A bounded completion queue.
///
/// Reaping is explicit. A completion nobody reaped keeps its slot, and when the slots run out the
/// producer takes the backpressure — which is the behaviour a real adapter has and a mock does not.
#[derive(Debug)]
pub struct CompletionQueue {
    queue: BoundedQueue<Completion>,
    reaped: u64,
}

impl CompletionQueue {
    pub fn new(depth: usize) -> TransportResult<Self> {
        Ok(Self {
            queue: BoundedQueue::new(depth)?,
            reaped: 0,
        })
    }

    /// Posts a completion, or reports that the queue is full.
    pub fn post(&mut self, completion: Completion) -> TransportResult<QueueFill> {
        self.queue.push(completion).map_err(|(_, error)| error)
    }

    pub fn reap(&mut self) -> Option<Completion> {
        let reaped = self.queue.pop();
        if reaped.is_some() {
            self.reaped = self.reaped.saturating_add(1);
        }
        reaped
    }

    #[must_use]
    pub fn fill(&self) -> QueueFill {
        self.queue.fill()
    }

    #[must_use]
    pub const fn reaped_count(&self) -> u64 {
        self.reaped
    }
}
