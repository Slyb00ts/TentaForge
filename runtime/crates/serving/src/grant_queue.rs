// =============================================================================
// File: grant_queue.rs
// Description: The receiving server's grant queue: a bounded FIFO of requests waiting for a
//              reader, a large-body slot or graph memory, with the text server's waiting rule.
// Example: let done = queue.pump(now, bounds, |w| w.gone(), |w| try_to_grant(w));
// =============================================================================

//! **The grant queue** (TF-P02-104, `evidence/TF-P02-104/graph-route-queue-design-20261104.md`).
//!
//! Pure bookkeeping, no I/O: the loop owns one queue of waiters, each the request of a reader that
//! holds nothing another request needs. [`GrantQueue::pump`] walks it in arrival order:
//!
//! - a waiter whose reader stopped waiting leaves ([`Departed::Gone`]);
//! - the first attempt that is blocked by a **shared** resource ([`Acquisition::Stop`]) ends the scan,
//!   so nothing overtakes it;
//! - an attempt blocked only by the waiter's **own tenant's** cap ([`Acquisition::Skip`]) is passed
//!   over, keeping its place;
//! - a waiter that waited past the bound leaves ([`Departed::Expired`]), by the rule of
//!   [`crate::drain`]: never before the stall limit, then while the expected wait still fits the
//!   hard limit, the expected wait being measured from the releases the loop has seen. The hard
//!   limit counts only the queue's quiet time, since its last release: a queue that keeps releasing
//!   keeps its waiters however long the queue is.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// How far back the release rate looks.
const RATE_WINDOW: Duration = Duration::from_secs(60);

/// The most releases remembered.
const RELEASES_KEPT: usize = 256;

/// The shortest window a rate is taken over; a shorter one is noise.
const MIN_RATE_WINDOW: Duration = Duration::from_secs(1);

/// The two limits of the waiting rule (the text server's: `DRAIN_STALL_LIMIT`, `DRAIN_HARD_LIMIT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub stall: Duration,
    pub hard: Duration,
}

/// What one attempt to grant a waiter found.
#[derive(Debug)]
pub(crate) enum Acquisition<G> {
    /// The waiter got its resources.
    Granted(G),
    /// Blocked by its own tenant's cap: the scan goes on.
    Skip,
    /// Blocked by a shared resource: the scan stops.
    Stop,
}

/// A waiter that left the queue in a pump, and why.
#[derive(Debug)]
pub(crate) enum Departed<E, G> {
    Granted(E, G),
    Gone(E),
    Expired {
        waiter: E,
        waited: Duration,
        expected: Option<Duration>,
    },
}

#[derive(Debug)]
struct Waiter<E> {
    payload: E,
    since: Instant,
    announced: bool,
}

/// The FIFO of waiters and the release rate their deadline follows.
#[derive(Debug)]
pub(crate) struct GrantQueue<E> {
    waiters: VecDeque<Waiter<E>>,
    releases: VecDeque<Instant>,
    /// The last release: where the hard limit's quiet time starts.
    last_release: Option<Instant>,
}

impl<E> GrantQueue<E> {
    pub(crate) const fn new() -> Self {
        Self {
            waiters: VecDeque::new(),
            releases: VecDeque::new(),
            last_release: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.waiters.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.waiters.is_empty()
    }

    /// A waiter joins the back.
    pub(crate) fn push(&mut self, payload: E, now: Instant) {
        self.waiters.push_back(Waiter {
            payload,
            since: now,
            announced: false,
        });
    }

    /// A reader released a body reader at `now`.
    pub(crate) fn released(&mut self, now: Instant) {
        if self.releases.len() == RELEASES_KEPT {
            self.releases.pop_front();
        }
        self.releases.push_back(now);
        self.last_release = Some(self.last_release.map_or(now, |last| last.max(now)));
    }

    /// Calls `tell(payload, since)` once for every waiter not yet told that it waits.
    pub(crate) fn announce(&mut self, mut tell: impl FnMut(&E, Instant)) {
        for waiter in self.waiters.iter_mut().filter(|waiter| !waiter.announced) {
            waiter.announced = true;
            tell(&waiter.payload, waiter.since);
        }
    }

    /// The expected wait of a waiter with `ahead` waiters before it: the releases it needs, at the
    /// rate of the last minute. `None` where nothing was released in the window.
    fn expected(&mut self, now: Instant, ahead: usize) -> Option<Duration> {
        while self
            .releases
            .front()
            .is_some_and(|at| now.saturating_duration_since(*at) > RATE_WINDOW)
        {
            self.releases.pop_front();
        }
        let oldest = *self.releases.front()?;
        let window = now.saturating_duration_since(oldest).max(MIN_RATE_WINDOW);
        let needed = u32::try_from(ahead.saturating_add(1)).unwrap_or(u32::MAX);
        let releases = u32::try_from(self.releases.len()).unwrap_or(u32::MAX);
        Some(window.saturating_mul(needed) / releases)
    }

    /// **One pass over the queue**, in arrival order; see the module doc. The waiters that left are
    /// returned in the order the pass met them.
    pub(crate) fn pump<G>(
        &mut self,
        now: Instant,
        bounds: Bounds,
        gone: impl Fn(&E) -> bool,
        mut attempt: impl FnMut(&E) -> Acquisition<G>,
    ) -> Vec<Departed<E, G>> {
        let mut departed = Vec::new();
        let mut kept = VecDeque::with_capacity(self.waiters.len());
        let mut stopped = false;
        let mut pending = std::mem::take(&mut self.waiters);
        while let Some(waiter) = pending.pop_front() {
            if gone(&waiter.payload) {
                departed.push(Departed::Gone(waiter.payload));
                continue;
            }
            if !stopped {
                match attempt(&waiter.payload) {
                    Acquisition::Granted(granted) => {
                        departed.push(Departed::Granted(waiter.payload, granted));
                        continue;
                    }
                    Acquisition::Skip => {}
                    Acquisition::Stop => stopped = true,
                }
            }
            let waited = now.saturating_duration_since(waiter.since);
            if waited >= bounds.stall {
                let expected = self.expected(now, kept.len());
                // (the hard limit over the queue's quiet part of the wait, as the text server's)
                let quiet = self
                    .last_release
                    .map_or(waited, |at| now.saturating_duration_since(at))
                    .min(waited);
                let keeps = quiet < bounds.hard
                    && expected
                        .is_some_and(|expected| quiet.saturating_add(expected) <= bounds.hard);
                if !keeps {
                    departed.push(Departed::Expired {
                        waiter: waiter.payload,
                        waited,
                        expected,
                    });
                    continue;
                }
            }
            kept.push_back(waiter);
        }
        self.waiters = kept;
        departed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: Bounds = Bounds {
        stall: Duration::from_secs(120),
        hard: Duration::from_secs(900),
    };

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    /// Waiters `(id, tenant)`; a tenant at its cap skips, a full pool stops.
    fn run(
        queue: &mut GrantQueue<(u32, u32)>,
        now: Instant,
        capped: &[u32],
        free: usize,
    ) -> Vec<(u32, &'static str)> {
        let mut free = free;
        queue
            .pump(
                now,
                BOUNDS,
                |_| false,
                |(_, tenant)| {
                    if capped.contains(tenant) {
                        Acquisition::Skip
                    } else if free == 0 {
                        Acquisition::Stop
                    } else {
                        free -= 1;
                        Acquisition::Granted(())
                    }
                },
            )
            .into_iter()
            .map(|departed| match departed {
                Departed::Granted((id, _), ()) => (id, "granted"),
                Departed::Gone((id, _)) => (id, "gone"),
                Departed::Expired {
                    waiter: (id, _), ..
                } => (id, "expired"),
            })
            .collect()
    }

    /// Grants come in arrival order; a full pool stops the scan, so a later waiter never overtakes.
    #[test]
    fn waiters_are_granted_in_arrival_order_and_a_full_pool_stops_the_scan() {
        let now = Instant::now();
        let mut queue = GrantQueue::new();
        for id in 0..5 {
            queue.push((id, 1), now);
        }
        assert_eq!(
            run(&mut queue, now, &[], 2),
            [(0, "granted"), (1, "granted")]
        );
        assert_eq!(queue.len(), 3);
        assert_eq!(run(&mut queue, now, &[], 0), []);
        assert_eq!(run(&mut queue, now, &[], 1), [(2, "granted")]);
    }

    /// A waiter blocked by its own tenant's cap keeps its place and does not hold others up; it is
    /// the first served once the cap lifts.
    #[test]
    fn a_tenant_at_its_cap_is_skipped_and_keeps_its_place() {
        let now = Instant::now();
        let mut queue = GrantQueue::new();
        queue.push((0, 7), now);
        queue.push((1, 8), now);
        queue.push((2, 7), now);
        queue.push((3, 8), now);
        assert_eq!(run(&mut queue, now, &[7], 1), [(1, "granted")]);
        assert_eq!(run(&mut queue, now, &[7], 5), [(3, "granted")]);
        assert_eq!(run(&mut queue, now, &[], 1), [(0, "granted")]);
        assert_eq!(run(&mut queue, now, &[], 1), [(2, "granted")]);
        assert!(queue.is_empty());
    }

    /// A waiter whose reader left is removed at once, even behind a stopped scan.
    #[test]
    fn a_gone_waiter_leaves_even_behind_a_stop() {
        let now = Instant::now();
        let mut queue = GrantQueue::new();
        queue.push((0, 1), now);
        queue.push((1, 1), now);
        let departed = queue.pump(now, BOUNDS, |(id, _)| *id == 1, |_| Acquisition::<()>::Stop);
        assert!(matches!(departed.as_slice(), [Departed::Gone((1, 1))]));
        assert_eq!(queue.len(), 1);
    }

    /// Each waiter is announced once.
    #[test]
    fn a_waiter_is_announced_once() {
        let now = Instant::now();
        let mut queue = GrantQueue::new();
        queue.push((0, 1), now);
        let mut told = 0;
        queue.announce(|_, since| {
            assert_eq!(since, now);
            told += 1;
        });
        queue.push((1, 1), now);
        queue.announce(|(id, _), _| {
            assert_eq!(*id, 1);
            told += 1;
        });
        queue.announce(|_, _| told += 100);
        assert_eq!(told, 2);
    }

    /// Never refused before the stall limit, whatever the rate; with no release measured the wait
    /// ends at the stall limit.
    #[test]
    fn a_queue_that_releases_nothing_expires_at_the_stall_limit() {
        let base = Instant::now();
        let mut queue = GrantQueue::new();
        queue.push((0, 1), base);
        assert_eq!(run(&mut queue, base + secs(119), &[], 0), []);
        let departed = queue.pump(
            base + secs(121),
            BOUNDS,
            |_| false,
            |_| Acquisition::<()>::Stop,
        );
        match departed.as_slice() {
            [
                Departed::Expired {
                    waited,
                    expected: None,
                    ..
                },
            ] => assert_eq!(*waited, secs(121)),
            other => panic!("{other:?}"),
        }
    }

    /// A queue that keeps releasing keeps its waiters past the stall limit and past the hard limit,
    /// and ends them once the releases stop.
    ///
    /// **Mutation caught:** the hard limit over the whole wait (expired at 901 s).
    #[test]
    fn a_draining_queue_keeps_waiters_past_the_stall_limit_until_the_hard_limit() {
        let base = Instant::now();
        let mut queue = GrantQueue::new();
        queue.push((0, 1), base);
        // One release a second for a minute: the next is expected within a second or so.
        for second in 0..60 {
            queue.released(base + secs(100 + second));
        }
        assert_eq!(run(&mut queue, base + secs(160), &[], 0), []);
        // The releases go on, a second apart: the waiter is kept until the hard limit.
        for second in 160..899 {
            queue.released(base + secs(second));
        }
        assert_eq!(run(&mut queue, base + secs(899), &[], 0), []);
        queue.released(base + secs(900));
        assert_eq!(run(&mut queue, base + secs(901), &[], 0), []);
        for second in 901..1_500 {
            queue.released(base + secs(second));
        }
        assert_eq!(run(&mut queue, base + secs(1_500), &[], 0), []);
        assert_eq!(
            run(&mut queue, base + secs(1_500 + 61), &[], 0),
            [(0, "expired")]
        );
    }

    /// A slow rate (one release in the window) puts the expected wait past the hard limit.
    #[test]
    fn a_waiter_behind_a_slow_rate_expires_when_the_expectation_passes_the_hard_limit() {
        let base = Instant::now();
        let mut queue = GrantQueue::new();
        for id in 0..40 {
            queue.push((id, 1), base);
        }
        queue.released(base + secs(100));
        // 40 waiters ahead at one release a minute: far past 900 s.
        let departed = queue.pump(
            base + secs(130),
            BOUNDS,
            |_| false,
            |_| Acquisition::<()>::Stop,
        );
        let expired = departed
            .iter()
            .filter(|departed| matches!(departed, Departed::Expired { .. }))
            .count();
        assert!(expired > 0 && expired < 40, "{expired}");
    }
}
