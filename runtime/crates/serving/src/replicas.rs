//! **Data-parallel replicas: which replica of a served model takes a request** (TF-P02-109,
//! ADR-0061).
//!
//! A model that fits one card is better spent as several independent copies than as a wider tensor
//! group (ADR-0049 decision 9): a copy needs no exchange, so N cards give N times the rows in
//! flight at one card's step time. This module is the *decision* and the *admission* of such a
//! group, and nothing else. The serving machinery is the one several models already use: every
//! replica is a complete model of its own (its own plugin front, executor, dynamic pool, radix
//! prefix cache and tiers), and the group is those models served under one name.
//!
//! **The router** ([`route`]) is a pure function over what the host can read between two turns:
//!
//! 1. *Prefix affinity.* The replica whose radix cache holds the longest cached prefix of the
//!    request (at least [`MIN_AFFINITY_TOKENS`], one block), among the replicas that can seat it
//!    now. A replica with no free seat loses to one that has: re-prefilling on an idle card costs
//!    less than queueing behind a full one.
//! 2. Otherwise the *least loaded*: fewest requests held (seated plus queued), then fewest queued
//!    prompt tokens.
//! 3. Ties go to the lowest index.
//!
//! A replica that cannot take the request at all (its queue is at its bound) is never chosen while
//! another can; when none can, the answer is `None` and the host keeps reading no more clients for
//! the name, exactly as a full single model does. A request that is only *queued* (nothing written,
//! no seat, no promise) may be sent to another replica by [`reroute_queued`]; a request that is
//! running never moves — the host has no word that would move one, and this module takes no
//! running request as input.
//!
//! **Bit-identical whichever replica answers** rests on the replicas being the same engine over the
//! same pins on the same GPU target. [`admit_group`] refuses, by name, a group whose pins differ or
//! whose targets are mixed (owner ruling O5 of ADR-0049), before the socket is bound.

use tenta_request_runtime::intake::PinnedVersions;

/// The shortest cached prefix that counts as affinity: one cache block. Anything shorter is noise
/// (a shared first token), and routing on it would pile unrelated requests on one replica.
pub const MIN_AFFINITY_TOKENS: usize = 16;

/// What the host reads of one replica between two turns. No field needs a step to be run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplicaView {
    /// The replica's seat count (requests it holds in flight at once).
    pub seats: usize,
    /// Requests seated now.
    pub live: usize,
    /// Requests read, routed here and not yet seated.
    pub queued: usize,
    /// The prompt tokens those queued requests carry (their encoded length, as far as the host
    /// knows it; zero when it has not tokenized them).
    pub queued_prompt_tokens: u64,
    /// The most requests (seated plus queued) the host lets this replica hold.
    pub holding_room: usize,
    /// The tokens of the request being routed that this replica's radix cache holds (a read-only
    /// lookup that counts nothing); zero when its cache is off or holds none.
    pub cached_prefix_tokens: usize,
    /// Whether the replica's head request is waiting for pool blocks it cannot be promised: such a
    /// replica cannot seat one more request now whatever its seat count says.
    pub blocked: bool,
}

impl ReplicaView {
    /// Requests held: seated plus queued.
    #[must_use]
    pub const fn held(&self) -> usize {
        self.live.saturating_add(self.queued)
    }

    /// Whether the replica may be given one more request at all.
    #[must_use]
    pub const fn can_hold(&self) -> bool {
        self.held() < self.holding_room
    }

    /// Whether one more request would be seated at the next seating pass, without waiting behind
    /// another.
    #[must_use]
    pub const fn can_seat_now(&self) -> bool {
        self.can_hold() && !self.blocked && self.held() < self.seats
    }

    /// The load key: requests held, then queued prompt tokens.
    const fn load(&self) -> (usize, u64) {
        (self.held(), self.queued_prompt_tokens)
    }
}

/// Why a replica was chosen, for the log line an operator reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteReason {
    /// The group has one replica (or one that can hold the request).
    Only,
    /// This replica's radix cache holds `tokens` of the prompt, the longest among the candidates.
    PrefixAffinity {
        /// Cached prefix tokens on the chosen replica.
        tokens: usize,
    },
    /// No candidate holds a usable prefix; this one holds the fewest requests.
    LeastLoaded,
}

impl RouteReason {
    /// The word the log line prints.
    #[must_use]
    pub const fn word(&self) -> &'static str {
        match self {
            Self::Only => "only",
            Self::PrefixAffinity { .. } => "prefix-affinity",
            Self::LeastLoaded => "least-loaded",
        }
    }
}

/// A routing decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    /// The index into the views.
    pub replica: usize,
    /// Why.
    pub reason: RouteReason,
}

/// **The replica that takes the next request**, or `None` when no replica can hold one.
#[must_use]
pub fn route(views: &[ReplicaView]) -> Option<Route> {
    route_among(views, |_| true)
}

/// [`route`] over the replicas `allowed` admits.
fn route_among(views: &[ReplicaView], allowed: impl Fn(usize) -> bool) -> Option<Route> {
    let holders: Vec<(usize, &ReplicaView)> = views
        .iter()
        .enumerate()
        .filter(|(index, view)| allowed(*index) && view.can_hold())
        .collect();
    if let [(replica, _)] = holders.as_slice() {
        return Some(Route {
            replica: *replica,
            reason: RouteReason::Only,
        });
    }
    // A replica with a free seat beats one that would make the request wait, whatever it caches.
    let immediate: Vec<(usize, &ReplicaView)> = holders
        .iter()
        .copied()
        .filter(|(_, view)| view.can_seat_now())
        .collect();
    let pool = if immediate.is_empty() {
        &holders
    } else {
        &immediate
    };
    // Prefix affinity: the longest cached prefix, ties by load, then by index.
    let affine = pool
        .iter()
        .filter(|(_, view)| view.cached_prefix_tokens >= MIN_AFFINITY_TOKENS)
        .min_by_key(|(index, view)| {
            (
                std::cmp::Reverse(view.cached_prefix_tokens),
                view.load(),
                *index,
            )
        });
    if let Some((replica, view)) = affine {
        return Some(Route {
            replica: *replica,
            reason: RouteReason::PrefixAffinity {
                tokens: view.cached_prefix_tokens,
            },
        });
    }
    let (replica, _) = pool
        .iter()
        .min_by_key(|(index, view)| (view.load(), *index))?;
    Some(Route {
        replica: *replica,
        reason: RouteReason::LeastLoaded,
    })
}

/// **Where a request that is still queued on replica `from` should go instead**, or `None` to
/// leave it.
///
/// A queued request has no seat, wrote nothing and holds no promise, so it may be sent elsewhere.
/// It is sent only when `from` cannot seat it now — every seat is taken, or `blocked` says the
/// pool cannot promise it blocks yet — and another replica can seat one more now; the target is
/// the one [`route`] picks among those. `views` carries the request's own cached-prefix figures.
/// A running request is not an input: it never moves.
#[must_use]
pub fn reroute_queued(views: &[ReplicaView], from: usize, blocked: bool) -> Option<Route> {
    let source = views.get(from)?;
    if !blocked && source.live < source.seats {
        // A free seat on `from`: the seating pass takes it.
        return None;
    }
    route_among(views, |index| {
        index != from && views.get(index).is_some_and(ReplicaView::can_seat_now)
    })
}

/// What identifies a replica for the purpose of "the same answer whichever serves it".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaIdentity {
    /// The pins the replica's executor serves now (model, processors, configuration, window).
    pub versions: PinnedVersions,
    /// The GPU target the replica runs on (`gfx1201`, `sm_86`, an Apple family), as its backend
    /// reports it.
    pub target: String,
}

/// Why a group of replicas is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplicaRefusal {
    /// A group has at least two replicas to be one.
    TooFew,
    /// Two replicas run on different GPU targets (kernels are per target, ADR-0049 ruling O5).
    MixedTargets {
        /// The first replica's target.
        first: String,
        /// The differing one.
        other: String,
        /// The differing replica's index.
        index: usize,
    },
    /// Two replicas serve different pins, so an answer would depend on which one served it.
    DifferentPins {
        /// Which pin differs: `model`, `processors`, `configuration` or `window`.
        pin: &'static str,
        /// The differing replica's index.
        index: usize,
    },
}

impl std::fmt::Display for ReplicaRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooFew => write!(formatter, "a group of replicas holds at least two replicas"),
            Self::MixedTargets {
                first,
                other,
                index,
            } => write!(
                formatter,
                "replica {index} runs on {other} and replica 0 on {first}: mixed GPU targets are \
                 refused (a replica group answers bit for bit whichever replica serves, and \
                 kernels are per target)"
            ),
            Self::DifferentPins { pin, index } => write!(
                formatter,
                "replica {index} serves a different {pin} version than replica 0: an answer \
                 would depend on which replica served it"
            ),
        }
    }
}

impl std::error::Error for ReplicaRefusal {}

/// **Admits a group of replicas**: at least two, one GPU target, one set of pins.
pub fn admit_group(replicas: &[ReplicaIdentity]) -> Result<(), ReplicaRefusal> {
    let Some((first, rest)) = replicas.split_first() else {
        return Err(ReplicaRefusal::TooFew);
    };
    if rest.is_empty() {
        return Err(ReplicaRefusal::TooFew);
    }
    for (offset, other) in rest.iter().enumerate() {
        let index = offset + 1;
        if other.target != first.target {
            return Err(ReplicaRefusal::MixedTargets {
                first: first.target.clone(),
                other: other.target.clone(),
                index,
            });
        }
        let pin = if other.versions.model() != first.versions.model() {
            Some("model")
        } else if other.versions.processors() != first.versions.processors() {
            Some("processors")
        } else if other.versions.configuration() != first.versions.configuration() {
            Some("configuration")
        } else if other.versions.context_window() != first.versions.context_window() {
            Some("window")
        } else {
            None
        };
        if let Some(pin) = pin {
            return Err(ReplicaRefusal::DifferentPins { pin, index });
        }
    }
    Ok(())
}

/// **Admits the GPU targets of the cards a group will run on**, before any card is opened: at
/// least two, all one target. [`admit_group`] holds the loaded replicas to the same rule and to
/// their pins.
pub fn admit_targets(targets: &[String]) -> Result<(), ReplicaRefusal> {
    let Some((first, rest)) = targets.split_first() else {
        return Err(ReplicaRefusal::TooFew);
    };
    if rest.is_empty() {
        return Err(ReplicaRefusal::TooFew);
    }
    match rest.iter().enumerate().find(|(_, other)| *other != first) {
        Some((offset, other)) => Err(ReplicaRefusal::MixedTargets {
            first: first.clone(),
            other: other.clone(),
            index: offset + 1,
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(seats: usize, live: usize, queued: usize, cached: usize) -> ReplicaView {
        ReplicaView {
            seats,
            live,
            queued,
            queued_prompt_tokens: (queued as u64) * 100,
            holding_room: seats * 2,
            cached_prefix_tokens: cached,
            blocked: false,
        }
    }

    #[test]
    fn the_longest_cached_prefix_wins_over_a_lighter_load() {
        let views = [view(8, 1, 0, 32), view(8, 4, 0, 160), view(8, 0, 0, 0)];
        let chosen = route(&views).expect("a route");
        assert_eq!(chosen.replica, 1);
        assert_eq!(chosen.reason, RouteReason::PrefixAffinity { tokens: 160 });
    }

    #[test]
    fn without_a_usable_prefix_the_least_loaded_takes_it_and_ties_go_to_the_lowest_index() {
        let views = [view(8, 3, 0, 0), view(8, 2, 0, 15), view(8, 2, 0, 0)];
        // 15 cached tokens is under one block: no affinity, so replicas 1 and 2 tie at two held.
        let chosen = route(&views).expect("a route");
        assert_eq!(
            (chosen.replica, chosen.reason),
            (1, RouteReason::LeastLoaded)
        );
    }

    #[test]
    fn queued_prompt_tokens_break_a_tie_in_requests_held() {
        let mut views = [view(8, 2, 0, 0), view(8, 1, 1, 0)];
        views[0].queued_prompt_tokens = 0;
        views[1].queued_prompt_tokens = 4000;
        assert_eq!(route(&views).expect("a route").replica, 0);
        views[1].queued_prompt_tokens = 0;
        // Equal on both keys: the lowest index.
        assert_eq!(route(&views).expect("a route").replica, 0);
    }

    #[test]
    fn a_full_affine_replica_loses_to_an_idle_one() {
        // Replica 0 caches the prompt and has every seat taken; replica 1 is idle.
        let views = [view(4, 4, 0, 512), view(4, 0, 0, 0)];
        let chosen = route(&views).expect("a route");
        assert_eq!(
            (chosen.replica, chosen.reason),
            (1, RouteReason::LeastLoaded)
        );
        // With a seat free on replica 0 the cache wins again.
        let views = [view(4, 3, 0, 512), view(4, 0, 0, 0)];
        assert_eq!(route(&views).expect("a route").replica, 0);
    }

    #[test]
    fn a_replica_at_its_holding_bound_is_never_chosen_while_another_can_hold() {
        let mut full = view(2, 2, 2, 900);
        full.holding_room = 4;
        let views = [full, view(2, 2, 1, 0)];
        assert!(!views[0].can_hold());
        assert_eq!(route(&views).expect("a route").replica, 1);
        // None can hold: the router answers nothing and the host reads no more clients.
        let mut both = views;
        both[1].holding_room = 3;
        assert_eq!(route(&both), None);
    }

    #[test]
    fn a_queued_request_moves_only_off_a_saturated_replica_to_one_with_a_seat() {
        // Replica 0 is saturated; its head waits. Replica 1 has a free seat.
        let views = [view(2, 2, 1, 0), view(2, 1, 0, 0)];
        let moved = reroute_queued(&views, 0, false).expect("moved");
        assert_eq!(moved.replica, 1);
        // Replica 0 could seat it itself: it stays.
        let views = [view(2, 1, 1, 0), view(2, 0, 0, 0)];
        assert_eq!(reroute_queued(&views, 0, false), None);
        // Nowhere else can seat it now: it stays.
        let views = [view(2, 2, 1, 0), view(2, 2, 0, 0)];
        assert_eq!(reroute_queued(&views, 0, false), None);
        // A pool that cannot promise blocks blocks a replica with a free seat too.
        let views = [view(4, 1, 1, 0), view(4, 1, 0, 0)];
        assert_eq!(reroute_queued(&views, 0, false), None);
        assert_eq!(reroute_queued(&views, 0, true).expect("moved").replica, 1);
        // ... and never to a replica that is itself blocked on blocks: two blocked replicas do
        // not trade their heads.
        let mut both = [view(4, 1, 1, 0), view(4, 1, 1, 0)];
        both[0].blocked = true;
        both[1].blocked = true;
        assert_eq!(reroute_queued(&both, 0, true), None);
        assert_eq!(reroute_queued(&both, 1, true), None);
    }

    fn identity(seed: u8, window: usize, target: &str) -> ReplicaIdentity {
        let hash = |byte: u8| {
            tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("replicas-test", 1).unwrap(),
                [byte; 32],
            )
        };
        ReplicaIdentity {
            versions: PinnedVersions::pin(hash(seed), hash(2), hash(3), window),
            target: target.to_owned(),
        }
    }

    #[test]
    fn targets_are_admitted_before_a_card_is_opened() {
        let named = |words: &[&str]| {
            words
                .iter()
                .map(|word| (*word).to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(admit_targets(&named(&["gfx1201", "gfx1201"])), Ok(()));
        assert!(matches!(
            admit_targets(&named(&["gfx1201", "gfx1201", "gfx1100"])),
            Err(ReplicaRefusal::MixedTargets { index: 2, .. })
        ));
        assert_eq!(
            admit_targets(&named(&["gfx1201"])),
            Err(ReplicaRefusal::TooFew)
        );
    }

    #[test]
    fn a_group_of_identical_replicas_is_admitted() {
        let group = [
            identity(1, 4096, "gfx1201"),
            identity(1, 4096, "gfx1201"),
            identity(1, 4096, "gfx1201"),
        ];
        assert_eq!(admit_group(&group), Ok(()));
    }

    #[test]
    fn mixed_targets_and_different_pins_are_refused_by_name() {
        let mixed = [identity(1, 4096, "gfx1201"), identity(1, 4096, "gfx1100")];
        let refusal = admit_group(&mixed).expect_err("mixed targets");
        assert!(matches!(
            refusal,
            ReplicaRefusal::MixedTargets { index: 1, .. }
        ));
        assert!(refusal.to_string().contains("mixed GPU targets"));
        let pins = [identity(1, 4096, "gfx1201"), identity(9, 4096, "gfx1201")];
        assert_eq!(
            admit_group(&pins),
            Err(ReplicaRefusal::DifferentPins {
                pin: "model",
                index: 1
            })
        );
        let window = [identity(1, 4096, "gfx1201"), identity(1, 2048, "gfx1201")];
        assert_eq!(
            admit_group(&window),
            Err(ReplicaRefusal::DifferentPins {
                pin: "window",
                index: 1
            })
        );
        assert_eq!(
            admit_group(&[identity(1, 4096, "gfx1201")]),
            Err(ReplicaRefusal::TooFew)
        );
    }
}
