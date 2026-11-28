// =============================================================================
// File: cache.rs
// Description: The autotuning cache: entries by exact key, checked for validity before use, and a
//              choice made only among candidates the registry produced.
// Example: cache.choose(&key, &legal)?
// =============================================================================

//! Four rules.
//!
//! **The key is exact.** Entries are filed under the digest of all eleven components and the whole
//! key is compared after the hit; a digest holding another key is a
//! [`crate::error::AutotuneRefusal::KeyDigestCollision`], never a substitution. There is no nearest
//! key, no "same device, close enough shape class", and no lookup taking fewer than eleven
//! components.
//!
//! **Validity is checked before use, not at write time.** The five conditions are read off the key
//! the entry was taken under and compared with the key being asked about; a difference is a refusal
//! naming the condition. An entry is not deleted when it goes stale — it is *not used*, which is
//! the difference between a cache that can explain itself and one that cannot.
//!
//! **A choice that does not reproduce is refused.** [`AutotuneCache::choose`] ranks by the mean, but
//! only after the winner's 95% interval clears every rival's: a lead smaller than the two
//! half-widths added together is a lead the trials did not establish, and the same run repeated
//! picks the other candidate. `ADR-0003` bounds the variation inside one candidate's trials and
//! says nothing about two of them, so the comparison between candidates is stated here.
//!
//! **A choice is made only among candidates the registry produced.** [`AutotuneCache::choose`]
//! takes a [`LegalCandidates`], which is built from `tenta_kernels::KernelRegistry` and nowhere
//! else. A measured candidate outside that set is refused rather than chosen: an autotuning number
//! is evidence about how fast something is, never evidence that it is legal.

use crate::entry::AutotuneEntry;
use crate::error::{AutotuneRefusal, AutotuneResult};
use crate::key::AutotuneKey;
use std::collections::BTreeMap;
use tenta_core_types::ContentHash;
use tenta_kernels::{KernelKey, KernelRegistry};
use tenta_quant::RegisteredSemanticId;
use tenta_telemetry::Direction;

/// The kernels the registry answered with for the keys the compiler legalised.
///
/// The only constructor takes the registry and whole [`KernelKey`]s, so the set is the registry's
/// answer and not a list a caller assembled. Empty is a legal value and means the registry refused
/// every key: a choice over an empty set is [`AutotuneRefusal::CandidateOutsideLegalSet`], not a
/// fallback.
///
/// Several keys rather than one, because that is the shape of the question. Two launch variants of
/// one kernel — two tilings, two workgroup shapes, two layouts — are two exact keys and one
/// `KernelVersion`; they are exactly what an autotuning run compares, and a set built from a single
/// key could never hold two of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LegalCandidates {
    identities: Vec<RegisteredSemanticId>,
}

impl LegalCandidates {
    /// Asks the registry which kernels are legal for these exact keys.
    pub fn of(registry: &KernelRegistry, keys: &[KernelKey]) -> AutotuneResult<Self> {
        let mut identities = Vec::new();
        for key in keys {
            for entry in registry.legal_candidates(key)? {
                let identity = entry.descriptor().identity().clone();
                if !identities.contains(&identity) {
                    identities.push(identity);
                }
            }
        }
        Ok(Self { identities })
    }

    #[must_use]
    pub fn contains(&self, candidate: &RegisteredSemanticId) -> bool {
        self.identities.contains(candidate)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.identities.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.identities.is_empty()
    }
}

/// What one key's measurements amount to.
#[derive(Clone, Debug, PartialEq)]
struct CacheSlot {
    key: AutotuneKey,
    entries: Vec<AutotuneEntry>,
}

/// Every autotuning result this process holds.
#[derive(Clone, Debug, Default)]
pub struct AutotuneCache {
    slots: BTreeMap<ContentHash, CacheSlot>,
}

impl AutotuneCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
        }
    }

    /// Stores an entry.
    ///
    /// Refuses a second entry for the same key and the same candidate: two measurements of one
    /// thing that disagree are a finding, and the later one must not win silently. Measuring the
    /// same candidate again after a driver change is a *different* key, so it lands in a different
    /// slot and this refusal never blocks a re-measurement that means something.
    pub fn store(&mut self, key: &AutotuneKey, entry: AutotuneEntry) -> AutotuneResult<()> {
        let digest = key.identity()?;
        match self.slots.get_mut(&digest) {
            Some(slot) => {
                if let Some(component) = slot.key.first_difference(key) {
                    return Err(AutotuneRefusal::EntryDoesNotDescribeRequest { component });
                }
                if slot
                    .entries
                    .iter()
                    .any(|existing| existing.candidate() == entry.candidate())
                {
                    return Err(AutotuneRefusal::DuplicateEntry);
                }
                slot.entries.push(entry);
            }
            None => {
                self.slots.insert(
                    digest,
                    CacheSlot {
                        key: key.clone(),
                        entries: vec![entry],
                    },
                );
            }
        }
        Ok(())
    }

    /// Every entry measured under this exact key, after the validity check.
    ///
    /// A stale entry is a refusal naming the condition, not an empty answer: a caller that sees
    /// "nothing measured" would go and measure, and a caller that sees "the driver changed" knows
    /// why.
    pub fn entries(&self, key: &AutotuneKey) -> AutotuneResult<&[AutotuneEntry]> {
        let digest = key.identity()?;
        let Some(slot) = self.slots.get(&digest) else {
            return Err(AutotuneRefusal::NothingMeasured);
        };
        // A digest is a bucket. The fields decide.
        if let Some(component) = slot.key.first_difference(key) {
            let _ = component;
            return Err(AutotuneRefusal::KeyDigestCollision { digest });
        }
        for entry in &slot.entries {
            entry.still_valid(key)?;
        }
        Ok(&slot.entries)
    }

    /// The candidate to run, chosen among the legal ones by their measured means.
    ///
    /// Every entry consulted has already passed `ADR-0003` — that happened when it was admitted —
    /// and the direction comes from the metric rather than from the caller, so a duration is
    /// compared the way a duration should be and a throughput the way a throughput should be.
    ///
    /// Two entries measured with different metrics are not comparable and are refused rather than
    /// ranked. So are two entries whose intervals overlap: see
    /// [`AutotuneRefusal::CandidatesDoNotSeparate`].
    pub fn choose(
        &self,
        key: &AutotuneKey,
        legal: &LegalCandidates,
    ) -> AutotuneResult<RegisteredSemanticId> {
        let entries = self.entries(key)?;
        let mut best: Option<&AutotuneEntry> = None;
        let mut metric = None;
        for entry in entries {
            if !legal.contains(entry.candidate()) {
                return Err(AutotuneRefusal::CandidateOutsideLegalSet);
            }
            match metric {
                None => metric = Some(entry.metric()),
                Some(first) if first == entry.metric() => {}
                Some(_) => return Err(AutotuneRefusal::IncomparableCandidates),
            }
            best = Some(match best {
                None => entry,
                Some(incumbent) => {
                    let improved = match entry.metric().direction() {
                        Direction::LargerIsBetter => {
                            entry.statistics().mean() > incumbent.statistics().mean()
                        }
                        Direction::SmallerIsBetter => {
                            entry.statistics().mean() < incumbent.statistics().mean()
                        }
                        // `Direction` is `#[non_exhaustive]`. A direction this build does not know
                        // cannot order two means, and guessing one way would silently pick the
                        // slower kernel for every metric added upstream.
                        _ => return Err(AutotuneRefusal::IncomparableCandidates),
                    };
                    if improved { entry } else { incumbent }
                }
            });
        }
        let winner = best.ok_or(AutotuneRefusal::NothingMeasured)?;
        // A mean that wins by less than the two half-widths added together wins by noise, and the
        // same harness run again picks the other candidate. `ADR-0003` bounds the variation inside
        // one candidate's trials and says nothing about two of them, so the rule lives here.
        for rival in entries {
            if rival.candidate() == winner.candidate() {
                continue;
            }
            let distance = (winner.statistics().mean() - rival.statistics().mean()).abs();
            let reach = winner.interval().half_width() + rival.interval().half_width();
            if distance <= reach {
                return Err(AutotuneRefusal::CandidatesDoNotSeparate {
                    winner: Box::new(winner.candidate().clone()),
                    rival: Box::new(rival.candidate().clone()),
                });
            }
        }
        Ok(winner.candidate().clone())
    }

    /// How many keys have been measured.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}
