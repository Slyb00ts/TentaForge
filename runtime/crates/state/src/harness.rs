// =============================================================================
// File: harness.rs
// Description: The publication race, written once, so the acceptance test and the evidence
//              generator run the same threads, the same rounds and the same counting.
// Example: let report = publication_race()?;
// =============================================================================

//! The card states the size of the race — eight threads, one thousand iterations — as an acceptance
//! criterion, and the same two numbers have to appear in `evidence/TF-P02-012/race-tests.md`. Two
//! places that must agree is the shape this tree has already been bitten by, so they agree here by
//! being one place: the constants and the loop live in the library, the `#[test]` asserts against
//! the report, and the example prints the same report.

use crate::canonical::CanonicalWriter;
use crate::error::{StateRefusal, StateResult};
use crate::identity::{ModelVersionId, SecurityScopeId, StateRange};
use crate::kind::StateKind;
use crate::publisher::{InMemoryVersionStore, PublicationRecord, VersionPublisher};
use crate::runtime::{StateCreation, StateRuntime};
use crate::window::{ContextWindowPolicy, LayerWindowPolicies, WindowShift};
use std::sync::{Arc, Barrier};
use std::thread;
use tenta_core_types::{ContentHash, RequestId, StateVersion, TenantId};

/// The number of threads that publish from the same expected version in each round.
pub const PUBLICATION_RACE_THREADS: usize = 8;

/// The number of rounds the race runs.
pub const PUBLICATION_RACE_ITERATIONS: usize = 1_000;

/// What one run of [`publication_race`] observed.
///
/// Every field is a count taken by the run that produced it. The test asserts against these and the
/// evidence generator prints them, so a change to the size of the race moves both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationRaceReport {
    threads: usize,
    iterations: usize,
    winners: usize,
    losers: usize,
    other_refusals: usize,
    rounds_with_exactly_one_winner: usize,
    losers_told_the_published_version: usize,
    partial_observations: usize,
    final_version: StateVersion,
}

impl PublicationRaceReport {
    /// The number of threads each round ran.
    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    /// The number of rounds.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Every publication attempted across the whole run.
    #[must_use]
    pub const fn attempts(&self) -> usize {
        self.threads * self.iterations
    }

    /// Compare-and-swaps that published.
    #[must_use]
    pub const fn winners(&self) -> usize {
        self.winners
    }

    /// Attempts refused with `LostPublicationRace`.
    #[must_use]
    pub const fn losers(&self) -> usize {
        self.losers
    }

    /// Attempts refused with anything else. A correct run has none.
    #[must_use]
    pub const fn other_refusals(&self) -> usize {
        self.other_refusals
    }

    /// Rounds in which exactly one thread published.
    #[must_use]
    pub const fn rounds_with_exactly_one_winner(&self) -> usize {
        self.rounds_with_exactly_one_winner
    }

    /// Losers whose refusal carried the version that is published now, so a retry needs no re-read.
    #[must_use]
    pub const fn losers_told_the_published_version(&self) -> usize {
        self.losers_told_the_published_version
    }

    /// Reads between rounds that saw a record which was not whole. A correct run has none.
    #[must_use]
    pub const fn partial_observations(&self) -> usize {
        self.partial_observations
    }

    /// The version published when the run ended.
    #[must_use]
    pub const fn final_version(&self) -> StateVersion {
        self.final_version
    }
}

fn race_hash(label: &str) -> StateResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    writer.hash(crate::canonical::schema("state-publication-race", 1)?)
}

fn race_creation() -> StateResult<StateCreation> {
    Ok(StateCreation {
        tenant: TenantId::new(7)?,
        security_scope: SecurityScopeId::new(11)?,
        model: ModelVersionId::new(5)?,
        request: RequestId::new(3)?,
        kind: StateKind::KvCache,
        window: LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 4)?,
    })
}

/// Runs the publication race the card's acceptance criterion describes and counts what happened.
///
/// Each round reads the published version, starts [`PUBLICATION_RACE_THREADS`] threads on a barrier
/// with that same expected version, and joins them. Between rounds it reads the published record
/// back and checks that it is whole — the version, the range and the content that belong together —
/// because a half-written record is the failure a compare-and-swap under one lock exists to exclude.
///
/// # Errors
///
/// Returns the refusal of the state runtime if the race could not be set up: a bad identity, a bad
/// range, or a publisher that cannot answer.
pub fn publication_race() -> StateResult<PublicationRaceReport> {
    let publisher = Arc::new(InMemoryVersionStore::new());
    let runtime = Arc::new(StateRuntime::new(publisher.clone()));
    let handle = runtime.create(race_creation()?)?;
    let state = handle.id();
    // Publication compares the writer epoch against the live ledger inside the same critical
    // section as the swap, so the racers need one: they are one writer's threads racing a version,
    // not several owners. Nothing fences it, so every thread reaches the version compare and the
    // race stays a race about the version.
    let writer = runtime.open_writer(state)?;
    let epoch = writer.epoch();

    let mut winners = 0_usize;
    let mut losers = 0_usize;
    let mut other_refusals = 0_usize;
    let mut rounds_with_exactly_one_winner = 0_usize;
    let mut losers_told_the_published_version = 0_usize;
    let mut partial_observations = 0_usize;

    for round in 0..PUBLICATION_RACE_ITERATIONS {
        let expected = runtime.published(state)?;
        let next = expected.successor()?;
        let round_end = (round as u64).saturating_add(1);
        let barrier = Arc::new(Barrier::new(PUBLICATION_RACE_THREADS));
        let mut threads = Vec::with_capacity(PUBLICATION_RACE_THREADS);
        for index in 0..PUBLICATION_RACE_THREADS {
            let runtime = Arc::clone(&runtime);
            let barrier = Arc::clone(&barrier);
            let content = race_hash(&format!("round-{round}-thread-{index}"))?;
            let range = StateRange::of(0, round_end)?;
            threads.push(thread::spawn(move || {
                let record =
                    PublicationRecord::exact(next, range, content, WindowShift::none(), epoch)?;
                barrier.wait();
                runtime.publish_for_harness(state, expected, epoch, record)
            }));
        }

        let mut round_winners = 0_usize;
        for thread in threads {
            match thread.join() {
                Ok(Ok(_)) => round_winners += 1,
                Ok(Err(StateRefusal::LostPublicationRace {
                    expected: asked,
                    published,
                })) => {
                    losers += 1;
                    if asked == expected && published == next {
                        losers_told_the_published_version += 1;
                    }
                }
                Ok(Err(_)) | Err(_) => other_refusals += 1,
            }
        }
        winners += round_winners;
        if round_winners == 1 {
            rounds_with_exactly_one_winner += 1;
        }

        let record = publisher.published(state)?;
        if record.version() != next || record.range().end() != round_end || record.digest().is_err()
        {
            partial_observations += 1;
        }
    }

    Ok(PublicationRaceReport {
        threads: PUBLICATION_RACE_THREADS,
        iterations: PUBLICATION_RACE_ITERATIONS,
        winners,
        losers,
        other_refusals,
        rounds_with_exactly_one_winner,
        losers_told_the_published_version,
        partial_observations,
        final_version: runtime.published(state)?,
    })
}

/// The number of threads that race one migration to its compare-and-swap in each round.
pub const MIGRATION_RACE_THREADS: usize = 4;

/// The number of rounds the migration race runs.
pub const MIGRATION_RACE_ROUNDS: usize = 500;

/// What one run of [`migration_race`] observed.
///
/// The counts live here for the same reason [`PublicationRaceReport`]'s do: the acceptance test and
/// the evidence generator have to be counting the same run. The migration race used to exist only
/// inside `examples/state-report.rs`, with its own two constants and no `#[test]` asserting any of
/// its numbers — so `TF-P02-012`'s acceptance criterion cited four threads, five hundred rounds and
/// three totals that nothing in the tree checked, and the artifact carried a sentence ("every round
/// published exactly one target") that no counter supported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationRaceReport {
    threads: usize,
    rounds: usize,
    published: usize,
    lost: usize,
    rounds_with_exactly_one_publication: usize,
    left_outside_the_safe_point: usize,
    unexpected_outcomes: usize,
    final_version: StateVersion,
}

impl MigrationRaceReport {
    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    #[must_use]
    pub const fn rounds(&self) -> usize {
        self.rounds
    }

    /// Every migration attempted across the whole run.
    #[must_use]
    pub const fn attempts(&self) -> usize {
        self.threads * self.rounds
    }

    /// Migrations that published.
    #[must_use]
    pub const fn published(&self) -> usize {
        self.published
    }

    /// Migrations that lost the compare-and-swap.
    #[must_use]
    pub const fn lost(&self) -> usize {
        self.lost
    }

    /// Rounds in which exactly one target was published.
    ///
    /// The totals alone do not say this: five hundred publications over five hundred rounds is also
    /// what two rounds publishing twice and two publishing nothing would produce.
    #[must_use]
    pub const fn rounds_with_exactly_one_publication(&self) -> usize {
        self.rounds_with_exactly_one_publication
    }

    /// Lost migrations that were left anywhere other than their safe point. A correct run has none.
    #[must_use]
    pub const fn left_outside_the_safe_point(&self) -> usize {
        self.left_outside_the_safe_point
    }

    /// Outcomes that were neither a publication nor a loss. A correct run has none.
    #[must_use]
    pub const fn unexpected_outcomes(&self) -> usize {
        self.unexpected_outcomes
    }

    #[must_use]
    pub const fn final_version(&self) -> StateVersion {
        self.final_version
    }
}

fn exact_migration_path() -> StateResult<crate::transcode::TranscodePlan> {
    use crate::transcode::{
        ResolvedTranscodeExactness, StateEncodingNode, StateTranscodeEdge, StateTranscodeGraph,
        TranscodeEdgeKind,
    };
    use tenta_device::state::{StateEncodingPhase, StateEncodingProfilePattern};

    let layout =
        crate::representation::StateLayout::new(tenta_device::state::StateLayoutClass::Paged, 16)?;
    let mut graph = StateTranscodeGraph::versioned(1);
    let from = StateEncodingNode::new(
        StateEncodingProfilePattern::new("kv-fp16", 1)?,
        StateEncodingPhase::InUse,
        layout,
    );
    let to = StateEncodingNode::new(
        StateEncodingProfilePattern::new("kv-fp16", 1)?,
        StateEncodingPhase::AtRest,
        layout,
    );
    graph.declare(StateTranscodeEdge::new(
        from.clone(),
        to.clone(),
        TranscodeEdgeKind::Copy,
        ResolvedTranscodeExactness::Exact,
        tenta_device::state::KernelCapabilityId::new("state-transcode", 1)?,
        0,
        1,
        true,
    ))?;
    graph.exact_plan(&from, &to)
}

/// Runs the migration race the card's acceptance criterion describes and counts what happened.
///
/// Each round takes one safe point and one fence, starts [`MIGRATION_RACE_THREADS`] threads on a
/// barrier, and joins them. Exactly one of them publishes; the rest have to be back at their safe
/// point with nothing prepared, because that is the only place chapter 17 lets a migration retry
/// from.
///
/// # Errors
///
/// Returns the refusal of the state runtime if the race could not be set up.
pub fn migration_race() -> StateResult<MigrationRaceReport> {
    use crate::backend::{StateAppend, StateRepresentationSpec};
    use crate::fixture::InMemoryStateBackend;
    use crate::migration::{Migration, MigrationOutcome, MigrationVerification};
    use tenta_device::state::StateEncodingPhase;

    let publisher = Arc::new(InMemoryVersionStore::new());
    let runtime = Arc::new(StateRuntime::new(publisher));
    let backend = InMemoryStateBackend::complete()?;
    let handle = runtime.create(race_creation()?)?;
    let layout =
        crate::representation::StateLayout::new(tenta_device::state::StateLayoutClass::Paged, 16)?;
    let lineage_root = crate::encoding::NumericalLineage::exact().root()?;
    let spec = StateRepresentationSpec::new(
        layout,
        lineage_root.hash().clone(),
        StateEncodingPhase::InUse,
        lineage_root,
    );
    let representation = runtime.materialize(&backend, &handle, &spec)?;
    let writer = runtime.open_writer(handle.id())?;
    let (handle, _) = runtime.append(
        &backend,
        &handle,
        &representation,
        StateVersion::initial(),
        &writer,
        StateAppend::new(8, vec![1, 2, 3])?,
    )?;
    let state = handle.id();

    let mut published = 0_usize;
    let mut lost = 0_usize;
    let mut rounds_with_exactly_one_publication = 0_usize;
    let mut left_outside_the_safe_point = 0_usize;
    let mut unexpected_outcomes = 0_usize;

    for round in 0..MIGRATION_RACE_ROUNDS {
        let snapshot = runtime.published(state)?;
        let safe_point = runtime.commit_safe_point(state)?;
        // One fence per round, shared by the threads: they are racers of one migration under one
        // ownership change, not separate ownership changes.
        let fenced = runtime.fence_writer(&handle, TenantId::new(7)?, SecurityScopeId::new(11)?)?;
        let barrier = Arc::new(Barrier::new(MIGRATION_RACE_THREADS));
        let mut threads = Vec::with_capacity(MIGRATION_RACE_THREADS);
        for index in 0..MIGRATION_RACE_THREADS {
            let runtime = Arc::clone(&runtime);
            let barrier = Arc::clone(&barrier);
            let content = race_hash(&format!("migration-{round}-{index}"))?;
            let path = exact_migration_path()?;
            threads.push(thread::spawn(move || -> StateResult<MigrationOutcome> {
                let verification =
                    MigrationVerification::new(true, Some(content.clone()), true, true, true);
                let migration = Migration::begin(state, safe_point)
                    .fence(fenced)?
                    .snapshot(snapshot)?
                    .reserve_target(path)?
                    .transfer(content.clone())?
                    .verify(&verification)?;
                let record = PublicationRecord::exact(
                    snapshot.successor()?,
                    StateRange::of(0, 8)?,
                    content,
                    WindowShift::none(),
                    fenced,
                )?;
                barrier.wait();
                migration.publish(&runtime, record)
            }));
        }

        let mut round_publications = 0_usize;
        for thread in threads {
            match thread.join() {
                Ok(Ok(MigrationOutcome::Published { .. })) => round_publications += 1,
                Ok(Ok(MigrationOutcome::Lost { migration, .. })) => {
                    lost += 1;
                    if migration.phase() != crate::error::MigrationPhase::SafePoint
                        || migration.expected_version().is_some()
                    {
                        left_outside_the_safe_point += 1;
                    }
                }
                // `MigrationOutcome` is `#[non_exhaustive]`, but this is its own crate: the two
                // arms above are all of them. What is left is a refusal or a panicked thread, and
                // both are counted rather than ignored — a refusal that went uncounted is how a
                // race reports a clean run it never had.
                Ok(Err(_)) | Err(_) => unexpected_outcomes += 1,
            }
        }
        published += round_publications;
        if round_publications == 1 {
            rounds_with_exactly_one_publication += 1;
        }
    }

    Ok(MigrationRaceReport {
        threads: MIGRATION_RACE_THREADS,
        rounds: MIGRATION_RACE_ROUNDS,
        published,
        lost,
        rounds_with_exactly_one_publication,
        left_outside_the_safe_point,
        unexpected_outcomes,
        final_version: runtime.published(state)?,
    })
}
