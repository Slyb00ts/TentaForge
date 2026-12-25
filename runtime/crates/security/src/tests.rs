// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria, one test each.
// Example: cargo test -p tenta-security
// =============================================================================

//! Two habits from the rest of the tree are kept here.
//!
//! **A structural test reads the source.** Some of chapter 33's rules are absences — no parameter
//! that turns a refusal off, no field that could hold a secret, no variant without a store. An
//! absence cannot be observed by calling a function, so those tests read the file and assert what
//! is not in it.
//!
//! **A forgery is built where a forgery would be built.** `AdmissionBinding::issued` is
//! `pub(crate)`, so this module can reach it and nothing outside can. Where a test needs the token
//! an attacker would need — a byte-identical replica of one already spent — it builds one, and the
//! store refuses it by identity rather than by having been unable to see it.

use crate::administrative::{ReclaimBody, ReclaimRequest, ReclaimedResource, authorize_reclaim};
use crate::admission::{
    AdmissionBinding, AdmissionSubject, AuthorizationLogIndex, AuthorizedBody, WorkAdmissionId,
    payload_hash,
};
use crate::audit::{AuditAction, AuditRecord, AuditSink, RecordingAudit};
use crate::authority::{AdmissionRequest, AuthorizationStateMachine};
use crate::canonical::{CanonicalWriter, schema};
use crate::checkpoint::{CheckpointFormat, ConversionAllowlist};
use crate::context::{PolicyVersion, ResourceClass, Scope, ScopeSet, SecurityContext, SubjectId};
use crate::error::SecurityRefusal;
use crate::isolation::{CrossTenantBatching, ManagedExecutionBindings, admit_isolation};
#[cfg(unix)]
use crate::journal::{AuthorityLedger, AuthorityRecord, FileAuthorityLedger, PublishedAuthority};
use crate::journal::{ConsumptionJournal, ConsumptionRecord, FileConsumptionJournal};
use crate::maintenance::{AuthorizedMaintenance, TransitionAuthorization};
use crate::memory::{TenantBufferPool, TenantNamespace};
use crate::operation::{AuthoritativeStore, AuthorizedOperationKind};
use crate::store::{
    AdmissionIdentity, AttemptKeyMatch, AttemptOutcome, BackendAttribution, InFlightStanding,
    OperationIntent, OperationStore, resolve_attempt,
};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;
use tenta_core_types::{
    AuthorityDomainId, ContentHash, NoSecureClock, ProvisionedClock, RequestId, RevocationEpoch,
    SecureTimestamp, SecurityContextId, TenantId,
};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_executor::SecurityContextClaims;
use tenta_executor::error::ExecutorResult;
use tenta_executor::event::{BackendError, BackendErrorKind};
use tenta_executor::identity::{AttemptRecoveryDomainId, BackendIncarnationId, OperationAttemptId};
use tenta_executor::recovery::{
    AttemptInFlightLease, AttemptResolution, AttemptStartRecord, AttemptTakeoverSemantics,
    BackendAttemptStatus, BackendOperationKind, OperationAttemptKey, OperationIdempotencyKey,
    RecoveryDomainPosition,
};
use tenta_executor::slot::{RequestSlotId, SlotGeneration};
use tenta_executor::store::RecoveryDomainStore;
use tenta_executor::time::{
    RecoveryDomainCertificate, RecoveryDomainSequence, SecureTimestamp as DomainTimestamp,
};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const FOREVER: SecureTimestamp = SecureTimestamp::from_seconds(u64::MAX);
const NOW: SecureTimestamp = SecureTimestamp::from_seconds(1_000);
const EXPIRY: SecureTimestamp = SecureTimestamp::from_seconds(2_000);

fn hash(text: &str) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text(text);
    writer
        .hash(schema("security-test", 1).expect("a schema"))
        .expect("a hash")
}

fn context_id(raw: u64) -> SecurityContextId {
    SecurityContextId::new(raw).expect("a context identity")
}

fn tenant(raw: u64) -> TenantId {
    TenantId::new(raw).expect("a tenant identity")
}

fn request(raw: u64) -> RequestId {
    RequestId::new(raw).expect("a request identity")
}

fn attempt(raw: u64) -> OperationAttemptId {
    OperationAttemptId::new(raw).expect("an attempt identity")
}

fn admission_identity(token: &AdmissionBinding) -> AdmissionIdentity {
    AdmissionIdentity::new(token.authority_domain_id().clone(), token.id().get())
}

fn key(text: &str) -> OperationIdempotencyKey {
    OperationIdempotencyKey::new(hash(text))
}

fn clock() -> ProvisionedClock {
    ProvisionedClock::at(NOW)
}

fn domain() -> AuthorityDomainId {
    authority(99, 99)
        .authority_domain_id()
        .expect("authority domain")
}

/// A context with every scope, expiring at [`EXPIRY`].
fn context(id: u64, owner: u64) -> SecurityContext {
    SecurityContext::issued(
        context_id(id),
        tenant(owner),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    )
}

#[test]
fn claims_view_preserves_all_fields_and_rejects_each_independent_difference() {
    let context = SecurityContext::issued(
        context_id(17),
        tenant(23),
        SubjectId::new("subject-with-detail").expect("a subject"),
        ScopeSet::of(&[Scope::CacheRead, Scope::Inference]),
        PolicyVersion::new(9),
        RevocationEpoch::new(4),
        SecureTimestamp::from_seconds(4_321),
    );
    let claims = context.claims_view();

    assert_eq!(claims.id(), context.id());
    assert_eq!(claims.tenant(), context.tenant());
    assert_eq!(claims.subject(), context.subject().as_str());
    assert_eq!(
        claims.scopes(),
        &["cache:read".to_owned(), "inference".to_owned()]
    );
    assert_eq!(claims.policy_version(), context.policy_version().get());
    assert_eq!(claims.revocation_epoch(), context.revocation_epoch());
    assert_eq!(claims.credential_expiry(), context.credential_expiry());
    assert!(context.claims_match(&claims));

    let changed = [
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            "other-subject".to_owned(),
            vec!["cache:read".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["cache:read ".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["scope:unknown".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["cache:read".to_owned(), "cache:read".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["inference".to_owned(), "cache:read".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["cache:read".to_owned(), "inference".to_owned()],
            10,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["cache:read".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(5),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["cache:read".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_322),
        ),
        SecurityContextClaims::new(
            SecurityContextId::new(18).expect("another context"),
            context.tenant(),
            context.subject().as_str().to_owned(),
            vec!["cache:read".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
        SecurityContextClaims::new(
            context.id(),
            tenant(24),
            context.subject().as_str().to_owned(),
            vec!["cache:read".to_owned(), "inference".to_owned()],
            9,
            RevocationEpoch::new(4),
            SecureTimestamp::from_seconds(4_321),
        ),
    ];
    for candidate in changed {
        assert!(!context.claims_match(&candidate));
    }
}

/// An authority with one open context.
fn authority(id: u64, owner: u64) -> AuthorizationStateMachine {
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine.open(context(id, owner)).expect("a fresh context");
    machine
}

fn subject(id: u64, owner: u64, raw_request: u64) -> AdmissionSubject {
    AdmissionSubject::Request {
        request: request(raw_request),
        tenant: tenant(owner),
        security_context: context_id(id),
    }
}

fn admission_request(
    id: u64,
    owner: u64,
    operation: AuthorizedOperationKind,
    raw_attempt: u64,
    body: &str,
) -> AdmissionRequest {
    AdmissionRequest {
        context: context_id(id),
        operation,
        subject: subject(id, owner, 7),
        attempt: attempt(raw_attempt),
        idempotency_key: key(body),
        payload_hash: hash(body),
        expires_at: EXPIRY,
    }
}

/// One live token for `operation`, on the body named by `body`.
fn admit(
    machine: &AuthorizationStateMachine,
    id: u64,
    owner: u64,
    operation: AuthorizedOperationKind,
    raw_attempt: u64,
    body: &str,
) -> AdmissionBinding {
    machine
        .admit(
            &clock(),
            admission_request(id, owner, operation, raw_attempt, body),
        )
        .expect("an admission")
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn forged_claims(
    authority_domain_id: AuthorityDomainId,
    id: WorkAdmissionId,
    index: AuthorizationLogIndex,
    attempt: OperationAttemptId,
    idempotency_key: OperationIdempotencyKey,
    operation: AuthorizedOperationKind,
    subject: AdmissionSubject,
    payload_hash: ContentHash,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
    expires_at: SecureTimestamp,
) -> crate::admission::AdmissionClaims {
    AdmissionBinding::issued(
        authority_domain_id,
        id,
        index,
        attempt,
        idempotency_key,
        operation,
        subject,
        payload_hash,
        policy_version,
        revocation_epoch,
        expires_at,
        None,
    )
    .claims()
}

#[cfg(unix)]
fn assert_unknown_admission(
    machine: &AuthorizationStateMachine,
    claims: crate::admission::AdmissionClaims,
) {
    let admission = claims.id().get();
    assert!(matches!(
        machine.authorize_consumption(&clock(), claims),
        Err(SecurityRefusal::UnknownAdmission { admission: found }) if found == admission
    ));
}

fn intent_for(
    admission: &AdmissionBinding,
    backend: Option<BackendAttribution>,
) -> OperationIntent {
    intent_with_claims(admission, backend, hash("handoff-claims"))
}

/// The same intent with the immutable handoff claims a handoff operation must name.
fn intent_with_claims(
    admission: &AdmissionBinding,
    backend: Option<BackendAttribution>,
    claims: ContentHash,
) -> OperationIntent {
    let carries = matches!(
        admission.operation(),
        AuthorizedOperationKind::StateImport | AuthorizedOperationKind::HandoffPublish
    );
    OperationIntent::new(
        admission.authority_domain_id().clone(),
        admission.operation(),
        admission.subject(),
        admission.attempt(),
        admission.idempotency_key().clone(),
        admission.payload_hash().clone(),
        carries.then_some(claims),
        backend,
    )
}

/// A path this test may write a journal to, emptied first so a previous run cannot answer for it.
fn journal_path(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "tenta-security-{name}-{}.journal",
        std::process::id()
    ));
    let _ignored = std::fs::remove_file(&path);
    path
}

#[cfg(unix)]
fn authority_header_path(path: &std::path::Path) -> PathBuf {
    path.with_file_name(format!(
        "{}.authority-header",
        path.file_name()
            .expect("a journal filename")
            .to_string_lossy()
    ))
}

/// A store over that path, holding exactly what the path holds. Calling it twice is a restart.
fn journaled(kind: AuthoritativeStore, path: &std::path::Path) -> OperationStore {
    OperationStore::journaled(kind, Box::new(FileConsumptionJournal::at(path)))
        .expect("a store over its journal")
}

#[cfg(unix)]
fn read_ledger(path: &std::path::Path) -> Vec<AuthorityRecord> {
    let mut ledger = FileAuthorityLedger::at(path);
    ledger
        .acquire_exclusive()
        .expect("the ledger can be opened");
    ledger.read().expect("the ledger can be read")
}

/// A store of a kind chapter 33 requires to be durable, over a medium of its own.
///
/// There is no in-memory shortcut for these three: `consume` refuses without a ledger, which is the
/// point of `a_store_whose_record_must_outlive_the_process_refuses_to_consume_without_one`.
fn durable(kind: AuthoritativeStore, name: &str) -> OperationStore {
    assert!(
        kind.requires_durable_consumption(),
        "{kind} does not need a medium; build it with `OperationStore::new`"
    );
    journaled(kind, &journal_path(name))
}

#[test]
#[cfg(unix)]
fn ledger_relative_and_absolute_spellings_share_one_owner() {
    let relative = PathBuf::from(format!(
        ".tenta-security-relative-ledger-{}",
        std::process::id()
    ));
    let absolute = std::env::current_dir()
        .expect("the current directory")
        .join(&relative);
    let _ = std::fs::remove_file(&relative);
    let _ = std::fs::remove_file(absolute.with_file_name(format!(
        "{}.authority-header",
        relative.file_name().expect("a ledger filename").to_string_lossy()
    )));
    let owner = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&relative)))
        .expect("the relative owner");
    assert!(
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&absolute))).is_err(),
        "an absolute spelling acquired the relative ledger"
    );
    drop(owner);
    let _ = std::fs::remove_file(&relative);
    let _ = std::fs::remove_file(absolute.with_file_name(format!(
        "{}.authority-header",
        relative.file_name().expect("a ledger filename").to_string_lossy()
    )));
}

#[test]
#[cfg(unix)]
fn ledger_namespace_replacement_after_acquisition_is_refused() {
    let path = journal_path("ledger-replacement");
    let replacement = path.with_extension("replacement");
    let mut ledger = FileAuthorityLedger::at(&path);
    ledger
        .acquire_exclusive()
        .expect("the ledger can be acquired");
    std::fs::rename(&path, &replacement).expect("the original ledger can be moved");
    std::fs::write(&path, b"").expect("a replacement ledger");
    assert!(ledger.read().is_err(), "the replacement inode was accepted");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&replacement);
}

#[test]
#[cfg(unix)]
fn header_namespace_replacement_after_acquisition_is_refused() {
    let path = journal_path("header-replacement");
    let header = path.with_file_name(format!(
        "{}.authority-header",
        path.file_name()
            .expect("a ledger filename")
            .to_string_lossy()
    ));
    let replacement = header.with_extension("replacement");
    let authority = AuthorizationStateMachine::new().expect("secure installation entropy");
    let expected = crate::journal::AuthorityLedgerHeader::new(
        authority
            .authority_domain_id()
            .expect("an authority domain"),
        authority
            .installation_identity()
            .expect("an installation identity"),
    );
    let mut ledger = FileAuthorityLedger::at(&path);
    ledger
        .acquire_exclusive()
        .expect("the ledger can be acquired");
    ledger
        .install_header(&expected)
        .expect("the header can be installed");
    std::fs::rename(&header, &replacement).expect("the original header can be moved");
    std::fs::write(&header, b"replacement").expect("a replacement header");
    assert!(
        ledger.read_header().is_err(),
        "the replacement header inode was accepted"
    );
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&header);
    let _ = std::fs::remove_file(&replacement);
}

#[test]
#[cfg(unix)]
fn missing_header_with_records_is_refused() {
    let path = journal_path("missing-header");
    let header = path.with_file_name(format!(
        "{}.authority-header",
        path.file_name()
            .expect("a ledger filename")
            .to_string_lossy()
    ));
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("the authority");
    machine.open(context(1, 1)).expect("a context");
    let _ = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        1,
        "body",
    );
    drop(machine);
    std::fs::remove_file(&header).expect("the header");
    assert!(
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path))).is_err()
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
#[cfg(unix)]
fn duplicate_or_mismatched_header_is_refused() {
    for (label, replacement) in [("duplicate-header", None), ("mismatched-header", Some(()))] {
        let path = journal_path(label);
        let header = path.with_file_name(format!(
            "{}.authority-header",
            path.file_name()
                .expect("a ledger filename")
                .to_string_lossy()
        ));
        let machine =
            AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
                .expect("the authority");
        drop(machine);
        let original = std::fs::read_to_string(&header).expect("the header");
        let replacement = match replacement {
            None => format!("{original}{original}"),
            Some(()) => {
                let fields: Vec<_> = original.split_whitespace().collect();
                format!("authority-header-v1 {} 01{}\n", fields[1], "00".repeat(31))
            }
        };
        std::fs::write(&header, replacement).expect("the malformed header");
        assert!(
            AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path))).is_err()
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&header);
    }
}

#[test]
fn equal_local_admission_ids_remain_distinct_across_authority_domains() {
    let first = authority(1, 1);
    let second = authority(2, 1);
    let mut store = OperationStore::new(AuthoritativeStore::PreparationRegistry);
    let first_token = admit(
        &first,
        1,
        1,
        AuthorizedOperationKind::PrepareRebind,
        5,
        "first",
    );
    let second_token = admit(
        &second,
        2,
        1,
        AuthorizedOperationKind::PrepareRebind,
        6,
        "second",
    );
    let first_domain = first_token.authority_domain_id().clone();
    let second_domain = second_token.authority_domain_id().clone();
    let first_backend = BackendAttribution::new(
        BackendOperationKind::Submit,
        BackendIncarnationId::new(3).expect("an incarnation"),
        11,
    );
    let second_backend = BackendAttribution::new(
        BackendOperationKind::Copy,
        BackendIncarnationId::new(4).expect("an incarnation"),
        12,
    );
    let first_intent = intent_for(&first_token, Some(first_backend.clone()));
    let second_intent = intent_for(&second_token, Some(second_backend.clone()));
    let first_identity = AdmissionIdentity::new(first_domain.clone(), 1);
    let second_identity = AdmissionIdentity::new(second_domain.clone(), 1);
    store
        .consume(first_token, first_intent.clone(), &first, &clock())
        .expect("the first domain token is consumed");
    store
        .consume(second_token, second_intent.clone(), &second, &clock())
        .expect("the second domain token is consumed");
    assert!(store.was_consumed(&first_identity));
    assert!(store.was_consumed(&second_identity));
    assert_eq!(
        store.intent(&first_identity).expect("the first intent"),
        &first_intent
    );
    assert_eq!(
        store.intent(&second_identity).expect("the second intent"),
        &second_intent
    );
    let (first_attempt, first_rebuilt) = store
        .rebuild_attempt(&first_identity)
        .expect("the first attempt");
    let (second_attempt, second_rebuilt) = store
        .rebuild_attempt(&second_identity)
        .expect("the second attempt");
    assert_eq!(first_attempt, attempt(5));
    assert_eq!(second_attempt, attempt(6));
    assert_eq!(first_rebuilt, first_backend);
    assert_eq!(second_rebuilt, second_backend);
}

#[test]
fn equal_admission_fields_from_different_domains_are_not_equal() {
    let first = authority(1, 1);
    let second = authority(2, 1);
    let first_token = AdmissionBinding::issued(
        first.authority_domain_id().expect("the first domain"),
        WorkAdmissionId(1),
        AuthorizationLogIndex::at(1),
        attempt(5),
        key("same-origin"),
        AuthorizedOperationKind::StepCommit,
        subject(1, 1, 7),
        hash("same-origin"),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
        None,
    );
    let second_token = AdmissionBinding::issued(
        second.authority_domain_id().expect("the second domain"),
        WorkAdmissionId(1),
        AuthorizationLogIndex::at(1),
        attempt(5),
        key("same-origin"),
        AuthorizedOperationKind::StepCommit,
        subject(1, 1, 7),
        hash("same-origin"),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
        None,
    );
    assert_ne!(first_token, second_token);
}

#[test]
fn foreign_authority_domain_is_refused_before_local_id_lookup() {
    let local = authority(11, 1);
    let foreign = authority(12, 1);
    let token = admit(
        &foreign,
        12,
        1,
        AuthorizedOperationKind::PrepareRebind,
        5,
        "foreign",
    );
    let intent = intent_for(&token, None);
    let admission = token.id().get();
    let mut store = OperationStore::new(AuthoritativeStore::PreparationRegistry);
    let refusal = store
        .consume(token, intent, &local, &clock())
        .expect_err("a foreign domain cannot enter the local store");
    assert_eq!(refusal, SecurityRefusal::UnknownAdmission { admission });
    assert!(!store.was_consumed(&AdmissionIdentity::new(
        foreign.authority_domain_id().expect("foreign domain"),
        admission,
    )));
}

#[test]
fn fresh_authority_origins_are_nonzero_and_distinct() {
    let first = authority(21, 1);
    let second = authority(22, 1);
    let first_domain = first.authority_domain_id().expect("first domain");
    let second_domain = second.authority_domain_id().expect("second domain");
    assert_ne!(first_domain, second_domain);
    assert!(
        first_domain
            .as_content_hash()
            .digest()
            .iter()
            .any(|byte| *byte != 0)
    );
    assert!(
        second_domain
            .as_content_hash()
            .digest()
            .iter()
            .any(|byte| *byte != 0)
    );
}

/// The source of one module, for the tests that assert an absence.
fn source(module: &str) -> String {
    let path = format!("{}/src/{module}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path} is readable: {error}"))
}

/// The same source with its comments removed, so a rule's own prose cannot satisfy a test looking
/// for the rule's code.
fn code_only(text: &str) -> String {
    text.lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") { "" } else { line }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A body an admission can be issued for, with a field that is the authorization and is excluded.
#[derive(Debug)]
struct TestBody {
    version: u64,
    payload: &'static str,
    /// What the authorization field would hold. Never written into the hash.
    authorization: u64,
}

impl AuthorizedBody for TestBody {
    fn write_canonical_without_authorization(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.version);
        writer.text(self.payload);
    }
}

// ---------------------------------------------------------------------------
// The token
// ---------------------------------------------------------------------------

#[test]
fn admission_binding_is_single_use() {
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let admission = token.id();
    let identity = admission_identity(&token);
    let intent = intent_for(&token, None);
    // A second live check, taken while the token still exists, so the replica below is refused for
    // having been spent rather than for having no witness.

    let mut store = durable(AuthoritativeStore::StepCommitStore, "single-use");
    store
        .consume(token, intent.clone(), &machine, &clock())
        .expect("the first use is admitted");
    assert!(store.was_consumed(&identity));
    let writes = store.writes();

    // The replica an attacker would need: same identity, same clauses, minted where the real one
    // is minted. The store refuses it because the identity was spent, not because it could tell
    // the difference.
    let replica = AdmissionBinding::issued(
        machine.authority_domain_id().expect("authority domain"),
        admission,
        crate::admission::AuthorizationLogIndex::at(99),
        attempt(5),
        key("body"),
        AuthorizedOperationKind::StepCommit,
        subject(1, 1, 7),
        hash("body"),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
        None,
    );
    let refusal = store
        .consume(replica, intent, &machine, &clock())
        .expect_err("a spent identity is refused");
    assert_eq!(
        refusal,
        SecurityRefusal::AdmissionAlreadyConsumed {
            admission: identity.admission()
        }
    );
    assert_eq!(store.writes(), writes, "the refusal wrote nothing");
}

/// **A consumed token's record leaves the machine, and nothing accepts the token again.**
///
/// The replicas carry every field of the real token, its log index too, so no comparison of fields
/// can refuse them.
#[test]
#[cfg(unix)]
fn a_consumed_admission_leaves_the_machine_and_is_refused_everywhere() {
    let machine = authority(1, 1);
    let kind = AuthorizedOperationKind::StepCommit;
    let mut store = durable(AuthoritativeStore::StepCommitStore, "consumed-leaves");
    let mut elsewhere = durable(AuthoritativeStore::StepCommitStore, "consumed-leaves-other");
    let replica_of = |claims: &crate::admission::AdmissionClaims| {
        AdmissionBinding::issued(
            claims.authority_domain_id().clone(),
            claims.id(),
            claims.linearization_index(),
            claims.attempt(),
            claims.idempotency_key().clone(),
            claims.operation(),
            claims.subject(),
            claims.payload_hash().clone(),
            claims.policy_version(),
            claims.revocation_epoch(),
            claims.expires_at(),
            None,
        )
    };

    // Two tokens stay open while a hundred are issued and spent around them.
    let open = admit(&machine, 1, 1, kind, 1, "open");
    let revoked = admit(&machine, 1, 1, kind, 2, "revoked");
    let mut spent = Vec::new();
    for raw in 3..103 {
        let token = admit(&machine, 1, 1, kind, raw, "body");
        let (claims, intent) = (token.claims(), intent_for(&token, None));
        store
            .consume(token, intent.clone(), &machine, &clock())
            .expect("the first use");
        spent.push((claims, intent));
    }
    assert_eq!(
        machine.issued_admissions(),
        2,
        "the open tokens' records alone"
    );
    assert!(machine.abandoned_admissions().is_empty());

    for (claims, intent) in &spent {
        let admission = claims.id().get();
        assert_eq!(
            store
                .consume(replica_of(claims), intent.clone(), &machine, &clock())
                .err(),
            Some(SecurityRefusal::AdmissionAlreadyConsumed { admission })
        );
        // Another store of the same machine holds no consumption of it: the machine refuses there.
        assert_eq!(
            elsewhere
                .consume(replica_of(claims), intent.clone(), &machine, &clock())
                .err(),
            Some(SecurityRefusal::UnknownAdmission { admission })
        );
        assert_eq!(
            machine
                .authorize_consumption(&clock(), claims.clone())
                .err(),
            Some(SecurityRefusal::UnknownAdmission { admission })
        );
    }
    assert_eq!(elsewhere.writes(), 0, "no refusal wrote anything");

    // A refused consumption lets nothing go: the token's record is there for the next check.
    let wrong = intent_for(&admit(&machine, 1, 1, kind, 200, "another"), None);
    let (open_claims, open_intent) = (open.claims(), intent_for(&open, None));
    let held = machine.issued_admissions();
    assert!(store.consume(open, wrong, &machine, &clock()).is_err());
    assert_eq!(machine.issued_admissions(), held);

    // A revocation refuses the tokens that are still open, and goes on refusing the spent ones.
    let (claims, intent) = (revoked.claims(), intent_for(&revoked, None));
    machine.revoke(context_id(1)).expect("a revocation");
    assert!(matches!(
        store.consume(revoked, intent.clone(), &machine, &clock()),
        Err(SecurityRefusal::Revoked { .. })
    ));
    for (claims, intent) in [(&claims, &intent), (&open_claims, &open_intent)] {
        assert!(matches!(
            elsewhere.consume(replica_of(claims), intent.clone(), &machine, &clock()),
            Err(SecurityRefusal::Revoked { .. })
        ));
    }
    let (claims, intent) = &spent[0];
    assert!(
        elsewhere
            .consume(replica_of(claims), intent.clone(), &machine, &clock())
            .is_err()
    );
    assert_eq!(elsewhere.writes(), 0);
}

#[test]
fn admission_binding_is_not_cloneable() {
    // The compilation that must fail is the doctest on `tenta_security`'s module documentation and
    // on `a_permission_is_linear`; what is checked here is that the derive it depends on stays
    // absent, so a future `#[derive(Clone)]` breaks a test rather than only a doc build.
    let text = code_only(&source("admission.rs"));
    let derive = text
        .lines()
        .zip(text.lines().skip(1))
        .find(|(_, next)| next.trim_start().starts_with("pub struct AdmissionBinding"))
        .map(|(derive, _)| derive.to_owned())
        .expect("the struct carries a derive line");
    assert!(
        !derive.contains("Clone") && !derive.contains("Copy"),
        "AdmissionBinding derives {derive}, which would make one authorisation cover two operations"
    );

    // And nothing takes it by shared reference: every contract moves it. Every module of the crate
    // is read, not a hand-kept list of three — a list is exactly what a new contract in a fourth
    // module would escape.
    let directory = format!("{}/src", env!("CARGO_MANIFEST_DIR"));
    let mut walked = 0_usize;
    for entry in std::fs::read_dir(&directory).expect("the source directory") {
        let path = entry.expect("a directory entry").path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("a file name")
            .to_owned();
        if name == "tests.rs" {
            continue;
        }
        walked += 1;
        let module_text = code_only(&source(&name));
        assert!(
            !module_text.contains("&AdmissionBinding"),
            "{name} takes an admission by shared reference"
        );
    }
    assert!(
        walked >= 12,
        "only {walked} modules were walked, which is fewer than this crate has"
    );
}

#[test]
fn token_payload_hash_binds_exact_operation_body() {
    let body = TestBody {
        version: 3,
        payload: "prefill",
        authorization: 11,
    };
    let operation = AuthorizedOperationKind::StepCommit;
    let bound = payload_hash(operation, &body).expect("a payload hash");

    // The authorization field is excluded: the same body with a different authorization hashes the
    // same.
    let reauthorized = TestBody {
        authorization: 12,
        ..TestBody {
            version: 3,
            payload: "prefill",
            authorization: 11,
        }
    };
    assert_eq!(
        bound,
        payload_hash(operation, &reauthorized).expect("a payload hash"),
        "the authorization field reached the hash"
    );

    // Every other field is included.
    let edited = TestBody {
        version: 4,
        payload: "prefill",
        authorization: 11,
    };
    assert_ne!(
        bound,
        payload_hash(operation, &edited).expect("a payload hash"),
        "a changed body produced the same hash"
    );

    // And the operation kind is inside the hash too, so a body admitted for one operation is not
    // admitted for another.
    assert_ne!(
        bound,
        payload_hash(AuthorizedOperationKind::Submit, &body).expect("a payload hash")
    );

    // A token is checked against the whole body, not against a hash a caller offers.
    let machine = authority(1, 1);
    let token = machine
        .admit(
            &clock(),
            AdmissionRequest {
                context: context_id(1),
                operation,
                subject: subject(1, 1, 7),
                attempt: attempt(5),
                idempotency_key: key("body"),
                payload_hash: bound.clone(),
                expires_at: EXPIRY,
            },
        )
        .expect("an admission");
    token
        .authorizes(operation, subject(1, 1, 7), &bound, attempt(5))
        .expect("the exact body is authorised");
    let refusal = token
        .authorizes(
            operation,
            subject(1, 1, 7),
            &payload_hash(operation, &edited).expect("a payload hash"),
            attempt(5),
        )
        .expect_err("another body is refused");
    assert_eq!(
        refusal,
        SecurityRefusal::AdmissionPayloadMismatch {
            admission: token.id().get()
        }
    );
    assert_eq!(body.authorization, 11, "the body is untouched by hashing");
}

// ---------------------------------------------------------------------------
// Live authorization
// ---------------------------------------------------------------------------

#[test]
fn revocation_mid_flight_stops_commit_and_outbox() {
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let intent = intent_for(&token, None);

    // The work started. Then the epoch moved.
    machine.revoke(context_id(1)).expect("a revocation");

    // The commit's re-check refuses, and so does the outbox's, despite a token that is in every
    // other way valid.
    for operation in [
        AuthorizedOperationKind::StepCommit,
        AuthorizedOperationKind::OutboxDispatch,
    ] {
        let refusal = machine
            .check(&clock(), context_id(1), operation)
            .expect_err("a revoked context is refused");
        assert!(
            matches!(refusal, SecurityRefusal::Revoked { .. }),
            "{operation} was refused with {refusal} rather than a revocation"
        );
    }

    // The in-flight result is not published: nothing is consumed, so the store holds no intent and
    // there is nothing for a later reader to take as an outcome.
    // And the consuming transaction itself refuses: the store cannot be handed a live check for
    // this token any more, so there is no way to spend it that skips the re-check.
    let refusal = machine
        .authorize_consumption(&clock(), token.claims())
        .expect_err("a revoked context authorises no consumption");
    assert!(
        matches!(refusal, SecurityRefusal::Revoked { .. }),
        "the consumption was refused with {refusal}"
    );

    let mut store = durable(AuthoritativeStore::StepCommitStore, "payload-body");
    let identity = admission_identity(&token);
    assert!(!store.was_consumed(&identity));
    assert!(store.intent(&identity).is_err());
    // The caller drops the token rather than presenting it; the store is untouched.
    drop((token, intent, &mut store));
    assert_eq!(store.writes(), 0);
}

#[test]
fn admission_before_revocation_is_in_flight_and_rechecked() {
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let revocation = machine.revoke(context_id(1)).expect("a revocation");
    assert_eq!(revocation, RevocationEpoch::new(2));

    // The token is not retroactively void: its position in the one order is before the revocation,
    // which is what "in-flight work drains" means.
    assert!(
        machine
            .linearized_before_revocation(token.id())
            .expect("a position")
    );
    let index = machine
        .revocation_index(context_id(1))
        .expect("an index")
        .expect("the context was revoked");
    assert!(token.linearization_index() < index);

    // And it is re-checked before the commit, where it is refused.
    let refusal = machine
        .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
        .expect_err("the re-check refuses");
    assert!(matches!(refusal, SecurityRefusal::Revoked { .. }));

    // An attempt linearising after the revocation never gets a token at all.
    let later = machine.admit(
        &clock(),
        admission_request(1, 1, AuthorizedOperationKind::StepCommit, 6, "later"),
    );
    assert!(matches!(later, Err(SecurityRefusal::Revoked { .. })));
}

#[test]
fn admission_and_revocation_linearize_per_context() {
    let machine = authority(1, 1);
    let outcomes: Mutex<Vec<(u64, Result<u64, SecurityRefusal>)>> = Mutex::new(Vec::new());

    // Before the race: one attempt that must be admitted. Without it the whole test could pass with
    // nothing ever admitted, which is how a regression that refuses everything would look.
    let early = machine
        .try_admit(
            &clock(),
            admission_request(1, 1, AuthorizedOperationKind::StepCommit, 1000, "body"),
        )
        .expect("an attempt");
    let early_index = early.index().get();
    early
        .into_outcome()
        .expect("an attempt before any revocation is admitted");

    let machine = &machine;
    let outcomes = &outcomes;
    std::thread::scope(|scope| {
        for worker in 0..8u64 {
            scope.spawn(move || {
                for round in 0..8u64 {
                    let raw_attempt = worker * 8 + round + 1;
                    let attempt = machine
                        .try_admit(
                            &clock(),
                            admission_request(
                                1,
                                1,
                                AuthorizedOperationKind::StepCommit,
                                raw_attempt,
                                "body",
                            ),
                        )
                        .expect("an attempt");
                    let index = attempt.index().get();
                    // Every attempt is recorded with its position, admitted or refused. A refusal
                    // has a place in the one order too, which is the half of the rule a refusal
                    // carrying no index cannot prove.
                    let outcome = attempt.into_outcome().map(|token| token.id().get());
                    outcomes.lock().expect("the results").push((index, outcome));
                }
            });
        }
        scope.spawn(|| {
            machine.revoke(context_id(1)).expect("a revocation");
        });
    });

    let index = machine
        .revocation_index(context_id(1))
        .expect("an index")
        .expect("the context was revoked")
        .get();
    assert!(early_index < index);
    let results = outcomes.lock().expect("the results").clone();
    assert_eq!(results.len(), 64);

    let mut seen_ids = Vec::new();
    let mut seen_indices = vec![early_index];
    let mut refused = 0_usize;
    for (at, outcome) in results {
        seen_indices.push(at);
        match outcome {
            Ok(id) => {
                assert!(
                    at < index,
                    "an admission at {at} was issued after the revocation at {index}"
                );
                seen_ids.push(id);
            }
            // Every refusal is the revocation's, and its position proves it: it linearised after
            // the revocation's entry, which is why it saw the new epoch.
            Err(refusal) => {
                assert!(
                    matches!(refusal, SecurityRefusal::Revoked { .. }),
                    "an attempt was refused with {refusal}"
                );
                assert!(
                    at > index,
                    "an attempt at {at} was refused although it linearised before the revocation \
                     at {index}"
                );
                refused += 1;
            }
        }
    }

    // After the race: one attempt that must be refused, so a regression that admits everything is
    // not green either.
    let late = machine
        .try_admit(
            &clock(),
            admission_request(1, 1, AuthorizedOperationKind::StepCommit, 2000, "body"),
        )
        .expect("an attempt");
    let late_index = late.index().get();
    assert!(late_index > index);
    assert!(matches!(
        late.into_outcome(),
        Err(SecurityRefusal::Revoked { .. })
    ));
    seen_indices.push(late_index);
    assert!(
        refused + seen_ids.len() == 64,
        "an attempt was neither admitted nor refused"
    );

    // One order: no index and no identity was handed out twice.
    seen_ids.sort_unstable();
    let count = seen_ids.len();
    seen_ids.dedup();
    assert_eq!(seen_ids.len(), count, "two admissions shared an identity");
    let positions = seen_indices.len();
    seen_indices.sort_unstable();
    seen_indices.dedup();
    assert_eq!(
        seen_indices.len(),
        positions,
        "two events shared a position"
    );
}

#[test]
fn stale_policy_cache_cannot_mint_admission() {
    // The behaviour: the published policy moved, and the context's held version is now a fact about
    // the past. It buys nothing.
    let machine = authority(1, 1);
    machine.publish_policy(context_id(1)).expect("a new policy");
    let refusal = machine
        .admit(
            &clock(),
            admission_request(1, 1, AuthorizedOperationKind::StepCommit, 5, "body"),
        )
        .expect_err("a stale policy mints nothing");
    assert!(
        matches!(refusal, SecurityRefusal::StalePolicy { .. }),
        "refused with {refusal}"
    );

    // The same for an epoch fetched earlier.
    let other = authority(2, 1);
    let held = other.published_epoch(context_id(2)).expect("an epoch");
    other.revoke(context_id(2)).expect("a revocation");
    assert_eq!(held, RevocationEpoch::new(1));
    let refusal = other
        .admit(
            &clock(),
            admission_request(2, 1, AuthorizedOperationKind::StepCommit, 5, "body"),
        )
        .expect_err("an epoch read earlier mints nothing");
    assert!(matches!(refusal, SecurityRefusal::Revoked { .. }));

    // The absence: there is no entry point that takes a policy version or an epoch, so a caller
    // cannot hand its cached view to the decision at all.
    let text = code_only(&source("authority.rs"));
    let request_fields = text
        .split("pub struct AdmissionRequest {")
        .nth(1)
        .and_then(|rest| rest.split('}').next())
        .expect("the request struct");
    assert!(
        !request_fields.contains("PolicyVersion") && !request_fields.contains("RevocationEpoch"),
        "AdmissionRequest carries a policy view: {request_fields}"
    );
}

#[test]
fn expired_credential_is_refused_before_every_protected_operation() {
    let machine = authority(1, 1);
    let past_expiry = ProvisionedClock::at(SecureTimestamp::from_seconds(EXPIRY.seconds()));

    for operation in AuthorizedOperationKind::ALL {
        let refusal = machine
            .check(&past_expiry, context_id(1), *operation)
            .expect_err("an expired credential authorises nothing");
        assert!(
            matches!(refusal, SecurityRefusal::CredentialExpired { .. }),
            "{operation} was refused with {refusal}"
        );

        let minted = machine.admit(&past_expiry, admission_request(1, 1, *operation, 5, "body"));
        assert!(
            matches!(minted, Err(SecurityRefusal::CredentialExpired { .. })),
            "{operation} minted a token under an expired credential"
        );
    }

    // A token may not outlive the credential either.
    let refusal = machine
        .admit(
            &clock(),
            AdmissionRequest {
                expires_at: FOREVER,
                ..admission_request(1, 1, AuthorizedOperationKind::StepCommit, 5, "body")
            },
        )
        .expect_err("a token outliving its credential is refused");
    assert!(matches!(
        refusal,
        SecurityRefusal::AdmissionOutlivesCredential { .. }
    ));
}

#[test]
fn missing_policy_or_secure_time_fails_closed() {
    // New work and recovery, with no reachable policy source.
    let machine = authority(1, 1);
    machine
        .set_policy_reachable(false)
        .expect("the source can be taken away");
    for operation in [
        AuthorizedOperationKind::StepCommit,
        AuthorizedOperationKind::Recovery,
    ] {
        assert_eq!(
            machine.check(&clock(), context_id(1), operation),
            Err(SecurityRefusal::NoPolicySource),
            "{operation} was decided without a policy source"
        );
        assert!(matches!(
            machine.admit(&clock(), admission_request(1, 1, operation, 5, "body")),
            Err(SecurityRefusal::NoPolicySource)
        ));
    }

    // New work and recovery, on a machine with no clock it may expire against.
    let machine = authority(2, 1);
    for operation in [
        AuthorizedOperationKind::StepCommit,
        AuthorizedOperationKind::Recovery,
    ] {
        assert_eq!(
            machine.check(&NoSecureClock, context_id(2), operation),
            Err(SecurityRefusal::NoSecureTime),
            "{operation} was decided without secure time"
        );
        assert!(matches!(
            machine.admit(
                &NoSecureClock,
                admission_request(2, 1, operation, 5, "body")
            ),
            Err(SecurityRefusal::NoSecureTime)
        ));
    }

    // An unknown context is also a refusal rather than a default.
    let machine = authority(3, 1);
    assert!(matches!(
        machine.check(&clock(), context_id(4), AuthorizedOperationKind::StepCommit),
        Err(SecurityRefusal::UnknownContext { .. })
    ));

    // And so is a scope the subject does not hold.
    let narrow = AuthorizationStateMachine::new().expect("secure installation entropy");
    narrow
        .open(SecurityContext::issued(
            context_id(5),
            tenant(1),
            SubjectId::new("narrow").expect("a subject"),
            ScopeSet::of(&[Scope::Inference]),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            EXPIRY,
        ))
        .expect("a fresh context");
    assert!(matches!(
        narrow.check(
            &clock(),
            context_id(5),
            AuthorizedOperationKind::HandoffPublish
        ),
        Err(SecurityRefusal::ScopeMissing { .. })
    ));
}

// ---------------------------------------------------------------------------
// The operation table and its stores
// ---------------------------------------------------------------------------

#[test]
fn operation_kind_store_table_covers_every_variant() {
    // Every kind the enum declares is in `ALL`, has a store and has scopes. The two matches have no
    // wildcard, so a kind added to the enum without an entry does not compile — but a kind added to
    // the enum and left out of `ALL` would compile and silently escape every test that walks it,
    // which is what this reads the source for.
    let text = code_only(&source("operation.rs"));
    let body = text
        .split("pub enum AuthorizedOperationKind {")
        .nth(1)
        .and_then(|rest| rest.split("\n}").next())
        .expect("the enum body");
    let declared: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|line| line.ends_with(',') && !line.starts_with("//"))
        .map(|line| line.trim_end_matches(',').trim())
        .collect();
    assert_eq!(
        declared.len(),
        AuthorizedOperationKind::ALL.len(),
        "the enum declares {declared:?} and ALL holds {} kinds",
        AuthorizedOperationKind::ALL.len()
    );
    let listed = text
        .split("impl AuthorizedOperationKind {")
        .nth(1)
        .and_then(|rest| rest.split("pub const ALL: &'static [Self] = &[").nth(1))
        .and_then(|rest| rest.split("];").next())
        .expect("the ALL list");
    for name in &declared {
        assert!(
            listed.contains(&format!("Self::{name},")),
            "{name} is a kind that `ALL` does not list"
        );
    }

    // Every kind resolves to a store on the list, and every store is claimed by at least one kind.
    let mut claimed = Vec::new();
    for kind in AuthorizedOperationKind::ALL {
        let store = kind.authoritative_store();
        assert!(
            AuthoritativeStore::ALL.contains(&store),
            "{kind} names a store that is not on the list"
        );
        claimed.push(store);
        assert!(
            !kind.required_scopes().is_empty(),
            "{kind} requires no scope at all"
        );
        assert_eq!(AuthorizedOperationKind::from_code(kind.code()), Some(*kind));
    }
    for store in AuthoritativeStore::ALL {
        assert!(
            claimed.contains(store),
            "{store} consumes no operation's token"
        );
    }
    assert_eq!(
        AuthorizedOperationKind::from_code(AuthorizedOperationKind::ALL.len() as u32),
        None,
        "a code past the list resolved to a kind"
    );

    // Replay safety is not a default: only the two operations that publish nothing are replay-safe.
    let replay_safe: Vec<_> = AuthorizedOperationKind::ALL
        .iter()
        .filter(|kind| kind.is_replay_safe())
        .collect();
    assert_eq!(
        replay_safe,
        vec![
            &AuthorizedOperationKind::Bind,
            &AuthorizedOperationKind::PrepareRebind
        ]
    );

    // A token offered to a store that does not own its operation is refused rather than consumed
    // there.
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let intent = intent_for(&token, None);
    let mut wrong = durable(AuthoritativeStore::OwnershipStore, "wrong-store");
    let refusal = wrong
        .consume(token, intent, &machine, &clock())
        .expect_err("the wrong ledger refuses");
    assert!(matches!(
        refusal,
        SecurityRefusal::WrongOperationStore { .. }
    ));
    assert_eq!(wrong.writes(), 0);
}

#[test]
fn consume_and_intent_are_atomic() {
    let machine = authority(1, 1);
    let path = journal_path("atomicity");
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let identity = admission_identity(&token);
    let intent = intent_for(&token, None);

    // Interrupted between the checks and the write, which is before the journal append.
    let mut store = journaled(AuthoritativeStore::StepCommitStore, &path).interrupting_after(0);
    let refusal = store
        .consume(token, intent.clone(), &machine, &clock())
        .expect_err("the write was interrupted");
    assert_eq!(refusal, SecurityRefusal::StoreInterrupted { after: 0 });

    // What a restart sees, read back from the file rather than from a copy of the live map:
    // neither half. Not a consumed token with no intent, and not an intent with an unconsumed
    // token.
    drop(store);
    let reopened = journaled(AuthoritativeStore::StepCommitStore, &path);
    assert!(!reopened.was_consumed(&identity));
    assert!(matches!(
        reopened.intent(&identity),
        Err(SecurityRefusal::UnknownAdmission { .. })
    ));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap_or_default(),
        "",
        "the interrupted transaction still wrote to the journal"
    );

    // Uninterrupted, both halves are there together — and the reopened store learned them from the
    // journal, because the store that wrote them is gone.
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        6,
        "body",
    );
    let identity = admission_identity(&token);
    let second = intent_for(&token, None);
    assert_ne!(second, intent, "the retry is a different attempt");
    let mut store = journaled(AuthoritativeStore::StepCommitStore, &path);
    store
        .consume(token, second.clone(), &machine, &clock())
        .expect("the write completes");
    drop(store);
    let reopened = journaled(AuthoritativeStore::StepCommitStore, &path);
    assert!(reopened.was_consumed(&identity));
    assert_eq!(reopened.intent(&identity).expect("the intent"), &second);
    assert!(
        std::fs::read_to_string(&path)
            .expect("the journal")
            .lines()
            .count()
            == 1,
        "one consumption is one record"
    );
    let _ignored = std::fs::remove_file(&path);
}

#[test]
fn journal_reads_back_exactly_what_it_wrote() {
    // The reopen above is only worth anything if a record survives the round trip unchanged, so
    // this walks the shapes: a request subject and a slot subject, an operation with and without a
    // backend attribution, and a handoff's immutable claims.
    let path = journal_path("round-trip");
    let mut journal = FileConsumptionJournal::at(&path);
    let slot_subject = AdmissionSubject::Slot {
        request: request(7),
        slot: RequestSlotId::new(3),
        generation: SlotGeneration::initial(),
        tenant: tenant(1),
        security_context: context_id(1),
    };
    let written = vec![
        ConsumptionRecord::new(
            1,
            OperationIntent::new(
                domain(),
                AuthorizedOperationKind::StepCommit,
                subject(1, 1, 7),
                attempt(5),
                key("body"),
                hash("body"),
                None,
                None,
            ),
        ),
        ConsumptionRecord::new(
            2,
            OperationIntent::new(
                domain(),
                AuthorizedOperationKind::Submit,
                slot_subject,
                attempt(6),
                key("other"),
                hash("other"),
                None,
                Some(BackendAttribution::new(
                    BackendOperationKind::Submit,
                    BackendIncarnationId::new(3).expect("an incarnation"),
                    11,
                )),
            ),
        ),
        ConsumptionRecord::new(
            3,
            OperationIntent::new(
                domain(),
                AuthorizedOperationKind::HandoffPublish,
                subject(1, 1, 7),
                attempt(7),
                key("handoff"),
                hash("handoff"),
                Some(hash("handoff-claims")),
                None,
            ),
        ),
    ];
    for record in &written {
        journal.append(record).expect("the record is written");
    }
    assert_eq!(journal.read().expect("the journal"), written);

    // A damaged record is a refusal, never a partially reconstructed intent.
    std::fs::write(
        &path,
        "v1 1 not-a-kind request:7:1:1
",
    )
    .expect("the journal is writable");
    assert!(matches!(
        journal.read(),
        Err(SecurityRefusal::JournalUnreadable { .. })
    ));
    let _ignored = std::fs::remove_file(&path);
}

#[test]
fn commit_token_does_not_authorize_transition() {
    let machine = authority(1, 1);

    // A commit's own token is not a transition's token. It is refused where a transition's token is
    // taken, before any value exists that claims otherwise.
    let commit = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "transition-one",
    );
    let refusal =
        TransitionAuthorization::of(hash("transition-one"), subject(1, 1, 7), attempt(5), commit)
            .expect_err("a commit token is not a transition token");
    assert_eq!(
        refusal,
        SecurityRefusal::AdmissionForAnotherOperation {
            expected: AuthorizedOperationKind::NumericalRepresentationTransition,
            found: AuthorizedOperationKind::StepCommit,
        }
    );

    // And a payload with two transitions and one token is refused: there is nothing for the
    // commit's token to cover the second with.
    let one = TransitionAuthorization::of(
        hash("transition-one"),
        subject(1, 1, 7),
        attempt(6),
        admit(
            &machine,
            1,
            1,
            AuthorizedOperationKind::NumericalRepresentationTransition,
            6,
            "transition-one",
        ),
    )
    .expect("a transition's own token");
    let refusal =
        AuthorizedMaintenance::of(&[hash("transition-one"), hash("transition-two")], vec![one])
            .expect_err("a transition without a token is refused");
    assert_eq!(
        refusal,
        SecurityRefusal::TransitionWithoutAdmission {
            transitions: 2,
            tokens: 1
        }
    );

    // Both transitions with their own tokens, and the payload is authorised.
    let mut authorizations = Vec::new();
    for (index, body) in ["transition-one", "transition-two"].into_iter().enumerate() {
        let raw_attempt = 10 + index as u64;
        authorizations.push(
            TransitionAuthorization::of(
                hash(body),
                subject(1, 1, 7),
                attempt(raw_attempt),
                admit(
                    &machine,
                    1,
                    1,
                    AuthorizedOperationKind::NumericalRepresentationTransition,
                    raw_attempt,
                    body,
                ),
            )
            .expect("a transition's own token"),
        );
    }
    let maintenance = AuthorizedMaintenance::of(
        &[hash("transition-one"), hash("transition-two")],
        authorizations,
    )
    .expect("every transition is authorised");
    assert_eq!(maintenance.len(), 2);
    assert_eq!(maintenance.into_admissions().len(), 2);
}

#[test]
fn import_and_handoff_require_two_distinct_tokens() {
    // They are different operations in different stores, so one token cannot be both.
    assert_ne!(
        AuthorizedOperationKind::StateImport.authoritative_store(),
        AuthorizedOperationKind::HandoffPublish.authoritative_store()
    );

    let machine = authority(1, 1);
    let import = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StateImport,
        5,
        "handoff",
    );

    // Offered as the handoff's authorisation, it is refused by clause.
    let refusal = import
        .authorizes(
            AuthorizedOperationKind::HandoffPublish,
            subject(1, 1, 7),
            &hash("handoff"),
            attempt(5),
        )
        .expect_err("an import token does not publish a handoff");
    assert_eq!(
        refusal,
        SecurityRefusal::AdmissionForAnotherOperation {
            expected: AuthorizedOperationKind::HandoffPublish,
            found: AuthorizedOperationKind::StateImport,
        }
    );

    // Offered to the ownership store, it is refused by ledger.
    let mut ownership = durable(AuthoritativeStore::OwnershipStore, "two-tokens-ownership");
    let intent = intent_for(&import, None);
    let refusal = ownership
        .consume(import, intent, &machine, &clock())
        .expect_err("the ownership store does not consume an import token");
    assert!(matches!(
        refusal,
        SecurityRefusal::WrongOperationStore { .. }
    ));

    // Two tokens, two stores, and the import's is spent before the publish is even minted.
    let import = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StateImport,
        6,
        "handoff",
    );
    let mut commits = durable(AuthoritativeStore::StepCommitStore, "two-tokens-commits");
    let intent = intent_for(&import, None);
    commits
        .consume(import, intent, &machine, &clock())
        .expect("the import is made");

    let publish = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::HandoffPublish,
        7,
        "handoff",
    );
    let intent = intent_for(&publish, None);
    let publish_id = admission_identity(&publish);
    ownership
        .consume(publish, intent, &machine, &clock())
        .expect("the publish is made");
    assert!(ownership.was_consumed(&publish_id));
    assert_eq!(commits.writes(), 1);
    assert_eq!(ownership.writes(), 1);

    // The claims are immutable across the handoff's two operations: a publish naming different
    // claims than the import already recorded for the same request is refused, and refused before
    // anything is written.
    let second_publish = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::HandoffPublish,
        8,
        "handoff",
    );
    let moved = intent_with_claims(&second_publish, None, hash("other-claims"));
    let refusal = ownership
        .consume(second_publish, moved, &machine, &clock())
        .expect_err("the claims of a handoff do not change under it");
    assert!(matches!(
        refusal,
        SecurityRefusal::HandoffClaimsMismatch { .. }
    ));
    assert_eq!(ownership.writes(), 1);

    // And a commit carrying claims it has no business naming is refused too: the clause is a
    // placement rule, not an optional field.
    let commit = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        9,
        "commit",
    );
    let misplaced = OperationIntent::new(
        commit.authority_domain_id().clone(),
        commit.operation(),
        commit.subject(),
        commit.attempt(),
        commit.idempotency_key().clone(),
        commit.payload_hash().clone(),
        Some(hash("handoff-claims")),
        None,
    );
    assert!(matches!(
        commits.consume(commit, misplaced, &machine, &clock()),
        Err(SecurityRefusal::HandoffClaimsMisplaced { .. })
    ));
}

#[test]
fn retry_rebuilds_original_attempt_key() {
    let machine = authority(1, 1);
    let token = admit(&machine, 1, 1, AuthorizedOperationKind::Submit, 5, "body");
    let identity = admission_identity(&token);
    let attribution = BackendAttribution::new(
        BackendOperationKind::Submit,
        BackendIncarnationId::new(3).expect("an incarnation"),
        11,
    );
    let intent = intent_for(&token, Some(attribution.clone()));

    let path = journal_path("retry");
    let mut store = journaled(AuthoritativeStore::SubmissionJournal, &path);
    store
        .consume(token, intent, &machine, &clock())
        .expect("the submit is made");

    // The retry reads the intent. What it happens to remember — here a plausible but different
    // incarnation and domain — does not reach the answer.
    let remembered = BackendAttribution::new(
        BackendOperationKind::Copy,
        BackendIncarnationId::new(4).expect("an incarnation"),
        12,
    );
    // The retry runs against a store reopened from the journal: what it reads was written down,
    // not inherited from the process that wrote it.
    drop(store);
    let store = journaled(AuthoritativeStore::SubmissionJournal, &path);
    let (rebuilt_attempt, rebuilt) = store.rebuild_attempt(&identity).expect("the original key");
    assert_eq!(rebuilt_attempt, attempt(5));
    assert_eq!(rebuilt.kind(), attribution.kind());
    assert_eq!(rebuilt.incarnation(), attribution.incarnation());
    assert_eq!(rebuilt.recovery_domain(), attribution.recovery_domain());
    assert_ne!(rebuilt.kind(), remembered.kind());

    // The full key an attempt is deduplicated by is the executor's, built from what the intent
    // holds rather than from what the retry believes.
    let rebuilt_key = OperationAttemptKey::new(
        rebuilt.kind(),
        rebuilt_attempt,
        store
            .intent(&identity)
            .expect("the intent")
            .idempotency_key()
            .clone(),
        rebuilt.incarnation(),
        AttemptRecoveryDomainId::new(rebuilt.recovery_domain()).expect("a domain"),
    );
    let original_key = OperationAttemptKey::new(
        attribution.kind(),
        attempt(5),
        key("body"),
        attribution.incarnation(),
        AttemptRecoveryDomainId::new(attribution.recovery_domain()).expect("a domain"),
    );
    assert_eq!(
        rebuilt_key.identity().expect("an identity"),
        original_key.identity().expect("an identity")
    );

    // An admission nobody consumed here has no key to rebuild.
    assert!(matches!(
        store.rebuild_attempt(&AdmissionIdentity::new(
            identity.domain().clone(),
            identity.admission() + 1_000,
        )),
        Err(SecurityRefusal::UnknownAdmission { .. })
    ));
    let _ignored = std::fs::remove_file(&path);
}

#[test]
fn unknown_or_expired_attempt_leads_to_ambiguous_without_publication() {
    let terminal = BackendAttemptStatus::Succeeded(hash("result"));
    let failed = BackendAttemptStatus::Failed(BackendError::new(BackendErrorKind::Fault, 7));

    // A terminal answer about this attempt publishes.
    for status in [&terminal, &failed] {
        assert_eq!(
            resolve_attempt(status, AttemptKeyMatch::Matches, InFlightStanding::Live),
            AttemptOutcome::Terminal
        );
    }

    // An unknown status never becomes an answer, however long anyone waits.
    for standing in [
        InFlightStanding::Live,
        InFlightStanding::LeaseExpired,
        InFlightStanding::DeadlinePassed,
    ] {
        let outcome = resolve_attempt(
            &BackendAttemptStatus::Unknown,
            AttemptKeyMatch::Matches,
            standing,
        );
        assert_eq!(outcome, AttemptOutcome::Ambiguous);
        assert!(!outcome.publishes());
        assert!(outcome.recovers_from_last_commit());
    }

    // A terminal answer about a different attempt is not this attempt's answer.
    let outcome = resolve_attempt(&terminal, AttemptKeyMatch::Differs, InFlightStanding::Live);
    assert_eq!(outcome, AttemptOutcome::Ambiguous);
    assert!(!outcome.publishes());

    // An in-flight status holds the decision only while its lease and its deadline hold.
    let lease = in_flight_lease();
    let held = BackendAttemptStatus::InFlight(lease);
    assert_eq!(
        resolve_attempt(&held, AttemptKeyMatch::Matches, InFlightStanding::Live),
        AttemptOutcome::Undecided
    );
    assert!(
        !resolve_attempt(&held, AttemptKeyMatch::Matches, InFlightStanding::Live).publishes(),
        "an undecided attempt published a result"
    );
    for standing in [
        InFlightStanding::LeaseExpired,
        InFlightStanding::DeadlinePassed,
    ] {
        let outcome = resolve_attempt(&held, AttemptKeyMatch::Matches, standing);
        assert_eq!(outcome, AttemptOutcome::Ambiguous);
        assert!(!outcome.publishes());
        assert!(outcome.recovers_from_last_commit());
    }

    // And the status the provider itself calls ambiguous stays ambiguous.
    assert_eq!(
        resolve_attempt(
            &BackendAttemptStatus::Ambiguous,
            AttemptKeyMatch::Matches,
            InFlightStanding::Live
        ),
        AttemptOutcome::Ambiguous
    );
}

/// A durable domain with one position, so an in-flight lease can be built the way a provider builds
/// one: from an immutable start record, in a domain that attested the time.
#[derive(Debug)]
struct TestDomain {
    domain: AttemptRecoveryDomainId,
}

impl RecoveryDomainStore for TestDomain {
    fn domain(&self) -> AttemptRecoveryDomainId {
        self.domain
    }

    fn position(&self) -> ExecutorResult<RecoveryDomainPosition> {
        let certificate = RecoveryDomainCertificate::issue(
            self,
            RecoveryDomainSequence::initial(),
            hash("attestation"),
        );
        RecoveryDomainPosition::observed(
            RecoveryDomainSequence::initial(),
            DomainTimestamp::attested(&certificate, 0),
            certificate,
        )
    }

    fn recoverable_incarnations(&self) -> ExecutorResult<Vec<BackendIncarnationId>> {
        Ok(Vec::new())
    }

    fn put_start_record(
        &self,
        record: &AttemptStartRecord,
    ) -> ExecutorResult<tenta_core_types::ContentAddress<AttemptStartRecord>> {
        record.content_address()
    }

    fn start_record(
        &self,
        _key: &OperationAttemptKey,
    ) -> ExecutorResult<
        Option<(
            tenta_core_types::ContentAddress<AttemptStartRecord>,
            AttemptStartRecord,
        )>,
    > {
        Ok(None)
    }

    fn publish_outcome(
        &self,
        _key: &OperationAttemptKey,
        _resolution: AttemptResolution,
    ) -> ExecutorResult<()> {
        Ok(())
    }

    fn outcome(&self, _key: &OperationAttemptKey) -> ExecutorResult<Option<AttemptResolution>> {
        Ok(None)
    }
}

fn in_flight_lease() -> AttemptInFlightLease {
    let domain = TestDomain {
        domain: AttemptRecoveryDomainId::new(11).expect("a domain"),
    };
    let incarnation = BackendIncarnationId::new(3).expect("an incarnation");
    let position = domain.position().expect("a position");
    let record = AttemptStartRecord::open(
        OperationAttemptKey::new(
            BackendOperationKind::Submit,
            attempt(5),
            key("body"),
            incarnation,
            domain.domain(),
        ),
        position.sequence(),
        position.observed_at(),
        Duration::from_secs(30),
        hash("operation-body"),
    )
    .expect("a start record");
    AttemptInFlightLease::from_start_record(
        &record,
        incarnation,
        Duration::from_secs(10),
        AttemptTakeoverSemantics::AmbiguousOnProviderTakeover,
    )
    .expect("a lease derived from the record")
}

// ---------------------------------------------------------------------------
// Isolation
// ---------------------------------------------------------------------------

#[test]
fn single_security_context_never_batches_two_contexts() {
    let single = ExecutionIsolationCapabilities::single_context();
    let first = context(1, 1);
    let second = context(2, 1);
    let refusal = admit_isolation(&single, &[&first, &second], CrossTenantBatching::Absent)
        .expect_err("two contexts are never batched");
    assert!(matches!(
        refusal,
        SecurityRefusal::IsolationWouldMixContexts { .. }
    ));

    // Not even with cross-tenant batching declared, and not even for the same tenant: the answer to
    // the scheduler is a refusal, so the batches are split rather than run with a warning.
    assert!(admit_isolation(&single, &[&first, &second], CrossTenantBatching::Declared).is_err());

    // One context, any number of times, is one context.
    admit_isolation(
        &single,
        &[&first, &first, &first],
        CrossTenantBatching::Absent,
    )
    .expect("one context batches with itself");
}

#[test]
fn per_slot_isolation_requires_declared_capability() {
    let first = context(1, 1);
    let same_tenant = context(2, 1);
    let other_tenant = context(3, 2);
    let per_slot = ExecutionIsolationCapabilities::per_slot();

    // Two contexts of one tenant share an execution under per-slot isolation.
    admit_isolation(
        &per_slot,
        &[&first, &same_tenant],
        CrossTenantBatching::Absent,
    )
    .expect("one tenant's contexts batch");

    // Two tenants do not, without the capability and the policy that admit it.
    let refusal = admit_isolation(
        &per_slot,
        &[&first, &other_tenant],
        CrossTenantBatching::Absent,
    )
    .expect_err("cross-tenant batching is not a default");
    assert_eq!(refusal, SecurityRefusal::CrossTenantBatchingNotDeclared);

    // The policy alone is not enough: the adapter has to have declared the capability.
    assert_eq!(
        admit_isolation(
            &per_slot,
            &[&first, &other_tenant],
            CrossTenantBatching::Declared
        )
        .expect_err("a policy cannot conjure a capability"),
        SecurityRefusal::CrossTenantBatchingNotDeclared
    );

    // And the capability alone is not enough either.
    let declared = ExecutionIsolationCapabilities {
        cross_tenant_batching: true,
        ..per_slot
    };
    assert_eq!(
        admit_isolation(
            &declared,
            &[&first, &other_tenant],
            CrossTenantBatching::Absent
        )
        .expect_err("a capability is not a policy"),
        SecurityRefusal::CrossTenantBatchingNotDeclared
    );

    // With both, they batch.
    admit_isolation(
        &declared,
        &[&first, &other_tenant],
        CrossTenantBatching::Declared,
    )
    .expect("a declared capability and an explicit policy admit it");

    // `PerSlot` is four guarantees, not a label. An adapter that named the mode without making one
    // of them does not get per-slot batching at all.
    let unproven = ExecutionIsolationCapabilities {
        zeroization: tenta_device::isolation::ZeroizationCapabilities::none(),
        cross_tenant_batching: true,
        ..per_slot
    };
    let refusal = admit_isolation(
        &unproven,
        &[&first, &same_tenant],
        CrossTenantBatching::Declared,
    )
    .expect_err("an unproven zeroization is not per-slot isolation");
    assert!(matches!(
        refusal,
        SecurityRefusal::IsolationGuaranteeMissing { .. }
    ));

    // The declaration is a named value, not a boolean a call site could pass by accident.
    let text = code_only(&source("isolation.rs"));
    assert!(
        !text.contains("cross_tenant: bool"),
        "cross-tenant batching is a boolean somewhere"
    );

    // And the mode itself is the device's, not a second copy.
    assert!(
        !text.contains("pub enum ExecutionIsolationMode"),
        "this crate defines a second isolation mode"
    );
}

#[test]
fn managed_bindings_represent_exactly_one_request_and_admission() {
    let machine = authority(1, 1);
    let held = context(1, 1);

    // The matching triple is accepted.
    let token = admit(&machine, 1, 1, AuthorizedOperationKind::Submit, 5, "body");
    let bindings = ManagedExecutionBindings::of(request(7), held.clone(), token)
        .expect("one request, one token, one context");
    assert_eq!(bindings.request(), request(7));
    assert_eq!(bindings.tenant(), tenant(1));
    assert_eq!(bindings.security_context(), context_id(1));
    // Performing the operation takes the token out, and the bindings go with it: there is no second
    // operation left to authorise.
    let taken = bindings.into_admission();
    assert_eq!(taken.operation(), AuthorizedOperationKind::Submit);

    // A second request is refused.
    let token = admit(&machine, 1, 1, AuthorizedOperationKind::Submit, 6, "body");
    assert_eq!(
        ManagedExecutionBindings::of(request(8), held.clone(), token)
            .expect_err("a second request is refused")
            .to_string(),
        SecurityRefusal::ManagedBindingsAreNotSingular { subject: "request" }.to_string()
    );

    // A second context is refused.
    let other = authority(2, 1);
    let token = admit(&other, 2, 1, AuthorizedOperationKind::Submit, 7, "body");
    assert_eq!(
        ManagedExecutionBindings::of(request(7), held.clone(), token)
            .expect_err("a second context is refused")
            .to_string(),
        SecurityRefusal::ManagedBindingsAreNotSingular {
            subject: "security context"
        }
        .to_string()
    );

    // A context whose tenant is not the token's is refused too — a complete context is one whose
    // every field the token was issued against.
    let foreign = SecurityContext::issued(
        context_id(1),
        tenant(9),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    );
    let token = admit(&machine, 1, 1, AuthorizedOperationKind::Submit, 8, "body");
    assert_eq!(
        ManagedExecutionBindings::of(request(7), foreign, token)
            .expect_err("a mismatched tenant is refused")
            .to_string(),
        SecurityRefusal::ManagedBindingsAreNotSingular { subject: "tenant" }.to_string()
    );

    // And there is no method that adds a second of anything.
    let text = code_only(&source("isolation.rs"));
    let bindings_impl = text
        .split("impl ManagedExecutionBindings {")
        .nth(1)
        .and_then(|rest| rest.split("\n}").next())
        .expect("the impl block");
    assert_eq!(
        bindings_impl.matches("AdmissionBinding").count(),
        2,
        "an admission appears somewhere other than the constructor and the take-out"
    );

    // A slot subject names its generation, so a token survives no hand-over of the same slot.
    let slot = AdmissionSubject::Slot {
        request: request(7),
        slot: RequestSlotId::new(3),
        generation: SlotGeneration::initial(),
        tenant: tenant(1),
        security_context: context_id(1),
    };
    assert_eq!(
        slot.slot(),
        Some((RequestSlotId::new(3), SlotGeneration::initial()))
    );
    assert_eq!(subject(1, 1, 7).slot(), None);
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

#[test]
fn memory_is_zeroized_before_reassignment_to_other_tenant() {
    const PATTERN: &[u8] = b"TENANT-ONE-SECRET-MATERIAL";
    let first = tenant(1);
    let second = tenant(2);

    let mut pool = TenantBufferPool::new(2, 64);
    pool.assign(0, first).expect("a free buffer");
    pool.write(0, first, 8, PATTERN).expect("the tenant writes");
    let written = pool.contents(0, first).expect("its own buffer").to_vec();
    assert!(
        written
            .windows(PATTERN.len())
            .any(|window| window == PATTERN),
        "the control pattern was never written"
    );

    // A buffer somebody is still holding is not handed on at all.
    let refusal = pool
        .reassign(0, second)
        .expect_err("an unreleased buffer is not reassigned");
    assert_eq!(
        refusal,
        SecurityRefusal::NotZeroizedBeforeReassignment { buffer: 0 }
    );

    pool.release(0, first).expect("the tenant gives it back");
    pool.reassign(0, second).expect("the buffer changes hands");

    // The second tenant reads the memory itself. Not a flag: the bytes.
    let seen = pool.contents(0, second).expect("its buffer");
    assert_eq!(seen.len(), 64);
    assert!(
        !seen.windows(PATTERN.len()).any(|window| window == PATTERN),
        "the second tenant read the first tenant's pattern"
    );
    assert!(
        seen.iter().all(|byte| *byte == 0),
        "the buffer was handed on holding {seen:?}"
    );

    // And the first tenant cannot read it any more.
    assert!(matches!(
        pool.contents(0, first),
        Err(SecurityRefusal::NotOwned { .. })
    ));
}

#[test]
fn tenant_cache_namespaces_are_separated() {
    let first = tenant(1);
    let second = tenant(2);
    let mut cache: TenantNamespace<u64> = TenantNamespace::new();
    cache.insert(first, "prompt-prefix", 42);

    // Its own entry.
    assert_eq!(cache.get(first, "prompt-prefix"), Some(&42));

    // Another tenant asks for the same key and for one that exists nowhere, and gets the same
    // answer for both — so the answer does not say what the other tenant is holding. The two are
    // equal because the lookup never leaves the asking tenant's namespace: there is no argument
    // that could send it into another one.
    let present = cache.get(second, "prompt-prefix");
    let absent = cache.get(second, "nothing-is-here");
    assert_eq!(present, absent);
    assert_eq!(present, None);

    // Two tenants using one key do not collide.
    cache.insert(second, "prompt-prefix", 7);
    assert_eq!(cache.get(second, "prompt-prefix"), Some(&7));
    assert_eq!(cache.get(first, "prompt-prefix"), Some(&42));
    assert_eq!(cache.len(), 2);

    // The absence that makes it structural: the lookup takes no holder, so no call site can ask
    // about somebody else's namespace at all, and the key it builds is the asking tenant's.
    let text = code_only(&source("memory.rs"));
    let signature = text
        .split("pub fn get(")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .expect("the getter's parameters");
    assert!(
        !signature.contains("holder"),
        "the lookup takes a holder: {signature}"
    );
    let getter = text
        .split("pub fn get(")
        .nth(1)
        .and_then(|rest| rest.split("\n    }").next())
        .expect("the getter");
    assert!(
        getter.contains("asking.get()"),
        "the lookup does not resolve the namespace from the asking tenant: {getter}"
    );
}

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

#[test]
fn pickle_checkpoint_is_refused_before_any_parsing() {
    for format in [
        CheckpointFormat::PyTorchPickle,
        CheckpointFormat::PyTorchZip,
    ] {
        assert!(format.deserialization_executes_code());
        assert_eq!(
            format.admit_for_deserialization(),
            Err(SecurityRefusal::ExecutableDeserializationRefused { format })
        );
    }
    for format in [CheckpointFormat::Safetensors, CheckpointFormat::Gguf] {
        assert!(!format.deserialization_executes_code());
        format
            .admit_for_deserialization()
            .expect("a format that carries no code");
    }

    // The refusal takes the format, not the bytes, so nothing of the file is read to reach it — and
    // there is no argument that turns it off.
    let text = code_only(&source("checkpoint.rs"));
    let gate = text
        .split("pub fn admit_for_deserialization(")
        .nth(1)
        .and_then(|rest| rest.split("\n    }").next())
        .expect("the gate");
    let signature = gate.split(')').next().expect("the parameters");
    assert_eq!(
        signature.trim(),
        "self",
        "the gate takes {signature}, which is more than the format"
    );
    for escape in ["trusted", "force", "allow_unsafe", "override", "bytes"] {
        assert!(
            !gate.contains(escape),
            "the gate mentions `{escape}`, which reads as a way past it"
        );
    }

    // The only legal route is conversion, and the converter's output is held to an allowlist.
    let allowlist = ConversionAllowlist::of(&["torch.FloatTensor", "collections.OrderedDict"]);
    allowlist
        .admit("torch.FloatTensor")
        .expect("a named data type");
    assert_eq!(
        allowlist.admit("posix.system"),
        Err(SecurityRefusal::ConvertedTypeNotOnAllowlist {
            name: "posix.system".to_owned()
        })
    );
    assert!(ConversionAllowlist::default().is_empty());
    assert!(
        ConversionAllowlist::default()
            .admit("torch.FloatTensor")
            .is_err(),
        "an empty allowlist admitted a type"
    );
}

// ---------------------------------------------------------------------------
// Audit
// ---------------------------------------------------------------------------

struct ReentrantResourceAudit<'a> {
    authority: &'a AuthorizationStateMachine,
    seen: Option<AuditRecord>,
    published_policy: Option<PolicyVersion>,
    revoked_epoch: Option<RevocationEpoch>,
}

impl AuditSink for ReentrantResourceAudit<'_> {
    fn write(&mut self, record: AuditRecord) {
        self.published_policy = self.authority.published_policy(record.context()).ok();
        self.revoked_epoch = self.authority.revoke(record.context()).ok();
        self.seen = Some(record);
    }
}

#[test]
fn resource_check_audits_live_allow_and_resource_refusals() {
    let machine = authority(1, 1);
    let mut audit = RecordingAudit::new();
    let decision = machine
        .check_resource(
            &clock(),
            context_id(1),
            tenant(1),
            ResourceClass::ModelHotLoad,
            &mut audit,
        )
        .expect("the owned resource is allowed");
    assert_eq!(decision.class(), ResourceClass::ModelHotLoad);
    assert_eq!(decision.policy_version(), PolicyVersion::new(1));
    assert_eq!(decision.revocation_epoch(), RevocationEpoch::new(1));
    assert_eq!(audit.records().len(), 1);
    assert_eq!(
        audit.records()[0].action(),
        AuditAction::Resource(ResourceClass::ModelHotLoad)
    );
    assert!(audit.records()[0].was_allowed());

    let narrow = AuthorizationStateMachine::new().expect("secure installation entropy");
    narrow
        .open(SecurityContext::issued(
            context_id(2),
            tenant(2),
            SubjectId::new("narrow").expect("a subject"),
            ScopeSet::of(&[Scope::Inference]),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            EXPIRY,
        ))
        .expect("a narrow context");
    let mut audit = RecordingAudit::new();
    let refusal = narrow
        .check_resource(
            &clock(),
            context_id(2),
            tenant(2),
            ResourceClass::ModelHotLoad,
            &mut audit,
        )
        .expect_err("a missing resource scope is refused");
    assert!(matches!(
        refusal,
        SecurityRefusal::ScopeMissingForResource {
            class: ResourceClass::ModelHotLoad,
            ..
        }
    ));
    assert!(!audit.records()[0].was_allowed());
    assert_eq!(
        audit.records()[0].action(),
        AuditAction::Resource(ResourceClass::ModelHotLoad)
    );

    let mut audit = RecordingAudit::new();
    let refusal = machine
        .check_resource(
            &clock(),
            context_id(1),
            tenant(2),
            ResourceClass::ModelHotLoad,
            &mut audit,
        )
        .expect_err("a foreign resource owner is refused");
    assert_eq!(
        refusal,
        SecurityRefusal::NotOwned {
            resource: "model hot-load"
        }
    );
    assert!(!audit.records()[0].was_allowed());
}

#[test]
fn resource_check_preserves_live_refusal_precedence_and_audit_snapshot() {
    let expired = AuthorizationStateMachine::new().expect("secure installation entropy");
    expired.open(context(3, 3)).expect("an expiring context");
    let mut audit = RecordingAudit::new();
    let refusal = expired
        .check_resource(
            &ProvisionedClock::at(EXPIRY),
            context_id(3),
            tenant(3),
            ResourceClass::Model,
            &mut audit,
        )
        .expect_err("an expired credential is refused");
    assert!(matches!(refusal, SecurityRefusal::CredentialExpired { .. }));
    assert_eq!(audit.records()[0].policy_version(), PolicyVersion::new(1));
    assert_eq!(
        audit.records()[0].revocation_epoch(),
        RevocationEpoch::new(1)
    );

    let revoked = authority(4, 4);
    revoked.revoke(context_id(4)).expect("a revocation");
    let mut audit = RecordingAudit::new();
    assert!(matches!(
        revoked
            .check_resource(
                &clock(),
                context_id(4),
                tenant(4),
                ResourceClass::Model,
                &mut audit,
            )
            .expect_err("a revoked context is refused"),
        SecurityRefusal::Revoked { .. }
    ));
    assert_eq!(
        audit.records()[0].revocation_epoch(),
        RevocationEpoch::new(2)
    );

    let stale = authority(5, 5);
    stale.publish_policy(context_id(5)).expect("a new policy");
    let mut audit = RecordingAudit::new();
    assert!(matches!(
        stale
            .check_resource(
                &clock(),
                context_id(5),
                tenant(5),
                ResourceClass::Model,
                &mut audit,
            )
            .expect_err("a stale context is refused"),
        SecurityRefusal::StalePolicy { .. }
    ));
    assert_eq!(audit.records()[0].policy_version(), PolicyVersion::new(2));

    let known = authority(6, 6);
    let mut audit = RecordingAudit::new();
    assert_eq!(
        known
            .check_resource(
                &NoSecureClock,
                context_id(6),
                tenant(6),
                ResourceClass::Model,
                &mut audit,
            )
            .expect_err("known context without secure time"),
        SecurityRefusal::NoSecureTime
    );
    assert_eq!(audit.records().len(), 1);
    assert_eq!(
        audit.records()[0].action(),
        AuditAction::Resource(ResourceClass::Model)
    );
    assert_eq!(audit.records()[0].tenant(), tenant(6));
    assert_eq!(audit.records()[0].subject().as_str(), "subject");
    assert_eq!(audit.records()[0].policy_version(), PolicyVersion::new(1));
    assert_eq!(
        audit.records()[0].revocation_epoch(),
        RevocationEpoch::new(1)
    );

    let unknown = authority(7, 7);
    let mut audit = RecordingAudit::new();
    assert!(matches!(
        unknown
            .check_resource(
                &clock(),
                context_id(99),
                tenant(7),
                ResourceClass::Model,
                &mut audit,
            )
            .expect_err("unknown context"),
        SecurityRefusal::UnknownContext { .. }
    ));
    assert!(audit.records().is_empty());

    assert_eq!(
        unknown
            .check_resource(
                &NoSecureClock,
                context_id(100),
                tenant(7),
                ResourceClass::Model,
                &mut audit,
            )
            .expect_err("unknown context without secure time"),
        SecurityRefusal::NoSecureTime
    );
    assert!(audit.records().is_empty());

    unknown
        .set_policy_reachable(false)
        .expect("the policy source can become unreachable");
    assert_eq!(
        unknown
            .check_resource(
                &clock(),
                context_id(7),
                tenant(7),
                ResourceClass::Model,
                &mut audit,
            )
            .expect_err("unreachable policy source"),
        SecurityRefusal::NoPolicySource
    );
    assert!(audit.records().is_empty());
}

#[test]
fn resource_check_builds_snapshot_before_reentrant_audit_sink() {
    let machine = authority(8, 8);
    let mut audit = ReentrantResourceAudit {
        authority: &machine,
        seen: None,
        published_policy: None,
        revoked_epoch: None,
    };
    let decision = machine
        .check_resource(
            &clock(),
            context_id(8),
            tenant(8),
            ResourceClass::Model,
            &mut audit,
        )
        .expect("the decision completes before the sink re-enters");
    assert_eq!(decision.policy_version(), PolicyVersion::new(1));
    assert_eq!(decision.revocation_epoch(), RevocationEpoch::new(1));
    assert_eq!(audit.published_policy, Some(PolicyVersion::new(1)));
    assert_eq!(audit.revoked_epoch, Some(RevocationEpoch::new(2)));
    let record = audit.seen.expect("the sink received a record");
    assert_eq!(record.policy_version(), PolicyVersion::new(1));
    assert_eq!(record.revocation_epoch(), RevocationEpoch::new(1));
    assert_eq!(record.action(), AuditAction::Resource(ResourceClass::Model));
}

#[test]
fn audit_records_contain_no_secrets() {
    /// The subject's name. An identity, and one the record must carry.
    const CREDENTIAL_SUBJECT: &str = "operator-seventeen";
    /// The bearer material. Never in a record.
    const CREDENTIAL: &str = "credential-bearer-abc123";
    const REQUEST_BODY: &str = "the user asked something private";

    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine
        .open(SecurityContext::issued(
            context_id(1),
            tenant(1),
            SubjectId::new(CREDENTIAL_SUBJECT).expect("a subject"),
            ScopeSet::of(&[Scope::Inference]),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            EXPIRY,
        ))
        .expect("a fresh context");

    let mut sink = RecordingAudit::new();

    // An allow.
    let decision = machine
        .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
        .expect("the operation is admitted");
    machine.record(
        &mut sink,
        machine
            .audit_allow(context_id(1), decision)
            .expect("an allow record"),
    );

    // A token exists and is spent, and nothing about it reaches the record.
    let token = machine
        .admit(
            &clock(),
            AdmissionRequest {
                context: context_id(1),
                operation: AuthorizedOperationKind::StepCommit,
                subject: subject(1, 1, 7),
                attempt: attempt(5),
                idempotency_key: key(REQUEST_BODY),
                payload_hash: hash(REQUEST_BODY),
                expires_at: EXPIRY,
            },
        )
        .expect("an admission");
    let token_text = token.to_string();
    drop(token);

    // A deny, in the refusal's own words.
    let refusal = machine
        .check(
            &clock(),
            context_id(1),
            AuthorizedOperationKind::HandoffPublish,
        )
        .expect_err("the scope is missing");
    machine.record(
        &mut sink,
        machine
            .audit_denial(
                context_id(1),
                AuthorizedOperationKind::HandoffPublish,
                &refusal,
            )
            .expect("a deny record"),
    );

    assert_eq!(sink.records().len(), 2);
    assert!(sink.records()[0].was_allowed());
    assert!(!sink.records()[1].was_allowed());
    assert_eq!(
        sink.records()[0].action(),
        AuditAction::Operation(AuthorizedOperationKind::StepCommit)
    );
    assert_eq!(
        sink.records()[1].action(),
        AuditAction::Operation(AuthorizedOperationKind::HandoffPublish)
    );
    // Both name the subject the decision was about, and both carry the policy version and the epoch
    // that were published — read from the machine, not handed in by the caller.
    let published = machine
        .published_policy(context_id(1))
        .expect("the published policy");
    let epoch = machine.published_epoch(context_id(1)).expect("the epoch");
    for record in sink.records() {
        assert_eq!(record.subject().as_str(), CREDENTIAL_SUBJECT);
        assert_eq!(record.policy_version(), published);
        assert_eq!(record.revocation_epoch(), epoch);
    }
    // The deny carries a reason.
    assert!(sink.records()[1].reason().is_some());

    // And the deny's version is the one *in force*, not the one the refused context still holds.
    // A publication moves the audited version even though the context's own has not moved.
    machine.publish_policy(context_id(1)).expect("a new policy");
    let refusal = machine
        .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
        .expect_err("the context now holds a stale policy");
    let stale = machine
        .audit_denial(context_id(1), AuthorizedOperationKind::StepCommit, &refusal)
        .expect("a deny record");
    let published = machine
        .published_policy(context_id(1))
        .expect("the published policy");
    assert_eq!(stale.policy_version(), published);
    assert_ne!(stale.policy_version(), PolicyVersion::new(1));
    assert_eq!(stale.subject().as_str(), CREDENTIAL_SUBJECT);
    machine.record(&mut sink, stale);

    // Nothing in any record is a secret, a credential or a request body. The subject is named — it
    // is an identity, and chapter 33 requires it — so what is searched for is the credential
    // material, which is a different string from the subject's name.
    for record in sink.records() {
        let text = record.text();
        assert!(text.contains(CREDENTIAL_SUBJECT));
        for secret in [CREDENTIAL, REQUEST_BODY, token_text.as_str()] {
            assert!(
                !text.contains(secret),
                "an audit record carries `{secret}`: {text}"
            );
        }
        assert!(
            !text.contains("admission "),
            "a record names a token: {text}"
        );
    }

    // The absence, so a future field cannot reintroduce one: the record's fields are identities,
    // versions and an outcome.
    let source_text = code_only(&source("audit.rs"));
    let fields = source_text
        .split("pub struct AuditRecord {")
        .nth(1)
        .and_then(|rest| rest.split("\n}").next())
        .expect("the record's fields");
    for forbidden in ["token", "credential", "secret", "payload", "body", "prompt"] {
        assert!(
            !fields.to_lowercase().contains(forbidden),
            "AuditRecord has a field mentioning `{forbidden}`: {fields}"
        );
    }
    assert!(
        !fields.contains("AdmissionBinding"),
        "AuditRecord holds a token: {fields}"
    );
    assert!(
        fields.contains("subject: SubjectId"),
        "AuditRecord does not name the subject: {fields}"
    );
}

// ---------------------------------------------------------------------------
// Ownership, which every resolution goes through
// ---------------------------------------------------------------------------

#[test]
fn resource_resolution_checks_ownership_and_scope() {
    let held = context(1, 1);
    held.owns(tenant(1), "model").expect("its own model");
    assert_eq!(
        held.owns(tenant(2), "model"),
        Err(SecurityRefusal::NotOwned { resource: "model" })
    );
    // A resource class this build does not know has no scope, so the resolution refuses instead of
    // falling back on an ownership-only check.
    assert_eq!(
        held.owns(tenant(1), "whatever"),
        Err(SecurityRefusal::NotOwned {
            resource: "whatever"
        })
    );

    // Both halves, for every class: the scope is required before the tenant is compared, and the
    // tenant is compared even when the scope is held.
    for class in ResourceClass::ALL {
        held.resolve(tenant(1), *class).unwrap_or_else(|error| {
            panic!("a context with every scope resolves a {class}: {error}")
        });
        assert!(
            matches!(
                held.resolve(tenant(2), *class),
                Err(SecurityRefusal::NotOwned { .. })
            ),
            "another tenant's {class} was resolved"
        );
        let without = SecurityContext::issued(
            context_id(4),
            tenant(1),
            SubjectId::new("narrow").expect("a subject"),
            ScopeSet::of(
                &Scope::ALL
                    .iter()
                    .copied()
                    .filter(|scope| *scope != class.required_scope())
                    .collect::<Vec<_>>(),
            ),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            EXPIRY,
        );
        assert!(
            matches!(
                without.resolve(tenant(1), *class),
                Err(SecurityRefusal::ScopeMissingForResource { .. })
            ),
            "a {class} was resolved without the {} scope",
            class.required_scope()
        );
    }

    // The scopes chapter 33 names, each required by something.
    let narrow = SecurityContext::issued(
        context_id(2),
        tenant(1),
        SubjectId::new("narrow").expect("a subject"),
        ScopeSet::of(&[Scope::Inference]),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    );
    narrow
        .admits(AuthorizedOperationKind::StepCommit)
        .expect("inference alone commits");
    assert!(matches!(
        narrow.admits(AuthorizedOperationKind::Submit),
        Err(SecurityRefusal::ScopeMissing { .. })
    ));
    assert!(matches!(
        narrow.admits(AuthorizedOperationKind::StateImport),
        Err(SecurityRefusal::ScopeMissing { .. })
    ));

    // And "each required by something" as an assertion rather than as a comment: every scope on the
    // list is required either by an operation kind or by a class of resource. A scope nothing
    // requires is a permission nothing checks.
    for scope in Scope::ALL {
        let by_operation = AuthorizedOperationKind::ALL
            .iter()
            .any(|kind| kind.required_scopes().contains(scope));
        let by_resource = ResourceClass::ALL
            .iter()
            .any(|class| class.required_scope() == *scope);
        assert!(
            by_operation || by_resource,
            "{scope} is required by no operation and by no resource class"
        );
    }

    // Every scope on the list is nameable and distinct.
    let mut names: Vec<&str> = Scope::ALL.iter().map(|scope| scope.as_str()).collect();
    let count = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), count, "two scopes share a name");
    assert!(ScopeSet::all().iter().count() == count);
    // The same for the classes, and each class names exactly one scope.
    let mut class_names: Vec<&str> = ResourceClass::ALL
        .iter()
        .map(|class| class.as_str())
        .collect();
    let classes = class_names.len();
    class_names.sort_unstable();
    class_names.dedup();
    assert_eq!(
        class_names.len(),
        classes,
        "two resource classes share a name"
    );
    for name in &class_names {
        assert!(ResourceClass::named(name).is_some());
    }
    assert!(ResourceClass::named("something else").is_none());

    // A context that lost its scopes is not a context: an empty name is refused.
    assert!(SubjectId::new("").is_err());

    // One context cannot be opened twice, so there is never a second published policy for one id.
    let machine = authority(3, 1);
    assert!(matches!(
        machine.open(context(3, 1)),
        Err(SecurityRefusal::DuplicateContext { .. })
    ));
}

// ---------------------------------------------------------------------------
// What round two of the campaign found missing
// ---------------------------------------------------------------------------

#[test]
fn consume_rechecks_liveness_in_the_same_transaction() {
    // Chapter 33 lists nine clauses the consuming transaction checks. Four of them are facts about
    // the world rather than fields of the token — the subject, the policy version, the revocation
    // epoch and the expiry — and this is each of them refusing a consumption that the token alone
    // would have permitted.
    let machine = authority(1, 1);

    // The subject: an intent for somebody else's request is refused.
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let elsewhere = OperationIntent::new(
        token.authority_domain_id().clone(),
        token.operation(),
        AdmissionSubject::Request {
            request: request(9),
            tenant: tenant(1),
            security_context: context_id(1),
        },
        token.attempt(),
        token.idempotency_key().clone(),
        token.payload_hash().clone(),
        None,
        None,
    );
    let mut store = durable(AuthoritativeStore::StepCommitStore, "liveness");
    assert!(matches!(
        store.consume(token, elsewhere, &machine, &clock()),
        Err(SecurityRefusal::AdmissionSubjectMismatch { .. })
    ));
    assert_eq!(store.writes(), 0);

    // The revocation epoch: a token minted before a revocation gets no live check afterwards.
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        6,
        "body",
    );
    machine.revoke(context_id(1)).expect("a revocation");
    assert!(matches!(
        machine.authorize_consumption(&clock(), token.claims()),
        Err(SecurityRefusal::Revoked { .. })
    ));
    drop(token);

    // The policy version: the same, for a publication rather than a revocation.
    let second = authority(2, 1);
    let token = admit(
        &second,
        2,
        1,
        AuthorizedOperationKind::StepCommit,
        7,
        "body",
    );
    second.publish_policy(context_id(2)).expect("a new policy");
    assert!(matches!(
        second.authorize_consumption(&clock(), token.claims()),
        Err(SecurityRefusal::StalePolicy { .. })
    ));
    drop(token);

    // The expiry: secure time moved past the token's own, and the credential's.
    let third = authority(3, 1);
    let token = admit(&third, 3, 1, AuthorizedOperationKind::StepCommit, 8, "body");
    let later = ProvisionedClock::at(SecureTimestamp::from_seconds(1_999));
    third
        .authorize_consumption(&later, token.claims())
        .expect("a token that has not expired yet");
    let expired = ProvisionedClock::at(EXPIRY);
    let refusal = third
        .authorize_consumption(&expired, token.claims())
        .expect_err("an expired credential authorises nothing");
    assert!(matches!(refusal, SecurityRefusal::CredentialExpired { .. }));
    drop(token);

    // The token's own expiry, which can be earlier than the credential's.
    let fifth = authority(6, 1);
    let short = SecureTimestamp::from_seconds(1_500);
    let token = fifth
        .admit(
            &clock(),
            AdmissionRequest {
                expires_at: short,
                ..admission_request(6, 1, AuthorizedOperationKind::StepCommit, 11, "body")
            },
        )
        .expect("a short-lived token");
    fifth
        .authorize_consumption(&clock(), token.claims())
        .expect("it has not expired yet");
    let refusal = fifth
        .authorize_consumption(&ProvisionedClock::at(short), token.claims())
        .expect_err("an expired token authorises nothing");
    assert_eq!(
        refusal,
        SecurityRefusal::AdmissionExpired {
            admission: token.id().get(),
            expiry: short,
            now: short,
        }
    );
    drop(token);

    // And there is no way to bring the answer to those four clauses along: the store reads them
    // from the machine itself, so a consumption offered a machine that never issued the token is
    // refused rather than trusting what the token says about itself.
    let fourth = authority(4, 1);
    let elsewhere = authority(5, 1);
    let token = admit(
        &fourth,
        4,
        1,
        AuthorizedOperationKind::StepCommit,
        9,
        "body",
    );
    let intent = intent_for(&token, None);
    let mut store = durable(AuthoritativeStore::StepCommitStore, "claims");
    assert!(matches!(
        store.consume(token, intent, &elsewhere, &clock()),
        Err(SecurityRefusal::UnknownAdmission { .. })
    ));
    assert_eq!(store.writes(), 0);

    // The absence that makes it structural: `consume` has no parameter through which a caller could
    // hand in a policy version, an epoch or a decision it made earlier.
    let text = code_only(&source("store.rs"));
    let signature = text
        .split("pub fn consume(")
        .nth(1)
        .and_then(|rest| rest.split(") -> ").next())
        .expect("the consume signature");
    for cached in ["PolicyVersion", "RevocationEpoch", "Decision"] {
        assert!(
            !signature.contains(cached),
            "consume takes a {cached} from its caller: {signature}"
        );
    }
    assert!(signature.contains("AuthorizationStateMachine") && signature.contains("SecureClock"));
}

#[test]
fn policy_publication_is_recomputed_not_permanent() {
    // No grandfathering means the decision is recomputed. It does not mean that publishing a policy
    // is a silent, permanent revocation of every context already open — so there is a way back, and
    // it is re-evaluating the subject at the version now in force.
    let machine = authority(1, 1);
    machine
        .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
        .expect("a fresh context works");

    let published = machine.publish_policy(context_id(1)).expect("a new policy");
    let refusal = machine
        .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
        .expect_err("the held version is now a fact about the past");
    assert!(matches!(refusal, SecurityRefusal::StalePolicy { .. }));

    // A candidate still holding the old version is not a re-evaluation.
    assert!(matches!(
        machine.readmit(context(1, 1)),
        Err(SecurityRefusal::StalePolicy { .. })
    ));

    // Another subject is not a re-evaluation of this one either.
    let impostor = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("somebody-else").expect("a subject"),
        ScopeSet::all(),
        published,
        RevocationEpoch::new(1),
        EXPIRY,
    );
    assert!(matches!(
        machine.readmit(impostor),
        Err(SecurityRefusal::NotOwned { .. })
    ));

    // The same subject, re-evaluated at the published version, works again.
    let recomputed = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::all(),
        published,
        RevocationEpoch::new(1),
        EXPIRY,
    );
    assert_eq!(
        machine.readmit(recomputed).expect("a readmission"),
        published
    );
    machine
        .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
        .expect("the recomputed decision admits the work");

    // And a revocation is not undone this way: a revoked context is not readmitted at all.
    machine.revoke(context_id(1)).expect("a revocation");
    let revoked = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::all(),
        published,
        RevocationEpoch::new(2),
        EXPIRY,
    );
    assert!(matches!(
        machine.readmit(revoked),
        Err(SecurityRefusal::Revoked { .. })
    ));
}

#[test]
fn issued_admissions_are_written_down_and_droppable_tokens_are_detectable() {
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let identity = token.id();

    // The linearization point is a write, so the machine can say what it issued.
    let issued = machine.issued(identity).expect("the record of the issue");
    assert_eq!(issued.authority_domain_id(), token.authority_domain_id());
    assert_eq!(issued.index(), token.linearization_index());
    assert_eq!(issued.attempt(), token.attempt());
    assert_eq!(issued.idempotency_key(), token.idempotency_key());
    assert_eq!(issued.operation(), AuthorizedOperationKind::StepCommit);
    assert_eq!(issued.subject(), token.subject());
    assert_eq!(issued.payload_hash(), token.payload_hash());
    assert_eq!(issued.policy_version(), token.policy_version());
    assert_eq!(issued.revocation_epoch(), token.revocation_epoch());
    assert_eq!(issued.expires_at(), EXPIRY);

    // An identity it never issued has no position and is not measured against the revocations.
    assert!(matches!(
        machine.linearized_before_revocation(crate::admission::WorkAdmissionId(9_999)),
        Err(SecurityRefusal::UnknownAdmission { .. })
    ));
    // And a replica carrying an index the counter never handed out is refused a live check, so it
    // cannot be spent even where the identity is one the machine knows.
    let replica = AdmissionBinding::issued(
        machine.authority_domain_id().expect("authority domain"),
        identity,
        crate::admission::AuthorizationLogIndex::at(9_999),
        attempt(5),
        key("body"),
        AuthorizedOperationKind::StepCommit,
        subject(1, 1, 7),
        hash("body"),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
        None,
    );
    assert!(matches!(
        machine.authorize_consumption(&clock(), replica.claims()),
        Err(SecurityRefusal::UnknownAdmission { .. })
    ));
    drop(replica);

    // A token dropped instead of being presented is detectable. `drop(admission)` is not a
    // consumption and does not pass for one.
    assert!(!machine.abandoned_admissions().contains(&identity.get()));
    drop(token);
    assert!(machine.abandoned_admissions().contains(&identity.get()));

    // A token spent through the store is not an abandonment.
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        6,
        "body",
    );
    let spent = token.id().get();
    let intent = intent_for(&token, None);
    let mut store = durable(AuthoritativeStore::StepCommitStore, "written-down");
    store
        .consume(token, intent, &machine, &clock())
        .expect("the commit");
    assert!(!machine.abandoned_admissions().contains(&spent));
}

#[test]
#[cfg(unix)]
fn every_admission_origin_field_is_checked_before_live_authorization() {
    // The authority domain is part of the issuer identity, so a token from another issuer is not
    // accepted even when its local admission identity happens to match.
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "origin",
    );
    let claims = forged_claims(
        domain(),
        token.id(),
        token.linearization_index(),
        token.attempt(),
        token.idempotency_key().clone(),
        token.operation(),
        token.subject(),
        token.payload_hash().clone(),
        token.policy_version(),
        token.revocation_epoch(),
        token.expires_at(),
    );
    assert_unknown_admission(&machine, claims);
    drop(token);

    // The remaining fields use the issuer domain and a known admission identity. Each replica
    // changes exactly one immutable origin value while the live context still admits the operation.
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "origin",
    );
    let domain = token.authority_domain_id().clone();
    let id = token.id();
    let index = token.linearization_index();
    let original_attempt = token.attempt();
    let idempotency_key = token.idempotency_key().clone();
    let operation = token.operation();
    let original_subject = token.subject();
    let payload_hash = token.payload_hash().clone();
    let policy_version = token.policy_version();
    let revocation_epoch = token.revocation_epoch();
    let expires_at = token.expires_at();

    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            WorkAdmissionId(999_999),
            index,
            original_attempt,
            idempotency_key.clone(),
            operation,
            original_subject,
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            AuthorizationLogIndex::at(999_999),
            original_attempt,
            idempotency_key.clone(),
            operation,
            original_subject,
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            attempt(6),
            idempotency_key.clone(),
            operation,
            original_subject,
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            original_attempt,
            key("changed"),
            operation,
            original_subject,
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            original_attempt,
            idempotency_key.clone(),
            AuthorizedOperationKind::Recovery,
            original_subject,
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            original_attempt,
            idempotency_key.clone(),
            operation,
            subject(1, 1, 8),
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            original_attempt,
            idempotency_key,
            operation,
            original_subject,
            hash("changed"),
            policy_version,
            revocation_epoch,
            expires_at,
        ),
    );
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            original_attempt,
            key("origin"),
            operation,
            original_subject,
            payload_hash.clone(),
            policy_version,
            revocation_epoch,
            SecureTimestamp::from_seconds(1_500),
        ),
    );
    let published_policy = machine
        .publish_policy(context_id(1))
        .expect("a policy publication");
    machine
        .readmit(SecurityContext::issued(
            context_id(1),
            tenant(1),
            SubjectId::new("subject").expect("a subject"),
            ScopeSet::all(),
            published_policy,
            revocation_epoch,
            EXPIRY,
        ))
        .expect("the live context at the published policy");
    assert_unknown_admission(
        &machine,
        forged_claims(
            domain.clone(),
            id,
            index,
            original_attempt,
            key("origin"),
            operation,
            original_subject,
            payload_hash.clone(),
            published_policy,
            revocation_epoch,
            expires_at,
        ),
    );
    let path = journal_path("epoch-origin");
    let epoch_machine =
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
            .expect("a durable authority");
    epoch_machine.open(context(2, 1)).expect("a fresh context");
    let epoch_token = admit(
        &epoch_machine,
        2,
        1,
        AuthorizedOperationKind::StepCommit,
        7,
        "epoch-origin",
    );
    let epoch_claims = epoch_token.claims();
    drop(epoch_token);
    drop(epoch_machine);
    let epoch_machine =
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
            .expect("the durable authority reopens");
    let published_epoch = RevocationEpoch::new(2);
    epoch_machine
        .open(SecurityContext::issued(
            context_id(2),
            tenant(1),
            SubjectId::new("subject").expect("a subject"),
            ScopeSet::all(),
            PolicyVersion::new(1),
            published_epoch,
            EXPIRY,
        ))
        .expect("a credential at the published epoch");
    epoch_machine
        .check(&clock(), context_id(2), AuthorizedOperationKind::StepCommit)
        .expect("a live decision at the published epoch");
    assert_unknown_admission(
        &epoch_machine,
        forged_claims(
            epoch_claims.authority_domain_id().clone(),
            epoch_claims.id(),
            epoch_claims.linearization_index(),
            epoch_claims.attempt(),
            epoch_claims.idempotency_key().clone(),
            epoch_claims.operation(),
            epoch_claims.subject(),
            epoch_claims.payload_hash().clone(),
            epoch_claims.policy_version(),
            published_epoch,
            epoch_claims.expires_at(),
        ),
    );
    drop(epoch_machine);
    let _ignored = std::fs::remove_file(&path);
    let _ignored = std::fs::remove_file(authority_header_path(&path));
    drop(token);
}

#[test]
#[cfg(unix)]
fn durable_issuer_reopens_complete_admission_origin() {
    let path = journal_path("origin-round-trip");
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a durable authority");
    machine.open(context(1, 1)).expect("a fresh context");
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "origin",
    );
    let expected = machine.issued(token.id()).expect("the durable issuance");
    let claims = token.claims();
    drop(token);
    drop(machine);

    let restarted = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("the durable authority reopens");
    restarted.open(context(1, 1)).expect("the context reopens");
    assert!(
        restarted.authorize_consumption(&clock(), claims).is_ok(),
        "the complete origin authorizes after reopen"
    );
    assert_eq!(restarted.issued(expected.id()), Ok(expected.clone()));
    drop(restarted);
    let records = read_ledger(&path);
    assert!(records.iter().any(|record| {
        matches!(record, AuthorityRecord::Admission(issued) if issued == &expected)
    }));
    let _ignored = std::fs::remove_file(&path);
    let _ignored = std::fs::remove_file(authority_header_path(&path));
}

#[test]
#[cfg(unix)]
fn incomplete_current_v3_issuance_is_refused() {
    let path = journal_path("origin-version");
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a durable authority");
    machine.open(context(1, 1)).expect("a fresh context");
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "origin",
    );
    drop(token);
    drop(machine);

    let contents = std::fs::read_to_string(&path).expect("the issuance journal");
    let issuance = contents
        .lines()
        .find(|line| line.starts_with("v3 "))
        .expect("a current issuance record");
    let mut fields: Vec<&str> = issuance.split(' ').collect();
    fields.remove(8);
    let incomplete = fields.join(" ");
    let rewritten = contents
        .lines()
        .map(|line| {
            if line == issuance {
                incomplete.as_str()
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&path, rewritten).expect("the incomplete journal");
    assert!(matches!(
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path))),
        Err(SecurityRefusal::JournalUnreadable { .. })
    ));

    let _ignored = std::fs::remove_file(&path);
    let _ignored = std::fs::remove_file(authority_header_path(&path));
}

#[test]
#[cfg(unix)]
fn reduced_historical_v2_issuance_is_refused() {
    let path = journal_path("origin-legacy-version");
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a durable authority");
    machine.open(context(1, 1)).expect("a fresh context");
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "origin",
    );
    drop(token);
    drop(machine);

    let contents = std::fs::read_to_string(&path).expect("the issuance journal");
    let issuance = contents
        .lines()
        .find(|line| line.starts_with("v3 "))
        .expect("a current issuance record");
    let fields: Vec<&str> = issuance.split(' ').collect();
    let legacy = format!(
        "v2 {} {} {} {} {} {} .",
        fields[1], fields[2], fields[3], fields[6], fields[7], fields[11]
    );
    let rewritten = contents
        .lines()
        .map(|line| {
            if line == issuance {
                legacy.as_str()
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&path, rewritten).expect("the reduced historical journal");
    assert!(matches!(
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path))),
        Err(SecurityRefusal::JournalUnreadable { .. })
    ));

    let _ignored = std::fs::remove_file(&path);
    let _ignored = std::fs::remove_file(authority_header_path(&path));
}

#[test]
fn administrative_reclaim_cannot_take_the_request_identity() {
    // The dead request's own context, and an administrator's.
    let dead_subject = SubjectId::new("request-subject").expect("a subject");
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine
        .open(SecurityContext::issued(
            context_id(1),
            tenant(1),
            SubjectId::new("operator").expect("a subject"),
            ScopeSet::all(),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            EXPIRY,
        ))
        .expect("an administrative context");
    let administrator = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("operator").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    );
    let dead_request = request(7);

    // The reclaim has its own token over its own body.
    let body = ReclaimBody::new(dead_request, ReclaimedResource::State);
    let hash_of_body = payload_hash(AuthorizedOperationKind::AdministrativeReclaim, &body)
        .expect("a payload hash");
    // The authorization field is excluded from the hash, as it is for every other body.
    assert_eq!(
        payload_hash(
            AuthorizedOperationKind::AdministrativeReclaim,
            &body
                .clone()
                .authorized_by(crate::admission::WorkAdmissionId(3))
        )
        .expect("a payload hash"),
        hash_of_body
    );

    let mint = |raw_request: u64, raw_attempt: u64| AdmissionRequest {
        context: context_id(1),
        operation: AuthorizedOperationKind::AdministrativeReclaim,
        subject: AdmissionSubject::Request {
            request: request(raw_request),
            tenant: tenant(1),
            security_context: context_id(1),
        },
        attempt: attempt(raw_attempt),
        idempotency_key: key("reclaim"),
        payload_hash: hash_of_body.clone(),
        expires_at: EXPIRY,
    };

    // A token minted under the dead request's own identity is refused: reclaiming its resources
    // may not be done by becoming it.
    let usurping = machine.admit(&clock(), mint(7, 5)).expect("an admission");
    let mut store = durable(AuthoritativeStore::OwnershipStore, "reclaim");
    let refusal = authorize_reclaim(
        ReclaimRequest {
            administrator: &administrator,
            dead_request,
            dead_subject: &dead_subject,
            resource: ReclaimedResource::State,
        },
        usurping,
        &machine,
        &clock(),
        &mut store,
    )
    .expect_err("the request's own identity is refused");
    assert_eq!(
        refusal,
        SecurityRefusal::AdministrativeIdentityReuse { request: 7 }
    );
    assert_eq!(store.writes(), 0);

    // A commit's token is not a reclaim's either.
    let commit = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        6,
        "body",
    );
    let refusal = authorize_reclaim(
        ReclaimRequest {
            administrator: &administrator,
            dead_request,
            dead_subject: &dead_subject,
            resource: ReclaimedResource::State,
        },
        commit,
        &machine,
        &clock(),
        &mut store,
    )
    .expect_err("a commit token does not reclaim");
    assert_eq!(
        refusal,
        SecurityRefusal::NotAnAdministrativeOperation {
            operation: AuthorizedOperationKind::StepCommit
        }
    );

    // Without the administrative scope there is no reclaim at all.
    let unprivileged = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("operator").expect("a subject"),
        ScopeSet::of(&[Scope::Inference]),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    );
    let token = machine.admit(&clock(), mint(8, 7)).expect("an admission");
    let refusal = authorize_reclaim(
        ReclaimRequest {
            administrator: &unprivileged,
            dead_request,
            dead_subject: &dead_subject,
            resource: ReclaimedResource::State,
        },
        token,
        &machine,
        &clock(),
        &mut store,
    )
    .expect_err("the administrative scope is required");
    assert!(matches!(refusal, SecurityRefusal::ScopeMissing { .. }));

    // The separate path, taken properly: its own token, its own request identity, and an audit
    // record naming who did it.
    let token = machine.admit(&clock(), mint(9, 8)).expect("an admission");
    let identity = admission_identity(&token);
    let record = authorize_reclaim(
        ReclaimRequest {
            administrator: &administrator,
            dead_request,
            dead_subject: &dead_subject,
            resource: ReclaimedResource::State,
        },
        token,
        &machine,
        &clock(),
        &mut store,
    )
    .expect("an administrative reclaim");
    assert!(record.was_allowed());
    assert_eq!(
        record.action(),
        AuditAction::Operation(AuthorizedOperationKind::AdministrativeReclaim)
    );
    assert_eq!(record.subject().as_str(), "operator");
    assert!(store.was_consumed(&identity));
    assert_eq!(
        store.intent(&identity).expect("the intent").payload_hash(),
        &hash_of_body
    );

    // Every reclaimable resource is nameable, and the scope it needs is the administrative one.
    for resource in ReclaimedResource::ALL {
        assert!(!resource.as_str().is_empty());
    }
    assert_eq!(
        AuthorizedOperationKind::AdministrativeReclaim.required_scopes(),
        &[Scope::Administration]
    );
    assert_eq!(
        ResourceClass::AdministrativeResource.required_scope(),
        Scope::Administration
    );
}

// -------------------------------------------------------------------------------------------
// The durable ledger and the counter that keys it survive the same restart
// -------------------------------------------------------------------------------------------

#[test]
#[cfg(unix)]
fn a_reopened_authority_does_not_remint_a_consumed_admission_identity() {
    let consumptions = journal_path("restart-consumptions");
    let issuances = journal_path("restart-issuances");

    let machine =
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&issuances)))
            .expect("a machine over its ledger");
    machine.open(context(1, 1)).expect("a fresh context");
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let identity = admission_identity(&token);
    let intent = intent_for(&token, None);
    let mut store = journaled(AuthoritativeStore::StepCommitStore, &consumptions);
    store
        .consume(token, intent, &machine, &clock())
        .expect("the commit token is consumed");

    // The crash. Nothing in memory survives it; both sides are read back from their media.
    drop(store);
    drop(machine);

    let restarted =
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&issuances)))
            .expect("a machine over the ledger it left behind");
    restarted.open(context(1, 1)).expect("the context reopens");
    let recovery = admit(
        &restarted,
        1,
        1,
        AuthorizedOperationKind::Recovery,
        9,
        "recovery",
    );
    assert!(
        recovery.id().get() > identity.admission(),
        "the restarted machine minted {} , which the consumption ledger already holds",
        recovery.id().get()
    );
    let intent = intent_for(&recovery, None);
    let mut store = journaled(AuthoritativeStore::StepCommitStore, &consumptions);
    store
        .consume(recovery, intent, &restarted, &clock())
        .expect("recovery is admitted after a restart");
    drop(store);
    drop(restarted);

    // And the ledger is the issuing side's own record, not a copy of the consumption journal: it
    // holds both identities, including the one that was never consumed by the crashed process.
    let mut ledger = FileAuthorityLedger::at(&issuances);
    ledger
        .acquire_exclusive()
        .expect("the ledger can be reopened");
    let held: Vec<u64> = ledger
        .read()
        .expect("the ledger")
        .iter()
        .filter_map(|record| match record {
            AuthorityRecord::Admission(issued) => Some(issued.id().get()),
            AuthorityRecord::Publication(_) => None,
        })
        .collect();
    assert_eq!(held, vec![identity.admission(), identity.admission() + 1]);

    let _ignored = std::fs::remove_file(&consumptions);
    let _ignored = std::fs::remove_file(&issuances);
}

#[test]
fn a_torn_trailing_record_leaves_the_finished_records_readable() {
    let path = journal_path("torn-tail");
    let machine = authority(1, 1);
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let identity = admission_identity(&token);
    let intent = intent_for(&token, None);
    let mut store = journaled(AuthoritativeStore::StepCommitStore, &path);
    store
        .consume(token, intent, &machine, &clock())
        .expect("the commit token is consumed");
    drop(store);

    // What a crash inside `write_all` of the next record leaves behind: a prefix of a line, with
    // no terminating newline.
    let finished = std::fs::read_to_string(&path).expect("the journal");
    std::fs::write(&path, format!("{finished}v1 2 3 request:7:1"))
        .expect("the journal is writable");

    let reopened = journaled(AuthoritativeStore::StepCommitStore, &path);
    assert!(
        reopened.was_consumed(&identity),
        "a torn append hid a consumption that had already been finished"
    );
    assert_eq!(
        reopened.intent(&identity).expect("the intent").operation(),
        AuthorizedOperationKind::StepCommit
    );

    // Nothing is relaxed for a record the writer did finish: a complete line that does not decode
    // is still a refusal for the whole journal.
    std::fs::write(&path, format!("{finished}v1 2 3 request:7:1\n"))
        .expect("the journal is writable");
    assert!(matches!(
        OperationStore::journaled(
            AuthoritativeStore::StepCommitStore,
            Box::new(FileConsumptionJournal::at(&path)),
        ),
        Err(SecurityRefusal::JournalUnreadable { .. })
    ));
    let _ignored = std::fs::remove_file(&path);
}

#[test]
#[cfg(unix)]
fn every_torn_prefix_of_a_record_is_dropped_and_every_terminated_one_refuses() {
    // Two finished consumptions, written by the store itself so the bytes are the bytes a crash
    // would have been interrupting.
    let path = journal_path("torn-prefixes");
    let machine = authority(1, 1);
    let mut store = journaled(AuthoritativeStore::StepCommitStore, &path);
    let mut identities = Vec::new();
    for (attempt, body) in [(5, "first"), (6, "second")] {
        let token = admit(
            &machine,
            1,
            1,
            AuthorizedOperationKind::StepCommit,
            attempt,
            body,
        );
        identities.push(admission_identity(&token));
        let intent = intent_for(&token, None);
        store
            .consume(token, intent, &machine, &clock())
            .expect("a consumption");
    }
    drop(store);
    let whole = std::fs::read_to_string(&path).expect("the journal");
    let (finished, tail) = whole.split_at(whole.find('\n').expect("a first record") + 1);
    let body = tail.strip_suffix('\n').expect("a finished second record");

    let mut torn = 0;
    let mut terminated = 0;
    for cut in (0..body.len()).filter(|cut| body.is_char_boundary(*cut)) {
        let fragment = body.get(..cut).expect("a boundary");

        // A crash inside `write_all` leaves a prefix with no newline. The finished record before it
        // is still readable, and the fragment is not a consumption.
        std::fs::write(&path, format!("{finished}{fragment}")).expect("a writable journal");
        let reopened = journaled(AuthoritativeStore::StepCommitStore, &path);
        assert!(
            reopened.was_consumed(&identities[0]),
            "a torn tail of {cut} bytes hid a finished consumption"
        );
        assert!(
            !reopened.was_consumed(&identities[1]),
            "a torn tail of {cut} bytes was read back as a consumption"
        );
        torn += 1;

        // The same bytes with a newline are not a torn append — this writer's newline is the last
        // byte it writes, so a line that has one is a line it finished. A short one is damage, and
        // damage refuses the whole journal rather than being silently rounded to a shorter record.
        std::fs::write(&path, format!("{finished}{fragment}\n")).expect("a writable journal");
        assert!(
            matches!(
                OperationStore::journaled(
                    AuthoritativeStore::StepCommitStore,
                    Box::new(FileConsumptionJournal::at(&path)),
                ),
                Err(SecurityRefusal::JournalUnreadable { .. })
            ),
            "a newline-terminated {cut}-byte record was accepted: {fragment:?}"
        );
        terminated += 1;
    }
    assert!(
        torn > 20 && torn == terminated,
        "{torn} prefixes were tried"
    );

    // The control the loop needs: the untruncated record with its newline is read back. Without
    // this the "terminated refuses" arm above would also pass if nothing ever parsed.
    std::fs::write(&path, &whole).expect("a writable journal");
    let reopened = journaled(AuthoritativeStore::StepCommitStore, &path);
    assert!(reopened.was_consumed(&identities[0]) && reopened.was_consumed(&identities[1]));
    let _ignored = std::fs::remove_file(&path);

    // And the same two rules on the issuing side, whose records end in a bare number — the case a
    // terminator exists for, because `... 2000` truncated to `... 2` is a token that expires now.
    let path = journal_path("torn-prefixes-authority");
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a machine over its ledger");
    machine.open(context(1, 1)).expect("a fresh context");
    let issued = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    drop(issued);
    drop(machine);
    let whole = std::fs::read_to_string(&path).expect("the ledger");
    let (finished, tail) = whole.split_at(whole.find('\n').expect("a first record") + 1);
    let body = tail.strip_suffix('\n').expect("a finished second record");
    for cut in (0..body.len()).filter(|cut| body.is_char_boundary(*cut)) {
        let fragment = body.get(..cut).expect("a boundary");
        std::fs::write(&path, format!("{finished}{fragment}")).expect("a writable ledger");
        assert_eq!(
            read_ledger(&path).len(),
            1,
            "a torn tail of {cut} bytes was not dropped"
        );
        std::fs::write(&path, format!("{finished}{fragment}\n")).expect("a writable ledger");
        assert!(
            matches!(
                {
                    let mut ledger = FileAuthorityLedger::at(&path);
                    ledger.acquire_exclusive().and_then(|_| ledger.read())
                },
                Err(SecurityRefusal::JournalUnreadable { .. })
            ),
            "a newline-terminated {cut}-byte issuance was accepted: {fragment:?}"
        );
    }
    std::fs::write(&path, &whole).expect("a writable ledger");
    assert_eq!(read_ledger(&path).len(), 2);
    let _ignored = std::fs::remove_file(&path);
}

#[test]
fn readmit_cannot_widen_scopes_or_extend_the_credential() {
    let narrow = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::of(&[Scope::Inference]),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    );
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine.open(narrow.clone()).expect("a fresh context");
    let published = machine
        .publish_policy(context_id(1))
        .expect("a publication");

    let recomputed = |scopes: ScopeSet, expiry: SecureTimestamp| {
        SecurityContext::issued(
            context_id(1),
            tenant(1),
            SubjectId::new("subject").expect("a subject"),
            scopes,
            published,
            RevocationEpoch::new(1),
            expiry,
        )
    };

    // A readmit is a recomputation of the decision at the version now in force. It is not the place
    // a credential grows a scope it was never issued with.
    assert_eq!(
        machine.readmit(recomputed(ScopeSet::all(), EXPIRY)),
        Err(SecurityRefusal::ReadmitChangesCredential { field: "scopes" })
    );
    assert_eq!(
        machine.readmit(recomputed(ScopeSet::of(&[Scope::Inference]), FOREVER)),
        Err(SecurityRefusal::ReadmitChangesCredential {
            field: "credential expiry"
        })
    );
    // Nor narrower: this machine is not a policy source, so any difference is a credential the
    // caller brought rather than one the authority computed.
    assert_eq!(
        machine.readmit(recomputed(ScopeSet::of(&[Scope::Administration]), EXPIRY)),
        Err(SecurityRefusal::ReadmitChangesCredential { field: "scopes" })
    );

    // The same credential at the published version is what a readmit is for, and it does not hand
    // the subject anything it did not already hold.
    assert_eq!(
        machine.readmit(recomputed(ScopeSet::of(&[Scope::Inference]), EXPIRY)),
        Ok(published)
    );
    assert_eq!(
        machine.check(
            &clock(),
            context_id(1),
            AuthorizedOperationKind::HandoffPublish
        ),
        Err(SecurityRefusal::ScopeMissing {
            context: context_id(1),
            operation: AuthorizedOperationKind::HandoffPublish,
            scope: Scope::HandoffPublish.as_str(),
        })
    );
    assert!(
        machine
            .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
            .is_ok(),
        "the scopes the context did hold stopped working"
    );
}

// -------------------------------------------------------------------------------------------
// What survives a restart, and what this crate has no business restoring
// -------------------------------------------------------------------------------------------

#[test]
#[cfg(unix)]
fn a_revocation_is_not_undone_by_a_restart() {
    let path = journal_path("restart-revocation");
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a machine over its ledger");
    machine.open(context(1, 1)).expect("a fresh context");
    machine.open(context(2, 1)).expect("a second fresh context");
    // One admission first, so the revocation's position is strictly past every index the *admission*
    // half of the ledger records. A machine that restored only the admissions would resume at this
    // token's index plus one, which is exactly the revocation's.
    let earlier = admit(
        &machine,
        2,
        1,
        AuthorizedOperationKind::StepCommit,
        4,
        "earlier",
    );
    drop(earlier);
    let published = machine.revoke(context_id(1)).expect("a revocation");
    let revoked_at = machine
        .revocation_index(context_id(1))
        .expect("a readable machine")
        .expect("the revocation took a position");

    // The crash.
    drop(machine);
    let restarted = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a machine over the ledger it left behind");

    // Before anything is reopened the machine holds no credential at all, which is the fail-closed
    // direction and is where the previous round stopped.
    assert_eq!(
        restarted.check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit),
        Err(SecurityRefusal::UnknownContext {
            context: context_id(1)
        })
    );

    // And here is what fail-closed did not cover. The credential the identity provider still holds
    // carries the epoch it was issued under; presenting it again must not walk the published epoch
    // backwards. It does not: the context opens, and every check on it refuses exactly as it did
    // before the crash.
    restarted
        .open(context(1, 1))
        .expect("the credential reopens");
    assert_eq!(
        restarted.check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit),
        Err(SecurityRefusal::Revoked {
            context: context_id(1),
            held: RevocationEpoch::new(1),
            published,
        }),
        "the restart undid the revocation"
    );
    // The first attempt to linearise after the restart, refused — and its position, which must
    // already be past the revocation's. An index the revocation holds handed out a second time
    // would make "before the revocation" a comparison of a number with itself.
    let first_attempt = restarted
        .try_admit(
            &clock(),
            admission_request(1, 1, AuthorizedOperationKind::Recovery, 7, "body"),
        )
        .expect("an attempt takes a position even when it is refused");
    assert!(
        first_attempt.index().get() > revoked_at.get(),
        "the restarted machine resumed at index {}, and the revocation holds {}",
        first_attempt.index().get(),
        revoked_at.get()
    );
    assert_eq!(
        first_attempt.into_outcome(),
        Err(SecurityRefusal::Revoked {
            context: context_id(1),
            held: RevocationEpoch::new(1),
            published,
        }),
        "a revoked context minted a token after the restart"
    );
    // Nor is the way back open: a readmit recomputes a policy version, it does not lift an epoch.
    assert!(matches!(
        restarted.readmit(context(1, 1)),
        Err(SecurityRefusal::Revoked { .. })
    ));

    // The revocation's *position* in the one order survives too, and the counter continues past it.
    // A machine that forgot it would hand the next admission an index a revocation already holds,
    // and "before the revocation" would stop being a comparison of two distinct numbers.
    assert_eq!(
        restarted
            .revocation_index(context_id(1))
            .expect("a readable machine"),
        Some(revoked_at)
    );
    restarted
        .open(context(2, 1))
        .expect("the second credential reopens");
    let attempt = restarted
        .try_admit(
            &clock(),
            admission_request(2, 1, AuthorizedOperationKind::StepCommit, 5, "body"),
        )
        .expect("an attempt");
    assert!(
        attempt.index().get() > revoked_at.get(),
        "the restarted machine handed out index {}, which the revocation at {} already took",
        attempt.index().get(),
        revoked_at.get()
    );
    assert!(attempt.into_outcome().is_ok());

    drop(restarted);
    // What the medium holds is what this machine mints and nothing else. There is no scope, no
    // subject and no expiry on it: a credential is the identity provider's, and this crate does
    // not store one.
    let held = read_ledger(&path);
    let publications: Vec<PublishedAuthority> = held
        .iter()
        .filter_map(|record| match record {
            AuthorityRecord::Publication(published) => Some(*published),
            AuthorityRecord::Admission(_) => None,
        })
        .collect();
    assert_eq!(
        publications
            .iter()
            .filter(|record| record.context() == context_id(1))
            .map(|record| (record.published_epoch(), record.index()))
            .collect::<Vec<_>>(),
        vec![
            (RevocationEpoch::new(1), None),
            (published, Some(revoked_at))
        ]
    );
    let bytes = std::fs::read_to_string(&path).expect("the medium");
    for absent in ["subject", "inference", "admin", "handoff:publish"] {
        assert!(
            !bytes.contains(absent),
            "the ledger wrote `{absent}`, which is part of a credential this crate does not issue"
        );
    }
    let _ignored = std::fs::remove_file(&path);
}

#[test]
#[cfg(unix)]
fn a_published_policy_version_survives_a_restart_and_a_credential_ahead_of_it_carries_it_forward() {
    let path = journal_path("restart-policy");
    let machine = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a machine over its ledger");
    machine.open(context(1, 1)).expect("a fresh context");
    let published = machine
        .publish_policy(context_id(1))
        .expect("a publication");
    drop(machine);

    // A version this machine minted and forgot would let the context that holds the older one stop
    // being stale, which is grandfathering by way of a crash.
    let restarted = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("a machine over the ledger it left behind");
    restarted
        .open(context(1, 1))
        .expect("the credential reopens");
    assert_eq!(
        restarted.check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit),
        Err(SecurityRefusal::StalePolicy {
            context: context_id(1),
            held: PolicyVersion::new(1),
            published,
        })
    );
    assert_eq!(restarted.published_policy(context_id(1)), Ok(published));

    // The other direction, which is not symmetric: a credential the identity provider issued at a
    // version *ahead* of ours carries the machine forward rather than being dragged back.
    let ahead = SecurityContext::issued(
        context_id(2),
        tenant(1),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(9),
        RevocationEpoch::new(4),
        EXPIRY,
    );
    restarted
        .open(ahead)
        .expect("a context ahead of the machine");
    assert_eq!(
        restarted.published_policy(context_id(2)),
        Ok(PolicyVersion::new(9))
    );
    assert_eq!(
        restarted.published_epoch(context_id(2)),
        Ok(RevocationEpoch::new(4))
    );
    assert!(
        restarted
            .check(&clock(), context_id(2), AuthorizedOperationKind::StepCommit)
            .is_ok()
    );
    let _ignored = std::fs::remove_file(&path);
}

// -------------------------------------------------------------------------------------------
// Which stores must be able to answer after a restart, and which are not the same thing
// -------------------------------------------------------------------------------------------

#[test]
fn every_authoritative_store_declares_whether_a_consumption_must_survive() {
    // Named one by one rather than derived from anything, so a store whose classification is
    // changed has to be changed here too and the change is visible in the diff.
    let expected = [
        (AuthoritativeStore::BindingRegistry, false),
        (AuthoritativeStore::SubmissionJournal, true),
        (AuthoritativeStore::PreparationRegistry, false),
        (AuthoritativeStore::StepCommitStore, true),
        (AuthoritativeStore::OwnershipStore, true),
    ];
    assert_eq!(
        expected.len(),
        AuthoritativeStore::ALL.len(),
        "a store was added to the enum and not classified"
    );
    for (store, durable) in expected {
        assert!(
            AuthoritativeStore::ALL.contains(&store),
            "{store} is not in the table"
        );
        assert_eq!(
            store.requires_durable_consumption(),
            durable,
            "{store} is classified the wrong way round"
        );
    }

    // The two process-local stores are exactly the ones that own the replay-safe kinds. That is
    // the reason they are different, not a coincidence to be checked and forgotten.
    for kind in AuthorizedOperationKind::ALL {
        if kind.is_replay_safe() {
            assert!(
                !kind.authoritative_store().requires_durable_consumption(),
                "{kind} is replay-safe but its store is durable"
            );
        }
    }
}

#[test]
fn a_store_whose_record_must_outlive_the_process_refuses_to_consume_without_one() {
    let machine = authority(1, 1);

    // The step commit store: recovery reads this intent back after a crash, so a consumption it
    // could not answer for afterwards is refused before the token is spent.
    let token = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        5,
        "body",
    );
    let identity = admission_identity(&token);
    let intent = intent_for(&token, None);
    let mut memory_only = OperationStore::new(AuthoritativeStore::StepCommitStore);
    assert_eq!(
        memory_only
            .consume(token, intent, &machine, &clock())
            .expect_err("a journal-less commit store consumed a token"),
        SecurityRefusal::ConsumptionWouldNotSurvive {
            store: AuthoritativeStore::StepCommitStore.as_str()
        }
    );
    assert!(
        !memory_only.was_consumed(&identity),
        "the refusal still wrote the consumption"
    );
    assert_eq!(memory_only.writes(), 0);

    // And the same token, offered to the same kind of store over a medium, is consumed. The
    // refusal above is about the medium and about nothing else.
    let replay = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        6,
        "body",
    );
    let identity = admission_identity(&replay);
    let intent = intent_for(&replay, None);
    let mut journaled_store = durable(AuthoritativeStore::StepCommitStore, "durability-required");
    journaled_store
        .consume(replay, intent, &machine, &clock())
        .expect("a journaled commit store");
    assert!(journaled_store.was_consumed(&identity));

    // Not by symmetry: a bind is admitted by a registry that holds bound executables, and a
    // restarted process has none. Its consumption is refused nothing — it consumes in memory.
    let bind = admit(&machine, 1, 1, AuthorizedOperationKind::Bind, 7, "body");
    let identity = admission_identity(&bind);
    let intent = intent_for(&bind, None);
    let mut registry = OperationStore::new(AuthoritativeStore::BindingRegistry);
    registry
        .consume(bind, intent, &machine, &clock())
        .expect("the binding registry is process-local");
    assert!(registry.was_consumed(&identity));

    // As is the preparation registry, for the same reason and for both halves of a rebind.
    let prepare = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::PrepareRebind,
        8,
        "body",
    );
    let publish = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::PublishRebind,
        9,
        "body",
    );
    let mut preparations = OperationStore::new(AuthoritativeStore::PreparationRegistry);
    let prepare_intent = intent_for(&prepare, None);
    let publish_intent = intent_for(&publish, None);
    preparations
        .consume(prepare, prepare_intent, &machine, &clock())
        .expect("the preparation registry is process-local");
    preparations
        .consume(publish, publish_intent, &machine, &clock())
        .expect("the preparation registry is process-local");
}

// -------------------------------------------------------------------------------------------
// A readmit matches a credential; it never supplies one
// -------------------------------------------------------------------------------------------

#[test]
fn readmit_refuses_a_candidate_that_differs_in_any_field_of_the_credential() {
    let held = SecurityContext::issued(
        context_id(1),
        tenant(1),
        SubjectId::new("subject").expect("a subject"),
        ScopeSet::of(&[Scope::Inference]),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    );
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine.open(held).expect("a fresh context");
    let published = machine
        .publish_policy(context_id(1))
        .expect("a publication");

    let candidate = |id, owner, subject: &str, scopes, policy, epoch, expiry| {
        SecurityContext::issued(
            context_id(id),
            tenant(owner),
            SubjectId::new(subject).expect("a subject"),
            scopes,
            policy,
            epoch,
            expiry,
        )
    };
    let unchanged = || {
        candidate(
            1,
            1,
            "subject",
            ScopeSet::of(&[Scope::Inference]),
            published,
            RevocationEpoch::new(1),
            EXPIRY,
        )
    };

    // One row per field of `SecurityContext`. Every one of them is a way for a caller to install
    // something the authority never computed, and every one of them is refused by name.
    let rows: Vec<(&str, SecurityContext, SecurityRefusal)> = vec![
        (
            "scopes",
            candidate(
                1,
                1,
                "subject",
                ScopeSet::all(),
                published,
                RevocationEpoch::new(1),
                EXPIRY,
            ),
            SecurityRefusal::ReadmitChangesCredential { field: "scopes" },
        ),
        (
            "credential expiry",
            candidate(
                1,
                1,
                "subject",
                ScopeSet::of(&[Scope::Inference]),
                published,
                RevocationEpoch::new(1),
                FOREVER,
            ),
            SecurityRefusal::ReadmitChangesCredential {
                field: "credential expiry",
            },
        ),
        (
            "subject",
            candidate(
                1,
                1,
                "somebody-else",
                ScopeSet::of(&[Scope::Inference]),
                published,
                RevocationEpoch::new(1),
                EXPIRY,
            ),
            SecurityRefusal::NotOwned {
                resource: "security context",
            },
        ),
        (
            "tenant",
            candidate(
                1,
                2,
                "subject",
                ScopeSet::of(&[Scope::Inference]),
                published,
                RevocationEpoch::new(1),
                EXPIRY,
            ),
            SecurityRefusal::NotOwned {
                resource: "security context",
            },
        ),
        (
            "policy version",
            candidate(
                1,
                1,
                "subject",
                ScopeSet::of(&[Scope::Inference]),
                PolicyVersion::new(1),
                RevocationEpoch::new(1),
                EXPIRY,
            ),
            SecurityRefusal::StalePolicy {
                context: context_id(1),
                held: PolicyVersion::new(1),
                published,
            },
        ),
        (
            "revocation epoch",
            candidate(
                1,
                1,
                "subject",
                ScopeSet::of(&[Scope::Inference]),
                published,
                RevocationEpoch::new(2),
                EXPIRY,
            ),
            SecurityRefusal::Revoked {
                context: context_id(1),
                held: RevocationEpoch::new(2),
                published: RevocationEpoch::new(1),
            },
        ),
        // The identity is not compared, because it cannot be: the record is looked up **by** it, so
        // a candidate naming another identity reaches another context or none at all.
        (
            "identity",
            candidate(
                9,
                1,
                "subject",
                ScopeSet::of(&[Scope::Inference]),
                published,
                RevocationEpoch::new(1),
                EXPIRY,
            ),
            SecurityRefusal::UnknownContext {
                context: context_id(9),
            },
        ),
    ];
    for (field, candidate, expected) in rows {
        assert_eq!(
            machine.readmit(candidate),
            Err(expected),
            "a readmit differing only in {field} was not refused as expected"
        );
    }

    // The credential already held, at the version now published, is what a readmit is.
    assert_eq!(machine.readmit(unchanged()), Ok(published));
    assert!(
        machine
            .check(&clock(), context_id(1), AuthorizedOperationKind::StepCommit)
            .is_ok()
    );

    // And the coverage above is the compiler's, not this list's: `first_difference` destructures
    // the struct, so every field of it is named in that function.
    let context_source = source("context.rs");
    let declaration = context_source
        .split_once("pub struct SecurityContext {")
        .expect("the declaration")
        .1
        .split_once('}')
        .expect("the end of the declaration")
        .0;
    assert!(
        declaration.contains("credential_expiry") && declaration.len() < context_source.len() / 4,
        "the narrowing matched something other than the declaration: {declaration:?}"
    );
    let fields: Vec<&str> = declaration
        .lines()
        .filter_map(|line| line.trim().split_once(':'))
        .map(|(name, _)| name)
        .collect();
    assert_eq!(fields.len(), 7, "the declaration parsed as {fields:?}");
    // Narrowed to the destructuring pattern itself, not to the function body. The body would pass
    // this check even if the pattern ended in `..` and the field were read some other way, which is
    // the vacuity this test exists to avoid — the point is that the *compiler* refuses a field
    // nobody named, and only an exhaustive pattern does that.
    let pattern = code_only(&context_source)
        .split_once("fn first_difference(")
        .expect("the difference function")
        .1
        .split_once("let Self {")
        .expect("the destructuring")
        .1
        .split_once("} = candidate;")
        .expect("the end of the pattern")
        .0
        .to_owned();
    assert!(
        pattern.len() < declaration.len() * 2,
        "the narrowing matched more than a pattern: {pattern:?}"
    );
    assert!(
        !pattern.contains(".."),
        "the pattern is not exhaustive, so a field can be added without being compared: {pattern:?}"
    );
    for field in fields {
        assert!(
            pattern.contains(field),
            "`{field}` is a field of the credential the destructuring does not name"
        );
    }
}

// ---- the projection the executor reads a slot token through ---------------------------------------

/// Every operation kind is either slot-scoped or it is not, and the table says which.
///
/// `tenta-executor` cannot depend on this crate — this crate already depends on it, for
/// `RequestSlotId` and `SlotGeneration` — so the executor names a trait and this file implements
/// it. The risk of that arrangement is a mapping that drifts: a kind added here and forgotten
/// there, projecting as `None` when it should be a slot operation or, far worse, as the wrong one.
///
/// This walks `AuthorizedOperationKind::ALL` and asserts the whole table, so the count is checked
/// rather than assumed and a new kind arrives as a failure with its name in the message.
#[test]
fn slot_operation_projection_is_total_over_every_operation_kind() {
    use tenta_executor::{SlotAuthorization, SlotOperationKind};

    let machine = authority(1, 1);
    let expected = |kind: AuthorizedOperationKind| match kind {
        AuthorizedOperationKind::Bind => Some(SlotOperationKind::Bind),
        AuthorizedOperationKind::Submit => Some(SlotOperationKind::Submit),
        AuthorizedOperationKind::PrepareRebind => Some(SlotOperationKind::PrepareRebind),
        AuthorizedOperationKind::PublishRebind => Some(SlotOperationKind::PublishRebind),
        _ => None,
    };

    let mut slot_scoped = 0_usize;
    for (index, kind) in AuthorizedOperationKind::ALL.iter().copied().enumerate() {
        let token = admit(&machine, 1, 1, kind, index as u64 + 1, "body");
        let projected = SlotAuthorization::operation(&token);
        assert_eq!(
            projected,
            expected(kind),
            "{kind} projects to {projected:?}, which is not what the table says"
        );
        if projected.is_some() {
            slot_scoped += 1;
        }
    }
    assert_eq!(
        AuthorizedOperationKind::ALL.len(),
        12,
        "the operation kinds changed and the projection table was not revisited"
    );
    assert_eq!(
        slot_scoped,
        SlotOperationKind::ALL.len(),
        "the executor knows a different number of slot operations than this crate maps"
    );
}

/// A real token becomes an executor-side admission, and one that is about something else does not.
///
/// This is the end of the "bare `u64`" road. `tenta_executor::SlotAdmission` used to be built from
/// a number with no operation kind and no way for a live `AdmissionBinding` to reach it, because
/// there was no edge — in either direction — that a token could travel along.
#[test]
fn a_live_admission_projects_into_an_executor_slot_admission() {
    use tenta_executor::{SlotAdmission, SlotOperationKind};

    let machine = authority(1, 1);
    let slot = RequestSlotId::new(3);
    let generation = SlotGeneration::initial();
    let subject = AdmissionSubject::Slot {
        request: request(7),
        slot,
        generation,
        tenant: tenant(1),
        security_context: context_id(1),
    };
    let token = machine
        .admit(
            &clock(),
            AdmissionRequest {
                context: context_id(1),
                operation: AuthorizedOperationKind::Submit,
                subject,
                attempt: attempt(1),
                idempotency_key: key("submit"),
                payload_hash: hash("submit"),
                expires_at: EXPIRY,
            },
        )
        .expect("a live submit token for a slot");

    let projected = SlotAdmission::project(&token).expect("a slot-scoped token projects");
    assert_eq!(projected.kind(), SlotOperationKind::Submit);
    assert_eq!(projected.slot(), slot);
    assert_eq!(projected.generation(), generation);
    assert_eq!(projected.request(), request(7));
    assert_eq!(projected.tenant(), tenant(1));
    assert_eq!(projected.context(), context_id(1));
    assert_eq!(projected.token(), token.id().get());

    // A step commit token names a request, not a slot, and authorises an operation the executor's
    // slot vectors have no place for. Both halves are refused, and by different refusals.
    let commit = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::StepCommit,
        2,
        "commit",
    );
    assert_eq!(
        SlotAdmission::project(&commit).map(|_| ()),
        Err(
            tenta_executor::ExecutorRefusal::AdmissionIsNotASlotOperation {
                admission: commit.id().get()
            }
        )
    );

    let request_scoped = admit(
        &machine,
        1,
        1,
        AuthorizedOperationKind::Submit,
        3,
        "request",
    );
    assert_eq!(
        SlotAdmission::project(&request_scoped).map(|_| ()),
        Err(
            tenta_executor::ExecutorRefusal::AdmissionSubjectIsNotASlot {
                admission: request_scoped.id().get()
            }
        )
    );
}
