// =============================================================================
// File: stub.rs
// Description: A backend and a model that declare what they can do and execute nothing on a device.
// Example: let backend = StubBackend::declared()?;
// =============================================================================

//! `TF-P02-019` builds the flow, not kernels, so the flow needs something to run against that is
//! honest about being nothing. Two rules shape what is here.
//!
//! **Everything the flow knows about the backend, the backend declared.** There is no field the
//! flow reads to guess a capability and no default that stands in for a missing declaration.
//! [`FlowBackend::attempt_recovery`] returns the executor's own
//! [`AttemptRecoveryCapabilities`], whose `level_for` answers `None` for a kind with no row — and
//! the flow then takes the cautious branch keyed on the operation's replay safety rather than
//! retrying because retrying is what code usually does.
//!
//! **The model is deterministic and says so.** [`StubModel`] derives each token from the seed, the
//! position and the prompt, so a rerun of a request is the same request and a resumed request
//! continues the committed prefix rather than a different one. That is what lets
//! `recovery_resumes_only_from_last_safe_point` compare a resumed continuation against the
//! committed one and mean something by it.

use crate::detokenize::TokenPiece;
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::sample::StepLogits;
use crate::submission::PreparedStepContext;
use std::time::Duration;
use tenta_core_types::RequestId;
use tenta_device::concurrency::{
    BatchMutationCapabilities, BatchMutationSafePoint, CompactionMode, StateMoveSemantics,
};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_executor::identity::{AttemptRecoveryDomainId, BackendIncarnationId};
use tenta_executor::recovery::{
    AttemptRecoveryCapabilities, AttemptRecoveryLevel, AttemptRecoveryOperationCapability,
    BackendOperationKind,
};

/// What the flow needs a backend to be.
///
/// Deliberately small. Every method here is a step of chapter 38.1, and a backend that cannot
/// answer one of them cannot run the flow — which is the point of the flow being written against a
/// contract rather than against a device.
/// **The device call one request's next decode step would make.**
///
/// See [`FlowBackend::pending_decode`]. It carries no request identity because the thing that
/// gathers these already knows whose each one is, and it carries the *device* position rather than
/// the generation position because that is the number the dispatch takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingDecode {
    /// The token the step would feed the model.
    pub token: u32,
    /// Where in the request's own cache the step would write, and therefore how much history it
    /// would fold.
    pub position: u64,
}

/// **The device call one request's next prefill chunk would make** (TF-P02-100, ADR-0058).
///
/// See [`FlowBackend::pending_prefill`]. Like [`PendingDecode`] it carries no request identity:
/// the driver that gathers these knows whose each is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPrefill {
    /// The chunk's tokens, in order: the prompt's own pinned chunk.
    pub tokens: Vec<u32>,
    /// The device position the chunk's first token occupies.
    pub first_position: u64,
    /// Whether the chunk ends the prompt and so decides the first generated token.
    pub decides: bool,
    /// The device position one past the prompt's last token (ABI 48's `prompt_end`): the
    /// chunk's own end for the chunk that decides.
    pub prompt_end: u64,
}

pub trait FlowBackend {
    /// What the backend declares about resolving an attempt after a failure.
    fn attempt_recovery(&self) -> &AttemptRecoveryCapabilities;

    /// What the backend declares about running two contexts together.
    fn isolation(&self) -> &ExecutionIsolationCapabilities;

    /// What the backend declares about changing a batch's composition.
    fn batch_mutation(&self) -> &BatchMutationCapabilities;

    /// Step 11. Runs one prefill chunk over a half-open range of prompt positions.
    fn prefill_chunk(
        &mut self,
        request: RequestId,
        from: u64,
        to: u64,
        context: &PreparedStepContext,
    ) -> StepCommitResult<()>;

    /// Step 17. The tokens the proposer offers for this position.
    ///
    /// `continuation` is every token the flow has committed into the generation, so its length is
    /// `position`. A proposer that drafts from the request's own history needs it, and it is an
    /// argument for the reason [`Self::logits`]'s is: a backend cannot propose for a position
    /// without having been told what precedes it.
    fn propose(
        &mut self,
        request: RequestId,
        position: u64,
        continuation: &[u32],
        context: &PreparedStepContext,
    ) -> StepCommitResult<Vec<u32>>;

    /// Step 18. What the target confirmed, and what it produced beyond it.
    ///
    /// See [`VerifiedProposal`]: the accepted part is a prefix of the proposal and the flow refuses
    /// anything else; the correction is the target's own token for the position after it and is not
    /// a proposal token at all.
    fn verify(
        &mut self,
        request: RequestId,
        position: u64,
        proposed: &[u32],
        context: &PreparedStepContext,
    ) -> StepCommitResult<VerifiedProposal>;

    /// Step 19's input: the target's logits at one position, as data.
    ///
    /// The entry `TF-P02-019`'s contract did not have, and the reason chapter 21's ordered output
    /// transforms had nowhere to happen. What comes back is a distribution and nothing else: the
    /// temperature, the constraints, the penalties and the selection method are serving concepts,
    /// chapter 38's invariant keeps them out of a backend, and none of them appears here.
    ///
    /// # The continuation, and why it is an argument
    ///
    /// `continuation` is the exact token sequence this position follows: every token the flow has
    /// committed into the generation, then every token step 19 has already decided in *this* step
    /// and has not committed yet. Its length is always `position`.
    ///
    /// `TF-P02-024` reported that this trait had no way for the flow to tell a stateful backend
    /// which token it committed. A device that keeps a key/value cache cannot run the pass at
    /// position `p` without knowing the token at `p - 1`, and the only place the answer was visible
    /// was [`crate::sample::SelectionInput`], which the flow hands to the *transforms* — so the
    /// serving core wrapped the caller's transform program and pushed the selected token into a
    /// cell this call then read, guarded by a length check.
    ///
    /// It is an argument of this call rather than a separate `committed` notification for one
    /// reason: **a backend cannot answer without having been told.** A notification is a call that
    /// can be missed, made twice, or made in the wrong order relative to a step that decides
    /// several positions before it commits any of them; an argument of the call that needs it
    /// cannot be any of those. It also carries the one thing a notification after a commit cannot:
    /// after `recover`, the continuation is the *recovered* prefix, so a backend holding cache rows
    /// past the last committed safe point is told to drop them by the next call it answers.
    ///
    /// A backend that holds no state between positions may ignore it, and one that holds state
    /// truncates to `continuation` before it runs the pass.
    fn logits(
        &mut self,
        request: RequestId,
        position: u64,
        continuation: &[u32],
        context: &PreparedStepContext,
    ) -> StepCommitResult<StepLogits>;

    /// **What this backend's next decode step would ask the device for, if one were taken now.**
    ///
    /// A *hint*, and it is worth being exact about why it may be wrong and why that is safe. A
    /// driver holding several requests wants to run their next steps in **one** device dispatch, and
    /// to build that dispatch it has to know, before any of them takes its turn, which token each
    /// would feed and at which device position. Nothing else in this flow can be asked that
    /// question early — a step decides those things as it takes them.
    ///
    /// So the answer is advisory: whatever the driver does with it, the step that follows still
    /// asks [`Self::logits`] in the ordinary way, and a backend that prepared a row for a different
    /// token or position must ignore it and run the step it was actually asked for. A wrong hint
    /// therefore costs one wasted dispatch and never a wrong answer.
    ///
    /// `None` from any backend that has no such notion, which is every stub, and `None` from a
    /// position no step could take.
    fn pending_decode(&self, _position: u64, _continuation: &[u32]) -> Option<PendingDecode> {
        None
    }

    /// **Reads what the request's own text proposes for its next step**, before the round is decided and before any draft is asked
    /// for ([`Self::pending_draft`]). Nothing for a backend that does not speculate.
    fn note_own_text(&self, _position: u64, _continuation: &[u32]) {}

    /// **The draft this backend's next step would propose**, gathered beside
    /// [`Self::pending_decode`] so a driver can verify every seat's draft in one batched pass
    /// (TF-P02-021 phase 2). A hint as advisory as the decode hint: a step whose own proposal
    /// differs verifies on its own. Empty from any backend that does not speculate.
    fn pending_draft(&self, _position: u64, _continuation: &[u32]) -> Vec<u32> {
        Vec::new()
    }

    /// **What this backend's next prefill chunk — prompt positions `from..to` — would ask the
    /// device for**, so a driver can write the chunks of several requests in one call
    /// (TF-P02-100). As advisory as [`Self::pending_decode`]: the chunk that follows still calls
    /// [`Self::prefill_chunk`] in the ordinary way, and a backend holding a result prepared for
    /// another chunk must not hand it out. `None` from any backend with no such notion. A range
    /// past the next chunk (`from` beyond what is written) names a later chunk of the same prompt,
    /// as a prompt chunk run asks for it (ABI 72).
    fn pending_prefill(&self, _from: u64, _to: u64) -> Option<PendingPrefill> {
        None
    }

    /// **Whether this backend publishes a handle that stands at prompt position `through`** when the chunk ending there
    /// lands (ABI 72 beside ABI 73, ADR-0013 amendment of 2026-12-08): a handle published only at its own end is taken
    /// while the seat stands exactly there, so a prompt chunk run ends at it and never passes it. `false` from any
    /// backend that publishes nothing there, the default.
    fn publishes_at(&self, _through: u64) -> bool {
        false
    }

    /// **The positions another request gains that was told to wait for a handle this one publishes inside a run** from
    /// position `_from` to `_through`, neither end counted; zero where nobody waits for one there.
    fn waited_for_inside(&self, _from: u64, _through: u64) -> usize {
        0
    }

    /// **Takes back a row this backend answered, once the step that read it is over.**
    ///
    /// The one way a logit vector gets back to the layer that allocated it. A row crosses this
    /// trait by value — [`Self::logits`] answers with an owned [`StepLogits`] — so until 2026-09-23
    /// the flow simply dropped it when the next step cleared its sampling record, and a backend
    /// that keeps a pool of row buffers found that pool empty on every step. On the ADR-0034 ABI
    /// path that cost a fresh `vec![0.0; vocabulary]` a row: 149 µs a dispatch of eight
    /// `qwen38-27b` rows, the largest item left on that path's critical path.
    ///
    /// **It is a hand-back, not a result.** Nothing is asked and nothing is answered: a backend
    /// with no pool ignores the row and drops it, which is the default and is exactly what the
    /// flow did before this existed. A backend with a pool keeps it **bounded** — the widest batch
    /// it ever prepared — so the hand-back can never grow host memory. The flow calls it once per
    /// row it holds, at the moment it would otherwise have dropped it, which is the top of the
    /// next step: by then the row has been transformed, read and sampled, and nothing refers to it.
    ///
    /// **What comes back is not necessarily what went out.** The transform layer owns the vector
    /// for the length of its call ([`crate::sample::StepLogits::transform`]), so the row handed
    /// back holds the *transformed* values and may be a different allocation of the same length.
    /// A recipient therefore treats it as storage and never as an answer.
    fn recycle_row(&mut self, _row: Vec<f32>) {}

    /// The model, processor and configuration versions the backend is serving **right now**.
    ///
    /// Step 3 pins them; this is the value the pin is compared against before every stateful step.
    /// A pin with no source of the current value is a pin nothing can enforce.
    fn current_versions(&self) -> &crate::intake::PinnedVersions;

    /// The vocabulary piece of one token.
    fn piece(&self, token: u32) -> StepCommitResult<TokenPiece>;

    /// Whether this token ends the sequence.
    fn is_end_of_sequence(&self, token: u32) -> bool;
}

/// What target verification answered: a prefix of the proposal, and what the target produced past
/// it.
///
/// Two parts, and the difference between them is the whole point.
///
/// [`Self::accepted`] is a **prefix of the proposal**. The flow refuses anything else with
/// [`StepCommitRefusal::UnverifiedTokenReachedCommit`], exactly as strictly as before this type
/// existed: a token reaching a commit without having been proposed and confirmed is the hole that
/// rule exists to close, and widening it here would open it.
///
/// [`Self::correction`] is **not a proposal token**, which is why it is a second field rather than
/// a longer first one. In speculative decoding the target's own forward pass over the draft
/// produces a token for the position after the accepted prefix — the corrected sample where a draft
/// was rejected, the bonus token where every draft was accepted — and it comes from the target, not
/// from the drafter, so the prefix rule cannot apply to it. `TF-P02-021` reported that a
/// `FlowBackend` over `tenta-speculative` had no way to hand it over: the flow re-derived it in the
/// next step, which is exact but costs one extra target forward pass per rejection, and makes the
/// acceptance rate a scheduler reads understate the real saving.
///
/// It is not a way past step 19. The token committed at that position is the one chapter 21's
/// ordered transforms select on that position's own logits; the correction is one more candidate
/// they confirm or override, exactly as a proposal token is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedProposal {
    accepted: Vec<u32>,
    correction: Option<u32>,
}

impl VerifiedProposal {
    /// A prefix of the proposal and nothing past it.
    #[must_use]
    pub const fn accepting(accepted: Vec<u32>) -> Self {
        Self {
            accepted,
            correction: None,
        }
    }

    /// A prefix of the proposal, and the target's own token for the position after it.
    #[must_use]
    pub const fn corrected(accepted: Vec<u32>, correction: u32) -> Self {
        Self {
            accepted,
            correction: Some(correction),
        }
    }

    /// The confirmed prefix. The flow checks it against the proposal, token by token.
    #[must_use]
    pub fn accepted(&self) -> &[u32] {
        &self.accepted
    }

    /// The target's token for the position after the prefix, where it produced one.
    #[must_use]
    pub const fn correction(&self) -> Option<u32> {
        self.correction
    }

    /// How many positions this answer covers: the prefix, plus the correction if there is one.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.accepted.len() + usize::from(self.correction.is_some())
    }
}

/// A vocabulary of pieces, including byte-fallback ones.
#[derive(Clone, Debug)]
pub struct StubVocabulary {
    entries: Vec<String>,
    end_of_sequence: u32,
}

impl StubVocabulary {
    /// A vocabulary from its entries, with the last one as end-of-sequence.
    pub fn of(entries: Vec<&str>) -> StepCommitResult<Self> {
        if entries.is_empty() {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "declares an empty vocabulary",
            });
        }
        let end_of_sequence = (entries.len() - 1) as u32;
        Ok(Self {
            entries: entries.into_iter().map(str::to_owned).collect(),
            end_of_sequence,
        })
    }

    /// The vocabulary the flow's own tests use: text pieces, a two-byte character split into two
    /// byte-fallback pieces, and a piece that begins a stop string.
    pub fn fixture() -> StepCommitResult<Self> {
        Self::of(vec![
            "Wit", "aj", " ", "<0xC5>", "<0xBC>", "ubr", "ze", "\n\nUs", "er:", "!", "<eos>",
        ])
    }

    #[must_use]
    pub const fn end_of_sequence(&self) -> u32 {
        self.end_of_sequence
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The piece one token spells, refusing a token this vocabulary does not have.
    pub fn piece(&self, token: u32) -> StepCommitResult<TokenPiece> {
        let entry =
            self.entries
                .get(token as usize)
                .ok_or(StepCommitRefusal::BackendAnswerRefused {
                    reason: "names a token the vocabulary does not hold",
                })?;
        TokenPiece::parse(entry)
    }
}

/// A deterministic model with no weights.
#[derive(Clone, Debug)]
pub struct StubModel {
    vocabulary: StubVocabulary,
    /// The tokens this model produces, in order, once decoding starts.
    script: Vec<u32>,
}

impl StubModel {
    /// A model that will produce exactly these tokens.
    ///
    /// A script rather than a sampler: the flow's tests are about the transaction around a token,
    /// and a token that comes out of a random number generator makes every one of them about the
    /// generator instead.
    pub fn scripted(vocabulary: StubVocabulary, script: Vec<u32>) -> StepCommitResult<Self> {
        for token in &script {
            vocabulary.piece(*token)?;
        }
        Ok(Self { vocabulary, script })
    }

    #[must_use]
    pub const fn vocabulary(&self) -> &StubVocabulary {
        &self.vocabulary
    }

    /// The token at one position of the generation, or nothing past the end of the script.
    #[must_use]
    pub fn token_at(&self, position: u64) -> Option<u32> {
        usize::try_from(position)
            .ok()
            .and_then(|index| self.script.get(index))
            .copied()
    }

    /// The token this model means at one position: the script's, or end-of-sequence past its end.
    ///
    /// The one place that fallback is written. [`StubBackend::propose`] and
    /// [`FlowBackend::logits`] both go through it, so the distribution a step is sampled from and
    /// the token the proposer offers cannot drift apart — which is the shape this tree has been
    /// bitten by often enough to stop writing twice.
    #[must_use]
    pub fn token_for(&self, position: u64) -> u32 {
        self.token_at(position)
            .unwrap_or_else(|| self.vocabulary.end_of_sequence())
    }

    /// The logit of every token that is not the position's peak.
    ///
    /// Strictly decreasing in the token identifier, so the runner-up of any step is token zero
    /// unless token zero is itself the peak.
    pub const BASE_LOGIT: f32 = 2.0;

    /// How far apart two neighbouring non-peak logits are.
    pub const LOGIT_STEP: f32 = 0.25;

    /// How far the peak stands above [`Self::BASE_LOGIT`].
    ///
    /// `0.078` deliberately: it is the gap between the two best first tokens of the frozen
    /// `bielik-7b` probe (`28708` at `17.337626` against `28709` at `17.259254`), and it is the
    /// narrowest margin the frozen set has. A stub whose peak stands a mile clear of everything
    /// would let a transform move a logit a long way without changing an answer, and a test over it
    /// would prove less than it looked like it did.
    pub const PEAK_MARGIN: f32 = 0.078;
}

/// What the stub's step 18 answers beyond the accepted prefix.
///
/// Three named cases rather than two booleans, so a call site cannot ask for the third by accident.
/// The third one is a **declared** probe: it deliberately answers with a token that was never
/// proposed, which is what gives the prefix rule something to refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StubVerification {
    /// The accepted prefix and nothing past it.
    PrefixOnly,
    /// The accepted prefix, and the target's own token for the position after it — the model's
    /// token at that position, which is what a real target's forward pass would have produced.
    WithTargetCorrection,
    /// A probe: the answer's **accepted** part carries a token the proposal did not contain.
    ///
    /// Declared, and named for what it is. A backend that answers this is lying about what the
    /// target confirmed, and the flow's job is to refuse it rather than commit it.
    ForgingAnAcceptedToken,
}

/// A backend that declares its capabilities and runs nothing.
#[derive(Debug)]
pub struct StubBackend {
    recovery: AttemptRecoveryCapabilities,
    isolation: ExecutionIsolationCapabilities,
    mutation: BatchMutationCapabilities,
    model: StubModel,
    /// The proposal length. One is no speculation; more than one exercises the rule that only
    /// verified tokens reach a commit.
    proposal_length: usize,
    /// How many of a proposal the target confirms.
    verified_length: usize,
    /// What step 18 answers past the confirmed prefix.
    verification: StubVerification,
    prefilled: Vec<(u64, u64)>,
    proposals: Vec<(u64, Vec<u32>)>,
    /// Every position step 19 asked for logits at, in order. What the cost of the new entry is
    /// counted against, and what proves the step reached the backend at all.
    logit_requests: Vec<u64>,
    /// The continuation this backend was last handed, and the whole of what it knows about which
    /// tokens came before the position it is answering.
    ///
    /// A stub with a key/value cache would hold the cache here. It holds the tokens instead, which
    /// is the same fact at the resolution this crate can check: a flow that hands the wrong
    /// sequence is caught by the same comparison a real device's cache length would fail.
    continuation: Vec<u32>,
    /// Every continuation this backend was handed, with the position it was handed for.
    ///
    /// Recorded rather than only checked, so a test can assert on what the flow actually said
    /// instead of on the fact that the backend did not object.
    continuations: Vec<(u64, Vec<u32>)>,
    /// What the backend is serving now. A test moves it to make a pinned request refuse.
    versions: crate::intake::PinnedVersions,
    #[cfg(test)]
    refuse_prefill: bool,
    #[cfg(test)]
    refuse_propose: bool,
    #[cfg(test)]
    contexts: Vec<(&'static str, PreparedStepContext)>,
}

impl StubBackend {
    /// The declaration this card's tests run against.
    ///
    /// `Submit` is declared with durable query and deduplication; `StateAppend` is declared with
    /// query only; and `Copy` is deliberately **not declared at all**, so the flow has a kind with
    /// no row to read and `attempt_recovery_level_is_read_per_operation_kind` has something to
    /// find.
    pub fn declared(
        model: StubModel,
        versions: crate::intake::PinnedVersions,
    ) -> StepCommitResult<Self> {
        let retention = Duration::from_secs(600);
        let recovery = AttemptRecoveryCapabilities::declare(
            vec![
                AttemptRecoveryOperationCapability::new(
                    BackendOperationKind::Submit,
                    AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
                    Some(Duration::from_secs(30)),
                    Some(Duration::from_secs(60)),
                ),
                AttemptRecoveryOperationCapability::new(
                    BackendOperationKind::StateAppend,
                    AttemptRecoveryLevel::DurableAttemptQuery,
                    Some(Duration::from_secs(30)),
                    Some(Duration::from_secs(60)),
                ),
            ],
            BackendIncarnationId::new(1).map_err(|_| StepCommitRefusal::ZeroIdentity {
                subject: "backend incarnation",
            })?,
            AttemptRecoveryDomainId::new(1).map_err(|_| StepCommitRefusal::ZeroIdentity {
                subject: "attempt recovery domain",
            })?,
            Vec::new(),
            retention,
        )
        .map_err(|_| StepCommitRefusal::BackendAnswerRefused {
            reason: "declares a recovery contract that contradicts itself",
        })?;
        Ok(Self {
            recovery,
            isolation: ExecutionIsolationCapabilities::per_slot(),
            mutation: BatchMutationCapabilities {
                safe_points: vec![BatchMutationSafePoint::CommittedSafePoint],
                active_mask: true,
                slot_remap: true,
                slot_permutation: true,
                compaction: CompactionMode::Deterministic,
                max_changes_per_step: 4,
                state_move: StateMoveSemantics::RemapOnly,
                deterministic_mutation: true,
            },
            model,
            proposal_length: 1,
            verified_length: 1,
            verification: StubVerification::PrefixOnly,
            prefilled: Vec::new(),
            proposals: Vec::new(),
            logit_requests: Vec::new(),
            continuation: Vec::new(),
            continuations: Vec::new(),
            versions,
            #[cfg(test)]
            refuse_prefill: false,
            #[cfg(test)]
            refuse_propose: false,
            #[cfg(test)]
            contexts: Vec::new(),
        })
    }

    /// The same backend, now serving `versions`. What a moved model version looks like from the
    /// flow's side.
    #[must_use]
    pub fn serving(mut self, versions: crate::intake::PinnedVersions) -> Self {
        self.versions = versions;
        self
    }

    /// The same backend, proposing `proposed` tokens per step and confirming `verified` of them.
    ///
    /// A proposal longer than what is verified is what the speculation extension point looks like
    /// from the flow's side, and it is how `only_verified_tokens_reach_commit` gets a rejected
    /// proposal to exist at all.
    #[must_use]
    pub const fn speculating(mut self, proposed: usize, verified: usize) -> Self {
        self.proposal_length = proposed;
        self.verified_length = verified;
        self
    }

    /// The same backend, answering step 18 the named way.
    ///
    /// [`StubVerification::WithTargetCorrection`] is what a speculative target looks like from the
    /// flow's side; [`StubVerification::ForgingAnAcceptedToken`] is the declared probe the prefix
    /// rule refuses.
    #[must_use]
    pub const fn verifying(mut self, verification: StubVerification) -> Self {
        self.verification = verification;
        self
    }

    /// The same backend, declaring `isolation`. A device that batches one context at a time is what
    /// makes the isolation rule observable from the flow's side.
    #[must_use]
    pub fn isolating(mut self, isolation: ExecutionIsolationCapabilities) -> Self {
        self.isolation = isolation;
        self
    }

    /// The same backend, declaring `Submit` at query-only.
    ///
    /// The default declaration answers `Submit` with query *and* dedupe, which permits the
    /// deduplicated replay recovery performs. Query-only does not, so the two declarations give
    /// recovery two different answers and the refusal has something to be about.
    pub fn querying_only(mut self) -> StepCommitResult<Self> {
        self.recovery = AttemptRecoveryCapabilities::declare(
            vec![
                AttemptRecoveryOperationCapability::new(
                    BackendOperationKind::Submit,
                    AttemptRecoveryLevel::DurableAttemptQuery,
                    Some(Duration::from_secs(30)),
                    Some(Duration::from_secs(60)),
                ),
                AttemptRecoveryOperationCapability::new(
                    BackendOperationKind::StateAppend,
                    AttemptRecoveryLevel::DurableAttemptQuery,
                    Some(Duration::from_secs(30)),
                    Some(Duration::from_secs(60)),
                ),
            ],
            BackendIncarnationId::new(1).map_err(|_| StepCommitRefusal::ZeroIdentity {
                subject: "backend incarnation",
            })?,
            AttemptRecoveryDomainId::new(1).map_err(|_| StepCommitRefusal::ZeroIdentity {
                subject: "attempt recovery domain",
            })?,
            Vec::new(),
            Duration::from_secs(600),
        )
        .map_err(|_| StepCommitRefusal::BackendAnswerRefused {
            reason: "declares a recovery contract that contradicts itself",
        })?;
        Ok(self)
    }

    /// The ranges prefilled, in order. What the chunk-to-commit count is checked against.
    #[must_use]
    pub fn prefilled(&self) -> &[(u64, u64)] {
        &self.prefilled
    }

    /// Every proposal made, including the tokens verification rejected.
    #[must_use]
    pub fn proposals(&self) -> &[(u64, Vec<u32>)] {
        &self.proposals
    }

    /// Every position step 19 read logits at, in order.
    #[must_use]
    pub fn logit_requests(&self) -> &[u64] {
        &self.logit_requests
    }

    /// Every continuation the flow handed this backend, with the position it was handed for.
    #[must_use]
    pub fn continuations(&self) -> &[(u64, Vec<u32>)] {
        &self.continuations
    }

    /// The continuation this backend is currently holding.
    #[must_use]
    pub fn continuation(&self) -> &[u32] {
        &self.continuation
    }

    #[cfg(test)]
    pub(crate) fn contexts(&self) -> &[(&'static str, PreparedStepContext)] {
        &self.contexts
    }

    #[cfg(test)]
    pub(crate) fn refusing_prefill(mut self) -> Self {
        self.refuse_prefill = true;
        self
    }

    #[cfg(test)]
    pub(crate) fn refusing_propose(mut self) -> Self {
        self.refuse_propose = true;
        self
    }
}

impl FlowBackend for StubBackend {
    fn attempt_recovery(&self) -> &AttemptRecoveryCapabilities {
        &self.recovery
    }

    fn isolation(&self) -> &ExecutionIsolationCapabilities {
        &self.isolation
    }

    fn batch_mutation(&self) -> &BatchMutationCapabilities {
        &self.mutation
    }

    fn current_versions(&self) -> &crate::intake::PinnedVersions {
        &self.versions
    }

    fn prefill_chunk(
        &mut self,
        _request: RequestId,
        from: u64,
        to: u64,
        _context: &PreparedStepContext,
    ) -> StepCommitResult<()> {
        #[cfg(test)]
        self.contexts.push(("prefill", _context.clone()));
        #[cfg(test)]
        if self.refuse_prefill {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "the stub refused prefill execution",
            });
        }
        if to <= from {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "was asked to prefill an empty range",
            });
        }
        self.prefilled.push((from, to));
        Ok(())
    }

    fn propose(
        &mut self,
        _request: RequestId,
        position: u64,
        _continuation: &[u32],
        _context: &PreparedStepContext,
    ) -> StepCommitResult<Vec<u32>> {
        #[cfg(test)]
        self.contexts.push(("propose", _context.clone()));
        #[cfg(test)]
        if self.refuse_propose {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "the stub refused proposal execution",
            });
        }
        let mut proposed = Vec::new();
        for offset in 0..self.proposal_length as u64 {
            let Some(token) = self.model.token_at(position.saturating_add(offset)) else {
                break;
            };
            proposed.push(token);
        }
        if proposed.is_empty() {
            proposed.push(self.model.token_for(position));
        }
        self.proposals.push((position, proposed.clone()));
        Ok(proposed)
    }

    fn verify(
        &mut self,
        _request: RequestId,
        position: u64,
        proposed: &[u32],
        _context: &PreparedStepContext,
    ) -> StepCommitResult<VerifiedProposal> {
        #[cfg(test)]
        self.contexts.push(("verify", _context.clone()));
        let keep = self.verified_length.min(proposed.len());
        let mut accepted = proposed.get(..keep).unwrap_or_default().to_vec();
        match self.verification {
            StubVerification::PrefixOnly => Ok(VerifiedProposal::accepting(accepted)),
            StubVerification::WithTargetCorrection => {
                // The target's own token for the position after the prefix — the same one its
                // forward pass over the draft would have produced, which is why it comes from the
                // model rather than being invented here.
                let correction = self.model.token_for(position.saturating_add(keep as u64));
                Ok(VerifiedProposal::corrected(accepted, correction))
            }
            StubVerification::ForgingAnAcceptedToken => {
                // The declared probe. A token that is not in the proposal is appended to the
                // **accepted** part, where the prefix rule applies and must refuse it.
                let forged = proposed
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1)
                    .min(self.model.vocabulary().end_of_sequence());
                accepted.push(forged);
                Ok(VerifiedProposal::accepting(accepted))
            }
        }
    }

    /// The stub keeps a continuation, so this is where the argument earns its place.
    ///
    /// Two checks, and they are the two a device with a key/value cache would fail at: the
    /// continuation has to be exactly as long as the position it precedes, and it has to continue
    /// what the backend was last told rather than jump. A flow that lost a token between step 19
    /// and here is refused instead of being answered from a state nothing chose.
    fn logits(
        &mut self,
        _request: RequestId,
        position: u64,
        continuation: &[u32],
        _context: &PreparedStepContext,
    ) -> StepCommitResult<StepLogits> {
        #[cfg(test)]
        self.contexts.push(("logits", _context.clone()));
        if continuation.len() as u64 != position {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "was handed a continuation whose length is not the position it precedes",
            });
        }
        // A real cache truncates to the continuation here; the stub holds the tokens, so it copies
        // them. Either way the pass that follows runs over what the flow said and nothing else.
        self.continuation.clear();
        self.continuation.extend_from_slice(continuation);
        self.continuations.push((position, continuation.to_vec()));
        let peak = self.model.token_for(position);
        let mut values = Vec::with_capacity(self.model.vocabulary().len());
        for token in 0..self.model.vocabulary().len() {
            values.push(StubModel::BASE_LOGIT - StubModel::LOGIT_STEP * token as f32);
        }
        let slot =
            values
                .get_mut(peak as usize)
                .ok_or(StepCommitRefusal::BackendAnswerRefused {
                    reason: "names a peak token the vocabulary does not hold",
                })?;
        *slot = StubModel::BASE_LOGIT + StubModel::PEAK_MARGIN;
        self.logit_requests.push(position);
        StepLogits::of(values)
    }

    fn piece(&self, token: u32) -> StepCommitResult<TokenPiece> {
        self.model.vocabulary().piece(token)
    }

    fn is_end_of_sequence(&self, token: u32) -> bool {
        token == self.model.vocabulary().end_of_sequence()
    }
}
