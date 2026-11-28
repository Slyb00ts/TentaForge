// =============================================================================
// File: state.rs
// Description: The decode state speculation actually mutates — blocks, version, generator, outbox
//              and constraint — and the rollback that puts it back.
// Example: let safe_point = state.safe_point()?; state.rollback_to(&safe_point)?;
// =============================================================================

//! A rollback test that observes a flag saying the rollback happened proves nothing. So this state
//! is one a rollback has to do real work on:
//!
//! - drafting **appends blocks**. [`StateBlock`] is the KV analogue: one block per position, with
//!   the position and token in its digest. A draft that is not rolled back leaves them behind and
//!   every digest downstream changes.
//! - the constraint **advances**, and [`tenta_structured_output::TokenConstraint`] has no fork and
//!   no restore. So rolling it back is a rebuild from its factory followed by a replay of the
//!   committed tokens — real work, and [`DecodeState::rollback_to`] checks afterwards that the
//!   constraint has consumed exactly as many tokens as are committed.
//! - the generator is put back on the slot of the next committed position, which under
//!   [`crate::rng::SpeculationRngPolicy`] is where it would have been had nothing speculated.
//!
//! ## Two digests, on purpose
//!
//! [`DecodeState::logical_digest`] covers what chapter 21.2 calls the logical state: committed
//! tokens, `StateVersion`, generator, outbox and constraint. [`DecodeState::physical_digest`] also
//! covers the blocks and the representation generation. A rollback restores the first **exactly**
//! and moves the representation generation *forward*, because a generation counter that went
//! backwards would be a counter a stale writer could reuse — chapter 17 is explicit that a rollback
//! removes uncommitted blocks rather than rewinding a published generation.

use crate::error::{SpeculationRefusal, SpeculationResult};
use crate::rng::SpeculationRngPolicy;
use tenta_core_types::{ContentHash, SchemaId, StateVersion};
use tenta_processors::LogicalRng;
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{Checkpoint, CheckpointKind, OutputSequence, TokenId};
use tenta_structured_output::{
    ConstraintSnapshot, GenerationState, GrammarLimits, TokenConstraint, VocabularySize,
};

/// The schema version of this crate's state encoding.
pub const DECODE_STATE_SCHEMA_VERSION: u32 = 1;

/// One position's state block. The thing a draft appends and a rollback removes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateBlock {
    position: u64,
    token: TokenId,
    committed: bool,
}

impl StateBlock {
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.token
    }

    /// Whether a commit published this block, or a draft merely appended it.
    #[must_use]
    pub const fn is_committed(&self) -> bool {
        self.committed
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.position);
        writer.u32(self.token.get());
        writer.u32(u32::from(self.committed));
    }
}

/// One commit's outbox record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutboxRecord {
    sequence: OutputSequence,
    tokens: Vec<TokenId>,
}

impl OutboxRecord {
    #[must_use]
    pub const fn sequence(&self) -> OutputSequence {
        self.sequence
    }

    #[must_use]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }
}

/// Builds the request's constraint from scratch.
///
/// A closure and not a `ConstraintSpec` because compiling one needs a vocabulary, and the
/// vocabulary a real request carries is a tokenizer's rather than anything this crate can name.
/// Rolling a constraint back is `factory()` followed by a replay, so the factory has to produce a
/// constraint in its starting position every time it is called.
pub struct ConstraintFactory {
    build: Box<dyn Fn() -> SpeculationResult<Box<dyn TokenConstraint>> + Send>,
}

impl ConstraintFactory {
    #[must_use]
    pub fn new(build: Box<dyn Fn() -> SpeculationResult<Box<dyn TokenConstraint>> + Send>) -> Self {
        Self { build }
    }

    pub fn build(&self) -> SpeculationResult<Box<dyn TokenConstraint>> {
        (self.build)()
    }
}

/// Where a cycle may return to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculationSafePoint {
    position: u64,
    version: StateVersion,
    blocks: usize,
    rng_counter: u64,
    outbox: usize,
    logical: ContentHash,
    /// **The blocks this point names, by content and not by count.**
    ///
    /// Added 2026-09-05. The guard at the end of `rollback_to` compared `logical_digest`, which
    /// does not cover blocks — they live in `physical_digest` — so the promise written beside that
    /// guard ("a field someone adds and forgets to restore fails here") did not hold for the block
    /// vector. A count would only have caught a truncation to the wrong length; this catches a
    /// block whose contents came back changed.
    blocks_digest: ContentHash,
}

impl SpeculationSafePoint {
    /// How many tokens are committed at this point.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    /// How many state blocks the commit published.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        self.blocks
    }

    #[must_use]
    pub const fn rng_counter(&self) -> u64 {
        self.rng_counter
    }

    /// How many outbox records exist. The *"empty outbox increment"* a rollback has to leave.
    #[must_use]
    pub const fn outbox(&self) -> usize {
        self.outbox
    }

    /// The digest of the block vector this point names. See the field.
    #[must_use]
    pub const fn blocks_digest(&self) -> &ContentHash {
        &self.blocks_digest
    }

    #[must_use]
    pub const fn logical_digest(&self) -> &ContentHash {
        &self.logical
    }
}

/// The decode state of one request.
pub struct DecodeState {
    prompt: Vec<TokenId>,
    committed: Vec<TokenId>,
    blocks: Vec<StateBlock>,
    version: StateVersion,
    representation: u64,
    rng: LogicalRng,
    outbox: Vec<OutboxRecord>,
    constraint: Option<Box<dyn TokenConstraint>>,
    factory: Option<ConstraintFactory>,
    generation: GenerationState,
    limits: GrammarLimits,
    vocabulary: VocabularySize,
}

impl DecodeState {
    /// Opens the state after a prefill: the prompt's blocks exist and nothing is generated.
    pub fn open(
        prompt: Vec<TokenId>,
        vocabulary: VocabularySize,
        rng: LogicalRng,
        factory: Option<ConstraintFactory>,
        limits: GrammarLimits,
    ) -> SpeculationResult<Self> {
        for token in &prompt {
            vocabulary.admit(*token)?;
        }
        let blocks = prompt
            .iter()
            .enumerate()
            .map(|(index, token)| StateBlock {
                position: index as u64,
                token: *token,
                committed: true,
            })
            .collect();
        let constraint = match &factory {
            None => None,
            Some(factory) => Some(factory.build()?),
        };
        Ok(Self {
            prompt,
            committed: Vec::new(),
            blocks,
            version: StateVersion::initial(),
            representation: 0,
            rng,
            outbox: Vec::new(),
            constraint,
            factory,
            generation: GenerationState::start(vocabulary),
            limits,
            vocabulary,
        })
    }

    /// **Opens the state at a position a previous run reached, from the tokens it committed.**
    ///
    /// The state a resume needs, and until 2026-09-05 there was no way to build it: [`Self::open`]
    /// is the only constructor and it always starts at position zero, while the only mutator of the
    /// committed vector is [`Self::commit`], which a caller reaches solely through
    /// `SpeculationSession::cycle` — and that needs a target model. So a `SpeculationCheckpoint`
    /// taken at position ten could only be restored by *recomputing* ten cycles, which is not a
    /// resume; the crate declared a snapshot "sufficient to reproduce an identical sequence of
    /// proposals after preemption" (chapter 25) and could not honour it. A critic proved the gap by
    /// gutting `SpeculationSession::restore` to nothing and watching the whole suite pass.
    ///
    /// No target model is involved and none is needed: committing a **known** token sequence only
    /// advances the constraint, the generation state, the blocks, the version and the outbox — all
    /// of which are functions of the tokens. The generator is seeked to the slot of the next
    /// position, which the consumption rule makes a function of the position and of nothing else.
    ///
    /// The caller supplies the tokens because they are the flow's: `DecodeStepPayload` carries them
    /// beside this crate's checkpoint, so a resume replays the committed prefix and then hands the
    /// speculators back their state.
    ///
    /// # What this does **not** reconstruct, and why it cannot
    ///
    /// **The `StateVersion` and the outbox's record boundaries.** A run commits tokens in groups —
    /// a speculated step commits several at once, an unspeculated one commits one — and publishes
    /// one version and one outbox record per **commit**, not per token. A token list does not carry
    /// where those boundaries fell, so no reading of it can put them back: committing the prefix in
    /// one call gives one version and one record, committing token by token gives `n` of each, and
    /// a real run gives some third number nobody can recover from the tokens alone.
    ///
    /// This is not a gap to be closed here. Both quantities belong to the flow: `StepCommit` owns
    /// the version it published and the outbox it appended, and a resume restores them from the
    /// commit record, not from this crate. What a token list **does** determine — the committed
    /// vector, the blocks, the constraint, the generation state and the generator's slot — is what
    /// this function reconstructs, and `a_resume_reconstructs_what_the_tokens_determine_and_says_so`
    /// pins both halves so a caller cannot mistake one for the other.
    ///
    /// The speculation checkpoint is unaffected: it is a function of the position and the providers'
    /// own state, and neither reads the version or the outbox.
    ///
    /// **The representation generation is an argument for the same reason and a stricter one.** It
    /// is not derivable from the tokens either, and unlike the version it may not simply start
    /// over: this module's own note says a generation counter that went backwards is one a stale
    /// writer could reuse, and chapter 17 forbids it. So the caller names it from the commit
    /// record, and a value below the number of commits being replayed is refused rather than
    /// accepted.
    /// Takes an already-[`open`](Self::open)ed state rather than `open`'s six arguments, which is
    /// also what the shape says: a resume **is** an open followed by a replay, and writing it that
    /// way keeps this function about the replay.
    pub fn resume(
        opened: Self,
        committed: &[TokenId],
        slots: &SpeculationRngPolicy,
        representation: u64,
    ) -> SpeculationResult<Self> {
        let mut state = opened;
        let vocabulary = state.vocabulary;
        for token in committed {
            vocabulary.admit(*token)?;
        }
        if !committed.is_empty() {
            state.commit(committed, 0)?;
        }
        let position = state.position();
        slots.settle(&mut state.rng, position)?;
        // **The representation generation continues forward and is never restarted.**
        //
        // The module note above states the rule: a counter that went backwards is a counter a
        // stale writer could reuse, and chapter 17 forbids it. The first version of this function
        // broke it — a state resumed after four cycles came back at generation `1` against the
        // original's `4` — which is why the counter is an argument rather than a fresh start. It
        // comes from the commit record, like the version and the outbox.
        //
        // **The only bound this function can check is that it has advanced at all**, and the
        // second version of this guard got that wrong in a way worth writing down: it refused a
        // generation below the *number of tokens* being replayed. The counter does not count
        // tokens. [`Self::advance_representation`] is called once per **draft** and once per
        // **rollback**, so a run whose speculation commits three tokens a cycle stands at
        // generation four with twelve tokens committed — and that guard would have refused the
        // legitimate resume it was added to protect. A state that has committed anything has
        // advanced at least once; below that is the only reading the tokens support.
        if representation == 0 && !committed.is_empty() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "names a representation generation of zero over a committed prefix",
            });
        }
        state.representation = representation;
        Ok(state)
    }

    /// The generation position of the next token.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.committed.len() as u64
    }

    #[must_use]
    pub fn committed(&self) -> &[TokenId] {
        &self.committed
    }

    #[must_use]
    pub fn prompt(&self) -> &[TokenId] {
        &self.prompt
    }

    /// The prompt followed by everything committed. What the sampler's penalties read.
    #[must_use]
    pub fn history(&self) -> Vec<TokenId> {
        let mut history = self.prompt.clone();
        history.extend_from_slice(&self.committed);
        history
    }

    #[must_use]
    pub fn blocks(&self) -> &[StateBlock] {
        &self.blocks
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    /// The representation generation. Monotonic: a draft moves it and so does a rollback.
    #[must_use]
    pub const fn representation_generation(&self) -> u64 {
        self.representation
    }

    #[must_use]
    pub const fn rng(&self) -> LogicalRng {
        self.rng
    }

    #[must_use]
    pub fn outbox(&self) -> &[OutboxRecord] {
        &self.outbox
    }

    #[must_use]
    pub const fn generation_state(&self) -> &GenerationState {
        &self.generation
    }

    #[must_use]
    pub const fn limits(&self) -> &GrammarLimits {
        &self.limits
    }

    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.vocabulary
    }

    /// The request's constraint, if it has one.
    pub fn constraint_mut(&mut self) -> Option<&mut (dyn TokenConstraint + '_)> {
        match &mut self.constraint {
            None => None,
            Some(constraint) => Some(&mut **constraint),
        }
    }

    /// The constraint's position, as the decode commit stores it.
    pub fn constraint_snapshot(&self) -> SpeculationResult<Option<ConstraintSnapshot>> {
        match &self.constraint {
            None => Ok(None),
            Some(constraint) => Ok(Some(constraint.snapshot()?)),
        }
    }

    /// Takes a safe point. Refused while draft blocks are outstanding: a safe point is a committed
    /// point, and one taken over a half-drafted state would be a point nothing could return to.
    pub fn safe_point(&self) -> SpeculationResult<SpeculationSafePoint> {
        if self.draft_blocks() != 0 {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "would be taken over uncommitted draft blocks",
            });
        }
        Ok(SpeculationSafePoint {
            position: self.position(),
            version: self.version,
            blocks: self.blocks.len(),
            rng_counter: self.rng.counter(),
            outbox: self.outbox.len(),
            logical: self.logical_digest()?,
            blocks_digest: Self::digest_of_blocks(&self.blocks)?,
        })
    }

    /// How many blocks no commit has published.
    #[must_use]
    pub fn draft_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|block| !block.is_committed())
            .count()
    }

    /// Appends the draft's blocks. This is the mutation a rollback has to undo.
    pub fn append_draft(&mut self, tokens: &[TokenId]) -> SpeculationResult<()> {
        for token in tokens {
            self.vocabulary.admit(*token)?;
        }
        for token in tokens {
            let position = self.blocks.len() as u64;
            self.blocks.push(StateBlock {
                position,
                token: *token,
                committed: false,
            });
        }
        if !tokens.is_empty() {
            self.advance_representation()?;
        }
        Ok(())
    }

    /// Commits `tokens`, publishing the next `StateVersion` and one outbox record.
    ///
    /// `constraint_advanced` is how many of them the verification already fed to the constraint.
    /// The rest are fed here, and the alignment check afterwards is what stops the two from drifting
    /// apart: after any commit the constraint has consumed exactly as many tokens as are committed.
    pub fn commit(
        &mut self,
        tokens: &[TokenId],
        constraint_advanced: usize,
    ) -> SpeculationResult<StateVersion> {
        if constraint_advanced > tokens.len() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "claims the constraint advanced past the tokens being committed",
            });
        }
        let committed_blocks = self.blocks.len() - self.draft_blocks();
        // Every draft block goes, including the ones whose token was accepted: a commit publishes
        // the blocks of exactly the tokens it commits, so the state after a step that speculated is
        // block for block the state after a step that did not. Leaving an accepted draft block in
        // place would be the same value by a different route, and the two routes would have to keep
        // agreeing for ever.
        self.blocks.truncate(committed_blocks);
        for (offset, token) in tokens.iter().enumerate() {
            self.blocks.push(StateBlock {
                position: (committed_blocks + offset) as u64,
                token: *token,
                committed: true,
            });
        }
        for (offset, token) in tokens.iter().enumerate() {
            self.committed.push(*token);
            self.generation.commit(*token, &self.limits)?;
            if offset >= constraint_advanced
                && let Some(constraint) = self.constraint.as_deref_mut()
            {
                constraint.update(*token)?;
            }
        }
        if !tokens.is_empty() {
            self.version = self.version.successor()?;
            let sequence = OutputSequence::new(self.outbox.len() as u64 + 1)?;
            self.outbox.push(OutboxRecord {
                sequence,
                tokens: tokens.to_vec(),
            });
            self.advance_representation()?;
        }
        self.check_constraint_alignment()?;
        Ok(self.version)
    }

    /// Puts the generator on the slot of the next position to be generated.
    pub fn settle_rng(&mut self, policy: &SpeculationRngPolicy) -> SpeculationResult<()> {
        let position = self.position();
        policy.settle(&mut self.rng, position)
    }

    /// Returns the state to a safe point.
    ///
    /// Every part of the logical state is restored and the check at the end is not decoration: it
    /// recomputes the logical digest and refuses if it is not the one the safe point recorded, so a
    /// field somebody adds later and forgets to restore fails here rather than in a token sequence
    /// three steps on.
    pub fn rollback_to(&mut self, safe_point: &SpeculationSafePoint) -> SpeculationResult<()> {
        let position = usize::try_from(safe_point.position()).map_err(|_| {
            SpeculationRefusal::ForeignSafePoint {
                reason: "names a position this platform cannot index",
            }
        })?;
        if position > self.committed.len() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "is ahead of the state it is rolling back",
            });
        }
        if safe_point.blocks() > self.blocks.len() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "names more blocks than the state has",
            });
        }
        if safe_point.outbox() > self.outbox.len() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "names more outbox records than the state has",
            });
        }
        self.committed.truncate(position);
        self.blocks.truncate(safe_point.blocks());
        self.outbox.truncate(safe_point.outbox());
        self.version = safe_point.version();
        self.rng.seek(safe_point.rng_counter());

        self.generation = GenerationState::start(self.vocabulary);
        for token in &self.committed {
            self.generation.commit(*token, &self.limits)?;
        }
        if let Some(factory) = &self.factory {
            // The replay walks the *same* mask-then-commit sequence the original run walked.
            // `RecognizerConstraint::update` refuses a token its own last mask did not allow, so a
            // replay that only called `update` would be refused at the first token — and would also
            // be a different walk from the one it is restoring.
            let mut rebuilt = factory.build()?;
            let mut replayed = GenerationState::start(self.vocabulary);
            for token in &self.committed {
                rebuilt.allowed_tokens(&replayed)?;
                rebuilt.update(*token)?;
                replayed.commit(*token, &self.limits)?;
            }
            self.constraint = Some(rebuilt);
        }
        // Forward, never back. Rolling a generation counter backwards is how a stale writer's
        // publication becomes indistinguishable from a fresh one.
        self.advance_representation()?;
        self.check_constraint_alignment()?;

        if self.logical_digest()? != *safe_point.logical_digest() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "does not describe this state after the rollback",
            });
        }
        // **And the blocks, which `logical_digest` does not cover.** They are in `physical_digest`,
        // together with the representation generation — which rollback deliberately moves forward,
        // so the physical digest cannot be compared whole. The block half can, and until
        // 2026-09-05 nothing did: the guard above promised that a forgotten field fails here and
        // for the block vector that promise was empty.
        if Self::digest_of_blocks(&self.blocks)? != *safe_point.blocks_digest() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "leaves blocks that are not the blocks it names",
            });
        }
        Ok(())
    }

    /// The logical state: committed tokens, version, generator, outbox and constraint.
    pub fn logical_digest(&self) -> SpeculationResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(DECODE_STATE_SCHEMA_VERSION);
        writer.list(self.prompt.len());
        for token in &self.prompt {
            writer.u32(token.get());
        }
        writer.list(self.committed.len());
        for token in &self.committed {
            writer.u32(token.get());
        }
        writer.u64(self.version.get());
        writer.bytes(&self.rng.checkpoint_body());
        writer.list(self.outbox.len());
        for record in &self.outbox {
            writer.u64(record.sequence().get());
            writer.list(record.tokens().len());
            for token in record.tokens() {
                writer.u32(token.get());
            }
        }
        match self.constraint_snapshot()? {
            None => writer.list(0),
            Some(snapshot) => {
                writer.list(1);
                writer.digest(&snapshot.digest()?);
            }
        }
        let domain = SchemaId::new("speculation-logical-state", DECODE_STATE_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The generated answer: the committed tokens, the stream the outbox carries and the machines
    /// that produced them.
    ///
    /// Deliberately **not** the `StateVersion` and **not** the outbox record boundaries. Speculation
    /// commits several tokens in one step, so a run that speculated reaches the same tokens in
    /// fewer commits and fewer outbox records than one that did not. That difference is the point
    /// of speculation; a comparison that called it a divergence would be measuring the number of
    /// steps and calling it the answer. What must not differ is here.
    pub fn answer_digest(&self) -> SpeculationResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(DECODE_STATE_SCHEMA_VERSION);
        writer.list(self.prompt.len());
        for token in &self.prompt {
            writer.u32(token.get());
        }
        writer.list(self.committed.len());
        for token in &self.committed {
            writer.u32(token.get());
        }
        let emitted: Vec<TokenId> = self
            .outbox
            .iter()
            .flat_map(|record| record.tokens().iter().copied())
            .collect();
        writer.list(emitted.len());
        for token in &emitted {
            writer.u32(token.get());
        }
        writer.bytes(&self.rng.checkpoint_body());
        match self.constraint_snapshot()? {
            None => writer.list(0),
            Some(snapshot) => {
                writer.list(1);
                writer.digest(&snapshot.digest()?);
            }
        }
        let domain = SchemaId::new("speculation-answer", DECODE_STATE_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The blocks alone, so a safe point can name them by content and a rollback can be checked
    /// against that without dragging in the representation generation it deliberately advances.
    fn digest_of_blocks(blocks: &[StateBlock]) -> SpeculationResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.list(blocks.len());
        for block in blocks {
            block.write_canonical(&mut writer);
        }
        let domain = SchemaId::new("speculation-state-blocks", DECODE_STATE_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The logical state plus the blocks and the representation generation.
    pub fn physical_digest(&self) -> SpeculationResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.digest(&self.logical_digest()?);
        writer.u64(self.representation);
        writer.list(self.blocks.len());
        for block in &self.blocks {
            block.write_canonical(&mut writer);
        }
        let domain = SchemaId::new("speculation-physical-state", DECODE_STATE_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The generator checkpoint of a decode commit.
    pub fn rng_checkpoint(&self) -> SpeculationResult<Checkpoint> {
        Ok(self.rng.checkpoint()?)
    }

    /// The constraint checkpoint of a decode commit.
    ///
    /// A request with no constraint still fills the slot, with the digest of an absent constraint —
    /// [`tenta_request_runtime::DecodeStepPayload`] has a slot per checkpoint kind and there is no
    /// legal commit that leaves one out.
    pub fn constraint_checkpoint(&self) -> SpeculationResult<Checkpoint> {
        match self.constraint_snapshot()? {
            Some(snapshot) => Ok(snapshot.checkpoint()?),
            None => {
                let mut writer = CanonicalWriter::new();
                writer.u32(DECODE_STATE_SCHEMA_VERSION);
                writer.list(0);
                let domain =
                    SchemaId::new("speculation-absent-constraint", DECODE_STATE_SCHEMA_VERSION)?;
                Ok(Checkpoint::new(
                    CheckpointKind::Constraint,
                    writer.hash(domain)?,
                ))
            }
        }
    }

    fn advance_representation(&mut self) -> SpeculationResult<()> {
        self.representation =
            self.representation
                .checked_add(1)
                .ok_or(SpeculationRefusal::ArithmeticOverflow {
                    subject: "the representation generation",
                })?;
        Ok(())
    }

    fn check_constraint_alignment(&self) -> SpeculationResult<()> {
        let Some(constraint) = &self.constraint else {
            return Ok(());
        };
        let consumed = constraint.snapshot()?.consumed() as usize;
        if consumed != self.committed.len() {
            return Err(SpeculationRefusal::ForeignSafePoint {
                reason: "left the constraint at a different position from the committed tokens",
            });
        }
        Ok(())
    }
}
