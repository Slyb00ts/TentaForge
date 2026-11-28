// =============================================================================
// File: policy.rs
// Description: Selector to profile, in an order that gives exactly one answer. Priority decides,
//              and a tie-break decides the ties.
// Example: policy.resolve(&context)?
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::instance::{StateEncodingInstance, StateEncodingInstanceId};
use crate::encoding::map::{EncodingSpan, EncodingSpanKey, ResolvedStateEncodingMap};
use crate::encoding::profile::StateEncodingProfileRef;
use crate::encoding::schema::{SelectorKind, StateEncodingSchema};
use crate::error::{StateRefusal, StateResult};
use crate::identity::StateRange;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;

/// What a rule matches on.
///
/// The six selectors of chapter 17.3. A rule may name several: a rule for "layer 3, heads 0–7,
/// blocks older than 512 positions" is one rule with three selectors, not three rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateEncodingSelector {
    component: Option<String>,
    layer: Option<u32>,
    head: Option<u32>,
    token_range: Option<StateRange>,
    block: Option<u64>,
    /// The minimum age, in positions, for this rule to apply. Age is what makes a policy able to
    /// say "old blocks get the cheaper encoding" — the single most common reason state encoding
    /// differs from weight quantization at all.
    minimum_age: Option<u64>,
}

impl StateEncodingSelector {
    #[must_use]
    pub fn everything() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_component(mut self, component: &str) -> Self {
        self.component = Some(component.to_owned());
        self
    }

    #[must_use]
    pub const fn with_layer(mut self, layer: u32) -> Self {
        self.layer = Some(layer);
        self
    }

    #[must_use]
    pub const fn with_head(mut self, head: u32) -> Self {
        self.head = Some(head);
        self
    }

    #[must_use]
    pub const fn with_token_range(mut self, range: StateRange) -> Self {
        self.token_range = Some(range);
        self
    }

    #[must_use]
    pub const fn with_block(mut self, block: u64) -> Self {
        self.block = Some(block);
        self
    }

    #[must_use]
    pub const fn with_minimum_age(mut self, age: u64) -> Self {
        self.minimum_age = Some(age);
        self
    }

    /// Which selector kinds this rule uses, for the schema check.
    #[must_use]
    pub fn kinds(&self) -> Vec<SelectorKind> {
        let mut kinds = Vec::new();
        if self.component.is_some() {
            kinds.push(SelectorKind::Component);
        }
        if self.layer.is_some() {
            kinds.push(SelectorKind::Layer);
        }
        if self.head.is_some() {
            kinds.push(SelectorKind::Head);
        }
        if self.token_range.is_some() {
            kinds.push(SelectorKind::TokenRange);
        }
        if self.block.is_some() {
            kinds.push(SelectorKind::Block);
        }
        if self.minimum_age.is_some() {
            kinds.push(SelectorKind::Age);
        }
        kinds
    }

    /// Writes the selector into the canonical body, one presence tag per optional field.
    ///
    /// Until 2026-08-25 this encoded absence as a sentinel value: `""` for `component`,
    /// `u64::MAX` for the four numeric dimensions. Four of the six sentinels are reachable
    /// values — `with_component("")` is unvalidated, `StateRange::of(u64::MAX, u64::MAX)` is
    /// legal, and `with_block`/`with_minimum_age` take any `u64` — so `everything()` and
    /// `everything().with_block(u64::MAX)` produced the **same bytes**. They are not the same
    /// rule: the first matches every context, the second matches none, and `kinds()` and
    /// `MostSpecific` count them differently. A policy edit that narrowed a catch-all rule into
    /// a dead one therefore produced a byte-identical canonical hash, which is the exact edit
    /// [`StateEncodingPolicy::canonical_hash`] exists to catch.
    ///
    /// `layer` and `head` never collided, but only because they are `u32` widened through
    /// `u64::from`, so `u64::MAX` was out of their reach. That is luck of a field width, not a
    /// property, and it would have gone away silently the day either is widened. They are tagged
    /// here with the other four so the trap closes with them.
    ///
    /// The discipline is the one `encoding/map.rs` already uses for its optional policy
    /// reference: a tag that is written whether or not a value follows.
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text("selector");
        Self::encode_optional_text(writer, self.component.as_deref());
        Self::encode_optional_u64(writer, self.layer.map(u64::from));
        Self::encode_optional_u64(writer, self.head.map(u64::from));
        match self.token_range {
            Some(range) => {
                writer.text("some");
                writer.u64(range.start());
                writer.u64(range.end());
            }
            None => writer.text("none"),
        }
        Self::encode_optional_u64(writer, self.block);
        Self::encode_optional_u64(writer, self.minimum_age);
    }

    /// One tag, then the value if there is one. The tag is what makes `None` unspellable by any
    /// inhabitant of the value type.
    fn encode_optional_u64(writer: &mut CanonicalWriter, value: Option<u64>) {
        match value {
            Some(value) => {
                writer.text("some");
                writer.u64(value);
            }
            None => writer.text("none"),
        }
    }

    fn encode_optional_text(writer: &mut CanonicalWriter, value: Option<&str>) {
        match value {
            Some(value) => {
                writer.text("some");
                writer.text(value);
            }
            None => writer.text("none"),
        }
    }

    /// Whether this selector matches a context. An unset field matches anything.
    #[must_use]
    pub fn matches(&self, context: &StateSelectorContext) -> bool {
        if let Some(component) = &self.component
            && context.component != *component
        {
            return false;
        }
        if let Some(layer) = self.layer
            && context.layer != layer
        {
            return false;
        }
        if let Some(head) = self.head
            && context.head != head
        {
            return false;
        }
        if let Some(range) = self.token_range
            && (context.position < range.start() || context.position >= range.end())
        {
            return false;
        }
        if let Some(block) = self.block
            && context.block != block
        {
            return false;
        }
        if let Some(age) = self.minimum_age
            && context.age < age
        {
            return false;
        }
        true
    }
}

/// What a policy is being asked about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateSelectorContext {
    pub component: String,
    pub layer: u32,
    pub head: u32,
    pub position: u64,
    pub block: u64,
    /// How many positions have been appended since this one. What makes a block "old".
    pub age: u64,
}

/// What a rule resolves to.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolicyTarget {
    /// A profile, to be instantiated per representation.
    Profile(StateEncodingProfileRef),
    /// A specific instance, already resolved.
    Instance(StateEncodingInstanceId),
}

/// How two rules of equal priority are ordered.
///
/// It exists because "exactly one result" has to survive a policy somebody edits: two rules that
/// both match at the same priority is a configuration mistake, and the tie-break says which way it
/// resolves rather than leaving it to the order a file happened to be written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TieBreak {
    /// The rule declared first wins.
    FirstDeclared,
    /// The rule with the most selectors wins — the more specific one.
    MostSpecific,
    /// Neither: a tie is a refusal, which is the right answer for a policy that must be unambiguous.
    Refuse,
}

/// One rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyRule {
    selector: StateEncodingSelector,
    target: PolicyTarget,
    priority: u32,
}

impl PolicyRule {
    #[must_use]
    pub const fn new(selector: StateEncodingSelector, target: PolicyTarget, priority: u32) -> Self {
        Self {
            selector,
            target,
            priority,
        }
    }

    #[must_use]
    pub const fn selector(&self) -> &StateEncodingSelector {
        &self.selector
    }

    #[must_use]
    pub const fn target(&self) -> &PolicyTarget {
        &self.target
    }

    #[must_use]
    pub const fn priority(&self) -> u32 {
        self.priority
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text("policy-rule");
        writer.u32(self.priority);
        self.selector.encode(writer);
        match &self.target {
            PolicyTarget::Profile(profile) => {
                writer.text("profile");
                writer.text(profile.name());
                writer.u32(profile.version());
                writer.digest(profile.body_hash());
            }
            PolicyTarget::Instance(instance) => {
                writer.text("instance");
                writer.digest(instance.hash());
            }
        }
    }
}

/// The identity of a policy, separate from its version and its body.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateEncodingPolicyId(String);

impl StateEncodingPolicyId {
    /// A policy identity, refusing an empty name: an unnamed policy cannot be cited by a map.
    pub fn new(name: &str) -> StateResult<Self> {
        if name.is_empty() {
            return Err(StateRefusal::ZeroIdentity {
                subject: "StateEncodingPolicyId",
            });
        }
        Ok(Self(name.to_owned()))
    }

    #[must_use]
    pub fn get(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for StateEncodingPolicyId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// What a resolved map cites as the policy it was produced under.
///
/// Identity, version and the canonical hash of the body, all three. "Versioned" with nothing that
/// compares versions is a word: a policy edit that changes the answer would otherwise produce a map
/// indistinguishable from one made under the old rules. The hash is what catches the edit that
/// forgot to move the version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingPolicyRef {
    id: StateEncodingPolicyId,
    version: u32,
    canonical_hash: ContentHash,
}

impl StateEncodingPolicyRef {
    #[must_use]
    pub const fn id(&self) -> &StateEncodingPolicyId {
        &self.id
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.id.get());
        writer.u32(self.version);
        writer.digest(&self.canonical_hash);
    }
}

impl fmt::Display for StateEncodingPolicyRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} v{}", self.id, self.version)
    }
}

/// A versioned, ordered set of rules that gives exactly one answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingPolicy {
    id: StateEncodingPolicyId,
    version: u32,
    rules: Vec<PolicyRule>,
    tie_break: TieBreak,
}

impl StateEncodingPolicy {
    /// Builds a policy and checks every rule's selectors against the schema.
    ///
    /// A rule selecting on something the schema does not admit is refused here. The alternative —
    /// ignoring the selector — would silently widen the rule to everything it did not mean.
    pub fn new(
        id: StateEncodingPolicyId,
        version: u32,
        rules: Vec<PolicyRule>,
        tie_break: TieBreak,
        schema: &StateEncodingSchema,
    ) -> StateResult<Self> {
        if version == 0 {
            return Err(StateRefusal::ZeroIdentity {
                subject: "StateEncodingPolicy version",
            });
        }
        for rule in &rules {
            for kind in rule.selector().kinds() {
                if !schema.admits_selector(kind) {
                    return Err(StateRefusal::SelectorNotAdmittedBySchema { selector: kind });
                }
            }
        }
        Ok(Self {
            id,
            version,
            rules,
            tie_break,
        })
    }

    #[must_use]
    pub const fn id(&self) -> &StateEncodingPolicyId {
        &self.id
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// The canonical hash of the policy's body: every rule, in order, with its selectors, target
    /// and priority, plus the tie-break.
    pub fn canonical_hash(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-encoding-policy");
        writer.text(self.id.get());
        writer.u32(self.version);
        writer.text(match self.tie_break {
            TieBreak::FirstDeclared => "first-declared",
            TieBreak::MostSpecific => "most-specific",
            TieBreak::Refuse => "refuse",
        });
        writer.u64(self.rules.len() as u64);
        for rule in &self.rules {
            rule.encode(&mut writer);
        }
        // Version 2 since 2026-08-25: the selector body gained a presence tag per optional
        // field, so bodies written under version 1 are a different format, not a different
        // value. Domain separation is only honest if the version moves with the format.
        writer.hash(crate::canonical::schema("state-encoding-policy", 2)?)
    }

    /// How a map cites this policy.
    pub fn reference(&self) -> StateResult<StateEncodingPolicyRef> {
        Ok(StateEncodingPolicyRef {
            id: self.id.clone(),
            version: self.version,
            canonical_hash: self.canonical_hash()?,
        })
    }

    #[must_use]
    pub fn rules(&self) -> &[PolicyRule] {
        &self.rules
    }

    #[must_use]
    pub const fn tie_break(&self) -> TieBreak {
        self.tie_break
    }

    /// Resolves a context to exactly one target, or refuses.
    ///
    /// Highest priority wins. A tie at the top is settled by the declared tie-break — including by
    /// refusing, which is the honest answer for a policy that was supposed to be unambiguous and is
    /// not. A context nothing matches is a refusal too: there is no default profile, because a
    /// default profile is a silent decision about somebody's numbers.
    pub fn resolve(&self, context: &StateSelectorContext) -> StateResult<&PolicyTarget> {
        let mut matching: Vec<&PolicyRule> = self
            .rules
            .iter()
            .filter(|rule| rule.selector().matches(context))
            .collect();
        if matching.is_empty() {
            return Err(StateRefusal::NoPolicyRuleMatches);
        }
        let top = matching
            .iter()
            .map(|rule| rule.priority())
            .max()
            .unwrap_or(0);
        matching.retain(|rule| rule.priority() == top);
        match matching.as_slice() {
            [only] => Ok(only.target()),
            [] => Err(StateRefusal::NoPolicyRuleMatches),
            several => match self.tie_break {
                TieBreak::FirstDeclared => several
                    .first()
                    .map(|rule| rule.target())
                    .ok_or(StateRefusal::NoPolicyRuleMatches),
                TieBreak::MostSpecific => {
                    let mut best: Option<&&PolicyRule> = None;
                    let mut best_count = 0_usize;
                    let mut tied = false;
                    for rule in several {
                        let count = rule.selector().kinds().len();
                        if best.is_none() || count > best_count {
                            best = Some(rule);
                            best_count = count;
                            tied = false;
                        } else if count == best_count {
                            tied = true;
                        }
                    }
                    if tied {
                        return Err(StateRefusal::PolicyTie { priority: top });
                    }
                    best.map(|rule| rule.target())
                        .ok_or(StateRefusal::NoPolicyRuleMatches)
                }
                TieBreak::Refuse => Err(StateRefusal::PolicyTie { priority: top }),
            },
        }
    }
}

impl StateEncodingPolicy {
    /// Resolves a policy into a map over a range, for a set of component/layer/head keys.
    ///
    /// This is the step the card claimed and did not have: a policy is rules, a map is what a
    /// representation carries, and without a function between them the component, layer and head
    /// selectors a policy validates could never be materialised. Every position of every key is
    /// resolved, equal consecutive answers are coalesced into one span, and the result goes through
    /// [`ResolvedStateEncodingMap::of`], so completeness, disjointness and canonical order are
    /// checked by the same constructor that checks a hand-built map.
    ///
    /// A rule resolving to a profile rather than an instance is a refusal here: instantiating a
    /// profile means naming calibration, sidecars and a decoder, which a policy does not hold.
    ///
    /// `block_positions` is how many positions one block covers, so that the block and age
    /// selectors have the values they are about. Age is counted from the end of the range: the last
    /// position is age zero.
    pub fn resolve_map(
        &self,
        range: StateRange,
        keys: &[EncodingSpanKey],
        block_positions: u64,
        instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
    ) -> StateResult<ResolvedStateEncodingMap> {
        if block_positions == 0 {
            return Err(StateRefusal::UnknownVariant {
                subject: crate::error::VariantSubject::StateLayout,
            });
        }
        let mut ordered: Vec<EncodingSpanKey> = keys.to_vec();
        ordered.sort();
        ordered.dedup();

        let mut spans = Vec::new();
        for key in &ordered {
            let mut open: Option<(u64, StateEncodingInstanceId)> = None;
            for position in range.start()..range.end() {
                let context = StateSelectorContext {
                    component: key.component().to_owned(),
                    layer: key.layer(),
                    head: key.head(),
                    position,
                    block: position / block_positions,
                    age: range.end().saturating_sub(1).saturating_sub(position),
                };
                let instance = match self.resolve(&context)? {
                    PolicyTarget::Instance(id) => id.clone(),
                    PolicyTarget::Profile(profile) => {
                        return Err(StateRefusal::PolicyTargetIsNotAnInstance {
                            profile: profile.name().to_owned(),
                        });
                    }
                };
                match &open {
                    Some((_, current)) if *current == instance => {}
                    Some((start, current)) => {
                        spans.push(EncodingSpan::new(
                            key.clone(),
                            StateRange::of(*start, position)?,
                            current.clone(),
                        )?);
                        open = Some((position, instance));
                    }
                    None => open = Some((position, instance)),
                }
            }
            if let Some((start, current)) = open {
                spans.push(EncodingSpan::new(
                    key.clone(),
                    StateRange::of(start, range.end())?,
                    current,
                )?);
            }
        }
        ResolvedStateEncodingMap::under_policy(range, spans, instances, self.reference()?)
    }
}

impl fmt::Display for StateEncodingPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "policy v{} with {} rules, {:?} tie-break",
            self.version,
            self.rules.len(),
            self.tie_break
        )
    }
}
