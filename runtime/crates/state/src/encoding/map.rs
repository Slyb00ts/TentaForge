// =============================================================================
// File: map.rs
// Description: Which instance covers which positions. Disjoint, complete, canonically ordered, with
//              a Merkle root — and every one of those is a refusal rather than a repair.
// Example: ResolvedStateEncodingMap::of(range, spans)?
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::instance::{StateEncodingInstance, StateEncodingInstanceId};
use crate::encoding::policy::StateEncodingPolicyRef;
use crate::error::{StateRefusal, StateResult};
use crate::identity::StateRange;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;

/// Which part of a state a span covers: the component, the layer and the head.
///
/// Chapter 8 makes the selectors independent — "profile and policy describe K/V, the convolutional
/// state, the recurrent matrices, the attention index and the encoder output independently" — and
/// that is only representable if a span says *what* it covers as well as *which positions*. A map
/// keyed on positions alone can hold one encoding per position for the whole state, which makes the
/// card's own premise, K and V encoded differently over the same tokens, unrepresentable.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EncodingSpanKey {
    component: String,
    layer: u32,
    head: u32,
}

impl EncodingSpanKey {
    /// A key, refusing an empty component name: a component nobody named is not a component.
    pub fn new(component: &str, layer: u32, head: u32) -> StateResult<Self> {
        if component.is_empty() {
            return Err(StateRefusal::UnknownVariant {
                subject: crate::error::VariantSubject::EncodingComponent,
            });
        }
        Ok(Self {
            component: component.to_owned(),
            layer,
            head,
        })
    }

    #[must_use]
    pub fn component(&self) -> &str {
        &self.component
    }

    #[must_use]
    pub const fn layer(&self) -> u32 {
        self.layer
    }

    #[must_use]
    pub const fn head(&self) -> u32 {
        self.head
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(&self.component);
        writer.u32(self.layer);
        writer.u32(self.head);
    }
}

impl fmt::Display for EncodingSpanKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/layer {}/head {}",
            self.component, self.layer, self.head
        )
    }
}

/// One run of positions of one component, layer and head, under one instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodingSpan {
    key: EncodingSpanKey,
    range: StateRange,
    instance: StateEncodingInstanceId,
}

impl EncodingSpan {
    /// A span, refusing an empty one: a span that covers nothing is not a span, and admitting it
    /// would let a map look complete while a position was covered by nothing.
    pub fn new(
        key: EncodingSpanKey,
        range: StateRange,
        instance: StateEncodingInstanceId,
    ) -> StateResult<Self> {
        if range.is_empty() {
            return Err(StateRefusal::EmptyEncodingSpan { at: range.start() });
        }
        Ok(Self {
            key,
            range,
            instance,
        })
    }

    #[must_use]
    pub const fn key(&self) -> &EncodingSpanKey {
        &self.key
    }

    #[must_use]
    pub const fn range(&self) -> StateRange {
        self.range
    }

    #[must_use]
    pub const fn instance(&self) -> &StateEncodingInstanceId {
        &self.instance
    }
}

/// Which encoding covers which part of a representation.
///
/// Four properties, and the constructor is where each becomes a refusal:
///
/// - **complete** — every position of the range is covered; a gap is not "unencoded", it is a
///   position nothing can decode;
/// - **disjoint** — no position is covered twice; an overlap means two instances claim the same
///   bytes and nothing says which decodes them;
/// - **canonically ordered** — spans ascend by start; the order is part of the Merkle root, so a
///   map with the same spans in another order would produce another root and compare unequal;
/// - **resolvable** — every span names an instance that exists.
///
/// None of them is repaired. A map that could be repaired would be a map whose meaning depends on
/// who repaired it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStateEncodingMap {
    range: StateRange,
    spans: Vec<EncodingSpan>,
    /// The policy this map was resolved under, when it was resolved from one. A hand-built map
    /// cites nothing, and [`Self::produced_under`] refuses one where a policy is required — which
    /// is the difference between "no policy" and "the wrong policy", and both have to be refusals.
    policy: Option<StateEncodingPolicyRef>,
    root: ContentHash,
}

impl ResolvedStateEncodingMap {
    /// Builds a map over a range, checking all four properties.
    pub fn of(
        range: StateRange,
        spans: Vec<EncodingSpan>,
        instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
    ) -> StateResult<Self> {
        Self::build(range, spans, instances, None)
    }

    /// The same map, citing the policy that produced it.
    pub fn under_policy(
        range: StateRange,
        spans: Vec<EncodingSpan>,
        instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
        policy: StateEncodingPolicyRef,
    ) -> StateResult<Self> {
        Self::build(range, spans, instances, Some(policy))
    }

    fn build(
        range: StateRange,
        spans: Vec<EncodingSpan>,
        instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
        policy: Option<StateEncodingPolicyRef>,
    ) -> StateResult<Self> {
        if spans.is_empty() {
            if range.is_empty() {
                let root = Self::merkle_root(&spans, policy.as_ref())?;
                return Ok(Self {
                    range,
                    spans,
                    policy,
                    root,
                });
            }
            return Err(StateRefusal::EncodingMapGap { at: range.start() });
        }

        // Canonical order is checked *before* the tiling walk, because the walk cannot tell the two
        // apart: it insists every span starts where the previous one ended, so out-of-order spans
        // reach it as a gap and the disorder refusal was unreachable through this constructor. The
        // order is part of the Merkle root — the same spans in another order are another root — so
        // it is its own property and it gets its own refusal, with its own input in the test. The
        // key comes first in the order, so all of one component's layer's head's spans are
        // contiguous in the vector and ascending within it.
        let mut sorted = spans.clone();
        sorted.sort_by(|left, right| {
            (left.key(), left.range().start()).cmp(&(right.key(), right.range().start()))
        });
        if sorted != spans {
            return Err(StateRefusal::EncodingMapDisordered);
        }

        // Completeness is per key. Two components at the same positions are two tilings of the same
        // range, not two spans competing for one position — which is what makes K and V under
        // different encodings a map rather than a contradiction.
        let mut per_key: BTreeMap<&EncodingSpanKey, u64> = BTreeMap::new();
        for span in &spans {
            let cursor = per_key.entry(span.key()).or_insert_with(|| range.start());
            if span.range().start() < *cursor {
                return Err(StateRefusal::EncodingMapOverlap {
                    at: span.range().start(),
                });
            }
            if span.range().start() > *cursor {
                return Err(StateRefusal::EncodingMapGap { at: *cursor });
            }
            if !instances.contains_key(span.instance()) {
                return Err(StateRefusal::EncodingSpanInstanceMissing);
            }
            *cursor = span.range().end();
        }
        for cursor in per_key.values() {
            if *cursor != range.end() {
                return Err(StateRefusal::EncodingMapGap { at: *cursor });
            }
        }

        let root = Self::merkle_root(&spans, policy.as_ref())?;
        Ok(Self {
            range,
            spans,
            policy,
            root,
        })
    }

    /// The policy this map cites, if it was resolved from one.
    #[must_use]
    pub const fn policy(&self) -> Option<&StateEncodingPolicyRef> {
        self.policy.as_ref()
    }

    /// Refuses a map that was not produced under exactly this policy, version and body.
    ///
    /// All three are compared. A version that moved without the body changing, or a body that
    /// changed without the version moving, are two different configuration mistakes and both make
    /// this map the answer to a question nobody asked.
    pub fn produced_under(&self, expected: &StateEncodingPolicyRef) -> StateResult<()> {
        match &self.policy {
            Some(cited) if cited == expected => Ok(()),
            Some(cited) => Err(StateRefusal::EncodingMapPolicyMismatch {
                cited: cited.to_string(),
                expected: expected.to_string(),
            }),
            None => Err(StateRefusal::EncodingMapPolicyMismatch {
                cited: "no policy".to_owned(),
                expected: expected.to_string(),
            }),
        }
    }

    /// Every key this map covers, in canonical order.
    #[must_use]
    pub fn keys(&self) -> Vec<&EncodingSpanKey> {
        let mut keys: Vec<&EncodingSpanKey> = self.spans.iter().map(EncodingSpan::key).collect();
        keys.dedup();
        keys
    }

    #[must_use]
    pub const fn range(&self) -> StateRange {
        self.range
    }

    #[must_use]
    pub fn spans(&self) -> &[EncodingSpan] {
        &self.spans
    }

    /// The Merkle root over the spans. This is what a cache key and a manifest carry.
    #[must_use]
    pub const fn root(&self) -> &ContentHash {
        &self.root
    }

    /// The instance covering one position of one component, layer and head.
    ///
    /// The key is an argument because the answer depends on it: the same position of K and of V may
    /// be encoded differently, and a lookup that took only the position would have to pick one.
    pub fn instance_at(
        &self,
        key: &EncodingSpanKey,
        position: u64,
    ) -> StateResult<&StateEncodingInstanceId> {
        for span in &self.spans {
            if span.key() == key
                && position >= span.range().start()
                && position < span.range().end()
            {
                return Ok(span.instance());
            }
        }
        Err(StateRefusal::OutsideRange { position })
    }

    /// Whether every span is exact, which is what lets a representation claim it has no lineage.
    pub fn is_exact(
        &self,
        instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
    ) -> StateResult<bool> {
        for span in &self.spans {
            let instance = instances
                .get(span.instance())
                .ok_or(StateRefusal::EncodingSpanInstanceMissing)?;
            if !instance.is_exact() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn merkle_root(
        spans: &[EncodingSpan],
        policy: Option<&StateEncodingPolicyRef>,
    ) -> StateResult<ContentHash> {
        let mut level = Vec::with_capacity(spans.len());
        for span in spans {
            let mut writer = CanonicalWriter::new();
            writer.text("encoding-span");
            span.key().encode(&mut writer);
            writer.u64(span.range().start());
            writer.u64(span.range().end());
            writer.digest(span.instance().hash());
            level.push(writer.hash(crate::canonical::schema("state-encoding-span", 1)?)?);
        }
        // The policy is a leaf of the tree, so a map resolved under version N and one resolved
        // under version N+1 have different roots even when the spans came out identical.
        let mut writer = CanonicalWriter::new();
        writer.text("encoding-map-policy");
        match policy {
            Some(reference) => reference.encode(&mut writer),
            None => writer.text("no-policy"),
        }
        level.push(writer.hash(crate::canonical::schema("state-encoding-span", 1)?)?);

        // Two domains, not one. `canonical::merkle_fold` asks for a separate empty schema exactly
        // so an empty root and an internal node cannot compare equal; passing the same schema
        // twice collapses them back together, which is what this call used to do.
        crate::canonical::merkle_fold(
            level,
            "encoding-map-node",
            crate::canonical::schema("state-encoding-map-node", 1)?,
            "encoding-map-empty",
            crate::canonical::schema("state-encoding-map", 1)?,
        )
    }
}
