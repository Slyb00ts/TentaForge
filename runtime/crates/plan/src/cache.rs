// =============================================================================
// File: cache.rs
// Description: The two persistent plan caches of chapter 10's table, their typed keys, and the
//              refusal that keeps the third scope out of both.
// Example: cache.store_model(&key, plan)?
// =============================================================================

//! Chapter 10 gives three scopes and three keys, and the third key is the sentence "not globally
//! persisted". This module is those three lines.
//!
//! Two properties are worth naming because they are what a cache usually gets wrong.
//!
//! The scope keys are **derived from the plan**, not assembled beside it. `ModelScopeKey::of` reads
//! the bundle hash out of the fingerprint and the graph hash off the variant, so there is no pair of
//! values that has to agree with nothing comparing them — and the `store` methods re-derive and
//! compare anyway, so a hand-built key that describes another plan is a refusal.
//!
//! The entry key distinguishes **two plans that differ in any way a lookup must not conflate**:
//! shape class, batch class and the variant identity, which folds in the semantic fingerprint, the
//! numerical fingerprint, the regions, the placement, the partitioning and the transfers. Two paths
//! differing only in an admitted lossy transform therefore land in two entries.

use crate::canonical::element_digest;
use crate::error::{PersistentScope, PlanRefusal, PlanResult};
use crate::plan::{ExecutionPlan, PlanScope};
use std::collections::BTreeMap;
use tenta_core_types::ContentHash;
use tenta_quant::ElementType;
use tenta_tensor::ShapeClassCacheKey;

/// The model-scope key: the hash of the manifest and the hash of the graph.
///
/// Exactly chapter 10's row, and nothing else. A shape class here would make it a shape-class key
/// under another name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelScopeKey {
    manifest: ContentHash,
    graph: ContentHash,
}

impl ModelScopeKey {
    #[must_use]
    pub const fn new(manifest: ContentHash, graph: ContentHash) -> Self {
        Self { manifest, graph }
    }

    /// The key a plan belongs under, read off the plan.
    #[must_use]
    pub fn of(plan: &ExecutionPlan) -> Self {
        Self {
            manifest: plan.fingerprint().model_bundle_hash().clone(),
            graph: plan.source_graph_hash().clone(),
        }
    }

    #[must_use]
    pub const fn manifest(&self) -> &ContentHash {
        &self.manifest
    }

    #[must_use]
    pub const fn graph(&self) -> &ContentHash {
        &self.graph
    }
}

/// The shape-class key: shape class, batch class and dtype.
///
/// The two class halves are [`ShapeClassCacheKey`]s, which `tenta-tensor` produces from the one
/// classification function in the workspace. Building one by hand is not expressible there, so this
/// key cannot name a bucketing some other layer invented.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeClassScopeKey {
    shape: ShapeClassCacheKey,
    batch: ShapeClassCacheKey,
    dtype: ContentHash,
}

impl ShapeClassScopeKey {
    /// Builds the key, hashing the element type into a comparable digest.
    ///
    /// `ElementType` is neither `Ord` nor `Hash` upstream — it names a `QuantSpec` by content hash
    /// and carries registry identities — so it is folded into a domain-separated digest here rather
    /// than being wrapped in a second ordering nobody else would share.
    pub fn new(
        shape: ShapeClassCacheKey,
        batch: ShapeClassCacheKey,
        dtype: &ElementType,
    ) -> PlanResult<Self> {
        Ok(Self {
            shape,
            batch,
            dtype: element_digest(dtype)?,
        })
    }

    /// The key a plan belongs under, read off the plan — element type included.
    ///
    /// The dtype used to be a parameter, and `store_shape_class` re-derived the key with the *same*
    /// caller-supplied value, so that third of the key compared nothing: one plan filed under an
    /// fp32 key and an int8 key hit under both. It comes off the plan now.
    pub fn of(plan: &ExecutionPlan) -> PlanResult<Self> {
        Self::new(
            plan.shape_class_key(),
            plan.batch_class_key(),
            plan.element_type(),
        )
    }

    #[must_use]
    pub const fn dtype(&self) -> &ContentHash {
        &self.dtype
    }
}

/// What distinguishes two plans stored under one scope key.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariantKey {
    shape: ShapeClassCacheKey,
    batch: ShapeClassCacheKey,
    variant: ContentHash,
}

impl VariantKey {
    /// The entry key of a plan, read off the plan. This is the only constructor: an entry key a
    /// caller composed would be a second opinion about which plan this is.
    pub fn of(plan: &ExecutionPlan) -> PlanResult<Self> {
        Ok(Self {
            shape: plan.shape_class_key(),
            batch: plan.batch_class_key(),
            variant: plan.variant_identity()?,
        })
    }
}

/// The two caches that outlive a request.
///
/// There is no third map. The request scope is not stored anywhere here, and the two `store`
/// methods refuse it by name.
#[derive(Clone, Debug, Default)]
pub struct PlanCache {
    model: BTreeMap<ModelScopeKey, BTreeMap<VariantKey, ExecutionPlan>>,
    shape_class: BTreeMap<ShapeClassScopeKey, BTreeMap<VariantKey, ExecutionPlan>>,
}

impl PlanCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores a model-scoped plan.
    ///
    /// Refuses a request-scoped plan, a shape-class-scoped one, and a key that does not describe
    /// the plan offered with it.
    pub fn store_model(&mut self, key: &ModelScopeKey, plan: ExecutionPlan) -> PlanResult<()> {
        Self::admit(&plan, PlanScope::Model, PersistentScope::Model)?;
        if *key != ModelScopeKey::of(&plan) {
            return Err(PlanRefusal::CacheKeyDoesNotDescribePlan);
        }
        let entry = VariantKey::of(&plan)?;
        self.model
            .entry(key.clone())
            .or_default()
            .insert(entry, plan);
        Ok(())
    }

    /// Stores a shape-class-scoped plan.
    pub fn store_shape_class(
        &mut self,
        key: &ShapeClassScopeKey,
        plan: ExecutionPlan,
    ) -> PlanResult<()> {
        Self::admit(&plan, PlanScope::ShapeClass, PersistentScope::ShapeClass)?;
        if *key != ShapeClassScopeKey::of(&plan)? {
            return Err(PlanRefusal::CacheKeyDoesNotDescribePlan);
        }
        let entry = VariantKey::of(&plan)?;
        self.shape_class
            .entry(key.clone())
            .or_default()
            .insert(entry, plan);
        Ok(())
    }

    /// The model-scoped plan under a key and a variant, if any.
    #[must_use]
    pub fn lookup_model(
        &self,
        key: &ModelScopeKey,
        variant: &VariantKey,
    ) -> Option<&ExecutionPlan> {
        self.model.get(key).and_then(|entries| entries.get(variant))
    }

    /// The shape-class-scoped plan under a key and a variant, if any.
    #[must_use]
    pub fn lookup_shape_class(
        &self,
        key: &ShapeClassScopeKey,
        variant: &VariantKey,
    ) -> Option<&ExecutionPlan> {
        self.shape_class
            .get(key)
            .and_then(|entries| entries.get(variant))
    }

    /// How many distinct plans are filed under one model-scope key.
    #[must_use]
    pub fn model_entries(&self, key: &ModelScopeKey) -> usize {
        self.model.get(key).map_or(0, BTreeMap::len)
    }

    /// How many distinct plans are filed under one shape-class-scope key.
    #[must_use]
    pub fn shape_class_entries(&self, key: &ShapeClassScopeKey) -> usize {
        self.shape_class.get(key).map_or(0, BTreeMap::len)
    }

    fn admit(
        plan: &ExecutionPlan,
        expected: PlanScope,
        destination: PersistentScope,
    ) -> PlanResult<()> {
        // One policy, one place: `PlanScope::is_persistable` decides, and this does not restate it.
        if !plan.scope().is_persistable() {
            return Err(PlanRefusal::RequestScopeNotPersistable { destination });
        }
        if plan.scope() != expected {
            return Err(PlanRefusal::CacheKeyDoesNotDescribePlan);
        }
        Ok(())
    }
}
