// =============================================================================
// File: lowering.rs
// Description: The witness a lowering has to produce: which source operation became which result
//              operations, and by which plan transformation.
// Example: LoweringWitness::new(vec![LoweringStep { source, results, transform }])
// =============================================================================

//! A lowering is not trusted because it ran. Chapter 9.6 says every pass must preserve the
//! semantics it declared and the resulting dialect is validated after every lowering — and neither
//! is checkable unless the pass says what it did.
//!
//! The witness is that statement. It is data the pass produces, the verifier reads, and nothing
//! else can forge into existence, because the only thing that consumes it also re-verifies the
//! whole result.

use crate::check::CheckClass;
use crate::high::NumericContractRef;
use crate::identity::OpId;
use crate::refusal::{Location, Refusal, RefusalKind};
use std::collections::{BTreeMap, BTreeSet};

/// What a lowering did to one operation.
///
/// The variants are the transformations this card's rules distinguish; a transformation nobody has
/// named is not an unknown variant here, it is an absent step, and an absent step is refused as an
/// incomplete witness.
///
/// Deliberately **not** `#[non_exhaustive]`: the rule that `IndexedSparse` may only become dense
/// through an index materialization is a statement about *every* transform, and a downstream
/// wildcard arm would quietly exempt the next one somebody adds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanTransform {
    /// The operation was decomposed into portable operations of the level below.
    Decomposition,
    /// The layout changed and the operation was rewritten against the new one.
    LayoutChange,
    /// A quantization was lowered into explicit operations.
    QuantizationLowering,
    /// An index was materialized so that a dense operation can compute what a sparse one selected.
    ///
    /// This carries the numeric contract on purpose: chapter 9.1 forbids lowering `IndexedSparse`
    /// to dense attention without an explicit plan transformation *and* a matching numeric
    /// contract, and a transformation with no contract to compare would satisfy half of that
    /// sentence while breaking the other half.
    IndexMaterialization {
        numeric_contract: NumericContractRef,
    },
}

/// One source operation and what it became.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringStep {
    pub source: OpId,
    /// The operations in the result that together stand for the source. Empty is legal only for an
    /// operation that had no effects at all, and the effect check is what decides that.
    pub results: BTreeSet<OpId>,
    pub transform: PlanTransform,
}

/// What a pass claims it did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringWitness {
    steps: BTreeMap<OpId, LoweringStep>,
}

impl LoweringWitness {
    /// Builds a witness, refusing two claims about one source operation.
    ///
    /// Collecting into a map would have let the later step win in silence, which is the defect this
    /// refusal exists to name: a pass that says an operation became two different things has said
    /// nothing checkable about either.
    pub fn new(steps: Vec<LoweringStep>) -> Result<Self, Refusal> {
        let mut map: BTreeMap<OpId, LoweringStep> = BTreeMap::new();
        for step in steps {
            let source = step.source;
            if map.insert(source, step).is_some() {
                return Err(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(source),
                    RefusalKind::DuplicateLoweringStep { source },
                ));
            }
        }
        Ok(Self { steps: map })
    }

    #[must_use]
    pub fn step(&self, source: OpId) -> Option<&LoweringStep> {
        self.steps.get(&source)
    }

    pub fn steps(&self) -> impl Iterator<Item = &LoweringStep> {
        self.steps.values()
    }
}
