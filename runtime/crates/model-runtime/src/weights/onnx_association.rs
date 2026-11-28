// =============================================================================
// File: weights/onnx_association.rs
// Description: The B1 ONNX association builder: how the graph inputs, initializers, node slots and
//              graph outputs of the retained original ONNX document refer to each other by name,
//              charged per event and recorded without interpreting any operator.
// Example: MappedStage::build(&mut construction) with OnnxAssociationBuilder::new() as its builder.
// =============================================================================

//! Phase `SourceAssociations` of an ONNX Graph-purpose load (charge table section 6, ADR-0012
//! amendment on model-load stage ownership).
//!
//! The builder borrows the original `ModelDocument` its [`OnnxSourceConstruction`] retains. Every
//! name it records is a `&'source str` slice of the caller's original bytes, so the phase copies no
//! text, and nothing it keeps borrows a field of its own owner. It resolves names only: every node
//! keeps the reader's original `PendingSchemaLoweringAndBackend`, nested graphs and model-local
//! function bodies are neither visited nor associated, and no `Module`, operator registration,
//! type or shape is produced (B2–B5).
//!
//! Each event follows the charge contract's order: the site is recorded in the partial, the bundle
//! is computed from sizes in hand, the cumulative lender is charged, and only then do the event's
//! operations run, writing into the caller-initialized partial before the next effect.

use super::OnnxSourceConstruction;
use super::load::{ModelGraphBuildInput, ModelGraphBuildTarget, ModelGraphBuilder};
use crate::error::ModelLoadInterrupted;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use tenta_graph::{
    ChargeAmount, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionPhase,
};
use tenta_model_formats::onnx::OperatorCoverage;

/// What produces a value a node slot or a graph output reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxProducer {
    /// The graph input with this index, supplied by the request.
    Request { input: u64 },
    /// The graph input with this index, which an initializer of the same name defaults.
    RequestWithDefault { input: u64 },
    /// The initializer with this index (dense then sparse, original order).
    Initializer { initializer: u64 },
    /// Output slot `slot` of the top-level node `node`.
    NodeOutput { node: u64, slot: u64 },
}

/// How a named value enters the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxValueRole<'source> {
    /// A graph input the request supplies.
    Request { input: u64 },
    /// A graph input with a default: the initializer `initializer`, whose own name slice is
    /// `default_name` (the initializer's wire position, not the input's).
    RequestWithDefault {
        input: u64,
        initializer: u64,
        default_name: &'source str,
    },
    /// An initializer that is not a graph input.
    Initializer { initializer: u64 },
}

/// One value of the graph, in binding order: graph inputs first, then initializers that are not
/// inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxValueAssociation<'source> {
    name: &'source str,
    role: OnnxValueRole<'source>,
}

impl<'source> OnnxValueAssociation<'source> {
    /// The value's name, a slice of the original bytes.
    #[must_use]
    pub const fn name(&self) -> &'source str {
        self.name
    }
    #[must_use]
    pub const fn role(&self) -> OnnxValueRole<'source> {
        self.role
    }
}

/// One input slot of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxInputSlot<'source> {
    /// An empty slot name: the input is omitted.
    Omitted,
    /// A named slot and what produces its value.
    Bound {
        name: &'source str,
        producer: OnnxProducer,
    },
}

/// One output slot of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxOutputSlot<'source> {
    /// An empty slot name: the output is omitted.
    Omitted,
    /// A named output this node produces.
    Produced { name: &'source str },
}

/// The association record of one top-level node. It keeps the reader's original operator coverage
/// (`PendingSchemaLoweringAndBackend`): B1 resolves names, not operators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxNodeAssociation<'source> {
    op_type: &'source str,
    inputs: Vec<OnnxInputSlot<'source>>,
    outputs: Vec<OnnxOutputSlot<'source>>,
    coverage: OperatorCoverage,
}

impl<'source> OnnxNodeAssociation<'source> {
    #[must_use]
    pub const fn op_type(&self) -> &'source str {
        self.op_type
    }
    #[must_use]
    pub fn inputs(&self) -> &[OnnxInputSlot<'source>] {
        &self.inputs
    }
    #[must_use]
    pub fn outputs(&self) -> &[OnnxOutputSlot<'source>] {
        &self.outputs
    }
    /// The node's original pending obligation.
    #[must_use]
    pub const fn coverage(&self) -> OperatorCoverage {
        self.coverage
    }
}

/// One graph output and what produces it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxOutputAssociation<'source> {
    name: &'source str,
    producer: OnnxProducer,
}

impl<'source> OnnxOutputAssociation<'source> {
    #[must_use]
    pub const fn name(&self) -> &'source str {
        self.name
    }
    #[must_use]
    pub const fn producer(&self) -> OnnxProducer {
        self.producer
    }
}

/// The completed B1 ONNX graph result: the exact source associations of the top-level graph. It
/// contains no `Module` and no registered operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OnnxSourceAssociations<'source> {
    values: Vec<OnnxValueAssociation<'source>>,
    nodes: Vec<OnnxNodeAssociation<'source>>,
    outputs: Vec<OnnxOutputAssociation<'source>>,
}

impl<'source> OnnxSourceAssociations<'source> {
    #[must_use]
    pub fn values(&self) -> &[OnnxValueAssociation<'source>] {
        &self.values
    }
    #[must_use]
    pub fn nodes(&self) -> &[OnnxNodeAssociation<'source>] {
        &self.nodes
    }
    #[must_use]
    pub fn outputs(&self) -> &[OnnxOutputAssociation<'source>] {
        &self.outputs
    }
}

/// The builder's partial progress, initialized by the caller and lent back through the build
/// target: the initializer index, the value index, the records written so far and the site of
/// the last event requested. On completion the records move into the result; the two indices
/// stay here.
#[derive(Debug, Default)]
pub struct OnnxAssociationPartial<'source> {
    site: Option<ConstructionChargeSite>,
    initializers: BTreeMap<&'source str, u64>,
    value_index: BTreeMap<&'source str, OnnxProducer>,
    values: Vec<OnnxValueAssociation<'source>>,
    nodes: Vec<OnnxNodeAssociation<'source>>,
    outputs: Vec<OnnxOutputAssociation<'source>>,
}

impl<'source> OnnxAssociationPartial<'source> {
    /// An empty partial, for the caller to hand to `ModelGraphConstruction::prepare`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            site: None,
            initializers: BTreeMap::new(),
            value_index: BTreeMap::new(),
            values: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
        }
    }
    /// The site of the last event requested, recorded before the request.
    #[must_use]
    pub const fn site(&self) -> Option<ConstructionChargeSite> {
        self.site
    }
    /// Initializer name → initializer index.
    #[must_use]
    pub const fn initializers(&self) -> &BTreeMap<&'source str, u64> {
        &self.initializers
    }
    /// Value name → producer.
    #[must_use]
    pub const fn value_index(&self) -> &BTreeMap<&'source str, OnnxProducer> {
        &self.value_index
    }
    /// The value records written so far, until the result takes them.
    #[must_use]
    pub fn values(&self) -> &[OnnxValueAssociation<'source>] {
        &self.values
    }
    /// The node records written so far (the last one possibly partial), until the result takes
    /// them.
    #[must_use]
    pub fn nodes(&self) -> &[OnnxNodeAssociation<'source>] {
        &self.nodes
    }
    /// The output records written so far, until the result takes them.
    #[must_use]
    pub fn outputs(&self) -> &[OnnxOutputAssociation<'source>] {
        &self.outputs
    }
}

/// The builder's one typed refusal: a name the value index does not hold. It owns no text; the name
/// is found again in the retained document from the event, the item and the slot. A document
/// `read_model` accepted cannot produce it, because the reader's SSA checks refuse unresolved
/// names first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxAssociationRefusal {
    UnresolvedName {
        event: ConstructionChargeEvent,
        item: u64,
        slot: u64,
    },
}

/// The B1 ONNX association builder. Its source is the [`OnnxSourceConstruction`] itself, so no other
/// source or unrelated document can impersonate the association input.
#[derive(Debug, Default)]
pub struct OnnxAssociationBuilder<'source> {
    source: PhantomData<&'source ()>,
}

impl OnnxAssociationBuilder<'_> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            source: PhantomData,
        }
    }
}

type Target<'target, 'source> = ModelGraphBuildTarget<
    'target,
    OnnxAssociationPartial<'source>,
    OnnxSourceAssociations<'source>,
    OnnxAssociationRefusal,
>;

const PHASE: ConstructionPhase = ConstructionPhase::SourceAssociations;

fn item(index: usize) -> u64 {
    u64::try_from(index).unwrap_or(u64::MAX)
}

/// Records the site in the partial first, then requests the bundle (charge contract section 5).
fn charge(
    target: &mut Target<'_, '_>,
    event: ConstructionChargeEvent,
    index: usize,
    objects: ChargeAmount,
    work: ChargeAmount,
) -> Result<(), ModelLoadInterrupted> {
    let site = ConstructionChargeSite::new(PHASE, event, item(index));
    target.partial().site = Some(site);
    let request =
        ConstructionChargeRequest::bundle(objects, ChargeAmount::ZERO, work, ChargeAmount::ZERO);
    target
        .charges()
        .charge(site, request)
        .map_err(|_| ModelLoadInterrupted::Budget { phase: PHASE })
}

/// Deposits the typed refusal and returns the builder marker rule R6 accepts.
fn unresolved(
    target: &mut Target<'_, '_>,
    event: ConstructionChargeEvent,
    index: usize,
    slot: usize,
) -> ModelLoadInterrupted {
    target.deposit_refusal(OnnxAssociationRefusal::UnresolvedName {
        event,
        item: item(index),
        slot: item(slot),
    });
    ModelLoadInterrupted::Builder { phase: PHASE }
}

/// The operations `BindNode` pays for: the node record with the reader's original coverage, then
/// each input slot (omitted, or bound to the producer the value index holds) and each output slot
/// (omitted, or inserted into the value index), written into the partial one slot at a time. A name
/// the value index does not hold deposits `UnresolvedName`; it is never recorded as omitted.
fn bind_node<'source>(
    target: &mut Target<'_, 'source>,
    index: usize,
    node: &tenta_model_formats::onnx::NodeDocument<'source>,
) -> Result<(), ModelLoadInterrupted> {
    target.partial().nodes.push(OnnxNodeAssociation {
        op_type: node.op_type(),
        inputs: Vec::with_capacity(node.inputs().len()),
        outputs: Vec::with_capacity(node.outputs().len()),
        coverage: node.operator_coverage(),
    });
    for (slot, &name) in node.inputs().iter().enumerate() {
        let bound = if name.is_empty() {
            OnnxInputSlot::Omitted
        } else {
            match target.partial().value_index.get(name) {
                Some(&producer) => OnnxInputSlot::Bound { name, producer },
                None => {
                    return Err(unresolved(
                        target,
                        ConstructionChargeEvent::BindNode,
                        index,
                        slot,
                    ));
                }
            }
        };
        if let Some(record) = target.partial().nodes.last_mut() {
            record.inputs.push(bound);
        }
    }
    for (slot, &name) in node.outputs().iter().enumerate() {
        let partial = target.partial();
        let produced = if name.is_empty() {
            OnnxOutputSlot::Omitted
        } else {
            partial.value_index.insert(
                name,
                OnnxProducer::NodeOutput {
                    node: item(index),
                    slot: item(slot),
                },
            );
            OnnxOutputSlot::Produced { name }
        };
        if let Some(record) = partial.nodes.last_mut() {
            record.outputs.push(produced);
        }
    }
    Ok(())
}

/// The operations `BindOutput` pays for: look the graph output up and record its producer, or
/// deposit `UnresolvedName`.
fn bind_output<'source>(
    target: &mut Target<'_, 'source>,
    index: usize,
    name: &'source str,
) -> Result<(), ModelLoadInterrupted> {
    let partial = target.partial();
    let Some(&producer) = partial.value_index.get(name) else {
        return Err(unresolved(
            target,
            ConstructionChargeEvent::BindOutput,
            index,
            0,
        ));
    };
    partial
        .outputs
        .push(OnnxOutputAssociation { name, producer });
    Ok(())
}

impl<'source> ModelGraphBuilder for OnnxAssociationBuilder<'source> {
    type Source = OnnxSourceConstruction<'source>;
    type Partial = OnnxAssociationPartial<'source>;
    type Graph = OnnxSourceAssociations<'source>;
    type Refusal = OnnxAssociationRefusal;

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, Self::Source>,
        target: &mut Target<'_, 'source>,
    ) -> Result<(), ModelLoadInterrupted> {
        use ConstructionChargeEvent as Event;
        let one = ChargeAmount::of(1);
        let graph = input.source().document().graph();
        let nodes = graph.nodes();
        // Dense then sparse initializers, in original order, borrowed from the document.
        let initializers = || {
            graph
                .initializers()
                .iter()
                .map(|tensor| tensor.name().unwrap_or(""))
                .chain(
                    graph
                        .sparse_initializers()
                        .iter()
                        .map(|sparse| sparse.values().name().unwrap_or("")),
                )
        };
        let initializer_count = graph.initializers().len() + graph.sparse_initializers().len();

        // AssociationSizing: one pass over every node's output slots counting the non-empty
        // ones, which `n_max` needs; charged before the pass.
        let output_slots = nodes.iter().fold(ChargeAmount::ZERO, |sum, node| {
            sum + ChargeAmount::count(node.outputs().len())
        });
        charge(
            target,
            Event::AssociationSizing,
            0,
            ChargeAmount::ZERO,
            one + ChargeAmount::count(nodes.len()) + output_slots,
        )?;
        let produced = nodes
            .iter()
            .flat_map(|node| node.outputs())
            .filter(|name| !name.is_empty())
            .count();
        let n_max = ChargeAmount::count(initializer_count)
            + ChargeAmount::count(graph.inputs().len())
            + ChargeAmount::count(produced);
        let tp = |name: &str| ChargeAmount::text_probe(n_max, ChargeAmount::count(name.len()));

        for (index, name) in initializers().enumerate() {
            charge(target, Event::IndexInitializer, index, one, tp(name))?;
            target.partial().initializers.insert(name, item(index));
        }

        for (index, value) in graph.inputs().iter().enumerate() {
            let name = value.name();
            charge(
                target,
                Event::BindInput,
                index,
                ChargeAmount::of(2),
                one + tp(name) * 2,
            )?;
            let partial = target.partial();
            let (role, producer) = match partial.initializers.get_key_value(name) {
                Some((&default_name, &initializer)) => (
                    OnnxValueRole::RequestWithDefault {
                        input: item(index),
                        initializer,
                        default_name,
                    },
                    OnnxProducer::RequestWithDefault { input: item(index) },
                ),
                None => (
                    OnnxValueRole::Request { input: item(index) },
                    OnnxProducer::Request { input: item(index) },
                ),
            };
            partial.values.push(OnnxValueAssociation { name, role });
            partial.value_index.insert(name, producer);
        }

        for (index, name) in initializers().enumerate() {
            // The two objects are reserved whether or not the initializer is a default.
            charge(
                target,
                Event::BindInitializer,
                index,
                ChargeAmount::of(2),
                one + tp(name) * 2,
            )?;
            let partial = target.partial();
            if !partial.value_index.contains_key(name) {
                partial.value_index.insert(
                    name,
                    OnnxProducer::Initializer {
                        initializer: item(index),
                    },
                );
                partial.values.push(OnnxValueAssociation {
                    name,
                    role: OnnxValueRole::Initializer {
                        initializer: item(index),
                    },
                });
            }
        }

        for (index, node) in nodes.iter().enumerate() {
            let slots = node.inputs().iter().chain(node.outputs());
            let named_outputs = node
                .outputs()
                .iter()
                .filter(|name| !name.is_empty())
                .count();
            let work = slots.fold(one, |sum, name| {
                sum + one
                    + if name.is_empty() {
                        ChargeAmount::ZERO
                    } else {
                        tp(name)
                    }
            });
            charge(
                target,
                Event::BindNode,
                index,
                one + ChargeAmount::count(node.inputs().len())
                    + ChargeAmount::count(node.outputs().len())
                    + ChargeAmount::count(named_outputs),
                work,
            )?;
            bind_node(target, index, node)?;
        }

        for (index, value) in graph.outputs().iter().enumerate() {
            let name = value.name();
            charge(target, Event::BindOutput, index, one, one + tp(name))?;
            bind_output(target, index, name)?;
        }

        let partial = target.partial();
        let associations = OnnxSourceAssociations {
            values: std::mem::take(&mut partial.values),
            nodes: std::mem::take(&mut partial.nodes),
            outputs: std::mem::take(&mut partial.outputs),
        };
        target.deposit_result(associations);
        Ok(())
    }
}

/// `UnresolvedName` cannot be reached through `read_model`, whose SSA checks refuse an unresolved
/// name first, so these tests drive the slot binding of `BindNode` and `BindOutput` directly on a
/// real document with an empty value index: a missing name must deposit the typed refusal, never
/// become an omitted slot or a silently skipped output.
#[cfg(test)]
mod unresolved_name_tests {
    use super::{
        OnnxAssociationPartial, OnnxAssociationRefusal, OnnxSourceAssociations, PHASE, bind_node,
        bind_output,
    };
    use crate::error::ModelLoadInterrupted;
    use crate::weights::load::{ModelGraphBuildTarget, ModelLoadBudget};
    use tenta_graph::{ConstructionBudget, ConstructionChargeEvent};
    use tenta_model_formats::onnx::{
        ModelBudget, OnnxBudget, OnnxGraphLimits, OnnxLimits, ProtoLimits, read_model,
    };

    fn h13() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/b1-onnx/h13_metadata_and_chain.onnx"
        ))
        .unwrap()
    }

    #[test]
    fn an_unresolved_node_input_or_graph_output_deposits_unresolved_name() {
        let bytes = h13();
        let mut budget = ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits::default(),
        );
        let document = read_model(&bytes, "model.onnx", &[], &mut budget).unwrap();
        let graph = document.graph();
        // h13: node 0 is `Add(x, w) -> h`, node 1 `Relu(h) -> y`, graph output `y`.
        for (node, slot) in [(0_usize, 0_u64), (1, 0)] {
            let mut partial = OnnxAssociationPartial::new();
            let mut result: Option<OnnxSourceAssociations<'_>> = None;
            let mut refusal = None;
            let mut charges = ModelLoadBudget::new(ConstructionBudget::DEFAULT_LIMITS);
            let mut target =
                ModelGraphBuildTarget::lent(&mut partial, &mut result, &mut refusal, &mut charges);
            assert_eq!(
                bind_node(&mut target, node, &graph.nodes()[node]),
                Err(ModelLoadInterrupted::Builder { phase: PHASE })
            );
            assert_eq!(
                refusal,
                Some(OnnxAssociationRefusal::UnresolvedName {
                    event: ConstructionChargeEvent::BindNode,
                    item: node as u64,
                    slot,
                })
            );
            // The node record is retained with no slot recorded for the unresolved input.
            assert_eq!(partial.nodes().len(), 1);
            assert!(partial.nodes()[0].inputs().is_empty());
            assert!(partial.nodes()[0].outputs().is_empty());
            assert!(result.is_none());
        }

        let mut partial = OnnxAssociationPartial::new();
        let mut result: Option<OnnxSourceAssociations<'_>> = None;
        let mut refusal = None;
        let mut charges = ModelLoadBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut target =
            ModelGraphBuildTarget::lent(&mut partial, &mut result, &mut refusal, &mut charges);
        assert_eq!(
            bind_output(&mut target, 0, graph.outputs()[0].name()),
            Err(ModelLoadInterrupted::Builder { phase: PHASE })
        );
        assert_eq!(
            refusal,
            Some(OnnxAssociationRefusal::UnresolvedName {
                event: ConstructionChargeEvent::BindOutput,
                item: 0,
                slot: 0,
            })
        );
        assert!(partial.outputs().is_empty());
    }
}
