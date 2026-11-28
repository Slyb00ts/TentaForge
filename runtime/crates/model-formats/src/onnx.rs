// =============================================================================
// File: onnx.rs
// Description: Bounded ONNX model/graph source grammar, tensor storage and explicit external artifact facts.
// Example: read_model(model_bytes, "model.onnx", &[], &mut budget)?
// =============================================================================

use crate::protobuf;
pub use crate::protobuf::{Field, ProtoBudget, ProtoError, ProtoLimits, ProtoUsage, WireValue};
pub use scan::{OnnxWireScan, scan_onnx_wire};

mod scan;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dtype {
    pub(crate) id: u32,
    pub(crate) name: &'static str,
    pub(crate) bits: Option<u64>,
    pub(crate) typed_field: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageEndian {
    Independent,
    Little,
}
impl Dtype {
    pub const fn id(self) -> u32 {
        self.id
    }
    pub const fn name(self) -> &'static str {
        self.name
    }
    pub const fn bits(self) -> Option<u64> {
        self.bits
    }
    pub const fn typed_field(self) -> u32 {
        self.typed_field
    }
    pub const fn storage_endian(self) -> StorageEndian {
        if self.id == 8 {
            StorageEndian::Independent
        } else {
            StorageEndian::Little
        }
    }
    pub fn supports_ir(self, ir: u64) -> bool {
        supported_ir(ir)
            && ir
                >= match self.id {
                    1..=15 => 1,
                    16 => 4,
                    17..=20 => 9,
                    21 | 22 => 10,
                    23 => 11,
                    24 => 12,
                    25 | 26 => 13,
                    27 | 28 => 14,
                    _ => return false,
                }
    }
    pub const fn raw_requires_zero_padding(self) -> bool {
        matches!(self.id, 27 | 28)
    }
    pub const fn components_per_element(self) -> u32 {
        if matches!(self.id, 14 | 15) { 2 } else { 1 }
    }
    pub const fn elements_per_slot(self) -> u32 {
        match self.bits {
            Some(4) => 2,
            Some(2) => 4,
            _ => 1,
        }
    }
}
pub fn supported_ir(ir: u64) -> bool {
    (1..=14).contains(&ir)
}
pub fn dtype_from_name(name: &str) -> Option<Dtype> {
    DTYPES.iter().find(|dtype| dtype.name == name).copied()
}
pub const DTYPES: [Dtype; 28] = [
    Dtype {
        id: 1,
        name: "FLOAT",
        bits: Some(32),
        typed_field: 4,
    },
    Dtype {
        id: 2,
        name: "UINT8",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 3,
        name: "INT8",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 4,
        name: "UINT16",
        bits: Some(16),
        typed_field: 5,
    },
    Dtype {
        id: 5,
        name: "INT16",
        bits: Some(16),
        typed_field: 5,
    },
    Dtype {
        id: 6,
        name: "INT32",
        bits: Some(32),
        typed_field: 5,
    },
    Dtype {
        id: 7,
        name: "INT64",
        bits: Some(64),
        typed_field: 7,
    },
    Dtype {
        id: 8,
        name: "STRING",
        bits: None,
        typed_field: 6,
    },
    Dtype {
        id: 9,
        name: "BOOL",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 10,
        name: "FLOAT16",
        bits: Some(16),
        typed_field: 5,
    },
    Dtype {
        id: 11,
        name: "DOUBLE",
        bits: Some(64),
        typed_field: 10,
    },
    Dtype {
        id: 12,
        name: "UINT32",
        bits: Some(32),
        typed_field: 11,
    },
    Dtype {
        id: 13,
        name: "UINT64",
        bits: Some(64),
        typed_field: 11,
    },
    Dtype {
        id: 14,
        name: "COMPLEX64",
        bits: Some(64),
        typed_field: 4,
    },
    Dtype {
        id: 15,
        name: "COMPLEX128",
        bits: Some(128),
        typed_field: 10,
    },
    Dtype {
        id: 16,
        name: "BFLOAT16",
        bits: Some(16),
        typed_field: 5,
    },
    Dtype {
        id: 17,
        name: "FLOAT8E4M3FN",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 18,
        name: "FLOAT8E4M3FNUZ",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 19,
        name: "FLOAT8E5M2",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 20,
        name: "FLOAT8E5M2FNUZ",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 21,
        name: "UINT4",
        bits: Some(4),
        typed_field: 5,
    },
    Dtype {
        id: 22,
        name: "INT4",
        bits: Some(4),
        typed_field: 5,
    },
    Dtype {
        id: 23,
        name: "FLOAT4E2M1",
        bits: Some(4),
        typed_field: 5,
    },
    Dtype {
        id: 24,
        name: "FLOAT8E8M0",
        bits: Some(8),
        typed_field: 5,
    },
    Dtype {
        id: 25,
        name: "UINT2",
        bits: Some(2),
        typed_field: 5,
    },
    Dtype {
        id: 26,
        name: "INT2",
        bits: Some(2),
        typed_field: 5,
    },
    Dtype {
        id: 27,
        name: "FLOAT6E2M3",
        bits: Some(6),
        typed_field: 5,
    },
    Dtype {
        id: 28,
        name: "FLOAT6E3M2",
        bits: Some(6),
        typed_field: 5,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxLimits {
    pub rank: u64,
    pub shape_elements: u64,
    pub string_bytes: u64,
    pub artifacts: u64,
    pub validation_bytes: u64,
    pub tensors: u64,
}
impl Default for OnnxLimits {
    fn default() -> Self {
        Self {
            rank: 64,
            shape_elements: 1_000_000,
            string_bytes: 16 << 20,
            artifacts: 1024,
            validation_bytes: 1 << 30,
            tensors: 4096,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxUsage {
    pub tensors: u64,
    pub shape_elements: u64,
    pub validation_bytes: u64,
}

#[derive(Debug)]
pub struct OnnxBudget {
    pub limits: OnnxLimits,
    pub wire: ProtoBudget,
    pub usage: OnnxUsage,
}
impl OnnxBudget {
    pub fn new(limits: OnnxLimits, wire_limits: ProtoLimits) -> Result<Self, OnnxError> {
        Ok(Self {
            limits,
            wire: ProtoBudget::new(wire_limits)?,
            usage: OnnxUsage {
                tensors: 0,
                shape_elements: 0,
                validation_bytes: 0,
            },
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum OnnxError {
    Wire(protobuf::ProtoError),
    Schema(&'static str),
    UnknownDtype,
    Conflict,
    Overflow,
    Limit(&'static str),
    InvalidUtf8,
    InvalidGeometry,
    InvalidValue,
    InvalidArtifact,
    SegmentPending,
    Allocation,
    UnsupportedIr(u64),
    UnsupportedDataKeyType(u64),
}

#[derive(Clone, Copy, Debug)]
pub struct OnnxGraphLimits {
    pub functions: u64,
    pub graphs: u64,
    pub nodes: u64,
    pub attributes: u64,
    pub retained_objects: u64,
    pub semantic_work: u64,
    pub sparse_values: u64,
    pub sparse_read_bytes: u64,
    pub sparse_work: u64,
}
impl Default for OnnxGraphLimits {
    fn default() -> Self {
        Self {
            functions: 10_000,
            graphs: 10_000,
            nodes: 100_000,
            attributes: 100_000,
            retained_objects: 1_000_000,
            semantic_work: 20_000_000,
            sparse_values: 1_000_000,
            sparse_read_bytes: 64 << 20,
            sparse_work: 64_000_000,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphUsage {
    pub functions: u64,
    pub graphs: u64,
    pub nodes: u64,
    pub attributes: u64,
    pub retained_objects: u64,
    pub semantic_work: u64,
    pub sparse_values: u64,
    pub sparse_read_bytes: u64,
    pub sparse_work: u64,
}
#[derive(Debug)]
pub struct ModelBudget {
    pub tensors: OnnxBudget,
    pub limits: OnnxGraphLimits,
    pub usage: GraphUsage,
}
impl ModelBudget {
    pub fn new(tensors: OnnxBudget, limits: OnnxGraphLimits) -> Self {
        Self {
            tensors,
            limits,
            usage: GraphUsage::default(),
        }
    }
    fn object(&mut self) -> Result<(), OnnxError> {
        charge_count(
            &mut self.usage.retained_objects,
            self.limits.retained_objects,
            "graph objects",
        )
    }
    fn work(&mut self, count: u64) -> Result<(), OnnxError> {
        let next = self
            .usage
            .semantic_work
            .checked_add(count)
            .ok_or(OnnxError::Overflow)?;
        if next > self.limits.semantic_work {
            return Err(OnnxError::Limit("graph semantic work"));
        }
        self.usage.semantic_work = next;
        Ok(())
    }
    fn sparse_access(&mut self, bytes: u64, work: u64) -> Result<(), OnnxError> {
        let values = self
            .usage
            .sparse_values
            .checked_add(1)
            .ok_or(OnnxError::Overflow)?;
        let reads = self
            .usage
            .sparse_read_bytes
            .checked_add(bytes)
            .ok_or(OnnxError::Overflow)?;
        let work = self
            .usage
            .sparse_work
            .checked_add(work)
            .ok_or(OnnxError::Overflow)?;
        if values > self.limits.sparse_values {
            return Err(OnnxError::Limit("sparse values"));
        }
        if reads > self.limits.sparse_read_bytes {
            return Err(OnnxError::Limit("sparse read bytes"));
        }
        if work > self.limits.sparse_work {
            return Err(OnnxError::Limit("sparse work"));
        }
        self.usage.sparse_values = values;
        self.usage.sparse_read_bytes = reads;
        self.usage.sparse_work = work;
        Ok(())
    }
    fn sparse_scan(&mut self) -> Result<(), OnnxError> {
        let work = self
            .usage
            .sparse_work
            .checked_add(1)
            .ok_or(OnnxError::Overflow)?;
        if work > self.limits.sparse_work {
            return Err(OnnxError::Limit("sparse work"));
        }
        self.usage.sparse_work = work;
        Ok(())
    }
    fn message<'a>(
        &mut self,
        messages: impl IntoIterator<Item = &'a [u8]>,
        depth: u32,
    ) -> Result<Vec<Field<'a>>, OnnxError> {
        Ok(protobuf::read_message(
            messages,
            &mut self.tensors.wire,
            depth,
        )?)
    }
    fn equal(&mut self, left: &str, right: &str) -> Result<bool, OnnxError> {
        self.work(1 + left.len().min(right.len()) as u64)?;
        Ok(left == right)
    }
    fn text<'a>(&mut self, field: &Field<'a>) -> Result<&'a str, OnnxError> {
        text(field, self.tensors.limits, &mut self.tensors.wire)
    }
}
fn charge_count(value: &mut u64, limit: u64, name: &'static str) -> Result<(), OnnxError> {
    let next = value.checked_add(1).ok_or(OnnxError::Overflow)?;
    if next > limit {
        return Err(OnnxError::Limit(name));
    }
    *value = next;
    Ok(())
}
fn retain<T>(values: &mut Vec<T>, value: T) -> Result<(), OnnxError> {
    values.try_reserve(1).map_err(|_| OnnxError::Allocation)?;
    values.push(value);
    Ok(())
}

#[derive(Debug)]
pub struct PendingField<'a> {
    pub(crate) feature: &'static str,
    pub(crate) source_frame: &'a [u8],
}
#[derive(Debug, PartialEq, Eq)]
pub enum Dimension<'a> {
    Unknown {
        denotation: Option<&'a str>,
    },
    Value {
        value: u64,
        denotation: Option<&'a str>,
    },
    Symbol {
        name: &'a str,
        denotation: Option<&'a str>,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpaqueBinding {
    PendingLogicalRuntimeDomain,
}
#[derive(Debug)]
pub enum TypeBody<'a> {
    Opaque {
        domain: Option<&'a str>,
        name: Option<&'a str>,
        binding: OpaqueBinding,
        source_fields: Vec<Field<'a>>,
    },
    Tensor {
        dtype: Dtype,
        shape: Option<Vec<Dimension<'a>>>,
        source_fields: Vec<Field<'a>>,
    },
    SparseTensor {
        dtype: Dtype,
        shape: Option<Vec<Dimension<'a>>>,
        source_fields: Vec<Field<'a>>,
    },
    Sequence {
        element: Box<TypeDocument<'a>>,
        source_fields: Vec<Field<'a>>,
    },
    Map {
        key: Dtype,
        value: Box<TypeDocument<'a>>,
        source_fields: Vec<Field<'a>>,
    },
    Optional {
        element: Box<TypeDocument<'a>>,
        source_fields: Vec<Field<'a>>,
    },
}
#[derive(Debug)]
pub struct TypeDocument<'a> {
    pub(crate) body: Option<TypeBody<'a>>,
    pub(crate) denotation: Option<&'a str>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct ValueInfo<'a> {
    pub(crate) name: &'a str,
    pub(crate) type_document: Option<TypeDocument<'a>>,
    pub(crate) doc_string: Option<&'a str>,
    pub(crate) metadata: Vec<(&'a str, &'a str)>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct Attribute<'a> {
    pub(crate) name: &'a str,
    pub(crate) kind: u64,
    pub(crate) tensors: Vec<TensorDocument<'a>>,
    pub(crate) sparse_tensors: Vec<SparseTensorDocument<'a>>,
    pub(crate) graphs: Vec<GraphDocument<'a>>,
    pub(crate) types: Vec<TypeDocument<'a>>,
    pub(crate) pending: Vec<PendingField<'a>>,
    /// Primitive bodies preserve original packed/unpacked wire fields and raw string bytes.
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct NodeDocument<'a> {
    pub(crate) inputs: Vec<&'a str>,
    pub(crate) outputs: Vec<&'a str>,
    pub(crate) name: Option<&'a str>,
    pub(crate) op_type: &'a str,
    pub(crate) domain: &'a str,
    pub(crate) overload: Option<&'a str>,
    pub(crate) operator_coverage: OperatorCoverage,
    pub(crate) attributes: Vec<Attribute<'a>>,
    pub(crate) metadata: Vec<(&'a str, &'a str)>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorCoverage {
    PendingSchemaLoweringAndBackend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeValidation {
    Pending,
    Checked,
}
#[derive(Debug)]
pub struct Annotation<'a> {
    pub(crate) tensor_name: &'a str,
    pub(crate) parameters: Vec<(&'a str, &'a str)>,
}
#[derive(Debug)]
pub struct GraphDocument<'a> {
    pub(crate) name: Option<&'a str>,
    pub(crate) nodes: Vec<NodeDocument<'a>>,
    pub(crate) initializers: Vec<TensorDocument<'a>>,
    pub(crate) sparse_initializers: Vec<SparseTensorDocument<'a>>,
    pub(crate) inputs: Vec<ValueInfo<'a>>,
    pub(crate) outputs: Vec<ValueInfo<'a>>,
    pub(crate) value_info: Vec<ValueInfo<'a>>,
    pub(crate) annotations: Vec<Annotation<'a>>,
    pub(crate) metadata: Vec<(&'a str, &'a str)>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) captures: Vec<&'a str>,
    pub(crate) scope_validation: ScopeValidation,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct OpsetImportDocument<'a> {
    pub(crate) domain: Option<&'a str>,
    pub(crate) version: Option<u64>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FunctionCoverage {
    PendingIdentityAttributesOpsetsScopeAndBackend,
}
#[derive(Debug)]
pub struct FunctionDocument<'a> {
    pub(crate) name: Option<&'a str>,
    pub(crate) domain: Option<&'a str>,
    pub(crate) overload: Option<&'a str>,
    pub(crate) doc_string: Option<&'a str>,
    pub(crate) inputs: Vec<&'a str>,
    pub(crate) outputs: Vec<&'a str>,
    pub(crate) attributes: Vec<&'a str>,
    pub(crate) defaults: Vec<Attribute<'a>>,
    pub(crate) nodes: Vec<NodeDocument<'a>>,
    pub(crate) opsets: Vec<OpsetImportDocument<'a>>,
    pub(crate) value_info: Vec<ValueInfo<'a>>,
    pub(crate) metadata: Vec<(&'a str, &'a str)>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) coverage: FunctionCoverage,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct ModelDocument<'a> {
    pub(crate) original_bytes: &'a [u8],
    pub(crate) primary_locator: &'a str,
    pub(crate) artifacts: Vec<(&'a str, &'a [u8])>,
    pub(crate) functions: Vec<FunctionDocument<'a>>,
    pub(crate) ir_version: u64,
    pub(crate) graph: GraphDocument<'a>,
    pub(crate) opsets: Vec<(&'a str, u64)>,
    pub(crate) metadata: Vec<(&'a str, &'a str)>,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FunctionLogicalDimension {
    Checked,
    Pending,
}
#[derive(Debug)]
pub struct FunctionLocalChecks<'model, 'source> {
    pub(crate) model: &'model ModelDocument<'source>,
    pub(crate) checked_functions: u64,
    pub(crate) effective_identity: FunctionLogicalDimension,
    pub(crate) input_and_node_ssa: FunctionLogicalDimension,
    pub(crate) declared_output_uniqueness: FunctionLogicalDimension,
    pub(crate) parameter_representation: FunctionLogicalDimension,
    pub(crate) value_info_name_references: FunctionLogicalDimension,
    pub(crate) declared_output_resolution: FunctionLogicalDimension,
    pub(crate) nested_graph_context: FunctionLogicalDimension,
    pub(crate) attribute_reference_and_default_binding: FunctionLogicalDimension,
    pub(crate) operator_schema_and_import_compatibility: FunctionLogicalDimension,
    pub(crate) call_cycles_and_expansion: FunctionLogicalDimension,
    pub(crate) backend_execution: FunctionLogicalDimension,
}
#[derive(Debug)]
pub enum FunctionLocalValidation<'model, 'source> {
    PendingUnsupportedIr {
        model: &'model ModelDocument<'source>,
        ir: u64,
    },
    Checked(FunctionLocalChecks<'model, 'source>),
}

fn singular_message<'a>(
    fields: &[Field<'a>],
    number: u32,
    budget: &mut ModelBudget,
) -> Result<Vec<&'a [u8]>, OnnxError> {
    budget.work(fields.len() as u64)?;
    let mut messages = Vec::new();
    for field in fields.iter().filter(|field| field.number == number) {
        let message = bytes(field)?;
        budget.object()?;
        retain(&mut messages, message)?;
    }
    Ok(messages)
}

fn optional_text<'a>(
    fields: &[Field<'a>],
    number: u32,
    budget: &mut ModelBudget,
) -> Result<Option<&'a str>, OnnxError> {
    one(fields, number)?
        .map(|field| budget.text(field))
        .transpose()
}
fn required_text<'a>(
    fields: &[Field<'a>],
    number: u32,
    budget: &mut ModelBudget,
) -> Result<&'a str, OnnxError> {
    optional_text(fields, number, budget)?.ok_or(OnnxError::Schema("required structural string"))
}
fn pending<'a>(
    field: &Field<'a>,
    feature: &'static str,
    values: &mut Vec<PendingField<'a>>,
    budget: &mut ModelBudget,
) -> Result<(), OnnxError> {
    budget.object()?;
    if let WireValue::Bytes(data) = field.value {
        budget.tensors.wire.metadata(data.len() as u64)?;
    }
    retain(
        values,
        PendingField {
            feature,
            source_frame: field.raw,
        },
    )
}
fn metadata<'a>(
    fields: &[Field<'a>],
    number: u32,
    depth: u32,
    budget: &mut ModelBudget,
) -> Result<Vec<(&'a str, &'a str)>, OnnxError> {
    let mut entries = Vec::new();
    for field in fields.iter().filter(|field| field.number == number) {
        budget.object()?;
        let pair = entry(
            field,
            budget.tensors.limits,
            &mut budget.tensors.wire,
            depth,
            true,
        )?
        .require_pair()?;
        budget.work(1)?;
        for &(key, _) in &entries {
            if budget.equal(key, pair.0)? {
                return Err(OnnxError::Conflict);
            }
        }
        retain(&mut entries, pair)?;
    }
    Ok(entries)
}

fn read_type_shape<'a>(
    fields: &[Field<'a>],
    depth: u32,
    selected: bool,
    budget: &mut ModelBudget,
) -> Result<Option<Vec<Dimension<'a>>>, OnnxError> {
    let messages = singular_message(fields, 2, budget)?;
    if messages.is_empty() {
        return Ok(None);
    }
    let dimensions = budget.message(messages, depth)?;
    let mut shape = Vec::new();
    for dimension in dimensions.iter().filter(|field| field.number == 1) {
        if shape.len() as u64 >= budget.tensors.limits.rank {
            return Err(OnnxError::Limit("rank"));
        }
        charge_count(
            &mut budget.tensors.usage.shape_elements,
            budget.tensors.limits.shape_elements,
            "shape elements",
        )?;
        budget.object()?;
        let fields = budget.message([bytes(dimension)?], depth + 1)?;
        budget.work(fields.len() as u64)?;
        for field in &fields {
            match field.number {
                1 => {
                    scalar(field)?;
                }
                2 | 3 => {
                    budget.text(field)?;
                }
                _ => {}
            }
        }
        let denotation = optional_text(&fields, 3, budget)?;
        let choice = fields
            .iter()
            .rev()
            .find(|field| matches!(field.number, 1 | 2));
        let dimension = match choice {
            None => Dimension::Unknown { denotation },
            Some(field) if field.number == 1 => {
                let value = scalar(field)?;
                if selected && value > i64::MAX as u64 {
                    return Err(OnnxError::InvalidGeometry);
                }
                Dimension::Value { value, denotation }
            }
            Some(field) => Dimension::Symbol {
                name: budget.text(field)?,
                denotation,
            },
        };
        retain(&mut shape, dimension)?;
    }
    Ok(Some(shape))
}
fn type_dtype(fields: &[Field<'_>], number: u32, ir: u64) -> Result<Option<Dtype>, OnnxError> {
    one(fields, number)?
        .map(|field| {
            let id = scalar(field)?;
            DTYPES
                .iter()
                .find(|dtype| u64::from(dtype.id) == id)
                .copied()
                .ok_or(OnnxError::UnknownDtype)
                .and_then(|dtype| {
                    if dtype.supports_ir(ir) {
                        Ok(dtype)
                    } else {
                        Err(OnnxError::Schema("dtype not supported in source IR"))
                    }
                })
        })
        .transpose()
}
fn read_type_body<'a>(
    number: u32,
    fields: Vec<Field<'a>>,
    depth: u32,
    selected: bool,
    ir: u64,
    budget: &mut ModelBudget,
    pending_fields: &mut Vec<PendingField<'a>>,
) -> Result<Option<TypeBody<'a>>, OnnxError> {
    budget.object()?;
    budget.work(fields.len() as u64)?;
    let mut opaque_domain = None;
    let mut opaque_name = None;
    for field in &fields {
        match (number, field.number) {
            (7, 1) => opaque_domain = Some(budget.text(field)?),
            (7, 2) => opaque_name = Some(budget.text(field)?),
            (1 | 8, 1) | (5, 1) => {
                scalar(field)?;
            }
            (1 | 8, 2) | (4 | 9, 1) | (5, 2) => {
                bytes(field)?;
            }
            _ => {
                pending(field, "unknown type body field", pending_fields, budget)?;
                #[cfg(test)]
                TYPE_BODY_PENDING_ITEMS_RETAINED.with(|count| count.set(count.get() + 1));
            }
        }
    }
    if number == 7 {
        if !selected {
            return Ok(None);
        }
        return Ok(Some(TypeBody::Opaque {
            domain: opaque_domain,
            name: opaque_name,
            binding: OpaqueBinding::PendingLogicalRuntimeDomain,
            source_fields: fields,
        }));
    }
    if selected && number == 8 && ir < 4 {
        return Err(OnnxError::Schema(
            "sparse type before retained IR4 boundary",
        ));
    }
    if selected && number == 9 && ir < 8 {
        return Err(OnnxError::Schema("type introduced in IR8"));
    }
    if matches!(number, 1 | 8) {
        let shape = read_type_shape(&fields, depth + 1, selected, budget)?;
        if !selected {
            return Ok(None);
        }
        let dtype = type_dtype(&fields, 1, ir)?;
        let Some(dtype) = dtype else {
            if selected {
                return Err(OnnxError::Schema("type element dtype"));
            }
            return Ok(None);
        };
        return Ok(Some(if number == 1 {
            TypeBody::Tensor {
                dtype,
                shape,
                source_fields: fields,
            }
        } else {
            TypeBody::SparseTensor {
                dtype,
                shape,
                source_fields: fields,
            }
        }));
    }
    let child_field = if number == 5 { 2 } else { 1 };
    let child_messages = singular_message(&fields, child_field, budget)?;
    let child = if child_messages.is_empty() {
        None
    } else {
        Some(read_type(child_messages, depth + 1, selected, ir, budget)?)
    };
    let key = if selected && number == 5 {
        type_dtype(&fields, 1, ir)?
    } else {
        None
    };
    if let Some(key) = key
        && !matches!(key.id, 2..=8 | 12 | 13)
    {
        return Err(OnnxError::Schema("map key dtype"));
    }
    let Some(child) = child else {
        if selected {
            return Err(OnnxError::Schema("type child"));
        }
        return Ok(None);
    };
    if number == 5 && key.is_none() {
        if selected {
            return Err(OnnxError::Schema("map key dtype"));
        }
        return Ok(None);
    }
    budget.object()?;
    let child = Box::new(child);
    #[cfg(test)]
    TYPE_BOXES_CREATED.with(|count| count.set(count.get() + 1));
    Ok(Some(match number {
        4 => TypeBody::Sequence {
            element: child,
            source_fields: fields,
        },
        5 => TypeBody::Map {
            key: key.ok_or(OnnxError::Schema("map key dtype"))?,
            value: child,
            source_fields: fields,
        },
        9 => TypeBody::Optional {
            element: child,
            source_fields: fields,
        },
        _ => return Err(OnnxError::Schema("type body")),
    }))
}
fn read_type<'a>(
    messages: impl IntoIterator<Item = &'a [u8]>,
    depth: u32,
    selected: bool,
    ir: u64,
    budget: &mut ModelBudget,
) -> Result<TypeDocument<'a>, OnnxError> {
    read_type_document(messages, depth, selected, selected, ir, budget)
}
/// `body_required` refuses a selected TypeProto whose `value` oneof is not set. ONNX requires the
/// type only for top-level graph inputs and outputs (onnx.proto `ValueInfoProto.type`; checker
/// `check_value_info` returns before `enforce_has_field(value_info, type)` outside the main
/// graph), so a nested graph's inputs/outputs and every `value_info` entry may carry `type {}`.
fn read_type_document<'a>(
    messages: impl IntoIterator<Item = &'a [u8]>,
    depth: u32,
    selected: bool,
    body_required: bool,
    ir: u64,
    budget: &mut ModelBudget,
) -> Result<TypeDocument<'a>, OnnxError> {
    budget.object()?;
    let fields = budget.message(messages, depth)?;
    let mut denotation = None;
    for field in fields.iter().filter(|field| field.number == 6) {
        denotation = Some(budget.text(field)?);
    }
    let mut result = TypeDocument {
        body: None,
        denotation,
        pending: Vec::new(),
        source_fields: Vec::new(),
    };
    budget.work(fields.len() as u64)?;
    let mut choice = None;
    let mut messages = Vec::new();
    for field in &fields {
        if !matches!(field.number, 1 | 4 | 5 | 7 | 8 | 9) {
            if field.number != 6 {
                pending(
                    field,
                    "unknown TypeProto field",
                    &mut result.pending,
                    budget,
                )?;
            }
            continue;
        }
        if choice.is_some_and(|number| number != field.number) {
            let discarded = budget.message(messages.drain(..), depth + 1)?;
            read_type_body(
                choice.ok_or(OnnxError::Schema("type body"))?,
                discarded,
                depth + 1,
                false,
                ir,
                budget,
                &mut result.pending,
            )?;
        }
        choice = Some(field.number);
        budget.object()?;
        retain(&mut messages, bytes(field)?)?;
    }
    if let Some(number) = choice {
        let body = budget.message(messages, depth + 1)?;
        result.body = read_type_body(
            number,
            body,
            depth + 1,
            selected,
            ir,
            budget,
            &mut result.pending,
        )?;
    } else if selected && body_required && result.pending.is_empty() {
        return Err(OnnxError::Schema("type body"));
    }
    result.source_fields = fields;
    Ok(result)
}
fn has_top_io_type(value: &ValueInfo<'_>) -> bool {
    value
        .type_document
        .as_ref()
        .is_some_and(|document| match &document.body {
            Some(TypeBody::Tensor { shape, .. } | TypeBody::SparseTensor { shape, .. }) => {
                shape.is_some()
            }
            Some(_) => true,
            None => !document.pending.is_empty(),
        })
}
fn read_value<'a>(
    field: &Field<'a>,
    depth: u32,
    ir: u64,
    body_required: bool,
    budget: &mut ModelBudget,
) -> Result<ValueInfo<'a>, OnnxError> {
    budget.object()?;
    let fields = budget.message([bytes(field)?], depth)?;
    let mut name = None;
    let mut doc_string = None;
    let mut pending_fields = Vec::new();
    for field in &fields {
        match field.number {
            1 => name = Some(budget.text(field)?),
            3 => doc_string = Some(budget.text(field)?),
            2 | 4 => {}
            _ => pending(
                field,
                "unknown ValueInfo field",
                &mut pending_fields,
                budget,
            )?,
        }
    }
    let name = name.ok_or(OnnxError::Schema("required structural string"))?;
    if name.is_empty() {
        return Err(OnnxError::Schema("empty value name"));
    }
    let type_messages = singular_message(&fields, 2, budget)?;
    let type_document = if type_messages.is_empty() {
        None
    } else {
        Some(read_type_document(
            type_messages,
            depth + 1,
            true,
            body_required,
            ir,
            budget,
        )?)
    };
    let metadata = metadata(&fields, 4, depth + 1, budget)?;
    Ok(ValueInfo {
        name,
        type_document,
        doc_string,
        metadata,
        pending: pending_fields,
        source_fields: fields,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataKind {
    Tensor,
    SparseTensor,
    Sequence,
    Map,
    Optional,
}
impl DataKind {
    fn from_body_field(number: u32) -> Option<Self> {
        match number {
            3 => Some(Self::Tensor),
            4 => Some(Self::SparseTensor),
            5 => Some(Self::Sequence),
            6 => Some(Self::Map),
            7 => Some(Self::Optional),
            _ => None,
        }
    }
    fn category(self) -> u64 {
        match self {
            Self::Tensor => 1,
            Self::SparseTensor => 2,
            Self::Sequence => 3,
            Self::Map => 4,
            Self::Optional => 5,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataProfile {
    SourceProfileChecked,
    PendingRecursiveLogicalTypes,
    PendingOptionalCheckerCategory,
    PendingMapKeyInterpretationAndDeepTypes,
}
#[derive(Debug)]
pub struct PendingDataDocument<'a> {
    pub(crate) kind: DataKind,
    pub(crate) name: Option<&'a str>,
    pub(crate) declared_scalar: Option<u64>,
    pub(crate) source_fields: Vec<Field<'a>>,
    pub(crate) children: Vec<DataDocument<'a>>,
}
#[derive(Debug)]
pub enum DataDocument<'a> {
    Pending(PendingDataDocument<'a>),
    Tensor(TensorDocument<'a>),
    SparseTensor(Box<SparseTensorDocument<'a>>),
    Sequence(SequenceDocument<'a>),
    Map(MapDocument<'a>),
    Optional(OptionalDocument<'a>),
}
impl DataDocument<'_> {
    pub fn kind(&self) -> DataKind {
        match self {
            Self::Pending(document) => document.kind,
            Self::Tensor(_) => DataKind::Tensor,
            Self::SparseTensor(_) => DataKind::SparseTensor,
            Self::Sequence(_) => DataKind::Sequence,
            Self::Map(_) => DataKind::Map,
            Self::Optional(_) => DataKind::Optional,
        }
    }
}
#[derive(Debug)]
pub struct SequenceDocument<'a> {
    pub(crate) name: Option<&'a str>,
    pub(crate) element_category: u64,
    pub(crate) elements: Vec<DataDocument<'a>>,
    pub(crate) profile: DataProfile,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct OptionalDocument<'a> {
    pub(crate) name: Option<&'a str>,
    pub(crate) element_category: u64,
    pub(crate) body: Option<Box<DataDocument<'a>>>,
    pub(crate) profile: DataProfile,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}
#[derive(Debug)]
pub struct MapDocument<'a> {
    pub(crate) name: Option<&'a str>,
    pub(crate) key_dtype_id: u64,
    pub(crate) integer_key_count: u64,
    pub(crate) string_keys: Vec<&'a [u8]>,
    pub(crate) values: Box<SequenceDocument<'a>>,
    pub(crate) profile: DataProfile,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}

pub fn read_data<'a>(
    kind: DataKind,
    message: &'a [u8],
    artifacts: &[(&'a str, &'a [u8])],
    ir: u64,
    budget: &mut ModelBudget,
) -> Result<DataDocument<'a>, OnnxError> {
    read_data_at_depth(kind, [message], artifacts, ir, 0, true, budget)
}
fn read_data_at_depth<'a>(
    kind: DataKind,
    messages: impl IntoIterator<Item = &'a [u8]>,
    artifacts: &[(&'a str, &'a [u8])],
    ir: u64,
    depth: u32,
    selected: bool,
    budget: &mut ModelBudget,
) -> Result<DataDocument<'a>, OnnxError> {
    if selected && !supported_ir(ir) {
        return Err(OnnxError::UnsupportedIr(ir));
    }
    match kind {
        DataKind::Tensor => {
            budget.object()?;
            match read_tensor_at_depth(
                messages,
                artifacts,
                &mut budget.tensors,
                depth,
                selected,
                ir,
            )? {
                TensorSourceDocument::Selected(tensor) => Ok(DataDocument::Tensor(tensor)),
                TensorSourceDocument::Pending(tensor) => Ok(DataDocument::Pending(tensor)),
            }
        }
        DataKind::SparseTensor => {
            match read_sparse(messages, depth, ir, artifacts, selected, budget)? {
                SparseSourceDocument::Selected(tensor) => Ok(DataDocument::SparseTensor(tensor)),
                SparseSourceDocument::Pending(tensor) => Ok(DataDocument::Pending(tensor)),
            }
        }
        _ => {
            budget.object()?;
            let fields = budget.message(messages, depth)?;
            let mut name = None;
            let mut category = None;
            for field in &fields {
                budget.work(1)?;
                match field.number {
                    1 => name = Some(budget.text(field)?),
                    2 => category = Some(scalar(field)?),
                    _ => {}
                }
            }
            if selected && category.is_none() {
                return Err(OnnxError::Schema("detached data category"));
            }
            match kind {
                DataKind::Sequence => read_sequence_data(
                    fields,
                    (name, category),
                    artifacts,
                    ir,
                    depth,
                    selected,
                    budget,
                ),
                DataKind::Optional => read_optional_data(
                    fields,
                    (name, category),
                    artifacts,
                    ir,
                    depth,
                    selected,
                    budget,
                ),
                DataKind::Map => read_map_data(
                    fields,
                    (name, category),
                    artifacts,
                    ir,
                    depth,
                    selected,
                    budget,
                ),
                _ => Err(OnnxError::Schema("detached data kind")),
            }
        }
    }
}
fn category_profile(category: u64) -> Result<DataProfile, OnnxError> {
    match category {
        1 | 2 => Ok(DataProfile::SourceProfileChecked),
        3 | 4 => Ok(DataProfile::PendingRecursiveLogicalTypes),
        5 => Ok(DataProfile::PendingOptionalCheckerCategory),
        _ => Err(OnnxError::Schema("selected data category")),
    }
}
fn read_sequence_data<'a>(
    fields: Vec<Field<'a>>,
    header: (Option<&'a str>, Option<u64>),
    artifacts: &[(&'a str, &'a [u8])],
    ir: u64,
    depth: u32,
    selected: bool,
    budget: &mut ModelBudget,
) -> Result<DataDocument<'a>, OnnxError> {
    let (name, category) = header;
    let logical = selected && category.is_some_and(|category| (1..=5).contains(&category));
    let mut elements = Vec::new();
    let mut pending_fields = Vec::new();
    let mut leaf_dtype = None;
    for field in &fields {
        budget.work(1)?;
        if let Some(kind) = DataKind::from_body_field(field.number) {
            let source = bytes(field)?;
            budget.object()?;
            let element =
                read_data_at_depth(kind, [source], artifacts, ir, depth + 1, logical, budget)?;
            if logical && Some(kind.category()) != category {
                return Err(OnnxError::Schema("sequence body category"));
            }
            let dtype = match &element {
                DataDocument::Tensor(tensor) => Some(tensor.dtype.id),
                DataDocument::SparseTensor(tensor) => Some(tensor.values.dtype.id),
                _ => None,
            };
            if let Some(dtype) = dtype
                && logical
                && matches!(category, Some(1 | 2))
            {
                if leaf_dtype.is_some_and(|previous| previous != dtype) {
                    return Err(OnnxError::Schema("sequence tensor dtype homogeneity"));
                }
                leaf_dtype = Some(dtype);
            }
            retain(&mut elements, element)?;
            #[cfg(test)]
            DATA_ITEMS_RETAINED.with(|count| count.set(count.get() + 1));
        } else if !matches!(field.number, 1 | 2) {
            pending(
                field,
                "unknown SequenceProto field",
                &mut pending_fields,
                budget,
            )?;
        }
    }
    if !logical {
        return Ok(DataDocument::Pending(PendingDataDocument {
            kind: DataKind::Sequence,
            name,
            declared_scalar: category,
            source_fields: fields,
            children: elements,
        }));
    }
    let category = category.ok_or(OnnxError::Schema("detached data category"))?;
    Ok(DataDocument::Sequence(SequenceDocument {
        name,
        element_category: category,
        elements,
        profile: category_profile(category)?,
        pending: pending_fields,
        source_fields: fields,
    }))
}
fn read_optional_data<'a>(
    fields: Vec<Field<'a>>,
    header: (Option<&'a str>, Option<u64>),
    artifacts: &[(&'a str, &'a [u8])],
    ir: u64,
    depth: u32,
    selected: bool,
    budget: &mut ModelBudget,
) -> Result<DataDocument<'a>, OnnxError> {
    let (name, category) = header;
    let logical = selected && category.is_some_and(|category| (1..=5).contains(&category));
    let mut selected_body = None;
    let mut children = Vec::new();
    let mut pending_fields = Vec::new();
    for number in 3..=7 {
        let messages = singular_message(&fields, number, budget)?;
        if messages.is_empty() {
            continue;
        }
        let kind =
            DataKind::from_body_field(number).ok_or(OnnxError::Schema("optional body kind"))?;
        budget.object()?;
        let body = read_data_at_depth(kind, messages, artifacts, ir, depth + 1, logical, budget)?;
        if logical && Some(kind.category()) != category {
            return Err(OnnxError::Schema("optional body category"));
        }
        if logical {
            let body = Box::new(body);
            #[cfg(test)]
            DATA_BOXES_CREATED.with(|count| count.set(count.get() + 1));
            selected_body = Some(body);
        } else {
            retain(&mut children, body)?;
            #[cfg(test)]
            PENDING_CHILDREN_RETAINED.with(|count| count.set(count.get() + 1));
        }
    }
    budget.work(fields.len() as u64)?;
    for field in fields
        .iter()
        .filter(|field| !(1..=7).contains(&field.number))
    {
        pending(
            field,
            "unknown OptionalProto field",
            &mut pending_fields,
            budget,
        )?;
    }
    if !logical && !(selected && category == Some(0) && children.is_empty()) {
        return Ok(DataDocument::Pending(PendingDataDocument {
            kind: DataKind::Optional,
            name,
            declared_scalar: category,
            source_fields: fields,
            children,
        }));
    }
    let category = category.ok_or(OnnxError::Schema("detached data category"))?;
    let profile = if category == 0 && selected_body.is_none() {
        DataProfile::SourceProfileChecked
    } else {
        category_profile(category)?
    };
    Ok(DataDocument::Optional(OptionalDocument {
        name,
        element_category: category,
        body: selected_body,
        profile,
        pending: pending_fields,
        source_fields: fields,
    }))
}
fn read_map_data<'a>(
    fields: Vec<Field<'a>>,
    header: (Option<&'a str>, Option<u64>),
    artifacts: &[(&'a str, &'a [u8])],
    ir: u64,
    depth: u32,
    selected: bool,
    budget: &mut ModelBudget,
) -> Result<DataDocument<'a>, OnnxError> {
    let (name, key_dtype_id) = header;
    if selected && !key_dtype_id.is_some_and(|dtype| matches!(dtype, 2..=8 | 12 | 13)) {
        return Err(OnnxError::UnsupportedDataKeyType(key_dtype_id.unwrap_or(0)));
    }
    let mut integer_key_count = 0u64;
    let mut string_keys = Vec::new();
    let mut pending_fields = Vec::new();
    for field in &fields {
        budget.work(1)?;
        match field.number {
            1 | 2 | 5 => {}
            3 => {
                budget.work(field.raw.len() as u64)?;
                let count = visit_varints(field, &mut budget.tensors.wire, |_| Ok(()))?;
                integer_key_count = integer_key_count
                    .checked_add(count)
                    .ok_or(OnnxError::Overflow)?;
            }
            4 => {
                let value = bytes(field)?;
                if value.len() as u64 > budget.tensors.limits.string_bytes {
                    return Err(OnnxError::Limit("string bytes"));
                }
                budget.tensors.wire.metadata(value.len() as u64)?;
                if selected {
                    budget.object()?;
                    retain(&mut string_keys, value)?;
                }
            }
            _ => pending(field, "unknown MapProto field", &mut pending_fields, budget)?,
        }
    }
    let messages = singular_message(&fields, 5, budget)?;
    if !selected {
        let mut children = Vec::new();
        if !messages.is_empty() {
            budget.object()?;
            let child = read_data_at_depth(
                DataKind::Sequence,
                messages,
                artifacts,
                ir,
                depth + 1,
                false,
                budget,
            )?;
            retain(&mut children, child)?;
            #[cfg(test)]
            PENDING_CHILDREN_RETAINED.with(|count| count.set(count.get() + 1));
        }
        return Ok(DataDocument::Pending(PendingDataDocument {
            kind: DataKind::Map,
            name,
            declared_scalar: key_dtype_id,
            source_fields: fields,
            children,
        }));
    }
    let key_dtype_id = key_dtype_id.ok_or(OnnxError::Schema("detached data category"))?;
    if integer_key_count != 0 && !string_keys.is_empty() {
        return Err(OnnxError::Schema("map conflicting key bodies"));
    }
    if (key_dtype_id == 8 && integer_key_count != 0)
        || (key_dtype_id != 8 && !string_keys.is_empty())
    {
        return Err(OnnxError::Schema("map key body category"));
    }
    if messages.is_empty() {
        return Err(OnnxError::Schema("map values"));
    }
    budget.object()?;
    let values = read_data_at_depth(
        DataKind::Sequence,
        messages,
        artifacts,
        ir,
        depth + 1,
        true,
        budget,
    )?;
    let values = match values {
        DataDocument::Sequence(values) => values,
        DataDocument::Pending(values) => {
            let mut children = Vec::new();
            retain(&mut children, DataDocument::Pending(values))?;
            #[cfg(test)]
            PENDING_CHILDREN_RETAINED.with(|count| count.set(count.get() + 1));
            return Ok(DataDocument::Pending(PendingDataDocument {
                kind: DataKind::Map,
                name,
                declared_scalar: Some(key_dtype_id),
                source_fields: fields,
                children,
            }));
        }
        _ => return Err(OnnxError::Schema("map values kind")),
    };
    let keys = if key_dtype_id == 8 {
        string_keys.len() as u64
    } else {
        integer_key_count
    };
    if keys != values.elements.len() as u64 {
        return Err(OnnxError::Schema("map key/value cardinality"));
    }
    let profile = if !(1..=4).contains(&values.element_category) {
        DataProfile::PendingOptionalCheckerCategory
    } else {
        DataProfile::PendingMapKeyInterpretationAndDeepTypes
    };
    let values = Box::new(values);
    #[cfg(test)]
    DATA_BOXES_CREATED.with(|count| count.set(count.get() + 1));
    Ok(DataDocument::Map(MapDocument {
        name,
        key_dtype_id,
        integer_key_count,
        string_keys,
        values,
        profile,
        pending: pending_fields,
        source_fields: fields,
    }))
}

#[cfg(test)]
thread_local! {
    static DATA_BOXES_CREATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PENDING_CHILDREN_RETAINED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DATA_ITEMS_RETAINED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseValidation {
    SourceProfileChecked,
    PendingScalarOrZeroDenseGeometry,
    PendingExternalIndexData,
}
#[derive(Debug)]
pub struct SparseTensorDocument<'a> {
    pub(crate) values: TensorDocument<'a>,
    pub(crate) indices: Option<TensorDocument<'a>>,
    pub(crate) shape: Vec<u64>,
    pub(crate) validation: SparseValidation,
    pub(crate) pending: Vec<PendingField<'a>>,
    pub(crate) source_fields: Vec<Field<'a>>,
}

#[derive(Debug)]
enum SparseSourceDocument<'a> {
    Selected(Box<SparseTensorDocument<'a>>),
    Pending(PendingDataDocument<'a>),
}
impl<'a> SparseSourceDocument<'a> {
    fn require_selected(self) -> Result<Box<SparseTensorDocument<'a>>, OnnxError> {
        match self {
            Self::Selected(tensor) => Ok(tensor),
            Self::Pending(_) => Err(OnnxError::Schema("selected sparse tensor authority")),
        }
    }
}
fn read_sparse<'a>(
    messages: impl IntoIterator<Item = &'a [u8]>,
    depth: u32,
    ir: u64,
    artifacts: &[(&'a str, &'a [u8])],
    selected: bool,
    budget: &mut ModelBudget,
) -> Result<SparseSourceDocument<'a>, OnnxError> {
    if selected && ir < 6 {
        return Err(OnnxError::Schema("sparse constant requires IR6"));
    }
    if selected {
        budget.object()?;
    }
    budget.object()?;
    let fields = budget.message(messages, depth)?;
    let mut shape = Vec::new();
    let mut shape_count = 0u64;
    let mut pending_fields = Vec::new();
    for field in &fields {
        match field.number {
            1 | 2 => {}
            3 => {
                visit_varints(field, &mut budget.tensors.wire, |value| {
                    if selected && value > i64::MAX as u64 {
                        return Err(OnnxError::InvalidGeometry);
                    }
                    if shape_count >= budget.tensors.limits.rank {
                        return Err(OnnxError::Limit("rank"));
                    }
                    if budget.tensors.usage.shape_elements >= budget.tensors.limits.shape_elements {
                        return Err(OnnxError::Limit("shape elements"));
                    }
                    budget.tensors.usage.shape_elements = budget
                        .tensors
                        .usage
                        .shape_elements
                        .checked_add(1)
                        .ok_or(OnnxError::Overflow)?;
                    shape_count = shape_count.checked_add(1).ok_or(OnnxError::Overflow)?;
                    if selected {
                        retain(&mut shape, value)?;
                    }
                    Ok(())
                })?;
            }
            _ => pending(
                field,
                "unknown sparse tensor field",
                &mut pending_fields,
                budget,
            )?,
        }
    }
    let value_messages = singular_message(&fields, 1, budget)?;
    if !selected {
        let index_messages = singular_message(&fields, 2, budget)?;
        let mut children = Vec::new();
        for messages in [value_messages, index_messages] {
            if messages.is_empty() {
                continue;
            }
            budget.object()?;
            let TensorSourceDocument::Pending(child) = read_tensor_at_depth(
                messages,
                artifacts,
                &mut budget.tensors,
                depth + 1,
                false,
                ir,
            )?
            else {
                return Err(OnnxError::Schema("pending sparse tensor child"));
            };
            retain(&mut children, DataDocument::Pending(child))?;
            #[cfg(test)]
            PENDING_CHILDREN_RETAINED.with(|count| count.set(count.get() + 1));
        }
        return Ok(SparseSourceDocument::Pending(PendingDataDocument {
            kind: DataKind::SparseTensor,
            name: None,
            declared_scalar: None,
            source_fields: fields,
            children,
        }));
    }
    if value_messages.is_empty() {
        return Err(OnnxError::Schema("sparse values"));
    }
    budget.object()?;
    let values = read_tensor_at_depth(
        value_messages,
        artifacts,
        &mut budget.tensors,
        depth + 1,
        true,
        ir,
    )?
    .require_selected()?;
    if values.shape.len() != 1 {
        return Err(OnnxError::InvalidGeometry);
    }
    let nnz = values.shape[0];
    let index_messages = singular_message(&fields, 2, budget)?;
    let indices = if index_messages.is_empty() {
        if nnz != 0 {
            return Err(OnnxError::Schema("sparse indices"));
        }
        None
    } else {
        budget.object()?;
        let indices = read_tensor_at_depth(
            index_messages,
            artifacts,
            &mut budget.tensors,
            depth + 1,
            true,
            ir,
        )?
        .require_selected()?;
        let rank = shape.len() as u64;
        if indices.dtype.id != 7 || !(indices.shape == [nnz] || indices.shape == [nnz, rank]) {
            return Err(OnnxError::InvalidGeometry);
        }
        nnz.checked_mul(if indices.shape.len() == 1 { 1 } else { rank })
            .ok_or(OnnxError::Overflow)?;
        Some(indices)
    };
    let validation = if shape.is_empty() || shape.contains(&0) {
        SparseValidation::PendingScalarOrZeroDenseGeometry
    } else if indices
        .as_ref()
        .is_some_and(|indices| matches!(indices.payload, Payload::ExternalUnresolved { .. }))
    {
        SparseValidation::PendingExternalIndexData
    } else {
        let elements = shape.iter().try_fold(1_u64, |count, &extent| {
            count.checked_mul(extent).ok_or(OnnxError::Overflow)
        })?;
        if let Some(indices) = &indices {
            validate_sparse_indices(indices, &shape, elements, budget)?;
        }
        SparseValidation::SourceProfileChecked
    };
    let tensor = Box::new(SparseTensorDocument {
        values,
        indices,
        shape,
        validation,
        pending: pending_fields,
        source_fields: fields,
    });
    #[cfg(test)]
    DATA_BOXES_CREATED.with(|count| count.set(count.get() + 1));
    Ok(SparseSourceDocument::Selected(tensor))
}

/// This is an additional semantic pass after original TensorProto wire and typed validation.
fn visit_sparse_indices(
    tensor: &TensorDocument<'_>,
    budget: &mut ModelBudget,
    mut visit: impl FnMut(i64) -> Result<(), OnnxError>,
) -> Result<(), OnnxError> {
    match &tensor.payload {
        Payload::Raw(data) | Payload::External { bytes: data, .. } => {
            for lane in data.as_chunks::<8>().0 {
                budget.sparse_access(8, 9)?;
                let lane: [u8; 8] = *lane;
                let value = i64::from_le_bytes(lane);
                #[cfg(test)]
                SPARSE_READ_OBSERVATIONS.with(|count| count.set(count.get() + 8));
                visit(value)?;
            }
        }
        Payload::Typed { .. } => {
            for field in &tensor.fields {
                budget.sparse_scan()?;
                if field.number != 7 {
                    continue;
                }
                match field.value {
                    WireValue::Varint(value) => {
                        budget.sparse_access(0, field.raw.len() as u64 + 1)?;
                        #[cfg(test)]
                        SPARSE_SCALAR_OBSERVATIONS.with(|count| count.set(count.get() + 1));
                        visit(value as i64)?;
                    }
                    WireValue::Bytes(data) => {
                        let mut position = 0;
                        while position < data.len() {
                            let bound = (data.len() - position).min(10) as u64;
                            budget.sparse_access(bound, bound + 1)?;
                            let before = position;
                            let value = protobuf::read_varint(data, &mut position)?;
                            #[cfg(test)]
                            SPARSE_READ_OBSERVATIONS
                                .with(|count| count.set(count.get() + (position - before) as u64));
                            #[cfg(not(test))]
                            let _ = before;
                            visit(value as i64)?;
                        }
                    }
                    _ => return Err(OnnxError::Schema("sparse int64 wire")),
                }
            }
        }
        Payload::ExternalUnresolved { .. } => {
            return Err(OnnxError::Schema("unresolved external sparse indices"));
        }
    }
    Ok(())
}

fn validate_sparse_indices(
    indices: &TensorDocument<'_>,
    shape: &[u64],
    elements: u64,
    budget: &mut ModelBudget,
) -> Result<(), OnnxError> {
    let tuple = indices.shape.len() == 2;
    let mut axis = 0usize;
    let mut key = 0u64;
    let mut previous = None;
    visit_sparse_indices(indices, budget, |value| {
        let value = u64::try_from(value).map_err(|_| OnnxError::InvalidValue)?;
        if tuple {
            if value >= shape[axis] {
                return Err(OnnxError::InvalidValue);
            }
            key = key
                .checked_mul(shape[axis])
                .and_then(|key| key.checked_add(value))
                .ok_or(OnnxError::Overflow)?;
            axis += 1;
            if axis != shape.len() {
                return Ok(());
            }
            axis = 0;
        } else {
            if value >= elements {
                return Err(OnnxError::InvalidValue);
            }
            key = value;
        }
        if previous.is_some_and(|previous| previous >= key) {
            return Err(OnnxError::InvalidValue);
        }
        previous = Some(key);
        key = 0;
        Ok(())
    })?;
    if axis != 0 {
        return Err(OnnxError::InvalidGeometry);
    }
    Ok(())
}

#[cfg(test)]
std::thread_local! {
    static SPARSE_READ_OBSERVATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SPARSE_SCALAR_OBSERVATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn read_attribute<'a>(
    field: &Field<'a>,
    depth: u32,
    ir: u64,
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut ModelBudget,
) -> Result<Attribute<'a>, OnnxError> {
    charge_count(
        &mut budget.usage.attributes,
        budget.limits.attributes,
        "attributes",
    )?;
    budget.object()?;
    let fields = budget.message([bytes(field)?], depth)?;
    let mut name = None;
    let mut declared = None;
    let payload_kind = |number| match number {
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        9 => 8,
        10 => 9,
        11 => 10,
        22 => 11,
        23 => 12,
        14 => 13,
        15 => 14,
        _ => 0,
    };
    let mut inferred = None;
    for field in &fields {
        match field.number {
            1 => name = Some(budget.text(field)?),
            20 => declared = Some(scalar(field)?),
            _ => {}
        }
        let kind = payload_kind(field.number);
        if kind != 0 {
            if inferred.is_some_and(|value| value != kind) {
                return Err(OnnxError::Conflict);
            }
            inferred = Some(kind);
        }
    }
    let name = name.ok_or(OnnxError::Schema("required structural string"))?;
    if name.is_empty() {
        return Err(OnnxError::Schema("empty attribute name"));
    }
    let mut attribute = Attribute {
        name,
        kind: 0,
        tensors: Vec::new(),
        sparse_tensors: Vec::new(),
        graphs: Vec::new(),
        types: Vec::new(),
        pending: Vec::new(),
        source_fields: Vec::new(),
    };
    attribute.kind = declared.or(inferred.filter(|_| ir < 2)).unwrap_or(0);
    if attribute.kind > 14 {
        return Err(OnnxError::Schema("unknown attribute discriminator"));
    }
    if inferred.is_some_and(|kind| kind != attribute.kind) {
        return Err(OnnxError::Conflict);
    }
    let reference = one(&fields, 21)?;
    if attribute.kind == 0
        || (inferred.is_none() && matches!(attribute.kind, 1..=5 | 11 | 13) && reference.is_none())
    {
        return Err(OnnxError::Schema("attribute body or discriminator"));
    }
    for field in &fields {
        match field.number {
            1 | 20 => {}
            2 => {
                if !matches!(field.value, WireValue::Fixed32(_)) {
                    return Err(OnnxError::Schema("attribute float"));
                }
            }
            3 => {
                scalar(field)?;
            }
            4 | 9 => {
                let data = bytes(field)?;
                if data.len() as u64 > budget.tensors.limits.string_bytes {
                    return Err(OnnxError::Limit("attribute bytes"));
                }
                budget.tensors.wire.metadata(data.len() as u64)?;
                budget.tensors.wire.value()?;
            }
            5 | 6 | 14 | 22 => {}
            10 => {
                budget.object()?;
                let tensor = read_tensor_at_depth(
                    [bytes(field)?],
                    artifacts,
                    &mut budget.tensors,
                    depth + 1,
                    true,
                    ir,
                )?
                .require_selected()?;
                retain(&mut attribute.tensors, tensor)?;
            }
            11 => {
                let graph = read_graph([bytes(field)?], depth + 1, false, ir, artifacts, budget)?;
                retain(&mut attribute.graphs, graph)?;
            }
            7 => {
                visit_fixed(field, 4, &mut budget.tensors.wire)?;
            }
            8 => {
                visit_varints(field, &mut budget.tensors.wire, |_| Ok(()))?;
            }
            13 => {
                budget.text(field)?;
            }
            15 => {
                let tensor_type = read_type([bytes(field)?], depth + 1, true, ir, budget)?;
                retain(&mut attribute.types, tensor_type)?;
            }
            21 => {
                budget.text(field)?;
                pending(
                    field,
                    "function attribute reference",
                    &mut attribute.pending,
                    budget,
                )?;
            }
            23 => {
                let tensor = *read_sparse([bytes(field)?], depth + 1, ir, artifacts, true, budget)?
                    .require_selected()?;
                retain(&mut attribute.sparse_tensors, tensor)?;
            }
            _ => pending(
                field,
                "unknown attribute field",
                &mut attribute.pending,
                budget,
            )?,
        }
    }
    let tensor_messages = singular_message(&fields, 5, budget)?;
    if !tensor_messages.is_empty() {
        budget.object()?;
        let tensor = read_tensor_at_depth(
            tensor_messages,
            artifacts,
            &mut budget.tensors,
            depth + 1,
            true,
            ir,
        )?
        .require_selected()?;
        retain(&mut attribute.tensors, tensor)?;
    }
    let graph_messages = singular_message(&fields, 6, budget)?;
    if !graph_messages.is_empty() {
        let graph = read_graph(graph_messages, depth + 1, false, ir, artifacts, budget)?;
        retain(&mut attribute.graphs, graph)?;
    }
    let type_messages = singular_message(&fields, 14, budget)?;
    if !type_messages.is_empty() {
        let tensor_type = read_type(type_messages, depth + 1, true, ir, budget)?;
        retain(&mut attribute.types, tensor_type)?;
    }
    let sparse_messages = singular_message(&fields, 22, budget)?;
    if !sparse_messages.is_empty() {
        let tensor = *read_sparse(sparse_messages, depth + 1, ir, artifacts, true, budget)?
            .require_selected()?;
        retain(&mut attribute.sparse_tensors, tensor)?;
    }
    attribute.source_fields = fields;
    Ok(attribute)
}

fn read_node<'a>(
    field: &Field<'a>,
    depth: u32,
    ir: u64,
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut ModelBudget,
) -> Result<NodeDocument<'a>, OnnxError> {
    charge_count(&mut budget.usage.nodes, budget.limits.nodes, "nodes")?;
    budget.object()?;
    let fields = budget.message([bytes(field)?], depth)?;
    let mut name = None;
    let mut op_type = None;
    let mut domain = None;
    let mut overload = None;
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attributes: Vec<Attribute<'a>> = Vec::new();
    let mut pending_fields = Vec::new();
    for field in &fields {
        match field.number {
            1 | 2 => {
                budget.object()?;
                let name = budget.text(field)?;
                retain(
                    if field.number == 1 {
                        &mut inputs
                    } else {
                        &mut outputs
                    },
                    name,
                )?;
            }
            5 => {
                let attribute = read_attribute(field, depth + 1, ir, artifacts, budget)?;
                budget.work(1)?;
                for existing in &attributes {
                    if budget.equal(existing.name, attribute.name)? {
                        return Err(OnnxError::Conflict);
                    }
                }
                retain(&mut attributes, attribute)?;
            }
            3 => name = Some(budget.text(field)?),
            4 => op_type = Some(budget.text(field)?),
            6 => {
                budget.text(field)?;
            }
            7 => domain = Some(budget.text(field)?),
            8 => overload = Some(budget.text(field)?),
            9 => {}
            10 => {
                let source = bytes(field)?;
                pending(
                    field,
                    "node device configuration",
                    &mut pending_fields,
                    budget,
                )?;
                budget.message([source], depth + 1)?;
            }
            _ => pending(field, "unknown node field", &mut pending_fields, budget)?,
        }
    }
    let op_type = op_type.ok_or(OnnxError::Schema("required structural string"))?;
    if op_type.is_empty() {
        return Err(OnnxError::Schema("empty operator type"));
    }
    let domain = domain.unwrap_or("");
    let metadata = metadata(&fields, 9, depth + 1, budget)?;
    Ok(NodeDocument {
        inputs,
        outputs,
        name,
        op_type,
        domain,
        overload,
        operator_coverage: OperatorCoverage::PendingSchemaLoweringAndBackend,
        attributes,
        metadata,
        pending: pending_fields,
        source_fields: fields,
    })
}

fn read_graph<'a>(
    messages: impl IntoIterator<Item = &'a [u8]>,
    depth: u32,
    top: bool,
    ir: u64,
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut ModelBudget,
) -> Result<GraphDocument<'a>, OnnxError> {
    charge_count(&mut budget.usage.graphs, budget.limits.graphs, "graphs")?;
    budget.object()?;
    let fields = budget.message(messages, depth)?;
    let mut graph = GraphDocument {
        name: optional_text(&fields, 2, budget)?,
        nodes: Vec::new(),
        initializers: Vec::new(),
        sparse_initializers: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        value_info: Vec::new(),
        annotations: Vec::new(),
        metadata: metadata(&fields, 16, depth + 1, budget)?,
        pending: Vec::new(),
        captures: Vec::new(),
        scope_validation: ScopeValidation::Pending,
        source_fields: Vec::new(),
    };
    if let Some(field) = one(&fields, 10)? {
        budget.text(field)?;
    }
    for field in &fields {
        match field.number {
            1 => {
                let node = read_node(field, depth + 1, ir, artifacts, budget)?;
                retain(&mut graph.nodes, node)?;
                #[cfg(test)]
                {
                    GRAPH_NODE_ITEMS.with(|counter| counter.set(counter.get() + 1));
                    GRAPH_NODE_CAPACITY.with(|counter| {
                        counter.set(counter.get().max(graph.nodes.capacity()));
                    });
                }
            }
            5 => {
                budget.object()?;
                let tensor = read_tensor_at_depth(
                    [bytes(field)?],
                    artifacts,
                    &mut budget.tensors,
                    depth + 1,
                    true,
                    ir,
                )?
                .require_selected()?;
                retain(&mut graph.initializers, tensor)?;
            }
            11..=13 => {
                let value = read_value(field, depth + 1, ir, top && field.number != 13, budget)?;
                let destination = match field.number {
                    11 => &mut graph.inputs,
                    12 => &mut graph.outputs,
                    _ => &mut graph.value_info,
                };
                retain(destination, value)?;
            }
            14 => {
                budget.object()?;
                let annotation = budget.message([bytes(field)?], depth + 1)?;
                let tensor_name = required_text(&annotation, 1, budget)?;
                let parameters = metadata(&annotation, 2, depth + 2, budget)?;
                retain(
                    &mut graph.annotations,
                    Annotation {
                        tensor_name,
                        parameters,
                    },
                )?;
            }
            15 => {
                let tensor = *read_sparse([bytes(field)?], depth + 1, ir, artifacts, true, budget)?
                    .require_selected()?;
                retain(&mut graph.sparse_initializers, tensor)?;
            }
            2 | 10 | 16 => {}
            _ => pending(field, "unknown graph field", &mut graph.pending, budget)?,
        }
    }
    graph.source_fields = fields;
    Ok(graph)
}

fn read_opset<'a>(
    field: &Field<'a>,
    depth: u32,
    budget: &mut ModelBudget,
) -> Result<OpsetImportDocument<'a>, OnnxError> {
    budget.object()?;
    let fields = budget.message([bytes(field)?], depth)?;
    let mut domain = None;
    let mut version = None;
    let mut pending_fields = Vec::new();
    for field in &fields {
        match field.number {
            1 => domain = Some(budget.text(field)?),
            2 => version = Some(scalar(field)?),
            _ => pending(
                field,
                "unknown opset import field",
                &mut pending_fields,
                budget,
            )?,
        }
    }
    Ok(OpsetImportDocument {
        domain,
        version,
        pending: pending_fields,
        source_fields: fields,
    })
}

fn read_function<'a>(
    field: &Field<'a>,
    depth: u32,
    ir: u64,
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut ModelBudget,
) -> Result<FunctionDocument<'a>, OnnxError> {
    charge_count(
        &mut budget.usage.functions,
        budget.limits.functions,
        "functions",
    )?;
    budget.object()?;
    let fields = budget.message([bytes(field)?], depth)?;
    budget.work(fields.len() as u64)?;
    let mut function = FunctionDocument {
        name: None,
        domain: None,
        overload: None,
        doc_string: None,
        inputs: Vec::new(),
        outputs: Vec::new(),
        attributes: Vec::new(),
        defaults: Vec::new(),
        nodes: Vec::new(),
        opsets: Vec::new(),
        value_info: Vec::new(),
        metadata: Vec::new(),
        pending: Vec::new(),
        coverage: FunctionCoverage::PendingIdentityAttributesOpsetsScopeAndBackend,
        source_fields: Vec::new(),
    };
    #[cfg(test)]
    FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(count.get() + 1));
    for field in &fields {
        match field.number {
            1 => function.name = Some(budget.text(field)?),
            4..=6 => {
                budget.object()?;
                let value = budget.text(field)?;
                let target = match field.number {
                    4 => &mut function.inputs,
                    5 => &mut function.outputs,
                    _ => &mut function.attributes,
                };
                retain(target, value)?;
            }
            7 => {
                let node = read_node(field, depth + 1, ir, artifacts, budget)?;
                retain(&mut function.nodes, node)?;
            }
            8 => function.doc_string = Some(budget.text(field)?),
            9 => {
                let opset = read_opset(field, depth + 1, budget)?;
                retain(&mut function.opsets, opset)?;
            }
            10 => function.domain = Some(budget.text(field)?),
            11 => {
                let attribute = read_attribute(field, depth + 1, ir, artifacts, budget)?;
                retain(&mut function.defaults, attribute)?;
            }
            12 => {
                let value = read_value(field, depth + 1, ir, false, budget)?;
                retain(&mut function.value_info, value)?;
            }
            13 => function.overload = Some(budget.text(field)?),
            14 => {}
            _ => pending(
                field,
                "unknown or historical function field",
                &mut function.pending,
                budget,
            )?,
        }
    }
    function.metadata = metadata(&fields, 14, depth + 1, budget)?;
    function.source_fields = fields;
    Ok(function)
}

#[cfg(test)]
std::thread_local! {
    static FUNCTION_DOCUMENTS_CREATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn canonical_domain(domain: &str) -> &str {
    if domain == "ai.onnx" { "" } else { domain }
}

/// Reading establishes source grammar and bounded SSA checks, never operator/backend execution.
pub fn read_model<'a>(
    data: &'a [u8],
    primary_locator: &'a str,
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut ModelBudget,
) -> Result<ModelDocument<'a>, OnnxError> {
    let artifact_count = (artifacts.len() as u64)
        .checked_add(1)
        .ok_or(OnnxError::Overflow)?;
    if artifact_count > budget.tensors.limits.artifacts {
        return Err(OnnxError::Limit("artifacts"));
    }
    let source_bytes = artifacts
        .iter()
        .try_fold(data.len() as u64, |count, (_, bytes)| {
            count
                .checked_add(bytes.len() as u64)
                .ok_or(OnnxError::Overflow)
        })?;
    if source_bytes > budget.tensors.wire.limits.source_bytes {
        return Err(OnnxError::Wire(protobuf::ProtoError::Limit("source bytes")));
    }
    if primary_locator.len() as u64 > budget.tensors.limits.string_bytes {
        return Err(OnnxError::Limit("string bytes"));
    }
    charge_validation(
        primary_locator.len() as u64,
        budget.tensors.limits,
        &mut budget.tensors.usage,
    )?;
    crate::artifact_name::validate_artifact_name(primary_locator)
        .map_err(|_| OnnxError::InvalidArtifact)?;
    let mut names = BTreeSet::new();
    let mut retained_artifacts = Vec::new();
    for &(name, bytes) in artifacts {
        if name.len() as u64 > budget.tensors.limits.string_bytes {
            return Err(OnnxError::Limit("string bytes"));
        }
        charge_validation(
            name.len() as u64,
            budget.tensors.limits,
            &mut budget.tensors.usage,
        )?;
        if name == primary_locator {
            return Err(OnnxError::InvalidArtifact);
        }
        crate::artifact_name::validate_artifact_name(name)
            .map_err(|_| OnnxError::InvalidArtifact)?;
        budget.object()?;
        if !names.insert(name) {
            return Err(OnnxError::InvalidArtifact);
        }
        budget.object()?;
        retain(&mut retained_artifacts, (name, bytes))?;
    }
    let fields = budget.message([data], 0)?;
    let ir_version = scalar(one(&fields, 1)?.ok_or(OnnxError::Schema("IR version"))?)?;
    if !supported_ir(ir_version) {
        return Err(OnnxError::UnsupportedIr(ir_version));
    }
    let mut opsets = Vec::new();
    let mut functions = Vec::new();
    let mut pending_fields = Vec::new();
    for field in &fields {
        match field.number {
            8 => {
                let imported = read_opset(field, 1, budget)?;
                let domain = imported.domain.unwrap_or("");
                let version = imported.version.ok_or(OnnxError::Schema("opset version"))?;
                if version == 0 || version > i64::MAX as u64 {
                    return Err(OnnxError::Schema("opset version"));
                }
                budget.work(1)?;
                for &(existing, _) in &opsets {
                    if budget.equal(canonical_domain(existing), canonical_domain(domain))? {
                        return Err(OnnxError::Conflict);
                    }
                }
                retain(&mut opsets, (domain, version))?;
            }
            2 | 3 | 4 | 6 => {
                budget.text(field)?;
            }
            5 => {
                scalar(field)?;
            }
            1 | 7 | 14 => {}
            20 => pending(field, "training information", &mut pending_fields, budget)?,
            25 => {
                let function = read_function(field, 1, ir_version, artifacts, budget)?;
                retain(&mut functions, function)?;
            }
            26 => pending(field, "device configuration", &mut pending_fields, budget)?,
            _ => pending(
                field,
                "unknown ModelProto field",
                &mut pending_fields,
                budget,
            )?,
        }
    }
    if ir_version >= 3 && opsets.is_empty() {
        return Err(OnnxError::Schema("model requires opset import"));
    }
    if ir_version < 3 && !opsets.is_empty() {
        return Err(OnnxError::Schema("legacy model forbids opset import"));
    }
    let metadata = metadata(&fields, 14, 1, budget)?;
    let graph_messages = singular_message(&fields, 7, budget)?;
    if graph_messages.is_empty() {
        return Err(OnnxError::Schema("model graph"));
    }
    let mut graph = read_graph(graph_messages, 1, true, ir_version, artifacts, budget)?;
    validate_graph(&mut graph, &[], &opsets, ir_version, true, budget)?;
    Ok(ModelDocument {
        original_bytes: data,
        primary_locator,
        artifacts: retained_artifacts,
        functions,
        ir_version,
        graph,
        opsets,
        metadata,
        pending: pending_fields,
        source_fields: fields,
    })
}

fn contains(scope: &[&str], name: &str, budget: &mut ModelBudget) -> Result<bool, OnnxError> {
    budget.work(1)?;
    for &existing in scope {
        if budget.equal(existing, name)? {
            return Ok(true);
        }
    }
    Ok(false)
}
fn define<'a>(
    scope: &mut Vec<&'a str>,
    outer: &[&str],
    name: &'a str,
    allow_empty: bool,
    budget: &mut ModelBudget,
) -> Result<(), OnnxError> {
    if (!allow_empty && name.is_empty())
        || contains(scope, name, budget)?
        || contains(outer, name, budget)?
    {
        return Err(OnnxError::Conflict);
    }
    budget.object()?;
    retain(scope, name)?;
    #[cfg(test)]
    SCOPE_NAMES_RETAINED.with(|count| count.set(count.get() + 1));
    Ok(())
}
#[cfg(test)]
std::thread_local! {
    static SCOPE_NAMES_RETAINED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
fn function_domain<'a>(domain: &'a str, budget: &mut ModelBudget) -> Result<&'a str, OnnxError> {
    if budget.equal(domain, "ai.onnx")? {
        Ok("")
    } else {
        Ok(domain)
    }
}
/// Validates captured identity and flat names while retaining all other dimensions as pending.
pub fn validate_function_locals<'model, 'source>(
    model: &'model ModelDocument<'source>,
    budget: &mut ModelBudget,
) -> Result<FunctionLocalValidation<'model, 'source>, OnnxError> {
    if !(8..=14).contains(&model.ir_version) {
        return Ok(FunctionLocalValidation::PendingUnsupportedIr {
            model,
            ir: model.ir_version,
        });
    }
    let mut identities = Vec::new();
    let mut checked_functions = 0u64;
    for function in &model.functions {
        budget.work(1)?;
        let name = function
            .name
            .filter(|name| !name.is_empty())
            .ok_or(OnnxError::Schema("function name"))?;
        let domain = function
            .domain
            .ok_or(OnnxError::Schema("function domain presence"))?;
        let domain = function_domain(domain, budget)?;
        let overload = function.overload.unwrap_or("");
        for &(existing_domain, existing_name, existing_overload) in &identities {
            if budget.equal(domain, existing_domain)?
                && budget.equal(name, existing_name)?
                && budget.equal(overload, existing_overload)?
            {
                return Err(OnnxError::Conflict);
            }
        }
        budget.object()?;
        retain(&mut identities, (domain, name, overload))?;
        let mut scope = Vec::new();
        for &input in &function.inputs {
            define(&mut scope, &[], input, true, budget)?;
        }
        for node in &function.nodes {
            budget.work(1)?;
            for &input in &node.inputs {
                budget.work(1)?;
                if !input.is_empty() && !contains(&scope, input, budget)? {
                    return Err(OnnxError::Schema("unresolved function input"));
                }
            }
            for &output in &node.outputs {
                budget.work(1)?;
                if !output.is_empty() {
                    define(&mut scope, &[], output, false, budget)?;
                }
            }
        }
        let mut outputs = Vec::new();
        for &output in &function.outputs {
            if contains(&outputs, output, budget)? {
                return Err(OnnxError::Conflict);
            }
            budget.object()?;
            retain(&mut outputs, output)?;
        }
        let mut parameters = Vec::new();
        for &name in function
            .attributes
            .iter()
            .chain(function.defaults.iter().map(|attribute| &attribute.name))
        {
            if contains(&parameters, name, budget)? {
                return Err(OnnxError::Conflict);
            }
            budget.object()?;
            retain(&mut parameters, name)?;
        }
        let mut info_names = Vec::new();
        for value in &function.value_info {
            if contains(&info_names, value.name, budget)? {
                return Err(OnnxError::Conflict);
            }
            if !contains(&scope, value.name, budget)? && !contains(&outputs, value.name, budget)? {
                return Err(OnnxError::Schema("unresolved function value_info"));
            }
            budget.object()?;
            retain(&mut info_names, value.name)?;
        }
        checked_functions = checked_functions
            .checked_add(1)
            .ok_or(OnnxError::Overflow)?;
    }
    Ok(FunctionLocalValidation::Checked(FunctionLocalChecks {
        model,
        checked_functions,
        effective_identity: FunctionLogicalDimension::Checked,
        input_and_node_ssa: FunctionLogicalDimension::Checked,
        declared_output_uniqueness: FunctionLogicalDimension::Checked,
        parameter_representation: FunctionLogicalDimension::Checked,
        value_info_name_references: FunctionLogicalDimension::Checked,
        declared_output_resolution: FunctionLogicalDimension::Pending,
        nested_graph_context: FunctionLogicalDimension::Pending,
        attribute_reference_and_default_binding: FunctionLogicalDimension::Pending,
        operator_schema_and_import_compatibility: FunctionLogicalDimension::Pending,
        call_cycles_and_expansion: FunctionLogicalDimension::Pending,
        backend_execution: FunctionLogicalDimension::Pending,
    }))
}
/// Declared cost of one probe of an ordered name index holding `entries` names, for a `key`-byte
/// name: `text_probe(n, q) = (1 + L(n)) * (1 + q)`, where `L(n)` is the number of significant
/// bits of `n`. It is the B1 charge contract's `text_probe` rule: a cost proportional to the
/// `O(log n)` search the index performs, not an upper bound on its internal comparisons.
fn name_probe(entries: usize, key: usize) -> Result<u64, OnnxError> {
    let levels = 1 + u64::from(usize::BITS - entries.leading_zeros());
    let key = (key as u64).checked_add(1).ok_or(OnnxError::Overflow)?;
    levels.checked_mul(key).ok_or(OnnxError::Overflow)
}
/// One graph's names, indexed for logarithmic lookup. Every lookup charges one `name_probe`
/// before the search; every insertion charges one retained object, then one `name_probe`.
struct NameIndex<'a, V> {
    entries: BTreeMap<&'a str, V>,
}
impl<'a, V: Copy> NameIndex<'a, V> {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
    fn get(&self, name: &str, budget: &mut ModelBudget) -> Result<Option<V>, OnnxError> {
        budget.work(name_probe(self.entries.len(), name.len())?)?;
        Ok(self.entries.get(name).copied())
    }
    fn contains(&self, name: &str, budget: &mut ModelBudget) -> Result<bool, OnnxError> {
        Ok(self.get(name, budget)?.is_some())
    }
    /// The caller has already probed `name` and found it absent.
    fn insert(
        &mut self,
        name: &'a str,
        value: V,
        budget: &mut ModelBudget,
    ) -> Result<(), OnnxError> {
        budget.object()?;
        budget.work(name_probe(self.entries.len(), name.len())?)?;
        self.entries.insert(name, value);
        Ok(())
    }
}
/// A graph scope maps each visible name to its position in `GraphDocument::inputs` when the name
/// is a graph input, and to `None` for an initializer or a node output.
type GraphScope<'a> = NameIndex<'a, Option<usize>>;
/// Probes every enclosing scope level, outermost first, and stops at the first hit.
fn outer_contains(
    outer: &[&GraphScope<'_>],
    name: &str,
    budget: &mut ModelBudget,
) -> Result<bool, OnnxError> {
    for level in outer {
        if level.contains(name, budget)? {
            return Ok(true);
        }
    }
    Ok(false)
}
fn define_graph_name<'a>(
    scope: &mut GraphScope<'a>,
    outer: &[&GraphScope<'a>],
    name: &'a str,
    input: Option<usize>,
    budget: &mut ModelBudget,
) -> Result<(), OnnxError> {
    if name.is_empty() || scope.contains(name, budget)? || outer_contains(outer, name, budget)? {
        return Err(OnnxError::Conflict);
    }
    scope.insert(name, input, budget)
}
fn capture<'a>(
    graph_captures: &mut Vec<&'a str>,
    captured: &mut NameIndex<'a, ()>,
    name: &'a str,
    budget: &mut ModelBudget,
) -> Result<(), OnnxError> {
    if !captured.contains(name, budget)? {
        captured.insert(name, (), budget)?;
        budget.object()?;
        retain(graph_captures, name)?;
    }
    Ok(())
}
/// Two `ValueInfoProto` entries are the same source fact when their retained fields are
/// byte-identical. Charged `1 + Σ (1 + min(left, right))` over the compared field pairs before
/// any comparison, the reader's `equal` rule applied field by field.
fn same_value_info(
    left: &ValueInfo<'_>,
    right: &ValueInfo<'_>,
    budget: &mut ModelBudget,
) -> Result<bool, OnnxError> {
    let mut work = 1u64;
    for (left, right) in left.source_fields.iter().zip(&right.source_fields) {
        work = work
            .checked_add(1 + left.raw.len().min(right.raw.len()) as u64)
            .ok_or(OnnxError::Overflow)?;
    }
    budget.work(work)?;
    Ok(left.source_fields.len() == right.source_fields.len()
        && left
            .source_fields
            .iter()
            .zip(&right.source_fields)
            .all(|(left, right)| left.raw == right.raw))
}
fn value_name_frame<'a>(value: &ValueInfo<'a>) -> &'a [u8] {
    value
        .source_fields
        .iter()
        .rev()
        .find(|field| field.number == 1)
        .map_or(&[], |field| field.raw)
}
fn validate_graph<'a>(
    graph: &mut GraphDocument<'a>,
    outer: &[&GraphScope<'a>],
    opsets: &[(&str, u64)],
    ir: u64,
    top: bool,
    budget: &mut ModelBudget,
) -> Result<(), OnnxError> {
    let mut scope = GraphScope::new();
    for (position, value) in graph.inputs.iter().enumerate() {
        if top && !has_top_io_type(value) {
            return Err(OnnxError::Schema("top-level IO type and shape"));
        }
        define_graph_name(&mut scope, outer, value.name, Some(position), budget)?;
    }
    let mut initializer_names = NameIndex::<()>::new();
    for (tensor, sparse) in graph
        .initializers
        .iter()
        .map(|tensor| (tensor, None))
        .chain(
            graph
                .sparse_initializers
                .iter()
                .map(|sparse| (&sparse.values, Some(sparse))),
        )
    {
        let name = tensor
            .name
            .filter(|name| !name.is_empty())
            .ok_or(OnnxError::Schema("initializer name"))?;
        if initializer_names.contains(name, budget)? {
            return Err(OnnxError::Conflict);
        }
        initializer_names.insert(name, (), budget)?;
        let input = scope
            .get(name, budget)?
            .flatten()
            .map(|position| &graph.inputs[position]);
        let input_alias = input.is_some();
        if let Some(sparse) = sparse {
            if input_alias {
                budget.object()?;
                retain(
                    &mut graph.pending,
                    PendingField {
                        feature: "sparse initializer/input type compatibility",
                        source_frame: sparse.source_fields.first().map_or(&[], |field| field.raw),
                    },
                )?;
            }
        } else if let Some(document) = input.and_then(|value| value.type_document.as_ref()) {
            match &document.body {
                Some(TypeBody::Tensor { dtype, shape, .. }) => {
                    if *dtype != tensor.dtype {
                        return Err(OnnxError::InvalidGeometry);
                    }
                    if let Some(shape) = shape {
                        budget.work(shape.len() as u64 + 1)?;
                        if shape.len() != tensor.shape.len() || shape.iter().zip(&tensor.shape).any(|(declared, &actual)|
                            matches!(declared, Dimension::Value { value, .. } if *value != actual)) {
                            return Err(OnnxError::InvalidGeometry);
                        }
                    }
                }
                Some(_) => return Err(OnnxError::InvalidGeometry),
                None => {}
            }
        }
        if ir < 4 && !input_alias {
            return Err(OnnxError::Schema("old IR initializer requires input"));
        }
        if input_alias && !top && ir >= 4 {
            budget.object()?;
            retain(
                &mut graph.pending,
                PendingField {
                    feature: "subgraph initializer/input alias operator semantics",
                    source_frame: tensor
                        .fields
                        .iter()
                        .rev()
                        .find(|field| field.number == 8)
                        .map_or(&[], |field| field.raw),
                },
            )?;
        }
        if !input_alias {
            define_graph_name(&mut scope, outer, name, None, budget)?;
        }
    }
    let mut captured = NameIndex::<()>::new();
    for node in &mut graph.nodes {
        budget.work(1)?;
        let mut imported = ir < 3 && canonical_domain(node.domain).is_empty();
        for &(domain, _) in opsets {
            if budget.equal(canonical_domain(domain), canonical_domain(node.domain))? {
                imported = true;
                break;
            }
        }
        if !imported {
            return Err(OnnxError::Schema("operator domain lacks opset import"));
        }
        for &name in &node.inputs {
            if name.is_empty() {
                continue;
            }
            if !scope.contains(name, budget)? {
                if !outer_contains(outer, name, budget)? {
                    return Err(OnnxError::Schema("unresolved or non-topological input"));
                }
                capture(&mut graph.captures, &mut captured, name, budget)?;
            }
        }
        if node
            .attributes
            .iter()
            .any(|attribute| !attribute.graphs.is_empty())
        {
            let mut visible = Vec::new();
            for level in outer.iter().copied().chain(std::iter::once(&scope)) {
                budget.object()?;
                retain(&mut visible, level)?;
            }
            for attribute in &mut node.attributes {
                for nested in &mut attribute.graphs {
                    validate_graph(nested, &visible, opsets, ir, false, budget)?;
                }
            }
        }
        for &name in &node.outputs {
            if !name.is_empty() {
                define_graph_name(&mut scope, outer, name, None, budget)?;
            }
        }
    }
    let mut output_names = NameIndex::<()>::new();
    for value in &graph.outputs {
        if top && !has_top_io_type(value) {
            return Err(OnnxError::Schema("top-level IO type and shape"));
        }
        if output_names.contains(value.name, budget)? {
            return Err(OnnxError::Conflict);
        }
        output_names.insert(value.name, (), budget)?;
        if !scope.contains(value.name, budget)? {
            if !outer_contains(outer, value.name, budget)? {
                return Err(OnnxError::Schema("unresolved graph output"));
            }
            capture(&mut graph.captures, &mut captured, value.name, budget)?;
        }
    }
    // `value_info` is an optional annotation (onnx.proto GraphProto.value_info; checker
    // `check_graph` never visits it). A repeated name is kept as a pending source fact when the
    // entries are byte-identical and refused as a Conflict when they differ; a name no value in
    // scope carries is kept as a pending source fact.
    let mut info_names = NameIndex::<usize>::new();
    for (position, value) in graph.value_info.iter().enumerate() {
        if let Some(first) = info_names.get(value.name, budget)? {
            if !same_value_info(&graph.value_info[first], value, budget)? {
                return Err(OnnxError::Conflict);
            }
            budget.object()?;
            retain(
                &mut graph.pending,
                PendingField {
                    feature: "repeated identical value_info",
                    source_frame: value_name_frame(value),
                },
            )?;
            continue;
        }
        info_names.insert(value.name, position, budget)?;
        if !scope.contains(value.name, budget)? && !outer_contains(outer, value.name, budget)? {
            budget.object()?;
            retain(
                &mut graph.pending,
                PendingField {
                    feature: "value_info names no value in scope",
                    source_frame: value_name_frame(value),
                },
            )?;
        }
    }
    for annotation in &graph.annotations {
        for name in std::iter::once(annotation.tensor_name)
            .chain(annotation.parameters.iter().map(|&(_, name)| name))
        {
            if !scope.contains(name, budget)? && !outer_contains(outer, name, budget)? {
                return Err(OnnxError::Schema("unresolved quantization annotation"));
            }
        }
    }
    graph.scope_validation = ScopeValidation::Checked;
    Ok(())
}
impl fmt::Display for OnnxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for OnnxError {}
impl From<protobuf::ProtoError> for OnnxError {
    fn from(value: protobuf::ProtoError) -> Self {
        Self::Wire(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Payload<'a> {
    Raw(&'a [u8]),
    Typed {
        field_number: u32,
        slots: u64,
    },
    External {
        location: &'a str,
        offset: u64,
        length: u64,
        bytes: &'a [u8],
        declared_checksum: Option<&'a str>,
    },
    ExternalUnresolved {
        location: &'a str,
        offset: Option<u64>,
        length: Option<u64>,
        declared_checksum: Option<&'a str>,
    },
}
#[derive(Debug)]
pub struct TensorDocument<'a> {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<u64>,
    pub(crate) name: Option<&'a str>,
    pub(crate) doc_string: Option<&'a str>,
    pub(crate) payload: Payload<'a>,
    pub(crate) fields: Vec<Field<'a>>,
    pub(crate) metadata: Vec<(&'a str, &'a str)>,
    pub(crate) unknown_fields: Vec<&'a [u8]>,
    pub(crate) data_location: Option<u64>,
}

fn one<'a, 'b>(fields: &'b [Field<'a>], number: u32) -> Result<Option<&'b Field<'a>>, OnnxError> {
    Ok(fields.iter().rev().find(|field| field.number == number))
}
fn scalar(field: &Field<'_>) -> Result<u64, OnnxError> {
    match field.value {
        WireValue::Varint(value) => Ok(value),
        _ => Err(OnnxError::Schema("varint required")),
    }
}
fn bytes<'a>(field: &Field<'a>) -> Result<&'a [u8], OnnxError> {
    match field.value {
        WireValue::Bytes(value) => Ok(value),
        _ => Err(OnnxError::Schema("bytes required")),
    }
}
fn text<'a>(
    field: &Field<'a>,
    limits: OnnxLimits,
    budget: &mut ProtoBudget,
) -> Result<&'a str, OnnxError> {
    let data = bytes(field)?;
    if data.len() as u64 > limits.string_bytes {
        return Err(OnnxError::Limit("string bytes"));
    }
    budget.metadata(data.len() as u64)?;
    std::str::from_utf8(data).map_err(|_| OnnxError::InvalidUtf8)
}

/// Typed repeated fields remain borrowed encoded fields; validation allocates no decoded weights.
fn visit_varints(
    field: &Field<'_>,
    budget: &mut ProtoBudget,
    mut visit: impl FnMut(u64) -> Result<(), OnnxError>,
) -> Result<u64, OnnxError> {
    match field.value {
        WireValue::Varint(value) => {
            budget.value()?;
            visit(value)?;
            Ok(1)
        }
        WireValue::Bytes(data) => {
            budget.metadata(data.len() as u64)?;
            let mut position = 0usize;
            let mut count = 0u64;
            while position < data.len() {
                let value = protobuf::read_varint(data, &mut position)?;
                budget.value()?;
                visit(value)?;
                count = count.checked_add(1).ok_or(OnnxError::Overflow)?;
            }
            Ok(count)
        }
        _ => Err(OnnxError::Schema("varint repeated wire")),
    }
}
fn visit_fixed(
    field: &Field<'_>,
    width: usize,
    budget: &mut ProtoBudget,
) -> Result<u64, OnnxError> {
    match (&field.value, width) {
        (WireValue::Fixed32(_), 4) | (WireValue::Fixed64(_), 8) => {
            budget.value()?;
            Ok(1)
        }
        (WireValue::Bytes(data), _) => {
            if data.len() % width != 0 {
                return Err(OnnxError::InvalidGeometry);
            }
            budget.metadata(data.len() as u64)?;
            let count = (data.len() / width) as u64;
            for _ in 0..count {
                budget.value()?;
            }
            Ok(count)
        }
        _ => Err(OnnxError::Schema("fixed repeated wire")),
    }
}
#[derive(Debug)]
struct EntryDocument<'a> {
    key: Option<&'a str>,
    value: Option<&'a str>,
}
impl<'a> EntryDocument<'a> {
    fn require_pair(self) -> Result<(&'a str, &'a str), OnnxError> {
        Ok((
            self.key.ok_or(OnnxError::Schema("entry key"))?,
            self.value.ok_or(OnnxError::Schema("entry value"))?,
        ))
    }
}
fn entry<'a>(
    field: &Field<'a>,
    limits: OnnxLimits,
    budget: &mut ProtoBudget,
    depth: u32,
    selected: bool,
) -> Result<EntryDocument<'a>, OnnxError> {
    let nested = protobuf::read_message([bytes(field)?], budget, depth)?;
    let mut key = None;
    let mut value = None;
    for field in &nested {
        match field.number {
            1 => key = Some(text(field, limits, budget)?),
            2 => value = Some(text(field, limits, budget)?),
            _ => {
                if selected {
                    return Err(OnnxError::Schema("unknown entry fields"));
                }
                if let WireValue::Bytes(data) = field.value {
                    budget.metadata(data.len() as u64)?;
                }
            }
        }
    }
    Ok(EntryDocument { key, value })
}
fn expected_bytes(dtype: Dtype, elements: u64) -> Result<Option<u64>, OnnxError> {
    dtype
        .bits
        .map(|bits| {
            elements
                .checked_mul(bits)
                .map(|bits| bits / 8 + u64::from(bits % 8 != 0))
                .ok_or(OnnxError::Overflow)
        })
        .transpose()
}
fn int32_value(value: u64, dtype: Dtype) -> Result<(), OnnxError> {
    let signed = value as u32 as i32;
    if value > u64::from(u32::MAX) && signed as i64 as u64 != value {
        return Err(OnnxError::InvalidValue);
    }
    let valid = match dtype.id {
        2 => (0..=255).contains(&signed),
        3 => (-128..=127).contains(&signed),
        4 | 10 | 16 => (0..=65535).contains(&signed),
        5 => (-32768..=32767).contains(&signed),
        6 => true,
        9 => matches!(signed, 0 | 1),
        17..=26 => (0..=255).contains(&signed),
        27 | 28 => (0..=63).contains(&signed),
        _ => false,
    };
    if !valid {
        return Err(OnnxError::InvalidValue);
    }
    Ok(())
}
fn decimal(text: &str) -> Result<u64, OnnxError> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(OnnxError::Schema("external decimal"));
    }
    text.parse().map_err(|_| OnnxError::Overflow)
}

#[derive(Debug)]
enum TensorSourceDocument<'a> {
    Selected(TensorDocument<'a>),
    Pending(PendingDataDocument<'a>),
}
impl<'a> TensorSourceDocument<'a> {
    fn require_selected(self) -> Result<TensorDocument<'a>, OnnxError> {
        match self {
            Self::Selected(document) => Ok(document),
            Self::Pending(_) => Err(OnnxError::Schema("selected tensor authority")),
        }
    }
}
pub fn read_tensor<'a>(
    message: &'a [u8],
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut OnnxBudget,
) -> Result<TensorDocument<'a>, OnnxError> {
    read_tensor_at_depth([message], artifacts, budget, 0, true, 14)?.require_selected()
}

fn read_tensor_at_depth<'a>(
    messages: impl IntoIterator<Item = &'a [u8]>,
    artifacts: &[(&'a str, &'a [u8])],
    budget: &mut OnnxBudget,
    depth: u32,
    selected: bool,
    ir: u64,
) -> Result<TensorSourceDocument<'a>, OnnxError> {
    let limits = budget.limits;
    let usage = &mut budget.usage;
    usage.tensors = usage.tensors.checked_add(1).ok_or(OnnxError::Overflow)?;
    if usage.tensors > limits.tensors {
        return Err(OnnxError::Limit("tensors"));
    }
    let budget = &mut budget.wire;
    if artifacts.len() as u64 > limits.artifacts {
        return Err(OnnxError::Limit("artifacts"));
    }
    if selected {
        let mut artifact_names = BTreeSet::new();
        for &(name, _) in artifacts {
            charge_validation(name.len() as u64, limits, usage)?;
            crate::artifact_name::validate_artifact_name(name)
                .map_err(|_| OnnxError::InvalidArtifact)?;
            if !artifact_names.insert(name) {
                return Err(OnnxError::InvalidArtifact);
            }
        }
    }
    let mut fields = protobuf::read_message(messages, budget, depth)?;
    let dtype_id = one(&fields, 2)?.map(scalar).transpose()?;
    let dtype = if selected {
        dtype_id.and_then(|id| {
            DTYPES
                .iter()
                .find(|dtype| u64::from(dtype.id) == id)
                .copied()
        })
    } else {
        None
    };
    let mut shape = Vec::new();
    let mut axis_count = 0u64;
    let mut name = None;
    let mut doc_string = None;
    let mut location = None;
    let mut raw = None;
    let mut typed_present = [false; 12];
    let mut typed_counts = [0u64; 12];
    let mut external = Vec::new();
    let mut metadata = Vec::new();
    let mut ext_keys = BTreeSet::new();
    let mut metadata_keys = BTreeSet::new();
    let mut unknown_fields = Vec::new();
    for field in &mut fields {
        match field.number {
            1 => {
                visit_varints(field, budget, |value| {
                    if axis_count >= limits.rank {
                        return Err(OnnxError::Limit("rank"));
                    }
                    if usage.shape_elements >= limits.shape_elements {
                        return Err(OnnxError::Limit("shape elements"));
                    }
                    if selected && value > i64::MAX as u64 {
                        return Err(OnnxError::InvalidGeometry);
                    }
                    axis_count = axis_count.checked_add(1).ok_or(OnnxError::Overflow)?;
                    usage.shape_elements = usage
                        .shape_elements
                        .checked_add(1)
                        .ok_or(OnnxError::Overflow)?;
                    if selected {
                        retain(&mut shape, value)?;
                    }
                    Ok(())
                })?;
            }
            2 => {
                scalar(field)?;
            }
            3 => {
                let nested = protobuf::read_message([bytes(field)?], budget, depth + 1)?;
                for field in &nested {
                    if matches!(field.number, 1 | 2) {
                        scalar(field)?;
                    } else if let WireValue::Bytes(data) = field.value {
                        budget.metadata(data.len() as u64)?;
                    }
                }
            }
            4 | 5 | 6 | 7 | 10 | 11 => {
                let index = field.number as usize;
                typed_present[index] = true;
                let count = match field.number {
                    4 => visit_fixed(field, 4, budget)?,
                    10 => visit_fixed(field, 8, budget)?,
                    5 => visit_varints(field, budget, |value| {
                        if selected
                            && let Some(dtype) = dtype
                            && dtype.typed_field == 5
                        {
                            int32_value(value, dtype)?;
                        }
                        Ok(())
                    })?,
                    7 => visit_varints(field, budget, |_| Ok(()))?,
                    11 => visit_varints(field, budget, |value| {
                        if selected
                            && dtype.is_some_and(|dtype| dtype.id == 12)
                            && value > u64::from(u32::MAX)
                        {
                            return Err(OnnxError::InvalidValue);
                        }
                        Ok(())
                    })?,
                    6 => {
                        let data = bytes(field)?;
                        if data.len() as u64 > limits.string_bytes {
                            return Err(OnnxError::Limit("string payload"));
                        }
                        budget.payload(data.len() as u64)?;
                        budget.value()?;
                        if selected && dtype.is_some_and(|dtype| dtype.id == 8) {
                            charge_validation(data.len() as u64, limits, usage)?;
                            std::str::from_utf8(data).map_err(|_| OnnxError::InvalidUtf8)?;
                            if data.starts_with(&[0xef, 0xbb, 0xbf]) || data.last() == Some(&0) {
                                return Err(OnnxError::InvalidValue);
                            }
                        }
                        1
                    }
                    _ => return Err(OnnxError::Schema("typed field")),
                };
                field.value_slots = Some(count);
                typed_counts[index] = typed_counts[index]
                    .checked_add(count)
                    .ok_or(OnnxError::Overflow)?;
            }
            8 => name = Some(text(field, limits, budget)?),
            9 => {
                let data = bytes(field)?;
                budget.payload(data.len() as u64)?;
                raw = Some(data);
            }
            12 => doc_string = Some(text(field, limits, budget)?),
            13 | 16 => {
                let document = entry(field, limits, budget, depth + 1, selected)?;
                if selected {
                    let pair = document.require_pair()?;
                    if field.number == 13 {
                        if !ext_keys.insert(pair.0) {
                            return Err(OnnxError::Conflict);
                        }
                        retain(&mut external, pair)?;
                    } else {
                        if !metadata_keys.insert(pair.0) {
                            return Err(OnnxError::Conflict);
                        }
                        retain(&mut metadata, pair)?;
                    }
                }
            }
            14 => location = Some(scalar(field)?),
            _ => {
                if let WireValue::Bytes(data) = field.value {
                    budget.metadata(data.len() as u64)?;
                }
                if selected {
                    retain(&mut unknown_fields, field.raw)?;
                }
            }
        }
    }
    if !selected {
        return Ok(TensorSourceDocument::Pending(PendingDataDocument {
            kind: DataKind::Tensor,
            name,
            declared_scalar: dtype_id,
            source_fields: fields,
            children: Vec::new(),
        }));
    }
    let elements = if shape.contains(&0) {
        0
    } else {
        shape.iter().try_fold(1u64, |count, extent| {
            count.checked_mul(*extent).ok_or(OnnxError::Overflow)
        })?
    };
    let dtype_id = dtype_id.ok_or(OnnxError::Schema("dtype"))?;
    let dtype = dtype.ok_or(OnnxError::UnknownDtype)?;
    if u64::from(dtype.id) != dtype_id {
        return Err(OnnxError::UnknownDtype);
    }
    if !dtype.supports_ir(ir) {
        return Err(OnnxError::Schema("dtype not supported in source IR"));
    }
    if one(&fields, 3)?.is_some() {
        return Err(OnnxError::SegmentPending);
    }
    let expected = expected_bytes(dtype, elements)?;
    let data_location = location;
    let location = location.unwrap_or(0);
    if location > 1 {
        return Err(OnnxError::Schema("data_location"));
    }
    let has_typed = typed_present.iter().any(|present| *present);
    if raw.is_some() && has_typed {
        return Err(OnnxError::Conflict);
    }
    let payload = if location == 1 {
        if raw.is_some() || has_typed || dtype.id == 8 {
            return Err(OnnxError::Conflict);
        }
        let location = external
            .iter()
            .find(|(key, _)| *key == "location")
            .map(|(_, value)| *value)
            .ok_or(OnnxError::Schema("external location"))?;
        crate::artifact_name::validate_artifact_name(location)
            .map_err(|_| OnnxError::InvalidArtifact)?;
        let declared_offset = external
            .iter()
            .find(|(key, _)| *key == "offset")
            .map(|(_, value)| decimal(value))
            .transpose()?;
        let declared_length = external
            .iter()
            .find(|(key, _)| *key == "length")
            .map(|(_, value)| decimal(value))
            .transpose()?;
        let offset = declared_offset.unwrap_or(0);
        if let Some(length) = declared_length {
            offset.checked_add(length).ok_or(OnnxError::Overflow)?;
            if expected != Some(length) {
                return Err(OnnxError::InvalidGeometry);
            }
        }
        let declared_checksum = external
            .iter()
            .find(|(key, _)| *key == "checksum")
            .map(|(_, value)| *value);
        if let Some(data) = artifacts
            .iter()
            .find(|(name, _)| *name == location)
            .map(|(_, data)| *data)
        {
            let length = match declared_length {
                Some(length) => length,
                None => (data.len() as u64)
                    .checked_sub(offset)
                    .ok_or(OnnxError::InvalidGeometry)?,
            };
            let end = offset.checked_add(length).ok_or(OnnxError::Overflow)?;
            let range = data
                .get(
                    usize::try_from(offset).map_err(|_| OnnxError::Overflow)?
                        ..usize::try_from(end).map_err(|_| OnnxError::Overflow)?,
                )
                .ok_or(OnnxError::InvalidGeometry)?;
            if expected != Some(length) {
                return Err(OnnxError::InvalidGeometry);
            }
            budget.payload(length)?;
            validate_raw(dtype, elements, range, limits, usage)?;
            Payload::External {
                location,
                offset,
                length,
                bytes: range,
                declared_checksum,
            }
        } else {
            Payload::ExternalUnresolved {
                location,
                offset: declared_offset,
                length: declared_length,
                declared_checksum,
            }
        }
    } else if let Some(data) = raw {
        if !external.is_empty() || expected != Some(data.len() as u64) {
            return Err(OnnxError::InvalidGeometry);
        }
        validate_raw(dtype, elements, data, limits, usage)?;
        Payload::Raw(data)
    } else {
        if !external.is_empty()
            || typed_present
                .iter()
                .enumerate()
                .any(|(field, present)| *present && field as u32 != dtype.typed_field)
        {
            return Err(OnnxError::Conflict);
        }
        let count = typed_counts[dtype.typed_field as usize];
        let expected_count = match dtype.id {
            14 | 15 => elements.checked_mul(2).ok_or(OnnxError::Overflow)?,
            21..=23 | 25 | 26 => expected.ok_or(OnnxError::InvalidGeometry)?,
            _ => elements,
        };
        if count != expected_count {
            return Err(OnnxError::InvalidGeometry);
        }
        Payload::Typed {
            field_number: dtype.typed_field,
            slots: count,
        }
    };
    Ok(TensorSourceDocument::Selected(TensorDocument {
        dtype,
        shape,
        name,
        doc_string,
        payload,
        fields,
        metadata,
        unknown_fields,
        data_location,
    }))
}
fn charge_validation(
    count: u64,
    limits: OnnxLimits,
    usage: &mut OnnxUsage,
) -> Result<(), OnnxError> {
    usage.validation_bytes = usage
        .validation_bytes
        .checked_add(count)
        .ok_or(OnnxError::Overflow)?;
    if usage.validation_bytes > limits.validation_bytes {
        return Err(OnnxError::Limit("validation bytes"));
    }
    Ok(())
}
fn validate_raw(
    dtype: Dtype,
    elements: u64,
    data: &[u8],
    limits: OnnxLimits,
    usage: &mut OnnxUsage,
) -> Result<(), OnnxError> {
    if dtype.id == 9 {
        charge_validation(data.len() as u64, limits, usage)?;
        if data.iter().any(|byte| *byte > 1) {
            return Err(OnnxError::InvalidValue);
        }
    }
    if dtype.raw_requires_zero_padding() {
        let used_bits = ((elements % 4) * 6 % 8) as u8;
        if used_bits != 0 {
            charge_validation(1, limits, usage)?;
            let last = data.last().ok_or(OnnxError::InvalidGeometry)?;
            if last & (u8::MAX << used_bits) != 0 {
                return Err(OnnxError::InvalidValue);
            }
        }
    }
    Ok(())
}

impl<'a> PendingField<'a> {
    pub fn feature(&self) -> &'static str {
        self.feature
    }
    pub fn source_frame(&self) -> &'a [u8] {
        self.source_frame
    }
}

impl<'a> TypeDocument<'a> {
    pub fn body(&self) -> Option<&TypeBody<'a>> {
        self.body.as_ref()
    }
    pub fn denotation(&self) -> Option<&'a str> {
        self.denotation
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> ValueInfo<'a> {
    pub fn name(&self) -> &'a str {
        self.name
    }
    pub fn type_document(&self) -> Option<&TypeDocument<'a>> {
        self.type_document.as_ref()
    }
    pub fn doc_string(&self) -> Option<&'a str> {
        self.doc_string
    }
    pub fn metadata(&self) -> &[(&'a str, &'a str)] {
        &self.metadata
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> Attribute<'a> {
    pub fn name(&self) -> &'a str {
        self.name
    }
    pub fn kind(&self) -> u64 {
        self.kind
    }
    pub fn tensors(&self) -> &[TensorDocument<'a>] {
        &self.tensors
    }
    pub fn sparse_tensors(&self) -> &[SparseTensorDocument<'a>] {
        &self.sparse_tensors
    }
    pub fn graphs(&self) -> &[GraphDocument<'a>] {
        &self.graphs
    }
    pub fn types(&self) -> &[TypeDocument<'a>] {
        &self.types
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> NodeDocument<'a> {
    pub fn inputs(&self) -> &[&'a str] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[&'a str] {
        &self.outputs
    }
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn op_type(&self) -> &'a str {
        self.op_type
    }
    pub fn domain(&self) -> &'a str {
        self.domain
    }
    pub fn overload(&self) -> Option<&'a str> {
        self.overload
    }
    pub fn operator_coverage(&self) -> OperatorCoverage {
        self.operator_coverage
    }
    pub fn attributes(&self) -> &[Attribute<'a>] {
        &self.attributes
    }
    pub fn metadata(&self) -> &[(&'a str, &'a str)] {
        &self.metadata
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> Annotation<'a> {
    pub fn tensor_name(&self) -> &'a str {
        self.tensor_name
    }
    pub fn parameters(&self) -> &[(&'a str, &'a str)] {
        &self.parameters
    }
}

impl<'a> GraphDocument<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn nodes(&self) -> &[NodeDocument<'a>] {
        &self.nodes
    }
    pub fn initializers(&self) -> &[TensorDocument<'a>] {
        &self.initializers
    }
    pub fn sparse_initializers(&self) -> &[SparseTensorDocument<'a>] {
        &self.sparse_initializers
    }
    pub fn inputs(&self) -> &[ValueInfo<'a>] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[ValueInfo<'a>] {
        &self.outputs
    }
    pub fn value_info(&self) -> &[ValueInfo<'a>] {
        &self.value_info
    }
    pub fn annotations(&self) -> &[Annotation<'a>] {
        &self.annotations
    }
    pub fn metadata(&self) -> &[(&'a str, &'a str)] {
        &self.metadata
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn captures(&self) -> &[&'a str] {
        &self.captures
    }
    pub fn scope_validation(&self) -> ScopeValidation {
        self.scope_validation
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> OpsetImportDocument<'a> {
    pub fn domain(&self) -> Option<&'a str> {
        self.domain
    }
    pub fn version(&self) -> Option<u64> {
        self.version
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> FunctionDocument<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn domain(&self) -> Option<&'a str> {
        self.domain
    }
    pub fn overload(&self) -> Option<&'a str> {
        self.overload
    }
    pub fn doc_string(&self) -> Option<&'a str> {
        self.doc_string
    }
    pub fn inputs(&self) -> &[&'a str] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[&'a str] {
        &self.outputs
    }
    pub fn attributes(&self) -> &[&'a str] {
        &self.attributes
    }
    pub fn defaults(&self) -> &[Attribute<'a>] {
        &self.defaults
    }
    pub fn nodes(&self) -> &[NodeDocument<'a>] {
        &self.nodes
    }
    pub fn opsets(&self) -> &[OpsetImportDocument<'a>] {
        &self.opsets
    }
    pub fn value_info(&self) -> &[ValueInfo<'a>] {
        &self.value_info
    }
    pub fn metadata(&self) -> &[(&'a str, &'a str)] {
        &self.metadata
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn coverage(&self) -> FunctionCoverage {
        self.coverage
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> ModelDocument<'a> {
    pub fn primary_locator(&self) -> &'a str {
        self.primary_locator
    }
    pub fn artifacts(&self) -> &[(&'a str, &'a [u8])] {
        &self.artifacts
    }
    pub fn file_len(&self) -> u64 {
        self.original_bytes.len() as u64
    }
    pub fn sha256(&self) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(self.original_bytes).into()
    }
    pub fn primary_range(&self, bytes: &[u8]) -> Result<(u64, u64), OnnxError> {
        let start = (bytes.as_ptr() as usize)
            .checked_sub(self.original_bytes.as_ptr() as usize)
            .ok_or(OnnxError::InvalidGeometry)?;
        let end = start.checked_add(bytes.len()).ok_or(OnnxError::Overflow)?;
        if end > self.original_bytes.len() {
            return Err(OnnxError::InvalidGeometry);
        }
        Ok((start as u64, bytes.len() as u64))
    }
    pub fn functions(&self) -> &[FunctionDocument<'a>] {
        &self.functions
    }
    pub fn ir_version(&self) -> u64 {
        self.ir_version
    }
    pub fn graph(&self) -> &GraphDocument<'a> {
        &self.graph
    }
    pub fn opsets(&self) -> &[(&'a str, u64)] {
        &self.opsets
    }
    pub fn metadata(&self) -> &[(&'a str, &'a str)] {
        &self.metadata
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'model, 'source> FunctionLocalChecks<'model, 'source> {
    pub fn model(&self) -> &'model ModelDocument<'source> {
        self.model
    }
    pub fn checked_functions(&self) -> u64 {
        self.checked_functions
    }
    pub fn effective_identity(&self) -> FunctionLogicalDimension {
        self.effective_identity
    }
    pub fn input_and_node_ssa(&self) -> FunctionLogicalDimension {
        self.input_and_node_ssa
    }
    pub fn declared_output_uniqueness(&self) -> FunctionLogicalDimension {
        self.declared_output_uniqueness
    }
    pub fn parameter_representation(&self) -> FunctionLogicalDimension {
        self.parameter_representation
    }
    pub fn value_info_name_references(&self) -> FunctionLogicalDimension {
        self.value_info_name_references
    }
    pub fn declared_output_resolution(&self) -> FunctionLogicalDimension {
        self.declared_output_resolution
    }
    pub fn nested_graph_context(&self) -> FunctionLogicalDimension {
        self.nested_graph_context
    }
    pub fn attribute_reference_and_default_binding(&self) -> FunctionLogicalDimension {
        self.attribute_reference_and_default_binding
    }
    pub fn operator_schema_and_import_compatibility(&self) -> FunctionLogicalDimension {
        self.operator_schema_and_import_compatibility
    }
    pub fn call_cycles_and_expansion(&self) -> FunctionLogicalDimension {
        self.call_cycles_and_expansion
    }
    pub fn backend_execution(&self) -> FunctionLogicalDimension {
        self.backend_execution
    }
}

impl<'a> PendingDataDocument<'a> {
    pub fn kind(&self) -> DataKind {
        self.kind
    }
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn declared_scalar(&self) -> Option<u64> {
        self.declared_scalar
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
    pub fn children(&self) -> &[DataDocument<'a>] {
        &self.children
    }
}

impl<'a> SequenceDocument<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn element_category(&self) -> u64 {
        self.element_category
    }
    pub fn elements(&self) -> &[DataDocument<'a>] {
        &self.elements
    }
    pub fn profile(&self) -> DataProfile {
        self.profile
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> OptionalDocument<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn element_category(&self) -> u64 {
        self.element_category
    }
    pub fn body(&self) -> Option<&DataDocument<'a>> {
        self.body.as_deref()
    }
    pub fn profile(&self) -> DataProfile {
        self.profile
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> MapDocument<'a> {
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn key_dtype_id(&self) -> u64 {
        self.key_dtype_id
    }
    pub fn integer_key_count(&self) -> u64 {
        self.integer_key_count
    }
    pub fn string_keys(&self) -> &[&'a [u8]] {
        &self.string_keys
    }
    pub fn values(&self) -> &SequenceDocument<'a> {
        &self.values
    }
    pub fn profile(&self) -> DataProfile {
        self.profile
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> SparseTensorDocument<'a> {
    pub fn values(&self) -> &TensorDocument<'a> {
        &self.values
    }
    pub fn indices(&self) -> Option<&TensorDocument<'a>> {
        self.indices.as_ref()
    }
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    pub fn validation(&self) -> SparseValidation {
        self.validation
    }
    pub fn pending(&self) -> &[PendingField<'a>] {
        &self.pending
    }
    pub fn source_fields(&self) -> &[Field<'a>] {
        &self.source_fields
    }
}

impl<'a> TensorDocument<'a> {
    pub fn data_location(&self) -> Option<u64> {
        self.data_location
    }
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    pub fn name(&self) -> Option<&'a str> {
        self.name
    }
    pub fn doc_string(&self) -> Option<&'a str> {
        self.doc_string
    }
    pub fn payload(&self) -> Payload<'a> {
        self.payload
    }
    pub fn fields(&self) -> &[Field<'a>] {
        &self.fields
    }
    pub fn metadata(&self) -> &[(&'a str, &'a str)] {
        &self.metadata
    }
    pub fn unknown_fields(&self) -> &[&'a [u8]] {
        &self.unknown_fields
    }
}

#[cfg(test)]
std::thread_local! {
    static GRAPH_NODE_ITEMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GRAPH_NODE_CAPACITY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod graph_budget_tests {
    use super::*;

    #[test]
    fn original_graph_retention_stops_before_second_node() {
        let first = b"\x0a\x01x\x12\x01y\x22\x08Identity";
        let second = b"\x0a\x01y\x12\x01z\x22\x08Identity";
        let mut source = Vec::new();
        for node in [first, second] {
            source.extend([10, node.len() as u8]);
            source.extend(node);
        }
        let mut budget = ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits {
                nodes: 2,
                ..OnnxGraphLimits::default()
            },
        );
        let positive = read_graph([source.as_slice()], 1, true, 13, &[], &mut budget).unwrap();
        assert_eq!(positive.nodes.len(), 2);
        assert_eq!(budget.usage.nodes, 2);
        GRAPH_NODE_ITEMS.with(|counter| counter.set(0));
        GRAPH_NODE_CAPACITY.with(|counter| counter.set(0));
        let mut budget = ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits {
                nodes: 1,
                ..OnnxGraphLimits::default()
            },
        );
        let result = read_graph([source.as_slice()], 1, true, 13, &[], &mut budget);
        let retained = GRAPH_NODE_ITEMS.with(|counter| counter.get());
        let capacity = GRAPH_NODE_CAPACITY.with(|counter| counter.get());
        eprintln!("retained_graph_nodes={retained}; backing_capacity={capacity}; node_limit=1");
        assert_eq!(result.unwrap_err(), OnnxError::Limit("nodes"));
        assert_eq!(retained, 1);
        assert!(capacity <= 4);
        assert_eq!(budget.usage.nodes, 1);
    }
}

#[cfg(test)]
std::thread_local! {
    static TYPE_BODY_PENDING_ITEMS_RETAINED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TYPE_BOXES_CREATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod recursive_type_budget_tests {
    use super::*;

    fn budget(objects: u64, depth: u32) -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(
                OnnxLimits::default(),
                ProtoLimits {
                    depth,
                    ..ProtoLimits::default()
                },
            )
            .unwrap(),
            OnnxGraphLimits {
                retained_objects: objects,
                ..OnnxGraphLimits::default()
            },
        )
    }
    #[test]
    fn original_recursive_object_budget_refuses_before_box_retention() {
        let source = [0x22, 6, 0x0a, 4, 0x0a, 2, 0x08, 1];
        TYPE_BOXES_CREATED.with(|count| count.set(0));
        let mut exact = budget(8, 8);
        let parsed = read_type([source.as_slice()], 0, true, 13, &mut exact).unwrap();
        assert!(matches!(parsed.body, Some(TypeBody::Sequence { .. })));
        assert_eq!(exact.usage.retained_objects, 8);
        assert_eq!(TYPE_BOXES_CREATED.with(|count| count.get()), 1);
        TYPE_BOXES_CREATED.with(|count| count.set(0));
        let mut limited = budget(7, 8);
        let result = read_type([source.as_slice()], 0, true, 13, &mut limited);
        let boxes = TYPE_BOXES_CREATED.with(|count| count.get());
        println!(
            "recursive_boxes_retained={boxes}; object_limit=7; charged_objects={}",
            limited.usage.retained_objects
        );
        assert_eq!(boxes, 0);
        assert_eq!(limited.usage.retained_objects, 7);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
    }
    #[test]
    fn exact_recursive_depth_and_hostile_discarded_children_use_original_policy() {
        let mut source = vec![0x0a, 2, 0x08, 1];
        for _ in 0..3 {
            let mut outer = vec![0x22, (source.len() + 2) as u8, 0x0a, source.len() as u8];
            outer.extend(&source);
            source = outer;
        }
        TYPE_BOXES_CREATED.with(|count| count.set(0));
        read_type([source.as_slice()], 0, true, 13, &mut budget(100, 8)).unwrap();
        assert_eq!(TYPE_BOXES_CREATED.with(|count| count.get()), 3);
        TYPE_BOXES_CREATED.with(|count| count.set(0));
        let result = read_type([source.as_slice()], 0, true, 13, &mut budget(100, 7));
        assert_eq!(
            result.unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Depth)
        );
        assert_eq!(TYPE_BOXES_CREATED.with(|count| count.get()), 0);
        source.extend([0x0a, 2, 0x08, 1]);
        let result = read_type([source.as_slice()], 0, true, 13, &mut budget(100, 7));
        assert_eq!(
            result.unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Depth)
        );
        assert_eq!(TYPE_BOXES_CREATED.with(|count| count.get()), 0);
    }
}

#[cfg(test)]
mod sparse_budget_tests {
    use super::*;

    fn budget(reads: u64, work: u64, values: u64) -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits {
                sparse_read_bytes: reads,
                sparse_work: work,
                sparse_values: values,
                ..OnnxGraphLimits::default()
            },
        )
    }
    #[test]
    fn original_sparse_read_limit_refuses_before_additional_raw_lane_read() {
        let source = [
            0x0a, 13, 0x08, 1, 0x10, 1, 0x42, 1, b's', 0x4a, 4, 0, 0, 0, 0, 0x12, 14, 0x08, 1,
            0x10, 7, 0x4a, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0x18, 6,
        ];
        SPARSE_READ_OBSERVATIONS.with(|count| count.set(0));
        let mut exact = budget(8, 9, 1);
        read_sparse([source.as_slice()], 0, 13, &[], true, &mut exact).unwrap();
        assert_eq!(SPARSE_READ_OBSERVATIONS.with(|count| count.get()), 8);
        assert_eq!(
            (
                exact.usage.sparse_values,
                exact.usage.sparse_read_bytes,
                exact.usage.sparse_work
            ),
            (1, 8, 9)
        );
        SPARSE_READ_OBSERVATIONS.with(|count| count.set(0));
        let mut limited = budget(7, 9, 1);
        let result = read_sparse([source.as_slice()], 0, 13, &[], true, &mut limited);
        let reads = SPARSE_READ_OBSERVATIONS.with(|count| count.get());
        println!(
            "sparse_additional_raw_bytes={reads}; sparse_read_limit=7; charged_values={}",
            limited.usage.sparse_values
        );
        assert_eq!(reads, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("sparse read bytes"));
        assert_eq!(
            (
                limited.usage.sparse_values,
                limited.usage.sparse_read_bytes,
                limited.usage.sparse_work
            ),
            (0, 0, 0)
        );
    }
    #[test]
    fn additional_packed_inspection_and_unpacked_observation_are_distinct_precharged_passes() {
        let packed = [0x08, 3, 0x10, 7, 0x3a, 3, 0, 2, 5];
        let mut b = budget(6, 12, 3);
        let tensor = read_tensor(&packed, &[], &mut b.tensors).unwrap();
        SPARSE_READ_OBSERVATIONS.with(|count| count.set(0));
        SPARSE_SCALAR_OBSERVATIONS.with(|count| count.set(0));
        let mut observed = Vec::new();
        visit_sparse_indices(&tensor, &mut b, |value| {
            observed.push(value);
            Ok(())
        })
        .unwrap();
        assert_eq!(observed, [0, 2, 5]);
        assert_eq!(
            (
                b.usage.sparse_values,
                b.usage.sparse_read_bytes,
                b.usage.sparse_work
            ),
            (3, 6, 12)
        );
        assert_eq!(SPARSE_READ_OBSERVATIONS.with(|count| count.get()), 3);
        assert_eq!(SPARSE_SCALAR_OBSERVATIONS.with(|count| count.get()), 0);
        let mut limited = budget(2, 12, 3);
        SPARSE_READ_OBSERVATIONS.with(|count| count.set(0));
        let result = visit_sparse_indices(&tensor, &mut limited, |_| Ok(()));
        assert_eq!(result.unwrap_err(), OnnxError::Limit("sparse read bytes"));
        assert_eq!(SPARSE_READ_OBSERVATIONS.with(|count| count.get()), 0);
        assert_eq!(limited.usage.sparse_values, 0);
        assert_eq!(limited.usage.sparse_work, 3);
        let unpacked = [0x08, 1, 0x10, 7, 0x38, 5];
        let tensor = read_tensor(&unpacked, &[], &mut b.tensors).unwrap();
        SPARSE_READ_OBSERVATIONS.with(|count| count.set(0));
        let mut b = budget(0, 6, 1);
        visit_sparse_indices(&tensor, &mut b, |value| {
            assert_eq!(value, 5);
            Ok(())
        })
        .unwrap();
        assert_eq!(SPARSE_READ_OBSERVATIONS.with(|count| count.get()), 0);
        assert_eq!(SPARSE_SCALAR_OBSERVATIONS.with(|count| count.get()), 1);
        assert_eq!(
            (
                b.usage.sparse_values,
                b.usage.sparse_read_bytes,
                b.usage.sparse_work
            ),
            (1, 0, 6)
        );
        let mut limited = budget(0, 5, 1);
        SPARSE_SCALAR_OBSERVATIONS.with(|count| count.set(0));
        assert_eq!(
            visit_sparse_indices(&tensor, &mut limited, |_| Ok(())).unwrap_err(),
            OnnxError::Limit("sparse work")
        );
        assert_eq!(SPARSE_SCALAR_OBSERVATIONS.with(|count| count.get()), 0);
        assert_eq!(limited.usage.sparse_values, 0);
        assert_eq!(limited.usage.sparse_work, 3);
    }
}

#[cfg(test)]
mod detached_data_budget_tests {
    use super::*;

    fn budget(objects: u64) -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits {
                retained_objects: objects,
                ..OnnxGraphLimits::default()
            },
        )
    }
    #[test]
    fn original_detached_object_budget_refuses_before_recursive_box_retention() {
        let source = [0x10, 1, 0x1a, 10, 0x08, 1, 0x10, 1, 0x4a, 4, 0, 0, 0, 0];
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut exact = budget(4);
        read_data(DataKind::Optional, &source, &[], 13, &mut exact).unwrap();
        assert_eq!(exact.usage.retained_objects, 4);
        assert_eq!(DATA_BOXES_CREATED.with(|count| count.get()), 1);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut limited = budget(3);
        let result = read_data(DataKind::Optional, &source, &[], 13, &mut limited);
        let boxes = DATA_BOXES_CREATED.with(|count| count.get());
        println!(
            "detached_boxes_created={boxes}; retained_object_limit=3; charged_objects={}",
            limited.usage.retained_objects
        );
        assert_eq!(boxes, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 3);
    }
    #[test]
    fn original_detached_sparse_box_budget_refuses_before_child_parse_and_allocation() {
        let source = [
            0x0a, 13, 0x08, 1, 0x10, 1, 0x42, 1, b's', 0x4a, 4, 0, 0, 0, 0, 0x12, 14, 0x08, 1,
            0x10, 7, 0x4a, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0x18, 6,
        ];
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut exact = budget(6);
        let document = read_data(DataKind::SparseTensor, &source, &[], 13, &mut exact).unwrap();
        assert_eq!(document.kind(), DataKind::SparseTensor);
        assert_eq!(exact.tensors.usage.tensors, 2);
        assert_eq!(DATA_BOXES_CREATED.with(|count| count.get()), 1);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut limited = budget(0);
        let result = read_data(DataKind::SparseTensor, &source, &[], 13, &mut limited);
        let boxes = DATA_BOXES_CREATED.with(|count| count.get());
        println!(
            "detached_sparse_boxes_created={boxes}; retained_object_limit=0; child_tensors={}",
            limited.tensors.usage.tensors
        );
        assert_eq!(boxes, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 0);
        assert_eq!(limited.tensors.usage.tensors, 0);
        assert_eq!(limited.tensors.wire.usage.spans, 0);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut boundary = budget(5);
        let result = read_data(DataKind::SparseTensor, &source, &[], 13, &mut boundary);
        let boxes = DATA_BOXES_CREATED.with(|count| count.get());
        println!(
            "detached_sparse_boxes_created={boxes}; retained_object_limit=5; child_tensors={}",
            boundary.tensors.usage.tensors
        );
        assert_eq!(boxes, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(boundary.usage.retained_objects, 5);
        assert_eq!(boundary.tensors.usage.tensors, 1);
        assert_eq!(exact.usage.retained_objects, 6);
    }
    #[test]
    fn original_detached_sequence_limit_refuses_before_first_item_retention() {
        let item = [0x1a, 10, 0x08, 1, 0x10, 1, 0x4a, 4, 0, 0, 0, 0];
        let mut source = vec![0x10, 1];
        source.extend(item);
        DATA_ITEMS_RETAINED.with(|count| count.set(0));
        let mut exact = budget(3);
        read_data(DataKind::Sequence, &source, &[], 13, &mut exact).unwrap();
        assert_eq!(exact.usage.retained_objects, 3);
        assert_eq!(DATA_ITEMS_RETAINED.with(|count| count.get()), 1);
        for _ in 0..99 {
            source.extend(item);
        }
        DATA_ITEMS_RETAINED.with(|count| count.set(0));
        let mut limited = budget(2);
        let result = read_data(DataKind::Sequence, &source, &[], 13, &mut limited);
        assert_eq!(DATA_ITEMS_RETAINED.with(|count| count.get()), 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 2);
    }
    #[test]
    fn original_pending_optional_slot_budget_refuses_before_child_retention() {
        let source = [0x10, 0, 0x1a, 0];
        PENDING_CHILDREN_RETAINED.with(|count| count.set(0));
        let mut exact = budget(4);
        let parsed = read_data(DataKind::Optional, &source, &[], 13, &mut exact).unwrap();
        assert!(matches!(parsed, DataDocument::Pending(_)));
        assert_eq!(PENDING_CHILDREN_RETAINED.with(|count| count.get()), 1);
        PENDING_CHILDREN_RETAINED.with(|count| count.set(0));
        let mut limited = budget(3);
        let result = read_data(DataKind::Optional, &source, &[], 13, &mut limited);
        let retained = PENDING_CHILDREN_RETAINED.with(|count| count.get());
        println!(
            "pending_optional_children_retained={retained}; retained_object_limit=3; child_tensors={}",
            limited.tensors.usage.tensors
        );
        assert_eq!(retained, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 3);
        assert_eq!(limited.tensors.usage.tensors, 0);
        assert_eq!(exact.usage.retained_objects, 4);
    }
    #[test]
    fn original_pending_sparse_slot_budget_refuses_before_tensor_child_retention() {
        let source = [0x0a, 0];
        PENDING_CHILDREN_RETAINED.with(|count| count.set(0));
        let mut exact = budget(3);
        read_data_at_depth(
            DataKind::SparseTensor,
            [source.as_slice()],
            &[],
            0,
            0,
            false,
            &mut exact,
        )
        .unwrap();
        assert_eq!(PENDING_CHILDREN_RETAINED.with(|count| count.get()), 1);
        assert_eq!(exact.usage.retained_objects, 3);
        PENDING_CHILDREN_RETAINED.with(|count| count.set(0));
        let mut limited = budget(2);
        let result = read_data_at_depth(
            DataKind::SparseTensor,
            [source.as_slice()],
            &[],
            0,
            0,
            false,
            &mut limited,
        );
        assert_eq!(PENDING_CHILDREN_RETAINED.with(|count| count.get()), 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.tensors.usage.tensors, 0);
    }
    #[test]
    fn original_graph_temporary_sparse_box_has_independent_exact_admission_boundary() {
        let sparse = [
            0x0a, 13, 0x08, 1, 0x10, 1, 0x42, 1, b's', 0x4a, 4, 0, 0, 0, 0, 0x12, 14, 0x08, 1,
            0x10, 7, 0x4a, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0x18, 6,
        ];
        let mut source = vec![0x7a, sparse.len() as u8];
        source.extend(sparse);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut exact = budget(7);
        let graph = read_graph([source.as_slice()], 0, true, 13, &[], &mut exact).unwrap();
        assert_eq!(graph.sparse_initializers.len(), 1);
        assert_eq!(DATA_BOXES_CREATED.with(|count| count.get()), 1);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut limited = budget(6);
        let result = read_graph([source.as_slice()], 0, true, 13, &[], &mut limited);
        let boxes = DATA_BOXES_CREATED.with(|count| count.get());
        println!(
            "graph_temporary_sparse_boxes_created={boxes}; retained_object_limit=6; child_tensors={}",
            limited.tensors.usage.tensors
        );
        assert_eq!(boxes, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 6);
        assert_eq!(limited.tensors.usage.tensors, 1);
        assert_eq!(exact.usage.retained_objects, 7);
    }
    #[test]
    fn original_attribute_temporary_sparse_box_has_independent_exact_admission_boundary() {
        let sparse = [
            0x0a, 13, 0x08, 1, 0x10, 1, 0x42, 1, b's', 0x4a, 4, 0, 0, 0, 0, 0x12, 14, 0x08, 1,
            0x10, 7, 0x4a, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0x18, 6,
        ];
        let mut source = vec![0x0a, 1, b'a', 0xa0, 1, 11, 0xb2, 1, sparse.len() as u8];
        source.extend(sparse);
        let mut framed_source = vec![0x2a, u8::try_from(source.len()).unwrap()];
        framed_source.extend_from_slice(&source);
        let mut wire_budget = ProtoBudget::new(ProtoLimits::default()).unwrap();
        let field = protobuf::read_message([framed_source.as_slice()], &mut wire_budget, 0)
            .unwrap()
            .remove(0);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut exact = budget(8);
        let attribute = read_attribute(&field, 0, 13, &[], &mut exact).unwrap();
        assert_eq!(attribute.sparse_tensors.len(), 1);
        assert_eq!(DATA_BOXES_CREATED.with(|count| count.get()), 1);
        DATA_BOXES_CREATED.with(|count| count.set(0));
        let mut limited = budget(7);
        let result = read_attribute(&field, 0, 13, &[], &mut limited);
        let boxes = DATA_BOXES_CREATED.with(|count| count.get());
        println!(
            "attribute_temporary_sparse_boxes_created={boxes}; retained_object_limit=7; child_tensors={}",
            limited.tensors.usage.tensors
        );
        assert_eq!(boxes, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 7);
        assert_eq!(limited.tensors.usage.tensors, 1);
        assert_eq!(exact.usage.retained_objects, 8);
    }
}

#[cfg(test)]
mod opaque_type_budget_tests {
    use super::*;

    fn budget() -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits::default(),
        )
    }
    #[test]
    fn original_opaque_unknown_field_guard_refuses_before_pending_item_retention() {
        let source = [0x3a, 2, 0x1a, 0];
        TYPE_BODY_PENDING_ITEMS_RETAINED.with(|count| count.set(0));
        let mut exact = budget();
        exact.limits.retained_objects = 4;
        let document = read_type([source.as_slice()], 0, true, 13, &mut exact).unwrap();
        assert!(matches!(
            document.body,
            Some(TypeBody::Opaque {
                binding: OpaqueBinding::PendingLogicalRuntimeDomain,
                ..
            })
        ));
        assert_eq!(document.pending.len(), 1);
        assert_eq!(
            TYPE_BODY_PENDING_ITEMS_RETAINED.with(|count| count.get()),
            1
        );
        TYPE_BODY_PENDING_ITEMS_RETAINED.with(|count| count.set(0));
        let mut limited = budget();
        limited.limits.retained_objects = 3;
        let result = read_type([source.as_slice()], 0, true, 13, &mut limited);
        let retained = TYPE_BODY_PENDING_ITEMS_RETAINED.with(|count| count.get());
        println!(
            "opaque_unknown_items_retained={retained}; retained_object_limit=3; charged_objects={}",
            limited.usage.retained_objects
        );
        assert_eq!(retained, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 3);
        assert_eq!(exact.usage.retained_objects, 4);
    }
    #[test]
    fn original_opaque_multi_fragment_strings_spans_depth_and_work_use_shared_caps() {
        let source = [
            0x3a, 6, 0x0a, 4, b'a', b'b', b'c', b'd', 0x3a, 6, 0x12, 4, b'w', b'x', b'y', b'z',
        ];
        let mut exact = budget();
        exact.tensors.limits.string_bytes = 4;
        exact.tensors.wire.limits.metadata_bytes = 16;
        exact.tensors.wire.limits.spans = 3;
        exact.tensors.wire.limits.fields = 4;
        exact.tensors.wire.limits.depth = 2;
        exact.limits.retained_objects = 4;
        exact.limits.semantic_work = 4;
        TYPE_BOXES_CREATED.with(|count| count.set(0));
        let document = read_type([source.as_slice()], 0, true, 13, &mut exact).unwrap();
        assert!(matches!(
            document.body,
            Some(TypeBody::Opaque {
                domain: Some("abcd"),
                name: Some("wxyz"),
                ..
            })
        ));
        assert_eq!(TYPE_BOXES_CREATED.with(|count| count.get()), 0);
        assert_eq!(exact.tensors.wire.usage.metadata_bytes, 16);
        assert_eq!(exact.tensors.wire.usage.spans, 3);
        assert_eq!(exact.tensors.wire.usage.fields, 4);
        assert_eq!(exact.usage.retained_objects, 4);
        assert_eq!(exact.usage.semantic_work, 4);
        let mut limited = budget();
        limited.tensors.limits.string_bytes = 3;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Limit("string bytes")
        );
        let mut limited = budget();
        limited.tensors.wire.limits.metadata_bytes = 15;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Limit("metadata bytes"))
        );
        let mut limited = budget();
        limited.tensors.wire.limits.spans = 2;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Limit("message spans"))
        );
        let mut limited = budget();
        limited.tensors.wire.limits.fields = 3;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Limit("fields"))
        );
        let mut limited = budget();
        limited.limits.retained_objects = 3;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Limit("graph objects")
        );
        let mut limited = budget();
        limited.limits.semantic_work = 3;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        let mut limited = budget();
        limited.tensors.wire.limits.depth = 1;
        assert_eq!(
            read_type([source.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Depth)
        );
        let nested = [0x22, 4, 0x0a, 2, 0x3a, 0];
        let mut exact = budget();
        exact.tensors.wire.limits.depth = 4;
        read_type([nested.as_slice()], 0, true, 13, &mut exact).unwrap();
        let mut limited = budget();
        limited.tensors.wire.limits.depth = 3;
        assert_eq!(
            read_type([nested.as_slice()], 0, true, 13, &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Depth)
        );
    }
}

#[cfg(test)]
mod function_budget_tests {
    use super::*;

    fn budget(limits: OnnxGraphLimits, wire: protobuf::ProtoLimits) -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), wire).unwrap(),
            limits,
        )
    }
    fn fields<'a>(source: &'a [u8]) -> Vec<Field<'a>> {
        let mut wire = ProtoBudget::new(protobuf::ProtoLimits::default()).unwrap();
        protobuf::read_message([source], &mut wire, 0).unwrap()
    }
    #[test]
    fn original_function_object_budget_refuses_before_document_creation() {
        let source = [0xca, 1, 3, 0x0a, 1, b'F'];
        let fields = fields(&source);
        let limits = OnnxGraphLimits {
            functions: 1,
            retained_objects: 1,
            semantic_work: 1,
            ..OnnxGraphLimits::default()
        };
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut positive = budget(limits, protobuf::ProtoLimits::default());
        let document = read_function(&fields[0], 1, 13, &[], &mut positive).unwrap();
        assert_eq!(document.name, Some("F"));
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 1);
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut limited = budget(
            OnnxGraphLimits {
                retained_objects: 0,
                ..limits
            },
            protobuf::ProtoLimits::default(),
        );
        let result = read_function(&fields[0], 1, 13, &[], &mut limited);
        let created = FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get);
        eprintln!(
            "function_documents_created={created}; object_limit=0; function_count={}; child_spans={}",
            limited.usage.functions, limited.tensors.wire.usage.spans
        );
        assert_eq!(created, 0);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.functions, 1);
        assert_eq!(limited.tensors.wire.usage.spans, 0);
        assert_eq!(positive.usage.retained_objects, 1);
        assert_eq!(positive.usage.functions, 1);
        assert_eq!(positive.usage.semantic_work, 1);
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut count_limited = budget(
            OnnxGraphLimits {
                functions: 0,
                ..limits
            },
            protobuf::ProtoLimits::default(),
        );
        assert_eq!(
            read_function(&fields[0], 1, 13, &[], &mut count_limited).unwrap_err(),
            OnnxError::Limit("functions")
        );
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 0);
        assert_eq!(count_limited.usage.retained_objects, 0);
        assert_eq!(count_limited.tensors.wire.usage.spans, 0);
        for (wire, expected) in [
            (
                protobuf::ProtoLimits {
                    spans: 0,
                    ..protobuf::ProtoLimits::default()
                },
                OnnxError::Wire(protobuf::ProtoError::Limit("message spans")),
            ),
            (
                protobuf::ProtoLimits {
                    fields: 0,
                    ..protobuf::ProtoLimits::default()
                },
                OnnxError::Wire(protobuf::ProtoError::Limit("fields")),
            ),
            (
                protobuf::ProtoLimits {
                    depth: 1,
                    ..protobuf::ProtoLimits::default()
                },
                OnnxError::Wire(protobuf::ProtoError::Depth),
            ),
        ] {
            let mut limited = budget(limits, wire);
            assert_eq!(
                read_function(&fields[0], 1, 13, &[], &mut limited).unwrap_err(),
                expected
            );
            assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 0);
        }
        let mut limited = budget(
            OnnxGraphLimits {
                semantic_work: 0,
                ..limits
            },
            protobuf::ProtoLimits::default(),
        );
        assert_eq!(
            read_function(&fields[0], 1, 13, &[], &mut limited).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 0);
        let mut limited = budget(limits, protobuf::ProtoLimits::default());
        limited.tensors.limits.string_bytes = 0;
        assert_eq!(
            read_function(&fields[0], 1, 13, &[], &mut limited).unwrap_err(),
            OnnxError::Limit("string bytes")
        );
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 1);
    }
    #[test]
    fn original_multifunction_source_count_work_and_text_limits_stop_before_more_documents() {
        let mut source = vec![0x08, 13, 0x42, 4, 0x0a, 0, 0x10, 25, 0x3a, 0];
        for _ in 0..8 {
            source.extend([0xca, 1, 3, 0x0a, 1, b'F']);
        }
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut limited = budget(
            OnnxGraphLimits {
                functions: 3,
                ..OnnxGraphLimits::default()
            },
            protobuf::ProtoLimits::default(),
        );
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
            OnnxError::Limit("functions")
        );
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 3);
        assert_eq!(limited.usage.functions, 3);
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut limited = budget(
            OnnxGraphLimits {
                semantic_work: 3,
                ..OnnxGraphLimits::default()
            },
            protobuf::ProtoLimits::default(),
        );
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 2);
        assert_eq!(limited.usage.semantic_work, 3);
        assert_eq!(limited.usage.functions, 3);
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut limited = budget(
            OnnxGraphLimits::default(),
            protobuf::ProtoLimits {
                spans: 2,
                ..protobuf::ProtoLimits::default()
            },
        );
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Limit("message spans"))
        );
        assert_eq!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get), 0);
        let mut source = vec![0x08, 13, 0x42, 4, 0x0a, 0, 0x10, 25, 0x3a, 0];
        for _ in 0..8 {
            source.extend([0xca, 1, 34, 0x0a, 32]);
            source.extend([b'F'; 32]);
        }
        FUNCTION_DOCUMENTS_CREATED.with(|count| count.set(0));
        let mut limited = budget(
            OnnxGraphLimits::default(),
            protobuf::ProtoLimits {
                metadata_bytes: 64,
                ..protobuf::ProtoLimits::default()
            },
        );
        assert_eq!(
            read_model(&source, "model.onnx", &[], &mut limited).unwrap_err(),
            OnnxError::Wire(protobuf::ProtoError::Limit("metadata bytes"))
        );
        assert!(FUNCTION_DOCUMENTS_CREATED.with(std::cell::Cell::get) < 8);
    }
}

#[cfg(test)]
mod function_local_budget_tests {
    use super::*;

    fn budget() -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), protobuf::ProtoLimits::default()).unwrap(),
            OnnxGraphLimits::default(),
        )
    }
    #[test]
    fn original_function_scope_admission_refuses_before_borrowed_name_retention() {
        let mut exact = budget();
        exact.limits.retained_objects = 1;
        exact.limits.semantic_work = 2;
        let mut scope = Vec::new();
        SCOPE_NAMES_RETAINED.with(|count| count.set(0));
        define(&mut scope, &[], "x", true, &mut exact).unwrap();
        assert_eq!(scope, ["x"]);
        assert_eq!(SCOPE_NAMES_RETAINED.with(std::cell::Cell::get), 1);
        let mut limited = budget();
        limited.limits.retained_objects = 0;
        let mut scope = Vec::new();
        SCOPE_NAMES_RETAINED.with(|count| count.set(0));
        let result = define(&mut scope, &[], "x", true, &mut limited);
        let retained = SCOPE_NAMES_RETAINED.with(std::cell::Cell::get);
        eprintln!(
            "function_scope_names_retained={retained}; object_limit=0; actual_scope_len={}",
            scope.len()
        );
        assert_eq!(retained, 0);
        assert!(scope.is_empty());
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph objects"));
        assert_eq!(limited.usage.retained_objects, 0);
        assert_eq!(exact.usage.retained_objects, 1);
        assert_eq!(exact.usage.semantic_work, 2);
    }
    #[test]
    fn original_scope_comparison_and_domain_normalization_charge_bytes_before_access_and_growth() {
        let first = "a".repeat(4096) + "0";
        let second = "a".repeat(4096) + "1";
        let mut exact = budget();
        let mut scope = Vec::new();
        define(&mut scope, &[], &first, true, &mut exact).unwrap();
        define(&mut scope, &[], &second, true, &mut exact).unwrap();
        assert_eq!(scope.len(), 2);
        let mut limited = budget();
        limited.limits.semantic_work = 128;
        let mut scope = Vec::new();
        SCOPE_NAMES_RETAINED.with(|count| count.set(0));
        define(&mut scope, &[], &first, true, &mut limited).unwrap();
        let result = define(&mut scope, &[], &second, true, &mut limited);
        assert_eq!(result.unwrap_err(), OnnxError::Limit("graph semantic work"));
        assert_eq!(scope.len(), 1);
        assert_eq!(SCOPE_NAMES_RETAINED.with(std::cell::Cell::get), 1);
        assert_eq!(limited.usage.retained_objects, 1);
        assert_eq!(limited.usage.semantic_work, 3);
        let mut exact = budget();
        exact.limits.semantic_work = 8;
        assert_eq!(function_domain("ai.onnx", &mut exact).unwrap(), "");
        assert_eq!(exact.usage.semantic_work, 8);
        let mut limited = budget();
        limited.limits.semantic_work = 7;
        assert_eq!(
            function_domain("ai.onnx", &mut limited).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        assert_eq!(limited.usage.semantic_work, 0);
        assert_eq!(limited.usage.retained_objects, 0);
    }
}

#[cfg(test)]
mod immutable_document_guard_tests {
    use super::*;

    #[test]
    fn private_unadmitted_ir_report_guard_preserves_actual_report_identity_without_work() {
        let source = [8, 13, 66, 4, 10, 0, 16, 25, 58, 0];
        let mut budget = ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits::default(),
        );
        let mut document = read_model(&source, "model.onnx", &[], &mut budget).unwrap();
        document.ir_version = 15;
        budget.limits.semantic_work = 0;
        budget.limits.retained_objects = 0;
        let prior = budget.usage;
        let FunctionLocalValidation::PendingUnsupportedIr { model, ir } =
            validate_function_locals(&document, &mut budget).unwrap()
        else {
            panic!("IR outside the admitted profile");
        };
        assert!(std::ptr::eq(model, &document));
        assert_eq!(ir, 15);
        assert_eq!(budget.usage, prior);
    }
}

#[cfg(test)]
mod graph_scope_index_tests {
    use super::*;

    fn budget() -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits::default(),
        )
    }
    #[test]
    fn name_probe_is_one_plus_significant_bits_times_one_plus_key_bytes() {
        let cases = [
            (0, 0, 1),
            (0, 1, 2),
            (1, 1, 4),
            (2, 1, 6),
            (3, 1, 6),
            (4, 1, 8),
            (7, 9, 40),
            (8, 9, 50),
            (6_423, 60, 14 * 61),
        ];
        for (entries, key, expected) in cases {
            assert_eq!(
                name_probe(entries, key).unwrap(),
                expected,
                "{entries} {key}"
            );
        }
        assert_eq!(name_probe(usize::MAX, usize::MAX), Err(OnnxError::Overflow));
    }
    #[test]
    fn index_insert_admits_object_then_work_before_growth() {
        let mut index = NameIndex::<()>::new();
        let mut exact = budget();
        exact.limits.retained_objects = 1;
        exact.limits.semantic_work = 2;
        index.insert("x", (), &mut exact).unwrap();
        assert_eq!(index.entries.len(), 1);
        assert_eq!(
            (exact.usage.retained_objects, exact.usage.semantic_work),
            (1, 2)
        );
        let mut no_objects = budget();
        no_objects.limits.retained_objects = 1;
        no_objects.usage.retained_objects = 1;
        assert_eq!(
            index.insert("y", (), &mut no_objects).unwrap_err(),
            OnnxError::Limit("graph objects")
        );
        assert_eq!(no_objects.usage.semantic_work, 0);
        let mut no_work = budget();
        no_work.limits.semantic_work = 3;
        assert_eq!(
            index.insert("y", (), &mut no_work).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        assert_eq!(index.entries.len(), 1);
        assert_eq!(no_work.usage.semantic_work, 0);
        let mut probe = budget();
        probe.limits.semantic_work = 3;
        assert_eq!(
            index.contains("x", &mut probe).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        probe.limits.semantic_work = 4;
        assert!(index.contains("x", &mut probe).unwrap());
        assert_eq!(probe.usage.semantic_work, 4);
    }
    /// Validation-only golden of input `x`, node `Relu(x) -> y`, output `y`: input 2 + 2, node
    /// 1 + 1 (opset equality) + 4 (input probe) + 4 + 4 (define `y`), output 2 + 2 + 6 = 28.
    /// The linear-scan rule this replaces charged 17.
    #[test]
    fn single_node_graph_validation_charges_the_indexed_golden() {
        let mut source = Vec::new();
        let typed_x = b"\x0a\x01x\x12\x04\x0a\x02\x08\x01";
        source.extend([0x5a, typed_x.len() as u8]);
        source.extend(typed_x);
        let node = b"\x0a\x01x\x12\x01y\x22\x04Relu";
        source.extend([0x0a, node.len() as u8]);
        source.extend(node);
        let typed_y = b"\x0a\x01y\x12\x04\x0a\x02\x08\x01";
        source.extend([0x62, typed_y.len() as u8]);
        source.extend(typed_y);
        let mut graph = read_graph([source.as_slice()], 1, false, 13, &[], &mut budget()).unwrap();
        let mut charged = budget();
        validate_graph(&mut graph, &[], &[("", 25)], 13, false, &mut charged).unwrap();
        assert_eq!(charged.usage.semantic_work, 28);
        let mut short = budget();
        short.limits.semantic_work = 27;
        let mut graph = read_graph([source.as_slice()], 1, false, 13, &[], &mut budget()).unwrap();
        assert_eq!(
            validate_graph(&mut graph, &[], &[("", 25)], 13, false, &mut short).unwrap_err(),
            OnnxError::Limit("graph semantic work")
        );
        assert_eq!(graph.scope_validation, ScopeValidation::Pending);
    }
    /// The value_info facts' charges on top of the single-node golden (28): a stale `z` pays the
    /// info-name probe 2, its insertion (object + 2), the scope probe at n=2 (6) and one object for
    /// its pending fact: +10 work, +2 objects. A byte-identical repeat pays the info-name probe at
    /// n=1 (4), the comparison `1 + (1 + 3)` = 5 over its one 3-byte field, and one object for its
    /// pending fact: +9 work, +1 object.
    #[test]
    fn value_info_facts_charge_the_comparison_and_one_object_per_pending_fact() {
        fn validate(value_infos: usize) -> (GraphUsage, usize) {
            let mut source = Vec::new();
            let typed_x = b"\x0a\x01x\x12\x04\x0a\x02\x08\x01";
            source.extend([0x5a, typed_x.len() as u8]);
            source.extend(typed_x);
            let node = b"\x0a\x01x\x12\x01y\x22\x04Relu";
            source.extend([0x0a, node.len() as u8]);
            source.extend(node);
            let typed_y = b"\x0a\x01y\x12\x04\x0a\x02\x08\x01";
            source.extend([0x62, typed_y.len() as u8]);
            source.extend(typed_y);
            for _ in 0..value_infos {
                source.extend([0x6a, 3, 0x0a, 0x01, b'z']);
            }
            let mut graph =
                read_graph([source.as_slice()], 1, false, 13, &[], &mut budget()).unwrap();
            let mut charged = budget();
            validate_graph(&mut graph, &[], &[("", 25)], 13, false, &mut charged).unwrap();
            (charged.usage, graph.pending.len())
        }
        let (base, base_pending) = validate(0);
        let (stale, stale_pending) = validate(1);
        let (repeat, repeat_pending) = validate(2);
        assert_eq!(base.semantic_work, 28);
        assert_eq!((base_pending, stale_pending, repeat_pending), (0, 1, 2));
        assert_eq!(stale.semantic_work - base.semantic_work, 10);
        assert_eq!(stale.retained_objects - base.retained_objects, 2);
        assert_eq!(repeat.semantic_work - stale.semantic_work, 9);
        assert_eq!(repeat.retained_objects - stale.retained_objects, 1);
    }
}
