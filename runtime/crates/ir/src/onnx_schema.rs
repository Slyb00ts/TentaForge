// =============================================================================
// File: onnx_schema.rs
// Description: The S1 ONNX schema table (TF-P02-080): the eight YuNet operators at the versions the
//              pinned ONNX v1.17.0 specification selects, with their operands, attribute schemas,
//              admission rules and declared output-shape rules, and the pure resolve, operand,
//              normalize and admit functions B2 calls node by node.
// Example: let entry = resolve(6, "", Some(11), "Conv")?; let record = normalize(entry, present)?;
// =============================================================================

//! The accepted S1 readiness packet
//! (`evidence/TF-P02-080/s1-yunet-b2-readiness-20261004/contract.md`) defines this table and these
//! functions; nothing here is registered with [`crate::IrRegistry`]. Registration happens in S3,
//! together with each entry's CPU realization, because `register_operation` refuses an operation
//! with no realization (contract section 2).
//!
//! The functions are pure: they read the table and the values a caller hands them, allocate only
//! the normalized record, and never charge, log or retain anything. The caller (`tenta-model-runtime`,
//! phase `Schema`) charges each event before calling the function it pays for, and owns the
//! refusals it builds from the typed answers here.
//!
//! Every list below is transcribed from the pinned specification
//! (`docs/Changelog.md` of ONNX `v1.17.0`, SHA-256
//! `0c03416eab5dc48dae9549d408f27ff12004d4b4ef760346a99887c3ae075c9a`); the canonical text of each
//! entry (contract section 7) is checked byte for byte against the packet's frozen goldens.

use std::fmt::Write as _;

/// The highest `ai.onnx` opset the pinned specification defines. An import above it refuses: the
/// table cannot know versions a later release adds (contract section 1).
pub const ONNX_SPEC_MAX_OPSET: u64 = 22;

/// The lowest IR version that carries an opset import. Below it the reader forbids one, so B2 has
/// no import to resolve against (contract section 1).
pub const ONNX_FIRST_IR_WITH_IMPORTS: u64 = 3;

/// The kind of an attribute, as the schema declares it and as `AttributeProto.type` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxAttributeKind {
    Float,
    Int,
    String,
    Ints,
    /// A dense tensor value (`AttributeProto.TENSOR`, Constant `value`; TF-P02-080 S2).
    Tensor,
    /// A sparse tensor value (`AttributeProto.SPARSE_TENSOR`, Constant `sparse_value`).
    SparseTensor,
}

impl OnnxAttributeKind {
    /// The `AttributeProto.AttributeType` code of this kind.
    #[must_use]
    pub const fn wire_code(self) -> u64 {
        match self {
            Self::Float => 1,
            Self::Int => 2,
            Self::String => 3,
            Self::Ints => 7,
            Self::Tensor => 4,
            Self::SparseTensor => 11,
        }
    }

    const fn text(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Int => "int",
            Self::String => "string",
            Self::Ints => "ints",
            Self::Tensor => "tensor",
            Self::SparseTensor => "sparse_tensor",
        }
    }
}

/// What an absent attribute becomes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OnnxAttributeDefault {
    /// The attribute must be present (MaxPool `kernel_shape`).
    Required,
    /// The specification states the default in prose and it depends on the rank (`dilations`,
    /// `strides`, `pads`, `kernel_shape`, `perm`); the record keeps the marker.
    Prose,
    /// An integer default.
    Int(i64),
    /// A float default and its spelling in the specification.
    Float { value: f32, spelling: &'static str },
    /// A string default.
    Text(&'static str),
}

/// One attribute of an entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnnxAttributeSchema {
    pub name: &'static str,
    pub kind: OnnxAttributeKind,
    pub default: OnnxAttributeDefault,
    /// The longest list an `ints` attribute may hold, which graph construction enforces in
    /// `infer` before it copies the list again; 0 for every other kind. A test enumerates the
    /// table and refuses an `ints` attribute with 0 here, because
    /// `ATTRIBUTE_LIST_COPIES` (model-runtime) is only sound while no list outgrows its rule.
    pub max_len: u64,
}

/// One input or output of an entry. `type_name` is a type variable (`T`) or a fixed type
/// (`tensor(int64)`), as the specification writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxOperandSchema {
    pub name: &'static str,
    pub optional: bool,
    /// The operand is the last of its list and stands for one or more inputs (Concat's `inputs`).
    pub variadic: bool,
    pub type_name: &'static str,
}

/// One type constraint: a variable and its members, ascending ASCII, comma-separated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxTypeConstraint {
    pub variable: &'static str,
    pub members: &'static str,
}

/// The operators of the table: S1's eight and S2's Identity and Constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OnnxOperator {
    Add,
    Constant,
    Conv,
    Identity,
    MaxPool,
    Relu,
    Reshape,
    Resize,
    Sigmoid,
    Transpose,
    /// Version 2 of the `onnx-graph` profile (ADR-0045 amendment of 2026-11-01).
    Concat,
    Mul,
    Slice,
    /// The fold-only entries (ADR-0045 amendment of 2026-11-01): the load folds them into constants.
    Gather,
    Shape,
    Unsqueeze,
    /// Version 3 of the `onnx-graph` profile (ADR-0045 amendment of 2026-11-01, PP-OCR det).
    BatchNormalization,
    ConvTranspose,
    GlobalAveragePool,
    HardSigmoid,
    /// Version 4 of the `onnx-graph` profile (ADR-0045 amendment of 2026-11-01, PP-OCR recognition).
    AveragePool,
    Div,
    MatMul,
    Pow,
    ReduceMean,
    Softmax,
    Sqrt,
    Squeeze,
    Sub,
    /// Version 5 of the `onnx-graph` profile (ADR-0045 amendment of 2026-11-01, opset 13 and later): Softmax-13 is the
    /// `Softmax` operator again at its own version; `Split` is the first operator with several results.
    Split,
    /// Version 6 of the `onnx-graph` profile (ADR-0045 amendments of 2026-11-01, Supertonic-3).
    Erf,
    Tanh,
    Sin,
    Cos,
    Exp,
    Reciprocal,
    Softplus,
    Clip,
    PRelu,
    Equal,
    Where,
    Cast,
    /// Version 7 (ADR-0045 amendment of 2026-11-01, structural operators): ConstantOfShape-9 (a fill of a shape the load knows), and
    /// the three copies that index their input: Expand, Tile and Pad.
    ConstantOfShape,
    Expand,
    Tile,
    Pad,
    Gemm,
    LayerNormalization,
    ReduceSum,
    ArgMax,
    ReduceMax,
    /// A compile-only operator (ADR-0045 amendment of 2026-11-30): Flatten gives its operand's elements under two extents, which is
    /// a Reshape to a shape the load knows, and a head names that Reshape.
    Flatten,
}

/// One entry of the schema table: `(ai.onnx, op_type, since_version)` and everything B2 needs to
/// resolve, check, normalize and admit a node of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnnxSchemaEntry {
    pub operator: OnnxOperator,
    pub op_type: &'static str,
    pub since: u64,
    /// The operator's versions in the pinned specification, ascending. Resolution selects the
    /// greatest one at or below the import, then asks whether it is this entry.
    pub versions: &'static [u64],
    pub inputs: &'static [OnnxOperandSchema],
    pub outputs: &'static [OnnxOperandSchema],
    pub types: &'static [OnnxTypeConstraint],
    pub attributes: &'static [OnnxAttributeSchema],
    /// The admitted-subset identifier written into the canonical text.
    pub admitted: &'static str,
    /// The inference-rule identifier written into the canonical text.
    pub inference: &'static str,
    /// `m(entry)`: the longest attribute or output name the entry's admission rules can name, or
    /// `None` when the entry has no admission rule (charge table section 1).
    pub admission_name_width: Option<u64>,
    /// `c(entry)`: the declared fixed cost of the admission rules (charge table section 1).
    pub admission_cost: u64,
    /// The `onnx-graph` profile version that adds the entry to a head profile's table; the compile-only and fold-only entries
    /// carry [`ONNX_COMPILE_PROFILE_FOLD`], the compile table that alone holds them.
    pub profile: u32,
}

impl OnnxSchemaEntry {
    /// The index of a defined attribute, by name.
    #[must_use]
    pub fn attribute_index(&self, name: &str) -> Option<usize> {
        self.attributes
            .iter()
            .position(|attribute| attribute.name == name)
    }

    /// The longest required attribute name, `r` (0 when none is required).
    #[must_use]
    pub fn longest_required_name(&self) -> u64 {
        self.attributes
            .iter()
            .filter(|attribute| attribute.default == OnnxAttributeDefault::Required)
            .map(|attribute| attribute.name.len() as u64)
            .max()
            .unwrap_or(0)
    }

    /// Whether the entry has a required attribute (`R`).
    #[must_use]
    pub fn has_required_attribute(&self) -> bool {
        self.attributes
            .iter()
            .any(|attribute| attribute.default == OnnxAttributeDefault::Required)
    }

    /// The canonical schema text of contract section 7: LF-separated, a final LF, one space
    /// between fields.
    #[must_use]
    pub fn canonical_text(&self) -> String {
        let mut text = String::new();
        let versions: Vec<String> = self.versions.iter().map(u64::to_string).collect();
        // Writing into a `String` cannot fail.
        let _ = writeln!(text, "onnx-schema 1");
        let _ = writeln!(text, "entry ai.onnx {} {}", self.op_type, self.since);
        let _ = writeln!(text, "versions {}", versions.join(","));
        for (kind, operands) in [("input", self.inputs), ("output", self.outputs)] {
            for operand in operands {
                let necessity = if operand.variadic {
                    "variadic"
                } else if operand.optional {
                    "optional"
                } else {
                    "required"
                };
                let _ = writeln!(
                    text,
                    "{kind} {} {necessity} {}",
                    operand.name, operand.type_name
                );
            }
        }
        for constraint in self.types {
            let _ = writeln!(text, "type {} {}", constraint.variable, constraint.members);
        }
        for attribute in self.attributes {
            let rule = match attribute.default {
                OnnxAttributeDefault::Required => "required".to_owned(),
                OnnxAttributeDefault::Prose => "prose".to_owned(),
                OnnxAttributeDefault::Int(value) => format!("default {value}"),
                OnnxAttributeDefault::Float { spelling, .. } => format!("default {spelling}"),
                OnnxAttributeDefault::Text(value) => format!("default {value}"),
            };
            let _ = writeln!(
                text,
                "attribute {} {} {rule}",
                attribute.name,
                attribute.kind.text()
            );
        }
        let _ = writeln!(text, "admitted {}", self.admitted);
        let _ = writeln!(text, "inference {}", self.inference);
        text
    }
}

const T_FLOATS: &str = "double,float,float16";
const T_ALL: &str = "bool,complex128,complex64,double,float,float16,int16,int32,int64,int8,string,\
uint16,uint32,uint64,uint8";

const fn operand(name: &'static str, type_name: &'static str) -> OnnxOperandSchema {
    OnnxOperandSchema {
        name,
        optional: false,
        variadic: false,
        type_name,
    }
}

const fn variadic(name: &'static str, type_name: &'static str) -> OnnxOperandSchema {
    OnnxOperandSchema {
        name,
        optional: false,
        variadic: true,
        type_name,
    }
}

const fn optional(name: &'static str, type_name: &'static str) -> OnnxOperandSchema {
    OnnxOperandSchema {
        name,
        optional: true,
        variadic: false,
        type_name,
    }
}

const fn attribute(
    name: &'static str,
    kind: OnnxAttributeKind,
    default: OnnxAttributeDefault,
) -> OnnxAttributeSchema {
    OnnxAttributeSchema {
        name,
        kind,
        default,
        max_len: 0,
    }
}

/// An `ints` attribute with the longest list its inference rule admits (S4d round 4).
const fn ints_attribute(
    name: &'static str,
    default: OnnxAttributeDefault,
    max_len: u64,
) -> OnnxAttributeSchema {
    OnnxAttributeSchema {
        name,
        kind: OnnxAttributeKind::Ints,
        default,
        max_len,
    }
}

use OnnxAttributeDefault as Default_;
use OnnxAttributeKind as Kind;

/// **The schema table**, in the order of the profiles that add the entries: every entry any head profile names, each with the
/// profile version that adds it (`OnnxSchemaEntry::profile`); [`schema_table`] answers what one profile holds.
pub static ONNX_SCHEMA_TABLE: [OnnxSchemaEntry; 52] = [
    // The schema table, in name order: S1's eight entries (S1 contract section 1) and S2's
    // Identity-1 and Constant-11 (S2 contract section 1.1).
    OnnxSchemaEntry {
        operator: OnnxOperator::Add,
        op_type: "Add",
        since: 7,
        versions: &[1, 6, 7, 13, 14],
        inputs: &[operand("A", "T"), operand("B", "T")],
        outputs: &[operand("C", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: "double,float,float16,int32,int64,uint32,uint64",
        }],
        attributes: &[],
        admitted: "add-7-s1-v1",
        inference: "add-7-v1",
        admission_name_width: None,
        profile: 1,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Constant,
        op_type: "Constant",
        since: 11,
        versions: &[1, 9, 11, 12, 13, 19, 21],
        inputs: &[],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[
            attribute("sparse_value", Kind::SparseTensor, Default_::Prose),
            attribute("value", Kind::Tensor, Default_::Prose),
        ],
        admitted: "constant-11-s2-v1",
        inference: "constant-11-v1",
        admission_name_width: Some(12),
        profile: 1,
        admission_cost: 3,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Conv,
        op_type: "Conv",
        since: 11,
        versions: &[1, 11, 22],
        inputs: &[operand("X", "T"), operand("W", "T"), optional("B", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute("auto_pad", Kind::String, Default_::Text("NOTSET")),
            ints_attribute("dilations", Default_::Prose, 2),
            attribute("group", Kind::Int, Default_::Int(1)),
            ints_attribute("kernel_shape", Default_::Prose, 2),
            ints_attribute("pads", Default_::Prose, 4),
            ints_attribute("strides", Default_::Prose, 2),
        ],
        admitted: "conv-11-s1-v1",
        inference: "conv-11-v1",
        admission_name_width: Some(12),
        profile: 1,
        admission_cost: 7,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Identity,
        op_type: "Identity",
        since: 1,
        versions: &[1, 13, 14, 16, 19, 21],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[],
        admitted: "identity-1-s2-v1",
        inference: "identity-1-v1",
        admission_name_width: None,
        profile: 1,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::MaxPool,
        op_type: "MaxPool",
        since: 11,
        versions: &[1, 8, 10, 11, 12, 22],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T"), optional("Indices", "I")],
        types: &[
            OnnxTypeConstraint {
                variable: "T",
                members: T_FLOATS,
            },
            OnnxTypeConstraint {
                variable: "I",
                members: "int64",
            },
        ],
        attributes: &[
            attribute("auto_pad", Kind::String, Default_::Text("NOTSET")),
            attribute("ceil_mode", Kind::Int, Default_::Int(0)),
            ints_attribute("dilations", Default_::Prose, 2),
            ints_attribute("kernel_shape", Default_::Required, 2),
            ints_attribute("pads", Default_::Prose, 4),
            attribute("storage_order", Kind::Int, Default_::Int(0)),
            ints_attribute("strides", Default_::Prose, 2),
        ],
        admitted: "maxpool-11-s1-v1",
        inference: "maxpool-11-v1",
        admission_name_width: Some(13),
        profile: 1,
        admission_cost: 6,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Relu,
        op_type: "Relu",
        since: 6,
        versions: &[1, 6, 13, 14],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "relu-6-s1-v1",
        inference: "relu-6-v1",
        admission_name_width: None,
        profile: 1,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Reshape,
        op_type: "Reshape",
        since: 5,
        versions: &[1, 5, 13, 14, 19, 21],
        inputs: &[operand("data", "T"), operand("shape", "tensor(int64)")],
        outputs: &[operand("reshaped", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[],
        admitted: "reshape-5-s1-v1",
        inference: "reshape-5-v1",
        admission_name_width: None,
        profile: 1,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Resize,
        op_type: "Resize",
        since: 11,
        versions: &[10, 11, 13, 18, 19],
        inputs: &[
            operand("X", "T1"),
            operand("roi", "T2"),
            operand("scales", "tensor(float)"),
            optional("sizes", "tensor(int64)"),
        ],
        outputs: &[operand("Y", "T1")],
        types: &[
            OnnxTypeConstraint {
                variable: "T1",
                members: T_ALL,
            },
            OnnxTypeConstraint {
                variable: "T2",
                members: T_FLOATS,
            },
        ],
        attributes: &[
            attribute(
                "coordinate_transformation_mode",
                Kind::String,
                Default_::Text("half_pixel"),
            ),
            attribute(
                "cubic_coeff_a",
                Kind::Float,
                Default_::Float {
                    value: -0.75,
                    spelling: "-0.75",
                },
            ),
            attribute("exclude_outside", Kind::Int, Default_::Int(0)),
            attribute(
                "extrapolation_value",
                Kind::Float,
                Default_::Float {
                    value: 0.0,
                    spelling: "0.0",
                },
            ),
            attribute("mode", Kind::String, Default_::Text("nearest")),
            attribute(
                "nearest_mode",
                Kind::String,
                Default_::Text("round_prefer_floor"),
            ),
        ],
        admitted: "resize-11-s1-v1",
        inference: "resize-11-v1",
        admission_name_width: Some(30),
        profile: 1,
        admission_cost: 7,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Sigmoid,
        op_type: "Sigmoid",
        since: 6,
        versions: &[1, 6, 13],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "sigmoid-6-s1-v1",
        inference: "sigmoid-6-v1",
        admission_name_width: None,
        profile: 1,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Transpose,
        op_type: "Transpose",
        since: 1,
        versions: &[1, 13, 21],
        inputs: &[operand("data", "T")],
        outputs: &[operand("transposed", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[ints_attribute("perm", Default_::Prose, 8)],
        admitted: "transpose-1-s1-v1",
        inference: "transpose-1-v1",
        admission_name_width: Some(4),
        profile: 1,
        admission_cost: 2,
    },
    // The entries version 2 of the `onnx-graph` profile adds to `ONNX_SCHEMA_TABLE` (ADR-0045 amendment of 2026-11-01):
    // Concat-11, Mul-7 and Slice-11 (the opsets YOLOX-tiny is exported at), in name order. Version 2's table is the ten of version 1 and these three.
    OnnxSchemaEntry {
        operator: OnnxOperator::Concat,
        op_type: "Concat",
        since: 11,
        versions: &[1, 4, 11, 13],
        inputs: &[variadic("inputs", "T")],
        outputs: &[operand("concat_result", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[attribute("axis", Kind::Int, Default_::Required)],
        admitted: "concat-11-s7-v1",
        inference: "concat-11-v1",
        admission_name_width: Some(4),
        profile: 2,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Mul,
        op_type: "Mul",
        since: 7,
        versions: &[1, 6, 7, 13, 14],
        inputs: &[operand("A", "T"), operand("B", "T")],
        outputs: &[operand("C", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: "double,float,float16,int32,int64,uint32,uint64",
        }],
        attributes: &[],
        admitted: "mul-7-s7-v1",
        inference: "mul-7-v1",
        admission_name_width: None,
        profile: 2,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Slice,
        op_type: "Slice",
        since: 11,
        versions: &[1, 10, 11, 13],
        inputs: &[
            operand("data", "T"),
            operand("starts", "Tind"),
            operand("ends", "Tind"),
            optional("axes", "Tind"),
            optional("steps", "Tind"),
        ],
        outputs: &[operand("output", "T")],
        types: &[
            OnnxTypeConstraint {
                variable: "T",
                members: T_ALL,
            },
            OnnxTypeConstraint {
                variable: "Tind",
                members: "int32,int64",
            },
        ],
        attributes: &[],
        admitted: "slice-11-s7-v1",
        inference: "slice-11-v1",
        admission_name_width: None,
        profile: 2,
        admission_cost: 1,
    },
    // The entries version 3 of the `onnx-graph` profile adds to version 2's (ADR-0045 amendment of 2026-11-01, "version 3"), in name
    // order: BatchNormalization-9 (inference form), ConvTranspose-11 (kernel equal to stride), GlobalAveragePool-1 and HardSigmoid-6.
    OnnxSchemaEntry {
        operator: OnnxOperator::BatchNormalization,
        op_type: "BatchNormalization",
        since: 9,
        versions: &[1, 6, 7, 9, 14, 15],
        inputs: &[
            operand("X", "T"),
            operand("scale", "T"),
            operand("B", "T"),
            operand("mean", "T"),
            operand("var", "T"),
        ],
        outputs: &[
            operand("Y", "T"),
            optional("mean", "T"),
            optional("var", "T"),
            optional("saved_mean", "T"),
            optional("saved_var", "T"),
        ],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute(
                "epsilon",
                Kind::Float,
                Default_::Float {
                    value: 1e-5,
                    spelling: "1e-05",
                },
            ),
            attribute(
                "momentum",
                Kind::Float,
                Default_::Float {
                    value: 0.9,
                    spelling: "0.9",
                },
            ),
        ],
        admitted: "batchnormalization-9-s10-v1",
        inference: "batchnormalization-9-v1",
        admission_name_width: Some(7),
        profile: 3,
        admission_cost: 3,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::ConvTranspose,
        op_type: "ConvTranspose",
        since: 11,
        versions: &[1, 11],
        inputs: &[operand("X", "T"), operand("W", "T"), optional("B", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute("auto_pad", Kind::String, Default_::Text("NOTSET")),
            ints_attribute("dilations", Default_::Prose, 2),
            attribute("group", Kind::Int, Default_::Int(1)),
            ints_attribute("kernel_shape", Default_::Prose, 2),
            ints_attribute("output_padding", Default_::Prose, 2),
            ints_attribute("pads", Default_::Prose, 4),
            ints_attribute("strides", Default_::Prose, 2),
        ],
        admitted: "convtranspose-11-s10-v1",
        inference: "convtranspose-11-v1",
        admission_name_width: Some(14),
        profile: 3,
        admission_cost: 8,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::GlobalAveragePool,
        op_type: "GlobalAveragePool",
        since: 1,
        versions: &[1],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "globalaveragepool-1-s10-v1",
        inference: "globalaveragepool-1-v1",
        admission_name_width: None,
        profile: 3,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::HardSigmoid,
        op_type: "HardSigmoid",
        since: 6,
        versions: &[1, 6],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute(
                "alpha",
                Kind::Float,
                Default_::Float {
                    value: 0.2,
                    spelling: "0.2",
                },
            ),
            attribute(
                "beta",
                Kind::Float,
                Default_::Float {
                    value: 0.5,
                    spelling: "0.5",
                },
            ),
        ],
        admitted: "hardsigmoid-6-s10-v1",
        inference: "hardsigmoid-6-v1",
        admission_name_width: Some(5),
        profile: 3,
        admission_cost: 2,
    },
    // The entries version 4 of the `onnx-graph` profile adds to version 3's (ADR-0045 amendment of 2026-11-01, "version 4"), in name
    // order: the operators of PP-OCRv5 recognition. Their subsets are restricted where the specification's general form would not be
    // the same on every backend (Pow with exponent 2, Softmax and ReduceMean on the last axis, AveragePool without padding).
    OnnxSchemaEntry {
        operator: OnnxOperator::AveragePool,
        op_type: "AveragePool",
        since: 11,
        versions: &[1, 7, 10, 11],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute("auto_pad", Kind::String, Default_::Text("NOTSET")),
            attribute("ceil_mode", Kind::Int, Default_::Int(0)),
            attribute("count_include_pad", Kind::Int, Default_::Int(0)),
            ints_attribute("kernel_shape", Default_::Required, 2),
            ints_attribute("pads", Default_::Prose, 4),
            ints_attribute("strides", Default_::Prose, 2),
        ],
        admitted: "averagepool-11-s11-v1",
        inference: "averagepool-11-v1",
        admission_name_width: Some(12),
        profile: 4,
        admission_cost: 5,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Div,
        op_type: "Div",
        since: 7,
        versions: &[1, 6, 7, 13, 14],
        inputs: &[operand("A", "T"), operand("B", "T")],
        outputs: &[operand("C", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "div-7-s11-v1",
        inference: "div-7-v1",
        admission_name_width: None,
        profile: 4,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::MatMul,
        op_type: "MatMul",
        since: 9,
        versions: &[1, 9, 13],
        inputs: &[operand("A", "T"), operand("B", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "matmul-9-s11-v1",
        inference: "matmul-9-v1",
        admission_name_width: None,
        profile: 4,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Pow,
        op_type: "Pow",
        since: 7,
        versions: &[1, 7, 12, 13, 15],
        inputs: &[operand("X", "T"), operand("Y", "T")],
        outputs: &[operand("Z", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "pow-7-s11-v1",
        inference: "pow-7-v1",
        admission_name_width: None,
        profile: 4,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::ReduceMean,
        op_type: "ReduceMean",
        since: 11,
        versions: &[1, 11, 13, 18],
        inputs: &[operand("data", "T")],
        outputs: &[operand("reduced", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            ints_attribute("axes", Default_::Prose, 8),
            attribute("keepdims", Kind::Int, Default_::Int(1)),
        ],
        admitted: "reducemean-11-s11-v1",
        inference: "reducemean-11-v1",
        admission_name_width: Some(6),
        profile: 4,
        admission_cost: 3,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Softmax,
        op_type: "Softmax",
        since: 11,
        versions: &[1, 11, 13],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[attribute("axis", Kind::Int, Default_::Int(1))],
        admitted: "softmax-11-s11-v1",
        inference: "softmax-11-v1",
        admission_name_width: Some(4),
        profile: 4,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Sqrt,
        op_type: "Sqrt",
        since: 6,
        versions: &[1, 6, 13],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "sqrt-6-s11-v1",
        inference: "sqrt-6-v1",
        admission_name_width: None,
        profile: 4,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Squeeze,
        op_type: "Squeeze",
        since: 11,
        versions: &[1, 11, 13],
        inputs: &[operand("data", "T")],
        outputs: &[operand("squeezed", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[ints_attribute("axes", Default_::Required, 8)],
        admitted: "squeeze-11-s11-v1",
        inference: "squeeze-11-v1",
        admission_name_width: Some(4),
        profile: 4,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Sub,
        op_type: "Sub",
        since: 7,
        versions: &[1, 6, 7, 13, 14],
        inputs: &[operand("A", "T"), operand("B", "T")],
        outputs: &[operand("C", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "sub-7-s11-v1",
        inference: "sub-7-v1",
        admission_name_width: None,
        profile: 4,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Unsqueeze,
        op_type: "Unsqueeze",
        since: 11,
        versions: &[1, 11, 13],
        inputs: &[operand("data", "T")],
        outputs: &[operand("expanded", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[ints_attribute("axes", Default_::Required, 8)],
        admitted: "unsqueeze-11-s11-v1",
        inference: "unsqueeze-11-v1",
        admission_name_width: Some(4),
        profile: 4,
        admission_cost: 2,
    },
    // The entries version 5 adds (ADR-0045 amendment of 2026-11-01, "opset 13 and later"): Softmax-13, whose `axis` defaults to
    // -1 and which is the softmax along that one axis (opset 11 coerces to two dimensions), and Split-13 and Split-18, the first
    // operator with more than one result. Split-13 takes `split` as an input (folded into the record); Split-18 takes `num_outputs`
    // or the same input. A split copies slices of its input: no arithmetic.
    OnnxSchemaEntry {
        operator: OnnxOperator::Softmax,
        op_type: "Softmax",
        since: 13,
        versions: &[1, 11, 13],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[attribute("axis", Kind::Int, Default_::Int(-1))],
        admitted: "softmax-13-s13-v1",
        inference: "softmax-13-v1",
        admission_name_width: Some(4),
        profile: 5,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Split,
        op_type: "Split",
        since: 13,
        versions: &[1, 2, 11, 13, 18],
        inputs: &[operand("input", "T"), optional("split", "tensor(int64)")],
        outputs: &[variadic("outputs", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[attribute("axis", Kind::Int, Default_::Int(0))],
        admitted: "split-13-s13-v1",
        inference: "split-13-v1",
        admission_name_width: Some(4),
        profile: 5,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Split,
        op_type: "Split",
        since: 18,
        versions: &[1, 2, 11, 13, 18],
        inputs: &[operand("input", "T"), optional("split", "tensor(int64)")],
        outputs: &[variadic("outputs", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[
            attribute("axis", Kind::Int, Default_::Int(0)),
            attribute("num_outputs", Kind::Int, Default_::Prose),
        ],
        admitted: "split-18-s18-v1",
        inference: "split-18-v1",
        admission_name_width: Some(11),
        profile: 5,
        admission_cost: 3,
    },
    // The entries version 6 adds (ADR-0045 amendments of 2026-11-01, Supertonic-3): the twelve operators its graphs run on activations. The
    // transcendental ones are defined by `tenta-numerics`: `tenta-erf` v2 in binary32 (ADR-0045 amendment of 2026-11-02), `tenta-tanh`, `tenta-sin`, `tenta-cos`,
    // `tenta-softplus` and `tenta-exp` in binary64. A bool exists only inside a graph, as one byte 0 or 1 under the uint8 code.
    OnnxSchemaEntry {
        operator: OnnxOperator::Erf,
        op_type: "Erf",
        since: 13,
        versions: &[9, 13],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "erf-13-s6-v1",
        inference: "erf-13-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Tanh,
        op_type: "Tanh",
        since: 13,
        versions: &[1, 6, 13],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "tanh-13-s6-v1",
        inference: "tanh-13-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Sin,
        op_type: "Sin",
        since: 7,
        versions: &[7],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "sin-7-s6-v1",
        inference: "sin-7-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Cos,
        op_type: "Cos",
        since: 7,
        versions: &[7],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "cos-7-s6-v1",
        inference: "cos-7-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Exp,
        op_type: "Exp",
        since: 13,
        versions: &[1, 6, 13],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "exp-13-s6-v1",
        inference: "exp-13-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Reciprocal,
        op_type: "Reciprocal",
        since: 13,
        versions: &[1, 6, 13],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "reciprocal-13-s6-v1",
        inference: "reciprocal-13-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Softplus,
        op_type: "Softplus",
        since: 1,
        versions: &[1],
        inputs: &[operand("X", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "softplus-1-s6-v1",
        inference: "softplus-1-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Clip,
        op_type: "Clip",
        since: 13,
        versions: &[1, 6, 11, 12, 13],
        inputs: &[
            operand("input", "T"),
            optional("min", "T"),
            optional("max", "T"),
        ],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "clip-13-s6-v1",
        inference: "clip-13-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::PRelu,
        op_type: "PRelu",
        since: 16,
        versions: &[1, 6, 7, 9, 16],
        inputs: &[operand("X", "T"), operand("slope", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[],
        admitted: "prelu-16-s6-v1",
        inference: "prelu-16-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Equal,
        op_type: "Equal",
        since: 19,
        versions: &[1, 7, 11, 13, 19],
        inputs: &[operand("A", "T"), operand("B", "T")],
        outputs: &[operand("C", "T1")],
        types: &[
            OnnxTypeConstraint {
                variable: "T",
                members: T_FLOATS,
            },
            OnnxTypeConstraint {
                variable: "T1",
                members: "bool",
            },
        ],
        attributes: &[],
        admitted: "equal-19-s6-v1",
        inference: "equal-19-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Where,
        op_type: "Where",
        since: 16,
        versions: &[9, 16],
        inputs: &[
            operand("condition", "B"),
            operand("X", "T"),
            operand("Y", "T"),
        ],
        outputs: &[operand("output", "T")],
        types: &[
            OnnxTypeConstraint {
                variable: "B",
                members: "bool",
            },
            OnnxTypeConstraint {
                variable: "T",
                members: T_FLOATS,
            },
        ],
        attributes: &[],
        admitted: "where-16-s6-v1",
        inference: "where-16-v1",
        admission_name_width: None,
        profile: 6,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Cast,
        op_type: "Cast",
        since: 19,
        versions: &[1, 6, 9, 13, 19, 21],
        inputs: &[operand("input", "T1")],
        outputs: &[operand("output", "T2")],
        // a byte is read only from an input port, as an image's bytes (ADR-0045 amendment of 2026-11-30, the byte input)
        types: &[
            OnnxTypeConstraint {
                variable: "T1",
                members: "bool,float,uint8",
            },
            OnnxTypeConstraint {
                variable: "T2",
                members: "bool,float",
            },
        ],
        attributes: &[attribute("to", Kind::Int, Default_::Required)],
        admitted: "cast-19-s6-v1",
        inference: "cast-19-v1",
        admission_name_width: Some(2),
        profile: 6,
        admission_cost: 2,
    },
    // ArgMax-11 over the last axis of a float tensor: the index of the largest element as `int64`, `keepdims` 1. Ties give the lowest index
    // (`select_last_index` 0), a NaN never wins, and a row holding no number gives 4294967295 (`GreedyPickRepr::NONE_TOKEN`); the result is
    // `GreedyPickRepr::of_row`'s token.
    OnnxSchemaEntry {
        operator: OnnxOperator::ArgMax,
        op_type: "ArgMax",
        since: 11,
        versions: &[1, 11, 12, 13],
        inputs: &[operand("data", "T")],
        outputs: &[operand("reduced", "tensor(int64)")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute("axis", Kind::Int, Default_::Int(0)),
            attribute("keepdims", Kind::Int, Default_::Int(1)),
            attribute("select_last_index", Kind::Int, Default_::Int(0)),
        ],
        admitted: "argmax-11-s11-v1",
        inference: "argmax-11-v1",
        admission_name_width: Some(6),
        profile: 7,
        admission_cost: 3,
    },
    // The entries version 7 adds (ADR-0045 amendment of 2026-11-01, "structural operators"), in name order. They move values and
    // compute nothing: ConstantOfShape-9 (the shape an input, the `value` a one-element tensor; an integer fill is a shape value that the
    // load folds, a float fill writes its value), Expand-13 (`shape` an input, folded into the record), Tile-13 (`repeats` an input, folded)
    // and Pad-19 (`mode` constant or edge; `pads` and `constant_value` folded). `reflect` and `wrap` and Pad `axes` input are refused by name.
    OnnxSchemaEntry {
        operator: OnnxOperator::ConstantOfShape,
        op_type: "ConstantOfShape",
        since: 9,
        versions: &[9, 20, 21],
        inputs: &[operand("input", "T1")],
        outputs: &[operand("output", "T2")],
        types: &[OnnxTypeConstraint {
            variable: "T1",
            members: "tensor(int64)",
        }],
        attributes: &[attribute("value", Kind::Tensor, Default_::Prose)],
        admitted: "constantofshape-9-s9-v1",
        inference: "constantofshape-9-v1",
        admission_name_width: Some(5),
        profile: 7,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Expand,
        op_type: "Expand",
        since: 13,
        versions: &[8, 13],
        inputs: &[operand("input", "T"), operand("shape", "tensor(int64)")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[],
        admitted: "expand-13-s13-v1",
        inference: "expand-13-v1",
        admission_name_width: None,
        profile: 7,
        admission_cost: 1,
    },
    // Gather-11 (versions 1, 11, 13), the embedding lookup of version 7 and still the shape-value fold: axis 0 only. A Gather of an integer constant folds at
    // load (the shape chains); a Gather of a float table by an `int64` index activation is the executable node, a row of the table for each index (an index
    // outside `[-V, V)` gives a row of zeros).
    OnnxSchemaEntry {
        operator: OnnxOperator::Gather,
        op_type: "Gather",
        since: 11,
        versions: &[1, 11, 13],
        inputs: &[operand("data", "T"), operand("indices", "Tind")],
        outputs: &[operand("output", "T")],
        types: &[
            OnnxTypeConstraint {
                variable: "T",
                members: T_ALL,
            },
            OnnxTypeConstraint {
                variable: "Tind",
                members: "int32,int64",
            },
        ],
        attributes: &[attribute("axis", Kind::Int, Default_::Int(0))],
        admitted: "gather-11-s8-v1",
        inference: "gather-11-v1",
        admission_name_width: Some(4),
        profile: 7,
        admission_cost: 2,
    },
    // Gemm-13: `Y = A x B + C` with `alpha` and `beta` one and `transA` zero; `transB` selects `B` or its transpose. The load writes a Transpose
    // (when `transB`), a MatMul and an Add.
    OnnxSchemaEntry {
        operator: OnnxOperator::Gemm,
        op_type: "Gemm",
        since: 13,
        versions: &[1, 6, 7, 9, 11, 13],
        inputs: &[operand("A", "T"), operand("B", "T"), optional("C", "T")],
        outputs: &[operand("Y", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute(
                "alpha",
                Kind::Float,
                Default_::Float {
                    value: 1.0,
                    spelling: "1.0",
                },
            ),
            attribute(
                "beta",
                Kind::Float,
                Default_::Float {
                    value: 1.0,
                    spelling: "1.0",
                },
            ),
            attribute("transA", Kind::Int, Default_::Int(0)),
            attribute("transB", Kind::Int, Default_::Int(0)),
        ],
        admitted: "gemm-13-s13-v1",
        inference: "gemm-13-v1",
        admission_name_width: Some(6),
        profile: 7,
        admission_cost: 3,
    },
    // LayerNormalization-17 over the last axis: `y = ((x - mean) / sqrt(var + epsilon)) * scale + bias`, every operation separately rounded.
    OnnxSchemaEntry {
        operator: OnnxOperator::LayerNormalization,
        op_type: "LayerNormalization",
        since: 17,
        versions: &[17],
        inputs: &[operand("X", "T"), operand("Scale", "T"), optional("B", "T")],
        outputs: &[
            operand("Y", "T"),
            optional("Mean", "U"),
            optional("InvStdDev", "U"),
        ],
        types: &[
            OnnxTypeConstraint {
                variable: "T",
                members: T_FLOATS,
            },
            OnnxTypeConstraint {
                variable: "U",
                members: "float",
            },
        ],
        attributes: &[
            attribute("axis", Kind::Int, Default_::Int(-1)),
            attribute(
                "epsilon",
                Kind::Float,
                Default_::Float {
                    value: 1e-5,
                    spelling: "1e-05",
                },
            ),
            attribute("stash_type", Kind::Int, Default_::Int(1)),
        ],
        admitted: "layernormalization-17-s17-v1",
        inference: "layernormalization-17-v1",
        admission_name_width: Some(10),
        profile: 7,
        admission_cost: 3,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Pad,
        op_type: "Pad",
        since: 19,
        versions: &[1, 2, 11, 13, 18, 19, 21],
        inputs: &[
            operand("data", "T"),
            operand("pads", "tensor(int64)"),
            optional("constant_value", "T"),
            optional("axes", "tensor(int64)"),
        ],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[attribute("mode", Kind::String, Default_::Text("constant"))],
        admitted: "pad-19-s19-v1",
        inference: "pad-19-v1",
        admission_name_width: Some(4),
        profile: 7,
        admission_cost: 2,
    },
    // ReduceMax-11 over the last axis of a float tensor, `keepdims` 1: the largest element, the first of equal ones (`-0.0` equals `0.0`), a NaN
    // never the maximum, negative infinity for a row holding no number (`GreedyPickRepr::of_row`'s value).
    // `versions` ends at 18 on purpose: ReduceMax-18 takes `axes` as an input, not as the attribute this entry reads, so an import of opset 18 or
    // later selects the 18 text, which is neither this entry nor an alias, and the node is refused `UnregisteredVersion`; without 18 it would
    // resolve to the 13 text and read an `axes` input as a missing attribute. The imports 11 to 17 resolve (11 the entry, 12 and 13 the aliases, 14 to 17 the 13 text).
    OnnxSchemaEntry {
        operator: OnnxOperator::ReduceMax,
        op_type: "ReduceMax",
        since: 11,
        versions: &[1, 11, 12, 13, 18],
        inputs: &[operand("data", "T")],
        outputs: &[operand("reduced", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            ints_attribute("axes", Default_::Prose, 8),
            attribute("keepdims", Kind::Int, Default_::Int(1)),
        ],
        admitted: "reducemax-11-s11-v1",
        inference: "reducemax-11-v1",
        admission_name_width: Some(6),
        profile: 7,
        admission_cost: 3,
    },
    // ReduceSum-13: the sum over one axis (the load folds `axes` into the record), `keepdims` 0 or 1. The load writes a Transpose (an axis that is
    // not the last), the last-axis sum and a Reshape.
    OnnxSchemaEntry {
        operator: OnnxOperator::ReduceSum,
        op_type: "ReduceSum",
        since: 13,
        versions: &[1, 11, 13],
        inputs: &[operand("data", "T"), optional("axes", "tensor(int64)")],
        outputs: &[operand("reduced", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_FLOATS,
        }],
        attributes: &[
            attribute("keepdims", Kind::Int, Default_::Int(1)),
            attribute("noop_with_empty_axes", Kind::Int, Default_::Int(0)),
        ],
        admitted: "reducesum-13-s13-v1",
        inference: "reducesum-13-v1",
        admission_name_width: Some(10),
        profile: 7,
        admission_cost: 3,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Tile,
        op_type: "Tile",
        since: 13,
        versions: &[1, 6, 13],
        inputs: &[operand("input", "T"), operand("repeats", "tensor(int64)")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[],
        admitted: "tile-13-s13-v1",
        inference: "tile-13-v1",
        admission_name_width: None,
        profile: 7,
        admission_cost: 1,
    },
];

/// **The compile-only entries of version 7** (ADR-0045 amendment of 2026-11-01, "structural operators"): Squeeze-13 and Unsqueeze-13
/// take `axes` as an input, not an attribute. The load folds that input into the node's record, so the record is the opset 11 entries'
/// and a head names *those* ([`head_equivalent`]): the entries belong to the compile table ([`ONNX_COMPILE_PROFILE_FOLD`]) only, no head
/// names them and no backend declares them, and every backend that runs Squeeze-11 and Unsqueeze-11 (version 4) runs the opset 13 forms.
/// Squeeze-13's `axes` is optional (absent: every extent of 1); the load computes the list from the shape.
///
/// **Flatten-11 and Split-11** (ADR-0045 amendment of 2026-11-30, "Flatten and the opset 11 Split"): Flatten is a Reshape to the two
/// extents its `axis` cuts the operand's shape into, which the load computes, so its record is Reshape-5's with that shape; Split-11
/// carries its sizes as the attribute `split` where Split-13 takes them as an operand, so its record (the axis and the sizes) is
/// Split-13's. A head names Reshape-5 and Split-13, and every backend that runs those runs these.
pub static ONNX_SCHEMA_TABLE_COMPILE_ONLY: [OnnxSchemaEntry; 4] = [
    OnnxSchemaEntry {
        operator: OnnxOperator::Flatten,
        op_type: "Flatten",
        since: 11,
        versions: &[1, 9, 11, 13, 21],
        inputs: &[operand("input", "T")],
        outputs: &[operand("output", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[attribute("axis", Kind::Int, Default_::Int(1))],
        admitted: "flatten-11-s11-v1",
        inference: "flatten-11-v1",
        admission_name_width: Some(4),
        profile: ONNX_COMPILE_PROFILE_FOLD,
        admission_cost: 2,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Split,
        op_type: "Split",
        since: 11,
        versions: &[1, 2, 11, 13, 18],
        inputs: &[operand("input", "T")],
        outputs: &[variadic("outputs", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[
            attribute("axis", Kind::Int, Default_::Int(0)),
            ints_attribute("split", Default_::Prose, 64),
        ],
        admitted: "split-11-s11-v1",
        inference: "split-11-v1",
        admission_name_width: Some(5),
        profile: ONNX_COMPILE_PROFILE_FOLD,
        admission_cost: 3,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Squeeze,
        op_type: "Squeeze",
        since: 13,
        versions: &[1, 11, 13],
        inputs: &[operand("data", "T"), optional("axes", "tensor(int64)")],
        outputs: &[operand("squeezed", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[],
        admitted: "squeeze-13-s13-v1",
        inference: "squeeze-13-v1",
        admission_name_width: None,
        profile: ONNX_COMPILE_PROFILE_FOLD,
        admission_cost: 1,
    },
    OnnxSchemaEntry {
        operator: OnnxOperator::Unsqueeze,
        op_type: "Unsqueeze",
        since: 13,
        versions: &[1, 11, 13],
        inputs: &[operand("data", "T"), operand("axes", "tensor(int64)")],
        outputs: &[operand("expanded", "T")],
        types: &[OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        }],
        attributes: &[],
        admitted: "unsqueeze-13-s13-v1",
        inference: "unsqueeze-13-v1",
        admission_name_width: None,
        profile: ONNX_COMPILE_PROFILE_FOLD,
        admission_cost: 1,
    },
];

/// The entry a compile-only entry stands for in a head, or `None` for any other entry: the version 4 entry of a Squeeze-13 or an
/// Unsqueeze-13 (the record is the same once `axes` is folded), Reshape-5 for a Flatten-11 (the record is the shape the load computed)
/// and Split-13 for a Split-11 (the record is the axis and the sizes).
#[must_use]
pub fn head_equivalent(entry: &OnnxSchemaEntry) -> Option<&'static OnnxSchemaEntry> {
    let admitted = match entry.admitted {
        "squeeze-13-s13-v1" => "squeeze-11-s11-v1",
        "unsqueeze-13-s13-v1" => "unsqueeze-11-s11-v1",
        "flatten-11-s11-v1" => "reshape-5-s1-v1",
        "split-11-s11-v1" => "split-13-s13-v1",
        _ => return None,
    };
    ONNX_SCHEMA_TABLE
        .iter()
        .find(|candidate| candidate.admitted == admitted)
}

/// The fold-only entries (ADR-0045 amendment of 2026-11-01, "fold-only entries"): Gather-11 and Shape-1, in name order. They compute no activation: the load folds them into constants, as it does Constant and Identity, so no head names
/// them and no backend declares them. They belong to the *compile* table, [`ONNX_COMPILE_PROFILE_FOLD`], never to a head profile.
pub static ONNX_SCHEMA_TABLE_FOLD_ONLY: [OnnxSchemaEntry; 1] = [OnnxSchemaEntry {
    operator: OnnxOperator::Shape,
    op_type: "Shape",
    since: 1,
    versions: &[1, 13],
    inputs: &[operand("data", "T")],
    outputs: &[operand("shape", "T1")],
    types: &[
        OnnxTypeConstraint {
            variable: "T",
            members: T_ALL,
        },
        OnnxTypeConstraint {
            variable: "T1",
            members: "int64",
        },
    ],
    attributes: &[],
    admitted: "shape-1-s8-v1",
    inference: "shape-1-v1",
    admission_name_width: None,
    profile: ONNX_COMPILE_PROFILE_FOLD,
    admission_cost: 1,
}];

/// The text whose SHA-256 is profile `version`'s `schema_ref`: `onnx-schema-table <version>` and one `entry` line per table
/// entry in `(op_type, since)` order with the SHA-256 of the entry's canonical text. Version 1's text is the one the
/// accepted S2 profile hashes, byte for byte.
#[must_use]
pub fn schema_table_text(version: u32) -> String {
    use sha2::{Digest, Sha256};
    let mut text = format!("onnx-schema-table {version}\n");
    for entry in schema_table(version) {
        let digest: [u8; 32] = Sha256::digest(entry.canonical_text().as_bytes()).into();
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        let _ = writeln!(
            text,
            "entry ai.onnx {} {} {hex}",
            entry.op_type, entry.since
        );
    }
    text
}

/// The SHA-256 of [`schema_table_text`]: profile `version`'s `schema_ref` digest.
#[must_use]
pub fn schema_table_digest(version: u32) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(schema_table_text(version).as_bytes()).into()
}

/// The admitted-subset name of the version 1 `Resize-11` entry, which admits `sizes` absent only.
const RESIZE_ADMITTED: &str = "resize-11-s1-v1";
/// The admitted-subset name of `Resize-11` in the tables from version 8 (ADR-0045 amendment of 2026-12-01, the linear
/// Resize): `resize-11-s1-v1` and, beside it, `mode = linear` with `coordinate_transformation_mode = half_pixel` (its
/// `nearest_mode` is not read). `sizes` is absent for the nearest mode; a linear Resize may name a constant `sizes`,
/// which the load lowers to the `scales` it is an integer multiple of, so a head's record holds `scales` alone.
const RESIZE_ADMITTED_S2: &str = "resize-11-s2-v1";
/// The admitted-subset name of the compile table's `Resize-11` variant: `resize-11-s2-v1` with a `sizes` the load lowers
/// to `scales` admitted (ADR-0045 amendment of 2026-11-01, "Resize sizes lowering"; `v2` since the subset holds the linear
/// mode).
const RESIZE_ADMITTED_SIZES: &str = "resize-11-s9-v2";
/// The first profile version whose table widens Resize-11 to [`resize_s2_entry`].
pub const RESIZE_WIDENED_PROFILE: u32 = 8;

/// Resize-11 under the wider admitted subset `resize-11-s2-v1`: the version 1 entry, one admitted line different.
#[must_use]
pub fn resize_s2_entry() -> &'static OnnxSchemaEntry {
    static ENTRY: std::sync::OnceLock<OnnxSchemaEntry> = std::sync::OnceLock::new();
    ENTRY.get_or_init(|| {
        let mut entry = *resize_s1_entry();
        entry.admitted = RESIZE_ADMITTED_S2;
        entry.profile = RESIZE_WIDENED_PROFILE;
        entry
    })
}

/// The version 1 entry of Resize-11, which a head below version 8 names.
#[must_use]
pub fn resize_s1_entry() -> &'static OnnxSchemaEntry {
    ONNX_SCHEMA_TABLE
        .iter()
        .find(|entry| entry.admitted == RESIZE_ADMITTED)
        .unwrap_or(&ONNX_SCHEMA_TABLE[0])
}

/// Whether `entry` is a Resize-11 that admits the linear mode: the wider entry of version 8 or the compile table's.
#[must_use]
pub fn is_resize_wide(entry: &OnnxSchemaEntry) -> bool {
    entry.admitted == RESIZE_ADMITTED_S2 || entry.admitted == RESIZE_ADMITTED_SIZES
}

/// The compile table's `Resize-11`: the wider entry with `sizes` admitted. Never a head's entry; see [`head_entry`].
#[must_use]
pub fn resize_sizes_entry() -> &'static OnnxSchemaEntry {
    static ENTRY: std::sync::OnceLock<OnnxSchemaEntry> = std::sync::OnceLock::new();
    ENTRY.get_or_init(|| {
        let mut entry = *resize_s1_entry();
        entry.admitted = RESIZE_ADMITTED_SIZES;
        entry.profile = ONNX_COMPILE_PROFILE_FOLD;
        entry
    })
}

/// The entry a head of profile `version` names for a kept node resolved to `entry`: a `Resize` admitted against a wider
/// entry (the compile table's variant, whose `sizes` the load lowered, or version 8's) is named by version 1's entry
/// below version 8 and by the wider one from it; every other entry stands for itself.
#[must_use]
pub fn head_entry(entry: &'static OnnxSchemaEntry, version: u32) -> &'static OnnxSchemaEntry {
    if !is_resize_wide(entry) {
        entry
    } else if version < RESIZE_WIDENED_PROFILE {
        resize_s1_entry()
    } else {
        resize_s2_entry()
    }
}

const CONV_ADMITTED_S1: &str = "conv-11-s1-v1";
/// The admitted-subset name of Conv-11 in the version 6 and compile tables (ADR-0045 amendment of 2026-11-01, 1-D, dilated and
/// depthwise Conv): rank 3 or 4, any dilation of at least 1.
const CONV_ADMITTED_S2: &str = "conv-11-s2-v1";

/// Conv-11 under the wider admitted subset `conv-11-s2-v1`: the version 1 entry, one admitted line different.
#[must_use]
pub fn conv_s2_entry() -> &'static OnnxSchemaEntry {
    static ENTRY: std::sync::OnceLock<OnnxSchemaEntry> = std::sync::OnceLock::new();
    ENTRY.get_or_init(|| {
        let [first, ..] = &ONNX_SCHEMA_TABLE;
        let mut entry = *ONNX_SCHEMA_TABLE
            .iter()
            .find(|entry| entry.admitted == CONV_ADMITTED_S1)
            .unwrap_or(first);
        entry.admitted = CONV_ADMITTED_S2;
        entry.profile = 6;
        entry
    })
}

/// The version 1 entry a Conv-11 node within `conv-11-s1-v1` keeps in its head, in place of the wider entry the tables of version 6 and the
/// compile table resolve it to (the way [`head_entry`] maps the Resize variant back).
#[must_use]
pub fn conv_s1_entry() -> &'static OnnxSchemaEntry {
    ONNX_SCHEMA_TABLE
        .iter()
        .find(|entry| entry.admitted == CONV_ADMITTED_S1)
        .unwrap_or(&ONNX_SCHEMA_TABLE[0])
}

/// Whether `entry` is the wider Conv-11 of version 6.
#[must_use]
pub fn is_conv_s2(entry: &OnnxSchemaEntry) -> bool {
    entry.admitted == CONV_ADMITTED_S2
}

/// The latest `onnx-graph` profile version: the table that holds every entry of [`ONNX_SCHEMA_TABLE`], the wider Conv-11
/// ([`conv_s2_entry`]) and the wider Resize-11 ([`resize_s2_entry`]). An earlier version is a number passed to
/// [`schema_table`] (each table is the entries whose [`OnnxSchemaEntry::profile`] is at most that version).
pub const ONNX_PROFILE: u32 = 8;
/// The first profile version whose table widens Conv-11 to [`conv_s2_entry`].
const CONV_WIDENED_PROFILE: u32 = 6;
/// The *compile* table the load resolves a document against when it names a fold-only operator: the latest profile's table and
/// [`ONNX_SCHEMA_TABLE_COMPILE_ONLY`] and [`ONNX_SCHEMA_TABLE_FOLD_ONLY`]. It is not a head profile (a backend never declares it, a
/// head never names it): the head's profile is the lowest that holds the operations the folding leaves.
pub const ONNX_COMPILE_PROFILE_FOLD: u32 = 100;

/// The entries of profile `version` in `(op_type, since)` order. An unknown version has none.
#[must_use]
pub fn schema_table(version: u32) -> Vec<&'static OnnxSchemaEntry> {
    if !(1..=ONNX_PROFILE).contains(&version) && version != ONNX_COMPILE_PROFILE_FOLD {
        return Vec::new();
    }
    let compile = version == ONNX_COMPILE_PROFILE_FOLD;
    let mut entries: Vec<&'static OnnxSchemaEntry> = ONNX_SCHEMA_TABLE
        .iter()
        .filter(|entry| entry.profile <= version)
        .map(|entry| {
            if compile && entry.admitted == RESIZE_ADMITTED {
                resize_sizes_entry()
            } else if version >= RESIZE_WIDENED_PROFILE && entry.admitted == RESIZE_ADMITTED {
                resize_s2_entry()
            } else if version >= CONV_WIDENED_PROFILE && entry.admitted == CONV_ADMITTED_S1 {
                conv_s2_entry()
            } else {
                entry
            }
        })
        .collect();
    if compile {
        entries.extend(ONNX_SCHEMA_TABLE_COMPILE_ONLY.iter());
        entries.extend(ONNX_SCHEMA_TABLE_FOLD_ONLY.iter());
    }
    entries.sort_by(|left, right| (left.op_type, left.since).cmp(&(right.op_type, right.since)));
    entries
}

/// The entries `ONNX_SCHEMA_TABLE` holds that profile `version` adds to the table of the one before it.
pub fn added_in(version: u32) -> impl Iterator<Item = &'static OnnxSchemaEntry> {
    ONNX_SCHEMA_TABLE
        .iter()
        .filter(move |entry| entry.profile == version)
}

/// The profile version that first holds an operator of this name: the greatest profile among the table's entries of `op_type`
/// (a later version of the operator is a later entry), or zero for a name outside the table.
#[must_use]
pub fn op_type_profile(op_type: &str) -> u32 {
    ONNX_SCHEMA_TABLE
        .iter()
        .filter(|entry| entry.op_type == op_type)
        .map(|entry| entry.profile)
        .max()
        .unwrap_or(0)
}

/// `N` of profile `version`'s table: its op-type names (the charge model's figure).
#[must_use]
pub fn table_names(version: u32) -> u64 {
    schema_table(version).len() as u64
}

/// The table entries of an op type in profile `version` (one per registered version; one in S1), or none.
fn entries_in(version: u32, op_type: &str) -> impl Iterator<Item = &'static OnnxSchemaEntry> + '_ {
    schema_table(version)
        .into_iter()
        .filter(move |entry| entry.op_type == op_type)
}

/// The embedded specification versions of an op type of profile `version`'s table, or `None` for an op type
/// outside it (`V` of the charge table is their count, 0 when `None`).
#[must_use]
pub fn operator_versions(version: u32, op_type: &str) -> Option<&'static [u64]> {
    entries_in(version, op_type)
        .next()
        .map(|entry| entry.versions)
}

/// The greatest specification version of an operator of profile `version`'s table at or below `import`.
#[must_use]
pub fn select_version(version: u32, op_type: &str, import: u64) -> Option<u64> {
    operator_versions(version, op_type)?
        .iter()
        .copied()
        .filter(|selected| *selected <= import)
        .max()
}

/// Why a node resolves to no entry, in the order of contract section 3, step 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxResolveRefusal {
    /// IR below 3: no opset import exists.
    MissingImport { ir: u64 },
    /// A domain other than `ai.onnx`, or one the model does not import.
    UnregisteredDomain,
    /// The `ai.onnx` import is above the pinned specification's highest opset.
    ImportOutOfRange { import: u64 },
    /// The op type is not in the table.
    UnregisteredOperator,
    /// The operator has no specification version at or below the import.
    NoVersionAtImport { import: u64 },
    /// The selected version is not a table entry.
    UnregisteredVersion { since: u64, import: u64 },
}

/// Resolves a node to its entry (contract section 3, step 1, items 1–6). `domain` is the node's
/// canonical domain (`""` for `ai.onnx`) and `import` the model's import of that domain, if any.
pub fn resolve(
    profile: u32,
    ir: u64,
    domain: &str,
    import: Option<u64>,
    op_type: &str,
) -> Result<&'static OnnxSchemaEntry, OnnxResolveRefusal> {
    if ir < ONNX_FIRST_IR_WITH_IMPORTS {
        return Err(OnnxResolveRefusal::MissingImport { ir });
    }
    let import = match (domain.is_empty(), import) {
        (true, Some(import)) => import,
        _ => return Err(OnnxResolveRefusal::UnregisteredDomain),
    };
    if import > ONNX_SPEC_MAX_OPSET {
        return Err(OnnxResolveRefusal::ImportOutOfRange { import });
    }
    if operator_versions(profile, op_type).is_none() {
        return Err(OnnxResolveRefusal::UnregisteredOperator);
    }
    let since = select_version(profile, op_type, import)
        .ok_or(OnnxResolveRefusal::NoVersionAtImport { import })?;
    entries_in(profile, op_type)
        .find(|entry| entry.since == since)
        .or_else(|| alias_entry(profile, op_type, since))
        .or_else(|| earlier_alias_entry(profile, op_type, since))
        .ok_or(OnnxResolveRefusal::UnregisteredVersion { since, import })
}

/// **Version aliases** (ADR-0045 amendment of 2026-11-01, opset 13 and later): the specification versions of an operator
/// that changed nothing a float32 graph can see (an added element type, an added attribute whose default is the earlier
/// behaviour, which the entry does not name and so refuses when a node states it). A node that resolves to one of these
/// is the profile's entry of the operator with the greatest `since` below the alias version, so a model exported at opset 17
/// and one at opset 11 with the same graph build the same head. The alias list is not part of any profile's `schema_ref`.
///
/// Each row: the later specification's text for the operator, as the evidence lists it.
pub const ONNX_VERSION_ALIASES: [(&str, u64); 44] = [
    // Add, Sub, Mul, Div 13: bfloat16; 14: integer types in the type list, broadcasting unchanged
    ("Add", 13),
    ("Add", 14),
    ("Sub", 13),
    ("Sub", 14),
    ("Mul", 13),
    ("Mul", 14),
    ("Div", 13),
    ("Div", 14),
    // Sigmoid 13, Sqrt 13, Relu 13/14, Transpose 13/21, MatMul 13, Concat 13, Slice 13, Gather 13, Shape 13: bfloat16
    // and wider integer types only
    ("Sigmoid", 13),
    ("Sqrt", 13),
    ("Relu", 13),
    ("Relu", 14),
    ("Transpose", 13),
    ("Transpose", 21),
    ("MatMul", 13),
    ("Concat", 13),
    ("Slice", 13),
    ("Gather", 13),
    ("Shape", 13),
    // MaxPool 12: int8 and uint8 types; 22: bfloat16
    ("MaxPool", 12),
    ("MaxPool", 22),
    // Reshape 13: bfloat16; 14: `allowzero` (default 0, Reshape-5's behaviour); 19, 21: types
    ("Reshape", 13),
    ("Reshape", 14),
    ("Reshape", 19),
    ("Reshape", 21),
    // Resize 13: the `roi` rule; 18, 19: `antialias`, `axes`, `keep_aspect_ratio_policy` at their defaults
    ("Resize", 13),
    ("Resize", 18),
    ("Resize", 19),
    // Constant 12: sparse and string values (not admitted by the entry's attributes); 13, 19, 21: types
    ("Constant", 12),
    ("Constant", 13),
    ("Constant", 19),
    ("Constant", 21),
    // Conv 22: bfloat16
    ("Conv", 22),
    // Pow 12, 13, 15: integer exponents and bfloat16, the exponent rule of the entry is unchanged
    ("Pow", 12),
    ("Pow", 13),
    ("Pow", 15),
    // BatchNormalization 14: `training_mode` (0, the inference form this entry is); 15: types
    ("BatchNormalization", 14),
    ("BatchNormalization", 15),
    // ArgMax 12: `select_last_index` (an attribute the ArgMax entry names, default 0); 13: bfloat16. ReduceMax 12: int8 and uint8; 13: bfloat16
    ("ArgMax", 12),
    ("ArgMax", 13),
    ("ReduceMax", 12),
    ("ReduceMax", 13),
    // Flatten 13: bfloat16; 21: more element types
    ("Flatten", 13),
    ("Flatten", 21),
];

/// **The attributes a later version adds, which a node may state at their default** (ADR-0045 amendment of 2026-11-01): the integer
/// attributes of the alias rows, `(op_type, attribute, first version, default)`. A node that states one at another value, or any
/// other attribute the entry does not name, is refused by name.
pub const ONNX_ALIAS_ATTRIBUTES: [(&str, &str, u64, i64); 3] = [
    // Reshape-14: `allowzero` 0 is Reshape-5's behaviour (a 0 in `shape` copies the input's extent)
    ("Reshape", "allowzero", 14, 0),
    // Resize-18: `antialias` 0 is Resize-11's behaviour
    ("Resize", "antialias", 18, 0),
    // BatchNormalization-14: `training_mode` 0 is the inference form of BatchNormalization-9
    ("BatchNormalization", "training_mode", 14, 0),
];

/// The default of an alias-added attribute `attribute` of `op_type` at `import`, or `None` when it is not one.
#[must_use]
pub fn alias_attribute_default(op_type: &str, attribute: &str, import: u64) -> Option<i64> {
    ONNX_ALIAS_ATTRIBUTES
        .iter()
        .find(|(op, name, since, _)| *op == op_type && *name == attribute && import >= *since)
        .map(|(_, _, _, default)| *default)
}

/// **Earlier-version aliases** (ADR-0045 amendment of 2026-11-30, models exported below an entry's opset): the specification
/// versions of an operator that are the entry's own text less what a later version added (an element type the entry does not
/// compute, an optional operand or an attribute value the earlier text cannot state). A node that resolves to one of these is
/// the profile's entry of the operator with the least `since` above the alias version: everything the earlier version can say,
/// the entry reads the same way, so a model exported at opset 11 and one at opset 19 with the same graph build the same head and
/// no backend changes. The list is not part of any profile's `schema_ref`.
///
/// Each row: what the entry's version added over the row's, as the evidence lists it.
pub const ONNX_EARLIER_VERSION_ALIASES: [(&str, u64); 9] = [
    // Cast 9: `to` alone; 13 added bfloat16; 19 (the entry) added `saturate` and the float8 types
    ("Cast", 9),
    ("Cast", 13),
    // Clip 11: `min` and `max` are operands, float types; 12 added the integer types; 13 (the entry) bfloat16
    ("Clip", 11),
    ("Clip", 12),
    // PRelu 9: the slope broadcasts one way to X, as at 16 (the entry), which added bfloat16
    ("PRelu", 9),
    // Pad 11: `pads` and `constant_value` are operands, `mode` constant, reflect or edge; 13 added bfloat16; 18 the `axes`
    // operand; 19 (the entry) the `wrap` mode
    ("Pad", 11),
    ("Pad", 13),
    ("Pad", 18),
    // Gemm 11: A, B and an optional C with `alpha`, `beta`, `transA`, `transB`; 13 (the entry) added bfloat16. Gemm 9 has no
    // row: its C is required, and the entry would admit a node without one
    ("Gemm", 11),
];

/// The entry an earlier-version alias stands for in `profile`: the entry of `op_type` with the least `since` above `version`.
fn earlier_alias_entry(
    profile: u32,
    op_type: &str,
    version: u64,
) -> Option<&'static OnnxSchemaEntry> {
    ONNX_EARLIER_VERSION_ALIASES
        .iter()
        .any(|(name, aliased)| *name == op_type && *aliased == version)
        .then(|| {
            entries_in(profile, op_type)
                .filter(|entry| entry.since > version)
                .min_by_key(|entry| entry.since)
        })
        .flatten()
}

/// The entry an alias version stands for in `profile`: the entry of `op_type` with the greatest `since` below `version`.
fn alias_entry(profile: u32, op_type: &str, version: u64) -> Option<&'static OnnxSchemaEntry> {
    ONNX_VERSION_ALIASES
        .iter()
        .any(|(name, aliased)| *name == op_type && *aliased == version)
        .then(|| {
            entries_in(profile, op_type)
                .filter(|entry| entry.since < version)
                .max_by_key(|entry| entry.since)
        })
        .flatten()
}

/// An operand-count refusal (contract section 3, step 1, items 7–8). Both report the named
/// positions and, beside them, the non-empty names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxOperandRefusal {
    /// More positions named than the entry defines.
    TooMany {
        positions: u64,
        non_empty: u64,
        max: u64,
    },
    /// A required position is missing or holds an empty name.
    MissingRequired {
        positions: u64,
        non_empty: u64,
        position: u64,
    },
}

/// Checks a node's input or output names against the entry's operands. An empty name is an absent
/// optional operand: legal at an optional position, a refusal at a required one.
pub fn check_operands(
    schema: &[OnnxOperandSchema],
    names: &[&str],
) -> Result<(), OnnxOperandRefusal> {
    let positions = names.len() as u64;
    let non_empty = names.iter().filter(|name| !name.is_empty()).count() as u64;
    let variadic_tail = schema.last().is_some_and(|operand| operand.variadic);
    if names.len() > schema.len() && !variadic_tail {
        return Err(OnnxOperandRefusal::TooMany {
            positions,
            non_empty,
            max: schema.len() as u64,
        });
    }
    for (position, operand) in schema.iter().enumerate() {
        let given = names.get(position).copied().unwrap_or("");
        if !operand.optional && given.is_empty() {
            return Err(OnnxOperandRefusal::MissingRequired {
                positions,
                non_empty,
                position: position as u64,
            });
        }
    }
    Ok(())
}

/// A present attribute's value, decoded from the wire by the caller in the entry's declared kind.
#[derive(Clone, Debug, PartialEq)]
pub enum OnnxAttributeInput<'a> {
    Float(f32),
    Int(i64),
    Text(&'a [u8]),
    Ints(Vec<i64>),
    /// A present TENSOR attribute; `external` when its payload lives outside the document.
    Tensor {
        external: bool,
    },
    /// A present SPARSE_TENSOR attribute.
    SparseTensor,
}

/// `auto_pad`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxAutoPad {
    NotSet,
    SameUpper,
    SameLower,
    Valid,
}

/// Resize `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxResizeMode {
    Nearest,
    Linear,
    Cubic,
}

/// Resize `coordinate_transformation_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxCoordinateTransformation {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    TfCropAndResize,
}

/// Resize `nearest_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxNearestMode {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

/// A string attribute as a closed enum. A spelling the specification does not define becomes
/// `Unrecognized`, which owns no text and which no admitted subset admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxChoice {
    AutoPad(OnnxAutoPad),
    ResizeMode(OnnxResizeMode),
    CoordinateTransformation(OnnxCoordinateTransformation),
    NearestMode(OnnxNearestMode),
    PadMode(OnnxPadMode),
    Unrecognized,
}

/// Pad `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxPadMode {
    Constant,
    Reflect,
    Edge,
    Wrap,
}

impl OnnxChoice {
    fn parse(attribute: &str, value: &[u8]) -> Self {
        match (attribute, value) {
            ("auto_pad", b"NOTSET") => Self::AutoPad(OnnxAutoPad::NotSet),
            ("auto_pad", b"SAME_UPPER") => Self::AutoPad(OnnxAutoPad::SameUpper),
            ("auto_pad", b"SAME_LOWER") => Self::AutoPad(OnnxAutoPad::SameLower),
            ("auto_pad", b"VALID") => Self::AutoPad(OnnxAutoPad::Valid),
            ("mode", b"nearest") => Self::ResizeMode(OnnxResizeMode::Nearest),
            ("mode", b"linear") => Self::ResizeMode(OnnxResizeMode::Linear),
            ("mode", b"cubic") => Self::ResizeMode(OnnxResizeMode::Cubic),
            ("mode", b"constant") => Self::PadMode(OnnxPadMode::Constant),
            ("mode", b"reflect") => Self::PadMode(OnnxPadMode::Reflect),
            ("mode", b"edge") => Self::PadMode(OnnxPadMode::Edge),
            ("mode", b"wrap") => Self::PadMode(OnnxPadMode::Wrap),
            ("coordinate_transformation_mode", b"half_pixel") => {
                Self::CoordinateTransformation(OnnxCoordinateTransformation::HalfPixel)
            }
            ("coordinate_transformation_mode", b"pytorch_half_pixel") => {
                Self::CoordinateTransformation(OnnxCoordinateTransformation::PytorchHalfPixel)
            }
            ("coordinate_transformation_mode", b"align_corners") => {
                Self::CoordinateTransformation(OnnxCoordinateTransformation::AlignCorners)
            }
            ("coordinate_transformation_mode", b"asymmetric") => {
                Self::CoordinateTransformation(OnnxCoordinateTransformation::Asymmetric)
            }
            ("coordinate_transformation_mode", b"tf_crop_and_resize") => {
                Self::CoordinateTransformation(OnnxCoordinateTransformation::TfCropAndResize)
            }
            ("nearest_mode", b"round_prefer_floor") => {
                Self::NearestMode(OnnxNearestMode::RoundPreferFloor)
            }
            ("nearest_mode", b"round_prefer_ceil") => {
                Self::NearestMode(OnnxNearestMode::RoundPreferCeil)
            }
            ("nearest_mode", b"floor") => Self::NearestMode(OnnxNearestMode::Floor),
            ("nearest_mode", b"ceil") => Self::NearestMode(OnnxNearestMode::Ceil),
            _ => Self::Unrecognized,
        }
    }
}

/// One normalized attribute value.
#[derive(Clone, Debug, PartialEq)]
pub enum OnnxNormalizedValue {
    Float(f32),
    Int(i64),
    Ints(Vec<i64>),
    Choice(OnnxChoice),
    /// A present TENSOR attribute (Constant `value`); `external` as in [`OnnxAttributeInput`].
    Tensor {
        external: bool,
    },
    /// A present SPARSE_TENSOR attribute (Constant `sparse_value`).
    SparseTensor,
    /// A prose default the specification states in terms of the rank, resolved in S2; for an
    /// attribute with no default (Constant's two), the marker that it is absent.
    Default,
}

/// A node's normalized attributes: one value per attribute the entry defines, in schema order.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxNormalizedRecord {
    values: Vec<OnnxNormalizedValue>,
}

impl OnnxNormalizedRecord {
    /// The values, in the entry's attribute order.
    #[must_use]
    pub fn values(&self) -> &[OnnxNormalizedValue] {
        &self.values
    }

    /// The value of a defined attribute, by name.
    #[must_use]
    pub fn get(&self, entry: &OnnxSchemaEntry, name: &str) -> Option<&OnnxNormalizedValue> {
        entry
            .attribute_index(name)
            .and_then(|index| self.values.get(index))
    }
}

/// A present attribute the entry defines in another kind (contract section 3, step 2). The
/// caller checks the name first with [`OnnxSchemaEntry::attribute_index`].
#[must_use]
pub fn kind_matches(entry: &OnnxSchemaEntry, index: usize, wire_code: u64) -> bool {
    entry
        .attributes
        .get(index)
        .is_some_and(|attribute| attribute.kind.wire_code() == wire_code)
}

/// Builds the normalized record (contract section 5). `present` holds `(attribute index, value)`
/// for every present attribute, each already checked by name and kind. An absent required
/// attribute refuses with its index (contract section 3, step 3).
pub fn normalize(
    entry: &OnnxSchemaEntry,
    present: Vec<(usize, OnnxAttributeInput<'_>)>,
) -> Result<OnnxNormalizedRecord, usize> {
    let mut slots: Vec<Option<OnnxAttributeInput<'_>>> = vec![None; entry.attributes.len()];
    for (index, value) in present {
        if let Some(slot) = slots.get_mut(index) {
            *slot = Some(value);
        }
    }
    if let Some(missing) = entry
        .attributes
        .iter()
        .zip(&slots)
        .position(|(attribute, slot)| {
            attribute.default == OnnxAttributeDefault::Required && slot.is_none()
        })
    {
        return Err(missing);
    }
    let values = entry
        .attributes
        .iter()
        .zip(slots)
        .map(|(attribute, slot)| match slot {
            Some(OnnxAttributeInput::Float(value)) => OnnxNormalizedValue::Float(value),
            Some(OnnxAttributeInput::Int(value)) => OnnxNormalizedValue::Int(value),
            Some(OnnxAttributeInput::Ints(values)) => OnnxNormalizedValue::Ints(values),
            Some(OnnxAttributeInput::Tensor { external }) => {
                OnnxNormalizedValue::Tensor { external }
            }
            Some(OnnxAttributeInput::SparseTensor) => OnnxNormalizedValue::SparseTensor,
            Some(OnnxAttributeInput::Text(text)) => {
                OnnxNormalizedValue::Choice(OnnxChoice::parse(attribute.name, text))
            }
            None => match attribute.default {
                OnnxAttributeDefault::Int(value) => OnnxNormalizedValue::Int(value),
                OnnxAttributeDefault::Float { value, .. } => OnnxNormalizedValue::Float(value),
                OnnxAttributeDefault::Text(text) => {
                    OnnxNormalizedValue::Choice(OnnxChoice::parse(attribute.name, text.as_bytes()))
                }
                OnnxAttributeDefault::Prose | OnnxAttributeDefault::Required => {
                    OnnxNormalizedValue::Default
                }
            },
        })
        .collect();
    Ok(OnnxNormalizedRecord { values })
}

/// Why a normalized node is not admitted (contract section 3, step 4; section 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxAdmitRefusal {
    /// A value invalid in every slice (section 4a).
    Value { attribute: &'static str },
    /// A valid value outside the S1 subset (section 4b).
    NotAdmitted { attribute: &'static str },
    /// A named optional input the subset does not admit (erratum E-1: Resize `sizes`).
    InputNotAdmitted { input: &'static str },
    /// A named optional output the subset does not admit.
    OutputNotAdmitted { output: &'static str },
}

const SPATIAL_LISTS: [&str; 4] = ["dilations", "kernel_shape", "pads", "strides"];
const BOOLEAN_INTS: [&str; 4] = [
    "ceil_mode",
    "storage_order",
    "exclude_outside",
    "count_include_pad",
];

fn ints<'r>(
    record: &'r OnnxNormalizedRecord,
    entry: &OnnxSchemaEntry,
    name: &str,
) -> Option<&'r [i64]> {
    match record.get(entry, name) {
        Some(OnnxNormalizedValue::Ints(values)) => Some(values),
        _ => None,
    }
}

fn int(record: &OnnxNormalizedRecord, entry: &OnnxSchemaEntry, name: &str) -> Option<i64> {
    match record.get(entry, name) {
        Some(OnnxNormalizedValue::Int(value)) => Some(*value),
        _ => None,
    }
}

fn choice(
    record: &OnnxNormalizedRecord,
    entry: &OnnxSchemaEntry,
    name: &str,
) -> Option<OnnxChoice> {
    match record.get(entry, name) {
        Some(OnnxNormalizedValue::Choice(choice)) => Some(*choice),
        _ => None,
    }
}

fn float_bits(record: &OnnxNormalizedRecord, entry: &OnnxSchemaEntry, name: &str) -> Option<f32> {
    match record.get(entry, name) {
        Some(OnnxNormalizedValue::Float(value)) => Some(*value),
        _ => None,
    }
}

/// The value rules of contract section 4a, in schema attribute order.
fn value_rules(entry: &OnnxSchemaEntry, record: &OnnxNormalizedRecord) -> Option<&'static str> {
    match entry.operator {
        OnnxOperator::Conv
        | OnnxOperator::ConvTranspose
        | OnnxOperator::MaxPool
        | OnnxOperator::AveragePool
        | OnnxOperator::Resize => {
            for (attribute, value) in entry.attributes.iter().zip(record.values()) {
                let refused = match value {
                    OnnxNormalizedValue::Int(value) if BOOLEAN_INTS.contains(&attribute.name) => {
                        !(0..=1).contains(value)
                    }
                    OnnxNormalizedValue::Int(value)
                        if matches!(
                            entry.operator,
                            OnnxOperator::Conv | OnnxOperator::ConvTranspose
                        ) && attribute.name == "group" =>
                    {
                        *value < 1
                    }
                    OnnxNormalizedValue::Ints(values)
                        if SPATIAL_LISTS.contains(&attribute.name) =>
                    {
                        let floor = if attribute.name == "pads" { 0 } else { 1 };
                        values.iter().any(|value| *value < floor)
                    }
                    _ => false,
                };
                if refused {
                    return Some(attribute.name);
                }
            }
            if entry.operator != OnnxOperator::Resize {
                return list_lengths(entry, record);
            }
            None
        }
        OnnxOperator::Transpose => match ints(record, entry, "perm") {
            Some(perm) => {
                let mut sorted = perm.to_vec();
                sorted.sort_unstable();
                let identity = sorted
                    .iter()
                    .enumerate()
                    .all(|(index, value)| i64::try_from(index).is_ok_and(|index| index == *value));
                (!identity).then_some("perm")
            }
            None => None,
        },
        OnnxOperator::Add
        | OnnxOperator::Constant
        | OnnxOperator::Identity
        | OnnxOperator::Relu
        | OnnxOperator::Reshape
        | OnnxOperator::Sigmoid
        | OnnxOperator::Concat
        | OnnxOperator::Mul
        | OnnxOperator::Slice
        | OnnxOperator::Gather
        | OnnxOperator::Shape
        | OnnxOperator::Unsqueeze
        | OnnxOperator::GlobalAveragePool
        | OnnxOperator::Div
        | OnnxOperator::Sub
        | OnnxOperator::MatMul
        | OnnxOperator::Pow
        | OnnxOperator::ReduceMean
        | OnnxOperator::Softmax
        | OnnxOperator::Sqrt
        | OnnxOperator::Squeeze
        | OnnxOperator::Split
        | OnnxOperator::Flatten
        | OnnxOperator::Erf
        | OnnxOperator::Tanh
        | OnnxOperator::Sin
        | OnnxOperator::Cos
        | OnnxOperator::Exp
        | OnnxOperator::Reciprocal
        | OnnxOperator::Softplus
        | OnnxOperator::Clip
        | OnnxOperator::PRelu
        | OnnxOperator::Equal
        | OnnxOperator::Where
        | OnnxOperator::ConstantOfShape
        | OnnxOperator::Expand
        | OnnxOperator::Tile
        | OnnxOperator::Pad
        | OnnxOperator::Gemm
        | OnnxOperator::ReduceSum
        | OnnxOperator::ArgMax
        | OnnxOperator::ReduceMax
        | OnnxOperator::Cast => None,
        // LayerNormalization: epsilon is a positive finite float
        OnnxOperator::LayerNormalization => float_bits(record, entry, "epsilon")
            .is_none_or(|epsilon| !(epsilon.is_finite() && epsilon > 0.0))
            .then_some("epsilon"),
        // epsilon is a positive finite float; momentum is ignored (inference form)
        OnnxOperator::BatchNormalization => float_bits(record, entry, "epsilon")
            .is_none_or(|epsilon| !(epsilon.is_finite() && epsilon > 0.0))
            .then_some("epsilon"),
        OnnxOperator::HardSigmoid => ["alpha", "beta"]
            .into_iter()
            .find(|name| float_bits(record, entry, name).is_none_or(|v| !v.is_finite())),
    }
}

/// The list-length relations that need no rank (contract section 4a): `k` is the length of the
/// first present of `kernel_shape`, `strides`, `dilations`, or half of `pads`.
fn list_lengths(entry: &OnnxSchemaEntry, record: &OnnxNormalizedRecord) -> Option<&'static str> {
    let mut k = None;
    for name in ["kernel_shape", "strides", "dilations"] {
        if let Some(values) = ints(record, entry, name) {
            k = Some(values.len());
            break;
        }
    }
    if k.is_none()
        && let Some(pads) = ints(record, entry, "pads")
    {
        if pads.len() % 2 != 0 {
            return Some("pads");
        }
        k = Some(pads.len() / 2);
    }
    let k = k?;
    for name in SPATIAL_LISTS {
        if let Some(values) = ints(record, entry, name) {
            let expected = if name == "pads" { 2 * k } else { k };
            if values.len() != expected {
                return Some(name);
            }
        }
    }
    None
}

/// The admitted subset of contract section 4b.
fn subset_rules(
    entry: &OnnxSchemaEntry,
    record: &OnnxNormalizedRecord,
    input_names: &[&str],
    output_names: &[&str],
) -> Option<OnnxAdmitRefusal> {
    let not = |attribute| Some(OnnxAdmitRefusal::NotAdmitted { attribute });
    let unit_dilations = |record: &OnnxNormalizedRecord| {
        ints(record, entry, "dilations").is_none_or(|values| values.iter().all(|value| *value == 1))
    };
    match entry.operator {
        OnnxOperator::Conv => {
            if choice(record, entry, "auto_pad") != Some(OnnxChoice::AutoPad(OnnxAutoPad::NotSet)) {
                return not("auto_pad");
            }
            if entry.admitted == CONV_ADMITTED_S1 && !unit_dilations(record) {
                return not("dilations");
            }
            None
        }
        OnnxOperator::MaxPool => {
            if choice(record, entry, "auto_pad") != Some(OnnxChoice::AutoPad(OnnxAutoPad::NotSet)) {
                return not("auto_pad");
            }
            if int(record, entry, "ceil_mode") != Some(0) {
                return not("ceil_mode");
            }
            if int(record, entry, "storage_order") != Some(0) {
                return not("storage_order");
            }
            if !unit_dilations(record) {
                return not("dilations");
            }
            if output_names.get(1).is_some_and(|name| !name.is_empty()) {
                return Some(OnnxAdmitRefusal::OutputNotAdmitted { output: "Indices" });
            }
            None
        }
        OnnxOperator::Resize => {
            let mode = choice(record, entry, "mode");
            let transformation = choice(record, entry, "coordinate_transformation_mode");
            // the wider subset: linear over half-pixel coordinates, whose `nearest_mode` no value reads
            let linear = is_resize_wide(entry)
                && mode == Some(OnnxChoice::ResizeMode(OnnxResizeMode::Linear));
            if linear {
                if transformation
                    != Some(OnnxChoice::CoordinateTransformation(
                        OnnxCoordinateTransformation::HalfPixel,
                    ))
                {
                    return not("coordinate_transformation_mode");
                }
            } else {
                if mode != Some(OnnxChoice::ResizeMode(OnnxResizeMode::Nearest)) {
                    return not("mode");
                }
                if transformation
                    != Some(OnnxChoice::CoordinateTransformation(
                        OnnxCoordinateTransformation::Asymmetric,
                    ))
                {
                    return not("coordinate_transformation_mode");
                }
                if choice(record, entry, "nearest_mode")
                    != Some(OnnxChoice::NearestMode(OnnxNearestMode::Floor))
                {
                    return not("nearest_mode");
                }
            }
            if int(record, entry, "exclude_outside") != Some(0) {
                return not("exclude_outside");
            }
            // Only at the defaults, compared as f32 (−0.75 and 0.0; NaN never equals).
            if float_bits(record, entry, "cubic_coeff_a") != Some(-0.75) {
                return not("cubic_coeff_a");
            }
            if float_bits(record, entry, "extrapolation_value") != Some(0.0) {
                return not("extrapolation_value");
            }
            // `sizes` absent: not named, or named with the empty name (erratum E-1). The compile table's variant lowers it,
            // and so does the load for a linear Resize under any wider entry (its head holds the `scales` alone).
            if entry.admitted != RESIZE_ADMITTED_SIZES
                && !linear
                && input_names.get(3).is_some_and(|name| !name.is_empty())
            {
                return Some(OnnxAdmitRefusal::InputNotAdmitted { input: "sizes" });
            }
            None
        }
        // Constant-11, subset `constant-11-s2-v1` (S2 contract section 1.1): `sparse_value` absent;
        // `value` present with a payload inside the document.
        OnnxOperator::Constant => {
            if record.get(entry, "sparse_value") != Some(&OnnxNormalizedValue::Default) {
                return not("sparse_value");
            }
            if record.get(entry, "value") != Some(&OnnxNormalizedValue::Tensor { external: false })
            {
                return not("value");
            }
            None
        }
        // ConstantOfShape-9: `value`, when present, carries its payload inside the document.
        OnnxOperator::ConstantOfShape => {
            if record.get(entry, "value") == Some(&OnnxNormalizedValue::Tensor { external: true }) {
                return not("value");
            }
            None
        }
        // Pad-19, subset `pad-19-s19-v1`: `constant` and `edge`; the `axes` input absent (every axis is padded).
        OnnxOperator::Pad => {
            if !matches!(
                choice(record, entry, "mode"),
                Some(OnnxChoice::PadMode(
                    OnnxPadMode::Constant | OnnxPadMode::Edge
                ))
            ) {
                return not("mode");
            }
            if input_names.get(3).is_some_and(|name| !name.is_empty()) {
                return Some(OnnxAdmitRefusal::InputNotAdmitted { input: "axes" });
            }
            None
        }
        // Gemm-13, subset `gemm-13-s13-v1`: `alpha` and `beta` one, `A` not transposed.
        OnnxOperator::Gemm => {
            if float_bits(record, entry, "alpha") != Some(1.0) {
                return not("alpha");
            }
            if float_bits(record, entry, "beta") != Some(1.0) {
                return not("beta");
            }
            if int(record, entry, "transA") != Some(0) {
                return not("transA");
            }
            if !matches!(int(record, entry, "transB"), Some(0 | 1)) {
                return not("transB");
            }
            None
        }
        // LayerNormalization-17, subset `layernormalization-17-s17-v1`: the last axis, `stash_type` float.
        OnnxOperator::LayerNormalization => {
            if int(record, entry, "axis") != Some(-1) {
                return not("axis");
            }
            if int(record, entry, "stash_type") != Some(1) {
                return not("stash_type");
            }
            None
        }
        // ReduceSum-13, subset `reducesum-13-s13-v1`: `noop_with_empty_axes` zero and the `axes` input present.
        OnnxOperator::ReduceSum => {
            if int(record, entry, "noop_with_empty_axes") != Some(0) {
                return not("noop_with_empty_axes");
            }
            if !input_names.get(1).is_some_and(|name| !name.is_empty()) {
                return Some(OnnxAdmitRefusal::InputNotAdmitted { input: "axes" });
            }
            None
        }
        OnnxOperator::Expand | OnnxOperator::Tile => None,
        // AveragePool-11, subset `averagepool-11-s11-v1`: explicit window, no padding, no ceil, padding not counted.
        OnnxOperator::AveragePool => {
            if choice(record, entry, "auto_pad") != Some(OnnxChoice::AutoPad(OnnxAutoPad::NotSet)) {
                return not("auto_pad");
            }
            if int(record, entry, "ceil_mode") != Some(0) {
                return not("ceil_mode");
            }
            if int(record, entry, "count_include_pad") != Some(0) {
                return not("count_include_pad");
            }
            if ints(record, entry, "pads").is_some_and(|v| v.iter().any(|x| *x != 0)) {
                return not("pads");
            }
            None
        }
        // ReduceMean-11, subset `reducemean-11-s11-v1`: `keepdims` 1 and the axes listed (the last axis is checked with the rank).
        OnnxOperator::ReduceMean => {
            if int(record, entry, "keepdims") != Some(1) {
                return not("keepdims");
            }
            if ints(record, entry, "axes").is_none() {
                return not("axes");
            }
            None
        }
        // ArgMax-11, subset `argmax-11-s11-v1`: `keepdims` 1 and `select_last_index` 0 (the axis is checked with the rank).
        OnnxOperator::ArgMax => {
            if int(record, entry, "keepdims") != Some(1) {
                return not("keepdims");
            }
            if int(record, entry, "select_last_index") != Some(0) {
                return not("select_last_index");
            }
            None
        }
        // ReduceMax-11, subset `reducemax-11-s11-v1`: `keepdims` 1 and the axes listed (the last axis is checked with the rank).
        OnnxOperator::ReduceMax => {
            if int(record, entry, "keepdims") != Some(1) {
                return not("keepdims");
            }
            if ints(record, entry, "axes").is_none() {
                return not("axes");
            }
            None
        }
        // BatchNormalization-9, subset `batchnormalization-9-s10-v1`: the inference form, only `Y` named.
        OnnxOperator::BatchNormalization => ["mean", "var", "saved_mean", "saved_var"]
            .into_iter()
            .enumerate()
            .find(|(offset, _)| {
                output_names
                    .get(offset + 1)
                    .is_some_and(|name| !name.is_empty())
            })
            .map(|(_, output)| OnnxAdmitRefusal::OutputNotAdmitted { output }),
        // ConvTranspose-11, subset `convtranspose-11-s10-v1`: one group, unit dilations, no padding, no output padding.
        OnnxOperator::ConvTranspose => {
            if choice(record, entry, "auto_pad") != Some(OnnxChoice::AutoPad(OnnxAutoPad::NotSet)) {
                return not("auto_pad");
            }
            if int(record, entry, "group") != Some(1) {
                return not("group");
            }
            if !unit_dilations(record) {
                return not("dilations");
            }
            for name in ["pads", "output_padding"] {
                if ints(record, entry, name).is_some_and(|v| v.iter().any(|x| *x != 0)) {
                    return not(name);
                }
            }
            None
        }
        // Gather-11, subset `gather-11-s8-v1`: axis 0 only (a shape vector is one-dimensional).
        OnnxOperator::Gather => (int(record, entry, "axis") != Some(0))
            .then_some(OnnxAdmitRefusal::NotAdmitted { attribute: "axis" }),
        OnnxOperator::Add
        | OnnxOperator::Identity
        | OnnxOperator::Relu
        | OnnxOperator::Reshape
        | OnnxOperator::Sigmoid
        | OnnxOperator::Transpose
        | OnnxOperator::Concat
        | OnnxOperator::Mul
        | OnnxOperator::Slice
        | OnnxOperator::Shape
        | OnnxOperator::Unsqueeze
        | OnnxOperator::GlobalAveragePool
        | OnnxOperator::HardSigmoid
        | OnnxOperator::Div
        | OnnxOperator::Sub
        | OnnxOperator::MatMul
        | OnnxOperator::Pow
        | OnnxOperator::Softmax
        | OnnxOperator::Sqrt
        | OnnxOperator::Squeeze
        | OnnxOperator::Split
        | OnnxOperator::Flatten
        | OnnxOperator::Erf
        | OnnxOperator::Tanh
        | OnnxOperator::Sin
        | OnnxOperator::Cos
        | OnnxOperator::Exp
        | OnnxOperator::Reciprocal
        | OnnxOperator::Softplus
        | OnnxOperator::Clip
        | OnnxOperator::PRelu
        | OnnxOperator::Equal
        | OnnxOperator::Where
        | OnnxOperator::Cast => None,
    }
}

/// Admits a normalized node: the value rules first (element rules, then the rank-free length rule;
/// erratum E-3), then the admitted subset (contract section 3, step 4). Both apply to defaulted
/// attributes as well as present ones; the subset also reads the node's operand names.
pub fn admit(
    entry: &OnnxSchemaEntry,
    record: &OnnxNormalizedRecord,
    input_names: &[&str],
    output_names: &[&str],
) -> Result<(), OnnxAdmitRefusal> {
    if let Some(attribute) = value_rules(entry, record) {
        return Err(OnnxAdmitRefusal::Value { attribute });
    }
    subset_rules(entry, record, input_names, output_names).map_or(Ok(()), Err)
}

/// The constant input a declared rule reads: Reshape's `shape` or Resize's `scales`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OnnxRuleConstant<'a> {
    Shape(&'a [i64]),
    Scales(&'a [f32]),
    /// Slice's constant inputs, the lists of equal length `starts`, `ends`, `axes`, `steps` (an absent `axes` or
    /// `steps` already defaulted by the caller: `axes` to `0..n`, `steps` to ones).
    Selection {
        starts: &'a [i64],
        ends: &'a [i64],
        axes: &'a [i64],
        steps: &'a [i64],
    },
}

/// Applies an entry's declared output-shape rule (contract section 6) to static input shapes, in
/// input order (an absent optional input as an empty shape). S1 declares the rules; S2 applies
/// them over graphs and owns their refusals, so an inconsistent input answers `None` here.
#[must_use]
pub fn declared_output_shape(
    entry: &OnnxSchemaEntry,
    record: &OnnxNormalizedRecord,
    inputs: &[&[u64]],
    constant: Option<OnnxRuleConstant<'_>>,
) -> Option<Vec<u64>> {
    let x = inputs.first()?;
    match entry.operator {
        OnnxOperator::Relu
        | OnnxOperator::Sigmoid
        | OnnxOperator::Identity
        | OnnxOperator::BatchNormalization
        | OnnxOperator::HardSigmoid
        | OnnxOperator::Sqrt
        | OnnxOperator::Pow
        | OnnxOperator::Softmax
        | OnnxOperator::Erf
        | OnnxOperator::Tanh
        | OnnxOperator::Sin
        | OnnxOperator::Cos
        | OnnxOperator::Exp
        | OnnxOperator::Reciprocal
        | OnnxOperator::Softplus
        | OnnxOperator::Clip
        | OnnxOperator::PRelu
        | OnnxOperator::Cast => Some(x.to_vec()),
        OnnxOperator::Equal => broadcast(x, inputs.get(1)?),
        OnnxOperator::Where => broadcast(&broadcast(x, inputs.get(1)?)?, inputs.get(2)?),
        OnnxOperator::ReduceMean | OnnxOperator::ArgMax | OnnxOperator::ReduceMax => {
            let mut out = x.to_vec();
            *out.last_mut()? = 1;
            Some(out)
        }
        OnnxOperator::Squeeze => {
            let rank = i64::try_from(x.len()).ok()?;
            let axes = ints(record, entry, "axes")?;
            let mut drop = vec![false; x.len()];
            for axis in axes {
                let at = usize::try_from(if *axis < 0 { axis + rank } else { *axis }).ok()?;
                if *x.get(at)? != 1 || std::mem::replace(drop.get_mut(at)?, true) {
                    return None;
                }
            }
            Some(
                x.iter()
                    .zip(&drop)
                    .filter(|(_, d)| !**d)
                    .map(|(d, _)| *d)
                    .collect(),
            )
        }
        OnnxOperator::MatMul => {
            let b = inputs.get(1)?;
            let (a_batch, [m, k]) = x.split_last_chunk::<2>()?;
            let (b_batch, [k2, n]) = b.split_last_chunk::<2>()?;
            if k != k2 {
                return None;
            }
            let mut out = broadcast(a_batch, b_batch)?;
            out.extend([*m, *n]);
            Some(out)
        }
        OnnxOperator::GlobalAveragePool => match x {
            [n, c, _, _] => Some(vec![*n, *c, 1, 1]),
            _ => None,
        },
        // Kernel equal to stride (the admitted subset): each input pixel becomes a kernel-sized block.
        OnnxOperator::ConvTranspose => {
            let w = inputs.get(1)?;
            match (x, w) {
                ([n, _, h, wd], [_, m, kh, kw]) => {
                    Some(vec![*n, *m, h.checked_mul(*kh)?, wd.checked_mul(*kw)?])
                }
                _ => None,
            }
        }
        // A Constant has no input; its shape is its value's (B3 reads it from the attribute).
        OnnxOperator::Constant => None,
        // The fold-only entries have no declared output shape: the load computes the constant they fold to.
        OnnxOperator::Gather
        | OnnxOperator::Shape
        | OnnxOperator::Unsqueeze
        | OnnxOperator::Split
        | OnnxOperator::Flatten
        | OnnxOperator::ConstantOfShape
        | OnnxOperator::Expand
        | OnnxOperator::Tile
        | OnnxOperator::Pad
        | OnnxOperator::Gemm
        | OnnxOperator::ReduceSum => None,
        OnnxOperator::LayerNormalization => Some(x.to_vec()),
        OnnxOperator::Add | OnnxOperator::Mul | OnnxOperator::Sub | OnnxOperator::Div => {
            broadcast(x, inputs.get(1)?)
        }
        OnnxOperator::Concat => {
            let rank = i64::try_from(x.len()).ok()?;
            let axis = int(record, entry, "axis")?;
            if axis < -rank || axis >= rank {
                return None;
            }
            let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?;
            let mut out = x.to_vec();
            let mut total = 0_u64;
            for shape in inputs {
                if shape.len() != x.len()
                    || shape
                        .iter()
                        .zip(x.iter())
                        .enumerate()
                        .any(|(a, (p, q))| a != axis && p != q)
                {
                    return None;
                }
                total = total.checked_add(*shape.get(axis)?)?;
            }
            *out.get_mut(axis)? = total;
            Some(out)
        }
        OnnxOperator::Slice => {
            let Some(OnnxRuleConstant::Selection {
                starts,
                ends,
                axes,
                steps,
            }) = constant
            else {
                return None;
            };
            let rank = i64::try_from(x.len()).ok()?;
            if starts.len() != ends.len()
                || starts.len() != axes.len()
                || starts.len() != steps.len()
            {
                return None;
            }
            let mut out = x.to_vec();
            let mut seen = vec![false; x.len()];
            for (((start, end), axis), step) in starts.iter().zip(ends).zip(axes).zip(steps) {
                if *axis < -rank || *axis >= rank || *step == 0 {
                    return None;
                }
                let axis = usize::try_from(if *axis < 0 { *axis + rank } else { *axis }).ok()?;
                if std::mem::replace(seen.get_mut(axis)?, true) {
                    return None;
                }
                let dim = i64::try_from(*x.get(axis)?).ok()?;
                *out.get_mut(axis)? = slice_extent(dim, *start, *end, *step);
            }
            Some(out)
        }
        OnnxOperator::Conv | OnnxOperator::MaxPool | OnnxOperator::AveragePool => {
            window(entry, record, x, inputs)
        }
        OnnxOperator::Reshape => {
            let Some(OnnxRuleConstant::Shape(target)) = constant else {
                return None;
            };
            let total = x
                .iter()
                .try_fold(1u64, |total, dim| total.checked_mul(*dim))?;
            let mut known = 1u64;
            for (index, dim) in target.iter().enumerate() {
                match dim {
                    -1 => {}
                    0 => known = known.checked_mul(*x.get(index)?)?,
                    other => known = known.checked_mul(u64::try_from(*other).ok()?)?,
                }
            }
            target
                .iter()
                .enumerate()
                .map(|(index, dim)| match dim {
                    -1 => total.checked_div(known),
                    0 => x.get(index).copied(),
                    other => u64::try_from(*other).ok(),
                })
                .collect()
        }
        OnnxOperator::Resize => {
            let Some(OnnxRuleConstant::Scales(scales)) = constant else {
                return None;
            };
            if scales.len() != x.len() {
                return None;
            }
            x.iter()
                .zip(scales)
                .map(|(dim, scale)| {
                    // floor(d · scale), the product in f64 from the f32 scale (contract section 6).
                    let product = (*dim as f64) * f64::from(*scale);
                    (product.is_finite() && product >= 0.0).then(|| product.floor() as u64)
                })
                .collect()
        }
        OnnxOperator::Transpose => match ints(record, entry, "perm") {
            Some(perm) => perm
                .iter()
                .map(|axis| {
                    usize::try_from(*axis)
                        .ok()
                        .and_then(|axis| x.get(axis).copied())
                })
                .collect(),
            None => Some(x.iter().rev().copied().collect()),
        },
    }
}

/// The count Slice-13 selects on an axis of extent `dim` (the specification's clamps: a negative `start` or `end` adds
/// `dim`; a positive step clamps both to `[0, dim]`, a negative step clamps `start` to `[0, dim - 1]` and `end` to
/// `[-1, dim - 1]`).
#[must_use]
pub fn slice_extent(dim: i64, start: i64, end: i64, step: i64) -> u64 {
    let wrap = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
    let (start, end) = (wrap(start), wrap(end));
    let count = if step > 0 {
        let (s, e) = (start.clamp(0, dim), end.clamp(0, dim));
        if e > s { (e - s + step - 1) / step } else { 0 }
    } else {
        let (s, e) = (start.clamp(0, dim - 1), end.clamp(-1, dim - 1));
        if s > e {
            (s - e + (-step) - 1) / (-step)
        } else {
            0
        }
    };
    u64::try_from(count).unwrap_or(0)
}

fn broadcast(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    let rank = a.len().max(b.len());
    let pad = |shape: &[u64]| {
        let mut padded = vec![1u64; rank - shape.len()];
        padded.extend_from_slice(shape);
        padded
    };
    pad(a)
        .into_iter()
        .zip(pad(b))
        .map(|(p, q)| match (p, q) {
            (1, q) => Some(q),
            (p, 1) => Some(p),
            (p, q) if p == q => Some(p),
            _ => None,
        })
        .collect()
}

fn window(
    entry: &OnnxSchemaEntry,
    record: &OnnxNormalizedRecord,
    x: &[u64],
    inputs: &[&[u64]],
) -> Option<Vec<u64>> {
    let spatial = x.len().checked_sub(2)?;
    let (kernel, channels): (Vec<u64>, u64) = if entry.operator == OnnxOperator::Conv {
        let w = inputs.get(1)?;
        let kernel = match ints(record, entry, "kernel_shape") {
            Some(values) => to_unsigned(values)?,
            None => w.get(2..)?.to_vec(),
        };
        (kernel, *w.first()?)
    } else {
        (
            to_unsigned(ints(record, entry, "kernel_shape")?)?,
            *x.get(1)?,
        )
    };
    let ones = vec![1u64; spatial];
    let strides = ints(record, entry, "strides").map_or(Some(ones.clone()), to_unsigned)?;
    let dilations = ints(record, entry, "dilations").map_or(Some(ones), to_unsigned)?;
    let pads = ints(record, entry, "pads").map_or(Some(vec![0u64; 2 * spatial]), to_unsigned)?;
    let mut out = vec![*x.first()?, channels];
    for axis in 0..spatial {
        // Checked throughout: a zero stride, an overflow or a window larger than the padded
        // extent answers `None`, never a panic or a wrapped value (implementation review L-4).
        let extent = x
            .get(2 + axis)?
            .checked_add(*pads.get(axis)?)?
            .checked_add(*pads.get(axis + spatial)?)?;
        let span = dilations
            .get(axis)?
            .checked_mul(kernel.get(axis)?.checked_sub(1)?)?
            .checked_add(1)?;
        let steps = extent.checked_sub(span)?.checked_div(*strides.get(axis)?)?;
        out.push(steps.checked_add(1)?);
    }
    Some(out)
}

fn to_unsigned(values: &[i64]) -> Option<Vec<u64>> {
    values
        .iter()
        .map(|value| u64::try_from(*value).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(op_type: &str) -> &'static OnnxSchemaEntry {
        ONNX_SCHEMA_TABLE
            .iter()
            .find(|entry| entry.op_type == op_type)
            .unwrap()
    }

    /// Guards `ATTRIBUTE_LIST_COPIES` in model-runtime: it equals four only because `infer`
    /// checks every `ints` list against a length rule before the later copies are made.
    #[test]
    fn every_ints_attribute_has_a_length_rule() {
        let mut ints = 0;
        for entry in added_in(1) {
            for attribute in entry.attributes {
                if attribute.kind == OnnxAttributeKind::Ints {
                    ints += 1;
                    assert!(
                        (1..=8).contains(&attribute.max_len),
                        "{}.{} is an ints attribute without a length rule of at most eight",
                        entry.op_type,
                        attribute.name
                    );
                } else {
                    assert_eq!(attribute.max_len, 0, "{}.{}", entry.op_type, attribute.name);
                }
            }
        }
        assert_eq!(ints, 9);
    }

    #[test]
    fn the_table_is_in_name_order_with_one_entry_per_operator() {
        let names: Vec<&str> = added_in(1).map(|entry| entry.op_type).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(names, sorted);
        for entry in &ONNX_SCHEMA_TABLE {
            assert!(entry.versions.contains(&entry.since));
            assert!(entry.versions.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    /// **An operator exported below its entry's opset resolves to the entry where the earlier text is the entry's own less what a later version
    /// added** (ADR-0045 amendment of 2026-11-30), and a version with no row is still refused by its number. Every row names a specification version
    /// of an operator that has an entry above it.
    ///
    /// **Mutation.** Take the lookup out of `resolve`, or let `earlier_alias_entry` look below the version: the first loop fails. Add a row for
    /// PRelu 7 or Cast 6: a refusal below fails.
    #[test]
    fn an_earlier_version_resolves_to_the_entry_above_it() {
        for (op_type, imports, entry) in [
            ("Cast", 9..=18, 19),
            ("Clip", 11..=12, 13),
            ("PRelu", 9..=15, 16),
            ("Pad", 11..=18, 19),
            ("Gemm", 11..=12, 13),
        ] {
            for import in imports {
                assert_eq!(
                    resolve(ONNX_PROFILE, 10, "", Some(import), op_type).map(|found| found.since),
                    Ok(entry),
                    "{op_type} at opset {import}"
                );
            }
        }
        for (op_type, import, since) in [
            ("PRelu", 8, 7),
            ("Cast", 8, 6),
            ("Clip", 10, 6),
            ("Pad", 10, 2),
            ("Gemm", 10, 9),
        ] {
            assert_eq!(
                resolve(ONNX_PROFILE, 10, "", Some(import), op_type),
                Err(OnnxResolveRefusal::UnregisteredVersion { since, import }),
                "{op_type} at opset {import}"
            );
        }
        for (op_type, version) in ONNX_EARLIER_VERSION_ALIASES {
            let above = ONNX_SCHEMA_TABLE
                .iter()
                .filter(|entry| entry.op_type == op_type && entry.since > version)
                .min_by_key(|entry| entry.since)
                .unwrap_or_else(|| panic!("{op_type}-{version} has no entry above it"));
            assert!(
                above.versions.contains(&version),
                "{op_type}-{version} is no specification version"
            );
            assert!(
                !ONNX_SCHEMA_TABLE
                    .iter()
                    .any(|entry| entry.op_type == op_type && entry.since == version),
                "{op_type}-{version} is an entry of its own"
            );
            assert!(
                !ONNX_VERSION_ALIASES.contains(&(op_type, version)),
                "{op_type}-{version} is a later-version alias too"
            );
        }
    }

    /// **Flatten and the opset 11 Split are compile-only entries** (ADR-0045 amendment of 2026-11-30): the compile table resolves them, no head
    /// profile holds them, and a head names Reshape-5 and Split-13 in their place.
    ///
    /// **Mutation.** Take a row out of `head_equivalent`, or give an entry a head profile: an assertion below fails.
    #[test]
    fn flatten_and_the_opset_11_split_are_compile_only() {
        for (op_type, imports, since, named) in [
            ("Flatten", [11, 12, 13, 17, 21], 11, ("Reshape", 5)),
            ("Split", [11, 12, 11, 12, 11], 11, ("Split", 13)),
        ] {
            for import in imports {
                let entry = resolve(ONNX_COMPILE_PROFILE_FOLD, 10, "", Some(import), op_type)
                    .unwrap_or_else(|refusal| panic!("{op_type} at opset {import}: {refusal:?}"));
                assert_eq!(entry.since, since, "{op_type} at opset {import}");
                assert_eq!(entry.profile, ONNX_COMPILE_PROFILE_FOLD);
                let head = head_equivalent(entry).expect("a head entry");
                assert_eq!((head.op_type, head.since), named);
                assert!(head.profile <= ONNX_PROFILE, "a head profile holds it");
            }
        }
        // the later Splits are their own entries, and a Flatten below 11 has no row
        for (import, since) in [(13, 13), (17, 13), (18, 18)] {
            assert_eq!(
                resolve(ONNX_COMPILE_PROFILE_FOLD, 10, "", Some(import), "Split")
                    .map(|entry| entry.since),
                Ok(since)
            );
        }
        assert_eq!(
            resolve(ONNX_COMPILE_PROFILE_FOLD, 10, "", Some(10), "Flatten"),
            Err(OnnxResolveRefusal::UnregisteredVersion {
                since: 9,
                import: 10
            })
        );
        // no head profile resolves them
        assert_eq!(
            resolve(ONNX_PROFILE, 10, "", Some(11), "Flatten"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
        assert_eq!(
            resolve(ONNX_PROFILE, 10, "", Some(11), "Split"),
            Err(OnnxResolveRefusal::UnregisteredVersion {
                since: 11,
                import: 11
            })
        );
    }

    /// **ReduceMax resolves at the opsets 11 to 17 and is refused from 18** (the 18 text takes `axes` as an input), and ArgMax resolves at every import
    /// from 11 (its 13 text is the last). The CTC pick is appended to a recognizer only at 11 to 13 (`tenta_tensor_processors::pick_graph::PICK_OPSETS`).
    ///
    /// **Mutation.** Take 18 out of ReduceMax's `versions`: the opset-18 import resolves to the 13 text and the first assertion fails.
    #[test]
    fn reducemax_is_refused_from_opset_18_and_resolves_before_it() {
        for import in 11..=17 {
            assert!(
                resolve(ONNX_PROFILE, 10, "", Some(import), "ReduceMax").is_ok(),
                "ReduceMax at opset {import}"
            );
        }
        for import in [18, 19, 22] {
            assert_eq!(
                resolve(ONNX_PROFILE, 10, "", Some(import), "ReduceMax"),
                Err(OnnxResolveRefusal::UnregisteredVersion { since: 18, import }),
                "ReduceMax at opset {import}"
            );
        }
        for import in [11, 12, 13, 18, 22] {
            assert_eq!(
                resolve(ONNX_PROFILE, 10, "", Some(import), "ArgMax").map(|entry| entry.since),
                Ok(11),
                "ArgMax at opset {import}"
            );
        }
    }

    /// **An alias attribute row names an attribute its operator's entry does not name**: a row for an attribute the entry names is never read
    /// (the attribute is found in the entry first), which is how the `select_last_index` row of ArgMax was dead.
    ///
    /// **Mutation.** Put back `("ArgMax", "select_last_index", 12, 0)`: this fails.
    #[test]
    fn no_alias_attribute_row_names_an_attribute_its_entry_has() {
        for (op_type, attribute, _, _) in ONNX_ALIAS_ATTRIBUTES {
            assert!(
                entries_in(ONNX_PROFILE, op_type)
                    .all(|entry| entry.attribute_index(attribute).is_none()),
                "{op_type}.{attribute}"
            );
        }
    }

    #[test]
    fn resolution_follows_the_contract_order() {
        assert_eq!(
            resolve(1, 2, "", None, "Relu"),
            Err(OnnxResolveRefusal::MissingImport { ir: 2 })
        );
        assert_eq!(
            resolve(1, 6, "com.microsoft", Some(1), "Relu"),
            Err(OnnxResolveRefusal::UnregisteredDomain)
        );
        assert_eq!(
            resolve(1, 6, "", None, "Relu"),
            Err(OnnxResolveRefusal::UnregisteredDomain)
        );
        assert_eq!(
            resolve(1, 10, "", Some(23), "Foo"),
            Err(OnnxResolveRefusal::ImportOutOfRange { import: 23 })
        );
        assert_eq!(
            resolve(1, 6, "", Some(11), "Foo"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
        assert_eq!(
            resolve(1, 6, "", Some(9), "Resize"),
            Err(OnnxResolveRefusal::NoVersionAtImport { import: 9 })
        );
        assert_eq!(
            resolve(1, 6, "", Some(10), "Conv"),
            Err(OnnxResolveRefusal::UnregisteredVersion {
                since: 1,
                import: 10
            })
        );
        assert_eq!(
            resolve(1, 6, "", Some(22), "Add").map(|entry| entry.since),
            Ok(7),
            "Add-14 is a version alias of Add-7"
        );
        assert_eq!(
            resolve(1, 6, "", Some(22), "Identity"),
            Err(OnnxResolveRefusal::UnregisteredVersion {
                since: 21,
                import: 22
            })
        );
        assert_eq!(
            resolve(1, 6, "", Some(11), "Conv").map(|entry| entry.since),
            Ok(11)
        );
    }

    #[test]
    fn an_empty_name_is_an_absent_optional_operand() {
        let conv = entry("Conv");
        assert_eq!(check_operands(conv.inputs, &["x", "w", ""]), Ok(()));
        assert_eq!(
            check_operands(conv.inputs, &["x", "w", "", "z"]),
            Err(OnnxOperandRefusal::TooMany {
                positions: 4,
                non_empty: 3,
                max: 3
            })
        );
        assert_eq!(
            check_operands(conv.inputs, &["x"]),
            Err(OnnxOperandRefusal::MissingRequired {
                positions: 1,
                non_empty: 1,
                position: 1
            })
        );
        assert_eq!(check_operands(entry("MaxPool").outputs, &["y", ""]), Ok(()));
        // An empty name at a required position is a refusal, not an absent operand (review x05).
        assert_eq!(
            check_operands(entry("Reshape").inputs, &["x", ""]),
            Err(OnnxOperandRefusal::MissingRequired {
                positions: 2,
                non_empty: 1,
                position: 1
            })
        );
    }

    #[test]
    fn a_missing_required_attribute_is_refused_and_defaults_are_filled() {
        let pool = entry("MaxPool");
        assert_eq!(normalize(pool, Vec::new()), Err(3));
        let resize = normalize(entry("Resize"), Vec::new()).unwrap();
        assert_eq!(
            admit(entry("Resize"), &resize, &[], &["y"]),
            Err(OnnxAdmitRefusal::NotAdmitted {
                attribute: "coordinate_transformation_mode"
            })
        );
    }

    #[test]
    fn value_rules_come_before_the_subset() {
        let pool = entry("MaxPool");
        let record = normalize(
            pool,
            vec![
                (1, OnnxAttributeInput::Int(2)),
                (3, OnnxAttributeInput::Ints(vec![2, 2])),
            ],
        )
        .unwrap();
        assert_eq!(
            admit(pool, &record, &[], &["y"]),
            Err(OnnxAdmitRefusal::Value {
                attribute: "ceil_mode"
            })
        );
        let record = normalize(
            pool,
            vec![
                (1, OnnxAttributeInput::Int(1)),
                (3, OnnxAttributeInput::Ints(vec![2, 2])),
            ],
        )
        .unwrap();
        assert_eq!(
            admit(pool, &record, &[], &["y"]),
            Err(OnnxAdmitRefusal::NotAdmitted {
                attribute: "ceil_mode"
            })
        );
    }

    #[test]
    fn transpose_permutations_are_value_rules() {
        let transpose = entry("Transpose");
        for perm in [vec![0, 0, 1, 2], vec![0, 1, 2, 5]] {
            let record = normalize(transpose, vec![(0, OnnxAttributeInput::Ints(perm))]).unwrap();
            assert_eq!(
                admit(transpose, &record, &[], &["y"]),
                Err(OnnxAdmitRefusal::Value { attribute: "perm" })
            );
        }
    }

    #[test]
    fn a_named_sizes_input_is_not_admitted_and_an_empty_one_is_absent() {
        let resize = entry("Resize");
        let record = normalize(
            resize,
            vec![
                (0, OnnxAttributeInput::Text(b"asymmetric")),
                (5, OnnxAttributeInput::Text(b"floor")),
            ],
        )
        .unwrap();
        assert_eq!(
            admit(resize, &record, &["x", "roi", "scales", "sz"], &["y"]),
            Err(OnnxAdmitRefusal::InputNotAdmitted { input: "sizes" })
        );
        assert_eq!(
            admit(resize, &record, &["x", "roi", "scales", ""], &["y"]),
            Ok(())
        );
        assert_eq!(
            admit(resize, &record, &["x", "roi", "scales"], &["y"]),
            Ok(())
        );
    }

    #[test]
    fn the_declared_window_rule_never_panics() {
        let conv = entry("Conv");
        let x: &[u64] = &[1, 4, 8, 8];
        let w: &[u64] = &[4, 4, 3, 3];
        let zero_stride = normalize(
            conv,
            vec![
                (3, OnnxAttributeInput::Ints(vec![3, 3])),
                (5, OnnxAttributeInput::Ints(vec![0, 0])),
            ],
        )
        .unwrap();
        assert_eq!(
            declared_output_shape(conv, &zero_stride, &[x, w], None),
            None
        );
        let huge_pads = normalize(
            conv,
            vec![
                (3, OnnxAttributeInput::Ints(vec![3, 3])),
                (4, OnnxAttributeInput::Ints(vec![i64::MAX, 0, i64::MAX, 0])),
            ],
        )
        .unwrap();
        let wide: &[u64] = &[1, 4, u64::MAX, 8];
        assert_eq!(
            declared_output_shape(conv, &huge_pads, &[wide, w], None),
            None
        );
        let window = normalize(conv, vec![(3, OnnxAttributeInput::Ints(vec![9, 9]))]).unwrap();
        assert_eq!(declared_output_shape(conv, &window, &[x, w], None), None);
    }
}

#[cfg(test)]
mod version_two_tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// **Version 1 stays byte-identical**: its table digest is the frozen `afa11847...` the S2 profile and every
    /// backend carry, and its table is still the ten original entries.
    /// **Mutation caught:** a version 2 entry leaking into version 1's table, text or canonical form.
    #[test]
    fn version_one_is_unchanged() {
        assert_eq!(
            hex(&schema_table_digest(1)),
            "afa11847330fe7f87f9263ab3c3e288fc8a0286196f54df9c8913510db922f92"
        );
        assert_eq!(table_names(1), 10);
        assert_eq!(table_names(1), 10);
        assert!(schema_table(1).iter().all(|entry| {
            !matches!(
                entry.operator,
                OnnxOperator::Concat | OnnxOperator::Mul | OnnxOperator::Slice
            )
        }));
        assert_eq!(
            resolve(1, 7, "", Some(13), "Mul"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
    }

    /// **Version 2 is version 1 plus exactly three entries**, with a digest of its own.
    #[test]
    fn version_two_adds_three_entries() {
        let v1: Vec<_> = schema_table(1);
        let v2: Vec<_> = schema_table(2);
        assert_eq!(v2.len(), 13);
        assert!(v1.iter().all(|entry| v2.contains(entry)));
        let added: Vec<&str> = v2
            .iter()
            .filter(|entry| !v1.contains(entry))
            .map(|entry| entry.op_type)
            .collect();
        assert_eq!(added, ["Concat", "Mul", "Slice"]);
        assert_ne!(schema_table_digest(1), schema_table_digest(2));
        assert!(schema_table(9).is_empty());
        assert!(schema_table_text(2).starts_with("onnx-schema-table 2\n"));
    }

    /// **Version 2's `schema_ref` digest is the one `tenta-device` carries** (`onnx_graph_schema_table_digest(2)`).
    #[test]
    fn version_two_has_the_digest_the_device_crate_carries() {
        assert_eq!(
            hex(&schema_table_digest(2)),
            "6be50c93db2b13078ef45a7b8b837f37fe7a3737933c2ffa2a91cb8962cfcd64"
        );
    }

    /// **Version 3 is version 2 plus exactly four entries**, with the digest the device crate carries
    /// (`onnx_graph_schema_table_digest(3)`); the compile table holds every real entry, the fold-only three and the Resize
    /// variant, and is no head profile.
    #[test]
    fn version_three_adds_four_entries() {
        let v2: Vec<_> = schema_table(2);
        let v3: Vec<_> = schema_table(3);
        assert_eq!(v3.len(), 17);
        assert!(v2.iter().all(|entry| v3.contains(entry)));
        let added: Vec<&str> = v3
            .iter()
            .filter(|entry| !v2.contains(entry))
            .map(|entry| entry.op_type)
            .collect();
        assert_eq!(
            added,
            [
                "BatchNormalization",
                "ConvTranspose",
                "GlobalAveragePool",
                "HardSigmoid"
            ]
        );
        assert_eq!(
            hex(&schema_table_digest(3)),
            "c658e4c6e3488c52018ea8ef58b00054eb8eb120a8abb669831fe81864e14c16"
        );
        let compile = schema_table(ONNX_COMPILE_PROFILE_FOLD);
        assert_eq!(compile.len(), 57);
        assert!(
            compile
                .iter()
                .any(|entry| entry.admitted == RESIZE_ADMITTED_SIZES)
        );
        assert!(
            !compile
                .iter()
                .any(|entry| entry.admitted == RESIZE_ADMITTED)
        );
        assert_eq!(
            head_entry(resize_sizes_entry(), 7).admitted,
            RESIZE_ADMITTED
        );
    }

    /// **Version 4 is version 3 plus exactly ten entries**, with the digest the device crate carries
    /// (`onnx_graph_schema_table_digest(4)`).
    #[test]
    fn version_four_adds_ten_entries() {
        let v3: Vec<_> = schema_table(3);
        let v4: Vec<_> = schema_table(4);
        assert_eq!(v4.len(), 27);
        assert!(v3.iter().all(|entry| v4.contains(entry)));
        let added: Vec<&str> = v4
            .iter()
            .filter(|entry| !v3.contains(entry))
            .map(|entry| entry.op_type)
            .collect();
        assert_eq!(
            added,
            [
                "AveragePool",
                "Div",
                "MatMul",
                "Pow",
                "ReduceMean",
                "Softmax",
                "Sqrt",
                "Squeeze",
                "Sub",
                "Unsqueeze"
            ]
        );
        assert_eq!(
            hex(&schema_table_digest(4)),
            "385e0990379724daa11cc63a6a2f6749f4090e3e484be97d7c86b4a9b740d07b"
        );
        // the compile table holds every real entry beside the two fold-only ones
        assert_eq!(schema_table(ONNX_COMPILE_PROFILE_FOLD).len(), 57);
    }

    /// **Version 5 is version 4 plus exactly three entries**, with the digest the device crate carries
    /// (`onnx_graph_schema_table_digest(5)`).
    #[test]
    fn version_five_adds_three_entries() {
        let v4: Vec<_> = schema_table(4);
        let v5: Vec<_> = schema_table(5);
        assert_eq!(v5.len(), 30);
        assert!(v4.iter().all(|entry| v5.contains(entry)));
        let added: Vec<(&str, u64)> = v5
            .iter()
            .filter(|entry| !v4.contains(entry))
            .map(|entry| (entry.op_type, entry.since))
            .collect();
        assert_eq!(added, [("Softmax", 13), ("Split", 13), ("Split", 18)]);
        assert_eq!(
            hex(&schema_table_digest(5)),
            "eaa517db9844ab7faab4f5f620ef5baf99631e441f356cb945a1d9b58c0391cc"
        );
        // Softmax-11 and Softmax-13 are two entries of one operator; the load picks by the import
        assert_eq!(
            resolve(5, 7, "", Some(12), "Softmax").map(|entry| entry.since),
            Ok(11)
        );
        assert_eq!(
            resolve(5, 7, "", Some(17), "Softmax").map(|entry| entry.since),
            Ok(13)
        );
        assert_eq!(
            resolve(5, 7, "", Some(19), "Split").map(|entry| entry.since),
            Ok(18)
        );
        assert_eq!(
            resolve(4, 7, "", Some(17), "Split"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
    }

    /// **Version 7 is version 6 plus ten entries** (ArgMax-11, ConstantOfShape-9, Expand-13, Gather-11, Gemm-13, LayerNormalization-17, Pad-19, ReduceMax-11, ReduceSum-13, Tile-13), with the digest the device crate carries
    /// (`onnx_graph_schema_table_digest(7)`); the compile table holds them and Squeeze-13 and Unsqueeze-13 beside.
    #[test]
    fn version_seven_adds_ten_entries() {
        let v6: Vec<_> = schema_table(6);
        let v7: Vec<_> = schema_table(7);
        assert_eq!(v7.len(), 52);
        assert!(v6.iter().all(|e| v7.contains(e)));
        let added: Vec<(&str, u64)> = v7
            .iter()
            .filter(|e| !v6.contains(e))
            .map(|e| (e.op_type, e.since))
            .collect();
        assert_eq!(
            added,
            [
                ("ArgMax", 11),
                ("ConstantOfShape", 9),
                ("Expand", 13),
                ("Gather", 11),
                ("Gemm", 13),
                ("LayerNormalization", 17),
                ("Pad", 19),
                ("ReduceMax", 11),
                ("ReduceSum", 13),
                ("Tile", 13)
            ]
        );
        assert_eq!(
            hex(&schema_table_digest(7)),
            "950c671dee320e7f0dff5c8e1cad148e5a9762a61789cb3d54162f98fd526754"
        );
        assert_eq!(
            hex(&schema_table_digest(6)),
            "a6f861d332f2da8ddc2edf56d32108a66d92868b07ba7998c2298f48a43c96fe"
        );
        assert_eq!(schema_table(ONNX_COMPILE_PROFILE_FOLD).len(), 57);
        // Pad-19 is what an export at opset 19 resolves to; opsets 11 to 18 reach it as its earlier-version aliases
        assert_eq!(resolve(7, 9, "", Some(19), "Pad").map(|e| e.since), Ok(19));
        assert_eq!(
            resolve(6, 9, "", Some(19), "Pad"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
    }

    /// **Version 6 is version 5 with the wider Conv-11 and twelve more entries**, with the digest the device crate carries
    /// (`onnx_graph_schema_table_digest(6)`); versions 1 to 5 keep the narrow Conv-11, byte for byte.
    #[test]
    fn version_six_widens_conv_and_adds_twelve() {
        let v5: Vec<_> = schema_table(5);
        let v6: Vec<_> = schema_table(6);
        assert_eq!(v6.len(), 42);
        let conv = |table: &[&OnnxSchemaEntry]| {
            table
                .iter()
                .find(|e| e.op_type == "Conv")
                .map(|e| e.admitted)
        };
        assert_eq!(conv(&v5), Some("conv-11-s1-v1"));
        assert_eq!(conv(&v6), Some("conv-11-s2-v1"));
        // everything else of version 5 is in version 6
        assert!(
            v5.iter()
                .filter(|e| e.op_type != "Conv")
                .all(|e| v6.contains(e))
        );
        let mut added: Vec<&str> = v6
            .iter()
            .filter(|e| e.op_type != "Conv" && !v5.contains(e))
            .map(|e| e.op_type)
            .collect();
        added.sort_unstable();
        assert_eq!(
            added,
            [
                "Cast",
                "Clip",
                "Cos",
                "Equal",
                "Erf",
                "Exp",
                "PRelu",
                "Reciprocal",
                "Sin",
                "Softplus",
                "Tanh",
                "Where"
            ]
        );
        assert_eq!(
            hex(&schema_table_digest(6)),
            "a6f861d332f2da8ddc2edf56d32108a66d92868b07ba7998c2298f48a43c96fe"
        );
        // the version 1 digest and the version 5 digest did not move
        assert_eq!(
            hex(&schema_table_digest(5)),
            "eaa517db9844ab7faab4f5f620ef5baf99631e441f356cb945a1d9b58c0391cc"
        );
        // Cast-19, Equal-19 and Clip-13 are what an export at opset 19 resolves to
        assert_eq!(resolve(6, 9, "", Some(19), "Cast").map(|e| e.since), Ok(19));
        assert_eq!(
            resolve(5, 9, "", Some(19), "Cast"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
        assert!(is_conv_s2(conv_s2_entry()) && !is_conv_s2(conv_s1_entry()));
    }

    /// **Version 8 is version 7 with Resize-11 under its wider admitted subset** (ADR-0045 amendment of 2026-12-01, the
    /// linear Resize): the same 52 entries, one of them `resize-11-s2-v1`, with the digest the device crate carries
    /// (`onnx_graph_schema_table_digest(8)`); versions 1 to 7 keep `resize-11-s1-v1`. A head names the narrow entry
    /// below version 8 and the wider one from it, whichever wider entry admitted the node.
    #[test]
    fn version_eight_widens_resize() {
        let v7: Vec<_> = schema_table(7);
        let v8: Vec<_> = schema_table(ONNX_PROFILE);
        assert_eq!(ONNX_PROFILE, 8);
        assert_eq!(v8.len(), 52);
        let changed: Vec<(&str, &str, &str)> = v7
            .iter()
            .zip(&v8)
            .filter(|(before, after)| before != after)
            .map(|(before, after)| (before.op_type, before.admitted, after.admitted))
            .collect();
        assert_eq!(changed, [("Resize", "resize-11-s1-v1", "resize-11-s2-v1")]);
        assert_eq!(
            hex(&schema_table_digest(ONNX_PROFILE)),
            "5a805ce3ce283381621d03bef05ec31059d3cb1d5d098ca8521ee6dcaf69b062"
        );
        assert!(is_resize_wide(resize_s2_entry()) && is_resize_wide(resize_sizes_entry()));
        assert!(!is_resize_wide(resize_s1_entry()));
        assert_eq!(resize_s2_entry().profile, RESIZE_WIDENED_PROFILE);
        for wide in [resize_s2_entry(), resize_sizes_entry()] {
            assert_eq!(head_entry(wide, 7).admitted, "resize-11-s1-v1");
            assert_eq!(head_entry(wide, 8).admitted, "resize-11-s2-v1");
        }
        assert_eq!(head_entry(conv_s2_entry(), 8), conv_s2_entry());
        let compile = schema_table(ONNX_COMPILE_PROFILE_FOLD);
        assert_eq!(compile.len(), 57);
        assert!(compile.iter().any(|e| e.admitted == "resize-11-s9-v2"));
        assert!(!compile.iter().any(|e| e.admitted == "resize-11-s2-v1"));
    }

    /// **The canonical texts of the three entries** (the frozen goldens of version 2: a change here is a change of the
    /// profile and needs the same decision as one).
    #[test]
    fn the_added_entries_have_their_canonical_text() {
        assert_eq!(
            added_in(2).next().unwrap().canonical_text(),
            "onnx-schema 1\nentry ai.onnx Concat 11\nversions 1,4,11,13\ninput inputs variadic T\n\
             output concat_result required T\ntype T bool,complex128,complex64,double,float,float16,int16,int32,int64,\
             int8,string,uint16,uint32,uint64,uint8\nattribute axis int required\nadmitted concat-11-s7-v1\n\
             inference concat-11-v1\n"
        );
        assert_eq!(
            added_in(2).nth(1).unwrap().canonical_text(),
            "onnx-schema 1\nentry ai.onnx Mul 7\nversions 1,6,7,13,14\ninput A required T\ninput B required T\n\
             output C required T\ntype T double,float,float16,int32,int64,uint32,uint64\nadmitted mul-7-s7-v1\n\
             inference mul-7-v1\n"
        );
        assert_eq!(
            added_in(2).nth(2).unwrap().canonical_text(),
            "onnx-schema 1\nentry ai.onnx Slice 11\nversions 1,10,11,13\ninput data required T\n\
             input starts required Tind\ninput ends required Tind\ninput axes optional Tind\n\
             input steps optional Tind\noutput output required T\ntype T bool,complex128,complex64,double,float,\
             float16,int16,int32,int64,int8,string,uint16,uint32,uint64,uint8\ntype Tind int32,int64\n\
             admitted slice-11-s7-v1\ninference slice-11-v1\n"
        );
    }

    /// **The three resolve in version 2 and only there**, at the opsets the table pins.
    #[test]
    fn the_added_entries_resolve_in_version_two_only() {
        for (name, import, since) in [
            ("Concat", 11, 11),
            ("Concat", 12, 11),
            ("Mul", 12, 7),
            ("Slice", 11, 11),
        ] {
            let entry = resolve(2, 7, "", Some(import), name).unwrap();
            assert_eq!(entry.since, since, "{name}@{import}");
            assert_eq!(
                resolve(1, 7, "", Some(import), name),
                Err(OnnxResolveRefusal::UnregisteredOperator)
            );
        }
        // an import whose selected specification version is neither an entry nor an alias is refused
        assert_eq!(
            resolve(2, 7, "", Some(13), "Concat").map(|entry| entry.since),
            Ok(11),
            "Concat-13 is a version alias of Concat-11"
        );
        assert_eq!(
            resolve(2, 7, "", Some(13), "Softmax"),
            Err(OnnxResolveRefusal::UnregisteredOperator)
        );
        assert_eq!(
            resolve(2, 7, "", Some(10), "Slice"),
            Err(OnnxResolveRefusal::UnregisteredVersion {
                since: 10,
                import: 10
            })
        );
        // version 2 still resolves version 1's entries as version 1 does
        assert_eq!(
            resolve(2, 7, "", Some(11), "Conv").unwrap(),
            resolve(1, 7, "", Some(11), "Conv").unwrap()
        );
    }

    /// **A variadic last operand takes any number of inputs**, a fixed list still refuses an extra one.
    #[test]
    fn concat_takes_any_number_of_inputs() {
        let concat = added_in(2).next().unwrap();
        assert!(check_operands(concat.inputs, &["a"]).is_ok());
        assert!(check_operands(concat.inputs, &["a", "b", "c", "d"]).is_ok());
        assert!(matches!(
            check_operands(concat.inputs, &[""]),
            Err(OnnxOperandRefusal::MissingRequired { .. })
        ));
        assert!(matches!(
            check_operands(ONNX_SCHEMA_TABLE[0].inputs, &["a", "b", "c"]),
            Err(OnnxOperandRefusal::TooMany { .. })
        ));
        let slice = added_in(2).nth(2).unwrap();
        assert!(check_operands(slice.inputs, &["x", "s", "e"]).is_ok());
        assert!(check_operands(slice.inputs, &["x", "s", "e", "", "t"]).is_ok());
        assert!(check_operands(slice.inputs, &["x", "s"]).is_err());
    }

    /// **The declared output shapes of the three**: Mul broadcasts as Add; Concat sums its axis (a negative axis counts
    /// from the end) and refuses unequal other extents; Slice applies the specification clamps.
    #[test]
    fn the_added_entries_declare_their_output_shapes() {
        let record_of = |entry: &OnnxSchemaEntry, present: Vec<(usize, OnnxAttributeInput<'_>)>| {
            normalize(entry, present).unwrap()
        };
        let mul = added_in(2).nth(1).unwrap();
        let record = record_of(mul, vec![]);
        assert_eq!(
            declared_output_shape(mul, &record, &[&[2, 3, 1], &[3, 4]], None),
            Some(vec![2, 3, 4])
        );
        assert_eq!(
            declared_output_shape(mul, &record, &[&[2, 3], &[4]], None),
            None
        );
        let concat = added_in(2).next().unwrap();
        let record = record_of(concat, vec![(0, OnnxAttributeInput::Int(-2))]);
        assert_eq!(
            declared_output_shape(concat, &record, &[&[2, 3, 4], &[2, 5, 4], &[2, 1, 4]], None),
            Some(vec![2, 9, 4])
        );
        assert_eq!(
            declared_output_shape(concat, &record, &[&[2, 3, 4], &[2, 5, 3]], None),
            None
        );
        let outside = record_of(concat, vec![(0, OnnxAttributeInput::Int(3))]);
        assert_eq!(
            declared_output_shape(concat, &outside, &[&[2, 3, 4]], None),
            None
        );
        let slice = added_in(2).nth(2).unwrap();
        let record = record_of(slice, vec![]);
        let selection = OnnxRuleConstant::Selection {
            starts: &[1, -1],
            ends: &[i64::MAX, i64::MIN],
            axes: &[0, -1],
            steps: &[2, -3],
        };
        assert_eq!(
            declared_output_shape(slice, &record, &[&[7, 10]], Some(selection)),
            Some(vec![3, 4])
        );
        assert_eq!(slice_extent(10, 8, 2, 1), 0);
        assert_eq!(slice_extent(10, -3, i64::MAX, 1), 3);
        assert_eq!(slice_extent(10, 9, i64::MIN, -1), 10);
        assert_eq!(slice_extent(0, 0, 5, 1), 0);
    }
}
