// =============================================================================
// File: onnx/scan.rs
// Description: An allocation-free pre-scan of an ONNX ModelProto: the wire fields `read_model`
//              may charge, walking only the fields the reader itself reads as messages, and the
//              values and bytes B1–B3 may materialize from it (TF-P02-080 S4d).
// Example: let scan = scan_onnx_wire(&bytes, ProtoLimits::default().depth);
// =============================================================================

//! **What it counts** (S4d construction review, round 3). The reader charges one wire field for
//! every tag it reads, in every message it reads, and it reads as a message exactly the fields its
//! schema names as messages: a graph's nodes, a node's attributes, an attribute's tensors and
//! graphs, a tensor's `segment` and entries, and so on (the table in [`Message::child`] is the
//! reader's, function by function). Everything else — names, doc strings, `raw_data`,
//! `string_data`, packed numbers, unknown and pending fields — is one field and nothing more,
//! however its bytes happen to parse. The scan walks the same fields, so it never counts fewer
//! fields than the reader, and a constant whose payload bytes read as protobuf no longer inflates
//! the count.
//!
//! **What may be materialized.** Beside the fields it counts, inside every tensor and attribute it
//! walks: the attribute `ints` values, the tensor varint values (`int32_data`, `int64_data`,
//! `uint64_data`), the tensor fixed-width bytes (`float_data`, `double_data`) and the `raw_data`
//! bytes. A host derives its materialization allowance from these (model-runtime
//! `onnx_materialization_bound`).
//!
//! It is a funding estimate, not authority: the reader is held to `fields` as its limit, and every
//! materialization is admitted against the derived allowance before it is allocated.

use crate::protobuf::read_varint;

/// What [`scan_onnx_wire`] found in one document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OnnxWireScan {
    /// Wire fields, as `read_model` charges them: every tag of every message it reads.
    pub fields: u64,
    /// Values of every attribute's `ints` (packed or not).
    pub attribute_ints: u64,
    /// Values of every tensor's `int32_data`, `int64_data` and `uint64_data` (packed or not).
    pub tensor_varints: u64,
    /// Bytes of every tensor's `float_data` and `double_data`.
    pub tensor_fixed_bytes: u64,
    /// Bytes of every tensor's `raw_data`.
    pub raw_bytes: u64,
}

impl OnnxWireScan {
    fn add(&mut self, other: &Self) {
        self.fields = self.fields.saturating_add(other.fields);
        self.attribute_ints = self.attribute_ints.saturating_add(other.attribute_ints);
        self.tensor_varints = self.tensor_varints.saturating_add(other.tensor_varints);
        self.tensor_fixed_bytes = self
            .tensor_fixed_bytes
            .saturating_add(other.tensor_fixed_bytes);
        self.raw_bytes = self.raw_bytes.saturating_add(other.raw_bytes);
    }
}

/// **Scans `bytes` as a ModelProto without allocating**, to `depth` levels (never above 64), as
/// [`crate::onnx::read_model`] reads it: see the module documentation. A message that does not
/// read completely still counts the fields before its fault, so a malformed document is never
/// counted below what the reader charges before it refuses.
#[must_use]
pub fn scan_onnx_wire(bytes: &[u8], depth: u32) -> OnnxWireScan {
    let mut scan = OnnxWireScan::default();
    let mut position = 0;
    let _ = walk(
        bytes,
        &mut position,
        Message::Model,
        0,
        depth.min(64),
        None,
        &mut scan,
    );
    scan
}

/// The ONNX messages the reader reads, by what it reads them as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Message {
    Model,
    Graph,
    Node,
    Attribute,
    Tensor,
    Sparse,
    ValueInfo,
    Type,
    /// A `TypeProto` oneof body, by the field number that selected it.
    TypeBody(u32),
    Shape,
    Annotation,
    Opset,
    Function,
    /// A message the reader reads without reading any field of it as a message: a dimension, a
    /// string entry, a tensor segment, a node device configuration, a group's children.
    Flat,
}

/// How a field of a message is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Child {
    Message(Message),
    AttributeInts,
    TensorVarints,
    TensorFixed,
    Raw,
    /// One field: a scalar, a string or bytes, packed dimensions, a pending or unknown field.
    Leaf,
}

impl Message {
    /// The reader's reading of field `number` (`model-formats/src/onnx.rs`: `read_model`,
    /// `read_graph`, `read_node`, `read_attribute`, `read_tensor_at_depth`, `read_sparse`,
    /// `read_value`, `read_type_document`, `read_type_body`, `read_type_shape`, `read_opset`,
    /// `read_function`, `metadata`/`entry`, the graph's annotations).
    const fn child(self, number: u32) -> Child {
        use Child::{AttributeInts, Leaf, Raw, TensorFixed, TensorVarints};
        use Message as M;
        let message = match (self, number) {
            (M::Model, 7) | (M::Attribute, 6 | 11) => M::Graph,
            (M::Model, 8) | (M::Function, 9) => M::Opset,
            (M::Model | M::Function, 14) | (M::Graph, 16) | (M::Node, 9) | (M::ValueInfo, 4) => {
                M::Flat
            }
            (M::Model, 25) => M::Function,
            (M::Graph, 1) | (M::Function, 7) => M::Node,
            (M::Graph, 5) | (M::Attribute, 5 | 10) | (M::Sparse, 1 | 2) => M::Tensor,
            (M::Graph, 11..=13) | (M::Function, 12) => M::ValueInfo,
            (M::Graph, 14) => M::Annotation,
            (M::Graph, 15) | (M::Attribute, 22 | 23) => M::Sparse,
            (M::Node, 5) | (M::Function, 11) => M::Attribute,
            (M::Node, 10) | (M::Tensor, 3 | 13 | 16) | (M::Annotation, 2) => M::Flat,
            (M::Attribute, 14 | 15) | (M::ValueInfo, 2) => M::Type,
            (M::Attribute, 8) => return AttributeInts,
            (M::Tensor, 5 | 7 | 11) => return TensorVarints,
            (M::Tensor, 4 | 10) => return TensorFixed,
            (M::Tensor, 9) => return Raw,
            (M::Type, 1 | 4 | 5 | 7 | 8 | 9) => M::TypeBody(number),
            (M::TypeBody(1 | 8), 2) => M::Shape,
            (M::TypeBody(4 | 9), 1) | (M::TypeBody(5), 2) => M::Type,
            (M::Shape, 1) => M::Flat,
            _ => return Leaf,
        };
        Child::Message(message)
    }
}

/// Unsigned varints terminated in `bytes`: what a packed list holds, counted without decoding.
fn packed_varints(bytes: &[u8]) -> u64 {
    bytes.iter().filter(|byte| **byte & 0x80 == 0).count() as u64
}

/// The fields of `message` from `position` to the end of `bytes` (or to the end tag `end`), added
/// to `scan` as they are read: `Err` at a fault, with every field before it already counted.
fn walk(
    bytes: &[u8],
    position: &mut usize,
    message: Message,
    depth: u32,
    limit: u32,
    end: Option<u32>,
    scan: &mut OnnxWireScan,
) -> Result<(), ()> {
    if depth >= limit {
        return Err(());
    }
    while *position < bytes.len() {
        let tag = read_varint(bytes, position).map_err(|_| ())?;
        let number = tag >> 3;
        if number == 0 || number > 536_870_911 {
            return Err(());
        }
        let number = u32::try_from(number).map_err(|_| ())?;
        scan.fields = scan.fields.saturating_add(1);
        let child = message.child(number);
        let skip = |position: &mut usize, length: u64| -> Result<&[u8], ()> {
            let start = *position;
            let stop = start
                .checked_add(usize::try_from(length).map_err(|_| ())?)
                .filter(|stop| *stop <= bytes.len())
                .ok_or(())?;
            *position = stop;
            Ok(&bytes[start..stop])
        };
        match tag & 7 {
            0 => {
                read_varint(bytes, position).map_err(|_| ())?;
                match child {
                    Child::AttributeInts => {
                        scan.attribute_ints = scan.attribute_ints.saturating_add(1);
                    }
                    Child::TensorVarints => {
                        scan.tensor_varints = scan.tensor_varints.saturating_add(1);
                    }
                    _ => {}
                }
            }
            1 => {
                skip(position, 8)?;
                if child == Child::TensorFixed {
                    scan.tensor_fixed_bytes = scan.tensor_fixed_bytes.saturating_add(8);
                }
            }
            2 => {
                let length = read_varint(bytes, position).map_err(|_| ())?;
                let value = skip(position, length)?;
                match child {
                    Child::Message(nested) => {
                        // A nested message that does not read completely keeps what it counted:
                        // the reader charges those fields before it refuses.
                        let mut inner = 0;
                        let mut nested_scan = OnnxWireScan::default();
                        let _ = walk(
                            value,
                            &mut inner,
                            nested,
                            depth + 1,
                            limit,
                            None,
                            &mut nested_scan,
                        );
                        scan.add(&nested_scan);
                    }
                    Child::AttributeInts => {
                        scan.attribute_ints =
                            scan.attribute_ints.saturating_add(packed_varints(value));
                    }
                    Child::TensorVarints => {
                        scan.tensor_varints =
                            scan.tensor_varints.saturating_add(packed_varints(value));
                    }
                    Child::TensorFixed => {
                        scan.tensor_fixed_bytes =
                            scan.tensor_fixed_bytes.saturating_add(value.len() as u64);
                    }
                    Child::Raw => {
                        scan.raw_bytes = scan.raw_bytes.saturating_add(value.len() as u64);
                    }
                    Child::Leaf => {}
                }
            }
            // A group's children are read by the wire reader itself, one level down, and no ONNX
            // reader reads any of them as a message.
            3 => walk(
                bytes,
                position,
                Message::Flat,
                depth + 1,
                limit,
                Some(number),
                scan,
            )?,
            4 => return if end == Some(number) { Ok(()) } else { Err(()) },
            5 => {
                skip(position, 4)?;
                if child == Child::TensorFixed {
                    scan.tensor_fixed_bytes = scan.tensor_fixed_bytes.saturating_add(4);
                }
            }
            _ => return Err(()),
        }
    }
    if end.is_some() { Err(()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::{OnnxWireScan, scan_onnx_wire};
    use crate::onnx::{
        ModelBudget, OnnxBudget, OnnxGraphLimits, OnnxLimits, ProtoLimits, read_model,
    };

    fn varint(mut value: u64, out: &mut Vec<u8>) {
        while value >= 0x80 {
            out.push((value as u8) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }
    fn int(number: u32, value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        varint(u64::from(number) << 3, &mut out);
        varint(value, &mut out);
        out
    }
    fn bytes(number: u32, value: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint((u64::from(number) << 3) | 2, &mut out);
        varint(value.len() as u64, &mut out);
        out.extend_from_slice(value);
        out
    }
    fn cat(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.concat()
    }
    /// A `float[1]` value info named `name`.
    fn value(name: &[u8]) -> Vec<u8> {
        let dim = bytes(1, &int(1, 1));
        let tensor = cat(&[int(1, 1), bytes(2, &dim)]);
        cat(&[bytes(1, name), bytes(2, &bytes(1, &tensor))])
    }
    /// A model of `nodes` (each a NodeProto body) over input `x` and output `y`, with extra graph
    /// fields `extra`.
    fn model(nodes: &[Vec<u8>], input: &[u8], output: &[u8], extra: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        for node in nodes {
            graph.extend(bytes(1, node));
        }
        graph.extend(bytes(2, b"g"));
        for field in extra {
            graph.extend_from_slice(field);
        }
        graph.extend(bytes(11, &value(input)));
        graph.extend(bytes(12, &value(output)));
        cat(&[
            int(1, 8),
            bytes(8, &cat(&[bytes(1, b""), int(2, 13)])),
            bytes(7, &graph),
        ])
    }
    fn reader_fields(document: &[u8]) -> u64 {
        let mut budget = ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).expect("limits"),
            OnnxGraphLimits::default(),
        );
        read_model(document, "model.onnx", &[], &mut budget).expect("the reader admits it");
        budget.tensors.wire.usage.fields
    }
    fn relu(input: &[u8], output: &[u8], name: &[u8]) -> Vec<u8> {
        cat(&[
            bytes(1, input),
            bytes(2, output),
            bytes(3, name),
            bytes(4, b"Relu"),
            bytes(6, name),
        ])
    }

    /// **Payload and string bytes are one field, however they parse** (S4d construction review,
    /// round 3, finding F2). An `int16` and an `fp16` constant whose `raw_data` is `08 00` repeated
    /// — every two bytes a well-formed protobuf field — and a chain of nodes whose names and doc
    /// strings are such bytes too: the scan counts exactly the fields the reader charges, where a
    /// scan of every value that parses counted one field per two payload bytes.
    ///
    /// **Mutation.** Recurse into `raw_data` or into strings: the counts below grow by a field per
    /// two bytes.
    #[test]
    fn payload_and_string_bytes_count_once_however_they_parse() {
        let pairs = [0x08_u8, 0x00].repeat(100_000);
        for dtype in [5_u64, 10] {
            let initializer = cat(&[
                int(1, 100_000),
                int(2, dtype),
                bytes(8, b"w"),
                bytes(9, &pairs),
            ]);
            let document = model(
                &[relu(b"x", b"y", b"n")],
                b"x",
                b"y",
                &[bytes(5, &initializer)],
            );
            let scan = scan_onnx_wire(&document, 32);
            assert_eq!(scan.fields, reader_fields(&document), "dtype {dtype}");
            assert!(scan.fields < 64, "{scan:?}");
            assert_eq!(scan.raw_bytes, 200_000);
        }
        let name = [0x08_u8, 0x00].repeat(20);
        let mut nodes = Vec::new();
        let mut previous = b"x".to_vec();
        for index in 0..1_000 {
            let output = format!("v{index}").into_bytes();
            nodes.push(relu(&previous, &output, &name));
            previous = output;
        }
        let document = model(&nodes, b"x", &previous, &[bytes(10, &name)]);
        let scan = scan_onnx_wire(&document, 32);
        assert_eq!(scan.fields, reader_fields(&document));
        assert!(scan.fields < 6_100, "{scan:?}");
    }

    /// The values a construction may materialize, counted packed and unpacked: an attribute's
    /// `ints`, a tensor's varint and fixed-width lists and its `raw_data`, and nothing outside a
    /// tensor or an attribute.
    #[test]
    fn materializable_values_are_counted_where_the_reader_reads_them() {
        let perm: Vec<u8> = (0..1_000_u32).map(|i| (i % 100) as u8).collect();
        let attribute = cat(&[bytes(1, b"perm"), int(20, 7), bytes(8, &perm), int(8, 3)]);
        let node = cat(&[
            bytes(1, b"x"),
            bytes(2, b"y"),
            bytes(4, b"Transpose"),
            bytes(5, &attribute),
        ]);
        let shape = cat(&[
            int(1, 4),
            int(2, 7),
            bytes(8, b"s"),
            bytes(7, &[1, 2, 0x80, 0x01]),
            int(7, 9),
        ]);
        let floats = cat(&[int(1, 2), int(2, 1), bytes(8, b"f"), bytes(4, &[0; 8])]);
        let document = model(&[node], b"x", b"y", &[bytes(5, &shape), bytes(5, &floats)]);
        let scan = scan_onnx_wire(&document, 32);
        assert_eq!(scan.fields, reader_fields(&document));
        assert_eq!(
            (
                scan.attribute_ints,
                scan.tensor_varints,
                scan.tensor_fixed_bytes,
                scan.raw_bytes
            ),
            (1_001, 4, 8, 0)
        );
    }

    /// A group counts its start, its children and its end tag, as the wire reader charges them;
    /// a malformed message counts the fields before its fault; the depth limit stops the walk.
    #[test]
    fn faults_groups_and_depth_count_what_the_reader_charges() {
        assert_eq!(scan_onnx_wire(&[0x0b, 0x08, 0x01, 0x0c], 32).fields, 3);
        assert_eq!(scan_onnx_wire(&[0x08, 0x01, 0x00], 32).fields, 1);
        assert_eq!(scan_onnx_wire(&[0x0a, 0x09, 0x08], 32).fields, 1);
        assert_eq!(scan_onnx_wire(&[], 32), OnnxWireScan::default());
        // A graph (field 7) holding a node whose body is cut short: the graph, the node, the node's
        // first field and the tag of the truncated one count.
        let graph = bytes(7, &bytes(1, &[0x0a, 0x01, b'x', 0x12, 0x05]));
        assert_eq!(scan_onnx_wire(&graph, 32).fields, 4);
        assert_eq!(
            scan_onnx_wire(&graph, 1).fields,
            1,
            "no level below the limit"
        );
    }
}
