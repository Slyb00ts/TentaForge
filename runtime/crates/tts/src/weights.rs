// =============================================================================
// File: weights.rs
// Description: Reads the weights of a Piper VITS ONNX file: the f32 initializers, and every Conv and ConvTranspose node with the weight it uses, keyed by the node's scope.
// Example: let weights = PiperWeights::from_onnx(&std::fs::read("voice.onnx")?)?;
// =============================================================================

//! **Keyed by the node, not by the tensor.** The exporter folds weight normalisation into
//! initializers that carry anonymous names (`onnx::Conv_8240`); the node that uses one is named
//! after its place in the model (`/flow/flows.0/enc/in_layers.0/Conv`). A convolution is therefore
//! found under its scope (`/flow/flows.0/enc/in_layers.0`). Plain initializers keep their names.
//!
//! The protobuf is read here, bounded: every length is checked against the bytes that remain, and a
//! tensor larger than [`MAX_TENSOR_ELEMENTS`] or a file with more than [`MAX_NODES`] nodes is refused.

use std::collections::BTreeMap;

use crate::{TtsRefusal, refuse};

/// The most elements one tensor may hold.
pub const MAX_TENSOR_ELEMENTS: usize = 64 << 20;
/// The most nodes a graph may have.
pub const MAX_NODES: usize = 64 << 10;

/// One convolution: `[out, in / groups, kernel]` (`[in, out, kernel]` for a transposed one).
#[derive(Clone, Debug, PartialEq)]
pub struct ConvWeights {
    pub dims: [usize; 3],
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub dilation: usize,
    pub pad: usize,
    pub stride: usize,
    pub groups: usize,
    /// A `ConvTranspose` rather than a `Conv`.
    pub transposed: bool,
    /// The initializers the weight and the bias are stored under.
    pub weight_name: String,
    pub bias_name: Option<String>,
}

/// What a convolution is besides its tensors: where they are stored and how it strides. A resident
/// voice (ADR-0016 amendment of 2026-11-01) carries this table in its voice block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvSpec {
    pub scope: String,
    pub weight: String,
    pub bias: Option<String>,
    pub dilation: usize,
    pub pad: usize,
    pub stride: usize,
    pub groups: usize,
    pub transposed: bool,
}

/// What a Piper voice file holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PiperWeights {
    pub convs: BTreeMap<String, ConvWeights>,
    /// The tensors read by name (the embedding, the relative embeddings, the norms, the flows' constants). A voice
    /// [`Self::assemble`]d holds a convolution's weight and bias in its [`ConvWeights`] alone, not here; one read
    /// [`Self::from_onnx`] keeps every float initializer here too, since the artifact writes each from this map.
    pub tensors: BTreeMap<String, Vec<f32>>,
    /// The dimensions of every tensor in [`Self::tensors`].
    pub dims: BTreeMap<String, Vec<usize>>,
}

impl PiperWeights {
    /// A convolution by its scope, or a refusal naming it.
    pub fn conv(&self, scope: &str) -> Result<&ConvWeights, TtsRefusal> {
        self.convs.get(scope).map_or_else(
            || refuse(format!("the voice has no convolution {scope}")),
            Ok,
        )
    }

    /// A plain initializer by name.
    pub fn tensor(&self, name: &str) -> Result<&[f32], TtsRefusal> {
        self.tensors.get(name).map_or_else(
            || refuse(format!("the voice has no tensor {name}")),
            |values| Ok(values.as_slice()),
        )
    }

    /// **The bytes of every `f32` value the voice holds**: each tensor of [`Self::tensors`] and each convolution's weight
    /// and bias, by what their vectors allocated (a value held twice counts twice).
    #[must_use]
    pub fn held_bytes(&self) -> u64 {
        let floats = |values: &Vec<f32>| (values.capacity() * size_of::<f32>()) as u64;
        let tensors: u64 = self.tensors.values().map(floats).sum();
        let convs: u64 = self
            .convs
            .values()
            .map(|conv| floats(&conv.weight) + conv.bias.as_ref().map_or(0, floats))
            .sum();
        tensors + convs
    }

    /// Reads a voice file.
    pub fn from_onnx(file: &[u8]) -> Result<Self, TtsRefusal> {
        let mut graph: &[u8] = &[];
        let mut wire = Wire { bytes: file, at: 0 };
        while let Some((number, field)) = wire.field()? {
            if let (7, Field::Bytes(value)) = (number, field) {
                graph = value;
            }
        }
        if graph.is_empty() {
            return refuse("the file has no graph");
        }
        let mut tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut dims_of: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut wire = Wire {
            bytes: graph,
            at: 0,
        };
        while let Some((number, field)) = wire.field()? {
            match (number, field) {
                (1, Field::Bytes(value)) => {
                    if nodes.len() >= MAX_NODES {
                        return refuse("too many nodes");
                    }
                    nodes.push(read_node(value)?);
                }
                (5, Field::Bytes(value)) => {
                    if let Some((name, dims, data)) = read_tensor(value)? {
                        dims_of.insert(name.clone(), dims);
                        tensors.insert(name, data);
                    }
                }
                _ => {}
            }
        }
        // A file exported without constant folding computes the duration predictor's elementwise
        // affine scale `exp(-logs)` with an Exp node over an initializer; the folded export stores
        // the result. Either way the voice has the tensor under the Exp node's output name.
        for node in &nodes {
            if node.op != "Exp" {
                continue;
            }
            if let (Some(input), Some(output)) = (node.inputs.first(), node.outputs.first())
                && let Some(values) = tensors.get(input)
                && !tensors.contains_key(output)
            {
                let exponentials: Vec<f32> = values.iter().map(|v| v.exp()).collect();
                if let Some(dims) = dims_of.get(input).cloned() {
                    dims_of.insert(output.clone(), dims);
                }
                tensors.insert(output.clone(), exponentials);
            }
        }
        let mut convs = BTreeMap::new();
        for node in &nodes {
            let transposed = match node.op.as_str() {
                "Conv" => false,
                "ConvTranspose" => true,
                _ => continue,
            };
            let (Some(weight_name), bias_name) = (node.inputs.get(1), node.inputs.get(2)) else {
                return refuse(format!("{}: no weight input", node.name));
            };
            let (Some(weight), Some(dims)) = (tensors.get(weight_name), dims_of.get(weight_name))
            else {
                return refuse(format!(
                    "{}: the weight {weight_name} is not a float initializer",
                    node.name
                ));
            };
            let [a, b, c] = dims[..] else {
                return refuse(format!(
                    "{}: the weight is not three dimensional",
                    node.name
                ));
            };
            if a.checked_mul(b).and_then(|n| n.checked_mul(c)) != Some(weight.len()) {
                return refuse(format!(
                    "{}: the weight's size does not match its dims",
                    node.name
                ));
            }
            let bias = bias_name.and_then(|name| tensors.get(name)).cloned();
            let scope = node
                .name
                .rsplit_once('/')
                .map_or(node.name.as_str(), |(head, _)| head)
                .to_owned();
            convs.insert(
                scope,
                ConvWeights {
                    dims: [a, b, c],
                    weight: weight.clone(),
                    bias,
                    dilation: node.dilation,
                    pad: node.pad,
                    stride: node.stride,
                    groups: node.groups,
                    transposed,
                    weight_name: weight_name.clone(),
                    bias_name: bias_name
                        .filter(|name| tensors.contains_key(*name))
                        .cloned(),
                },
            );
        }
        Ok(Self {
            convs,
            tensors,
            dims: dims_of,
        })
    }

    /// The convolution table of the voice: one spec per scope, in scope order.
    #[must_use]
    pub fn conv_specs(&self) -> Vec<ConvSpec> {
        self.convs
            .iter()
            .map(|(scope, conv)| ConvSpec {
                scope: scope.clone(),
                weight: conv.weight_name.clone(),
                bias: conv.bias_name.clone(),
                dilation: conv.dilation,
                pad: conv.pad,
                stride: conv.stride,
                groups: conv.groups,
                transposed: conv.transposed,
            })
            .collect()
    }

    /// Rebuilds a voice from its named tensors (name, dimensions, values) and its convolution
    /// table: what a backend does over a sealed resident voice, with no ONNX file in sight. **Each tensor is held once**:
    /// a convolution's weight and bias move into its [`ConvWeights`] and leave [`Self::tensors`] (the memory contract's
    /// C1.1; `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The voice holds its convolutions once"), so
    /// [`Self::held_bytes`] is the named values' bytes.
    ///
    /// # Errors
    /// A tensor that does not fill its dimensions, a convolution whose weight or bias is missing or whose weight is not
    /// three dimensional, or two convolutions of one scope.
    pub fn assemble(
        named: Vec<(String, Vec<usize>, Vec<f32>)>,
        specs: &[ConvSpec],
    ) -> Result<Self, TtsRefusal> {
        let mut tensors = BTreeMap::new();
        let mut dims = BTreeMap::new();
        for (name, shape, values) in named {
            if shape.iter().try_fold(1_usize, |n, d| n.checked_mul(*d)) != Some(values.len()) {
                return refuse(format!("{name}: the values do not fill the dimensions"));
            }
            dims.insert(name.clone(), shape);
            tensors.insert(name, values);
        }
        let mut convs: BTreeMap<String, ConvWeights> = BTreeMap::new();
        for spec in specs {
            if convs.contains_key(&spec.scope) {
                return refuse(format!("{}: two convolutions of one scope", spec.scope));
            }
            let Some(shape) = dims.get(&spec.weight) else {
                return refuse(format!(
                    "{}: the weight {} is missing",
                    spec.scope, spec.weight
                ));
            };
            let [a, b, c] = shape[..] else {
                return refuse(format!(
                    "{}: the weight is not three dimensional",
                    spec.scope
                ));
            };
            let Some(weight) = held_once(&mut tensors, &convs, &spec.weight) else {
                return refuse(format!(
                    "{}: the weight {} is missing",
                    spec.scope, spec.weight
                ));
            };
            let bias = match &spec.bias {
                Some(name) => Some(held_once(&mut tensors, &convs, name).ok_or_else(|| {
                    TtsRefusal(format!("{}: the bias {name} is missing", spec.scope))
                })?),
                None => None,
            };
            convs.insert(
                spec.scope.clone(),
                ConvWeights {
                    dims: [a, b, c],
                    weight,
                    bias,
                    dilation: spec.dilation,
                    pad: spec.pad,
                    stride: spec.stride,
                    groups: spec.groups,
                    transposed: spec.transposed,
                    weight_name: spec.weight.clone(),
                    bias_name: spec.bias.clone(),
                },
            );
        }
        Ok(Self {
            convs,
            tensors,
            dims,
        })
    }
}

/// A convolution's tensor `name`, moved out of `tensors` so the voice holds it once; a tensor an earlier convolution
/// already took (two convolutions reading one tensor) is copied from it, each convolution holding its own.
fn held_once(
    tensors: &mut BTreeMap<String, Vec<f32>>,
    convs: &BTreeMap<String, ConvWeights>,
    name: &str,
) -> Option<Vec<f32>> {
    tensors.remove(name).or_else(|| {
        convs.values().find_map(|conv| {
            if conv.weight_name == name {
                Some(conv.weight.clone())
            } else if conv.bias_name.as_deref() == Some(name) {
                conv.bias.clone()
            } else {
                None
            }
        })
    })
}

struct Wire<'a> {
    bytes: &'a [u8],
    at: usize,
}

enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Skipped,
}

impl<'a> Wire<'a> {
    fn varint(&mut self) -> Result<u64, TtsRefusal> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let Some(byte) = self.bytes.get(self.at).copied() else {
                return refuse("a varint past the end of the file");
            };
            self.at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        refuse("a varint of more than ten bytes")
    }

    fn field(&mut self) -> Result<Option<(u64, Field<'a>)>, TtsRefusal> {
        if self.at >= self.bytes.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let number = key >> 3;
        match key & 7 {
            0 => Ok(Some((number, Field::Varint(self.varint()?)))),
            1 | 5 => {
                self.at += if key & 7 == 1 { 8 } else { 4 };
                if self.at > self.bytes.len() {
                    return refuse("a fixed field past the end of the file");
                }
                Ok(Some((number, Field::Skipped)))
            }
            2 => {
                let length = usize::try_from(self.varint()?)
                    .map_err(|_| TtsRefusal("a length that does not fit".to_owned()))?;
                let end = self
                    .at
                    .checked_add(length)
                    .filter(|end| *end <= self.bytes.len())
                    .ok_or_else(|| TtsRefusal("a payload past the end of the file".to_owned()))?;
                let payload = self.bytes.get(self.at..end).unwrap_or(&[]);
                self.at = end;
                Ok(Some((number, Field::Bytes(payload))))
            }
            other => refuse(format!("wire type {other}")),
        }
    }
}

fn f32_at(chunk: &[u8; 4]) -> f32 {
    f32::from_le_bytes(*chunk)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn packed_varints(bytes: &[u8]) -> Result<Vec<usize>, TtsRefusal> {
    let mut wire = Wire { bytes, at: 0 };
    let mut out = Vec::new();
    while wire.at < bytes.len() {
        out.push(
            usize::try_from(wire.varint()?)
                .map_err(|_| TtsRefusal("a dimension that does not fit".to_owned()))?,
        );
    }
    Ok(out)
}

type NamedTensor = (String, Vec<usize>, Vec<f32>);

fn read_tensor(bytes: &[u8]) -> Result<Option<NamedTensor>, TtsRefusal> {
    let mut wire = Wire { bytes, at: 0 };
    let (mut name, mut dims, mut kind) = (String::new(), Vec::new(), 0_u64);
    let mut raw: &[u8] = &[];
    let mut floats: Vec<f32> = Vec::new();
    while let Some((number, field)) = wire.field()? {
        match (number, field) {
            (1, Field::Varint(dim)) => dims.push(
                usize::try_from(dim)
                    .map_err(|_| TtsRefusal("a dimension that does not fit".to_owned()))?,
            ),
            (1, Field::Bytes(packed)) => dims.extend(packed_varints(packed)?),
            (2, Field::Varint(value)) => kind = value,
            (4, Field::Bytes(packed)) => {
                floats.extend(packed.as_chunks::<4>().0.iter().map(f32_at))
            }
            (8, Field::Bytes(value)) => name = text(value),
            (9, Field::Bytes(value)) => raw = value,
            _ => {}
        }
    }
    if kind != 1 {
        return Ok(None);
    }
    let data: Vec<f32> = if raw.is_empty() {
        floats
    } else {
        raw.as_chunks::<4>().0.iter().map(f32_at).collect()
    };
    if data.len() > MAX_TENSOR_ELEMENTS {
        return refuse(format!("the tensor {name} has too many elements"));
    }
    Ok(Some((name, dims, data)))
}

struct RawNode {
    name: String,
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    dilation: usize,
    pad: usize,
    stride: usize,
    groups: usize,
}

fn read_node(bytes: &[u8]) -> Result<RawNode, TtsRefusal> {
    let mut wire = Wire { bytes, at: 0 };
    let mut node = RawNode {
        name: String::new(),
        op: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        dilation: 1,
        pad: 0,
        stride: 1,
        groups: 1,
    };
    while let Some((number, field)) = wire.field()? {
        match (number, field) {
            (1, Field::Bytes(value)) => node.inputs.push(text(value)),
            (2, Field::Bytes(value)) => node.outputs.push(text(value)),
            (3, Field::Bytes(value)) => node.name = text(value),
            (4, Field::Bytes(value)) => node.op = text(value),
            (5, Field::Bytes(attribute)) => {
                let mut inner = Wire {
                    bytes: attribute,
                    at: 0,
                };
                let (mut name, mut ints, mut single) = (String::new(), Vec::new(), 0_usize);
                while let Some((n, f)) = inner.field()? {
                    match (n, f) {
                        (1, Field::Bytes(value)) => name = text(value),
                        (3, Field::Varint(value)) => single = usize::try_from(value).unwrap_or(0),
                        (8, Field::Varint(value)) => ints.push(usize::try_from(value).unwrap_or(0)),
                        (8, Field::Bytes(packed)) => ints.extend(packed_varints(packed)?),
                        _ => {}
                    }
                }
                let first = ints.first().copied();
                match name.as_str() {
                    "dilations" => node.dilation = first.unwrap_or(1),
                    "pads" => node.pad = first.unwrap_or(0),
                    "strides" => node.stride = first.unwrap_or(1),
                    "group" => node.groups = single.max(1),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(node)
}
