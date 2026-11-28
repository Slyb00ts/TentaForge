// =============================================================================
// File: vits.rs
// Description: The reference's own VITS (Piper) forward: ONNX weights by node name, text encoder with windowed relative attention, stochastic duration predictor, coupling flow and HiFi-GAN decoder, in plain f32 loops.
// Example: let model = VitsModel::from_onnx(&bytes)?; let audio = model.infer(&ids, [0.0, 1.0, 0.0], &mut ZeroNoise)?;
// =============================================================================

//! **Independent by construction (ADR-0002).** Nothing here is shared with an engine. The weights are
//! read from the ONNX file by a protobuf reader of this file's own, keyed by the name of the node that
//! uses them (the exporter folds weight normalisation into anonymous initializers, so a tensor's own
//! name is not enough). The arithmetic follows the VITS architecture (`jaywalnut310/vits`, Piper's
//! export of it), and was first written as a numpy program checked against onnxruntime
//! (`evidence/TF-P02-082/piper-lessac-low/vits_numpy.py`, 7e-6 maximum difference at zero noise);
//! this is the same arithmetic in Rust.
//!
//! **Noise.** The graph draws unit normals twice (the duration flow's input and the prior sample).
//! The reference takes them from a [`Noise`] source, so a test fixes them: [`ZeroNoise`] is the
//! deterministic case the onnxruntime outputs frozen as evidence were made with.

// The reference writes each sum as the explicit loop over the same indices the contract names.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::fmt;

/// A refusal of the model file or of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VitsRefusal(pub String);

impl fmt::Display for VitsRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "vits reference: {}", self.0)
    }
}

impl std::error::Error for VitsRefusal {}

fn refuse<T>(message: impl Into<String>) -> Result<T, VitsRefusal> {
    Err(VitsRefusal(message.into()))
}

/// Where the standard normals come from.
pub trait Noise {
    /// The next `count` independent unit normals.
    fn normals(&mut self, count: usize) -> Vec<f32>;
}

/// No noise at all: every draw is zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct ZeroNoise;

impl Noise for ZeroNoise {
    fn normals(&mut self, count: usize) -> Vec<f32> {
        vec![0.0; count]
    }
}

/// A conv node's weights and attributes.
#[derive(Clone, Debug)]
pub struct ConvNode {
    /// `[out, in / groups, kernel]` (`[in, out, kernel]` for a transposed conv).
    pub dims: [usize; 3],
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub dilation: usize,
    pub pad: usize,
    pub stride: usize,
    pub groups: usize,
}

/// The weights of a Piper VITS file.
#[derive(Clone, Debug)]
pub struct VitsModel {
    pub convs: BTreeMap<String, ConvNode>,
    pub tensors: BTreeMap<String, Vec<f32>>,
}

/// A `[channels][time]` matrix.
#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| f(*v)).collect(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
        }
    }

    fn slice_rows(&self, from: usize, to: usize) -> Self {
        Self {
            rows: to - from,
            cols: self.cols,
            data: self.data[from * self.cols..to * self.cols].to_vec(),
        }
    }
}

// ---- a protobuf reader of this file's own ----

struct Wire<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Wire<'a> {
    fn varint(&mut self) -> Result<u64, VitsRefusal> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let Some(byte) = self.bytes.get(self.at).copied() else {
                return refuse("a varint past the end");
            };
            self.at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        refuse("a varint of more than ten bytes")
    }

    /// The next field: its number and either the varint or the length-delimited payload.
    fn field(&mut self) -> Result<Option<(u64, Field<'a>)>, VitsRefusal> {
        if self.at >= self.bytes.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let number = key >> 3;
        match key & 7 {
            0 => Ok(Some((number, Field::Varint(self.varint()?)))),
            1 => {
                self.at += 8;
                Ok(Some((number, Field::Skipped)))
            }
            2 => {
                let length = usize::try_from(self.varint()?)
                    .map_err(|_| VitsRefusal("a length that does not fit".to_owned()))?;
                let end = self
                    .at
                    .checked_add(length)
                    .filter(|end| *end <= self.bytes.len())
                    .ok_or_else(|| VitsRefusal("a payload past the end".to_owned()))?;
                let payload = &self.bytes[self.at..end];
                self.at = end;
                Ok(Some((number, Field::Bytes(payload))))
            }
            5 => {
                let Some(word) = self.bytes.get(self.at..self.at + 4) else {
                    return refuse("a fixed32 past the end");
                };
                let _ = word;
                self.at += 4;
                Ok(Some((number, Field::Fixed32)))
            }
            other => refuse(format!("wire type {other}")),
        }
    }
}

enum Field<'a> {
    Varint(u64),
    Fixed32,
    Bytes(&'a [u8]),
    Skipped,
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

struct RawTensor {
    name: String,
    dims: Vec<usize>,
    data: Vec<f32>,
}

fn read_tensor(bytes: &[u8]) -> Result<Option<RawTensor>, VitsRefusal> {
    let mut wire = Wire { bytes, at: 0 };
    let (mut name, mut dims, mut kind) = (String::new(), Vec::new(), 0_u64);
    let mut raw: &[u8] = &[];
    let mut floats: Vec<f32> = Vec::new();
    while let Some((number, field)) = wire.field()? {
        match (number, field) {
            (1, Field::Varint(dim)) => dims.push(dim as usize),
            (1, Field::Bytes(packed)) => {
                let mut inner = Wire {
                    bytes: packed,
                    at: 0,
                };
                while inner.at < packed.len() {
                    dims.push(inner.varint()? as usize);
                }
            }
            (2, Field::Varint(value)) => kind = value,
            (4, Field::Bytes(packed)) => {
                floats.extend(
                    packed
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c)),
                );
            }
            (8, Field::Bytes(value)) => name = text(value),
            (9, Field::Bytes(value)) => raw = value,
            _ => {}
        }
    }
    if kind != 1 {
        return Ok(None);
    }
    let data = if raw.is_empty() {
        floats
    } else {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    Ok(Some(RawTensor { name, dims, data }))
}

struct RawNode {
    name: String,
    op: String,
    inputs: Vec<String>,
    dilation: usize,
    pad: usize,
    stride: usize,
    groups: usize,
}

fn read_node(bytes: &[u8]) -> Result<RawNode, VitsRefusal> {
    let mut wire = Wire { bytes, at: 0 };
    let mut node = RawNode {
        name: String::new(),
        op: String::new(),
        inputs: Vec::new(),
        dilation: 1,
        pad: 0,
        stride: 1,
        groups: 1,
    };
    while let Some((number, field)) = wire.field()? {
        match (number, field) {
            (1, Field::Bytes(value)) => node.inputs.push(text(value)),
            (3, Field::Bytes(value)) => node.name = text(value),
            (4, Field::Bytes(value)) => node.op = text(value),
            (5, Field::Bytes(attribute)) => {
                let mut inner = Wire {
                    bytes: attribute,
                    at: 0,
                };
                let (mut name, mut ints, mut single) = (String::new(), Vec::new(), 0_u64);
                while let Some((n, f)) = inner.field()? {
                    match (n, f) {
                        (1, Field::Bytes(value)) => name = text(value),
                        (3, Field::Varint(value)) => single = value,
                        (8, Field::Varint(value)) => ints.push(value as usize),
                        (8, Field::Bytes(packed)) => {
                            let mut deep = Wire {
                                bytes: packed,
                                at: 0,
                            };
                            while deep.at < packed.len() {
                                ints.push(deep.varint()? as usize);
                            }
                        }
                        _ => {}
                    }
                }
                match name.as_str() {
                    "dilations" => node.dilation = ints.first().copied().unwrap_or(1),
                    "pads" => node.pad = ints.first().copied().unwrap_or(0),
                    "strides" => node.stride = ints.first().copied().unwrap_or(1),
                    "group" => node.groups = single as usize,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(node)
}

impl VitsModel {
    /// Reads the weights and the conv nodes of a Piper VITS ONNX file.
    pub fn from_onnx(file: &[u8]) -> Result<Self, VitsRefusal> {
        let mut graph: &[u8] = &[];
        let mut wire = Wire { bytes: file, at: 0 };
        while let Some((number, field)) = wire.field()? {
            if let (7, Field::Bytes(value)) = (number, field) {
                graph = value;
            }
        }
        if graph.is_empty() {
            return refuse("no graph in the file");
        }
        let mut tensors: BTreeMap<String, RawTensor> = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut wire = Wire {
            bytes: graph,
            at: 0,
        };
        while let Some((number, field)) = wire.field()? {
            match (number, field) {
                (1, Field::Bytes(value)) => nodes.push(read_node(value)?),
                (5, Field::Bytes(value)) => {
                    if let Some(tensor) = read_tensor(value)? {
                        tensors.insert(tensor.name.clone(), tensor);
                    }
                }
                _ => {}
            }
        }
        let mut convs = BTreeMap::new();
        for node in &nodes {
            if node.op != "Conv" && node.op != "ConvTranspose" {
                continue;
            }
            let Some(weight) = node.inputs.get(1).and_then(|name| tensors.get(name)) else {
                return refuse(format!("{}: no weight", node.name));
            };
            let bias = node
                .inputs
                .get(2)
                .and_then(|name| tensors.get(name))
                .map(|t| t.data.clone());
            let [a, b, c] = weight.dims[..] else {
                return refuse(format!("{}: weight is not three dimensional", node.name));
            };
            let key = node
                .name
                .rsplit_once('/')
                .map_or(node.name.as_str(), |(head, _)| head)
                .to_owned();
            convs.insert(
                key,
                ConvNode {
                    dims: [a, b, c],
                    weight: weight.data.clone(),
                    bias,
                    dilation: node.dilation,
                    pad: node.pad,
                    stride: node.stride,
                    groups: node.groups,
                },
            );
        }
        let tensors = tensors.into_iter().map(|(k, t)| (k, t.data)).collect();
        Ok(Self { convs, tensors })
    }

    fn conv_node(&self, key: &str) -> &ConvNode {
        &self.convs[key]
    }

    fn tensor(&self, name: &str) -> &[f32] {
        &self.tensors[name]
    }

    fn conv(&self, x: &Mat, key: &str, same: bool) -> Mat {
        let node = self.conv_node(key);
        let [cout, cin_per_group, kernel] = node.dims;
        let pad = if same { (kernel - 1) / 2 } else { node.pad };
        let (dilation, groups) = (node.dilation, node.groups);
        let t_out = x.cols + 2 * pad - dilation * (kernel - 1);
        let mut out = Mat::zeros(cout, t_out);
        let per_out = cout / groups;
        for g in 0..groups {
            for o in 0..per_out {
                let co = g * per_out + o;
                for ci in 0..cin_per_group {
                    let input = x.row(g * cin_per_group + ci);
                    for k in 0..kernel {
                        let w = node.weight[(co * cin_per_group + ci) * kernel + k];
                        let shift = k * dilation;
                        let target = out.row_mut(co);
                        for (t, slot) in target.iter_mut().enumerate() {
                            let source = t + shift;
                            if source >= pad && source - pad < x.cols {
                                *slot += w * input[source - pad];
                            }
                        }
                    }
                }
                if let Some(bias) = &node.bias {
                    let b = bias[co];
                    out.row_mut(co).iter_mut().for_each(|v| *v += b);
                }
            }
        }
        out
    }

    fn conv_transpose(&self, x: &Mat, key: &str) -> Mat {
        let node = self.conv_node(key);
        let [cin, cout, kernel] = node.dims;
        let (stride, pad) = (node.stride, node.pad);
        let full = (x.cols - 1) * stride + kernel;
        let mut out = Mat::zeros(cout, full - 2 * pad);
        for ci in 0..cin {
            let input = x.row(ci);
            for co in 0..cout {
                for k in 0..kernel {
                    let w = node.weight[(ci * cout + co) * kernel + k];
                    let target = out.row_mut(co);
                    for (t, value) in input.iter().enumerate() {
                        let at = t * stride + k;
                        if at >= pad && at - pad < target.len() {
                            target[at - pad] += w * value;
                        }
                    }
                }
            }
        }
        if let Some(bias) = &node.bias {
            for co in 0..cout {
                let b = bias[co];
                out.row_mut(co).iter_mut().for_each(|v| *v += b);
            }
        }
        out
    }

    fn layer_norm(x: &Mat, gamma: &[f32], beta: &[f32]) -> Mat {
        let mut out = Mat::zeros(x.rows, x.cols);
        for t in 0..x.cols {
            let mean = (0..x.rows).map(|c| x.data[c * x.cols + t]).sum::<f32>() / x.rows as f32;
            let var = (0..x.rows)
                .map(|c| (x.data[c * x.cols + t] - mean).powi(2))
                .sum::<f32>()
                / x.rows as f32;
            let inverse = 1.0 / (var + 1.0e-5).sqrt();
            for c in 0..x.rows {
                out.data[c * x.cols + t] =
                    (x.data[c * x.cols + t] - mean) * inverse * gamma[c] + beta[c];
            }
        }
        out
    }

    /// The text encoder: the hidden states, and the prior's mean and log scale.
    fn encoder(&self, ids: &[usize]) -> (Mat, Mat, Mat) {
        const H: usize = 192;
        const HEADS: usize = 2;
        const KC: usize = H / HEADS;
        const WINDOW: usize = 4;
        let t = ids.len();
        let embedding = self.tensor("sid");
        let mut x = Mat::zeros(H, t);
        for (i, id) in ids.iter().enumerate() {
            for c in 0..H {
                x.data[c * t + i] = embedding[id * H + c] * (H as f32).sqrt();
            }
        }
        for l in 0..6 {
            let prefix = format!("/enc_p/encoder/attn_layers.{l}");
            let q = self.conv(&x, &format!("{prefix}/conv_q"), false);
            let k = self.conv(&x, &format!("{prefix}/conv_k"), false);
            let v = self.conv(&x, &format!("{prefix}/conv_v"), false);
            let emb_k = self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_k"));
            let emb_v = self.tensor(&format!("enc_p.encoder.attn_layers.{l}.emb_rel_v"));
            // The relative embeddings, padded and sliced to 2t - 1 rows.
            let relative = |emb: &[f32]| -> Vec<f32> {
                let rows = 2 * WINDOW + 1;
                let pad = t.saturating_sub(WINDOW + 1);
                let start = (WINDOW + 1).saturating_sub(t);
                let mut padded = vec![0.0; (rows + 2 * pad) * KC];
                padded[pad * KC..(pad + rows) * KC].copy_from_slice(&emb[..rows * KC]);
                padded[start * KC..(start + 2 * t - 1) * KC].to_vec()
            };
            let (rk, rv) = (relative(emb_k), relative(emb_v));
            let scale = (KC as f32).sqrt().recip();
            let mut context = Mat::zeros(H, t);
            for head in 0..HEADS {
                for i in 0..t {
                    let query: Vec<f32> = (0..KC)
                        .map(|c| q.data[(head * KC + c) * t + i] * scale)
                        .collect();
                    let mut scores = vec![0.0_f32; t];
                    for j in 0..t {
                        let mut s = 0.0;
                        for c in 0..KC {
                            s += query[c] * k.data[(head * KC + c) * t + j];
                        }
                        scores[j] = s;
                    }
                    for j in 0..t {
                        let r = j + t - 1 - i;
                        let mut s = 0.0;
                        for c in 0..KC {
                            s += query[c] * rk[r * KC + c];
                        }
                        scores[j] += s;
                    }
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for s in &mut scores {
                        *s = (*s - maximum).exp();
                        sum += *s;
                    }
                    scores.iter_mut().for_each(|s| *s /= sum);
                    for c in 0..KC {
                        let mut o = 0.0;
                        for j in 0..t {
                            let r = j + t - 1 - i;
                            o += scores[j] * (v.data[(head * KC + c) * t + j] + rv[r * KC + c]);
                        }
                        context.data[(head * KC + c) * t + i] = o;
                    }
                }
            }
            let y = self.conv(&context, &format!("{prefix}/conv_o"), false);
            x = Self::layer_norm(
                &x.add(&y),
                self.tensor(&format!("enc_p.encoder.norm_layers_1.{l}.gamma")),
                self.tensor(&format!("enc_p.encoder.norm_layers_1.{l}.beta")),
            );
            let f = format!("/enc_p/encoder/ffn_layers.{l}");
            let y = self
                .conv(&x, &format!("{f}/conv_1"), true)
                .map(|v| v.max(0.0));
            let y = self.conv(&y, &format!("{f}/conv_2"), true);
            x = Self::layer_norm(
                &x.add(&y),
                self.tensor(&format!("enc_p.encoder.norm_layers_2.{l}.gamma")),
                self.tensor(&format!("enc_p.encoder.norm_layers_2.{l}.beta")),
            );
        }
        let stats = self.conv(&x, "/enc_p/proj", false);
        let (m, logs) = (stats.slice_rows(0, 192), stats.slice_rows(192, 384));
        (x, m, logs)
    }

    fn dds(&self, x: &Mat, prefix: &str, g: Option<&Mat>) -> Mat {
        let dotted = prefix.replace('/', ".");
        let dotted = dotted.trim_start_matches('.');
        let mut x = g.map_or_else(|| x.clone(), |g| x.add(g));
        for i in 0..3 {
            let y = self.conv(&x, &format!("{prefix}/convs_sep.{i}"), false);
            let y = Self::layer_norm(
                &y,
                self.tensor(&format!("{dotted}.norms_1.{i}.gamma")),
                self.tensor(&format!("{dotted}.norms_1.{i}.beta")),
            )
            .map(gelu);
            let y = self.conv(&y, &format!("{prefix}/convs_1x1.{i}"), false);
            let y = Self::layer_norm(
                &y,
                self.tensor(&format!("{dotted}.norms_2.{i}.gamma")),
                self.tensor(&format!("{dotted}.norms_2.{i}.beta")),
            )
            .map(gelu);
            x = x.add(&y);
        }
        x
    }

    /// The stochastic duration predictor run backwards: one log duration a token.
    fn durations(&self, x: &Mat, noise_w: f32, noise: &mut dyn Noise) -> Vec<f32> {
        let t = x.cols;
        let h = self.conv(x, "/dp/pre", false);
        let h = self.dds(&h, "/dp/convs", None);
        let h = self.conv(&h, "/dp/proj", false);
        let draws = noise.normals(2 * t);
        let mut z = Mat {
            rows: 2,
            cols: t,
            data: draws.iter().map(|v| v * noise_w).collect(),
        };
        // The flows backwards, without the one the original drops.
        for (kind, index) in [
            ('c', 7),
            ('f', 6),
            ('c', 5),
            ('f', 4),
            ('c', 3),
            ('f', 2),
            ('a', 0),
        ] {
            match kind {
                'a' => {
                    let m = self.tensor("dp.flows.0.m");
                    let inverse = self.tensor("/dp/flows.0/Exp_output_0");
                    for c in 0..2 {
                        for v in z.row_mut(c) {
                            *v = (*v - m[c]) * inverse[c];
                        }
                    }
                }
                'f' => {
                    let (a, b) = (z.row(0).to_vec(), z.row(1).to_vec());
                    z.row_mut(0).copy_from_slice(&b);
                    z.row_mut(1).copy_from_slice(&a);
                }
                _ => {
                    let x0 = z.slice_rows(0, 1);
                    let hh = self.conv(&x0, &format!("/dp/flows.{index}/pre"), false);
                    let hh = self.dds(&hh, &format!("/dp/flows.{index}/convs"), Some(&h));
                    let hh = self.conv(&hh, &format!("/dp/flows.{index}/proj"), false);
                    let scale = 192.0_f32.sqrt().recip();
                    let mut moved = vec![0.0; t];
                    for (i, slot) in moved.iter_mut().enumerate() {
                        let column = |c: usize| hh.data[c * t + i];
                        let widths: Vec<f32> = (0..10).map(|c| column(c) * scale).collect();
                        let heights: Vec<f32> = (10..20).map(|c| column(c) * scale).collect();
                        let slopes: Vec<f32> = (20..29).map(column).collect();
                        *slot = spline_inverse(z.row(1)[i], &widths, &heights, &slopes);
                    }
                    z.row_mut(1).copy_from_slice(&moved);
                }
            }
        }
        z.row(0).to_vec()
    }

    fn flow_reverse(&self, z: &Mat) -> Mat {
        let mut z = z.clone();
        for i in (0..4).rev() {
            // The Flip that follows each coupling in the forward order comes first here: the 192
            // channels in reverse order.
            let mut flipped = Mat::zeros(192, z.cols);
            for c in 0..192 {
                flipped.row_mut(c).copy_from_slice(z.row(191 - c));
            }
            let (x0, x1) = (flipped.slice_rows(0, 96), flipped.slice_rows(96, 192));
            let prefix = format!("/flow/flows.{}", 2 * i);
            let h = self.conv(&x0, &format!("{prefix}/pre"), false);
            let mut skips = Mat::zeros(192, h.cols);
            let mut hidden = h;
            for layer in 0..4 {
                let input = self.conv(&hidden, &format!("{prefix}/enc/in_layers.{layer}"), false);
                let mut acts = Mat::zeros(192, input.cols);
                for c in 0..192 {
                    for t in 0..input.cols {
                        acts.data[c * input.cols + t] = input.data[c * input.cols + t].tanh()
                            * sigmoid(input.data[(192 + c) * input.cols + t]);
                    }
                }
                let rs = self.conv(
                    &acts,
                    &format!("{prefix}/enc/res_skip_layers.{layer}"),
                    false,
                );
                if layer < 3 {
                    hidden = hidden.add(&rs.slice_rows(0, 192));
                    skips = skips.add(&rs.slice_rows(192, 384));
                } else {
                    skips = skips.add(&rs);
                }
            }
            let mean = self.conv(&skips, &format!("{prefix}/post"), false);
            let moved = Mat {
                rows: 96,
                cols: x1.cols,
                data: x1.data.iter().zip(&mean.data).map(|(a, b)| a - b).collect(),
            };
            let mut next = Mat::zeros(192, z.cols);
            next.data[..96 * z.cols].copy_from_slice(&x0.data);
            next.data[96 * z.cols..].copy_from_slice(&moved.data);
            z = next;
        }
        z
    }

    fn decoder(&self, z: &Mat) -> Vec<f32> {
        let mut x = self.conv(z, "/dec/conv_pre", false);
        for i in 0..3 {
            x = x.map(|v| leaky(v, 0.1));
            x = self.conv_transpose(&x, &format!("/dec/ups.{i}"));
            let mut sum: Option<Mat> = None;
            for j in 0..3 {
                let block = format!("/dec/resblocks.{}", i * 3 + j);
                let mut y = x.clone();
                for c in 0..2 {
                    let t = y.map(|v| leaky(v, 0.1));
                    let t = self.conv(&t, &format!("{block}/convs.{c}"), false);
                    y = t.add(&y);
                }
                sum = Some(sum.map_or_else(|| y.clone(), |s| s.add(&y)));
            }
            x = sum.map_or(x, |s| s.map(|v| v / 3.0));
        }
        x = x.map(|v| leaky(v, 0.01));
        let out = self.conv(&x, "/dec/conv_post", false);
        out.data.iter().map(|v| v.tanh()).collect()
    }

    /// Synthesises `ids` (BOS, phoneme and pad pairs, EOS) with `scales = [noise, length, noise_w]`.
    /// Returns the samples and the frames each token lasts.
    pub fn infer(
        &self,
        ids: &[usize],
        scales: [f32; 3],
        noise: &mut dyn Noise,
    ) -> Result<(Vec<f32>, Vec<usize>), VitsRefusal> {
        if ids.is_empty() || ids.iter().any(|id| *id >= 256) {
            return refuse("ids outside the 256 symbols");
        }
        let [noise_scale, length_scale, noise_w] = scales;
        let (x, m, logs) = self.encoder(ids);
        let logw = self.durations(&x, noise_w, noise);
        let widths: Vec<usize> = logw
            .iter()
            .map(|w| ((w.exp() * length_scale).ceil().max(0.0)) as usize)
            .collect();
        let frames: usize = widths.iter().sum::<usize>().max(1);
        let mut index = Vec::with_capacity(frames);
        for (token, width) in widths.iter().enumerate() {
            index.extend(std::iter::repeat_n(token, *width));
        }
        index.truncate(frames);
        let draws = noise.normals(192 * frames);
        let mut zp = Mat::zeros(192, frames);
        for c in 0..192 {
            for (f, token) in index.iter().enumerate() {
                let mean = m.data[c * m.cols + token];
                let scale = logs.data[c * logs.cols + token].exp();
                zp.data[c * frames + f] = mean + draws[c * frames + f] * scale * noise_scale;
            }
        }
        let z = self.flow_reverse(&zp);
        Ok((self.decoder(&z), widths))
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn leaky(v: f32, slope: f32) -> f32 {
    if v >= 0.0 { v } else { v * slope }
}

/// The error function (Numerical Recipes' Chebyshev fit of erfc, relative error under 1.2e-7).
fn erf(x: f32) -> f32 {
    let z = f64::from(x).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let polynomial = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * polynomial.exp();
    let value = 1.0 - erfc;
    (if x >= 0.0 { value } else { -value }) as f32
}

fn gelu(v: f32) -> f32 {
    0.5 * v * (1.0 + erf(v / std::f32::consts::SQRT_2))
}

/// The inverse of the monotone rational quadratic spline with linear tails (bound 5, ten bins).
fn spline_inverse(input: f32, widths: &[f32], heights: &[f32], slopes: &[f32]) -> f32 {
    const BOUND: f32 = 5.0;
    const BINS: usize = 10;
    const MIN_WIDTH: f32 = 1.0e-3;
    const MIN_DERIVATIVE: f32 = 1.0e-3;
    if !(-BOUND..=BOUND).contains(&input) {
        return input;
    }
    let softmax = |values: &[f32]| -> Vec<f32> {
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = values.iter().map(|v| (v - maximum).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter()
            .map(|e| MIN_WIDTH + (1.0 - MIN_WIDTH * BINS as f32) * (e / sum))
            .collect()
    };
    let knots = |bins: &[f32]| -> Vec<f32> {
        let mut cumulative = [0.0_f32; BINS + 1];
        for i in 0..BINS {
            cumulative[i + 1] = cumulative[i] + bins[i];
        }
        let mut knots: Vec<f32> = cumulative.iter().map(|c| 2.0 * BOUND * c - BOUND).collect();
        knots[0] = -BOUND;
        knots[BINS] = BOUND;
        knots
    };
    let cum_widths = knots(&softmax(widths));
    let cum_heights = knots(&softmax(heights));
    let constant = ((1.0 - MIN_DERIVATIVE).exp() - 1.0).ln();
    let mut derivatives = [constant; BINS + 1];
    for (i, slope) in slopes.iter().enumerate() {
        derivatives[i + 1] = *slope;
    }
    let derivatives: Vec<f32> = derivatives
        .iter()
        .map(|v| MIN_DERIVATIVE + (1.0 + v.exp()).ln())
        .collect();
    let mut searched = cum_heights.clone();
    searched[BINS] += 1.0e-6;
    let bin = searched
        .iter()
        .filter(|edge| **edge <= input)
        .count()
        .saturating_sub(1)
        .min(BINS - 1);
    let (cw, bw) = (cum_widths[bin], cum_widths[bin + 1] - cum_widths[bin]);
    let (ch, bh) = (cum_heights[bin], cum_heights[bin + 1] - cum_heights[bin]);
    let delta = bh / bw;
    let (d0, d1) = (derivatives[bin], derivatives[bin + 1]);
    let a = (input - ch) * (d0 + d1 - 2.0 * delta) + bh * (delta - d0);
    let b = bh * d0 - (input - ch) * (d0 + d1 - 2.0 * delta);
    let c = -delta * (input - ch);
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let root = (2.0 * c) / (-b - discriminant.sqrt());
    root * bw + cw
}
