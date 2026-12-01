// =============================================================================
// File: graph_device_tests.rs
// Description: The S6-AMD-1 single-node differential controls on the card (TF-P02-080): every f32 case of the S3 per-operator corpus (C2) through each graph program that admits it, against the CPU B4 reference under the entry's class; the subnormal probe (C20); a dense Sigmoid sweep; and shape sweeps over YuNet's own Conv, MaxPool, Resize, Add and port-copy shapes. Every test opens /dev/kfd and is ignored by the gate.
// Example: cargo test -p tenta-backend-amd --lib graph_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The truth is the CPU reference** (`tenta_reference::onnx`, ADR-0002 tensor-graph amendment).
//! Each control runs one node on the card and the same node through the reference, and compares
//! under the entry's class fixed before any GPU result (S3 contract §9, S6 packet §6):
//!
//! - `exact`: NaN-aware bit equality (Relu, MaxPool, Resize, Add, Transpose, Reshape, Identity);
//! - `dot-bound` (Conv, with or without the F1 Relu): `|y − y_ref| ≤ 2γₙ(Σ|x·w| + |b|) +
//!   2n·2⁻¹⁴⁹` with `n = C/g·kh·kw + 1`, `γₙ = n·u/(1 − n·u)`, `u = 2⁻²⁴`; a non-finite `y_ref` is
//!   compared NaN-aware bit for bit;
//! - `ulp4-or-flush` (Sigmoid, standalone and as the F3 epilogue): `|y − y_ref| ≤ 4 ulp(y_ref)`, or
//!   `y = 0` where `|y_ref| < 2⁻¹²⁶`.
//!
//! Each line printed (`--nocapture`) is one case on one program with its worst error against its
//! bound, which is what the S6-AMD-1 evidence quotes.

use super::Emitter;
use super::graph_program::{
    BatchNormArguments, ChainArguments, ChainKind, ConvArguments, ConvTransposeArguments,
    EmbeddingArguments, GRAPH_ADD_DIV, GRAPH_ADD_EQUAL, GRAPH_ADD_MUL, GRAPH_ADD_PRELU,
    GRAPH_ADD_SUB, GRAPH_COPY_SCATTER, GRAPH_COPY_SIGMOID, GRAPH_MODULE_BYTES, GatherArguments,
    GatherGeometry, GlobalPoolArguments, GraphConvShape, GraphKernel, GraphPoolShape,
    LayerNormArguments, MatMulArguments, PickResult, PoolArguments, ResizeLinearArguments,
    RowPickArguments, SoftmaxArguments, TranscendArguments, TranscendOperation,
    TransposeTileArguments, UnaryArguments, UnaryOperation, resize_linear_block,
};
use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::path::PathBuf;
use std::time::Duration;
use tenta_execution_artifact::{
    ExecutionManifest, OnnxGraphDimension, OnnxGraphField, OnnxGraphHead, OnnxGraphParseLimits,
    ProfileDescriptor, decode_onnx_graph_head,
};
use tenta_reference::onnx::{DTYPE_F32, ReferenceTensor, run_onnx_graph};

// ---- the card ----------------------------------------------------------------------------------

/// One card, the eight graph programs in their own code buffer, one queue and one argument block.
struct Card {
    context: NativeContext,
    queue: NativeQueue,
    signal: CompletionSignal,
    _code: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptors: [u64; GraphKernel::COUNT],
    buffers: Vec<MemoryBuffer>,
    dispatches: u64,
}

/// A buffer the card reads or writes, by its place in `Card::buffers`.
#[derive(Clone, Copy)]
struct Buffer {
    index: usize,
    va: u64,
    bytes: usize,
}

impl Card {
    fn open() -> io::Result<Self> {
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(
            &context,
            super::graph_program::GRAPH_CODE_BYTES,
            MemoryKind::DeviceCode,
        )?;
        code.zero()?;
        let mut descriptors = [0_u64; GraphKernel::COUNT];
        for program in GraphKernel::ALL {
            let module = program
                .build(Emitter::gfx1201())
                .map_err(|error| io::Error::other(format!("{program:?}: {error:?}")))?;
            let base = GRAPH_MODULE_BYTES * program.index() as u64;
            code.write(base as usize, &module.image)?;
            descriptors[program.index()] = code.va() + base + module.descriptor_offset;
        }
        let mut kernargs = MemoryBuffer::allocate(&context, 4_096, MemoryKind::DeviceData)?;
        kernargs.zero()?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        Ok(Self {
            context,
            queue,
            signal,
            _code: code,
            kernargs,
            descriptors,
            buffers: Vec::new(),
            dispatches: 0,
        })
    }

    fn upload(&mut self, bytes: &[u8]) -> io::Result<Buffer> {
        let size = (bytes.len().max(4) as u64).div_ceil(4_096) * 4_096;
        let mut buffer = MemoryBuffer::allocate(&self.context, size, MemoryKind::DeviceData)?;
        buffer.zero()?;
        buffer.write(0, bytes)?;
        let handle = Buffer {
            index: self.buffers.len(),
            va: buffer.va(),
            bytes: bytes.len(),
        };
        self.buffers.push(buffer);
        Ok(handle)
    }

    /// A destination in pinned host memory (the kind of a graph's output staging), filled with the
    /// pattern [`Self::output`] writes.
    fn host_output(&mut self, bytes: usize) -> io::Result<Buffer> {
        let size = (bytes.max(4) as u64).div_ceil(4_096) * 4_096;
        let mut buffer = MemoryBuffer::allocate(&self.context, size, MemoryKind::HostData)?;
        let pattern: Vec<u8> = (0..bytes)
            .map(|at| [0xde, 0xad, 0xbe, 0x7f][at % 4])
            .collect();
        buffer.write(0, &pattern)?;
        let handle = Buffer {
            index: self.buffers.len(),
            va: buffer.va(),
            bytes,
        };
        self.buffers.push(buffer);
        Ok(handle)
    }

    /// A destination, filled with a pattern no program writes, so an element left unwritten is
    /// seen as a difference rather than read as a zero.
    fn output(&mut self, bytes: usize) -> io::Result<Buffer> {
        let pattern: Vec<u8> = (0..bytes)
            .map(|at| [0xde, 0xad, 0xbe, 0x7f][at % 4])
            .collect();
        self.upload(&pattern)
    }

    fn read(&self, buffer: Buffer) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0_u8; buffer.bytes];
        self.buffers[buffer.index].read(0, &mut bytes)?;
        Ok(bytes)
    }

    fn release(&mut self) {
        self.buffers.clear();
    }

    /// One dispatch, alone in its submission, waited for.
    fn run(&mut self, program: GraphKernel, workgroups: u32, kernarg: &[u8]) -> io::Result<()> {
        assert_eq!(kernarg.len(), usize::from(program.kernarg_bytes()));
        self.kernargs.write(0, kernarg)?;
        self.signal.arm()?;
        let threads = program.threads();
        let packet = KernelDispatchPacket::new(
            [threads, 1, 1],
            [workgroups * u32::from(threads), 1, 1],
            self.descriptors[program.index()],
            self.kernargs.va(),
            self.signal.va(),
        )
        .map_err(|error| io::Error::other(format!("packet: {error:?}")))?;
        let mut packet = packet.with_fence_scopes(FenceScope::System, FenceScope::System);
        packet.group_segment_size = program.group_segment();
        let submitted = self.queue.publish_deferred(packet)?;
        self.queue.commit_deferred(submitted)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(60))
            .map_err(|error| io::Error::other(format!("{program:?}: {error}")))?;
        self.dispatches += 1;
        Ok(())
    }
}

impl Card {
    /// **The card time of one dispatch**, in microseconds: `reps` copies published as one batch, each
    /// with the barrier bit (so they run one after another), the completion signal on the last, the
    /// wall time of the batch divided by `reps`; a warm-up batch, then the best of five.
    fn time(
        &mut self,
        program: GraphKernel,
        workgroups: u32,
        kernarg: &[u8],
        reps: u32,
    ) -> io::Result<f64> {
        self.kernargs.write(0, kernarg)?;
        let threads = program.threads();
        let batch = |card: &mut Self| -> io::Result<Duration> {
            card.signal.arm()?;
            let started = std::time::Instant::now();
            let mut last = 0;
            for rep in 0..reps {
                let signal = if rep + 1 == reps { card.signal.va() } else { 0 };
                let mut packet = KernelDispatchPacket::new(
                    [threads, 1, 1],
                    [workgroups * u32::from(threads), 1, 1],
                    card.descriptors[program.index()],
                    card.kernargs.va(),
                    signal,
                )
                .map_err(|error| io::Error::other(format!("packet: {error:?}")))?
                .with_fence_scopes(FenceScope::Agent, FenceScope::Agent);
                packet.group_segment_size = program.group_segment();
                last = card.queue.publish_deferred(packet)?;
            }
            card.queue.commit_deferred(last)?;
            card.queue
                .wait_completion(&card.signal, last, Duration::from_secs(60))
                .map_err(|error| io::Error::other(format!("{program:?}: {error}")))?;
            Ok(started.elapsed())
        };
        batch(self)?;
        let mut best = Duration::MAX;
        for _ in 0..5 {
            best = best.min(batch(self)?);
        }
        self.dispatches += u64::from(reps) * 6;
        Ok(best.as_secs_f64() * 1e6 / f64::from(reps))
    }
}

// ---- values ------------------------------------------------------------------------------------

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The worst error of one comparison, against the bound the class gives it: `ratio` is
/// `|y − y_ref| / bound` (≤ 1 passes), `ulps` the largest distance in ulps (Sigmoid only).
#[derive(Default, Clone)]
struct Verdict {
    /// The first few failing elements, as `index: got want`.
    detail: Vec<String>,
    /// Elements equal to the reference bit for bit (NaN-aware).
    identical: usize,
    elements: usize,
    failures: usize,
    worst_ratio: f64,
    worst_error: f64,
    worst_ulps: u64,
    flushed: usize,
}

impl Verdict {
    fn passed(&self) -> bool {
        self.failures == 0
    }

    fn line(&self, case: &str, program: GraphKernel, class: &str) -> String {
        format!(
            "s6-amd-1 {case} {program:?} class={class} elements={} identical={} failures={} worst_error={:.3e} worst_ratio={:.3e} worst_ulps={} flushed={}{}",
            self.elements,
            self.identical,
            self.failures,
            self.worst_error,
            self.worst_ratio,
            self.worst_ulps,
            self.flushed,
            if self.detail.is_empty() {
                String::new()
            } else {
                format!(" first={:?}", self.detail)
            }
        )
    }

    fn fail(&mut self, index: usize, got: f32, want: f32) {
        self.failures += 1;
        if self.detail.len() < 4 {
            self.detail.push(format!(
                "{index}: {got:e} ({:#010x}) want {want:e} ({:#010x})",
                got.to_bits(),
                want.to_bits()
            ));
        }
    }
}

fn same(y: f32, r: f32) -> bool {
    (y.is_nan() && r.is_nan()) || y.to_bits() == r.to_bits()
}

fn exact(got: &[f32], want: &[f32]) -> Verdict {
    let mut verdict = Verdict {
        elements: want.len(),
        ..Verdict::default()
    };
    assert_eq!(got.len(), want.len());
    for (index, (&y, &r)) in got.iter().zip(want).enumerate() {
        verdict.identical += usize::from(same(y, r));
        if !same(y, r) {
            verdict.fail(index, y, r);
            verdict.worst_error = verdict.worst_error.max(f64::from((y - r).abs()));
        }
    }
    verdict
}

/// The spacing of binary32 at `|value|`: `2⁻¹⁴⁹` below the normal range.
fn ulp(value: f32) -> f64 {
    let magnitude = value.abs();
    if magnitude < f32::MIN_POSITIVE {
        return 2_f64.powi(-149);
    }
    let next = f32::from_bits(magnitude.to_bits() + 1);
    f64::from(next) - f64::from(magnitude)
}

fn ulps_apart(a: f32, b: f32) -> u64 {
    let key = |value: f32| {
        let bits = value.to_bits() as i64;
        if bits < 0 {
            i64::from(i32::MIN) - bits
        } else {
            bits
        }
    };
    key(a).abs_diff(key(b))
}

/// `ulp4-or-flush`.
fn ulp4_or_flush(got: &[f32], want: &[f32]) -> Verdict {
    let mut verdict = Verdict {
        elements: want.len(),
        ..Verdict::default()
    };
    for (index, (&y, &r)) in got.iter().zip(want).enumerate() {
        verdict.identical += usize::from(same(y, r));
        if r.is_nan() || y.is_nan() {
            if !(r.is_nan() && y.is_nan()) {
                verdict.fail(index, y, r);
            }
            continue;
        }
        if y == 0.0 && f64::from(r.abs()) < 2_f64.powi(-126) {
            if y.to_bits() != r.to_bits() {
                verdict.flushed += 1;
            }
            continue;
        }
        let error = (f64::from(y) - f64::from(r)).abs();
        let bound = 4.0 * ulp(r);
        verdict.worst_error = verdict.worst_error.max(error);
        verdict.worst_ratio = verdict.worst_ratio.max(error / bound);
        verdict.worst_ulps = verdict.worst_ulps.max(ulps_apart(y, r));
        let within = error <= bound;
        if !within {
            verdict.fail(index, y, r);
        }
    }
    verdict
}

/// `dot-bound`: the element's own bound from its own products, in binary64.
fn dot_bound(got: &[f32], want: &[f32], bounds: &[(f64, f64)], n: u64) -> Verdict {
    let u = 2_f64.powi(-24);
    let nu = n as f64 * u;
    let gamma = nu / (1.0 - nu);
    let floor = 2.0 * n as f64 * 2_f64.powi(-149);
    let mut verdict = Verdict {
        elements: want.len(),
        ..Verdict::default()
    };
    for (index, ((&y, &r), &(products, bias))) in got.iter().zip(want).zip(bounds).enumerate() {
        verdict.identical += usize::from(same(y, r));
        if !r.is_finite() {
            if !same(y, r) {
                verdict.fail(index, y, r);
            }
            continue;
        }
        if !y.is_finite() {
            verdict.fail(index, y, r);
            continue;
        }
        let bound = 2.0 * gamma * (products + bias) + floor;
        let error = (f64::from(y) - f64::from(r)).abs();
        verdict.worst_error = verdict.worst_error.max(error);
        verdict.worst_ratio = verdict.worst_ratio.max(error / bound);
        let within = error <= bound;
        if !within {
            verdict.fail(index, y, r);
        }
    }
    verdict
}

// ---- Conv on the card and its bound ------------------------------------------------------------

struct Conv<'a> {
    x: &'a [f32],
    x_dims: [u64; 4],
    w: &'a [f32],
    w_dims: [u64; 4],
    bias: Option<&'a [f32]>,
    shape: GraphConvShape,
    relu: bool,
}

impl Conv<'_> {
    /// Per output element, `Σ|x·w|` over its kernel positions (padding `x = 0`) and `|b|`, in
    /// binary64; the products of two binary32 values are exact there.
    fn bounds(&self, out_dims: [u64; 4]) -> Vec<(f64, f64)> {
        let [n, c, h, w] = self.x_dims.map(|e| e as i64);
        let [m, cg, kh, kw] = self.w_dims.map(|e| e as i64);
        let [_, _, ho, wo] = out_dims.map(|e| e as i64);
        let g = self.shape.group as i64;
        let [pt, pl, _, _] = self.shape.pads.map(|e| e as i64);
        let [sh, sw] = self.shape.strides.map(|e| e as i64);
        let mut out = Vec::with_capacity((n * m * ho * wo) as usize);
        for batch in 0..n {
            for channel in 0..m {
                let first = channel / (m / g) * cg;
                for oh in 0..ho {
                    for ow in 0..wo {
                        let mut sum = 0.0_f64;
                        for k in 0..cg {
                            for i in 0..kh {
                                for j in 0..kw {
                                    let row = oh * sh - pt + i;
                                    let column = ow * sw - pl + j;
                                    let x = if row >= 0 && row < h && column >= 0 && column < w {
                                        self.x[(((batch * c + first + k) * h + row) * w + column)
                                            as usize]
                                    } else {
                                        0.0
                                    };
                                    let weight =
                                        self.w[(((channel * cg + k) * kh + i) * kw + j) as usize];
                                    sum += (f64::from(x) * f64::from(weight)).abs();
                                }
                            }
                        }
                        let bias = self
                            .bias
                            .map_or(0.0, |bias| f64::from(bias[channel as usize]).abs());
                        out.push((sum, bias));
                    }
                }
            }
        }
        out
    }

    fn reference(&self) -> (Vec<f32>, [u64; 4]) {
        let params = tenta_reference::onnx::Conv2d {
            group: self.shape.group as i64,
            kernel: self.shape.kernel.map(|e| e as i64),
            pads: self.shape.pads.map(|e| e as i64),
            strides: self.shape.strides.map(|e| e as i64),
        };
        let (mut y, dims) = tenta_reference::onnx::conv2d_f32(
            self.x,
            &self.x_dims,
            self.w,
            &self.w_dims,
            self.bias,
            &params,
        )
        .expect("the reference runs the Conv");
        if self.relu {
            y = tenta_reference::onnx::relu_f32(&y);
        }
        (y, dims.try_into().expect("rank four"))
    }

    fn on_card(&self, card: &mut Card, program: GraphKernel) -> io::Result<(Vec<f32>, [u64; 4])> {
        let x = card.upload(&bytes_of(self.x))?;
        let w = card.upload(&bytes_of(self.w))?;
        let bias = match self.bias {
            Some(bias) => Some(card.upload(&bytes_of(bias))?),
            None => None,
        };
        let probe = ConvArguments::new(
            program,
            0,
            x.va,
            w.va,
            bias.map(|b| b.va),
            self.relu,
            &self.x_dims,
            &self.w_dims,
            self.shape,
        )
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
        let count: u64 = probe.out_dims().iter().product();
        let dst = card.output(count as usize * 4)?;
        let arguments = probe.with_dst(dst.va);
        let kernarg = arguments.kernarg();
        card.run(program, arguments.workgroups(), &kernarg)?;
        Ok((floats(&card.read(dst)?), arguments.out_dims()))
    }

    /// Every program that admits the shape, each against the reference under `dot-bound`.
    fn check(&self, card: &mut Card, label: &str) -> Vec<String> {
        let (want, out_dims) = self.reference();
        let bounds = self.bounds(out_dims);
        let n = self.w_dims[1] * self.w_dims[2] * self.w_dims[3] + 1;
        let mut lines = Vec::new();
        for program in [
            GraphKernel::ConvDirect,
            GraphKernel::ConvPointwise,
            GraphKernel::ConvDepthwise3,
        ] {
            if !self.shape.admits(program, &self.x_dims, &self.w_dims) {
                continue;
            }
            let (got, dims) = self.on_card(card, program).expect("the Conv runs");
            assert_eq!(dims, out_dims, "{label} {program:?}: shape");
            let verdict = dot_bound(&got, &want, &bounds, n);
            let line = verdict.line(label, program, "dot-bound");
            println!("{line}");
            assert!(verdict.passed(), "{line}");
            lines.push(line);
            card.release();
        }
        lines
    }
}

// ---- the gather family and the rest ------------------------------------------------------------

fn gather_on_card(
    card: &mut Card,
    program: GraphKernel,
    sources: &[&[f32]],
    geometry: &GatherGeometry,
    flags: u32,
) -> io::Result<Vec<f32>> {
    let mut addresses = [0_u64; 2];
    for (slot, source) in sources.iter().enumerate() {
        addresses[slot] = card.upload(&bytes_of(source))?.va;
    }
    let block = geometry
        .encode()
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let block = card.upload(&block)?;
    let dst = card.output(geometry.count() as usize * 4)?;
    let arguments = GatherArguments::new(program, dst.va, addresses, block.va, geometry, flags)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(program, arguments.workgroups(), &arguments.kernarg())?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn unary_on_card(card: &mut Card, x: &[f32], operation: UnaryOperation) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output(x.len() * 4)?;
    let arguments = UnaryArguments::new(dst.va, src.va, x.len() as u64, operation)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Unary,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn maxpool_on_card(
    card: &mut Card,
    x: &[f32],
    dims: &[u64],
    shape: GraphPoolShape,
) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let probe = PoolArguments::new(0, src.va, dims, shape)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let dst = card.output(probe.count() as usize * 4)?;
    let arguments = probe.with_dst(dst.va);
    let kernarg = arguments.kernarg();
    card.run(GraphKernel::MaxPool, arguments.workgroups(), &kernarg)?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn report(line: String, verdict: &Verdict) -> String {
    println!("{line}");
    assert!(verdict.passed(), "{line}");
    line
}

// ---- the S3 corpus -----------------------------------------------------------------------------

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/reference/tests/fixtures/s3-onnx")
}

fn read(relative: &str) -> Vec<u8> {
    std::fs::read(fixtures().join(relative)).unwrap_or_else(|error| panic!("{relative}: {error}"))
}

/// The `onnx-graph` v1 profile, read from the conformance head's embedded manifest, as the
/// reference's own controls read it.
fn profile() -> ProfileDescriptor {
    const MAGIC: &[u8] = b"tentaforge-execution-manifest/2";
    let head = read("conformance/onnx-graph-conformance.head");
    let at = head
        .windows(MAGIC.len())
        .position(|window| window == MAGIC)
        .expect("embedded manifest");
    let length = u64::from_le_bytes(head[at - 8..at].try_into().expect("length")) as usize;
    ExecutionManifest::decode(&head[at..at + length])
        .expect("manifest")
        .profile
}

/// The 52 case names, in the goldens' order.
fn case_names() -> Vec<String> {
    let text = String::from_utf8(read("s3-goldens.txt")).expect("utf-8");
    text.lines()
        .filter(|line| line.starts_with("case "))
        .map(|line| line.split_whitespace().nth(1).expect("name").to_owned())
        .collect()
}

/// One decoded case: its single node, its operand values, the reference's output.
struct Case {
    name: String,
    head: OnnxGraphHead,
    operands: Vec<(Vec<f32>, Vec<u64>, u32)>,
    output: ReferenceTensor,
}

fn value_dims(head: &OnnxGraphHead, value: usize) -> Vec<u64> {
    head.values[value]
        .dimensions
        .iter()
        .map(|dimension| match dimension {
            OnnxGraphDimension::Static(extent) => *extent,
            other => panic!("a case value has a symbolic dimension {other:?}"),
        })
        .collect()
}

fn load_case(name: &str, profile: &ProfileDescriptor) -> Case {
    let bytes = read(&format!("cases/{name}.head"));
    let head = decode_onnx_graph_head(&bytes, profile, &OnnxGraphParseLimits::FIXED)
        .expect("the case head decodes")
        .0;
    let inputs: Vec<ReferenceTensor> = head
        .inputs
        .iter()
        .enumerate()
        .map(|(k, row)| ReferenceTensor {
            dtype: row.dtype,
            dims: row.max[..row.rank as usize].to_vec(),
            bytes: read(&format!("cases/{name}.in{k}")),
        })
        .collect();
    let weights: Vec<Vec<u8>> = (0..head.weight_count)
        .map(|k| read(&format!("cases/{name}.w{k}")))
        .collect();
    let borrowed: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let mut outputs = run_onnx_graph(&head, &borrowed, &inputs).expect("the reference runs");
    assert_eq!(outputs.len(), 1, "{name}: one output");
    let output = outputs.remove(0);
    // The reference is the oracle's golden bit for bit (its own control C3); held here too, so a
    // wrong fixture path cannot stand in for the corpus.
    let golden = read(&format!("cases/{name}.out0"));
    if output.dtype == DTYPE_F32 {
        assert!(
            floats(&output.bytes)
                .iter()
                .zip(floats(&golden))
                .all(|(a, b)| same(*a, b)),
            "{name}: the reference is not the golden"
        );
    }
    assert_eq!(head.nodes.len(), 1, "{name}: a single-node head");
    let node = &head.nodes[0];
    let input_count = head.input_count as usize;
    let operands = node
        .operands
        .iter()
        .map(|&value| {
            let value = value as usize;
            let dtype = head.values[value].dtype;
            let (bytes, dims) = if value < input_count {
                (inputs[value].bytes.clone(), inputs[value].dims.clone())
            } else {
                (
                    weights[value - input_count].clone(),
                    value_dims(&head, value),
                )
            };
            let data = if dtype == DTYPE_F32 {
                floats(&bytes)
            } else {
                Vec::new()
            };
            (data, dims, dtype)
        })
        .collect();
    Case {
        name: name.to_owned(),
        head,
        operands,
        output,
    }
}

fn ints(field: &OnnxGraphField) -> Vec<i64> {
    match field {
        OnnxGraphField::Ints(values) => values.clone(),
        other => panic!("expected Ints, found {other:?}"),
    }
}

fn unsigned<const N: usize>(values: &[i64]) -> [u64; N] {
    <[i64; N]>::try_from(values)
        .expect("arity")
        .map(|value| u64::try_from(value).expect("non-negative"))
}

/// Runs one f32 case on every program that realizes its node, and answers the printed lines.
fn run_case(card: &mut Card, case: &Case) -> Vec<String> {
    let node = &case.head.nodes[0];
    let operation = &case.head.operations[node.operation as usize].name;
    let fields = &case.head.records[node.record as usize].fields;
    let want = floats(&case.output.bytes);
    let name = case.name.as_str();
    let operand = |k: usize| &case.operands[k];
    match operation.as_str() {
        "Conv" => {
            let group = match &fields[2] {
                OnnxGraphField::Int(group) => *group as u64,
                other => panic!("{name}: group {other:?}"),
            };
            let shape = GraphConvShape {
                group,
                kernel: unsigned(&ints(&fields[3])),
                pads: unsigned(&ints(&fields[4])),
                strides: unsigned(&ints(&fields[5])),
                dilations: [1, 1],
            };
            let (x, x_dims, _) = operand(0);
            let (w, w_dims, _) = operand(1);
            let conv = Conv {
                x,
                x_dims: x_dims.as_slice().try_into().expect("NCHW"),
                w,
                w_dims: w_dims.as_slice().try_into().expect("MCKK"),
                bias: case.operands.get(2).map(|(b, _, _)| b.as_slice()),
                shape,
                relu: false,
            };
            let (reference, _) = conv.reference();
            assert!(reference.iter().zip(&want).all(|(a, b)| same(*a, *b)));
            conv.check(card, name)
        }
        "MaxPool" => {
            let shape = GraphPoolShape {
                kernel: unsigned(&ints(&fields[3])),
                pads: unsigned(&ints(&fields[4])),
                strides: unsigned(&ints(&fields[6])),
            };
            let (x, dims, _) = operand(0);
            let got = maxpool_on_card(card, x, dims, shape).expect("MaxPool runs");
            let verdict = exact(&got, &want);
            vec![report(
                verdict.line(name, GraphKernel::MaxPool, "exact"),
                &verdict,
            )]
        }
        "Resize" => {
            let scales: Vec<f32> = match &fields[7] {
                OnnxGraphField::Floats(bits) => bits.iter().map(|b| f32::from_bits(*b)).collect(),
                other => panic!("{name}: scales {other:?}"),
            };
            let (x, dims, _) = operand(0);
            let geometry = GatherGeometry::resize(dims, &scales).expect("geometry");
            assert_eq!(case.output.dims.iter().product::<u64>(), geometry.count());
            let got = gather_on_card(card, GraphKernel::ResizeNearest, &[x], &geometry, 0)
                .expect("Resize runs");
            let verdict = exact(&got, &want);
            vec![report(
                verdict.line(name, GraphKernel::ResizeNearest, "exact"),
                &verdict,
            )]
        }
        "Add" => {
            let (a, a_dims, _) = operand(0);
            let (b, b_dims, _) = operand(1);
            let geometry = GatherGeometry::broadcast(a_dims, b_dims).expect("geometry");
            let got =
                gather_on_card(card, GraphKernel::Add, &[a, b], &geometry, 0).expect("Add runs");
            let verdict = exact(&got, &want);
            vec![report(
                verdict.line(name, GraphKernel::Add, "exact"),
                &verdict,
            )]
        }
        "Relu" => {
            let (x, _, _) = operand(0);
            let got = unary_on_card(card, x, UnaryOperation::Relu).expect("Relu runs");
            let verdict = exact(&got, &want);
            vec![report(
                verdict.line(name, GraphKernel::Unary, "exact"),
                &verdict,
            )]
        }
        "Sigmoid" => {
            let (x, _, _) = operand(0);
            let got = unary_on_card(card, x, UnaryOperation::Sigmoid).expect("Sigmoid runs");
            let unary = ulp4_or_flush(&got, &want);
            let mut lines = vec![report(
                unary.line(name, GraphKernel::Unary, "ulp4-or-flush"),
                &unary,
            )];
            // The F3 epilogue is the same sequence in the copy: held to the same class, and to
            // the standalone program bit for bit.
            let geometry = GatherGeometry::contiguous(x.len() as u64).expect("geometry");
            let fused = gather_on_card(
                card,
                GraphKernel::CopyStrided,
                &[x],
                &geometry,
                GRAPH_COPY_SIGMOID,
            )
            .expect("the F3 copy runs");
            let copy = ulp4_or_flush(&fused, &want);
            lines.push(report(
                copy.line(name, GraphKernel::CopyStrided, "ulp4-or-flush"),
                &copy,
            ));
            assert!(
                fused.iter().zip(&got).all(|(a, b)| same(*a, *b)),
                "{name}: the F3 epilogue is not the standalone Sigmoid"
            );
            lines
        }
        "Transpose" => {
            let perm: Vec<usize> = ints(&fields[0]).iter().map(|&a| a as usize).collect();
            let (x, dims, _) = operand(0);
            let geometry = GatherGeometry::transpose(dims, &perm).expect("geometry");
            let got = gather_on_card(card, GraphKernel::CopyStrided, &[x], &geometry, 0)
                .expect("Transpose runs");
            let verdict = exact(&got, &want);
            vec![report(
                verdict.line(name, GraphKernel::CopyStrided, "exact"),
                &verdict,
            )]
        }
        "Reshape" | "Identity" => {
            let (x, _, _) = operand(0);
            let geometry = GatherGeometry::contiguous(x.len() as u64).expect("geometry");
            let got = gather_on_card(card, GraphKernel::CopyStrided, &[x], &geometry, 0)
                .expect("the copy runs");
            let verdict = exact(&got, &want);
            vec![report(
                verdict.line(name, GraphKernel::CopyStrided, "exact"),
                &verdict,
            )]
        }
        other => panic!("{name}: no graph program realizes {other}"),
    }
}

/// **C2 (the f32 half)**: the 41 f32 cases of the S3 corpus through every graph program that
/// realizes their node, under their entry's class. The 11 integer cases are named and counted:
/// the graph programs are f32 only (decision S6-5), and their `DtypeNotRealized` refusal at load
/// belongs to the group-21 slice (S6-AMD-2).
#[test]
#[ignore = "opens /dev/kfd"]
fn c2_the_f32_corpus_on_the_card() {
    let profile = profile();
    let names = case_names();
    assert_eq!(names.len(), 52);
    let mut card = Card::open().expect("the card opens");
    let mut integer = Vec::new();
    let mut lines = Vec::new();
    for name in &names {
        let case = load_case(name, &profile);
        let dtypes_f32 = case.output.dtype == DTYPE_F32
            && case
                .operands
                .iter()
                .all(|(_, _, dtype)| *dtype == DTYPE_F32);
        if !dtypes_f32 {
            integer.push(name.clone());
            continue;
        }
        lines.extend(run_case(&mut card, &case));
    }
    integer.sort();
    assert_eq!(
        integer,
        [
            "add06_int32_wraps",
            "add07_int64_wraps",
            "identity02_int64",
            "identity03_uint8",
            "reshape03_int32",
            "reshape04_uint8",
            "resize04_uint8",
            "resize05_int32",
            "resize06_int64",
            "transpose05_uint8",
            "transpose06_int64",
        ],
        "the eleven integer cases the packet names, and no other"
    );
    println!(
        "s6-amd-1 c2 f32_cases={} integer_cases={} lines={} dispatches={}",
        names.len() - integer.len(),
        integer.len(),
        lines.len(),
        card.dispatches
    );
    assert_eq!(names.len() - integer.len(), 41);
}

// ---- C20: subnormals ---------------------------------------------------------------------------

/// **C20**: add, multiply, compare and select on subnormal operands, through the graph programs
/// themselves (so it is their descriptors' mode that is probed). AMD must preserve: every result
/// is the IEEE one, subnormal results included.
#[test]
#[ignore = "opens /dev/kfd"]
fn c20_the_graph_programs_preserve_subnormals() {
    let mut card = Card::open().expect("the card opens");
    let tiny = f32::from_bits(1); // 2^-149
    let small = f32::from_bits(0x0040_0000); // 2^-127
    let near = f32::from_bits(0x007f_ffff); // largest subnormal
    // Add: subnormal + subnormal, subnormal + normal that lands subnormal, a carry into normal.
    let a = [tiny, small, near, -tiny, f32::MIN_POSITIVE, near];
    let b = [tiny, small, tiny, tiny, -tiny, -near];
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let geometry = GatherGeometry::broadcast(&[6], &[6]).expect("geometry");
    let got = gather_on_card(&mut card, GraphKernel::Add, &[&a, &b], &geometry, 0).expect("Add");
    let add = exact(&got, &want);
    println!(
        "s6-amd-1 c20 add {} {:?}",
        if add.passed() { "preserve" } else { "FLUSH" },
        got
    );
    // Multiply: a 1x1 Conv by 0.5 and by 3, no bias, so the result is one rounded product.
    let x = [small, near, tiny * 4.0, -small, 1.0e-38, 2.0e-39];
    let w = [0.5_f32, 3.0];
    let conv = Conv {
        x: &x,
        x_dims: [1, 1, 1, 6],
        w: &w,
        w_dims: [2, 1, 1, 1],
        bias: None,
        shape: GraphConvShape {
            group: 1,
            kernel: [1, 1],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        },
        relu: false,
    };
    let (want, _) = conv.reference();
    let (got, _) = conv
        .on_card(&mut card, GraphKernel::ConvPointwise)
        .expect("Conv");
    card.release();
    let multiply = exact(&got, &want);
    println!(
        "s6-amd-1 c20 multiply {} {:?}",
        if multiply.passed() {
            "preserve"
        } else {
            "FLUSH"
        },
        got
    );
    // Compare and select: MaxPool over subnormals of both signs, and Relu.
    let x = [-tiny, tiny, -near, small, 0.0, -0.0, tiny, -tiny];
    let got = maxpool_on_card(
        &mut card,
        &x,
        &[1, 1, 2, 4],
        GraphPoolShape {
            kernel: [1, 2],
            pads: [0; 4],
            strides: [1, 2],
        },
    )
    .expect("MaxPool");
    let want = [tiny, small, 0.0, tiny];
    let compare = exact(&got, &want);
    println!(
        "s6-amd-1 c20 compare {} {:?}",
        if compare.passed() {
            "preserve"
        } else {
            "FLUSH"
        },
        got
    );
    let got = unary_on_card(&mut card, &x, UnaryOperation::Relu).expect("Relu");
    let want = tenta_reference::onnx::relu_f32(&x);
    let select = exact(&got, &want);
    println!(
        "s6-amd-1 c20 select {} {:?}",
        if select.passed() { "preserve" } else { "FLUSH" },
        got
    );
    assert!(add.passed() && multiply.passed() && compare.passed() && select.passed());
}

// ---- Sigmoid, densely --------------------------------------------------------------------------

/// The Sigmoid sequence over every 64th binary32 value of `[−110, 110]` and the specials, against
/// the reference under `ulp4-or-flush`, standalone and as the F3 epilogue. A wider net than C2's
/// 2,001-point `sigmoid03_sweep`, for the two guards the AMD realization adds (see
/// `graph_common::sigmoid` in kernel-forge).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_sigmoid_holds_its_class_over_a_dense_sweep() {
    let mut card = Card::open().expect("the card opens");
    let mut x: Vec<f32> = Vec::new();
    for sign in [0_u32, 0x8000_0000] {
        let mut bits = 0_u32;
        while f32::from_bits(bits) <= 110.0 {
            x.push(f32::from_bits(bits | sign));
            bits += 64;
        }
    }
    x.extend([
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::MAX,
        f32::MIN,
        256.0,
        -256.0,
        88.72,
        -88.72,
        -103.97,
        -104.0,
        -87.33,
        f32::from_bits(1),
    ]);
    let want = tenta_reference::onnx::sigmoid_f32(&x);
    let got = unary_on_card(&mut card, &x, UnaryOperation::Sigmoid).expect("Sigmoid");
    let verdict = ulp4_or_flush(&got, &want);
    report(
        verdict.line("sigmoid_dense_sweep", GraphKernel::Unary, "ulp4-or-flush"),
        &verdict,
    );
    let geometry = GatherGeometry::contiguous(x.len() as u64).expect("geometry");
    let fused = gather_on_card(
        &mut card,
        GraphKernel::CopyStrided,
        &[&x],
        &geometry,
        GRAPH_COPY_SIGMOID,
    )
    .expect("F3 copy");
    assert!(fused.iter().zip(&got).all(|(a, b)| same(*a, *b)));
    let histogram = {
        let mut counts = [0_usize; 6];
        for (&y, &r) in got.iter().zip(&want) {
            if y.is_finite() && r.is_finite() && !(y == 0.0 && r.abs() < f32::MIN_POSITIVE) {
                counts[(ulps_apart(y, r) as usize).min(5)] += 1;
            }
        }
        counts
    };
    println!("s6-amd-1 sigmoid ulp histogram 0..4,5+ = {histogram:?}");
}

// ---- YuNet's own shapes ------------------------------------------------------------------------

/// SplitMix64, the corpus's generator, for the shape sweeps.
fn generator(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as i64 - (1 << 23)) as f32 / 8_388_608.0 * scale
        })
        .collect()
}

/// Every Conv class YuNet has (S6 packet §2), at its own shapes and with channel tails, batch and
/// groups the corpus does not reach; with and without bias and the F1 Relu.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_conv_programs_hold_dot_bound_on_yunets_shapes() {
    let mut card = Card::open().expect("the card opens");
    // (label, x dims, w dims, group, kernel, pads, strides, bias, relu)
    #[allow(clippy::type_complexity)]
    let shapes: &[(
        &str,
        [u64; 4],
        [u64; 4],
        u64,
        [u64; 2],
        [u64; 4],
        [u64; 2],
        bool,
        bool,
    )] = &[
        (
            "stem",
            [1, 3, 640, 640],
            [16, 3, 3, 3],
            1,
            [3, 3],
            [1; 4],
            [2, 2],
            true,
            true,
        ),
        (
            "pw_16_64_160",
            [1, 16, 160, 160],
            [64, 16, 1, 1],
            1,
            [1, 1],
            [0; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "pw_64_64_40",
            [1, 64, 40, 40],
            [64, 64, 1, 1],
            1,
            [1, 1],
            [0; 4],
            [1, 1],
            true,
            true,
        ),
        (
            "pw_64_10_20",
            [1, 64, 20, 20],
            [10, 64, 1, 1],
            1,
            [1, 1],
            [0; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "pw_64_4_80",
            [1, 64, 80, 80],
            [4, 64, 1, 1],
            1,
            [1, 1],
            [0; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "pw_64_1_40",
            [1, 64, 40, 40],
            [1, 64, 1, 1],
            1,
            [1, 1],
            [0; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "pw_tail_37",
            [2, 5, 17, 13],
            [37, 5, 1, 1],
            1,
            [1, 1],
            [0; 4],
            [1, 1],
            false,
            true,
        ),
        (
            "dw_64_80",
            [1, 64, 80, 80],
            [64, 1, 3, 3],
            64,
            [3, 3],
            [1; 4],
            [1, 1],
            true,
            true,
        ),
        (
            "dw_16_320",
            [1, 16, 320, 320],
            [16, 1, 3, 3],
            16,
            [3, 3],
            [1; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "dw_10_20",
            [1, 10, 20, 20],
            [10, 1, 3, 3],
            10,
            [3, 3],
            [1; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "dw_stride_2x1",
            [1, 8, 13, 10],
            [8, 1, 3, 3],
            8,
            [3, 3],
            [1, 1, 1, 1],
            [2, 1],
            true,
            true,
        ),
        (
            "dw_stride2",
            [2, 4, 15, 11],
            [4, 1, 3, 3],
            4,
            [3, 3],
            [1, 0, 1, 1],
            [2, 2],
            false,
            true,
        ),
        (
            "head_1x1_3x3",
            [1, 1, 80, 80],
            [1, 1, 3, 3],
            1,
            [3, 3],
            [1; 4],
            [1, 1],
            true,
            false,
        ),
        (
            "grouped_4",
            [1, 8, 9, 7],
            [20, 2, 2, 3],
            4,
            [2, 3],
            [0, 1, 1, 0],
            [1, 2],
            true,
            true,
        ),
        (
            "dense_tail",
            [1, 6, 12, 12],
            [17, 6, 3, 3],
            1,
            [3, 3],
            [1; 4],
            [1, 1],
            true,
            false,
        ),
    ];
    for (k, &(label, x_dims, w_dims, group, kernel, pads, strides, biased, relu)) in
        shapes.iter().enumerate()
    {
        let x = generator(
            1000 + k as u64,
            x_dims.iter().product::<u64>() as usize,
            4.0,
        );
        let w = generator(
            2000 + k as u64,
            w_dims.iter().product::<u64>() as usize,
            0.5,
        );
        let bias = generator(3000 + k as u64, w_dims[0] as usize, 1.0);
        let conv = Conv {
            x: &x,
            x_dims,
            w: &w,
            w_dims,
            bias: biased.then_some(bias.as_slice()),
            shape: GraphConvShape {
                group,
                kernel,
                pads,
                strides,
                dilations: [1, 1],
            },
            relu,
        };
        conv.check(&mut card, label);
    }
}

/// YuNet's MaxPool, Resize (and F2), Add, port copies (F3, with and without Sigmoid) at its own
/// shapes, each against the reference exactly (Sigmoid under its class).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gather_and_pool_programs_are_exact_on_yunets_shapes() {
    let mut card = Card::open().expect("the card opens");
    // MaxPool 2x2/2 from 320² down, the four YuNet sites (channels as YuNet's stages).
    for (k, (channels, side)) in [(16_u64, 320_u64), (64, 160), (64, 80), (64, 40)]
        .into_iter()
        .enumerate()
    {
        let dims = [1, channels, side, side];
        let mut x = generator(4000 + k as u64, (channels * side * side) as usize, 8.0);
        // NaN, −0/+0 ties and infinities in windows.
        x[5] = f32::NAN;
        x[0] = -0.0;
        x[1] = 0.0;
        x[side as usize] = -0.0;
        x[side as usize + 1] = 0.0;
        x[9] = f32::INFINITY;
        x[17] = f32::NEG_INFINITY;
        let shape = GraphPoolShape {
            kernel: [2, 2],
            pads: [0; 4],
            strides: [2, 2],
        };
        let got = maxpool_on_card(&mut card, &x, &dims, shape).expect("MaxPool");
        let (want, _) = tenta_reference::onnx::maxpool2d_f32(
            &x,
            &dims,
            &tenta_reference::onnx::Pool2d {
                kernel: [2, 2],
                pads: [0; 4],
                strides: [2, 2],
            },
        )
        .expect("reference");
        let verdict = exact(&got, &want);
        report(
            verdict.line(
                &format!("maxpool_{channels}x{side}"),
                GraphKernel::MaxPool,
                "exact",
            ),
            &verdict,
        );
    }
    // Resize ×2 standalone and F2 (Resize into Add), 64 × 20² → 40² and 64 × 40² → 80².
    for (k, side) in [20_u64, 40].into_iter().enumerate() {
        let small_dims = [1, 64, side, side];
        let big_dims = [1, 64, 2 * side, 2 * side];
        let small = generator(5000 + k as u64, (64 * side * side) as usize, 8.0);
        let skip = generator(6000 + k as u64, (64 * 4 * side * side) as usize, 8.0);
        let scales = [1.0_f32, 1.0, 2.0, 2.0];
        let (resized, dims) =
            tenta_reference::onnx::resize_nearest(&small, &small_dims, &scales).expect("reference");
        assert_eq!(dims, big_dims);
        let geometry = GatherGeometry::resize(&small_dims, &scales).expect("geometry");
        let got = gather_on_card(
            &mut card,
            GraphKernel::ResizeNearest,
            &[&small],
            &geometry,
            0,
        )
        .expect("Resize");
        let verdict = exact(&got, &resized);
        report(
            verdict.line(
                &format!("resize_64x{side}"),
                GraphKernel::ResizeNearest,
                "exact",
            ),
            &verdict,
        );
        let (sum, _) =
            tenta_reference::onnx::add(&resized, &big_dims, &skip, &big_dims).expect("reference");
        let geometry =
            GatherGeometry::resize_add(&small_dims, &scales, &big_dims).expect("geometry");
        let got = gather_on_card(&mut card, GraphKernel::Add, &[&small, &skip], &geometry, 0)
            .expect("F2");
        let verdict = exact(&got, &sum);
        report(
            verdict.line(
                &format!("f2_resize_add_64x{side}"),
                GraphKernel::Add,
                "exact",
            ),
            &verdict,
        );
        let geometry = GatherGeometry::broadcast(&big_dims, &big_dims).expect("geometry");
        let got = gather_on_card(
            &mut card,
            GraphKernel::Add,
            &[&resized, &skip],
            &geometry,
            0,
        )
        .expect("Add");
        let verdict = exact(&got, &sum);
        report(
            verdict.line(&format!("add_64x{}", 2 * side), GraphKernel::Add, "exact"),
            &verdict,
        );
    }
    // F3: each head map `[1, k, s, s]` transposed to `[1, s, s, k]` into the port, the score
    // heads (k = 1) with the Sigmoid.
    for (k, (channels, side)) in [(1_u64, 80_u64), (4, 80), (10, 40), (1, 20), (10, 20)]
        .into_iter()
        .enumerate()
    {
        let dims = [1, channels, side, side];
        let x = generator(7000 + k as u64, (channels * side * side) as usize, 16.0);
        let perm = [0_usize, 2, 3, 1];
        let (transposed, _) =
            tenta_reference::onnx::transpose(&x, &dims, &[0, 2, 3, 1]).expect("reference");
        let geometry = GatherGeometry::transpose(&dims, &perm).expect("geometry");
        let got =
            gather_on_card(&mut card, GraphKernel::CopyStrided, &[&x], &geometry, 0).expect("F3");
        let verdict = exact(&got, &transposed);
        report(
            verdict.line(
                &format!("f3_port_{channels}x{side}"),
                GraphKernel::CopyStrided,
                "exact",
            ),
            &verdict,
        );
        if channels == 1 {
            let want = tenta_reference::onnx::sigmoid_f32(&transposed);
            let got = gather_on_card(
                &mut card,
                GraphKernel::CopyStrided,
                &[&x],
                &geometry,
                GRAPH_COPY_SIGMOID,
            )
            .expect("F3 with Sigmoid");
            let verdict = ulp4_or_flush(&got, &want);
            report(
                verdict.line(
                    &format!("f3_port_sigmoid_{side}"),
                    GraphKernel::CopyStrided,
                    "ulp4-or-flush",
                ),
                &verdict,
            );
        }
    }
}

// ---- profile version 2: Mul, Slice, Concat against the CPU oracle -------------------------------

/// Values for the version 2 checks: SplitMix64 magnitudes over several binades, with planted NaNs
/// (two payloads), infinities, signed zeros, subnormals and the largest finite values, as NVIDIA's
/// `graph_kernel_check` plants them.
fn specials(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            match z % 97 {
                0 => f32::NAN,
                1 => f32::from_bits(0x7fc0_1234 | ((z >> 40) as u32 & 0x8000_0000)),
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => -0.0,
                5 => 0.0,
                6 => f32::from_bits(1 + (z >> 8) as u32 % 0x007f_ffff),
                7 => f32::MAX,
                8 => -f32::MAX,
                _ => {
                    let unit = ((z >> 40) as i64 - (1 << 23)) as f32 / 8_388_608.0;
                    unit * 2_f32.powi(((z >> 20) % 12) as i32 - 6)
                }
            }
        })
        .collect()
}

/// **Bit for bit**: `copies` asks every bit to agree, NaN payloads included (Slice and Concat
/// move elements); otherwise two NaNs agree whatever their payloads (Mul: binary32 says which
/// NaN an operation answers only up to its payload). Prints the line and answers it.
fn bit_for_bit(case: &str, program: GraphKernel, got: &[f32], want: &[u8], copies: bool) -> String {
    let want = floats(want);
    let mut verdict = Verdict {
        elements: want.len(),
        ..Verdict::default()
    };
    assert_eq!(got.len(), want.len(), "{case}");
    let mut payloads = 0_usize;
    let mut payload_pairs = std::collections::BTreeMap::<(u32, u32), usize>::new();
    for (index, (&y, &r)) in got.iter().zip(&want).enumerate() {
        let agree = if copies {
            y.to_bits() == r.to_bits()
        } else {
            same(y, r)
        };
        if y.to_bits() != r.to_bits() && y.is_nan() && r.is_nan() {
            payloads += 1;
            *payload_pairs.entry((y.to_bits(), r.to_bits())).or_default() += 1;
        }
        verdict.identical += usize::from(y.to_bits() == r.to_bits());
        if !agree {
            verdict.fail(index, y, r);
        }
    }
    let class = if copies { "bits" } else { "exact (NaN-aware)" };
    let pairs = if payload_pairs.is_empty() {
        String::new()
    } else {
        let listed: Vec<String> = payload_pairs
            .iter()
            .take(4)
            .map(|((got, want), n)| format!("{got:#010x}/{want:#010x}x{n}"))
            .collect();
        format!(" payload_pairs(got/want)={}", listed.join(","))
    };
    report(
        format!(
            "{} nan_payloads_differ={payloads}{pairs}",
            verdict.line(case, program, class)
        ),
        &verdict,
    )
}

/// The Concat of `operands` along `axis` on the card: one scatter copy an operand into the one
/// result, as a load runs it.
fn concat_on_card(
    card: &mut Card,
    operands: &[(Vec<f32>, Vec<u64>)],
    out_dims: &[u64],
    axis: usize,
) -> io::Result<Vec<f32>> {
    let total: u64 = out_dims.iter().product();
    let dst = card.output(total as usize * 4)?;
    let mut before = 0_u64;
    for (values, dims) in operands {
        let src = card.upload(&bytes_of(values))?;
        let (geometry, start) = GatherGeometry::concat_part(dims, out_dims, axis, before)
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
        let block = card.upload(
            &geometry
                .encode()
                .map_err(|error| io::Error::other(format!("{error:?}")))?,
        )?;
        let arguments = GatherArguments::new(
            GraphKernel::CopyStrided,
            dst.va + start * 4,
            [src.va, 0],
            block.va,
            &geometry,
            GRAPH_COPY_SCATTER,
        )
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
        card.run(
            GraphKernel::CopyStrided,
            arguments.workgroups(),
            &arguments.kernarg(),
        )?;
        before += dims[axis];
    }
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

/// **Profile version 2 on the card** (TF-P02-080): Mul through the Add program's multiply flag,
/// Slice through the strided copy's base offset and signed strides, Concat through its scatter,
/// each against the CPU backend's oracle kernels (`tenta_backend_cpu::graph_kernels`) bit for bit,
/// over random values with planted specials and the edge cases: a product that overflows, `−0 ·
/// +0`, a subnormal result, `0 · ∞`, NaN operands; negative steps, clamped and wrapped bounds;
/// one operand, the first and the last axis; the shapes SCRFD and YOLOX use.
#[test]
#[ignore = "opens /dev/kfd"]
fn version_two_programs_are_bit_equal_to_the_cpu_oracle() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let mut seed = 0x7f02_0000_u64;
    let mut next = |count: usize| {
        seed += 1;
        specials(seed, count)
    };
    let broadcast = |a: &[u64], b: &[u64]| -> Vec<u64> {
        let rank = a.len().max(b.len());
        (0..rank)
            .map(|i| {
                let at = |d: &[u64]| (i + d.len()).checked_sub(rank).map_or(1, |k| d[k]);
                at(a).max(at(b))
            })
            .collect()
    };
    // ---- Mul ----
    for (name, a_dims, b_dims) in [
        ("mul_same_shape", vec![2_u64, 3, 4, 5], vec![2_u64, 3, 4, 5]),
        ("mul_channel_scale", vec![1, 64, 80, 80], vec![1, 64, 1, 1]),
        ("mul_two_sided", vec![4, 1, 6], vec![1, 5, 1]),
        ("mul_rank_mismatch", vec![2, 3, 4, 5], vec![5]),
        ("mul_scalar", vec![3, 7, 11], vec![]),
        (
            "mul_silu_shape",
            vec![1, 48, 104, 104],
            vec![1, 48, 104, 104],
        ),
    ] {
        let mut a = next(a_dims.iter().product::<u64>() as usize);
        let mut b = next(b_dims.iter().product::<u64>() as usize);
        if a.len() > 5 && a.len() == b.len() {
            // an overflow, -0 * +0, a subnormal result, a product into the subnormals, 0 * inf
            for (k, (x, y)) in [
                (f32::MAX, 2.0),
                (-0.0, 0.0),
                (f32::MIN_POSITIVE, 0.25),
                (1e-45, 0.5),
                (0.0, f32::INFINITY),
                (f32::NAN, f32::NEG_INFINITY),
            ]
            .into_iter()
            .enumerate()
            {
                a[k] = x;
                b[k] = y;
            }
        }
        let out_dims = broadcast(&a_dims, &b_dims);
        let mut want = vec![0_u8; out_dims.iter().product::<u64>() as usize * 4];
        cpu::mul_f32(
            &bytes_of(&a),
            cpu::Dims::of(&a_dims).expect("dims"),
            &bytes_of(&b),
            cpu::Dims::of(&b_dims).expect("dims"),
            &mut want,
            cpu::Dims::of(&out_dims).expect("dims"),
        );
        let geometry = GatherGeometry::broadcast(&a_dims, &b_dims).expect("geometry");
        let got = gather_on_card(
            &mut card,
            GraphKernel::Add,
            &[&a, &b],
            &geometry,
            GRAPH_ADD_MUL,
        )
        .expect("Mul");
        bit_for_bit(name, GraphKernel::Add, &got, &want, false);
        // The same geometry without the flag is still Add-7, bit for bit.
        let got =
            gather_on_card(&mut card, GraphKernel::Add, &[&a, &b], &geometry, 0).expect("Add");
        let (sum, _) = tenta_reference::onnx::add(&a, &a_dims, &b, &b_dims).expect("reference");
        bit_for_bit(
            &format!("{name}_as_add"),
            GraphKernel::Add,
            &got,
            &bytes_of(&sum),
            false,
        );
    }
    // ---- Slice ----
    for (name, dims, selection) in [
        (
            "slice_step_1",
            vec![3_u64, 4, 6],
            vec![(2_usize, 1_i64, 5_i64, 1_i64)],
        ),
        (
            "slice_steps_2_3",
            vec![5, 7, 9],
            vec![(1, 0, 7, 2), (2, 1, 9, 3)],
        ),
        (
            "slice_negative_bounds",
            vec![4, 10],
            vec![(1, -3, i64::MAX, 1)],
        ),
        (
            "slice_clamps",
            vec![4, 10],
            vec![(1, i64::MIN, 6, 1), (0, 1, i64::MAX, 1)],
        ),
        (
            "slice_negative_step",
            vec![3, 10],
            vec![(1, -1, i64::MIN, -2)],
        ),
        (
            "slice_negative_step_wrap",
            vec![3, 10],
            vec![(1, 100, -4, -3)],
        ),
        (
            "slice_reverse_two_axes",
            vec![2, 5, 6, 7],
            vec![(1, 4, 0, -2), (3, -2, -8, -3)],
        ),
        (
            "slice_reverse_whole",
            vec![6, 33],
            vec![(0, -1, i64::MIN, -1), (1, -1, i64::MIN, -1)],
        ),
        ("slice_rank_1", vec![17], vec![(0, 3, 15, 4)]),
        ("slice_first_axis", vec![6, 4, 4], vec![(0, 2, 4, 1)]),
        (
            "slice_yolox_focus",
            vec![1, 3, 640, 640],
            vec![(2, 0, i64::MAX, 2), (3, 1, i64::MAX, 2)],
        ),
        ("slice_scrfd_head", vec![1, 12800, 10], vec![(2, 0, 4, 1)]),
    ] {
        let x = next(dims.iter().product::<u64>() as usize);
        let mut out_dims = dims.clone();
        for &(axis, start, end, step) in &selection {
            out_dims[axis] = cpu::slice_axis(dims[axis] as i64, start, end, step).1;
        }
        let mut want = vec![0_u8; out_dims.iter().product::<u64>() as usize * 4];
        cpu::slice(
            &bytes_of(&x),
            cpu::Dims::of(&dims).expect("dims"),
            &selection,
            4,
            &mut want,
            cpu::Dims::of(&out_dims).expect("dims"),
        );
        let geometry = GatherGeometry::slice(&dims, &selection).expect("geometry");
        let got = gather_on_card(&mut card, GraphKernel::CopyStrided, &[&x], &geometry, 0)
            .expect("Slice");
        bit_for_bit(name, GraphKernel::CopyStrided, &got, &want, true);
    }
    // ---- Concat ----
    for (name, shapes, axis) in [
        (
            "concat_axis_1",
            vec![vec![2_u64, 3, 4], vec![2, 2, 4]],
            1_usize,
        ),
        (
            "concat_axis_0_three",
            vec![vec![1, 5], vec![2, 5], vec![3, 5]],
            0,
        ),
        (
            "concat_last_axis",
            vec![vec![2, 3, 2], vec![2, 3, 1], vec![2, 3, 5]],
            2,
        ),
        ("concat_one_operand", vec![vec![3, 4, 5]], 1),
        (
            "concat_nchw_channels",
            vec![vec![1, 16, 8, 8], vec![1, 16, 8, 8]],
            1,
        ),
        ("concat_yolox_focus", vec![vec![1, 3, 320, 320]; 4], 1),
        (
            "concat_yolox_head",
            vec![vec![1, 4, 80, 80], vec![1, 1, 80, 80], vec![1, 80, 80, 80]],
            1,
        ),
        (
            "concat_yolox_levels",
            vec![vec![1, 85, 6400], vec![1, 85, 1600], vec![1, 85, 400]],
            2,
        ),
        (
            "concat_scrfd_scores",
            vec![vec![12800, 1], vec![3200, 1], vec![800, 1]],
            0,
        ),
    ] {
        let mut out_dims = shapes[0].clone();
        out_dims[axis] = shapes.iter().map(|s| s[axis]).sum();
        let operands: Vec<(Vec<f32>, Vec<u64>)> = shapes
            .iter()
            .map(|dims| (next(dims.iter().product::<u64>() as usize), dims.clone()))
            .collect();
        let host: Vec<Vec<u8>> = operands.iter().map(|(v, _)| bytes_of(v)).collect();
        let oracle: Vec<(&[u8], cpu::Dims)> = host
            .iter()
            .zip(&shapes)
            .map(|(bytes, dims)| (bytes.as_slice(), cpu::Dims::of(dims).expect("dims")))
            .collect();
        let mut want = vec![0_u8; out_dims.iter().product::<u64>() as usize * 4];
        cpu::concat(
            &oracle,
            axis,
            4,
            &mut want,
            cpu::Dims::of(&out_dims).expect("dims"),
        );
        let got = concat_on_card(&mut card, &operands, &out_dims, axis).expect("Concat");
        bit_for_bit(name, GraphKernel::CopyStrided, &got, &want, true);
    }
}

// ---- profile version 3: HardSigmoid, BatchNormalization, GlobalAveragePool, ConvTranspose ------

fn hardsigmoid_on_card(card: &mut Card, x: &[f32], alpha: f32, beta: f32) -> io::Result<Vec<f32>> {
    unary_on_card(
        card,
        x,
        UnaryOperation::HardSigmoid {
            alpha: alpha.to_bits(),
            beta: beta.to_bits(),
        },
    )
}

/// One BatchNormalization of `x` (`dims`) with `[C]` parameters `scale`, `bias`, `mean`, `var`.
fn batchnorm_on_card(
    card: &mut Card,
    x: &[f32],
    dims: &[u64],
    parameters: [&[f32]; 4],
    epsilon: f32,
) -> io::Result<Vec<f32>> {
    let mut sources = [card.upload(&bytes_of(x))?.va, 0, 0, 0, 0];
    for (slot, values) in sources.iter_mut().skip(1).zip(parameters) {
        *slot = card.upload(&bytes_of(values))?.va;
    }
    let dst = card.output(x.len() * 4)?;
    let arguments = BatchNormArguments::new(dst.va, sources, dims, epsilon.to_bits())
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::BatchNorm,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn global_average_pool_on_card(card: &mut Card, x: &[f32], dims: &[u64]) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output((dims[0] * dims[1]) as usize * 4)?;
    let arguments = GlobalPoolArguments::new(dst.va, src.va, dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::GlobalAveragePool,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn conv_transpose_on_card(
    card: &mut Card,
    x: &[f32],
    x_dims: &[u64],
    w: &[f32],
    w_dims: &[u64],
    bias: Option<&[f32]>,
) -> io::Result<(Vec<f32>, [u64; 4])> {
    let x_at = card.upload(&bytes_of(x))?.va;
    let w_at = card.upload(&bytes_of(w))?.va;
    let bias_at = match bias {
        Some(values) => Some(card.upload(&bytes_of(values))?.va),
        None => None,
    };
    let kernel = [w_dims[2], w_dims[3]];
    let probe = ConvTransposeArguments::new(0, x_at, w_at, bias_at, x_dims, w_dims, kernel)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let out_dims = probe.out_dims();
    let dst = card.output(out_dims.iter().product::<u64>() as usize * 4)?;
    let arguments =
        ConvTransposeArguments::new(dst.va, x_at, w_at, bias_at, x_dims, w_dims, kernel)
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::ConvTranspose,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok((out, out_dims))
}

/// Finite values only (SplitMix64 over several binades, with signed zeros and subnormals): the
/// BatchNormalization parameters a model carries, and a variance read as its magnitude.
fn finite(seed: u64, count: usize) -> Vec<f32> {
    specials(seed, count)
        .into_iter()
        .map(|v| if v.is_finite() { v } else { 0.75 })
        .collect()
}

/// **Profile version 3 on the card** (TF-P02-080): HardSigmoid through the unary program's third
/// operation, BatchNormalization, GlobalAveragePool and ConvTranspose through their own programs,
/// each against the CPU backend's oracle kernels (`tenta_backend_cpu::graph_kernels`) bit for bit
/// (NaN-aware: binary32 fixes which NaN an operation answers only up to its payload), over random
/// values with planted NaNs, infinities, signed zeros, subnormals and the largest finite values;
/// PP-OCR's three `(alpha, beta)` pairs; a BatchNormalization sweep that walks the correctly
/// rounded square root and quotient over every significand of `[1, 4)`, the subnormals and random
/// bit patterns of every binade; and the shapes PP-OCR detection runs at 960.
#[test]
#[ignore = "opens /dev/kfd"]
fn version_three_programs_are_bit_equal_to_the_cpu_oracle() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let seed = std::cell::Cell::new(0x7f03_0000_u64);
    let next = |count: usize| {
        seed.set(seed.get() + 1);
        specials(seed.get(), count)
    };
    let calm = |count: usize| {
        seed.set(seed.get() + 1);
        finite(seed.get(), count)
    };
    // ---- HardSigmoid ----
    let mut x = next(1_000_003);
    for (k, v) in [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        1e-45,
        -1e-45,
        3.0,
        -3.0,
        2.5,
        -2.5,
        2.4999998,
        f32::MAX,
        -f32::MAX,
    ]
    .into_iter()
    .enumerate()
    {
        x[k] = v;
    }
    for (name, alpha, beta) in [
        ("hardsigmoid_default", 0.2_f32, 0.5_f32),
        ("hardsigmoid_ppocr_a", 0.166_666_67, 0.5),
        ("hardsigmoid_ppocr_b", 0.166_666_7, 0.5),
        ("hardsigmoid_ppocr_c", 0.2, 0.5),
        ("hardsigmoid_negative", -1.5, 0.25),
        ("hardsigmoid_subnormal_alpha", 1e-40, 0.0),
    ] {
        let mut want = vec![0_u8; x.len() * 4];
        cpu::hardsigmoid_f32(&bytes_of(&x), alpha, beta, &mut want, x.len());
        let got = hardsigmoid_on_card(&mut card, &x, alpha, beta).expect("HardSigmoid");
        bit_for_bit(name, GraphKernel::Unary, &got, &want, false);
    }
    // The other two operations of the unary program still answer as before.
    let mut want = vec![0_u8; x.len() * 4];
    cpu::relu_f32(&bytes_of(&x), &mut want, x.len());
    let got = unary_on_card(&mut card, &x, UnaryOperation::Relu).expect("Relu");
    bit_for_bit(
        "relu_after_hardsigmoid",
        GraphKernel::Unary,
        &got,
        &want,
        false,
    );
    // ---- BatchNormalization ----
    let oracle_bn = |x: &[f32], dims: &[u64], p: [&[f32]; 4], epsilon: f32| -> Vec<u8> {
        let mut want = vec![0_u8; x.len() * 4];
        cpu::batchnorm_f32(
            &bytes_of(x),
            cpu::Dims::of(dims).expect("dims"),
            &bytes_of(p[0]),
            &bytes_of(p[1]),
            &bytes_of(p[2]),
            &bytes_of(p[3]),
            epsilon,
            &mut want,
        );
        want
    };
    for (name, dims, epsilon, plant) in [
        ("batchnorm_small", vec![2_u64, 5, 7, 9], 1e-5_f32, true),
        ("batchnorm_rank_2", vec![3, 4], 1e-3, true),
        ("batchnorm_rank_3", vec![2, 6, 11], 0.0, true),
        ("batchnorm_one", vec![1, 1, 1, 1], 1e-5, false),
        ("batchnorm_rank_5", vec![1, 3, 2, 3, 4], 1e-5, true),
        ("batchnorm_mobile", vec![1, 96, 40, 40], 1e-5, false),
        ("batchnorm_ppocr_960", vec![1, 24, 240, 240], 1e-5, false),
        ("batchnorm_ppocr_960_up", vec![1, 24, 480, 480], 1e-5, false),
    ] {
        let channels = dims[1] as usize;
        let x = if plant {
            next(dims.iter().product::<u64>() as usize)
        } else {
            calm(dims.iter().product::<u64>() as usize)
        };
        let scale = if plant {
            next(channels)
        } else {
            calm(channels)
        };
        let bias = if plant {
            next(channels)
        } else {
            calm(channels)
        };
        let mean = if plant {
            next(channels)
        } else {
            calm(channels)
        };
        // a variance is not negative in a model; the planted cases also take negative and NaN ones
        let var: Vec<f32> = if plant {
            next(channels)
        } else {
            calm(channels).iter().map(|v| v.abs()).collect()
        };
        let parameters = [scale.as_slice(), &bias, &mean, &var];
        let want = oracle_bn(&x, &dims, parameters, epsilon);
        let got = batchnorm_on_card(&mut card, &x, &dims, parameters, epsilon)
            .expect("BatchNormalization");
        bit_for_bit(name, GraphKernel::BatchNorm, &got, &want, false);
    }
    // The square root and the quotient over every significand: `y = 1 / sqrt(var)` (x = 1,
    // mean = 0, epsilon = 0, scale = 1, bias = 0), one channel a value, over every float of
    // `[1, 4)` (two binades: the whole period of the square root), every subnormal, and random
    // bit patterns of every binade, with x = 3 (a quotient that is not a reciprocal) as well.
    let sweeps: Vec<(&str, Vec<f32>)> = vec![
        (
            "sqrt_every_significand_1_to_4",
            (0x3f80_0000_u32..0x4080_0000).map(f32::from_bits).collect(),
        ),
        (
            "sqrt_every_subnormal",
            (1_u32..0x0080_0000).map(f32::from_bits).collect(),
        ),
        ("sqrt_random_bits", {
            let mut state = 0x5eed_u64;
            (0..1 << 22)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    f32::from_bits((state >> 33) as u32 & 0x7fff_ffff)
                })
                .collect()
        }),
    ];
    for (name, var) in &sweeps {
        let channels = var.len();
        let dims = [1_u64, channels as u64];
        let zeros = vec![0.0_f32; channels];
        let ones = vec![1.0_f32; channels];
        for (label, x_value) in [("x1", 1.0_f32), ("x3", 3.0)] {
            let x = vec![x_value; channels];
            let parameters = [ones.as_slice(), &zeros, &zeros, var.as_slice()];
            let want = oracle_bn(&x, &dims, parameters, 0.0);
            let got = batchnorm_on_card(&mut card, &x, &dims, parameters, 0.0).expect("sweep");
            bit_for_bit(
                &format!("{name}_{label}"),
                GraphKernel::BatchNorm,
                &got,
                &want,
                false,
            );
        }
    }
    // ---- GlobalAveragePool ----
    for (name, dims, plant) in [
        ("gap_small", [2_u64, 7, 13, 11], true),
        ("gap_one_by_one", [1, 3, 1, 1], true),
        ("gap_tail_7", [1, 5, 1, 7], true),
        ("gap_mobile", [1, 64, 40, 40], false),
        ("gap_wide", [1, 192, 80, 80], false),
        ("gap_ppocr_960", [1, 16, 240, 240], false),
        ("gap_ppocr_960_deep", [1, 480, 30, 30], false),
        ("gap_odd_divisor", [3, 9, 17, 19], false),
    ] {
        let count = dims.iter().product::<u64>() as usize;
        let x = if plant { next(count) } else { calm(count) };
        let mut want = vec![0_u8; (dims[0] * dims[1]) as usize * 4];
        cpu::global_average_pool_f32(
            &bytes_of(&x),
            cpu::Dims::of(&dims).expect("dims"),
            &mut want,
        );
        let got = global_average_pool_on_card(&mut card, &x, &dims).expect("GlobalAveragePool");
        bit_for_bit(name, GraphKernel::GlobalAveragePool, &got, &want, false);
    }
    // ---- ConvTranspose ----
    for (name, x_dims, w_dims, with_bias, plant) in [
        (
            "convtr_small",
            [1_u64, 16, 5, 6],
            [16_u64, 8, 2, 2],
            true,
            true,
        ),
        (
            "convtr_3x3_no_bias",
            [2, 4, 3, 3],
            [4, 5, 3, 3],
            false,
            true,
        ),
        ("convtr_1x1", [1, 3, 2, 2], [3, 2, 1, 1], true, true),
        (
            "convtr_odd_channels",
            [2, 7, 4, 5],
            [7, 3, 2, 3],
            true,
            true,
        ),
        (
            "convtr_mobile",
            [1, 96, 40, 40],
            [96, 24, 2, 2],
            true,
            false,
        ),
        (
            "convtr_ppocr_960_a",
            [1, 24, 240, 240],
            [24, 24, 2, 2],
            true,
            false,
        ),
        (
            "convtr_ppocr_960_b",
            [1, 24, 480, 480],
            [24, 1, 2, 2],
            true,
            false,
        ),
    ] {
        let (x, w, bias) = if plant {
            let x = next(x_dims.iter().product::<u64>() as usize);
            let w = next(w_dims.iter().product::<u64>() as usize);
            (x, w, next(w_dims[1] as usize))
        } else {
            (
                calm(x_dims.iter().product::<u64>() as usize),
                calm(w_dims.iter().product::<u64>() as usize),
                calm(w_dims[1] as usize),
            )
        };
        let bias = with_bias.then_some(bias);
        let out_dims = [
            x_dims[0],
            w_dims[1],
            x_dims[2] * w_dims[2],
            x_dims[3] * w_dims[3],
        ];
        let mut want = vec![0_u8; out_dims.iter().product::<u64>() as usize * 4];
        let bias_bytes = bias.as_ref().map(|b| bytes_of(b));
        cpu::conv_transpose_f32(
            &bytes_of(&x),
            cpu::Dims::of(&x_dims).expect("dims"),
            &bytes_of(&w),
            cpu::Dims::of(&w_dims).expect("dims"),
            bias_bytes.as_deref(),
            [w_dims[2], w_dims[3]],
            &mut want,
            cpu::Dims::of(&out_dims).expect("dims"),
        );
        let (got, dims) =
            conv_transpose_on_card(&mut card, &x, &x_dims, &w, &w_dims, bias.as_deref())
                .expect("ConvTranspose");
        assert_eq!(dims, out_dims, "{name}");
        bit_for_bit(name, GraphKernel::ConvTranspose, &got, &want, false);
    }
}

// ---- profile version 4: Sub, Div, Sqrt, Pow, ReduceMean, AveragePool, Softmax, MatMul ----------

fn binary_on_card(
    card: &mut Card,
    a: &[f32],
    a_dims: &[u64],
    b: &[f32],
    b_dims: &[u64],
    flags: u32,
) -> io::Result<Vec<f32>> {
    let geometry = GatherGeometry::broadcast(a_dims, b_dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    gather_on_card(card, GraphKernel::Add, &[a, b], &geometry, flags)
}

fn reduce_mean_on_card(card: &mut Card, x: &[f32], dims: &[u64]) -> io::Result<Vec<f32>> {
    let n = *dims.last().expect("rank");
    let rows = x.len() as u64 / n;
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output(rows as usize * 4)?;
    let arguments = GlobalPoolArguments::rows(dst.va, src.va, rows, n)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::GlobalAveragePool,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn average_pool_on_card(
    card: &mut Card,
    x: &[f32],
    dims: &[u64],
    kernel: [u64; 2],
    strides: [u64; 2],
) -> io::Result<(Vec<f32>, [u64; 4])> {
    let src = card.upload(&bytes_of(x))?;
    let probe = PoolArguments::average(0, src.va, dims, kernel, strides)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let dst = card.output(probe.count() as usize * 4)?;
    let arguments = probe.with_dst(dst.va);
    card.run(
        GraphKernel::MaxPool,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok((out, probe.out_dims()))
}

/// Softmax over the last axis on the road the shape takes, **held to the other road's bytes** where
/// the row is short enough for both (a row a wave and a row a lane answer one definition; a NaN's
/// payload is compared too).
///
/// **Mutation.** Start the short-row road's maximum at `+0` in place of `−∞`: `softmax_planted_6`
/// fails here, the roads differing.
fn softmax_on_card(card: &mut Card, x: &[f32], dims: &[u64]) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output(x.len() * 4)?;
    let arguments = SoftmaxArguments::new(dst.va, src.va, dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let mut answers = Vec::new();
    for row_a_lane in [false, true] {
        let arguments = arguments.on_road(row_a_lane);
        card.run(
            GraphKernel::Softmax,
            arguments.workgroups(),
            &arguments.kernarg(),
        )?;
        answers.push(card.read(dst)?);
    }
    card.release();
    let [wave, lane] = &answers[..] else {
        return Err(io::Error::other("two roads"));
    };
    if wave != lane {
        let at = wave.chunks(4).zip(lane.chunks(4)).position(|(a, b)| a != b);
        return Err(io::Error::other(format!(
            "the Softmax roads differ at element {at:?} of {dims:?}"
        )));
    }
    Ok(floats(lane))
}

fn matmul_on_card(
    card: &mut Card,
    a: &[f32],
    a_dims: &[u64],
    b: &[f32],
    b_dims: &[u64],
) -> io::Result<(Vec<f32>, Vec<u64>)> {
    let (a_at, b_at) = (card.upload(&bytes_of(a))?.va, card.upload(&bytes_of(b))?.va);
    let probe = MatMulArguments::new(0, a_at, b_at, a_dims, b_dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let out_dims = probe.out_dims();
    let dst = card.output(out_dims.iter().product::<u64>() as usize * 4)?;
    let arguments = MatMulArguments::new(dst.va, a_at, b_at, a_dims, b_dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::MatMul,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok((out, out_dims))
}

/// **Profile version 4 on the card** (TF-P02-080): Sub and Div through the Add program's flags,
/// Sqrt and Pow (`x · x`) through the unary program, ReduceMean through the GlobalAveragePool
/// program over rows, AveragePool through the MaxPool program's divisor word, and Softmax-11 and
/// MatMul-9 through programs of their own, each against the CPU backend's oracle kernels
/// (`tenta_backend_cpu::graph_kernels`) bit for bit, NaN-aware: random values with planted NaNs,
/// infinities, signed zeros, subnormals and the largest finite values; the quotient over random
/// bit patterns; the square root over every float of `[1, 4)`, every subnormal and random bit
/// patterns; Softmax's `tenta-exp` over a dense sweep of its arguments (`[0, x]` rows for every
/// 61st binary32 from `−0` to `−104`, where past `−17` the answer is `e` itself), rows of wide
/// ranges, planted infinities and NaNs, the shapes of PP-OCR recognition and of the YOLO heads, and
/// rows of one to seventeen elements, each row of at most sixteen on both of the program's roads
/// (`softmax_on_card`).
#[test]
#[ignore = "opens /dev/kfd"]
fn version_four_programs_are_bit_equal_to_the_cpu_oracle() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let seed = std::cell::Cell::new(0x7f04_0000_u64);
    let next = |count: usize| {
        seed.set(seed.get() + 1);
        specials(seed.get(), count)
    };
    let calm = |count: usize| {
        seed.set(seed.get() + 1);
        finite(seed.get(), count)
    };
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    // ---- Sub and Div ----
    type Binary = fn(&[u8], cpu::Dims, &[u8], cpu::Dims, &mut [u8], cpu::Dims);
    let random_bits = |count: usize, salt: u64| -> Vec<f32> {
        let mut state = 0x5eed_u64 ^ salt;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                f32::from_bits((state >> 32) as u32)
            })
            .collect()
    };
    for (name, flag, oracle) in [
        ("sub", GRAPH_ADD_SUB, cpu::sub_f32 as Binary),
        ("div", GRAPH_ADD_DIV, cpu::div_f32 as Binary),
    ] {
        for (shape, a_dims, b_dims) in [
            ("same", vec![2_u64, 3, 17, 19], vec![2_u64, 3, 17, 19]),
            ("row", vec![4, 40, 120], vec![120]),
            ("column", vec![1, 40, 120], vec![1, 40, 1]),
            ("scalar_left", vec![1], vec![3, 5, 7]),
            ("both_ways", vec![3, 1, 5], vec![1, 4, 1]),
            ("ppocr_layernorm", vec![1, 40, 120], vec![1, 40, 1]),
        ] {
            let a = next(a_dims.iter().product::<u64>() as usize);
            let b = next(b_dims.iter().product::<u64>() as usize);
            let out_dims = GatherGeometry::broadcast(&a_dims, &b_dims)
                .expect("broadcast")
                .count();
            let rank = a_dims.len().max(b_dims.len());
            let pad = |d: &[u64]| {
                let mut out = vec![1_u64; rank - d.len()];
                out.extend_from_slice(d);
                out
            };
            let (pa, pb) = (pad(&a_dims), pad(&b_dims));
            let od: Vec<u64> = pa.iter().zip(&pb).map(|(x, y)| *x.max(y)).collect();
            assert_eq!(od.iter().product::<u64>(), out_dims);
            let mut want = vec![0_u8; out_dims as usize * 4];
            oracle(
                &bytes_of(&a),
                dims_of(&a_dims),
                &bytes_of(&b),
                dims_of(&b_dims),
                &mut want,
                dims_of(&od),
            );
            let got = binary_on_card(&mut card, &a, &a_dims, &b, &b_dims, flag).expect(name);
            bit_for_bit(
                &format!("{name}_{shape}"),
                GraphKernel::Add,
                &got,
                &want,
                false,
            );
        }
        // every operand pair from random bit patterns: every class, every binade
        let count = 1 << 22;
        let (a, b) = (random_bits(count, 1), random_bits(count, 2));
        let d = [count as u64];
        let mut want = vec![0_u8; count * 4];
        oracle(
            &bytes_of(&a),
            dims_of(&d),
            &bytes_of(&b),
            dims_of(&d),
            &mut want,
            dims_of(&d),
        );
        let got = binary_on_card(&mut card, &a, &d, &b, &d, flag).expect(name);
        bit_for_bit(
            &format!("{name}_random_bits"),
            GraphKernel::Add,
            &got,
            &want,
            false,
        );
    }
    // the other operations of the Add program still answer as before
    {
        let d = [5_u64, 7, 11];
        let (a, b) = (next(385), next(385));
        for (name, flag, oracle) in [
            (
                "add_after_v4",
                0,
                (|a, ad, b, bd, out, od| cpu::binary_f32(|p, q| p + q, a, ad, b, bd, out, od))
                    as Binary,
            ),
            ("mul_after_v4", GRAPH_ADD_MUL, cpu::mul_f32 as Binary),
        ] {
            let mut want = vec![0_u8; 385 * 4];
            oracle(
                &bytes_of(&a),
                dims_of(&d),
                &bytes_of(&b),
                dims_of(&d),
                &mut want,
                dims_of(&d),
            );
            let got = binary_on_card(&mut card, &a, &d, &b, &d, flag).expect(name);
            bit_for_bit(name, GraphKernel::Add, &got, &want, false);
        }
    }
    // ---- Sqrt and Pow ----
    let sweeps: Vec<(&str, Vec<f32>)> = vec![
        ("specials", next(1_000_003)),
        (
            "every_significand_1_to_4",
            (0x3f80_0000_u32..0x4080_0000).map(f32::from_bits).collect(),
        ),
        (
            "every_subnormal",
            (1_u32..0x0080_0000).map(f32::from_bits).collect(),
        ),
        ("random_bits", random_bits(1 << 22, 3)),
    ];
    for (name, x) in &sweeps {
        for (op, operation) in [
            ("sqrt", UnaryOperation::Sqrt),
            ("pow2", UnaryOperation::Square),
        ] {
            let mut want = vec![0_u8; x.len() * 4];
            if operation == UnaryOperation::Sqrt {
                cpu::sqrt_f32(&bytes_of(x), &mut want, x.len());
            } else {
                cpu::square_f32(&bytes_of(x), &mut want, x.len());
            }
            let got = unary_on_card(&mut card, x, operation).expect(op);
            bit_for_bit(
                &format!("{op}_{name}"),
                GraphKernel::Unary,
                &got,
                &want,
                false,
            );
        }
    }
    // ---- ReduceMean over the last axis ----
    for (name, dims, plant) in [
        ("reducemean_ppocr", vec![1_u64, 40, 120], false),
        ("reducemean_attention", vec![1, 8, 40, 40], false),
        ("reducemean_small", vec![3, 5, 7], true),
        ("reducemean_one", vec![1, 1, 1], true),
        ("reducemean_wide", vec![2, 18_385], false),
        ("reducemean_planted", vec![64, 33], true),
    ] {
        let count = dims.iter().product::<u64>() as usize;
        let x = if plant { next(count) } else { calm(count) };
        let mut want = vec![0_u8; count / *dims.last().expect("rank") as usize * 4];
        cpu::reduce_mean_last_f32(&bytes_of(&x), dims_of(&dims), &mut want);
        let got = reduce_mean_on_card(&mut card, &x, &dims).expect("ReduceMean");
        bit_for_bit(name, GraphKernel::GlobalAveragePool, &got, &want, false);
    }
    // ---- AveragePool (no padding) ----
    for (name, dims, kernel, strides, plant) in [
        (
            "averagepool_ppocr",
            [1_u64, 120, 3, 80],
            [3_u64, 2],
            [3_u64, 2],
            false,
        ),
        ("averagepool_planted", [2, 5, 9, 8], [3, 2], [3, 2], true),
        ("averagepool_overlap", [1, 4, 6, 6], [2, 2], [1, 1], true),
        ("averagepool_odd", [1, 3, 7, 5], [3, 3], [2, 1], true),
    ] {
        let x = if plant {
            next(dims.iter().product::<u64>() as usize)
        } else {
            calm(dims.iter().product::<u64>() as usize)
        };
        let (got, od) =
            average_pool_on_card(&mut card, &x, &dims, kernel, strides).expect("AveragePool");
        let mut want = vec![0_u8; od.iter().product::<u64>() as usize * 4];
        cpu::averagepool_f32(
            &bytes_of(&x),
            dims_of(&dims),
            kernel,
            strides,
            &mut want,
            dims_of(&od),
        );
        bit_for_bit(name, GraphKernel::MaxPool, &got, &want, false);
    }
    // MaxPool still answers as before through the same program
    {
        let dims = [2_u64, 3, 9, 11];
        let x = next(594);
        let shape = GraphPoolShape {
            kernel: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [2, 2],
        };
        let got = maxpool_on_card(&mut card, &x, &dims, shape).expect("MaxPool");
        let od = PoolArguments::new(0, 0, &dims, shape)
            .expect("shape")
            .out_dims();
        let mut want = vec![0_u8; od.iter().product::<u64>() as usize * 4];
        cpu::maxpool_f32(
            &bytes_of(&x),
            dims_of(&dims),
            [3, 3],
            [1, 1, 1, 1],
            [2, 2],
            &mut want,
            dims_of(&od),
        );
        bit_for_bit("maxpool_after_v4", GraphKernel::MaxPool, &got, &want, false);
    }
    // ---- Softmax over the last axis ----
    let oracle_softmax = |x: &[f32], dims: &[u64]| -> Vec<u8> {
        let mut want = vec![0_u8; x.len() * 4];
        cpu::softmax_last_f32(&bytes_of(x), dims_of(dims), &mut want);
        want
    };
    for (name, dims, scale, plant) in [
        (
            "softmax_ppocr_attention",
            vec![1_u64, 8, 40, 40],
            4.0_f32,
            false,
        ),
        ("softmax_ppocr_head", vec![1, 40, 120], 4.0, false),
        ("softmax_ppocr_classes", vec![1, 40, 18_385], 16.0, false),
        ("softmax_yolo_dfl", vec![1, 8400, 4, 16], 6.0, false),
        ("softmax_yolo_face_mask", vec![1, 2, 400, 400], 6.0, false),
        ("softmax_planted_short", vec![1031, 16], 1.0, true),
        ("softmax_planted_15", vec![777, 15], 1.0, true),
        ("softmax_planted_13", vec![5, 53, 13], 1.0, true),
        ("softmax_planted_6", vec![1031, 6], 1.0, true),
        ("softmax_planted_3", vec![259, 3], 1.0, true),
        ("softmax_planted_1", vec![300, 1], 1.0, true),
        ("softmax_17", vec![513, 17], 9.0, false),
        ("softmax_small", vec![3, 5, 7], 1.0, false),
        ("softmax_one", vec![1, 1, 1], 1.0, false),
        ("softmax_odd_rows", vec![9, 33], 1.0, false),
        ("softmax_planted", vec![97, 45], 1.0, true),
    ] {
        let count = dims.iter().product::<u64>() as usize;
        let x: Vec<f32> = if plant {
            next(count)
        } else {
            calm(count).into_iter().map(|v| v * scale).collect()
        };
        let want = oracle_softmax(&x, &dims);
        let got = softmax_on_card(&mut card, &x, &dims).expect("Softmax");
        bit_for_bit(name, GraphKernel::Softmax, &got, &want, false);
    }
    {
        // wide ranges (the exponential's underflow and its scaling into the subnormals), and rows
        // with an infinity, a NaN first, a NaN inside, all -inf and +inf
        let (rows, n) = (64_usize, 33_usize);
        let mut x = calm(rows * n);
        for r in 0..rows {
            let scale = [1.0_f32, 30.0, 90.0, 1e4][r % 4];
            for v in &mut x[r * n..(r + 1) * n] {
                *v *= scale;
            }
        }
        x[7 * n + 3] = f32::NEG_INFINITY;
        x[9 * n] = f32::NAN;
        x[11 * n + 5] = f32::from_bits(0x7fc0_1234);
        for v in &mut x[13 * n..14 * n] {
            *v = f32::NEG_INFINITY;
        }
        x[15 * n + 2] = f32::INFINITY;
        x[17 * n + 4] = f32::MAX;
        x[17 * n + 5] = -f32::MAX;
        let dims = [rows as u64, n as u64];
        let want = oracle_softmax(&x, &dims);
        let got = softmax_on_card(&mut card, &x, &dims).expect("Softmax");
        bit_for_bit(
            "softmax_wide_range",
            GraphKernel::Softmax,
            &got,
            &want,
            false,
        );
    }
    {
        // tenta-exp over a dense sweep of its arguments: a row [0, x] has m = 0 and d = x
        let x: Vec<f32> = (0x8000_0000_u32..=0xc2d0_0000)
            .step_by(61)
            .flat_map(|bits| [0.0, f32::from_bits(bits)])
            .collect();
        let dims = [x.len() as u64 / 2, 2];
        let want = oracle_softmax(&x, &dims);
        let got = softmax_on_card(&mut card, &x, &dims).expect("Softmax");
        bit_for_bit(
            "softmax_exp_sweep",
            GraphKernel::Softmax,
            &got,
            &want,
            false,
        );
    }
    // ---- MatMul ----
    for (name, a_dims, b_dims, plant) in [
        (
            "matmul_ppocr_projection",
            vec![40_u64, 120],
            vec![120_u64, 360],
            false,
        ),
        (
            "matmul_ppocr_attention",
            vec![1, 8, 40, 15],
            vec![1, 8, 15, 40],
            false,
        ),
        (
            "matmul_ppocr_classes",
            vec![1, 40, 120],
            vec![120, 18_385],
            false,
        ),
        (
            "matmul_batch_broadcast",
            vec![2, 3, 5, 7],
            vec![1, 3, 7, 4],
            true,
        ),
        ("matmul_rank_mix", vec![3, 1, 4, 6], vec![5, 6, 2], true),
        ("matmul_k_tail", vec![2, 7, 13], vec![2, 13, 9], true),
        ("matmul_one", vec![1, 1], vec![1, 1], true),
    ] {
        let (a, b) = if plant {
            (
                next(a_dims.iter().product::<u64>() as usize),
                next(b_dims.iter().product::<u64>() as usize),
            )
        } else {
            (
                calm(a_dims.iter().product::<u64>() as usize),
                calm(b_dims.iter().product::<u64>() as usize),
            )
        };
        let (got, od) = matmul_on_card(&mut card, &a, &a_dims, &b, &b_dims).expect("MatMul");
        let mut want = vec![0_u8; od.iter().product::<u64>() as usize * 4];
        cpu::matmul_f32(
            &bytes_of(&a),
            dims_of(&a_dims),
            &bytes_of(&b),
            dims_of(&b_dims),
            &mut want,
            dims_of(&od),
        );
        bit_for_bit(name, GraphKernel::MatMul, &got, &want, false);
    }
}

// ---- profile version 6: the Supertonic-3 operators against the CPU oracle -----------------------

fn transcend_on_card(
    card: &mut Card,
    x: &[f32],
    operation: TranscendOperation,
) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output(x.len() * 4)?;
    let arguments = TranscendArguments::new(dst.va, src.va, x.len() as u64, operation)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Transcend,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

/// The unary program over raw bytes, for the casts that read or write the bool byte.
fn unary_bytes_on_card(
    card: &mut Card,
    x: &[u8],
    count: usize,
    operation: UnaryOperation,
) -> io::Result<Vec<u8>> {
    let (_, out_width) = operation.widths();
    let src = card.upload(x)?;
    let dst = card.output(count * out_width as usize)?;
    let arguments = UnaryArguments::new(dst.va, src.va, count as u64, operation)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Unary,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = card.read(dst)?;
    card.release();
    Ok(out)
}

/// The unary program's byte table: every byte of `x` to `table[byte]`.
fn byte_table_on_card(card: &mut Card, x: &[u8], table: &[f32]) -> io::Result<Vec<u8>> {
    let src = card.upload(x)?;
    let table = card.upload(&bytes_of(table))?;
    let dst = card.output(x.len() * 4)?;
    let operation = UnaryOperation::ByteTable { table: table.va };
    let arguments = UnaryArguments::new(dst.va, src.va, x.len() as u64, operation)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Unary,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = card.read(dst)?;
    card.release();
    Ok(out)
}

fn equal_on_card(
    card: &mut Card,
    a: &[f32],
    a_dims: &[u64],
    b: &[f32],
    b_dims: &[u64],
) -> io::Result<Vec<u8>> {
    let geometry = GatherGeometry::broadcast(a_dims, b_dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let (a, b) = (card.upload(&bytes_of(a))?, card.upload(&bytes_of(b))?);
    let block = card.upload(
        &geometry
            .encode()
            .map_err(|error| io::Error::other(format!("{error:?}")))?,
    )?;
    let dst = card.output(geometry.count() as usize)?;
    let arguments = GatherArguments::new(
        GraphKernel::Add,
        dst.va,
        [a.va, b.va],
        block.va,
        &geometry,
        GRAPH_ADD_EQUAL,
    )
    .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Add,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = card.read(dst)?;
    card.release();
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn where_on_card(
    card: &mut Card,
    condition: &[u8],
    c_dims: &[u64],
    x: &[f32],
    x_dims: &[u64],
    y: &[f32],
    y_dims: &[u64],
) -> io::Result<Vec<f32>> {
    let geometry = GatherGeometry::broadcast3(c_dims, x_dims, y_dims)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let c = card.upload(condition)?;
    let (x, y) = (card.upload(&bytes_of(x))?, card.upload(&bytes_of(y))?);
    let block = card.upload(
        &geometry
            .encode()
            .map_err(|error| io::Error::other(format!("{error:?}")))?,
    )?;
    let dst = card.output(geometry.count() as usize * 4)?;
    let arguments = GatherArguments::where_select(dst.va, [c.va, x.va, y.va], block.va, &geometry)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Where,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

/// Bytes that must agree exactly (the bool byte).
fn bytes_equal(case: &str, program: GraphKernel, got: &[u8], want: &[u8]) -> String {
    let mut verdict = Verdict {
        elements: want.len(),
        ..Verdict::default()
    };
    assert_eq!(got.len(), want.len(), "{case}");
    for (index, (&y, &r)) in got.iter().zip(want).enumerate() {
        if y == r {
            verdict.identical += 1;
        } else {
            verdict.fail(index, f32::from(y), f32::from(r));
        }
    }
    report(verdict.line(case, program, "bytes"), &verdict)
}

fn bits_sweep(salt: u64, count: usize) -> Vec<f32> {
    let mut state = 0x5eed_0006_u64 ^ salt;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            f32::from_bits((state >> 32) as u32)
        })
        .collect()
}

/// `count` values evenly spread over `[low, high]`, both ends and both zeros included.
fn linear(low: f32, high: f32, count: usize) -> Vec<f32> {
    let mut values: Vec<f32> = (0..count)
        .map(|k| low + (high - low) * (k as f32 / (count - 1) as f32))
        .collect();
    values.extend([0.0, -0.0, low, high]);
    values
}

/// **Profile version 6 on the card** (TF-P02-082, the Supertonic-3 operators): Erf, Tanh, Sin, Cos,
/// Exp and Softplus through the transcendental program; Reciprocal, Clip and the four Casts through
/// the unary program; PRelu and Equal through the Add program's flags; Where through its
/// three-operand gather; the dilated, one-dimensional and depthwise Conv through the direct and
/// depthwise programs (and the pointwise one for a 1x1 kernel) — each against the CPU backend's oracle
/// kernels (`tenta_backend_cpu::graph_kernels`) bit for bit (NaN-aware: two NaNs agree whatever
/// their payloads, except where an element is moved, which keeps every bit). Inputs: SplitMix64
/// magnitudes over several binades with planted NaNs (two payloads), infinities, signed zeros,
/// subnormals and the largest finite values; random bit patterns (every class and binade); a stride
/// over all 2^32 patterns; and dense sweeps over each definition's branch points (Erf's 1 and 3.92,
/// Tanh's 0.0625 and 20, the trigonometric reduction to 2^40, Exp's overflow and the subnormal results,
/// Softplus' -40 and 38). The Conv shapes are Supertonic's: rank-3 NCW viewed as `[N, C, 1, W]`,
/// kernels 1/3/5/7, dilations 1/2/4/8, depthwise groups 64/256/512, and its 512 -> 2048 pointwise.
/// Prints each case and the Conv programs' card times.
#[test]
#[ignore = "opens /dev/kfd"]
fn version_six_programs_are_bit_equal_to_the_cpu_oracle() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let seed = std::cell::Cell::new(0x7f06_0000_u64);
    let next = |count: usize| {
        seed.set(seed.get() + 1);
        specials(seed.get(), count)
    };
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    let strided: Vec<f32> = (0..=u32::MAX).step_by(4093).map(f32::from_bits).collect();
    // ---- the transcendental program ----
    type Oracle = fn(&[u8], &mut [u8], usize);
    for (name, operation, oracle, sweep) in [
        (
            "erf",
            TranscendOperation::Erf,
            cpu::erf_f32 as Oracle,
            [
                linear(-5.0, 5.0, 400_001),
                linear(0.999, 1.001, 20_001),
                linear(3.9, 3.95, 20_001),
            ]
            .concat(),
        ),
        (
            "tanh",
            TranscendOperation::Tanh,
            cpu::tanh_f32 as Oracle,
            [
                linear(-25.0, 25.0, 400_001),
                linear(0.06, 0.065, 20_001),
                linear(-0.065, -0.06, 20_001),
                linear(19.9, 20.1, 20_001),
            ]
            .concat(),
        ),
        (
            "sin",
            TranscendOperation::Sin,
            cpu::sin_f32 as Oracle,
            [
                linear(-1000.0, 1000.0, 400_001),
                linear(-8.0, 8.0, 100_001),
                linear(1.0e11, 1.2e12, 20_001),
                linear(-1.2e12, -1.0e11, 20_001),
            ]
            .concat(),
        ),
        (
            "cos",
            TranscendOperation::Cos,
            cpu::cos_f32 as Oracle,
            [
                linear(-1000.0, 1000.0, 400_001),
                linear(-8.0, 8.0, 100_001),
                linear(1.0e11, 1.2e12, 20_001),
                linear(-1.2e12, -1.0e11, 20_001),
            ]
            .concat(),
        ),
        (
            "exp",
            TranscendOperation::Exp,
            cpu::exp_f32 as Oracle,
            [
                linear(-110.0, 95.0, 400_001),
                linear(88.5, 89.0, 20_001),
                linear(-104.0, -87.0, 100_001),
            ]
            .concat(),
        ),
        (
            "softplus",
            TranscendOperation::Softplus,
            cpu::softplus_f32 as Oracle,
            [
                linear(-120.0, 120.0, 400_001),
                linear(-40.1, -39.9, 20_001),
                linear(37.9, 38.1, 20_001),
                linear(-3.0, -2.5, 20_001),
            ]
            .concat(),
        ),
    ] {
        for (input, x) in [
            ("specials", next(1_000_003)),
            ("random_bits", bits_sweep(seed.get(), 1 << 21)),
            ("stride_4093", strided.clone()),
            ("sweep", sweep),
        ] {
            let mut want = vec![0_u8; x.len() * 4];
            oracle(&bytes_of(&x), &mut want, x.len());
            let got = transcend_on_card(&mut card, &x, operation).expect(name);
            bit_for_bit(
                &format!("{name}_{input}"),
                GraphKernel::Transcend,
                &got,
                &want,
                false,
            );
        }
    }
    // ---- Reciprocal and Clip ----
    for (input, x) in [
        ("specials", next(1_000_003)),
        ("random_bits", bits_sweep(7, 1 << 22)),
        ("stride_4093", strided.clone()),
        (
            "subnormals",
            (1_u32..0x0080_0000)
                .step_by(7)
                .map(f32::from_bits)
                .collect(),
        ),
    ] {
        let mut want = vec![0_u8; x.len() * 4];
        cpu::reciprocal_f32(&bytes_of(&x), &mut want, x.len());
        let got = unary_on_card(&mut card, &x, UnaryOperation::Reciprocal).expect("Reciprocal");
        bit_for_bit(
            &format!("reciprocal_{input}"),
            GraphKernel::Unary,
            &got,
            &want,
            false,
        );
    }
    let x = next(200_003);
    for (name, lo, hi) in [
        ("clip_both", Some(-0.5_f32), Some(0.75_f32)),
        ("clip_lo", Some(0.0), None),
        ("clip_hi", None, Some(6.0)),
        ("clip_none", None, None),
        ("clip_crossed", Some(1.0), Some(-1.0)),
        ("clip_signed_zeros", Some(-0.0), Some(0.0)),
        (
            "clip_infinite",
            Some(f32::NEG_INFINITY),
            Some(f32::INFINITY),
        ),
        ("clip_nan_bound", Some(f32::NAN), Some(2.0)),
    ] {
        let (lo, hi) = (lo.map(f32::to_bits), hi.map(f32::to_bits));
        let mut want = vec![0_u8; x.len() * 4];
        cpu::clip_f32(&bytes_of(&x), lo, hi, &mut want, x.len());
        let got = unary_on_card(&mut card, &x, UnaryOperation::Clip { lo, hi }).expect(name);
        // Clip moves its element or a bound: every bit
        bit_for_bit(name, GraphKernel::Unary, &got, &want, true);
    }
    // ---- the four Casts ----
    {
        let x = next(300_007);
        let count = x.len();
        let mut want = vec![0_u8; count];
        cpu::cast_f32_u8(&bytes_of(&x), 66, 100, &mut want, count);
        let got = unary_bytes_on_card(&mut card, &bytes_of(&x), count, UnaryOperation::CastToBool)
            .expect("Cast to bool");
        bytes_equal("cast_f32_to_bool", GraphKernel::Unary, &got, &want);
        let mut want = vec![0_u8; count * 4];
        cpu::cast_f32_u8(&bytes_of(&x), 66, 66, &mut want, count);
        let got = unary_bytes_on_card(&mut card, &bytes_of(&x), count, UnaryOperation::CastCopy)
            .expect("Cast f32");
        bit_for_bit(
            "cast_f32_to_f32",
            GraphKernel::Unary,
            &floats(&got),
            &want,
            true,
        );
        let raw: Vec<u8> = (0..count)
            .map(|k| [0_u8, 1, 0, 2, 255, 0, 1, 128][k % 8] ^ ((k / 8) as u8 & 1))
            .collect();
        let mut want = vec![0_u8; count * 4];
        cpu::cast_f32_u8(&raw, 100, 66, &mut want, count);
        let got = unary_bytes_on_card(&mut card, &raw, count, UnaryOperation::CastFromBool)
            .expect("Cast from bool");
        bit_for_bit(
            "cast_bool_to_f32",
            GraphKernel::Unary,
            &floats(&got),
            &want,
            true,
        );
        let mut want = vec![0_u8; count];
        cpu::cast_f32_u8(&raw, 100, 100, &mut want, count);
        let got = unary_bytes_on_card(&mut card, &raw, count, UnaryOperation::CastBool)
            .expect("Cast bool");
        bytes_equal("cast_bool_to_bool", GraphKernel::Unary, &got, &want);
        // a byte's value in a table of 256 f32 the host computed (the byte input): every byte, a
        // count past one wave and one workgroup, the table's bits as they are (a NaN's payload too)
        let image: Vec<u8> = (0..count)
            .map(|k| (k as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3] ^ (k as u8))
            .collect();
        let mut table: Vec<f32> = (0..=u8::MAX)
            .map(|byte| ((f32::from(byte) / 255.0) - 0.485) / 0.229)
            .collect();
        table[7] = f32::from_bits(0x7fc1_2345);
        table[200] = -0.0;
        let want: Vec<u8> = image
            .iter()
            .flat_map(|byte| table[usize::from(*byte)].to_le_bytes())
            .collect();
        assert!((0..=u8::MAX).all(|byte| image.contains(&byte)));
        let got = byte_table_on_card(&mut card, &image, &table).expect("a byte table");
        bit_for_bit("byte_table", GraphKernel::Unary, &floats(&got), &want, true);
    }
    // ---- PRelu and Equal (the Add program's flags) ----
    for (shape, a_dims, b_dims) in [
        ("same", vec![2_u64, 3, 17, 19], vec![2_u64, 3, 17, 19]),
        ("channel_slope", vec![1, 64, 160], vec![64, 1]),
        ("scalar", vec![1, 256, 33], vec![1]),
        ("both_ways", vec![3, 1, 5], vec![1, 4, 1]),
        ("supertonic_mask", vec![1, 1, 160], vec![1, 256, 160]),
    ] {
        let a = next(a_dims.iter().product::<u64>() as usize);
        let mut b = next(b_dims.iter().product::<u64>() as usize);
        // equal pairs: copies, signed zeros and NaNs where the shapes line up
        if a.len() == b.len() {
            for k in (0..b.len()).step_by(3) {
                b[k] = a[k];
            }
            for k in (1..b.len()).step_by(11) {
                b[k] = if a[k] == 0.0 { -a[k] } else { a[k] };
            }
        }
        let rank = a_dims.len().max(b_dims.len());
        let pad = |d: &[u64]| {
            let mut out = vec![1_u64; rank - d.len()];
            out.extend_from_slice(d);
            out
        };
        let (pa, pb) = (pad(&a_dims), pad(&b_dims));
        let od: Vec<u64> = pa.iter().zip(&pb).map(|(x, y)| *x.max(y)).collect();
        let count = od.iter().product::<u64>() as usize;
        if a_dims.len() >= b_dims.len() && pa == od {
            let mut want = vec![0_u8; count * 4];
            cpu::prelu_f32(
                &bytes_of(&a),
                dims_of(&a_dims),
                &bytes_of(&b),
                dims_of(&b_dims),
                &mut want,
                dims_of(&od),
            );
            let got = binary_on_card(&mut card, &a, &a_dims, &b, &b_dims, GRAPH_ADD_PRELU)
                .expect("PRelu");
            bit_for_bit(
                &format!("prelu_{shape}"),
                GraphKernel::Add,
                &got,
                &want,
                false,
            );
        }
        let mut want = vec![0_u8; count];
        cpu::equal_f32(
            &bytes_of(&a),
            dims_of(&a_dims),
            &bytes_of(&b),
            dims_of(&b_dims),
            &mut want,
            dims_of(&od),
        );
        let got = equal_on_card(&mut card, &a, &a_dims, &b, &b_dims).expect("Equal");
        bytes_equal(&format!("equal_{shape}"), GraphKernel::Add, &got, &want);
    }
    {
        // PRelu over random bit patterns of both operands, and Equal over every pair class
        let count = 1 << 22;
        let (a, b) = (bits_sweep(11, count), bits_sweep(12, count));
        let d = [count as u64];
        let mut want = vec![0_u8; count * 4];
        cpu::prelu_f32(
            &bytes_of(&a),
            dims_of(&d),
            &bytes_of(&b),
            dims_of(&d),
            &mut want,
            dims_of(&d),
        );
        let got = binary_on_card(&mut card, &a, &d, &b, &d, GRAPH_ADD_PRELU).expect("PRelu");
        bit_for_bit("prelu_random_bits", GraphKernel::Add, &got, &want, false);
        let mut want = vec![0_u8; count];
        cpu::equal_f32(
            &bytes_of(&a),
            dims_of(&d),
            &bytes_of(&a),
            dims_of(&d),
            &mut want,
            dims_of(&d),
        );
        let got = equal_on_card(&mut card, &a, &d, &a, &d).expect("Equal");
        bytes_equal("equal_self_random_bits", GraphKernel::Add, &got, &want);
    }
    // ---- Where ----
    for (shape, c_dims, x_dims, y_dims) in [
        (
            "same",
            vec![2_u64, 3, 17, 19],
            vec![2_u64, 3, 17, 19],
            vec![2_u64, 3, 17, 19],
        ),
        ("mask_row", vec![1, 1, 160], vec![1, 256, 160], vec![1]),
        (
            "mask_column",
            vec![1, 64, 1],
            vec![1, 64, 33],
            vec![1, 64, 33],
        ),
        ("rank_mix", vec![5, 1], vec![3, 1, 7], vec![1, 5, 7]),
        ("scalar_condition", vec![1], vec![4, 9], vec![9]),
    ] {
        let rank = c_dims.len().max(x_dims.len()).max(y_dims.len());
        let pad = |d: &[u64]| {
            let mut out = vec![1_u64; rank - d.len()];
            out.extend_from_slice(d);
            out
        };
        let (pc, px, py) = (pad(&c_dims), pad(&x_dims), pad(&y_dims));
        let od: Vec<u64> = (0..rank).map(|k| pc[k].max(px[k]).max(py[k])).collect();
        let cn = c_dims.iter().product::<u64>() as usize;
        let condition: Vec<u8> = (0..cn).map(|k| [0_u8, 1, 0, 7, 255, 0][k % 6]).collect();
        let x = next(x_dims.iter().product::<u64>() as usize);
        let y = next(y_dims.iter().product::<u64>() as usize);
        let mut want = vec![0_u8; od.iter().product::<u64>() as usize * 4];
        cpu::where_f32(
            &condition,
            dims_of(&c_dims),
            &bytes_of(&x),
            dims_of(&x_dims),
            &bytes_of(&y),
            dims_of(&y_dims),
            &mut want,
            dims_of(&od),
        );
        let got =
            where_on_card(&mut card, &condition, &c_dims, &x, &x_dims, &y, &y_dims).expect("Where");
        // a select moves its element: every bit
        bit_for_bit(
            &format!("where_{shape}"),
            GraphKernel::Where,
            &got,
            &want,
            true,
        );
    }
    // ---- Conv-11: one-dimensional, dilated, depthwise ----
    let conv_case = |card: &mut Card,
                     name: &str,
                     x_dims: [u64; 4],
                     w_dims: [u64; 4],
                     shape: GraphConvShape,
                     bias: bool,
                     plant: bool| {
        let x_count = x_dims.iter().product::<u64>() as usize;
        let w_count = w_dims.iter().product::<u64>() as usize;
        seed.set(seed.get() + 1);
        let (x, w) = if plant {
            (
                specials(seed.get(), x_count),
                specials(seed.get() ^ 0xa5, w_count),
            )
        } else {
            (
                finite(seed.get(), x_count),
                finite(seed.get() ^ 0xa5, w_count),
            )
        };
        let b = finite(seed.get() ^ 0x5a, w_dims[0] as usize);
        let params = cpu::ConvParams {
            group: shape.group,
            kernel: shape.kernel,
            pads: shape.pads,
            strides: shape.strides,
            dilations: shape.dilations,
        };
        let probe = ConvArguments::new(
            GraphKernel::ConvDirect,
            0,
            0,
            0,
            None,
            false,
            &x_dims,
            &w_dims,
            shape,
        )
        .expect("the shape is admitted");
        let od = probe.out_dims();
        let mut want = vec![0_u8; od.iter().product::<u64>() as usize * 4];
        cpu::conv_f32(
            &bytes_of(&x),
            dims_of(&x_dims),
            &bytes_of(&w),
            dims_of(&w_dims),
            bias.then(|| bytes_of(&b)).as_deref(),
            params,
            &mut want,
            dims_of(&od),
        );
        let mut times = Vec::new();
        for program in [
            GraphKernel::ConvDirect,
            GraphKernel::ConvDepthwise,
            GraphKernel::ConvPointwise,
            GraphKernel::ConvPointwiseTile,
            GraphKernel::ConvDepthwise3,
        ] {
            if !shape.admits(program, &x_dims, &w_dims) {
                continue;
            }
            let conv = Conv {
                x: &x,
                x_dims,
                w: &w,
                w_dims,
                bias: bias.then_some(b.as_slice()),
                shape,
                relu: false,
            };
            let (got, dims) = conv.on_card(card, program).expect("the Conv runs");
            assert_eq!(dims, od, "{name} {program:?}");
            bit_for_bit(name, program, &got, &want, false);
            // the card time of the same dispatch, buffers still in place
            let x_at = card.upload(&bytes_of(&x)).expect("x").va;
            let w_at = card.upload(&bytes_of(&w)).expect("w").va;
            let dst = card.output(want.len()).expect("dst").va;
            let arguments = ConvArguments::new(
                program, dst, x_at, w_at, None, false, &x_dims, &w_dims, shape,
            )
            .expect("arguments");
            let us = card
                .time(program, arguments.workgroups(), &arguments.kernarg(), 200)
                .expect("timed");
            times.push(format!("{program:?}={us:.1}us"));
            card.release();
        }
        println!("conv_time {name} {}", times.join(" "));
    };
    let one_d = |k: u64, d: u64, pad: u64, group: u64| GraphConvShape {
        group,
        kernel: [1, k],
        pads: [0, pad, 0, pad],
        strides: [1, 1],
        dilations: [1, d],
    };
    for &channels in &[64_u64, 256, 512] {
        for &k in &[1_u64, 3, 5, 7] {
            for &d in &[1_u64, 2, 4, 8] {
                if k == 1 && d > 1 {
                    continue;
                }
                let width = 160 + (k - 1) * d;
                conv_case(
                    &mut card,
                    &format!("conv_dw_c{channels}_k{k}_d{d}"),
                    [1, channels, 1, width],
                    [channels, 1, 1, k],
                    one_d(k, d, 0, channels),
                    true,
                    false,
                );
            }
        }
    }
    // the card time across channel counts (the workgroup count is the channel count at 160 pixels)
    for channels in [128_u64, 192, 255, 256, 257, 320, 384, 448, 1024] {
        conv_case(
            &mut card,
            &format!("conv_dw_c{channels}_k7_d1_probe"),
            [1, channels, 1, 166],
            [channels, 1, 1, 7],
            one_d(7, 1, 0, channels),
            true,
            false,
        );
    }
    conv_case(
        &mut card,
        "conv_dw_planted_k7_d4_pad",
        [2, 64, 1, 50],
        [64, 1, 1, 7],
        one_d(7, 4, 3, 64),
        true,
        true,
    );
    conv_case(
        &mut card,
        "conv_dw_stride2_k5_d2",
        [1, 64, 1, 97],
        [64, 1, 1, 5],
        GraphConvShape {
            strides: [1, 2],
            ..one_d(5, 2, 2, 64)
        },
        false,
        true,
    );
    conv_case(
        &mut card,
        "conv_dilated_2d",
        [1, 8, 21, 23],
        [16, 8, 3, 3],
        GraphConvShape {
            group: 1,
            kernel: [3, 3],
            pads: [2, 2, 2, 2],
            strides: [1, 1],
            dilations: [2, 3],
        },
        true,
        true,
    );
    conv_case(
        &mut card,
        "conv_grouped_dilated",
        [1, 64, 1, 120],
        [64, 16, 1, 3],
        one_d(3, 4, 4, 4),
        true,
        true,
    );
    for (name, c, m, h, w) in [
        (
            "conv_pointwise_c16_m32_80x80",
            16_u64,
            32_u64,
            80_u64,
            80_u64,
        ),
        ("conv_pointwise_c64_m64_40x40", 64, 64, 40, 40),
        ("conv_pointwise_c3_m100_33x17", 3, 100, 33, 17),
        ("conv_pointwise_c130_m70_9x7", 130, 70, 9, 7),
        ("conv_pointwise_c256_m144_1x160", 256, 144, 1, 160),
    ] {
        conv_case(
            &mut card,
            name,
            [2, c, h, w],
            [m, c, 1, 1],
            GraphConvShape {
                group: 1,
                kernel: [1, 1],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, 1],
            },
            true,
            name.ends_with("9x7"),
        );
    }
    conv_case(
        &mut card,
        "conv_pointwise_512_2048",
        [1, 512, 1, 160],
        [2048, 512, 1, 1],
        one_d(1, 1, 0, 1),
        true,
        false,
    );
    conv_case(
        &mut card,
        "conv_pointwise_2048_512",
        [1, 2048, 1, 160],
        [512, 2048, 1, 1],
        one_d(1, 1, 0, 1),
        true,
        false,
    );
    conv_case(
        &mut card,
        "conv_1d_dense_k7",
        [1, 144, 1, 166],
        [512, 144, 1, 7],
        one_d(7, 1, 0, 1),
        true,
        false,
    );
    conv_case(
        &mut card,
        "conv_dw_c512_k7_d1_long",
        [1, 512, 1, 1030],
        [512, 1, 1, 7],
        one_d(7, 1, 0, 512),
        true,
        false,
    );
    println!("v6 dispatches={}", card.dispatches);
}

// ---- profile version 7: the structural operators against the CPU oracle -------------------------

/// A strided copy through `geometry` from `x` (the constant list reads its own block instead);
/// `pad` asks for Pad's constant fill with those bits.
fn copy_on_card(
    card: &mut Card,
    x: &[f32],
    geometry: &GatherGeometry,
    pad: Option<u32>,
) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let block = card.upload(
        &geometry
            .encode()
            .map_err(|error| io::Error::other(format!("{error:?}")))?,
    )?;
    let dst = card.output(geometry.count() as usize * 4)?;
    let source = match geometry.payload_offset() {
        Some(offset) => block.va + offset,
        None => src.va,
    };
    let arguments = match pad {
        Some(value) => GatherArguments::pad_constant(dst.va, source, block.va, geometry, value),
        None => GatherArguments::new(
            GraphKernel::CopyStrided,
            dst.va,
            [source, 0],
            block.va,
            geometry,
            0,
        ),
    }
    .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::CopyStrided,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn embedding_on_card(
    card: &mut Card,
    table: &[f32],
    rows: u64,
    row: u64,
    ids: &[i64],
) -> io::Result<Vec<f32>> {
    let table_at = card.upload(&bytes_of(table))?;
    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let ids_at = card.upload(&id_bytes)?;
    let dst = card.output(ids.len() * row as usize * 4)?;
    let arguments =
        EmbeddingArguments::new(dst.va, table_at.va, ids_at.va, ids.len() as u64, rows, row)
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::Embedding,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn reduce_sum_on_card(card: &mut Card, x: &[f32], dims: &[u64]) -> io::Result<Vec<f32>> {
    let n = *dims.last().expect("rank");
    let rows = x.len() as u64 / n;
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output(rows as usize * 4)?;
    let arguments = GlobalPoolArguments::sums(dst.va, src.va, rows, n)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::GlobalAveragePool,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

fn layer_norm_on_card(
    card: &mut Card,
    x: &[f32],
    dims: &[u64],
    scale: &[f32],
    bias: Option<&[f32]>,
    epsilon: u32,
) -> io::Result<Vec<f32>> {
    let src = card.upload(&bytes_of(x))?;
    let scale_at = card.upload(&bytes_of(scale))?;
    let bias_at = match bias {
        Some(bias) => Some(card.upload(&bytes_of(bias))?.va),
        None => None,
    };
    let dst = card.output(x.len() * 4)?;
    let arguments = LayerNormArguments::new(dst.va, src.va, scale_at.va, bias_at, dims, epsilon)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::LayerNorm,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

/// **Profile version 7 on the card** (TF-P02-082): Expand, Tile and Pad (`edge` and `constant`) through the strided copy's
/// geometry, the float constant list read from its own block, the float fill through the unary program, the embedding lookup,
/// ReduceSum through the average pool's row sums and LayerNormalization through its own program, each against the CPU
/// backend's oracle kernels (`tenta_backend_cpu::graph_kernels`) bit for bit — every element and every NaN payload (the copies
/// move bits; the arithmetic is held to the same, payloads counted): planted NaNs with two payloads, infinities, signed zeros,
/// subnormals and the largest finite values; the shapes of the four Supertonic-3 graphs (rows of 128 to 512 channels, the
/// `[1, 1, 160]` mask broadcast, the vocoder's edge padding); indices inside, outside and at the ends of the table, negative ones.
#[test]
#[ignore = "opens /dev/kfd"]
fn version_seven_programs_are_bit_equal_to_the_cpu_oracle() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let seed = std::cell::Cell::new(0x7f07_0000_u64);
    let next = |count: usize| {
        seed.set(seed.get() + 1);
        specials(seed.get(), count)
    };
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    let count = |dims: &[u64]| dims.iter().product::<u64>() as usize;
    // ---- Expand ----
    for (x_dims, out_dims) in [
        (vec![1, 1, 160], vec![1, 256, 160]),
        (vec![256, 1], vec![2, 256, 160]),
        (vec![3], vec![4, 5, 3]),
        (vec![1], vec![7]),
        (vec![2, 1, 3, 1], vec![2, 4, 3, 5]),
        (vec![1, 144, 1], vec![2, 144, 160]),
    ] {
        let x = next(count(&x_dims));
        let mut want = vec![0_u8; count(&out_dims) * 4];
        cpu::expand_f32(
            &bytes_of(&x),
            dims_of(&x_dims),
            &mut want,
            dims_of(&out_dims),
        );
        let geometry = GatherGeometry::expand(&x_dims, &out_dims).expect("expand");
        let got = copy_on_card(&mut card, &x, &geometry, None).expect("Expand");
        bit_for_bit(
            &format!("expand_{x_dims:?}_{out_dims:?}"),
            GraphKernel::CopyStrided,
            &got,
            &want,
            true,
        );
    }
    // ---- Tile ----
    for (x_dims, out_dims) in [
        (vec![1, 1, 64], vec![2, 3, 64]),
        (vec![2, 3, 4], vec![4, 9, 8]),
        (vec![5, 1], vec![5, 7]),
        (vec![1, 128, 1], vec![1, 128, 160]),
        (vec![3, 7], vec![3, 7]),
        (vec![1, 50, 1, 2], vec![2, 100, 3, 2]),
    ] {
        let x = next(count(&x_dims));
        let mut want = vec![0_u8; count(&out_dims) * 4];
        cpu::tile_f32(
            &bytes_of(&x),
            dims_of(&x_dims),
            &mut want,
            dims_of(&out_dims),
        );
        let geometry = GatherGeometry::tile(&x_dims, &out_dims).expect("tile");
        let got = copy_on_card(&mut card, &x, &geometry, None).expect("Tile");
        bit_for_bit(
            &format!("tile_{x_dims:?}_{out_dims:?}"),
            GraphKernel::CopyStrided,
            &got,
            &want,
            true,
        );
    }
    // ---- Pad, edge and constant ----
    for (x_dims, pads) in [
        (vec![1, 64, 160], vec![0, 0, 3, 0, 0, 3]),
        (vec![1, 512, 160], vec![0, 0, 6, 0, 0, 0]),
        (vec![1, 4, 9, 7], vec![0, 0, 1, 2, 0, 0, 3, 1]),
        (vec![2, 3, 5], vec![1, 0, 2, 1, 2, 0]),
        (vec![1, 1], vec![4, 4, 4, 4]),
        (vec![3, 1, 2], vec![0, 5, 0, 0, 0, 0]),
    ] {
        let rank = x_dims.len();
        let (before, after) = pads.split_at(rank);
        let out_dims: Vec<u64> = (0..rank)
            .map(|a| before[a] + x_dims[a] + after[a])
            .collect();
        let x = next(count(&x_dims));
        for (mode, edge, value) in [
            ("edge", true, 0_u32),
            ("zero", false, 0),
            ("negzero", false, 0x8000_0000),
            ("value", false, 1.5_f32.to_bits()),
            ("nan", false, 0x7fc0_5a5a),
        ] {
            let mut want = vec![0_u8; count(&out_dims) * 4];
            cpu::pad_f32(
                &bytes_of(&x),
                dims_of(&x_dims),
                before,
                edge,
                value,
                &mut want,
                dims_of(&out_dims),
            );
            let geometry = GatherGeometry::pad(&x_dims, before, &out_dims, edge).expect("pad");
            let got =
                copy_on_card(&mut card, &x, &geometry, (!edge).then_some(value)).expect("Pad");
            bit_for_bit(
                &format!("pad_{mode}_{x_dims:?}_{pads:?}"),
                GraphKernel::CopyStrided,
                &got,
                &want,
                true,
            );
        }
    }
    // ---- the constant list and the fill ----
    for length in [1_usize, 7, 160, 1024, 4099] {
        let values: Vec<u32> = next(length).iter().map(|v| v.to_bits()).collect();
        let mut want = vec![0_u8; length * 4];
        cpu::constant_list_f32(&values, &mut want);
        let geometry = GatherGeometry::constant_list(&values).expect("list");
        let got = copy_on_card(&mut card, &[0.0], &geometry, None).expect("list");
        bit_for_bit(
            &format!("constant_list_{length}"),
            GraphKernel::CopyStrided,
            &got,
            &want,
            true,
        );
    }
    for value in [
        0_u32,
        0x8000_0000,
        1.0_f32.to_bits(),
        0x7fc0_1234,
        0xff80_0000,
        1,
    ] {
        let length = 160 * 128 + 3;
        let mut want = vec![0_u8; length * 4];
        cpu::fill_f32(value, &mut want, length);
        let got = unary_on_card(
            &mut card,
            &vec![0.0; length],
            UnaryOperation::Fill { value },
        )
        .expect("fill");
        bit_for_bit(
            &format!("fill_{value:#010x}"),
            GraphKernel::Unary,
            &got,
            &want,
            true,
        );
    }
    // ---- the embedding lookup ----
    for (rows, row) in [(100_u64, 256_u64), (37, 1), (163, 128), (5, 513)] {
        let table = next((rows * row) as usize);
        let r = rows as i64;
        let mut ids: Vec<i64> = vec![
            0,
            r - 1,
            r,
            r + 1,
            -1,
            -r,
            -r - 1,
            i64::MIN,
            i64::MAX,
            (1_i64 << 32) + 1,
            -(1_i64 << 32),
            u32::MAX as i64,
        ];
        let mut state = seed.get();
        for _ in 0..500 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ids.push(((state >> 33) as i64 % (3 * r)) - r - r / 2);
        }
        let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let mut want = vec![0_u8; ids.len() * row as usize * 4];
        cpu::embedding_f32(&bytes_of(&table), rows, row as usize, &id_bytes, &mut want);
        let got = embedding_on_card(&mut card, &table, rows, row, &ids).expect("embedding");
        bit_for_bit(
            &format!("embedding_{rows}x{row}"),
            GraphKernel::Embedding,
            &got,
            &want,
            true,
        );
    }
    // ---- ReduceSum over the last axis ----
    for dims in [
        vec![160_u64, 256],
        vec![3, 1],
        vec![7, 1000],
        vec![1, 144, 160],
        vec![2, 4093],
    ] {
        for (input, x) in [
            ("specials", next(count(&dims))),
            ("finite", finite(seed.get(), count(&dims))),
        ] {
            let mut want = vec![0_u8; count(&dims) / *dims.last().expect("rank") as usize * 4];
            cpu::reduce_sum_last_f32(&bytes_of(&x), dims_of(&dims), &mut want);
            let got = reduce_sum_on_card(&mut card, &x, &dims).expect("ReduceSum");
            bit_for_bit(
                &format!("reducesum_{input}_{dims:?}"),
                GraphKernel::GlobalAveragePool,
                &got,
                &want,
                false,
            );
        }
    }
    // ---- LayerNormalization over the last axis ----
    for dims in [
        vec![1_u64, 160, 256],
        vec![1, 128, 256],
        vec![2, 160, 512],
        vec![5, 1],
        vec![3, 33],
        vec![4, 1000],
        vec![1, 70, 128],
    ] {
        let n = *dims.last().expect("rank") as usize;
        for (input, x) in [
            ("specials", next(count(&dims))),
            ("finite", finite(seed.get() ^ 0x55, count(&dims))),
            (
                "offset",
                finite(seed.get() ^ 0xaa, count(&dims))
                    .iter()
                    .map(|v| v * 1.0e-3 + 1000.0)
                    .collect(),
            ),
        ] {
            let scale = finite(seed.get() ^ 0x5ca1e, n);
            let bias = finite(seed.get() ^ 0xb1a5, n);
            for (epsilon, with_bias) in [(1.0e-5_f32, true), (1.0e-6, false), (0.0, true)] {
                let bias_slice = with_bias.then_some(bias.as_slice());
                let mut want = vec![0_u8; x.len() * 4];
                cpu::layer_norm_f32(
                    &bytes_of(&x),
                    dims_of(&dims),
                    &bytes_of(&scale),
                    bias_slice.map(bytes_of).as_deref(),
                    epsilon.to_bits(),
                    &mut want,
                );
                let got =
                    layer_norm_on_card(&mut card, &x, &dims, &scale, bias_slice, epsilon.to_bits())
                        .expect("LayerNormalization");
                bit_for_bit(
                    &format!("layernorm_{input}_{dims:?}_eps{epsilon:e}_bias{with_bias}"),
                    GraphKernel::LayerNorm,
                    &got,
                    &want,
                    false,
                );
            }
        }
    }
    println!("v7 dispatches={}", card.dispatches);
}

// ---- the tiled pointwise product on the Supertonic-3 shapes -------------------------------------

/// **The tiled pointwise Conv on the shapes Supertonic-3 runs, bit for bit and timed, and the wave
/// product beside it on the 1x1 shapes** (TF-P02-082
/// performance slice): every shape the four graphs gave the tiled program (the estimator's 2048 → 512
/// and 512 → 2048 on two rows of 160 pixels, the vocoder's on 960, the text encoder's and the duration
/// predictor's), and edge shapes (channels not a multiple of the chunk, outputs and pixels not a
/// multiple of the tile, planes of 13 x 13, 26 x 26 and 3 x 5 whose chunks change road, planted
/// specials, with and without bias and the F1 Relu), against the CPU
/// oracle (`tenta_backend_cpu::graph_kernels::conv_f32`, the Relu as the F1 select) NaN-aware bit for
/// bit; then the card time of one dispatch (200 back to back) on each Supertonic shape.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_tiled_pointwise_conv_is_bit_equal_and_timed_on_supertonic_shapes() {
    use std::env;
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    let shape = GraphConvShape {
        group: 1,
        kernel: [1, 1],
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
    };
    let mut seed = 0x7f0b_0000_u64;
    // (name, n, c, m, h, w, bias, relu, planted, timed)
    type PointwiseCase = (
        &'static str,
        u64,
        u64,
        u64,
        u64,
        u64,
        bool,
        bool,
        bool,
        bool,
    );
    let cases: [PointwiseCase; 17] = [
        (
            "estimator_2048_512",
            2,
            2048,
            512,
            1,
            160,
            true,
            false,
            false,
            true,
        ),
        (
            "estimator_512_2048",
            2,
            512,
            2048,
            1,
            160,
            true,
            false,
            false,
            true,
        ),
        (
            "vocoder_2048_512",
            1,
            2048,
            512,
            1,
            960,
            true,
            false,
            false,
            true,
        ),
        (
            "vocoder_512_2048",
            1,
            512,
            2048,
            1,
            960,
            true,
            false,
            false,
            true,
        ),
        (
            "encoder_1024_256",
            1,
            1024,
            256,
            1,
            128,
            true,
            false,
            false,
            true,
        ),
        (
            "encoder_256_1024",
            1,
            256,
            1024,
            1,
            128,
            true,
            false,
            false,
            true,
        ),
        (
            "encoder_256_256",
            1,
            256,
            256,
            1,
            128,
            true,
            false,
            false,
            true,
        ),
        (
            "predictor_256_64",
            1,
            256,
            64,
            1,
            129,
            true,
            false,
            false,
            true,
        ),
        (
            "edge_c130_m70_9x7",
            2,
            130,
            70,
            9,
            7,
            true,
            true,
            true,
            false,
        ),
        (
            "edge_c67_m33_1x95",
            3,
            67,
            33,
            1,
            95,
            false,
            true,
            true,
            false,
        ),
        (
            "edge_c64_m64_1x1",
            1,
            64,
            64,
            1,
            1,
            true,
            false,
            true,
            false,
        ),
        (
            "edge_c257_m129_1x161",
            2,
            257,
            129,
            1,
            161,
            true,
            true,
            false,
            false,
        ),
        (
            "edge_c1031_m7_2x33",
            1,
            1031,
            7,
            2,
            33,
            false,
            false,
            true,
            false,
        ),
        (
            "edge_c96_m300_1x31",
            2,
            96,
            300,
            1,
            31,
            true,
            true,
            true,
            false,
        ),
        // planes whose pixel count is no multiple of four and whose last block passes the plane: every
        // whole chunk stages through the 16-byte loads and the general road takes over once (a detector's
        // 3x3 convolution on 13 x 13 as its patch matrix, a narrow 1x1 on 26 x 26, a plane under a tile)
        (
            "plane_c1728_m192_13x13",
            1,
            1728,
            192,
            13,
            13,
            true,
            false,
            false,
            true,
        ),
        (
            "plane_c24_m40_26x26",
            2,
            24,
            40,
            26,
            26,
            true,
            true,
            false,
            false,
        ),
        (
            "plane_c50_m7_3x5",
            3,
            50,
            7,
            3,
            5,
            false,
            false,
            false,
            false,
        ),
    ];
    // the pointwise cases, then the row convolutions the same program runs over `C · kw` virtual
    // channels (TF-P02-082 performance slice): (name, n, c, m, w, kw, [pl, pr], dw, bias, relu, planted, timed)
    type RowCase = (
        &'static str,
        u64,
        u64,
        u64,
        u64,
        u64,
        [u64; 2],
        u64,
        bool,
        bool,
        bool,
        bool,
    );
    let rows: [RowCase; 10] = [
        (
            "vocoder_dense_512_2048_k3",
            1,
            512,
            2048,
            962,
            3,
            [0, 0],
            1,
            true,
            false,
            false,
            true,
        ),
        (
            "vocoder_head_24_512_k7",
            1,
            24,
            512,
            966,
            7,
            [0, 0],
            1,
            true,
            false,
            false,
            true,
        ),
        (
            "row_c40_m70_k3_pad1",
            2,
            40,
            70,
            100,
            3,
            [1, 1],
            1,
            true,
            true,
            true,
            false,
        ),
        (
            "row_c33_m31_k5_dil2_pad3",
            1,
            33,
            31,
            77,
            5,
            [3, 2],
            2,
            false,
            true,
            true,
            false,
        ),
        (
            "row_c64_m64_k3_pad1_fast",
            2,
            64,
            64,
            200,
            3,
            [1, 1],
            1,
            true,
            false,
            false,
            false,
        ),
        (
            "row_c64_m40_k1_pad2",
            1,
            64,
            40,
            70,
            1,
            [2, 0],
            1,
            true,
            true,
            true,
            false,
        ),
        // one tap and padding on the right alone: the result is wider than the row, so it is a row
        // convolution although its kernel and its left padding say a pointwise one
        (
            "row_c64_m40_k1_pad_right",
            2,
            64,
            40,
            70,
            1,
            [0, 3],
            1,
            true,
            false,
            false,
            false,
        ),
        (
            "row_c512_m96_k3_w5",
            1,
            512,
            96,
            5,
            3,
            [1, 1],
            1,
            true,
            false,
            true,
            false,
        ),
        (
            "row_c128_m64_k4_dil3",
            1,
            128,
            64,
            300,
            4,
            [0, 0],
            3,
            false,
            false,
            false,
            false,
        ),
        (
            "row_c96_m33_k3_w33_pad2",
            3,
            96,
            33,
            33,
            3,
            [2, 2],
            1,
            true,
            true,
            true,
            false,
        ),
    ];
    let all = cases
        .iter()
        .map(|&(name, n, c, m, h, w, bias, relu, planted, timed)| {
            (
                name,
                n,
                c,
                m,
                h,
                w,
                1,
                [0, 0],
                1,
                bias,
                relu,
                planted,
                timed,
            )
        })
        .chain(rows.iter().map(
            |&(name, n, c, m, w, kw, pads, dw, bias, relu, planted, timed)| {
                (
                    name, n, c, m, 1, w, kw, pads, dw, bias, relu, planted, timed,
                )
            },
        ));
    for (name, n, c, m, h, w, kw, [pl, pr], dw, bias, relu, planted, timed) in all {
        seed += 1;
        let shape = GraphConvShape {
            kernel: [1, kw],
            pads: [0, pl, 0, pr],
            dilations: [1, dw],
            ..shape
        };
        let x_dims = [n, c, h, w];
        let w_dims = [m, c, 1, kw];
        let x_count = (n * c * h * w) as usize;
        let w_count = (m * c * kw) as usize;
        let (x, weights) = if planted {
            (specials(seed, x_count), specials(seed ^ 0xa5, w_count))
        } else {
            (finite(seed, x_count), finite(seed ^ 0xa5, w_count))
        };
        let b = finite(seed ^ 0x5a, m as usize);
        let wo = w + pl + pr - (kw - 1) * dw;
        let od = [n, m, h, wo];
        let mut want = vec![0_u8; od.iter().product::<u64>() as usize * 4];
        cpu::conv_f32(
            &bytes_of(&x),
            dims_of(&x_dims),
            &bytes_of(&weights),
            dims_of(&w_dims),
            bias.then(|| bytes_of(&b)).as_deref(),
            cpu::ConvParams {
                group: 1,
                kernel: [1, kw],
                pads: [0, pl, 0, pr],
                strides: [1, 1],
                dilations: [1, dw],
            },
            &mut want,
            dims_of(&od),
        );
        if relu {
            // the F1 select: a value that is not above zero (and not NaN) becomes +0
            for chunk in want.as_chunks_mut::<4>().0 {
                let value = f32::from_le_bytes(*chunk);
                if 0.0 >= value {
                    chunk.copy_from_slice(&0.0_f32.to_le_bytes());
                }
            }
        }
        let conv = Conv {
            x: &x,
            x_dims,
            w: &weights,
            w_dims,
            bias: bias.then_some(b.as_slice()),
            shape,
            relu,
        };
        // the tiled product, and the pointwise program (the wave product) on the shapes it admits
        for program in [GraphKernel::ConvPointwiseTile, GraphKernel::ConvPointwise] {
            if !shape.admits(program, &x_dims, &w_dims) {
                continue;
            }
            let (got, dims) = conv.on_card(&mut card, program).expect("the Conv runs");
            assert_eq!(dims, od, "{name}");
            // `TENTA_POINTWISE_TIME_ONLY` times a probe variant without judging it (diagnostic only)
            if !env::var("TENTA_POINTWISE_TIME_ONLY").is_ok_and(|value| value == "1") {
                bit_for_bit(name, program, &got, &want, false);
            }
            if timed {
                let x_at = card.upload(&bytes_of(&x)).expect("x").va;
                let w_at = card.upload(&bytes_of(&weights)).expect("w").va;
                let b_at = card.upload(&bytes_of(&b)).expect("b").va;
                let dst = card.output(want.len()).expect("dst").va;
                let arguments = ConvArguments::new(
                    program,
                    dst,
                    x_at,
                    w_at,
                    bias.then_some(b_at),
                    relu,
                    &x_dims,
                    &w_dims,
                    shape,
                )
                .expect("arguments");
                let us = card
                    .time(program, arguments.workgroups(), &arguments.kernarg(), 200)
                    .expect("timed");
                println!(
                    "pointwise_time {name} program={program:?} workgroups={} us={us:.1}",
                    arguments.workgroups()
                );
            }
        }
        card.release();
    }
}

// ---- an edge Pad folded into the depthwise Conv --------------------------------------------------

/// **The depthwise Conv with edge padding is the edge Pad then the Conv, bit for bit** (TF-P02-082
/// performance slice): every edge Pad and depthwise Conv pair of the four Supertonic-3 graphs (kernel 3,
/// 5 and 7 at dilations 1, 2, 4 and 8, the Pad of `(k − 1) · d / 2` on each side), an asymmetric Pad, a
/// Pad wider than the row and a bias with the F1 Relu, over planted specials and finite values: the
/// card's Conv with the Pad's amounts as its padding and the edge flag against the CPU oracle's
/// `pad_f32` (mode edge) then `conv_f32`, NaN-aware bit for bit.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_edge_padded_depthwise_conv_is_the_pad_then_the_conv() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    // (n, c, w, kernel, dilation, before, after, bias, relu)
    type EdgeCase = (u64, u64, u64, u64, u64, u64, u64, bool, bool);
    let cases: [EdgeCase; 10] = [
        (1, 64, 129, 5, 1, 2, 2, true, false),
        (2, 512, 160, 5, 1, 2, 2, true, false),
        (1, 256, 128, 7, 1, 3, 3, true, false),
        (2, 512, 160, 5, 2, 4, 4, true, false),
        (2, 512, 160, 5, 4, 8, 8, true, false),
        (2, 512, 160, 5, 8, 16, 16, true, false),
        (1, 512, 960, 7, 4, 12, 12, true, false),
        (1, 512, 960, 3, 1, 1, 1, false, false),
        (3, 7, 5, 7, 2, 9, 2, true, true),
        (1, 9, 33, 5, 1, 0, 4, false, true),
    ];
    let mut seed = 0x7f10_0000_u64;
    for (n, c, w, k, d, before, after, bias, relu) in cases {
        for planted in [true, false] {
            seed += 1;
            let x_count = (n * c * w) as usize;
            let (x, weights) = if planted {
                (
                    specials(seed, x_count),
                    specials(seed ^ 0xa5, (c * k) as usize),
                )
            } else {
                (finite(seed, x_count), finite(seed ^ 0xa5, (c * k) as usize))
            };
            let b = finite(seed ^ 0x5a, c as usize);
            // the oracle: the edge Pad, then the Conv without padding
            let padded_w = w + before + after;
            let mut padded = vec![0_u8; (n * c * padded_w) as usize * 4];
            cpu::pad_f32(
                &bytes_of(&x),
                dims_of(&[n, c, w]),
                &[0, 0, before],
                true,
                0,
                &mut padded,
                dims_of(&[n, c, padded_w]),
            );
            let wo = padded_w - (k - 1) * d;
            let od = [n, c, 1, wo];
            let mut want = vec![0_u8; (n * c * wo) as usize * 4];
            cpu::conv_f32(
                &padded,
                dims_of(&[n, c, 1, padded_w]),
                &bytes_of(&weights),
                dims_of(&[c, 1, 1, k]),
                bias.then(|| bytes_of(&b)).as_deref(),
                cpu::ConvParams {
                    group: c,
                    kernel: [1, k],
                    pads: [0; 4],
                    strides: [1, 1],
                    dilations: [1, d],
                },
                &mut want,
                dims_of(&od),
            );
            if relu {
                for chunk in want.as_chunks_mut::<4>().0 {
                    if 0.0 >= f32::from_le_bytes(*chunk) {
                        chunk.copy_from_slice(&0.0_f32.to_le_bytes());
                    }
                }
            }
            let shape = GraphConvShape {
                group: c,
                kernel: [1, k],
                pads: [0, before, 0, after],
                strides: [1, 1],
                dilations: [1, d],
            };
            let x_at = card.upload(&bytes_of(&x)).expect("x").va;
            let w_at = card.upload(&bytes_of(&weights)).expect("w").va;
            let b_at = card.upload(&bytes_of(&b)).expect("b").va;
            let dst = card.output(want.len()).expect("dst");
            let args = ConvArguments::new(
                GraphKernel::ConvDepthwise,
                dst.va,
                x_at,
                w_at,
                bias.then_some(b_at),
                relu,
                &[n, c, 1, w],
                &[c, 1, 1, k],
                shape,
            )
            .expect("arguments")
            .with_edge(GraphKernel::ConvDepthwise)
            .expect("the depthwise program pads by the edge");
            assert_eq!(args.out_dims(), od);
            card.run(
                GraphKernel::ConvDepthwise,
                args.workgroups(),
                &args.kernarg(),
            )
            .expect("runs");
            let got = floats(&card.read(dst).expect("read"));
            bit_for_bit(
                &format!(
                    "edge_depthwise_n{n}_c{c}_w{w}_k{k}_d{d}_pad{before}+{after}_{}",
                    if planted { "specials" } else { "finite" }
                ),
                GraphKernel::ConvDepthwise,
                &got,
                &want,
                false,
            );
            card.release();
        }
    }
}

// ---- MatMul as the tiled product -----------------------------------------------------------------

/// **MatMul through the tiled product answers the oracle and the MatMul program, and is timed**
/// (TF-P02-082 performance slice): every MatMul shape of the four Supertonic-3 graphs the plan gives the
/// tiled product (a `B` without a batch, the batch folded into `A`'s rows; the attention's two batched
/// operands, each batch its own weights) and edge shapes (`K`, `M`, `N` not multiples of the tile or of
/// the chunk, a batch of three), over planted specials and finite values: NaN-aware bit for bit against
/// the CPU oracle (`k` ascending from `+0`) and against the MatMul program; then the card time of one
/// dispatch of each (200 back to back) on the Supertonic shapes, the MatMul program's beside it.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_tiled_matmul_is_bit_equal_and_timed() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    // (a dims, b dims, timed)
    let cases: [(&[u64], &[u64], bool); 14] = [
        (&[2, 160, 512], &[512, 512], true),
        (&[2, 128, 256], &[256, 512], true),
        (&[2, 160, 512], &[512, 256], true),
        (&[2, 50, 256], &[256, 256], true),
        (&[8, 2, 160, 64], &[8, 2, 64, 128], true),
        (&[8, 2, 160, 128], &[8, 2, 128, 64], true),
        (&[2, 2, 160, 50], &[2, 2, 50, 128], true),
        (&[1, 4, 128, 64], &[1, 1, 64, 255], true),
        (&[1, 4, 128, 255], &[1, 1, 255, 64], true),
        (&[1, 2, 129, 129], &[1, 2, 129, 32], true),
        (&[3, 37, 70], &[3, 70, 19], false),
        (&[1, 33, 17], &[1, 17, 65], false),
        (&[5, 31, 16], &[16, 97], false),
        (&[64, 1031], &[1031, 33], false),
    ];
    let mut seed = 0x7f0f_0000_u64;
    for (a_dims, b_dims, timed) in cases {
        for planted in [true, false] {
            seed += 1;
            let (a_count, b_count) = (
                a_dims.iter().product::<u64>() as usize,
                b_dims.iter().product::<u64>() as usize,
            );
            let (a, b) = if planted {
                (specials(seed, a_count), specials(seed ^ 0xa5, b_count))
            } else {
                (finite(seed, a_count), finite(seed ^ 0xa5, b_count))
            };
            let (program_answer, out_dims) =
                matmul_on_card(&mut card, &a, a_dims, &b, b_dims).expect("the MatMul program runs");
            let mut want = vec![0_u8; out_dims.iter().product::<u64>() as usize * 4];
            cpu::matmul_f32(
                &bytes_of(&a),
                dims_of(a_dims),
                &bytes_of(&b),
                dims_of(b_dims),
                &mut want,
                dims_of(&out_dims),
            );
            let (a_at, b_at) = (
                card.upload(&bytes_of(&a)).expect("a").va,
                card.upload(&bytes_of(&b)).expect("b").va,
            );
            let dst = card.output(want.len()).expect("dst");
            let tiled = ConvArguments::matmul_tile(dst.va, a_at, b_at, a_dims, b_dims)
                .expect("the tiled MatMul takes the shape");
            card.run(
                GraphKernel::ConvPointwiseTile,
                tiled.workgroups(),
                &tiled.kernarg(),
            )
            .expect("runs");
            let got = floats(&card.read(dst).expect("read"));
            let label = format!(
                "matmul_tile_{a_dims:?}x{b_dims:?}_{}",
                if planted { "specials" } else { "finite" }
            );
            bit_for_bit(&label, GraphKernel::ConvPointwiseTile, &got, &want, false);
            bit_for_bit(
                &format!("{label}_vs_matmul_program"),
                GraphKernel::ConvPointwiseTile,
                &got,
                &bytes_of(&program_answer),
                false,
            );
            if timed && !planted {
                let tiled_us = card
                    .time(
                        GraphKernel::ConvPointwiseTile,
                        tiled.workgroups(),
                        &tiled.kernarg(),
                        200,
                    )
                    .expect("timed");
                let dst = card.output(want.len()).expect("dst").va;
                let lanes =
                    MatMulArguments::new(dst, a_at, b_at, a_dims, b_dims).expect("arguments");
                let lanes_us = card
                    .time(
                        GraphKernel::MatMul,
                        lanes.workgroups(),
                        &lanes.kernarg(),
                        200,
                    )
                    .expect("timed");
                println!(
                    "matmul_time {a_dims:?}x{b_dims:?} tiled_us={tiled_us:.1} matmul_program_us={lanes_us:.1}"
                );
            }
            card.release();
        }
    }
}

// ---- the tiled Transpose of the last two axes ---------------------------------------------------

/// **The tiled Transpose moves every element bit for bit, and is timed** (TF-P02-082 performance
/// slice): every last-two-axes Transpose shape the four Supertonic-3 graphs run and edge shapes (a
/// side of one, sides not a multiple of the tile, a single element, rank two), over random bit
/// patterns (every class, NaN payloads, signed zeros, subnormals), against the host's transposition
/// and the strided copy's answer, every bit; then the card time of one dispatch (200 back to back) on
/// the Supertonic shapes (the strided copy's own time is the graph profile's; timing it with this
/// batch loop stalled the queue on its first dispatch, a test-harness matter left open).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_tiled_transpose_is_bit_equal_and_timed() {
    let mut card = Card::open().expect("the card opens");
    // (dims, timed)
    let cases: [(&[u64], bool); 16] = [
        (&[2, 512, 160], true),
        (&[2, 160, 512], true),
        (&[1, 960, 512], true),
        (&[1, 512, 960], true),
        (&[1, 128, 256], true),
        (&[1, 64, 129], true),
        (&[8, 2, 128, 64], true),
        (&[1, 1, 257, 32], false),
        (&[128, 192], false),
        (&[1, 24, 6, 160], false),
        (&[3, 33, 1], false),
        (&[2, 1, 512], false),
        (&[1, 1], false),
        (&[5, 31, 33], false),
        (&[2, 2, 50, 128], false),
        (&[7, 65, 97], false),
    ];
    let mut seed = 0x7f0e_0000_u64;
    for (dims, timed) in cases {
        seed += 1;
        let n = dims.len();
        let mut perm: Vec<usize> = (0..n).collect();
        perm.swap(n - 2, n - 1);
        let count = dims.iter().product::<u64>() as usize;
        let x = specials(seed, count);
        let (rows, columns) = (dims[n - 2] as usize, dims[n - 1] as usize);
        let mut want = vec![0_f32; count];
        for b in 0..count / (rows * columns) {
            for r in 0..rows {
                for c in 0..columns {
                    want[b * rows * columns + c * rows + r] =
                        x[b * rows * columns + r * columns + c];
                }
            }
        }
        let src = card.upload(&bytes_of(&x)).expect("x").va;
        let dst = card.output(count * 4).expect("dst");
        let tiled = TransposeTileArguments::new(dst.va, src, dims, &perm).expect("arguments");
        card.run(
            GraphKernel::TransposeTile,
            tiled.workgroups(),
            &tiled.kernarg(),
        )
        .expect("runs");
        let got = floats(&card.read(dst).expect("read"));
        let name = format!("transpose_tile_{dims:?}");
        bit_for_bit(
            &name,
            GraphKernel::TransposeTile,
            &got,
            &bytes_of(&want),
            true,
        );
        let geometry = GatherGeometry::transpose(dims, &perm).expect("geometry");
        let strided = gather_on_card(&mut card, GraphKernel::CopyStrided, &[&x, &x], &geometry, 0)
            .expect("the strided copy runs");
        bit_for_bit(
            &format!("{name}_vs_strided"),
            GraphKernel::TransposeTile,
            &got,
            &bytes_of(&strided),
            true,
        );
        if timed {
            let src = card.upload(&bytes_of(&x)).expect("x").va;
            let dst = card.output(count * 4).expect("dst").va;
            let tiled = TransposeTileArguments::new(dst, src, dims, &perm).expect("arguments");
            let tiled_us = card
                .time(
                    GraphKernel::TransposeTile,
                    tiled.workgroups(),
                    &tiled.kernarg(),
                    200,
                )
                .expect("timed");
            println!("transpose_time {dims:?} tiled_us={tiled_us:.1}");
        }
        card.release();
    }
}

// ---- the elementwise chain against its own dispatches and the CPU oracle ------------------------

/// One chain on the card: `operands` (values, dims), `ops` as the chain takes them.
fn chain_on_card(
    card: &mut Card,
    out_dims: &[u64],
    operands: &[(Vec<f32>, Vec<u64>)],
    ops: &[(ChainKind, bool)],
) -> io::Result<Vec<f32>> {
    let mut placed = Vec::with_capacity(operands.len());
    for (values, dims) in operands {
        placed.push((card.upload(&bytes_of(values))?.va, dims.as_slice()));
    }
    let count = out_dims.iter().product::<u64>() as usize;
    let dst = card.output(count * 4)?;
    let probe = ChainArguments::new(0, 0, out_dims, &placed, ops)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let geometry = card.upload(
        &probe
            .block()
            .map_err(|e| io::Error::other(format!("{e:?}")))?,
    )?;
    let args = ChainArguments::new(dst.va, geometry.va, out_dims, &placed, ops)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(GraphKernel::Chain, args.workgroups(), &args.kernarg())?;
    Ok(floats(&card.read(dst)?))
}

/// The Add program's flag of a binary chain kind.
fn chain_binary_flag(kind: ChainKind) -> u32 {
    match kind {
        ChainKind::Add => 0,
        ChainKind::Mul => GRAPH_ADD_MUL,
        ChainKind::Sub => GRAPH_ADD_SUB,
        ChainKind::Div => GRAPH_ADD_DIV,
        ChainKind::Transcend(_) | ChainKind::Unary(_) | ChainKind::HardSwish { .. } => {
            unreachable!("a unary chain kind")
        }
    }
}

type ChainBinaryOracle = fn(
    &[u8],
    tenta_backend_cpu::graph_kernels::Dims,
    &[u8],
    tenta_backend_cpu::graph_kernels::Dims,
    &mut [u8],
    tenta_backend_cpu::graph_kernels::Dims,
);

/// The CPU oracle of a binary chain kind.
fn chain_binary_oracle(kind: ChainKind) -> ChainBinaryOracle {
    use tenta_backend_cpu::graph_kernels as cpu;
    match kind {
        ChainKind::Add => {
            |a, ad, b, bd, out, od| cpu::binary_f32(|p, q| p + q, a, ad, b, bd, out, od)
        }
        ChainKind::Mul => cpu::mul_f32,
        ChainKind::Sub => cpu::sub_f32,
        ChainKind::Div => cpu::div_f32,
        ChainKind::Transcend(_) | ChainKind::Unary(_) | ChainKind::HardSwish { .. } => {
            unreachable!("a unary chain kind")
        }
    }
}

/// The CPU oracle of a unary chain kind.
fn chain_unary_oracle(kind: ChainKind) -> fn(&[u8], &mut [u8], usize) {
    use tenta_backend_cpu::graph_kernels as cpu;
    match kind {
        ChainKind::Transcend(TranscendOperation::Erf) => cpu::erf_f32,
        ChainKind::Transcend(TranscendOperation::Tanh) => cpu::tanh_f32,
        ChainKind::Transcend(TranscendOperation::Sin) => cpu::sin_f32,
        ChainKind::Transcend(TranscendOperation::Cos) => cpu::cos_f32,
        ChainKind::Transcend(TranscendOperation::Exp) => cpu::exp_f32,
        ChainKind::Transcend(TranscendOperation::Softplus) => cpu::softplus_f32,
        ChainKind::Unary(UnaryOperation::Relu) => cpu::relu_f32,
        ChainKind::Unary(UnaryOperation::Sigmoid) => cpu::sigmoid_f32,
        ChainKind::Unary(UnaryOperation::Sqrt) => cpu::sqrt_f32,
        ChainKind::Unary(UnaryOperation::Square) => cpu::square_f32,
        ChainKind::Unary(UnaryOperation::Reciprocal) => cpu::reciprocal_f32,
        _ => unreachable!("not a unary chain kind"),
    }
}

/// **Chains through unary nodes answer their dispatches' bits** (TF-P02-082, the second chain slice):
/// the GELU of every Supertonic-3 graph as one chain (a quotient by a scalar, Erf, a sum, the product
/// with the Conv's output on the stream's right, a product), unary heads (Sigmoid or Relu, then a
/// broadcast product, Tanh and a sum), every transcendental and Unary operator the chain program runs in
/// one seven-operation chain, and a mixed chain of reciprocals, squares, Erf, Relu and sums, each over planted
/// specials (every class, NaN payloads, signed zeros, subnormals) and finite values. Every element is
/// compared **bit for bit, NaN payloads included**, with the same nodes run as their own Add-, Transcend-
/// and Unary-program dispatches on the card, and NaN-aware with the CPU oracle composed the same way
/// (but through Sigmoid, whose program's class against the oracle is `ulp4-or-flush`).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_chain_program_with_unary_nodes_is_bit_equal_to_its_dispatches() {
    use ChainKind::{Add, Div, Mul, Sub, Transcend, Unary};
    use TranscendOperation as T;
    use UnaryOperation as U;
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    // (name, result dims, operand dims of the binary nodes (the head's two, or one for a unary head;
    // then one a later binary node), operations)
    type UnaryChainCase = (
        &'static str,
        Vec<u64>,
        Vec<Vec<u64>>,
        Vec<(ChainKind, bool)>,
    );
    let cases: Vec<UnaryChainCase> = vec![
        (
            "gelu_estimator",
            vec![2, 2048, 160],
            vec![
                vec![2, 2048, 160],
                vec![],
                vec![],
                vec![2, 2048, 160],
                vec![],
            ],
            vec![
                (Div, false),
                (Transcend(T::Erf), false),
                (Add, false),
                (Mul, true),
                (Mul, false),
            ],
        ),
        (
            "unary_head",
            vec![3, 5, 7],
            vec![vec![3, 5, 7], vec![5, 1], vec![7]],
            vec![
                (Unary(U::Sigmoid), false),
                (Mul, false),
                (Transcend(T::Tanh), false),
                (Add, true),
            ],
        ),
        (
            "relu_head",
            vec![3, 5, 7],
            vec![vec![3, 5, 7], vec![5, 1], vec![7]],
            vec![
                (Unary(U::Relu), false),
                (Mul, false),
                (Transcend(T::Tanh), false),
                (Add, true),
            ],
        ),
        (
            "every_unary",
            vec![4099],
            vec![vec![4099], vec![1]],
            vec![
                (Div, false),
                (Transcend(T::Sin), false),
                (Transcend(T::Cos), false),
                (Transcend(T::Exp), false),
                (Transcend(T::Softplus), false),
                (Unary(U::Relu), false),
                (Unary(U::Sqrt), false),
            ],
        ),
        (
            "mixed",
            vec![2, 512, 160],
            vec![vec![2, 512, 160], vec![1, 512, 1], vec![2, 1, 160], vec![]],
            vec![
                (Mul, false),
                (Unary(U::Reciprocal), false),
                (Unary(U::Square), false),
                (Transcend(T::Erf), false),
                (Sub, true),
                (Unary(U::Relu), false),
                (Add, false),
            ],
        ),
    ];
    let mut seed = 0x7f0d_0000_u64;
    for (name, out_dims, binary_dims, ops) in &cases {
        let count = out_dims.iter().product::<u64>() as usize;
        for planted in [true, false] {
            let values: Vec<(Vec<f32>, Vec<u64>)> = binary_dims
                .iter()
                .map(|dims| {
                    seed += 1;
                    let n = dims.iter().product::<u64>().max(1) as usize;
                    let values = if planted {
                        specials(seed, n)
                    } else {
                        finite(seed, n)
                    };
                    (values, dims.clone())
                })
                .collect();
            // the chain's operands: a unary node's slot repeats operand 0, as the plan writes it
            let mut operands = Vec::with_capacity(ops.len() + 1);
            let mut next = values.iter();
            let head = next.next().expect("operand 0").clone();
            operands.push(head.clone());
            operands.push(if ops[0].0.is_unary() {
                head.clone()
            } else {
                next.next().expect("operand 1").clone()
            });
            for (kind, _) in &ops[1..] {
                operands.push(if kind.is_unary() {
                    head.clone()
                } else {
                    next.next().expect("an operand").clone()
                });
            }
            // the road the chain replaces, on the card and on the oracle
            let unary_road = |card: &mut Card, kind: ChainKind, x: &[f32]| match kind {
                Transcend(operation) => transcend_on_card(card, x, operation),
                Unary(operation) => unary_on_card(card, x, operation),
                _ => unreachable!(),
            };
            let unary_want = |kind: ChainKind, x: &[u8]| {
                let mut out = vec![0_u8; x.len()];
                chain_unary_oracle(kind)(x, &mut out, x.len() / 4);
                out
            };
            let (mut road, mut want) = if ops[0].0.is_unary() {
                (
                    unary_road(&mut card, ops[0].0, &operands[0].0).expect("head"),
                    unary_want(ops[0].0, &bytes_of(&operands[0].0)),
                )
            } else {
                let road = binary_on_card(
                    &mut card,
                    &operands[0].0,
                    &operands[0].1,
                    &operands[1].0,
                    &operands[1].1,
                    chain_binary_flag(ops[0].0),
                )
                .expect("head");
                let mut want = vec![0_u8; count * 4];
                chain_binary_oracle(ops[0].0)(
                    &bytes_of(&operands[0].0),
                    dims_of(&operands[0].1),
                    &bytes_of(&operands[1].0),
                    dims_of(&operands[1].1),
                    &mut want,
                    dims_of(out_dims),
                );
                (road, want)
            };
            for (op, (kind, right)) in ops.iter().enumerate().skip(1) {
                if kind.is_unary() {
                    road = unary_road(&mut card, *kind, &road).expect("a unary node");
                    want = unary_want(*kind, &want);
                    continue;
                }
                let (side, side_dims) = &operands[op + 1];
                let (a, a_dims, b, b_dims) = if *right {
                    (
                        side.clone(),
                        side_dims.clone(),
                        road.clone(),
                        out_dims.clone(),
                    )
                } else {
                    (
                        road.clone(),
                        out_dims.clone(),
                        side.clone(),
                        side_dims.clone(),
                    )
                };
                road = binary_on_card(
                    &mut card,
                    &a,
                    &a_dims,
                    &b,
                    &b_dims,
                    chain_binary_flag(*kind),
                )
                .expect("a binary node");
                let stream = floats(&want);
                let (a, a_dims, b, b_dims) = if *right {
                    (side.clone(), side_dims.clone(), stream, out_dims.clone())
                } else {
                    (stream, out_dims.clone(), side.clone(), side_dims.clone())
                };
                let mut next = vec![0_u8; want.len()];
                chain_binary_oracle(*kind)(
                    &bytes_of(&a),
                    dims_of(&a_dims),
                    &bytes_of(&b),
                    dims_of(&b_dims),
                    &mut next,
                    dims_of(out_dims),
                );
                want = next;
            }
            card.release();
            let got = chain_on_card(&mut card, out_dims, &operands, ops).expect("the chain runs");
            let label = format!(
                "chain_unary_{name}_{}",
                if planted { "specials" } else { "finite" }
            );
            bit_for_bit(
                &format!("{label}_vs_dispatches"),
                GraphKernel::Chain,
                &got,
                &bytes_of(&road),
                true,
            );
            // the Sigmoid program's class against the oracle is `ulp4-or-flush` (its own controls judge
            // it); a chain through it is held to the dispatches' bits alone
            if !ops.iter().any(|(kind, _)| *kind == Unary(U::Sigmoid)) {
                bit_for_bit(
                    &format!("{label}_vs_oracle"),
                    GraphKernel::Chain,
                    &got,
                    &want,
                    false,
                );
            }
            card.release();
        }
    }
}

/// **The chain program answers its dispatches' bits** (TF-P02-082 performance slice): every chain
/// Supertonic-3's estimator and vocoder form (an Add of a scalar then two products over `[2, 2048,
/// 160]`; a product with the stream second, sums and products with `[2, 1, 160]` and `[2, 512, 1]`
/// operands over `[2, 512, 160]`; rank four with a `[2, 128, 32]` operand), chains of every kind with
/// the stream on either side, a seven-operation chain, scalars and rank one, over random bit patterns
/// (every class, NaN payloads, signed zeros, subnormals) and finite values. Each is compared **bit for
/// bit, NaN payloads included**, with the same operations run one Add-program dispatch after another
/// on the card (the road the chain replaces), and NaN-aware with the CPU oracle composed the same way.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_chain_program_is_bit_equal_to_its_dispatches() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    let flag = chain_binary_flag;
    let oracle = chain_binary_oracle;
    use ChainKind::{Add, Div, Mul, Sub};
    // (name, result dims, operand dims (head two, then one an operation), operations)
    type ChainCase = (
        &'static str,
        Vec<u64>,
        Vec<Vec<u64>>,
        Vec<(ChainKind, bool)>,
    );
    let cases: Vec<ChainCase> = vec![
        (
            "estimator_gelu_scale",
            vec![2, 2048, 160],
            vec![vec![2, 2048, 160], vec![], vec![2, 2048, 160], vec![]],
            vec![(Add, false), (Mul, true), (Mul, false)],
        ),
        (
            "estimator_mask_chain",
            vec![2, 512, 160],
            vec![
                vec![1, 512, 1],
                vec![2, 512, 160],
                vec![2, 512, 160],
                vec![2, 1, 160],
                vec![2, 512, 1],
                vec![2, 1, 160],
                vec![2, 1, 160],
            ],
            vec![
                (Mul, false),
                (Add, false),
                (Mul, false),
                (Add, false),
                (Mul, false),
                (Mul, false),
            ],
        ),
        (
            "estimator_rank_four",
            vec![8, 2, 128, 32],
            vec![vec![8, 2, 128, 32], vec![2, 128, 32], vec![8, 2, 128, 32]],
            vec![(Mul, false), (Add, true)],
        ),
        (
            "every_kind_both_sides",
            vec![3, 5, 7, 11],
            vec![
                vec![3, 5, 7, 11],
                vec![1, 5, 1, 11],
                vec![7, 1],
                vec![],
                vec![3, 1, 1, 1],
                vec![3, 5, 7, 11],
                vec![11],
                vec![5, 7, 11],
            ],
            vec![
                (Div, false),
                (Sub, true),
                (Div, true),
                (Sub, false),
                (Mul, true),
                (Add, true),
                (Div, false),
            ],
        ),
        (
            "rank_one",
            vec![4099],
            vec![vec![4099], vec![4099], vec![1]],
            vec![(Sub, false), (Div, true)],
        ),
        (
            "scalar_result",
            vec![1],
            vec![vec![1], vec![], vec![1]],
            vec![(Div, false), (Add, true)],
        ),
    ];
    let mut seed = 0x7f0c_0000_u64;
    for (name, out_dims, operand_dims, ops) in &cases {
        for planted in [true, false] {
            let operands: Vec<(Vec<f32>, Vec<u64>)> = operand_dims
                .iter()
                .map(|dims| {
                    seed += 1;
                    let count = dims.iter().product::<u64>().max(1) as usize;
                    let values = if planted {
                        specials(seed, count)
                    } else {
                        finite(seed, count)
                    };
                    (values, dims.clone())
                })
                .collect();
            // the road it replaces: one Add-program dispatch an operation on the card, and the oracle
            let mut road = binary_on_card(
                &mut card,
                &operands[0].0,
                &operands[0].1,
                &operands[1].0,
                &operands[1].1,
                flag(ops[0].0),
            )
            .expect("head");
            let mut want = vec![0_u8; out_dims.iter().product::<u64>() as usize * 4];
            oracle(ops[0].0)(
                &bytes_of(&operands[0].0),
                dims_of(&operands[0].1),
                &bytes_of(&operands[1].0),
                dims_of(&operands[1].1),
                &mut want,
                dims_of(out_dims),
            );
            for (op, (kind, right)) in ops.iter().enumerate().skip(1) {
                let (side, side_dims) = &operands[op + 1];
                let (a, a_dims, b, b_dims) = if *right {
                    (
                        side.clone(),
                        side_dims.clone(),
                        road.clone(),
                        out_dims.clone(),
                    )
                } else {
                    (
                        road.clone(),
                        out_dims.clone(),
                        side.clone(),
                        side_dims.clone(),
                    )
                };
                road = binary_on_card(&mut card, &a, &a_dims, &b, &b_dims, flag(*kind))
                    .expect("an operation");
                let stream = floats(&want);
                let (a, a_dims, b, b_dims) = if *right {
                    (side.clone(), side_dims.clone(), stream, out_dims.clone())
                } else {
                    (stream, out_dims.clone(), side.clone(), side_dims.clone())
                };
                let mut next = vec![0_u8; want.len()];
                oracle(*kind)(
                    &bytes_of(&a),
                    dims_of(&a_dims),
                    &bytes_of(&b),
                    dims_of(&b_dims),
                    &mut next,
                    dims_of(out_dims),
                );
                want = next;
            }
            card.release();
            let got = chain_on_card(&mut card, out_dims, &operands, ops).expect("the chain runs");
            let label = format!(
                "chain_{name}_{}",
                if planted { "specials" } else { "finite" }
            );
            bit_for_bit(
                &format!("{label}_vs_dispatches"),
                GraphKernel::Chain,
                &got,
                &bytes_of(&road),
                true,
            );
            bit_for_bit(
                &format!("{label}_vs_oracle"),
                GraphKernel::Chain,
                &got,
                &want,
                false,
            );
            card.release();
        }
    }
}

/// One pick program over `x` as `rows` rows of `n`: the tokens (`int64`, eight bytes a row) or the values (`f32`).
fn row_pick_on_card(card: &mut Card, x: &[f32], n: u64, pick: PickResult) -> io::Result<Vec<u8>> {
    let rows = x.len() as u64 / n;
    let width = if pick == PickResult::Token { 8 } else { 4 };
    let src = card.upload(&bytes_of(x))?;
    let dst = card.output(rows as usize * width)?;
    let arguments = RowPickArguments::new(dst.va, src.va, &[rows, n], pick)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    card.run(
        GraphKernel::RowPick,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = card.read(dst)?;
    card.release();
    Ok(out)
}

/// **The row pick answers `GreedyPickRepr::of_row` bit for bit** (ADR-0045 amendment of 2026-11-04): the token as `int64` and the
/// value as `f32` of ArgMax-11 and ReduceMax-11 over the last axis, on the 19 hand-derived conformance rows, random rows of widths
/// 1 to 70 and the block edges (100, 255 to 257, 511 to 513, 1000) with NaN, both infinities, both zeros and ties, and the
/// recognition head `[160, 18385]`; every row is the same bits alone as among the others, whatever the row count.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_row_pick_follows_the_rule_on_the_card() {
    use tenta_device::plugin::repr::GreedyPickRepr;
    let mut card = Card::open().expect("the card opens");
    let check = |card: &mut Card, label: &str, x: &[f32], n: u64| {
        let tokens = row_pick_on_card(card, x, n, PickResult::Token).expect("ArgMax");
        let values = row_pick_on_card(card, x, n, PickResult::Value).expect("ReduceMax");
        for (r, row) in x.chunks_exact(n as usize).enumerate() {
            let want = GreedyPickRepr::of_row(row);
            let token = u64::from_le_bytes(tokens[r * 8..r * 8 + 8].try_into().unwrap());
            let value = u32::from_le_bytes(values[r * 4..r * 4 + 4].try_into().unwrap());
            assert_eq!(token, u64::from(want.token), "{label} row {r}: token");
            assert_eq!(value, want.value, "{label} row {r}: value bits");
        }
    };
    // the conformance pack, each row alone (a row count of one) and all of equal width together
    for (k, (row, token, value)) in GreedyPickRepr::conformance_rows().into_iter().enumerate() {
        let n = row.len() as u64;
        let tokens = row_pick_on_card(&mut card, &row, n, PickResult::Token).expect("ArgMax");
        let values = row_pick_on_card(&mut card, &row, n, PickResult::Value).expect("ReduceMax");
        assert_eq!(
            u64::from_le_bytes(tokens[..8].try_into().unwrap()),
            u64::from(token),
            "pack row {k}"
        );
        assert_eq!(
            u32::from_le_bytes(values[..4].try_into().unwrap()),
            value,
            "pack row {k}: value"
        );
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut widths: Vec<u64> = (1..=70).collect();
    widths.extend([100, 255, 256, 257, 511, 512, 513, 1000]);
    for n in widths {
        let rows = 9_u64;
        let x: Vec<f32> = (0..rows * n)
            .map(|_| match next() % 11 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 0.0,
                4 => -0.0,
                // subnormals (denormals are kept: a comparison must see them)
                9 => f32::from_bits((next() % 8) as u32 + 1),
                10 => -f32::from_bits((next() % 8) as u32 + 1),
                5 => (next() % 3) as f32,
                _ => (next() >> 40) as f32 / (1_u64 << 24) as f32 - 0.5,
            })
            .collect();
        check(&mut card, &format!("width {n}"), &x, n);
        // each row alone is the same bits as among the others
        for row in x.chunks_exact(n as usize).take(3) {
            let alone = row_pick_on_card(&mut card, row, n, PickResult::Token).expect("alone");
            let want = GreedyPickRepr::of_row(row);
            assert_eq!(
                u64::from_le_bytes(alone[..8].try_into().unwrap()),
                u64::from(want.token),
                "alone, width {n}"
            );
        }
    }
    // the recognition head
    let (rows, last) = (160_u64, 18385_u64);
    let mut head: Vec<f32> = (0..rows * last)
        .map(|_| (next() >> 40) as f32 / (1_u64 << 24) as f32 * 1e-3)
        .collect();
    for r in 0..rows as usize {
        head[r * last as usize + r * 97] = 0.5 + r as f32 * 1e-3;
    }
    head[last as usize + 5] = 0.9;
    head[last as usize + 18000] = 0.9;
    for v in &mut head[3 * last as usize..4 * last as usize] {
        *v = f32::NAN;
    }
    check(&mut card, "recognition head", &head, last);
    let tokens = row_pick_on_card(&mut card, &head, last, PickResult::Token).expect("ArgMax");
    assert_eq!(
        u64::from_le_bytes(tokens[8..16].try_into().unwrap()),
        5,
        "a tie goes to the lowest index"
    );
    assert_eq!(
        u64::from_le_bytes(tokens[24..32].try_into().unwrap()),
        u64::from(u32::MAX),
        "a row of nothing but NaN"
    );
}

/// **Diagnostic: the row pick over the recognition head `[160, 18385]` on the card**, a dispatch with its wait, the median of 200,
/// beside the copy-back of the row (11.7 MB) it replaces. Prints; asserts nothing about time.
#[test]
#[ignore = "opens /dev/kfd; a diagnostic"]
fn diagnostic_row_pick_time_on_the_recognition_head() {
    let mut card = Card::open().expect("the card opens");
    let (rows, n) = (160_u64, 18385_u64);
    let x: Vec<f32> = (0..rows * n).map(|i| (i % 977) as f32 * 1e-3).collect();
    let src = card.upload(&bytes_of(&x)).expect("source");
    let mut medians = Vec::new();
    for pick in [PickResult::Token, PickResult::Value] {
        let width = if pick == PickResult::Token { 8 } else { 4 };
        let dst = card.output(rows as usize * width).expect("destination");
        let arguments = RowPickArguments::new(dst.va, src.va, &[rows, n], pick).expect("arguments");
        let mut times = Vec::new();
        for _ in 0..200 {
            let began = std::time::Instant::now();
            card.run(
                GraphKernel::RowPick,
                arguments.workgroups(),
                &arguments.kernarg(),
            )
            .expect("a dispatch");
            times.push(began.elapsed());
        }
        times.sort();
        medians.push((pick, times[times.len() / 2]));
    }
    let began = std::time::Instant::now();
    let copied = card.read(src).expect("copy back");
    let copy = began.elapsed();
    let began = std::time::Instant::now();
    let mut sink = 0_u64;
    for row in copied.chunks_exact(n as usize * 4) {
        let floats: Vec<f32> = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        sink += u64::from(tenta_device::plugin::repr::GreedyPickRepr::of_row(&floats).token);
    }
    println!(
        "row-pick-amd head [160,18385]: token {:?} value {:?} (dispatch + wait, median of 200); copy-back of the 11.7 MB {:?}; host scan of it {:?} (sink {sink})",
        medians[0].1,
        medians[1].1,
        copy,
        began.elapsed()
    );
}

// ---- a Conv as its patch matrix and the tiled product (the YOLOX lowering) ---------------------

/// The patch matrix `[N, C · kh · kw, Ho, Wo]` of a group-one Conv on the host: row
/// `(c · kh + i) · kw + j`, column `(oh, ow)` is the input at the tap's dilated, strided position, `+0`
/// in the padding.
fn host_patches(conv: &Conv<'_>, out: [u64; 4]) -> Vec<f32> {
    let [n, c, h, w] = conv.x_dims;
    let [_, _, kh, kw] = conv.w_dims;
    let [_, _, ho, wo] = out;
    let [pt, pl, _, _] = conv.shape.pads.map(|e| e as i64);
    let [sh, sw] = conv.shape.strides;
    let [dh, dw] = conv.shape.dilations;
    let mut patches = Vec::with_capacity((n * c * kh * kw * ho * wo) as usize);
    for batch in 0..n {
        for channel in 0..c {
            for i in 0..kh {
                for j in 0..kw {
                    for oh in 0..ho {
                        for ow in 0..wo {
                            let y = (oh * sh + i * dh) as i64 - pt;
                            let x = (ow * sw + j * dw) as i64 - pl;
                            patches.push(if y >= 0 && y < h as i64 && x >= 0 && x < w as i64 {
                                conv.x[(((batch * c + channel) * h + y as u64) * w + x as u64)
                                    as usize]
                            } else {
                                0.0
                            });
                        }
                    }
                }
            }
        }
    }
    patches
}

/// **The pointwise Conv, the wave product, answers the direct program's bits and the tiled product's**
/// (TF-P02-104): over shapes that reach every road of the wave (no whole chunk: one to four input
/// channels; one, two, three, four and five whole chunks, so the loads ahead run dry before, at and
/// after the walk's first turn; a last channel walked alone and four of them; output channels below,
/// at and past a wave's eight with a ragged last tile; planes of one pixel, of an odd count, of 63, 64
/// and 65 pixels, so a lane's second pixel lies past the plane; batches of two and three), with and
/// without the bias, the F1 Relu and the SiLU epilogue in both orders, over planted specials (NaN,
/// infinities, signed zeros, subnormals) and calm values, the wave's outputs equal the direct
/// program's and the tiled product's NaN-aware bit for bit: each output's sum takes the input channels
/// ascending from `+0` with one rounded product and one rounded sum a term on all three.
///
/// **The narrow wave answers the wide wave's bits, a NaN's payload among them** (the same instructions
/// on the same operands in the same order): every case runs on `ConvPointwiseNarrow` too. The plan
/// chooses between the two waves by a Conv's own outputs (`plugin::graph::POINTWISE_WAVE_WIDE_OUTPUTS`),
/// so this test is what holds every choice to one answer. Its shapes reach every road of the narrow
/// wave's loads: a set of two chunks loaded whole, a last whole chunk loaded alone, at the first turn
/// and after it (six to twelve whole chunks), and output channels below, at and past its four.
///
/// **Mutations** (the generator's narrow wave): the second chunk of a set walked with the first's
/// weights; a set loaded into the registers of the set being walked; the lone last chunk loaded into
/// the other set; the walk's wait on its weights dropped. The host's tile of the narrow wave counted
/// in eight channels.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_pointwise_wave_answers_the_direct_and_the_tiled_bits() {
    let mut card = Card::open().expect("the card opens");
    let shape = GraphConvShape {
        group: 1,
        kernel: [1, 1],
        pads: [0; 4],
        strides: [1, 1],
        dilations: [1, 1],
    };
    // (n, c, m, h, w)
    let mut shapes: Vec<[u64; 5]> = Vec::new();
    for c in [
        1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 25, 28, 29, 33, 37, 41, 45, 49,
    ] {
        shapes.push([1, c, 11, 5, 7]);
    }
    for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 51] {
        shapes.push([1, 22, m, 3, 9]);
    }
    for (h, w) in [(1, 1), (1, 2), (1, 3), (7, 9), (8, 8), (5, 13), (1, 129)] {
        shapes.push([1, 10, 12, h, w]);
    }
    shapes.push([2, 19, 13, 9, 9]);
    shapes.push([3, 6, 5, 3, 5]);
    shapes.push([1, 288, 64, 20, 20]);
    shapes.push([2, 144, 33, 13, 13]);
    let calm = |seed: u64, count: usize| -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32) / 4_194_304.0 - 2.0
            })
            .collect()
    };
    // (bias, relu, silu)
    let epilogues: [(bool, bool, Option<bool>); 6] = [
        (false, false, None),
        (true, false, None),
        (true, true, None),
        (false, true, None),
        (true, false, Some(false)),
        (false, false, Some(true)),
    ];
    let mut compared = 0_usize;
    for (index, [n, c, m, h, w]) in shapes.into_iter().enumerate() {
        for planted in [false, true] {
            let seed = 0x9040_0000_u64 + 2 * index as u64 + u64::from(planted);
            let (x_count, w_count) = ((n * c * h * w) as usize, (m * c) as usize);
            let (x, weights, b) = if planted {
                (
                    specials(seed, x_count),
                    specials(seed ^ 0xa5, w_count),
                    specials(seed ^ 0x5a, m as usize),
                )
            } else {
                (
                    calm(seed, x_count),
                    calm(seed ^ 0xa5, w_count),
                    calm(seed ^ 0x5a, m as usize),
                )
            };
            let (x_dims, w_dims) = ([n, c, h, w], [m, c, 1, 1]);
            let x_at = card.upload(&bytes_of(&x)).expect("x").va;
            let w_at = card.upload(&bytes_of(&weights)).expect("w").va;
            let b_at = card.upload(&bytes_of(&b)).expect("b").va;
            for (biased, relu, silu) in epilogues {
                let mut outputs = Vec::new();
                for program in [
                    GraphKernel::ConvPointwise,
                    GraphKernel::ConvDirect,
                    GraphKernel::ConvPointwiseTile,
                    GraphKernel::ConvPointwiseNarrow,
                ] {
                    assert!(shape.admits(program, &x_dims, &w_dims));
                    let dst = card.output((n * m * h * w) as usize * 4).expect("dst");
                    let args = ConvArguments::new(
                        program,
                        dst.va,
                        x_at,
                        w_at,
                        biased.then_some(b_at),
                        relu,
                        &x_dims,
                        &w_dims,
                        shape,
                    )
                    .expect("arguments");
                    let args = match silu {
                        Some(first) => args.with_silu(program, first).expect("silu"),
                        None => args,
                    };
                    assert_eq!(args.out_dims(), [n, m, h, w]);
                    card.run(program, args.workgroups(), &args.kernarg())
                        .expect("runs");
                    outputs.push(floats(&card.read(dst).expect("read")));
                }
                for (other, name) in [(1, "direct"), (2, "tiled")] {
                    let wrong = outputs[0].iter().zip(&outputs[other]).position(|(a, b)| {
                        a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())
                    });
                    assert_eq!(
                        wrong, None,
                        "n={n} c={c} m={m} {h}x{w} planted={planted} bias={biased} relu={relu} silu={silu:?}: the wave against the {name} program"
                    );
                    // a NaN is a NaN on both
                    assert!(
                        outputs[0]
                            .iter()
                            .zip(&outputs[other])
                            .all(|(a, b)| a.is_nan() == b.is_nan())
                    );
                }
                // the narrow wave: every bit, a NaN's payload too
                let wrong = outputs[0]
                    .iter()
                    .zip(&outputs[3])
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    wrong, None,
                    "n={n} c={c} m={m} {h}x{w} planted={planted} bias={biased} relu={relu} silu={silu:?}: the narrow wave against the wide one"
                );
                compared += outputs[0].len();
            }
            card.release();
        }
    }
    println!(
        "pointwise-wave compared_outputs={compared} against the direct and the tiled programs and the narrow wave"
    );
}

/// **A group-one Conv as its patch matrix and the product over it answers the direct program's bits**
/// (the YOLOX lowering of TF-P02-080, `plugin::graph::patch_steps`): for every 3x3 Conv YOLOX-tiny runs
/// on the direct program (13 shapes), the PP-OCR detector's 96 → 24 3x3 Convs at its four pyramid levels,
/// and shapes with dilation, asymmetric padding, a batch of two and planted specials (NaN, infinities,
/// signed zeros, subnormals), the `ConvPatches` program writes the host's patch matrix bit for bit
/// (every padding position `+0`), and the pointwise program (the wave product, which the plan runs) over
/// it answers the direct program's outputs bit
/// for bit, NaN-aware (a NaN's payload may differ: the bias is added on the other side). Prints the card
/// time of one dispatch of each (`reps` back to back): the direct Conv, the patch matrix, the product,
/// and the tiled product the wave replaced there.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_patch_lowering_answers_the_direct_conv_bits() {
    let mut card = Card::open().expect("the card opens");
    // (n, c, m, h, w, kernel, pads [t, l, b, r], stride, dilation, planted, relu, bias)
    type Case = (
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        [u64; 4],
        u64,
        u64,
        bool,
        bool,
        bool,
    );
    let mut cases: Vec<Case> = Vec::new();
    // YOLOX-tiny's direct Convs (c, m, side, stride)
    for (c, m, side, stride) in [
        (12, 24, 208, 1),
        (24, 48, 208, 2),
        (24, 24, 104, 1),
        (48, 96, 104, 2),
        (48, 48, 52, 1),
        (96, 192, 52, 2),
        (96, 96, 26, 1),
        (192, 384, 26, 2),
        (192, 192, 13, 1),
        (96, 96, 52, 2),
        (192, 192, 26, 2),
        (96, 96, 52, 1),
        (96, 96, 13, 1),
    ] {
        cases.push((
            1, c, m, side, side, 3, [1; 4], stride, 1, false, false, true,
        ));
    }
    // the PP-OCR detector's 96 -> 24 Convs at 960
    for side in [30, 60, 120, 240] {
        cases.push((1, 96, 24, side, side, 3, [1; 4], 1, 1, false, false, true));
    }
    // dilation, asymmetric padding, a wide kernel, a batch, specials, no bias
    cases.push((1, 16, 20, 19, 23, 3, [2; 4], 1, 2, false, true, true));
    cases.push((1, 9, 33, 21, 17, 5, [0, 2, 1, 1], 2, 1, false, false, false));
    cases.push((2, 24, 40, 15, 15, 3, [1; 4], 1, 1, false, true, true));
    cases.push((1, 33, 70, 17, 17, 3, [1; 4], 1, 1, true, true, true));
    cases.push((1, 40, 31, 23, 23, 3, [1; 4], 2, 1, true, true, false));
    let reps = std::env::var("TENTA_PATCH_REPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(50_u32);
    let (mut direct_sum, mut lowered_sum) = (0.0_f64, 0.0_f64);
    for (index, (n, c, m, h, w, k, pads, stride, dilation, planted, relu, biased)) in
        cases.into_iter().enumerate()
    {
        let seed = 0x9010_0000_u64 + index as u64;
        let x_count = (n * c * h * w) as usize;
        let w_count = (m * c * k * k) as usize;
        let (x, weights) = if planted {
            (specials(seed, x_count), specials(seed ^ 0xa5, w_count))
        } else {
            (finite(seed, x_count), finite(seed ^ 0xa5, w_count))
        };
        let b = finite(seed ^ 0x5a, m as usize);
        let conv = Conv {
            x: &x,
            x_dims: [n, c, h, w],
            w: &weights,
            w_dims: [m, c, k, k],
            bias: biased.then_some(b.as_slice()),
            shape: GraphConvShape {
                group: 1,
                kernel: [k, k],
                pads,
                strides: [stride, stride],
                dilations: [dilation, dilation],
            },
            relu,
        };
        let (want, dims) = conv
            .on_card(&mut card, GraphKernel::ConvDirect)
            .expect("the direct Conv runs");
        card.release();
        // the two dispatches the lowering runs, on buffers of their own
        let x_at = card.upload(&bytes_of(&x)).expect("x").va;
        let w_at = card.upload(&bytes_of(&weights)).expect("w").va;
        let b_at = card.upload(&bytes_of(&b)).expect("b").va;
        let patches = ConvArguments::new(
            GraphKernel::ConvPatches,
            0,
            x_at,
            w_at,
            None,
            false,
            &conv.x_dims,
            &conv.w_dims,
            conv.shape,
        )
        .expect("the patch matrix's arguments");
        let patch_dims = patches.out_dims();
        assert_eq!(
            [patch_dims[0], patch_dims[2], patch_dims[3]],
            [dims[0], dims[2], dims[3]]
        );
        let region = card
            .output(patch_dims.iter().product::<u64>() as usize * 4)
            .expect("the patch region");
        let patches = patches.with_dst(region.va);
        card.run(
            GraphKernel::ConvPatches,
            patches.workgroups(),
            &patches.kernarg(),
        )
        .expect("the patch matrix runs");
        let written = floats(&card.read(region).expect("read"));
        let expected = host_patches(&conv, dims);
        assert_eq!(written.len(), expected.len());
        let misplaced = written
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(misplaced, 0, "case {index}: the patch matrix");
        let dst = card.output(want.len() * 4).expect("dst");
        let product_arguments = |program: GraphKernel| {
            ConvArguments::new(
                program,
                dst.va,
                region.va,
                w_at,
                biased.then_some(b_at),
                relu,
                &patch_dims,
                &[m, patch_dims[1], 1, 1],
                GraphConvShape {
                    group: 1,
                    kernel: [1, 1],
                    pads: [0; 4],
                    strides: [1, 1],
                    dilations: [1, 1],
                },
            )
            .expect("the product's arguments")
        };
        let tiled = product_arguments(GraphKernel::ConvPointwiseTile);
        let product = ConvArguments::new(
            GraphKernel::ConvPointwise,
            dst.va,
            region.va,
            w_at,
            biased.then_some(b_at),
            relu,
            &patch_dims,
            &[m, patch_dims[1], 1, 1],
            GraphConvShape {
                group: 1,
                kernel: [1, 1],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, 1],
            },
        )
        .expect("the product's arguments");
        assert_eq!(product.out_dims(), dims);
        card.run(
            GraphKernel::ConvPointwise,
            product.workgroups(),
            &product.kernarg(),
        )
        .expect("the product runs");
        let got = floats(&card.read(dst).expect("read"));
        let differing = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let non_nan = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits() && (!a.is_nan() || !b.is_nan()))
            .count();
        // the card time of one dispatch of each
        let direct = ConvArguments::new(
            GraphKernel::ConvDirect,
            dst.va,
            x_at,
            w_at,
            biased.then_some(b_at),
            relu,
            &conv.x_dims,
            &conv.w_dims,
            conv.shape,
        )
        .expect("the direct arguments");
        // each program run once alone first: its system-scope acquire drops the previous program's
        // argument block from the scalar cache, which the timed batches (agent scope) would read
        let mut timed = |program: GraphKernel, args: &ConvArguments| {
            card.run(program, args.workgroups(), &args.kernarg())
                .expect("runs");
            card.time(program, args.workgroups(), &args.kernarg(), reps)
                .expect("timed")
        };
        let direct_us = timed(GraphKernel::ConvDirect, &direct);
        let patches_us = timed(GraphKernel::ConvPatches, &patches);
        let product_us = timed(GraphKernel::ConvPointwise, &product);
        let tiled_us = timed(GraphKernel::ConvPointwiseTile, &tiled);
        if !planted {
            direct_sum += direct_us;
            lowered_sum += patches_us + product_us;
        }
        println!(
            "patch-lowering case={index} n={n} c={c} m={m} in={h}x{w} k={k} pads={pads:?} stride={stride} dilation={dilation} out={}x{} rows={} patch_mib={:.2} direct_us={direct_us:.1} patches_us={patches_us:.1} product_us={product_us:.1} tiled_product_us={tiled_us:.1} lowered_us={:.1} differing_bits={differing} non_nan_differing={non_nan} of {}",
            dims[2],
            dims[3],
            patch_dims[1],
            (patch_dims.iter().product::<u64>() * 4) as f64 / 1_048_576.0,
            patches_us + product_us,
            want.len()
        );
        assert_eq!(non_nan, 0, "case {index}: the product's bits");
        card.release();
    }
    println!("patch-lowering sum direct_us={direct_sum:.1} lowered_us={lowered_sum:.1}");
}

/// **ReduceMean's and ReduceSum's wave road answers the lane road's bits** (TF-P02-080): each row
/// shape is reduced on the card on both roads (the lane road forced by `graph_program::LanePools`) and
/// the two outputs are compared bit for bit, NaN payloads included; then against the host oracle
/// (`cpu::reduce_mean_last_f32`, `cpu::reduce_sum_last_f32`). The rows are below, at and past one chunk of
/// [`super::graph_program::GRAPH_POOL_WAVE_CHUNK`], with a ragged tail, row counts below, at and past a
/// workgroup's eight, and the PP-OCR detector's plane sizes as rows; the planted inputs carry NaNs of
/// several payloads, both infinities, signed zeros, subnormals and values near the overflow. Prints the
/// card time of one dispatch on each road. (GlobalAveragePool runs the fixed tree:
/// `the_pool_tree_answers_the_shared_definition`.)
#[test]
#[ignore = "opens /dev/kfd"]
fn the_wave_rows_answer_the_lane_rows_bits() {
    use super::graph_program::{LanePools, PoolRoad};
    use tenta_backend_cpu::graph_kernels as cpu;
    let lock = crate::plugin::executor::plugin_lock();
    let mut card = Card::open().expect("the card opens");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 32) as u32
    };
    let mut values = |count: usize, planted: bool| -> Vec<f32> {
        (0..count)
            .map(|_| {
                let bits = random();
                if planted {
                    match bits % 23 {
                        0 => f32::from_bits(0x7fc0_0000 | (random() & 0x003f_ffff)),
                        1 => f32::from_bits(0xffc0_0001 | (random() & 0x0000_ff00)),
                        2 => f32::INFINITY,
                        3 => f32::NEG_INFINITY,
                        4 => 0.0,
                        5 => -0.0,
                        6 => f32::from_bits(random() & 0x807f_ffff),
                        7 => f32::from_bits(0x7f7f_0000 | (random() & 0x8000_ffff)),
                        _ => (f64::from(bits % 20_001) / 100.0 - 100.0) as f32,
                    }
                } else {
                    (f64::from(bits % 20_001) / 100.0 - 100.0) as f32
                }
            })
            .collect()
    };
    // (name, dims (rank four: a GlobalAveragePool; rank two: rows of ReduceMean, or of ReduceSum
    // when `sum`), planted, sum)
    let cases: Vec<(&str, Vec<u64>, bool, bool)> = vec![
        ("row_511", vec![9, 511], true, false),
        ("row_512", vec![9, 512], true, false),
        ("row_513", vec![10, 513], true, false),
        ("row_1031", vec![17, 1031], true, true),
        ("row_4096_one", vec![1, 4096], true, false),
        ("rows_8", vec![8, 900], true, false),
        ("rows_7", vec![7, 3600], false, true),
        ("rows_97", vec![97, 1155], true, false),
        ("ppocr_96_14400", vec![96, 14400], false, false),
        ("ppocr_24_57600", vec![24, 57600], false, false),
        ("ppocr_96_57600_planted", vec![96, 57600], true, false),
        ("reduce_mean_rows", vec![300, 777], true, false),
        ("reduce_mean_short_rows", vec![4096, 64], true, false),
        ("reduce_sum_rows", vec![33, 2048], true, true),
    ];
    let run = |card: &mut Card, x: &[f32], dims: &[u64], sum: bool| -> (Vec<f32>, f64, PoolRoad) {
        let src = card.upload(&bytes_of(x)).expect("upload");
        let (rows, n) = (dims[0], dims[1]);
        let dst = card.output(rows as usize * 4).expect("output");
        let arguments = if sum {
            GlobalPoolArguments::sums(dst.va, src.va, rows, n)
        } else {
            GlobalPoolArguments::rows(dst.va, src.va, rows, n)
        }
        .expect("arguments");
        card.run(
            GraphKernel::GlobalAveragePool,
            arguments.workgroups(),
            &arguments.kernarg(),
        )
        .expect("run");
        let out = floats(&card.read(dst).expect("read"));
        let micros = card
            .time(
                GraphKernel::GlobalAveragePool,
                arguments.workgroups(),
                &arguments.kernarg(),
                20,
            )
            .expect("time");
        card.release();
        (out, micros, arguments.road())
    };
    for (name, dims, planted, sum) in cases {
        let count = dims.iter().product::<u64>() as usize;
        let x = values(count, planted);
        let (wave, wave_us, road) = run(&mut card, &x, &dims, sum);
        let (lane, lane_us, lane_road) = {
            let _lanes = LanePools::for_a_test(&lock);
            run(&mut card, &x, &dims, sum)
        };
        assert_eq!(
            lane_road,
            PoolRoad::Lane,
            "{name}: the guard keeps the lane road"
        );
        let on_wave = road == PoolRoad::Wave;
        assert_eq!(on_wave, dims[1] >= 512, "{name}: the road");
        let differing = wave
            .iter()
            .zip(&lane)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let nans = wave.iter().filter(|v| v.is_nan()).count();
        println!(
            "wave-rows {name} dims={dims:?} wave={on_wave} outputs={} nans={nans} differing_bits={differing} wave_us={wave_us:.1} lane_us={lane_us:.1}",
            wave.len()
        );
        assert_eq!(differing, 0, "{name}: the two roads differ");
        let mut want = vec![0_u8; wave.len() * 4];
        let xd = cpu::Dims::of(&dims).expect("dims");
        if sum {
            cpu::reduce_sum_last_f32(&bytes_of(&x), xd, &mut want);
        } else {
            cpu::reduce_mean_last_f32(&bytes_of(&x), xd, &mut want);
        }
        bit_for_bit(name, GraphKernel::GlobalAveragePool, &wave, &want, false);
    }
}

/// The reduction definition every backend's GlobalAveragePool shares
/// (`evidence/TF-P02-104/graph-globalavgpool-fixed-order-sm86-20261105.md`), restated here apart from the
/// program (every `+` and `/` binary32): element `i` to partial `i % 256` in ascending order from `+0`; per
/// 32 partials the butterfly `q[l] + q[l ^ d]` for `d` = 16, 8, 4, 2, 1 (lane 0); the eight sums left to
/// right; one division by `f32(N)`.
fn pool_tree_mean(plane: &[f32]) -> f32 {
    let mut partial = [0.0_f32; 256];
    for (t, acc) in partial.iter_mut().enumerate() {
        for v in plane.iter().skip(t).step_by(256) {
            *acc += *v;
        }
    }
    let mut sums = [0.0_f32; 8];
    for (w, chunk) in partial.chunks(32).enumerate() {
        let mut lanes = [0.0_f32; 32];
        lanes.copy_from_slice(chunk);
        for d in [16_usize, 8, 4, 2, 1] {
            let before = lanes;
            for (l, lane) in lanes.iter_mut().enumerate() {
                *lane = before[l] + before[l ^ d];
            }
        }
        sums[w] = lanes[0];
    }
    let mut sum = sums[0];
    for s in &sums[1..] {
        sum += *s;
    }
    #[allow(clippy::cast_precision_loss)]
    let divisor = plane.len() as f32;
    sum / divisor
}

/// One case of the shared golden (`evidence/TF-P02-104/globalavgpool-reduction-golden.txt`, its format at its
/// head): the name, the plane, and the expected bits (`None`: any NaN).
fn pool_golden_cases() -> Vec<(String, Vec<f32>, Option<u32>)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../evidence/TF-P02-104/globalavgpool-reduction-golden.txt"
    );
    let text = std::fs::read_to_string(path).expect("the shared golden file");
    let hex = |word: &str| u32::from_str_radix(word, 16).expect("a hex word");
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let field: Vec<&str> = line.split(' ').collect();
            let n: usize = field[2].parse().expect("N");
            let (plane, out): (Vec<f32>, &str) = match field[0] {
                "lit" => (
                    field[3]
                        .split(',')
                        .map(|w| f32::from_bits(hex(w)))
                        .collect(),
                    field[4],
                ),
                "gen" => (
                    (0..n)
                        .map(|i| match field[3] {
                            "hash" => f32::from_bits(
                                0x3f00_0000 | ((i as u32).wrapping_mul(2_654_435_761) >> 9),
                            ),
                            "head2p24" if i == 0 => 16_777_216.0,
                            "head2p24" => 1.0,
                            rule => panic!("an unknown golden rule {rule}"),
                        })
                        .collect(),
                    field[4],
                ),
                kind => panic!("an unknown golden line {kind}"),
            };
            assert_eq!(plane.len(), n, "{}", field[1]);
            let expected = (out != "nan").then(|| hex(out));
            (field[1].to_owned(), plane, expected)
        })
        .collect()
}

/// The gfx1201 digest of [`the_pool_tree_answers_the_shared_definition`]'s outputs (the golden cases, then the
/// fifteen shapes); the definition fixes every bit, so another architecture that runs it answers the same.
const POOL_TREE_DIGEST_GFX1201: &str =
    "40f37cf5f12fee8afeff7d3b8f15c2c039966f6525bf88fb9f6bfe8170ea88de";

/// **GlobalAveragePool is the shared fixed tree, bit for bit** (TF-P02-080 and TF-P02-104: the reduction
/// definition NVIDIA, the Apple GPU and the CPU run): on the card,
/// - every case of the shared golden (`evidence/TF-P02-104/globalavgpool-reduction-golden.txt`: block-width
///   edges, the `2^24` worked example `0x470000ff`, subnormals kept, signed zeros, NaN, infinities, an
///   overflow in the defined order) answers its expected bits (a NaN as a NaN), and the restatement here
///   ([`pool_tree_mean`]) answers the same;
/// - fifteen shapes (planes of 1 to 57,600 elements, 1 to 97 planes, the PP-OCR detector's `[1, 96, 240²]`
///   and `[1, 24, 240²]`), calm and planted (NaNs of several payloads, infinities, signed zeros,
///   subnormals, values near the overflow), equal the restatement plane by plane and the CPU oracle
///   (`cpu::global_average_pool_f32`) NaN-aware;
/// - **a plane has the same bits alone, in every batch and in the reverse order** (solo against 2, 8, 37 and
///   96 planes, planted values, every bit including NaN payloads);
/// - against the binary64 mean of non-negative planes (post-ReLU-like, the detector's sizes) the tree's
///   largest relative error is printed beside the row-major order's.
///
/// Prints the card time of the tree against the wave road over the same bytes (ReduceMean of the same rows:
/// the row-major order a wave a row).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_pool_tree_answers_the_shared_definition() {
    use super::graph_program::PoolRoad;
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let mut state = 0x5eed_7a3e_u64;
    let mut random = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 32) as u32
    };
    let mut values = |count: usize, planted: bool, non_negative: bool| -> Vec<f32> {
        (0..count)
            .map(|_| {
                let bits = random();
                let calm = (f64::from(bits % 20_001) / 100.0 - 100.0) as f32;
                if non_negative {
                    return f32::from_bits(bits >> 9 | 0x3f00_0000) * (1 + bits % 7) as f32;
                }
                if !planted {
                    return calm;
                }
                match bits % 23 {
                    0 => f32::from_bits(0x7fc0_0000 | (random() & 0x003f_ffff)),
                    1 => f32::from_bits(0xffc0_0001 | (random() & 0x0000_ff00)),
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    4 => 0.0,
                    5 => -0.0,
                    6 => f32::from_bits(random() & 0x807f_ffff),
                    7 => f32::from_bits(0x7f7f_0000 | (random() & 0x8000_ffff)),
                    _ => calm,
                }
            })
            .collect()
    };
    // one GlobalAveragePool over `planes` planes of `n` elements; with `rows`, the wave road's ReduceMean of
    // the same bytes instead. Answers the outputs and the card time of one dispatch.
    let run = |card: &mut Card, x: &[f32], planes: u64, n: u64, rows: bool| -> (Vec<f32>, f64) {
        let src = card.upload(&bytes_of(x)).expect("upload");
        let dst = card.output(planes as usize * 4).expect("output");
        let arguments = if rows {
            GlobalPoolArguments::rows(dst.va, src.va, planes, n)
        } else {
            GlobalPoolArguments::new(dst.va, src.va, &[1, planes, 1, n])
        }
        .expect("arguments");
        assert_eq!(
            arguments.road(),
            if rows && n >= 512 {
                PoolRoad::Wave
            } else if rows {
                PoolRoad::Lane
            } else {
                PoolRoad::Tree
            }
        );
        card.run(
            GraphKernel::GlobalAveragePool,
            arguments.workgroups(),
            &arguments.kernarg(),
        )
        .expect("run");
        let out = floats(&card.read(dst).expect("read"));
        let micros = card
            .time(
                GraphKernel::GlobalAveragePool,
                arguments.workgroups(),
                &arguments.kernarg(),
                20,
            )
            .expect("time");
        card.release();
        (out, micros)
    };
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    // the gfx1201 digest: SHA-256 over every golden case's and every shape's output bits, in order (a NaN
    // as one canonical word, its payload not being part of the definition)
    let mut digest = <sha2::Sha256 as sha2::Digest>::new();
    let mut absorb = |values: &[f32]| {
        for v in values {
            let bits = if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
            sha2::Digest::update(&mut digest, bits.to_le_bytes());
        }
    };
    // the shared golden, one case a dispatch
    for (name, plane, expected) in pool_golden_cases() {
        let (got, _) = run(&mut card, &plane, 1, plane.len() as u64, false);
        absorb(&got);
        let restated = pool_tree_mean(&plane);
        println!(
            "pool-tree golden {name} n={} card={:#010x} restated={:#010x} expected={}",
            plane.len(),
            got[0].to_bits(),
            restated.to_bits(),
            expected.map_or("nan".to_owned(), |bits| format!("{bits:#010x}"))
        );
        match expected {
            Some(bits) => {
                assert_eq!(got[0].to_bits(), bits, "{name}: the card");
                assert_eq!(restated.to_bits(), bits, "{name}: the restatement");
            }
            None => assert!(got[0].is_nan() && restated.is_nan(), "{name}: a NaN"),
        }
    }
    // fifteen shapes: (name, planes, elements a plane, planted)
    let shapes: [(&str, u64, u64, bool); 15] = [
        ("plane_1", 3, 1, true),
        ("plane_7", 5, 7, true),
        ("plane_255", 9, 255, true),
        ("plane_256", 9, 256, true),
        ("plane_257", 10, 257, true),
        ("plane_511", 9, 511, true),
        ("plane_1031", 17, 1031, true),
        ("plane_4096_one", 1, 4096, true),
        ("planes_8", 8, 900, true),
        ("planes_7", 7, 3600, false),
        ("planes_97", 97, 1155, true),
        ("ppocr_96_120", 96, 14400, false),
        ("ppocr_24_240", 24, 57600, false),
        ("ppocr_96_240", 96, 57600, false),
        ("ppocr_96_240_planted", 96, 57600, true),
    ];
    for (name, planes, n, planted) in shapes {
        let x = values((planes * n) as usize, planted, false);
        let (got, tree_us) = run(&mut card, &x, planes, n, false);
        absorb(&got);
        let (_, wave_us) = run(&mut card, &x, planes, n, true);
        let mismatched = got
            .iter()
            .zip(x.chunks(n as usize))
            .filter(|(g, plane)| !same(**g, pool_tree_mean(plane)))
            .count();
        let mut want = vec![0_u8; got.len() * 4];
        cpu::global_average_pool_f32(
            &bytes_of(&x),
            cpu::Dims::of(&[1, planes, 1, n]).expect("dims"),
            &mut want,
        );
        println!(
            "pool-tree shape {name} planes={planes} n={n} planted={planted} restatement_mismatched={mismatched} nans={} tree_us={tree_us:.1} wave_road_us={wave_us:.1}",
            got.iter().filter(|v| v.is_nan()).count()
        );
        assert_eq!(mismatched, 0, "{name}: the restatement");
        bit_for_bit(name, GraphKernel::GlobalAveragePool, &got, &want, false);
    }
    let digest: String = sha2::Digest::finalize(digest)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!("pool-tree digest gfx1201 {digest}");
    assert_eq!(digest, POOL_TREE_DIGEST_GFX1201, "the gfx1201 digest");
    // a plane alone, in batches and reversed: every bit
    let n = 57_600_u64;
    let x = values((96 * n) as usize, true, false);
    let (batch, _) = run(&mut card, &x, 96, n, false);
    for (k, plane) in x.chunks(n as usize).enumerate().step_by(19) {
        let (alone, _) = run(&mut card, plane, 1, n, false);
        assert_eq!(alone[0].to_bits(), batch[k].to_bits(), "plane {k} alone");
    }
    for count in [2_usize, 8, 37] {
        let (prefix, _) = run(&mut card, &x[..count * n as usize], count as u64, n, false);
        for k in 0..count {
            assert_eq!(
                prefix[k].to_bits(),
                batch[k].to_bits(),
                "plane {k} of {count}"
            );
        }
    }
    let reversed: Vec<f32> = x.chunks(n as usize).rev().flatten().copied().collect();
    let (backwards, _) = run(&mut card, &reversed, 96, n, false);
    for k in 0..96 {
        assert_eq!(
            backwards[95 - k].to_bits(),
            batch[k].to_bits(),
            "plane {k} reversed"
        );
    }
    println!(
        "pool-tree solo-vs-batch planes=96 n={n}: alone, in 2, 8, 37 and 96, reversed: every bit equal"
    );
    // accuracy against the binary64 mean, non-negative planes of the detector's sizes
    for n in [900_u64, 3600, 14_400, 57_600] {
        let planes = 24_u64;
        let x = values((planes * n) as usize, false, true);
        let (tree, _) = run(&mut card, &x, planes, n, false);
        let (serial, _) = run(&mut card, &x, planes, n, true);
        let (mut tree_err, mut serial_err, mut most_apart) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (k, plane) in x.chunks(n as usize).enumerate() {
            let exact = plane.iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64;
            tree_err = tree_err.max((f64::from(tree[k]) - exact).abs() / exact);
            serial_err = serial_err.max((f64::from(serial[k]) - exact).abs() / exact);
            most_apart = most_apart.max((f64::from(tree[k]) - f64::from(serial[k])).abs());
        }
        println!(
            "pool-tree accuracy n={n} planes={planes} tree_max_rel_err={tree_err:.3e} row_major_max_rel_err={serial_err:.3e} max_abs_tree_minus_row_major={most_apart:.3e}"
        );
    }
}

/// **Every tiled direct Conv answers the direct program's bits** (TF-P02-080, TF-P02-104): each shape
/// runs on `ConvDirect` and on both walks of its stride (eight and four output channels a wave) over the
/// same buffers, and each walk's output is compared with the direct program's bit for bit, NaN payloads
/// included (the same instructions on the same operands in the same order). The plan chooses between the
/// two walks by a Conv's own plane (`plugin::graph::DIRECT_TILE_WIDE_PIXELS`), so this test is what holds
/// every choice to one answer. The shapes, at stride one and two: the PP-OCR detector's Conv at `30²` to
/// `240²` and the YOLO detectors' Convs; output rows that are not whole quads; output channels that are no
/// whole tile (1, 3, 5, 9, 31, 51, 70); one, two and three input channels and more; asymmetric and zero
/// padding; even and odd planes under a stride of two; a batch of two; with and without the bias, the
/// Relu, and the SiLU in both Mul orders; and planted specials (NaNs of several payloads, infinities,
/// signed zeros, subnormals). Prints the card time of one dispatch of each program.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_direct_tile_answers_the_direct_conv_bits() {
    let mut card = Card::open().expect("the card opens");
    // (n, c, m, h, w, pads [t, l, b, r], stride, planted, bias, relu, silu)
    type Case = (
        u64,
        u64,
        u64,
        u64,
        u64,
        [u64; 4],
        u64,
        bool,
        bool,
        bool,
        Option<bool>,
    );
    let mut cases: Vec<Case> = Vec::new();
    for side in [30, 60, 120, 240] {
        cases.push((1, 96, 24, side, side, [1; 4], 1, false, true, false, None));
    }
    cases.push((1, 96, 24, 240, 240, [1; 4], 1, true, true, false, None));
    // the YOLO detectors' Convs (c, m, side, stride)
    for (c, m, side, stride) in [
        (3, 16, 640, 2),
        (16, 32, 320, 2),
        (16, 16, 160, 1),
        (32, 64, 160, 2),
        (32, 32, 80, 1),
        (64, 64, 80, 1),
        (51, 51, 80, 1),
        (64, 128, 80, 2),
        (64, 64, 40, 1),
        (128, 256, 40, 2),
        (128, 128, 20, 1),
        (12, 24, 208, 1),
        (24, 48, 208, 2),
        (24, 24, 104, 1),
        (48, 96, 104, 2),
        (48, 48, 52, 1),
        (96, 192, 52, 2),
        (96, 96, 52, 1),
        (96, 96, 26, 1),
        (192, 384, 26, 2),
        (192, 192, 13, 1),
    ] {
        cases.push((
            1,
            c,
            m,
            side,
            side,
            [1; 4],
            stride,
            false,
            true,
            false,
            Some(true),
        ));
    }
    for stride in [1, 2] {
        cases.push((1, 7, 8, 13, 13, [1; 4], stride, true, true, true, None));
        cases.push((
            1,
            5,
            16,
            15,
            15,
            [1; 4],
            stride,
            true,
            false,
            false,
            Some(false),
        ));
        cases.push((
            2,
            9,
            32,
            18,
            18,
            [1; 4],
            stride,
            true,
            true,
            false,
            Some(true),
        ));
        cases.push((1, 3, 8, 3, 1, [1; 4], stride, true, true, false, None));
        cases.push((
            1,
            12,
            24,
            17,
            21,
            [0, 2, 1, 0],
            stride,
            true,
            true,
            false,
            None,
        ));
        cases.push((1, 16, 8, 9, 10, [0; 4], stride, false, false, true, None));
        cases.push((
            1,
            48,
            16,
            52,
            52,
            [2, 1, 0, 2],
            stride,
            false,
            true,
            false,
            Some(true),
        ));
        // channels that are no whole tile, one to three input channels, a plane of one pixel
        cases.push((1, 1, 1, 5, 7, [1; 4], stride, true, true, false, None));
        cases.push((1, 2, 3, 9, 6, [1; 4], stride, true, true, true, None));
        cases.push((
            2,
            3,
            5,
            11,
            11,
            [1, 0, 0, 1],
            stride,
            true,
            false,
            false,
            Some(true),
        ));
        cases.push((
            1,
            33,
            70,
            17,
            17,
            [1; 4],
            stride,
            true,
            true,
            false,
            Some(false),
        ));
        cases.push((1, 40, 31, 23, 23, [1; 4], stride, true, true, true, None));
        cases.push((
            1,
            51,
            51,
            20,
            21,
            [1; 4],
            stride,
            false,
            true,
            false,
            Some(true),
        ));
        cases.push((1, 4, 9, 1, 1, [1; 4], stride, true, true, false, None));
        cases.push((1, 6, 12, 2, 130, [1; 4], stride, false, true, false, None));
    }
    let reps = 20_u32;
    let mut outputs_checked = 0_usize;
    for (index, (n, c, m, h, w, pads, stride, planted, biased, relu, silu)) in
        cases.into_iter().enumerate()
    {
        let seed = 0x9020_0000_u64 + index as u64;
        let x_count = (n * c * h * w) as usize;
        let w_count = (m * c * 9) as usize;
        // the calm cases: values in [-2, 2), so the sums stay finite and every rounding is exercised
        let calm = |seed: u64, count: usize| -> Vec<f32> {
            let mut state = seed;
            (0..count)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 40) as f32) / 4_194_304.0 - 2.0
                })
                .collect()
        };
        let (x, weights) = if planted {
            (specials(seed, x_count), specials(seed ^ 0xa5, w_count))
        } else {
            (calm(seed, x_count), calm(seed ^ 0xa5, w_count))
        };
        let b = if planted {
            specials(seed ^ 0x5a, m as usize)
        } else {
            calm(seed ^ 0x5a, m as usize)
        };
        let shape = GraphConvShape {
            group: 1,
            kernel: [3, 3],
            pads,
            strides: [stride, stride],
            dilations: [1, 1],
        };
        let walks: Vec<GraphKernel> = GraphKernel::ALL
            .into_iter()
            .filter(|program| {
                program.direct_tile().is_some()
                    && shape.admits(*program, &[n, c, h, w], &[m, c, 3, 3])
            })
            .collect();
        assert_eq!(walks.len(), 2, "case {index}: a wide and a narrow walk");
        let x_at = card.upload(&bytes_of(&x)).expect("x").va;
        let w_at = card.upload(&bytes_of(&weights)).expect("w").va;
        let b_at = card.upload(&bytes_of(&b)).expect("b").va;
        let arguments = |program: GraphKernel, dst: u64| {
            let args = ConvArguments::new(
                program,
                dst,
                x_at,
                w_at,
                biased.then_some(b_at),
                relu,
                &[n, c, h, w],
                &[m, c, 3, 3],
                shape,
            )
            .expect("arguments");
            match silu {
                Some(first) => args.with_silu(program, first).expect("silu"),
                None => args,
            }
        };
        let dims = arguments(GraphKernel::ConvDirect, 0).out_dims();
        let count = dims.iter().product::<u64>() as usize;
        // behind the output, the planes the channels past the last real one of a ragged tile would
        // take: nothing may be stored there
        let guard = 7 * (dims[2] * dims[3]) as usize;
        let mut outputs = Vec::new();
        let mut micros = Vec::new();
        for program in std::iter::once(GraphKernel::ConvDirect).chain(walks.iter().copied()) {
            let dst = card.output((count + guard) * 4).expect("dst");
            let args = arguments(program, dst.va);
            assert_eq!(args.out_dims(), dims);
            card.run(program, args.workgroups(), &args.kernarg())
                .expect("runs");
            let mut written = card.read(dst).expect("read");
            let behind = written.split_off(count * 4);
            let stored_behind = behind
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|word| **word != [0xde, 0xad, 0xbe, 0x7f])
                .count();
            assert_eq!(
                stored_behind, 0,
                "case {index}: {program:?} stored behind its output"
            );
            outputs.push(floats(&written));
            micros.push(
                card.time(program, args.workgroups(), &args.kernarg(), reps)
                    .expect("timed"),
            );
        }
        card.release();
        let nans = outputs[0].iter().filter(|v| v.is_nan()).count();
        let differing: Vec<usize> = outputs[1..]
            .iter()
            .map(|walk| {
                outputs[0]
                    .iter()
                    .zip(walk)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            })
            .collect();
        for (walk, output) in walks.iter().zip(&outputs[1..]) {
            for (k, (direct, tile)) in outputs[0]
                .iter()
                .zip(output)
                .enumerate()
                .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
                .take(4)
            {
                let plane = (dims[2] * dims[3]) as usize;
                let rest = k % (m as usize * plane);
                println!(
                    "direct-tile case={index} {walk:?} differs at {k} (channel {}, row {}, column {}): direct {:#010x} tile {:#010x}",
                    rest / plane,
                    rest % plane / dims[3] as usize,
                    rest % plane % dims[3] as usize,
                    direct.to_bits(),
                    tile.to_bits()
                );
            }
        }
        println!(
            "direct-tile case={index} n={n} c={c} m={m} in={h}x{w} pads={pads:?} stride={stride} out={}x{} bias={biased} relu={relu} silu={silu:?} planted={planted} nans={nans} differing_bits={differing:?} of {count} direct_us={:.1} wide_us={:.1} narrow_us={:.1}",
            dims[2], dims[3], micros[0], micros[1], micros[2]
        );
        assert!(
            differing.iter().all(|count| *count == 0),
            "case {index}: {differing:?}"
        );
        outputs_checked += count * walks.len();
    }
    println!("direct-tile outputs_checked={outputs_checked}");
}

/// **Where the PP-OCR detector's last dispatch should write** (a diagnostic, not a gate result): its Sigmoid
/// of `[1, 1, 960, 960]` writes the output port, which is the seat's pinned host staging. Times, one dispatch
/// of 50 back to back, the Sigmoid into device memory, the Sigmoid into pinned host memory, and a contiguous
/// copy of the same 3.7 MB from device to pinned host memory (what a device write and one copy would add).
/// The answers of the two Sigmoids are compared bit for bit.
#[test]
#[ignore = "opens /dev/kfd"]
fn diagnostic_a_sigmoid_into_host_memory_against_a_copy() {
    let mut card = Card::open().expect("the card opens");
    let count = 960 * 960_usize;
    let x: Vec<f32> = (0..count)
        .map(|k| (k % 2001) as f32 / 100.0 - 10.0)
        .collect();
    let src = card.upload(&bytes_of(&x)).expect("x");
    let device = card.output(count * 4).expect("device");
    let host = card.host_output(count * 4).expect("host");
    let time_unary = |card: &mut Card, dst: u64| {
        let args = UnaryArguments::new(dst, src.va, count as u64, UnaryOperation::Sigmoid)
            .expect("arguments");
        card.run(GraphKernel::Unary, args.workgroups(), &args.kernarg())
            .expect("runs");
        card.time(GraphKernel::Unary, args.workgroups(), &args.kernarg(), 50)
            .expect("timed")
    };
    let into_device = time_unary(&mut card, device.va);
    let into_host = time_unary(&mut card, host.va);
    let geometry = GatherGeometry::contiguous(count as u64).expect("geometry");
    let block = card
        .upload(&geometry.encode().expect("block"))
        .expect("block");
    let copy = GatherArguments::new(
        GraphKernel::CopyStrided,
        host.va,
        [device.va, 0],
        block.va,
        &geometry,
        0,
    )
    .expect("arguments");
    card.run(GraphKernel::CopyStrided, copy.workgroups(), &copy.kernarg())
        .expect("copies");
    let copy_us = card
        .time(
            GraphKernel::CopyStrided,
            copy.workgroups(),
            &copy.kernarg(),
            50,
        )
        .expect("timed");
    let (a, b) = (
        floats(&card.read(device).expect("read")),
        floats(&card.read(host).expect("read")),
    );
    let differing = a
        .iter()
        .zip(&b)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    println!(
        "sigmoid-port elements={count} into_device_us={into_device:.1} into_host_us={into_host:.1} copy_device_to_host_us={copy_us:.1} device_then_copy_us={:.1} differing_bits={differing}",
        into_device + copy_us
    );
    assert_eq!(differing, 0);
}

/// The linear Resize of `x` (`[N, C, H, W]`) to planes of `rows` by `columns` on the card, its taps the host's.
fn resize_linear_on_card(
    card: &mut Card,
    x: &[f32],
    dims: [u64; 4],
    (rows, columns): (u64, u64),
    (sh, sw): (f32, f32),
) -> io::Result<Vec<f32>> {
    use tenta_schedule::graph::resize_linear_axis;
    let other = |error| io::Error::other(format!("{error:?}"));
    let (Some(row_taps), Some(column_taps)) = (
        resize_linear_axis(dims[2], rows, sh),
        resize_linear_axis(dims[3], columns, sw),
    ) else {
        return Err(io::Error::other("a scale the definition refuses"));
    };
    let block = resize_linear_block(dims[3], &row_taps, &column_taps).map_err(other)?;
    let src = card.upload(&bytes_of(x))?;
    let taps = card.upload(&block)?;
    let dst = card.output((dims[0] * dims[1] * rows * columns) as usize * 4)?;
    let arguments =
        ResizeLinearArguments::new(dst.va, src.va, taps.va, &dims, rows, columns).map_err(other)?;
    assert_eq!(arguments.block_bytes(), block.len() as u64);
    card.run(
        GraphKernel::ResizeLinear,
        arguments.workgroups(),
        &arguments.kernarg(),
    )?;
    let out = floats(&card.read(dst)?);
    card.release();
    Ok(out)
}

/// **The linear Resize holds the definition's bits on the card** (profile version 8; ADR-0045 amendment of 2026-12-01):
/// against the CPU oracle (`tenta_backend_cpu::graph_kernels::resize_linear_f32`, which is
/// `tenta_schedule::graph::resize_linear_plane` plane by plane) in every bit, a NaN's payload too, on the palm detector's two planes,
/// MoveNet's, scales that differ by axis, a scale of one, planes of one row, one column and one element, and counts on
/// both sides of a workgroup's edge; the values carry NaN, both infinities, both zeros, subnormals and the largest
/// numbers, so a fused product, the other association and a tap read by a zero weight would each give other bits. A
/// plane alone is the same bits as among the planes of a batch.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_linear_resize_is_the_definition_on_the_card() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let mut card = Card::open().expect("the card opens");
    let dims_of = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    let oracle = |x: &[f32], dims: [u64; 4], scales: (u32, u32)| {
        let out = [
            dims[0],
            dims[1],
            dims[2] * u64::from(scales.0),
            dims[3] * u64::from(scales.1),
        ];
        let mut want = vec![0_u8; out.iter().product::<u64>() as usize * 4];
        let bits = [
            1.0_f32.to_bits(),
            1.0_f32.to_bits(),
            (scales.0 as f32).to_bits(),
            (scales.1 as f32).to_bits(),
        ];
        assert!(cpu::resize_linear_f32(
            &bytes_of(x),
            dims_of(&dims),
            &bits,
            &mut want,
            dims_of(&out),
        ));
        (want, (out[2], out[3]))
    };
    let mut seed = 0x8e51_0000_u64;
    for (dims, scales) in [
        ([1_u64, 256, 6, 6], (2_u32, 2_u32)),
        ([1, 256, 12, 12], (2, 2)),
        ([1, 24, 48, 48], (2, 2)),
        ([2, 3, 5, 7], (2, 3)),
        ([2, 3, 5, 7], (3, 1)),
        ([2, 3, 5, 7], (1, 2)),
        ([1, 2, 7, 5], (1, 1)),
        ([3, 1, 1, 9], (2, 2)),
        ([1, 3, 9, 1], (4, 4)),
        ([1, 1, 1, 1], (4, 3)),
        ([1, 1, 8, 8], (2, 2)),
        ([1, 1, 8, 16], (2, 1)),
        ([1, 1, 3, 43], (1, 2)),
        ([1, 5, 17, 13], (5, 3)),
    ] {
        let count = dims.iter().product::<u64>() as usize;
        for (label, x) in [
            ("specials", {
                seed += 1;
                specials(seed, count)
            }),
            ("finite", {
                seed += 1;
                finite(seed, count)
            }),
        ] {
            let (want, plane) = oracle(&x, dims, scales);
            let got = resize_linear_on_card(
                &mut card,
                &x,
                dims,
                plane,
                (scales.0 as f32, scales.1 as f32),
            )
            .expect("the linear Resize");
            // every bit, a NaN's payload included: which operand of a sum is the first is the definition's
            bit_for_bit(
                &format!("resize_linear_{dims:?}_x{scales:?}_{label}"),
                GraphKernel::ResizeLinear,
                &got,
                &want,
                true,
            );
        }
    }
    // a plane alone is the same bits as among the planes of a batch
    let dims = [4_u64, 3, 9, 11];
    let x = specials(0x8e51_ffff, dims.iter().product::<u64>() as usize);
    let plane = (18_u64, 33_u64);
    let all = resize_linear_on_card(&mut card, &x, dims, plane, (2.0, 3.0)).expect("the batch");
    let (in_plane, out_plane) = (9 * 11, (plane.0 * plane.1) as usize);
    for index in 0..12 {
        let alone = resize_linear_on_card(
            &mut card,
            &x[index * in_plane..(index + 1) * in_plane],
            [1, 1, 9, 11],
            plane,
            (2.0, 3.0),
        )
        .expect("a plane alone");
        let among = &all[index * out_plane..(index + 1) * out_plane];
        assert!(
            alone
                .iter()
                .zip(among)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "plane {index} alone and in the batch"
        );
    }
}
