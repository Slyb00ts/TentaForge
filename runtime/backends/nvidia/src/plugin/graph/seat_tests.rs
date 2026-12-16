//! The seats of one graph load: requests of one call on several seats equal the same requests alone, on the real
//! pinned models (their own weights, pseudo-random inputs), and a call that cannot overlap says so.

use super::*;
use tenta_device::plugin::repr::{GraphOutputRepr, GraphTensorRepr, MutSliceRepr, SliceRepr};

struct Loaded {
    card: Arc<Card>,
    program: Arc<GraphProgram>,
    plan: Arc<Plan>,
    weights: DeviceBuffer,
    seats: usize,
}

fn cached(path: &str) -> Option<Vec<u8>> {
    std::fs::read(tenta_test_models::cached(path)).ok()
}

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1_u64 << 24) as f32 - 0.5
    }
}

/// A cached model file loaded as a graph of `seats` seats, `None` when the file is not cached.
fn load(path: &str, bindings: &[(&str, u64)], pick: bool, seats: usize) -> Option<Loaded> {
    let file = cached(path)?;
    let file = if pick {
        tenta_serving::graph::graph_file(
            file,
            tenta_serving::graph::NVIDIA_REALIZATION_ID,
            &std::sync::Arc::new(tenta_serving::graph_charges::GraphCharges::new(1 << 40)),
        )
        .ok()?
        .bytes
    } else {
        file
    };
    Some(load_file(&open_card(), &file, bindings, seats))
}

/// The card the tests run on, opened once a test.
fn open_card() -> Arc<Card> {
    crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card")
}

/// A model file's bytes loaded as a graph of `seats` seats, as `begin_graph_load` plans it: admitted by the backend's own table and folded.
fn load_file(card: &Arc<Card>, file: &[u8], bindings: &[(&str, u64)], seats: usize) -> Loaded {
    load_file_planned(card, file, bindings, seats, Rules::ALL)
}

/// [`load_file`] under `rules` (the control of a rule of the shared planner is the load without it).
fn load_file_planned(
    card: &Arc<Card>,
    file: &[u8],
    bindings: &[(&str, u64)],
    seats: usize,
    rules: Rules,
) -> Loaded {
    use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
    let bindings = bindings
        .iter()
        .map(|(name, extent)| ((*name).to_owned(), *extent))
        .collect();
    let mut construction =
        prepare_onnx_graph(file, bindings, &OnnxGraphAllowance::DEFAULT).expect("a graph");
    build_onnx_graph(&mut construction).expect("built");
    let artifact = construction.result().expect("an artifact");
    let profile = artifact.profile().clone();
    let (head, _) = decode_onnx_graph_head(artifact.head(), &profile, &OnnxGraphParseLimits::FIXED)
        .expect("a head");
    let admitted = admit(
        profile.version,
        &head,
        &backend_realizations(NVIDIA_GRAPH_BACKEND_ID),
        seats as u32,
    )
    .expect("an admitted program");
    let fold = fold_byte_ports(&admitted).expect("a program that folds");
    let program = Arc::new(fold.program);
    let manifest = ExecutionManifest::decode(&head.manifest).expect("a manifest");
    let span = LeafLedger::of_span(&manifest, 0)
        .expect("a ledger")
        .span_length() as usize;
    let offsets = weight_offsets(&head, &manifest).expect("offsets");
    let plan = Arc::new(
        plan_of(
            &program,
            &fold.ports,
            offsets.clone(),
            rules,
            card_target(card).expect("a known card"),
            kernels::Stored::F32,
        )
        .expect("a plan"),
    );
    let card = Arc::clone(card);
    assert_eq!(
        artifact.weights().len(),
        offsets.len(),
        "every weight is placed"
    );
    let mut span_bytes = vec![0_u8; span];
    for (bytes, offset) in artifact.weights().iter().zip(&offsets) {
        let at = *offset as usize;
        span_bytes[at..at + bytes.len()].copy_from_slice(bytes);
    }
    let weights = card.alloc(span.max(16)).expect("weights");
    weights.write(&span_bytes).expect("written");
    Loaded {
        card,
        program,
        plan,
        weights,
        seats,
    }
}

impl Loaded {
    /// A claim of `seats` seats; with `shared` every seat is an alias of the first one's memory (a deliberately shared scratch); `half` names
    /// what the matrix unit multiplies ([`Operands`]: the Convs' and the MatMuls' operands).
    fn claim(&self, seats: usize, shared: bool, half: impl Into<Operands>) -> NvidiaGraphClaim {
        let operands = half.into().graph();
        let first = self
            .card
            .alloc(self.plan.seat_bytes as usize)
            .expect("a seat");
        let mut buffers = Vec::new();
        for _ in 1..seats {
            buffers.push(if shared {
                first.alias(0, first.len()).expect("an alias")
            } else {
                self.card
                    .alloc(self.plan.seat_bytes as usize)
                    .expect("a seat")
            });
        }
        buffers.insert(0, first);
        let streams = (0..seats)
            .map(|_| {
                self.card
                    .create_stream(crate::driver::StreamKind::blocking())
                    .expect("a stream")
            })
            .collect();
        NvidiaGraphClaim {
            load: 0,
            slot: 0,
            program: Arc::clone(&self.program),
            plan: Arc::clone(&self.plan),
            weights: Some(self.weights.alias(0, self.weights.len()).expect("weights")),
            max_requests: self.seats as u32,
            operands,
            run: Some(Run {
                kernels: Kernels::build(
                    &self.card,
                    card_target(&self.card).expect("a target"),
                    operands,
                )
                .expect("kernels"),
                seats: buffers,
                streams,
                byte_tables: byte_tables(
                    &self.card,
                    &self.program,
                    &self.plan,
                    Some(&self.weights),
                )
                .expect("the tables"),
                prepared: None,
                held: Vec::new(),
                retired: Vec::new(),
                stored_kernels: BTreeMap::new(),
            }),
            in_flight: false,
        }
    }

    /// The first input's tensor description at the load's own symbols.
    fn input_tensor(&self, port: u32) -> (GraphTensorRepr, u64) {
        let symbols = Symbols::new();
        let dims = self.program.dims_with(port, &symbols).expect("dims");
        let mut shape = [0_u64; 8];
        for (slot, d) in shape.iter_mut().zip(&dims) {
            *slot = *d;
        }
        (
            GraphTensorRepr {
                struct_size: std::mem::size_of::<GraphTensorRepr>(),
                port,
                // a folded port of bytes is carried as bytes
                dtype: if self.plan.bytes.iter().any(|byte| byte.fold.port == port) {
                    BYTE_PORT_DTYPE
                } else {
                    self.program.dtypes[port as usize]
                },
                rank: dims.len() as u32,
                reserved: 0,
                shape,
                bytes: SliceRepr::empty(),
            },
            dims.iter().product(),
        )
    }

    /// The answers of one call of the requests `which` (their inputs `inputs[k]`, one single-input graph), every output port's bytes.
    fn call(
        &self,
        claim: &mut NvidiaGraphClaim,
        inputs: &[Vec<u8>],
        which: &[usize],
    ) -> Vec<Vec<Vec<u8>>> {
        let ported: Vec<Vec<Vec<u8>>> = inputs.iter().map(|input| vec![input.clone()]).collect();
        self.call_ports(claim, &ported, which)
    }

    /// One request's inputs for a graph of any number of ports: pseudo-random values in `(0, 1)` at an `f32` port, the value one at any other.
    fn port_frames(&self, rng: &mut Rng) -> Vec<Vec<u8>> {
        (0..self.program.input_count)
            .map(|port| {
                let (tensor, elements) = self.input_tensor(port);
                if tensor.dtype == 66 {
                    return frame(elements, rng);
                }
                let width = onnx_graph_dtype_width(tensor.dtype).expect("a width") as usize;
                let mut one = vec![0_u8; width];
                one[0] = 1;
                (0..elements).flat_map(|_| one.clone()).collect()
            })
            .collect()
    }

    /// The answers of one call of the requests `which` (request `k`'s inputs `inputs[k]`, a port each), every output port's bytes.
    fn call_ports(
        &self,
        claim: &mut NvidiaGraphClaim,
        inputs: &[Vec<Vec<u8>>],
        which: &[usize],
    ) -> Vec<Vec<Vec<u8>>> {
        let tensors: Vec<GraphTensorRepr> = (0..self.program.input_count)
            .map(|port| self.input_tensor(port).0)
            .collect();
        let symbols = Symbols::new();
        let mut buffers: Vec<Vec<(GraphOutputRepr, Vec<u8>)>> = which
            .iter()
            .map(|_| {
                self.program
                    .outputs
                    .iter()
                    .enumerate()
                    .map(|(port, value)| {
                        (
                            GraphOutputRepr {
                                struct_size: std::mem::size_of::<GraphOutputRepr>(),
                                port: port as u32,
                                dtype: self.program.dtypes[*value as usize],
                                rank: 0,
                                reserved: 0,
                                shape: [0; 8],
                                bytes: MutSliceRepr::empty(),
                                written: 0,
                            },
                            vec![
                                0_u8;
                                self.program.bytes_with(*value, &symbols).expect("size") as usize
                            ],
                        )
                    })
                    .collect()
            })
            .collect();
        let mut ios: Vec<NvidiaRequestIo<'_>> = which
            .iter()
            .zip(buffers.iter_mut())
            .map(|(k, buffer)| NvidiaRequestIo {
                inputs: tensors
                    .iter()
                    .zip(&inputs[*k])
                    .map(|(tensor, bytes)| (*tensor, bytes.as_slice()))
                    .collect(),
                outputs: buffer
                    .iter_mut()
                    .map(|(repr, bytes)| (*repr, bytes.as_mut_slice()))
                    .collect(),
            })
            .collect();
        let mut refs: Vec<&mut NvidiaRequestIo<'_>> = ios.iter_mut().collect();
        let overlaps = which.len() > 1
            && claim
                .run
                .as_ref()
                .is_some_and(|run| which.len() <= run.seats.len());
        let serial_before: u64 = serial_fallbacks().iter().map(|row| row.1).sum();
        run(claim, &mut refs).expect("a run");
        let serial_after: u64 = serial_fallbacks().iter().map(|row| row.1).sum();
        assert!(
            !overlaps || serial_before == serial_after,
            "a call that fits its seats must overlap, not fall back to serial"
        );
        drop(ios);
        buffers
            .into_iter()
            .map(|buffer| buffer.into_iter().map(|(_, bytes)| bytes).collect())
            .collect()
    }

    /// **Two calls in flight** (group 47's enqueue and collect on the claim, [`queue_call`] and [`finish_call`]): the requests `first` on the
    /// seats from `at_first` and `second` on the seats from `at_second`, both queued before either is waited for, collected second then
    /// first. Answers each call's requests' output bytes.
    fn in_flight(
        &self,
        claim: &mut NvidiaGraphClaim,
        inputs: &[Vec<u8>],
        calls: [(&[usize], usize); 2],
    ) -> [Vec<Vec<Vec<u8>>>; 2] {
        let tensors: Vec<GraphTensorRepr> = (0..self.program.input_count)
            .map(|port| self.input_tensor(port).0)
            .collect();
        let symbols = Symbols::new();
        let buffers = |which: &[usize]| -> Vec<Vec<(GraphOutputRepr, Vec<u8>)>> {
            which
                .iter()
                .map(|_| {
                    self.program
                        .outputs
                        .iter()
                        .enumerate()
                        .map(|(port, value)| {
                            (
                                GraphOutputRepr {
                                    struct_size: std::mem::size_of::<GraphOutputRepr>(),
                                    port: port as u32,
                                    dtype: self.program.dtypes[*value as usize],
                                    rank: 0,
                                    reserved: 0,
                                    shape: [0; 8],
                                    bytes: MutSliceRepr::empty(),
                                    written: 0,
                                },
                                vec![
                                    0_u8;
                                    self.program.bytes_with(*value, &symbols).expect("size")
                                        as usize
                                ],
                            )
                        })
                        .collect()
                })
                .collect()
        };
        let mut first_buffers = buffers(calls[0].0);
        let mut second_buffers = buffers(calls[1].0);
        fn ios<'a>(
            tensors: &'a [GraphTensorRepr],
            inputs: &'a [Vec<u8>],
            which: &[usize],
            buffers: &'a mut [Vec<(GraphOutputRepr, Vec<u8>)>],
        ) -> Vec<NvidiaRequestIo<'a>> {
            which
                .iter()
                .zip(buffers.iter_mut())
                .map(|(k, buffer)| NvidiaRequestIo {
                    inputs: tensors
                        .iter()
                        .zip(std::slice::from_ref(&inputs[*k]))
                        .map(|(tensor, bytes)| (*tensor, bytes.as_slice()))
                        .collect(),
                    outputs: buffer
                        .iter_mut()
                        .map(|(repr, bytes)| (*repr, bytes.as_mut_slice()))
                        .collect(),
                })
                .collect()
        }
        {
            let mut first_ios = ios(&tensors, inputs, calls[0].0, &mut first_buffers);
            let mut second_ios = ios(&tensors, inputs, calls[1].0, &mut second_buffers);
            let mut first_refs: Vec<&mut NvidiaRequestIo<'_>> = first_ios.iter_mut().collect();
            let mut second_refs: Vec<&mut NvidiaRequestIo<'_>> = second_ios.iter_mut().collect();
            let (first_symbols, first_ends) =
                queue_call(claim, calls[0].1, &first_refs).expect("the first call");
            let (second_symbols, second_ends) =
                queue_call(claim, calls[1].1, &second_refs).expect("the second call");
            assert!(
                first_ends.iter().chain(&second_ends).all(Option::is_some),
                "both calls are queued with an end event a seat, not run to their ends at the enqueue"
            );
            finish_call(
                claim,
                calls[1].1,
                &second_symbols,
                &second_ends,
                &mut second_refs,
            )
            .expect("the second collected");
            finish_call(
                claim,
                calls[0].1,
                &first_symbols,
                &first_ends,
                &mut first_refs,
            )
            .expect("the first collected");
            assert!(
                claim.run.as_ref().is_some_and(|run| !run.held.iter().any(|held| *held) && run.retired.is_empty()),
                "no seat is held once both calls are collected"
            );
        }
        let bytes = |buffers: Vec<Vec<(GraphOutputRepr, Vec<u8>)>>| -> Vec<Vec<Vec<u8>>> {
            buffers
                .into_iter()
                .map(|buffer| buffer.into_iter().map(|(_, bytes)| bytes).collect())
                .collect()
        };
        [bytes(first_buffers), bytes(second_buffers)]
    }

    /// Whether calls of one and of two requests in flight on the seat sets `[0, w)` and `[w, 2w)`, collected in the other order and then
    /// with the sets swapped, answer every request's bytes alone.
    fn in_flight_equals_alone(&self, inputs: &[Vec<u8>], half: impl Into<Operands> + Copy) -> bool {
        let solo = self.solo(inputs, half);
        for width in [1_usize, 2] {
            let mut claim = self.claim(2 * width, false, half);
            let first: Vec<usize> = (0..width).collect();
            let second: Vec<usize> = (width..2 * width).collect();
            for (a, b) in [(0, width), (width, 0)] {
                let [one, two] = self.in_flight(&mut claim, inputs, [(&first, a), (&second, b)]);
                for (k, answer) in first.iter().zip(&one).chain(second.iter().zip(&two)) {
                    if solo[*k] != *answer {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Every request alone, one at a time on a claim of one seat.
    fn solo(&self, inputs: &[Vec<u8>], half: impl Into<Operands> + Copy) -> Vec<Vec<Vec<u8>>> {
        let mut claim = self.claim(1, false, half);
        (0..inputs.len())
            .map(|k| self.call(&mut claim, inputs, &[k]).remove(0))
            .collect()
    }
}

/// The operands a test's claim multiplies on the matrix unit, a Conv's and a MatMul's: `false` the exact kernels, `true` a Conv's
/// operand pairs (the pair road), a mode by name as its word resolves it (the pairs on the Convs alone, one term on both), or
/// [`Operands::PAIRS_ON_BOTH`].
#[derive(Clone, Copy, Debug)]
struct Operands(
    Option<conv_mma::ConvMmaOperands>,
    Option<conv_mma::ConvMmaOperands>,
);

impl Operands {
    /// The pairs on the Convs and on the MatMuls (`FP16` with term count 2, the ADR-0050 amendment of 2026-12-04).
    const PAIRS_ON_BOTH: Self = Self(
        Some(conv_mma::ConvMmaOperands::HalfPair),
        Some(conv_mma::ConvMmaOperands::HalfPair),
    );

    /// One term on the Convs' inputs, the pairs on their weights and on the MatMuls (`FP16` with term count 3, the ADR-0050 amendment
    /// of 2026-12-16).
    const CONV_INPUTS_ONE_TERM: Self = Self(
        Some(conv_mma::ConvMmaOperands::WeightPair),
        Some(conv_mma::ConvMmaOperands::HalfPair),
    );

    /// The load's operands.
    const fn graph(self) -> GraphOperands {
        GraphOperands {
            conv: self.0,
            matmul: self.1,
        }
    }
}

impl From<bool> for Operands {
    fn from(half: bool) -> Self {
        Self(half.then_some(conv_mma::ConvMmaOperands::HalfPair), None)
    }
}

impl From<conv_mma::ConvMmaOperands> for Operands {
    fn from(operands: conv_mma::ConvMmaOperands) -> Self {
        // the pair road keeps the MatMuls exact; one term runs them on the matrix unit too
        Self(
            Some(operands),
            (operands != conv_mma::ConvMmaOperands::HalfPair).then_some(operands),
        )
    }
}

/// A frame of pseudo-random `f32` values in `(0, 1)`.
fn frame(elements: u64, rng: &mut Rng) -> Vec<u8> {
    (0..elements)
        .flat_map(|_| (rng.unit() + 0.5).to_le_bytes())
        .collect()
}

/// Recognition lines: rows of a `[1, 3, 48, width]` canvas holding `content` columns of pseudo-random values and zero padding after them.
fn lines(model: &Loaded, contents: &[usize], rng: &mut Rng) -> Vec<Vec<u8>> {
    let (tensor, _) = model.input_tensor(0);
    let width = tensor.shape[3] as usize;
    let rows = (tensor.shape[1] * tensor.shape[2]) as usize;
    contents
        .iter()
        .map(|content| {
            let mut bytes = Vec::with_capacity(rows * width * 4);
            for _ in 0..rows {
                for column in 0..width {
                    let value = if column < *content {
                        rng.unit() + 0.5
                    } else {
                        0.0
                    };
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            bytes
        })
        .collect()
}

const REC: &str = "ppocr-v5-recognition/ppocrv5_rec.onnx";
const DET: &str = "ppocr-v5-detection/ppocrv5_det.onnx";
const REC_BINDINGS: &[(&str, u64)] = &[("DynamicDimension.0", 1), ("DynamicDimension.1", 1280)];
const DET_BINDINGS: &[(&str, u64)] = &[
    ("DynamicDimension.0", 1),
    ("DynamicDimension.1", 960),
    ("DynamicDimension.2", 960),
];

/// **The recognition graph with its device pick: R different lines in one call over R seats answer ids and values equal to the same lines alone**,
/// the lines of different content widths so the CTC padding differs, the lines different from one another.
#[test]
#[ignore = "opens the card"]
fn recognition_lines_on_several_seats_equal_the_lines_alone() {
    const R: usize = 8;
    let Some(model) = load(REC, REC_BINDINGS, true, R) else {
        skipped!("the pinned recognition model is not cached");
        return;
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let inputs = lines(&model, &[1280, 960, 640, 320, 160, 80, 40, 1280], &mut rng);
    let solo = model.solo(&inputs, false);
    let mut together = model.claim(R, false, false);
    let many = model.call(&mut together, &inputs, &(0..R).collect::<Vec<_>>());
    for k in 0..R {
        assert!(
            solo[k] == many[k],
            "line {k} differs between alone and together"
        );
    }
    assert!(
        solo[0] != solo[1] && solo[1] != solo[2],
        "different lines must answer different bits"
    );
    assert!(
        together
            .run
            .as_ref()
            .and_then(|r| r.prepared.as_ref())
            .expect("prepared")
            .graphs
            .iter()
            .all(Option::is_some),
        "each seat replays a graph of its own stream"
    );
}

/// **A request's answer depends neither on its seat nor on its companions**: the recognition lines in every rotation and in reverse order,
/// and in calls of two and of five of the eight, equal the lines alone.
#[test]
#[ignore = "opens the card"]
fn a_line_answers_the_same_on_any_seat_beside_any_companions() {
    const R: usize = 8;
    let Some(model) = load(REC, REC_BINDINGS, true, R) else {
        skipped!("the pinned recognition model is not cached");
        return;
    };
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let inputs = lines(&model, &[1280, 900, 700, 500, 300, 200, 100, 50], &mut rng);
    let solo = model.solo(&inputs, false);
    let mut orders: Vec<Vec<usize>> = (0..R)
        .map(|shift| (0..R).map(|k| (k + shift) % R).collect())
        .collect();
    orders.push((0..R).rev().collect());
    orders.push(vec![5, 2]);
    orders.push(vec![7, 0, 3, 6, 1]);
    for order in orders {
        let mut claim = model.claim(R, false, false);
        let answers = model.call(&mut claim, &inputs, &order);
        for (position, request) in order.iter().enumerate() {
            assert!(
                solo[*request] == answers[position],
                "line {request} at seat {position} of {order:?} differs from alone"
            );
        }
    }
}

/// **The detector: R different images in one call over R seats answer the whole output map equal to the same images alone.**
#[test]
#[ignore = "opens the card"]
fn detector_images_on_several_seats_equal_the_images_alone() {
    const R: usize = 4;
    let Some(model) = load(DET, DET_BINDINGS, false, R) else {
        skipped!("the pinned detector model is not cached");
        return;
    };
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    let (_, elements) = model.input_tensor(0);
    let inputs: Vec<Vec<u8>> = (0..R).map(|_| frame(elements, &mut rng)).collect();
    let solo = model.solo(&inputs, false);
    let mut together = model.claim(R, false, false);
    let many = model.call(&mut together, &inputs, &(0..R).collect::<Vec<_>>());
    for k in 0..R {
        assert!(
            solo[k] == many[k],
            "image {k} differs between alone and together"
        );
    }
    assert!(
        solo[0] != solo[1],
        "different images must answer different bits"
    );
}

/// **The detector on the matrix unit with the elementwise tails in the Convs' epilogues: R different images in one call over R seats answer the whole
/// output map equal to the same images alone**, and the load really fused (a Conv dispatch with tail inputs, no dispatch for the Conv's result).
///
/// **Mutation.** Make a tail input index depend on the batch or the seat, or read the Conv's result back from a place the plan moved: the images differ.
#[test]
#[ignore = "opens the card"]
fn detector_images_with_conv_tails_on_several_seats_equal_the_images_alone() {
    const R: usize = 4;
    let Some(model) = load(DET, DET_BINDINGS, false, R) else {
        skipped!("the pinned detector model is not cached");
        return;
    };
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    let (_, elements) = model.input_tensor(0);
    let inputs: Vec<Vec<u8>> = (0..R).map(|_| frame(elements, &mut rng)).collect();
    let solo = model.solo(&inputs, true);
    let mut together = model.claim(R, false, true);
    let many = model.call(&mut together, &inputs, &(0..R).collect::<Vec<_>>());
    for k in 0..R {
        assert!(
            solo[k] == many[k],
            "image {k} differs between alone and together"
        );
    }
    let launches = &together
        .run
        .as_ref()
        .and_then(|run| run.prepared.as_ref())
        .expect("prepared")
        .launches;
    let fused = launches
        .iter()
        .filter(|launch| matches!(launch.kernel, Which::ConvMma(..)) && launch.reads.len() > 3)
        .count();
    assert!(fused >= 10, "{fused} Convs run their tail in the epilogue");
}

/// **The fused detector answers every image the same bits alone, at any seat count and in any placement on the seats**: three seat counts, the images
/// placed on the seats in several orders and several at a time (a batch of two on four seats, all four, a reversed order), against the images alone.
///
/// **Mutation.** Give a seat a tail input of another seat, or let the plan depend on how many requests a call carries: an image differs from its solo run.
#[test]
#[ignore = "opens the card"]
fn the_fused_detector_answers_the_same_bits_at_any_seat_count_and_placement() {
    const IMAGES: usize = 4;
    let Some(model) = load(DET, DET_BINDINGS, false, IMAGES) else {
        skipped!("the pinned detector model is not cached");
        return;
    };
    let mut rng = Rng(0x005e_ed0f_f05e);
    let (_, elements) = model.input_tensor(0);
    let inputs: Vec<Vec<u8>> = (0..IMAGES).map(|_| frame(elements, &mut rng)).collect();
    let solo = model.solo(&inputs, true);
    for (seats, placements) in [
        (2_usize, vec![vec![0, 1], vec![1, 0], vec![3, 2]]),
        (3, vec![vec![0, 1, 2], vec![2, 0], vec![3, 1, 0]]),
        (
            4,
            vec![vec![0, 1, 2, 3], vec![3, 2, 1, 0], vec![1, 3], vec![2]],
        ),
    ] {
        let mut claim = model.claim(seats, false, true);
        for placement in placements {
            let chosen: Vec<Vec<u8>> = placement.iter().map(|k| inputs[*k].clone()).collect();
            let order: Vec<usize> = (0..placement.len()).collect();
            let answers = model.call(&mut claim, &chosen, &order);
            for (slot, image) in placement.iter().enumerate() {
                assert!(
                    answers[slot] == solo[*image],
                    "{seats} seats, placement {placement:?}: image {image} differs from its solo run"
                );
            }
        }
    }
}

/// The bytes a launch reads and the bytes it writes, each with its stored width.
type Accesses = (Vec<Operand>, Operand);

/// The launches a claim of `model` runs for `inputs[0]`, on the matrix unit with `half`.
fn launches_of(
    model: &Loaded,
    inputs: &[Vec<u8>],
    half: impl Into<Operands>,
) -> Vec<(Which, Accesses)> {
    let mut claim = model.claim(1, false, half);
    model.call(&mut claim, inputs, &[0]);
    claim
        .run
        .as_ref()
        .and_then(|run| run.prepared.as_ref())
        .expect("prepared")
        .launches
        .iter()
        .map(|launch| (launch.kernel, (launch.reads.clone(), launch.write)))
        .collect()
}

/// **On the real detector the load's plan holds every launch inside the seat and no launch writes a byte it reads**: the launches a binding
/// runs name only places below the seat's end, an arena place ends below the inputs, no result a group holds in a register is named, and the
/// Convs run their tails (a Conv launch with more than its three reads).
///
/// **Mutation.** Leave a group's intermediate result in a launch, or place a group's result on a value a member reads: an assertion fails.
#[test]
#[ignore = "opens the card"]
fn the_detectors_launches_are_the_loads_plan() {
    let Some(model) = load(DET, DET_BINDINGS, false, 2) else {
        skipped!("the pinned detector model is not cached");
        return;
    };
    let mut rng = Rng(7);
    let (_, elements) = model.input_tensor(0);
    let inputs = vec![frame(elements, &mut rng)];
    let meets = |a: Operand, b: Operand| match (a.0, b.0) {
        (Place::Seat(x), Place::Seat(y)) => x < y + b.1 && y < x + a.1,
        _ => false,
    };
    for half in [false, true] {
        let launches = launches_of(&model, &inputs, half);
        let mut tails = 0;
        for (kernel, (reads, write)) in &launches {
            for place in reads.iter().chain([write]) {
                assert!(
                    place.0 != UNSTORED,
                    "{kernel:?} names a result no dispatch stores"
                );
                if let Place::Seat(offset) = place.0 {
                    assert!(offset + place.1 <= model.plan.seat_bytes, "{kernel:?}");
                    if offset < model.plan.input_at {
                        assert!(offset + place.1 <= model.plan.input_at, "{kernel:?}");
                    }
                }
            }
            assert!(
                !reads.iter().any(|read| meets(*read, *write)),
                "{kernel:?} writes what it reads"
            );
            let conv = matches!(
                kernel,
                Which::Conv
                    | Which::ConvDense
                    | Which::ConvDirect3
                    | Which::ConvTile3(_)
                    | Which::ConvPointwise(_)
                    | Which::ConvDepthwise(..)
                    | Which::ConvMma(..)
            );
            tails += usize::from(conv && reads.len() > 3);
        }
        assert!(
            tails >= 10,
            "half {half}: {tails} Convs run a tail with an input in memory"
        );
    }
}

/// A graph of the planner's card test: its file under the test models, its bindings, and the launches a request is under no rule, with the
/// groups alone, with the placed copies alone and with both.
type PlannedModel = (&'static str, &'static [(&'static str, u64)], [usize; 4]);

/// **Each rule of the shared planner answers the bytes of the plan without it** (the ADR-0045 amendments of 2026-11-30, grouped steps and
/// placed copies, on this backend): each real detector and the recognizer loaded with every dispatch its own launch and every copy a dispatch,
/// with the groups alone, with the placed copies alone, and with both (and with the folds and the composed copies), as a load is served;
/// three different frames alone and two of them in
/// one call on two seats answer every output port byte for byte under all four, in the `f32` kernels and on the matrix unit, and each load
/// runs the launches this test names.
///
/// **Mutation.** Number a group's held result by another step, read a group's input where another member read its own, run a launch the plan
/// elided, or keep a place of the plan before a rule: an output differs or a count does.
#[test]
#[ignore = "opens the card"]
fn each_rule_of_the_planner_answers_the_bytes_of_the_plan_without_it() {
    let models: [PlannedModel; 6] = [
        ("onnx/yolox-tiny/yolox_tiny.onnx", &[], [302, 141, 266, 98]),
        ("onnx/yolov8n-pose/model.onnx", &[], [304, 169, 238, 102]),
        ("onnx/yolov11n-face/model.onnx", &[], [360, 190, 287, 115]),
        (
            "onnx/yunet/face_detection_yunet_2023mar.onnx",
            &[],
            [100, 83, 100, 83],
        ),
        (
            "onnx/ppocrv5/ppocrv5_det.onnx",
            DET_BINDINGS,
            [337, 91, 333, 87],
        ),
        (
            "onnx/ppocrv5/ppocrv5_rec.onnx",
            REC_BINDINGS,
            [361, 114, 353, 106],
        ),
    ];
    let rules =
        [(false, false), (true, false), (false, true), (true, true)].map(|(grouping, placing)| {
            Rules {
                placing,
                grouping,
                folding: grouping && placing,
                norms: grouping && placing,
                composing: grouping && placing,
            }
        });
    let card = open_card();
    let mut rng = Rng(0x00c0_91e5_a2e0_b17e);
    let mut counted = Vec::new();
    for (path, bindings, named) in models {
        let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
            skipped!("a graph of the planner's card test is not under the test models");
            continue;
        };
        let loads = rules.map(|rules| load_file_planned(&card, &file, bindings, 2, rules));
        let (_, elements) = loads[0].input_tensor(0);
        let inputs: Vec<Vec<u8>> = (0..3).map(|_| frame(elements, &mut rng)).collect();
        for half in [false, true] {
            let want = loads[0].solo(&inputs, half);
            assert!(want[0] != want[1], "{path}: the frames answer differently");
            let mut counts = [0; 4];
            for (at, model) in loads.iter().enumerate() {
                assert!(
                    model.solo(&inputs, half) == want,
                    "{path}, half {half}, {:?}: other bytes than the plan under no rule",
                    rules[at]
                );
                let mut claim = model.claim(2, false, half);
                let pair = model.call(&mut claim, &inputs, &[2, 0]);
                assert!(
                    pair[0] == want[2] && pair[1] == want[0],
                    "{path}, half {half}, {:?}: two requests of one call differ",
                    rules[at]
                );
                counts[at] = claim
                    .run
                    .as_ref()
                    .and_then(|run| run.prepared.as_ref())
                    .expect("prepared")
                    .launches
                    .len();
            }
            eprintln!(
                "{path} half {half}: launches {counts:?}, seat arena {:?}",
                loads.each_ref().map(|model| model.plan.input_at)
            );
            counted.push((path, counts, named));
        }
    }
    for (path, counted, named) in counted {
        assert_eq!(counted, named, "{path}");
    }
}

/// **The Supertonic voice's four graphs answer the same bytes under each rule of the shared planner**: the duration predictor and the text
/// encoder at 128 ids, the vector estimator at the first latent bucket and at 160 (past the columns kernel's gate, where its norms over the
/// channels fold) and the vocoder at the first latent bucket (its norms over the channels are `[1, 512, 576]`, the latent's 96 frames
/// six times, so they fold there), each loaded under no rule, with the groups alone, with
/// the placed copies alone and with both (and with both the folds of the Pads, of the norms over the channels and the composed copies: the
/// estimator's 29 sites, 579 to 550 launches at 96 and 509 to 480 at 160; its frames' mask read in the epilogue of the Conv before it, a
/// `[N, 1, T]` operand of `conv_mma::TailInput::Position`, 550 to 496 and 480 to 426; its MatMuls' biases and scales read in the MatMul's
/// epilogue, a MatMul heading its group, 496 to 458 and 426 to 388, the text encoder's 248 to 210 and the duration predictor's 149 to 127);
/// two requests of pseudo-random inputs at every port answer every output byte for byte under the exact products and under the speech words'
/// matrix-unit operands (one term, the pairs on the Convs and the MatMuls, and the Conv inputs' one term), and each load runs the launches
/// this test names.
///
/// **Mutation.** As [`each_rule_of_the_planner_answers_the_bytes_of_the_plan_without_it`]'s.
#[test]
#[ignore = "opens the card"]
fn the_voices_graphs_answer_the_same_bytes_under_each_rule() {
    const TEXT: &[(&str, u64)] = &[("batch_size", 1), ("text_length", 128)];
    let models: [PlannedModel; 5] = [
        (
            "onnx/tts-supertonic-3/duration_predictor.onnx",
            TEXT,
            [218, 141, 212, 127],
        ),
        (
            "onnx/tts-supertonic-3/text_encoder.onnx",
            TEXT,
            [359, 255, 335, 210],
        ),
        (
            "onnx/tts-supertonic-3/vector_estimator.onnx",
            &[
                ("batch_size", 1),
                ("text_length", 128),
                ("latent_length", 96),
            ],
            [913, 553, 875, 458],
        ),
        // past the columns kernel's gate: the norms over the channels fold
        (
            "onnx/tts-supertonic-3/vector_estimator.onnx",
            &[
                ("batch_size", 1),
                ("text_length", 128),
                ("latent_length", 160),
            ],
            [913, 553, 875, 388],
        ),
        (
            "onnx/tts-supertonic-3/vocoder.onnx",
            &[("batch_size", 1), ("latent_length", 96)],
            [153, 81, 153, 51],
        ),
    ];
    let rules =
        [(false, false), (true, false), (false, true), (true, true)].map(|(grouping, placing)| {
            Rules {
                placing,
                grouping,
                folding: grouping && placing,
                norms: grouping && placing,
                composing: grouping && placing,
            }
        });
    let card = open_card();
    let mut rng = Rng(0x5eed_0f7e_701c_e5a1);
    let mut counted = Vec::new();
    for (path, bindings, named) in models {
        let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
            skipped!("a graph of the voice is not under the test models");
            continue;
        };
        let loads = rules.map(|rules| load_file_planned(&card, &file, bindings, 1, rules));
        let inputs: Vec<Vec<Vec<u8>>> = (0..2).map(|_| loads[0].port_frames(&mut rng)).collect();
        let mut counts = [0; 4];
        // the exact products and the speech words' matrix-unit operands (a group's epilogue runs in the matrix unit's kernel there)
        for operands in [
            Operands(None, None),
            conv_mma::ConvMmaOperands::Half.into(),
            Operands::PAIRS_ON_BOTH,
            Operands::CONV_INPUTS_ONE_TERM,
        ] {
            let mut answers = Vec::new();
            for (at, model) in loads.iter().enumerate() {
                let mut claim = model.claim(1, false, operands);
                answers.push(
                    (0..inputs.len())
                        .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
                        .collect::<Vec<_>>(),
                );
                if operands.0.is_none() {
                    counts[at] = claim
                        .run
                        .as_ref()
                        .and_then(|run| run.prepared.as_ref())
                        .expect("prepared")
                        .launches
                        .len();
                }
            }
            assert!(
                answers[0][0] != answers[0][1],
                "{path}: the requests answer differently"
            );
            for (at, answer) in answers.iter().enumerate() {
                assert!(
                    *answer == answers[0],
                    "{path}, {operands:?}, {:?}: other bytes than the plan under no rule",
                    rules[at]
                );
            }
        }
        eprintln!(
            "{path}: launches {counts:?}, seat arena {:?}",
            loads.each_ref().map(|model| model.plan.input_at)
        );
        counted.push((path, counts, named));
    }
    for (path, counted, named) in counted {
        assert_eq!(counted, named, "{path}");
    }
}

/// A graph of the voice, its bindings and the seats it is run on.
type VoiceGraph = (&'static str, &'static [(&'static str, u64)], usize);

/// **The Supertonic voice's graphs on several seats answer each request's bytes alone**, the vector estimator at one and two rows a request
/// (its pointwise Convs of 2,048 channels run split on a target whose table splits them, `kernels::pointwise_split`), the text encoder at
/// 128 ids and the vocoder at the first latent bucket: requests of pseudo-random inputs in one call over four seats (two for the estimator
/// of two rows), in two orders, answer every output byte as each does alone, under each operand mode of the matrix unit (the exact
/// kernels, a Conv's operand pairs, and one `f16` term an operand for the Convs and the MatMuls, the speech word of the ADR-0050 amendment of
/// 2026-12-01). On a target whose table splits, the estimator's exact load runs split launches; under the pairs only its Convs, under one
/// term its Convs and its MatMuls, run on the matrix unit.
///
/// **Mutation.** Choose the parts by the seats, let a seat's parts share another seat's region, or combine the parts in another order on
/// one road: the requests differ from alone. (The parts chosen by the images of a launch are
/// [`a_row_of_the_estimators_batched_request_answers_its_one_row_request`]'s.)
#[test]
#[ignore = "opens the card"]
fn the_voices_graphs_on_several_seats_equal_the_requests_alone() {
    let text: &[(&str, u64)] = &[("batch_size", 1), ("text_length", 128)];
    // `(graph, bindings, seats)`: the estimator of two rows a request takes two seats, inside the admission's work a call
    let graphs: [VoiceGraph; 4] = [
        ("onnx/tts-supertonic-3/text_encoder.onnx", text, 4),
        (
            "onnx/tts-supertonic-3/vector_estimator.onnx",
            &[
                ("batch_size", 1),
                ("text_length", 128),
                ("latent_length", 96),
            ],
            4,
        ),
        (
            "onnx/tts-supertonic-3/vector_estimator.onnx",
            &[
                ("batch_size", 2),
                ("text_length", 128),
                ("latent_length", 96),
            ],
            2,
        ),
        (
            "onnx/tts-supertonic-3/vocoder.onnx",
            &[("batch_size", 1), ("latent_length", 96)],
            4,
        ),
    ];
    let card = open_card();
    let target = card_target(&card).expect("a known card");
    let mut rng = Rng(0x5eed_5917_c0de_0004);
    for (path, bindings, seats) in graphs {
        let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
            skipped!("a graph of the voice is not under the test models");
            continue;
        };
        let model = load_file(&card, &file, bindings, seats);
        let inputs: Vec<Vec<Vec<u8>>> = (0..seats).map(|_| model.port_frames(&mut rng)).collect();
        for operands in [
            Operands(None, None),
            conv_mma::ConvMmaOperands::HalfPair.into(),
            conv_mma::ConvMmaOperands::Half.into(),
            Operands::PAIRS_ON_BOTH,
        ] {
            let mut alone_claim = model.claim(1, false, operands);
            let alone: Vec<Vec<Vec<u8>>> = (0..seats)
                .map(|k| model.call_ports(&mut alone_claim, &inputs, &[k]).remove(0))
                .collect();
            let launches = &alone_claim
                .run
                .as_ref()
                .and_then(|run| run.prepared.as_ref())
                .expect("prepared")
                .launches;
            let count = |which: fn(&Which) -> bool| {
                launches
                    .iter()
                    .filter(|launch| which(&launch.kernel))
                    .count()
            };
            let splits = count(|kernel| matches!(kernel, Which::ConvPointwiseSplit(..)));
            let (convs, matmuls) = (
                count(|kernel| matches!(kernel, Which::ConvMma(..) | Which::ConvMmaSplit(..))),
                count(|kernel| matches!(kernel, Which::MatMulMma(_))),
            );
            let estimator = path.ends_with("vector_estimator.onnx");
            if estimator
                && operands.0.is_none()
                && !kernels::pointwise_split_tiles(target).is_empty()
            {
                assert!(
                    splits > 0,
                    "{path} {bindings:?}: the estimator's long sums run split"
                );
            }
            // the exact kernels run nothing on the matrix unit, the pair road keeps a MatMul exact, and one term and the pairs on
            // both run the estimator's MatMuls there; the estimator's long Convs run there in every mode but the exact one
            let on_unit = operands.1.is_some();
            assert!(
                (matmuls > 0 || !(estimator && on_unit)) && (matmuls == 0 || on_unit),
                "{path} {bindings:?} {operands:?}: {matmuls} matrix-unit MatMuls"
            );
            assert!(
                (convs > 0 || !(estimator && operands.0.is_some()))
                    && (convs == 0 || operands.0.is_some()),
                "{path} {bindings:?} {:?}: {convs} matrix-unit Convs",
                operands
            );
            let forward: Vec<usize> = (0..seats).collect();
            let shuffled: Vec<usize> = forward.iter().rev().copied().collect();
            for order in [forward, shuffled] {
                let mut claim = model.claim(seats, false, operands);
                let answers = model.call_ports(&mut claim, &inputs, &order);
                for (position, request) in order.iter().enumerate() {
                    assert!(
                        alone[*request] == answers[position],
                        "{path} {bindings:?} {:?}: request {request} at seat {position} of {order:?} differs from alone",
                        operands
                    );
                }
            }
            assert!(
                alone[0] != alone[1],
                "{path}: different requests answer different bytes"
            );
            eprintln!(
                "{path} {bindings:?} {:?}: {splits} split, {convs} matrix-unit Conv and {matmuls} MatMul launches, {seats} seats equal alone",
                operands
            );
        }
    }
}

/// The vector estimator's `Transpose -> LayerNorm -> Transpose` sites the load runs as one norm over the channels (`fold_channel_norms`):
/// 35 of its 36. The 36th spans 21 dispatches (its norm 8 after the first Transpose, its second Transpose 13 after the norm), and its source
/// held to the second Transpose's place grows the arena past the plan before the rule, so the planner keeps its three dispatches.
const ESTIMATOR_CHANNEL_NORMS: usize = 35;

/// **A row of the vector estimator's batched request answers its own one-row request's bytes**: the host serves a voice's rows as one
/// request of `batch_size` rows, two or four (`supertonic_road::BATCH_ROWS`, "a row of a batch is its own request's call"), so a split's
/// parts must be a function of one image, not of the images of a launch. A request of two rows, and at 96 frames one of four, of
/// pseudo-random inputs are each cut by their first axis into their rows, each called alone on the one-row load; each answers its share of the batched output,
/// byte for byte, under the exact kernels, the pairs, one term and the pairs on the Convs and the MatMuls (whose MatMul choice is one
/// batch's shape, `conv_mma::matmul_mma_applies`). A batched load runs split launches on a target whose table splits: the exact kernels' pointwise split
/// (`kernels::pointwise_split`), and under either 16-bit mode the matrix unit's (`conv_mma::conv_mma_split_rule`); in every mode its 28
/// border Pads are their Convs' padding. At a latent of 96 (below the columns kernel's gate, `kernels::LAYERNORM_COLUMNS_MIN_W`) no norm
/// runs over the channels, at a latent of 160 [`ESTIMATOR_CHANNEL_NORMS`] of them do.
///
/// **Mutation.** Choose the parts by the pixels of every image of the launch (`total / filters`): the one-row load splits where a batched
/// load does not, and a row differs.
#[test]
#[ignore = "opens the card"]
fn a_row_of_the_estimators_batched_request_answers_its_one_row_request() {
    let path = "onnx/tts-supertonic-3/vector_estimator.onnx";
    let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
        skipped!("the voice's estimator is not under the test models");
        return;
    };
    let card = open_card();
    let target = card_target(&card).expect("a known card");
    // below the columns kernel's gate no norm folds; from it the estimator's norms run over the channels
    for (latent, norms) in [
        (96, 0),
        (kernels::LAYERNORM_COLUMNS_MIN_W, ESTIMATOR_CHANNEL_NORMS),
    ] {
        let load = |rows: u64| {
            load_file(
                &card,
                &file,
                &[
                    ("batch_size", rows),
                    ("text_length", 128),
                    ("latent_length", latent),
                ],
                1,
            )
        };
        let one = load(1);
        // four rows of 160 frames pass the schedule's work cap (`tenta_schedule::graph::GRAPH_WORK_CAP`), so the voice loads its four-row
        // estimator up to 128 frames and this test holds four rows at 96 frames only
        let batches: &[usize] = if latent < kernels::LAYERNORM_COLUMNS_MIN_W {
            &[2, 4]
        } else {
            &[2]
        };
        for &rows in batches {
            let batched = load(rows as u64);
            let mut rng = Rng(0x5eed_5917_c0de_0005);
            let frames = batched.port_frames(&mut rng);
            for port in 0..batched.program.input_count {
                assert_eq!(
                    batched.input_tensor(port).0.shape[0],
                    rows as u64,
                    "input {port} leads with the rows"
                );
            }
            // the matrix unit's rows split the estimator's 2048 -> 512 at the latent's positions (k 2048, 16 tiles of one image) where the target has rows
            let mma_splits_here =
                conv_mma::conv_mma_split_rule(target, 2048, 512, latent).is_some();
            for operands in [
                Operands(None, None),
                conv_mma::ConvMmaOperands::HalfPair.into(),
                conv_mma::ConvMmaOperands::Half.into(),
                Operands::PAIRS_ON_BOTH,
            ] {
                let mut claim = batched.claim(1, false, operands);
                let together = batched
                    .call_ports(&mut claim, std::slice::from_ref(&frames), &[0])
                    .remove(0);
                let launches = &claim
                    .run
                    .as_ref()
                    .and_then(|run| run.prepared.as_ref())
                    .expect("prepared")
                    .launches;
                let count = |which: fn(&Which) -> bool| {
                    launches
                        .iter()
                        .filter(|launch| which(&launch.kernel))
                        .count()
                };
                let (pointwise_splits, mma_splits, edges, columns) = (
                    count(|kernel| matches!(kernel, Which::ConvPointwiseSplit(..))),
                    count(|kernel| matches!(kernel, Which::ConvMmaSplit(..))),
                    count(|kernel| matches!(kernel, Which::ConvEdge)),
                    count(|kernel| matches!(kernel, Which::LayerNormColumns(_))),
                );
                if operands.0.is_none() && !kernels::pointwise_split_tiles(target).is_empty() {
                    assert!(
                        pointwise_splits > 0,
                        "the {rows}-row estimator runs split launches"
                    );
                }
                assert!(
                    (mma_splits > 0) == (operands.0.is_some() && mma_splits_here),
                    "{:?}: {mma_splits} split matrix-unit launches",
                    operands
                );
                assert_eq!(
                    edges, 28,
                    "{:?}: the estimator's 28 border Pads are the padding of their Convs",
                    operands
                );
                assert_eq!(
                    columns, norms,
                    "latent {latent} {:?}: the estimator's norms between two swaps run over the channels",
                    operands
                );
                let mut alone_claim = one.claim(1, false, operands);
                for row in 0..rows {
                    let row_frames: Vec<Vec<u8>> = frames
                        .iter()
                        .map(|frame| {
                            frame[row * frame.len() / rows..(row + 1) * frame.len() / rows].to_vec()
                        })
                        .collect();
                    let alone = one
                        .call_ports(&mut alone_claim, &[row_frames], &[0])
                        .remove(0);
                    for (port, (whole, own)) in together.iter().zip(&alone).enumerate() {
                        assert_eq!(
                            whole.len(),
                            own.len() * rows,
                            "output {port} leads with the rows"
                        );
                        assert!(
                            whole[row * own.len()..(row + 1) * own.len()] == own[..],
                            "latent {latent} {rows} rows {:?}: row {row} of output {port} differs from its one-row request",
                            operands
                        );
                    }
                }
                eprintln!(
                    "{path} latent {latent} {rows} rows {:?}: {pointwise_splits} pointwise and {mma_splits} matrix-unit split launches, {edges} border Pads \
                 folded, {columns} norms over the channels, every row equals its one-row request",
                    operands
                );
            }
        }
    }
}

/// A graph of seven Pads, each before a Conv of another kernel, loaded under `rules`: a `[1, 32, 46, 46]` and a `[1, 8, 46, 46]` input, each
/// Pad one row above, two columns left, three rows below and four columns right by `+0.0`, then the dense kernel (eight channels, 3x3), the
/// tiled 3x3 at stride one, the depthwise 3x3, the general kernel (5x5), the direct 3x3 (stride three), the tiled 3x3 at stride two (two
/// filters a thread) and the depthwise 3x3 at stride two. The first filter's first weight (channel 0, the kernel's first row and column) is
/// `+inf`, so an output of that filter whose first tap lies in the padding is a NaN (`+0.0 * inf`) and any other of its outputs is infinite;
/// the other weights and the biases are pseudo-random. Under operand pairs the one-group Convs of 2,400 outputs run on the matrix unit.
fn padded_convs(card: &Arc<Card>, rules: Rules) -> Loaded {
    use tenta_schedule::graph::{Dim, GraphNode};
    let conv = |group: u64, kernel: [u64; 2], stride: u64| GraphOp::Conv {
        group,
        kernel,
        pads: [0; 4],
        strides: [stride, stride],
        dilations: [1, 1],
    };
    let pad = GraphOp::Pad {
        pads: vec![0, 0, 1, 2, 0, 0, 3, 4],
        edge: false,
        value: 0,
    };
    // (the input port, the Conv, its weights' dimensions, its result's)
    let branches: [(u32, GraphOp, [u64; 4], [u64; 4]); 7] = [
        (1, conv(1, [3, 3], 1), [16, 8, 3, 3], [1, 16, 48, 50]),
        (0, conv(1, [3, 3], 1), [32, 32, 3, 3], [1, 32, 48, 50]),
        (0, conv(32, [3, 3], 1), [32, 1, 3, 3], [1, 32, 48, 50]),
        (0, conv(1, [5, 5], 1), [16, 32, 5, 5], [1, 16, 46, 48]),
        (0, conv(1, [3, 3], 3), [16, 32, 3, 3], [1, 16, 16, 17]),
        (0, conv(1, [3, 3], 2), [32, 32, 3, 3], [1, 32, 24, 25]),
        (0, conv(32, [3, 3], 2), [32, 1, 3, 3], [1, 32, 24, 25]),
    ];
    let count = u32::try_from(branches.len()).unwrap();
    let mut dims: Vec<Vec<u64>> = vec![vec![1, 32, 46, 46], vec![1, 8, 46, 46]];
    for (_, _, weights, _) in &branches {
        dims.push(weights.to_vec());
        dims.push(vec![weights[0]]);
    }
    let mut nodes = Vec::new();
    let mut outputs = Vec::new();
    for (at, (port, op, _, out)) in branches.iter().enumerate() {
        let at = u32::try_from(at).unwrap();
        let (weights, padded) = (2 + 2 * at, 2 + 2 * count + 2 * at);
        let channels = dims[*port as usize][1];
        dims.push(vec![1, channels, 50, 52]);
        dims.push(out.to_vec());
        nodes.push(GraphNode {
            op: pad.clone(),
            dtype: 66,
            operands: vec![*port],
            result: padded,
        });
        nodes.push(GraphNode {
            op: op.clone(),
            dtype: 66,
            operands: vec![padded, weights, weights + 1],
            result: padded + 1,
        });
        outputs.push(padded + 1);
    }
    let program = GraphProgram {
        input_count: 2,
        weight_count: 2 * count,
        dtypes: vec![66; dims.len()],
        dims: dims
            .iter()
            .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes,
        outputs,
        input_symbols: vec![vec![0; 4]; 2],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let mut rng = Rng(0x0bad_5eed_0f1e_1d5a);
    let mut span = Vec::new();
    let mut offsets = Vec::new();
    for weight in &dims[2..2 + 2 * branches.len()] {
        offsets.push(span.len() as u64);
        let count: u64 = weight.iter().product();
        let mut values: Vec<f32> = (0..count).map(|_| rng.unit()).collect();
        if weight.len() == 4 {
            // the first filter's first tap of its first channel
            values[0] = f32::INFINITY;
        }
        span.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        span.resize(span.len().next_multiple_of(64), 0);
    }
    let plan = Arc::new(
        plan_of(
            &program,
            &[],
            offsets,
            rules,
            card_target(card).expect("a known card"),
            kernels::Stored::F32,
        )
        .expect("a plan"),
    );
    let weights = card.alloc(span.len()).expect("weights");
    weights.write(&span).expect("written");
    Loaded {
        card: Arc::clone(card),
        program: Arc::new(program),
        plan,
        weights,
        seats: 2,
    }
}

/// **A Pad read as its Conv's padding answers the Pad's bytes, a padding tap's product taken** (the ADR-0045 amendment of 2026-11-30, a Pad
/// is its Conv's padding, on this backend's kernels): [`padded_convs`] loaded with every Pad a dispatch and with the seven Pads folded
/// answers every output byte for byte, for two requests alone and both in one call on two seats, in the `f32` kernels (each of the seven
/// named below) and under operand pairs, where the folded load runs Convs on the matrix unit. The padding is larger below and to the right
/// than above and to the left, so every kernel reads past both far edges. In the `f32` kernels the first output of the first filter, whose
/// first tap lies in the padding under an infinite weight, is a NaN in both loads, and an output of it whose first tap lies inside is
/// infinite: a kernel that skipped a padding tap would answer a number there.
///
/// Then Supertonic-3's border Pads ([`edge_padded_rows`], at the dilations 1, 2, 4 and 8): every Pad folded and every Conv run by the general
/// kernel's edge form (`graph_conv_edge_f32`, with and without its Relu epilogue) answers the bytes of the Pads, alone and two requests in
/// one call on two seats.
///
/// **Mutation.** Run the folded Conv with the padding on the other sides, with no padding at all, or by a kernel that skips a tap outside
/// the plane, or clamp a border tap to another element than the nearest inside: an output differs.
#[test]
#[ignore = "opens the card"]
fn a_pad_read_as_its_convs_padding_answers_the_pads_bytes() {
    let card = open_card();
    let kept = padded_convs(
        &card,
        Rules {
            folding: false,
            ..Rules::ALL
        },
    );
    let folded = padded_convs(&card, Rules::ALL);
    assert!(kept.plan.pads.is_empty());
    assert_eq!(folded.plan.pads.len(), 7, "every Pad is its Conv's padding");
    let mut rng = Rng(0x0000_7a9e_50f2_e205);
    let inputs: Vec<Vec<Vec<u8>>> = (0..2).map(|_| kept.port_frames(&mut rng)).collect();
    for half in [false, true] {
        let answers = |model: &Loaded| -> (Vec<Vec<Vec<u8>>>, Vec<Which>) {
            let mut claim = model.claim(1, false, half);
            let alone: Vec<Vec<Vec<u8>>> = (0..inputs.len())
                .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
                .collect();
            let mut pair = model.claim(2, false, half);
            let together = model.call_ports(&mut pair, &inputs, &[1, 0]);
            assert!(
                together[0] == alone[1] && together[1] == alone[0],
                "half {half}: two requests of one call differ from the requests alone"
            );
            let launches = claim
                .run
                .as_ref()
                .and_then(|run| run.prepared.as_ref())
                .expect("prepared")
                .launches
                .iter()
                .map(|launch| launch.kernel)
                .collect();
            (alone, launches)
        };
        let (want, with_pads) = answers(&kept);
        let (got, without) = answers(&folded);
        assert_eq!((with_pads.len(), without.len()), (14, 7), "half {half}");
        if half {
            let on_the_matrix_unit = without
                .iter()
                .filter(|kernel| matches!(kernel, Which::ConvMma(..)))
                .count();
            assert!(on_the_matrix_unit >= 3, "{without:?}");
        } else {
            assert!(
                matches!(
                    without.as_slice(),
                    [
                        Which::ConvDense,
                        Which::ConvTile3(kernels::Tile3 { stride: 1, .. }),
                        Which::ConvDepthwise([3, 3]),
                        Which::Conv,
                        Which::ConvDirect3,
                        Which::ConvTile3(kernels::Tile3 { stride: 2, .. }),
                        Which::ConvDepthwise([3, 3]),
                    ]
                ),
                "{without:?}"
            );
        }
        assert!(want[0] != want[1], "the requests answer differently");
        for (request, (want, got)) in want.iter().zip(&got).enumerate() {
            for (port, (want, got)) in want.iter().zip(got).enumerate() {
                assert!(
                    want == got,
                    "half {half}, request {request}, output {port}: the folded Pad answers other bytes"
                );
            }
        }
        if !half {
            for (port, bytes) in want[0].iter().enumerate() {
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes(*chunk))
                    .collect();
                let columns = [50, 50, 50, 48, 17, 25, 25][port];
                assert!(
                    values[0].is_nan(),
                    "output {port}: a padding tap under an infinite weight"
                );
                // the second row's third column reads the input's own element under that weight
                assert!(
                    values[columns + 2].is_infinite(),
                    "output {port}: {} where the first tap lies inside",
                    values[columns + 2]
                );
            }
        }
    }
    // Supertonic-3's border Pads before its one-row depthwise Convs: every Pad folded, each Conv on the general kernel's edge form, the bytes
    // of the Pads, alone and two requests on two seats
    let kept = edge_padded_rows(
        &card,
        Rules {
            folding: false,
            ..Rules::ALL
        },
    );
    let folded = edge_padded_rows(&card, Rules::ALL);
    assert!(kept.plan.pads.is_empty());
    assert_eq!(
        folded.plan.pads.len(),
        4,
        "every border Pad is its Conv's padding"
    );
    assert!(folded.plan.pads.values().all(|fold| fold.edge));
    let inputs: Vec<Vec<Vec<u8>>> = (0..2).map(|_| kept.port_frames(&mut rng)).collect();
    for half in [false, true] {
        let answers = |model: &Loaded| -> (Vec<Vec<Vec<u8>>>, Vec<Which>) {
            let mut claim = model.claim(1, false, half);
            let alone: Vec<Vec<Vec<u8>>> = (0..inputs.len())
                .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
                .collect();
            let mut pair = model.claim(2, false, half);
            let together = model.call_ports(&mut pair, &inputs, &[1, 0]);
            assert!(
                together[0] == alone[1] && together[1] == alone[0],
                "half {half}: two requests of one call differ from the requests alone"
            );
            let launches = claim
                .run
                .as_ref()
                .and_then(|run| run.prepared.as_ref())
                .expect("prepared")
                .launches
                .iter()
                .map(|launch| launch.kernel)
                .collect();
            (alone, launches)
        };
        let (want, with_pads) = answers(&kept);
        let (got, without) = answers(&folded);
        let edges = without
            .iter()
            .filter(|kernel| matches!(kernel, Which::ConvEdge))
            .count();
        assert_eq!(edges, 4, "half {half}: {without:?}");
        assert_eq!(
            with_pads.len(),
            without.len() + 4,
            "half {half}: {with_pads:?}"
        );
        assert!(want[0] != want[1], "the requests answer differently");
        for (request, (want, got)) in want.iter().zip(&got).enumerate() {
            for (port, (want, got)) in want.iter().zip(got).enumerate() {
                assert!(
                    want == got,
                    "half {half}, request {request}, output {port}: the folded border Pad answers other bytes"
                );
            }
        }
    }
}

/// Supertonic-3's estimator pattern, loaded under `rules`: a `[1, 512, 96]` input squared (the estimator's `Mul`), then four branches, one
/// for each of its dilations 1, 2, 4 and 8: a Pad by its border of `2 * dilation` positions either side of the row, read through an
/// Unsqueeze as `[1, 512, 1, 96 + 4 * dilation]` by a depthwise `[1, 5]` Conv at that dilation with no padding of its own (`[1, 512, 1, 96]`),
/// the Conv of dilations 2 and 8 followed by a Relu (its epilogue). Weights and biases pseudo-random.
fn edge_padded_rows(card: &Arc<Card>, rules: Rules) -> Loaded {
    use tenta_schedule::graph::{Dim, GraphNode};
    const DILATIONS: [u64; 4] = [1, 2, 4, 8];
    let count = u32::try_from(DILATIONS.len()).unwrap();
    let mut dims: Vec<Vec<u64>> = vec![vec![1, 512, 96]];
    for _ in DILATIONS {
        dims.push(vec![512, 1, 1, 5]);
        dims.push(vec![512]);
    }
    let mut nodes = Vec::new();
    let mut outputs = Vec::new();
    let mut node = |dims: &mut Vec<Vec<u64>>, op: GraphOp, operands: Vec<u32>, result: Vec<u64>| {
        let value = u32::try_from(dims.len()).unwrap();
        dims.push(result);
        nodes.push(GraphNode {
            op,
            dtype: 66,
            operands,
            result: value,
        });
        value
    };
    let squared = node(&mut dims, GraphOp::Mul, vec![0, 0], vec![1, 512, 96]);
    for (at, dilation) in DILATIONS.into_iter().enumerate() {
        let weights = 1 + 2 * u32::try_from(at).unwrap();
        let padded = node(
            &mut dims,
            GraphOp::Pad {
                pads: vec![0, 0, 2 * dilation, 0, 0, 2 * dilation],
                edge: true,
                value: 0,
            },
            vec![squared],
            vec![1, 512, 96 + 4 * dilation],
        );
        let row = node(
            &mut dims,
            GraphOp::Unsqueeze { axes: vec![2] },
            vec![padded],
            vec![1, 512, 1, 96 + 4 * dilation],
        );
        let conv = node(
            &mut dims,
            GraphOp::Conv {
                group: 512,
                kernel: [1, 5],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, dilation],
            },
            vec![row, weights, weights + 1],
            vec![1, 512, 1, 96],
        );
        let out = if dilation == 2 || dilation == 8 {
            node(&mut dims, GraphOp::Relu, vec![conv], vec![1, 512, 1, 96])
        } else {
            conv
        };
        outputs.push(out);
    }
    let program = GraphProgram {
        input_count: 1,
        weight_count: 2 * count,
        dtypes: vec![66; dims.len()],
        dims: dims
            .iter()
            .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes,
        outputs,
        input_symbols: vec![vec![0; 3]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let mut rng = Rng(0x0ed9_e5ee_d0f1_e1d5);
    let mut span = Vec::new();
    let mut offsets = Vec::new();
    for weight in &dims[1..1 + 2 * DILATIONS.len()] {
        offsets.push(span.len() as u64);
        let count: u64 = weight.iter().product();
        span.extend((0..count).flat_map(|_| rng.unit().to_le_bytes()));
        span.resize(span.len().next_multiple_of(64), 0);
    }
    let plan = Arc::new(
        plan_of(
            &program,
            &[],
            offsets,
            rules,
            card_target(card).expect("a known card"),
            kernels::Stored::F32,
        )
        .expect("a plan"),
    );
    let weights = card.alloc(span.len()).expect("weights");
    weights.write(&span).expect("written");
    Loaded {
        card: Arc::clone(card),
        program: Arc::new(program),
        plan,
        weights,
        seats: 2,
    }
}

/// Supertonic-3's estimator norm over the channels, loaded under `rules` with the arena's float values stored as `storage` says: two
/// inputs, `[2, 512, 200]` and `[2, 37, 170]` (both rows past the columns kernel's gate, `kernels::LAYERNORM_COLUMNS_MIN_W`; the second's
/// last column tile short, channels past and short of the
/// sum's four-element steps), each squared (the estimator's `Mul`), then `Transpose(perm = [0, 2, 1])`, a LayerNormalization over the
/// last axis and `Transpose(perm = [0, 2, 1])` back: the first with a bias and a Relu behind it, the second with no bias, its second
/// Transpose writing the output port. Scales and biases pseudo-random, the scales around one.
fn channel_normed_rows(card: &Arc<Card>, rules: Rules, storage: kernels::Stored) -> Loaded {
    use tenta_schedule::graph::{Dim, GraphNode};
    // input 0, input 1, the first norm's scale and bias, the second's scale
    let mut dims: Vec<Vec<u64>> = vec![
        vec![2, 512, 200],
        vec![2, 37, 170],
        vec![512],
        vec![512],
        vec![37],
    ];
    let mut nodes = Vec::new();
    let mut node = |dims: &mut Vec<Vec<u64>>, op: GraphOp, operands: Vec<u32>, result: Vec<u64>| {
        let value = u32::try_from(dims.len()).unwrap();
        dims.push(result);
        nodes.push(GraphNode {
            op,
            dtype: 66,
            operands,
            result: value,
        });
        value
    };
    let swap = || GraphOp::Transpose {
        perm: vec![0, 2, 1],
    };
    let norm = GraphOp::LayerNorm {
        epsilon: 1e-5_f32.to_bits(),
    };
    let mut outputs = Vec::new();
    for (input, (c, w), weights) in [(0, (512, 200), vec![2, 3]), (1, (37, 170), vec![4])] {
        let squared = node(&mut dims, GraphOp::Mul, vec![input, input], vec![2, c, w]);
        let moved = node(&mut dims, swap(), vec![squared], vec![2, w, c]);
        let operands: Vec<u32> = std::iter::once(moved).chain(weights).collect();
        let normed = node(&mut dims, norm.clone(), operands, vec![2, w, c]);
        let back = node(&mut dims, swap(), vec![normed], vec![2, c, w]);
        outputs.push(if input == 0 {
            node(&mut dims, GraphOp::Relu, vec![back], vec![2, c, w])
        } else {
            back
        });
    }
    let program = GraphProgram {
        input_count: 2,
        weight_count: 3,
        dtypes: vec![66; dims.len()],
        dims: dims
            .iter()
            .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes,
        outputs,
        input_symbols: vec![vec![0; 3]; 2],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let mut rng = Rng(0x0c4a_77e1_5e0d_a7a5);
    let mut span = Vec::new();
    let mut offsets = Vec::new();
    for (at, weight) in dims[2..5].iter().enumerate() {
        offsets.push(span.len() as u64);
        let count: u64 = weight.iter().product();
        // a scale around one, a bias around zero
        let base = if at == 1 { 0.0 } else { 1.0 };
        span.extend((0..count).flat_map(|_| (base + rng.unit()).to_le_bytes()));
        span.resize(span.len().next_multiple_of(64), 0);
    }
    let plan = Arc::new(
        plan_of(
            &program,
            &[],
            offsets,
            rules,
            card_target(card).expect("a known card"),
            storage,
        )
        .expect("a plan"),
    );
    let weights = card.alloc(span.len()).expect("weights");
    weights.write(&span).expect("written");
    Loaded {
        card: Arc::clone(card),
        program: Arc::new(program),
        plan,
        weights,
        seats: 2,
    }
}

/// **A layer norm read over the channels answers the bytes of the two Transposes and the norm** (the shared `fold_channel_norms`, on this
/// backend's columns kernel): [`channel_normed_rows`] loaded without the rule and with it answers every output byte for byte, for two
/// requests alone and both in one call on two seats, under `f32` storage (both sites folded, each one launch of
/// `graph_layernorm_columns{cols}_f32` where it was two swaps and a rows norm) and under half storage (the first site folded; the second keeps
/// its three launches, its second Transpose rounding nothing into the `f32` port the norm's binary16 result is widened into).
///
/// **Mutation.** Sum a column in another order, divide by another count, read the scale by the column instead of the channel, store a
/// column past the row's end, or fold the second site under half storage: an output differs or a count does.
#[test]
#[ignore = "opens the card"]
fn a_norm_read_over_the_channels_answers_the_swaps_bytes() {
    let card = open_card();
    let mut rng = Rng(0x0c4a_77e1_5e0d_a7a6);
    for (storage, sites) in [(kernels::Stored::F32, 2), (kernels::Stored::F16, 1)] {
        let kept = channel_normed_rows(
            &card,
            Rules {
                norms: false,
                ..Rules::ALL
            },
            storage,
        );
        let folded = channel_normed_rows(&card, Rules::ALL, storage);
        assert!(kept.plan.norms.is_empty());
        assert_eq!(folded.plan.norms.len(), sites, "{storage:?}");
        let inputs: Vec<Vec<Vec<u8>>> = (0..2).map(|_| kept.port_frames(&mut rng)).collect();
        let answers = |model: &Loaded| -> (Vec<Vec<Vec<u8>>>, Vec<Which>) {
            let mut claim = model.claim(1, false, false);
            let alone: Vec<Vec<Vec<u8>>> = (0..inputs.len())
                .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
                .collect();
            let mut pair = model.claim(2, false, false);
            let together = model.call_ports(&mut pair, &inputs, &[1, 0]);
            assert!(
                together[0] == alone[1] && together[1] == alone[0],
                "{storage:?}: two requests of one call differ from the requests alone"
            );
            let launches = claim
                .run
                .as_ref()
                .and_then(|run| run.prepared.as_ref())
                .expect("prepared")
                .launches
                .iter()
                .map(|launch| launch.kernel)
                .collect();
            (alone, launches)
        };
        let (want, with_swaps) = answers(&kept);
        let (got, without) = answers(&folded);
        let columns = without
            .iter()
            .filter(|kernel| matches!(kernel, Which::LayerNormColumns(_)))
            .count();
        assert_eq!(columns, sites, "{storage:?}: {without:?}");
        assert_eq!(
            with_swaps.len(),
            without.len() + 2 * sites,
            "{storage:?}: {with_swaps:?}"
        );
        assert!(want[0] != want[1], "the requests answer differently");
        for (request, (want, got)) in want.iter().zip(&got).enumerate() {
            for (port, (want, got)) in want.iter().zip(got).enumerate() {
                assert!(
                    want == got,
                    "{storage:?}, request {request}, output {port}: the norm over the channels answers other bytes"
                );
            }
        }
        eprintln!(
            "{storage:?}: {sites} norms over the channels, {} launches where there were {}, the bytes of the swaps alone and on two seats",
            without.len(),
            with_swaps.len()
        );
    }
}

/// The chains of copies of Supertonic-3's estimator, loaded under `rules` with the arena's float values stored as `storage` says: six
/// inputs, each squared (a value of the arena), then
///
/// - the cross attention's query: `[2, 50, 256]` split on its last axis, each half unsqueezed to `[1, 2, 50, 128]`, joined on axis 0;
/// - its key: the same chain, then `Transpose(perm = [0, 1, 3, 2])`;
/// - its output: `[2, 2, 40, 128]` split on axis 0 into two `[1, 2, 40, 128]`, joined on axis 3;
/// - the rotary: `Transpose(perm = [2, 0, 1, 3])` of `[2, 30, 8, 64]`, read by its two halves of the last axis;
/// - a Tile of `[1, 1, 128]` by `[2, 1, 1]`, then `Transpose(perm = [0, 2, 1])`;
/// - an Expand of `[1, 5, 7]` to `[3, 5, 7]`, then a Slice of its last axis from 6 by -2;
///
/// each result through a Relu into its output port (seven ports).
fn composed_chains(card: &Arc<Card>, rules: Rules, storage: kernels::Stored) -> Loaded {
    use tenta_schedule::graph::{Dim, GraphNode};
    let mut dims: Vec<Vec<u64>> = vec![
        vec![2, 50, 256],
        vec![2, 50, 256],
        vec![2, 2, 40, 128],
        vec![2, 30, 8, 64],
        vec![1, 1, 128],
        vec![1, 5, 7],
    ];
    let inputs = u32::try_from(dims.len()).unwrap();
    let mut nodes = Vec::new();
    let mut node = |dims: &mut Vec<Vec<u64>>, op: GraphOp, operands: Vec<u32>, result: Vec<u64>| {
        let value = u32::try_from(dims.len()).unwrap();
        dims.push(result);
        nodes.push(GraphNode {
            op,
            dtype: 66,
            operands,
            result: value,
        });
        value
    };
    let slice = |axis: i64, start: i64, end: i64, step: i64| GraphOp::Slice {
        starts: vec![start],
        ends: vec![end],
        axes: vec![axis],
        steps: vec![step],
    };
    let transpose = |perm: &[usize]| GraphOp::Transpose {
        perm: perm.to_vec(),
    };
    let squared: Vec<u32> = (0..inputs)
        .map(|input| {
            let extents = dims[input as usize].clone();
            node(&mut dims, GraphOp::Mul, vec![input, input], extents)
        })
        .collect();
    let mut results = Vec::new();
    // the query and the key: two halves of the last axis, unsqueezed and joined on a new first axis
    for (at, key) in [(0, false), (1, true)] {
        let halves: Vec<u32> = [(0, 128), (128, 256)]
            .into_iter()
            .map(|(start, end)| {
                let half = node(
                    &mut dims,
                    slice(2, start, end, 1),
                    vec![squared[at]],
                    vec![2, 50, 128],
                );
                node(
                    &mut dims,
                    GraphOp::Unsqueeze { axes: vec![0] },
                    vec![half],
                    vec![1, 2, 50, 128],
                )
            })
            .collect();
        let joined = node(
            &mut dims,
            GraphOp::Concat { axis: 0 },
            halves,
            vec![2, 2, 50, 128],
        );
        results.push(if key {
            node(
                &mut dims,
                transpose(&[0, 1, 3, 2]),
                vec![joined],
                vec![2, 2, 128, 50],
            )
        } else {
            joined
        });
    }
    // the output: two windows of the first axis joined on the last
    let windows: Vec<u32> = [(0, 1), (1, 2)]
        .into_iter()
        .map(|(start, end)| {
            node(
                &mut dims,
                slice(0, start, end, 1),
                vec![squared[2]],
                vec![1, 2, 40, 128],
            )
        })
        .collect();
    results.push(node(
        &mut dims,
        GraphOp::Concat { axis: 3 },
        windows,
        vec![1, 2, 40, 256],
    ));
    // the rotary: one Transpose read by its two halves
    let moved = node(
        &mut dims,
        transpose(&[2, 0, 1, 3]),
        vec![squared[3]],
        vec![8, 2, 30, 64],
    );
    for (start, end) in [(0, 32), (32, 64)] {
        results.push(node(
            &mut dims,
            slice(-1, start, end, 1),
            vec![moved],
            vec![8, 2, 30, 32],
        ));
    }
    let tiled = node(
        &mut dims,
        GraphOp::Tile {
            repeats: vec![2, 1, 1],
        },
        vec![squared[4]],
        vec![2, 1, 128],
    );
    results.push(node(
        &mut dims,
        transpose(&[0, 2, 1]),
        vec![tiled],
        vec![2, 128, 1],
    ));
    let expanded = node(
        &mut dims,
        GraphOp::Expand {
            shape: vec![3, 5, 7],
        },
        vec![squared[5]],
        vec![3, 5, 7],
    );
    results.push(node(
        &mut dims,
        slice(2, 6, -9, -2),
        vec![expanded],
        vec![3, 5, 4],
    ));
    let outputs: Vec<u32> = results
        .into_iter()
        .map(|result| {
            let extents = dims[result as usize].clone();
            node(&mut dims, GraphOp::Relu, vec![result], extents)
        })
        .collect();
    let program = GraphProgram {
        input_count: inputs,
        weight_count: 0,
        dtypes: vec![66; dims.len()],
        input_symbols: dims[..inputs as usize]
            .iter()
            .map(|extents| vec![0; extents.len()])
            .collect(),
        dims: dims
            .iter()
            .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes,
        outputs,
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let plan = Arc::new(
        plan_of(
            &program,
            &[],
            Vec::new(),
            rules,
            card_target(card).expect("a known card"),
            storage,
        )
        .expect("a plan"),
    );
    let weights = card.alloc(64).expect("weights");
    Loaded {
        card: Arc::clone(card),
        program: Arc::new(program),
        plan,
        weights,
        seats: 2,
    }
}

/// **A composed copy answers the bytes of the copies it stands for** (the shared `compose_copies`, run by this backend's gather):
/// [`composed_chains`] loaded without the rule and with it answers every output byte for byte, for two requests alone and both in one call
/// on two seats, under `f32` storage and under half storage. With the rule each chain is one gather: the query's and the output's Concat run
/// as one launch at their last part, the key's Concat and its Transpose as one, the rotary's two halves read the Transpose's source and the
/// Transpose goes, the Tile and the Expand go into the copy behind them: seven copies composed, seven launches fewer (without the rule the
/// query's parts and the output's windows are placed, `place_copies`, so the query ran its two Slices and the output its two parts).
///
/// **Mutation.** Compose two offsets with a carry, take a part's constant from the wrong axis, read the middle instead of the source, or keep
/// a gone copy's launch: an output differs or a count does.
#[test]
#[ignore = "opens the card"]
fn a_composed_copy_answers_the_copies_bytes() {
    let card = open_card();
    let mut rng = Rng(0x0c09_1e5c_0de5_0007);
    for storage in [kernels::Stored::F32, kernels::Stored::F16] {
        let kept = composed_chains(
            &card,
            Rules {
                composing: false,
                ..Rules::ALL
            },
            storage,
        );
        let composed = composed_chains(&card, Rules::ALL, storage);
        assert!(kept.plan.composed.is_empty());
        assert_eq!(composed.plan.composed.len(), 7, "{storage:?}");
        let inputs: Vec<Vec<Vec<u8>>> = (0..2).map(|_| kept.port_frames(&mut rng)).collect();
        let answers = |model: &Loaded| -> (Vec<Vec<Vec<u8>>>, usize) {
            let mut claim = model.claim(1, false, false);
            let alone: Vec<Vec<Vec<u8>>> = (0..inputs.len())
                .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
                .collect();
            let mut pair = model.claim(2, false, false);
            let together = model.call_ports(&mut pair, &inputs, &[1, 0]);
            assert!(
                together[0] == alone[1] && together[1] == alone[0],
                "{storage:?}: two requests of one call differ from the requests alone"
            );
            let launches = claim
                .run
                .as_ref()
                .and_then(|run| run.prepared.as_ref())
                .expect("prepared")
                .launches
                .len();
            (alone, launches)
        };
        let (want, with_copies) = answers(&kept);
        let (got, without) = answers(&composed);
        assert!(want[0] != want[1], "the requests answer differently");
        for (request, (want, got)) in want.iter().zip(&got).enumerate() {
            for (port, (want, got)) in want.iter().zip(got).enumerate() {
                assert!(
                    want == got,
                    "{storage:?}, request {request}, output {port}: the composed copy answers other bytes"
                );
            }
        }
        eprintln!(
            "{storage:?}: {} copies composed, {without} launches where there were {with_copies}, the bytes of the copies alone and on two seats",
            composed.plan.composed.len()
        );
        assert_eq!(with_copies, without + 7, "{storage:?}");
    }
}

/// **YOLOX-tiny: four different frames over four seats equal the same frames alone**, as YuNet's test does.
#[test]
#[ignore = "opens the card"]
fn yolox_frames_on_several_seats_equal_the_frames_alone() {
    const R: usize = 4;
    let Some(model) = load("yolox/yolox_tiny.onnx", &[], false, R) else {
        skipped!("the pinned YOLOX model is not cached");
        return;
    };
    let mut rng = Rng(0x005e_ed0f_ab1e);
    let (_, elements) = model.input_tensor(0);
    let inputs: Vec<Vec<u8>> = (0..R).map(|_| frame(elements, &mut rng)).collect();
    let solo = model.solo(&inputs, false);
    let mut together = model.claim(R, false, false);
    let many = model.call(&mut together, &inputs, &(0..R).collect::<Vec<_>>());
    for k in 0..R {
        assert!(
            solo[k] == many[k],
            "frame {k} differs between alone and together"
        );
    }
    assert!(
        solo[0] != solo[1],
        "different frames must answer different bits"
    );
}

/// **Every graph family answers its bytes alone and in flight** (ABI 67 group 47, the ADR-0013 amendment of 2026-12-01: a permanent
/// solo-versus-in-flight test a family): the recognizer's lines, the PP-OCR detector's images (in `f32` and with its Convs over operand pairs)
/// and YOLOX-tiny's frames, in calls of one and of two requests in flight together on two seat sets, collected in the other order and
/// with the sets swapped, answer what each answers alone. A model that is not cached is skipped by name.
///
/// **Mutation caught.** A collect reading another seat set's outputs, a second call's inputs staged where the first call reads, or a seat
/// left held after its collect: an assertion fails.
#[test]
#[ignore = "opens the card"]
fn every_graph_family_answers_its_bytes_alone_and_in_flight() {
    let mut rng = Rng(0x0047_a11e_f117_0047);
    let mut ran = 0;
    if let Some(model) = load(REC, REC_BINDINGS, true, 4) {
        let inputs = lines(&model, &[1280, 640, 320, 80], &mut rng);
        assert!(
            model.in_flight_equals_alone(&inputs, false),
            "the recognizer"
        );
        ran += 1;
    } else {
        skipped!("the pinned recognition model is not cached");
    }
    for half in [false, true] {
        if let Some(model) = load(DET, DET_BINDINGS, false, 4) {
            let (_, elements) = model.input_tensor(0);
            let inputs: Vec<Vec<u8>> = (0..4).map(|_| frame(elements, &mut rng)).collect();
            assert!(
                model.in_flight_equals_alone(&inputs, half),
                "the detector, operand pairs {half}"
            );
            ran += 1;
        } else {
            skipped!("the pinned detector model is not cached");
        }
    }
    if let Some(model) = load("yolox/yolox_tiny.onnx", &[], false, 4) {
        let (_, elements) = model.input_tensor(0);
        let inputs: Vec<Vec<u8>> = (0..4).map(|_| frame(elements, &mut rng)).collect();
        assert!(model.in_flight_equals_alone(&inputs, false), "YOLOX-tiny");
        ran += 1;
    } else {
        skipped!("the pinned YOLOX model is not cached");
    }
    println!("{ran} families held in flight");
}

/// **The check has teeth**: with every seat the same memory (a deliberately shared scratch) the recognition lines of one call no longer
/// equal the lines alone.
#[test]
#[ignore = "opens the card"]
fn a_shared_scratch_breaks_the_solo_equality() {
    const R: usize = 8;
    let Some(model) = load(REC, REC_BINDINGS, true, R) else {
        skipped!("the pinned recognition model is not cached");
        return;
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let inputs = lines(&model, &[1280, 960, 640, 320, 160, 80, 40, 1280], &mut rng);
    let solo = model.solo(&inputs, false);
    let mut together = model.claim(R, true, false);
    let many = model.call(&mut together, &inputs, &(0..R).collect::<Vec<_>>());
    assert!(
        (0..R).any(|k| solo[k] != many[k]),
        "seats sharing one scratch must be caught by the solo-vs-together comparison"
    );
}

/// **More requests than seats runs serially, equal to alone, and is counted and named**: a load of 8 request slots on 2 seats.
#[test]
#[ignore = "opens the card"]
fn more_requests_than_seats_run_serially_and_are_counted() {
    let Some(model) = load(REC, REC_BINDINGS, true, 8) else {
        skipped!("the pinned recognition model is not cached");
        return;
    };
    let mut rng = Rng(0xfeed_face_1234_5678);
    let inputs = lines(&model, &[1280, 640, 320, 160], &mut rng);
    let solo = model.solo(&inputs, false);
    let mut claim = model.claim(2, false, false);
    let before = serial_fallbacks()[2];
    let answers = model.call(&mut claim, &inputs, &[0, 1, 2, 3]);
    for k in 0..4 {
        assert!(solo[k] == answers[k], "line {k}");
    }
    let after = serial_fallbacks()[2];
    assert_eq!(after.0, "more-requests-than-seats");
    assert_eq!((after.1 - before.1, after.2 - before.2), (1, 4));
}

/// **Each reason a call cannot overlap is named, and only that reason**, and a call that can overlap has none.
#[test]
fn a_call_that_cannot_overlap_names_its_reason() {
    assert_eq!(serial_reason(4, 4, true, true), None);
    assert_eq!(serial_reason(2, 8, true, true), None);
    assert_eq!(
        serial_reason(5, 4, true, true),
        Some(SerialReason::TooFewSeats)
    );
    assert_eq!(
        serial_reason(4, 4, false, true),
        Some(SerialReason::UnequalBindings)
    );
    assert_eq!(
        serial_reason(4, 4, true, false),
        Some(SerialReason::ReplayOff)
    );
}

/// **The counters add up per reason, calls and requests**, and the three reasons have three names.
#[test]
fn the_serial_counters_count_calls_and_requests_per_reason() {
    let before = serial_fallbacks();
    note_serial(SerialReason::UnequalBindings, 3);
    note_serial(SerialReason::ReplayOff, 2);
    note_serial(SerialReason::ReplayOff, 5);
    let after = serial_fallbacks();
    let names: Vec<&str> = after.iter().map(|row| row.0).collect();
    assert_eq!(
        names,
        ["unequal-bindings", "replay-off", "more-requests-than-seats"]
    );
    assert!(after[0].1 > before[0].1 && after[0].2 >= before[0].2 + 3);
    assert!(after[1].1 >= before[1].1 + 2 && after[1].2 >= before[1].2 + 7);
}

/// Whether every request of one call over `inputs.len()` seats equals the same request alone; with `shared` the seats are one memory.
fn together_equals_alone(model: &Loaded, inputs: &[Vec<u8>], shared: bool) -> bool {
    let solo = model.solo(inputs, false);
    let mut together = model.claim(inputs.len(), shared, false);
    let many = model.call(
        &mut together,
        inputs,
        &(0..inputs.len()).collect::<Vec<_>>(),
    );
    solo == many
}

/// **The check has teeth on the detectors too**: YOLOX-tiny and the PP-OCR detector over seats that share one scratch answer unlike
/// the frames alone, and over their own seats they answer alike.
#[test]
#[ignore = "opens the card"]
fn a_shared_scratch_is_caught_on_the_detectors() {
    let mut rng = Rng(0x0ddc_0ffe_e0dd_f00d);
    if let Some(model) = load("yolox/yolox_tiny.onnx", &[], false, 4) {
        let (_, elements) = model.input_tensor(0);
        let inputs: Vec<Vec<u8>> = (0..4).map(|_| frame(elements, &mut rng)).collect();
        assert!(together_equals_alone(&model, &inputs, false));
        assert!(!together_equals_alone(&model, &inputs, true), "YOLOX");
    } else {
        skipped!("the pinned YOLOX model is not cached");
    }
    if let Some(model) = load(DET, DET_BINDINGS, false, 4) {
        let (_, elements) = model.input_tensor(0);
        let inputs: Vec<Vec<u8>> = (0..4).map(|_| frame(elements, &mut rng)).collect();
        assert!(together_equals_alone(&model, &inputs, false));
        assert!(
            !together_equals_alone(&model, &inputs, true),
            "PP-OCR detector"
        );
    } else {
        skipped!("the pinned detector model is not cached");
    }
}

/// **A detector fed an image's bytes answers the bits it answers fed the host's normalised tensor** (ADR-0045 amendment of 2026-11-30, the byte
/// input): PP-OCR detection as its file has it, fed `((b / 255) - mean[c]) / std[c]` computed by the profile's stage, and the same file edited by
/// `with_byte_input`, fed `b` as three planes. The planner folds the four added nodes into a table the host computes and one dispatch looks every
/// byte up, so every output is equal bit for bit: three images that answer differently, alone, and two of them in one call on two seats; in the
/// `f32` kernels and on the matrix unit. The byte graph's port is carried as bytes and its plan holds one lookup.
///
/// **Mutation.** Read channel 0's table for every channel (the kernel's channel index dropped), stage the bytes where the float port lives, or
/// give the lookup a plane of another size: an output differs.
#[test]
#[ignore = "opens the card"]
fn a_port_of_bytes_answers_the_float_ports_bits_on_the_card() {
    use tenta_tensor_processors::byte_graph::with_byte_input;
    use tenta_tensor_processors::normalise::{ChannelOrder, NormaliseSpec, normalise};
    let Some(plain) = cached(DET) else {
        skipped!("the pinned detector model is not cached");
        return;
    };
    let spec = NormaliseSpec {
        divisor: 255.0,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        order: ChannelOrder::Rgb,
    };
    let edited = with_byte_input(&plain, &spec).expect("the detector takes a byte input");
    let card = open_card();
    let float_model = load_file(&card, &plain, DET_BINDINGS, 2);
    let byte_model = load_file(&card, &edited, DET_BINDINGS, 2);
    assert!(float_model.plan.bytes.is_empty());
    assert_eq!(byte_model.plan.bytes.len(), 1, "one port of bytes, folded");
    assert_eq!(byte_model.input_tensor(0).0.dtype, BYTE_PORT_DTYPE);
    assert_eq!(float_model.input_tensor(0).0.dtype, 66);
    let side = 960_usize;
    let mut rng = Rng(0x00b1_7e50_fa11_1a6e);
    // interleaved canvases, as the stage reads them
    let canvases: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            (0..side * side * 3)
                .map(|_| ((rng.unit() + 0.5) * 256.0) as u8)
                .collect()
        })
        .collect();
    let floats: Vec<Vec<u8>> = canvases
        .iter()
        .map(|canvas| normalise(canvas, ChannelOrder::Rgb, side, side, &spec).expect("a canvas"))
        .collect();
    // three planes of the canvas's bytes, in the canvas's own channel order
    let planes: Vec<Vec<u8>> = canvases
        .iter()
        .map(|canvas| {
            (0..3)
                .flat_map(|c| canvas.iter().skip(c).step_by(3).copied())
                .collect()
        })
        .collect();
    for half in [false, true] {
        let want = float_model.solo(&floats, half);
        assert!(
            want[0] != want[1] && want[1] != want[2],
            "the images answer differently"
        );
        let got = byte_model.solo(&planes, half);
        for k in 0..want.len() {
            assert!(
                got[k] == want[k],
                "half {half}: image {k} differs between the bytes and the float tensor"
            );
        }
        let mut together = byte_model.claim(2, false, half);
        let pair = byte_model.call(&mut together, &planes, &[2, 0]);
        assert!(
            pair[0] == want[2] && pair[1] == want[0],
            "half {half}: two requests of one call differ from the float tensor's answers"
        );
    }
}

/// **A linear Resize runs through the executor and answers the definition** (profile version 8; ADR-0045 amendment of 2026-12-01): a
/// written graph whose input `[2, 3, 5, 7]` is resized linearly by 2 and 3 on its plane (the first output) and, beside it, by the
/// nearest rule, the two summed by one Add (the second output). Two requests alone and both in one call on two seats answer the CPU
/// oracle (`resize_linear_f32`, `resize_nearest`, the sum in binary32) in every bit of every number, a NaN a NaN; the values carry NaN,
/// both infinities, both zeros and subnormals. The linear Resize is its own dispatch (`Which::ResizeLinear`).
///
/// **Mutation.** Exchange the two scales, or dispatch the linear node as the nearest gather: an output differs.
#[test]
#[ignore = "opens the card"]
fn a_linear_resize_runs_through_the_executor_and_answers_the_definition() {
    use tenta_backend_cpu::graph_kernels as cpu;
    use tenta_schedule::graph::{Dim, GraphNode};
    let card = open_card();
    let (input, result) = ([2_u64, 3, 5, 7], [2_u64, 3, 10, 21]);
    let scales: Vec<u32> = [1.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|s| s.to_bits())
        .collect();
    let resize = |linear: bool, result: u32| GraphNode {
        op: GraphOp::Resize {
            scales: scales.clone(),
            linear,
        },
        dtype: 66,
        operands: vec![0],
        result,
    };
    let program = GraphProgram {
        input_count: 1,
        weight_count: 0,
        dtypes: vec![66; 4],
        dims: [
            input.to_vec(),
            result.to_vec(),
            result.to_vec(),
            result.to_vec(),
        ]
        .iter()
        .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
        .collect(),
        expressions: Vec::new(),
        nodes: vec![
            resize(true, 1),
            resize(false, 2),
            GraphNode {
                op: GraphOp::Add,
                dtype: 66,
                operands: vec![1, 2],
                result: 3,
            },
        ],
        outputs: vec![1, 3],
        input_symbols: vec![vec![0; 4]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let plan = Arc::new(
        plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            card_target(&card).expect("a known card"),
            kernels::Stored::F32,
        )
        .expect("a plan"),
    );
    let model = Loaded {
        card: Arc::clone(&card),
        program: Arc::new(program),
        plan,
        weights: card.alloc(16).expect("weights"),
        seats: 2,
    };
    // SplitMix64 values over several binades with NaN (two payloads), infinities, signed zeros and subnormals planted
    let values = |seed: u64| -> Vec<f32> {
        let mut state = seed;
        (0..input.iter().product::<u64>())
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                match z % 29 {
                    0 => f32::NAN,
                    1 => f32::from_bits(0x7fc0_1234),
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    4 => -0.0,
                    5 => f32::from_bits(1 + (z >> 8) as u32 % 0x007f_ffff),
                    _ => {
                        ((z >> 40) as f32 / 8_388_608.0 - 1.0)
                            * 2_f32.powi((z >> 20) as i32 % 9 - 4)
                    }
                }
            })
            .collect()
    };
    let bytes_of = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let floats_of = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let (xd, od) = (
        cpu::Dims::of(&input).expect("dims"),
        cpu::Dims::of(&result).expect("dims"),
    );
    let count = result.iter().product::<u64>() as usize * 4;
    let oracle = |x: &[f32]| -> [Vec<f32>; 2] {
        let mut linear = vec![0_u8; count];
        assert!(cpu::resize_linear_f32(
            &bytes_of(x),
            xd,
            &scales,
            &mut linear,
            od
        ));
        let mut nearest = vec![0_u8; count];
        cpu::resize_nearest(&bytes_of(x), xd, &scales, 4, &mut nearest, od);
        let linear = floats_of(&linear);
        let sum = linear
            .iter()
            .zip(floats_of(&nearest))
            .map(|(a, b)| a + b)
            .collect();
        [linear, sum]
    };
    let same = |got: &[u8], want: &[f32]| {
        floats_of(got)
            .iter()
            .zip(want)
            .all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()))
    };
    let xs = [values(0x0071_a7e5), values(0x0071_a7e6)];
    let inputs: Vec<Vec<Vec<u8>>> = xs.iter().map(|x| vec![bytes_of(x)]).collect();
    let mut claim = model.claim(1, false, false);
    let alone: Vec<Vec<Vec<u8>>> = (0..2)
        .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
        .collect();
    let kernels: Vec<Which> = claim
        .run
        .as_ref()
        .and_then(|run| run.prepared.as_ref())
        .expect("prepared")
        .launches
        .iter()
        .map(|launch| launch.kernel)
        .collect();
    assert!(
        kernels
            .iter()
            .any(|kernel| matches!(kernel, Which::ResizeLinear)),
        "{kernels:?}"
    );
    let mut pair = model.claim(2, false, false);
    let together = model.call_ports(&mut pair, &inputs, &[1, 0]);
    for (k, x) in xs.iter().enumerate() {
        let want = oracle(x);
        let nans = want[0].iter().filter(|v| v.is_nan()).count();
        assert!(nans > 0 && nans < want[0].len(), "request {k}: {nans} NaN");
        for port in 0..2 {
            assert!(
                same(&alone[k][port], &want[port]),
                "request {k}, output {port}: not the oracle's"
            );
            assert!(
                together[1 - k][port] == alone[k][port],
                "request {k}, output {port}: in one call of two, not the bytes alone"
            );
        }
    }
}

/// **A batch normalization and the Relu after it run as one chain and answer the CPU oracle**: a written graph of five inputs, `x` `[2, 4, 5,
/// 6]` and its per-channel `scale`, `bias`, `mean` and `var` `[4]`, normalized and then clamped by a Relu, runs one `Which::Chain` dispatch
/// (the five steps of `chain_form`'s BatchNormalization arm and the Relu) and no `Which::BatchNorm`. Two requests alone and both in one call on
/// two seats answer `batchnorm_f32` then `relu_f32` in every bit of every number, a NaN a NaN; the values carry NaN, infinities, signed zeros
/// and subnormals, and the variances a negative one and one of exactly `-epsilon`.
///
/// **Mutation.** The quotient's operands exchanged, or `mean` read where `var` is: an output differs.
#[test]
#[ignore = "opens the card"]
fn a_batch_normalization_runs_as_a_chain_and_answers_the_oracle() {
    use tenta_backend_cpu::graph_kernels as cpu;
    use tenta_schedule::graph::{Dim, GraphNode};
    let card = open_card();
    let x_dims = [2_u64, 4, 5, 6];
    let epsilon = 1e-3_f32;
    let program = GraphProgram {
        input_count: 5,
        weight_count: 0,
        dtypes: vec![66; 7],
        dims: [
            x_dims.to_vec(),
            vec![4],
            vec![4],
            vec![4],
            vec![4],
            x_dims.to_vec(),
            x_dims.to_vec(),
        ]
        .iter()
        .map(|extents| extents.iter().map(|extent| Dim::Static(*extent)).collect())
        .collect(),
        expressions: Vec::new(),
        nodes: vec![
            GraphNode {
                op: GraphOp::BatchNormalization {
                    epsilon: epsilon.to_bits(),
                },
                dtype: 66,
                operands: vec![0, 1, 2, 3, 4],
                result: 5,
            },
            GraphNode {
                op: GraphOp::Relu,
                dtype: 66,
                operands: vec![5],
                result: 6,
            },
        ],
        outputs: vec![6],
        input_symbols: vec![vec![0; 4], vec![0], vec![0], vec![0], vec![0]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let plan = Arc::new(
        plan_of(
            &program,
            &[],
            Vec::new(),
            Rules::ALL,
            card_target(&card).expect("a known card"),
            kernels::Stored::F32,
        )
        .expect("a plan"),
    );
    let model = Loaded {
        card: Arc::clone(&card),
        program: Arc::new(program),
        plan,
        weights: card.alloc(16).expect("weights"),
        seats: 2,
    };
    let values = |seed: u64, count: u64| -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                match z % 29 {
                    0 => f32::NAN,
                    1 => f32::from_bits(0x7fc0_1234),
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    4 => -0.0,
                    5 => f32::from_bits(1 + (z >> 8) as u32 % 0x007f_ffff),
                    _ => {
                        ((z >> 40) as f32 / 8_388_608.0 - 1.0)
                            * 2_f32.powi((z >> 20) as i32 % 9 - 4)
                    }
                }
            })
            .collect()
    };
    let bytes_of = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let floats_of = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let count = x_dims.iter().product::<u64>();
    let requests: Vec<[Vec<f32>; 5]> = (0..2_u64)
        .map(|k| {
            [
                values(0x00b4_0000 + k, count),
                vec![1.5, -0.25, 3.0, 0.75],
                vec![0.125, -2.0, 0.0, 1.0],
                vec![0.5, -0.75, 1.25, -3.0],
                vec![0.5 + k as f32, -epsilon, 2.0, -3.0],
            ]
        })
        .collect();
    let oracle = |r: &[Vec<f32>; 5]| -> Vec<f32> {
        let mut normal = vec![0_u8; count as usize * 4];
        cpu::batchnorm_f32(
            &bytes_of(&r[0]),
            cpu::Dims::of(&x_dims).expect("dims"),
            &bytes_of(&r[1]),
            &bytes_of(&r[2]),
            &bytes_of(&r[3]),
            &bytes_of(&r[4]),
            epsilon,
            &mut normal,
        );
        let mut out = vec![0_u8; count as usize * 4];
        cpu::relu_f32(&normal, &mut out, count as usize);
        floats_of(&out)
    };
    let same = |got: &[u8], want: &[f32]| {
        let got = floats_of(got);
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()))
    };
    let inputs: Vec<Vec<Vec<u8>>> = requests
        .iter()
        .map(|r| r.iter().map(|port| bytes_of(port)).collect())
        .collect();
    let mut claim = model.claim(1, false, false);
    let alone: Vec<Vec<Vec<u8>>> = (0..2)
        .map(|k| model.call_ports(&mut claim, &inputs, &[k]).remove(0))
        .collect();
    let kernels: Vec<Which> = claim
        .run
        .as_ref()
        .and_then(|run| run.prepared.as_ref())
        .expect("prepared")
        .launches
        .iter()
        .map(|launch| launch.kernel)
        .collect();
    assert!(
        kernels.iter().any(|kernel| matches!(kernel, Which::Chain))
            && !kernels
                .iter()
                .any(|kernel| matches!(kernel, Which::BatchNorm)),
        "{kernels:?}"
    );
    let mut pair = model.claim(2, false, false);
    let together = model.call_ports(&mut pair, &inputs, &[1, 0]);
    for (k, r) in requests.iter().enumerate() {
        let want = oracle(r);
        let nans = want.iter().filter(|v| v.is_nan()).count();
        assert!(nans > 0 && nans < want.len(), "request {k}: {nans} NaN");
        assert!(same(&alone[k][0], &want), "request {k}: not the oracle's");
        assert!(
            together[1 - k][0] == alone[k][0],
            "request {k}: in one call of two, not the bytes alone"
        );
    }
}

/// The two roads of a layer norm over the channels of `[N, C, W]` on the card, at one stored width for every activation (`f32`, or
/// binary16 under `half`): the two swaps and the rows norm a load without `fold_channel_norms` runs, and the columns kernel of each count a
/// block ([`kernels::LAYERNORM_COLUMNS_COLS`]) the folded load runs. Pseudo-random input, scale around one and bias around zero, `f32`.
struct ColumnRoads {
    stream: crate::driver::Stream,
    swap: Function,
    rows_norm: Function,
    columns: Vec<(u32, Function)>,
    dims: [u64; 3],
    buffers: [DeviceBuffer; 7],
    bytes: usize,
}

impl ColumnRoads {
    const EPSILON: f32 = 1e-6;

    fn new(card: &Arc<Card>, dims: [u64; 3], half: bool, rng: &mut Rng) -> Self {
        let target = card_target(card).expect("a known card");
        let widths: &[kernels::Stored] = if half {
            &[kernels::Stored::F16, kernels::Stored::F16]
        } else {
            &[]
        };
        let function = |kernel: crate::emitter::PtxKernel| {
            card.load_ptx(kernel.image.text())
                .expect("a module")
                .function(&kernel.descriptor.name)
                .expect("a function")
        };
        let [n, c, w] = dims;
        let elements = (n * c * w) as usize;
        let input: Vec<u8> = if half {
            // finite binary16 values of either sign, magnitudes about 2^-5 to 2^5
            (0..elements)
                .flat_map(|_| {
                    let bits = ((rng.unit() + 0.5) * 1_048_576.0) as u32;
                    let value = ((bits & 1) << 15)
                        | ((10 + (bits >> 1) % 11) << 10)
                        | ((bits >> 5) & 0x3ff);
                    (value as u16).to_le_bytes()
                })
                .collect()
        } else {
            (0..elements)
                .flat_map(|_| (rng.unit() * 4.0).to_le_bytes())
                .collect()
        };
        let upload = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len()).expect("a buffer");
            buffer.write(bytes).expect("written");
            buffer
        };
        let floats =
            |values: Vec<f32>| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let bytes = elements * if half { 2 } else { 4 };
        let x = upload(&input);
        let scale = upload(&floats((0..c).map(|_| 1.0 + rng.unit()).collect()));
        let bias = upload(&floats((0..c).map(|_| rng.unit()).collect()));
        let scratch = || card.alloc(bytes).expect("a buffer");
        Self {
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .expect("a stream"),
            swap: function(kernels::transpose_swap_f32(target, widths).unwrap()),
            rows_norm: function(kernels::layernorm_rows_f32(target, widths).unwrap()),
            columns: kernels::LAYERNORM_COLUMNS_COLS
                .iter()
                .map(|cols| {
                    (
                        *cols,
                        function(kernels::layernorm_columns_f32(target, *cols, widths).unwrap()),
                    )
                })
                .collect(),
            dims,
            buffers: [x, scale, bias, scratch(), scratch(), scratch(), scratch()],
            bytes,
        }
    }

    /// The swap of `[N, a, b]` in `from` to `[N, b, a]` in `to`.
    fn swap(&self, from: usize, to: usize, a: u64, b: u64) {
        use crate::driver::Arg;
        let word = |v: u64| u32::try_from(v).unwrap();
        let config =
            kernels::launch_config(kernels::transpose_swap_threads(self.dims[0], a, b)).unwrap();
        self.swap
            .launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(&self.buffers[from]),
                    Arg::Ptr(&self.buffers[to]),
                    Arg::U32(word(a)),
                    Arg::U32(word(b)),
                    Arg::U32(word(b.div_ceil(32))),
                    Arg::U32(word(a.div_ceil(32))),
                ],
                Some(&self.stream),
            )
            .expect("a swap");
    }

    /// The unfolded road into buffer 5: the first swap, the rows norm, the swap back.
    fn rows(&self) {
        use crate::driver::Arg;
        let [n, c, w] = self.dims;
        let word = |v: u64| u32::try_from(v).unwrap();
        self.swap(0, 3, c, w);
        self.rows_norm
            .launch(
                [word(n * w), 1, 1],
                [kernels::GRAPH_KERNEL_BLOCK, 1, 1],
                word(kernels::layernorm_rows_shared_bytes(c)),
                &[
                    Arg::Ptr(&self.buffers[3]),
                    Arg::Ptr(&self.buffers[1]),
                    Arg::Ptr(&self.buffers[2]),
                    Arg::Ptr(&self.buffers[4]),
                    Arg::U32(word(c)),
                    Arg::U32(word(n * w)),
                    Arg::U32(Self::EPSILON.to_bits()),
                    Arg::U32(1),
                ],
                Some(&self.stream),
            )
            .expect("the rows norm");
        self.swap(4, 5, w, c);
    }

    /// The folded road into buffer 6: the columns kernel of `cols` columns a block.
    fn columns(&self, cols: u32) {
        use crate::driver::Arg;
        let [n, c, w] = self.dims;
        let word = |v: u64| u32::try_from(v).unwrap();
        let kernel = &self
            .columns
            .iter()
            .find(|(built, _)| *built == cols)
            .expect("a built count")
            .1;
        let blocks_w = w.div_ceil(u64::from(cols));
        kernel
            .launch(
                [word(n * blocks_w), 1, 1],
                [kernels::GRAPH_KERNEL_BLOCK, 1, 1],
                word(kernels::layernorm_columns_shared_bytes(c, cols)),
                &[
                    Arg::Ptr(&self.buffers[0]),
                    Arg::Ptr(&self.buffers[1]),
                    Arg::Ptr(&self.buffers[2]),
                    Arg::Ptr(&self.buffers[6]),
                    Arg::U32(word(c)),
                    Arg::U32(word(w)),
                    Arg::U32(word(blocks_w)),
                    Arg::U32(Self::EPSILON.to_bits()),
                    Arg::U32(1),
                ],
                Some(&self.stream),
            )
            .expect("the columns norm");
    }

    /// Buffer `at` filled with `0xFF` bytes once the stream is done (a NaN in `f32` and in binary16): a store a road skips answers no
    /// earlier road's bytes.
    fn poison(&self, at: usize) {
        self.stream.synchronize().unwrap();
        self.buffers[at].write(&vec![0xFF_u8; self.bytes]).unwrap();
    }

    /// Buffer `at`'s bytes once the stream is done.
    fn read(&self, at: usize) -> Vec<u8> {
        self.stream.synchronize().unwrap();
        let mut bytes = vec![0_u8; self.bytes];
        self.buffers[at].read(&mut bytes).unwrap();
        bytes
    }
}

/// **The columns layer norm answers the bytes of the two swaps and the rows norm on both sides of its gate** (`fold_channel_norms`,
/// `kernels::LAYERNORM_COLUMNS_MIN_W`; permanent: the shape decides whether a load folds, so both forms must stay one set of bits):
/// `[N, C, W]` at `C` 512, 255 and 37 (a remainder past the fourth channel), `W` 96 (below the gate), 160 (at it), 161, 256 and 300 (a
/// short last tile at every count past one), `N` 1 and 2, every activation `f32` and every one binary16. The columns kernel of every count
/// a block, the table's among them (`kernels::layernorm_columns_cols`), writes into a buffer of `0xFF` bytes the bytes the swaps and the
/// rows norm wrote.
///
/// **Mutation.** Sum a column in another order, divide by another count, read the scale by the column, round a binary16 store another
/// way, skip the last tile's stores or the remainder's channels: a count's bytes differ.
#[test]
#[ignore = "opens the card"]
fn the_columns_layernorm_answers_the_swaps_and_the_rows_norms_bytes() {
    let card = open_card();
    let mut rng = Rng(0x7135_c01a_0b5e_0002);
    for c in [512_u64, 255, 37] {
        for w in [96_u64, kernels::LAYERNORM_COLUMNS_MIN_W, 161, 256, 300] {
            for n in [1_u64, 2] {
                for half in [false, true] {
                    let roads = ColumnRoads::new(&card, [n, c, w], half, &mut rng);
                    roads.poison(5);
                    roads.rows();
                    let want = roads.read(5);
                    assert!(want.iter().any(|byte| *byte != 0xFF));
                    for cols in kernels::LAYERNORM_COLUMNS_COLS {
                        roads.poison(6);
                        roads.columns(cols);
                        assert!(
                            roads.read(6) == want,
                            "N {n} C {c} W {w} half {half}: {cols} columns a block answer other bytes"
                        );
                    }
                    assert!(
                        kernels::LAYERNORM_COLUMNS_COLS
                            .contains(&kernels::layernorm_columns_cols(c, w))
                    );
                }
            }
        }
    }
}

/// **The columns layer norm against the two swaps and the rows norm, timed on the card** (diagnostic, never a gate; the source of
/// `kernels::layernorm_columns_cols` and `kernels::LAYERNORM_COLUMNS_MIN_W`): `[N, 512, W]` for W 96, 160 and 256 and N 1 and 2, `f32`,
/// each road captured as one graph of 64 repetitions and replayed 20 times between two events; the time a call is the replays' over their
/// calls (a road's launches with their gaps inside the graph). The bytes are
/// [`the_columns_layernorm_answers_the_swaps_and_the_rows_norms_bytes`]'s.
#[test]
#[ignore = "opens the card"]
fn the_columns_layernorm_times_against_the_swaps_and_the_rows_norm() {
    let card = open_card();
    let mut rng = Rng(0x7135_c01a_0b5e_0001);
    for w in [96_u64, 160, 256] {
        for n in [1_u64, 2] {
            let roads = ColumnRoads::new(&card, [n, 512, w], false, &mut rng);
            // a road's microseconds a call: 64 calls captured once, the graph replayed 20 times
            let timed = |road: &dyn Fn()| -> f64 {
                road();
                roads.stream.synchronize().unwrap();
                let capture = roads.stream.begin_capture().unwrap().expect("a capture");
                for _ in 0..64 {
                    road();
                }
                let graph = capture.end().unwrap().instantiate().unwrap();
                graph.launch(&roads.stream).unwrap();
                roads.stream.synchronize().unwrap();
                let (start, end) = (card.create_event().unwrap(), card.create_event().unwrap());
                start.record(Some(&roads.stream)).unwrap();
                for _ in 0..20 {
                    graph.launch(&roads.stream).unwrap();
                }
                end.record(Some(&roads.stream)).unwrap();
                end.synchronize().unwrap();
                f64::from(end.elapsed_ms_since(&start).unwrap()) * 1000.0 / (20.0 * 64.0)
            };
            let (rows_us, first_us, second_us) = (
                timed(&|| roads.rows()),
                timed(&|| roads.swap(0, 3, 512, w)),
                timed(&|| roads.swap(4, 5, w, 512)),
            );
            let mut line = format!(
                "N {n} C 512 W {w}: swaps and rows norm {rows_us:.2} us (swaps {first_us:.2} and {second_us:.2})"
            );
            for cols in kernels::LAYERNORM_COLUMNS_COLS {
                let us = timed(&|| roads.columns(cols));
                line.push_str(&format!(", {cols} cols {us:.2} us"));
            }
            eprintln!(
                "{line} (the table names {}, the gate {})",
                kernels::layernorm_columns_cols(512, w),
                if w >= kernels::LAYERNORM_COLUMNS_MIN_W {
                    "takes it"
                } else {
                    "refuses it"
                }
            );
        }
    }
}
