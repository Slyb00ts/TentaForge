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
    let home = std::env::var("HOME").ok()?;
    std::fs::read(format!("{home}/.cache/tentaforge/models/{path}")).ok()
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
        tenta_serving::graph::graph_file(file, tenta_serving::graph::NVIDIA_REALIZATION_ID)
            .ok()?
            .0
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
    load_file_planned(card, file, bindings, seats, true)
}

/// [`load_file`], with every copy a dispatch where `placing` is off (the control of the placed copies).
fn load_file_planned(
    card: &Arc<Card>,
    file: &[u8],
    bindings: &[(&str, u64)],
    seats: usize,
    placing: bool,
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
    let plan = Arc::new(plan_of(&program, &fold.ports, offsets.clone(), placing).expect("a plan"));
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
    /// A claim of `seats` seats; with `shared` every seat is an alias of the first one's memory (a deliberately shared scratch); with `half` the
    /// Convs run on the matrix unit over operand pairs.
    fn claim(&self, seats: usize, shared: bool, half: bool) -> NvidiaGraphClaim {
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
            conv_half: half,
            run: Some(Run {
                kernels: Kernels::build(&self.card, Target::Sm86, half).expect("kernels"),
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
        let (tensor, _) = self.input_tensor(0);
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
                inputs: vec![(tensor, inputs[*k].as_slice())],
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

    /// Every request alone, one at a time on a claim of one seat.
    fn solo(&self, inputs: &[Vec<u8>], half: bool) -> Vec<Vec<Vec<u8>>> {
        let mut claim = self.claim(1, false, half);
        (0..inputs.len())
            .map(|k| self.call(&mut claim, inputs, &[k]).remove(0))
            .collect()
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
        .filter(|launch| matches!(launch.kernel, Which::ConvMma) && launch.reads.len() > 3)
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

/// **On the real detector the list with its Conv tails is planned by the shared planner inside the seat, and the load runs that plan**: the
/// dispatches the load prepares, the Conv tails found in them and the plan of the list stated with them; no dispatch of the planned list writes a
/// byte it reads, every arena place lies below the seat's inputs, and the plan is the same when it is asked again.
///
/// **Mutation.** State a fused Conv without its tail's reads or with its own result, or run the launches at the load's places: a dispatch writes
/// what it reads, or the launches the load runs are not the planned ones.
#[test]
#[ignore = "opens the card"]
fn the_detectors_list_with_its_tails_is_the_planners_plan() {
    let Some(model) = load(DET, DET_BINDINGS, false, 2) else {
        skipped!("the pinned detector model is not cached");
        return;
    };
    let symbols = Symbols::new();
    let target = Target::Sm86;
    let room = model.plan.input_at;
    let prepared = || {
        let launches =
            prepare(&model.card, &model.program, &model.plan, &symbols, true).expect("launches");
        fuse_chains(&model.card, target, launches, room).expect("chains")
    };
    let launches = prepared();
    let tails = conv_tails(&launches, room);
    assert!(tails.len() >= 10, "{} Conv tails", tails.len());
    let stated = stated_list(&launches, &tails);
    let (elided, arena) =
        plan_list(&model.program, &model.plan, &stated, true, room).expect("the planner's plan");
    assert_eq!(
        plan_list(&model.program, &model.plan, &stated, true, room),
        Some((elided.clone(), arena.clone())),
        "the plan is a function of the list"
    );
    let fused = fuse_conv_tails(&model.card, target, launches, tails).expect("the tails");
    assert_eq!(fused.len(), stated.len());
    let planned = placed_launches(&model.plan, fused, &elided, &arena).expect("the launches");
    for launch in &planned {
        for place in launch.reads.iter().chain([&launch.write]) {
            if let Place::Seat(o) = place.0
                && launch.named.write.is_some()
                && o < room
            {
                assert!(o + place.1 <= room);
            }
        }
        assert!(
            !launch
                .reads
                .iter()
                .any(|read| overlaps(*read, launch.write)),
            "a dispatch writes what it reads"
        );
    }
    let accesses = |launches: &[Launch]| -> Vec<Accesses> {
        launches
            .iter()
            .map(|launch| (launch.reads.clone(), launch.write))
            .collect()
    };
    let mut claim = model.claim(2, false, true);
    let mut rng = Rng(7);
    let (_, elements) = model.input_tensor(0);
    let inputs = vec![frame(elements, &mut rng)];
    model.call(&mut claim, &inputs, &[0]);
    let run = claim
        .run
        .as_ref()
        .and_then(|run| run.prepared.as_ref())
        .expect("prepared");
    assert_eq!(accesses(&run.launches), accesses(&planned));
}

/// The bytes a launch reads and the bytes it writes.
type Accesses = (Vec<(Place, u64)>, (Place, u64));

/// A detector of the placed copies' card test: its file under the test models, its bindings, and the dispatches a request is with every copy a
/// dispatch and with the copies placed, the same in the `f32` kernels and on the matrix unit.
type CopiedModel = (&'static str, &'static [(&'static str, u64)], usize, usize);

/// **The placed copies answer the copy dispatches' bytes** (the ADR-0045 amendment of 2026-11-30, placed copies, on this backend): each real
/// detector and the recognizer loaded with every Slice and Concat operand a copy dispatch and with the copies the shared planner places; three
/// different frames alone and two of them in one call on two seats answer every output port byte for byte, in the `f32` kernels and on the
/// matrix unit, and the placed load runs the dispatches this test names.
///
/// **Mutation.** Run a launch the plan elided, drop one it kept, place a read by another value's place, or keep the load's places under the
/// placed list: an output differs or the count does.
#[test]
#[ignore = "opens the card"]
fn the_placed_copies_answer_the_copy_dispatches_bytes() {
    let models: [CopiedModel; 6] = [
        ("onnx/yolox-tiny/yolox_tiny.onnx", &[], 151, 115),
        ("onnx/yolov8n-pose/model.onnx", &[], 176, 110),
        ("onnx/yolov11n-face/model.onnx", &[], 264, 191),
        ("onnx/yunet/face_detection_yunet_2023mar.onnx", &[], 85, 85),
        ("onnx/ppocrv5/ppocrv5_det.onnx", DET_BINDINGS, 157, 153),
        ("onnx/ppocrv5/ppocrv5_rec.onnx", REC_BINDINGS, 175, 167),
    ];
    let card = open_card();
    let mut rng = Rng(0x00c0_91e5_a2e0_b17e);
    let mut counted = Vec::new();
    for (path, bindings, copied_count, placed_count) in models {
        let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
            skipped!("a detector of the placed copies' test is not under the test models");
            continue;
        };
        let copied = load_file_planned(&card, &file, bindings, 2, false);
        let placed = load_file_planned(&card, &file, bindings, 2, true);
        let (_, elements) = copied.input_tensor(0);
        let inputs: Vec<Vec<u8>> = (0..3).map(|_| frame(elements, &mut rng)).collect();
        for half in [false, true] {
            let want = copied.solo(&inputs, half);
            assert!(want[0] != want[1], "{path}: the frames answer differently");
            assert!(
                placed.solo(&inputs, half) == want,
                "{path}, half {half}: the placed copies answer other bytes"
            );
            let count = |model: &Loaded| {
                let mut claim = model.claim(2, false, half);
                let pair = model.call(&mut claim, &inputs, &[2, 0]);
                assert!(
                    pair[0] == want[2] && pair[1] == want[0],
                    "{path}, half {half}: two requests of one call differ"
                );
                claim
                    .run
                    .as_ref()
                    .and_then(|run| run.prepared.as_ref())
                    .expect("prepared")
                    .launches
                    .len()
            };
            let (copies, places) = (count(&copied), count(&placed));
            eprintln!("{path} half {half}: {copies} dispatches with every copy, {places} placed");
            counted.push((path, (copies, places), (copied_count, placed_count)));
        }
    }
    for (path, counted, named) in counted {
        assert_eq!(counted, named, "{path}");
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
