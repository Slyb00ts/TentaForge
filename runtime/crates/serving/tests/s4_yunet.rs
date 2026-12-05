// =============================================================================
// File: s4_yunet.rs
// Description: The S4a controls that need the graph (TF-P02-080, corpus.md §2): YuNet end to end on seeded frames (S4-C8) and the profile's port check on the loaded graph (S4-C14), in this process and in a worker; the photograph capture's gate restated with the S4 processors (S4-C9) and the processor against the Pillow preparation (S4-C10), both on the git-ignored raw captures.
// Example: cargo test -p tenta-serving --test s4_yunet
//          TF_S4_RAW=/path/to/evidence/TF-P02-080/raw cargo test -p tenta-serving --test s4_yunet -- --ignored c9 c10
// =============================================================================

//! The processors reach the graph through `GraphSession` and the plugin ABI, the one path S3
//! built; `ServingEntry` takes them over in S4c and S4d. The S4 chain's oracle is
//! `evidence/TF-P02-080/s4a-implementation-20261007/tools/s4a_chain_oracle.py`: the S4 oracle's
//! input pipeline, the S3 oracle's YuNet run and the S4 oracle's decode, composed, with nothing
//! shared with this code.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use tenta_backend_cpu::host;
use tenta_device::plugin::graph::GRAPH_DTYPE_F32;
use tenta_model_formats::onnx::{
    ModelBudget, OnnxBudget, OnnxGraphLimits, OnnxLimits, ProtoLimits, read_model,
};
use tenta_numerics::tenta_exp;
use tenta_serving::graph::{GraphSession, HostTensor, LoadedGraph};
use tenta_serving::graph_charges::GraphCharges;
use tenta_tensor_processors::{
    Detection, DetectionPayload, Frame, FrameFormat, GraphPort, PortElement, PortMismatch,
    TensorProcessorRefusal, YUNET, YUNET_PORTS, iou, yunet_score,
};

/// A host tier no load here reaches.
const AMPLE: u64 = 1 << 40;

// ---- fixtures ----------------------------------------------------------------------------------

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn read(path: PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn processor_fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tensor-processors/tests/fixtures/s4")
        .join(name);
    String::from_utf8(read(path)).expect("utf-8")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .collect()
}

fn yunet() -> Vec<u8> {
    let bytes = read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx"),
    );
    let account = Arc::new(tenta_serving::graph_charges::GraphCharges::new(1 << 40));
    assert_eq!(
        tenta_serving::graph::graph_file(bytes.clone(), "cpu", &account)
            .expect("read")
            .profile,
        Some(YUNET.name),
        "yunet-v1 serves this file's class"
    );
    bytes
}

/// The ONNX output names, in port order, as the file declares them.
fn output_names(bytes: &[u8]) -> Vec<String> {
    let mut budget = ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).expect("a budget"),
        OnnxGraphLimits::default(),
    );
    let document = read_model(bytes, "model.onnx", &[], &mut budget).expect("the reader admits it");
    document
        .graph()
        .outputs()
        .iter()
        .map(|v| v.name().to_owned())
        .collect()
}

/// The seeded frame of the S4 oracle: byte `i` is the top byte of SplitMix64 draw `i`.
fn frame_bytes(seed: u64, count: usize) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 56) as u8
        })
        .collect()
}

/// The S3 oracle's output digest: per output, the rank and dims, then the bytes with every f32
/// NaN written `0x7FC00000`.
fn digest(outputs: &[HostTensor]) -> String {
    let mut hasher = Sha256::new();
    for tensor in outputs {
        hasher.update((tensor.dims.len() as u32).to_le_bytes());
        for d in &tensor.dims {
            hasher.update(d.to_le_bytes());
        }
        for w in tensor.bytes.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*w);
            hasher.update(if v.is_nan() {
                0x7FC0_0000_u32.to_le_bytes()
            } else {
                v.to_le_bytes()
            });
        }
    }
    hex(&hasher.finalize())
}

/// One answer line, as `finish()` of `s4_oracle.py` writes it.
fn line(d: &Detection) -> String {
    let mut parts = vec![format!("{:08x}", d.score.to_bits()), "box".to_owned()];
    parts.extend(d.bbox.iter().map(|v| format!("{:08x}", v.to_bits())));
    if let DetectionPayload::Keypoints(points) = &d.payload {
        parts.push("kp".to_owned());
        for p in points {
            parts.push(p.map_or("-".to_owned(), |p| {
                format!("{:08x},{:08x}", p.x.to_bits(), p.y.to_bits())
            }));
        }
    }
    parts.join(" ")
}

/// The graph's declared output ports as the profile reads them: ONNX names, the plugin's dtype
/// and the dims the load answered.
fn graph_ports<'a>(graph: &'a LoadedGraph, names: &'a [String]) -> Vec<GraphPort<'a>> {
    graph
        .outputs()
        .iter()
        .zip(names)
        .map(|(row, name)| GraphPort {
            name,
            element: if row.dtype == GRAPH_DTYPE_F32 {
                PortElement::F32
            } else {
                PortElement::Other
            },
            dims: &row.max[..row.rank as usize],
        })
        .collect()
}

// ---- hosting (the S3 controls' harness) --------------------------------------------------------

#[path = "common/graph_host.rs"]
mod graph_host;
use graph_host::{Hosted, RunHost, both_modes};

#[test]
#[ignore = "the typed worker half, launched by the graph controls"]
fn typed_worker_main() {
    graph_host::worker_main();
}

fn run(
    session: &mut GraphSession<'_>,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    graph: &LoadedGraph,
    tensor: Vec<u8>,
) -> Vec<HostTensor> {
    let input = HostTensor {
        dtype: GRAPH_DTYPE_F32,
        dims: vec![1, 3, 640, 640],
        bytes: tensor,
    };
    session.run_host(source, graph, 0, &[input]).expect("a run")
}

// ---- S4-C8 and S4-C14: YuNet end to end on seeded frames ---------------------------------------

#[test]
fn c8_c14_yunet_end_to_end_on_seeded_frames_equals_the_chain_oracle_in_both_modes() {
    let chain = processor_fixture("s4a-chain-goldens.txt");
    let goldens = processor_fixture("s4-goldens.txt");
    let frames: Vec<&str> = chain.lines().filter(|l| l.starts_with("chain ")).collect();
    assert_eq!(frames.len(), 6);
    let bytes = yunet();
    let names = output_names(&bytes);
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(charges);
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        // S4-C14: the profile against the loaded graph's ports, before any run.
        let ports = graph_ports(&graph, &names);
        assert_eq!(YUNET.check_ports(&ports), Ok(()), "{mode}");
        let mut renamed = ports.clone();
        renamed[6].name = "bbox_eight";
        let mut retyped = ports.clone();
        retyped[2].element = PortElement::Other;
        let shape = [1_u64, 6400, 5];
        let mut reshaped = ports.clone();
        reshaped[9].dims = &shape;
        for (changed, port, mismatch) in [
            (renamed, 6, PortMismatch::Name),
            (retyped, 2, PortMismatch::Element),
            (reshaped, 9, PortMismatch::Shape),
        ] {
            let (checked, peak, allocations) =
                graph_host::allocation_peak(|| YUNET.check_ports(&changed));
            assert_eq!(
                checked,
                Err(TensorProcessorRefusal::ProfilePorts { port, mismatch }),
                "{mode}"
            );
            assert_eq!((peak, allocations), (0, 0), "{mode}: profile port refusal");
        }
        let invalid = HostTensor {
            dtype: GRAPH_DTYPE_F32,
            dims: vec![1, 3, 640, 639],
            bytes: Vec::new(),
        };
        let (answer, peak, allocations) =
            graph_host::allocation_peak(|| session.run_host(&source, &graph, 0, &[invalid]));
        assert!(matches!(
            answer,
            Err(tenta_serving::graph::GraphSessionRefusal::Request(
                "input extent"
            ))
        ));
        assert_eq!((peak, allocations), (0, 0), "{mode}: tensor port refusal");
        for head in &frames {
            let f = fields(head);
            let words: Vec<&str> = head.split_whitespace().collect();
            let (k, size) = (words[2], words[3]);
            let (w, h) = size.split_once('x').expect("WxH");
            let (w, h): (u32, u32) = (w.parse().unwrap(), h.parse().unwrap());
            let seed: u64 = f["seed"].parse().unwrap();
            let data = frame_bytes(seed, (w * h * 3) as usize);
            let frame = Frame::new(FrameFormat::Rgb8, w, h, &data).expect("a frame");
            let prepared = YUNET.prepare(&frame).expect("prepared");
            assert_eq!(
                sha(&prepared.tensor),
                f["tensor_sha256"],
                "{mode} frame {k}"
            );
            let pipeline = goldens
                .lines()
                .find(|l| l.starts_with(&format!("pipeline yunet {k} ")))
                .expect("the pipeline line");
            assert_eq!(fields(pipeline)["tensor_sha256"], f["tensor_sha256"]);
            let outputs = run(&mut session, &source, &graph, prepared.tensor.clone());
            assert_eq!(digest(&outputs), f["outputs_sha256"], "{mode} frame {k}");
            let views: Vec<&[u8]> = outputs.iter().map(|t| t.bytes.as_slice()).collect();
            let decodes = chain
                .lines()
                .filter(|l| l.starts_with(&format!("chain-decode yunet {k} ")));
            for decode in decodes {
                let d = fields(decode);
                let score = f32::from_bits(u32::from_str_radix(d["score"], 16).unwrap());
                let thresholds = if score == YUNET.score_threshold {
                    YUNET.thresholds(None, None)
                } else {
                    YUNET.thresholds(Some(f64::from(score)), None)
                }
                .expect("thresholds");
                let answer = YUNET
                    .answer(&views, &prepared.geometry, thresholds)
                    .expect("an answer");
                let lines: Vec<String> = answer.detections.iter().map(line).collect();
                let expected = format!(
                    "chain-decode yunet {k} score={} candidates={} cut={} detections={} sha256={}",
                    d["score"],
                    answer.candidates,
                    answer.cut,
                    answer.detections.len(),
                    sha(lines.join("\n").as_bytes())
                );
                assert_eq!(decode, expected, "{mode}");
                let first: Vec<&str> = chain
                    .lines()
                    .skip_while(|l| *l != decode)
                    .skip(1)
                    .take_while(|l| l.starts_with("  "))
                    .map(str::trim_start)
                    .collect();
                assert_eq!(
                    first,
                    lines.iter().take(2).map(String::as_str).collect::<Vec<_>>()
                );
            }
        }
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- the raw captures (git-ignored, kept on the capturing machine) -----------------------------

fn raw() -> PathBuf {
    env::var_os("TF_S4_RAW").map_or_else(|| root().join("evidence/TF-P02-080/raw"), PathBuf::from)
}

fn photos() -> PathBuf {
    root().join("evidence/TF-P02-080/s4-onnx-processors-readiness-20261007/photos")
}

/// The photograph list, in manifest order: stem and role.
fn samples() -> Vec<(String, String)> {
    let tsv = String::from_utf8(read(photos().join("photos.tsv"))).expect("utf-8");
    tsv.lines()
        .skip(1)
        .map(|l| {
            let cells: Vec<&str> = l.split('\t').collect();
            (
                cells[2].trim_end_matches(".jpg").to_owned(),
                cells[0].to_owned(),
            )
        })
        .collect()
}

/// A committed table of capture-results.md: its rows keyed by sample, the cells unquoted.
fn committed_rows(columns: usize) -> BTreeMap<String, Vec<String>> {
    let text = String::from_utf8(read(photos().join("capture-results.md"))).expect("utf-8");
    text.lines()
        .filter(|l| l.starts_with("| p") || l.starts_with("| r"))
        .map(|l| {
            l.trim_matches('|')
                .split('|')
                .map(|c| c.trim().trim_matches('`').to_owned())
                .collect::<Vec<_>>()
        })
        .filter(|cells| cells.len() == columns)
        .map(|cells| (cells[0].clone(), cells[1..].to_vec()))
        .collect()
}

fn read_f32(path: PathBuf) -> Vec<f32> {
    read(path)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

/// One capture's outputs in port order, from the raw directory.
fn capture(stem: &str, which: &str) -> Vec<Vec<f32>> {
    YUNET_PORTS
        .iter()
        .map(|(name, _)| {
            read_f32(raw().join(format!(
                "s4-ort-capture-20261007/outputs/{stem}.{which}.{name}.f32"
            )))
        })
        .collect()
}

fn concatenated(outputs: &[Vec<f32>]) -> Vec<u8> {
    outputs
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

// ---- the task metric of ort-capture.md §4, decoded with the S4 processors ----------------------

/// One decoded cell: its score and its box and landmarks in network pixels, binary64.
#[derive(Clone, Copy)]
struct Cell {
    score: f64,
    bbox: [f64; 4],
    w: f64,
    h: f64,
    landmarks: [(f64, f64); 5],
}

type CellId = (u32, usize);

/// Every cell's score (`yunet_score`, the S4 binary32 score), keyed by stride and index.
fn scores(outs: &[Vec<f32>]) -> BTreeMap<CellId, f64> {
    let mut result = BTreeMap::new();
    for (s, stride) in [8_u32, 16, 32].into_iter().enumerate() {
        for (i, (&c, &o)) in outs[s].iter().zip(&outs[3 + s]).enumerate() {
            let score = yunet_score(c, o).expect("the captures hold no NaN");
            result.insert((stride, i), f64::from(score));
        }
    }
    result
}

/// The S4 decoder's box arithmetic (`tenta-exp`, binary64) for one cell.
fn cell(outs: &[Vec<f32>], (stride, i): CellId, score: f64) -> Cell {
    let s = [8, 16, 32]
        .iter()
        .position(|&v| v == stride)
        .expect("a stride");
    let n = 640 / stride as usize;
    let (gx, gy) = ((i % n) as f64, (i / n) as f64);
    let b: Vec<f64> = outs[6 + s][4 * i..4 * i + 4]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let k: Vec<f64> = outs[9 + s][10 * i..10 * i + 10]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let st = f64::from(stride);
    let (cx, cy) = ((gx + b[0]) * st, (gy + b[1]) * st);
    let (w, h) = (tenta_exp(b[2]) * st, tenta_exp(b[3]) * st);
    let mut landmarks = [(0.0, 0.0); 5];
    for (j, l) in landmarks.iter_mut().enumerate() {
        *l = ((gx + k[2 * j]) * st, (gy + k[2 * j + 1]) * st);
    }
    Cell {
        score,
        bbox: [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5],
        w,
        h,
        landmarks,
    }
}

/// The metric's own IoU (`task_metric.py`): the union from the widths and heights.
fn metric_iou(a: &Cell, b: &Cell) -> f64 {
    let iw = a.bbox[2].min(b.bbox[2]) - a.bbox[0].max(b.bbox[0]);
    let ih = a.bbox[3].min(b.bbox[3]) - a.bbox[1].max(b.bbox[1]);
    let inter = iw.max(0.0) * ih.max(0.0);
    let union = a.w * a.h + b.w * b.h - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The metric's NMS: kept cells in order, each cell's rank, and every decision with its IoU.
#[allow(clippy::type_complexity)]
fn metric_nms(
    cands: &BTreeMap<CellId, Cell>,
) -> (
    Vec<CellId>,
    BTreeMap<CellId, usize>,
    Vec<(CellId, CellId, f64)>,
) {
    let mut ordered: Vec<CellId> = cands.keys().copied().collect();
    ordered.sort_by(|a, b| cands[b].score.total_cmp(&cands[a].score).then(a.cmp(b)));
    let mut suppressed = BTreeSet::new();
    let (mut kept, mut decisions) = (Vec::new(), Vec::new());
    for (i, a) in ordered.iter().enumerate() {
        if suppressed.contains(a) {
            continue;
        }
        kept.push(*a);
        for b in &ordered[i + 1..] {
            if suppressed.contains(b) {
                continue;
            }
            let value = metric_iou(&cands[a], &cands[b]);
            decisions.push((*a, *b, value));
            if value >= 0.3 {
                suppressed.insert(*b);
            }
        }
    }
    let rank = ordered.iter().enumerate().map(|(r, c)| (*c, r)).collect();
    (kept, rank, decisions)
}

/// The outcome of one gated comparison.
struct Compared {
    result: (usize, usize),
    removed_strides: BTreeSet<u32>,
    failures: Vec<String>,
    lowest_iou: f64,
    largest_landmark: f64,
}

/// ort-capture.md §4, steps 1–4, for one pair of captures; `theirs` is the ORT side.
fn compare(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> Compared {
    let near = |v: f64| (0.499..=0.501).contains(&v);
    let (sa, sb) = (scores(ours), scores(theirs));
    let mut ca: BTreeMap<CellId, Cell> = sa
        .iter()
        .filter(|(_, v)| **v >= 0.5)
        .map(|(c, v)| (*c, cell(ours, *c, *v)))
        .collect();
    let mut cb: BTreeMap<CellId, Cell> = sb
        .iter()
        .filter(|(_, v)| **v >= 0.5)
        .map(|(c, v)| (*c, cell(theirs, *c, *v)))
        .collect();
    let near_cells: Vec<CellId> = sa
        .keys()
        .filter(|c| near(sa[c]) || near(sb[c]))
        .copied()
        .collect();
    let mut removed_strides: BTreeSet<u32> = near_cells
        .iter()
        .filter(|c| ca.contains_key(c) || cb.contains_key(c))
        .map(|c| c.0)
        .collect();
    for c in &near_cells {
        ca.remove(c);
        cb.remove(c);
    }
    let (ka, ra, da) = metric_nms(&ca);
    let (kb, rb, db) = metric_nms(&cb);
    let pairs: BTreeSet<(CellId, CellId)> = da
        .iter()
        .chain(&db)
        .map(|&(x, y, _)| if x <= y { (x, y) } else { (y, x) })
        .collect();
    let mut drops = BTreeSet::new();
    for (x, y) in pairs {
        for (cand, rank) in [(&ca, &ra), (&cb, &rb)] {
            if let (Some(a), Some(b)) = (cand.get(&x), cand.get(&y))
                && (0.299..=0.301).contains(&metric_iou(a, b))
            {
                drops.insert(if rank[&y] > rank[&x] { y } else { x });
            }
        }
    }
    let result_a: Vec<CellId> = ka.iter().filter(|c| !drops.contains(c)).copied().collect();
    let result_b: Vec<CellId> = kb.iter().filter(|c| !drops.contains(c)).copied().collect();
    removed_strides.extend(
        drops
            .iter()
            .filter(|c| ka.contains(c) || kb.contains(c))
            .map(|c| c.0),
    );
    let mut failures = Vec::new();
    if result_a.len() != result_b.len() {
        failures.push(format!("count {} != {}", result_a.len(), result_b.len()));
    }
    let mut unmatched = result_a.clone();
    let (mut lowest_iou, mut largest_landmark) = (1.0_f64, 0.0_f64);
    let mut by_score = result_b.clone();
    by_score.sort_by(|a, b| cb[b].score.total_cmp(&cb[a].score).then(a.cmp(b)));
    for theirs_cell in by_score {
        let b = &cb[&theirs_cell];
        let Some(best) = unmatched.iter().copied().max_by(|x, y| {
            metric_iou(&ca[x], b)
                .total_cmp(&metric_iou(&ca[y], b))
                .then(ra[y].cmp(&ra[x]))
        }) else {
            failures.push(format!("reference box {theirs_cell:?} unmatched"));
            continue;
        };
        unmatched.retain(|c| *c != best);
        let a = &ca[&best];
        let value = metric_iou(a, b);
        let bound = 0.01 * b.w.min(b.h);
        let distance = a
            .landmarks
            .iter()
            .zip(&b.landmarks)
            .map(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1))
            .fold(0.0, f64::max);
        lowest_iou = lowest_iou.min(value);
        largest_landmark = largest_landmark.max(distance / bound);
        if value < 0.99 || distance > bound {
            failures.push(format!(
                "pair {best:?}/{theirs_cell:?} iou {value:.6} landmark {distance:.4e}"
            ));
        }
    }
    failures.extend(unmatched.iter().map(|c| format!("our box {c:?} unmatched")));
    Compared {
        result: (result_a.len(), result_b.len()),
        removed_strides,
        failures,
        lowest_iou,
        largest_landmark,
    }
}

// ---- S4-C9: the capture's gate, restated --------------------------------------------------------

#[test]
#[ignore = "needs the raw capture (git-ignored, on the capturing machine): set TF_S4_RAW"]
fn c9_the_photograph_capture_gate_holds_with_the_s4_processors_in_both_modes() {
    let samples = samples();
    assert_eq!(samples.len(), 32);
    let digests = committed_rows(5);
    let outcomes = committed_rows(9);
    let bytes = yunet();
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(charges);
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        let (mut lowest_iou, mut largest_landmark, mut bad) = (1.0_f64, 0.0_f64, Vec::new());
        for (stem, role) in &samples {
            let committed = &digests[stem];
            let tensor =
                read(raw().join(format!("s4-ort-capture-20261007/tensors/{stem}.input.f32")));
            assert_eq!(sha(&tensor), committed[0], "{stem}: the tensor");
            let ours: Vec<Vec<f32>> = run(&mut session, &source, &graph, tensor)
                .iter()
                .map(|t| {
                    t.bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| f32::from_le_bytes(*w))
                        .collect()
                })
                .collect();
            assert_eq!(
                sha(&concatenated(&ours)),
                committed[1],
                "{mode} {stem}: today's outputs"
            );
            let off = capture(stem, "ort-off");
            let all = capture(stem, "ort-all");
            assert_eq!(
                sha(&concatenated(&off)),
                committed[2],
                "{stem}: ORT DISABLE_ALL"
            );
            assert_eq!(
                sha(&concatenated(&all)),
                committed[3],
                "{stem}: ORT ENABLE_ALL"
            );
            let (a, b) = (compare(&ours, &off), compare(&ours, &all));
            let boxes = format!("{} / {} / {}", a.result.0, a.result.1, b.result.1);
            assert_eq!(boxes, outcomes[stem][1], "{mode} {stem} ({role}): boxes");
            assert!(
                a.failures.is_empty() && b.failures.is_empty(),
                "{stem}: {:?} {:?}",
                a.failures,
                b.failures
            );
            if a.removed_strides.len() > 1 || b.removed_strides.len() > 1 {
                bad.push(stem.clone());
            }
            if role == "primary" {
                lowest_iou = lowest_iou.min(a.lowest_iou).min(b.lowest_iou);
                largest_landmark = largest_landmark
                    .max(a.largest_landmark)
                    .max(b.largest_landmark);
            }
        }
        assert!(bad.is_empty(), "{mode}: bad samples {bad:?}");
        assert!(lowest_iou >= 0.99 && largest_landmark <= 1.0);
        println!(
            "C9 {mode}: 32 samples, gate passes on p01–p24 with no substitution; lowest IoU \
             {lowest_iou:.9}, largest landmark distance {largest_landmark:.2e} of its bound"
        );
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- S4-C10: the processor against the Pillow preparation (recorded, never gated) --------------

#[test]
#[ignore = "needs the raw photographs decoded by decode_rgb.py (git-ignored): set TF_S4_RAW"]
fn c10_the_q8_chain_against_the_pillow_chain_is_recorded() {
    let log = String::from_utf8(read(raw().join("s4a-impl/decode-rgb.log"))).expect("utf-8");
    let sizes: BTreeMap<String, (u32, u32)> = log
        .lines()
        .skip(2)
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            (
                c[0].trim_end_matches(".jpg").to_owned(),
                (c[1].parse().unwrap(), c[2].parse().unwrap()),
            )
        })
        .collect();
    let bytes = yunet();
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(charges);
    let graph = session
        .load_onnx(&source, &bytes, Vec::new(), 1, 1)
        .map_err(|f| f.cause)
        .expect("loaded");
    let thresholds = YUNET.thresholds(None, None).unwrap();
    println!("sample\tframe\tq8\tpillow\tmatched\tlowest_iou\tmean_iou\tlargest_score_diff");
    let (mut q8_total, mut pillow_total, mut matched_total, mut over_48) = (0, 0, 0, 0);
    let mut lowest = 1.0_f64;
    for (stem, _) in samples() {
        let (w, h) = sizes[&stem];
        if u64::from(w) * u64::from(h) * 3 > 48 << 20 {
            over_48 += 1;
        }
        let data = read(raw().join(format!("s4a-impl/photos-rgb/{stem}.rgb")));
        let frame = Frame::new(FrameFormat::Rgb8, w, h, &data).expect("a frame");
        let prepared = YUNET.prepare(&frame).expect("prepared");
        let outputs = run(&mut session, &source, &graph, prepared.tensor);
        let views: Vec<&[u8]> = outputs.iter().map(|t| t.bytes.as_slice()).collect();
        let q8 = YUNET
            .answer(&views, &prepared.geometry, thresholds)
            .expect("an answer")
            .detections;
        let pillow_outputs: Vec<Vec<u8>> = capture(&stem, "tentaforge")
            .iter()
            .map(|o| o.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();
        let views: Vec<&[u8]> = pillow_outputs.iter().map(Vec::as_slice).collect();
        let pillow = YUNET
            .answer(&views, &prepared.geometry, thresholds)
            .expect("an answer")
            .detections;
        let mut unmatched: Vec<&Detection> = q8.iter().collect();
        let (mut matched, mut sum, mut low, mut diff) = (0, 0.0, 1.0_f64, 0.0_f32);
        for p in &pillow {
            let box64 = |d: &Detection| d.bbox.map(f64::from);
            let best = unmatched
                .iter()
                .enumerate()
                .map(|(i, q)| (i, iou(&box64(q), &box64(p))))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, value)) = best.filter(|(_, v)| *v > 0.0) {
                diff = diff.max((unmatched[i].score - p.score).abs());
                unmatched.remove(i);
                matched += 1;
                sum += value;
                low = low.min(value);
            }
        }
        let mean = if matched > 0 {
            sum / f64::from(matched)
        } else {
            1.0
        };
        if matched > 0 {
            lowest = lowest.min(low);
        }
        println!(
            "{stem}\t{w}x{h}\t{}\t{}\t{matched}\t{low:.4}\t{mean:.4}\t{diff:.4}",
            q8.len(),
            pillow.len()
        );
        q8_total += q8.len();
        pillow_total += pillow.len();
        matched_total += matched;
    }
    println!(
        "C10 summary: 32 photographs; q8 chain {q8_total} detections, Pillow chain {pillow_total}, \
         {matched_total} matched, lowest matched IoU {lowest:.4}; {over_48} frames are above the \
         48 MiB way-in bound as rgb8"
    );
    session
        .release(&source, graph)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok(), "the original loan settles");
}
