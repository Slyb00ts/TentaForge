// =============================================================================
// File: ocr.rs
// Description: The OCR flow between the detector's answer and the text: decode the upright image, crop each detected quadrilateral, run the recognition model once per line through a caller's runner, CTC-decode, and write the answer.
// Example: let lines = recognise("rec", &detected.answer().detections, &image, |frame| run(frame))?;
// =============================================================================

//! **`/v1/vision/ocr` and `run --ocr`** (TF-P02-080, S8; owner decision 2026-11-01): one new route taking the detection model's name and the
//! recognition model's name, both separate models of the catalog. The detection half is the ordinary detection request (its profile is
//! `ppocr-det-v1`); this module is everything after it: the upright image is decoded a second time (the detection path decodes fused with its
//! resize and keeps no full frame), each detected quadrilateral is cropped (`ocr-crop` v1) and prepared (`ppocr-rec-input` v1), the recognition
//! model runs once per line, and `ctc-greedy` v1 turns its output into text with the pinned dictionary.
//!
//! The runner is the caller's: the server's reader thread asks the loop for a graph run, the command line serves through its front. Nothing here
//! knows a backend or an account; the caller funds the buffers it hands in.

use std::sync::OnceLock;

use tenta_tensor_processors::{
    Detection, DetectionPayload, GraphPort, IMAGE_LIMITS, ImageHeader, PICK_IDS_PORT,
    PICK_VALUES_PORT, PortElement, REC_CANVAS, REC_HEIGHT, RecognizerProfile, crop_quad,
    decode_rgb, recognition_input,
};

use crate::error::{ServingRefusal, ServingResult};
use crate::graph::HostTensor;
use crate::ports::GraphModel;
use crate::tensor_frame::{FrameTensor, TensorFrame};

/// The task name `/v1/vision/ocr` answers and refuses under.
pub const VISION_OCR_TASK: &str = "vision.ocr";

use tenta_device::plugin::graph::{GRAPH_DTYPE_F32, GRAPH_DTYPE_I64};

/// The most lines one request recognizes: PaddleOCR's own cap on boxes.
pub const MAX_OCR_LINES: usize = 1000;

/// One recognized line.
#[derive(Clone, Debug, PartialEq)]
pub struct OcrLine {
    /// The detector's score for the region.
    pub detection_score: f32,
    /// The region's corners, top-left, top-right, bottom-right, bottom-left, in upright image pixels.
    pub quad: [(f32, f32); 4],
    /// The region's axis-aligned box.
    pub bbox: [f32; 4],
    /// The recognized text.
    pub text: String,
    /// The recognizer's mean score over the emitted characters.
    pub score: f32,
}

/// What the recognition half produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Recognised {
    /// The accepted lines, in the detector's reading order.
    pub lines: Vec<OcrLine>,
    /// How many regions were cropped and recognized, accepted or dropped.
    pub regions: usize,
}

fn processor(rule: &'static str) -> ServingRefusal {
    ServingRefusal::Processor { rule }
}

/// **Refuses a recognition model that is not the pinned recognizer served with the CTC pick**, by the field's name, before a request does any work:
/// the detector is not run for it. The recognition is decoded from the pick outputs only ([`RunOutput::picks`]); a different recognition export has
/// no pick outputs, and its run would fail after the detector's work with the host's own `500`. The refusal tells no more than an unknown model does
/// (`known` is empty), so it discloses no other tenant's models.
///
/// # Errors
/// [`ServingRefusal::RequestFieldUnknownVariant`] for `recognition_model` when no graph of that name is served as the pick recognizer.
pub fn check_recognizer<'a>(
    recognition_model: &str,
    graphs: impl IntoIterator<Item = &'a dyn GraphModel>,
) -> ServingResult<()> {
    let served = graphs
        .into_iter()
        .any(|graph| graph.model() == recognition_model && graph.ctc_pick_recognizer());
    if served {
        Ok(())
    } else {
        Err(ServingRefusal::RequestFieldUnknownVariant {
            field: "recognition_model",
            named: recognition_model.to_owned(),
            known: Vec::new(),
        })
    }
}

fn recogniser() -> ServingResult<&'static RecognizerProfile> {
    static PROFILE: OnceLock<Option<RecognizerProfile>> = OnceLock::new();
    PROFILE
        .get_or_init(|| RecognizerProfile::ppocrv5().ok())
        .as_ref()
        .ok_or_else(|| processor("the pinned recognition dictionary"))
}

/// The upright `rgb8` pixels of an image file, under the `image-decode` v1 limits. The caller has funded the file's decode demand.
///
/// # Errors
/// The file's refusals as [`ServingRefusal::Processor`].
pub fn decode_upright(file: &[u8]) -> ServingResult<tenta_tensor_processors::DecodedImage> {
    let header = ImageHeader::read(file, &IMAGE_LIMITS).map_err(|_| processor("image header"))?;
    decode_rgb(file, &header).map_err(|_| processor("image decode"))
}

/// The bytes the full decode of `file` needs, for the caller to fund before [`decode_upright`].
///
/// # Errors
/// The header's refusals as [`ServingRefusal::Processor`].
pub fn decode_demand(file: &[u8]) -> ServingResult<u64> {
    ImageHeader::read(file, &IMAGE_LIMITS)
        .map(|header| header.decode_demand())
        .map_err(|_| processor("image header"))
}

/// How many prepared frames the preparing thread may hold ahead of the run (a frame is 737,280 bytes of input and its copy, held outside the account).
const FRAMES_AHEAD: usize = 2;

/// How many run outputs wait for the decoding thread beside the one it decodes (an output is 11.7 MB for the pinned recognizer). Each
/// is a [`RunOutput`] that keeps its funding, so the account sees them: with the one blocked in the sender, at most three at once.
const DECODES_AHEAD: usize = 1;

/// A region cropped and framed, before its run.
struct Prepared {
    index: usize,
    quad: [(f32, f32); 4],
    bbox: [f32; 4],
    score: f32,
    frame: Vec<u8>,
}

/// A run's output as the recognizer's pick: the `int64` ids and the `f32` values of the largest class of each step, in that order. The value
/// owns whatever funds the bytes, so they stay on the account until it is dropped, after the decode.
pub trait RunOutput: Send {
    /// The ids and the values.
    fn picks(&self) -> (&HostTensor, &HostTensor);
}

/// A graph run's answer kept whole, so the reservation that funds its output bytes lives as long as they are read.
#[derive(Debug)]
pub struct GraphRunOutput(crate::entry::ServingOutcome);

impl GraphRunOutput {
    /// Keeps `outcome` when it is a graph answer with the two pick outputs.
    ///
    /// # Errors
    /// A text answer, or a run that did not answer exactly two outputs.
    pub fn from_outcome(outcome: crate::entry::ServingOutcome) -> ServingResult<Self> {
        let crate::entry::ServingOutcome::Graph(answer) = &outcome else {
            return Err(ServingRefusal::WrongAnswerClass {
                subject: "a text answer cannot be read as a recognition",
            });
        };
        if answer.outputs().len() != 2 {
            return Err(ServingRefusal::GraphRunFault {
                subject: "a recognition run did not answer its two picks",
            });
        }
        Ok(Self(outcome))
    }
}

impl RunOutput for GraphRunOutput {
    fn picks(&self) -> (&HostTensor, &HostTensor) {
        const NONE: &HostTensor = &HostTensor {
            dtype: 0,
            dims: Vec::new(),
            bytes: Vec::new(),
        };
        match &self.0 {
            crate::entry::ServingOutcome::Graph(answer) => match answer.outputs() {
                [ids, values] => (ids, values),
                _ => (NONE, NONE),
            },
            _ => (NONE, NONE),
        }
    }
}

/// A run's output waiting for its CTC decode.
struct Decoding<O> {
    prepared: Prepared,
    output: O,
}

/// A refusal and the index of the region it belongs to.
type Held = Option<(usize, ServingRefusal)>;

/// Keeps `refusal` when it belongs to an earlier region than the one held.
fn earliest(held: &mut Held, index: usize, refusal: ServingRefusal) {
    if held.as_ref().is_none_or(|(at, _)| index < *at) {
        *held = Some((index, refusal));
    }
}

/// One region cropped and framed: `None` for a region the crop refuses.
fn prepare_region(
    recognition_model: &str,
    index: usize,
    detection: &Detection,
    rgb: &[u8],
    (width, height): (u32, u32),
) -> ServingResult<Option<Prepared>> {
    let DetectionPayload::Keypoints(points) = &detection.payload else {
        return Err(processor("a detection without its corners"));
    };
    let mut quad = [(0.0_f32, 0.0_f32); 4];
    if points.len() != 4 {
        return Err(processor("a detection without four corners"));
    }
    for (corner, point) in quad.iter_mut().zip(points) {
        let point = point.ok_or_else(|| processor("a detection without its corners"))?;
        *corner = (point.x, point.y);
    }
    let Ok(crop) = crop_quad(rgb, width, height, quad) else {
        return Ok(None);
    };
    let input = recognition_input(&crop).map_err(|_| processor("recognition input"))?;
    let mut shape = [0_u64; 8];
    for (slot, extent) in shape
        .iter_mut()
        .zip([1, 3, REC_HEIGHT as u64, REC_CANVAS as u64])
    {
        *slot = extent;
    }
    let part = FrameTensor {
        port: 0,
        dtype: GRAPH_DTYPE_F32,
        rank: 4,
        shape,
        bytes: &input,
    };
    let frame = TensorFrame::from_parts(recognition_model, &[part])
        .map_err(|_| processor("recognition frame"))?
        .encode()
        .map_err(|_| processor("recognition frame allocation"))?;
    Ok(Some(Prepared {
        index,
        quad,
        bbox: detection.bbox,
        score: detection.score,
        frame,
    }))
}

/// The output port a pick tensor stands for.
fn port_of<'a>(name: &'a str, tensor: &'a HostTensor) -> GraphPort<'a> {
    GraphPort {
        name,
        element: match tensor.dtype {
            GRAPH_DTYPE_F32 => PortElement::F32,
            GRAPH_DTYPE_I64 => PortElement::I64,
            _ => PortElement::Other,
        },
        dims: &tensor.dims,
    }
}

/// Decodes the outputs it is handed, in order, until the sender is dropped or a decode is refused (then with the refusal and its region).
fn decode_outputs<O: RunOutput>(
    profile: &RecognizerProfile,
    waiting: std::sync::mpsc::Receiver<Decoding<O>>,
) -> (Vec<OcrLine>, Held) {
    let mut lines = Vec::new();
    for Decoding { prepared, output } in waiting {
        // the CTC decode, counted and on the fast cores while the decodes in flight fit them (this thread
        // inherits whatever set its reader's last turn left)
        let turn = tenta_cpu_simd::FastCoreTurn::take();
        let (ids, values) = output.picks();
        let line = profile
            .bind_picks(
                &[
                    port_of(PICK_IDS_PORT, ids),
                    port_of(PICK_VALUES_PORT, values),
                ],
                None,
            )
            .map_err(|_| processor("recognition output"))
            .and_then(|decoder| {
                decoder
                    .decode_picks(&ids.bytes, &values.bytes)
                    .map_err(|_| processor("ctc decode"))
            });
        drop(output);
        drop(turn);
        match line {
            Ok(line) => {
                if let (Some(text), Some(score)) = (line.text, line.score) {
                    lines.push(OcrLine {
                        detection_score: prepared.score,
                        quad: prepared.quad,
                        bbox: prepared.bbox,
                        text,
                        score,
                    });
                }
            }
            Err(refusal) => return (lines, Some((prepared.index, refusal))),
        }
    }
    (lines, None)
}

/// Runs the recognition model on every detected region of an image. The model is the recognizer served with the device pick
/// ([`check_recognizer`] has said so).
///
/// `run` receives the canonical `TFTRFRM1` frames, each naming `recognition_model` with the recognizer's `1 × 3 × 48 × 1280` input, that are
/// ready together (at most `width`, never waiting for one that is not), and answers each frame's two pick outputs (a [`RunOutput`]) in order.
/// A region the crop refuses is skipped (a degenerate quadrilateral says nothing about the next); a refusal of the run ends the request.
///
/// `run` stays on the calling thread. Two threads work beside it: one crops and frames the next regions while a run waits on the device, and one
/// CTC-decodes a run's output while the next runs. The lines are the sequential loop's, in the detector's order; when several regions are
/// refused, the refusal returned is the earliest region's.
///
/// # Errors
/// The runner's refusal; a processor failure of the frame or the decoder.
pub fn recognise<F, O>(
    recognition_model: &str,
    detections: &[Detection],
    rgb: &[u8],
    width: u32,
    height: u32,
    run_width: usize,
    mut run: F,
) -> ServingResult<Recognised>
where
    F: FnMut(Vec<Vec<u8>>) -> ServingResult<Vec<O>>,
    O: RunOutput,
{
    let run_width = run_width.max(1);
    let profile = recogniser()?;
    let (lines, regions, failure) = std::thread::scope(|scope| {
        let (framed, prepared) = std::sync::mpsc::sync_channel::<
            Result<Prepared, (usize, ServingRefusal)>,
        >(FRAMES_AHEAD.max(run_width));
        let preparing = scope.spawn(move || {
            let mut regions = 0;
            for (index, detection) in detections.iter().take(MAX_OCR_LINES).enumerate() {
                // each crop's preparation on the fast cores while the decodes in flight fit them
                let region = {
                    let _turn = tenta_cpu_simd::FastCoreTurn::take();
                    prepare_region(recognition_model, index, detection, rgb, (width, height))
                };
                let sent = match region {
                    Ok(Some(prepared)) => {
                        regions += 1;
                        framed.send(Ok(prepared)).is_ok()
                    }
                    Ok(None) => true,
                    Err(refusal) => {
                        let _ = framed.send(Err((index, refusal)));
                        false
                    }
                };
                if !sent {
                    break;
                }
            }
            regions
        });
        let (jobs, waiting) = std::sync::mpsc::sync_channel::<Decoding<O>>(DECODES_AHEAD);
        let decoding = scope.spawn(move || decode_outputs(profile, waiting));
        let mut failure: Held = None;
        let mut stopped = false;
        while !stopped {
            // The regions ready together run in one call; the call never waits for one that is not.
            let mut group: Vec<Prepared> = Vec::with_capacity(run_width);
            let mut next = prepared.recv().ok();
            while let Some(framed) = next.take() {
                match framed {
                    Ok(framed) => group.push(framed),
                    Err((index, refusal)) => {
                        earliest(&mut failure, index, refusal);
                        stopped = true;
                        break;
                    }
                }
                if group.len() < run_width {
                    next = prepared.try_recv().ok();
                }
            }
            if group.is_empty() {
                break;
            }
            let frames: Vec<Vec<u8>> = group
                .iter_mut()
                .map(|framed| std::mem::take(&mut framed.frame))
                .collect();
            let first = group.first().map_or(0, |framed| framed.index);
            match run(frames) {
                Ok(outputs) if outputs.len() == group.len() => {
                    for (framed, output) in group.into_iter().zip(outputs) {
                        let job = Decoding {
                            prepared: framed,
                            output,
                        };
                        if jobs.send(job).is_err() {
                            stopped = true;
                            break;
                        }
                    }
                }
                Ok(_) => {
                    earliest(
                        &mut failure,
                        first,
                        ServingRefusal::GraphRunFault {
                            subject: "answered count",
                        },
                    );
                    break;
                }
                Err(refusal) => {
                    earliest(&mut failure, first, refusal);
                    break;
                }
            }
        }
        // The preparing thread stops at its next send once nobody receives.
        drop(prepared);
        drop(jobs);
        let (lines, undecoded) = decoding
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        let regions = preparing
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        if let Some((index, refusal)) = undecoded {
            earliest(&mut failure, index, refusal);
        }
        (lines, regions, failure)
    });
    match failure {
        Some((_, refusal)) => Err(refusal),
        None => Ok(Recognised { lines, regions }),
    }
}

/// The longest JSON `write_ocr` can write for `lines` lines of `text_bytes` bytes of text in all, for the caller to fund first.
#[must_use]
pub fn ocr_json_bound(
    model_bytes: usize,
    recognition_bytes: usize,
    lines: usize,
    text_bytes: usize,
) -> usize {
    // one line is its keys, a score, a box, a polygon: 12 floats of at most 16 characters, and the text escaped to at most six bytes a byte
    1024 + 2 * (model_bytes + recognition_bytes) * 6 + lines * 512 + text_bytes.saturating_mul(6)
}

/// Writes the `/v1/vision/ocr` answer.
///
/// # Errors
/// A `fmt::Error` from the string writer, which cannot occur.
#[allow(clippy::too_many_arguments)]
pub fn write_ocr(
    detection_model: &str,
    recognition_model: &str,
    request: u64,
    image: (&str, u32, u32, u8),
    recognised: &Recognised,
    timings_us: [u128; 4],
    into: &mut String,
) -> std::fmt::Result {
    use std::fmt::Write as _;
    let (format, width, height, orientation) = image;
    write!(
        into,
        "{{\"object\":\"vision.ocr\",\"model\":\"{}\",\"recognition_model\":\"{}\",\"request\":{request},\
         \"image\":{{\"format\":\"{format}\",\"width\":{width},\"height\":{height},\"orientation\":{orientation}}},\
         \"lines\":[",
        crate::wire::escape(detection_model),
        crate::wire::escape(recognition_model),
    )?;
    for (index, line) in recognised.lines.iter().enumerate() {
        if index > 0 {
            into.push(',');
        }
        let [x1, y1, x2, y2] = line.bbox;
        write!(
            into,
            "{{\"text\":\"{}\",\"score\":{},\"detection_score\":{},\"box\":[{x1},{y1},{x2},{y2}],\"polygon\":[",
            crate::wire::escape(&line.text),
            line.score,
            line.detection_score,
        )?;
        for (at, (x, y)) in line.quad.iter().enumerate() {
            if at > 0 {
                into.push(',');
            }
            write!(into, "[{x},{y}]")?;
        }
        into.push_str("]}");
    }
    let [detect, decode, recognise_wall, entry] = timings_us;
    write!(
        into,
        "],\"regions\":{},\"timings\":{{\"detect_wall_us\":{detect},\"decode_wall_us\":{decode},\
         \"recognise_wall_us\":{recognise_wall},\"entry_wall_us\":{entry}}}}}",
        recognised.regions,
    )
}
