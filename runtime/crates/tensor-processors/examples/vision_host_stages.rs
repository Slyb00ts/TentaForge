// =============================================================================
// File: vision_host_stages.rs
// Description: The host stages around a vision graph run as a long-lived helper process for the onnxruntime comparison: it decodes and prepares an image file with a named profile, turns the graph's raw outputs into the detections of that profile, and runs the OCR crop, recognition input and CTC decoding, so a Python wrapper has to run only the graph.
// Example: vision_host_stages   (reads framed commands on stdin, answers on stdout; see the module comment of the wrapper in evidence/TF-P02-104/scripts/vision_ort_wrapper.py)
// =============================================================================

//! Wire format, both directions: one opcode (or status) byte, a `u32` part count, then each part as a `u32` length and its bytes, all little-endian. Tensors do not travel on
//! the pipe: the helper is started with two file paths (on a tmpfs), `in` for what it writes and the wrapper reads, `out` for what the wrapper writes and it reads.
//!
//! Commands:
//! - `P`: parts `[profile name, file bytes]` or `[profile name, file bytes, b"ocr"]`. Writes the input tensor to `in` and answers `[json]` with the new request id, the upright
//!   size, the file format, the orientation and the tensor's dimensions. The third part asks for the OCR crops (the profile must be `ppocr-det`).
//! - `D`: parts `[id (u64), the output lengths (u64 each, one part)]`; the outputs are read from `out`, one after another. Answers `[json]` with the detections in the
//!   `/v1/vision/detect` form and ends the request. For an OCR request the json also names each line (its polygon, box, detection score and content width) and `in` holds every
//!   line's recognition input without its right padding (`3 x 48 x content` binary32 values, channel-major), one after another.
//! - `C`: parts `[profile name, model file bytes]`. Answers `[model bytes]`: the graph as tenta serves it where the profile cuts that file (its digest is one of the
//!   cut's sources: MoveNet, the palm detector, the hand landmarks), the file unchanged otherwise, so the other engine runs the graph whose outputs `D` decodes.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    process::ExitCode,
};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// Positioned reads and writes where the standard library gives them under another name (Windows: `seek_read` and `seek_write`).
#[cfg(windows)]
trait FileExt {
    fn write_all_at(&self, buf: &[u8], offset: u64) -> std::io::Result<()>;
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
}

#[cfg(windows)]
impl FileExt for std::fs::File {
    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            let written = std::os::windows::fs::FileExt::seek_write(self, buf, offset)?;
            if written == 0 {
                return Err(std::io::ErrorKind::WriteZero.into());
            }
            buf = &buf[written..];
            offset += written as u64;
        }
        Ok(())
    }

    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            let read = std::os::windows::fs::FileExt::seek_read(self, buf, offset)?;
            if read == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            buf = &mut buf[read..];
            offset += read as u64;
        }
        Ok(())
    }
}

use tenta_tensor_processors::{
    Detection, DetectionPayload, Geometry, HSEMOTION, IMAGE_LIMITS, ImageHeader, ImageInput,
    MEDIAPIPE_HAND, MEDIAPIPE_PALM, MOVENET, PPOCR_DET, Profile, REC_CANVAS, REC_HEIGHT, SCRFD,
    YOLO_FACE, YOLO_POSE, YOLOX, YUNET, crop_quad, ctc::recognition_width_on, decode_rgb,
    recognition_input,
};

/// The serving route's cap on recognised regions of one image.
const ROUTE_LINE_CAP: usize = 1000;
/// The largest part or part count a frame may declare.
const MAX_PART: usize = 256 << 20;

struct Pending {
    profile: &'static Profile,
    geometry: Geometry,
    image: Option<(Vec<u8>, u32, u32)>,
}

fn profile_named(name: &str) -> Option<&'static Profile> {
    Some(match name {
        "yunet" => &YUNET,
        "scrfd" => &SCRFD,
        "yolox" => &YOLOX,
        "yolo-face" => &YOLO_FACE,
        "hsemotion" => &HSEMOTION,
        "yolo-pose" => &YOLO_POSE,
        "ppocr-det" => &PPOCR_DET,
        "movenet" => &MOVENET,
        "mediapipe-palm" => &MEDIAPIPE_PALM,
        "mediapipe-hand" => &MEDIAPIPE_HAND,
        _ => return None,
    })
}

fn read_exact_or_eof(input: &mut impl Read, buffer: &mut [u8]) -> io::Result<bool> {
    match input.read_exact(buffer) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

fn read_message(input: &mut impl Read) -> io::Result<Option<(u8, Vec<Vec<u8>>)>> {
    let mut head = [0_u8; 5];
    if !read_exact_or_eof(input, &mut head)? {
        return Ok(None);
    }
    let count = u32::from_le_bytes([head[1], head[2], head[3], head[4]]) as usize;
    if count > 16 {
        return Err(io::Error::other("too many parts"));
    }
    let mut parts = Vec::with_capacity(count);
    for _ in 0..count {
        let mut length = [0_u8; 4];
        input.read_exact(&mut length)?;
        let size = u32::from_le_bytes(length) as usize;
        if size > MAX_PART {
            return Err(io::Error::other("part too large"));
        }
        let mut part = vec![0_u8; size];
        input.read_exact(&mut part)?;
        parts.push(part);
    }
    Ok(Some((head[0], parts)))
}

fn write_message(output: &mut impl Write, status: u8, parts: &[Vec<u8>]) -> io::Result<()> {
    output.write_all(&[status])?;
    output.write_all(&(parts.len() as u32).to_le_bytes())?;
    for part in parts {
        output.write_all(&(part.len() as u32).to_le_bytes())?;
        output.write_all(part)?;
    }
    output.flush()
}

fn detections_json(detections: &[Detection]) -> String {
    let mut into = String::from("[");
    for (index, detection) in detections.iter().enumerate() {
        if index > 0 {
            into.push(',');
        }
        let [x1, y1, x2, y2] = detection.bbox;
        into.push_str(&format!(
            "{{\"score\":{},\"box\":[{x1},{y1},{x2},{y2}]",
            detection.score
        ));
        match &detection.payload {
            DetectionPayload::None => {}
            DetectionPayload::Class(class) => into.push_str(&format!(",\"class\":{class}")),
            DetectionPayload::Keypoints(points) => {
                into.push_str(",\"landmarks\":[");
                for (at, point) in points.iter().enumerate() {
                    if at > 0 {
                        into.push(',');
                    }
                    match point {
                        None => into.push_str("null"),
                        Some(point) => match point.score {
                            Some(score) => {
                                into.push_str(&format!("[{},{},{score}]", point.x, point.y));
                            }
                            None => into.push_str(&format!("[{},{}]", point.x, point.y)),
                        },
                    }
                }
                into.push(']');
            }
        }
        into.push('}');
    }
    into.push(']');
    into
}

fn prepare(
    state: &mut HashMap<u64, Pending>,
    next: &mut u64,
    parts: &[Vec<u8>],
    shared_in: &File,
) -> Result<Vec<Vec<u8>>, String> {
    let (name, file, crops) = match parts {
        [name, file] => (name, file, false),
        [name, file, flag] if flag == b"ocr" => (name, file, true),
        _ => return Err("P wants a profile, a file and optionally the ocr flag".into()),
    };
    let name = std::str::from_utf8(name).map_err(|e| e.to_string())?;
    let profile = profile_named(name).ok_or("unknown profile")?;
    let header = ImageHeader::read(file, &IMAGE_LIMITS).map_err(|e| format!("header: {e:?}"))?;
    let input = ImageInput::decode(file, &header, profile).map_err(|e| format!("decode: {e:?}"))?;
    let (width, height) = input.upright();
    let prepared = input
        .prepare(profile, tenta_tensor_processors::InputElement::F32)
        .map_err(|e| format!("prepare: {e:?}"))?;
    let image = if crops && profile.name == "ppocr-det-v1" {
        let decoded = decode_rgb(file, &header).map_err(|e| format!("decode: {e:?}"))?;
        Some((decoded.rgb, decoded.width, decoded.height))
    } else {
        None
    };
    *next += 1;
    let id = *next;
    state.insert(
        id,
        Pending {
            profile,
            geometry: prepared.geometry,
            image,
        },
    );
    let dims = prepared
        .dims
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let json = format!(
        "{{\"id\":{id},\"width\":{width},\"height\":{height},\"format\":\"{}\",\"orientation\":{},\"dims\":[{dims}]}}",
        header.format().name(),
        header.orientation().value()
    );
    shared_in
        .write_all_at(&prepared.tensor, 0)
        .map_err(|e| format!("in: {e}"))?;
    Ok(vec![json.into_bytes()])
}

fn request_id(part: &[u8]) -> Result<u64, String> {
    let bytes: [u8; 8] = part.try_into().map_err(|_| "bad id".to_string())?;
    Ok(u64::from_le_bytes(bytes))
}

fn detect(
    state: &mut HashMap<u64, Pending>,
    parts: &[Vec<u8>],
    shared_in: &File,
    shared_out: &File,
) -> Result<Vec<Vec<u8>>, String> {
    let [id, lengths] = parts else {
        return Err("D wants an id and the output lengths".into());
    };
    let id = request_id(id)?;
    let pending = state.remove(&id).ok_or("unknown request")?;
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    let mut offset = 0_u64;
    for length in lengths.as_chunks::<8>().0 {
        let length = u64::from_le_bytes(*length);
        if length > MAX_PART as u64 {
            return Err("output too large".into());
        }
        let mut buffer = vec![0_u8; length as usize];
        shared_out
            .read_exact_at(&mut buffer, offset)
            .map_err(|e| format!("out: {e}"))?;
        offset += length;
        buffers.push(buffer);
    }
    let outputs: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
    let thresholds = pending
        .profile
        .thresholds(None, None)
        .map_err(|e| format!("thresholds: {e:?}"))?;
    let answer = pending
        .profile
        .answer(&outputs, &pending.geometry, thresholds)
        .map_err(|e| format!("answer: {e:?}"))?;
    let mut json = format!(
        "{{\"detections\":{},\"candidates_before_nms\":{}",
        detections_json(&answer.detections),
        answer.candidates
    );
    if let Some((rgb, width, height)) = &pending.image {
        let mut lines = Vec::new();
        let mut inputs = Vec::new();
        for detection in answer.detections.iter().take(ROUTE_LINE_CAP) {
            let DetectionPayload::Keypoints(points) = &detection.payload else {
                return Err("a detection without its corners".into());
            };
            let mut quad = [(0.0_f32, 0.0_f32); 4];
            if points.len() != 4 {
                return Err("a detection without four corners".into());
            }
            for (corner, point) in quad.iter_mut().zip(points) {
                let point = point.ok_or("a detection without its corners")?;
                *corner = (point.x, point.y);
            }
            let Ok(crop) = crop_quad(rgb, *width, *height, quad) else {
                continue;
            };
            let full = recognition_input(&crop).map_err(|e| format!("rec input: {e:?}"))?;
            let content = recognition_width_on(crop.width, crop.height, REC_CANVAS as u32)
                .map_err(|e| format!("rec width: {e:?}"))? as usize;
            let mut kept = Vec::with_capacity(3 * REC_HEIGHT * content * 4);
            for row in 0..3 * REC_HEIGHT {
                let start = row * REC_CANVAS * 4;
                kept.extend_from_slice(&full[start..start + content * 4]);
            }
            inputs.push(kept);
            let [x1, y1, x2, y2] = detection.bbox;
            let polygon = quad
                .iter()
                .map(|(x, y)| format!("[{x},{y}]"))
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "{{\"detection_score\":{},\"box\":[{x1},{y1},{x2},{y2}],\"polygon\":[{polygon}],\"content\":{content}}}",
                detection.score
            ));
        }
        json.push_str(&format!(",\"lines\":[{}]", lines.join(",")));
        let mut at = 0_u64;
        for input in &inputs {
            shared_in
                .write_all_at(input, at)
                .map_err(|e| format!("in: {e}"))?;
            at += input.len() as u64;
        }
    }
    json.push('}');
    Ok(vec![json.into_bytes()])
}

/// `C`: the graph a profile serves of a model file (its cut, where the profile cuts an export of its class).
fn cut(parts: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
    let [name, file] = parts else {
        return Err("C wants a profile and a model file".into());
    };
    let name = std::str::from_utf8(name).map_err(|_| "a profile name that is not UTF-8")?;
    let profile = profile_named(name).ok_or("unknown profile")?;
    let structure = tenta_tensor_processors::structure::GraphStructure::read(file)
        .map_err(|refusal| format!("structure: {refusal}"))?;
    let served = tenta_tensor_processors::served_by(&structure, &[profile]);
    match served.and_then(|served| {
        (served.form == tenta_tensor_processors::Form::Export).then_some(profile.cut)?
    }) {
        Some(cut) => tenta_tensor_processors::cut_graph::with_cut(file, cut)
            .map(|bytes| vec![bytes])
            .map_err(|refusal| format!("cut: {refusal:?}")),
        None => Ok(vec![file.clone()]),
    }
}

fn main() -> ExitCode {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let [path_in, path_out] = paths.as_slice() else {
        eprintln!("usage: vision_host_stages <in file> <out file>");
        return ExitCode::FAILURE;
    };
    let open = |path: &String| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
    };
    let (Ok(shared_in), Ok(shared_out)) = (open(path_in), open(path_out)) else {
        eprintln!("cannot open the shared files");
        return ExitCode::FAILURE;
    };
    let mut state: HashMap<u64, Pending> = HashMap::new();
    let mut next = 0_u64;
    let mut input = io::BufReader::new(io::stdin().lock());
    let mut output = io::BufWriter::new(io::stdout().lock());
    loop {
        let (opcode, parts) = match read_message(&mut input) {
            Ok(Some(message)) => message,
            Ok(None) => return ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("read: {error}");
                return ExitCode::FAILURE;
            }
        };
        let answer = match opcode {
            b'P' => prepare(&mut state, &mut next, &parts, &shared_in),
            b'D' => detect(&mut state, &parts, &shared_in, &shared_out),
            b'C' => cut(&parts),
            _ => Err("unknown opcode".into()),
        };
        let written = match answer {
            Ok(reply) => write_message(&mut output, 0, &reply),
            Err(message) => write_message(&mut output, 1, &[message.into_bytes()]),
        };
        if written.is_err() {
            return ExitCode::FAILURE;
        }
    }
}
