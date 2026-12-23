// =============================================================================
// File: lib.rs
// Description: The typed host processors of the vision graphs (TF-P02-080 S4): decoded frames, NV12 to RGB, the Q8 bilinear resize, the fits, normalisation, the shared NMS, detector decoders, strict CTC, the back-map and the exact model profiles.
// Example: let prepared = YUNET.prepare(&frame)?; let answer = YUNET.answer(&outputs, &prepared.geometry, YUNET.thresholds(None, None)?)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **What this crate computes, and to which bit.** The contract is
//! `evidence/TF-P02-080/s4-onnx-processors-readiness-20261007/processors.md`, accepted by the PM on
//! 2026-10-07 (decisions S4-7 to S4-10). Every stage there is written in the order it is computed,
//! in binary32 or binary64 as the contract says, and the independent oracle
//! (`tools/s4_oracle.py`) writes the goldens this crate's tests compare bit for bit. The image
//! stages follow TentaFlow's host arithmetic exactly (decision S4-8); the decoders differ from it
//! only where processors.md §13 lists a difference (decision S4-9).
//!
//! **What it is not.** It is not the LLM logits processors of `tenta-processors`, and it shares
//! nothing with them. It holds no state between requests: a request owns its frame, its canvas,
//! its tensor, its candidates and its answer (processors.md §11).
//!
//! **Image files** (owner decision 2026-10-09, superseding accepted decision 5 for the task
//! routes): [`image`] decodes a JPEG or PNG file into the packed `rgb8` frame the profiles start
//! from, header first, applying the EXIF orientation; colour profiles are not applied.
//!
//! **Host code, the same for every backend.** The processors run on the host whichever backend
//! runs the graph, so the CPU, AMD and Apple rows share them (S3 §9).
//!
//! **Panic-free by construction.** A frame and a graph's outputs are untrusted. Every buffer is
//! walked with iterators and checked lengths, never indexed, and every limit is checked before the
//! buffer it bounds is allocated (processors.md §2, §8). A value that would leave an answer
//! non-finite is an internal error, never an answer (§5, rule 4).
//!
//! The stages, in the order a request meets them:
//!
//! - [`image`]: `image-decode` v1, a JPEG or PNG file to an upright `rgb8` frame;
//! - [`frame`]: the three frame formats and their limits;
//! - [`colour`]: `nv12-rgb` v1;
//! - [`resize`]: `resize-q8` v1;
//! - [`fit`]: `fit` v1, with the geometry record and the back-map;
//! - [`normalise`]: `normalise` v1;
//! - [`decode`]: YuNet, SCRFD, YOLO and YOLOX v1, with the score and threshold rules of §4.3 and §5;
//! - [`nms`]: `nms` v1;
//! - [`answer`]: the back-map, the clamp and the final binary32 rounding;
//! - [`profile`]: the detector profiles, which compose them and check graph ports at load;
//! - [`ctc`]: pinned dictionaries, CTC output admission and greedy decoding for recognition;
//! - [`vision_patches`]: `qwen-vl-patches` v1, an `rgb8` frame to the Qwen vision tower's patch rows (ADR-0065).
//! - [`longest_edge_patches`]: `longest-edge-patches` v1, an `rgb8` frame to NemoChonk Nano's vision tower's patch rows.

pub mod answer;
pub mod byte_graph;
pub mod centre_pose;
pub mod colour;
pub mod ctc;
pub mod cut_graph;
pub mod db;
pub mod decode;
pub mod fit;
pub mod frame;
pub mod graph_classes;
pub mod hand;
pub mod image;
pub mod jpeg;
pub mod longest_edge_patches;
pub mod nms;
pub mod normalise;
pub mod ocr;
mod onnx_edit;
pub mod pick_graph;
mod prepare;
pub mod profile;
pub mod refusal;
pub mod resize;
pub mod structure;
pub mod vision_patches;

pub use answer::{AnswerKeypoint, Detection, DetectionPayload, finish};
pub use colour::{ColourMatrix, ColourRange, Nv12Colour, nv12_pixel, nv12_to_rgb};
pub use ctc::{
    CtcDecodeFailure, CtcDecoder, CtcLine, CtcMemoryDemand, Dictionary, MAX_CTC_CLASSES,
    MAX_CTC_STEPS, MAX_DICTIONARY_BYTES, PICK_IDS_PORT, PICK_VALUES_PORT, PPOCR_REC_CLASS,
    PPOCR_REC_CLASS_COUNT, PPOCR_REC_PICK_STRUCTURE, RecognizerProfile, recognition_width,
};
pub use db::{DbSpec, decode_db};
pub use decode::{
    SCRFD_PORTS, YUNET_PORTS, YoloClass, YoloLayout, YoloSpec, decode_scrfd, decode_yolo,
    decode_yolox, decode_yunet, yunet_score,
};
pub use fit::{FitKind, FitSpec, Geometry, fit, geometry};
pub use frame::{Frame, FrameFormat, MAX_FRAME_PIXELS, MAX_FRAME_SIDE, frame_length};
pub use image::{
    DecodedImage, IMAGE_DECODE, IMAGE_LIMITS, ImageFormat, ImageHeader, ImageInput, ImageLimits,
    ImageRefusal, InputRefusal, JPEG_HUFFMAN_LOOKAHEAD_BITS, MAX_JPEG_HUFFMAN_TABLES,
    MAX_JPEG_METADATA_SEGMENTS, MAX_JPEG_SCAN_WORK, MAX_JPEG_SCANS, MAX_JPEG_SEGMENTS, Orientation,
    decode_rgb,
};
pub use nms::{
    Candidate, CandidateKeypoint, CandidatePayload, MAX_CANDIDATES, Suppressed, iou, nms,
};
pub use normalise::{ChannelOrder, InputElement, NormaliseSpec, normalise};
pub use ocr::{Crop, REC_CANVAS, REC_HEIGHT, REC_INPUT_BYTES, crop_quad, recognition_input};
pub use profile::{
    Answer, DecoderKind, Form, GraphPort, HAND_CUT, HSEMOTION, HSEMOTION_CLASSES, MEDIAPIPE_HAND,
    MEDIAPIPE_PALM, MOVENET, MOVENET_CUT, PALM_CUT, PPOCR_DET, PortElement, PortSpec, Prepared,
    Profile, Profiled, SCRFD, Thresholds, YOLO_FACE, YOLO_POSE, YOLOX, YOLOX_PERSONS,
    YOLOX_PERSONS_PROFILE, YOLOX_VEHICLES, YOLOX_VEHICLES_PROFILE, YUNET, served_by,
};
pub use refusal::{PortMismatch, TensorProcessorRefusal};
pub use resize::{resize_q8, resize_q8_at};
