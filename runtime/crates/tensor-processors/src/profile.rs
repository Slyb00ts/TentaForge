// =============================================================================
// File: profile.rs
// Description: A processor profile (processors.md §7): the stages for one model, fixed at load, checked against the graph's output ports, and versioned; detector profiles and the request's threshold overrides.
// Example: YUNET.check_ports(&ports)?; let prepared = YUNET.prepare(&frame)?;
// =============================================================================

use crate::answer::{Detection, finish};
use crate::colour::nv12_to_rgb;
use crate::decode::decode_yunet;
use crate::fit::{FitKind, FitSpec, Geometry, geometry};
use crate::frame::{Frame, FrameFormat};
use crate::nms::{MAX_CANDIDATES, Suppressed, nms};
use crate::normalise::{ChannelOrder, InputElement, NormaliseSpec, NormaliseTables};
use crate::prepare::{BandScratch, CanvasPlacement, Content, RowTaps, write_tensor};
use crate::refusal::{PortMismatch, TensorProcessorRefusal};
use crate::resize::{ColumnTaps, axis_taps};
use std::borrow::Cow;
use tenta_cpu_simd::pool::MAX_PARTICIPANTS;
use tenta_cpu_simd::{Isa, Lease, WorkerPool};

use crate::frame::frame_length;

/// The element type of a graph port, as a profile sees it: every decoder reads binary32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortElement {
    /// IEEE binary32.
    F32,
    /// Signed 64-bit integer.
    I64,
    /// Anything else.
    Other,
}

/// One of a graph's declared output ports, as the caller reads it from the loaded graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphPort<'a> {
    /// The ONNX output name.
    pub name: &'a str,
    /// The element type.
    pub element: PortElement,
    /// The dimensions.
    pub dims: &'a [u64],
}

/// One output port a profile expects: a binary32 tensor of this name and these dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortSpec {
    /// The name.
    pub name: &'static str,
    /// The dimensions.
    pub dims: &'static [u64],
}

/// The decoder a profile runs after the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecoderKind {
    /// `decode-yunet` v1.
    YuNet,
    /// `decode-scrfd` v1.
    Scrfd,
    /// `decode-yolo` v1 with the declared layout and keypoints.
    Yolo(crate::decode::YoloSpec),
    /// `decode-yolox` v1 with the deployment's winning-class label groups.
    Yolox(Option<&'static [crate::decode::YoloClass]>),
    /// `decode-db` v1: oriented text boxes from a probability map, no NMS.
    Db(crate::db::DbSpec),
    /// `decode-classes` v1: a classifier's scores of this many classes, one detection a class over the whole image, no NMS.
    Classes(u32),
    /// `decode-centre-pose` v1: one person's keypoints from a centre map, heatmaps, regressions and offsets, no NMS.
    CentrePose(crate::centre_pose::CentrePoseSpec),
    /// `decode-palm` v1: palms from anchors' regressions and score logits, suppressed.
    Palm(crate::hand::PalmSpec),
    /// `decode-hand` v1: one hand's keypoints and its presence, no NMS.
    Hand(crate::hand::HandSpec),
}

/// The thresholds of one request: the profile's, or an override admitted once (§4.3, §5.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    score: f32,
    iou: f64,
}

impl Thresholds {
    /// The binary32 score threshold.
    #[must_use]
    pub const fn score(&self) -> f32 {
        self.score
    }

    /// The IoU threshold.
    #[must_use]
    pub const fn iou(&self) -> f64 {
        self.iou
    }
}

/// A frame prepared for the graph: the input tensor and the geometry its answer maps back with.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    /// NCHW, little-endian binary32 or bytes ([`Self::element`]).
    pub tensor: Vec<u8>,
    /// What an element of the tensor is.
    pub element: InputElement,
    /// `[1, 3, side, side]`.
    pub dims: [u64; 4],
    /// The fit's geometry record.
    pub geometry: Geometry,
}

/// A detector's answer, and what it was computed with (§5.5: an override is reported).
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// The detections, in NMS order.
    pub detections: Vec<Detection>,
    /// Candidates after the score threshold, before the cap.
    pub candidates: usize,
    /// Candidates the cap cut.
    pub cut: usize,
    /// The thresholds used.
    pub thresholds: Thresholds,
}

/// A processor profile: the stages for one model (processors.md §7). It is part of the
/// deployment, fixed at load, checked against the graph's ports, and its version strings enter
/// the cache fingerprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    /// The profile's name and version, e.g. `yunet-v1`.
    pub name: &'static str,
    /// The version of every stage it runs, in order.
    pub stages: &'static [&'static str],
    /// Which frame formats it accepts: `rgb8`, `bgr8`, `nv12`.
    pub accepts: [bool; 3],
    /// The fit.
    pub fit: FitSpec,
    /// The normalisation.
    pub normalise: NormaliseSpec,
    /// The decoder.
    pub decoder: DecoderKind,
    /// The default score threshold, a binary32 constant.
    pub score_threshold: f32,
    /// The default IoU threshold.
    pub iou_threshold: f64,
    /// The output ports the decoder reads, in port order.
    pub ports: &'static [PortSpec],
    /// The SHA-256 of every model file this profile is checked for (decision S4-17): only a
    /// listed file gets this profile; any other ONNX file runs raw.
    pub fingerprints: &'static [[u8; 32]],
    /// The SHA-256 of each listed file as it is loaded with a byte input
    /// ([`crate::byte_graph::with_byte_input`] with [`Self::normalise`]; ADR-0045 amendment of
    /// 2026-11-30): the same model fed the canvas's bytes, so the same profile.
    pub byte_fingerprints: &'static [[u8; 32]],
    /// The cut a listed export is loaded with ([`crate::cut_graph::with_cut`]; ADR-0045 amendment of 2026-12-01, the
    /// graph cut): the export's own input stage and decode are this profile's stages, so [`Self::fingerprints`] are the
    /// cut files and the cut's sources the exports. `None` for a file loaded as it is.
    pub cut: Option<&'static crate::cut_graph::GraphCut>,
}

/// `face_detection_yunet_2023mar.onnx`, the YuNet file of S3 and of TentaFlow
/// (`8f2383e4…2fa4`, `vision/camera_cv_models.rs:95-121`).
const YUNET_2023MAR: [u8; 32] = [
    0x8f, 0x23, 0x83, 0xe4, 0xdd, 0x3c, 0xfb, 0xb4, 0x55, 0x3e, 0xa8, 0x71, 0x81, 0x07, 0xfc, 0x04,
    0x23, 0x21, 0x0d, 0xc9, 0x64, 0xf9, 0xf4, 0x28, 0x06, 0x04, 0x80, 0x4e, 0xd2, 0x55, 0x2f, 0xa4,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const YUNET_2023MAR_BYTES: [u8; 32] = [
    0x27, 0x1a, 0x93, 0x05, 0x85, 0x88, 0x8c, 0xd5, 0x4c, 0xc1, 0x6a, 0x17, 0x42, 0x80, 0x19, 0x6d,
    0xa6, 0x17, 0x3e, 0x1f, 0x36, 0x29, 0xf3, 0x79, 0x44, 0xf6, 0xfd, 0x95, 0xd9, 0x11, 0x01, 0x98,
];

/// YuNet's output ports at side 640, in port order: `[1, (640 / s)², values]` (see
/// [`crate::decode::YUNET_PORTS`]).
const YUNET_PORT_SPECS: [PortSpec; 12] = [
    PortSpec {
        name: "cls_8",
        dims: &[1, 6400, 1],
    },
    PortSpec {
        name: "cls_16",
        dims: &[1, 1600, 1],
    },
    PortSpec {
        name: "cls_32",
        dims: &[1, 400, 1],
    },
    PortSpec {
        name: "obj_8",
        dims: &[1, 6400, 1],
    },
    PortSpec {
        name: "obj_16",
        dims: &[1, 1600, 1],
    },
    PortSpec {
        name: "obj_32",
        dims: &[1, 400, 1],
    },
    PortSpec {
        name: "bbox_8",
        dims: &[1, 6400, 4],
    },
    PortSpec {
        name: "bbox_16",
        dims: &[1, 1600, 4],
    },
    PortSpec {
        name: "bbox_32",
        dims: &[1, 400, 4],
    },
    PortSpec {
        name: "kps_8",
        dims: &[1, 6400, 10],
    },
    PortSpec {
        name: "kps_16",
        dims: &[1, 1600, 10],
    },
    PortSpec {
        name: "kps_32",
        dims: &[1, 400, 10],
    },
];

/// `yunet-v1` (processors.md §7): rgb8, bgr8 or nv12; stretch to 640; B G R; raw 0–255
/// (`1; 0; 1`); `decode-yunet`; score 0.5, IoU 0.3.
pub const YUNET: Profile = Profile {
    name: "yunet-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-yunet/1",
        "tenta-exp/1",
        "nms/1",
    ],
    accepts: [true, true, true],
    fit: FitSpec {
        kind: FitKind::Stretch,
        side: 640,
        pad: 0,
    },
    normalise: NormaliseSpec {
        divisor: 1.0,
        mean: [0.0; 3],
        std: [1.0; 3],
        order: ChannelOrder::Bgr,
    },
    decoder: DecoderKind::YuNet,
    score_threshold: 0.5,
    iou_threshold: 0.3,
    ports: &YUNET_PORT_SPECS,
    fingerprints: &[YUNET_2023MAR],
    byte_fingerprints: &[YUNET_2023MAR_BYTES],
    cut: None,
};

/// The most candidates a decoder of `side` can produce, and the keypoints each carries.
fn candidates_and_keypoints(decoder: DecoderKind, side: u32) -> (u64, u64) {
    let cells = |stride: u32| u64::from(side / stride) * u64::from(side / stride);
    let pyramid = cells(8) + cells(16) + cells(32);
    match decoder {
        DecoderKind::YuNet => (pyramid, 5),
        // Two anchors a cell (processors.md §5.2).
        DecoderKind::Scrfd => (2 * pyramid, 5),
        DecoderKind::Yolo(spec) => (8400, spec.keypoints as u64),
        DecoderKind::Yolox(_) => (pyramid, 0),
        DecoderKind::Db(spec) => (spec.max_candidates as u64, 4),
        DecoderKind::Classes(classes) => (u64::from(classes), 0),
        DecoderKind::CentrePose(spec) => (1, u64::from(spec.keypoints)),
        DecoderKind::Palm(spec) => (spec.anchors(side).unwrap_or(0), u64::from(spec.keypoints)),
        DecoderKind::Hand(spec) => (1, u64::from(spec.keypoints)),
    }
}

impl Profile {
    /// **The bytes [`Self::prepare`] may hold at once for a `width × height` frame of `format`**
    /// (charge-table.md §3, from the stages' real buffers): the NV12 conversion's copy, the
    /// resize's row plan and column taps, each participant's rows (two horizontal-pass rows and a
    /// content row, for the most participants a lease grants) and the input tensor. The frame
    /// itself is the caller's. The canvas and the resized content are never built (the engine
    /// normalises each canvas row as it makes it, TF-P02-080 prepare). The crate's controls hold
    /// the allocator to this figure.
    #[must_use]
    pub fn prepare_demand(&self, format: FrameFormat, width: u32, height: u32) -> u64 {
        use crate::prepare::row_taps_bytes;
        use crate::resize::column_taps_bytes;
        let side = u64::from(self.fit.side);
        let (w, h) = (u64::from(width), u64::from(height));
        let nv12 = match format {
            FrameFormat::Nv12(_) => 3 * w * h,
            FrameFormat::Rgb8 | FrameFormat::Bgr8 => 0,
        };
        // The content is at most `side` on each axis.
        let plans = row_taps_bytes(side) + column_taps_bytes(side);
        let rows = MAX_PARTICIPANTS as u64 * crate::prepare::band_scratch_bytes(side, true);
        let tensor = 12 * side * side;
        nv12 + plans + rows + tensor
    }

    /// **The bytes [`Self::answer`] may hold at once**, beside the graph outputs it reads: the
    /// decoder's candidates (a vector that grows by doubling, each candidate's keypoints), the
    /// stable sort's scratch, NMS's kept vector, and the detections with their keypoints. Every
    /// anchor is counted as kept, the worst case of a hostile head.
    #[must_use]
    pub fn answer_demand(&self) -> u64 {
        use crate::answer::{AnswerKeypoint, Detection};
        use crate::nms::{Candidate, CandidateKeypoint};
        let (anchors, keypoints) = candidates_and_keypoints(self.decoder, self.fit.side);
        let grown = anchors.next_power_of_two();
        let candidate = core::mem::size_of::<Candidate>() as u64;
        let candidate_points = keypoints * core::mem::size_of::<Option<CandidateKeypoint>>() as u64;
        let detection = core::mem::size_of::<Detection>() as u64;
        let detection_points = keypoints * core::mem::size_of::<Option<AnswerKeypoint>>() as u64;
        // Decoded candidates, the sort's scratch and the kept vector; then the detections.
        grown * candidate
            + anchors * candidate_points
            + anchors * candidate
            + grown * candidate
            + anchors * (detection + detection_points)
    }

    /// Whether this profile is checked for the model file with this SHA-256 (decision S4-17): a listed file, a listed
    /// file with the byte input, or an export this profile's cut is made in.
    #[must_use]
    pub fn applies_to(&self, sha256: &[u8; 32]) -> bool {
        self.fingerprints.iter().any(|f| f == sha256)
            || self.takes_bytes(sha256)
            || self.cut_of(sha256).is_some()
    }

    /// The cut the model file with this SHA-256 is loaded with: this profile's, where the file is one of its sources.
    #[must_use]
    pub fn cut_of(&self, sha256: &[u8; 32]) -> Option<&'static crate::cut_graph::GraphCut> {
        self.cut
            .filter(|cut| cut.sources.iter().any(|source| source == sha256))
    }

    /// Whether the model file with this SHA-256 is a listed file with the byte input: its input
    /// is the canvas's bytes ([`InputElement::Byte`]), which its own first nodes normalise.
    #[must_use]
    pub fn takes_bytes(&self, sha256: &[u8; 32]) -> bool {
        self.byte_fingerprints.iter().any(|f| f == sha256)
    }

    /// `ProfilePorts` at load (§5): the graph's declared output ports must equal the profile's in
    /// count, then for each port in order its name, its element type and its dimensions. Called
    /// before any run.
    ///
    /// # Errors
    /// [`TensorProcessorRefusal::ProfilePorts`] naming the first port that differs, and how.
    pub fn check_ports(&self, ports: &[GraphPort<'_>]) -> Result<(), TensorProcessorRefusal> {
        if ports.len() != self.ports.len() {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: self.ports.len(),
                mismatch: PortMismatch::Count,
            });
        }
        for (port, (graph, expected)) in ports.iter().zip(self.ports).enumerate() {
            let mismatch = if graph.name != expected.name {
                PortMismatch::Name
            } else if graph.element != PortElement::F32 {
                PortMismatch::Element
            } else if graph.dims != expected.dims {
                PortMismatch::Shape
            } else {
                continue;
            };
            return Err(TensorProcessorRefusal::ProfilePorts { port, mismatch });
        }
        Ok(())
    }

    /// The profile's thresholds, or a request's overrides (§4.3, §5.5). Each override is a decimal
    /// in `[0, 1]`; the score threshold is rounded to the nearest binary32 value once, here, when
    /// the request is admitted.
    ///
    /// # Errors
    /// [`TensorProcessorRefusal::Override`] for a value outside `[0, 1]` or NaN.
    pub fn thresholds(
        &self,
        score: Option<f64>,
        iou: Option<f64>,
    ) -> Result<Thresholds, TensorProcessorRefusal> {
        let admitted = |v: f64| {
            if (0.0..=1.0).contains(&v) {
                Ok(v)
            } else {
                Err(TensorProcessorRefusal::Override)
            }
        };
        Ok(Thresholds {
            score: score
                .map(admitted)
                .transpose()?
                .map_or(self.score_threshold, |v| v as f32),
            iou: iou.map(admitted).transpose()?.unwrap_or(self.iou_threshold),
        })
    }

    /// The frame through the input half (§3): NV12 to RGB when needed, the fit, the
    /// normalisation, on the calling thread with the kernels at the CPU's configured level. A
    /// `bgr8` frame is never copied: its canvas keeps B G R and the normalisation reads it flipped
    /// (see [`crate::normalise::normalise`]). The tensor is bit-identical to
    /// `normalise(fit(frame))`.
    ///
    /// # Errors
    /// `FrameFormat` for a format the profile does not accept; `FrameExtent` when the profile's
    /// canvas exceeds the frame limits.
    pub fn prepare(&self, frame: &Frame<'_>) -> Result<Prepared, TensorProcessorRefusal> {
        self.prepare_on(frame, InputElement::F32, Isa::configured(), None)
    }

    /// [`Self::prepare`] with the tensor's elements as `element` ([`InputElement`]: the normalised
    /// value, or the canvas byte), on `lease`'s participants with the kernels at `isa`'s level
    /// (TF-P02-080 prepare): the canvas rows in bands, every participant count and level giving the
    /// same bits. The participants' rows are allocated by the calling thread; the pool's workers
    /// allocate nothing.
    ///
    /// # Errors
    /// As [`Self::prepare`].
    pub fn prepare_leased(
        &self,
        frame: &Frame<'_>,
        element: InputElement,
        isa: Isa,
        lease: &mut Lease<'_>,
    ) -> Result<Prepared, TensorProcessorRefusal> {
        self.prepare_on(frame, element, isa, Some(lease))
    }

    /// [`Self::prepare_leased`] on `pool`: a lease of the participants the canvas asks for (one per
    /// 64 rows, up to eight), granted fewer under load, down to the calling thread alone.
    ///
    /// # Errors
    /// As [`Self::prepare`].
    pub fn prepare_pooled(
        &self,
        frame: &Frame<'_>,
        element: InputElement,
        pool: &WorkerPool,
    ) -> Result<Prepared, TensorProcessorRefusal> {
        let mut lease = pool.lease(crate::prepare::wanted_participants(self.fit.side as usize));
        self.prepare_on(frame, element, Isa::configured(), Some(&mut lease))
    }

    fn prepare_on(
        &self,
        frame: &Frame<'_>,
        element: InputElement,
        isa: Isa,
        lease: Option<&mut Lease<'_>>,
    ) -> Result<Prepared, TensorProcessorRefusal> {
        let (accepted, canvas_order) = match frame.format() {
            FrameFormat::Rgb8 => (self.accepts[0], ChannelOrder::Rgb),
            FrameFormat::Bgr8 => (self.accepts[1], ChannelOrder::Bgr),
            FrameFormat::Nv12(_) => (self.accepts[2], ChannelOrder::Rgb),
        };
        if !accepted {
            return Err(TensorProcessorRefusal::FrameFormat);
        }
        frame_length(FrameFormat::Rgb8, self.fit.side, self.fit.side)?;
        let source = match frame.format() {
            FrameFormat::Nv12(_) => Cow::Owned(nv12_to_rgb(frame)?),
            FrameFormat::Rgb8 | FrameFormat::Bgr8 => Cow::Borrowed(frame.data()),
        };
        let (w, h) = (frame.width() as usize, frame.height() as usize);
        let geometry = geometry(frame.width(), frame.height(), &self.fit)?;
        let placement = CanvasPlacement::of(&geometry, &self.fit);
        let refused = TensorProcessorRefusal::FrameExtent;
        let mut across = axis_taps(w, placement.nw);
        let columns = ColumnTaps::new(placement.nw, |_| across.next()).ok_or(refused)?;
        let mut down = axis_taps(h, placement.nh);
        let rows = RowTaps::new(placement.nh, |_| down.next()).ok_or(refused)?;
        let tables = NormaliseTables::new(&self.normalise, canvas_order, element);
        let participants = lease.as_ref().map_or(1, |l| l.participants());
        let mut scratch: [BandScratch; MAX_PARTICIPANTS] = Default::default();
        for slot in scratch.iter_mut().take(participants) {
            *slot = BandScratch::new(placement.nw, true).ok_or(refused)?;
        }
        let content = Content::Frame {
            data: &source,
            row_bytes: 3 * w,
            columns: &columns,
            rows: &rows,
        };
        let tensor = write_tensor(
            &content,
            &placement,
            &tables,
            isa,
            lease,
            scratch.get_mut(..participants).unwrap_or_default(),
        )?;
        let side = u64::from(self.fit.side);
        Ok(Prepared {
            tensor,
            element,
            dims: [1, 3, side, side],
            geometry,
        })
    }

    /// The output half (§5): the decoder, NMS with the cap, and the answer mapped back with the
    /// frame's geometry.
    ///
    /// # Errors
    /// `ProfilePorts` when the outputs are not the profile's ports; `NonFiniteAnswer`, internal.
    pub fn answer(
        &self,
        outputs: &[&[u8]],
        geometry: &Geometry,
        thresholds: Thresholds,
    ) -> Result<Answer, TensorProcessorRefusal> {
        let candidates = match self.decoder {
            DecoderKind::YuNet => decode_yunet(outputs, self.fit.side, thresholds.score)?,
            DecoderKind::Scrfd => {
                crate::decode::decode_scrfd(outputs, self.fit.side, thresholds.score)?
            }
            DecoderKind::Yolo(spec) => {
                let &[output] = outputs else {
                    return Err(TensorProcessorRefusal::ProfilePorts {
                        port: 1,
                        mismatch: PortMismatch::Count,
                    });
                };
                crate::decode::decode_yolo(output, 8400, spec, thresholds.score)?
            }
            DecoderKind::Yolox(keep) => {
                let &[output] = outputs else {
                    return Err(TensorProcessorRefusal::ProfilePorts {
                        port: 1,
                        mismatch: PortMismatch::Count,
                    });
                };
                crate::decode::decode_yolox(output, self.fit.side, thresholds.score, keep)?
            }
            DecoderKind::Db(spec) => {
                let &[output] = outputs else {
                    return Err(TensorProcessorRefusal::ProfilePorts {
                        port: 1,
                        mismatch: PortMismatch::Count,
                    });
                };
                // text boxes are not suppressed: the boxes come in reading order
                let boxes = crate::db::decode_db(output, self.fit.side, thresholds.score, &spec)?;
                let count = boxes.len();
                return Ok(Answer {
                    detections: finish(&boxes, geometry)?,
                    candidates: count,
                    cut: 0,
                    thresholds,
                });
            }
            DecoderKind::Classes(classes) => {
                let &[output] = outputs else {
                    return Err(TensorProcessorRefusal::ProfilePorts {
                        port: 1,
                        mismatch: PortMismatch::Count,
                    });
                };
                // classes are not suppressed: every one at or above the threshold is answered, the likeliest first
                let ranked = crate::decode::decode_classes(
                    output,
                    classes,
                    self.fit.side,
                    thresholds.score,
                )?;
                let count = ranked.len();
                return Ok(Answer {
                    detections: finish(&ranked, geometry)?,
                    candidates: count,
                    cut: 0,
                    thresholds,
                });
            }
            DecoderKind::Palm(spec) => {
                crate::hand::decode_palm(outputs, self.fit.side, &spec, thresholds.score)?
            }
            DecoderKind::Hand(spec) => {
                // one hand at most: nothing to suppress
                let hand =
                    crate::hand::decode_hand(outputs, self.fit.side, &spec, thresholds.score)?;
                let count = hand.len();
                return Ok(Answer {
                    detections: finish(&hand, geometry)?,
                    candidates: count,
                    cut: 0,
                    thresholds,
                });
            }
            DecoderKind::CentrePose(spec) => {
                // one person at most: nothing to suppress
                let person = crate::centre_pose::decode_centre_pose(
                    outputs,
                    self.fit.side,
                    &spec,
                    thresholds.score,
                )?;
                let count = person.len();
                return Ok(Answer {
                    detections: finish(&person, geometry)?,
                    candidates: count,
                    cut: 0,
                    thresholds,
                });
            }
        };
        let count = candidates.len();
        let Suppressed { kept, cut } = nms(candidates, thresholds.iou, MAX_CANDIDATES);
        Ok(Answer {
            detections: finish(&kept, geometry)?,
            candidates: count,
            cut,
            thresholds,
        })
    }
}

/// The retained census file SHA-256 for the PP-OCRv5 mobile detector (`ilaylow/PP_OCRv5_mobile_onnx@f97b337b`).
const PPOCR_DET_SOURCE: [u8; 32] = [
    0x1e, 0xb7, 0xb4, 0xf7, 0xab, 0x65, 0x7e, 0xbd, 0x1c, 0x66, 0xd5, 0xf7, 0x9b, 0xca, 0x74, 0x97,
    0xf2, 0x97, 0x68, 0xa2, 0xe3, 0xc1, 0x5e, 0x52, 0xda, 0xec, 0xbb, 0xa1, 0xa8, 0xe4, 0xa0, 0x39,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const PPOCR_DET_BYTES: [u8; 32] = [
    0x3c, 0x36, 0x9c, 0xa8, 0x7e, 0x72, 0x06, 0x14, 0x13, 0xe1, 0xb1, 0x71, 0x97, 0xfd, 0x45, 0xd2,
    0xfc, 0x54, 0xec, 0x55, 0xea, 0xd0, 0x97, 0x56, 0x70, 0x40, 0xde, 0x88, 0x87, 0x24, 0x1b, 0x98,
];

/// The retained census file SHA-256 for scrfd.
const SCRFD_SOURCE: [u8; 32] = [
    0x5e, 0x44, 0x47, 0xf5, 0x02, 0x45, 0xbb, 0xd7, 0x96, 0x6b, 0xd6, 0xc0, 0xfa, 0x52, 0x93, 0x8c,
    0x61, 0x47, 0x4a, 0x04, 0xec, 0x7d, 0xef, 0x48, 0x75, 0x36, 0x68, 0xa9, 0xd8, 0xb4, 0xea, 0x3a,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const SCRFD_BYTES: [u8; 32] = [
    0x79, 0x6a, 0x50, 0x11, 0x94, 0xeb, 0xa0, 0x9a, 0x93, 0x28, 0x80, 0xdd, 0x72, 0x6f, 0x18, 0x07,
    0xda, 0x33, 0x70, 0xdc, 0x4c, 0x14, 0xe2, 0x0c, 0xd1, 0x66, 0xe1, 0x80, 0xae, 0x0d, 0x7f, 0x2f,
];

/// The retained census file SHA-256 for yolo-face.
const YOLO_FACE_SOURCE: [u8; 32] = [
    0x2d, 0xfe, 0x14, 0x17, 0x1f, 0x5b, 0x76, 0xa0, 0x5f, 0x9b, 0xcf, 0x0d, 0xac, 0x7f, 0x94, 0xb7,
    0xbf, 0xf4, 0x41, 0x6b, 0x1f, 0x29, 0xef, 0xf7, 0xc9, 0xef, 0x58, 0x30, 0xf5, 0x1c, 0x57, 0x19,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const YOLO_FACE_BYTES: [u8; 32] = [
    0x81, 0x1d, 0x1d, 0x85, 0x68, 0x55, 0xf9, 0xa1, 0x16, 0x5a, 0x3d, 0x87, 0x80, 0x22, 0x51, 0xb3,
    0xcd, 0x38, 0x84, 0x91, 0x74, 0xa5, 0x28, 0x4f, 0xdf, 0x6e, 0xd1, 0xee, 0x18, 0x84, 0xbe, 0x94,
];

/// The retained census file SHA-256 for yolo-pose.
const YOLO_POSE_SOURCE: [u8; 32] = [
    0x04, 0xf6, 0xd2, 0x41, 0x62, 0x66, 0xf2, 0xab, 0xa6, 0xc5, 0xba, 0x8b, 0x26, 0xde, 0x33, 0xed,
    0x9e, 0xba, 0x32, 0x79, 0xf9, 0x72, 0xac, 0x02, 0xe3, 0x3f, 0x9f, 0x13, 0x66, 0x54, 0x75, 0x86,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const YOLO_POSE_BYTES: [u8; 32] = [
    0xc4, 0x73, 0x68, 0xe1, 0xc3, 0xb0, 0x78, 0xb0, 0x1d, 0xb5, 0x53, 0xae, 0xdf, 0xcc, 0x47, 0x7a,
    0x46, 0xe9, 0xc8, 0x0e, 0x13, 0xed, 0x30, 0x61, 0x2e, 0x81, 0xcd, 0x3c, 0x41, 0xab, 0x67, 0xad,
];

/// The retained census file SHA-256 for yolox.
const YOLOX_SOURCE: [u8; 32] = [
    0x42, 0x7c, 0xc3, 0x66, 0xd3, 0x4e, 0x27, 0xff, 0x7a, 0x03, 0xe2, 0x89, 0x9b, 0x5e, 0x36, 0x71,
    0x42, 0x5c, 0x26, 0x2e, 0xa2, 0x29, 0x1f, 0x88, 0xbb, 0x94, 0x2b, 0xc1, 0xcc, 0x70, 0xb0, 0xf7,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const YOLOX_BYTES: [u8; 32] = [
    0xea, 0xb2, 0x13, 0xe9, 0x82, 0xb4, 0x37, 0xb0, 0x01, 0x07, 0x73, 0x7c, 0xe3, 0xa8, 0x25, 0x1b,
    0x54, 0x05, 0x8f, 0x5a, 0x6f, 0x85, 0x55, 0x55, 0x2c, 0x34, 0x9d, 0xf4, 0x8a, 0xc9, 0xbb, 0xe0,
];

/// SCRFD's static rank-two ports from the original buffalo_s ONNX capture.
const SCRFD_PORT_SPECS: [PortSpec; 9] = [
    PortSpec {
        name: "443",
        dims: &[12800, 1],
    },
    PortSpec {
        name: "468",
        dims: &[3200, 1],
    },
    PortSpec {
        name: "493",
        dims: &[800, 1],
    },
    PortSpec {
        name: "446",
        dims: &[12800, 4],
    },
    PortSpec {
        name: "471",
        dims: &[3200, 4],
    },
    PortSpec {
        name: "496",
        dims: &[800, 4],
    },
    PortSpec {
        name: "449",
        dims: &[12800, 10],
    },
    PortSpec {
        name: "474",
        dims: &[3200, 10],
    },
    PortSpec {
        name: "499",
        dims: &[800, 10],
    },
];

/// `scrfd-v1`, with exact census output ports and original file identity (§7, S4-17).
pub const SCRFD: Profile = Profile {
    name: "scrfd-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-scrfd/1",
        "nms/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::LetterboxCentred,
        side: 640,
        pad: 0,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 1.0,
        mean: [127.5; 3],
        std: [128.0; 3],
    },
    decoder: DecoderKind::Scrfd,
    score_threshold: 0.5,
    iou_threshold: 0.4,
    ports: &SCRFD_PORT_SPECS,
    fingerprints: &[SCRFD_SOURCE],
    byte_fingerprints: &[SCRFD_BYTES],
    cut: None,
};

/// `ppocr-det-v1` (ADR-0045 profile version 3; `decode-db` v1): rgb8, bgr8 or nv12; centred letterbox on a 960 canvas padded
/// with a mid grey; R G B, `(p / 255 - mean) / std` with ImageNet's mean and standard deviation; the DB post-processor
/// (`thresh 0.3`, `box_thresh 0.6`, `unclip_ratio 1.5`, `min_size 3`, `max_candidates 1000`). The graph's one output is the
/// probability map `fetch_name_0` of `[1, 1, 960, 960]`; the loaded file binds its three free input symbols to `1, 960, 960`.
pub const PPOCR_DET: Profile = Profile {
    name: "ppocr-det-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-db/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::LetterboxCentred,
        side: 960,
        pad: 124,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 255.0,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
    },
    decoder: DecoderKind::Db(crate::db::DbSpec::PPOCR),
    score_threshold: 0.6,
    iou_threshold: 0.0,
    ports: &[PortSpec {
        name: "fetch_name_0",
        dims: &[1, 1, 960, 960],
    }],
    fingerprints: &[PPOCR_DET_SOURCE],
    byte_fingerprints: &[PPOCR_DET_BYTES],
    cut: None,
};

/// `yolo-face-v1`, with exact census output ports and original file identity (§7, S4-17).
pub const YOLO_FACE: Profile = Profile {
    name: "yolo-face-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-yolo/1",
        "nms/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::LetterboxCentred,
        side: 640,
        pad: 114,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 1.0,
        mean: [0.0; 3],
        std: [255.0; 3],
    },
    decoder: DecoderKind::Yolo(crate::decode::YoloSpec {
        layout: crate::decode::YoloLayout::AttributesFirst,
        keypoints: 0,
        keypoint_minimum: None,
    }),
    score_threshold: 0.5,
    iou_threshold: 0.45,
    ports: &[PortSpec {
        name: "output0",
        dims: &[1, 5, 8400],
    }],
    fingerprints: &[YOLO_FACE_SOURCE],
    byte_fingerprints: &[YOLO_FACE_BYTES],
    cut: None,
};

/// `yolo-pose-v1`, with exact census output ports and original file identity (§7, S4-17).
pub const YOLO_POSE: Profile = Profile {
    name: "yolo-pose-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-yolo/1",
        "nms/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::LetterboxCentred,
        side: 640,
        pad: 114,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 1.0,
        mean: [0.0; 3],
        std: [255.0; 3],
    },
    decoder: DecoderKind::Yolo(crate::decode::YoloSpec {
        layout: crate::decode::YoloLayout::AttributesFirst,
        keypoints: 17,
        keypoint_minimum: Some(0.2),
    }),
    score_threshold: 0.35,
    iou_threshold: 0.45,
    ports: &[PortSpec {
        name: "output0",
        dims: &[1, 56, 8400],
    }],
    fingerprints: &[YOLO_POSE_SOURCE],
    byte_fingerprints: &[YOLO_POSE_BYTES],
    cut: None,
};

/// `yolox-v1`, with exact census output ports and original file identity (§7, S4-17).
pub const YOLOX: Profile = Profile {
    name: "yolox-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-yolox/1",
        "tenta-exp/1",
        "nms/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::LetterboxTopLeft,
        side: 416,
        pad: 114,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Bgr,
        divisor: 1.0,
        mean: [0.0; 3],
        std: [1.0; 3],
    },
    decoder: DecoderKind::Yolox(None),
    score_threshold: 0.35,
    iou_threshold: 0.45,
    ports: &[PortSpec {
        name: "output",
        dims: &[1, 3549, 85],
    }],
    fingerprints: &[YOLOX_SOURCE],
    byte_fingerprints: &[YOLOX_BYTES],
    cut: None,
};

/// The deployment's vehicle keep set: car, bus and truck share one output-label group.
pub const YOLOX_VEHICLES: [crate::decode::YoloClass; 3] = [
    crate::decode::YoloClass { class: 2, group: 1 },
    crate::decode::YoloClass { class: 5, group: 1 },
    crate::decode::YoloClass { class: 7, group: 1 },
];
/// The deployment's person keep set, in its own output-label group.
pub const YOLOX_PERSONS: [crate::decode::YoloClass; 1] =
    [crate::decode::YoloClass { class: 0, group: 2 }];
/// YOLOX with the vehicle deployment's keep set and default threshold 0.35 (§7).
pub const YOLOX_VEHICLES_PROFILE: Profile = Profile {
    decoder: DecoderKind::Yolox(Some(&YOLOX_VEHICLES)),
    ..YOLOX
};
/// YOLOX with the person deployment's keep set and default threshold 0.3 (§7).
pub const YOLOX_PERSONS_PROFILE: Profile = Profile {
    decoder: DecoderKind::Yolox(Some(&YOLOX_PERSONS)),
    score_threshold: 0.3,
    ..YOLOX
};

/// `enet_b0_8_best_afew.onnx`, the HSEmotion file of TentaFlow (`HSE-asavchenko/face-emotion-recognition`,
/// `models/affectnet_emotions/onnx`).
const HSEMOTION_SOURCE: [u8; 32] = [
    0x7a, 0xa2, 0xea, 0x31, 0xc1, 0x31, 0x1f, 0x4f, 0x8a, 0xa9, 0xd3, 0xfd, 0xb0, 0x85, 0xd4, 0x18,
    0xdd, 0x4e, 0x7a, 0x48, 0xc4, 0xb9, 0xed, 0x41, 0xdf, 0x8c, 0x04, 0x4f, 0x91, 0xd0, 0x21, 0x3f,
];

/// The SHA-256 of that file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const HSEMOTION_BYTES: [u8; 32] = [
    0x76, 0x03, 0x8a, 0x03, 0x6b, 0xfb, 0x14, 0xf6, 0x2e, 0x99, 0x16, 0xc0, 0x8e, 0xc1, 0xd0, 0xe2,
    0x39, 0xcc, 0x07, 0x7c, 0x48, 0x90, 0x55, 0xb7, 0xb5, 0xb7, 0x06, 0x35, 0x61, 0xb6, 0xcc, 0xca,
];

/// HSEmotion's one output: the scores of the eight AffectNet classes.
const HSEMOTION_PORT_SPECS: [PortSpec; 1] = [PortSpec {
    name: "output",
    dims: &[1, 8],
}];

/// The classes of `hsemotion-v1` in the order of the detection answer's `class`: the eight AffectNet emotions.
pub const HSEMOTION_CLASSES: [&str; 8] = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
];

/// `hsemotion-v1` (`decode-classes` v1): rgb8, bgr8 or nv12; the image (a face's crop) stretched to 224; R G B,
/// `(p / 255 - mean) / std` with ImageNet's mean and standard deviation; the softmax of the eight scores. The answer is one
/// detection a class at or above the score threshold (0 by default: every class), the likeliest first, its box the whole
/// image and its `class` an index of [`HSEMOTION_CLASSES`]. The loaded file binds its free batch symbol to 1.
pub const HSEMOTION: Profile = Profile {
    name: "hsemotion-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "decode-classes/1",
        "tenta-exp/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::Stretch,
        side: 224,
        pad: 0,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 255.0,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
    },
    decoder: DecoderKind::Classes(8),
    score_threshold: 0.0,
    iou_threshold: 1.0,
    ports: &HSEMOTION_PORT_SPECS,
    fingerprints: &[HSEMOTION_SOURCE],
    byte_fingerprints: &[HSEMOTION_BYTES],
    cut: None,
};

/// MoveNet lightning's export (`movenet_singlepose_lightning`, opset 11, `int32` `[1, 192, 192, 3]` in, `[1, 1, 17, 3]` out), the
/// file of TentaFlow's gesture pipeline.
const MOVENET_EXPORT: [u8; 32] = [
    0x1a, 0xd4, 0xf8, 0xd6, 0xc2, 0xf7, 0x76, 0xa9, 0x96, 0x7d, 0xb3, 0x99, 0x3c, 0x9c, 0xa7, 0x40,
    0xbc, 0x35, 0x01, 0x04, 0xf9, 0xd3, 0x7c, 0x15, 0x1d, 0xc1, 0x83, 0xfc, 0x29, 0xa4, 0x64, 0xad,
];

/// The SHA-256 of that export cut by [`MOVENET_CUT`].
const MOVENET_SOURCE: [u8; 32] = [
    0x50, 0x4f, 0xd8, 0x97, 0xea, 0x25, 0x93, 0x17, 0x04, 0x5d, 0x9a, 0x40, 0xbb, 0x2b, 0xe9, 0x1e,
    0xa9, 0xca, 0x74, 0xcf, 0xe0, 0x6d, 0xfd, 0xad, 0xcd, 0x40, 0x6a, 0x24, 0x3a, 0xc2, 0x98, 0x57,
];

/// The SHA-256 of the cut file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const MOVENET_BYTES: [u8; 32] = [
    0xa2, 0x6e, 0x3e, 0x9a, 0xda, 0xae, 0x51, 0xf0, 0xf3, 0x41, 0x8b, 0xac, 0xff, 0x80, 0x4a, 0x14,
    0x75, 0x87, 0x02, 0xce, 0xe4, 0x69, 0xbb, 0x73, 0x8a, 0xd3, 0x18, 0xc8, 0x5d, 0x13, 0x94, 0x46,
];

const MOVENET_PORT_SPECS: [PortSpec; 4] = [
    PortSpec {
        name: "StatefulPartitionedCall/truediv_2:0",
        dims: &[1, 48, 48, 1],
    },
    PortSpec {
        name: "StatefulPartitionedCall/Sigmoid:0",
        dims: &[1, 17, 48, 48],
    },
    PortSpec {
        name: "StatefulPartitionedCall/kpt_regress_0/conv2d_6/BiasAdd:0",
        dims: &[1, 34, 48, 48],
    },
    PortSpec {
        name: "StatefulPartitionedCall/kpt_offset_0/conv2d_7/BiasAdd:0",
        dims: &[1, 34, 48, 48],
    },
];

/// **MoveNet's cut**: the device is handed the network between the first convolution's input (the image normalised, planes first)
/// and the four maps of [`crate::centre_pose`]. Before it the export casts and normalises an `int32` image and moves its channels;
/// after it the export decodes (an `ArgMax` over a flattened map, `GatherND` by computed cells). Both are this profile's stages.
pub const MOVENET_CUT: crate::cut_graph::GraphCut = crate::cut_graph::GraphCut {
    sources: &[MOVENET_EXPORT],
    input: PortSpec {
        name: "StatefulPartitionedCall/center_net_mobile_net_v2fpn_feature_extractor/model_1/model/Conv1/Conv2D__7:0",
        dims: &[1, 3, 192, 192],
    },
    outputs: &MOVENET_PORT_SPECS,
};

/// `movenet-v1` (`decode-centre-pose` v1): rgb8, bgr8 or nv12; the image stretched to 192; R G B, `p / 127.5 - 1`; the export cut
/// by [`MOVENET_CUT`]; one person's seventeen keypoints (COCO order), a keypoint below 0.2 absent. The answer is one detection, or
/// none: its score the mean of the present keypoints' scores, its box their bounds.
pub const MOVENET: Profile = Profile {
    name: "movenet-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "graph-cut/1",
        "decode-centre-pose/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::Stretch,
        side: 192,
        pad: 0,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 127.5,
        mean: [1.0; 3],
        std: [1.0; 3],
    },
    decoder: DecoderKind::CentrePose(crate::centre_pose::CentrePoseSpec {
        grid: 48,
        keypoints: 17,
        reach: 1.8,
        keypoint_minimum: 0.2,
    }),
    score_threshold: 0.2,
    iou_threshold: 1.0,
    ports: &MOVENET_PORT_SPECS,
    fingerprints: &[MOVENET_SOURCE],
    byte_fingerprints: &[MOVENET_BYTES],
    cut: Some(&MOVENET_CUT),
};

/// MediaPipe's palm detector as the OpenCV zoo exports it (`palm_detection_mediapipe_2023feb.onnx`, float `[1, 192, 192, 3]` in), the
/// file of TentaFlow's gesture pipeline.
const PALM_EXPORT: [u8; 32] = [
    0x78, 0xff, 0x51, 0xc3, 0x84, 0x96, 0xb7, 0xfc, 0x8b, 0x8e, 0xbd, 0xb6, 0xcc, 0x8c, 0x1a, 0xbb,
    0x02, 0xfa, 0x6c, 0x38, 0x42, 0x7c, 0x68, 0x48, 0x25, 0x4c, 0xda, 0xba, 0x57, 0xfc, 0xce, 0x7c,
];

/// The SHA-256 of that export cut by [`PALM_CUT`].
const PALM_SOURCE: [u8; 32] = [
    0x73, 0x47, 0x3a, 0x77, 0xcd, 0x56, 0x1e, 0xb1, 0x52, 0xba, 0x9b, 0x00, 0xed, 0x7e, 0xa8, 0x0d,
    0x17, 0xd5, 0xb8, 0x8e, 0x59, 0x47, 0x5b, 0xbd, 0x7f, 0xc8, 0xc9, 0xd1, 0x8b, 0xc7, 0x82, 0x07,
];

/// The SHA-256 of the cut file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const PALM_BYTES: [u8; 32] = [
    0xc4, 0x2a, 0x91, 0xab, 0x9d, 0xbf, 0x84, 0x2b, 0xa0, 0xa6, 0xe7, 0x85, 0x96, 0xc4, 0x68, 0xb1,
    0xa5, 0x68, 0x1c, 0xe3, 0x86, 0x64, 0xf3, 0x80, 0xc8, 0xb6, 0xd1, 0xf5, 0x7c, 0xc7, 0xb9, 0x71,
];

const PALM_PORT_SPECS: [PortSpec; 2] = [
    PortSpec {
        name: "Identity",
        dims: &[1, 2016, 18],
    },
    PortSpec {
        name: "Identity_1",
        dims: &[1, 2016, 1],
    },
];

/// **The palm detector's cut**: the device is handed the network from the first convolution's input (the image normalised, planes
/// first) to the export's two outputs; the export's own first node, the transpose of an NHWC image, is the profile's stage.
pub const PALM_CUT: crate::cut_graph::GraphCut = crate::cut_graph::GraphCut {
    sources: &[PALM_EXPORT],
    input: PortSpec {
        name: "model_1/model/batch_normalization/FusedBatchNormV3;model_1/model/depthwise_conv2d_3/depthwise;model_1/model/conv2d/Conv2D1__60:0",
        dims: &[1, 3, 192, 192],
    },
    outputs: &PALM_PORT_SPECS,
};

/// `mediapipe-palm-v1` (`decode-palm` v1): rgb8, bgr8 or nv12; the image letterboxed to 192, centred, on black; R G B, `p / 255`; the
/// export cut by [`PALM_CUT`]; 2,016 anchors (stride 8, two a cell; stride 16, six a cell); a palm at a score of 0.5 or more, its box and
/// its seven keypoints (the wrist first, the middle finger's base third), suppressed at an IoU of 0.3.
pub const MEDIAPIPE_PALM: Profile = Profile {
    name: "mediapipe-palm-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "graph-cut/1",
        "decode-palm/1",
        "nms/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::LetterboxCentred,
        side: 192,
        pad: 0,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 255.0,
        mean: [0.0; 3],
        std: [1.0; 3],
    },
    decoder: DecoderKind::Palm(crate::hand::PalmSpec {
        layers: &[
            crate::hand::AnchorLayer {
                stride: 8,
                per_cell: 2,
            },
            crate::hand::AnchorLayer {
                stride: 16,
                per_cell: 6,
            },
        ],
        keypoints: 7,
    }),
    score_threshold: 0.5,
    iou_threshold: 0.3,
    ports: &PALM_PORT_SPECS,
    fingerprints: &[PALM_SOURCE],
    byte_fingerprints: &[PALM_BYTES],
    cut: Some(&PALM_CUT),
};

/// MediaPipe's hand landmark model as the OpenCV zoo exports it (`handpose_estimation_mediapipe_2023feb.onnx`, float
/// `[1, 224, 224, 3]` in), the file of TentaFlow's gesture pipeline.
const HAND_EXPORT: [u8; 32] = [
    0xdb, 0x08, 0x98, 0xae, 0x71, 0x7b, 0x76, 0xb0, 0x75, 0xd9, 0xbf, 0x56, 0x3a, 0xf3, 0x15, 0xb2,
    0x95, 0x62, 0xe1, 0x1f, 0x8d, 0xf5, 0x02, 0x7a, 0x1e, 0xf0, 0x7b, 0x02, 0xbe, 0xf6, 0xd8, 0x1c,
];

/// The SHA-256 of that export cut by [`HAND_CUT`].
const HAND_SOURCE: [u8; 32] = [
    0xba, 0x77, 0x3a, 0xc5, 0xb7, 0x74, 0x4b, 0xb2, 0x89, 0x86, 0x8a, 0xde, 0xf6, 0x99, 0x34, 0xfb,
    0x55, 0x94, 0xd8, 0x12, 0xa2, 0x83, 0xdc, 0x53, 0x3d, 0x31, 0x7d, 0x2e, 0xc4, 0x00, 0xb7, 0x15,
];

/// The SHA-256 of the cut file with the byte input ([`crate::byte_graph::with_byte_input`] with this profile's normalisation).
const HAND_BYTES: [u8; 32] = [
    0xb7, 0x1c, 0x24, 0x8e, 0x48, 0x15, 0x6c, 0x8d, 0xc9, 0x7b, 0x9d, 0x00, 0xb1, 0x06, 0x9b, 0xd5,
    0x91, 0x71, 0x55, 0x40, 0xa1, 0x36, 0x47, 0x7d, 0x60, 0x2f, 0x96, 0x25, 0x2f, 0xf3, 0xa0, 0xbf,
];

const HAND_PORT_SPECS: [PortSpec; 2] = [
    PortSpec {
        name: "Identity",
        dims: &[1, 63],
    },
    PortSpec {
        name: "Identity_1",
        dims: &[1, 1],
    },
];

/// **The hand landmark model's cut**: the device is handed the network from the first convolution's input (the image normalised, planes
/// first) to the keypoints and the presence; the export's transpose of an NHWC image is the profile's stage, and its handedness and
/// world keypoints, which TentaFlow does not read, are left out.
pub const HAND_CUT: crate::cut_graph::GraphCut = crate::cut_graph::GraphCut {
    sources: &[HAND_EXPORT],
    input: PortSpec {
        name: "model_1/model/re_lu/Relu6;model_1/model/batch_normalization/FusedBatchNormV3;model_1/model/batch_normalization_1/FusedBatchNormV3;model_1/model/depthwise_conv2d/depthwise;model_1/model/conv2d_9/Conv2D;model_1/model/conv2d/Conv2D__102:0",
        dims: &[1, 3, 224, 224],
    },
    outputs: &HAND_PORT_SPECS,
};

/// `mediapipe-hand-v1` (`decode-hand` v1): rgb8, bgr8 or nv12; the image (a crop around one hand, the fingers up) stretched to 224;
/// R G B, `p / 255`; the export cut by [`HAND_CUT`]; the hand's 21 keypoints (MediaPipe's order, the wrist first) when its presence is
/// 0.5 or more. The answer is one detection, or none: its score the presence, its box the keypoints' bounds.
pub const MEDIAPIPE_HAND: Profile = Profile {
    name: "mediapipe-hand-v1",
    stages: &[
        "nv12-rgb/1",
        "resize-q8/1",
        "fit/1",
        "normalise/1",
        "graph-cut/1",
        "decode-hand/1",
    ],
    accepts: [true; 3],
    fit: FitSpec {
        kind: FitKind::Stretch,
        side: 224,
        pad: 0,
    },
    normalise: NormaliseSpec {
        order: ChannelOrder::Rgb,
        divisor: 255.0,
        mean: [0.0; 3],
        std: [1.0; 3],
    },
    decoder: DecoderKind::Hand(crate::hand::HandSpec {
        keypoints: 21,
        values: 3,
    }),
    score_threshold: 0.5,
    iou_threshold: 1.0,
    ports: &HAND_PORT_SPECS,
    fingerprints: &[HAND_SOURCE],
    byte_fingerprints: &[HAND_BYTES],
    cut: Some(&HAND_CUT),
};

#[cfg(test)]
mod tests {
    use super::*;

    fn yunet_ports() -> Vec<(String, Vec<u64>)> {
        YUNET_PORT_SPECS
            .iter()
            .map(|p| (p.name.to_owned(), p.dims.to_vec()))
            .collect()
    }

    fn view(ports: &[(String, Vec<u64>)], element: PortElement) -> Vec<GraphPort<'_>> {
        ports
            .iter()
            .map(|(name, dims)| GraphPort {
                name,
                element,
                dims,
            })
            .collect()
    }

    #[test]
    fn yunet_ports_are_the_capture_order_at_side_640() {
        let ports = yunet_ports();
        assert_eq!(ports[0], ("cls_8".to_owned(), vec![1, 6400, 1]));
        assert_eq!(ports[5], ("obj_32".to_owned(), vec![1, 400, 1]));
        assert_eq!(ports[7], ("bbox_16".to_owned(), vec![1, 1600, 4]));
        assert_eq!(ports[11], ("kps_32".to_owned(), vec![1, 400, 10]));
        assert_eq!(YUNET.check_ports(&view(&ports, PortElement::F32)), Ok(()));
    }

    #[test]
    fn a_renamed_retyped_or_reshaped_port_is_refused_by_name() {
        let refused = |ports: &[GraphPort<'_>]| YUNET.check_ports(ports).unwrap_err();
        let mut ports = yunet_ports();
        ports[3].0 = "objectness_8".to_owned();
        assert_eq!(
            refused(&view(&ports, PortElement::F32)),
            TensorProcessorRefusal::ProfilePorts {
                port: 3,
                mismatch: PortMismatch::Name
            }
        );
        let ports = yunet_ports();
        assert_eq!(
            refused(&view(&ports, PortElement::Other)),
            TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: PortMismatch::Element
            }
        );
        let mut ports = yunet_ports();
        ports[10].1 = vec![1, 1600, 5];
        assert_eq!(
            refused(&view(&ports, PortElement::F32)),
            TensorProcessorRefusal::ProfilePorts {
                port: 10,
                mismatch: PortMismatch::Shape
            }
        );
        let ports = yunet_ports();
        assert_eq!(
            refused(&view(&ports[..11], PortElement::F32)),
            TensorProcessorRefusal::ProfilePorts {
                port: 12,
                mismatch: PortMismatch::Count
            }
        );
    }

    #[test]
    fn overrides_are_admitted_in_the_unit_interval_and_rounded_once() {
        let t = YUNET.thresholds(None, None).unwrap();
        assert_eq!((t.score(), t.iou()), (0.5, 0.3));
        let t = YUNET.thresholds(Some(0.35), Some(1.0)).unwrap();
        assert_eq!((t.score().to_bits(), t.iou()), (0x3EB3_3333, 1.0));
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert_eq!(
                YUNET.thresholds(Some(bad), None),
                Err(TensorProcessorRefusal::Override)
            );
            assert_eq!(
                YUNET.thresholds(None, Some(bad)),
                Err(TensorProcessorRefusal::Override)
            );
        }
    }

    #[test]
    fn the_profile_is_fixed_to_its_file() {
        assert!(YUNET.applies_to(&YUNET_2023MAR));
        let mut other = YUNET_2023MAR;
        other[31] ^= 1;
        assert!(!YUNET.applies_to(&other));
    }
}
