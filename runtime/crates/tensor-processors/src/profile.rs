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
use crate::graph_classes::GRAPH_CLASSES;
use crate::structure::{GraphClass, GraphStructure, listed_digest, recognise};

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
    /// **The class of the export this profile serves** (ADR-0070 extended to `onnx-graph`): a graph of the class, whatever its
    /// weights, names and node order, is this profile's export ([`crate::graph_classes::GRAPH_CLASSES`]); any other ONNX file
    /// runs raw.
    pub class: GraphClass,
    /// The cut the export is loaded with ([`crate::cut_graph::with_cut`]; ADR-0045 amendment of 2026-12-01, the graph cut): the
    /// export's own input stage and decode are this profile's stages. `None` for an export loaded as it is.
    pub cut: Option<&'static crate::cut_graph::GraphCut>,
    /// The structure digest of the export as [`Self::cut`] leaves it, the file the profile is loaded as; `None` with no cut.
    pub cut_structure: Option<[u8; 32]>,
    /// The structure digest of that file loaded with a byte input ([`crate::byte_graph::with_byte_input`] with
    /// [`Self::normalise`]; ADR-0045 amendment of 2026-11-30): the same model fed the canvas's bytes, so the same profile.
    /// `None` where no export of the class was listed with it: the profile is then loaded with a tensor input.
    pub byte_structure: Option<[u8; 32]>,
}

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
    class: GraphClass {
        family: "yunet",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "49e2218227792b61ac4f40a1c7ef7185e398cfc365df0fd544691d337cc0a433",
    )),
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

/// **What a graph file is to a detector profile** (ADR-0070 extended to `onnx-graph`): a file is recognised by its structure,
/// never by its bytes' checksum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// A graph of the profile's class: loaded cut where the profile has a cut, with a byte input where a backend's row says so.
    Export,
    /// The export as the profile's cut leaves it ([`Profile::cut_structure`]).
    Cut,
    /// The file loaded with a byte input ([`Profile::byte_structure`]): its input is the canvas's bytes
    /// ([`InputElement::Byte`]), which its own first nodes normalise.
    Bytes,
}

/// **A detector profile and what a graph is to it.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profiled {
    pub profile: &'static Profile,
    pub form: Form,
}

/// **The profile of `profiles` a graph of `structure` is served by, and what the graph is to it**: the first that lists the
/// graph's class or one of its forms. `None` for a graph none lists: it runs raw.
#[must_use]
pub fn served_by(structure: &GraphStructure, profiles: &[&'static Profile]) -> Option<Profiled> {
    let class = recognise(structure, GRAPH_CLASSES).ok();
    let digest = structure.digest();
    profiles.iter().find_map(|profile| {
        profile
            .form_of(class, &digest)
            .map(|form| Profiled { profile, form })
    })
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

    /// **What the graph of `class` (where it is of one) and structure digest `digest` is to this profile**: its export, the
    /// export cut, or the file loaded with a byte input; `None` for a graph that is none of them.
    #[must_use]
    pub fn form_of(&self, class: Option<GraphClass>, digest: &[u8; 32]) -> Option<Form> {
        if class == Some(self.class) {
            Some(Form::Export)
        } else if self.cut_structure.as_ref() == Some(digest) {
            Some(Form::Cut)
        } else if self.byte_structure.as_ref() == Some(digest) {
            Some(Form::Bytes)
        } else {
            None
        }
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
    class: GraphClass {
        family: "scrfd",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "f1938df2d538be359fa64ef35cc1d495aa1f3a4147f8b821af656ec3960f8c43",
    )),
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
    class: GraphClass {
        family: "ppocr-det",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "c29dfd989281ff5a41e03ff0ac4f4f9373f826d60548b66ba76c674bf6376bcb",
    )),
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
    class: GraphClass {
        family: "yolo-face",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "d262b2b56a68bf23be82136e1e575e8ad4ed4f0e5f727cb7e36f2bebf051a239",
    )),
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
    class: GraphClass {
        family: "yolo-pose",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "4b67a62e4cb03ab7be093632fcb8221dbad102b2431e720cad0b74c3e95fec37",
    )),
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
    class: GraphClass {
        family: "yolox",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "f1665f63735ebfe6cac337336537952488efee841be0250d8aa28c11c3eda16b",
    )),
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
    class: GraphClass {
        family: "hsemotion",
        revision: 1,
    },
    cut_structure: None,
    byte_structure: Some(listed_digest(
        "0b5ff9787504c74adcfdc52d43379094f4c5b8f0c2cd273f2741f92d5a69830c",
    )),
    cut: None,
};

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
    class: GraphClass {
        family: "movenet",
        revision: 1,
    },
    cut_structure: Some(listed_digest(
        "0a04acedc800adfaf67e1e0feb302b32f6c4fab453f87f0d69508b7721a13f9e",
    )),
    byte_structure: Some(listed_digest(
        "5fd0fa546157efedeb799d8ebd71a71d15fa7b9260da065a47a44410df887ff7",
    )),
    cut: Some(&MOVENET_CUT),
};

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
    class: GraphClass {
        family: "palm",
        revision: 1,
    },
    cut_structure: Some(listed_digest(
        "8586d068d337465e4d1db476503a290bd635e4f3b28f283f34c09e01d67d9123",
    )),
    byte_structure: Some(listed_digest(
        "cadf46ae655a3040b4e747d3910b3e58c9de918a05fb62436de4c9f6c2971933",
    )),
    cut: Some(&PALM_CUT),
};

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
    class: GraphClass {
        family: "hand",
        revision: 1,
    },
    cut_structure: Some(listed_digest(
        "0413759911769cac5a39b3fbbe1bfba7238853b37e2641267625eb7fcc9d3f4c",
    )),
    byte_structure: Some(listed_digest(
        "6b2b1516546431857d2e7c096651f8ab7506a8a694ca6bda038618e5166e24ae",
    )),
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
    fn a_profile_names_its_class_and_its_forms() {
        let digest = [7; 32];
        assert_eq!(
            YUNET.form_of(Some(YUNET.class), &digest),
            Some(Form::Export)
        );
        assert_eq!(YUNET.form_of(None, &digest), None);
        let other = GraphClass {
            family: "yunet",
            revision: 2,
        };
        assert_eq!(YUNET.form_of(Some(other), &digest), None);
        let listed = Profile {
            cut_structure: Some([1; 32]),
            byte_structure: Some([2; 32]),
            ..YUNET
        };
        assert_eq!(listed.form_of(None, &[1; 32]), Some(Form::Cut));
        assert_eq!(listed.form_of(None, &[2; 32]), Some(Form::Bytes));
        assert_eq!(listed.form_of(None, &[3; 32]), None);
    }
}
