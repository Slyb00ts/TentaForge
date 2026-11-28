// =============================================================================
// File: goldens.rs
// Description: The S4a processor controls against the independent oracle's goldens (TF-P02-080, corpus.md §2): S4-C1–C7, C13's frame rules, C15, C37, C38, C40 and C41 for the stages of this slice.
// Example: cargo test -p tenta-tensor-processors --test goldens
// =============================================================================

//! The goldens are `s4_oracle.py`'s, copied byte for byte into `tests/fixtures/s4` and pinned by
//! the packet's `MANIFEST.sha256`. Every input is regenerated here from its seed, as processors.md
//! §9 describes; no large tensor is committed. The remaining SCRFD, YOLO, YOLOX, CTC, dictionary and recognition-width lines
//! are checked by `s4b.rs`; this inventory assigns every line to its control.

mod common;

use common::*;
use std::collections::BTreeMap;
use tenta_numerics::{TENTA_EXP_COEFFICIENTS, tenta_exp};
use tenta_tensor_processors::{
    Candidate, CandidatePayload, ChannelOrder, ColourMatrix, ColourRange, FitKind, FitSpec, Frame,
    FrameFormat, Geometry, MAX_CANDIDATES, NormaliseSpec, Nv12Colour, YUNET, decode_yunet, finish,
    fit, nms, normalise, nv12_pixel, nv12_to_rgb, resize_q8,
};

/// The packet's recorded digests (README, "Goldens"; revision 4).
const S4_GOLDENS_SHA256: &str = "154c8ea2580ec3f66ff6223081cec39ecdf7ca46ecf68911638570b8a708c80a";
const F13_GOLDENS_SHA256: &str = "9e4d685f23ad7f1d945f6a297561fed780aabd401f6e89709adbb90c130b93e7";
/// `evidence/TF-P02-080/s4a-implementation-20261007/goldens/s4a-chain-goldens.txt`.
const CHAIN_GOLDENS_SHA256: &str =
    "a20b1f31dd1799988624e716c7876e57a33bda32ac4673a1274f868ee6fda254";

fn goldens() -> String {
    text("s4-goldens.txt")
}

fn lines_with<'a>(text: &'a str, prefix: &str) -> Vec<&'a str> {
    text.lines().filter(|l| l.starts_with(prefix)).collect()
}

/// The lines indented under the line `head` (an answer's first detections).
fn indented_after<'a>(text: &'a str, head: &str) -> Vec<&'a str> {
    text.lines()
        .skip_while(|l| *l != head)
        .skip(1)
        .take_while(|l| l.starts_with("  "))
        .map(str::trim_start)
        .collect()
}

fn rgb8(w: u32, h: u32, data: &[u8]) -> Frame<'_> {
    Frame::new(FrameFormat::Rgb8, w, h, data).expect("a valid frame")
}

const STRETCH_640: Geometry = Geometry::Stretch {
    w: 640,
    h: 640,
    side: 640,
};

/// Decodes YuNet outputs at a threshold, then NMS at 0.3 and the answer.
fn yunet_answer(heads: &Heads, geometry: &Geometry) -> Vec<tenta_tensor_processors::Detection> {
    let ports = port_bytes(heads);
    let views: Vec<&[u8]> = ports.iter().map(Vec::as_slice).collect();
    let candidates = decode_yunet(&views, 640, 0.5).expect("decoded");
    let kept = nms(candidates, 0.3, MAX_CANDIDATES).kept;
    let detections = finish(&kept, geometry).expect("finite");
    assert_clean(&detections);
    detections
}

// ---- the fixtures and the line inventory -------------------------------------------------------

#[test]
fn the_fixture_copies_are_the_packets_goldens() {
    let manifest = text("MANIFEST.sha256");
    let mut files = 0;
    for entry in manifest.lines() {
        let (digest, path) = entry.split_once("  ").expect("a manifest line");
        assert_eq!(sha(&fixture(path)), digest, "{path}");
        files += 1;
    }
    assert_eq!(files, 11);
    assert_eq!(sha(&fixture("s4-goldens.txt")), S4_GOLDENS_SHA256);
    assert_eq!(sha(&fixture("f13-goldens.txt")), F13_GOLDENS_SHA256);
    assert_eq!(sha(&fixture("s4a-chain-goldens.txt")), CHAIN_GOLDENS_SHA256);
}

#[test]
fn every_golden_line_belongs_to_a_checked_processor_control() {
    let text = goldens();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("  "))
    {
        let word = line.split_whitespace().next().expect("a word");
        let name = line.split_whitespace().nth(1).unwrap_or("");
        let slice = match word {
            "exp" | "exp-coeff" | "exp-sweep" | "resize" | "fit" | "nv12" | "nv12-pixel"
            | "pipeline" | "normalise" | "nms" => "s4a",
            "decode" if name == "yunet" => "s4a",
            "m3" if name.starts_with("yunet") || name.starts_with("fit") => "s4a",
            "m2" if name == "yunet" => "s4a",
            "refusal" if name.starts_with("frame") || name.starts_with("nv12") => "s4a",
            // The oracle's own accuracy observation: a correctly rounded exp needs 60-digit
            // arithmetic, which is the oracle's, not a property of this crate's bits.
            "exp-accuracy" => "oracle",
            _ => "s4b",
        };
        *counts.entry(slice).or_default() += 1;
    }
    // 30 exp (28 values, the coefficients, the sweep) + 14 resize + 32 fit + 44 nv12 + 32
    // pipeline and normalise + 9 nms + 2 decode + 2 m3 + 7 m2 + 7 refusals.
    assert_eq!(counts["s4a"], 179);
    assert_eq!(counts["oracle"], 1);
    // 7 decode + 6 m3 + 8 m2 (SCRFD, YOLO, YOLOX, CTC) + 13 ctc + 1 dictionary + 1 ctc-dictionary
    // + 1 rec-width + 3 refusals (CTC and the dictionary).
    assert_eq!(counts["s4b"], 40);
}

// ---- S4-C5: tenta-exp v1 -----------------------------------------------------------------------

#[test]
fn c5_tenta_exp_matches_its_coefficients_special_values_and_sweep() {
    let text = goldens();
    let coefficients: Vec<String> = TENTA_EXP_COEFFICIENTS
        .iter()
        .map(|c| format!("{:016x}", c.to_bits()))
        .collect();
    assert_eq!(
        lines_with(&text, "exp-coeff ")[0],
        format!("exp-coeff {}", coefficients.join(" "))
    );
    let specials = lines_with(&text, "exp ");
    assert_eq!(specials.len(), 28);
    for line in specials {
        let words: Vec<&str> = line.split_whitespace().collect();
        let x = f64::from_bits(u64::from_str_radix(words[1], 16).unwrap());
        assert_eq!(
            format!("{:016x}", tenta_exp(x).to_bits()),
            words[2],
            "{line}"
        );
    }
    let mut sweep: Vec<f64> = (0..2000)
        .map(|i| -40.0 + 80.0 * f64::from(i) / 1999.0)
        .collect();
    sweep.extend((0..2000).map(|i| f64::from(f32::from_bits(0x3F00_0000 + 997 * i))));
    let bytes: Vec<u8> = sweep
        .iter()
        .flat_map(|x| tenta_exp(*x).to_le_bytes())
        .collect();
    let line = lines_with(&text, "exp-sweep ")[0];
    assert_eq!(fields(line)["sha256"], sha(&bytes));
    assert_eq!(fields(line)["count"], "4000");
}

// ---- S4-C1: resize-q8 --------------------------------------------------------------------------

const RESIZE_CASES: [(usize, usize, usize, usize); 14] = [
    (1, 1, 1, 1),
    (1, 1, 5, 3),
    (2, 2, 1, 1),
    (7, 5, 3, 9),
    (13, 1, 7, 1),
    (1, 13, 1, 7),
    (16, 16, 16, 16),
    (31, 17, 64, 40),
    (640, 640, 640, 640),
    (320, 240, 640, 640),
    (641, 479, 640, 640),
    (1280, 720, 640, 640),
    (1920, 1080, 416, 416),
    (100, 300, 48, 144),
];

#[test]
fn c1_every_resize_case_equals_the_oracle() {
    let text = goldens();
    let lines = lines_with(&text, "resize ");
    assert_eq!(lines.len(), RESIZE_CASES.len());
    for (k, (&(sw, sh, dw, dh), line)) in RESIZE_CASES.iter().zip(lines).enumerate() {
        let source = frame_bytes(1000 + k as u64, sw * sh * 3);
        let out = resize_q8(&source, sw, sh, dw, dh).expect("resized");
        let expected = format!(
            "resize {k} {sw}x{sh}->{dw}x{dh} seed={} src_sha256={} out_sha256={} first={} last={}",
            1000 + k,
            sha(&source),
            sha(&out),
            hex(&out[..6.min(out.len())]),
            hex(&out[out.len().saturating_sub(6)..]),
        );
        assert_eq!(line, expected);
        if out.len() <= 4096 {
            assert_eq!(out, fixture(&format!("resize/case{k:02}.out")), "case {k}");
        }
    }
}

// ---- S4-C2: the fits ---------------------------------------------------------------------------

/// The geometry fields as the oracle prints them (`scale` by its binary32 bits).
fn geometry_words(g: &Geometry) -> String {
    match *g {
        Geometry::Stretch { w, h, side } => format!("w={w} h={h} side={side}"),
        Geometry::LetterboxCentred {
            w,
            h,
            side,
            scale,
            nw,
            nh,
            px,
            py,
        } => format!(
            "w={w} h={h} side={side} scale={:08x} nw={nw} nh={nh} px={px} py={py}",
            scale.to_bits()
        ),
        Geometry::LetterboxTopLeft { w, h, side, nw, nh } => {
            format!("w={w} h={h} side={side} nw={nw} nh={nh} px=0 py=0")
        }
    }
}

#[test]
fn c2_eight_frames_by_four_fits_equal_the_oracle() {
    let text = goldens();
    let mut lines = lines_with(&text, "fit ").into_iter();
    for (k, &(w, h)) in FIT_FRAMES.iter().enumerate() {
        let source = frame_bytes(2000 + k as u64, (w * h * 3) as usize);
        for (kind, mode, side, pad) in [
            (FitKind::Stretch, "stretch", 640, 0),
            (FitKind::LetterboxCentred, "letterbox-centred", 640, 0),
            (FitKind::LetterboxCentred, "letterbox-centred", 640, 114),
            (FitKind::LetterboxTopLeft, "letterbox-topleft", 416, 114),
        ] {
            let (canvas, g) = fit(&source, w, h, &FitSpec { kind, side, pad }).expect("fitted");
            let expected = format!(
                "fit {k} {w}x{h} {mode} side={side} pad={pad} {} canvas_sha256={}",
                geometry_words(&g),
                sha(&canvas)
            );
            assert_eq!(lines.next().expect("a line"), expected);
        }
    }
    assert!(lines.next().is_none());
}

// ---- S4-C3: nv12-rgb ---------------------------------------------------------------------------

const COLOURS: [(ColourMatrix, &str, ColourRange, &str); 4] = [
    (
        ColourMatrix::Bt601,
        "bt601",
        ColourRange::Limited,
        "limited",
    ),
    (ColourMatrix::Bt601, "bt601", ColourRange::Full, "full"),
    (
        ColourMatrix::Bt709,
        "bt709",
        ColourRange::Limited,
        "limited",
    ),
    (ColourMatrix::Bt709, "bt709", ColourRange::Full, "full"),
];

#[test]
fn c3_nv12_frames_and_corner_pixels_equal_the_oracle() {
    let text = goldens();
    let mut lines = lines_with(&text, "nv12 ").into_iter();
    for (k, (w, h)) in [(2_u32, 2_u32), (4, 6), (64, 48), (640, 360)]
        .into_iter()
        .enumerate()
    {
        let data = frame_bytes(3000 + k as u64, (w * h + w * h / 2) as usize);
        for (matrix, m, range, r) in COLOURS {
            let colour = Nv12Colour { matrix, range };
            let frame = Frame::new(FrameFormat::Nv12(colour), w, h, &data).expect("a frame");
            let rgb = nv12_to_rgb(&frame).expect("converted");
            let expected = format!(
                "nv12 {k} {w}x{h} {m} {r} out_sha256={} first={}",
                sha(&rgb),
                hex(&rgb[..6])
            );
            assert_eq!(lines.next().expect("a line"), expected);
        }
    }
    assert!(lines.next().is_none());
    let mut lines = lines_with(&text, "nv12-pixel ").into_iter();
    for (y, u, v) in [
        (16, 128, 128),
        (235, 128, 128),
        (0, 0, 0),
        (255, 255, 255),
        (128, 0, 255),
        (128, 255, 0),
        (81, 90, 240),
    ] {
        for (matrix, m, range, r) in COLOURS {
            let [pr, pg, pb] = nv12_pixel(y, u, v, Nv12Colour { matrix, range });
            let expected = format!("nv12-pixel {y} {u} {v} {m} {r} -> {pr} {pg} {pb}");
            assert_eq!(lines.next().expect("a line"), expected);
        }
    }
}

// ---- S4-C4: each profile's input tensor, and the two OCR normalisations ------------------------

#[test]
fn c4_every_input_pipeline_and_normalisation_equals_the_oracle() {
    let text = goldens();
    let mut lines = lines_with(&text, "pipeline ").into_iter();
    for (name, profile) in input_profiles() {
        for (k, &(w, h)) in FIT_FRAMES[..6].iter().enumerate() {
            let source = frame_bytes(4000 + k as u64, (w * h * 3) as usize);
            let prepared = profile.prepare(&rgb8(w, h, &source)).expect("prepared");
            let expected = format!(
                "pipeline {name} {k} {w}x{h} tensor_sha256={} first={}",
                sha(&prepared.tensor),
                hex(&prepared.tensor[..8])
            );
            assert_eq!(lines.next().expect("a line"), expected);
        }
    }
    assert!(lines.next().is_none());
    let source = frame_bytes(4100, 7 * 5 * 3);
    for (name, mean, std) in [
        (
            "ocr-det",
            [0.485_f32, 0.456, 0.406],
            [0.229_f32, 0.224, 0.225],
        ),
        ("ocr-rec", [0.5; 3], [0.5; 3]),
    ] {
        let spec = NormaliseSpec {
            divisor: 255.0,
            mean,
            std,
            order: ChannelOrder::Rgb,
        };
        let tensor = normalise(&source, ChannelOrder::Rgb, 7, 5, &spec).expect("normalised");
        assert_eq!(
            lines_with(&text, &format!("normalise {name} "))[0],
            format!("normalise {name} 7x5 tensor_sha256={}", sha(&tensor))
        );
        assert_eq!(tensor, fixture(&format!("normalise/{name}.out")));
    }
}

// ---- S4-C6: nms --------------------------------------------------------------------------------

fn indexed(score: f32, bbox: [f64; 4], group: u32, index: u32) -> Candidate {
    Candidate {
        score,
        bbox,
        group,
        payload: CandidatePayload::Class(index),
    }
}

fn kept_indices(kept: &[Candidate]) -> Vec<String> {
    kept.iter()
        .map(|c| match c.payload {
            CandidatePayload::Class(i) => i.to_string(),
            _ => unreachable!(),
        })
        .collect()
}

#[test]
#[allow(clippy::cast_possible_truncation)]
fn c6_the_hand_built_lists_and_the_6000_candidates_equal_the_oracle() {
    let text = goldens();
    let sq = [0.0, 0.0, 10.0, 10.0];
    type List = Vec<(f64, [f64; 4], u32)>;
    let cases: [(&str, f64, List); 8] = [
        (
            "tie_keeps_first",
            0.3,
            vec![
                (0.9, sq, 0),
                (0.9, [1.0, 0.0, 11.0, 10.0], 0),
                (0.5, [20.0, 0.0, 30.0, 10.0], 0),
            ],
        ),
        (
            "iou_exactly_threshold_suppresses",
            0.3,
            vec![(0.8, sq, 0), (0.7, [0.0, 0.0, 10.0, 3.0], 0)],
        ),
        (
            "iou_just_below_keeps",
            0.3,
            vec![(0.8, sq, 0), (0.7, [0.0, 0.0, 10.0, 2.9], 0)],
        ),
        (
            "nested_suppressed",
            0.45,
            vec![
                (0.6, [0.0, 0.0, 100.0, 100.0], 0),
                (0.95, [10.0, 10.0, 90.0, 90.0], 0),
            ],
        ),
        (
            "zero_area_never_suppresses",
            0.0,
            vec![
                (0.9, [5.0, 5.0, 5.0, 5.0], 0),
                (0.8, [5.0, 5.0, 5.0, 5.0], 0),
            ],
        ),
        (
            "threshold_zero_disjoint",
            0.0,
            vec![(0.9, sq, 0), (0.8, [10.0, 0.0, 20.0, 10.0], 0)],
        ),
        (
            "groups_do_not_suppress",
            0.3,
            vec![(0.9, sq, 0), (0.8, sq, 1), (0.7, sq, 0)],
        ),
        (
            "negative_scores_order",
            0.5,
            vec![
                (-1.0, sq, 0),
                (-0.5, [50.0, 0.0, 60.0, 10.0], 0),
                (-2.0, [0.5, 0.0, 10.5, 10.0], 0),
            ],
        ),
    ];
    for (name, threshold, list) in cases {
        let candidates = (0..)
            .zip(list)
            .map(|(i, (s, b, g))| indexed(s as f32, b, g, i))
            .collect();
        let kept = nms(candidates, threshold, MAX_CANDIDATES).kept;
        // `{:?}` prints a binary64 as Python's `repr` does here: `0.0`, `0.3`, `0.45`.
        let expected = format!(
            "nms {name} thr={threshold:?} kept={}",
            kept_indices(&kept).join(",")
        );
        assert_eq!(lines_with(&text, &format!("nms {name} "))[0], expected);
    }
    let raw = draws(5000, 6000 * 5);
    let candidates: Vec<Candidate> = (0..6000_u32)
        .zip(raw.as_chunks::<5>().0.iter())
        .map(|(i, z)| {
            let (x, y) = (unit(z[0]) * 600.0, unit(z[1]) * 600.0);
            let (w, h) = (4.0 + unit(z[2]) * 60.0, 4.0 + unit(z[3]) * 60.0);
            indexed(unit(z[4]) as f32, [x, y, x + w, y + h], 0, i)
        })
        .collect();
    let result = nms(candidates, 0.45, MAX_CANDIDATES);
    assert_eq!(result.cut, 1000);
    let kept = kept_indices(&result.kept);
    let expected = format!(
        "nms random6000 thr=0.45 cap={MAX_CANDIDATES} kept={} sha256={}",
        kept.len(),
        sha(kept.join(",").as_bytes())
    );
    assert_eq!(lines_with(&text, "nms random6000 ")[0], expected);
}

// ---- S4-C7: decode-yunet with NMS and the back-map ---------------------------------------------

#[test]
fn c7_seeded_yunet_heads_decode_to_the_oracles_detections() {
    let text = goldens();
    let frame = Geometry::Stretch {
        w: 1280,
        h: 720,
        side: 640,
    };
    for seed in [6001_u64, 6002] {
        let heads = heads_yunet(seed);
        let ports = port_bytes(&heads);
        let views: Vec<&[u8]> = ports.iter().map(Vec::as_slice).collect();
        let candidates = decode_yunet(&views, 640, 0.5).expect("decoded");
        let count = candidates.len();
        let detections = finish(&nms(candidates, 0.3, MAX_CANDIDATES).kept, &frame).expect("ok");
        assert_clean(&detections);
        let head = format!(
            "decode yunet seed={seed} frame=1280x720 candidates={count} detections={} sha256={}",
            detections.len(),
            digest(&detections)
        );
        assert_eq!(
            lines_with(&text, &format!("decode yunet seed={seed} "))[0],
            head
        );
        let first: Vec<String> = detections.iter().take(3).map(line).collect();
        assert_eq!(indented_after(&text, &head), first);
    }
}

// ---- S4-C37: the rules the revision-1 goldens did not pin --------------------------------------

#[test]
fn c37_the_yunet_score_is_compared_after_rounding() {
    let text = goldens();
    let mut heads = zero_yunet();
    let (c, o) = (f32::from_bits(0x3F7F_FFFE), f32::from_bits(0x3E80_0001));
    heads.get_mut("cls_8").unwrap()[0] = c;
    heads.get_mut("obj_8").unwrap()[0] = o;
    // The binary64 square root of the exact product is below 0.5; the binary32 score is 0.5.
    let exact = (f64::from(c) * f64::from(o)).sqrt();
    assert!(exact < 0.5);
    let detections = yunet_answer(&heads, &STRETCH_640);
    let head = format!(
        "m3 yunet-score-after-rounding binary64={:016x} detections={}",
        exact.to_bits(),
        detections.len()
    );
    assert_eq!(lines_with(&text, "m3 yunet-score-after-rounding ")[0], head);
    let all: Vec<String> = detections.iter().map(line).collect();
    assert_eq!(indented_after(&text, &head), all);
}

#[test]
fn c37_the_centred_letterbox_scale_is_binary32() {
    let text = goldens();
    let source = frame_bytes(2100, 5888 * 575 * 3);
    let spec = FitSpec {
        kind: FitKind::LetterboxCentred,
        side: 640,
        pad: 0,
    };
    let (canvas, g) = fit(&source, 5888, 575, &spec).expect("fitted");
    let Geometry::LetterboxCentred {
        scale,
        nw,
        nh,
        px,
        py,
        ..
    } = g
    else {
        unreachable!()
    };
    let expected = format!(
        "m3 fit-scale-binary32 5888x575 scale={:08x} nw={nw} nh={nh} px={px} py={py} canvas_sha256={}",
        scale.to_bits(),
        sha(&canvas)
    );
    assert_eq!(lines_with(&text, "m3 fit-scale-binary32 ")[0], expected);
}

// ---- S4-C38 and C41: hostile YuNet outputs; nothing non-finite reaches an answer ---------------

fn yunet_cell(bbox: [f32; 4], kps: [f32; 10]) -> Heads {
    let mut heads = zero_yunet();
    heads.get_mut("cls_8").unwrap()[0] = 1.0;
    heads.get_mut("obj_8").unwrap()[0] = 1.0;
    heads.get_mut("bbox_8").unwrap()[..4].copy_from_slice(&bbox);
    heads.get_mut("kps_8").unwrap()[..10].copy_from_slice(&kps);
    heads
}

#[test]
#[allow(clippy::cast_possible_truncation)]
fn c38_c41_every_hostile_yunet_output_gives_the_golden_answer() {
    let text = goldens();
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let zero = [0.0_f32; 10];
    let mut infinite = zero_yunet();
    infinite.get_mut("cls_8").unwrap()[0] = inf;
    infinite.get_mut("obj_8").unwrap()[0] = inf;
    let landmark = |v: f64| {
        let mut kps = zero;
        kps[0] = v as f32;
        yunet_cell([0.0; 4], kps)
    };
    let big_frame = Geometry::Stretch {
        w: 16384,
        h: 4096,
        side: 640,
    };
    let cases: Vec<(&str, Heads, Geometry)> = vec![
        (
            "inf-minus-inf-corner",
            yunet_cell([inf, 0.0, inf, 0.0], zero),
            STRETCH_640,
        ),
        (
            "huge-finite-width-clamped",
            yunet_cell([0.0, 0.0, 100.0, 0.0], zero),
            STRETCH_640,
        ),
        (
            "exp-overflow-dropped",
            yunet_cell([0.0, 0.0, 800.0, 0.0], zero),
            STRETCH_640,
        ),
        (
            "inf-landmark-absent",
            yunet_cell([0.0; 4], [inf, 0.0, nan, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            STRETCH_640,
        ),
        ("landmark-3e38-clamped", landmark(3e38), STRETCH_640),
        (
            "landmark-1e37-frame-16384x4096-clamped",
            landmark(1e37),
            big_frame,
        ),
        ("infinite-cls-obj-clamped-and-kept", infinite, STRETCH_640),
    ];
    for (name, heads, geometry) in cases {
        let detections = yunet_answer(&heads, &geometry);
        let head = format!("m2 yunet {name} detections={}", detections.len());
        assert_eq!(lines_with(&text, &format!("m2 yunet {name} "))[0], head);
        let all: Vec<String> = detections.iter().map(line).collect();
        assert_eq!(indented_after(&text, &head), all, "{name}");
    }
}

// ---- S4-C13: the frame refusals ----------------------------------------------------------------

#[test]
fn c13_every_frame_refusal_names_its_rule() {
    let text = goldens();
    let nv12 = FrameFormat::Nv12(Nv12Colour {
        matrix: ColourMatrix::Bt709,
        range: ColourRange::Limited,
    });
    let over = vec![0_u8; 16385 * 3];
    let cases: [(&str, FrameFormat, u32, u32, &[u8]); 7] = [
        ("frame_zero_width", FrameFormat::Rgb8, 0, 5, &[]),
        ("frame_side_over_cap", FrameFormat::Rgb8, 16385, 1, &over),
        ("frame_pixels_over_cap", FrameFormat::Rgb8, 16384, 4097, &[]),
        ("frame_length_short", FrameFormat::Rgb8, 2, 2, &[0; 11]),
        ("frame_length_long", FrameFormat::Rgb8, 2, 2, &[0; 13]),
        ("nv12_odd_width", nv12, 3, 2, &[0; 9]),
        ("nv12_length", nv12, 2, 2, &[0; 5]),
    ];
    for (name, format, w, h, data) in cases {
        let rule = Frame::new(format, w, h, data).expect_err("refused").rule();
        assert_eq!(
            lines_with(&text, &format!("refusal {name} "))[0],
            format!("refusal {name} -> {rule}")
        );
    }
    // A profile refuses a format it does not accept.
    let only_rgb = tenta_tensor_processors::Profile {
        accepts: [true, false, false],
        ..YUNET
    };
    let data = [0_u8; 12];
    let frame = Frame::new(FrameFormat::Bgr8, 2, 2, &data).unwrap();
    assert_eq!(
        only_rgb.prepare(&frame).map(|_| ()),
        Err(tenta_tensor_processors::TensorProcessorRefusal::FrameFormat)
    );
}

// ---- S4-C15: layer 1 ---------------------------------------------------------------------------

#[test]
fn c15_every_processor_gives_the_same_bytes_twice_and_on_another_thread() {
    let source = frame_bytes(4004, 1280 * 720 * 3);
    let nv12_data = frame_bytes(3003, 640 * 360 + 640 * 180);
    let run = |source: &[u8], nv12_data: &[u8]| {
        let mut out = Vec::new();
        for format in [FrameFormat::Rgb8, FrameFormat::Bgr8] {
            let frame = Frame::new(format, 1280, 720, source).unwrap();
            out.push(YUNET.prepare(&frame).unwrap().tensor);
        }
        let colour = Nv12Colour {
            matrix: ColourMatrix::Bt709,
            range: ColourRange::Limited,
        };
        let frame = Frame::new(FrameFormat::Nv12(colour), 640, 360, nv12_data).unwrap();
        out.push(YUNET.prepare(&frame).unwrap().tensor);
        let heads = heads_yunet(6001);
        let ports = port_bytes(&heads);
        let views: Vec<&[u8]> = ports.iter().map(Vec::as_slice).collect();
        let thresholds = YUNET.thresholds(Some(0.0), None).unwrap();
        let answer = YUNET.answer(&views, &STRETCH_640, thresholds).unwrap();
        assert_eq!((answer.candidates, answer.cut), (8400, 3400));
        out.push(
            answer
                .detections
                .iter()
                .map(line)
                .collect::<Vec<_>>()
                .join("\n")
                .into_bytes(),
        );
        out
    };
    let first = run(&source, &nv12_data);
    assert_eq!(run(&source, &nv12_data), first);
    let (s, n) = (source.clone(), nv12_data.clone());
    let other = std::thread::spawn(move || run(&s, &n)).join().unwrap();
    assert_eq!(other, first);
}

// ---- S4-C40: F13, the 320 input tensors and the YuNet head sets --------------------------------

#[test]
fn c40_f13_frames_through_every_input_half_and_yunet_head_sets_equal_the_committed_digests() {
    let f13 = text("f13-goldens.txt");
    let mut lines = lines_with(&f13, "f13 ").into_iter();
    let colour = Nv12Colour {
        matrix: ColourMatrix::Bt709,
        range: ColourRange::Limited,
    };
    for (pi, (name, profile)) in input_profiles().into_iter().enumerate() {
        for k in 0..64_u64 {
            let seed = 9000 + 100 * pi as u64 + k;
            let z = draws(seed, 2);
            let (mut w, mut h) = ((1 + z[0] % 700) as u32, (1 + z[1] % 700) as u32);
            let (format, label) = match k % 4 {
                0 | 1 => (FrameFormat::Rgb8, "rgb8"),
                2 => (FrameFormat::Bgr8, "bgr8"),
                _ => {
                    w += w % 2;
                    h += h % 2;
                    (FrameFormat::Nv12(colour), "nv12")
                }
            };
            let length = tenta_tensor_processors::frame_length(format, w, h).unwrap() as usize;
            let data = frame_bytes(seed, length);
            let frame = Frame::new(format, w, h, &data).unwrap();
            let tensor = profile.prepare(&frame).unwrap().tensor;
            let expected = format!(
                "f13 {name} {k} {label} {w}x{h} seed={seed} tensor_sha256={}",
                sha(&tensor)
            );
            assert_eq!(lines.next().expect("a line"), expected);
        }
    }
    assert!(lines.next().is_none());
    // The YuNet decoder's eight hostile head sets: about one value in 64 replaced by NaN, +∞, −∞.
    let frame = Geometry::Stretch {
        w: 1280,
        h: 720,
        side: 640,
    };
    for k in 0..8_u64 {
        let mut heads = heads_yunet(9500 + k);
        for (key, values) in &mut heads {
            let seed = 9550 + k + key.len() as u64;
            let mixed = draws(seed, values.len());
            for (v, z) in values.iter_mut().zip(mixed) {
                if z % 64 == 0 {
                    *v = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][((z >> 8) % 3) as usize];
                }
            }
        }
        let ports = port_bytes(&heads);
        let views: Vec<&[u8]> = ports.iter().map(Vec::as_slice).collect();
        let candidates = decode_yunet(&views, 640, 0.5).unwrap();
        let detections = finish(&nms(candidates, 0.3, MAX_CANDIDATES).kept, &frame).unwrap();
        assert_clean(&detections);
        let expected = format!(
            "f13-decode yunet {k} detections={} sha256={}",
            detections.len(),
            digest(&detections)
        );
        assert_eq!(
            lines_with(&f13, &format!("f13-decode yunet {k} "))[0],
            expected
        );
    }
}
