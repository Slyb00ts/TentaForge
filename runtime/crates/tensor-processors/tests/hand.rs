// =============================================================================
// File: hand.rs
// Description: `decode-palm` v1 and `decode-hand` v1 against restatements written from TentaFlow's own decode of the two MediaPipe exports, and their edges: thresholds, NaN, values that are not finite, shapes; the two profiles' constants.
// Example: cargo test -p tenta-tensor-processors --test hand
// =============================================================================

use tenta_tensor_processors::hand::{AnchorLayer, HandSpec, PalmSpec, decode_hand, decode_palm};
use tenta_tensor_processors::{
    CandidateKeypoint, CandidatePayload, DecoderKind, FitKind, MEDIAPIPE_HAND, MEDIAPIPE_PALM,
};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A deterministic list of `count` values in `[low, low + span)`.
fn noise(seed: u32, count: usize, low: f32, span: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            low + span * (state >> 8) as f32 / (1 << 24) as f32
        })
        .collect()
}

fn palm_spec() -> PalmSpec {
    let DecoderKind::Palm(spec) = MEDIAPIPE_PALM.decoder else {
        panic!("a palm decoder");
    };
    spec
}

/// The anchors' centres as TentaFlow's `palm_anchors` lists them (`vision/hands.rs`): a 24-cell grid of two anchors a cell, then a
/// 12-cell grid of six, row-major, a cell's anchors consecutive, each centre `(x + 0.5) / grid` of the 192 canvas; here in canvas
/// pixels as `(2x + 1) · 96 / grid`, exact.
fn tentaflow_anchors() -> Vec<(f64, f64)> {
    let mut anchors = Vec::new();
    for (grid, per_cell) in [(24_u32, 2), (12, 6)] {
        for y in 0..grid {
            for x in 0..grid {
                let centre = (
                    f64::from((2 * x + 1) * 96) / f64::from(grid),
                    f64::from((2 * y + 1) * 96) / f64::from(grid),
                );
                anchors.extend(std::iter::repeat_n(centre, per_cell));
            }
        }
    }
    anchors
}

/// TentaFlow's palm decode before suppression (`HandTracker::palms_in` on a region of the canvas's own side): the score the sigmoid of
/// the logit, kept at 0.5 or more; the centre the anchor plus the row's first two values, the size the next two; keypoint `k` the anchor
/// plus values `4 + 2k` and `5 + 2k`. Returns `(score, box, keypoints)` an anchor kept.
/// `(score, box, keypoints)` of a palm.
type Palm = (f32, [f64; 4], Vec<(f64, f64)>);

fn restated_palms(rows: &[f32], logits: &[f32], threshold: f32) -> Vec<Palm> {
    let mut palms = Vec::new();
    for (index, (ax, ay)) in tentaflow_anchors().into_iter().enumerate() {
        let logit = f64::from(logits[index]);
        let score = (1.0 / (1.0 + tenta_numerics::tenta_exp(-logit))) as f32;
        if score.is_nan() || score < threshold {
            continue;
        }
        let row: Vec<f64> = rows[index * 18..index * 18 + 18]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let (cx, cy) = (ax + row[0], ay + row[1]);
        let (w, h) = (row[2], row[3]);
        let keypoints = (0..7)
            .map(|k| (ax + row[4 + 2 * k], ay + row[5 + 2 * k]))
            .collect();
        palms.push((
            score,
            [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
            keypoints,
        ));
    }
    palms
}

fn keypoints_of(payload: &CandidatePayload) -> Vec<Option<CandidateKeypoint>> {
    match payload {
        CandidatePayload::Keypoints(points) => points.clone(),
        other => panic!("keypoints, not {other:?}"),
    }
}

/// **`decode-palm` is TentaFlow's decode of the export in the profile's arithmetic, bit for bit**: for sixteen sets of 2,016 rows and
/// logits, the kept anchors, their scores' bits, their boxes and their seven keypoints are the restatement's, in anchor order. The
/// restatement is TentaFlow's steps with the sigmoid and the places in binary64 (TentaFlow computes them in binary32), the definition.
///
/// Mutations: the anchors of a cell spread over cells; the grids in the other order; the width read as the height; the box's centre
/// taken as its corner; a keypoint's `x` and `y` exchanged; the threshold compared strictly: an assertion fails for each.
#[test]
fn the_palm_decode_is_tentaflows_bit_for_bit() {
    let spec = palm_spec();
    assert_eq!(spec.anchors(192), Some(2016));
    let mut kept = 0;
    for seed in 0..16 {
        let rows = noise(seed, 2016 * 18, -40.0, 80.0);
        let logits = noise(seed + 100, 2016, -6.0, 8.0);
        let decoded =
            decode_palm(&[&bytes(&rows), &bytes(&logits)], 192, &spec, 0.5).expect("a decode");
        let restated = restated_palms(&rows, &logits, 0.5);
        assert_eq!(decoded.len(), restated.len(), "seed {seed}");
        for (candidate, (score, bbox, keypoints)) in decoded.iter().zip(&restated) {
            assert_eq!(candidate.score.to_bits(), score.to_bits());
            assert_eq!(candidate.bbox, *bbox);
            assert_eq!(candidate.group, 0);
            let points: Vec<(f64, f64)> = keypoints_of(&candidate.payload)
                .into_iter()
                .map(|point| {
                    let point = point.expect("a finite keypoint");
                    assert_eq!(point.score, None);
                    (point.x, point.y)
                })
                .collect();
            assert_eq!(points, *keypoints);
        }
        kept += decoded.len();
    }
    assert!(kept > 1000, "the sets keep anchors of both grids");
    // a logit of zero is a score of exactly one half: kept at a threshold of one half
    let rows = vec![1.0_f32; 2016 * 18];
    let mut logits = vec![-50.0_f32; 2016];
    logits[0] = 0.0;
    logits[2015] = f32::NAN;
    let decoded =
        decode_palm(&[&bytes(&rows), &bytes(&logits)], 192, &spec, 0.5).expect("a decode");
    assert_eq!(decoded.len(), 1, "the half kept, the NaN dropped");
    assert_eq!(decoded[0].score, 0.5);
    assert_eq!(decoded[0].bbox, [4.5, 4.5, 5.5, 5.5]);
}

/// **A palm's values that are not finite**: a box corner that is not finite drops the anchor; a keypoint that is not finite is absent
/// from a palm whose box is finite.
///
/// Mutations: keep an anchor whose box is not finite; drop a palm for a keypoint: an assertion fails for each.
#[test]
fn a_palm_that_is_not_finite() {
    let spec = palm_spec();
    let mut rows = vec![2.0_f32; 2016 * 18];
    let mut logits = vec![-50.0_f32; 2016];
    logits[0] = 5.0;
    logits[1] = 5.0;
    rows[2] = f32::INFINITY;
    rows[18 + 4] = f32::NAN;
    let decoded =
        decode_palm(&[&bytes(&rows), &bytes(&logits)], 192, &spec, 0.5).expect("a decode");
    assert_eq!(decoded.len(), 1);
    let points = keypoints_of(&decoded[0].payload);
    assert_eq!(points.len(), 7);
    assert_eq!(points[0], None);
    assert!(points[1..].iter().all(Option::is_some));
}

/// **The palm detector's outputs of another shape are refused**: another count of outputs, a row list or a logit list one value short,
/// an invalid canvas, a spec with no anchor.
///
/// Mutation: no length check: an assertion fails.
#[test]
fn palm_outputs_of_another_shape_are_refused() {
    let spec = palm_spec();
    let rows = bytes(&vec![0.0; 2016 * 18]);
    let logits = bytes(&vec![0.0; 2016]);
    let rule = |outputs: &[&[u8]], side: u32, spec: &PalmSpec| {
        decode_palm(outputs, side, spec, 0.5)
            .map(|_| ())
            .map_err(|refusal| refusal.to_string())
    };
    assert_eq!(rule(&[&rows, &logits], 192, &spec), Ok(()));
    assert_eq!(
        rule(&[&rows], 192, &spec),
        Err("ProfilePorts: port 2 differs (Count)".to_owned())
    );
    assert_eq!(
        rule(&[&rows[..rows.len() - 4], &logits], 192, &spec),
        Err("ProfilePorts: port 0 differs (Shape)".to_owned())
    );
    assert_eq!(
        rule(&[&rows, &logits[..logits.len() - 4]], 192, &spec),
        Err("ProfilePorts: port 1 differs (Shape)".to_owned())
    );
    assert_eq!(
        rule(&[&rows, &logits], 0, &spec),
        Err("FrameExtent".to_owned())
    );
    let none = PalmSpec {
        layers: &[AnchorLayer {
            stride: 400,
            per_cell: 2,
        }],
        keypoints: 7,
    };
    assert!(rule(&[&rows, &logits], 192, &none).is_err());
}

const HAND: HandSpec = HandSpec {
    keypoints: 21,
    values: 3,
};

/// **`decode-hand` is TentaFlow's decode of the export**: the presence is the score; keypoint `k` is values `3k` and `3k + 1`, the
/// depth unread; the box their bounds. A presence below the threshold, or NaN, answers nothing.
///
/// Mutations: the presence compared strictly; a keypoint read at `2k`; the depth read as `y`; the bounds of the first keypoint alone:
/// an assertion fails for each.
#[test]
fn the_hand_decode_is_tentaflows() {
    for seed in 0..16 {
        let points = noise(seed, 63, -10.0, 240.0);
        let presence = 0.5_f32;
        let decoded = decode_hand(&[&bytes(&points), &bytes(&[presence])], 224, &HAND, 0.5)
            .expect("a decode");
        assert_eq!(decoded.len(), 1, "a presence of the threshold is kept");
        let hand = &decoded[0];
        assert_eq!(hand.score, presence);
        let keypoints = keypoints_of(&hand.payload);
        assert_eq!(keypoints.len(), 21);
        let mut bounds = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for (k, point) in keypoints.iter().enumerate() {
            let point = point.expect("a keypoint");
            assert_eq!(
                (point.x, point.y),
                (f64::from(points[3 * k]), f64::from(points[3 * k + 1]))
            );
            assert_eq!(point.score, None);
            bounds = [
                bounds[0].min(point.x),
                bounds[1].min(point.y),
                bounds[2].max(point.x),
                bounds[3].max(point.y),
            ];
        }
        assert_eq!(hand.bbox, bounds);
    }
    let points = bytes(&noise(7, 63, 0.0, 224.0));
    for presence in [0.499_f32, f32::NAN] {
        assert_eq!(
            decode_hand(&[&points, &bytes(&[presence])], 224, &HAND, 0.5).map(|c| c.len()),
            Ok(0),
            "{presence}"
        );
    }
    // the depth is never read: a depth that is no number answers the same hand
    let mut deep = noise(7, 63, 0.0, 224.0);
    deep[2] = f32::NAN;
    assert_eq!(
        decode_hand(&[&bytes(&deep), &bytes(&[0.9])], 224, &HAND, 0.5).map(|c| c.len()),
        Ok(1)
    );
}

/// **A hand that is not finite, and outputs of another shape, are refused**: a present hand with a keypoint that is not finite is
/// `NonFiniteAnswer`; another count of outputs, a short list of keypoints or of presence, and an invalid canvas are refused by name.
///
/// Mutation: no length check; a keypoint that is not finite answered: an assertion fails for each.
#[test]
fn hand_outputs_of_another_shape_are_refused() {
    let points = bytes(&noise(3, 63, 0.0, 224.0));
    let presence = bytes(&[0.9]);
    let rule = |outputs: &[&[u8]], side: u32| {
        decode_hand(outputs, side, &HAND, 0.5)
            .map(|_| ())
            .map_err(|refusal| refusal.to_string())
    };
    assert_eq!(rule(&[&points, &presence], 224), Ok(()));
    assert_eq!(
        rule(&[&points], 224),
        Err("ProfilePorts: port 2 differs (Count)".to_owned())
    );
    assert_eq!(
        rule(&[&points[..points.len() - 4], &presence], 224),
        Err("ProfilePorts: port 0 differs (Shape)".to_owned())
    );
    assert_eq!(
        rule(&[&points, &[]], 224),
        Err("ProfilePorts: port 1 differs (Shape)".to_owned())
    );
    assert_eq!(
        rule(&[&points, &presence], 0),
        Err("FrameExtent".to_owned())
    );
    let mut bad = noise(3, 63, 0.0, 224.0);
    bad[61] = f32::INFINITY;
    assert_eq!(
        rule(&[&bytes(&bad), &presence], 224),
        Err("NonFiniteAnswer".to_owned())
    );
}

/// **The two profiles state TentaFlow's constants**: the palm detector letterboxed to 192 on black, `p / 255`, 2,016 anchors of seven
/// keypoints, a score of 0.5 and suppression at 0.3; the hand landmarks stretched to 224, `p / 255`, 21 keypoints of three values, a
/// presence of 0.5; each reads its cut's outputs, its input the export's first convolution's input, planes first.
///
/// Mutation: another threshold, side, anchor layer or port order: an assertion fails.
#[test]
fn the_profiles_state_tentaflows_constants() {
    let spec = palm_spec();
    assert_eq!(
        spec.layers,
        [
            AnchorLayer {
                stride: 8,
                per_cell: 2
            },
            AnchorLayer {
                stride: 16,
                per_cell: 6
            }
        ]
    );
    assert_eq!(spec.keypoints, 7);
    for profile in [&MEDIAPIPE_PALM, &MEDIAPIPE_HAND] {
        assert_eq!(profile.normalise.divisor, 255.0);
        assert_eq!(profile.normalise.mean, [0.0; 3]);
        assert_eq!(profile.normalise.std, [1.0; 3]);
        assert_eq!(profile.fit.pad, 0);
        assert_eq!(profile.score_threshold, 0.5);
        let cut = profile.cut.expect("a cut");
        assert_eq!(
            profile.ports, cut.outputs,
            "the profile reads the cut's outputs"
        );
        let side = u64::from(profile.fit.side);
        assert_eq!(cut.input.dims, [1, 3, side, side]);
    }
    assert_eq!(
        (
            MEDIAPIPE_PALM.fit.kind,
            MEDIAPIPE_PALM.fit.side,
            MEDIAPIPE_PALM.iou_threshold
        ),
        (FitKind::LetterboxCentred, 192, 0.3)
    );
    assert_eq!(
        MEDIAPIPE_PALM
            .ports
            .iter()
            .map(|p| p.dims)
            .collect::<Vec<_>>(),
        [&[1, 2016, 18][..], &[1, 2016, 1]]
    );
    assert_eq!(
        (MEDIAPIPE_HAND.fit.kind, MEDIAPIPE_HAND.fit.side),
        (FitKind::Stretch, 224)
    );
    assert_eq!(MEDIAPIPE_HAND.decoder, DecoderKind::Hand(HAND));
    assert_eq!(
        MEDIAPIPE_HAND
            .ports
            .iter()
            .map(|p| p.dims)
            .collect::<Vec<_>>(),
        [&[1, 63][..], &[1, 1]]
    );
}

/// **The palm profile suppresses at an IoU of 0.3 and maps the canvas back to the image**: two palms whose boxes overlap by 0.3 or
/// more answer the likelier alone; a palm of a disjoint box stays; on a 384-pixel square image every coordinate is twice the canvas's.
///
/// Mutation: the profile's IoU at 1.0 (no suppression), or the answer read before suppression: an assertion fails.
#[test]
fn the_palm_profile_suppresses_and_maps_back() {
    let mut rows = vec![0.0_f32; 2016 * 18];
    let mut logits = vec![-50.0_f32; 2016];
    // anchors 0 and 1 share the first cell's centre (4, 4): boxes of 8 by 8, the second shifted by 2, an IoU of 0.6
    for (anchor, shift, logit) in [(0_usize, 0.0_f32, 3.0_f32), (1, 2.0, 2.0), (200, 0.0, 1.0)] {
        let row = &mut rows[anchor * 18..anchor * 18 + 18];
        row[0] = shift;
        row[2] = 8.0;
        row[3] = 8.0;
        logits[anchor] = logit;
    }
    let geometry =
        tenta_tensor_processors::geometry(384, 384, &MEDIAPIPE_PALM.fit).expect("a geometry");
    let thresholds = MEDIAPIPE_PALM
        .thresholds(None, None)
        .expect("the profile's thresholds");
    let answer = MEDIAPIPE_PALM
        .answer(&[&bytes(&rows), &bytes(&logits)], &geometry, thresholds)
        .expect("an answer");
    assert_eq!(answer.candidates, 3);
    assert_eq!(
        answer.detections.len(),
        2,
        "the second of the first cell suppressed"
    );
    let first = &answer.detections[0];
    assert_eq!(first.bbox, [0.0, 0.0, 16.0, 16.0]);
    assert!(answer.detections[1].score < first.score);
}
