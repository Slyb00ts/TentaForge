// =============================================================================
// File: centre_pose.rs
// Description: `decode-centre-pose` v1 against a restatement written from the export's nodes, and its edges: ties, absent keypoints, NaN, shapes.
// Example: cargo test -p tenta-tensor-processors --test centre_pose
// =============================================================================

use tenta_tensor_processors::centre_pose::{CentrePoseSpec, decode_centre_pose};
use tenta_tensor_processors::{CandidatePayload, MOVENET};

const SPEC: CentrePoseSpec = CentrePoseSpec {
    grid: 6,
    keypoints: 3,
    reach: 1.8,
    keypoint_minimum: 0.2,
};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A deterministic map of `count` values in `[low, low + span)`.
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

struct Maps {
    centre: Vec<f32>,
    heat: Vec<f32>,
    regress: Vec<f32>,
    offset: Vec<f32>,
}

fn maps(seed: u32, spec: &CentrePoseSpec) -> Maps {
    let cells = (spec.grid * spec.grid) as usize;
    let k = spec.keypoints as usize;
    Maps {
        centre: noise(seed, cells, 0.0, 0.05),
        // every other set's heatmaps stay low, so that some keypoints fall below the minimum
        heat: noise(
            seed + 1,
            k * cells,
            0.0,
            if seed.is_multiple_of(2) { 1.0 } else { 0.25 },
        ),
        regress: noise(seed + 2, 2 * k * cells, -3.0, 6.0),
        offset: noise(seed + 3, 2 * k * cells, -0.5, 1.0),
    }
}

/// The export's decode, node by node (MoveNet lightning, nodes 149 to 212): `ArgMax` of the centre map, the cell's row and column by
/// `floordiv` and `sub`, `GatherND` of the regressions there, `Sub` of each from the index grids, `Pow` 2, `Add`, `Sqrt`, `Add` the reach,
/// `Div` of the heatmap, `ArgMax`, `GatherND` of the offsets and the score, `Add`, `Mul` by `1 / grid`. Returns `(y, x, score)` a keypoint,
/// shares of the canvas, every keypoint whatever its score.
fn restated(m: &Maps, spec: &CentrePoseSpec) -> Vec<(f32, f32, f32)> {
    let g = spec.grid as usize;
    let cells = g * g;
    let argmax = |values: &[f32]| {
        let mut best = 0;
        for (i, v) in values.iter().enumerate() {
            if *v > values[best] {
                best = i;
            }
        }
        best
    };
    let centre = argmax(&m.centre);
    let (cy, cx) = (centre / g, centre - (centre / g) * g);
    let unit = 1.0_f32 / g as f32;
    (0..spec.keypoints as usize)
        .map(|k| {
            let ry = cy as f32 + m.regress[(2 * k) * cells + centre];
            let rx = cx as f32 + m.regress[(2 * k + 1) * cells + centre];
            let weighted: Vec<f32> = (0..cells)
                .map(|i| {
                    let sy = (i / g) as f32 - ry;
                    let sx = (i % g) as f32 - rx;
                    let pow_y = sy * sy;
                    let pow_x = sx * sx;
                    m.heat[k * cells + i] / ((pow_y + pow_x).sqrt() + spec.reach)
                })
                .collect();
            let cell = argmax(&weighted);
            let y = ((cell / g) as f32 + m.offset[(2 * k) * cells + cell]) * unit;
            let x = ((cell % g) as f32 + m.offset[(2 * k + 1) * cells + cell]) * unit;
            (y, x, m.heat[k * cells + cell])
        })
        .collect()
}

fn decode(
    m: &Maps,
    spec: &CentrePoseSpec,
    side: u32,
    threshold: f32,
) -> Vec<tenta_tensor_processors::Candidate> {
    let (a, b, c, d) = (
        bytes(&m.centre),
        bytes(&m.heat),
        bytes(&m.regress),
        bytes(&m.offset),
    );
    decode_centre_pose(&[&a, &b, &c, &d], side, spec, threshold).expect("four maps of the spec")
}

/// **The decode is the export's own nodes, bit for bit.**
///
/// Over 64 seeded sets of maps, each present keypoint's place is the restatement's share of the canvas times the canvas's side in
/// binary64, its score the heatmap's value at the picked cell; a keypoint whose score is below the minimum is absent and the others keep
/// their places in keypoint order; the candidate's score is the mean of the present scores summed in keypoint order in binary32, its box
/// their bounds.
///
/// Mutations: the regressions' two planes exchanged; the offsets' two planes exchanged; the reach added under the root; the heatmap
/// multiplied by the distance; the place divided by the grid in place of the product by its reciprocal; the centre picked from the
/// heatmap; the score read before the minimum is compared (an absent keypoint present); the mean over every keypoint: an assertion fails.
#[test]
fn the_decode_is_the_exports_nodes_bit_for_bit() {
    let side = 192;
    let mut absent = 0;
    for seed in 0..64 {
        let m = maps(seed, &SPEC);
        let want = restated(&m, &SPEC);
        let got = decode(&m, &SPEC, side, 0.0);
        let present: Vec<(usize, &(f32, f32, f32))> = want
            .iter()
            .enumerate()
            .filter(|(_, (_, _, s))| *s >= SPEC.keypoint_minimum)
            .collect();
        if present.is_empty() {
            assert!(got.is_empty(), "seed {seed}");
            continue;
        }
        let [person] = got.as_slice() else {
            panic!("seed {seed}: one person");
        };
        let CandidatePayload::Keypoints(points) = &person.payload else {
            panic!("keypoints");
        };
        assert_eq!(points.len(), SPEC.keypoints as usize);
        let mut sum = 0.0_f32;
        for (k, (y, x, score)) in want.iter().enumerate() {
            let point = points[k];
            if *score < SPEC.keypoint_minimum {
                assert!(point.is_none(), "seed {seed} keypoint {k} is absent");
                absent += 1;
                continue;
            }
            let point = point.expect("present");
            assert_eq!(
                point.x.to_bits(),
                (f64::from(*x) * f64::from(side)).to_bits(),
                "seed {seed} keypoint {k} x"
            );
            assert_eq!(
                point.y.to_bits(),
                (f64::from(*y) * f64::from(side)).to_bits(),
                "seed {seed} keypoint {k} y"
            );
            assert_eq!(point.score.map(f32::to_bits), Some(score.to_bits()));
            sum += score;
        }
        let mean = sum / present.len() as f32;
        assert_eq!(person.score.to_bits(), mean.to_bits(), "seed {seed} score");
        let xs = present
            .iter()
            .map(|(_, (_, x, _))| f64::from(*x) * f64::from(side));
        let ys = present
            .iter()
            .map(|(_, (y, _, _))| f64::from(*y) * f64::from(side));
        assert_eq!(person.bbox[0], xs.clone().fold(f64::INFINITY, f64::min));
        assert_eq!(person.bbox[2], xs.fold(f64::NEG_INFINITY, f64::max));
        assert_eq!(person.bbox[1], ys.clone().fold(f64::INFINITY, f64::min));
        assert_eq!(person.bbox[3], ys.fold(f64::NEG_INFINITY, f64::max));
    }
    assert!(absent > 0, "some keypoint fell below the minimum");
}

/// **A tie keeps the first cell, a value that is not a number is never the largest, and a threshold above the mean answers nobody.**
///
/// Two equal centre values: the first is the centre. A heatmap of NaN beside one number picks the number; a keypoint whose picked score
/// is NaN is absent. A score threshold above the person's mean answers no candidate, at the mean answers it.
///
/// Mutations: `>=` in the pick (the last of a tie); a NaN taken as the largest; the threshold compared with `>`: an assertion fails.
#[test]
fn ties_nan_and_the_threshold() {
    let spec = CentrePoseSpec {
        grid: 2,
        keypoints: 2,
        reach: 1.8,
        keypoint_minimum: 0.2,
    };
    let m = Maps {
        // cells 1 and 2 tie
        centre: vec![0.1, 0.5, 0.5, 0.2],
        // keypoint 0: NaN everywhere but cell 3; keypoint 1: NaN everywhere
        heat: vec![
            f32::NAN,
            f32::NAN,
            f32::NAN,
            0.75,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ],
        regress: vec![0.0; 16],
        offset: vec![0.0; 16],
    };
    let got = decode(&m, &spec, 100, 0.0);
    let [person] = got.as_slice() else {
        panic!("one person");
    };
    let CandidatePayload::Keypoints(points) = &person.payload else {
        panic!("keypoints");
    };
    let first = points[0].expect("keypoint 0 present");
    // cell 3 is (1, 1): one cell of two in each direction, half the canvas
    assert_eq!((first.x, first.y), (50.0, 50.0));
    assert!(points[1].is_none(), "a NaN score is absent");
    assert_eq!(person.score, 0.75);
    // the centre is cell 1 (row 0, column 1): with no regression a keypoint's own cell weighs most where its values are equal
    let flat = Maps {
        centre: vec![0.1, 0.5, 0.5, 0.2],
        heat: vec![0.5; 8],
        regress: vec![0.0; 16],
        offset: vec![0.0; 16],
    };
    let got = decode(&flat, &spec, 100, 0.0);
    let CandidatePayload::Keypoints(points) = &got[0].payload else {
        panic!("keypoints");
    };
    let point = points[0].expect("present");
    assert_eq!(
        (point.x, point.y),
        (50.0, 0.0),
        "the first of the tie, row 0 column 1"
    );
    assert!(decode(&flat, &spec, 100, 0.5).len() == 1, "at the mean");
    assert!(
        decode(&flat, &spec, 100, 0.500_001).is_empty(),
        "above the mean"
    );
}

/// **Maps of another shape, another count, or a spec with no cell are refused by the port; an invalid canvas by its extent.**
///
/// Mutation: drop a length check: an assertion fails.
#[test]
fn maps_of_another_shape_are_refused() {
    let m = maps(3, &SPEC);
    let (a, b, c, d) = (
        bytes(&m.centre),
        bytes(&m.heat),
        bytes(&m.regress),
        bytes(&m.offset),
    );
    let rule = |outputs: &[&[u8]], side: u32, spec: &CentrePoseSpec| {
        decode_centre_pose(outputs, side, spec, 0.0)
            .map(|_| ())
            .map_err(|refusal| refusal.to_string())
    };
    assert_eq!(rule(&[&a, &b, &c, &d], 192, &SPEC), Ok(()));
    assert_eq!(
        rule(&[&a, &b, &c], 192, &SPEC),
        Err("ProfilePorts: port 4 differs (Count)".to_owned())
    );
    for (port, short) in [0, 1, 2, 3].into_iter().zip([&a, &b, &c, &d]) {
        let mut outputs: Vec<&[u8]> = vec![&a, &b, &c, &d];
        let cut = &short[..short.len() - 4];
        outputs[port] = cut;
        assert_eq!(
            rule(&outputs, 192, &SPEC),
            Err(format!("ProfilePorts: port {port} differs (Shape)")),
            "port {port}"
        );
    }
    let empty = CentrePoseSpec { grid: 0, ..SPEC };
    assert!(rule(&[&a, &b, &c, &d], 192, &empty).is_err());
    let nobody = CentrePoseSpec {
        keypoints: 0,
        ..SPEC
    };
    assert!(rule(&[&a, &b, &c, &d], 192, &nobody).is_err());
    assert_eq!(
        rule(&[&a, &b, &c, &d], 0, &SPEC),
        Err("FrameExtent".to_owned())
    );
}

/// **MoveNet's profile states the export's constants**: a 48-cell grid of seventeen keypoints, the reach 1.8 and the minimum 0.2 as the
/// export's binary32 constants, and four ports of those maps in the cut's order.
///
/// Mutation: another reach, grid or port order: an assertion fails.
#[test]
fn movenet_states_the_exports_constants() {
    let tenta_tensor_processors::DecoderKind::CentrePose(spec) = MOVENET.decoder else {
        panic!("a centre-pose decoder");
    };
    assert_eq!((spec.grid, spec.keypoints), (48, 17));
    assert_eq!(spec.reach.to_bits(), 0x3fe6_6666, "the export's add_5/y");
    assert_eq!(spec.keypoint_minimum, 0.2);
    let cut = MOVENET.cut.expect("a cut");
    assert_eq!(
        MOVENET.ports, cut.outputs,
        "the profile reads the cut's outputs"
    );
    assert_eq!(
        MOVENET
            .ports
            .iter()
            .map(|port| port.dims)
            .collect::<Vec<_>>(),
        [
            &[1, 48, 48, 1][..],
            &[1, 17, 48, 48],
            &[1, 34, 48, 48],
            &[1, 34, 48, 48]
        ]
    );
    assert_eq!(
        cut.input.dims,
        [
            1,
            3,
            u64::from(MOVENET.fit.side),
            u64::from(MOVENET.fit.side)
        ]
    );
}
