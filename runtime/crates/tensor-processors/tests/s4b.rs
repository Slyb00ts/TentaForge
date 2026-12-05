// =============================================================================
// File: s4b.rs
// Description: S4b decoder, dictionary, CTC and output-profile controls against the unchanged independent S4 goldens, including hostile outputs and repeatability.
// Example: cargo test -p tenta-tensor-processors --test s4b
// =============================================================================

mod common;

use common::*;
use tenta_tensor_processors::*;

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn ports(values: &[Vec<f32>]) -> Vec<Vec<u8>> {
    values.iter().map(|v| bytes(v)).collect()
}
fn scrfd_values(seed: u64) -> Vec<Vec<f32>> {
    let mut draws = draws(seed, 16800 * 15).into_iter();
    let mut ports = vec![Vec::new(); 9];
    for (i, stride) in [8, 16, 32].into_iter().enumerate() {
        let n = 2 * (640 / stride) * (640 / stride);
        ports[i] = (0..n)
            .map(|_| unit(draws.next().unwrap()).powf(4.0) as f32)
            .collect();
        ports[i + 3] = (0..4 * n)
            .map(|_| ((draws.next().unwrap() >> 40) as f64 / 2097152.0) as f32)
            .collect();
        ports[i + 6] = (0..10 * n)
            .map(|_| centred(draws.next().unwrap(), 21) as f32)
            .collect();
    }
    ports
}
fn zero_scrfd() -> Vec<Vec<f32>> {
    SCRFD
        .ports
        .iter()
        .enumerate()
        .map(|(i, p)| {
            vec![
                if (3..6).contains(&i) { 1.0 } else { 0.0 };
                p.dims.iter().product::<u64>() as usize
            ]
        })
        .collect()
}
fn yolo_values(seed: u64, attrs: usize, anchors: usize, layout: YoloLayout) -> Vec<f32> {
    let values: Vec<f32> = draws(seed, attrs * anchors)
        .into_iter()
        .enumerate()
        .map(|(i, z)| {
            let a = i / anchors;
            let value = unit(z);
            match a {
                0 | 1 => (value * 640.0) as f32,
                2 | 3 => (value * 120.0 + 4.0) as f32,
                _ => value.powf(6.0) as f32,
            }
        })
        .collect();
    if layout == YoloLayout::AttributesFirst {
        return values;
    }
    (0..anchors)
        .flat_map(|n| (0..attrs).map(move |a| (a, n)))
        .map(|(a, n)| values[a * anchors + n])
        .collect()
}
fn yolox_values(seed: u64) -> Vec<f32> {
    draws(seed, 3549 * 85)
        .into_iter()
        .enumerate()
        .map(|(i, z)| match i % 85 {
            0 | 1 => unit(z) as f32,
            2 | 3 => centred(z, 22) as f32,
            _ => unit(z).powf(3.0) as f32,
        })
        .collect()
}
fn yolo_rows(attrs: usize, rows: &[Vec<f32>]) -> Vec<u8> {
    bytes(
        &(0..attrs)
            .flat_map(|a| {
                rows.iter()
                    .map(move |row| row.get(a).copied().unwrap_or(0.0))
            })
            .collect::<Vec<_>>(),
    )
}
fn yolox_rows(rows: &[(usize, Vec<f32>)]) -> Vec<u8> {
    let mut values = vec![0.0; 3549 * 85];
    for (anchor, row) in rows {
        values[anchor * 85..anchor * 85 + row.len()].copy_from_slice(row);
    }
    bytes(&values)
}
fn geometry_for(profile: &Profile, w: u32, h: u32) -> Geometry {
    geometry(w, h, &profile.fit).unwrap()
}
fn answer(candidates: Vec<Candidate>, iou: f64, g: &Geometry) -> Vec<Detection> {
    let detections = finish(&nms(candidates, iou, MAX_CANDIDATES).kept, g).unwrap();
    assert_clean(&detections);
    detections
}
fn assert_golden(actual: &str) {
    assert!(
        text("s4-goldens.txt").lines().any(|l| l == actual),
        "{actual}"
    );
}
fn assert_examples(header: &str, detections: &[Detection]) {
    let golden = text("s4-goldens.txt");
    let expected: Vec<&str> = golden
        .lines()
        .skip_while(|l| *l != header)
        .skip(1)
        .take_while(|l| l.starts_with("  "))
        .map(str::trim_start)
        .collect();
    let actual: Vec<String> = detections.iter().take(expected.len()).map(line).collect();
    assert_eq!(actual, expected);
}
fn check_detection(header: &str, candidates: Vec<Candidate>, iou: f64, g: &Geometry, count: bool) {
    let n = candidates.len();
    let detections = answer(candidates, iou, g);
    let counts = if count {
        format!(" candidates={n}")
    } else {
        String::new()
    };
    let actual = format!(
        "{header}{counts} detections={} sha256={}",
        detections.len(),
        digest(&detections)
    );
    assert_golden(&actual);
    assert_examples(&actual, &detections);
}
fn scrfd(values: &[Vec<f32>], threshold: f32) -> Vec<Candidate> {
    let p = ports(values);
    let views: Vec<&[u8]> = p.iter().map(Vec::as_slice).collect();
    decode_scrfd(&views, 640, threshold).unwrap()
}
fn spec(keypoints: usize, layout: YoloLayout) -> YoloSpec {
    YoloSpec {
        layout,
        keypoints,
        keypoint_minimum: (keypoints == 17).then_some(0.2),
    }
}
const PLAIN: Geometry = Geometry::Stretch {
    w: 640,
    h: 640,
    side: 640,
};

#[test]
fn c11_seeded_decoders_match_counts_digests_and_first_detections() {
    let g = geometry_for(&SCRFD, 1280, 720);
    check_detection(
        "decode scrfd seed=6101 frame=1280x720",
        scrfd(&scrfd_values(6101), 0.5),
        0.4,
        &g,
        true,
    );
    for (name, attrs, keypoints, threshold, layout, label) in [
        (
            "yolo-face",
            5,
            0,
            0.5,
            YoloLayout::AttributesFirst,
            "attrs-first",
        ),
        (
            "yolo-face-kp",
            20,
            5,
            0.5,
            YoloLayout::AnchorsFirst,
            "anchors-first",
        ),
        (
            "yolo-pose",
            56,
            17,
            0.35,
            YoloLayout::AttributesFirst,
            "attrs-first",
        ),
    ] {
        let seed = 6200 + attrs as u64;
        let output = bytes(&yolo_values(seed, attrs, 8400, layout));
        check_detection(
            &format!("decode {name} seed={seed} layout={label}"),
            decode_yolo(&output, 8400, spec(keypoints, layout), threshold).unwrap(),
            0.45,
            &g,
            true,
        );
    }
    let output = bytes(&yolox_values(6301));
    let g = geometry_for(&YOLOX, 1280, 720);
    for (name, threshold, keep) in [
        ("vehicles", 0.35, Some(YOLOX_VEHICLES.as_slice())),
        ("persons", 0.3, Some(YOLOX_PERSONS.as_slice())),
        ("all", 0.35, None),
    ] {
        check_detection(
            &format!("decode yolox-{name} seed=6301"),
            decode_yolox(&output, 416, threshold, keep).unwrap(),
            0.45,
            &g,
            true,
        );
    }
}

#[test]
fn c37_binary32_thresholds_class_ties_and_back_maps_equal_goldens() {
    let at = 0.35_f32;
    let below = f32::from_bits(at.to_bits() - 1);
    let above = f32::from_bits(at.to_bits() + 1);
    let rows: Vec<Vec<f32>> = [(100.0, at), (320.0, below), (540.0, above)]
        .into_iter()
        .map(|(x, s)| vec![x, 320.0, 40.0, 40.0, s])
        .collect();
    check_detection(
        "m3 threshold-binary32 yolo-pose scores=3eb33333,3eb33332,3eb33334",
        decode_yolo(
            &yolo_rows(56, &rows),
            3,
            spec(17, YoloLayout::AttributesFirst),
            at,
        )
        .unwrap(),
        0.45,
        &PLAIN,
        false,
    );
    let row = |score| vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, score];
    let g = geometry_for(&YOLOX, 416, 416);
    let output = yolox_rows(&[(0, row(at)), (100, row(below))]);
    check_detection(
        "m3 threshold-binary32 yolox",
        decode_yolox(&output, 416, at, Some(&YOLOX_VEHICLES)).unwrap(),
        0.45,
        &g,
        false,
    );
    let mut tie = row(0.9);
    tie.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.9]);
    let out = answer(
        decode_yolox(&yolox_rows(&[(0, tie)]), 416, at, None).unwrap(),
        0.45,
        &g,
    );
    assert_golden(&format!(
        "m3 yolox-class-tie-lowest detections={} {}",
        out.len(),
        out.iter().map(line).collect::<Vec<_>>().join(" ")
    ));
    let g = geometry_for(&SCRFD, 1000, 700);
    check_detection(
        "m3 back-map-binary32-scale scrfd frame=1000x700 scale=3f23d70a nw=640 nh=448 py=96",
        scrfd(&scrfd_values(6101), 0.5),
        0.4,
        &g,
        false,
    );
    check_detection(
        "m3 back-map-binary32-scale yolo-face frame=1000x700",
        decode_yolo(
            &bytes(&yolo_values(6205, 5, 8400, YoloLayout::AttributesFirst)),
            8400,
            spec(0, YoloLayout::AttributesFirst),
            0.5,
        )
        .unwrap(),
        0.45,
        &g,
        false,
    );
    let g = geometry_for(&YOLOX, 1000, 700);
    check_detection(
        "m3 back-map-topleft yolox frame=1000x700 nw=416 nh=291",
        decode_yolox(&bytes(&yolox_values(6301)), 416, 0.35, None).unwrap(),
        0.45,
        &g,
        false,
    );
}

fn hostile(name: &str, candidates: Vec<Candidate>, iou: f64, g: &Geometry) {
    let out = answer(candidates, iou, g);
    let header = format!("m2 {name} detections={}", out.len());
    assert_golden(&header);
    assert_examples(&header, &out);
}
#[test]
fn c38_c41_nonfinite_outputs_clamped_keypoints_and_positive_zero_equal_goldens() {
    let mut sc = zero_scrfd();
    sc[0][0] = 0.9;
    sc[3][0] = f32::INFINITY;
    sc[0][2] = 0.8;
    hostile("scrfd inf-distance", scrfd(&sc, 0.5), 0.4, &PLAIN);
    let mut last = vec![200.0, 200.0, 40.0, 40.0, 0.8];
    last.extend_from_slice(&[
        f32::INFINITY,
        1.0,
        0.9,
        2.0,
        f32::NAN,
        0.9,
        3.0,
        4.0,
        f32::INFINITY,
        5.0,
        6.0,
        0.9,
    ]);
    let rows = vec![
        vec![320.0, 320.0, 40.0, 40.0, f32::INFINITY],
        vec![100.0, 100.0, f32::INFINITY, 40.0, 0.9],
        vec![500.0, 500.0, 40.0, 40.0, f32::NAN],
        last,
    ];
    hostile(
        "yolo-pose inf-score inf-width nan-score bad-keypoints",
        decode_yolo(
            &yolo_rows(56, &rows),
            4,
            spec(17, YoloLayout::AttributesFirst),
            0.35,
        )
        .unwrap(),
        0.45,
        &PLAIN,
    );
    let output = yolox_rows(&[
        (0, vec![0.0, 0.0, f32::INFINITY, 0.0, 1.0, 0.9]),
        (1, vec![0.0, 0.0, 0.0, 0.0, 1.0, f32::INFINITY]),
        (2, vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.9]),
    ]);
    hostile(
        "yolox inf-width inf-class",
        decode_yolox(&output, 416, 0.35, None).unwrap(),
        0.45,
        &geometry_for(&YOLOX, 416, 416),
    );
    let output = yolo_rows(56, &[vec![320.0, 320.0, 40.0, 40.0, 0.9, 3e38, 10.0, 0.9]]);
    hostile(
        "yolo-pose keypoint-3e38-letterboxed-from-16384x4096-clamped",
        decode_yolo(&output, 1, spec(17, YoloLayout::AttributesFirst), 0.35).unwrap(),
        0.45,
        &geometry_for(&YOLO_POSE, 16384, 4096),
    );
    let mut sc = zero_scrfd();
    sc[0][0] = 0.9;
    sc[6][0] = 2e38;
    hostile(
        "scrfd keypoint-distance-2e38-clamped",
        scrfd(&sc, 0.5),
        0.4,
        &PLAIN,
    );
    for (name, row, threshold) in [
        (
            "yolo negative-zero-corner-written-as-plus-zero",
            vec![-0.0, 10.0, 0.0, 4.0, 0.9],
            0.5,
        ),
        (
            "yolo-face negative-zero-score-under-threshold-0-written-as-plus-zero",
            vec![320.0, 320.0, 40.0, 40.0, -0.0],
            0.0,
        ),
    ] {
        hostile(
            name,
            decode_yolo(
                &yolo_rows(5, &[row]),
                1,
                spec(0, YoloLayout::AttributesFirst),
                threshold,
            )
            .unwrap(),
            0.45,
            &PLAIN,
        );
    }
    let dictionary = Dictionary::from_bytes(b"a\nb\n").unwrap();
    let line = CtcDecoder::new(&dictionary, 2, 4, 0.5)
        .unwrap()
        .decode(&bytes(&[0.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0]))
        .unwrap();
    assert_golden(&format!("m2 ctc inf-score {}", ctc_fields(&line)));
}

fn ctc_fields(line: &CtcLine) -> String {
    format!(
        "text={} score={}",
        line.text
            .as_ref()
            .map_or_else(|| "NONE".to_owned(), |s| hex(s.as_bytes())),
        line.score
            .map_or_else(|| "NONE".to_owned(), |s| format!("{:08x}", s.to_bits()))
    )
}
fn onehot(seq: &[usize], classes: usize, score: f32) -> Vec<f32> {
    seq.iter()
        .flat_map(|&class| (0..classes).map(move |i| if i == class { score } else { 0.01 }))
        .collect()
}
#[test]
fn c12_c39_ctc_dictionary_unicode_and_width_rules_equal_every_golden() {
    let dictionary = Dictionary::from_bytes("a\nb\nc\n\nzaż\r\n".as_bytes()).unwrap();
    assert_golden(&format!(
        "ctc-dictionary {} entries={}",
        dictionary.entries().join("|"),
        dictionary.entries().len()
    ));
    let classes = dictionary.entries().len() + 1;
    let mut cases = vec![
        ("plain", onehot(&[1, 2, 3], classes, 0.9)),
        ("repeat_collapses", onehot(&[1, 1, 2], classes, 0.9)),
        ("blank_splits_repeat", onehot(&[1, 0, 1], classes, 0.9)),
        ("all_blank", onehot(&[0, 0, 0], classes, 0.9)),
        ("space_only", onehot(&[6, 6], classes, 0.9)),
        ("empty_entry", onehot(&[4, 1], classes, 0.9)),
        ("utf8", onehot(&[5, 2], classes, 0.9)),
        ("below_min_score", onehot(&[1, 2], classes, 0.4)),
    ];
    let mut tie = vec![0.0; classes];
    tie[..3].copy_from_slice(&[0.4, 0.4, 0.2]);
    cases.push(("tie_first_max", tie));
    let mut nan = vec![f32::NAN; classes];
    nan.extend(onehot(&[2], classes, 0.9));
    cases.push(("nan_row_is_blank", nan));
    cases.push((
        "random80",
        draws(7000, 80 * classes)
            .into_iter()
            .map(|z| unit(z) as f32)
            .collect(),
    ));
    for (name, values) in cases {
        let steps = values.len() / classes;
        let line = CtcDecoder::new(&dictionary, steps, classes, 0.5)
            .unwrap()
            .decode(&bytes(&values))
            .unwrap();
        assert_golden(&format!("ctc {name} steps={steps} {}", ctc_fields(&line)));
    }
    let dictionary = Dictionary::from_bytes(b"a\r\nb\rc\r").unwrap();
    assert_golden(&format!(
        "dictionary rust-lines entries={}",
        dictionary
            .entries()
            .iter()
            .map(|e| hex(e.as_bytes()))
            .collect::<Vec<_>>()
            .join(",")
    ));
    let dictionary = Dictionary::from_bytes("\u{1c}\n\u{3000}\n".as_bytes()).unwrap();
    for (name, class) in [("u001c-is-text", 1), ("u3000-is-white-space", 2)] {
        let line = CtcDecoder::new(&dictionary, 1, 4, 0.5)
            .unwrap()
            .decode(&bytes(&onehot(&[class], 4, 0.9)))
            .unwrap();
        assert_golden(&format!(
            "ctc {name} text={}",
            line.text
                .map_or_else(|| "NONE".to_owned(), |s| hex(s.as_bytes()))
        ));
    }
    let crops = [
        (1, 1),
        (3, 96),
        (1, 96),
        (10, 96),
        (100, 48),
        (97, 96),
        (5, 2),
        (7, 2),
        (160, 48),
        (321, 48),
        (10000, 48),
        (1, 16384),
    ];
    assert_golden(&format!(
        "rec-width {}",
        crops
            .into_iter()
            .map(|(w, h)| format!("{w}x{h}={}", recognition_width(w, h).unwrap()))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let dictionary = Dictionary::from_bytes("a\nb\nc\n\nzaż\r\n".as_bytes()).unwrap();
    assert_golden(&format!(
        "refusal ctc_classes_mismatch -> {}",
        CtcDecoder::new(&dictionary, 1, 6, 0.5).unwrap_err().rule()
    ));
    assert_golden(&format!(
        "refusal ctc_zero_steps -> {}",
        CtcDecoder::new(&dictionary, 0, 7, 0.5).unwrap_err().rule()
    ));
    assert_golden(&format!(
        "refusal dictionary_not_utf8 -> {}",
        Dictionary::from_bytes(b"\xff\n").unwrap_err().rule()
    ));
}

fn mixed(values: &mut [f32], seed: u64) {
    let count = values.len();
    for (v, z) in values.iter_mut().zip(draws(seed, count)) {
        if z % 64 == 0 {
            *v = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][((z >> 8) % 3) as usize];
        }
    }
}
#[test]
fn c40_remaining_24_hostile_decoder_sets_equal_committed_f13_digests() {
    let fixture = text("f13-goldens.txt");
    let g = geometry_for(&SCRFD, 1000, 700);
    let gx = geometry_for(&YOLOX, 1000, 700);
    for k in 0..8 {
        let mut heads = scrfd_values(9600 + k);
        for (i, head) in heads.iter_mut().enumerate() {
            mixed(head, 9650 + k + [8, 16, 32][i % 3]);
        }
        let out = answer(scrfd(&heads, 0.5), 0.4, &g);
        assert!(fixture.lines().any(|l| l
            == format!(
                "f13-decode scrfd {k} detections={} sha256={}",
                out.len(),
                digest(&out)
            )));
        let (attrs, kp, threshold) = if k % 2 == 0 {
            (5, 0, 0.5)
        } else {
            (56, 17, 0.35)
        };
        let mut output = yolo_values(9700 + k, attrs, 8400, YoloLayout::AttributesFirst);
        mixed(&mut output, 9750 + k);
        let out = answer(
            decode_yolo(
                &bytes(&output),
                8400,
                spec(kp, YoloLayout::AttributesFirst),
                threshold,
            )
            .unwrap(),
            0.45,
            &g,
        );
        assert!(fixture.lines().any(|l| l
            == format!(
                "f13-decode yolo-{attrs} {k} detections={} sha256={}",
                out.len(),
                digest(&out)
            )));
        let mut output = yolox_values(9800 + k);
        mixed(&mut output, 9850 + k);
        let out = answer(
            decode_yolox(&bytes(&output), 416, 0.35, None).unwrap(),
            0.45,
            &gx,
        );
        assert!(fixture.lines().any(|l| l
            == format!(
                "f13-decode yolox {k} detections={} sha256={}",
                out.len(),
                digest(&out)
            )));
    }
}

#[test]
fn c14_exact_profile_ports_and_file_identity_are_checked_before_runs() {
    for profile in [
        SCRFD,
        YOLO_FACE,
        YOLO_POSE,
        YOLOX,
        YOLOX_VEHICLES_PROFILE,
        YOLOX_PERSONS_PROFILE,
    ] {
        let mut ports: Vec<GraphPort<'_>> = profile
            .ports
            .iter()
            .map(|p| GraphPort {
                name: p.name,
                element: PortElement::F32,
                dims: p.dims,
            })
            .collect();
        assert_eq!(profile.check_ports(&ports), Ok(()));
        assert_eq!(
            profile.form_of(Some(profile.class), &[0; 32]),
            Some(tenta_tensor_processors::Form::Export)
        );
        let wrong = tenta_tensor_processors::structure::GraphClass {
            revision: profile.class.revision + 1,
            ..profile.class
        };
        assert_eq!(profile.form_of(Some(wrong), &[0; 32]), None);
        for (mismatch, name, element, dims) in [
            (
                PortMismatch::Name,
                "foreign",
                PortElement::F32,
                ports[0].dims,
            ),
            (
                PortMismatch::Element,
                ports[0].name,
                PortElement::Other,
                ports[0].dims,
            ),
            (
                PortMismatch::Shape,
                ports[0].name,
                PortElement::F32,
                [1, 1].as_slice(),
            ),
        ] {
            let mut bad = ports.clone();
            bad[0] = GraphPort {
                name,
                element,
                dims,
            };
            assert_eq!(
                profile.check_ports(&bad),
                Err(TensorProcessorRefusal::ProfilePorts { port: 0, mismatch })
            );
        }
        ports.pop();
        assert_eq!(
            profile.check_ports(&ports).unwrap_err(),
            TensorProcessorRefusal::ProfilePorts {
                port: profile.ports.len(),
                mismatch: PortMismatch::Count
            }
        );
    }
    let asset = include_bytes!("../assets/ppocrv5_dict.txt");
    assert_eq!(asset.len(), 74012);
    assert_eq!(
        sha(asset),
        "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"
    );
    let dictionary = Dictionary::ppocrv5().unwrap();
    assert_eq!(dictionary.entries().len(), 18384);
    let profile = RecognizerProfile::ppocrv5().unwrap();
    assert_eq!(profile.name(), "ppocr-rec-v1");
    let port = GraphPort {
        name: "fetch_name_0",
        element: PortElement::F32,
        dims: &[1, 40, 18385],
    };
    assert!(profile.bind(&[port], None).is_ok());
    assert_eq!(
        profile
            .bind(
                &[GraphPort {
                    dims: &[1, 40, 18384],
                    ..port
                }],
                None
            )
            .unwrap_err(),
        TensorProcessorRefusal::CtcClasses
    );
    assert_eq!(
        profile
            .bind(
                &[GraphPort {
                    dims: &[1, 4097, 18385],
                    ..port
                }],
                None
            )
            .unwrap_err(),
        TensorProcessorRefusal::CtcExtent
    );
    assert_eq!(
        profile
            .bind(
                &[GraphPort {
                    dims: &[40, 18385],
                    ..port
                }],
                None
            )
            .unwrap_err(),
        TensorProcessorRefusal::ProfilePorts {
            port: 0,
            mismatch: PortMismatch::Shape
        }
    );
    for bad in [f64::NAN, -0.1, 1.1, f64::INFINITY] {
        assert_eq!(
            profile.bind(&[port], Some(bad)).unwrap_err(),
            TensorProcessorRefusal::Override
        );
    }
}

#[test]
fn c15_every_new_decoder_repeats_identically_on_another_thread() {
    let run = || {
        let sc = scrfd(&scrfd_values(6101), 0.5);
        let face = decode_yolo(
            &bytes(&yolo_values(6205, 5, 8400, YoloLayout::AttributesFirst)),
            8400,
            spec(0, YoloLayout::AttributesFirst),
            0.5,
        )
        .unwrap();
        let pose = decode_yolo(
            &bytes(&yolo_values(6256, 56, 8400, YoloLayout::AttributesFirst)),
            8400,
            spec(17, YoloLayout::AttributesFirst),
            0.35,
        )
        .unwrap();
        let yx = decode_yolox(&bytes(&yolox_values(6301)), 416, 0.35, None).unwrap();
        let dictionary = Dictionary::from_bytes(b"a\nb\n").unwrap();
        let ctc = CtcDecoder::new(&dictionary, 3, 4, 0.5)
            .unwrap()
            .decode(&bytes(&onehot(&[1, 0, 1], 4, 0.9)))
            .unwrap();
        (sc, face, pose, yx, ctc)
    };
    let first = run();
    assert_eq!(first, run());
    assert_eq!(first, std::thread::spawn(run).join().unwrap());
}

#[test]
fn score_and_keypoint_boundaries_and_winning_class_filters_are_inclusive() {
    let minimum = 0.2_f32;
    let output = yolo_rows(
        56,
        &[vec![
            10.0,
            10.0,
            2.0,
            2.0,
            0.35,
            1.0,
            2.0,
            minimum,
            3.0,
            4.0,
            f32::from_bits(minimum.to_bits() - 1),
        ]],
    );
    let out = decode_yolo(&output, 1, spec(17, YoloLayout::AttributesFirst), 0.35).unwrap();
    let CandidatePayload::Keypoints(points) = &out[0].payload else {
        panic!("pose points");
    };
    assert!(points[0].is_some() && points[1].is_none());
    let dictionary = Dictionary::from_bytes(b"a\n").unwrap();
    for (value, accepted) in [
        (0.5_f32, true),
        (f32::from_bits(0.5_f32.to_bits() - 1), false),
    ] {
        let line = CtcDecoder::new(&dictionary, 1, 3, 0.5)
            .unwrap()
            .decode(&bytes(&[0.0, value, 0.0]))
            .unwrap();
        assert_eq!(line.text.as_deref(), accepted.then_some("a"));
        assert_eq!(line.score, Some(value));
    }
    let mut row = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.9, 0.0, 0.8];
    let output = yolox_rows(&[(0, row.clone())]);
    assert!(
        decode_yolox(&output, 416, 0.35, Some(&YOLOX_VEHICLES))
            .unwrap()
            .is_empty()
    );
    row[5] = 0.0;
    let output = yolox_rows(&[
        (0, row.clone()),
        (0x1, {
            let mut bus = row;
            bus[7] = 0.0;
            bus.resize(11, 0.0);
            bus[10] = 0.8;
            bus[0] = -1.0;
            bus
        }),
    ]);
    let cands = decode_yolox(&output, 416, 0.35, Some(&YOLOX_VEHICLES)).unwrap();
    assert_eq!(cands.len(), 2);
    assert_eq!(nms(cands, 0.45, MAX_CANDIDATES).kept.len(), 1);
}

#[test]
fn dictionary_and_ctc_exact_limits_are_admitted_without_a_full_output_backing() {
    let bytes = vec![b'a'; MAX_DICTIONARY_BYTES];
    assert_eq!(Dictionary::from_bytes(&bytes).unwrap().entries().len(), 2);
    let dictionary = Dictionary::from_bytes(&vec![b'\n'; 65534]).unwrap();
    let decoder = CtcDecoder::new(&dictionary, MAX_CTC_STEPS, MAX_CTC_CLASSES, 0.5).unwrap();
    assert!(matches!(
        decoder.decode(&[]),
        Err(CtcDecodeFailure::Refused(
            TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: PortMismatch::Shape
            }
        ))
    ));
}

#[test]
fn ctc_maximum_text_demand_bounds_all_small_sequences_and_keeps_distinct_equal_text_classes() {
    for raw in [
        b"aaaaaaaaa\nb\nc\n".as_slice(),
        b"long\nlong\n".as_slice(),
        b"\naaa\n".as_slice(),
    ] {
        let dictionary = Dictionary::from_bytes(raw).unwrap();
        let classes = dictionary.entries().len() + 1;
        for steps in 1..=5_usize {
            let decoder = CtcDecoder::new(&dictionary, steps, classes, 0.0).unwrap();
            let mut largest = 0;
            for mut ordinal in 0..classes.pow(steps as u32) {
                let seq: Vec<usize> = (0..steps)
                    .map(|_| {
                        let class = ordinal % classes;
                        ordinal /= classes;
                        class
                    })
                    .collect();
                let line = decoder.decode(&bytes(&onehot(&seq, classes, 1.0))).unwrap();
                largest = largest.max(line.text.as_ref().map_or(0, String::len));
            }
            assert_eq!(decoder.memory_demand().unwrap().maximum_text_bytes, largest);
        }
    }
}

#[test]
fn built_in_detector_profiles_compose_the_seeded_decoder_answers() {
    for profile in [
        SCRFD,
        YOLO_FACE,
        YOLO_POSE,
        YOLOX,
        YOLOX_VEHICLES_PROFILE,
        YOLOX_PERSONS_PROFILE,
    ] {
        let outputs = match profile.decoder {
            DecoderKind::Scrfd => ports(&scrfd_values(6101)),
            DecoderKind::Yolo(s) => vec![bytes(&yolo_values(
                if s.keypoints == 17 { 6256 } else { 6205 },
                if s.keypoints == 17 { 56 } else { 5 },
                8400,
                s.layout,
            ))],
            DecoderKind::Yolox(_) => vec![bytes(&yolox_values(6301))],
            DecoderKind::YuNet
            | DecoderKind::Db(_)
            | DecoderKind::Classes(_)
            | DecoderKind::CentrePose(_)
            | DecoderKind::Palm(_)
            | DecoderKind::Hand(_) => unreachable!(),
        };
        let views: Vec<&[u8]> = outputs.iter().map(Vec::as_slice).collect();
        let g = geometry_for(&profile, 1280, 720);
        let response = profile
            .answer(&views, &g, profile.thresholds(None, None).unwrap())
            .unwrap();
        assert_eq!(response.cut, 0);
        let name = match profile.decoder {
            DecoderKind::Scrfd => "scrfd",
            DecoderKind::Yolo(s) if s.keypoints == 17 => "yolo-pose",
            DecoderKind::Yolo(_) => "yolo-face",
            DecoderKind::Yolox(Some(keep)) if keep == YOLOX_VEHICLES => "yolox-vehicles",
            DecoderKind::Yolox(Some(_)) => "yolox-persons",
            DecoderKind::Yolox(None) => "yolox-all",
            DecoderKind::YuNet
            | DecoderKind::Db(_)
            | DecoderKind::Classes(_)
            | DecoderKind::CentrePose(_)
            | DecoderKind::Palm(_)
            | DecoderKind::Hand(_) => unreachable!(),
        };
        let golden = text("s4-goldens.txt");
        let expected = golden
            .lines()
            .find(|line| line.starts_with(&format!("decode {name} ")))
            .unwrap();
        let expected = fields(expected);
        assert_eq!(response.candidates.to_string(), expected["candidates"]);
        assert_eq!(
            response.detections.len().to_string(),
            expected["detections"]
        );
        assert_eq!(digest(&response.detections), expected["sha256"]);
        assert_clean(&response.detections);
    }
}

/// **A classifier's scores answer one detection a class, the softmax's probabilities, the likeliest first** (`decode-classes`
/// v1): each probability is the written restatement's (`tenta-exp(x - largest)` over their sum taken in class order, in
/// binary64, rounded to binary32), a tie stays in class order, the box is the whole image and the payload the class; the
/// threshold keeps the classes at or above it; scores that are no number, or of another count, have no answer.
/// **Mutation caught:** the sum taken without the largest score subtracted (an overflow to infinity on large scores); the
/// classes left in class order; the box left on the canvas; the threshold compared before the softmax.
#[test]
fn a_classifiers_scores_answer_the_softmax_a_class_the_likeliest_first() {
    use tenta_numerics::tenta_exp;
    let restated = |scores: &[f32]| -> Vec<f32> {
        let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let powers: Vec<f64> = scores
            .iter()
            .map(|score| tenta_exp(f64::from(*score) - f64::from(largest)))
            .collect();
        let mut sum = 0.0_f64;
        for power in &powers {
            sum += power;
        }
        powers.iter().map(|power| (power / sum) as f32).collect()
    };
    let g = geometry_for(&HSEMOTION, 320, 447);
    for scores in [
        vec![1.0_f32, 3.0, 2.0, 3.0, -4.5, 0.25, 0.0, 2.999],
        // scores a plain exponential overflows on
        vec![900.0, 905.5, 899.0, 905.5, 100.0, -900.0, 904.0, 0.0],
        vec![0.0; 8],
    ] {
        let probabilities = restated(&scores);
        let answer = HSEMOTION
            .answer(
                &[&bytes(&scores)],
                &g,
                HSEMOTION.thresholds(None, None).unwrap(),
            )
            .unwrap();
        assert_eq!(
            answer.detections.len(),
            8,
            "every class at the default threshold"
        );
        assert_eq!((answer.candidates, answer.cut), (8, 0));
        let mut order: Vec<u32> = (0..8).collect();
        order.sort_by(|a, b| probabilities[*b as usize].total_cmp(&probabilities[*a as usize]));
        for (detection, class) in answer.detections.iter().zip(&order) {
            assert_eq!(
                detection.payload,
                DetectionPayload::Class(*class),
                "{scores:?}"
            );
            assert_eq!(
                detection.score.to_bits(),
                probabilities[*class as usize].to_bits(),
                "{scores:?} class {class}"
            );
            assert_eq!(detection.bbox, [0.0, 0.0, 320.0, 447.0], "the whole image");
        }
        let total: f64 = answer.detections.iter().map(|d| f64::from(d.score)).sum();
        assert!((total - 1.0).abs() < 1e-6, "{scores:?}: {total}");
        // the threshold keeps the classes at or above it, compared with the probability
        let at = probabilities[order[2] as usize];
        let kept = HSEMOTION
            .answer(
                &[&bytes(&scores)],
                &g,
                HSEMOTION.thresholds(Some(f64::from(at)), None).unwrap(),
            )
            .unwrap();
        let expected = probabilities.iter().filter(|p| **p >= at).count();
        assert_eq!(kept.detections.len(), expected, "{scores:?}");
        assert!(kept.detections.iter().all(|d| d.score >= at));
    }
    let thresholds = HSEMOTION.thresholds(None, None).unwrap();
    for hostile in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut scores = vec![0.5_f32; 8];
        scores[3] = hostile;
        assert_eq!(
            HSEMOTION.answer(&[&bytes(&scores)], &g, thresholds),
            Err(TensorProcessorRefusal::NonFiniteAnswer),
            "{hostile}"
        );
    }
    for count in [0, 7, 9] {
        assert!(matches!(
            HSEMOTION.answer(&[&bytes(&vec![0.5_f32; count])], &g, thresholds),
            Err(TensorProcessorRefusal::ProfilePorts { .. })
        ));
    }
    assert!(matches!(
        HSEMOTION.answer(&[&bytes(&[0.5; 8]), &bytes(&[0.5; 8])], &g, thresholds),
        Err(TensorProcessorRefusal::ProfilePorts { .. })
    ));
    assert_eq!(HSEMOTION_CLASSES.len(), 8);
}
