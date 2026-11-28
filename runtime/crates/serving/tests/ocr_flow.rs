// =============================================================================
// File: ocr_flow.rs
// Description: The OCR flow's recognition half: one run per detected region with the recognition model's frame, refusals end the request, the answer escapes its text.
// Example: cargo test -p tenta-serving --test ocr_flow
// =============================================================================

use std::sync::atomic::{AtomicUsize, Ordering};
use tenta_serving::ServingRefusal;
use tenta_serving::graph::HostTensor;
use tenta_serving::ocr::{OcrLine, Recognised, RunOutput, ocr_json_bound, recognise, write_ocr};
use tenta_serving::tensor_frame::TensorFrame;
use tenta_tensor_processors::{AnswerKeypoint, Detection, DetectionPayload, Dictionary};

fn detection(quad: [(f32, f32); 4]) -> Detection {
    Detection {
        score: 0.9,
        bbox: [0.0, 0.0, 10.0, 10.0],
        payload: DetectionPayload::Keypoints(
            quad.iter()
                .map(|(x, y)| {
                    Some(AnswerKeypoint {
                        x: *x,
                        y: *y,
                        score: None,
                    })
                })
                .collect(),
        ),
    }
}

/// A run's output that counts how many are alive, as the account would see them.
struct Counted<'a> {
    picks: (HostTensor, HostTensor),
    alive: &'a AtomicUsize,
}

impl<'a> Counted<'a> {
    fn new(picks: (HostTensor, HostTensor), alive: &'a AtomicUsize, peak: &'a AtomicUsize) -> Self {
        let now = alive.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(now, Ordering::SeqCst);
        Self { picks, alive }
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

impl RunOutput for Counted<'_> {
    fn picks(&self) -> (&HostTensor, &HostTensor) {
        (&self.picks.0, &self.picks.1)
    }
}

/// The device's picks of 40 steps whose first step holds `class` (value 1.0) and every other step the blank.
fn output_of(class: usize) -> (HostTensor, HostTensor) {
    let steps = 40_usize;
    let ids: Vec<u8> = (0..steps)
        .flat_map(|step| (if step == 0 { class as u64 } else { 0 }).to_le_bytes())
        .collect();
    let values: Vec<u8> = (0..steps).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    (
        HostTensor {
            dtype: 98,
            dims: vec![1, steps as u64, 1],
            bytes: ids,
        },
        HostTensor {
            dtype: 66,
            dims: vec![1, steps as u64, 1],
            bytes: values,
        },
    )
}

/// **Every region is cropped and run once, in order; a frame carries the model's name and the recognizer's canvas; a blank output drops the line.**
/// Mutation caught: a run per image rather than per region; the frame naming the detector; a region lost to a refusal.
#[test]
fn each_region_is_run_once_with_the_recognition_models_frame() {
    let image = vec![200_u8; 64 * 32 * 3];
    let regions = [
        detection([(2.0, 2.0), (30.0, 2.0), (30.0, 14.0), (2.0, 14.0)]),
        detection([(2.0, 16.0), (40.0, 16.0), (40.0, 30.0), (2.0, 30.0)]),
    ];
    let mut seen = Vec::new();
    let (alive, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let recognised = recognise(
        "rec",
        &regions,
        &image,
        64,
        32,
        1,
        per_frame(|frame| {
            let decoded = TensorFrame::decode(&frame).unwrap();
            assert_eq!(decoded.model(), "rec");
            let tensor = decoded.tensors().next().unwrap();
            assert_eq!(tensor.shape[..4], [1, 3, 48, 1280]);
            seen.push(frame.len());
            // every step is the blank class: nothing is emitted
            Ok(Counted::new(output_of(0), &alive, &peak))
        }),
    )
    .unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(recognised.regions, 2);
    assert!(recognised.lines.is_empty());
}

/// **The lines come out in the detector's order with each region's own text and detection score, whatever the threads do**: twenty regions, the
/// run of region `k` answering class `k + 1`, repeated so a race would show.
/// Mutation caught: lines in the order the decodes finish; an output decoded for the wrong region; a line dropped under load.
#[test]
fn lines_keep_the_detectors_order_and_each_regions_own_text() {
    let image = vec![200_u8; 64 * 32 * 3];
    let regions: Vec<Detection> = (0..20)
        .map(|k| {
            let mut region = detection([(2.0, 2.0), (30.0, 2.0), (30.0, 14.0), (2.0, 14.0)]);
            region.score = 0.5 + k as f32 / 100.0;
            region
        })
        .collect();
    let dictionary = Dictionary::ppocrv5().unwrap();
    for _ in 0..20 {
        let mut run = 0;
        let (alive, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let recognised = recognise(
            "rec",
            &regions,
            &image,
            64,
            32,
            1,
            per_frame(|_| {
                run += 1;
                Ok(Counted::new(output_of(run + 1), &alive, &peak))
            }),
        )
        .unwrap();
        // the account sees at most the outputs the pipeline holds: one decoding, one waiting, one in the sender
        assert!(peak.load(Ordering::SeqCst) <= 3, "{peak:?}");
        assert_eq!(alive.load(Ordering::SeqCst), 0);
        assert_eq!(
            (run, recognised.regions, recognised.lines.len()),
            (20, 20, 20)
        );
        for (k, line) in recognised.lines.iter().enumerate() {
            assert_eq!(line.text, dictionary.entries()[k + 1], "line {k}");
            assert_eq!(line.detection_score, 0.5 + k as f32 / 100.0);
        }
    }
}

/// **When several regions are refused, the earliest region's refusal is the answer, and a refusal stops the runs**: region 0's output has the wrong
/// length (a decode refusal), region 2's run is refused; the sequential loop would have stopped at region 0.
/// Mutation caught: the last refusal returned; a decode refusal lost behind a later run's.
#[test]
fn the_earliest_regions_refusal_is_the_one_returned() {
    let image = vec![200_u8; 64 * 32 * 3];
    let regions: Vec<Detection> = (0..6)
        .map(|_| detection([(2.0, 2.0), (30.0, 2.0), (30.0, 14.0), (2.0, 14.0)]))
        .collect();
    for _ in 0..20 {
        let mut run = 0;
        let (alive, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let refused = recognise(
            "rec",
            &regions,
            &image,
            64,
            32,
            1,
            per_frame(|_| {
                run += 1;
                match run {
                    1 => {
                        let (mut ids, values) = output_of(0);
                        ids.bytes.truncate(16);
                        Ok(Counted::new((ids, values), &alive, &peak))
                    }
                    3 => Err(ServingRefusal::TensorFrame),
                    _ => Ok(Counted::new(output_of(1), &alive, &peak)),
                }
            }),
        );
        assert_eq!(alive.load(Ordering::SeqCst), 0);
        assert!(
            matches!(
                refused,
                Err(ServingRefusal::Processor { rule: "ctc decode" })
            ),
            "{refused:?}"
        );
        assert!(run <= 3);
    }
}

/// **A runner's refusal ends the request; a detection without corners is a processor failure.**
#[test]
fn refusals_end_the_request() {
    let image = vec![0_u8; 8 * 8 * 3];
    let region = detection([(0.0, 0.0), (7.0, 0.0), (7.0, 7.0), (0.0, 7.0)]);
    let refused = recognise(
        "rec",
        &[region],
        &image,
        8,
        8,
        1,
        per_frame(|_| -> Result<Counted, _> { Err(ServingRefusal::TensorFrame) }),
    );
    assert!(matches!(refused, Err(ServingRefusal::TensorFrame)));
    let plain = Detection {
        score: 1.0,
        bbox: [0.0; 4],
        payload: DetectionPayload::None,
    };
    let refused = recognise(
        "rec",
        &[plain],
        &image,
        8,
        8,
        1,
        per_frame(|_| -> Result<Counted, _> { unreachable!() }),
    );
    assert!(matches!(refused, Err(ServingRefusal::Processor { .. })));
}

/// A runner that takes its frames one at a time.
fn per_frame<O>(
    mut one: impl FnMut(Vec<u8>) -> Result<O, ServingRefusal>,
) -> impl FnMut(Vec<Vec<u8>>) -> Result<Vec<O>, ServingRefusal> {
    move |frames| frames.into_iter().map(&mut one).collect()
}

/// **Regions that are ready together run in one call of at most the run width, and the lines are the ones a run of one frame at a time makes**:
/// twenty regions, the run of frame `k` answering class `k + 1`, with widths 1, 3 and 8: every call carries at most its width, every frame
/// is run once, in the detector's order, and the text and score of each line are the same for every width.
/// Mutation caught: a group wider than the width; a frame run twice or lost; outputs matched to the wrong frame of a group.
#[test]
fn grouping_the_runs_changes_no_line() {
    let image = vec![200_u8; 64 * 32 * 3];
    let regions: Vec<Detection> = (0..20)
        .map(|k| {
            let mut region = detection([(2.0, 2.0), (30.0, 2.0), (30.0, 14.0), (2.0, 14.0)]);
            region.score = 0.5 + k as f32 / 100.0;
            region
        })
        .collect();
    let dictionary = Dictionary::ppocrv5().unwrap();
    let mut widest = 0;
    for width in [1_usize, 3, 8] {
        for _ in 0..10 {
            let mut run = 0;
            let mut widths = Vec::new();
            let (alive, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let recognised = recognise("rec", &regions, &image, 64, 32, width, |frames| {
                // a run takes time, in which the next regions are framed
                std::thread::sleep(std::time::Duration::from_millis(5));
                widths.push(frames.len());
                frames
                    .into_iter()
                    .map(|_| {
                        run += 1;
                        Ok(Counted::new(output_of(run + 1), &alive, &peak))
                    })
                    .collect()
            })
            .unwrap();
            assert!(widths.iter().all(|taken| (1..=width).contains(taken)));
            assert_eq!(widths.iter().sum::<usize>(), 20);
            widest = widest.max(widths.iter().copied().max().unwrap_or(0));
            assert_eq!(alive.load(Ordering::SeqCst), 0);
            assert_eq!(recognised.lines.len(), 20);
            for (k, line) in recognised.lines.iter().enumerate() {
                assert_eq!(
                    line.text,
                    dictionary.entries()[k + 1],
                    "width {width} line {k}"
                );
                assert_eq!(line.detection_score, 0.5 + k as f32 / 100.0);
            }
        }
    }
    assert!(widest > 1, "regions ready together were never run together");
}

/// **A call that is refused ends the request with its earliest region's refusal, and a call that answers fewer outputs than it carries is a fault.**
/// Mutation caught: the refusal of a later call returned; a short answer zipped away.
#[test]
fn a_refused_or_short_call_ends_the_request() {
    let image = vec![200_u8; 64 * 32 * 3];
    let regions: Vec<Detection> = (0..6)
        .map(|_| detection([(2.0, 2.0), (30.0, 2.0), (30.0, 14.0), (2.0, 14.0)]))
        .collect();
    let refused = recognise(
        "rec",
        &regions,
        &image,
        64,
        32,
        4,
        |_| -> Result<Vec<Counted>, _> { Err(ServingRefusal::TensorFrame) },
    );
    assert!(matches!(refused, Err(ServingRefusal::TensorFrame)));
    let (alive, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let short = recognise("rec", &regions, &image, 64, 32, 4, |frames| {
        // always one output short of what the call carries
        Ok(frames
            .iter()
            .skip(1)
            .map(|_| Counted::new(output_of(1), &alive, &peak))
            .collect::<Vec<Counted>>())
    });
    assert!(
        matches!(short, Err(ServingRefusal::GraphRunFault { .. })),
        "{short:?}"
    );
}

/// **The answer is JSON with the text escaped.**
#[test]
fn the_answer_escapes_its_text() {
    let recognised = Recognised {
        lines: vec![OcrLine {
            detection_score: 0.9,
            quad: [(1.0, 2.0), (3.0, 2.0), (3.0, 4.0), (1.0, 4.0)],
            bbox: [1.0, 2.0, 3.0, 4.0],
            text: "a\"b\\c".to_owned(),
            score: 0.5,
        }],
        regions: 1,
    };
    let mut text = String::new();
    write_ocr(
        "det",
        "rec",
        7,
        ("png", 10, 20, 1),
        &recognised,
        [1, 2, 3, 4],
        &mut text,
    )
    .unwrap();
    assert!(text.contains("\"text\":\"a\\\"b\\\\c\""), "{text}");
    assert!(
        text.contains("\"polygon\":[[1,2],[3,2],[3,4],[1,4]]"),
        "{text}"
    );
    assert!(text.len() <= ocr_json_bound(3, 3, 1, 5), "{}", text.len());
}
