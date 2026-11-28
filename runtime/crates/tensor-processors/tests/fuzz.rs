// =============================================================================
// File: fuzz.rs
// Description: The in-tree deterministic fuzz target F12 of TF-P02-080 S4 (hostile-inputs.md §3) for the S4a/S4b stages, and control S4-C13's "before any allocation": random and limit frames through every input half, random detector/CTC outputs through the decoders, NMS and the answer.
// Example: cargo test -p tenta-tensor-processors --test fuzz
//          TENTA_FUZZ_ITERATIONS=10000 TENTA_FUZZ_SEED=7 cargo test -p tenta-tensor-processors
//          --test fuzz -- --ignored long_run
// =============================================================================

//! Every input runs under the S2/S3 harness's bound: a thread-local `PeakCounting` allocator.
//! The peak bound is charge-table.md §3's own sum for the input, from the
//! stage's sizes alone: the NV12 copy, the resize intermediate, the letterbox content, the canvas,
//! the tensor and the candidates, plus a fixed 64 KiB for the axis plans. The frame and the graph
//! outputs belong to the caller and are allocated before the bound starts.
//!
//! - **Frames**: random sides 1–700 in all three formats through every input half, and the limit
//!   frames of revision 2 (16384 × 4096 in each format, 1 × 16384, 16384 × 1 and a `2²⁶`-pixel
//!   NV12 frame).
//! - **Outputs**: random YuNet outputs (mixtures of NaN, ±∞, huge and tiny values, every score
//!   above the threshold) through `decode-yunet`, NMS and the answer, with random thresholds and
//!   every fit's back-map: no panic, no non-finite value and no negative zero in any answer,
//!   every coordinate inside the frame, at most `MAX_CANDIDATES` detections.
//! - **S4b outputs**: SCRFD, YOLO face/pose and YOLOX run with the accepted builtin shapes,
//!   and CTC with bounded dictionary/steps; the generic YoloSpec remains caller-owned.
//!   The detector peak uses the same fourfold capacity allowance as the S4a decode bound.
//!   CTC reports actual dictionary ownership, bounded borrowed entries and exact text demand;
//!   large generic text demand is computed without allocating it, and tiny cases count every byte.
//! - **S4-C13**: every frame refusal, a format refusal, a port refusal and an override refusal
//!   allocate nothing.
//!
//! A failing input is printed with its seed and index, so it can be replayed.

mod common;

use common::{assert_clean, assert_work_within, input_profiles, port_bytes, zero_yunet};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tenta_tensor_processors::{
    ColourMatrix, ColourRange, DetectionPayload, FitKind, FitSpec, Frame, FrameFormat, Geometry,
    MAX_CANDIDATES, Nv12Colour, Profile, TensorProcessorRefusal, YUNET, frame_length, geometry,
};

use tenta_tensor_processors::{ChannelOrder, fit, normalise, resize_q8};

// ---- the bound: a thread-local counting allocator ----------------------------------------------

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
    static FAIL_ALLOCATION: Cell<usize> = const { Cell::new(0) };
}

// The S2/S3 harness's allocator, unchanged: it forwards every call to the system allocator and
// counts, on the calling thread only, the bytes live and their peak while a bound is open, and the
// number of allocations.
unsafe impl GlobalAlloc for PeakCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let failed = FAIL_ALLOCATION
            .try_with(|fail| {
                let remaining = fail.get();
                if remaining == 0 {
                    return false;
                }
                fail.set(remaining - 1);
                remaining == 1
            })
            .unwrap_or(false);
        if failed {
            return core::ptr::null_mut();
        }
        let _ = TRACK.try_with(|track| {
            let (on, current, peak, count) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current), count + 1));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak, count) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak, count));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PEAK_COUNTING: PeakCounting = PeakCounting;

/// The most allocations one `prepare` makes at any frame size: a fixed set of stage buffers, never one a row or a pixel.
const PREPARE_ALLOCATIONS: usize = 24;
/// The allocations a decode or answer may make for each candidate it holds (a vector growth is one allocation, a quadratic path many more).
const ALLOCATIONS_PER_CANDIDATE: usize = 4;
/// The allocations beside the candidates: the fixed vectors of the stages.
const ALLOCATIONS_FIXED: usize = 64;
/// The axis plans and the other small vectors outside charge-table.md §3's buffers.
const PEAK_FIXED: usize = 64 << 10;

/// Runs `work` under the peak bound; returns its result, its peak and its allocation count.
fn bounded<T>(what: &str, bound: usize, work: impl FnOnce() -> T) -> (T, usize, usize) {
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let result = work();
    let (_, _, peak, count) = TRACK.with(|track| {
        let state = track.get();
        track.set((false, 0, 0, 0));
        state
    });
    assert!(
        peak <= bound,
        "{what}: allocated a peak of {peak} B, bound {bound} B"
    );
    (result, peak, count)
}

// ---- the generator ------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 { 0 } else { self.next() % bound }
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
    /// A hostile binary32: an edge value with `special` percent, else a value of random size.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn value(&mut self, special: u64) -> f32 {
        if self.chance(special) {
            return self.pick(&[
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                0.0,
                f32::MAX,
                -f32::MAX,
                3e38,
                1e37,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE / 4.0,
                800.0,
                -800.0,
            ]);
        }
        let magnitude = 10_f64.powi(self.below(12) as i32 - 6);
        ((self.next() >> 11) as f64 / 9_007_199_254_740_992.0 * 2.0 - 1.0) as f32 * magnitude as f32
    }
}

fn iterations(default: u64) -> u64 {
    std::env::var("TENTA_FUZZ_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn seed(pinned: u64) -> u64 {
    std::env::var("TENTA_FUZZ_SEED")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(pinned)
}

/// Bytes of a frame: a repeating pattern, cheap enough for a 201 MB limit frame in a test build.
fn pattern(rng: &mut Rng, length: usize) -> Vec<u8> {
    let seed: Vec<u8> = (0..4093).map(|_| rng.next() as u8).collect();
    seed.iter().copied().cycle().take(length).collect()
}

// ---- charge-table.md §3, from the sizes alone ---------------------------------------------------

/// The input half's buffers: the NV12 copy, the resize intermediate, the letterbox content, the
/// canvas and the tensor.
fn prepare_bound(format: FrameFormat, w: u32, h: u32, profile: &Profile) -> usize {
    let (w, h) = (w as usize, h as usize);
    let side = profile.fit.side as usize;
    let nv12_copy = if matches!(format, FrameFormat::Nv12(_)) {
        3 * w * h
    } else {
        0
    };
    let (dw, dh, content) = match geometry(w as u32, h as u32, &profile.fit)
        .expect("valid geometry")
    {
        Geometry::Stretch { .. } => (side, side, 0),
        Geometry::LetterboxCentred { nw, nh, .. } | Geometry::LetterboxTopLeft { nw, nh, .. } => {
            let (nw, nh) = (nw as usize, nh as usize);
            (nw, nh, 3 * nw * nh)
        }
    };
    let intermediate = if (w, h) == (dw, dh) { 0 } else { dw * h * 3 };
    nv12_copy + intermediate + content + 3 * side * side + 12 * side * side + PEAK_FIXED
}

/// The output half: the candidates line of §3 (`A · (40 + 24 · kp)`, YuNet `A = 8,400`, `kp = 5`)
/// with the canvas and the tensor the same sum holds, which are not alive in this leg.
const DECODE_BOUND: usize = 8_400 * (40 + 24 * 5) + 3 * 640 * 640 + 12 * 640 * 640 + PEAK_FIXED;

// ---- F12: frames --------------------------------------------------------------------------------

fn nv12(rng: &mut Rng) -> FrameFormat {
    FrameFormat::Nv12(Nv12Colour {
        matrix: rng.pick(&[ColourMatrix::Bt601, ColourMatrix::Bt709]),
        range: rng.pick(&[ColourRange::Limited, ColourRange::Full]),
    })
}

fn prepare_one(
    what: &str,
    profile: &Profile,
    format: FrameFormat,
    w: u32,
    h: u32,
    data: &[u8],
) -> usize {
    let frame = Frame::new(format, w, h, data).expect("a valid frame");
    let bound = prepare_bound(format, w, h, profile);
    let (prepared, peak, count) = bounded(what, bound, || profile.prepare(&frame));
    assert_work_within(what, count, 0, 0, PREPARE_ALLOCATIONS);
    let prepared = prepared.unwrap_or_else(|r| panic!("{what}: {r}"));
    let side = profile.fit.side as usize;
    assert_eq!(prepared.tensor.len(), 12 * side * side, "{what}");
    assert!(
        prepared
            .tensor
            .as_chunks::<4>()
            .0
            .iter()
            .all(|v| f32::from_le_bytes(*v).is_finite())
    );
    peak
}

fn random_frames(seed: u64, count: u64) {
    let mut rng = Rng::new(seed);
    let profiles = input_profiles();
    for index in 0..count {
        let format = match rng.below(3) {
            0 => FrameFormat::Rgb8,
            1 => FrameFormat::Bgr8,
            _ => nv12(&mut rng),
        };
        let (mut w, mut h) = (1 + rng.below(700) as u32, 1 + rng.below(700) as u32);
        if matches!(format, FrameFormat::Nv12(_)) {
            w += w % 2;
            h += h % 2;
        }
        let length = frame_length(format, w, h).expect("admitted") as usize;
        let data = pattern(&mut rng, length);
        let (name, profile) = profiles[rng.below(profiles.len() as u64) as usize];
        prepare_one(
            &format!("F12 frame seed {seed} input {index} {name} {w}x{h}"),
            &profile,
            format,
            w,
            h,
            &data,
        );
    }
}

#[test]
fn f12_random_frames_through_every_input_half_stay_within_the_bounds() {
    random_frames(seed(0x5434_6631_3200), iterations(256));
}

#[test]
fn f12_frames_at_the_limits_stay_within_the_bounds() {
    let mut rng = Rng::new(0x004c_494d_4954);
    let colour = Nv12Colour {
        matrix: ColourMatrix::Bt709,
        range: ColourRange::Limited,
    };
    let limits = [
        (FrameFormat::Rgb8, 16384, 4096),
        (FrameFormat::Bgr8, 16384, 4096),
        (FrameFormat::Nv12(colour), 16384, 4096),
        (FrameFormat::Rgb8, 1, 16384),
        (FrameFormat::Rgb8, 16384, 1),
        (FrameFormat::Nv12(colour), 8192, 8192),
    ];
    let mut peaks = Vec::new();
    for (format, w, h) in limits {
        let length = frame_length(format, w, h).expect("admitted") as usize;
        let data = pattern(&mut rng, length);
        for (name, profile) in input_profiles() {
            let what = format!("F12 limit {format:?} {w}x{h} {name}");
            let peak = prepare_one(&what, &profile, format, w, h, &data);
            peaks.push((what, peak));
        }
    }
    for (what, peak) in peaks {
        println!("{what}: peak {peak} B");
    }
}

/// **The work bound rejects a path whose cost outgrows its input**: a linear variant passes, a
/// quadratic one (an allocation for every pair of units) fails the counted bound, and one that
/// keeps what it allocates fails the peak bound.
///
/// **Mutation.** Take the comparison out of `assert_work_within`: the quadratic variant passes.
#[test]
fn the_work_bound_fails_a_quadratic_and_a_leaking_variant() {
    use std::hint::black_box;
    let units = 200;
    let (_, _, linear) = bounded("linear", 1 << 20, || {
        for _ in 0..units {
            black_box(Box::new(0_u64));
        }
    });
    assert_work_within("linear", linear, units, 1, 4);
    let (_, _, quadratic) = bounded("quadratic", 1 << 20, || {
        for _ in 0..units {
            for _ in 0..units {
                black_box(Box::new(0_u64));
            }
        }
    });
    let quadratic =
        std::panic::catch_unwind(|| assert_work_within("quadratic", quadratic, units, 1, 4));
    assert!(
        quadratic.is_err(),
        "units squared allocations pass a linear bound"
    );
    let leaking = std::panic::catch_unwind(|| {
        bounded("leaking", 1 << 10, || {
            let mut kept = Vec::new();
            for _ in 0..units {
                kept.push(vec![0_u8; 1 << 10]);
            }
            kept
        })
    });
    assert!(leaking.is_err(), "bytes kept past the peak bound pass");
}

// ---- F12: graph outputs -------------------------------------------------------------------------

fn random_outputs(seed: u64, count: u64) -> usize {
    let mut rng = Rng::new(seed);
    let fits = [
        FitKind::Stretch,
        FitKind::LetterboxCentred,
        FitKind::LetterboxTopLeft,
    ];
    let mut largest = 0;
    for index in 0..count {
        let what = format!("F12 outputs seed {seed} input {index}");
        let mut heads = zero_yunet();
        let special = rng.pick(&[0, 2, 20, 60]);
        let every_score_high = rng.chance(40);
        for (name, values) in &mut heads {
            let score = name.starts_with("cls") || name.starts_with("obj");
            for v in values.iter_mut() {
                *v = if score && every_score_high && !rng.chance(special) {
                    1.0
                } else {
                    rng.value(special)
                };
            }
        }
        let ports = port_bytes(&heads);
        let views: Vec<&[u8]> = ports.iter().map(Vec::as_slice).collect();
        let w = 1 + rng.below(16384) as u32;
        let h = (1 + rng.below(16384) as u32).min((1 << 26) / w).max(1);
        let spec = FitSpec {
            kind: rng.pick(&fits),
            side: 640,
            pad: 114,
        };
        let frame = geometry(w, h, &spec).expect("valid geometry");
        let score = rng.chance(50).then(|| rng.below(1001) as f64 / 1000.0);
        let iou = rng.chance(50).then(|| rng.below(1001) as f64 / 1000.0);
        let thresholds = YUNET.thresholds(score, iou).expect("in [0, 1]");
        let (answer, peak, count) = bounded(&what, DECODE_BOUND, || {
            YUNET.answer(&views, &frame, thresholds)
        });
        assert_work_within(
            &what,
            count,
            8_400,
            ALLOCATIONS_PER_CANDIDATE,
            ALLOCATIONS_FIXED,
        );
        largest = largest.max(peak);
        let answer = answer.unwrap_or_else(|r| panic!("{what}: {r}"));
        assert!(
            answer.candidates <= 8400 && answer.detections.len() <= MAX_CANDIDATES,
            "{what}"
        );
        assert_eq!(
            answer.cut,
            answer.candidates.saturating_sub(MAX_CANDIDATES),
            "{what}"
        );
        assert_clean(&answer.detections);
        let (fw, fh) = (w as f32, h as f32);
        for d in &answer.detections {
            let [x1, y1, x2, y2] = d.bbox;
            assert!(
                (0.0..=fw).contains(&x1) && (0.0..=fw).contains(&x2),
                "{what}: {d:?}"
            );
            assert!(
                (0.0..=fh).contains(&y1) && (0.0..=fh).contains(&y2),
                "{what}: {d:?}"
            );
            if let DetectionPayload::Keypoints(points) = &d.payload {
                for p in points.iter().flatten() {
                    assert!(
                        (0.0..=fw).contains(&p.x) && (0.0..=fh).contains(&p.y),
                        "{what}"
                    );
                }
            }
        }
    }
    largest
}

#[test]
fn f12_random_yunet_outputs_give_finite_answers_inside_the_frame() {
    let largest = random_outputs(seed(0x4f55_5450_5554), iterations(256));
    println!("F12 outputs: largest peak {largest} B, bound {DECODE_BOUND} B");
}

#[test]
#[ignore = "the long run; TENTA_FUZZ_ITERATIONS and TENTA_FUZZ_SEED set its size and seed"]
fn long_run() {
    let seed = seed(7);
    let count = iterations(10_000);
    random_frames(seed, count);
    let largest = random_outputs(seed, count);
    println!(
        "long run: seed {seed}, {count} frames and {count} output sets; largest decode peak {largest} B"
    );
}

// ---- S4-C13: refusals before any allocation -----------------------------------------------------

#[test]
fn c13_every_refusal_allocates_nothing() {
    let nv12 = FrameFormat::Nv12(Nv12Colour {
        matrix: ColourMatrix::Bt601,
        range: ColourRange::Full,
    });
    let over = vec![0_u8; 16385 * 3];
    type Case<'a> = (
        &'a str,
        FrameFormat,
        u32,
        u32,
        &'a [u8],
        TensorProcessorRefusal,
    );
    let frames: [Case<'_>; 7] = [
        (
            "frame_zero_width",
            FrameFormat::Rgb8,
            0,
            5,
            &[],
            TensorProcessorRefusal::FrameExtent,
        ),
        (
            "frame_side_over_cap",
            FrameFormat::Rgb8,
            16385,
            1,
            &over,
            TensorProcessorRefusal::FrameExtent,
        ),
        (
            "frame_pixels_over_cap",
            FrameFormat::Rgb8,
            16384,
            4097,
            &[],
            TensorProcessorRefusal::FrameExtent,
        ),
        (
            "frame_length_short",
            FrameFormat::Rgb8,
            2,
            2,
            &[0; 11],
            TensorProcessorRefusal::FrameLength,
        ),
        (
            "frame_length_long",
            FrameFormat::Rgb8,
            2,
            2,
            &[0; 13],
            TensorProcessorRefusal::FrameLength,
        ),
        (
            "nv12_odd_width",
            nv12,
            3,
            2,
            &[0; 9],
            TensorProcessorRefusal::FrameExtent,
        ),
        (
            "nv12_length",
            nv12,
            2,
            2,
            &[0; 5],
            TensorProcessorRefusal::FrameLength,
        ),
    ];
    for (name, format, w, h, data, rule) in frames {
        let (result, peak, count) = bounded(name, 0, || Frame::new(format, w, h, data).map(|_| ()));
        assert_eq!((result, peak, count), (Err(rule), 0, 0), "{name}");
    }
    let data = [0_u8; 12];
    let frame = Frame::new(FrameFormat::Bgr8, 2, 2, &data).unwrap();
    let only_rgb = Profile {
        accepts: [true, false, false],
        ..YUNET
    };
    let (result, _, count) = bounded("format", 0, || only_rgb.prepare(&frame).map(|_| ()));
    assert_eq!(
        (result, count),
        (Err(TensorProcessorRefusal::FrameFormat), 0)
    );
    let heads = zero_yunet();
    let ports = port_bytes(&heads);
    let short: Vec<&[u8]> = ports.iter().take(11).map(Vec::as_slice).collect();
    let stretch = Geometry::Stretch {
        w: 1,
        h: 1,
        side: 640,
    };
    let thresholds = YUNET.thresholds(None, None).unwrap();
    let (result, _, count) = bounded("ports", 0, || {
        YUNET.answer(&short, &stretch, thresholds).map(|_| ())
    });
    assert!(matches!(result, Err(TensorProcessorRefusal::ProfilePorts { .. })) && count == 0);
    let mut truncated: Vec<&[u8]> = ports.iter().map(Vec::as_slice).collect();
    truncated[9] = &ports[9][..ports[9].len() - 4];
    let (result, _, count) = bounded("length", 0, || {
        YUNET.answer(&truncated, &stretch, thresholds).map(|_| ())
    });
    assert!(
        matches!(
            result,
            Err(TensorProcessorRefusal::ProfilePorts { port: 9, .. })
        ) && count == 0
    );
    let (result, _, count) = bounded("override", 0, || {
        YUNET.thresholds(Some(1.5), None).map(|_| ())
    });
    assert_eq!((result, count), (Err(TensorProcessorRefusal::Override), 0));
}

#[test]
fn image_stages_refuse_invalid_extents_before_allocating() {
    for (width, height) in [
        (0, 1),
        (1, 0),
        (16385, 1),
        (16384, 4097),
        (usize::MAX, usize::MAX),
    ] {
        let (result, peak, count) = bounded("normalise extent", 0, || {
            normalise(&[], ChannelOrder::Rgb, width, height, &YUNET.normalise).map(|_| ())
        });
        assert_eq!(
            (result, peak, count),
            (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
        );
        let (result, peak, count) = bounded("resize source extent", 0, || {
            resize_q8(&[], width, height, 1, 1).map(|_| ())
        });
        assert_eq!(
            (result, peak, count),
            (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
        );
        let (result, peak, count) = bounded("resize destination extent", 0, || {
            resize_q8(&[1, 2, 3], 1, 1, width, height).map(|_| ())
        });
        assert_eq!(
            (result, peak, count),
            (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
        );
    }
}

#[test]
fn fit_and_geometry_refuse_zero_or_excessive_canvases_before_allocating() {
    for kind in [
        FitKind::Stretch,
        FitKind::LetterboxCentred,
        FitKind::LetterboxTopLeft,
    ] {
        for side in [0, 8193, u32::MAX] {
            let spec = FitSpec { kind, side, pad: 0 };
            let (result, peak, count) =
                bounded("fit canvas", 0, || fit(&[1, 2, 3], 1, 1, &spec).map(|_| ()));
            assert_eq!(
                (result, peak, count),
                (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
            );
            assert_eq!(
                geometry(1, 1, &spec),
                Err(TensorProcessorRefusal::FrameExtent)
            );
        }
        let spec = FitSpec {
            kind,
            side: 640,
            pad: 0,
        };
        for (w, h) in [
            (0, 1),
            (1, 0),
            (16385, 1),
            (16384, 4097),
            (u32::MAX, u32::MAX),
        ] {
            assert_eq!(
                geometry(w, h, &spec),
                Err(TensorProcessorRefusal::FrameExtent)
            );
        }
    }
}

#[test]
fn normalise_refuses_short_or_long_canvases_before_allocating() {
    for canvas in [
        &[1, 2, 3][..],
        &[1, 2, 3, 4, 5][..],
        &[1, 2, 3, 4, 5, 6, 7][..],
    ] {
        let (result, peak, count) = bounded("normalise length", 0, || {
            normalise(canvas, ChannelOrder::Rgb, 2, 1, &YUNET.normalise).map(|_| ())
        });
        assert_eq!(
            (result, peak, count),
            (Err(TensorProcessorRefusal::FrameLength), 0, 0)
        );
    }
}

#[test]
fn a_profile_refuses_its_invalid_canvas_before_the_nv12_conversion() {
    let bytes = [0_u8; 6];
    let frame = Frame::new(
        FrameFormat::Nv12(Nv12Colour {
            matrix: ColourMatrix::Bt709,
            range: ColourRange::Limited,
        }),
        2,
        2,
        &bytes,
    )
    .unwrap();
    let profile = Profile {
        fit: FitSpec {
            side: 0,
            ..YUNET.fit
        },
        ..YUNET
    };
    let (result, peak, count) =
        bounded("profile canvas", 0, || profile.prepare(&frame).map(|_| ()));
    assert_eq!(
        (result, peak, count),
        (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
    );
}

#[test]
fn c13_s4b_dictionary_ctc_and_decoder_refusals_allocate_nothing() {
    use tenta_tensor_processors::{
        CtcDecoder, Dictionary, MAX_DICTIONARY_BYTES, SCRFD, YoloLayout, YoloSpec, decode_scrfd,
        decode_yolo, decode_yolox,
    };
    let over = vec![b'a'; MAX_DICTIONARY_BYTES + 1];
    for (raw, refusal) in [
        (over.as_slice(), TensorProcessorRefusal::DictionaryExtent),
        (
            b"\xff".as_slice(),
            TensorProcessorRefusal::DictionaryEncoding,
        ),
    ] {
        let (result, peak, count) =
            bounded("dictionary", 0, || Dictionary::from_bytes(raw).map(|_| ()));
        assert_eq!((result, peak, count), (Err(refusal), 0, 0));
    }
    let dictionary = Dictionary::from_bytes(b"a\nb\n").unwrap();
    for (steps, classes, refusal) in [
        (1, 3, TensorProcessorRefusal::CtcClasses),
        (0, 4, TensorProcessorRefusal::CtcExtent),
        (4097, 4, TensorProcessorRefusal::CtcExtent),
    ] {
        let (result, peak, count) = bounded("CTC admission", 0, || {
            CtcDecoder::new(&dictionary, steps, classes, 0.5).map(|_| ())
        });
        assert_eq!((result, peak, count), (Err(refusal), 0, 0));
    }
    let many = vec![b'\n'; 65535];
    let dictionary = Dictionary::from_bytes(&many).unwrap();
    let (result, peak, count) = bounded("CTC classes bound", 0, || {
        CtcDecoder::new(&dictionary, 1, 65537, 0.5).map(|_| ())
    });
    assert_eq!(
        (result, peak, count),
        (Err(TensorProcessorRefusal::CtcExtent), 0, 0)
    );
    let dictionary = Dictionary::from_bytes(b"a\nb\n").unwrap();
    let decoder = CtcDecoder::new(&dictionary, 1, 4, 0.5).unwrap();
    for bytes in [&[0_u8; 15][..], &[0_u8; 17][..]] {
        let (result, peak, count) = bounded("CTC output", 0, || {
            decoder
                .decode(bytes)
                .map(|_| ())
                .map_err(|error| match error {
                    tenta_tensor_processors::CtcDecodeFailure::Refused(refusal) => refusal,
                    _ => panic!("unexpected systemic failure"),
                })
        });
        assert_eq!(
            (result, peak, count),
            (
                Err(TensorProcessorRefusal::ProfilePorts {
                    port: 0,
                    mismatch: tenta_tensor_processors::PortMismatch::Shape
                }),
                0,
                0
            )
        );
    }
    let mut outputs: Vec<Vec<u8>> = SCRFD
        .ports
        .iter()
        .map(|p| vec![0; p.dims.iter().product::<u64>() as usize * 4])
        .collect();
    // An early valid high score cannot allocate a candidate before the later malformed port.
    outputs[0][..4].copy_from_slice(&1.0_f32.to_le_bytes());
    let mut views: Vec<&[u8]> = outputs.iter().map(Vec::as_slice).collect();
    views[8] = &outputs[8][..outputs[8].len() - 1];
    let (result, peak, count) = bounded("SCRFD late port", 0, || {
        decode_scrfd(&views, 640, 0.5).map(|_| ())
    });
    assert_eq!(
        (result, peak, count),
        (
            Err(TensorProcessorRefusal::ProfilePorts {
                port: 8,
                mismatch: tenta_tensor_processors::PortMismatch::Shape
            }),
            0,
            0
        )
    );
    let spec = YoloSpec {
        layout: YoloLayout::AttributesFirst,
        keypoints: usize::MAX,
        keypoint_minimum: None,
    };
    let (result, peak, count) = bounded("YOLO geometry overflow", 0, || {
        decode_yolo(&[], usize::MAX, spec, 0.5).map(|_| ())
    });
    assert_eq!(
        (result, peak, count),
        (
            Err(TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: tenta_tensor_processors::PortMismatch::Shape
            }),
            0,
            0
        )
    );
    let (result, peak, count) = bounded("YOLOX output", 0, || {
        decode_yolox(&[], 416, 0.35, None).map(|_| ())
    });
    assert_eq!(
        (result, peak, count),
        (
            Err(TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: tenta_tensor_processors::PortMismatch::Shape
            }),
            0,
            0
        )
    );
    for side in [0, 8193, u32::MAX] {
        let (result, peak, count) = bounded("SCRFD extent", 0, || {
            decode_scrfd(&[], side, 0.5).map(|_| ())
        });
        assert_eq!(
            (result, peak, count),
            (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
        );
        let (result, peak, count) = bounded("YOLOX extent", 0, || {
            decode_yolox(&[], side, 0.35, None).map(|_| ())
        });
        assert_eq!(
            (result, peak, count),
            (Err(TensorProcessorRefusal::FrameExtent), 0, 0)
        );
    }
}

fn random_s4b_outputs(seed: u64, count: u64) {
    use tenta_tensor_processors::{CtcDecoder, Dictionary, SCRFD, YOLO_FACE, YOLO_POSE, YOLOX};
    let mut rng = Rng::new(seed);
    for index in 0..count {
        let profile = [SCRFD, YOLO_FACE, YOLO_POSE, YOLOX][index as usize % 4];
        let special = rng.pick(&[0, 2, 20, 60]);
        let values: Vec<Vec<u8>> = profile
            .ports
            .iter()
            .map(|p| {
                (0..p.dims.iter().product::<u64>())
                    .flat_map(|_| rng.value(special).to_le_bytes())
                    .collect()
            })
            .collect();
        let views: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
        let w = 1 + rng.below(16384) as u32;
        let h = (1 + rng.below(16384) as u32).min((1 << 26) / w).max(1);
        let g = geometry(w, h, &profile.fit).unwrap();
        let thresholds = profile
            .thresholds(
                Some(rng.below(1001) as f64 / 1000.0),
                Some(rng.below(1001) as f64 / 1000.0),
            )
            .unwrap();
        let anchors = if index % 4 == 0 {
            16800
        } else if index % 4 == 3 {
            3549
        } else {
            8400
        };
        let points = if index % 4 == 0 {
            5
        } else if index % 4 == 2 {
            17
        } else {
            0
        };
        let bound = 4 * anchors * (40 + 24 * points) + PEAK_FIXED;
        let what = format!("F12 S4b seed {seed} input {index} {}", profile.name);
        let (result, peak, count) =
            bounded(&what, bound, || profile.answer(&views, &g, thresholds));
        assert_work_within(
            &what,
            count,
            anchors,
            ALLOCATIONS_PER_CANDIDATE,
            ALLOCATIONS_FIXED,
        );
        let answer = result.unwrap_or_else(|r| panic!("{what}: {r}"));
        assert!(answer.candidates <= anchors && answer.detections.len() <= MAX_CANDIDATES);
        assert_eq!(answer.cut, answer.candidates.saturating_sub(MAX_CANDIDATES));
        assert_clean(&answer.detections);
        println!("{what}: peak {peak} B / {bound} B");
        for detection in &answer.detections {
            for [x, y] in detection
                .bbox
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| [v[0], v[1]])
            {
                assert!((0.0..=w as f32).contains(&x) && (0.0..=h as f32).contains(&y));
            }
        }
        let dictionary = Dictionary::from_bytes(b"a\nb\nc\n").unwrap();
        let steps = 1 + rng.below(128) as usize;
        let values: Vec<u8> = (0..steps * 5)
            .flat_map(|_| rng.value(special).to_le_bytes())
            .collect();
        let decoder =
            CtcDecoder::new(&dictionary, steps, 5, rng.below(1001) as f32 / 1000.0).unwrap();
        let (result, _, count) = bounded("F12 CTC", PEAK_FIXED + steps * 3, || {
            decoder.decode(&values)
        });
        assert_work_within("F12 CTC", count, steps, 1, 4);
        let line = result.unwrap();
        assert!(
            line.score
                .is_none_or(|s| s.is_finite() && s.to_bits() != 0x8000_0000)
        );
        assert!(line.text.as_ref().is_none_or(|s| !s.trim().is_empty()));
    }
}

#[test]
fn f12_s4b_random_outputs_and_ctc_stay_within_the_peak_bound() {
    random_s4b_outputs(seed(0x5344_3442), iterations(256));
}

#[test]
#[ignore = "the long run; TENTA_FUZZ_ITERATIONS and TENTA_FUZZ_SEED set its size and seed"]
fn s4b_long_run() {
    random_s4b_outputs(seed(7), iterations(10000));
}

#[test]
fn ctc_demand_matches_owned_heap_and_bounds_real_output_allocations() {
    use tenta_tensor_processors::{CtcDecoder, Dictionary, MAX_CTC_STEPS, MAX_DICTIONARY_BYTES};
    let raw = [vec![b'a'; 31], b"\nb\n".to_vec()].concat();
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let dictionary = Dictionary::from_bytes(&raw).unwrap();
    let (_, retained, _, _) = TRACK.with(|track| {
        let state = track.get();
        track.set((false, 0, 0, 0));
        state
    });
    assert_eq!(dictionary.heap_bytes(), Some(retained));
    let mut steps = Vec::new();
    for _ in 0..4 {
        steps.extend_from_slice(&[0.0_f32, 0.9, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0]);
    }
    let probabilities: Vec<u8> = steps.into_iter().flat_map(|v| v.to_le_bytes()).collect();
    let decoder = CtcDecoder::new(&dictionary, 8, 4, 0.5).unwrap();
    let demand = decoder.memory_demand().unwrap();
    assert_eq!(
        (
            demand.dictionary_heap_bytes,
            demand.input_bytes,
            demand.maximum_text_bytes
        ),
        (retained, probabilities.len(), 128)
    );
    let (result, peak, _) = bounded(
        "CTC real text ownership",
        demand.emitted_entries_bytes + demand.maximum_text_bytes,
        || decoder.decode(&probabilities),
    );
    let line = result.unwrap();
    assert_eq!(line.text.as_ref().unwrap().len(), 128);
    assert_eq!(
        peak,
        demand.emitted_entries_bytes + demand.maximum_text_bytes
    );
    let raw = vec![b'a'; MAX_DICTIONARY_BYTES];
    let dictionary = Dictionary::from_bytes(&raw).unwrap();
    let decoder = CtcDecoder::new(&dictionary, MAX_CTC_STEPS, 3, 0.5).unwrap();
    let demand = decoder.memory_demand().unwrap();
    assert_eq!(
        demand.maximum_text_bytes,
        2048 * MAX_DICTIONARY_BYTES + 2048
    );
    assert!(demand.dictionary_heap_bytes > MAX_DICTIONARY_BYTES);
    // Geometry-only demand is checked without allocating the roughly 2 GiB output.
    assert!(demand.peak_bytes().is_some());
    let pinned = Dictionary::ppocrv5().unwrap();
    let decoder = CtcDecoder::new(&pinned, 40, 18385, 0.5).unwrap();
    let demand = decoder.memory_demand().unwrap();
    println!(
        "pinned dictionary heap={} B; T40 text={} B; request refs={} B; input={} B",
        demand.dictionary_heap_bytes,
        demand.maximum_text_bytes,
        demand.emitted_entries_bytes,
        demand.input_bytes
    );
    assert!(demand.dictionary_heap_bytes > 74012 && demand.maximum_text_bytes == 320);
}

#[test]
fn ctc_allocator_failures_preserve_the_systemic_cause_and_leave_no_retained_state() {
    use std::error::Error;
    use tenta_tensor_processors::{CtcDecodeFailure, CtcDecoder, Dictionary};
    let dictionary = Dictionary::from_bytes(b"a\nb\n").unwrap();
    let decoder = CtcDecoder::new(&dictionary, 2, 4, 0.5).unwrap();
    let input: Vec<u8> = [0.0_f32, 0.9, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for allocation in [1, 2] {
        FAIL_ALLOCATION.with(|fail| fail.set(allocation));
        let result = decoder.decode(&input);
        FAIL_ALLOCATION.with(|fail| fail.set(0));
        let error = result.unwrap_err();
        assert!(matches!(error, CtcDecodeFailure::Allocation(_)));
        assert!(
            error
                .source()
                .unwrap()
                .is::<std::collections::TryReserveError>()
        );
        assert_eq!(decoder.decode(&input).unwrap().text.as_deref(), Some("ab"));
    }
}

#[test]
fn every_builtin_detector_anchor_above_threshold_reports_the_candidate_cap() {
    use tenta_tensor_processors::{SCRFD, YOLO_FACE, YOLO_POSE, YOLOX};
    for (profile, anchors, points) in [
        (SCRFD, 16800, 5),
        (YOLO_FACE, 8400, 0),
        (YOLO_POSE, 8400, 17),
        (YOLOX, 3549, 0),
    ] {
        let values: Vec<Vec<u8>> = profile
            .ports
            .iter()
            .map(|p| {
                (0..p.dims.iter().product::<u64>())
                    .flat_map(|_| 1.0_f32.to_le_bytes())
                    .collect()
            })
            .collect();
        let views: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
        let g = geometry(profile.fit.side, profile.fit.side, &profile.fit).unwrap();
        let bound = 4 * anchors * (40 + 24 * points) + PEAK_FIXED;
        let (result, peak, count) = bounded(profile.name, bound, || {
            profile.answer(&views, &g, profile.thresholds(None, None).unwrap())
        });
        assert_work_within(
            profile.name,
            count,
            anchors,
            ALLOCATIONS_PER_CANDIDATE,
            ALLOCATIONS_FIXED,
        );
        let response = result.unwrap();
        assert_eq!(response.candidates, anchors);
        assert_eq!(response.cut, anchors.saturating_sub(MAX_CANDIDATES));
        assert!(response.detections.len() <= MAX_CANDIDATES);
        assert_clean(&response.detections);
        println!(
            "{}: all {anchors} anchors; cap cut {}; peak {peak} B / {bound} B",
            profile.name, response.cut
        );
    }
}
