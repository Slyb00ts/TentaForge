// =============================================================================
// File: common/mod.rs
// Description: What the S4 processor tests share: the oracle's seeded generators (SplitMix64 draws, frames, YuNet head outputs), the golden files, the profiles' input halves and the answer-line format of `s4_oracle.py`.
// Example: let frame = common::frame_bytes(4000, 640 * 480 * 3);
// =============================================================================
#![allow(dead_code)]

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tenta_tensor_processors::{Detection, DetectionPayload, Profile, YUNET};

/// Asserts that a counted amount of work (allocations, or any count the caller makes) stays within
/// `fixed + per_unit * units`, with `units` the size of the input in the work units the function
/// processes. A path whose cost grows faster than its input exceeds the line however fast the
/// machine is. Counts made on other threads than the caller's are not seen by a thread-local counter.
pub fn assert_work_within(
    what: &str,
    measured: usize,
    units: usize,
    per_unit: usize,
    fixed: usize,
) {
    let limit = fixed.saturating_add(per_unit.saturating_mul(units));
    assert!(
        measured <= limit,
        "{what}: {measured} against {limit} ({fixed} + {per_unit} x {units})"
    );
}

/// The fixture copies of the S4 goldens (`evidence/TF-P02-080/s4-onnx-processors-readiness-20261007/
/// goldens`, byte for byte, and the S4a chain goldens).
pub fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/s4")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn text(name: &str) -> String {
    String::from_utf8(fixture(name)).expect("utf-8")
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// The `key=value` words of a golden line.
pub fn fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .collect()
}

/// `count` SplitMix64 draws from `seed` (the S3 corpus generator): draw `i` is the finalizer of
/// `seed + (i + 1) · γ`.
pub fn draws(seed: u64, count: usize) -> Vec<u64> {
    (1..=count as u64)
        .map(|i| tenta_rng::split_mix64(seed.wrapping_add(tenta_rng::GOLDEN_GAMMA.wrapping_mul(i))))
        .collect()
}

/// The seeded frame of processors.md §9: byte `i` is the top byte of draw `i`.
pub fn frame_bytes(seed: u64, count: usize) -> Vec<u8> {
    draws(seed, count)
        .into_iter()
        .map(|z| (z >> 56) as u8)
        .collect()
}

/// `(z ≫ 40) / 2²⁴`, exact in binary64.
#[allow(clippy::cast_precision_loss)]
pub fn unit(z: u64) -> f64 {
    (z >> 40) as f64 / 16_777_216.0
}

/// `((z ≫ 40) − 2²³) / 2^shift`, exact in binary64.
#[allow(clippy::cast_precision_loss)]
pub fn centred(z: u64, shift: i32) -> f64 {
    ((z >> 40) as f64 - 8_388_608.0) / f64::from(2_i32).powi(shift)
}

/// YuNet's ports in port order (`YUNET_PORTS`), as name → values.
pub type Heads = BTreeMap<&'static str, Vec<f32>>;

/// `heads_yunet(seed)` of the oracle: per stride, `cls`, `obj`, `bbox`, `kps` in draw order.
#[allow(clippy::cast_possible_truncation)]
pub fn heads_yunet(seed: u64) -> Heads {
    let mut it = draws(seed, 8400 * 16).into_iter();
    let mut heads = Heads::new();
    for (stride, names) in [
        (8, ["cls_8", "obj_8", "bbox_8", "kps_8"]),
        (16, ["cls_16", "obj_16", "bbox_16", "kps_16"]),
        (32, ["cls_32", "obj_32", "bbox_32", "kps_32"]),
    ] {
        let n = (640 / stride) * (640 / stride);
        let mut take = |count: usize, f: &dyn Fn(u64) -> f64| -> Vec<f32> {
            (0..count)
                .map(|_| f(it.next().expect("a draw")) as f32)
                .collect()
        };
        // Python's `x ** 0.25` is the C library's `pow`, which `powf` calls too.
        heads.insert(names[0], take(n, &|z| unit(z).powf(0.25)));
        heads.insert(names[1], take(n, &|z| unit(z).powf(0.25)));
        heads.insert(names[2], take(4 * n, &|z| centred(z, 23)));
        heads.insert(names[3], take(10 * n, &|z| centred(z, 22)));
    }
    heads
}

/// Zero YuNet outputs (`zero_yunet()`).
pub fn zero_yunet() -> Heads {
    let mut heads = Heads::new();
    for (name, width) in tenta_tensor_processors::YUNET_PORTS {
        let stride: usize = name.rsplit('_').next().unwrap().parse().unwrap();
        heads.insert(name, vec![0.0; (640 / stride) * (640 / stride) * width]);
    }
    heads
}

/// The heads as the twelve little-endian ports, in port order.
pub fn port_bytes(heads: &Heads) -> Vec<Vec<u8>> {
    tenta_tensor_processors::YUNET_PORTS
        .iter()
        .map(|(name, _)| heads[name].iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect()
}

/// One answer line, exactly as `finish()` in `s4_oracle.py` writes it.
pub fn line(d: &Detection) -> String {
    let mut parts = vec![format!("{:08x}", d.score.to_bits()), "box".to_owned()];
    parts.extend(d.bbox.iter().map(|v| format!("{:08x}", v.to_bits())));
    match &d.payload {
        DetectionPayload::None => {}
        DetectionPayload::Class(class) => {
            parts.push("class".to_owned());
            parts.push(class.to_string());
        }
        DetectionPayload::Keypoints(points) if points.is_empty() => {}
        DetectionPayload::Keypoints(points) => {
            parts.push("kp".to_owned());
            for p in points {
                parts.push(match p {
                    None => "-".to_owned(),
                    Some(p) => {
                        let mut t = format!("{:08x},{:08x}", p.x.to_bits(), p.y.to_bits());
                        if let Some(s) = p.score {
                            t.push_str(&format!(",{:08x}", s.to_bits()));
                        }
                        t
                    }
                });
            }
        }
    }
    parts.join(" ")
}

/// `detection_digest()`: SHA-256 of the lines joined by `\n`, or of nothing.
pub fn digest(detections: &[Detection]) -> String {
    let lines: Vec<String> = detections.iter().map(line).collect();
    sha(lines.join("\n").as_bytes())
}

/// S4-C41: every value of an answer is finite after the binary32 rounding, and no zero is
/// negative. The writer guarantees it; this checks the guarantee on every golden answer.
pub fn assert_clean(detections: &[Detection]) {
    let check = |v: f32| assert!(v.is_finite() && v.to_bits() != 0x8000_0000, "{v:e}");
    for d in detections {
        check(d.score);
        d.bbox.iter().copied().for_each(check);
        if let DetectionPayload::Keypoints(points) = &d.payload {
            for p in points.iter().flatten() {
                check(p.x);
                check(p.y);
                p.score.into_iter().for_each(check);
            }
        }
    }
}

/// The five production profiles in the independent oracle's `PROFILES` order.
pub fn input_profiles() -> Vec<(&'static str, Profile)> {
    vec![
        ("yunet", YUNET),
        ("scrfd", tenta_tensor_processors::SCRFD),
        ("yolo-face", tenta_tensor_processors::YOLO_FACE),
        ("yolo-pose", tenta_tensor_processors::YOLO_POSE),
        ("yolox", tenta_tensor_processors::YOLOX),
    ]
}

/// The oracle's `FIT_FRAMES`.
pub const FIT_FRAMES: [(u32, u32); 8] = [
    (1, 1),
    (3, 7),
    (640, 480),
    (480, 640),
    (1280, 720),
    (1000, 1000),
    (17, 2000),
    (2000, 17),
];
