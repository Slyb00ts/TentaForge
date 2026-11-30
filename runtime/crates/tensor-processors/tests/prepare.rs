// =============================================================================
// File: prepare.rs
// Description: The preparation engine and the fused JPEG decode -> resize (TF-P02-080 prepare SIMD/banding and slice D) against the reference definitions they replace: the same tensor bits at every instruction-set level and participant count, for every frame format and fit, every EXIF orientation, generated sampling/restart/progressive/multi-scan JPEG corpora, the fixtures and (ignored) a directory of photographs; the same refusal on corrupted files; every allocation within the demands, on the calling thread only.
// Example: cargo test -p tenta-tensor-processors --test prepare
//          TENTA_JPEG_PHOTOS=<dir> cargo test --release -p tenta-tensor-processors --test prepare -- --ignored
// =============================================================================

//! **The reference** is the code these stages had before the change, kept here verbatim in its
//! scalar form: `resize-q8` with its two-row walk, `fit`'s canvas, `normalise`'s per-byte table,
//! the orientation's full-image copy, and `profile.prepare` as `normalise(fit(frame))`. The JPEG
//! decode itself is the slice B/C decoder (`decode_rgb_at`, scalar), which the differential suite
//! holds to the `image-decode` v1 oracle. Every new way — the engine on 1, 2, 3 and 8
//! participants at every level, the fused decode likewise — must give the reference's bytes.

mod jpeg_writer;

use jpeg_writer::{Coding, Component, Rng, Scan, Spec, Style, coefficients, encode, quant_table};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_cpu_simd::topology::{CacheDomain, CpuTopology};
use tenta_cpu_simd::{Isa, WorkerPool};
use tenta_tensor_processors::jpeg::{decode_prepare_at, decode_prepare_leased, decode_rgb_at};
use tenta_tensor_processors::{
    ChannelOrder, ColourMatrix, ColourRange, FitKind, FitSpec, Frame, FrameFormat, Geometry,
    IMAGE_LIMITS, ImageHeader, ImageInput, InputElement, InputRefusal, NormaliseSpec, Nv12Colour,
    Profile, SCRFD, YOLO_FACE, YOLOX, YUNET, geometry, nv12_to_rgb,
};

// ---- a thread-local peak-counting allocator ---------------------------------------------------

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize)> = const { Cell::new((false, 0, 0)) };
}

// SAFETY: every call is forwarded unchanged to the system allocator; the thread-local counters are
// only read and written with `try_with`, so a call during thread teardown is still forwarded.
unsafe impl GlobalAlloc for PeakCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current)));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current)));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PEAK_COUNTING: PeakCounting = PeakCounting;

/// `work`'s result and its peak of live bytes on this thread above what was live before.
fn counted<T>(work: impl FnOnce() -> T) -> (T, usize) {
    TRACK.with(|track| track.set((true, 0, 0)));
    let result = work();
    let (_, _, peak) = TRACK.with(|track| track.replace((false, 0, 0)));
    (result, peak)
}

// ---- the reference definitions (the code before the change, scalar) ---------------------------

fn reference_plan(src: usize, dst: usize) -> Vec<(usize, u32)> {
    let scale = src as f64 / dst as f64;
    let last = src.saturating_sub(1);
    (0..dst)
        .map(|d| {
            let mut position = (d as f64 + 0.5) * scale - 0.5;
            if position < 0.0 {
                position = 0.0;
            }
            let left = position.floor();
            let fraction = position - left;
            let right_weight = (fraction * 256.0).round().clamp(0.0, 256.0) as u32;
            ((left as usize).min(last), right_weight)
        })
        .collect()
}

fn reference_blend(a: u8, b: u8, right_weight: u32) -> u8 {
    let left_weight = 256 - right_weight;
    ((u32::from(a) * left_weight + u32::from(b) * right_weight + 128) >> 8) as u8
}

fn reference_resize(data: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if (sw, sh) == (dw, dh) {
        return data.to_vec();
    }
    let columns = reference_plan(sw, dw);
    let rows = reference_plan(sh, dh);
    let horizontal = |index: usize| -> Vec<u8> {
        let source = &data[index * sw * 3..(index + 1) * sw * 3];
        let mut out = vec![0_u8; dw * 3];
        for (&(left, weight), out) in columns.iter().zip(out.as_chunks_mut::<3>().0.iter_mut()) {
            let right = (left + 1).min(sw - 1);
            for c in 0..3 {
                out[c] = reference_blend(source[3 * left + c], source[3 * right + c], weight);
            }
        }
        out
    };
    let mut resized = vec![0_u8; dw * dh * 3];
    for (&(top, weight), out) in rows.iter().zip(resized.chunks_exact_mut(dw * 3)) {
        let upper = horizontal(top);
        let lower = horizontal((top + 1).min(sh - 1));
        for ((o, &x), &y) in out.iter_mut().zip(&upper).zip(&lower) {
            *o = reference_blend(x, y, weight);
        }
    }
    resized
}

fn reference_fit(data: &[u8], w: u32, h: u32, spec: &FitSpec) -> (Vec<u8>, Geometry) {
    let geometry = geometry(w, h, spec).expect("geometry");
    let side = spec.side as usize;
    let (nw, nh, px, py) = match geometry {
        Geometry::Stretch { .. } => (spec.side, spec.side, 0, 0),
        Geometry::LetterboxCentred { nw, nh, px, py, .. } => (nw, nh, px, py),
        Geometry::LetterboxTopLeft { nw, nh, .. } => (nw, nh, 0, 0),
    };
    let (nw, nh, px, py) = (nw as usize, nh as usize, px as usize, py as usize);
    let content = reference_resize(data, w as usize, h as usize, nw, nh);
    let mut canvas = vec![spec.pad; side * side * 3];
    for (r, row) in content.chunks_exact(nw * 3).enumerate() {
        let at = ((py + r) * side + px) * 3;
        canvas[at..at + nw * 3].copy_from_slice(row);
    }
    (canvas, geometry)
}

fn reference_normalise(canvas: &[u8], canvas_order: ChannelOrder, spec: &NormaliseSpec) -> Vec<u8> {
    let plane = canvas.len() / 3;
    let flip = canvas_order != spec.order;
    let mut tensor = vec![0_u8; plane * 12];
    for c in 0..3 {
        let channel = if flip { 2 - c } else { c };
        for (i, pixel) in canvas.as_chunks::<3>().0.iter().enumerate() {
            let value = ((f32::from(pixel[channel]) / spec.divisor) - spec.mean[c]) / spec.std[c];
            tensor[4 * (c * plane + i)..4 * (c * plane + i) + 4]
                .copy_from_slice(&value.to_le_bytes());
        }
    }
    tensor
}

/// `profile.prepare` as it was: NV12 to RGB, `fit`, `normalise`.
fn reference_prepare(
    profile: &Profile,
    format: FrameFormat,
    w: u32,
    h: u32,
    data: &[u8],
) -> Vec<u8> {
    let (rgb, order) = match format {
        FrameFormat::Nv12(_) => (
            nv12_to_rgb(&Frame::new(format, w, h, data).expect("frame")).expect("rgb"),
            ChannelOrder::Rgb,
        ),
        FrameFormat::Bgr8 => (data.to_vec(), ChannelOrder::Bgr),
        FrameFormat::Rgb8 => (data.to_vec(), ChannelOrder::Rgb),
    };
    let (canvas, _) = reference_fit(&rgb, w, h, &profile.fit);
    reference_normalise(&canvas, order, &profile.normalise)
}

/// The EXIF orientation's full-image copy (TIFF 6.0, tag 274), as `image.rs` applies it.
fn reference_orient(stored: &[u8], w: usize, h: usize, value: u8) -> (Vec<u8>, usize, usize) {
    let (out_w, out_h) = if value >= 5 { (h, w) } else { (w, h) };
    let mut out = vec![0_u8; stored.len()];
    for (index, pixel) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x, y) = (index % out_w, index / out_w);
        let (sx, sy) = match value {
            2 => (w - 1 - x, y),
            3 => (w - 1 - x, h - 1 - y),
            4 => (x, h - 1 - y),
            5 => (y, x),
            6 => (y, h - 1 - x),
            7 => (w - 1 - y, h - 1 - x),
            8 => (w - 1 - y, x),
            _ => (x, y),
        };
        let at = 3 * (sy * w + sx);
        pixel.copy_from_slice(&stored[at..at + 3]);
    }
    (out, out_w, out_h)
}

/// The reference tensor of a JPEG for `profile`: the scalar one-thread decode, the orientation's
/// copy, the reference preparation.
fn reference_jpeg(bytes: &[u8], profile: &Profile) -> Result<(Vec<u8>, (u32, u32)), String> {
    let header = ImageHeader::read(bytes, &IMAGE_LIMITS).map_err(|r| r.to_string())?;
    let scalar = Isa::detect()
        .restricted_to(tenta_cpu_simd::SimdLevel::Scalar)
        .expect("the scalar level");
    let stored = decode_rgb_at(bytes, &header, scalar, &mut ()).map_err(|r| r.to_string())?;
    let (w, h) = header.stored();
    let (rgb, uw, uh) = reference_orient(
        &stored,
        w as usize,
        h as usize,
        header.orientation().value(),
    );
    let tensor = reference_prepare(profile, FrameFormat::Rgb8, uw as u32, uh as u32, &rgb);
    Ok((tensor, (uw as u32, uh as u32)))
}

// ---- the pool, the levels, the corpora ----------------------------------------------------------

/// The binary's pool, and a lock so that one test at a time leases from it.
fn pool() -> (&'static WorkerPool, MutexGuard<'static, ()>) {
    static POOL: OnceLock<WorkerPool> = OnceLock::new();
    static TURN: Mutex<()> = Mutex::new(());
    let pool = POOL.get_or_init(|| {
        WorkerPool::new(PoolConfig {
            workers: Some(7),
            load: LoadSignal::Ignore,
            pin_to_domains: false,
            topology: Some(CpuTopology::from_domains(
                vec![CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: 8,
                }],
                false,
            )),
            ..PoolConfig::default()
        })
    });
    (pool, TURN.lock().unwrap_or_else(PoisonError::into_inner))
}

const PARTICIPANTS: [usize; 4] = [1, 2, 3, 8];

fn levels() -> Vec<Isa> {
    let isa = Isa::detect();
    isa.available_levels()
        .map(|level| isa.restricted_to(level).expect("an available level"))
        .collect()
}

/// The profiles of every fit: YuNet stretches (640, RGB), SCRFD and YOLO-face letterbox centred
/// (640, pads 0 and 114), YOLOX letterboxes top-left (416, pad 114, a BGR tensor).
/// **Whether a tensor of bytes is the float tensor `reference` before its normalisation** (ADR-0045 amendment of
/// 2026-11-30, the byte input): three planes of a quarter the bytes, and every byte's normalised value in its plane's
/// channel, `((b / divisor) − mean[c]) / std[c]` in binary32, the reference's element to the bit. The graph loaded with
/// a byte input computes exactly that from the byte, so the two inputs are one to the model.
fn bytes_normalise_to(profile: &Profile, bytes: &[u8], reference: &[u8]) -> bool {
    let plane = bytes.len() / 3;
    let spec = &profile.normalise;
    bytes.len() * 4 == reference.len()
        && plane > 0
        && bytes
            .iter()
            .zip(reference.as_chunks::<4>().0)
            .enumerate()
            .all(|(at, (byte, want))| {
                let c = at / plane;
                (((f32::from(*byte) / spec.divisor) - spec.mean[c]) / spec.std[c]).to_le_bytes()
                    == *want
            })
}

fn profiles() -> [(&'static str, Profile); 4] {
    [
        ("yunet", YUNET),
        ("scrfd", SCRFD),
        ("yolo-face", YOLO_FACE),
        ("yolox", YOLOX),
    ]
}

/// `file` with an EXIF APP1 segment naming `orientation` right after its SOI (the first EXIF
/// segment names the orientation).
fn oriented(file: &[u8], orientation: u16) -> Vec<u8> {
    let mut tiff = b"Exif\0\0II*\0".to_vec();
    tiff.extend_from_slice(&8_u32.to_le_bytes());
    tiff.extend_from_slice(&1_u16.to_le_bytes());
    tiff.extend_from_slice(&274_u16.to_le_bytes());
    tiff.extend_from_slice(&3_u16.to_le_bytes());
    tiff.extend_from_slice(&1_u32.to_le_bytes());
    tiff.extend_from_slice(&orientation.to_le_bytes());
    tiff.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = file[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&(tiff.len() as u16 + 2).to_be_bytes());
    out.extend(tiff);
    out.extend_from_slice(&file[2..]);
    out
}

fn spec(
    width: u16,
    height: u16,
    factors: &[(u8, u8)],
    coding: Coding,
    scans: Vec<Scan>,
    restart: u16,
    rng: &mut Rng,
) -> Spec {
    let components: Vec<Component> = factors
        .iter()
        .enumerate()
        .map(|(i, &(h, v))| Component {
            id: i as u8 + 1,
            h,
            v,
            tq: (i.min(1)) as u8,
        })
        .collect();
    let tables = if components.len() > 1 { 2 } else { 1 };
    Spec {
        width,
        height,
        components,
        coding,
        scans,
        restart,
        quant: (0..tables)
            .map(|slot| (slot as u8, false, quant_table(rng, false)))
            .collect(),
        adobe: None,
        exif_orientation: None,
        jfif: true,
    }
}

/// Every way of preparing `bytes` fused — 1, 2, 3 and 8 participants at every level — must give the
/// reference tensor, geometry and upright size; a refusal must be the reference's.
fn fused_all_ways(
    pool: &WorkerPool,
    bytes: &[u8],
    profile: &Profile,
    participants: &[usize],
    label: &str,
) -> bool {
    let reference = reference_jpeg(bytes, profile);
    let header = match ImageHeader::read(bytes, &IMAGE_LIMITS) {
        Ok(header) => header,
        Err(refusal) => {
            assert_eq!(Err(refusal.to_string()), reference.map(|_| ()), "{label}");
            return false;
        }
    };
    for &count in participants {
        let mut lease = pool.lease(count);
        assert_eq!(lease.participants(), count, "{label}: the grant");
        for isa in levels() {
            let fused = decode_prepare_leased(bytes, &header, profile, isa, &mut lease);
            let what = format!("{label}: {count} participants at {}", isa.level().name());
            match (&fused, &reference) {
                (Ok(prepared), Ok((tensor, upright))) => {
                    assert!(prepared.tensor == *tensor, "{what}: the tensor differs");
                    let bytes = ImageInput::decode_leased(bytes, &header, profile, isa, &mut lease)
                        .expect("decoded")
                        .prepare_leased(profile, InputElement::Byte, isa, &mut lease)
                        .expect("prepared");
                    assert!(
                        bytes_normalise_to(profile, &bytes.tensor, tensor),
                        "{what}: the tensor of bytes differs"
                    );
                    assert_eq!(prepared.geometry.frame(), *upright, "{what}: the frame");
                    let (w, h) = *upright;
                    assert_eq!(
                        prepared.geometry,
                        geometry(w, h, &profile.fit).expect("geometry"),
                        "{what}: the geometry"
                    );
                }
                (Err(InputRefusal::Image(refusal)), Err(text)) => {
                    assert_eq!(&refusal.to_string(), text, "{what}: the refusal");
                }
                _ => panic!(
                    "{what}: {:?} against {:?}",
                    fused.as_ref().map(|_| ()),
                    reference.as_ref().map(|_| ())
                ),
            }
        }
    }
    reference.is_ok()
}

// ---- the engine ----------------------------------------------------------------------------------

/// **The engine gives the reference's tensor for every frame, on every participant count and level**:
/// `rgb8`, `bgr8` and NV12 frames of random sizes (up- and downscaled on either axis) and the
/// extremes (one pixel, one row, one column, the canvas size itself), through every fit.
///
/// **Mutations.** Start a band's canvas rows one row late, keep a band's two-row cache across bands,
/// drop the pad's left part or read the canvas channel unflipped: a tensor differs.
#[test]
fn the_engine_gives_the_reference_tensor_on_every_participant_count_and_level() {
    let (pool, _turn) = pool();
    let mut rng = Rng(0x0E46_14E5);
    let mut sizes: Vec<(u32, u32)> =
        vec![(1, 1), (1, 900), (900, 1), (640, 640), (416, 234), (2, 2)];
    for _ in 0..24 {
        sizes.push((1 + rng.below(1400) as u32, 1 + rng.below(1400) as u32));
    }
    let colour = Nv12Colour {
        matrix: ColourMatrix::Bt601,
        range: ColourRange::Full,
    };
    let mut compared = 0;
    for (i, &(w, h)) in sizes.iter().enumerate() {
        for format in [
            FrameFormat::Rgb8,
            FrameFormat::Bgr8,
            FrameFormat::Nv12(colour),
        ] {
            let (w, h) = match format {
                FrameFormat::Nv12(_) => (w + w % 2, h + h % 2),
                _ => (w, h),
            };
            let length =
                tenta_tensor_processors::frame_length(format, w, h).expect("admitted") as usize;
            let data: Vec<u8> = (0..length).map(|_| rng.next() as u8).collect();
            let frame = Frame::new(format, w, h, &data).expect("a frame");
            let (name, profile) = profiles()[(i + compared) % 4];
            let reference = reference_prepare(&profile, format, w, h, &data);
            assert!(
                profile.prepare(&frame).expect("prepared").tensor == reference,
                "{name} {format:?} {w}x{h}: prepare"
            );
            for count in PARTICIPANTS {
                let mut lease = pool.lease(count);
                assert_eq!(lease.participants(), count);
                for isa in levels() {
                    let prepared = profile
                        .prepare_leased(&frame, InputElement::F32, isa, &mut lease)
                        .expect("prepared");
                    assert!(
                        prepared.tensor == reference,
                        "{name} {format:?} {w}x{h}: {count} participants at {}",
                        isa.level().name()
                    );
                    let bytes = profile
                        .prepare_leased(&frame, InputElement::Byte, isa, &mut lease)
                        .expect("prepared");
                    assert_eq!(bytes.element, InputElement::Byte);
                    assert_eq!(
                        (bytes.dims, bytes.geometry),
                        (prepared.dims, prepared.geometry)
                    );
                    assert!(
                        bytes_normalise_to(&profile, &bytes.tensor, &reference),
                        "{name} {format:?} {w}x{h}: bytes, {count} participants at {}",
                        isa.level().name()
                    );
                }
            }
            compared += 1;
        }
    }
    assert_eq!(compared, 3 * sizes.len());
}

// ---- the fused decode -----------------------------------------------------------------------------

/// The samplings compared: grey, 4:4:4, the common subsamplings, a vertical-only filter and a
/// replicated component.
fn samplings() -> Vec<Vec<(u8, u8)>> {
    vec![
        vec![(1, 1)],
        vec![(1, 1), (1, 1), (1, 1)],
        vec![(2, 2), (1, 1), (1, 1)],
        vec![(2, 1), (1, 1), (1, 1)],
        vec![(1, 2), (1, 1), (1, 1)],
        vec![(4, 1), (1, 1), (1, 1)],
    ]
}

/// **The fused decode gives the reference's tensor in every orientation, on every participant count
/// and level**: every sampling above, sequential (with and without a restart interval), progressive
/// and multi-scan, at sizes that upscale both axes, downscale one, and downscale both (so most rows
/// are not wanted); all eight EXIF orientations; every fit.
///
/// **Mutations.** Map orientation 6 as 8 (or swap a mirror), rank the wanted rows from the bottom,
/// cut a chunk's compact rows one rank late, skip the last wanted row, or gather a transposed row's
/// columns unmirrored: a tensor differs or the decode reports too few rows.
#[test]
fn the_fused_decode_gives_the_reference_tensor_in_every_orientation() {
    let (pool, _turn) = pool();
    let mut rng = Rng(0x5D_2026_1013);
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for factors in samplings() {
        let n = factors.len();
        for (w, h) in [(130_u16, 97_u16), (700, 90), (1500, 1400)] {
            let row = w.div_ceil(8 * if n == 1 { 1 } else { u16::from(factors[0].0) });
            for (coding, scans, restart, what) in [
                (
                    Coding::Baseline,
                    vec![Scan::sequential((0..n).collect())],
                    0,
                    "baseline",
                ),
                (
                    Coding::Baseline,
                    vec![Scan::sequential((0..n).collect())],
                    row,
                    "restart",
                ),
                (
                    Coding::Progressive,
                    jpeg_writer::default_progression(n),
                    0,
                    "progressive",
                ),
            ] {
                // The large size once per sampling (progressive), to keep the run short.
                if w == 1500 && what != "progressive" && n != 1 {
                    continue;
                }
                let s = spec(w, h, &factors, coding, scans, restart, &mut rng);
                files.push((
                    format!("{what} {w}x{h} {factors:?}"),
                    encode(&s, &coefficients(&s, rng.next(), Style::Photo)),
                ));
            }
        }
    }
    let s = spec(
        200,
        150,
        &[(1, 1), (1, 1), (1, 1)],
        Coding::Baseline,
        vec![
            Scan::sequential(vec![0]),
            Scan::sequential(vec![2]),
            Scan::sequential(vec![1]),
        ],
        0,
        &mut rng,
    );
    files.push((
        "multi-scan 200x150".into(),
        encode(&s, &coefficients(&s, rng.next(), Style::Photo)),
    ));
    let mut compared = 0;
    for (i, (label, file)) in files.iter().enumerate() {
        for orientation in 1..=8_u16 {
            let (name, profile) = profiles()[(i + usize::from(orientation)) % 4];
            let bytes = oriented(file, orientation);
            let label = format!("{label} orientation {orientation} {name}");
            assert!(
                fused_all_ways(pool, &bytes, &profile, &PARTICIPANTS, &label),
                "{label}: decoded"
            );
            compared += 1;
        }
    }
    println!("{compared} fused decodes compared");
    assert!(compared >= 8 * 40, "{compared}");
}

/// **The committed fixtures in every orientation and every fit**, on 1 and 8 participants at every
/// level (their own EXIF orientation is overridden by the injected one; `tolstoy-orientation6.jpg`
/// also as it is).
#[test]
fn the_fixtures_give_the_reference_tensor_in_every_orientation() {
    let (pool, _turn) = pool();
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut decoded = 0;
    for name in [
        "antietam.jpg",
        "crop-444.jpg",
        "crop-gray.jpg",
        "crop.jpg",
        "crop-progressive.jpg",
        "gradient-1024-progressive.jpg",
        "tolstoy-444.jpg",
        "tolstoy-gray.jpg",
        "tolstoy.jpg",
        "tolstoy-orientation6.jpg",
        "tolstoy-progressive.jpg",
    ] {
        let file = std::fs::read(dir.join(name)).expect("fixture");
        let mut variants = vec![(0_u16, file.clone())];
        variants.extend((1..=8).map(|o| (o, oriented(&file, o))));
        for (orientation, bytes) in variants {
            for (profile_name, profile) in profiles() {
                let label = format!("{name} orientation {orientation} {profile_name}");
                if fused_all_ways(pool, &bytes, &profile, &[1, 8], &label) {
                    decoded += 1;
                }
            }
        }
    }
    assert_eq!(decoded, 11 * 9 * 4);
}

/// The entropy-coded data of a file's first scan.
fn scan_data(file: &[u8]) -> std::ops::Range<usize> {
    let mut at = 2;
    while at + 4 <= file.len() {
        let length = usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
        if file[at + 1] == 0xDA {
            return at + 2 + length..file.len() - 2;
        }
        at += 2 + length;
    }
    panic!("no scan");
}

/// **A corrupted file is refused by the fused decode exactly as by the whole decode**, or prepared to
/// the reference's tensor: flipped bits, stray `0xFF`s, inserted markers, deleted or noisy bytes and
/// truncations in the entropy-coded data, on 1 and 8 participants.
///
/// **Mutation.** Accept fewer wanted rows than the plan holds: a truncated file is prepared instead
/// of refused.
#[test]
fn a_corrupted_file_is_refused_the_same_fused() {
    let (pool, _turn) = pool();
    let mut rng = Rng(0xBAD_F00D);
    let mut bases = Vec::new();
    for (w, h, factors, coding, restart) in [
        (
            96_u16,
            120_u16,
            vec![(1_u8, 1_u8), (1, 1), (1, 1)],
            Coding::Baseline,
            12_u16,
        ),
        (96, 120, vec![(2, 2), (1, 1), (1, 1)], Coding::Baseline, 0),
        (64, 200, vec![(1, 1)], Coding::Baseline, 8),
        (64, 96, vec![(2, 2), (1, 1), (1, 1)], Coding::Progressive, 4),
    ] {
        let n = factors.len();
        let scans = if coding == Coding::Progressive {
            jpeg_writer::default_progression(n)
        } else {
            vec![Scan::sequential((0..n).collect())]
        };
        let s = spec(w, h, &factors, coding, scans, restart, &mut rng);
        bases.push(encode(&s, &coefficients(&s, rng.next(), Style::Photo)));
    }
    let (mut decoded, mut refused) = (0, 0);
    for round in 0..600 {
        let base = &bases[round % bases.len()];
        let mut file = base.clone();
        let range = scan_data(base);
        let at = range.start + rng.below((range.end - range.start) as u64) as usize;
        match rng.below(5) {
            0 => file[at] ^= 1 << rng.below(8),
            1 => file[at] = 0xFF,
            2 => {
                let code = [0xD0, 0xD3, 0xD9, 0xC4][rng.below(4) as usize];
                file.splice(at..at, [0xFF, code]);
            }
            3 => {
                let end = (at + 1 + rng.below(48) as usize).min(range.end);
                file.drain(at..end);
            }
            _ => file.truncate(at),
        }
        let orientation = 1 + rng.below(8) as u16;
        let bytes = oriented(&file, orientation);
        let profile = profiles()[round % 4].1;
        if fused_all_ways(pool, &bytes, &profile, &[1, 8], &format!("round {round}")) {
            decoded += 1;
        } else {
            refused += 1;
        }
    }
    println!("decoded {decoded}, refused {refused}");
    assert!(decoded > 50 && refused > 50, "{decoded} {refused}");
}

/// **The photographs** (`TENTA_JPEG_PHOTOS`, a directory of `.jpg` files in the main checkout's
/// git-ignored raw captures — the 24 photographs, or the real-encoder corpus): every file in every
/// orientation (`TENTA_ORIENTATIONS`, default all eight) through YuNet, on 1 and 8 participants at
/// every level, against the reference.
#[test]
#[ignore = "needs TENTA_JPEG_PHOTOS (a directory of .jpg files)"]
fn photographs_give_the_reference_tensor_fused() {
    let dir = std::env::var("TENTA_JPEG_PHOTOS").expect("TENTA_JPEG_PHOTOS");
    let orientations: Vec<u16> = std::env::var("TENTA_ORIENTATIONS")
        .ok()
        .map(|v| v.split(',').filter_map(|o| o.parse().ok()).collect())
        .unwrap_or_else(|| (1..=8).collect());
    let profile_names: Vec<String> = std::env::var("TENTA_PROFILES")
        .ok()
        .map(|v| v.split(',').map(str::to_owned).collect())
        .unwrap_or_else(|| vec!["yunet".into()]);
    let (pool, _turn) = pool();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("a directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        })
        .collect();
    names.sort();
    let (mut decoded, mut refused) = (0, 0);
    for path in &names {
        let file = std::fs::read(path).expect("readable");
        for &orientation in &orientations {
            let bytes = oriented(&file, orientation);
            for (name, profile) in profiles() {
                if !profile_names.iter().any(|n| n == name) {
                    continue;
                }
                let label = format!("{} orientation {orientation} {name}", path.display());
                if fused_all_ways(pool, &bytes, &profile, &[1, 8], &label) {
                    decoded += 1;
                } else {
                    refused += 1;
                }
            }
        }
    }
    println!(
        "{} files in {dir}, orientations {orientations:?}, profiles {profile_names:?}: {decoded} prepared identically on 1 and 8 participants at every level, {refused} refused identically",
        names.len()
    );
    assert!(decoded > 0);
}

// ---- memory -----------------------------------------------------------------------------------------

/// **The fused decode stays within its demands on eight participants**: the decode within
/// `input_demand` and the finish within `input_prepare_demand` (allocated on this thread: the
/// pool's workers allocate nothing, `jpeg_parallel_allocation`), in every orientation and fit, on
/// the fixtures of every decoding mode and on a generated 1500 × 1400 4:2:0 file; and their sum is
/// at most the whole decode's `decode_demand` plus `prepare_demand` (plus 64 KiB for the plan and
/// the converted rows, and a canvas for a transposing orientation's content by columns, of a file
/// smaller than the canvas), and for the large file below it by more than half its `rgb8` image.
///
/// **Mutations.** Drop the compact rows, the plan's rank table or the participants' converted rows
/// from `input_demand`, or the transposed content from `input_prepare_demand`: a peak exceeds its
/// demand.
#[test]
fn the_fused_decode_stays_within_its_demands() {
    let (pool, _turn) = pool();
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut files: Vec<(String, Vec<u8>)> = [
        "gradient-1024-progressive.jpg",
        "tolstoy.jpg",
        "tolstoy-444.jpg",
        "tolstoy-gray.jpg",
        "tolstoy-progressive.jpg",
        "antietam.jpg",
    ]
    .iter()
    .map(|n| {
        (
            (*n).to_owned(),
            std::fs::read(dir.join(n)).expect("fixture"),
        )
    })
    .collect();
    let mut rng = Rng(0x00DE_3A4D);
    let s = spec(
        1500,
        1400,
        &[(2, 2), (1, 1), (1, 1)],
        Coding::Baseline,
        vec![Scan::sequential(vec![0, 1, 2])],
        0,
        &mut rng,
    );
    files.push((
        "generated 1500x1400 4:2:0".into(),
        encode(&s, &coefficients(&s, 7, Style::Photo)),
    ));
    for (name, file) in &files {
        for orientation in [1_u16, 3, 6, 8] {
            let bytes = oriented(file, orientation);
            let header = ImageHeader::read(&bytes, &IMAGE_LIMITS).expect("header");
            for (profile_name, profile) in profiles() {
                let demand = header.input_demand(&profile);
                let finish_demand = header.input_prepare_demand(&profile);
                let mut lease = pool.lease(8);
                assert_eq!(lease.participants(), 8);
                let isa = Isa::detect();
                let (image, peak) = counted(|| {
                    ImageInput::decode_leased(&bytes, &header, &profile, isa, &mut lease)
                });
                let image = image.expect("decoded");
                let (prepared, finish_peak) =
                    counted(|| image.prepare_leased(&profile, InputElement::F32, isa, &mut lease));
                let prepared = prepared.expect("prepared");
                let (w, h) = header.upright();
                let whole =
                    header.decode_demand() + profile.prepare_demand(FrameFormat::Rgb8, w, h);
                println!(
                    "{name} o{orientation} {profile_name}: decode peak {peak} demand {demand}; finish peak {finish_peak} demand {finish_demand}; whole decode demand {whole}"
                );
                assert!(
                    peak as u64 <= demand,
                    "{name} o{orientation} {profile_name}: {peak} B past {demand} B"
                );
                assert!(
                    finish_peak as u64 <= finish_demand,
                    "{name} o{orientation} {profile_name}: {finish_peak} B past {finish_demand} B"
                );
                // A file smaller than the canvas holds about its image in compact rows either way
                // (the plan and the converted rows add a few KiB, and a transposing orientation's
                // content by columns at most a canvas); a large one holds far less.
                let side = u64::from(profile.fit.side);
                let columns = if orientation >= 5 { 3 * side * side } else { 0 };
                assert!(
                    demand + finish_demand <= whole + 64 * 1024 + columns,
                    "{name}: the fused demand is above the whole"
                );
                if name.starts_with("generated") {
                    let image = 3 * u64::from(w) * u64::from(h);
                    assert!(
                        demand + finish_demand + image / 2 < whole,
                        "{name}: the fused demand does not save half the image"
                    );
                }
                drop(prepared);
            }
        }
    }
}

/// **`worst_input_demand` bounds the demands of the extreme admitted headers**, and is far below
/// the whole decode's worst (`worst_decode_demand` plus the preparation), for every fit.
#[test]
fn the_worst_input_demand_bounds_the_extremes() {
    let mut rng = Rng(42);
    for (name, profile) in profiles() {
        let worst = IMAGE_LIMITS.worst_input_demand(&profile);
        let whole = IMAGE_LIMITS.worst_decode_demand()
            + profile.prepare_demand(FrameFormat::Rgb8, 1, IMAGE_LIMITS.max_side);
        println!("{name}: worst input demand {worst} B, whole decode {whole} B");
        assert!(worst < whole);
        for (w, h, factors, progressive) in [
            (
                16384_u16,
                1024_u16,
                vec![(1_u8, 1_u8), (1, 1), (1, 1)],
                true,
            ),
            (1024, 16384, vec![(1, 1), (1, 1), (1, 1)], true),
            (4096, 4096, vec![(2, 2), (1, 1), (1, 1)], false),
            (16384, 1024, vec![(4, 4), (1, 1), (1, 1)], false),
            (16384, 1024, vec![(1, 1)], true),
        ] {
            let n = factors.len();
            let (coding, scans) = if progressive {
                (Coding::Progressive, jpeg_writer::default_progression(n))
            } else {
                (Coding::Baseline, vec![Scan::sequential((0..n).collect())])
            };
            // A header-only file: the walk reads the frame; the scans' data are not needed.
            let s = spec(w, h, &factors, coding, scans, 0, &mut rng);
            let blocks: Vec<Vec<[i32; 64]>> = (0..n)
                .map(|c| vec![[0; 64]; s.blocks(c).0 * s.blocks(c).1])
                .collect();
            let file = encode(&s, &blocks);
            for orientation in [1_u16, 6] {
                let header = ImageHeader::read(&oriented(&file, orientation), &IMAGE_LIMITS)
                    .expect("header");
                let total = header.input_demand(&profile) + header.input_prepare_demand(&profile);
                assert!(
                    total <= worst,
                    "{name} {w}x{h} {factors:?} o{orientation}: {total} past {worst}"
                );
            }
        }
    }
}

/// **The serving path's input** (`ImageInput`, the process-wide pool) gives the reference tensor for
/// a JPEG and a PNG, in two orientations.
#[test]
fn the_image_input_gives_the_reference_tensor() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    for name in [
        "tolstoy.jpg",
        "tolstoy-orientation6.jpg",
        "crop-orientation8.png",
        "tolstoy.png",
    ] {
        let bytes = std::fs::read(dir.join(name)).expect("fixture");
        let header = ImageHeader::read(&bytes, &IMAGE_LIMITS).expect("header");
        let image = tenta_tensor_processors::decode_rgb(&bytes, &header).expect("decoded");
        for (profile_name, profile) in profiles() {
            let reference = reference_prepare(
                &profile,
                FrameFormat::Rgb8,
                image.width,
                image.height,
                &image.rgb,
            );
            let input = ImageInput::decode(&bytes, &header, &profile).expect("decoded");
            assert_eq!(input.upright(), (image.width, image.height), "{name}");
            let prepared = input
                .prepare(&profile, InputElement::F32)
                .expect("prepared");
            assert!(prepared.tensor == reference, "{name} {profile_name}");
            let as_bytes = ImageInput::decode(&bytes, &header, &profile)
                .expect("decoded")
                .prepare(&profile, InputElement::Byte)
                .expect("prepared");
            assert!(
                bytes_normalise_to(&profile, &as_bytes.tensor, &reference),
                "{name} {profile_name}: bytes"
            );
            let one = decode_prepare_at(&bytes, &header, &profile, Isa::detect());
            if header.format() == tenta_tensor_processors::ImageFormat::Jpeg {
                assert!(
                    one.expect("prepared").tensor == reference,
                    "{name} {profile_name}: one thread"
                );
            }
        }
    }
    let _ = FitKind::Stretch;
}
