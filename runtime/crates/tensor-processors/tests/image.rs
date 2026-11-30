// =============================================================================
// File: image.rs
// Description: `image-decode` v1 controls (TF-P02-080 S4d step 4): committed JPEG/PNG fixtures against Pillow's independent decode, header reads without allocation, decode and processor peaks within their computed demands, and hostile files refused by rule.
// Example: cargo test -p tenta-tensor-processors --test image
// =============================================================================

//! The fixtures are built by `evidence/TF-P02-080/s4d-design-20261009/scripts/make_image_fixtures.py`
//! from two public-domain photographs, and `MANIFEST.txt` holds Pillow 12.3.0's decode of each
//! (libjpeg-turbo and zlib, an independent implementation): the SHA-256 of its upright `rgb8`
//! pixels, and for the small JPEG crops the raw pixels themselves.
//!
//! **PNG is lossless**, so every PNG fixture must decode to Pillow's pixels exactly. **JPEG
//! decoders differ** in their inverse DCT and chroma upsampling; ITU-T T.83 allows that within
//! bounds, so a JPEG fixture is compared pixel by pixel with Pillow's decode within a stated
//! tolerance, measured and printed.
//!
//! **Allocation.** A thread-local counting allocator (the S4b harness's) holds every header read
//! to zero allocations and every decode, `prepare` and `answer` to the demand the crate computed
//! for it before the call.

mod common;

use common::assert_work_within;
use sha2::{Digest, Sha256};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use tenta_tensor_processors::{
    Frame, FrameFormat, IMAGE_LIMITS, ImageFormat, ImageHeader, ImageRefusal,
    JPEG_HUFFMAN_LOOKAHEAD_BITS, MAX_JPEG_HUFFMAN_TABLES, MAX_JPEG_METADATA_SEGMENTS,
    MAX_JPEG_SCAN_WORK, MAX_JPEG_SEGMENTS, YUNET, decode_rgb,
};

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
}

// SAFETY: every call is forwarded unchanged to the system allocator; the thread-local counters
// are only read and written with `try_with`, so a call during thread teardown is still forwarded.
unsafe impl GlobalAlloc for PeakCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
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

/// Runs `work` with this thread's allocations counted: (result, peak live bytes, allocations).
fn counted<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let result = work();
    let (_, _, peak, count) = TRACK.with(|track| track.replace((false, 0, 0, 0)));
    (result, peak, count)
}

/// The allocations one decode makes beside one for each eight rows: a fixed set of buffers, never one a row or a pixel.
const DECODE_ALLOCATIONS: usize = 64;

fn images() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images")
}

fn file(name: &str) -> Vec<u8> {
    std::fs::read(images().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `MANIFEST.txt`: name → its fields.
fn manifest() -> BTreeMap<String, BTreeMap<String, String>> {
    std::fs::read_to_string(images().join("MANIFEST.txt"))
        .expect("the manifest")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut words = line.split_whitespace();
            let name = words.next().expect("a name").to_owned();
            let fields = words
                .filter_map(|w| w.split_once('='))
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            (name, fields)
        })
        .collect()
}

/// Header, demand and decode of one file, with both allocation bounds checked.
fn decoded(name: &str, bytes: &[u8]) -> (ImageHeader, tenta_tensor_processors::DecodedImage) {
    let (header, peak, count) = counted(|| ImageHeader::read(bytes, &IMAGE_LIMITS));
    let header = header.unwrap_or_else(|r| panic!("{name}: {r}"));
    assert_eq!(
        (peak, count),
        (0, 0),
        "{name}: the header read allocates nothing"
    );
    let demand = header.decode_demand();
    let (image, peak, _) = counted(|| decode_rgb(bytes, &header));
    let image = image.unwrap_or_else(|r| panic!("{name}: {r}"));
    println!("{name}: {:?} peak={peak} demand={demand}", header.stored());
    assert!(
        peak as u64 <= demand,
        "{name}: the decode peaked at {peak} B, its demand is {demand} B"
    );
    (header, image)
}

/// **Every PNG fixture decodes to Pillow's pixels exactly**: RGB, RGBA (alpha dropped), grey and
/// grey + alpha (replicated), a palette with a transparent entry, 16-bit samples (the high byte),
/// Adam7 interlacing and an `eXIf` orientation 8 that turns the stored image upright. Each header
/// read allocates nothing and each decode stays within its demand.
///
/// **Mutations.** Keep a 16-bit sample's low byte, composite alpha, rotate the wrong way, or skip
/// the palette: the digest differs.
#[test]
fn every_png_fixture_decodes_to_pillows_pixels() {
    let manifest = manifest();
    let mut checked = 0;
    for (name, fields) in &manifest {
        if !name.ends_with(".png") {
            continue;
        }
        let bytes = file(name);
        let (header, image) = decoded(name, &bytes);
        assert_eq!(header.format(), ImageFormat::Png, "{name}");
        assert_eq!(
            (image.width.to_string(), image.height.to_string()),
            (fields["width"].clone(), fields["height"].clone()),
            "{name}: upright size"
        );
        assert_eq!(sha(&image.rgb), fields["pillow_rgb_sha256"], "{name}");
        checked += 1;
    }
    assert_eq!(checked, 9);
}

/// **Every JPEG crop decodes within a stated tolerance of Pillow's libjpeg-turbo decode**:
/// 4:2:0, 4:2:2 progressive, 4:4:4 and one-component grey. Both decoders implement T.81 with the
/// JFIF (T.871) YCbCr conversion; their inverse DCTs and chroma upsampling are not the same
/// arithmetic, so the comparison is per channel value. Measured on 2026-10-09 (zune-jpeg 0.5.15
/// against Pillow 12.3.0): 4:2:0 at most 4 apart (mean 0.23), 4:2:2 progressive 3 (0.13), 4:4:4 3
/// (0.014), grey 1 (0.007). The bounds below are those maxima with the means rounded up.
///
/// **Mutations.** Swap Cb and Cr, or use limited-range BT.601: the differences reach tens.
#[test]
fn every_jpeg_crop_decodes_within_tolerance_of_libjpeg_turbo() {
    for (name, max_allowed, mean_allowed) in [
        ("crop.jpg", 4, 0.3),
        ("crop-progressive.jpg", 4, 0.3),
        ("crop-444.jpg", 3, 0.05),
        ("crop-gray.jpg", 1, 0.01),
    ] {
        let bytes = file(name);
        let (_, image) = decoded(name, &bytes);
        let reference = file(&format!("{name}.pillow.rgb"));
        assert_eq!(image.rgb.len(), reference.len(), "{name}");
        let differences: Vec<u32> = image
            .rgb
            .iter()
            .zip(&reference)
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .collect();
        let max = differences.iter().copied().max().unwrap_or(0);
        let mean = f64::from(differences.iter().sum::<u32>()) / differences.len() as f64;
        println!("{name}: max |Δ| = {max}, mean |Δ| = {mean:.4}");
        assert!(max <= max_allowed, "{name}: max |Δ| {max}");
        assert!(mean <= mean_allowed, "{name}: mean |Δ| {mean}");
    }
}

/// **The detection fixtures read and decode within their demands**, upright: the EXIF
/// orientation 6 JPEG shows 320 × 443 from a stored 443 × 320 and agrees with the upright file
/// encoded separately, within JPEG re-encoding noise.
#[test]
fn the_detection_fixtures_decode_upright_within_their_demands() {
    let manifest = manifest();
    for name in [
        "tolstoy.jpg",
        "tolstoy-progressive.jpg",
        "tolstoy-444.jpg",
        "tolstoy-gray.jpg",
        "tolstoy-orientation6.jpg",
        "tolstoy.png",
        "tolstoy-palette.png",
        "antietam.jpg",
    ] {
        let bytes = file(name);
        let (header, image) = decoded(name, &bytes);
        let fields = &manifest[name];
        assert_eq!(
            (image.width.to_string(), image.height.to_string()),
            (fields["width"].clone(), fields["height"].clone()),
            "{name}"
        );
        assert_eq!(header.upright(), (image.width, image.height), "{name}");
    }
    let upright = decoded("tolstoy.jpg", &file("tolstoy.jpg")).1;
    let (header, turned) = decoded(
        "tolstoy-orientation6.jpg",
        &file("tolstoy-orientation6.jpg"),
    );
    assert_eq!(header.stored(), (443, 320));
    assert_eq!(header.orientation().value(), 6);
    let mean = upright
        .rgb
        .iter()
        .zip(&turned.rgb)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / upright.rgb.len() as f64;
    println!("orientation 6 against the upright file: mean |Δ| = {mean:.3}");
    assert!(mean < 2.0, "the turned file shows the same picture: {mean}");
}

/// **Large files keep their decode within its demand where the variable terms dominate**: the
/// 1024 × 1024 progressive JPEG fixture (its coefficient planes, 6 MiB, against a 512 KiB fixed
/// allowance) and a 4096 × 4096 RGBA PNG with `eXIf` orientation 6 built here (its 64 MiB output
/// buffer, the 48 MiB orientation copy and the row buffers). The orientation is checked at four
/// corners.
///
/// **Mutations.** Drop the planes, the orientation copy, or the PNG buffer's excess over `rgb8`
/// from `decode_demand`: a peak exceeds it.
#[test]
fn large_files_decode_within_their_demands() {
    let bytes = file("gradient-1024-progressive.jpg");
    let (header, image) = decoded("gradient-1024-progressive.jpg", &bytes);
    assert_eq!(header.stored(), (1024, 1024));
    assert_eq!(image.rgb.len(), 3 << 20);
    drop(image);
    // 4096 × 4096 RGBA: pixel (x, y) is (x mod 256, y mod 256, (x + y) mod 256, 255 - x mod 256).
    let (w, h) = (4096_u32, 4096_u32);
    let mut encoded = Vec::new();
    let exif;
    {
        let mut encoder = png::Encoder::new(&mut encoded, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut tiff = b"II*\0".to_vec();
        tiff.extend_from_slice(&8_u32.to_le_bytes());
        tiff.extend_from_slice(&1_u16.to_le_bytes());
        tiff.extend_from_slice(&274_u16.to_le_bytes());
        tiff.extend_from_slice(&3_u16.to_le_bytes());
        tiff.extend_from_slice(&1_u32.to_le_bytes());
        tiff.extend_from_slice(&6_u16.to_le_bytes());
        tiff.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        exif = png_chunk(b"eXIf", &tiff);
        let mut writer = encoder.write_header().expect("a header");
        let data: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    [
                        (x % 256) as u8,
                        (y % 256) as u8,
                        ((x + y) % 256) as u8,
                        255 - (x % 256) as u8,
                    ]
                })
            })
            .collect();
        writer.write_image_data(&data).expect("written");
    }
    // The orientation goes in right after IHDR, before the image data.
    let encoded: Vec<u8> = [&encoded[..33], &exif[..], &encoded[33..]].concat();
    let (header, image) = decoded("4096 x 4096 RGBA, orientation 6", &encoded);
    assert_eq!(header.orientation().value(), 6);
    assert_eq!((image.width, image.height), (4096, 4096));
    // Orientation 6 shows the stored pixel (y, h - 1 - x) at (x, y).
    let shown = |x: usize, y: usize| &image.rgb[3 * (y * 4096 + x)..3 * (y * 4096 + x) + 3];
    let stored = |x: usize, y: usize| [(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8];
    for (x, y) in [(0, 0), (4095, 0), (0, 4095), (1234, 567)] {
        assert_eq!(shown(x, y), stored(y, 4095 - x), "({x}, {y})");
    }
}

/// **A JPEG decode on eight participants stays within the same demand** (TF-P02-080 slice C):
/// the JPEG fixtures of every decoding mode — the 1024 × 1024 progressive gradient, baseline
/// 4:2:0, 4:4:4 and grey, progressive 4:2:0 — on a lease of eight participants, whose scratch the
/// calling thread allocates (`decode_demand` funds it for eight), peak within `decode_demand` and
/// decode to the one-thread pixels.
///
/// At these sizes the one-thread decoder's band allowance is the larger term of the demand; the
/// parallel scratch's own funding is held to its real bytes by `jpeg::parallel`'s unit test and by
/// `jpeg_parallel`'s 4 × 4-sampled control, where it is the larger.
#[test]
fn a_jpeg_decode_on_eight_participants_stays_within_its_demand() {
    use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
    use tenta_cpu_simd::topology::{CacheDomain, CpuTopology};
    use tenta_cpu_simd::{Isa, WorkerPool};
    use tenta_tensor_processors::jpeg::{decode_rgb_at, decode_rgb_leased};
    let pool = WorkerPool::new(PoolConfig {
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
    });
    for name in [
        "gradient-1024-progressive.jpg",
        "tolstoy.jpg",
        "tolstoy-444.jpg",
        "tolstoy-gray.jpg",
        "tolstoy-progressive.jpg",
        "antietam.jpg",
    ] {
        let bytes = file(name);
        let header = ImageHeader::read(&bytes, &IMAGE_LIMITS).expect("header");
        let demand = header.decode_demand();
        let one = decode_rgb_at(&bytes, &header, Isa::detect(), &mut ()).expect("decoded");
        let mut lease = pool.lease(8);
        assert_eq!(lease.participants(), 8, "{name}: the grant");
        let (many, peak, _) =
            counted(|| decode_rgb_leased(&bytes, &header, Isa::detect(), &mut lease, &mut ()));
        println!("{name}: eight participants peak={peak} demand={demand}");
        assert_eq!(many.expect("decoded"), one, "{name}");
        assert!(peak as u64 <= demand, "{name}: {peak} B past {demand} B");
    }
}

// ---- hostile files -------------------------------------------------------------------------------

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn png_chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut covered = kind.to_vec();
    covered.extend_from_slice(data);
    out.extend_from_slice(&crc32(&covered).to_be_bytes());
    out
}

/// A PNG with the given IHDR fields and IDAT payload.
fn png_file(width: u32, height: u32, depth: u8, colour: u8, idat: &[u8]) -> Vec<u8> {
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[depth, colour, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    out.extend(png_chunk(b"IHDR", &ihdr));
    out.extend(png_chunk(b"IDAT", idat));
    out.extend(png_chunk(b"IEND", &[]));
    out
}

/// A stored (uncompressed) zlib stream of `data`.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = data.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        out.push(u8::from(i + 1 == blocks.len()));
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for byte in data {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

/// The JPEG fixture with its frame header's height and width replaced.
fn jpeg_with_size(bytes: &[u8], width: u16, height: u16) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let at = out
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("a baseline frame header");
    out[at + 5..at + 7].copy_from_slice(&height.to_be_bytes());
    out[at + 7..at + 9].copy_from_slice(&width.to_be_bytes());
    out
}

/// **Hostile files are refused by rule before their pixels are allocated**: a header read
/// allocates nothing whether it admits or refuses. The table is the test:
///
/// | File | Refusal | Where |
/// | --- | --- | --- |
/// | empty, or text | `NotAnImage` | header |
/// | one byte past 32 MiB | `EncodedTooLarge` | header, before any byte is read |
/// | JPEG SOF of 65,535 × 65,535 (a decompression bomb in 42 kB) | `Extent` | header |
/// | JPEG SOF of 0 × 443 | `Extent` | header |
/// | JPEG cut in its scan, or before its frame header | `Malformed` | header |
/// | CMYK JPEG | `Unsupported` | header |
/// | 12-bit JPEG, arithmetic-coded JPEG | `Unsupported` | header |
/// | PNG IHDR of 1,000,000 × 1,000,000 | `Extent` | header |
/// | PNG IHDR of 4,096 × 4,097 (one row past 2²⁴ pixels) | `Extent` | header |
/// | PNG with a corrupted IDAT checksum | `Malformed` | decode, within its demand |
/// | PNG whose IDAT stops short of the image | `Malformed` | decode, within its demand |
/// | PNG whose IDAT holds 16× the image's bytes | decoded or `Malformed`, within its demand |
///
/// **Mutations.** Check the area after the decoder reads the header, or let the header walk
/// allocate: the zero-allocation and `Extent` assertions fail.
#[test]
fn hostile_files_are_refused_by_rule_before_their_pixels() {
    let header_refusal = |name: &str, bytes: &[u8]| {
        let (refused, peak, count) = counted(|| ImageHeader::read(bytes, &IMAGE_LIMITS));
        assert_eq!((peak, count), (0, 0), "{name}: refused without allocating");
        let refused = refused.expect_err(name);
        println!("{name}: {refused}");
        refused
    };
    assert_eq!(header_refusal("empty", &[]), ImageRefusal::NotAnImage);
    assert_eq!(
        header_refusal("text", b"GIF89a, or anything else"),
        ImageRefusal::NotAnImage
    );
    let big = vec![0_u8; (32 << 20) + 1];
    assert_eq!(
        header_refusal("past 32 MiB", &big),
        ImageRefusal::EncodedTooLarge {
            bytes: (32 << 20) + 1,
            limit: 32 << 20
        }
    );
    drop(big);
    let jpeg = file("tolstoy.jpg");
    assert_eq!(
        header_refusal("SOF 65535 x 65535", &jpeg_with_size(&jpeg, 65_535, 65_535)),
        ImageRefusal::Extent {
            width: 65_535,
            height: 65_535
        }
    );
    assert!(matches!(
        header_refusal("SOF 0 x 443", &jpeg_with_size(&jpeg, 0, 443)),
        ImageRefusal::Extent { width: 0, .. }
    ));
    for cut in [jpeg.len() - 2, jpeg.len() / 2, 300, 20, 3] {
        assert!(
            matches!(
                header_refusal(&format!("JPEG cut at {cut}"), &jpeg[..cut]),
                ImageRefusal::Malformed(_)
            ),
            "cut at {cut}"
        );
    }
    assert!(matches!(
        header_refusal("CMYK", &file("crop-cmyk.jpg")),
        ImageRefusal::Unsupported(_)
    ));
    let mut twelve = jpeg.clone();
    let at = twelve.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    twelve[at + 4] = 12;
    assert!(matches!(
        header_refusal("12-bit", &twelve),
        ImageRefusal::Unsupported(_)
    ));
    let mut arithmetic = jpeg.clone();
    arithmetic[at + 1] = 0xC9;
    assert!(matches!(
        header_refusal("arithmetic", &arithmetic),
        ImageRefusal::Unsupported(_)
    ));
    assert_eq!(
        header_refusal(
            "PNG 1e6 x 1e6",
            &png_file(1_000_000, 1_000_000, 8, 2, &zlib_stored(&[]))
        ),
        ImageRefusal::Extent {
            width: 1_000_000,
            height: 1_000_000
        }
    );
    assert_eq!(
        header_refusal(
            "PNG one row past 2^24 pixels",
            &png_file(4096, 4097, 8, 0, &zlib_stored(&[]))
        ),
        ImageRefusal::Extent {
            width: 4096,
            height: 4097
        }
    );
    // Decode-stage refusals: the header admits, the decode refuses within its demand.
    let decode_refusal = |name: &str, bytes: &[u8]| {
        let header = ImageHeader::read(bytes, &IMAGE_LIMITS).unwrap_or_else(|r| panic!("{r}"));
        let demand = header.decode_demand();
        let (outcome, peak, _) = counted(|| decode_rgb(bytes, &header));
        println!(
            "{name}: {:?} peak={peak} demand={demand}",
            outcome.as_ref().err()
        );
        assert!(peak as u64 <= demand, "{name}: {peak} B past {demand} B");
        outcome
    };
    let mut crc = file("crop.png");
    let idat = crc.windows(4).position(|w| w == b"IDAT").unwrap();
    crc[idat + 40] ^= 0x55;
    assert!(matches!(
        decode_refusal("PNG IDAT corrupted", &crc),
        Err(ImageRefusal::Malformed(_))
    ));
    let rows: Vec<u8> = (0..64).flat_map(|_| [0_u8; 1 + 64 * 3]).collect();
    let short = png_file(64, 64, 8, 2, &zlib_stored(&rows[..rows.len() / 2]));
    assert!(matches!(
        decode_refusal("PNG IDAT short", &short),
        Err(ImageRefusal::Malformed(_))
    ));
    let long: Vec<u8> = rows.iter().cycle().take(16 * rows.len()).copied().collect();
    let outcome = decode_refusal(
        "PNG IDAT 16x long",
        &png_file(64, 64, 8, 2, &zlib_stored(&long)),
    );
    assert!(
        matches!(outcome, Ok(ref image) if image.rgb.len() == 64 * 64 * 3)
            || matches!(outcome, Err(ImageRefusal::Malformed(_))),
        "{outcome:?}"
    );
}

/// A JPEG `base` with `count` copies of the marker segment `make(i)` inserted after its SOI.
fn with_segments(base: &[u8], count: usize, make: impl Fn(usize) -> Vec<u8>) -> Vec<u8> {
    let mut out = base[..2].to_vec();
    for i in 0..count {
        out.extend(make(i));
    }
    out.extend_from_slice(&base[2..]);
    out
}

/// One 79-byte APP1 extended-XMP segment (81 bytes with its marker): the namespace, one GUID, a
/// total size no piece reaches and the `i`-th two-byte piece. `zune-jpeg` keeps every such piece
/// and re-sorts them all after each marker.
fn extended_xmp(i: usize) -> Vec<u8> {
    let mut segment = vec![0xFF, 0xE1, 0, 79];
    segment.extend_from_slice(b"http://ns.adobe.com/xmp/extension/\0");
    segment.extend_from_slice(&[b'A'; 32]);
    segment.extend_from_slice(&u32::MAX.to_be_bytes());
    segment.extend_from_slice(&(2 * i as u32).to_be_bytes());
    segment.extend_from_slice(&[0, 0]);
    segment
}

/// One 17-byte APP2 ICC chunk (19 with its marker) holding one profile byte.
fn icc_chunk(i: usize) -> Vec<u8> {
    let mut segment = vec![0xFF, 0xE2, 0, 17];
    segment.extend_from_slice(b"ICC_PROFILE\0");
    segment.extend_from_slice(&[(i % 255 + 1) as u8, 255, 0]);
    segment
}

/// An APP1 EXIF segment whose little-endian IFD0 names `orientation`.
fn exif_segment(orientation: u16) -> Vec<u8> {
    let mut tiff = b"Exif\0\0II*\0".to_vec();
    tiff.extend_from_slice(&8_u32.to_le_bytes());
    tiff.extend_from_slice(&1_u16.to_le_bytes());
    tiff.extend_from_slice(&274_u16.to_le_bytes());
    tiff.extend_from_slice(&3_u16.to_le_bytes());
    tiff.extend_from_slice(&1_u32.to_le_bytes());
    tiff.extend_from_slice(&orientation.to_le_bytes());
    tiff.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut segment = vec![0xFF, 0xE1];
    segment.extend_from_slice(&(tiff.len() as u16 + 2).to_be_bytes());
    segment.extend(tiff);
    segment
}

/// **A JPEG of more than 1,024 APPn/COM segments is refused before decoding** (critic review of
/// `a9a65652`, findings 1 and 2). `zune-jpeg` 0.5.15 re-sorts its stored extended-XMP pieces after
/// every marker, so its header pass is quadratic in their number: before the cap, an 8 × 8 grey
/// JPEG padded to 4 MiB with 79-byte extended-XMP segments took 3.7 s to decode (release build),
/// 8 MiB 12 s and 32 MiB minutes. Now:
///
/// - the 4 MiB file is refused by the header walk, without allocating, in microseconds (since
///   round 4 the extended-XMP pieces are refused at the first one; COM or ICC floods are refused
///   at the 1,025th, COM counted with APPn);
/// - **at the cap the decoder's metadata stays within its share of the demand**, measured on
///   one-byte ICC chunks (a 32-byte record in a doubling `Vec`): the peak of the file with 1,024
///   segments above the bare file's is at most the demand above the bare file's. That share is
///   exactly three times the segments' bytes plus 96 bytes per APPn segment, the 96 covering an
///   ICC record's worst growth (old and new buffer live together); at the cap the records'
///   measured cost is inside the three copies, so it is a margin here, and the case that needed it
///   (1.77 million one-byte ICC chunks) is refused by the cap. Extended XMP, the other record
///   kind, is refused outright since round 4 and never reaches the decoder.
///
/// **Mutations.** Remove the cap: the ICC/COM flood passes the header and the refusal assertion
/// fails. Drop the 96 bytes per APPn segment from the demand: the share's literal fails.
#[test]
fn metadata_segments_are_capped_before_the_decoder_sees_them() {
    let base = file("crop-gray.jpg");
    // The fixture carries one segment of its own, its JFIF APP0.
    assert_eq!(&base[2..4], &[0xFF, 0xE0]);
    assert!(
        base[4..]
            .windows(2)
            .all(|w| w[0] != 0xFF || !(0xE1..=0xFE).contains(&w[1]))
    );
    let cap = MAX_JPEG_METADATA_SEGMENTS as usize - 1;
    // 4 MiB of extended-XMP pieces: about 51,800 segments.
    let count = ((4 << 20) - base.len()) / 81;
    let bomb = with_segments(&base, count, extended_xmp);
    let (refused, peak, allocations) = counted(|| ImageHeader::read(&bomb, &IMAGE_LIMITS));
    println!("{count} extended-XMP segments (4 MiB): {refused:?}");
    assert_eq!((peak, allocations), (0, 0), "refused without allocating");
    assert!(
        matches!(refused, Err(ImageRefusal::Unsupported(_))),
        "{refused:?}"
    );
    let comments = with_segments(&base, cap + 1, |_| vec![0xFF, 0xFE, 0, 3, b'x']);
    assert!(matches!(
        ImageHeader::read(&comments, &IMAGE_LIMITS),
        Err(ImageRefusal::Unsupported(_))
    ));
    let over = with_segments(&base, cap + 1, icc_chunk);
    assert!(matches!(
        ImageHeader::read(&over, &IMAGE_LIMITS),
        Err(ImageRefusal::Unsupported(_))
    ));
    let bare = ImageHeader::read(&base, &IMAGE_LIMITS).expect("the bare file");
    let (_, bare_peak, _) = counted(|| decode_rgb(&base, &bare).expect("decoded"));
    // One-byte ICC chunks are the surviving record case (extended XMP is refused outright).
    let (kind, icc) = ("ICC", with_segments(&base, cap, icc_chunk));
    let started = Instant::now();
    let (header, image) = decoded(kind, &icc);
    let took = started.elapsed();
    assert_eq!(header.stored(), bare.stored(), "{kind}: the same picture");
    drop(image);
    let (_, peak, allocations) = counted(|| decode_rgb(&icc, &header).expect("decoded"));
    assert_work_within(
        kind,
        allocations,
        header.upright().1 as usize / 8,
        1,
        DECODE_ALLOCATIONS,
    );
    let share = header.decode_demand() - bare.decode_demand();
    let length = ((icc.len() - base.len()) / cap - 2) as u64;
    assert_eq!(
        share,
        (3 * length + 96) * cap as u64,
        "{kind}: the share's literal"
    );
    let above = peak.saturating_sub(bare_peak) as u64;
    println!(
        "{} {kind} segments: {took:?}, peak above the bare file {above} B, demand above it {share} B",
        cap + 1
    );
    assert!(above <= share, "{kind}: {above} B past {share} B");
}

/// **With several EXIF segments the first names the orientation**, as Pillow and browsers read
/// it (critic review of `a9a65652`, finding 7).
///
/// **Mutation.** Let a later segment overwrite the orientation: the header reads 3.
#[test]
fn the_first_exif_segment_names_the_orientation() {
    let base = file("crop-gray.jpg");
    let two = with_segments(&base, 2, |i| exif_segment(if i == 0 { 6 } else { 3 }));
    let header = ImageHeader::read(&two, &IMAGE_LIMITS).expect("admitted");
    assert_eq!(header.orientation().value(), 6);
    let (w, h) = header.stored();
    let (_, image) = decoded("two EXIF segments", &two);
    assert_eq!((image.width, image.height), (h, w), "turned by the first");
}

/// **Seeded byte mutations of every small fixture** (hostile-inputs.md's F-style run): each of
/// 400 mutations per file flips, zeroes or truncates a few bytes; every outcome is a decoded image
/// of the header's size within its demand or a refusal by rule, never a panic, in under two
/// seconds each.
#[test]
fn seeded_mutations_decode_or_refuse_within_their_demand() {
    let mut state = 0x5EED_1234_u64;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let (mut decoded_count, mut refused) = (0, BTreeMap::<&str, usize>::new());
    // The decoder's worker pool is built on the process's first decode and that construction allocates on
    // the calling thread; a counted bound is about one decode, so the pool is built before any is counted.
    let warm = file("crop.jpg");
    let warm_header = ImageHeader::read(&warm, &IMAGE_LIMITS).expect("the fixture");
    decode_rgb(&warm, &warm_header).expect("the fixture decodes");
    for name in [
        "crop.jpg",
        "crop-progressive.jpg",
        "crop-444.jpg",
        "crop-gray.jpg",
        "crop.png",
        "crop-interlaced.png",
        "crop-16.png",
        "crop-gray-alpha.png",
    ] {
        let original = file(name);
        for index in 0..400 {
            let mut bytes = original.clone();
            match next() % 3 {
                0 => {
                    for _ in 0..1 + next() % 4 {
                        let at = (next() as usize) % bytes.len();
                        bytes[at] ^= 1 << (next() % 8);
                    }
                }
                1 => {
                    let at = (next() as usize) % bytes.len();
                    let end = (at + 1 + (next() as usize) % 16).min(bytes.len());
                    bytes[at..end].fill(0);
                }
                _ => {
                    let keep = (next() as usize) % bytes.len();
                    bytes.truncate(keep);
                }
            }
            let (header, peak, count) = counted(|| ImageHeader::read(&bytes, &IMAGE_LIMITS));
            assert_eq!((peak, count), (0, 0), "{name} #{index}");
            let header = match header {
                Ok(header) => header,
                Err(refusal) => {
                    *refused.entry(refusal.rule()).or_default() += 1;
                    continue;
                }
            };
            let demand = header.decode_demand();
            let (outcome, peak, count) = counted(|| decode_rgb(&bytes, &header));
            assert_work_within(
                &format!("{name} #{index}"),
                count,
                header.upright().1 as usize / 8,
                1,
                DECODE_ALLOCATIONS,
            );
            assert!(
                peak as u64 <= demand,
                "{name} #{index}: {peak} B past {demand} B"
            );
            match outcome {
                Ok(image) => {
                    let (w, h) = header.upright();
                    assert_eq!((image.width, image.height), (w, h), "{name} #{index}");
                    assert_eq!(image.rgb.len(), 3 * w as usize * h as usize);
                    decoded_count += 1;
                }
                Err(refusal) => *refused.entry(refusal.rule()).or_default() += 1,
            }
        }
    }
    println!("mutations: decoded {decoded_count}, refused {refused:?}");
    assert!(decoded_count > 0 && !refused.is_empty());
}

/// **The YuNet profile's `prepare` and `answer` stay within the demands the crate computes**
/// (charge-table.md §3 from the real buffers): `prepare` on decoded fixtures and on the extreme
/// admitted frames — a 1,024 × 16,384 and a 16,384 × 1,024 `rgb8` frame (2²⁴ pixels) — and
/// `answer` on a head whose every anchor passes a zero threshold.
///
/// **Mutations.** Drop the participants' rows or the tensor from `prepare_demand`, or count the
/// candidates without their keypoints: a peak exceeds its demand.
#[test]
fn the_profile_peaks_stay_within_their_demands() {
    let mut frames: Vec<(String, u32, u32, Vec<u8>)> = Vec::new();
    for name in ["tolstoy.jpg", "antietam.jpg", "crop.png"] {
        let (_, image) = decoded(name, &file(name));
        frames.push((name.to_owned(), image.width, image.height, image.rgb));
    }
    for (w, h) in [(1024_u32, 16_384_u32), (16_384, 1024)] {
        let data: Vec<u8> = (0..3 * w as usize * h as usize)
            .map(|i| (i % 251) as u8)
            .collect();
        frames.push((format!("{w}x{h}"), w, h, data));
    }
    for (name, w, h, data) in &frames {
        let frame = Frame::new(FrameFormat::Rgb8, *w, *h, data).expect("a frame");
        let demand = YUNET.prepare_demand(FrameFormat::Rgb8, *w, *h);
        let (prepared, peak, _) = counted(|| YUNET.prepare(&frame));
        let prepared = prepared.expect("prepared");
        println!("prepare {name}: peak={peak} demand={demand}");
        assert!(peak as u64 <= demand, "{name}: {peak} B past {demand} B");
        drop(prepared);
    }
    // Every anchor passes: cls = obj = 1, small finite boxes and landmarks.
    let ports: Vec<Vec<u8>> = [6400_usize, 1600, 400]
        .iter()
        .flat_map(|&n| [(n, 1, 1.0_f32), (n, 1, 1.0)])
        .chain([6400_usize, 1600, 400].iter().map(|&n| (n, 4, 0.1)))
        .chain([6400_usize, 1600, 400].iter().map(|&n| (n, 10, 0.2)))
        .map(|(n, width, value)| (0..n * width).flat_map(|_| value.to_le_bytes()).collect())
        .collect();
    // Port order: cls_8, cls_16, cls_32, obj_8, obj_16, obj_32, bbox…, kps…
    let order = [0, 2, 4, 1, 3, 5, 6, 7, 8, 9, 10, 11];
    let outputs: Vec<&[u8]> = order.iter().map(|&i| ports[i].as_slice()).collect();
    let geometry = tenta_tensor_processors::geometry(320, 443, &YUNET.fit).expect("geometry");
    let thresholds = YUNET.thresholds(Some(0.0), None).expect("thresholds");
    let demand = YUNET.answer_demand();
    let (answer, peak, _) = counted(|| YUNET.answer(&outputs, &geometry, thresholds));
    let answer = answer.expect("an answer");
    println!(
        "answer: candidates={} kept={} peak={peak} demand={demand}",
        answer.candidates,
        answer.detections.len()
    );
    assert_eq!(answer.candidates, 8400);
    assert!(peak as u64 <= demand, "answer: {peak} B past {demand} B");
}

/// **`prepare_demand` is the preparation's real peak on eight participants** (TF-P02-080 CPU image
/// path, slice A critic finding 3, and the prepare engine): the row plan, the column taps, eight
/// participants' rows and the tensor, all alive while the bands run. On a tall, a wide, a small
/// (upscaled) and a same-height frame, `prepare_leased` on a lease of eight peaks within the
/// demand and within 1 KiB of it.
///
/// **Mutations.** Count no participant rows, or one participant's only, or the column plan twice:
/// the peak exceeds the figure, or falls more than 1 KiB under it.
#[test]
fn the_prepare_demand_is_its_real_peak_on_eight_participants() {
    use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
    use tenta_cpu_simd::topology::{CacheDomain, CpuTopology};
    use tenta_cpu_simd::{Isa, WorkerPool};
    let pool = WorkerPool::new(PoolConfig {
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
    });
    for (w, h) in [
        (1024_u32, 16_384_u32),
        (16_384, 1024),
        (320, 200),
        (900, 640),
    ] {
        let data: Vec<u8> = (0..3 * w as usize * h as usize)
            .map(|i| (i % 253) as u8)
            .collect();
        let frame = Frame::new(FrameFormat::Rgb8, w, h, &data).expect("a frame");
        let demand = YUNET.prepare_demand(FrameFormat::Rgb8, w, h);
        let mut lease = pool.lease(8);
        assert_eq!(lease.participants(), 8, "the grant");
        let (prepared, peak, _) = counted(|| {
            YUNET.prepare_leased(
                &frame,
                tenta_tensor_processors::InputElement::F32,
                Isa::detect(),
                &mut lease,
            )
        });
        let prepared = prepared.expect("prepared");
        assert_eq!(
            prepared.tensor,
            YUNET.prepare(&frame).expect("prepared").tensor,
            "{w}x{h}"
        );
        let peak = peak as u64;
        println!("prepare {w}x{h}: peak={peak} demand={demand}");
        assert!(peak <= demand, "{w}x{h}: {peak} B past {demand} B");
        assert!(
            demand - peak <= 1024,
            "{w}x{h}: {demand} B counted for {peak} B used"
        );
    }
}

// =============================================================================
// APP0 overshoot: the header walk must consume every segment exactly as the pinned decoder does
// (TF-P02-080 S4d part 2c round 3). An independent critic found that `zune-jpeg` 0.5.15's APP0
// handler reads a fixed 5-byte identifier whenever the declared length is above 5, so a length of
// exactly 6 (a 4-byte body) makes it read one byte past the segment. That one-byte drift lets a
// crafted file hide extended-XMP APP1 segments inside what the walk counts as a single cover
// segment, restoring the quadratic reassembly the metadata cap was meant to stop. The walk now
// refuses a short APP0; the `zune_shim` below replays the decoder's header loop pinned to 0.5.15
// and proves the walk counts every APPn the decoder would consume.
// =============================================================================

/// How the pinned decoder's header pass stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZuneStop {
    /// Reached the start-of-scan marker: the whole header was consumed.
    Sos,
    /// Refused, or ran off the end, before the scan.
    Stopped,
}

/// What `zune-jpeg` 0.5.15 sees walking a JPEG's header: the APPn and COM segments it parses, how
/// many header-phase markers it reads (the decoder runs `reassemble_extended_xmp` after each of
/// these when any extended-XMP piece is stored), and where it stopped. The counts accumulate up to
/// the stop, so an error partway still reports the segments the decoder had already consumed (and
/// whose cost it had already paid).
#[derive(Clone, Debug, Default)]
struct ZuneView {
    appn: u32,
    com: u32,
    /// Markers read before the first scan: the decoder's per-marker reassemble call fires after
    /// each one (constant-time only while no extended-XMP piece is stored).
    header_markers: u32,
    markers: Vec<(u8, usize)>,
    stop: Option<ZuneStop>,
}

impl ZuneView {
    fn stopped(mut self) -> Self {
        self.stop = Some(ZuneStop::Stopped);
        self
    }
}

/// Replay `zune-jpeg` 0.5.15's `decode_headers_internal` (`decoder.rs`) under the reading this
/// audit arrived at, pinned to that version. It models **only the header phase** (up to the first
/// scan). Byte consumption is modelled exactly — the one place the decoder diverges from a declared
/// length is APP0's 5-byte read — while a marker's own content validation (bad Huffman/quantisation
/// tables, a short frame header) is an opaque skip of the declared body; a content refusal only
/// makes the real decoder stop *earlier*, so this is an upper bound on the segments it parses,
/// never fewer. It counts APPn and COM segments (what the metadata cap bounds) and the header
/// markers that each trigger a `reassemble_extended_xmp` pass — not the cost of that pass. It is
/// not a second decoder: `the_walk_counts_every_appn_the_pinned_decoder_consumes` checks it against
/// the real decoder on the clean fixtures (both reach the scan and agree on the APPn count).
fn zune_shim(bytes: &[u8]) -> ZuneView {
    let mut view = ZuneView::default();
    if bytes.len() < 2 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return view.stopped();
    }
    let mut pos = 2_usize;
    // A read that cannot be satisfied is the decoder's erroring read (`read_u8_err`/`get_u16_be_err`).
    let ru8 = |pos: &mut usize| -> Option<u8> {
        let b = bytes.get(*pos).copied();
        *pos += 1;
        b
    };
    let ru16 = |pos: &mut usize| -> Option<usize> {
        let hi = ru8(pos)? as usize;
        let lo = ru8(pos)? as usize;
        Some((hi << 8) | lo)
    };
    // `skip` is a seek (`z_seek(Current)`): the position advances with no bound, and a later read
    // off the end is what fails.
    let mut last = 0_u8;
    let mut bytes_before_marker = 0_u32;
    loop {
        let Some(mut m) = ru8(&mut pos) else {
            return view.stopped();
        };
        if (m == 0xFF || m == 0) && last == 0xFF {
            // Fill bytes (0xFF) and byte stuffing (0x00) between a 0xFF and its marker.
            while m == 0xFF || m == 0 {
                last = m;
                let Some(next) = ru8(&mut pos) else {
                    return view.stopped();
                };
                m = next;
            }
        }
        if last == 0xFF {
            // `Marker::from_u8` is total (unknown bytes become `UNKNOWN(n)`), so every byte after a
            // 0xFF is a marker and the strict "extra bytes between headers" check always applies.
            if bytes_before_marker > 3 {
                return view.stopped();
            }
            bytes_before_marker = 0;
            // Every header-phase marker triggers a reassemble pass in the decoder.
            view.header_markers += 1;
            match m {
                // Start of scan: the header is fully consumed.
                0xDA => {
                    view.markers.push((0xDA, 0));
                    view.stop = Some(ZuneStop::Sos);
                    return view;
                }
                // DAC and DNL are refused outright; a premature EOI likewise.
                0xCC | 0xDC | 0xD9 => return view.stopped(),
                // APP0: the one divergent handler. It reads a 5-byte identifier when the declared
                // length is above 5, then subtracts it; a length of 6 reads one byte past the body.
                0xE0 => {
                    let Some(len) = ru16(&mut pos) else {
                        return view.stopped();
                    };
                    if len < 2 {
                        return view.stopped();
                    }
                    if len > 5 {
                        for _ in 0..5 {
                            if ru8(&mut pos).is_none() {
                                return view.stopped();
                            }
                        }
                        pos += (len - 5).saturating_sub(2);
                    } else {
                        pos += len - 2;
                    }
                    view.appn += 1;
                    view.markers.push((0xE0, len));
                }
                // The other APPn: body consumed exactly as declared.
                0xE1..=0xEF => {
                    let Some(len) = ru16(&mut pos) else {
                        return view.stopped();
                    };
                    if len < 2 {
                        return view.stopped();
                    }
                    pos += len - 2;
                    view.appn += 1;
                    view.markers.push((m, len));
                }
                // Comment.
                0xFE => {
                    let Some(len) = ru16(&mut pos) else {
                        return view.stopped();
                    };
                    if len < 2 {
                        return view.stopped();
                    }
                    pos += len - 2;
                    view.com += 1;
                    view.markers.push((0xFE, len));
                }
                // SOF0..2, DQT, DHT, DRI, and every other marker the decoder skips by its length
                // (its own content checks only stop it sooner). A missing length ends the walk.
                _ => {
                    let Some(len) = ru16(&mut pos) else {
                        return view.stopped();
                    };
                    if len < 2 {
                        return view.stopped();
                    }
                    pos += len - 2;
                    view.markers.push((m, len));
                }
            }
        }
        last = m;
        bytes_before_marker += 1;
    }
}

/// A 165-byte extended-XMP APP1 segment as the decoder parses it: `FF E1`, a 163-byte declared
/// length, the extension namespace, a 32-byte GUID, a total size no piece reaches (so the pieces
/// are never consolidated and the re-sort runs every time) and a distinct offset.
fn hidden_xmp(i: u32) -> Vec<u8> {
    let mut s = vec![0xFF, 0xE1, 0x00, 0xA3];
    s.extend_from_slice(b"http://ns.adobe.com/xmp/extension/\0"); // 35
    s.extend_from_slice(&[b'A'; 32]); // GUID
    s.extend_from_slice(&u32::MAX.to_be_bytes()); // total size
    s.extend_from_slice(&(2 * i).to_be_bytes()); // offset
    s.extend_from_slice(&[b'A'; 86]); // data
    assert_eq!(s.len(), 165);
    s
}

/// One desync block: an APP0 of declared length 6 (the decoder overshoots it by one byte), then a
/// cover marker whose two following bytes `FF E1` the walk reads as a 65,505-byte length and the
/// decoder, one byte ahead, reads as the first hidden segment's marker. 65,505 = 165 × 397, so the
/// region tiles into exactly 397 extended-XMP segments for the decoder, which the walk skips as one.
fn overshoot_block() -> Vec<u8> {
    let mut b = vec![0xFF, 0xE0, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00];
    b.extend_from_slice(&[0xFF, 0xE1]); // cover marker; its length is the next segment's FF E1
    for i in 0..397_u32 {
        b.extend(hidden_xmp(i));
    }
    assert_eq!(b.len(), 10 + 165 * 397);
    b
}

/// `k` desync blocks followed by a real image, so the walk and the decoder re-align on the tail.
fn overshoot_exploit(k: usize, tail: &[u8]) -> Vec<u8> {
    let mut f = vec![0xFF, 0xD8];
    for _ in 0..k {
        f.extend(overshoot_block());
    }
    f.extend_from_slice(&tail[2..]);
    f
}

/// **The APP0 overshoot cannot hide metadata from the walk** (critic review of `a9a65652`).
///
/// Before the fix, the walk accepted each crafted file in microseconds while `zune-jpeg` parsed
/// `k × 397` extended-XMP APP1 segments and re-sorted them after every one — quadratic work the
/// 1,024 cap was meant to stop, now hidden behind a single cover segment the walk counted as one.
/// This records the exploit and asserts the walk refuses it at the short APP0, before any decode.
///
/// **Mutation.** Remove the `APP0 < 7` refusal: the walk accepts the file, `app_segments` is a
/// handful, and the shim shows the decoder would parse thousands — the equality below fails.
#[test]
fn the_app0_overshoot_cannot_hide_metadata_from_the_walk() {
    let tail = file("crop-gray.jpg");
    // The exploit is real: the decoder parses the hidden segments and its header pass is quadratic.
    for k in [1usize, 4, 8] {
        let f = overshoot_exploit(k, &tail);
        let view = zune_shim(&f);
        // Per block: the short APP0 plus 397 hidden APP1; plus the tail fixture's own JFIF APP0.
        assert_eq!(
            view.appn,
            (k as u32) * 398 + 1,
            "k={k}: shim sees the hidden APP1 and the tail JFIF"
        );
        assert_eq!(
            view.stop,
            Some(ZuneStop::Sos),
            "k={k}: the decoder reaches the scan"
        );
        // The fixed walk refuses at the short APP0, before allocating or decoding.
        let (refused, peak, allocations) = counted(|| ImageHeader::read(&f, &IMAGE_LIMITS));
        assert_eq!(
            (peak, allocations),
            (0, 0),
            "k={k}: refused without allocating"
        );
        assert_eq!(
            refused,
            Err(ImageRefusal::Malformed(
                "a JPEG APP0 segment shorter than the decoder's fixed read"
            )),
            "k={k}"
        );
    }
    // The timing of the quadratic the walk now refuses (recorded, not a gate on wall time).
    for k in [4usize, 8, 16] {
        let f = overshoot_exploit(k, &tail);
        let started = Instant::now();
        let hidden = zune_header_cost(&f);
        println!(
            "k={k}: the decoder would parse {hidden} header markers in {:?} (the walk refuses the file)",
            started.elapsed()
        );
    }
    // A short APP0 is refused across the divergent range; a 7-byte and a real JFIF APP0 are not.
    let valid = file("crop-gray.jpg");
    assert!(
        ImageHeader::read(&valid, &IMAGE_LIMITS).is_ok(),
        "the JFIF fixture still decodes"
    );
    for len in [2_u16, 5, 6] {
        let f = jpeg_with_app0(&valid, len);
        assert_eq!(
            ImageHeader::read(&f, &IMAGE_LIMITS),
            Err(ImageRefusal::Malformed(
                "a JPEG APP0 segment shorter than the decoder's fixed read"
            )),
            "APP0 length {len}"
        );
    }
    // Length 7 is the decoder's exact read bound; the walk admits it.
    assert!(
        ImageHeader::read(&jpeg_with_app0(&valid, 7), &IMAGE_LIMITS).is_ok(),
        "APP0 length 7 is admitted"
    );
}

/// Run the pinned decoder's header pass for real and return how many markers it parsed, timing the
/// quadratic. Used only to record the cost; the walk refuses these files.
fn zune_header_cost(bytes: &[u8]) -> usize {
    use zune_core::bytestream::ZCursor;
    use zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;
    let options = DecoderOptions::new_safe().set_strict_mode(true);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let _ = decoder.decode_headers();
    zune_shim(bytes).markers.len()
}

/// Replace the fixture's own JFIF APP0 with one of declared length `len` (padded or truncated), to
/// test the walk's short-APP0 refusal at exact lengths.
fn jpeg_with_app0(base: &[u8], len: u16) -> Vec<u8> {
    assert_eq!(
        &base[2..4],
        &[0xFF, 0xE0],
        "the fixture starts with its JFIF APP0"
    );
    let old = u16::from_be_bytes([base[4], base[5]]) as usize;
    let mut out = base[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE0]);
    out.extend_from_slice(&len.to_be_bytes());
    let body = (len.max(2) - 2) as usize;
    let have = old - 2;
    out.extend_from_slice(&base[6..6 + body.min(have)]);
    out.extend(std::iter::repeat_n(0_u8, body.saturating_sub(have)));
    out.extend_from_slice(&base[6 + have..]);
    out
}

/// **The walk counts every APPn the pinned decoder consumes** (the zune-equivalence control, S4d
/// part 2c round 3). Over the JPEG fixtures and a few thousand deterministic mutations (byte flips,
/// length edits, inserted APP0/APP1/COM segments, fill bytes): whenever the walk admits a file, it
/// counts at least as many APPn segments as `zune_shim` says the decoder parses — so the metadata
/// cap, applied to the walk's count, bounds the decoder's reassembly — and exactly as many when the
/// decoder reaches the scan. The shim is cross-checked against the real decoder on the clean
/// fixtures (each decodes, so the shim must reach the scan).
///
/// **Mutations.** Remove the `APP0 < 7` refusal: the overshoot fixtures (and mutations that build
/// one) make the walk count fewer APPn than the shim — `walk >= shim` fails.
#[test]
fn the_walk_counts_every_appn_the_pinned_decoder_consumes() {
    let jpegs = [
        "crop.jpg",
        "crop-progressive.jpg",
        "crop-444.jpg",
        "crop-gray.jpg",
        "tolstoy.jpg",
        "tolstoy-progressive.jpg",
        "tolstoy-orientation6.jpg",
        "antietam.jpg",
    ];
    // The shim is faithful: on each decodable fixture the real decoder and the shim both reach SOS.
    for name in jpegs {
        let bytes = file(name);
        let header = ImageHeader::read(&bytes, &IMAGE_LIMITS).expect(name);
        let view = zune_shim(&bytes);
        assert_eq!(
            view.stop,
            Some(ZuneStop::Sos),
            "{name}: the shim reaches the scan"
        );
        assert_eq!(
            header.app_segments(),
            Some(view.appn),
            "{name}: the walk and the shim count the same APPn"
        );
    }
    // A few thousand mutations: the walk never undercounts the decoder's APPn.
    let mut state = 0xA770_0007_u64;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let insert = |bytes: &mut Vec<u8>, at: usize, seg: &[u8]| {
        let at = at.min(bytes.len());
        bytes.splice(at..at, seg.iter().copied());
    };
    let (mut admitted, mut refused) = (0_u64, 0_u64);
    for name in jpegs {
        let original = file(name);
        for _ in 0..500 {
            let mut bytes = original.clone();
            match next() % 5 {
                0 => {
                    for _ in 0..1 + next() % 4 {
                        let at = (next() as usize) % bytes.len();
                        bytes[at] ^= 1 << (next() % 8);
                    }
                }
                1 => {
                    // Edit a declared length somewhere in the first 4 KiB of header.
                    let at = 2 + (next() as usize) % bytes.len().clamp(1, 4096);
                    if at + 1 < bytes.len() {
                        bytes[at] = (next() % 256) as u8;
                        bytes[at + 1] = (next() % 256) as u8;
                    }
                }
                2 => {
                    let app0 = [0xFF, 0xE0, 0x00, (6 + next() % 4) as u8, 0, 0, 0, 0, 0, 0];
                    insert(&mut bytes, 2 + (next() as usize) % 16, &app0[..]);
                }
                3 => {
                    let seg = hidden_xmp((next() % 400) as u32);
                    insert(&mut bytes, 2 + (next() as usize) % 64, &seg);
                }
                _ => {
                    // A comment, fill bytes, or a short APP1, near the start.
                    let choice = next() % 3;
                    let seg: Vec<u8> = match choice {
                        0 => vec![0xFF, 0xFE, 0x00, 0x04, b'h', b'i'],
                        1 => vec![0xFF, 0xFF, 0xFF, 0xE1, 0x00, 0x08, 1, 2, 3, 4, 5, 6],
                        _ => vec![0xFF, 0xE1, 0x00, 0x06, b'E', b'x', b'i', b'f'],
                    };
                    insert(&mut bytes, 2 + (next() as usize) % 32, &seg);
                }
            }
            let view = zune_shim(&bytes);
            match ImageHeader::read(&bytes, &IMAGE_LIMITS) {
                Ok(header) => {
                    admitted += 1;
                    let walk = header.app_segments().expect("a JPEG");
                    assert!(
                        walk >= view.appn,
                        "{name}: the walk counted {walk} APPn, the decoder would parse {} ({:?})",
                        view.appn,
                        view.stop
                    );
                    if view.stop == Some(ZuneStop::Sos) {
                        assert_eq!(
                            walk, view.appn,
                            "{name}: walk {walk} != decoder {} at SOS",
                            view.appn
                        );
                    }
                }
                Err(_) => refused += 1,
            }
        }
    }
    println!(
        "walk/decoder APPn equivalence: {admitted} admitted, {refused} refused over 4,000 mutations"
    );
    assert!(admitted > 0 && refused > 0, "both branches exercised");
    // The crafted overshoot files belong to the corpus too: the walk must refuse them (so it never
    // admits a file whose hidden APP1 it undercounts). With the short-APP0 refusal removed the walk
    // admits them counting a handful while the shim sees thousands, and `walk >= view.appn` fails.
    let tail = file("crop-gray.jpg");
    for k in [1usize, 2, 3] {
        let f = overshoot_exploit(k, &tail);
        let view = zune_shim(&f);
        if let Ok(header) = ImageHeader::read(&f, &IMAGE_LIMITS) {
            let walk = header.app_segments().expect("a JPEG");
            assert!(
                walk >= view.appn,
                "overshoot k={k}: the walk counted {walk} APPn, the decoder would parse {}",
                view.appn
            );
        }
    }
}

/// **An extended-XMP APP1 segment is refused** (critic review of `fbe037ca`, round 4). `zune-jpeg`
/// 0.5.15 keeps every piece that begins with the extension namespace and re-sorts the set after
/// every later header marker; detection never needs XMP, so the walk refuses the segment and the
/// decoder stores none, making that per-marker pass a skipped no-op.
///
/// **Mutation.** Remove the extended-XMP refusal: the segment is admitted and the per-marker
/// reassemble cost returns (the bound below fails).
#[test]
fn extended_xmp_segments_are_refused() {
    let tail = file("crop-gray.jpg");
    // One extended-XMP piece after the SOI (the fixture's own JFIF APP0 follows in the tail).
    let mut f = vec![0xFF, 0xD8];
    f.extend(hidden_xmp(0));
    f.extend_from_slice(&tail[2..]);
    let (refused, peak, allocations) = counted(|| ImageHeader::read(&f, &IMAGE_LIMITS));
    assert_eq!((peak, allocations), (0, 0), "refused without allocating");
    assert_eq!(
        refused,
        Err(ImageRefusal::Unsupported("a JPEG extended-XMP segment"))
    );
    // Ordinary XMP (the non-extension namespace) and EXIF are not extended-XMP and are admitted.
    let mut xmp = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    xmp.extend_from_slice(b"<x:xmpmeta/>");
    let mut seg = vec![0xFF, 0xE1];
    seg.extend_from_slice(&((xmp.len() + 2) as u16).to_be_bytes());
    seg.extend(xmp);
    let mut ok = vec![0xFF, 0xD8];
    ok.extend(seg);
    ok.extend_from_slice(&tail[2..]);
    assert!(
        ImageHeader::read(&ok, &IMAGE_LIMITS).is_ok(),
        "ordinary XMP is admitted"
    );
}

/// A 4-byte filler the walk skips (`0xFF 0xF0`, a JPGn marker, declared length 2, empty body) that
/// is not an APPn/COM, so the metadata cap does not count it — but each one still makes the decoder
/// run a reassemble pass.
fn filler() -> [u8; 4] {
    [0xFF, 0xF0, 0x00, 0x02]
}

/// **The per-marker reassemble work is bounded** (critic review of `fbe037ca`, round 4). The
/// decoder runs `reassemble_extended_xmp` after *every* header-phase marker, not only APPn; the
/// 1,024 APPn/COM cap did not bound a file of unlimited non-metadata fillers carrying stored
/// extended-XMP pieces. Before the fix a file of 1,023 extended-XMP segments and a million fillers
/// decoded in about 2.7 s (and 8.36 M fillers in 22 s). Now both refusals close it:
///
/// - the extended-XMP refusal fires at the first piece, so the decoder stores none and the pass is
///   a no-op;
/// - the segment cap refuses any file of more than 4,096 segments of any kind, before decoding, so
///   a pure-filler flood is refused too (since round 5 it counts every segment of the file,
///   wherever it stands: `segments_between_scans_count_against_the_whole_file_cap`).
///
/// **Mutations.** Remove the extended-XMP refusal, or the segment cap: the crafted files are
/// admitted and the refusal assertions fail.
#[test]
fn the_per_marker_reassemble_cost_is_bounded() {
    let tail = file("crop-gray.jpg");
    // The critic's construction: 1,023 extended-XMP pieces then 200,000 fillers. Refused at the
    // first extended-XMP piece, in microseconds, without allocating — the fillers are never read.
    let mut bomb = vec![0xFF, 0xD8];
    for i in 0..1023u32 {
        bomb.extend(hidden_xmp(i));
    }
    for _ in 0..200_000 {
        bomb.extend_from_slice(&filler());
    }
    bomb.extend_from_slice(&tail[2..]);
    let (refused, peak, allocations) = counted(|| ImageHeader::read(&bomb, &IMAGE_LIMITS));
    assert_eq!((peak, allocations), (0, 0), "refused without allocating");
    assert_eq!(
        refused,
        Err(ImageRefusal::Unsupported("a JPEG extended-XMP segment"))
    );
    // A pure-filler flood with no extended-XMP: refused by the segment cap, not the metadata cap
    // (the fillers are not APPn/COM). The shim shows each filler is a reassemble trigger.
    let mut flood = vec![0xFF, 0xD8];
    for _ in 0..200_000 {
        flood.extend_from_slice(&filler());
    }
    flood.extend_from_slice(&tail[2..]);
    let (refused, peak, allocations) = counted(|| ImageHeader::read(&flood, &IMAGE_LIMITS));
    assert_eq!((peak, allocations), (0, 0), "refused without allocating");
    assert_eq!(
        refused,
        Err(ImageRefusal::Unsupported(
            "a JPEG of more than 4,096 marker segments"
        ))
    );
    // The cap is exact: 4,000 fillers (plus the tail's handful of segments) decode; 4,096 fillers
    // do not.
    let build = |n: usize| {
        let mut f = vec![0xFF, 0xD8];
        for _ in 0..n {
            f.extend_from_slice(&filler());
        }
        f.extend_from_slice(&tail[2..]);
        f
    };
    assert!(
        ImageHeader::read(&build(4000), &IMAGE_LIMITS).is_ok(),
        "4,000 fillers admitted"
    );
    assert_eq!(
        ImageHeader::read(&build(4096), &IMAGE_LIMITS),
        Err(ImageRefusal::Unsupported(
            "a JPEG of more than 4,096 marker segments"
        ))
    );
    // The shim counts the reassemble-triggering markers: 4,000 fillers plus the tail's header
    // markers, every one a per-marker pass the stored-extended-XMP case would have paid for.
    let view = zune_shim(&build(4000));
    assert!(
        view.header_markers >= 4000,
        "the decoder reads {} header markers, each a reassemble trigger",
        view.header_markers
    );
}

// =============================================================================
// Round 5 (critic review of `490206c3`): the segment cap counts every segment of the file, the
// Huffman tables are capped by count, the scans' declared work is bounded, and ordinary camera
// metadata is still admitted. The worst-case timing behind the bounds is
// `tests/image_worst_case.rs`.
// =============================================================================

/// The offset of the `n`-th (0-based) start-of-scan marker. Entropy-coded data stuffs every
/// `0xFF`, so `FF DA` only ever begins a marker.
fn nth_scan(bytes: &[u8], n: usize) -> usize {
    bytes
        .windows(2)
        .enumerate()
        .filter(|(_, w)| *w == [0xFF, 0xDA])
        .nth(n)
        .map(|(at, _)| at)
        .expect("the scan")
}

/// The segments the walk counts in a file: every marker that carries a length.
fn segment_count(bytes: &[u8]) -> usize {
    let (mut at, mut count, mut in_scan) = (2, 0, false);
    while at + 1 < bytes.len() {
        let (byte, marker) = (bytes[at], bytes[at + 1]);
        if byte != 0xFF || (in_scan && (marker == 0 || (0xD0..=0xD7).contains(&marker))) {
            at += 1;
            continue;
        }
        if marker == 0xD9 {
            break;
        }
        count += 1;
        in_scan = marker == 0xDA;
        at += 2 + usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
    }
    count
}

/// One inter-scan segment the decoder parses and the metadata cap does not count, by turns: a
/// quantisation table in the unused slot 3, an unknown JPGn marker, an empty Huffman table in the
/// unused AC slot 3.
fn inter_scan_segment(i: usize) -> Vec<u8> {
    match i % 3 {
        0 => [&[0xFF, 0xDB, 0x00, 0x43, 0x03][..], &[1; 64]].concat(),
        1 => vec![0xFF, 0xF0, 0x00, 0x02],
        _ => [&[0xFF, 0xC4, 0x00, 0x13, 0x13][..], &[0; 16]].concat(),
    }
}

/// **The segment cap counts every segment of the file, not only those before the first scan**
/// (critic review of `490206c3`, finding 1). `zune-jpeg` 0.5.15's progressive loop
/// (`mcu_prog.rs`) parses every non-scan marker between scans — DHT, DQT, DRI, unknown markers —
/// so the round-4 cap on header-phase segments left them bounded only by the 32 MiB file. Here a
/// progressive fixture (24 segments of its own, ten scans) carries quantisation tables, unknown
/// markers and empty Huffman tables between its first and second scans:
///
/// - up to the cap the file is admitted and decodes to exactly the fixture's pixels (the inserted
///   tables sit in slots no scan uses);
/// - one segment past it the walk refuses it, without allocating.
///
/// **Mutation.** Count only the segments before the first scan (round 4's rule): the file one past
/// the cap is admitted and the refusal assertion fails.
#[test]
fn segments_between_scans_count_against_the_whole_file_cap() {
    let base = file("tolstoy-progressive.jpg");
    let own = segment_count(&base);
    assert_eq!(own, 24, "the fixture's own segments");
    let second = nth_scan(&base, 1);
    let build = |n: usize| {
        let mut f = base[..second].to_vec();
        for i in 0..n {
            f.extend(inter_scan_segment(i));
        }
        f.extend_from_slice(&base[second..]);
        f
    };
    let cap = MAX_JPEG_SEGMENTS as usize;
    let at_cap = build(cap - own);
    assert_eq!(segment_count(&at_cap), cap);
    let (_, image) = decoded("tolstoy-progressive.jpg at the segment cap", &at_cap);
    let (_, plain) = decoded("tolstoy-progressive.jpg", &base);
    assert_eq!(image, plain, "the inserted segments change no pixel");
    let over = build(cap - own + 1);
    let (refused, peak, allocations) = counted(|| ImageHeader::read(&over, &IMAGE_LIMITS));
    assert_eq!((peak, allocations), (0, 0), "refused without allocating");
    assert_eq!(
        refused,
        Err(ImageRefusal::Unsupported(
            "a JPEG of more than 4,096 marker segments"
        ))
    );
}

/// **Huffman tables are capped by their count, not by the segments that carry them** (round 5).
/// One DHT segment holds up to 3,854 empty tables, and `zune-jpeg` 0.5.15 builds each one's
/// lookup tables as it parses it: before this cap 32 MiB of them in 512 segments took 505 ms to
/// decode (release; `tests/image_worst_case.rs`). The walk counts the tables exactly as the
/// decoder parses them. Here one segment after the fixture's own two tables carries the rest:
/// 2,048 in all are admitted and decode; 2,049 are refused without allocating.
///
/// **Mutation.** Remove the cap, or count DHT segments instead of tables: the 2,049-table file is
/// admitted and the refusal assertion fails.
#[test]
fn huffman_tables_are_capped_by_count() {
    let base = file("crop-gray.jpg");
    let own = 2;
    let build = |n: usize| {
        let body: Vec<u8> = [&[0x13_u8][..], &[0; 16]].concat().repeat(n);
        let mut segment = vec![0xFF, 0xC4];
        segment.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
        segment.extend(body);
        with_segments(&base, 1, |_| segment.clone())
    };
    let cap = MAX_JPEG_HUFFMAN_TABLES as usize;
    let (_, image) = decoded("2,048 Huffman tables", &build(cap - own));
    assert_eq!((image.width, image.height), (120, 104));
    let over = build(cap - own + 1);
    let (refused, peak, allocations) = counted(|| ImageHeader::read(&over, &IMAGE_LIMITS));
    assert_eq!((peak, allocations), (0, 0), "refused without allocating");
    assert_eq!(
        refused,
        Err(ImageRefusal::Unsupported(
            "a JPEG of more than 2,048 Huffman tables"
        ))
    );
}

/// **A Huffman table must have a code within the decoder's lookahead** (round 6). `zune-jpeg`
/// 0.5.15 resolves codes of up to `HUFF_LOOKAHEAD` (9) bits by one lookup and longer ones bit by
/// bit, and once a scan's data runs out it reads zero bits, which decode as the table's shortest
/// code: a table whose codes are all longer keeps every block of a data-less scan on the slow
/// path (`tests/image_worst_case.rs`). The walk refuses a table with codes but none of at most 9
/// bits, wherever its DHT segment stands and whichever table of the segment it is; a table whose
/// shortest code is 9 bits, or an empty table, is admitted. Each control inserts, after the
/// fixture's SOI, one DHT segment of an admitted AC table in slot 2 and the table under test in
/// slot 3, which no scan uses, so an admitted file decodes to the fixture's own pixels.
///
/// **Mutation.** Remove the rule, or test 10 bits instead of 9: the 10-bit file is admitted and the
/// refusal assertion fails. Test 8 bits: the 9-bit file is refused and its decode fails.
#[test]
fn huffman_tables_need_a_code_within_the_lookahead() {
    assert_eq!(JPEG_HUFFMAN_LOOKAHEAD_BITS, 9);
    let base = file("crop-gray.jpg");
    let (_, plain) = decoded("crop-gray.jpg", &base);
    // One code of each length in `lengths` (at most one a length, so the table is a legal prefix
    // code), AC slot `slot`.
    let table = |slot: u8, lengths: &[u8]| {
        let mut body = vec![0x10 | slot];
        let mut counts = [0_u8; 16];
        for &l in lengths {
            counts[usize::from(l) - 1] += 1;
        }
        body.extend_from_slice(&counts);
        body.extend((0..lengths.len()).map(|i| i as u8));
        body
    };
    let build = |lengths: &[u8]| {
        let body = [table(2, &[1, 2]), table(3, lengths)].concat();
        let mut segment = vec![0xFF, 0xC4];
        segment.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
        segment.extend(body);
        with_segments(&base, 1, |_| segment.clone())
    };
    let admitted: [&[u8]; 5] = [&[], &[1], &[9], &[9, 16], &[2, 10, 16]];
    for lengths in admitted {
        let (_, image) = decoded(&format!("a table of codes {lengths:?}"), &build(lengths));
        assert_eq!(
            image, plain,
            "{lengths:?}: the unused table changes no pixel"
        );
    }
    let refused: [&[u8]; 4] = [&[10], &[16], &[10, 11, 12], &[11, 16]];
    for lengths in refused {
        let file = build(lengths);
        let (outcome, peak, allocations) = counted(|| ImageHeader::read(&file, &IMAGE_LIMITS));
        assert_eq!(
            (peak, allocations),
            (0, 0),
            "{lengths:?}: refused without allocating"
        );
        assert_eq!(
            outcome,
            Err(ImageRefusal::Unsupported(
                "a JPEG Huffman table whose shortest code is longer than 9 bits"
            )),
            "{lengths:?}"
        );
    }
}

/// A JPEG of only headers, for the walk: SOI, a frame header of `width` × `height` with three
/// components (luma sampling `luma`, chroma 1 × 1), then each scan `(components, Ss, Se, Ah, Al)`
/// followed by one byte of entropy-coded data, then EOI. The walk computes the declared work from
/// these alone.
fn scan_headers(
    progressive: bool,
    luma: u8,
    width: u16,
    height: u16,
    scans: &[(&[u8], u8, u8, u8, u8)],
) -> Vec<u8> {
    let mut f = vec![
        0xFF,
        0xD8,
        0xFF,
        if progressive { 0xC2 } else { 0xC0 },
        0,
        17,
        8,
    ];
    f.extend_from_slice(&height.to_be_bytes());
    f.extend_from_slice(&width.to_be_bytes());
    f.extend_from_slice(&[3, 1, luma, 0, 2, 0x11, 0, 3, 0x11, 0]);
    for (components, ss, se, ah, al) in scans {
        f.extend_from_slice(&[0xFF, 0xDA, 0, 6 + 2 * components.len() as u8]);
        f.push(components.len() as u8);
        for c in *components {
            f.extend_from_slice(&[*c, 0]);
        }
        f.extend_from_slice(&[*ss, *se, (ah << 4) | al, 0x00]);
    }
    f.extend_from_slice(&[0xFF, 0xD9]);
    f
}

/// libjpeg-turbo's default progressive script for YCbCr (`jpeg_simple_progression`), as the
/// SOS headers `cjpeg -progressive`, `jpegtran -progressive` and Pillow write.
const LIBJPEG_SCRIPT: [(&[u8], u8, u8, u8, u8); 10] = [
    (&[1, 2, 3], 0, 0, 0, 1),
    (&[1], 1, 5, 0, 2),
    (&[3], 1, 63, 0, 1),
    (&[2], 1, 63, 0, 1),
    (&[1], 6, 63, 0, 2),
    (&[1], 1, 63, 2, 1),
    (&[1, 2, 3], 0, 0, 1, 0),
    (&[3], 1, 63, 1, 0),
    (&[2], 1, 63, 1, 0),
    (&[1], 1, 63, 1, 0),
];

/// **The scans' declared work is bounded, and the bound admits the files real encoders write at
/// the pixel limit** (round 5). Each scan's work is `Σ blocks · (2 + band)` over its components
/// (`band = Se − Ss + 1`, 64 in a sequential frame); the file's must stay within `2²⁷`. Before
/// the bound a 32 MiB progressive file of 256 scans decoded in 1.15 s (release,
/// `tests/image_worst_case.rs`); at the bound the slowest crafted file takes 0.66 s.
///
/// The literals, at 4,096 × 4,096 (`2²⁴` pixels, 262,144 blocks a full plane):
///
/// | File | Work | Outcome |
/// | --- | ---: | --- |
/// | baseline 4:4:4, one scan | 786,432 · 66 = 51,904,512 | admitted |
/// | libjpeg-turbo's default progressive script, 4:4:4 | 124,518,400 | admitted |
/// | the same, 4:2:0 | 71,041,024 | admitted |
/// | the 4:4:4 script and one more whole-band luma refinement | 141,557,760 | refused |
///
/// A scan that names a component its frame lacks, or a spectral selection past 63 or reversed, is
/// malformed. Every refusal allocates nothing.
///
/// **Mutations.** Drop the work check: the last file is admitted. Count a band as one coefficient,
/// drop the two visits of block overhead, or use the declared band in a sequential frame: a work
/// literal differs.
#[test]
fn the_scan_work_bound_admits_real_scripts_and_refuses_more() {
    let read = |name: &str, bytes: &[u8]| {
        let (header, peak, allocations) = counted(|| ImageHeader::read(bytes, &IMAGE_LIMITS));
        assert_eq!((peak, allocations), (0, 0), "{name}: allocates nothing");
        header
    };
    let work = |name: &str, bytes: &[u8]| {
        read(name, bytes)
            .unwrap_or_else(|r| panic!("{name}: {r}"))
            .scan_work()
            .expect("a JPEG")
    };
    let side = 4096;
    // A sequential frame decodes all 64 coefficients whatever its scan declares.
    let baseline = scan_headers(false, 0x11, side, side, &[(&[1, 2, 3], 0, 0, 0, 0)]);
    assert_eq!(work("baseline", &baseline), 786_432 * 66);
    let full = scan_headers(true, 0x11, side, side, &LIBJPEG_SCRIPT);
    assert_eq!(work("libjpeg 4:4:4", &full), 124_518_400);
    let subsampled = scan_headers(true, 0x22, side, side, &LIBJPEG_SCRIPT);
    assert_eq!(work("libjpeg 4:2:0", &subsampled), 71_041_024);
    let mut more = LIBJPEG_SCRIPT.to_vec();
    more.push((&[1], 1, 63, 1, 0));
    let more = scan_headers(true, 0x11, side, side, &more);
    assert_eq!(
        MAX_JPEG_SCAN_WORK,
        1 << 27,
        "the bound the literals are for"
    );
    assert_eq!(
        read("one more refinement", &more),
        Err(ImageRefusal::Unsupported(
            "a JPEG whose scans exceed the decoding work bound"
        ))
    );
    // The same script on a smaller image is admitted: the bound is work, not scan count.
    let smaller = scan_headers(true, 0x11, 3000, 3000, &{
        let mut s = LIBJPEG_SCRIPT.to_vec();
        s.push((&[1], 1, 63, 1, 0));
        s
    });
    assert!(read("3000 x 3000", &smaller).is_ok());
    for (name, scan) in [
        (
            "an absent component",
            (&[4_u8][..], 1_u8, 63_u8, 0_u8, 0_u8),
        ),
        ("Se past 63", (&[1_u8][..], 1, 64, 0, 0)),
        ("Se before Ss", (&[1_u8][..], 9, 8, 0, 0)),
    ] {
        let bytes = scan_headers(true, 0x11, 64, 64, &[(&[1, 2, 3], 0, 0, 0, 0), scan]);
        assert!(
            matches!(read(name, &bytes), Err(ImageRefusal::Malformed(_))),
            "{name}"
        );
    }
}

/// A little-endian TIFF IFD entry's value bytes, and its type and count.
struct TiffEntry {
    tag: u16,
    kind: u16,
    count: u32,
    value: Vec<u8>,
}

fn ascii(tag: u16, text: &str) -> TiffEntry {
    let mut value = text.as_bytes().to_vec();
    value.push(0);
    TiffEntry {
        tag,
        kind: 2,
        count: value.len() as u32,
        value,
    }
}

fn short(tag: u16, value: u16) -> TiffEntry {
    TiffEntry {
        tag,
        kind: 3,
        count: 1,
        value: [value.to_le_bytes(), [0, 0]].concat(),
    }
}

fn long(tag: u16, value: u32) -> TiffEntry {
    TiffEntry {
        tag,
        kind: 4,
        count: 1,
        value: value.to_le_bytes().to_vec(),
    }
}

fn rational(tag: u16, numerator: u32, denominator: u32) -> TiffEntry {
    TiffEntry {
        tag,
        kind: 5,
        count: 1,
        value: [numerator.to_le_bytes(), denominator.to_le_bytes()].concat(),
    }
}

fn undefined(tag: u16, value: Vec<u8>) -> TiffEntry {
    TiffEntry {
        tag,
        kind: 7,
        count: value.len() as u32,
        value,
    }
}

/// Appends an IFD at `tiff.len()` (word-aligned), its out-of-line values after it, and returns the
/// offset of its next-IFD field. `patch` entries are LONG offsets filled in later by the caller.
fn write_ifd(tiff: &mut Vec<u8>, entries: &[TiffEntry]) -> usize {
    if tiff.len() % 2 == 1 {
        tiff.push(0);
    }
    let start = tiff.len();
    let mut data = start + 2 + 12 * entries.len() + 4;
    let mut out_of_line = Vec::new();
    tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for entry in entries {
        tiff.extend_from_slice(&entry.tag.to_le_bytes());
        tiff.extend_from_slice(&entry.kind.to_le_bytes());
        tiff.extend_from_slice(&entry.count.to_le_bytes());
        if entry.value.len() <= 4 {
            let mut inline = entry.value.clone();
            inline.resize(4, 0);
            tiff.extend(inline);
        } else {
            tiff.extend_from_slice(&(data as u32).to_le_bytes());
            out_of_line.extend_from_slice(&entry.value);
            data += entry.value.len();
            if data % 2 == 1 {
                out_of_line.push(0);
                data += 1;
            }
        }
    }
    let next = tiff.len();
    tiff.extend_from_slice(&[0; 4]);
    tiff.extend(out_of_line);
    next
}

/// **Ordinary camera metadata is still admitted** (round 5, item 3). A file laid out as a camera
/// writes it: an APP1 EXIF segment (IFD0 with make, model, orientation 6, resolution, software and
/// date; an Exif sub-IFD with exposure, aperture, ISO, original date and an 8 KiB maker note; IFD1
/// with an embedded JPEG thumbnail — whose own SOI, segments and EOI sit inside the APP1 body), a
/// standard XMP packet (`http://ns.adobe.com/xap/1.0/`, the ordinary namespace, not the extension
/// the walk refuses), padded with whitespace as editors write it, and an APP2 ICC profile chunk,
/// before a JFIF photograph. The walk admits it, counts four APPn segments (EXIF, XMP, ICC, JFIF),
/// reads orientation 6 from the EXIF, and the file decodes upright within its demand.
///
/// **Mutation.** Refuse any APP1 that begins with the ordinary XMP namespace, or stop the walk at
/// the thumbnail's EOI: the admission assertion fails.
#[test]
fn camera_exif_and_xmp_are_admitted() {
    let thumbnail = file("crop.jpg");
    let mut tiff = b"II*\0\x08\0\0\0".to_vec();
    // IFD0's Exif pointer and next-IFD field are patched once their targets are written.
    let ifd0 = [
        ascii(0x010F, "Canon"),
        ascii(0x0110, "Canon EOS 5D Mark IV"),
        short(0x0112, 6),
        rational(0x011A, 72, 1),
        rational(0x011B, 72, 1),
        short(0x0128, 2),
        ascii(0x0131, "Firmware Version 1.3.3"),
        ascii(0x0132, "2026:10:09 12:34:56"),
        long(0x8769, 0),
    ];
    let exif_pointer = 8 + 2 + 12 * 8 + 8;
    let ifd0_next = write_ifd(&mut tiff, &ifd0);
    let exif_at = tiff.len() + tiff.len() % 2;
    tiff[exif_pointer..exif_pointer + 4].copy_from_slice(&(exif_at as u32).to_le_bytes());
    let maker_note: Vec<u8> = (0..8192_u32).map(|i| (i * 7 % 251) as u8).collect();
    write_ifd(
        &mut tiff,
        &[
            rational(0x829A, 1, 250),
            rational(0x829D, 56, 10),
            short(0x8827, 400),
            ascii(0x9003, "2026:10:09 12:34:56"),
            undefined(0x927C, maker_note),
            long(0xA002, 320),
            long(0xA003, 443),
        ],
    );
    let ifd1_at = tiff.len() + tiff.len() % 2;
    tiff[ifd0_next..ifd0_next + 4].copy_from_slice(&(ifd1_at as u32).to_le_bytes());
    let thumbnail_at_field = ifd1_at + 2 + 12 + 8;
    write_ifd(
        &mut tiff,
        &[
            short(0x0103, 6),
            long(0x0201, 0),
            long(0x0202, thumbnail.len() as u32),
        ],
    );
    let thumbnail_at = tiff.len();
    tiff[thumbnail_at_field..thumbnail_at_field + 4]
        .copy_from_slice(&(thumbnail_at as u32).to_le_bytes());
    tiff.extend_from_slice(&thumbnail);
    let app = |marker: u8, body: &[u8]| {
        let mut segment = vec![0xFF, marker];
        segment.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
        segment.extend_from_slice(body);
        segment
    };
    let exif = app(0xE1, &[&b"Exif\0\0"[..], &tiff].concat());
    let packet = concat!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>",
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF ",
        "xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" ",
        "xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\" xmp:CreatorTool=\"Canon EOS 5D Mark IV\" ",
        "xmp:Rating=\"3\" tiff:Orientation=\"6\"/></rdf:RDF></x:xmpmeta>",
    );
    let xmp_body = [
        &b"http://ns.adobe.com/xap/1.0/\0"[..],
        packet.as_bytes(),
        &b" ".repeat(2048),
        b"<?xpacket end=\"w\"?>",
    ]
    .concat();
    let xmp = app(0xE1, &xmp_body);
    let icc_body = [
        &b"ICC_PROFILE\0\x01\x01"[..],
        &(0..3144_u32).map(|i| (i % 256) as u8).collect::<Vec<_>>(),
    ]
    .concat();
    let icc = app(0xE2, &icc_body);
    let photograph = file("tolstoy.jpg");
    let camera: Vec<u8> = [&photograph[..2], &exif, &xmp, &icc, &photograph[2..]].concat();
    let (header, image) = decoded("camera-like EXIF + XMP + ICC", &camera);
    assert_eq!(header.app_segments(), Some(4), "EXIF, XMP, ICC and JFIF");
    assert_eq!(header.orientation().value(), 6);
    assert_eq!((image.width, image.height), (443, 320), "turned upright");
    let (_, plain) = decoded("tolstoy.jpg", &photograph);
    // Orientation 6 shows the stored pixel (y, h - 1 - x) at (x, y).
    let pixel = |rgb: &[u8], width: usize, x: usize, y: usize| {
        rgb[3 * (y * width + x)..3 * (y * width + x) + 3].to_vec()
    };
    for (x, y) in [(0, 0), (442, 0), (0, 319), (200, 100)] {
        assert_eq!(
            pixel(&image.rgb, 443, x, y),
            pixel(&plain.rgb, 320, y, 442 - x),
            "({x}, {y})"
        );
    }
}
