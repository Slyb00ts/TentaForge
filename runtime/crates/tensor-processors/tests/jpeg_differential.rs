// =============================================================================
// File: jpeg_differential.rs
// Description: The project-owned JPEG decoder against the pinned zune-jpeg 0.5.15 oracle (TF-P02-080 slice B1): pixel identity on every file the oracle decodes, and the refusals compared, over a generated corpus of every sampling-factor pair, scan script, restart interval and size class, and over the committed fixtures.
// Example: cargo test -p tenta-tensor-processors --test jpeg_differential
// =============================================================================

mod jpeg_writer;

use jpeg_writer::{Coding, Component, Rng, Scan, Spec, Style, coefficients, encode, quant_table};
use tenta_cpu_simd::Isa;
use tenta_tensor_processors::jpeg::decode_rgb_at;
use tenta_tensor_processors::{IMAGE_LIMITS, ImageHeader, ImageRefusal};

/// The oracle: `image-decode` v1 as it was defined before slice B1 (zune-jpeg 0.5.15, strict,
/// scalar), stored orientation.
fn zune(bytes: &[u8]) -> Result<Vec<u8>, String> {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;
    let options = DecoderOptions::new_safe()
        .set_strict_mode(true)
        .set_max_width(1 << 16)
        .set_max_height(1 << 16)
        .jpeg_set_max_scans(256)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(|e| format!("{e:?}"))?;
    let (w, h) = decoder.dimensions().ok_or("no dimensions")?;
    if decoder.output_buffer_size() != Some(3 * w * h) {
        return Err("colour model".into());
    }
    let mut out = vec![0; 3 * w * h];
    decoder
        .decode_into(&mut out)
        .map_err(|e| format!("{e:?}"))?;
    Ok(out)
}

/// The decoder under test, behind the header walk, at every instruction-set level this CPU has
/// (slice B2): every level must give the same pixels or the same refusal; the scalar result is
/// the one compared with the oracle.
fn ours(bytes: &[u8]) -> Result<Vec<u8>, ImageRefusal> {
    let header = ImageHeader::read(bytes, &IMAGE_LIMITS)?;
    let isa = Isa::detect();
    let mut levels = isa.available_levels();
    let scalar = isa
        .restricted_to(levels.next().expect("the scalar level"))
        .expect("an available level");
    let reference = decode_rgb_at(bytes, &header, scalar, &mut ());
    for level in levels {
        let forced = isa.restricted_to(level).expect("an available level");
        let result = decode_rgb_at(bytes, &header, forced, &mut ());
        assert!(
            result == reference,
            "the {} kernels decode differently from the scalar ones",
            level.name()
        );
    }
    reference
}

#[derive(Default, Debug)]
struct Tally {
    equal: usize,
    both_refused: usize,
    differ: Vec<String>,
    only_oracle: Vec<String>,
    only_ours: Vec<String>,
}

impl Tally {
    fn check(&mut self, name: &str, bytes: &[u8]) {
        let walk = ImageHeader::read(bytes, &IMAGE_LIMITS);
        let oracle = if walk.is_ok() {
            zune(bytes)
        } else {
            Err("walk".into())
        };
        match (oracle, ours(bytes)) {
            (Ok(a), Ok(b)) => {
                if a == b {
                    self.equal += 1;
                } else {
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let count = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                    self.differ
                        .push(format!("{name}: {count} bytes differ, first at {first:?}"));
                }
            }
            (Err(_), Err(_)) => self.both_refused += 1,
            (Ok(_), Err(e)) => self.only_oracle.push(format!("{name}: ours refused: {e}")),
            (Err(e), Ok(_)) => self.only_ours.push(format!("{name}: oracle refused: {e}")),
        }
    }

    /// The tally's assertions: no pixel difference and no file only ours decodes; every file only
    /// the oracle decodes is refused by one of `allowed` (the annex §E.2/§H refusals).
    fn assert_clean(&self, label: &str, allowed: &[&str]) {
        self.report(label);
        assert!(self.differ.is_empty(), "{label}: {:?}", self.differ);
        assert!(self.only_ours.is_empty(), "{label}: {:?}", self.only_ours);
        for line in &self.only_oracle {
            assert!(
                allowed.iter().any(|reason| line.ends_with(reason)),
                "{label}: an unexpected refusal: {line}"
            );
        }
        assert!(self.equal > 0, "{label}: nothing compared");
    }

    fn report(&self, label: &str) {
        println!(
            "{label}: equal {}, both refused {}, differ {}, oracle-only {}, ours-only {}",
            self.equal,
            self.both_refused,
            self.differ.len(),
            self.only_oracle.len(),
            self.only_ours.len()
        );
        let limit = std::env::var("TALLY_LINES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40);
        for line in self
            .differ
            .iter()
            .chain(&self.only_oracle)
            .chain(&self.only_ours)
            .take(limit)
        {
            println!("  {line}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spec(
    width: u16,
    height: u16,
    factors: &[(u8, u8)],
    coding: Coding,
    scans: Vec<Scan>,
    restart: u16,
    rng: &mut Rng,
    sixteen: bool,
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
            .map(|slot| (slot as u8, sixteen, quant_table(rng, sixteen)))
            .collect(),
        adobe: None,
        exif_orientation: None,
        jfif: true,
    }
}

/// The refusals of the v1 sampling family (annex §E.2): zune-jpeg 0.5.15 decodes these files, but
/// not as T.81 defines them (rows of the wrong component, a row budget, repeated rows at band
/// boundaries) — measured against libjpeg-turbo in the B1 evidence.
const FAMILY_REFUSALS: [&str; 4] = [
    "a JPEG whose sampling factors do not divide the largest",
    "a JPEG whose first component is not sampled the most",
    "a JPEG mixing replicated and vertically filtered components",
    "a JPEG whose replicated component exceeds the row budget",
];

/// The sequential refusals (annex §H.3).
const SEQUENTIAL_REFUSALS: [&str; 2] = [
    "a sequential JPEG whose subsampled components come in separate scans",
    "a sequential JPEG whose restart intervals straddle its scans",
];

/// Whether a three-component configuration is one every encoder writes (the first component
/// sampled the most, the others 1 × 1 or equal to it): these must all decode identically.
fn common(factors: &[(u8, u8)]) -> bool {
    let first = factors[0];
    factors[1..].iter().all(|&f| f == (1, 1) || f == first)
}

/// Every sampling configuration of the v1 family (component 0 sampled the most, the others
/// dividing it) for three components, from the factors 1, 2, 4 horizontally and 1–4 vertically.
fn family() -> Vec<Vec<(u8, u8)>> {
    let mut out = Vec::new();
    for h0 in [1_u8, 2, 4] {
        for v0 in 1_u8..=4 {
            for h1 in [1_u8, 2, 4] {
                for v1 in 1_u8..=4 {
                    for h2 in [1_u8, 2, 4] {
                        for v2 in 1_u8..=4 {
                            let f = [(h0, v0), (h1, v1), (h2, v2)];
                            if f.iter().all(|&(h, v)| h0 % h == 0 && v0 % v == 0) {
                                out.push(f.to_vec());
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// **Every three-component sampling configuration** (factors 1–4 each way, 4,096 of them) at a
/// one-MCU, a two-MCU-row and an odd multi-MCU size, baseline: identical pixels wherever both
/// decode, no file only ours decodes, and every file only the oracle decodes refused by a family
/// rule; every common configuration decodes identically.
///
/// **Mutations.** Drop the vertical edge rule (replicate at the band, not the image), swap the
/// `(2, 1)` and `(1, 2)` filters, or let a family rule through: pixels differ or a refusal is not
/// the oracle's.
#[test]
fn every_sampling_configuration_matches_the_oracle_or_is_a_family_refusal() {
    let mut tally = Tally::default();
    let mut rng = Rng(12345);
    let range = [1_u8, 2, 3, 4];
    for (w, h) in [(1_u16, 1_u16), (17, 9), (33, 47)] {
        for h0 in range {
            for v0 in range {
                for h1 in range {
                    for v1 in range {
                        for h2 in range {
                            for v2 in range {
                                let factors = [(h0, v0), (h1, v1), (h2, v2)];
                                let s = spec(
                                    w,
                                    h,
                                    &factors,
                                    Coding::Baseline,
                                    vec![Scan::sequential(vec![0, 1, 2])],
                                    0,
                                    &mut rng,
                                    false,
                                );
                                let c = coefficients(&s, rng.next(), Style::Photo);
                                let file = encode(&s, &c);
                                if common(&factors) && factors.iter().all(|f| f.0 != 3) {
                                    let a = zune(&file).expect("the oracle decodes a common file");
                                    assert_eq!(Some(a), ours(&file).ok(), "{w}x{h} {factors:?}");
                                }
                                tally.check(&format!("{w}x{h} {factors:?}"), &file);
                            }
                        }
                    }
                }
            }
        }
    }
    tally.assert_clean("sampling configurations", &FAMILY_REFUSALS);
}

/// **Progressive, restart and grey files**: every declared grey factor pair with the baseline,
/// libjpeg's default progressive script and a deep successive-approximation script, each with no
/// restart, a restart every block and every five; every v1-family configuration with both
/// progressive scripts (and restarts every two MCUs); every family configuration baseline with
/// restart intervals 1, 3 and 7, ordinary and extreme coefficients under 16-bit tables.
#[test]
fn progressive_restart_and_grey_files_match_the_oracle() {
    let mut rng = Rng(777);
    let mut tally = Tally::default();
    for (w, h) in [(1_u16, 1_u16), (9, 17), (40, 23)] {
        for hf in 1_u8..=4 {
            for vf in 1_u8..=4 {
                for (coding, scans) in [
                    (Coding::Baseline, vec![Scan::sequential(vec![0])]),
                    (Coding::Progressive, jpeg_writer::default_progression(1)),
                    (Coding::Progressive, jpeg_writer::deep_progression(1, 3)),
                ] {
                    for restart in [0_u16, 1, 5] {
                        let s = spec(
                            w,
                            h,
                            &[(hf, vf)],
                            coding,
                            scans.clone(),
                            restart,
                            &mut rng,
                            false,
                        );
                        let c = coefficients(&s, rng.next(), Style::Photo);
                        tally.check(
                            &format!(
                                "grey {w}x{h} {hf}x{vf} {coding:?} rst{restart} {}",
                                scans.len()
                            ),
                            &encode(&s, &c),
                        );
                    }
                }
            }
        }
    }
    // A one-component frame is refused only where the walk refuses it (h = 3).
    tally.assert_clean("grey", &[]);
    let mut tally = Tally::default();
    for factors in family() {
        for (w, h) in [(1_u16, 1_u16), (17, 9), (40, 37)] {
            for (name, scans) in [
                ("default", jpeg_writer::default_progression(3)),
                ("deep2", jpeg_writer::deep_progression(3, 2)),
            ] {
                for restart in [0_u16, 2] {
                    let s = spec(
                        w,
                        h,
                        &factors,
                        Coding::Progressive,
                        scans.clone(),
                        restart,
                        &mut rng,
                        false,
                    );
                    let c = coefficients(&s, rng.next(), Style::Photo);
                    tally.check(
                        &format!("{w}x{h} {factors:?} {name} rst{restart}"),
                        &encode(&s, &c),
                    );
                }
            }
        }
    }
    tally.assert_clean("progressive family", &FAMILY_REFUSALS);
    let mut tally = Tally::default();
    for factors in family() {
        for (w, h) in [(17_u16, 9_u16), (40, 37)] {
            for restart in [1_u16, 3, 7] {
                for style in [Style::Photo, Style::Extreme, Style::Flat] {
                    let coding = if restart == 3 {
                        Coding::Extended
                    } else {
                        Coding::Baseline
                    };
                    let s = spec(
                        w,
                        h,
                        &factors,
                        coding,
                        vec![Scan::sequential(vec![0, 1, 2])],
                        restart,
                        &mut rng,
                        style == Style::Extreme,
                    );
                    let c = coefficients(&s, rng.next(), style);
                    tally.check(
                        &format!("{w}x{h} {factors:?} rst{restart} {style:?}"),
                        &encode(&s, &c),
                    );
                }
            }
        }
    }
    tally.assert_clean("baseline restart family", &FAMILY_REFUSALS);
}

/// **Sequential files of several scans** (one component per scan, or two then one, in any order,
/// with restart intervals): identical where the oracle decodes them as T.81 defines; refused when
/// a subsampled component has its own scan or a restart interval straddles scans, where the
/// oracle's output is not a decode (B1 evidence).
#[test]
fn multi_scan_sequential_files_match_the_oracle_or_are_refused() {
    let mut rng = Rng(4242);
    let mut tally = Tally::default();
    for factors in [
        vec![(1_u8, 1_u8), (1, 1), (1, 1)],
        vec![(2, 2), (1, 1), (1, 1)],
        vec![(2, 1), (1, 1), (1, 1)],
    ] {
        for (w, h) in [(17_u16, 9_u16), (40, 37), (64, 64)] {
            for scans in [
                vec![
                    Scan::sequential(vec![0]),
                    Scan::sequential(vec![1]),
                    Scan::sequential(vec![2]),
                ],
                vec![Scan::sequential(vec![0, 1]), Scan::sequential(vec![2])],
                vec![Scan::sequential(vec![2]), Scan::sequential(vec![0, 1])],
            ] {
                for restart in [0_u16, 2, 4] {
                    let s = spec(
                        w,
                        h,
                        &factors,
                        Coding::Baseline,
                        scans.clone(),
                        restart,
                        &mut rng,
                        false,
                    );
                    let c = coefficients(&s, rng.next(), Style::Photo);
                    let order: Vec<_> = scans.iter().map(|s| s.components.clone()).collect();
                    tally.check(
                        &format!("multiscan {w}x{h} {factors:?} {order:?} rst{restart}"),
                        &encode(&s, &c),
                    );
                }
            }
        }
    }
    tally.assert_clean("multi-scan sequential", &SEQUENTIAL_REFUSALS);
}

/// **Colour models and metadata**: Adobe APP14 transforms 0 (three components: RGB), 1 (YCbCr)
/// and 2 (YCCK on three components: YCbCr) and an unknown one (refused by both), component
/// identifiers R, G, B, a grey frame after an Adobe segment, every EXIF orientation through
/// `decode_rgb` against the oracle's pixels oriented by the TIFF rule, and motion-JPEG frames
/// without Huffman tables (AVI1).
#[test]
fn colour_models_orientations_and_default_tables_match_the_oracle() {
    let mut rng = Rng(31337);
    let mut tally = Tally::default();
    for adobe in [Some(0_u8), Some(1), Some(2), Some(7), None] {
        for factors in [
            vec![(1_u8, 1_u8), (1, 1), (1, 1)],
            vec![(2, 2), (1, 1), (1, 1)],
            vec![(1, 1)],
        ] {
            for rgb_ids in [false, true] {
                let n = factors.len();
                let mut s = spec(
                    23,
                    19,
                    &factors,
                    Coding::Baseline,
                    vec![Scan::sequential((0..n).collect())],
                    0,
                    &mut rng,
                    false,
                );
                s.adobe = adobe;
                if rgb_ids && n == 3 {
                    for (c, id) in s.components.iter_mut().zip(*b"RGB") {
                        c.id = id;
                    }
                }
                let c = coefficients(&s, rng.next(), Style::Photo);
                tally.check(
                    &format!("adobe {adobe:?} {factors:?} rgb-ids {rgb_ids}"),
                    &encode(&s, &c),
                );
            }
        }
    }
    tally.assert_clean("colour models", &[]);
    // Orientation through the public decode.
    for orientation in 1_u16..=8 {
        let mut s = spec(
            21,
            13,
            &[(2, 2), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![Scan::sequential(vec![0, 1, 2])],
            0,
            &mut rng,
            false,
        );
        s.exif_orientation = Some(orientation);
        let file = encode(&s, &coefficients(&s, 5, Style::Photo));
        let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("header");
        let image = tenta_tensor_processors::decode_rgb(&file, &header).expect("decoded");
        let stored = zune(&file).expect("oracle");
        let (w, h) = (21_usize, 13_usize);
        let (ow, oh) = if orientation >= 5 { (h, w) } else { (w, h) };
        assert_eq!((image.width as usize, image.height as usize), (ow, oh));
        for y in 0..oh {
            for x in 0..ow {
                let (sx, sy) = match orientation {
                    2 => (w - 1 - x, y),
                    3 => (w - 1 - x, h - 1 - y),
                    4 => (x, h - 1 - y),
                    5 => (y, x),
                    6 => (y, h - 1 - x),
                    7 => (w - 1 - y, h - 1 - x),
                    8 => (w - 1 - y, x),
                    _ => (x, y),
                };
                let a = &image.rgb[3 * (y * ow + x)..3 * (y * ow + x) + 3];
                let b = &stored[3 * (sy * w + sx)..3 * (sy * w + sx) + 3];
                assert_eq!(a, b, "orientation {orientation} at ({x}, {y})");
            }
        }
    }
    // A motion-JPEG frame: AVI1 in APP0 and no DHT; the K.3 tables fill the empty slots.
    let s = spec(
        32,
        16,
        &[(2, 1), (1, 1), (1, 1)],
        Coding::Baseline,
        vec![Scan::sequential(vec![0, 1, 2])],
        0,
        &mut rng,
        false,
    );
    let file = encode(&s, &coefficients(&s, 9, Style::Photo));
    let stripped = strip_huffman(&file);
    let mjpeg = with_avi1(&strip_huffman(&jpeg_writer::encode_with_standard_tables(
        &s,
        &coefficients(&s, 9, Style::Photo),
    )));
    let mut tally = Tally::default();
    tally.check("avi1 without tables", &mjpeg);
    tally.assert_clean("motion JPEG", &[]);
    assert!(
        zune(&stripped).is_err() && ours(&stripped).is_err(),
        "no tables, no AVI1: refused"
    );
}

fn segments(file: &[u8]) -> Vec<(usize, usize, u8)> {
    let mut out = Vec::new();
    let mut i = 2;
    while i + 4 <= file.len() && file[i] == 0xFF && file[i + 1] != 0xDA {
        let len = usize::from(u16::from_be_bytes([file[i + 2], file[i + 3]]));
        out.push((i, i + 2 + len, file[i + 1]));
        i += 2 + len;
    }
    out
}

/// The file without its DHT segments.
fn strip_huffman(file: &[u8]) -> Vec<u8> {
    let mut out = file.to_vec();
    for (start, end, marker) in segments(file).into_iter().rev() {
        if marker == 0xC4 {
            out.drain(start..end);
        }
    }
    out
}

/// The file with an AVI1 APP0 segment after SOI.
fn with_avi1(file: &[u8]) -> Vec<u8> {
    let mut out = file[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE0, 0, 16]);
    out.extend_from_slice(b"AVI1\0\0\0\0\0\0\0\0\0\0");
    out.extend_from_slice(&file[2..]);
    out
}

/// **The committed JPEG fixtures** decode to the oracle's pixels.
#[test]
fn the_committed_fixtures_match_the_oracle() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut tally = Tally::default();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("fixtures")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
        .collect();
    names.sort();
    for path in &names {
        tally.check(
            &path.display().to_string(),
            &std::fs::read(path).expect("readable"),
        );
    }
    tally.assert_clean("fixtures", &[]);
}

/// **Every JPEG of a directory decodes to the oracle's pixels**: the 24 + 8 S6-0 photographs and
/// the real-encoder corpus (`make_corpus.sh`) live in the main checkout's git-ignored raw
/// captures, so the directory is named by `TENTA_JPEG_PHOTOS`; run with `--ignored`.
/// `TENTA_JPEG_KNOWN` lists file names whose difference is a recorded oracle defect.
#[test]
#[ignore = "needs TENTA_JPEG_PHOTOS (a directory of .jpg files)"]
fn photographs_match_the_oracle() {
    let dir = std::env::var("TENTA_JPEG_PHOTOS").expect("TENTA_JPEG_PHOTOS");
    let known: Vec<String> = std::env::var("TENTA_JPEG_KNOWN")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("the directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        })
        .collect();
    names.sort();
    let mut tally = Tally::default();
    for path in &names {
        let bytes = std::fs::read(path).expect("readable");
        tally.check(&path.display().to_string(), &bytes);
    }
    tally.report(&format!("{} files in {dir}", names.len()));
    tally
        .differ
        .retain(|line| !known.iter().any(|k| line.contains(k.as_str())));
    let allowed: Vec<&str> = FAMILY_REFUSALS
        .iter()
        .chain(&SEQUENTIAL_REFUSALS)
        .copied()
        .collect();
    tally.assert_clean("photographs", &allowed);
}

/// Writes the oracle's decode of `JPEG_FILE` to `JPEG_OUT` (diagnostic, for libjpeg-turbo
/// comparisons in the evidence).
#[test]
#[ignore = "diagnostic: JPEG_FILE and JPEG_OUT"]
fn write_the_oracle_decode() {
    let file = std::fs::read(std::env::var("JPEG_FILE").expect("JPEG_FILE")).expect("readable");
    std::fs::write(
        std::env::var("JPEG_OUT").expect("JPEG_OUT"),
        zune(&file).expect("decoded"),
    )
    .expect("written");
}
