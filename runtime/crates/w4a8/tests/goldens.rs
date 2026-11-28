// =============================================================================
// File: goldens.rs
// Description: Holds the checked-in W4A8 golden fixtures (v1 and v2) to the definition (each file is exactly what the definition writes) and every CPU kernel and the independent `tenta-reference` definition to the files' bytes, case by case; v2's products are finite but for its one zero-times-infinity row.
// Example: cargo test -p tenta-w4a8 --test goldens
// =============================================================================

#[path = "support/goldens.rs"]
mod goldens;

use std::collections::HashMap;

use tenta_cpu_simd::{Isa, SimdLevel};
use tenta_reference::w4a8 as reference;
use tenta_w4a8::{
    Expert, ExpertScratch, ExpertShape, KernelPath, Mxfp4Plane, QuantizedRows, expert_on,
    gated_silu, pack_plane, plane_bytes, product_on, quantize_row,
};

const FIXTURE: &str = include_str!("fixtures/w4a8-goldens-v1.txt");
const FIXTURE_V2: &str = include_str!("fixtures/w4a8-goldens-v2.txt");

/// Both fixtures, by name.
const FIXTURES: [(&str, &str); 2] = [("v1", FIXTURE), ("v2", FIXTURE_V2)];

fn f32s(text: &str) -> Vec<f32> {
    text.split_whitespace()
        .map(|t| f32::from_bits(u32::from_str_radix(t, 16).expect("an f32 bit pattern")))
        .collect()
}

fn nibbles(text: &str) -> Vec<u8> {
    text.chars()
        .map(|c| c.to_digit(16).expect("a code") as u8)
        .collect()
}

fn bytes(text: &str) -> Vec<u8> {
    text.as_bytes()
        .chunks(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).expect("ascii"), 16).expect("a byte"))
        .collect()
}

fn int8s(text: &str) -> Vec<i8> {
    bytes(text).into_iter().map(u8::cast_signed).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// One section: its `case` words and its lines in order.
struct Case<'a> {
    words: Vec<&'a str>,
    lines: Vec<(&'a str, &'a str)>,
}

impl Case<'_> {
    fn number(&self, key: &str) -> usize {
        let at = self
            .words
            .iter()
            .position(|w| *w == key)
            .expect("a case word");
        self.words[at + 1].parse().expect("a number")
    }

    fn first(&self, key: &str) -> &str {
        self.lines
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .expect("a line")
    }

    fn all(&self, key: &str) -> Vec<&str> {
        self.lines
            .iter()
            .filter(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .collect()
    }
}

fn cases(fixture: &'static str) -> Vec<Case<'static>> {
    let mut out: Vec<Case<'static>> = Vec::new();
    for line in fixture.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        if key == "case" {
            out.push(Case {
                words: rest.split_whitespace().collect(),
                lines: Vec::new(),
            });
        } else {
            out.last_mut()
                .expect("a case first")
                .lines
                .push((key, rest));
        }
    }
    out
}

fn paths(isa: Isa) -> Vec<KernelPath> {
    KernelPath::ALL
        .into_iter()
        .filter(|p| p.available(isa))
        .collect()
}

#[test]
fn the_fixture_is_what_the_definition_writes() {
    for (name, written, fixture) in [
        ("v1", goldens::fixture_text(), FIXTURE),
        ("v2", goldens::fixture_text_v2(), FIXTURE_V2),
    ] {
        assert!(
            written == fixture,
            "tests/fixtures/w4a8-goldens-{name}.txt is not the definition's output: a changed \
             definition must not change a frozen golden (write a new version instead)"
        );
    }
}

#[test]
fn the_fixture_covers_every_section() {
    let kinds: HashMap<&str, usize> = cases(FIXTURE).iter().fold(HashMap::new(), |mut m, c| {
        *m.entry(c.words[0]).or_default() += 1;
        m
    });
    assert_eq!(kinds.get("q8b32"), Some(&1));
    assert_eq!(kinds.get("silu"), Some(&1));
    assert_eq!(kinds.get("product"), Some(&5));
    assert_eq!(kinds.get("expert"), Some(&1));
    assert_eq!(kinds.get("generated"), Some(&1));
    // v2: products only, at every piece depth from four, K = 2560 given literally.
    let v2 = cases(FIXTURE_V2);
    assert!(v2.iter().all(|c| c.words[0] == "product"));
    let columns: Vec<usize> = v2.iter().map(|c| c.number("columns")).collect();
    assert_eq!(columns, [160, 224, 320, 640, 2560, 320]);
}

#[test]
fn the_v2_products_are_finite_and_name_the_signed_zero_and_the_nan() {
    for case in cases(FIXTURE_V2) {
        let outs: Vec<Vec<u32>> = case.all("out").iter().map(|o| bits(&f32s(o))).collect();
        if case.words[1] == "signed-zero-and-nan" {
            // Activation 0: rows 0-7 +0.0 (never -0.0), rows 8-15 finite and negative or zero.
            assert!(outs[0][..8].iter().all(|b| *b == 0), "{:08x?}", outs[0]);
            assert!(outs[0][8..].iter().all(|b| f32::from_bits(*b).is_finite()));
            // Activation 1: rows 0-7 +0.0, rows 8-15 the canonical NaN.
            assert!(outs[1][..8].iter().all(|b| *b == 0), "{:08x?}", outs[1]);
            assert!(
                outs[1][8..].iter().all(|b| *b == 0x7fc0_0000),
                "{:08x?}",
                outs[1]
            );
        } else {
            for o in outs.iter().flatten() {
                assert!(
                    f32::from_bits(*o).is_finite() && *o != 0,
                    "{}: {o:08x}",
                    case.words[1]
                );
            }
        }
    }
}

#[test]
fn every_kernel_answers_the_golden_bytes() {
    let isa = Isa::detect();
    for case in FIXTURES.into_iter().flat_map(|(_, f)| cases(f)) {
        match case.words[0] {
            "q8b32" => {
                let values = f32s(case.first("in"));
                let want_q = int8s(case.first("q"));
                let want_d = bits(&f32s(case.first("d")));
                let mut q = vec![0_i8; values.len()];
                let mut d = vec![0.0_f32; values.len() / 32];
                quantize_row(&values, &mut q, &mut d).unwrap();
                assert_eq!(q, want_q, "q8b32 codes");
                assert_eq!(bits(&d), want_d, "q8b32 scales");
                let (rq, rd) = reference::q8b32(&values);
                assert_eq!(
                    (rq, bits(&rd)),
                    (want_q, want_d),
                    "q8b32 against the reference"
                );
            }
            "silu" => {
                let g = f32s(case.first("g"));
                let want = bits(&f32s(case.first("silu")));
                let ones = vec![1.0; g.len()];
                for level in [
                    SimdLevel::Scalar,
                    SimdLevel::Avx2,
                    SimdLevel::Avx512,
                    SimdLevel::Neon,
                ] {
                    let Some(isa) = isa.restricted_to(level) else {
                        continue;
                    };
                    let mut out = vec![0.0; g.len()];
                    gated_silu(isa, &g, &ones, &mut out).unwrap();
                    assert_eq!(bits(&out), want, "silu on {level:?}");
                }
                let r: Vec<f32> = g.iter().map(|x| reference::silu(*x)).collect();
                assert_eq!(bits(&r), want, "silu against the reference");
            }
            "product" => {
                let (rows, columns) = (case.number("rows"), case.number("columns"));
                let codes = nibbles(case.first("codes"));
                let e8m0 = bytes(case.first("e8m0"));
                let mut packed = vec![0_u8; plane_bytes(rows, columns).unwrap()];
                pack_plane(&codes, &e8m0, rows, columns, &mut packed).unwrap();
                let plane = Mxfp4Plane::new(&packed, rows, columns).unwrap();
                let (qs, ds, outs) = (case.all("q"), case.all("d"), case.all("out"));
                let n = qs.len();
                let mut acts = QuantizedRows::new(n, columns).unwrap();
                let mut want = Vec::new();
                for r in 0..n {
                    let (q, d) = (int8s(qs[r]), f32s(ds[r]));
                    acts.set_codes(r, &q, &d).unwrap();
                    let o = f32s(outs[r]);
                    assert_eq!(
                        bits(&reference::product(&codes, &e8m0, rows, &q, &d)),
                        bits(&o),
                        "product {} row {r} against the reference",
                        case.words[1]
                    );
                    want.extend(o);
                }
                for path in paths(isa) {
                    let mut out = vec![0.0; n * rows];
                    product_on(
                        isa,
                        path,
                        &plane,
                        &acts.rows(0..n).unwrap(),
                        0..plane.groups(),
                        &mut out,
                    )
                    .unwrap();
                    assert_eq!(
                        bits(&out),
                        bits(&want),
                        "product {} on {}",
                        case.words[1],
                        path.name()
                    );
                }
            }
            "expert" => {
                let shape = ExpertShape {
                    hidden: case.number("hidden"),
                    intermediate: case.number("intermediate"),
                };
                let gu = (
                    nibbles(case.first("gate_up_codes")),
                    bytes(case.first("gate_up_e8m0")),
                );
                let dn = (
                    nibbles(case.first("down_codes")),
                    bytes(case.first("down_e8m0")),
                );
                let x: Vec<(Vec<i8>, Vec<f32>)> = case
                    .all("q")
                    .iter()
                    .zip(case.all("d"))
                    .map(|(q, d)| (int8s(q), f32s(d)))
                    .collect();
                let want: Vec<f32> = case.all("y").iter().flat_map(|y| f32s(y)).collect();
                let got: Vec<f32> = x
                    .iter()
                    .flat_map(|(q, d)| {
                        reference::expert((&gu.0, &gu.1), (&dn.0, &dn.1), shape.intermediate, q, d)
                    })
                    .collect();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "expert {} against the reference",
                    case.words[1]
                );
                check_expert_kernels(isa, shape, &gu, &dn, &x, &want, case.words[1]);
            }
            "generated" => {
                let (h, i, n) = (
                    case.number("hidden"),
                    case.number("intermediate"),
                    case.number("rows"),
                );
                let seed_word =
                    case.words[case.words.iter().position(|w| *w == "seed").unwrap() + 1];
                let seed = u64::from_str_radix(seed_word.trim_start_matches("0x"), 16).unwrap();
                let g = goldens::generated_inputs(h, i, n, seed);
                let shape = ExpertShape {
                    hidden: h,
                    intermediate: i,
                };
                let gu = (g.gate_up_codes.clone(), g.gate_up_e8m0.clone());
                let dn = (g.down_codes.clone(), g.down_e8m0.clone());
                let reference_y: Vec<f32> = g
                    .x
                    .iter()
                    .flat_map(|(q, d)| reference::expert((&gu.0, &gu.1), (&dn.0, &dn.1), i, q, d))
                    .collect();
                let want_fnv = u64::from_str_radix(case.first("fnv64"), 16).unwrap();
                assert_eq!(
                    goldens::fnv64(&reference_y),
                    want_fnv,
                    "generated expert: the reference"
                );
                assert_eq!(bits(&reference_y[..8]), bits(&f32s(case.first("y0"))));
                check_expert_kernels(isa, shape, &gu, &dn, &g.x, &reference_y, case.words[1]);
            }
            other => panic!("an unknown section {other}"),
        }
    }
}

fn check_expert_kernels(
    isa: Isa,
    shape: ExpertShape,
    gu: &(Vec<u8>, Vec<u8>),
    dn: &(Vec<u8>, Vec<u8>),
    x: &[(Vec<i8>, Vec<f32>)],
    want: &[f32],
    name: &str,
) {
    let (h, i) = (shape.hidden, shape.intermediate);
    let mut unit = vec![0_u8; tenta_w4a8::unit_bytes(h, i).unwrap()];
    let gu_bytes = plane_bytes(2 * i, h).unwrap();
    let dn_bytes = plane_bytes(h, i).unwrap();
    pack_plane(&gu.0, &gu.1, 2 * i, h, &mut unit[..gu_bytes]).unwrap();
    pack_plane(&dn.0, &dn.1, h, i, &mut unit[gu_bytes..gu_bytes + dn_bytes]).unwrap();
    let expert = Expert::from_unit(&unit, shape).unwrap();
    let mut acts = QuantizedRows::new(x.len(), h).unwrap();
    for (r, (q, d)) in x.iter().enumerate() {
        acts.set_codes(r, q, d).unwrap();
    }
    let mut scratch = ExpertScratch::new(shape, x.len()).unwrap();
    for path in paths(isa) {
        let mut y = vec![0.0; x.len() * h];
        expert_on(
            isa,
            path,
            &expert,
            &acts.rows(0..x.len()).unwrap(),
            &mut scratch,
            &mut y,
        )
        .unwrap();
        assert_eq!(bits(&y), bits(want), "expert {name} on {}", path.name());
    }
}
