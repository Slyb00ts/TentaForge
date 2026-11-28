// =============================================================================
// File: s6_sigmoid_exp.rs
// Description: TF-P02-080 decision S6-14: the reference Sigmoid-6 computes its `exp` with
//              `tenta-exp` v1. The gate test checks it against `tenta-exp`'s own goldens (the S4
//              oracle's exact special values and sweep digest), so the check is the same on every
//              host. The ignored exhaustive sweep compares all 2³² binary32 inputs with this host's
//              platform `exp` (the former class `libm-exp`), an observation of this host only.
// Example: cargo test -p tenta-reference --test s6_sigmoid_exp
// =============================================================================

//! The goldens are `tenta-tensor-processors`' byte copy of `s4_oracle.py`'s `s4-goldens.txt`
//! (`crates/tensor-processors/tests/fixtures/s4/`), checked here against that directory's
//! `MANIFEST.sha256` before any line is used. No test reads `evidence/`.

use sha2::{Digest, Sha256};
use tenta_reference::onnx::sigmoid_f32;

/// The former realization (`sigmoid-6-s3-v1`, class `libm-exp`): the platform's `exp`.
fn platform(value: f32) -> f32 {
    if value.is_nan() {
        value
    } else {
        (1.0_f64 / (1.0_f64 + (-f64::from(value)).exp())) as f32
    }
}

/// Every binary32 input, in 64 threads' worth of slices; NaN positions must coincide and every
/// other output must be bit-identical.
#[test]
#[ignore = "exhaustive over 2^32 inputs; run with --release -- --ignored"]
fn s6_14_tenta_exp_sigmoid_equals_the_platform_exp_on_every_binary32() {
    const SLICES: u64 = 64;
    const PER: u64 = (1_u64 << 32) / SLICES;
    let threads = std::thread::available_parallelism().map_or(8, usize::from);
    let next = std::sync::atomic::AtomicU64::new(0);
    let differing = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut chunk = Vec::with_capacity(1 << 16);
                loop {
                    let slice = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if slice >= SLICES {
                        break;
                    }
                    let mut bits = slice * PER;
                    while bits < (slice + 1) * PER {
                        chunk.clear();
                        let end = (bits + (1 << 16)).min((slice + 1) * PER);
                        chunk.extend((bits..end).map(|b| f32::from_bits(b as u32)));
                        let got = sigmoid_f32(&chunk);
                        for (x, y) in chunk.iter().zip(&got) {
                            let want = platform(*x);
                            let same =
                                (y.is_nan() && want.is_nan()) || y.to_bits() == want.to_bits();
                            if !same {
                                differing.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        bits = end;
                    }
                }
            });
        }
    });
    let differing = differing.into_inner();
    println!("s6-14 sweep inputs=4294967296 differing={differing}");
    assert_eq!(differing, 0);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `tenta-exp`'s goldens, after their manifest line is checked.
fn tenta_exp_goldens() -> String {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tensor-processors/tests/fixtures/s4");
    let bytes = std::fs::read(dir.join("s4-goldens.txt")).expect("s4-goldens.txt");
    let manifest = std::fs::read_to_string(dir.join("MANIFEST.sha256")).expect("manifest");
    let pinned = manifest
        .lines()
        .find_map(|line| line.strip_suffix("  s4-goldens.txt"))
        .expect("the manifest names s4-goldens.txt");
    assert_eq!(hex(&Sha256::digest(&bytes)), pinned);
    String::from_utf8(bytes).expect("utf-8")
}

/// The Sigmoid a golden `exp(−x)` gives: one IEEE binary64 sum and quotient, one rounding.
fn sigmoid_of_exp(exp_of_minus_x: f64) -> f32 {
    (1.0_f64 / (1.0_f64 + exp_of_minus_x)) as f32
}

fn same(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// **S6-14 on every host, in the gate.** Each golden `exp` special value whose input is the
/// negation of a binary32 `x` fixes `sigmoid(x)` through one binary64 sum and quotient; the
/// reference must give exactly that (21 of the 28 lines; NaN in, NaN out). The golden sweep digest
/// pins `tenta-exp` on the 4,000 sweep inputs, and on the 2,000 binary32 ones the reference's
/// `sigmoid(−v)` must equal the Sigmoid of that pinned `exp(v)`. Nothing here calls the platform's
/// `exp`, so a host whose libm differs computes and checks the same bits.
#[test]
fn s6_14_the_reference_sigmoid_follows_tenta_exps_goldens() {
    let text = tenta_exp_goldens();
    let mut used = 0;
    for line in text.lines().filter(|l| l.starts_with("exp ")) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let input = f64::from_bits(u64::from_str_radix(words[1], 16).expect("hex"));
        let output = f64::from_bits(u64::from_str_radix(words[2], 16).expect("hex"));
        let x = -input;
        #[allow(clippy::cast_possible_truncation)]
        let narrow = x as f32;
        if !(x.is_nan() || f64::from(narrow) == x) {
            continue;
        }
        let got = sigmoid_f32(&[narrow])[0];
        let want = if x.is_nan() {
            f32::NAN
        } else {
            sigmoid_of_exp(output)
        };
        assert!(
            same(got, want),
            "{line}: sigmoid({narrow:e}) = {got:e}, golden {want:e}"
        );
        used += 1;
    }
    assert_eq!(used, 21);
    // The sweep: the oracle's own inputs, the golden digest of `tenta-exp` over them.
    let mut sweep: Vec<f64> = (0..2000)
        .map(|i| -40.0 + 80.0 * f64::from(i) / 1999.0)
        .collect();
    let narrow: Vec<f32> = (0..2000)
        .map(|i| f32::from_bits(0x3F00_0000 + 997 * i))
        .collect();
    sweep.extend(narrow.iter().map(|v| f64::from(*v)));
    let exps: Vec<f64> = sweep
        .iter()
        .map(|x| tenta_numerics::tenta_exp(*x))
        .collect();
    let bytes: Vec<u8> = exps.iter().flat_map(|e| e.to_le_bytes()).collect();
    let line = text
        .lines()
        .find(|l| l.starts_with("exp-sweep "))
        .expect("sweep line");
    assert_eq!(
        line,
        format!(
            "exp-sweep count=4000 sha256={}",
            hex(&Sha256::digest(&bytes))
        )
    );
    let minus: Vec<f32> = narrow.iter().map(|v| -v).collect();
    for ((v, got), exp) in narrow.iter().zip(sigmoid_f32(&minus)).zip(&exps[2000..]) {
        assert!(same(got, sigmoid_of_exp(*exp)), "sigmoid(-{v:e})");
    }
}
