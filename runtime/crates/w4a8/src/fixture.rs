// =============================================================================
// File: fixture.rs
// Description: The golden fixtures (`tests/fixtures/w4a8-goldens-v1.txt` and `-v2.txt`) as data a device kernel's test reads: the two texts, a parser of their sections into canonical inputs and outputs, and the generator of the `generated` section with its FNV-1a digest, as the fixture header states them.
// Example: for case in fixture::cases(fixture::V2) { if let Some(p) = case.product() { /* ... */ } }
// =============================================================================

//! **One reader for every device.** The CPU kernels' tests hold the crate to these files; the gfx1201
//! programs (TF-P02-138 F3a), and later the CUDA and Metal ones, are held to the same lines, so each
//! of them reads the files through this module instead of writing its own parser. Nothing here
//! computes the definition: a case carries its inputs and the outputs the file states.

use crate::definition;

/// The v1 fixture text.
pub const V1: &str = include_str!("../tests/fixtures/w4a8-goldens-v1.txt");
/// The v2 fixture text.
pub const V2: &str = include_str!("../tests/fixtures/w4a8-goldens-v2.txt");

/// One section of a fixture: its `case` words and its lines in order.
#[derive(Clone, Debug)]
pub struct Case<'a> {
    /// The words after `case`: the kind, the name, then `key value` pairs.
    pub words: Vec<&'a str>,
    /// The `(key, tokens)` lines of the section.
    pub lines: Vec<(&'a str, &'a str)>,
}

/// A `q8b32` section: the values, their codes and their scales.
#[derive(Clone, Debug)]
pub struct Quantized {
    /// The binary32 values, `32 · blocks`.
    pub values: Vec<f32>,
    /// Their Q8B32 codes.
    pub codes: Vec<i8>,
    /// Their scales, one a block.
    pub scales: Vec<f32>,
}

/// A `product` section: a canonical plane and its activations with their outputs.
#[derive(Clone, Debug)]
pub struct ProductCase {
    /// Rows of the plane.
    pub rows: usize,
    /// Columns of the plane.
    pub columns: usize,
    /// One E2M1 code a byte, row-major.
    pub codes: Vec<u8>,
    /// One E8M0 byte a block, row-major.
    pub e8m0: Vec<u8>,
    /// Each activation's codes and scales, and the `rows` outputs it answers.
    pub acts: Vec<(Vec<i8>, Vec<f32>, Vec<f32>)>,
}

/// An `expert` or `generated` section: the two canonical planes, each row's quantized input and the
/// outputs (for `generated`, computed by the definition and held to the file's digest).
#[derive(Clone, Debug)]
pub struct ExpertCase {
    /// `H`.
    pub hidden: usize,
    /// `I`.
    pub intermediate: usize,
    /// The gate-and-up plane's codes and E8M0 bytes (`2I × H`, the gate rows first).
    pub gate_up: (Vec<u8>, Vec<u8>),
    /// The down plane's (`H × I`).
    pub down: (Vec<u8>, Vec<u8>),
    /// Each row's `Q8B32(x)`.
    pub x: Vec<(Vec<i8>, Vec<f32>)>,
    /// Every row's `y`, row by row.
    pub y: Vec<f32>,
}

fn f32s(text: &str) -> Option<Vec<f32>> {
    text.split_whitespace()
        .map(|t| u32::from_str_radix(t, 16).ok().map(f32::from_bits))
        .collect()
}

fn nibbles(text: &str) -> Option<Vec<u8>> {
    text.chars()
        .map(|c| c.to_digit(16).and_then(|d| u8::try_from(d).ok()))
        .collect()
}

fn bytes(text: &str) -> Option<Vec<u8>> {
    text.as_bytes()
        .chunks(2)
        .map(|pair| {
            std::str::from_utf8(pair)
                .ok()
                .and_then(|p| u8::from_str_radix(p, 16).ok())
        })
        .collect()
}

fn int8s(text: &str) -> Option<Vec<i8>> {
    bytes(text).map(|b| b.into_iter().map(u8::cast_signed).collect())
}

impl<'a> Case<'a> {
    /// The section's kind (`q8b32`, `silu`, `product`, `expert`, `generated`).
    #[must_use]
    pub fn kind(&self) -> &'a str {
        self.words.first().copied().unwrap_or("")
    }

    /// The section's name.
    #[must_use]
    pub fn name(&self) -> &'a str {
        self.words.get(1).copied().unwrap_or("")
    }

    /// The number after `key` in the `case` words.
    #[must_use]
    pub fn number(&self, key: &str) -> Option<usize> {
        let at = self.words.iter().position(|w| *w == key)?;
        self.words.get(at + 1)?.parse().ok()
    }

    fn first(&self, key: &str) -> Option<&'a str> {
        self.lines.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    fn all(&self, key: &str) -> Vec<&'a str> {
        self.lines
            .iter()
            .filter(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .collect()
    }

    /// A `q8b32` section's data.
    #[must_use]
    pub fn quantized(&self) -> Option<Quantized> {
        (self.kind() == "q8b32").then_some(())?;
        Some(Quantized {
            values: f32s(self.first("in")?)?,
            codes: int8s(self.first("q")?)?,
            scales: f32s(self.first("d")?)?,
        })
    }

    /// A `silu` section's inputs and outputs.
    #[must_use]
    pub fn silu(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        (self.kind() == "silu").then_some(())?;
        Some((f32s(self.first("g")?)?, f32s(self.first("silu")?)?))
    }

    /// A `product` section's data.
    #[must_use]
    pub fn product(&self) -> Option<ProductCase> {
        (self.kind() == "product").then_some(())?;
        let acts = self
            .all("q")
            .iter()
            .zip(self.all("d"))
            .zip(self.all("out"))
            .map(|((q, d), o)| Some((int8s(q)?, f32s(d)?, f32s(o)?)))
            .collect::<Option<Vec<_>>>()?;
        Some(ProductCase {
            rows: self.number("rows")?,
            columns: self.number("columns")?,
            codes: nibbles(self.first("codes")?)?,
            e8m0: bytes(self.first("e8m0")?)?,
            acts,
        })
    }

    /// An `expert` section's data, or a `generated` one's drawn from its seed with the definition's
    /// outputs; `None` for a `generated` section whose outputs are not the file's digest and first
    /// values (a definition that moved).
    #[must_use]
    pub fn expert(&self) -> Option<ExpertCase> {
        let hidden = self.number("hidden")?;
        let intermediate = self.number("intermediate")?;
        match self.kind() {
            "expert" => {
                let x = self
                    .all("q")
                    .iter()
                    .zip(self.all("d"))
                    .map(|(q, d)| Some((int8s(q)?, f32s(d)?)))
                    .collect::<Option<Vec<_>>>()?;
                let mut y = Vec::new();
                for line in self.all("y") {
                    y.extend(f32s(line)?);
                }
                Some(ExpertCase {
                    hidden,
                    intermediate,
                    gate_up: (
                        nibbles(self.first("gate_up_codes")?)?,
                        bytes(self.first("gate_up_e8m0")?)?,
                    ),
                    down: (
                        nibbles(self.first("down_codes")?)?,
                        bytes(self.first("down_e8m0")?)?,
                    ),
                    x,
                    y,
                })
            }
            "generated" => {
                let rows = self.number("rows")?;
                let at = self.words.iter().position(|w| *w == "seed")?;
                let seed =
                    u64::from_str_radix(self.words.get(at + 1)?.trim_start_matches("0x"), 16)
                        .ok()?;
                let case = generated(hidden, intermediate, rows, seed)?;
                let digest = u64::from_str_radix(self.first("fnv64")?, 16).ok()?;
                let first = f32s(self.first("y0")?)?;
                let head: Vec<u32> = case
                    .y
                    .iter()
                    .take(first.len())
                    .map(|v| v.to_bits())
                    .collect();
                let want: Vec<u32> = first.iter().map(|v| v.to_bits()).collect();
                (fnv64(&case.y) == digest && head == want).then_some(case)
            }
            _ => None,
        }
    }
}

/// The sections of a fixture text.
#[must_use]
pub fn cases(fixture: &str) -> Vec<Case<'_>> {
    let mut out: Vec<Case<'_>> = Vec::new();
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
        } else if let Some(case) = out.last_mut() {
            case.lines.push((key, rest));
        }
    }
    out
}

/// SplitMix64, the generator the fixture header states.
#[derive(Clone, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    /// The next draw.
    pub fn next_word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// `((draw >> 40) - 2^23) / 2^23`, exact in binary32.
    pub fn unit_signed(&mut self) -> f32 {
        let k = (self.next_word() >> 40) as i64 - (1 << 23);
        k as f32 / 8_388_608.0
    }
}

/// FNV-1a 64 over the little-endian bytes of the values' bits, as the header states.
#[must_use]
pub fn fnv64(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// A whole expert from `seed` in the header's draw order, its rows' inputs quantized and its
/// outputs the definition's; `None` for a refused shape.
#[must_use]
pub fn generated(h: usize, i: usize, n: usize, seed: u64) -> Option<ExpertCase> {
    let mut s = SplitMix64(seed);
    let code = |s: &mut SplitMix64| (s.next_word() >> 60) as u8;
    let scale = |s: &mut SplitMix64| 121 + (s.next_word() >> 61) as u8;
    let gate_up_codes: Vec<u8> = (0..2 * i * h).map(|_| code(&mut s)).collect();
    let gate_up_e8m0: Vec<u8> = (0..2 * i * h / crate::BLOCK_LEN)
        .map(|_| scale(&mut s))
        .collect();
    let down_codes: Vec<u8> = (0..h * i).map(|_| code(&mut s)).collect();
    let down_e8m0: Vec<u8> = (0..h * i / crate::BLOCK_LEN)
        .map(|_| scale(&mut s))
        .collect();
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n * h);
    for _ in 0..n {
        let values: Vec<f32> = (0..h).map(|_| s.unit_signed()).collect();
        let (q, d) = definition::q8b32_vec(&values).ok()?;
        y.extend(
            definition::expert(
                (&gate_up_codes, &gate_up_e8m0),
                (&down_codes, &down_e8m0),
                i,
                &q,
                &d,
            )
            .ok()?,
        );
        x.push((q, d));
    }
    Some(ExpertCase {
        hidden: h,
        intermediate: i,
        gate_up: (gate_up_codes, gate_up_e8m0),
        down: (down_codes, down_e8m0),
        x,
        y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_section_of_both_fixtures_reads() {
        let (mut q, mut s, mut p, mut e) = (0, 0, 0, 0);
        for case in cases(V1).into_iter().chain(cases(V2)) {
            match case.kind() {
                "q8b32" => q += usize::from(case.quantized().is_some()),
                "silu" => s += usize::from(case.silu().is_some()),
                "product" => p += usize::from(case.product().is_some()),
                _ => e += usize::from(case.expert().is_some()),
            }
        }
        assert_eq!((q, s, p, e), (1, 1, 11, 2));
    }
}
