// =============================================================================
// File: image_worst_case.rs
// Description: `image-decode` v1 worst-case files at the admission limits (TF-P02-080 S4d part 2c round 5): a JPEG and PNG generator for legitimate-but-adversarial files (256-scan progressive, restart floods, data-less scans of short and long Huffman codes, pathological zlib, Adam7, palette, APNG), a fast control that every generated shape decodes or is refused by its expected rule, and an ignored release-mode timing run of header, decode and preprocessing.
// Example: cargo test --release -p tenta-tensor-processors --test image_worst_case -- --ignored --nocapture
// =============================================================================

//! **Why.** The serving loop decodes an uploaded file on its one thread, so the admission limits
//! must bound the decode time, not only its memory. This file builds, from parameters alone, the
//! most expensive files the limits admit — every one a structurally legal JPEG or PNG — and times
//! `ImageHeader::read`, `decode_rgb` and `YUNET.prepare` on each.
//!
//! **The JPEG generator** writes entropy-coded data directly from chosen quantised coefficients
//! (there is no DCT: the decoder's work does not depend on whether the coefficients came from a
//! photograph), with one all-ones quantisation table and two small canonical Huffman tables.
//! Progressive scans use the T.81 G.1.2 rules: a DC first scan, single-coefficient AC first scans
//! (dense: every block holds one nonzero coefficient; sparse: one end-of-band run), and AC
//! refinement scans of bands whose history is dense (an EOB then one correction bit a block) or
//! empty (end-of-band runs). Restart markers follow every `interval` MCUs when asked.
//!
//! **The PNG generator** writes zlib streams with a run-length deflate (fixed Huffman codes, a
//! literal, then distance-1 matches of up to 258 bytes), stored blocks, empty stored blocks, and
//! splits the stream into IDAT chunks of any size, with optional empty IDAT chunks and APNG
//! frames.

use std::time::{Duration, Instant};
use tenta_tensor_processors::{
    Frame, FrameFormat, IMAGE_LIMITS, ImageHeader, ImageRefusal, MAX_JPEG_HUFFMAN_TABLES,
    MAX_JPEG_SCAN_WORK, MAX_JPEG_SCANS, YUNET, decode_rgb,
};

// ---- a small deterministic generator --------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

// ---- JPEG ------------------------------------------------------------------------------------

/// MSB-first entropy-coded bits with `0xFF 0x00` stuffing.
struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            n: 0,
        }
    }

    fn put(&mut self, value: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | u64::from(value & ((1_u32 << len) - 1));
        self.n += len;
        while self.n >= 8 {
            self.n -= 8;
            let byte = (self.acc >> self.n) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// Pads the last byte with one bits.
    fn flush(&mut self) {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put((1 << pad) - 1, pad);
        }
    }

    fn marker(&mut self, marker: u8) {
        self.flush();
        self.out.extend_from_slice(&[0xFF, marker]);
    }
}

/// A canonical Huffman table: the DHT body and each symbol's code.
struct Huffman {
    bits: [u8; 16],
    values: Vec<u8>,
    codes: [(u32, u32); 256],
}

impl Huffman {
    /// From (symbol, code length) pairs.
    fn new(lengths: &[(u8, u8)]) -> Self {
        let mut bits = [0_u8; 16];
        let mut values = Vec::new();
        let mut codes = [(0_u32, 0_u32); 256];
        let mut code = 0_u32;
        for length in 1..=16_u8 {
            for &(symbol, l) in lengths {
                if l == length {
                    codes[usize::from(symbol)] = (code, u32::from(length));
                    bits[usize::from(length) - 1] += 1;
                    values.push(symbol);
                    code += 1;
                }
            }
            code <<= 1;
        }
        Self {
            bits,
            values,
            codes,
        }
    }

    fn put(&self, bits: &mut Bits, symbol: u8) {
        let (code, len) = self.codes[usize::from(symbol)];
        assert!(len > 0, "symbol {symbol:#04x} has no code");
        bits.put(code, len);
    }
}

/// The DC table: sizes 0 and 1 in two bits, 2 to 11 in five.
fn dc_table() -> Huffman {
    let mut lengths = vec![(0, 2), (1, 2)];
    lengths.extend((2..=11).map(|s| (s, 5)));
    Huffman::new(&lengths)
}

/// The AC table: (0, 1) in one bit, EOB in two; (0, 2), (0, 3) and every EOBn run symbol in
/// seven.
fn ac_table() -> Huffman {
    let mut lengths = vec![(0x01, 1), (0x00, 2), (0x02, 7), (0x03, 7)];
    lengths.extend((1..=14_u8).map(|r| (r << 4, 7)));
    Huffman::new(&lengths)
}

fn magnitude(value: i32) -> (u32, u32) {
    let size = 32 - value.unsigned_abs().leading_zeros();
    let extra = if value < 0 {
        (value + (1 << size) - 1) as u32
    } else {
        value as u32
    };
    (size, extra)
}

/// One scan of a progressive file (T.81 G.1.2).
#[derive(Clone, Copy, Debug)]
enum Scan {
    /// The DC first scan of every component, interleaved.
    DcFirst,
    /// An AC first scan of the band `ss..=se` of one component at `al`: dense (every coefficient
    /// of the band nonzero in every block) or sparse (end-of-band runs only).
    AcFirst {
        component: u8,
        ss: u8,
        se: u8,
        al: u8,
        dense: bool,
    },
    /// An AC refinement scan from `ah` to `ah - 1` of a band whose history is dense (an EOB then
    /// one correction bit per coefficient, every block) or empty (end-of-band runs).
    AcRefine {
        component: u8,
        ss: u8,
        se: u8,
        ah: u8,
        dense: bool,
    },
}

/// Table segments inserted to make the decoder build tables: `count` empty Huffman tables (17
/// bytes each, AC slot 3, which no scan uses) or 8-bit quantisation tables (65 bytes, slot 3),
/// packed into segments of at most 65,535 bytes, before scan `before_scan` (0: in the header,
/// before the frame header).
#[derive(Clone, Copy, Debug)]
struct Flood {
    huffman: bool,
    count: usize,
    before_scan: usize,
}

/// What to build.
#[derive(Clone, Debug)]
struct JpegSpec {
    width: u16,
    height: u16,
    components: u8,
    /// Luma sampling `(h, v)`; chroma is 1 × 1. Progressive files use 1 × 1.
    luma: (u8, u8),
    /// `None` for a baseline file.
    scans: Option<Vec<Scan>>,
    /// Restart interval in MCUs, 0 for none.
    restart: u16,
    /// The scan the restart interval is defined before (a DRI segment between scans); 0 puts it
    /// in the header.
    restart_from: usize,
    flood: Option<Flood>,
}

/// The progressive plan of `total` scans: one DC first scan, a dense or sparse first scan of each
/// single-coefficient (component, k) band in turn, and refinements of the first bands until
/// `total`.
fn progressive_plan(components: u8, total: usize, dense: bool) -> Vec<Scan> {
    let bands: Vec<(u8, u8)> = (1..=63_u8)
        .flat_map(|k| (0..components).map(move |c| (c, k)))
        .collect();
    let ac = total - 1;
    let firsts = ac.min(bands.len());
    let refined = (ac - firsts).min(firsts);
    let mut scans = vec![Scan::DcFirst];
    for (i, &(component, k)) in bands.iter().take(firsts).enumerate() {
        scans.push(Scan::AcFirst {
            component,
            ss: k,
            se: k,
            al: u8::from(i < refined),
            dense,
        });
    }
    for &(component, k) in bands.iter().take(refined) {
        scans.push(Scan::AcRefine {
            component,
            ss: k,
            se: k,
            ah: 1,
            dense,
        });
    }
    scans
}

/// The successive-approximation plan: one DC first scan, then each component's whole band 1..=63
/// dense at `al = refinements`, then `refinements` whole-band refinements of each component — the
/// most coefficient updates per encoded bit (one correction bit each).
fn approximation_plan(components: u8, refinements: u8) -> Vec<Scan> {
    let mut scans = vec![Scan::DcFirst];
    for component in 0..components {
        scans.push(Scan::AcFirst {
            component,
            ss: 1,
            se: 63,
            al: refinements,
            dense: true,
        });
    }
    for ah in (1..=refinements).rev() {
        for component in 0..components {
            scans.push(Scan::AcRefine {
                component,
                ss: 1,
                se: 63,
                ah,
                dense: true,
            });
        }
    }
    scans
}

/// The mixed plan of 256 scans: luma's whole band dense at `al = refinements` and refined
/// `refinements` times, and both chroma planes' single-coefficient bands dense, the first ones
/// refined, until 256 scans — per-scan block overhead and refinement work in one file.
fn mixed_plan(refinements: u8) -> Vec<Scan> {
    let mut scans = vec![
        Scan::DcFirst,
        Scan::AcFirst {
            component: 0,
            ss: 1,
            se: 63,
            al: refinements,
            dense: true,
        },
    ];
    for ah in (1..=refinements).rev() {
        scans.push(Scan::AcRefine {
            component: 0,
            ss: 1,
            se: 63,
            ah,
            dense: true,
        });
    }
    let bands: Vec<(u8, u8)> = (1..=63_u8).flat_map(|k| [(1, k), (2, k)]).collect();
    let refined = MAX_JPEG_SCANS as usize - scans.len() - bands.len();
    for (i, &(component, k)) in bands.iter().enumerate() {
        scans.push(Scan::AcFirst {
            component,
            ss: k,
            se: k,
            al: u8::from(i < refined),
            dense: true,
        });
    }
    for &(component, k) in bands.iter().take(refined) {
        scans.push(Scan::AcRefine {
            component,
            ss: k,
            se: k,
            ah: 1,
            dense: true,
        });
    }
    scans
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// The flood's segments.
fn flood_segments(out: &mut Vec<u8>, flood: Flood) {
    let (marker, table): (u8, Vec<u8>) = if flood.huffman {
        (0xC4, [&[0x13_u8][..], &[0; 16]].concat())
    } else {
        (0xDB, [&[0x03_u8][..], &[1; 64]].concat())
    };
    let per_segment = 65_533 / table.len();
    let mut left = flood.count;
    while left > 0 {
        let n = left.min(per_segment);
        segment(out, marker, &table.repeat(n));
        left -= n;
    }
}

/// Writes the entropy-coded data of `units` coding units, each `unit(bits, i)`, with a restart
/// marker after every `restart` units but the last; `run_end` closes a pending end-of-band run
/// before each restart and at the end.
fn coded(
    units: usize,
    restart: usize,
    mut unit: impl FnMut(&mut Bits, usize),
    mut run_end: impl FnMut(&mut Bits),
) -> Vec<u8> {
    let mut bits = Bits::new();
    let mut marker = 0_u8;
    for i in 0..units {
        if restart > 0 && i > 0 && i % restart == 0 {
            run_end(&mut bits);
            bits.marker(0xD0 + (marker & 7));
            marker = marker.wrapping_add(1);
        }
        unit(&mut bits, i);
    }
    run_end(&mut bits);
    bits.flush();
    bits.out
}

/// An end-of-band run of `run` blocks (1 to 32,767).
fn eob_run(ac: &Huffman, bits: &mut Bits, run: u32) {
    let r = 31 - run.leading_zeros();
    ac.put(bits, (r as u8) << 4);
    bits.put(run - (1 << r), r);
}

/// The coded data of one AC scan over `blocks` blocks: per block `dense(bits)`, or end-of-band
/// runs.
fn ac_scan(
    ac: &Huffman,
    blocks: usize,
    restart: usize,
    dense: bool,
    mut block: impl FnMut(&mut Bits),
) -> Vec<u8> {
    let run = std::cell::Cell::new(0_u32);
    coded(
        blocks,
        restart,
        |bits, _| {
            if dense {
                block(bits);
            } else {
                run.set(run.get() + 1);
                if run.get() == 32_767 {
                    eob_run(ac, bits, run.replace(0));
                }
            }
        },
        |bits| {
            if run.get() > 0 {
                eob_run(ac, bits, run.replace(0));
            }
        },
    )
}

fn jpeg(spec: &JpegSpec, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let (dc, ac) = (dc_table(), ac_table());
    let n = spec.components;
    let mut out = vec![0xFF, 0xD8];
    let mut dqt = vec![0_u8];
    dqt.extend_from_slice(&[1; 64]);
    segment(&mut out, 0xDB, &dqt);
    let mut dht = Vec::new();
    for (class, table) in [(0x00_u8, &dc), (0x10, &ac)] {
        dht.push(class);
        dht.extend_from_slice(&table.bits);
        dht.extend_from_slice(&table.values);
    }
    segment(&mut out, 0xC4, &dht);
    if let Some(flood) = spec.flood.filter(|f| f.before_scan == 0) {
        flood_segments(&mut out, flood);
    }
    let (h, v) = spec.luma;
    let mut sof = vec![8];
    sof.extend_from_slice(&spec.height.to_be_bytes());
    sof.extend_from_slice(&spec.width.to_be_bytes());
    sof.push(n);
    for c in 0..n {
        let sampling = if c == 0 { (h << 4) | v } else { 0x11 };
        sof.extend_from_slice(&[c + 1, sampling, 0]);
    }
    segment(
        &mut out,
        if spec.scans.is_some() { 0xC2 } else { 0xC0 },
        &sof,
    );
    if spec.restart > 0 && spec.restart_from == 0 {
        segment(&mut out, 0xDD, &spec.restart.to_be_bytes());
    }
    let mut restart = if spec.restart_from == 0 {
        usize::from(spec.restart)
    } else {
        0
    };
    let sos = |out: &mut Vec<u8>, components: &[u8], ss: u8, se: u8, ah: u8, al: u8| {
        let mut body = vec![components.len() as u8];
        for &c in components {
            body.extend_from_slice(&[c + 1, 0x00]);
        }
        body.extend_from_slice(&[ss, se, (ah << 4) | al]);
        segment(out, 0xDA, &body);
    };
    let (w, ht) = (usize::from(spec.width), usize::from(spec.height));
    let all: Vec<u8> = (0..n).collect();
    match &spec.scans {
        None => {
            // Baseline: interleaved MCUs, every block's DC difference and all 63 AC coefficients
            // nonzero, so the decoder decodes 64 symbols a block.
            let (mcu_w, mcu_h) = (8 * usize::from(h), 8 * usize::from(v));
            let mcus = w.div_ceil(mcu_w) * ht.div_ceil(mcu_h);
            let blocks_per_mcu = usize::from(h * v) + usize::from(n - 1);
            sos(&mut out, &all, 0, 63, 0, 0);
            let data = coded(
                mcus,
                restart,
                |bits, _| {
                    for _ in 0..blocks_per_mcu {
                        let r = rng.next();
                        let (s, e) = magnitude((r % 7) as i32 - 3);
                        dc.put(bits, s as u8);
                        bits.put(e, s);
                        let mut r = rng.next();
                        for k in 0..63 {
                            if k % 21 == 0 {
                                r = rng.next();
                            }
                            // Mostly ±1, one in eight ±2..3: about 34 bytes a block, so 2²⁴
                            // pixels of 4:4:4 stay within 32 MiB.
                            let sign = (r & 1) as i32 * 2 - 1;
                            let size = 1 + i32::from((r >> 1) & 3 == 0) * (1 + (r >> 2 & 1) as i32);
                            r >>= 3;
                            let (s, e) = magnitude(sign * size);
                            ac.put(bits, s as u8);
                            bits.put(e, s);
                        }
                    }
                },
                |_| {},
            );
            out.extend(data);
        }
        Some(scans) => {
            let blocks = w.div_ceil(8) * ht.div_ceil(8);
            for (index, scan) in scans.iter().enumerate() {
                if let Some(flood) = spec.flood.filter(|f| f.before_scan == index && index > 0) {
                    flood_segments(&mut out, flood);
                }
                if spec.restart > 0 && index > 0 && index == spec.restart_from {
                    segment(&mut out, 0xDD, &spec.restart.to_be_bytes());
                    restart = usize::from(spec.restart);
                }
                let data = match *scan {
                    Scan::DcFirst => {
                        sos(&mut out, &all, 0, 0, 0, 0);
                        coded(
                            blocks,
                            restart,
                            |bits, _| {
                                for _ in 0..n {
                                    let (s, e) = magnitude((rng.next() % 3) as i32 - 1);
                                    dc.put(bits, s as u8);
                                    bits.put(e, s);
                                }
                            },
                            |_| {},
                        )
                    }
                    Scan::AcFirst {
                        component,
                        ss,
                        se,
                        al,
                        dense,
                    } => {
                        sos(&mut out, &[component], ss, se, 0, al);
                        ac_scan(&ac, blocks, restart, dense, |bits| {
                            // Every coefficient of the band: (0, 1) and its sign.
                            let mut r = rng.next();
                            for _ in ss..=se {
                                ac.put(bits, 0x01);
                                bits.put((r & 1) as u32, 1);
                                r >>= 1;
                            }
                        })
                    }
                    Scan::AcRefine {
                        component,
                        ss,
                        se,
                        ah,
                        dense,
                    } => {
                        sos(&mut out, &[component], ss, se, ah, ah - 1);
                        ac_scan(&ac, blocks, restart, dense, |bits| {
                            // Every coefficient is already nonzero: an EOB (a run of one) then
                            // one correction bit each.
                            ac.put(bits, 0x00);
                            let r = rng.next();
                            let mut width = u32::from(se - ss + 1);
                            let mut r = r >> 1;
                            while width > 0 {
                                let take = width.min(16);
                                bits.put((r & 0xFFFF) as u32, take);
                                r >>= 16;
                                width -= take;
                            }
                        })
                    }
                };
                out.extend(data);
            }
        }
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

// ---- PNG -------------------------------------------------------------------------------------

const CRC_TABLE: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 == 1 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(bytes: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for part in bytes {
        for byte in *part {
            crc = CRC_TABLE[((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
        }
    }
    !crc
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&[kind, data]).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1_u32, 0_u32);
    for chunk in data.chunks(5552) {
        for byte in chunk {
            a += u32::from(*byte);
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    (b << 16) | a
}

/// LSB-first deflate bits.
struct Deflate {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Deflate {
    fn put(&mut self, value: u32, len: u32) {
        self.acc |= u64::from(value) << self.n;
        self.n += len;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    /// A Huffman code, most significant bit first.
    fn code(&mut self, code: u32, len: u32) {
        let reversed = code.reverse_bits() >> (32 - len);
        self.put(reversed, len);
    }

    fn align(&mut self) {
        if self.n > 0 {
            self.put(0, 8 - self.n);
        }
    }

    fn literal(&mut self, value: u32) {
        match value {
            0..=143 => self.code(0x30 + value, 8),
            144..=255 => self.code(0x190 + value - 144, 9),
            256..=279 => self.code(value - 256, 7),
            _ => self.code(0xC0 + value - 280, 8),
        }
    }

    /// A match of `length` (3 to 258) at distance 1.
    fn run(&mut self, length: u32) {
        const BASE: [u32; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        let i = BASE.iter().rposition(|&b| b <= length).expect("a length");
        self.literal(257 + i as u32);
        self.put(length - BASE[i], EXTRA[i]);
        // Distance code 0 (distance 1), five bits, no extra.
        self.code(0, 5);
    }
}

/// How a zlib stream is coded.
#[derive(Clone, Copy, Debug)]
enum Zlib {
    /// Fixed Huffman: a literal, then distance-1 matches over each run of equal bytes.
    Rle,
    /// Stored blocks of up to 65,535 bytes, after `empty` zero-length stored blocks.
    Stored { empty: usize },
}

fn zlib(raw: &[u8], coding: Zlib) -> Vec<u8> {
    let mut d = Deflate {
        out: vec![0x78, 0x01],
        acc: 0,
        n: 0,
    };
    match coding {
        Zlib::Rle => {
            d.put(1, 1); // final
            d.put(1, 2); // fixed Huffman
            let mut i = 0;
            while i < raw.len() {
                let byte = raw[i];
                d.literal(u32::from(byte));
                i += 1;
                let mut run = raw[i..].iter().take_while(|&&b| b == byte).count();
                i += run;
                while run >= 3 {
                    let length = run.min(258);
                    let length = if run - length > 0 && run - length < 3 {
                        length - 3
                    } else {
                        length
                    };
                    d.run(length as u32);
                    run -= length;
                }
                for _ in 0..run {
                    d.literal(u32::from(byte));
                }
            }
            d.literal(256);
            d.align();
        }
        Zlib::Stored { empty } => {
            for _ in 0..empty {
                d.put(0, 1);
                d.put(0, 2);
                d.align();
                d.out.extend_from_slice(&[0, 0, 0xFF, 0xFF]);
            }
            let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
            for (i, block) in blocks.iter().enumerate() {
                d.put(u32::from(i + 1 == blocks.len()), 1);
                d.put(0, 2);
                d.align();
                let len = block.len() as u16;
                d.out.extend_from_slice(&len.to_le_bytes());
                d.out.extend_from_slice(&(!len).to_le_bytes());
                d.out.extend_from_slice(block);
            }
        }
    }
    let mut out = d.out;
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

/// What to build.
#[derive(Clone, Debug)]
struct PngSpec {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlaced: bool,
    /// The filter type on every row.
    filter: u8,
    coding: Zlib,
    /// IDAT data length, 0 for one chunk.
    idat_size: usize,
    /// Empty IDAT chunks before the data.
    empty_idats: usize,
    /// APNG: this many extra `fdAT` frames repeating the stream after the image.
    apng_frames: usize,
}

fn bits_per_pixel(depth: u8, colour: u8) -> usize {
    let samples = match colour {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    samples * usize::from(depth)
}

/// The filtered image bytes, zero samples: each row a filter byte then its bytes, Adam7 passes in
/// order when interlaced.
fn png_raw(spec: &PngSpec) -> Vec<u8> {
    let bpp = bits_per_pixel(spec.depth, spec.colour);
    let (w, h) = (spec.width as usize, spec.height as usize);
    let passes: Vec<(usize, usize)> = if spec.interlaced {
        [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
        .iter()
        .map(|&(x0, y0, dx, dy)| {
            (
                w.saturating_sub(x0).div_ceil(dx),
                h.saturating_sub(y0).div_ceil(dy),
            )
        })
        .collect()
    } else {
        vec![(w, h)]
    };
    let mut raw = Vec::new();
    for (pw, ph) in passes {
        if pw == 0 || ph == 0 {
            continue;
        }
        let row = (pw * bpp).div_ceil(8);
        for _ in 0..ph {
            raw.push(spec.filter);
            raw.resize(raw.len() + row, 0);
        }
    }
    raw
}

fn png(spec: &PngSpec) -> Vec<u8> {
    let stream = zlib(&png_raw(spec), spec.coding);
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = spec.width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&spec.height.to_be_bytes());
    ihdr.extend_from_slice(&[spec.depth, spec.colour, 0, 0, u8::from(spec.interlaced)]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    if spec.colour == 3 {
        let palette: Vec<u8> = (0..=255_u8).flat_map(|i| [i, 255 - i, i / 2]).collect();
        png_chunk(&mut out, b"PLTE", &palette);
    }
    let fctl = |sequence: u32| {
        let mut f = sequence.to_be_bytes().to_vec();
        f.extend_from_slice(&spec.width.to_be_bytes());
        f.extend_from_slice(&spec.height.to_be_bytes());
        f.extend_from_slice(&[0; 8]);
        f.extend_from_slice(&[0, 1, 0, 1, 0, 0]);
        f
    };
    if spec.apng_frames > 0 {
        let mut actl = (spec.apng_frames as u32 + 1).to_be_bytes().to_vec();
        actl.extend_from_slice(&0_u32.to_be_bytes());
        png_chunk(&mut out, b"acTL", &actl);
        png_chunk(&mut out, b"fcTL", &fctl(0));
    }
    for _ in 0..spec.empty_idats {
        png_chunk(&mut out, b"IDAT", &[]);
    }
    let size = if spec.idat_size == 0 {
        stream.len()
    } else {
        spec.idat_size
    };
    for piece in stream.chunks(size) {
        png_chunk(&mut out, b"IDAT", piece);
    }
    let mut sequence = 1_u32;
    for _ in 0..spec.apng_frames {
        png_chunk(&mut out, b"fcTL", &fctl(sequence));
        sequence += 1;
        let mut fdat = sequence.to_be_bytes().to_vec();
        sequence += 1;
        fdat.extend_from_slice(&stream);
        png_chunk(&mut out, b"fdAT", &fdat);
    }
    png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---- the cases -------------------------------------------------------------------------------

const LIMIT: usize = 32 << 20;

/// The largest dense progressive file of `components` 4,096 × 4,096 planes and `restart` that
/// stays within 32 MiB: as many scans as fit, at most 256.
fn progressive(width: u16, height: u16, components: u8, dense: bool, restart: u16) -> JpegSpec {
    let blocks = usize::from(width).div_ceil(8) * usize::from(height).div_ceil(8);
    // A dense scan costs 2 bits a block (a 1-bit code and the sign); a restart after every block
    // costs a padded byte and the marker.
    let per_scan = if restart == 1 {
        blocks * 3
    } else if dense {
        blocks / 4 + blocks / 4 / 64
    } else {
        64
    };
    let total = (LIMIT / per_scan.max(1)).clamp(2, MAX_JPEG_SCANS as usize);
    JpegSpec {
        width,
        height,
        components,
        luma: (1, 1),
        scans: Some(progressive_plan(components, total, dense)),
        restart,
        restart_from: 0,
        flood: None,
    }
}

/// The successive-approximation file of `components` planes: as many whole-band refinements (at
/// most 13, T.81's 8-bit bound) as fit in `budget` after the dense first scans.
fn approximation(side: u16, components: u8, budget: usize) -> JpegSpec {
    let blocks = usize::from(side).div_ceil(8).pow(2) * usize::from(components);
    // First: 63 coefficients of 2 bits; refinement: a 2-bit EOB and 63 correction bits.
    let first = blocks * 63 * 2 / 8 * 257 / 256;
    let refine = blocks * 65 / 8 * 257 / 256;
    let refinements = ((budget.saturating_sub(first + 4096)) / refine).min(13) as u8;
    JpegSpec {
        width: side,
        height: side,
        components,
        luma: (1, 1),
        scans: Some(approximation_plan(components, refinements.max(1))),
        restart: 0,
        restart_from: 0,
        flood: None,
    }
}

/// The mixed 4:4:4 file: as many luma refinements as fit in `budget` beside 256 scans.
fn mixed(side: u16, budget: usize) -> JpegSpec {
    let spec = |refinements: u8| JpegSpec {
        width: side,
        height: side,
        components: 3,
        luma: (1, 1),
        scans: Some(mixed_plan(refinements)),
        restart: 0,
        restart_from: 0,
        flood: None,
    };
    let refinements = (2..=13_u8)
        .rev()
        .find(|&f| jpeg(&spec(f), 0x5EED).len() <= budget)
        .unwrap_or(1);
    spec(refinements)
}

/// A small baseline image after `budget` bytes of table segments.
fn table_flood(huffman: bool, budget: usize) -> JpegSpec {
    let table = if huffman { 17 } else { 65 };
    JpegSpec {
        width: 64,
        height: 64,
        components: 3,
        luma: (1, 1),
        scans: None,
        restart: 0,
        restart_from: 0,
        flood: Some(Flood {
            huffman,
            count: (budget - 64 * 1024) / table * 65_533 / 65_537,
            before_scan: 0,
        }),
    }
}

/// **Scans of no data** (critic review of `f9e7a26e`, round 6). Once a scan's entropy-coded data
/// runs out, `zune-jpeg` 0.5.15 reads zero bits, which decode as each table's first (shortest)
/// code, so a scan of a few bytes still does the whole work its header declares, and the file's
/// bytes no longer bound the decode time. Every scan here is a progressive AC scan of one
/// component with eight zero bytes of data. The first-scan table (AC 3) maps the all-zero code to
/// `(0, 1)` — a nonzero coefficient, so every coefficient of the band is visited — with codes of
/// `code_bits` bits: 1 resolves through the decoder's lookahead table, 9 is the longest that
/// still does, 10 and 16 resolve bit by bit through its slow path. The first scans of luma's band
/// `1..=se` repeat (each at `Ah = 0`, `Al = 1`) until the work bound is spent. With
/// `restart_flood`, the remaining bytes become single-coefficient scans with a restart after every
/// block (table AC 2: the all-zero code is EOB), cycling through the components, and the
/// repeated first scans take the work that is left. Scans stop at [`MAX_JPEG_SCANS`].
fn data_less(
    side: u16,
    components: u8,
    code_bits: u8,
    restart_flood: bool,
    budget: usize,
) -> Vec<u8> {
    let blocks = u64::from(side.div_ceil(8)).pow(2);
    let mut out = vec![0xFF, 0xD8];
    let mut dqt = vec![0_u8];
    dqt.extend_from_slice(&[1; 64]);
    segment(&mut out, 0xDB, &dqt);
    // Two-symbol tables `(class/slot, first symbol, second symbol)` of a 1-bit and a 2-bit code,
    // then the first-scan table: two codes of `code_bits` bits.
    let mut dht = Vec::new();
    for (slot, a, b) in [
        (0x00_u8, 0x00_u8, 0x01_u8),
        (0x10, 0x01, 0x00),
        (0x12, 0x00, 0x01),
    ] {
        dht.push(slot);
        dht.extend_from_slice(&[1, 1]);
        dht.extend_from_slice(&[0; 14]);
        dht.extend_from_slice(&[a, b]);
    }
    let (long_slot, long_counts) = if code_bits == 1 {
        (0x13_u8, {
            let mut c = [0_u8; 16];
            c[0] = 1;
            c[1] = 1;
            c
        })
    } else {
        (0x13, {
            let mut c = [0_u8; 16];
            c[usize::from(code_bits) - 1] = 2;
            c
        })
    };
    dht.push(long_slot);
    dht.extend_from_slice(&long_counts);
    dht.extend_from_slice(&[0x01, 0x00]);
    segment(&mut out, 0xC4, &dht);
    let mut sof = vec![8];
    sof.extend_from_slice(&side.to_be_bytes());
    sof.extend_from_slice(&side.to_be_bytes());
    sof.push(components);
    for c in 0..components {
        sof.extend_from_slice(&[c + 1, 0x11, 0]);
    }
    segment(&mut out, 0xC2, &sof);
    let sos = |out: &mut Vec<u8>, component: u8, table: u8, se: u8, ah: u8, al: u8| {
        segment(out, 0xDA, &[1, component, table, 1, se, (ah << 4) | al]);
    };
    let scan_cap = MAX_JPEG_SCANS as usize;
    // A restart scan: a zero byte and a restart marker after every block but the last.
    let per_restart_scan = (blocks as usize - 1) * 3 + 15;
    let flood = if restart_flood {
        ((budget - 4096) / per_restart_scan).min(scan_cap / 2)
    } else {
        0
    };
    let mut left = MAX_JPEG_SCAN_WORK - flood as u64 * blocks * 3;
    let mut scans = 0;
    while left >= blocks * 3 && scans + flood < scan_cap {
        let se = ((left / blocks) - 2).min(63) as u8;
        sos(&mut out, 1, 0x03, se, 0, 1);
        out.extend_from_slice(&[0; 8]);
        left -= blocks * (2 + u64::from(se));
        scans += 1;
    }
    if flood > 0 {
        segment(&mut out, 0xDD, &1_u16.to_be_bytes());
    }
    for i in 0..flood {
        sos(
            &mut out,
            (i % usize::from(components)) as u8 + 1,
            0x02,
            1,
            0,
            0,
        );
        for r in 0..blocks - 1 {
            out.extend_from_slice(&[0x00, 0xFF, 0xD0 + (r % 8) as u8]);
        }
        out.push(0);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// A file to build.
enum Case {
    Jpeg(JpegSpec),
    Png(PngSpec),
    /// A file built by its own generator, and its scan count.
    Bytes(Vec<u8>),
}

impl Case {
    fn build(&self) -> Vec<u8> {
        match self {
            Self::Jpeg(spec) => jpeg(spec, 0x5EED),
            Self::Png(spec) => png(spec),
            Self::Bytes(bytes) => bytes.clone(),
        }
    }

    /// The scan count of a JPEG, `-` for a PNG.
    fn scans(&self) -> String {
        match self {
            Self::Jpeg(spec) => spec.scans.as_ref().map_or(1, Vec::len).to_string(),
            Self::Png(_) => "-".into(),
            Self::Bytes(bytes) => bytes
                .windows(2)
                .filter(|w| w == &[0xFF, 0xDA])
                .count()
                .to_string(),
        }
    }
}

/// What `ImageHeader::read` does with a case at 2²⁴ pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    Admitted,
    /// Refused `Unsupported` with this rule.
    Refused(&'static str),
}

const WORK: Expect = Expect::Refused("a JPEG whose scans exceed the decoding work bound");
const TABLES: Expect = Expect::Refused("a JPEG of more than 2,048 Huffman tables");
const LONG_CODES: Expect =
    Expect::Refused("a JPEG Huffman table whose shortest code is longer than 9 bits");

/// A spec's scan work in coefficient visits, computed here independently of the crate:
/// `Σ blocks · (2 + band)` per scan, `band` 64 for a baseline scan.
fn work(spec: &JpegSpec) -> u64 {
    let blocks = u64::from(spec.width.div_ceil(8)) * u64::from(spec.height.div_ceil(8));
    match &spec.scans {
        None => {
            let (h, v) = spec.luma;
            let mcus = u64::from(spec.width.div_ceil(8 * u16::from(h)))
                * u64::from(spec.height.div_ceil(8 * u16::from(v)));
            mcus * (u64::from(h * v) + u64::from(spec.components - 1)) * 66
        }
        Some(scans) => scans
            .iter()
            .map(|scan| match *scan {
                Scan::DcFirst => blocks * u64::from(spec.components) * 3,
                Scan::AcFirst { ss, se, .. } | Scan::AcRefine { ss, se, .. } => {
                    blocks * (2 + u64::from(se - ss) + 1)
                }
            })
            .sum(),
    }
}

/// `spec` cut to the longest prefix of its scans whose work is within [`MAX_JPEG_SCAN_WORK`] and
/// whose file is within `budget` bytes: the most a file of that plan can do and still be admitted.
fn at_the_bound(mut spec: JpegSpec, budget: usize) -> JpegSpec {
    let all = spec.scans.clone().expect("a progressive plan");
    let mut fits = |n: usize| {
        spec.scans = Some(all[..n].to_vec());
        work(&spec) <= MAX_JPEG_SCAN_WORK && jpeg(&spec, 0x5EED).len() <= budget
    };
    // The work and the length both grow with the prefix: bisect on the scan count.
    let (mut low, mut high) = (1, all.len());
    while low < high {
        let middle = (low + high).div_ceil(2);
        if fits(middle) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    spec.scans = Some(all[..low].to_vec());
    spec
}

/// Luma's whole band refined five times, then a restart after every block for the chroma planes'
/// single-coefficient scans: the bound's work spent where it is dearest per visit (refinement
/// bits) and the remaining bytes where they are dearest per byte (restarts).
fn refinements_then_restarts(side: u16) -> JpegSpec {
    let mut plan = mixed_plan(5);
    // Drop the chroma refinements: the chroma first scans then run at `al = 0`.
    plan.retain(|scan| {
        !matches!(
            scan,
            Scan::AcRefine {
                component: 1 | 2,
                ..
            }
        )
    });
    for scan in &mut plan {
        if let Scan::AcFirst {
            component: 1 | 2,
            al,
            ..
        } = scan
        {
            *al = 0;
        }
    }
    JpegSpec {
        width: side,
        height: side,
        components: 3,
        luma: (1, 1),
        scans: Some(plan),
        restart: 1,
        // DC, the luma first scan and its five refinements, then the restart interval.
        restart_from: 7,
        flood: None,
    }
}

/// The cases at `side` × `side` (4,096 is 2²⁴ pixels), each with what the admission does with it
/// at 4,096; the flood files fill a budget that scales with the side, 32 MiB at 4,096.
fn cases(side: u32) -> Vec<(String, Case, Expect)> {
    let s = side as u16;
    let budget = LIMIT / 4096 * side as usize;
    let base = PngSpec {
        width: side,
        height: side,
        depth: 8,
        colour: 6,
        interlaced: false,
        filter: 4,
        coding: Zlib::Rle,
        idat_size: 0,
        empty_idats: 0,
        apng_frames: 0,
    };
    let wide = (16_384 * side / 4096) as u16;
    let narrow = (1024 * side / 4096) as u16;
    let baseline = |luma: (u8, u8), restart: u16| {
        Case::Jpeg(JpegSpec {
            width: s,
            height: s,
            components: 3,
            luma,
            scans: None,
            restart,
            restart_from: 0,
            flood: None,
        })
    };
    let jpegs = vec![
        (
            "jpeg baseline 4:4:4, every coefficient nonzero",
            baseline((1, 1), 0),
            Expect::Admitted,
        ),
        (
            "jpeg baseline 4:2:0, every coefficient nonzero",
            baseline((2, 2), 0),
            Expect::Admitted,
        ),
        (
            "jpeg baseline 4:4:4, a restart after every MCU",
            baseline((1, 1), 1),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4, dense single-coefficient scans",
            Case::Jpeg(progressive(s, s, 3, true, 0)),
            WORK,
        ),
        (
            "jpeg progressive 4:4:4, dense single-coefficient scans to the work bound",
            Case::Jpeg(at_the_bound(progressive(s, s, 3, true, 0), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4 16384 x 1024, dense single-coefficient scans",
            Case::Jpeg(progressive(wide, narrow, 3, true, 0)),
            WORK,
        ),
        (
            "jpeg progressive 4:4:4 16384 x 1024, dense scans to the work bound",
            Case::Jpeg(at_the_bound(progressive(wide, narrow, 3, true, 0), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4, end-of-band scans",
            Case::Jpeg(progressive(s, s, 3, false, 0)),
            WORK,
        ),
        (
            "jpeg progressive 4:4:4, end-of-band scans to the work bound",
            Case::Jpeg(at_the_bound(progressive(s, s, 3, false, 0), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive grey, dense single-coefficient scans",
            Case::Jpeg(progressive(s, s, 1, true, 0)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4, dense, a restart after every block",
            Case::Jpeg(progressive(s, s, 3, true, 1)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive grey, whole-band successive approximation",
            Case::Jpeg(approximation(s, 1, budget)),
            WORK,
        ),
        (
            "jpeg progressive grey, whole-band successive approximation to the work bound",
            Case::Jpeg(at_the_bound(approximation(s, 1, budget), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4, whole-band successive approximation",
            Case::Jpeg(approximation(s, 3, budget)),
            WORK,
        ),
        (
            "jpeg progressive 4:4:4, whole-band successive approximation to the work bound",
            Case::Jpeg(at_the_bound(approximation(s, 3, budget), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4, 256 scans: luma whole-band refinements, chroma single bands",
            Case::Jpeg(mixed(s, budget)),
            WORK,
        ),
        (
            "jpeg progressive 4:4:4, luma refinements and chroma single bands to the work bound",
            Case::Jpeg(at_the_bound(mixed(s, budget), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4, luma refinements then a restart after every block, to the bounds",
            Case::Jpeg(at_the_bound(refinements_then_restarts(s), budget)),
            Expect::Admitted,
        ),
        (
            "jpeg 64 x 64 after empty Huffman tables to 32 MiB",
            Case::Jpeg(table_flood(true, budget)),
            TABLES,
        ),
        (
            "jpeg 64 x 64 after 2,046 empty Huffman tables (2,048 with its own)",
            Case::Jpeg({
                let mut spec = table_flood(true, budget);
                spec.flood = Some(Flood {
                    huffman: true,
                    count: MAX_JPEG_HUFFMAN_TABLES as usize - 2,
                    before_scan: 0,
                });
                spec
            }),
            Expect::Admitted,
        ),
        (
            "jpeg 64 x 64 after quantisation tables to 32 MiB",
            Case::Jpeg(table_flood(false, budget)),
            Expect::Admitted,
        ),
        (
            "jpeg progressive 4:4:4 dense, empty Huffman tables between scans to 32 MiB",
            Case::Jpeg({
                let mut spec = progressive(s, s, 3, true, 0);
                let image = jpeg(&spec, 0x5EED).len();
                spec.flood = Some(Flood {
                    huffman: true,
                    count: (budget - image - 4096) / 17 * 65_533 / 65_537,
                    before_scan: 128,
                });
                spec
            }),
            TABLES,
        ),
    ];
    let mut jpegs: Vec<(String, Case, Expect)> = jpegs
        .into_iter()
        .map(|(name, case, expect)| (name.to_owned(), case, expect))
        .collect();
    for code_bits in [1_u8, 9, 10, 16] {
        let expect = if code_bits <= 9 {
            Expect::Admitted
        } else {
            LONG_CODES
        };
        for (shape, components, restart_flood) in [
            ("4:4:4", 3_u8, false),
            ("grey", 1, false),
            ("4:4:4, then restart-flood scans to 32 MiB", 3, true),
        ] {
            jpegs.push((
                format!("jpeg progressive {shape}, data-less first scans of {code_bits}-bit codes to the work bound"),
                Case::Bytes(data_less(s, components, code_bits, restart_flood, budget)),
                expect,
            ));
        }
    }
    let pngs = vec![
        (
            "png rgba8 paeth, max-ratio deflate",
            Case::Png(base.clone()),
        ),
        (
            "png rgba16 paeth, max-ratio deflate",
            Case::Png(PngSpec {
                depth: 16,
                ..base.clone()
            }),
        ),
        (
            "png rgba16 Adam7 paeth, max-ratio deflate",
            Case::Png(PngSpec {
                depth: 16,
                interlaced: true,
                ..base.clone()
            }),
        ),
        (
            "png palette 8-bit paeth, max-ratio deflate",
            Case::Png(PngSpec {
                colour: 3,
                ..base.clone()
            }),
        ),
        (
            "png grey 1-bit Adam7, max-ratio deflate",
            Case::Png(PngSpec {
                depth: 1,
                colour: 0,
                interlaced: true,
                ..base.clone()
            }),
        ),
        (
            "png grey 8-bit paeth, stored blocks after empty stored blocks to 32 MiB",
            Case::Png(PngSpec {
                colour: 0,
                coding: Zlib::Stored {
                    empty: (budget
                        - (side as usize * (side as usize + 1)) * 65_540 / 65_535
                        - 4096)
                        / 5,
                },
                ..base.clone()
            }),
        ),
        (
            "png rgba8 paeth, max-ratio deflate in 1-byte IDATs and empty IDATs to 32 MiB",
            Case::Png(PngSpec {
                idat_size: 1,
                empty_idats: {
                    let stream = zlib(&png_raw(&base), Zlib::Rle).len();
                    (budget - 13 * stream - 4096) / 12
                },
                ..base.clone()
            }),
        ),
        (
            "png rgba8 APNG, frames repeating the image to 32 MiB",
            Case::Png(PngSpec {
                apng_frames: {
                    let stream = zlib(&png_raw(&base), Zlib::Rle).len();
                    // fcTL 38 B and the fdAT header 16 B a frame.
                    (budget - stream - 4096) / (stream + 54)
                },
                ..base.clone()
            }),
        ),
    ];
    jpegs
        .into_iter()
        .chain(
            pngs.into_iter()
                .map(|(name, case)| (name.to_owned(), case, Expect::Admitted)),
        )
        .collect()
}

/// This process's CPU time, every thread, user and system (Linux `/proc/self/stat`, in 10 ms
/// clock ticks; zero elsewhere).
fn process_cpu() -> Duration {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fields: Vec<&str> = stat
        .rsplit_once(')')
        .map_or("", |(_, rest)| rest)
        .split_ascii_whitespace()
        .collect();
    // After the command name: the state is field 0, utime 11 and stime 12.
    let ticks = |i: usize| {
        fields
            .get(i)
            .and_then(|f| f.parse::<u64>().ok())
            .unwrap_or(0)
    };
    Duration::from_millis((ticks(11) + ticks(12)) * 10)
}

/// The decode alone `runs` times: (the median wall time, the process's CPU time per decode — the
/// pool's participants included).
fn decode_cpu(name: &str, bytes: &[u8], runs: u32) -> (Duration, Duration) {
    let header = ImageHeader::read(bytes, &IMAGE_LIMITS).unwrap_or_else(|r| panic!("{name}: {r}"));
    let mut walls = Vec::new();
    let cpu = process_cpu();
    for _ in 0..runs {
        let started = Instant::now();
        drop(decode_rgb(bytes, &header).unwrap_or_else(|r| panic!("{name}: {r}")));
        walls.push(started.elapsed());
    }
    let cpu = process_cpu().saturating_sub(cpu) / runs;
    walls.sort_unstable();
    (walls[walls.len() / 2], cpu)
}

/// Header, decode and `YUNET.prepare` of one admitted file: the three times.
fn timed(name: &str, bytes: &[u8]) -> (Duration, Duration, Duration) {
    let started = Instant::now();
    let header = ImageHeader::read(bytes, &IMAGE_LIMITS).unwrap_or_else(|r| panic!("{name}: {r}"));
    let read = started.elapsed();
    let started = Instant::now();
    let image = decode_rgb(bytes, &header).unwrap_or_else(|r| panic!("{name}: {r}"));
    let decode = started.elapsed();
    let started = Instant::now();
    let frame =
        Frame::new(FrameFormat::Rgb8, image.width, image.height, &image.rgb).expect("a frame");
    let prepared = YUNET.prepare(&frame).expect("prepared");
    let prepare = started.elapsed();
    drop(prepared);
    (read, decode, prepare)
}

/// **Every generated shape is a legal file the decoders decode, or a refusal its case expects**,
/// at a small side so the control is fast in a debug build: an admitted file must decode, and a
/// refused one must be refused by the rule its 2²⁴-pixel case expects (the work bound scales with
/// the pixels, so most of those are admitted at this side, and decode). Keeps the generator honest
/// for the timing run.
///
/// **Mutation.** Break any generator rule (an AC refinement without its correction bit, a restart
/// marker out of sequence, a wrong Adam7 pass size, a wrong zlib checksum): the decode refuses and
/// the control fails.
#[test]
fn every_worst_case_shape_decodes_or_is_refused_as_expected() {
    for (name, case, expect) in cases(256) {
        let bytes = case.build();
        match ImageHeader::read(&bytes, &IMAGE_LIMITS) {
            Ok(_) => {
                let (read, decode, prepare) = timed(&name, &bytes);
                println!(
                    "{name} ({} scans): {} B, header {read:?}, decode {decode:?}, prepare {prepare:?}",
                    case.scans(),
                    bytes.len()
                );
            }
            Err(ImageRefusal::Unsupported(rule)) => {
                assert_eq!(Expect::Refused(rule), expect, "{name}");
                println!("{name}: refused, {rule}");
            }
            Err(refusal) => panic!("{name}: {refusal}"),
        }
    }
}

/// **Worst-case decode time at the admission limits** (release build; ignored by default because
/// building the files takes seconds). Every file is 2²⁴ pixels and at most 32 MiB. An admitted
/// file is timed through `ImageHeader::read`, `decode_rgb` and `YUNET.prepare` (the best of
/// three after a warm-up); a refused one must be refused by its expected rule, and its header read
/// is timed. The printed table is the evidence; the ADR amendment's target is about one second a
/// request. The decode is then run five more times for its median wall time and the process's
/// CPU time per decode (every participant of the shared pool's lease included; 10 ms ticks).
///
/// `TENTA_IMAGE_TIMING_FILES` (paths separated by `:`) adds files from disk — the round-5
/// evidence ran libjpeg-turbo's own baseline and progressive encodes of a 4,096 × 4,096 noise
/// image through it.
#[test]
#[ignore = "release-mode timing of 32 MiB files; run with --release -- --ignored --nocapture"]
fn worst_case_decode_time_at_the_admission_limits() {
    println!(
        "| file | scans | bytes | work | outcome | header | decode | prepare | total | ns/visit | decode median of 5 | decode CPU |"
    );
    println!("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let ms = |d: Duration| format!("{:.1} ms", d.as_secs_f64() * 1e3);
    let mut worst = Duration::ZERO;
    let mut worst_cpu = Duration::ZERO;
    let mut files: Vec<(String, String, Vec<u8>, Expect)> = cases(4096)
        .into_iter()
        .map(|(name, case, expect)| (name, case.scans(), case.build(), expect))
        .collect();
    for path in std::env::var("TENTA_IMAGE_TIMING_FILES")
        .unwrap_or_default()
        .split(':')
        .filter(|p| !p.is_empty())
    {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let name = std::path::Path::new(path)
            .file_name()
            .map_or_else(|| path.to_owned(), |n| n.to_string_lossy().into_owned());
        files.push((name, "?".into(), bytes, Expect::Admitted));
    }
    for (name, scans, bytes, expect) in files {
        assert!(bytes.len() <= LIMIT, "{name}: {} B", bytes.len());
        if let Expect::Refused(rule) = expect {
            let started = Instant::now();
            let refused = ImageHeader::read(&bytes, &IMAGE_LIMITS);
            let took = started.elapsed();
            assert_eq!(refused, Err(ImageRefusal::Unsupported(rule)), "{name}");
            println!(
                "| {name} | {scans} | {} | - | refused: {rule} | {} | - | - | {} | - | - | - |",
                bytes.len(),
                ms(took),
                ms(took)
            );
            continue;
        }
        let _ = timed(&name, &bytes);
        let best = (0..3)
            .map(|_| timed(&name, &bytes))
            .min_by_key(|(r, d, p)| *r + *d + *p)
            .expect("three runs");
        let total = best.0 + best.1 + best.2;
        worst = worst.max(total);
        // The declared scan work and the decode time per visit, for a JPEG.
        let work = ImageHeader::read(&bytes, &IMAGE_LIMITS)
            .expect("admitted")
            .scan_work();
        let (work, per_visit) = work.map_or_else(
            || ("-".to_owned(), "-".to_owned()),
            |w| {
                (
                    w.to_string(),
                    format!("{:.2}", best.1.as_secs_f64() * 1e9 / w as f64),
                )
            },
        );
        let (median, cpu) = decode_cpu(&name, &bytes, 5);
        worst_cpu = worst_cpu.max(cpu);
        println!(
            "| {name} | {scans} | {} | {work} | admitted | {} | {} | {} | {} | {per_visit} | {} | {} |",
            bytes.len(),
            ms(best.0),
            ms(best.1),
            ms(best.2),
            ms(total),
            ms(median),
            ms(cpu)
        );
    }
    println!("worst admitted total: {}", ms(worst));
    println!("worst admitted decode CPU: {}", ms(worst_cpu));
}
