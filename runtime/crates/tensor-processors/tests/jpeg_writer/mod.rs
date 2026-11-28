// =============================================================================
// File: jpeg_writer/mod.rs
// Description: A test-only JPEG writer (T.81 Annexes A, B, F, G, K): synthetic quantised coefficients written as baseline, extended or progressive files with any sampling factors, scan script, restart interval, quantisation precision and colour metadata, with per-scan optimal Huffman tables.
// Example: let file = jpeg_writer::encode(&spec, &jpeg_writer::coefficients(&spec, 7, Style::Photo));
// =============================================================================
#![allow(dead_code, clippy::too_many_lines, clippy::needless_range_loop)]

//! The writer exists to produce files no ordinary encoder writes (every sampling factor pair,
//! successive-approximation scripts, restart intervals in progressive scans, 16-bit quantisation
//! tables that make the inverse DCT's 32-bit arithmetic wrap), so the decoders can be compared on
//! them. It does no forward DCT: the coefficients are drawn directly.

/// The zig-zag order: the natural index of each zig-zag position.
pub(crate) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Component {
    pub(crate) id: u8,
    pub(crate) h: u8,
    pub(crate) v: u8,
    pub(crate) tq: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coding {
    Baseline,
    Extended,
    Progressive,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Scan {
    /// Frame component indices, in scan order.
    pub(crate) components: Vec<usize>,
    pub(crate) ss: u8,
    pub(crate) se: u8,
    pub(crate) ah: u8,
    pub(crate) al: u8,
}

impl Scan {
    pub(crate) fn sequential(components: Vec<usize>) -> Self {
        Self {
            components,
            ss: 0,
            se: 63,
            ah: 0,
            al: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Spec {
    pub(crate) width: u16,
    pub(crate) height: u16,
    pub(crate) components: Vec<Component>,
    pub(crate) coding: Coding,
    pub(crate) scans: Vec<Scan>,
    pub(crate) restart: u16,
    /// Per table slot: 16-bit precision, natural order.
    pub(crate) quant: Vec<(u8, bool, [u16; 64])>,
    pub(crate) adobe: Option<u8>,
    pub(crate) exif_orientation: Option<u16>,
    pub(crate) jfif: bool,
}

impl Spec {
    pub(crate) fn h_max(&self) -> usize {
        if self.components.len() == 1 {
            return 1;
        }
        self.components
            .iter()
            .map(|c| usize::from(c.h))
            .max()
            .unwrap_or(1)
    }

    pub(crate) fn v_max(&self) -> usize {
        if self.components.len() == 1 {
            return 1;
        }
        self.components
            .iter()
            .map(|c| usize::from(c.v))
            .max()
            .unwrap_or(1)
    }

    fn factors(&self, c: usize) -> (usize, usize) {
        if self.components.len() == 1 {
            (1, 1)
        } else {
            (
                usize::from(self.components[c].h),
                usize::from(self.components[c].v),
            )
        }
    }

    pub(crate) fn mcus(&self) -> (usize, usize) {
        (
            usize::from(self.width).div_ceil(8 * self.h_max()),
            usize::from(self.height).div_ceil(8 * self.v_max()),
        )
    }

    /// The padded block grid of component `c`.
    pub(crate) fn blocks(&self, c: usize) -> (usize, usize) {
        let (mx, my) = self.mcus();
        let (h, v) = self.factors(c);
        (mx * h, my * v)
    }

    /// The blocks a non-interleaved scan of component `c` codes.
    pub(crate) fn coded(&self, c: usize) -> (usize, usize) {
        let (h, v) = self.factors(c);
        (
            (usize::from(self.width) * h).div_ceil(8 * self.h_max()),
            (usize::from(self.height) * v).div_ceil(8 * self.v_max()),
        )
    }
}

/// Every component's padded block grid of quantised coefficients, natural order.
pub(crate) type BlockGrids = Vec<Vec<[i32; 64]>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Style {
    /// A DC random walk and sparse, decaying AC.
    Photo,
    /// Large magnitudes everywhere (clamping, 16-bit tables, wrapping arithmetic).
    Extreme,
    /// DC and at most a few low-frequency AC (the DC-only and 4 × 4 kernel paths).
    Flat,
}

/// A xorshift generator.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }

    pub(crate) fn signed(&mut self, magnitude: i32) -> i32 {
        let m = i64::from(magnitude);
        (self.below((2 * m + 1) as u64) as i64 - m) as i32
    }
}

/// BlockGrids for `spec`, zero outside the blocks every scan of a progressive or multi-scan
/// file codes (so that every script of the same coefficients decodes to the same image).
pub(crate) fn coefficients(spec: &Spec, seed: u64, style: Style) -> BlockGrids {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut out = Vec::new();
    for c in 0..spec.components.len() {
        let (bw, bh) = spec.blocks(c);
        let (cw, ch) = spec.coded(c);
        let mut blocks = vec![[0_i32; 64]; bw * bh];
        let mut dc = 0_i32;
        for by in 0..bh {
            for bx in 0..bw {
                if bx >= cw || by >= ch {
                    continue;
                }
                let block = &mut blocks[by * bw + bx];
                match style {
                    Style::Photo => {
                        dc = (dc + rng.signed(40)).clamp(-1000, 1000);
                        block[0] = dc;
                        for k in 1..64 {
                            let chance = 64 - k as u64;
                            if rng.below(100) < chance / 2 {
                                block[ZIGZAG[k]] = rng.signed((200 >> (k / 8)).max(1));
                            }
                        }
                    }
                    Style::Extreme => {
                        block[0] = rng.signed(2047);
                        for k in 1..64 {
                            if rng.below(3) == 0 {
                                block[ZIGZAG[k]] = rng.signed(1023);
                            }
                        }
                    }
                    Style::Flat => {
                        dc = (dc + rng.signed(200)).clamp(-1024, 1023);
                        block[0] = dc;
                        let extra = rng.below(4);
                        for _ in 0..extra {
                            let k = 1 + rng.below(9) as usize;
                            block[ZIGZAG[k]] = rng.signed(60);
                        }
                    }
                }
            }
        }
        out.push(blocks);
    }
    out
}

/// A quantisation table: ordinary 8-bit (1–99 rising with frequency), or random 16-bit.
pub(crate) fn quant_table(rng: &mut Rng, sixteen: bool) -> [u16; 64] {
    let mut q = [1_u16; 64];
    for (k, &n) in ZIGZAG.iter().enumerate() {
        q[n] = if sixteen {
            1 + rng.below(65535) as u16
        } else {
            (1 + k as u64 + rng.below(1 + k as u64)).min(255) as u16
        };
    }
    q
}

// ---- Huffman tables (T.81 Annex K.2) ------------------------------------------------------------

/// Counts per length and symbols of an optimal code for `freq` (256 symbols), lengths at most 16,
/// the all-ones code point left unused.
pub(crate) fn optimal_table(freq: &[u64; 256]) -> ([u8; 16], Vec<u8>) {
    let mut f = [0_u64; 257];
    f[..256].copy_from_slice(freq);
    if f.iter().all(|x| *x == 0) {
        f[0] = 1;
    }
    f[256] = 1;
    let mut codesize = [0_usize; 257];
    let mut others = [-1_i32; 257];
    loop {
        let mut c1 = -1_i32;
        let mut v = u64::MAX;
        for i in 0..257 {
            if f[i] != 0 && f[i] <= v {
                v = f[i];
                c1 = i as i32;
            }
        }
        let mut c2 = -1_i32;
        v = u64::MAX;
        for i in 0..257 {
            if f[i] != 0 && f[i] <= v && i as i32 != c1 {
                v = f[i];
                c2 = i as i32;
            }
        }
        if c2 < 0 {
            break;
        }
        let (mut a, mut b) = (c1 as usize, c2 as usize);
        f[a] += f[b];
        f[b] = 0;
        codesize[a] += 1;
        while others[a] >= 0 {
            a = others[a] as usize;
            codesize[a] += 1;
        }
        others[a] = c2;
        codesize[b] += 1;
        while others[b] >= 0 {
            b = others[b] as usize;
            codesize[b] += 1;
        }
    }
    let mut bits = [0_usize; 40];
    for &s in &codesize {
        if s > 0 {
            bits[s] += 1;
        }
    }
    let mut i = 39;
    while i > 16 {
        while bits[i] > 0 {
            let mut j = i - 2;
            while bits[j] == 0 {
                j -= 1;
            }
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
        i -= 1;
    }
    let mut i = 16;
    while bits[i] == 0 {
        i -= 1;
    }
    bits[i] -= 1;
    let mut counts = [0_u8; 16];
    for l in 1..=16 {
        counts[l - 1] = bits[l] as u8;
    }
    let mut symbols = Vec::new();
    for size in 1..40 {
        for (s, &cs) in codesize.iter().enumerate().take(256) {
            if cs == size {
                symbols.push(s as u8);
            }
        }
    }
    // The limiting moved codes between lengths: assign the symbols by frequency order to the
    // adjusted lengths (the K.2 symbol order is by original code size, then symbol).
    let total: usize = counts.iter().map(|c| usize::from(*c)).sum();
    symbols.truncate(total);
    (counts, symbols)
}

/// A code table: per symbol, (code, length).
pub(crate) fn codes(counts: &[u8; 16], symbols: &[u8]) -> [(u32, u32); 256] {
    let mut table = [(0, 0); 256];
    let mut code = 0_u32;
    let mut k = 0;
    for (l, &count) in counts.iter().enumerate() {
        for _ in 0..count {
            table[usize::from(symbols[k])] = (code, l as u32 + 1);
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    table
}

// ---- bit output ---------------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            n: 0,
        }
    }

    fn put(&mut self, value: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        self.acc = (self.acc << bits) | u64::from(value & ((1_u64 << bits) - 1) as u32);
        self.n += bits;
        while self.n >= 8 {
            let byte = (self.acc >> (self.n - 8)) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
            self.n -= 8;
        }
        self.acc &= (1_u64 << self.n) - 1;
    }

    fn flush(&mut self) {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put((1 << pad) - 1, pad);
        }
    }
}

/// Where a scan's symbols go: counted (pass 1) or written (pass 2).
trait Sink {
    fn symbol(&mut self, class: usize, slot: usize, symbol: u8);
    fn bits(&mut self, value: u32, n: u32);
    fn restart(&mut self, index: usize);
}

struct Counter {
    freq: [[[u64; 256]; 4]; 2],
}

impl Sink for Counter {
    fn symbol(&mut self, class: usize, slot: usize, symbol: u8) {
        self.freq[class][slot][usize::from(symbol)] += 1;
    }
    fn bits(&mut self, _: u32, _: u32) {}
    fn restart(&mut self, _: usize) {}
}

struct Emitter {
    w: BitWriter,
    codes: [[[(u32, u32); 256]; 4]; 2],
}

impl Sink for Emitter {
    fn symbol(&mut self, class: usize, slot: usize, symbol: u8) {
        let (code, length) = self.codes[class][slot][usize::from(symbol)];
        assert!(
            length > 0,
            "symbol {symbol:#x} has no code in table {class}/{slot}"
        );
        self.w.put(code, length);
    }
    fn bits(&mut self, value: u32, n: u32) {
        self.w.put(value, n);
    }
    fn restart(&mut self, index: usize) {
        self.w.flush();
        self.w.out.push(0xFF);
        self.w.out.push(0xD0 + (index % 8) as u8);
    }
}

fn bit_length(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// The magnitude category and its bits of a signed value.
fn category(v: i32) -> (u32, u32) {
    let size = bit_length(v.unsigned_abs());
    let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
    (size, bits & ((1_u32 << size).wrapping_sub(1)))
}

struct ScanState {
    eob_run: u32,
    pending: Vec<u32>,
}

impl ScanState {
    fn emit_eob_run(&mut self, sink: &mut dyn Sink, slot: usize) {
        if self.eob_run > 0 {
            let n = bit_length(self.eob_run) - 1;
            sink.symbol(1, slot, (n << 4) as u8);
            sink.bits(self.eob_run, n);
            self.eob_run = 0;
            for b in self.pending.drain(..) {
                sink.bits(b, 1);
            }
        }
    }
}

/// Every block of one scan, in coding order, as (component index, block index, slot).
fn scan_blocks(spec: &Spec, scan: &Scan, standard: bool) -> Vec<Vec<(usize, usize, usize)>> {
    let mut mcus = Vec::new();
    if scan.components.len() == 1 {
        let c = scan.components[0];
        let (bw, _) = spec.blocks(c);
        let (cw, ch) = spec.coded(c);
        let slot = if standard { c.min(1) } else { 0 };
        for by in 0..ch {
            for bx in 0..cw {
                mcus.push(vec![(c, by * bw + bx, slot)]);
            }
        }
    } else {
        let (mx, my) = spec.mcus();
        for y in 0..my {
            for x in 0..mx {
                let mut mcu = Vec::new();
                for (position, &c) in scan.components.iter().enumerate() {
                    let slot = if standard { c.min(1) } else { position };
                    let (h, v) = spec.factors(c);
                    let (bw, _) = spec.blocks(c);
                    for v0 in 0..v {
                        for h0 in 0..h {
                            mcu.push((c, (y * v + v0) * bw + x * h + h0, slot));
                        }
                    }
                }
                mcus.push(mcu);
            }
        }
    }
    mcus
}

fn encode_scan(spec: &Spec, scan: &Scan, coef: &BlockGrids, sink: &mut dyn Sink, standard: bool) {
    let progressive = spec.coding == Coding::Progressive;
    let mcus = scan_blocks(spec, scan, standard);
    let mut preds = vec![0_i32; spec.components.len()];
    let mut state = ScanState {
        eob_run: 0,
        pending: Vec::new(),
    };
    let interval = usize::from(spec.restart);
    let ac_slot = if scan.components.len() == 1 {
        0
    } else {
        usize::MAX
    };
    for (m, mcu) in mcus.iter().enumerate() {
        if interval > 0 && m > 0 && m % interval == 0 {
            if ac_slot != usize::MAX {
                state.emit_eob_run(sink, ac_slot);
            }
            sink.restart(m / interval - 1);
            preds.iter_mut().for_each(|p| *p = 0);
        }
        for &(c, b, slot) in mcu {
            let block = &coef[c][b];
            if !progressive {
                let diff = block[0] - preds[c];
                preds[c] = block[0];
                let (size, bits) = category(diff);
                sink.symbol(0, slot, size as u8);
                sink.bits(bits, size);
                let mut run = 0;
                for k in 1..64 {
                    let v = block[ZIGZAG[k]];
                    if v == 0 {
                        run += 1;
                        continue;
                    }
                    while run > 15 {
                        sink.symbol(1, slot, 0xF0);
                        run -= 16;
                    }
                    let (size, bits) = category(v);
                    sink.symbol(1, slot, ((run << 4) | size) as u8);
                    sink.bits(bits, size);
                    run = 0;
                }
                if run > 0 {
                    sink.symbol(1, slot, 0);
                }
                continue;
            }
            let al = u32::from(scan.al);
            if scan.ss == 0 {
                if scan.ah == 0 {
                    let v = block[0] >> al;
                    let diff = v - preds[c];
                    preds[c] = v;
                    let (size, bits) = category(diff);
                    sink.symbol(0, slot, size as u8);
                    sink.bits(bits, size);
                } else {
                    sink.bits(((block[0] >> al) & 1) as u32, 1);
                }
                continue;
            }
            let (ss, se) = (usize::from(scan.ss), usize::from(scan.se));
            if scan.ah == 0 {
                let mut run = 0;
                for k in ss..=se {
                    let v = block[ZIGZAG[k]];
                    let magnitude = v.unsigned_abs() >> al;
                    if magnitude == 0 {
                        run += 1;
                        continue;
                    }
                    state.emit_eob_run(sink, slot);
                    while run > 15 {
                        sink.symbol(1, slot, 0xF0);
                        run -= 16;
                    }
                    let size = bit_length(magnitude);
                    let bits = if v < 0 { !magnitude } else { magnitude };
                    sink.symbol(1, slot, ((run << 4) | size) as u8);
                    sink.bits(bits & ((1 << size) - 1), size);
                    run = 0;
                }
                if run > 0 {
                    state.eob_run += 1;
                    if state.eob_run == 0x7FFF {
                        state.emit_eob_run(sink, slot);
                    }
                }
            } else {
                let absolute: Vec<u32> = (0..64)
                    .map(|k| block[ZIGZAG[k]].unsigned_abs() >> al)
                    .collect();
                let eob = (ss..=se).rev().find(|&k| absolute[k] == 1);
                let mut run = 0_u32;
                let mut buffered: Vec<u32> = Vec::new();
                for k in ss..=se {
                    let a = absolute[k];
                    if a == 0 {
                        run += 1;
                        continue;
                    }
                    while run > 15 && eob.is_some_and(|e| k <= e) {
                        state.emit_eob_run(sink, slot);
                        sink.symbol(1, slot, 0xF0);
                        run -= 16;
                        for b in buffered.drain(..) {
                            sink.bits(b, 1);
                        }
                    }
                    if a > 1 {
                        buffered.push(a & 1);
                        continue;
                    }
                    state.emit_eob_run(sink, slot);
                    sink.symbol(1, slot, ((run << 4) | 1) as u8);
                    sink.bits(u32::from(block[ZIGZAG[k]] >= 0), 1);
                    for b in buffered.drain(..) {
                        sink.bits(b, 1);
                    }
                    run = 0;
                }
                if run > 0 || !buffered.is_empty() {
                    state.eob_run += 1;
                    state.pending.append(&mut buffered);
                    if state.eob_run == 0x7FFF || state.pending.len() > 1000 - 64 + 1 {
                        state.emit_eob_run(sink, slot);
                    }
                }
            }
        }
    }
    if ac_slot != usize::MAX {
        state.emit_eob_run(sink, ac_slot);
    }
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// The EXIF APP1 body naming an orientation.
pub(crate) fn exif_body(orientation: u16) -> Vec<u8> {
    let mut t = b"Exif\0\0".to_vec();
    t.extend_from_slice(b"MM\0*");
    t.extend_from_slice(&8_u32.to_be_bytes());
    t.extend_from_slice(&1_u16.to_be_bytes());
    t.extend_from_slice(&274_u16.to_be_bytes());
    t.extend_from_slice(&3_u16.to_be_bytes());
    t.extend_from_slice(&1_u32.to_be_bytes());
    t.extend_from_slice(&orientation.to_be_bytes());
    t.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    t
}

/// The file, with per-scan optimal Huffman tables.
pub(crate) fn encode(spec: &Spec, coef: &BlockGrids) -> Vec<u8> {
    encode_inner(spec, coef, false)
}

/// A baseline file with T.81 Annex K's typical tables (K.3–K.6: luma in slot 0, chroma in 1).
pub(crate) fn encode_with_standard_tables(spec: &Spec, coef: &BlockGrids) -> Vec<u8> {
    encode_inner(spec, coef, true)
}

const K3: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const K4: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const K5: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const K6: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];

fn standard_ac(chroma: bool) -> Vec<u8> {
    // T.81 K.5/K.6 symbol orders: the run/size pairs by code length, as the Annex lists them.
    let luma: &[u8] = &[
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
        0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52,
        0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25,
        0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64,
        0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
        0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3,
        0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8,
        0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ];
    let chroma_symbols: &[u8] = &[
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
        0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33,
        0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18,
        0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44,
        0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63,
        0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
        0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
        0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA,
        0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7,
        0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ];
    if chroma {
        chroma_symbols.to_vec()
    } else {
        luma.to_vec()
    }
}

fn encode_inner(spec: &Spec, coef: &BlockGrids, standard: bool) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    if spec.jfif {
        segment(&mut out, 0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    }
    if let Some(o) = spec.exif_orientation {
        segment(&mut out, 0xE1, &exif_body(o));
    }
    if let Some(t) = spec.adobe {
        let mut body = b"Adobe".to_vec();
        body.extend_from_slice(&[0, 100, 0, 0, 0, 0, t]);
        segment(&mut out, 0xEE, &body);
    }
    for (slot, sixteen, table) in &spec.quant {
        let mut body = vec![(u8::from(*sixteen) << 4) | slot];
        for &n in &ZIGZAG {
            if *sixteen {
                body.extend_from_slice(&table[n].to_be_bytes());
            } else {
                body.push(table[n] as u8);
            }
        }
        segment(&mut out, 0xDB, &body);
    }
    let mut sof = vec![8];
    sof.extend_from_slice(&spec.height.to_be_bytes());
    sof.extend_from_slice(&spec.width.to_be_bytes());
    sof.push(spec.components.len() as u8);
    for c in &spec.components {
        sof.extend_from_slice(&[c.id, (c.h << 4) | c.v, c.tq]);
    }
    let marker = match spec.coding {
        Coding::Baseline => 0xC0,
        Coding::Extended => 0xC1,
        Coding::Progressive => 0xC2,
    };
    segment(&mut out, marker, &sof);
    if spec.restart > 0 {
        segment(&mut out, 0xDD, &spec.restart.to_be_bytes());
    }
    for scan in &spec.scans {
        let mut counter = Counter {
            freq: [[[0; 256]; 4]; 2],
        };
        encode_scan(spec, scan, coef, &mut counter, standard);
        let mut tables = Vec::new();
        let mut codes_all = [[[(0, 0); 256]; 4]; 2];
        let progressive = spec.coding == Coding::Progressive;
        if standard {
            let dc: Vec<u8> = (0..12).collect();
            for (slot, (dcc, acc)) in [(K3, K5), (K4, K6)].into_iter().enumerate() {
                codes_all[0][slot] = codes(&dcc, &dc);
                let ac = standard_ac(slot == 1);
                codes_all[1][slot] = codes(&acc, &ac);
                tables.push((0, slot, dcc, dc.clone()));
                tables.push((1, slot, acc, ac));
            }
        }
        for slot in 0..if standard { 0 } else { scan.components.len() } {
            for class in 0..2 {
                let used = if progressive {
                    (class == 0 && scan.ss == 0 && scan.ah == 0) || (class == 1 && scan.ss != 0)
                } else {
                    true
                };
                if !used {
                    continue;
                }
                let (counts, symbols) = optimal_table(&counter.freq[class][slot]);
                codes_all[class][slot] = codes(&counts, &symbols);
                tables.push((class, slot, counts, symbols));
            }
        }
        if !tables.is_empty() {
            let mut body = Vec::new();
            for (class, slot, counts, symbols) in &tables {
                body.push(((*class as u8) << 4) | *slot as u8);
                body.extend_from_slice(counts);
                body.extend_from_slice(symbols);
            }
            segment(&mut out, 0xC4, &body);
        }
        let mut sos = vec![scan.components.len() as u8];
        for (position, &c) in scan.components.iter().enumerate() {
            let slot = if standard { c.min(1) } else { position } as u8;
            sos.extend_from_slice(&[spec.components[c].id, (slot << 4) | slot]);
        }
        sos.extend_from_slice(&[scan.ss, scan.se, (scan.ah << 4) | scan.al]);
        segment(&mut out, 0xDA, &sos);
        let mut emitter = Emitter {
            w: BitWriter::new(),
            codes: codes_all,
        };
        encode_scan(spec, scan, coef, &mut emitter, standard);
        emitter.w.flush();
        out.extend_from_slice(&emitter.w.out);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// libjpeg's default progressive script for one or three components (`jpeg_simple_progression`).
pub(crate) fn default_progression(components: usize) -> Vec<Scan> {
    let s = |components: Vec<usize>, ss, se, ah, al| Scan {
        components,
        ss,
        se,
        ah,
        al,
    };
    if components == 1 {
        return vec![
            s(vec![0], 0, 0, 0, 1),
            s(vec![0], 1, 5, 0, 2),
            s(vec![0], 6, 63, 0, 2),
            s(vec![0], 1, 63, 2, 1),
            s(vec![0], 0, 0, 1, 0),
            s(vec![0], 1, 63, 1, 0),
        ];
    }
    vec![
        s(vec![0, 1, 2], 0, 0, 0, 1),
        s(vec![0], 1, 5, 0, 2),
        s(vec![2], 1, 63, 0, 1),
        s(vec![1], 1, 63, 0, 1),
        s(vec![0], 6, 63, 0, 2),
        s(vec![0], 1, 63, 2, 1),
        s(vec![0, 1, 2], 0, 0, 1, 0),
        s(vec![2], 1, 63, 1, 0),
        s(vec![1], 1, 63, 1, 0),
        s(vec![0], 1, 63, 1, 0),
    ]
}

/// A script of one scan per component and spectral band, refined bit by bit down to `Al` = 0
/// from `al`.
pub(crate) fn deep_progression(components: usize, al: u8) -> Vec<Scan> {
    let mut scans = Vec::new();
    let all: Vec<usize> = (0..components).collect();
    scans.push(Scan {
        components: all.clone(),
        ss: 0,
        se: 0,
        ah: 0,
        al,
    });
    for c in 0..components {
        scans.push(Scan {
            components: vec![c],
            ss: 1,
            se: 9,
            ah: 0,
            al,
        });
        scans.push(Scan {
            components: vec![c],
            ss: 10,
            se: 63,
            ah: 0,
            al,
        });
    }
    for bit in (0..al).rev() {
        for c in 0..components {
            scans.push(Scan {
                components: vec![c],
                ss: 0,
                se: 0,
                ah: bit + 1,
                al: bit,
            });
            scans.push(Scan {
                components: vec![c],
                ss: 1,
                se: 63,
                ah: bit + 1,
                al: bit,
            });
        }
    }
    scans
}
