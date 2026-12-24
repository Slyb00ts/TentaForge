// =============================================================================
// File: interpreter.rs
// Description: Blocks of an emitted program on the host: its warps, shared memory, queued copies and matrix units.
// Example: run(&kernel, &launch, &[weights, input, out, rows], &mut memory);
// =============================================================================

//! A queued copy lands when its warp waits for it, never sooner, and shared memory starts as noise. So a stage that is
//! read before its wait answers wrong. An access must lie whole in one buffer and on its own alignment.

use crate::emitter::PtxKernel;
use crate::kernel::LaunchConfig;
use std::collections::{HashMap, VecDeque};

type Lanes = [u64; 32];

/// The device's memory: buffers at addresses of their own, each with its length. Behind it a buffer is noise up to the
/// next multiple of sixteen bytes, because a copy takes whole pieces.
#[derive(Default)]
pub(crate) struct Memory(Vec<(u64, Vec<u8>, usize)>);

impl Memory {
    pub(crate) fn add(&mut self, mut data: Vec<u8>) -> u64 {
        let base = (self.0.len() as u64 + 1) << 32;
        let length = data.len();
        data.resize(length.next_multiple_of(16), 0xa5);
        self.0.push((base, data, length));
        base
    }

    pub(crate) fn bytes(&self, base: u64) -> &[u8] {
        let (_, data, length) = self.0.iter().find(|(at, ..)| *at == base).unwrap();
        assert!(
            data[*length..].iter().all(|&byte| byte == 0xa5),
            "a store behind a buffer"
        );
        &data[..*length]
    }

    fn at(&mut self, address: u64, bytes: usize) -> &mut [u8] {
        assert_eq!(
            address % bytes as u64,
            0,
            "unaligned access of {bytes} bytes"
        );
        let hit = self.0.iter_mut().find_map(|(base, data, _)| {
            let start = usize::try_from(address.checked_sub(*base)?).ok()?;
            data.get_mut(start..start + bytes)
        });
        hit.unwrap_or_else(|| panic!("{bytes} bytes at {address:#x} are in no buffer"))
    }
}

fn shared(data: &mut [u8], address: u64, bytes: usize) -> &mut [u8] {
    let at = (address as u32) as usize;
    assert_eq!(at % bytes, 0, "unaligned shared access of {bytes} bytes");
    &mut data[at..at + bytes]
}

#[derive(Clone, Copy, Debug)]
enum From {
    Reg(usize),
    Is(u64),
}

struct Line<'a> {
    op: &'a str,
    guard: Option<(usize, bool)>,
    /// Operands in order, braces flattened, an address with the bytes behind it.
    names: Vec<(From, u64)>,
    label: &'a str,
}

struct Program<'a> {
    lines: Vec<Line<'a>>,
    labels: HashMap<&'a str, usize>,
    registers: HashMap<&'a str, usize>,
}

impl<'a> Program<'a> {
    fn read(text: &'a str, args: &HashMap<&str, u64>) -> Self {
        let mut program = Self {
            lines: Vec::new(),
            labels: HashMap::new(),
            registers: HashMap::new(),
        };
        let (_, body) = text.split_once("\n{\n").unwrap();
        for line in body.lines().map(str::trim).take_while(|line| *line != "}") {
            if line.starts_with('.') || line.is_empty() {
                continue;
            }
            if let Some(label) = line.strip_suffix(':') {
                program.labels.insert(label, program.lines.len());
                continue;
            }
            let mut code = line.trim_end_matches(';');
            let mut guard = None;
            if let Some(guarded) = code.strip_prefix('@') {
                let (name, rest) = guarded.split_once(' ').unwrap();
                let on = !name.starts_with('!');
                guard = Some((program.register(name.trim_start_matches('!')), on));
                code = rest;
            }
            let (op, rest) = code.split_once(' ').unwrap_or((code, ""));
            let mut names = Vec::new();
            if !op.starts_with("bra") {
                for name in rest.split(|c: char| c == ',' || c.is_whitespace()) {
                    let name = name.trim_matches(['{', '}', '[', ']']);
                    if name.is_empty() {
                        continue;
                    }
                    let (name, behind) = name.split_once('+').unwrap_or((name, "0"));
                    let from = if let Some(&arg) = args.get(name) {
                        From::Is(arg)
                    } else if name == "smem" {
                        From::Is(0)
                    } else if name.starts_with('%') {
                        From::Reg(program.register(name))
                    } else if let Some(digits) =
                        name.strip_prefix("0f").or_else(|| name.strip_prefix("0x"))
                    {
                        From::Is(u64::from_str_radix(digits, 16).unwrap())
                    } else {
                        From::Is(name.parse::<i64>().unwrap() as u64)
                    };
                    names.push((from, behind.parse().unwrap()));
                }
            }
            program.lines.push(Line {
                op,
                guard,
                names,
                label: rest,
            });
        }
        program
    }

    fn register(&mut self, name: &'a str) -> usize {
        let next = self.registers.len();
        *self.registers.entry(name).or_insert(next)
    }
}

/// A copy on its way: where from, where to.
type Copies = Vec<(u64, u64, usize)>;

struct Warp {
    at: usize,
    held: Vec<Lanes>,
    open: Copies,
    queued: VecDeque<Copies>,
}

fn compute(op: &str, a: [u64; 4]) -> u64 {
    let float = |i: usize| f32::from_bits(a[i] as u32);
    let bits = |value: f32| u64::from(value.to_bits());
    let low = |i: usize| a[i] & 0xffff_ffff;
    let larger = |x: f32, y: f32| {
        if x.is_nan() || y.is_nan() {
            f32::NAN
        } else {
            x.max(y)
        }
    };
    match op {
        "mov.b16" | "mov.b32" | "mov.u32" | "mov.u64" => a[0],
        "add.u32" | "add.s32" | "add.u64" | "add.s64" => a[0].wrapping_add(a[1]),
        "sub.u32" | "sub.s32" | "sub.u64" => a[0].wrapping_sub(a[1]),
        "mul.lo.u32" => low(0).wrapping_mul(low(1)),
        "mad.lo.u32" | "mad.wide.u32" => (low(0) * low(1)).wrapping_add(a[2]),
        "min.u32" => low(0).min(low(1)),
        "max.u32" => low(0).max(low(1)),
        "div.u32" => low(0) / low(1),
        "rem.u32" => low(0) % low(1),
        "and.b32" | "and.b64" | "and.pred" => a[0] & a[1],
        "or.b32" | "or.pred" => a[0] | a[1],
        "xor.b32" => a[0] ^ a[1],
        "shl.b32" => low(0) << a[1],
        "shr.u32" => low(0) >> a[1],
        "shf.r.wrap.b32" => (low(0) | low(1) << 32) >> (a[2] & 31),
        "bfe.u32" => (low(0) >> a[1]) & ((1 << a[2]) - 1),
        "lop3.b32" => (0..32).fold(0, |word, bit| {
            let [x, y, z] = [0, 1, 2].map(|i| (a[i] >> bit) & 1);
            word | (((a[3] >> (4 * x + 2 * y + z)) & 1) << bit)
        }),
        "prmt.b32" => {
            let source: [u8; 8] = (low(0) | (low(1) << 32)).to_le_bytes();
            let bytes: [u8; 4] = std::array::from_fn(|i| {
                // A selector above seven repeats the top bit of the byte it names.
                let pick = (a[2] >> (4 * i)) as usize & 15;
                let byte = source[pick & 7];
                if pick < 8 { byte } else { 255 * (byte >> 7) }
            });
            u64::from(u32::from_le_bytes(bytes))
        }
        "selp.b32" | "selp.f32" => a[usize::from(a[2] == 0)],
        "rcp.rn.f32" => bits(float(0).recip()),
        "mul.hi.u32" => (low(0) * low(1)) >> 32,
        "cvt.u64.u32" => low(0),
        "cvt.rn.f16x2.f32" => {
            let [high, low] = [0, 1].map(|i| u64::from(tenta_quant::f32_to_fp16(float(i))));
            high << 16 | low
        }
        "cvt.f32.f16" => bits(tenta_quant::fp16_to_f32(a[0] as u16)),
        "cvt.rn.f16.f32" => u64::from(tenta_quant::f32_to_fp16(float(0))),
        "cvt.rni.f32.f32" => bits(float(0).round_ties_even()),
        "cvt.rzi.s32.f32" => u64::from((float(0) as i32) as u32),
        "testp.notanumber.f32" => u64::from(float(0).is_nan()),
        "sqrt.rn.f32" => bits(float(0).sqrt()),
        "min.f32" => bits(float(0).min(float(1))),
        "abs.f32" => a[0] & 0x7fff_ffff,
        "neg.f32" => a[0] ^ 0x8000_0000,
        "add.rn.f32" => bits(float(0) + float(1)),
        "sub.rn.f32" => bits(float(0) - float(1)),
        "mul.rn.f32" => bits(float(0) * float(1)),
        "div.rn.f32" => bits(float(0) / float(1)),
        "fma.rn.f32" => bits(float(0).mul_add(float(1), float(2))),
        "max.f32" => bits(float(0).max(float(1))),
        "max.NaN.f32" => bits(larger(float(0), float(1))),
        // a stand-in for the card's approximation
        "ex2.approx.f32" | "ex2.approx.ftz.f32" => bits(float(0).exp2()),
        "cvt.rn.f32.u32" => bits(low(0) as f32),
        "cvt.rn.f32.s32" => bits(a[0] as u32 as i32 as f32),
        "setp.ne.u64" => u64::from(a[0] != a[1]),
        "setp.eq.u32" => u64::from(low(0) == low(1)),
        "setp.ne.u32" => u64::from(low(0) != low(1)),
        "setp.lt.u32" => u64::from(low(0) < low(1)),
        "setp.gt.u32" => u64::from(low(0) > low(1)),
        "setp.ge.u32" => u64::from(low(0) >= low(1)),
        "setp.eq.and.u32" => u64::from(low(0) == low(1)) & a[2],
        "setp.gt.or.u32" => u64::from(low(0) > low(1)) | a[2],
        "cvt.u32.u64" => low(0),
        "setp.lt.and.u32" => u64::from(low(0) < low(1)) & a[2],
        "setp.ge.and.u32" => u64::from(low(0) >= low(1)) & a[2],
        "setp.gt.f32" => u64::from(float(0) > float(1)),
        "setp.lt.f32" => u64::from(float(0) < float(1)),
        "setp.geu.f32" => u64::from(float(0).is_nan() || float(0) >= float(1)),
        _ => panic!("no such instruction form: {op}"),
    }
}

/// Bytes of a load's or a store's element.
fn element(op: &str) -> usize {
    match op.rsplit('.').next().unwrap() {
        "u8" | "s8" => 1,
        "b16" | "u16" => 2,
        "u64" | "b64" => 8,
        _ => 4,
    }
}

/// An integer matrix product of sixteen rows and eight tokens over `K = 16 halves` columns, as the lanes hold it.
fn matrix(halves: usize, a: &[Lanes], b: &[Lanes], c: &[Lanes]) -> [Lanes; 4] {
    let byte = |word: u64, i: usize| i32::from((word >> (8 * i)) as u8 as i8);
    let mut d = [[0; 32]; 4];
    for lane in 0..32 {
        for (i, d) in d.iter_mut().enumerate() {
            let (row, token) = (lane / 4, 2 * (lane % 4) + i % 2);
            let mut sum = c[i][lane] as u32 as i32;
            for half in 0..halves {
                for t in 0..4 {
                    let w = a[2 * half + i / 2][4 * row + t];
                    let x = b[half][4 * token + t];
                    sum += (0..4).map(|i| byte(w, i) * byte(x, i)).sum::<i32>();
                }
            }
            d[lane] = u64::from(sum as u32);
        }
    }
    d
}

/// A product of FP16 of sixteen rows and eight columns over sixteen channels, summed in the order of the channels.
fn halves(a: &[Lanes], b: &[Lanes], c: &[Lanes]) -> [Lanes; 4] {
    let value = |word: u64, high: usize| tenta_quant::fp16_to_f32((word >> (16 * high)) as u16);
    let mut d = [[0; 32]; 4];
    for lane in 0..32 {
        for (i, d) in d.iter_mut().enumerate() {
            let (row, column) = (lane / 4, 2 * (lane % 4) + i % 2);
            let mut sum = f32::from_bits(c[i][lane] as u32);
            for channel in 0..16 {
                let (part, t, high) = (channel / 8, channel % 8 / 2, channel % 2);
                let left = value(a[2 * part + i / 2][4 * row + t], high);
                sum += left * value(b[part][4 * column + t], high);
            }
            d[lane] = u64::from(sum.to_bits());
        }
    }
    d
}

impl Warp {
    fn get(&self, (from, behind): (From, u64)) -> Lanes {
        match from {
            From::Reg(i) => self.held[i].map(|value| value.wrapping_add(behind)),
            From::Is(value) => [value.wrapping_add(behind); 32],
        }
    }

    fn put(&mut self, to: (From, u64), on: &Lanes, value: Lanes) {
        let From::Reg(to) = to.0 else {
            panic!("a result without a register")
        };
        for lane in (0..32).filter(|&lane| on[lane] != 0) {
            self.held[to][lane] = value[lane];
        }
    }

    /// Run to the next meeting of the block. The answer is whether the warp is done.
    fn run(&mut self, program: &Program<'_>, room: &mut [u8], memory: &mut Memory) -> bool {
        loop {
            let line = &program.lines[self.at];
            self.at += 1;
            let (op, names) = (line.op, &line.names);
            let on = line.guard.map_or([1; 32], |(guard, on)| {
                self.held[guard].map(|held| u64::from((held != 0) == on))
            });
            let lanes = (0..32).filter(|&lane| on[lane] != 0);
            if matches!(op, "ret" | "bra" | "bra.uni") {
                assert!(on.iter().all(|&lane| lane == on[0]), "a warp split at {op}");
                match (on[0], op) {
                    (0, _) => {}
                    (_, "ret") => return true,
                    _ => self.at = program.labels[line.label],
                }
                continue;
            }
            if op == "bar.sync" {
                return false;
            } else if op == "bar.warp.sync" || op.starts_with("prefetch") {
            } else if op.starts_with("ld.param") {
                self.put(names[0], &on, self.get(names[1]));
            } else if op == "cp.async.commit_group" {
                self.queued.push_back(std::mem::take(&mut self.open));
            } else if op == "cp.async.wait_group" {
                let From::Is(left) = names[0].0 else { panic!() };
                while self.queued.len() as u64 > left {
                    for (from, to, size) in self.queued.pop_front().unwrap() {
                        let bytes = memory.at(from, size).to_vec();
                        shared(room, to, size).copy_from_slice(&bytes);
                    }
                }
            } else if op.starts_with("cp.async") {
                let (to, from) = (self.get(names[0]), self.get(names[1]));
                let From::Is(size) = names[2].0 else { panic!() };
                self.open
                    .extend(lanes.map(|lane| (from[lane], to[lane], size as usize)));
            } else if op.starts_with("ldmatrix") {
                let from = self.get(names[4]);
                for (i, &to) in names[..4].iter().enumerate() {
                    let mut half = |row: usize, at: usize| {
                        let row: &[u8] = shared(room, from[8 * i + row], 16);
                        u64::from(u16::from_le_bytes([row[2 * at], row[2 * at + 1]]))
                    };
                    let word = std::array::from_fn(|lane| {
                        let (row, at) = (lane / 4, 2 * (lane % 4));
                        if op.contains(".trans") {
                            half(at, row) | half(at + 1, row) << 16
                        } else {
                            half(row, at) | half(row, at + 1) << 16
                        }
                    });
                    self.put(to, &on, word);
                }
            } else if op.starts_with("mma") {
                let held: Vec<Lanes> = names.iter().map(|&name| self.get(name)).collect();
                if op.contains(".f16.f16.") {
                    for (&to, word) in
                        names
                            .iter()
                            .zip(halves(&held[4..8], &held[8..10], &held[10..]))
                    {
                        self.put(to, &on, word);
                    }
                    continue;
                }
                let halves = if op.contains("m16n8k32") { 2 } else { 1 };
                let (a, rest) = held[4..].split_at(2 * halves);
                let (b, c) = rest.split_at(halves);
                for (&to, word) in names.iter().zip(matrix(halves, a, b, c)) {
                    self.put(to, &on, word);
                }
            } else if op.starts_with("ld.") {
                let (&from, to) = names.split_last().unwrap();
                let (bytes, from) = (element(op), self.get(from));
                let mut loaded = [[0; 32]; 4];
                for lane in lanes {
                    let whole = bytes * to.len();
                    let read: &[u8] = if op.starts_with("ld.shared") {
                        shared(room, from[lane], whole)
                    } else {
                        memory.at(from[lane], whole)
                    };
                    for (i, one) in read.chunks_exact(bytes).enumerate() {
                        let mut word = [0; 8];
                        word[..bytes].copy_from_slice(one);
                        loaded[i][lane] = u64::from_le_bytes(word);
                        if op.ends_with(".s8") {
                            loaded[i][lane] = u64::from(i32::from(one[0] as i8) as u32);
                        }
                    }
                }
                for (&to, word) in to.iter().zip(loaded) {
                    self.put(to, &on, word);
                }
            } else if op.starts_with("st.") {
                let (&to, words) = names.split_first().unwrap();
                let (bytes, to) = (element(op), self.get(to));
                let words: Vec<Lanes> = words.iter().map(|&word| self.get(word)).collect();
                for lane in lanes {
                    let one = |word: &Lanes| word[lane].to_le_bytes()[..bytes].to_vec();
                    let data: Vec<u8> = words.iter().flat_map(one).collect();
                    if op.starts_with("st.shared") {
                        shared(room, to[lane], data.len()).copy_from_slice(&data);
                    } else {
                        memory.at(to[lane], data.len()).copy_from_slice(&data);
                    }
                }
            } else if op == "vote.sync.any.pred" {
                let any = self.get(names[1]).iter().any(|&lane| lane != 0);
                self.put(names[0], &on, [u64::from(any); 32]);
            } else if op == "mov.b32" && names.len() == 3 && line.label.starts_with('{') {
                let word = self.get(names[2]);
                self.put(names[0], &on, word.map(|word| word & 0xffff));
                self.put(names[1], &on, word.map(|word| word >> 16));
            } else if op == "mov.b32" && names.len() == 3 {
                let (low, high) = (self.get(names[1]), self.get(names[2]));
                let word = std::array::from_fn(|lane| low[lane] & 0xffff | high[lane] << 16);
                self.put(names[0], &on, word);
            } else {
                let sources: Vec<Lanes> = names[1..].iter().map(|&name| self.get(name)).collect();
                let word = std::array::from_fn(|lane| {
                    if op == "shfl.sync.bfly.b32" {
                        return sources[0][lane ^ sources[1][lane] as usize];
                    }
                    let mut taken = [0; 4];
                    for (to, source) in taken.iter_mut().zip(&sources) {
                        *to = source[lane];
                    }
                    let value = compute(op, taken);
                    let wide = op.contains("64") || op.contains("wide");
                    if wide { value } else { value & 0xffff_ffff }
                });
                self.put(names[0], &on, word);
            }
        }
    }
}

/// Run every block of a launch, one after the other.
pub(crate) fn run(kernel: &PtxKernel, launch: &LaunchConfig, args: &[u64], memory: &mut Memory) {
    let packet = kernel.descriptor.layout().1;
    launch.check(&kernel.descriptor, packet).unwrap();
    let names = kernel.descriptor.args.iter().map(|arg| arg.name.as_str());
    assert_eq!(names.len(), args.len());
    let args: HashMap<&str, u64> = names.zip(args.iter().copied()).collect();
    let mut program = Program::read(kernel.image.text(), &args);
    let special = ["%tid.x", "%tid.y", "%ctaid.x", "%ctaid.y"].map(|name| program.register(name));
    let registers = program.registers.len();
    let bounds = kernel.descriptor.bounds;
    let room = (bounds.static_shared_bytes + launch.dynamic_shared_bytes) as usize;
    let [across, down, _] = launch.grid;
    for (y, x) in (0..down).flat_map(|y| (0..across).map(move |x| (y, x))) {
        let mut room = vec![0xa5; room];
        let mut warps: Vec<Warp> = (0..launch.block[1])
            .map(|warp| {
                let mut held = vec![[0xdead_beef; 32]; registers];
                held[special[0]] = std::array::from_fn(|lane| lane as u64);
                for (at, value) in special[1..].iter().zip([warp, x, y]) {
                    held[*at] = [u64::from(value); 32];
                }
                Warp {
                    at: 0,
                    held,
                    open: Vec::new(),
                    queued: VecDeque::new(),
                }
            })
            .collect();
        loop {
            let done: Vec<bool> = warps
                .iter_mut()
                .map(|warp| warp.run(&program, &mut room, memory))
                .collect();
            assert!(
                done.iter().all(|&own| own == done[0]),
                "a warp missed a meeting"
            );
            if done[0] {
                break;
            }
        }
    }
}
