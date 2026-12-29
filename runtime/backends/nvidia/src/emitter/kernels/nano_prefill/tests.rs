// =============================================================================
// File: tests.rs
// Description: The prompt-block products against the one-token kernel, interpreted on the host and run on a card.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib nano_prefill
// =============================================================================

use super::*;
use crate::emitter::kernels::nano_product::{
    coordinator_group, coordinator_product, nano_product, nano_up, product_grid, product_table,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod experts;

/// Every encoding of a coordinator matrix in the published files.
const TYPES: [u32; 7] = [0, 8, 12, 13, 14, 23, 30];

/// Factors that reach zero, subnormal, normal, largest and nonfinite weights.
const HALVES: [u16; 14] = [
    0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x9555, 0x1fff, 0x3c00, 0xbbff, 0x7bff, 0xfbff, 0x7c00,
    0xfc00, 0x7e00,
];

fn sizes(ggml: u32, width: u32, [rows, tokens]: [u32; 2]) -> [u64; 3] {
    let stride = row_bytes(ggml, width).unwrap();
    [rows * stride, tokens * 4 * width, 4 * rows * tokens].map(u64::from)
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        (self.0 >> 33) as u32
    }

    fn activations(&mut self, count: u32) -> Vec<u8> {
        (0..count)
            .flat_map(|_| (self.next() as f32 / 1e9 - 1.).to_le_bytes())
            .collect()
    }

    /// Random blocks of a mapped type under factors near 2^-7, or under any of `HALVES`.
    fn blocks(&mut self, ggml: u32, bytes: usize, tame: bool) -> Vec<u8> {
        let (_, _, size, factors) = *MAPPED.iter().find(|row| row.0 == ggml).unwrap();
        let mut data: Vec<u8> = (0..bytes).map(|_| self.next() as u8).collect();
        for block in data.chunks_exact_mut(size) {
            for &at in factors {
                let any = self.next();
                let half = if tame {
                    0x2000 | (any & 0x83ff) as u16
                } else {
                    HALVES[any as usize % HALVES.len()]
                };
                block[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        data
    }

    /// Random codes under factors near 2^-7, or under any of `HALVES`.
    fn matrix(&mut self, ggml: u32, bytes: u64, tame: bool) -> Vec<u8> {
        let mut data: Vec<u8> = (0..bytes).map(|_| self.next() as u8).collect();
        let (block, factors): (usize, &[usize]) = match ggml {
            8 => (34, &[0]),
            12 => (144, &[0, 2]),
            13 => (176, &[0, 2]),
            14 => (210, &[208]),
            23 => (136, &[0]),
            0 => (4, &[2]),
            _ => (2, &[0]),
        };
        for block in data.chunks_exact_mut(block) {
            for &at in factors {
                let any = self.next();
                let half = match (ggml, tame) {
                    // The top half of an FP32 or BF16 weight has eight exponent bits.
                    (0 | 30, true) => 0x3c00 | (any & 0x80ff) as u16,
                    (_, true) => 0x2000 | (any & 0x83ff) as u16,
                    (_, false) => HALVES[any as usize % HALVES.len()],
                };
                block[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        data
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

fn assert_same(actual: &[u32], expected: &[u32], case: &str) {
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let nan = f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan();
        assert!(a == b || nan, "{case} output {i}: {a:08x} for {b:08x}");
    }
}

/// Device memory of the interpreter. An access must lie whole in one buffer and on its own alignment.
#[derive(Default)]
struct Memory {
    buffers: Vec<(u64, Vec<u8>)>,
    stores: BTreeMap<u64, u32>,
    /// Sectors of 32 bytes that ordinary loads reached, then those that loads ahead of a turn reached. A load
    /// is ahead if it has a guard or stands before the first label.
    sectors: [BTreeSet<u64>; 2],
}

impl Memory {
    fn add(&mut self, data: Vec<u8>, skew: u64) -> u64 {
        let base = ((self.buffers.len() as u64 + 1) << 32) + skew;
        self.buffers.push((base, data));
        base
    }

    fn at(&mut self, address: u64, bytes: u64) -> &mut [u8] {
        assert_eq!(address % bytes, 0, "unaligned access of {bytes} bytes");
        let hit = self.buffers.iter_mut().find_map(|(base, data)| {
            let start = usize::try_from(address.checked_sub(*base)?).ok()?;
            data.get_mut(start..start + bytes as usize)
        });
        hit.unwrap_or_else(|| panic!("{bytes} bytes at {address:#x} are in no buffer"))
    }

    fn load(&mut self, address: u64, bytes: u64) -> u128 {
        let mut value = [0; 16];
        value[..bytes as usize].copy_from_slice(self.at(address, bytes));
        u128::from_le_bytes(value)
    }
}

type Lanes = [u64; 32];

/// One result from raw bits. Only the instruction forms of the Nano products exist here.
fn compute(op: &str, a: &[u64]) -> u64 {
    let float = |i: usize| f32::from_bits(a[i] as u32);
    let bits = |value: f32| u64::from(value.to_bits());
    let low = |i: usize| a[i] & 0xffff_ffff;
    match op {
        "mov.b32" | "mov.b64" | "mov.u32" => a[0],
        "add.u32" | "add.u64" => a[0].wrapping_add(a[1]),
        "sub.u32" | "sub.s32" => a[0].wrapping_sub(a[1]),
        "mul.lo.u32" => low(0) * low(1),
        "mad.lo.u32" | "mad.lo.s32" | "mad.wide.u32" => (low(0) * low(1)).wrapping_add(a[2]),
        "min.u32" => low(0).min(low(1)),
        "max.u32" => low(0).max(low(1)),
        "and.b32" => a[0] & a[1],
        "or.b32" => a[0] | a[1],
        "xor.b32" => a[0] ^ a[1],
        "lop3.b32" => (0..32).fold(0, |word, bit| {
            // The three sources' bits name a bit of the table.
            let [x, y, z] = [0, 1, 2].map(|i| (a[i] >> bit) & 1);
            word | (((a[3] >> (4 * x + 2 * y + z)) & 1) << bit)
        }),
        "shl.b32" => low(0) << a[1],
        "shr.u32" => low(0) >> a[1],
        "popc.b32" => u64::from((a[0] as u32).count_ones()),
        "bfe.u32" => (low(0) >> a[1]) & ((1 << a[2]) - 1),
        "bfe.s32" => {
            let top = low(0) << (64 - a[1] - a[2]);
            u64::from((top as i64 >> (64 - a[2])) as u32)
        }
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
        "selp.b32" | "selp.b64" | "selp.f32" => a[usize::from(a[2] == 0)],
        "cvt.f32.f16" => bits(tenta_quant::fp16_to_f32(a[0] as u16)),
        "cvt.rn.f32.s32" => bits(a[0] as u32 as i32 as f32),
        "cvt.rn.f32.u32" => bits(a[0] as u32 as f32),
        "add.rn.f32" => bits(float(0) + float(1)),
        "sub.rn.f32" => bits(float(0) - float(1)),
        "mul.rn.f32" => bits(float(0) * float(1)),
        "div.rn.f32" => bits(float(0) / float(1)),
        "fma.rn.f32" => bits(float(0).mul_add(float(1), float(2))),
        "neg.f32" => a[0] ^ 0x8000_0000,
        "neg.s32" => a[0].wrapping_neg(),
        "max.f32" => bits(float(0).max(float(1))),
        "max.NaN.f32" => bits(match [float(0), float(1)] {
            [a, b] if a.is_nan() || b.is_nan() => f32::NAN,
            [a, b] => a.max(b),
        }),
        // Both kernels share this stand-in for the card's approximation.
        "ex2.approx.f32" => bits(float(0).exp2()),
        "rsqrt.approx.ftz.f32" => bits(float(0).sqrt().recip()),
        "setp.eq.u32" => u64::from(low(0) == low(1)),
        "setp.ne.u32" => u64::from(low(0) != low(1)),
        "setp.lt.u32" => u64::from(low(0) < low(1)),
        "setp.gt.u32" => u64::from(low(0) > low(1)),
        "setp.ge.u32" => u64::from(low(0) >= low(1)),
        "setp.ge.and.u32" => u64::from(low(0) >= low(1)) & a[2],
        "setp.lt.and.u32" => u64::from(low(0) < low(1)) & a[2],
        "setp.lt.f32" => u64::from(float(0) < float(1)),
        _ => panic!("no such instruction form: {op}"),
    }
}

/// Bytes of a load's element and whether it extends a sign.
fn element(op: &str) -> (u64, bool) {
    match op.rsplit('.').next().unwrap() {
        "s8" => (1, true),
        "u8" => (1, false),
        "b16" | "u16" => (2, false),
        "u64" => (8, false),
        _ => (4, false),
    }
}

/// Write a result. A lane whose guard is off keeps its register.
fn put<'a>(held: &mut HashMap<&'a str, Lanes>, name: &'a str, on: &Lanes, value: Lanes) {
    let kept = held.entry(name).or_insert([0; 32]);
    for lane in (0..32).filter(|&lane| on[lane] != 0) {
        kept[lane] = value[lane];
    }
}

/// One warp from the first line to its return, all lanes a line at a time.
fn warp(lines: &[&str], args: &HashMap<&str, u64>, place: [u64; 4], memory: &mut Memory) {
    let mut held: HashMap<&str, Lanes> = HashMap::new();
    held.insert("%tid.x", std::array::from_fn(|lane| lane as u64));
    let special = ["%tid.y", "%tid.z", "%ctaid.x", "%ctaid.y"];
    for (name, value) in special.into_iter().zip(place) {
        held.insert(name, [value; 32]);
    }
    let read = |held: &HashMap<&str, Lanes>, name: &str| -> Lanes {
        if name.starts_with('%') {
            return held[name];
        }
        let value = match name.split_at(name.len().min(2)) {
            ("0f" | "0x", digits) => u64::from_str_radix(digits, 16).unwrap(),
            _ => name.parse::<i64>().unwrap() as u64,
        };
        [value; 32]
    };
    let entry = lines.iter().position(|line| line.ends_with(':'));
    let mut at = 0;
    while let Some(&line) = lines.get(at) {
        at += 1;
        if line.ends_with(':') {
            continue;
        }
        let mut code = line.trim_end_matches(';');
        let mut on = [1; 32];
        if let Some(guarded) = code.strip_prefix('@') {
            let (name, rest) = guarded.split_once(' ').unwrap();
            on = held[name];
            code = rest;
        }
        let (op, rest) = code.split_once(' ').unwrap_or((code, ""));
        if matches!(op, "ret" | "bra" | "bra.uni") {
            assert!(on.iter().all(|&lane| lane == on[0]), "a warp split: {line}");
            if on[0] == 0 {
                continue;
            }
            if op == "ret" {
                return;
            }
            let label = |line: &&str| line.strip_suffix(':') == Some(rest);
            at = lines.iter().position(label).unwrap();
            continue;
        }
        let names: Vec<&str> = rest
            .split(|c: char| c == ',' || c.is_whitespace())
            .map(|name| name.trim_matches(['{', '}', '[', ']']))
            .filter(|name| !name.is_empty())
            .collect();
        if op.starts_with("ld.param") {
            held.insert(names[0], [args[names[1]]; 32]);
            continue;
        }
        let reach = |held: &HashMap<&str, Lanes>, name: &str| -> Lanes {
            let (base, offset) = name.split_once('+').unwrap_or((name, "0"));
            let offset: u64 = offset.parse().unwrap();
            held[base].map(|address| address + offset)
        };
        if op == "st.global.f32" {
            let (to, value) = (reach(&held, names[0]), read(&held, names[1]));
            for lane in (0..32).filter(|&lane| on[lane] != 0) {
                let word = (value[lane] as u32).to_le_bytes();
                memory.at(to[lane], 4).copy_from_slice(&word);
                *memory.stores.entry(to[lane]).or_default() += 1;
            }
            continue;
        }
        if op.starts_with("prefetch.global") {
            let from = reach(&held, names[0]);
            for lane in (0..32).filter(|&lane| on[lane] != 0) {
                memory.at(from[lane], 1);
                memory.sectors[1].insert(from[lane] / 32);
            }
            continue;
        }
        if op.starts_with("ld.global") {
            let (&from, to) = names.split_last().unwrap();
            let (bytes, sign) = element(op);
            let from = reach(&held, from);
            let whole = bytes * to.len() as u64;
            let ahead = line.starts_with('@') || entry.is_some_and(|entry| at <= entry);
            let mut loaded = [0; 32];
            for lane in (0..32).filter(|&lane| on[lane] != 0) {
                loaded[lane] = memory.load(from[lane], whole);
                // No load is wider than its alignment, so it lies in one sector.
                memory.sectors[usize::from(ahead)].insert(from[lane] / 32);
            }
            for (i, &name) in to.iter().enumerate() {
                let value = loaded.map(|value| {
                    let value = value >> (8 * bytes * i as u64);
                    match (bytes, sign) {
                        (8, _) => value as u64,
                        (1, true) => u64::from(value as u8 as i8 as i32 as u32),
                        (1, false) => u64::from(value as u8),
                        (2, _) => u64::from(value as u16),
                        _ => u64::from(value as u32),
                    }
                });
                put(&mut held, name, &on, value);
            }
            continue;
        }
        if op == "mov.b32" && rest.starts_with('{') {
            let value = read(&held, names[2]);
            put(&mut held, names[0], &on, value.map(|word| word & 0xffff));
            put(&mut held, names[1], &on, value.map(|word| word >> 16));
            continue;
        }
        let sources: Vec<Lanes> = names[1..].iter().map(|name| read(&held, name)).collect();
        let wide = names[0].starts_with("%rd");
        let value: Lanes = std::array::from_fn(|lane| {
            if op == "shfl.sync.bfly.b32" {
                return sources[0][lane ^ sources[1][lane] as usize];
            }
            if op == "shfl.sync.idx.b32" {
                // The mask's lanes stay, and the rest of the lane's number is the asked one, up to the limit.
                let [asked, limits] = [&sources[1], &sources[2]].map(|of| of[lane] as usize);
                let mask = limits >> 8 & 0x1f;
                let from = (lane & mask) | (asked & !mask & 0x1f);
                assert!(from <= (lane & mask) | (limits & !mask & 0x1f));
                return sources[0][from];
            }
            if op == "mov.b32" && sources.len() == 2 {
                return sources[0][lane] | (sources[1][lane] << 16);
            }
            let mut taken = [0; 4];
            for (to, source) in taken.iter_mut().zip(&sources) {
                *to = source[lane];
            }
            let value = compute(op, &taken);
            if wide { value } else { value & 0xffff_ffff }
        });
        put(&mut held, names[0], &on, value);
    }
}

/// Interpret every warp of a launch.
fn interpret(kernel: &PtxKernel, launch: &LaunchConfig, args: &[u64], memory: &mut Memory) {
    let packet = kernel.descriptor.layout().1;
    launch.check(&kernel.descriptor, packet).unwrap();
    let text = kernel.image.text();
    let (_, body) = text.split_once("\n{\n").unwrap();
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .take_while(|line| *line != "}")
        .filter(|line| !line.starts_with('.'))
        .collect();
    let names = kernel.descriptor.args.iter().map(|arg| arg.name.as_str());
    assert_eq!(names.len(), args.len());
    let args: HashMap<&str, u64> = names.zip(args.iter().copied()).collect();
    for y in 0..launch.grid[1] {
        for x in 0..launch.grid[0] {
            for tz in 0..launch.block[2] {
                for ty in 0..launch.block[1] {
                    warp(&lines, &args, [ty, tz, x, y].map(u64::from), memory);
                }
            }
        }
    }
}

/// The answer of the one-token kernel for every token, in token order.
fn one_token_at_a_time(
    target: Target,
    ggml: u32,
    width: u32,
    [rows, tokens]: [u32; 2],
    [weights, inputs]: [&[u8]; 2],
    activate: bool,
) -> Vec<u32> {
    let kernel = if activate {
        nano_up(target, ggml, false)
    } else {
        nano_product(target, ggml)
    }
    .unwrap();
    let launch = product_grid(ggml, width, rows, weights.len() as u64).unwrap();
    let mapped = (12..=23).contains(&ggml);
    let mut memory = Memory::default();
    let matrix = memory.add(weights.to_vec(), 0);
    let input = memory.add(inputs.to_vec(), 0);
    let out = memory.add(vec![0; (4 * rows * tokens) as usize], 0);
    let table = if mapped {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        memory.add(product_table(&registry, ggml).unwrap(), 0)
    } else {
        0
    };
    for token in 0..tokens {
        let mut args = vec![
            matrix,
            input + u64::from(token * 4 * width),
            out + u64::from(token * 4 * rows),
            u64::from(width),
        ];
        if mapped {
            args.push(table);
        }
        interpret(&kernel, &launch, &args, &mut memory);
    }
    words(&memory.buffers[2].1)
}

/// An RTX 3090 launches a whole `Q8_0` matrix with two rows to a warp, and several matrices the same way. Their answers are
/// those of the one-row program, over fewer turns than a lane holds, as many and more.
#[test]
fn q8_rows_that_share_a_warp_answer_the_one_row_bits() {
    const GAP: u32 = 3;
    let mut random = Random(34);
    let target = Target::Sm86;
    // Two, four, six and eight turns: fewer than a lane holds, then each remainder of three.
    for width in [256, 512, 768, 1024] {
        for tame in [false, true] {
            let counts = [6, 2, 8];
            let input = random.activations(width);
            let files = counts.map(|rows| random.matrix(8, sizes(8, width, [rows, 1])[0], tame));
            let mut alone = Vec::new();
            for (file, rows) in files.iter().zip(counts) {
                let of = [file.as_slice(), &input];
                let expected = one_token_at_a_time(target, 8, width, [rows, 1], of, false);
                alone.push(expected);
            }

            let file = files[2].as_slice();
            for activate in [false, true] {
                let of = [file, &input];
                let expected = one_token_at_a_time(target, 8, width, [8, 1], of, activate);
                let bytes = file.len() as u64;
                let (kernel, launch) =
                    coordinator_product(target, 8, width, 8, bytes, activate).unwrap();
                assert_eq!((launch.grid, launch.block), ([2, 1, 1], [32, 2, 1]));
                let mut memory = Memory::default();
                // A row lies at any even byte and the activations at any eighth one.
                let mut args = vec![
                    memory.add(file.to_vec(), 2),
                    memory.add(input.clone(), 8),
                    memory.add(vec![0; 32], 4),
                ];
                args.push(u64::from(width));
                interpret(&kernel, &launch, &args, &mut memory);
                assert!(memory.stores.len() == 8 && memory.stores.values().all(|&n| n == 1));
                let name = format!("{width} columns up {activate}");
                assert_same(&words(&memory.buffers[2].1), &expected, &name);
            }

            let parts: Vec<_> = counts
                .iter()
                .zip(&files)
                .map(|(&rows, file)| (rows, file.len() as u64))
                .collect();
            let (kernel, launch) = coordinator_group(target, 8, width, &parts).unwrap();
            assert_eq!((launch.grid, launch.block), ([4, 1, 1], [32, 2, 1]));
            let mut memory = Memory::default();
            let blank = u32::from_le_bytes([0xa5; 4]);
            let mut args = vec![
                memory.add(files[0].clone(), 0),
                memory.add(input.clone(), 0),
                memory.add(vec![0xa5; 4 * (16 + 2 * GAP as usize)], 0),
            ];
            args.push(u64::from(width));
            let mut first = counts[0];
            let mut expected = alone[0].clone();
            for part in 1..counts.len() {
                args.push(memory.add(files[part].clone(), 0));
                args.extend([first, GAP * part as u32].map(u64::from));
                first += counts[part];
                expected.extend([blank; GAP as usize]);
                expected.extend(&alone[part]);
            }
            interpret(&kernel, &launch, &args, &mut memory);
            let name = format!("{width} columns of three matrices");
            assert_same(&words(&memory.buffers[2].1), &expected, &name);
        }
    }
}

/// The registered storage of every K and IQ type in the published files, with its block bytes and the place
/// of its factors.
const MAPPED: [(u32, &str, usize, &[usize]); 10] = [
    (12, "gguf-q4-k", 144, &[0, 2]),
    (13, "gguf-q5-k", 176, &[0, 2]),
    (14, "gguf-q6-k", 210, &[208]),
    (16, "gguf-iq2-xxs", 66, &[0]),
    (17, "gguf-iq2-xs", 74, &[0]),
    (18, "gguf-iq3-xxs", 98, &[0]),
    (19, "gguf-iq1-s", 50, &[0]),
    (21, "gguf-iq3-s", 110, &[0]),
    (22, "gguf-iq2-s", 82, &[0]),
    (23, "gguf-iq4-xs", 136, &[0]),
];

/// The answer that the registry's own weights give, in the order the module states. No kernel, lane table or
/// packed field has a part in it.
fn registry_answers(ggml: u32, width: u32, tokens: u32, [weights, inputs]: [&[u8]; 2]) -> Vec<u32> {
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, RegisteredSemanticRef, ScalarByteOrder,
    };
    let (_, name, size, _) = *MAPPED.iter().find(|row| row.0 == ggml).unwrap();
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    let id = tenta_quant::standard_alias(&registry, name).unwrap();
    let storage = RegisteredSemanticRef::of(registry.resolve(&id).unwrap()).unwrap();
    let mut decoded = Vec::new();
    for bytes in weights.chunks_exact(size) {
        let mut block = [0; 256];
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: size as u64,
            output_elements: 256,
        });
        let input = BlockInput {
            bytes,
            offset: 0,
            order: ScalarByteOrder::Little,
        };
        tenta_quant::decode_block(&registry, &storage, input, &mut block, &mut budget).unwrap();
        decoded.extend(block.map(f32::from_bits));
    }
    let inputs: Vec<f32> = words(inputs).into_iter().map(f32::from_bits).collect();
    let width = width as usize;
    assert_eq!(inputs.len(), width * tokens as usize);
    let mut answers = Vec::new();
    for token in inputs.chunks_exact(width) {
        for row in decoded.chunks_exact(width) {
            let mut sums = [0_f32; 32];
            for (column, (a, b)) in token.iter().zip(row).enumerate() {
                sums[column % 32] = a.mul_add(*b, sums[column % 32]);
            }
            for distance in [16, 8, 4, 2, 1] {
                sums = std::array::from_fn(|lane| sums[lane] + sums[lane ^ distance]);
            }
            answers.push(sums[0].to_bits());
        }
    }
    answers
}

/// Blocks whose fields count through every value they can have, each written where the registry's map says.
/// Sixty-four blocks name all 2048 grid entries of IQ1_S.
fn counted(random: &mut Random, ggml: u32, blocks: u32) -> Vec<u8> {
    let (_, _, size, factors) = *MAPPED.iter().find(|row| row.0 == ggml).unwrap();
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    let table = words(&tenta_quant::packed_lanes::compile(&registry, ggml).unwrap()[..4096]);
    let mut bank = Vec::new();
    for block in 0..blocks {
        let mut data = vec![0; size];
        for field in 0..3 {
            let mut runs: Vec<u32> = table.iter().skip(field).step_by(4).copied().collect();
            runs.sort_unstable();
            runs.dedup();
            for (place, &run) in runs.iter().enumerate().filter(|(_, run)| **run != 0) {
                // The other fields keep changing beside an index.
                let step = block * (runs.len() as u32 + field as u32);
                let mut value = place as u32 + step;
                for part in [run & 0xffff, run >> 16] {
                    for bit in (part & 2047)..(part & 2047) + (part >> 11) {
                        data[bit as usize / 8] |= ((value & 1) << (bit % 8)) as u8;
                        value >>= 1;
                    }
                }
            }
        }
        for &at in factors {
            let half = 0x2000 | (random.next() & 0x83ff) as u16;
            data[at..at + 2].copy_from_slice(&half.to_le_bytes());
        }
        bank.extend(data);
    }
    bank
}

// Every grid entry, sign mask and multiplier, then random blocks under ordinary and extreme factors.
#[test]
fn a_one_token_kernel_answers_with_the_registrys_weights() {
    let mut random = Random(271);
    for (ggml, _, size, _) in MAPPED {
        for (blocks, rows, kind) in [(64, 64, 0), (24, 8, 1), (24, 8, 2)] {
            let weights = match kind {
                0 => counted(&mut random, ggml, blocks),
                _ => random.blocks(ggml, blocks as usize * size, kind == 1),
            };
            let width = 256 * blocks / rows;
            let inputs = random.activations(width);
            let sources = [&weights[..], &inputs[..]];
            let expected = registry_answers(ggml, width, 1, sources);
            for target in [Target::Sm86, Target::Sm121a] {
                let own = one_token_at_a_time(target, ggml, width, [rows, 1], sources, false);
                assert_same(
                    &own,
                    &expected,
                    &format!("{target:?} type {ggml} kind {kind}"),
                );
            }
        }
    }
}

// Every encoding, plain and activated, over whole tiles, last tiles that overlap and axes below a tile.
// The sources stand at the smallest alignment the module states, so a wider access would fail.
#[test]
fn a_prompt_block_answers_the_one_token_kernels_bits() {
    let mut random = Random(142);
    for ggml in TYPES {
        for (width, axes, tame) in [
            (256, [33, 17], true),
            (256, [33, 35], true),
            (256, [12, 8], false),
            (256, [21, 11], true),
            (256, [17, 7], true),
            (256, [17, 5], true),
            (512, [5, 3], true),
            (512, [2, 3], true),
            (768, [2, 1], true),
        ] {
            let bytes = sizes(ggml, width, axes);
            let weights = random.matrix(ggml, bytes[0], tame);
            let inputs = random.activations(axes[1] * width);
            for activate in [false, true] {
                let case = format!("type {ggml} width {width} {axes:?} up {activate}");
                let (kernel, launch) =
                    prefill_product(Target::Sm86, ggml, width, axes, bytes, activate).unwrap();
                let mut memory = Memory::default();
                let views = [
                    memory.add(weights.clone(), encoding(ggml).unwrap().1),
                    memory.add(inputs.clone(), 8),
                    memory.add(vec![0xaa; bytes[2] as usize], 4),
                ];
                assert!(prefill_views(
                    ggml,
                    std::array::from_fn(|i| (views[i], bytes[i]))
                ));
                let [rows, tokens] = axes.map(u64::from);
                let args = [views[0], views[1], views[2], rows, tokens];
                interpret(&kernel, &launch, &args, &mut memory);
                assert_eq!(memory.stores.len() as u64, rows * tokens, "{case}");
                assert!(memory.stores.values().all(|&count| count == 1), "{case}");
                let expected = one_token_at_a_time(
                    Target::Sm86,
                    ggml,
                    width,
                    axes,
                    [&weights, &inputs],
                    activate,
                );
                assert_same(&words(&memory.buffers[2].1), &expected, &case);
            }
        }
    }
}

/// Matrices whose last tiles overlap, one of them as low as a tile, over whole tiles of tokens and part of one. Each of them
/// starts at the smallest alignment that the module states, and lies in a buffer of its own.
#[test]
fn a_launch_over_several_matrices_answers_the_bits_of_each_alone() {
    let mut random = Random(6);
    for ggml in TYPES {
        for (width, counts, tokens) in [
            (256, vec![33, 8, 17], 3),
            (512, vec![8, 40], 2),
            (256, vec![24, 72, 9, 8, 41, 16], 5),
            (256, vec![70, 33], 19),
        ] {
            let case = format!("type {ggml} width {width} {counts:?} over {tokens}");
            let entry = BLOCKS.into_iter().find(|&least| least <= tokens).unwrap();
            let kernel = prefill_parts(Target::Sm86, ggml, width, &counts, entry).unwrap();
            let (launch, starts) = prefill_parts_grid(ggml, width, &counts, tokens).unwrap();
            assert_eq!(starts[0], 0);
            let inputs = random.activations(tokens * width);
            let mut memory = Memory::default();
            let input = memory.add(inputs.clone(), 8);
            let mut args = Vec::new();
            let mut expected = Vec::new();
            for (part, (&rows, &start)) in counts.iter().zip(&starts).enumerate() {
                let bytes = sizes(ggml, width, [rows, tokens]);
                let weights = random.matrix(ggml, bytes[0], part != 1);
                let from = memory.add(weights.clone(), encoding(ggml).unwrap().1);
                let to = memory.add(vec![0xaa; bytes[2] as usize], 4);
                if part == 0 {
                    args.extend([from, input, to, u64::from(rows), u64::from(tokens)]);
                } else {
                    args.extend([from, to, u64::from(rows), u64::from(start)]);
                }
                let of = [weights.as_slice(), &inputs];
                let axes = [rows, tokens];
                expected.push(one_token_at_a_time(
                    Target::Sm86,
                    ggml,
                    width,
                    axes,
                    of,
                    false,
                ));
            }
            interpret(&kernel, &launch, &args, &mut memory);
            assert_eq!(
                memory.stores.len() as u32,
                counts.iter().sum::<u32>() * tokens
            );
            assert!(memory.stores.values().all(|&count| count == 1), "{case}");
            for (part, expected) in expected.iter().enumerate() {
                let own = words(&memory.buffers[2 + 2 * part].1);
                assert_same(&own, expected, &format!("{case} matrix {part}"));
            }
        }
    }
}

#[test]
fn a_launch_over_several_matrices_needs_whole_tiles_and_a_few_tokens() {
    let gdp = [3072, 9216, 4608, 72, 24, 1536];
    let (launch, starts) = prefill_parts_grid(8, 3072, &gdp, 4).unwrap();
    let alone = gdp.map(|rows| {
        let sizes = sizes(8, 3072, [rows, 4]);
        prefill_grid(8, 3072, [rows, 4], sizes).unwrap()
    });
    let mut first = 0;
    for (own, start) in alone.iter().zip(starts) {
        // four tokens are below the rows of every one of them, so its own launch has its row blocks along y too
        assert_eq!((first, own.grid[0], own.block), (start, 1, launch.block));
        first += own.grid[1];
    }
    assert_eq!(launch.grid, [1, first, 1]);
    for (rows, tokens) in [
        (vec![64], 4),
        (vec![64; MOST_PARTS + 1], 4),
        (vec![64; 2], 1),
        (vec![64; 2], 65),
        (vec![64, 1], 4),
    ] {
        assert!(prefill_parts_grid(8, 3072, &rows, tokens).is_none());
        assert!(prefill_parts(Target::Sm121a, 8, 3072, &rows, tokens).is_err());
    }
}

// Every code of the encodings that are packed, against weights in which no kernel has a part.
#[test]
fn a_prompt_block_answers_with_the_registrys_weights() {
    let mut random = Random(389);
    for ggml in [12, 13, 14, 23] {
        let bank = counted(&mut random, ggml, 64);
        blocks_answer_with_the_registrys_weights(&mut random, ggml, &bank);
    }
    blocks_answer_with_the_registrys_weights(&mut random, 14, &six_bit_blocks());
}

fn blocks_answer_with_the_registrys_weights(random: &mut Random, ggml: u32, bank: &[u8]) {
    let axes = [64, 8];
    let bytes = sizes(ggml, 256, axes);
    let inputs = random.activations(8 * 256);
    let (kernel, launch) = prefill_product(Target::Sm121a, ggml, 256, axes, bytes, false).unwrap();
    let mut memory = Memory::default();
    let mut args = [bank.to_vec(), inputs.clone(), vec![0; bytes[2] as usize]]
        .map(|data| memory.add(data, 0))
        .to_vec();
    args.extend(axes.map(u64::from));
    interpret(&kernel, &launch, &args, &mut memory);
    let expected = registry_answers(ggml, 256, 8, [bank, &inputs]);
    assert_same(
        &words(&memory.buffers[2].1),
        &expected,
        &format!("type {ggml}"),
    );
}

/// Sixty-four Q6_K blocks that hold each of the 64 codes in each of the 256 places.
fn six_bit_blocks() -> Vec<u8> {
    let mut bank = Vec::new();
    for block in 0..64 {
        let code = |column: usize| ((5 * column + column / 64 + block) % 64) as u8;
        let mut data = [0_u8; 210];
        for half in 0..2 {
            for lane in 0..32 {
                let four: [u8; 4] = std::array::from_fn(|i| code(128 * half + 32 * i + lane));
                for i in 0..2 {
                    data[64 * half + 32 * i + lane] = (four[i] & 15) | ((four[i + 2] & 15) << 4);
                }
                data[128 + 32 * half + lane] = (four[0] >> 4)
                    | ((four[1] >> 4) << 2)
                    | ((four[2] >> 4) << 4)
                    | ((four[3] >> 4) << 6);
            }
        }
        for scale in 0..16 {
            data[192 + scale] = (17 * scale + 7 * block) as u8 | 1;
        }
        data[208..].copy_from_slice(&0x2155_u16.to_le_bytes());
        bank.extend(data);
    }
    bank
}

// A block alone asks for each sector it reads, a turn early, and for no other. The matrix starts as the rank
// arena starts it.
#[test]
fn a_block_asks_for_the_lines_of_a_turn_before_it() {
    let mut random = Random(388);
    for ggml in TYPES {
        for axes in [
            [32, 16],
            [16, 32],
            [16, 8],
            [16, 5],
            [16, 4],
            [16, 3],
            [16, 2],
            [2, 16],
        ] {
            let bytes = sizes(ggml, 768, axes);
            let (kernel, launch) =
                prefill_product(Target::Sm121a, ggml, 768, axes, bytes, false).unwrap();
            assert_eq!(launch.grid, [1, 1, 1]);
            let mut memory = Memory::default();
            let mut args = vec![
                memory.add(random.matrix(ggml, bytes[0], true), 0),
                memory.add(random.activations(axes[1] * 768), 0),
                memory.add(vec![0; bytes[2] as usize], 0),
            ];
            args.extend(axes.map(u64::from));
            interpret(&kernel, &launch, &args, &mut memory);
            let [read, asked] = &memory.sectors;
            assert!(read.len() as u64 >= (bytes[0] + bytes[1]) / 32);
            assert!(read == asked, "type {ggml} {axes:?}");
        }
    }
}

#[test]
fn a_launch_needs_the_exact_block() {
    let axes = [4608, 64];
    for ggml in TYPES {
        let bytes = sizes(ggml, 3072, axes);
        let launch = prefill_grid(ggml, 3072, axes, bytes).unwrap();
        assert_eq!((launch.grid, launch.block), ([2, 288, 1], [32, 2, 4]));
        for (i, exact) in bytes.into_iter().enumerate() {
            for wrong in [0, exact - 1, exact + 1, u64::MAX] {
                let mut views = bytes;
                views[i] = wrong;
                assert!(prefill_grid(ggml, 3072, axes, views).is_none());
                assert!(prefill_product(Target::Sm86, ggml, 3072, axes, views, false).is_err());
            }
        }
        for width in [0, 32, 3071, 3072 + 128, u32::MAX, u32::MAX - 255] {
            assert!(prefill_grid(ggml, width, axes, bytes).is_none());
        }
        for axes in [
            [0, 64],
            [1, 64],
            [4608, 0],
            [4608, u32::MAX],
            [u32::MAX, 64],
        ] {
            let [rows, tokens] = axes.map(u64::from);
            let stride = u64::from(row_bytes(ggml, 3072).unwrap());
            let bytes = [
                rows * stride,
                tokens * 4 * 3072,
                (4 * rows).saturating_mul(tokens),
            ];
            assert!(prefill_grid(ggml, 3072, axes, bytes).is_none(), "{axes:?}");
        }
    }
    for ggml in [1, 15, 16, 18, 22, 39, u32::MAX] {
        assert!(prefill_grid(ggml, 256, [8, 8], [0; 3]).is_none());
    }
    // Axes below a tile keep one tile a block; partial decode passes stay on one token block.
    for (axes, grid, block) in [
        ([4, 64], [1, 2, 1], [32, 2, 4]),
        ([40, 64], [3, 2, 1], [32, 2, 4]),
        ([64, 64], [2, 4, 1], [32, 2, 4]),
        ([32, 32], [1, 2, 1], [32, 2, 4]),
        ([24, 15], [1, 1, 1], [32, 2, 4]),
        ([24, 8], [1, 2, 1], [32, 1, 4]),
        ([24, 5], [1, 2, 1], [32, 1, 4]),
        ([24, 3], [1, 2, 1], [32, 1, 4]),
        ([9, 1], [1, 1, 1], [32, 1, 4]),
        ([262_144, 1], [1, 16_384, 1], [32, 1, 4]),
    ] {
        let launch = prefill_grid(8, 256, axes, sizes(8, 256, axes)).unwrap();
        assert_eq!((launch.grid, launch.block), (grid, block), "{axes:?}");
    }
}

#[test]
fn views_need_their_alignment_and_a_separate_output() {
    let at = 1 << 20;
    for ggml in TYPES {
        let step = encoding(ggml).unwrap().1;
        let views = [(at, 4096), (at + 4096, 1024), (at + 5120, 64)];
        assert!(prefill_views(ggml, views));
        for (i, step) in [step, 8, 4].into_iter().enumerate() {
            let mut moved = views;
            moved[i] = (views[i].0 + step / 2, 1);
            assert!(!prefill_views(ggml, moved), "type {ggml} view {i}");
        }
        for out in [at, at + 4092, at + 4096, at + 5116, at - 4, u64::MAX - 3] {
            assert!(!prefill_views(ggml, [views[0], views[1], (out, 64)]));
        }
        assert!(prefill_views(ggml, [views[0], views[1], (at - 64, 64)]));
    }
    assert!(!prefill_views(39, [(0, 0); 3]));
}

/// The words of every activation from its `max.NaN.f32` on, with registers named in the order they appear. The short
/// division of [`reciprocal`] and [`quotient`] counts as the one that it stands for, whose bits it has.
///
/// [`reciprocal`]: super::super::nemochonk::block::reciprocal
/// [`quotient`]: super::super::nemochonk::block::quotient
fn activations(text: &str) -> Vec<Vec<String>> {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let starts = (0..lines.len()).filter(|&at| lines[at].starts_with("max.NaN.f32"));
    let operand = |at: usize, n: usize| {
        let word = lines[at].split(' ').nth(n).unwrap();
        word.trim_end_matches([',', ';'])
    };
    starts
        .map(|start| {
            let (division, short) = (start + 13, 16);
            let mut own: Vec<String> = lines[start..division]
                .iter()
                .map(ToString::to_string)
                .collect();
            if lines[division].starts_with("div.rn.f32") {
                own.extend(
                    lines[division..division + 4]
                        .iter()
                        .map(ToString::to_string),
                );
            } else {
                assert!(lines[division].starts_with("rsqrt.approx.ftz.f32"));
                let end = division + short;
                let [over, by] = [operand(division + 12, 2), operand(division, 2)];
                let [answer, own_by] = [operand(end - 1, 1), by].map(|name| format!("{name},"));
                own.push(format!("div.rn.f32 {by}, {over}, {by};"));
                own.extend(
                    lines[end..end + 3]
                        .iter()
                        .map(|line| line.replace(&answer, &own_by)),
                );
            }
            let mut seen = Vec::new();
            own.iter()
                .flat_map(|line| line.trim_end_matches(';').split(' '))
                .map(|word| {
                    let name = word.trim_end_matches(',');
                    if !name.starts_with('%') {
                        return name.to_string();
                    }
                    let known = seen.iter().position(|other| other == name);
                    let at = known.unwrap_or(seen.len());
                    if known.is_none() {
                        seen.push(name.to_string());
                    }
                    format!("%{at}")
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_activation_is_the_one_token_kernels_own() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for ggml in TYPES {
            let reference = nano_up(target, ggml, false).unwrap();
            let reference = activations(reference.image.text());
            assert_eq!(reference.len(), 1);
            // It ends with the square of the bounded value.
            let square = ["mul.rn.f32", "%0", "%0", "%0"].map(String::from);
            assert!(reference[0].ends_with(&square));
            let bytes = sizes(ggml, 768, [32, 16]);
            for up in [false, true] {
                let (module, _) = prefill_product(target, ggml, 768, [32, 16], bytes, up).unwrap();
                let own = activations(module.image.text());
                assert_eq!(own.len(), if up { 2 } else { 0 });
                assert!(own.iter().all(|lines| *lines == reference[0]));
            }
        }
    }
}

#[test]
fn a_warp_decodes_a_row_once_for_all_its_tokens() {
    // Loads of one row over a turn of 256 columns, and a lane's loads ahead over four rows.
    for (ggml, reads, ahead) in [
        (0, 8, 8),
        (8, 16, 4),
        (12, 6, 2),
        (13, 7, 2),
        (14, 15, 2),
        (23, 9, 2),
        (30, 8, 4),
    ] {
        for block in [1, 2, 3, 4, 5, 8, 16, 17] {
            // A lane holds half the rows of its tile.
            let cut = Cut::of(ggml, block).fit([32, block]).unwrap();
            let [held, tokens] = [cut.tile[0] / 2, cut.tile[1]];
            let axes = [32, block];
            let bytes = sizes(ggml, 512, axes);
            let (module, _) =
                prefill_product(Target::Sm121a, ggml, 512, axes, bytes, false).unwrap();
            let bounds = module.descriptor.bounds;
            assert_eq!((bounds.max_local_bytes, bounds.static_shared_bytes), (0, 0));
            let text = module.image.text();
            let resident = if block >= 9 { 1 } else { 2 };
            assert!(text.contains(&format!(".minnctapersm {resident}")));
            let (entry, turn) = text.split_once("turn_loop:").unwrap();
            let (turn, rest) = turn.split_once("bra turn_loop;").unwrap();
            // The row warps of a block share the activations of a tile, so each asks for its part of the tokens.
            let ahead = (ahead * held).div_ceil(4) + tokens.div_ceil(cut.warps[0]);
            let guarded = |line: &&str| line.starts_with('@') && line.contains("ld.global");
            let asked = turn.lines().map(str::trim).filter(guarded).count();
            assert_eq!(asked as u32, ahead, "type {ggml}");
            assert_eq!(entry.matches("ld.global").count(), asked, "type {ggml}");
            let loads = turn.matches("ld.global").count() - asked;
            assert_eq!(loads as u32, held * reads + 8 * tokens, "type {ggml}");
            // Q4_K and Q5_K weights take one of their own.
            let weights = if matches!(ggml, 12 | 13) {
                16 * held
            } else {
                0
            };
            let sums = turn.matches("fma.rn.f32").count();
            assert_eq!(sums as u32, weights + 16 * held * tokens, "type {ggml}");
            assert!(!rest.contains("ld.global"));
        }
    }
}

/// Hardware runs. Every other GPU process of the card must be stopped first.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, Driver, LoadedKernel, ModuleMap};
    use crate::emitter::kernels::nano_product::coordinator_product;
    use std::sync::Arc;
    use std::time::Instant;

    pub(super) struct Bench {
        pub(super) card: Arc<Card>,
        modules: ModuleMap,
        pub(super) target: Target,
    }

    impl Bench {
        pub(super) fn open() -> Self {
            let card = Driver::load().unwrap().open(0).unwrap();
            let target = crate::engine::target_of(&card).unwrap();
            Self {
                card,
                modules: ModuleMap::new(),
                target,
            }
        }

        /// `data` behind `skew` bytes of its own allocation.
        pub(super) fn buffer(&self, data: &[u8], skew: usize) -> DeviceBuffer {
            let buffer = self.card.alloc(data.len() + skew).unwrap();
            buffer.view(skew, data.len()).unwrap().write(data).unwrap();
            buffer
        }

        fn load(&self, kernel: &PtxKernel) -> Arc<LoadedKernel> {
            self.try_load(kernel).unwrap()
        }

        /// The refusal of a build that spills is an answer to the timing tests.
        pub(super) fn try_load(&self, kernel: &PtxKernel) -> Result<Arc<LoadedKernel>, String> {
            self.modules
                .load(&self.card, &kernel.descriptor, &kernel.image)
                .map_err(|refusal| format!("{refusal:?}"))
        }

        pub(super) fn table(&self, ggml: u32) -> DeviceBuffer {
            let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
            let table = product_table(&registry, ggml);
            self.buffer(&table.unwrap_or_else(|| vec![0; 4]), 0)
        }
    }

    /// The live one-token kernel over every token of the block.
    fn token_loop(
        module: &LoadedKernel,
        launch: &LaunchConfig,
        [weights, inputs, out]: [&DeviceView<'_>; 3],
        table: &DeviceBuffer,
        [ggml, width, rows, tokens]: [u32; 4],
    ) {
        for token in 0..u64::from(tokens) {
            let mut args = vec![
                Arg::U64(weights.address()),
                Arg::U64(inputs.address() + token * u64::from(4 * width)),
                Arg::U64(out.address() + token * u64::from(4 * rows)),
                Arg::U32(width),
            ];
            if (12..=23).contains(&ggml) {
                args.push(Arg::Ptr(table));
            }
            module.launch(launch, &args, None).unwrap();
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_prompt_block_answers_the_one_token_kernels_bits_on_a_card() {
        let bench = Bench::open();
        let mut random = Random(142);
        for ggml in TYPES {
            let table = bench.table(ggml);
            let step = encoding(ggml).unwrap().1 as usize;
            for (width, axes, tame) in [
                (256, [4, 3], true),
                (768, [41, 23], false),
                (768, [41, 13], false),
                (3072, [1536, 8], true),
                (1536, [72, 64], true),
                (12288, [130, 17], false),
                (3072, [4608, 64], true),
            ] {
                let bytes = sizes(ggml, width, axes);
                let [matrix, input, output] = bytes.map(|bytes| bytes as usize);
                let weights = bench.buffer(&random.matrix(ggml, bytes[0], tame), step);
                let inputs = bench.buffer(&random.activations(axes[1] * width), 8);
                let weights = weights.view(step, matrix).unwrap();
                let inputs = inputs.view(8, input).unwrap();
                for activate in [false, true] {
                    let case = format!("type {ggml} width {width} {axes:?} up {activate}");
                    let target = bench.target;
                    let (kernel, launch) =
                        prefill_product(target, ggml, width, axes, bytes, activate).unwrap();
                    let module = bench.load(&kernel);
                    let used = module.attributes();
                    eprintln!(
                        "{case}: registers {} local {}",
                        used.registers, used.local_bytes
                    );
                    // Guard words around the output show a store outside it.
                    let answers = [true, false].map(|block| {
                        let buffer = bench.card.alloc(output + 512).unwrap();
                        buffer.fill(0xa5).unwrap();
                        let out = buffer.view(256, output).unwrap();
                        if block {
                            let views = [&weights, &inputs, &out];
                            assert!(prefill_views(
                                ggml,
                                std::array::from_fn(|i| (views[i].address(), bytes[i]))
                            ));
                            let args = [
                                Arg::View(&weights),
                                Arg::View(&inputs),
                                Arg::View(&out),
                                Arg::U32(axes[0]),
                                Arg::U32(axes[1]),
                            ];
                            module.launch(&launch, &args, None).unwrap();
                        } else {
                            let (kernel, launch) = coordinator_product(
                                target, ggml, width, axes[0], bytes[0], activate,
                            )
                            .unwrap();
                            token_loop(
                                &bench.load(&kernel),
                                &launch,
                                [&weights, &inputs, &out],
                                &table,
                                [ggml, width, axes[0], axes[1]],
                            );
                        }
                        let mut read = vec![0; output + 512];
                        buffer.read(&mut read).unwrap();
                        let (before, rest) = read.split_at(256);
                        let (out, after) = rest.split_at(output);
                        assert!(before.iter().chain(after).all(|&byte| byte == 0xa5));
                        words(out)
                    });
                    assert_same(&answers[0], &answers[1], &case);
                }
            }
        }
    }

    /// A row whose sums end as no number, from inputs that all are numbers, answers none behind the activation either, in the
    /// block and alone, and the rows beside it keep the bits that they have beside a tame one.
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_that_loses_its_numbers_inside_a_product_is_lost_alone_on_a_card() {
        let bench = Bench::open();
        let mut random = Random(1225);
        let (width, axes, lost) = (768, [96, 8], 3);
        for ggml in TYPES {
            let table = bench.table(ggml);
            let bytes = sizes(ggml, width, axes);
            let output = bytes[2] as usize;
            let mut stored = random.matrix(ggml, bytes[0], true);
            // values without a scale are small here: sixteen steps of the exponent more let their products overflow
            if let Some(size) = [(0, 4), (30, 2)]
                .iter()
                .find(|own| own.0 == ggml)
                .map(|own| own.1)
            {
                for value in stored.chunks_exact_mut(size) {
                    value[size - 1] += 8;
                }
            }
            let weights = bench.buffer(&stored, 0);
            let tame = random.activations(axes[1] * width);
            let mut wild = tame.clone();
            let row = 4 * width as usize;
            for value in wild[lost * row..][..row].chunks_mut(4) {
                let sign = if random.next().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                value.copy_from_slice(&(sign * f32::MAX).to_le_bytes());
            }
            let run = |rows: &[u8], block: bool, activate: bool| {
                let inputs = bench.buffer(rows, 0);
                let out = bench.card.alloc(output).unwrap();
                let views = [&weights, &inputs, &out].map(|b| b.view(0, b.len()).unwrap());
                if block {
                    let (kernel, launch) =
                        prefill_product(bench.target, ggml, width, axes, bytes, activate).unwrap();
                    let mut args: Vec<_> = views.iter().map(Arg::View).collect();
                    args.extend(axes.map(Arg::U32));
                    bench.load(&kernel).launch(&launch, &args, None).unwrap();
                } else {
                    let (kernel, launch) =
                        coordinator_product(bench.target, ggml, width, axes[0], bytes[0], activate)
                            .unwrap();
                    let shape = [ggml, width, axes[0], axes[1]];
                    let module = bench.load(&kernel);
                    token_loop(&module, &launch, views.each_ref(), &table, shape);
                }
                let mut read = vec![0; output];
                out.read(&mut read).unwrap();
                words(&read)
            };
            let own = lost * axes[0] as usize..(lost + 1) * axes[0] as usize;
            let nan = |word: &u32| f32::from_bits(*word).is_nan();
            for block in [true, false] {
                let case = format!("type {ggml}, a block {block}");
                let sums = run(&wild, block, false);
                assert!(sums[own.clone()].iter().any(nan), "{case}");
                let [with, without] = [&wild, &tame].map(|rows| run(rows, block, true));
                for at in 0..with.len() {
                    if own.contains(&at) {
                        assert!(!nan(&sums[at]) || nan(&with[at]), "{case} value {at}");
                    } else {
                        assert_eq!(with[at], without[at], "{case} value {at}");
                    }
                }
            }
        }
    }

    /// The products of a pass as `nano_block` launches them, the program of an entry of [`BLOCKS`] under the launch of the
    /// row count, for every count without a gap and from changing first rows.
    #[test]
    #[ignore = "opens card 0"]
    fn a_pass_of_any_rows_answers_the_one_token_kernels_bits_on_a_card() {
        let bench = Bench::open();
        let target = bench.target;
        let mut random = Random(4242);
        let most = 32;
        for ggml in TYPES {
            let table = bench.table(ggml);
            for (width, rows) in [(768, 200), (1536, 72), (3072, 24)] {
                let bytes = sizes(ggml, width, [rows, most]);
                let [matrix, input, output] = bytes.map(|bytes| bytes as usize);
                let weights = bench.buffer(&random.matrix(ggml, bytes[0], true), 0);
                let inputs = bench.buffer(&random.activations(most * width), 0);
                assert_eq!([weights.len(), inputs.len()], [matrix, input]);
                for activate in [false, true] {
                    let alone = bench.card.alloc(output).unwrap();
                    let (kernel, launch) =
                        coordinator_product(target, ggml, width, rows, bytes[0], activate).unwrap();
                    let views = [&weights, &inputs, &alone].map(|b| b.view(0, b.len()).unwrap());
                    let axes = [ggml, width, rows, most];
                    token_loop(
                        &bench.load(&kernel),
                        &launch,
                        views.each_ref(),
                        &table,
                        axes,
                    );
                    let mut own = vec![0; output];
                    alone.read(&mut own).unwrap();
                    for count in 2..=most {
                        let first = (7 * count) % (most + 1 - count);
                        let entry = BLOCKS.into_iter().find(|&least| least <= count).unwrap();
                        let named = [bytes[0], input as u64, output as u64];
                        let named = named.map(|bytes| bytes / u64::from(most) * u64::from(entry));
                        let named = [bytes[0], named[1], named[2]];
                        let (kernel, _) =
                            prefill_product(target, ggml, width, [rows, entry], named, activate)
                                .unwrap();
                        let [line, step] = [4 * rows, 4 * width].map(|bytes| bytes as usize);
                        let lines = count as usize * line;
                        let from = inputs.view(first as usize * step, count as usize * step);
                        let from = from.unwrap();
                        let sizes = [bytes[0], from.len() as u64, lines as u64];
                        let launch = prefill_grid(ggml, width, [rows, count], sizes).unwrap();
                        let buffer = bench.card.alloc(lines + 512).unwrap();
                        buffer.fill(0xa5).unwrap();
                        let out = buffer.view(256, lines).unwrap();
                        let places = [weights.address(), from.address(), out.address()];
                        assert!(prefill_views(
                            ggml,
                            std::array::from_fn(|i| (places[i], sizes[i]))
                        ));
                        let args = [
                            Arg::Ptr(&weights),
                            Arg::View(&from),
                            Arg::View(&out),
                            Arg::U32(rows),
                            Arg::U32(count),
                        ];
                        let module = bench.load(&kernel);
                        module.launch(&launch, &args, None).unwrap();
                        let mut read = vec![0; lines + 512];
                        buffer.read(&mut read).unwrap();
                        let case = format!(
                            "type {ggml} [{rows}, {width}] up {activate}: {count} rows from {first}"
                        );
                        let (before, rest) = read.split_at(256);
                        let (out, after) = rest.split_at(lines);
                        assert!(
                            before.iter().chain(after).all(|&byte| byte == 0xa5),
                            "{case}: outside"
                        );
                        let own = &own[first as usize * line..][..lines];
                        assert_same(&words(out), &words(own), &case);
                    }
                }
            }
        }
    }

    /// The six matrices of a recurrence of an MXFP4 file, each launched alone and all of them in one launch: the same bits for
    /// every number of rows, and the time of both in turns. No launch finds its matrices in a cache.
    #[test]
    #[ignore = "opens card 0"]
    fn six_matrices_of_one_launch_answer_the_bits_of_six_on_a_card() {
        const ROWS: [u32; 6] = [3072, 9216, 4608, 72, 24, 1536];
        const WIDTH: u32 = 3072;
        const COPIES: usize = 6;
        const MOST: u32 = 64;
        let bench = Bench::open();
        let target = bench.target;
        let mut random = Random(63);
        let sets: Vec<Vec<DeviceBuffer>> = (0..COPIES)
            .map(|_| {
                let mut file = |rows| random.matrix(8, sizes(8, WIDTH, [rows, 1])[0], true);
                ROWS.map(|rows| bench.buffer(&file(rows), 0)).into()
            })
            .collect();
        let inputs = bench.buffer(&random.activations(MOST * WIDTH), 0);
        let lines: u32 = ROWS.iter().sum();
        let outs = [0, 1].map(|_| bench.card.alloc((4 * lines * MOST) as usize).unwrap());
        for tokens in (2..=9).chain([15, 16, 17, 31, 32, 33, 63, 64]) {
            let entry = BLOCKS.into_iter().find(|&least| least <= tokens).unwrap();
            let kernel = prefill_parts(target, 8, WIDTH, &ROWS, entry).unwrap();
            let together = bench.load(&kernel);
            let (launch, starts) = prefill_parts_grid(8, WIDTH, &ROWS, tokens).unwrap();
            let alone = ROWS.map(|rows| {
                let named = sizes(8, WIDTH, [rows, entry]);
                let (kernel, _) =
                    prefill_product(target, 8, WIDTH, [rows, entry], named, false).unwrap();
                let own = sizes(8, WIDTH, [rows, tokens]);
                let grid = prefill_grid(8, WIDTH, [rows, tokens], own).unwrap();
                (bench.load(&kernel), grid)
            });
            let places: Vec<(usize, usize)> = ROWS
                .iter()
                .scan(0, |at, rows| {
                    let own = (*at, (4 * rows * tokens) as usize);
                    *at += own.1;
                    Some(own)
                })
                .collect();
            let run = |one: bool, set: usize| {
                let out = &outs[usize::from(one)];
                let views: Vec<_> = places
                    .iter()
                    .map(|&(at, len)| out.view(at, len).unwrap())
                    .collect();
                let set = &sets[set];
                if one {
                    let mut args = vec![Arg::Ptr(&set[0]), Arg::Ptr(&inputs), Arg::View(&views[0])];
                    args.extend([ROWS[0], tokens].map(Arg::U32));
                    for part in 1..ROWS.len() {
                        args.extend([Arg::Ptr(&set[part]), Arg::View(&views[part])]);
                        args.extend([ROWS[part], starts[part]].map(Arg::U32));
                    }
                    together.launch(&launch, &args, None).unwrap();
                    return;
                }
                for (part, (module, grid)) in alone.iter().enumerate() {
                    let views = [
                        Arg::Ptr(&set[part]),
                        Arg::Ptr(&inputs),
                        Arg::View(&views[part]),
                    ];
                    let args = [views.as_slice(), &[ROWS[part], tokens].map(Arg::U32)].concat();
                    module.launch(grid, &args, None).unwrap();
                }
            };
            let mut ms = [Vec::new(), Vec::new()];
            for turn in 0..14 {
                let one = turn % 2 == 1;
                run(one, COPIES - 1);
                bench.card.synchronize().unwrap();
                let started = Instant::now();
                for _ in 0..4 {
                    (0..COPIES).for_each(|set| run(one, set));
                }
                bench.card.synchronize().unwrap();
                let took = started.elapsed().as_secs_f64() * 1e6 / (4 * COPIES) as f64;
                ms[usize::from(one)].push(took);
            }
            let [six, one] = outs.each_ref().map(|out| {
                let mut read = vec![0; (4 * lines * tokens) as usize];
                let view = out.view(0, read.len()).unwrap();
                view.read(&mut read).unwrap();
                words(&read)
            });
            assert_same(&one, &six, &format!("{tokens} tokens"));
            let [six, one] = ms.map(|mut of| {
                of.sort_by(f64::total_cmp);
                of[of.len() / 2]
            });
            let used = together.attributes();
            eprintln!(
                "{tokens} tokens: six launches {six:.1} us, one {one:.1} us, {:+.1} %, registers {} local {}",
                100. * (one / six - 1.),
                used.registers,
                used.local_bytes
            );
        }
    }

    /// A diagnostic for choosing `CUT`, never a gate result: kernel time alone, on random weights. A prompt
    /// reads each matrix once a block, so every launch here reads a copy of its own that no cache holds.
    #[test]
    #[ignore = "opens card 0"]
    fn cuts_of_a_prompt_block_are_timed_beside_the_token_loop() {
        let bench = Bench::open();
        let mut random = Random(142);
        let repeats = 8;
        let cut = |tile: [u32; 2], warps, resident| Cut {
            tile,
            warps,
            resident,
            ahead: 0,
            min_tokens: tile[1],
        };
        let cuts = [
            CUT,
            cut([8, 8], [6, 2], 1),
            cut([8, 8], [8, 2], 1),
            cut([8, 16], [8, 1], 1),
            cut([8, 16], [4, 1], 2),
            cut([8, 8], [4, 1], 4),
            cut([8, 8], [2, 2], 4),
            cut([8, 4], [4, 4], 1),
            cut([8, 4], [4, 2], 2),
            cut([4, 16], [8, 1], 2),
            cut([16, 4], [2, 4], 2),
        ];
        for ggml in TYPES {
            let table = bench.table(ggml);
            for (width, axes) in [
                (3072, [9216, 64]),
                (3072, [4608, 64]),
                (3072, [1536, 64]),
                (4096, [3072, 64]),
                (12288, [1536, 64]),
            ] {
                let bytes = sizes(ggml, width, axes);
                let one = random.matrix(ggml, bytes[0], true);
                let copies: Vec<_> = (0..repeats).map(|_| bench.buffer(&one, 0)).collect();
                let inputs = bench.buffer(&random.activations(axes[1] * width), 0);
                let out = bench.card.alloc(bytes[2] as usize).unwrap();
                // The first run settles clocks and code, then the queue holds only this kernel.
                let time = |run: &dyn Fn(&DeviceBuffer)| {
                    run(&copies[repeats - 1]);
                    bench.card.synchronize().unwrap();
                    let started = Instant::now();
                    copies.iter().for_each(run);
                    bench.card.synchronize().unwrap();
                    started.elapsed().as_secs_f64() * 1e3 / repeats as f64
                };
                let answer = || {
                    let mut read = vec![0; bytes[2] as usize];
                    out.read(&mut read).unwrap();
                    words(&read)
                };
                let products = f64::from(axes[0]) * f64::from(axes[1]) * f64::from(width);
                let (kernel, launch) =
                    coordinator_product(bench.target, ggml, width, axes[0], bytes[0], false)
                        .unwrap();
                let module = bench.load(&kernel);
                let shape = [ggml, width, axes[0], axes[1]];
                let ms = time(&|weights| {
                    let views = [weights, &inputs, &out].map(|b| b.view(0, b.len()).unwrap());
                    token_loop(&module, &launch, views.each_ref(), &table, shape);
                });
                let expected = answer();
                eprintln!(
                    "type {ggml} {width} {axes:?} token loop: {ms:.3} ms, {:.0} G products/s",
                    products / ms / 1e6
                );
                for cut in cuts {
                    let kernel = program(bench.target, ggml, width, cut, [1, 0]).unwrap();
                    let loaded = bench
                        .modules
                        .load(&bench.card, &kernel.descriptor, &kernel.image);
                    let module = match loaded {
                        Ok(module) => module,
                        Err(refusal) => {
                            eprintln!("type {ggml} {width} {axes:?} {cut:?}: {refusal:?}");
                            continue;
                        }
                    };
                    let launch = cut.launch(axes);
                    out.fill(0xa5).unwrap();
                    let ms = time(&|weights| {
                        let args = [
                            Arg::Ptr(weights),
                            Arg::Ptr(&inputs),
                            Arg::Ptr(&out),
                            Arg::U32(axes[0]),
                            Arg::U32(axes[1]),
                        ];
                        module.launch(&launch, &args, None).unwrap();
                    });
                    assert_same(&answer(), &expected, &format!("type {ggml} {cut:?}"));
                    eprintln!(
                        "type {ggml} {width} {axes:?} {cut:?}: {ms:.3} ms, {:.0} G products/s, registers {}",
                        products / ms / 1e6,
                        module.attributes().registers
                    );
                }
            }
        }
    }
}
